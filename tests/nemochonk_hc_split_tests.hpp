#pragma once
// Shared CUDA/HIP kernel unit tests for hc_read_rmsnorm (MAX_V4=4/8) and split_{2..6}_f32 (vec4 + scalar).
#include "nemochonk_cuda_test_util.hpp"
#include "nemochonk_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <vector>

namespace nemochonk_cuda_test {

inline void run_hc_read_rmsnorm_and_split_tests(const char * tag) {
    using namespace tqllm::nemochonk_cuda;
    Rng rng(0x5a71c3e1ULL);
    const int n = 4, S = 3;
    const float eps = 1e-5f;
    // Covers MAX_V4=4 (partial, multi-iter, final-slot partial & full) and MAX_V4=8 (mid-tail, final-slot partial & full).
    for (int H : {256, 3072, 4092, 4096, 5636, 8188, 8192}) {
        const size_t nh = size_t(n * H);
        const auto streams = rng.vec(size_t(n * S * H), 1.0f);
        const auto w_read = rng.vec(size_t(S), 0.8f);
        auto nw = rng.vec(size_t(H), 0.2f);
        for (float & x : nw) x += 1.0f;
        DevBuf<float> d_st{size_t(n * S * H)}, d_wr{size_t(S)}, d_nw{size_t(H)};
        DevBuf<float> d_y{nh}, d_y2{nh}, d_raw{nh}, d_raw2{nh};
        DevBuf<__half> d_yh{nh}, d_yh2{nh};
        d_st.upload(streams);
        d_wr.upload(w_read);
        d_nw.upload(nw);
        hc_read_rmsnorm(d_st.p, d_wr.p, d_nw.p, d_y.p, d_yh.p, H, eps, n, nullptr, d_raw.p);
        hc_read_rmsnorm(d_st.p, d_wr.p, d_nw.p, nullptr, d_yh2.p, H, eps, n, nullptr, nullptr);
        hc_read_rmsnorm(d_st.p, d_wr.p, d_nw.p, d_y2.p, nullptr, H, eps, n, nullptr, d_raw2.p);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto got_raw = d_raw.download(nh), got_raw2 = d_raw2.download(nh);
        const auto got_y = d_y.download(nh), got_y2 = d_y2.download(nh);
        const auto got_yh = d_yh.download(nh), got_yh2 = d_yh2.download(nh);
        CHECK(std::memcmp(got_raw.data(), got_raw2.data(), nh * sizeof(float)) == 0);
        CHECK(std::memcmp(got_y.data(), got_y2.data(), nh * sizeof(float)) == 0);
        CHECK(std::memcmp(got_yh.data(), got_yh2.data(), nh * sizeof(__half)) == 0);
        std::vector<float> ref_raw(nh), ref_y(nh);
        for (int t = 0; t < n; ++t) {
            double ss = 0.0;
            for (int d = 0; d < H; ++d) {
                const float r = w_read[0] * streams[size_t((t * S + 0) * H + d)] +
                                w_read[1] * streams[size_t((t * S + 1) * H + d)] +
                                w_read[2] * streams[size_t((t * S + 2) * H + d)];
                ref_raw[size_t(t * H + d)] = r;
                ss += double(r) * double(r);
            }
            const float inv = float(1.0 / std::sqrt(ss / double(H) + double(eps)));
            for (int d = 0; d < H; ++d) ref_y[size_t(t * H + d)] = ref_raw[size_t(t * H + d)] * inv * nw[size_t(d)];
        }
        CHECK(max_diff(got_raw, ref_raw) < 1e-5 && max_diff(got_y, ref_y) < 1e-5);
        for (size_t i = 0; i < nh; ++i)
            CHECK(std::fabs(__half2float(got_yh[i]) - ref_y[i]) <= 2e-3f * (1.0f + std::fabs(ref_y[i])));
        // raw_out-only mode (norm_w == nullptr, out_f32 == nullptr, out_h == nullptr).
        CHECK(cudaMemset(d_raw.p, 0, nh * sizeof(float)) == cudaSuccess);
        hc_read_rmsnorm(d_st.p, d_wr.p, nullptr, nullptr, nullptr, H, eps, n, nullptr, d_raw.p);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(max_diff(d_raw.download(nh), ref_raw) < 1e-5);
    }

    // Exercise split_{2..6}_f32 across aligned small, aligned grid-stride (>4096 floats), and unaligned scalar paths.
    // Index 2 is empty (0-width) so split_2 uses non-empty slices, split_3 tests trailing 0-width, split_{4..6} test interior 0-width.
    const int sn = 5;
    static constexpr std::array<int, 6> kSplitCases[] = {
        {32, 64, 0, 8, 24, 16},
        {1280, 1536, 0, 512, 1024, 772},
        {5, 7, 0, 4, 9, 3},
    };
    const float kSentinel = 12345.0f;
    for (const auto & w : kSplitCases) {
        std::array<int, 7> off{0, 0, 0, 0, 0, 0, 0};
        for (int k = 0; k < 6; ++k) off[size_t(k + 1)] = off[size_t(k)] + w[size_t(k)];
        const auto src = rng.vec(size_t(sn * off[6]), 1.0f);
        auto buf_n = [&](int k) { return size_t(w[size_t(k)] > 0 ? sn * w[size_t(k)] : 1); };
        DevBuf<float> d_src{src.size()}, d0{buf_n(0)}, d1{buf_n(1)}, d2{buf_n(2)},
                      d3{buf_n(3)}, d4{buf_n(4)}, d5{buf_n(5)};
        d_src.upload(src);
        const std::array<DevBuf<float> *, 6> bufs{&d0, &d1, &d2, &d3, &d4, &d5};
        const std::vector<float> sentinel{kSentinel};
        auto reset_dsts = [&]() {
            for (int k = 0; k < 6; ++k) {
                if (w[size_t(k)] == 0) bufs[size_t(k)]->upload(sentinel);
                else CHECK(cudaMemset(bufs[size_t(k)]->p, 0, bufs[size_t(k)]->n * sizeof(float)) == cudaSuccess);
            }
        };
        auto check_prefix = [&](int K) {
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const int p_tot = off[size_t(K)];
            for (int k = 0; k < K; ++k) {
                if (w[size_t(k)] == 0) {
                    CHECK(bufs[size_t(k)]->download(1u)[0] == kSentinel);
                    continue;
                }
                const auto got = bufs[size_t(k)]->download(size_t(sn * w[size_t(k)]));
                for (int t = 0; t < sn; ++t) {
                    for (int i = 0; i < w[size_t(k)]; ++i)
                        CHECK(got[size_t(t * w[size_t(k)] + i)] == src[size_t(t * p_tot + off[size_t(k)] + i)]);
                }
            }
        };
        reset_dsts();
        split_2_f32(d_src.p, d0.p, w[0], d1.p, w[1], sn, nullptr);
        check_prefix(2);
        reset_dsts();
        split_3_f32(d_src.p, d0.p, w[0], d1.p, w[1], d2.p, w[2], sn, nullptr);
        check_prefix(3);
        reset_dsts();
        split_4_f32(d_src.p, d0.p, w[0], d1.p, w[1], d2.p, w[2], d3.p, w[3], sn, nullptr);
        check_prefix(4);
        reset_dsts();
        split_5_f32(d_src.p, d0.p, w[0], d1.p, w[1], d2.p, w[2], d3.p, w[3], d4.p, w[4], sn, nullptr);
        check_prefix(5);
        reset_dsts();
        split_6_f32(d_src.p, d0.p, w[0], d1.p, w[1], d2.p, w[2], d3.p, w[3], d4.p, w[4], d5.p, w[5], sn, nullptr);
        check_prefix(6);
    }
    std::fprintf(stderr, "%s: hc_read_rmsnorm (MAX_V4=4/8) + split_{2..6}_f32 (vec4+scalar) OK\n", tag);
}

}  // namespace nemochonk_cuda_test
