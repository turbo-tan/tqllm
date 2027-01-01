#pragma once
// Unit tests for AMD ROCm/HIP wave32 dense BF16 / F16 kernels in src/backends/hip/fp_hip.hip.
#include "nemochonk_cuda_test_util.hpp"
#include "quant_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace nemochonk_hip_tests {

namespace detail {

template <typename Fn>
inline void expect_invalid_arg(Fn && fn) {
    bool refused = false;
    try {
        fn();
    } catch (const std::invalid_argument &) {
        refused = true;
    }
    CHECK(refused);
}

template <typename T>
inline std::vector<T> quantize_vec(const std::vector<float> & src, size_t off, std::vector<float> & q_out) {
    std::vector<T> dst(src.size() + off);
    q_out.resize(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            dst[i + off] = __float2bfloat16_rn(src[i]);
            q_out[i] = __bfloat162float(dst[i + off]);
        } else {
            dst[i + off] = __float2half_rn(src[i]);
            q_out[i] = __half2float(dst[i + off]);
        }
    }
    return dst;
}

struct DenseCase {
    int rows;
    int k;
    int n;
    float amp;
    bool check_dq = false;
    bool unaligned = false;
};

template <typename WType, typename XType>
inline void verify_dense_case(nemochonk_cuda_test::Rng & rng, const DenseCase & tc) {
    using nemochonk_cuda_test::DevBuf;
    using nemochonk_cuda_test::round_bf16;
    constexpr bool kIsBf16W = std::is_same_v<WType, __nv_bfloat16>;
    constexpr bool kIsBf16In = std::is_same_v<XType, __nv_bfloat16>;
    constexpr float kCanaryF = -13.75f;
    const __nv_bfloat16 kCanaryB = __float2bfloat16_rn(kCanaryF);

    const int rows = tc.rows, k = tc.k, n = tc.n, ldy = rows + 32;
    const size_t off = tc.unaligned ? 1u : 0u;
    const auto wf = rng.vec(size_t(rows) * size_t(k), tc.amp);
    const auto xf = rng.vec(size_t(n) * size_t(k), tc.amp);
    std::vector<float> wq, xq;
    const auto wh = quantize_vec<WType>(wf, off, wq);
    const auto xh = quantize_vec<XType>(xf, off, xq);

    DevBuf<WType> d_w{wh.size()};
    DevBuf<XType> d_x{xh.size()};
    d_w.upload(wh);
    d_x.upload(xh);
    const void * d_wp = static_cast<const void *>(d_w.p + off);
    const XType * d_xp = d_x.p + off;

    std::vector<float> init_f(size_t(n) * size_t(ldy), kCanaryF);
    std::vector<__nv_bfloat16> init_b(size_t(n) * size_t(ldy), kCanaryB);
    DevBuf<float> d_yf{init_f.size()}, d_y1f{size_t(ldy)}, d_ymidf{size_t(ldy)}, d_ylastf{size_t(ldy)};
    DevBuf<__nv_bfloat16> d_yb{init_b.size()}, d_y1b{size_t(ldy)}, d_ymidb{size_t(ldy)}, d_ylastb{size_t(ldy)};
    d_yf.upload(init_f);
    d_yb.upload(init_b);
    const std::vector<float> one_f(size_t(ldy), kCanaryF);
    const std::vector<__nv_bfloat16> one_b(size_t(ldy), kCanaryB);
    d_y1f.upload(one_f);
    d_ymidf.upload(one_f);
    d_ylastf.upload(one_f);
    d_y1b.upload(one_b);
    d_ymidb.upload(one_b);
    d_ylastb.upload(one_b);

    auto run_mv = [&](const XType * xp, void * yp, bool f32_out, int cols, int ld) {
        if constexpr (kIsBf16In) tqllm_cuda::fp_matvec_bf16(d_wp, xp, yp, f32_out, rows, k, cols, nullptr, ld);
        else tqllm_cuda::fp_matvec(kIsBf16W, d_wp, xp, yp, f32_out, rows, k, cols, nullptr, ld);
    };

    if (tc.check_dq) {
        for (int bad_ldy : {-1, rows - 1}) expect_invalid_arg([&] { run_mv(d_xp, d_yf.p, true, n, bad_ldy); });
    }

    run_mv(d_xp, d_yf.p, true, n, ldy);
    run_mv(d_xp, d_yb.p, false, n, ldy);
    const int check_cols[3] = {0, (n > 16) ? 16 : 0, n - 1};
    DevBuf<float> * sing_f[3] = {&d_y1f, &d_ymidf, &d_ylastf};
    DevBuf<__nv_bfloat16> * sing_b[3] = {&d_y1b, &d_ymidb, &d_ylastb};
    for (int s = 0; s < 3; ++s) {
        if (s == 1 && n <= 16) continue;
        const XType * xcol = d_xp + size_t(check_cols[s]) * size_t(k);
        run_mv(xcol, sing_f[s]->p, true, 1, ldy);
        run_mv(xcol, sing_b[s]->p, false, 1, ldy);
    }

    DevBuf<__half> d_dq{tc.check_dq ? wf.size() : 1u};
    if constexpr (!kIsBf16In) {
        if (tc.check_dq) tqllm_cuda::fp_dequant_h(kIsBf16W, d_wp, d_dq.p, wf.size(), nullptr);
    }
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    const auto got_f = d_yf.download(init_f.size());
    const auto got_b = d_yb.download(init_b.size());
    for (int s = 0; s < 3; ++s) {
        if (s == 1 && n <= 16) continue;
        const int col = check_cols[s];
        const auto sf = sing_f[s]->download(size_t(ldy));
        const auto sb = sing_b[s]->download(size_t(ldy));
        for (int r = 0; r < rows; ++r) {
            CHECK(std::memcmp(&got_f[size_t(col) * size_t(ldy) + size_t(r)], &sf[size_t(r)], 4) == 0);
            CHECK(std::memcmp(&got_b[size_t(col) * size_t(ldy) + size_t(r)], &sb[size_t(r)], 2) == 0);
        }
        for (int r = rows; r < ldy; ++r) {
            CHECK(std::memcmp(&sf[size_t(r)], &kCanaryF, 4) == 0);
            CHECK(std::memcmp(&sb[size_t(r)], &kCanaryB, 2) == 0);
        }
    }
    if constexpr (!kIsBf16In) {
        if (tc.check_dq) {
            const auto got_dq = d_dq.download(wf.size());
            for (size_t i = 0; i < wf.size(); ++i) {
                CHECK(std::isfinite(__half2float(got_dq[i])));
                CHECK(std::fabs(__half2float(got_dq[i]) - __half2float(__float2half_rn(wq[i]))) < 1e-5f);
            }
        }
    }

    double md_f = 0.0, md_b = 0.0;
    for (int c = 0; c < n; ++c) {
        for (int r = rows; r < ldy; ++r) {
            CHECK(std::memcmp(&got_f[size_t(c) * size_t(ldy) + size_t(r)], &kCanaryF, 4) == 0);
            CHECK(std::memcmp(&got_b[size_t(c) * size_t(ldy) + size_t(r)], &kCanaryB, 2) == 0);
        }
        for (int r = 0; r < rows; ++r) {
            double acc = 0.0;
            for (int j = 0; j < k; ++j)
                acc += double(wq[size_t(r) * size_t(k) + size_t(j)]) * double(xq[size_t(c) * size_t(k) + size_t(j)]);
            const double gf = double(got_f[size_t(c) * size_t(ldy) + size_t(r)]);
            const double gb = double(__bfloat162float(got_b[size_t(c) * size_t(ldy) + size_t(r)]));
            const double rb = double(round_bf16(float(acc)));
            CHECK(std::isfinite(gf) && std::isfinite(gb) && std::isfinite(acc));
            md_f = std::max(md_f, std::fabs(gf - acc));
            md_b = std::max(md_b, std::fabs(gb - rb));
        }
    }
    CHECK(md_f < 1e-3 && md_b < 2e-2);
}

template <typename WType>
inline void verify_expert_cases(nemochonk_cuda_test::Rng & rng) {
    using nemochonk_cuda_test::DevBuf;
    using nemochonk_cuda_test::round_bf16;
    constexpr bool kIsBf16 = std::is_same_v<WType, __nv_bfloat16>;
    struct ExpCase { int E; int rows; int k; int n; float amp; };
    constexpr ExpCase kExpCases[] = {
        {4, 32, 37, 3, 0.25f},
        {4, 32, 128, 3, 0.25f},
        {2, 2033, 64, 2, 0.125f},
        {2, 2048, 64, 2, 0.125f},
    };
    const __nv_bfloat16 sentinel = __float2bfloat16_rn(7.5f);
    for (const auto & ec : kExpCases) {
        const int E = ec.E, rows = ec.rows, k = ec.k, n = ec.n, topk = 2;
        const auto wf = rng.vec(size_t(E) * size_t(rows) * size_t(k), ec.amp);
        const auto xf = rng.vec(size_t(n * topk) * size_t(k), ec.amp);
        std::vector<float> wq, xq;
        const auto wh = quantize_vec<WType>(wf, 0u, wq);
        const auto xh = quantize_vec<__half>(xf, 0u, xq);
        const std::vector<int> ids = (E == 4) ? std::vector<int>{0, 2, -1, 3, 1, 0} : std::vector<int>{0, -1, 1, 0};
        const size_t active_y = size_t(n * topk) * size_t(rows);
        std::vector<__nv_bfloat16> init_y(active_y + 32u, sentinel);
        DevBuf<WType> d_w{wh.size()};
        DevBuf<__half> d_x{xh.size()};
        DevBuf<__nv_bfloat16> d_y{init_y.size()};
        DevBuf<int> d_ids{ids.size()};
        d_w.upload(wh);
        d_x.upload(xh);
        d_ids.upload(ids);
        for (bool per_exp : {false, true}) {
            d_y.upload(init_y);
            tqllm_cuda::fp_expert_matvec(kIsBf16, d_w.p, d_x.p, d_y.p, rows, k, d_ids.p, n, topk, per_exp, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto got = d_y.download(init_y.size());
            for (size_t i = active_y; i < init_y.size(); ++i) CHECK(std::memcmp(&got[i], &sentinel, 2) == 0);
            for (int a = 0; a < n * topk; ++a) {
                const int e = ids[size_t(a)];
                const int xr = per_exp ? a : (a / topk);
                for (int r = 0; r < rows; ++r) {
                    const size_t idx = size_t(a) * size_t(rows) + size_t(r);
                    if (e < 0) { CHECK(std::memcmp(&got[idx], &sentinel, 2) == 0); continue; }
                    const float gv = __bfloat162float(got[idx]);
                    double acc = 0.0;
                    for (int j = 0; j < k; ++j)
                        acc += double(wq[size_t((e * rows + r) * k + j)]) * double(xq[size_t(xr * k + j)]);
                    CHECK(std::isfinite(gv) && std::fabs(double(gv) - double(round_bf16(float(acc)))) < 2e-2);
                }
            }
        }
        if (kIsBf16 && ec.rows == 2048) {
            for (int bad_rows : {(1 << 27) - 3, 1 << 28, std::numeric_limits<int>::max()}) {
                expect_invalid_arg([&] {
                    tqllm_cuda::fp_matvec(true, d_w.p, d_x.p, d_y.p, false, bad_rows, 64, 1, nullptr, bad_rows);
                });
                expect_invalid_arg([&] {
                    tqllm_cuda::fp_expert_matvec(true, d_w.p, d_x.p, d_y.p, bad_rows, 64, d_ids.p, 1, 1, false, nullptr);
                });
            }
        }
    }
}

}  // namespace detail

inline void run_fp_kernel_tests() {
    using nemochonk_cuda_test::DevBuf;
    using nemochonk_cuda_test::Rng;
    using detail::DenseCase;
    using detail::expect_invalid_arg;
    using detail::quantize_vec;
    using detail::verify_dense_case;
    using detail::verify_expert_cases;

    Rng rng{0x1111ull};

    // 1. BF16 & F16 fp_matvec: scalar k%8!=0, vec8 VALU (k<256, k%16!=0 gate, rows>2048, unaligned fallback),
    //    all split-K WMMA tiers (KS=8 1x1/2x2, KS=16 1x1/2x2/4x2, KS=32 1x1/2x2, incl. odd row tails and
    //    non-kStep K tails), ldy = rows + 32 canary guard, and FP32+BF16 bit-exact invariance vs n=1.
    constexpr DenseCase kDenseCases[] = {
        {19, 37, 5, 0.25f, true, false},       // scalar VALU (k % 8 != 0)
        {37, 136, 17, 0.25f, true, false},     // vec8 VALU (k < 256)
        {37, 264, 5, 0.25f, false, false},     // vec8 VALU (k >= 256, k % 16 != 0 WMMA gate)
        {37, 256, 5, 0.25f, false, true},      // unaligned fallback (2-byte offset -> scalar VALU)
        {37, 256, 5, 0.25f, false, false},     // KS=8 1x1 u2
        {1025, 272, 37, 0.125f, false, false}, // KS=8 2x2 u1 (odd row tail + non-kStep k=272)
        {13, 1024, 37, 0.125f, false, false},  // KS=32 1x1 u2 (rows<=16, multi-gy)
        {64, 2048, 17, 0.25f, true, false},    // KS=32 1x1 u2 (small grid keeps 1x1 u2)
        {509, 2048, 5, 0.125f, false, false},  // KS=32 1x1 u2 (odd tail rows)
        {512, 2048, 5, 0.125f, false, false},  // KS=32 1x1 u2 (exact 512x2048)
        {512, 1040, 37, 0.125f, false, false}, // KS=32 2x2 u1 (tiles(2,2)=32, non-kStep k=1040)
        {529, 512, 5, 0.125f, false, false},   // KS=16 1x1 u2
        {1024, 528, 37, 0.125f, false, false}, // KS=16 2x2 u1 (tiles(2,2)=64, non-kStep k=528)
        {2033, 528, 37, 0.125f, false, false}, // KS=16 4x2 u1 (odd row tail on tm=1..3 + non-kStep k=528)
        {2048, 512, 37, 0.125f, false, false}, // KS=16 4x2 u1 (upper rows=2048 boundary)
        {2033, 64, 5, 0.125f, false, false},   // VALU padded cliff
        {2048, 64, 5, 0.125f, false, false},
        {2064, 256, 5, 0.125f, false, false},  // VALU wide fallback (rows > 2048)
    };
    for (const auto & tc : kDenseCases) {
        verify_dense_case<__nv_bfloat16, __half>(rng, tc);
        verify_dense_case<__half, __half>(rng, tc);
    }

    // 1b. BF16 x F16 WMMA lossless FP16->(BF16_hi, BF16_lo) edge values & non-finite isolation:
    //     - bit-exact subnormals (0x0001, 0x03ff), 10-bit mantissa (0x3c01), -0.0 (0x8000), max normal (0x7bff);
    //     - +/-Inf in X or W (incl. W=+/-Inf * X=+/-1.0 -> +/-Inf without spurious NaN, 0*Inf -> NaN, Inf*Inf -> Inf);
    //     - OOB clamping isolation with row 0 / col 0 poisoned with qNaN on both 1x1 (KS=32) and 2x2 (KS=8) tiles.
    {
        const int rows = 19, k = 1024, n = 19, ldy = rows + 32;
        const auto wf = rng.vec(size_t(rows) * size_t(k), 0.25f);
        std::vector<float> wq;
        auto wb = quantize_vec<__nv_bfloat16>(wf, 0u, wq);
        const uint16_t edge_bits[] = {
            0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x03ffu, 0x83ffu, 0x0400u, 0x8400u,
            0x3c00u, 0xbc00u, 0x7bffu, 0xfbffu, 0x3555u, 0xb555u, 0x5678u, 0xd678u,
        };
        std::vector<__half> xh(size_t(n) * size_t(k));
        std::vector<float> xq(xh.size());
        auto set_h_bits = [&](int c, int j, uint16_t bits) {
            const size_t idx = size_t(c) * size_t(k) + size_t(j);
            std::memcpy(&xh[idx], &bits, 2);
            xq[idx] = __half2float(xh[idx]);
        };
        for (int c = 0; c < n; ++c) {
            for (int j = 0; j < k; ++j) {
                const uint16_t bits = (c == 0 || c == n - 1)
                    ? edge_bits[(size_t(j) + size_t(c)) % std::size(edge_bits)]
                    : uint16_t(0x3c00u);
                set_h_bits(c, j, bits);
            }
        }
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j < k; ++j) {
                if (std::fabs(xq[size_t(j)]) > 100.0f) {
                    wb[size_t(r) * size_t(k) + size_t(j)] =
                        __float2bfloat16_rn(wq[size_t(r) * size_t(k) + size_t(j)] * 1e-4f);
                    wq[size_t(r) * size_t(k) + size_t(j)] = __bfloat162float(wb[size_t(r) * size_t(k) + size_t(j)]);
                }
            }
        }
        DevBuf<__nv_bfloat16> d_w{wb.size()};
        DevBuf<__half> d_x{xh.size()};
        DevBuf<float> d_y{size_t(n) * size_t(ldy)}, d_y1{size_t(ldy)}, d_yl{size_t(ldy)};
        d_w.upload(wb);
        d_x.upload(xh);
        tqllm_cuda::fp_matvec(true, d_w.p, d_x.p, d_y.p, true, rows, k, n, nullptr, ldy);
        tqllm_cuda::fp_matvec(true, d_w.p, d_x.p, d_y1.p, true, rows, k, 1, nullptr, ldy);
        tqllm_cuda::fp_matvec(true, d_w.p, d_x.p + size_t(n - 1) * size_t(k), d_yl.p, true, rows, k, 1, nullptr, ldy);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto gy = d_y.download(size_t(n) * size_t(ldy));
        const auto g1 = d_y1.download(size_t(ldy));
        const auto gl = d_yl.download(size_t(ldy));
        for (int r = 0; r < rows; ++r) {
            CHECK(std::memcmp(&gy[size_t(r)], &g1[size_t(r)], 4) == 0);
            CHECK(std::memcmp(&gy[size_t(n - 1) * size_t(ldy) + size_t(r)], &gl[size_t(r)], 4) == 0);
            double acc0 = 0.0;
            for (int j = 0; j < k; ++j) acc0 += double(wq[size_t(r) * size_t(k) + size_t(j)]) * double(xq[size_t(j)]);
            CHECK(std::isfinite(gy[size_t(r)]));
            CHECK(std::fabs(double(gy[size_t(r)]) - acc0) < std::max(1e-3, std::fabs(acc0) * 1e-4));
        }

        // Special-value & OOB isolation: row 0 = qNaN, row 1 = +1.0, row 2 = 0.0, row 3 = {+Inf at j=0, 0 elsewhere},
        // row 4 = {-Inf at j=0, 0 elsewhere}; col 0 = qNaN.
        const float kInf = std::numeric_limits<float>::infinity();
        const float kQNaN = std::numeric_limits<float>::quiet_NaN();
        for (int j = 0; j < k; ++j) {
            wb[size_t(0) * size_t(k) + size_t(j)] = __float2bfloat16_rn(kQNaN);
            wb[size_t(1) * size_t(k) + size_t(j)] = __float2bfloat16_rn(1.0f);
            wb[size_t(2) * size_t(k) + size_t(j)] = __float2bfloat16_rn(0.0f);
            wb[size_t(3) * size_t(k) + size_t(j)] = __float2bfloat16_rn(j == 0 ? kInf : 0.0f);
            wb[size_t(4) * size_t(k) + size_t(j)] = __float2bfloat16_rn(j == 0 ? -kInf : 0.0f);
            set_h_bits(0, j, 0x7e00u);  // col 0 poisoned with qNaN
            set_h_bits(1, j, 0x3c00u);  // col 1: +Inf at j=0
            set_h_bits(2, j, 0x3c00u);  // col 2: -Inf at j=1
            set_h_bits(3, j, 0x3c00u);  // col 3: sNaN (0x7c01) at j=0
            set_h_bits(4, j, 0x3c00u);  // col 4: qNaN (0x7e00) at j=1
            set_h_bits(5, j, 0x0000u);  // col 5: isolated min subnormal 0x0001 at j=0
            set_h_bits(6, j, 0x0000u);  // col 6: isolated max subnormal 0x03ff at j=1
            set_h_bits(7, j, 0x0000u);  // col 7: isolated 10-bit normal 0x3c01 (1 + 2^-10) at j=0
            set_h_bits(8, j, 0x8000u);  // col 8: all -0.0
            set_h_bits(9, j, 0x3c00u);  // col 9: all +1.0 (exact BF16 -> lo == 0)
            set_h_bits(10, j, 0xbc00u); // col 10: all -1.0 (exact BF16 -> lo == 0)
            set_h_bits(11, j, 0xbc01u); // col 11: -1 - 2^-10 (non-zero lo)
        }
        set_h_bits(1, 0, 0x7c00u);
        set_h_bits(2, 1, 0xfc00u);
        set_h_bits(3, 0, 0x7c01u);
        set_h_bits(4, 1, 0x7e00u);
        set_h_bits(5, 0, 0x0001u);
        set_h_bits(6, 1, 0x03ffu);
        set_h_bits(7, 0, 0x3c01u);
        d_w.upload(wb);
        d_x.upload(xh);
        tqllm_cuda::fp_matvec(true, d_w.p, d_x.p, d_y.p, true, rows, k, n, nullptr, ldy);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto gs = d_y.download(size_t(n) * size_t(ldy));
        auto at = [&](int r, int c) { return gs[size_t(c) * size_t(ldy) + size_t(r)]; };
        // Row 1 (W = +1.0): X special & subnormal values
        CHECK(std::isinf(at(1, 1)) && at(1, 1) > 0.0f);
        CHECK(std::isinf(at(1, 2)) && at(1, 2) < 0.0f);
        CHECK(std::isnan(at(1, 3)) && std::isnan(at(1, 4)));
        CHECK(at(1, 5) == std::ldexp(1.0f, -24));
        CHECK(at(1, 6) == std::ldexp(1023.0f, -24));
        CHECK(at(1, 7) == 1.0f + std::ldexp(1.0f, -10));
        CHECK(at(1, 8) == 0.0f);
        // Row 2 (W = 0.0): 0 * (+/-Inf) must yield NaN
        CHECK(std::isnan(at(2, 1)) && std::isnan(at(2, 2)));
        // Rows 3 & 4 (W = +Inf / -Inf at j=0): must preserve sign on +/-1.0, +/-Inf, -1-2^-10, and NaN on +/-0.0
        CHECK(std::isinf(at(3, 9)) && at(3, 9) > 0.0f);
        CHECK(std::isinf(at(3, 10)) && at(3, 10) < 0.0f);
        CHECK(std::isinf(at(3, 11)) && at(3, 11) < 0.0f);
        CHECK(std::isinf(at(3, 1)) && at(3, 1) > 0.0f);
        CHECK(std::isnan(at(3, 8)));
        CHECK(std::isinf(at(4, 9)) && at(4, 9) < 0.0f);
        CHECK(std::isinf(at(4, 10)) && at(4, 10) > 0.0f);
        CHECK(std::isinf(at(4, 1)) && at(4, 1) < 0.0f);
        // OOB clamping isolation (row 17, col 17 in partial 2nd 16x16 tile while row 0 & col 0 are qNaN)
        const float v_oob = at(17, 17);
        double ref_oob = 0.0;
        for (int j = 0; j < k; ++j) ref_oob += double(wq[size_t(17) * size_t(k) + size_t(j)]);
        CHECK(std::isfinite(v_oob) && std::fabs(double(v_oob) - ref_oob) < 1e-2);

        // Multi-tile (KS=8, 2x2) poisoned row 0 / col 0 OOB isolation check on last partial row & col.
        const int mr = 1025, mk = 256, mn = 37;
        std::vector<__nv_bfloat16> mw(size_t(mr) * size_t(mk), __float2bfloat16_rn(0.5f));
        std::vector<__half> mx(size_t(mn) * size_t(mk), __float2half_rn(0.25f));
        for (int j = 0; j < mk; ++j) {
            mw[size_t(j)] = __float2bfloat16_rn(kQNaN);
            const uint16_t qnan16 = 0x7e00u;
            std::memcpy(&mx[size_t(j)], &qnan16, 2);
        }
        DevBuf<__nv_bfloat16> d_mw{mw.size()};
        DevBuf<__half> d_mx{mx.size()};
        DevBuf<float> d_my{size_t(mn) * size_t(mr)};
        d_mw.upload(mw);
        d_mx.upload(mx);
        tqllm_cuda::fp_matvec(true, d_mw.p, d_mx.p, d_my.p, true, mr, mk, mn, nullptr, mr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto mgot = d_my.download(size_t(mn) * size_t(mr));
        const float mlast = mgot[size_t(mn - 1) * size_t(mr) + size_t(mr - 1)];
        CHECK(std::isfinite(mlast) && std::fabs(mlast - float(mk) * 0.5f * 0.25f) < 1e-3f);
    }

    // 1c. fp_matvec_bf16 (BF16 x BF16): all WMMA KS tiers (32, 16 2x2/4x2, 8, 4 incl. odd rows, non-kStep K,
    //     and RDNA4 padded cliff gx_raw=509), short-K VALU, unaligned fallback, k%32!=0 & grid-overflow refusals.
    {
        constexpr DenseCase kBf16Cases[] = {
            {37, 128, 17, 0.25f, false, false},    // short-K VALU
            {37, 256, 5, 0.25f, false, true},      // unaligned fallback (2-byte offset)
            {1025, 288, 37, 0.125f, false, false}, // KS=8 2x2 u1 (odd row + non-kStep k=288)
            {13, 1024, 37, 0.125f, false, false},  // KS=32 1x1 u2 (multi-gy)
            {512, 1056, 37, 0.125f, false, false}, // KS=32 2x2 u1 (non-kStep k=1056)
            {1024, 544, 37, 0.125f, false, false}, // KS=16 2x2 u1 (non-kStep k=544)
            {2033, 544, 37, 0.125f, false, false}, // KS=16 4x2 u1 (odd row + non-kStep k=544)
            {2065, 288, 17, 0.125f, false, false}, // KS=4 2x2 u1 (wide rows > 2048, odd row + non-kStep k)
            {8144, 256, 1, 0.125f, false, false},  // KS=4 1x1 u2 (RDNA4 padded cliff gx_raw=509)
        };
        for (const auto & bc : kBf16Cases) verify_dense_case<__nv_bfloat16, __nv_bfloat16>(rng, bc);
        DevBuf<__nv_bfloat16> d_dummy{64};
        expect_invalid_arg([&] {
            tqllm_cuda::fp_matvec_bf16(d_dummy.p, d_dummy.p, d_dummy.p, false, 16, 48, 1, nullptr, 16);
        });
        const int max_i = std::numeric_limits<int>::max();
        for (int bad_n : {1, 17}) {
            expect_invalid_arg([&] {
                tqllm_cuda::fp_matvec_bf16(d_dummy.p, d_dummy.p, d_dummy.p, false, max_i, 256, bad_n, nullptr, max_i);
            });
        }
    }

    // 2. fp_expert_matvec (BF16 & F16, sentinel untouched on e=-1 and trailing +32 canary guard, scalar k%8!=0,
    //    vec8, padded cliff rows=2033 & 2048, per_expert=false/true, and uint32 work-item overflow refusal).
    verify_expert_cases<__nv_bfloat16>(rng);
    verify_expert_cases<__half>(rng);

    std::fprintf(stderr, "nemochonk-hip: fp_hip kernels OK\n");
}

}  // namespace nemochonk_hip_tests
