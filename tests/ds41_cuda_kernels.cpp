#include "common_kernels.cuh"
#include "dequant.hpp"
#include "device_caps.hpp"
#include "ds41_fp4_kv.cuh"
#include "ds41_kernels.cuh"
#include "ds41_plan.hpp"
#include "gguf.hpp"
#include "graph_capture.hpp"
#include "moe_common.cuh"
#include "moe_kernels.cuh"
#include "quant_kernels.cuh"
#include "u4h_grouped_f32.hpp"
#include "weight_format.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct DevBuf {
    void *p = nullptr;
    ~DevBuf() { if (p) cudaFree(p); }
    template <typename T>
    T *alloc(size_t n) {
        if (p) { cudaFree(p); p = nullptr; }
        check(cudaMalloc(&p, n * sizeof(T)));
        return static_cast<T *>(p);
    }
    template <typename T>
    T *upload(const std::vector<T> &v) {
        T *d = alloc<T>(v.size());
        check(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        return d;
    }
    template <typename T>
    void download(std::vector<T> &v) const {
        check(cudaMemcpy(v.data(), p, v.size() * sizeof(T), cudaMemcpyDeviceToHost));
    }
};

}  // namespace

void test_mqa_tc_512() {
    if (!tqllm::has_mma_m16n8()) return;

    auto run_tc = [](int nh, int win, int ring_cap, int pos0, int max_topk, bool has_ckv,
                     const std::vector<int> &counts) {
        constexpr int D = 512;
        const int T = int(counts.size());
        const int ckv_rows = std::max(max_topk + 19, 64);
        const size_t ckv_rb = tqllm_cuda::ds41_fp4_row_bytes(D, 16);
        const float scale = 1.0f / std::sqrt(float(D));
        std::mt19937 rng(uint32_t(nh * 409 + win * 17 + pos0 * 13 + int(has_ckv)));
        std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

        std::vector<float> h_q(size_t(T) * nh * D), h_sinks(nh), h_ring(size_t(ring_cap) * D);
        std::vector<float> h_ckv(size_t(ckv_rows) * D);
        for (float &v : h_q) v = dist(rng);
        for (float &v : h_sinks) v = dist(rng);
        h_sinks[0] = -INFINITY;
        for (float &v : h_ring) v = dist(rng);
        for (float &v : h_ckv) v = dist(rng);
        std::vector<int> h_ids(size_t(T) * std::max(1, max_topk), 0);
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < max_topk; ++i) h_ids[size_t(t) * max_topk + i] = (t * 11 + i * 7) % ckv_rows;

        float *d_q = nullptr, *d_s = nullptr, *d_r = nullptr, *d_c = nullptr, *d_o4 = nullptr;
        uint8_t *d_c4 = nullptr;
        int *d_ids = nullptr, *d_cnt = nullptr;
        check(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
        check(cudaMalloc(&d_s, h_sinks.size() * sizeof(float)));
        check(cudaMalloc(&d_r, h_ring.size() * sizeof(float)));
        check(cudaMalloc(&d_c, h_ckv.size() * sizeof(float)));
        check(cudaMalloc(&d_c4, size_t(ckv_rows) * ckv_rb));
        check(cudaMalloc(&d_o4, h_q.size() * sizeof(float)));
        check(cudaMalloc(&d_ids, h_ids.size() * sizeof(int)));
        check(cudaMalloc(&d_cnt, counts.size() * sizeof(int)));
        check(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_s, h_sinks.data(), h_sinks.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_r, h_ring.data(), h_ring.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_c, h_ckv.data(), h_ckv.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_cnt, counts.data(), counts.size() * sizeof(int), cudaMemcpyHostToDevice));

        tqllm_cuda::ds41_fp8_round(d_r, ring_cap, D, nullptr);
        tqllm_cuda::ds41_ckv_write_fp4(d_c, nullptr, d_c4, nullptr, D, 0, 0, ckv_rows, nullptr);
        tqllm_cuda::ds41_fp4_round(d_c, ckv_rows, D, 16, true, nullptr);
        check(cudaMemcpy(h_ring.data(), d_r, h_ring.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(h_ckv.data(), d_c, h_ckv.size() * sizeof(float), cudaMemcpyDeviceToHost));

        const bool ok32 = tqllm_cuda::ds41_sparse_attn_mqa_tc(
            d_q, d_s, d_r, has_ckv ? d_c : nullptr, d_ids, d_cnt, d_o4,
            nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, T, nullptr, false);
        const bool ok4 = tqllm_cuda::ds41_sparse_attn_mqa_tc(
            d_q, d_s, d_r, has_ckv ? d_c4 : nullptr, d_ids, d_cnt, d_o4,
            nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, T, nullptr, true);
        if (ok32 || !ok4)
            throw std::runtime_error("ds41_sparse_attn_mqa_tc: FP4 CKV must dispatch, FP32 CKV must refuse");

        // Dispatch guards: reject small nh, T=1, wrong D, misaligned ring/ckv.
        if (tqllm_cuda::ds41_sparse_attn_mqa_tc(d_q, d_s, d_r, d_c4, d_ids, d_cnt, d_o4,
                                                13, D, win, ring_cap, pos0, max_topk, scale, has_ckv, T, nullptr, true) ||
            tqllm_cuda::ds41_sparse_attn_mqa_tc(d_q, d_s, d_r, d_c4, d_ids, d_cnt, d_o4,
                                                nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, 1, nullptr, true) ||
            tqllm_cuda::ds41_sparse_attn_mqa_tc(d_q, d_s, d_r, d_c4, d_ids, d_cnt, d_o4,
                                                nh, 256, win, ring_cap, pos0, max_topk, scale, has_ckv, T, nullptr, true) ||
            tqllm_cuda::ds41_sparse_attn_mqa_tc(d_q, d_s, d_r + 1, d_c4, d_ids, d_cnt, d_o4,
                                                nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, T, nullptr, true) ||
            tqllm_cuda::ds41_sparse_attn_mqa_tc(d_q, d_s, d_r, d_c4 + 4, d_ids, d_cnt, d_o4,
                                                nh, D, win, ring_cap, pos0, max_topk, scale, true, T, nullptr, true))
            throw std::runtime_error("ds41_sparse_attn_mqa_tc failed to reject unsupported geometry/alignment");

        check(cudaDeviceSynchronize());
        std::vector<float> o4(h_q.size());
        check(cudaMemcpy(o4.data(), d_o4, o4.size() * sizeof(float), cudaMemcpyDeviceToHost));

        double max_abs = 0.0, sq_err = 0.0, sq_ref = 0.0;
        for (int t = 0; t < T; ++t) {
            const int pos = pos0 + t;
            const int n_swa = std::min(pos + 1, win);
            const int p_start = pos + 1 - n_swa;
            const int n_comp = has_ckv ? std::clamp(counts[t], 0, max_topk) : 0;
            for (int h = 0; h < nh; ++h) {
                const float *qh = h_q.data() + (size_t(t) * nh + h) * D;
                double m = std::max(double(h_sinks[h]), -1e30);
                std::vector<double> scores;
                scores.reserve(size_t(n_swa + n_comp));
                for (int i = 0; i < n_swa; ++i) {
                    const float *kv = h_ring.data() + size_t((p_start + i) % ring_cap) * D;
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) dot += double(qh[d]) * kv[d];
                    const double s = dot * scale;
                    scores.push_back(s);
                    if (s > m) m = s;
                }
                for (int i = 0; i < n_comp; ++i) {
                    const float *kv = h_ckv.data() + size_t(h_ids[size_t(t) * max_topk + i]) * D;
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) dot += double(qh[d]) * kv[d];
                    const double s = dot * scale;
                    scores.push_back(s);
                    if (s > m) m = s;
                }
                double den = std::exp(double(h_sinks[h]) - m);
                std::vector<double> w(scores.size());
                for (size_t i = 0; i < scores.size(); ++i) den += (w[i] = std::exp(scores[i] - m));
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int i = 0; i < n_swa; ++i)
                        acc += w[size_t(i)] * h_ring[size_t((p_start + i) % ring_cap) * D + d];
                    for (int i = 0; i < n_comp; ++i)
                        acc += w[size_t(n_swa + i)] * h_ckv[size_t(h_ids[size_t(t) * max_topk + i]) * D + d];
                    const double ref = acc / den;
                    const double got = o4[(size_t(t) * nh + h) * D + d];
                    if (!std::isfinite(got))
                        throw std::runtime_error("mqa_tc produced non-finite output");
                    const double err = std::abs(got - ref);
                    max_abs = std::max(max_abs, err);
                    sq_err += err * err;
                    sq_ref += ref * ref;
                }
            }
        }
        const double rel_l2 = std::sqrt(sq_err / std::max(1e-30, sq_ref));
        if (!(max_abs < 5e-6 && rel_l2 < 5e-6))
            throw std::runtime_error("mqa_tc accuracy mismatch: max_abs=" + std::to_string(max_abs) +
                                     " rel_l2=" + std::to_string(rel_l2));

        check(cudaFree(d_q)); check(cudaFree(d_s)); check(cudaFree(d_r)); check(cudaFree(d_c));
        check(cudaFree(d_c4)); check(cudaFree(d_o4));
        check(cudaFree(d_ids)); check(cudaFree(d_cnt));
    };

    run_tc(64, 11, 23, 19, 13, true, {0, 1, 5, 11, 13, 8, 12});         // wrapped ring, odd SWA/CKV seam, -inf sink
    run_tc(20, 9, 19, 14, 24, true, {0, 7, 15, 16, 17});                // non-multiple-of-16 head tail
    run_tc(64, 17, 37, 29, 512, true, {-1, 0, 1, 15, 16, 17, 512, 513}); // clamps + 16-row tile boundaries
    run_tc(64, 13, 29, 4, 16, false, {0, 0, 0});                        // SWA-only growing window

    // Outlier clamping (> 65504 in Q and SWA with zero entries): must produce finite non-NaN output.
    {
        constexpr int D = 512, nh = 16, T = 2, win = 4, ring_cap = 8;
        std::vector<float> h_q(size_t(T) * nh * D, 0.0f), h_s(nh, 0.0f), h_r(size_t(ring_cap) * D, 0.0f);
        h_q[0] = 80000.0f; h_q[1] = -90000.0f; h_r[0] = 75000.0f; h_r[D] = 0.0f;
        std::vector<int> h_cnt(T, 0), h_ids(T, 0);
        float *dq = nullptr, *ds = nullptr, *dr = nullptr, *dout = nullptr;
        int *dids = nullptr, *dcnt = nullptr;
        check(cudaMalloc(&dq, h_q.size() * sizeof(float))); check(cudaMalloc(&ds, h_s.size() * sizeof(float)));
        check(cudaMalloc(&dr, h_r.size() * sizeof(float))); check(cudaMalloc(&dout, h_q.size() * sizeof(float)));
        check(cudaMalloc(&dids, h_ids.size() * sizeof(int))); check(cudaMalloc(&dcnt, h_cnt.size() * sizeof(int)));
        check(cudaMemcpy(dq, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(ds, h_s.data(), h_s.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dr, h_r.data(), h_r.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dids, h_ids.data(), h_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dcnt, h_cnt.data(), h_cnt.size() * sizeof(int), cudaMemcpyHostToDevice));
        const bool ok = tqllm_cuda::ds41_sparse_attn_mqa_tc(
            dq, ds, dr, nullptr, dids, dcnt, dout, nh, D, win, ring_cap, 2, 0,
            1.0f / std::sqrt(float(D)), false, T, nullptr, true);
        check(cudaDeviceSynchronize());
        std::vector<float> got(h_q.size());
        check(cudaMemcpy(got.data(), dout, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaFree(dq)); check(cudaFree(ds)); check(cudaFree(dr)); check(cudaFree(dout));
        check(cudaFree(dids)); check(cudaFree(dcnt));
        if (!ok) throw std::runtime_error("mqa_tc outlier check did not dispatch");
        for (float v : got) if (!std::isfinite(v)) throw std::runtime_error("mqa_tc outlier clamp produced NaN/Inf");
    }
}

void test_hc_post_inplace_and_swiglu_half() {
    auto run_hc = [](int hc, int H, int T) {
        std::mt19937 rng(2026 + hc * 17 + T);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        std::vector<float> hy(size_t(T) * H), hres(size_t(T) * hc * H);
        std::vector<float> hpost(size_t(T) * hc), hcomb(size_t(T) * hc * hc);
        for (float &v : hy) v = dist(rng);
        for (float &v : hres) v = dist(rng);
        for (float &v : hpost) v = dist(rng);
        for (float &v : hcomb) v = dist(rng);
        float *dy = nullptr, *dres = nullptr, *dpost = nullptr, *dcomb = nullptr, *dout = nullptr;
        check(cudaMalloc(&dy, hy.size() * sizeof(float)));
        check(cudaMalloc(&dres, hres.size() * sizeof(float)));
        check(cudaMalloc(&dpost, hpost.size() * sizeof(float)));
        check(cudaMalloc(&dcomb, hcomb.size() * sizeof(float)));
        check(cudaMalloc(&dout, hres.size() * sizeof(float)));
        check(cudaMemcpy(dy, hy.data(), hy.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dres, hres.data(), hres.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dpost, hpost.data(), hpost.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dcomb, hcomb.data(), hcomb.size() * sizeof(float), cudaMemcpyHostToDevice));
        tqllm_cuda::ds41_hc_post(dy, dres, dpost, dcomb, dout, hc, H, T, nullptr);
        tqllm_cuda::ds41_hc_post(dy, dres, dpost, dcomb, dres, hc, H, T, nullptr);
        check(cudaDeviceSynchronize());
        std::vector<uint32_t> ref_bits(hres.size()), in_bits(hres.size());
        check(cudaMemcpy(ref_bits.data(), dout, ref_bits.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(in_bits.data(), dres, in_bits.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        check(cudaFree(dy)); check(cudaFree(dres)); check(cudaFree(dpost)); check(cudaFree(dcomb)); check(cudaFree(dout));
        if (ref_bits != in_bits) throw std::runtime_error("ds41_hc_post in-place != out-of-place");
        std::vector<float> got(hres.size());
        std::memcpy(got.data(), in_bits.data(), got.size() * sizeof(float));
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < hc; ++c) {
                for (int d = 0; d < H; ++d) {
                    float exp = hpost[size_t(t) * hc + c] * hy[size_t(t) * H + d];
                    for (int r = 0; r < hc; ++r)
                        exp += hcomb[(size_t(t) * hc + r) * hc + c] * hres[(size_t(t) * hc + r) * H + d];
                    if (std::fabs(got[(size_t(t) * hc + c) * H + d] - exp) > 1e-5f)
                        throw std::runtime_error("ds41_hc_post CPU reference mismatch");
                }
            }
        }
    };
    run_hc(4, 5120, 1);
    run_hc(4, 257, 17);
    run_hc(3, 128, 5);
    // Bitwise parity: ds41_swiglu_clamp_f32_to_half vs ds41_swiglu_clamp_f32_to_f32 + common::f32_to_half.
    constexpr int N = 4099;
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-12.0f, 12.0f);
    std::vector<float> hg(N), hu(N);
    for (int i = 0; i < N; ++i) { hg[i] = dist(rng); hu[i] = dist(rng); }
    float *dg = nullptr, *du = nullptr, *df = nullptr;
    __half *dh0 = nullptr, *dh1 = nullptr;
    check(cudaMalloc(&dg, N * sizeof(float))); check(cudaMalloc(&du, N * sizeof(float)));
    check(cudaMalloc(&df, N * sizeof(float))); check(cudaMalloc(&dh0, N * sizeof(__half)));
    check(cudaMalloc(&dh1, N * sizeof(__half)));
    check(cudaMemcpy(dg, hg.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(du, hu.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    tqllm_cuda::ds41_swiglu_clamp_f32_to_f32(dg, du, df, N, 7.0f, nullptr);
    tqllm_cuda::common::f32_to_half(df, dh0, N, nullptr);
    tqllm_cuda::ds41_swiglu_clamp_f32_to_half(dg, du, dh1, N, 7.0f, nullptr);
    check(cudaDeviceSynchronize());
    std::vector<uint16_t> b0(N), b1(N);
    check(cudaMemcpy(b0.data(), dh0, N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(b1.data(), dh1, N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    check(cudaFree(dg)); check(cudaFree(du)); check(cudaFree(df)); check(cudaFree(dh0)); check(cudaFree(dh1));
    if (b0 != b1) throw std::runtime_error("ds41_swiglu_clamp_f32_to_half bit mismatch");
}

void test_fp8_round_to_half() {
    constexpr int rows = 17, cols = 256, N = rows * cols;
    std::mt19937 rng(7331);
    std::uniform_real_distribution<float> dist(-25.0f, 25.0f);
    std::vector<float> hx(N);
    for (int i = 0; i < N; ++i) hx[i] = dist(rng);
    hx[0] = 0.0f;
    hx[1] = -0.0f;
    hx[2] = 1e6f;
    hx[3] = -1e6f;
    hx[4] = 1e-9f;
    float *dx = nullptr, *dr = nullptr;
    __half *dh0 = nullptr, *dh1 = nullptr;
    check(cudaMalloc(&dx, N * sizeof(float)));
    check(cudaMalloc(&dr, N * sizeof(float)));
    check(cudaMalloc(&dh0, N * sizeof(__half)));
    check(cudaMalloc(&dh1, N * sizeof(__half)));
    check(cudaMemcpy(dx, hx.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(dr, hx.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    tqllm_cuda::ds41_fp8_round(dr, rows, cols, nullptr);
    tqllm_cuda::common::f32_to_half(dr, dh0, N, nullptr);
    tqllm_cuda::ds41_fp8_round_to_half(dx, dh1, rows, cols, nullptr);
    check(cudaDeviceSynchronize());
    std::vector<uint16_t> b0(N), b1(N);
    check(cudaMemcpy(b0.data(), dh0, N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(b1.data(), dh1, N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    check(cudaFree(dx)); check(cudaFree(dr)); check(cudaFree(dh0)); check(cudaFree(dh1));
    if (b0 != b1) throw std::runtime_error("ds41_fp8_round_to_half bit mismatch");
}

void test_swa_fp16_parity() {
    auto run_case = [](int nh, int D, int T, int win, int ring_cap, int pos0, int max_topk, int n_comp, int split_k) {
        const int n_ckv_rows = std::max(max_topk + 13, 64);
        const size_t ckv_rb = tqllm_cuda::ds41_fp4_row_bytes(D, 16);
        std::mt19937 rng(uint32_t(9001 + nh * 31 + D + T * 13 + split_k * 7));
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        std::vector<float> h_q(size_t(T) * nh * D), h_sinks(nh), h_kv(size_t(ring_cap) * D), h_ckv(size_t(n_ckv_rows) * D);
        for (float &v : h_q) v = dist(rng);
        for (float &v : h_sinks) v = dist(rng);
        h_sinks[0] = -INFINITY;
        for (float &v : h_kv) v = dist(rng);
        for (float &v : h_ckv) v = dist(rng);
        std::vector<int> h_ids(size_t(T) * max_topk), h_cnt(T, n_comp);
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < max_topk; ++i) h_ids[size_t(t) * max_topk + i] = (t * 5 + i * 3) % n_ckv_rows;

        float *d_q = nullptr, *d_s = nullptr, *d_kv = nullptr, *d_r32 = nullptr, *d_c = nullptr;
        float *d_o0 = nullptr, *d_o1 = nullptr, *d_sp = nullptr;
        __half *d_r16 = nullptr;
        uint8_t *d_c4 = nullptr;
        int *d_ids = nullptr, *d_cnt = nullptr;
        check(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
        check(cudaMalloc(&d_s, h_sinks.size() * sizeof(float)));
        check(cudaMalloc(&d_kv, h_kv.size() * sizeof(float)));
        check(cudaMalloc(&d_r32, h_kv.size() * sizeof(float)));
        check(cudaMalloc(&d_r16, h_kv.size() * sizeof(__half)));
        check(cudaMalloc(&d_c, h_ckv.size() * sizeof(float)));
        check(cudaMalloc(&d_c4, size_t(n_ckv_rows) * ckv_rb));
        check(cudaMalloc(&d_o0, h_q.size() * sizeof(float)));
        check(cudaMalloc(&d_o1, h_q.size() * sizeof(float)));
        check(cudaMalloc(&d_ids, h_ids.size() * sizeof(int)));
        check(cudaMalloc(&d_cnt, h_cnt.size() * sizeof(int)));
        if (split_k > 0) check(cudaMalloc(&d_sp, size_t(split_k) * nh * (D + 2) * sizeof(float)));
        check(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_s, h_sinks.data(), h_sinks.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_kv, h_kv.data(), h_kv.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_c, h_ckv.data(), h_ckv.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_cnt, h_cnt.data(), h_cnt.size() * sizeof(int), cudaMemcpyHostToDevice));

        tqllm_cuda::ds41_fp8_round(d_kv, ring_cap, D, nullptr);
        tqllm_cuda::ds41_ckv_write_fp4(d_c, nullptr, d_c4, nullptr, D, 0, 0, n_ckv_rows, nullptr);
        // Populate both FP32 and FP16 rings across ring wrap.
        const int write_pos = std::max(0, pos0 + T - ring_cap);
        tqllm_cuda::ds41_swa_write_ring(d_kv, d_r32, D, ring_cap, write_pos, ring_cap, nullptr, false);
        tqllm_cuda::ds41_swa_write_ring(d_kv, d_r16, D, ring_cap, write_pos, ring_cap, nullptr, true);

        const float scale = 1.0f / std::sqrt(float(D));
        tqllm_cuda::ds41_sparse_attn(d_q, d_s, d_r32, d_c4, d_ids, d_cnt, d_o0,
                                     nh, D, win, ring_cap, pos0, max_topk, scale, true, T, nullptr, d_sp, split_k, true, false);
        tqllm_cuda::ds41_sparse_attn(d_q, d_s, d_r16, d_c4, d_ids, d_cnt, d_o1,
                                     nh, D, win, ring_cap, pos0, max_topk, scale, true, T, nullptr, d_sp, split_k, true, true);
        check(cudaDeviceSynchronize());

        std::vector<float> o0(h_q.size()), o1(h_q.size());
        check(cudaMemcpy(o0.data(), d_o0, o0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(o1.data(), d_o1, o1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaFree(d_q)); check(cudaFree(d_s)); check(cudaFree(d_kv)); check(cudaFree(d_r32));
        check(cudaFree(d_r16)); check(cudaFree(d_c)); check(cudaFree(d_c4)); check(cudaFree(d_o0));
        check(cudaFree(d_o1)); check(cudaFree(d_ids)); check(cudaFree(d_cnt));
        if (d_sp) check(cudaFree(d_sp));

        float max_diff = 0.0f;
        for (size_t i = 0; i < o0.size(); ++i) {
            if (!std::isfinite(o1[i])) throw std::runtime_error("swa_fp16 produced non-finite output");
            max_diff = std::max(max_diff, std::fabs(o0[i] - o1[i]));
        }
        if (max_diff > 1e-6f)
            throw std::runtime_error("swa_fp16 parity mismatch: max_diff=" + std::to_string(max_diff));
    };
    run_case(64, 512, 7, 11, 23, 19, 13, 11, 0);        // TC prefill D=512 wrapped SWA + CKV
    run_case(64, 512, 1, 128, 256, 300, 192, 160, 16);  // TC Split-K decode D=512
    run_case(13, 512, 5, 11, 23, 19, 13, 11, 0);        // MQA non-TC D=512
    run_case(13, 64, 1, 128, 256, 300, 192, 160, 8);    // Split-K D=64
    run_case(2, 512, 3, 11, 23, 19, 13, 11, 0);         // scalar k_sparse_attn fallback
}

void test_idx_score_tc_fp4() {
    if (!tqllm::has_mma_m16n8()) return;
    auto run_case = [](int T, int pos0, int ratio, bool src, bool mask) {
        constexpr int idx_h = 32, idx_d = 128, cand_blk = 8, top_k = 16;
        const int max_valid = (pos0 + T) / ratio;
        const int stride_blk = (max_valid + cand_blk - 1) / cand_blk;
        const size_t ik_rb = tqllm_cuda::ds41_fp4_row_bytes(idx_d, 32);
        std::mt19937 rng(uint32_t(4242 + T * 19 + pos0 + int(src) * 3 + int(mask) * 7));
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        std::vector<float> h_iq(size_t(T) * idx_h * idx_d), h_iw(size_t(T) * idx_h), h_ik(size_t(max_valid) * idx_d);
        for (float &v : h_iq) v = dist(rng);
        for (float &v : h_iw) v = std::fabs(dist(rng)) + 0.05f;
        for (float &v : h_ik) v = dist(rng);
        std::vector<uint8_t> h_mask(size_t(T) * stride_blk, 1);
        for (int t = 0; t < T; ++t) {
            for (int b = 0; b < stride_blk; ++b) {
                // Keep sparse blocks plus full 4-block zero groups (b in [8..11], [28..31], ...) to cover
                // both partial-mask and blk_active==0 early-skip paths in k_idx_score_tc_f16_t4<true>.
                h_mask[size_t(t) * stride_blk + b] = uint8_t(((b % 3) != 1) && (((b / 4) % 5) != 2));
            }
        }

        float *d_iq = nullptr, *d_iw = nullptr, *d_ik = nullptr;
        uint8_t *d_ik4 = nullptr, *d_m0 = nullptr, *d_m1 = nullptr;
        __half *d_ik_h = nullptr;
        float *d_sc0 = nullptr, *d_sc1 = nullptr, *d_bm0 = nullptr, *d_bm1 = nullptr;
        int *d_id0 = nullptr, *d_id1 = nullptr, *d_c0 = nullptr, *d_c1 = nullptr;
        check(cudaMalloc(&d_iq, h_iq.size() * sizeof(float)));
        check(cudaMalloc(&d_iw, h_iw.size() * sizeof(float)));
        check(cudaMalloc(&d_ik, h_ik.size() * sizeof(float)));
        check(cudaMalloc(&d_ik4, size_t(max_valid) * ik_rb));
        check(cudaMalloc(&d_ik_h, size_t(max_valid) * idx_d * sizeof(__half)));
        check(cudaMalloc(&d_sc0, size_t(T) * max_valid * sizeof(float)));
        check(cudaMalloc(&d_sc1, size_t(T) * max_valid * sizeof(float)));
        check(cudaMalloc(&d_bm0, size_t(T) * stride_blk * sizeof(float)));
        check(cudaMalloc(&d_bm1, size_t(T) * stride_blk * sizeof(float)));
        check(cudaMalloc(&d_m0, h_mask.size()));
        check(cudaMalloc(&d_m1, h_mask.size()));
        check(cudaMalloc(&d_id0, size_t(T) * top_k * sizeof(int)));
        check(cudaMalloc(&d_id1, size_t(T) * top_k * sizeof(int)));
        check(cudaMalloc(&d_c0, size_t(T) * sizeof(int)));
        check(cudaMalloc(&d_c1, size_t(T) * sizeof(int)));
        check(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_m0, h_mask.data(), h_mask.size(), cudaMemcpyHostToDevice));

        tqllm_cuda::ds41_fp4_round(d_iq, T * idx_h, idx_d, 32, false, nullptr);
        tqllm_cuda::ds41_ckv_write_fp4(nullptr, d_ik, nullptr, d_ik4, 0, idx_d, 0, max_valid, nullptr);
        tqllm_cuda::ds41_fp4_round(d_ik, max_valid, idx_d, 32, false, nullptr);
        if (!tqllm_cuda::ds41_dequant_ik_fp4_to_f16(d_ik4, d_ik_h, max_valid, idx_d, nullptr))
            throw std::runtime_error("ds41_dequant_ik_fp4_to_f16 returned false");

        const int cand_top_k = std::max(1, stride_blk / 2);
        tqllm_cuda::ds41_indexer_select(d_iq, d_iw, d_ik, d_m0, d_m0, d_id0, d_c0, d_sc0, d_bm0,
                                        idx_h, idx_d, top_k, cand_blk, cand_top_k, src, mask, ratio, pos0,
                                        max_valid, stride_blk, T, nullptr, stride_blk, false, false);
        check(cudaDeviceSynchronize());

        std::vector<float> sc0(size_t(T) * max_valid), sc1(size_t(T) * max_valid);
        std::vector<int> id0(size_t(T) * top_k), id1(size_t(T) * top_k), c0(T), c1(T);
        std::vector<uint8_t> m0(h_mask.size()), m1(h_mask.size());
        check(cudaMemcpy(sc0.data(), d_sc0, sc0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(id0.data(), d_id0, id0.size() * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(c0.data(), d_c0, c0.size() * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(m0.data(), d_m0, m0.size(), cudaMemcpyDeviceToHost));

        // Check both inline FP4 TC (ik_f16=nullptr) and pre-dequantized FP16 TC (ik_f16=d_ik_h, hits t4 for T>=4).
        for (const __half *ik_h : {static_cast<const __half *>(nullptr), static_cast<const __half *>(d_ik_h)}) {
            check(cudaMemcpy(d_m1, h_mask.data(), h_mask.size(), cudaMemcpyHostToDevice));
            check(cudaMemset(d_sc1, 0xff, sc1.size() * sizeof(float)));
            check(cudaMemset(d_id1, 0xff, id1.size() * sizeof(int)));
            tqllm_cuda::ds41_indexer_select(d_iq, d_iw, d_ik4, d_m1, d_m1, d_id1, d_c1, d_sc1, d_bm1,
                                            idx_h, idx_d, top_k, cand_blk, cand_top_k, src, mask, ratio, pos0,
                                            max_valid, stride_blk, T, nullptr, stride_blk, true, true,
                                            nullptr, 0, ik_h);
            check(cudaDeviceSynchronize());
            check(cudaMemcpy(sc1.data(), d_sc1, sc1.size() * sizeof(float), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(id1.data(), d_id1, id1.size() * sizeof(int), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(c1.data(), d_c1, c1.size() * sizeof(int), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(m1.data(), d_m1, m1.size(), cudaMemcpyDeviceToHost));
            for (int t = 0; t < T; ++t) {
                const int vlen = (pos0 + t + 1) / ratio;
                for (int k = 0; k < vlen; ++k) {
                    const float a = sc0[size_t(t) * max_valid + k];
                    const float b = sc1[size_t(t) * max_valid + k];
                    if (std::isinf(a) && std::isinf(b) && (a < 0) == (b < 0)) continue;
                    if (!std::isfinite(b) || std::fabs(a - b) > 1e-4f)
                        throw std::runtime_error("idx_score_tc_fp4 score mismatch: ref=" + std::to_string(a) +
                                                 " got=" + std::to_string(b));
                }
            }
            if (id0 != id1 || c0 != c1 || m0 != m1)
                throw std::runtime_error("idx_score_tc_fp4 topk/mask mismatch");
        }
        check(cudaFree(d_iq)); check(cudaFree(d_iw)); check(cudaFree(d_ik)); check(cudaFree(d_ik4));
        check(cudaFree(d_ik_h)); check(cudaFree(d_sc0)); check(cudaFree(d_sc1)); check(cudaFree(d_bm0));
        check(cudaFree(d_bm1)); check(cudaFree(d_m0)); check(cudaFree(d_m1)); check(cudaFree(d_id0));
        check(cudaFree(d_id1)); check(cudaFree(d_c0)); check(cudaFree(d_c1));
    };
    run_case(1, 1036, 1, true, false);    // decode T=1, non-multiple-of-8 valid_len=1037
    run_case(9, 1029, 1, true, false);    // prefill T=9, source + multi-block per warp
    run_case(9, 1029, 2, false, true);    // prefill T=9, ratio=2, masked consumer
    run_case(3, 53, 1, false, true);      // short tail with masked blocks

    // Extreme E8M0 key scales (code 102 -> 2^-25 subnormal floor, code 141 -> 16384 * 6 = 98304 > FP16 max):
    // TC indexer must stay finite and match FP32 reference without NaN/Inf or silent zeroing.
    {
        constexpr int T = 1, idx_h = 32, idx_d = 128, cand_blk = 8, top_k = 8, max_valid = 16, stride_blk = 2;
        const size_t ik_rb = tqllm_cuda::ds41_fp4_row_bytes(idx_d, 32);
        std::vector<float> h_iq(idx_h * idx_d, 0.5f), h_iw(idx_h, 1.0f), h_ik(max_valid * idx_d, 0.0f);
        for (int d = 0; d < idx_d; ++d) {
            h_ik[0 * idx_d + d] = std::ldexp(6.0f, -25);  // E8M0 code 102 (2^-25) * E2M1 6.0
            h_ik[1 * idx_d + d] = 16384.0f * 6.0f;        // E8M0 code 141 (2^14) * E2M1 6.0 -> clamped in FP16
            for (int r = 2; r < max_valid; ++r) h_ik[r * idx_d + d] = 0.25f * float((r + d) & 3);
        }
        float *d_iq = nullptr, *d_iw = nullptr, *d_ik = nullptr, *d_sc0 = nullptr, *d_sc1 = nullptr;
        float *d_bm0 = nullptr, *d_bm1 = nullptr;
        uint8_t *d_ik4 = nullptr;
        int *d_id0 = nullptr, *d_id1 = nullptr, *d_c0 = nullptr, *d_c1 = nullptr;
        check(cudaMalloc(&d_iq, h_iq.size() * sizeof(float)));
        check(cudaMalloc(&d_iw, h_iw.size() * sizeof(float)));
        check(cudaMalloc(&d_ik, h_ik.size() * sizeof(float)));
        check(cudaMalloc(&d_ik4, max_valid * ik_rb));
        check(cudaMalloc(&d_sc0, max_valid * sizeof(float)));
        check(cudaMalloc(&d_sc1, max_valid * sizeof(float)));
        check(cudaMalloc(&d_bm0, stride_blk * sizeof(float)));
        check(cudaMalloc(&d_bm1, stride_blk * sizeof(float)));
        check(cudaMalloc(&d_id0, top_k * sizeof(int)));
        check(cudaMalloc(&d_id1, top_k * sizeof(int)));
        check(cudaMalloc(&d_c0, sizeof(int)));
        check(cudaMalloc(&d_c1, sizeof(int)));
        check(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * sizeof(float), cudaMemcpyHostToDevice));
        tqllm_cuda::ds41_fp4_round(d_iq, idx_h, idx_d, 32, false, nullptr);
        tqllm_cuda::ds41_ckv_write_fp4(nullptr, d_ik, nullptr, d_ik4, 0, idx_d, 0, max_valid, nullptr);
        tqllm_cuda::ds41_fp4_round(d_ik, max_valid, idx_d, 32, false, nullptr);
        tqllm_cuda::ds41_indexer_select(d_iq, d_iw, d_ik, nullptr, nullptr, d_id0, d_c0, d_sc0, d_bm0,
                                        idx_h, idx_d, top_k, cand_blk, 1, false, false, 1, max_valid - 1,
                                        max_valid, stride_blk, T, nullptr, stride_blk, false, false);
        tqllm_cuda::ds41_indexer_select(d_iq, d_iw, d_ik4, nullptr, nullptr, d_id1, d_c1, d_sc1, d_bm1,
                                        idx_h, idx_d, top_k, cand_blk, 1, false, false, 1, max_valid - 1,
                                        max_valid, stride_blk, T, nullptr, stride_blk, true, true);
        check(cudaDeviceSynchronize());
        std::vector<float> sc0(max_valid), sc1(max_valid);
        check(cudaMemcpy(sc0.data(), d_sc0, max_valid * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(sc1.data(), d_sc1, max_valid * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaFree(d_iq)); check(cudaFree(d_iw)); check(cudaFree(d_ik)); check(cudaFree(d_ik4));
        check(cudaFree(d_sc0)); check(cudaFree(d_sc1)); check(cudaFree(d_bm0)); check(cudaFree(d_bm1));
        check(cudaFree(d_id0)); check(cudaFree(d_id1)); check(cudaFree(d_c0)); check(cudaFree(d_c1));
        if (!std::isfinite(sc1[0]) || sc1[0] <= 0.0f || std::fabs(sc0[0] - sc1[0]) > 1e-4f)
            throw std::runtime_error("idx_score_tc_fp4 E8M0=102 underflow/mismatch");
        if (!std::isfinite(sc1[1]) || sc1[1] <= 0.0f)
            throw std::runtime_error("idx_score_tc_fp4 E8M0=141 overflow to non-finite");
    }
}

void test_dpos_graph_replay() {
    if (!tqllm::has_mma_m16n8()) return;
    constexpr int nh = 64, D = 512, rd = 64, win = 128, ring_cap = 140;
    constexpr int idx_h = 32, idx_d = 128, cand_blk = 8, top_k = 32, ratio = 2, split_k = 8;
    constexpr int base_pos = 276;  // crosses ring_cap=140 wrap (276%140=136 -> 137,138,139,0,1)
    constexpr int steps = 6;
    constexpr int max_valid = (base_pos + steps + 16) / ratio;
    constexpr int stride_blk = (max_valid + cand_blk - 1) / cand_blk;
    const size_t ckv_rb = tqllm_cuda::ds41_fp4_row_bytes(D, 16);
    const size_t ik_rb = tqllm_cuda::ds41_fp4_row_bytes(idx_d, 32);

    std::mt19937 rng(314159);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> h_freqs(rd / 2), h_sinks(nh), h_q(nh * D), h_kv(D), h_lat(D), h_ik(idx_d);
    std::vector<float> h_iq(idx_h * idx_d), h_iw(idx_h), h_ring_init(ring_cap * D);
    std::vector<float> h_ckv_init(max_valid * D), h_ik_init(max_valid * idx_d);
    for (int i = 0; i < rd / 2; ++i) h_freqs[i] = std::pow(10000.0f, -2.0f * i / float(rd));
    for (float &v : h_sinks) v = dist(rng);
    for (float &v : h_q) v = dist(rng);
    for (float &v : h_kv) v = dist(rng);
    for (float &v : h_lat) v = dist(rng);
    for (float &v : h_ik) v = dist(rng);
    for (float &v : h_iq) v = dist(rng);
    for (float &v : h_iw) v = std::fabs(dist(rng)) + 0.05f;
    for (float &v : h_ring_init) v = dist(rng);
    for (float &v : h_ckv_init) v = dist(rng);
    for (float &v : h_ik_init) v = dist(rng);

    cudaStream_t st = nullptr;
    check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    float *d_freqs = nullptr, *d_sinks = nullptr, *d_q0 = nullptr, *d_q1 = nullptr;
    float *d_kv0 = nullptr, *d_kv1 = nullptr, *d_lat0 = nullptr, *d_lat1 = nullptr;
    float *d_ik0 = nullptr, *d_ik1 = nullptr, *d_iq0 = nullptr, *d_iq1 = nullptr, *d_iw = nullptr;
    float *d_sc0 = nullptr, *d_sc1 = nullptr, *d_bm0 = nullptr, *d_bm1 = nullptr;
    float *d_sp0 = nullptr, *d_sp1 = nullptr, *d_o0 = nullptr, *d_o1 = nullptr;
    float *d_ring_tmp = nullptr, *d_ckv_tmp = nullptr, *d_ik_tmp = nullptr;
    __half *d_r0 = nullptr, *d_r1 = nullptr;
    uint8_t *d_c0 = nullptr, *d_c1 = nullptr, *d_k0 = nullptr, *d_k1 = nullptr, *d_m0 = nullptr, *d_m1 = nullptr;
    int *d_id0 = nullptr, *d_id1 = nullptr, *d_cnt0 = nullptr, *d_cnt1 = nullptr, *d_pos = nullptr, *h_pos = nullptr;
    check(cudaMalloc(&d_freqs, h_freqs.size() * sizeof(float)));
    check(cudaMalloc(&d_sinks, h_sinks.size() * sizeof(float)));
    check(cudaMalloc(&d_q0, h_q.size() * sizeof(float))); check(cudaMalloc(&d_q1, h_q.size() * sizeof(float)));
    check(cudaMalloc(&d_kv0, h_kv.size() * sizeof(float))); check(cudaMalloc(&d_kv1, h_kv.size() * sizeof(float)));
    check(cudaMalloc(&d_lat0, h_lat.size() * sizeof(float))); check(cudaMalloc(&d_lat1, h_lat.size() * sizeof(float)));
    check(cudaMalloc(&d_ik0, h_ik.size() * sizeof(float))); check(cudaMalloc(&d_ik1, h_ik.size() * sizeof(float)));
    check(cudaMalloc(&d_iq0, h_iq.size() * sizeof(float))); check(cudaMalloc(&d_iq1, h_iq.size() * sizeof(float)));
    check(cudaMalloc(&d_iw, h_iw.size() * sizeof(float)));
    check(cudaMalloc(&d_sc0, max_valid * sizeof(float))); check(cudaMalloc(&d_sc1, max_valid * sizeof(float)));
    check(cudaMalloc(&d_bm0, stride_blk * sizeof(float))); check(cudaMalloc(&d_bm1, stride_blk * sizeof(float)));
    check(cudaMalloc(&d_sp0, size_t(split_k) * nh * (D + 2) * sizeof(float)));
    check(cudaMalloc(&d_sp1, size_t(split_k) * nh * (D + 2) * sizeof(float)));
    check(cudaMalloc(&d_o0, h_q.size() * sizeof(float))); check(cudaMalloc(&d_o1, h_q.size() * sizeof(float)));
    check(cudaMalloc(&d_ring_tmp, h_ring_init.size() * sizeof(float)));
    check(cudaMalloc(&d_ckv_tmp, h_ckv_init.size() * sizeof(float)));
    check(cudaMalloc(&d_ik_tmp, h_ik_init.size() * sizeof(float)));
    check(cudaMalloc(&d_r0, size_t(ring_cap) * D * sizeof(__half)));
    check(cudaMalloc(&d_r1, size_t(ring_cap) * D * sizeof(__half)));
    check(cudaMalloc(&d_c0, size_t(max_valid) * ckv_rb)); check(cudaMalloc(&d_c1, size_t(max_valid) * ckv_rb));
    check(cudaMalloc(&d_k0, size_t(max_valid) * ik_rb)); check(cudaMalloc(&d_k1, size_t(max_valid) * ik_rb));
    check(cudaMalloc(&d_m0, stride_blk)); check(cudaMalloc(&d_m1, stride_blk));
    check(cudaMalloc(&d_id0, top_k * sizeof(int))); check(cudaMalloc(&d_id1, top_k * sizeof(int)));
    check(cudaMalloc(&d_cnt0, sizeof(int))); check(cudaMalloc(&d_cnt1, sizeof(int)));
    check(cudaMalloc(&d_pos, sizeof(int))); check(cudaMallocHost(&h_pos, sizeof(int)));

    check(cudaMemcpy(d_freqs, h_freqs.data(), h_freqs.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_ring_tmp, h_ring_init.data(), h_ring_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_ckv_tmp, h_ckv_init.data(), h_ckv_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_ik_tmp, h_ik_init.data(), h_ik_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    tqllm_cuda::ds41_fp8_round(d_ring_tmp, ring_cap, D, st);
    tqllm_cuda::ds41_swa_write_ring(d_ring_tmp, d_r0, D, ring_cap, 0, ring_cap, st, true);
    tqllm_cuda::ds41_swa_write_ring(d_ring_tmp, d_r1, D, ring_cap, 0, ring_cap, st, true);
    tqllm_cuda::ds41_ckv_write_fp4(d_ckv_tmp, d_ik_tmp, d_c0, d_k0, D, idx_d, 0, max_valid, st);
    tqllm_cuda::ds41_ckv_write_fp4(d_ckv_tmp, d_ik_tmp, d_c1, d_k1, D, idx_d, 0, max_valid, st);
    check(cudaStreamSynchronize(st));

    const float scale = 1.0f / std::sqrt(float(D));
    const int cand_top_k = std::max(1, stride_blk / 2);
    cudaGraph_t raw = tqllm::capture_graph(st, [&] {
        tqllm_cuda::ds41_rope_tail(d_q1, nh, D, rd, d_freqs, base_pos, 1, false, 1, st, d_pos, 0);
        tqllm_cuda::ds41_rope_tail(d_kv1, 1, D, rd, d_freqs, base_pos, 1, false, 1, st, d_pos, 0);
        tqllm_cuda::ds41_fp8_round(d_kv1, 1, D, st);
        tqllm_cuda::ds41_swa_write_ring(d_kv1, d_r1, D, ring_cap, base_pos, 1, st, true, d_pos);
        tqllm_cuda::ds41_rope_tail(d_ik1, 1, idx_d, rd, d_freqs, base_pos, ratio, false, 1, st, d_pos, ratio);
        tqllm_cuda::ds41_rope_tail(d_lat1, 1, D, rd, d_freqs, base_pos, ratio, false, 1, st, d_pos, ratio);
        tqllm_cuda::ds41_ckv_write_fp4(d_lat1, d_ik1, d_c1, d_k1, D, idx_d, 0, 1, st, d_pos, ratio);
        tqllm_cuda::ds41_rope_tail(d_iq1, idx_h, idx_d, rd, d_freqs, base_pos, 1, false, 1, st, d_pos, 0);
        tqllm_cuda::ds41_fp4_round(d_iq1, idx_h, idx_d, 32, false, st);
        tqllm_cuda::ds41_indexer_select(d_iq1, d_iw, d_k1, d_m1, d_m1, d_id1, d_cnt1, d_sc1, d_bm1,
                                        idx_h, idx_d, top_k, cand_blk, cand_top_k, true, false, ratio, base_pos,
                                        max_valid, stride_blk, 1, st, stride_blk, true, true, d_pos, max_valid);
        tqllm_cuda::ds41_sparse_attn(d_q1, d_sinks, d_r1, d_c1, d_id1, d_cnt1, d_o1,
                                     nh, D, win, ring_cap, base_pos, top_k, scale, true, 1, st,
                                     d_sp1, split_k, true, true, d_pos);
        tqllm_cuda::ds41_rope_tail(d_o1, nh, D, rd, d_freqs, base_pos, 1, true, 1, st, d_pos, 0);
    });
    cudaGraphExec_t exec = tqllm::instantiate_graph(raw);

    std::vector<uint32_t> o0(h_q.size()), o1(h_q.size());
    for (int step = 0; step < steps; ++step) {
        const int pos = base_pos + step;
        const int row = pos / ratio;
        check(cudaMemcpyAsync(d_q0, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(d_q1, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(d_kv0, h_kv.data(), h_kv.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(d_kv1, h_kv.data(), h_kv.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(d_lat0, h_lat.data(), h_lat.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(d_lat1, h_lat.data(), h_lat.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(d_ik0, h_ik.data(), h_ik.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(d_ik1, h_ik.data(), h_ik.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(d_iq0, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(d_iq1, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice, st));

        // Eager reference at `pos`
        tqllm_cuda::ds41_rope_tail(d_q0, nh, D, rd, d_freqs, pos, 1, false, 1, st);
        tqllm_cuda::ds41_rope_tail(d_kv0, 1, D, rd, d_freqs, pos, 1, false, 1, st);
        tqllm_cuda::ds41_fp8_round(d_kv0, 1, D, st);
        tqllm_cuda::ds41_swa_write_ring(d_kv0, d_r0, D, ring_cap, pos, 1, st, true);
        tqllm_cuda::ds41_rope_tail(d_ik0, 1, idx_d, rd, d_freqs, row * ratio, ratio, false, 1, st);
        tqllm_cuda::ds41_rope_tail(d_lat0, 1, D, rd, d_freqs, row * ratio, ratio, false, 1, st);
        tqllm_cuda::ds41_ckv_write_fp4(d_lat0, d_ik0, d_c0, d_k0, D, idx_d, row, 1, st);
        tqllm_cuda::ds41_rope_tail(d_iq0, idx_h, idx_d, rd, d_freqs, pos, 1, false, 1, st);
        tqllm_cuda::ds41_fp4_round(d_iq0, idx_h, idx_d, 32, false, st);
        tqllm_cuda::ds41_indexer_select(d_iq0, d_iw, d_k0, d_m0, d_m0, d_id0, d_cnt0, d_sc0, d_bm0,
                                        idx_h, idx_d, top_k, cand_blk, cand_top_k, true, false, ratio, pos,
                                        max_valid, stride_blk, 1, st, stride_blk, true, true);
        tqllm_cuda::ds41_sparse_attn(d_q0, d_sinks, d_r0, d_c0, d_id0, d_cnt0, d_o0,
                                     nh, D, win, ring_cap, pos, top_k, scale, true, 1, st,
                                     d_sp0, split_k, true, true);
        tqllm_cuda::ds41_rope_tail(d_o0, nh, D, rd, d_freqs, pos, 1, true, 1, st);

        // Single captured graph replayed at updated `*d_pos = pos`
        *h_pos = pos;
        check(cudaMemcpyAsync(d_pos, h_pos, sizeof(int), cudaMemcpyHostToDevice, st));
        check(cudaGraphLaunch(exec, st));
        check(cudaStreamSynchronize(st));

        check(cudaMemcpy(o0.data(), d_o0, o0.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(o1.data(), d_o1, o1.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (o0 != o1)
            throw std::runtime_error("d_pos CUDA graph replay differs from eager at step " + std::to_string(step));
    }

    // Multi-token verify d_pos graph replay (T = 3): covers odd & even pos, multi-row ckv/ik pack, TC indexer,
    // and TC Split-K MQA attention with blockIdx.z = 0..T-1 inside one captured CUDA graph.
    {
        constexpr int T = 3;
        constexpr int v_splits = 4;
        const int v_base = 128;
        const int v_max_valid = (v_base + T + 8) / ratio;
        const int v_stride_blk = (v_max_valid + cand_blk - 1) / cand_blk;
        const int v_cand_topk = std::max(1, v_stride_blk / 2);
        std::vector<float> hq3(size_t(T) * nh * D), hkv3(size_t(T) * D), hlat3(size_t(T) * D);
        std::vector<float> hik3(size_t(T) * idx_d), hiq3(size_t(T) * idx_h * idx_d), hiw3(size_t(T) * idx_h);
        for (size_t i = 0; i < hq3.size(); ++i) hq3[i] = float((int(i * 31 + 7) % 101) - 50) * 0.015f;
        for (size_t i = 0; i < hkv3.size(); ++i) hkv3[i] = float((int(i * 19 + 3) % 97) - 48) * 0.02f;
        for (size_t i = 0; i < hlat3.size(); ++i) hlat3[i] = float((int(i * 23 + 11) % 89) - 44) * 0.02f;
        for (size_t i = 0; i < hik3.size(); ++i) hik3[i] = float((int(i * 41 + 5) % 83) - 41) * 0.02f;
        for (size_t i = 0; i < hiq3.size(); ++i) hiq3[i] = float((int(i * 37 + 13) % 79) - 39) * 0.02f;
        for (size_t i = 0; i < hiw3.size(); ++i) hiw3[i] = 0.05f + 0.01f * float(i % 7);

        float *vq0 = nullptr, *vq1 = nullptr, *vkv0 = nullptr, *vkv1 = nullptr;
        float *vlat0 = nullptr, *vlat1 = nullptr, *vik0 = nullptr, *vik1 = nullptr;
        float *viq0 = nullptr, *viq1 = nullptr, *viw = nullptr;
        float *vsc0 = nullptr, *vsc1 = nullptr, *vbm0 = nullptr, *vbm1 = nullptr;
        float *vsp0 = nullptr, *vsp1 = nullptr, *vo0 = nullptr, *vo1 = nullptr;
        uint8_t *vm0 = nullptr, *vm1 = nullptr;
        int *vid0 = nullptr, *vid1 = nullptr, *vcnt0 = nullptr, *vcnt1 = nullptr;
        check(cudaMalloc(&vq0, hq3.size() * sizeof(float))); check(cudaMalloc(&vq1, hq3.size() * sizeof(float)));
        check(cudaMalloc(&vkv0, hkv3.size() * sizeof(float))); check(cudaMalloc(&vkv1, hkv3.size() * sizeof(float)));
        check(cudaMalloc(&vlat0, hlat3.size() * sizeof(float))); check(cudaMalloc(&vlat1, hlat3.size() * sizeof(float)));
        check(cudaMalloc(&vik0, hik3.size() * sizeof(float))); check(cudaMalloc(&vik1, hik3.size() * sizeof(float)));
        check(cudaMalloc(&viq0, hiq3.size() * sizeof(float))); check(cudaMalloc(&viq1, hiq3.size() * sizeof(float)));
        check(cudaMalloc(&viw, hiw3.size() * sizeof(float)));
        check(cudaMalloc(&vsc0, size_t(T) * v_max_valid * sizeof(float))); check(cudaMalloc(&vsc1, size_t(T) * v_max_valid * sizeof(float)));
        check(cudaMalloc(&vbm0, size_t(T) * v_stride_blk * sizeof(float))); check(cudaMalloc(&vbm1, size_t(T) * v_stride_blk * sizeof(float)));
        check(cudaMalloc(&vsp0, size_t(T) * v_splits * nh * (D + 2) * sizeof(float)));
        check(cudaMalloc(&vsp1, size_t(T) * v_splits * nh * (D + 2) * sizeof(float)));
        check(cudaMalloc(&vo0, hq3.size() * sizeof(float))); check(cudaMalloc(&vo1, hq3.size() * sizeof(float)));
        check(cudaMalloc(&vm0, size_t(T) * v_stride_blk)); check(cudaMalloc(&vm1, size_t(T) * v_stride_blk));
        check(cudaMalloc(&vid0, size_t(T) * top_k * sizeof(int))); check(cudaMalloc(&vid1, size_t(T) * top_k * sizeof(int)));
        check(cudaMalloc(&vcnt0, size_t(T) * sizeof(int))); check(cudaMalloc(&vcnt1, size_t(T) * sizeof(int)));
        check(cudaMemcpy(viw, hiw3.data(), hiw3.size() * sizeof(float), cudaMemcpyHostToDevice));

        for (int parity = 0; parity < 2; ++parity) {
            const int cap_pos = v_base + parity;
            const int n_comp_rows = (cap_pos + T) / ratio - (cap_pos / ratio);
            cudaGraph_t vraw = tqllm::capture_graph(st, [&] {
                tqllm_cuda::ds41_rope_tail(vq1, nh, D, rd, d_freqs, cap_pos, 1, false, T, st, d_pos, 0);
                tqllm_cuda::ds41_rope_tail(vkv1, 1, D, rd, d_freqs, cap_pos, 1, false, T, st, d_pos, 0);
                tqllm_cuda::ds41_fp8_round(vkv1, T, D, st);
                tqllm_cuda::ds41_swa_write_ring(vkv1, d_r1, D, ring_cap, cap_pos, T, st, true, d_pos);
                tqllm_cuda::ds41_rope_tail(vik1, 1, idx_d, rd, d_freqs, cap_pos, ratio, false, n_comp_rows, st, d_pos, ratio);
                tqllm_cuda::ds41_rope_tail(vlat1, 1, D, rd, d_freqs, cap_pos, ratio, false, n_comp_rows, st, d_pos, ratio);
                tqllm_cuda::ds41_ckv_write_fp4(vlat1, vik1, d_c1, d_k1, D, idx_d, 0, n_comp_rows, st, d_pos, ratio);
                tqllm_cuda::ds41_rope_tail(viq1, idx_h, idx_d, rd, d_freqs, cap_pos, 1, false, T, st, d_pos, 0);
                tqllm_cuda::ds41_fp4_round(viq1, T * idx_h, idx_d, 32, false, st);
                tqllm_cuda::ds41_indexer_select(viq1, viw, d_k1, vm1, vm1, vid1, vcnt1, vsc1, vbm1,
                                                idx_h, idx_d, top_k, cand_blk, v_cand_topk, true, false, ratio, cap_pos,
                                                v_max_valid, v_stride_blk, T, st, v_stride_blk, true, true, d_pos, v_max_valid);
                tqllm_cuda::ds41_sparse_attn(vq1, d_sinks, d_r1, d_c1, vid1, vcnt1, vo1,
                                             nh, D, win, ring_cap, cap_pos, top_k, scale, true, T, st,
                                             vsp1, v_splits, true, true, d_pos);
                tqllm_cuda::ds41_rope_tail(vo1, nh, D, rd, d_freqs, cap_pos, 1, true, T, st, d_pos, 0);
            });
            cudaGraphExec_t vexec = tqllm::instantiate_graph(vraw);

            std::vector<uint32_t> out0(hq3.size()), out1(hq3.size());
            for (int delta : {0, 2, 4}) {
                const int pos = cap_pos + delta;
                const int row = pos / ratio;
                check(cudaMemcpyAsync(vq0, hq3.data(), hq3.size() * sizeof(float), cudaMemcpyHostToDevice, st));
                check(cudaMemcpyAsync(vq1, hq3.data(), hq3.size() * sizeof(float), cudaMemcpyHostToDevice, st));
                check(cudaMemcpyAsync(vkv0, hkv3.data(), hkv3.size() * sizeof(float), cudaMemcpyHostToDevice, st));
                check(cudaMemcpyAsync(vkv1, hkv3.data(), hkv3.size() * sizeof(float), cudaMemcpyHostToDevice, st));
                check(cudaMemcpyAsync(vlat0, hlat3.data(), hlat3.size() * sizeof(float), cudaMemcpyHostToDevice, st));
                check(cudaMemcpyAsync(vlat1, hlat3.data(), hlat3.size() * sizeof(float), cudaMemcpyHostToDevice, st));
                check(cudaMemcpyAsync(vik0, hik3.data(), hik3.size() * sizeof(float), cudaMemcpyHostToDevice, st));
                check(cudaMemcpyAsync(vik1, hik3.data(), hik3.size() * sizeof(float), cudaMemcpyHostToDevice, st));
                check(cudaMemcpyAsync(viq0, hiq3.data(), hiq3.size() * sizeof(float), cudaMemcpyHostToDevice, st));
                check(cudaMemcpyAsync(viq1, hiq3.data(), hiq3.size() * sizeof(float), cudaMemcpyHostToDevice, st));

                tqllm_cuda::ds41_rope_tail(vq0, nh, D, rd, d_freqs, pos, 1, false, T, st);
                tqllm_cuda::ds41_rope_tail(vkv0, 1, D, rd, d_freqs, pos, 1, false, T, st);
                tqllm_cuda::ds41_fp8_round(vkv0, T, D, st);
                tqllm_cuda::ds41_swa_write_ring(vkv0, d_r0, D, ring_cap, pos, T, st, true);
                tqllm_cuda::ds41_rope_tail(vik0, 1, idx_d, rd, d_freqs, row * ratio, ratio, false, n_comp_rows, st);
                tqllm_cuda::ds41_rope_tail(vlat0, 1, D, rd, d_freqs, row * ratio, ratio, false, n_comp_rows, st);
                tqllm_cuda::ds41_ckv_write_fp4(vlat0, vik0, d_c0, d_k0, D, idx_d, row, n_comp_rows, st);
                tqllm_cuda::ds41_rope_tail(viq0, idx_h, idx_d, rd, d_freqs, pos, 1, false, T, st);
                tqllm_cuda::ds41_fp4_round(viq0, T * idx_h, idx_d, 32, false, st);
                tqllm_cuda::ds41_indexer_select(viq0, viw, d_k0, vm0, vm0, vid0, vcnt0, vsc0, vbm0,
                                                idx_h, idx_d, top_k, cand_blk, v_cand_topk, true, false, ratio, pos,
                                                v_max_valid, v_stride_blk, T, st, v_stride_blk, true, true);
                tqllm_cuda::ds41_sparse_attn(vq0, d_sinks, d_r0, d_c0, vid0, vcnt0, vo0,
                                             nh, D, win, ring_cap, pos, top_k, scale, true, T, st,
                                             vsp0, v_splits, true, true);
                tqllm_cuda::ds41_rope_tail(vo0, nh, D, rd, d_freqs, pos, 1, true, T, st);

                *h_pos = pos;
                check(cudaMemcpyAsync(d_pos, h_pos, sizeof(int), cudaMemcpyHostToDevice, st));
                check(cudaGraphLaunch(vexec, st));
                check(cudaStreamSynchronize(st));

                check(cudaMemcpy(out0.data(), vo0, out0.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                check(cudaMemcpy(out1.data(), vo1, out1.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                if (out0 != out1)
                    throw std::runtime_error("verify T=3 d_pos CUDA graph replay differs from eager at pos=" + std::to_string(pos));
            }
            check(cudaGraphExecDestroy(vexec));
        }

        check(cudaFree(vq0)); check(cudaFree(vq1)); check(cudaFree(vkv0)); check(cudaFree(vkv1));
        check(cudaFree(vlat0)); check(cudaFree(vlat1)); check(cudaFree(vik0)); check(cudaFree(vik1));
        check(cudaFree(viq0)); check(cudaFree(viq1)); check(cudaFree(viw));
        check(cudaFree(vsc0)); check(cudaFree(vsc1)); check(cudaFree(vbm0)); check(cudaFree(vbm1));
        check(cudaFree(vsp0)); check(cudaFree(vsp1)); check(cudaFree(vo0)); check(cudaFree(vo1));
        check(cudaFree(vm0)); check(cudaFree(vm1));
        check(cudaFree(vid0)); check(cudaFree(vid1)); check(cudaFree(vcnt0)); check(cudaFree(vcnt1));
    }

    check(cudaGraphExecDestroy(exec));
    check(cudaStreamDestroy(st));
    check(cudaFree(d_freqs)); check(cudaFree(d_sinks)); check(cudaFree(d_q0)); check(cudaFree(d_q1));
    check(cudaFree(d_kv0)); check(cudaFree(d_kv1)); check(cudaFree(d_lat0)); check(cudaFree(d_lat1));
    check(cudaFree(d_ik0)); check(cudaFree(d_ik1)); check(cudaFree(d_iq0)); check(cudaFree(d_iq1));
    check(cudaFree(d_iw)); check(cudaFree(d_sc0)); check(cudaFree(d_sc1)); check(cudaFree(d_bm0));
    check(cudaFree(d_bm1)); check(cudaFree(d_sp0)); check(cudaFree(d_sp1)); check(cudaFree(d_o0));
    check(cudaFree(d_o1)); check(cudaFree(d_ring_tmp)); check(cudaFree(d_ckv_tmp)); check(cudaFree(d_ik_tmp));
    check(cudaFree(d_r0)); check(cudaFree(d_r1)); check(cudaFree(d_c0)); check(cudaFree(d_c1));
    check(cudaFree(d_k0)); check(cudaFree(d_k1)); check(cudaFree(d_m0)); check(cudaFree(d_m1));
    check(cudaFree(d_id0)); check(cudaFree(d_id1)); check(cudaFree(d_cnt0)); check(cudaFree(d_cnt1));
    check(cudaFree(d_pos)); check(cudaFreeHost(h_pos));
}

void test_iq_vec_matvec() {
    if (!tqllm::has_mma_m16n8()) return;
    struct TiledGuard {
        bool prev;
        explicit TiledGuard(bool on) : prev(tqllm_cuda::is_tiled_experts()) { tqllm_cuda::set_tiled_experts(on); }
        ~TiledGuard() { tqllm_cuda::set_tiled_experts(prev); }
    };
    struct ExpertMtGuard {
        int fmt, prev;
        ExpertMtGuard(int f, int mt) : fmt(f), prev(tqllm_cuda::get_expert_mt(f)) { tqllm_cuda::set_expert_mt(f, mt); }
        ~ExpertMtGuard() { tqllm_cuda::set_expert_mt(fmt, prev); }
    };

    auto run_fmt = [](uint32_t ggml_type, int u4h_fmt, int bpb, int rows, int cols, int topk, bool test_tiled) {
        const auto *wf = tqllm::expert_weight_format(ggml_type);
        if (!wf) throw std::runtime_error("test_iq_vec_matvec: missing weight format");
        const int n_exp = 3;
        const size_t blk_bytes = (ggml_type == tqllm::GGML_IQ1_S) ? 50u : 66u;
        const size_t raw_bytes = size_t(rows) * size_t(cols / 256) * blk_bytes;
        const size_t w_stride = wf->row_bytes(cols) * size_t(rows);
        const size_t aux_stride = wf->aux_row_bytes(cols) * size_t(rows);
        std::mt19937 rng(uint32_t(12345 + ggml_type * 97 + rows * 7 + cols));

        std::vector<char> ha_w(size_t(n_exp) * w_stride), ha_aux(size_t(n_exp) * aux_stride);
        std::vector<char> hb_w(size_t(n_exp) * w_stride), hb_aux(size_t(n_exp) * aux_stride);
        std::vector<char> raw(raw_bytes);
        const tqllm::WeightFormat *rt_fmt = nullptr;
        uint32_t rt_type = ggml_type;
        auto fill_bank = [&](std::vector<char> &bw, std::vector<char> &ba) {
            for (int e = 0; e < n_exp; ++e) {
                for (size_t i = 0; i < raw_bytes; ++i) raw[i] = char(rng() & 0xFFu);
                // Keep fp16 superblock scale d moderate (exponent 10..15 -> 2^-5..1) to avoid overflow in random bytes.
                for (size_t b = 0; b < raw_bytes; b += blk_bytes) {
                    const uint16_t d = uint16_t(((10u + (rng() % 5u)) << 10) | (rng() & 0x3FFu));
                    std::memcpy(raw.data() + b, &d, 2);
                }
                tqllm::Mat m{};
                if (!wf->load_into(raw.data(), raw.size(), rows, cols,
                                   bw.data() + size_t(e) * w_stride, w_stride,
                                   ba.data() + size_t(e) * aux_stride, aux_stride, m))
                    throw std::runtime_error("test_iq_vec_matvec: load_into failed");
                rt_fmt = m.fmt;
                rt_type = m.type;
            }
        };
        fill_bank(ha_w, ha_aux);
        fill_bank(hb_w, hb_aux);

        uint8_t *d_wa = nullptr, *d_wb = nullptr, *d_auxa = nullptr, *d_auxb = nullptr;
        __half *d_x = nullptr, *d_xbig = nullptr;
        __nv_bfloat16 *d_ya1 = nullptr, *d_yb1 = nullptr, *d_ya2 = nullptr, *d_yb2 = nullptr, *d_ref = nullptr;
        int *d_ids = nullptr;
        check(cudaMalloc(&d_wa, ha_w.size())); check(cudaMalloc(&d_wb, hb_w.size()));
        check(cudaMalloc(&d_auxa, ha_aux.size())); check(cudaMalloc(&d_auxb, hb_aux.size()));
        check(cudaMalloc(&d_x, size_t(topk) * cols * sizeof(__half)));
        check(cudaMalloc(&d_xbig, size_t(cols) * sizeof(__half)));
        check(cudaMalloc(&d_ya1, size_t(topk) * rows * sizeof(__nv_bfloat16)));
        check(cudaMalloc(&d_yb1, size_t(topk) * rows * sizeof(__nv_bfloat16)));
        check(cudaMalloc(&d_ya2, size_t(topk) * rows * sizeof(__nv_bfloat16)));
        check(cudaMalloc(&d_yb2, size_t(topk) * rows * sizeof(__nv_bfloat16)));
        check(cudaMalloc(&d_ref, size_t(rows) * sizeof(__nv_bfloat16)));
        check(cudaMalloc(&d_ids, size_t(topk) * sizeof(int)));
        check(cudaMemcpy(d_wa, ha_w.data(), ha_w.size(), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_wb, hb_w.data(), hb_w.size(), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_auxa, ha_aux.data(), ha_aux.size(), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_auxb, hb_aux.data(), hb_aux.size(), cudaMemcpyHostToDevice));

        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        std::vector<__half> hx(size_t(topk) * cols);
        std::vector<__half> hxbig(static_cast<size_t>(cols));
        for (__half &v : hx) v = __float2half_rn(dist(rng));
        for (__half &v : hxbig) v = __float2half_rn(dist(rng) * 8000.0f);
        check(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(__half), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_xbig, hxbig.data(), hxbig.size() * sizeof(__half), cudaMemcpyHostToDevice));

        std::vector<int> h_ids(static_cast<size_t>(topk));
        for (int g = 0; g < topk; ++g) h_ids[size_t(g)] = (g == 1 && topk > 2) ? -1 : (g % n_exp);
        check(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int), cudaMemcpyHostToDevice));

        // Pre-fill sentinel to verify ids[g] == -1 leaves output untouched.
        std::vector<uint16_t> sentinel(size_t(topk) * rows, 0x1234u);
        check(cudaMemcpy(d_ya1, sentinel.data(), sentinel.size() * 2, cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_yb1, sentinel.data(), sentinel.size() * 2, cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_ya2, sentinel.data(), sentinel.size() * 2, cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_yb2, sentinel.data(), sentinel.size() * 2, cudaMemcpyHostToDevice));

        // First verify default non-DS41 path (expert_mt == 1) stays 100% bitwise identical to dense rt_fmt->matvec.
        {
            TiledGuard untiled(false);
            ExpertMtGuard default_mt(u4h_fmt, 1);
            tqllm_cuda::k_expert_matvec(u4h_fmt, d_wa, d_auxa, d_x, d_ya1, rows, cols, d_ids, 1, 1, true, nullptr);
            tqllm::Mat dense_a{d_wa + size_t(h_ids[0]) * w_stride, rt_type, rows, cols,
                               d_auxa + size_t(h_ids[0]) * aux_stride, rt_fmt};
            rt_fmt->matvec(dense_a, d_x, d_ref, 1, nullptr);
            check(cudaDeviceSynchronize());
            std::vector<uint16_t> def_got(static_cast<size_t>(rows)), def_ref(static_cast<size_t>(rows));
            check(cudaMemcpy(def_got.data(), d_ya1, def_got.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(def_ref.data(), d_ref, def_ref.size() * 2, cudaMemcpyDeviceToHost));
            if (def_got != def_ref)
                throw std::runtime_error("test_iq_vec_matvec: default expert_mt==1 broke bitwise dense parity");
        }

        // Now opt into DS41 T=1 vector-dot path (expert_mt == 2) and test all invariants.
        ExpertMtGuard ds41_mt(u4h_fmt, 2);
        check(cudaMemcpy(d_ya1, sentinel.data(), sentinel.size() * 2, cudaMemcpyHostToDevice));
        {
            TiledGuard untiled(false);
            tqllm_cuda::k_expert_matvec(u4h_fmt, d_wa, d_auxa, d_x, d_ya1, rows, cols, d_ids, 1, topk, false, nullptr);
            tqllm_cuda::k_expert_matvec(u4h_fmt, d_wb, d_auxb, d_x, d_yb1, rows, cols, d_ids, 1, topk, false, nullptr);
            tqllm_cuda::k_expert_matvec2(u4h_fmt, d_wa, d_auxa, d_wb, d_auxb, d_x, d_ya2, d_yb2, rows, cols, d_ids, 1, topk, nullptr);
            check(cudaDeviceSynchronize());
        }
        std::vector<uint16_t> ya1(sentinel.size()), yb1(sentinel.size()), ya2(sentinel.size()), yb2(sentinel.size());
        check(cudaMemcpy(ya1.data(), d_ya1, ya1.size() * 2, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(yb1.data(), d_yb1, yb1.size() * 2, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(ya2.data(), d_ya2, ya2.size() * 2, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(yb2.data(), d_yb2, yb2.size() * 2, cudaMemcpyDeviceToHost));
        if (ya1 != ya2 || yb1 != yb2)
            throw std::runtime_error("test_iq_vec_matvec: k_expert_matvec2 != 2x k_expert_matvec bitwise");
        if (topk > 2) {
            for (int r = 0; r < rows; ++r)
                if (ya1[size_t(rows) + r] != 0x1234u || yb2[size_t(rows) + r] != 0x1234u)
                    throw std::runtime_error("test_iq_vec_matvec: ids[g]==-1 overwrote sentinel");
        }

        // Check per_expert_input=true accuracy vs dense wf->matvec on expert h_ids[0].
        {
            TiledGuard untiled(false);
            tqllm_cuda::k_expert_matvec(u4h_fmt, d_wa, d_auxa, d_x, d_ya1, rows, cols, d_ids, 1, topk, true, nullptr);
            tqllm::Mat dense_a{d_wa + size_t(h_ids[0]) * w_stride, rt_type, rows, cols,
                               d_auxa + size_t(h_ids[0]) * aux_stride, rt_fmt};
            rt_fmt->matvec(dense_a, d_x, d_ref, 1, nullptr);
            check(cudaDeviceSynchronize());
        }
        std::vector<__nv_bfloat16> h_got(static_cast<size_t>(rows));
        std::vector<__nv_bfloat16> h_ref(static_cast<size_t>(rows));
        check(cudaMemcpy(h_got.data(), d_ya1, size_t(rows) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(h_ref.data(), d_ref, size_t(rows) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        double sq_err = 0.0, sq_ref = 0.0;
        for (int r = 0; r < rows; ++r) {
            const float g = __bfloat162float(h_got[size_t(r)]);
            const float rf = __bfloat162float(h_ref[size_t(r)]);
            if (!std::isfinite(g)) throw std::runtime_error("test_iq_vec_matvec: non-finite output");
            const double d = double(g) - double(rf);
            sq_err += d * d;
            sq_ref += double(rf) * double(rf);
        }
        const double rrmse = std::sqrt(sq_err / std::max(1e-20, sq_ref));
        if (!(rrmse < 3.5e-3))
            throw std::runtime_error("test_iq_vec_matvec: rel_rmse=" + std::to_string(rrmse) + " exceeded 3.5e-3");

        // Extreme magnitude FP32 overflow fallback check: |x| ~ 8000 must remain finite and accurate.
        {
            TiledGuard untiled(false);
            tqllm_cuda::k_expert_matvec(u4h_fmt, d_wa, d_auxa, d_xbig, d_ya1, rows, cols, d_ids, 1, 1, true, nullptr);
            tqllm::Mat dense_a{d_wa + size_t(h_ids[0]) * w_stride, rt_type, rows, cols,
                               d_auxa + size_t(h_ids[0]) * aux_stride, rt_fmt};
            rt_fmt->matvec(dense_a, d_xbig, d_ref, 1, nullptr);
            check(cudaDeviceSynchronize());
        }
        check(cudaMemcpy(h_got.data(), d_ya1, size_t(rows) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(h_ref.data(), d_ref, size_t(rows) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        double big_err = 0.0, big_ref = 0.0;
        for (int r = 0; r < rows; ++r) {
            const float g = __bfloat162float(h_got[size_t(r)]);
            const float rf = __bfloat162float(h_ref[size_t(r)]);
            if (!std::isfinite(g)) throw std::runtime_error("test_iq_vec_matvec: FP32 overflow fallback produced NaN/Inf");
            const double d = double(g) - double(rf);
            big_err += d * d;
            big_ref += double(rf) * double(rf);
        }
        if (!(std::sqrt(big_err / std::max(1e-20, big_ref)) < 5e-3))
            throw std::runtime_error("test_iq_vec_matvec: extreme magnitude fallback accuracy mismatch");

        // Tiny activation check (2^-20): range-aware IQ2 prescale must not underflow small finite inputs to 0.
        if (ggml_type == tqllm::GGML_IQ2_XXS) {
            std::vector<__half> h_tiny(size_t(cols), __float2half_rn(9.53674316e-7f));  // 2^-20
            check(cudaMemcpy(d_xbig, h_tiny.data(), size_t(cols) * sizeof(__half), cudaMemcpyHostToDevice));
            {
                TiledGuard untiled(false);
                tqllm_cuda::k_expert_matvec(u4h_fmt, d_wa, d_auxa, d_xbig, d_ya1, rows, cols, d_ids, 1, 1, true, nullptr);
                tqllm::Mat dense_a{d_wa + size_t(h_ids[0]) * w_stride, rt_type, rows, cols,
                                   d_auxa + size_t(h_ids[0]) * aux_stride, rt_fmt};
                rt_fmt->matvec(dense_a, d_xbig, d_ref, 1, nullptr);
                check(cudaDeviceSynchronize());
            }
            check(cudaMemcpy(h_got.data(), d_ya1, size_t(rows) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(h_ref.data(), d_ref, size_t(rows) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            double t_err = 0.0, t_ref = 0.0;
            for (int r = 0; r < rows; ++r) {
                const float g = __bfloat162float(h_got[size_t(r)]), rf = __bfloat162float(h_ref[size_t(r)]);
                t_err += double(g - rf) * double(g - rf);
                t_ref += double(rf) * double(rf);
            }
            if (!(t_ref > 0.0 && std::sqrt(t_err / t_ref) < 5e-3))
                throw std::runtime_error("test_iq_vec_matvec: tiny activation underflow regression");
        }

        // Tiled vs untiled bitwise parity (16x4 tiled bank layout).
        if (test_tiled) {
            tqllm_cuda::tile_expert_rows_device(reinterpret_cast<char *>(d_wa), n_exp, rows, cols, bpb, nullptr);
            tqllm_cuda::tile_expert_rows_device(reinterpret_cast<char *>(d_wb), n_exp, rows, cols, bpb, nullptr);
            std::vector<uint16_t> ta2(sentinel.size()), tb2(sentinel.size());
            check(cudaMemcpy(d_ya2, sentinel.data(), sentinel.size() * 2, cudaMemcpyHostToDevice));
            check(cudaMemcpy(d_yb2, sentinel.data(), sentinel.size() * 2, cudaMemcpyHostToDevice));
            {
                TiledGuard tiled_on(true);
                tqllm_cuda::k_expert_matvec2(u4h_fmt, d_wa, d_auxa, d_wb, d_auxb, d_x, d_ya2, d_yb2, rows, cols, d_ids, 1, topk, nullptr);
                check(cudaDeviceSynchronize());
            }
            check(cudaMemcpy(ta2.data(), d_ya2, ta2.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(tb2.data(), d_yb2, tb2.size() * 2, cudaMemcpyDeviceToHost));
            if (ta2 != ya2 || tb2 != yb2)
                throw std::runtime_error("test_iq_vec_matvec: tiled != untiled bitwise");
        }

        check(cudaFree(d_wa)); check(cudaFree(d_wb)); check(cudaFree(d_auxa)); check(cudaFree(d_auxb));
        check(cudaFree(d_x)); check(cudaFree(d_xbig)); check(cudaFree(d_ya1)); check(cudaFree(d_yb1));
        check(cudaFree(d_ya2)); check(cudaFree(d_yb2)); check(cudaFree(d_ref)); check(cudaFree(d_ids));
    };

    run_fmt(tqllm::GGML_IQ1_S, 11, 4, 256, 1024, 4, true);
    run_fmt(tqllm::GGML_IQ1_S, 11, 4, 77, 1024, 2, false);
    run_fmt(tqllm::GGML_IQ2_XXS, 8, 8, 256, 1024, 4, true);
    run_fmt(tqllm::GGML_IQ2_XXS, 8, 8, 77, 1024, 2, false);
}

void test_iq_dedup_matvec() {
    if (!tqllm::has_mma_m16n8()) return;
    struct TiledGuard {
        bool prev = tqllm_cuda::is_tiled_experts();
        explicit TiledGuard(bool on) { tqllm_cuda::set_tiled_experts(on); }
        ~TiledGuard() { tqllm_cuda::set_tiled_experts(prev); }
    };
    struct ExpertMtGuard {
        int fmt = 0, prev = 0;
        ExpertMtGuard(int f, int mt) : fmt(f), prev(tqllm_cuda::get_expert_mt(f)) { tqllm_cuda::set_expert_mt(f, mt); }
        ~ExpertMtGuard() { tqllm_cuda::set_expert_mt(fmt, prev); }
    };
    auto run_dedup = [](uint32_t ggml_type, int u4h_fmt, int bpb, int rows, int cols, bool test_tiled) {
        constexpr int n_exp = 5, n_tok = 5, K = 3, total_asg = n_tok * K;
        const tqllm::WeightFormat *wf = tqllm::expert_weight_format(ggml_type);
        if (!wf || !wf->has_load_into())
            throw std::runtime_error("test_iq_dedup_matvec: format missing load_into");
        const size_t raw_bytes = size_t(rows) * size_t(cols / 256) * size_t(ggml_type == tqllm::GGML_IQ1_S ? 50 : 66);
        const size_t w_stride = wf->row_bytes(cols) * size_t(rows);
        const size_t aux_stride = wf->aux_row_bytes(cols) * size_t(rows);
        std::mt19937 rng(uint32_t(ggml_type * 1009 + rows * 7 + cols));
        std::vector<uint8_t> ha_w(size_t(n_exp) * w_stride), hb_w(size_t(n_exp) * w_stride);
        std::vector<uint8_t> ha_aux(size_t(n_exp) * aux_stride), hb_aux(size_t(n_exp) * aux_stride);
        std::vector<uint8_t> raw(raw_bytes);
        uint32_t rt_type = 0;
        const tqllm::WeightFormat *rt_fmt = nullptr;
        auto fill_raw = [&]() {
            const size_t bsz = ggml_type == tqllm::GGML_IQ1_S ? 50u : 66u;
            for (size_t i = 0; i < raw.size(); ++i) raw[i] = uint8_t(rng() & 0xFFu);
            for (size_t off = 0; off < raw.size(); off += bsz) {
                const uint16_t d = uint16_t(0x3400u + (rng() & 0x03FFu));
                raw[off] = uint8_t(d & 0xFFu);
                raw[off + 1] = uint8_t(d >> 8);
            }
        };
        for (int e = 0; e < n_exp; ++e) {
            tqllm::Mat ma{}, mb{};
            fill_raw();
            if (!wf->load_into(reinterpret_cast<const char *>(raw.data()), raw.size(), rows, cols,
                               ha_w.data() + size_t(e) * w_stride, w_stride,
                               ha_aux.data() + size_t(e) * aux_stride, aux_stride, ma))
                throw std::runtime_error("test_iq_dedup_matvec: load_into A failed");
            fill_raw();
            if (!wf->load_into(reinterpret_cast<const char *>(raw.data()), raw.size(), rows, cols,
                               hb_w.data() + size_t(e) * w_stride, w_stride,
                               hb_aux.data() + size_t(e) * aux_stride, aux_stride, mb))
                throw std::runtime_error("test_iq_dedup_matvec: load_into B failed");
            rt_type = ma.type;
            rt_fmt = ma.fmt;
        }
        if (!rt_fmt || !rt_fmt->has_expert_dedup())
            throw std::runtime_error("test_iq_dedup_matvec: runtime format missing has_expert_dedup");

        uint8_t *d_wa = nullptr, *d_wb = nullptr, *d_auxa = nullptr, *d_auxb = nullptr;
        __half *d_x = nullptr;
        __nv_bfloat16 *d_ref_a = nullptr, *d_ref_b = nullptr, *d_ded_a = nullptr, *d_ded_b = nullptr;
        __nv_bfloat16 *d_pair_a = nullptr, *d_pair_b = nullptr;
        int *d_ids = nullptr, *d_dmap = nullptr;
        check(cudaMalloc(&d_wa, ha_w.size())); check(cudaMalloc(&d_wb, hb_w.size()));
        check(cudaMalloc(&d_auxa, ha_aux.size())); check(cudaMalloc(&d_auxb, hb_aux.size()));
        check(cudaMalloc(&d_x, size_t(n_tok) * cols * sizeof(__half)));
        check(cudaMalloc(&d_ref_a, size_t(total_asg) * rows * sizeof(__nv_bfloat16)));
        check(cudaMalloc(&d_ref_b, size_t(total_asg) * rows * sizeof(__nv_bfloat16)));
        check(cudaMalloc(&d_ded_a, size_t(total_asg) * rows * sizeof(__nv_bfloat16)));
        check(cudaMalloc(&d_ded_b, size_t(total_asg) * rows * sizeof(__nv_bfloat16)));
        check(cudaMalloc(&d_pair_a, size_t(total_asg) * rows * sizeof(__nv_bfloat16)));
        check(cudaMalloc(&d_pair_b, size_t(total_asg) * rows * sizeof(__nv_bfloat16)));
        check(cudaMalloc(&d_ids, size_t(total_asg) * sizeof(int)));
        check(cudaMemcpy(d_wa, ha_w.data(), ha_w.size(), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_wb, hb_w.data(), hb_w.size(), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_auxa, ha_aux.data(), ha_aux.size(), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_auxb, hb_aux.data(), hb_aux.size(), cudaMemcpyHostToDevice));

        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        std::vector<__half> hx(size_t(n_tok) * cols);
        for (__half &v : hx) v = __float2half_rn(dist(rng));
        check(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(__half), cudaMemcpyHostToDevice));

        // 5 tokens x 3 experts with heavy expert sharing (groups of 1..5 tokens per expert).
        const std::vector<int> h_ids = {0, 1, 2, 0, 2, 3, 0, 1, 4, 0, 2, 1, 0, 3, 2};
        const std::vector<uint8_t> h_missed(total_asg, 0);
        const auto dp = tqllm::ds41_build_verify_dedup_maps(h_ids, h_missed, n_tok, K);
        check(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
        check(cudaMalloc(&d_dmap, dp.gu_map.size() * sizeof(int)));
        check(cudaMemcpy(d_dmap, dp.gu_map.data(), dp.gu_map.size() * sizeof(int), cudaMemcpyHostToDevice));

        tqllm::Mat mat_a{d_wa, rt_type, rows, cols, d_auxa, rt_fmt};
        tqllm::Mat mat_b{d_wb, rt_type, rows, cols, d_auxb, rt_fmt};

        auto run_and_compare = [&](bool tiled, int mt_mode) {
            TiledGuard tg(tiled);
            ExpertMtGuard mt_def(u4h_fmt, mt_mode);
            // Reference: non-dedup matvec writes row a = 0..total_asg-1 directly (u4h_matvec_k for mt=1, iq_vec for mt=2).
            rt_fmt->expert_matvec(mat_a, d_x, d_ref_a, rows, d_ids, n_tok, K, false, nullptr);
            rt_fmt->expert_matvec(mat_b, d_x, d_ref_b, rows, d_ids, n_tok, K, false, nullptr);
            // Dedup single & paired write to compact index `idx = gu_map[2 + 8 + c]`.
            rt_fmt->expert_matvec_dedup(mat_a, d_x, d_ded_a, rows, d_dmap, dp.hit_groups, nullptr);
            rt_fmt->expert_matvec_dedup(mat_b, d_x, d_ded_b, rows, d_dmap, dp.hit_groups, nullptr);
            rt_fmt->expert_matvec_dedup2(mat_a, mat_b, d_x, d_pair_a, d_pair_b, rows, d_dmap, dp.hit_groups, nullptr);
            check(cudaDeviceSynchronize());

            std::vector<uint16_t> ra(size_t(total_asg) * rows), rb(size_t(total_asg) * rows);
            std::vector<uint16_t> da(size_t(total_asg) * rows), db(size_t(total_asg) * rows);
            std::vector<uint16_t> pa(size_t(total_asg) * rows), pb(size_t(total_asg) * rows);
            check(cudaMemcpy(ra.data(), d_ref_a, ra.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(rb.data(), d_ref_b, rb.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(da.data(), d_ded_a, da.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(db.data(), d_ded_b, db.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(pa.data(), d_pair_a, pa.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(pb.data(), d_pair_b, pb.size() * 2, cudaMemcpyDeviceToHost));
            if (da != pa || db != pb)
                throw std::runtime_error("test_iq_dedup_matvec: dedup2 != 2x dedup bitwise");
            for (int g = 0; g < dp.hit_groups; ++g) {
                const size_t base = size_t(g) * size_t(tqllm::kDs41VerifyDedupStride);
                const int cnt = dp.gu_map[base + 1];
                for (int c = 0; c < cnt; ++c) {
                    const int idx = dp.gu_map[base + 2 + size_t(tqllm::kDs41VerifyDedupCols) + size_t(c)];
                    const int asg = dp.dn_map[base + 2 + size_t(tqllm::kDs41VerifyDedupCols) + size_t(c)];
                    for (int r = 0; r < rows; ++r) {
                        if (da[size_t(idx) * rows + r] != ra[size_t(asg) * rows + r] ||
                            db[size_t(idx) * rows + r] != rb[size_t(asg) * rows + r])
                            throw std::runtime_error("test_iq_dedup_matvec: dedup != non-dedup bitwise");
                    }
                }
            }
        };

        run_and_compare(false, 1);
        run_and_compare(false, 2);
        // Mixed-range token activations under mt=2 (|x| <= 1.5 on tokens 0,1,3,4 and |x| ~ 512 > 256 on token 2)
        // verify warp-shuffled per-token prescaling inside iq2xxs_vec_dedup_k stays bitwise exact.
        {
            std::vector<__half> hx_mix = hx;
            for (int c = 0; c < cols; ++c)
                hx_mix[2u * size_t(cols) + size_t(c)] = __float2half_rn(((c & 1) ? -1.0f : 1.0f) * (300.0f + float(c % 256)));
            check(cudaMemcpy(d_x, hx_mix.data(), hx_mix.size() * sizeof(__half), cudaMemcpyHostToDevice));
            run_and_compare(false, 2);
            check(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(__half), cudaMemcpyHostToDevice));
        }
        if (test_tiled) {
            tqllm_cuda::tile_expert_rows_device(reinterpret_cast<char *>(d_wa), n_exp, rows, cols, bpb, nullptr);
            tqllm_cuda::tile_expert_rows_device(reinterpret_cast<char *>(d_wb), n_exp, rows, cols, bpb, nullptr);
            run_and_compare(true, 1);
            run_and_compare(true, 2);
        }

        check(cudaFree(d_wa)); check(cudaFree(d_wb)); check(cudaFree(d_auxa)); check(cudaFree(d_auxb));
        check(cudaFree(d_x)); check(cudaFree(d_ref_a)); check(cudaFree(d_ref_b));
        check(cudaFree(d_ded_a)); check(cudaFree(d_ded_b)); check(cudaFree(d_pair_a)); check(cudaFree(d_pair_b));
        check(cudaFree(d_ids)); check(cudaFree(d_dmap));
    };

    run_dedup(tqllm::GGML_IQ1_S, 11, 4, 256, 1024, true);
    run_dedup(tqllm::GGML_IQ1_S, 11, 4, 77, 1024, false);
    run_dedup(tqllm::GGML_IQ2_XXS, 8, 8, 256, 1024, true);
    run_dedup(tqllm::GGML_IQ2_XXS, 8, 8, 77, 1024, false);
}

void test_fp16_swa_and_f32_math_parity() {
    // 1) ds41_hc_pre & ds41_hc_post float4 vs scalar (+1 unaligned offset forces scalar fallback): bitwise exact.
    auto check_hc_f4 = [](int hc, int H, int T) {
        std::mt19937 rng(uint32_t(777 + hc * 31 + H + T * 13));
        std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
        std::vector<float> hh(size_t(T) * hc * H), hy(size_t(T) * H);
        std::vector<float> hpre(size_t(T) * hc), hpost(size_t(T) * hc), hcomb(size_t(T) * hc * hc);
        for (float &v : hh) v = dist(rng);
        for (float &v : hy) v = dist(rng);
        for (float &v : hpre) v = dist(rng);
        for (float &v : hpost) v = dist(rng);
        for (float &v : hcomb) v = dist(rng);

        float *dh = nullptr, *dh_u = nullptr, *dy = nullptr, *dy_u = nullptr;
        float *dpre = nullptr, *dpost = nullptr, *dcomb = nullptr;
        float *do_pre0 = nullptr, *do_pre1 = nullptr, *do_post0 = nullptr, *do_post1 = nullptr;
        check(cudaMalloc(&dh, hh.size() * sizeof(float)));
        check(cudaMalloc(&dh_u, (hh.size() + 1) * sizeof(float)));
        check(cudaMalloc(&dy, hy.size() * sizeof(float)));
        check(cudaMalloc(&dy_u, (hy.size() + 1) * sizeof(float)));
        check(cudaMalloc(&dpre, hpre.size() * sizeof(float)));
        check(cudaMalloc(&dpost, hpost.size() * sizeof(float)));
        check(cudaMalloc(&dcomb, hcomb.size() * sizeof(float)));
        check(cudaMalloc(&do_pre0, hy.size() * sizeof(float)));
        check(cudaMalloc(&do_pre1, (hy.size() + 1) * sizeof(float)));
        check(cudaMalloc(&do_post0, hh.size() * sizeof(float)));
        check(cudaMalloc(&do_post1, (hh.size() + 1) * sizeof(float)));
        check(cudaMemcpy(dh, hh.data(), hh.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dh_u + 1, hh.data(), hh.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dy, hy.data(), hy.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dy_u + 1, hy.data(), hy.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dpre, hpre.data(), hpre.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dpost, hpost.data(), hpost.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dcomb, hcomb.data(), hcomb.size() * sizeof(float), cudaMemcpyHostToDevice));

        tqllm_cuda::ds41_hc_pre(dh, dpre, do_pre0, hc, H, T, nullptr);
        tqllm_cuda::ds41_hc_pre(dh_u + 1, dpre, do_pre1 + 1, hc, H, T, nullptr);
        tqllm_cuda::ds41_hc_post(dy, dh, dpost, dcomb, do_post0, hc, H, T, nullptr);
        tqllm_cuda::ds41_hc_post(dy_u + 1, dh_u + 1, dpost, dcomb, do_post1 + 1, hc, H, T, nullptr);
        check(cudaDeviceSynchronize());

        std::vector<uint32_t> p0(hy.size()), p1(hy.size()), q0(hh.size()), q1(hh.size());
        check(cudaMemcpy(p0.data(), do_pre0, p0.size() * 4, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(p1.data(), do_pre1 + 1, p1.size() * 4, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(q0.data(), do_post0, q0.size() * 4, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(q1.data(), do_post1 + 1, q1.size() * 4, cudaMemcpyDeviceToHost));
        check(cudaFree(dh)); check(cudaFree(dh_u)); check(cudaFree(dy)); check(cudaFree(dy_u));
        check(cudaFree(dpre)); check(cudaFree(dpost)); check(cudaFree(dcomb));
        check(cudaFree(do_pre0)); check(cudaFree(do_pre1)); check(cudaFree(do_post0)); check(cudaFree(do_post1));
        if (p0 != p1) throw std::runtime_error("ds41_hc_pre float4 != scalar bitwise");
        if (q0 != q1) throw std::runtime_error("ds41_hc_post float4 != scalar bitwise");
    };
    check_hc_f4(4, 5120, 1);
    check_hc_f4(4, 5120, 19);
    check_hc_f4(3, 512, 7);

    // 2) ds41_fp8_round bit-exactness vs CPU scalar reference across normal, subnormal, boundary, tie & huge values.
    {
        auto cpu_round_e4m3fn = [](float x) -> float {
            if (!std::isfinite(x)) return x;
            const float ax = std::min(std::fabs(x), 448.0f);
            float best = 0.0f;
            if (ax >= std::ldexp(1.0f, -6)) {
                int exp = 0;
                (void)std::frexp(ax, &exp);
                const int e = exp - 1;
                const float q = std::rint(std::ldexp(ax, 3 - e));
                best = std::min(std::ldexp(q, e - 3), 448.0f);
            } else {
                const float q = std::rint(std::ldexp(ax, 9));
                best = std::ldexp(q, -9);
            }
            return std::copysign(best, x);
        };
        constexpr int rows = 8, cols = 64, N = rows * cols;
        std::mt19937 rng(8888);
        std::uniform_real_distribution<float> dist(-30.0f, 30.0f);
        std::vector<float> hx(N);
        for (int i = 0; i < N; ++i) hx[i] = dist(rng);
        // Special block 0: subnormals, +-0, exact E4M3 half-way ties, exact powers of 2.
        const float specials[16] = {
            0.0f, -0.0f, 1e-6f, -1e-6f, 0.0009765625f, 0.001953125f, 0.015625f, -0.015625f,
            0.0166015625f, 0.017578125f, 1.0625f, 1.1875f, 447.9f, -448.0f, 448.0f, -0.5f,
        };
        for (int i = 0; i < 16; ++i) hx[i] = specials[i];
        // Special block 1: all tiny (< 1e-4 floor).
        for (int i = 32; i < 64; ++i) hx[i] = float(i - 48) * 1e-7f;
        // Special block 2: huge values (near 1e20).
        for (int i = 64; i < 96; ++i) hx[i] = dist(rng) * 1e18f;

        std::vector<float> ref = hx;
        for (int b = 0; b < N / 32; ++b) {
            float *p = ref.data() + b * 32;
            float amax = 1e-4f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(p[i]));
            const float q = amax / 448.0f;
            uint32_t qu = 0;
            std::memcpy(&qu, &q, 4);
            const uint32_t su = (qu + 0x007FFFFFu) & 0x7F800000u;
            float s = 0.0f;
            std::memcpy(&s, &su, 4);
            for (int i = 0; i < 32; ++i)
                p[i] = cpu_round_e4m3fn(std::clamp(p[i] / s, -448.0f, 448.0f)) * s;
        }
        float *dx = nullptr;
        check(cudaMalloc(&dx, N * sizeof(float)));
        check(cudaMemcpy(dx, hx.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        tqllm_cuda::ds41_fp8_round(dx, rows, cols, nullptr);
        check(cudaDeviceSynchronize());
        std::vector<uint32_t> got_b(N), ref_b(N);
        check(cudaMemcpy(got_b.data(), dx, N * 4, cudaMemcpyDeviceToHost));
        std::memcpy(ref_b.data(), ref.data(), N * 4);
        check(cudaFree(dx));
        if (got_b != ref_b) throw std::runtime_error("ds41_fp8_round IEEE-754 bit math mismatch vs CPU reference");
    }

    // 3-4) ds41_indexer_select: small ties+mask (top_k=32) & production scale (top_k=512, fast 2-pass + fallback).
    auto check_indexer_select = [](int top_k, int T, int pos0, int max_blocks_in, bool use_mask, int tie_end,
                                   uint32_t seed) {
        constexpr int idx_h = 32, idx_d = 128, cand_blk = 8, ratio = 1;
        const int max_valid = (pos0 + T) / ratio;
        const int stride_blk = (max_valid + cand_blk - 1) / cand_blk;
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        std::vector<float> h_iq(size_t(T) * idx_h * idx_d), h_iw(size_t(T) * idx_h), h_ik(size_t(max_valid) * idx_d);
        for (float &v : h_iq) v = dist(rng);
        for (float &v : h_iw) v = std::fabs(dist(rng)) + 0.1f;
        for (float &v : h_ik) v = dist(rng);
        const int tie_beg = (tie_end > 2000) ? 0 : 100;
        for (int k = tie_beg; k < tie_end; ++k)
            std::copy_n(h_ik.data() + size_t(tie_beg) * idx_d, idx_d, h_ik.data() + size_t(k) * idx_d);
        std::vector<uint8_t> h_mask(size_t(T) * stride_blk, 0);
        for (int t = 0; t < T; ++t)
            for (int b = 0; b < stride_blk; ++b)
                h_mask[size_t(t) * stride_blk + b] = uint8_t(top_k == 32 ? ((b % 4) == 0) : ((b % 3) != 0));

        float *d_iq = nullptr, *d_iw = nullptr, *d_ik = nullptr, *d_sc = nullptr, *d_bm = nullptr;
        uint8_t *d_m = nullptr;
        int *d_ids = nullptr, *d_cnt = nullptr;
        check(cudaMalloc(&d_iq, h_iq.size() * sizeof(float)));
        check(cudaMalloc(&d_iw, h_iw.size() * sizeof(float)));
        check(cudaMalloc(&d_ik, h_ik.size() * sizeof(float)));
        check(cudaMalloc(&d_sc, size_t(T) * max_valid * sizeof(float)));
        check(cudaMalloc(&d_bm, size_t(T) * stride_blk * sizeof(float)));
        check(cudaMalloc(&d_ids, size_t(T) * top_k * sizeof(int)));
        check(cudaMalloc(&d_cnt, size_t(T) * sizeof(int)));
        if (use_mask) {
            check(cudaMalloc(&d_m, h_mask.size()));
            check(cudaMemcpy(d_m, h_mask.data(), h_mask.size(), cudaMemcpyHostToDevice));
        }
        check(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * sizeof(float), cudaMemcpyHostToDevice));

        tqllm_cuda::ds41_indexer_select(d_iq, d_iw, d_ik, d_m, d_m, d_ids, d_cnt, d_sc, d_bm,
                                        idx_h, idx_d, top_k, cand_blk, max_blocks_in, false, use_mask, ratio,
                                        pos0, max_valid, stride_blk, T, nullptr, stride_blk, false, false);
        check(cudaDeviceSynchronize());
        std::vector<float> sc(size_t(T) * max_valid);
        std::vector<int> got_ids(size_t(T) * top_k), got_cnt(T);
        check(cudaMemcpy(sc.data(), d_sc, sc.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got_ids.data(), d_ids, got_ids.size() * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got_cnt.data(), d_cnt, got_cnt.size() * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaFree(d_iq)); check(cudaFree(d_iw)); check(cudaFree(d_ik)); check(cudaFree(d_sc));
        check(cudaFree(d_bm)); if (d_m) check(cudaFree(d_m)); check(cudaFree(d_ids)); check(cudaFree(d_cnt));

        for (int t = 0; t < T; ++t) {
            const int vlen = (pos0 + t + 1) / ratio;
            if (got_cnt[t] != top_k) throw std::runtime_error("indexer_select count mismatch");
            std::vector<int> idx(static_cast<size_t>(vlen));
            std::iota(idx.begin(), idx.end(), 0);
            const float *row = sc.data() + size_t(t) * max_valid;
            std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return row[a] > row[b]; });
            idx.resize(size_t(top_k));
            std::sort(idx.begin(), idx.end());
            for (int i = 0; i < top_k; ++i)
                if (got_ids[size_t(t) * top_k + i] != idx[size_t(i)])
                    throw std::runtime_error("indexer_select selected IDs differ from CPU sort");
        }
    };
    check_indexer_select(32, 5, 1020, 16, true, 260, 54321u);
    check_indexer_select(512, 4, 4096, 256, true, 300, 77777u);
    check_indexer_select(512, 4, 4096, 256, false, 3000, 88888u);
}

void test_dspark_kernels() {
    std::mt19937 rng(20261213);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // 1) ds41_dspark_swa_attn: D=64 and D=512, ring wrap, bidirectional block + SWA context + learned sinks.
    for (int D : {64, 512}) {
        for (int anchor_pos : {0, 3, 27}) {
            constexpr int nh = 12, win = 19, ring_cap = 23, B = 5;
            const float scale = 1.0f / std::sqrt(float(D));
            std::vector<float> h_q(size_t(B) * nh * D), h_sinks(nh), h_ring(size_t(ring_cap) * D), h_blk(size_t(B) * D);
            for (float &v : h_q) v = dist(rng);
            for (float &v : h_sinks) v = dist(rng);
            h_sinks[0] = -INFINITY;
            for (float &v : h_ring) v = dist(rng);
            for (float &v : h_blk) v = dist(rng);

            DevBuf dq, ds, dr, db, dout, dout_dev, dpos;
            auto *p_q = dq.upload(h_q);
            auto *p_s = ds.upload(h_sinks);
            auto *p_r = dr.upload(h_ring);
            auto *p_b = db.upload(h_blk);
            auto *p_o = dout.alloc<float>(h_q.size());
            auto *p_od = dout_dev.alloc<float>(h_q.size());
            auto *p_pos = dpos.upload(std::vector<int>{anchor_pos});
            tqllm_cuda::ds41_dspark_swa_attn(p_q, p_s, p_r, p_b, p_o, nh, D, win, ring_cap, anchor_pos, B, scale, nullptr);
            tqllm_cuda::ds41_dspark_swa_attn(p_q, p_s, p_r, p_b, p_od, nh, D, win, ring_cap, 9999, B, scale, nullptr, p_pos);
            check(cudaDeviceSynchronize());
            std::vector<float> got(h_q.size(), 0.0f), got_dev(h_q.size(), 0.0f);
            dout.download(got);
            dout_dev.download(got_dev);
            if (got != got_dev) throw std::runtime_error("ds41_dspark_swa_attn anchor_pos_dev mismatch");

            for (int t = 0; t < B; ++t) {
                const int ctx_lo = std::max(0, anchor_pos - win);
                const int n_ctx = std::max(0, anchor_pos - ctx_lo);
                const int n_tot = n_ctx + B;
                for (int h = 0; h < nh; ++h) {
                    const float *qh = h_q.data() + (size_t(t) * nh + h) * D;
                    std::vector<double> scores(static_cast<size_t>(n_tot));
                    double m = std::max(double(h_sinks[size_t(h)]), -1e30);
                    for (int k = 0; k < n_tot; ++k) {
                        const float *kv = (k < n_ctx)
                                              ? (h_ring.data() + size_t((ctx_lo + k) % ring_cap) * D)
                                              : (h_blk.data() + size_t(k - n_ctx) * D);
                        double dot = 0.0;
                        for (int d = 0; d < D; ++d) dot += double(qh[d]) * double(kv[d]);
                        scores[size_t(k)] = dot * double(scale);
                        m = std::max(m, scores[size_t(k)]);
                    }
                    double den = std::exp(double(h_sinks[size_t(h)]) - m);
                    std::vector<double> acc(size_t(D), 0.0);
                    for (int k = 0; k < n_tot; ++k) {
                        const double w = std::exp(scores[size_t(k)] - m);
                        den += w;
                        const float *kv = (k < n_ctx)
                                              ? (h_ring.data() + size_t((ctx_lo + k) % ring_cap) * D)
                                              : (h_blk.data() + size_t(k - n_ctx) * D);
                        for (int d = 0; d < D; ++d) acc[size_t(d)] += w * double(kv[d]);
                    }
                    const float *go = got.data() + (size_t(t) * nh + h) * D;
                    for (int d = 0; d < D; ++d) {
                        const float ref = den > 0.0 ? float(acc[size_t(d)] / den) : 0.0f;
                        if (!std::isfinite(go[d]) || std::fabs(go[d] - ref) > 2e-5f)
                            throw std::runtime_error("ds41_dspark_swa_attn mismatch");
                    }
                }
            }
        }
    }

    // 2) ds41_hc_collapse_into: weighted pre and uniform mean into strided destination.
    {
        constexpr int hc = 4, H = 320, n = 5, stride = 960, col_off = 320;
        std::vector<float> h_in(size_t(n) * hc * H), h_pre(size_t(n) * hc), h_dst(size_t(n) * stride, -7.0f);
        for (float &v : h_in) v = dist(rng);
        for (float &v : h_pre) v = dist(rng);
        for (bool use_pre : {true, false}) {
            DevBuf dh, dp, dd;
            auto *p_h = dh.upload(h_in);
            auto *p_p = dp.upload(h_pre);
            auto *p_d = dd.upload(h_dst);
            tqllm_cuda::ds41_hc_collapse_into(p_h, use_pre ? p_p : nullptr, p_d, col_off, stride, hc, H, n, nullptr);
            check(cudaDeviceSynchronize());
            std::vector<float> got(h_dst.size());
            dd.download(got);
            for (int t = 0; t < n; ++t) {
                for (int c = 0; c < stride; ++c) {
                    float ref = -7.0f;
                    if (c >= col_off && c < col_off + H) {
                        const int i = c - col_off;
                        double s = 0.0;
                        for (int k = 0; k < hc; ++k) {
                            const double w = use_pre ? double(h_pre[size_t(t) * hc + k]) : (1.0 / double(hc));
                            s += w * double(h_in[(size_t(t) * hc + k) * H + i]);
                        }
                        ref = float(s);
                    }
                    if (std::fabs(got[size_t(t) * stride + c] - ref) > 1e-5f)
                        throw std::runtime_error("ds41_hc_collapse_into mismatch");
                }
            }
        }
    }

    // 3) ds41_dspark_gather_row (BF16, FP16, FP32, and OOB clamp to zero), add_inplace, and conf_dot (zero + non-zero bias).
    {
        constexpr int rows = 16, width = 256;
        std::vector<float> h_src(size_t(rows) * width);
        for (float &v : h_src) v = dist(rng);
        std::vector<__nv_bfloat16> h_bf16(h_src.size());
        std::vector<__half> h_fp16(h_src.size());
        for (size_t i = 0; i < h_src.size(); ++i) {
            h_bf16[i] = __float2bfloat16(h_src[i]);
            h_fp16[i] = __float2half(h_src[i]);
        }
        DevBuf dbf, dfp, df32, did, dof, doh;
        auto *p_bf = dbf.upload(h_bf16);
        auto *p_fp = dfp.upload(h_fp16);
        auto *p_f32 = df32.upload(h_src);
        auto *p_of = dof.alloc<float>(width);
        auto *p_oh = doh.alloc<__half>(width);
        auto check_gather = [&](tqllm_cuda::DsparkRowType dtype, const void * tbl, auto decode_at) {
            for (int id : {0, 11, -1, rows}) {
                auto *p_id = did.upload(std::vector<int>{id});
                tqllm_cuda::ds41_dspark_gather_row(tbl, dtype, p_id, p_of, p_oh, rows, width, nullptr);
                check(cudaDeviceSynchronize());
                std::vector<float> gf(width);
                std::vector<__half> gh(width);
                dof.download(gf);
                doh.download(gh);
                for (int i = 0; i < width; ++i) {
                    const float ref = (id >= 0 && id < rows) ? decode_at(size_t(id) * width + i) : 0.0f;
                    if (std::fabs(gf[size_t(i)] - ref) > 1e-6f ||
                        std::fabs(__half2float(gh[size_t(i)]) - __half2float(__float2half(ref))) > 1e-5f)
                        throw std::runtime_error("ds41_dspark_gather_row mismatch");
                }
            }
        };
        check_gather(tqllm_cuda::DsparkRowType::BF16, p_bf, [&](size_t idx) { return __bfloat162float(h_bf16[idx]); });
        check_gather(tqllm_cuda::DsparkRowType::F16, p_fp, [&](size_t idx) { return __half2float(h_fp16[idx]); });
        check_gather(tqllm_cuda::DsparkRowType::F32, p_f32, [&](size_t idx) { return h_src[idx]; });

        // conf_dot (zero bias and non-zero bias)
        constexpr int H = 5120, R = 256;
        std::vector<float> h_a(H), h_cw(H + R), h_m(R);
        for (float &v : h_a) v = dist(rng);
        for (float &v : h_cw) v = dist(rng) * 0.02f;
        for (float &v : h_m) v = dist(rng);
        DevBuf da, dcw, dm, dp;
        auto *p_a = da.upload(h_a);
        auto *p_cw = dcw.upload(h_cw);
        auto *p_m = dm.upload(h_m);
        auto *p_prob = dp.alloc<float>(1);
        double dot = 0.0;
        for (int i = 0; i < H; ++i) dot += double(h_cw[size_t(i)]) * double(h_a[size_t(i)]);
        for (int i = 0; i < R; ++i) dot += double(h_cw[size_t(H + i)]) * double(h_m[size_t(i)]);
        for (float bias : {0.0f, -1.75f, 2.25f}) {
            tqllm_cuda::ds41_dspark_conf_dot(p_cw, p_a, p_m, H, R, p_prob, nullptr, bias);
            check(cudaDeviceSynchronize());
            std::vector<float> gp(1);
            dp.download(gp);
            const float ref_p = float(1.0 / (1.0 + std::exp(-(dot + double(bias)))));
            if (!std::isfinite(gp[0]) || std::fabs(gp[0] - ref_p) > 1e-5f)
                throw std::runtime_error("ds41_dspark_conf_dot mismatch");
        }

        // 3b) ds41_dspark_add_argmax: large vocab, cross-CTA tie-breaking to lowest index, NaN skipping, read-only logits.
        for (int nv : {131077, 513}) {
            std::vector<float> h_l(static_cast<size_t>(nv)), h_add(static_cast<size_t>(nv));
            for (int i = 0; i < nv; ++i) {
                h_l[size_t(i)] = dist(rng);
                h_add[size_t(i)] = dist(rng);
            }
            const int tie_lo = 17, tie_hi = nv - 19;
            h_l[size_t(tie_lo)] = 4.0f; h_add[size_t(tie_lo)] = 3.5f;
            h_l[size_t(tie_hi)] = 5.0f; h_add[size_t(tie_hi)] = 2.5f;  // exact 7.5 tie at higher index
            h_l[0] = std::numeric_limits<float>::quiet_NaN();
            h_add[size_t(nv / 2)] = std::numeric_limits<float>::quiet_NaN();

            DevBuf dl, dad, dtv, dti, dt;
            auto *p_l = dl.upload(h_l);
            auto *p_ad = dad.upload(h_add);
            auto *p_tv = dtv.alloc<float>(tqllm_cuda::kDsparkArgmaxBlocks);
            auto *p_ti = dti.alloc<int>(tqllm_cuda::kDsparkArgmaxBlocks);
            auto *p_t = dt.alloc<int>(1);
            tqllm_cuda::ds41_dspark_add_argmax(p_l, p_ad, nv, p_tv, p_ti, p_t, nullptr);
            check(cudaDeviceSynchronize());
            std::vector<int> gtok(1, -1);
            std::vector<float> gl(static_cast<size_t>(nv));
            dt.download(gtok);
            dl.download(gl);
            if (gtok[0] != tie_lo) throw std::runtime_error("ds41_dspark_add_argmax tie-break/NaN mismatch");
            if (gl[size_t(tie_lo)] != 4.0f || gl[size_t(tie_hi)] != 5.0f)
                throw std::runtime_error("ds41_dspark_add_argmax must leave logits buffer unmodified");
        }
    }

    // 4) ds41_dspark_f32_to_half_rowscale + ds41_dspark_scale_rows: normal rows (scale == 1) and BOS outlier (> 65504).
    {
        constexpr int rows = 3, cols = 768, out_cols = 256;
        std::vector<float> h_x(size_t(rows) * cols);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) h_x[size_t(r) * cols + c] = dist(rng) * (r == 0 ? 10.0f : 1.0f);
        }
        // Row 1: BOS attention-sink outlier > FP16 max (65504); Row 2: moderate > 64.
        h_x[size_t(1) * cols + 17] = 351700.0f;
        h_x[size_t(1) * cols + 99] = -120000.0f;
        h_x[size_t(2) * cols + 5] = -256.0f;
        DevBuf dx, dh, ds, dy;
        auto *p_x = dx.upload(h_x);
        auto *p_h = dh.alloc<__half>(size_t(rows) * cols);
        auto *p_s = ds.alloc<float>(rows);
        tqllm_cuda::ds41_dspark_f32_to_half_rowscale(p_x, p_h, p_s, rows, cols, nullptr);
        std::vector<float> h_y(size_t(rows) * out_cols, 1.5f);
        auto *p_y = dy.upload(h_y);
        tqllm_cuda::ds41_dspark_scale_rows(p_y, p_s, rows, out_cols, nullptr);
        check(cudaDeviceSynchronize());

        std::vector<__half> gh(size_t(rows) * cols);
        std::vector<float> gs(rows), gy(size_t(rows) * out_cols);
        dh.download(gh);
        ds.download(gs);
        dy.download(gy);
        if (gs[0] != 1.0f) throw std::runtime_error("rowscale: small row must keep scale 1.0");
        // Power-of-two scales: ceil(log2(351700/64)) = 13 -> 8192.0f; ceil(log2(256/64)) = 2 -> 4.0f.
        if (gs[1] != 8192.0f) throw std::runtime_error("rowscale: BOS outlier scale must be exact power of two (8192)");
        if (gs[2] != 4.0f) throw std::runtime_error("rowscale: moderate row scale must be exact power of two (4)");
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const float v = __half2float(gh[size_t(r) * cols + c]);
                if (!std::isfinite(v) || std::fabs(v) > 64.5f)
                    throw std::runtime_error("rowscale: half output overflowed or non-finite");
                const float recon = v * gs[size_t(r)];
                const float orig = h_x[size_t(r) * cols + c];
                const float tol = std::max(1e-2f, std::fabs(orig) * 2e-3f);
                if (std::fabs(recon - orig) > tol)
                    throw std::runtime_error("rowscale: reconstructed input mismatch");
            }
            for (int c = 0; c < out_cols; ++c) {
                const float ref_y = 1.5f * gs[size_t(r)];
                if (std::fabs(gy[size_t(r) * out_cols + c] - ref_y) > 1e-3f)
                    throw std::runtime_error("scale_rows: output scale mismatch");
            }
        }
    }

    // 5) MXFP4 grouped expert_matvec{,2} and expert_matvec_dedup{,2} vs CPU dequantize_host_rows + double reference.
    if (tqllm::has_mma_m16n8()) {
        const auto * fmt = tqllm::weight_format(tqllm::GGML_MXFP4);
        if (!fmt) throw std::runtime_error("MXFP4 weight_format missing");
        if (tqllm::expert_weight_format(tqllm::GGML_MXFP4) != fmt)
            throw std::runtime_error("MXFP4 expert_weight_format must return MXFP4 format");
        if (!fmt->has_expert_matvec() || !fmt->has_expert_matvec2() || !fmt->has_expert_dedup())
            throw std::runtime_error("MXFP4 capability flags mismatch");

        constexpr int E = 8, rows = 37, cols = 256, n_tok = 5, topk = 3;
        const int total_rows = E * rows;
        const size_t raw_bytes = size_t(total_rows) * size_t(cols / 32) * 17u;
        auto make_raw = [&]() {
            std::vector<char> raw(raw_bytes);
            std::uniform_int_distribution<int> byte_d(0, 255);
            std::uniform_int_distribution<int> exp_d(122, 127);
            for (size_t b = 0; b < raw_bytes / 17u; ++b) {
                raw[b * 17u] = char(uint8_t(exp_d(rng)));
                for (size_t j = 1; j < 17u; ++j) raw[b * 17u + j] = char(uint8_t(byte_d(rng)));
            }
            return raw;
        };
        const auto raw_a = make_raw();
        const auto raw_b = make_raw();
        std::vector<float> ref_wa(size_t(total_rows) * cols), ref_wb(size_t(total_rows) * cols);
        tqllm::dequantize_host_rows(tqllm::GGML_MXFP4, raw_a.data(), raw_a.size(), ref_wa.data(), total_rows, cols);
        tqllm::dequantize_host_rows(tqllm::GGML_MXFP4, raw_b.data(), raw_b.size(), ref_wb.data(), total_rows, cols);

        std::vector<void *> dev_owned;
        auto cleanup = [&]() { for (void * p : dev_owned) cudaFree(p); dev_owned.clear(); };
        auto upload_fn = [&](const void * src, size_t bytes) -> const void * {
            void * p = nullptr;
            check(cudaMalloc(&p, bytes));
            dev_owned.push_back(p);
            check(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice));
            return p;
        };
        try {
            const tqllm::Mat ma = fmt->load(raw_a, total_rows, cols, upload_fn, nullptr);
            const tqllm::Mat mb = fmt->load(raw_b, total_rows, cols, upload_fn, nullptr);
            if (!fmt->can_expert_matvec2(ma, mb, rows))
                throw std::runtime_error("MXFP4 can_expert_matvec2 must accept matching matrices");

            // Guard checks: matvec_ld rejects ldy < rows; expert_matvec{,2} rejects n * topk > 65535.
            {
                DevBuf dx_g, dy_g, did_g;
                auto * px = dx_g.alloc<__half>(cols);
                auto * py = dy_g.alloc<__nv_bfloat16>(total_rows);
                auto * pid = did_g.alloc<int>(1);
                if (fmt->matvec_ld(ma, px, py, 1, total_rows - 1, nullptr))
                    throw std::runtime_error("MXFP4 matvec_ld must reject ldy < rows");
                bool threw1 = false, threw2 = false;
                try { tqllm_cuda::mxfp4_expert_matvec(ma.p, ma.aux, px, py, rows, cols, pid, 20000, 4, false, nullptr); }
                catch (const std::invalid_argument &) { threw1 = true; }
                try { tqllm_cuda::mxfp4_expert_matvec2(ma.p, ma.aux, mb.p, mb.aux, px, py, py, rows, cols, pid, 20000, 4, nullptr); }
                catch (const std::invalid_argument &) { threw2 = true; }
                if (!threw1 || !threw2) throw std::runtime_error("MXFP4 expert_matvec{,2} must reject n * topk > 65535");
            }

            // Inputs for per_expert_input=false (n_tok) and per_expert_input=true (n_tok * topk).
            constexpr int n_asg = n_tok * topk;
            std::vector<__half> hx_shared(size_t(n_tok) * cols), hx_per(size_t(n_asg) * cols);
            for (auto & v : hx_shared) v = __float2half(dist(rng));
            for (auto & v : hx_per) v = __float2half(dist(rng));
            // Exercises duplicate experts across tokens (groups of 1..4) and -1 skipped slot.
            const std::vector<int> h_ids = {2, 5, 0,  2, 7, 5,  2, 3, -1,  5, 2, 1,  7, 0, 5};
            DevBuf dxs, dxp, dids, dya, dyb, dya2, dyb2, dyp;
            auto * p_xs = dxs.upload(hx_shared);
            auto * p_xp = dxp.upload(hx_per);
            auto * p_ids = dids.upload(h_ids);
            auto * p_ya = dya.alloc<__nv_bfloat16>(size_t(n_asg) * rows);
            auto * p_yb = dyb.alloc<__nv_bfloat16>(size_t(n_asg) * rows);
            auto * p_ya2 = dya2.alloc<__nv_bfloat16>(size_t(n_asg) * rows);
            auto * p_yb2 = dyb2.alloc<__nv_bfloat16>(size_t(n_asg) * rows);
            auto * p_yp = dyp.alloc<__nv_bfloat16>(size_t(n_asg) * rows);
            check(cudaMemset(p_ya, 0, size_t(n_asg) * rows * sizeof(__nv_bfloat16)));
            check(cudaMemset(p_yb, 0, size_t(n_asg) * rows * sizeof(__nv_bfloat16)));
            check(cudaMemset(p_ya2, 0, size_t(n_asg) * rows * sizeof(__nv_bfloat16)));
            check(cudaMemset(p_yb2, 0, size_t(n_asg) * rows * sizeof(__nv_bfloat16)));
            check(cudaMemset(p_yp, 0, size_t(n_asg) * rows * sizeof(__nv_bfloat16)));

            fmt->expert_matvec(ma, p_xs, p_ya, rows, p_ids, n_tok, topk, false, nullptr);
            fmt->expert_matvec(mb, p_xs, p_yb, rows, p_ids, n_tok, topk, false, nullptr);
            fmt->expert_matvec2(ma, mb, p_xs, p_ya2, p_yb2, rows, p_ids, n_tok, topk, nullptr);
            fmt->expert_matvec(ma, p_xp, p_yp, rows, p_ids, n_tok, topk, true, nullptr);
            check(cudaDeviceSynchronize());

            std::vector<uint16_t> hya(size_t(n_asg) * rows), hyb(hya.size()), hya2(hya.size()), hyb2(hya.size()), hyp(hya.size());
            check(cudaMemcpy(hya.data(), p_ya, hya.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(hyb.data(), p_yb, hyb.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(hya2.data(), p_ya2, hya2.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(hyb2.data(), p_yb2, hyb2.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(hyp.data(), p_yp, hyp.size() * 2, cudaMemcpyDeviceToHost));
            if (hya != hya2 || hyb != hyb2) throw std::runtime_error("MXFP4 expert_matvec2 != expert_matvec");

            auto check_bf16_ref = [&](const std::vector<uint16_t> & got, const std::vector<float> & W,
                                      const std::vector<__half> & X, bool per_exp, const char * tag) {
                for (int a = 0; a < n_asg; ++a) {
                    const int e = h_ids[size_t(a)];
                    for (int r = 0; r < rows; ++r) {
                        const uint16_t bits = got[size_t(a) * rows + r];
                        if (e < 0) {
                            if (bits != 0) throw std::runtime_error(std::string(tag) + ": skipped -1 slot was written");
                            continue;
                        }
                        const int xrow = per_exp ? a : (a / topk);
                        double acc = 0.0;
                        const float * wr = W.data() + (size_t(e) * rows + r) * cols;
                        const __half * xr = X.data() + size_t(xrow) * cols;
                        for (int c = 0; c < cols; ++c) acc += double(wr[c]) * double(__half2float(xr[c]));
                        __nv_bfloat16 gb;
                        std::memcpy(&gb, &bits, 2);
                        const float gf = __bfloat162float(gb);
                        const float rf = __bfloat162float(__float2bfloat16(float(acc)));
                        const float tol = std::max(1e-3f, std::fabs(rf) * 1.5e-2f);
                        if (!std::isfinite(gf) || std::fabs(gf - rf) > tol)
                            throw std::runtime_error(std::string(tag) + ": reference mismatch");
                    }
                }
            };
            check_bf16_ref(hya, ref_wa, hx_shared, false, "MXFP4 expert_matvec(A, shared)");
            check_bf16_ref(hyb, ref_wb, hx_shared, false, "MXFP4 expert_matvec(B, shared)");
            check_bf16_ref(hyp, ref_wa, hx_per, true, "MXFP4 expert_matvec(A, per_expert)");

            // Dedup maps via moe_dedup_maps (valid IDs only, groups of 1..4) -> bit-identical to expert_matvec{,2}.
            std::vector<int> h_ids_ok = h_ids;
            h_ids_ok[8] = 6;
            std::vector<int> h_ident(E);
            std::iota(h_ident.begin(), h_ident.end(), 0);
            DevBuf dids_ok, dident, dslots, dgu, ddn, ddya, ddyb, ddya2, ddyb2, ddyp;
            auto * p_ids_ok = dids_ok.upload(h_ids_ok);
            auto * p_ident = dident.upload(h_ident);
            auto * p_slots = dslots.alloc<int>(n_asg);
            auto * p_dgu = dgu.alloc<int>(size_t(n_asg) * tqllm_cuda::kDedupStride);
            auto * p_ddn = ddn.alloc<int>(size_t(n_asg) * tqllm_cuda::kDedupStride);
            auto * p_dya = ddya.alloc<__nv_bfloat16>(size_t(n_asg) * rows);
            auto * p_dyb = ddyb.alloc<__nv_bfloat16>(size_t(n_asg) * rows);
            auto * p_dya2 = ddya2.alloc<__nv_bfloat16>(size_t(n_asg) * rows);
            auto * p_dyb2 = ddyb2.alloc<__nv_bfloat16>(size_t(n_asg) * rows);
            auto * p_dyp = ddyp.alloc<__nv_bfloat16>(size_t(n_asg) * rows);

            tqllm_cuda::moe_dedup_maps(p_ids_ok, p_ident, n_asg, topk, p_slots, p_dgu, p_ddn, n_asg, nullptr);
            fmt->expert_matvec(ma, p_xs, p_ya, rows, p_ids_ok, n_tok, topk, false, nullptr);
            fmt->expert_matvec(mb, p_xs, p_yb, rows, p_ids_ok, n_tok, topk, false, nullptr);
            fmt->expert_matvec(ma, p_xp, p_yp, rows, p_ids_ok, n_tok, topk, true, nullptr);
            fmt->expert_matvec_dedup(ma, p_xs, p_dya, rows, p_dgu, n_asg, nullptr);
            fmt->expert_matvec_dedup(mb, p_xs, p_dyb, rows, p_dgu, n_asg, nullptr);
            fmt->expert_matvec_dedup2(ma, mb, p_xs, p_dya2, p_dyb2, rows, p_dgu, n_asg, nullptr);
            fmt->expert_matvec_dedup(ma, p_xp, p_dyp, rows, p_ddn, n_asg, nullptr);
            check(cudaDeviceSynchronize());

            std::vector<uint16_t> gdya(hya.size()), gdyb(hya.size()), gdya2(hya.size()), gdyb2(hya.size()), gdyp(hya.size());
            check(cudaMemcpy(hya.data(), p_ya, hya.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(hyb.data(), p_yb, hyb.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(hyp.data(), p_yp, hyp.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(gdya.data(), p_dya, gdya.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(gdyb.data(), p_dyb, gdyb.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(gdya2.data(), p_dya2, gdya2.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(gdyb2.data(), p_dyb2, gdyb2.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(gdyp.data(), p_dyp, gdyp.size() * 2, cudaMemcpyDeviceToHost));
            if (gdya != hya || gdyb != hyb || gdya2 != hya || gdyb2 != hyb || gdyp != hyp)
                throw std::runtime_error("MXFP4 expert_matvec_dedup{,2} differs from expert_matvec");

            // Explicit 8-column dedup group (full kDedupCols=8) + 1-column group + -1 terminator.
            constexpr int kN8 = 9;
            std::vector<__half> hx8(size_t(kN8) * cols);
            for (auto & v : hx8) v = __float2half(dist(rng));
            std::vector<int> h_dmap8(size_t(3) * tqllm_cuda::kDedupStride, -1);
            // Group 0: expert 4, nc = 8, in_cols 0..7, out_rows 0..7
            h_dmap8[0] = 4;
            h_dmap8[1] = 8;
            for (int c = 0; c < 8; ++c) {
                h_dmap8[2 + c] = c;
                h_dmap8[2 + tqllm_cuda::kDedupCols + c] = c;
            }
            // Group 1: expert 1, nc = 1, in_col 8, out_row 8
            const size_t g1 = tqllm_cuda::kDedupStride;
            h_dmap8[g1 + 0] = 1;
            h_dmap8[g1 + 1] = 1;
            h_dmap8[g1 + 2] = 8;
            h_dmap8[g1 + 2 + tqllm_cuda::kDedupCols] = 8;
            // Group 2: terminator e = -1 (already -1)
            const std::vector<int> h_ids8 = {4, 4, 4, 4, 4, 4, 4, 4, 1};
            DevBuf dx8, dd8, di8, dy8a, dy8b, dr8a, dr8b;
            auto * p_x8 = dx8.upload(hx8);
            auto * p_d8 = dd8.upload(h_dmap8);
            auto * p_i8 = di8.upload(h_ids8);
            auto * p_y8a = dy8a.alloc<__nv_bfloat16>(size_t(kN8) * rows);
            auto * p_y8b = dy8b.alloc<__nv_bfloat16>(size_t(kN8) * rows);
            auto * p_r8a = dr8a.alloc<__nv_bfloat16>(size_t(kN8) * rows);
            auto * p_r8b = dr8b.alloc<__nv_bfloat16>(size_t(kN8) * rows);
            fmt->expert_matvec_dedup2(ma, mb, p_x8, p_y8a, p_y8b, rows, p_d8, 3, nullptr);
            fmt->expert_matvec(ma, p_x8, p_r8a, rows, p_i8, kN8, 1, true, nullptr);
            fmt->expert_matvec(mb, p_x8, p_r8b, rows, p_i8, kN8, 1, true, nullptr);
            check(cudaDeviceSynchronize());
            std::vector<uint16_t> y8a(size_t(kN8) * rows), y8b(y8a.size()), r8a(y8a.size()), r8b(y8a.size());
            check(cudaMemcpy(y8a.data(), p_y8a, y8a.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(y8b.data(), p_y8b, y8b.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(r8a.data(), p_r8a, r8a.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(r8b.data(), p_r8b, r8b.size() * 2, cudaMemcpyDeviceToHost));
            if (y8a != r8a || y8b != r8b)
                throw std::runtime_error("MXFP4 8-col dedup2 differs from expert_matvec");

            // Grouped MXFP4 expert_gemm (WMMA TC) parity vs FP32 reference: both shared & per_expert, plus multi-tile (>64).
            {
                const int cap_g = 72;
                std::vector<int> h_cnt(E, 0), h_grp(size_t(E) * size_t(cap_g), 0);
                for (int a = 0; a < n_asg; ++a) {
                    const int e = h_ids_ok[size_t(a)];
                    h_grp[size_t(e) * size_t(cap_g) + size_t(h_cnt[size_t(e)]++)] = a;
                }
                // Exercise multi-tile capacity (> 64 assignments on expert 4) using a dedicated 70-asg batch.
                constexpr int kBigAsg = 70;
                std::vector<__half> hx_big(size_t(kBigAsg) * cols);
                for (auto & v : hx_big) v = __float2half(dist(rng));
                std::vector<int> h_cnt_big(E, 0), h_grp_big(size_t(E) * size_t(cap_g), 0);
                h_cnt_big[4] = kBigAsg;
                for (int a = 0; a < kBigAsg; ++a) h_grp_big[size_t(4) * size_t(cap_g) + size_t(a)] = a;

                DevBuf dcnt, dgrp, dyg_s, dyg_p, dx_big, dcnt_b, dgrp_b, dyg_b;
                auto * p_cnt = dcnt.upload(h_cnt);
                auto * p_grp = dgrp.upload(h_grp);
                auto * p_yg_s = dyg_s.alloc<__nv_bfloat16>(size_t(n_asg) * rows);
                auto * p_yg_p = dyg_p.alloc<__nv_bfloat16>(size_t(n_asg) * rows);
                auto * p_xbig = dx_big.upload(hx_big);
                auto * p_cbig = dcnt_b.upload(h_cnt_big);
                auto * p_gbig = dgrp_b.upload(h_grp_big);
                auto * p_ybig = dyg_b.alloc<__nv_bfloat16>(size_t(kBigAsg) * rows);

                if (!fmt->expert_gemm(ma, p_xs, p_yg_s, rows, p_cnt, p_grp, cap_g, E, topk, false, nullptr) ||
                    !fmt->expert_gemm(ma, p_xp, p_yg_p, rows, p_cnt, p_grp, cap_g, E, topk, true, nullptr) ||
                    !fmt->expert_gemm(ma, p_xbig, p_ybig, rows, p_cbig, p_gbig, cap_g, E, 1, true, nullptr))
                    throw std::runtime_error("MXFP4 expert_gemm returned false");
                check(cudaDeviceSynchronize());
                std::vector<uint16_t> gys(hya.size()), gyp(hya.size()), gyb(size_t(kBigAsg) * rows);
                check(cudaMemcpy(gys.data(), p_yg_s, gys.size() * 2, cudaMemcpyDeviceToHost));
                check(cudaMemcpy(gyp.data(), p_yg_p, gyp.size() * 2, cudaMemcpyDeviceToHost));
                check(cudaMemcpy(gyb.data(), p_ybig, gyb.size() * 2, cudaMemcpyDeviceToHost));
                auto check_gemm_ref = [&](const std::vector<uint16_t> & got, const std::vector<int> & eids,
                                          const std::vector<__half> & X, int tk, bool per_e, const char * tag) {
                    for (size_t a = 0; a < eids.size(); ++a) {
                        const int e = eids[a], xr_i = per_e ? int(a) : (int(a) / tk);
                        for (int r = 0; r < rows; ++r) {
                            double acc = 0.0;
                            const float * wr = ref_wa.data() + (size_t(e) * rows + r) * cols;
                            const __half * xr = X.data() + size_t(xr_i) * cols;
                            for (int c = 0; c < cols; ++c) acc += double(wr[c]) * double(__half2float(xr[c]));
                            __nv_bfloat16 gb; std::memcpy(&gb, &got[a * rows + r], 2);
                            const float gf = __bfloat162float(gb);
                            const float tol = std::max(5e-3f, std::fabs(float(acc)) * 2.5e-2f);
                            if (!std::isfinite(gf) || std::fabs(gf - float(acc)) > tol)
                                throw std::runtime_error(std::string(tag) + ": reference mismatch");
                        }
                    }
                };
                check_gemm_ref(gys, h_ids_ok, hx_shared, topk, false, "MXFP4 expert_gemm(shared)");
                check_gemm_ref(gyp, h_ids_ok, hx_per, topk, true, "MXFP4 expert_gemm(per_expert)");
                check_gemm_ref(gyb, std::vector<int>(kBigAsg, 4), hx_big, 1, true, "MXFP4 expert_gemm(multi-tile)");
            }
            cleanup();
        } catch (...) {
            cleanup();
            throw;
        }
    }

    // 6) I8H (GGML_Q8_0, u4h_id=15) grouped_matvec_f32_dedup parity vs per-group matvec_f32 (DSpark Q8_0 OA path).
    if (tqllm::has_mma_m16n8()) {
        const auto * fmt = tqllm::weight_format(tqllm::GGML_Q8_0);
        if (!fmt) throw std::runtime_error("Q8_0 weight_format missing");
        constexpr int groups = 8, rows_pg = 64, cols = 256, B = 5;
        const int total_rows = groups * rows_pg;
        const size_t n_blocks = size_t(total_rows) * size_t(cols / 32);
        std::vector<char> raw(n_blocks * 34u);
        std::uniform_int_distribution<int> qd(-120, 120);
        for (size_t b = 0; b < n_blocks; ++b) {
            const __half sc = __float2half(0.01f * float(1 + (b % 7)));
            std::memcpy(raw.data() + b * 34u, &sc, 2);
            for (int j = 0; j < 32; ++j) raw[b * 34u + 2u + size_t(j)] = char(int8_t(qd(rng)));
        }
        std::vector<void *> dev_owned;
        auto cleanup = [&]() { for (void * p : dev_owned) cudaFree(p); dev_owned.clear(); };
        auto upload_fn = [&](const void * src, size_t bytes) -> const void * {
            void * p = nullptr;
            check(cudaMalloc(&p, bytes));
            dev_owned.push_back(p);
            check(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice));
            return p;
        };
        try {
            const tqllm::Mat mw = fmt->load(raw, total_rows, cols, upload_fn, nullptr);
            std::vector<__half> hx(size_t(B) * groups * cols);
            for (auto & v : hx) v = __float2half(dist(rng));
            std::vector<int> h_dmap(size_t(groups) * tqllm_cuda::kDedupStride, -1);
            for (int gr = 0; gr < groups; ++gr) {
                const size_t base = size_t(gr) * tqllm_cuda::kDedupStride;
                h_dmap[base + 0] = gr;
                h_dmap[base + 1] = B;
                for (int t = 0; t < B; ++t) {
                    h_dmap[base + 2 + size_t(t)] = t * groups + gr;
                    h_dmap[base + 2 + size_t(tqllm_cuda::kDedupCols) + size_t(t)] = t * groups + gr;
                }
            }
            DevBuf dx, ddmap, dy_grp, dy_ref, dx_sl;
            auto * p_x = dx.upload(hx);
            auto * p_dmap = ddmap.upload(h_dmap);
            auto * p_yg = dy_grp.alloc<float>(size_t(B) * total_rows);
            auto * p_yr = dy_ref.alloc<float>(size_t(B) * rows_pg);
            auto * p_xsl = dx_sl.alloc<__half>(size_t(B) * cols);

            if (!mw.fmt || !mw.fmt->grouped_matvec_f32_supported(mw, groups, rows_pg, p_x, p_yg, p_dmap) ||
                !mw.fmt->grouped_matvec_f32_dedup(mw, p_x, p_yg, groups, rows_pg, p_dmap, nullptr))
                throw std::runtime_error("I8H grouped_matvec_f32_dedup failed to dispatch");
            check(cudaDeviceSynchronize());
            std::vector<float> yg(size_t(B) * total_rows);
            dy_grp.download(yg);

            const size_t row_b = mw.fmt->row_bytes(cols);
            const size_t aux_b = mw.fmt->aux_row_bytes(cols);
            for (int gr = 0; gr < groups; ++gr) {
                tqllm::Mat part = mw;
                part.rows = rows_pg;
                part.p = static_cast<const char *>(mw.p) + size_t(gr) * size_t(rows_pg) * row_b;
                part.aux = static_cast<const char *>(mw.aux) + size_t(gr) * size_t(rows_pg) * aux_b;
                std::vector<__half> xsl(size_t(B) * cols);
                for (int t = 0; t < B; ++t) {
                    std::memcpy(xsl.data() + size_t(t) * cols, hx.data() + size_t(t * groups + gr) * cols,
                                size_t(cols) * sizeof(__half));
                }
                check(cudaMemcpy(p_xsl, xsl.data(), xsl.size() * sizeof(__half), cudaMemcpyHostToDevice));
                mw.fmt->matvec_f32(part, p_xsl, p_yr, B, nullptr);
                check(cudaDeviceSynchronize());
                std::vector<float> yr(size_t(B) * rows_pg);
                dy_ref.download(yr);
                for (int t = 0; t < B; ++t) {
                    for (int r = 0; r < rows_pg; ++r) {
                        const float gval = yg[size_t(t) * total_rows + size_t(gr) * rows_pg + r];
                        const float rval = yr[size_t(t) * rows_pg + r];
                        if (!std::isfinite(gval) || std::fabs(gval - rval) > 1e-4f)
                            throw std::runtime_error("I8H grouped_matvec_f32_dedup mismatch vs matvec_f32");
                    }
                }
            }
            cleanup();
        } catch (...) {
            cleanup();
            throw;
        }
    }
}

