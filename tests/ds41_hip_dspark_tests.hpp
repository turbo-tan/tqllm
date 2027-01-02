#pragma once
// Wave32 HIP tests for DeepSeek-V4.1 DSpark head kernels (greedy & coupled Gumbel-max argmax, conf dot,
// rowscale) and cublasGemmStridedBatchedEx shim parity (extracted from tests/ds41_hip.cpp for line-cap headroom).
#include "ds41_kernels.cuh"
#include "gumbel.hpp"
#include "token_sampling.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ds41_hip_tests {

namespace detail {

inline void ck(cudaError_t e, const char * expr = "cuda") {
    if (e != cudaSuccess) throw std::runtime_error(std::string("FAIL ") + expr + ": " + cudaGetErrorString(e));
}

inline void chk(bool cond, const char * expr, int line) {
    if (!cond) throw std::runtime_error(std::string("FAIL ds41_hip_dspark_tests.hpp:") + std::to_string(line) + ": " + expr);
}

template <class T>
struct DevBuf {
    T * p = nullptr;
    explicit DevBuf(size_t n) { ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc"); }
    ~DevBuf() { if (p) (void) cudaFree(p); }
    DevBuf(const DevBuf &) = delete;
    DevBuf & operator=(const DevBuf &) = delete;
    void put(const std::vector<T> & v) const { ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> get(size_t n) const {
        std::vector<T> out(n);
        ck(cudaMemcpy(out.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
};

}  // namespace detail

inline void run_dspark_and_batched_blas_tests() {
    using detail::ck;
    using detail::DevBuf;
    auto chk = [](bool cond, const char * msg) { detail::chk(cond, msg, __LINE__); };

    // 1) DSpark greedy tie-breaking + coupled Gumbel-max (full-vocab vs sample_reference, log-cut exact winner
    //    across multiple positions, and subnormal-T tied Inf-masking) on wave32.
    {
        const int V = 10000;
        std::vector<float> lg(V, -1.0f), add(V, 0.25f), sum_v(V);
        lg[3721] = 4.5f; add[3721] = 0.5f;  // tied max = 5.0
        lg[8192] = 4.0f; add[8192] = 1.0f;  // tied max = 5.0 -> lowest index 3721 must win greedy
        for (int i = 0; i < V; ++i) sum_v[size_t(i)] = lg[size_t(i)] + add[size_t(i)];

        DevBuf<float> d_lg(V), d_add(V), d_tv(tqllm_cuda::kDsparkArgmaxBlocks + 1);
        DevBuf<int> d_ti(tqllm_cuda::kDsparkArgmaxBlocks), d_out(1);
        DevBuf<tqllm_cuda::DsparkDraftNoise> d_noise(1);
        d_lg.put(lg);
        d_add.put(add);

        tqllm_cuda::ds41_dspark_add_argmax(d_lg.p, d_add.p, V, d_tv.p, d_ti.p, d_out.p, nullptr);
        ck(cudaDeviceSynchronize());
        chk(d_out.get(1)[0] == 3721, "dspark greedy tie-break");

        const float inf = std::numeric_limits<float>::infinity();
        const float cut_val = std::log(tqllm_cuda::kDsparkCoupledDraftShare);
        const uint64_t seed = 0x55aa1234ull;
        d_noise.put({{seed, 9u, 1.0f, 1.0f, -inf}});
        tqllm_cuda::ds41_dspark_add_argmax_coupled(d_lg.p, d_add.p, V, d_noise.p, 2, false, nullptr,
                                                   d_tv.p, d_ti.p, d_out.p, nullptr);
        ck(cudaDeviceSynchronize());
        const tqllm::SamplingParams sp_full{1.0f, 1.0f, 0.0f, 0, 1.0f, 0.0f, seed};
        const int want_full = int(tqllm::sample_reference(sum_v.data(), V, sp_full, {}, tqllm::gumbel_key(seed, 11u)));
        chk(d_out.get(1)[0] == want_full, "dspark coupled full-vocab matches sample_reference");

        // Log-cut excludes all -0.75f rows (< 5.0 + ln(0.02)) and selects the exact Gumbel winner in {3721, 8192}.
        int seen_lo = 0, seen_hi = 0;
        for (uint32_t pos = 0; pos < 16; ++pos) {
            d_noise.put({{seed, pos, 1.0f, 1.0f, cut_val}});
            tqllm_cuda::ds41_dspark_add_argmax_coupled(d_lg.p, d_add.p, V, d_noise.p, 0, true,
                                                       d_tv.p + tqllm_cuda::kDsparkArgmaxBlocks,
                                                       d_tv.p, d_ti.p, d_out.p, nullptr);
            ck(cudaDeviceSynchronize());
            const int got = d_out.get(1)[0];
            const uint64_t key = tqllm::gumbel_key(seed, pos);
            const int want = (tqllm::gumbel(key, 8192u) > tqllm::gumbel(key, 3721u)) ? 8192 : 3721;
            chk(got == want, "dspark coupled log-cut exact winner");
            seen_lo += (got == 3721);
            seen_hi += (got == 8192);
        }
        chk(seen_lo > 0 && seen_hi > 0, "dspark coupled log-cut varies across positions");

        // Subnormal T=1e-42f with log-cut on tied {0, 0, +Inf}: masks +Inf and breaks tie via Gumbel key.
        DevBuf<float> d_tlg(3), d_tadd(3);
        d_tlg.put({0.0f, 0.0f, inf});
        d_tadd.put({0.0f, 0.0f, 0.0f});
        for (uint32_t pos = 0; pos < 8; ++pos) {
            d_noise.put({{seed, pos, 1e-42f, 1.0f / 1e-42f, cut_val}});
            tqllm_cuda::ds41_dspark_add_argmax_coupled(d_tlg.p, d_tadd.p, 3, d_noise.p, 0, true,
                                                       d_tv.p + tqllm_cuda::kDsparkArgmaxBlocks,
                                                       d_tv.p, d_ti.p, d_out.p, nullptr);
            ck(cudaDeviceSynchronize());
            const uint64_t key = tqllm::gumbel_key(seed, pos);
            const int want = (tqllm::gumbel(key, 1u) > tqllm::gumbel(key, 0u)) ? 1 : 0;
            chk(d_out.get(1)[0] == want, "dspark coupled subnormal-T Inf/tie on wave32");
        }
    }

    // 2) Confidence dot product.
    {
        const int H = 128, R = 64;
        std::vector<float> cw(H + R), hn(H), mv(R);
        double dot = 0.3;
        for (int i = 0; i < H; ++i) {
            cw[size_t(i)] = 0.02f * std::sin(float(i));
            hn[size_t(i)] = std::cos(float(i));
            dot += double(cw[size_t(i)]) * hn[size_t(i)];
        }
        for (int i = 0; i < R; ++i) {
            cw[size_t(H + i)] = 0.03f * std::cos(float(i));
            mv[size_t(i)] = std::sin(float(i));
            dot += double(cw[size_t(H + i)]) * mv[size_t(i)];
        }
        DevBuf<float> d_cw(cw.size()), d_hn(H), d_mv(R), d_prob(1);
        d_cw.put(cw);
        d_hn.put(hn);
        d_mv.put(mv);
        tqllm_cuda::ds41_dspark_conf_dot(d_cw.p, d_hn.p, d_mv.p, H, R, d_prob.p, nullptr, 0.3f);
        ck(cudaDeviceSynchronize());
        const double want_p = 1.0 / (1.0 + std::exp(-dot));
        chk(std::abs(d_prob.get(1)[0] - want_p) < 1e-6, "dspark conf_dot");
    }

    // 3) Rowscale roundtrip: row 0 normal range (scale == 1), row 1 > 65504 (dynamic scale prevents FP16 inf).
    {
        const int rs_rows = 2, rs_cols = 64;
        std::vector<float> rx(size_t(rs_rows * rs_cols));
        for (int j = 0; j < rs_cols; ++j) {
            rx[size_t(j)] = 3.5f * std::sin(float(j + 1));
            rx[size_t(rs_cols + j)] = 100000.0f * std::cos(float(j + 1));
        }
        DevBuf<float> d_rx(rx.size()), d_rs(rs_rows), d_ry(rx.size());
        DevBuf<__half> d_rh(rx.size());
        d_rx.put(rx);
        tqllm_cuda::ds41_dspark_f32_to_half_rowscale(d_rx.p, d_rh.p, d_rs.p, rs_rows, rs_cols, nullptr);
        ck(cudaDeviceSynchronize());
        const auto h_rh = d_rh.get(rx.size());
        const auto h_scales = d_rs.get(rs_rows);
        chk(h_scales[0] == 1.0f && h_scales[1] > 1.0f, "dspark rowscale scales");
        std::vector<float> h_ry(rx.size());
        for (size_t i = 0; i < rx.size(); ++i) {
            h_ry[i] = __half2float(h_rh[i]);
            chk(std::isfinite(h_ry[i]), "dspark rowscale half finite");
        }
        d_ry.put(h_ry);
        tqllm_cuda::ds41_dspark_scale_rows(d_ry.p, d_rs.p, rs_rows, rs_cols, nullptr);
        ck(cudaDeviceSynchronize());
        const auto got_ry = d_ry.get(rx.size());
        for (size_t i = 0; i < rx.size(); ++i) {
            chk(std::isfinite(got_ry[i]), "dspark scale_rows finite");
            const float tol = std::max(5e-3f, std::fabs(rx[i]) * 2e-3f);
            chk(std::fabs(got_ry[i] - rx[i]) <= tol, "dspark rowscale roundtrip");
        }
    }

    // 4) Direct cublasGemmStridedBatchedEx FP16->FP32 parity (exercises hipBLAS shim used by non-A8 DS4.1 OA).
    {
        const int batch = 2, bm = 16, bn = 8, bk = 32;
        std::vector<__half> ha(size_t(batch * bm * bk)), hb(size_t(batch * bk * bn));
        for (size_t i = 0; i < ha.size(); ++i) ha[i] = __float2half_rn(0.25f * std::sin(float(i + 1)));
        for (size_t i = 0; i < hb.size(); ++i) hb[i] = __float2half_rn(0.25f * std::cos(float(i + 2)));
        DevBuf<__half> d_ba(ha.size()), d_bb(hb.size());
        DevBuf<float> d_bc(size_t(batch * bm * bn));
        d_ba.put(ha);
        d_bb.put(hb);
        cublasHandle_t blas = nullptr;
        struct BlasGuard {
            cublasHandle_t h = nullptr;
            ~BlasGuard() { if (h) (void) cublasDestroy(h); }
        } bg;
        chk(cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS && blas != nullptr, "cublasCreate");
        bg.h = blas;
        const float alpha = 1.0f, beta = 0.0f;
        chk(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, bm, bn, bk, &alpha,
                                       d_ba.p, CUDA_R_16F, bk, int64_t(bm * bk),
                                       d_bb.p, CUDA_R_16F, bk, int64_t(bk * bn),
                                       &beta, d_bc.p, CUDA_R_32F, bm, int64_t(bm * bn),
                                       batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS,
            "cublasGemmStridedBatchedEx");
        ck(cudaDeviceSynchronize());
        const auto got_bc = d_bc.get(size_t(batch * bm * bn));
        for (int g = 0; g < batch; ++g) {
            for (int n = 0; n < bn; ++n) {
                for (int m = 0; m < bm; ++m) {
                    double ref = 0.0;
                    for (int k = 0; k < bk; ++k) {
                        ref += double(__half2float(ha[size_t(g * bm * bk + m * bk + k)])) *
                               double(__half2float(hb[size_t(g * bk * bn + n * bk + k)]));
                    }
                    const float got = got_bc[size_t(g * bm * bn + n * bm + m)];
                    chk(std::isfinite(got) && std::abs(double(got) - ref) < 2e-3, "cublasGemmStridedBatchedEx diff");
                }
            }
        }
    }
}

}  // namespace ds41_hip_tests
