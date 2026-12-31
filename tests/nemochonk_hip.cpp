// AMD ROCm/HIP unit and end-to-end parity tests for NemoChonk (BF16 + MXFP4 on wave32 RDNA3/RDNA4).
#include "dev_alloc.cuh"
#include "device_caps.hpp"
#include "engine.hpp"
#include "fp8_gemm.cuh"
#include "gguf.hpp"
#include "gumbel.hpp"
#include "gumbel_gpu.hpp"
#include "hip_test_device.hpp"
#include "int8_gemm.cuh"
#include "moe_kernels.cuh"
#include "nemochonk_config.hpp"
#include "nemochonk_cpu_ref.hpp"
#include "nemochonk_cuda.hpp"
#include "nemochonk_cuda_impl.hpp"
#include "nemochonk_cuda_test_util.hpp"
#include "nemochonk_kernels.cuh"
#include "nemochonk_mini_model.hpp"
#include "nvfp4_mma_experts.cuh"
#include "os_file.hpp"
#include "quant_kernels.cuh"
#include "tqllm/model.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using namespace tqllm;
using namespace tqllm::nemochonk_cuda;
using nemochonk_cuda_test::DevBuf;
using nemochonk_cuda_test::max_diff;
using nemochonk_cuda_test::Rng;
using nemochonk_cuda_test::round_bf16;

namespace {

inline void update_max_finite(double & acc, double got, double ref) {
    CHECK(std::isfinite(got) && std::isfinite(ref));
    acc = std::max(acc, std::fabs(got - ref));
}

inline double bf16_ulp(float v) {
    const float av = std::fabs(v);
    if (av == 0.0f) return 0.0;
    int exp = 0;
    (void) std::frexp(av, &exp);
    return double(std::ldexp(1.0f, std::max(exp - 8, -133)));
}

float host_e8m0(uint8_t e) {
    const uint32_t bits = (e >= 2) ? (uint32_t(e - 1) << 23) : (e ? 0x00400000u : 0x00200000u);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

float host_e2m1(uint32_t nib) {
    static constexpr float kLut[16] = {
        0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f,
        -0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f,
    };
    return kLut[nib & 15u];
}

void make_split_mxfp4(Rng & rng, int rows, int cols, std::vector<uint8_t> & w, std::vector<uint8_t> & aux,
                      std::vector<float> & ref_f32, bool extreme_scales = false) {
    const int nb = cols >> 5;
    w.resize(size_t(rows) * size_t(cols >> 1));
    aux.resize(size_t(rows) * size_t(nb));
    ref_f32.resize(size_t(rows) * size_t(cols));
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t sc = uint8_t(122 + (rng.next() % 9));  // 2^-6 .. 2^+2
            if (extreme_scales && r == 0 && b < 7) {
                static constexpr uint8_t kExt[7] = {0, 1, 2, 127, 128, 130, 140};
                sc = kExt[b];
            }
            aux[size_t(r) * size_t(nb) + size_t(b)] = sc;
            const float d = host_e8m0(sc);
            uint8_t * blk = w.data() + size_t(r) * size_t(cols >> 1) + size_t(b) * 16u;
            for (int j = 0; j < 16; ++j) {
                const uint8_t lo = uint8_t(rng.next() & 15u);
                const uint8_t hi = uint8_t(rng.next() & 15u);
                blk[j] = uint8_t(lo | (hi << 4));
                ref_f32[size_t(r) * size_t(cols) + size_t(b * 32 + j)] = host_e2m1(lo) * d;
                ref_f32[size_t(r) * size_t(cols) + size_t(b * 32 + 16 + j)] = host_e2m1(hi) * d;
            }
        }
    }
}

void test_bf16_shim_and_stubs() {
    auto bf_bits = [](float f) -> uint16_t { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); };
    CHECK(bf_bits(0.0f) == 0x0000u);
    CHECK(bf_bits(-0.0f) == 0x8000u);
    // Exact ties-to-even at 1.0 + 0.5 ULP (even LSB -> down) and 1.0 + 1.5 ULP (odd LSB -> up).
    auto u32_to_f = [](uint32_t u) { float f = 0.0f; std::memcpy(&f, &u, 4); return f; };
    CHECK(bf_bits(u32_to_f(0x3F808000u)) == 0x3F80u);
    CHECK(bf_bits(u32_to_f(0x3F818000u)) == 0x3F82u);
    CHECK(bf_bits(std::numeric_limits<float>::max()) == 0x7F80u);
    CHECK(bf_bits(-std::numeric_limits<float>::infinity()) == 0xFF80u);
    // All NaNs (quiet, signaling, negative) canonicalize to quiet 0x7FFF.
    CHECK(bf_bits(u32_to_f(0x7FC00001u)) == 0x7FFFu);
    CHECK(bf_bits(u32_to_f(0x7F800001u)) == 0x7FFFu);
    CHECK(bf_bits(u32_to_f(0xFFC00001u)) == 0x7FFFu);

    // Optional CUDA-only accelerators report unsupported and throw on direct call.
    CHECK(!tqllm_cuda::Int8Gemm::supported());
    CHECK(!tqllm_cuda::Fp8Gemm::supported());
    CHECK(!tqllm_cuda::nvfp4_mma_available());
    CHECK(!tqllm_cuda::mmq_supports(0, 128));
    bool threw = false;
    try {
        tqllm_cuda::nvfp4_quantize_act_h(nullptr, 1, 64, nullptr, nullptr, nullptr, nullptr);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    CHECK(threw);

    // cublasCreate() must bind newly created handles to the per-thread default stream (no cublasSetStream needed).
    {
        cublasHandle_t h = nullptr;
        CHECK(cublasCreate(&h) == CUBLAS_STATUS_SUCCESS && h != nullptr);
        DevBuf<float> d_a{4u}, d_b{4u}, d_c{4u};
        d_a.upload({1.f, 0.f, 0.f, 1.f});
        d_b.upload({2.f, 3.f, 4.f, 5.f});
        CHECK(cudaMemset(d_c.p, 0, 4u * sizeof(float)) == cudaSuccess);
        const float alpha = 1.f, beta = 0.f;
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t gx = nullptr;
        CHECK(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
        CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, 2, 2, 2, &alpha, d_a.p, 2, d_b.p, 2, &beta, d_c.p, 2) ==
              CUBLAS_STATUS_SUCCESS);
        CHECK(cudaStreamEndCapture(cudaStreamPerThread, &gr) == cudaSuccess && gr != nullptr);
        CHECK(cudaGraphInstantiate(&gx, gr, 0) == cudaSuccess && gx != nullptr);
        CHECK(cudaGraphLaunch(gx, cudaStreamPerThread) == cudaSuccess);
        CHECK(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess);
        CHECK(cudaGraphExecDestroy(gx) == cudaSuccess);
        CHECK(cudaGraphDestroy(gr) == cudaSuccess);
        CHECK(cublasDestroy(h) == CUBLAS_STATUS_SUCCESS);
        const auto got = d_c.download(4);
        CHECK(got[0] == 2.f && got[1] == 3.f && got[2] == 4.f && got[3] == 5.f);
    }

    std::fprintf(stderr, "nemochonk-hip: bf16 shim + stubs refusal + cublasCreate PTDS capture OK\n");
}

void test_cublas_gemm_shim() {
    Rng rng{0xBEEFull};
    const int M = 64, N = 32, K = 128;
    const auto af = rng.vec(size_t(M) * K, 0.25f);
    const auto bf = rng.vec(size_t(N) * K, 0.25f);
    const auto cf = rng.vec(size_t(M) * N, 0.25f);
    std::vector<__nv_bfloat16> ab(af.size()), bb(bf.size());
    std::vector<__half> ah(af.size()), bh(bf.size());
    for (size_t i = 0; i < af.size(); ++i) { ab[i] = __float2bfloat16_rn(af[i]); ah[i] = __float2half_rn(af[i]); }
    for (size_t i = 0; i < bf.size(); ++i) { bb[i] = __float2bfloat16_rn(bf[i]); bh[i] = __float2half_rn(bf[i]); }
    DevBuf<__nv_bfloat16> d_ab{ab.size()}, d_bb{bb.size()};
    DevBuf<__half> d_ah{ah.size()}, d_bh{bh.size()};
    DevBuf<float> d_cf{cf.size()};
    d_ab.upload(ab); d_bb.upload(bb); d_ah.upload(ah); d_bh.upload(bh);

    auto ref_gemm = [&](bool is_bf16, float alpha, float beta) {
        std::vector<float> out(size_t(M) * N, 0.f);
        for (int n = 0; n < N; ++n) {
            for (int m = 0; m < M; ++m) {
                float s = 0.f;
                for (int k = 0; k < K; ++k) {
                    const float av = is_bf16 ? __bfloat162float(ab[size_t(m) * K + k]) : __half2float(ah[size_t(m) * K + k]);
                    const float bv = is_bf16 ? __bfloat162float(bb[size_t(n) * K + k]) : __half2float(bh[size_t(n) * K + k]);
                    s += av * bv;
                }
                out[size_t(n) * M + m] = alpha * s + beta * cf[size_t(n) * M + m];
            }
        }
        return out;
    };

    cublasHandle_t h = nullptr;
    CHECK(cublasCreate(&h) == CUBLAS_STATUS_SUCCESS && h != nullptr);
    const bool has_lt = tqllm_hip_blas::lt_active(h);
    const float alpha = 1.25f, beta = 0.5f, one = 1.f, zero = 0.f;

    // 1. BF16 -> F32 with beta != 0 (primes own_ws and plan cache on PTDS); verify cache-hit monotonicity when Lt runs
    d_cf.upload(cf);
    CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha,
                       d_ab.p, CUDA_R_16BF, K, d_bb.p, CUDA_R_16BF, K, &beta,
                       d_cf.p, CUDA_R_32F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
    CHECK(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess);
    const auto ref_bf = ref_gemm(true, alpha, beta);
    CHECK(max_diff(d_cf.download(size_t(M) * N), ref_bf) < 5e-3f);
    const uint64_t hits_after_1 = tqllm_hip_blas::lt_hits(h);
    if (!has_lt) CHECK(hits_after_1 == 0u);
    if (hits_after_1 > 0u) {
        d_cf.upload(cf);
        CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha,
                           d_ab.p, CUDA_R_16BF, K, d_bb.p, CUDA_R_16BF, K, &beta,
                           d_cf.p, CUDA_R_32F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
        CHECK(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess);
        CHECK(max_diff(d_cf.download(size_t(M) * N), ref_bf) < 5e-3f);
        CHECK(tqllm_hip_blas::lt_hits(h) > hits_after_1);
    }

    // 2. Warm HIP Graph capture (ws=0 when using handle-owned scratch, so replaying on another stream never aliases)
    {
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t gx = nullptr;
        CHECK(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
        CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha,
                           d_ab.p, CUDA_R_16BF, K, d_bb.p, CUDA_R_16BF, K, &beta,
                           d_cf.p, CUDA_R_32F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
        CHECK(cudaStreamEndCapture(cudaStreamPerThread, &gr) == cudaSuccess && gr != nullptr);
        CHECK(cudaGraphInstantiate(&gx, gr, 0) == cudaSuccess && gx != nullptr);
        cudaStream_t replay_s = nullptr;
        CHECK(cudaStreamCreateWithFlags(&replay_s, cudaStreamNonBlocking) == cudaSuccess);
        d_cf.upload(cf);
        CHECK(cudaGraphLaunch(gx, replay_s) == cudaSuccess);
        CHECK(cudaStreamSynchronize(replay_s) == cudaSuccess);
        CHECK(max_diff(d_cf.download(size_t(M) * N), ref_bf) < 5e-3f);
        CHECK(cudaStreamDestroy(replay_s) == cudaSuccess);
        CHECK(cudaGraphExecDestroy(gx) == cudaSuccess);
        CHECK(cudaGraphDestroy(gr) == cudaSuccess);
    }

    // 3. F16 -> F32 with padded ldc > M + Strided Batched F16 GEMM with interleaved strides & cublasSetWorkspace
    {
        const int ldc = M + 16;
        std::vector<float> padded_init(size_t(ldc) * N, -7.25f);
        DevBuf<float> d_pad{padded_init.size()};
        d_pad.upload(padded_init);
        CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &one,
                           d_ah.p, CUDA_R_16F, K, d_bh.p, CUDA_R_16F, K, &zero,
                           d_pad.p, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
        CHECK(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess);
        const auto ref_h = ref_gemm(false, 1.f, 0.f);
        const auto got_pad = d_pad.download(padded_init.size());
        for (int n = 0; n < N; ++n) {
            for (int m = 0; m < M; ++m) {
                CHECK(std::fabs(got_pad[size_t(n) * ldc + m] - ref_h[size_t(n) * M + m]) < 5e-3f);
            }
            for (int m = M; m < ldc; ++m) CHECK(got_pad[size_t(n) * ldc + m] == -7.25f);
        }

        // Interleaved strided batch matching DS4.1 OA layout (strideB < ldb, strideC < ldc) + external workspace.
        const int G = 4, R = 32, W = 64, B = 8;
        const int att_stride = G * W, mid_stride = G * R;
        const auto oaf = rng.vec(size_t(G) * R * W, 0.2f);
        const auto attf = rng.vec(size_t(B) * att_stride, 0.2f);
        std::vector<__half> oah(oaf.size()), atth(attf.size());
        for (size_t i = 0; i < oah.size(); ++i) oah[i] = __float2half_rn(oaf[i]);
        for (size_t i = 0; i < atth.size(); ++i) atth[i] = __float2half_rn(attf[i]);
        DevBuf<__half> d_oa{oah.size()}, d_att{atth.size()};
        DevBuf<float> d_mid{size_t(B) * mid_stride};
        DevBuf<uint8_t> d_ext_ws{4u << 20};
        d_oa.upload(oah); d_att.upload(atth);
        // Unaligned workspace pointer must be rejected (cuBLAS 256-byte alignment contract).
        CHECK(cublasSetWorkspace(h, d_ext_ws.p + 16, (4u << 20) - 16u) != CUBLAS_STATUS_SUCCESS);
        CHECK(cublasSetWorkspace(h, d_ext_ws.p, 4u << 20) == CUBLAS_STATUS_SUCCESS);
        CHECK(cublasGemmStridedBatchedEx(
                  h, CUBLAS_OP_T, CUBLAS_OP_N, R, B, W, &one,
                  d_oa.p, CUDA_R_16F, W, static_cast<long long>(R) * W,
                  d_att.p, CUDA_R_16F, att_stride, static_cast<long long>(W),
                  &zero, d_mid.p, CUDA_R_32F, mid_stride, static_cast<long long>(R),
                  G, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
        CHECK(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess);
        const auto got_mid = d_mid.download(size_t(B) * mid_stride);
        for (int g = 0; g < G; ++g) {
            for (int b = 0; b < B; ++b) {
                for (int r = 0; r < R; ++r) {
                    float s = 0.f;
                    for (int w = 0; w < W; ++w) {
                        s += __half2float(oah[(size_t(g) * R + r) * W + w]) *
                             __half2float(atth[size_t(b) * att_stride + size_t(g) * W + w]);
                    }
                    CHECK(std::fabs(got_mid[size_t(b) * mid_stride + size_t(g) * R + r] - s) < 5e-3f);
                }
            }
        }
        // Rebinding stream must reset external workspace before d_ext_ws is freed (cuBLAS contract).
        CHECK(cublasSetStream(h, cudaStreamPerThread) == CUBLAS_STATUS_SUCCESS);
    }
    // Verify subsequent GEMM succeeds cleanly after d_ext_ws went out of scope and was freed.
    d_cf.upload(cf);
    CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha,
                       d_ab.p, CUDA_R_16BF, K, d_bb.p, CUDA_R_16BF, K, &beta,
                       d_cf.p, CUDA_R_32F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
    CHECK(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess);
    CHECK(max_diff(d_cf.download(size_t(M) * N), ref_bf) < 5e-3f);

    // 4. Invalid leading dimensions must be rejected cleanly (never silently passed to hipBLASLt)
    CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &one,
                       d_ab.p, CUDA_R_16BF, K - 1, d_bb.p, CUDA_R_16BF, K, &zero,
                       d_cf.p, CUDA_R_32F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS);
    CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &one,
                       d_ab.p, CUDA_R_16BF, K, d_bb.p, CUDA_R_16BF, K, &zero,
                       d_cf.p, CUDA_R_32F, M - 1, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS);
    (void) cudaGetLastError();

    // 5. Cold HIP Graph capture on a fresh handle & fresh shape (ws=0 path, never previously warmed)
    {
        const int CM = 96, CN = 48, CK = 128;
        const auto caf = rng.vec(size_t(CM) * CK, 0.2f), cbf = rng.vec(size_t(CN) * CK, 0.2f);
        std::vector<__half> cah(caf.size()), cbh(cbf.size());
        for (size_t i = 0; i < cah.size(); ++i) cah[i] = __float2half_rn(caf[i]);
        for (size_t i = 0; i < cbh.size(); ++i) cbh[i] = __float2half_rn(cbf[i]);
        DevBuf<__half> d_cah{cah.size()}, d_cbh{cbh.size()}, d_cch{size_t(CM) * CN};
        d_cah.upload(cah); d_cbh.upload(cbh);

        cublasHandle_t h_cold = nullptr;
        CHECK(cublasCreate(&h_cold) == CUBLAS_STATUS_SUCCESS && h_cold != nullptr);
        cudaStream_t cap_s = nullptr, sib_s = nullptr;
        CHECK(cudaStreamCreateWithFlags(&cap_s, cudaStreamNonBlocking) == cudaSuccess);
        CHECK(cudaStreamCreateWithFlags(&sib_s, cudaStreamNonBlocking) == cudaSuccess);

        CHECK(cublasSetStream(h_cold, cap_s) == CUBLAS_STATUS_SUCCESS);
        cudaGraph_t gr_cold = nullptr;
        cudaGraphExec_t gx_cold = nullptr;
        CHECK(cudaStreamBeginCapture(cap_s, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
        CHECK(cublasGemmEx(h_cold, CUBLAS_OP_T, CUBLAS_OP_N, CM, CN, CK, &one,
                           d_cah.p, CUDA_R_16F, CK, d_cbh.p, CUDA_R_16F, CK, &zero,
                           d_cch.p, CUDA_R_16F, CM, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
        CHECK(cudaStreamEndCapture(cap_s, &gr_cold) == cudaSuccess && gr_cold != nullptr);
        CHECK(cudaGraphInstantiate(&gx_cold, gr_cold, 0) == cudaSuccess && gx_cold != nullptr);
        CHECK(cudaMemsetAsync(d_cch.p, 0, size_t(CM) * CN * sizeof(__half), cap_s) == cudaSuccess);
        CHECK(cudaGraphLaunch(gx_cold, cap_s) == cudaSuccess);
        CHECK(cudaStreamSynchronize(cap_s) == cudaSuccess);
        const auto got_cold = d_cch.download(size_t(CM) * CN);
        for (int n = 0; n < CN; ++n) {
            for (int m = 0; m < CM; ++m) {
                float s = 0.f;
                for (int k = 0; k < CK; ++k) {
                    s += __half2float(cah[size_t(m) * CK + k]) * __half2float(cbh[size_t(n) * CK + k]);
                }
                CHECK(std::fabs(__half2float(got_cold[size_t(n) * CM + m]) - s) < 2e-2f);
            }
        }
        CHECK(cudaGraphExecDestroy(gx_cold) == cudaSuccess);
        CHECK(cudaGraphDestroy(gr_cold) == cudaSuccess);

        // 6. Sibling capture preservation: eager GEMM (allocating own_ws) + destroying a pre-warmed handle
        //    (active hipBLASLt + own_ws) succeed while cap_s captures; cublasCreate inside capture is rejected
        //    cleanly without entering rocBLAS/hipBLASLt or invalidating cap_s.
        cublasHandle_t h_pre = nullptr;
        CHECK(cublasCreate(&h_pre) == CUBLAS_STATUS_SUCCESS && h_pre != nullptr);
        CHECK(cublasSetStream(h_pre, sib_s) == CUBLAS_STATUS_SUCCESS);
        CHECK(cublasGemmEx(h_pre, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &one,
                           d_ab.p, CUDA_R_16BF, K, d_bb.p, CUDA_R_16BF, K, &zero,
                           d_cf.p, CUDA_R_32F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
        CHECK(cudaStreamSynchronize(sib_s) == cudaSuccess);

        CHECK(cublasSetStream(h_cold, sib_s) == CUBLAS_STATUS_SUCCESS);
        CHECK(cudaMemsetAsync(d_cf.p, 0, size_t(M) * N * sizeof(float), sib_s) == cudaSuccess);
        CHECK(cudaStreamBeginCapture(cap_s, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
        CHECK(cublasGemmEx(h_cold, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &one,
                           d_ab.p, CUDA_R_16BF, K, d_bb.p, CUDA_R_16BF, K, &zero,
                           d_cf.p, CUDA_R_32F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
        cublasHandle_t h_tmp = reinterpret_cast<cublasHandle_t>(uintptr_t(0x1u));
        CHECK(cublasCreate(&h_tmp) != CUBLAS_STATUS_SUCCESS && h_tmp == nullptr);
        CHECK(cublasDestroy(h_pre) == CUBLAS_STATUS_SUCCESS);
        cudaGraph_t gr_sib = nullptr;
        CHECK(cudaStreamEndCapture(cap_s, &gr_sib) == cudaSuccess && gr_sib != nullptr);
        CHECK(cudaGraphDestroy(gr_sib) == cudaSuccess);
        CHECK(cudaStreamSynchronize(sib_s) == cudaSuccess);
        const auto ref_bf1 = ref_gemm(true, 1.f, 0.f);
        CHECK(max_diff(d_cf.download(size_t(M) * N), ref_bf1) < 5e-3f);

        // 7. Rebinding to another stream after own_ws was bound to sib_s + odd 2-byte offset (poison d_cf first!)
        CHECK(cublasSetStream(h_cold, cap_s) == CUBLAS_STATUS_SUCCESS);
        CHECK(cudaMemsetAsync(d_cf.p, 0, size_t(M) * N * sizeof(float), cap_s) == cudaSuccess);
        DevBuf<__nv_bfloat16> d_ab_off{ab.size() + 1u}, d_bb_off{bb.size() + 1u};
        CHECK(cudaMemcpy(d_ab_off.p + 1, ab.data(), ab.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_bb_off.p + 1, bb.data(), bb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cublasGemmEx(h_cold, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &one,
                           d_ab_off.p + 1, CUDA_R_16BF, K, d_bb_off.p + 1, CUDA_R_16BF, K, &zero,
                           d_cf.p, CUDA_R_32F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
        CHECK(cudaStreamSynchronize(cap_s) == cudaSuccess);
        CHECK(max_diff(d_cf.download(size_t(M) * N), ref_bf1) < 5e-3f);

        // 8. Pre-existing sticky HIP error must be surfaced and NOT consumed by hipBLASLt
        void * oom_ptr = nullptr;
        CHECK(cudaMalloc(&oom_ptr, size_t(1) << 62) == cudaErrorMemoryAllocation);
        CHECK(cublasGemmEx(h_cold, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &one,
                           d_ab.p, CUDA_R_16BF, K, d_bb.p, CUDA_R_16BF, K, &zero,
                           d_cf.p, CUDA_R_32F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS);
        CHECK(cudaGetLastError() == cudaErrorMemoryAllocation);

        // 9. Destroy handle AFTER destroying its bound stream (must never touch destroyed stream)
        CHECK(cudaStreamDestroy(sib_s) == cudaSuccess);
        CHECK(cudaStreamDestroy(cap_s) == cudaSuccess);
        CHECK(cublasDestroy(h_cold) == CUBLAS_STATUS_SUCCESS);
    }

    const uint64_t hits = tqllm_hip_blas::lt_hits(h);
    CHECK(cublasDestroy(h) == CUBLAS_STATUS_SUCCESS);
    std::fprintf(stderr, "nemochonk-hip: cublasGemmEx shim OK (lt_active=%d, lt_hits=%llu)\n",
                 int(has_lt), static_cast<unsigned long long>(hits));
}

void test_fp_kernels() {
    Rng rng{0x1111ull};
    constexpr float kCanaryF = -13.75f;
    const __nv_bfloat16 kCanaryB = __float2bfloat16_rn(kCanaryF);
    // 1. BF16 & F16 fp_matvec: scalar k%8!=0, vectorized multi-tile n=17, ldy = rows + 32 canary guard
    //    (covers all 8 padded 4-row CTAs), splitk4 (rows=64, 509, 512), non-split cliff (rows=2033, 2048).
    struct DenseCase { int rows; int k; int n; float amp; bool check_dq; };
    constexpr DenseCase kDenseCases[] = {
        {19, 37, 5, 0.25f, true},
        {37, 136, 17, 0.25f, true},
        {64, 2048, 17, 0.25f, true},
        {509, 2048, 5, 0.125f, false},
        {512, 2048, 5, 0.125f, false},
        {2033, 64, 5, 0.125f, false},
        {2048, 64, 5, 0.125f, false},
    };
    for (bool is_bf16 : {true, false}) {
        for (const auto & tc : kDenseCases) {
            const int rows = tc.rows, k = tc.k, n = tc.n, ldy = rows + 32;
            const auto wf = rng.vec(size_t(rows) * size_t(k), tc.amp);
            const auto xf = rng.vec(size_t(n) * size_t(k), tc.amp);
            std::vector<__half> xh(xf.size());
            std::vector<float> xq(xf.size()), wq(wf.size());
            for (size_t i = 0; i < xf.size(); ++i) {
                xh[i] = __float2half_rn(xf[i]);
                xq[i] = __half2float(xh[i]);
            }
            DevBuf<__half> d_x{xh.size()};
            d_x.upload(xh);
            std::vector<float> init_f(size_t(n) * size_t(ldy), kCanaryF);
            std::vector<__nv_bfloat16> init_b(size_t(n) * size_t(ldy), kCanaryB);
            DevBuf<float> d_yf{init_f.size()}, d_y1{size_t(ldy)};
            DevBuf<__nv_bfloat16> d_yb{init_b.size()};
            d_yf.upload(init_f);
            d_yb.upload(init_b);
            d_y1.upload(std::vector<float>(size_t(ldy), kCanaryF));
            DevBuf<__half> d_dq{tc.check_dq ? wf.size() : 1u};
            DevBuf<__nv_bfloat16> d_wb{is_bf16 ? wf.size() : 1u};
            DevBuf<__half> d_wh{is_bf16 ? 1u : wf.size()};
            if (is_bf16) {
                std::vector<__nv_bfloat16> wb(wf.size());
                for (size_t i = 0; i < wf.size(); ++i) { wb[i] = __float2bfloat16_rn(wf[i]); wq[i] = __bfloat162float(wb[i]); }
                d_wb.upload(wb);
            } else {
                std::vector<__half> wh(wf.size());
                for (size_t i = 0; i < wf.size(); ++i) { wh[i] = __float2half_rn(wf[i]); wq[i] = __half2float(wh[i]); }
                d_wh.upload(wh);
            }
            const void * d_wp = is_bf16 ? static_cast<const void *>(d_wb.p) : static_cast<const void *>(d_wh.p);
            if (tc.check_dq) {
                // Undersized and negative ldy must be refused before launching.
                for (int bad_ldy : {-1, rows - 1}) {
                    bool refused = false;
                    try {
                        tqllm_cuda::fp_matvec(is_bf16, d_wp, d_x.p, d_yf.p, true, rows, k, n, nullptr, bad_ldy);
                    } catch (const std::invalid_argument &) {
                        refused = true;
                    }
                    CHECK(refused);
                }
            }
            tqllm_cuda::fp_matvec(is_bf16, d_wp, d_x.p, d_yf.p, true, rows, k, n, nullptr, ldy);
            tqllm_cuda::fp_matvec(is_bf16, d_wp, d_x.p, d_yb.p, false, rows, k, n, nullptr, ldy);
            tqllm_cuda::fp_matvec(is_bf16, d_wp, d_x.p, d_y1.p, true, rows, k, 1, nullptr, ldy);
            if (tc.check_dq) tqllm_cuda::fp_dequant_h(is_bf16, d_wp, d_dq.p, wf.size(), nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto got_f = d_yf.download(init_f.size());
            const auto got_b = d_yb.download(init_b.size());
            const auto got_1 = d_y1.download(size_t(ldy));
            // Column 0 of batched launch must be bit-identical to n=1, and trailing canary rows stay untouched.
            for (int r = 0; r < rows; ++r) CHECK(std::memcmp(&got_f[size_t(r)], &got_1[size_t(r)], 4) == 0);
            for (int r = rows; r < ldy; ++r) CHECK(std::memcmp(&got_1[size_t(r)], &kCanaryF, 4) == 0);
            if (tc.check_dq) {
                const auto got_dq = d_dq.download(wf.size());
                for (size_t i = 0; i < wf.size(); ++i) {
                    CHECK(std::isfinite(__half2float(got_dq[i])));
                    CHECK(std::fabs(__half2float(got_dq[i]) - __half2float(__float2half_rn(wq[i]))) < 1e-5f);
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
                    update_max_finite(md_f, double(got_f[size_t(c) * size_t(ldy) + size_t(r)]), acc);
                    update_max_finite(md_b, double(__bfloat162float(got_b[size_t(c) * size_t(ldy) + size_t(r)])),
                                      double(round_bf16(float(acc))));
                }
            }
            CHECK(md_f < 1e-3 && md_b < 2e-2);
        }
    }

    // 2. fp_expert_matvec (BF16 & F16, sentinel untouched on e=-1 and trailing +32 canary guard, scalar k%8!=0,
    //    vec8, padded cliff rows=2033 & 2048, per_expert=false/true, and uint32 work-item overflow refusal)
    struct ExpCase { int E; int rows; int k; int n; float amp; };
    constexpr ExpCase kExpCases[] = {
        {4, 32, 37, 3, 0.25f},
        {4, 32, 128, 3, 0.25f},
        {2, 2033, 64, 2, 0.125f},
        {2, 2048, 64, 2, 0.125f},
    };
    const __nv_bfloat16 sentinel = __float2bfloat16_rn(7.5f);
    for (bool is_bf16 : {true, false}) {
        for (const auto & ec : kExpCases) {
            const int E = ec.E, rows = ec.rows, k = ec.k, n = ec.n, topk = 2;
            const auto wf = rng.vec(size_t(E) * size_t(rows) * size_t(k), ec.amp);
            std::vector<float> wq(wf.size());
            const auto xf = rng.vec(size_t(n * topk) * size_t(k), ec.amp);
            std::vector<__half> xh(xf.size());
            for (size_t i = 0; i < xf.size(); ++i) xh[i] = __float2half_rn(xf[i]);
            const std::vector<int> ids = (E == 4) ? std::vector<int>{0, 2, -1, 3, 1, 0} : std::vector<int>{0, -1, 1, 0};
            const size_t active_y = size_t(n * topk) * size_t(rows);
            std::vector<__nv_bfloat16> init_y(active_y + 32u, sentinel);
            DevBuf<__nv_bfloat16> d_y{init_y.size()};
            DevBuf<__half> d_x{xh.size()};
            DevBuf<int> d_ids{ids.size()};
            d_x.upload(xh); d_ids.upload(ids);
            DevBuf<__nv_bfloat16> d_wb{is_bf16 ? wf.size() : 1u};
            DevBuf<__half> d_wh{is_bf16 ? 1u : wf.size()};
            if (is_bf16) {
                std::vector<__nv_bfloat16> wb(wf.size());
                for (size_t i = 0; i < wf.size(); ++i) { wb[i] = __float2bfloat16_rn(wf[i]); wq[i] = __bfloat162float(wb[i]); }
                d_wb.upload(wb);
            } else {
                std::vector<__half> wh(wf.size());
                for (size_t i = 0; i < wf.size(); ++i) { wh[i] = __float2half_rn(wf[i]); wq[i] = __half2float(wh[i]); }
                d_wh.upload(wh);
            }
            const void * d_wp = is_bf16 ? static_cast<const void *>(d_wb.p) : static_cast<const void *>(d_wh.p);
            for (bool per_exp : {false, true}) {
                d_y.upload(init_y);
                tqllm_cuda::fp_expert_matvec(is_bf16, d_wp, d_x.p, d_y.p, rows, k, d_ids.p, n, topk, per_exp, nullptr);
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
                            acc += double(wq[size_t((e * rows + r) * k + j)]) * double(__half2float(xh[size_t(xr * k + j)]));
                        CHECK(std::isfinite(gv) && std::fabs(double(gv) - double(round_bf16(float(acc)))) < 2e-2);
                    }
                }
            }
            if (is_bf16 && ec.rows == 2048) {
                for (int bad_rows : {(1 << 27) - 3, 1 << 28, std::numeric_limits<int>::max()}) {
                    bool refused_dense = false, refused_exp = false;
                    try {
                        tqllm_cuda::fp_matvec(true, d_wp, d_x.p, d_y.p, false, bad_rows, 64, 1, nullptr, bad_rows);
                    } catch (const std::invalid_argument &) {
                        refused_dense = true;
                    }
                    try {
                        tqllm_cuda::fp_expert_matvec(true, d_wp, d_x.p, d_y.p, bad_rows, 64, d_ids.p, 1, 1, false, nullptr);
                    } catch (const std::invalid_argument &) {
                        refused_exp = true;
                    }
                    CHECK(refused_dense && refused_exp);
                }
            }
        }
    }
    std::fprintf(stderr, "nemochonk-hip: fp_hip kernels OK\n");
}

void test_mxfp4_kernels() {
    Rng rng{0x2222ull};
    // 1. mxfp4_dequant_h (incl. extreme E8M0 scales) + mxfp4_matvec (n=1,9, ldy, bit-exact n=1 vs n=9) + alignment/ldy refusal
    {
        const int rows = 70, k = 256, n = 9, ldy = 75;
        std::vector<uint8_t> w, aux;
        std::vector<float> ref_w;
        make_split_mxfp4(rng, rows, k, w, aux, ref_w, /*extreme_scales=*/true);
        DevBuf<uint8_t> d_w{w.size()}, d_a{aux.size()};
        DevBuf<__half> d_dq{size_t(rows) * size_t(k)};
        d_w.upload(w); d_a.upload(aux);
        tqllm_cuda::mxfp4_dequant_h(d_w.p, d_a.p, d_dq.p, rows, k, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto got_dq = d_dq.download(size_t(rows) * size_t(k));
        for (size_t i = 0; i < ref_w.size(); ++i) {
            CHECK(std::isfinite(__half2float(got_dq[i])));
            CHECK(std::fabs(__half2float(got_dq[i]) - __half2float(__float2half_rn(ref_w[i]))) == 0.0f);
        }

        const auto xf = rng.vec(size_t(n) * size_t(k), 0.25f);
        std::vector<__half> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = __float2half_rn(xf[i]);
        DevBuf<__half> d_x{xh.size()};
        d_x.upload(xh);
        DevBuf<float> d_yf{size_t(n) * size_t(ldy)}, d_y1{size_t(rows)};
        DevBuf<__nv_bfloat16> d_yb{size_t(n) * size_t(ldy)};
        tqllm_cuda::mxfp4_matvec(d_w.p, d_a.p, d_x.p, d_yf.p, true, rows, k, n, nullptr, ldy);
        tqllm_cuda::mxfp4_matvec(d_w.p, d_a.p, d_x.p, d_yb.p, false, rows, k, n, nullptr, ldy);
        tqllm_cuda::mxfp4_matvec(d_w.p, d_a.p, d_x.p, d_y1.p, true, rows, k, 1, nullptr, rows);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto gf = d_yf.download(size_t(n) * size_t(ldy));
        const auto gb = d_yb.download(size_t(n) * size_t(ldy));
        const auto g1 = d_y1.download(size_t(rows));
        for (int r = 0; r < rows; ++r) CHECK(std::memcmp(&gf[size_t(r)], &g1[size_t(r)], 4) == 0);
        for (int nc : {2, 3, 5, 7}) {
            DevBuf<float> d_ync{size_t(nc) * size_t(ldy)};
            tqllm_cuda::mxfp4_matvec(d_w.p, d_a.p, d_x.p, d_ync.p, true, rows, k, nc, nullptr, ldy);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto gnc = d_ync.download(size_t(nc) * size_t(ldy));
            for (int r = 0; r < rows; ++r) CHECK(std::memcmp(&gnc[size_t(r)], &g1[size_t(r)], 4) == 0);
        }
        for (int c = 0; c < n; ++c) {
            for (int r = 0; r < rows; ++r) {
                double acc = 0.0;
                for (int j = 0; j < k; ++j)
                    acc += double(ref_w[size_t(r) * size_t(k) + size_t(j)]) * double(__half2float(xh[size_t(c) * size_t(k) + size_t(j)]));
                const double tol_f = std::max(1e-3, std::fabs(acc) * 1e-4);
                const double tol_b = std::max(2e-2, std::fabs(acc) * 2e-2);
                CHECK(std::isfinite(gf[size_t(c) * size_t(ldy) + size_t(r)]));
                CHECK(std::fabs(double(gf[size_t(c) * size_t(ldy) + size_t(r)]) - acc) < tol_f);
                CHECK(std::fabs(double(__bfloat162float(gb[size_t(c) * size_t(ldy) + size_t(r)])) - double(round_bf16(float(acc)))) < tol_b);
            }
        }
        // Misaligned x+1 and invalid ldy (negative / undersized) must be refused explicitly.
        bool refused_align = false;
        try {
            tqllm_cuda::mxfp4_matvec(d_w.p, d_a.p, d_x.p + 1, d_y1.p, true, rows, k, 1, nullptr, rows);
        } catch (const std::invalid_argument &) {
            refused_align = true;
        }
        CHECK(refused_align);
        for (int bad_ldy : {-4, rows - 1}) {
            bool refused_ldy = false;
            try {
                tqllm_cuda::mxfp4_matvec(d_w.p, d_a.p, d_x.p, d_yf.p, true, rows, k, n, nullptr, bad_ldy);
            } catch (const std::invalid_argument &) {
                refused_ldy = true;
            }
            CHECK(refused_ldy);
        }

        // High E8M0 scale (e=200 -> 2^72, above FP16 max) must stay exact in FP32 mxfp4_matvec.
        {
            std::vector<uint8_t> hw(16, 0x11u);  // nibbles 1.0 -> 32 weights of 1.0
            std::vector<uint8_t> ha(1, 200u);    // 2^(200-128) = 2^72
            std::vector<__half> hx(32, __float2half_rn(0.0625f));  // 2^-4 -> sum = 32 * 2^72 * 2^-4 = 2^73
            DevBuf<uint8_t> d_hw{hw.size()}, d_ha{ha.size()};
            DevBuf<__half> d_hx{hx.size()};
            DevBuf<float> d_hy{1u};
            d_hw.upload(hw); d_ha.upload(ha); d_hx.upload(hx);
            tqllm_cuda::mxfp4_matvec(d_hw.p, d_ha.p, d_hx.p, d_hy.p, true, 1, 32, 1, nullptr, 1);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const float expected = 32.0f * host_e8m0(200u) * 0.0625f;
            const float got = d_hy.download(1)[0];
            CHECK(std::isfinite(got) && std::fabs(got - expected) <= std::fabs(expected) * 1e-6f);
        }

        // Exact sequential nested-FMA cancellation at E8M0=254 (d=2^126): must stay finite 0.0f (no +/-Inf -> NaN).
        {
            std::vector<uint8_t> cw(32, 0x11u);  // k=64 -> 2 blocks of 32 weights = 1.0
            std::vector<uint8_t> ca(2, 254u);    // d = 2^126
            std::vector<__half> cx(64, __float2half_rn(0.0f));
            const float v_small = std::ldexp(1.0f, -12);
            const float v_neg = -(v_small + std::ldexp(1.0f, -22));
            const float blk0[10] = {2.0f, -2.0f, 2.0f, 0.0f, 2.0f, 0.0f, v_small, 0.0f, v_neg, 0.0f};
            for (int i = 0; i < 10; ++i) {
                cx[size_t(i)] = __float2half_rn(blk0[i]);
                cx[size_t(32 + i)] = __float2half_rn(-blk0[i]);
            }
            DevBuf<uint8_t> d_cw{cw.size()}, d_ca{ca.size()};
            DevBuf<__half> d_cx{cx.size()};
            DevBuf<float> d_cy{1u};
            d_cw.upload(cw); d_ca.upload(ca); d_cx.upload(cx);
            tqllm_cuda::mxfp4_matvec(d_cw.p, d_ca.p, d_cx.p, d_cy.p, true, 1, 64, 1, nullptr, 1);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const float got = d_cy.download(1)[0];
            CHECK(std::isfinite(got) && got == 0.0f);
        }
    }

    // 2. mxfp4_expert_matvec / matvec2 / dedup / dedup2 (kW=8,16,32; rows=41 & rows=1 exercise partial CTA + wave32 smask!)
    static constexpr std::pair<int, int> kExpCases[] = {{256, 41}, {1024, 41}, {3072, 41}, {256, 1}};
    for (const auto [k, rows] : kExpCases) {
        const int E = 4, n = 5, topk = 2, total = n * topk;
        std::vector<uint8_t> wa, aa, wb, ab;
        std::vector<float> ref_a, ref_b;
        make_split_mxfp4(rng, E * rows, k, wa, aa, ref_a);
        make_split_mxfp4(rng, E * rows, k, wb, ab, ref_b);
        const auto xf = rng.vec(size_t(total) * size_t(k), 0.15f);
        std::vector<__half> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = __float2half_rn(xf[i]);
        const std::vector<int> ids = {0, 1, 0, 2, 0, -1, 1, 0, 3, 3};
        const std::vector<int> slot_of = {0, 1, 2, 3};
        const __nv_bfloat16 sentinel = __float2bfloat16_rn(-5.25f);
        std::vector<__nv_bfloat16> init_y(size_t(total * rows), sentinel);
        DevBuf<uint8_t> d_wa{wa.size()}, d_aa{aa.size()}, d_wb{wb.size()}, d_ab{ab.size()};
        DevBuf<__half> d_x{xh.size()};
        DevBuf<int> d_ids{ids.size()}, d_slot_of{slot_of.size()}, d_slots{size_t(total)};
        DevBuf<int> d_dmap_gu{size_t(total) * size_t(tqllm_cuda::kDedupStride)};
        DevBuf<int> d_dmap_dn{size_t(total) * size_t(tqllm_cuda::kDedupStride)};
        DevBuf<__nv_bfloat16> d_ya{init_y.size()}, d_yb{init_y.size()};
        DevBuf<__nv_bfloat16> d_ya2{init_y.size()}, d_yb2{init_y.size()};
        DevBuf<__nv_bfloat16> d_yda{init_y.size()}, d_ydb{init_y.size()}, d_yd1{init_y.size()};
        d_wa.upload(wa); d_aa.upload(aa); d_wb.upload(wb); d_ab.upload(ab);
        d_x.upload(xh); d_ids.upload(ids); d_slot_of.upload(slot_of);
        d_ya.upload(init_y); d_yb.upload(init_y); d_ya2.upload(init_y); d_yb2.upload(init_y);
        d_yda.upload(init_y); d_ydb.upload(init_y); d_yd1.upload(init_y);

        tqllm_cuda::mxfp4_expert_matvec(d_wa.p, d_aa.p, d_x.p, d_ya.p, rows, k, d_ids.p, n, topk, false, nullptr);
        tqllm_cuda::mxfp4_expert_matvec(d_wb.p, d_ab.p, d_x.p, d_yb.p, rows, k, d_ids.p, n, topk, false, nullptr);
        tqllm_cuda::mxfp4_expert_matvec2(d_wa.p, d_aa.p, d_wb.p, d_ab.p, d_x.p, d_ya2.p, d_yb2.p, rows, k, d_ids.p, n, topk, nullptr);
        tqllm_cuda::moe_dedup_maps(d_ids.p, d_slot_of.p, total, topk, d_slots.p, d_dmap_gu.p, d_dmap_dn.p, total, nullptr);
        tqllm_cuda::mxfp4_expert_matvec_dedup(d_wa.p, d_aa.p, d_x.p, d_yd1.p, rows, k, d_dmap_gu.p, total, nullptr);
        tqllm_cuda::mxfp4_expert_matvec_dedup2(d_wa.p, d_aa.p, d_wb.p, d_ab.p, d_x.p, d_yda.p, d_ydb.p, rows, k, d_dmap_gu.p, total, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);

        const auto ya = d_ya.download(init_y.size());
        const auto yb = d_yb.download(init_y.size());
        CHECK(std::memcmp(ya.data(), d_ya2.download(init_y.size()).data(), ya.size() * 2) == 0);
        CHECK(std::memcmp(yb.data(), d_yb2.download(init_y.size()).data(), yb.size() * 2) == 0);
        CHECK(std::memcmp(ya.data(), d_yd1.download(init_y.size()).data(), ya.size() * 2) == 0);
        CHECK(std::memcmp(ya.data(), d_yda.download(init_y.size()).data(), ya.size() * 2) == 0);
        CHECK(std::memcmp(yb.data(), d_ydb.download(init_y.size()).data(), yb.size() * 2) == 0);

        // Verify against independent CPU reference AND check e=-1 kept the non-zero sentinel untouched!
        for (int a = 0; a < total; ++a) {
            const int e = ids[size_t(a)];
            const int xr = a / topk;
            for (int r = 0; r < rows; ++r) {
                const float ga = __bfloat162float(ya[size_t(a * rows + r)]);
                const float gb = __bfloat162float(yb[size_t(a * rows + r)]);
                if (e < 0) {
                    CHECK(ga == __bfloat162float(sentinel) && gb == __bfloat162float(sentinel));
                    continue;
                }
                double acc_a = 0.0, acc_b = 0.0;
                for (int j = 0; j < k; ++j) {
                    const double xv = double(__half2float(xh[size_t(xr * k + j)]));
                    acc_a += double(ref_a[size_t((e * rows + r) * k + j)]) * xv;
                    acc_b += double(ref_b[size_t((e * rows + r) * k + j)]) * xv;
                }
                const float ra = round_bf16(float(acc_a));
                const float rb = round_bf16(float(acc_b));
                CHECK(std::isfinite(ga) && std::fabs(double(ga) - double(ra)) <= bf16_ulp(ra) * 1.01 + 1e-4);
                CHECK(std::isfinite(gb) && std::fabs(double(gb) - double(rb)) <= bf16_ulp(rb) * 1.01 + 1e-4);
            }
        }
    }

    // 3. mxfp4_expert_gemm (device & host counts, fused clamped ReLU^2, clamp<=0, all 1..4 WMMA col-group counts,
    //    active -1 sentinels, poisoned outputs, clamping counts > cap, counts==nullptr, multi-flush, extreme E8M0, NaN, grid-stride)
    {
        const int E = 8, rows = 135, k = 1024, topk = 2;
        const std::vector<int> h_counts = {0, 1, 17, 32, 43, 49, 64, 130};
        const int cap = 130;
        int total_asg = 0;
        for (int c : h_counts) total_asg += c;
        const int out_rows = total_asg + 1;  // extra trailing canary row must remain untouched
        std::vector<int> h_groups(size_t(E) * size_t(cap), -1);
        int cur = 0;
        for (int e = 0; e < E; ++e) {
            for (int j = 0; j < h_counts[size_t(e)]; ++j) {
                // Inject interior -1 sentinels inside both narrow (e=2, cnt=17) and wide (e=5, cnt=49) active groups.
                if ((e == 2 && j == 5) || (e == 5 && j == 33)) continue;
                h_groups[size_t(e) * size_t(cap) + size_t(j)] = cur++;
            }
        }
        std::vector<uint8_t> w, aux;
        std::vector<float> ref_w;
        make_split_mxfp4(rng, E * rows, k, w, aux, ref_w);
        const auto xf = rng.vec(size_t(total_asg) * size_t(k), 0.12f);
        std::vector<__half> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = __float2half_rn(xf[i]);

        const size_t y_elems = size_t(out_rows) * size_t(rows);
        DevBuf<uint8_t> d_w{w.size()}, d_a{aux.size()};
        DevBuf<__half> d_x{xh.size()}, d_yact{y_elems}, d_yact_dev{y_elems};
        DevBuf<int> d_cnt{h_counts.size()}, d_grp{h_groups.size()};
        DevBuf<__nv_bfloat16> d_ydev{y_elems}, d_yhost{y_elems};
        d_w.upload(w); d_a.upload(aux); d_x.upload(xh); d_cnt.upload(h_counts); d_grp.upload(h_groups);

        // Empty capacity/experts must return cleanly even with null counts/groups (matching CUDA).
        tqllm_cuda::mxfp4_expert_gemm(d_w.p, d_a.p, d_x.p, d_ydev.p, rows, k, nullptr, nullptr, 0, E, topk, false, nullptr);
        // Misaligned x+1 must be refused on both device-count and host-count paths.
        for (const int * hc : {static_cast<const int *>(nullptr), h_counts.data()}) {
            bool refused = false;
            try {
                tqllm_cuda::mxfp4_expert_gemm_with_host_counts(d_w.p, d_a.p, d_x.p + 1, d_ydev.p, rows, k,
                                                               d_cnt.p, hc, d_grp.p, cap, E, topk, false, nullptr);
            } catch (const std::invalid_argument &) {
                refused = true;
            }
            CHECK(refused);
        }

        const uint16_t kCanary = 0x5A5Au;
        for (bool per_exp : {false, true}) {
            const float clamp = per_exp ? 0.0f : 16.0f;
            CHECK(cudaMemset(d_ydev.p, 0x5A, y_elems * 2) == cudaSuccess);
            CHECK(cudaMemset(d_yhost.p, 0x5A, y_elems * 2) == cudaSuccess);
            CHECK(cudaMemset(d_yact.p, 0x5A, y_elems * 2) == cudaSuccess);
            CHECK(cudaMemset(d_yact_dev.p, 0x5A, y_elems * 2) == cudaSuccess);

            // Also pass counts == nullptr on host-count path for per_exp == true to verify null device counts work.
            const int * host_dev_cnt = per_exp ? nullptr : d_cnt.p;
            tqllm_cuda::mxfp4_expert_gemm(d_w.p, d_a.p, d_x.p, d_ydev.p, rows, k, d_cnt.p, d_grp.p, cap, E, topk, per_exp, nullptr);
            tqllm_cuda::mxfp4_expert_gemm_with_host_counts(d_w.p, d_a.p, d_x.p, d_yhost.p, rows, k, host_dev_cnt, h_counts.data(),
                                                           d_grp.p, cap, E, topk, per_exp, nullptr);
            tqllm_cuda::mxfp4_expert_gemm_clamped_relu_sqr_h(d_w.p, d_a.p, d_x.p, d_yact.p, rows, k, clamp, host_dev_cnt,
                                                             h_counts.data(), d_grp.p, cap, E, topk, per_exp, nullptr);
            tqllm_cuda::mxfp4_expert_gemm_clamped_relu_sqr_h(d_w.p, d_a.p, d_x.p, d_yact_dev.p, rows, k, clamp, d_cnt.p,
                                                             nullptr, d_grp.p, cap, E, topk, per_exp, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);

            const auto ydev = d_ydev.download(y_elems);
            const auto yhost = d_yhost.download(y_elems);
            const auto yact = d_yact.download(y_elems);
            const auto yact_dev = d_yact_dev.download(y_elems);
            CHECK(std::memcmp(ydev.data(), yhost.data(), ydev.size() * 2) == 0);
            CHECK(std::memcmp(yact.data(), yact_dev.data(), yact.size() * 2) == 0);

            std::vector<uint8_t> written(size_t(out_rows), 0u);
            for (int e = 0; e < E; ++e) {
                for (int j = 0; j < h_counts[size_t(e)]; ++j) {
                    const int a = h_groups[size_t(e) * size_t(cap) + size_t(j)];
                    if (a < 0) continue;
                    written[size_t(a)] = 1u;
                    const int xr = per_exp ? a : (a / topk);
                    for (int r = 0; r < rows; ++r) {
                        double acc = 0.0;
                        for (int c = 0; c < k; ++c)
                            acc += double(ref_w[size_t((e * rows + r) * k + c)]) * double(__half2float(xh[size_t(xr * k + c)]));
                        const float rb = round_bf16(float(acc));
                        const float gy = __bfloat162float(ydev[size_t(a * rows + r)]);
                        CHECK(std::isfinite(gy) && std::fabs(double(gy) - double(rb)) <= bf16_ulp(rb) * 1.01 + 1e-4);
                        float ract = 0.0f;
                        if (gy > 0.0f) {
                            const float cc = (clamp > 0.0f) ? (clamp * std::tanh(gy / clamp)) : gy;
                            ract = cc * cc;
                        }
                        const float ga = __half2float(yact[size_t(a * rows + r)]);
                        const float ref_h = __half2float(__float2half_rn(ract));
                        CHECK(std::isfinite(ga) && std::fabs(double(ga) - double(ref_h)) <= std::max(1e-3, std::fabs(double(ref_h)) * 2e-3));
                    }
                }
            }
            // Untouched rows (including skipped -1 slots and trailing canary row) must preserve exact 0x5A5A bits.
            for (int a = 0; a < out_rows; ++a) {
                if (written[size_t(a)]) continue;
                for (int r = 0; r < rows; ++r) {
                    uint16_t b0 = 0, b1 = 0;
                    std::memcpy(&b0, &ydev[size_t(a * rows + r)], 2);
                    std::memcpy(&b1, &yact[size_t(a * rows + r)], 2);
                    CHECK(b0 == kCanary && b1 == kCanary);
                }
            }
        }

        // Counts > capacity clamping must match capped counts on both device-counts and host-counts paths.
        {
            std::vector<int> over_counts = h_counts;
            over_counts[7] = cap + 37;
            DevBuf<int> d_over{over_counts.size()};
            d_over.upload(over_counts);
            CHECK(cudaMemset(d_ydev.p, 0x5A, y_elems * 2) == cudaSuccess);
            CHECK(cudaMemset(d_yhost.p, 0x5A, y_elems * 2) == cudaSuccess);
            tqllm_cuda::mxfp4_expert_gemm(d_w.p, d_a.p, d_x.p, d_ydev.p, rows, k, d_over.p, d_grp.p, cap, E, topk, true, nullptr);
            tqllm_cuda::mxfp4_expert_gemm_with_host_counts(d_w.p, d_a.p, d_x.p, d_yhost.p, rows, k, nullptr,
                                                           over_counts.data(), d_grp.p, cap, E, topk, true, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto ydev = d_ydev.download(y_elems);
            const auto yhost = d_yhost.download(y_elems);
            CHECK(std::memcmp(ydev.data(), yhost.data(), ydev.size() * 2) == 0);
            uint16_t tail_b = 0;
            std::memcpy(&tail_b, &ydev[size_t(total_asg * rows)], 2);
            CHECK(tail_b == kCanary);
        }

        // Multi-flush host-counts GEMM (> 768 packed tiles: 400 experts x 2 tiles = 800 tiles) with distinct per-expert
        // weights and per-tile inputs (catches upper e-bit or j0>>6 aliasing across the 768-tile flush boundary).
        {
            const int mE = 400, mRows = 64, mK = 32, mCap = 65, mTotal = mE * mCap;
            std::vector<int> m_counts(size_t(mE), mCap);
            std::vector<int> m_groups(static_cast<size_t>(mTotal));
            for (int i = 0; i < mTotal; ++i) m_groups[size_t(i)] = i;
            std::vector<uint8_t> mw(size_t(mE) * size_t(mRows) * 16u);
            std::vector<uint8_t> ma(size_t(mE) * size_t(mRows));
            for (int e = 0; e < mE; ++e) {
                const uint8_t nib = uint8_t(1 + (e % 7));  // e2m1 in {1,2,3,4,6,8,12}
                const uint8_t byte_v = uint8_t(nib | (nib << 4));
                const uint8_t sc = uint8_t(126 + ((e / 7) % 4));  // 2^{-2..+1}
                std::memset(mw.data() + size_t(e) * size_t(mRows) * 16u, byte_v, size_t(mRows) * 16u);
                std::memset(ma.data() + size_t(e) * size_t(mRows), sc, size_t(mRows));
            }
            std::vector<__half> mx(size_t(mTotal) * size_t(mK));
            for (int e = 0; e < mE; ++e) {
                for (int j = 0; j < mCap; ++j) {
                    const float xv = (j < 64) ? 0.125f : 0.375f;  // distinct values for tile 0 (j0=0) vs tile 1 (j0=64)
                    const __half xhv = __float2half_rn(xv);
                    const size_t base = size_t(e * mCap + j) * size_t(mK);
                    for (int c = 0; c < mK; ++c) mx[base + size_t(c)] = xhv;
                }
            }
            DevBuf<uint8_t> dm_w{mw.size()}, dm_a{ma.size()};
            DevBuf<__half> dm_x{mx.size()};
            DevBuf<int> dm_cnt{m_counts.size()}, dm_grp{m_groups.size()};
            DevBuf<__nv_bfloat16> dm_yh{size_t(mTotal) * size_t(mRows)}, dm_yd{size_t(mTotal) * size_t(mRows)};
            dm_w.upload(mw); dm_a.upload(ma); dm_x.upload(mx); dm_cnt.upload(m_counts); dm_grp.upload(m_groups);
            CHECK(cudaMemset(dm_yh.p, 0x5A, size_t(mTotal) * size_t(mRows) * 2) == cudaSuccess);
            CHECK(cudaMemset(dm_yd.p, 0x5A, size_t(mTotal) * size_t(mRows) * 2) == cudaSuccess);
            tqllm_cuda::mxfp4_expert_gemm_with_host_counts(dm_w.p, dm_a.p, dm_x.p, dm_yh.p, mRows, mK, nullptr,
                                                           m_counts.data(), dm_grp.p, mCap, mE, 1, true, nullptr);
            tqllm_cuda::mxfp4_expert_gemm(dm_w.p, dm_a.p, dm_x.p, dm_yd.p, mRows, mK, dm_cnt.p,
                                          dm_grp.p, mCap, mE, 1, true, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto yh = dm_yh.download(size_t(mTotal) * size_t(mRows));
            const auto yd = dm_yd.download(size_t(mTotal) * size_t(mRows));
            CHECK(std::memcmp(yh.data(), yd.data(), yh.size() * 2) == 0);
            static constexpr float kE2m1Pos[8] = {0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f};
            for (int e = 0; e < mE; ++e) {
                const float wv = kE2m1Pos[1 + (e % 7)] * host_e8m0(uint8_t(126 + ((e / 7) % 4)));
                for (int j : {0, 63, 64}) {
                    const float xv = (j < 64) ? 0.125f : 0.375f;
                    const float want = round_bf16(32.0f * wv * xv);
                    const float got0 = __bfloat162float(yh[size_t((e * mCap + j) * mRows)]);
                    const float gotL = __bfloat162float(yh[size_t((e * mCap + j) * mRows + (mRows - 1))]);
                    CHECK(got0 == want && gotL == want);
                }
            }
        }

        // Extreme E8M0 scales (subnormal e=0,1; FP16-underflow e=100; FP16-overflow e=200 -> 2^72) + NaN column
        // isolation across device-counts, host-counts, and fused clamped ReLU^2 (NaN -> +0.0h).
        {
            const int sRows = 16, sK = 32;
            const std::vector<int> s_counts = {4}, s_groups = {0, 1, 2, 3};
            static constexpr uint8_t kScales[4] = {0u, 1u, 100u, 200u};
            std::vector<uint8_t> sw(size_t(sRows) * 16u, 0x11u);
            std::vector<uint8_t> sa(static_cast<size_t>(sRows));
            for (int r = 0; r < sRows; ++r) sa[size_t(r)] = kScales[r & 3];
            std::vector<__half> sx(4u * size_t(sK), __float2half_rn(0.0625f));
            const uint16_t h_qnan = 0x7E00u;
            std::memcpy(&sx[size_t(1 * sK + 7)], &h_qnan, 2);  // poison column 1 with NaN
            DevBuf<uint8_t> d_sw{sw.size()}, d_sa{sa.size()};
            DevBuf<__half> d_sx{sx.size()}, d_syact{4u * size_t(sRows)}, d_syact_dev{4u * size_t(sRows)};
            DevBuf<int> d_sc{s_counts.size()}, d_sg{s_groups.size()};
            DevBuf<__nv_bfloat16> d_syh{4u * size_t(sRows)}, d_syd{4u * size_t(sRows)};
            d_sw.upload(sw); d_sa.upload(sa); d_sx.upload(sx); d_sc.upload(s_counts); d_sg.upload(s_groups);
            CHECK(cudaMemset(d_syh.p, 0x5A, 4u * size_t(sRows) * 2) == cudaSuccess);
            CHECK(cudaMemset(d_syd.p, 0x5A, 4u * size_t(sRows) * 2) == cudaSuccess);
            CHECK(cudaMemset(d_syact.p, 0x5A, 4u * size_t(sRows) * 2) == cudaSuccess);
            CHECK(cudaMemset(d_syact_dev.p, 0x5A, 4u * size_t(sRows) * 2) == cudaSuccess);

            tqllm_cuda::mxfp4_expert_gemm_with_host_counts(d_sw.p, d_sa.p, d_sx.p, d_syh.p, sRows, sK, nullptr,
                                                           s_counts.data(), d_sg.p, 4, 1, 1, true, nullptr);
            tqllm_cuda::mxfp4_expert_gemm(d_sw.p, d_sa.p, d_sx.p, d_syd.p, sRows, sK, d_sc.p,
                                          d_sg.p, 4, 1, 1, true, nullptr);
            tqllm_cuda::mxfp4_expert_gemm_clamped_relu_sqr_h(d_sw.p, d_sa.p, d_sx.p, d_syact.p, sRows, sK, 16.0f,
                                                             nullptr, s_counts.data(), d_sg.p, 4, 1, 1, true, nullptr);
            tqllm_cuda::mxfp4_expert_gemm_clamped_relu_sqr_h(d_sw.p, d_sa.p, d_sx.p, d_syact_dev.p, sRows, sK, 16.0f,
                                                             d_sc.p, nullptr, d_sg.p, 4, 1, 1, true, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);

            const auto syh = d_syh.download(4u * size_t(sRows));
            const auto syd = d_syd.download(4u * size_t(sRows));
            const auto syact = d_syact.download(4u * size_t(sRows));
            const auto syact_dev = d_syact_dev.download(4u * size_t(sRows));
            CHECK(std::memcmp(syh.data(), syd.data(), syh.size() * 2) == 0);
            CHECK(std::memcmp(syact.data(), syact_dev.data(), syact.size() * 2) == 0);
            for (int col = 0; col < 4; ++col) {
                for (int r = 0; r < sRows; ++r) {
                    const size_t idx = size_t(col * sRows + r);
                    const float got = __bfloat162float(syh[idx]);
                    uint16_t act_bits = 0;
                    std::memcpy(&act_bits, &syact[idx], 2);
                    if (col == 1) {
                        CHECK(std::isnan(got));
                        CHECK(act_bits == 0x0000u);  // fused clamped ReLU^2 maps NaN -> +0.0h
                    } else {
                        const float want = round_bf16(32.0f * host_e8m0(kScales[r & 3]) * 0.0625f);
                        CHECK(std::isfinite(got) && got == want);
                        float ract = 0.0f;
                        if (want > 0.0f) {
                            const float cc = 16.0f * std::tanh(want / 16.0f);
                            ract = cc * cc;
                        }
                        const float ref_h = __half2float(__float2half_rn(ract));
                        CHECK(std::isfinite(__half2float(syact[idx])) &&
                              std::fabs(double(__half2float(syact[idx])) - double(ref_h)) <= std::max(1e-3, std::fabs(double(ref_h)) * 2e-3));
                    }
                }
            }
        }

        // Packed-batch limit refusal (counts==nullptr when experts > 16384 or capacity > 262144) + grid-stride
        // fallback (total_y = 16385 * 5 = 81925 > 65535) with active experts on both sides of 65535.
        {
            const int gE = 16385, gRows = 16, gK = 32, gCap = 320;
            std::vector<int> g_counts(size_t(gE), 0);
            g_counts[0] = 1;
            g_counts[13107] = 1;  // y_idx = 13107 * 5 = 65535 (first grid-stride wrap!)
            g_counts[16384] = 1;  // y_idx = 16384 * 5 = 81920
            std::vector<int> g_groups(size_t(gE) * size_t(gCap), -1);
            g_groups[size_t(0) * size_t(gCap)] = 0;
            g_groups[size_t(13107) * size_t(gCap)] = 1;
            g_groups[size_t(16384) * size_t(gCap)] = 2;
            std::vector<uint8_t> gw(size_t(gE) * size_t(gRows) * 16u, 0x00u);
            std::vector<uint8_t> ga(size_t(gE) * size_t(gRows), 127u);
            std::memset(gw.data() + size_t(0) * size_t(gRows) * 16u, 0x11u, size_t(gRows) * 16u);      // w = 0.5
            std::memset(gw.data() + size_t(13107) * size_t(gRows) * 16u, 0x22u, size_t(gRows) * 16u);  // w = 1.0
            std::memset(gw.data() + size_t(16384) * size_t(gRows) * 16u, 0x33u, size_t(gRows) * 16u);  // w = 1.5
            std::vector<__half> gx(3u * size_t(gK), __float2half_rn(0.25f));
            DevBuf<uint8_t> d_gw{gw.size()}, d_ga{ga.size()};
            DevBuf<__half> d_gx{gx.size()};
            DevBuf<int> d_gc{g_counts.size()}, d_gg{g_groups.size()};
            DevBuf<__nv_bfloat16> d_gy{3u * size_t(gRows)};
            d_gw.upload(gw); d_ga.upload(ga); d_gx.upload(gx); d_gc.upload(g_counts); d_gg.upload(g_groups);

            // Refusal when counts == nullptr and experts > kMaxExperts or capacity > kMaxCapacity.
            for (auto [bad_e, bad_cap] : std::vector<std::pair<int, int>>{{16385, 1}, {1, 262145}}) {
                bool refused = false;
                try {
                    tqllm_cuda::mxfp4_expert_gemm_with_host_counts(d_gw.p, d_ga.p, d_gx.p, d_gy.p, gRows, gK, nullptr,
                                                                   g_counts.data(), d_gg.p, bad_cap, bad_e, 1, true, nullptr);
                } catch (const std::invalid_argument &) {
                    refused = true;
                }
                CHECK(refused);
            }

            // Valid fallback to grid-stride mxfp4_expert_gemm_k (with host_counts provided and counts != nullptr).
            CHECK(cudaMemset(d_gy.p, 0x5A, 3u * size_t(gRows) * 2) == cudaSuccess);
            tqllm_cuda::mxfp4_expert_gemm_with_host_counts(d_gw.p, d_ga.p, d_gx.p, d_gy.p, gRows, gK, d_gc.p,
                                                           g_counts.data(), d_gg.p, gCap, gE, 1, true, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto gy = d_gy.download(3u * size_t(gRows));
            const float wants[3] = {4.0f, 8.0f, 12.0f};
            for (int a = 0; a < 3; ++a) {
                for (int r = 0; r < gRows; ++r) {
                    CHECK(__bfloat162float(gy[size_t(a * gRows + r)]) == wants[a]);
                }
            }
        }
    }

    // 4. Shared mxfp4_row_to_col + mxfp4_col_to_row: verify intermediate column-major layout AND round-trip bit-exactness!
    {
        const int rows = 160, cols = 128;
        std::vector<uint8_t> w, aux;
        std::vector<float> ref_w;
        make_split_mxfp4(rng, rows, cols, w, aux, ref_w);
        // Host reference column-major layout: col_w[c, r/2] (low=r%32<16, high=r%32>=16), col_aux[c/32, r].
        std::vector<uint8_t> ref_cw(w.size(), 0u), ref_ca(aux.size(), 0u);
        const int nb = cols >> 5;
        for (int r = 0; r < rows; ++r) {
            for (int fb = 0; fb < nb; ++fb) {
                ref_ca[size_t(fb) * size_t(rows) + size_t(r)] = aux[size_t(r) * size_t(nb) + size_t(fb)];
                for (int j = 0; j < 16; ++j) {
                    const uint8_t b = w[size_t(r) * size_t(cols >> 1) + size_t(fb * 16 + j)];
                    const int r_blk = r >> 5, r_in = r & 31;
                    const size_t dst_off = size_t(r_blk * 16 + (r_in & 15));
                    const int shift = (r_in >= 16) ? 4 : 0;
                    ref_cw[size_t(fb * 32 + j) * size_t(rows >> 1) + dst_off] |= uint8_t((b & 0x0Fu) << shift);
                    ref_cw[size_t(fb * 32 + 16 + j) * size_t(rows >> 1) + dst_off] |= uint8_t((b >> 4) << shift);
                }
            }
        }
        DevBuf<uint8_t> d_rw{w.size()}, d_ra{aux.size()}, d_cw{w.size()}, d_ca{aux.size()}, d_rw2{w.size()}, d_ra2{aux.size()};
        d_rw.upload(w); d_ra.upload(aux);
        tqllm_cuda::mxfp4_row_to_col(d_rw.p, d_ra.p, d_cw.p, d_ca.p, rows, cols, nullptr);
        tqllm_cuda::mxfp4_col_to_row(d_cw.p, d_ca.p, d_rw2.p, d_ra2.p, rows, cols, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(d_cw.download(w.size()) == ref_cw);
        CHECK(d_ca.download(aux.size()) == ref_ca);
        CHECK(d_rw2.download(w.size()) == w);
        CHECK(d_ra2.download(aux.size()) == aux);
    }
    std::fprintf(stderr, "nemochonk-hip: mxfp4_hip + mxfp4_experts_hip + mxfp4_transpose OK\n");
}

void test_gdp_production_shape() {
    // Production NemoChonk Nano GDP shape: H=24, dk=128, dv=64, R=3 -> tests BOTH n<16 (128x64_k) and n>=16 (smem_prefill_k).
    Rng rng{0x4444ull};
    constexpr int H = 24, dk = 128, dv = 64, R = 3;
    constexpr float decay_min = -20.0f, rms_eps = 1e-5f, l2_eps = 1e-12f;
    const auto ssm_a_raw = rng.vec(H, 0.3f);
    std::vector<float> ssm_a(H);
    for (int h = 0; h < H; ++h) ssm_a[size_t(h)] = -std::exp(ssm_a_raw[size_t(h)]);
    const auto dt_bias = rng.vec(H, 0.2f);
    auto ssm_norm = rng.vec(size_t(H * dv), 0.1f);
    for (float & v : ssm_norm) v += 1.0f;

    for (int n : {5, 20}) {
        const auto q = rng.vec(size_t(n * H * dk), 0.3f);
        const auto k = rng.vec(size_t(n * R * H * dk), 0.3f);
        const auto v = rng.vec(size_t(n * R * H * dv), 0.3f);
        const auto gate = rng.vec(size_t(n * H * dv), 0.4f);
        const auto alpha = rng.vec(size_t(n * H), 0.4f);
        const auto beta = rng.vec(size_t(n * R * H), 0.4f);
        const auto state0 = rng.vec(size_t(H * dk * dv), 0.1f);

        // CPU reference
        std::vector<float> ref_st = state0;
        std::vector<float> ref_out(size_t(n * H * dv), 0.0f);
        const float q_scale = 1.0f / std::sqrt(float(dk));
        for (int h = 0; h < H; ++h) {
            float * sh = ref_st.data() + size_t(h * dk * dv);
            for (int t = 0; t < n; ++t) {
                const float x_a = alpha[size_t(t * H + h)] + dt_bias[size_t(h)];
                const float sp = (x_a > 20.0f) ? x_a : std::log1p(std::exp(x_a));
                float g = sp * ssm_a[size_t(h)];
                g = std::min(std::max(g, decay_min), 0.0f);
                const float dec = std::exp(g);
                for (int idx = 0; idx < dk * dv; ++idx) sh[idx] *= dec;
                for (int r = 0; r < R; ++r) {
                    const size_t rh = size_t(t * R + r) * size_t(H) + size_t(h);
                    const float * kp = k.data() + rh * dk;
                    double kss = 0.0;
                    for (int i = 0; i < dk; ++i) kss += double(kp[i]) * double(kp[i]);
                    const float inv_k = float(1.0 / std::sqrt(kss + double(l2_eps)));
                    std::vector<float> kn(dk);
                    for (int i = 0; i < dk; ++i) kn[size_t(i)] = kp[i] * inv_k;
                    const float bval = 1.0f / (1.0f + std::exp(-beta[rh]));
                    const float * vp = v.data() + rh * dv;
                    std::vector<float> delta(dv);
                    for (int j = 0; j < dv; ++j) {
                        double mem = 0.0;
                        for (int i = 0; i < dk; ++i) mem += double(sh[i * dv + j]) * double(kn[size_t(i)]);
                        delta[size_t(j)] = bval * (vp[j] - float(mem));
                    }
                    for (int i = 0; i < dk; ++i)
                        for (int j = 0; j < dv; ++j) sh[i * dv + j] += kn[size_t(i)] * delta[size_t(j)];
                }
                const size_t th = size_t(t * H + h);
                const float * qp = q.data() + th * dk;
                double qss = 0.0;
                for (int i = 0; i < dk; ++i) qss += double(qp[i]) * double(qp[i]);
                const float inv_q = float(1.0 / std::sqrt(qss + double(l2_eps))) * q_scale;
                double oss = 0.0;
                std::vector<float> o(dv);
                for (int j = 0; j < dv; ++j) {
                    double acc = 0.0;
                    for (int i = 0; i < dk; ++i) acc += double(sh[i * dv + j]) * double(qp[i] * inv_q);
                    const float gv = gate[th * dv + size_t(j)];
                    const float val = float(acc) * (gv / (1.0f + std::exp(-gv)));
                    o[size_t(j)] = val;
                    oss += double(val) * double(val);
                }
                const float inv_o = float(1.0 / std::sqrt(oss / double(dv) + double(rms_eps)));
                for (int j = 0; j < dv; ++j)
                    ref_out[th * dv + size_t(j)] = o[size_t(j)] * inv_o * ssm_norm[size_t(h * dv + j)];
            }
        }

        DevBuf<float> d_q{q.size()}, d_k{k.size()}, d_v{v.size()}, d_g{gate.size()}, d_a{alpha.size()}, d_b{beta.size()};
        DevBuf<float> d_sa{ssm_a.size()}, d_dt{dt_bias.size()}, d_sn{ssm_norm.size()}, d_st{state0.size()}, d_out{ref_out.size()};
        d_q.upload(q); d_k.upload(k); d_v.upload(v); d_g.upload(gate); d_a.upload(alpha); d_b.upload(beta);
        d_sa.upload(ssm_a); d_dt.upload(dt_bias); d_sn.upload(ssm_norm); d_st.upload(state0);
        gdp_recurrence_mamba2(d_q.p, d_k.p, d_v.p, d_g.p, d_a.p, d_b.p, d_sa.p, d_dt.p, d_sn.p,
                              d_st.p, d_out.p, H, dk, dv, R, decay_min, rms_eps, n, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(max_diff(ref_out, d_out.download(ref_out.size())) < 5e-4);
        CHECK(max_diff(ref_st, d_st.download(ref_st.size())) < 5e-4);
    }
    std::fprintf(stderr, "nemochonk-hip: GDP production shape (H=24, dk=128, dv=64, R=3, n=5 & n=20) OK\n");
}

void test_moe_and_gumbel_and_dsa() {
    Rng rng{0x3333ull};
    // 1. scatter_copy + moe_group_slots (checks d_grp indices, cap truncation, e>=experts filtering) + moe_dedup_maps
    {
        const std::vector<uint8_t> src = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
        DevBuf<uint8_t> d_s{src.size()}, d_d{src.size()};
        d_s.upload(src);
        CHECK(cudaMemset(d_d.p, 0, src.size()) == cudaSuccess);
        tqllm_cuda::ScatterItem items[2] = {
            {reinterpret_cast<const char *>(d_s.p), reinterpret_cast<char *>(d_d.p), 16},
            {reinterpret_cast<const char *>(d_s.p + 16), reinterpret_cast<char *>(d_d.p + 16), 3},
        };
        tqllm_cuda::scatter_copy(items, 2, nullptr, 2);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(d_d.download(src.size()) == src);

        // Expert 2 appears 3 times with cap=2 -> count=3, d_grp[2*2..2*2+1] gets 2 distinct valid assignments; e=99 ignored.
        const std::vector<int> slots = {2, 0, -1, 2, 99, 1, 2};
        DevBuf<int> d_sl{slots.size()}, d_cnt{4u}, d_grp{8u};
        d_sl.upload(slots);
        CHECK(cudaMemset(d_grp.p, 0xFF, 8u * sizeof(int)) == cudaSuccess);
        tqllm_cuda::moe_group_slots(d_sl.p, int(slots.size()), 4, 2, d_cnt.p, d_grp.p, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto cnt = d_cnt.download(4);
        const auto grp = d_grp.download(8);
        CHECK(cnt[0] == 1 && cnt[1] == 1 && cnt[2] == 3 && cnt[3] == 0);
        CHECK(grp[0] == 1 && grp[2] == 5 && grp[6] == -1);
        const std::set<int> e2_set = {grp[4], grp[5]};
        CHECK(e2_set.size() == 2 && e2_set.count(0) + e2_set.count(3) + e2_set.count(6) == 2);

        // moe_dedup_maps with nc=10 > kDedupCols(8) -> splits into 2 groups (8 + 2) for gu and dn!
        std::vector<int> ids10(10, 0);
        const std::vector<int> slot_of = {0};
        DevBuf<int> d_ids10{10u}, d_sof{1u}, d_sl10{10u};
        DevBuf<int> d_gu{10u * size_t(tqllm_cuda::kDedupStride)}, d_dn{10u * size_t(tqllm_cuda::kDedupStride)};
        d_ids10.upload(ids10); d_sof.upload(slot_of);
        tqllm_cuda::moe_dedup_maps(d_ids10.p, d_sof.p, 10, 1, d_sl10.p, d_gu.p, d_dn.p, 10, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto gu = d_gu.download(10u * size_t(tqllm_cuda::kDedupStride));
        CHECK(gu[0] == 0 && gu[1] == 8);
        CHECK(gu[tqllm_cuda::kDedupStride + 0] == 0 && gu[tqllm_cuda::kDedupStride + 1] == 2);
        CHECK(gu[2 * tqllm_cuda::kDedupStride + 0] == -1);
    }

    // 2. CPU-verified DSA Indexer (128x4 & 128x8, ties, d_pos != nullptr, 20K multi-block, exact verify == decode)
    //    + CPU-verified DSA MQA (16x256 & 32x256 Split-K, NaN propagation, exact verify == decode)
    for (auto [idx_h, n_head] : std::vector<std::pair<int, int>>{{4, 16}, {8, 32}}) {
        constexpr int idx_d = 128, hd = 256, top_k = 32, seq = 197, n_tok = 4;
        const int pos = seq - n_tok;
        const float w_scale = 1.0f / std::sqrt(float(idx_h * idx_d));
        const float scale = 1.0f / std::sqrt(float(hd));

        auto ik = rng.vec(size_t(seq * idx_d), 0.35f);
        for (int j = 50; j < 62; ++j) std::fill_n(ik.data() + size_t(j * idx_d), idx_d, 0.0f);  // ties!
        const auto kv_k = rng.vec(size_t(seq * hd), 0.3f), kv_v = rng.vec(size_t(seq * hd), 0.3f);
        const auto iq = rng.vec(size_t(n_tok * idx_h * idx_d), 0.35f);
        const auto iw = rng.vec(size_t(n_tok * idx_h), 0.6f);
        const auto q = rng.vec(size_t(n_tok * n_head * hd), 0.3f);

        // CPU oracle (BF16-quantized caches, FP32 queries)
        std::vector<float> ik_bf(ik.size()), k_bf(kv_k.size()), v_bf(kv_v.size());
        for (size_t i = 0; i < ik.size(); ++i) ik_bf[i] = round_bf16(ik[i]);
        for (size_t i = 0; i < kv_k.size(); ++i) k_bf[i] = round_bf16(kv_k[i]);
        for (size_t i = 0; i < kv_v.size(); ++i) v_bf[i] = round_bf16(kv_v[i]);

        std::vector<int> ref_topk(size_t(n_tok * top_k));
        std::vector<float> ref_mqa(size_t(n_tok * n_head * hd), 0.0f);
        for (int t = 0; t < n_tok; ++t) {
            const int vlen = pos + t + 1;
            std::vector<std::pair<float, int>> sc(static_cast<size_t>(vlen));
            for (int j = 0; j < vlen; ++j) {
                float tot = 0.0f;
                for (int h = 0; h < idx_h; ++h) {
                    double dot = 0.0;
                    for (int d = 0; d < idx_d; ++d)
                        dot += double(iq[size_t((t * idx_h + h) * idx_d + d)]) * double(ik_bf[size_t(j * idx_d + d)]);
                    if (dot > 0.0) tot += float(dot) * (iw[size_t(t * idx_h + h)] * w_scale);
                }
                sc[size_t(j)] = {tot, j};
            }
            std::stable_sort(sc.begin(), sc.end(), [](const auto & a, const auto & b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            });
            int * rk = ref_topk.data() + size_t(t * top_k);
            for (int i = 0; i < top_k; ++i) rk[i] = sc[size_t(i)].second;
            std::sort(rk, rk + top_k);

            for (int h = 0; h < n_head; ++h) {
                std::vector<double> lgt(top_k);
                double mx = -1e30;
                for (int i = 0; i < top_k; ++i) {
                    const int j = rk[i];
                    double dot = 0.0;
                    for (int d = 0; d < hd; ++d)
                        dot += double(q[size_t((t * n_head + h) * hd + d)]) * double(k_bf[size_t(j * hd + d)]);
                    lgt[size_t(i)] = dot * double(scale);
                    mx = std::max(mx, lgt[size_t(i)]);
                }
                double sum = 0.0;
                for (double & x : lgt) { x = std::exp(x - mx); sum += x; }
                for (int i = 0; i < top_k; ++i) {
                    const double p = lgt[size_t(i)] / sum;
                    const int j = rk[i];
                    for (int d = 0; d < hd; ++d)
                        ref_mqa[size_t((t * n_head + h) * hd + d)] += float(p * double(v_bf[size_t(j * hd + d)]));
                }
            }
        }

        DevBuf<float> d_k{kv_k.size()}, d_v{kv_v.size()}, d_ik{ik.size()};
        DevBuf<__nv_bfloat16> d_kc{kv_k.size()}, d_vc{kv_v.size()}, d_ikc{ik.size()};
        DevBuf<float> d_iq{iq.size()}, d_iw{iw.size()}, d_sc{size_t(n_tok * seq)};
        DevBuf<int> d_tk{size_t(n_tok * top_k)}, d_pos_dev{1u};
        DevBuf<float> d_q{q.size()}, d_o{q.size()}, d_o_one{q.size()};
        DevBuf<float> d_mscr{size_t(n_tok) * kDsaMqaMaxSplits * size_t(n_head) * kDsaMqaSplitStride};
        d_k.upload(kv_k); d_v.upload(kv_v); d_ik.upload(ik);
        d_iq.upload(iq); d_iw.upload(iw); d_q.upload(q);
        d_pos_dev.upload(std::vector<int>{pos});

        dsa_kv_write(d_k.p, d_v.p, d_ik.p, d_kc.p, d_vc.p, d_ikc.p, hd, idx_d, 0, seq, nullptr);
        dsa_indexer_topk(d_iq.p, d_iw.p, d_ikc.p, d_sc.p, d_tk.p, idx_h, idx_d, 0, n_tok, top_k, nullptr,
                         nullptr, d_pos_dev.p, seq);
        dsa_sparse_mqa(d_q.p, d_kc.p, d_vc.p, d_tk.p, d_o.p, n_head, hd, 0, n_tok, top_k, scale, nullptr, d_mscr.p, d_pos_dev.p);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(d_tk.download(ref_topk.size()) == ref_topk);
        CHECK(max_diff(ref_mqa, d_o.download(ref_mqa.size())) < 1e-4);

        // Bit-identical batched verify vs independent n=1 decode (with Split-K active!)
        for (int t = 0; t < n_tok; ++t) {
            dsa_sparse_mqa(d_q.p + size_t(t * n_head * hd), d_kc.p, d_vc.p, d_tk.p + size_t(t * top_k),
                           d_o_one.p + size_t(t * n_head * hd), n_head, hd, pos + t, 1, top_k, scale, nullptr, d_mscr.p);
        }
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto ob = d_o.download(q.size());
        const auto o1 = d_o_one.download(q.size());
        CHECK(std::memcmp(ob.data(), o1.data(), ob.size() * sizeof(float)) == 0);

        // Split-K NaN propagation (head 3 gets NaN; head 4 stays finite)
        auto q_nan = q;
        q_nan[size_t(3 * hd + 5)] = std::numeric_limits<float>::quiet_NaN();
        d_q.upload(q_nan);
        dsa_dense_mqa(d_q.p, d_kc.p, d_vc.p, d_o.p, n_head, hd, 64, 1, scale, nullptr, d_mscr.p);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto got_nan = d_o.download(size_t(n_head * hd));
        CHECK(std::isnan(got_nan[size_t(3 * hd)]) && std::isfinite(got_nan[size_t(4 * hd)]));
    }

    // 3. 20K long-context multi-block radix top-K (idx_h=8, seq=20003, top_k=2048, tie band; n=3 decode & n=32 WMMA)
    for (int ln : {3, 32}) {
        constexpr int long_seq = 20003, lk = 2048, idx_d = 128;
        std::vector<float> l_ik(size_t(long_seq * idx_d));
        for (int j = 0; j < long_seq; ++j) {
            const bool tie = (j >= 2000 && j < 4500);
            for (int d = 0; d < idx_d; ++d)
                l_ik[size_t(j * idx_d + d)] = tie ? 0.0f : (0.3f * std::sin(float(j * 5 + d * 11) * 0.01f));
        }
        const auto l_iq = rng.vec(size_t(ln * 8 * idx_d), 0.3f);
        const auto l_iw = rng.vec(size_t(ln * 8), 0.5f);
        DevBuf<float> dl_ik{l_ik.size()}, dl_iq{l_iq.size()}, dl_iw{l_iw.size()}, dl_sc{size_t(ln * long_seq)};
        DevBuf<__nv_bfloat16> dl_ikc{l_ik.size()};
        DevBuf<int> dl_1b{size_t(ln * lk)}, dl_mb{size_t(ln * lk)};
        DevBuf<uint32_t> dl_scr{size_t(ln * kDsaTopkScratchStride)};
        dl_ik.upload(l_ik); dl_iq.upload(l_iq); dl_iw.upload(l_iw);
        dsa_kv_write(dl_ik.p, dl_ik.p, dl_ik.p, dl_ikc.p, dl_ikc.p, dl_ikc.p, idx_d, idx_d, 0, long_seq, nullptr);
        dsa_indexer_topk(dl_iq.p, dl_iw.p, dl_ikc.p, dl_sc.p, dl_1b.p, 8, idx_d, long_seq - ln, ln, lk, nullptr, nullptr);
        dsa_indexer_topk(dl_iq.p, dl_iw.p, dl_ikc.p, dl_sc.p, dl_mb.p, 8, idx_d, long_seq - ln, ln, lk, nullptr, dl_scr.p);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(dl_1b.download(size_t(ln * lk)) == dl_mb.download(size_t(ln * lk)));
    }

    // 3b. Native wave32 BF16 WMMA DSA Lightning Indexer prefill (n > 8: idx_h in {4,8}, n in {9,17,32}, persistent
    //     multi-step > 4*sm_count*64 with trailing kNegInf tiles, tight padded-stride ik_cache, d_pos fallback,
    //     negative pos, bit-exact determinism, NaN-poisoned scores, and argument/alignment refusals)
    {
        constexpr int idx_d = 128;
        constexpr float kNegInf = -3.402823466e+38f;
        auto eval_idx_score = [&](const std::vector<float> & iq_v, const std::vector<float> & iw_v,
                                  const std::vector<float> & ik_v, int idx_h, int t, int j, float w_scale) -> float {
            float tot = 0.0f;
            for (int h = 0; h < idx_h; ++h) {
                const float * qh = iq_v.data() + (size_t(t) * size_t(idx_h) + size_t(h)) * idx_d;
                const float * kh = ik_v.data() + size_t(j) * idx_d;
                float dot = 0.0f;
                for (int d = 0; d < idx_d; ++d) dot += qh[d] * kh[d];
                if (dot > 0.0f) tot += dot * (iw_v[size_t(t) * size_t(idx_h) + size_t(h)] * w_scale);
            }
            return tot;
        };
        for (int idx_h : {4, 8}) {
            const float w_scale = 1.0f / std::sqrt(float(idx_h * idx_d));
            for (int n_tok : {9, 17, 32}) {
                const int seq = 197, pos = seq - n_tok, top_k = 32;
                auto ik_all = rng.vec(size_t(seq * idx_d), 0.35f);
                for (int j = 60; j < 72; ++j) std::fill_n(ik_all.data() + size_t(j * idx_d), idx_d, 0.0f);
                const auto iq = rng.vec(size_t(n_tok * idx_h * idx_d), 0.35f);
                const auto iw = rng.vec(size_t(n_tok * idx_h), 0.6f);
                std::vector<float> ik_bf(ik_all.size()), iq_bf(iq.size());
                for (size_t i = 0; i < ik_all.size(); ++i) ik_bf[i] = round_bf16(ik_all[i]);
                for (size_t i = 0; i < iq.size(); ++i) iq_bf[i] = round_bf16(iq[i]);

                std::vector<float> ref_sc(size_t(n_tok * seq));
                std::vector<int> ref_topk(size_t(n_tok * top_k));
                for (int t = 0; t < n_tok; ++t) {
                    const int vlen = pos + t + 1;
                    std::vector<std::pair<float, int>> scored(static_cast<size_t>(vlen));
                    for (int j = 0; j < seq; ++j) {
                        if (j >= vlen) { ref_sc[size_t(t * seq + j)] = kNegInf; continue; }
                        const float tot = eval_idx_score(iq_bf, iw, ik_bf, idx_h, t, j, w_scale);
                        ref_sc[size_t(t * seq + j)] = tot;
                        scored[size_t(j)] = {tot, j};
                    }
                    std::stable_sort(scored.begin(), scored.end(), [](const auto & a, const auto & b) {
                        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                    });
                    int * rk = ref_topk.data() + size_t(t * top_k);
                    for (int i = 0; i < top_k; ++i) rk[i] = scored[size_t(i)].second;
                    std::sort(rk, rk + top_k);
                }

                DevBuf<float> d_ik{ik_all.size()}, d_iq{iq.size()}, d_iw{iw.size()}, d_sc{ref_sc.size()}, d_sc2{ref_sc.size()};
                DevBuf<__nv_bfloat16> d_ikc{ik_all.size()};
                DevBuf<int> d_topk{ref_topk.size()};
                d_ik.upload(ik_all); d_iq.upload(iq); d_iw.upload(iw);
                CHECK(cudaMemset(d_sc.p, 0xFF, ref_sc.size() * sizeof(float)) == cudaSuccess);
                CHECK(cudaMemset(d_sc2.p, 0xFF, ref_sc.size() * sizeof(float)) == cudaSuccess);
                dsa_kv_write(d_ik.p, d_ik.p, d_ik.p, d_ikc.p, d_ikc.p, d_ikc.p, idx_d, idx_d, 0, seq, nullptr);
                dsa_indexer_topk(d_iq.p, d_iw.p, d_ikc.p, d_sc.p, d_topk.p, idx_h, idx_d, pos, n_tok, top_k, nullptr);
                dsa_indexer_scores_tc128(d_iq.p, d_iw.p, d_ikc.p, d_sc2.p, idx_h, pos, n_tok, seq, nullptr);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                const auto got_sc = d_sc.download(ref_sc.size());
                const auto got_sc2 = d_sc2.download(ref_sc.size());
                CHECK(std::memcmp(got_sc.data(), got_sc2.data(), ref_sc.size() * sizeof(float)) == 0);
                double max_valid_diff = 0.0;
                for (int t = 0; t < n_tok; ++t) {
                    const int vlen = pos + t + 1;
                    for (int j = 0; j < seq; ++j) {
                        const float a = got_sc[size_t(t * seq + j)], b = ref_sc[size_t(t * seq + j)];
                        if (j >= vlen) CHECK(a == b);
                        else update_max_finite(max_valid_diff, double(a), double(b));
                    }
                }
                CHECK(max_valid_diff < 1e-5);
                CHECK(d_topk.download(ref_topk.size()) == ref_topk);
            }
        }

        // Persistent multi-step (> 4 * sm_count * 64 keys) + trailing full & partial kNegInf tiles (0xFF NaN poison).
        const int p_sm = std::max(1, tqllm::device_caps().sm_count);
        const int p_seq = 4 * p_sm * 64 + 195;
        const int p_n = 33;
        const int p_pos = p_seq - p_n - 128;
        const int p_k = 32;
        const auto p_ik = rng.vec(size_t(p_seq) * idx_d, 0.35f);
        std::vector<float> p_ik_bf(p_ik.size());
        for (size_t i = 0; i < p_ik.size(); ++i) p_ik_bf[i] = round_bf16(p_ik[i]);
        DevBuf<float> dp_ik{p_ik.size()};
        DevBuf<__nv_bfloat16> dp_ikc{p_ik.size()};
        dp_ik.upload(p_ik);
        dsa_kv_write(dp_ik.p, dp_ik.p, dp_ik.p, dp_ikc.p, dp_ikc.p, dp_ikc.p, idx_d, idx_d, 0, p_seq, nullptr);
        for (int idx_h : {4, 8}) {
            const float w_scale = 1.0f / std::sqrt(float(idx_h * idx_d));
            const auto p_iq = rng.vec(size_t(p_n) * size_t(idx_h) * idx_d, 0.35f);
            const auto p_iw = rng.vec(size_t(p_n) * size_t(idx_h), 0.6f);
            std::vector<float> p_iq_bf(p_iq.size());
            for (size_t i = 0; i < p_iq.size(); ++i) p_iq_bf[i] = round_bf16(p_iq[i]);
            DevBuf<float> dp_iq{p_iq.size()}, dp_iw{p_iw.size()}, dp_sc{size_t(p_n) * size_t(p_seq)};
            DevBuf<int> dp_tk{size_t(p_n) * p_k};
            dp_iq.upload(p_iq); dp_iw.upload(p_iw);
            CHECK(cudaMemset(dp_sc.p, 0xFF, size_t(p_n) * size_t(p_seq) * sizeof(float)) == cudaSuccess);
            dsa_indexer_topk(dp_iq.p, dp_iw.p, dp_ikc.p, dp_sc.p, dp_tk.p, idx_h, idx_d, p_pos, p_n, p_k, nullptr,
                             nullptr, nullptr, p_seq);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto got_sc = dp_sc.download(size_t(p_n) * size_t(p_seq));
            double max_valid_diff = 0.0;
            for (int t = 0; t < p_n; ++t) {
                const int vlen = p_pos + t + 1;
                const float * got_row = got_sc.data() + size_t(t) * size_t(p_seq);
                for (int j = 0; j < p_seq; ++j) {
                    if (j >= vlen) { CHECK(got_row[j] == kNegInf); continue; }
                    const bool check_key = (j < 192) || (j >= 4 * p_sm * 64 - 128) || ((j & 63) == 0) || ((j & 63) == 63);
                    if (!check_key) { CHECK(std::isfinite(got_row[j])); continue; }
                    const float tot = eval_idx_score(p_iq_bf, p_iw, p_ik_bf, idx_h, t, j, w_scale);
                    update_max_finite(max_valid_diff, double(got_row[j]), double(tot));
                }
            }
            CHECK(max_valid_diff < 1e-5);
        }

        // Tightly-sized ik_cache with padded score stride (pos=56, n=9 -> max_j=64, ik_cache has ONLY 65 rows, stride=128)
        // + negative pos (active_tiles==0 -> pure kNegInf fill) + n=9 with d_pos != nullptr (routes to d_pos-aware SIMT).
        {
            constexpr int t_n = 9, t_pos = 56, t_hist = t_pos + t_n, t_stride = 128, t_h = 4;
            const float w_scale = 1.0f / std::sqrt(float(t_h * idx_d));
            const auto t_ik = rng.vec(size_t(t_hist) * idx_d, 0.35f);
            const auto t_iq = rng.vec(size_t(t_n) * t_h * idx_d, 0.35f);
            const auto t_iw = rng.vec(size_t(t_n) * t_h, 0.6f);
            std::vector<float> t_ik_bf(t_ik.size()), t_iq_bf(t_iq.size());
            for (size_t i = 0; i < t_ik.size(); ++i) t_ik_bf[i] = round_bf16(t_ik[i]);
            for (size_t i = 0; i < t_iq.size(); ++i) t_iq_bf[i] = round_bf16(t_iq[i]);
            DevBuf<float> dt_ik{t_ik.size()}, dt_iq{t_iq.size()}, dt_iw{t_iw.size()}, dt_sc{size_t(t_n) * t_stride};
            DevBuf<__nv_bfloat16> dt_ikc{t_ik.size()};
            DevBuf<int> dt_tk{size_t(t_n)}, dt_dpos{1u};
            dt_ik.upload(t_ik); dt_iq.upload(t_iq); dt_iw.upload(t_iw);
            dsa_kv_write(dt_ik.p, dt_ik.p, dt_ik.p, dt_ikc.p, dt_ikc.p, dt_ikc.p, idx_d, idx_d, 0, t_hist, nullptr);

            // 1) Padded stride with tightly allocated 65-row ik_cache
            CHECK(cudaMemset(dt_sc.p, 0xFF, size_t(t_n) * t_stride * sizeof(float)) == cudaSuccess);
            dsa_indexer_scores_tc128(dt_iq.p, dt_iw.p, dt_ikc.p, dt_sc.p, t_h, t_pos, t_n, t_stride, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto got_pad = dt_sc.download(size_t(t_n) * t_stride);
            double pad_diff = 0.0;
            for (int t = 0; t < t_n; ++t) {
                for (int j = 0; j < t_stride; ++j) {
                    const float a = got_pad[size_t(t * t_stride + j)];
                    if (j > t_pos + t) CHECK(a == kNegInf);
                    else update_max_finite(pad_diff, double(a), double(eval_idx_score(t_iq_bf, t_iw, t_ik_bf, t_h, t, j, w_scale)));
                }
            }
            CHECK(pad_diff < 1e-5);

            // 2) Negative pos (max_j < 0 -> active_tiles == 0, trailing kNegInf loop fills all scores)
            CHECK(cudaMemset(dt_sc.p, 0xFF, size_t(t_n) * t_stride * sizeof(float)) == cudaSuccess);
            dsa_indexer_scores_tc128(dt_iq.p, dt_iw.p, dt_ikc.p, dt_sc.p, t_h, -20, t_n, t_stride, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            for (float v : dt_sc.download(size_t(t_n) * t_stride)) CHECK(v == kNegInf);

            // 3) n=9 with d_pos=56 (host pos=0) must use d_pos-aware SIMT path so keys 1..56 are scored, not masked
            dt_dpos.upload(std::vector<int>{t_pos});
            CHECK(cudaMemset(dt_sc.p, 0xFF, size_t(t_n) * t_stride * sizeof(float)) == cudaSuccess);
            dsa_indexer_topk(dt_iq.p, dt_iw.p, dt_ikc.p, dt_sc.p, dt_tk.p, t_h, idx_d, 0, t_n, 1, nullptr,
                             nullptr, dt_dpos.p, t_stride);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto got_dp = dt_sc.download(size_t(t_n) * t_stride);
            CHECK(std::isfinite(got_dp[56]) && got_dp[56] > kNegInf && got_dp[57] == kNegInf);
        }

        // No-op on n<=0/seq_len<=0 and refusals on misaligned iq/ik_cache or invalid idx_n_head.
        dsa_indexer_scores_tc128(nullptr, nullptr, nullptr, nullptr, 4, 0, 0, 64, nullptr);
        dsa_indexer_scores_tc128(nullptr, nullptr, nullptr, nullptr, 4, 0, 16, 0, nullptr);
        for (int bad = 0; bad < 3; ++bad) {
            bool refused = false;
            try {
                if (bad == 0) dsa_indexer_scores_tc128(dp_ik.p + 1, dp_ik.p, dp_ikc.p, dp_ik.p, 4, 0, 16, 64, nullptr);
                else if (bad == 1) dsa_indexer_scores_tc128(dp_ik.p, dp_ik.p, dp_ikc.p + 1, dp_ik.p, 4, 0, 16, 64, nullptr);
                else dsa_indexer_scores_tc128(dp_ik.p, dp_ik.p, dp_ikc.p, dp_ik.p, 6, 0, 16, 64, nullptr);
            } catch (const std::invalid_argument &) {
                refused = true;
            }
            CHECK(refused);
        }
    }

    // 3c. Native wave32 BF16 WMMA DSA MQA prefill (n=11 > 8, n_head in {16,32,48} multi-CTA, crossing top_k,
    //     masked -1 + OOB positive topk_id, all-masked -1, positive & negative d_pos, top_k==0 with nullptr topk_ids,
    //     multi-tile NaN head isolation, bit-exact determinism, 0xFF NaN poisoning, and argument/alignment refusals)
    {
        constexpr int hd = 256, n_tok = 11, top_k = 73, seq = 97, pos_cross = 68;
        const float scale = 1.0f / std::sqrt(float(hd));
        for (int n_head : {16, 32, 48}) {
            for (int pos : {pos_cross, seq - n_tok}) {
                const int cur_seq = pos + n_tok;
                const auto k_all = rng.vec(size_t(cur_seq * hd), 0.35f);
                const auto v_all = rng.vec(size_t(cur_seq * hd), 0.35f);
                const auto q = rng.vec(size_t(n_tok * n_head * hd), 0.35f);
                std::vector<float> k_bf(k_all.size()), v_bf(v_all.size()), q_bf(q.size());
                for (size_t i = 0; i < k_all.size(); ++i) { k_bf[i] = round_bf16(k_all[i]); v_bf[i] = round_bf16(v_all[i]); }
                for (size_t i = 0; i < q.size(); ++i) q_bf[i] = round_bf16(q[i] * scale);

                std::vector<int> topk_ids(size_t(n_tok * top_k), -1);
                for (int t = 0; t < n_tok; ++t) {
                    const int vlen = pos + t + 1;
                    if (vlen > top_k) {
                        for (int i = 0; i < top_k; ++i) {
                            const bool mask_out = (t == n_tok - 1) || ((t & 1) && (i == 5 || i == top_k - 1));
                            // Also place an out-of-range positive index (>= vlen) at t==2, i==3 to verify fail-closed masking.
                            topk_ids[size_t(t * top_k + i)] = (t == 2 && i == 3) ? (vlen + 7)
                                                            : (mask_out ? -1 : ((i * 3 + t) % vlen));
                        }
                    }
                }

                std::vector<float> ref_s(size_t(n_tok * n_head * hd), 0.0f), ref_d(size_t(n_tok * n_head * hd), 0.0f);
                for (int t = 0; t < n_tok; ++t) {
                    const int vlen = pos + t + 1;
                    const bool use_sp = (vlen > top_k);
                    const int n_sel = use_sp ? top_k : vlen;
                    for (int h = 0; h < n_head; ++h) {
                        const float * qh = q_bf.data() + size_t((t * n_head + h) * hd);
                        auto eval_ref = [&](bool sp_mode, float * dst) {
                            const int cnt = sp_mode ? n_sel : vlen;
                            std::vector<float> sc(static_cast<size_t>(cnt), -INFINITY);
                            float mx = -INFINITY;
                            for (int i = 0; i < cnt; ++i) {
                                const int raw_j = (sp_mode && use_sp) ? topk_ids[size_t(t * top_k + i)] : i;
                                const int j = (raw_j >= 0 && raw_j < vlen) ? raw_j : -1;
                                if (j < 0) continue;
                                float dot = 0.0f;
                                for (int d = 0; d < hd; ++d) dot += qh[d] * k_bf[size_t(j * hd + d)];
                                sc[size_t(i)] = dot;
                                mx = std::max(mx, dot);
                            }
                            float sum = 0.0f;
                            std::vector<float> pw(static_cast<size_t>(cnt), 0.0f);
                            for (int i = 0; i < cnt; ++i) {
                                if (sc[size_t(i)] > -INFINITY) { pw[size_t(i)] = std::exp(sc[size_t(i)] - mx); sum += pw[size_t(i)]; }
                            }
                            for (int i = 0; i < cnt; ++i) {
                                const int raw_j = (sp_mode && use_sp) ? topk_ids[size_t(t * top_k + i)] : i;
                                const int j = (raw_j >= 0 && raw_j < vlen) ? raw_j : -1;
                                if (j < 0 || pw[size_t(i)] == 0.0f) continue;
                                const float p_bf = round_bf16(pw[size_t(i)]);
                                for (int d = 0; d < hd; ++d) dst[d] += p_bf * v_bf[size_t(j * hd + d)];
                            }
                            const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                            for (int d = 0; d < hd; ++d) dst[d] *= inv;
                        };
                        eval_ref(true, ref_s.data() + size_t((t * n_head + h) * hd));
                        eval_ref(false, ref_d.data() + size_t((t * n_head + h) * hd));
                    }
                }

                DevBuf<float> d_k{k_all.size()}, d_v{v_all.size()}, d_q{q.size()}, d_os{ref_s.size()}, d_od{ref_d.size()}, d_od2{ref_d.size()};
                DevBuf<__nv_bfloat16> d_kc{k_all.size()}, d_vc{v_all.size()}, d_ikc{size_t(cur_seq * 128)};
                DevBuf<int> d_topk{topk_ids.size()}, d_pos_dev{1u};
                d_k.upload(k_all); d_v.upload(v_all); d_q.upload(q); d_topk.upload(topk_ids);
                d_pos_dev.upload(std::vector<int>{pos});
                CHECK(cudaMemset(d_os.p, 0xFF, ref_s.size() * sizeof(float)) == cudaSuccess);
                CHECK(cudaMemset(d_od.p, 0xFF, ref_d.size() * sizeof(float)) == cudaSuccess);
                CHECK(cudaMemset(d_od2.p, 0xFF, ref_d.size() * sizeof(float)) == cudaSuccess);
                dsa_kv_write(d_k.p, d_v.p, d_k.p, d_kc.p, d_vc.p, d_ikc.p, hd, 128, 0, cur_seq, nullptr);
                dsa_sparse_mqa(d_q.p, d_kc.p, d_vc.p, d_topk.p, d_os.p, n_head, hd, pos, n_tok, top_k, scale, nullptr);
                dsa_dense_mqa(d_q.p, d_kc.p, d_vc.p, d_od.p, n_head, hd, pos, n_tok, scale, nullptr);
                // Positive d_pos direct call must be bit-identical to host pos call.
                dsa_mqa_16x256_tc(false, d_q.p, d_kc.p, d_vc.p, nullptr, d_od2.p, n_head, 0, n_tok, 0, scale, nullptr, d_pos_dev.p);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                const auto got_os = d_os.download(ref_s.size());
                const auto got_od = d_od.download(ref_d.size());
                const auto got_od2 = d_od2.download(ref_d.size());
                CHECK(max_diff(ref_s, got_os) < 1e-3);
                CHECK(max_diff(ref_d, got_od) < 1e-3);
                CHECK(std::memcmp(got_od.data(), got_od2.data(), ref_d.size() * sizeof(float)) == 0);
            }

            // Multi-tile NaN isolation (seq=64 -> >1 tile per token, head 3 NaN vs intra-warp head 2 & head 4/19) +
            // n_sel<=0 zeroing via d_pos=-1 + sparse top_k==0 with nullptr topk_ids + argument/alignment refusals.
            if (n_head <= 32) {
                constexpr int mseq = 64;
                auto q_nan = rng.vec(size_t(n_tok * n_head * hd), 0.25f);
                q_nan[size_t(3 * hd + 7)] = std::numeric_limits<float>::quiet_NaN();
                const auto k_s = rng.vec(size_t(mseq * hd), 0.25f), v_s = rng.vec(size_t(mseq * hd), 0.25f);
                DevBuf<float> d_k{k_s.size()}, d_v{v_s.size()}, d_q{q_nan.size()}, d_out{q_nan.size()};
                DevBuf<__nv_bfloat16> d_kc{k_s.size()}, d_vc{v_s.size()}, d_ikc{size_t(mseq * 128)};
                DevBuf<int> d_neg_pos{1u};
                d_k.upload(k_s); d_v.upload(v_s); d_q.upload(q_nan); d_neg_pos.upload(std::vector<int>{-1});
                dsa_kv_write(d_k.p, d_v.p, d_k.p, d_kc.p, d_vc.p, d_ikc.p, hd, 128, 0, mseq, nullptr);
                CHECK(cudaMemset(d_out.p, 0xFF, q_nan.size() * sizeof(float)) == cudaSuccess);
                dsa_dense_mqa(d_q.p, d_kc.p, d_vc.p, d_out.p, n_head, hd, mseq - n_tok, n_tok, scale, nullptr);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                const auto got_nan = d_out.download(q_nan.size());
                for (int d = 0; d < hd; ++d) {
                    CHECK(std::isnan(got_nan[size_t(3 * hd + d)]));
                    CHECK(std::isfinite(got_nan[size_t(2 * hd + d)]));
                    CHECK(std::isfinite(got_nan[size_t(4 * hd + d)]));
                    if (n_head == 32) CHECK(std::isfinite(got_nan[size_t(19 * hd + d)]));
                }
                for (int zmode = 0; zmode < 2; ++zmode) {
                    CHECK(cudaMemset(d_out.p, 0xFF, size_t(n_head * hd) * sizeof(float)) == cudaSuccess);
                    if (zmode == 0) {
                        dsa_mqa_16x256_tc(false, d_q.p, d_kc.p, d_vc.p, nullptr, d_out.p, n_head, 0, 1, 0, scale, nullptr, d_neg_pos.p);
                    } else {
                        dsa_mqa_16x256_tc(true, d_q.p, d_kc.p, d_vc.p, nullptr, d_out.p, n_head, 10, 1, 0, scale, nullptr, nullptr);
                    }
                    CHECK(cudaDeviceSynchronize() == cudaSuccess);
                    for (float v : d_out.download(size_t(n_head * hd))) CHECK(v == 0.0f);
                }
                for (int bad = 0; bad < 6; ++bad) {
                    bool refused = false;
                    try {
                        if (bad == 0) dsa_mqa_16x256_tc(false, d_q.p + 1, d_kc.p, d_vc.p, nullptr, d_out.p, n_head, 0, n_tok, top_k, scale, nullptr, nullptr);
                        else if (bad == 1) dsa_mqa_16x256_tc(false, d_q.p, d_kc.p + 1, d_vc.p, nullptr, d_out.p, n_head, 0, n_tok, top_k, scale, nullptr, nullptr);
                        else if (bad == 2) dsa_mqa_16x256_tc(false, d_q.p, d_kc.p, d_vc.p + 1, nullptr, d_out.p, n_head, 0, n_tok, top_k, scale, nullptr, nullptr);
                        else if (bad == 3) dsa_mqa_16x256_tc(true, d_q.p, d_kc.p, d_vc.p, nullptr, d_out.p, n_head, 10, n_tok, 4, scale, nullptr, nullptr);
                        else if (bad == 4) dsa_mqa_16x256_tc(true, d_q.p, d_kc.p, d_vc.p, nullptr, d_out.p, n_head, 10, n_tok, -1, scale, nullptr, nullptr);
                        else dsa_mqa_16x256_tc(false, d_q.p, d_kc.p, d_vc.p, nullptr, d_out.p, n_head + 8, 0, n_tok, top_k, scale, nullptr, nullptr);
                    } catch (const std::invalid_argument &) {
                        refused = true;
                    }
                    CHECK(refused);
                }
            }
        }
    }

    // 4. GumbelGpuSampler parity vs host gumbel.hpp
    {
        const int V = 1024;
        const auto logits = rng.vec(V, 2.0f);
        DevBuf<float> d_lg{size_t(V)};
        DevBuf<int> d_out{1u};
        d_lg.upload(logits);
        GumbelGpuSampler sampler;
        SamplingParams sp{};
        sp.temperature = 0.8f;
        sp.top_p = 1.0f;
        sp.top_k = 0;
        sp.seed = 0x5555ull;
        const uint32_t pos = 7;
        const uint64_t key = gumbel_key(sp.seed, pos);
        double best = -std::numeric_limits<double>::infinity();
        int ref_id = 0;
        for (int i = 0; i < V; ++i) {
            const double u = (double(gumbel_bits(key, uint32_t(i))) + 0.5) * double(kGumbelUnit);
            const double g = -std::log(-std::log(u));
            const double s = double(logits[size_t(i)]) + double(sp.temperature) * g;
            if (s > best) { best = s; ref_id = i; }
        }
        std::vector<uint32_t> recent;
        sampler.sample_rows(d_lg.p, V, 1, sp, &pos, recent, nullptr, d_out.p, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(d_out.download(1)[0] == ref_id);
    }
    std::fprintf(stderr, "nemochonk-hip: moe_hip + dsa (128x4/8, 20K, 16/32x256 Split-K + BF16 WMMA prefill) + gumbel OK\n");
}

void test_end_to_end_engine_parity() {
    using namespace nemochonk_test;
    const auto dir = std::filesystem::temp_directory_path() /
                     ("tqllm_test_nemochonk_hip_" + std::to_string(tqllm::os::process_id()));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    constexpr int latent = 64, ff_exp = 128, ctx = 64;
    GgufWriter gw = mini_nemochonk(latent, ff_exp, ctx, [](GgufWriter & g, nemochonk_test::Rng & rng, const std::string & pl) {
        add_mxfp4_experts(g, rng, pl, latent, ff_exp);
    });
    const auto gguf_path = dir / "mini_mxfp4.gguf";
    gw.write(gguf_path.string());

    const GgufFile g = gguf_open(gguf_path.string());
    const NemoChonkConfig cfg = nemochonk_parse_config(g);
    nemochonk_validate_schema(g, cfg);

    // T = 20 > kNemoChonkCpuSmallMax (16) exercises dense+sparse DSA, GDP prefill (n >= 16), AND grouped mxfp4_expert_gemm!
    const std::vector<int32_t> ids = {3, 17, 5, 42, 9, 31, 12, 4, 22, 8, 19, 11, 7, 25, 51, 39, 14, 28, 6, 33};
    const std::vector<uint32_t> u_ids(ids.begin(), ids.end());
    NemoChonkCpuRef cpu_ref(g, cfg);
    const auto ref_logits = cpu_ref.forward_sequence(ids);
    const int V = cfg.vocab;

    EngineOptions opts;
    opts.fit = false;
    opts.fit_target_mb = 64;
    opts.dense_quant = "off";  // exact BF16 parity; Q8_0 / FP8 / NVFP4 dense-quant parity is covered in tests/{q8,mxfp8,nvfp4}_hip.cpp
    Model model(gguf_path.string(), "", uint32_t(ctx), 1, opts);

    // 1. Cold batched prompt prefill across n = 1, 7, 12, 17, 20 via spec_begin vs CPU reference
    double d_cap = 0.0;
    for (int len : {1, 7, 12, 17, 20}) {
        (void) model.forward(u_ids[0], 0u, false);  // clears prompt cache so every prefill runs cold
        std::vector<uint32_t> sub(u_ids.begin(), u_ids.begin() + len);
        std::vector<float> lg;
        model.spec_begin(sub, 1u, 0);
        CHECK(model.first_logits(lg));
        const auto spec_out = model.spec_finish();
        std::vector<float> ref_l(ref_logits.begin() + ptrdiff_t((len - 1) * size_t(V)),
                                 ref_logits.begin() + ptrdiff_t(len * size_t(V)));
        const double dl = max_diff(ref_l, lg);
        const uint32_t ref_tok = uint32_t(std::max_element(ref_l.begin(), ref_l.end()) - ref_l.begin());
        const uint32_t got_tok = uint32_t(std::max_element(lg.begin(), lg.end()) - lg.begin());
        CHECK(ref_tok == got_tok && spec_out.size() == 1 && spec_out[0] == ref_tok);
        d_cap = std::max(d_cap, dl);
    }

    // 2. Incremental single-token decode across 20 tokens via both Model and direct Engine (asserting HIP graph capture + replay!)
    std::vector<uint32_t> ref_greedy(ids.size());
    for (size_t t = 0; t < ids.size(); ++t) {
        const auto r0 = ref_logits.begin() + ptrdiff_t(t * size_t(V));
        ref_greedy[t] = uint32_t(std::max_element(r0, r0 + V) - r0);
    }
    for (size_t t = 0; t < ids.size(); ++t) {
        CHECK(model.forward(u_ids[t], uint32_t(t), true) == ref_greedy[t]);
    }
    auto eng = make_nemochonk_engine(g, cfg, uint32_t(ctx), {0, uint32_t(cfg.n_layer)}, {},
                                     size_t(8) << 20, size_t(64) << 20);
    for (size_t t = 0; t < ids.size(); ++t) {
        CHECK(eng->step(u_ids[t], uint32_t(t), true, nullptr) == ref_greedy[t]);
    }
    const auto gs = nemochonk_decode_graph_stats(*eng);
    CHECK(gs.captures >= 1u && gs.replays > 0u);

    // 3. Multi-token verify (4 tokens) at pos=6 with rollback + commit
    std::vector<uint32_t> v_in(u_ids.begin() + 6, u_ids.begin() + 10);
    std::vector<uint32_t> v_next;
    for (size_t t = 0; t < 6; ++t) (void) model.forward(u_ids[t], uint32_t(t), false);
    model.set_full_logits(true);
    model.verify(v_in, 6u, v_next);
    CHECK(v_next.size() == v_in.size());
    const float * v_lg_dev = model.verify_logits();
    CHECK(v_lg_dev != nullptr);
    std::vector<float> v_lg(size_t(v_in.size()) * size_t(V));
    CHECK(cudaMemcpy(v_lg.data(), v_lg_dev, v_lg.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    std::vector<float> ref_tail(ref_logits.begin() + ptrdiff_t(6 * size_t(V)),
                                ref_logits.begin() + ptrdiff_t(10 * size_t(V)));
    const double d_ver = max_diff(ref_tail, v_lg);
    for (size_t i = 0; i < v_in.size(); ++i) CHECK(v_next[i] == ref_greedy[6 + i]);
    model.commit(2);
    CHECK(model.forward(u_ids[8], 8u, true) == ref_greedy[8]);
    CHECK(model.forward(u_ids[9], 9u, true) == ref_greedy[9]);

    std::fprintf(stderr, "nemochonk-hip: end-to-end BF16+MXFP4 engine parity OK (prefill max_diff=%.5f, verify max_diff=%.5f, graph captures=%llu replays=%llu)\n",
                 d_cap, d_ver, static_cast<unsigned long long>(gs.captures), static_cast<unsigned long long>(gs.replays));
    CHECK(d_cap < 0.05 && d_ver < 0.05);
    std::filesystem::remove_all(dir);
}

void test_lazy_vmm_kv() {
    auto mem = make_kv_memory(nullptr);
    CHECK(mem != nullptr);
    const size_t gran = mem->granule();
    if (gran == 0) {
        std::fprintf(stderr, "nemochonk-hip: lazy VMM KV skipped (device lacks VMM)\n");
        return;
    }

    const size_t before = tqllm_cuda::dev_bytes();
    constexpr int kLayers = 2;
    constexpr size_t kKeyRow = 512u;
    constexpr size_t kValRow = 512u;
    constexpr size_t kIkRow = 256u;
    // Choose init_rows = exactly 1 granule of K (4096 rows at 2 MiB) and max_rows = 3 granules (12288 rows).
    const int init_rows = int(gran / kKeyRow);
    const int max_rows = init_rows * 3;
    CHECK(init_rows > 0 && max_rows > init_rows);

    {
        NemoChonkKv dsa_kv;
        NemoChonkKv ik_kv;
        dsa_kv.init(*mem, kLayers, max_rows, kKeyRow, kValRow, init_rows);
        ik_kv.init(*mem, kLayers, max_rows, kIkRow, 0u, init_rows);

        CHECK(dsa_kv.lazy() && ik_kv.lazy());
        CHECK(dsa_kv.mapped_bytes() < dsa_kv.full_bytes());
        CHECK(ik_kv.mapped_bytes() < ik_kv.full_bytes());
        CHECK(tqllm_cuda::dev_bytes() == before + dsa_kv.mapped_bytes() + ik_kv.mapped_bytes());
        CHECK(ik_kv.base(0, false) == nullptr);

        void * const k0 = dsa_kv.base(0, true);
        void * const v1 = dsa_kv.base(1, false);
        void * const ik0 = ik_kv.base(0, true);
        CHECK(k0 != nullptr && v1 != nullptr && ik0 != nullptr);

        auto write_row = [](void * base, size_t row, size_t row_b, uint8_t pat) {
            std::vector<uint8_t> buf(row_b, pat);
            CHECK(cudaMemcpy(static_cast<char *>(base) + row * row_b, buf.data(), row_b,
                             cudaMemcpyHostToDevice) == cudaSuccess);
        };
        auto check_row = [](const void * base, size_t row, size_t row_b, uint8_t pat) {
            std::vector<uint8_t> exp(row_b, pat), got(row_b, 0u);
            CHECK(cudaMemcpy(got.data(), static_cast<const char *>(base) + row * row_b, row_b,
                             cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(got == exp);
        };

        // Seed granule-0 prefix sentinel before growing so survival across grow -> shrink -> regrow is proven.
        const size_t prefix_row = size_t(init_rows - 1);
        write_row(k0, prefix_row, kKeyRow, 0x3Cu);

        // Grow to 2x init_rows: base pointers stay identical and new upper DSA granule is read/writable.
        const size_t need_2x = dsa_kv.bytes_needed_for(init_rows * 2) + ik_kv.bytes_needed_for(init_rows * 2);
        CHECK(need_2x > 0);
        dsa_kv.ensure_mapped(init_rows * 2);
        ik_kv.ensure_mapped(init_rows * 2);
        CHECK(dsa_kv.base(0, true) == k0 && dsa_kv.base(1, false) == v1 && ik_kv.base(0, true) == ik0);
        CHECK(tqllm_cuda::dev_bytes() == before + dsa_kv.mapped_bytes() + ik_kv.mapped_bytes());

        const size_t mid_row = size_t(init_rows) + 37u;
        write_row(k0, mid_row, kKeyRow, 0x5Au);
        write_row(ik0, mid_row, kIkRow, 0xA5u);
        check_row(k0, mid_row, kKeyRow, 0x5Au);
        check_row(ik0, mid_row, kIkRow, 0xA5u);

        // Shrink back to init_rows: frees upper granules, lowers dev_bytes(), and preserves granule-0 prefix.
        CHECK(dsa_kv.can_shrink_to(init_rows));
        CHECK(dsa_kv.shrink_to_rows(init_rows) + ik_kv.shrink_to_rows(init_rows) == need_2x);
        CHECK(tqllm_cuda::dev_bytes() == before + dsa_kv.mapped_bytes() + ik_kv.mapped_bytes());
        check_row(k0, prefix_row, kKeyRow, 0x3Cu);

        // Re-grow to max_rows: probe top-most rows in BOTH dsa_kv (granule 2) and ik_kv (granule 1), then shrink ik_kv.
        dsa_kv.ensure_mapped(max_rows);
        ik_kv.ensure_mapped(max_rows);
        CHECK(dsa_kv.mapped_bytes() == dsa_kv.full_bytes() && ik_kv.mapped_bytes() == ik_kv.full_bytes());
        const size_t last_row = size_t(max_rows - 1);
        write_row(v1, last_row, kValRow, 0xC3u);
        write_row(ik0, last_row, kIkRow, 0x69u);
        check_row(v1, last_row, kValRow, 0xC3u);
        check_row(ik0, last_row, kIkRow, 0x69u);
        check_row(k0, prefix_row, kKeyRow, 0x3Cu);
        CHECK(ik_kv.can_shrink_to(init_rows) && ik_kv.shrink_to_rows(init_rows) > 0);
    }
    CHECK(tqllm_cuda::dev_bytes() == before);
    std::fprintf(stderr, "nemochonk-hip: lazy VMM KV grow/shrink/reset OK (granule=%zu MiB)\n", gran >> 20);
}

}  // namespace

int main() {
    if (tqllm::hip_select_wave32_device() < 0) {
        std::puts("SKIP: no wave32 RDNA3/RDNA4 HIP device available");
        return 77;
    }

    test_bf16_shim_and_stubs();
    test_cublas_gemm_shim();
    test_fp_kernels();
    test_mxfp4_kernels();
    test_gdp_production_shape();
    test_moe_and_gumbel_and_dsa();
    test_lazy_vmm_kv();
    test_end_to_end_engine_parity();
    std::puts("PASS: nemochonk-hip");
    return 0;
}
