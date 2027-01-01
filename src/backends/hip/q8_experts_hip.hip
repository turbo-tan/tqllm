// Native AMD ROCm/HIP wave32 routed-expert Q8E (engine id 1020) / GGML_Q8_0 (type 8) matvec, dedup,
// fused SwiGLU gate+up, and LDS-tiled FP16 WMMA grouped GEMM kernels (RDNA3 / RDNA4: gfx11xx / gfx12xx).
// Layout matches CUDA i8h.cpp (Q8E) and CPU cpu_kquant::kQ8e:
//   - w:   [experts * rows, cols] signed int8_t weights.
//   - aux: [experts * rows, cols / 32] __half block scales (1 FP16 scale per 32 weights).
// Note: routed kernels scale per 32-weight block (`fmaf(d0 + d1, s, acc)` matching WMMA), which can differ
// by FP32 rounding from dense Q8E matvec's half-block scaling on extreme cancellation cases.
#include "q8_hip.cuh"
#include "device_caps.hpp"
#include "hip_wmma.cuh"
#include "quant_kernels.cuh"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

using tqllm_hip::f16x2;
using tqllm_hip::pad_grid_x;
using tqllm_hip::q8::unpack_i8_16_to_f16x2;

// Unpack 16 signed int8 weights from a 16-byte load into two 16-byte (8 x FP16) vectors for LDS WMMA staging.
__device__ __forceinline__ void unpack_i8_16_to_u4x2(uint4 raw, uint4 & out0, uint4 & out1) {
    f16x2 wh[8];
    unpack_i8_16_to_f16x2(raw, wh);
    std::memcpy(&out0, wh, sizeof(out0));
    std::memcpy(&out1, wh + 4, sizeof(out1));
}

// Decode 32 signed int8 weights (two 16-byte loads) into 16 FP16 pairs.
__device__ __forceinline__ void decode_q8_32(uint4 w0, uint4 w1, f16x2 (&wh0)[8], f16x2 (&wh1)[8]) {
    unpack_i8_16_to_f16x2(w0, wh0);
    unpack_i8_16_to_f16x2(w1, wh1);
}

// Dot 16 packed signed int8 weights against 8 already-loaded FP16 activation pairs (v_dot2_f32_f16).
__device__ __forceinline__ float dot16_q8_preloaded(uint4 raw, const f16x2 (&xh)[8]) {
    f16x2 wh[8];
    unpack_i8_16_to_f16x2(raw, wh);
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) dot = tqllm_hip::fdot2_h2(wh[j], xh[j], dot);
    return dot;
}

// Load 16 FP16 elements from a 16-byte-aligned address into 8 f16x2 pairs.
__device__ __forceinline__ void load16_h2_vec(const __half * xp, f16x2 (&xh)[8]) {
    const uint4 xv0 = reinterpret_cast<const uint4 *>(xp)[0];
    const uint4 xv1 = reinterpret_cast<const uint4 *>(xp)[1];
    std::memcpy(xh, &xv0, sizeof(xv0));
    std::memcpy(xh + 4, &xv1, sizeof(xv1));
}

// Accumulate one 32-weight Q8 block into `acc` using unpacked FP16 weight pairs and 16-byte-aligned FP16 activations.
__device__ __forceinline__ float dot32_unpacked_acc(const f16x2 (&wh0)[8], const f16x2 (&wh1)[8],
                                                    float s, const __half * x32, float acc) {
    const float d0 = tqllm_hip::dot16_h2_vec(wh0, x32);
    const float d1 = tqllm_hip::dot16_h2_vec(wh1, x32 + 16);
    return fmaf(d0 + d1, s, acc);
}

// Accumulate one 32-weight Q8 block for paired gate & up weights sharing a single activation load.
// Bit-identical to calling dot32_unpacked_acc separately for gate and up.
__device__ __forceinline__ void dot32_pair_acc(const uint4 * wg4, float sg, const uint4 * wu4, float su,
                                               const __half * x32, float & acc_g, float & acc_u) {
    float dg[2], du[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        f16x2 xh[8];
        load16_h2_vec(x32 + (h << 4), xh);
        dg[h] = dot16_q8_preloaded(wg4[h], xh);
        du[h] = dot16_q8_preloaded(wu4[h], xh);
    }
    acc_g = fmaf(dg[0] + dg[1], sg, acc_g);
    acc_u = fmaf(du[0] + du[1], su, acc_u);
}

// BF16-rounded SwiGLU epilogue matching fn_swiglu_bf16_h_k (qwen4exp.cu) and CUDA fused gate/up kernels.
__device__ __forceinline__ __half swiglu_bf16_to_h(float g_acc, float u_acc) {
    const float g = __bfloat162float(__float2bfloat16_rn(g_acc));
    const float u = __bfloat162float(__float2bfloat16_rn(u_acc));
    return __float2half_rn((g / (1.0f + expf(-g))) * u);
}

template <int kW>
__device__ __forceinline__ float subwave_sum(float v) {
    uint32_t smask = tqllm_hip::kWave32Mask;
    if constexpr (kW < 32) {
        smask = ((1u << kW) - 1u) << ((int(threadIdx.x) & 31) & ~(kW - 1));
    }
#pragma unroll
    for (int o = kW >> 1; o; o >>= 1) v += tqllm_hip::shfl_xor(smask, v, o, kW);
    return v;
}

template <int kW>
__device__ __forceinline__ float dot_row_subwave(const uint4 * wr4, const __half * sr, const __half * xr,
                                                 int nb, int lane) {
    float acc = 0.0f;
    for (int b = lane; b < nb; b += kW) {
        f16x2 wh0[8], wh1[8];
        decode_q8_32(wr4[b * 2], wr4[b * 2 + 1], wh0, wh1);
        acc = dot32_unpacked_acc(wh0, wh1, __half2float(sr[b]), xr + (size_t(b) << 5), acc);
    }
    return subwave_sum<kW>(acc);
}

template <int kW>
__device__ __forceinline__ void dot_row_pair_subwave(const uint4 * wrg4, const __half * srg,
                                                     const uint4 * wru4, const __half * sru,
                                                     const __half * xr, int nb, int lane,
                                                     float & acc_g, float & acc_u) {
    acc_g = 0.0f;
    acc_u = 0.0f;
    for (int b = lane; b < nb; b += kW) {
        dot32_pair_acc(wrg4 + b * 2, __half2float(srg[b]), wru4 + b * 2, __half2float(sru[b]),
                       xr + (size_t(b) << 5), acc_g, acc_u);
    }
    acc_g = subwave_sum<kW>(acc_g);
    acc_u = subwave_sum<kW>(acc_u);
}

template <int kW>
__global__ void __launch_bounds__(128) q8_expert_matvec_k(
    const int8_t * __restrict__ wa, const __half * __restrict__ auxa,
    const int8_t * __restrict__ wb, const __half * __restrict__ auxb,
    const __half * __restrict__ x,
    __nv_bfloat16 * __restrict__ ya, __nv_bfloat16 * __restrict__ yb,
    int rows, int k, int max_experts, const int * __restrict__ ids, int topk, bool per_expert
) {
    // CTA-uniform early exits for RDNA4 cliff padding (avoids reading ids[a]) and invalid/skipped slots.
    if (int64_t(blockIdx.x) * (128 / kW) >= int64_t(rows)) return;
    const int a = int(blockIdx.y);
    const int e = ids[a];
    if (e < 0 || e >= max_experts) return;
    const int row = int(blockIdx.x) * (128 / kW) + (int(threadIdx.x) / kW);
    const int lane = int(threadIdx.x) & (kW - 1);
    if (row >= rows) return;
    const bool second = blockIdx.z != 0;
    const int8_t * w = second ? wb : wa;
    const __half * aux = second ? auxb : auxa;
    __nv_bfloat16 * y = second ? yb : ya;
    const int nb = k >> 5;
    const size_t row_idx = size_t(e) * size_t(rows) + size_t(row);
    const uint4 * wr4 = reinterpret_cast<const uint4 *>(w + row_idx * size_t(k));
    const __half * sr = aux + row_idx * size_t(nb);
    const __half * xr = x + size_t(per_expert ? a : a / topk) * size_t(k);
    const float acc = dot_row_subwave<kW>(wr4, sr, xr, nb, lane);
    if (lane == 0) y[size_t(a) * size_t(rows) + size_t(row)] = __float2bfloat16_rn(acc);
}

// Fused gate + up + BF16-rounded SwiGLU -> FP16 decode expert matvec (shares activation loads between gate & up).
// Bit-identical to calling q8_expert_matvec_k twice followed by fn_swiglu_bf16_h.
template <int kW>
__global__ void __launch_bounds__(128) q8_expert_matvec2_swiglu_k(
    const int8_t * __restrict__ wg, const __half * __restrict__ auxg,
    const int8_t * __restrict__ wu, const __half * __restrict__ auxu,
    const __half * __restrict__ x, __half * __restrict__ ax,
    int rows, int k, int max_experts, const int * __restrict__ ids, int topk
) {
    if (int64_t(blockIdx.x) * (128 / kW) >= int64_t(rows)) return;
    const int a = int(blockIdx.y);
    const int e = ids[a];
    if (e < 0 || e >= max_experts) return;
    const int row = int(blockIdx.x) * (128 / kW) + (int(threadIdx.x) / kW);
    const int lane = int(threadIdx.x) & (kW - 1);
    if (row >= rows) return;
    const int nb = k >> 5;
    const size_t row_idx = size_t(e) * size_t(rows) + size_t(row);
    const uint4 * wrg4 = reinterpret_cast<const uint4 *>(wg + row_idx * size_t(k));
    const __half * srg = auxg + row_idx * size_t(nb);
    const uint4 * wru4 = reinterpret_cast<const uint4 *>(wu + row_idx * size_t(k));
    const __half * sru = auxu + row_idx * size_t(nb);
    const __half * xr = x + size_t(a / topk) * size_t(k);
    float acc_g = 0.0f, acc_u = 0.0f;
    dot_row_pair_subwave<kW>(wrg4, srg, wru4, sru, xr, nb, lane, acc_g, acc_u);
    if (lane == 0) ax[size_t(a) * size_t(rows) + size_t(row)] = swiglu_bf16_to_h(acc_g, acc_u);
}

// Accumulate one 32-weight Q8 block into per-thread LDS accumulators for nc >= 3 dedup columns
// (keeps #pragma unroll 1 so dynamic `c` indexing stays in LDS with zero scratch spills).
__device__ __forceinline__ void accum_dedup_lds_block(const uint4 * wr4, const __half * sr, int b,
                                                      const __half * x, int k, const int * in_rows, int nc,
                                                      float (&s_acc)[tqllm_cuda::kDedupCols][128]) {
    f16x2 wh0[8], wh1[8];
    decode_q8_32(wr4[b * 2], wr4[b * 2 + 1], wh0, wh1);
    const float s = __half2float(sr[b]);
    const size_t col = size_t(b) << 5;
#pragma unroll 1
    for (int c = 0; c < nc; ++c) {
        s_acc[c][threadIdx.x] = dot32_unpacked_acc(
            wh0, wh1, s, x + size_t(in_rows[c]) * size_t(k) + col, s_acc[c][threadIdx.x]);
    }
}

template <int kW, int kNC>
__device__ __forceinline__ void dedup_run_reg(const uint4 * wr4, const __half * sr, const __half * x,
                                              __nv_bfloat16 * y, int rows, int k, int nb, int row, int lane,
                                              const int * in_rows, const int * out_rows) {
    const __half * xp[kNC];
    float acc[kNC];
#pragma unroll
    for (int c = 0; c < kNC; ++c) {
        xp[c] = x + size_t(in_rows[c]) * size_t(k);
        acc[c] = 0.0f;
    }
    for (int b = lane; b < nb; b += kW) {
        f16x2 wh0[8], wh1[8];
        decode_q8_32(wr4[b * 2], wr4[b * 2 + 1], wh0, wh1);
        const float s = __half2float(sr[b]);
        const size_t col = size_t(b) << 5;
#pragma unroll
        for (int c = 0; c < kNC; ++c) acc[c] = dot32_unpacked_acc(wh0, wh1, s, xp[c] + col, acc[c]);
    }
#pragma unroll
    for (int c = 0; c < kNC; ++c) {
        const float v = subwave_sum<kW>(acc[c]);
        if (lane == 0) y[size_t(out_rows[c]) * size_t(rows) + size_t(row)] = __float2bfloat16_rn(v);
    }
}

// Deduplicated expert matvec across up to kDedupCols (8) tokens sharing the same expert.
// Bit-identical to q8_expert_matvec_k<kW>: same per-lane block walk, FMA chain, and sub-wave reduction.
template <int kW>
__global__ void __launch_bounds__(128) q8_expert_matvec_dedup_k(
    const int8_t * __restrict__ wa, const __half * __restrict__ auxa,
    const int8_t * __restrict__ wb, const __half * __restrict__ auxb,
    const __half * __restrict__ x,
    __nv_bfloat16 * __restrict__ ya, __nv_bfloat16 * __restrict__ yb,
    int rows, int k, int max_experts, const int * __restrict__ dmap, int groups
) {
    const int64_t row64 = int64_t(blockIdx.x) * (128 / kW) + (int(threadIdx.x) / kW);
    if (row64 >= int64_t(rows)) return;
    __shared__ float s_acc[tqllm_cuda::kDedupCols][128];
    const int row = int(row64);
    const int lane = int(threadIdx.x) & (kW - 1);
    const bool second = blockIdx.z != 0;
    const int8_t * w = second ? wb : wa;
    const __half * aux = second ? auxb : auxa;
    __nv_bfloat16 * y = second ? yb : ya;
    const int nb = k >> 5;
    for (int64_t gi = int64_t(blockIdx.y); gi < int64_t(groups); gi += int64_t(gridDim.y)) {
        const int * rec = dmap + gi * tqllm_cuda::kDedupStride;
        const int e = rec[0];
        if (e < 0 || e >= max_experts) continue;
        const int nc = min(rec[1], tqllm_cuda::kDedupCols);
        if (nc <= 0) continue;
        const int * in_rows = rec + 2;
        const int * out_rows = in_rows + tqllm_cuda::kDedupCols;
        const size_t row_idx = size_t(e) * size_t(rows) + size_t(row);
        const uint4 * wr4 = reinterpret_cast<const uint4 *>(w + row_idx * size_t(k));
        const __half * sr = aux + row_idx * size_t(nb);
        if (nc == 1) {
            dedup_run_reg<kW, 1>(wr4, sr, x, y, rows, k, nb, row, lane, in_rows, out_rows);
            continue;
        }
        if (nc == 2) {
            dedup_run_reg<kW, 2>(wr4, sr, x, y, rows, k, nb, row, lane, in_rows, out_rows);
            continue;
        }
#pragma unroll 1
        for (int c = 0; c < nc; ++c) s_acc[c][threadIdx.x] = 0.0f;
        for (int b = lane; b < nb; b += kW) {
            accum_dedup_lds_block(wr4, sr, b, x, k, in_rows, nc, s_acc);
        }
#pragma unroll 1
        for (int c = 0; c < nc; ++c) {
            const float v = subwave_sum<kW>(s_acc[c][threadIdx.x]);
            if (lane == 0) y[size_t(out_rows[c]) * size_t(rows) + size_t(row)] = __float2bfloat16_rn(v);
        }
    }
}

// Fused deduplicated gate + up + BF16-rounded SwiGLU -> FP16 matvec across up to kDedupCols (8) tokens.
// Bit-identical to calling q8_expert_matvec_dedup_k twice followed by fn_swiglu_bf16_h.
template <int kW>
__global__ void __launch_bounds__(128) q8_expert_matvec_dedup2_swiglu_k(
    const int8_t * __restrict__ wg, const __half * __restrict__ auxg,
    const int8_t * __restrict__ wu, const __half * __restrict__ auxu,
    const __half * __restrict__ x, __half * __restrict__ ax,
    int rows, int k, int max_experts, const int * __restrict__ dmap, int groups
) {
    const int64_t row64 = int64_t(blockIdx.x) * (128 / kW) + (int(threadIdx.x) / kW);
    if (row64 >= int64_t(rows)) return;
    __shared__ float s_acc[2][tqllm_cuda::kDedupCols][128];
    const int row = int(row64);
    const int lane = int(threadIdx.x) & (kW - 1);
    const int nb = k >> 5;
    for (int64_t gi = int64_t(blockIdx.y); gi < int64_t(groups); gi += int64_t(gridDim.y)) {
        const int * rec = dmap + gi * tqllm_cuda::kDedupStride;
        const int e = rec[0];
        if (e < 0 || e >= max_experts) continue;
        const int nc = min(rec[1], tqllm_cuda::kDedupCols);
        if (nc <= 0) continue;
        const int * in_rows = rec + 2;
        const int * out_rows = in_rows + tqllm_cuda::kDedupCols;
        const size_t row_idx = size_t(e) * size_t(rows) + size_t(row);
        const uint4 * wrg4 = reinterpret_cast<const uint4 *>(wg + row_idx * size_t(k));
        const __half * srg = auxg + row_idx * size_t(nb);
        const uint4 * wru4 = reinterpret_cast<const uint4 *>(wu + row_idx * size_t(k));
        const __half * sru = auxu + row_idx * size_t(nb);
        if (nc == 1) {
            float ag = 0.0f, au = 0.0f;
            dot_row_pair_subwave<kW>(wrg4, srg, wru4, sru, x + size_t(in_rows[0]) * size_t(k), nb, lane, ag, au);
            if (lane == 0) ax[size_t(out_rows[0]) * size_t(rows) + size_t(row)] = swiglu_bf16_to_h(ag, au);
            continue;
        }
        if (nc == 2) {
            const __half * x0 = x + size_t(in_rows[0]) * size_t(k);
            const __half * x1 = x + size_t(in_rows[1]) * size_t(k);
            float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
            for (int b = lane; b < nb; b += kW) {
                const size_t col = size_t(b) << 5;
                f16x2 wh0[8], wh1[8];
                decode_q8_32(wrg4[b * 2], wrg4[b * 2 + 1], wh0, wh1);
                const float sg = __half2float(srg[b]);
                ag0 = dot32_unpacked_acc(wh0, wh1, sg, x0 + col, ag0);
                ag1 = dot32_unpacked_acc(wh0, wh1, sg, x1 + col, ag1);
                decode_q8_32(wru4[b * 2], wru4[b * 2 + 1], wh0, wh1);
                const float su = __half2float(sru[b]);
                au0 = dot32_unpacked_acc(wh0, wh1, su, x0 + col, au0);
                au1 = dot32_unpacked_acc(wh0, wh1, su, x1 + col, au1);
            }
            ag0 = subwave_sum<kW>(ag0);
            ag1 = subwave_sum<kW>(ag1);
            au0 = subwave_sum<kW>(au0);
            au1 = subwave_sum<kW>(au1);
            if (lane == 0) {
                ax[size_t(out_rows[0]) * size_t(rows) + size_t(row)] = swiglu_bf16_to_h(ag0, au0);
                ax[size_t(out_rows[1]) * size_t(rows) + size_t(row)] = swiglu_bf16_to_h(ag1, au1);
            }
            continue;
        }
#pragma unroll 1
        for (int c = 0; c < nc; ++c) {
            s_acc[0][c][threadIdx.x] = 0.0f;
            s_acc[1][c][threadIdx.x] = 0.0f;
        }
        for (int b = lane; b < nb; b += kW) {
            accum_dedup_lds_block(wrg4, srg, b, x, k, in_rows, nc, s_acc[0]);
            accum_dedup_lds_block(wru4, sru, b, x, k, in_rows, nc, s_acc[1]);
        }
#pragma unroll 1
        for (int c = 0; c < nc; ++c) {
            const float gv = subwave_sum<kW>(s_acc[0][c][threadIdx.x]);
            const float uv = subwave_sum<kW>(s_acc[1][c][threadIdx.x]);
            if (lane == 0) ax[size_t(out_rows[c]) * size_t(rows) + size_t(row)] = swiglu_bf16_to_h(gv, uv);
        }
    }
}

template <class LaunchFn>
void dispatch_subwave(const char * name, int rows, int k, unsigned gy, unsigned gz, LaunchFn && fn) {
    const int nb = k >> 5;
    if (nb <= 24) {
        fn.template operator()<8>(dim3(pad_grid_x((uint64_t(rows) + 15u) / 16u, name), gy, gz));
    } else if (nb <= 64) {
        fn.template operator()<16>(dim3(pad_grid_x((uint64_t(rows) + 7u) / 8u, name), gy, gz));
    } else {
        fn.template operator()<32>(dim3(pad_grid_x((uint64_t(rows) + 3u) / 4u, name), gy, gz));
    }
}

void validate_matvec_args(const char * name, const void * wa, const void * auxa,
                          const void * wb, const void * auxb, const __half * x,
                          const void * ya, const void * yb, bool pair, bool need_yb,
                          int rows, int k, int max_experts, const int * idx_ptr) {
    tqllm::require_bf16(name);
    if (!wa || !auxa || !x || !ya || !idx_ptr || (pair && (!wb || !auxb)) || (need_yb && !yb) ||
        rows <= 0 || k <= 0 || (k & 31) || max_experts <= 0) {
        throw std::invalid_argument(std::string(name) + ": invalid shape");
    }
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(wa) | reinterpret_cast<uintptr_t>(x) |
                                 (pair ? reinterpret_cast<uintptr_t>(wb) : 0u);
    if ((align_mask & 15u) != 0u)
        throw std::invalid_argument(std::string(name) + ": w and x must be 16-byte aligned");
    const uintptr_t aux_mask = reinterpret_cast<uintptr_t>(auxa) |
                               (pair ? reinterpret_cast<uintptr_t>(auxb) : 0u);
    if ((aux_mask & 1u) != 0u)
        throw std::invalid_argument(std::string(name) + ": aux must be 2-byte aligned");
}

unsigned checked_ntopk_gy(const char * name, int n, int topk) {
    if (n <= 0 || topk <= 0) throw std::invalid_argument(std::string(name) + ": invalid n or topk");
    if (int64_t(n) * topk > 65535) throw std::invalid_argument(std::string(name) + ": n * topk exceeds grid limit");
    return unsigned(n * topk);
}

unsigned checked_dedup_gy(const char * name, int groups) {
    if (groups <= 0) throw std::invalid_argument(std::string(name) + ": invalid groups");
    return unsigned(groups < tqllm_cuda::kDedupGridGroups ? groups : tqllm_cuda::kDedupGridGroups);
}

void launch_q8_expert_matvec(const char * name, const void * wa, const void * auxa,
                             const void * wb, const void * auxb, const __half * x,
                             __nv_bfloat16 * ya, __nv_bfloat16 * yb, bool pair,
                             int rows, int k, int max_experts, const int * ids,
                             int n, int topk, bool per_expert_input, cudaStream_t s) {
    validate_matvec_args(name, wa, auxa, wb, auxb, x, ya, yb, pair, pair, rows, k, max_experts, ids);
    const unsigned gy = checked_ntopk_gy(name, n, topk);
    dispatch_subwave(name, rows, k, gy, pair ? 2u : 1u, [&]<int kW>(dim3 grid) {
        q8_expert_matvec_k<kW><<<grid, 128, 0, s>>>(
            static_cast<const int8_t *>(wa), static_cast<const __half *>(auxa),
            static_cast<const int8_t *>(wb), static_cast<const __half *>(auxb),
            x, ya, yb, rows, k, max_experts, ids, topk, per_expert_input);
    });
    tqllm_hip::check_launch(name);
}

void launch_q8_expert_matvec_dedup(const char * name, const void * wa, const void * auxa,
                                   const void * wb, const void * auxb, const __half * x,
                                   __nv_bfloat16 * ya, __nv_bfloat16 * yb, bool pair,
                                   int rows, int k, int max_experts, const int * dmap,
                                   int groups, cudaStream_t s) {
    validate_matvec_args(name, wa, auxa, wb, auxb, x, ya, yb, pair, pair, rows, k, max_experts, dmap);
    const unsigned gy = checked_dedup_gy(name, groups);
    dispatch_subwave(name, rows, k, gy, pair ? 2u : 1u, [&]<int kW>(dim3 grid) {
        q8_expert_matvec_dedup_k<kW><<<grid, 128, 0, s>>>(
            static_cast<const int8_t *>(wa), static_cast<const __half *>(auxa),
            static_cast<const int8_t *>(wb), static_cast<const __half *>(auxb),
            x, ya, yb, rows, k, max_experts, dmap, groups);
    });
    tqllm_hip::check_launch(name);
}

// Native wave32 WMMA FP16 grouped Q8E GEMM:
//   - Tile: BM = 128 output rows x BN = 64 token assignments x BK = 32 (1 Q8_0 block per K-step),
//     256 threads (8 waves, 16 output rows/wave).
//   - Signed int8_t weights [-128, 127] convert bit-exactly to FP16 in LDS (`sW[128][40]`, 0% bank conflicts on WMMA loads).
//   - One FP16 scale load `sD[row]` per 32-element block scales the summed 2 x 16x16x16 WMMA partial dot.
//   - Total LDS = 16.0 KiB across both RDNA3 (gfx11xx) and RDNA4 (gfx12xx).
constexpr int kQ8Gm = 128;
constexpr int kQ8Gn = 64;
constexpr int kQ8Gk = 32;
constexpr int kQ8WmmaStride = kQ8Gk + 8;  // 40 halfs = 80 B (16B aligned, 0% bank conflicts on WMMA loads)
constexpr int kQ8ColGroups = kQ8Gn / 16;  // 4 x 16-col WMMA tiles
constexpr int kQ8GuGn = 32;               // 2 x 16-col WMMA tiles for fused gate+up (keeps 0 spills on RDNA3/RDNA4)
constexpr int kQ8GuColGroups = kQ8GuGn / 16;

struct Q8PackedTileBatch {
    static_assert(kQ8Gn == 64, "Q8PackedTileBatch assumes 64-column tiles");
    static constexpr int kMax = 768;
    static constexpr int kMaxExperts = 16384;
    static constexpr int kMaxCapacity = 262144;
    uint32_t tiles[kMax];
    static uint32_t pack(int e, int j0, int cnt) noexcept {
        return (uint32_t(e) & 0x3FFFu) |
               ((uint32_t(j0 >> 6) & 0x0FFFu) << 14) |
               ((uint32_t(cnt - 1) & 0x3Fu) << 26);
    }
    __device__ static void unpack(uint32_t v, int & e, int & j0, int & cnt) noexcept {
        e = int(v & 0x3FFFu);
        j0 = int((v >> 14) & 0x0FFFu) << 6;
        cnt = int((v >> 26) & 0x3Fu) + 1;
    }
};

template <bool FUSED_ACT>
__device__ __forceinline__ uint16_t pack_q8_gemm_out(float acc, float clamp_scale) {
    const __nv_bfloat16 bv = __float2bfloat16_rn(acc);
    if constexpr (FUSED_ACT) {
        const float bx = __bfloat162float(bv);
        float act = 0.0f;
        if (bx > 0.0f) {
            const float c = (clamp_scale > 0.0f) ? (clamp_scale * tanhf(bx / clamp_scale)) : bx;
            act = c * c;
        }
        return __half_as_ushort(__float2half_rn(act));
    } else {
        return __bfloat16_as_ushort(bv);
    }
}

__device__ __forceinline__ void load_q8_tile_to_lds(
    const int8_t * __restrict__ w_row, const __half * __restrict__ aux_row,
    bool row_ok, int b, int w_r, int w_h,
    uint16_t (&sW)[kQ8Gm][kQ8WmmaStride], float (&sD)[kQ8Gm]
) {
    const uint4 raw = row_ok
        ? reinterpret_cast<const uint4 *>(w_row + size_t(b) * 32u)[w_h]
        : make_uint4(0u, 0u, 0u, 0u);
    uint4 o0, o1;
    unpack_i8_16_to_u4x2(raw, o0, o1);
    *reinterpret_cast<uint4 *>(&sW[w_r][(w_h << 4) + 0]) = o0;
    *reinterpret_cast<uint4 *>(&sW[w_r][(w_h << 4) + 8]) = o1;
    if (w_h == 0) sD[w_r] = row_ok ? __half2float(aux_row[b]) : 0.0f;
}

template <int kGn>
__device__ __forceinline__ void load_x_tile_to_lds(
    const uint16_t * __restrict__ x_row, int b, int x_c, int x_q, int active_cols,
    uint16_t (&sX)[kGn][kQ8WmmaStride]
) {
    if (x_c < active_cols) {
        const uint4 xv = x_row
            ? *reinterpret_cast<const uint4 *>(x_row + (size_t(b) << 5) + size_t(x_q << 3))
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4 *>(&sX[x_c][x_q << 3]) = xv;
    }
}

template <int kGn>
__device__ __forceinline__ void wmma_q8_block_acc(
    const uint16_t (&sW)[kQ8Gm][kQ8WmmaStride],
    const uint16_t (&sX)[kGn][kQ8WmmaStride],
    const float (&sD)[kQ8Gm],
    int r_warp, int r_lane, uint32_t lane, int tile_cnt,
    tqllm_hip::wmma::F32Acc (&acc)[kGn / 16]
) {
    namespace wmma = tqllm_hip::wmma;
    const wmma::F16Frag fw0 = wmma::load_f16_frag_row(&sW[r_warp + r_lane][0], lane);
    const wmma::F16Frag fw1 = wmma::load_f16_frag_row(&sW[r_warp + r_lane][16], lane);
    const float sc = sD[r_warp + r_lane];
#pragma unroll
    for (int ni = 0; ni < kGn / 16; ++ni) {
        if (ni * 16 >= tile_cnt) break;
        const wmma::F16Frag fx0 = wmma::load_f16_frag_row(&sX[ni * 16 + r_lane][0], lane);
        const wmma::F16Frag fx1 = wmma::load_f16_frag_row(&sX[ni * 16 + r_lane][16], lane);
        wmma::F32Acc bdot = wmma::mma_f16(fx0, fw0, wmma::zero_f32());
        bdot = wmma::mma_f16(fx1, fw1, bdot);
#pragma unroll
        for (int i = 0; i < wmma::kAccRegs; ++i) acc[ni][i] = fmaf(bdot[i], sc, acc[ni][i]);
    }
}

template <bool FUSED_ACT>
__device__ __forceinline__ void q8_gemm_run_tile(
    const int8_t * __restrict__ w, const __half * __restrict__ aux,
    const __half * __restrict__ x, uint16_t * __restrict__ y16,
    int rows, int k, const int * __restrict__ groups, int capacity,
    int topk, bool per_expert, int r0, int e, int j0, int tile_cnt, float clamp_scale
) {
    namespace wmma = tqllm_hip::wmma;
    alignas(16) __shared__ uint16_t sW[kQ8Gm][kQ8WmmaStride];
    alignas(16) __shared__ uint16_t sX[kQ8Gn][kQ8WmmaStride];
    alignas(16) __shared__ float sD[kQ8Gm];
    __shared__ int sArow[kQ8Gn];
    __shared__ int sXrow[kQ8Gn];

    const int tid = int(threadIdx.x);
    if (tid < kQ8Gn) {
        int a = -1;
        if (tid < tile_cnt) a = groups[int64_t(e) * int64_t(capacity) + int64_t(j0 + tid)];
        sArow[tid] = a;
        sXrow[tid] = (a >= 0) ? (per_expert ? a : (a / topk)) : -1;
    }
    __syncthreads();

    const uint32_t warp = uint32_t(tid) >> 5;
    const uint32_t lane = uint32_t(tid) & 31u;
    const int r_warp = int(warp) * 16;
    const int r_lane = wmma::out_b_idx(lane);

    wmma::F32Acc acc[kQ8ColGroups];
#pragma unroll
    for (int ni = 0; ni < kQ8ColGroups; ++ni) acc[ni] = wmma::zero_f32();

    const int nb = k >> 5;
    const size_t exp_row_base = size_t(e) * size_t(rows);
    const int w_r = tid >> 1;   // 0..127 (2 threads per weight row, 16 int8 each)
    const int w_h = tid & 1;    // 0..1
    const int x_c = tid >> 2;   // 0..63 (4 threads per token row, 8 halfs each)
    const int x_q = tid & 3;    // 0..3
    const int gr = r0 + w_r;
    const bool row_ok = gr < rows;
    const size_t row_idx = exp_row_base + size_t(gr);
    const int8_t * w_row = row_ok ? (w + row_idx * size_t(k)) : nullptr;
    const __half * aux_row = row_ok ? (aux + row_idx * size_t(nb)) : nullptr;
    const int xr = sXrow[x_c];
    const uint16_t * x_row = (xr >= 0) ? (reinterpret_cast<const uint16_t *>(x) + size_t(xr) * size_t(k)) : nullptr;
    const int active_cols = (tile_cnt + 15) & ~15;

    for (int b = 0; b < nb; ++b) {
        load_q8_tile_to_lds(w_row, aux_row, row_ok, b, w_r, w_h, sW, sD);
        load_x_tile_to_lds<kQ8Gn>(x_row, b, x_c, x_q, active_cols, sX);
        __syncthreads();
        wmma_q8_block_acc<kQ8Gn>(sW, sX, sD, r_warp, r_lane, lane, tile_cnt, acc);
        if (b + 1 < nb) __syncthreads();
    }

    const int row = r0 + r_warp + r_lane;
    if (row < rows) {
#pragma unroll
        for (int ni = 0; ni < kQ8ColGroups; ++ni) {
            if (ni * 16 >= tile_cnt) break;
#pragma unroll
            for (int i = 0; i < wmma::kAccRegs; ++i) {
                const int col = ni * 16 + wmma::out_a_idx(lane, i);
                if (col < tile_cnt) {
                    const int a = sArow[col];
                    if (a >= 0) {
                        y16[size_t(a) * size_t(rows) + size_t(row)] =
                            pack_q8_gemm_out<FUSED_ACT>(acc[ni][i], clamp_scale);
                    }
                }
            }
        }
    }
}

// Fused grouped gate + up + BF16-rounded SwiGLU -> FP16 WMMA kernel (reuses sX and sW in 13.25 KiB LDS).
__global__ void __launch_bounds__(256) q8_expert_gemm_gateup_k(
    const int8_t * __restrict__ wg, const __half * __restrict__ auxg,
    const int8_t * __restrict__ wu, const __half * __restrict__ auxu,
    const __half * __restrict__ x, __half * __restrict__ y_h,
    int rows, int k, const int * __restrict__ counts, const int * __restrict__ groups,
    int capacity, int tiles, int64_t total_y, int topk
) {
    namespace wmma = tqllm_hip::wmma;
    const int r0 = int(blockIdx.x) * kQ8Gm;
    if (r0 >= rows) return;

    alignas(16) __shared__ uint16_t sW[kQ8Gm][kQ8WmmaStride];
    alignas(16) __shared__ uint16_t sX[kQ8GuGn][kQ8WmmaStride];
    alignas(16) __shared__ float sD[kQ8Gm];
    __shared__ int sArow[kQ8GuGn];
    __shared__ int sXrow[kQ8GuGn];

    const int tid = int(threadIdx.x);
    const uint32_t warp = uint32_t(tid) >> 5;
    const uint32_t lane = uint32_t(tid) & 31u;
    const int r_warp = int(warp) * 16;
    const int r_lane = wmma::out_b_idx(lane);
    const int nb = k >> 5;
    const int w_r = tid >> 1;
    const int w_h = tid & 1;
    const int x_c = tid >> 2;
    const int x_q = tid & 3;
    const int gr = r0 + w_r;
    const bool row_ok = gr < rows;

    for (int64_t y_idx = int64_t(blockIdx.y); y_idx < total_y; y_idx += int64_t(gridDim.y)) {
        const int e = int(y_idx / tiles);
        const int j0 = int(y_idx % tiles) * kQ8GuGn;
        const int cnt = min(counts[e], capacity);
        if (cnt <= j0) continue;
        const int tile_cnt = min(kQ8GuGn, cnt - j0);

        if (tid < kQ8GuGn) {
            int a = -1;
            if (tid < tile_cnt) a = groups[int64_t(e) * int64_t(capacity) + int64_t(j0 + tid)];
            sArow[tid] = a;
            sXrow[tid] = (a >= 0) ? (a / topk) : -1;
        }
        __syncthreads();

        wmma::F32Acc acc_g[kQ8GuColGroups], acc_u[kQ8GuColGroups];
#pragma unroll
        for (int ni = 0; ni < kQ8GuColGroups; ++ni) {
            acc_g[ni] = wmma::zero_f32();
            acc_u[ni] = wmma::zero_f32();
        }

        const size_t row_idx = size_t(e) * size_t(rows) + size_t(gr);
        const int8_t * wg_row = row_ok ? (wg + row_idx * size_t(k)) : nullptr;
        const __half * auxg_row = row_ok ? (auxg + row_idx * size_t(nb)) : nullptr;
        const int8_t * wu_row = row_ok ? (wu + row_idx * size_t(k)) : nullptr;
        const __half * auxu_row = row_ok ? (auxu + row_idx * size_t(nb)) : nullptr;
        const int active_cols = (tile_cnt + 15) & ~15;
        const uint16_t * x_row = (x_c < kQ8GuGn && sXrow[x_c] >= 0)
            ? (reinterpret_cast<const uint16_t *>(x) + size_t(sXrow[x_c]) * size_t(k))
            : nullptr;

        for (int b = 0; b < nb; ++b) {
            // Stage gate weights + shared activation tile once, then reuse sW/sD for up while keeping sX intact.
            load_q8_tile_to_lds(wg_row, auxg_row, row_ok, b, w_r, w_h, sW, sD);
            load_x_tile_to_lds<kQ8GuGn>(x_row, b, x_c, x_q, active_cols, sX);
            __syncthreads();
            wmma_q8_block_acc<kQ8GuGn>(sW, sX, sD, r_warp, r_lane, lane, tile_cnt, acc_g);
            __syncthreads();

            load_q8_tile_to_lds(wu_row, auxu_row, row_ok, b, w_r, w_h, sW, sD);
            __syncthreads();
            wmma_q8_block_acc<kQ8GuGn>(sW, sX, sD, r_warp, r_lane, lane, tile_cnt, acc_u);
            if (b + 1 < nb) __syncthreads();
        }

        const int row = r0 + r_warp + r_lane;
        if (row < rows) {
#pragma unroll
            for (int ni = 0; ni < kQ8GuColGroups; ++ni) {
                if (ni * 16 >= tile_cnt) break;
#pragma unroll
                for (int i = 0; i < wmma::kAccRegs; ++i) {
                    const int col = ni * 16 + wmma::out_a_idx(lane, i);
                    if (col < tile_cnt) {
                        const int a = sArow[col];
                        if (a >= 0) {
                            y_h[size_t(a) * size_t(rows) + size_t(row)] =
                                swiglu_bf16_to_h(acc_g[ni][i], acc_u[ni][i]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <bool FUSED_ACT>
__global__ void __launch_bounds__(256) q8_expert_gemm_k(
    const int8_t * __restrict__ w, const __half * __restrict__ aux,
    const __half * __restrict__ x, uint16_t * __restrict__ y16,
    int rows, int k, const int * __restrict__ counts, const int * __restrict__ groups,
    int capacity, int tiles, int64_t total_y, int topk, bool per_expert, float clamp_scale
) {
    const int r0 = int(blockIdx.x) * kQ8Gm;
    if (r0 >= rows) return;
    for (int64_t y_idx = int64_t(blockIdx.y); y_idx < total_y; y_idx += int64_t(gridDim.y)) {
        const int e = int(y_idx / tiles);
        const int j0 = int(y_idx % tiles) * kQ8Gn;
        const int cnt = min(counts[e], capacity);
        if (cnt <= j0) continue;
        const int tile_cnt = min(kQ8Gn, cnt - j0);
        q8_gemm_run_tile<FUSED_ACT>(w, aux, x, y16, rows, k, groups, capacity,
                                    topk, per_expert, r0, e, j0, tile_cnt, clamp_scale);
        __syncthreads();
    }
}

template <bool FUSED_ACT>
__global__ void __launch_bounds__(256) q8_expert_gemm_batched_k(
    const int8_t * __restrict__ w, const __half * __restrict__ aux,
    const __half * __restrict__ x, uint16_t * __restrict__ y16,
    int rows, int k, const int * __restrict__ groups, int capacity,
    int topk, bool per_expert, float clamp_scale, Q8PackedTileBatch batch
) {
    const int r0 = int(blockIdx.x) * kQ8Gm;
    if (r0 >= rows) return;
    int e = 0, j0 = 0, tile_cnt = 0;
    Q8PackedTileBatch::unpack(batch.tiles[blockIdx.y], e, j0, tile_cnt);
    q8_gemm_run_tile<FUSED_ACT>(w, aux, x, y16, rows, k, groups, capacity,
                                topk, per_expert, r0, e, j0, tile_cnt, clamp_scale);
}

// Validates grouped GEMM launch arguments and returns grid.x (0 when experts == 0 || capacity == 0).
unsigned validate_gemm_args(const char * name, const void * wa, const void * auxa,
                            const void * wb, const void * auxb, bool pair,
                            const __half * x, const void * y,
                            const int * counts, const int * host_counts, const int * groups,
                            int rows, int k, int capacity, int experts, int topk) {
    tqllm::require_bf16(name);
    if (experts < 0 || capacity < 0)
        throw std::invalid_argument(std::string(name) + ": negative experts or capacity");
    if (experts == 0 || capacity == 0) return 0u;
    if (!wa || !auxa || (pair && (!wb || !auxb)) || !x || !y || (!counts && !host_counts) || !groups ||
        rows <= 0 || k <= 0 || (k & 31) || topk <= 0) {
        throw std::invalid_argument(std::string(name) + ": invalid shape");
    }
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(wa) | reinterpret_cast<uintptr_t>(x) |
                                 (pair ? reinterpret_cast<uintptr_t>(wb) : 0u);
    if ((align_mask & 15u) != 0u)
        throw std::invalid_argument(std::string(name) + ": w and x must be 16-byte aligned");
    const uintptr_t aux_mask = reinterpret_cast<uintptr_t>(auxa) |
                               (pair ? reinterpret_cast<uintptr_t>(auxb) : 0u);
    if ((aux_mask & 1u) != 0u)
        throw std::invalid_argument(std::string(name) + ": aux must be 2-byte aligned");
    const unsigned gx = unsigned((int64_t(rows) + kQ8Gm - 1) / kQ8Gm);
    if (uint64_t(gx) * 256u > uint64_t(std::numeric_limits<uint32_t>::max()))
        throw std::invalid_argument(std::string(name) + ": launch grid.x * block.x overflows uint32");
    return gx;
}

template <bool FUSED_ACT>
void launch_q8_expert_gemm(const char * name, const void * w, const void * aux, const __half * x,
                           uint16_t * y16, int rows, int k, const int * counts, const int * host_counts,
                           const int * groups, int capacity, int experts, int topk,
                           bool per_expert_input, float clamp_scale, cudaStream_t s) {
    const unsigned gx = validate_gemm_args(name, w, aux, nullptr, nullptr, false, x, y16,
                                           counts, host_counts, groups, rows, k, capacity, experts, topk);
    if (gx == 0u) return;
    const bool use_packed_host = (host_counts != nullptr) &&
                                 (experts <= Q8PackedTileBatch::kMaxExperts) &&
                                 (capacity <= Q8PackedTileBatch::kMaxCapacity);
    if (!use_packed_host) {
        if (!counts)
            throw std::invalid_argument(std::string(name) + ": host_counts range exceeds packed batch limits");
        const int tiles = int((int64_t(capacity) + kQ8Gn - 1) / kQ8Gn);
        const int64_t total_y = int64_t(experts) * int64_t(tiles);
        const unsigned gy = unsigned(total_y < 65535 ? total_y : 65535);
        q8_expert_gemm_k<FUSED_ACT><<<dim3(gx, gy, 1u), 256, 0, s>>>(
            static_cast<const int8_t *>(w), static_cast<const __half *>(aux),
            x, y16, rows, k, counts, groups, capacity, tiles, total_y, topk, per_expert_input, clamp_scale);
        tqllm_hip::check_launch(name);
        return;
    }
    Q8PackedTileBatch batch{};
    int nb_tiles = 0;
    auto flush = [&]() {
        if (nb_tiles <= 0) return;
        q8_expert_gemm_batched_k<FUSED_ACT><<<dim3(gx, unsigned(nb_tiles), 1u), 256, 0, s>>>(
            static_cast<const int8_t *>(w), static_cast<const __half *>(aux),
            x, y16, rows, k, groups, capacity, topk, per_expert_input, clamp_scale, batch);
        tqllm_hip::check_launch(name);
        nb_tiles = 0;
    };
    for (int e = 0; e < experts; ++e) {
        const int cnt = std::min(host_counts[e], capacity);
        for (int64_t j0 = 0; j0 < int64_t(cnt); j0 += kQ8Gn) {
            const int tc = int(std::min<int64_t>(kQ8Gn, int64_t(cnt) - j0));
            batch.tiles[nb_tiles++] = Q8PackedTileBatch::pack(e, int(j0), tc);
            if (nb_tiles == Q8PackedTileBatch::kMax) flush();
        }
    }
    flush();
}

}  // namespace

namespace tqllm_hip::q8 {

void expert_matvec(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                   int rows, int k, int max_experts, const int * ids, int n, int topk,
                   bool per_expert_input, cudaStream_t s) {
    launch_q8_expert_matvec("q8_expert_matvec", w, aux, nullptr, nullptr, x, y, nullptr, false,
                            rows, k, max_experts, ids, n, topk, per_expert_input, s);
}

void expert_matvec2(const void * wa, const void * auxa, const void * wb, const void * auxb,
                    const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                    int rows, int k, int max_experts, const int * ids, int n, int topk, cudaStream_t s) {
    launch_q8_expert_matvec("q8_expert_matvec2", wa, auxa, wb, auxb, x, ya, yb, true,
                            rows, k, max_experts, ids, n, topk, false, s);
}

void expert_matvec2_swiglu(const void * wg, const void * auxg, const void * wu, const void * auxu,
                           const __half * x, __half * ax,
                           int rows, int k, int max_experts, const int * ids, int n, int topk, cudaStream_t s) {
    validate_matvec_args("q8_expert_matvec2_swiglu", wg, auxg, wu, auxu, x, ax, nullptr,
                         true, false, rows, k, max_experts, ids);
    const unsigned gy = checked_ntopk_gy("q8_expert_matvec2_swiglu", n, topk);
    dispatch_subwave("q8_expert_matvec2_swiglu", rows, k, gy, 1u, [&]<int kW>(dim3 grid) {
        q8_expert_matvec2_swiglu_k<kW><<<grid, 128, 0, s>>>(
            static_cast<const int8_t *>(wg), static_cast<const __half *>(auxg),
            static_cast<const int8_t *>(wu), static_cast<const __half *>(auxu),
            x, ax, rows, k, max_experts, ids, topk);
    });
    tqllm_hip::check_launch("q8_expert_matvec2_swiglu");
}

void expert_matvec_dedup(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                         int rows, int k, int max_experts, const int * dmap, int groups, cudaStream_t s) {
    launch_q8_expert_matvec_dedup("q8_expert_matvec_dedup", w, aux, nullptr, nullptr, x, y, nullptr, false,
                                  rows, k, max_experts, dmap, groups, s);
}

void expert_matvec_dedup2(const void * wa, const void * auxa, const void * wb, const void * auxb,
                          const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                          int rows, int k, int max_experts, const int * dmap, int groups, cudaStream_t s) {
    launch_q8_expert_matvec_dedup("q8_expert_matvec_dedup2", wa, auxa, wb, auxb, x, ya, yb, true,
                                  rows, k, max_experts, dmap, groups, s);
}

void expert_matvec_dedup2_swiglu(const void * wg, const void * auxg, const void * wu, const void * auxu,
                                 const __half * x, __half * ax,
                                 int rows, int k, int max_experts, const int * dmap, int groups, cudaStream_t s) {
    validate_matvec_args("q8_expert_matvec_dedup2_swiglu", wg, auxg, wu, auxu, x, ax, nullptr,
                         true, false, rows, k, max_experts, dmap);
    const unsigned gy = checked_dedup_gy("q8_expert_matvec_dedup2_swiglu", groups);
    dispatch_subwave("q8_expert_matvec_dedup2_swiglu", rows, k, gy, 1u, [&]<int kW>(dim3 grid) {
        q8_expert_matvec_dedup2_swiglu_k<kW><<<grid, 128, 0, s>>>(
            static_cast<const int8_t *>(wg), static_cast<const __half *>(auxg),
            static_cast<const int8_t *>(wu), static_cast<const __half *>(auxu),
            x, ax, rows, k, max_experts, dmap, groups);
    });
    tqllm_hip::check_launch("q8_expert_matvec_dedup2_swiglu");
}

void expert_gemm(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                 int rows, int k, const int * counts, const int * groups, int capacity,
                 int experts, int topk, bool per_expert_input, cudaStream_t s) {
    launch_q8_expert_gemm<false>("q8_expert_gemm", w, aux, x, reinterpret_cast<uint16_t *>(y),
                                 rows, k, counts, nullptr, groups, capacity, experts, topk,
                                 per_expert_input, 0.0f, s);
}

void expert_gemm_with_host_counts(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                                  int rows, int k, const int * counts, const int * host_counts,
                                  const int * groups, int capacity, int experts, int topk,
                                  bool per_expert_input, cudaStream_t s) {
    launch_q8_expert_gemm<false>("q8_expert_gemm_with_host_counts", w, aux, x,
                                 reinterpret_cast<uint16_t *>(y), rows, k, counts, host_counts,
                                 groups, capacity, experts, topk, per_expert_input, 0.0f, s);
}

void expert_gemm_clamped_relu_sqr_h(const void * w, const void * aux, const __half * x, __half * y,
                                    int rows, int k, float clamp_scale, const int * counts,
                                    const int * host_counts, const int * groups, int capacity,
                                    int experts, int topk, bool per_expert_input, cudaStream_t s) {
    launch_q8_expert_gemm<true>("q8_expert_gemm_clamped_relu_sqr_h", w, aux, x,
                                reinterpret_cast<uint16_t *>(y), rows, k, counts, host_counts,
                                groups, capacity, experts, topk, per_expert_input, clamp_scale, s);
}

void expert_gemm_gateup(const void * wg, const void * auxg, const void * wu, const void * auxu,
                        const __half * x, __half * y, int rows, int k, const int * counts,
                        const int * groups, int capacity, int experts, int topk, cudaStream_t s) {
    const unsigned gx = validate_gemm_args("q8_expert_gemm_gateup", wg, auxg, wu, auxu, true, x, y,
                                           counts, nullptr, groups, rows, k, capacity, experts, topk);
    if (gx == 0u) return;
    const int tiles = int((int64_t(capacity) + kQ8GuGn - 1) / kQ8GuGn);
    const int64_t total_y = int64_t(experts) * int64_t(tiles);
    const unsigned gy = unsigned(total_y < 65535 ? total_y : 65535);
    q8_expert_gemm_gateup_k<<<dim3(gx, gy, 1u), 256, 0, s>>>(
        static_cast<const int8_t *>(wg), static_cast<const __half *>(auxg),
        static_cast<const int8_t *>(wu), static_cast<const __half *>(auxu),
        x, y, rows, k, counts, groups, capacity, tiles, total_y, topk);
    tqllm_hip::check_launch("q8_expert_gemm_gateup");
}

}  // namespace tqllm_hip::q8
