#pragma once
// Shared native AMD ROCm/HIP wave32 routed-expert K-quant & IQ4 kernel templates:
// matvec / matvec2 / matvec2_swiglu / dedup / dedup2 / dedup2_swiglu (v_dot2_f32_f16)
// and LDS-tiled FP16 WMMA grouped GEMM / with_host_counts / clamped_relu_sqr_h / gateup.
// Instantiated in kquant_experts_hip.hip (K4, K5, K6) and iq4_experts_hip.hip (IQ4N, IQ4L).
#include "kquant_hip.cuh"
#include "hip_wmma.cuh"
#include "quant_kernels.cuh"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace tqllm_hip::kquant::detail {

__device__ __forceinline__ float dot16_preloaded(const f16x2 (&wh)[8], const f16x2 (&xh)[8]) {
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) dot = fdot2_h2(wh[j], xh[j], dot);
    return dot;
}

__device__ __forceinline__ void load16_h2_vec(const __half * xp, f16x2 (&xh)[8]) {
    const uint4 xv0 = reinterpret_cast<const uint4 *>(xp)[0];
    const uint4 xv1 = reinterpret_cast<const uint4 *>(xp)[1];
    xh[0] = __builtin_bit_cast(f16x2, xv0.x);
    xh[1] = __builtin_bit_cast(f16x2, xv0.y);
    xh[2] = __builtin_bit_cast(f16x2, xv0.z);
    xh[3] = __builtin_bit_cast(f16x2, xv0.w);
    xh[4] = __builtin_bit_cast(f16x2, xv1.x);
    xh[5] = __builtin_bit_cast(f16x2, xv1.y);
    xh[6] = __builtin_bit_cast(f16x2, xv1.z);
    xh[7] = __builtin_bit_cast(f16x2, xv1.w);
}

// Accumulate one 32-weight block for paired gate & up weights sharing one activation load (and one xsum for K4/K5).
template <KqFmt Fmt>
__device__ __forceinline__ void dot32_pair_acc(
    const uint8_t * wrg, const uint8_t * arg,
    const uint8_t * wru, const uint8_t * aru,
    int b, const __half * x32, float & acc_g, float & acc_u
) {
    float sg0 = 0.0f, sg1 = 0.0f, mg0 = 0.0f;
    float su0 = 0.0f, su1 = 0.0f, mu0 = 0.0f;
    decode_scales<Fmt>(arg, b, sg0, sg1, mg0);
    decode_scales<Fmt>(aru, b, su0, su1, mu0);
    float dg[2], du[2];
    float xsum = 0.0f;
    const f16x2 ones = {static_cast<_Float16>(1.0f), static_cast<_Float16>(1.0f)};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        f16x2 xh[8], wg[8], wu[8];
        load16_h2_vec(x32 + (h << 4), xh);
        decode_half16<Fmt>(wrg, b, h, wg);
        decode_half16<Fmt>(wru, b, h, wu);
        dg[h] = dot16_preloaded(wg, xh);
        du[h] = dot16_preloaded(wu, xh);
        if constexpr (kq_has_min<Fmt>()) {
#pragma unroll
            for (int j = 0; j < 8; ++j) xsum = fdot2_h2(ones, xh[j], xsum);
        }
    }
    if constexpr (kq_has_min<Fmt>()) {
        if (__builtin_expect(isfinite(xsum), 1)) {
            acc_g = fmaf(-mg0, xsum, fmaf(sg0, dg[0] + dg[1], acc_g));
            acc_u = fmaf(-mu0, xsum, fmaf(su0, du[0] + du[1], acc_u));
        } else {
#pragma unroll 1
            for (int h = 0; h < 2; ++h) {
                f16x2 wg[8], wu[8];
                decode_half16<Fmt>(wrg, b, h, wg);
                decode_half16<Fmt>(wru, b, h, wu);
                acc_g = dot16_affine_unfactored(wg, sg0, mg0, x32 + (h << 4), acc_g);
                acc_u = dot16_affine_unfactored(wu, su0, mu0, x32 + (h << 4), acc_u);
            }
        }
    } else if constexpr (kq_has_two_scales<Fmt>()) {
        acc_g = fmaf(dg[1], sg1, fmaf(dg[0], sg0, acc_g));
        acc_u = fmaf(du[1], su1, fmaf(du[0], su0, acc_u));
    } else {
        acc_g = fmaf(dg[0] + dg[1], sg0, acc_g);
        acc_u = fmaf(du[0] + du[1], su0, acc_u);
    }
}

// BF16-rounded SwiGLU epilogue matching fn_swiglu_bf16_h_k (qwen4exp.cu) and Q8E/CUDA fused gate+up kernels.
// The empty asm barrier on `prod` prevents LLVM AMDGPU from selectively folding `v_mul_f32 + v_cvt_f16_f32`
// into single-rounded `v_fma_mixlo_f16(..., 0)` at some call sites and not others (exact bit-identity).
__device__ __forceinline__ __half swiglu_bf16_to_h(float g_acc, float u_acc) {
    const float g = __bfloat162float(__float2bfloat16_rn(g_acc));
    const float u = __bfloat162float(__float2bfloat16_rn(u_acc));
    float prod = __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), u);
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(prod));
#endif
    return __float2half_rn(prod);
}

template <int kW>
__device__ __forceinline__ float subwave_sum(float v) {
    uint32_t smask = kWave32Mask;
    if constexpr (kW < 32) {
        smask = ((1u << kW) - 1u) << ((int(threadIdx.x) & 31) & ~(kW - 1));
    }
#pragma unroll
    for (int o = kW >> 1; o; o >>= 1) v += shfl_xor(smask, v, o, kW);
    return v;
}

template <KqFmt Fmt, int kW>
__device__ __forceinline__ float dot_row_subwave(
    const uint8_t * wr, const uint8_t * ar, const __half * xr, int nb, int lane
) {
    float acc = 0.0f;
    for (int b = lane; b < nb; b += kW) {
        f16x2 wh0[8], wh1[8];
        float s0 = 0.0f, s1 = 0.0f, m0 = 0.0f;
        decode_block32<Fmt, true>(wr, ar, b, wh0, wh1, s0, s1, m0);
        acc = dot32_unpacked_acc<Fmt, true>(wh0, wh1, s0, s1, m0, xr + (size_t(b) << 5), acc);
    }
    return subwave_sum<kW>(acc);
}

template <KqFmt Fmt, int kW>
__device__ __forceinline__ void dot_row_pair_subwave(
    const uint8_t * wrg, const uint8_t * arg,
    const uint8_t * wru, const uint8_t * aru,
    const __half * xr, int nb, int lane, float & acc_g, float & acc_u
) {
    acc_g = 0.0f;
    acc_u = 0.0f;
    for (int b = lane; b < nb; b += kW) {
        dot32_pair_acc<Fmt>(wrg, arg, wru, aru, b, xr + (size_t(b) << 5), acc_g, acc_u);
    }
    acc_g = subwave_sum<kW>(acc_g);
    acc_u = subwave_sum<kW>(acc_u);
}

template <KqFmt Fmt, int kW>
__global__ void __launch_bounds__(128) kq_expert_matvec_k(
    const uint8_t * __restrict__ wa, const uint8_t * __restrict__ auxa,
    const uint8_t * __restrict__ wb, const uint8_t * __restrict__ auxb,
    const __half * __restrict__ x,
    __nv_bfloat16 * __restrict__ ya, __nv_bfloat16 * __restrict__ yb,
    int rows, int k, int max_experts, const int * __restrict__ ids, int topk, bool per_expert
) {
    const int64_t row64 = int64_t(blockIdx.x) * (128 / kW) + (int(threadIdx.x) / kW);
    if (row64 >= int64_t(rows)) return;
    const int a = int(blockIdx.y);
    const int e = ids[a];
    if (e < 0 || e >= max_experts) return;
    const int row = int(row64);
    const int lane = int(threadIdx.x) & (kW - 1);
    const bool second = blockIdx.z != 0;
    const uint8_t * w = second ? wb : wa;
    const uint8_t * aux = second ? auxb : auxa;
    __nv_bfloat16 * y = second ? yb : ya;
    const int nb = k >> 5;
    const size_t row_idx = size_t(e) * size_t(rows) + size_t(row);
    const uint8_t * wr = w + row_idx * kq_row_bytes<Fmt>(k);
    const uint8_t * ar = aux + row_idx * kq_aux_row_bytes<Fmt>(k);
    const __half * xr = x + size_t(per_expert ? a : a / topk) * size_t(k);
    const float acc = dot_row_subwave<Fmt, kW>(wr, ar, xr, nb, lane);
    if (lane == 0) y[size_t(a) * size_t(rows) + size_t(row)] = __float2bfloat16_rn(acc);
}

template <KqFmt Fmt, int kW>
__global__ void __launch_bounds__(128) kq_expert_matvec2_swiglu_k(
    const uint8_t * __restrict__ wg, const uint8_t * __restrict__ auxg,
    const uint8_t * __restrict__ wu, const uint8_t * __restrict__ auxu,
    const __half * __restrict__ x, __half * __restrict__ ax,
    int rows, int k, int max_experts, const int * __restrict__ ids, int topk
) {
    const int64_t row64 = int64_t(blockIdx.x) * (128 / kW) + (int(threadIdx.x) / kW);
    if (row64 >= int64_t(rows)) return;
    const int a = int(blockIdx.y);
    const int e = ids[a];
    if (e < 0 || e >= max_experts) return;
    const int row = int(row64);
    const int lane = int(threadIdx.x) & (kW - 1);
    const int nb = k >> 5;
    const size_t row_idx = size_t(e) * size_t(rows) + size_t(row);
    const size_t w_rb = kq_row_bytes<Fmt>(k);
    const size_t a_rb = kq_aux_row_bytes<Fmt>(k);
    const __half * xr = x + size_t(a / topk) * size_t(k);
    float acc_g = 0.0f, acc_u = 0.0f;
    dot_row_pair_subwave<Fmt, kW>(wg + row_idx * w_rb, auxg + row_idx * a_rb,
                                  wu + row_idx * w_rb, auxu + row_idx * a_rb,
                                  xr, nb, lane, acc_g, acc_u);
    if (lane == 0) ax[size_t(a) * size_t(rows) + size_t(row)] = swiglu_bf16_to_h(acc_g, acc_u);
}

template <KqFmt Fmt>
__device__ __forceinline__ void accum_dedup_lds_block(
    const uint8_t * wr, const uint8_t * ar, int b, const __half * x, int k,
    const int * in_rows, const int * out_rows, int nc, float (&s_acc)[tqllm_cuda::kDedupCols][128]
) {
    f16x2 wh0[8], wh1[8];
    float s0 = 0.0f, s1 = 0.0f, m0 = 0.0f;
    decode_block32<Fmt, true>(wr, ar, b, wh0, wh1, s0, s1, m0);
    const size_t col = size_t(b) << 5;
#pragma unroll 1
    for (int c = 0; c < nc; ++c) {
        const int ir = in_rows[c];
        if (ir < 0 || out_rows[c] < 0) continue;
        s_acc[c][threadIdx.x] = dot32_unpacked_acc<Fmt, true>(
            wh0, wh1, s0, s1, m0, x + size_t(ir) * size_t(k) + col, s_acc[c][threadIdx.x]);
    }
}

template <KqFmt Fmt, int kW, int kNC>
__device__ __forceinline__ void dedup_run_reg(
    const uint8_t * wr, const uint8_t * ar, const __half * x, __nv_bfloat16 * y,
    int rows, int k, int nb, int row, int lane, const int * in_rows, const int * out_rows
) {
    const __half * xp[kNC];
    bool ok[kNC];
    float acc[kNC];
    bool any_ok = false;
#pragma unroll
    for (int c = 0; c < kNC; ++c) {
        ok[c] = (in_rows[c] >= 0 && out_rows[c] >= 0);
        any_ok = any_ok || ok[c];
        xp[c] = x + (ok[c] ? size_t(in_rows[c]) * size_t(k) : 0u);
        acc[c] = 0.0f;
    }
    if (!any_ok) return;
    for (int b = lane; b < nb; b += kW) {
        f16x2 wh0[8], wh1[8];
        float s0 = 0.0f, s1 = 0.0f, m0 = 0.0f;
        decode_block32<Fmt, true>(wr, ar, b, wh0, wh1, s0, s1, m0);
        const size_t col = size_t(b) << 5;
#pragma unroll
        for (int c = 0; c < kNC; ++c) {
            if (ok[c]) acc[c] = dot32_unpacked_acc<Fmt, true>(wh0, wh1, s0, s1, m0, xp[c] + col, acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < kNC; ++c) {
        if (!ok[c]) continue;
        const float v = subwave_sum<kW>(acc[c]);
        if (lane == 0) y[size_t(out_rows[c]) * size_t(rows) + size_t(row)] = __float2bfloat16_rn(v);
    }
}

template <KqFmt Fmt, int kW>
__global__ void __launch_bounds__(128) kq_expert_matvec_dedup_k(
    const uint8_t * __restrict__ wa, const uint8_t * __restrict__ auxa,
    const uint8_t * __restrict__ wb, const uint8_t * __restrict__ auxb,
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
    const uint8_t * w = second ? wb : wa;
    const uint8_t * aux = second ? auxb : auxa;
    __nv_bfloat16 * y = second ? yb : ya;
    const int nb = k >> 5;
    const size_t w_rb = kq_row_bytes<Fmt>(k);
    const size_t a_rb = kq_aux_row_bytes<Fmt>(k);
    for (int64_t gi = int64_t(blockIdx.y); gi < int64_t(groups); gi += int64_t(gridDim.y)) {
        const int * rec = dmap + gi * tqllm_cuda::kDedupStride;
        const int e = rec[0];
        if (e < 0 || e >= max_experts) continue;
        const int nc = min(rec[1], tqllm_cuda::kDedupCols);
        if (nc <= 0) continue;
        const int * in_rows = rec + 2;
        const int * out_rows = in_rows + tqllm_cuda::kDedupCols;
        const size_t row_idx = size_t(e) * size_t(rows) + size_t(row);
        const uint8_t * wr = w + row_idx * w_rb;
        const uint8_t * ar = aux + row_idx * a_rb;
        if (nc == 1) {
            dedup_run_reg<Fmt, kW, 1>(wr, ar, x, y, rows, k, nb, row, lane, in_rows, out_rows);
            continue;
        }
        if (nc == 2) {
            dedup_run_reg<Fmt, kW, 2>(wr, ar, x, y, rows, k, nb, row, lane, in_rows, out_rows);
            continue;
        }
#pragma unroll 1
        for (int c = 0; c < nc; ++c) s_acc[c][threadIdx.x] = 0.0f;
        for (int b = lane; b < nb; b += kW) {
            accum_dedup_lds_block<Fmt>(wr, ar, b, x, k, in_rows, out_rows, nc, s_acc);
        }
#pragma unroll 1
        for (int c = 0; c < nc; ++c) {
            if (in_rows[c] < 0 || out_rows[c] < 0) continue;
            const float v = subwave_sum<kW>(s_acc[c][threadIdx.x]);
            if (lane == 0) y[size_t(out_rows[c]) * size_t(rows) + size_t(row)] = __float2bfloat16_rn(v);
        }
    }
}

template <KqFmt Fmt, int kW>
__global__ void __launch_bounds__(128) kq_expert_matvec_dedup2_swiglu_k(
    const uint8_t * __restrict__ wg, const uint8_t * __restrict__ auxg,
    const uint8_t * __restrict__ wu, const uint8_t * __restrict__ auxu,
    const __half * __restrict__ x, __half * __restrict__ ax,
    int rows, int k, int max_experts, const int * __restrict__ dmap, int groups
) {
    const int64_t row64 = int64_t(blockIdx.x) * (128 / kW) + (int(threadIdx.x) / kW);
    if (row64 >= int64_t(rows)) return;
    __shared__ float s_acc[2][tqllm_cuda::kDedupCols][128];
    const int row = int(row64);
    const int lane = int(threadIdx.x) & (kW - 1);
    const int nb = k >> 5;
    const size_t w_rb = kq_row_bytes<Fmt>(k);
    const size_t a_rb = kq_aux_row_bytes<Fmt>(k);
    for (int64_t gi = int64_t(blockIdx.y); gi < int64_t(groups); gi += int64_t(gridDim.y)) {
        const int * rec = dmap + gi * tqllm_cuda::kDedupStride;
        const int e = rec[0];
        if (e < 0 || e >= max_experts) continue;
        const int nc = min(rec[1], tqllm_cuda::kDedupCols);
        if (nc <= 0) continue;
        const int * in_rows = rec + 2;
        const int * out_rows = in_rows + tqllm_cuda::kDedupCols;
        const size_t row_idx = size_t(e) * size_t(rows) + size_t(row);
        const uint8_t * wrg = wg + row_idx * w_rb;
        const uint8_t * arg = auxg + row_idx * a_rb;
        const uint8_t * wru = wu + row_idx * w_rb;
        const uint8_t * aru = auxu + row_idx * a_rb;
        if (nc == 1) {
            if (in_rows[0] < 0 || out_rows[0] < 0) continue;
            float ag = 0.0f, au = 0.0f;
            dot_row_pair_subwave<Fmt, kW>(wrg, arg, wru, aru, x + size_t(in_rows[0]) * size_t(k), nb, lane, ag, au);
            if (lane == 0) ax[size_t(out_rows[0]) * size_t(rows) + size_t(row)] = swiglu_bf16_to_h(ag, au);
            continue;
        }
        if (nc == 2) {
            const bool ok0 = (in_rows[0] >= 0 && out_rows[0] >= 0);
            const bool ok1 = (in_rows[1] >= 0 && out_rows[1] >= 0);
            if (!ok0 && !ok1) continue;
            const __half * x0 = x + (ok0 ? size_t(in_rows[0]) * size_t(k) : 0u);
            const __half * x1 = x + (ok1 ? size_t(in_rows[1]) * size_t(k) : 0u);
            float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
            for (int b = lane; b < nb; b += kW) {
                const size_t col = size_t(b) << 5;
                f16x2 wh0[8], wh1[8];
                float s0 = 0.0f, s1 = 0.0f, m0 = 0.0f;
                decode_block32<Fmt, true>(wrg, arg, b, wh0, wh1, s0, s1, m0);
                if (ok0) ag0 = dot32_unpacked_acc<Fmt, true>(wh0, wh1, s0, s1, m0, x0 + col, ag0);
                if (ok1) ag1 = dot32_unpacked_acc<Fmt, true>(wh0, wh1, s0, s1, m0, x1 + col, ag1);
                decode_block32<Fmt, true>(wru, aru, b, wh0, wh1, s0, s1, m0);
                if (ok0) au0 = dot32_unpacked_acc<Fmt, true>(wh0, wh1, s0, s1, m0, x0 + col, au0);
                if (ok1) au1 = dot32_unpacked_acc<Fmt, true>(wh0, wh1, s0, s1, m0, x1 + col, au1);
            }
            if (ok0) {
                ag0 = subwave_sum<kW>(ag0);
                au0 = subwave_sum<kW>(au0);
                if (lane == 0) ax[size_t(out_rows[0]) * size_t(rows) + size_t(row)] = swiglu_bf16_to_h(ag0, au0);
            }
            if (ok1) {
                ag1 = subwave_sum<kW>(ag1);
                au1 = subwave_sum<kW>(au1);
                if (lane == 0) ax[size_t(out_rows[1]) * size_t(rows) + size_t(row)] = swiglu_bf16_to_h(ag1, au1);
            }
            continue;
        }
#pragma unroll 1
        for (int c = 0; c < nc; ++c) {
            s_acc[0][c][threadIdx.x] = 0.0f;
            s_acc[1][c][threadIdx.x] = 0.0f;
        }
        for (int b = lane; b < nb; b += kW) {
            accum_dedup_lds_block<Fmt>(wrg, arg, b, x, k, in_rows, out_rows, nc, s_acc[0]);
            accum_dedup_lds_block<Fmt>(wru, aru, b, x, k, in_rows, out_rows, nc, s_acc[1]);
        }
#pragma unroll 1
        for (int c = 0; c < nc; ++c) {
            if (in_rows[c] < 0 || out_rows[c] < 0) continue;
            const float gv = subwave_sum<kW>(s_acc[0][c][threadIdx.x]);
            const float uv = subwave_sum<kW>(s_acc[1][c][threadIdx.x]);
            if (lane == 0) ax[size_t(out_rows[c]) * size_t(rows) + size_t(row)] = swiglu_bf16_to_h(gv, uv);
        }
    }
}

template <class LaunchFn>
inline void dispatch_subwave(const char * name, int rows, int k, unsigned gy, unsigned gz, LaunchFn && fn) {
    const int nb = k >> 5;
    if (nb <= 24) {
        fn.template operator()<8>(dim3(pad_grid_x((uint64_t(rows) + 15u) / 16u, name), gy, gz));
    } else if (nb <= 64) {
        fn.template operator()<16>(dim3(pad_grid_x((uint64_t(rows) + 7u) / 8u, name), gy, gz));
    } else {
        fn.template operator()<32>(dim3(pad_grid_x((uint64_t(rows) + 3u) / 4u, name), gy, gz));
    }
}

inline void validate_ptr_alignment(const char * name, const void * wa, const void * auxa,
                                   const void * wb, const void * auxb, const __half * x, bool pair) {
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(wa) | reinterpret_cast<uintptr_t>(x) |
                                 (pair ? reinterpret_cast<uintptr_t>(wb) : 0u);
    if ((align_mask & 15u) != 0u)
        throw std::invalid_argument(std::string(name) + ": w and x must be 16-byte aligned");
    const uintptr_t aux_mask = reinterpret_cast<uintptr_t>(auxa) |
                               (pair ? reinterpret_cast<uintptr_t>(auxb) : 0u);
    if ((aux_mask & 1u) != 0u)
        throw std::invalid_argument(std::string(name) + ": aux must be 2-byte aligned");
}

template <KqFmt Fmt>
inline void validate_matvec_args(const char * name, const void * wa, const void * auxa,
                                 const void * wb, const void * auxb, const __half * x,
                                 const void * ya, const void * yb, bool pair, bool need_yb,
                                 int rows, int k, int max_experts, const int * idx_ptr) {
    tqllm::require_bf16(name);
    if (!wa || !auxa || !x || !ya || !idx_ptr || (pair && (!wb || !auxb)) || (need_yb && !yb) ||
        rows <= 0 || k <= 0 || (k % kq_col_align<Fmt>()) != 0 || max_experts <= 0) {
        throw std::invalid_argument(std::string(name) + ": invalid shape");
    }
    validate_ptr_alignment(name, wa, auxa, wb, auxb, x, pair);
}

inline unsigned checked_ntopk_gy(const char * name, int n, int topk) {
    if (n <= 0 || topk <= 0) throw std::invalid_argument(std::string(name) + ": invalid n or topk");
    if (int64_t(n) * topk > 65535) throw std::invalid_argument(std::string(name) + ": n * topk exceeds grid limit");
    return unsigned(n * topk);
}

inline unsigned checked_dedup_gy(const char * name, int groups) {
    if (groups <= 0) throw std::invalid_argument(std::string(name) + ": invalid groups");
    return unsigned(groups < tqllm_cuda::kDedupGridGroups ? groups : tqllm_cuda::kDedupGridGroups);
}

// Native wave32 WMMA FP16 grouped K-quant / IQ4 GEMM:
//   - Tile: BM = 128 output rows x BN = 64 token assignments (32 for gate+up) x BK = 32, 256 threads (8 waves).
//   - Exact integer weight codes (0..15, 0..31, -32..31, [-127..113]) unpack bit-exactly into FP16 LDS `sW[128][40]`
//     (0% bank conflicts on WMMA loads), preserving full FP32 scale/min precision without FP16 overflow/underflow.
//   - For K4/K5, `load_x_tile_to_lds` computes per-token 32-element activation sums `sXsum[BN]` in-register with a
//     4-lane shuffle reduction during the single sX global load (zero extra global reads or barriers).
constexpr int kKqGm = 128;
constexpr int kKqGn = 64;
constexpr int kKqGk = 32;
constexpr int kKqWmmaStride = kKqGk + 8;  // 40 halfs = 80 B (16B aligned, 0% bank conflicts on WMMA loads)
constexpr int kKqColGroups = kKqGn / 16;  // 4 x 16-col WMMA tiles
constexpr int kKqGuGn = 32;               // 2 x 16-col WMMA tiles for fused gate+up (0 spills on RDNA3/RDNA4)
constexpr int kKqGuColGroups = kKqGuGn / 16;

struct KqPackedTileBatch {
    static_assert(kKqGn == 64, "KqPackedTileBatch assumes 64-column tiles");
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
__device__ __forceinline__ uint16_t pack_kq_gemm_out(float acc, float clamp_scale) {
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

template <KqFmt Fmt, int kScPlanes>
__device__ __forceinline__ void load_kq_tile_to_lds(
    const uint8_t * __restrict__ w_row, const uint8_t * __restrict__ aux_row,
    bool row_ok, int b, int w_r, int w_h,
    uint16_t (&sW)[kKqGm][kKqWmmaStride], float (&sS)[kScPlanes][kKqGm]
) {
    uint4 o0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 o1 = make_uint4(0u, 0u, 0u, 0u);
    if (row_ok) {
        f16x2 wh[8];
        decode_half16<Fmt>(w_row, b, w_h, wh);
        o0 = make_uint4(__builtin_bit_cast(uint32_t, wh[0]), __builtin_bit_cast(uint32_t, wh[1]),
                        __builtin_bit_cast(uint32_t, wh[2]), __builtin_bit_cast(uint32_t, wh[3]));
        o1 = make_uint4(__builtin_bit_cast(uint32_t, wh[4]), __builtin_bit_cast(uint32_t, wh[5]),
                        __builtin_bit_cast(uint32_t, wh[6]), __builtin_bit_cast(uint32_t, wh[7]));
    }
    *reinterpret_cast<uint4 *>(&sW[w_r][(w_h << 4) + 0]) = o0;
    *reinterpret_cast<uint4 *>(&sW[w_r][(w_h << 4) + 8]) = o1;
    if (w_h == 0) {
        float s0 = 0.0f, s1 = 0.0f, m0 = 0.0f;
        if (row_ok) decode_scales<Fmt>(aux_row, b, s0, s1, m0);
        sS[0][w_r] = s0;
        if constexpr (kScPlanes == 2) {
            sS[1][w_r] = kq_has_min<Fmt>() ? m0 : s1;
        }
    }
}

template <int kGn, bool kNeedXSum>
__device__ __forceinline__ void load_x_tile_to_lds(
    const uint16_t * __restrict__ x_row, bool x_ok, int b, int x_c, int x_q, int active_cols,
    uint16_t (&sX)[kGn][kKqWmmaStride], float * sXsum
) {
    // active_cols is a multiple of 16 (and 8 columns live in each wave32), so x_c < active_cols is wave32-uniform.
    if (x_c < active_cols) {
        const uint4 xv = x_ok
            ? *reinterpret_cast<const uint4 *>(x_row + (size_t(b) << 5) + size_t(x_q << 3))
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4 *>(&sX[x_c][x_q << 3]) = xv;
        if constexpr (kNeedXSum) {
            const f16x2 xh[4] = {
                __builtin_bit_cast(f16x2, xv.x), __builtin_bit_cast(f16x2, xv.y),
                __builtin_bit_cast(f16x2, xv.z), __builtin_bit_cast(f16x2, xv.w),
            };
            const f16x2 ones = {static_cast<_Float16>(1.0f), static_cast<_Float16>(1.0f)};
            float ps = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) ps = fdot2_h2(ones, xh[j], ps);
            const uint32_t m4 = 0x0Fu << ((int(threadIdx.x) & 31) & ~3);
            ps += shfl_xor(m4, ps, 1, 4);
            ps += shfl_xor(m4, ps, 2, 4);
            if (x_q == 0) sXsum[x_c] = ps;
        }
    }
}

template <KqFmt Fmt, int kGn, int kScPlanes>
__device__ __forceinline__ void wmma_kq_block_acc(
    const uint16_t (&sW)[kKqGm][kKqWmmaStride],
    const uint16_t (&sX)[kGn][kKqWmmaStride],
    const float (&sS)[kScPlanes][kKqGm],
    const float * sXsum,
    int r_warp, int r_lane, uint32_t lane, int tile_cnt,
    wmma::F32Acc (&acc)[kGn / 16]
) {
    const wmma::F16Frag fw0 = wmma::load_f16_frag_row(&sW[r_warp + r_lane][0], lane);
    const wmma::F16Frag fw1 = wmma::load_f16_frag_row(&sW[r_warp + r_lane][16], lane);
    const float sc0 = sS[0][r_warp + r_lane];
    float sc1 = 0.0f;
    if constexpr (kScPlanes == 2) sc1 = sS[1][r_warp + r_lane];
#pragma unroll
    for (int ni = 0; ni < kGn / 16; ++ni) {
        if (ni * 16 >= tile_cnt) break;
        const wmma::F16Frag fx0 = wmma::load_f16_frag_row(&sX[ni * 16 + r_lane][0], lane);
        const wmma::F16Frag fx1 = wmma::load_f16_frag_row(&sX[ni * 16 + r_lane][16], lane);
        if constexpr (kq_has_two_scales<Fmt>()) {
            const wmma::F32Acc b0 = wmma::mma_f16(fx0, fw0, wmma::zero_f32());
            const wmma::F32Acc b1 = wmma::mma_f16(fx1, fw1, wmma::zero_f32());
#pragma unroll
            for (int i = 0; i < wmma::kAccRegs; ++i) acc[ni][i] = fmaf(b1[i], sc1, fmaf(b0[i], sc0, acc[ni][i]));
        } else {
            wmma::F32Acc bdot = wmma::mma_f16(fx0, fw0, wmma::zero_f32());
            bdot = wmma::mma_f16(fx1, fw1, bdot);
#pragma unroll
            for (int i = 0; i < wmma::kAccRegs; ++i) {
                if constexpr (kq_has_min<Fmt>()) {
                    const int col = ni * 16 + wmma::out_a_idx(lane, i);
                    const float xs = sXsum[col];
                    if (__builtin_expect(isfinite(xs), 1)) {
                        acc[ni][i] = fmaf(-sc1, xs, fmaf(bdot[i], sc0, acc[ni][i]));
                    } else {
                        float u = acc[ni][i];
                        const uint16_t * wr_s = &sW[r_warp + r_lane][0];
                        const uint16_t * xr_s = &sX[col][0];
#pragma unroll 1
                        for (int kk = 0; kk < 32; ++kk) {
                            const float wq = float(__builtin_bit_cast(_Float16, wr_s[kk]));
                            const float xv = float(__builtin_bit_cast(_Float16, xr_s[kk]));
                            u = fmaf(fmaf(sc0, wq, -sc1), xv, u);
                        }
                        acc[ni][i] = u;
                    }
                } else {
                    acc[ni][i] = fmaf(bdot[i], sc0, acc[ni][i]);
                }
            }
        }
    }
}

template <KqFmt Fmt, bool FUSED_ACT>
__device__ __forceinline__ void kq_gemm_run_tile(
    const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
    const __half * __restrict__ x, uint16_t * __restrict__ y16,
    int rows, int k, const int * __restrict__ groups, int capacity,
    int topk, bool per_expert, int r0, int e, int j0, int tile_cnt, float clamp_scale
) {
    constexpr int kScPlanes = (kq_has_min<Fmt>() || kq_has_two_scales<Fmt>()) ? 2 : 1;
    constexpr bool kNeedXSum = kq_has_min<Fmt>();
    alignas(16) __shared__ uint16_t sW[kKqGm][kKqWmmaStride];
    alignas(16) __shared__ uint16_t sX[kKqGn][kKqWmmaStride];
    alignas(16) __shared__ float sS[kScPlanes][kKqGm];
    alignas(16) __shared__ float sXsum[kNeedXSum ? kKqGn : 1];
    __shared__ int sArow[kKqGn];
    __shared__ int sXrow[kKqGn];

    const int tid = int(threadIdx.x);
    if (tid < kKqGn) {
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

    wmma::F32Acc acc[kKqColGroups];
#pragma unroll
    for (int ni = 0; ni < kKqColGroups; ++ni) acc[ni] = wmma::zero_f32();

    const int nb = k >> 5;
    const size_t w_rb = kq_row_bytes<Fmt>(k);
    const size_t a_rb = kq_aux_row_bytes<Fmt>(k);
    const size_t exp_row_base = size_t(e) * size_t(rows);
    const int w_r = tid >> 1;
    const int w_h = tid & 1;
    const int x_c = tid >> 2;
    const int x_q = tid & 3;
    const int gr = r0 + w_r;
    const bool row_ok = gr < rows;
    const size_t row_idx = exp_row_base + size_t(gr);
    // Keep row pointers in addrspace(1) (no nullptr ternary -> global_load, zero flat_load).
    const uint8_t * w_row = w + (row_ok ? row_idx * w_rb : 0u);
    const uint8_t * aux_row = aux + (row_ok ? row_idx * a_rb : 0u);
    const int xr = sXrow[x_c];
    const bool x_ok = xr >= 0;
    const uint16_t * x_row = reinterpret_cast<const uint16_t *>(x) + (x_ok ? size_t(xr) * size_t(k) : 0u);
    const int active_cols = (tile_cnt + 15) & ~15;

    for (int b = 0; b < nb; ++b) {
        load_kq_tile_to_lds<Fmt, kScPlanes>(w_row, aux_row, row_ok, b, w_r, w_h, sW, sS);
        load_x_tile_to_lds<kKqGn, kNeedXSum>(x_row, x_ok, b, x_c, x_q, active_cols, sX, sXsum);
        __syncthreads();
        wmma_kq_block_acc<Fmt, kKqGn, kScPlanes>(sW, sX, sS, sXsum, r_warp, r_lane, lane, tile_cnt, acc);
        if (b + 1 < nb) __syncthreads();
    }

    const int row = r0 + r_warp + r_lane;
    if (row < rows) {
#pragma unroll
        for (int ni = 0; ni < kKqColGroups; ++ni) {
            if (ni * 16 >= tile_cnt) break;
#pragma unroll
            for (int i = 0; i < wmma::kAccRegs; ++i) {
                const int col = ni * 16 + wmma::out_a_idx(lane, i);
                if (col < tile_cnt) {
                    const int a = sArow[col];
                    if (a >= 0) {
                        y16[size_t(a) * size_t(rows) + size_t(row)] =
                            pack_kq_gemm_out<FUSED_ACT>(acc[ni][i], clamp_scale);
                    }
                }
            }
        }
    }
}

template <KqFmt Fmt>
__global__ void __launch_bounds__(256) kq_expert_gemm_gateup_k(
    const uint8_t * __restrict__ wg, const uint8_t * __restrict__ auxg,
    const uint8_t * __restrict__ wu, const uint8_t * __restrict__ auxu,
    const __half * __restrict__ x, __half * __restrict__ y_h,
    int rows, int k, const int * __restrict__ counts, const int * __restrict__ groups,
    int capacity, int tiles, int64_t total_y, int topk
) {
    const int r0 = int(blockIdx.x) * kKqGm;
    if (r0 >= rows) return;

    constexpr int kScPlanes = (kq_has_min<Fmt>() || kq_has_two_scales<Fmt>()) ? 2 : 1;
    constexpr bool kNeedXSum = kq_has_min<Fmt>();
    alignas(16) __shared__ uint16_t sW[kKqGm][kKqWmmaStride];
    alignas(16) __shared__ uint16_t sX[kKqGuGn][kKqWmmaStride];
    alignas(16) __shared__ float sS[kScPlanes][kKqGm];
    alignas(16) __shared__ float sXsum[kNeedXSum ? kKqGuGn : 1];
    __shared__ int sArow[kKqGuGn];
    __shared__ int sXrow[kKqGuGn];

    const int tid = int(threadIdx.x);
    const uint32_t warp = uint32_t(tid) >> 5;
    const uint32_t lane = uint32_t(tid) & 31u;
    const int r_warp = int(warp) * 16;
    const int r_lane = wmma::out_b_idx(lane);
    const int nb = k >> 5;
    const size_t w_rb = kq_row_bytes<Fmt>(k);
    const size_t a_rb = kq_aux_row_bytes<Fmt>(k);
    const int w_r = tid >> 1;
    const int w_h = tid & 1;
    const int x_c = tid >> 2;
    const int x_q = tid & 3;
    const int gr = r0 + w_r;
    const bool row_ok = gr < rows;

    for (int64_t y_idx = int64_t(blockIdx.y); y_idx < total_y; y_idx += int64_t(gridDim.y)) {
        const int e = int(y_idx / tiles);
        const int j0 = int(y_idx % tiles) * kKqGuGn;
        const int cnt = min(counts[e], capacity);
        if (cnt <= j0) continue;
        const int tile_cnt = min(kKqGuGn, cnt - j0);

        if (tid < kKqGuGn) {
            int a = -1;
            if (tid < tile_cnt) a = groups[int64_t(e) * int64_t(capacity) + int64_t(j0 + tid)];
            sArow[tid] = a;
            sXrow[tid] = (a >= 0) ? (a / topk) : -1;
        }
        __syncthreads();

        wmma::F32Acc acc_g[kKqGuColGroups], acc_u[kKqGuColGroups];
#pragma unroll
        for (int ni = 0; ni < kKqGuColGroups; ++ni) {
            acc_g[ni] = wmma::zero_f32();
            acc_u[ni] = wmma::zero_f32();
        }

        const size_t row_idx = size_t(e) * size_t(rows) + size_t(gr);
        const size_t w_off = row_ok ? row_idx * w_rb : 0u;
        const size_t a_off = row_ok ? row_idx * a_rb : 0u;
        const uint8_t * wg_row = wg + w_off;
        const uint8_t * auxg_row = auxg + a_off;
        const uint8_t * wu_row = wu + w_off;
        const uint8_t * auxu_row = auxu + a_off;
        const int active_cols = (tile_cnt + 15) & ~15;
        const int xr = (x_c < kKqGuGn) ? sXrow[x_c] : -1;
        const bool x_ok = xr >= 0;
        const uint16_t * x_row = reinterpret_cast<const uint16_t *>(x) + (x_ok ? size_t(xr) * size_t(k) : 0u);

        for (int b = 0; b < nb; ++b) {
            load_kq_tile_to_lds<Fmt, kScPlanes>(wg_row, auxg_row, row_ok, b, w_r, w_h, sW, sS);
            load_x_tile_to_lds<kKqGuGn, kNeedXSum>(x_row, x_ok, b, x_c, x_q, active_cols, sX, sXsum);
            __syncthreads();
            wmma_kq_block_acc<Fmt, kKqGuGn, kScPlanes>(sW, sX, sS, sXsum, r_warp, r_lane, lane, tile_cnt, acc_g);
            __syncthreads();

            load_kq_tile_to_lds<Fmt, kScPlanes>(wu_row, auxu_row, row_ok, b, w_r, w_h, sW, sS);
            __syncthreads();
            wmma_kq_block_acc<Fmt, kKqGuGn, kScPlanes>(sW, sX, sS, sXsum, r_warp, r_lane, lane, tile_cnt, acc_u);
            if (b + 1 < nb) __syncthreads();
        }

        const int row = r0 + r_warp + r_lane;
        if (row < rows) {
#pragma unroll
            for (int ni = 0; ni < kKqGuColGroups; ++ni) {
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

template <KqFmt Fmt, bool FUSED_ACT>
__global__ void __launch_bounds__(256) kq_expert_gemm_k(
    const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
    const __half * __restrict__ x, uint16_t * __restrict__ y16,
    int rows, int k, const int * __restrict__ counts, const int * __restrict__ groups,
    int capacity, int tiles, int64_t total_y, int topk, bool per_expert, float clamp_scale
) {
    const int r0 = int(blockIdx.x) * kKqGm;
    if (r0 >= rows) return;
    for (int64_t y_idx = int64_t(blockIdx.y); y_idx < total_y; y_idx += int64_t(gridDim.y)) {
        const int e = int(y_idx / tiles);
        const int j0 = int(y_idx % tiles) * kKqGn;
        const int cnt = min(counts[e], capacity);
        if (cnt <= j0) continue;
        const int tile_cnt = min(kKqGn, cnt - j0);
        kq_gemm_run_tile<Fmt, FUSED_ACT>(w, aux, x, y16, rows, k, groups, capacity,
                                         topk, per_expert, r0, e, j0, tile_cnt, clamp_scale);
        __syncthreads();
    }
}

template <KqFmt Fmt, bool FUSED_ACT>
__global__ void __launch_bounds__(256) kq_expert_gemm_batched_k(
    const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
    const __half * __restrict__ x, uint16_t * __restrict__ y16,
    int rows, int k, const int * __restrict__ groups, int capacity,
    int topk, bool per_expert, float clamp_scale, KqPackedTileBatch batch
) {
    const int r0 = int(blockIdx.x) * kKqGm;
    if (r0 >= rows) return;
    int e = 0, j0 = 0, tile_cnt = 0;
    KqPackedTileBatch::unpack(batch.tiles[blockIdx.y], e, j0, tile_cnt);
    kq_gemm_run_tile<Fmt, FUSED_ACT>(w, aux, x, y16, rows, k, groups, capacity,
                                     topk, per_expert, r0, e, j0, tile_cnt, clamp_scale);
}

template <KqFmt Fmt>
inline unsigned validate_gemm_args(const char * name, const void * wa, const void * auxa,
                                   const void * wb, const void * auxb, bool pair,
                                   const __half * x, const void * y,
                                   const int * counts, const int * host_counts, const int * groups,
                                   int rows, int k, int capacity, int experts, int topk) {
    tqllm::require_bf16(name);
    if (experts < 0 || capacity < 0)
        throw std::invalid_argument(std::string(name) + ": negative experts or capacity");
    if (experts == 0 || capacity == 0) return 0u;
    if (!wa || !auxa || (pair && (!wb || !auxb)) || !x || !y || (!counts && !host_counts) || !groups ||
        rows <= 0 || k <= 0 || (k % kq_col_align<Fmt>()) != 0 || topk <= 0) {
        throw std::invalid_argument(std::string(name) + ": invalid shape");
    }
    validate_ptr_alignment(name, wa, auxa, wb, auxb, x, pair);
    const unsigned gx = unsigned((int64_t(rows) + kKqGm - 1) / kKqGm);
    if (uint64_t(gx) * 256u > uint64_t(std::numeric_limits<uint32_t>::max()))
        throw std::invalid_argument(std::string(name) + ": launch grid.x * block.x overflows uint32");
    return gx;
}

template <KqFmt Fmt>
inline void launch_expert_matvec(const char * name, const void * wa, const void * auxa,
                                 const void * wb, const void * auxb, const __half * x,
                                 __nv_bfloat16 * ya, __nv_bfloat16 * yb, bool pair,
                                 int rows, int k, int max_experts, const int * ids,
                                 int n, int topk, bool per_expert_input, cudaStream_t s) {
    validate_matvec_args<Fmt>(name, wa, auxa, wb, auxb, x, ya, yb, pair, pair, rows, k, max_experts, ids);
    const unsigned gy = checked_ntopk_gy(name, n, topk);
    dispatch_subwave(name, rows, k, gy, pair ? 2u : 1u, [&]<int kW>(dim3 grid) {
        kq_expert_matvec_k<Fmt, kW><<<grid, 128, 0, s>>>(
            static_cast<const uint8_t *>(wa), static_cast<const uint8_t *>(auxa),
            static_cast<const uint8_t *>(wb), static_cast<const uint8_t *>(auxb),
            x, ya, yb, rows, k, max_experts, ids, topk, per_expert_input);
    });
    check_launch(name);
}

template <KqFmt Fmt>
inline void launch_expert_matvec_dedup(const char * name, const void * wa, const void * auxa,
                                       const void * wb, const void * auxb, const __half * x,
                                       __nv_bfloat16 * ya, __nv_bfloat16 * yb, bool pair,
                                       int rows, int k, int max_experts, const int * dmap,
                                       int groups, cudaStream_t s) {
    validate_matvec_args<Fmt>(name, wa, auxa, wb, auxb, x, ya, yb, pair, pair, rows, k, max_experts, dmap);
    const unsigned gy = checked_dedup_gy(name, groups);
    dispatch_subwave(name, rows, k, gy, pair ? 2u : 1u, [&]<int kW>(dim3 grid) {
        kq_expert_matvec_dedup_k<Fmt, kW><<<grid, 128, 0, s>>>(
            static_cast<const uint8_t *>(wa), static_cast<const uint8_t *>(auxa),
            static_cast<const uint8_t *>(wb), static_cast<const uint8_t *>(auxb),
            x, ya, yb, rows, k, max_experts, dmap, groups);
    });
    check_launch(name);
}

template <KqFmt Fmt, bool FUSED_ACT>
inline void launch_expert_gemm(const char * name, const void * w, const void * aux, const __half * x,
                               uint16_t * y16, int rows, int k, const int * counts, const int * host_counts,
                               const int * groups, int capacity, int experts, int topk,
                               bool per_expert_input, float clamp_scale, cudaStream_t s) {
    const unsigned gx = validate_gemm_args<Fmt>(name, w, aux, nullptr, nullptr, false, x, y16,
                                                counts, host_counts, groups, rows, k, capacity, experts, topk);
    if (gx == 0u) return;
    const bool use_packed_host = (host_counts != nullptr) &&
                                 (experts <= KqPackedTileBatch::kMaxExperts) &&
                                 (capacity <= KqPackedTileBatch::kMaxCapacity);
    if (!use_packed_host) {
        if (!counts)
            throw std::invalid_argument(std::string(name) + ": host_counts range exceeds packed batch limits");
        const int tiles = int((int64_t(capacity) + kKqGn - 1) / kKqGn);
        const int64_t total_y = int64_t(experts) * int64_t(tiles);
        const unsigned gy = unsigned(total_y < 65535 ? total_y : 65535);
        kq_expert_gemm_k<Fmt, FUSED_ACT><<<dim3(gx, gy, 1u), 256, 0, s>>>(
            static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(aux),
            x, y16, rows, k, counts, groups, capacity, tiles, total_y, topk, per_expert_input, clamp_scale);
        check_launch(name);
        return;
    }
    KqPackedTileBatch batch{};
    int nb_tiles = 0;
    auto flush = [&]() {
        if (nb_tiles <= 0) return;
        kq_expert_gemm_batched_k<Fmt, FUSED_ACT><<<dim3(gx, unsigned(nb_tiles), 1u), 256, 0, s>>>(
            static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(aux),
            x, y16, rows, k, groups, capacity, topk, per_expert_input, clamp_scale, batch);
        check_launch(name);
        nb_tiles = 0;
    };
    for (int e = 0; e < experts; ++e) {
        const int cnt = std::min(host_counts[e], capacity);
        for (int64_t j0 = 0; j0 < int64_t(cnt); j0 += kKqGn) {
            const int tc = int(std::min<int64_t>(kKqGn, int64_t(cnt) - j0));
            batch.tiles[nb_tiles++] = KqPackedTileBatch::pack(e, int(j0), tc);
            if (nb_tiles == KqPackedTileBatch::kMax) flush();
        }
    }
    flush();
}

}  // namespace tqllm_hip::kquant::detail

namespace tqllm_hip::kquant {

template <KqFmt Fmt>
void expert_matvec(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                   int rows, int k, int max_experts, const int * ids, int n, int topk,
                   bool per_expert_input, cudaStream_t s) {
    detail::launch_expert_matvec<Fmt>(KqOpTags<Fmt>::kExpMatvec, w, aux, nullptr, nullptr, x, y, nullptr, false,
                                      rows, k, max_experts, ids, n, topk, per_expert_input, s);
}

template <KqFmt Fmt>
void expert_matvec2(const void * wa, const void * auxa, const void * wb, const void * auxb,
                    const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                    int rows, int k, int max_experts, const int * ids, int n, int topk, cudaStream_t s) {
    detail::launch_expert_matvec<Fmt>(KqOpTags<Fmt>::kExpMatvec2, wa, auxa, wb, auxb, x, ya, yb, true,
                                      rows, k, max_experts, ids, n, topk, false, s);
}

template <KqFmt Fmt>
void expert_matvec2_swiglu(const void * wg, const void * auxg, const void * wu, const void * auxu,
                           const __half * x, __half * ax,
                           int rows, int k, int max_experts, const int * ids, int n, int topk, cudaStream_t s) {
    constexpr const char * tag = KqOpTags<Fmt>::kExpMatvec2Swiglu;
    detail::validate_matvec_args<Fmt>(tag, wg, auxg, wu, auxu, x, ax, nullptr, true, false, rows, k, max_experts, ids);
    const unsigned gy = detail::checked_ntopk_gy(tag, n, topk);
    detail::dispatch_subwave(tag, rows, k, gy, 1u, [&]<int kW>(dim3 grid) {
        detail::kq_expert_matvec2_swiglu_k<Fmt, kW><<<grid, 128, 0, s>>>(
            static_cast<const uint8_t *>(wg), static_cast<const uint8_t *>(auxg),
            static_cast<const uint8_t *>(wu), static_cast<const uint8_t *>(auxu),
            x, ax, rows, k, max_experts, ids, topk);
    });
    check_launch(tag);
}

template <KqFmt Fmt>
void expert_matvec_dedup(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                         int rows, int k, int max_experts, const int * dmap, int groups, cudaStream_t s) {
    detail::launch_expert_matvec_dedup<Fmt>(KqOpTags<Fmt>::kExpDedup, w, aux, nullptr, nullptr, x, y, nullptr, false,
                                            rows, k, max_experts, dmap, groups, s);
}

template <KqFmt Fmt>
void expert_matvec_dedup2(const void * wa, const void * auxa, const void * wb, const void * auxb,
                          const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                          int rows, int k, int max_experts, const int * dmap, int groups, cudaStream_t s) {
    detail::launch_expert_matvec_dedup<Fmt>(KqOpTags<Fmt>::kExpDedup2, wa, auxa, wb, auxb, x, ya, yb, true,
                                            rows, k, max_experts, dmap, groups, s);
}

template <KqFmt Fmt>
void expert_matvec_dedup2_swiglu(const void * wg, const void * auxg, const void * wu, const void * auxu,
                                 const __half * x, __half * ax,
                                 int rows, int k, int max_experts, const int * dmap, int groups, cudaStream_t s) {
    constexpr const char * tag = KqOpTags<Fmt>::kExpDedup2Swiglu;
    detail::validate_matvec_args<Fmt>(tag, wg, auxg, wu, auxu, x, ax, nullptr, true, false, rows, k, max_experts, dmap);
    const unsigned gy = detail::checked_dedup_gy(tag, groups);
    detail::dispatch_subwave(tag, rows, k, gy, 1u, [&]<int kW>(dim3 grid) {
        detail::kq_expert_matvec_dedup2_swiglu_k<Fmt, kW><<<grid, 128, 0, s>>>(
            static_cast<const uint8_t *>(wg), static_cast<const uint8_t *>(auxg),
            static_cast<const uint8_t *>(wu), static_cast<const uint8_t *>(auxu),
            x, ax, rows, k, max_experts, dmap, groups);
    });
    check_launch(tag);
}

template <KqFmt Fmt>
void expert_gemm(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                 int rows, int k, const int * counts, const int * groups, int capacity,
                 int experts, int topk, bool per_expert_input, cudaStream_t s) {
    detail::launch_expert_gemm<Fmt, false>(KqOpTags<Fmt>::kExpGemm, w, aux, x, reinterpret_cast<uint16_t *>(y),
                                           rows, k, counts, nullptr, groups, capacity, experts, topk,
                                           per_expert_input, 0.0f, s);
}

template <KqFmt Fmt>
void expert_gemm_with_host_counts(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                                  int rows, int k, const int * counts, const int * host_counts,
                                  const int * groups, int capacity, int experts, int topk,
                                  bool per_expert_input, cudaStream_t s) {
    detail::launch_expert_gemm<Fmt, false>(KqOpTags<Fmt>::kExpGemmHost, w, aux, x, reinterpret_cast<uint16_t *>(y),
                                           rows, k, counts, host_counts, groups, capacity, experts, topk,
                                           per_expert_input, 0.0f, s);
}

template <KqFmt Fmt>
void expert_gemm_clamped_relu_sqr_h(const void * w, const void * aux, const __half * x, __half * y,
                                    int rows, int k, float clamp_scale, const int * counts,
                                    const int * host_counts, const int * groups, int capacity,
                                    int experts, int topk, bool per_expert_input, cudaStream_t s) {
    detail::launch_expert_gemm<Fmt, true>(KqOpTags<Fmt>::kExpGemmRelu, w, aux, x, reinterpret_cast<uint16_t *>(y),
                                          rows, k, counts, host_counts, groups, capacity, experts, topk,
                                          per_expert_input, clamp_scale, s);
}

template <KqFmt Fmt>
void expert_gemm_gateup(const void * wg, const void * auxg, const void * wu, const void * auxu,
                        const __half * x, __half * y, int rows, int k, const int * counts,
                        const int * groups, int capacity, int experts, int topk, cudaStream_t s) {
    constexpr const char * tag = KqOpTags<Fmt>::kExpGemmGu;
    const unsigned gx = detail::validate_gemm_args<Fmt>(tag, wg, auxg, wu, auxu, true, x, y,
                                                        counts, nullptr, groups, rows, k, capacity, experts, topk);
    if (gx == 0u) return;
    const int tiles = int((int64_t(capacity) + detail::kKqGuGn - 1) / detail::kKqGuGn);
    const int64_t total_y = int64_t(experts) * int64_t(tiles);
    const unsigned gy = unsigned(total_y < 65535 ? total_y : 65535);
    detail::kq_expert_gemm_gateup_k<Fmt><<<dim3(gx, gy, 1u), 256, 0, s>>>(
        static_cast<const uint8_t *>(wg), static_cast<const uint8_t *>(auxg),
        static_cast<const uint8_t *>(wu), static_cast<const uint8_t *>(auxu),
        x, y, rows, k, counts, groups, capacity, tiles, total_y, topk);
    check_launch(tag);
}

}  // namespace tqllm_hip::kquant

#define TQLLM_HIP_INSTANTIATE_KQUANT_EXPERTS(FMT)                                                                   \
namespace tqllm_hip::kquant {                                                                                       \
template void expert_matvec<FMT>(const void *, const void *, const __half *, __nv_bfloat16 *, int, int, int,        \
                                 const int *, int, int, bool, cudaStream_t);                                        \
template void expert_matvec2<FMT>(const void *, const void *, const void *, const void *, const __half *,           \
                                  __nv_bfloat16 *, __nv_bfloat16 *, int, int, int, const int *, int, int,           \
                                  cudaStream_t);                                                                    \
template void expert_matvec2_swiglu<FMT>(const void *, const void *, const void *, const void *, const __half *,    \
                                         __half *, int, int, int, const int *, int, int, cudaStream_t);             \
template void expert_matvec_dedup<FMT>(const void *, const void *, const __half *, __nv_bfloat16 *, int, int, int,  \
                                       const int *, int, cudaStream_t);                                             \
template void expert_matvec_dedup2<FMT>(const void *, const void *, const void *, const void *, const __half *,     \
                                        __nv_bfloat16 *, __nv_bfloat16 *, int, int, int, const int *, int,          \
                                        cudaStream_t);                                                              \
template void expert_matvec_dedup2_swiglu<FMT>(const void *, const void *, const void *, const void *,              \
                                               const __half *, __half *, int, int, int, const int *, int,           \
                                               cudaStream_t);                                                       \
template void expert_gemm<FMT>(const void *, const void *, const __half *, __nv_bfloat16 *, int, int, const int *,  \
                               const int *, int, int, int, bool, cudaStream_t);                                     \
template void expert_gemm_with_host_counts<FMT>(const void *, const void *, const __half *, __nv_bfloat16 *, int,   \
                                                int, const int *, const int *, const int *, int, int, int, bool,    \
                                                cudaStream_t);                                                      \
template void expert_gemm_clamped_relu_sqr_h<FMT>(const void *, const void *, const __half *, __half *, int, int,   \
                                                  float, const int *, const int *, const int *, int, int, int,      \
                                                  bool, cudaStream_t);                                              \
template void expert_gemm_gateup<FMT>(const void *, const void *, const void *, const void *, const __half *,       \
                                      __half *, int, int, const int *, const int *, int, int, int, cudaStream_t);   \
}
