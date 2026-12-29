#pragma once
// Volta (sm_70) kernels for Trellis formats: FNT (640 / 512 / kX) and TQT (dense + routed experts).
// Decode/matvec/dedup use a coalesced warp-per-row FP32 kernel with in-CTA Hadamard rotation so
// matvec_f32, expert_matvec, expert_matvec2, dedup, and dedup2 agree bit-for-bit.
// Prefill grouped GEMM uses 32-row x 32-col dual-chain mma.m8n8k4 FP16 Tensor Cores.
#include "trellis_common.cuh"
#include "quant_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <stdexcept>

#ifndef TQLLM_VOLTA_BODY
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800 || defined(TQLLM_VOLTA_BODIES)
#define TQLLM_VOLTA_BODY 1
#else
#define TQLLM_VOLTA_BODY 0
#endif
#endif

namespace tqllm_cuda::volta_trellis {

__device__ __forceinline__ void mma884(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

template <class C>
__device__ __forceinline__ void decode_seg_e(const uint32_t (&cr)[6], int seg, uint32_t (&E)[5]) {
    if ((seg * C::KB) & 1) {
#pragma unroll
        for (int q = 0; q < 5; ++q) E[q] = __funnelshift_r(cr[q], cr[q + 1], 16);
    } else {
#pragma unroll
        for (int q = 0; q < 5; ++q) E[q] = cr[q];
    }
}

// Unified mma884 tile step; all 32 lanes converge on the same mma.sync PC (sm_70 safe)
template <class C>
__device__ __forceinline__ void mma_tile_smem_e(float (&d)[8], const uint32_t (&E)[5],
                                                const __half * xp, float sa, float sb2) {
    float t[8] = {};
    const uint32_t * xw = reinterpret_cast<const uint32_t *>(xp);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t x0 = xp ? xw[2 * j] : 0u;
        const uint32_t x1 = xp ? xw[2 * j + 1] : 0u;
        const uint32_t a0 = fntk::seg_pair<C>(E, 2 * j);
        const uint32_t a1 = fntk::seg_pair<C>(E, 2 * j + 1);
        mma884(t, a0, a1, x0, x1);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) d[e] = fmaf(t[e], (e >> 1) & 1 ? sb2 : sa, d[e]);
}

// Pre-rotation kernels for Basis::Plain (fallback when rotated columns exceed 48 KB shared memory)
template <bool MIX>
__global__ void rot128_matvec_k(const __half * __restrict__ x, __half * __restrict__ xr, int cols) {
#if TQLLM_VOLTA_BODY
    const int lane = int(threadIdx.x) & 31;
    const int q = int(blockIdx.x) * 8 + int(threadIdx.x) / 32;
    const int row = int(blockIdx.y);
    if constexpr (MIX) {
        if (q < cols / 640)
            fntk::stage_group_mix(x + int64_t(row) * cols + q * 640, xr + int64_t(row) * cols + q * 640, lane);
    } else {
        if (q < cols / 128)
            fntk::stage_block(x + int64_t(row) * cols + q * 128, xr + int64_t(row) * cols + q * 128, lane);
    }
#endif
}

template <int D = 0>
__global__ void rot128_rows_k(const __half * __restrict__ x, __half * __restrict__ xr, int rows, int cols) {
#if TQLLM_VOLTA_BODY
    const int lane = int(threadIdx.x) & 31;
    const int q = int(blockIdx.x) * 8 + int(threadIdx.x) / 32;
    if (q >= cols / 128) return;
    for (int row = int(blockIdx.y); row < rows; row += int(gridDim.y))
        fntk::stage_block(x + int64_t(row) * cols + q * 128, xr + int64_t(row) * cols + q * 128, lane);
#endif
}

inline void rot128_rows(const __half * x, __half * xr, int rows, int cols, cudaStream_t s) {
    if (rows <= 0) return;
    const int blocks = cols / 128;
    rot128_rows_k<><<<dim3(unsigned((blocks + 7) / 8), unsigned(std::min(rows, 65535))), 256, 0, s>>>(x, xr, rows, cols);
}

template <bool MIX>
__global__ void rot128_dedup_k(const __half * __restrict__ x, __half * __restrict__ xr,
                               const int * __restrict__ dmap, int cols) {
#if TQLLM_VOLTA_BODY
    const int g = int(blockIdx.y);
    const int * d = dmap + int64_t(g) * kDedupStride;
    const int e = __ldg(d);
    if (e < 0) return;
    const int nc = __ldg(d + 1);
    const int lane = int(threadIdx.x) & 31;
    const int q = int(blockIdx.x) * 8 + int(threadIdx.x) / 32;
    if constexpr (MIX) {
        if (q >= cols / 640) return;
        for (int c = 0; c < nc; ++c) {
            const int in_row = __ldg(d + 2 + c);
            if (in_row >= 0)
                fntk::stage_group_mix(x + int64_t(in_row) * cols + q * 640,
                                      xr + (int64_t(g) * kDedupCols + c) * cols + q * 640, lane);
        }
    } else {
        if (q >= cols / 128) return;
        for (int c = 0; c < nc; ++c) {
            const int in_row = __ldg(d + 2 + c);
            if (in_row >= 0)
                fntk::stage_block(x + int64_t(in_row) * cols + q * 128,
                                  xr + (int64_t(g) * kDedupCols + c) * cols + q * 128, lane);
        }
    }
#endif
}

// Fast single-col pre-rotated routed gate+up matvec with fused BF16-rounded SwiGLU epilogue (bit-identical to mv1 + fn_swiglu_bf16_h).
template <class C>
__device__ __forceinline__ void ex_simt_mv1_swiglu_row(
    const uint32_t * __restrict__ wa, const __half * __restrict__ sca,
    const uint32_t * __restrict__ wb, const __half * __restrict__ scb, int64_t erow0, int r, int g, int lane,
    const __half * __restrict__ xr, __half * __restrict__ yh, int cols, int ldy, int topk) {
    constexpr int NW = 2 * C::KB;
    constexpr bool H2 = (C::NB >= 4 && C::KB >= 5);
    const int ng = cols / C::G, nb128 = cols / 128;
    const int wo = 2 * lane * C::KB, wi = wo >> 5, wsh = wo & 31, wj = wi + 1 == NW ? 0 : wi + 1;
    const int64_t srow = erow0 + r;
    const uint32_t * wra = wa + srow * nb128 * NW, * wrb = wb + srow * nb128 * NW;
    const __half * sca_r = sca + srow * ng, * scb_r = scb + srow * ng;
    const __half * xp = xr + int64_t(topk == 8 ? (g >> 3) : (g / topk)) * cols;
    float acc_a = 0.f, acc_b = 0.f;
    for (int gi = 0; gi < ng; ++gi) {
        const float sa = __half2float(__ldg(sca_r + gi)), sb = __half2float(__ldg(scb_r + gi));
        if constexpr (H2) {
            __half2 h2a = __float2half2_rn(0.f), h2b = __float2half2_rn(0.f);
#pragma unroll
            for (int b = 0; b < C::NB; ++b) {
                const int64_t boff = (int64_t(gi) * C::NB + b) * NW;
                const __half2 * xh = reinterpret_cast<const __half2 *>(xp + (gi * C::NB + b) * 128 + 4 * lane);
                const __half2 p0 = __ldg(xh), p1 = __ldg(xh + 1);
                const uint32_t va = __funnelshift_r(__ldg(wra + boff + wi), __ldg(wra + boff + wj), wsh);
                const uint32_t c0a = C::dec(va), c1a = C::dec(va >> C::KB);
                h2a = __hfma2(*reinterpret_cast<const __half2 *>(&c0a), p0, h2a);
                h2a = __hfma2(*reinterpret_cast<const __half2 *>(&c1a), p1, h2a);
                const uint32_t vb = __funnelshift_r(__ldg(wrb + boff + wi), __ldg(wrb + boff + wj), wsh);
                const uint32_t c0b = C::dec(vb), c1b = C::dec(vb >> C::KB);
                h2b = __hfma2(*reinterpret_cast<const __half2 *>(&c0b), p0, h2b);
                h2b = __hfma2(*reinterpret_cast<const __half2 *>(&c1b), p1, h2b);
            }
            const float2 ta = __half22float2(h2a), tb = __half22float2(h2b);
            acc_a = fmaf(sa, ta.x + ta.y, acc_a);
            acc_b = fmaf(sb, tb.x + tb.y, acc_b);
        } else {
            float gda = 0.f, gdb = 0.f;
#pragma unroll
            for (int b = 0; b < C::NB; ++b) {
                const int64_t boff = (int64_t(gi) * C::NB + b) * NW;
                const __half2 * xh = reinterpret_cast<const __half2 *>(xp + (gi * C::NB + b) * 128 + 4 * lane);
                const float2 p0 = __half22float2(__ldg(xh)), p1 = __half22float2(__ldg(xh + 1));
                const uint32_t va = __funnelshift_r(__ldg(wra + boff + wi), __ldg(wra + boff + wj), wsh);
                const uint32_t c0a = C::dec(va), c1a = C::dec(va >> C::KB);
                const float2 f0a = __half22float2(*reinterpret_cast<const __half2 *>(&c0a));
                const float2 f1a = __half22float2(*reinterpret_cast<const __half2 *>(&c1a));
                gda = fmaf(f0a.x, p0.x, fmaf(f0a.y, p0.y, fmaf(f1a.x, p1.x, fmaf(f1a.y, p1.y, gda))));
                const uint32_t vb = __funnelshift_r(__ldg(wrb + boff + wi), __ldg(wrb + boff + wj), wsh);
                const uint32_t c0b = C::dec(vb), c1b = C::dec(vb >> C::KB);
                const float2 f0b = __half22float2(*reinterpret_cast<const __half2 *>(&c0b));
                const float2 f1b = __half22float2(*reinterpret_cast<const __half2 *>(&c1b));
                gdb = fmaf(f0b.x, p0.x, fmaf(f0b.y, p0.y, fmaf(f1b.x, p1.x, fmaf(f1b.y, p1.y, gdb))));
            }
            acc_a = fmaf(sa, gda, acc_a);
            acc_b = fmaf(sb, gdb, acc_b);
        }
    }
    for (int d = 16; d; d >>= 1) {
        acc_a += __shfl_xor_sync(0xffffffffu, acc_a, d);
        acc_b += __shfl_xor_sync(0xffffffffu, acc_b, d);
    }
    if (lane == 0) {
        const float ga = __bfloat162float(__float2bfloat16_rn(acc_a));
        const float ub = __bfloat162float(__float2bfloat16_rn(acc_b));
        yh[int64_t(g) * ldy + r] = __float2half_rn((ga / (1.f + expf(-ga))) * ub);
    }
}
template <class C, int WARPS>
__global__ void __launch_bounds__(WARPS * 32) ex_simt_mv1_swiglu_k(
    fntk::BankOf<C> bank_a, fntk::BankOf<C> bank_b,
    const __half * __restrict__ xr, __half * __restrict__ yh,
    int rows, int cols, int ldy, int experts, const int * __restrict__ ids, int topk) {
#if TQLLM_VOLTA_BODY
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int r = int(blockIdx.x) * WARPS + warp;
    if (r >= rows) return;
    const int g = int(blockIdx.y), e = __ldg(ids + g);
    if (e < 0) return;
    if (e >= experts) {
        if (lane == 0) yh[int64_t(g) * ldy + r] = __float2half_rn(nanf(""));
        return;
    }
    if (!fntk::with_experts<C, true>(bank_a, bank_b, e, rows, cols, [&](auto code, fntk::StackBank a, fntk::StackBank b, int64_t erow0) {
            ex_simt_mv1_swiglu_row<decltype(code)>(a.w, a.sc, b.w, b.sc, erow0, r, g, lane, xr, yh, cols, ldy, topk);
        }) && lane == 0) yh[int64_t(g) * ldy + r] = __float2half_rn(nanf(""));
#endif
}

// Fast single-col pre-rotated routed matvec (zero shared mem, zero barrier, optional __hfma2).
template <class C, class OUT, bool HAS_B>
__device__ __forceinline__ void ex_simt_mv1_row(
    const uint32_t * __restrict__ wa, const __half * __restrict__ sca,
    const uint32_t * __restrict__ wb, const __half * __restrict__ scb, int64_t erow0, int r, int g, int lane,
    const __half * __restrict__ xr, OUT * __restrict__ ya, OUT * __restrict__ yb, int cols, int ldy, int topk, int per_expert) {
    constexpr int NW = 2 * C::KB;
    constexpr bool H2 = (C::NB >= 4 && C::KB >= 5);
    const int ng = cols / C::G, nb128 = cols / 128;
    const int wo = 2 * lane * C::KB, wi = wo >> 5, wsh = wo & 31;
    const int wj = wi + 1 == NW ? 0 : wi + 1;
    const int64_t srow = erow0 + r;
    const uint32_t * wra = wa + srow * nb128 * NW;
    const __half * sca_r = sca + srow * ng;
    const uint32_t * wrb = HAS_B ? (wb + srow * nb128 * NW) : nullptr;
    const __half * scb_r = HAS_B ? (scb + srow * ng) : nullptr;
    const __half * xp = xr + int64_t(per_expert ? g : (topk == 8 ? (g >> 3) : (g / topk))) * cols;

    float acc_a = 0.f, acc_b = 0.f;
    for (int gi = 0; gi < ng; ++gi) {
        const float sa = __half2float(__ldg(sca_r + gi));
        const float sb = HAS_B ? __half2float(__ldg(scb_r + gi)) : 0.f;
        uint32_t aa[C::NB], ba[C::NB];
#pragma unroll
        for (int b = 0; b < C::NB; ++b) {
            const int64_t boff = (int64_t(gi) * C::NB + b) * NW;
            aa[b] = __ldg(wra + boff + wi);
            ba[b] = __ldg(wra + boff + wj);
        }
        float gda = 0.f;
        if constexpr (H2) {
            __half2 h2 = __float2half2_rn(0.f);
#pragma unroll
            for (int b = 0; b < C::NB; ++b) {
                const __half2 * xh = reinterpret_cast<const __half2 *>(xp + (gi * C::NB + b) * 128 + 4 * lane);
                const uint32_t v = __funnelshift_r(aa[b], ba[b], wsh);
                const uint32_t c0 = C::dec(v), c1 = C::dec(v >> C::KB);
                h2 = __hfma2(*reinterpret_cast<const __half2 *>(&c0), __ldg(xh), h2);
                h2 = __hfma2(*reinterpret_cast<const __half2 *>(&c1), __ldg(xh + 1), h2);
            }
            const float2 t = __half22float2(h2);
            gda = t.x + t.y;
        } else {
#pragma unroll
            for (int b = 0; b < C::NB; ++b) {
                const __half2 * xh = reinterpret_cast<const __half2 *>(xp + (gi * C::NB + b) * 128 + 4 * lane);
                const float2 p0 = __half22float2(__ldg(xh)), p1 = __half22float2(__ldg(xh + 1));
                const uint32_t v = __funnelshift_r(aa[b], ba[b], wsh);
                const uint32_t c0 = C::dec(v), c1 = C::dec(v >> C::KB);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&c0));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&c1));
                gda = fmaf(f0.x, p0.x, fmaf(f0.y, p0.y, fmaf(f1.x, p1.x, fmaf(f1.y, p1.y, gda))));
            }
        }
        acc_a = fmaf(sa, gda, acc_a);
        if constexpr (HAS_B) {
#pragma unroll
            for (int b = 0; b < C::NB; ++b) {
                const int64_t boff = (int64_t(gi) * C::NB + b) * NW;
                aa[b] = __ldg(wrb + boff + wi);
                ba[b] = __ldg(wrb + boff + wj);
            }
            float gdb = 0.f;
            if constexpr (H2) {
                __half2 h2 = __float2half2_rn(0.f);
#pragma unroll
                for (int b = 0; b < C::NB; ++b) {
                    const __half2 * xh = reinterpret_cast<const __half2 *>(xp + (gi * C::NB + b) * 128 + 4 * lane);
                    const uint32_t v = __funnelshift_r(aa[b], ba[b], wsh);
                    const uint32_t c0 = C::dec(v), c1 = C::dec(v >> C::KB);
                    h2 = __hfma2(*reinterpret_cast<const __half2 *>(&c0), __ldg(xh), h2);
                    h2 = __hfma2(*reinterpret_cast<const __half2 *>(&c1), __ldg(xh + 1), h2);
                }
                const float2 t = __half22float2(h2);
                gdb = t.x + t.y;
            } else {
#pragma unroll
                for (int b = 0; b < C::NB; ++b) {
                    const __half2 * xh = reinterpret_cast<const __half2 *>(xp + (gi * C::NB + b) * 128 + 4 * lane);
                    const float2 p0 = __half22float2(__ldg(xh)), p1 = __half22float2(__ldg(xh + 1));
                    const uint32_t v = __funnelshift_r(aa[b], ba[b], wsh);
                    const uint32_t c0 = C::dec(v), c1 = C::dec(v >> C::KB);
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&c0));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&c1));
                    gdb = fmaf(f0.x, p0.x, fmaf(f0.y, p0.y, fmaf(f1.x, p1.x, fmaf(f1.y, p1.y, gdb))));
                }
            }
            acc_b = fmaf(sb, gdb, acc_b);
        }
    }
    for (int d = 16; d; d >>= 1) {
        acc_a += __shfl_xor_sync(0xffffffffu, acc_a, d);
        if constexpr (HAS_B) acc_b += __shfl_xor_sync(0xffffffffu, acc_b, d);
    }
    if (lane == 0) {
        ya[int64_t(g) * ldy + r] = fntk::out_cast<OUT>(acc_a);
        if constexpr (HAS_B) yb[int64_t(g) * ldy + r] = fntk::out_cast<OUT>(acc_b);
    }
}
template <class C, class OUT, bool HAS_B, int WARPS>
__global__ void __launch_bounds__(WARPS * 32) ex_simt_mv1_k(
    fntk::BankOf<C> bank_a, fntk::BankOf<C> bank_b,
    const __half * __restrict__ xr, OUT * __restrict__ ya, OUT * __restrict__ yb,
    int rows, int cols, int ldy, int experts, const int * __restrict__ ids, int topk, int per_expert) {
#if TQLLM_VOLTA_BODY
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int r = int(blockIdx.x) * WARPS + warp;
    if (r >= rows) return;
    const int g = int(blockIdx.y);
    const int e = __ldg(ids + g);
    if (e < 0) return;
    if (e >= experts) {
        if (lane == 0) {
            ya[int64_t(g) * ldy + r] = fntk::out_cast<OUT>(nanf(""));
            if constexpr (HAS_B) yb[int64_t(g) * ldy + r] = fntk::out_cast<OUT>(nanf(""));
        }
        return;
    }
    if (!fntk::with_experts<C, HAS_B>(bank_a, bank_b, e, rows, cols, [&](auto code, fntk::StackBank a, fntk::StackBank b, int64_t erow0) {
            ex_simt_mv1_row<decltype(code), OUT, HAS_B>(a.w, a.sc, b.w, b.sc, erow0, r, g, lane, xr, ya, yb, cols, ldy, topk, per_expert);
        }) && lane == 0) {
        ya[int64_t(g) * ldy + r] = fntk::out_cast<OUT>(nanf(""));
        if constexpr (HAS_B) yb[int64_t(g) * ldy + r] = fntk::out_cast<OUT>(nanf(""));
    }
#endif
}

// Single-col routed down-proj matvec with 1 KB in-CTA rot128 (cols <= 512, eliminates rot128_matvec_k launch).
template <class C, class OUT>
__device__ __forceinline__ void ex_simt_dn1_rot_row(
    const uint32_t * __restrict__ wa, const __half * __restrict__ sca, int64_t erow0, int r, int g, int lane,
    const __half * xs, OUT * __restrict__ ya, int cols, int ldy) {
    const int nb128 = cols / 128;
    constexpr int NW = 2 * C::KB;
    constexpr bool H2 = (C::NB >= 4 && C::KB >= 5);
    const int wo = 2 * lane * C::KB, wi = wo >> 5, wsh = wo & 31;
    const int wj = wi + 1 == NW ? 0 : wi + 1;
    const int64_t srow = erow0 + r;
    const uint32_t * wra = wa + srow * nb128 * NW;
    const float sa = __half2float(__ldg(sca + srow * (cols / C::G)));
    uint32_t aa[4], ba[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        if (b < nb128) {
            aa[b] = __ldg(wra + b * NW + wi);
            ba[b] = __ldg(wra + b * NW + wj);
        }
    }
    float gda = 0.f;
    if constexpr (H2) {
        __half2 h2 = __float2half2_rn(0.f);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < nb128) {
                const __half2 * xh = reinterpret_cast<const __half2 *>(xs + b * 128 + 4 * lane);
                const uint32_t v = __funnelshift_r(aa[b], ba[b], wsh);
                const uint32_t c0 = C::dec(v), c1 = C::dec(v >> C::KB);
                h2 = __hfma2(*reinterpret_cast<const __half2 *>(&c0), xh[0], h2);
                h2 = __hfma2(*reinterpret_cast<const __half2 *>(&c1), xh[1], h2);
            }
        }
        const float2 t = __half22float2(h2);
        gda = t.x + t.y;
    } else {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < nb128) {
                const __half2 * xh = reinterpret_cast<const __half2 *>(xs + b * 128 + 4 * lane);
                const float2 p0 = __half22float2(xh[0]), p1 = __half22float2(xh[1]);
                const uint32_t v = __funnelshift_r(aa[b], ba[b], wsh);
                const uint32_t c0 = C::dec(v), c1 = C::dec(v >> C::KB);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&c0));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&c1));
                gda = fmaf(f0.x, p0.x, fmaf(f0.y, p0.y, fmaf(f1.x, p1.x, fmaf(f1.y, p1.y, gda))));
            }
        }
    }
    float acc = sa * gda;
    for (int d = 16; d; d >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, d);
    if (lane == 0) ya[int64_t(g) * ldy + r] = fntk::out_cast<OUT>(acc);
}
template <class C, class OUT>
__global__ void __launch_bounds__(256) ex_simt_dn1_rot_k(
    fntk::BankOf<C> bank,
    const __half * __restrict__ x, OUT * __restrict__ ya,
    int rows, int cols, int ldy, int experts, const int * __restrict__ ids, int topk, int per_expert) {
#if TQLLM_VOLTA_BODY
    __shared__ __half xs[512];
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int g = int(blockIdx.y);
    const int e = __ldg(ids + g);
    if (e < 0) return;
    const int r = int(blockIdx.x) * 8 + warp;
    if (e >= experts) {
        if (r < rows && lane == 0) ya[int64_t(g) * ldy + r] = fntk::out_cast<OUT>(nanf(""));
        return;
    }
    const int nb128 = cols / 128;
    const int in_col = per_expert ? g : (topk == 8 ? (g >> 3) : (g / topk));
    if (warp < nb128)
        fntk::stage_block(x + int64_t(in_col) * cols + warp * 128, xs + warp * 128, lane);
    __syncthreads();
    if (r >= rows) return;
    if (!fntk::with_experts<C, false>(bank, bank, e, rows, cols, [&](auto code, fntk::StackBank a, fntk::StackBank, int64_t erow0) {
            ex_simt_dn1_rot_row<decltype(code), OUT>(a.w, a.sc, erow0, r, g, lane, xs, ya, cols, ldy);
        }) && lane == 0) ya[int64_t(g) * ldy + r] = fntk::out_cast<OUT>(nanf(""));
#endif
}

// Coalesced warp-per-row FP32 decode / matvec / dedup kernel (4 warps = 4 rows per CTA).
// Computes both wa and wb (when HAS_B) against the same rotated x so gate+up stage/rotate x once.
// Row r of one work item of ex_simt_mv_k: an expert's row against nc columns.
template <class C, class OUT, bool PRE_ROT, bool NC1, bool HAS_B>
__device__ __forceinline__ void ex_simt_mv_row(
    const uint32_t * __restrict__ wa, const __half * __restrict__ sca,
    const uint32_t * __restrict__ wb, const __half * __restrict__ scb, int64_t erow0, int r, int lane, int nc, const int * cin, const int * cout,
    const __half * xs, const __half * __restrict__ x, OUT * __restrict__ ya, OUT * __restrict__ yb, int cols, int ldy) {
    constexpr int NW = 2 * C::KB;
    const int ng = cols / C::G, nb128 = cols / 128;
    const int wo = 2 * lane * C::KB, wi = wo >> 5, wsh = wo & 31;
    const int wj = wi + 1 == NW ? 0 : wi + 1;

    constexpr bool H2 = (C::NB >= 4 && C::KB >= 5);
    auto decode_lane = [&](const uint32_t * blk, uint32_t & c0, uint32_t & c1) {
        const uint32_t a = __ldg(blk + wi), bw = __ldg(blk + wj);
        const uint32_t v = __funnelshift_r(a, bw, wsh);
        c0 = C::dec(v);
        c1 = C::dec(v >> C::KB);
    };

    const int64_t srow = erow0 + r;
    const uint32_t * wra = wa + srow * nb128 * NW;
    const __half * sca_r = sca + srow * ng;
    const uint32_t * wrb = HAS_B ? (wb + srow * nb128 * NW) : nullptr;
    const __half * scb_r = HAS_B ? (scb + srow * ng) : nullptr;

    if (NC1 || nc == 1) {
        const int in_col = PRE_ROT ? cin[0] : 0;
        if (in_col < 0) return;
        const __half * xp = (PRE_ROT ? x : xs) + int64_t(in_col) * cols;
        float acc_a = 0.f, acc_b = 0.f;
        for (int gi = 0; gi < ng; ++gi) {
            const float sa = __half2float(__ldg(sca_r + gi));
            uint32_t aa[C::NB], ba[C::NB];
#pragma unroll
            for (int b = 0; b < C::NB; ++b) {
                const int64_t boff = (int64_t(gi) * C::NB + b) * NW;
                aa[b] = __ldg(wra + boff + wi);
                ba[b] = __ldg(wra + boff + wj);
            }
            float gda = 0.f;
            if constexpr (H2) {
                __half2 h2 = __float2half2_rn(0.f);
#pragma unroll
                for (int b = 0; b < C::NB; ++b) {
                    const __half2 * xh = reinterpret_cast<const __half2 *>(xp + (gi * C::NB + b) * 128 + 4 * lane);
                    const uint32_t v = __funnelshift_r(aa[b], ba[b], wsh);
                    const uint32_t c0 = C::dec(v), c1 = C::dec(v >> C::KB);
                    h2 = __hfma2(*reinterpret_cast<const __half2 *>(&c0), PRE_ROT ? __ldg(xh) : xh[0], h2);
                    h2 = __hfma2(*reinterpret_cast<const __half2 *>(&c1), PRE_ROT ? __ldg(xh + 1) : xh[1], h2);
                }
                const float2 t = __half22float2(h2);
                gda = t.x + t.y;
            } else {
#pragma unroll
                for (int b = 0; b < C::NB; ++b) {
                    const __half2 * xh = reinterpret_cast<const __half2 *>(xp + (gi * C::NB + b) * 128 + 4 * lane);
                    const float2 p0 = __half22float2(PRE_ROT ? __ldg(xh) : xh[0]);
                    const float2 p1 = __half22float2(PRE_ROT ? __ldg(xh + 1) : xh[1]);
                    const uint32_t v = __funnelshift_r(aa[b], ba[b], wsh);
                    const uint32_t c0 = C::dec(v), c1 = C::dec(v >> C::KB);
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&c0));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&c1));
                    gda = fmaf(f0.x, p0.x, fmaf(f0.y, p0.y, fmaf(f1.x, p1.x, fmaf(f1.y, p1.y, gda))));
                }
            }
            acc_a = fmaf(sa, gda, acc_a);
            if constexpr (HAS_B) {
                const float sb = __half2float(__ldg(scb_r + gi));
#pragma unroll
                for (int b = 0; b < C::NB; ++b) {
                    const int64_t boff = (int64_t(gi) * C::NB + b) * NW;
                    aa[b] = __ldg(wrb + boff + wi);
                    ba[b] = __ldg(wrb + boff + wj);
                }
                float gdb = 0.f;
                if constexpr (H2) {
                    __half2 h2 = __float2half2_rn(0.f);
#pragma unroll
                    for (int b = 0; b < C::NB; ++b) {
                        const __half2 * xh = reinterpret_cast<const __half2 *>(xp + (gi * C::NB + b) * 128 + 4 * lane);
                        const uint32_t v = __funnelshift_r(aa[b], ba[b], wsh);
                        const uint32_t c0 = C::dec(v), c1 = C::dec(v >> C::KB);
                        h2 = __hfma2(*reinterpret_cast<const __half2 *>(&c0), PRE_ROT ? __ldg(xh) : xh[0], h2);
                        h2 = __hfma2(*reinterpret_cast<const __half2 *>(&c1), PRE_ROT ? __ldg(xh + 1) : xh[1], h2);
                    }
                    const float2 t = __half22float2(h2);
                    gdb = t.x + t.y;
                } else {
#pragma unroll
                    for (int b = 0; b < C::NB; ++b) {
                        const __half2 * xh = reinterpret_cast<const __half2 *>(xp + (gi * C::NB + b) * 128 + 4 * lane);
                        const float2 p0 = __half22float2(PRE_ROT ? __ldg(xh) : xh[0]);
                        const float2 p1 = __half22float2(PRE_ROT ? __ldg(xh + 1) : xh[1]);
                        const uint32_t v = __funnelshift_r(aa[b], ba[b], wsh);
                        const uint32_t c0 = C::dec(v), c1 = C::dec(v >> C::KB);
                        const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&c0));
                        const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&c1));
                        gdb = fmaf(f0.x, p0.x, fmaf(f0.y, p0.y, fmaf(f1.x, p1.x, fmaf(f1.y, p1.y, gdb))));
                    }
                }
                acc_b = fmaf(sb, gdb, acc_b);
            }
        }
        for (int d = 16; d; d >>= 1) {
            acc_a += __shfl_xor_sync(0xffffffffu, acc_a, d);
            if constexpr (HAS_B) acc_b += __shfl_xor_sync(0xffffffffu, acc_b, d);
        }
        if (lane == 0 && cout[0] >= 0) {
            ya[int64_t(cout[0]) * ldy + r] = fntk::out_cast<OUT>(acc_a);
            if constexpr (HAS_B) yb[int64_t(cout[0]) * ldy + r] = fntk::out_cast<OUT>(acc_b);
        }
    } else if constexpr (!NC1) {
        float acc_a[kDedupCols] = {}, acc_b[HAS_B ? kDedupCols : 1] = {};
        for (int gi = 0; gi < ng; ++gi) {
            const float sa = __half2float(__ldg(sca_r + gi));
            const float sb = HAS_B ? __half2float(__ldg(scb_r + gi)) : 0.f;
            float gda[kDedupCols] = {}, gdb[HAS_B ? kDedupCols : 1] = {};
            if constexpr (H2) {
                __half2 h2a[kDedupCols] = {}, h2b[HAS_B ? kDedupCols : 1] = {};
#pragma unroll
                for (int b = 0; b < C::NB; ++b) {
                    const int64_t boff = (int64_t(gi) * C::NB + b) * NW;
                    uint32_t c0a, c1a, c0b, c1b;
                    decode_lane(wra + boff, c0a, c1a);
                    if constexpr (HAS_B) decode_lane(wrb + boff, c0b, c1b);
                    const int xoff = (gi * C::NB + b) * 128 + 4 * lane;
                    for (int c = 0; c < nc; ++c) {
                        if (cin[c] < 0) continue;
                        const int in_col = PRE_ROT ? cin[c] : c;
                        const __half2 * xh = reinterpret_cast<const __half2 *>((PRE_ROT ? x : xs) + int64_t(in_col) * cols + xoff);
                        const __half2 p0 = xh[0], p1 = xh[1];
                        h2a[c] = __hfma2(*reinterpret_cast<const __half2 *>(&c0a), p0, h2a[c]);
                        h2a[c] = __hfma2(*reinterpret_cast<const __half2 *>(&c1a), p1, h2a[c]);
                        if constexpr (HAS_B) {
                            h2b[c] = __hfma2(*reinterpret_cast<const __half2 *>(&c0b), p0, h2b[c]);
                            h2b[c] = __hfma2(*reinterpret_cast<const __half2 *>(&c1b), p1, h2b[c]);
                        }
                    }
                }
                for (int c = 0; c < nc; ++c) {
                    const float2 ta = __half22float2(h2a[c]);
                    gda[c] = ta.x + ta.y;
                    if constexpr (HAS_B) {
                        const float2 tb = __half22float2(h2b[c]);
                        gdb[c] = tb.x + tb.y;
                    }
                }
            } else {
#pragma unroll
                for (int b = 0; b < C::NB; ++b) {
                    const int64_t boff = (int64_t(gi) * C::NB + b) * NW;
                    uint32_t c0a, c1a, c0b, c1b;
                    decode_lane(wra + boff, c0a, c1a);
                    if constexpr (HAS_B) decode_lane(wrb + boff, c0b, c1b);
                    const float2 f0a = __half22float2(*reinterpret_cast<const __half2 *>(&c0a));
                    const float2 f1a = __half22float2(*reinterpret_cast<const __half2 *>(&c1a));
                    const float2 f0b = HAS_B ? __half22float2(*reinterpret_cast<const __half2 *>(&c0b)) : float2{};
                    const float2 f1b = HAS_B ? __half22float2(*reinterpret_cast<const __half2 *>(&c1b)) : float2{};
                    const int xoff = (gi * C::NB + b) * 128 + 4 * lane;
                    for (int c = 0; c < nc; ++c) {
                        if (cin[c] < 0) continue;
                        const int in_col = PRE_ROT ? cin[c] : c;
                        const __half2 * xh = reinterpret_cast<const __half2 *>((PRE_ROT ? x : xs) + int64_t(in_col) * cols + xoff);
                        const float2 p0 = __half22float2(xh[0]), p1 = __half22float2(xh[1]);
                        gda[c] = fmaf(f0a.x, p0.x, fmaf(f0a.y, p0.y, fmaf(f1a.x, p1.x, fmaf(f1a.y, p1.y, gda[c]))));
                        if constexpr (HAS_B) gdb[c] = fmaf(f0b.x, p0.x, fmaf(f0b.y, p0.y, fmaf(f1b.x, p1.x, fmaf(f1b.y, p1.y, gdb[c]))));
                    }
                }
            }
            for (int c = 0; c < nc; ++c) {
                acc_a[c] = fmaf(sa, gda[c], acc_a[c]);
                if constexpr (HAS_B) acc_b[c] = fmaf(sb, gdb[c], acc_b[c]);
            }
        }
        for (int c = 0; c < nc; ++c) {
            float va = acc_a[c], vb = HAS_B ? acc_b[c] : 0.f;
            for (int d = 16; d; d >>= 1) {
                va += __shfl_xor_sync(0xffffffffu, va, d);
                if constexpr (HAS_B) vb += __shfl_xor_sync(0xffffffffu, vb, d);
            }
            if (lane == 0 && cout[c] >= 0) {
                ya[int64_t(cout[c]) * ldy + r] = fntk::out_cast<OUT>(va);
                if constexpr (HAS_B) yb[int64_t(cout[c]) * ldy + r] = fntk::out_cast<OUT>(vb);
            }
        }
    }
}
template <class C, int MODE, class OUT, bool MIX, bool PRE_ROT, bool NC1, bool HAS_B>
__global__ void __launch_bounds__(128) ex_simt_mv_k(
    fntk::BankOf<C> bank_a, fntk::BankOf<C> bank_b,
    const __half * __restrict__ x, OUT * __restrict__ ya, OUT * __restrict__ yb,
    int rows, int cols, int ldy, int experts, const int * __restrict__ ids,
    int n, int topk, int per_expert, const int * __restrict__ dmap, int ngroups) {
#if TQLLM_VOLTA_BODY
    extern __shared__ __align__(16) unsigned char smem[];
    __half * xs = reinterpret_cast<__half *>(smem);
    __shared__ int cin[kDedupCols], cout[kDedupCols];
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int r = int(blockIdx.x) * 4 + warp;

    const int nb128 = cols / 128;
    auto run_item = [&](int e, int nc, bool bad) {
        if constexpr (!PRE_ROT) {
            for (int c = 0; c < nc; ++c) {
                const int in_row = cin[c];
                if (in_row < 0) continue;
                const __half * src_col = x + int64_t(in_row) * cols;
                __half * dst_col = xs + int64_t(c) * cols;
                if constexpr (MIX) {
                    for (int q = warp; q < cols / 640; q += 4)
                        fntk::stage_group_mix(src_col + int64_t(q) * 640, dst_col + int64_t(q) * 640, lane);
                } else {
                    for (int b = warp; b < nb128; b += 4)
                        fntk::stage_block(src_col + int64_t(b) * 128, dst_col + int64_t(b) * 128, lane);
                }
            }
            __syncthreads();
        }
        if (r >= rows) return;
        if (bad || !fntk::with_experts<C, HAS_B>(bank_a, bank_b, e, rows, cols, [&](auto code, fntk::StackBank a, fntk::StackBank b, int64_t erow0) {
                ex_simt_mv_row<decltype(code), OUT, PRE_ROT, NC1, HAS_B>(a.w, a.sc, b.w, b.sc, erow0, r, lane, nc, cin, cout, xs, x, ya, yb, cols, ldy);
            })) {
            if (lane == 0) {
                for (int c = 0; c < nc; ++c) {
                    if (cout[c] >= 0) {
                        ya[int64_t(cout[c]) * ldy + r] = fntk::out_cast<OUT>(nanf(""));
                        if constexpr (HAS_B) yb[int64_t(cout[c]) * ldy + r] = fntk::out_cast<OUT>(nanf(""));
                    }
                }
            }
        }
    };

    if constexpr (MODE == 0) {
        int e = 0, nc = 1;
        bool bad = false;
        if (ids) {
            const int g = int(blockIdx.y);
            e = __ldg(ids + g);
            if (e < 0) return;
            bad = e >= experts;
            if (bad) e = 0;
            if (tid == 0) {
                cin[0] = per_expert ? g : g / topk;
                cout[0] = g;
            }
        } else {
            const int c0 = int(blockIdx.y) * 8;
            nc = min(8, n - c0);
            if (tid < nc) {
                cin[tid] = c0 + tid;
                cout[tid] = c0 + tid;
            }
        }
        __syncthreads();
        run_item(e, nc, bad);
    } else {
        for (int g = int(blockIdx.y); g < ngroups; g += int(gridDim.y)) {
            const int * d = dmap + int64_t(g) * kDedupStride;
            const int e = __ldg(d);
            if (e < 0) return;
            const int nc = __ldg(d + 1);
            if (nc <= 0) continue;
            if (tid < nc) {
                cin[tid] = PRE_ROT ? g * kDedupCols + tid : __ldg(d + 2 + tid);
                cout[tid] = __ldg(d + 2 + kDedupCols + tid);
            }
            __syncthreads();
            run_item(e, nc, false);
            __syncthreads();
        }
    }
#endif
}

// Prefill grouped GEMM: 32 rows (RG = 4 groups of 8 rows) x 32 assignments per 512-thread CTA,
// in-CTA Basis::Plain rotation into shared memory shared across all 32 rows.
template <bool MIX> __host__ __device__ constexpr int gemm_cols() { return 32; }
template <bool MIX, bool PRE_ROT> __host__ __device__ constexpr int gemm_rg() { return (PRE_ROT && !MIX) ? 8 : 4; }
template <bool MIX, bool PRE_ROT = false>
__host__ __device__ constexpr size_t gemm_smem_bytes() {
    constexpr int COLS = gemm_cols<MIX>(), RG = gemm_rg<MIX, PRE_ROT>();
    constexpr size_t xs = MIX ? size_t(2) * COLS * (640 + 8) * sizeof(__half)
                              : size_t(COLS) * (512 + 8) * sizeof(__half);
    constexpr size_t pt = size_t(RG) * 16 * 8 * 8 * sizeof(float);
    return xs > pt ? xs : pt;
}

template <class C, bool MIX, bool PRE_ROT>
__device__ __forceinline__ void ex_gemm_body(
    const uint32_t * __restrict__ w, const __half * __restrict__ sc, int64_t erow0,
    const __half * __restrict__ x, __nv_bfloat16 * __restrict__ y,
    int rows, int cols, const int * __restrict__ counts,
    const int * __restrict__ groups, int capacity, int topk, int per_expert, int * cin, int * cout) {
    constexpr int COLS = gemm_cols<MIX>(), NT = COLS / 8, RG = gemm_rg<MIX, PRE_ROT>(), NW_CTA = RG * 4;
    constexpr int NW = 2 * C::KB, XS = MIX ? 648 : (PRE_ROT ? 512 : 520);
    extern __shared__ __align__(16) unsigned char smem[];
    __half * xs = reinterpret_cast<__half *>(smem);
    auto part = reinterpret_cast<float (*)[16][8][8]>(smem);

    const int e = int(blockIdx.z), count = __ldg(counts + e), col0 = int(blockIdx.y) * COLS;
    if (col0 >= count) return;
    const int ncol = min(COLS, count - col0);
    const int tid = int(threadIdx.x);
    if (tid < COLS) {
        const int as = tid < ncol ? __ldg(groups + int64_t(e) * capacity + col0 + tid) : -1;
        cin[tid] = as < 0 ? -1 : (per_expert ? as : as / topk);
        cout[tid] = as;
    }
    __syncthreads();

    const int rg = tid >> 7, htid = tid & 127;
    const int global_warp = tid >> 5;
    const int hwarp = htid >> 5, lane = htid & 31;
    const int i = (lane & 3) + (lane >= 16 ? 4 : 0), slot = hwarp * 4 + (lane & 15) / 4;
    const int own = (lane & 1) + (lane & 28);
    const int rblk = int(blockIdx.x) * RG + rg;
    const int64_t srow = erow0 + min(rblk * 8 + i, rows - 1);
    const int nb32 = cols / 32, nb128 = cols / 128, ng = cols / C::G;
    const uint32_t * wrow = w + srow * nb128 * NW;
    const __half * srow_p = sc + srow * ng;

    float d[NT][8] = {};
    int staged_gi = -1;
    for (int base = 0; base < nb32; base += 16) {
        if constexpr (MIX) {
            static_assert(C::NB == 5, "FNT-kX: 640-weight groups only");
            const int gi0 = base / 20, gi1 = min(base + 15, nb32 - 1) / 20;
            if (gi0 > staged_gi || gi1 > staged_gi) {
                __syncthreads();
                if (gi0 > staged_gi) {
                    __half * dst_base = xs + (gi0 & 1) * COLS * XS;
                    for (int c = global_warp; c < ncol; c += NW_CTA)
                        if (cin[c] >= 0)
                            fntk::stage_group_mix(x + int64_t(cin[c]) * cols + int64_t(gi0) * 640, dst_base + c * XS, lane);
                    staged_gi = gi0;
                }
                if (gi1 > staged_gi) {
                    __half * dst_base = xs + (gi1 & 1) * COLS * XS;
                    for (int c = global_warp; c < ncol; c += NW_CTA)
                        if (cin[c] >= 0)
                            fntk::stage_group_mix(x + int64_t(cin[c]) * cols + int64_t(gi1) * 640, dst_base + c * XS, lane);
                    staged_gi = gi1;
                }
                __syncthreads();
            }
        } else if constexpr (PRE_ROT) {
            __syncthreads();
            const int n4_step = min(16, nb32 - base) * 4;
            for (int c = global_warp; c < ncol; c += NW_CTA) {
                if (cin[c] >= 0) {
                    const uint4 * src = reinterpret_cast<const uint4 *>(x + int64_t(cin[c]) * cols + int64_t(base) * 32);
                    uint4 * dst = reinterpret_cast<uint4 *>(xs + c * XS);
                    if (lane < n4_step) dst[lane] = __ldg(src + lane);
                    if (lane + 32 < n4_step) dst[lane + 32] = __ldg(src + lane + 32);
                }
            }
            __syncthreads();
        } else {
            __syncthreads();
            const int b0 = base >> 2, nb_step = min(4, nb128 - b0);
            for (int q = global_warp; q < ncol * nb_step; q += NW_CTA) {
                const int c = q / nb_step, bb = q % nb_step;
                if (cin[c] >= 0)
                    fntk::stage_block(x + int64_t(cin[c]) * cols + int64_t(b0 + bb) * 128, xs + c * XS + bb * 128, lane);
            }
            __syncthreads();
        }

        const int g = base + slot;
        const bool have = g < nb32;
        uint32_t E[5] = {};
        float cur_sc = 0.f;
        if (have) {
            const int bb = g >> 2, seg = g & 3, bw = (seg * C::KB) >> 1;
            const uint32_t * bp = wrow + int64_t(bb) * NW;
            uint32_t cr[6];
#pragma unroll
            for (int q = 0; q < 6; ++q) {
                cr[q] = __ldg(bp + fntk::wrap_word<NW>(bw + q));
            }
            cur_sc = __half2float(__ldg(srow_p + g / (4 * C::NB)));
            decode_seg_e<C>(cr, seg, E);
        }
        const float sa = __shfl_sync(0xFFFFFFFFu, cur_sc, own);
        const float sb2 = __shfl_sync(0xFFFFFFFFu, cur_sc, own + 2);
#pragma unroll
        for (int tt = 0; tt < NT; ++tt) {
            const int c = tt * 8 + i;
            const __half * xp = (have && c < ncol && cin[c] >= 0)
                ? (MIX ? xs + ((g / 20) & 1) * COLS * XS + c * XS + (g % 20) * 32
                       : xs + c * XS + slot * 32)
                : nullptr;
            mma_tile_smem_e<C>(d[tt], E, xp, sa, sb2);
        }
    }
    const int rb = (lane & 1) + (lane >= 16 ? 4 : 0), cb = lane & 2;
    const int row0_rg = (int(blockIdx.x) * RG + rg) * 8;
    for (int tt = 0; tt < NT; ++tt) {
        __syncthreads();  // ensure all xs reads and previous tt part reads completed before part writes
#pragma unroll
        for (int e_i = 0; e_i < 8; ++e_i)
            part[rg][slot][rb + ((e_i >> 1) & 1) * 2][cb + (e_i & 1) + (e_i >= 4 ? 4 : 0)] = d[tt][e_i];
        __syncthreads();
        if (htid < 64) {
            const int rr = htid / 8, c = htid % 8, col = tt * 8 + c;
            float v = 0.f;
#pragma unroll
            for (int q = 0; q < 16; ++q) v += part[rg][q][rr][c];
            if (col < ncol && cout[col] >= 0 && row0_rg + rr < rows)
                y[int64_t(cout[col]) * rows + row0_rg + rr] = fntk::out_cast<__nv_bfloat16>(v);
        }
    }
}
template <class C, bool MIX, bool PRE_ROT = false>
__global__ void __launch_bounds__(gemm_rg<MIX, PRE_ROT>() * 128, (MIX || PRE_ROT) ? 1 : 2) ex_gemm_k(
    fntk::BankOf<C> bank,
    const __half * __restrict__ x, __nv_bfloat16 * __restrict__ y,
    int rows, int cols, const int * __restrict__ counts,
    const int * __restrict__ groups, int capacity, int topk, int per_expert) {
#if TQLLM_VOLTA_BODY
    constexpr int COLS = gemm_cols<MIX>(), R = 8 * gemm_rg<MIX, PRE_ROT>();
    __shared__ int cin[COLS], cout[COLS];
    const int e = int(blockIdx.z), n = min(COLS, __ldg(counts + e) - int(blockIdx.y) * COLS);
    if (n <= 0) return;
    if (!fntk::with_experts<C, false>(bank, bank, e, rows, cols, [&](auto code, fntk::StackBank a, fntk::StackBank, int64_t erow0) {
            ex_gemm_body<decltype(code), MIX, PRE_ROT>(a.w, a.sc, erow0, x, y, rows, cols, counts, groups, capacity, topk, per_expert, cin, cout);
        }))
        for (int i = int(threadIdx.x); i < R * n; i += int(blockDim.x)) {
            const int r = int(blockIdx.x) * R + i % R, as = groups[int64_t(e) * capacity + int(blockIdx.y) * COLS + i / R];
            if (as >= 0 && r < rows) y[int64_t(as) * rows + r] = fntk::out_cast<__nv_bfloat16>(nanf(""));
        }
#endif
}

// Host launchers (persistent scratch <= 2 MB avoids per-call cudaMallocAsync & keeps CUDA Graph capture clean)
inline __half * get_xr_scratch(size_t need_bytes, cudaStream_t s, bool & temp_alloc) {
    constexpr size_t kCap = size_t(2) << 20;
    if (need_bytes <= kCap) {
        int dev = 0;
        cudaGetDevice(&dev);
        static __half * bufs[16] = {};
        if (!bufs[dev & 15]) {
            if (cudaMalloc(&bufs[dev & 15], kCap) != cudaSuccess)
                throw std::runtime_error("volta trellis: cudaMalloc failed for xr scratch");
        }
        temp_alloc = false;
        return bufs[dev & 15];
    }
    __half * p = nullptr;
    if (cudaMallocAsync(&p, need_bytes, s) != cudaSuccess)
        throw std::runtime_error("volta trellis: cudaMallocAsync failed for rotated inputs");
    temp_alloc = true;
    return p;
}

template <class C, int MODE, class OUT, bool MIX, bool PR, bool NC1, bool HB>
static void launch_simt_mv(dim3 grid, size_t smem, cudaStream_t s, fntk::BankOf<C> wa, fntk::BankOf<C> wb, const __half * xp, OUT * ya, OUT * yb,
                           int rows, int cols, int experts, const int * ids, int n, int topk,
                           bool per_expert, const int * dmap, int ngroups) {
    ex_simt_mv_k<C, MODE, OUT, MIX, PR, NC1, HB><<<grid, 128, smem, s>>>(
        wa, wb,
        xp, ya, yb, rows, cols, rows, experts, ids, n, topk, per_expert ? 1 : 0, dmap, ngroups);
}

template <class C, int MODE, class OUT, bool MIX, bool PR>
static void dispatch_mv_impl(dim3 grid, size_t smem, cudaStream_t s, fntk::BankOf<C> wa, fntk::BankOf<C> wb, const __half * xp, OUT * ya, OUT * yb,
                             int rows, int cols, int experts, const int * ids, int n, int topk,
                             bool per_expert, const int * dmap, int ngroups, bool nc1, bool has_b) {
    if constexpr (MODE == 0 && PR) {
        if (nc1) {
            if (has_b) {
                const dim3 g1(unsigned((rows + 3) / 4), unsigned(n * topk));
                ex_simt_mv1_k<C, OUT, true, 4><<<g1, 128, 0, s>>>(
                    wa, wb,
                    xp, ya, yb, rows, cols, rows, experts, ids, topk, per_expert ? 1 : 0);
            } else if (rows >= 1024) {
                const dim3 g1(unsigned((rows + 7) / 8), unsigned(n * topk));
                ex_simt_mv1_k<C, OUT, false, 8><<<g1, 256, 0, s>>>(
                    wa, wb,
                    xp, ya, nullptr, rows, cols, rows, experts, ids, topk, per_expert ? 1 : 0);
            } else {
                const dim3 g1(unsigned((rows + 3) / 4), unsigned(n * topk));
                ex_simt_mv1_k<C, OUT, false, 4><<<g1, 128, 0, s>>>(
                    wa, wb,
                    xp, ya, nullptr, rows, cols, rows, experts, ids, topk, per_expert ? 1 : 0);
            }
            return;
        }
    }
    if (nc1) {
        if (has_b) launch_simt_mv<C, MODE, OUT, MIX, PR, true, true>(grid, smem, s, wa, wb, xp, ya, yb, rows, cols, experts, ids, n, topk, per_expert, dmap, ngroups);
        else launch_simt_mv<C, MODE, OUT, MIX, PR, true, false>(grid, smem, s, wa, wb, xp, ya, yb, rows, cols, experts, ids, n, topk, per_expert, dmap, ngroups);
    } else {
        if (has_b) launch_simt_mv<C, MODE, OUT, MIX, PR, false, true>(grid, smem, s, wa, wb, xp, ya, yb, rows, cols, experts, ids, n, topk, per_expert, dmap, ngroups);
        else launch_simt_mv<C, MODE, OUT, MIX, PR, false, false>(grid, smem, s, wa, wb, xp, ya, yb, rows, cols, experts, ids, n, topk, per_expert, dmap, ngroups);
    }
}

template <class C, int MODE, class OUT, bool MIX>
void launch_mv(fntk::BankOf<C> wa, fntk::BankOf<C> wb, bool has_b, const __half * x,
               OUT * ya, OUT * yb, int rows, int cols, int experts, const int * ids, int n, int topk,
               bool per_expert, const int * dmap, int ngroups, cudaStream_t s) {
    const dim3 grid(unsigned((rows + 3) / 4),
                    MODE == 0 ? (ids ? unsigned(n * topk) : unsigned((n + 7) / 8))
                              : unsigned(std::min(ngroups, kDedupGridGroups)));
    const int nin = MODE == 0 ? ((ids && !per_expert) ? n : n * topk) : (ngroups * kDedupCols);
    const size_t xr_bytes = size_t(nin) * size_t(cols) * sizeof(__half);
    const bool nc1 = (MODE == 0 && ids != nullptr);
    if constexpr (MODE == 0) {
        if (nc1 && !has_b && !MIX && cols <= 512 && rows >= 1024 && cols == C::G) {
            ex_simt_dn1_rot_k<C, OUT><<<dim3(unsigned((rows + 7) / 8), unsigned(n * topk)), 256, 0, s>>>(
                wa, x, ya, rows, cols, rows, experts, ids, topk, per_expert ? 1 : 0);
            return;
        }
    }
    const int max_nc = MODE == 0 ? (ids ? 1 : std::min(n, 8)) : kDedupCols;
    const size_t smem = size_t(max_nc) * size_t(cols) * sizeof(__half);
    // ex_simt_mv_k's cin / cout share the 48 KB with x: 8 columns of 3072 fill it alone, and that launch was refused
    constexpr size_t kOwnSmem = 2 * kDedupCols * sizeof(int);
    // Pre-rotate x once for NC1/Dedup calls (zero smem -> high SM occupancy) or when x does not fit beside them
    if (((nc1 || MODE == 1) && xr_bytes <= (size_t(2) << 20)) || smem + kOwnSmem > size_t(48) * 1024) {
        bool temp_alloc = false;
        __half * xr = get_xr_scratch(xr_bytes, s, temp_alloc);
        const int blocks = MIX ? cols / 640 : cols / 128;
        if constexpr (MODE == 0) {
            rot128_matvec_k<MIX><<<dim3(unsigned((blocks + 7) / 8), unsigned(nin)), 256, 0, s>>>(x, xr, cols);
        } else {
            rot128_dedup_k<MIX><<<dim3(unsigned((blocks + 7) / 8), unsigned(ngroups)), 256, 0, s>>>(x, xr, dmap, cols);
        }
        dispatch_mv_impl<C, MODE, OUT, MIX, true>(grid, 0, s, wa, wb, xr, ya, yb, rows, cols, experts, ids, n, topk, per_expert, dmap, ngroups, nc1, has_b);
        if (temp_alloc) cudaFreeAsync(xr, s);
        return;
    }
    dispatch_mv_impl<C, MODE, OUT, MIX, false>(grid, smem, s, wa, wb, x, ya, yb, rows, cols, experts, ids, n, topk, per_expert, dmap, ngroups, nc1, has_b);
}

template <class C, bool MIX>
void launch_mv2_swiglu(fntk::BankOf<C> wa, fntk::BankOf<C> wb, const __half * x,
                       __half * yh, int rows, int cols, int experts, const int * ids, int n, int topk, cudaStream_t s) {
    const size_t xr_bytes = size_t(n) * size_t(cols) * sizeof(__half);
    bool temp_alloc = false;
    __half * xr = get_xr_scratch(xr_bytes, s, temp_alloc);
    const int blocks = MIX ? cols / 640 : cols / 128;
    rot128_matvec_k<MIX><<<dim3(unsigned((blocks + 7) / 8), unsigned(n)), 256, 0, s>>>(x, xr, cols);
    const dim3 g1(unsigned((rows + 3) / 4), unsigned(n * topk));
    ex_simt_mv1_swiglu_k<C, 4><<<g1, 128, 0, s>>>(
        wa, wb,
        xr, yh, rows, cols, rows, experts, ids, topk);
    if (temp_alloc) cudaFreeAsync(xr, s);
}


template <class C, bool MIX, bool PRE_ROT = false>
void launch_gemm(fntk::BankOf<C> w, const __half * x, __nv_bfloat16 * y, int rows, int cols,
                 const int * counts, const int * groups, int capacity, int experts, int topk, bool per_expert,
                 cudaStream_t s) {
    constexpr int COLS = gemm_cols<MIX>(), RG = gemm_rg<MIX, PRE_ROT>();
    constexpr size_t smem = gemm_smem_bytes<MIX, PRE_ROT>();
    if constexpr (smem > 48 * 1024) {
        static tqllm_dev::PerDevice opt_in;
        opt_in.once([&] { tqllm_dev::set_dyn_smem(ex_gemm_k<C, MIX, PRE_ROT>, int(smem), "volta trellis ex_gemm_k"); });
    }
    const int row_tiles = (rows + 8 * RG - 1) / (8 * RG);
    const dim3 grid(unsigned(row_tiles), unsigned((capacity + COLS - 1) / COLS), unsigned(experts));
    ex_gemm_k<C, MIX, PRE_ROT><<<grid, RG * 128, smem, s>>>(
        w, x, y, rows, cols, counts, groups, capacity, topk, per_expert ? 1 : 0);
}

// Fast Volta (sm_70) dense TQT/TQT3 Tensor Core kernel (mma.sync.aligned.m8n8k4).
// - Zero-bank-conflict shared activation layout: xs0/xs1[bi][tt][u][lane] (bank == lane).
// - Coalesced row-major uint4 weight loads into shared memory with register prefetch.
// - Single weight read and single trellis decode for all nc in 1..16 (NT=1 for 1..8, NT=2 for 9..16).
// - Exact FP32 per-128-weight block scaling and FP32 accumulation.
// - Bit-exact across all nc in 1..16 for a given matrix.
template <class C, class OUT, int NT, int RWARPS, int BK, bool PREFETCH_W>
__global__ void __launch_bounds__(RWARPS * 32) dense_tqt_mma884_k(
    const uint32_t * __restrict__ w, const __half * __restrict__ sc,
    const __half * __restrict__ x, OUT * __restrict__ y,
    int rows, int cols, int ncols, int ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    constexpr int WBLK = 2 * C::KB;          // uint32_t per 128-weight block (12 for TQT3, 16 for TQT)
    constexpr int WSEG = WBLK / 4;           // uint32_t per 32-weight segment (3 for TQT3, 4 for TQT)
    constexpr int U4BLK = WBLK / 4;          // uint4 per 128-weight block (3 for TQT3, 4 for TQT)
    constexpr int ROWS_CTA = RWARPS * 8;
    constexpr int WS_STRIDE = BK * WBLK + 1;
    constexpr int NP = (U4BLK * BK) / 4;     // uint4 loaded per thread per CTA tile
    constexpr int NS = BK / 4;               // scales loaded per thread per CTA tile
    static_assert((BK % 4) == 0 && (WBLK % 4) == 0, "dense_tqt_mma884_k alignment");

    __shared__ uint32_t xs0[BK][NT][8][32];
    __shared__ uint32_t xs1[BK][NT][8][32];
    __shared__ uint32_t ws[ROWS_CTA][WS_STRIDE];
    __shared__ __half scs[ROWS_CTA][BK + 1];

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q = (lane >> 2) & 3;
    const int frag = (lane & 3) + (lane >= 16 ? 4 : 0);
    const int own = (lane & 1) + (lane & 28);
    const int next_lane = (lane & ~12) | (((q + 1) & 3) << 2);

    const int nblocks = cols >> 7;
    const int nwords = nblocks * WBLK;
    const int cta_row0 = int(blockIdx.x) * ROWS_CTA;
    const int row_base = cta_row0 + warp * 8;
    const int local_r = warp * 8 + frag;

    auto load_w_regs = [&](int b0, uint4 (&wp)[NP], __half (&sp)[NS]) {
        const int nb_here = min(BK, nblocks - b0);
        const int nw4 = nb_here * U4BLK;
#pragma unroll
        for (int p = 0; p < NP; ++p) {
            const int idx = p * (RWARPS * 32) + tid;
            const int lr = idx / (BK * U4BLK);
            const int c4 = idx % (BK * U4BLK);
            if (c4 < nw4) {
                const int gr = min(cta_row0 + lr, rows - 1);
                const uint4 * wr4 = reinterpret_cast<const uint4 *>(w + int64_t(gr) * nwords + int64_t(b0) * WBLK);
                wp[p] = __ldg(wr4 + c4);
            } else {
                wp[p] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
#pragma unroll
        for (int si = 0; si < NS; ++si) {
            const int idx = si * (RWARPS * 32) + tid;
            const int lr = idx / BK;
            const int sb = idx % BK;
            if (sb < nb_here) {
                const int gr = min(cta_row0 + lr, rows - 1);
                sp[si] = __ldg(sc + int64_t(gr) * nblocks + b0 + sb);
            } else {
                sp[si] = __float2half(0.f);
            }
        }
    };
    auto store_w_smem = [&](const uint4 (&wp)[NP], const __half (&sp)[NS]) {
#pragma unroll
        for (int p = 0; p < NP; ++p) {
            const int idx = p * (RWARPS * 32) + tid;
            const int lr = idx / (BK * U4BLK);
            const int c4 = idx % (BK * U4BLK);
            uint32_t * dst = &ws[lr][c4 * 4];
            dst[0] = wp[p].x;
            dst[1] = wp[p].y;
            dst[2] = wp[p].z;
            dst[3] = wp[p].w;
        }
#pragma unroll
        for (int si = 0; si < NS; ++si) {
            const int idx = si * (RWARPS * 32) + tid;
            const int lr = idx / BK;
            const int sb = idx % BK;
            scs[lr][sb] = sp[si];
        }
    };
    auto load_x_smem = [&](int b0) {
        const int nb_here = min(BK, nblocks - b0);
        const int total_slots = nb_here * NT * 32;
        for (int idx = tid; idx < total_slots; idx += RWARPS * 32) {
            const int l = idx & 31;
            const int tt = (idx >> 5) % NT;
            const int bi = (idx >> 5) / NT;
            const int lq = (l >> 2) & 3;
            const int lf = (l & 3) + (l >= 16 ? 4 : 0);
            const int gc = tt * 8 + lf;
            if (gc < ncols) {
                const uint4 * xp4 = reinterpret_cast<const uint4 *>(
                    x + int64_t(gc) * cols + (b0 + bi) * 128 + lq * 32);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint4 v = __ldg(xp4 + i);
                    xs0[bi][tt][2 * i + 0][l] = v.x;
                    xs1[bi][tt][2 * i + 0][l] = v.y;
                    xs0[bi][tt][2 * i + 1][l] = v.z;
                    xs1[bi][tt][2 * i + 1][l] = v.w;
                }
            } else {
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    xs0[bi][tt][u][l] = 0u;
                    xs1[bi][tt][u][l] = 0u;
                }
            }
        }
    };

    float acc[NT][8] = {};
    uint4 wp_cur[NP];
    __half sp_cur[NS];
    if constexpr (PREFETCH_W) {
        if (0 < nblocks) {
            load_w_regs(0, wp_cur, sp_cur);
            store_w_smem(wp_cur, sp_cur);
            load_x_smem(0);
        }
        __syncthreads();
    }

    for (int b0 = 0; b0 < nblocks; b0 += BK) {
        const int nb_here = min(BK, nblocks - b0);
        uint4 wp_nxt[NP];
        __half sp_nxt[NS];
        if constexpr (PREFETCH_W) {
            if (b0 + BK < nblocks) load_w_regs(b0 + BK, wp_nxt, sp_nxt);
        } else {
            load_w_regs(b0, wp_cur, sp_cur);
            store_w_smem(wp_cur, sp_cur);
            load_x_smem(b0);
            __syncthreads();
        }

        for (int bi = 0; bi < nb_here; ++bi) {
            const uint32_t * bp = &ws[local_r][bi * WBLK + q * WSEG];
            uint32_t E[5] = {};
#pragma unroll
            for (int wi = 0; wi < WSEG; ++wi) E[wi] = bp[wi];
            E[WSEG] = __shfl_sync(0xffffffffu, E[0], next_lane);
            const float cur_sc = __half2float(scs[local_r][bi]);
            const float sa = __shfl_sync(0xffffffffu, cur_sc, own);
            const float sb = __shfl_sync(0xffffffffu, cur_sc, own + 2);
            float t[NT][8] = {};
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const uint32_t a0 = fntk::seg_pair<C>(E, 2 * u);
                const uint32_t a1 = fntk::seg_pair<C>(E, 2 * u + 1);
#pragma unroll
                for (int tt = 0; tt < NT; ++tt) {
                    mma884(t[tt], a0, a1, xs0[bi][tt][u][lane], xs1[bi][tt][u][lane]);
                }
            }
#pragma unroll
            for (int tt = 0; tt < NT; ++tt) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    acc[tt][e] = fmaf(t[tt][e], ((e >> 1) & 1) ? sb : sa, acc[tt][e]);
                }
            }
        }

        if constexpr (PREFETCH_W) {
            if (b0 + BK < nblocks) {
                __syncthreads();
                store_w_smem(wp_nxt, sp_nxt);
                load_x_smem(b0 + BK);
                __syncthreads();
            }
        } else {
            __syncthreads();
        }
    }

#pragma unroll
    for (int tt = 0; tt < NT; ++tt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float v = acc[tt][e];
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            acc[tt][e] = v;
        }
    }
    if (q == 0) {
        const int r0 = (lane & 1) + (lane >= 16 ? 4 : 0);
        const int c0 = lane & 2;
#pragma unroll
        for (int tt = 0; tt < NT; ++tt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int gr = row_base + r0 + ((e >> 1) & 1) * 2;
                const int gc = tt * 8 + c0 + (e & 1) + (e >= 4 ? 4 : 0);
                if (gr < rows && gc < ncols)
                    y[int64_t(gc) * ldy + gr] = fntk::out_cast<OUT>(acc[tt][e]);
            }
        }
    }
#endif
}

template <class C, class OUT, int NT, int RWARPS, int BK, bool PREFETCH_W>
inline void launch_dense_tqt_mma884(const uint8_t * w, const __half * sc, const __half * x, OUT * y,
                                    int rows, int cols, int ncols, int ldy, cudaStream_t stream) {
    auto kern = dense_tqt_mma884_k<C, OUT, NT, RWARPS, BK, PREFETCH_W>;
    static std::atomic<uint64_t> carved_devs{0};
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
        const uint64_t bit = uint64_t(1) << dev;
        if ((carved_devs.load(std::memory_order_acquire) & bit) == 0) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            const bool capturing = cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone;
            if (!capturing) {
                if (cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
                    (void)cudaGetLastError();
                }
                carved_devs.fetch_or(bit, std::memory_order_release);
            }
        }
    }
    const dim3 grid(unsigned((rows + RWARPS * 8 - 1) / (RWARPS * 8)), 1u);
    kern<<<grid, RWARPS * 32, 0, stream>>>(
        reinterpret_cast<const uint32_t *>(w), sc, x, y, rows, cols, ncols, ldy);
}

template <class C, class OUT>
void dense_tqt_mma884(const uint8_t * w, const __half * sc, const __half * x, OUT * y,
                      int rows, int cols, int ncols, int ldy, cudaStream_t stream) {
    if (ncols <= 8) {
        launch_dense_tqt_mma884<C, OUT, 1, 4, 4, true>(w, sc, x, y, rows, cols, ncols, ldy, stream);
    } else {
        launch_dense_tqt_mma884<C, OUT, 2, 4, 4, true>(w, sc, x, y, rows, cols, ncols, ldy, stream);
    }
}

// Dense TQT (Basis::Tq4Rot128: xh already rotated, supports arbitrary n and output stride ldy)
template <class OUT>
void tqt_mv(const uint8_t * w, const __half * sc, const __half * xh, OUT * y, int rows, int k, int nc, int ldy,
            cudaStream_t s) {
    if (k % 128 || rows < 1 || nc < 1) throw std::invalid_argument("volta tqt: invalid shape");
    if (ldy == 0) ldy = rows;
    const dim3 grid(unsigned((rows + 3) / 4), unsigned((nc + 7) / 8), 1u);
    ex_simt_mv_k<fntk::TqtCode, 0, OUT, false, true, false, false><<<grid, 128, 0, s>>>(
        {reinterpret_cast<const uint32_t *>(w), sc}, {nullptr, nullptr}, xh, y, nullptr,
        rows, k, ldy, 1, nullptr, nc, 1, 1, nullptr, 0);
}

}  // namespace tqllm_cuda::volta_trellis
