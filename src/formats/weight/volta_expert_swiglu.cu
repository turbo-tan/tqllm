// Fused Volta (sm_70) MoE gate + up + BF16-rounded SwiGLU kernel (bit-identical to ex_matvec + fn_swiglu_bf16_h).
#include "volta_expert.hpp"
#include "volta_iq_formats.cuh"
#include "volta_kq_formats.cuh"
#include "quant_kernels.cuh"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace tqllm_cuda::volta {
namespace {

template <class F>
__global__ void __launch_bounds__(128) ex_mv_swiglu_k(
    Args ag, Args au, const __half * __restrict__ x, __half * __restrict__ ax,
    const int * __restrict__ ids, int ngroups, int topk, int dedup) {
#if TQLLM_VOLTA_BODY
    __shared__ float part_g[16][8][8], part_u[16][8][8];
    __shared__ int cin[kDedupCols], cout[kDedupCols];
    const int warp = int(threadIdx.x) / 32, lane = int(threadIdx.x) & 31;
    const int i = (lane & 3) + (lane >= 16 ? 4 : 0), slot = warp * 4 + (lane & 15) / 4;
    const int row0 = int(blockIdx.x) * 8;
    const __half2 off = __float2half2_rn(1152.f);
    const int ng = ag.k / 32;
    constexpr bool kHasMin = HasMinTrait<F>::value;
    constexpr bool kOneScale = OneScaleTrait<F>::value;
    constexpr int JOrder[8] = {0, 4, 1, 5, 2, 6, 3, 7};
    const int own = (lane & 1) + (lane & 28);

    for (int g = int(blockIdx.y); g < ngroups; g += int(gridDim.y)) {
        int e, nc;
        if (dedup) {
            const int * d = ids + int64_t(g) * kDedupStride;
            e = __ldg(d);
            if (e < 0) return;
            nc = __ldg(d + 1);
            if (int(threadIdx.x) < nc) cin[threadIdx.x] = __ldg(d + 2 + threadIdx.x), cout[threadIdx.x] = __ldg(d + 2 + kDedupCols + threadIdx.x);
        } else {
            e = __ldg(ids + g);
            if (e < 0) return;
            nc = 1;
            if (threadIdx.x == 0) cin[0] = g / topk, cout[0] = g;
        }
        __syncthreads();
        const int srow = e * ag.rows + min(row0 + i, ag.rows - 1);
        const __half * xc = i < nc && cin[i] >= 0 ? x + int64_t(cin[i]) * ag.k : nullptr;
        float dg[8] = {}, dg2[kHasMin ? 8 : 1] = {};
        float du[8] = {}, du2[kHasMin ? 8 : 1] = {};
        typename F::Blk nb_g{};
        if (slot < ng) nb_g = F::load(ag, srow, slot);
        for (int base = 0; base < ng; base += 16) {
            const int sb = base + slot;
            const bool have = sb < ng;
            uint4 xv[4] = {};
            if (have && xc)
#pragma unroll
                for (int q = 0; q < 4; ++q) xv[q] = __ldg(reinterpret_cast<const uint4 *>(xc + int64_t(sb) * 32) + q);
            const uint32_t * xw = reinterpret_cast<const uint32_t *>(xv);
            auto run_one = [&](const typename F::Blk & blk, float (&acc)[8], float (&acc2)[kHasMin ? 8 : 1]) {
                Dec w{};
                if (have) w = F::decode(blk, sb);
                if constexpr (!kHasMin) {
                    float t0[8] = {}, t1[8] = {};
#pragma unroll
                    for (int ii = 0; ii < 8; ++ii) {
                        const int j = kOneScale ? ii : JOrder[ii];
                        const uint32_t c = w.cw[j] ^ 0x80808080u;
                        const uint32_t lo = h2u(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5140)), off));
                        const uint32_t hi = h2u(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5342)), off));
                        if constexpr (kOneScale) {
                            if (j & 1) mma884(t1, lo, hi, xw[2 * j], xw[2 * j + 1]);
                            else mma884(t0, lo, hi, xw[2 * j], xw[2 * j + 1]);
                        } else {
                            if (j < 4) mma884(t0, lo, hi, xw[2 * j], xw[2 * j + 1]);
                            else mma884(t1, lo, hi, xw[2 * j], xw[2 * j + 1]);
                        }
                    }
                    const float s0a = __shfl_sync(0xFFFFFFFFu, w.s0, own), s0b = __shfl_sync(0xFFFFFFFFu, w.s0, own + 2);
                    const float s1a = kOneScale ? 0.f : __shfl_sync(0xFFFFFFFFu, w.s1, own);
                    const float s1b = kOneScale ? 0.f : __shfl_sync(0xFFFFFFFFu, w.s1, own + 2);
                    if constexpr (kOneScale) {
#pragma unroll
                        for (int e2 = 0; e2 < 8; ++e2)
                            acc[e2] = fmaf(t0[e2] + t1[e2], (e2 >> 1) & 1 ? s0b : s0a, acc[e2]);
                    } else {
#pragma unroll
                        for (int e2 = 0; e2 < 8; ++e2)
                            acc[e2] = fmaf(t0[e2], (e2 >> 1) & 1 ? s0b : s0a, fmaf(t1[e2], (e2 >> 1) & 1 ? s1b : s1a, acc[e2]));
                    }
                } else {
                    const __half2 s0 = __float2half2_rn(w.s0), s1 = __float2half2_rn(w.s1), m = __float2half2_rn(w.m);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t c = w.cw[j] ^ 0x80808080u;
                        const __half2 sc = j < 4 ? s0 : s1;
                        const uint32_t lo = h2u(__hfma2(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5140)), off), sc, m));
                        const uint32_t hi = h2u(__hfma2(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5342)), off), sc, m));
                        if (j & 1) mma884(acc2, lo, hi, xw[2 * j], xw[2 * j + 1]);
                        else mma884(acc, lo, hi, xw[2 * j], xw[2 * j + 1]);
                    }
                }
            };
            run_one(nb_g, dg, dg2);
            if (sb + 16 < ng) nb_g = F::load(ag, srow, sb + 16);
            typename F::Blk bu{};
            if (have) bu = F::load(au, srow, sb);
            run_one(bu, du, du2);
        }
        const int rb = (lane & 1) + (lane >= 16 ? 4 : 0), cb = lane & 2;
#pragma unroll
        for (int e2 = 0; e2 < 8; ++e2) {
            const int rr = rb + ((e2 >> 1) & 1) * 2, cc = cb + (e2 & 1) + (e2 >= 4 ? 4 : 0);
            part_g[slot][rr][cc] = kHasMin ? (dg[e2] + dg2[e2]) : dg[e2];
            part_u[slot][rr][cc] = kHasMin ? (du[e2] + du2[e2]) : du[e2];
        }
        __syncthreads();
        if (threadIdx.x < 64) {
            const int rr = int(threadIdx.x) / 8, c = int(threadIdx.x) % 8;
            float vg = 0.f, vu = 0.f;
#pragma unroll
            for (int q = 0; q < 16; ++q) { vg += part_g[q][rr][c]; vu += part_u[q][rr][c]; }
            if (c < nc && cout[c] >= 0 && row0 + rr < ag.rows) {
                const float bg_f = __bfloat162float(__float2bfloat16_rn(vg));
                const float bu_f = __bfloat162float(__float2bfloat16_rn(vu));
                ax[int64_t(cout[c]) * ag.ld + row0 + rr] = __float2half_rn((bg_f / (1.f + expf(-bg_f))) * bu_f);
            }
        }
        if (!dedup) break;
        if (g + int(gridDim.y) < ngroups) __syncthreads();
    }
#endif
}

template <class F>
void swiglu_go(const Args & ag, const Args & au, const __half * x, __half * ax,
               const int * ids, int ngroups, int topk, bool dedup, cudaStream_t s) {
    const dim3 grid(unsigned((ag.rows + 7) / 8), unsigned(dedup ? std::min(ngroups, kDedupGridGroups) : ngroups));
    ex_mv_swiglu_k<F><<<grid, 128, 0, s>>>(ag, au, x, ax, ids, ngroups, topk, dedup ? 1 : 0);
}

}  // namespace

bool ex_swiglu_supported(int fmt_g, int fmt_u) {
    return fmt_g == fmt_u && ex_supported(fmt_g);
}

void ex_matvec_swiglu(int fmt_g, int fmt_u, const uint8_t * wg, const void * auxg, const uint8_t * wu, const void * auxu,
                      const __half * x, __half * ax, int rows, int k, const int * ids, int ngroups, int topk,
                      bool dedup, cudaStream_t s) {
    if (!ex_swiglu_supported(fmt_g, fmt_u) || !wg || !wu || !x || !ax || !ids || rows <= 0 || k % 32 ||
        ngroups <= 0 || ngroups > 65535 || topk <= 0)
        throw std::invalid_argument("volta ex_matvec_swiglu: invalid shape or format");
    const Args ag{wg, auxg, rows, k, rows, nullptr}, au{wu, auxu, rows, k, rows, nullptr};
    switch (fmt_g) {
        case 0: swiglu_go<U4h>(ag, au, x, ax, ids, ngroups, topk, dedup, s); break;
        case 1: swiglu_go<K4>(ag, au, x, ax, ids, ngroups, topk, dedup, s); break;
        case 2: swiglu_go<K3>(ag, au, x, ax, ids, ngroups, topk, dedup, s); break;
        case 4: swiglu_go<Iq3s>(ag, au, x, ax, ids, ngroups, topk, dedup, s); break;
        case 5: swiglu_go<Iq3x>(ag, au, x, ax, ids, ngroups, topk, dedup, s); break;
        case 6: swiglu_go<K5>(ag, au, x, ax, ids, ngroups, topk, dedup, s); break;
        case 7: swiglu_go<K6>(ag, au, x, ax, ids, ngroups, topk, dedup, s); break;
        case 10: swiglu_go<Iq2s>(ag, au, x, ax, ids, ngroups, topk, dedup, s); break;
        case 13: swiglu_go<Iq4x>(ag, au, x, ax, ids, ngroups, topk, dedup, s); break;
        case 14: swiglu_go<Iq4l>(ag, au, x, ax, ids, ngroups, topk, dedup, s); break;
        case 15: swiglu_go<I8h>(ag, au, x, ax, ids, ngroups, topk, dedup, s); break;
        case 18: swiglu_go<Q8e>(ag, au, x, ax, ids, ngroups, topk, dedup, s); break;
        default: throw std::invalid_argument("volta ex_matvec_swiglu: unsupported format " + std::to_string(fmt_g));
    }
}

}  // namespace tqllm_cuda::volta
