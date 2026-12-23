// Grouped MoE expert kernels for Volta (volta_expert.hpp): the dense HMMA matvec's arithmetic (volta_gemv.cuh) per output.
#include "volta_expert.hpp"
#include "quant_kernels.cuh"
#include "common.cuh"
#include "volta_iq_formats.cuh"
#include "volta_kq_formats.cuh"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace tqllm_cuda::volta {
namespace {

// The rows [rblk * 8, + 8) of one expert (bank rows erow0 ..) times up to NT * 8 columns: column c reads input
// column cin[c] and writes output column cout[c] (-1: none). Per output the arithmetic of the dense matvec mma_k
// (volta_gemv.cuh) step for step: 16 quad-pair slots take every 16th 32-weight block, FP16 weights decoded per thread,
// Volta HMMA m8n8k4 into even / odd chains, chains added, then the 16 slots in order from 0. So a grouped output has the
// bits of the row-sliced dense matvec of its column, whatever the other columns are (tests/expert_dedup, moe_device).
// RG row groups of 8 rows per CTA (4 warps each) share the activations through L1; part: RG * NT [16][8][8] floats.
template <class F, int NT, int RG = 1>
__device__ __forceinline__ void ex_rows(const Args & a, int rblk, int erow0, const int * cin, const int * cout, int nc,
                                        const __half * __restrict__ x, __nv_bfloat16 * __restrict__ y, float (*part)[16][8][8]) {
    const int warp = int(threadIdx.x) / 32, lane = int(threadIdx.x) & 31;
    const int i = (lane & 3) + (lane >= 16 ? 4 : 0), slot = (warp % 4) * 4 + (lane & 15) / 4, rg = warp / 4;
    const int row0 = (rblk * RG + rg) * 8, srow = erow0 + min(row0 + i, a.rows - 1);
    part += rg * NT;
    const __half * xc[NT];
#pragma unroll
    for (int tt = 0; tt < NT; ++tt) {
        const int c = tt * 8 + i;
        xc[tt] = c < nc && cin[c] >= 0 ? x + int64_t(cin[c]) * a.k : nullptr;
    }
    constexpr bool kHasMin = HasMinTrait<F>::value;
    constexpr bool kOneScale = OneScaleTrait<F>::value;
    float d[NT][8] = {}, d2[kHasMin ? NT : 1][8] = {};
    const __half2 off = __float2half2_rn(1152.f);
    const int ng = a.k / 32;
    // as mma_k: the next block's weights (and, for up to 2 column tiles, its activations) load before this block's decode
    constexpr bool PX = NT <= 2;
    uint4 nx[PX ? NT : 1][4] = {};
    auto fetch_x = [&](int sb) {
        if constexpr (PX)
#pragma unroll
            for (int tt = 0; tt < NT; ++tt)
                if (xc[tt] && sb < ng)
#pragma unroll
                    for (int q = 0; q < 4; ++q) nx[tt][q] = __ldg(reinterpret_cast<const uint4 *>(xc[tt] + int64_t(sb) * 32) + q);
    };
    typename F::Blk nblk{};
    if (slot < ng) nblk = F::load(a, srow, slot);
    fetch_x(slot);
    for (int base = 0; base < ng; base += 16) {  // the same trip count for every quad pair (mma.sync needs the whole warp)
        const int g = base + slot;
        const bool have = g < ng;
        const typename F::Blk blk = nblk;
        if (g + 16 < ng) nblk = F::load(a, srow, g + 16);
        uint4 cx[PX ? NT : 1][4];
        if constexpr (PX) {
#pragma unroll
            for (int tt = 0; tt < NT; ++tt)
#pragma unroll
                for (int q = 0; q < 4; ++q) cx[tt][q] = nx[tt][q];
            fetch_x(g + 16);
        }
        Dec w{};
        if (have) w = F::decode(blk, g);
        if constexpr (NT == 1) {
            uint4 xv[4] = {};
            if constexpr (PX) {
                if (have)
#pragma unroll
                    for (int q = 0; q < 4; ++q) xv[q] = cx[0][q];
            } else if (have && xc[0]) {
#pragma unroll
                for (int q = 0; q < 4; ++q) xv[q] = __ldg(reinterpret_cast<const uint4 *>(xc[0] + int64_t(g) * 32) + q);
            }
            const uint32_t * xw = reinterpret_cast<const uint32_t *>(xv);
            if constexpr (!kHasMin) {
                const int own = (lane & 1) + (lane & 28);
                const float sa0 = __shfl_sync(0xFFFFFFFFu, w.s0, own), sb0 = __shfl_sync(0xFFFFFFFFu, w.s0, own + 2);
                const float sa1 = kOneScale ? 0.f : __shfl_sync(0xFFFFFFFFu, w.s1, own);
                const float sb1 = kOneScale ? 0.f : __shfl_sync(0xFFFFFFFFu, w.s1, own + 2);
                constexpr int JOrder[8] = {0, 4, 1, 5, 2, 6, 3, 7};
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
                if constexpr (kOneScale) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) d[0][e] = fmaf(t0[e] + t1[e], (e >> 1) & 1 ? sb0 : sa0, d[0][e]);
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        d[0][e] = fmaf(t0[e], (e >> 1) & 1 ? sb0 : sa0, fmaf(t1[e], (e >> 1) & 1 ? sb1 : sa1, d[0][e]));
                }
            } else {
                const __half2 s0 = __float2half2_rn(w.s0), s1 = __float2half2_rn(w.s1), m = __float2half2_rn(w.m);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t c = w.cw[j] ^ 0x80808080u;  // byte + 128 -> FP16 1024 + 128 + code
                    const __half2 sc = j < 4 ? s0 : s1;
                    const uint32_t lo = h2u(__hfma2(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5140)), off), sc, m));
                    const uint32_t hi = h2u(__hfma2(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5342)), off), sc, m));
                    if (j & 1) mma884(d2[0], lo, hi, xw[2 * j], xw[2 * j + 1]);
                    else mma884(d[0], lo, hi, xw[2 * j], xw[2 * j + 1]);
                }
            }
        } else {
            uint32_t lo[8], hi[8];
            if constexpr (!kHasMin) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t c = w.cw[j] ^ 0x80808080u;
                    lo[j] = h2u(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5140)), off));
                    hi[j] = h2u(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5342)), off));
                }
                const int own = (lane & 1) + (lane & 28);
                const float sa0 = __shfl_sync(0xFFFFFFFFu, w.s0, own), sb0 = __shfl_sync(0xFFFFFFFFu, w.s0, own + 2);
                const float sa1 = kOneScale ? 0.f : __shfl_sync(0xFFFFFFFFu, w.s1, own);
                const float sb1 = kOneScale ? 0.f : __shfl_sync(0xFFFFFFFFu, w.s1, own + 2);
                constexpr int JOrder[8] = {0, 4, 1, 5, 2, 6, 3, 7};
#pragma unroll
                for (int tt = 0; tt < NT; ++tt) {
                    uint4 xv[4] = {};
                    if constexpr (PX) {
                        if (have)
#pragma unroll
                            for (int q = 0; q < 4; ++q) xv[q] = cx[tt][q];
                    } else if (have && xc[tt]) {
#pragma unroll
                        for (int q = 0; q < 4; ++q) xv[q] = __ldg(reinterpret_cast<const uint4 *>(xc[tt] + int64_t(g) * 32) + q);
                    }
                    const uint32_t * xw = reinterpret_cast<const uint32_t *>(xv);
                    float t0[8] = {}, t1[8] = {};
#pragma unroll
                    for (int ii = 0; ii < 8; ++ii) {
                        const int j = kOneScale ? ii : JOrder[ii];
                        if constexpr (kOneScale) {
                            if (j & 1) mma884(t1, lo[j], hi[j], xw[2 * j], xw[2 * j + 1]);
                            else mma884(t0, lo[j], hi[j], xw[2 * j], xw[2 * j + 1]);
                        } else {
                            if (j < 4) mma884(t0, lo[j], hi[j], xw[2 * j], xw[2 * j + 1]);
                            else mma884(t1, lo[j], hi[j], xw[2 * j], xw[2 * j + 1]);
                        }
                    }
                    if constexpr (kOneScale) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) d[tt][e] = fmaf(t0[e] + t1[e], (e >> 1) & 1 ? sb0 : sa0, d[tt][e]);
                    } else {
#pragma unroll
                        for (int e = 0; e < 8; ++e)
                            d[tt][e] = fmaf(t0[e], (e >> 1) & 1 ? sb0 : sa0, fmaf(t1[e], (e >> 1) & 1 ? sb1 : sa1, d[tt][e]));
                    }
                }
            } else {
                const __half2 s0 = __float2half2_rn(w.s0), s1 = __float2half2_rn(w.s1), m = __float2half2_rn(w.m);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t c = w.cw[j] ^ 0x80808080u;  // byte + 128 -> FP16 1024 + 128 + code
                    const __half2 sc = j < 4 ? s0 : s1;
                    lo[j] = h2u(__hfma2(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5140)), off), sc, m));
                    hi[j] = h2u(__hfma2(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5342)), off), sc, m));
                }
#pragma unroll
                for (int tt = 0; tt < NT; ++tt) {
                    uint4 xv[4] = {};
                    if constexpr (PX) {
                        if (have)
#pragma unroll
                            for (int q = 0; q < 4; ++q) xv[q] = cx[tt][q];
                    } else if (have && xc[tt]) {
#pragma unroll
                        for (int q = 0; q < 4; ++q) xv[q] = __ldg(reinterpret_cast<const uint4 *>(xc[tt] + int64_t(g) * 32) + q);
                    }
                    const uint32_t * xw = reinterpret_cast<const uint32_t *>(xv);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (j & 1) mma884(d2[tt], lo[j], hi[j], xw[2 * j], xw[2 * j + 1]);
                        else mma884(d[tt], lo[j], hi[j], xw[2 * j], xw[2 * j + 1]);
                    }
                }
            }
        }
    }
    const int rb = (lane & 1) + (lane >= 16 ? 4 : 0), cb = lane & 2;
#pragma unroll
    for (int tt = 0; tt < NT; ++tt)
#pragma unroll
        for (int e = 0; e < 8; ++e)
            part[tt][slot][rb + ((e >> 1) & 1) * 2][cb + (e & 1) + (e >= 4 ? 4 : 0)] =
                kHasMin ? (d[tt][e] + d2[tt][e]) : d[tt][e];
    __syncthreads();
    part -= rg * NT;
    for (int t = int(threadIdx.x); t < RG * NT * 64; t += RG * 128) {
        const int g = t / (NT * 64), tt = (t / 64) % NT, rr = (t % 64) / 8, c = t % 8, col = tt * 8 + c;
        const int r0 = (rblk * RG + g) * 8;
        float v = 0.f;
#pragma unroll
        for (int q = 0; q < 16; ++q) v += part[g * NT + tt][q][rr][c];
        if (col < nc && cout[col] >= 0 && r0 + rr < a.rows) y[int64_t(cout[col]) * a.ld + r0 + rr] = __float2bfloat16_rn(v);
    }
}

template <class F>
__device__ __forceinline__ void ex_rows_short_k(const Args & a, int erow0, const int * cin, const int * cout, int nc,
                                                const __half * __restrict__ x, __nv_bfloat16 * __restrict__ y,
                                                int rb0, int rb1, float (*part)[16][8][8]) {
    const int warp = int(threadIdx.x) / 32, lane = int(threadIdx.x) & 31;
    const int i = (lane & 3) + (lane >= 16 ? 4 : 0), slot = warp * 4 + (lane & 15) / 4;
    const int ng = a.k / 32;  // caller guarantees ng <= 16
    const bool have = slot < ng;
    const __half * xc = i < nc && cin[i] >= 0 ? x + int64_t(cin[i]) * a.k : nullptr;
    uint4 xv[4] = {};
    if (have && xc)
#pragma unroll
        for (int q = 0; q < 4; ++q) xv[q] = __ldg(reinterpret_cast<const uint4 *>(xc + int64_t(slot) * 32) + q);
    const uint32_t * xw = reinterpret_cast<const uint32_t *>(xv);
    constexpr bool kHasMin = HasMinTrait<F>::value;
    constexpr bool kOneScale = OneScaleTrait<F>::value;
    constexpr int JOrder[8] = {0, 4, 1, 5, 2, 6, 3, 7};
    const __half2 off = __float2half2_rn(1152.f);
    const int own = (lane & 1) + (lane & 28);
    const int rb_lane = (lane & 1) + (lane >= 16 ? 4 : 0), cb_lane = lane & 2;

    typename F::Blk nblk{};
    if (have && rb0 < rb1) nblk = F::load(a, erow0 + min(rb0 * 8 + i, a.rows - 1), slot);
    for (int rb = rb0; rb < rb1; ++rb) {
        const typename F::Blk blk = nblk;
        if (have && rb + 1 < rb1) nblk = F::load(a, erow0 + min((rb + 1) * 8 + i, a.rows - 1), slot);
        Dec w{};
        if (have) w = F::decode(blk, slot);
        float d[8] = {}, d2[kHasMin ? 8 : 1] = {};
        if constexpr (!kHasMin) {
            const float sa0 = __shfl_sync(0xFFFFFFFFu, w.s0, own), sb0 = __shfl_sync(0xFFFFFFFFu, w.s0, own + 2);
            const float sa1 = kOneScale ? 0.f : __shfl_sync(0xFFFFFFFFu, w.s1, own);
            const float sb1 = kOneScale ? 0.f : __shfl_sync(0xFFFFFFFFu, w.s1, own + 2);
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
            if constexpr (kOneScale) {
#pragma unroll
                for (int e = 0; e < 8; ++e) d[e] = fmaf(t0[e] + t1[e], (e >> 1) & 1 ? sb0 : sa0, d[e]);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    d[e] = fmaf(t0[e], (e >> 1) & 1 ? sb0 : sa0, fmaf(t1[e], (e >> 1) & 1 ? sb1 : sa1, d[e]));
            }
        } else {
            const __half2 s0 = __float2half2_rn(w.s0), s1 = __float2half2_rn(w.s1), m = __float2half2_rn(w.m);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t c = w.cw[j] ^ 0x80808080u;
                const __half2 sc = j < 4 ? s0 : s1;
                const uint32_t lo = h2u(__hfma2(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5140)), off), sc, m));
                const uint32_t hi = h2u(__hfma2(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5342)), off), sc, m));
                if (j & 1) mma884(d2, lo, hi, xw[2 * j], xw[2 * j + 1]);
                else mma884(d, lo, hi, xw[2 * j], xw[2 * j + 1]);
            }
        }
#pragma unroll
        for (int e = 0; e < 8; ++e)
            part[0][slot][rb_lane + ((e >> 1) & 1) * 2][cb_lane + (e & 1) + (e >= 4 ? 4 : 0)] =
                kHasMin ? (d[e] + d2[e]) : d[e];
        __syncthreads();
        if (threadIdx.x < 64) {
            const int rr = int(threadIdx.x) / 8, c = int(threadIdx.x) % 8, r0 = rb * 8;
            float v = 0.f;
#pragma unroll
            for (int q = 0; q < 16; ++q) v += part[0][q][rr][c];
            if (c < nc && cout[c] >= 0 && r0 + rr < a.rows) y[int64_t(cout[c]) * a.ld + r0 + rr] = __float2bfloat16_rn(v);
        }
        if (rb + 1 < rb1) __syncthreads();
    }
}

// ---- decode: CTA = 8 rows of one assignment (or one dedup group's expert x up to kDedupCols columns) ----
template <class F>
__global__ void __launch_bounds__(128) ex_mv_k(Args a, Args b, const __half * __restrict__ x, __nv_bfloat16 * ya,
                                               __nv_bfloat16 * yb, const int * __restrict__ ids, int ngroups, int topk,
                                               int per_expert, int dedup, int rbs) {
#if TQLLM_VOLTA_BODY
    __shared__ float part[1][16][8][8];
    __shared__ int cin[kDedupCols], cout[kDedupCols];
    if (blockIdx.z) a = b, ya = yb;
    const int nrb = (a.rows + 7) / 8;
    const int rb0 = int(blockIdx.x) * rbs, rb1 = min(nrb, rb0 + rbs);
    for (int g = int(blockIdx.y); g < ngroups; g += int(gridDim.y)) {
        int e, nc;
        if (dedup) {
            const int * d = ids + int64_t(g) * kDedupStride;
            e = __ldg(d);
            if (e < 0) return;  // the list ends at the first expert -1 (block-uniform)
            nc = __ldg(d + 1);
            if (int(threadIdx.x) < nc) cin[threadIdx.x] = __ldg(d + 2 + threadIdx.x), cout[threadIdx.x] = __ldg(d + 2 + kDedupCols + threadIdx.x);
        } else {
            e = __ldg(ids + g);
            if (e < 0) return;  // assignment skipped by this launch
            nc = 1;
            if (threadIdx.x == 0) cin[0] = per_expert ? g : g / topk, cout[0] = g;
        }
        __syncthreads();
        if (rbs > 1 && a.k <= 512) {
            ex_rows_short_k<F>(a, e * a.rows, cin, cout, nc, x, ya, rb0, rb1, part);
        } else {
            for (int rb = rb0; rb < rb1; ++rb) {
                ex_rows<F, 1>(a, rb, e * a.rows, cin, cout, nc, x, ya, part);
                if (rb + 1 < rb1) __syncthreads();
            }
        }
        if (!dedup) break;
        if (g + int(gridDim.y) < ngroups) __syncthreads();  // cin / cout / part are rewritten by the next group
    }
#endif
}

// ---- prefill: CTA = 8 GRG rows x 64 assignments of one expert; the same per-output arithmetic as decode (GRG 2 measured
// no faster on the V100) ----
constexpr int GC = 64, GRG = 1;
constexpr size_t kGemmPart = size_t(GRG) * (GC / 8) * 16 * 8 * 8 * sizeof(float);  // dynamic shared memory (32 KB per group)
template <class F>
__global__ void __launch_bounds__(128 * GRG) ex_gemm_k(Args a, const __half * __restrict__ x, __nv_bfloat16 * __restrict__ y,
                                                 const int * __restrict__ counts, const int * __restrict__ groups, int capacity,
                                                 int topk, int per_expert, int rbs) {
#if TQLLM_VOLTA_BODY
    extern __shared__ float gpart[];
    auto part = reinterpret_cast<float (*)[16][8][8]>(gpart);
    __shared__ int cin[GC], cout[GC];
    const int e = int(blockIdx.z), nc = __ldg(counts + e), col0 = int(blockIdx.y) * GC;
    if (col0 >= nc) return;
    if (int(threadIdx.x) < GC) {
        const int as = col0 + int(threadIdx.x) < nc ? __ldg(groups + int64_t(e) * capacity + col0 + threadIdx.x) : -1;
        cin[threadIdx.x] = as < 0 ? -1 : per_expert ? as : as / topk;
        cout[threadIdx.x] = as;
    }
    __syncthreads();
    // rbs row blocks one after the other: the 64 columns' activations stay in L1 (short k: the down projection; 8 -> 32
    // row blocks: A3B 13.6K prefill 2,463 -> 2,488 tok/s on the V100)
    const int nrb = (a.rows + 8 * GRG - 1) / (8 * GRG);
    for (int rb = int(blockIdx.x) * rbs; rb < min(nrb, (int(blockIdx.x) + 1) * rbs); ++rb) {
        ex_rows<F, GC / 8, GRG>(a, rb, e * a.rows, cin, cout, GC, x, y, part);
        __syncthreads();  // part is rewritten by the next row block
    }
#endif
}

template <class F>
void mv_go(const Args & a, const Args & b, const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb, const int * ids,
           int ngroups, int topk, bool per_expert, bool dedup, cudaStream_t s) {
    const int nrb = (a.rows + 7) / 8;
    const int rbs = (!b.w && ((a.k <= 512 && a.rows >= 32) || (a.k <= 1024 && a.rows >= 1024))) ? 4 : 1;
    const dim3 grid(unsigned((nrb + rbs - 1) / rbs), unsigned(dedup ? std::min(ngroups, kDedupGridGroups) : ngroups), b.w ? 2u : 1u);
    ex_mv_k<F><<<grid, 128, 0, s>>>(a, b, x, ya, yb, ids, ngroups, topk, per_expert ? 1 : 0, dedup ? 1 : 0, rbs);
}
template <class F>
void gemm_go(const Args & a, const __half * x, __nv_bfloat16 * y, const int * counts, const int * groups, int capacity,
             int experts, int topk, bool per_expert, cudaStream_t s) {
    static tqllm_dev::PerDevice opt_in;
    opt_in.once([&] { tqllm_dev::set_dyn_smem(ex_gemm_k<F>, int(kGemmPart), "volta ex_gemm_k"); });
    const int nrb = (a.rows + 8 * GRG - 1) / (8 * GRG), rbs = a.k <= 1024 ? 32 : 1;
    const dim3 grid(unsigned((nrb + rbs - 1) / rbs), unsigned((capacity + GC - 1) / GC), unsigned(experts));
    ex_gemm_k<F><<<grid, 128 * GRG, kGemmPart, s>>>(a, x, y, counts, groups, capacity, topk, per_expert ? 1 : 0, rbs);
}

}  // namespace

bool ex_supported(int fmt) {
    return fmt == 0 || fmt == 1 || fmt == 2 || fmt == 4 || fmt == 5 || fmt == 6 || fmt == 7 || fmt == 10 || fmt == 13 || fmt == 14 || fmt == 15 || fmt == 18 || fmt == 19 || fmt == 20;
}

void ex_matvec(int fmt, const uint8_t * wa, const void * auxa, const uint8_t * wb, const void * auxb, const __half * x,
               __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows, int k, const int * ids, int ngroups, int topk,
               bool per_expert, bool dedup, cudaStream_t s) {
    if (!wa || !x || !ya || !ids || rows <= 0 || k % 32 || ngroups <= 0 || ngroups > 65535 || topk <= 0 || (wb && !yb))
        throw std::invalid_argument("volta ex_matvec: invalid shape");
    const Args a{wa, auxa, rows, k, rows, nullptr}, b{wb, auxb, rows, k, rows, nullptr};
    switch (fmt) {
        case 0: mv_go<U4h>(a, b, x, ya, yb, ids, ngroups, topk, per_expert, dedup, s); break;
        case 1: mv_go<K4>(a, b, x, ya, yb, ids, ngroups, topk, per_expert, dedup, s); break;
        case 2: mv_go<K3>(a, b, x, ya, yb, ids, ngroups, topk, per_expert, dedup, s); break;
        case 6: mv_go<K5>(a, b, x, ya, yb, ids, ngroups, topk, per_expert, dedup, s); break;
        case 7: mv_go<K6>(a, b, x, ya, yb, ids, ngroups, topk, per_expert, dedup, s); break;
        case 15: mv_go<I8h>(a, b, x, ya, yb, ids, ngroups, topk, per_expert, dedup, s); break;
        case 18: mv_go<Q8e>(a, b, x, ya, yb, ids, ngroups, topk, per_expert, dedup, s); break;
        case 19: mv_go<U5h>(a, b, x, ya, yb, ids, ngroups, topk, per_expert, dedup, s); break;
        case 20: mv_go<U5s>(a, b, x, ya, yb, ids, ngroups, topk, per_expert, dedup, s); break;
        case 4: mv_go<Iq3s>(a, b, x, ya, yb, ids, ngroups, topk, per_expert, dedup, s); break;
        case 5: mv_go<Iq3x>(a, b, x, ya, yb, ids, ngroups, topk, per_expert, dedup, s); break;
        case 10: mv_go<Iq2s>(a, b, x, ya, yb, ids, ngroups, topk, per_expert, dedup, s); break;
        case 13: mv_go<Iq4x>(a, b, x, ya, yb, ids, ngroups, topk, per_expert, dedup, s); break;
        case 14: mv_go<Iq4l>(a, b, x, ya, yb, ids, ngroups, topk, per_expert, dedup, s); break;
        default: throw std::invalid_argument("volta ex_matvec: no Volta expert kernel for u4h-family format " + std::to_string(fmt));
    }
}

void ex_gemm(int fmt, const uint8_t * w, const void * aux, const __half * x, __nv_bfloat16 * y, int rows, int k,
             const int * counts, const int * groups, int capacity, int experts, int topk, bool per_expert, cudaStream_t s) {
    if (!w || !x || !y || !counts || !groups || rows <= 0 || k % 32 || capacity <= 0 || capacity > 65535 * GC ||
        experts <= 0 || experts > 65535 || topk <= 0)
        throw std::invalid_argument("volta ex_gemm: invalid shape");
    const Args a{w, aux, rows, k, rows, nullptr};
    switch (fmt) {
        case 0: gemm_go<U4h>(a, x, y, counts, groups, capacity, experts, topk, per_expert, s); break;
        case 1: gemm_go<K4>(a, x, y, counts, groups, capacity, experts, topk, per_expert, s); break;
        case 2: gemm_go<K3>(a, x, y, counts, groups, capacity, experts, topk, per_expert, s); break;
        case 6: gemm_go<K5>(a, x, y, counts, groups, capacity, experts, topk, per_expert, s); break;
        case 7: gemm_go<K6>(a, x, y, counts, groups, capacity, experts, topk, per_expert, s); break;
        case 15: gemm_go<I8h>(a, x, y, counts, groups, capacity, experts, topk, per_expert, s); break;
        case 18: gemm_go<Q8e>(a, x, y, counts, groups, capacity, experts, topk, per_expert, s); break;
        case 19: gemm_go<U5h>(a, x, y, counts, groups, capacity, experts, topk, per_expert, s); break;
        case 20: gemm_go<U5s>(a, x, y, counts, groups, capacity, experts, topk, per_expert, s); break;
        case 4: gemm_go<Iq3s>(a, x, y, counts, groups, capacity, experts, topk, per_expert, s); break;
        case 5: gemm_go<Iq3x>(a, x, y, counts, groups, capacity, experts, topk, per_expert, s); break;
        case 10: gemm_go<Iq2s>(a, x, y, counts, groups, capacity, experts, topk, per_expert, s); break;
        case 13: gemm_go<Iq4x>(a, x, y, counts, groups, capacity, experts, topk, per_expert, s); break;
        case 14: gemm_go<Iq4l>(a, x, y, counts, groups, capacity, experts, topk, per_expert, s); break;
        default: throw std::invalid_argument("volta ex_gemm: no Volta expert kernel for u4h-family format " + std::to_string(fmt));
    }
}

}  // namespace tqllm_cuda::volta
