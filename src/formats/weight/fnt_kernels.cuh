#pragma once
// Trellis expert kernels shared by FNT (640- and 512-weight scale groups, fnt.cu / fnt_g512.cu) and the TQT expert view
// (tqt_experts.cu). Format text: fnt.cu's header and docs/reference/formats.md "FNT" / "TQT".
//
// A code C fixes KB (stream bits per weight pair: FNT 4..7, TQT 8), NB (128-blocks per FP16 scale: 5 or 4 for FNT, 1 for
// TQT) and the window decoder (FNT: c2 on a 16-bit window; TQT: c2 on an 18-bit window, tqt_decode.cuh pair_win). Pair p of
// a block reads its window at bit p * KB of the block's cyclic KB * 64-bit stream. Device layout: streams [rows][cols / 128]
// [KB * 8 B], scales [rows][cols / (128 NB)] FP16. Inputs and outputs are in the plain basis: every kernel rotates its
// inputs per 128-block (x' = H D x / sqrt(128), TQ4's signs) in FP32 and rounds them to FP16 once.
//
// Exactness: one per-row order in every decode-type kernel (expert matvec, dedup, grouped) and the prefill GEMM: per
// group the NB block MMAs in one FP32 accumulator, c = s * tmp + c per group, the k-parts summed in part order: the same
// numbers for every kernel, column set and grid (tests/fnt_format.cu, tests/tqt_experts.cu).
#include "fnt.cuh"
#include "device_caps.hpp"
#include "quant_kernels.cuh"
#include "trellis_common.cuh"
#include "volta_trellis.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace tqllm_cuda {

// one kernel call of a trellis matrix (the public entry points in fnt.cu fill it; each code's .cu runs it)
enum class TrellisOp { MatvecBf16, MatvecBf16Pair, MatvecF32, Dedup, DedupPair, Grouped, Dequant };
struct TrellisCall {
    TrellisOp op;
    Trellis t;
    const void * w; const __half * sc; const __half * x; void * y;
    const void * wb; const __half * scb; void * yb;
    int rows, cols, experts;
    const int * ids; int topk; bool per_expert;
    const int * dmap; int ngroups;
    const int * counts; const int * groups; int capacity;
    bool pre_rotated;
    unsigned gy;
    cudaStream_t s;
};
void trellis_run_g640(const TrellisCall &);      // fnt.cu
void trellis_run_g640_mix(const TrellisCall &);  // fnt_mix.cu
void trellis_run_g512(const TrellisCall &);      // fnt_g512.cu
void trellis_run_tqt(const TrellisCall &);       // tqt_experts.cu

namespace fntk {
using namespace tqllm_dev;
// ---- tensor-core kernel (all expert paths) ----
// CTA = 8 warps = RT 16-row tiles x KG k-parts (KG = 4, 2 or 1: the largest that divides the scale groups per row; RT =
// 8 / KG). Lane (g, t) of a warp decodes rows g and g + 8 of its tile, segment t (pairs 16t .. 16t + 15, weights
// 32t .. 32t + 31) of each 128-block; MMA u takes pairs 2u, 2u + 1 (TQT's k order, the inputs loaded to match).
constexpr int kCols = 4, kXPad = 8;  // columns per pass (half an MMA n tile: 3 CTAs per SM); FP16 row padding of the staged inputs
__host__ __device__ constexpr int kparts_ng(int ng) { return ng % 4 == 0 ? 4 : ng % 2 == 0 ? 2 : 1; }
// Segment load / decode: for KB == 8 (TQT, 64-byte blocks, 16-byte aligned segments), one 128-bit load + one 32-bit L1-hit load
template <class C> __device__ __forceinline__ void load_seg_words(const uint32_t * __restrict__ blk, int t, uint32_t (&E)[5]) {
    if constexpr (C::KB == 8) {
        const uint4 v = __ldg(reinterpret_cast<const uint4 *>(blk + 4 * t));
        E[0] = v.x; E[1] = v.y; E[2] = v.z; E[3] = v.w;
        E[4] = __ldg(blk + ((4 * t + 4) & 15));
    } else {
        seg_words<C::KB>(blk, t, E);
    }
}
template <class C> __device__ __forceinline__ uint32_t load_seg_pair(const uint32_t (&E)[5], int j) {
    if constexpr (C::KB == 8) return tqtk::pair(E, j);
    else return seg_pair<C>(E, j);
}
// Bank-conflict-free bijection on 16 uint4s per (block, tok): both store (lanes 0..7 varying t0, i) and load (varying tok0, t) hit 8 distinct 4-bank slots.
__device__ __forceinline__ int xs_swiz(int tok, int t, int i) {
    return ((i & 1) << 3) | (((tok ^ (i >> 1)) & 1) << 2) | (((t >> 1) ^ (i & 1)) << 1) | (t & 1);
}
// One pass: rows [row0, row0 + RT * 16) of expert e against nc <= XCOLS staged columns xs [XCOLS][cols + kXPad]; returns the
// lane's 4 outputs (rows g, g + 8 x columns 2t, 2t + 1) on the k-part-0 warps (valid = true)
template <class C, bool NC1 = false>
__device__ __forceinline__ void mma_pass(const uint32_t * __restrict__ w, const __half * __restrict__ sc, const __half * xs,
                                         int64_t erow0, int rows_left, int cols, int nc, float * red, float (&out)[4], bool & valid) {
    constexpr int NW = 2 * C::KB;
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32, g = lane / 4, t = lane % 4;
    const int ng = cols / C::G, KG = kparts_ng(ng), kp = warp % KG, rt = warp / KG;
    const int gpp = ng / KG;  // scale groups per k-part
    const int nb = cols / 128, xstride = cols + kXPad;
    const int ra = min(rt * 16 + g, rows_left - 1), rb = min(rt * 16 + g + 8, rows_left - 1);
    const uint32_t * wa = w + (erow0 + ra) * int64_t(nb) * NW;
    const uint32_t * wb = w + (erow0 + rb) * int64_t(nb) * NW;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    for (int gi = kp * gpp; gi < (kp + 1) * gpp; ++gi) {
        float tmp[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int bb = 0; bb < C::NB; ++bb) {
            const int b = gi * C::NB + bb;
            uint32_t Ea[5], Eb[5];
            load_seg_words<C>(wa + b * NW, t, Ea);
            load_seg_words<C>(wb + b * NW, t, Eb);
            if constexpr (NC1) {
                const uint4 * xp = reinterpret_cast<const uint4 *>(xs + b * 128 + t * 32);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint4 xv = g == 0 ? xp[i] : make_uint4(0, 0, 0, 0);
                    const int u0 = 2 * i, u1 = 2 * i + 1;
                    mma_f16(tmp, load_seg_pair<C>(Ea, 2 * u0), load_seg_pair<C>(Eb, 2 * u0), load_seg_pair<C>(Ea, 2 * u0 + 1),
                            load_seg_pair<C>(Eb, 2 * u0 + 1), xv.x, xv.y);
                    mma_f16(tmp, load_seg_pair<C>(Ea, 2 * u1), load_seg_pair<C>(Eb, 2 * u1), load_seg_pair<C>(Ea, 2 * u1 + 1),
                            load_seg_pair<C>(Eb, 2 * u1 + 1), xv.z, xv.w);
                }
            } else {
                const uint4 * xp = reinterpret_cast<const uint4 *>(xs + min(g, kCols - 1) * xstride + b * 128 + t * 32);
                uint4 x4[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) x4[i] = g < nc ? xp[i] : make_uint4(0, 0, 0, 0);
                const uint32_t * xw = reinterpret_cast<const uint32_t *>(x4);
#pragma unroll
                for (int u = 0; u < 8; ++u)
                    mma_f16(tmp, load_seg_pair<C>(Ea, 2 * u), load_seg_pair<C>(Eb, 2 * u), load_seg_pair<C>(Ea, 2 * u + 1),
                            load_seg_pair<C>(Eb, 2 * u + 1), xw[2 * u], xw[2 * u + 1]);
            }
        }
        const float sa = __half2float(__ldg(sc + (erow0 + ra) * ng + gi)), sb = __half2float(__ldg(sc + (erow0 + rb) * ng + gi));
        c[0] = __fadd_rn(c[0], __fmul_rn(sa, tmp[0])); c[1] = __fadd_rn(c[1], __fmul_rn(sa, tmp[1]));  // product, then sum:
        c[2] = __fadd_rn(c[2], __fmul_rn(sb, tmp[2])); c[3] = __fadd_rn(c[3], __fmul_rn(sb, tmp[3]));  // k_gemm's order
    }
    if (KG > 1) {
        __syncthreads();  // red is free (the previous pass read it)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[(warp * 32 + lane) * 4 + i] = c[i];
        __syncthreads();
        if (kp == 0)
            for (int q = 1; q < KG; ++q)
#pragma unroll
                for (int i = 0; i < 4; ++i) c[i] += red[((warp + q) * 32 + lane) * 4 + i];
    }
    valid = kp == 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = c[i];
}
// shared layout: xs [xcols][cols + kXPad] FP16, then red [8 warps][32][4] F32
__host__ __device__ constexpr size_t mma_smem(int cols, int xcols = kCols) { return size_t(xcols) * (cols + kXPad) * 2 + 8 * 32 * 4 * 4; }
// stage nc active columns (input rows in_rows[c]) rotated
template <class C, bool MIX>
__device__ __forceinline__ void stage_cols(__half * xs, const __half * x, const int * in_rows, int nc, int cols) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32, nb = cols / 128, xstride = cols + kXPad;
    if constexpr (MIX) {  // warp per (column, 640-group)
        static_assert(C::NB == 5, "FNT-kX: 640-weight groups only");
        const int ng = cols / C::G;
        for (int q = warp; q < nc * ng; q += 8) {
            const int c = q / ng, gi = q % ng;
            __half * dst = xs + c * xstride + gi * C::G;
            stage_group_mix(x + int64_t(in_rows[c]) * cols + gi * C::G, dst, lane);
        }
    } else {
        for (int q = warp; q < nc * nb; q += 8) {
            const int c = q / nb, b = q % nb;
            stage_block(x + int64_t(in_rows[c]) * cols + b * 128, xs + c * xstride + b * 128, lane);
        }
    }
}
// work item -> (expert, up to 8 (input row, output row) pairs); MODE 0: assignment a = blockIdx.y (ids, topk; id -1 skipped);
// 1: dedup map entry; 2: moe_group lists (the expert's tokens 8 at a time)
template <class C, int MODE, class T, bool MIX>
__global__ void __launch_bounds__(256, C::KB % 2 ? 2 : 3) k_mma(const uint32_t * __restrict__ w, const __half * __restrict__ sc,
                                                const __half * __restrict__ x, T * __restrict__ y, int rows, int cols,
                                                int experts, const int * __restrict__ ids, int topk, bool per_expert,
                                                const int * __restrict__ dmap, int ngroups, const int * __restrict__ counts,
                                                const int * __restrict__ groups, int capacity) {
    constexpr int XCOLS = (MODE == 0) ? 1 : kCols;
    extern __shared__ __align__(16) unsigned char smem[];
    __half * xs = reinterpret_cast<__half *>(smem);
    float * red = reinterpret_cast<float *>(smem + size_t(XCOLS) * (cols + kXPad) * 2);
    __shared__ int in_rows[kCols], out_rows[kCols];
    const int lane = threadIdx.x & 31, g = lane / 4, t = lane % 4;
    const int KG = kparts_ng(cols / C::G), RT = 8 / KG, rt = (threadIdx.x / 32) / KG;
    const int row0 = blockIdx.x * RT * 16;
    if (row0 >= rows) return;
    // MODE 0, id -1: the assignment belongs to another launch (the decode split path's hit / miss lists, hot / cold banks):
    // nothing is written, as in the u4h kernels (whole block, before any barrier). An id >= experts still writes NaN.
    if (MODE == 0 && ids && ids[blockIdx.y] < 0) return;
    const int rows_left = rows - row0;
    for (int it = 0; ; ++it) {
        const int item = int(blockIdx.y) + it * int(gridDim.y);
        int expert = 0, total = 0;
        if (MODE == 0) { if (it > 0) break; expert = ids ? ids[blockIdx.y] : 0; total = 1; }
        else if (MODE == 1) { if (item >= ngroups) break; const int * e = dmap + int64_t(item) * kDedupStride; expert = e[0]; total = e[0] < 0 ? 0 : e[1]; if (e[0] < 0) break; }
        else { if (item >= experts) break; expert = item; total = counts[item]; }
        const bool bad = MODE == 0 && expert >= experts;  // id -1 returned above
        for (int c0 = 0; c0 < total; c0 += kCols) {
            const int nc = min(kCols, total - c0);
            __syncthreads();  // the previous pass finished reading xs / in_rows
            if (threadIdx.x < nc) {
                int in = 0, o = 0;
                if (MODE == 0) { o = blockIdx.y; in = per_expert ? o : o / topk; }
                else if (MODE == 1) { const int * e = dmap + int64_t(item) * kDedupStride; in = e[2 + c0 + threadIdx.x]; o = e[2 + kDedupCols + c0 + threadIdx.x]; }
                else { o = groups[int64_t(item) * capacity + c0 + threadIdx.x]; in = per_expert ? o : o / topk; }
                in_rows[threadIdx.x] = in; out_rows[threadIdx.x] = o;
            }
            __syncthreads();
            stage_cols<C, MIX>(xs, x, in_rows, nc, cols);
            __syncthreads();
            float v[4]; bool valid;
            mma_pass<C, MODE == 0>(w, sc, xs, int64_t(bad ? 0 : expert) * rows + row0, rows_left, cols, nc, red, v, valid);
            if (valid) {
                const int r = rt * 16 + g;
                const auto put = [&](int col, int rr, float val) {
                    if (col < nc && rr < rows_left) y[int64_t(out_rows[col]) * rows + row0 + rr] = out_cast<T>(bad ? nanf("") : val);
                };
                put(2 * t, r, v[0]); put(2 * t + 1, r, v[1]); put(2 * t, r + 8, v[2]); put(2 * t + 1, r + 8, v[3]);
            }
        }
    }
}
// Paired gate + up in one launch: stages and Hadamard-rotates xs once per column chunk, then runs mma_pass for a and b.
template <class C, int MODE, bool MIX>
__global__ void __launch_bounds__(256, C::KB % 2 ? 2 : 3) k_mma2(const uint32_t * __restrict__ wa, const __half * __restrict__ sca,
                                                 const uint32_t * __restrict__ wb, const __half * __restrict__ scb,
                                                 const __half * __restrict__ x, __nv_bfloat16 * __restrict__ ya, __nv_bfloat16 * __restrict__ yb,
                                                 int rows, int cols, int experts, const int * __restrict__ ids, int topk,
                                                 const int * __restrict__ dmap, int ngroups) {
    constexpr int XCOLS = (MODE == 0) ? 1 : kCols;
    extern __shared__ __align__(16) unsigned char smem[];
    __half * xs = reinterpret_cast<__half *>(smem);
    float * red = reinterpret_cast<float *>(smem + size_t(XCOLS) * (cols + kXPad) * 2);
    __shared__ int in_rows[kCols], out_rows[kCols];
    const int lane = threadIdx.x & 31, g = lane / 4, t = lane % 4;
    const int KG = kparts_ng(cols / C::G), RT = 8 / KG, rt = (threadIdx.x / 32) / KG;
    const int row0 = blockIdx.x * RT * 16;
    if (row0 >= rows) return;
    if (MODE == 0 && ids && ids[blockIdx.y] < 0) return;
    const int rows_left = rows - row0;
    for (int it = 0; ; ++it) {
        const int item = int(blockIdx.y) + it * int(gridDim.y);
        int expert = 0, total = 0;
        if (MODE == 0) { if (it > 0) break; expert = ids ? ids[blockIdx.y] : 0; total = 1; }
        else { if (item >= ngroups) break; const int * e = dmap + int64_t(item) * kDedupStride; expert = e[0]; total = e[0] < 0 ? 0 : e[1]; if (e[0] < 0) break; }
        const bool bad = MODE == 0 && expert >= experts;
        for (int c0 = 0; c0 < total; c0 += kCols) {
            const int nc = min(kCols, total - c0);
            __syncthreads();
            if (threadIdx.x < nc) {
                int in = 0, o = 0;
                if (MODE == 0) { o = blockIdx.y; in = o / topk; }
                else { const int * e = dmap + int64_t(item) * kDedupStride; in = e[2 + c0 + threadIdx.x]; o = e[2 + kDedupCols + c0 + threadIdx.x]; }
                in_rows[threadIdx.x] = in; out_rows[threadIdx.x] = o;
            }
            __syncthreads();
            stage_cols<C, MIX>(xs, x, in_rows, nc, cols);
            __syncthreads();
            const int64_t erow0 = int64_t(bad ? 0 : expert) * rows + row0;
            const int r = rt * 16 + g;
            float va[4]; bool valid;
            mma_pass<C, MODE == 0>(wa, sca, xs, erow0, rows_left, cols, nc, red, va, valid);
            if (valid) {
                const auto put = [&](int col, int rr, float val) {
                    if (col < nc && rr < rows_left) ya[int64_t(out_rows[col]) * rows + row0 + rr] = out_cast<__nv_bfloat16>(bad ? nanf("") : val);
                };
                put(2 * t, r, va[0]); put(2 * t + 1, r, va[1]); put(2 * t, r + 8, va[2]); put(2 * t + 1, r + 8, va[3]);
            }
            float vb[4];
            mma_pass<C, MODE == 0>(wb, scb, xs, erow0, rows_left, cols, nc, red, vb, valid);
            if (valid) {
                const auto put = [&](int col, int rr, float val) {
                    if (col < nc && rr < rows_left) yb[int64_t(out_rows[col]) * rows + row0 + rr] = out_cast<__nv_bfloat16>(bad ? nanf("") : val);
                };
                put(2 * t, r, vb[0]); put(2 * t + 1, r, vb[1]); put(2 * t, r + 8, vb[2]); put(2 * t + 1, r + 8, vb[3]);
            }
        }
    }
}
// Prefill grouped GEMM (moe_group lists): CTA = 8 warps x one 16-row tile each (128 rows), the expert's tokens 32 at a
// time (4 MMA n tiles), the scale groups in order with the inputs staged per group (or SB = 4 groups = 512 weights at a
// time when PRE_ROT and NB == 1, with bank-conflict-free swizzled shared memory and weight prefetching). Per row and
// token the exact bit-for-bit numbers of k_mma: same block MMAs per group, product s * tmp per group, each k-part's
// groups summed in order, then the parts.
constexpr int kGemmTok = 32;
template <class C, bool PRE_ROT = false> __host__ __device__ constexpr int gemm_sb() {
    return (PRE_ROT && C::NB == 1) ? 4 : 1;
}
template <class C, bool PRE_ROT = false> __host__ __device__ constexpr size_t gemm_smem() {
    return PRE_ROT ? size_t(gemm_sb<C, true>() * C::NB) * kGemmTok * 128 * 2
                   : size_t(kGemmTok) * (C::G + kXPad) * 2;
}
template <class C, bool MIX, bool PRE_ROT = false>
__global__ void __launch_bounds__(256, 2) k_gemm(const uint32_t * __restrict__ w, const __half * __restrict__ sc,
                                                 const __half * __restrict__ x, __nv_bfloat16 * __restrict__ y, int rows,
                                                 int cols, const int * __restrict__ counts, const int * __restrict__ groups,
                                                 int capacity, int topk, bool per_expert) {
    constexpr int NW = 2 * C::KB, NT = kGemmTok / 8, XS = C::G + kXPad;
    constexpr int SB = (PRE_ROT && !MIX) ? gemm_sb<C, true>() : 1;
    constexpr int NB_STAGE = SB * C::NB;
    extern __shared__ __align__(16) unsigned char smem[];
    __half * xs = reinterpret_cast<__half *>(smem);
    uint4 * xs4 = reinterpret_cast<uint4 *>(smem);
    __shared__ int in_rows[kGemmTok], out_rows[kGemmTok];
    const int expert = blockIdx.z, count = counts[expert];
    const int c0 = blockIdx.y * kGemmTok;
    if (c0 >= count) return;
    const int nc = min(kGemmTok, count - c0);
    const int nc_pad = (nc + 7) & ~7;
    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * 128 + warp * 16, ng = cols / C::G, nb = cols / 128;
    if (tid < kGemmTok) {
        const int a = tid < nc ? groups[int64_t(expert) * capacity + c0 + tid] : 0;
        out_rows[tid] = a; in_rows[tid] = per_expert ? a : a / topk;
    }
    const int ra = min(row0 + g, rows - 1), rb = min(row0 + g + 8, rows - 1);
    const int64_t sra = int64_t(expert) * rows + ra, srb = int64_t(expert) * rows + rb;
    const uint32_t * wa = w + sra * int64_t(nb) * NW;
    const uint32_t * wb = w + srb * int64_t(nb) * NW;
    const __half * sca = sc + sra * ng;
    const __half * scb = sc + srb * ng;
    // k_mma's order: the groups of each of its KG k-parts summed in order into a part sum, the part sums added in part order
    const int gpp = ng / kparts_ng(ng);
    float c[NT][4] = {}, tot[NT][4] = {};
    if constexpr (PRE_ROT && !MIX) {
        const int hw = tid >> 4, u = tid & 15, t_u = u >> 2, i_u = u & 3;
        for (int gi0 = 0; gi0 < ng; gi0 += SB) {
            const int sb_cur = min(SB, ng - gi0);
            const int nb_cur = sb_cur * C::NB;
            __syncthreads();  // in_rows written / previous chunk's xs4 read
            const int nitems = nc_pad * nb_cur;
            for (int q = hw; q < nitems; q += 16) {
                const int tok = (nb_cur == NB_STAGE) ? (q / NB_STAGE) : (q / nb_cur);
                const int bb_s = (nb_cur == NB_STAGE) ? (q % NB_STAGE) : (q % nb_cur);
                uint4 v = make_uint4(0, 0, 0, 0);
                if (tok < nc) {
                    const uint4 * src = reinterpret_cast<const uint4 *>(x + int64_t(in_rows[tok]) * cols + (gi0 * C::NB + bb_s) * 128);
                    v = __ldg(src + u);
                }
                xs4[(bb_s * kGemmTok + tok) * 16 + xs_swiz(tok, t_u, i_u)] = v;
            }
            if constexpr (C::NB == 1) {
                // Issue block 0 weight loads before the barrier to hide global latency across __syncthreads()
                uint32_t Ea_nxt[5], Eb_nxt[5];
                load_seg_words<C>(wa + gi0 * NW, t, Ea_nxt);
                load_seg_words<C>(wb + gi0 * NW, t, Eb_nxt);
                float sa_nxt = __half2float(__ldg(sca + gi0));
                float sb_nxt = __half2float(__ldg(scb + gi0));
                __syncthreads();
                for (int s = 0; s < sb_cur; ++s) {
                    const int gi = gi0 + s;
                    uint32_t Ea[5], Eb[5];
#pragma unroll
                    for (int k = 0; k < 5; ++k) { Ea[k] = Ea_nxt[k]; Eb[k] = Eb_nxt[k]; }
                    const float sa = sa_nxt, sb = sb_nxt;
                    if (s + 1 < sb_cur) {
                        load_seg_words<C>(wa + (gi + 1) * NW, t, Ea_nxt);
                        load_seg_words<C>(wb + (gi + 1) * NW, t, Eb_nxt);
                        sa_nxt = __half2float(__ldg(sca + gi + 1));
                        sb_nxt = __half2float(__ldg(scb + gi + 1));
                    }
                    uint32_t A[8][4];
#pragma unroll
                    for (int uu = 0; uu < 8; ++uu) {
                        A[uu][0] = load_seg_pair<C>(Ea, 2 * uu); A[uu][1] = load_seg_pair<C>(Eb, 2 * uu);
                        A[uu][2] = load_seg_pair<C>(Ea, 2 * uu + 1); A[uu][3] = load_seg_pair<C>(Eb, 2 * uu + 1);
                    }
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        if (nt * 8 >= nc) break;
                        const int tok = nt * 8 + g;
                        const uint4 * xp = xs4 + (s * kGemmTok + tok) * 16;
                        uint4 x4[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) x4[i] = xp[xs_swiz(tok, t, i)];
                        const uint32_t * xw = reinterpret_cast<const uint32_t *>(x4);
                        float tmp[4] = {};
#pragma unroll
                        for (int uu = 0; uu < 8; ++uu)
                            mma_f16(tmp, A[uu][0], A[uu][1], A[uu][2], A[uu][3], xw[2 * uu], xw[2 * uu + 1]);
                        c[nt][0] = __fadd_rn(c[nt][0], __fmul_rn(sa, tmp[0]));
                        c[nt][1] = __fadd_rn(c[nt][1], __fmul_rn(sa, tmp[1]));
                        c[nt][2] = __fadd_rn(c[nt][2], __fmul_rn(sb, tmp[2]));
                        c[nt][3] = __fadd_rn(c[nt][3], __fmul_rn(sb, tmp[3]));
                    }
                    if ((gi + 1) % gpp == 0)
#pragma unroll
                        for (int nt = 0; nt < NT; ++nt) {
                            if (nt * 8 >= nc) break;
#pragma unroll
                            for (int i = 0; i < 4; ++i) { tot[nt][i] += c[nt][i]; c[nt][i] = 0.f; }
                        }
                }
            } else {
                __syncthreads();
                const int gi = gi0;
                float tmp[NT][4] = {};
#pragma unroll
                for (int bb = 0; bb < C::NB; ++bb) {
                    const int b = gi * C::NB + bb;
                    uint32_t Ea[5], Eb[5];
                    load_seg_words<C>(wa + b * NW, t, Ea);
                    load_seg_words<C>(wb + b * NW, t, Eb);
                    uint32_t A[8][4];
#pragma unroll
                    for (int uu = 0; uu < 8; ++uu) {
                        A[uu][0] = load_seg_pair<C>(Ea, 2 * uu); A[uu][1] = load_seg_pair<C>(Eb, 2 * uu);
                        A[uu][2] = load_seg_pair<C>(Ea, 2 * uu + 1); A[uu][3] = load_seg_pair<C>(Eb, 2 * uu + 1);
                    }
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        if (nt * 8 >= nc) break;
                        const int tok = nt * 8 + g;
                        const uint4 * xp = xs4 + (bb * kGemmTok + tok) * 16;
                        uint4 x4[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) x4[i] = xp[xs_swiz(tok, t, i)];
                        const uint32_t * xw = reinterpret_cast<const uint32_t *>(x4);
#pragma unroll
                        for (int uu = 0; uu < 8; ++uu)
                            mma_f16(tmp[nt], A[uu][0], A[uu][1], A[uu][2], A[uu][3], xw[2 * uu], xw[2 * uu + 1]);
                    }
                }
                const float sa = __half2float(__ldg(sca + gi)), sb = __half2float(__ldg(scb + gi));
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    if (nt * 8 >= nc) break;
                    c[nt][0] = __fadd_rn(c[nt][0], __fmul_rn(sa, tmp[nt][0])); c[nt][1] = __fadd_rn(c[nt][1], __fmul_rn(sa, tmp[nt][1]));
                    c[nt][2] = __fadd_rn(c[nt][2], __fmul_rn(sb, tmp[nt][2])); c[nt][3] = __fadd_rn(c[nt][3], __fmul_rn(sb, tmp[nt][3]));
                }
                if ((gi + 1) % gpp == 0)
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        if (nt * 8 >= nc) break;
#pragma unroll
                        for (int i = 0; i < 4; ++i) { tot[nt][i] += c[nt][i]; c[nt][i] = 0.f; }
                    }
            }
        }
    } else {
        for (int gi = 0; gi < ng; ++gi) {
            __syncthreads();  // in_rows written / the previous group's inputs read
            if constexpr (MIX) {  // warp per token: the group's 5 blocks in the FNT-kX basis
                static_assert(C::NB == 5, "FNT-kX: 640-weight groups only");
                for (int tok = warp; tok < nc_pad; tok += 8) {
                    __half * dst = xs + tok * XS;
                    if (tok >= nc) {
#pragma unroll
                        for (int b = 0; b < 5; ++b) zero_block(dst + b * 128, lane);
                        continue;
                    }
                    stage_group_mix(x + int64_t(in_rows[tok]) * cols + gi * C::G, dst, lane);
                }
            } else {
                for (int q = warp; q < nc_pad * C::NB; q += 8) {  // stage the group's blocks of every active token, rotated
                    const int tok = q / C::NB, b = q % C::NB;
                    if (tok >= nc) { zero_block(xs + tok * XS + b * 128, lane); continue; }
                    stage_block(x + int64_t(in_rows[tok]) * cols + gi * C::G + b * 128, xs + tok * XS + b * 128, lane);
                }
            }
            __syncthreads();
            float tmp[NT][4] = {};
#pragma unroll
            for (int bb = 0; bb < C::NB; ++bb) {
                const int b = gi * C::NB + bb;
                uint32_t Ea[5], Eb[5];
                load_seg_words<C>(wa + b * NW, t, Ea);
                load_seg_words<C>(wb + b * NW, t, Eb);
                uint32_t A[8][4];
#pragma unroll
                for (int uu = 0; uu < 8; ++uu) {
                    A[uu][0] = load_seg_pair<C>(Ea, 2 * uu); A[uu][1] = load_seg_pair<C>(Eb, 2 * uu);
                    A[uu][2] = load_seg_pair<C>(Ea, 2 * uu + 1); A[uu][3] = load_seg_pair<C>(Eb, 2 * uu + 1);
                }
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    if (nt * 8 >= nc) break;
                    const uint4 * xp = reinterpret_cast<const uint4 *>(xs + (nt * 8 + g) * XS + bb * 128 + t * 32);
                    uint4 x4[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) x4[i] = xp[i];
                    const uint32_t * xw = reinterpret_cast<const uint32_t *>(x4);
#pragma unroll
                    for (int uu = 0; uu < 8; ++uu) mma_f16(tmp[nt], A[uu][0], A[uu][1], A[uu][2], A[uu][3], xw[2 * uu], xw[2 * uu + 1]);
                }
            }
            const float sa = __half2float(__ldg(sca + gi)), sb = __half2float(__ldg(scb + gi));
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                if (nt * 8 >= nc) break;
                c[nt][0] = __fadd_rn(c[nt][0], __fmul_rn(sa, tmp[nt][0])); c[nt][1] = __fadd_rn(c[nt][1], __fmul_rn(sa, tmp[nt][1]));
                c[nt][2] = __fadd_rn(c[nt][2], __fmul_rn(sb, tmp[nt][2])); c[nt][3] = __fadd_rn(c[nt][3], __fmul_rn(sb, tmp[nt][3]));
            }
            if ((gi + 1) % gpp == 0)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    if (nt * 8 >= nc) break;
#pragma unroll
                    for (int i = 0; i < 4; ++i) { tot[nt][i] += c[nt][i]; c[nt][i] = 0.f; }
                }
        }
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        if (nt * 8 >= nc) break;
        const int col = nt * 8 + 2 * t;
        const auto put = [&](int cc, int r, float v) { if (cc < nc && r < rows) y[int64_t(out_rows[cc]) * rows + r] = __float2bfloat16_rn(v); };
        put(col, row0 + g, tot[nt][0]); put(col + 1, row0 + g, tot[nt][1]); put(col, row0 + g + 8, tot[nt][2]); put(col + 1, row0 + g + 8, tot[nt][3]);
    }
}
// FP16 weights in the plain basis: warp per (row, block): decode, scale (FP32 product), unrotate, round
template <class C>
__global__ void k_dequant(const uint32_t * __restrict__ w, const __half * __restrict__ sc, __half * __restrict__ out,
                          int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int64_t t = int64_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32, nb = cols / 128;
    if (t >= int64_t(rows) * nb) return;
    const int64_t r = t / nb;
    const int b = int(t % nb);
    float v[4];
    lane_w<C>(w + t * 2 * C::KB, lane, v);
    const float s = __half2float(sc[r * (cols / C::G) + b / C::NB]);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s;
    unrot128(v, lane);
    __half2 * dst = reinterpret_cast<__half2 *>(out + r * cols + b * 128 + 4 * lane);
    dst[0] = __floats2half2_rn(v[0], v[1]);
    dst[1] = __floats2half2_rn(v[2], v[3]);
}
// FNT-kX: warp per (row, 640-group): decode the 5 blocks, scale, unmix (mix5 is its own inverse), unrotate, round
template <class C>
__global__ void k_dequant_mix(const uint32_t * __restrict__ w, const __half * __restrict__ sc, __half * __restrict__ out,
                              int rows, int cols) {
    static_assert(C::NB == 5, "FNT-kX: 640-weight groups only");
    const int lane = threadIdx.x & 31;
    const int64_t t = int64_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32, ng = cols / C::G;
    if (t >= int64_t(rows) * ng) return;
    const float s = __half2float(sc[t]);  // scales [rows][cols / 640]: index row * ng + group = t
    float v[5][4];
#pragma unroll
    for (int b = 0; b < 5; ++b) {
        lane_w<C>(w + (t * 5 + b) * 2 * C::KB, lane, v[b]);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[b][j] *= s;
    }
    mix5(v);
#pragma unroll
    for (int b = 0; b < 5; ++b) {
        unrot128(v[b], lane);
        __half2 * dst = reinterpret_cast<__half2 *>(out + t * C::G + b * 128 + 4 * lane);
        dst[0] = __floats2half2_rn(v[b][0], v[b][1]);
        dst[1] = __floats2half2_rn(v[b][2], v[b][3]);
    }
}

// ---- host: one code's launches ----
template <class C, int MODE, class T, bool MIX> void launch_mma(const TrellisCall & k) {
    if (!tqllm::has_mma_m16n8()) {
        const int n = MODE == 0 ? (k.ids ? int(k.gy) / k.topk : int(k.gy)) : 0;
        volta_trellis::launch_mv<C, MODE, T, MIX>(
            k.w, k.sc, k.wb, k.scb, k.x, static_cast<T *>(k.y), static_cast<T *>(k.yb),
            k.rows, k.cols, k.experts, k.ids, n, k.topk, k.per_expert, k.dmap, k.ngroups, k.s);
        return;
    }
    constexpr int XCOLS = (MODE == 0) ? 1 : kCols;
    const int KG = kparts_ng(k.cols / C::G), RT = 8 / KG;
    const dim3 grid(unsigned((k.rows + RT * 16 - 1) / (RT * 16)), k.gy);
    const size_t smem = mma_smem(k.cols, XCOLS);
    auto kern = k_mma<C, MODE, T, MIX>;
    static bool attr = false;
    if (smem > 48 * 1024 && !attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)); attr = true; }
    kern<<<grid, 256, smem, k.s>>>(static_cast<const uint32_t *>(k.w), k.sc, k.x, static_cast<T *>(k.y), k.rows, k.cols, k.experts,
                                   k.ids, k.topk, k.per_expert, k.dmap, k.ngroups, k.counts, k.groups, k.capacity);
}
template <class C, int MODE, bool MIX> void launch_mma2(const TrellisCall & k) {
    if (!tqllm::has_mma_m16n8()) {
        launch_mma<C, MODE, __nv_bfloat16, MIX>(k);
        return;
    }
    constexpr int XCOLS = (MODE == 0) ? 1 : kCols;
    const int KG = kparts_ng(k.cols / C::G), RT = 8 / KG;
    const dim3 grid(unsigned((k.rows + RT * 16 - 1) / (RT * 16)), k.gy);
    const size_t smem = mma_smem(k.cols, XCOLS);
    auto kern = k_mma2<C, MODE, MIX>;
    static bool attr = false;
    if (smem > 48 * 1024 && !attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)); attr = true; }
    kern<<<grid, 256, smem, k.s>>>(static_cast<const uint32_t *>(k.w), k.sc, static_cast<const uint32_t *>(k.wb), k.scb, k.x,
                                   static_cast<__nv_bfloat16 *>(k.y), static_cast<__nv_bfloat16 *>(k.yb), k.rows, k.cols, k.experts,
                                   k.ids, k.topk, k.dmap, k.ngroups);
}
template <class C, bool MIX> void run_code(const TrellisCall & k) {
    switch (k.op) {
        case TrellisOp::MatvecBf16: launch_mma<C, 0, __nv_bfloat16, MIX>(k); break;
        case TrellisOp::MatvecBf16Pair: launch_mma2<C, 0, MIX>(k); break;
        case TrellisOp::MatvecF32: launch_mma<C, 0, float, MIX>(k); break;
        case TrellisOp::Dedup: launch_mma<C, 1, __nv_bfloat16, MIX>(k); break;
        case TrellisOp::DedupPair: launch_mma2<C, 1, MIX>(k); break;
        case TrellisOp::Grouped: {
            if (!tqllm::has_mma_m16n8()) {
                if (k.pre_rotated && !MIX) {
                    volta_trellis::launch_gemm<C, MIX, true>(k.w, k.sc, k.x, static_cast<__nv_bfloat16 *>(k.y), k.rows, k.cols,
                                                             k.counts, k.groups, k.capacity, k.experts, k.topk, k.per_expert, k.s);
                } else {
                    volta_trellis::launch_gemm<C, MIX, false>(k.w, k.sc, k.x, static_cast<__nv_bfloat16 *>(k.y), k.rows, k.cols,
                                                              k.counts, k.groups, k.capacity, k.experts, k.topk, k.per_expert, k.s);
                }
            } else if constexpr (!MIX) {
                const dim3 grid(unsigned((k.rows + 127) / 128), k.gy, unsigned(k.experts));
                if (k.pre_rotated) {
                    constexpr size_t smem = gemm_smem<C, true>();
                    auto kern = k_gemm<C, false, true>;
                    if constexpr (smem > 48 * 1024) {
                        static bool attr = false;
                        if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)); attr = true; }
                    }
                    prefer_l1(reinterpret_cast<const void *>(kern), 256, smem);
                    kern<<<grid, 256, smem, k.s>>>(static_cast<const uint32_t *>(k.w), k.sc, k.x,
                        static_cast<__nv_bfloat16 *>(k.y), k.rows, k.cols, k.counts, k.groups, k.capacity, k.topk, k.per_expert);
                } else {
                    k_gemm<C, false, false><<<grid, 256, gemm_smem<C, false>(), k.s>>>(static_cast<const uint32_t *>(k.w), k.sc, k.x,
                        static_cast<__nv_bfloat16 *>(k.y), k.rows, k.cols, k.counts, k.groups, k.capacity, k.topk, k.per_expert);
                }
            } else {
                const dim3 grid(unsigned((k.rows + 127) / 128), k.gy, unsigned(k.experts));
                k_gemm<C, true, false><<<grid, 256, gemm_smem<C, false>(), k.s>>>(static_cast<const uint32_t *>(k.w), k.sc, k.x,
                    static_cast<__nv_bfloat16 *>(k.y), k.rows, k.cols, k.counts, k.groups, k.capacity, k.topk, k.per_expert);
            }
            break;
        }
        case TrellisOp::Dequant: {
            const int64_t warps = int64_t(k.rows) * (k.cols / (MIX ? C::G : 128));
            if ((warps + 7) / 8 > INT_MAX) throw std::invalid_argument("trellis: dequant grid overflow");
            if constexpr (MIX) k_dequant_mix<C><<<unsigned((warps + 7) / 8), 256, 0, k.s>>>(static_cast<const uint32_t *>(k.w), k.sc, static_cast<__half *>(k.y), k.rows, k.cols);
            else k_dequant<C><<<unsigned((warps + 7) / 8), 256, 0, k.s>>>(static_cast<const uint32_t *>(k.w), k.sc, static_cast<__half *>(k.y), k.rows, k.cols);
            break;
        }
    }
}
}  // namespace fntk
}  // namespace tqllm_cuda
