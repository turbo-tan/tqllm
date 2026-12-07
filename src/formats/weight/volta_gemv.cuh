#pragma once
// Shared part of the Volta decode matvec (volta_gemv.hpp): the HMMA kernel and its launcher. A format supplies load() (its
// bytes of one 32-weight block of one row) and decode() (that block as byte codes and FP32 scales). Included by volta_gemv_kquant.cu and volta_gemv_tq.cu only.
#include "volta_gemv.hpp"

#include <algorithm>
#include <stdexcept>
#include <type_traits>

// sm_80+ never routes here (device_caps.hpp): their builds get empty kernel bodies (no build time, no code size)
// (a test build defines TQLLM_VOLTA_BODIES to run them on a newer GPU against its own kernels: tests/volta_expert.cu)
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800 || defined(TQLLM_VOLTA_BODIES)
#define TQLLM_VOLTA_BODY 1
#else
#define TQLLM_VOLTA_BODY 0
#endif

namespace tqllm_cuda::volta {

struct Args {
    const uint8_t * w;
    const void * aux;
    int rows, k, ld;
    const uint32_t * rid;
};

// A format's decoded 32-weight block: codes as signed bytes (word i = weights 4i..4i+3), the scale of each 16-half and the
// block's minimum: weight = code * s + m (0 for the formats without one)
struct Dec {
    uint32_t cw[8];
    float s0, s1, m;
};

__device__ __forceinline__ uint32_t h2u(__half2 h) { return *reinterpret_cast<uint32_t *>(&h); }
__device__ __forceinline__ __half2 u2h(uint32_t u) { return *reinterpret_cast<__half2 *>(&u); }

template <class OUT> __device__ __forceinline__ void put(OUT * p, float v) {
    if constexpr (std::is_same_v<OUT, float>) *p = v;
    else *p = __float2bfloat16_rn(v);
}

// Tensor-core form: Volta's own HMMA (mma.sync m8n8k4, FP16 in, FP32 accumulation), operands straight from registers. A
// quad pair (lanes 0-3 + 16-19, ...) multiplies 8 weight rows by 8 activation columns over 4 k; its thread i (lane % 4, + 4
// for lanes 16+) holds k 0..3 of row i and of column i, and D (r, c) for r = lane % 2 + 4 (lane >= 16) + {0, 2},
// c = (lane & 2) + {0, 1, 4, 5}. A CTA owns 8 rows; its 16 quad pairs (4 warps) take every 16th 32-weight block of k. A
// thread decodes its row's block to FP16 (code * scale + min: the FP16 weights the sm_80 kernels form) and multiplies it with
// the FP16 activations of its column in 8 MMAs. Up to 8 columns cost about one (the weights are read once). The 16 partial
// sums per output are added in a fixed order: a column's bits do not depend on the other columns.
// k blocks a thread takes per step: one, or a format's own group (TQ3: 4 blocks = one 16-byte load per code plane)
template <class F, class = void> struct HasMinTrait : std::true_type {};
template <class F> struct HasMinTrait<F, std::void_t<decltype(F::kHasMin)>> : std::bool_constant<F::kHasMin> {};
template <class F, class = void> struct OneScaleTrait : std::false_type {};
template <class F> struct OneScaleTrait<F, std::void_t<decltype(F::kOneScale)>> : std::bool_constant<F::kOneScale> {};
template <class F, class = void> struct HasFastK6Trait : std::false_type {};
template <class F> struct HasFastK6Trait<F, std::void_t<decltype(F::kFastK6)>> : std::bool_constant<F::kFastK6> {};

template <class F, class = void> struct Group {
    static constexpr int kBPS = 1;
    static constexpr bool kScaleAfter = false;
    static constexpr bool kHasMin = HasMinTrait<F>::value;
    static constexpr bool kOneScale = OneScaleTrait<F>::value;
    using G = typename F::Blk;
    static __device__ __forceinline__ G load(const Args & a, int r, int g) { return F::load(a, r, g); }
    static __device__ __forceinline__ Dec decode(const G & b, int, int sb) { return F::decode(b, sb); }
};
template <class F> struct Group<F, std::enable_if_t<(F::kBPS > 1)>> {
    static constexpr int kBPS = F::kBPS;
    // the step's blocks share one scale: codes go in unscaled (exact small integers in FP16), the step's sum is scaled once
    static constexpr bool kScaleAfter = F::kScaleAfter;
    static constexpr bool kHasMin = HasMinTrait<F>::value;
    static constexpr bool kOneScale = OneScaleTrait<F>::value;
    static __device__ __forceinline__ float scale(const typename F::G & b) { return F::scale_g(b); }
    using G = typename F::G;
    static __device__ __forceinline__ G load(const Args & a, int r, int g) { return F::load_g(a, r, g); }
    static __device__ __forceinline__ Dec decode(const G & b, int j, int sb) { return F::decode_g(b, j, sb); }
};
__device__ __forceinline__ void mma884(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#ifndef TQLLM_VOLTA_MINB
#define TQLLM_VOLTA_MINB 1
#endif
template <class F, class OUT>
__global__ void __launch_bounds__(128, TQLLM_VOLTA_MINB) mma_k(Args a, const __half * __restrict__ x, OUT * __restrict__ y, int nc) {
#if TQLLM_VOLTA_BODY
    __shared__ float part[16][8][8];
    const int warp = int(threadIdx.x) / 32, lane = int(threadIdx.x) & 31;
    const int i = (lane & 3) + (lane >= 16 ? 4 : 0), slot = warp * 4 + (lane & 15) / 4;
    const int row0 = int(blockIdx.x) * 8;
    int srow = min(row0 + i, a.rows - 1);
    if (a.rid) srow = int(__ldg(a.rid + srow));
    const bool xcol = i < nc;
    const __half * xc = x + int64_t(i) * a.k;
    float d[8] = {}, d2[8] = {};  // even / odd k steps: two independent HMMA chains
    const __half2 off = __float2half2_rn(1152.f);
    using Gp = Group<F>;
    constexpr int B = Gp::kBPS;
    const int nb = a.k / 32, ng = nb / B;
    // the next step's weights, and the next block's activations, are loaded before the current block's decode and MMAs
    typename Gp::G nblk{};
    uint4 nx[4] = {};
    auto fetch_x = [&](int sb) {
        if (xcol && sb < nb)
#pragma unroll
            for (int q = 0; q < 4; ++q) nx[q] = __ldg(reinterpret_cast<const uint4 *>(xc + int64_t(sb) * 32) + q);
    };
    if (slot < ng) nblk = Gp::load(a, srow, slot);
    fetch_x(slot * B);
    for (int base = 0; base < ng; base += 16) {  // the same trip count for every quad pair (mma.sync needs the whole warp)
        const int g = base + slot;
        const bool have = g < ng;
        const typename Gp::G blk = nblk;
        if (g + 16 < ng) nblk = Gp::load(a, srow, g + 16);
        float t[8] = {}, t2[8] = {};
        float s0_blk = 0.f, s1_blk = 0.f;
#pragma unroll
        for (int jb = 0; jb < B; ++jb) {
            const int sb = g * B + jb;
            Dec w{};
            uint4 xv[4] = {nx[0], nx[1], nx[2], nx[3]};
            fetch_x(jb + 1 < B ? sb + 1 : (g + 16) * B);
            if (have) {
                w = Gp::decode(blk, jb, sb);
                s0_blk = w.s0; s1_blk = w.s1;
            } else {
                xv[0] = xv[1] = xv[2] = xv[3] = make_uint4(0, 0, 0, 0);
                if (Gp::kScaleAfter)
#pragma unroll
                    for (int j = 0; j < 8; ++j) w.cw[j] = 0x80808080u;  // biased zero codes
            }
            const uint32_t * xw = reinterpret_cast<const uint32_t *>(xv);
            if constexpr (Gp::kScaleAfter) {  // codes are level + 128 bytes: FP16 1024 + 128 + level, - 1152 = level exactly
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t lo = h2u(__hsub2(u2h(__byte_perm(w.cw[j], 0x64646464u, 0x5140)), off));
                    const uint32_t hi = h2u(__hsub2(u2h(__byte_perm(w.cw[j], 0x64646464u, 0x5342)), off));
                    if (j & 1) mma884(t2, lo, hi, xw[2 * j], xw[2 * j + 1]);
                    else mma884(t, lo, hi, xw[2 * j], xw[2 * j + 1]);
                }
            } else if constexpr (!Gp::kHasMin) {
                // Unscaled integer codes into HMMA m8n8k4, then FP32 block scale multiply via quad-pair shuffle.
                constexpr int JOrder[8] = {0, 4, 1, 5, 2, 6, 3, 7};
#pragma unroll
                for (int ii = 0; ii < 8; ++ii) {
                    const int j = Gp::kOneScale ? ii : JOrder[ii];
                    const uint32_t c = w.cw[j] ^ 0x80808080u;
                    const uint32_t lo = h2u(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5140)), off));
                    const uint32_t hi = h2u(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5342)), off));
                    if constexpr (Gp::kOneScale) {
                        if (j & 1) mma884(t2, lo, hi, xw[2 * j], xw[2 * j + 1]);
                        else mma884(t, lo, hi, xw[2 * j], xw[2 * j + 1]);
                    } else {
                        if (j < 4) mma884(t, lo, hi, xw[2 * j], xw[2 * j + 1]);
                        else mma884(t2, lo, hi, xw[2 * j], xw[2 * j + 1]);
                    }
                }
            } else {
                const __half2 s0 = __float2half2_rn(w.s0), s1 = __float2half2_rn(w.s1), m = __float2half2_rn(w.m);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t c = w.cw[j] ^ 0x80808080u;  // byte + 128 -> FP16 1024 + 128 + code
                    const __half2 sc = j < 4 ? s0 : s1;
                    const uint32_t lo = h2u(__hfma2(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5140)), off), sc, m));
                    const uint32_t hi = h2u(__hfma2(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5342)), off), sc, m));
                    if (j & 1) mma884(d2, lo, hi, xw[2 * j], xw[2 * j + 1]);
                    else mma884(d, lo, hi, xw[2 * j], xw[2 * j + 1]);
                }
            }
        }
        if constexpr (Gp::kScaleAfter) {  // D rows rb, rb + 2 belong to other threads of the quad pair: their scales
            const float sc = have ? Gp::scale(blk) : 0.f;
            const int own = (lane & 1) + (lane & 28);
            const float sa = __shfl_sync(0xFFFFFFFFu, sc, own), sb2 = __shfl_sync(0xFFFFFFFFu, sc, own + 2);
#pragma unroll
            for (int e = 0; e < 8; ++e) d[e] = fmaf(t[e] + t2[e], (e >> 1) & 1 ? sb2 : sa, d[e]);
        } else if constexpr (!Gp::kHasMin) {
            const int own = (lane & 1) + (lane & 28);
            if constexpr (Gp::kOneScale) {
                const float sa = __shfl_sync(0xFFFFFFFFu, s0_blk, own), sb2 = __shfl_sync(0xFFFFFFFFu, s0_blk, own + 2);
#pragma unroll
                for (int e = 0; e < 8; ++e) d[e] = fmaf(t[e] + t2[e], (e >> 1) & 1 ? sb2 : sa, d[e]);
            } else {
                const float sa0 = __shfl_sync(0xFFFFFFFFu, s0_blk, own), sb0 = __shfl_sync(0xFFFFFFFFu, s0_blk, own + 2);
                const float sa1 = __shfl_sync(0xFFFFFFFFu, s1_blk, own), sb1 = __shfl_sync(0xFFFFFFFFu, s1_blk, own + 2);
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    d[e] = fmaf(t[e], (e >> 1) & 1 ? sb0 : sa0, fmaf(t2[e], (e >> 1) & 1 ? sb1 : sa1, d[e]));
            }
        }
    }
    const int rb = (lane & 1) + (lane >= 16 ? 4 : 0), cb = lane & 2;
#pragma unroll
    for (int e = 0; e < 8; ++e) d[e] += d2[e];
#pragma unroll
    for (int e = 0; e < 8; ++e) part[slot][rb + ((e >> 1) & 1) * 2][cb + (e & 1) + (e >= 4 ? 4 : 0)] = d[e];
    __syncthreads();
    if (threadIdx.x < 64) {
        const int rr = int(threadIdx.x) / 8, c = int(threadIdx.x) % 8;
        float v = 0.f;
#pragma unroll
        for (int t = 0; t < 16; ++t) v += part[t][rr][c];
        if (c < nc && row0 + rr < a.rows) put(y + int64_t(c) * a.ld + row0 + rr, v);
    }
#endif
}

// Coalesced SIMT warp/sub-warp matvec for Volta (all K-quant / IQ / TQ formats, bit-identical across column counts).
template <class F, class OUT, int MAX_NC, int LPR>
__global__ void __launch_bounds__(128) simt_k(Args a, const __half * __restrict__ x, OUT * __restrict__ y, int nc) {
#if TQLLM_VOLTA_BODY
    constexpr int RPC = LPR == 64 ? 1 : (LPR == 32 ? 4 : 8);
    __shared__ float sm[RPC][2][MAX_NC];
    const int tid = int(threadIdx.x);
    const int row_in_cta = tid / LPR, lid = tid & (LPR - 1);
    const int row = int(blockIdx.x) * RPC + row_in_cta;
    if (row >= a.rows) return;
    const int srow = a.rid ? int(__ldg(a.rid + row)) : row;

    using Gp = Group<F>;
    constexpr int B = Gp::kBPS;
    const int nb = a.k / 32, ng = nb / B;

    float acc[MAX_NC] = {};
    for (int g = lid; g < ng; g += LPR) {
        const typename Gp::G blk = Gp::load(a, srow, g);
        float acc_g[MAX_NC] = {};
#pragma unroll
        for (int jb = 0; jb < B; ++jb) {
            const int sb = g * B + jb;
            const Dec w = Gp::decode(blk, jb, sb);
            const __half2 off = __float2half2_rn(1152.f);
            for (int c = 0; c < nc; ++c) {
                const uint4 * xq = reinterpret_cast<const uint4 *>(x + int64_t(c) * a.k + int64_t(sb) * 32);
                float d0 = 0.f, d1 = 0.f, xs = 0.f;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint4 xv = __ldg(xq + p);
                    const __half2 * xh = reinterpret_cast<const __half2 *>(&xv);
#pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        const int j = 2 * p + q;
                        const float2 p0 = __half22float2(xh[2 * q]);
                        const float2 p1 = __half22float2(xh[2 * q + 1]);
                        uint32_t cw = w.cw[j];
                        if constexpr (!Gp::kScaleAfter) cw ^= 0x80808080u;
                        const float2 f0 = __half22float2(__hsub2(u2h(__byte_perm(cw, 0x64646464u, 0x5140)), off));
                        const float2 f1 = __half22float2(__hsub2(u2h(__byte_perm(cw, 0x64646464u, 0x5342)), off));
                        const float dp = fmaf(f0.x, p0.x, fmaf(f0.y, p0.y, fmaf(f1.x, p1.x, f1.y * p1.y)));
                        if (j < 4) d0 += dp;
                        else d1 += dp;
                        if constexpr (Gp::kHasMin) xs += p0.x + p0.y + p1.x + p1.y;
                    }
                }
                if constexpr (Gp::kScaleAfter) acc_g[c] += d0 + d1;
                else if constexpr (Gp::kHasMin) acc[c] = fmaf(w.s0, d0, fmaf(w.s1, d1, fmaf(w.m, xs, acc[c])));
                else acc[c] = fmaf(w.s0, d0, fmaf(w.s1, d1, acc[c]));
            }
        }
        if constexpr (Gp::kScaleAfter) {
            const float gs = Gp::scale(blk);
            for (int c = 0; c < nc; ++c) acc[c] = fmaf(gs, acc_g[c], acc[c]);
        }
    }

    if constexpr (LPR == 16) {
        for (int c = 0; c < nc; ++c) {
            float v = acc[c];
            for (int d = 8; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
            if (lid == 0) put(y + int64_t(c) * a.ld + row, v);
        }
    } else if constexpr (LPR == 32) {
        for (int c = 0; c < nc; ++c) {
            float v = acc[c];
            for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
            if (lid == 0) put(y + int64_t(c) * a.ld + row, v);
        }
    } else {
        const int half = lid >> 5, lane = lid & 31;
        for (int c = 0; c < nc; ++c) {
            float v = acc[c];
            for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
            if (lane == 0) sm[row_in_cta][half][c] = v;
        }
        __syncthreads();
        if (lid < nc) {
            const float v = sm[row_in_cta][0][lid] + sm[row_in_cta][1][lid];
            put(y + int64_t(lid) * a.ld + row, v);
        }
    }
#endif
}

// Dedicated low-register SIMT K6 (Q6_K) matvec for Volta FP32 output (no cw[8], no __vsub4, 100% occupancy).
template <int MAX_NC, int LPR, int RPC>
__global__ void __launch_bounds__(LPR * RPC) simt_k6_k(Args a, const __half * __restrict__ x, float * __restrict__ y, int nc) {
#if TQLLM_VOLTA_BODY
    __shared__ float sm[LPR == 64 ? RPC : 1][2][MAX_NC];
    const int tid = int(threadIdx.x);
    const int row_in_cta = tid / LPR, lid = tid & (LPR - 1);
    const int row = int(blockIdx.x) * RPC + row_in_cta;
    if (row >= a.rows) return;
    const int srow = a.rid ? int(__ldg(a.rid + row)) : row;
    const int nb = a.k / 32;
    const __half2 off = __float2half2_rn(1056.f);

    float acc[MAX_NC] = {};
    for (int sb = lid; sb < nb; sb += LPR) {
        const auto * qp = reinterpret_cast<const uint2 *>(a.w + (int64_t(srow) * nb + sb) * 24);
        const uint2 q0 = __ldg(qp), q1 = __ldg(qp + 1), q2 = __ldg(qp + 2);
        const uint8_t * rc = static_cast<const uint8_t *>(a.aux) + (int64_t(srow) * (a.k / 256) + (sb >> 3)) * 20;
        const uint32_t sc = __ldg(reinterpret_cast<const uint16_t *>(rc + (sb & 7) * 2));
        const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(__ldg(reinterpret_cast<const uint16_t *>(rc + 16)))));
        const float s0 = d * float(int8_t(sc & 0xFF)), s1 = d * float(int8_t(sc >> 8));
        const uint32_t qw[4] = {q0.x, q0.y, q1.x, q1.y};
        auto spread2 = [](uint32_t v) {
            return ((v & 3u) | ((v & 0xCu) << 6) | ((v & 0x30u) << 12) | ((v & 0xC0u) << 18)) << 4;
        };
        if constexpr (MAX_NC > 1) {
            __half2 fh[4][4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t hw = (p < 2 ? q2.x : q2.y) >> (16 * (p & 1));
                const uint32_t w_lo = (qw[p] & 0x0F0F0F0Fu) | spread2(hw & 0xFFu);
                const uint32_t w_hi = ((qw[p] >> 4) & 0x0F0F0F0Fu) | spread2((hw >> 8) & 0xFFu);
                fh[p][0] = __hsub2(u2h(__byte_perm(w_lo, 0x64646464u, 0x5140)), off);
                fh[p][1] = __hsub2(u2h(__byte_perm(w_lo, 0x64646464u, 0x5342)), off);
                fh[p][2] = __hsub2(u2h(__byte_perm(w_hi, 0x64646464u, 0x5140)), off);
                fh[p][3] = __hsub2(u2h(__byte_perm(w_hi, 0x64646464u, 0x5342)), off);
            }
            for (int c = 0; c < nc; ++c) {
                const uint4 * xq = reinterpret_cast<const uint4 *>(x + int64_t(c) * a.k + int64_t(sb) * 32);
                float d0 = 0.f, d1 = 0.f;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint4 xv = __ldg(xq + p);
                    const __half2 * xh = reinterpret_cast<const __half2 *>(&xv);
                    const float2 p0 = __half22float2(xh[0]), p1 = __half22float2(xh[1]);
                    const float2 p2 = __half22float2(xh[2]), p3 = __half22float2(xh[3]);
                    const float2 f0 = __half22float2(fh[p][0]), f1 = __half22float2(fh[p][1]);
                    const float2 f2 = __half22float2(fh[p][2]), f3 = __half22float2(fh[p][3]);
                    const float dp = fmaf(f0.x, p0.x, fmaf(f0.y, p0.y, fmaf(f1.x, p1.x, f1.y * p1.y)))
                                   + fmaf(f2.x, p2.x, fmaf(f2.y, p2.y, fmaf(f3.x, p3.x, f3.y * p3.y)));
                    if (p < 2) d0 += dp;
                    else d1 += dp;
                }
                acc[c] = fmaf(s0, d0, fmaf(s1, d1, acc[c]));
            }
        } else {
            for (int c = 0; c < nc; ++c) {
                const uint4 * xq = reinterpret_cast<const uint4 *>(x + int64_t(c) * a.k + int64_t(sb) * 32);
                float d0 = 0.f, d1 = 0.f;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint4 xv = __ldg(xq + p);
                    const __half2 * xh = reinterpret_cast<const __half2 *>(&xv);
                    const uint32_t hw = (p < 2 ? q2.x : q2.y) >> (16 * (p & 1));
                    const uint32_t w_lo = (qw[p] & 0x0F0F0F0Fu) | spread2(hw & 0xFFu);
                    const uint32_t w_hi = ((qw[p] >> 4) & 0x0F0F0F0Fu) | spread2((hw >> 8) & 0xFFu);
                    float dp = 0.f;
                    {
                        const float2 p0 = __half22float2(xh[0]), p1 = __half22float2(xh[1]);
                        const float2 f0 = __half22float2(__hsub2(u2h(__byte_perm(w_lo, 0x64646464u, 0x5140)), off));
                        const float2 f1 = __half22float2(__hsub2(u2h(__byte_perm(w_lo, 0x64646464u, 0x5342)), off));
                        dp = fmaf(f0.x, p0.x, fmaf(f0.y, p0.y, fmaf(f1.x, p1.x, f1.y * p1.y)));
                    }
                    {
                        const float2 p0 = __half22float2(xh[2]), p1 = __half22float2(xh[3]);
                        const float2 f0 = __half22float2(__hsub2(u2h(__byte_perm(w_hi, 0x64646464u, 0x5140)), off));
                        const float2 f1 = __half22float2(__hsub2(u2h(__byte_perm(w_hi, 0x64646464u, 0x5342)), off));
                        dp += fmaf(f0.x, p0.x, fmaf(f0.y, p0.y, fmaf(f1.x, p1.x, f1.y * p1.y)));
                    }
                    if (p < 2) d0 += dp;
                    else d1 += dp;
                }
                acc[c] = fmaf(s0, d0, fmaf(s1, d1, acc[c]));
            }
        }
    }
    if constexpr (LPR == 16 || LPR == 32) {
        for (int c = 0; c < nc; ++c) {
            float v = acc[c];
            for (int d = LPR >> 1; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
            if (lid == 0) y[int64_t(c) * a.ld + row] = v;
        }
    } else {
        const int half = lid >> 5, lane = lid & 31;
        for (int c = 0; c < nc; ++c) {
            float v = acc[c];
            for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
            if (lane == 0) sm[row_in_cta][half][c] = v;
        }
        __syncthreads();
        if (lid < nc) {
            y[int64_t(lid) * a.ld + row] = sm[row_in_cta][0][lid] + sm[row_in_cta][1][lid];
        }
    }
#endif
}

// 1-row-per-CTA K6 for small-row shapes (TPS = 2 threads per superblock -> high SM occupancy).
template <int MAX_NC, int TPS>
__global__ void __launch_bounds__(256) simt_k6_row_tps_k(Args a, const __half * __restrict__ x, float * __restrict__ y, int nc) {
#if TQLLM_VOLTA_BODY
    const int row = int(blockIdx.x);
    if (row >= a.rows) return;
    const int srow = a.rid ? int(__ldg(a.rid + row)) : row;
    const int nb = a.k / 32;
    const int tid = int(threadIdx.x);
    const int sb = tid / TPS, part = tid & (TPS - 1);
    float acc[MAX_NC] = {};
    if (sb < nb) {
        const auto * qp = reinterpret_cast<const uint2 *>(a.w + (int64_t(srow) * nb + sb) * 24);
        const uint8_t * rc = static_cast<const uint8_t *>(a.aux) + (int64_t(srow) * (a.k / 256) + (sb >> 3)) * 20;
        const uint32_t sc = __ldg(reinterpret_cast<const uint16_t *>(rc + (sb & 7) * 2));
        const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(__ldg(reinterpret_cast<const uint16_t *>(rc + 16)))));
        const float s0 = d * float(int8_t(sc & 0xFF)), s1 = d * float(int8_t(sc >> 8));
        const uint2 q2 = __ldg(qp + 2);
        const __half2 off = __float2half2_rn(1056.f);
        auto spread2 = [](uint32_t v) {
            return ((v & 3u) | ((v & 0xCu) << 6) | ((v & 0x30u) << 12) | ((v & 0xC0u) << 18)) << 4;
        };
        constexpr int NP = 4 / TPS;
        uint32_t qv[NP];
#pragma unroll
        for (int ip = 0; ip < NP; ++ip) qv[ip] = __ldg(reinterpret_cast<const uint32_t *>(qp) + part * NP + ip);
        for (int c = 0; c < nc; ++c) {
            const uint4 * xq = reinterpret_cast<const uint4 *>(x + int64_t(c) * a.k + int64_t(sb) * 32);
            float d0 = 0.f, d1 = 0.f;
#pragma unroll
            for (int ip = 0; ip < NP; ++ip) {
                const int p = part * NP + ip;
                const uint4 xv = __ldg(xq + p);
                const __half2 * xh = reinterpret_cast<const __half2 *>(&xv);
                const uint32_t hw = (p < 2 ? q2.x : q2.y) >> (16 * (p & 1));
                const uint32_t w_lo = (qv[ip] & 0x0F0F0F0Fu) | spread2(hw & 0xFFu);
                const uint32_t w_hi = ((qv[ip] >> 4) & 0x0F0F0F0Fu) | spread2((hw >> 8) & 0xFFu);
                float dp = 0.f;
                {
                    const float2 p0 = __half22float2(xh[0]), p1 = __half22float2(xh[1]);
                    const float2 f0 = __half22float2(__hsub2(u2h(__byte_perm(w_lo, 0x64646464u, 0x5140)), off));
                    const float2 f1 = __half22float2(__hsub2(u2h(__byte_perm(w_lo, 0x64646464u, 0x5342)), off));
                    dp = fmaf(f0.x, p0.x, fmaf(f0.y, p0.y, fmaf(f1.x, p1.x, f1.y * p1.y)));
                }
                {
                    const float2 p0 = __half22float2(xh[2]), p1 = __half22float2(xh[3]);
                    const float2 f0 = __half22float2(__hsub2(u2h(__byte_perm(w_hi, 0x64646464u, 0x5140)), off));
                    const float2 f1 = __half22float2(__hsub2(u2h(__byte_perm(w_hi, 0x64646464u, 0x5342)), off));
                    dp += fmaf(f0.x, p0.x, fmaf(f0.y, p0.y, fmaf(f1.x, p1.x, f1.y * p1.y)));
                }
                if (p < 2) d0 += dp;
                else d1 += dp;
            }
            acc[c] = fmaf(s0, d0, s1 * d1);
        }
    }
    __shared__ float sm[8][MAX_NC];
    const int warp = tid >> 5, lane = tid & 31, nwarps = int(blockDim.x) >> 5;
    for (int c = 0; c < nc; ++c) {
        float v = acc[c];
        for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
        if (lane == 0) sm[warp][c] = v;
    }
    __syncthreads();
    if (tid < nc) {
        float tot = 0.f;
        for (int w = 0; w < nwarps; ++w) tot += sm[w][tid];
        y[int64_t(tid) * a.ld + row] = tot;
    }
#endif
}

template <class F, class OUT>
void launch(Args a, const __half * x, OUT * y, int ncols, cudaStream_t s) {
    if (a.k % 32 || a.rows < 1 || ncols < 1) throw std::invalid_argument("volta gemv: k % 32 == 0, rows >= 1, ncols >= 1");
    if (!a.ld) a.ld = a.rows;
    if ((a.k / 32) % Group<F>::kBPS) throw std::invalid_argument("volta gemv: k not a multiple of the format's block group");
    // BF16 output stays on mma_k so matvec()/gemm() match volta_expert.cu bit-for-bit (tests/moe_device, expert_dedup).
    // FP32 output (all dense matvec_f32 projections) uses the faster SIMT kernel up to 16384 rows.
    if constexpr (std::is_same_v<OUT, __nv_bfloat16>) {
        const dim3 grid(unsigned((a.rows + 7) / 8));
        for (int c0 = 0; c0 < ncols; c0 += 8)
            mma_k<F, OUT><<<grid, 128, 0, s>>>(a, x + int64_t(c0) * a.k, y + int64_t(c0) * a.ld, std::min(8, ncols - c0));
        return;
    }
    // FP32 output uses HMMA m8n8k4 for non-K6 dense matrices >= 1024 rows (saturates all SMs across 1..8 columns).
    if (a.rows > 16384 || (!HasFastK6Trait<F>::value && a.rows >= 1024 && a.k >= 512)) {
        for (int c0 = 0; c0 < ncols; c0 += 8) {
            const int nc = std::min(8, ncols - c0);
            const __half * xc = x + int64_t(c0) * a.k;
            OUT * yc = y + int64_t(c0) * a.ld;
            if constexpr (std::is_same_v<OUT, float> && HasFastK6Trait<F>::value) {
                if (nc == 1) {
                    simt_k6_k<1, 32, 8><<<unsigned((a.rows + 7) / 8), 256, 0, s>>>(a, xc, yc, 1);
                    continue;
                }
            }
            mma_k<F, OUT><<<unsigned((a.rows + 7) / 8), 128, 0, s>>>(a, xc, yc, nc);
        }
        return;
    }
    const int ng = (a.k / 32) / Group<F>::kBPS;
    const int lpr = (a.rows < 1024 && ng >= 64) ? 64 : (ng <= 16 ? 16 : 32);
    auto run = [&](const __half * xc, OUT * yc, int nc) {
        if constexpr (std::is_same_v<OUT, float> && HasFastK6Trait<F>::value) {
            if (nc == 1 && a.rows >= 65536 && ng >= 64) {
                simt_k6_k<1, 16, 16><<<unsigned((a.rows + 15) / 16), 256, 0, s>>>(a, xc, yc, 1);
            } else if (lpr == 64) {
                const dim3 grid(unsigned((a.rows + 1) / 2));
                if (nc == 1) simt_k6_k<1, 64, 2><<<grid, 128, 0, s>>>(a, xc, yc, 1);
                else if (nc <= 4) simt_k6_k<4, 64, 2><<<grid, 128, 0, s>>>(a, xc, yc, nc);
                else simt_k6_k<8, 64, 2><<<grid, 128, 0, s>>>(a, xc, yc, nc);
            } else if (lpr == 16) {
                const dim3 grid(unsigned((a.rows + 7) / 8));
                if (nc == 1) simt_k6_k<1, 16, 8><<<grid, 128, 0, s>>>(a, xc, yc, 1);
                else if (nc <= 4) simt_k6_k<4, 16, 8><<<grid, 128, 0, s>>>(a, xc, yc, nc);
                else simt_k6_k<8, 16, 8><<<grid, 128, 0, s>>>(a, xc, yc, nc);
            } else if (a.rows >= 1024 && a.rows < 65536 && ng >= 64) {
                const dim3 grid(unsigned((a.rows + 1) / 2));
                if (nc == 1) simt_k6_k<1, 32, 2><<<grid, 64, 0, s>>>(a, xc, yc, 1);
                else if (nc <= 4) simt_k6_k<4, 32, 2><<<grid, 64, 0, s>>>(a, xc, yc, nc);
                else simt_k6_k<8, 32, 2><<<grid, 64, 0, s>>>(a, xc, yc, nc);
            } else {
                const dim3 grid(unsigned((a.rows + 3) / 4));
                if (nc == 1) simt_k6_k<1, 32, 4><<<grid, 128, 0, s>>>(a, xc, yc, 1);
                else if (nc <= 4) simt_k6_k<4, 32, 4><<<grid, 128, 0, s>>>(a, xc, yc, nc);
                else simt_k6_k<8, 32, 4><<<grid, 128, 0, s>>>(a, xc, yc, nc);
            }
            return;
        }
        if (lpr == 64) {
            const dim3 grid(unsigned(a.rows));
            if (nc == 1) simt_k<F, OUT, 1, 64><<<grid, 64, 0, s>>>(a, xc, yc, 1);
            else simt_k<F, OUT, 8, 64><<<grid, 64, 0, s>>>(a, xc, yc, nc);
        } else if (lpr == 16) {
            const dim3 grid(unsigned((a.rows + 7) / 8));
            if (nc == 1) simt_k<F, OUT, 1, 16><<<grid, 128, 0, s>>>(a, xc, yc, 1);
            else simt_k<F, OUT, 8, 16><<<grid, 128, 0, s>>>(a, xc, yc, nc);
        } else {
            const dim3 grid(unsigned((a.rows + 3) / 4));
            if (nc == 1) simt_k<F, OUT, 1, 32><<<grid, 128, 0, s>>>(a, xc, yc, 1);
            else simt_k<F, OUT, 8, 32><<<grid, 128, 0, s>>>(a, xc, yc, nc);
        }
    };
    for (int c0 = 0; c0 < ncols; c0 += 8)
        run(x + int64_t(c0) * a.k, y + int64_t(c0) * a.ld, std::min(8, ncols - c0));
}


template <int MAX_NC, int LPR, int RPC>
__global__ void __launch_bounds__(LPR * RPC) k6_swiglu_k(
    Args wa, Args wb, const __half * __restrict__ x, float * __restrict__ out, __half * __restrict__ out_h, int nc) {
#if TQLLM_VOLTA_BODY
    __shared__ float sma[LPR == 64 ? RPC : 1][2][MAX_NC], smb[LPR == 64 ? RPC : 1][2][MAX_NC];
    const int tid = int(threadIdx.x), row_in_cta = tid / LPR, lid = tid & (LPR - 1);
    const int row = int(blockIdx.x) * RPC + row_in_cta;
    if (row >= wa.rows) return;
    const int nb = wa.k / 32;
    const __half2 off = __float2half2_rn(1056.f);
    float acc_a[MAX_NC] = {}, acc_b[MAX_NC] = {};
    auto spread2 = [](uint32_t v) { return ((v & 3u) | ((v & 0xCu) << 6) | ((v & 0x30u) << 12) | ((v & 0xC0u) << 18)) << 4; };
    for (int sb = lid; sb < nb; sb += LPR) {
        const auto * qpa = reinterpret_cast<const uint2 *>(wa.w + (int64_t(row) * nb + sb) * 24);
        const auto * qpb = reinterpret_cast<const uint2 *>(wb.w + (int64_t(row) * nb + sb) * 24);
        const uint2 qa0 = __ldg(qpa), qa1 = __ldg(qpa + 1), qa2 = __ldg(qpa + 2);
        const uint2 qb0 = __ldg(qpb), qb1 = __ldg(qpb + 1), qb2 = __ldg(qpb + 2);
        const uint8_t * rca = static_cast<const uint8_t *>(wa.aux) + (int64_t(row) * (wa.k / 256) + (sb >> 3)) * 20;
        const uint8_t * rcb = static_cast<const uint8_t *>(wb.aux) + (int64_t(row) * (wb.k / 256) + (sb >> 3)) * 20;
        const uint32_t sca = __ldg(reinterpret_cast<const uint16_t *>(rca + (sb & 7) * 2));
        const uint32_t scb = __ldg(reinterpret_cast<const uint16_t *>(rcb + (sb & 7) * 2));
        const float da = __half2float(__ushort_as_half(static_cast<unsigned short>(__ldg(reinterpret_cast<const uint16_t *>(rca + 16)))));
        const float db = __half2float(__ushort_as_half(static_cast<unsigned short>(__ldg(reinterpret_cast<const uint16_t *>(rcb + 16)))));
        const float sa0 = da * float(int8_t(sca & 0xFF)), sa1 = da * float(int8_t(sca >> 8));
        const float sb0 = db * float(int8_t(scb & 0xFF)), sb1 = db * float(int8_t(scb >> 8));
        const uint32_t qwa[4] = {qa0.x, qa0.y, qa1.x, qa1.y}, qwb[4] = {qb0.x, qb0.y, qb1.x, qb1.y};
        for (int c = 0; c < nc; ++c) {
            const uint4 * xq = reinterpret_cast<const uint4 *>(x + int64_t(c) * wa.k + int64_t(sb) * 32);
            float da0 = 0.f, da1 = 0.f, db0 = 0.f, db1 = 0.f;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint4 xv = __ldg(xq + p);
                const __half2 * xh = reinterpret_cast<const __half2 *>(&xv);
                const float2 p0 = __half22float2(xh[0]), p1 = __half22float2(xh[1]), p2 = __half22float2(xh[2]), p3 = __half22float2(xh[3]);
                const uint32_t hwa = (p < 2 ? qa2.x : qa2.y) >> (16 * (p & 1));
                const uint32_t wa_lo = (qwa[p] & 0x0F0F0F0Fu) | spread2(hwa & 0xFFu);
                const uint32_t wa_hi = ((qwa[p] >> 4) & 0x0F0F0F0Fu) | spread2((hwa >> 8) & 0xFFu);
                const float2 fa0 = __half22float2(__hsub2(u2h(__byte_perm(wa_lo, 0x64646464u, 0x5140)), off));
                const float2 fa1 = __half22float2(__hsub2(u2h(__byte_perm(wa_lo, 0x64646464u, 0x5342)), off));
                const float2 fa2 = __half22float2(__hsub2(u2h(__byte_perm(wa_hi, 0x64646464u, 0x5140)), off));
                const float2 fa3 = __half22float2(__hsub2(u2h(__byte_perm(wa_hi, 0x64646464u, 0x5342)), off));
                const float dpa = fmaf(fa0.x, p0.x, fmaf(fa0.y, p0.y, fmaf(fa1.x, p1.x, fa1.y * p1.y)))
                                + fmaf(fa2.x, p2.x, fmaf(fa2.y, p2.y, fmaf(fa3.x, p3.x, fa3.y * p3.y)));
                const uint32_t hwb = (p < 2 ? qb2.x : qb2.y) >> (16 * (p & 1));
                const uint32_t wb_lo = (qwb[p] & 0x0F0F0F0Fu) | spread2(hwb & 0xFFu);
                const uint32_t wb_hi = ((qwb[p] >> 4) & 0x0F0F0F0Fu) | spread2((hwb >> 8) & 0xFFu);
                const float2 fb0 = __half22float2(__hsub2(u2h(__byte_perm(wb_lo, 0x64646464u, 0x5140)), off));
                const float2 fb1 = __half22float2(__hsub2(u2h(__byte_perm(wb_lo, 0x64646464u, 0x5342)), off));
                const float2 fb2 = __half22float2(__hsub2(u2h(__byte_perm(wb_hi, 0x64646464u, 0x5140)), off));
                const float2 fb3 = __half22float2(__hsub2(u2h(__byte_perm(wb_hi, 0x64646464u, 0x5342)), off));
                const float dpb = fmaf(fb0.x, p0.x, fmaf(fb0.y, p0.y, fmaf(fb1.x, p1.x, fb1.y * p1.y)))
                                + fmaf(fb2.x, p2.x, fmaf(fb2.y, p2.y, fmaf(fb3.x, p3.x, fb3.y * p3.y)));
                if (p < 2) { da0 += dpa; db0 += dpb; } else { da1 += dpa; db1 += dpb; }
            }
            acc_a[c] = fmaf(sa0, da0, fmaf(sa1, da1, acc_a[c]));
            acc_b[c] = fmaf(sb0, db0, fmaf(sb1, db1, acc_b[c]));
        }
    }
    if constexpr (LPR <= 32) {
        for (int c = 0; c < nc; ++c) {
            float va = acc_a[c], vb = acc_b[c];
            for (int d = LPR >> 1; d; d >>= 1) { va += __shfl_xor_sync(0xffffffffu, va, d); vb += __shfl_xor_sync(0xffffffffu, vb, d); }
            if (lid == 0) {
                const float v = (va / (1.f + expf(-va))) * vb;
                const int64_t idx = int64_t(c) * wa.ld + row;
                out[idx] = v;
                if (out_h) out_h[idx] = __float2half_rn(v);
            }
        }
    } else {
        const int half = lid >> 5, lane = lid & 31;
        for (int c = 0; c < nc; ++c) {
            float va = acc_a[c], vb = acc_b[c];
            for (int d = 16; d; d >>= 1) { va += __shfl_xor_sync(0xffffffffu, va, d); vb += __shfl_xor_sync(0xffffffffu, vb, d); }
            if (lane == 0) { sma[row_in_cta][half][c] = va; smb[row_in_cta][half][c] = vb; }
        }
        __syncthreads();
        if (lid < nc) {
            const float va = sma[row_in_cta][0][lid] + sma[row_in_cta][1][lid];
            const float vb = smb[row_in_cta][0][lid] + smb[row_in_cta][1][lid];
            const float v = (va / (1.f + expf(-va))) * vb;
            const int64_t idx = int64_t(lid) * wa.ld + row;
            out[idx] = v;
            if (out_h) out_h[idx] = __float2half_rn(v);
        }
    }
#endif
}

template <int MAX_NC, int LPR, int RPC>
__global__ void __launch_bounds__(LPR * RPC) k6_pair_k(
    Args wa, Args wb, const __half * __restrict__ x, float * __restrict__ ya, float * __restrict__ yb, int nc) {
#if TQLLM_VOLTA_BODY
    __shared__ float sm[LPR == 64 ? RPC : 1][2][MAX_NC];
    const int tid = int(threadIdx.x), row_in_cta = tid / LPR, lid = tid & (LPR - 1);
    const int row_idx = int(blockIdx.x) * RPC + row_in_cta;
    const bool is_b = row_idx >= wa.rows;
    const int row = is_b ? (row_idx - wa.rows) : row_idx;
    if (is_b && row >= wb.rows) return;
    const Args & a = is_b ? wb : wa;
    float * y = is_b ? yb : ya;
    const int nb = a.k / 32;
    const __half2 off = __float2half2_rn(1056.f);
    float acc[MAX_NC] = {};
    auto spread2 = [](uint32_t v) { return ((v & 3u) | ((v & 0xCu) << 6) | ((v & 0x30u) << 12) | ((v & 0xC0u) << 18)) << 4; };
    for (int sb = lid; sb < nb; sb += LPR) {
        const auto * qp = reinterpret_cast<const uint2 *>(a.w + (int64_t(row) * nb + sb) * 24);
        const uint2 q0 = __ldg(qp), q1 = __ldg(qp + 1), q2 = __ldg(qp + 2);
        const uint8_t * rc = static_cast<const uint8_t *>(a.aux) + (int64_t(row) * (a.k / 256) + (sb >> 3)) * 20;
        const uint32_t sc = __ldg(reinterpret_cast<const uint16_t *>(rc + (sb & 7) * 2));
        const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(__ldg(reinterpret_cast<const uint16_t *>(rc + 16)))));
        const float s0 = d * float(int8_t(sc & 0xFF)), s1 = d * float(int8_t(sc >> 8));
        const uint32_t qw[4] = {q0.x, q0.y, q1.x, q1.y};
        for (int c = 0; c < nc; ++c) {
            const uint4 * xq = reinterpret_cast<const uint4 *>(x + int64_t(c) * a.k + int64_t(sb) * 32);
            float d0 = 0.f, d1 = 0.f;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint4 xv = __ldg(xq + p);
                const __half2 * xh = reinterpret_cast<const __half2 *>(&xv);
                const uint32_t hw = (p < 2 ? q2.x : q2.y) >> (16 * (p & 1));
                const uint32_t w_lo = (qw[p] & 0x0F0F0F0Fu) | spread2(hw & 0xFFu);
                const uint32_t w_hi = ((qw[p] >> 4) & 0x0F0F0F0Fu) | spread2((hw >> 8) & 0xFFu);
                const float2 p0 = __half22float2(xh[0]), p1 = __half22float2(xh[1]), p2 = __half22float2(xh[2]), p3 = __half22float2(xh[3]);
                const float2 f0 = __half22float2(__hsub2(u2h(__byte_perm(w_lo, 0x64646464u, 0x5140)), off));
                const float2 f1 = __half22float2(__hsub2(u2h(__byte_perm(w_lo, 0x64646464u, 0x5342)), off));
                const float2 f2 = __half22float2(__hsub2(u2h(__byte_perm(w_hi, 0x64646464u, 0x5140)), off));
                const float2 f3 = __half22float2(__hsub2(u2h(__byte_perm(w_hi, 0x64646464u, 0x5342)), off));
                const float dp = fmaf(f0.x, p0.x, fmaf(f0.y, p0.y, fmaf(f1.x, p1.x, f1.y * p1.y)))
                               + fmaf(f2.x, p2.x, fmaf(f2.y, p2.y, fmaf(f3.x, p3.x, f3.y * p3.y)));
                if (p < 2) d0 += dp; else d1 += dp;
            }
            acc[c] = fmaf(s0, d0, fmaf(s1, d1, acc[c]));
        }
    }
    if constexpr (LPR <= 32) {
        for (int c = 0; c < nc; ++c) {
            float v = acc[c];
            for (int d = LPR >> 1; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
            if (lid == 0) y[int64_t(c) * a.ld + row] = v;
        }
    } else {
        const int half = lid >> 5, lane = lid & 31;
        for (int c = 0; c < nc; ++c) {
            float v = acc[c];
            for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
            if (lane == 0) sm[row_in_cta][half][c] = v;
        }
        __syncthreads();
        if (lid < nc) y[int64_t(lid) * a.ld + row] = sm[row_in_cta][0][lid] + sm[row_in_cta][1][lid];
    }
#endif
}
}  // namespace tqllm_cuda::volta
