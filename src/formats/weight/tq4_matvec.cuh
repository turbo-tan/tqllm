#pragma once
// tq4.cu split for build parallelism: TQ4 / TQ3 matvec kernel templates and their launchers, instantiated by
// tq4_b{4,3}_{bf16,f32}.cu (one weight width x output type each) and tq4.cu (the rest).
// TQ4 weight format kernels (see src/formats/weight/tq4.cpp).
#include "debug.hpp"
#include "common.cuh"


#include "quant_kernels.cuh"
#include "matvec_rules.hpp"
#include "device_caps.hpp"
#include "volta_gemv.hpp"

#include <cstdint>
#include <utility>
#include <cstdio>
#include <map>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

namespace tqllm_cuda {
using namespace tqllm_dev;

// ---- TQ4: rotated 4-bit (per 128: Turbo4 s1 signs, Hadamard / sqrt(128)) on the 16-level code
// (negative << 3) | rank, one FP16 scale per 128; w_rot = L[code] * s (L = int8 Turbo4 levels). Codes in natural nibble
// order (low nibble = even column), so a 16-bit field holds 4 consecutive weights = one PRMT decode.
namespace tq4k {
static __device__ __constant__ uint32_t S1[4] = {0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u};
__device__ __forceinline__ uint32_t expand(uint32_t c) {  // 4 nibbles -> 4 int8 levels +-{6,18,31,44,58,75,96,127}
    const uint32_t pm = __byte_perm(0x2C1F1206u, 0x7F604B3Au, c & 0x7777u);
    uint32_t sg = (c >> 3) & 0x1111u;
    sg = (sg & 0x0011u) | ((sg & 0x1100u) << 8);
    sg = (sg & 0x00010001u) | ((sg & 0x00100010u) << 4);
    return __vadd4(pm ^ (sg * 0xFFu), sg);
}
// TQ3 (3-bit, same rotation): codes (negative << 2) | rank on the 8-level code, int8 levels +-{14,45,79,127}.
// Nibble-sliced planes per 32 weights of a row, three uint32: A0 = rank of code j in bits 4j..4j+1 and of code j + 8 in
// bits 4j+2..4j+3 (j = 0..7), A1 the same for codes 16..31, C = sign of code j at bit 4j, j + 8 at 4j+1, j + 16 at 4j+2,
// j + 24 at 4j+3. nibbles3() rebuilds TQ4-layout nibbles (rank in bits 0-1, sign in bit 3) with masks and shifts only,
// so the TQ4 MMA path is reused unchanged.
__device__ __forceinline__ uint4 nibbles3(uint32_t a0, uint32_t a1, uint32_t c) {
    constexpr uint32_t R = 0x33333333u, S = 0x88888888u;
    return make_uint4((a0 & R) | ((c << 3) & S), ((a0 >> 2) & R) | ((c << 2) & S), (a1 & R) | ((c << 1) & S),
                      ((a1 >> 2) & R) | (c & S));
}
// IQ4_NL codebook (llama.cpp kvalues_iq4nl, MIT - reused only to read IQ4_XS files bit-exactly; see NOTICE) as
// level + 128 bytes: 4 nibbles -> 4 offset bytes in two PRMT lookups and one PRMT select on each nibble's bit 3.
constexpr uint32_t IQ4_L0 = 0x3F2D1801u, IQ4_L1 = 0x766A5D4Fu, IQ4_L2 = 0xA6998D81u, IQ4_L3 = 0xF1D9C5B5u;
__device__ __forceinline__ uint32_t iq4_levels(uint32_t c) {
    const uint32_t s = c & 0x7777u;
    const uint32_t lo = __byte_perm(IQ4_L0, IQ4_L1, s), hi = __byte_perm(IQ4_L2, IQ4_L3, s);
    return __byte_perm(lo, hi, 0x3210u | ((c >> 1) & 0x4444u));
}
// IQ4_XS per-32 scale d * (ls - 32) from its 8-byte record per 256 weights (d, scales_h, scales_l[4]), read as one uint2.
__device__ __forceinline__ __half iq4_scale_r(uint2 r, int sub) {
    const __half d = __ushort_as_half(uint16_t(r.x & 0xFFFFu));
    const uint32_t sh = r.x >> 16;
    const int ls = int((r.y >> (4 * sub)) & 0xF) | int(((sh >> (2 * sub)) & 3) << 4);  // scales_l nibble sub = bits 4 sub
    return __float2half(__half2float(d) * float(ls - 32));
}
__device__ __forceinline__ __half iq4_scale(const uint8_t * rec, int sub) {
    return iq4_scale_r(__ldg(reinterpret_cast<const uint2 *>(rec)), sub);
}

// IQ3_S grid (llama.cpp iq3s_grid, MIT - reused only to read IQ3_S files bit-exactly; see NOTICE): 512 groups of 4
// magnitudes 1..15. The split-K kernel stages it in shared memory per CTA.
static __device__ const uint32_t IQ3S_GRID_G[512] = {
#include "iq3s_grid.inc"
};
// IQ3_S group of 4: grid magnitudes with 4 sign bits applied, as level + 128 bytes
__device__ __forceinline__ uint32_t iq3_levels(uint32_t mag, uint32_t sg4) {
    const uint32_t m = ((sg4 * 0x00204081u) & 0x01010101u) * 0xFFu;  // sign bit i -> byte i = 0xFF
    return __vsub4(mag ^ m, m) ^ 0x80808080u;
}
// IQ3 record per 256 weights, bytes: d (0-1), qh[8] (2-9, one byte per 32-weight block), scales[4] (10-13), pad
__device__ __forceinline__ __half iq3_scale_r(uint4 r, int sub) {  // d * (1 + 2 * nibble sub)
    const uint64_t hi = (uint64_t(r.w) << 32) | r.z;                   // bytes 8..15
    const int nib = int((hi >> (16 + 8 * (sub / 2) + 4 * (sub & 1))) & 0xFu);
    return __float2half(__half2float(__ushort_as_half(uint16_t(r.x & 0xFFFFu))) * float(1 + 2 * nib));
}
__device__ __forceinline__ uint32_t iq3_qh_r(uint4 r, int sub) {
    const uint64_t lo = (uint64_t(r.y) << 32) | r.x;                   // bytes 0..7
    return sub < 6 ? uint32_t(lo >> (8 * (2 + sub))) & 0xFFu : (r.z >> (8 * (sub - 6))) & 0xFFu;
}

template <int BITS> __device__ __forceinline__ uint32_t expand_b(uint32_t c) {  // expand() with the BITS level table
    if constexpr (BITS == 4) return expand(c);
    const uint32_t pm = __byte_perm(0x7F4F2D0Eu, 0u, c & 0x7777u);
    uint32_t sg = (c >> 3) & 0x1111u;
    sg = (sg & 0x0011u) | ((sg & 0x1100u) << 8);
    sg = (sg & 0x00010001u) | ((sg & 0x00100010u) << 4);
    return __vadd4(pm ^ (sg * 0xFFu), sg);
}
// expand(c) ^ 0x80808080 (levels + 128) in 6 ops: magnitude from a +128 and a -128 byte table, blended by the nibble
// signs replicated per byte (raw PRMT sign mode; __byte_perm masks the selector to 3 bits). Exhaustively identical,
// but slower in the matvec on the 3090 (24.2 -> 24.7 ms per round: 3 PRMT vs 1), so unused; kept for Blackwell trials.
__device__ __forceinline__ uint32_t expand_u(uint32_t c) {
    const uint32_t sel = c & 0x7777u;
    const uint32_t pos = __byte_perm(0xAC9F9286u, 0xFFE0CBBAu, sel), neg = __byte_perm(0x54616E7Au, 0x01203546u, sel);
    uint32_t m;
    asm("prmt.b32 %0, %1, %2, 0xD9C8;" : "=r"(m) : "r"(c << 4), "r"(c));
    return (pos & ~m) | (neg & m);
}
}

// NCOL: column capacity (NT = NCOL / 8 rounded up tiles of 8 columns share every dequantised weight fragment);
// nc <= NCOL: columns actually present.
// TQ4_MINB (compile time): blocks per SM the register budget must allow for the <= 8-column kernels; 3 (79 regs,
// 50% occupancy) was slower in-model on the 3090 (23.8 -> 24.35 ms per round) than 1 (92 regs, 33%)
#ifndef TQ4_MINB
#define TQ4_MINB 1
#endif
// TQ3_MINB: blocks per SM for the TQ3 (block-per-lane) kernels; bounds the register count so latency is hidden
#ifndef TQ3_MINB
#define TQ3_MINB 2
#endif
// PF: 0 = loads then compute per k block; 1 = next block's weights AND activations in flight (doubles registers);
// 2 = next block's weights in flight, activations loaded just in time (they are L2 resident and shared by all rows);
// 3 = two k blocks per iteration with all their weight loads issued first (four 16-byte loads in flight per lane, no
// buffer carried across iterations). PF >= 2 run under a 2 (MT 2) / 3 (MT 1) blocks-per-SM register bound.
// L1: the same code as a second instance that prefers L1 over shared memory (prefer_l1; TQ4 at 5-8 columns).
template <int NCOL, int MT, class OUT = __nv_bfloat16, int PF = 0, int BITS = 4, bool L1 = false>
__global__ void __launch_bounds__(256, BITS == 3 ? TQ3_MINB : PF >= 2 ? (MT == 1 ? 3 : 2) : (NCOL <= 8 && MT <= 2 && PF != 1) ? TQ4_MINB : 1) tq4_matvec_k(const uint8_t * w4, const __half * sc, const __half * xh, OUT * y,
                                                    int rows, int k, int nc, int ldy, int nw) {
    // PF: the next k block's weights, scales and activations are loaded while the current one computes. Per row and
    // column the k split, MMA order and 8-warp reduction do not depend on MT or PF: bit-identical results.
    constexpr int NT = (NCOL + 7) / 8;
    __shared__ float red[8][32][4 * MT * NT];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, g = lane / 4, t = lane % 4;
    const int row0 = blockIdx.x * 16 * MT;
    const int nb = k / 32, ng = k / 128;
    float c[MT][NT][4] = {};
    struct Ld {
        uint4 wa[MT], wb[MT], x[NT][4];
        uint32_t sa[MT], sb[MT];
    };
    auto load_x = [&](int s0, Ld & L) {
        const int s = s0 + t;
        const bool ok = s < nb;
#pragma unroll
        for (int tt = 0; tt < NT; ++tt) {
            const bool on = ok && 8 * tt + g < nc;
            const uint4 * xp = reinterpret_cast<const uint4 *>(xh + int64_t(8 * tt + g) * k + int64_t(s) * 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) L.x[tt][i] = on ? __ldg(&xp[i]) : make_uint4(0, 0, 0, 0);
        }
    };
    auto load_w = [&](int s0, Ld & L) {
        const int s = s0 + t;
        const bool ok = s < nb;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int ra = min(row0 + m * 16 + g, rows - 1), rb = min(row0 + m * 16 + g + 8, rows - 1);
            L.wa[m] = L.wb[m] = make_uint4(0, 0, 0, 0);
            L.sa[m] = L.sb[m] = 0;
            if (ok) {
                if constexpr (BITS == 3) {
                    // device layout: per row, planes [A0 x nb][A1 x nb][C x nb] (coalesced across the quad's segments)
                    const uint32_t * pa = reinterpret_cast<const uint32_t *>(w4) + int64_t(ra) * nb * 3 + s;
                    const uint32_t * pb = reinterpret_cast<const uint32_t *>(w4) + int64_t(rb) * nb * 3 + s;
                    L.wa[m] = tq4k::nibbles3(__ldg(pa), __ldg(pa + nb), __ldg(pa + 2 * nb));
                    L.wb[m] = tq4k::nibbles3(__ldg(pb), __ldg(pb + nb), __ldg(pb + 2 * nb));
                } else {
                    L.wa[m] = __ldg(reinterpret_cast<const uint4 *>(w4 + int64_t(ra) * (k / 2) + int64_t(s) * 16));
                    L.wb[m] = __ldg(reinterpret_cast<const uint4 *>(w4 + int64_t(rb) * (k / 2) + int64_t(s) * 16));
                }
                const __half2 sa2 = __half2half2(sc[int64_t(ra) * ng + s / 4]), sb2 = __half2half2(sc[int64_t(rb) * ng + s / 4]);
                L.sa[m] = *reinterpret_cast<const uint32_t *>(&sa2);
                L.sb[m] = *reinterpret_cast<const uint32_t *>(&sb2);
            }
        }
    };
    auto load = [&](int s0, Ld & L) {
        load_x(s0, L);
        load_w(s0, L);
    };
    // (1152 + L) - 1152 = L exactly in FP16, then one rounding by the scale
    auto deq = [&](uint32_t lv, uint32_t sel, uint32_t su) {
        return hmul2u(hadd2u(__byte_perm(lv, 0x64646464u, sel), 0xE480E480u), su);
    };
    auto compute = [&](const Ld & L) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const uint4 wa = L.wa[m], wb = L.wb[m];
            const uint32_t sa = L.sa[m], sb = L.sb[m];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t a0 = h ? wa.z : wa.x, a1 = h ? wa.w : wa.y, b0 = h ? wb.z : wb.x, b1 = h ? wb.w : wb.y;
                const uint32_t fa[4] = {a0 & 0xFFFFu, a0 >> 16, a1 & 0xFFFFu, a1 >> 16};
                const uint32_t fb[4] = {b0 & 0xFFFFu, b0 >> 16, b1 & 0xFFFFu, b1 >> 16};
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const uint32_t la = tq4k::expand_b<BITS>(fa[u]) ^ 0x80808080u, lb = tq4k::expand_b<BITS>(fb[u]) ^ 0x80808080u;
                    const uint32_t d0 = deq(la, 0x5140, sa), d1 = deq(lb, 0x5140, sb), d2 = deq(la, 0x5342, sa),
                                   d3 = deq(lb, 0x5342, sb);
#pragma unroll
                    for (int tt = 0; tt < NT; ++tt) {
                        const uint4 xa = L.x[tt][2 * h], xb = L.x[tt][2 * h + 1];
                        const uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                        mma_f16(c[m][tt], d0, d1, d2, d3, xw[2 * u], xw[2 * u + 1]);
                    }
                }
            }
        }
    };
    if constexpr (BITS == 3) {
        // One 128-weight block per lane and step: three aligned 16-byte loads per row (the A0 / A1 / C words of the
        // block's four segments, row plane-major layout), then its four segments through compute(). nw warps split
        // the k blocks (chosen per shape by the launcher so the last step is not mostly idle).
        const int nb4 = k / 128;
        for (int S0 = warp * 4; S0 < nb4; S0 += 4 * nw) {
            const int S = S0 + t;
            const bool ok = S < nb4;
            uint4 pa[MT][3], pb[MT][3];
            uint32_t sa[MT], sb[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int ra = min(row0 + m * 16 + g, rows - 1), rb = min(row0 + m * 16 + g + 8, rows - 1);
                const uint4 * qa = reinterpret_cast<const uint4 *>(w4) + int64_t(ra) * nb / 4 * 3 + S;
                const uint4 * qb = reinterpret_cast<const uint4 *>(w4) + int64_t(rb) * nb / 4 * 3 + S;
#pragma unroll
                for (int pl = 0; pl < 3; ++pl) {
                    pa[m][pl] = ok ? __ldg(qa + pl * (nb / 4)) : make_uint4(0, 0, 0, 0);
                    pb[m][pl] = ok ? __ldg(qb + pl * (nb / 4)) : make_uint4(0, 0, 0, 0);
                }
                const __half2 sa2 = __half2half2(ok ? sc[int64_t(ra) * ng + S] : __float2half(0.f));
                const __half2 sb2 = __half2half2(ok ? sc[int64_t(rb) * ng + S] : __float2half(0.f));
                sa[m] = *reinterpret_cast<const uint32_t *>(&sa2);
                sb[m] = *reinterpret_cast<const uint32_t *>(&sb2);
            }
            auto word = [](const uint4 & v, int j) { return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w; };
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {  // not unrolled: one segment's activations live at a time (register budget)
                Ld cur;
                const int sg = 4 * S + j;
#pragma unroll
                for (int tt = 0; tt < NT; ++tt) {
                    const bool on = ok && 8 * tt + g < nc;
                    const uint4 * xp = reinterpret_cast<const uint4 *>(xh + int64_t(8 * tt + g) * k + int64_t(sg) * 32);
#pragma unroll
                    for (int i = 0; i < 4; ++i) cur.x[tt][i] = on ? __ldg(&xp[i]) : make_uint4(0, 0, 0, 0);
                }
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    cur.wa[m] = tq4k::nibbles3(word(pa[m][0], j), word(pa[m][1], j), word(pa[m][2], j));
                    cur.wb[m] = tq4k::nibbles3(word(pb[m][0], j), word(pb[m][1], j), word(pb[m][2], j));
                    cur.sa[m] = sa[m], cur.sb[m] = sb[m];
                }
                compute(cur);
            }
        }
    } else if constexpr (PF == 2) {
        Ld cur, nxt;
        int s0 = warp * 4;
        if (s0 < nb) load_w(s0, cur);
        for (; s0 < nb; s0 += 32) {
            const bool more = s0 + 32 < nb;
            if (more) load_w(s0 + 32, nxt);
            load_x(s0, cur);
            compute(cur);
            if (more) {
#pragma unroll
                for (int m = 0; m < MT; ++m) cur.wa[m] = nxt.wa[m], cur.wb[m] = nxt.wb[m], cur.sa[m] = nxt.sa[m], cur.sb[m] = nxt.sb[m];
            }
        }
    } else if constexpr (PF == 3) {
        for (int s0 = warp * 4; s0 < nb; s0 += 64) {
            Ld c0, c1;
            load_w(s0, c0);
            const bool two = s0 + 32 < nb;
            if (two) load_w(s0 + 32, c1);
            load_x(s0, c0);
            compute(c0);
            if (two) {
                load_x(s0 + 32, c1);
                compute(c1);
            }
        }
    } else if constexpr (PF == 1) {
        Ld cur, nxt;
        int s0 = warp * 4;
        if (s0 < nb) load(s0, cur);
        for (; s0 < nb; s0 += 32) {
            const bool more = s0 + 32 < nb;
            if (more) load(s0 + 32, nxt);
            compute(cur);
            if (more) cur = nxt;
        }
    } else {
        for (int s0 = warp * 4; s0 < nb; s0 += 32) {
            Ld cur;
            load(s0, cur);
            compute(cur);
        }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int tt = 0; tt < NT; ++tt)
#pragma unroll
            for (int i = 0; i < 4; ++i) red[warp][lane][4 * (m * NT + tt) + i] = c[m][tt][i];
    __syncthreads();
    if (warp < MT) {
        const int m = warp;
#pragma unroll
        for (int tt = 0; tt < NT; ++tt) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        for (int w2 = 0; w2 < nw; ++w2)
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] += red[w2][lane][4 * (m * NT + tt) + i];
        const int n0 = 8 * tt + 2 * t, n1 = n0 + 1, r = row0 + m * 16 + g;
        auto put = [&](int64_t i, float v2) {
            if constexpr (std::is_same_v<OUT, float>) y[i] = v2;
            else y[i] = __float2bfloat16_rn(v2);
        };
        if (r < rows) {
            if (n0 < nc) put(int64_t(n0) * ldy + r, v[0]);
            if (n1 < nc) put(int64_t(n1) * ldy + r, v[1]);
        }
        if (r + 8 < rows) {
            if (n0 < nc) put(int64_t(n0) * ldy + r + 8, v[2]);
            if (n1 < nc) put(int64_t(n1) * ldy + r + 8, v[3]);
        }
        }
    }
}

// TQ3 (301) matvec in the shape of tq3_matvec_h_k (TQ3_4S): CTA = 8 warps on one 16-row tile, split-K across warps,
// the 4 lanes of a quad take 4 consecutive 32-weight blocks of the same rows (one 128-weight scale group) and each lane
// decodes its two blocks (rows g, g + 8) once. Codes go straight to (level + 128) bytes with one PRMT over an 8-entry
// table indexed by (negative << 2) | rank (nibbles3cb), then the exact FP16 dequant of the generic kernel:
// ((1152 + L) - 1152) * s, so every weight value is the same as tq4_matvec_k<.., 3>'s. k is permuted identically in A
// and B: MMA u takes elements 4u..4u+3 of lane t's block. NCOL <= 8: one accumulator tile; 9..16: two.
namespace tq4k {
__device__ __forceinline__ uint4 nibbles3cb(uint32_t a0, uint32_t a1, uint32_t c) {  // rank bits 0-1, sign bit 2
    constexpr uint32_t R = 0x33333333u, S = 0x44444444u;
    return make_uint4((a0 & R) | ((c << 2) & S), ((a0 >> 2) & R) | ((c << 1) & S), (a1 & R) | (c & S),
                      ((a1 >> 2) & R) | ((c >> 1) & S));
}
constexpr uint32_t TQ3_CB_LO = 0xFFCFAD8Eu;  // levels + 128 for ranks 0..3: 14, 45, 79, 127
constexpr uint32_t TQ3_CB_HI = 0x01315372u;  // negative: -14, -45, -79, -127
}  // namespace tq4k

// PF: the next step's codes and scales are loaded before this step computes (long k: one wave of CTAs, so every warp
// walks many dependent steps; the prefetch keeps two steps of weight loads in flight). MT: 16-row tiles per CTA; each
// activation fragment (L2) serves MT tiles (the 3-bit weights are fewer bytes than the activations they meet). Per row
// and column the k split, MMA order and 8-warp reduction do not depend on MT or PF: same results.
template <int NCOL, class OUT, int PF = 0, int MT = 1, bool PFX = false, int BITS = 3>
__global__ void __launch_bounds__(256, NCOL > 8 && MT == 2 ? 2 : 1) tq3b_matvec_h_k(const uint32_t * w3, const __half * sc,
                                                                      const __half * xh, OUT * y, int rows, int k, int nc,
                                                                      int ldy) {
    constexpr int NACC = NCOL > 8 ? 8 : 4;
    __shared__ float red[8][32][MT * NACC];
    __shared__ uint32_t g3[BITS == 21 ? 512 : 1];  // IQ3: the 512-group magnitude grid
    if constexpr (BITS == 21) {
        for (int i = threadIdx.x; i < 512; i += 256) g3[i] = tq4k::IQ3S_GRID_G[i];
        __syncthreads();
    }
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, g = lane / 4, t = lane % 4;
    const int row0 = blockIdx.x * 16 * MT, nb = k / 32, ng = k / 128;
    int rr[MT][2];
    const uint32_t * pw[MT][2];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            rr[m][h] = min(row0 + 16 * m + g + 8 * h, rows - 1);
            pw[m][h] = w3 + int64_t(rr[m][h]) * nb * (BITS == 3 || BITS == 21 ? 3 : 4);
        }
    float c[MT][NACC] = {};
    // words per 32-weight block: TQ3 planes A0 / A1 / C, TQ4 / IQ4N one uint4, IQ3 8 grid-index bytes + 4 sign bytes
    constexpr int NWD = BITS == 3 || BITS == 21 ? 3 : 4;
    struct Q { uint32_t q[MT][2][NWD]; __half s[MT][2]; uint32_t qh[MT][2]; };
    auto loadq = [&](int b, Q & q) {
        const bool ok = b < nb;
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                if constexpr (BITS == 3) {
#pragma unroll
                    for (int pl = 0; pl < 3; ++pl) q.q[m][h][pl] = ok ? __ldg(pw[m][h] + pl * nb + b) : 0u;
                } else if constexpr (BITS == 21) {
#pragma unroll
                    for (int i = 0; i < 3; ++i) q.q[m][h][i] = ok ? __ldg(pw[m][h] + 3 * b + i) : 0u;
                } else {
                    const uint4 v = ok ? __ldg(reinterpret_cast<const uint4 *>(pw[m][h]) + b) : make_uint4(0, 0, 0, 0);
                    q.q[m][h][0] = v.x, q.q[m][h][1] = v.y, q.q[m][h][2] = v.z, q.q[m][h][3] = v.w;
                }
                if constexpr (BITS == 21) {  // IQ3: 16-byte record per 256 weights
                    const uint4 r = ok ? __ldg(reinterpret_cast<const uint4 *>(reinterpret_cast<const uint8_t *>(sc) +
                                                                                (int64_t(rr[m][h]) * (nb / 8) + b / 8) * 16))
                                       : make_uint4(0, 0, 0, 0);
                    q.s[m][h] = tq4k::iq3_scale_r(r, b % 8);
                    q.qh[m][h] = tq4k::iq3_qh_r(r, b % 8);
                } else if constexpr (BITS == 14) {  // IQ4N: 8-byte record per 256 weights
                    const uint8_t * rec = reinterpret_cast<const uint8_t *>(sc) + (int64_t(rr[m][h]) * (nb / 8) + b / 8) * 8;
                    q.s[m][h] = ok ? tq4k::iq4_scale(rec, b % 8) : __float2half(0.f);
                } else if constexpr (BITS == 15) {  // IQ4L: FP16 scale per 32 weights
                    q.s[m][h] = ok ? sc[int64_t(rr[m][h]) * nb + b] : __float2half(0.f);
                } else {
                    q.s[m][h] = ok ? sc[int64_t(rr[m][h]) * ng + b / 4] : __float2half(0.f);
                }
            }
    };
    auto loadx = [&](int b, uint4 * x4, uint4 * x42) {
        const bool ok = b < nb;
#pragma unroll
        for (int i = 0; i < 4; ++i) x4[i] = x42[i] = make_uint4(0, 0, 0, 0);
        if (g < nc && ok) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(xh + int64_t(g) * k + int64_t(b) * 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) x4[i] = __ldg(&xp[i]);
        }
        if constexpr (NCOL > 8) {
            if (g + 8 < nc && ok) {
                const uint4 * xp = reinterpret_cast<const uint4 *>(xh + int64_t(g + 8) * k + int64_t(b) * 32);
#pragma unroll
                for (int i = 0; i < 4; ++i) x42[i] = __ldg(&xp[i]);
            }
        }
    };
    auto step = [&](const Q & cur, const uint4 * x4, const uint4 * x42) {
        const uint32_t * xw = reinterpret_cast<const uint32_t *>(x4);
        const uint32_t * xw2 = reinterpret_cast<const uint32_t *>(x42);
        auto deq = [](uint32_t lv, uint32_t sel, uint32_t su) {
            return hmul2u(hadd2u(__byte_perm(lv, 0x64646464u, sel), 0xE480E480u), su);
        };
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            uint4 na = make_uint4(0, 0, 0, 0), nbk = make_uint4(0, 0, 0, 0);
            if constexpr (BITS == 3) {
                na = tq4k::nibbles3cb(cur.q[m][0][0], cur.q[m][0][1], cur.q[m][0][2]);
                nbk = tq4k::nibbles3cb(cur.q[m][1][0], cur.q[m][1][1], cur.q[m][1][2]);
            } else if constexpr (BITS != 21) {
                na = make_uint4(cur.q[m][0][0], cur.q[m][0][1], cur.q[m][0][2], cur.q[m][0][3]);
                nbk = make_uint4(cur.q[m][1][0], cur.q[m][1][1], cur.q[m][1][2], cur.q[m][1][3]);
            }
            const __half2 sa2 = __half2half2(cur.s[m][0]), sb2 = __half2half2(cur.s[m][1]);
            const uint32_t sa = *reinterpret_cast<const uint32_t *>(&sa2), sb = *reinterpret_cast<const uint32_t *>(&sb2);
            const uint32_t sela[4] = {na.x, na.y, na.z, na.w}, selb[4] = {nbk.x, nbk.y, nbk.z, nbk.w};
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const uint32_t fa = (u & 1) ? sela[u / 2] >> 16 : sela[u / 2], fb = (u & 1) ? selb[u / 2] >> 16 : selb[u / 2];
                uint32_t ua, ub;
                if constexpr (BITS == 21) {  // group u: 9-bit grid index (byte u of words 0-1, bit u of qh), 4 sign bits
                    const auto lvl = [&](int h) {
                        const uint32_t lo = ((u < 4 ? cur.q[m][h][0] : cur.q[m][h][1]) >> (8 * (u & 3))) & 0xFFu;
                        const uint32_t idx = lo | (((cur.qh[m][h] >> u) & 1u) << 8);
                        return tq4k::iq3_levels(g3[idx], (cur.q[m][h][2] >> (4 * u)) & 0xFu);
                    };
                    ua = lvl(0);
                    ub = lvl(1);
                } else if constexpr (BITS == 3) {
                    ua = __byte_perm(tq4k::TQ3_CB_LO, tq4k::TQ3_CB_HI, fa & 0x7777u);
                    ub = __byte_perm(tq4k::TQ3_CB_LO, tq4k::TQ3_CB_HI, fb & 0x7777u);
                } else if constexpr (BITS == 14 || BITS == 15) {
                    ua = tq4k::iq4_levels(fa);
                    ub = tq4k::iq4_levels(fb);
                } else {
                    ua = tq4k::expand(fa & 0xFFFFu) ^ 0x80808080u;
                    ub = tq4k::expand(fb & 0xFFFFu) ^ 0x80808080u;
                }
                const uint32_t d0 = deq(ua, 0x5140, sa), d1 = deq(ub, 0x5140, sb), d2 = deq(ua, 0x5342, sa),
                               d3 = deq(ub, 0x5342, sb);
                mma_f16(c[m], d0, d1, d2, d3, xw[2 * u], xw[2 * u + 1]);
                if constexpr (NCOL > 8) mma_f16(c[m] + 4, d0, d1, d2, d3, xw2[2 * u], xw2[2 * u + 1]);
            }
        }
        };
    if constexpr (PF == 2) {
        for (int b0 = warp * 4; b0 < nb; b0 += 64) {  // two steps: every load of both issued before either computes
            Q q0, q1;
            uint4 xa[4], xa2[4], xb[4], xb2[4];
            loadq(b0 + t, q0);
            loadq(b0 + 32 + t, q1);
            loadx(b0 + t, xa, xa2);
            loadx(b0 + 32 + t, xb, xb2);
            step(q0, xa, xa2);
            if (b0 + 32 < nb) step(q1, xb, xb2);
        }
    } else {
        Q nxt;
        uint4 nx4[4], nx42[4];
        if constexpr (PF == 1) loadq(warp * 4 + t, nxt);
        if constexpr (PFX) loadx(warp * 4 + t, nx4, nx42);
        for (int b0 = warp * 4; b0 < nb; b0 += 32) {
            const int b = b0 + t;
            Q cur;
            if constexpr (PF == 1) {
                cur = nxt;
                if (b0 + 32 < nb) loadq(b + 32, nxt);
            } else {
                loadq(b, cur);
            }
            uint4 x4[4], x42[4];
            if constexpr (PFX) {
#pragma unroll
                for (int i = 0; i < 4; ++i) x4[i] = nx4[i], x42[i] = nx42[i];
                if (b0 + 32 < nb) loadx(b + 32, nx4, nx42);
            } else {
                loadx(b, x4, x42);
            }
            step(cur, x4, x42);
        }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int i = 0; i < NACC; ++i) red[warp][lane][m * NACC + i] = c[m][i];
    __syncthreads();
    if (warp < MT) {
        const int m = warp;
        float v[NACC] = {};
        for (int w2 = 0; w2 < 8; ++w2)
#pragma unroll
            for (int i = 0; i < NACC; ++i) v[i] += red[w2][lane][m * NACC + i];
        auto put = [&](int n, int r, float v2) {
            if (n >= nc || r >= rows) return;
            if constexpr (std::is_same_v<OUT, float>) y[int64_t(n) * ldy + r] = v2;
            else y[int64_t(n) * ldy + r] = __float2bfloat16_rn(v2);
        };
        const int n0 = 2 * t, r = row0 + 16 * m + g;
#pragma unroll
        for (int h = 0; h < NACC / 4; ++h) {
            put(n0 + 8 * h, r, v[4 * h]), put(n0 + 1 + 8 * h, r, v[4 * h + 1]);
            put(n0 + 8 * h, r + 8, v[4 * h + 2]), put(n0 + 1 + 8 * h, r + 8, v[4 * h + 3]);
        }
    }
}

// one column count of tq4_launch_v (row tiles mt, prefetch pf, nw warps): its own function so the column counts of a
// (output type, width) can build in different files (TQ4_NCOL)
template <class OUT, int BITS, int NC>
void tq4_ncol(const uint8_t * w4, const __half * sc, const __half * xh, OUT * y, int rows, int k, int ncols, int mt, int pf,
              int nw, cudaStream_t s, int ldy) {
    auto go = [&](auto ncol_c, auto mt_c, auto pf_c) {
        constexpr int NCOL = decltype(ncol_c)::value, MT = decltype(mt_c)::value;
        constexpr int PF = decltype(pf_c)::value;
        if constexpr (NCOL <= 8 && BITS == 4) {
            if (ncols > 4) {  // 5-8 columns: the re-read activations stay in L1 (1-column decode keeps the default carveout)
                prefer_l1(reinterpret_cast<const void *>(tq4_matvec_k<NCOL, MT, OUT, PF, BITS, true>), 256);
                tq4_matvec_k<NCOL, MT, OUT, PF, BITS, true><<<(rows + 16 * MT - 1) / (16 * MT), 32 * nw, 0, s>>>(
                    w4, sc, xh, y, rows, k, ncols, ldy, nw);
                return;
            }
        }
        tq4_matvec_k<NCOL, MT, OUT, PF, BITS><<<(rows + 16 * MT - 1) / (16 * MT), 32 * nw, 0, s>>>(w4, sc, xh, y, rows, k, ncols,
                                                                                                ldy, nw);
    };
    auto by_mt_pf = [&](auto ncol_c) {
        constexpr int NCOL = decltype(ncol_c)::value;
        auto by_pf = [&](auto mt_c) {
            if (pf == 3) go(ncol_c, mt_c, std::integral_constant<int, 3>{});
            else if (pf == 2) go(ncol_c, mt_c, std::integral_constant<int, 2>{});
            else if (pf == 1) go(ncol_c, mt_c, std::integral_constant<int, 1>{});
            else go(ncol_c, mt_c, std::integral_constant<int, 0>{});
        };
        if (mt == 1) {
            by_pf(std::integral_constant<int, 1>{});
            return;
        }
        if constexpr (NCOL <= 8) {
            if (mt == 4) {
                by_pf(std::integral_constant<int, 4>{});
                return;
            }
        }
        by_pf(std::integral_constant<int, 2>{});
    };
    by_mt_pf(std::integral_constant<int, NC>{});
}

template <class OUT, int BITS = 4>
static void tq4_launch_v(const uint8_t * w4, const __half * sc, const __half * xh, OUT * y, int rows, int k, int ncols,
                         int v, cudaStream_t s, int ldy = 0) {
    if (ldy == 0) ldy = rows;
    if (k % 128) throw std::invalid_argument("tq4_matvec: k must be a multiple of 128");
    if (ncols < 1 || ncols > 32) throw std::invalid_argument("tq4_matvec: 1..32 columns");
    if (!tqllm::has_mma_m16n8()) {  // Volta: SIMT dp4a kernel (volta_gemv.hpp)
        volta::tq_gemv(BITS, w4, sc, xh, y, rows, k, ncols, s, ldy);
        return;
    }
    int mt = v >= 6 ? (v % 2 == 0 ? 2 : 1) : v / 2 == 1 ? 1 : v / 2 == 2 ? 4 : 2;
    const int pf = BITS != 4 ? 0 : v >= 8 ? 3 : v >= 6 ? 2 : v % 2;  // TQ3 has its own block-per-lane load pipeline
    int nw = 8;  // TQ4: 8 warps split the 32-weight segments
    if constexpr (BITS == 3) {  // warps (4..8) that leave the fewest idle lanes on the last 128-weight block step
        const int nb4 = k / 128;
        double best = -1;
        for (int w = 8; w >= 4; --w) {
            const int lanes = 4 * w, steps = (nb4 + lanes - 1) / lanes;
            const double u = double(nb4) / (double(lanes) * steps);
            if (u > best + 1e-9) best = u, nw = w;
        }
    }
    // the 16-row split-K kernel (tq3b_matvec_h_k) for <= 16 columns; prefetch mode 0 / 1 / 2 (see the kernel), 16 x mtn
    // rows per block; variants 20 / 21 / 22 force it with that mode, 23-25 the same with 2 row tiles, 26-28 with 4 (benches)
    auto launch_new = [&](int pfm, int mtn = 1) {
        const uint32_t * w = reinterpret_cast<const uint32_t *>(w4);
        const int grid = (rows + 16 * mtn - 1) / (16 * mtn);
        auto go3 = [&](auto ncol_c, auto pf_c) {
            constexpr int NC = decltype(ncol_c)::value, P = decltype(pf_c)::value;
            if (mtn == 4) tq3b_matvec_h_k<NC, OUT, P, 4, false, BITS><<<grid, 256, 0, s>>>(w, sc, xh, y, rows, k, ncols, ldy);
            else if (mtn == 2) tq3b_matvec_h_k<NC, OUT, P, 2, false, BITS><<<grid, 256, 0, s>>>(w, sc, xh, y, rows, k, ncols, ldy);
            else tq3b_matvec_h_k<NC, OUT, P, 1, false, BITS><<<grid, 256, 0, s>>>(w, sc, xh, y, rows, k, ncols, ldy);
        };
        auto by_pf = [&](auto ncol_c) {
            if (pfm == 2) go3(ncol_c, std::integral_constant<int, 2>{});
            else if (pfm == 1) go3(ncol_c, std::integral_constant<int, 1>{});
            else go3(ncol_c, std::integral_constant<int, 0>{});
        };
        if (ncols <= 8) by_pf(std::integral_constant<int, 8>{});
        else by_pf(std::integral_constant<int, 16>{});
    };
    if (v >= 20 && v <= 28 && ncols <= 16) {
        launch_new((v - 20) % 3, v >= 26 ? 4 : v >= 23 ? 2 : 1);
        return;
    }
    if (v == 0) {  // default: the rule table (src/formats/weight/matvec_rules.hpp)
        const auto pick = mvr::choose(BITS, rows, k, ncols);
        if (pick.kern == mvr::Kern::Split16) {
            launch_new(pick.pf, pick.mt);
            return;
        }
    }
    if constexpr (BITS == 3) {
        if (v == 1) v = 0;  // variant 1: the previous kernel's default configuration
        mt = v >= 6 ? (v % 2 == 0 ? 2 : 1) : v / 2 == 1 ? 1 : v / 2 == 2 ? 4 : 2;
    }
    if (mt == 4 && ncols > 8) mt = 2;
    switch (ncols) {
        case 1: tq4_ncol<OUT, BITS, 1>(w4, sc, xh, y, rows, k, ncols, mt, pf, nw, s, ldy); break;
        case 2: tq4_ncol<OUT, BITS, 2>(w4, sc, xh, y, rows, k, ncols, mt, pf, nw, s, ldy); break;
        case 3: tq4_ncol<OUT, BITS, 3>(w4, sc, xh, y, rows, k, ncols, mt, pf, nw, s, ldy); break;
        case 4: tq4_ncol<OUT, BITS, 4>(w4, sc, xh, y, rows, k, ncols, mt, pf, nw, s, ldy); break;
        case 5: tq4_ncol<OUT, BITS, 5>(w4, sc, xh, y, rows, k, ncols, mt, pf, nw, s, ldy); break;
        case 6: tq4_ncol<OUT, BITS, 6>(w4, sc, xh, y, rows, k, ncols, mt, pf, nw, s, ldy); break;
        case 7: tq4_ncol<OUT, BITS, 7>(w4, sc, xh, y, rows, k, ncols, mt, pf, nw, s, ldy); break;
        case 8: tq4_ncol<OUT, BITS, 8>(w4, sc, xh, y, rows, k, ncols, mt, pf, nw, s, ldy); break;
        default:
            if (ncols <= 16) tq4_ncol<OUT, BITS, 16>(w4, sc, xh, y, rows, k, ncols, mt, pf, nw, s, ldy);
            else if (ncols <= 24) tq4_ncol<OUT, BITS, 24>(w4, sc, xh, y, rows, k, ncols, mt, pf, nw, s, ldy);
            else tq4_ncol<OUT, BITS, 32>(w4, sc, xh, y, rows, k, ncols, mt, pf, nw, s, ldy);
    }
}

template <class OUT>
static void tq4_launch(const uint8_t * w4, const __half * sc, const __half * xh, OUT * y, int rows, int k, int ncols,
                       cudaStream_t s, int ldy = 0) {
    tq4_launch_v(w4, sc, xh, y, rows, k, ncols, 0, s, ldy);
}
// explicit (X empty) or extern (X = extern) instantiation of one column count
#define TQ4_NCOL(X, OUT, BITS, N) X template void tq4_ncol<OUT, BITS, N>(const uint8_t *, const __half *, const __half *, OUT *, int, \
                                                                     int, int, int, int, int, cudaStream_t, int)
#define TQ4_NCOL_HIGH(X, OUT, BITS) TQ4_NCOL(X, OUT, BITS, 5); TQ4_NCOL(X, OUT, BITS, 6); TQ4_NCOL(X, OUT, BITS, 7); \
    TQ4_NCOL(X, OUT, BITS, 8); TQ4_NCOL(X, OUT, BITS, 16); TQ4_NCOL(X, OUT, BITS, 24); TQ4_NCOL(X, OUT, BITS, 32)
}  // namespace tqllm_cuda
