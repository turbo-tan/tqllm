#pragma once
// codec_mul1.cuh: the ONE place that knows how mul1 trellis words become weights.
//
// A PAW X3 tile is 16x16 weights packed as `8*KH` uint16 (KH = 2*K, so K 1/1.5/2/2.5/3/3.5/4/5/6 ->
// KH 2..12). A lane decodes 8 consecutive weights into 4 half2; 32 lanes cover one tile. Weights
// come from the exllamav3 mul1 ("3-inst") scalar codebook: idx -> fma(uint16(idx*0x83DCD12D),
// 1/147.7, -10.39). The window extraction is ported verbatim (source line comments kept) from
// llama-paw-k25 ggml/src/ggml-cuda/paw-x3.cu (= exllamav3 exl3_dq.cuh); K5/K6 have no paw-x3
// version and come straight from exl3_dq.cuh dq_dispatch / dq4.
//
// The gemv/reconstruct skeletons are templated on a Codec like this one and never name mul1 or K,
// so a new codec is a new codec_<name>.cuh plus one row in the host codec table.
#include "ptx.cuh"
#include <cuda_fp16.h>

namespace tqllm {
namespace x3 {

// Decode two mul1 codebook entries from precomputed products x0 = idx0 * 0x83DCD12D,
// x1 = idx1 * 0x83DCD12D (paw-x3.cu decode_mul1_product_2).
__device__ __forceinline__ half2 mul1_decode_2(uint32_t x0, uint32_t x1) {
    const uint32_t acc = 0x6400u;
    uint32_t sum0 = __dp4a(x0, 0x01010101u, acc);
    uint32_t sum1 = __dp4a(x1, 0x01010101u, acc);
    half2 k_inv_h2 = __half2half2(__ushort_as_half(0x1eee));   //  0.00677 = 1/147.7
    half2 k_bias_h2 = __half2half2(__ushort_as_half(0xc931));  // -10.39
    return __hfma2(__halves2half2(__ushort_as_half((uint16_t) sum0), __ushort_as_half((uint16_t) sum1)),
                   k_inv_h2, k_bias_h2);
}

__host__ __device__ constexpr bool mul1_frac(int KH) { return (KH & 1) != 0; }          // 1.5, 2.5, 3.5
__host__ __device__ constexpr int  mul1_ka(int KH)   { return (KH - 1) / 2; }            // 1, 2, 3
__host__ __device__ constexpr int  mul1_bits(int KH) { return (KH & 1) ? 5 * KH : KH / 2; }  // 1..6, 8 / 15,25,35

// Four consecutive windows whose last one ends at ring bit e (exclusive); they end at
// e - P - KA - 1, e - P, e - KA - 1 and e. Ported from paw-x3.cu ext4_frac.
template <int KA>
__device__ __forceinline__ void ext4_frac(const uint32_t* ptr, int e, uint32_t& x0, uint32_t& x1, uint32_t& x2, uint32_t& x3) {
    constexpr int P = 2 * KA + 1;
    constexpr int NW = 8 * KA + 4;
    const int i2 = (e - 1) >> 5;
    const int i1 = i2 == 0 ? NW - 1 : i2 - 1;
    const uint64_t v = ((uint64_t) ptr[i1] << 32) | (uint64_t) ptr[i2];
    const int s = ((i2 + 1) << 5) - e;
    x3 = (uint32_t) (v >> s) & 0xffff;
    x2 = (uint32_t) (v >> (s + KA + 1)) & 0xffff;
    x1 = (uint32_t) (v >> (s + P)) & 0xffff;
    x0 = (uint32_t) (v >> (s + P + KA + 1)) & 0xffff;
}

// Windows t0 .. t0 + 7 (t0 = 8 * lane) are four pairs; they end at 4 * P * lane + 2 * P and + 4 * P.
template <int KA>
__device__ __forceinline__ void ext8w_frac(const uint32_t* ptr, int t0, uint32_t (&w)[8]) {
    constexpr int P = 2 * KA + 1;
    const int e = (t0 >> 3) * (4 * P);
    ext4_frac<KA>(ptr, e + 2 * P, w[0], w[1], w[2], w[3]);
    ext4_frac<KA>(ptr, e + 4 * P, w[4], w[5], w[6], w[7]);
}

template <int bits>
__device__ __forceinline__ int wrap_idx(int i) {
    constexpr int words = bits * 256 / 32;
    return i >= words ? i - words : i;
}

// Four consecutive windows (t_offset .. t_offset + 3) as one 64-bit pair: exl3_dq.cuh dq4. Eight
// 5/6/8-bit windows do not fit one pair, so those rates decode as two dq4 groups (dq_dispatch does the same).
template <int bits>
__device__ __forceinline__ void mul1_dq4(const uint32_t* ptr, int t_offset, uint32_t* w /*4*/) {
    constexpr int words = bits * 256 / 32;
    const int b0 = (t_offset + 257) * bits - 16;   // start of first word
    const int b2 = b0 + 3 * bits + 16;             // end of last word
    const int i0 = b0 / 32, i2 = (b2 - 1) / 32;
    const int s2 = (i2 + 1) * 32 - b2;
    const uint32_t a = ptr[uint32_t(i0) % uint32_t(words)];
    const uint32_t b = ptr[uint32_t(i2) % uint32_t(words)];
    w[3] = fshift(b, a, s2)            & 0xffff;
    w[2] = fshift(b, a, s2 + bits)     & 0xffff;
    w[1] = fshift(b, a, s2 + bits * 2) & 0xffff;
    w[0] = fshift(b, a, s2 + bits * 3) & 0xffff;
}

// Word `idx` (< 2*S) of a tile a warp holds as two loads: lo = words 0..S-1, hi = words S..2S-1.
// Both shuffles run (a divergent __shfl_sync is undefined), the select picks the right one.
__device__ __forceinline__ uint32_t pick_word(uint32_t lo, uint32_t hi, int idx, int S) {
    const uint32_t full = 0xffffffffu;
    const uint32_t a = __shfl_sync(full, lo, uint32_t(idx) & 31u);
    const uint32_t b = __shfl_sync(full, hi, uint32_t(idx - S) & 31u);
    return idx < S ? a : b;
}

// Word `idx` (< `words`) of tile t when the slice was fetched PACKED, i.e. as full-warp loads: the slice's
// word u32words*t + idx sits in register (u32words*t + idx) / 32 at lane (u32words*t + idx) % 32. `base` and
// `off` are the quotient and remainder of u32words*t (both compile-time: t is an unrolled constant), so the
// register is base or base + 1. Both shuffles run and the select picks one; `words` bounds idx, which is what
// says whether base + 1 is a register that exists.
__device__ __forceinline__ uint32_t pick_packed(const uint32_t* bw, int base, int off, int words, int idx) {
    const uint32_t full = 0xffffffffu;
    const int w = idx + off;
    const uint32_t a = __shfl_sync(full, bw[base], uint32_t(w) & 31u);
    const uint32_t b = __shfl_sync(full, bw[off + words - 1 >= 32 ? base + 1 : base], uint32_t(w) & 31u);
    return w < 32 ? a : b;
}

// Extract the 8 window values (t_offset .. t_offset + 7) as uint16 each. One branch per K, ported
// from paw-x3.cu dq8 / dq8_aligned_{1,2,4}bits / dq8_frac.
template <int KH>
__device__ __forceinline__ void mul1_extract8(const uint32_t* ptr, int t_offset, uint32_t (&w)[8]) {
    constexpr int bits = mul1_bits(KH);
    if constexpr (mul1_frac(KH)) {
        ext8w_frac<mul1_ka(KH)>(ptr, t_offset, w);
    } else if constexpr (bits == 5 || bits == 6 || bits == 8) {   // exl3_dq.cuh dq_dispatch
        mul1_dq4<bits>(ptr, t_offset, w);
        mul1_dq4<bits>(ptr, t_offset + 4, w + 4);
    } else if constexpr (bits == 1) {
        const uint32_t i1 = uint32_t(t_offset) >> 5;
        const uint32_t i0 = (i1 + 7) & 7;
        const uint32_t a = ptr[i0];
        uint32_t b = ptr[i1];
        b = fshift(b, a, ((~t_offset) & 24));
        w[7] = b & 0xffff;
        BFE16_IMM(w[6], b, 1); BFE16_IMM(w[5], b, 2); BFE16_IMM(w[4], b, 3);
        BFE16_IMM(w[3], b, 4); BFE16_IMM(w[2], b, 5); BFE16_IMM(w[1], b, 6); BFE16_IMM(w[0], b, 7);
    } else if constexpr (bits == 2) {
        const uint32_t i1 = uint32_t(t_offset) >> 4;
        const uint32_t i0 = (i1 + 15) & 15;
        const uint32_t a = ptr[i0];
        uint32_t b = ptr[i1];
        b = fshift(b, a, ((~t_offset) & 8) << 1);
        w[7] = b & 0xffff;
        BFE16_IMM(w[6], b, 2); BFE16_IMM(w[5], b, 4); BFE16_IMM(w[4], b, 6);
        BFE16_IMM(w[3], b, 8); BFE16_IMM(w[2], b, 10); BFE16_IMM(w[1], b, 12); BFE16_IMM(w[0], b, 14);
    } else if constexpr (bits == 4) {
        const uint32_t i1 = uint32_t(t_offset) >> 3;
        const uint32_t i0 = (i1 + 31) & 31;
        const uint32_t a = ptr[i0];
        const uint32_t b = ptr[i1];
        uint32_t s;
        FSHF_IMM(s, b, a, 20);
        w[7] = b & 0xffff;
        BFE16_IMM(w[6], b, 4); BFE16_IMM(w[5], b, 8); BFE16_IMM(w[4], b, 12); BFE16_IMM(w[3], b, 16);
        w[2] = s & 0xffff;
        BFE16_IMM(w[1], s, 4); BFE16_IMM(w[0], s, 8);
    } else {  // bits == 3 (generic, align 4)
        const int b1 = (t_offset + 257) * bits;
        const int b0 = b1 - 16;
        const int b2 = b1 + bits * 7;
        const int i0r = b0 / 32, i2r = (b2 - 1) / 32;   // raw indices: s2 uses these, ptr uses the wrapped ones
        const int s2 = (i2r + 1) * 32 - b2;
        const uint32_t a = ptr[uint32_t(i0r) % uint32_t(bits * 256 / 32)];
        const uint32_t b = ptr[uint32_t(i2r) % uint32_t(bits * 256 / 32)];
        w[7] = fshift(b, a, s2);
        w[6] = w[7] >> bits;
        w[5] = w[6] >> bits;
        w[4] = w[5] >> bits;
        w[3] = fshift(b, a, s2 + bits * 4);
        w[2] = w[3] >> bits;
        w[1] = w[2] >> bits;
        w[0] = w[1] >> bits;
        w[0] &= 0xffff; w[1] &= 0xffff; w[2] &= 0xffff; w[3] &= 0xffff;
        w[4] &= 0xffff; w[5] &= 0xffff; w[6] &= 0xffff; w[7] &= 0xffff;
    }
}

// Decode 8 windows (w0..w7) into 4 half2 (f0[0],f0[1],f1[0],f1[1]) via the mul1 codebook.
__device__ __forceinline__ void mul1_decode8(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                                             uint32_t w4, uint32_t w5, uint32_t w6, uint32_t w7,
                                             FragB& f0, FragB& f1) {
    f0[0] = mul1_decode_2(w0 * 0x83DCD12Du, w1 * 0x83DCD12Du);
    f0[1] = mul1_decode_2(w2 * 0x83DCD12Du, w3 * 0x83DCD12Du);
    f1[0] = mul1_decode_2(w4 * 0x83DCD12Du, w5 * 0x83DCD12Du);
    f1[1] = mul1_decode_2(w6 * 0x83DCD12Du, w7 * 0x83DCD12Du);
}

// The mul1 codec. K = KH/2 (KH in {2,3,...,12} and 16); `words` and `lanes` are what the skeletons need.
template <int KH>
struct Mul1Codec {
    static_assert((KH >= 2 && KH <= 12) || KH == 16, "mul1 K must be in {1,1.5,2,2.5,3,3.5,4,4.5,5,5.5,6,8}");
    static constexpr int words = 8 * KH;   // uint16 per 16x16 tile
    static constexpr int lanes = 32;       // 8-weight groups per tile

    __device__ static void decode(const uint16_t* tile, int lane, half2 (&w)[4]) {
        uint32_t x[8];
        mul1_extract8<KH>(reinterpret_cast<const uint32_t*>(tile), lane * 8, x);
        w[0] = mul1_decode_2(x[0] * 0x83DCD12Du, x[1] * 0x83DCD12Du);
        w[1] = mul1_decode_2(x[2] * 0x83DCD12Du, x[3] * 0x83DCD12Du);
        w[2] = mul1_decode_2(x[4] * 0x83DCD12Du, x[5] * 0x83DCD12Du);
        w[3] = mul1_decode_2(x[6] * 0x83DCD12Du, x[7] * 0x83DCD12Du);
    }

    // ---- register path (gemv_x3v) ----
    static constexpr bool is_mixed = false;
    static constexpr int  bits     = mul1_bits(KH);   // 1..6, 8 or 15/25/35
    static constexpr bool frac     = mul1_frac(KH);
    static constexpr int  ka       = mul1_ka(KH);
    static constexpr int  u32words = words / 2;                       // uint32 per 16x16 tile
    // 5/6/8 bpw: one tile is more than a warp of words, so it arrives as two half-tile loads.
    static constexpr int  half_words = u32words / 2;
    static constexpr int  ld_stride = frac ? u32words : (bits == 3 ? 24 : (bits >= 5 ? half_words : 32));
    static constexpr int  ld_lanes  = ld_stride;
    static constexpr bool supports_gemv_x3v = (bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8 || frac);

    // A warp load is 32 lanes x 4 B. One tile at a time (ld_stride lanes) leaves 12 lanes idle at K5 (80 B per
    // warp instruction) and 8 at K3 / K6 (96 B), and the dense passes pay it: the K5 item's pattern reads
    // 211-212 GB/s against 222 for the same words as full-warp loads (dense44, .44). When WNT tiles' words are a
    // whole number of warp loads the slice is fetched PACKED - full-width, WNT * u32words / 32 loads - and the
    // decode picks each word by its index in the slice (pick_packed). Same words, same order, only which lane
    // holds which moves, so every column's terms and their order are unchanged.
    static __host__ __device__ constexpr bool packed_wnt(int WNT) {
        return !frac && (bits == 3 || bits >= 5) && (WNT * u32words) % 32 == 0;
    }
    // Partial-tail packed loading: when WNT * u32words > 32 and not divisible by 32 (frac with WNT=4),
    // fetch ceil(WNT * u32words / 32) coalesced warp loads and use pick_packed instead of WNT small loads.
    static __host__ __device__ constexpr bool packed_ceil_wnt(int WNT) {
        return packed_wnt(WNT) || (frac && WNT > 1 && WNT * u32words > 32);
    }
    static __host__ __device__ constexpr int ld_stride_wnt(int WNT) { return packed_wnt(WNT) ? 32 : ld_stride; }
    static __host__ __device__ constexpr int ld_lanes_wnt(int WNT)  { return packed_wnt(WNT) ? 32 : ld_lanes; }
    static __host__ __device__ constexpr int loads(int WNT) { return WNT * u32words / ld_stride_wnt(WNT); }
    static __host__ __device__ constexpr int ld_stride_ceil(int WNT) { return packed_ceil_wnt(WNT) ? 32 : ld_stride; }
    static __host__ __device__ constexpr int ld_lanes_load(int WNT, int l) {
        if (!packed_ceil_wnt(WNT)) return ld_lanes;
        const int rem = WNT * u32words - l * 32;
        return rem >= 32 ? 32 : rem;
    }
    static __host__ __device__ constexpr int loads_ceil(int WNT) {
        return packed_ceil_wnt(WNT) ? (WNT * u32words + 31) / 32 : (WNT * u32words / ld_stride);
    }

    // ---- sq path (int8 dp4a): windows x codebook magic, then dp4a against int8 activations ----
    static constexpr bool supports_sq = true;
    static __host__ __device__ constexpr int row_u32(int size_n) {
        return frac ? size_n / 16 * (words / 2) : size_n * bits / 2;
    }
    __device__ static void sq_windows(const uint32_t* ptr, int t0, uint32_t (&w)[8]) {
        mul1_extract8<KH>(ptr, t0, w);
        #pragma unroll
        for (int i = 0; i < 8; ++i) w[i] *= 0x83DCD12Du;
    }

    // Register path with the lane-constant window positions computed once per kernel instead of per
    // tile (TRUSS ~/trellis-kernel src/kernels/trellis/codec_mul1.cuh Mul1Frac). For ka <= 3, g=1's
    // low word is always g=0's low or high word (3 shuffles/tile instead of 4) and fits in 1 uint32.
    struct Lane {
        uint32_t meta;
        static __device__ __forceinline__ uint32_t pack_meta(int lane_) {
            if constexpr (frac) {
                static_assert(ka <= 3 && u32words <= 32, "frac 3-word reuse assumes ka <= 3");
                constexpr int P = 2 * ka + 1;
                const int e0 = lane_ * (4 * P) + 2 * P;
                const int e1 = e0 + 2 * P;
                const int i2_0 = (e0 - 1) >> 5;
                const int i1_0 = i2_0 == 0 ? u32words - 1 : i2_0 - 1;
                const int sh0 = ((i2_0 + 1) << 5) - e0;
                const int i2_1 = (e1 - 1) >> 5;
                const int sh1 = ((i2_1 + 1) << 5) - e1;
                const uint32_t same = (i2_1 == i2_0) ? 1u : 0u;
                return uint32_t(i1_0) | (uint32_t(i2_0) << 5) | (uint32_t(i2_1) << 10) |
                       (same << 15) | (uint32_t(sh0) << 16) | (uint32_t(sh1) << 21);
            }
            return uint32_t(lane_);
        }
        __device__ explicit Lane(int lane_, int = 0) : meta(pack_meta(lane_)) {}
        template <bool PACKED>
        static __device__ __forceinline__ void tile_meta(const uint32_t* bw, int t, uint32_t meta, FragB& f0,
                                                         FragB& f1) {
            if constexpr (frac) {
                constexpr int P = 2 * ka + 1;
                const int src0 = int(meta & 31u);
                const int src1 = int((meta >> 5) & 31u);
                const int src2 = int((meta >> 10) & 31u);
                const bool same = ((meta >> 15) & 1u) != 0u;
                const int sh0 = int((meta >> 16) & 31u);
                const int sh1 = int((meta >> 21) & 31u);
                const int base = PACKED ? (u32words * t) >> 5 : 0;
                const int off  = PACKED ? (u32words * t) & 31 : 0;
                auto fetch = [&](int idx) -> uint32_t {
                    return PACKED ? pick_packed(bw, base, off, u32words, idx)
                                  : __shfl_sync(0xffffffffu, bw[t], idx);
                };
                const uint32_t r0 = fetch(src0);
                const uint32_t r1 = fetch(src1);
                const uint32_t r2 = fetch(src2);
                const uint32_t v0 = __funnelshift_r(r1, r0, sh0);
                const uint32_t v1 = __funnelshift_r(r2, same ? r0 : r1, sh1);
                uint32_t w[8];
                w[3] = v0 & 0xffff;
                w[2] = (v0 >> (ka + 1)) & 0xffff;
                w[1] = (v0 >> P) & 0xffff;
                w[0] = (v0 >> (P + ka + 1)) & 0xffff;
                w[7] = v1 & 0xffff;
                w[6] = (v1 >> (ka + 1)) & 0xffff;
                w[5] = (v1 >> P) & 0xffff;
                w[4] = (v1 >> (P + ka + 1)) & 0xffff;
                mul1_decode8(w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], f0, f1);
            } else {
                regs_decode<PACKED>(bw, t, int(meta), f0, f1);
            }
        }
        template <bool PACKED>
        __device__ __forceinline__ void tile(const uint32_t* bw, int t, FragB& f0, FragB& f1) const {
            tile_meta<PACKED>(bw, t, meta, f0, f1);
        }
    };

    // 8 weights of tile `t` for `lane`, from the warp's loaded words bw (x3v_dq8_regs_* ported).
    // PACKED says how bw was loaded: one tile per ld_stride lanes (load 2t / 2t+1 hold tile t's two halves,
    // lane = word index) or the whole slice as full-warp loads (load l holds slice words 32l..32l+31).
    template <bool PACKED>
    __device__ static void regs_decode(const uint32_t* bw, int t, int lane, FragB& f0, FragB& f1) {
        const uint32_t full = 0xffffffffu;
        if constexpr (bits == 4) {
            const uint32_t b = bw[t];
            const uint32_t a = __shfl_sync(full, b, (lane + 31) & 31);
            uint32_t s, w0, w1, w2, w3, w4, w5, w6, w7;
            FSHF_IMM(s, b, a, 20);
            w7 = b & 0xffff;
            BFE16_IMM(w6, b, 4); BFE16_IMM(w5, b, 8); BFE16_IMM(w4, b, 12); BFE16_IMM(w3, b, 16);
            w2 = s & 0xffff; BFE16_IMM(w1, s, 4); BFE16_IMM(w0, s, 8);
            mul1_decode8(w0, w1, w2, w3, w4, w5, w6, w7, f0, f1);
        } else if constexpr (bits == 1) {  // four tiles per warp load
            const uint32_t w = bw[t >> 2];
            const int base = (t & 3) << 3;
            const int i1 = lane >> 2;
            const uint32_t bwv = __shfl_sync(full, w, base + i1);
            const uint32_t awv = __shfl_sync(full, w, base + ((i1 + 7) & 7));
            const uint32_t b = fshift(bwv, awv, (~uint32_t(lane << 3)) & 24);
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
            w7 = b & 0xffff;
            BFE16_IMM(w6, b, 1); BFE16_IMM(w5, b, 2); BFE16_IMM(w4, b, 3);
            BFE16_IMM(w3, b, 4); BFE16_IMM(w2, b, 5); BFE16_IMM(w1, b, 6); BFE16_IMM(w0, b, 7);
            mul1_decode8(w0, w1, w2, w3, w4, w5, w6, w7, f0, f1);
        } else if constexpr (bits == 2) {
            const uint32_t w = bw[t >> 1];
            const int base = (t & 1) << 4;
            const int i1 = lane >> 1;
            const uint32_t bwv = __shfl_sync(full, w, base + i1);
            const uint32_t awv = __shfl_sync(full, w, base + ((i1 + 15) & 15));
            const uint32_t b = fshift(bwv, awv, ((~uint32_t(lane << 3)) & 8) << 1);
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
            w7 = b & 0xffff;
            BFE16_IMM(w6, b, 2); BFE16_IMM(w5, b, 4); BFE16_IMM(w4, b, 6);
            BFE16_IMM(w3, b, 8); BFE16_IMM(w2, b, 10); BFE16_IMM(w1, b, 12); BFE16_IMM(w0, b, 14);
            mul1_decode8(w0, w1, w2, w3, w4, w5, w6, w7, f0, f1);
        } else if constexpr (bits == 5 || bits == 6 || bits == 8) {
            // exl3_dq.cuh dq_dispatch: two dq4 groups over a <=58-bit span (at most 3 consecutive uint32 words).
            // Since b0(g=1) = b0(g=0) + 4*bits < b2(g=0) - 1, g=1's low word is always g=0's low or high word,
            // saving one word fetch (two warp shuffles) per tile with identical extracted windows.
            constexpr int S = half_words;
            constexpr int RW = 2 * S;                 // uint32 words per tile (40, 48 or 64)
            const int base = PACKED ? RW * t / 32 : 0, off = PACKED ? RW * t % 32 : 0;
            const int b0_0 = ((lane << 3) + 257) * bits - 16;
            const int b2_0 = b0_0 + 3 * bits + 16;
            const int b0_1 = b0_0 + 4 * bits;
            const int b2_1 = b0_1 + 3 * bits + 16;
            const int r0_0 = b0_0 >> 5;
            const int r2_0 = (b2_0 - 1) >> 5;
            const int r0_1 = b0_1 >> 5;
            const int r2_1 = (b2_1 - 1) >> 5;
            auto get_w = [&](int r) -> uint32_t {
                const int idx = wrap_idx<bits>(r);
                return PACKED ? pick_packed(bw, base, off, RW, idx)
                              : pick_word(bw[2 * t], bw[2 * t + 1], idx, S);
            };
            const uint32_t v0 = get_w(r0_0);
            const uint32_t v1 = get_w(r2_0);
            const uint32_t v2 = get_w(r2_1);
            const int s0 = ((r2_0 + 1) << 5) - b2_0;
            const int s1 = ((r2_1 + 1) << 5) - b2_1;
            const uint32_t g1a = (r0_1 == r0_0) ? v0 : v1;
            const uint32_t w3 = fshift(v1, v0, s0)            & 0xffff;
            const uint32_t w2 = fshift(v1, v0, s0 + bits)     & 0xffff;
            const uint32_t w1 = fshift(v1, v0, s0 + bits * 2) & 0xffff;
            const uint32_t w0 = fshift(v1, v0, s0 + bits * 3) & 0xffff;
            const uint32_t w7 = fshift(v2, g1a, s1)            & 0xffff;
            const uint32_t w6 = fshift(v2, g1a, s1 + bits)     & 0xffff;
            const uint32_t w5 = fshift(v2, g1a, s1 + bits * 2) & 0xffff;
            const uint32_t w4 = fshift(v2, g1a, s1 + bits * 3) & 0xffff;
            mul1_decode8(w0, w1, w2, w3, w4, w5, w6, w7, f0, f1);
        } else if constexpr (frac) {
            constexpr int P = 2 * ka + 1;
            uint32_t w[8];
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                const int e = lane * (4 * P) + (g + 1) * (2 * P);
                const int i2 = (e - 1) >> 5;
                const uint32_t awv = __shfl_sync(full, bw[t], i2 == 0 ? u32words - 1 : i2 - 1);
                const uint32_t bwv = __shfl_sync(full, bw[t], i2);
                const uint32_t v = __funnelshift_r(bwv, awv, ((i2 + 1) << 5) - e);
                w[4 * g + 3] = v & 0xffff;
                w[4 * g + 2] = (v >> (ka + 1)) & 0xffff;
                w[4 * g + 1] = (v >> P) & 0xffff;
                w[4 * g + 0] = (v >> (P + ka + 1)) & 0xffff;
            }
            mul1_decode8(w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], f0, f1);
        } else {  // bits == 3
            const int t_offset = lane << 3;
            const int b1 = (t_offset + 257) * 3;
            const int b2 = b1 + 21;
            const int i0 = (b1 - 16) / 32;
            const int i2 = (b2 - 1) / 32;
            const int x_s2 = (i2 + 1) * 32 - b2;
            const int base = PACKED ? 24 * t / 32 : 0, off = PACKED ? 24 * t % 32 : 0;
            const uint32_t awv = PACKED ? pick_packed(bw, base, off, 24, i0 % 24)
                                        : __shfl_sync(full, bw[t], i0 % 24);
            const uint32_t bwv = PACKED ? pick_packed(bw, base, off, 24, i2 % 24)
                                        : __shfl_sync(full, bw[t], i2 % 24);
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
            w7 = fshift(bwv, awv, x_s2); w6 = w7 >> 3; w5 = w6 >> 3; w4 = w5 >> 3;
            w3 = fshift(bwv, awv, x_s2 + 12); w2 = w3 >> 3; w1 = w2 >> 3; w0 = w1 >> 3;
            mul1_decode8(w0 & 0xffff, w1 & 0xffff, w2 & 0xffff, w3 & 0xffff,
                         w4 & 0xffff, w5 & 0xffff, w6 & 0xffff, w7 & 0xffff, f0, f1);
        }
    }
};

// Mixed-codec tag for pmoe lists (KH = 2..8): xw_pmoe_item / xw_pmoe_reg_kloop dispatch per part via P.out_off.
struct Mul1MixCodec {
    static constexpr bool is_mixed = true;
    static constexpr int  u32words = 32;  // upper bound across KH <= 8

    // Single-tile (WNT = 1, PACKED = false) lane decoder for pmoe_wide.cuh: hoists frac meta once per part
    // and switches only on tile decode so the K-loop is not duplicated 7x in SASS.
    struct Lane {
        uint32_t meta;
        int words;
        __device__ __forceinline__ Lane(int lane_, int words_) : meta(uint32_t(lane_)), words(words_) {
            switch (words_) {
                case 24: meta = Mul1Codec<3>::Lane::pack_meta(lane_); break;
                case 40: meta = Mul1Codec<5>::Lane::pack_meta(lane_); break;
                case 56: meta = Mul1Codec<7>::Lane::pack_meta(lane_); break;
                default: break;
            }
        }
        template <bool PACKED>
        __device__ __forceinline__ void tile(const uint32_t* bw, int t, FragB& f0, FragB& f1) const {
            static_assert(!PACKED, "Mul1MixCodec::Lane::tile expects WNT = 1 (PACKED = false)");
            switch (words) {
                case 16: Mul1Codec<2>::regs_decode<false>(bw, t, int(meta), f0, f1); break;
                case 24: Mul1Codec<3>::Lane::template tile_meta<false>(bw, t, meta, f0, f1); break;
                case 32: Mul1Codec<4>::regs_decode<false>(bw, t, int(meta), f0, f1); break;
                case 40: Mul1Codec<5>::Lane::template tile_meta<false>(bw, t, meta, f0, f1); break;
                case 48: Mul1Codec<6>::regs_decode<false>(bw, t, int(meta), f0, f1); break;
                case 56: Mul1Codec<7>::Lane::template tile_meta<false>(bw, t, meta, f0, f1); break;
                case 64: Mul1Codec<8>::regs_decode<false>(bw, t, int(meta), f0, f1); break;
                default: {
                    const half2 hzero = __half2half2(__ushort_as_half(0));
                    f0[0] = f0[1] = f1[0] = f1[1] = hzero;
                    break;
                }
            }
        }
    };
};

}  // namespace x3
}  // namespace tqllm
