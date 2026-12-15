// GGUF block formats, read as stored (no repacking). FMT is the ggml type id: 0 F32, 8 Q8_0, 12 Q4_K, 13 Q5_K, 14 Q6_K
// (15 / 16: Q6_K / Q8_0 in the split layouts of vk_layout.hpp).
// A row is split into chunks of 16 weights; chunk_values(base, ci, v, i0, i1) decodes chunk ci of the row that starts at
// word `base` (32-bit words for Q4_K / Q5_K, 16-bit words for Q6_K / Q8_0, whose blocks are only 2-byte aligned):
// v[0..7] are the weights of columns i0..i0+7, v[8..15] those of columns i1..i1+7.
// Q4_K / Q5_K: 256 weights in 8 groups of 32 (6-bit scale + 6-bit minimum each); Q6_K: 16 groups of 16 (int8 scales);
// Q8_0: 32 weights and one FP16 scale.
#ifndef WBINDING
#define WBINDING 0
#endif
#if FMT == 0 || FMT == 12 || FMT == 13 || FMT == 15 || FMT == 16
layout(std430, binding = WBINDING) readonly buffer Weights { uint w32[]; };
#else
layout(std430, binding = WBINDING) readonly buffer Weights { uint16_t w16[]; };
#endif

#if FMT == 0 || FMT == 30
const uint BLOCK_WORDS = 16u, BLOCK_COLS = 16u;
#elif FMT == 12
const uint BLOCK_WORDS = 36u, BLOCK_COLS = 256u;
#elif FMT == 13
const uint BLOCK_WORDS = 44u, BLOCK_COLS = 256u;
#elif FMT == 14
const uint BLOCK_WORDS = 105u, BLOCK_COLS = 256u;
#elif FMT == 8
const uint BLOCK_WORDS = 17u, BLOCK_COLS = 32u;
#elif FMT == 15
const uint BLOCK_WORDS = 48u, BLOCK_COLS = 256u;  // quant words; scales and d live in their own regions
#elif FMT == 16
const uint BLOCK_WORDS = 8u, BLOCK_COLS = 32u;
#elif FMT == 116
const uint BLOCK_WORDS = 33u, BLOCK_COLS = 256u;  // IQ: 16-bit words a block (iq.glsl)
#elif FMT == 117
const uint BLOCK_WORDS = 37u, BLOCK_COLS = 256u;
#elif FMT == 118
const uint BLOCK_WORDS = 49u, BLOCK_COLS = 256u;
#elif FMT == 119
const uint BLOCK_WORDS = 25u, BLOCK_COLS = 256u;
#elif FMT == 121
const uint BLOCK_WORDS = 55u, BLOCK_COLS = 256u;
#elif FMT == 122
const uint BLOCK_WORDS = 41u, BLOCK_COLS = 256u;
#elif FMT == 123
const uint BLOCK_WORDS = 68u, BLOCK_COLS = 256u;
#elif FMT == 129
const uint BLOCK_WORDS = 28u, BLOCK_COLS = 256u;
#else
#error "unsupported FMT"
#endif
#if FMT >= 116
#include "iq.glsl"
#endif

#if FMT == 12 || FMT == 13
uint scale_byte(uint bb, uint n) { return (w32[bb + 1u + (n >> 2)] >> (8u * (n & 3u))) & 0xffu; }
// 6-bit scale and minimum of group k (0..7) from the 12 scale bytes (ggml's get_scale_min_k4)
void scale_min(uint bb, uint k, out float sc, out float mn) {
    if (k < 4u) {
        sc = float(scale_byte(bb, k) & 63u);
        mn = float(scale_byte(bb, k + 4u) & 63u);
    } else {
        sc = float((scale_byte(bb, k + 4u) & 0xfu) | ((scale_byte(bb, k - 4u) >> 6) << 4));
        mn = float((scale_byte(bb, k + 4u) >> 4) | ((scale_byte(bb, k) >> 6) << 4));
    }
}
#endif

void chunk_values(uint base, uint ci, out float v[16], out uint i0, out uint i1) {
#if FMT == 0
    for (uint k = 0u; k < 16u; ++k) v[k] = uintBitsToFloat(w32[base + ci * 16u + k]);
    i0 = ci * 16u;
    i1 = i0 + 8u;
#elif FMT == 30
    i0 = ci * 16u;
    i1 = i0 + 8u;
    for (uint k = 0u; k < 16u; ++k) v[k] = uintBitsToFloat(uint(w16[base + i0 + k]) << 16u);
#elif FMT == 12 || FMT == 13
    const uint b = ci >> 4, c = ci & 15u, j = c >> 2, q = c & 3u;
    const uint bb = base + b * BLOCK_WORDS;
    const vec2 dm = unpackHalf2x16(w32[bb]);
    float s0, m0, s1, m1;
    scale_min(bb, 2u * j, s0, m0);
    scale_min(bb, 2u * j + 1u, s1, m1);
    const float d0 = dm.x * s0, n0 = dm.y * m0, d1 = dm.x * s1, n1 = dm.y * m1;
#if FMT == 12
    const uint qa = w32[bb + 4u + 8u * j + 2u * q], qb = w32[bb + 5u + 8u * j + 2u * q];
    for (uint i = 0u; i < 4u; ++i) {
        v[i] = d0 * float((qa >> (8u * i)) & 0xfu) - n0;
        v[4u + i] = d0 * float((qb >> (8u * i)) & 0xfu) - n0;
        v[8u + i] = d1 * float((qa >> (8u * i + 4u)) & 0xfu) - n1;
        v[12u + i] = d1 * float((qb >> (8u * i + 4u)) & 0xfu) - n1;
    }
#else
    const uint qa = w32[bb + 12u + 8u * j + 2u * q], qb = w32[bb + 13u + 8u * j + 2u * q];
    const uint ha = w32[bb + 4u + 2u * q], hb = w32[bb + 5u + 2u * q];
    const uint lo = 2u * j, hi = 2u * j + 1u;
    for (uint i = 0u; i < 4u; ++i) {
        v[i] = d0 * float(((qa >> (8u * i)) & 0xfu) | (((ha >> (8u * i + lo)) & 1u) << 4)) - n0;
        v[4u + i] = d0 * float(((qb >> (8u * i)) & 0xfu) | (((hb >> (8u * i + lo)) & 1u) << 4)) - n0;
        v[8u + i] = d1 * float(((qa >> (8u * i + 4u)) & 0xfu) | (((ha >> (8u * i + hi)) & 1u) << 4)) - n1;
        v[12u + i] = d1 * float(((qb >> (8u * i + 4u)) & 0xfu) | (((hb >> (8u * i + hi)) & 1u) << 4)) - n1;
    }
#endif
    i0 = b * 256u + 64u * j + 8u * q;
    i1 = i0 + 32u;
#elif FMT == 14
    const uint b = ci >> 4, c = ci & 15u, n = c >> 3, g = (c >> 2) & 1u, lq = c & 3u;
    const uint bb = base + b * BLOCK_WORDS;
    const float d = unpackHalf2x16(uint(w16[bb + 104u])).x;
    const uint ks = n * 8u + (lq >> 1) + 2u * g;  // scale index of the low nibbles; the high nibbles use ks + 4
    const uint sw0 = uint(w16[bb + 96u + (ks >> 1)]), sw1 = uint(w16[bb + 96u + ((ks + 4u) >> 1)]);
    const float dl = d * float(bitfieldExtract(int(sw0), int(8u * (ks & 1u)), 8));
    const float dh = d * float(bitfieldExtract(int(sw1), int(8u * ((ks + 4u) & 1u)), 8));
    const uint qlw = bb + (n * 64u + g * 32u + 8u * lq) / 2u, qhw = bb + 64u + n * 16u + 4u * lq;
    const uint sl = 2u * g, sh = 4u + 2u * g;
    for (uint i = 0u; i < 4u; ++i) {
        const uint ql = uint(w16[qlw + i]), qh = uint(w16[qhw + i]);
        for (uint e = 0u; e < 2u; ++e) {
            const uint l8 = (ql >> (8u * e)) & 0xffu, h8 = (qh >> (8u * e)) & 0xffu;
            v[2u * i + e] = dl * (float((l8 & 0xfu) | (((h8 >> sl) & 3u) << 4)) - 32.0);
            v[8u + 2u * i + e] = dh * (float((l8 >> 4) | (((h8 >> sh) & 3u) << 4)) - 32.0);
        }
    }
    i0 = b * 256u + n * 128u + 32u * g + 8u * lq;
    i1 = i0 + 64u;
#elif FMT == 15
    // `base` is the row's first block index (not a word offset) in the split layout
    const uint b = ci >> 4, c = ci & 15u, n = c >> 3, g = (c >> 2) & 1u, lq = c & 3u;
    const uint blk = base + b;
    const float d = unpackHalf2x16(w32[Q6S_D + (blk >> 1)] >> (16u * (blk & 1u))).x;
    const uint ks = n * 8u + (lq >> 1) + 2u * g;
    const uint sw = w32[Q6S_SCALES + blk * 4u + (ks >> 2)], sw4 = w32[Q6S_SCALES + blk * 4u + ((ks + 4u) >> 2)];
    const float dl = d * float(bitfieldExtract(int(sw), int(8u * (ks & 3u)), 8));
    const float dh = d * float(bitfieldExtract(int(sw4), int(8u * ((ks + 4u) & 3u)), 8));
    const uint qlw = blk * 48u + (n * 64u + g * 32u + 8u * lq) / 4u, qhw = blk * 48u + 32u + n * 8u + 2u * lq;
    const uint sl = 2u * g, sh = 4u + 2u * g;
    for (uint i = 0u; i < 2u; ++i) {
        const uint ql = w32[qlw + i], qh = w32[qhw + i];
        for (uint e = 0u; e < 4u; ++e) {
            const uint l8 = (ql >> (8u * e)) & 0xffu, h8 = (qh >> (8u * e)) & 0xffu;
            v[4u * i + e] = dl * (float((l8 & 0xfu) | (((h8 >> sl) & 3u) << 4)) - 32.0);
            v[8u + 4u * i + e] = dh * (float((l8 >> 4) | (((h8 >> sh) & 3u) << 4)) - 32.0);
        }
    }
    i0 = b * 256u + n * 128u + 32u * g + 8u * lq;
    i1 = i0 + 64u;
#elif FMT == 16
    // `base` is the row's first block index in the split layout; d region at word Q8S_D
    const uint blk = base + (ci >> 1), h = ci & 1u;
    const float d = unpackHalf2x16(w32[Q8S_D + (blk >> 1)] >> (16u * (blk & 1u))).x;
    for (uint i = 0u; i < 4u; ++i) {
        const int w = int(w32[blk * 8u + 4u * h + i]);
        for (uint e = 0u; e < 4u; ++e) v[4u * i + e] = d * float(bitfieldExtract(w, int(8u * e), 8));
    }
    i0 = (ci >> 1) * 32u + 16u * h;
    i1 = i0 + 8u;
#elif FMT >= 116
    i0 = ci * 16u;
    i1 = i0 + 8u;
    iq_chunk(base + (ci >> 4) * BLOCK_WORDS, ci & 15u, v);
#elif FMT == 8
    const uint b = ci >> 1, h = ci & 1u;
    const uint bb = base + b * BLOCK_WORDS;
    const float d = unpackHalf2x16(uint(w16[bb])).x;
    for (uint i = 0u; i < 8u; ++i) {
        const int w = int(uint(w16[bb + 1u + 8u * h + i]));
        v[2u * i] = d * float(bitfieldExtract(w, 0, 8));
        v[2u * i + 1u] = d * float(bitfieldExtract(w, 8, 8));
    }
    // the 16 weights are columns 16h .. 16h + 15: v[0..7] and v[8..15] are contiguous halves
    i0 = b * 32u + 16u * h;
    i1 = i0 + 8u;
#endif
}
