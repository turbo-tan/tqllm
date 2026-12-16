// llama.cpp IQ block formats (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS), read as stored: 256 weights a
// block, blocks 2-byte aligned, so the weights are 16-bit words (w16) and every offset below is a byte offset in the block.
// Ports of src/formats/weight/dequant.cpp (itself ggml's dequantize_row_*, MIT); the grids and sign tables live in one
// storage buffer (vk_iq_tables(): IQT_* word offsets) - a 2048-entry const array compiles badly on RADV.
// FMT ids here are ggml's type id + 100 (116 IQ2_XXS, 117 IQ2_XS, 118 IQ3_XXS, 119 IQ1_S, 121 IQ3_S, 122 IQ2_S,
// 123 IQ4_XS, 129 IQ1_M): ggml's own 15 / 16 are taken by the split Q6_K / Q8_0 layouts in quant.glsl.
#ifndef IQ_BINDING
#define IQ_BINDING 3
#endif
layout(std430, binding = IQ_BINDING) readonly buffer IqTables { uint iqt[]; };
const uint IQT_2XXS = 0u, IQT_2XS = 512u, IQT_2S = 1536u, IQT_1S = 3584u, IQT_3XXS = 7680u, IQT_3S = 7936u,
           IQT_SIGNS = 8448u, IQT_KV4 = 8576u;

uint iq_u8(uint bb, uint o) { return (uint(w16[bb + (o >> 1)]) >> (8u * (o & 1u))) & 0xffu; }
uint iq_u16(uint bb, uint o) { return uint(w16[bb + (o >> 1)]); }  // o even
uint iq_u32(uint bb, uint o) { return iq_u16(bb, o) | (iq_u16(bb, o + 2u) << 16); }
float iq_half(uint h) { return unpackHalf2x16(h).x; }
// byte j (0..7) of the 64-bit grid entry i of the table at word offset t
uint iq_g8(uint t, uint i, uint j) { return (iqt[t + 2u * i + (j >> 2)] >> (8u * (j & 3u))) & 0xffu; }
// byte j (0..3) of the 32-bit grid entry i
uint iq_g4(uint t, uint i, uint j) { return (iqt[t + i] >> (8u * j)) & 0xffu; }
float iq_sign(uint bits, uint j) { return ((bits >> j) & 1u) != 0u ? -1.0 : 1.0; }
float iq_s8(uint b) { return float(int(b << 24) >> 24); }

// the 16 weights 16 * c .. 16 * c + 15 of the block at bb (c = 0..15): sub-block ib = c / 2 of 32, its hf c % 2
void iq_chunk(uint bb, uint c, out float v[16]) {
    const uint ib = c >> 1, hf = c & 1u;
#if FMT == 116  // IQ2_XXS 66 bytes: d, per 32 weights 4 grid-index bytes + (4 x 7-bit sign index, 4-bit scale)
    const float d = iq_half(iq_u16(bb, 0u));
    const uint a0 = iq_u32(bb, 2u + 8u * ib), a1 = iq_u32(bb, 6u + 8u * ib);
    const float db = d * (0.5 + float(a1 >> 28)) * 0.25;
    for (uint gi = 0u; gi < 2u; ++gi) {
        const uint l = 2u * hf + gi, g = (a0 >> (8u * l)) & 0xffu, sg = iqt[IQT_SIGNS + ((a1 >> (7u * l)) & 127u)];
        const uint w0 = iqt[IQT_2XXS + 2u * g], w1 = iqt[IQT_2XXS + 2u * g + 1u];
        for (uint j = 0u; j < 4u; ++j) {
            v[8u * gi + j] = db * float((w0 >> (8u * j)) & 0xffu) * iq_sign(sg, j);
            v[8u * gi + 4u + j] = db * float((w1 >> (8u * j)) & 0xffu) * iq_sign(sg, 4u + j);
        }
    }
#elif FMT == 117  // IQ2_XS 74 bytes: d, 32 x u16 (9-bit grid index, 7-bit sign index), 8 scale bytes
    const float d = iq_half(iq_u16(bb, 0u));
    const uint sc = iq_u8(bb, 66u + ib);
    const float db = d * (0.5 + float(hf == 0u ? (sc & 15u) : (sc >> 4))) * 0.25;
    const uint qpair = iq_u32(bb, 2u + 2u * (4u * ib + 2u * hf));
    for (uint gi = 0u; gi < 2u; ++gi) {
        const uint q = (qpair >> (16u * gi)) & 0xffffu, g = q & 511u, sg = iqt[IQT_SIGNS + (q >> 9)];
        const uint w0 = iqt[IQT_2XS + 2u * g], w1 = iqt[IQT_2XS + 2u * g + 1u];
        for (uint j = 0u; j < 4u; ++j) {
            v[8u * gi + j] = db * float((w0 >> (8u * j)) & 0xffu) * iq_sign(sg, j);
            v[8u * gi + 4u + j] = db * float((w1 >> (8u * j)) & 0xffu) * iq_sign(sg, 4u + j);
        }
    }
#elif FMT == 122  // IQ2_S 82 bytes: d, qs[32] grid-index low bytes, signs[32], qh[8], scales[8]
    const float d = iq_half(iq_u16(bb, 0u));
    const uint sc = iq_u8(bb, 74u + ib), qh = iq_u8(bb, 66u + ib);
    const float db = d * (0.5 + float(hf == 0u ? (sc & 15u) : (sc >> 4))) * 0.25;
    const uint qs2 = iq_u16(bb, 2u + 4u * ib + 2u * hf);
    const uint sg2 = iq_u16(bb, 34u + 4u * ib + 2u * hf);
    for (uint gi = 0u; gi < 2u; ++gi) {
        const uint l = 2u * hf + gi;
        const uint g = ((qs2 >> (8u * gi)) & 0xffu) | ((qh << (8u - 2u * l)) & 0x300u);
        const uint sg = (sg2 >> (8u * gi)) & 0xffu;
        const uint w0 = iqt[IQT_2S + 2u * g], w1 = iqt[IQT_2S + 2u * g + 1u];
        for (uint j = 0u; j < 4u; ++j) {
            v[8u * gi + j] = db * float((w0 >> (8u * j)) & 0xffu) * iq_sign(sg, j);
            v[8u * gi + 4u + j] = db * float((w1 >> (8u * j)) & 0xffu) * iq_sign(sg, 4u + j);
        }
    }
#elif FMT == 118  // IQ3_XXS 98 bytes: d, qs[64] grid indices, per 32 weights a u32 (4 x 7-bit sign index, parity, 4-bit scale)
    const float d = iq_half(iq_u16(bb, 0u));
    const uint a = iq_u32(bb, 66u + 4u * ib);
    const float db = d * (0.5 + float(a >> 28)) * 0.5;
    const uint qs4 = iq_u32(bb, 2u + 8u * ib + 4u * hf);
    for (uint gi = 0u; gi < 2u; ++gi) {
        const uint l = 2u * hf + gi, i7 = (a >> (7u * l)) & 127u, sg = i7 | ((bitCount(i7) & 1u) << 7);
        for (uint h = 0u; h < 2u; ++h) {
            const uint g = (qs4 >> (8u * (2u * gi + h))) & 0xffu;
            const uint gw = iqt[IQT_3XXS + g];
            for (uint j = 0u; j < 4u; ++j) v[8u * gi + 4u * h + j] = db * float((gw >> (8u * j)) & 0xffu) * iq_sign(sg, 4u * h + j);
        }
    }
#elif FMT == 121  // IQ3_S 110 bytes: d, qs[64], qh[8], signs[32], scales[4]
    const float d = iq_half(iq_u16(bb, 0u));
    const float db = d * float(1u + 2u * ((iq_u8(bb, 106u + (ib >> 1)) >> (4u * (ib & 1u))) & 15u));
    const uint qh = iq_u8(bb, 66u + ib);
    const uint qs4 = iq_u32(bb, 2u + 8u * ib + 4u * hf);
    const uint sg2 = iq_u16(bb, 74u + 4u * ib + 2u * hf);
    for (uint k = 0u; k < 4u; ++k) {
        const uint w = 4u * hf + k;
        const uint g = ((qs4 >> (8u * k)) & 0xffu) | (((qh >> w) & 1u) << 8);
        const uint sg = (sg2 >> (4u * k)) & 0xfu;
        const uint gw = iqt[IQT_3S + g];
        for (uint j = 0u; j < 4u; ++j) v[4u * k + j] = db * float((gw >> (8u * j)) & 0xffu) * iq_sign(sg, j);
    }
#elif FMT == 119  // IQ1_S 50 bytes: d, qs[32], qh[8] x u16 (3 index bits a group of 8, 3-bit scale, delta sign)
    const float d = iq_half(iq_u16(bb, 0u));
    const uint qh = iq_u16(bb, 34u + 2u * ib);
    const float dl = d * float(2u * ((qh >> 12) & 7u) + 1u), delta = (qh & 0x8000u) != 0u ? -0.125 : 0.125;
    const uint qs2 = iq_u16(bb, 2u + 4u * ib + 2u * hf);
    for (uint gi = 0u; gi < 2u; ++gi) {
        const uint l = 2u * hf + gi, g = ((qs2 >> (8u * gi)) & 0xffu) | (((qh >> (3u * l)) & 7u) << 8);
        const uint w0 = iqt[IQT_1S + 2u * g], w1 = iqt[IQT_1S + 2u * g + 1u];
        for (uint j = 0u; j < 4u; ++j) {
            v[8u * gi + j] = dl * (iq_s8((w0 >> (8u * j)) & 0xffu) + delta);
            v[8u * gi + 4u + j] = dl * (iq_s8((w1 >> (8u * j)) & 0xffu) + delta);
        }
    }
#elif FMT == 129  // IQ1_M 56 bytes: qs[32], qh[16], scales[4] x u16 (FP16 d in the four top nibbles, 3-bit sub-block scales)
    const uint s0 = iq_u16(bb, 48u), s1 = iq_u16(bb, 50u), s2 = iq_u16(bb, 52u), s3 = iq_u16(bb, 54u);
    const float d = iq_half((s0 >> 12) | ((s1 >> 8) & 0xf0u) | ((s2 >> 4) & 0xf00u) | (s3 & 0xf000u));
    const uint sc = iq_u16(bb, 48u + 2u * (ib >> 1));
    const float dl = d * float(2u * ((sc >> (6u * (ib & 1u) + 3u * hf)) & 7u) + 1u);
    const uint qh = iq_u8(bb, 32u + 2u * ib + hf);
    const uint qs2 = iq_u16(bb, 4u * ib + 2u * hf);
    for (uint gi = 0u; gi < 2u; ++gi) {
        const uint g = ((qs2 >> (8u * gi)) & 0xffu) | ((gi == 0u ? (qh << 8) : (qh << 4)) & 0x700u);
        const float delta = (qh & (gi == 0u ? 0x08u : 0x80u)) != 0u ? -0.125 : 0.125;
        const uint w0 = iqt[IQT_1S + 2u * g], w1 = iqt[IQT_1S + 2u * g + 1u];
        for (uint j = 0u; j < 4u; ++j) {
            v[8u * gi + j] = dl * (iq_s8((w0 >> (8u * j)) & 0xffu) + delta);
            v[8u * gi + 4u + j] = dl * (iq_s8((w1 >> (8u * j)) & 0xffu) + delta);
        }
    }
#elif FMT == 123  // IQ4_XS 136 bytes: d, scales_h (u16), scales_l[4], qs[128] (two 4-bit non-linear indices a byte)
    const float d = iq_half(iq_u16(bb, 0u));
    const uint sh = iq_u16(bb, 2u);
    const int ls = int(((iq_u8(bb, 4u + (ib >> 1)) >> (4u * (ib & 1u))) & 15u) | (((sh >> (2u * ib)) & 3u) << 4));
    const float dl = d * float(ls - 32);
    for (uint j = 0u; j < 16u; ++j) {
        const uint q = iq_u8(bb, 8u + 16u * ib + j);
        v[j] = dl * float(int(iqt[IQT_KV4 + (hf == 0u ? (q & 15u) : (q >> 4))]));
    }
#endif
}
