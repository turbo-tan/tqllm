#include <bit>
#include "dequant.hpp"
#include "gguf.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>

namespace tqllm {
void quantize_q4_0_host(const float * src, void * dst, int64_t n) {
    uint8_t * o = static_cast<uint8_t *>(dst);
    for (int64_t b = 0; b < n / 32; ++b) {
        const float * x = src + b * 32;
        float amax = 0.f, mx = 0.f;
        for (int j = 0; j < 32; ++j) if (std::fabs(x[j]) > amax) { amax = std::fabs(x[j]); mx = x[j]; }
        const float d = mx / -8.f, id = d != 0.f ? 1.f / d : 0.f;
        const uint16_t hd = float_to_half(d);
        std::memcpy(o + b * 18, &hd, 2);
        for (int j = 0; j < 16; ++j) {
            const int q0 = std::min(15, int(x[j] * id + 8.5f)), q1 = std::min(15, int(x[j + 16] * id + 8.5f));
            o[b * 18 + 2 + j] = uint8_t(q0 | (q1 << 4));
        }
    }
}
uint16_t float_to_half(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000, a = x & 0x7FFFFFFF;
    if (a >= 0x7F800000) return uint16_t(sign | 0x7C00 | (a > 0x7F800000 ? 0x200 : 0));  // inf, NaN
    if (a >= 0x477FF000) return uint16_t(sign | 0x7C00);                               // rounds past 65504
    if (a < 0x38800000) {                                                             // subnormal or zero
        if (a < 0x33000000) return uint16_t(sign);
        const uint32_t e = a >> 23, m = (a & 0x7FFFFF) | 0x800000, shift = 126 - e;
        uint32_t h = m >> shift;
        const uint32_t rest = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rest > half || (rest == half && (h & 1))) ++h;
        return uint16_t(sign | h);
    }
    uint32_t h = ((a >> 13) - (112u << 10));
    const uint32_t rest = a & 0x1FFF;
    if (rest > 0x1000 || (rest == 0x1000 && (h & 1))) ++h;
    return uint16_t(sign | h);
}

float half_to_float(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000) << 16, exp = (h >> 10) & 0x1F, mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {  // subnormal
            int e = -1;
            uint32_t m = mant;
            do {
                ++e;
                m <<= 1;
            } while (!(m & 0x400));
            bits = sign | uint32_t(127 - 15 - e) << 23 | (m & 0x3FF) << 13;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | mant << 13;
    } else {
        bits = sign | (exp + 127 - 15) << 23 | mant << 13;
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

void scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

void q3k_scales(const uint8_t * p, int8_t * sc) {  // 12 bytes -> 16 signed scales (6-bit - 32), as ggml
    uint32_t a[4];
    std::memcpy(a, p, 12);
    const uint32_t km1 = 0x03030303u, km2 = 0x0f0f0f0fu, t = a[2];
    a[2] = ((a[0] >> 4) & km2) | (((t >> 4) & km1) << 4);
    a[3] = ((a[1] >> 4) & km2) | (((t >> 6) & km1) << 4);
    a[0] = (a[0] & km2) | (((t >> 0) & km1) << 4);
    a[1] = (a[1] & km2) | (((t >> 2) & km1) << 4);
    std::memcpy(sc, a, 16);
    for (int i = 0; i < 16; ++i) sc[i] = int8_t(sc[i] - 32);
}

namespace {

void q4k(const uint8_t * b, float * y) {  // 144 bytes: d, dmin, scales[12], qs[128] -> 256 values
    uint16_t hd, hm;
    std::memcpy(&hd, b, 2);
    std::memcpy(&hm, b + 2, 2);
    const float d = half_to_float(hd), mn = half_to_float(hm);
    const uint8_t * sc = b + 4;
    const uint8_t * q = b + 16;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t s, m;
        scale_min_k4(is, sc, s, m);
        const float d1 = d * s, m1 = mn * m;
        scale_min_k4(is + 1, sc, s, m);
        const float d2 = d * s, m2 = mn * m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
        q += 32;
        is += 2;
    }
}

// Q5_K 176 bytes: d, dmin, scales[12], qh[32], qs[128]; as Q4_K plus a high bit qh[l] >> sub-block
void q5k(const uint8_t * b, float * y) {
    uint16_t hd, hm;
    std::memcpy(&hd, b, 2);
    std::memcpy(&hm, b + 2, 2);
    const float d = half_to_float(hd), mn = half_to_float(hm);
    const uint8_t *sc = b + 4, *qh = b + 16, *q = b + 48;
    for (int j = 0; j < 8; ++j) {
        uint8_t s, m;
        scale_min_k4(j, sc, s, m);
        for (int l = 0; l < 32; ++l) {
            const int v = (j % 2 ? q[32 * (j / 2) + l] >> 4 : q[32 * (j / 2) + l] & 0xF) + ((qh[l] >> j) & 1) * 16;
            *y++ = d * s * v - mn * m;
        }
    }
}

// Q3_K 110 bytes: hmask[32], qs[64], scales[12] (16 x 6-bit), d. Element e: n = e / 128, j = (e % 128) / 32,
// w = e % 32; code = ((qs[32n + w] >> 2j) & 3) - (hmask[w] bit 4n + j ? 0 : 4); scale index 8n + 2j + (w >= 16).
void q3k(const uint8_t * b, float * y) {
    int8_t sc[16];
    q3k_scales(b + 96, sc);
    uint16_t hd;
    std::memcpy(&hd, b + 108, 2);
    const float d = half_to_float(hd);
    for (int e = 0; e < 256; ++e) {
        const int n = e / 128, j = (e % 128) / 32, w = e % 32;
        const int q = ((b[32 + 32 * n + w] >> (2 * j)) & 3) - ((b[w] >> (4 * n + j)) & 1 ? 0 : 4);
        y[e] = d * float(sc[8 * n + 2 * j + (w >= 16)]) * float(q);
    }
}

// IQ3_S 110 bytes: d, qs[64], qh[8], signs[32], scales[4] (ggml dequantize_row_iq3_s).
const uint32_t iq3s_grid[512] = {
#include "iq3s_grid.inc"
};
void iq3s(const uint8_t * b, float * y) {
    uint16_t hd;
    std::memcpy(&hd, b, 2);
    const float d = half_to_float(hd);
    const uint8_t * qs = b + 2, * qh = b + 66, * signs = b + 74, * sc = b + 106;
    for (int ib = 0; ib < 8; ++ib) {
        const float db = d * float(1 + 2 * ((sc[ib / 2] >> 4 * (ib % 2)) & 0xf));
        for (int w = 0; w < 8; ++w, y += 4) {
            const uint32_t g = iq3s_grid[qs[ib * 8 + w] | (((qh[ib] >> w) & 1) << 8)];
            const uint8_t sg = signs[ib * 4 + w / 2] >> (4 * (w % 2));
            for (int j = 0; j < 4; ++j) y[j] = db * float((g >> (8 * j)) & 0xff) * ((sg >> j) & 1 ? -1.f : 1.f);
        }
    }
}

// IQ3_XXS 98 bytes: d, qs[64] grid indices, then per 32 weights a uint32: 4 x 7-bit sign index (8th sign = parity),
// 4-bit scale on top (ggml dequantize_row_iq3_xxs).
const uint32_t iq3xxs_grid[256] = {
#include "iq3xxs_grid.inc"
};
void iq3xxs(const uint8_t * b, float * y) {
    uint16_t hd;
    std::memcpy(&hd, b, 2);
    const float d = half_to_float(hd);
    const uint8_t * qs = b + 2;
    for (int ib = 0; ib < 8; ++ib) {
        uint32_t a;
        std::memcpy(&a, b + 66 + 4 * ib, 4);
        const float db = d * (0.5f + float(a >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint32_t i7 = (a >> 7 * l) & 127, sg = i7 | ((uint32_t(std::popcount(i7)) & 1) << 7);
            for (int h = 0; h < 2; ++h, y += 4) {
                const uint32_t g = iq3xxs_grid[qs[ib * 8 + 2 * l + h]];
                for (int j = 0; j < 4; ++j) y[j] = db * float((g >> (8 * j)) & 0xff) * ((sg >> (4 * h + j)) & 1 ? -1.f : 1.f);
            }
        }
    }
}

// IQ4_XS 136 bytes: d, scales_h, scales_l[4], qs[128] (ggml dequantize_row_iq4_xs).
void iq4xs(const uint8_t * b, float * y) {
    static const int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    uint16_t hd, sh;
    std::memcpy(&hd, b, 2);
    std::memcpy(&sh, b + 2, 2);
    const float d = half_to_float(hd);
    const uint8_t * sl = b + 4, * qs = b + 8;
    for (int ib = 0; ib < 8; ++ib, y += 32, qs += 16) {
        const int ls = ((sl[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((sh >> 2 * ib) & 3) << 4);
        const float dl = d * float(ls - 32);
        for (int j = 0; j < 16; ++j) {
            y[j] = dl * kv[qs[j] & 0xf];
            y[j + 16] = dl * kv[qs[j] >> 4];
        }
    }
}

void q6k(const uint8_t * b, float * y) {  // 210 bytes: ql[128], qh[64], scales[16], d
    const uint8_t *ql = b, *qh = b + 128;
    const int8_t * sc = reinterpret_cast<const int8_t *>(b + 192);
    uint16_t hd;
    std::memcpy(&hd, b + 208, 2);
    const float d = half_to_float(hd);
    for (int n = 0; n < 2; ++n, y += 128, ql += 64, qh += 32, sc += 8)
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            y[l] = d * sc[is] * float(((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
            y[l + 32] = d * sc[is + 2] * float(((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
            y[l + 64] = d * sc[is + 4] * float(((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
            y[l + 96] = d * sc[is + 6] * float(((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
        }
}


// ---- 2-bit IQ family, Q2_K, IQ1_M, IQ4_NL: ports of ggml's dequantize_row_* (llama.cpp, MIT licence); tables in src/formats/weight/*.inc ----
const uint64_t iq2xxs_grid[256] = {
#include "iq2xxs_grid.inc"
};
const uint64_t iq2xs_grid[512] = {
#include "iq2xs_grid.inc"
};
const uint64_t iq2s_grid[1024] = {
#include "iq2s_grid.inc"
};
const uint64_t iq1s_grid[2048] = {
#include "iq1s_grid.inc"
};
const uint8_t ksigns_iq2xs[128] = {
#include "ksigns_iq2xs.inc"
};
const int8_t kvalues_iq4nl[16] = {
#include "kvalues_iq4nl.inc"
};
const uint8_t kmask_iq2xs[8] = {1, 2, 4, 8, 16, 32, 64, 128};

// IQ2_XXS 66 bytes: d, 32 x uint16 (per 32 weights: 4 grid-index bytes, then 4 x 7-bit sign index + 4-bit scale in a uint32).
void iq2xxs(const uint8_t * b, float * y) {
    uint16_t hd;
    std::memcpy(&hd, b, 2);
    const float d = half_to_float(hd);
    for (int ib = 0; ib < 8; ++ib) {
        uint32_t a[2];
        std::memcpy(a, b + 2 + 8 * ib, 8);
        const uint8_t * a8 = reinterpret_cast<const uint8_t *>(a);
        const float db = d * (0.5f + float(a[1] >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = iq2xxs_grid[a8[l]];
            const uint8_t sg = ksigns_iq2xs[(a[1] >> (7 * l)) & 127];
            for (int j = 0; j < 8; ++j) y[j] = db * float((g >> (8 * j)) & 0xff) * ((sg & kmask_iq2xs[j]) ? -1.f : 1.f);
            y += 8;
        }
    }
}

// IQ2_XS 74 bytes: d, 32 x uint16 (9-bit grid index, 7-bit sign index), 8 scale bytes (two 4-bit scales per 32 weights).
void iq2xs(const uint8_t * b, float * y) {
    uint16_t hd;
    std::memcpy(&hd, b, 2);
    const float d = half_to_float(hd);
    const uint8_t * sc = b + 66;
    for (int ib = 0; ib < 8; ++ib) {
        const float db[2] = {d * (0.5f + float(sc[ib] & 0xf)) * 0.25f, d * (0.5f + float(sc[ib] >> 4)) * 0.25f};
        for (int l = 0; l < 4; ++l) {
            uint16_t q;
            std::memcpy(&q, b + 2 + 2 * (4 * ib + l), 2);
            const uint64_t g = iq2xs_grid[q & 511];
            const uint8_t sg = ksigns_iq2xs[q >> 9];
            for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * float((g >> (8 * j)) & 0xff) * ((sg & kmask_iq2xs[j]) ? -1.f : 1.f);
            y += 8;
        }
    }
}

// IQ2_S 82 bytes: d, qs[64] (32 grid-index low bytes, then 32 sign bytes), qh[8], scales[8].
void iq2s(const uint8_t * b, float * y) {
    uint16_t hd;
    std::memcpy(&hd, b, 2);
    const float d = half_to_float(hd);
    const uint8_t * qs = b + 2, * qh = b + 66, * sc = b + 74;
    const uint8_t * signs = qs + 32;
    for (int ib = 0; ib < 8; ++ib) {
        const float db[2] = {d * (0.5f + float(sc[ib] & 0xf)) * 0.25f, d * (0.5f + float(sc[ib] >> 4)) * 0.25f};
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = iq2s_grid[qs[l] | ((qh[ib] << (8 - 2 * l)) & 0x300)];
            for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * float((g >> (8 * j)) & 0xff) * ((signs[l] & kmask_iq2xs[j]) ? -1.f : 1.f);
            y += 8;
        }
        qs += 4;
        signs += 4;
    }
}

// Q2_K 84 bytes: scales[16] (4-bit scale, 4-bit min), qs[64], d, dmin.
void q2k(const uint8_t * b, float * y) {
    uint16_t hd, hm;
    std::memcpy(&hd, b + 80, 2);
    std::memcpy(&hm, b + 82, 2);
    const float d = half_to_float(hd), mn = half_to_float(hm);
    const uint8_t * q = b + 16;
    int is = 0;
    for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            for (int half = 0; half < 2; ++half) {
                const uint8_t sc = b[is++];
                const float dl = d * float(sc & 0xF), ml = mn * float(sc >> 4);
                for (int l = 0; l < 16; ++l) *y++ = dl * float((q[l + 16 * half] >> shift) & 3) - ml;
            }
            shift += 2;
        }
        q += 32;
    }
}

// IQ1_S 50 bytes: d, qs[32], qh[8] x uint16 (3 index bits per group of 8, 3-bit scale, delta sign).
void iq1s(const uint8_t * b, float * y) {
    const float d = half_to_float(uint16_t(b[0] | (b[1] << 8)));
    const uint8_t * qs = b + 2;
    for (int ib = 0; ib < 8; ++ib) {
        const uint16_t qh = uint16_t(b[34 + 2 * ib] | (b[35 + 2 * ib] << 8));
        const float dl = d * float(2 * ((qh >> 12) & 7) + 1), delta = (qh & 0x8000) ? -0.125f : 0.125f;
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = iq1s_grid[qs[l] | (((qh >> (3 * l)) & 7) << 8)];
            for (int j = 0; j < 8; ++j) y[j] = dl * (float(int8_t((g >> (8 * j)) & 0xff)) + delta);
            y += 8;
        }
        qs += 4;
    }
}
// IQ1_M 56 bytes: qs[32], qh[16], scales[8] (FP16 d scattered over the four top nibbles + 3-bit sub-block scales).
void iq1m(const uint8_t * b, float * y) {
    uint16_t sc[4];
    std::memcpy(sc, b + 48, 8);
    const uint16_t u = uint16_t((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    const float d = half_to_float(u);
    const uint8_t * qs = b, * qh = b + 32;
    for (int ib = 0; ib < 8; ++ib) {
        const float dl1 = d * float(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
        const float dl2 = d * float(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
        const uint16_t idx[4] = {uint16_t(qs[0] | ((qh[0] << 8) & 0x700)), uint16_t(qs[1] | ((qh[0] << 4) & 0x700)),
                                 uint16_t(qs[2] | ((qh[1] << 8) & 0x700)), uint16_t(qs[3] | ((qh[1] << 4) & 0x700))};
        const float delta[4] = {(qh[0] & 0x08) ? -0.125f : 0.125f, (qh[0] & 0x80) ? -0.125f : 0.125f,
                                (qh[1] & 0x08) ? -0.125f : 0.125f, (qh[1] & 0x80) ? -0.125f : 0.125f};
        for (int l = 0; l < 4; ++l) {
            const float dl = l < 2 ? dl1 : dl2;
            const uint64_t g = iq1s_grid[idx[l]];
            for (int j = 0; j < 8; ++j) y[j] = dl * (float(int8_t((g >> (8 * j)) & 0xff)) + delta[l]);
            y += 8;
        }
        qs += 4;
        qh += 2;
    }
}

// IQ4_NL 18 bytes per 32 weights: d, 16 bytes of two 4-bit indices into a non-linear table.
void iq4nl(const uint8_t * b, float * y) {
    uint16_t hd;
    std::memcpy(&hd, b, 2);
    const float d = half_to_float(hd);
    for (int j = 0; j < 16; ++j) {
        y[j] = d * float(kvalues_iq4nl[b[2 + j] & 0xf]);
        y[j + 16] = d * float(kvalues_iq4nl[b[2 + j] >> 4]);
    }
}

} // namespace

// TQ3_4S (llama.cpp-tq3 dequantize_row_tq3_4s): per 32 weights four E3M5 group scales and 3-bit centroid indices in the
// randomized-Hadamard basis; the values are rotated back to the model basis.
namespace {
constexpr float kTq3Centroids[8] = {-1.996684f, -1.291398f, -0.740341f, -0.247508f, 0.230106f, 0.725222f, 1.277503f, 1.988943f};
constexpr float kTq3Signs[32] = {1, -1, 1, -1, 1, 1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, -1, -1, 1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, -1, -1, 1};
float tq3_scale(uint8_t b) { return b ? std::ldexp(1.0f + float(b & 31) / 32.0f, (b >> 5) - 9) : 0.0f; }
void wht32(float * v) {
    for (int step = 1; step < 32; step <<= 1)
        for (int i = 0; i < 32; i += step << 1)
            for (int j = i; j < i + step; ++j) { const float a = v[j], b = v[j + step]; v[j] = a + b; v[j + step] = a - b; }
}
}  // namespace
// The TQ3 rotation of one 32-value block (sign flips, Walsh-Hadamard, 1/sqrt(32)): model basis -> rotated basis.
void tq3_rotate_block(float * v) {
    for (int i = 0; i < 32; ++i) v[i] *= kTq3Signs[i];
    wht32(v);
    for (int i = 0; i < 32; ++i) v[i] *= 1.0f / std::sqrt(32.0f);
}

namespace {
std::map<uint32_t, HostDequant> & host_dequants() { static std::map<uint32_t, HostDequant> m; return m; }
std::map<uint32_t, HostDequantRows> & host_dequant_rows() { static std::map<uint32_t, HostDequantRows> m; return m; }
}  // namespace

float e4m3_to_float(uint8_t b) {
    const int sg = b >> 7, e = (b >> 3) & 15, m = b & 7;
    const float v = e == 15 && m == 7 ? NAN : e == 0 ? m / 8.0f * std::ldexp(1.0f, -6) : (1 + m / 8.0f) * std::ldexp(1.0f, e - 7);
    return sg ? -v : v;
}

void dequantize_host(uint32_t type, const void * src, float * dst, int64_t n) {
    const auto * s = static_cast<const uint8_t *>(src);
    switch (type) {
        case GGML_MXFP8: throw std::runtime_error("dequantize_host: MXFP8 rows carry their scales; use dequantize_host_rows");
        case GGML_MXFP8_BLK: {  // block-interleaved OCP MXFP8: 1 B E8M0 scale + 32 B E4M3 per 32 weights (unsloth)
            if (n < 0 || n % 32) break;
            for (int64_t b = 0; b < n / 32; ++b) {
                const uint8_t * blk = s + b * 33;
                const float d = std::ldexp(1.0f, int(blk[0]) - 127);
                for (int i = 0; i < 32; ++i) dst[b * 32 + i] = e4m3_to_float(blk[1 + i]) * d;
            }
            return;
        }
        case GGML_F8_E4M3: {  // upstream ggml: 1 B E4M3 per weight
            if (n < 0) break;
            for (int64_t i = 0; i < n; ++i) dst[i] = e4m3_to_float(s[i]);
            return;
        }
        case GGML_MXFP4: {  // ggml MXFP4 per 32: 1 B E8M0 scale + 16 B E2M1 nibbles (low = 0..15, high = 16..31)
            if (n < 0 || n % 32) break;
            static const float kvals[16] = {0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f, 0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f};
            for (int64_t b = 0; b < n / 32; ++b) {
                const uint8_t * blk = s + b * 17;
                const float d = std::ldexp(1.0f, int(blk[0]) - 128);
                for (int j = 0; j < 16; ++j) {
                    const uint8_t q = blk[1 + j];
                    dst[b * 32 + j] = kvals[q & 0x0Fu] * d;
                    dst[b * 32 + 16 + j] = kvals[q >> 4] * d;
                }
            }
            return;
        }
        case GGML_NVFP4G: {  // per 128: F32 global, 8 E4M3 group scales, 64 bytes of E2M1 (low nibble = even weight)
            if (n < 0 || n % 128) break;
            static const float e2m1[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
            for (int64_t b = 0; b < n / 128; ++b) {
                const uint8_t * blk = s + b * 76; float g; std::memcpy(&g, blk, 4);
                for (int grp = 0; grp < 8; ++grp) {
                    const float sc = e4m3_to_float(blk[4 + grp]);
                    for (int i = 0; i < 8; ++i) { const uint8_t q = blk[12 + grp * 8 + i]; float * o = dst + b * 128 + grp * 16 + 2 * i;
                                                  o[0] = (e2m1[q & 15] * sc) * g; o[1] = (e2m1[q >> 4] * sc) * g; }
                }
            }
            return;
        }
        case GGML_NVFP4: {  // ggml: per 64, 4 UE4M3 scales (bit 7 unused, 0x7F = 0), 16 values each: byte j = values j, j + 8
            if (n < 0 || n % 64) break;
            static const float e2m1[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
            for (int64_t b = 0; b < n / 64; ++b) {
                const uint8_t * blk = s + b * 36;
                for (int g = 0; g < 4; ++g) {
                    const uint8_t e = blk[g] & 0x7F;
                    const float d = e == 0 || e == 0x7F ? 0.f : e4m3_to_float(e);
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t q = blk[4 + 8 * g + j];
                        dst[b * 64 + 16 * g + j] = e2m1[q & 15] * d;
                        dst[b * 64 + 16 * g + j + 8] = e2m1[q >> 4] * d;
                    }
                }
            }
            return;
        }
        case GGML_FP8T:  // per 128: F32 scale, 128 E4M3
            if (n < 0 || n % 128) break;
            for (int64_t b = 0; b < n / 128; ++b) {
                const uint8_t * blk = s + b * 132; float sc; std::memcpy(&sc, blk, 4);
                for (int i = 0; i < 128; ++i) dst[b * 128 + i] = e4m3_to_float(blk[4 + i]) * sc;
            }
            return;
        case GGML_TQV12: {  // docs/reference/formats.md "TQV-12", in TQ4's rotated basis (the values the TQV kernels decode)
            if (n < 0 || n % 128) break;
            static const uint32_t table[4096] = {
#include "tqv12_codebook.inc"
            };
            for (int64_t b = 0; b < n / 128; ++b) {
                const uint8_t * blk = s + b * 66;
                uint16_t h; std::memcpy(&h, blk, 2);
                const float d = half_to_float(h);
                for (int j = 0; j < 4; ++j) {
                    uint32_t q[4]; std::memcpy(q, blk + 2 + 16 * j, 16);
                    const uint64_t lo = uint64_t(q[0]) | (uint64_t(q[1]) << 32);  // index bits 0-63; q[2] = bits 64-95
                    for (int u = 0; u < 8; ++u) {
                        const int p = 12 * u;
                        const uint64_t f = p >= 64 ? uint64_t(q[2]) >> (p - 64) : (lo >> p) | (p > 32 ? uint64_t(q[2]) << (64 - p) : 0);
                        const uint32_t e4 = table[uint32_t(f) & 0xFFFu];
                        static const int sb[4] = {15, 31, 7, 23};  // sign of weight 4u + e at bit sb[e] - u
                        for (int e = 0; e < 4; ++e) {
                            const float v = float((e4 >> (8 * e)) & 0xFFu) * d;
                            dst[b * 128 + 32 * j + 4 * u + e] = (q[3] >> (sb[e] - u)) & 1u ? -v : v;
                        }
                    }
                }
            }
            return;
        }
        case GGML_TQT: case GGML_TQT2: case GGML_TQT3: {  // docs/reference/formats.md "TQT" (tqt-c2-v1 / tqt2-c1-v1 / tqt3-c1-v1), in TQ4's rotated basis
            if (n < 0 || n % 128) break;
            const int kb = (type == GGML_TQT) ? 8 : (type == GGML_TQT3 ? 6 : 4);
            const int sb = kb * 8, gb = 2 + sb;
            const uint32_t wmask = (type == GGML_TQT2) ? 0xFFFFu : 0x3FFFFu;
            const uint32_t lshift = (type == GGML_TQT2) ? 16u : 14u;
            auto h16 = [](uint32_t v) { return half_to_float(uint16_t(v)); };
            for (int64_t b = 0; b < n / 128; ++b) {
                const uint8_t * blk = s + b * gb;
                uint16_t hs; std::memcpy(&hs, blk, 2);
                const float d = half_to_float(hs);
                uint8_t E[68];
                std::memcpy(E, blk + 2, size_t(sb));
                std::memcpy(E + sb, blk + 2, 4);
                for (int p = 0; p < 64; ++p) {
                    const int o = p * kb;
                    const uint32_t w = ((uint32_t(E[o >> 3]) | uint32_t(E[(o >> 3) + 1]) << 8 |
                                         uint32_t(E[(o >> 3) + 2]) << 16 | uint32_t(E[(o >> 3) + 3]) << 24) >> (o & 7)) & wmask;
                    const uint32_t x = (w * 0x9E3779B1u + 0x7F4A7C15u) << lshift, y = (x << 16) | (x >> 16);
                    const uint32_t z = y * 0x2C1B3C6Du + 0x9E3779B9u, z2 = z * 0x297A2D39u + 0x7F4A7C15u;
                    const uint32_t h1 = (z & 0x8FFF8FFFu) ^ 0x3B603B60u, h2 = (z2 & 0x8FFF8FFFu) ^ 0x3B603B60u;
                    for (int e = 0; e < 2; ++e) {
                        const float v = half_to_float(float_to_half(h16(h1 >> (16 * e)) + h16(h2 >> (16 * e))));
                        dst[b * 128 + 2 * p + e] = v * d;
                    }
                }
            }
            return;
        }
        case GGML_FNT4: case GGML_FNT5: case GGML_FNT6: case GGML_FNT7:
        case GGML_FNT4X: case GGML_FNT5X: case GGML_FNT6X: case GGML_FNT7X: case GGML_FNT2: case GGML_FNT3: case GGML_FNT2G512: case GGML_FNT3G512:
        case GGML_FNT4G512: case GGML_FNT5G512: case GGML_FNT6G512: case GGML_FNT7G512: case GGML_FNT8G512:
        case GGML_FNT2G768: case GGML_FNT3G768: case GGML_FNT4G768: case GGML_FNT5G768:
        case GGML_FNT6G768: case GGML_FNT7G768: case GGML_FNT8G768: {
            // docs/reference/formats.md "FNT" (fnt-c2w16-v1): decoded, scaled (FP32 product), for FNT-kX unmixed across the
            // group's 5 blocks (fnt.cu mix5: FMA chain in block order) and rotated back to the plain basis with fnt.cu's
            // butterfly order (stages h = 1, 2, ..., 64, then / sqrt(128) and the TQ4 signs)
            const int G = gguf_fnt_group(type), nb = G / 128;
            if (n < 0 || n % G) break;
            const int kb = gguf_fnt_kb(type), sb = kb * 8;
            const bool mix = gguf_fnt_mix(type);
            static const uint32_t S1[4] = {0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u};
            static const float H5[25] = {
                0x1.c9f25cp-2f, 0x1.c9f25cp-2f, 0x1.c9f25cp-2f, 0x1.c9f25cp-2f, 0x1.c9f25cp-2f,
                0x1.c9f25cp-2f, 0x1.2085f4p-1f, -0x1.953fd8p-4f, -0x1.3fd49cp-1f, -0x1.260518p-2f,
                0x1.c9f25cp-2f, -0x1.953fd8p-4f, -0x1.260518p-2f, 0x1.2085f4p-1f, -0x1.3fd49cp-1f,
                0x1.c9f25cp-2f, -0x1.3fd49cp-1f, 0x1.2085f4p-1f, -0x1.260518p-2f, -0x1.953fd8p-4f,
                0x1.c9f25cp-2f, -0x1.260518p-2f, -0x1.3fd49cp-1f, -0x1.953fd8p-4f, 0x1.2085f4p-1f};
            auto h16 = [](uint32_t v) { return half_to_float(uint16_t(v)); };
            for (int64_t g = 0; g < n / G; ++g) {
                const uint8_t * blk = s + g * (2 + nb * sb);
                uint16_t hs; std::memcpy(&hs, blk, 2);
                const float d = half_to_float(hs);
                float v[6][128];
                for (int b = 0; b < nb; ++b) {
                    const uint8_t * B = blk + 2 + b * sb;
                    uint8_t E[68];  // the stream (k * 8 bytes, 64 at k = 8) + its first 4 bytes again (the windows wrap inside the block)
                    std::memcpy(E, B, sb); std::memcpy(E + sb, B, 4);
                    for (int p = 0; p < 64; ++p) {
                        const int o = p * kb;  // window = bits o .. o + 15 (little-endian bit order)
                        const uint32_t w = ((uint32_t(E[o >> 3]) | uint32_t(E[(o >> 3) + 1]) << 8 | uint32_t(E[(o >> 3) + 2]) << 16) >> (o & 7)) & 0xFFFFu;
                        const uint32_t y = (w * 0x9E3779B1u + 0x7F4A7C15u) & 0xFFFFu;
                        const uint32_t z = y * 0x2C1B3C6Du + 0x9E3779B9u, z2 = z * 0x297A2D39u + 0x7F4A7C15u;
                        const uint32_t h1 = (z & 0x8FFF8FFFu) ^ 0x3B603B60u, h2 = (z2 & 0x8FFF8FFFu) ^ 0x3B603B60u;
                        for (int e = 0; e < 2; ++e)
                            v[b][2 * p + e] = half_to_float(float_to_half(h16(h1 >> (16 * e)) + h16(h2 >> (16 * e)))) * d;
                    }
                }
                if (mix)
                    for (int i = 0; i < 128; ++i) {
                        float o[5];
                        for (int b = 0; b < 5; ++b) {
                            float a = H5[b * 5] * v[0][i];
                            for (int c = 1; c < 5; ++c) a = std::fma(H5[b * 5 + c], v[c][i], a);
                            o[b] = a;
                        }
                        for (int b = 0; b < 5; ++b) v[b][i] = o[b];
                    }
                for (int b = 0; b < nb; ++b) {
                    float * u = v[b];
                    for (int h = 1; h < 128; h *= 2)
                        for (int i = 0; i < 128; ++i)
                            if (!(i & h)) { const float a = u[i], c = u[i + h]; u[i] = a + c; u[i + h] = a - c; }
                    for (int i = 0; i < 128; ++i) {
                        const float q = u[i] * 0.08838834764831845f;
                        dst[g * G + b * 128 + i] = (S1[i / 32] >> (i % 32)) & 1u ? -q : q;
                    }
                }
            }
            return;
        }
        case GGML_GSQ_Q2_0:
            if (n < 0 || n % 64) break;
            for (int64_t b = 0; b < n / 64; ++b) {
                uint16_t scale;
                std::memcpy(&scale, s + b * 18, 2);
                const float d = half_to_float(scale);
                for (int j = 0; j < 64; ++j)
                    dst[b * 64 + j] = (int((s[b * 18 + 2 + j / 4] >> (2 * (j % 4))) & 3) - 1) * d;
            }
            return;
        case 0: std::memcpy(dst, src, size_t(n) * 4); return;
        case 3:  // Q4_1: d, m, 16 bytes of nibbles (low = elements 0..15, high = 16..31), value = q d + m
            if (n < 0 || n % 32) break;
            for (int64_t b = 0; b < n / 32; ++b) {
                uint16_t hd, hm; std::memcpy(&hd, s + b * 20, 2); std::memcpy(&hm, s + b * 20 + 2, 2);
                const float d = half_to_float(hd), m = half_to_float(hm);
                for (int j = 0; j < 16; ++j) {
                    const uint8_t q = s[b * 20 + 4 + j];
                    dst[b * 32 + j] = int(q & 15) * d + m;
                    dst[b * 32 + j + 16] = int(q >> 4) * d + m;
                }
            }
            return;
        case 2:  // Q4_0: d, 16 bytes of nibbles (low nibbles = elements 0..15, high = 16..31), value = (q - 8) d
            if (n < 0 || n % 32) break;
            for (int64_t b = 0; b < n / 32; ++b) {
                uint16_t hd; std::memcpy(&hd, s + b * 18, 2);
                const float d = half_to_float(hd);
                for (int j = 0; j < 16; ++j) {
                    const uint8_t q = s[b * 18 + 2 + j];
                    dst[b * 32 + j] = (int(q & 15) - 8) * d;
                    dst[b * 32 + j + 16] = (int(q >> 4) - 8) * d;
                }
            }
            return;
        case GGML_TQ3_4S:
            if (n < 0 || n % 32) break;
            for (int64_t b = 0; b < n / 32; ++b) {
                const uint8_t * blk = s + b * 16;
                float v[32];
                for (int g = 0; g < 4; ++g) {
                    const float d = tq3_scale(blk[g]);
                    const uint8_t * qp = blk + 4 + g * 3;
                    const uint8_t idx[8] = {uint8_t(qp[0] & 7), uint8_t((qp[0] >> 3) & 7), uint8_t(((qp[0] >> 6) | (qp[1] << 2)) & 7),
                                            uint8_t((qp[1] >> 1) & 7), uint8_t((qp[1] >> 4) & 7), uint8_t(((qp[1] >> 7) | (qp[2] << 1)) & 7),
                                            uint8_t((qp[2] >> 2) & 7), uint8_t((qp[2] >> 5) & 7)};
                    for (int j = 0; j < 8; ++j) v[g * 8 + j] = kTq3Centroids[idx[j]] * d;
                }
                wht32(v);  // inverse rotation: WHT, 1/sqrt(32), undo the sign flips
                for (int i = 0; i < 32; ++i) dst[b * 32 + i] = v[i] * (1.0f / std::sqrt(32.0f)) * kTq3Signs[i];
            }
            return;
        case 1:
            for (int64_t i = 0; i < n; ++i) {
                uint16_t h;
                std::memcpy(&h, s + 2 * i, 2);
                dst[i] = half_to_float(h);
            }
            return;
        case 30:
            for (int64_t i = 0; i < n; ++i) {
                uint32_t bits = uint32_t(s[2 * i] | (s[2 * i + 1] << 8)) << 16;
                std::memcpy(&dst[i], &bits, 4);
            }
            return;
        case 10:
            if (n % 256) break;
            for (int64_t b = 0; b < n / 256; ++b) q2k(s + b * 84, dst + b * 256);
            return;
        case 16:
            if (n % 256) break;
            for (int64_t b = 0; b < n / 256; ++b) iq2xxs(s + b * 66, dst + b * 256);
            return;
        case 17:
            if (n % 256) break;
            for (int64_t b = 0; b < n / 256; ++b) iq2xs(s + b * 74, dst + b * 256);
            return;
        case 20:
            if (n % 32) break;
            for (int64_t b = 0; b < n / 32; ++b) iq4nl(s + b * 18, dst + b * 32);
            return;
        case 6: case 7:  // Q5_0 / Q5_1: d [, m], qh (bit j = high bit of element j), 16 bytes of low nibbles
            if (n % 32) break;
            for (int64_t b = 0; b < n / 32; ++b) {
                const bool q51 = type == 7;
                const uint8_t * q = s + b * (q51 ? 24 : 22);
                const float d = half_to_float(uint16_t(q[0] | (q[1] << 8)));
                const float m = q51 ? half_to_float(uint16_t(q[2] | (q[3] << 8))) : 0.f;
                const uint8_t * hb = q + (q51 ? 4 : 2);
                const uint32_t qh = uint32_t(hb[0]) | uint32_t(hb[1]) << 8 | uint32_t(hb[2]) << 16 | uint32_t(hb[3]) << 24;
                const uint8_t * qs = hb + 4;
                for (int j = 0; j < 16; ++j) {
                    const int lo = (qs[j] & 0x0F) | int((qh >> j) & 1) << 4, hi = (qs[j] >> 4) | int((qh >> (j + 16)) & 1) << 4;
                    dst[b * 32 + j] = q51 ? d * float(lo) + m : d * float(lo - 16);
                    dst[b * 32 + j + 16] = q51 ? d * float(hi) + m : d * float(hi - 16);
                }
            }
            return;
        case 8:  // Q8_0: d, 32 int8
            if (n % 32) break;
            for (int64_t b = 0; b < n / 32; ++b) {
                const uint8_t * q = s + b * 34;
                const float d = half_to_float(uint16_t(q[0] | (q[1] << 8)));
                for (int j = 0; j < 32; ++j) dst[b * 32 + j] = d * float(int8_t(q[2 + j]));
            }
            return;
        case 19:
            if (n % 256) break;
            for (int64_t b = 0; b < n / 256; ++b) iq1s(s + b * 50, dst + b * 256);
            return;
        case 22:
            if (n % 256) break;
            for (int64_t b = 0; b < n / 256; ++b) iq2s(s + b * 82, dst + b * 256);
            return;
        case 29:
            if (n % 256) break;
            for (int64_t b = 0; b < n / 256; ++b) iq1m(s + b * 56, dst + b * 256);
            return;
        case 18:
            if (n % 256) break;
            for (int64_t b = 0; b < n / 256; ++b) iq3xxs(s + b * 98, dst + b * 256);
            return;
        case 21:
            if (n % 256) break;
            for (int64_t b = 0; b < n / 256; ++b) iq3s(s + b * 110, dst + b * 256);
            return;
        case 23:
            if (n % 256) break;
            for (int64_t b = 0; b < n / 256; ++b) iq4xs(s + b * 136, dst + b * 256);
            return;
        case 12:
            if (n % 256) break;
            for (int64_t b = 0; b < n / 256; ++b) q4k(s + b * 144, dst + b * 256);
            return;
        case 11:
            if (n % 256) break;
            for (int64_t b = 0; b < n / 256; ++b) q3k(s + b * 110, dst + b * 256);
            return;
        case 13:
            if (n % 256) break;
            for (int64_t b = 0; b < n / 256; ++b) q5k(s + b * 176, dst + b * 256);
            return;
        case 14:
            if (n % 256) break;
            for (int64_t b = 0; b < n / 256; ++b) q6k(s + b * 210, dst + b * 256);
            return;
        case GGML_FQ4:
            if (n < 0 || n % 256) break;
            for (int64_t b = 0; b < n / 256; ++b) {
                const uint8_t * blk = s + b * 132;
                const float sc = half_to_float(uint16_t(blk[0] | (blk[1] << 8)));
                const float off = half_to_float(uint16_t(blk[2] | (blk[3] << 8)));
                float * out = dst + b * 256;
                for (int j = 0; j < 128; ++j) {
                    const uint8_t q = blk[4 + j];
                    out[2 * j]     = (float(q & 0x0Fu) + off) * sc;
                    out[2 * j + 1] = (float(q >> 4) + off) * sc;
                }
            }
            return;
    }
    if (const auto it = host_dequants().find(type); it != host_dequants().end()) { it->second(src, dst, n); return; }
    throw std::runtime_error("dequantize_host: unsupported type " + std::to_string(type));
}

void register_host_dequant(uint32_t type, HostDequant f) { host_dequants()[type] = std::move(f); }
void register_host_dequant_rows(uint32_t type, HostDequantRows f) { host_dequant_rows()[type] = std::move(f); }

} // namespace tqllm

namespace tqllm {
void dequantize_host_rows(uint32_t type, const void * src, size_t src_bytes, float * dst, int64_t rows, int64_t cols) {
    if (const auto it = host_dequant_rows().find(type); it != host_dequant_rows().end()) {
        it->second(src, src_bytes, dst, rows, cols);
        return;
    }
    dequantize_host_rows(type, src, dst, rows, cols);
}

void dequantize_host_rows(uint32_t type, const void * src, float * dst, int64_t rows, int64_t cols) {
    if (host_dequant_rows().find(type) != host_dequant_rows().end()) {
        throw std::runtime_error("dequantize_host_rows: type " + std::to_string(type) + " requires source byte length");
    }
    if (type != GGML_MXFP8) { dequantize_host(type, src, dst, rows * cols); return; }
    if (cols % 32) throw std::runtime_error("dequantize_host_rows: MXFP8 cols must be a multiple of 32");
    const auto * s = static_cast<const uint8_t *>(src);
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t * row = s + r * (cols + cols / 32);
        for (int64_t c = 0; c < cols; ++c) {
            dst[r * cols + c] = e4m3_to_float(row[c]) * std::ldexp(1.0f, int(row[cols + c / 32]) - 127);
        }
    }
}
}  // namespace tqllm
