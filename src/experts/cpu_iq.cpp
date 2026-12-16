// Exact FP32-activation CPU matmul for bank-packed GGUF IQ / Q2_K / Q3_K / NVFP4G expert layouts (see cpu_iq.hpp).
// Layouts match WeightFormat::load_into() in src/formats/weight/q4.cpp and dequantization in src/formats/weight/dequant.cpp.
#include "cpu_iq.hpp"

#include "gguf.hpp"

#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(__x86_64__) && !defined(_MSC_VER)
#include <immintrin.h>
#define TQ_IQ_X86 1
#endif

namespace tqllm { namespace cpu {
namespace {

const uint64_t kIq2XxsGrid[256] = {
#include "iq2xxs_grid.inc"
};
const uint64_t kIq2XsGrid[512] = {
#include "iq2xs_grid.inc"
};
const uint64_t kIq2SGrid[1024] = {
#include "iq2s_grid.inc"
};
const uint32_t kIq3XxsGrid[256] = {
#include "iq3xxs_grid.inc"
};
const uint32_t kIq3SGrid[512] = {
#include "iq3s_grid.inc"
};
const uint64_t kIq1SGrid[2048] = {
#include "iq1s_grid.inc"
};
const uint8_t kSignsIq2Xs[128] = {
#include "ksigns_iq2xs.inc"
};
alignas(16) const int8_t kValuesIq4Nl[16] = {
#include "kvalues_iq4nl.inc"
};
alignas(16) const int8_t kNvfp4Codes2x[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// Precomputed half-scaled E4M3 table: 0.5 * e4m3_to_float(b), paired with kNvfp4Codes2x (= 2 * E2M1).
const std::array<float, 256> kE4M3HalfLut = [] {
    std::array<float, 256> t{};
    for (int b = 0; b < 256; ++b) {
        const int sg = b >> 7, e = (b >> 3) & 15, m = b & 7;
        const float v = (e == 15 && m == 7) ? NAN
                        : (e == 0 ? (float(m) / 8.0f) * std::ldexp(1.0f, -7)
                                  : (1.0f + float(m) / 8.0f) * std::ldexp(1.0f, e - 8));
        t[size_t(b)] = sg ? -v : v;
    }
    return t;
}();

inline uint16_t rd16(const uint8_t * p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint32_t rd32(const uint8_t * p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline float rd_f32(const uint8_t * p) { float v; std::memcpy(&v, p, 4); return v; }

inline float h2f_scalar(uint16_t h) {
    const uint32_t s = uint32_t(h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            int ee = -1;
            uint32_t mm = m;
            do { ++ee; mm <<= 1; } while (!(mm & 0x400u));
            f = s | (uint32_t(127 - 15 - ee) << 23) | ((mm & 0x3FFu) << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

// ---- Scalar helpers (shared exact reference for all 12 bank-packed formats) ----

inline void dot8_u8_signed_scalar(uint64_t g, uint8_t sg, const float * const * x, int m, int col, float * sub) {
    float w[8];
    for (int j = 0; j < 8; ++j) {
        const float mag = float((g >> (8 * j)) & 0xFFu);
        w[j] = (sg & (1u << j)) ? -mag : mag;
    }
    for (int t = 0; t < m; ++t) {
        const float * xt = x[t] + col;
        float s = sub[t];
        for (int j = 0; j < 8; ++j) s += w[j] * xt[j];
        sub[t] = s;
    }
}

inline void dot8_i8_delta_scalar(uint64_t g, float delta, const float * const * x, int m, int col, float * sub) {
    float w[8];
    for (int j = 0; j < 8; ++j) w[j] = float(int8_t((g >> (8 * j)) & 0xFFu)) + delta;
    for (int t = 0; t < m; ++t) {
        const float * xt = x[t] + col;
        float s = sub[t];
        for (int j = 0; j < 8; ++j) s += w[j] * xt[j];
        sub[t] = s;
    }
}

inline void dot16_nib_scalar(const uint8_t * wb, const int8_t * lut, const float * const * x, int m, int col, float * sub) {
    float w[16];
    for (int j = 0; j < 8; ++j) {
        const uint8_t v = wb[j];
        w[2 * j] = float(lut[v & 0x0Fu]);
        w[2 * j + 1] = float(lut[v >> 4]);
    }
    for (int t = 0; t < m; ++t) {
        const float * xt = x[t] + col;
        float s = sub[t];
        for (int j = 0; j < 16; ++j) s += w[j] * xt[j];
        sub[t] = s;
    }
}

// Process rows [r0, r1) for chunk of m_chunk tokens (stack-sized accumulators).
constexpr int kScalarChunk = 8;

void scalar_chunk(uint32_t type, const uint8_t * W, const uint8_t * aux, int cols,
                  const float * const * x, int m, int r0, int r1, float * const * y) {
    const int64_t rb = iq_bank_row_bytes(type, cols);
    const int64_t ab = iq_bank_aux_row_bytes(type, cols);
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rw = W + int64_t(r) * rb;
        const uint8_t * ra = aux + int64_t(r) * ab;
        float acc[kScalarChunk] = {};
        switch (type) {
            case GGML_IQ2_XXS: {
                const int nb = cols / 256;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t * wb = rw + int64_t(b) * 64;
                    const float d = h2f_scalar(rd16(ra + int64_t(b) * 4));
                    for (int ib = 0; ib < 8; ++ib) {
                        const uint32_t a0 = rd32(wb + ib * 8);
                        const uint32_t a1 = rd32(wb + ib * 8 + 4);
                        const float db = d * (0.5f + float(a1 >> 28)) * 0.25f;
                        float sub[kScalarChunk] = {};
                        for (int l = 0; l < 4; ++l) {
                            const uint64_t g = kIq2XxsGrid[(a0 >> (8 * l)) & 0xFFu];
                            const uint8_t sg = kSignsIq2Xs[(a1 >> (7 * l)) & 127u];
                            dot8_u8_signed_scalar(g, sg, x, m, b * 256 + ib * 32 + l * 8, sub);
                        }
                        for (int t = 0; t < m; ++t) acc[t] += db * sub[t];
                    }
                }
                break;
            }
            case GGML_IQ2_XS: {
                const int nb = cols / 256;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t * wb = rw + int64_t(b) * 64;
                    const uint8_t * ap = ra + int64_t(b) * 12;
                    const float d = h2f_scalar(rd16(ap));
                    const uint8_t * sc = ap + 4;
                    for (int ib = 0; ib < 8; ++ib) {
                        const float db[2] = {d * (0.5f + float(sc[ib] & 0xFu)) * 0.25f,
                                             d * (0.5f + float(sc[ib] >> 4)) * 0.25f};
                        for (int h = 0; h < 2; ++h) {
                            float sub[kScalarChunk] = {};
                            for (int l = 0; l < 2; ++l) {
                                const uint16_t q = rd16(wb + ib * 8 + (h * 2 + l) * 2);
                                dot8_u8_signed_scalar(kIq2XsGrid[q & 511u], kSignsIq2Xs[q >> 9],
                                                      x, m, b * 256 + ib * 32 + (h * 2 + l) * 8, sub);
                            }
                            for (int t = 0; t < m; ++t) acc[t] += db[h] * sub[t];
                        }
                    }
                }
                break;
            }
            case GGML_IQ2_S: {
                const int nb = cols / 256;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t * wb = rw + int64_t(b) * 64;
                    const uint8_t * ap = ra + int64_t(b) * 20;
                    const float d = h2f_scalar(rd16(ap));
                    const uint8_t * qh = ap + 2, * sc = ap + 10;
                    for (int ib = 0; ib < 8; ++ib) {
                        const float db[2] = {d * (0.5f + float(sc[ib] & 0xFu)) * 0.25f,
                                             d * (0.5f + float(sc[ib] >> 4)) * 0.25f};
                        const uint32_t qhb = qh[ib];
                        const uint8_t * qs = wb + ib * 8;
                        const uint8_t * sg = qs + 4;
                        for (int h = 0; h < 2; ++h) {
                            float sub[kScalarChunk] = {};
                            for (int l = 0; l < 2; ++l) {
                                const int li = h * 2 + l;
                                const uint32_t idx = qs[li] | ((qhb << (8 - 2 * li)) & 0x300u);
                                dot8_u8_signed_scalar(kIq2SGrid[idx], sg[li], x, m, b * 256 + ib * 32 + li * 8, sub);
                            }
                            for (int t = 0; t < m; ++t) acc[t] += db[h] * sub[t];
                        }
                    }
                }
                break;
            }
            case GGML_IQ3_XXS: {
                const int nb = cols / 256;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t * wb = rw + int64_t(b) * 96;
                    const float d = h2f_scalar(rd16(ra + int64_t(b) * 4));
                    for (int ib = 0; ib < 8; ++ib) {
                        const uint8_t * qs = wb + ib * 12;
                        const uint32_t a = rd32(qs + 8);
                        const float db = d * (0.5f + float(a >> 28)) * 0.5f;
                        float sub[kScalarChunk] = {};
                        for (int l = 0; l < 4; ++l) {
                            const uint64_t g = uint64_t(kIq3XxsGrid[qs[2 * l]]) |
                                               (uint64_t(kIq3XxsGrid[qs[2 * l + 1]]) << 32);
                            const uint8_t sg = kSignsIq2Xs[(a >> (7 * l)) & 127u];
                            dot8_u8_signed_scalar(g, sg, x, m, b * 256 + ib * 32 + l * 8, sub);
                        }
                        for (int t = 0; t < m; ++t) acc[t] += db * sub[t];
                    }
                }
                break;
            }
            case GGML_IQ3_S: {
                const int nb = cols / 256;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t * wb = rw + int64_t(b) * 96;
                    const uint8_t * ap = ra + int64_t(b) * 16;
                    const float d = h2f_scalar(rd16(ap));
                    const uint8_t * qh = ap + 2, * sc = ap + 10;
                    for (int ib = 0; ib < 8; ++ib) {
                        const float db = d * float(1 + 2 * ((sc[ib >> 1] >> (4 * (ib & 1))) & 0xFu));
                        const uint32_t qhb = qh[ib];
                        const uint8_t * qs = wb + ib * 12;
                        const uint8_t * sg = qs + 8;
                        float sub[kScalarChunk] = {};
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t g0 = kIq3SGrid[qs[2 * l] | (((qhb >> (2 * l)) & 1u) << 8)];
                            const uint32_t g1 = kIq3SGrid[qs[2 * l + 1] | (((qhb >> (2 * l + 1)) & 1u) << 8)];
                            const uint64_t g = uint64_t(g0) | (uint64_t(g1) << 32);
                            dot8_u8_signed_scalar(g, sg[l], x, m, b * 256 + ib * 32 + l * 8, sub);
                        }
                        for (int t = 0; t < m; ++t) acc[t] += db * sub[t];
                    }
                }
                break;
            }
            case GGML_IQ1_S: {
                const int nb = cols / 256;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t * wb = rw + int64_t(b) * 32;
                    const uint8_t * ap = ra + int64_t(b) * 20;
                    const float d = h2f_scalar(rd16(ap));
                    for (int ib = 0; ib < 8; ++ib) {
                        const uint16_t qh = rd16(ap + 2 + 2 * ib);
                        const float dl = d * float(2 * ((qh >> 12) & 7) + 1);
                        const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
                        const uint8_t * qs = wb + ib * 4;
                        float sub[kScalarChunk] = {};
                        for (int l = 0; l < 4; ++l) {
                            const uint64_t g = kIq1SGrid[qs[l] | (((qh >> (3 * l)) & 7u) << 8)];
                            dot8_i8_delta_scalar(g, delta, x, m, b * 256 + ib * 32 + l * 8, sub);
                        }
                        for (int t = 0; t < m; ++t) acc[t] += dl * sub[t];
                    }
                }
                break;
            }
            case GGML_IQ1_M: {
                const int nb = cols / 256;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t * wb = rw + int64_t(b) * 32;
                    const uint8_t * ap = ra + int64_t(b) * 24;
                    const uint16_t sc[4] = {rd16(ap + 16), rd16(ap + 18), rd16(ap + 20), rd16(ap + 22)};
                    const uint16_t u = uint16_t((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                                ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
                    const float d = h2f_scalar(u);
                    for (int ib = 0; ib < 8; ++ib) {
                        const uint8_t * qs = wb + ib * 4;
                        const uint8_t * qh = ap + ib * 2;
                        const float dl[2] = {d * float(2 * ((sc[ib >> 1] >> (6 * (ib & 1) + 0)) & 7) + 1),
                                             d * float(2 * ((sc[ib >> 1] >> (6 * (ib & 1) + 3)) & 7) + 1)};
                        const uint16_t idx[4] = {uint16_t(qs[0] | ((qh[0] << 8) & 0x700u)),
                                                 uint16_t(qs[1] | ((qh[0] << 4) & 0x700u)),
                                                 uint16_t(qs[2] | ((qh[1] << 8) & 0x700u)),
                                                 uint16_t(qs[3] | ((qh[1] << 4) & 0x700u))};
                        const float delta[4] = {(qh[0] & 0x08u) ? -0.125f : 0.125f, (qh[0] & 0x80u) ? -0.125f : 0.125f,
                                                (qh[1] & 0x08u) ? -0.125f : 0.125f, (qh[1] & 0x80u) ? -0.125f : 0.125f};
                        for (int h = 0; h < 2; ++h) {
                            float sub[kScalarChunk] = {};
                            for (int l = 0; l < 2; ++l) {
                                const int li = h * 2 + l;
                                dot8_i8_delta_scalar(kIq1SGrid[idx[li]], delta[li],
                                                     x, m, b * 256 + ib * 32 + li * 8, sub);
                            }
                            for (int t = 0; t < m; ++t) acc[t] += dl[h] * sub[t];
                        }
                    }
                }
                break;
            }
            case GGML_Q2_K: {
                const int nb = cols / 256;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t * wb = rw + int64_t(b) * 64;
                    const uint8_t * ap = ra + int64_t(b) * 20;
                    const float d = h2f_scalar(rd16(ap + 16));
                    const float dmin = h2f_scalar(rd16(ap + 18));
                    for (int g = 0; g < 16; ++g) {
                        const uint32_t word = rd32(wb + g * 4);
                        const float dl = d * float(ap[g] & 0xFu);
                        const float ml = dmin * float(ap[g] >> 4);
                        float w[16];
                        for (int ei = 0; ei < 16; ++ei) w[ei] = float((word >> (2 * ei)) & 3u);
                        const int col = b * 256 + g * 16;
                        for (int t = 0; t < m; ++t) {
                            const float * xt = x[t] + col;
                            float s = 0.0f, xs = 0.0f;
                            for (int ei = 0; ei < 16; ++ei) {
                                s += w[ei] * xt[ei];
                                xs += xt[ei];
                            }
                            acc[t] += dl * s - ml * xs;
                        }
                    }
                }
                break;
            }
            case GGML_Q3_K: {
                const int nb = cols / 256;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t * wb = rw + int64_t(b) * 96;
                    const uint8_t * ap = ra + int64_t(b) * 20;
                    const auto * sc = reinterpret_cast<const int8_t *>(ap);
                    const float d = h2f_scalar(rd16(ap + 16));
                    for (int ib = 0; ib < 8; ++ib) {
                        const uint8_t * o = wb + ib * 12;
                        for (int g = 0; g < 2; ++g) {
                            const float dl = d * float(sc[2 * ib + g]);
                            float w[16];
                            for (int u = 0; u < 4; ++u)
                                for (int jj = 0; jj < 4; ++jj) {
                                    const int c = ((o[g * 4 + jj] >> (2 * u)) & 3) |
                                                  (((o[8 + jj] >> (u + 4 * g)) & 1) << 2);
                                    w[u * 4 + jj] = float(c - 4);
                                }
                            const int col = b * 256 + ib * 32 + g * 16;
                            for (int t = 0; t < m; ++t) {
                                const float * xt = x[t] + col;
                                float s = 0.0f;
                                for (int ei = 0; ei < 16; ++ei) s += w[ei] * xt[ei];
                                acc[t] += dl * s;
                            }
                        }
                    }
                }
                break;
            }
            case GGML_IQ4_NL: {
                const int nb = cols / 32;
                for (int b = 0; b < nb; ++b) {
                    const float d = h2f_scalar(rd16(ra + int64_t(b) * 2));
                    const uint8_t * wb = rw + int64_t(b) * 16;
                    float sub[kScalarChunk] = {};
                    dot16_nib_scalar(wb, kValuesIq4Nl, x, m, b * 32, sub);
                    dot16_nib_scalar(wb + 8, kValuesIq4Nl, x, m, b * 32 + 16, sub);
                    for (int t = 0; t < m; ++t) acc[t] += d * sub[t];
                }
                break;
            }
            case GGML_IQ4_XS: {
                const int nb = cols / 256;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t * wb = rw + int64_t(b) * 128;
                    const uint8_t * ap = ra + int64_t(b) * 8;
                    const float d = h2f_scalar(rd16(ap));
                    const uint16_t sh = rd16(ap + 2);
                    const uint8_t * sl = ap + 4;
                    for (int ib = 0; ib < 8; ++ib) {
                        const int ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
                        const float dl = d * float(ls - 32);
                        float sub[kScalarChunk] = {};
                        dot16_nib_scalar(wb + ib * 16, kValuesIq4Nl, x, m, b * 256 + ib * 32, sub);
                        dot16_nib_scalar(wb + ib * 16 + 8, kValuesIq4Nl, x, m, b * 256 + ib * 32 + 16, sub);
                        for (int t = 0; t < m; ++t) acc[t] += dl * sub[t];
                    }
                }
                break;
            }
            case GGML_NVFP4G: {
                const int ng = cols / 16;
                const float gscale = rd_f32(ra + ng);
                for (int g = 0; g < ng; ++g) {
                    const float d = gscale * kE4M3HalfLut[ra[g]];
                    float sub[kScalarChunk] = {};
                    dot16_nib_scalar(rw + int64_t(g) * 8, kNvfp4Codes2x, x, m, g * 16, sub);
                    for (int t = 0; t < m; ++t) acc[t] += d * sub[t];
                }
                break;
            }
            default:
                throw std::invalid_argument("cpu_iq: unsupported bank format " + std::to_string(type));
        }
        for (int t = 0; t < m; ++t) y[t][r - r0] = acc[t];
    }
}

#ifdef TQ_IQ_X86

// 32-byte-aligned FP32 grid LUTs + sign XOR masks (L1D-resident) so AVX2 inner loops decode 8 weights in
// 2 instructions (vmovaps + vxorps [mem]) instead of vmovq + vpmovzxbd + vcvtdq2ps + sign-table + shift.
struct alignas(16) Float4 { float v[4]; };
struct alignas(32) Float8 { float v[8]; };
struct alignas(32) Mask8  { uint32_t v[8]; };

const std::array<Mask8, 256> kSignMask8 = [] {
    std::array<Mask8, 256> t{};
    for (size_t sg = 0; sg < 256; ++sg)
        for (int j = 0; j < 8; ++j)
            t[sg].v[j] = ((sg >> j) & 1u) ? 0x80000000u : 0u;
    return t;
}();

// 4 KiB direct 7-bit sign-index -> AVX2 sign-flip mask (eliminates kSignsIq2Xs indirection in IQ2_XXS/IQ2_XS/IQ3_XXS).
const std::array<Mask8, 128> kSignMaskIq2Xs = [] {
    std::array<Mask8, 128> t{};
    for (size_t i = 0; i < 128; ++i) {
        const uint8_t sg = kSignsIq2Xs[i];
        for (int j = 0; j < 8; ++j)
            t[i].v[j] = ((sg >> j) & 1u) ? 0x80000000u : 0u;
    }
    return t;
}();

const std::array<Float8, 256> kIq2XxsGridF32 = [] {
    std::array<Float8, 256> t{};
    for (size_t i = 0; i < 256; ++i) {
        const uint64_t g = kIq2XxsGrid[i];
        for (int j = 0; j < 8; ++j) t[i].v[j] = float((g >> (8 * j)) & 0xFFu);
    }
    return t;
}();

const std::array<Float8, 512> kIq2XsGridF32 = [] {
    std::array<Float8, 512> t{};
    for (size_t i = 0; i < 512; ++i) {
        const uint64_t g = kIq2XsGrid[i];
        for (int j = 0; j < 8; ++j) t[i].v[j] = float((g >> (8 * j)) & 0xFFu);
    }
    return t;
}();

const std::array<Float8, 1024> kIq2SGridF32 = [] {
    std::array<Float8, 1024> t{};
    for (size_t i = 0; i < 1024; ++i) {
        const uint64_t g = kIq2SGrid[i];
        for (int j = 0; j < 8; ++j) t[i].v[j] = float((g >> (8 * j)) & 0xFFu);
    }
    return t;
}();

const std::array<Float4, 256> kIq3XxsGridF32 = [] {
    std::array<Float4, 256> t{};
    for (size_t i = 0; i < 256; ++i) {
        const uint32_t g = kIq3XxsGrid[i];
        for (int j = 0; j < 4; ++j) t[i].v[j] = float((g >> (8 * j)) & 0xFFu);
    }
    return t;
}();

const std::array<Float4, 512> kIq3SGridF32 = [] {
    std::array<Float4, 512> t{};
    for (size_t i = 0; i < 512; ++i) {
        const uint32_t g = kIq3SGrid[i];
        for (int j = 0; j < 4; ++j) t[i].v[j] = float((g >> (8 * j)) & 0xFFu);
    }
    return t;
}();

__attribute__((target("avx2,fma,f16c"), always_inline))
inline float h2f_avx2(const uint8_t * p) { return _cvtsh_ss(rd16(p)); }

__attribute__((target("avx2,fma,f16c"), always_inline))
inline float iq1m_decode_d_avx2(const uint8_t * ap, uint16_t sc[4]) {
    sc[0] = rd16(ap + 16); sc[1] = rd16(ap + 18); sc[2] = rd16(ap + 20); sc[3] = rd16(ap + 22);
    const uint16_t u = uint16_t((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
    return _cvtsh_ss(u);
}

__attribute__((target("avx2,fma,f16c"), always_inline))
inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}

__attribute__((target("avx2,fma,f16c"), always_inline))
inline __m256 xor_sign8_avx2(__m256 mag, uint8_t sg) {
    return _mm256_xor_ps(mag, _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i *>(kSignMask8[sg].v))));
}

__attribute__((target("avx2,fma,f16c"), always_inline))
inline __m256 xor_sign7_avx2(__m256 mag, uint32_t sidx) {
    return _mm256_xor_ps(mag, _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i *>(kSignMaskIq2Xs[sidx].v))));
}

__attribute__((target("avx2,fma,f16c"), always_inline))
inline __m256 load_i8_f32_avx2(const uint64_t * ptr) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(ptr))));
}

__attribute__((target("avx2,fma,f16c"), always_inline))
inline __m256 load_iq3_f32_avx2(const Float4 * grid, uint32_t i0, uint32_t i1) {
    return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(grid[i0].v)), _mm_load_ps(grid[i1].v), 1);
}

template <int N, bool First = false>
__attribute__((target("avx2,fma,f16c"), always_inline))
inline void dot8_w_avx2(__m256 w, const float * const * x, int col, __m256 (&sub)[N]) {
    if constexpr (First) {
        for (int t = 0; t < N; ++t) sub[t] = _mm256_mul_ps(w, _mm256_loadu_ps(x[t] + col));
    } else {
        for (int t = 0; t < N; ++t) sub[t] = _mm256_fmadd_ps(w, _mm256_loadu_ps(x[t] + col), sub[t]);
    }
}

template <int N>
__attribute__((target("avx2,fma,f16c"), always_inline))
inline void dot16_i8vec_avx2(__m128i w16, const float * const * x, int col, __m256 (&sub)[N]) {
    const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w16));
    const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w16, 8)));
    for (int t = 0; t < N; ++t) {
        sub[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x[t] + col), sub[t]);
        sub[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x[t] + col + 8), sub[t]);
    }
}

template <int N>
__attribute__((target("avx2,fma,f16c"), always_inline))
inline void flush_sub(__m256 (&acc)[N], __m256 (&sub)[N], float scale) {
    const __m256 vs = _mm256_set1_ps(scale);
    for (int t = 0; t < N; ++t) acc[t] = _mm256_fmadd_ps(vs, sub[t], acc[t]);
}

template <int N>
__attribute__((target("avx2,fma,f16c")))
void iq2xxs_avx2(const uint8_t * W, const uint8_t * aux, int cols,
                 const float * const * x, int r0, int r1, float * const * y) {
    const int nb = cols / 256;
    const int64_t rb = int64_t(nb) * 64;
    const int64_t ab = int64_t(nb) * 4;
    const Float8 * grid = kIq2XxsGridF32.data();
    int r = r0;
    if constexpr (N == 1) {
        const float * x0 = x[0];
        float * y0 = y[0];
        for (; r + 2 <= r1; r += 2) {
            const uint8_t * rw0 = W + int64_t(r + 0) * rb, * ra0 = aux + int64_t(r + 0) * ab;
            const uint8_t * rw1 = W + int64_t(r + 1) * rb, * ra1 = aux + int64_t(r + 1) * ab;
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const uint8_t * wb0 = rw0 + int64_t(b) * 64, * wb1 = rw1 + int64_t(b) * 64;
                const float d0 = h2f_avx2(ra0 + int64_t(b) * 4) * 0.25f;
                const float d1 = h2f_avx2(ra1 + int64_t(b) * 4) * 0.25f;
                for (int ib = 0; ib < 8; ++ib) {
                    const uint32_t a0_0 = rd32(wb0 + ib * 8), a1_0 = rd32(wb0 + ib * 8 + 4);
                    const uint32_t a0_1 = rd32(wb1 + ib * 8), a1_1 = rd32(wb1 + ib * 8 + 4);
                    const float * xb = x0 + b * 256 + ib * 32;
                    __m256 s0, s1;
                    {
                        const __m256 xv = _mm256_loadu_ps(xb);
                        s0 = _mm256_mul_ps(xor_sign7_avx2(_mm256_load_ps(grid[a0_0 & 0xFFu].v), a1_0 & 127u), xv);
                        s1 = _mm256_mul_ps(xor_sign7_avx2(_mm256_load_ps(grid[a0_1 & 0xFFu].v), a1_1 & 127u), xv);
                    }
                    for (int l = 1; l < 4; ++l) {
                        const __m256 xv = _mm256_loadu_ps(xb + l * 8);
                        s0 = _mm256_fmadd_ps(xor_sign7_avx2(_mm256_load_ps(grid[(a0_0 >> (8 * l)) & 0xFFu].v), (a1_0 >> (7 * l)) & 127u), xv, s0);
                        s1 = _mm256_fmadd_ps(xor_sign7_avx2(_mm256_load_ps(grid[(a0_1 >> (8 * l)) & 0xFFu].v), (a1_1 >> (7 * l)) & 127u), xv, s1);
                    }
                    acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0 * (0.5f + float(a1_0 >> 28))), s0, acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1 * (0.5f + float(a1_1 >> 28))), s1, acc1);
                }
            }
            y0[r - r0 + 0] = hsum256_ps(acc0);
            y0[r - r0 + 1] = hsum256_ps(acc1);
        }
    }
    for (; r < r1; ++r) {
        const uint8_t * rw = W + int64_t(r) * rb;
        const uint8_t * ra = aux + int64_t(r) * ab;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * wb = rw + int64_t(b) * 64;
            const float d = h2f_avx2(ra + int64_t(b) * 4) * 0.25f;
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t a0 = rd32(wb + ib * 8);
                const uint32_t a1 = rd32(wb + ib * 8 + 4);
                const float db = d * (0.5f + float(a1 >> 28));
                __m256 sub[N];
                dot8_w_avx2<N, true>(xor_sign7_avx2(_mm256_load_ps(grid[a0 & 0xFFu].v), a1 & 127u),
                                     x, b * 256 + ib * 32, sub);
                for (int l = 1; l < 4; ++l) {
                    dot8_w_avx2<N>(xor_sign7_avx2(_mm256_load_ps(grid[(a0 >> (8 * l)) & 0xFFu].v),
                                                  (a1 >> (7 * l)) & 127u),
                                   x, b * 256 + ib * 32 + l * 8, sub);
                }
                flush_sub<N>(acc, sub, db);
            }
        }
        for (int t = 0; t < N; ++t) y[t][r - r0] = hsum256_ps(acc[t]);
    }
}

template <int N>
__attribute__((target("avx2,fma,f16c")))
void iq2xs_avx2(const uint8_t * W, const uint8_t * aux, int cols,
                const float * const * x, int r0, int r1, float * const * y) {
    const int nb = cols / 256;
    const int64_t rb = int64_t(nb) * 64;
    const int64_t ab = int64_t(nb) * 12;
    const Float8 * grid = kIq2XsGridF32.data();
    int r = r0;
    if constexpr (N == 1) {
        const float * x0 = x[0];
        float * y0 = y[0];
        for (; r + 2 <= r1; r += 2) {
            const uint8_t * rw0 = W + int64_t(r + 0) * rb, * ra0 = aux + int64_t(r + 0) * ab;
            const uint8_t * rw1 = W + int64_t(r + 1) * rb, * ra1 = aux + int64_t(r + 1) * ab;
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const uint8_t * wb0 = rw0 + int64_t(b) * 64, * ap0 = ra0 + int64_t(b) * 12;
                const uint8_t * wb1 = rw1 + int64_t(b) * 64, * ap1 = ra1 + int64_t(b) * 12;
                const float d0 = h2f_avx2(ap0) * 0.25f, d1 = h2f_avx2(ap1) * 0.25f;
                const uint8_t * sc0 = ap0 + 4, * sc1 = ap1 + 4;
                for (int ib = 0; ib < 8; ++ib) {
                    const float * xb = x0 + b * 256 + ib * 32;
                    for (int h = 0; h < 2; ++h) {
                        const int li0 = h * 2, li1 = h * 2 + 1;
                        const uint16_t qa0 = rd16(wb0 + ib * 8 + li0 * 2), qb0 = rd16(wb0 + ib * 8 + li1 * 2);
                        const uint16_t qa1 = rd16(wb1 + ib * 8 + li0 * 2), qb1 = rd16(wb1 + ib * 8 + li1 * 2);
                        const __m256 xva = _mm256_loadu_ps(xb + li0 * 8);
                        __m256 s0 = _mm256_mul_ps(xor_sign7_avx2(_mm256_load_ps(grid[qa0 & 511u].v), qa0 >> 9), xva);
                        __m256 s1 = _mm256_mul_ps(xor_sign7_avx2(_mm256_load_ps(grid[qa1 & 511u].v), qa1 >> 9), xva);
                        const __m256 xvb = _mm256_loadu_ps(xb + li1 * 8);
                        s0 = _mm256_fmadd_ps(xor_sign7_avx2(_mm256_load_ps(grid[qb0 & 511u].v), qb0 >> 9), xvb, s0);
                        s1 = _mm256_fmadd_ps(xor_sign7_avx2(_mm256_load_ps(grid[qb1 & 511u].v), qb1 >> 9), xvb, s1);
                        const int sh = h * 4;
                        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0 * (0.5f + float((sc0[ib] >> sh) & 0xFu))), s0, acc0);
                        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1 * (0.5f + float((sc1[ib] >> sh) & 0xFu))), s1, acc1);
                    }
                }
            }
            y0[r - r0 + 0] = hsum256_ps(acc0);
            y0[r - r0 + 1] = hsum256_ps(acc1);
        }
    }
    for (; r < r1; ++r) {
        const uint8_t * rw = W + int64_t(r) * rb;
        const uint8_t * ra = aux + int64_t(r) * ab;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * wb = rw + int64_t(b) * 64;
            const uint8_t * ap = ra + int64_t(b) * 12;
            const float d = h2f_avx2(ap) * 0.25f;
            const uint8_t * sc = ap + 4;
            for (int ib = 0; ib < 8; ++ib) {
                const float db[2] = {d * (0.5f + float(sc[ib] & 0xFu)),
                                     d * (0.5f + float(sc[ib] >> 4))};
                for (int h = 0; h < 2; ++h) {
                    const uint16_t qa = rd16(wb + ib * 8 + (h * 2) * 2);
                    const uint16_t qb = rd16(wb + ib * 8 + (h * 2 + 1) * 2);
                    __m256 sub[N];
                    dot8_w_avx2<N, true>(xor_sign7_avx2(_mm256_load_ps(grid[qa & 511u].v), qa >> 9),
                                         x, b * 256 + ib * 32 + (h * 2) * 8, sub);
                    dot8_w_avx2<N>(xor_sign7_avx2(_mm256_load_ps(grid[qb & 511u].v), qb >> 9),
                                   x, b * 256 + ib * 32 + (h * 2 + 1) * 8, sub);
                    flush_sub<N>(acc, sub, db[h]);
                }
            }
        }
        for (int t = 0; t < N; ++t) y[t][r - r0] = hsum256_ps(acc[t]);
    }
}

template <int N>
__attribute__((target("avx2,fma,f16c")))
void iq2s_avx2(const uint8_t * W, const uint8_t * aux, int cols,
               const float * const * x, int r0, int r1, float * const * y) {
    const int nb = cols / 256;
    const int64_t rb = int64_t(nb) * 64;
    const int64_t ab = int64_t(nb) * 20;
    const Float8 * grid = kIq2SGridF32.data();
    int r = r0;
    if constexpr (N == 1) {
        const float * x0 = x[0];
        float * y0 = y[0];
        for (; r + 2 <= r1; r += 2) {
            const uint8_t * rw0 = W + int64_t(r + 0) * rb, * ra0 = aux + int64_t(r + 0) * ab;
            const uint8_t * rw1 = W + int64_t(r + 1) * rb, * ra1 = aux + int64_t(r + 1) * ab;
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const uint8_t * wb0 = rw0 + int64_t(b) * 64, * ap0 = ra0 + int64_t(b) * 20;
                const uint8_t * wb1 = rw1 + int64_t(b) * 64, * ap1 = ra1 + int64_t(b) * 20;
                const float d0 = h2f_avx2(ap0) * 0.25f, d1 = h2f_avx2(ap1) * 0.25f;
                const uint8_t * qh0 = ap0 + 2, * sc0 = ap0 + 10;
                const uint8_t * qh1 = ap1 + 2, * sc1 = ap1 + 10;
                for (int ib = 0; ib < 8; ++ib) {
                    const uint32_t qhb0 = qh0[ib], qhb1 = qh1[ib];
                    const uint8_t * qs0 = wb0 + ib * 8, * qs1 = wb1 + ib * 8;
                    const float * xb = x0 + b * 256 + ib * 32;
                    for (int h = 0; h < 2; ++h) {
                        const int li0 = h * 2, li1 = h * 2 + 1;
                        const int s_a = 8 - 2 * li0, s_b = 8 - 2 * li1;
                        const __m256 xva = _mm256_loadu_ps(xb + li0 * 8);
                        __m256 s0 = _mm256_mul_ps(xor_sign8_avx2(_mm256_load_ps(grid[qs0[li0] | ((qhb0 << s_a) & 0x300u)].v), qs0[4 + li0]), xva);
                        __m256 s1 = _mm256_mul_ps(xor_sign8_avx2(_mm256_load_ps(grid[qs1[li0] | ((qhb1 << s_a) & 0x300u)].v), qs1[4 + li0]), xva);
                        const __m256 xvb = _mm256_loadu_ps(xb + li1 * 8);
                        s0 = _mm256_fmadd_ps(xor_sign8_avx2(_mm256_load_ps(grid[qs0[li1] | ((qhb0 << s_b) & 0x300u)].v), qs0[4 + li1]), xvb, s0);
                        s1 = _mm256_fmadd_ps(xor_sign8_avx2(_mm256_load_ps(grid[qs1[li1] | ((qhb1 << s_b) & 0x300u)].v), qs1[4 + li1]), xvb, s1);
                        const int sh = h * 4;
                        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0 * (0.5f + float((sc0[ib] >> sh) & 0xFu))), s0, acc0);
                        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1 * (0.5f + float((sc1[ib] >> sh) & 0xFu))), s1, acc1);
                    }
                }
            }
            y0[r - r0 + 0] = hsum256_ps(acc0);
            y0[r - r0 + 1] = hsum256_ps(acc1);
        }
    }
    for (; r < r1; ++r) {
        const uint8_t * rw = W + int64_t(r) * rb;
        const uint8_t * ra = aux + int64_t(r) * ab;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * wb = rw + int64_t(b) * 64;
            const uint8_t * ap = ra + int64_t(b) * 20;
            const float d = h2f_avx2(ap) * 0.25f;
            const uint8_t * qh = ap + 2, * sc = ap + 10;
            for (int ib = 0; ib < 8; ++ib) {
                const float db[2] = {d * (0.5f + float(sc[ib] & 0xFu)),
                                     d * (0.5f + float(sc[ib] >> 4))};
                const uint32_t qhb = qh[ib];
                const uint8_t * qs = wb + ib * 8;
                const uint8_t * sg = qs + 4;
                for (int h = 0; h < 2; ++h) {
                    const int li0 = h * 2, li1 = h * 2 + 1;
                    const uint32_t i0 = qs[li0] | ((qhb << (8 - 2 * li0)) & 0x300u);
                    const uint32_t i1 = qs[li1] | ((qhb << (8 - 2 * li1)) & 0x300u);
                    __m256 sub[N];
                    dot8_w_avx2<N, true>(xor_sign8_avx2(_mm256_load_ps(grid[i0].v), sg[li0]),
                                         x, b * 256 + ib * 32 + li0 * 8, sub);
                    dot8_w_avx2<N>(xor_sign8_avx2(_mm256_load_ps(grid[i1].v), sg[li1]),
                                   x, b * 256 + ib * 32 + li1 * 8, sub);
                    flush_sub<N>(acc, sub, db[h]);
                }
            }
        }
        for (int t = 0; t < N; ++t) y[t][r - r0] = hsum256_ps(acc[t]);
    }
}

template <int N>
__attribute__((target("avx2,fma,f16c")))
void iq3xxs_avx2(const uint8_t * W, const uint8_t * aux, int cols,
                 const float * const * x, int r0, int r1, float * const * y) {
    const int nb = cols / 256;
    const int64_t rb = int64_t(nb) * 96;
    const int64_t ab = int64_t(nb) * 4;
    const Float4 * grid = kIq3XxsGridF32.data();
    int r = r0;
    if constexpr (N == 1) {
        const float * x0 = x[0];
        float * y0 = y[0];
        for (; r + 2 <= r1; r += 2) {
            const uint8_t * rw0 = W + int64_t(r + 0) * rb, * ra0 = aux + int64_t(r + 0) * ab;
            const uint8_t * rw1 = W + int64_t(r + 1) * rb, * ra1 = aux + int64_t(r + 1) * ab;
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const uint8_t * wb0 = rw0 + int64_t(b) * 96, * wb1 = rw1 + int64_t(b) * 96;
                const float d0 = h2f_avx2(ra0 + int64_t(b) * 4) * 0.5f;
                const float d1 = h2f_avx2(ra1 + int64_t(b) * 4) * 0.5f;
                for (int ib = 0; ib < 8; ++ib) {
                    const uint8_t * qs0 = wb0 + ib * 12, * qs1 = wb1 + ib * 12;
                    const uint32_t a0 = rd32(qs0 + 8), a1 = rd32(qs1 + 8);
                    const float * xb = x0 + b * 256 + ib * 32;
                    __m256 s0, s1;
                    {
                        const __m256 xv = _mm256_loadu_ps(xb);
                        s0 = _mm256_mul_ps(xor_sign7_avx2(load_iq3_f32_avx2(grid, qs0[0], qs0[1]), a0 & 127u), xv);
                        s1 = _mm256_mul_ps(xor_sign7_avx2(load_iq3_f32_avx2(grid, qs1[0], qs1[1]), a1 & 127u), xv);
                    }
                    for (int l = 1; l < 4; ++l) {
                        const __m256 xv = _mm256_loadu_ps(xb + l * 8);
                        s0 = _mm256_fmadd_ps(xor_sign7_avx2(load_iq3_f32_avx2(grid, qs0[2 * l], qs0[2 * l + 1]), (a0 >> (7 * l)) & 127u), xv, s0);
                        s1 = _mm256_fmadd_ps(xor_sign7_avx2(load_iq3_f32_avx2(grid, qs1[2 * l], qs1[2 * l + 1]), (a1 >> (7 * l)) & 127u), xv, s1);
                    }
                    acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0 * (0.5f + float(a0 >> 28))), s0, acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1 * (0.5f + float(a1 >> 28))), s1, acc1);
                }
            }
            y0[r - r0 + 0] = hsum256_ps(acc0);
            y0[r - r0 + 1] = hsum256_ps(acc1);
        }
    }
    for (; r < r1; ++r) {
        const uint8_t * rw = W + int64_t(r) * rb;
        const uint8_t * ra = aux + int64_t(r) * ab;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * wb = rw + int64_t(b) * 96;
            const float d = h2f_avx2(ra + int64_t(b) * 4) * 0.5f;
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t * qs = wb + ib * 12;
                const uint32_t a = rd32(qs + 8);
                const float db = d * (0.5f + float(a >> 28));
                __m256 sub[N];
                dot8_w_avx2<N, true>(xor_sign7_avx2(load_iq3_f32_avx2(grid, qs[0], qs[1]), a & 127u),
                                     x, b * 256 + ib * 32, sub);
                for (int l = 1; l < 4; ++l) {
                    dot8_w_avx2<N>(xor_sign7_avx2(load_iq3_f32_avx2(grid, qs[2 * l], qs[2 * l + 1]),
                                                  (a >> (7 * l)) & 127u),
                                   x, b * 256 + ib * 32 + l * 8, sub);
                }
                flush_sub<N>(acc, sub, db);
            }
        }
        for (int t = 0; t < N; ++t) y[t][r - r0] = hsum256_ps(acc[t]);
    }
}

template <int N>
__attribute__((target("avx2,fma,f16c")))
void iq3s_avx2(const uint8_t * W, const uint8_t * aux, int cols,
               const float * const * x, int r0, int r1, float * const * y) {
    const int nb = cols / 256;
    const int64_t rb = int64_t(nb) * 96;
    const int64_t ab = int64_t(nb) * 16;
    const Float4 * grid = kIq3SGridF32.data();
    int r = r0;
    if constexpr (N == 1) {
        const float * x0 = x[0];
        float * y0 = y[0];
        for (; r + 2 <= r1; r += 2) {
            const uint8_t * rw0 = W + int64_t(r + 0) * rb, * ra0 = aux + int64_t(r + 0) * ab;
            const uint8_t * rw1 = W + int64_t(r + 1) * rb, * ra1 = aux + int64_t(r + 1) * ab;
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const uint8_t * wb0 = rw0 + int64_t(b) * 96, * ap0 = ra0 + int64_t(b) * 16;
                const uint8_t * wb1 = rw1 + int64_t(b) * 96, * ap1 = ra1 + int64_t(b) * 16;
                const float d0 = h2f_avx2(ap0), d1 = h2f_avx2(ap1);
                const uint8_t * qh0 = ap0 + 2, * sc0 = ap0 + 10;
                const uint8_t * qh1 = ap1 + 2, * sc1 = ap1 + 10;
                for (int ib = 0; ib < 8; ++ib) {
                    const uint32_t qhb0 = qh0[ib], qhb1 = qh1[ib];
                    const uint8_t * qs0 = wb0 + ib * 12, * qs1 = wb1 + ib * 12;
                    const float * xb = x0 + b * 256 + ib * 32;
                    __m256 s0, s1;
                    {
                        const __m256 xv = _mm256_loadu_ps(xb);
                        s0 = _mm256_mul_ps(xor_sign8_avx2(load_iq3_f32_avx2(grid, qs0[0] | ((qhb0 & 1u) << 8), qs0[1] | ((qhb0 & 2u) << 7)), qs0[8]), xv);
                        s1 = _mm256_mul_ps(xor_sign8_avx2(load_iq3_f32_avx2(grid, qs1[0] | ((qhb1 & 1u) << 8), qs1[1] | ((qhb1 & 2u) << 7)), qs1[8]), xv);
                    }
                    for (int l = 1; l < 4; ++l) {
                        const __m256 xv = _mm256_loadu_ps(xb + l * 8);
                        s0 = _mm256_fmadd_ps(xor_sign8_avx2(load_iq3_f32_avx2(grid, qs0[2 * l] | (((qhb0 >> (2 * l)) & 1u) << 8), qs0[2 * l + 1] | (((qhb0 >> (2 * l + 1)) & 1u) << 8)), qs0[8 + l]), xv, s0);
                        s1 = _mm256_fmadd_ps(xor_sign8_avx2(load_iq3_f32_avx2(grid, qs1[2 * l] | (((qhb1 >> (2 * l)) & 1u) << 8), qs1[2 * l + 1] | (((qhb1 >> (2 * l + 1)) & 1u) << 8)), qs1[8 + l]), xv, s1);
                    }
                    const int sh = 4 * (ib & 1);
                    const int si = ib >> 1;
                    acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0 * float(1 + 2 * ((sc0[si] >> sh) & 0xFu))), s0, acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1 * float(1 + 2 * ((sc1[si] >> sh) & 0xFu))), s1, acc1);
                }
            }
            y0[r - r0 + 0] = hsum256_ps(acc0);
            y0[r - r0 + 1] = hsum256_ps(acc1);
        }
    }
    for (; r < r1; ++r) {
        const uint8_t * rw = W + int64_t(r) * rb;
        const uint8_t * ra = aux + int64_t(r) * ab;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * wb = rw + int64_t(b) * 96;
            const uint8_t * ap = ra + int64_t(b) * 16;
            const float d = h2f_avx2(ap);
            const uint8_t * qh = ap + 2, * sc = ap + 10;
            for (int ib = 0; ib < 8; ++ib) {
                const float db = d * float(1 + 2 * ((sc[ib >> 1] >> (4 * (ib & 1))) & 0xFu));
                const uint32_t qhb = qh[ib];
                const uint8_t * qs = wb + ib * 12;
                const uint8_t * sg = qs + 8;
                __m256 sub[N];
                dot8_w_avx2<N, true>(xor_sign8_avx2(load_iq3_f32_avx2(grid, qs[0] | ((qhb & 1u) << 8), qs[1] | ((qhb & 2u) << 7)), sg[0]),
                                     x, b * 256 + ib * 32, sub);
                for (int l = 1; l < 4; ++l) {
                    const uint32_t i0 = qs[2 * l] | (((qhb >> (2 * l)) & 1u) << 8);
                    const uint32_t i1 = qs[2 * l + 1] | (((qhb >> (2 * l + 1)) & 1u) << 8);
                    dot8_w_avx2<N>(xor_sign8_avx2(load_iq3_f32_avx2(grid, i0, i1), sg[l]),
                                   x, b * 256 + ib * 32 + l * 8, sub);
                }
                flush_sub<N>(acc, sub, db);
            }
        }
        for (int t = 0; t < N; ++t) y[t][r - r0] = hsum256_ps(acc[t]);
    }
}

template <int N>
__attribute__((target("avx2,fma,f16c")))
void iq1s_avx2(const uint8_t * W, const uint8_t * aux, int cols,
               const float * const * x, int r0, int r1, float * const * y) {
    const int nb = cols / 256;
    const int64_t rb = int64_t(nb) * 32;
    const int64_t ab = int64_t(nb) * 20;
    const __m256 vpos = _mm256_set1_ps(0.125f), vneg = _mm256_set1_ps(-0.125f);
    int r = r0;
    if constexpr (N == 1) {
        const float * x0 = x[0];
        float * y0 = y[0];
        for (; r + 2 <= r1; r += 2) {
            const uint8_t * rw0 = W + int64_t(r + 0) * rb, * ra0 = aux + int64_t(r + 0) * ab;
            const uint8_t * rw1 = W + int64_t(r + 1) * rb, * ra1 = aux + int64_t(r + 1) * ab;
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const uint8_t * wb0 = rw0 + int64_t(b) * 32, * ap0 = ra0 + int64_t(b) * 20;
                const uint8_t * wb1 = rw1 + int64_t(b) * 32, * ap1 = ra1 + int64_t(b) * 20;
                const float d0 = h2f_avx2(ap0), d1 = h2f_avx2(ap1);
                for (int ib = 0; ib < 8; ++ib) {
                    const uint16_t qh0 = rd16(ap0 + 2 + 2 * ib), qh1 = rd16(ap1 + 2 + 2 * ib);
                    const __m256 vd0 = (qh0 & 0x8000u) ? vneg : vpos;
                    const __m256 vd1 = (qh1 & 0x8000u) ? vneg : vpos;
                    const uint8_t * qs0 = wb0 + ib * 4, * qs1 = wb1 + ib * 4;
                    const float * xb = x0 + b * 256 + ib * 32;
                    __m256 s0, s1;
                    {
                        const __m256 xv = _mm256_loadu_ps(xb);
                        s0 = _mm256_mul_ps(_mm256_add_ps(load_i8_f32_avx2(&kIq1SGrid[qs0[0] | ((qh0 & 7u) << 8)]), vd0), xv);
                        s1 = _mm256_mul_ps(_mm256_add_ps(load_i8_f32_avx2(&kIq1SGrid[qs1[0] | ((qh1 & 7u) << 8)]), vd1), xv);
                    }
                    for (int l = 1; l < 4; ++l) {
                        const __m256 xv = _mm256_loadu_ps(xb + l * 8);
                        s0 = _mm256_fmadd_ps(_mm256_add_ps(load_i8_f32_avx2(&kIq1SGrid[qs0[l] | (((qh0 >> (3 * l)) & 7u) << 8)]), vd0), xv, s0);
                        s1 = _mm256_fmadd_ps(_mm256_add_ps(load_i8_f32_avx2(&kIq1SGrid[qs1[l] | (((qh1 >> (3 * l)) & 7u) << 8)]), vd1), xv, s1);
                    }
                    acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0 * float(2 * ((qh0 >> 12) & 7) + 1)), s0, acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1 * float(2 * ((qh1 >> 12) & 7) + 1)), s1, acc1);
                }
            }
            y0[r - r0 + 0] = hsum256_ps(acc0);
            y0[r - r0 + 1] = hsum256_ps(acc1);
        }
    }
    for (; r < r1; ++r) {
        const uint8_t * rw = W + int64_t(r) * rb;
        const uint8_t * ra = aux + int64_t(r) * ab;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * wb = rw + int64_t(b) * 32;
            const uint8_t * ap = ra + int64_t(b) * 20;
            const float d = h2f_avx2(ap);
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t qh = rd16(ap + 2 + 2 * ib);
                const float dl = d * float(2 * ((qh >> 12) & 7) + 1);
                const __m256 vdelta = (qh & 0x8000u) ? vneg : vpos;
                const uint8_t * qs = wb + ib * 4;
                __m256 sub[N];
                dot8_w_avx2<N, true>(_mm256_add_ps(load_i8_f32_avx2(&kIq1SGrid[qs[0] | ((qh & 7u) << 8)]), vdelta),
                                     x, b * 256 + ib * 32, sub);
                for (int l = 1; l < 4; ++l) {
                    dot8_w_avx2<N>(_mm256_add_ps(load_i8_f32_avx2(&kIq1SGrid[qs[l] | (((qh >> (3 * l)) & 7u) << 8)]), vdelta),
                                   x, b * 256 + ib * 32 + l * 8, sub);
                }
                flush_sub<N>(acc, sub, dl);
            }
        }
        for (int t = 0; t < N; ++t) y[t][r - r0] = hsum256_ps(acc[t]);
    }
}

template <int N>
__attribute__((target("avx2,fma,f16c")))
void iq1m_avx2(const uint8_t * W, const uint8_t * aux, int cols,
               const float * const * x, int r0, int r1, float * const * y) {
    const int nb = cols / 256;
    const int64_t rb = int64_t(nb) * 32;
    const int64_t ab = int64_t(nb) * 24;
    const __m256 vpos = _mm256_set1_ps(0.125f), vneg = _mm256_set1_ps(-0.125f);
    int r = r0;
    if constexpr (N == 1) {
        const float * x0 = x[0];
        float * y0 = y[0];
        for (; r + 2 <= r1; r += 2) {
            const uint8_t * rw0 = W + int64_t(r + 0) * rb, * ra0 = aux + int64_t(r + 0) * ab;
            const uint8_t * rw1 = W + int64_t(r + 1) * rb, * ra1 = aux + int64_t(r + 1) * ab;
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const uint8_t * wb0 = rw0 + int64_t(b) * 32, * ap0 = ra0 + int64_t(b) * 24;
                const uint8_t * wb1 = rw1 + int64_t(b) * 32, * ap1 = ra1 + int64_t(b) * 24;
                uint16_t sc0[4], sc1[4];
                const float d0 = iq1m_decode_d_avx2(ap0, sc0), d1 = iq1m_decode_d_avx2(ap1, sc1);
                for (int ib = 0; ib < 8; ++ib) {
                    const uint8_t * qs0 = wb0 + ib * 4, * qh0 = ap0 + ib * 2;
                    const uint8_t * qs1 = wb1 + ib * 4, * qh1 = ap1 + ib * 2;
                    const float * xb = x0 + b * 256 + ib * 32;
                    const int si = ib >> 1, sh0 = 6 * (ib & 1);
                    for (int h = 0; h < 2; ++h) {
                        const uint8_t q0 = qh0[h], q1 = qh1[h];
                        const __m256 xva = _mm256_loadu_ps(xb + h * 16);
                        __m256 s0 = _mm256_mul_ps(_mm256_add_ps(load_i8_f32_avx2(&kIq1SGrid[qs0[2 * h] | ((q0 << 8) & 0x700u)]), (q0 & 0x08u) ? vneg : vpos), xva);
                        __m256 s1 = _mm256_mul_ps(_mm256_add_ps(load_i8_f32_avx2(&kIq1SGrid[qs1[2 * h] | ((q1 << 8) & 0x700u)]), (q1 & 0x08u) ? vneg : vpos), xva);
                        const __m256 xvb = _mm256_loadu_ps(xb + h * 16 + 8);
                        s0 = _mm256_fmadd_ps(_mm256_add_ps(load_i8_f32_avx2(&kIq1SGrid[qs0[2 * h + 1] | ((q0 << 4) & 0x700u)]), (q0 & 0x80u) ? vneg : vpos), xvb, s0);
                        s1 = _mm256_fmadd_ps(_mm256_add_ps(load_i8_f32_avx2(&kIq1SGrid[qs1[2 * h + 1] | ((q1 << 4) & 0x700u)]), (q1 & 0x80u) ? vneg : vpos), xvb, s1);
                        const int sh = sh0 + h * 3;
                        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0 * float(2 * ((sc0[si] >> sh) & 7) + 1)), s0, acc0);
                        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1 * float(2 * ((sc1[si] >> sh) & 7) + 1)), s1, acc1);
                    }
                }
            }
            y0[r - r0 + 0] = hsum256_ps(acc0);
            y0[r - r0 + 1] = hsum256_ps(acc1);
        }
    }
    for (; r < r1; ++r) {
        const uint8_t * rw = W + int64_t(r) * rb;
        const uint8_t * ra = aux + int64_t(r) * ab;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * wb = rw + int64_t(b) * 32;
            const uint8_t * ap = ra + int64_t(b) * 24;
            uint16_t sc[4];
            const float d = iq1m_decode_d_avx2(ap, sc);
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t * qs = wb + ib * 4;
                const uint8_t * qh = ap + ib * 2;
                const int si = ib >> 1, sh0 = 6 * (ib & 1);
                for (int h = 0; h < 2; ++h) {
                    const uint8_t q = qh[h];
                    const float dl = d * float(2 * ((sc[si] >> (sh0 + h * 3)) & 7) + 1);
                    __m256 sub[N];
                    dot8_w_avx2<N, true>(_mm256_add_ps(load_i8_f32_avx2(&kIq1SGrid[qs[2 * h] | ((q << 8) & 0x700u)]),
                                                       (q & 0x08u) ? vneg : vpos),
                                         x, b * 256 + ib * 32 + h * 16, sub);
                    dot8_w_avx2<N>(_mm256_add_ps(load_i8_f32_avx2(&kIq1SGrid[qs[2 * h + 1] | ((q << 4) & 0x700u)]),
                                                 (q & 0x80u) ? vneg : vpos),
                                   x, b * 256 + ib * 32 + h * 16 + 8, sub);
                    flush_sub<N>(acc, sub, dl);
                }
            }
        }
        for (int t = 0; t < N; ++t) y[t][r - r0] = hsum256_ps(acc[t]);
    }
}

template <int N>
__attribute__((target("avx2,fma,f16c")))
void q2k_bank_avx2(const uint8_t * W, const uint8_t * aux, int cols,
                   const float * const * x, int r0, int r1, float * const * y) {
    const int nb = cols / 256;
    const __m256i shifts = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i m3 = _mm256_set1_epi32(3);
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rw = W + int64_t(r) * nb * 64;
        const uint8_t * ra = aux + int64_t(r) * nb * 20;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * wb = rw + int64_t(b) * 64;
            const uint8_t * ap = ra + int64_t(b) * 20;
            const float d = h2f_avx2(ap + 16);
            const float dmin = h2f_avx2(ap + 18);
            for (int g = 0; g < 16; ++g) {
                const uint32_t word = rd32(wb + g * 4);
                const __m256 vdl = _mm256_set1_ps(d * float(ap[g] & 0xFu));
                const __m256 vml = _mm256_set1_ps(-dmin * float(ap[g] >> 4));
                const __m256 w0 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(int(word)), shifts), m3));
                const __m256 w1 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(int(word >> 16)), shifts), m3));
                const int col = b * 256 + g * 16;
                for (int t = 0; t < N; ++t) {
                    const __m256 x0 = _mm256_loadu_ps(x[t] + col);
                    const __m256 x1 = _mm256_loadu_ps(x[t] + col + 8);
                    const __m256 qx = _mm256_fmadd_ps(w1, x1, _mm256_mul_ps(w0, x0));
                    const __m256 sx = _mm256_add_ps(x0, x1);
                    acc[t] = _mm256_fmadd_ps(vdl, qx, _mm256_fmadd_ps(vml, sx, acc[t]));
                }
            }
        }
        for (int t = 0; t < N; ++t) y[t][r - r0] = hsum256_ps(acc[t]);
    }
}

template <int N>
__attribute__((target("avx2,fma,f16c")))
void q3k_bank_avx2(const uint8_t * W, const uint8_t * aux, int cols,
                   const float * const * x, int r0, int r1, float * const * y) {
    const int nb = cols / 256;
    const __m256i four = _mm256_set1_epi32(4);
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rw = W + int64_t(r) * nb * 96;
        const uint8_t * ra = aux + int64_t(r) * nb * 20;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * wb = rw + int64_t(b) * 96;
            const uint8_t * ap = ra + int64_t(b) * 20;
            const auto * sc = reinterpret_cast<const int8_t *>(ap);
            const float d = h2f_avx2(ap + 16);
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t * o = wb + ib * 12;
                const uint32_t hi_w = rd32(o + 8);
                for (int g = 0; g < 2; ++g) {
                    const uint32_t lo_w = rd32(o + 4 * g);
                    const uint32_t hs = hi_w >> (4 * g);
                    const uint32_t c0 = ((lo_w >> 0) & 0x03030303u) | (((hs >> 0) & 0x01010101u) << 2);
                    const uint32_t c1 = ((lo_w >> 2) & 0x03030303u) | (((hs >> 1) & 0x01010101u) << 2);
                    const uint32_t c2 = ((lo_w >> 4) & 0x03030303u) | (((hs >> 2) & 0x01010101u) << 2);
                    const uint32_t c3 = ((lo_w >> 6) & 0x03030303u) | (((hs >> 3) & 0x01010101u) << 2);
                    const __m256 w0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                        _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(int64_t(uint64_t(c0) | (uint64_t(c1) << 32)))), four));
                    const __m256 w1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                        _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(int64_t(uint64_t(c2) | (uint64_t(c3) << 32)))), four));
                    const __m256 vdl = _mm256_set1_ps(d * float(sc[2 * ib + g]));
                    const int col = b * 256 + ib * 32 + g * 16;
                    for (int t = 0; t < N; ++t) {
                        const __m256 s = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x[t] + col + 8),
                                                         _mm256_mul_ps(w0, _mm256_loadu_ps(x[t] + col)));
                        acc[t] = _mm256_fmadd_ps(vdl, s, acc[t]);
                    }
                }
            }
        }
        for (int t = 0; t < N; ++t) y[t][r - r0] = hsum256_ps(acc[t]);
    }
}

template <int N>
__attribute__((target("avx2,fma,f16c")))
void iq4nl_avx2(const uint8_t * W, const uint8_t * aux, int cols,
                const float * const * x, int r0, int r1, float * const * y) {
    const int nb = cols / 32;
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i *>(kValuesIq4Nl));
    const __m128i m4 = _mm_set1_epi8(0x0F);
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rw = W + int64_t(r) * nb * 16;
        const uint8_t * ra = aux + int64_t(r) * nb * 2;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const float d = h2f_avx2(ra + int64_t(b) * 2);
            const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i *>(rw + int64_t(b) * 16));
            const __m128i lo = _mm_and_si128(q, m4);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), m4);
            const __m128i w0 = _mm_shuffle_epi8(lut, _mm_unpacklo_epi8(lo, hi));
            const __m128i w1 = _mm_shuffle_epi8(lut, _mm_unpackhi_epi8(lo, hi));
            __m256 sub[N];
            for (int t = 0; t < N; ++t) sub[t] = _mm256_setzero_ps();
            dot16_i8vec_avx2<N>(w0, x, b * 32, sub);
            dot16_i8vec_avx2<N>(w1, x, b * 32 + 16, sub);
            flush_sub<N>(acc, sub, d);
        }
        for (int t = 0; t < N; ++t) y[t][r - r0] = hsum256_ps(acc[t]);
    }
}

template <int N>
__attribute__((target("avx2,fma,f16c")))
void iq4xs_avx2(const uint8_t * W, const uint8_t * aux, int cols,
                const float * const * x, int r0, int r1, float * const * y) {
    const int nb = cols / 256;
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i *>(kValuesIq4Nl));
    const __m128i m4 = _mm_set1_epi8(0x0F);
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rw = W + int64_t(r) * nb * 128;
        const uint8_t * ra = aux + int64_t(r) * nb * 8;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * wb = rw + int64_t(b) * 128;
            const uint8_t * ap = ra + int64_t(b) * 8;
            const float d = h2f_avx2(ap);
            const uint16_t sh = rd16(ap + 2);
            const uint8_t * sl = ap + 4;
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
                const float dl = d * float(ls - 32);
                const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i *>(wb + ib * 16));
                const __m128i lo = _mm_and_si128(q, m4);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), m4);
                const __m128i w0 = _mm_shuffle_epi8(lut, _mm_unpacklo_epi8(lo, hi));
                const __m128i w1 = _mm_shuffle_epi8(lut, _mm_unpackhi_epi8(lo, hi));
                __m256 sub[N];
                for (int t = 0; t < N; ++t) sub[t] = _mm256_setzero_ps();
                dot16_i8vec_avx2<N>(w0, x, b * 256 + ib * 32, sub);
                dot16_i8vec_avx2<N>(w1, x, b * 256 + ib * 32 + 16, sub);
                flush_sub<N>(acc, sub, dl);
            }
        }
        for (int t = 0; t < N; ++t) y[t][r - r0] = hsum256_ps(acc[t]);
    }
}

template <int N>
__attribute__((target("avx2,fma,f16c")))
void nvfp4g_avx2(const uint8_t * W, const uint8_t * aux, int cols,
                 const float * const * x, int r0, int r1, float * const * y) {
    const int ng = cols / 16;
    const int64_t rb = int64_t(cols / 2);
    const int64_t ab = int64_t(ng) + 4;
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i *>(kNvfp4Codes2x));
    const __m128i m4 = _mm_set1_epi8(0x0F);
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rw = W + int64_t(r) * rb;
        const uint8_t * ra = aux + int64_t(r) * ab;
        const float gscale = rd_f32(ra + ng);
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int g = 0; g < ng; g += 2) {
            const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i *>(rw + int64_t(g) * 8));
            const __m128i lo = _mm_and_si128(q, m4);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), m4);
            const __m128i w0 = _mm_shuffle_epi8(lut, _mm_unpacklo_epi8(lo, hi));
            const __m128i w1 = _mm_shuffle_epi8(lut, _mm_unpackhi_epi8(lo, hi));
            __m256 sub[N];
            for (int t = 0; t < N; ++t) sub[t] = _mm256_setzero_ps();
            dot16_i8vec_avx2<N>(w0, x, g * 16, sub);
            flush_sub<N>(acc, sub, gscale * kE4M3HalfLut[ra[g]]);
            for (int t = 0; t < N; ++t) sub[t] = _mm256_setzero_ps();
            dot16_i8vec_avx2<N>(w1, x, (g + 1) * 16, sub);
            flush_sub<N>(acc, sub, gscale * kE4M3HalfLut[ra[g + 1]]);
        }
        for (int t = 0; t < N; ++t) y[t][r - r0] = hsum256_ps(acc[t]);
    }
}

template <int N>
void dispatch_avx2_n(uint32_t type, const uint8_t * W, const uint8_t * aux, int cols,
                     const float * const * x, int r0, int r1, float * const * y) {
    switch (type) {
        case GGML_IQ2_XXS: iq2xxs_avx2<N>(W, aux, cols, x, r0, r1, y); return;
        case GGML_IQ2_XS:  iq2xs_avx2<N>(W, aux, cols, x, r0, r1, y); return;
        case GGML_IQ2_S:   iq2s_avx2<N>(W, aux, cols, x, r0, r1, y); return;
        case GGML_IQ3_XXS: iq3xxs_avx2<N>(W, aux, cols, x, r0, r1, y); return;
        case GGML_IQ3_S:   iq3s_avx2<N>(W, aux, cols, x, r0, r1, y); return;
        case GGML_IQ1_S:   iq1s_avx2<N>(W, aux, cols, x, r0, r1, y); return;
        case GGML_IQ1_M:   iq1m_avx2<N>(W, aux, cols, x, r0, r1, y); return;
        case GGML_Q2_K:    q2k_bank_avx2<N>(W, aux, cols, x, r0, r1, y); return;
        case GGML_Q3_K:    q3k_bank_avx2<N>(W, aux, cols, x, r0, r1, y); return;
        case GGML_IQ4_NL:  iq4nl_avx2<N>(W, aux, cols, x, r0, r1, y); return;
        case GGML_IQ4_XS:  iq4xs_avx2<N>(W, aux, cols, x, r0, r1, y); return;
        case GGML_NVFP4G:  nvfp4g_avx2<N>(W, aux, cols, x, r0, r1, y); return;
        default: throw std::invalid_argument("cpu_iq: unsupported bank format " + std::to_string(type));
    }
}

bool have_avx2() {
    static const bool v = __builtin_cpu_supports("avx2") &&
                          __builtin_cpu_supports("fma") &&
                          __builtin_cpu_supports("f16c");
    return v;
}
#endif

}  // namespace

bool iq_bank_supported(uint32_t gguf_type) {
    switch (gguf_type) {
        case GGML_Q2_K:
        case GGML_Q3_K:
        case GGML_IQ2_XXS:
        case GGML_IQ2_XS:
        case GGML_IQ3_XXS:
        case GGML_IQ1_S:
        case GGML_IQ4_NL:
        case GGML_IQ3_S:
        case GGML_IQ2_S:
        case GGML_IQ4_XS:
        case GGML_IQ1_M:
        case GGML_NVFP4G:
            return true;
        default:
            return false;
    }
}

int iq_bank_col_align(uint32_t gguf_type) {
    return (gguf_type == GGML_IQ4_NL || gguf_type == GGML_NVFP4G) ? 128 : 256;
}

int64_t iq_bank_row_bytes(uint32_t gguf_type, int cols) {
    if (!iq_bank_supported(gguf_type) || cols <= 0 || (cols % iq_bank_col_align(gguf_type)) != 0) return 0;
    switch (gguf_type) {
        case GGML_IQ1_S:
        case GGML_IQ1_M:   return int64_t(cols / 32) * 4;
        case GGML_Q2_K:
        case GGML_IQ2_XXS:
        case GGML_IQ2_XS:
        case GGML_IQ2_S:   return int64_t(cols / 32) * 8;
        case GGML_Q3_K:
        case GGML_IQ3_XXS:
        case GGML_IQ3_S:   return int64_t(cols / 32) * 12;
        case GGML_IQ4_NL:
        case GGML_IQ4_XS:
        case GGML_NVFP4G:  return int64_t(cols / 2);
        default:           return 0;
    }
}

int64_t iq_bank_aux_row_bytes(uint32_t gguf_type, int cols) {
    if (!iq_bank_supported(gguf_type) || cols <= 0 || (cols % iq_bank_col_align(gguf_type)) != 0) return 0;
    switch (gguf_type) {
        case GGML_IQ2_XXS:
        case GGML_IQ3_XXS: return int64_t(cols / 256) * 4;
        case GGML_IQ4_XS:  return int64_t(cols / 256) * 8;
        case GGML_IQ2_XS:  return int64_t(cols / 256) * 12;
        case GGML_IQ3_S:   return int64_t(cols / 256) * 16;
        case GGML_Q2_K:
        case GGML_Q3_K:
        case GGML_IQ2_S:
        case GGML_IQ1_S:   return int64_t(cols / 256) * 20;
        case GGML_IQ1_M:   return int64_t(cols / 256) * 24;
        case GGML_IQ4_NL:  return int64_t(cols / 32) * 2;
        case GGML_NVFP4G:  return int64_t(cols / 16) + 4;
        default:           return 0;
    }
}

void iq_bank_matmul_scalar(uint32_t gguf_type, const uint8_t * W, const uint8_t * aux, int cols,
                           const float * const * x, int m, int r0, int r1, float * const * y) {
    if (m <= 0 || r0 >= r1) return;
    if (r0 < 0 || !W || !aux || !x || !y || iq_bank_row_bytes(gguf_type, cols) <= 0)
        throw std::invalid_argument("cpu_iq: invalid matmul arguments");
    for (int j = 0; j < m; j += kScalarChunk) {
        const int take = (m - j < kScalarChunk) ? (m - j) : kScalarChunk;
        scalar_chunk(gguf_type, W, aux, cols, x + j, take, r0, r1, y + j);
    }
}

void iq_bank_matmul(uint32_t gguf_type, const uint8_t * W, const uint8_t * aux, int cols,
                    const float * const * x, int m, int r0, int r1, float * const * y) {
    if (m <= 0 || r0 >= r1) return;
    if (r0 < 0 || !W || !aux || !x || !y || iq_bank_row_bytes(gguf_type, cols) <= 0)
        throw std::invalid_argument("cpu_iq: invalid matmul arguments");
#ifdef TQ_IQ_X86
    if (have_avx2()) {
        int j = 0;
        for (; j + 6 <= m; j += 6) dispatch_avx2_n<6>(gguf_type, W, aux, cols, x + j, r0, r1, y + j);
        const int rem = m - j;
        if (rem == 5) { dispatch_avx2_n<5>(gguf_type, W, aux, cols, x + j, r0, r1, y + j); return; }
        if (rem == 4) { dispatch_avx2_n<4>(gguf_type, W, aux, cols, x + j, r0, r1, y + j); return; }
        if (rem == 3) { dispatch_avx2_n<3>(gguf_type, W, aux, cols, x + j, r0, r1, y + j); return; }
        if (rem == 2) { dispatch_avx2_n<2>(gguf_type, W, aux, cols, x + j, r0, r1, y + j); return; }
        if (rem == 1) dispatch_avx2_n<1>(gguf_type, W, aux, cols, x + j, r0, r1, y + j);
        return;
    }
#endif
    iq_bank_matmul_scalar(gguf_type, W, aux, cols, x, m, r0, r1, y);
}

}}  // namespace tqllm::cpu
