// Fast CPU matvec / matmul for FITQ 2.0 (GGML_FITQ2_EXPS) routed expert slots (see cpu_fitq2.hpp).
#include "cpu_fitq2.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include "cpu_fitq2_avx2.hpp"
#include <immintrin.h>
#endif

namespace tqllm { namespace cpu {
namespace {

static_assert(std::endian::native == std::endian::little, "cpu_fitq2 requires little-endian host");

constexpr float kGain128 = 0.08838834764831844f;  // exact IEEE-754 float for 1.0f / std::sqrt(128.0f)
constexpr uint8_t kFitq2Codes[15] = {
    kFitqCodeFq0p5,  kFitqCodeFq0p75, kFitqCodeFq1,   kFitqCodeFq1p25, kFitqCodeFq1p5,
    kFitqCodeFq1p75, kFitqCodeFq2,    kFitqCodeFq2p5, kFitqCodeFq3,    kFitqCodeFq3p5,
    kFitqCodeFq4,    kFitqCodeFq4p5,  kFitqCodeFq5,   kFitqCodeFq5p5,  kFitqCodeFq6,
};
constexpr int kFitq2SubM = 6;

inline uint8_t fitq2_flags(bool rot_out) noexcept {
    return uint8_t(kFitqV2Flags | kFitqFlagInSign | (rot_out ? kFitqFlagOutSign : 0u));
}

inline uint32_t load_le32(const uint8_t * p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}

inline uint64_t align_up64(uint64_t n, uint64_t a) noexcept { return (n + (a - 1u)) & ~(a - 1u); }

inline bool cpu_has_avx2() noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    static const bool ok = __builtin_cpu_supports("avx2");
    return ok;
#else
    return false;
#endif
}

inline float round_bf16_f32_scalar(float x) noexcept {
    if (std::isnan(x)) {
        uint32_t q = 0x7fc00000u;
        float out = 0.0f;
        std::memcpy(&out, &q, 4);
        return out;
    }
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

inline int8_t round_rn_i8_clamped_scalar(float v) noexcept {
    if (std::isnan(v)) return 0;
    const float c = std::clamp(v, -127.0f, 127.0f);
    const float f = std::floor(c);
    const float diff = c - f;
    int q = int(f);
    if (diff > 0.5f || (diff == 0.5f && (q & 1) != 0)) ++q;
    return int8_t(std::clamp(q, -127, 127));
}

inline void fwht128_scalar(float * x) noexcept {
    for (int half = 1; half < 128; half <<= 1) {
        for (int base = 0; base < 128; base += half << 1) {
            for (int j = base; j < base + half; ++j) {
                const float a = x[j], b = x[j + half];
                x[j] = a + b;
                x[j + half] = a - b;
            }
        }
    }
}

void fitq2_finalize_band_scalar(const Fitq2SlotView & w, int blk128, float * y128) noexcept {
    const bool rot_out = (w.hdr.rot_out_log2 == 7);
    const float gain = rot_out ? kGain128 : 1.0f;
    const float unit = w.hdr.unit;
    const float * sc = w.row_scales + size_t(blk128) * 128u;
    // Match fitq2_a8_block128_matvec and GPU fitq2_kernels.cuh parenthesization: y * ((unit * sc) * gain).
    for (int i = 0; i < 128; ++i) y128[i] *= (unit * sc[i]) * gain;
    if (rot_out) {
        fwht128_scalar(y128);
        const uint8_t * os = w.out_signs + size_t(blk128) * 16u;
        for (int i = 0; i < 128; ++i) {
            if ((os[i >> 3] >> (i & 7)) & 1u) y128[i] = -y128[i];
        }
    }
}

// Compile-time specialized scalar tile decoder for all 15 FITQ 2.0 packed codes (fq0p5..fq6):
// eliminates runtime divisions and jump tables.
template <uint8_t Code>
inline void decode_tile_code(const uint8_t * tile, uint8_t out[256]) noexcept {
    constexpr FitqCodeParams p = fitq_code_params(Code);
    constexpr unsigned V = p.vec_len;
    constexpr unsigned coarse_step = unsigned(p.step_bits) - V * unsigned(p.fine_bits);
    constexpr unsigned ns = 256u / V;
    constexpr unsigned bits = ns * coarse_step;
    static_assert((bits & 31u) == 0u && bits >= 32u, "FITQ 2.0 256-value ring must be 32-bit aligned");
    constexpr unsigned wc = bits >> 5;
    constexpr unsigned fine_off = 4u * wc;
    constexpr unsigned nq = V / 4u;
    const uint8_t * fine = tile + fine_off;
    constexpr uint32_t kNib = 0x0f0f0f0fu;

    for (unsigned step = 0; step < ns; ++step) {
        const unsigned end = (step + 1u) * coarse_step;
        const unsigned pos = (end + bits - p.state_bits) % bits;
        const unsigned w0 = pos >> 5;
        const unsigned w1 = (w0 + 1u == wc) ? 0u : (w0 + 1u);
        const unsigned sh = pos & 31u;
        const uint32_t lo = load_le32(tile + 4u * w0);
        const uint32_t combined = sh ? ((lo << sh) | (load_le32(tile + 4u * w1) >> (32u - sh))) : lo;
        const uint32_t st = combined >> (32u - p.state_bits);

        const unsigned ph = step & 3u;
        const uint32_t a = st * fitq_split_lo(ph);
        uint32_t b = 0u;
        if constexpr ((p.family == FitqCodeFamily::Q2 && nq > 1u) ||
                      p.family == FitqCodeFamily::Q3 || p.family == FitqCodeFamily::Q4) {
            b = st * fitq_split_hi(ph);
        }

        uint32_t fw = 0u;
        if constexpr (p.fine_bits > 0u) {
            if constexpr (p.fine_bits != 3u) {
                constexpr unsigned spw = 8u / p.fine_bits;
                constexpr uint32_t mask = ((1u << p.fine_bits) - 1u) * 0x01010101u;
                fw = (load_le32(fine + 4u * (step / spw)) >> ((step % spw) * p.fine_bits)) & mask;
            } else {
                const unsigned grp = 3u * (step / 8u), idx = step % 8u;
                if (idx < 6u) fw = (load_le32(fine + 4u * (grp + idx / 2u)) >> (3u * (idx % 2u))) & 0x07070707u;
                else {
                    const uint32_t mid = load_le32(fine + 4u * (grp + 1u));
                    if (idx == 6u) fw = ((load_le32(fine + 4u * grp) >> 6) & 0x03030303u) | ((mid >> 4) & 0x04040404u);
                    else fw = ((mid >> 7) & 0x01010101u) | ((load_le32(fine + 4u * (grp + 2u)) >> 5) & 0x06060606u);
                }
            }
        }

        for (unsigned qi = 0; qi < nq; ++qi) {
            uint32_t cw = 0u;
            if constexpr (p.family == FitqCodeFamily::V16Lin) {
                cw = (a >> (2u * qi)) & 0x03030303u;
            } else if constexpr (p.family == FitqCodeFamily::V16Tern) {
                const uint32_t s = a - ((a >> 1) & 0x55555555u);
                cw = (s >> (2u * qi)) & 0x03030303u;
            } else if constexpr (p.family == FitqCodeFamily::U4V8) {
                cw = (a >> (4u * qi)) & 0x0f0f0f0fu;
            } else if constexpr (p.family == FitqCodeFamily::Q2) {
                const uint32_t src = (qi == 0u) ? a : b;
                cw = (src & kNib) + ((src >> 4) & kNib);
            } else if constexpr (p.family == FitqCodeFamily::Q3) {
                cw = (a & kNib) + ((a >> 4) & kNib) + (b & kNib);
            } else if constexpr (p.family == FitqCodeFamily::Q4) {
                cw = (a & kNib) + ((a >> 4) & kNib) + (b & kNib) + ((b >> 4) & kNib);
            }
            const uint32_t word = (p.fine_bits > 0u)
                                      ? (uint32_t(p.coarse_scale) * cw + uint32_t(p.fine_scale) * fw)
                                      : cw;
            const unsigned base = step * V + 4u * qi;
            out[base + 0u] = uint8_t(word);
            out[base + 1u] = uint8_t(word >> 8);
            out[base + 2u] = uint8_t(word >> 16);
            out[base + 3u] = uint8_t(word >> 24);
        }
    }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
void decode_tile_scalar(uint8_t code_id, const uint8_t * tile, uint8_t out[256]) noexcept {
    switch (code_id) {
        case kFitqCodeFq0p5:  decode_tile_code<kFitqCodeFq0p5>(tile, out);  return;
        case kFitqCodeFq0p75: decode_tile_code<kFitqCodeFq0p75>(tile, out); return;
        case kFitqCodeFq1:    decode_tile_code<kFitqCodeFq1>(tile, out);    return;
        case kFitqCodeFq1p25: decode_tile_code<kFitqCodeFq1p25>(tile, out); return;
        case kFitqCodeFq1p5:  decode_tile_code<kFitqCodeFq1p5>(tile, out);  return;
        case kFitqCodeFq1p75: decode_tile_code<kFitqCodeFq1p75>(tile, out); return;
        case kFitqCodeFq2:    decode_tile_code<kFitqCodeFq2>(tile, out);    return;
        case kFitqCodeFq2p5:  decode_tile_code<kFitqCodeFq2p5>(tile, out);  return;
        case kFitqCodeFq3:    decode_tile_code<kFitqCodeFq3>(tile, out);    return;
        case kFitqCodeFq3p5:  decode_tile_code<kFitqCodeFq3p5>(tile, out);  return;
        case kFitqCodeFq4:    decode_tile_code<kFitqCodeFq4>(tile, out);    return;
        case kFitqCodeFq4p5:  decode_tile_code<kFitqCodeFq4p5>(tile, out);  return;
        case kFitqCodeFq5:    decode_tile_code<kFitqCodeFq5>(tile, out);    return;
        case kFitqCodeFq5p5:  decode_tile_code<kFitqCodeFq5p5>(tile, out);  return;
        case kFitqCodeFq6:    decode_tile_code<kFitqCodeFq6>(tile, out);    return;
        default:              std::memset(out, 0, 256);                     return;
    }
}

inline bool valid_slot_view(const Fitq2SlotView & w) noexcept {
    if (!w.streams || !w.row_scales || w.hdr.rows == 0 || w.hdr.cols == 0) return false;
    if ((w.hdr.rows & 127u) != 0 || (w.hdr.cols & 127u) != 0) return false;
    if (!fitq_is_v2_packed_code(w.hdr.code)) return false;
    if (w.tile_bytes != fitq_tile_bytes(w.hdr.code)) return false;
    if (w.hdr.rot_out_log2 == 7 && !w.out_signs) return false;
    return true;
}

uint8_t fitq2_slot_code_impl(int rows, int cols, size_t slot_bytes, bool * rot_out_hint) noexcept {
    if (rows <= 0 || cols <= 0 || (rows & 127) != 0 || (cols & 127) != 0) return 0;
    if (slot_bytes == 0 || (slot_bytes & 63u) != 0 || slot_bytes > uint64_t(std::numeric_limits<uint32_t>::max()))
        return 0;
    const uint64_t tiles = uint64_t(rows >> 4) * uint64_t(cols >> 4);
    const uint64_t in_b = uint64_t(cols >> 3);
    const uint64_t sc_b = uint64_t(rows) * 4u;
    for (int ro = 1; ro >= 0; --ro) {
        const uint64_t out_b = ro ? uint64_t(rows >> 3) : 0u;
        const uint64_t off = align_up64(sizeof(FitqMat) + in_b + sc_b + out_b, 16u);
        for (uint8_t c : kFitq2Codes) {
            const uint64_t stream_b = tiles * uint64_t(fitq_tile_bytes(c));
            if (stream_b > uint64_t(std::numeric_limits<uint32_t>::max())) continue;
            const uint64_t expect = align_up64(off + stream_b, 64u);
            if (expect <= uint64_t(std::numeric_limits<uint32_t>::max()) && expect == uint64_t(slot_bytes)) {
                if (rot_out_hint) *rot_out_hint = (ro != 0);
                return c;
            }
        }
    }
    return 0;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)

__attribute__((target("avx2"), always_inline))
inline __m256 sign_mask8_from_byte(uint8_t bits) noexcept {
    // Map 8 sign bits (bit i == 1 -> 0x80000000 in lane i) in 3 vector ops.
    const __m256i v = _mm256_set1_epi32(int(bits));
    const __m256i sh = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
    const __m256i msb = _mm256_set1_epi32(int(0x80000000u));
    return _mm256_castsi256_ps(_mm256_and_si256(_mm256_sllv_epi32(v, sh), msb));
}

__attribute__((target("avx2"), always_inline))
inline __m256 fwht8_intra_avx2(__m256 t, __m256 sb1, __m256 sb2, __m256 sb4) noexcept {
    t = _mm256_add_ps(_mm256_xor_ps(t, sb1), _mm256_permute_ps(t, 0xB1));
    t = _mm256_add_ps(_mm256_xor_ps(t, sb2), _mm256_permute_ps(t, 0x4E));
    return _mm256_add_ps(_mm256_xor_ps(t, sb4), _mm256_permute2f128_ps(t, t, 1));
}

// Low-register-pressure radix-4 AVX2 FWHT-128: keeps <= 6 YMMs live (zero 512B stack spills).
__attribute__((target("avx2")))
inline void fwht128_avx2(float * x) noexcept {
    const __m256 sb1 = _mm256_castsi256_ps(_mm256_setr_epi32(0, int(0x80000000u), 0, int(0x80000000u),
                                                             0, int(0x80000000u), 0, int(0x80000000u)));
    const __m256 sb2 = _mm256_castsi256_ps(_mm256_setr_epi32(0, 0, int(0x80000000u), int(0x80000000u),
                                                             0, 0, int(0x80000000u), int(0x80000000u)));
    const __m256 sb4 = _mm256_castsi256_ps(_mm256_setr_epi32(0, 0, 0, 0, int(0x80000000u), int(0x80000000u),
                                                             int(0x80000000u), int(0x80000000u)));
    // Stages half = 1, 2, 4 (intra-vector) + half = 8, 16 (4-vector groups)
    for (int g = 0; g < 16; g += 4) {
        const __m256 v0 = fwht8_intra_avx2(_mm256_loadu_ps(x + (g + 0) * 8), sb1, sb2, sb4);
        const __m256 v1 = fwht8_intra_avx2(_mm256_loadu_ps(x + (g + 1) * 8), sb1, sb2, sb4);
        const __m256 v2 = fwht8_intra_avx2(_mm256_loadu_ps(x + (g + 2) * 8), sb1, sb2, sb4);
        const __m256 v3 = fwht8_intra_avx2(_mm256_loadu_ps(x + (g + 3) * 8), sb1, sb2, sb4);
        const __m256 a0 = _mm256_add_ps(v0, v1), b0 = _mm256_sub_ps(v0, v1);
        const __m256 a2 = _mm256_add_ps(v2, v3), b2 = _mm256_sub_ps(v2, v3);
        _mm256_storeu_ps(x + (g + 0) * 8, _mm256_add_ps(a0, a2));
        _mm256_storeu_ps(x + (g + 1) * 8, _mm256_add_ps(b0, b2));
        _mm256_storeu_ps(x + (g + 2) * 8, _mm256_sub_ps(a0, a2));
        _mm256_storeu_ps(x + (g + 3) * 8, _mm256_sub_ps(b0, b2));
    }
    // Stages half = 32, 64 (4-vector radix-4 groups at stride 4)
    for (int j = 0; j < 4; ++j) {
        const __m256 v0 = _mm256_loadu_ps(x + (j + 0) * 8);
        const __m256 v1 = _mm256_loadu_ps(x + (j + 4) * 8);
        const __m256 v2 = _mm256_loadu_ps(x + (j + 8) * 8);
        const __m256 v3 = _mm256_loadu_ps(x + (j + 12) * 8);
        const __m256 a0 = _mm256_add_ps(v0, v1), b0 = _mm256_sub_ps(v0, v1);
        const __m256 a2 = _mm256_add_ps(v2, v3), b2 = _mm256_sub_ps(v2, v3);
        _mm256_storeu_ps(x + (j + 0) * 8, _mm256_add_ps(a0, a2));
        _mm256_storeu_ps(x + (j + 4) * 8, _mm256_add_ps(b0, b2));
        _mm256_storeu_ps(x + (j + 8) * 8, _mm256_sub_ps(a0, a2));
        _mm256_storeu_ps(x + (j + 12) * 8, _mm256_sub_ps(b0, b2));
    }
}

__attribute__((target("avx2"), always_inline))
inline __m256i quant8_avx2(const float * src8, __m256 vinv, __m256 vlo, __m256 vhi) noexcept {
    const __m256 v = _mm256_mul_ps(_mm256_load_ps(src8), vinv);
    // Replace NaN with 0 before clamping (matches round_rn_i8_clamped_scalar).
    const __m256 ord = _mm256_cmp_ps(v, v, _CMP_EQ_OQ);
    const __m256 c = _mm256_min_ps(_mm256_max_ps(_mm256_and_ps(v, ord), vlo), vhi);
    const __m256 r = _mm256_round_ps(c, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return _mm256_cvtps_epi32(r);
}

__attribute__((target("avx2")))
void fitq2_quantize_block128_avx2(const float * x128, const uint8_t * in_signs16, Fitq2ActBlock & out) noexcept {
    alignas(32) float blk[128];
    const __m256 gain = _mm256_set1_ps(kGain128);
    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
    const __m256i mant_mask = _mm256_set1_epi32(0x007FFFFF);
    const __m256i round_base = _mm256_set1_epi32(0x00007FFF);
    const __m256i one_i = _mm256_set1_epi32(1);
    const __m256i hi_mask = _mm256_set1_epi32(int(0xFFFF0000u));
    const __m256i qnan_v = _mm256_set1_epi32(0x7FC00000);
    const __m256i zero_i = _mm256_setzero_si256();
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));

    for (int i = 0; i < 16; ++i) {
        const __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x128 + i * 8));
        const __m256i is_exp = _mm256_cmpeq_epi32(_mm256_and_si256(u, exp_mask), exp_mask);
        const __m256i is_nan = _mm256_andnot_si256(_mm256_cmpeq_epi32(_mm256_and_si256(u, mant_mask), zero_i), is_exp);
        const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), one_i);
        const __m256i rounded = _mm256_and_si256(_mm256_add_epi32(u, _mm256_add_epi32(round_base, lsb)), hi_mask);
        const __m256 bf = _mm256_castsi256_ps(_mm256_blendv_epi8(rounded, qnan_v, is_nan));
        const __m256 s = _mm256_xor_ps(_mm256_mul_ps(bf, gain), sign_mask8_from_byte(in_signs16[i]));
        _mm256_store_ps(blk + i * 8, s);
    }

    fwht128_avx2(blk);

    __m256 vpeak = _mm256_set1_ps(1e-8f);
    for (int i = 0; i < 16; ++i) {
        const __m256 a = _mm256_and_ps(_mm256_load_ps(blk + i * 8), abs_mask);
        // Keep vpeak as second operand so _mm256_max_ps(a, vpeak) ignores NaN just like std::max(peak, fabs(v)).
        vpeak = _mm256_max_ps(a, vpeak);
    }
    const __m128 p128 = _mm_max_ps(_mm256_castps256_ps128(vpeak), _mm256_extractf128_ps(vpeak, 1));
    const __m128 p64 = _mm_max_ps(p128, _mm_movehl_ps(p128, p128));
    const __m128 p32 = _mm_max_ss(p64, _mm_shuffle_ps(p64, p64, 1));
    const float peak = _mm_cvtss_f32(p32);
    const float inv = 127.0f / peak;
    out.step = peak / 127.0f;

    const __m256 vinv = _mm256_set1_ps(inv);
    const __m256 vlo = _mm256_set1_ps(-127.0f);
    const __m256 vhi = _mm256_set1_ps(127.0f);
    __m256i vsum = _mm256_setzero_si256();

    for (int g = 0; g < 4; ++g) {
        const __m256i q0 = quant8_avx2(blk + (g * 4 + 0) * 8, vinv, vlo, vhi);
        const __m256i q1 = quant8_avx2(blk + (g * 4 + 1) * 8, vinv, vlo, vhi);
        const __m256i q2 = quant8_avx2(blk + (g * 4 + 2) * 8, vinv, vlo, vhi);
        const __m256i q3 = quant8_avx2(blk + (g * 4 + 3) * 8, vinv, vlo, vhi);
        vsum = _mm256_add_epi32(vsum, _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3)));
        const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
        const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8);
        const __m256i b32 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
        _mm256_store_si256(reinterpret_cast<__m256i *>(out.q + g * 32), b32);
    }
    const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(vsum), _mm256_extracti128_si256(vsum, 1));
    const __m128i s64 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0x4E));
    const __m128i s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, 0xB1));
    out.qsum = _mm_cvtsi128_si32(s32);
}

__attribute__((target("avx2")))
void fitq2_finalize_band_avx2(const Fitq2SlotView & w, int blk128, float * y128) noexcept {
    const bool rot_out = (w.hdr.rot_out_log2 == 7);
    const __m256 vunit = _mm256_set1_ps(w.hdr.unit);
    const __m256 vgain = _mm256_set1_ps(rot_out ? kGain128 : 1.0f);
    const float * sc = w.row_scales + size_t(blk128) * 128u;
    for (int i = 0; i < 16; ++i) {
        const __m256 y = _mm256_loadu_ps(y128 + i * 8);
        const __m256 s = _mm256_mul_ps(_mm256_mul_ps(vunit, _mm256_loadu_ps(sc + i * 8)), vgain);
        _mm256_storeu_ps(y128 + i * 8, _mm256_mul_ps(y, s));
    }
    if (rot_out) {
        fwht128_avx2(y128);
        const uint8_t * os = w.out_signs + size_t(blk128) * 16u;
        for (int i = 0; i < 16; ++i) {
            const __m256 y = _mm256_loadu_ps(y128 + i * 8);
            _mm256_storeu_ps(y128 + i * 8, _mm256_xor_ps(y, sign_mask8_from_byte(os[i])));
        }
    }
}

// Keep stack dots <= 25.0 KiB across M=1..6 inside 32 KiB L1d (leaving >= 7 KiB free for NTA weight
// lines): 1536-row down (nt=96) runs in 1 pass across M=1..4 and 2 passes at M=5..6 while avoiding a
// second full DDR weight pass on 5..6-token verify batches. +64 B pad at M>=2 eliminates 4 KiB aliasing.
constexpr int fitq2_rt_blk(int m) noexcept { return (m <= 1) ? 224 : (m == 2) ? 112 : (m <= 4) ? 96 : 64; }
constexpr size_t fitq2_dot_stride(int m) noexcept {
    return size_t(fitq2_rt_blk(m)) * 16u + (m >= 2 ? 16u : 0u);
}

struct RtPrefetch {
    const uint8_t * kt_base = nullptr;
    const uint8_t * wrap_base = nullptr;
    const uint8_t * next1 = nullptr;
    const uint8_t * next2 = nullptr;
    int wrap_rt0 = 0;
    int wrap_end = 0;
    int rts = 0;
    int rte = 0;
    bool prime_next1 = false;
};

template <size_t TileBytes>
__attribute__((target("avx2"), always_inline))
inline void prefetch_tile_nta(const uint8_t * ptr) noexcept {
    const char * c = reinterpret_cast<const char *>(ptr);
    _mm_prefetch(c, _MM_HINT_NTA);
    if constexpr (TileBytes > 64u) _mm_prefetch(c + 64, _MM_HINT_NTA);
    if constexpr (TileBytes > 128u) _mm_prefetch(c + 128, _MM_HINT_NTA);
}

// Single-loop L1i-compact accumulation over 16-row tiles `[p.rts, p.rte)`: loop-variant prefetch
// cursors prevent GCC `-funswitch-loops` from cloning the inner microkernel 5x per instantiation.
template <uint8_t Code, int M, bool FirstKt>
__attribute__((target("avx2"), noinline))
void run_rt_sub_avx2(const RtPrefetch & p, const __m256i * __restrict__ qx,
                     int32_t * __restrict__ dots) noexcept {
    constexpr size_t tb = size_t(fitq_tile_bytes(Code));
    constexpr size_t kDotStride = fitq2_dot_stride(M);
    const int n_sub = p.rte - p.rts;
    const uint8_t * tp = p.kt_base + size_t(p.rts) * tb;
    const uint8_t * pf = nullptr;
    const uint8_t * pf_end = nullptr;
    int switch_rt = p.rte;
    if (n_sub >= 16) {
        constexpr int kPfDist = 10;
        pf = tp + size_t(kPfDist) * tb;
        pf_end = p.kt_base + size_t(p.rte) * tb;
        if (p.wrap_base && p.wrap_rt0 < p.wrap_end) {
            if (p.wrap_base + size_t(p.wrap_rt0) * tb == pf_end) {
                pf_end = p.wrap_base + size_t(p.wrap_end) * tb;
            } else {
                switch_rt = p.rte - kPfDist;
            }
        }
    } else {
        if (p.prime_next1 && p.next1) {
            const uint8_t * p1 = p.next1 + size_t(p.rts) * tb;
            const uint8_t * p1_end = p.next1 + size_t(p.rte) * tb;
            for (; p1 < p1_end; p1 += tb) prefetch_tile_nta<tb>(p1);
        }
        if (p.next2) {
            pf = p.next2 + size_t(p.rts) * tb;
            pf_end = p.next2 + size_t(p.rte) * tb;
        }
    }
    int32_t * __restrict__ dst = dots;
    for (int rt = p.rts; rt < p.rte; ++rt, tp += tb, dst += 16) {
        if (rt == switch_rt) {
            pf = p.wrap_base + size_t(p.wrap_rt0) * tb;
            pf_end = p.wrap_base + size_t(p.wrap_end) * tb;
        }
        if (pf < pf_end) {
            prefetch_tile_nta<tb>(pf);
            pf += tb;
        }
        fitq2_avx2::tile_dot_code_avx2<Code, M, FirstKt>(tp, qx, dst, kDotStride);
    }
}

template <int M, bool FirstKt>
__attribute__((target("avx2")))
void dispatch_rt_sub_avx2(uint8_t code, const RtPrefetch & p, const __m256i * __restrict__ qx,
                          int32_t * __restrict__ dots) noexcept {
    switch (code) {
        case kFitqCodeFq0p5:  run_rt_sub_avx2<kFitqCodeFq0p5, M, FirstKt>(p, qx, dots); break;
        case kFitqCodeFq0p75: run_rt_sub_avx2<kFitqCodeFq0p75, M, FirstKt>(p, qx, dots); break;
        case kFitqCodeFq1:    run_rt_sub_avx2<kFitqCodeFq1, M, FirstKt>(p, qx, dots); break;
        case kFitqCodeFq1p25: run_rt_sub_avx2<kFitqCodeFq1p25, M, FirstKt>(p, qx, dots); break;
        case kFitqCodeFq1p5:  run_rt_sub_avx2<kFitqCodeFq1p5, M, FirstKt>(p, qx, dots); break;
        case kFitqCodeFq1p75: run_rt_sub_avx2<kFitqCodeFq1p75, M, FirstKt>(p, qx, dots); break;
        case kFitqCodeFq2:    run_rt_sub_avx2<kFitqCodeFq2, M, FirstKt>(p, qx, dots); break;
        case kFitqCodeFq2p5:  run_rt_sub_avx2<kFitqCodeFq2p5, M, FirstKt>(p, qx, dots); break;
        case kFitqCodeFq3:    run_rt_sub_avx2<kFitqCodeFq3, M, FirstKt>(p, qx, dots); break;
        case kFitqCodeFq3p5:  run_rt_sub_avx2<kFitqCodeFq3p5, M, FirstKt>(p, qx, dots); break;
        case kFitqCodeFq4:    run_rt_sub_avx2<kFitqCodeFq4, M, FirstKt>(p, qx, dots); break;
        case kFitqCodeFq4p5:  run_rt_sub_avx2<kFitqCodeFq4p5, M, FirstKt>(p, qx, dots); break;
        case kFitqCodeFq5:    run_rt_sub_avx2<kFitqCodeFq5, M, FirstKt>(p, qx, dots); break;
        case kFitqCodeFq5p5:  run_rt_sub_avx2<kFitqCodeFq5p5, M, FirstKt>(p, qx, dots); break;
        case kFitqCodeFq6:    run_rt_sub_avx2<kFitqCodeFq6, M, FirstKt>(p, qx, dots); break;
        default: break;
    }
}

// Each `act_rows[t]` points at input block `b_lo` (so block `b` is `act_rows[t][b - b_lo]`).
template <int M>
__attribute__((target("avx2")))
void fitq2_accum_tiles_avx2_ptrs(const Fitq2SlotView & w, const Fitq2ActBlock * const * act_rows,
                                 int rt0, int rt1, int b_lo, int b_hi, float * const * y_ptrs) noexcept {
    constexpr int kRtBlk = fitq2_rt_blk(M);
    constexpr size_t kDotStride = fitq2_dot_stride(M);
    static_assert((kDotStride & 7u) == 0u, "interleaved 256-bit tile dots require 32B stride alignment");
    alignas(32) int32_t dots[size_t(M) * kDotStride];

    const int end_kt = b_hi << 3;
    const int nt = int(w.hdr.rows) >> 4;
    const size_t tb = size_t(w.tile_bytes);
    const size_t kt_stride = size_t(nt) * tb;
    const bool xor_sign = fitq_v2_xor_sign(w.hdr.code);
    const float centre_shift = fitq_v2_centre_shift(w.hdr.code);

    for (int b = b_lo; b < b_hi; ++b) {
        const int kt0 = b << 3;
        alignas(32) __m256i qx_all[8][M];
        for (int kt = 0; kt < 8; ++kt) {
            for (int t = 0; t < M; ++t) {
                const __m128i q16 = _mm_loadu_si128(
                    reinterpret_cast<const __m128i *>(act_rows[t][b - b_lo].q + kt * 16));
                qx_all[kt][t] = _mm256_broadcastsi128_si256(q16);
            }
        }
        const uint8_t * b_base = w.streams + size_t(kt0) * kt_stride;
        for (int rts = rt0; rts < rt1; rts += kRtBlk) {
            const int rte = std::min(rt1, rts + kRtBlk);
            const int sub_rows = (rte - rts) << 4;
            const size_t y_off = size_t(rts - rt0) << 4;

            for (int kt = 0; kt < 8; ++kt) {
                const int k_tile = kt0 + kt;
                const uint8_t * kt_base = b_base + size_t(kt) * kt_stride;
                RtPrefetch pf{};
                pf.kt_base = kt_base;
                pf.next1 = (k_tile + 1 < end_kt) ? (kt_base + kt_stride) : nullptr;
                pf.next2 = (k_tile + 2 < end_kt) ? (kt_base + 2u * kt_stride) : nullptr;
                pf.wrap_rt0 = rts;
                pf.wrap_end = rte;
                pf.rts = rts;
                pf.rte = rte;
                pf.prime_next1 = (b == b_lo && kt == 0);
                if (kt < 7) {
                    pf.wrap_base = pf.next1;
                } else if (rte < rt1) {
                    pf.wrap_base = b_base;
                    pf.wrap_rt0 = rte;
                    pf.wrap_end = std::min(rt1, rte + kRtBlk);
                } else if (b + 1 < b_hi) {
                    pf.wrap_base = b_base + 8u * kt_stride;
                    pf.wrap_rt0 = rt0;
                    pf.wrap_end = std::min(rt1, rt0 + kRtBlk);
                }
                if (kt == 0) dispatch_rt_sub_avx2<M, true>(w.hdr.code, pf, qx_all[kt], dots);
                else dispatch_rt_sub_avx2<M, false>(w.hdr.code, pf, qx_all[kt], dots);
            }
            // Fold exact int32 block dots -> FP32 matching fitq2_a8_block128_matvec:
            // dot_s8 = dot_u8 - q_bias * qsum (q_bias = 128 for fq5/fq5p5/fq6, else 0);
            // y[r] += (float(dot_s8) - centre_shift * float(qsum)) * step_b
            const int32_t q_bias = xor_sign ? 128 : 0;
            for (int t = 0; t < M; ++t) {
                const auto & ab = act_rows[t][b - b_lo];
                const __m256i vqbias = _mm256_set1_epi32(ab.qsum * q_bias);
                const __m256 vcterm = _mm256_set1_ps(centre_shift * float(ab.qsum));
                const __m256 vstep = _mm256_set1_ps(ab.step);
                const int32_t * dp = dots + size_t(t) * kDotStride;
                float * yp = y_ptrs[t] + y_off;
                if (b == b_lo) fitq2_avx2::fold_dot_groups_avx2<true>(dp, yp, sub_rows, vqbias, vcterm, vstep);
                else fitq2_avx2::fold_dot_groups_avx2<false>(dp, yp, sub_rows, vqbias, vcterm, vstep);
            }
        }
    }
}

__attribute__((target("avx2")))
void fitq2_matmul_tiles_avx2_ptrs(const Fitq2SlotView & w, const Fitq2ActBlock * const * act_rows, int m,
                                  int rt_lo, int rt_hi, int b_lo, int b_hi, float * const * y_ptrs) noexcept {
    int t0 = 0;
    while (t0 + 6 <= m) { fitq2_accum_tiles_avx2_ptrs<6>(w, act_rows + t0, rt_lo, rt_hi, b_lo, b_hi, y_ptrs + t0); t0 += 6; }
    const int rem = m - t0;
    if (rem == 5) fitq2_accum_tiles_avx2_ptrs<5>(w, act_rows + t0, rt_lo, rt_hi, b_lo, b_hi, y_ptrs + t0);
    else if (rem == 4) fitq2_accum_tiles_avx2_ptrs<4>(w, act_rows + t0, rt_lo, rt_hi, b_lo, b_hi, y_ptrs + t0);
    else if (rem == 3) fitq2_accum_tiles_avx2_ptrs<3>(w, act_rows + t0, rt_lo, rt_hi, b_lo, b_hi, y_ptrs + t0);
    else if (rem == 2) fitq2_accum_tiles_avx2_ptrs<2>(w, act_rows + t0, rt_lo, rt_hi, b_lo, b_hi, y_ptrs + t0);
    else if (rem == 1) fitq2_accum_tiles_avx2_ptrs<1>(w, act_rows + t0, rt_lo, rt_hi, b_lo, b_hi, y_ptrs + t0);
}

#endif

void fitq2_matmul_tiles_scalar_ptrs(const Fitq2SlotView & w, const Fitq2ActBlock * const * act_rows, int m,
                                    int rt_lo, int rt_hi, int b_lo, int b_hi, float * const * y_ptrs) noexcept {
    constexpr int kRtBlk = 8;  // 128 rows = 6 * 128 * 4B = 3 KiB stack scratch (zero heap allocs)
    int32_t dots[kFitq2SubM][kRtBlk * 16];
    uint8_t tile_u8[256];

    const int nt = int(w.hdr.rows) >> 4;
    const size_t tb = size_t(w.tile_bytes);
    const int32_t q_bias = fitq_v2_xor_sign(w.hdr.code) ? 128 : 0;
    const float centre_shift = fitq_v2_centre_shift(w.hdr.code);

    for (int t0 = 0; t0 < m; t0 += kFitq2SubM) {
        const int cur_m = std::min(kFitq2SubM, m - t0);
        for (int b = b_lo; b < b_hi; ++b) {
            const int kt0 = b << 3;
            for (int rts = rt_lo; rts < rt_hi; rts += kRtBlk) {
                const int rte = std::min(rt_hi, rts + kRtBlk);
                const int sub_rows = (rte - rts) << 4;
                const size_t y_off = size_t(rts - rt_lo) << 4;
                for (int t = 0; t < cur_m; ++t) std::fill_n(dots[t], size_t(sub_rows), 0);
                for (int kt = 0; kt < 8; ++kt) {
                    const uint8_t * kt_base = w.streams + size_t(kt0 + kt) * size_t(nt) * tb;
                    for (int rt = rts; rt < rte; ++rt) {
                        decode_tile_scalar(w.hdr.code, kt_base + size_t(rt) * tb, tile_u8);
                        const size_t roff = size_t(rt - rts) * 16u;
                        for (int t = 0; t < cur_m; ++t) {
                            const int8_t * qp = act_rows[t0 + t][b - b_lo].q + kt * 16;
                            int32_t * dp = dots[t] + roff;
                            for (int i = 0; i < 16; ++i) {
                                int32_t acc = 0;
                                const uint8_t * trow = tile_u8 + i * 16;
                                for (int j = 0; j < 16; ++j) acc += (int32_t(trow[j]) - q_bias) * int32_t(qp[j]);
                                dp[i] += acc;
                            }
                        }
                    }
                }
                for (int t = 0; t < cur_m; ++t) {
                    const auto & ab = act_rows[t0 + t][b - b_lo];
                    const float cterm = centre_shift * float(ab.qsum);
                    const int32_t * dp = dots[t];
                    float * yp = y_ptrs[t0 + t] + y_off;
                    if (b == b_lo) {
                        for (int r = 0; r < sub_rows; ++r) yp[r] = (float(dp[r]) - cterm) * ab.step;
                    } else {
                        for (int r = 0; r < sub_rows; ++r) yp[r] += (float(dp[r]) - cterm) * ab.step;
                    }
                }
            }
        }
    }
}

void fitq2_matmul_tiles_dispatch_ptrs(const Fitq2SlotView & w, const Fitq2ActBlock * const * act_rows, int m,
                                      int rt_lo, int rt_hi, int b_lo, int b_hi, float * const * y_ptrs) noexcept {
    const int nb = int(w.hdr.cols) >> 7;
    if (b_hi < 0) b_hi = nb;
    if (b_lo >= b_hi) return;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    if (cpu_has_avx2()) {
        fitq2_matmul_tiles_avx2_ptrs(w, act_rows, m, rt_lo, rt_hi, b_lo, b_hi, y_ptrs);
        return;
    }
#endif
    fitq2_matmul_tiles_scalar_ptrs(w, act_rows, m, rt_lo, rt_hi, b_lo, b_hi, y_ptrs);
}

void fitq2_matmul_bands_dispatch_ptrs(const Fitq2SlotView & w, const Fitq2ActBlock * const * act_rows, int m,
                                      int b_lo, int b_hi, float * const * y_ptrs) noexcept {
    fitq2_matmul_tiles_dispatch_ptrs(w, act_rows, m, b_lo << 3, b_hi << 3, 0, -1, y_ptrs);
    for (int t = 0; t < m; ++t) {
        for (int rb = b_lo; rb < b_hi; ++rb) {
            fitq2_finalize_band(w, rb, y_ptrs[t] + size_t(rb - b_lo) * 128u);
        }
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
__attribute__((target("avx2")))
void fitq2_reduce_band128_avx2(const float * base, int n_slices, size_t stride, float * dst128) noexcept {
    for (int r = 0; r < 128; r += 8) {
        __m256 acc = _mm256_loadu_ps(base + r);
        for (int s = 1; s < n_slices; ++s) {
            acc = _mm256_add_ps(acc, _mm256_loadu_ps(base + size_t(s) * stride + r));
        }
        _mm256_storeu_ps(dst128 + r, acc);
    }
}
#endif

// K-slices split one row's sum over threads, which moves the last bits with the thread count. The scalar kernels
// (arm64, MSVC, no AVX2) split by rows only, so any number of threads gives the same bytes as one.
inline bool fitq2_kslice_ok() noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    return cpu_has_avx2();
#else
    return false;
#endif
}

// Sum `n_slices` K-slice partial 128-row bands in fixed s = 0..n_slices-1 order and apply FITQ 2.0 epilogue.
inline void fitq2_reduce_finalize_band(const Fitq2SlotView & w, int blk128,
                                       const float * base, int n_slices, size_t stride, float * dst128) noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    if (cpu_has_avx2()) {
        fitq2_reduce_band128_avx2(base, n_slices, stride, dst128);
        fitq2_finalize_band(w, blk128, dst128);
        return;
    }
#endif
    std::memcpy(dst128, base, 128u * sizeof(float));
    for (int s = 1; s < n_slices; ++s) {
        const float * src = base + size_t(s) * stride;
        for (int r = 0; r < 128; ++r) dst128[r] += src[r];
    }
    fitq2_finalize_band(w, blk128, dst128);
}

struct ChunkRange { int lo = 0, hi = 0; };

inline ChunkRange balanced_chunk(int total, int chunks, int idx) noexcept {
    const int q = total / chunks, rem = total % chunks;
    const int lo = idx * q + std::min(idx, rem);
    return {lo, lo + q + (idx < rem ? 1 : 0)};
}

struct Fitq2WorkerTls {
    std::vector<Fitq2ActBlock> ag, au, ad;
    std::vector<float> g, u, d;
};

inline Fitq2WorkerTls & fitq2_worker_tls() noexcept {
    thread_local Fitq2WorkerTls tls;
    return tls;
}

template <typename T>
inline void grow_vec(std::vector<T> & v, size_t n) {
    if (v.size() < n) v.resize(n);
}

// Exact integer 1-thread matmul cost in units of 1/25 (matches measured M=1..6: +0.28 = +7/25 per extra
// token within a kFitq2SubM pass); provides exact strict weak ordering for LPT sorting with zero FP drift.
inline int64_t fitq2_nt_weight_i25(int nt) noexcept {
    const int64_t full = int64_t(nt / kFitq2SubM);
    const int64_t rem = int64_t(nt % kFitq2SubM);
    int64_t w = full * int64_t(25 + 7 * (kFitq2SubM - 1));
    if (rem > 0) w += int64_t(25) + int64_t(7) * (rem - 1);
    return w;
}

inline double fitq2_nt_weight(int nt) noexcept { return double(fitq2_nt_weight_i25(nt)) * 0.04; }

struct PlanNtsRange {
    bool ok = false;
    int min_nt = 0;
    int max_nt = 0;
};

PlanNtsRange validate_plan_nts(const int * nts, int ne, int n_units, int * out_chunks) noexcept {
    if (ne <= 0 || !nts || !out_chunks) return {};
    if (n_units <= 0) {
        std::fill_n(out_chunks, size_t(ne), 0);
        return {};
    }
    int lo = nts[0], hi = nts[0];
    for (int i = 0; i < ne; ++i) {
        if (nts[i] <= 0) {
            std::fill_n(out_chunks, size_t(ne), 0);
            return {};
        }
        lo = std::min(lo, nts[i]);
        hi = std::max(hi, nts[i]);
    }
    return {true, lo, hi};
}

}  // namespace

int fitq2_pick_chunks(int n_units, int ne, int eff_threads, bool hetero, int max_chunks) noexcept {
    if (n_units <= 1 || ne <= 0 || eff_threads <= 1) return 1;
    constexpr double kSplitOverhead = 0.025;
    const int64_t c_th = (int64_t(eff_threads) * 2 + int64_t(ne) - 1) / int64_t(ne);
    int64_t c_max64 = std::min<int64_t>(n_units, std::max<int64_t>(1, c_th));
    if (max_chunks > 0) c_max64 = std::min<int64_t>(c_max64, max_chunks);
    const int64_t c_min = (hetero && c_max64 >= 2) ? 2 : 1;
    int64_t best_c = c_min;
    double best_cost = 1e30;
    for (int64_t c = c_min; c <= c_max64; ++c) {
        const int64_t tasks = int64_t(ne) * c;
        const int64_t waves = (tasks + int64_t(eff_threads) - 1) / int64_t(eff_threads);
        const int64_t max_u = 1 + (int64_t(n_units) - 1) / c;
        const double cost = double(waves) * double(max_u) * (1.0 + kSplitOverhead * double(c - 1));
        if (cost < best_cost - 1e-6) {
            best_cost = cost;
            best_c = c;
        }
    }
    return int(best_c);
}

int fitq2_plan_prop_chunks(const int * nts, int ne, int n_units, int eff_threads,
                           int max_chunks, int * out_chunks) noexcept {
    const PlanNtsRange r = validate_plan_nts(nts, ne, n_units, out_chunks);
    if (!r.ok) return 0;
    std::fill_n(out_chunks, size_t(ne), 1);
    const int c_lim = (max_chunks > 0) ? std::min(n_units, max_chunks) : n_units;
    if (c_lim <= 1 || eff_threads <= 1) return ne;

    if (r.min_nt == r.max_nt || ne >= eff_threads) {
        const int max_c_fit = std::max(1, std::numeric_limits<int>::max() / ne);
        const int c = fitq2_pick_chunks(n_units, ne, eff_threads, (r.max_nt - r.min_nt) > 1, std::min(c_lim, max_c_fit));
        std::fill_n(out_chunks, size_t(ne), c);
        return int(int64_t(ne) * int64_t(c));
    }

    auto task_cost = [n_units, nts](int i, int c) noexcept -> double {
        const int u = 1 + (n_units - 1) / c;
        return fitq2_nt_weight(nts[i]) * double(u) * (1.0 + 0.02 * double(c - 1));
    };
    auto find_worst = [&]() noexcept -> std::pair<int, double> {
        int worst = 0;
        double worst_c = task_cost(0, out_chunks[0]);
        for (int i = 1; i < ne; ++i) {
            const double c = task_cost(i, out_chunks[i]);
            if (c > worst_c + 1e-9 || (std::fabs(c - worst_c) <= 1e-9 && nts[i] > nts[worst])) {
                worst_c = c;
                worst = i;
            }
        }
        return {worst, worst_c};
    };

    int total_tasks = ne;
    auto [worst, best_max] = find_worst();
    int bumped[256];
    int n_bump = 0;
    for (int t = ne; t < eff_threads && out_chunks[worst] < c_lim && n_bump < 256; ++t) {
        ++out_chunks[worst];
        bumped[n_bump++] = worst;
        auto [nw, nm] = find_worst();
        worst = nw;
        if (nm < best_max - 1e-6) {
            best_max = nm;
            total_tasks += n_bump;
            n_bump = 0;
        }
    }
    for (int k = 0; k < n_bump; ++k) --out_chunks[bumped[k]];
    return total_tasks;
}

int fitq2_plan_lpt_kslice(const int * nts, int ne, int n_units, int eff_threads,
                          int max_chunks, int * out_chunks, int * out_lpt_sims) noexcept {
    constexpr int kMats = 2;  // split SwiGLU gate + up matrices per expert
    if (out_lpt_sims) *out_lpt_sims = 0;
    const PlanNtsRange r = validate_plan_nts(nts, ne, n_units, out_chunks);
    if (!r.ok) return 0;
    const int64_t base_tasks64 = int64_t(ne) * int64_t(kMats);
    if (base_tasks64 > int64_t(std::numeric_limits<int>::max())) {
        std::fill_n(out_chunks, size_t(ne), 0);
        return 0;
    }
    std::fill_n(out_chunks, size_t(ne), 1);
    const int c_lim = (max_chunks > 0) ? std::min(n_units, max_chunks) : n_units;
    if (c_lim <= 1 || eff_threads <= 1) return int(base_tasks64);

    constexpr int kMaxLptTasks = 256;
    const int th = std::clamp(eff_threads, 1, kMaxLptTasks);
    const int64_t task_cap64 = std::min<int64_t>(kMaxLptTasks, std::max<int64_t>((3 * th) / 2, base_tasks64 + th / 2));
    if (r.min_nt == r.max_nt || eff_threads > kMaxLptTasks || base_tasks64 >= task_cap64) {
        const int max_c_fit = std::max(1, int(int64_t(std::numeric_limits<int>::max()) / base_tasks64));
        const int c = fitq2_pick_chunks(n_units, int(base_tasks64), th, (r.max_nt - r.min_nt) > 1,
                                        std::min(c_lim, max_c_fit));
        std::fill_n(out_chunks, size_t(ne), c);
        return int(base_tasks64 * int64_t(c));
    }
    if (base_tasks64 + int64_t(kMats) > task_cap64) return int(base_tasks64);

    int cand[kMaxLptTasks];
    double wts[kMaxLptTasks];
    double cur_w[kMaxLptTasks];
    double base_slots = 0.0;
    double total_work = 0.0;
    for (int i = 0; i < ne; ++i) {
        cand[i] = 1;
        wts[i] = fitq2_nt_weight(nts[i]);
        cur_w[i] = wts[i] * double(n_units);
        base_slots += double(nts[i]);
        total_work += double(kMats) * cur_w[i];
    }
    // Exact monotonic lower bounds across all future splits: total_work is invariant, every expert is capped
    // at c_lim slices (min task weight >= min_task_w), and both ceil(cur_tasks / th) and slot_pen only grow.
    const double min_mk =
        std::max(total_work / double(th), fitq2_nt_weight(r.max_nt) * double(1 + (n_units - 1) / c_lim)) * (1.0 - 1e-9);
    const double min_task_w = fitq2_nt_weight(r.min_nt) * double(n_units / c_lim) * (1.0 - 1e-9);
    auto slot_penalty = [base_slots](double tot_slots) noexcept -> double {
        // Penalize growth in partial reduction slots (sum(nt_i * c_i) / sum(nt_i)) to avoid over-splitting.
        return 1.0 + 0.06 * (tot_slots / base_slots - 1.0);
    };

    int lpt_sims = 0;
    auto eval_lpt = [&](int cur_tasks, double max_single_w, double slot_pen) noexcept -> double {
        double mk = max_single_w;
        if (cur_tasks > th) {
            ++lpt_sims;
            struct Run { double w; int cnt; };
            Run runs[kMaxLptTasks];
            int n_runs = 0;
            for (int i = 0; i < ne; ++i) {
                const int c = cand[i];
                if (c == 1) {
                    runs[n_runs++] = {cur_w[i], kMats};
                } else {
                    const int q = n_units / c, rem = n_units % c;
                    if (rem > 0) runs[n_runs++] = {wts[i] * (double(q) + 1.0), kMats * rem};
                    runs[n_runs++] = {wts[i] * double(q), kMats * (c - rem)};
                }
            }
            std::sort(runs, runs + n_runs, [](const Run & a, const Run & b) noexcept { return a.w > b.w; });
            double tw[kMaxLptTasks];
            int nt_w = 0;
            for (int ri = 0; ri < n_runs; ++ri) {
                for (int k = 0; k < runs[ri].cnt; ++k) tw[nt_w++] = runs[ri].w;
            }
            // First `th` largest tasks go 1-per-core; by pigeonhole, only the `m = min(th, nt_w - th)`
            // lightest initial cores can ever become minimum during the remaining `nt_w - th` steps.
            // Storing them in reverse yields an already-valid ascending min-heap in O(m).
            const int m = std::min(th, nt_w - th);
            double heap[kMaxLptTasks];
            for (int k = 0; k < m; ++k) heap[k] = tw[th - 1 - k];
            for (int k = th; k < nt_w; ++k) {
                const double val = heap[0] + tw[k];
                int p = 0;
                while (true) {
                    int ch = 2 * p + 1;
                    if (ch >= m) break;
                    if (ch + 1 < m && heap[ch + 1] < heap[ch]) ++ch;
                    if (val <= heap[ch]) break;
                    heap[p] = heap[ch];
                    p = ch;
                }
                heap[p] = val;
            }
            mk = tw[0];
            for (int k = 0; k < m; ++k) mk = std::max(mk, heap[k]);
        }
        return mk * slot_pen;
    };

    int total_exp_chunks = ne;
    int best_exp_chunks = ne;
    double tot_slots = base_slots;
    double best_cost = eval_lpt(int(base_tasks64), fitq2_nt_weight(r.max_nt) * double(n_units), 1.0);
    while ((int64_t(total_exp_chunks) + 1) * int64_t(kMats) <= task_cap64) {
        int worst = -1;
        double worst_w = -1.0;
        for (int i = 0; i < ne; ++i) {
            if (cand[i] >= c_lim) continue;
            const double w = cur_w[i];
            if (worst < 0 || w > worst_w + 1e-9 || (std::fabs(w - worst_w) <= 1e-9 && nts[i] > nts[worst])) {
                worst = i;
                worst_w = w;
            }
        }
        if (worst < 0) break;
        ++cand[worst];
        cur_w[worst] = wts[worst] * double(1 + (n_units - 1) / cand[worst]);
        ++total_exp_chunks;
        tot_slots += double(nts[worst]);
        const int cur_tasks = total_exp_chunks * kMats;
        const double slot_pen = slot_penalty(tot_slots);
        const double step_min_mk = std::max(min_mk, double((cur_tasks + th - 1) / th) * min_task_w);
        if (step_min_mk * slot_pen >= best_cost) break;
        const double cur_max_w = *std::max_element(cur_w, cur_w + ne);
        if (cur_tasks > th) {
            // Current candidate's makespan is at least cur_max_w; skip plateau steps without spending a sim.
            if (cur_max_w * (1.0 - 1e-9) * slot_pen >= best_cost) continue;
            if (lpt_sims >= kFitq2MaxLptSims) break;
        }
        const double cost = eval_lpt(cur_tasks, cur_max_w, slot_pen);
        if (cost < best_cost - 1e-6) {
            best_cost = cost;
            best_exp_chunks = total_exp_chunks;
            std::copy_n(cand, size_t(ne), out_chunks);
        }
    }
    if (out_lpt_sims) *out_lpt_sims = lpt_sims;
    return best_exp_chunks * kMats;
}

int fitq2_plan_fused_experts(int ne, int min_nt, int max_nt, int wave_max_nt, int eff_threads,
                             bool fast_2mat_fq3p5, int f_blks) noexcept {
    if (ne <= 0 || min_nt <= 0 || max_nt < min_nt || f_blks <= 0) return 0;
    if (eff_threads <= 1) return ne;
    if (ne >= eff_threads) {
        if ((ne % eff_threads) == 0 || ne >= 2 * eff_threads) return ne;
        const int rem = ne - eff_threads;
        // Fast AVX2 2-mat fq3p5 with > 1.5 waves (e.g. ne = 25..31 on 16t) or balanced tails where
        // K-slicing would not subdivide further run 0-barrier all-fused instead of paying 3 tail barriers.
        if (fast_2mat_fq3p5 && max_nt <= 4 && rem > (eff_threads / 2)) return ne;
        if (max_nt - min_nt <= 1 && fitq2_pick_chunks(f_blks, rem, eff_threads) == 1) return ne;
        if (wave_max_nt - min_nt <= 1 || (fast_2mat_fq3p5 && wave_max_nt <= 4)) return eff_threads;
        return 0;
    }
    const int fused_min_ne = std::max(2, (eff_threads * 3 + 7) / 8);
    if (ne < fused_min_ne) return 0;
    if (max_nt - min_nt <= 1 &&
        (max_nt <= 2 || (ne >= (eff_threads * 3) / 4 && max_nt <= 4) ||
         fitq2_pick_chunks(f_blks, ne, eff_threads) == 1)) {
        return ne;
    }
    // For fast AVX2 2-mat fq3p5, 1-wave 0-barrier fused hides a heavy expert behind DRAM only when
    // enough concurrent experts keep DRAM busy (ne > T/2 for max_nt <= 3; ne >= 3T/4 for max_nt == 4).
    // Smaller heterogeneous batches (e.g. het10 with max_nt=4) run proportional par_idx to split only the straggler.
    const int need_ne = (max_nt >= 4) ? ((eff_threads * 3) / 4) : (eff_threads / 2 + 1);
    return (fast_2mat_fq3p5 && max_nt <= 4 && ne >= need_ne) ? ne : 0;
}

bool fitq2_cpu_fast() noexcept { return cpu_has_avx2(); }

uint8_t fitq2_slot_code(int rows, int cols, size_t slot_bytes) noexcept {
    return fitq2_slot_code_impl(rows, cols, slot_bytes, nullptr);
}

bool fitq2_slot_parse(const void * body, size_t body_bytes, int rows, int cols, Fitq2SlotView & out) noexcept {
    out = Fitq2SlotView{};
    if (!body || (reinterpret_cast<uintptr_t>(body) & 3u) != 0) return false;
    if (body_bytes < sizeof(FitqMat) || rows <= 0 || cols <= 0 || (rows & 127) != 0 || (cols & 127) != 0)
        return false;
    FitqMat hdr{};
    std::memcpy(&hdr, body, sizeof(hdr));
    if (hdr.magic != FitqMat{}.magic) return false;
    if (!fitq_is_v2_packed_code(hdr.code)) return false;
    if (hdr.rows != uint32_t(rows) || hdr.cols != uint32_t(cols)) return false;
    if (hdr.rot_in_log2 != 7 || (hdr.rot_out_log2 != 0 && hdr.rot_out_log2 != 7)) return false;
    for (uint32_t r : hdr.reserved) if (r != 0) return false;
    const bool has_out = (hdr.rot_out_log2 == 7);
    if (hdr.flags != fitq2_flags(has_out)) return false;
    if (uint64_t(hdr.sign_bytes) != uint64_t(cols >> 3) ||
        uint64_t(hdr.row_scale_bytes) != uint64_t(rows) * 4u ||
        uint64_t(hdr.out_sign_bytes) != (has_out ? uint64_t(rows >> 3) : 0u))
        return false;
    if (!std::isfinite(hdr.unit) || hdr.unit <= 0.0f || hdr.centre != fitq_code_centre(hdr.code)) return false;
    const uint32_t tb = fitq_tile_bytes(hdr.code);
    const uint64_t want_stream = uint64_t(rows >> 4) * uint64_t(cols >> 4) * uint64_t(tb);
    if (uint64_t(hdr.stream_bytes) != want_stream) return false;
    if (hdr.slot_bytes == 0 || (hdr.slot_bytes & 63u) != 0 || size_t(hdr.slot_bytes) > body_bytes) return false;
    const uint64_t st_off = fitq_stream_offset(hdr, true);
    if (st_off > hdr.slot_bytes || uint64_t(hdr.stream_bytes) > uint64_t(hdr.slot_bytes) - st_off) return false;

    const auto * base = static_cast<const uint8_t *>(body);
    out.hdr = hdr;
    out.in_signs = base + sizeof(FitqMat);
    out.row_scales = reinterpret_cast<const float *>(base + sizeof(FitqMat) + hdr.sign_bytes);
    out.out_signs = has_out ? (base + sizeof(FitqMat) + hdr.sign_bytes + hdr.row_scale_bytes) : nullptr;
    out.streams = base + st_off;
    out.tile_bytes = tb;
    return true;
}

void fitq2_seed_cal_slot(char * dst, size_t slot_bytes, int rows, int cols, int seed) noexcept {
    bool rot_out_128 = true;
    const uint8_t code = fitq2_slot_code_impl(rows, cols, slot_bytes, &rot_out_128);
    if (!dst || code == 0) return;
    FitqMat hdr{};
    hdr.code = code;
    hdr.rot_in_log2 = 7;
    hdr.rot_out_log2 = rot_out_128 ? 7 : 0;
    hdr.flags = fitq2_flags(rot_out_128);
    hdr.rows = uint32_t(rows);
    hdr.cols = uint32_t(cols);
    hdr.sign_bytes = uint32_t(cols >> 3);
    hdr.row_scale_bytes = uint32_t(uint64_t(rows) * 4u);
    hdr.out_sign_bytes = rot_out_128 ? uint32_t(rows >> 3) : 0u;
    hdr.stream_bytes = uint32_t(uint64_t(rows >> 4) * uint64_t(cols >> 4) * uint64_t(fitq_tile_bytes(code)));
    hdr.slot_bytes = uint32_t(slot_bytes);
    hdr.unit = 0.05f;
    hdr.centre = fitq_code_centre(code);
    std::memcpy(dst, &hdr, sizeof(hdr));
    const size_t in_off = sizeof(FitqMat);
    std::memset(dst + in_off, 0xAA, hdr.sign_bytes);
    const size_t sc_off = in_off + hdr.sign_bytes;
    const unsigned useed = unsigned(seed);
    for (int r = 0; r < rows; ++r) {
        const float val = 0.5f + 0.25f * float((unsigned(r) + useed) & 3u);
        std::memcpy(dst + sc_off + size_t(r) * 4u, &val, 4);
    }
    const size_t out_off = sc_off + hdr.row_scale_bytes;
    if (hdr.out_sign_bytes) std::memset(dst + out_off, 0x55, hdr.out_sign_bytes);
    const size_t st_off = size_t(fitq_stream_offset(hdr, true));
    if (st_off > out_off + hdr.out_sign_bytes)
        std::memset(dst + out_off + hdr.out_sign_bytes, 0, st_off - (out_off + hdr.out_sign_bytes));
    char * st = dst + st_off;
    const size_t seed_n = std::min<size_t>(hdr.stream_bytes, 4096u);
    for (size_t i = 0; i < seed_n; ++i)
        st[i] = char(uint8_t(((i * 131u + size_t(useed) * 37u + 17u) ^ (i >> 5)) & 0xffu));
    for (size_t pos = seed_n; pos < hdr.stream_bytes; pos += seed_n)
        std::memcpy(st + pos, st, std::min(seed_n, size_t(hdr.stream_bytes) - pos));
    const size_t st_end = st_off + hdr.stream_bytes;
    if (st_end < slot_bytes) std::memset(dst + st_end, 0, slot_bytes - st_end);
}

void fitq2_quantize_block128_scalar(const float * x128, const uint8_t * in_signs16, Fitq2ActBlock & out) noexcept {
    if (!x128 || !in_signs16) return;
    float blk[128];
    for (int i = 0; i < 128; ++i) {
        float v = round_bf16_f32_scalar(x128[i]) * kGain128;
        if ((in_signs16[i >> 3] >> (i & 7)) & 1u) v = -v;
        blk[i] = v;
    }
    fwht128_scalar(blk);
    float peak = 1e-8f;
    for (float v : blk) peak = std::max(peak, std::fabs(v));
    const float inv = 127.0f / peak;
    out.step = peak / 127.0f;
    int32_t qsum = 0;
    for (int i = 0; i < 128; ++i) {
        const int8_t q = round_rn_i8_clamped_scalar(blk[i] * inv);
        out.q[i] = q;
        qsum += int32_t(q);
    }
    out.qsum = qsum;
}

void fitq2_quantize_block128(const float * x128, const uint8_t * in_signs16, Fitq2ActBlock & out) noexcept {
    if (!x128 || !in_signs16) return;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    if (cpu_has_avx2()) {
        fitq2_quantize_block128_avx2(x128, in_signs16, out);
        return;
    }
#endif
    fitq2_quantize_block128_scalar(x128, in_signs16, out);
}

void fitq2_quantize_rows(const float * x_f32, const int * toks, int nt, int cols,
                         const uint8_t * in_signs, Fitq2ActBlock * dst) noexcept {
    if (!x_f32 || !in_signs || !dst || nt <= 0 || cols <= 0 || (cols & 127) != 0) return;
    const int nb = cols >> 7;
    for (int k = 0; k < nt; ++k) {
        const int tk = toks ? toks[k] : k;
        if (tk < 0) continue;
        const float * xr = x_f32 + size_t(tk) * size_t(cols);
        for (int b = 0; b < nb; ++b) {
            fitq2_quantize_block128(xr + size_t(b) * 128u, in_signs + size_t(b) * 16u,
                                    dst[size_t(k) * size_t(nb) + size_t(b)]);
        }
    }
}

void fitq2_finalize_band(const Fitq2SlotView & w, int blk128, float * y128) noexcept {
    if (!valid_slot_view(w) || !y128 || blk128 < 0 || blk128 >= int(w.hdr.rows >> 7)) return;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    if (cpu_has_avx2()) {
        fitq2_finalize_band_avx2(w, blk128, y128);
        return;
    }
#endif
    fitq2_finalize_band_scalar(w, blk128, y128);
}

void fitq2_matmul_tiles(const Fitq2SlotView & w, const Fitq2ActBlock * acts, int m,
                        int rt_lo, int rt_hi, float * const * y_ptrs) {
    if (!valid_slot_view(w) || !acts || !y_ptrs || m <= 0) return;
    const int nt = int(w.hdr.rows >> 4);
    if (rt_lo < 0 || rt_hi > nt || rt_lo >= rt_hi) return;
    const size_t nb = size_t(w.hdr.cols >> 7);
    const Fitq2ActBlock * ptrs[kFitq2SubM];
    for (int t0 = 0; t0 < m; t0 += kFitq2SubM) {
        const int cur = std::min(kFitq2SubM, m - t0);
        for (int t = 0; t < cur; ++t) ptrs[t] = acts + size_t(t0 + t) * nb;
        fitq2_matmul_tiles_dispatch_ptrs(w, ptrs, cur, rt_lo, rt_hi, 0, -1, y_ptrs + t0);
    }
}

void fitq2_matmul_bands_scalar(const Fitq2SlotView & w, const Fitq2ActBlock * acts, int m,
                               int b_lo, int b_hi, float * const * y_ptrs) {
    if (!valid_slot_view(w) || !acts || !y_ptrs || m <= 0) return;
    const int n_bands = int(w.hdr.rows >> 7);
    if (b_lo < 0 || b_hi > n_bands || b_lo >= b_hi) return;
    const size_t nb = size_t(w.hdr.cols >> 7);
    const Fitq2ActBlock * ptrs[kFitq2SubM];
    for (int t0 = 0; t0 < m; t0 += kFitq2SubM) {
        const int cur = std::min(kFitq2SubM, m - t0);
        for (int t = 0; t < cur; ++t) ptrs[t] = acts + size_t(t0 + t) * nb;
        fitq2_matmul_tiles_scalar_ptrs(w, ptrs, cur, b_lo << 3, b_hi << 3, 0, int(nb), y_ptrs + t0);
    }
    for (int t = 0; t < m; ++t) {
        for (int rb = b_lo; rb < b_hi; ++rb) {
            fitq2_finalize_band_scalar(w, rb, y_ptrs[t] + size_t(rb - b_lo) * 128u);
        }
    }
}

void fitq2_matmul_bands(const Fitq2SlotView & w, const Fitq2ActBlock * acts, int m,
                        int b_lo, int b_hi, float * const * y_ptrs) {
    if (!valid_slot_view(w) || !acts || !y_ptrs || m <= 0) return;
    const int n_bands = int(w.hdr.rows >> 7);
    if (b_lo < 0 || b_hi > n_bands || b_lo >= b_hi) return;
    fitq2_matmul_tiles(w, acts, m, b_lo << 3, b_hi << 3, y_ptrs);
    for (int t = 0; t < m; ++t) {
        for (int rb = b_lo; rb < b_hi; ++rb) {
            fitq2_finalize_band(w, rb, y_ptrs[t] + size_t(rb - b_lo) * 128u);
        }
    }
}

void fitq2_exec_experts(const Fitq2ExpertGroup * groups, int ne, int total_flat, int hidden, int ff,
                        bool has_gate, int eff_threads, const float * x_f32,
                        Fitq2Act128Fn act128, float act_param, Fitq2StoreBf16Fn store_bf16,
                        uint16_t * out_bf16, Fitq2BandScratch & scratch, Fitq2DispatchFn dispatch,
                        double * prof_up_ms, double * prof_dn_ms) {
    if (ne <= 0 || total_flat <= 0) return;
    struct Parsed { Fitq2SlotView g, u, d; };
    Parsed parsed_stack[64];
    std::vector<Parsed> parsed_heap;
    Parsed * parsed = parsed_stack;
    if (ne > 64) {
        parsed_heap.resize(static_cast<size_t>(ne));
        parsed = parsed_heap.data();
    }
    const size_t sign_b = size_t(hidden >> 3);
    bool shared_u = (ne > 1);
    bool shared_g = has_gate && (ne > 1);
    bool all_fq3p5 = !has_gate;
    for (int i = 0; i < ne; ++i) {
        const auto & grp = groups[i];
        if (grp.nt <= 0 || !grp.tok || !grp.out_row)
            throw std::invalid_argument("HostTierCpuExec: invalid FITQ 2.0 expert group");
        if (has_gate && !fitq2_slot_parse(grp.gate_w, grp.gate_bytes, ff, hidden, parsed[size_t(i)].g))
            throw std::runtime_error("HostTierCpuExec: invalid FITQ 2.0 gate block");
        if (!fitq2_slot_parse(grp.up_w, grp.up_bytes, ff, hidden, parsed[size_t(i)].u))
            throw std::runtime_error("HostTierCpuExec: invalid FITQ 2.0 up block");
        if (!fitq2_slot_parse(grp.down_w, grp.down_bytes, hidden, ff, parsed[size_t(i)].d))
            throw std::runtime_error("HostTierCpuExec: invalid FITQ 2.0 down block");
        if (all_fq3p5 && (parsed[size_t(i)].u.hdr.code != 3 || parsed[size_t(i)].d.hdr.code != 3))
            all_fq3p5 = false;
        if (i > 0) {
            if (shared_u && std::memcmp(parsed[size_t(i)].u.in_signs, parsed[0].u.in_signs, sign_b) != 0)
                shared_u = false;
            if (shared_g && std::memcmp(parsed[size_t(i)].g.in_signs, parsed[0].g.in_signs, sign_b) != 0)
                shared_g = false;
        }
    }
    const bool shared_gu_same =
        has_gate && shared_g && shared_u &&
        std::memcmp(parsed[0].g.in_signs, parsed[0].u.in_signs, sign_b) == 0;

    using SClock = std::chrono::steady_clock;
    auto sms = [](SClock::time_point a, SClock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const int h_blks = hidden >> 7, f_blks = ff >> 7, h_tiles = hidden >> 4;
    const auto t_start = (prof_up_ms || prof_dn_ms) ? SClock::now() : SClock::time_point{};

    auto run_stage = [&](int n_items, int work_units, const auto & fn, int inline_lim = 48) {
        if (work_units <= inline_lim || eff_threads <= 1) {
            for (int item = 0; item < n_items; ++item) fn(item);
        } else {
            dispatch(n_items, fn);
        }
    };

    // Deduplicate Stage 0 input Block-128 quantization across experts sharing identical `in_signs`
    // (100% of NemoChonk trunk MoE layers): quantizes only the U unique tokens once (typically U=1..7).
    int n_uniq_tok = 0;
    if (shared_u || shared_g) {
        scratch.uniq_toks.clear();
        scratch.uniq_toks.reserve(size_t(total_flat));
        for (int i = 0; i < ne; ++i) {
            for (int k = 0; k < groups[i].nt; ++k) scratch.uniq_toks.push_back(groups[i].tok[k]);
        }
        std::sort(scratch.uniq_toks.begin(), scratch.uniq_toks.end());
        scratch.uniq_toks.erase(std::unique(scratch.uniq_toks.begin(), scratch.uniq_toks.end()),
                                scratch.uniq_toks.end());
        n_uniq_tok = int(scratch.uniq_toks.size());
        if (int(scratch.tok_idx.size()) < total_flat) scratch.tok_idx.resize(size_t(total_flat));
        for (int i = 0; i < ne; ++i) {
            const auto & grp = groups[i];
            for (int k = 0; k < grp.nt; ++k) {
                const auto it = std::lower_bound(scratch.uniq_toks.begin(), scratch.uniq_toks.end(), grp.tok[k]);
                scratch.tok_idx[size_t(grp.off + k)] = int(it - scratch.uniq_toks.begin());
            }
        }
        const size_t need_uniq = size_t(n_uniq_tok) * size_t(h_blks);
        if (shared_u && scratch.act_u.size() < need_uniq) scratch.act_u.resize(need_uniq);
        if (shared_g && !shared_gu_same && scratch.act_g.size() < need_uniq) scratch.act_g.resize(need_uniq);
        const uint8_t * u_signs = parsed[0].u.in_signs;
        const uint8_t * g_signs = has_gate ? parsed[0].g.in_signs : nullptr;
        auto run_qu = [&](int item) {
            const int ui = item / h_blks, b = item % h_blks;
            const float * xr = x_f32 + size_t(scratch.uniq_toks[size_t(ui)]) * size_t(hidden) + size_t(b) * 128u;
            const size_t sl = size_t(ui) * size_t(h_blks) + size_t(b);
            if (shared_u) fitq2_quantize_block128(xr, u_signs + size_t(b) * 16u, scratch.act_u[sl]);
            if (shared_g && !shared_gu_same) fitq2_quantize_block128(xr, g_signs + size_t(b) * 16u, scratch.act_g[sl]);
        };
        run_stage(n_uniq_tok * h_blks, n_uniq_tok * h_blks, run_qu);
    }

    // Partition into 0-barrier fused per-expert linear streaming waves (`fused_idx`) and K-sliced /
    // band-parallel tail (`par_idx`) while preserving descending LPT order in `par_idx`.
    auto & fused_idx = scratch.fused_idx;
    auto & par_idx = scratch.par_idx;
    fused_idx.clear();
    par_idx.clear();
    int min_nt = groups[0].nt, max_nt = groups[0].nt;
    bool desc_nt = true;
    for (int i = 1; i < ne; ++i) {
        min_nt = std::min(min_nt, groups[i].nt);
        max_nt = std::max(max_nt, groups[i].nt);
        if (groups[i - 1].nt < groups[i].nt) desc_nt = false;
    }
    const bool fast_2mat_fq3p5 = all_fq3p5 && cpu_has_avx2();
    int wave_max_nt = max_nt;
    const bool need_partial_order =
        eff_threads > 1 && ne > eff_threads && ne < 2 * eff_threads;
    if (need_partial_order) {
        if (desc_nt) {
            wave_max_nt = groups[ne - eff_threads].nt;
        } else {
            auto & order = scratch.order;
            order.resize(size_t(ne));
            std::iota(order.begin(), order.end(), 0);
            for (int i = 1; i < ne; ++i) {
                const int key = order[size_t(i)];
                const int knt = groups[key].nt;
                int j = i - 1;
                while (j >= 0 && groups[order[size_t(j)]].nt > knt) {
                    order[size_t(j + 1)] = order[size_t(j)];
                    --j;
                }
                order[size_t(j + 1)] = key;
            }
            wave_max_nt = groups[order[size_t(eff_threads - 1)]].nt;
        }
    }
    int n_fused =
        fitq2_plan_fused_experts(ne, min_nt, max_nt, wave_max_nt, eff_threads, fast_2mat_fq3p5, f_blks);
    // For 3-mat SwiGLU with ne <= eff_threads / 2 (e.g. ne=6,7,8 on 16t), 0-barrier fused leaves >=50%
    // of cores idle while split_gu Stage 1 + 2-way K-slice Stage 3 saturates 2*ne cores (12-16 of 16)
    // with zero Stage 1 K-slice reduction.
    if (has_gate && fitq2_kslice_ok() && n_fused == ne && ne <= (eff_threads / 2)) n_fused = 0;
    if (n_fused == ne) {
        fused_idx.resize(size_t(ne));
        std::iota(fused_idx.begin(), fused_idx.end(), 0);
    } else if (n_fused > 0) {
        if (desc_nt) {
            fused_idx.resize(size_t(n_fused));
            std::iota(fused_idx.begin(), fused_idx.end(), ne - n_fused);
            par_idx.resize(size_t(ne - n_fused));
            std::iota(par_idx.begin(), par_idx.end(), 0);
        } else {
            const auto & order = scratch.order;
            fused_idx.assign(order.begin(), order.begin() + ptrdiff_t(n_fused));
            par_idx.assign(order.rbegin(), order.rend() - ptrdiff_t(n_fused));  // heaviest tail first (LPT)
        }
    } else {
        par_idx.resize(size_t(ne));
        std::iota(par_idx.begin(), par_idx.end(), 0);  // preserve input LPT order
    }

    auto act_quant_bands = [&](const float * g, const float * u, const uint8_t * d_signs,
                               int b_lo, int b_hi, Fitq2ActBlock * dst) {
        alignas(32) float act_buf[128];
        for (int b = b_lo; b < b_hi; ++b) {
            const size_t off = size_t(b - b_lo) * 128u;
            act128(g ? (g + off) : nullptr, u + off, act_buf, act_param);
            fitq2_quantize_block128(act_buf, d_signs + size_t(b) * 16u, dst[b - b_lo]);
        }
    };

    if (!fused_idx.empty()) {
        dispatch(int(fused_idx.size()), [&](int fi) {
            const int gi = fused_idx[size_t(fi)];
            const auto & grp = groups[gi];
            const auto & pv = parsed[size_t(gi)];
            auto & tls = fitq2_worker_tls();
            const size_t need_gu_a = size_t(kFitq2SubM) * size_t(h_blks);
            const size_t need_f = size_t(kFitq2SubM) * size_t(ff);
            if (has_gate && !shared_g) grow_vec(tls.ag, need_gu_a);
            if (!shared_u) grow_vec(tls.au, need_gu_a);
            grow_vec(tls.ad, size_t(kFitq2SubM) * size_t(f_blks));
            if (has_gate) grow_vec(tls.g, need_f);
            grow_vec(tls.u, need_f);
            grow_vec(tls.d, size_t(kFitq2SubM) * size_t(hidden));

            // Chunk tokens in groups of <= kFitq2SubM (matching AVX2 microkernel width): zero extra weight
            // passes and keeps per-worker scratch L2-hot (~270 KiB vs ~4.7 MiB at nt = 64).
            for (int k0 = 0; k0 < grp.nt; k0 += kFitq2SubM) {
                const int m = std::min(kFitq2SubM, grp.nt - k0);
                const Fitq2ActBlock * ag_p[kFitq2SubM];
                const Fitq2ActBlock * au_p[kFitq2SubM];
                if (has_gate) {
                    if (shared_g) {
                        const Fitq2ActBlock * base = shared_gu_same ? scratch.act_u.data() : scratch.act_g.data();
                        for (int k = 0; k < m; ++k)
                            ag_p[k] = base + size_t(scratch.tok_idx[size_t(grp.off + k0 + k)]) * size_t(h_blks);
                    } else {
                        fitq2_quantize_rows(x_f32, grp.tok + k0, m, hidden, pv.g.in_signs, tls.ag.data());
                        for (int k = 0; k < m; ++k) ag_p[k] = tls.ag.data() + size_t(k) * size_t(h_blks);
                    }
                }
                if (shared_u) {
                    for (int k = 0; k < m; ++k)
                        au_p[k] = scratch.act_u.data() + size_t(scratch.tok_idx[size_t(grp.off + k0 + k)]) * size_t(h_blks);
                } else {
                    fitq2_quantize_rows(x_f32, grp.tok + k0, m, hidden, pv.u.in_signs, tls.au.data());
                    for (int k = 0; k < m; ++k) au_p[k] = tls.au.data() + size_t(k) * size_t(h_blks);
                }
                float * gp[kFitq2SubM], * up[kFitq2SubM], * dp[kFitq2SubM];
                for (int k = 0; k < m; ++k) {
                    gp[k] = has_gate ? (tls.g.data() + size_t(k) * size_t(ff)) : nullptr;
                    up[k] = tls.u.data() + size_t(k) * size_t(ff);
                    dp[k] = tls.d.data() + size_t(k) * size_t(hidden);
                }
                if (has_gate) fitq2_matmul_bands_dispatch_ptrs(pv.g, ag_p, m, 0, f_blks, gp);
                fitq2_matmul_bands_dispatch_ptrs(pv.u, au_p, m, 0, f_blks, up);
                for (int k = 0; k < m; ++k) {
                    act_quant_bands(gp[k], up[k], pv.d.in_signs, 0, f_blks,
                                    tls.ad.data() + size_t(k) * size_t(f_blks));
                }
                fitq2_matmul_stream(pv.d, tls.ad.data(), m, dp);
                for (int k = 0; k < m; ++k)
                    store_bf16(dp[k], out_bf16 + size_t(grp.out_row[k0 + k]) * size_t(hidden), hidden);
            }
        });
        if (par_idx.empty()) {
            if (prof_up_ms) *prof_up_ms += sms(t_start, SClock::now());
            return;
        }
    }

    // Balanced proportional N-band / K-sliced execution across all `eff_threads` cores (bit-deterministic
    // at fixed `(p_ne, eff_threads)` and <= 1 BF16 ULP vs 1t under K-slice FP32 reassociation):
    const int p_ne = int(par_idx.size());
    auto & par_off = scratch.par_off;
    auto & par_nts = scratch.par_nts;
    par_off.resize(size_t(p_ne));
    par_nts.resize(size_t(p_ne));
    int par_flat = 0;
    int par_min_nt = groups[par_idx[0]].nt, par_max_nt = par_min_nt;
    for (int pi = 0; pi < p_ne; ++pi) {
        const int gi = par_idx[size_t(pi)];
        par_off[size_t(pi)] = par_flat;
        par_nts[size_t(pi)] = groups[gi].nt;
        par_flat += groups[gi].nt;
        par_min_nt = std::min(par_min_nt, groups[gi].nt);
        par_max_nt = std::max(par_max_nt, groups[gi].nt);
    }
    const bool par_hetero = (par_max_nt > par_min_nt + 1);
    const size_t need_gu_a = size_t(par_flat) * size_t(h_blks);
    if (has_gate && !shared_g) grow_vec(scratch.act_g, need_gu_a);
    if (!shared_u) grow_vec(scratch.act_u, need_gu_a);

    auto gu_act_ptr = [&](bool is_gate, size_t flat, size_t pflat) noexcept -> const Fitq2ActBlock * {
        if (is_gate) {
            const Fitq2ActBlock * gbase = shared_gu_same ? scratch.act_u.data() : scratch.act_g.data();
            return gbase + (shared_g ? size_t(scratch.tok_idx[flat]) : pflat) * size_t(h_blks);
        }
        return scratch.act_u.data() + (shared_u ? size_t(scratch.tok_idx[flat]) : pflat) * size_t(h_blks);
    };
    auto fill_tasks = [&](const std::vector<int> & chunks, int total) {
        scratch.tasks.clear();
        scratch.tasks.reserve(size_t(total));
        for (int pi = 0; pi < p_ne; ++pi) {
            const int c = chunks[size_t(pi)];
            for (int ci = 0; ci < c; ++ci) scratch.tasks.emplace_back(pi, ci);
        }
    };
    auto sort_tasks_lpt = [&](const std::vector<int> & chunks, int n_units) {
        std::stable_sort(scratch.tasks.begin(), scratch.tasks.end(),
                         [&](const std::pair<int, int> & a, const std::pair<int, int> & b) {
            const ChunkRange ka = balanced_chunk(n_units, chunks[size_t(a.first)], a.second);
            const ChunkRange kb = balanced_chunk(n_units, chunks[size_t(b.first)], b.second);
            const int64_t wa = fitq2_nt_weight_i25(par_nts[size_t(a.first)]) * int64_t(ka.hi - ka.lo);
            const int64_t wb = fitq2_nt_weight_i25(par_nts[size_t(b.first)]) * int64_t(kb.hi - kb.lo);
            return wa > wb;
        });
    };

    // Stage 0 (only for non-shared in_signs): input Block-128 quantization.
    if (!shared_u || (has_gate && !shared_g)) {
        run_stage(p_ne * h_blks, par_flat * h_blks, [&](int item) {
            const int pi = item / h_blks, b = item % h_blks;
            const int gi = par_idx[size_t(pi)];
            const int poff = par_off[size_t(pi)];
            const auto & grp = groups[gi];
            const auto & pv = parsed[size_t(gi)];
            for (int k = 0; k < grp.nt; ++k) {
                const float * xr = x_f32 + size_t(grp.tok[k]) * size_t(hidden) + size_t(b) * 128u;
                const size_t sl = size_t(poff + k) * size_t(h_blks) + size_t(b);
                if (has_gate && !shared_g) fitq2_quantize_block128(xr, pv.g.in_signs + size_t(b) * 16u, scratch.act_g[sl]);
                if (!shared_u) fitq2_quantize_block128(xr, pv.u.in_signs + size_t(b) * 16u, scratch.act_u[sl]);
            }
        });
    }

    // Stage 1+2+3 (fused single-dispatch 2-mat wide-F path): when a 2-mat layer has wide `f_blks`
    // (>= 3 * kMinUpNbandWidth, e.g. F = 5632..7168), up's N-band [fb.lo, fb.hi) matches down's K-slice
    // [fb.lo, fb.hi) 1:1. Each task streams up -> act128 + quant_d into L1-hot thread-local blocks ->
    // down K-slice in ONE dispatch barrier (zero up partials, zero shared act_d traffic), followed only
    // by the compact H-row reduction on split experts.
    constexpr size_t kMaxKSliceRowSlots = 512u;
    constexpr int kMinUpNbandWidth = 14;
    const bool kslice_ok = fitq2_kslice_ok();
    const int kslice_max = std::min(eff_threads, 32);
    auto & chunks = scratch.chunks;
    auto & dn_slot_off = scratch.slot_off;
    auto & split_idx = scratch.split_idx;
    auto reduce_split_down = [&](size_t split_slots) {
        const int n_split = int(split_idx.size());
        const int split_work = int(split_slots) * h_blks;
        // Stage 3b only adds small L3-hot FP32 partials + FWHT-128 + BF16 store (~5-8 us inline for <= 256
        // slice-bands vs ~20-35 us thread-pool barrier); keep Stage 1b (tanh+quantize) at the 48 threshold.
        run_stage(n_split * h_blks, split_work, [&](int item) {
            const int pi = split_idx[size_t(item / h_blks)];
            const int hb = item % h_blks;
            const int ns = chunks[size_t(pi)];
            const size_t slot_base = size_t(dn_slot_off[size_t(pi)]);
            const int gi = par_idx[size_t(pi)];
            const auto & grp = groups[gi];
            const auto & pv = parsed[size_t(gi)];
            alignas(32) float y128[128];
            const size_t r0 = size_t(hb) * 128u;
            for (int k = 0; k < grp.nt; ++k) {
                const size_t base_s = (slot_base + size_t(k) * size_t(ns)) * size_t(hidden);
                fitq2_reduce_finalize_band(pv.d, hb, scratch.dn_fp32.data() + base_s + r0, ns, size_t(hidden), y128);
                store_bf16(y128, out_bf16 + size_t(grp.out_row[k]) * size_t(hidden) + r0, 128);
            }
        }, /*inline_lim=*/256);
    };

    auto plan_split_down = [&](int max_c, bool require_split, int & out_tasks, size_t & out_slots) -> bool {
        out_tasks = fitq2_plan_prop_chunks(par_nts.data(), p_ne, f_blks, eff_threads, max_c, chunks.data());
        split_idx.clear();
        dn_slot_off.resize(size_t(p_ne));
        out_slots = 0;
        if (out_tasks <= 0) return false;
        for (int pi = 0; pi < p_ne; ++pi) {
            const int ns = chunks[size_t(pi)];
            if (ns > 1) {
                const size_t add = size_t(par_nts[size_t(pi)]) * size_t(ns);
                if (add > kMaxKSliceRowSlots - out_slots) {
                    split_idx.clear();
                    return false;
                }
                dn_slot_off[size_t(pi)] = int(out_slots);
                out_slots += add;
                split_idx.push_back(pi);
            }
        }
        if (require_split && split_idx.empty()) return false;
        if (out_slots > 0) grow_vec(scratch.dn_fp32, out_slots * size_t(hidden));
        fill_tasks(chunks, out_tasks);
        if (par_min_nt != par_max_nt) sort_tasks_lpt(chunks, f_blks);
        return true;
    };

    chunks.resize(size_t(p_ne));
    if (!has_gate && kslice_ok && f_blks >= 3 * kMinUpNbandWidth) {
        const int min_band = (p_ne == 1) ? (kMinUpNbandWidth / 2) : kMinUpNbandWidth;
        const int wave_c_cap =
            (par_min_nt == par_max_nt || p_ne >= eff_threads) ? std::max(2, eff_threads / p_ne) : kslice_max;
        const int max_c_lim = std::min({kslice_max, f_blks / min_band, wave_c_cap});
        int f_tasks = 0;
        size_t split_slots = 0;
        if (plan_split_down(max_c_lim, /*require_split=*/false, f_tasks, split_slots)) {
            dispatch(f_tasks, [&](int item) {
                const auto [pi, ci] = scratch.tasks[size_t(item)];
                const int ns = chunks[size_t(pi)];
                const int gi = par_idx[size_t(pi)];
                const int poff = par_off[size_t(pi)];
                const auto & grp = groups[gi];
                const auto & pv = parsed[size_t(gi)];
                const ChunkRange fb = balanced_chunk(f_blks, ns, ci);
                const int n_fb = fb.hi - fb.lo;
                const int c_rows = n_fb << 7;
                auto & tls = fitq2_worker_tls();
                grow_vec(tls.u, size_t(kFitq2SubM) * size_t(c_rows));
                grow_vec(tls.ad, size_t(kFitq2SubM) * size_t(n_fb));
                if (ns == 1) grow_vec(tls.d, size_t(kFitq2SubM) * size_t(hidden));
                const size_t slot_base = (ns > 1) ? size_t(dn_slot_off[size_t(pi)]) : 0u;
                for (int k0 = 0; k0 < grp.nt; k0 += kFitq2SubM) {
                    const int m = std::min(kFitq2SubM, grp.nt - k0);
                    float * up[kFitq2SubM], * yp[kFitq2SubM];
                    const Fitq2ActBlock * au_p[kFitq2SubM], * ad_p[kFitq2SubM];
                    for (int k = 0; k < m; ++k) {
                        up[k] = tls.u.data() + size_t(k) * size_t(c_rows);
                        au_p[k] = gu_act_ptr(false, size_t(grp.off + k0 + k), size_t(poff + k0 + k));
                    }
                    fitq2_matmul_bands_dispatch_ptrs(pv.u, au_p, m, fb.lo, fb.hi, up);
                    for (int k = 0; k < m; ++k) {
                        Fitq2ActBlock * dst_ad = tls.ad.data() + size_t(k) * size_t(n_fb);
                        act_quant_bands(nullptr, up[k], pv.d.in_signs, fb.lo, fb.hi, dst_ad);
                        ad_p[k] = dst_ad;
                        yp[k] = (ns == 1)
                            ? (tls.d.data() + size_t(k) * size_t(hidden))
                            : (scratch.dn_fp32.data() + (slot_base + size_t(k0 + k) * size_t(ns) + size_t(ci)) * size_t(hidden));
                    }
                    if (ns == 1) {
                        fitq2_matmul_bands_dispatch_ptrs(pv.d, ad_p, m, 0, h_blks, yp);
                        for (int k = 0; k < m; ++k)
                            store_bf16(yp[k], out_bf16 + size_t(grp.out_row[k0 + k]) * size_t(hidden), hidden);
                    } else {
                        fitq2_matmul_tiles_dispatch_ptrs(pv.d, ad_p, m, 0, h_tiles, fb.lo, fb.hi, yp);
                    }
                }
            });
            const auto t_red = (prof_up_ms || prof_dn_ms) ? SClock::now() : SClock::time_point{};
            if (prof_up_ms) *prof_up_ms += sms(t_start, t_red);
            if (!split_idx.empty()) {
                reduce_split_down(split_slots);
                if (prof_dn_ms) *prof_dn_ms += sms(t_red, SClock::now());
            }
            return;
        }
    }

    // Stage 1+2: prefer proportional 1D N-band tiling on `up` whenever every chunk keeps >= 14
    // contiguous 128-row bands (>= 112 tiles/kt = 12.5+ KiB sequential streaming: 0 partials,
    // 0 Stage 1b barrier, bitwise exact vs 1t). Otherwise use 2D (ks_k x ks_n, each N-chunk >= 14 bands)
    // or 1D K-slicing along `h_blks` (with split gate/up matrix tasks when cheaper for SwiGLU).
    grow_vec(scratch.act_d, size_t(par_flat) * size_t(f_blks));
    const int up_tasks = fitq2_plan_prop_chunks(par_nts.data(), p_ne, f_blks, eff_threads, 0, chunks.data());
    int max_up_c = 1;
    for (int c : chunks) max_up_c = std::max(max_up_c, c);
    const bool up_nband_wide = (f_blks / max_up_c) >= kMinUpNbandWidth;

    int ks_k = 1, ks_n = 1;
    bool split_gu = false;
    bool prop_gu = false;
    const bool kslice_cap_ok = kslice_ok && size_t(par_flat) * size_t(has_gate ? 2u : 1u) <= kMaxKSliceRowSlots;
    if (!up_nband_wide && kslice_cap_ok) {
        if (!has_gate) {
            // Default 1D K-slice along h_blks (2-mat ClampedReluSqr path unchanged).
            ks_k = fitq2_pick_chunks(h_blks, p_ne, eff_threads, par_hetero, kslice_max);
            int best_tasks = p_ne * ks_k;
            // Try 2D (ks_k x ks_n) when N-bands can split into >= 14-band chunks so small p_ne (e.g. 1..2 on 422B)
            // saturates all eff_threads cores with 3x smaller partials and 3x less Stage 1b reduction.
            const int max_kn = std::min(f_blks / kMinUpNbandWidth, eff_threads / (p_ne * 2));
            for (int kn = max_kn; kn >= 2; --kn) {
                const int kk = std::min({h_blks, kslice_max, eff_threads / (p_ne * kn)});
                if (kk < 2) continue;
                const int tasks = p_ne * kk * kn;
                if (tasks > best_tasks || (tasks == best_tasks && kk < ks_k)) {
                    best_tasks = tasks;
                    ks_k = kk;
                    ks_n = kn;
                }
            }
        } else if (par_min_nt != par_max_nt && eff_threads > 1) {
            // Heterogeneous 3-mat SwiGLU: proportional per-expert K-slicing over independent gate+up matrices
            // (eliminates straggler imbalance on e.g. ne=2 [4,1], ne=3 [5,1,1], ne=8 [5,3,2,1x5]).
            // kslice_cap_ok guarantees p_ne <= par_flat <= kMaxKSliceRowSlots / 2.
            int prop_chunks[kMaxKSliceRowSlots / 2u];
            if (fitq2_plan_lpt_kslice(par_nts.data(), p_ne, h_blks, eff_threads, kslice_max, prop_chunks) > 0) {
                size_t prop_slots = 0;
                bool fits = true;
                for (int pi = 0; pi < p_ne; ++pi) {
                    const size_t add = size_t(par_nts[size_t(pi)]) * size_t(prop_chunks[pi]);
                    if (add > (kMaxKSliceRowSlots / 2u) - prop_slots) {
                        fits = false;
                        break;
                    }
                    prop_slots += add;
                }
                if (fits) {
                    std::copy_n(prop_chunks, size_t(p_ne), chunks.data());
                    prop_gu = true;
                    split_gu = true;
                }
            }
        }
        if (has_gate && !prop_gu) {
            // Uniform (or scratch-capped) 3-mat SwiGLU: compare paired vs split across 1D/2D K-slice.
            double best_cost = 1e30;
            auto consider_gu = [&](bool sp, int kk, int kn) {
                if (kk < 1 || kn < 1 || (!sp && kk < 2)) return;
                if (size_t(par_flat) * size_t(kk) * 2u > kMaxKSliceRowSlots) return;
                const int64_t n_mats = int64_t(sp ? 2 : 1) * int64_t(p_ne);
                const int64_t tasks = n_mats * int64_t(kk) * int64_t(kn);
                const int64_t waves = (tasks + eff_threads - 1) / eff_threads;
                const int max_k = 1 + (h_blks - 1) / kk;
                const int max_f = 1 + (f_blks - 1) / kn;
                const double cost = double(waves) * double(sp ? 1 : 2) * double(max_k) * double(max_f) *
                                    (1.0 + 0.035 * double(kk - 1) + 0.015 * double(kn - 1));
                if (cost < best_cost - 1e-6) {
                    best_cost = cost;
                    split_gu = sp;
                    ks_k = kk;
                    ks_n = kn;
                }
            };
            const int max_kn = std::max(1, f_blks / kMinUpNbandWidth);
            for (bool sp : {false, true}) {
                const int n_mats = (sp ? 2 : 1) * p_ne;
                const int kk1 = fitq2_pick_chunks(h_blks, n_mats, eff_threads, par_hetero, kslice_max);
                consider_gu(sp, kk1, 1);
                if (eff_threads >= n_mats * 2) {
                    const int kn_lim = std::min(max_kn, eff_threads / (n_mats * 2));
                    for (int kn = 1; kn <= kn_lim; ++kn) {
                        const int kk_lim = std::min({h_blks, kslice_max, eff_threads / (n_mats * kn)});
                        for (int kk = (sp ? 1 : 2); kk <= kk_lim; ++kk) consider_gu(sp, kk, kn);
                    }
                }
            }
        }
    }
    const bool use_kslice_up =
        prop_gu ||
        ((ks_k > 1 || split_gu) && size_t(par_flat) * size_t(ks_k) * size_t(has_gate ? 2u : 1u) <= kMaxKSliceRowSlots);
    if (use_kslice_up) {
        if (!prop_gu) chunks.assign(size_t(p_ne), ks_k);
        auto & gu_slot_off = scratch.slot_off;
        gu_slot_off.resize(size_t(p_ne));
        size_t gu_total_slots = 0;
        int gu_exp_slices = 0;
        for (int pi = 0; pi < p_ne; ++pi) {
            gu_slot_off[size_t(pi)] = int(gu_total_slots);
            gu_total_slots += size_t(par_nts[size_t(pi)]) * size_t(chunks[size_t(pi)]);
            gu_exp_slices += chunks[size_t(pi)];
        }
        const size_t need_ks = gu_total_slots * size_t(ff);
        if (has_gate && scratch.ks_g.size() < need_ks) scratch.ks_g.resize(need_ks);
        if (scratch.dn_fp32.size() < need_ks) scratch.dn_fp32.resize(need_ks);
        fill_tasks(chunks, gu_exp_slices);
        if (prop_gu) sort_tasks_lpt(chunks, h_blks);
        const int n_lanes = split_gu ? 2 : 1;
        const int sub_tasks = ks_n * n_lanes;
        dispatch(gu_exp_slices * sub_tasks, [&](int item) {
            const auto [pi, ki] = scratch.tasks[size_t(item / sub_tasks)];
            const int rem = item % sub_tasks;
            const int ni = rem / n_lanes;
            const int lane_m = rem % n_lanes;
            const int ck = chunks[size_t(pi)];
            const bool run_g = has_gate && (!split_gu || lane_m == 0);
            const bool run_u = !split_gu || lane_m == 1;
            const int gi = par_idx[size_t(pi)];
            const int poff = par_off[size_t(pi)];
            const size_t slot_base = size_t(gu_slot_off[size_t(pi)]);
            const auto & grp = groups[gi];
            const auto & pv = parsed[size_t(gi)];
            const ChunkRange kb = balanced_chunk(h_blks, ck, ki);
            const ChunkRange fb = balanced_chunk(f_blks, ks_n, ni);
            const int rt_lo = fb.lo << 3, rt_hi = fb.hi << 3;
            const size_t row_off = size_t(fb.lo) * 128u;
            for (int k0 = 0; k0 < grp.nt; k0 += kFitq2SubM) {
                const int m = std::min(kFitq2SubM, grp.nt - k0);
                float * gp[kFitq2SubM], * up[kFitq2SubM];
                const Fitq2ActBlock * ag_p[kFitq2SubM];
                const Fitq2ActBlock * au_p[kFitq2SubM];
                for (int k = 0; k < m; ++k) {
                    const size_t flat = size_t(grp.off + k0 + k);
                    const size_t pflat = size_t(poff + k0 + k);
                    const size_t y_slot = (slot_base + size_t(k0 + k) * size_t(ck) + size_t(ki)) * size_t(ff) + row_off;
                    if (run_g) {
                        gp[k] = scratch.ks_g.data() + y_slot;
                        ag_p[k] = gu_act_ptr(true, flat, pflat) + size_t(kb.lo);
                    }
                    if (run_u) {
                        up[k] = scratch.dn_fp32.data() + y_slot;
                        au_p[k] = gu_act_ptr(false, flat, pflat) + size_t(kb.lo);
                    }
                }
                if (run_g) fitq2_matmul_tiles_dispatch_ptrs(pv.g, ag_p, m, rt_lo, rt_hi, kb.lo, kb.hi, gp);
                if (run_u) fitq2_matmul_tiles_dispatch_ptrs(pv.u, au_p, m, rt_lo, rt_hi, kb.lo, kb.hi, up);
            }
        });
        const int red_chunks = fitq2_pick_chunks(f_blks, p_ne, eff_threads, par_hetero);
        const int red_work = int(std::min<size_t>(gu_total_slots * size_t(f_blks), size_t(std::numeric_limits<int>::max())));
        run_stage(p_ne * red_chunks, red_work, [&](int item) {
            const int pi = item / red_chunks, ci = item % red_chunks;
            const int gi = par_idx[size_t(pi)];
            const int poff = par_off[size_t(pi)];
            const int ck = chunks[size_t(pi)];
            const size_t slot_base = size_t(gu_slot_off[size_t(pi)]);
            const auto & grp = groups[gi];
            const auto & pv = parsed[size_t(gi)];
            const ChunkRange fb = balanced_chunk(f_blks, red_chunks, ci);
            alignas(32) float g128[128], u128[128], act_buf[128];
            for (int k = 0; k < grp.nt; ++k) {
                const size_t pflat = size_t(poff + k);
                const size_t base_s = (slot_base + size_t(k) * size_t(ck)) * size_t(ff);
                for (int b = fb.lo; b < fb.hi; ++b) {
                    const size_t r0 = size_t(b) * 128u;
                    fitq2_reduce_finalize_band(pv.u, b, scratch.dn_fp32.data() + base_s + r0, ck, size_t(ff), u128);
                    if (has_gate) {
                        fitq2_reduce_finalize_band(pv.g, b, scratch.ks_g.data() + base_s + r0, ck, size_t(ff), g128);
                    }
                    act128(has_gate ? g128 : nullptr, u128, act_buf, act_param);
                    fitq2_quantize_block128(act_buf, pv.d.in_signs + size_t(b) * 16u,
                                            scratch.act_d[pflat * size_t(f_blks) + size_t(b)]);
                }
            }
        });
    } else {
        fill_tasks(chunks, up_tasks);
        dispatch(up_tasks, [&](int item) {
            const auto [pi, ci] = scratch.tasks[size_t(item)];
            const int gi = par_idx[size_t(pi)];
            const int poff = par_off[size_t(pi)];
            const auto & grp = groups[gi];
            const auto & pv = parsed[size_t(gi)];
            const ChunkRange fb = balanced_chunk(f_blks, chunks[size_t(pi)], ci);
            const int c_rows = (fb.hi - fb.lo) << 7;
            auto & tls = fitq2_worker_tls();
            const size_t need = size_t(kFitq2SubM) * size_t(c_rows);
            if (has_gate) grow_vec(tls.g, need);
            grow_vec(tls.u, need);
            for (int k0 = 0; k0 < grp.nt; k0 += kFitq2SubM) {
                const int m = std::min(kFitq2SubM, grp.nt - k0);
                float * gp[kFitq2SubM], * up[kFitq2SubM];
                const Fitq2ActBlock * ag_p[kFitq2SubM];
                const Fitq2ActBlock * au_p[kFitq2SubM];
                for (int k = 0; k < m; ++k) {
                    gp[k] = has_gate ? (tls.g.data() + size_t(k) * size_t(c_rows)) : nullptr;
                    up[k] = tls.u.data() + size_t(k) * size_t(c_rows);
                    const size_t flat = size_t(grp.off + k0 + k);
                    const size_t pflat = size_t(poff + k0 + k);
                    if (has_gate) ag_p[k] = gu_act_ptr(true, flat, pflat);
                    au_p[k] = gu_act_ptr(false, flat, pflat);
                }
                if (has_gate) fitq2_matmul_bands_dispatch_ptrs(pv.g, ag_p, m, fb.lo, fb.hi, gp);
                fitq2_matmul_bands_dispatch_ptrs(pv.u, au_p, m, fb.lo, fb.hi, up);
                for (int k = 0; k < m; ++k) {
                    act_quant_bands(gp[k], up[k], pv.d.in_signs, fb.lo, fb.hi,
                                    scratch.act_d.data() + size_t(poff + k0 + k) * size_t(f_blks) + size_t(fb.lo));
                }
            }
        });
    }
    const auto t_dn = (prof_up_ms || prof_dn_ms) ? SClock::now() : SClock::time_point{};
    if (prof_up_ms) *prof_up_ms += sms(t_start, t_dn);

    auto run_down_bands = [&](int gi, int poff, ChunkRange hb) {
        const auto & grp = groups[gi];
        const auto & pv = parsed[size_t(gi)];
        const int c_rows = (hb.hi - hb.lo) << 7;
        auto & tls = fitq2_worker_tls();
        grow_vec(tls.d, size_t(kFitq2SubM) * size_t(c_rows));
        for (int k0 = 0; k0 < grp.nt; k0 += kFitq2SubM) {
            const int m = std::min(kFitq2SubM, grp.nt - k0);
            float * yp[kFitq2SubM];
            const Fitq2ActBlock * ad_p[kFitq2SubM];
            for (int k = 0; k < m; ++k) {
                yp[k] = tls.d.data() + size_t(k) * size_t(c_rows);
                ad_p[k] = scratch.act_d.data() + size_t(poff + k0 + k) * size_t(f_blks);
            }
            fitq2_matmul_bands_dispatch_ptrs(pv.d, ad_p, m, hb.lo, hb.hi, yp);
            for (int k = 0; k < m; ++k)
                store_bf16(yp[k], out_bf16 + size_t(grp.out_row[k0 + k]) * size_t(hidden) + size_t(hb.lo) * 128u, c_rows);
        }
    };

    // Stage 3: proportional contiguous K-sliced linear down projection for small/medium `par_idx` batches.
    // Experts with chunks[pi] == 1 stream & store BF16 directly in Stage 3a (0 partials, 0 Stage 3b work,
    // bitwise exact vs 1t); Stage 3b reduces only the split experts (`split_idx`).
    int dn_tasks = 0;
    size_t split_slots = 0;
    if (kslice_ok && plan_split_down(kslice_max, /*require_split=*/true, dn_tasks, split_slots)) {
        dispatch(dn_tasks, [&](int item) {
            const auto [pi, si] = scratch.tasks[size_t(item)];
            const int ns = chunks[size_t(pi)];
            const int gi = par_idx[size_t(pi)];
            const int poff = par_off[size_t(pi)];
            if (ns == 1) {
                run_down_bands(gi, poff, {0, h_blks});
                return;
            }
            const auto & grp = groups[gi];
            const auto & pv = parsed[size_t(gi)];
            const ChunkRange kb = balanced_chunk(f_blks, ns, si);
            const size_t slot_base = size_t(dn_slot_off[size_t(pi)]);
            for (int k0 = 0; k0 < grp.nt; k0 += kFitq2SubM) {
                const int m = std::min(kFitq2SubM, grp.nt - k0);
                float * yp[kFitq2SubM];
                const Fitq2ActBlock * ad_p[kFitq2SubM];
                for (int k = 0; k < m; ++k) {
                    const size_t pflat = size_t(poff + k0 + k);
                    yp[k] = scratch.dn_fp32.data() +
                            (slot_base + size_t(k0 + k) * size_t(ns) + size_t(si)) * size_t(hidden);
                    ad_p[k] = scratch.act_d.data() + pflat * size_t(f_blks) + size_t(kb.lo);
                }
                fitq2_matmul_tiles_dispatch_ptrs(pv.d, ad_p, m, 0, h_tiles, kb.lo, kb.hi, yp);
            }
        });
        reduce_split_down(split_slots);
        if (prof_dn_ms) *prof_dn_ms += sms(t_dn, SClock::now());
        return;
    }

    // Fallback 128-row band-parallel down projection for large prefill waves (handles rot_out == 0 and 1 via AVX2).
    const int dn_fb_chunks = fitq2_pick_chunks(h_blks, p_ne, eff_threads, par_hetero);
    dispatch(p_ne * dn_fb_chunks, [&](int item) {
        const int pi = item / dn_fb_chunks, ci = item % dn_fb_chunks;
        run_down_bands(par_idx[size_t(pi)], par_off[size_t(pi)], balanced_chunk(h_blks, dn_fb_chunks, ci));
    });
    if (prof_dn_ms) *prof_dn_ms += sms(t_dn, SClock::now());
}

}}  // namespace tqllm::cpu
