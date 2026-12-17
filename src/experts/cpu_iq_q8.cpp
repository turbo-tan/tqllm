// High-throughput Q8_K int8-activation AVX2 matmul for bank-packed GGUF IQ / Q2_K / Q3_K expert layouts.
// Reads directly from pinned HostExpertTier (W, aux) blocks produced by WeightFormat::load_into() across
// all 11 integer-grid bank formats:
//   Q2_K (10), Q3_K (11), IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ1_S (19),
//   IQ4_NL (20), IQ3_S (21), IQ2_S (22), IQ4_XS (23), IQ1_M (29).
// Uses direct memory-to-XMM grid loads, branchless vector sign/scale expansion, and maddubs_epi16 / madd_epi16.
#include "cpu_iq.hpp"
#include "cpu_iq_tables.hpp"

#include "gguf.hpp"

#include <array>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(__x86_64__) && !defined(_MSC_VER)
#include <immintrin.h>
#define TQ_IQ_Q8_X86 1
#endif

namespace tqllm { namespace cpu {
namespace {

using iq_detail::kIq1SGrid;
using iq_detail::kIq2SGrid;
using iq_detail::kIq2XsGrid;
using iq_detail::kIq2XxsGrid;
using iq_detail::kIq3SGrid;
using iq_detail::kIq3XxsGrid;
using iq_detail::kSignsIq2Xs;

#ifdef TQ_IQ_Q8_X86

inline uint16_t rd16(const uint8_t * p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint32_t rd32(const uint8_t * p) { uint32_t v; std::memcpy(&v, p, 4); return v; }

// Compact 1 KiB L1D-resident 7-bit parity sign LUT (byte j is 0xFF when sign bit j == 1, else 0x01).
const std::array<uint64_t, 128> kSignU64_7 = [] {
    std::array<uint64_t, 128> t{};
    for (size_t i = 0; i < 128; ++i) {
        const uint8_t sg = kSignsIq2Xs[i];
        uint64_t w = 0;
        for (int j = 0; j < 8; ++j)
            w |= uint64_t(((sg >> j) & 1u) ? 0xFFu : 0x01u) << (8 * j);
        t[i] = w;
    }
    return t;
}();

alignas(16) const uint8_t kIq4Abs[16] = {127, 104, 83, 65, 49, 35, 22, 10, 1, 13, 25, 38, 53, 69, 89, 113};
alignas(16) const int8_t  kIq4Sgn[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1};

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

// Direct memory-to-SIMD loads: avoid GPR->XMM crossings (vmovq + vmovhpd instead of vpinsrq).
__attribute__((target("avx2,fma,f16c"), always_inline))
inline __m256i load4_u64(const uint64_t * g, uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3) {
    const __m128d lo = _mm_loadh_pd(_mm_castsi128_pd(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(g + i0))),
                                    reinterpret_cast<const double *>(g + i1));
    const __m128d hi = _mm_loadh_pd(_mm_castsi128_pd(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(g + i2))),
                                    reinterpret_cast<const double *>(g + i3));
    return _mm256_castpd_si256(_mm256_insertf128_pd(_mm256_castpd128_pd256(lo), hi, 1));
}

__attribute__((target("avx2,fma,f16c"), always_inline))
inline __m256i load8_u32(const uint32_t * g, uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3,
                         uint32_t i4, uint32_t i5, uint32_t i6, uint32_t i7) {
    const auto * f = reinterpret_cast<const float *>(g);
    const __m128 a01 = _mm_unpacklo_ps(_mm_load_ss(f + i0), _mm_load_ss(f + i1));
    const __m128 a23 = _mm_unpacklo_ps(_mm_load_ss(f + i2), _mm_load_ss(f + i3));
    const __m128 b01 = _mm_unpacklo_ps(_mm_load_ss(f + i4), _mm_load_ss(f + i5));
    const __m128 b23 = _mm_unpacklo_ps(_mm_load_ss(f + i6), _mm_load_ss(f + i7));
    const __m128 lo = _mm_movelh_ps(a01, a23);
    const __m128 hi = _mm_movelh_ps(b01, b23);
    return _mm256_castps_si256(_mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1));
}

// Branchless zero-table 32-bit sign application: negates byte j of q32 iff bit j of mask32 is 1.
// Safe for Q8_K inputs clamped to [-127, +127] (negation never overflows int8_t).
__attribute__((target("avx2,fma,f16c"), always_inline))
inline __m256i apply_sign32_avx2(__m256i q32, uint32_t mask32, __m256i bcast, __m256i bits) {
    const __m256i m = _mm256_shuffle_epi8(_mm256_set1_epi32(int(mask32)), bcast);
    const __m256i neg = _mm256_cmpeq_epi8(_mm256_and_si256(m, bits), bits);
    return _mm256_sub_epi8(_mm256_xor_si256(q32, neg), neg);
}

__attribute__((target("avx2,fma,f16c"), always_inline))
inline __m256i make_sign32_bcast() {
    return _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
}

__attribute__((target("avx2,fma,f16c"), always_inline))
inline __m256i make_sign32_bits() {
    return _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ull));
}

// Apply `fn(ib, vsc_ib)` for ib = 0..7 with compile-time `ib` and zero stack spill of scale vectors.
template <class Fn>
__attribute__((target("avx2,fma,f16c"), always_inline))
inline void for_each_8_scales(__m256i vsc_all, Fn && fn) {
    const __m256i lo = _mm256_unpacklo_epi16(vsc_all, vsc_all);
    fn(0, _mm256_shuffle_epi32(lo, 0x00));
    fn(1, _mm256_shuffle_epi32(lo, 0x55));
    fn(2, _mm256_shuffle_epi32(lo, 0xAA));
    fn(3, _mm256_shuffle_epi32(lo, 0xFF));
    const __m256i hi = _mm256_unpackhi_epi16(vsc_all, vsc_all);
    fn(4, _mm256_shuffle_epi32(hi, 0x00));
    fn(5, _mm256_shuffle_epi32(hi, 0x55));
    fn(6, _mm256_shuffle_epi32(hi, 0xAA));
    fn(7, _mm256_shuffle_epi32(hi, 0xFF));
}

__attribute__((target("avx2,fma,f16c"), always_inline))
inline void unpack_q2k_64(const uint8_t * p, __m256i m3, __m256i & w0, __m256i & w1) {
    // 16 bytes -> 2 x 8 bytes in low/high 128-bit lanes -> 64 2-bit codes in 2 YMMs.
    const __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
    const __m256i v = _mm256_permute4x64_epi64(_mm256_castsi128_si256(v16), 0x50);
    const __m256i b0 = _mm256_and_si256(v, m3);
    const __m256i b1 = _mm256_and_si256(_mm256_srli_epi16(v, 2), m3);
    const __m256i b2 = _mm256_and_si256(_mm256_srli_epi16(v, 4), m3);
    const __m256i b3 = _mm256_and_si256(_mm256_srli_epi16(v, 6), m3);
    const __m256i p01 = _mm256_unpacklo_epi8(b0, b1);
    const __m256i p23 = _mm256_unpacklo_epi8(b2, b3);
    const __m256i lo = _mm256_unpacklo_epi16(p01, p23);
    const __m256i hi = _mm256_unpackhi_epi16(p01, p23);
    w0 = _mm256_permute2x128_si256(lo, hi, 0x20);
    w1 = _mm256_permute2x128_si256(lo, hi, 0x31);
}

__attribute__((target("avx2,fma,f16c"), always_inline))
inline __m256i unpack_q3k_32(const uint8_t * o, __m256i m3, __m256i m1) {
    // Bank Q3_K layout per 32 weights (12 bytes):
    //   lo0[4B]: bits [0..1] for e0..3, [2..3] for e4..7, [4..5] for e8..11, [6..7] for e12..15
    //   lo1[4B]: same for e16..31; hi_w[4B]: bit 0..3 for e0..15, bit 4..7 for e16..31.
    const __m128i lo8 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(o));
    const __m128i hi4 = _mm_cvtsi32_si128(int(rd32(o + 8)));
    // Put lo0 in low 128-bit lane (4 copies of 32-bit word), lo1 in high 128-bit lane.
    const __m128i lo0_4 = _mm_shuffle_epi32(lo8, 0x00);
    const __m128i lo1_4 = _mm_shuffle_epi32(lo8, 0x55);
    const __m256i lo_v = _mm256_inserti128_si256(_mm256_castsi128_si256(lo0_4), lo1_4, 1);
    const __m256i hi_v = _mm256_broadcastd_epi32(hi4);
    const __m256i sh_lo = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    const __m256i sh_hi = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i l2 = _mm256_and_si256(_mm256_srlv_epi32(lo_v, sh_lo), m3);
    const __m256i h1 = _mm256_and_si256(_mm256_srlv_epi32(hi_v, sh_hi), m1);
    return _mm256_or_si256(l2, _mm256_slli_epi16(h1, 2));
}

__attribute__((target("avx2,fma,f16c"), always_inline))
inline __m256i unpack_iq4_32(const uint8_t * p) {
    const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(q, m4);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), m4);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi8(lo, hi)),
                                   _mm_unpackhi_epi8(lo, hi), 1);
}

// ---- Format-specific Q8_K AVX2 kernels ----

template <int N>
__attribute__((target("avx2,fma,f16c")))
void iq2xxs_q8_avx2(const uint8_t * W, const uint8_t * aux, int cols,
                    const Xq * const * x, int r0, int r1, float * const * y) {
    const int nb = cols / 256;
    const int64_t rb = int64_t(nb) * 64, ab = int64_t(nb) * 4;
    const uint64_t * grid = kIq2XxsGrid;
    const uint64_t * sgn = kSignU64_7.data();
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rw = W + int64_t(r) * rb, * ra = aux + int64_t(r) * ab;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * wb = rw + int64_t(b) * 64;
            const float d = h2f_avx2(ra + int64_t(b) * 4) * 0.125f;
            __m256i is[N];
            for (int t = 0; t < N; ++t) is[t] = _mm256_setzero_si256();
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t a0 = rd32(wb + ib * 8), a1 = rd32(wb + ib * 8 + 4);
                const __m256i g = load4_u64(grid, a0 & 0xFFu, (a0 >> 8) & 0xFFu, (a0 >> 16) & 0xFFu, a0 >> 24);
                const __m256i s = load4_u64(sgn, a1 & 127u, (a1 >> 7) & 127u, (a1 >> 14) & 127u, (a1 >> 21) & 127u);
                const __m256i sc = _mm256_set1_epi16(int16_t(2 * (a1 >> 28) + 1));
                for (int t = 0; t < N; ++t) {
                    const __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[t]->q.data() + b * 256 + ib * 32));
                    const __m256i p = _mm256_maddubs_epi16(g, _mm256_sign_epi8(q32, s));
                    is[t] = _mm256_add_epi32(is[t], _mm256_madd_epi16(p, sc));
                }
            }
            for (int t = 0; t < N; ++t)
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * x[t]->d[size_t(b)]), _mm256_cvtepi32_ps(is[t]), acc[t]);
        }
        for (int t = 0; t < N; ++t) y[t][r - r0] = hsum256_ps(acc[t]);
    }
}

template <int N>
__attribute__((target("avx2,fma,f16c")))
void iq2xs_q8_avx2(const uint8_t * W, const uint8_t * aux, int cols,
                   const Xq * const * x, int r0, int r1, float * const * y) {
    const int nb = cols / 256;
    const int64_t rb = int64_t(nb) * 64, ab = int64_t(nb) * 12;
    const uint64_t * grid = kIq2XsGrid;
    const uint64_t * sgn = kSignU64_7.data();
    const __m128i m15 = _mm_set1_epi8(0x0F);
    const __m128i ones16 = _mm_set1_epi16(1);
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rw = W + int64_t(r) * rb, * ra = aux + int64_t(r) * ab;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * wb = rw + int64_t(b) * 64, * ap = ra + int64_t(b) * 12;
            const float d = h2f_avx2(ap) * 0.125f;
            const __m128i sc8 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(ap + 4));
            const __m128i lo16 = _mm_add_epi16(_mm_slli_epi16(_mm_cvtepu8_epi16(_mm_and_si128(sc8, m15)), 1), ones16);
            const __m128i hi16 = _mm_add_epi16(_mm_slli_epi16(_mm_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(sc8, 4), m15)), 1), ones16);
            __m256i is[N];
            for (int t = 0; t < N; ++t) is[t] = _mm256_setzero_si256();
            for_each_8_scales(_mm256_inserti128_si256(_mm256_castsi128_si256(lo16), hi16, 1),
                              [&](int ib, __m256i sc) __attribute__((target("avx2,fma,f16c"), always_inline)) {
                const uint16_t a0 = rd16(wb + ib * 8 + 0), a1 = rd16(wb + ib * 8 + 2);
                const uint16_t a2 = rd16(wb + ib * 8 + 4), a3 = rd16(wb + ib * 8 + 6);
                const __m256i g = load4_u64(grid, a0 & 511u, a1 & 511u, a2 & 511u, a3 & 511u);
                const __m256i s = load4_u64(sgn, a0 >> 9, a1 >> 9, a2 >> 9, a3 >> 9);
                for (int t = 0; t < N; ++t) {
                    const __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[t]->q.data() + b * 256 + ib * 32));
                    const __m256i p = _mm256_maddubs_epi16(g, _mm256_sign_epi8(q32, s));
                    is[t] = _mm256_add_epi32(is[t], _mm256_madd_epi16(p, sc));
                }
            });
            for (int t = 0; t < N; ++t)
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * x[t]->d[size_t(b)]), _mm256_cvtepi32_ps(is[t]), acc[t]);
        }
        for (int t = 0; t < N; ++t) y[t][r - r0] = hsum256_ps(acc[t]);
    }
}

template <int N>
__attribute__((target("avx2,fma,f16c")))
void iq2s_q8_avx2(const uint8_t * W, const uint8_t * aux, int cols,
                  const Xq * const * x, int r0, int r1, float * const * y) {
    const int nb = cols / 256;
    const int64_t rb = int64_t(nb) * 64, ab = int64_t(nb) * 20;
    const uint64_t * grid = kIq2SGrid;
    const __m128i m15 = _mm_set1_epi8(0x0F);
    const __m128i ones16 = _mm_set1_epi16(1);
    const __m256i bcast = make_sign32_bcast();
    const __m256i bits = make_sign32_bits();
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rw = W + int64_t(r) * rb, * ra = aux + int64_t(r) * ab;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * wb = rw + int64_t(b) * 64, * ap = ra + int64_t(b) * 20;
            const float d = h2f_avx2(ap) * 0.125f;
            const uint8_t * qh = ap + 2;
            const __m128i sc8 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(ap + 10));
            const __m128i lo16 = _mm_add_epi16(_mm_slli_epi16(_mm_cvtepu8_epi16(_mm_and_si128(sc8, m15)), 1), ones16);
            const __m128i hi16 = _mm_add_epi16(_mm_slli_epi16(_mm_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(sc8, 4), m15)), 1), ones16);
            __m256i is[N];
            for (int t = 0; t < N; ++t) is[t] = _mm256_setzero_si256();
            for_each_8_scales(_mm256_inserti128_si256(_mm256_castsi128_si256(lo16), hi16, 1),
                              [&](int ib, __m256i sc) __attribute__((target("avx2,fma,f16c"), always_inline)) {
                const uint32_t hb = qh[ib];
                const uint8_t * qs = wb + ib * 8;
                const uint32_t mask32 = rd32(qs + 4);
                const __m256i g = load4_u64(grid,
                                            qs[0] | ((hb << 8) & 0x300u),
                                            qs[1] | ((hb << 6) & 0x300u),
                                            qs[2] | ((hb << 4) & 0x300u),
                                            qs[3] | ((hb << 2) & 0x300u));
                for (int t = 0; t < N; ++t) {
                    const __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[t]->q.data() + b * 256 + ib * 32));
                    const __m256i p = _mm256_maddubs_epi16(g, apply_sign32_avx2(q32, mask32, bcast, bits));
                    is[t] = _mm256_add_epi32(is[t], _mm256_madd_epi16(p, sc));
                }
            });
            for (int t = 0; t < N; ++t)
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * x[t]->d[size_t(b)]), _mm256_cvtepi32_ps(is[t]), acc[t]);
        }
        for (int t = 0; t < N; ++t) y[t][r - r0] = hsum256_ps(acc[t]);
    }
}

template <int N>
__attribute__((target("avx2,fma,f16c")))
void iq3xxs_q8_avx2(const uint8_t * W, const uint8_t * aux, int cols,
                    const Xq * const * x, int r0, int r1, float * const * y) {
    const int nb = cols / 256;
    const int64_t rb = int64_t(nb) * 96, ab = int64_t(nb) * 4;
    const uint32_t * grid = kIq3XxsGrid;
    const uint64_t * sgn = kSignU64_7.data();
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rw = W + int64_t(r) * rb, * ra = aux + int64_t(r) * ab;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * wb = rw + int64_t(b) * 96;
            const float d = h2f_avx2(ra + int64_t(b) * 4) * 0.25f;
            __m256i is[N];
            for (int t = 0; t < N; ++t) is[t] = _mm256_setzero_si256();
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t * qs = wb + ib * 12;
                const uint32_t a = rd32(qs + 8);
                const __m256i g = load8_u32(grid, qs[0], qs[1], qs[2], qs[3], qs[4], qs[5], qs[6], qs[7]);
                const __m256i s = load4_u64(sgn, a & 127u, (a >> 7) & 127u, (a >> 14) & 127u, (a >> 21) & 127u);
                const __m256i sc = _mm256_set1_epi16(int16_t(2 * (a >> 28) + 1));
                for (int t = 0; t < N; ++t) {
                    const __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[t]->q.data() + b * 256 + ib * 32));
                    const __m256i p = _mm256_maddubs_epi16(g, _mm256_sign_epi8(q32, s));
                    is[t] = _mm256_add_epi32(is[t], _mm256_madd_epi16(p, sc));
                }
            }
            for (int t = 0; t < N; ++t)
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * x[t]->d[size_t(b)]), _mm256_cvtepi32_ps(is[t]), acc[t]);
        }
        for (int t = 0; t < N; ++t) y[t][r - r0] = hsum256_ps(acc[t]);
    }
}

template <int N>
__attribute__((target("avx2,fma,f16c")))
void iq3s_q8_avx2(const uint8_t * W, const uint8_t * aux, int cols,
                  const Xq * const * x, int r0, int r1, float * const * y) {
    const int nb = cols / 256;
    const int64_t rb = int64_t(nb) * 96, ab = int64_t(nb) * 16;
    const uint32_t * grid = kIq3SGrid;
    const __m128i m15 = _mm_set1_epi8(0x0F);
    const __m128i ones16 = _mm_set1_epi16(1);
    const __m256i bcast = make_sign32_bcast();
    const __m256i bits = make_sign32_bits();
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rw = W + int64_t(r) * rb, * ra = aux + int64_t(r) * ab;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * wb = rw + int64_t(b) * 96, * ap = ra + int64_t(b) * 16;
            const float d = h2f_avx2(ap);
            const uint8_t * qh = ap + 2;
            const __m128i sc4 = _mm_cvtsi32_si128(int(rd32(ap + 10)));
            const __m128i all8 = _mm_unpacklo_epi8(_mm_and_si128(sc4, m15), _mm_and_si128(_mm_srli_epi16(sc4, 4), m15));
            const __m128i vsc128 = _mm_add_epi16(_mm_slli_epi16(_mm_cvtepu8_epi16(all8), 1), ones16);
            __m256i is[N];
            for (int t = 0; t < N; ++t) is[t] = _mm256_setzero_si256();
            for_each_8_scales(_mm256_broadcastsi128_si256(vsc128),
                              [&](int ib, __m256i sc) __attribute__((target("avx2,fma,f16c"), always_inline)) {
                const uint32_t hb = qh[ib];
                const uint8_t * qs = wb + ib * 12;
                const uint32_t mask32 = rd32(qs + 8);
                const __m256i g = load8_u32(grid,
                                            qs[0] | ((hb & 1u) << 8),   qs[1] | ((hb & 2u) << 7),
                                            qs[2] | ((hb & 4u) << 6),   qs[3] | ((hb & 8u) << 5),
                                            qs[4] | ((hb & 16u) << 4),  qs[5] | ((hb & 32u) << 3),
                                            qs[6] | ((hb & 64u) << 2),  qs[7] | ((hb & 128u) << 1));
                for (int t = 0; t < N; ++t) {
                    const __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[t]->q.data() + b * 256 + ib * 32));
                    const __m256i p = _mm256_maddubs_epi16(g, apply_sign32_avx2(q32, mask32, bcast, bits));
                    is[t] = _mm256_add_epi32(is[t], _mm256_madd_epi16(p, sc));
                }
            });
            for (int t = 0; t < N; ++t)
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * x[t]->d[size_t(b)]), _mm256_cvtepi32_ps(is[t]), acc[t]);
        }
        for (int t = 0; t < N; ++t) y[t][r - r0] = hsum256_ps(acc[t]);
    }
}

template <int N>
__attribute__((target("avx2,fma,f16c")))
void iq1s_q8_avx2(const uint8_t * W, const uint8_t * aux, int cols,
                  const Xq * const * x, int r0, int r1, float * const * y) {
    const int nb = cols / 256;
    const int64_t rb = int64_t(nb) * 32, ab = int64_t(nb) * 20;
    const uint64_t * grid = kIq1SGrid;
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16_256 = _mm256_set1_epi16(1);
    const __m128i ones16 = _mm_set1_epi16(1);
    const __m128i m7_16 = _mm_set1_epi16(7);
    const __m256 v125 = _mm256_set1_ps(0.125f);
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rw = W + int64_t(r) * rb, * ra = aux + int64_t(r) * ab;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * wb = rw + int64_t(b) * 32, * ap = ra + int64_t(b) * 20;
            const float d = h2f_avx2(ap);
            // Branchless vector scales & delta signs for all 8 sub-blocks at once.
            const __m128i qh_v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(ap + 2));
            const __m128i vls128 = _mm_add_epi16(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh_v, 12), m7_16), 1), ones16);
            const __m128i dls128 = _mm_sign_epi16(vls128, _mm_or_si128(qh_v, ones16));
            const __m256i dls32 = _mm256_cvtepi16_epi32(dls128);

            __m256i is[N];
            for (int t = 0; t < N; ++t) is[t] = _mm256_setzero_si256();
            for_each_8_scales(_mm256_broadcastsi128_si256(vls128),
                              [&](int ib, __m256i sc) __attribute__((target("avx2,fma,f16c"), always_inline)) {
                const uint16_t qh = rd16(ap + 2 + 2 * ib);
                const uint8_t * qs = wb + ib * 4;
                const __m256i g = load4_u64(grid,
                                            qs[0] | ((qh & 7u) << 8),
                                            qs[1] | (((qh >> 3) & 7u) << 8),
                                            qs[2] | (((qh >> 6) & 7u) << 8),
                                            qs[3] | (((qh >> 9) & 7u) << 8));
                for (int t = 0; t < N; ++t) {
                    const __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[t]->q.data() + b * 256 + ib * 32));
                    const __m256i p = _mm256_maddubs_epi16(ones8, _mm256_sign_epi8(q32, g));
                    is[t] = _mm256_add_epi32(is[t], _mm256_madd_epi16(p, sc));
                }
            });
            for (int t = 0; t < N; ++t) {
                const __m256i s32 = _mm256_madd_epi16(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[t]->sum16.data() + b * 16)),
                    ones16_256);
                const __m256i ds = _mm256_mullo_epi32(dls32, s32);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * x[t]->d[size_t(b)]),
                                         _mm256_fmadd_ps(v125, _mm256_cvtepi32_ps(ds), _mm256_cvtepi32_ps(is[t])),
                                         acc[t]);
            }
        }
        for (int t = 0; t < N; ++t) y[t][r - r0] = hsum256_ps(acc[t]);
    }
}

template <int N>
__attribute__((target("avx2,fma,f16c")))
void iq1m_q8_avx2(const uint8_t * W, const uint8_t * aux, int cols,
                  const Xq * const * x, int r0, int r1, float * const * y) {
    const int nb = cols / 256;
    const int64_t rb = int64_t(nb) * 32, ab = int64_t(nb) * 24;
    const uint64_t * grid = kIq1SGrid;
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256 v125 = _mm256_set1_ps(0.125f);
    auto rep4_i16 = [](int16_t v) -> uint64_t { return uint64_t(uint16_t(v)) * 0x0001000100010001ull; };
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rw = W + int64_t(r) * rb, * ra = aux + int64_t(r) * ab;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * wb = rw + int64_t(b) * 32, * ap = ra + int64_t(b) * 24;
            uint16_t sc[4];
            const float d = iq1m_decode_d_avx2(ap, sc);
            __m256i is[N], ds[N];
            for (int t = 0; t < N; ++t) { is[t] = _mm256_setzero_si256(); ds[t] = _mm256_setzero_si256(); }
            for (int ib = 0; ib < 8; ++ib) {
                const int si = ib >> 1, sh0 = 6 * (ib & 1);
                const uint8_t * qs = wb + ib * 4, * qh = ap + ib * 2;
                const int16_t la = int16_t(2 * ((sc[si] >> sh0) & 7u) + 1);
                const int16_t lb = int16_t(2 * ((sc[si] >> (sh0 + 3)) & 7u) + 1);
                const __m256i g = load4_u64(grid,
                                            qs[0] | ((uint32_t(qh[0]) << 8) & 0x700u),
                                            qs[1] | ((uint32_t(qh[0]) << 4) & 0x700u),
                                            qs[2] | ((uint32_t(qh[1]) << 8) & 0x700u),
                                            qs[3] | ((uint32_t(qh[1]) << 4) & 0x700u));
                const __m256i vsc = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi16(la)), _mm_set1_epi16(lb), 1);
                const __m256i dm = _mm256_set_epi64x(
                    int64_t(rep4_i16((qh[1] & 0x80u) ? int16_t(-lb) : lb)),
                    int64_t(rep4_i16((qh[1] & 0x08u) ? int16_t(-lb) : lb)),
                    int64_t(rep4_i16((qh[0] & 0x80u) ? int16_t(-la) : la)),
                    int64_t(rep4_i16((qh[0] & 0x08u) ? int16_t(-la) : la)));
                for (int t = 0; t < N; ++t) {
                    const __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[t]->q.data() + b * 256 + ib * 32));
                    is[t] = _mm256_add_epi32(is[t], _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, _mm256_sign_epi8(q32, g)), vsc));
                    ds[t] = _mm256_add_epi32(ds[t], _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, q32), dm));
                }
            }
            for (int t = 0; t < N; ++t)
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * x[t]->d[size_t(b)]),
                                         _mm256_fmadd_ps(v125, _mm256_cvtepi32_ps(ds[t]), _mm256_cvtepi32_ps(is[t])),
                                         acc[t]);
        }
        for (int t = 0; t < N; ++t) y[t][r - r0] = hsum256_ps(acc[t]);
    }
}

template <int N>
__attribute__((target("avx2,fma,f16c")))
void q2k_bank_q8_avx2(const uint8_t * W, const uint8_t * aux, int cols,
                      const Xq * const * x, int r0, int r1, float * const * y) {
    const int nb = cols / 256;
    const int64_t rb = int64_t(nb) * 64, ab = int64_t(nb) * 20;
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m15 = _mm_set1_epi8(0x0F);
    const __m128i deint = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rw = W + int64_t(r) * rb, * ra = aux + int64_t(r) * ab;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * wb = rw + int64_t(b) * 64, * ap = ra + int64_t(b) * 20;
            const float d = h2f_avx2(ap + 16), dmin = h2f_avx2(ap + 18);
            const __m128i sc_raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(ap));
            const __m128i sc_deint = _mm_shuffle_epi8(_mm_and_si128(sc_raw, m15), deint);
            const __m256i vsc_all = _mm256_cvtepu8_epi16(sc_deint);
            const __m256i mins16 = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(sc_raw, 4), m15));
            __m256i is[N];
            for (int t = 0; t < N; ++t) is[t] = _mm256_setzero_si256();
            auto step_pair = [&](int ib, __m256i sc0, __m256i sc1) __attribute__((target("avx2,fma,f16c"), always_inline)) {
                __m256i w0, w1;
                unpack_q2k_64(wb + ib * 8, m3, w0, w1);
                for (int t = 0; t < N; ++t) {
                    const int8_t * qp = x[t]->q.data() + b * 256 + ib * 32;
                    const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qp));
                    const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qp + 32));
                    is[t] = _mm256_add_epi32(is[t], _mm256_madd_epi16(_mm256_maddubs_epi16(w0, q0), sc0));
                    is[t] = _mm256_add_epi32(is[t], _mm256_madd_epi16(_mm256_maddubs_epi16(w1, q1), sc1));
                }
            };
            const __m256i vlo = _mm256_unpacklo_epi16(vsc_all, vsc_all);
            step_pair(0, _mm256_shuffle_epi32(vlo, 0x00), _mm256_shuffle_epi32(vlo, 0x55));
            step_pair(2, _mm256_shuffle_epi32(vlo, 0xAA), _mm256_shuffle_epi32(vlo, 0xFF));
            const __m256i vhi = _mm256_unpackhi_epi16(vsc_all, vsc_all);
            step_pair(4, _mm256_shuffle_epi32(vhi, 0x00), _mm256_shuffle_epi32(vhi, 0x55));
            step_pair(6, _mm256_shuffle_epi32(vhi, 0xAA), _mm256_shuffle_epi32(vhi, 0xFF));
            for (int t = 0; t < N; ++t) {
                const float xdb = x[t]->d[size_t(b)];
                const __m256i msum = _mm256_madd_epi16(
                    mins16, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[t]->sum16.data() + b * 16)));
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * xdb), _mm256_cvtepi32_ps(is[t]), acc[t]);
                acc[t] = _mm256_fnmadd_ps(_mm256_set1_ps(dmin * xdb), _mm256_cvtepi32_ps(msum), acc[t]);
            }
        }
        for (int t = 0; t < N; ++t) y[t][r - r0] = hsum256_ps(acc[t]);
    }
}

template <int N>
__attribute__((target("avx2,fma,f16c")))
void q3k_bank_q8_avx2(const uint8_t * W, const uint8_t * aux, int cols,
                      const Xq * const * x, int r0, int r1, float * const * y) {
    const int nb = cols / 256;
    const int64_t rb = int64_t(nb) * 96, ab = int64_t(nb) * 20;
    const __m256i m3 = _mm256_set1_epi8(3), m1 = _mm256_set1_epi8(1);
    const __m128i deint = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rw = W + int64_t(r) * rb, * ra = aux + int64_t(r) * ab;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * wb = rw + int64_t(b) * 96, * ap = ra + int64_t(b) * 20;
            const float d = h2f_avx2(ap + 16);
            const __m128i sc_raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(ap));
            const __m256i sc16_lin = _mm256_cvtepi8_epi16(sc_raw);
            const __m256i vsc_all = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(sc_raw, deint));
            __m256i is[N];
            for (int t = 0; t < N; ++t) is[t] = _mm256_setzero_si256();
            for_each_8_scales(vsc_all, [&](int ib, __m256i sc) __attribute__((target("avx2,fma,f16c"), always_inline)) {
                const __m256i w32 = unpack_q3k_32(wb + ib * 12, m3, m1);
                for (int t = 0; t < N; ++t) {
                    const __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[t]->q.data() + b * 256 + ib * 32));
                    is[t] = _mm256_add_epi32(is[t], _mm256_madd_epi16(_mm256_maddubs_epi16(w32, q32), sc));
                }
            });
            for (int t = 0; t < N; ++t) {
                const __m256i bs = _mm256_madd_epi16(
                    sc16_lin, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[t]->sum16.data() + b * 16)));
                const __m256i net = _mm256_sub_epi32(is[t], _mm256_slli_epi32(bs, 2));
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * x[t]->d[size_t(b)]), _mm256_cvtepi32_ps(net), acc[t]);
            }
        }
        for (int t = 0; t < N; ++t) y[t][r - r0] = hsum256_ps(acc[t]);
    }
}

template <int N>
__attribute__((target("avx2,fma,f16c")))
void iq4xs_q8_avx2(const uint8_t * W, const uint8_t * aux, int cols,
                   const Xq * const * x, int r0, int r1, float * const * y) {
    const int nb = cols / 256;
    const int64_t rb = int64_t(nb) * 128, ab = int64_t(nb) * 8;
    const __m256i lut_abs = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i *>(kIq4Abs)));
    const __m256i lut_sgn = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i *>(kIq4Sgn)));
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rw = W + int64_t(r) * rb, * ra = aux + int64_t(r) * ab;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * wb = rw + int64_t(b) * 128, * ap = ra + int64_t(b) * 8;
            const float d = h2f_avx2(ap);
            const uint16_t sh = rd16(ap + 2);
            const uint8_t * sl = ap + 4;
            __m256i is[N];
            for (int t = 0; t < N; ++t) is[t] = _mm256_setzero_si256();
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = (((sl[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4)) - 32;
                const __m256i n = unpack_iq4_32(wb + ib * 16);
                const __m256i wa = _mm256_shuffle_epi8(lut_abs, n);
                const __m256i ws = _mm256_shuffle_epi8(lut_sgn, n);
                const __m256i vsc = _mm256_set1_epi16(int16_t(ls));
                for (int t = 0; t < N; ++t) {
                    const __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[t]->q.data() + b * 256 + ib * 32));
                    is[t] = _mm256_add_epi32(is[t], _mm256_madd_epi16(_mm256_maddubs_epi16(wa, _mm256_sign_epi8(q32, ws)), vsc));
                }
            }
            for (int t = 0; t < N; ++t)
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * x[t]->d[size_t(b)]), _mm256_cvtepi32_ps(is[t]), acc[t]);
        }
        for (int t = 0; t < N; ++t) y[t][r - r0] = hsum256_ps(acc[t]);
    }
}

template <int N>
__attribute__((target("avx2,fma,f16c")))
void iq4nl_q8_avx2(const uint8_t * W, const uint8_t * aux, int cols,
                   const Xq * const * x, int r0, int r1, float * const * y) {
    const int nb = cols / 32;
    const int64_t rb = int64_t(nb) * 16, ab = int64_t(nb) * 2;
    const __m256i lut_abs = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i *>(kIq4Abs)));
    const __m256i lut_sgn = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i *>(kIq4Sgn)));
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rw = W + int64_t(r) * rb, * ra = aux + int64_t(r) * ab;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const float d = h2f_avx2(ra + int64_t(b) * 2);
            const __m256i n = unpack_iq4_32(rw + int64_t(b) * 16);
            const __m256i wa = _mm256_shuffle_epi8(lut_abs, n);
            const __m256i ws = _mm256_shuffle_epi8(lut_sgn, n);
            for (int t = 0; t < N; ++t) {
                const __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[t]->q.data() + b * 32));
                const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(wa, _mm256_sign_epi8(q32, ws)), ones16);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * x[t]->d[size_t(b)]), _mm256_cvtepi32_ps(p), acc[t]);
            }
        }
        for (int t = 0; t < N; ++t) y[t][r - r0] = hsum256_ps(acc[t]);
    }
}

template <int N>
void dispatch_q8_avx2_n(uint32_t type, const uint8_t * W, const uint8_t * aux, int cols,
                        const Xq * const * x, int r0, int r1, float * const * y) {
    switch (type) {
        case GGML_IQ2_XXS: iq2xxs_q8_avx2<N>(W, aux, cols, x, r0, r1, y); return;
        case GGML_IQ2_XS:  iq2xs_q8_avx2<N>(W, aux, cols, x, r0, r1, y); return;
        case GGML_IQ2_S:   iq2s_q8_avx2<N>(W, aux, cols, x, r0, r1, y); return;
        case GGML_IQ3_XXS: iq3xxs_q8_avx2<N>(W, aux, cols, x, r0, r1, y); return;
        case GGML_IQ3_S:   iq3s_q8_avx2<N>(W, aux, cols, x, r0, r1, y); return;
        case GGML_IQ1_S:   iq1s_q8_avx2<N>(W, aux, cols, x, r0, r1, y); return;
        case GGML_IQ1_M:   iq1m_q8_avx2<N>(W, aux, cols, x, r0, r1, y); return;
        case GGML_Q2_K:    q2k_bank_q8_avx2<N>(W, aux, cols, x, r0, r1, y); return;
        case GGML_Q3_K:    q3k_bank_q8_avx2<N>(W, aux, cols, x, r0, r1, y); return;
        case GGML_IQ4_XS:  iq4xs_q8_avx2<N>(W, aux, cols, x, r0, r1, y); return;
        case GGML_IQ4_NL:  iq4nl_q8_avx2<N>(W, aux, cols, x, r0, r1, y); return;
        default: throw std::invalid_argument("cpu_iq: unsupported Q8 bank format " + std::to_string(type));
    }
}

bool have_avx2_q8() {
    static const bool v = __builtin_cpu_supports("avx2") &&
                          __builtin_cpu_supports("fma") &&
                          __builtin_cpu_supports("f16c");
    return v;
}
#endif

}  // namespace

bool iq_bank_q8_supported(uint32_t gguf_type) {
#ifdef TQ_IQ_Q8_X86
    if (!have_avx2_q8()) return false;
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
            return true;
        default:
            return false;
    }
#else
    (void) gguf_type;
    return false;
#endif
}

int iq_bank_q8_act_block(uint32_t gguf_type) {
    return (gguf_type == GGML_IQ4_NL) ? 32 : 256;
}

void iq_bank_matmul_q8(uint32_t gguf_type, const uint8_t * W, const uint8_t * aux, int cols,
                       const Xq * const * x, int m, int r0, int r1, float * const * y) {
    if (m <= 0 || r0 >= r1) return;
    if (r0 < 0 || !W || !aux || !x || !y || !iq_bank_q8_supported(gguf_type) || iq_bank_row_bytes(gguf_type, cols) <= 0)
        throw std::invalid_argument("cpu_iq: invalid Q8 matmul arguments");
    const int blk = iq_bank_q8_act_block(gguf_type);
    for (int j = 0; j < m; ++j) {
        if (!x[j] || x[j]->cols != cols || x[j]->block != blk)
            throw std::invalid_argument("cpu_iq: Q8 activation block/cols mismatch");
    }
#ifdef TQ_IQ_Q8_X86
    int j = 0;
    for (; j + 6 <= m; j += 6) dispatch_q8_avx2_n<6>(gguf_type, W, aux, cols, x + j, r0, r1, y + j);
    const int rem = m - j;
    if (rem == 5) { dispatch_q8_avx2_n<5>(gguf_type, W, aux, cols, x + j, r0, r1, y + j); return; }
    if (rem == 4) { dispatch_q8_avx2_n<4>(gguf_type, W, aux, cols, x + j, r0, r1, y + j); return; }
    if (rem == 3) { dispatch_q8_avx2_n<3>(gguf_type, W, aux, cols, x + j, r0, r1, y + j); return; }
    if (rem == 2) { dispatch_q8_avx2_n<2>(gguf_type, W, aux, cols, x + j, r0, r1, y + j); return; }
    if (rem == 1) dispatch_q8_avx2_n<1>(gguf_type, W, aux, cols, x + j, r0, r1, y + j);
#endif
}

}}  // namespace tqllm::cpu
