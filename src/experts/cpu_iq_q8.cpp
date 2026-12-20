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

namespace tqllm { namespace cpu {
namespace {

using namespace iq_detail;

#ifdef TQ_IQ_X86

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

// Derived from kValuesIq4Nl so magnitude and sign LUTs stay single-source-of-truth.
struct alignas(16) Iq4AbsSgn {
    alignas(16) uint8_t abs[16];
    alignas(16) int8_t  sgn[16];
};
const Iq4AbsSgn kIq4Lut = [] {
    Iq4AbsSgn t{};
    for (int i = 0; i < 16; ++i) {
        const int v = int(kValuesIq4Nl[i]);
        t.abs[i] = uint8_t(v < 0 ? -v : v);
        t.sgn[i] = int8_t(v < 0 ? -1 : 1);
    }
    return t;
}();

// Odd 4-bit sub-block scales (2*q + 1 for q in 0..15) so vpbroadcastw loads straight from L1D without GPR->XMM transfer.
alignas(32) constexpr int16_t kOddScale[16] = {1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31};

// Exact FP16 +/-0.0 scale detection (0x0000 and 0x8000): skips dead weight rows/blocks without touching W.
__attribute__((target("avx2,fma,f16c"), always_inline))
inline bool fp16_is_zero(const uint8_t * p) {
    return (rd16(p) & 0x7FFFu) == 0u;
}

__attribute__((target("avx2,fma,f16c"), always_inline))
inline bool fp16_pair_is_zero(const uint8_t * p0, const uint8_t * p1) {
    return ((rd16(p0) | rd16(p1)) & 0x7FFFu) == 0u;
}

__attribute__((target("avx2,fma,f16c"), always_inline))
inline bool iq_row_all_zero_d(const uint8_t * ra, int nb, int aux_stride, int d_off = 0) {
    for (int b = 0; b < nb; ++b) {
        if ((rd16(ra + int64_t(b) * aux_stride + d_off) & 0x7FFFu) != 0u) return false;
    }
    return true;
}

__attribute__((target("avx2,fma,f16c"), always_inline))
inline bool iq_row_all_zero_d2(const uint8_t * ra, int nb, int aux_stride, int d_off0, int d_off1) {
    for (int b = 0; b < nb; ++b) {
        const uint8_t * ap = ra + int64_t(b) * aux_stride;
        if (((rd16(ap + d_off0) | rd16(ap + d_off1)) & 0x7FFFu) != 0u) return false;
    }
    return true;
}

template <int N>
__attribute__((target("avx2,fma,f16c"), always_inline))
inline bool all_xd_zero(const Xq * const * x, int b) {
    for (int t = 0; t < N; ++t) {
        if (x[t]->d[size_t(b)] != 0.0f) return false;
    }
    return true;
}

// Integer-domain 4x64-bit grid load (avoids FP-domain vmovhpd / vinsertf128 cross-domain bypass penalty).
__attribute__((target("avx2,fma,f16c"), always_inline))
inline __m256i load4_u64(const uint64_t * g, uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3) {
    const __m128i lo = _mm_unpacklo_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(g + i0)),
                                          _mm_loadl_epi64(reinterpret_cast<const __m128i *>(g + i1)));
    const __m128i hi = _mm_unpacklo_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(g + i2)),
                                          _mm_loadl_epi64(reinterpret_cast<const __m128i *>(g + i3)));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

__attribute__((target("avx2,fma,f16c"), always_inline))
inline __m256i load8_u32(const uint32_t * g, uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3,
                         uint32_t i4, uint32_t i5, uint32_t i6, uint32_t i7) {
    auto ld = [g](uint32_t idx) __attribute__((target("avx2,fma,f16c"), always_inline)) {
        float v;
        std::memcpy(&v, g + idx, sizeof(v));
        return _mm_set_ss(v);
    };
    const __m128 a01 = _mm_unpacklo_ps(ld(i0), ld(i1));
    const __m128 a23 = _mm_unpacklo_ps(ld(i2), ld(i3));
    const __m128 b01 = _mm_unpacklo_ps(ld(i4), ld(i5));
    const __m128 b23 = _mm_unpacklo_ps(ld(i6), ld(i7));
    const __m128 lo = _mm_movelh_ps(a01, a23);
    const __m128 hi = _mm_movelh_ps(b01, b23);
    return _mm256_castps_si256(_mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1));
}

// Branchless zero-table 32-bit sign mask: byte j is 0xFF iff bit j of mask32 is 1, else 0x00.
__attribute__((target("avx2,fma,f16c"), always_inline))
inline __m256i make_sign32_neg(uint32_t mask32, __m256i bcast, __m256i bits) {
    const __m256i m = _mm256_shuffle_epi8(_mm256_set1_epi32(int(mask32)), bcast);
    return _mm256_cmpeq_epi8(_mm256_and_si256(m, bits), bits);
}

// Negates byte j of q32 iff byte j of neg is 0xFF. Safe for Q8_K inputs clamped to [-127, +127].
__attribute__((target("avx2,fma,f16c"), always_inline))
inline __m256i apply_sign32_neg(__m256i q32, __m256i neg) {
    return _mm256_sub_epi8(_mm256_xor_si256(q32, neg), neg);
}

__attribute__((target("avx2,fma,f16c"), always_inline))
inline uint64_t rep4_i16(int16_t v) {
    return uint64_t(uint16_t(v)) * 0x0001000100010001ull;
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
__attribute__((target("avx2,fma,f16c"), always_inline))
inline void iq2xxs_step_subblock(const uint8_t * p, const uint64_t * grid, const uint64_t * sgn,
                                 const __m256i (&q)[N], __m256i (&acc)[N]) {
    const uint32_t w1 = rd32(p + 4);
    const __m256i g = load4_u64(grid, p[0], p[1], p[2], p[3]);
    const __m256i s = load4_u64(sgn, w1 & 127u, (w1 >> 7) & 127u, (w1 >> 14) & 127u, (w1 >> 21) & 127u);
    const __m256i sc = _mm256_set1_epi16(kOddScale[w1 >> 28]);
    for (int t = 0; t < N; ++t)
        acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(_mm256_maddubs_epi16(g, _mm256_sign_epi8(q[t], s)), sc));
}

template <int N, bool Contig>
__attribute__((target("avx2,fma,f16c"), always_inline))
inline void iq2xxs_q8_run_rows(const uint8_t * W, const uint8_t * aux, int nb, int64_t rb, int64_t ab,
                               const int8_t * const (&xq)[N], const float * const (&xd)[N],
                               const int * live, int base_r, int n_live, int r0, float * const * y) {
    const uint64_t * grid = kIq2XxsGrid;
    const uint64_t * sgn = kSignU64_7.data();
    auto row_idx = [&](int idx) -> int { return Contig ? (base_r + idx) : live[idx]; };
    int li = 0;
    if constexpr (N == 1) {
        const int8_t * const xq0 = xq[0];
        const float * const xd0 = xd[0];
        for (; n_live - li >= 4; li += 4) {
            const int lr0 = row_idx(li), lr1 = row_idx(li + 1), lr2 = row_idx(li + 2), lr3 = row_idx(li + 3);
            const uint8_t * const rw0 = W + int64_t(lr0) * rb;
            const uint8_t * const rw1 = Contig ? (rw0 + rb) : (W + int64_t(lr1) * rb);
            const uint8_t * const rw2 = Contig ? (rw0 + 2 * rb) : (W + int64_t(lr2) * rb);
            const uint8_t * const rw3 = Contig ? (rw0 + 3 * rb) : (W + int64_t(lr3) * rb);
            const uint8_t * const ra0 = aux + int64_t(lr0) * ab;
            const uint8_t * const ra1 = Contig ? (ra0 + ab) : (aux + int64_t(lr1) * ab);
            const uint8_t * const ra2 = Contig ? (ra0 + 2 * ab) : (aux + int64_t(lr2) * ab);
            const uint8_t * const ra3 = Contig ? (ra0 + 3 * ab) : (aux + int64_t(lr3) * ab);
            const bool has_pf = (n_live - li >= 8);
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const float xdb = xd0[b];
                if (xdb == 0.0f) continue;
                const int64_t boff = int64_t(b) * 64;
                const uint8_t * const wb0 = rw0 + boff;
                const uint8_t * const wb1 = rw1 + boff;
                const uint8_t * const wb2 = rw2 + boff;
                const uint8_t * const wb3 = rw3 + boff;
                if (has_pf) {
                    if constexpr (Contig) {
                        _mm_prefetch(reinterpret_cast<const char *>(wb0 + 4 * rb), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char *>(wb1 + 4 * rb), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char *>(wb2 + 4 * rb), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char *>(wb3 + 4 * rb), _MM_HINT_T0);
                    } else {
                        _mm_prefetch(reinterpret_cast<const char *>(W + int64_t(live[li + 4]) * rb + boff), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char *>(W + int64_t(live[li + 5]) * rb + boff), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char *>(W + int64_t(live[li + 6]) * rb + boff), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char *>(W + int64_t(live[li + 7]) * rb + boff), _MM_HINT_T0);
                    }
                }
                __m256i i0[1] = {_mm256_setzero_si256()}, i1[1] = {_mm256_setzero_si256()};
                __m256i i2[1] = {_mm256_setzero_si256()}, i3[1] = {_mm256_setzero_si256()};
                for (int ib = 0; ib < 8; ++ib) {
                    const __m256i q[1] = {_mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq0 + b * 256 + ib * 32))};
                    iq2xxs_step_subblock<1>(wb0 + ib * 8, grid, sgn, q, i0);
                    iq2xxs_step_subblock<1>(wb1 + ib * 8, grid, sgn, q, i1);
                    iq2xxs_step_subblock<1>(wb2 + ib * 8, grid, sgn, q, i2);
                    iq2xxs_step_subblock<1>(wb3 + ib * 8, grid, sgn, q, i3);
                }
                const int64_t aoff = int64_t(b) * 4;
                a0 = _mm256_fmadd_ps(_mm256_set1_ps((h2f_avx2(ra0 + aoff) * 0.125f) * xdb), _mm256_cvtepi32_ps(i0[0]), a0);
                a1 = _mm256_fmadd_ps(_mm256_set1_ps((h2f_avx2(ra1 + aoff) * 0.125f) * xdb), _mm256_cvtepi32_ps(i1[0]), a1);
                a2 = _mm256_fmadd_ps(_mm256_set1_ps((h2f_avx2(ra2 + aoff) * 0.125f) * xdb), _mm256_cvtepi32_ps(i2[0]), a2);
                a3 = _mm256_fmadd_ps(_mm256_set1_ps((h2f_avx2(ra3 + aoff) * 0.125f) * xdb), _mm256_cvtepi32_ps(i3[0]), a3);
            }
            y[0][lr0 - r0] = hsum256_ps(a0);
            y[0][lr1 - r0] = hsum256_ps(a1);
            y[0][lr2 - r0] = hsum256_ps(a2);
            y[0][lr3 - r0] = hsum256_ps(a3);
        }
    } else if constexpr (N == 2 || N == 3) {
        for (; n_live - li >= 2; li += 2) {
            const int lr0 = row_idx(li), lr1 = row_idx(li + 1);
            const uint8_t * const rw0 = W + int64_t(lr0) * rb;
            const uint8_t * const rw1 = Contig ? (rw0 + rb) : (W + int64_t(lr1) * rb);
            const uint8_t * const ra0 = aux + int64_t(lr0) * ab;
            const uint8_t * const ra1 = Contig ? (ra0 + ab) : (aux + int64_t(lr1) * ab);
            const bool has_pf = (n_live - li >= 4);
            __m256 acc0[N], acc1[N];
            for (int t = 0; t < N; ++t) {
                acc0[t] = _mm256_setzero_ps();
                acc1[t] = _mm256_setzero_ps();
            }
            for (int b = 0; b < nb; ++b) {
                bool any_x = false;
                for (int t = 0; t < N; ++t) any_x |= (xd[t][b] != 0.0f);
                if (!any_x) continue;
                const int64_t boff = int64_t(b) * 64;
                const uint8_t * const wb0 = rw0 + boff;
                const uint8_t * const wb1 = rw1 + boff;
                if (has_pf) {
                    if constexpr (Contig) {
                        _mm_prefetch(reinterpret_cast<const char *>(wb0 + 2 * rb), _MM_HINT_T1);
                        _mm_prefetch(reinterpret_cast<const char *>(wb1 + 2 * rb), _MM_HINT_T1);
                    } else {
                        _mm_prefetch(reinterpret_cast<const char *>(W + int64_t(live[li + 2]) * rb + boff), _MM_HINT_T1);
                        _mm_prefetch(reinterpret_cast<const char *>(W + int64_t(live[li + 3]) * rb + boff), _MM_HINT_T1);
                    }
                }
                __m256i is0[N], is1[N];
                for (int t = 0; t < N; ++t) {
                    is0[t] = _mm256_setzero_si256();
                    is1[t] = _mm256_setzero_si256();
                }
                for (int ib = 0; ib < 8; ++ib) {
                    __m256i q[N];
                    for (int t = 0; t < N; ++t)
                        q[t] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq[t] + b * 256 + ib * 32));
                    iq2xxs_step_subblock<N>(wb0 + ib * 8, grid, sgn, q, is0);
                    iq2xxs_step_subblock<N>(wb1 + ib * 8, grid, sgn, q, is1);
                }
                const int64_t aoff = int64_t(b) * 4;
                const float d0 = h2f_avx2(ra0 + aoff) * 0.125f;
                const float d1 = h2f_avx2(ra1 + aoff) * 0.125f;
                for (int t = 0; t < N; ++t) {
                    const float xdb = xd[t][b];
                    acc0[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * xdb), _mm256_cvtepi32_ps(is0[t]), acc0[t]);
                    acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * xdb), _mm256_cvtepi32_ps(is1[t]), acc1[t]);
                }
            }
            for (int t = 0; t < N; ++t) {
                y[t][lr0 - r0] = hsum256_ps(acc0[t]);
                y[t][lr1 - r0] = hsum256_ps(acc1[t]);
            }
        }
    }
    for (; li < n_live; ++li) {
        const int r = row_idx(li);
        const uint8_t * rw = W + int64_t(r) * rb, * ra = aux + int64_t(r) * ab;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * ap = ra + int64_t(b) * 4;
            if (fp16_is_zero(ap)) continue;
            bool any_x = false;
            for (int t = 0; t < N; ++t) any_x |= (xd[t][b] != 0.0f);
            if (!any_x) continue;
            const uint8_t * wb = rw + int64_t(b) * 64;
            __m256i is[N];
            for (int t = 0; t < N; ++t) is[t] = _mm256_setzero_si256();
            for (int ib = 0; ib < 8; ++ib) {
                __m256i q[N];
                for (int t = 0; t < N; ++t)
                    q[t] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq[t] + b * 256 + ib * 32));
                iq2xxs_step_subblock<N>(wb + ib * 8, grid, sgn, q, is);
            }
            const float d = h2f_avx2(ap) * 0.125f;
            for (int t = 0; t < N; ++t)
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * xd[t][b]), _mm256_cvtepi32_ps(is[t]), acc[t]);
        }
        for (int t = 0; t < N; ++t) y[t][r - r0] = hsum256_ps(acc[t]);
    }
}

template <int N>
__attribute__((target("avx2,fma,f16c")))
void iq2xxs_q8_avx2(const uint8_t * W, const uint8_t * aux, int cols,
                    const Xq * const * x, int r0, int r1, float * const * y) {
    const int nb = cols / 256;
    const int64_t rb = int64_t(nb) * 64, ab = int64_t(nb) * 4;
    const int8_t * xq[N];
    const float * xd[N];
    for (int t = 0; t < N; ++t) {
        xq[t] = x[t]->q.data();
        xd[t] = x[t]->d.data();
    }
    constexpr int kTile = 1024;
    int live[kTile];
    for (int rb0 = r0; rb0 < r1;) {
        const int tile_n = (r1 - rb0 > kTile) ? kTile : (r1 - rb0);
        const int rb1 = rb0 + tile_n;
        bool any_dead = false;
        int n_live = 0;
        for (int r = rb0; r < rb1; ++r) {
            if (iq_row_all_zero_d(aux + int64_t(r) * ab, nb, 4)) {
                if (!any_dead) {
                    for (int k = rb0; k < r; ++k) live[n_live++] = k;
                    any_dead = true;
                }
                for (int t = 0; t < N; ++t) y[t][r - r0] = 0.0f;
            } else if (any_dead) {
                live[n_live++] = r;
            }
        }
        if (!any_dead) {
            iq2xxs_q8_run_rows<N, true>(W, aux, nb, rb, ab, xq, xd, nullptr, rb0, tile_n, r0, y);
        } else if (n_live > 0) {
            iq2xxs_q8_run_rows<N, false>(W, aux, nb, rb, ab, xq, xd, live, rb0, n_live, r0, y);
        }
        rb0 = rb1;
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
        const uint8_t * ra = aux + int64_t(r) * ab;
        if (iq_row_all_zero_d(ra, nb, 12)) {
            for (int t = 0; t < N; ++t) y[t][r - r0] = 0.0f;
            continue;
        }
        const uint8_t * rw = W + int64_t(r) * rb;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * ap = ra + int64_t(b) * 12;
            if (fp16_is_zero(ap) || all_xd_zero<N>(x, b)) continue;
            const uint8_t * wb = rw + int64_t(b) * 64;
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
        const uint8_t * ra = aux + int64_t(r) * ab;
        if (iq_row_all_zero_d(ra, nb, 20)) {
            for (int t = 0; t < N; ++t) y[t][r - r0] = 0.0f;
            continue;
        }
        const uint8_t * rw = W + int64_t(r) * rb;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * ap = ra + int64_t(b) * 20;
            if (fp16_is_zero(ap) || all_xd_zero<N>(x, b)) continue;
            const uint8_t * wb = rw + int64_t(b) * 64;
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
                const __m256i neg = make_sign32_neg(mask32, bcast, bits);
                const __m256i g = load4_u64(grid,
                                            qs[0] | ((hb << 8) & 0x300u),
                                            qs[1] | ((hb << 6) & 0x300u),
                                            qs[2] | ((hb << 4) & 0x300u),
                                            qs[3] | ((hb << 2) & 0x300u));
                for (int t = 0; t < N; ++t) {
                    const __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[t]->q.data() + b * 256 + ib * 32));
                    const __m256i p = _mm256_maddubs_epi16(g, apply_sign32_neg(q32, neg));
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
        const uint8_t * ra = aux + int64_t(r) * ab;
        if (iq_row_all_zero_d(ra, nb, 4)) {
            for (int t = 0; t < N; ++t) y[t][r - r0] = 0.0f;
            continue;
        }
        const uint8_t * rw = W + int64_t(r) * rb;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * ap = ra + int64_t(b) * 4;
            if (fp16_is_zero(ap) || all_xd_zero<N>(x, b)) continue;
            const uint8_t * wb = rw + int64_t(b) * 96;
            const float d = h2f_avx2(ap) * 0.25f;
            __m256i is[N];
            for (int t = 0; t < N; ++t) is[t] = _mm256_setzero_si256();
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t * qs = wb + ib * 12;
                const uint32_t a = rd32(qs + 8);
                const __m256i g = load8_u32(grid, qs[0], qs[1], qs[2], qs[3], qs[4], qs[5], qs[6], qs[7]);
                const __m256i s = load4_u64(sgn, a & 127u, (a >> 7) & 127u, (a >> 14) & 127u, (a >> 21) & 127u);
                const __m256i sc = _mm256_set1_epi16(kOddScale[a >> 28]);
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
        const uint8_t * ra = aux + int64_t(r) * ab;
        if (iq_row_all_zero_d(ra, nb, 16)) {
            for (int t = 0; t < N; ++t) y[t][r - r0] = 0.0f;
            continue;
        }
        const uint8_t * rw = W + int64_t(r) * rb;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * ap = ra + int64_t(b) * 16;
            if (fp16_is_zero(ap) || all_xd_zero<N>(x, b)) continue;
            const uint8_t * wb = rw + int64_t(b) * 96;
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
                const __m256i neg = make_sign32_neg(mask32, bcast, bits);
                const __m256i g = load8_u32(grid,
                                            qs[0] | ((hb & 1u) << 8),   qs[1] | ((hb & 2u) << 7),
                                            qs[2] | ((hb & 4u) << 6),   qs[3] | ((hb & 8u) << 5),
                                            qs[4] | ((hb & 16u) << 4),  qs[5] | ((hb & 32u) << 3),
                                            qs[6] | ((hb & 64u) << 2),  qs[7] | ((hb & 128u) << 1));
                for (int t = 0; t < N; ++t) {
                    const __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[t]->q.data() + b * 256 + ib * 32));
                    const __m256i p = _mm256_maddubs_epi16(g, apply_sign32_neg(q32, neg));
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
        const uint8_t * ra = aux + int64_t(r) * ab;
        if (iq_row_all_zero_d(ra, nb, 20)) {
            for (int t = 0; t < N; ++t) y[t][r - r0] = 0.0f;
            continue;
        }
        const uint8_t * rw = W + int64_t(r) * rb;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * ap = ra + int64_t(b) * 20;
            if (fp16_is_zero(ap) || all_xd_zero<N>(x, b)) continue;
            const uint8_t * wb = rw + int64_t(b) * 32;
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
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rw = W + int64_t(r) * rb, * ra = aux + int64_t(r) * ab;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * ap = ra + int64_t(b) * 24;
            uint16_t sc[4];
            const float d = iq1m_decode_d_avx2(ap, sc);
            if (d == 0.0f || all_xd_zero<N>(x, b)) continue;
            const uint8_t * wb = rw + int64_t(b) * 32;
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
        const uint8_t * ra = aux + int64_t(r) * ab;
        if (iq_row_all_zero_d2(ra, nb, 20, 16, 18)) {
            for (int t = 0; t < N; ++t) y[t][r - r0] = 0.0f;
            continue;
        }
        const uint8_t * rw = W + int64_t(r) * rb;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * ap = ra + int64_t(b) * 20;
            if (fp16_pair_is_zero(ap + 16, ap + 18) || all_xd_zero<N>(x, b)) continue;
            const uint8_t * wb = rw + int64_t(b) * 64;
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
        const uint8_t * ra = aux + int64_t(r) * ab;
        if (iq_row_all_zero_d(ra, nb, 20, 16)) {
            for (int t = 0; t < N; ++t) y[t][r - r0] = 0.0f;
            continue;
        }
        const uint8_t * rw = W + int64_t(r) * rb;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * ap = ra + int64_t(b) * 20;
            if (fp16_is_zero(ap + 16) || all_xd_zero<N>(x, b)) continue;
            const uint8_t * wb = rw + int64_t(b) * 96;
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
    const __m256i lut_abs = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i *>(kIq4Lut.abs)));
    const __m256i lut_sgn = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i *>(kIq4Lut.sgn)));
    for (int r = r0; r < r1; ++r) {
        const uint8_t * ra = aux + int64_t(r) * ab;
        if (iq_row_all_zero_d(ra, nb, 8)) {
            for (int t = 0; t < N; ++t) y[t][r - r0] = 0.0f;
            continue;
        }
        const uint8_t * rw = W + int64_t(r) * rb;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * ap = ra + int64_t(b) * 8;
            if (fp16_is_zero(ap) || all_xd_zero<N>(x, b)) continue;
            const uint8_t * wb = rw + int64_t(b) * 128;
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
    const __m256i lut_abs = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i *>(kIq4Lut.abs)));
    const __m256i lut_sgn = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i *>(kIq4Lut.sgn)));
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int r = r0; r < r1; ++r) {
        const uint8_t * ra = aux + int64_t(r) * ab;
        if (iq_row_all_zero_d(ra, nb, 2)) {
            for (int t = 0; t < N; ++t) y[t][r - r0] = 0.0f;
            continue;
        }
        const uint8_t * rw = W + int64_t(r) * rb;
        __m256 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t * ap = ra + int64_t(b) * 2;
            if (fp16_is_zero(ap) || all_xd_zero<N>(x, b)) continue;
            const float d = h2f_avx2(ap);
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

#endif

}  // namespace

bool iq_bank_q8_supported(uint32_t gguf_type) {
#ifdef TQ_IQ_X86
    return iq_detail::have_avx2() && gguf_type != GGML_NVFP4G && iq_bank_supported(gguf_type);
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
    const size_t need_d = size_t(cols / blk);
    const bool need_sum16 = (gguf_type == GGML_IQ1_S || gguf_type == GGML_Q2_K || gguf_type == GGML_Q3_K);
    const size_t need_s16 = need_sum16 ? size_t(cols / 16) : 0u;
    for (int j = 0; j < m; ++j) {
        if (!y[j] || !x[j] || x[j]->cols != cols || x[j]->block != blk ||
            x[j]->q.size() < size_t(cols) || x[j]->d.size() < need_d ||
            (need_sum16 && x[j]->sum16.size() < need_s16))
            throw std::invalid_argument("cpu_iq: Q8 activation buffer/shape mismatch");
    }
#ifdef TQ_IQ_X86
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
