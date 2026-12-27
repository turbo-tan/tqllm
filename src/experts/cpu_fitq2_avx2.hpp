#pragma once
// Pure-AVX2 fused tile decoders + int8-activation dot microkernels for all 15 FITQ 2.0 packed codes
// (fq0p5..fq6). Included exclusively by src/experts/cpu_fitq2.cpp on x86-64 GCC/Clang builds.
//
// Every code decodes 2 rows at a time (row r in low 128b, row r+8 in high 128b) directly in YMM
// registers with zero stack tile buffer and zero out-of-bounds over-reads on the last tile:
//   - All 12 lower codes (fq0p5..fq4p5, max_w <= 57 <= 63) use the 1-vpmaddubsw int16 pair-dot path.
//   - The 3 high-bit codes (fq5, fq5p5, fq6, max_w <= 240) use the exact 7-bit + MSB split pair-dot path.

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)

#include "fitq_mat.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace tqllm { namespace cpu { namespace fitq2_avx2 {

inline uint32_t load_le32_u(const uint8_t * p) noexcept {
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

alignas(32) constexpr int32_t kSplitLoTbl[8] = {
    int32_t(fitq_split_lo(0)), int32_t(fitq_split_lo(1)), int32_t(fitq_split_lo(2)), int32_t(fitq_split_lo(3)),
    int32_t(fitq_split_lo(0)), int32_t(fitq_split_lo(1)), int32_t(fitq_split_lo(2)), int32_t(fitq_split_lo(3)),
};
alignas(32) constexpr int32_t kSplitHiTbl[8] = {
    int32_t(fitq_split_hi(0)), int32_t(fitq_split_hi(1)), int32_t(fitq_split_hi(2)), int32_t(fitq_split_hi(3)),
    int32_t(fitq_split_hi(0)), int32_t(fitq_split_hi(1)), int32_t(fitq_split_hi(2)), int32_t(fitq_split_hi(3)),
};

// ---- Coarse step 6 (state_bits=24, 48 B): fq3p5, fq5p5 ----
alignas(32) constexpr int32_t kStep6LshTbl[8] = {6, 4, 2, 0, 6, 4, 2, 0};
alignas(32) constexpr int8_t kStep6PermTbl[4][32] = {
    { 7,  0,  1,  2,  6,  7,  0,  1,  5,  6,  7,  0,  4,  5,  6,  7,
      7,  0,  1,  2,  6,  7,  0,  1,  5,  6,  7,  0,  4,  5,  6,  7},
    { 4,  5,  6,  7, 11,  4,  5,  6, 10, 11,  4,  5,  9, 10, 11,  4,
      4,  5,  6,  7, 11,  4,  5,  6, 10, 11,  4,  5,  9, 10, 11,  4},
    { 9, 10, 11,  4,  8,  9, 10, 11, 15,  8,  9, 10, 14, 15,  8,  9,
      9, 10, 11,  4,  8,  9, 10, 11, 15,  8,  9, 10, 14, 15,  8,  9},
    {14, 15,  8,  9, 13, 14, 15,  8, 12, 13, 14, 15, -1, 12, 13, 14,
     14, 15,  8,  9, 13, 14, 15,  8, 12, 13, 14, 15, -1, 12, 13, 14},
};

// ---- Coarse step 8 (state_bits=32, 0 shifts, 4B-aligned 16B window): fq0p5, fq1, fq2, fq3, fq4, fq5, fq6 ----
alignas(32) constexpr int8_t kStep8PermTbl[2][32] = {
    { 7,  0,  1,  2,  6,  7,  0,  1,  5,  6,  7,  0,  4,  5,  6,  7,
      7,  0,  1,  2,  6,  7,  0,  1,  5,  6,  7,  0,  4,  5,  6,  7},
    {11,  4,  5,  6, 10, 11,  4,  5,  9, 10, 11,  4,  8,  9, 10, 11,
     11,  4,  5,  6, 10, 11,  4,  5,  9, 10, 11,  4,  8,  9, 10, 11},
};

// ---- Coarse step 10 (state_bits=32, 5 B per 4 steps, 2 word-aligned phases): fq1p25, fq2p5, fq4p5 ----
alignas(32) constexpr int32_t kStep10LshTbl[8] = {2, 4, 6, 0, 2, 4, 6, 0};
alignas(32) constexpr int32_t kStep10RshTbl[8] = {6, 4, 2, 8, 6, 4, 2, 8};
alignas(32) constexpr int8_t kStep10PermLo[2][2][32] = {
    {
        { 7,  0,  1,  2,  6,  7,  0,  1,  5,  6,  7,  0, 11,  4,  5,  6,
          7,  0,  1,  2,  6,  7,  0,  1,  5,  6,  7,  0, 11,  4,  5,  6},
        {10, 11,  4,  5,  9, 10, 11,  4,  8,  9, 10, 11, 14, 15,  8,  9,
         10, 11,  4,  5,  9, 10, 11,  4,  8,  9, 10, 11, 14, 15,  8,  9},
    },
    {
        { 5,  6,  7,  0,  4,  5,  6,  7, 11,  4,  5,  6,  9, 10, 11,  4,
          5,  6,  7,  0,  4,  5,  6,  7, 11,  4,  5,  6,  9, 10, 11,  4},
        { 8,  9, 10, 11, 15,  8,  9, 10, 14, 15,  8,  9, 12, 13, 14, 15,
          8,  9, 10, 11, 15,  8,  9, 10, 14, 15,  8,  9, 12, 13, 14, 15},
    },
};
alignas(32) constexpr int8_t kStep10PermHi[2][2][32] = {
    {
        { 6, -1, -1, -1,  5, -1, -1, -1,  4, -1, -1, -1, -1, -1, -1, -1,
          6, -1, -1, -1,  5, -1, -1, -1,  4, -1, -1, -1, -1, -1, -1, -1},
        { 9, -1, -1, -1,  8, -1, -1, -1, 15, -1, -1, -1, -1, -1, -1, -1,
          9, -1, -1, -1,  8, -1, -1, -1, 15, -1, -1, -1, -1, -1, -1, -1},
    },
    {
        { 4, -1, -1, -1, 11, -1, -1, -1, 10, -1, -1, -1, -1, -1, -1, -1,
          4, -1, -1, -1, 11, -1, -1, -1, 10, -1, -1, -1, -1, -1, -1, -1},
        {15, -1, -1, -1, 14, -1, -1, -1, 13, -1, -1, -1, -1, -1, -1, -1,
         15, -1, -1, -1, 14, -1, -1, -1, 13, -1, -1, -1, -1, -1, -1, -1},
    },
};

// ---- Coarse step 12 (state_bits=32, 6 B per 4 steps, 1 word-aligned phase): fq0p75, fq1p5 ----
alignas(32) constexpr int32_t kStep12LshTbl[8] = {4, 0, 4, 0, 4, 0, 4, 0};
alignas(32) constexpr int8_t kStep12PermLo[2][32] = {
    { 7,  0,  1,  2,  5,  6,  7,  0,  4,  5,  6,  7, 10, 11,  4,  5,
      7,  0,  1,  2,  5,  6,  7,  0,  4,  5,  6,  7, 10, 11,  4,  5},
    { 9, 10, 11,  4, 15,  8,  9, 10, 14, 15,  8,  9, 12, 13, 14, 15,
      9, 10, 11,  4, 15,  8,  9, 10, 14, 15,  8,  9, 12, 13, 14, 15},
};
alignas(32) constexpr int8_t kStep12PermHi[2][32] = {
    { 6, -1, -1, -1, -1, -1, -1, -1, 11, -1, -1, -1, -1, -1, -1, -1,
      6, -1, -1, -1, -1, -1, -1, -1, 11, -1, -1, -1, -1, -1, -1, -1},
    { 8, -1, -1, -1, -1, -1, -1, -1, 13, -1, -1, -1, -1, -1, -1, -1,
      8, -1, -1, -1, -1, -1, -1, -1, 13, -1, -1, -1, -1, -1, -1, -1},
};

// ---- Coarse step 7 (state_bits=32, 7 B per 8 steps, 4 word-aligned phases): fq1p75 ----
alignas(32) constexpr int32_t kStep7LshTbl[2][8] = {
    {7, 6, 5, 4, 7, 6, 5, 4},
    {3, 2, 1, 0, 3, 2, 1, 0},
};
alignas(32) constexpr int32_t kStep7RshTbl[2][8] = {
    {1, 2, 3, 4, 1, 2, 3, 4},
    {5, 6, 7, 8, 5, 6, 7, 8},
};
alignas(32) constexpr int8_t kStep7PermLo[4][2][32] = {
    {
        { 0,  1,  2,  3,  7,  0,  1,  2,  6,  7,  0,  1,  5,  6,  7,  0,
          0,  1,  2,  3,  7,  0,  1,  2,  6,  7,  0,  1,  5,  6,  7,  0},
        { 4,  5,  6,  7, 11,  4,  5,  6, 10, 11,  4,  5,  9, 10, 11,  4,
          4,  5,  6,  7, 11,  4,  5,  6, 10, 11,  4,  5,  9, 10, 11,  4},
    },
    {
        { 5,  6,  7,  0,  4,  5,  6,  7, 11,  4,  5,  6, 10, 11,  4,  5,
          5,  6,  7,  0,  4,  5,  6,  7, 11,  4,  5,  6, 10, 11,  4,  5},
        { 9, 10, 11,  4,  8,  9, 10, 11, 15,  8,  9, 10, 14, 15,  8,  9,
          9, 10, 11,  4,  8,  9, 10, 11, 15,  8,  9, 10, 14, 15,  8,  9},
    },
    {
        { 6,  7,  0,  1,  5,  6,  7,  0,  4,  5,  6,  7, 11,  4,  5,  6,
          6,  7,  0,  1,  5,  6,  7,  0,  4,  5,  6,  7, 11,  4,  5,  6},
        {10, 11,  4,  5,  9, 10, 11,  4,  8,  9, 10, 11, 15,  8,  9, 10,
         10, 11,  4,  5,  9, 10, 11,  4,  8,  9, 10, 11, 15,  8,  9, 10},
    },
    {
        { 7,  0,  1,  2,  6,  7,  0,  1,  5,  6,  7,  0,  4,  5,  6,  7,
          7,  0,  1,  2,  6,  7,  0,  1,  5,  6,  7,  0,  4,  5,  6,  7},
        {11,  4,  5,  6, 10, 11,  4,  5,  9, 10, 11,  4,  8,  9, 10, 11,
         11,  4,  5,  6, 10, 11,  4,  5,  9, 10, 11,  4,  8,  9, 10, 11},
    },
};
alignas(32) constexpr int8_t kStep7PermHi[4][2][32] = {
    {
        { 7, -1, -1, -1,  6, -1, -1, -1,  5, -1, -1, -1,  4, -1, -1, -1,
          7, -1, -1, -1,  6, -1, -1, -1,  5, -1, -1, -1,  4, -1, -1, -1},
        {11, -1, -1, -1, 10, -1, -1, -1,  9, -1, -1, -1, -1, -1, -1, -1,
         11, -1, -1, -1, 10, -1, -1, -1,  9, -1, -1, -1, -1, -1, -1, -1},
    },
    {
        { 4, -1, -1, -1, 11, -1, -1, -1, 10, -1, -1, -1,  9, -1, -1, -1,
          4, -1, -1, -1, 11, -1, -1, -1, 10, -1, -1, -1,  9, -1, -1, -1},
        { 8, -1, -1, -1, 15, -1, -1, -1, 14, -1, -1, -1, -1, -1, -1, -1,
          8, -1, -1, -1, 15, -1, -1, -1, 14, -1, -1, -1, -1, -1, -1, -1},
    },
    {
        { 5, -1, -1, -1,  4, -1, -1, -1, 11, -1, -1, -1, 10, -1, -1, -1,
          5, -1, -1, -1,  4, -1, -1, -1, 11, -1, -1, -1, 10, -1, -1, -1},
        { 9, -1, -1, -1,  8, -1, -1, -1, 15, -1, -1, -1, -1, -1, -1, -1,
          9, -1, -1, -1,  8, -1, -1, -1, 15, -1, -1, -1, -1, -1, -1, -1},
    },
    {
        { 6, -1, -1, -1,  5, -1, -1, -1,  4, -1, -1, -1, 11, -1, -1, -1,
          6, -1, -1, -1,  5, -1, -1, -1,  4, -1, -1, -1, 11, -1, -1, -1},
        {10, -1, -1, -1,  9, -1, -1, -1,  8, -1, -1, -1, -1, -1, -1, -1,
         10, -1, -1, -1,  9, -1, -1, -1,  8, -1, -1, -1, -1, -1, -1, -1},
    },
};

// ---- Fine bit-shift tables ----
alignas(32) constexpr int32_t kFine1ShTbl[2][8] = {
    {0, 1, 2, 3, 0, 1, 2, 3},
    {4, 5, 6, 7, 4, 5, 6, 7},
};
alignas(32) constexpr int32_t kFine2ShTbl[8] = {0, 2, 4, 6, 0, 2, 4, 6};
alignas(32) constexpr int32_t kFine3Sh0Tbl[8] = {0, 3, 0, 3, 0, 3, 0, 3};
alignas(32) constexpr int32_t kFine3Sh1ATbl[8] = {0, 3, 6, 7, 0, 3, 6, 7};
alignas(32) constexpr int32_t kFine3Sh1BTbl[8] = {0, 0, 4, 5, 0, 0, 4, 5};
alignas(32) constexpr int32_t kFine3MaskATbl[8] = {
    0x07070707, 0x07070707, 0x03030303, 0x01010101,
    0x07070707, 0x07070707, 0x03030303, 0x01010101,
};
alignas(32) constexpr int32_t kFine3MaskBTbl[8] = {
    0x00000000, 0x00000000, 0x04040404, 0x06060606,
    0x00000000, 0x00000000, 0x04040404, 0x06060606,
};
alignas(32) constexpr int32_t kFine4ShTbl[8] = {0, 4, 0, 4, 0, 4, 0, 4};

// ---- Pair dot helpers (row r in lo128, row r+8 in hi128) ----

__attribute__((target("avx2"), always_inline))
inline __m256i pair_dot_small_avx2(__m256i wa, __m256i wb, __m256i q, __m256i kOnes16) noexcept {
    // Valid for all 12 codes with max_w <= 63 (fq0p5..fq4p5): |ma+mb| <= 4*57*128 = 29,184 < 32,767.
    const __m256i ma = _mm256_maddubs_epi16(wa, q);
    const __m256i mb = _mm256_maddubs_epi16(wb, q);
    const __m256i sum16 = _mm256_add_epi16(_mm256_unpacklo_epi32(ma, mb), _mm256_unpackhi_epi32(ma, mb));
    return _mm256_madd_epi16(sum16, kOnes16);
}

__attribute__((target("avx2"), always_inline))
inline __m256i dot2_u8_avx2(__m256i w2, __m256i q, __m256i kLow7, __m256i kOnes16) noexcept {
    const __m256i wlo = _mm256_and_si256(w2, kLow7);
    const __m256i whi = _mm256_andnot_si256(kLow7, w2);
    const __m256i dlo = _mm256_madd_epi16(_mm256_maddubs_epi16(wlo, q), kOnes16);
    const __m256i dhi = _mm256_madd_epi16(_mm256_maddubs_epi16(whi, q), kOnes16);
    return _mm256_add_epi32(dlo, dhi);
}

__attribute__((target("avx2"), always_inline))
inline __m256i pair_dot_u8_avx2(__m256i wa, __m256i wb, __m256i q, __m256i kLow7, __m256i kOnes16) noexcept {
    const __m256i da = dot2_u8_avx2(wa, q, kLow7, kOnes16);
    const __m256i db = dot2_u8_avx2(wb, q, kLow7, kOnes16);
    return _mm256_add_epi32(_mm256_unpacklo_epi32(da, db), _mm256_unpackhi_epi32(da, db));
}

template <int M, bool FirstKt, bool HighRange>
__attribute__((target("avx2"), always_inline))
inline void accum_4pairs_avx2(__m256i w0, __m256i w1, __m256i w2, __m256i w3,
                              const __m256i * __restrict__ qx,
                              int32_t * __restrict__ dot_base, size_t dot_stride, int r_off) noexcept {
    const __m256i kOnes16 = _mm256_set1_epi16(1);
    const __m256i kLow7 = _mm256_set1_epi8(0x7f);
    for (int t = 0; t < M; ++t) {
        const __m256i q = qx[t];
        const __m256i s01 = HighRange ? pair_dot_u8_avx2(w0, w1, q, kLow7, kOnes16)
                                      : pair_dot_small_avx2(w0, w1, q, kOnes16);
        const __m256i s23 = HighRange ? pair_dot_u8_avx2(w2, w3, q, kLow7, kOnes16)
                                      : pair_dot_small_avx2(w2, w3, q, kOnes16);
        const __m256i res = _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23),
                                             _mm256_unpackhi_epi64(s01, s23));
        const __m128i lo = _mm256_castsi256_si128(res);
        const __m128i hi = _mm256_extracti128_si256(res, 1);
        int32_t * d_lo = dot_base + size_t(t) * dot_stride + r_off;
        int32_t * d_hi = d_lo + 8;
        if constexpr (FirstKt) {
            _mm_store_si128(reinterpret_cast<__m128i *>(d_lo), lo);
            _mm_store_si128(reinterpret_cast<__m128i *>(d_hi), hi);
        } else {
            _mm_store_si128(reinterpret_cast<__m128i *>(d_lo),
                            _mm_add_epi32(_mm_load_si128(reinterpret_cast<const __m128i *>(d_lo)), lo));
            _mm_store_si128(reinterpret_cast<__m128i *>(d_hi),
                            _mm_add_epi32(_mm_load_si128(reinterpret_cast<const __m128i *>(d_hi)), hi));
        }
    }
}

template <int M, bool FirstKt, bool HighRange>
__attribute__((target("avx2"), always_inline))
inline void finish_4pairs_avx2(const __m256i (&s01)[M], __m256i w2, __m256i w3,
                               const __m256i * __restrict__ qx,
                               int32_t * __restrict__ dot_base, size_t dot_stride, int r_off) noexcept {
    const __m256i kOnes16 = _mm256_set1_epi16(1);
    const __m256i kLow7 = _mm256_set1_epi8(0x7f);
    for (int t = 0; t < M; ++t) {
        const __m256i s23 = HighRange ? pair_dot_u8_avx2(w2, w3, qx[t], kLow7, kOnes16)
                                      : pair_dot_small_avx2(w2, w3, qx[t], kOnes16);
        const __m256i res = _mm256_add_epi32(_mm256_unpacklo_epi64(s01[t], s23),
                                             _mm256_unpackhi_epi64(s01[t], s23));
        const __m128i lo = _mm256_castsi256_si128(res);
        const __m128i hi = _mm256_extracti128_si256(res, 1);
        int32_t * d_lo = dot_base + size_t(t) * dot_stride + r_off;
        int32_t * d_hi = d_lo + 8;
        if constexpr (FirstKt) {
            _mm_store_si128(reinterpret_cast<__m128i *>(d_lo), lo);
            _mm_store_si128(reinterpret_cast<__m128i *>(d_hi), hi);
        } else {
            _mm_store_si128(reinterpret_cast<__m128i *>(d_lo),
                            _mm_add_epi32(_mm_load_si128(reinterpret_cast<const __m128i *>(d_lo)), lo));
            _mm_store_si128(reinterpret_cast<__m128i *>(d_hi),
                            _mm_add_epi32(_mm_load_si128(reinterpret_cast<const __m128i *>(d_hi)), hi));
        }
    }
}

// ---- Coarse family evaluators (from 8 x uint32 states in YMM) ----

template <FitqCodeFamily Fam>
__attribute__((target("avx2"), always_inline))
inline __m256i eval_coarse_v4_avx2(__m256i st, __m256i kNib) noexcept {
    const __m256i kLo = _mm256_load_si256(reinterpret_cast<const __m256i *>(kSplitLoTbl));
    const __m256i a = _mm256_mullo_epi32(st, kLo);
    __m256i c = _mm256_add_epi8(_mm256_and_si256(a, kNib),
                                _mm256_and_si256(_mm256_srli_epi16(a, 4), kNib));
    if constexpr (Fam == FitqCodeFamily::Q3 || Fam == FitqCodeFamily::Q4) {
        const __m256i kHi = _mm256_load_si256(reinterpret_cast<const __m256i *>(kSplitHiTbl));
        const __m256i b = _mm256_mullo_epi32(st, kHi);
        c = _mm256_add_epi8(c, _mm256_and_si256(b, kNib));
        if constexpr (Fam == FitqCodeFamily::Q4)
            c = _mm256_add_epi8(c, _mm256_and_si256(_mm256_srli_epi16(b, 4), kNib));
    }
    return c;
}

template <uint8_t Code>
__attribute__((target("avx2"), always_inline))
inline __m256i combine_coarse_fine_avx2(__m256i c, __m256i fw) noexcept {
    constexpr FitqCodeParams p = fitq_code_params(Code);
    if constexpr (p.fine_bits == 0u) {
        return c;
    } else if constexpr (Code == kFitqCodeFq3) {
        // coarse_scale=1, fine_scale=8; fw in [0..1]
        return _mm256_add_epi8(c, _mm256_slli_epi16(fw, 3));
    } else if constexpr (Code == kFitqCodeFq3p5 || Code == kFitqCodeFq4 || Code == kFitqCodeFq4p5) {
        // coarse_scale=1, fine_scale=4; fw in [0..3]
        return _mm256_add_epi8(c, _mm256_slli_epi16(fw, 2));
    } else if constexpr (Code == kFitqCodeFq5) {
        // coarse_scale=4 (c <= 45 -> top 2 bits 0), fine_scale=7 (fw <= 7 -> top 5 bits 0)
        const __m256i c4 = _mm256_slli_epi16(c, 2);
        const __m256i f7 = _mm256_sub_epi8(_mm256_slli_epi16(fw, 3), fw);
        return _mm256_add_epi8(c4, f7);
    } else {
        // fq5p5, fq6: coarse_scale=3 (c <= 60 -> top 2 bits 0), fine_scale=4 (fw <= 15 -> top 4 bits 0)
        const __m256i c3 = _mm256_add_epi8(_mm256_slli_epi16(c, 1), c);
        return _mm256_add_epi8(c3, _mm256_slli_epi16(fw, 2));
    }
}

// ---- Fine unpackers for pair of rows (r, r+1) in lo128 and (r+8, r+9) in hi128 ----

template <uint8_t Code>
__attribute__((target("avx2"), always_inline))
inline void load_fine_pair_avx2(const uint8_t * __restrict__ fine, int r, __m256i & fw0, __m256i & fw1) noexcept {
    constexpr FitqCodeParams p = fitq_code_params(Code);
    if constexpr (p.fine_bits == 0u) {
        (void)fine; (void)r;
        fw0 = _mm256_setzero_si256();
        fw1 = _mm256_setzero_si256();
    } else if constexpr (p.fine_bits == 1u) {
        // fq3: 32 B = 8 U32s, 1 U32 per 2 rows.
        const int idx = r >> 1;
        const __m128i lo = _mm_set1_epi32(int(load_le32_u(fine + size_t(idx) * 4u)));
        const __m128i hi = _mm_set1_epi32(int(load_le32_u(fine + size_t(idx + 4) * 4u)));
        const __m256i w = _mm256_set_m128i(hi, lo);
        const __m256i m1 = _mm256_set1_epi32(0x01010101);
        const __m256i sh0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(kFine1ShTbl[0]));
        const __m256i sh1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(kFine1ShTbl[1]));
        fw0 = _mm256_and_si256(_mm256_srlv_epi32(w, sh0), m1);
        fw1 = _mm256_and_si256(_mm256_srlv_epi32(w, sh1), m1);
    } else if constexpr (p.fine_bits == 2u) {
        // fq3p5, fq4, fq4p5: 64 B = 16 U32s, 1 U32 per row.
        const __m256i sh = _mm256_load_si256(reinterpret_cast<const __m256i *>(kFine2ShTbl));
        const __m256i m3 = _mm256_set1_epi32(0x03030303);
        const __m256i w0 = _mm256_set_m128i(_mm_set1_epi32(int(load_le32_u(fine + size_t(r + 8) * 4u))),
                                            _mm_set1_epi32(int(load_le32_u(fine + size_t(r) * 4u))));
        const __m256i w1 = _mm256_set_m128i(_mm_set1_epi32(int(load_le32_u(fine + size_t(r + 9) * 4u))),
                                            _mm_set1_epi32(int(load_le32_u(fine + size_t(r + 1) * 4u))));
        fw0 = _mm256_and_si256(_mm256_srlv_epi32(w0, sh), m3);
        fw1 = _mm256_and_si256(_mm256_srlv_epi32(w1, sh), m3);
    } else if constexpr (p.fine_bits == 3u) {
        // fq5: 96 B = 24 U32s, 3 U32s per 2 rows. Avoid 4B over-read at grp_hi == 21 (r == 6).
        const int g_lo = 3 * (r >> 1);
        const int g_hi = g_lo + 12;
        const __m128i vlo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(fine + size_t(g_lo) * 4u));
        const __m128i vhi = (g_hi == 21)
            ? _mm_srli_si128(_mm_loadu_si128(reinterpret_cast<const __m128i *>(fine + 80u)), 4)
            : _mm_loadu_si128(reinterpret_cast<const __m128i *>(fine + size_t(g_hi) * 4u));
        const __m256i W = _mm256_set_m128i(vhi, vlo);
        const __m256i m7 = _mm256_set1_epi32(0x07070707);
        const __m256i sh0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(kFine3Sh0Tbl));
        fw0 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_shuffle_epi32(W, 0x50), sh0), m7);
        const __m256i sh1a = _mm256_load_si256(reinterpret_cast<const __m256i *>(kFine3Sh1ATbl));
        const __m256i sh1b = _mm256_load_si256(reinterpret_cast<const __m256i *>(kFine3Sh1BTbl));
        const __m256i ma = _mm256_load_si256(reinterpret_cast<const __m256i *>(kFine3MaskATbl));
        const __m256i mb = _mm256_load_si256(reinterpret_cast<const __m256i *>(kFine3MaskBTbl));
        const __m256i pa = _mm256_and_si256(_mm256_srlv_epi32(_mm256_shuffle_epi32(W, 0x4A), sh1a), ma);
        const __m256i pb = _mm256_and_si256(_mm256_srlv_epi32(_mm256_shuffle_epi32(W, 0x90), sh1b), mb);
        fw1 = _mm256_or_si256(pa, pb);
    } else {
        // fq5p5, fq6: 128 B = 32 U32s, 2 U32s (8 B) per row.
        const __m256i sh = _mm256_load_si256(reinterpret_cast<const __m256i *>(kFine4ShTbl));
        const __m256i mf = _mm256_set1_epi32(0x0f0f0f0f);
        const __m256i w0 = _mm256_set_m128i(
            _mm_loadl_epi64(reinterpret_cast<const __m128i *>(fine + size_t(r + 8) * 8u)),
            _mm_loadl_epi64(reinterpret_cast<const __m128i *>(fine + size_t(r) * 8u)));
        const __m256i w1 = _mm256_set_m128i(
            _mm_loadl_epi64(reinterpret_cast<const __m128i *>(fine + size_t(r + 9) * 8u)),
            _mm_loadl_epi64(reinterpret_cast<const __m128i *>(fine + size_t(r + 1) * 8u)));
        fw0 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_shuffle_epi32(w0, 0x50), sh), mf);
        fw1 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_shuffle_epi32(w1, 0x50), sh), mf);
    }
}

// ---- Coarse state extraction helpers ----

// Extract 4 x uint32 (in each 128b lane) for coarse_step = 8 (zero shifts).
template <int Half>
__attribute__((target("avx2"), always_inline))
inline __m256i extract_st_step8_avx2(__m256i G) noexcept {
    const __m256i perm = _mm256_load_si256(reinterpret_cast<const __m256i *>(kStep8PermTbl[Half]));
    return _mm256_shuffle_epi8(G, perm);
}

// Extract 4 x uint32 (in each 128b lane) for coarse_step = 10, phase Sig in {0, 1}.
template <int Sig, int Half>
__attribute__((target("avx2"), always_inline))
inline __m256i extract_st_step10_avx2(__m256i G) noexcept {
    const __m256i plo = _mm256_load_si256(reinterpret_cast<const __m256i *>(kStep10PermLo[Sig][Half]));
    const __m256i phi = _mm256_load_si256(reinterpret_cast<const __m256i *>(kStep10PermHi[Sig][Half]));
    const __m256i lsh = _mm256_load_si256(reinterpret_cast<const __m256i *>(kStep10LshTbl));
    const __m256i rsh = _mm256_load_si256(reinterpret_cast<const __m256i *>(kStep10RshTbl));
    return _mm256_or_si256(_mm256_sllv_epi32(_mm256_shuffle_epi8(G, plo), lsh),
                           _mm256_srlv_epi32(_mm256_shuffle_epi8(G, phi), rsh));
}

// Extract 4 x uint32 (in each 128b lane) for coarse_step = 12.
template <int Half>
__attribute__((target("avx2"), always_inline))
inline __m256i extract_st_step12_avx2(__m256i G) noexcept {
    const __m256i plo = _mm256_load_si256(reinterpret_cast<const __m256i *>(kStep12PermLo[Half]));
    const __m256i phi = _mm256_load_si256(reinterpret_cast<const __m256i *>(kStep12PermHi[Half]));
    const __m256i lsh = _mm256_load_si256(reinterpret_cast<const __m256i *>(kStep12LshTbl));
    return _mm256_or_si256(_mm256_sllv_epi32(_mm256_shuffle_epi8(G, plo), lsh),
                           _mm256_srli_epi32(_mm256_shuffle_epi8(G, phi), 4));
}

// Extract 4 x uint32 (in each 128b lane) for coarse_step = 7, phase Sig in {0..3}.
template <int Sig, int Half>
__attribute__((target("avx2"), always_inline))
inline __m256i extract_st_step7_avx2(__m256i G) noexcept {
    const __m256i plo = _mm256_load_si256(reinterpret_cast<const __m256i *>(kStep7PermLo[Sig][Half]));
    const __m256i phi = _mm256_load_si256(reinterpret_cast<const __m256i *>(kStep7PermHi[Sig][Half]));
    const __m256i lsh = _mm256_load_si256(reinterpret_cast<const __m256i *>(kStep7LshTbl[Half]));
    const __m256i rsh = _mm256_load_si256(reinterpret_cast<const __m256i *>(kStep7RshTbl[Half]));
    return _mm256_or_si256(_mm256_sllv_epi32(_mm256_shuffle_epi8(G, plo), lsh),
                           _mm256_srlv_epi32(_mm256_shuffle_epi8(G, phi), rsh));
}

// ---- Specialized tile_dot_code_avx2<Code, M, FirstKt> for all 15 FITQ 2.0 codes ----

// 1) fq3p5 (code=3): dedicated pre-unpacked 4-row fine path (existing fast kernel).
__attribute__((target("avx2"), always_inline))
inline void unpack_fq3p5_fine4_avx2(__m256i F, __m256i (&fw)[4]) noexcept {
    const __m256i kMaskC = _mm256_set1_epi32(0x0c0c0c0c);
    const __m256i f0 = _mm256_and_si256(_mm256_slli_epi16(F, 2), kMaskC);
    const __m256i f1 = _mm256_and_si256(F, kMaskC);
    const __m256i f2 = _mm256_and_si256(_mm256_srli_epi16(F, 2), kMaskC);
    const __m256i f3 = _mm256_and_si256(_mm256_srli_epi16(F, 4), kMaskC);
    const __m256i t0 = _mm256_unpacklo_epi32(f0, f1);
    const __m256i t1 = _mm256_unpackhi_epi32(f0, f1);
    const __m256i t2 = _mm256_unpacklo_epi32(f2, f3);
    const __m256i t3 = _mm256_unpackhi_epi32(f2, f3);
    fw[0] = _mm256_unpacklo_epi64(t0, t2);
    fw[1] = _mm256_unpackhi_epi64(t0, t2);
    fw[2] = _mm256_unpacklo_epi64(t1, t3);
    fw[3] = _mm256_unpackhi_epi64(t1, t3);
}

template <int K>
__attribute__((target("avx2"), always_inline))
inline __m256i decode_step6_state_avx2(__m256i G, __m256i kLsh) noexcept {
    const __m256i perm = _mm256_load_si256(reinterpret_cast<const __m256i *>(kStep6PermTbl[K]));
    return _mm256_srli_epi32(_mm256_sllv_epi32(_mm256_shuffle_epi8(G, perm), kLsh), 8);
}

template <int M, bool FirstKt>
__attribute__((target("avx2"), always_inline))
inline void fq3p5_group_dot_avx2(__m256i G, __m256i F, const __m256i * __restrict__ qx,
                                 int32_t * __restrict__ dot_base, size_t dot_stride, int r_off) noexcept {
    const __m256i kOnes16 = _mm256_set1_epi16(1);
    const __m256i kLsh = _mm256_load_si256(reinterpret_cast<const __m256i *>(kStep6LshTbl));
    const __m256i kNib = _mm256_set1_epi32(0x0f0f0f0f);
    __m256i fw[4];
    unpack_fq3p5_fine4_avx2(F, fw);
    __m256i s01[M];
    {
        const __m256i w0 = _mm256_add_epi8(eval_coarse_v4_avx2<FitqCodeFamily::Q2>(decode_step6_state_avx2<0>(G, kLsh), kNib), fw[0]);
        const __m256i w1 = _mm256_add_epi8(eval_coarse_v4_avx2<FitqCodeFamily::Q2>(decode_step6_state_avx2<1>(G, kLsh), kNib), fw[1]);
        for (int t = 0; t < M; ++t) s01[t] = pair_dot_small_avx2(w0, w1, qx[t], kOnes16);
    }
    {
        const __m256i w2 = _mm256_add_epi8(eval_coarse_v4_avx2<FitqCodeFamily::Q2>(decode_step6_state_avx2<2>(G, kLsh), kNib), fw[2]);
        const __m256i w3 = _mm256_add_epi8(eval_coarse_v4_avx2<FitqCodeFamily::Q2>(decode_step6_state_avx2<3>(G, kLsh), kNib), fw[3]);
        finish_4pairs_avx2<M, FirstKt, false>(s01, w2, w3, qx, dot_base, dot_stride, r_off);
    }
}

template <int M, bool FirstKt>
__attribute__((target("avx2"), always_inline))
inline void tile_dot_fq3p5_avx2(const uint8_t * __restrict__ tile, const __m256i * __restrict__ qx,
                                int32_t * __restrict__ dot_base, size_t dot_stride) noexcept {
    const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile));
    const __m128i g2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 20));
    const __m128i g3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 32));
    const __m128i g0 = _mm_alignr_epi8(q0, g3, 12);
    const __m128i f0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 48));
    const __m128i f2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 80));
    fq3p5_group_dot_avx2<M, FirstKt>(_mm256_set_m128i(g2, g0), _mm256_set_m128i(f2, f0), qx, dot_base, dot_stride, 0);

    const __m128i g1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 8));
    const __m128i g3b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 32));
    const __m128i f1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 64));
    const __m128i f3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 96));
    fq3p5_group_dot_avx2<M, FirstKt>(_mm256_set_m128i(g3b, g1), _mm256_set_m128i(f3, f1), qx, dot_base, dot_stride, 4);
}

// 2) fq5p5 (code=19): coarse_step=6 (48 B) + Q3 + fine_bits=4 (128 B).
template <int M, bool FirstKt>
__attribute__((target("avx2"), always_inline))
inline void fq5p5_group_dot_avx2(__m256i G, const uint8_t * __restrict__ fine, const __m256i * __restrict__ qx,
                                 int32_t * __restrict__ dot_base, size_t dot_stride, int r_off) noexcept {
    const __m256i kOnes16 = _mm256_set1_epi16(1);
    const __m256i kLow7 = _mm256_set1_epi8(0x7f);
    const __m256i kLsh = _mm256_load_si256(reinterpret_cast<const __m256i *>(kStep6LshTbl));
    const __m256i kNib = _mm256_set1_epi32(0x0f0f0f0f);
    __m256i s01[M];
    {
        __m256i fw0, fw1;
        load_fine_pair_avx2<kFitqCodeFq5p5>(fine, r_off, fw0, fw1);
        const __m256i w0 = combine_coarse_fine_avx2<kFitqCodeFq5p5>(
            eval_coarse_v4_avx2<FitqCodeFamily::Q3>(decode_step6_state_avx2<0>(G, kLsh), kNib), fw0);
        const __m256i w1 = combine_coarse_fine_avx2<kFitqCodeFq5p5>(
            eval_coarse_v4_avx2<FitqCodeFamily::Q3>(decode_step6_state_avx2<1>(G, kLsh), kNib), fw1);
        for (int t = 0; t < M; ++t) s01[t] = pair_dot_u8_avx2(w0, w1, qx[t], kLow7, kOnes16);
    }
    {
        __m256i fw2, fw3;
        load_fine_pair_avx2<kFitqCodeFq5p5>(fine, r_off + 2, fw2, fw3);
        const __m256i w2 = combine_coarse_fine_avx2<kFitqCodeFq5p5>(
            eval_coarse_v4_avx2<FitqCodeFamily::Q3>(decode_step6_state_avx2<2>(G, kLsh), kNib), fw2);
        const __m256i w3 = combine_coarse_fine_avx2<kFitqCodeFq5p5>(
            eval_coarse_v4_avx2<FitqCodeFamily::Q3>(decode_step6_state_avx2<3>(G, kLsh), kNib), fw3);
        finish_4pairs_avx2<M, FirstKt, true>(s01, w2, w3, qx, dot_base, dot_stride, r_off);
    }
}

template <int M, bool FirstKt>
__attribute__((target("avx2"), always_inline))
inline void tile_dot_fq5p5_avx2(const uint8_t * __restrict__ tile, const __m256i * __restrict__ qx,
                                int32_t * __restrict__ dot_base, size_t dot_stride) noexcept {
    const uint8_t * fine = tile + 48u;
    const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile));
    const __m128i g2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 20));
    const __m128i g3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 32));
    fq5p5_group_dot_avx2<M, FirstKt>(_mm256_set_m128i(g2, _mm_alignr_epi8(q0, g3, 12)), fine, qx, dot_base, dot_stride, 0);

    const __m128i g1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 8));
    const __m128i g3b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 32));
    fq5p5_group_dot_avx2<M, FirstKt>(_mm256_set_m128i(g3b, g1), fine, qx, dot_base, dot_stride, 4);
}

// 3) V=4, coarse_step=8 (64 B): fq2, fq3, fq4, fq5, fq6.
template <uint8_t Code>
__attribute__((target("avx2"), always_inline))
inline void decode_v4_step8_pair_avx2(__m256i G, const uint8_t * __restrict__ fine, int r,
                                      __m256i kNib, __m256i & w0, __m256i & w1) noexcept {
    constexpr FitqCodeParams p = fitq_code_params(Code);
    __m256i fw0, fw1;
    load_fine_pair_avx2<Code>(fine, r, fw0, fw1);
    w0 = combine_coarse_fine_avx2<Code>(eval_coarse_v4_avx2<p.family>(extract_st_step8_avx2<0>(G), kNib), fw0);
    w1 = combine_coarse_fine_avx2<Code>(eval_coarse_v4_avx2<p.family>(extract_st_step8_avx2<1>(G), kNib), fw1);
}

template <uint8_t Code, int M, bool FirstKt>
__attribute__((target("avx2"), always_inline))
inline void tile_dot_v4_step8_avx2(const uint8_t * __restrict__ tile, const __m256i * __restrict__ qx,
                                   int32_t * __restrict__ dot_base, size_t dot_stride) noexcept {
    constexpr bool kHigh = fitq_v2_xor_sign(Code);
    const __m256i kOnes16 = _mm256_set1_epi16(1);
    const __m256i kLow7 = _mm256_set1_epi8(0x7f);
    const __m256i kNib = _mm256_set1_epi32(0x0f0f0f0f);
    const uint8_t * fine = tile + 64u;

    // Group 0: rows 0..3 (lo128) and 8..11 (hi128); w_starts = [15,1] / [7,9]
    {
        __m256i s01[M];
        {
            const __m128i c0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile));
            const __m128i c3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 48));
            const __m128i lo = _mm_alignr_epi8(c0, c3, 12);  // [cw[15], cw[0..2]]
            const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 28));
            __m256i w0, w1;
            decode_v4_step8_pair_avx2<Code>(_mm256_set_m128i(hi, lo), fine, 0, kNib, w0, w1);
            for (int t = 0; t < M; ++t)
                s01[t] = kHigh ? pair_dot_u8_avx2(w0, w1, qx[t], kLow7, kOnes16)
                               : pair_dot_small_avx2(w0, w1, qx[t], kOnes16);
        }
        {
            const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 4));
            const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 36));
            __m256i w2, w3;
            decode_v4_step8_pair_avx2<Code>(_mm256_set_m128i(hi, lo), fine, 2, kNib, w2, w3);
            finish_4pairs_avx2<M, FirstKt, kHigh>(s01, w2, w3, qx, dot_base, dot_stride, 0);
        }
    }
    // Group 1: rows 4..7 (lo128) and 12..15 (hi128); w_starts = [3,5] / [11,13]
    {
        __m256i s01[M];
        {
            const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 12));
            const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 44));
            __m256i w0, w1;
            decode_v4_step8_pair_avx2<Code>(_mm256_set_m128i(hi, lo), fine, 4, kNib, w0, w1);
            for (int t = 0; t < M; ++t)
                s01[t] = kHigh ? pair_dot_u8_avx2(w0, w1, qx[t], kLow7, kOnes16)
                               : pair_dot_small_avx2(w0, w1, qx[t], kOnes16);
        }
        {
            const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 20));
            const __m128i hi = _mm_srli_si128(_mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 48)), 4);
            __m256i w2, w3;
            decode_v4_step8_pair_avx2<Code>(_mm256_set_m128i(hi, lo), fine, 6, kNib, w2, w3);
            finish_4pairs_avx2<M, FirstKt, kHigh>(s01, w2, w3, qx, dot_base, dot_stride, 4);
        }
    }
}

// 4) V=4, coarse_step=10 (80 B): fq2p5, fq4p5.
template <uint8_t Code, int Sig>
__attribute__((target("avx2"), always_inline))
inline void decode_v4_step10_pair_avx2(__m256i G, const uint8_t * __restrict__ fine, int r,
                                       __m256i kNib, __m256i & w0, __m256i & w1) noexcept {
    constexpr FitqCodeParams p = fitq_code_params(Code);
    __m256i fw0, fw1;
    load_fine_pair_avx2<Code>(fine, r, fw0, fw1);
    w0 = combine_coarse_fine_avx2<Code>(eval_coarse_v4_avx2<p.family>(extract_st_step10_avx2<Sig, 0>(G), kNib), fw0);
    w1 = combine_coarse_fine_avx2<Code>(eval_coarse_v4_avx2<p.family>(extract_st_step10_avx2<Sig, 1>(G), kNib), fw1);
}

template <uint8_t Code, int M, bool FirstKt>
__attribute__((target("avx2"), always_inline))
inline void tile_dot_v4_step10_avx2(const uint8_t * __restrict__ tile, const __m256i * __restrict__ qx,
                                    int32_t * __restrict__ dot_base, size_t dot_stride) noexcept {
    const __m256i kOnes16 = _mm256_set1_epi16(1);
    const __m256i kNib = _mm256_set1_epi32(0x0f0f0f0f);
    const uint8_t * fine = tile + 80u;

    // Group 0: rows 0..3 (lo128) and 8..11 (hi128); w_starts = [19,1] / [9,11]
    {
        __m256i s01[M];
        {
            const __m128i c0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile));
            const __m128i c4 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 64));
            const __m128i lo = _mm_alignr_epi8(c0, c4, 12);  // [cw[19], cw[0..2]]
            const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 36));
            __m256i w0, w1;
            decode_v4_step10_pair_avx2<Code, 0>(_mm256_set_m128i(hi, lo), fine, 0, kNib, w0, w1);
            for (int t = 0; t < M; ++t) s01[t] = pair_dot_small_avx2(w0, w1, qx[t], kOnes16);
        }
        {
            const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 4));
            const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 44));
            __m256i w2, w3;
            decode_v4_step10_pair_avx2<Code, 1>(_mm256_set_m128i(hi, lo), fine, 2, kNib, w2, w3);
            finish_4pairs_avx2<M, FirstKt, false>(s01, w2, w3, qx, dot_base, dot_stride, 0);
        }
    }
    // Group 1: rows 4..7 (lo128) and 12..15 (hi128); w_starts = [4,6] / [14,16]
    {
        __m256i s01[M];
        {
            const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 16));
            const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 56));
            __m256i w0, w1;
            decode_v4_step10_pair_avx2<Code, 0>(_mm256_set_m128i(hi, lo), fine, 4, kNib, w0, w1);
            for (int t = 0; t < M; ++t) s01[t] = pair_dot_small_avx2(w0, w1, qx[t], kOnes16);
        }
        {
            const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 24));
            const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 64));
            __m256i w2, w3;
            decode_v4_step10_pair_avx2<Code, 1>(_mm256_set_m128i(hi, lo), fine, 6, kNib, w2, w3);
            finish_4pairs_avx2<M, FirstKt, false>(s01, w2, w3, qx, dot_base, dot_stride, 4);
        }
    }
}

// 5) V=4, coarse_step=7 (56 B): fq1p75.
template <int Sig>
__attribute__((target("avx2"), always_inline))
inline void decode_fq1p75_pair_avx2(__m256i G, __m256i kNib, __m256i & w0, __m256i & w1) noexcept {
    w0 = eval_coarse_v4_avx2<FitqCodeFamily::Q2>(extract_st_step7_avx2<Sig, 0>(G), kNib);
    w1 = eval_coarse_v4_avx2<FitqCodeFamily::Q2>(extract_st_step7_avx2<Sig, 1>(G), kNib);
}

template <int M, bool FirstKt>
__attribute__((target("avx2"), always_inline))
inline void tile_dot_fq1p75_avx2(const uint8_t * __restrict__ tile, const __m256i * __restrict__ qx,
                                 int32_t * __restrict__ dot_base, size_t dot_stride) noexcept {
    const __m256i kOnes16 = _mm256_set1_epi16(1);
    const __m256i kNib = _mm256_set1_epi32(0x0f0f0f0f);
    // Group 0: w_starts = [13,0] / [6,7]
    {
        __m256i s01[M];
        {
            const __m128i c0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile));
            const __m128i c3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 40));
            const __m128i lo = _mm_alignr_epi8(c0, c3, 12);  // [cw[13], cw[0..2]]
            const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 24));
            __m256i w0, w1;
            decode_fq1p75_pair_avx2<0>(_mm256_set_m128i(hi, lo), kNib, w0, w1);
            for (int t = 0; t < M; ++t) s01[t] = pair_dot_small_avx2(w0, w1, qx[t], kOnes16);
        }
        {
            const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile));
            const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 28));
            __m256i w2, w3;
            decode_fq1p75_pair_avx2<1>(_mm256_set_m128i(hi, lo), kNib, w2, w3);
            finish_4pairs_avx2<M, FirstKt, false>(s01, w2, w3, qx, dot_base, dot_stride, 0);
        }
    }
    // Group 1: w_starts = [2,4] / [9,11]
    {
        __m256i s01[M];
        {
            const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 8));
            const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 36));
            __m256i w0, w1;
            decode_fq1p75_pair_avx2<2>(_mm256_set_m128i(hi, lo), kNib, w0, w1);
            for (int t = 0; t < M; ++t) s01[t] = pair_dot_small_avx2(w0, w1, qx[t], kOnes16);
        }
        {
            const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 16));
            const __m128i hi = _mm_srli_si128(_mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 40)), 4);
            __m256i w2, w3;
            decode_fq1p75_pair_avx2<3>(_mm256_set_m128i(hi, lo), kNib, w2, w3);
            finish_4pairs_avx2<M, FirstKt, false>(s01, w2, w3, qx, dot_base, dot_stride, 4);
        }
    }
}

// 6) V=8 (ns=32, 2 steps per row -> 4 steps = 2 rows in each 128b lane): fq1, fq1p25, fq1p5.
template <FitqCodeFamily Fam>
__attribute__((target("avx2"), always_inline))
inline void eval_v8_pair_avx2(__m256i st, __m256i kNib, __m256i & w0, __m256i & w1) noexcept {
    const __m256i kLo = _mm256_load_si256(reinterpret_cast<const __m256i *>(kSplitLoTbl));
    const __m256i a = _mm256_mullo_epi32(st, kLo);
    __m256i q0, q1;
    if constexpr (Fam == FitqCodeFamily::U4V8) {
        q0 = _mm256_and_si256(a, kNib);
        q1 = _mm256_and_si256(_mm256_srli_epi16(a, 4), kNib);
    } else {
        const __m256i kHi = _mm256_load_si256(reinterpret_cast<const __m256i *>(kSplitHiTbl));
        const __m256i b = _mm256_mullo_epi32(st, kHi);
        q0 = _mm256_add_epi8(_mm256_and_si256(a, kNib), _mm256_and_si256(_mm256_srli_epi16(a, 4), kNib));
        q1 = _mm256_add_epi8(_mm256_and_si256(b, kNib), _mm256_and_si256(_mm256_srli_epi16(b, 4), kNib));
    }
    w0 = _mm256_unpacklo_epi32(q0, q1);  // row 2p in lo128, row 2p+8 in hi128
    w1 = _mm256_unpackhi_epi32(q0, q1);  // row 2p+1 in lo128, row 2p+9 in hi128
}

template <int M, bool FirstKt>
__attribute__((target("avx2"), always_inline))
inline void tile_dot_fq1_avx2(const uint8_t * __restrict__ tile, const __m256i * __restrict__ qx,
                              int32_t * __restrict__ dot_base, size_t dot_stride) noexcept {
    const __m256i kNib = _mm256_set1_epi32(0x0f0f0f0f);
    const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile));
    const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 16));
    // Group 0: w_starts = [7, 3]
    {
        const __m128i lo = _mm_alignr_epi8(b0, b1, 12);
        const __m128i hi = _mm_alignr_epi8(b1, b0, 12);
        const __m256i G = _mm256_set_m128i(hi, lo);
        __m256i w0, w1, w2, w3;
        eval_v8_pair_avx2<FitqCodeFamily::U4V8>(extract_st_step8_avx2<0>(G), kNib, w0, w1);
        eval_v8_pair_avx2<FitqCodeFamily::U4V8>(extract_st_step8_avx2<1>(G), kNib, w2, w3);
        accum_4pairs_avx2<M, FirstKt, false>(w0, w1, w2, w3, qx, dot_base, dot_stride, 0);
    }
    // Group 1: w_starts = [1, 5]
    {
        const __m128i lo = _mm_srli_si128(b0, 4);
        const __m128i hi = _mm_srli_si128(b1, 4);
        const __m256i G = _mm256_set_m128i(hi, lo);
        __m256i w0, w1, w2, w3;
        eval_v8_pair_avx2<FitqCodeFamily::U4V8>(extract_st_step8_avx2<0>(G), kNib, w0, w1);
        eval_v8_pair_avx2<FitqCodeFamily::U4V8>(extract_st_step8_avx2<1>(G), kNib, w2, w3);
        accum_4pairs_avx2<M, FirstKt, false>(w0, w1, w2, w3, qx, dot_base, dot_stride, 4);
    }
}

template <int M, bool FirstKt>
__attribute__((target("avx2"), always_inline))
inline void tile_dot_fq1p25_avx2(const uint8_t * __restrict__ tile, const __m256i * __restrict__ qx,
                                 int32_t * __restrict__ dot_base, size_t dot_stride) noexcept {
    const __m256i kNib = _mm256_set1_epi32(0x0f0f0f0f);
    // 40 B total: group 0 (sig 0) w_starts = [9, 4]; group 1 (sig 1) w_starts = [1, 6].
    {
        const __m128i c0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile));
        const __m128i c2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 24));
        const __m128i lo = _mm_alignr_epi8(c0, c2, 12);  // [cw[9], cw[0..2]]
        const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 16));
        const __m256i G = _mm256_set_m128i(hi, lo);
        __m256i w0, w1, w2, w3;
        eval_v8_pair_avx2<FitqCodeFamily::Q2>(extract_st_step10_avx2<0, 0>(G), kNib, w0, w1);
        eval_v8_pair_avx2<FitqCodeFamily::Q2>(extract_st_step10_avx2<0, 1>(G), kNib, w2, w3);
        accum_4pairs_avx2<M, FirstKt, false>(w0, w1, w2, w3, qx, dot_base, dot_stride, 0);
    }
    {
        const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 4));
        const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 24));
        const __m256i G = _mm256_set_m128i(hi, lo);
        __m256i w0, w1, w2, w3;
        eval_v8_pair_avx2<FitqCodeFamily::Q2>(extract_st_step10_avx2<1, 0>(G), kNib, w0, w1);
        eval_v8_pair_avx2<FitqCodeFamily::Q2>(extract_st_step10_avx2<1, 1>(G), kNib, w2, w3);
        accum_4pairs_avx2<M, FirstKt, false>(w0, w1, w2, w3, qx, dot_base, dot_stride, 4);
    }
}

template <int M, bool FirstKt>
__attribute__((target("avx2"), always_inline))
inline void tile_dot_fq1p5_avx2(const uint8_t * __restrict__ tile, const __m256i * __restrict__ qx,
                                int32_t * __restrict__ dot_base, size_t dot_stride) noexcept {
    const __m256i kNib = _mm256_set1_epi32(0x0f0f0f0f);
    // 48 B total: group 0 w_starts = [11, 5]; group 1 w_starts = [2, 8].
    {
        const __m128i c0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile));
        const __m128i c2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 32));
        const __m128i lo = _mm_alignr_epi8(c0, c2, 12);  // [cw[11], cw[0..2]]
        const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 20));
        const __m256i G = _mm256_set_m128i(hi, lo);
        __m256i w0, w1, w2, w3;
        eval_v8_pair_avx2<FitqCodeFamily::Q2>(extract_st_step12_avx2<0>(G), kNib, w0, w1);
        eval_v8_pair_avx2<FitqCodeFamily::Q2>(extract_st_step12_avx2<1>(G), kNib, w2, w3);
        accum_4pairs_avx2<M, FirstKt, false>(w0, w1, w2, w3, qx, dot_base, dot_stride, 0);
    }
    {
        const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 8));
        const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 32));
        const __m256i G = _mm256_set_m128i(hi, lo);
        __m256i w0, w1, w2, w3;
        eval_v8_pair_avx2<FitqCodeFamily::Q2>(extract_st_step12_avx2<0>(G), kNib, w0, w1);
        eval_v8_pair_avx2<FitqCodeFamily::Q2>(extract_st_step12_avx2<1>(G), kNib, w2, w3);
        accum_4pairs_avx2<M, FirstKt, false>(w0, w1, w2, w3, qx, dot_base, dot_stride, 4);
    }
}

// 7) V=16 (ns=16, 1 step per row -> 4 steps = 4 rows in each 128b lane): fq0p5, fq0p75.
template <bool Ternary>
__attribute__((target("avx2"), always_inline))
inline void eval_v16_quad_avx2(__m256i st, __m256i & w0, __m256i & w1, __m256i & w2, __m256i & w3) noexcept {
    const __m256i kLo = _mm256_load_si256(reinterpret_cast<const __m256i *>(kSplitLoTbl));
    __m256i x = _mm256_mullo_epi32(st, kLo);
    if constexpr (Ternary) {
        const __m256i k55 = _mm256_set1_epi32(0x55555555);
        x = _mm256_sub_epi32(x, _mm256_and_si256(_mm256_srli_epi32(x, 1), k55));
    }
    const __m256i k03 = _mm256_set1_epi32(0x03030303);
    const __m256i q0 = _mm256_and_si256(x, k03);
    const __m256i q1 = _mm256_and_si256(_mm256_srli_epi16(x, 2), k03);
    const __m256i q2 = _mm256_and_si256(_mm256_srli_epi16(x, 4), k03);
    const __m256i q3 = _mm256_and_si256(_mm256_srli_epi16(x, 6), k03);
    const __m256i t0 = _mm256_unpacklo_epi32(q0, q1);
    const __m256i t1 = _mm256_unpackhi_epi32(q0, q1);
    const __m256i t2 = _mm256_unpacklo_epi32(q2, q3);
    const __m256i t3 = _mm256_unpackhi_epi32(q2, q3);
    w0 = _mm256_unpacklo_epi64(t0, t2);
    w1 = _mm256_unpackhi_epi64(t0, t2);
    w2 = _mm256_unpacklo_epi64(t1, t3);
    w3 = _mm256_unpackhi_epi64(t1, t3);
}

template <int M, bool FirstKt>
__attribute__((target("avx2"), always_inline))
inline void tile_dot_fq0p5_avx2(const uint8_t * __restrict__ tile, const __m256i * __restrict__ qx,
                                int32_t * __restrict__ dot_base, size_t dot_stride) noexcept {
    // 16 B total: single XMM load; w_starts = [3, 1].
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile));
    const __m128i lo = _mm_alignr_epi8(b, b, 12);  // [cw[3], cw[0..2]]
    const __m128i hi = _mm_alignr_epi8(b, b, 4);   // [cw[1..3], cw[0]]
    const __m256i G = _mm256_set_m128i(hi, lo);
    {
        __m256i w0, w1, w2, w3;
        eval_v16_quad_avx2<false>(extract_st_step8_avx2<0>(G), w0, w1, w2, w3);
        accum_4pairs_avx2<M, FirstKt, false>(w0, w1, w2, w3, qx, dot_base, dot_stride, 0);
    }
    {
        __m256i w0, w1, w2, w3;
        eval_v16_quad_avx2<false>(extract_st_step8_avx2<1>(G), w0, w1, w2, w3);
        accum_4pairs_avx2<M, FirstKt, false>(w0, w1, w2, w3, qx, dot_base, dot_stride, 4);
    }
}

template <int M, bool FirstKt>
__attribute__((target("avx2"), always_inline))
inline void tile_dot_fq0p75_avx2(const uint8_t * __restrict__ tile, const __m256i * __restrict__ qx,
                                 int32_t * __restrict__ dot_base, size_t dot_stride) noexcept {
    // 24 B total: two 16B loads [0..15] and [8..23]; w_starts = [5, 2].
    const __m128i a16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile));
    const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 8));
    const __m128i lo = _mm_alignr_epi8(a16, b16, 12);  // [cw[5], cw[0..2]]
    const __m128i hi = b16;                             // [cw[2..5]]
    const __m256i G = _mm256_set_m128i(hi, lo);
    {
        __m256i w0, w1, w2, w3;
        eval_v16_quad_avx2<true>(extract_st_step12_avx2<0>(G), w0, w1, w2, w3);
        accum_4pairs_avx2<M, FirstKt, false>(w0, w1, w2, w3, qx, dot_base, dot_stride, 0);
    }
    {
        __m256i w0, w1, w2, w3;
        eval_v16_quad_avx2<true>(extract_st_step12_avx2<1>(G), w0, w1, w2, w3);
        accum_4pairs_avx2<M, FirstKt, false>(w0, w1, w2, w3, qx, dot_base, dot_stride, 4);
    }
}

// Unified compile-time dispatch for all 15 FITQ 2.0 packed codes.
template <uint8_t Code, int M, bool FirstKt>
__attribute__((target("avx2"), always_inline))
inline void tile_dot_code_avx2(const uint8_t * __restrict__ tile, const __m256i * __restrict__ qx,
                               int32_t * __restrict__ dot_base, size_t dot_stride) noexcept {
    if constexpr (Code == kFitqCodeFq0p5)       tile_dot_fq0p5_avx2<M, FirstKt>(tile, qx, dot_base, dot_stride);
    else if constexpr (Code == kFitqCodeFq0p75) tile_dot_fq0p75_avx2<M, FirstKt>(tile, qx, dot_base, dot_stride);
    else if constexpr (Code == kFitqCodeFq1)    tile_dot_fq1_avx2<M, FirstKt>(tile, qx, dot_base, dot_stride);
    else if constexpr (Code == kFitqCodeFq1p25) tile_dot_fq1p25_avx2<M, FirstKt>(tile, qx, dot_base, dot_stride);
    else if constexpr (Code == kFitqCodeFq1p5)  tile_dot_fq1p5_avx2<M, FirstKt>(tile, qx, dot_base, dot_stride);
    else if constexpr (Code == kFitqCodeFq1p75) tile_dot_fq1p75_avx2<M, FirstKt>(tile, qx, dot_base, dot_stride);
    else if constexpr (Code == kFitqCodeFq2)    tile_dot_v4_step8_avx2<kFitqCodeFq2, M, FirstKt>(tile, qx, dot_base, dot_stride);
    else if constexpr (Code == kFitqCodeFq2p5)  tile_dot_v4_step10_avx2<kFitqCodeFq2p5, M, FirstKt>(tile, qx, dot_base, dot_stride);
    else if constexpr (Code == kFitqCodeFq3)    tile_dot_v4_step8_avx2<kFitqCodeFq3, M, FirstKt>(tile, qx, dot_base, dot_stride);
    else if constexpr (Code == kFitqCodeFq3p5)  tile_dot_fq3p5_avx2<M, FirstKt>(tile, qx, dot_base, dot_stride);
    else if constexpr (Code == kFitqCodeFq4)    tile_dot_v4_step8_avx2<kFitqCodeFq4, M, FirstKt>(tile, qx, dot_base, dot_stride);
    else if constexpr (Code == kFitqCodeFq4p5)  tile_dot_v4_step10_avx2<kFitqCodeFq4p5, M, FirstKt>(tile, qx, dot_base, dot_stride);
    else if constexpr (Code == kFitqCodeFq5)    tile_dot_v4_step8_avx2<kFitqCodeFq5, M, FirstKt>(tile, qx, dot_base, dot_stride);
    else if constexpr (Code == kFitqCodeFq5p5)  tile_dot_fq5p5_avx2<M, FirstKt>(tile, qx, dot_base, dot_stride);
    else if constexpr (Code == kFitqCodeFq6)    tile_dot_v4_step8_avx2<kFitqCodeFq6, M, FirstKt>(tile, qx, dot_base, dot_stride);
}

}}}  // namespace tqllm::cpu::fitq2_avx2

#endif
