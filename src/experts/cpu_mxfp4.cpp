// Column-major sparse MXFP4 & fast AVX2+FMA split MXFP4 kernels (see cpu_kquant.hpp).
#include "cpu_kquant.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#if defined(__x86_64__)
#include <immintrin.h>
#define TQ_KQ_X86 1
#endif

namespace tqllm { namespace cpu {
namespace {

constexpr int8_t kMxfp4Codes[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

constexpr auto mxfp4_scales = [] {
    std::array<float, 256> values{};
    for (uint32_t e = 0; e < 256; ++e) {
        values[e] = e >= 2 ? std::bit_cast<float>((e - 1) << 23)
                           : (e == 1 ? std::bit_cast<float>(0x00400000u)
                                     : std::bit_cast<float>(0x00200000u));
    }
    return values;
}();

#ifdef TQ_KQ_X86
bool have_avx2() {
    static const bool v = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
    return v;
}
#endif

void mxfp4_raw_to_col_rows_scalar(const uint8_t * raw_slice, int total_rows, int cols, int r0, int r1,
                                  uint8_t * dst_w, uint8_t * dst_aux) {
    const int nb = cols >> 5;
    const size_t row_raw = size_t(nb) * 17u;
    const size_t col_stride = size_t(total_rows >> 1);
    for (int r = r0; r < r1; r += 32) {
        const int r_loc = r - r0;
        const size_t r_off = size_t(r >> 1);
        for (int fb = 0; fb < nb; ++fb) {
            uint8_t * a_dst = dst_aux + size_t(fb) * size_t(total_rows) + size_t(r);
            for (int i = 0; i < 32; ++i) {
                a_dst[i] = raw_slice[size_t(r_loc + i) * row_raw + size_t(fb) * 17u];
            }
            for (int i = 0; i < 16; ++i) {
                const uint8_t * pa = raw_slice + size_t(r_loc + i) * row_raw + size_t(fb) * 17u + 1u;
                const uint8_t * pb = raw_slice + size_t(r_loc + i + 16) * row_raw + size_t(fb) * 17u + 1u;
                for (int c = 0; c < 16; ++c) {
                    const uint8_t va = pa[c], vb = pb[c];
                    dst_w[size_t(fb * 32 + c) * col_stride + r_off + size_t(i)] =
                        uint8_t((va & 0x0Fu) | ((vb & 0x0Fu) << 4));
                    dst_w[size_t(fb * 32 + 16 + c) * col_stride + r_off + size_t(i)] =
                        uint8_t((va >> 4) | (vb & 0xF0u));
                }
            }
        }
    }
}

#ifdef TQ_KQ_X86
__attribute__((target("avx2")))
void mxfp4_raw_to_col_rows_avx2(const uint8_t * raw_slice, int total_rows, int cols, int r0, int r1,
                                uint8_t * dst_w, uint8_t * dst_aux) {
    const int nb = cols >> 5;
    const size_t row_raw = size_t(nb) * 17u;
    const size_t col_stride = size_t(total_rows >> 1);
    const bool stream_w = ((reinterpret_cast<uintptr_t>(dst_w) & 31u) == 0) && ((col_stride & 31u) == 0);
    const bool stream_a = ((reinterpret_cast<uintptr_t>(dst_aux) & 31u) == 0) && ((total_rows & 31) == 0);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i mf0 = _mm_set1_epi8(char(0xF0));
    alignas(64) uint8_t tile_w[32][64];  // 2 KiB in L1D: 32 cols x 64 B (128 rows = 1 full cache line/col)
    alignas(64) uint8_t tile_a[128];

    int rb = r0;
    // Fast path: 128-row tiles staged in L1 and flushed as full 64B non-temporal writes (zero RFOs, zero L3 pollution).
    for (; rb + 128 <= r1; rb += 128) {
        const size_t r_off = size_t(rb >> 1);
        for (int fb = 0; fb < nb; ++fb) {
            const int f0 = fb * 32;
            for (int sub = 0; sub < 4; ++sub) {
                const int r = rb + sub * 32;
                const int r_loc = r - r0;
                uint8_t * a_dst = tile_a + sub * 32;
                __m256i rvec[16];
                for (int i = 0; i < 16; ++i) {
                    const uint8_t * pa = raw_slice + size_t(r_loc + i) * row_raw + size_t(fb) * 17u;
                    const uint8_t * pb = raw_slice + size_t(r_loc + i + 16) * row_raw + size_t(fb) * 17u;
                    a_dst[i] = pa[0];
                    a_dst[i + 16] = pb[0];
                    const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i *>(pa + 1));
                    const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i *>(pb + 1));
                    const __m128i m_lo = _mm_or_si128(_mm_and_si128(va, m0f), _mm_slli_epi16(_mm_and_si128(vb, m0f), 4));
                    const __m128i m_hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(va, 4), m0f), _mm_and_si128(vb, mf0));
                    rvec[i] = _mm256_set_m128i(m_hi, m_lo);
                }
                __m256i t0[16], t1[16];
                for (int i = 0; i < 8; ++i) {
                    t0[2 * i] = _mm256_unpacklo_epi8(rvec[2 * i], rvec[2 * i + 1]);
                    t0[2 * i + 1] = _mm256_unpackhi_epi8(rvec[2 * i], rvec[2 * i + 1]);
                }
                for (int i = 0; i < 4; ++i) {
                    t1[4 * i + 0] = _mm256_unpacklo_epi16(t0[4 * i + 0], t0[4 * i + 2]);
                    t1[4 * i + 1] = _mm256_unpackhi_epi16(t0[4 * i + 0], t0[4 * i + 2]);
                    t1[4 * i + 2] = _mm256_unpacklo_epi16(t0[4 * i + 1], t0[4 * i + 3]);
                    t1[4 * i + 3] = _mm256_unpackhi_epi16(t0[4 * i + 1], t0[4 * i + 3]);
                }
                for (int i = 0; i < 2; ++i) {
                    for (int k = 0; k < 4; ++k) {
                        t0[8 * i + 2 * k + 0] = _mm256_unpacklo_epi32(t1[8 * i + k], t1[8 * i + k + 4]);
                        t0[8 * i + 2 * k + 1] = _mm256_unpackhi_epi32(t1[8 * i + k], t1[8 * i + k + 4]);
                    }
                }
                const size_t s_off = size_t(sub) * 16u;
                for (int k = 0; k < 8; ++k) {
                    const __m256i ce = _mm256_unpacklo_epi64(t0[k], t0[k + 8]);
                    const __m256i co = _mm256_unpackhi_epi64(t0[k], t0[k + 8]);
                    _mm_store_si128(reinterpret_cast<__m128i *>(tile_w[2 * k + 0] + s_off), _mm256_castsi256_si128(ce));
                    _mm_store_si128(reinterpret_cast<__m128i *>(tile_w[2 * k + 1] + s_off), _mm256_castsi256_si128(co));
                    _mm_store_si128(reinterpret_cast<__m128i *>(tile_w[16 + 2 * k + 0] + s_off), _mm256_extracti128_si256(ce, 1));
                    _mm_store_si128(reinterpret_cast<__m128i *>(tile_w[16 + 2 * k + 1] + s_off), _mm256_extracti128_si256(co, 1));
                }
            }
            uint8_t * ad = dst_aux + size_t(fb) * size_t(total_rows) + size_t(rb);
            if (stream_a && (reinterpret_cast<uintptr_t>(ad) & 31u) == 0) {
                for (int k = 0; k < 4; ++k) {
                    _mm256_stream_si256(reinterpret_cast<__m256i *>(ad + k * 32),
                                        _mm256_load_si256(reinterpret_cast<const __m256i *>(tile_a + k * 32)));
                }
            } else {
                std::memcpy(ad, tile_a, 128);
            }
            if (stream_w && ((r_off & 31u) == 0)) {
                for (int c = 0; c < 32; ++c) {
                    uint8_t * dp = dst_w + size_t(f0 + c) * col_stride + r_off;
                    _mm256_stream_si256(reinterpret_cast<__m256i *>(dp),
                                        _mm256_load_si256(reinterpret_cast<const __m256i *>(tile_w[c])));
                    _mm256_stream_si256(reinterpret_cast<__m256i *>(dp + 32),
                                        _mm256_load_si256(reinterpret_cast<const __m256i *>(tile_w[c] + 32)));
                }
            } else {
                for (int c = 0; c < 32; ++c) {
                    std::memcpy(dst_w + size_t(f0 + c) * col_stride + r_off, tile_w[c], 64);
                }
            }
        }
    }
    if (stream_w || stream_a) _mm_sfence();
    // Tail (< 128 remaining rows, multiples of 32).
    for (int fb = 0; rb < r1 && fb < nb; ++fb) {
        uint8_t * a_base = dst_aux + size_t(fb) * size_t(total_rows);
        const int f0 = fb * 32;
        for (int r = rb; r < r1; r += 32) {
            const int r_loc = r - r0;
            const size_t r_off = size_t(r >> 1);
            uint8_t * a_dst = a_base + size_t(r);
            __m256i rvec[16];
            for (int i = 0; i < 16; ++i) {
                const uint8_t * pa = raw_slice + size_t(r_loc + i) * row_raw + size_t(fb) * 17u;
                const uint8_t * pb = raw_slice + size_t(r_loc + i + 16) * row_raw + size_t(fb) * 17u;
                a_dst[i] = pa[0];
                a_dst[i + 16] = pb[0];
                const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i *>(pa + 1));
                const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i *>(pb + 1));
                const __m128i m_lo = _mm_or_si128(_mm_and_si128(va, m0f), _mm_slli_epi16(_mm_and_si128(vb, m0f), 4));
                const __m128i m_hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(va, 4), m0f), _mm_and_si128(vb, mf0));
                rvec[i] = _mm256_set_m128i(m_hi, m_lo);
            }
            __m256i t0[16], t1[16];
            for (int i = 0; i < 8; ++i) {
                t0[2 * i] = _mm256_unpacklo_epi8(rvec[2 * i], rvec[2 * i + 1]);
                t0[2 * i + 1] = _mm256_unpackhi_epi8(rvec[2 * i], rvec[2 * i + 1]);
            }
            for (int i = 0; i < 4; ++i) {
                t1[4 * i + 0] = _mm256_unpacklo_epi16(t0[4 * i + 0], t0[4 * i + 2]);
                t1[4 * i + 1] = _mm256_unpackhi_epi16(t0[4 * i + 0], t0[4 * i + 2]);
                t1[4 * i + 2] = _mm256_unpacklo_epi16(t0[4 * i + 1], t0[4 * i + 3]);
                t1[4 * i + 3] = _mm256_unpackhi_epi16(t0[4 * i + 1], t0[4 * i + 3]);
            }
            for (int i = 0; i < 2; ++i) {
                for (int k = 0; k < 4; ++k) {
                    t0[8 * i + 2 * k + 0] = _mm256_unpacklo_epi32(t1[8 * i + k], t1[8 * i + k + 4]);
                    t0[8 * i + 2 * k + 1] = _mm256_unpackhi_epi32(t1[8 * i + k], t1[8 * i + k + 4]);
                }
            }
            for (int k = 0; k < 8; ++k) {
                const __m256i ce = _mm256_unpacklo_epi64(t0[k], t0[k + 8]);
                const __m256i co = _mm256_unpackhi_epi64(t0[k], t0[k + 8]);
                _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_w + size_t(f0 + 2 * k + 0) * col_stride + r_off),
                                 _mm256_castsi256_si128(ce));
                _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_w + size_t(f0 + 2 * k + 1) * col_stride + r_off),
                                 _mm256_castsi256_si128(co));
                _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_w + size_t(f0 + 16 + 2 * k + 0) * col_stride + r_off),
                                 _mm256_extracti128_si256(ce, 1));
                _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_w + size_t(f0 + 16 + 2 * k + 1) * col_stride + r_off),
                                 _mm256_extracti128_si256(co, 1));
            }
        }
    }
}

__attribute__((target("avx2")))
uint32_t scan_sparse_group32_avx2(const float * p, float & out_amax, bool & out_finite) {
    const __m256 zero_f = _mm256_setzero_ps();
    const __m256 sign_b = _mm256_set1_ps(-0.0f);
    const __m256 inf_f = _mm256_set1_ps(std::numeric_limits<float>::infinity());
    __m256 mx = zero_f;
    uint32_t pos_mask = 0;
    int fin_all = 0xFF;
    for (int k = 0; k < 4; ++k) {
        const __m256 v = _mm256_loadu_ps(p + k * 8);
        const __m256 fin = _mm256_cmp_ps(_mm256_andnot_ps(sign_b, v), inf_f, _CMP_LT_OQ);
        fin_all &= _mm256_movemask_ps(fin);
        const __m256 pos = _mm256_and_ps(_mm256_cmp_ps(v, zero_f, _CMP_GT_OQ), fin);
        pos_mask |= uint32_t(_mm256_movemask_ps(pos)) << (k * 8);
        mx = _mm256_max_ps(mx, _mm256_and_ps(v, pos));
    }
    out_finite = (fin_all == 0xFF);
    if (pos_mask != 0u) {
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        out_amax = _mm_cvtss_f32(m128);
    } else {
        out_amax = 0.0f;
    }
    return pos_mask;
}

__attribute__((target("avx2,fma"), always_inline))
inline __m256 e8m0_8_avx2(const uint8_t * p, __m256i one_i) {
    const __m256i ev = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p)));
    const __m256i norm = _mm256_slli_epi32(_mm256_sub_epi32(ev, one_i), 23);
    const __m256i subn = _mm256_slli_epi32(_mm256_add_epi32(ev, one_i), 21);
    return _mm256_castsi256_ps(_mm256_blendv_epi8(subn, norm, _mm256_cmpgt_epi32(ev, one_i)));
}

__attribute__((target("avx2,fma"), always_inline))
inline float hsum_m128_ps(__m128 v) {
    const __m128 sh = _mm_movehdup_ps(v);
    const __m128 s = _mm_add_ps(v, sh);
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehl_ps(sh, s)));
}

__attribute__((target("avx2,fma"), always_inline))
inline float hsum_m256_ps(__m256 v) {
    return hsum_m128_ps(_mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)));
}

__attribute__((target("avx2,fma"), always_inline))
inline __m128i mxfp4_dot4_preabs(const uint8_t * row, int b,
                                 const uint8_t * xa_lo, const int8_t * xs_lo,
                                 const uint8_t * xa_hi, const int8_t * xs_hi,
                                 __m256i lut, __m256i m4, __m256i ones) {
    const __m256i q01 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(row + int64_t(b) * 16));
    const __m256i q23 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(row + int64_t(b + 2) * 16));
    const __m256i al01 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xa_lo + b * 16));
    const __m256i sl01 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xs_lo + b * 16));
    const __m256i ah01 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xa_hi + b * 16));
    const __m256i sh01 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xs_hi + b * 16));
    const __m256i al23 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xa_lo + (b + 2) * 16));
    const __m256i sl23 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xs_lo + (b + 2) * 16));
    const __m256i ah23 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xa_hi + (b + 2) * 16));
    const __m256i sh23 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xs_hi + (b + 2) * 16));
    const __m256i w01_l = _mm256_shuffle_epi8(lut, _mm256_and_si256(q01, m4));
    const __m256i w01_h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q01, 4), m4));
    const __m256i w23_l = _mm256_shuffle_epi8(lut, _mm256_and_si256(q23, m4));
    const __m256i w23_h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q23, 4), m4));
    const __m256i p01 = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_maddubs_epi16(al01, _mm256_sign_epi8(w01_l, sl01)), ones),
        _mm256_madd_epi16(_mm256_maddubs_epi16(ah01, _mm256_sign_epi8(w01_h, sh01)), ones));
    const __m256i p23 = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_maddubs_epi16(al23, _mm256_sign_epi8(w23_l, sl23)), ones),
        _mm256_madd_epi16(_mm256_maddubs_epi16(ah23, _mm256_sign_epi8(w23_h, sh23)), ones));
    const __m256i h = _mm256_hadd_epi32(p01, p23);
    const __m256i hh = _mm256_hadd_epi32(h, h);
    return _mm_unpacklo_epi32(_mm256_castsi256_si128(hh), _mm256_extracti128_si256(hh, 1));
}

template <int N>
__attribute__((target("avx2,fma")))
void mxfp4_split_rows_fma_avx2(const uint8_t * W, const uint8_t * aux, int cols,
                               const Xq * const * x, int r0, int r1, float * const * y) {
    constexpr int kMaxPackCols = 8192;
    const int blocks = cols / 32;
    const int half_cols = blocks * 16;
    const int64_t rb = int64_t(blocks) * 16;
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kMxfp4Codes)));
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i one8 = _mm256_set1_epi32(1);

    if constexpr (N == 1) {
        alignas(32) int8_t xs_lo_buf[kMaxPackCols / 2], xs_hi_buf[kMaxPackCols / 2];
        alignas(32) uint8_t xa_lo_buf[kMaxPackCols / 2], xa_hi_buf[kMaxPackCols / 2];
        const int8_t * xs_lo = nullptr;
        const int8_t * xs_hi = nullptr;
        const uint8_t * xa_lo = nullptr;
        const uint8_t * xa_hi = nullptr;
        const float * xd = x[0]->d.data();
        if (int(x[0]->mx_slo.size()) >= half_cols && int(x[0]->mx_shi.size()) >= half_cols &&
            int(x[0]->mx_alo.size()) >= half_cols && int(x[0]->mx_ahi.size()) >= half_cols) {
            xs_lo = x[0]->mx_slo.data();
            xs_hi = x[0]->mx_shi.data();
            xa_lo = x[0]->mx_alo.data();
            xa_hi = x[0]->mx_ahi.data();
        } else {
            const int8_t * xq = x[0]->q.data();
            for (int b = 0; b < blocks; b += 2) {
                const __m128i x0l = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xq + b * 32));
                const __m128i x0h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xq + b * 32 + 16));
                const __m128i x1l = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xq + (b + 1) * 32));
                const __m128i x1h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xq + (b + 1) * 32 + 16));
                const __m256i xl = _mm256_set_m128i(x1l, x0l);
                const __m256i xh = _mm256_set_m128i(x1h, x0h);
                _mm256_store_si256(reinterpret_cast<__m256i *>(xs_lo_buf + b * 16), xl);
                _mm256_store_si256(reinterpret_cast<__m256i *>(xs_hi_buf + b * 16), xh);
                _mm256_store_si256(reinterpret_cast<__m256i *>(xa_lo_buf + b * 16), _mm256_abs_epi8(xl));
                _mm256_store_si256(reinterpret_cast<__m256i *>(xa_hi_buf + b * 16), _mm256_abs_epi8(xh));
            }
            xs_lo = xs_lo_buf; xs_hi = xs_hi_buf; xa_lo = xa_lo_buf; xa_hi = xa_hi_buf;
        }
        int r = r0;
        // 4-row unroll + NTA prefetch saturates independent DRAM channels without L3 pollution (~44.3 GB/s on DDR4).
        for (; r + 4 <= r1; r += 4) {
            const uint8_t * row0 = W + int64_t(r) * rb;
            const uint8_t * row1 = row0 + rb;
            const uint8_t * row2 = row1 + rb;
            const uint8_t * row3 = row2 + rb;
            const uint8_t * ar0 = aux + int64_t(r) * blocks;
            const uint8_t * ar1 = ar0 + blocks;
            const uint8_t * ar2 = ar1 + blocks;
            const uint8_t * ar3 = ar2 + blocks;
            const bool pf_next = (r + 8 <= r1);
            const uint8_t * pf0 = pf_next ? (row3 + rb) : nullptr;
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
            for (int b = 0; b + 8 <= blocks; b += 8) {
                if (pf_next) {
                    const int64_t bo = int64_t(b) * 16;
                    _mm_prefetch(reinterpret_cast<const char *>(pf0 + bo), _MM_HINT_NTA);
                    _mm_prefetch(reinterpret_cast<const char *>(pf0 + bo + 64), _MM_HINT_NTA);
                    _mm_prefetch(reinterpret_cast<const char *>(pf0 + rb + bo), _MM_HINT_NTA);
                    _mm_prefetch(reinterpret_cast<const char *>(pf0 + rb + bo + 64), _MM_HINT_NTA);
                    _mm_prefetch(reinterpret_cast<const char *>(pf0 + 2 * rb + bo), _MM_HINT_NTA);
                    _mm_prefetch(reinterpret_cast<const char *>(pf0 + 2 * rb + bo + 64), _MM_HINT_NTA);
                    _mm_prefetch(reinterpret_cast<const char *>(pf0 + 3 * rb + bo), _MM_HINT_NTA);
                    _mm_prefetch(reinterpret_cast<const char *>(pf0 + 3 * rb + bo + 64), _MM_HINT_NTA);
                }
                const __m256 xd8 = _mm256_loadu_ps(xd + b);
                const __m256i d0 = _mm256_set_m128i(
                    mxfp4_dot4_preabs(row0, b + 4, xa_lo, xs_lo, xa_hi, xs_hi, lut, m4, ones),
                    mxfp4_dot4_preabs(row0, b, xa_lo, xs_lo, xa_hi, xs_hi, lut, m4, ones));
                const __m256i d1 = _mm256_set_m128i(
                    mxfp4_dot4_preabs(row1, b + 4, xa_lo, xs_lo, xa_hi, xs_hi, lut, m4, ones),
                    mxfp4_dot4_preabs(row1, b, xa_lo, xs_lo, xa_hi, xs_hi, lut, m4, ones));
                const __m256i d2 = _mm256_set_m128i(
                    mxfp4_dot4_preabs(row2, b + 4, xa_lo, xs_lo, xa_hi, xs_hi, lut, m4, ones),
                    mxfp4_dot4_preabs(row2, b, xa_lo, xs_lo, xa_hi, xs_hi, lut, m4, ones));
                const __m256i d3 = _mm256_set_m128i(
                    mxfp4_dot4_preabs(row3, b + 4, xa_lo, xs_lo, xa_hi, xs_hi, lut, m4, ones),
                    mxfp4_dot4_preabs(row3, b, xa_lo, xs_lo, xa_hi, xs_hi, lut, m4, ones));
                acc0 = _mm256_fmadd_ps(_mm256_mul_ps(e8m0_8_avx2(ar0 + b, one8), xd8), _mm256_cvtepi32_ps(d0), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_mul_ps(e8m0_8_avx2(ar1 + b, one8), xd8), _mm256_cvtepi32_ps(d1), acc1);
                acc2 = _mm256_fmadd_ps(_mm256_mul_ps(e8m0_8_avx2(ar2 + b, one8), xd8), _mm256_cvtepi32_ps(d2), acc2);
                acc3 = _mm256_fmadd_ps(_mm256_mul_ps(e8m0_8_avx2(ar3 + b, one8), xd8), _mm256_cvtepi32_ps(d3), acc3);
            }
            y[0][r - r0] = hsum_m256_ps(acc0);
            y[0][r + 1 - r0] = hsum_m256_ps(acc1);
            y[0][r + 2 - r0] = hsum_m256_ps(acc2);
            y[0][r + 3 - r0] = hsum_m256_ps(acc3);
        }
        for (; r < r1; ++r) {
            const uint8_t * row0 = W + int64_t(r) * rb;
            const uint8_t * ar0 = aux + int64_t(r) * blocks;
            __m256 acc0 = _mm256_setzero_ps();
            for (int b = 0; b + 8 <= blocks; b += 8) {
                const __m256 xd8 = _mm256_loadu_ps(xd + b);
                const __m256i d0 = _mm256_set_m128i(
                    mxfp4_dot4_preabs(row0, b + 4, xa_lo, xs_lo, xa_hi, xs_hi, lut, m4, ones),
                    mxfp4_dot4_preabs(row0, b, xa_lo, xs_lo, xa_hi, xs_hi, lut, m4, ones));
                acc0 = _mm256_fmadd_ps(_mm256_mul_ps(e8m0_8_avx2(ar0 + b, one8), xd8), _mm256_cvtepi32_ps(d0), acc0);
            }
            y[0][r - r0] = hsum_m256_ps(acc0);
        }
        return;
    }

    alignas(32) int8_t xs_lo_buf[N][kMaxPackCols / 2], xs_hi_buf[N][kMaxPackCols / 2];
    alignas(32) uint8_t xa_lo_buf[N][kMaxPackCols / 2], xa_hi_buf[N][kMaxPackCols / 2];
    const int8_t * xs_lo[N];
    const int8_t * xs_hi[N];
    const uint8_t * xa_lo[N];
    const uint8_t * xa_hi[N];
    const float * xd[N];
    for (int j = 0; j < N; ++j) {
        xd[j] = x[j]->d.data();
        if (int(x[j]->mx_slo.size()) >= half_cols && int(x[j]->mx_shi.size()) >= half_cols &&
            int(x[j]->mx_alo.size()) >= half_cols && int(x[j]->mx_ahi.size()) >= half_cols) {
            xs_lo[j] = x[j]->mx_slo.data();
            xs_hi[j] = x[j]->mx_shi.data();
            xa_lo[j] = x[j]->mx_alo.data();
            xa_hi[j] = x[j]->mx_ahi.data();
        } else {
            const int8_t * xq = x[j]->q.data();
            for (int b = 0; b < blocks; b += 2) {
                const __m128i x0l = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xq + b * 32));
                const __m128i x0h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xq + b * 32 + 16));
                const __m128i x1l = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xq + (b + 1) * 32));
                const __m128i x1h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xq + (b + 1) * 32 + 16));
                const __m256i xl = _mm256_set_m128i(x1l, x0l);
                const __m256i xh = _mm256_set_m128i(x1h, x0h);
                _mm256_store_si256(reinterpret_cast<__m256i *>(xs_lo_buf[j] + b * 16), xl);
                _mm256_store_si256(reinterpret_cast<__m256i *>(xs_hi_buf[j] + b * 16), xh);
                _mm256_store_si256(reinterpret_cast<__m256i *>(xa_lo_buf[j] + b * 16), _mm256_abs_epi8(xl));
                _mm256_store_si256(reinterpret_cast<__m256i *>(xa_hi_buf[j] + b * 16), _mm256_abs_epi8(xh));
            }
            xs_lo[j] = xs_lo_buf[j]; xs_hi[j] = xs_hi_buf[j];
            xa_lo[j] = xa_lo_buf[j]; xa_hi[j] = xa_hi_buf[j];
        }
    }
    for (int r = r0; r < r1; ++r) {
        const uint8_t * row = W + int64_t(r) * rb;
        const uint8_t * arow = aux + int64_t(r) * blocks;
        const bool pf_next = (r + 1 < r1);
        const uint8_t * pfn = pf_next ? (row + rb) : nullptr;
        __m256 acc[N];
        for (int j = 0; j < N; ++j) acc[j] = _mm256_setzero_ps();
        for (int b = 0; b + 8 <= blocks; b += 8) {
            if (pf_next) {
                const int64_t bo = int64_t(b) * 16;
                _mm_prefetch(reinterpret_cast<const char *>(pfn + bo), _MM_HINT_NTA);
                _mm_prefetch(reinterpret_cast<const char *>(pfn + bo + 64), _MM_HINT_NTA);
            }
            const __m256 d8 = e8m0_8_avx2(arow + b, one8);
            const __m256i q01 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(row + int64_t(b) * 16));
            const __m256i q23 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(row + int64_t(b + 2) * 16));
            const __m256i q45 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(row + int64_t(b + 4) * 16));
            const __m256i q67 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(row + int64_t(b + 6) * 16));
            const __m256i w01_l = _mm256_shuffle_epi8(lut, _mm256_and_si256(q01, m4));
            const __m256i w01_h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q01, 4), m4));
            const __m256i w23_l = _mm256_shuffle_epi8(lut, _mm256_and_si256(q23, m4));
            const __m256i w23_h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q23, 4), m4));
            const __m256i w45_l = _mm256_shuffle_epi8(lut, _mm256_and_si256(q45, m4));
            const __m256i w45_h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q45, 4), m4));
            const __m256i w67_l = _mm256_shuffle_epi8(lut, _mm256_and_si256(q67, m4));
            const __m256i w67_h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q67, 4), m4));
            for (int j = 0; j < N; ++j) {
                const int o0 = b * 16, o2 = (b + 2) * 16, o4 = (b + 4) * 16, o6 = (b + 6) * 16;
                const __m256i p01 = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xa_lo[j] + o0)),
                        _mm256_sign_epi8(w01_l, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xs_lo[j] + o0)))), ones),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xa_hi[j] + o0)),
                        _mm256_sign_epi8(w01_h, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xs_hi[j] + o0)))), ones));
                const __m256i p23 = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xa_lo[j] + o2)),
                        _mm256_sign_epi8(w23_l, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xs_lo[j] + o2)))), ones),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xa_hi[j] + o2)),
                        _mm256_sign_epi8(w23_h, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xs_hi[j] + o2)))), ones));
                const __m256i h0 = _mm256_hadd_epi32(p01, p23);
                const __m256i hh0 = _mm256_hadd_epi32(h0, h0);
                const __m128i lo4 = _mm_unpacklo_epi32(_mm256_castsi256_si128(hh0), _mm256_extracti128_si256(hh0, 1));

                const __m256i p45 = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xa_lo[j] + o4)),
                        _mm256_sign_epi8(w45_l, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xs_lo[j] + o4)))), ones),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xa_hi[j] + o4)),
                        _mm256_sign_epi8(w45_h, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xs_hi[j] + o4)))), ones));
                const __m256i p67 = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xa_lo[j] + o6)),
                        _mm256_sign_epi8(w67_l, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xs_lo[j] + o6)))), ones),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xa_hi[j] + o6)),
                        _mm256_sign_epi8(w67_h, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xs_hi[j] + o6)))), ones));
                const __m256i h1 = _mm256_hadd_epi32(p45, p67);
                const __m256i hh1 = _mm256_hadd_epi32(h1, h1);
                const __m128i hi4 = _mm_unpacklo_epi32(_mm256_castsi256_si128(hh1), _mm256_extracti128_si256(hh1, 1));

                acc[j] = _mm256_fmadd_ps(_mm256_mul_ps(d8, _mm256_loadu_ps(xd[j] + b)),
                                         _mm256_cvtepi32_ps(_mm256_set_m128i(hi4, lo4)), acc[j]);
            }
        }
        for (int j = 0; j < N; ++j) y[j][r - r0] = hsum_m256_ps(acc[j]);
    }
}

__attribute__((target("avx2,fma"), always_inline))
inline void sparse_flush64_f32(float * out, const uint8_t * ap, __m256 asc, __m256i one_i,
                               __m256i s0, __m256i s1, __m256i s2, __m256i s3) {
    _mm256_store_ps(out + 0,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(s0))), _mm256_mul_ps(e8m0_8_avx2(ap + 0,  one_i), asc), _mm256_load_ps(out + 0)));
    _mm256_store_ps(out + 8,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(s1))), _mm256_mul_ps(e8m0_8_avx2(ap + 8,  one_i), asc), _mm256_load_ps(out + 8)));
    _mm256_store_ps(out + 16, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(s2))), _mm256_mul_ps(e8m0_8_avx2(ap + 16, one_i), asc), _mm256_load_ps(out + 16)));
    _mm256_store_ps(out + 24, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(s3))), _mm256_mul_ps(e8m0_8_avx2(ap + 24, one_i), asc), _mm256_load_ps(out + 24)));
    _mm256_store_ps(out + 32, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(s0, 1))), _mm256_mul_ps(e8m0_8_avx2(ap + 32, one_i), asc), _mm256_load_ps(out + 32)));
    _mm256_store_ps(out + 40, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(s1, 1))), _mm256_mul_ps(e8m0_8_avx2(ap + 40, one_i), asc), _mm256_load_ps(out + 40)));
    _mm256_store_ps(out + 48, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(s2, 1))), _mm256_mul_ps(e8m0_8_avx2(ap + 48, one_i), asc), _mm256_load_ps(out + 48)));
    _mm256_store_ps(out + 56, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(s3, 1))), _mm256_mul_ps(e8m0_8_avx2(ap + 56, one_i), asc), _mm256_load_ps(out + 56)));
}

__attribute__((target("avx2,fma")))
void mxfp4_col_sparse_avx2_n1(const uint8_t * W_col, const uint8_t * A_col, int rows, int cols,
                              const SparseMxfp4Act & sa, int r0, int r1, float * y0) {
    (void) cols;
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kMxfp4Codes)));
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i one_i = _mm256_set1_epi32(1);
    const __m256i zero_i = _mm256_setzero_si256();
    const size_t col_stride = size_t(rows >> 1);
    const int * acols = sa.acols.data();
    const uint8_t * aq = sa.aq.data();

    int rb = r0;
    // Fast path 1: 256-row (128 B = 2 contiguous cache lines/col) single-pass with NTA prefetch (~45.7-54.1 GB/s).
    for (; rb + 256 <= r1; rb += 256) {
        alignas(32) float out[256];
        std::memset(out, 0, sizeof(out));
        const size_t r_off = size_t(rb >> 1);
        const int prime_n = std::min(sa.n_tot, 8);
        for (int k = 0; k < prime_n; ++k) {
            const char * p = reinterpret_cast<const char *>(W_col + size_t(acols[k]) * col_stride + r_off);
            _mm_prefetch(p, _MM_HINT_NTA);
            _mm_prefetch(p + 64, _MM_HINT_NTA);
        }
        for (int gi = 0; gi < sa.n_grp; ++gi) {
            const auto & g = sa.grps[size_t(gi)];
            const uint8_t * ap = A_col + size_t(g.fb) * size_t(rows) + size_t(rb);
            if (gi + 2 < sa.n_grp) {
                const uint8_t * apn = A_col + size_t(sa.grps[size_t(gi + 2)].fb) * size_t(rows) + size_t(rb);
                for (int o = 0; o < 256; o += 64) _mm_prefetch(reinterpret_cast<const char *>(apn + o), _MM_HINT_NTA);
            }
            const int end = g.beg + g.cnt;
            const __m256 asc = _mm256_set1_ps(g.a_sc[0]);
            for (int half = 0; half < 2; ++half) {
                const size_t hoff = r_off + size_t(half) * 64u;
                float * hout = out + half * 128;
                const uint8_t * hap = ap + half * 128;
                int ai = g.beg;
                while (ai < end) {
                    const int ce = std::min(end, ai + 10);
                    __m256i s0 = zero_i, s1 = zero_i, s2 = zero_i, s3 = zero_i;
                    __m256i s4 = zero_i, s5 = zero_i, s6 = zero_i, s7 = zero_i;
                    for (; ai + 2 <= ce; ai += 2) {
                        if (half == 0 && ai + 9 < sa.n_tot) {
                            const char * pf0 = reinterpret_cast<const char *>(W_col + size_t(acols[ai + 8]) * col_stride + r_off);
                            const char * pf1 = reinterpret_cast<const char *>(W_col + size_t(acols[ai + 9]) * col_stride + r_off);
                            _mm_prefetch(pf0, _MM_HINT_NTA); _mm_prefetch(pf0 + 64, _MM_HINT_NTA);
                            _mm_prefetch(pf1, _MM_HINT_NTA); _mm_prefetch(pf1 + 64, _MM_HINT_NTA);
                        }
                        const uint8_t * p0 = W_col + size_t(acols[ai]) * col_stride + hoff;
                        const uint8_t * p1 = W_col + size_t(acols[ai + 1]) * col_stride + hoff;
                        const uint16_t pair_u = uint16_t(aq[ai]) | (uint16_t(aq[ai + 1]) << 8);
                        const __m256i av = _mm256_set1_epi16(short(pair_u));
                        {
                            const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0));
                            const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p1));
                            const __m256i w0_l = _mm256_shuffle_epi8(lut, _mm256_and_si256(q0, m4));
                            const __m256i w0_h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q0, 4), m4));
                            const __m256i w1_l = _mm256_shuffle_epi8(lut, _mm256_and_si256(q1, m4));
                            const __m256i w1_h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q1, 4), m4));
                            s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(av, _mm256_unpacklo_epi8(w0_l, w1_l)));
                            s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(av, _mm256_unpackhi_epi8(w0_l, w1_l)));
                            s2 = _mm256_add_epi16(s2, _mm256_maddubs_epi16(av, _mm256_unpacklo_epi8(w0_h, w1_h)));
                            s3 = _mm256_add_epi16(s3, _mm256_maddubs_epi16(av, _mm256_unpackhi_epi8(w0_h, w1_h)));
                        }
                        {
                            const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0 + 32));
                            const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p1 + 32));
                            const __m256i w0_l = _mm256_shuffle_epi8(lut, _mm256_and_si256(q0, m4));
                            const __m256i w0_h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q0, 4), m4));
                            const __m256i w1_l = _mm256_shuffle_epi8(lut, _mm256_and_si256(q1, m4));
                            const __m256i w1_h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q1, 4), m4));
                            s4 = _mm256_add_epi16(s4, _mm256_maddubs_epi16(av, _mm256_unpacklo_epi8(w0_l, w1_l)));
                            s5 = _mm256_add_epi16(s5, _mm256_maddubs_epi16(av, _mm256_unpackhi_epi8(w0_l, w1_l)));
                            s6 = _mm256_add_epi16(s6, _mm256_maddubs_epi16(av, _mm256_unpacklo_epi8(w0_h, w1_h)));
                            s7 = _mm256_add_epi16(s7, _mm256_maddubs_epi16(av, _mm256_unpackhi_epi8(w0_h, w1_h)));
                        }
                    }
                    if (ai < ce) {
                        if (half == 0 && ai + 8 < sa.n_tot) {
                            const char * pf0 = reinterpret_cast<const char *>(W_col + size_t(acols[ai + 8]) * col_stride + r_off);
                            _mm_prefetch(pf0, _MM_HINT_NTA); _mm_prefetch(pf0 + 64, _MM_HINT_NTA);
                        }
                        const uint8_t * p0 = W_col + size_t(acols[ai]) * col_stride + hoff;
                        const __m256i av = _mm256_set1_epi16(short(aq[ai]));
                        {
                            const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0));
                            const __m256i w0_l = _mm256_shuffle_epi8(lut, _mm256_and_si256(q0, m4));
                            const __m256i w0_h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q0, 4), m4));
                            s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(av, _mm256_unpacklo_epi8(w0_l, zero_i)));
                            s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(av, _mm256_unpackhi_epi8(w0_l, zero_i)));
                            s2 = _mm256_add_epi16(s2, _mm256_maddubs_epi16(av, _mm256_unpacklo_epi8(w0_h, zero_i)));
                            s3 = _mm256_add_epi16(s3, _mm256_maddubs_epi16(av, _mm256_unpackhi_epi8(w0_h, zero_i)));
                        }
                        {
                            const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0 + 32));
                            const __m256i w0_l = _mm256_shuffle_epi8(lut, _mm256_and_si256(q0, m4));
                            const __m256i w0_h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q0, 4), m4));
                            s4 = _mm256_add_epi16(s4, _mm256_maddubs_epi16(av, _mm256_unpacklo_epi8(w0_l, zero_i)));
                            s5 = _mm256_add_epi16(s5, _mm256_maddubs_epi16(av, _mm256_unpackhi_epi8(w0_l, zero_i)));
                            s6 = _mm256_add_epi16(s6, _mm256_maddubs_epi16(av, _mm256_unpacklo_epi8(w0_h, zero_i)));
                            s7 = _mm256_add_epi16(s7, _mm256_maddubs_epi16(av, _mm256_unpackhi_epi8(w0_h, zero_i)));
                        }
                        ++ai;
                    }
                    sparse_flush64_f32(hout, hap, asc, one_i, s0, s1, s2, s3);
                    sparse_flush64_f32(hout + 64, hap + 64, asc, one_i, s4, s5, s6, s7);
                }
            }
        }
        std::memcpy(y0 + (rb - r0), out, sizeof(out));
    }
    // Fast path 2: 128-row (64 B = 1 cache line) strips with NTA prefetch.
    for (; rb + 128 <= r1; rb += 128) {
        alignas(32) float out[128];
        std::memset(out, 0, sizeof(out));
        const size_t r_off = size_t(rb >> 1);
        const int prime_n = std::min(sa.n_tot, 16);
        for (int k = 0; k < prime_n; ++k) {
            _mm_prefetch(reinterpret_cast<const char *>(W_col + size_t(acols[k]) * col_stride + r_off), _MM_HINT_NTA);
        }
        for (int gi = 0; gi < sa.n_grp; ++gi) {
            const auto & g = sa.grps[size_t(gi)];
            const uint8_t * ap = A_col + size_t(g.fb) * size_t(rows) + size_t(rb);
            if (gi + 2 < sa.n_grp) {
                const uint8_t * apn = A_col + size_t(sa.grps[size_t(gi + 2)].fb) * size_t(rows) + size_t(rb);
                _mm_prefetch(reinterpret_cast<const char *>(apn), _MM_HINT_NTA);
                _mm_prefetch(reinterpret_cast<const char *>(apn + 64), _MM_HINT_NTA);
            }
            const int end = g.beg + g.cnt;
            const __m256 asc = _mm256_set1_ps(g.a_sc[0]);
            int ai = g.beg;
            while (ai < end) {
                const int ce = std::min(end, ai + 10);
                __m256i s0 = zero_i, s1 = zero_i, s2 = zero_i, s3 = zero_i;
                __m256i s4 = zero_i, s5 = zero_i, s6 = zero_i, s7 = zero_i;
                for (; ai + 2 <= ce; ai += 2) {
                    if (ai + 17 < sa.n_tot) {
                        _mm_prefetch(reinterpret_cast<const char *>(W_col + size_t(acols[ai + 16]) * col_stride + r_off), _MM_HINT_NTA);
                        _mm_prefetch(reinterpret_cast<const char *>(W_col + size_t(acols[ai + 17]) * col_stride + r_off), _MM_HINT_NTA);
                    }
                    const uint8_t * p0 = W_col + size_t(acols[ai]) * col_stride + r_off;
                    const uint8_t * p1 = W_col + size_t(acols[ai + 1]) * col_stride + r_off;
                    const uint16_t pair_u = uint16_t(aq[ai]) | (uint16_t(aq[ai + 1]) << 8);
                    const __m256i av = _mm256_set1_epi16(short(pair_u));
                    {
                        const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0));
                        const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p1));
                        const __m256i w0_l = _mm256_shuffle_epi8(lut, _mm256_and_si256(q0, m4));
                        const __m256i w0_h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q0, 4), m4));
                        const __m256i w1_l = _mm256_shuffle_epi8(lut, _mm256_and_si256(q1, m4));
                        const __m256i w1_h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q1, 4), m4));
                        s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(av, _mm256_unpacklo_epi8(w0_l, w1_l)));
                        s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(av, _mm256_unpackhi_epi8(w0_l, w1_l)));
                        s2 = _mm256_add_epi16(s2, _mm256_maddubs_epi16(av, _mm256_unpacklo_epi8(w0_h, w1_h)));
                        s3 = _mm256_add_epi16(s3, _mm256_maddubs_epi16(av, _mm256_unpackhi_epi8(w0_h, w1_h)));
                    }
                    {
                        const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0 + 32));
                        const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p1 + 32));
                        const __m256i w0_l = _mm256_shuffle_epi8(lut, _mm256_and_si256(q0, m4));
                        const __m256i w0_h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q0, 4), m4));
                        const __m256i w1_l = _mm256_shuffle_epi8(lut, _mm256_and_si256(q1, m4));
                        const __m256i w1_h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q1, 4), m4));
                        s4 = _mm256_add_epi16(s4, _mm256_maddubs_epi16(av, _mm256_unpacklo_epi8(w0_l, w1_l)));
                        s5 = _mm256_add_epi16(s5, _mm256_maddubs_epi16(av, _mm256_unpackhi_epi8(w0_l, w1_l)));
                        s6 = _mm256_add_epi16(s6, _mm256_maddubs_epi16(av, _mm256_unpacklo_epi8(w0_h, w1_h)));
                        s7 = _mm256_add_epi16(s7, _mm256_maddubs_epi16(av, _mm256_unpackhi_epi8(w0_h, w1_h)));
                    }
                }
                if (ai < ce) {
                    if (ai + 16 < sa.n_tot) {
                        _mm_prefetch(reinterpret_cast<const char *>(W_col + size_t(acols[ai + 16]) * col_stride + r_off), _MM_HINT_NTA);
                    }
                    const uint8_t * p0 = W_col + size_t(acols[ai]) * col_stride + r_off;
                    const __m256i av = _mm256_set1_epi16(short(aq[ai]));
                    {
                        const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0));
                        const __m256i w0_l = _mm256_shuffle_epi8(lut, _mm256_and_si256(q0, m4));
                        const __m256i w0_h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q0, 4), m4));
                        s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(av, _mm256_unpacklo_epi8(w0_l, zero_i)));
                        s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(av, _mm256_unpackhi_epi8(w0_l, zero_i)));
                        s2 = _mm256_add_epi16(s2, _mm256_maddubs_epi16(av, _mm256_unpacklo_epi8(w0_h, zero_i)));
                        s3 = _mm256_add_epi16(s3, _mm256_maddubs_epi16(av, _mm256_unpackhi_epi8(w0_h, zero_i)));
                    }
                    {
                        const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0 + 32));
                        const __m256i w0_l = _mm256_shuffle_epi8(lut, _mm256_and_si256(q0, m4));
                        const __m256i w0_h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q0, 4), m4));
                        s4 = _mm256_add_epi16(s4, _mm256_maddubs_epi16(av, _mm256_unpacklo_epi8(w0_l, zero_i)));
                        s5 = _mm256_add_epi16(s5, _mm256_maddubs_epi16(av, _mm256_unpackhi_epi8(w0_l, zero_i)));
                        s6 = _mm256_add_epi16(s6, _mm256_maddubs_epi16(av, _mm256_unpacklo_epi8(w0_h, zero_i)));
                        s7 = _mm256_add_epi16(s7, _mm256_maddubs_epi16(av, _mm256_unpackhi_epi8(w0_h, zero_i)));
                    }
                    ++ai;
                }
                sparse_flush64_f32(out, ap, asc, one_i, s0, s1, s2, s3);
                sparse_flush64_f32(out + 64, ap + 64, asc, one_i, s4, s5, s6, s7);
            }
        }
        std::memcpy(y0 + (rb - r0), out, sizeof(out));
    }
    // Tail strips (< 128 rows, multiples of 32): handle 64-row and/or 32-row remainders.
    for (; rb < r1; rb += 32) {
        alignas(32) float out[32];
        std::memset(out, 0, sizeof(out));
        const size_t r_off = size_t(rb >> 1);
        const __m128i lut128 = _mm256_castsi256_si128(lut);
        const __m128i m4_128 = _mm256_castsi256_si128(m4);
        for (int gi = 0; gi < sa.n_grp; ++gi) {
            const auto & g = sa.grps[size_t(gi)];
            const uint8_t * ap = A_col + size_t(g.fb) * size_t(rows) + size_t(rb);
            const int end = g.beg + g.cnt;
            const __m256 asc = _mm256_set1_ps(g.a_sc[0]);
            int ai = g.beg;
            while (ai < end) {
                const int ce = std::min(end, ai + 10);
                __m256i s_lo = zero_i, s_hi = zero_i;
                for (; ai + 2 <= ce; ai += 2) {
                    const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(W_col + size_t(acols[ai]) * col_stride + r_off));
                    const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(W_col + size_t(acols[ai + 1]) * col_stride + r_off));
                    const __m128i w0_lo = _mm_shuffle_epi8(lut128, _mm_and_si128(q0, m4_128));
                    const __m128i w0_hi = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q0, 4), m4_128));
                    const __m128i w1_lo = _mm_shuffle_epi8(lut128, _mm_and_si128(q1, m4_128));
                    const __m128i w1_hi = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q1, 4), m4_128));
                    const __m256i w_lo_p = _mm256_set_m128i(_mm_unpackhi_epi8(w0_lo, w1_lo), _mm_unpacklo_epi8(w0_lo, w1_lo));
                    const __m256i w_hi_p = _mm256_set_m128i(_mm_unpackhi_epi8(w0_hi, w1_hi), _mm_unpacklo_epi8(w0_hi, w1_hi));
                    const uint16_t pair_u = uint16_t(aq[ai]) | (uint16_t(aq[ai + 1]) << 8);
                    const __m256i av = _mm256_set1_epi16(short(pair_u));
                    s_lo = _mm256_add_epi16(s_lo, _mm256_maddubs_epi16(av, w_lo_p));
                    s_hi = _mm256_add_epi16(s_hi, _mm256_maddubs_epi16(av, w_hi_p));
                }
                if (ai < ce) {
                    const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(W_col + size_t(acols[ai]) * col_stride + r_off));
                    const __m256i w_lo16 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut128, _mm_and_si128(q0, m4_128)));
                    const __m256i w_hi16 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q0, 4), m4_128)));
                    const __m256i av = _mm256_set1_epi16(short(aq[ai]));
                    s_lo = _mm256_add_epi16(s_lo, _mm256_mullo_epi16(av, w_lo16));
                    s_hi = _mm256_add_epi16(s_hi, _mm256_mullo_epi16(av, w_hi16));
                    ++ai;
                }
                _mm256_store_ps(out + 0,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(s_lo))), _mm256_mul_ps(e8m0_8_avx2(ap + 0,  one_i), asc), _mm256_load_ps(out + 0)));
                _mm256_store_ps(out + 8,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(s_lo, 1))), _mm256_mul_ps(e8m0_8_avx2(ap + 8,  one_i), asc), _mm256_load_ps(out + 8)));
                _mm256_store_ps(out + 16, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(s_hi))), _mm256_mul_ps(e8m0_8_avx2(ap + 16, one_i), asc), _mm256_load_ps(out + 16)));
                _mm256_store_ps(out + 24, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(s_hi, 1))), _mm256_mul_ps(e8m0_8_avx2(ap + 24, one_i), asc), _mm256_load_ps(out + 24)));
            }
        }
        std::memcpy(y0 + (rb - r0), out, sizeof(out));
    }
}

__attribute__((target("avx2,fma"), always_inline))
inline void sparse_flush64_sc_f32(float * out, __m256 sc0, __m256 sc1, __m256 sc2, __m256 sc3,
                                  __m256 sc4, __m256 sc5, __m256 sc6, __m256 sc7, __m256 asc,
                                  __m256i s0, __m256i s1, __m256i s2, __m256i s3) {
    _mm256_store_ps(out + 0,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(s0))), _mm256_mul_ps(sc0, asc), _mm256_load_ps(out + 0)));
    _mm256_store_ps(out + 8,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(s1))), _mm256_mul_ps(sc1, asc), _mm256_load_ps(out + 8)));
    _mm256_store_ps(out + 16, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(s2))), _mm256_mul_ps(sc2, asc), _mm256_load_ps(out + 16)));
    _mm256_store_ps(out + 24, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(s3))), _mm256_mul_ps(sc3, asc), _mm256_load_ps(out + 24)));
    _mm256_store_ps(out + 32, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(s0, 1))), _mm256_mul_ps(sc4, asc), _mm256_load_ps(out + 32)));
    _mm256_store_ps(out + 40, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(s1, 1))), _mm256_mul_ps(sc5, asc), _mm256_load_ps(out + 40)));
    _mm256_store_ps(out + 48, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(s2, 1))), _mm256_mul_ps(sc6, asc), _mm256_load_ps(out + 48)));
    _mm256_store_ps(out + 56, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(s3, 1))), _mm256_mul_ps(sc7, asc), _mm256_load_ps(out + 56)));
}

template <int N>
__attribute__((target("avx2,fma")))
void mxfp4_col_sparse_avx2(const uint8_t * W_col, const uint8_t * A_col, int rows, int cols,
                           const SparseMxfp4Act & sa, int r0, int r1, float * const * y) {
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kMxfp4Codes)));
    const __m256i m4_256 = _mm256_set1_epi8(0x0F);
    const __m128i lut = _mm256_castsi256_si128(lut256);
    const __m128i m4 = _mm256_castsi256_si128(m4_256);
    const __m256i one_i = _mm256_set1_epi32(1);
    const __m256i zero_i = _mm256_setzero_si256();
    const size_t col_stride = size_t(rows >> 1);
    const int * acols = sa.acols.data();
    const uint8_t * aq_base[N];
    for (int j = 0; j < N; ++j) aq_base[j] = sa.aq.data() + size_t(j) * size_t(cols);

    int rb = r0;
    // Fast path: full 128-row (64B cache-line) strips consumed in ONE pass of `ai` with hoisted E8M0 scales + NTA prefetch.
    for (; rb + 128 <= r1; rb += 128) {
        alignas(32) float out[N][128];
        for (int j = 0; j < N; ++j) std::memset(out[j], 0, sizeof(out[j]));
        const size_t r_off = size_t(rb >> 1);
        const int prime_n = std::min(sa.n_tot, 16);
        for (int k = 0; k < prime_n; ++k) {
            _mm_prefetch(reinterpret_cast<const char *>(W_col + size_t(acols[k]) * col_stride + r_off), _MM_HINT_NTA);
        }
        for (int gi = 0; gi < sa.n_grp; ++gi) {
            const auto & g = sa.grps[size_t(gi)];
            const uint8_t * ap = A_col + size_t(g.fb) * size_t(rows) + size_t(rb);
            if (gi + 2 < sa.n_grp) {
                const uint8_t * apn = A_col + size_t(sa.grps[size_t(gi + 2)].fb) * size_t(rows) + size_t(rb);
                _mm_prefetch(reinterpret_cast<const char *>(apn), _MM_HINT_NTA);
                _mm_prefetch(reinterpret_cast<const char *>(apn + 64), _MM_HINT_NTA);
            }
            const int end = g.beg + g.cnt;
            const __m256 sc0 = e8m0_8_avx2(ap + 0, one_i),   sc1 = e8m0_8_avx2(ap + 8, one_i);
            const __m256 sc2 = e8m0_8_avx2(ap + 16, one_i),  sc3 = e8m0_8_avx2(ap + 24, one_i);
            const __m256 sc4 = e8m0_8_avx2(ap + 32, one_i),  sc5 = e8m0_8_avx2(ap + 40, one_i);
            const __m256 sc6 = e8m0_8_avx2(ap + 48, one_i),  sc7 = e8m0_8_avx2(ap + 56, one_i);
            const __m256 sc8 = e8m0_8_avx2(ap + 64, one_i),  sc9 = e8m0_8_avx2(ap + 72, one_i);
            const __m256 sca = e8m0_8_avx2(ap + 80, one_i),  scb = e8m0_8_avx2(ap + 88, one_i);
            const __m256 scc = e8m0_8_avx2(ap + 96, one_i),  scd = e8m0_8_avx2(ap + 104, one_i);
            const __m256 sce = e8m0_8_avx2(ap + 112, one_i), scf = e8m0_8_avx2(ap + 120, one_i);
            int ai = g.beg;
            while (ai < end) {
                const int ce = std::min(end, ai + 10);
                __m256i s0[N], s1[N], s2[N], s3[N], s4[N], s5[N], s6[N], s7[N];
                for (int j = 0; j < N; ++j) {
                    s0[j] = zero_i; s1[j] = zero_i; s2[j] = zero_i; s3[j] = zero_i;
                    s4[j] = zero_i; s5[j] = zero_i; s6[j] = zero_i; s7[j] = zero_i;
                }
                for (; ai + 2 <= ce; ai += 2) {
                    if (ai + 17 < sa.n_tot) {
                        _mm_prefetch(reinterpret_cast<const char *>(W_col + size_t(acols[ai + 16]) * col_stride + r_off), _MM_HINT_NTA);
                        _mm_prefetch(reinterpret_cast<const char *>(W_col + size_t(acols[ai + 17]) * col_stride + r_off), _MM_HINT_NTA);
                    }
                    const uint8_t * p0 = W_col + size_t(acols[ai]) * col_stride + r_off;
                    const uint8_t * p1 = W_col + size_t(acols[ai + 1]) * col_stride + r_off;
                    {
                        const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0));
                        const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p1));
                        const __m256i w0_l = _mm256_shuffle_epi8(lut256, _mm256_and_si256(q0, m4_256));
                        const __m256i w0_h = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(q0, 4), m4_256));
                        const __m256i w1_l = _mm256_shuffle_epi8(lut256, _mm256_and_si256(q1, m4_256));
                        const __m256i w1_h = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(q1, 4), m4_256));
                        const __m256i wl_lo = _mm256_unpacklo_epi8(w0_l, w1_l);
                        const __m256i wl_hi = _mm256_unpackhi_epi8(w0_l, w1_l);
                        const __m256i wh_lo = _mm256_unpacklo_epi8(w0_h, w1_h);
                        const __m256i wh_hi = _mm256_unpackhi_epi8(w0_h, w1_h);
                        for (int j = 0; j < N; ++j) {
                            const uint16_t pair_u = uint16_t(aq_base[j][ai]) | (uint16_t(aq_base[j][ai + 1]) << 8);
                            if (pair_u == 0) continue;
                            const __m256i av = _mm256_set1_epi16(short(pair_u));
                            s0[j] = _mm256_add_epi16(s0[j], _mm256_maddubs_epi16(av, wl_lo));
                            s1[j] = _mm256_add_epi16(s1[j], _mm256_maddubs_epi16(av, wl_hi));
                            s2[j] = _mm256_add_epi16(s2[j], _mm256_maddubs_epi16(av, wh_lo));
                            s3[j] = _mm256_add_epi16(s3[j], _mm256_maddubs_epi16(av, wh_hi));
                        }
                    }
                    {
                        const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0 + 32));
                        const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p1 + 32));
                        const __m256i w0_l = _mm256_shuffle_epi8(lut256, _mm256_and_si256(q0, m4_256));
                        const __m256i w0_h = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(q0, 4), m4_256));
                        const __m256i w1_l = _mm256_shuffle_epi8(lut256, _mm256_and_si256(q1, m4_256));
                        const __m256i w1_h = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(q1, 4), m4_256));
                        const __m256i wl_lo = _mm256_unpacklo_epi8(w0_l, w1_l);
                        const __m256i wl_hi = _mm256_unpackhi_epi8(w0_l, w1_l);
                        const __m256i wh_lo = _mm256_unpacklo_epi8(w0_h, w1_h);
                        const __m256i wh_hi = _mm256_unpackhi_epi8(w0_h, w1_h);
                        for (int j = 0; j < N; ++j) {
                            const uint16_t pair_u = uint16_t(aq_base[j][ai]) | (uint16_t(aq_base[j][ai + 1]) << 8);
                            if (pair_u == 0) continue;
                            const __m256i av = _mm256_set1_epi16(short(pair_u));
                            s4[j] = _mm256_add_epi16(s4[j], _mm256_maddubs_epi16(av, wl_lo));
                            s5[j] = _mm256_add_epi16(s5[j], _mm256_maddubs_epi16(av, wl_hi));
                            s6[j] = _mm256_add_epi16(s6[j], _mm256_maddubs_epi16(av, wh_lo));
                            s7[j] = _mm256_add_epi16(s7[j], _mm256_maddubs_epi16(av, wh_hi));
                        }
                    }
                }
                if (ai < ce) {
                    if (ai + 16 < sa.n_tot) {
                        _mm_prefetch(reinterpret_cast<const char *>(W_col + size_t(acols[ai + 16]) * col_stride + r_off), _MM_HINT_NTA);
                    }
                    const uint8_t * p0 = W_col + size_t(acols[ai]) * col_stride + r_off;
                    {
                        const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0));
                        const __m256i w0_l = _mm256_shuffle_epi8(lut256, _mm256_and_si256(q0, m4_256));
                        const __m256i w0_h = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(q0, 4), m4_256));
                        const __m256i wl_lo = _mm256_unpacklo_epi8(w0_l, zero_i);
                        const __m256i wl_hi = _mm256_unpackhi_epi8(w0_l, zero_i);
                        const __m256i wh_lo = _mm256_unpacklo_epi8(w0_h, zero_i);
                        const __m256i wh_hi = _mm256_unpackhi_epi8(w0_h, zero_i);
                        for (int j = 0; j < N; ++j) {
                            const uint16_t a0 = aq_base[j][ai];
                            if (a0 == 0) continue;
                            const __m256i av = _mm256_set1_epi16(short(a0));
                            s0[j] = _mm256_add_epi16(s0[j], _mm256_maddubs_epi16(av, wl_lo));
                            s1[j] = _mm256_add_epi16(s1[j], _mm256_maddubs_epi16(av, wl_hi));
                            s2[j] = _mm256_add_epi16(s2[j], _mm256_maddubs_epi16(av, wh_lo));
                            s3[j] = _mm256_add_epi16(s3[j], _mm256_maddubs_epi16(av, wh_hi));
                        }
                    }
                    {
                        const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0 + 32));
                        const __m256i w0_l = _mm256_shuffle_epi8(lut256, _mm256_and_si256(q0, m4_256));
                        const __m256i w0_h = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(q0, 4), m4_256));
                        const __m256i wl_lo = _mm256_unpacklo_epi8(w0_l, zero_i);
                        const __m256i wl_hi = _mm256_unpackhi_epi8(w0_l, zero_i);
                        const __m256i wh_lo = _mm256_unpacklo_epi8(w0_h, zero_i);
                        const __m256i wh_hi = _mm256_unpackhi_epi8(w0_h, zero_i);
                        for (int j = 0; j < N; ++j) {
                            const uint16_t a0 = aq_base[j][ai];
                            if (a0 == 0) continue;
                            const __m256i av = _mm256_set1_epi16(short(a0));
                            s4[j] = _mm256_add_epi16(s4[j], _mm256_maddubs_epi16(av, wl_lo));
                            s5[j] = _mm256_add_epi16(s5[j], _mm256_maddubs_epi16(av, wl_hi));
                            s6[j] = _mm256_add_epi16(s6[j], _mm256_maddubs_epi16(av, wh_lo));
                            s7[j] = _mm256_add_epi16(s7[j], _mm256_maddubs_epi16(av, wh_hi));
                        }
                    }
                    ++ai;
                }
                for (int j = 0; j < N; ++j) {
                    const __m256 asc = _mm256_set1_ps(g.a_sc[j]);
                    sparse_flush64_sc_f32(out[j],      sc0, sc1, sc2, sc3, sc4, sc5, sc6, sc7, asc, s0[j], s1[j], s2[j], s3[j]);
                    sparse_flush64_sc_f32(out[j] + 64, sc8, sc9, sca, scb, scc, scd, sce, scf, asc, s4[j], s5[j], s6[j], s7[j]);
                }
            }
        }
        for (int j = 0; j < N; ++j) std::memcpy(y[j] + (rb - r0), out[j], sizeof(out[j]));
    }
    // Tail strips (< 128 remaining rows, multiples of 32).
    for (; rb < r1; rb += 32) {
        alignas(32) float out[N][32];
        for (int j = 0; j < N; ++j) std::memset(out[j], 0, sizeof(out[j]));
        const size_t r_off = size_t(rb >> 1);
        for (int gi = 0; gi < sa.n_grp; ++gi) {
            const auto & g = sa.grps[size_t(gi)];
            const uint8_t * ap = A_col + size_t(g.fb) * size_t(rows) + size_t(rb);
            const int end = g.beg + g.cnt;
            int ai = g.beg;
            while (ai < end) {
                const int ce = std::min(end, ai + 10);
                __m256i s_lo[N], s_hi[N];
                for (int j = 0; j < N; ++j) {
                    s_lo[j] = zero_i; s_hi[j] = zero_i;
                }
                for (; ai + 2 <= ce; ai += 2) {
                    const __m128i q0 = _mm_loadu_si128(
                        reinterpret_cast<const __m128i *>(W_col + size_t(acols[ai]) * col_stride + r_off));
                    const __m128i q1 = _mm_loadu_si128(
                        reinterpret_cast<const __m128i *>(W_col + size_t(acols[ai + 1]) * col_stride + r_off));
                    const __m128i w0_lo = _mm_shuffle_epi8(lut, _mm_and_si128(q0, m4));
                    const __m128i w0_hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q0, 4), m4));
                    const __m128i w1_lo = _mm_shuffle_epi8(lut, _mm_and_si128(q1, m4));
                    const __m128i w1_hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q1, 4), m4));
                    const __m256i w_lo_pair =
                        _mm256_set_m128i(_mm_unpackhi_epi8(w0_lo, w1_lo), _mm_unpacklo_epi8(w0_lo, w1_lo));
                    const __m256i w_hi_pair =
                        _mm256_set_m128i(_mm_unpackhi_epi8(w0_hi, w1_hi), _mm_unpacklo_epi8(w0_hi, w1_hi));
                    for (int j = 0; j < N; ++j) {
                        const uint16_t pair_u =
                            uint16_t(aq_base[j][ai]) | (uint16_t(aq_base[j][ai + 1]) << 8);
                        if (pair_u == 0) continue;
                        const __m256i av = _mm256_set1_epi16(short(pair_u));
                        s_lo[j] = _mm256_add_epi16(s_lo[j], _mm256_maddubs_epi16(av, w_lo_pair));
                        s_hi[j] = _mm256_add_epi16(s_hi[j], _mm256_maddubs_epi16(av, w_hi_pair));
                    }
                }
                if (ai < ce) {
                    const __m128i q0 = _mm_loadu_si128(
                        reinterpret_cast<const __m128i *>(W_col + size_t(acols[ai]) * col_stride + r_off));
                    const __m256i w_lo16 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(q0, m4)));
                    const __m256i w_hi16 =
                        _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q0, 4), m4)));
                    for (int j = 0; j < N; ++j) {
                        const uint16_t a0 = aq_base[j][ai];
                        if (a0 == 0) continue;
                        const __m256i av = _mm256_set1_epi16(short(a0));
                        s_lo[j] = _mm256_add_epi16(s_lo[j], _mm256_mullo_epi16(av, w_lo16));
                        s_hi[j] = _mm256_add_epi16(s_hi[j], _mm256_mullo_epi16(av, w_hi16));
                    }
                    ++ai;
                }
                const __m256 s0v = e8m0_8_avx2(ap + 0, one_i);
                const __m256 s1v = e8m0_8_avx2(ap + 8, one_i);
                const __m256 s2v = e8m0_8_avx2(ap + 16, one_i);
                const __m256 s3v = e8m0_8_avx2(ap + 24, one_i);
                for (int j = 0; j < N; ++j) {
                    const __m256 asc = _mm256_set1_ps(g.a_sc[j]);
                    _mm256_store_ps(out[j] + 0,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(s_lo[j]))), _mm256_mul_ps(s0v, asc), _mm256_load_ps(out[j] + 0)));
                    _mm256_store_ps(out[j] + 8,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(s_lo[j], 1))), _mm256_mul_ps(s1v, asc), _mm256_load_ps(out[j] + 8)));
                    _mm256_store_ps(out[j] + 16, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(s_hi[j]))), _mm256_mul_ps(s2v, asc), _mm256_load_ps(out[j] + 16)));
                    _mm256_store_ps(out[j] + 24, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(s_hi[j], 1))), _mm256_mul_ps(s3v, asc), _mm256_load_ps(out[j] + 24)));
                }
            }
        }
        for (int j = 0; j < N; ++j) std::memcpy(y[j] + (rb - r0), out[j], sizeof(out[j]));
    }
}
#endif

void mxfp4_col_sparse_scalar(const uint8_t * W_col, const uint8_t * A_col, int rows, int cols,
                             const SparseMxfp4Act & sa, int r0, int r1, float * const * y) {
    const int n = sa.n;
    const size_t col_stride = size_t(rows >> 1);
    for (int j = 0; j < n; ++j) std::memset(y[j], 0, size_t(r1 - r0) * sizeof(float));
    for (int gi = 0; gi < sa.n_grp; ++gi) {
        const auto & g = sa.grps[size_t(gi)];
        const uint8_t * ap = A_col + size_t(g.fb) * size_t(rows);
        for (int r = r0; r < r1; r += 32) {
            const size_t r_off = size_t(r >> 1);
            int32_t acc[SparseMxfp4Act::kMaxN][32]{};
            for (int ai = g.beg; ai < g.beg + g.cnt; ++ai) {
                const uint8_t * cp = W_col + size_t(sa.acols[size_t(ai)]) * col_stride + r_off;
                for (int j = 0; j < n; ++j) {
                    const int32_t a = int32_t(sa.aq[size_t(j) * size_t(cols) + size_t(ai)]);
                    if (a == 0) continue;
                    for (int i = 0; i < 16; ++i) {
                        const uint8_t b = cp[i];
                        acc[j][i] += a * int32_t(kMxfp4Codes[b & 0x0Fu]);
                        acc[j][16 + i] += a * int32_t(kMxfp4Codes[b >> 4]);
                    }
                }
            }
            for (int i = 0; i < 32; ++i) {
                const float sc = mxfp4_scales[ap[r + i]];
                for (int j = 0; j < n; ++j) {
                    y[j][(r - r0) + i] += (sc * g.a_sc[j]) * float(acc[j][i]);
                }
            }
        }
    }
}

}  // namespace

void mxfp4_raw_to_col_rows(const uint8_t * raw_slice, int total_rows, int cols, int r0, int r1,
                           uint8_t * dst_w, uint8_t * dst_aux) {
    if (!raw_slice || !dst_w || !dst_aux || total_rows <= 0 || cols <= 0 ||
        (total_rows & 31) || (cols & 31) || r0 < 0 || r1 > total_rows || r0 >= r1 || (r0 & 31) || (r1 & 31)) {
        throw std::invalid_argument("cpu_kquant: invalid mxfp4_raw_to_col_rows arguments");
    }
#ifdef TQ_KQ_X86
    if (have_avx2()) {
        mxfp4_raw_to_col_rows_avx2(raw_slice, total_rows, cols, r0, r1, dst_w, dst_aux);
        return;
    }
#endif
    mxfp4_raw_to_col_rows_scalar(raw_slice, total_rows, cols, r0, r1, dst_w, dst_aux);
}

void mxfp4_raw_to_col(const uint8_t * raw, int rows, int cols, uint8_t * dst_w, uint8_t * dst_aux) {
    mxfp4_raw_to_col_rows(raw, rows, cols, 0, rows, dst_w, dst_aux);
}

void build_sparse_mxfp4_act(int n, int cols, const float * const * act, SparseMxfp4Act & out) {
    if (n <= 0 || n > SparseMxfp4Act::kMaxN || cols <= 0 || (cols & 31) || !act)
        throw std::invalid_argument("cpu_kquant: invalid build_sparse_mxfp4_act arguments");
    const int groups = cols >> 5;
    out.n = n;
    out.cols = cols;
    if (int(out.grps.size()) < groups) out.grps.resize(size_t(groups));
    if (int(out.acols.size()) < cols) out.acols.resize(size_t(cols));
    const size_t need_aq = size_t(n) * size_t(cols);
    if (out.aq.size() < need_aq) out.aq.resize(need_aq);

#ifdef TQ_KQ_X86
    const bool use_avx2 = have_avx2();
#endif
    int n_grp = 0;
    int n_tot = 0;
    for (int fb = 0; fb < groups; ++fb) {
        const int beg = n_tot;
        float amax[SparseMxfp4Act::kMaxN]{};
        bool finite[SparseMxfp4Act::kMaxN];
        for (int j = 0; j < n; ++j) finite[j] = true;
#ifdef TQ_KQ_X86
        if (use_avx2) {
            uint32_t any_mask = 0u;
            const int fbase = fb << 5;
            for (int j = 0; j < n; ++j) {
                any_mask |= scan_sparse_group32_avx2(act[j] + fbase, amax[j], finite[j]);
            }
            if (any_mask == 0u) continue;
            uint32_t m = any_mask;
            while (m) {
                const int c = std::countr_zero(m);
                out.acols[size_t(n_tot++)] = fbase + c;
                m &= (m - 1u);
            }
        } else
#endif
        {
            for (int c = 0; c < 32; ++c) {
                const int f = (fb << 5) + c;
                bool any = false;
                for (int j = 0; j < n; ++j) {
                    const float v = act[j][f];
                    if (!std::isfinite(v)) {
                        finite[j] = false;
                    } else if (v > 0.0f) {
                        any = true;
                        if (v > amax[j]) amax[j] = v;
                    }
                }
                if (any) out.acols[size_t(n_tot++)] = f;
            }
            if (n_tot == beg) continue;
        }
        auto & g = out.grps[size_t(n_grp++)];
        g.fb = fb;
        g.beg = beg;
        g.cnt = n_tot - beg;
        for (int j = 0; j < n; ++j) {
            uint8_t * aqj = out.aq.data() + size_t(j) * size_t(cols);
            if (!finite[j] || !(amax[j] > 0.0f)) {
                g.a_sc[j] = 0.0f;
                std::memset(aqj + beg, 0, size_t(g.cnt));
                continue;
            }
            const float d = amax[j] * (1.0f / 255.0f);
            if (!(d > 0.0f)) {
                g.a_sc[j] = 0.0f;
                std::memset(aqj + beg, 0, size_t(g.cnt));
                continue;
            }
            g.a_sc[j] = d;
            const bool normal_d = d >= std::numeric_limits<float>::min();
            const float inv = normal_d ? (1.0f / d) : 0.0f;
            for (int ai = beg; ai < n_tot; ++ai) {
                const float v = act[j][out.acols[size_t(ai)]];
                if (!(v > 0.0f)) {
                    aqj[ai] = 0u;
                } else {
                    const int q = normal_d ? int(v * inv + 0.5f) : int(std::lrint(double(v) / double(d)));
                    aqj[ai] = uint8_t(std::clamp(q, 0, 255));
                }
            }
        }
    }
    out.n_grp = n_grp;
    out.n_tot = n_tot;
}

void mxfp4_col_sparse_matmul(const uint8_t * W_col, const uint8_t * A_col, int rows, int cols,
                             const SparseMxfp4Act & sa, int r0, int r1, float * const * y) {
    if (!W_col || !A_col || !y || rows <= 0 || cols <= 0 || (rows & 31) || (cols & 31) ||
        r0 < 0 || r1 > rows || r0 >= r1 || (r0 & 31) || (r1 & 31) ||
        sa.n <= 0 || sa.n > SparseMxfp4Act::kMaxN || sa.cols != cols) {
        throw std::invalid_argument("cpu_kquant: invalid mxfp4_col_sparse_matmul arguments");
    }
    if (sa.n_grp == 0) {
        for (int j = 0; j < sa.n; ++j) std::memset(y[j], 0, size_t(r1 - r0) * sizeof(float));
        return;
    }
#ifdef TQ_KQ_X86
    if (have_avx2()) {
        switch (sa.n) {
            case 1: mxfp4_col_sparse_avx2_n1(W_col, A_col, rows, cols, sa, r0, r1, y[0]); return;
            case 2: mxfp4_col_sparse_avx2<2>(W_col, A_col, rows, cols, sa, r0, r1, y); return;
            case 3: mxfp4_col_sparse_avx2<3>(W_col, A_col, rows, cols, sa, r0, r1, y); return;
            case 4: mxfp4_col_sparse_avx2<4>(W_col, A_col, rows, cols, sa, r0, r1, y); return;
            default: break;
        }
    }
#endif
    mxfp4_col_sparse_scalar(W_col, A_col, rows, cols, sa, r0, r1, y);
}

void mxfp4_split_matmul_fma(const uint8_t * W, const uint8_t * aux, int cols, const Xq * const * x,
                            int m, int r0, int r1, float * const * y) {
    if (m <= 0 || r0 >= r1) return;
    if (!W || !aux || !x || !y) throw std::invalid_argument("cpu_kquant: null pointer in mxfp4_split_matmul_fma");
#ifdef TQ_KQ_X86
    bool fast_ok = have_avx2() && cols > 0 && (cols & 255) == 0 && cols <= 8192;
    for (int j = 0; fast_ok && j < m; ++j) {
        if (!x[j] || x[j]->block != 32 || int(x[j]->q.size()) < cols || int(x[j]->d.size()) < cols / 32)
            fast_ok = false;
    }
    if (fast_ok) {
        int j = 0;
        for (; j + 6 <= m; j += 6) mxfp4_split_rows_fma_avx2<6>(W, aux, cols, x + j, r0, r1, y + j);
        if (m - j == 5) { mxfp4_split_rows_fma_avx2<5>(W, aux, cols, x + j, r0, r1, y + j); return; }
        if (m - j == 4) { mxfp4_split_rows_fma_avx2<4>(W, aux, cols, x + j, r0, r1, y + j); return; }
        if (m - j == 3) { mxfp4_split_rows_fma_avx2<3>(W, aux, cols, x + j, r0, r1, y + j); return; }
        if (m - j == 2) { mxfp4_split_rows_fma_avx2<2>(W, aux, cols, x + j, r0, r1, y + j); return; }
        if (j < m) mxfp4_split_rows_fma_avx2<1>(W, aux, cols, x + j, r0, r1, y + j);
        return;
    }
#endif
    kq_matmul(kMxfp4Split, W, aux, cols, x, m, r0, r1, y);
}

}}  // namespace tqllm::cpu
