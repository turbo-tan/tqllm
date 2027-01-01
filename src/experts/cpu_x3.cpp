// CPU exact matvec / matmul for X3 (EXL3 mul1 trellis) expert projections (see cpu_x3.hpp).
#include "cpu_x3.hpp"
#include "x3_record.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include <immintrin.h>
#define TQ_X3_X86 1
#endif

namespace tqllm { namespace cpu {
namespace {

constexpr float kHadRScale = 0.08838834764831845f;  // 1 / sqrt(128)
constexpr uint32_t kMul1Const = 0x83DCD12Du;

inline float h2f(uint16_t h) {
    const uint32_t s = uint32_t(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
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

inline float k_mul1_inv() { return h2f(0x1eeeu); }   // 1/147.7 in fp16
inline float k_mul1_bias() { return h2f(0xc931u); }  // -10.39 in fp16

inline uint32_t fshift(uint32_t b, uint32_t a, int s) {
    return uint32_t(((uint64_t(a) << 32) | uint64_t(b)) >> s);
}

inline void had128_scalar(float * v) {
    for (int step = 1; step < 128; step <<= 1) {
        for (int base = 0; base < 128; base += step * 2) {
            for (int j = 0; j < step; ++j) {
                const float a = v[base + j];
                const float b = v[base + step + j];
                v[base + j] = a + b;
                v[base + step + j] = a - b;
            }
        }
    }
    for (int i = 0; i < 128; ++i) v[i] *= kHadRScale;
}

// Mirrors src/formats/weight/x3/codec_mul1.cuh mul1_extract8<KH> bit-for-bit for all KH in [2..12] and 16.
inline void ext4_frac(const uint32_t * ptr, int ka, int e, uint32_t & x0, uint32_t & x1, uint32_t & x2, uint32_t & x3) {
    const int p = 2 * ka + 1;
    const int nw = 8 * ka + 4;
    const int i2 = (e - 1) >> 5;
    const int i1 = i2 == 0 ? nw - 1 : i2 - 1;
    const uint64_t v = (uint64_t(ptr[i1]) << 32) | uint64_t(ptr[i2]);
    const int s = ((i2 + 1) << 5) - e;
    x3 = uint32_t(v >> s) & 0xffffu;
    x2 = uint32_t(v >> (s + ka + 1)) & 0xffffu;
    x1 = uint32_t(v >> (s + p)) & 0xffffu;
    x0 = uint32_t(v >> (s + p + ka + 1)) & 0xffffu;
}

inline void dq4_int(const uint32_t * ptr, int bits, int t_offset, uint32_t * w) {
    const uint32_t words = uint32_t(bits * 256 / 32);
    const int b0 = (t_offset + 257) * bits - 16;
    const int b2 = b0 + 3 * bits + 16;
    const int i0 = b0 / 32, i2 = (b2 - 1) / 32;
    const int s2 = (i2 + 1) * 32 - b2;
    const uint32_t a = ptr[uint32_t(i0) % words];
    const uint32_t b = ptr[uint32_t(i2) % words];
    w[3] = fshift(b, a, s2) & 0xffffu;
    w[2] = fshift(b, a, s2 + bits) & 0xffffu;
    w[1] = fshift(b, a, s2 + bits * 2) & 0xffffu;
    w[0] = fshift(b, a, s2 + bits * 3) & 0xffffu;
}

inline void mul1_extract8_generic(const uint32_t * ptr, int kh, int t_offset, uint32_t (&w)[8]) {
    if (kh & 1) {
        const int ka = (kh - 1) / 2;
        const int p = 2 * ka + 1;
        const int e = (t_offset >> 3) * (4 * p);
        ext4_frac(ptr, ka, e + 2 * p, w[0], w[1], w[2], w[3]);
        ext4_frac(ptr, ka, e + 4 * p, w[4], w[5], w[6], w[7]);
        return;
    }
    const int bits = kh / 2;
    if (bits == 5 || bits == 6 || bits == 8) {
        dq4_int(ptr, bits, t_offset, w);
        dq4_int(ptr, bits, t_offset + 4, w + 4);
    } else if (bits == 1) {
        const uint32_t i1 = uint32_t(t_offset) >> 5;
        const uint32_t i0 = (i1 + 7u) & 7u;
        const uint32_t b = fshift(ptr[i1], ptr[i0], (~t_offset) & 24);
        for (int q = 0; q < 8; ++q) w[7 - q] = (b >> q) & 0xffffu;
    } else if (bits == 2) {
        const uint32_t i1 = uint32_t(t_offset) >> 4;
        const uint32_t i0 = (i1 + 15u) & 15u;
        const uint32_t b = fshift(ptr[i1], ptr[i0], ((~t_offset) & 8) << 1);
        for (int q = 0; q < 8; ++q) w[7 - q] = (b >> (2 * q)) & 0xffffu;
    } else if (bits == 4) {
        const uint32_t i1 = uint32_t(t_offset) >> 3;
        const uint32_t i0 = (i1 + 31u) & 31u;
        const uint32_t a = ptr[i0], b = ptr[i1];
        const uint32_t s = fshift(b, a, 20);
        w[7] = b & 0xffffu;
        w[6] = (b >> 4) & 0xffffu;
        w[5] = (b >> 8) & 0xffffu;
        w[4] = (b >> 12) & 0xffffu;
        w[3] = (b >> 16) & 0xffffu;
        w[2] = s & 0xffffu;
        w[1] = (s >> 4) & 0xffffu;
        w[0] = (s >> 8) & 0xffffu;
    } else {  // bits == 3
        const int b1 = (t_offset + 257) * 3;
        const int b0 = b1 - 16;
        const int b2 = b1 + 21;
        const int i0r = b0 / 32, i2r = (b2 - 1) / 32;
        const int s2 = (i2r + 1) * 32 - b2;
        const uint32_t a = ptr[uint32_t(i0r) % 24u];
        const uint32_t b = ptr[uint32_t(i2r) % 24u];
        const uint32_t v1 = fshift(b, a, s2);
        const uint32_t v0 = fshift(b, a, s2 + 12);
        w[7] = v1 & 0xffffu;
        w[6] = (v1 >> 3) & 0xffffu;
        w[5] = (v1 >> 6) & 0xffffu;
        w[4] = (v1 >> 9) & 0xffffu;
        w[3] = v0 & 0xffffu;
        w[2] = (v0 >> 3) & 0xffffu;
        w[1] = (v0 >> 6) & 0xffffu;
        w[0] = (v0 >> 9) & 0xffffu;
    }
}

void x3_matmul_kslice_scalar_range(const X3BodyView & w, const float * const * xh_slice, int tok0, int m,
                                   int kt0_all, int kt_beg, int kt_end, int nt_lo, int nt_hi,
                                   float * const * acc_ptrs, bool zero_first) {
    const int words = 8 * w.kh;
    const int tiles_n = w.rows / 16;
    const size_t tstride = size_t(tiles_n) * size_t(words);
    const size_t n_rows = size_t(nt_hi - nt_lo) * 16u;
    if (zero_first) {
        for (int t = 0; t < m; ++t) std::fill_n(acc_ptrs[tok0 + t], n_rows, 0.0f);
    }
    for (int kt = kt_beg; kt < kt_end; ++kt) {
        const uint16_t * tptr = w.trellis + size_t(kt) * tstride + size_t(nt_lo) * size_t(words);
        for (int nt = nt_lo; nt < nt_hi; ++nt) {
            const uint32_t * tile = reinterpret_cast<const uint32_t *>(tptr);
            const size_t dst_off = size_t(nt - nt_lo) * 16u;
            for (int lane = 0; lane < 32; ++lane) {
                uint32_t win[8];
                mul1_extract8_generic(tile, w.kh, lane * 8, win);
                const int c = lane >> 2;
                const int rp = lane & 3;
                const int r0 = rp * 2, r1 = rp * 2 + 1, r2 = rp * 2 + 8, r3 = rp * 2 + 9;
                float bs[8];
                for (int q = 0; q < 8; ++q) {
                    const uint32_t p = win[q] * kMul1Const;
                    bs[q] = float((p & 255u) + ((p >> 8) & 255u) + ((p >> 16) & 255u) + (p >> 24));
                }
                for (int t = 0; t < m; ++t) {
                    const float * xk = xh_slice[tok0 + t] + size_t(kt - kt0_all) * 16u;
                    const float s0 = bs[0] * xk[r0] + bs[1] * xk[r1] + bs[2] * xk[r2] + bs[3] * xk[r3];
                    const float s1 = bs[4] * xk[r0] + bs[5] * xk[r1] + bs[6] * xk[r2] + bs[7] * xk[r3];
                    acc_ptrs[tok0 + t][dst_off + size_t(c)] += s0;
                    acc_ptrs[tok0 + t][dst_off + size_t(c + 8)] += s1;
                }
            }
            tptr += words;
        }
    }
}

#ifdef TQ_X3_X86

bool have_avx2() {
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return ok;
}

bool have_f16c() {
    static const bool ok = have_avx2() && __builtin_cpu_supports("f16c");
    return ok;
}

__attribute__((target("avx2,fma")))
inline void reduce_scale_band128_avx2(const float * const * slice_accs, int n_slices, int base,
                                      float kinv, float xbias, float * y_blk) {
    const __m256 vk = _mm256_set1_ps(kinv);
    const __m256 vb = _mm256_set1_ps(xbias);
    for (int i = 0; i < 128; i += 8) {
        __m256 sum = _mm256_loadu_ps(slice_accs[0] + base + i);
        for (int s = 1; s < n_slices; ++s)
            sum = _mm256_add_ps(sum, _mm256_loadu_ps(slice_accs[s] + base + i));
        _mm256_storeu_ps(y_blk + i, _mm256_fmadd_ps(sum, vk, vb));
    }
}

__attribute__((target("avx2,fma,f16c")))
inline void mul_f16_scale128_avx2(const float * src, const uint16_t * hscale, float * dst) {
    for (int i = 0; i < 128; i += 8) {
        const __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(hscale + i));
        const __m256 f8 = _mm256_cvtph_ps(h8);
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(src + i), f8));
    }
}

__attribute__((target("avx2,fma")))
inline void had128_avx2(float * v) {
    for (int i = 0; i < 128; i += 4) {
        const float v0 = v[i], v1 = v[i + 1], v2 = v[i + 2], v3 = v[i + 3];
        const float s0 = v0 + v1, d0 = v0 - v1;
        const float s1 = v2 + v3, d1 = v2 - v3;
        v[i] = s0 + s1;
        v[i + 1] = d0 + d1;
        v[i + 2] = s0 - s1;
        v[i + 3] = d0 - d1;
    }
    for (int i = 0; i < 128; i += 8) {
        const __m128 a = _mm_loadu_ps(v + i);
        const __m128 b = _mm_loadu_ps(v + i + 4);
        _mm_storeu_ps(v + i, _mm_add_ps(a, b));
        _mm_storeu_ps(v + i + 4, _mm_sub_ps(a, b));
    }
    for (int step = 8; step < 128; step <<= 1) {
        for (int base = 0; base < 128; base += step * 2) {
            for (int j = 0; j < step; j += 8) {
                const __m256 a = _mm256_loadu_ps(v + base + j);
                const __m256 b = _mm256_loadu_ps(v + base + step + j);
                _mm256_storeu_ps(v + base + j, _mm256_add_ps(a, b));
                _mm256_storeu_ps(v + base + step + j, _mm256_sub_ps(a, b));
            }
        }
    }
    const __m256 vs = _mm256_set1_ps(kHadRScale);
    for (int i = 0; i < 128; i += 8) {
        _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(v + i), vs));
    }
}

__attribute__((target("avx2,fma")))
inline void reduce_acc8_avx2(const __m256 acc[8], float kinv, float xbias, float * out16) {
    for (int c = 0; c < 8; ++c) {
        const __m128 lo = _mm256_castps256_ps128(acc[c]);
        const __m128 hi = _mm256_extractf128_ps(acc[c], 1);
        const __m128 lo1 = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
        const __m128 lo2 = _mm_add_ss(lo1, _mm_shuffle_ps(lo1, lo1, 1));
        const __m128 hi1 = _mm_add_ps(hi, _mm_movehl_ps(hi, hi));
        const __m128 hi2 = _mm_add_ss(hi1, _mm_shuffle_ps(hi1, hi1, 1));
        out16[c] = _mm_cvtss_f32(lo2) * kinv + xbias;
        out16[c + 8] = _mm_cvtss_f32(hi2) * kinv + xbias;
    }
}

__attribute__((target("avx2,fma"), always_inline))
inline __m256 mul1_f32_avx2(__m256i idx8, __m256i mul_c, __m256i ones8, __m256i ones16) {
    const __m256i prod = _mm256_mullo_epi32(idx8, mul_c);
    const __m256i s16 = _mm256_maddubs_epi16(prod, ones8);
    const __m256i s32 = _mm256_madd_epi16(s16, ones16);
    return _mm256_cvtepi32_ps(s32);
}

// Extract one 8-weight vector for (c, rp) directly into an AVX2 float vector (keeps register pressure <= 15 YMM).
template <int KH_SPEC>
__attribute__((target("avx2,fma"), always_inline))
inline __m256 decode_lane_avx2(const uint32_t * tile, int kh, int c, int rp, __m256i mul_c, __m256i ones8,
                               __m256i ones16, __m256i m16, __m256i sh) {
    if constexpr (KH_SPEC == 2) {  // 1.0 bpw: 8 uint32 words, 1 word per c-group
        const uint32_t u = fshift(tile[c], tile[(c + 7) & 7], 24 - 8 * rp);
        return mul1_f32_avx2(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(int(u)), sh), m16),
                             mul_c, ones8, ones16);
    } else if constexpr (KH_SPEC == 4) {  // 2.0 bpw: 16 uint32 words, 2 words per c-group
        uint32_t u;
        if (rp == 0) {
            const uint32_t wp = tile[c == 0 ? 15 : (2 * c - 1)];
            u = (wp << 16) | (tile[2 * c] >> 16);
        } else if (rp == 1) {
            u = tile[2 * c];
        } else if (rp == 2) {
            u = (tile[2 * c] << 16) | (tile[2 * c + 1] >> 16);
        } else {
            u = tile[2 * c + 1];
        }
        return mul1_f32_avx2(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(int(u)), sh), m16),
                             mul_c, ones8, ones16);
    } else if constexpr (KH_SPEC == 6) {  // 3.0 bpw: 24 uint32 words, 3 words per c-group
        uint32_t lo, hi;
        if (rp == 0) {
            const uint64_t ab = (uint64_t(tile[c == 0 ? 23 : (3 * c - 1)]) << 32) | uint64_t(tile[3 * c]);
            lo = uint32_t(ab >> 20); hi = uint32_t(ab >> 8);
        } else if (rp == 1) {
            const uint64_t ab = (uint64_t(tile[3 * c]) << 32) | uint64_t(tile[3 * c + 1]);
            lo = uint32_t(ab >> 28); hi = uint32_t(ab >> 16);
        } else if (rp == 2) {
            const uint64_t ab = (uint64_t(tile[3 * c + 1]) << 32) | uint64_t(tile[3 * c + 2]);
            lo = uint32_t(ab >> 36); hi = uint32_t(ab >> 24);
        } else {
            const uint64_t ab = (uint64_t(tile[3 * c + 1]) << 32) | uint64_t(tile[3 * c + 2]);
            lo = uint32_t(ab >> 12); hi = uint32_t(ab);
        }
        const __m256i v = _mm256_set_m128i(_mm_set1_epi32(int(hi)), _mm_set1_epi32(int(lo)));
        return mul1_f32_avx2(_mm256_and_si256(_mm256_srlv_epi32(v, sh), m16), mul_c, ones8, ones16);
    } else if constexpr (KH_SPEC == 5) {  // 2.5 bpw: 20 uint32 words, 5 words per pair of c-groups (zero branches)
        const int base = 5 * (c >> 1);
        uint32_t lo, hi;
        if ((c & 1) == 0) {
            if (rp == 0) {
                const uint64_t ab = (uint64_t(tile[base == 0 ? 19 : (base - 1)]) << 32) | uint64_t(tile[base]);
                lo = uint32_t(ab >> 22); hi = uint32_t(ab >> 12);
            } else if (rp == 1) {
                const uint64_t ab0 = (uint64_t(tile[base == 0 ? 19 : (base - 1)]) << 32) | uint64_t(tile[base]);
                const uint64_t ab1 = (uint64_t(tile[base]) << 32) | uint64_t(tile[base + 1]);
                lo = uint32_t(ab0 >> 2); hi = uint32_t(ab1 >> 24);
            } else if (rp == 2) {
                const uint64_t ab1 = (uint64_t(tile[base]) << 32) | uint64_t(tile[base + 1]);
                lo = uint32_t(ab1 >> 14); hi = uint32_t(ab1 >> 4);
            } else {
                const uint64_t ab2 = (uint64_t(tile[base + 1]) << 32) | uint64_t(tile[base + 2]);
                lo = uint32_t(ab2 >> 26); hi = uint32_t(ab2 >> 16);
            }
        } else {
            if (rp == 0) {
                const uint64_t ab0 = (uint64_t(tile[base + 1]) << 32) | uint64_t(tile[base + 2]);
                const uint64_t ab1 = (uint64_t(tile[base + 2]) << 32) | uint64_t(tile[base + 3]);
                lo = uint32_t(ab0 >> 6); hi = uint32_t(ab1 >> 28);
            } else if (rp == 1) {
                const uint64_t ab1 = (uint64_t(tile[base + 2]) << 32) | uint64_t(tile[base + 3]);
                lo = uint32_t(ab1 >> 18); hi = uint32_t(ab1 >> 8);
            } else if (rp == 2) {
                const uint64_t ab2 = (uint64_t(tile[base + 3]) << 32) | uint64_t(tile[base + 4]);
                lo = uint32_t(ab2 >> 30); hi = uint32_t(ab2 >> 20);
            } else {
                const uint64_t ab2 = (uint64_t(tile[base + 3]) << 32) | uint64_t(tile[base + 4]);
                lo = uint32_t(ab2 >> 10); hi = uint32_t(ab2);
            }
        }
        const __m256i v = _mm256_set_m128i(_mm_set1_epi32(int(hi)), _mm_set1_epi32(int(lo)));
        return mul1_f32_avx2(_mm256_and_si256(_mm256_srlv_epi32(v, sh), m16), mul_c, ones8, ones16);
    } else if constexpr (KH_SPEC == 3 || KH_SPEC == 7 || KH_SPEC == 9) {
        // Odd half-integer bit widths (1.5, 2.5, 3.5, 4.5 bpw): 4*KH uint32 words per tile.
        // Each 4-weight half fits inside one uint32 shifted from a 64-bit word pair.
        constexpr int nw = 4 * KH_SPEC;
        auto load_half = [&](int e) -> uint32_t {
            const int i2 = (e - 1) >> 5;
            const int i1 = (i2 == 0) ? (nw - 1) : (i2 - 1);
            const uint64_t v = (uint64_t(tile[i1]) << 32) | uint64_t(tile[i2]);
            const int s = ((i2 + 1) << 5) - e;
            return uint32_t(v >> s);
        };
        const int e = (4 * c + rp) * (4 * KH_SPEC);
        const uint32_t lo = load_half(e + 2 * KH_SPEC);
        const uint32_t hi = load_half(e + 4 * KH_SPEC);
        const __m256i v = _mm256_set_m128i(_mm_set1_epi32(int(hi)), _mm_set1_epi32(int(lo)));
        return mul1_f32_avx2(_mm256_and_si256(_mm256_srlv_epi32(v, sh), m16), mul_c, ones8, ones16);
    } else if constexpr (KH_SPEC == 8) {  // 4.0 bpw: 32 uint32 words, 1 word per lane
        const uint32_t i1 = uint32_t(4 * c + rp);
        const uint32_t i0 = (i1 + 31u) & 31u;
        const uint32_t a = tile[i0], b = tile[i1];
        const uint32_t s = fshift(b, a, 20);
        const __m256i idx8 = _mm256_and_si256(
            _mm256_setr_epi32(int(s >> 8), int(s >> 4), int(s), int(b >> 16),
                              int(b >> 12), int(b >> 8), int(b >> 4), int(b)),
            m16);
        return mul1_f32_avx2(idx8, mul_c, ones8, ones16);
    } else {
        uint32_t win[8];
        mul1_extract8_generic(tile, kh, (4 * c + rp) * 8, win);
        return mul1_f32_avx2(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(win)), mul_c, ones8, ones16);
    }
}

template <int KH_SPEC>
__attribute__((target("avx2,fma"), always_inline))
inline __m256i kh_shift_vec() {
    if constexpr (KH_SPEC == 2) return _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    else if constexpr (KH_SPEC == 4) return _mm256_setr_epi32(14, 12, 10, 8, 6, 4, 2, 0);
    else if constexpr (KH_SPEC == 6) return _mm256_setr_epi32(9, 6, 3, 0, 9, 6, 3, 0);
    else if constexpr (KH_SPEC == 3) return _mm256_setr_epi32(5, 3, 2, 0, 5, 3, 2, 0);
    else if constexpr (KH_SPEC == 5) return _mm256_setr_epi32(8, 5, 3, 0, 8, 5, 3, 0);
    else if constexpr (KH_SPEC == 7) return _mm256_setr_epi32(11, 7, 4, 0, 11, 7, 4, 0);
    else if constexpr (KH_SPEC == 9) return _mm256_setr_epi32(14, 9, 5, 0, 14, 9, 5, 0);
    else return _mm256_setzero_si256();
}

__attribute__((target("avx2,fma"), always_inline))
inline __m256 fma_u32_avx2(uint32_t u, __m256 xv, __m256 acc, __m256i mul_c, __m256i ones8,
                           __m256i ones16, __m256i m16, __m256i sh) {
    const __m256i idx = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(int(u)), sh), m16);
    return _mm256_fmadd_ps(mul1_f32_avx2(idx, mul_c, ones8, ones16), xv, acc);
}

__attribute__((target("avx2,fma"), always_inline))
inline __m256 fma_lh_avx2(uint32_t lo, uint32_t hi, __m256 xv, __m256 acc, __m256i mul_c, __m256i ones8,
                          __m256i ones16, __m256i m16, __m256i sh, __m256i perm_lh) {
    const __m256i lh = _mm256_castsi128_si256(_mm_cvtsi64_si128(int64_t((uint64_t(hi) << 32) | uint64_t(lo))));
    const __m256i v = _mm256_permutevar8x32_epi32(lh, perm_lh);
    const __m256i idx = _mm256_and_si256(_mm256_srlv_epi32(v, sh), m16);
    return _mm256_fmadd_ps(mul1_f32_avx2(idx, mul_c, ones8, ones16), xv, acc);
}

// Zero-branch, zero-spill AVX2 decode+FMA for 4 consecutive c-groups (`c_base .. c_base+3`),
// keeping live YMM registers <= 15 (acc[0..3] + xv[0..3] + 5 constants + 2 temps).
template <int KH_SPEC>
__attribute__((target("avx2,fma"), always_inline))
inline void fma_4c_avx2(const uint32_t * tile, int kh, int c_base, const __m256 xv[4],
                        __m256i mul_c, __m256i ones8, __m256i ones16, __m256i m16,
                        __m256i sh, __m256i perm_lh, __m256 (&acc)[4]) {
    if constexpr (KH_SPEC == 4) {  // 2.0 bpw: 16 uint32 words, 2 words per c
        uint32_t wp = tile[c_base == 0 ? 15 : (2 * c_base - 1)];
        for (int ci = 0; ci < 4; ++ci) {
            const uint32_t w0 = tile[2 * (c_base + ci)];
            const uint32_t w1 = tile[2 * (c_base + ci) + 1];
            acc[ci] = fma_u32_avx2((wp << 16) | (w0 >> 16), xv[0], acc[ci], mul_c, ones8, ones16, m16, sh);
            acc[ci] = fma_u32_avx2(w0, xv[1], acc[ci], mul_c, ones8, ones16, m16, sh);
            acc[ci] = fma_u32_avx2((w0 << 16) | (w1 >> 16), xv[2], acc[ci], mul_c, ones8, ones16, m16, sh);
            acc[ci] = fma_u32_avx2(w1, xv[3], acc[ci], mul_c, ones8, ones16, m16, sh);
            wp = w1;
        }
    } else if constexpr (KH_SPEC == 5) {  // 2.5 bpw: 20 uint32 words, 5 words per pair of c-groups
        // Process two pairs: (c_base+0, c_base+1) and (c_base+2, c_base+3), zero branches.
        uint32_t wp = tile[c_base == 0 ? 19 : (5 * (c_base >> 1) - 1)];
        for (int p = 0; p < 2; ++p) {
            const int b = 5 * ((c_base >> 1) + p);
            const uint32_t w0 = tile[b + 0], w1 = tile[b + 1], w2 = tile[b + 2], w3 = tile[b + 3], w4 = tile[b + 4];
            const uint64_t ab0 = (uint64_t(wp) << 32) | uint64_t(w0);
            const uint64_t ab1 = (uint64_t(w0) << 32) | uint64_t(w1);
            const uint64_t ab2 = (uint64_t(w1) << 32) | uint64_t(w2);
            const uint64_t ab3 = (uint64_t(w2) << 32) | uint64_t(w3);
            const uint64_t ab4 = (uint64_t(w3) << 32) | uint64_t(w4);
            // Even c = c_base + 2*p
            acc[2 * p] = fma_lh_avx2(uint32_t(ab0 >> 22), uint32_t(ab0 >> 12), xv[0], acc[2 * p], mul_c, ones8, ones16, m16, sh, perm_lh);
            acc[2 * p] = fma_lh_avx2(uint32_t(ab0 >> 2),  uint32_t(ab1 >> 24), xv[1], acc[2 * p], mul_c, ones8, ones16, m16, sh, perm_lh);
            acc[2 * p] = fma_lh_avx2(uint32_t(ab1 >> 14), uint32_t(ab1 >> 4),  xv[2], acc[2 * p], mul_c, ones8, ones16, m16, sh, perm_lh);
            acc[2 * p] = fma_lh_avx2(uint32_t(ab2 >> 26), uint32_t(ab2 >> 16), xv[3], acc[2 * p], mul_c, ones8, ones16, m16, sh, perm_lh);
            // Odd c = c_base + 2*p + 1
            acc[2 * p + 1] = fma_lh_avx2(uint32_t(ab2 >> 6),  uint32_t(ab3 >> 28), xv[0], acc[2 * p + 1], mul_c, ones8, ones16, m16, sh, perm_lh);
            acc[2 * p + 1] = fma_lh_avx2(uint32_t(ab3 >> 18), uint32_t(ab3 >> 8),  xv[1], acc[2 * p + 1], mul_c, ones8, ones16, m16, sh, perm_lh);
            acc[2 * p + 1] = fma_lh_avx2(uint32_t(ab4 >> 30), uint32_t(ab4 >> 20), xv[2], acc[2 * p + 1], mul_c, ones8, ones16, m16, sh, perm_lh);
            acc[2 * p + 1] = fma_lh_avx2(uint32_t(ab4 >> 10), uint32_t(ab4),       xv[3], acc[2 * p + 1], mul_c, ones8, ones16, m16, sh, perm_lh);
            wp = w4;
        }
    } else if constexpr (KH_SPEC == 6) {  // 3.0 bpw: 24 uint32 words, 3 words per c
        uint32_t wp = tile[c_base == 0 ? 23 : (3 * c_base - 1)];
        for (int ci = 0; ci < 4; ++ci) {
            const int b = 3 * (c_base + ci);
            const uint32_t w0 = tile[b + 0], w1 = tile[b + 1], w2 = tile[b + 2];
            const uint64_t ab0 = (uint64_t(wp) << 32) | uint64_t(w0);
            const uint64_t ab1 = (uint64_t(w0) << 32) | uint64_t(w1);
            const uint64_t ab2 = (uint64_t(w1) << 32) | uint64_t(w2);
            acc[ci] = fma_lh_avx2(uint32_t(ab0 >> 20), uint32_t(ab0 >> 8),  xv[0], acc[ci], mul_c, ones8, ones16, m16, sh, perm_lh);
            acc[ci] = fma_lh_avx2(uint32_t(ab1 >> 28), uint32_t(ab1 >> 16), xv[1], acc[ci], mul_c, ones8, ones16, m16, sh, perm_lh);
            acc[ci] = fma_lh_avx2(uint32_t(ab2 >> 36), uint32_t(ab2 >> 24), xv[2], acc[ci], mul_c, ones8, ones16, m16, sh, perm_lh);
            acc[ci] = fma_lh_avx2(uint32_t(ab2 >> 12), uint32_t(ab2),       xv[3], acc[ci], mul_c, ones8, ones16, m16, sh, perm_lh);
            wp = w2;
        }
    } else {
        for (int ci = 0; ci < 4; ++ci) {
            const int c = c_base + ci;
            for (int rp = 0; rp < 4; ++rp) {
                acc[ci] = _mm256_fmadd_ps(decode_lane_avx2<KH_SPEC>(tile, kh, c, rp, mul_c, ones8, ones16, m16, sh),
                                          xv[rp], acc[ci]);
            }
        }
    }
}

// Fast AVX2 kernel for one 128-row output block across `M` tokens (1 <= M <= 5).
// KH_SPEC: 2, 3, 4, 5, 6, 7, 8, 9, or 0 (generic KH in 2..12, 16).
template <int KH_SPEC, int M>
__attribute__((target("avx2,fma")))
void x3_matmul_block_avx2_impl(const X3BodyView & w, const X3PackedInput & xp, int tok0,
                               int blk128, float * const * y_blk_ptrs) {
    const int kh = KH_SPEC ? KH_SPEC : w.kh;
    const int words = 8 * kh;
    const int tiles_k = w.cols / 16;
    const int tiles_n = w.rows / 16;
    const int nt_base = blk128 * 8;
    const size_t tstride = size_t(tiles_n) * size_t(words);
    const float kinv = k_mul1_inv();

    const __m256i mul_c = _mm256_set1_epi32(int(kMul1Const));
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i m16 = _mm256_set1_epi32(0xFFFF);
    const __m256i sh = kh_shift_vec<KH_SPEC>();
    const __m256i perm_lh = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);

    if constexpr (M == 1) {
        alignas(32) float acc_all[8][8][8];
        std::memset(acc_all, 0, sizeof(acc_all));
        constexpr int kKBlk = 32;
        const float * xbase = xp.xpack.data() + size_t(tok0) * size_t(tiles_k) * 32;
        for (int kt0 = 0; kt0 < tiles_k; kt0 += kKBlk) {
            const int kt1 = std::min(kt0 + kKBlk, tiles_k);
            for (int ntl = 0; ntl < 8; ++ntl) {
                const uint16_t * t0 = w.trellis + size_t(kt0) * tstride + size_t(nt_base + ntl) * size_t(words);
                const float * x0 = xbase + size_t(kt0) * 32;
                // Two 4-accumulator passes (c=0..3 then c=4..7): keeps all accumulators, xv[0..3],
                // and decode constants strictly in registers (zero stack spills); tiles stay hot in L1d for pass 2.
                for (int half = 0; half < 2; ++half) {
                    const int c_base = half * 4;
                    __m256 acc[4];
                    for (int ci = 0; ci < 4; ++ci) acc[ci] = _mm256_load_ps(acc_all[ntl][c_base + ci]);
                    const uint16_t * tptr = t0;
                    const float * xptr = x0;
                    for (int kt = kt0; kt < kt1; ++kt) {
                        if (half == 0 && kt + 4 < tiles_k) {
                            const char * pf = reinterpret_cast<const char *>(tptr + size_t(4) * tstride);
                            _mm_prefetch(pf, _MM_HINT_T0);
                            if (words * 2 > 64) _mm_prefetch(pf + 64, _MM_HINT_T0);
                        }
                        const uint32_t * tile = reinterpret_cast<const uint32_t *>(tptr);
                        const __m256 xv[4] = {
                            _mm256_loadu_ps(xptr + 0), _mm256_loadu_ps(xptr + 8),
                            _mm256_loadu_ps(xptr + 16), _mm256_loadu_ps(xptr + 24),
                        };
                        if (half == 0) fma_4c_avx2<KH_SPEC>(tile, kh, 0, xv, mul_c, ones8, ones16, m16, sh, perm_lh, acc);
                        else fma_4c_avx2<KH_SPEC>(tile, kh, 4, xv, mul_c, ones8, ones16, m16, sh, perm_lh, acc);
                        tptr += tstride;
                        xptr += 32;
                    }
                    for (int ci = 0; ci < 4; ++ci) _mm256_store_ps(acc_all[ntl][c_base + ci], acc[ci]);
                }
            }
        }
        float * yblk = y_blk_ptrs[tok0];
        for (int ntl = 0; ntl < 8; ++ntl) {
            __m256 a8[8];
            for (int c = 0; c < 8; ++c) a8[c] = _mm256_load_ps(acc_all[ntl][c]);
            reduce_acc8_avx2(a8, kinv, xp.xbias[size_t(tok0)], yblk + ntl * 16);
        }
        had128_avx2(yblk);
        const uint16_t * sv = w.svh + size_t(blk128) * 128;
        for (int r = 0; r < 128; ++r) yblk[r] *= h2f(sv[r]);
    } else {
        alignas(32) float acc_buf[M][8][8][8];
        std::memset(acc_buf, 0, sizeof(acc_buf));
        for (int kt = 0; kt < tiles_k; ++kt) {
            const uint16_t * row_tiles = w.trellis + size_t(kt) * tstride + size_t(nt_base) * size_t(words);
            if (kt + 2 < tiles_k) {
                const char * pf = reinterpret_cast<const char *>(w.trellis + size_t(kt + 2) * tstride + size_t(nt_base) * size_t(words));
                for (int off = 0; off < 8 * words * 2; off += 64) _mm_prefetch(pf + off, _MM_HINT_T0);
            }
            const float * xp_kt[M];
            for (int t = 0; t < M; ++t)
                xp_kt[t] = xp.xpack.data() + (size_t(tok0 + t) * size_t(tiles_k) + size_t(kt)) * 32;
            for (int ntl = 0; ntl < 8; ++ntl) {
                const uint32_t * tile = reinterpret_cast<const uint32_t *>(row_tiles + size_t(ntl) * size_t(words));
                for (int c = 0; c < 8; ++c) {
                    __m256 a[M];
                    for (int t = 0; t < M; ++t) a[t] = _mm256_load_ps(acc_buf[t][ntl][c]);
                    for (int rp = 0; rp < 4; ++rp) {
                        const __m256 wf = decode_lane_avx2<KH_SPEC>(tile, kh, c, rp, mul_c, ones8, ones16, m16, sh);
                        for (int t = 0; t < M; ++t)
                            a[t] = _mm256_fmadd_ps(wf, _mm256_loadu_ps(xp_kt[t] + rp * 8), a[t]);
                    }
                    for (int t = 0; t < M; ++t) _mm256_store_ps(acc_buf[t][ntl][c], a[t]);
                }
            }
        }
        const uint16_t * sv = w.svh + size_t(blk128) * 128;
        for (int t = 0; t < M; ++t) {
            float * yblk = y_blk_ptrs[tok0 + t];
            for (int ntl = 0; ntl < 8; ++ntl) {
                __m256 a8[8];
                for (int c = 0; c < 8; ++c) a8[c] = _mm256_load_ps(acc_buf[t][ntl][c]);
                reduce_acc8_avx2(a8, kinv, xp.xbias[size_t(tok0 + t)], yblk + ntl * 16);
            }
            had128_avx2(yblk);
            for (int r = 0; r < 128; ++r) yblk[r] *= h2f(sv[r]);
        }
    }
}

template <int KH_SPEC>
void dispatch_m_avx2(const X3BodyView & w, const X3PackedInput & xp, int blk128, float * const * y_blk_ptrs) {
    int t = 0;
    while (t < xp.m) {
        const int rem = xp.m - t;
        if (rem >= 5) { x3_matmul_block_avx2_impl<KH_SPEC, 5>(w, xp, t, blk128, y_blk_ptrs); t += 5; }
        else if (rem == 4) { x3_matmul_block_avx2_impl<KH_SPEC, 4>(w, xp, t, blk128, y_blk_ptrs); t += 4; }
        else if (rem == 3) { x3_matmul_block_avx2_impl<KH_SPEC, 3>(w, xp, t, blk128, y_blk_ptrs); t += 3; }
        else if (rem == 2) { x3_matmul_block_avx2_impl<KH_SPEC, 2>(w, xp, t, blk128, y_blk_ptrs); t += 2; }
        else { x3_matmul_block_avx2_impl<KH_SPEC, 1>(w, xp, t, blk128, y_blk_ptrs); t += 1; }
    }
}

constexpr uint32_t kMul1LoW = (kMul1Const & 0xFFFFu) | ((kMul1Const & 0xFFFFu) << 16);
constexpr uint32_t kMul1HiW = (kMul1Const >> 16) | ((kMul1Const >> 16) << 16);
alignas(32) constexpr uint32_t kMul1CLo[8] = {
    kMul1LoW, kMul1LoW, kMul1LoW, kMul1LoW, kMul1LoW, kMul1LoW, kMul1LoW, kMul1LoW};
alignas(32) constexpr uint32_t kMul1CHi[8] = {
    kMul1HiW, kMul1HiW, kMul1HiW, kMul1HiW, kMul1HiW, kMul1HiW, kMul1HiW, kMul1HiW};
alignas(32) constexpr uint32_t kMul1Ones[8] = {
    0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u,
    0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u};

template <bool RELOAD_CONST = false>
__attribute__((target("avx2,fma"), always_inline))
inline __m256i mul1_s16_avx2(__m256i idx16, __m256i c_lo, __m256i c_hi, __m256i ones8) {
    __m256i vlo, vhi, v1;
    if constexpr (RELOAD_CONST) {
        vlo = _mm256_load_si256(reinterpret_cast<const __m256i *>(kMul1CLo));
        vhi = _mm256_load_si256(reinterpret_cast<const __m256i *>(kMul1CHi));
        v1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(kMul1Ones));
    } else {
        vlo = c_lo;
        vhi = c_hi;
        v1 = ones8;
    }
    const __m256i lo16 = _mm256_mullo_epi16(idx16, vlo);
    const __m256i carry = _mm256_mulhi_epu16(idx16, vlo);
    const __m256i hi16 = _mm256_add_epi16(carry, _mm256_mullo_epi16(idx16, vhi));
    const __m256i s_lo = _mm256_maddubs_epi16(lo16, v1);
    const __m256i s_hi = _mm256_maddubs_epi16(hi16, v1);
    return _mm256_add_epi16(s_lo, s_hi);
}

// Pair two rows (SH0, SH1) of 8 columns into 16 x uint16_t [A0,B0,...,A7,B7], evaluate exact mul1 byte-sums
// in 16-bit SIMD (zero vpmulld, zero vpand), and accumulate into int32 via vpmaddwd across M tokens.
template <int M, bool FIRST, int SH0, int SH1>
__attribute__((target("avx2,fma"), always_inline))
inline void pair_madd_half_avx2(__m256i v, int pair_idx, const int32_t * qp,
                                __m256i iacc[M], __m256i c_lo, __m256i c_hi, __m256i ones8) {
    static_assert(SH1 >= 0 && SH1 <= 15, "SH1 out of range for 16-bit lane shift");
    const __m256i ra = SH0 ? _mm256_srli_epi32(v, SH0) : v;
    const __m256i rb = _mm256_slli_epi32(v, 16 - SH1);
    const __m256i idx16 = _mm256_blend_epi16(ra, rb, 0xAA);
    __m256i s16 = mul1_s16_avx2<(M >= 4)>(idx16, c_lo, c_hi, ones8);
    // Keep mul1 decode and per-token broadcast/madd phases separate for M >= 4 so GCC does not
    // pre-broadcast all M qp[t] simultaneously and spill v0/v1/v2/vp to the stack.
    if constexpr (M >= 4) __asm__("" : "+x"(s16));
    for (int t = 0; t < M; ++t) {
        const __m256i p = _mm256_madd_epi16(s16, _mm256_set1_epi32(qp[t * 8 + pair_idx]));
        if constexpr (FIRST) {
            iacc[t] = p;
        } else {
            iacc[t] = _mm256_add_epi32(iacc[t], p);
        }
        if constexpr (M >= 4) __asm__("" : "+x"(iacc[t]));
    }
}

template <int M, bool FIRST, int SH0, int SH1, int SH2, int SH3>
__attribute__((target("avx2,fma"), always_inline))
inline void rp4_madd_half_avx2(__m256i v, int p0, int p1, const int32_t * qp,
                               __m256i iacc[M], __m256i c_lo, __m256i c_hi, __m256i ones8) {
    pair_madd_half_avx2<M, FIRST, SH0, SH1>(v, p0, qp, iacc, c_lo, c_hi, ones8);
    pair_madd_half_avx2<M, false, SH2, SH3>(v, p1, qp, iacc, c_lo, c_hi, ones8);
    // Prevent tree-reassoc from deferring all 8*M vpaddd into a wide tree that spills YMMs to stack.
    if constexpr (M < 4) {
        for (int t = 0; t < M; ++t) __asm__("" : "+x"(iacc[t]));
    }
}

template <int M, bool FIRST>
__attribute__((target("avx2,fma"), always_inline))
inline void rp4_madd_u_avx2(__m256i u, int p0, int p1, const int32_t * qp,
                            __m256i iacc_lo[M], __m256i iacc_hi[M],
                            __m256i c_lo, __m256i c_hi, __m256i ones8) {
    pair_madd_half_avx2<M, FIRST, 14, 12>(u, p0, qp, iacc_lo, c_lo, c_hi, ones8);
    pair_madd_half_avx2<M, FIRST, 6, 4>(u, p0, qp, iacc_hi, c_lo, c_hi, ones8);
    pair_madd_half_avx2<M, false, 10, 8>(u, p1, qp, iacc_lo, c_lo, c_hi, ones8);
    pair_madd_half_avx2<M, false, 2, 0>(u, p1, qp, iacc_hi, c_lo, c_hi, ones8);
    for (int t = 0; t < M; ++t) {
        __asm__("" : "+x"(iacc_lo[t]));
        __asm__("" : "+x"(iacc_hi[t]));
    }
}

__attribute__((target("avx2,fma"), always_inline))
inline __m256i fshift_v_avx2(__m256i hi_w, __m256i lo_w, __m256i sr, __m256i sl) {
    return _mm256_or_si256(_mm256_sllv_epi32(hi_w, sl), _mm256_srlv_epi32(lo_w, sr));
}

template <int SR>
__attribute__((target("avx2,fma"), always_inline))
inline __m256i fshift_c_avx2(__m256i hi_w, __m256i lo_w) {
    if constexpr (SR == 0) return lo_w;
    else if constexpr (SR == 32) return hi_w;
    else if constexpr (SR > 32) return _mm256_srli_epi32(hi_w, SR - 32);
    else return _mm256_or_si256(_mm256_slli_epi32(hi_w, 32 - SR), _mm256_srli_epi32(lo_w, SR));
}

// Quantize one 16-element Hadamard-transformed input slice to signed int16 [-32767..32767] in pair order
// matching rp=0..3: (0,1), (8,9), (2,3), (10,11), (4,5), (12,13), (6,7), (14,15).
// Max int32 accumulator magnitude is 16 * 1020 * 32767 = 5.35e8 < INT32_MAX (zero overflow).
// bias_corr = 510 * sum_r (xh[r] - q[r] * scale) cancels the non-zero mean of mul1 byte sums (510),
// keeping relative RMS error ~1.8e-5 (~16x tighter than GPU FP16). Returns false if xh has NaN/Inf.
// AVX2 round-to-nearest-even quantization (0-ULP identical to std::lrintf under default rounding and -ffp-contract=off).
__attribute__((target("avx2,fma"), always_inline))
inline bool quantize_xh16_slice(const float * xh, int32_t q_pairs[8], float & scale, float & bias_corr) {
    const __m256 v0 = _mm256_loadu_ps(xh);
    const __m256 v1 = _mm256_loadu_ps(xh + 8);
    const __m256i abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
    const __m256i a0 = _mm256_and_si256(_mm256_castps_si256(v0), abs_mask);
    const __m256i a1 = _mm256_and_si256(_mm256_castps_si256(v1), abs_mask);
    // Unsigned float magnitude compares identically to signed int32 on [0, 0x7FFFFFFF].
    const __m256i m8 = _mm256_max_epi32(a0, a1);
    const __m128i m4 = _mm_max_epi32(_mm256_castsi256_si128(m8), _mm256_extracti128_si256(m8, 1));
    const __m128i m2 = _mm_max_epi32(m4, _mm_shuffle_epi32(m4, 0x4E));
    const __m128i m1 = _mm_max_epi32(m2, _mm_shuffle_epi32(m2, 0xB1));
    const int32_t amax_i = _mm_cvtsi128_si32(m1);
    if (amax_i >= 0x7F800000) return false;  // NaN or +/-Inf
    if (amax_i == 0) {
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(q_pairs), _mm256_setzero_si256());
        scale = 0.0f;
        bias_corr = 0.0f;
        return true;
    }
    const float amax = _mm_cvtss_f32(_mm_castsi128_ps(m1));
    const float inv = 32767.0f / amax;
    if (!std::isfinite(inv)) return false;
    scale = amax * (1.0f / 32767.0f);

    const __m256 vinv = _mm256_set1_ps(inv);
    const __m256i vmin = _mm256_set1_epi32(-32767);
    const __m256i vmax = _mm256_set1_epi32(32767);
    const __m256i q0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v0, vinv)), vmin), vmax);
    const __m256i q1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v1, vinv)), vmin), vmax);
    const __m256i packed = _mm256_packs_epi32(q0, q1);
    const __m256i ordered = _mm256_shuffle_epi32(packed, 0xD8);
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(q_pairs), ordered);

    const __m256 vsc = _mm256_set1_ps(scale);
    const __m256 d0 = _mm256_sub_ps(v0, _mm256_mul_ps(_mm256_cvtepi32_ps(q0), vsc));
    const __m256 d1 = _mm256_sub_ps(v1, _mm256_mul_ps(_mm256_cvtepi32_ps(q1), vsc));
    alignas(32) float df[16];
    _mm256_store_ps(df, d0);
    _mm256_store_ps(df + 8, d1);
    float delta_sum = 0.0f;
    for (int i = 0; i < 8; i += 2) {
        delta_sum += df[i] + df[i + 1];
        delta_sum += df[i + 8] + df[i + 9];
    }
    bias_corr = 510.0f * delta_sum;
    return true;
}

// Column-vectorized row-outer tile kernel for KH in {4, 5, 6} with 16-wide int16 mul1 + vpmaddwd:
//   - Zero vpmulld, zero vpand, zero vcvtdq2ps in the 16-row inner loop, and zero horizontal reductions
//   - L1d nt-tiling keeps accumulators + q_blk resident in 32 KiB L1d across all kt slices (<= 20 KiB at M=1..3, <= 16.3 KiB at M=4..6)
//   - SPLIT == false (M == 1): accumulates cols 0..7 and 8..15 together
//   - SPLIT == true  (M in 2..6): splits cols 0..7 and 8..15 to avoid YMM stack spills
//   - NTA == true: single-pass decode/verify streaming (_MM_HINT_NTA); false: multi-chunk L2 reuse (_MM_HINT_T0)
template <int KH_SPEC, int M, bool SPLIT, bool NTA>
__attribute__((target("avx2,fma")))
void x3_matmul_kslice_i16_avx2(const X3BodyView & w, const float * const * xh_slice, int tok0,
                               int kt0, int kt1, int nt_lo, int nt_hi,
                               float * const * acc_ptrs, bool accumulate) {
    constexpr int words = 8 * KH_SPEC;
    constexpr int kKtBlk = 32;
    const int tiles_n = w.rows / 16;
    const size_t tstride = size_t(tiles_n) * size_t(words);
    const int n_range = nt_hi - nt_lo;
    // Budget L1d linearly against q_blk (~1.1 KiB * M): 334, 158, 99, 70, 52, 40 tiles for M=1..6,
    // keeping H=5120@M=1, F=2304@M=2, H=1536@M=3 single-pass and M=4..6 <= 16.3 KiB acc (zero thrashing).
    constexpr int kMaxNt = (352 - 18 * M) / M;
    const int n_passes = (n_range + kMaxNt - 1) / kMaxNt;
    const int nt_blk = (n_range + n_passes - 1) / n_passes;

    const __m256i c_lo = _mm256_set1_epi16(short(int16_t(kMul1Const & 0xFFFFu)));
    const __m256i c_hi = _mm256_set1_epi16(short(int16_t(kMul1Const >> 16)));
    const __m256i ones8 = _mm256_set1_epi8(1);
    alignas(32) static const int32_t kRotR1[8] = {7, 0, 1, 2, 3, 4, 5, 6};

    alignas(32) int32_t q_blk[kKtBlk][M][8];
    float sc_blk[kKtBlk][M];
    uint8_t nonzero_blk[kKtBlk];

    for (int kb = kt0; kb < kt1; kb += kKtBlk) {
        const int ke = std::min(kb + kKtBlk, kt1);
        const int kn = ke - kb;
        const bool first_blk = !accumulate && (kb == kt0);
        float bias_tot[M] = {};
        bool all_finite = true;
        for (int ki = 0; ki < kn && all_finite; ++ki) {
            uint8_t nz = 0u;
            for (int t = 0; t < M; ++t) {
                const float * xk = xh_slice[tok0 + t] + size_t((kb + ki) - kt0) * 16u;
                float bc = 0.0f;
                if (!quantize_xh16_slice(xk, q_blk[ki][t], sc_blk[ki][t], bc)) {
                    all_finite = false;
                    break;
                }
                bias_tot[t] += bc;
                if (sc_blk[ki][t] != 0.0f) nz = 1u;
            }
            nonzero_blk[ki] = nz;
        }
        if (!all_finite) {
            x3_matmul_kslice_scalar_range(w, xh_slice, tok0, M, kt0, kb, ke, nt_lo, nt_hi, acc_ptrs, first_blk);
            continue;
        }

        for (int nt0 = nt_lo; nt0 < nt_hi; nt0 += nt_blk) {
            const int nt1 = std::min(nt0 + nt_blk, nt_hi);
            for (int t = 0; t < M; ++t) {
                float * ap = acc_ptrs[tok0 + t] + size_t(nt0 - nt_lo) * 16u;
                const __m256 vb = _mm256_set1_ps(bias_tot[t]);
                if (first_blk) {
                    for (int nt = nt0; nt < nt1; ++nt) {
                        _mm256_storeu_ps(ap + 0, vb);
                        _mm256_storeu_ps(ap + 8, vb);
                        ap += 16;
                    }
                } else if (bias_tot[t] != 0.0f) {
                    for (int nt = nt0; nt < nt1; ++nt) {
                        _mm256_storeu_ps(ap + 0, _mm256_add_ps(_mm256_loadu_ps(ap + 0), vb));
                        _mm256_storeu_ps(ap + 8, _mm256_add_ps(_mm256_loadu_ps(ap + 8), vb));
                        ap += 16;
                    }
                }
            }

            for (int ki = 0; ki < kn; ++ki) {
                if (!nonzero_blk[ki]) continue;
                const uint16_t * const row_base = w.trellis + size_t(kb + ki) * tstride + size_t(nt0) * size_t(words);
                // Resolve next-row pointer outside the nt loop so GCC does not unswitch and clone the inner loop 2x.
                const uint16_t * const next_row = (ki + 1 < kn) ? (row_base + tstride) : row_base;
                const int n_span = nt1 - nt0;
                const uint16_t * tptr = row_base;
                for (int nt = nt0; nt < nt1; ++nt, tptr += words) {
                    const size_t dst_off = size_t(nt - nt_lo) * 16u;
                    // Prevent GCC/Clang from hoisting M*8 broadcasts out of the nt loop and spilling YMMs to stack.
                    const int32_t * qp = &q_blk[ki][0][0];
                    __asm__("" : "+r"(qp));
                    constexpr int kPfDist = 4;
                    const int rem_nt = nt1 - nt;
                    const uint16_t * const pf_w = (rem_nt > kPfDist)
                        ? (tptr + size_t(kPfDist * words))
                        : (next_row + size_t(std::min(kPfDist - rem_nt, n_span - 1)) * size_t(words));
                    const char * pf = reinterpret_cast<const char *>(pf_w);
                    if constexpr (NTA) {
                        _mm_prefetch(pf, _MM_HINT_NTA);
                        if constexpr (words * 2 > 64) _mm_prefetch(pf + 64, _MM_HINT_NTA);
                    } else {
                        _mm_prefetch(pf, _MM_HINT_T0);
                        if constexpr (words * 2 > 64) _mm_prefetch(pf + 64, _MM_HINT_T0);
                    }
                    const auto * tile = reinterpret_cast<const uint32_t *>(tptr);

                    if constexpr (KH_SPEC == 4) {  // 2.0 bpw: 16 uint32 words
                        const __m256 t_lo = _mm256_castsi256_ps(_mm256_inserti128_si256(
                            _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 0))),
                            _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 8)), 1));
                        const __m256 t_hi = _mm256_castsi256_ps(_mm256_inserti128_si256(
                            _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 4))),
                            _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 12)), 1));
                        const __m256i ve = _mm256_castps_si256(_mm256_shuffle_ps(t_lo, t_hi, 0x88));
                        const __m256i vo = _mm256_castps_si256(_mm256_shuffle_ps(t_lo, t_hi, 0xDD));
                        const __m256i vp = _mm256_permutevar8x32_epi32(
                            vo, _mm256_load_si256(reinterpret_cast<const __m256i *>(kRotR1)));
                        const __m256i u0 = fshift_c_avx2<16>(vp, ve);
                        const __m256i u2 = fshift_c_avx2<16>(ve, vo);

                        if constexpr (!SPLIT) {
                            __m256i iacc_lo[M], iacc_hi[M];
                            rp4_madd_u_avx2<M, true>(u0, 0, 1, qp, iacc_lo, iacc_hi, c_lo, c_hi, ones8);
                            rp4_madd_u_avx2<M, false>(ve, 2, 3, qp, iacc_lo, iacc_hi, c_lo, c_hi, ones8);
                            rp4_madd_u_avx2<M, false>(u2, 4, 5, qp, iacc_lo, iacc_hi, c_lo, c_hi, ones8);
                            rp4_madd_u_avx2<M, false>(vo, 6, 7, qp, iacc_lo, iacc_hi, c_lo, c_hi, ones8);
                            for (int t = 0; t < M; ++t) {
                                float * ap = acc_ptrs[tok0 + t] + dst_off;
                                const __m256 sc = _mm256_broadcast_ss(&sc_blk[ki][t]);
                                _mm256_storeu_ps(ap + 0, _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc_lo[t]), sc, _mm256_loadu_ps(ap + 0)));
                                _mm256_storeu_ps(ap + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc_hi[t]), sc, _mm256_loadu_ps(ap + 8)));
                            }
                        } else {
                            __m256i iacc[M];
                            rp4_madd_half_avx2<M, true, 14, 12, 10, 8>(u0, 0, 1, qp, iacc, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 14, 12, 10, 8>(ve, 2, 3, qp, iacc, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 14, 12, 10, 8>(u2, 4, 5, qp, iacc, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 14, 12, 10, 8>(vo, 6, 7, qp, iacc, c_lo, c_hi, ones8);
                            for (int t = 0; t < M; ++t) {
                                float * ap = acc_ptrs[tok0 + t] + dst_off + 0;
                                _mm256_storeu_ps(ap, _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[t]), _mm256_broadcast_ss(&sc_blk[ki][t]), _mm256_loadu_ps(ap)));
                            }
                            rp4_madd_half_avx2<M, true, 6, 4, 2, 0>(u0, 0, 1, qp, iacc, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 6, 4, 2, 0>(ve, 2, 3, qp, iacc, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 6, 4, 2, 0>(u2, 4, 5, qp, iacc, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 6, 4, 2, 0>(vo, 6, 7, qp, iacc, c_lo, c_hi, ones8);
                            for (int t = 0; t < M; ++t) {
                                float * ap = acc_ptrs[tok0 + t] + dst_off + 8;
                                _mm256_storeu_ps(ap, _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[t]), _mm256_broadcast_ss(&sc_blk[ki][t]), _mm256_loadu_ps(ap)));
                            }
                        }
                    } else if constexpr (KH_SPEC == 5) {  // 2.5 bpw: 20 uint32 words
                        const __m256 w0 = _mm256_castsi256_ps(_mm256_inserti128_si256(
                            _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 0))),
                            _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 10)), 1));
                        const __m256 w1 = _mm256_castsi256_ps(_mm256_inserti128_si256(
                            _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 4))),
                            _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 14)), 1));
                        const __m256 w2 = _mm256_castsi256_ps(_mm256_inserti128_si256(
                            _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 6))),
                            _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 16)), 1));
                        const __m256i vb = _mm256_castps_si256(_mm256_shuffle_ps(w0, w1, 0xD8));
                        const __m256i vc = _mm256_castps_si256(_mm256_shuffle_ps(w0, w2, 0x8D));
                        const __m256 t24 = _mm256_shuffle_ps(w0, w1, 0x0A);
                        const __m256i vd = _mm256_castps_si256(_mm256_shuffle_ps(t24, w2, 0xD8));
                        const __m256i s16 = _mm256_castps_si256(_mm256_shuffle_ps(w0, w2, 0x05));
                        const __m256i va = _mm256_blend_epi32(
                            _mm256_permutevar8x32_epi32(vd, _mm256_load_si256(reinterpret_cast<const __m256i *>(kRotR1))),
                            s16, 0xAA);

                        if constexpr (!SPLIT) {
                            __m256i iacc_lo[M], iacc_hi[M];
                            rp4_madd_half_avx2<M, true, 8, 5, 3, 0>(fshift_v_avx2(va, vb, _mm256_set1_epi64x((6ll << 32) | 22ll), _mm256_set1_epi64x((26ll << 32) | 10ll)), 0, 1, qp, iacc_lo, c_lo, c_hi, ones8);
                            const __m256i vab = _mm256_blend_epi32(va, vb, 0xAA);
                            const __m256i vbc = _mm256_blend_epi32(vb, vc, 0xAA);
                            rp4_madd_half_avx2<M, true, 8, 5, 3, 0>(fshift_v_avx2(vab, vbc, _mm256_set1_epi64x((28ll << 32) | 12ll), _mm256_set1_epi64x((4ll << 32) | 20ll)), 0, 1, qp, iacc_hi, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 8, 5, 3, 0>(fshift_v_avx2(vab, vbc, _mm256_set1_epi64x((18ll << 32) | 2ll), _mm256_set1_epi64x((14ll << 32) | 30ll)), 2, 3, qp, iacc_lo, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 8, 5, 3, 0>(fshift_v_avx2(vb, vc, _mm256_set1_epi64x((8ll << 32) | 24ll), _mm256_set1_epi64x((24ll << 32) | 8ll)), 2, 3, qp, iacc_hi, c_lo, c_hi, ones8);
                            const __m256i vcd = _mm256_blend_epi32(vc, vd, 0xAA);
                            rp4_madd_half_avx2<M, false, 8, 5, 3, 0>(fshift_v_avx2(vbc, vcd, _mm256_set1_epi64x((30ll << 32) | 14ll), _mm256_set1_epi64x((2ll << 32) | 18ll)), 4, 5, qp, iacc_lo, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 8, 5, 3, 0>(fshift_v_avx2(vbc, vcd, _mm256_set1_epi64x((20ll << 32) | 4ll), _mm256_set1_epi64x((12ll << 32) | 28ll)), 4, 5, qp, iacc_hi, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 8, 5, 3, 0>(fshift_v_avx2(vc, vd, _mm256_set1_epi64x((10ll << 32) | 26ll), _mm256_set1_epi64x((22ll << 32) | 6ll)), 6, 7, qp, iacc_lo, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 8, 5, 3, 0>(fshift_v_avx2(vc, vd, _mm256_set1_epi64x((0ll << 32) | 16ll), _mm256_set1_epi64x((32ll << 32) | 16ll)), 6, 7, qp, iacc_hi, c_lo, c_hi, ones8);
                            for (int t = 0; t < M; ++t) {
                                float * ap = acc_ptrs[tok0 + t] + dst_off;
                                const __m256 sc = _mm256_broadcast_ss(&sc_blk[ki][t]);
                                _mm256_storeu_ps(ap + 0, _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc_lo[t]), sc, _mm256_loadu_ps(ap + 0)));
                                _mm256_storeu_ps(ap + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc_hi[t]), sc, _mm256_loadu_ps(ap + 8)));
                            }
                        } else {
                            __m256i iacc[M];
                            rp4_madd_half_avx2<M, true, 8, 5, 3, 0>(fshift_v_avx2(va, vb, _mm256_set1_epi64x((6ll << 32) | 22ll), _mm256_set1_epi64x((26ll << 32) | 10ll)), 0, 1, qp, iacc, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 8, 5, 3, 0>(fshift_v_avx2(_mm256_blend_epi32(va, vb, 0xAA), _mm256_blend_epi32(vb, vc, 0xAA), _mm256_set1_epi64x((18ll << 32) | 2ll), _mm256_set1_epi64x((14ll << 32) | 30ll)), 2, 3, qp, iacc, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 8, 5, 3, 0>(fshift_v_avx2(_mm256_blend_epi32(vb, vc, 0xAA), _mm256_blend_epi32(vc, vd, 0xAA), _mm256_set1_epi64x((30ll << 32) | 14ll), _mm256_set1_epi64x((2ll << 32) | 18ll)), 4, 5, qp, iacc, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 8, 5, 3, 0>(fshift_v_avx2(vc, vd, _mm256_set1_epi64x((10ll << 32) | 26ll), _mm256_set1_epi64x((22ll << 32) | 6ll)), 6, 7, qp, iacc, c_lo, c_hi, ones8);
                            for (int t = 0; t < M; ++t) {
                                float * ap = acc_ptrs[tok0 + t] + dst_off + 0;
                                _mm256_storeu_ps(ap, _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[t]), _mm256_broadcast_ss(&sc_blk[ki][t]), _mm256_loadu_ps(ap)));
                            }
                            rp4_madd_half_avx2<M, true, 8, 5, 3, 0>(fshift_v_avx2(_mm256_blend_epi32(va, vb, 0xAA), _mm256_blend_epi32(vb, vc, 0xAA), _mm256_set1_epi64x((28ll << 32) | 12ll), _mm256_set1_epi64x((4ll << 32) | 20ll)), 0, 1, qp, iacc, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 8, 5, 3, 0>(fshift_v_avx2(vb, vc, _mm256_set1_epi64x((8ll << 32) | 24ll), _mm256_set1_epi64x((24ll << 32) | 8ll)), 2, 3, qp, iacc, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 8, 5, 3, 0>(fshift_v_avx2(_mm256_blend_epi32(vb, vc, 0xAA), _mm256_blend_epi32(vc, vd, 0xAA), _mm256_set1_epi64x((20ll << 32) | 4ll), _mm256_set1_epi64x((12ll << 32) | 28ll)), 4, 5, qp, iacc, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 8, 5, 3, 0>(fshift_v_avx2(vc, vd, _mm256_set1_epi64x((0ll << 32) | 16ll), _mm256_set1_epi64x((32ll << 32) | 16ll)), 6, 7, qp, iacc, c_lo, c_hi, ones8);
                            for (int t = 0; t < M; ++t) {
                                float * ap = acc_ptrs[tok0 + t] + dst_off + 8;
                                _mm256_storeu_ps(ap, _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[t]), _mm256_broadcast_ss(&sc_blk[ki][t]), _mm256_loadu_ps(ap)));
                            }
                        }
                    } else if constexpr (KH_SPEC == 6) {  // 3.0 bpw: 24 uint32 words
                        const __m256 a = _mm256_castsi256_ps(_mm256_inserti128_si256(
                            _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 0))),
                            _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 12)), 1));
                        const __m256 m = _mm256_castsi256_ps(_mm256_inserti128_si256(
                            _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 4))),
                            _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 16)), 1));
                        const __m256 z = _mm256_castsi256_ps(_mm256_inserti128_si256(
                            _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 8))),
                            _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile + 20)), 1));
                        const __m256 s0 = _mm256_shuffle_ps(m, z, 0x5A);
                        const __m256i v0 = _mm256_castps_si256(_mm256_shuffle_ps(a, s0, 0x8C));
                        const __m256 s1 = _mm256_shuffle_ps(a, m, 0x05);
                        const __m256 s2 = _mm256_shuffle_ps(m, z, 0xAF);
                        const __m256i v1 = _mm256_castps_si256(_mm256_shuffle_ps(s1, s2, 0x88));
                        const __m256 s3 = _mm256_shuffle_ps(a, m, 0x5A);
                        const __m256i v2 = _mm256_castps_si256(_mm256_shuffle_ps(s3, z, 0xC8));
                        const __m256i vp = _mm256_permutevar8x32_epi32(
                            v2, _mm256_load_si256(reinterpret_cast<const __m256i *>(kRotR1)));

                        if constexpr (!SPLIT) {
                            __m256i iacc_lo[M], iacc_hi[M];
                            rp4_madd_half_avx2<M, true, 9, 6, 3, 0>(fshift_c_avx2<20>(vp, v0), 0, 1, qp, iacc_lo, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, true, 9, 6, 3, 0>(fshift_c_avx2<8>(vp, v0), 0, 1, qp, iacc_hi, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 9, 6, 3, 0>(fshift_c_avx2<28>(v0, v1), 2, 3, qp, iacc_lo, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 9, 6, 3, 0>(fshift_c_avx2<16>(v0, v1), 2, 3, qp, iacc_hi, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 9, 6, 3, 0>(fshift_c_avx2<36>(v1, v2), 4, 5, qp, iacc_lo, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 9, 6, 3, 0>(fshift_c_avx2<24>(v1, v2), 4, 5, qp, iacc_hi, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 9, 6, 3, 0>(fshift_c_avx2<12>(v1, v2), 6, 7, qp, iacc_lo, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 9, 6, 3, 0>(v2, 6, 7, qp, iacc_hi, c_lo, c_hi, ones8);
                            for (int t = 0; t < M; ++t) {
                                float * ap = acc_ptrs[tok0 + t] + dst_off;
                                const __m256 sc = _mm256_broadcast_ss(&sc_blk[ki][t]);
                                _mm256_storeu_ps(ap + 0, _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc_lo[t]), sc, _mm256_loadu_ps(ap + 0)));
                                _mm256_storeu_ps(ap + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc_hi[t]), sc, _mm256_loadu_ps(ap + 8)));
                            }
                        } else {
                            __m256i iacc[M];
                            rp4_madd_half_avx2<M, true, 9, 6, 3, 0>(fshift_c_avx2<20>(vp, v0), 0, 1, qp, iacc, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 9, 6, 3, 0>(fshift_c_avx2<28>(v0, v1), 2, 3, qp, iacc, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 9, 6, 3, 0>(fshift_c_avx2<36>(v1, v2), 4, 5, qp, iacc, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 9, 6, 3, 0>(fshift_c_avx2<12>(v1, v2), 6, 7, qp, iacc, c_lo, c_hi, ones8);
                            for (int t = 0; t < M; ++t) {
                                float * ap = acc_ptrs[tok0 + t] + dst_off + 0;
                                _mm256_storeu_ps(ap, _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[t]), _mm256_broadcast_ss(&sc_blk[ki][t]), _mm256_loadu_ps(ap)));
                            }
                            rp4_madd_half_avx2<M, true, 9, 6, 3, 0>(fshift_c_avx2<8>(vp, v0), 0, 1, qp, iacc, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 9, 6, 3, 0>(fshift_c_avx2<16>(v0, v1), 2, 3, qp, iacc, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 9, 6, 3, 0>(fshift_c_avx2<24>(v1, v2), 4, 5, qp, iacc, c_lo, c_hi, ones8);
                            rp4_madd_half_avx2<M, false, 9, 6, 3, 0>(v2, 6, 7, qp, iacc, c_lo, c_hi, ones8);
                            for (int t = 0; t < M; ++t) {
                                float * ap = acc_ptrs[tok0 + t] + dst_off + 8;
                                _mm256_storeu_ps(ap, _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[t]), _mm256_broadcast_ss(&sc_blk[ki][t]), _mm256_loadu_ps(ap)));
                            }
                        }
                    }
                }
            }
        }
    }
}

template <int KH_SPEC, bool NTA>
void dispatch_kslice_vec_avx2_impl(const X3BodyView & w, const float * const * xh_slice, int m,
                                   int kt0, int kt1, int nt_lo, int nt_hi,
                                   float * const * acc_ptrs, bool accumulate) {
    int t = 0;
    while (t < m) {
        const int rem = m - t;
        if (rem >= 6) { x3_matmul_kslice_i16_avx2<KH_SPEC, 6, true, NTA>(w, xh_slice, t, kt0, kt1, nt_lo, nt_hi, acc_ptrs, accumulate); t += 6; }
        else if (rem == 5) { x3_matmul_kslice_i16_avx2<KH_SPEC, 5, true, NTA>(w, xh_slice, t, kt0, kt1, nt_lo, nt_hi, acc_ptrs, accumulate); t += 5; }
        else if (rem == 4) { x3_matmul_kslice_i16_avx2<KH_SPEC, 4, true, NTA>(w, xh_slice, t, kt0, kt1, nt_lo, nt_hi, acc_ptrs, accumulate); t += 4; }
        else if (rem == 3) { x3_matmul_kslice_i16_avx2<KH_SPEC, 3, true, NTA>(w, xh_slice, t, kt0, kt1, nt_lo, nt_hi, acc_ptrs, accumulate); t += 3; }
        else if (rem == 2) { x3_matmul_kslice_i16_avx2<KH_SPEC, 2, true, NTA>(w, xh_slice, t, kt0, kt1, nt_lo, nt_hi, acc_ptrs, accumulate); t += 2; }
        else { x3_matmul_kslice_i16_avx2<KH_SPEC, 1, false, NTA>(w, xh_slice, t, kt0, kt1, nt_lo, nt_hi, acc_ptrs, accumulate); t += 1; }
    }
}

template <int KH_SPEC>
void dispatch_kslice_vec_avx2(const X3BodyView & w, const float * const * xh_slice, int m,
                              int kt0, int kt1, int nt_lo, int nt_hi,
                              float * const * acc_ptrs, bool accumulate, bool stream_once) {
    if (stream_once && m <= 6) {
        dispatch_kslice_vec_avx2_impl<KH_SPEC, true>(w, xh_slice, m, kt0, kt1, nt_lo, nt_hi, acc_ptrs, accumulate);
    } else {
        dispatch_kslice_vec_avx2_impl<KH_SPEC, false>(w, xh_slice, m, kt0, kt1, nt_lo, nt_hi, acc_ptrs, accumulate);
    }
}

#endif  // TQ_X3_X86

}  // namespace

bool x3_body_parse(const void * body, size_t body_bytes, int rows, int cols, X3BodyView & out) {
    out = X3BodyView{};
    if (!body) return false;
    const int kh = x3_body_kh(rows, cols, body_bytes);
    const auto * base = static_cast<const uint8_t *>(body);
    if (kh == 0) {
        const uint32_t words = x3_padded_slot_held(body, body_bytes, rows, cols);
        if (words == 0) return false;
        out.trellis = reinterpret_cast<const uint16_t *>(base + x3_slot_trellis_offset(rows, cols));
        out.suh = reinterpret_cast<const uint16_t *>(base + x3_slot_suh_offset());
        out.svh = reinterpret_cast<const uint16_t *>(base + x3_slot_svh_offset(cols));
        out.rows = rows;
        out.cols = cols;
        out.kh = int(words / 8);
        return true;
    }
    const size_t tb = size_t(rows / 16) * size_t(cols / 16) * size_t(8 * kh) * 2u;
    const size_t sb = size_t(cols) * 2u;
    out.trellis = reinterpret_cast<const uint16_t *>(base);
    out.suh = reinterpret_cast<const uint16_t *>(base + tb);
    out.svh = reinterpret_cast<const uint16_t *>(base + tb + sb);
    out.rows = rows;
    out.cols = cols;
    out.kh = kh;
    return true;
}

float x3_pack_block128(const float * x128, const uint16_t * suh128, float * xh128) {
#ifdef TQ_X3_X86
    if (have_f16c()) {
        mul_f16_scale128_avx2(x128, suh128, xh128);
        const float v0 = xh128[0];
        had128_avx2(xh128);
        // Orthogonal Sylvester Hadamard identity: sum_k (H_128 * v)_k = sqrt(128) * v_0.
        return v0 * (128.0f * kHadRScale);
    } else if (have_avx2()) {
        for (int k = 0; k < 128; ++k) xh128[k] = x128[k] * h2f(suh128[k]);
        const float v0 = xh128[0];
        had128_avx2(xh128);
        return v0 * (128.0f * kHadRScale);
    } else
#endif
    {
        for (int k = 0; k < 128; ++k) xh128[k] = x128[k] * h2f(suh128[k]);
        const float v0 = xh128[0];
        had128_scalar(xh128);
        return v0 * (128.0f * kHadRScale);
    }
}

void x3_pack_inputs(const float * const * x_ptrs, int m, const uint16_t * suh, int cols, X3PackedInput & out) {
    if (m <= 0 || cols <= 0 || (cols & 127) != 0 || !x_ptrs || !suh)
        throw std::invalid_argument("cpu_x3: invalid x3_pack_inputs arguments");
    const int tiles_k = cols / 16;
    out.cols = cols;
    out.m = m;
    out.xpack.resize(size_t(m) * size_t(tiles_k) * 32u);
    out.xbias.resize(size_t(m));
    const float kinv = k_mul1_inv();
    const float koff = 1024.0f * kinv + k_mul1_bias();
    const int n_blk = cols / 128;
    alignas(32) float xh[128];
    for (int t = 0; t < m; ++t) {
        const float * xr = x_ptrs[t];
        float * dst = out.xpack.data() + size_t(t) * size_t(tiles_k) * 32u;
        float sum = 0.0f;
        for (int b = 0; b < n_blk; ++b) {
            sum += x3_pack_block128(xr + b * 128, suh + b * 128, xh);
            for (int kt = 0; kt < 8; ++kt) {
                const float * xk = xh + kt * 16;
                for (int rp = 0; rp < 4; ++rp) {
                    const float v0 = xk[rp * 2], v1 = xk[rp * 2 + 1], v2 = xk[rp * 2 + 8], v3 = xk[rp * 2 + 9];
                    float * d = dst + (size_t(b * 8 + kt) * 4u + size_t(rp)) * 8u;
                    d[0] = v0; d[1] = v1; d[2] = v2; d[3] = v3;
                    d[4] = v0; d[5] = v1; d[6] = v2; d[7] = v3;
                }
            }
        }
        out.xbias[size_t(t)] = sum * koff;
    }
}

void x3_matmul_kslice(const X3BodyView & w, const float * const * xh_slice, int m,
                      int kt0, int kt1, float * const * acc_ptrs, bool accumulate,
                      int nt_lo, int nt_hi, bool stream_once) {
    const int tiles_n = w.rows / 16;
    if (nt_hi < 0) nt_hi = tiles_n;
    if (!w.trellis || !x3_mul1_words_ok(size_t(w.kh) * 8u) || !xh_slice || !acc_ptrs || m <= 0 ||
        kt0 < 0 || kt1 <= kt0 || kt1 > w.cols / 16 || nt_lo < 0 || nt_hi <= nt_lo || nt_hi > tiles_n)
        throw std::invalid_argument("cpu_x3: invalid x3_matmul_kslice arguments");
#ifdef TQ_X3_X86
    if (have_avx2()) {
        switch (w.kh) {
            case 4: dispatch_kslice_vec_avx2<4>(w, xh_slice, m, kt0, kt1, nt_lo, nt_hi, acc_ptrs, accumulate, stream_once); return;
            case 5: dispatch_kslice_vec_avx2<5>(w, xh_slice, m, kt0, kt1, nt_lo, nt_hi, acc_ptrs, accumulate, stream_once); return;
            case 6: dispatch_kslice_vec_avx2<6>(w, xh_slice, m, kt0, kt1, nt_lo, nt_hi, acc_ptrs, accumulate, stream_once); return;
            default: break;
        }
    }
#endif
    (void)stream_once;
    x3_matmul_kslice_scalar_range(w, xh_slice, 0, m, kt0, kt0, kt1, nt_lo, nt_hi, acc_ptrs, !accumulate);
}

void x3_finalize_band(const X3BodyView & w, int blk128, const float * const * slice_accs, int n_slices,
                      float xsum_total, float * y_blk, int acc_blk) {
    if (!w.svh || !slice_accs || n_slices <= 0 || !y_blk || blk128 < 0 || blk128 >= w.rows / 128)
        throw std::invalid_argument("cpu_x3: invalid x3_finalize_band arguments");
    const float kinv = k_mul1_inv();
    const float xbias = xsum_total * (1024.0f * kinv + k_mul1_bias());
    const int base = (acc_blk >= 0 ? acc_blk : blk128) * 128;
    const uint16_t * sv = w.svh + size_t(blk128) * 128u;
#ifdef TQ_X3_X86
    if (have_f16c()) {
        reduce_scale_band128_avx2(slice_accs, n_slices, base, kinv, xbias, y_blk);
        had128_avx2(y_blk);
        mul_f16_scale128_avx2(y_blk, sv, y_blk);
        return;
    }
    if (have_avx2()) {
        reduce_scale_band128_avx2(slice_accs, n_slices, base, kinv, xbias, y_blk);
        had128_avx2(y_blk);
        for (int r = 0; r < 128; ++r) y_blk[r] *= h2f(sv[r]);
        return;
    }
#endif
    std::memcpy(y_blk, slice_accs[0] + base, 128 * sizeof(float));
    for (int s = 1; s < n_slices; ++s) {
        const float * src = slice_accs[s] + base;
        for (int i = 0; i < 128; ++i) y_blk[i] += src[i];
    }
    for (int i = 0; i < 128; ++i) y_blk[i] = y_blk[i] * kinv + xbias;
    had128_scalar(y_blk);
    for (int r = 0; r < 128; ++r) y_blk[r] *= h2f(sv[r]);
}

void x3_matmul_block_scalar(const X3BodyView & w, const X3PackedInput & xp, int blk128, float * const * y_blk_ptrs) {
    if (!w.trellis || !w.svh || !y_blk_ptrs || !x3_mul1_words_ok(size_t(w.kh) * 8u) || w.cols != xp.cols || blk128 < 0 || blk128 >= w.rows / 128)
        throw std::invalid_argument("cpu_x3: invalid x3_matmul_block_scalar arguments");
    const int words = 8 * w.kh;
    const int tiles_k = w.cols / 16;
    const int tiles_n = w.rows / 16;
    const int nt_base = blk128 * 8;
    const float kinv = k_mul1_inv();

    for (int t = 0; t < xp.m; ++t) std::fill_n(y_blk_ptrs[t], 128, 0.0f);

    for (int kt = 0; kt < tiles_k; ++kt) {
        for (int ntl = 0; ntl < 8; ++ntl) {
            const uint32_t * tile = reinterpret_cast<const uint32_t *>(
                w.trellis + size_t(kt * tiles_n + nt_base + ntl) * size_t(words));
            for (int lane = 0; lane < 32; ++lane) {
                uint32_t win[8];
                mul1_extract8_generic(tile, w.kh, lane * 8, win);
                const int c = lane >> 2;
                const int rp = lane & 3;
                float bs[8];
                for (int q = 0; q < 8; ++q) {
                    const uint32_t p = win[q] * kMul1Const;
                    bs[q] = float((p & 255u) + ((p >> 8) & 255u) + ((p >> 16) & 255u) + (p >> 24));
                }
                for (int t = 0; t < xp.m; ++t) {
                    const float * x8 = xp.xpack.data() + (size_t(t) * size_t(tiles_k) + size_t(kt)) * 32u + size_t(rp) * 8u;
                    const float s0 = bs[0] * x8[0] + bs[1] * x8[1] + bs[2] * x8[2] + bs[3] * x8[3];
                    const float s1 = bs[4] * x8[4] + bs[5] * x8[5] + bs[6] * x8[6] + bs[7] * x8[7];
                    y_blk_ptrs[t][ntl * 16 + c] += s0;
                    y_blk_ptrs[t][ntl * 16 + c + 8] += s1;
                }
            }
        }
    }

    const uint16_t * sv = w.svh + size_t(blk128) * 128;
    for (int t = 0; t < xp.m; ++t) {
        float * yblk = y_blk_ptrs[t];
        const float xb = xp.xbias[size_t(t)];
        for (int r = 0; r < 128; ++r) yblk[r] = yblk[r] * kinv + xb;
        had128_scalar(yblk);
        for (int r = 0; r < 128; ++r) yblk[r] *= h2f(sv[r]);
    }
}

void x3_matmul_block(const X3BodyView & w, const X3PackedInput & xp, int blk128, float * const * y_blk_ptrs) {
    if (!w.trellis || !w.svh || !y_blk_ptrs || !x3_mul1_words_ok(size_t(w.kh) * 8u) || w.cols != xp.cols || blk128 < 0 || blk128 >= w.rows / 128)
        throw std::invalid_argument("cpu_x3: invalid x3_matmul_block arguments");
    if (xp.m <= 0) return;
#ifdef TQ_X3_X86
    if (have_avx2()) {
        switch (w.kh) {
            case 2: dispatch_m_avx2<2>(w, xp, blk128, y_blk_ptrs); return;
            case 3: dispatch_m_avx2<3>(w, xp, blk128, y_blk_ptrs); return;
            case 4: dispatch_m_avx2<4>(w, xp, blk128, y_blk_ptrs); return;
            case 5: dispatch_m_avx2<5>(w, xp, blk128, y_blk_ptrs); return;
            case 6: dispatch_m_avx2<6>(w, xp, blk128, y_blk_ptrs); return;
            case 7: dispatch_m_avx2<7>(w, xp, blk128, y_blk_ptrs); return;
            case 8: dispatch_m_avx2<8>(w, xp, blk128, y_blk_ptrs); return;
            case 9: dispatch_m_avx2<9>(w, xp, blk128, y_blk_ptrs); return;
            default: dispatch_m_avx2<0>(w, xp, blk128, y_blk_ptrs); return;
        }
    }
#endif
    x3_matmul_block_scalar(w, xp, blk128, y_blk_ptrs);
}

void x3_dequant_f32(const X3BodyView & w, float * out_row_major) {
    if (!w.trellis || !w.suh || !w.svh || !out_row_major || !x3_mul1_words_ok(size_t(w.kh) * 8u) ||
        w.rows <= 0 || w.cols <= 0 || (w.rows & 127) != 0 || (w.cols & 127) != 0) {
        throw std::invalid_argument("cpu_x3: invalid x3_dequant_f32 arguments");
    }
    const int words = 8 * w.kh;
    const int tiles_n = w.rows / 16;
    const int r_blks = w.rows / 128;
    const int c_blks = w.cols / 128;
    const float kinv = k_mul1_inv();
    const float bias = 1024.0f * kinv + k_mul1_bias();

    std::vector<float> blk(128u * 128u);
    float col_tmp[128];
    float su_blk[128], sv_blk[128];

    for (int rb = 0; rb < r_blks; ++rb) {
        const int r_base = rb * 128;
        for (int r = 0; r < 128; ++r) sv_blk[r] = h2f(w.svh[size_t(r_base + r)]);
        for (int cb = 0; cb < c_blks; ++cb) {
            const int c_base = cb * 128;
            for (int c = 0; c < 128; ++c) su_blk[c] = h2f(w.suh[size_t(c_base + c)]);

            for (int ktl = 0; ktl < 8; ++ktl) {
                const int kt = cb * 8 + ktl;
                for (int ntl = 0; ntl < 8; ++ntl) {
                    const int nt = rb * 8 + ntl;
                    const uint32_t * tile = reinterpret_cast<const uint32_t *>(
                        w.trellis + (size_t(kt) * size_t(tiles_n) + size_t(nt)) * size_t(words));
                    for (int lane = 0; lane < 32; ++lane) {
                        uint32_t win[8];
                        mul1_extract8_generic(tile, w.kh, lane * 8, win);
                        const int c = lane >> 2;
                        const int rp = lane & 3;
                        const int k_idx[4] = {rp * 2, rp * 2 + 1, rp * 2 + 8, rp * 2 + 9};
                        float vals[8];
                        for (int q = 0; q < 8; ++q) {
                            const uint32_t p = win[q] * kMul1Const;
                            const float bs = float((p & 255u) + ((p >> 8) & 255u) + ((p >> 16) & 255u) + (p >> 24));
                            vals[q] = bs * kinv + bias;
                        }
                        float * row0 = blk.data() + size_t(ntl * 16 + c) * 128u + size_t(ktl * 16);
                        float * row1 = blk.data() + size_t(ntl * 16 + c + 8) * 128u + size_t(ktl * 16);
                        for (int q = 0; q < 4; ++q) {
                            row0[k_idx[q]] = vals[q];
                            row1[k_idx[q]] = vals[q + 4];
                        }
                    }
                }
            }

            // Right-multiply by H128 (along each row of the 128x128 block).
            for (int r = 0; r < 128; ++r) {
                had128_scalar(blk.data() + size_t(r) * 128u);
            }
            // Left-multiply by H128 (along each column) and apply diag(svh) * (.) * diag(suh).
            for (int c = 0; c < 128; ++c) {
                for (int r = 0; r < 128; ++r) col_tmp[r] = blk[size_t(r) * 128u + size_t(c)];
                had128_scalar(col_tmp);
                const float su = su_blk[c];
                for (int r = 0; r < 128; ++r) {
                    out_row_major[size_t(r_base + r) * size_t(w.cols) + size_t(c_base + c)] =
                        col_tmp[r] * sv_blk[r] * su;
                }
            }
        }
    }
}

void x3_dequant_records_f32(const void * raw, size_t raw_bytes, float * dst, int64_t rows, int64_t cols,
                            const std::string & name) {
    if (!raw || !dst || rows <= 0 || cols <= 0)
        throw std::runtime_error("cpu_x3: invalid X3 decode arguments for " + name);
    const auto * bytes = static_cast<const uint8_t *>(raw);
    size_t pos = 0;
    int64_t row_off = 0;
    while (pos < raw_bytes) {
        if (raw_bytes - pos < sizeof(X3Record))
            throw std::runtime_error("cpu_x3: truncated X3Record in " + name);
        X3Record rec{};
        std::memcpy(&rec, bytes + pos, sizeof(rec));
        if (!x3_record_valid(rec) || rec.codec != X3_CODEC_MUL1 || rec.flags != 0u)
            throw std::runtime_error("cpu_x3: unsupported X3Record in " + name);
        if (int64_t(rec.cols) != cols || (rec.rows % 128u) != 0u || (rec.cols % 128u) != 0u ||
            rec.rows > uint32_t(rows - row_off) || !x3_mul1_words_ok(rec.words))
            throw std::runtime_error("cpu_x3: X3Record shape mismatch in " + name);
        const size_t tb = size_t(rec.rows / 16u) * size_t(rec.cols / 16u) * size_t(rec.words) * 2u;
        const size_t body_bytes = tb + (size_t(rec.rows) + size_t(rec.cols)) * 2u;
        if (body_bytes > raw_bytes - pos - sizeof(X3Record))
            throw std::runtime_error("cpu_x3: X3Record payload overrun in " + name);
        X3BodyView view{};
        if (!x3_body_parse(bytes + pos + sizeof(X3Record), body_bytes, int(rec.rows), int(rec.cols), view))
            throw std::runtime_error("cpu_x3: invalid X3 mul1 body in " + name);
        x3_dequant_f32(view, dst + size_t(row_off) * size_t(cols));
        row_off += int64_t(rec.rows);
        pos += sizeof(X3Record) + body_bytes;
    }
    if (row_off != rows)
        throw std::runtime_error("cpu_x3: X3Record total rows mismatch for " + name);
}

}}  // namespace tqllm::cpu
