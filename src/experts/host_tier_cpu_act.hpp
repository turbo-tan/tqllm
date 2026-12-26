#pragma once
// Stateless FP32/BF16 rounding and MoE activation helpers for HostTierCpuExec.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include <immintrin.h>
#define TQ_HT_ACT_X86 1
#endif

namespace tqllm {
namespace host_tier_act {

inline uint16_t f2bf(float v) {  // round-to-nearest-even FP32 -> BF16
    uint32_t u;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) return uint16_t((u >> 16) | ((u & 0xFFFFu) ? 0x40u : 0u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

inline float bf_round(float v) {
    const uint32_t u = uint32_t(f2bf(v)) << 16;
    float out;
    std::memcpy(&out, &u, 4);
    return out;
}

inline void swiglu_scalar(const float * gate, const float * up, float * dst, int n, float limit) {
    for (int j = 0; j < n; ++j) {
        float gv = bf_round(gate[j]);
        float uv = bf_round(up[j]);
        if (limit > 1e-6f) {
            gv = std::min(gv, limit);
            uv = std::clamp(uv, -limit, limit);
        }
        dst[j] = gv / (1.0f + std::exp(-gv)) * uv;
    }
}

inline void clamped_relu_sqr_scalar(const float * up, float * dst, int n, float rclamp) {
    for (int j = 0; j < n; ++j) {
        const float uv = bf_round(up[j]);
        if (!(uv > 0.0f)) {
            dst[j] = 0.0f;
        } else {
            const float c = (rclamp > 0.0f) ? (rclamp * std::tanh(uv / rclamp)) : uv;
            dst[j] = c * c;
        }
    }
}

#ifdef TQ_HT_ACT_X86
__attribute__((target("avx2"), always_inline))
inline __m256i f2bf_cvt8_avx2(__m256i u, __m256i exp_mask, __m256i low_mask, __m256i round_base,
                              __m256i one, __m256i qnan_bit, __m256i zero) {
    const __m256i is_spec = _mm256_cmpeq_epi32(_mm256_and_si256(u, exp_mask), exp_mask);
    const __m256i is_nan = _mm256_andnot_si256(_mm256_cmpeq_epi32(_mm256_and_si256(u, low_mask), zero), is_spec);
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), one);
    const __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(u, _mm256_add_epi32(round_base, lsb)), 16);
    const __m256i spec_val = _mm256_or_si256(_mm256_srli_epi32(u, 16), _mm256_and_si256(is_nan, qnan_bit));
    return _mm256_blendv_epi8(rounded, spec_val, is_spec);
}

// 6th-order range-reduced exp(z) for z in [-87, 87] (max rel error < 5e-7).
__attribute__((target("avx2,fma"), always_inline))
inline __m256 exp_poly_avx2(__m256 z) {
    const __m256 one_f = _mm256_set1_ps(1.0f);
    const __m256 inv_ln2 = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2 = _mm256_set1_ps(0.6931471805599453f);
    const __m256 kf = _mm256_round_ps(_mm256_mul_ps(z, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r = _mm256_fnmadd_ps(kf, ln2, z);
    __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(1.0f / 720.0f), r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, one_f);
    p = _mm256_fmadd_ps(p, r, one_f);
    const __m256i ki = _mm256_cvtps_epi32(kf);
    const __m256 pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23));
    return _mm256_mul_ps(p, pow2);
}

__attribute__((target("avx2,fma")))
inline void swiglu_avx2(const float * gate, const float * up, float * dst, int n, float limit) {
    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
    const __m256i low_mask = _mm256_set1_epi32(0x0000FFFF);
    const __m256i round_base = _mm256_set1_epi32(0x00007FFF);
    const __m256i one_i = _mm256_set1_epi32(1);
    const __m256i qnan_bit = _mm256_set1_epi32(0x0040);
    const __m256i zero_i = _mm256_setzero_si256();
    const __m256 one_f = _mm256_set1_ps(1.0f);
    const __m256 zero_f = _mm256_setzero_ps();
    const __m256 neg87 = _mm256_set1_ps(-87.0f);
    const __m256 pos87 = _mm256_set1_ps(87.0f);
    const __m256 lim_v = _mm256_set1_ps(limit);
    const __m256 nlim_v = _mm256_set1_ps(-limit);
    const bool do_clamp = limit > 1e-6f;
    int j = 0;
    for (; j + 8 <= n; j += 8) {
        const __m256i rg = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(gate + j));
        const __m256i ru = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(up + j));
        const __m256i g_bf =
            _mm256_slli_epi32(f2bf_cvt8_avx2(rg, exp_mask, low_mask, round_base, one_i, qnan_bit, zero_i), 16);
        const __m256i u_bf =
            _mm256_slli_epi32(f2bf_cvt8_avx2(ru, exp_mask, low_mask, round_base, one_i, qnan_bit, zero_i), 16);
        const __m256i nonfin = _mm256_or_si256(_mm256_cmpeq_epi32(_mm256_and_si256(g_bf, exp_mask), exp_mask),
                                               _mm256_cmpeq_epi32(_mm256_and_si256(u_bf, exp_mask), exp_mask));
        if (_mm256_movemask_epi8(nonfin) != 0) {
            swiglu_scalar(gate + j, up + j, dst + j, 8, limit);
            continue;
        }
        __m256 gv = _mm256_castsi256_ps(g_bf);
        __m256 uv = _mm256_castsi256_ps(u_bf);
        if (do_clamp) {
            gv = _mm256_min_ps(gv, lim_v);
            uv = _mm256_min_ps(_mm256_max_ps(uv, nlim_v), lim_v);
        }
        const __m256 z = _mm256_min_ps(_mm256_max_ps(_mm256_sub_ps(zero_f, gv), neg87), pos87);
        const __m256 silu = _mm256_div_ps(gv, _mm256_add_ps(one_f, exp_poly_avx2(z)));
        const __m256 out = _mm256_mul_ps(_mm256_blendv_ps(zero_f, silu, _mm256_cmp_ps(gv, neg87, _CMP_GE_OQ)), uv);
        _mm256_storeu_ps(dst + j, out);
    }
    if (j < n) swiglu_scalar(gate + j, up + j, dst + j, n - j, limit);
}

__attribute__((target("avx2,fma")))
inline void clamped_relu_sqr_avx2(const float * up, float * dst, int n, float rclamp) {
    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
    const __m256i low_mask = _mm256_set1_epi32(0x0000FFFF);
    const __m256i round_base = _mm256_set1_epi32(0x00007FFF);
    const __m256i one_i = _mm256_set1_epi32(1);
    const __m256i qnan_bit = _mm256_set1_epi32(0x0040);
    const __m256i zero_i = _mm256_setzero_si256();
    const __m256 zero_f = _mm256_setzero_ps();
    const __m256 one_f = _mm256_set1_ps(1.0f);
    const __m256 clamp_v = _mm256_set1_ps(rclamp);
    const __m256 inv_clamp = _mm256_set1_ps(rclamp > 0.0f ? (1.0f / rclamp) : 0.0f);
    const __m256 max_t = _mm256_set1_ps(10.0f);
    const __m256 small_thresh = _mm256_set1_ps(1e-3f);
    const __m256 neg2 = _mm256_set1_ps(-2.0f);

    int j = 0;
    for (; j + 8 <= n; j += 8) {
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(up + j));
        const __m256i bf16 = f2bf_cvt8_avx2(raw, exp_mask, low_mask, round_base, one_i, qnan_bit, zero_i);
        const __m256 uv = _mm256_castsi256_ps(_mm256_slli_epi32(bf16, 16));
        const __m256 pos_mask = _mm256_cmp_ps(uv, zero_f, _CMP_GT_OQ);
        if (_mm256_movemask_ps(pos_mask) == 0) {
            _mm256_storeu_ps(dst + j, zero_f);
            continue;
        }
        __m256 c = uv;
        if (rclamp > 0.0f) {
            const __m256 t = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(uv, inv_clamp), zero_f), max_t);
            const __m256 em2x = exp_poly_avx2(_mm256_mul_ps(neg2, t));
            __m256 th = _mm256_div_ps(_mm256_sub_ps(one_f, em2x), _mm256_add_ps(one_f, em2x));
            th = _mm256_blendv_ps(th, t, _mm256_cmp_ps(t, small_thresh, _CMP_LT_OQ));
            c = _mm256_mul_ps(clamp_v, th);
        }
        const __m256 sq = _mm256_mul_ps(c, c);
        _mm256_storeu_ps(dst + j, _mm256_and_ps(sq, pos_mask));
    }
    if (j < n) clamped_relu_sqr_scalar(up + j, dst + j, n - j, rclamp);
}

__attribute__((target("avx2")))
inline void f2bf_row_avx2(const float * src, uint16_t * dst, int n) {
    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
    const __m256i low_mask = _mm256_set1_epi32(0x0000FFFF);
    const __m256i round_base = _mm256_set1_epi32(0x00007FFF);
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i qnan_bit = _mm256_set1_epi32(0x0040);
    const __m256i zero = _mm256_setzero_si256();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256i b0 = f2bf_cvt8_avx2(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i)),
                                          exp_mask, low_mask, round_base, one, qnan_bit, zero);
        const __m256i b1 = f2bf_cvt8_avx2(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i + 8)),
                                          exp_mask, low_mask, round_base, one, qnan_bit, zero);
        const __m256i packed = _mm256_packus_epi32(b0, b1);
        const __m256i ordered = _mm256_permute4x64_epi64(packed, 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), ordered);
    }
    for (; i < n; ++i) dst[i] = f2bf(src[i]);
}
#endif

inline void swiglu_range(const float * gate, const float * up, float * dst, int n, float limit) {
#ifdef TQ_HT_ACT_X86
    static const bool avx2_fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (avx2_fma && n >= 8) {
        swiglu_avx2(gate, up, dst, n, limit);
        return;
    }
#endif
    swiglu_scalar(gate, up, dst, n, limit);
}

inline void clamped_relu_sqr_range(const float * up, float * dst, int n, float rclamp) {
#ifdef TQ_HT_ACT_X86
    static const bool avx2_fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (avx2_fma && n >= 8) {
        clamped_relu_sqr_avx2(up, dst, n, rclamp);
        return;
    }
#endif
    clamped_relu_sqr_scalar(up, dst, n, rclamp);
}

inline void f2bf_row(const float * src, uint16_t * dst, int n) {
#ifdef TQ_HT_ACT_X86
    static const bool avx2 = __builtin_cpu_supports("avx2");
    if (avx2 && n >= 16) {
        f2bf_row_avx2(src, dst, n);
        return;
    }
#endif
    for (int i = 0; i < n; ++i) dst[i] = f2bf(src[i]);
}

#undef TQ_HT_ACT_X86

}  // namespace host_tier_act
}  // namespace tqllm
