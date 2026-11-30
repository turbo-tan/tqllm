#pragma once
// Inkling-2 expert activation (SiTU) and its int8 requantization on the CPU, bit-equal to
// shaders/inkling_expert_activate.comp (tests/vulkan_ops.cpp checks it)
#include "cpu_kquant.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define TQ_SITU_AVX2 1
#endif

namespace tqllm {
// SiTU + int8 requantization with the same IEEE steps as shaders/inkling_expert_activate.comp (mul / add, never fused: the
// including file is built with -ffp-contract=off; a
// bit-trick reciprocal refined by Newton steps, exp / expm1 by range reduction and a polynomial; no libm, no division),
// so an expert activated on the card and one activated here give the same bits: with libm / device tanh and exp a
// reply depended on which experts earlier requests had made resident
namespace situ {
inline float f32(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }
inline uint32_t u32(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
const float kLog2e = f32(0x3fb8aa3bu), kLn2Hi = f32(0x3f317200u), kLn2Lo = f32(0x35bfbe8eu), kInv127 = f32(0x3c010204u);
const float kC[6] = {f32(0x39500d01u), f32(0x3ab60b61u), f32(0x3c088889u), f32(0x3d2aaaabu), f32(0x3e2aaaabu), f32(0x3f000000u)};
constexpr uint32_t kRcpMagic = 0x7EF311C3u;
inline float mad(float a, float b, float c) { const float m = a * b; return m + c; }
inline float rcp(float d) {  // d > 0
    float r = f32(kRcpMagic - u32(d));
    for (int i = 0; i < 4; ++i) { const float e = mad(-d, r, 1.f); r = mad(r, e, r); }
    return r;
}
// x in [-80, 80]: expm1(r) for x = n ln2 + r, and 2^n
inline float reduce(float x, float & s) {
    const float n = std::nearbyint(x * kLog2e);
    float r = mad(-n, kLn2Hi, x);
    r = mad(-n, kLn2Lo, r);
    float p = kC[0];
    for (int i = 1; i < 6; ++i) p = mad(p, r, kC[i]);
    s = f32(uint32_t(int32_t(n) + 127) << 23);
    return mad(r * r, p, r);
}
inline float tanh9(float y) {  // y in [-9, 9]
    float s;
    const float q = reduce(y + y, s);
    const float e = mad(q, s, s - 1.f);
    return e * rcp(e + 2.f);
}
inline float value(float g, float u, float gc, float igc, float uc, float iuc) {
    const float tg = tanh9(std::min(9.f, std::max(-9.f, g * igc)));
    const float tu = tanh9(std::min(9.f, std::max(-9.f, u * iuc)));
    float s;
    const float q = reduce(std::min(80.f, std::max(-80.f, -g)), s);
    const float sig = rcp(1.f + mad(q, s, s));
    return (((gc * tg) * sig) * uc) * tu;
}
#ifdef TQ_SITU_AVX2
__attribute__((target("avx2,fma"))) inline __m256 rcp8(__m256 d) {
    __m256 r = _mm256_castsi256_ps(_mm256_sub_epi32(_mm256_set1_epi32(int(kRcpMagic)), _mm256_castps_si256(d)));
    const __m256 one = _mm256_set1_ps(1.f);
    for (int i = 0; i < 4; ++i) { const __m256 e = _mm256_sub_ps(one, _mm256_mul_ps(d, r)); r = _mm256_add_ps(_mm256_mul_ps(r, e), r); }
    return r;
}
__attribute__((target("avx2,fma"))) inline __m256 reduce8(__m256 x, __m256 & s) {
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(kLog2e)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_sub_ps(x, _mm256_mul_ps(n, _mm256_set1_ps(kLn2Hi)));
    r = _mm256_sub_ps(r, _mm256_mul_ps(n, _mm256_set1_ps(kLn2Lo)));
    __m256 p = _mm256_set1_ps(kC[0]);
    for (int i = 1; i < 6; ++i) p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(kC[i]));
    s = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23));
    return _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(r, r), p), r);
}
__attribute__((target("avx2,fma"))) inline __m256 tanh8(__m256 y) {
    __m256 s;
    const __m256 q = reduce8(_mm256_add_ps(y, y), s);
    const __m256 e = _mm256_add_ps(_mm256_mul_ps(q, s), _mm256_sub_ps(s, _mm256_set1_ps(1.f)));
    return _mm256_mul_ps(e, rcp8(_mm256_add_ps(e, _mm256_set1_ps(2.f))));
}
__attribute__((target("avx2,fma"))) inline void values8(float * gate, const float * up, uint32_t cols, float gs, float us, float gc,
                                                 float igc, float uc, float iuc) {
    const __m256 lo9 = _mm256_set1_ps(-9.f), hi9 = _mm256_set1_ps(9.f), lo80 = _mm256_set1_ps(-80.f), hi80 = _mm256_set1_ps(80.f);
    const __m256 sign = _mm256_set1_ps(-0.f);
    for (uint32_t i = 0; i < cols; i += 8) {
        const __m256 g = _mm256_mul_ps(_mm256_loadu_ps(gate + i), _mm256_set1_ps(gs));
        const __m256 u = _mm256_mul_ps(_mm256_loadu_ps(up + i), _mm256_set1_ps(us));
        const __m256 tg = tanh8(_mm256_min_ps(hi9, _mm256_max_ps(lo9, _mm256_mul_ps(g, _mm256_set1_ps(igc)))));
        const __m256 tu = tanh8(_mm256_min_ps(hi9, _mm256_max_ps(lo9, _mm256_mul_ps(u, _mm256_set1_ps(iuc)))));
        __m256 s;
        const __m256 q = reduce8(_mm256_min_ps(hi80, _mm256_max_ps(lo80, _mm256_xor_ps(g, sign))), s);
        const __m256 sig = rcp8(_mm256_add_ps(_mm256_set1_ps(1.f), _mm256_add_ps(_mm256_mul_ps(q, s), s)));
        __m256 v = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(gc), tg), sig);
        v = _mm256_mul_ps(_mm256_mul_ps(v, _mm256_set1_ps(uc)), tu);
        _mm256_storeu_ps(gate + i, v);
    }
}
#endif
// SiTU of (gate x gs, up x us) into int8 blocks of `block`: scale = block max x (1/127), q = round-even(v x rcp(scale)),
// the Xq layout cpu::kq_matvec reads (sum16: sums of 16 values, zero past a short last block)
inline void activate(float * gate, const float * up, uint32_t cols, float gs, float us, float gc, float uc, int block, cpu::Xq & out) {
    const float igc = 1.f / gc, iuc = 1.f / uc;
    uint32_t i = 0;
#ifdef TQ_SITU_AVX2
    static const bool avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (avx2) { values8(gate, up, cols & ~7u, gs, us, gc, igc, uc, iuc); i = cols & ~7u; }
#endif
    for (; i < cols; ++i) gate[i] = value(gate[i] * gs, up[i] * us, gc, igc, uc, iuc);
    const int nb = (int(cols) + block - 1) / block, sum_count = block / 16;
    out.block = block; out.cols = int(cols);
    out.q.resize(cols); out.d.resize(size_t(nb)); out.sum16.assign(size_t(nb) * sum_count, 0);
    for (int k = 0; k < nb; ++k) {
        const int first = k * block, len = std::min(block, int(cols) - first);
        float m = 0.f;
        for (int j = 0; j < len; ++j) m = std::max(m, std::fabs(gate[first + j]));
        const float scale = m * kInv127, inv = scale > 0.f ? rcp(scale) : 0.f;
        out.d[size_t(k)] = scale;
        for (int j = 0; j < len; ++j) {
            const float r = std::nearbyint(gate[first + j] * inv);
            out.q[size_t(first + j)] = int8_t(std::min(127.f, std::max(-127.f, r)));
        }
        for (int g = 0; g < len / 16; ++g) {
            int sum = 0;
            for (int j = 0; j < 16; ++j) sum += out.q[size_t(first + g * 16 + j)];
            out.sum16[size_t(k) * sum_count + g] = int16_t(sum);
        }
    }
}
}  // namespace situ
}  // namespace tqllm
