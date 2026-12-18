#pragma once
// Internal read-only GGUF IQ tables and AVX2 helpers shared between cpu_iq.cpp and cpu_iq_q8.cpp.
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) && !defined(_MSC_VER)
#include <immintrin.h>
#define TQ_IQ_X86 1
#endif

namespace tqllm { namespace cpu { namespace iq_detail {

extern const uint64_t kIq2XxsGrid[256];
extern const uint64_t kIq2XsGrid[512];
extern const uint64_t kIq2SGrid[1024];
extern const uint32_t kIq3XxsGrid[256];
extern const uint32_t kIq3SGrid[512];
extern const uint64_t kIq1SGrid[2048];
extern const uint8_t  kSignsIq2Xs[128];
extern const int8_t   kValuesIq4Nl[16];

inline uint16_t rd16(const uint8_t * p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint32_t rd32(const uint8_t * p) { uint32_t v; std::memcpy(&v, p, 4); return v; }

// Runtime AVX2 + FMA + F16C capability check (defined once in cpu_iq.cpp).
bool have_avx2();

#ifdef TQ_IQ_X86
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
#endif

}}}  // namespace tqllm::cpu::iq_detail
