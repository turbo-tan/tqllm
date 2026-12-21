#pragma once
// x86 ISA helpers that build on GCC / Clang and MSVC. GCC / Clang compile AVX2 kernels in a baseline translation unit
// through target attributes; MSVC needs none (its intrinsics emit VEX code in any TU, without /arch:AVX2, so the
// baseline code around them stays SSE2 and a pre-AVX2 CPU never runs a VEX instruction). Either way the kernels run
// only after cpu_has_avx2_fma_f16c() (cpuid + OS AVX state).
#if defined(_MSC_VER) && !defined(__clang__)
#define TQ_TARGET(isa)
#include <immintrin.h>
#include <intrin.h>
// fp16 -> fp32 scalar (MSVC has no _cvtsh_ss)
#define TQ_CVTSH_SS(h) _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))))
namespace tqllm::cpu_backend {
inline bool cpuid_avx2_fma_f16c() noexcept {
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuid(r, 1);
    const bool osxsave = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1, fma = (r[2] >> 12) & 1, f16c = (r[2] >> 29) & 1;
    if (!(osxsave && avx && fma && f16c)) return false;
    if ((_xgetbv(0) & 6) != 6) return false;  // the OS saves XMM + YMM state
    __cpuidex(r, 7, 0);
    return (r[1] >> 5) & 1;  // AVX2
}
}  // namespace tqllm::cpu_backend
#else
#define TQ_TARGET(isa) __attribute__((target(isa)))
#define TQ_CVTSH_SS(h) _cvtsh_ss(h)
#endif
