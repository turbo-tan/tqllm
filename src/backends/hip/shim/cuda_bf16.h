#pragma once
// Isolated BEFORE PRIVATE CUDA BF16 header alias for AMD ROCm/HIP targets.
// HIP-Clang compiles against <hip/hip_bf16.h>; plain host C++ compilers (e.g. GCC) receive a trivial
// 2-byte aligned __hip_bfloat16 storage definition matching ROCm's layout and mangled name (the same
// host-GCC pattern ROCm uses in hip_fp16_gcc.h, because amd_hip_bf16.h uses Clang-only intrinsics).
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif

#include <bit>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__HIPCC__)
#include <hip/hip_bf16.h>

using __nv_bfloat16 = __hip_bfloat16;
using __nv_bfloat162 = __hip_bfloat162;
using __nv_bfloat16_raw = __hip_bfloat16_raw;

// ROCm 7.x's __hip_bfloat162 has a user-declared copy constructor (not trivially copyable); convert via its
// trivially-copyable __hip_bfloat162_raw representation so wave32 shuffles in shim/cuda_runtime.h stay UB-free.
namespace tqllm_hip_shim {
template <class T>
struct ShflBits;

template <>
struct ShflBits<__hip_bfloat162> {
    static constexpr bool kSupported = true;
    __device__ __forceinline__ static int to_i32(__hip_bfloat162 val) {
        const __hip_bfloat162_raw raw = static_cast<__hip_bfloat162_raw>(val);
        static_assert(sizeof(raw) == 4 && std::is_trivially_copyable_v<__hip_bfloat162_raw>);
        return __builtin_bit_cast(int, raw);
    }
    __device__ __forceinline__ static __hip_bfloat162 from_i32(int bits) {
        return __hip_bfloat162(__builtin_bit_cast(__hip_bfloat162_raw, bits));
    }
};
}  // namespace tqllm_hip_shim
#endif

namespace tqllm_hip_bf16_detail {
// Exact IEEE-754 round-to-nearest-even FP32 -> BF16 with canonical quiet NaN 0x7FFFu (matches CUDA __float2bfloat16_rn).
#if defined(__HIPCC__)
static __host__ __device__ __forceinline__
#else
static inline
#endif
uint16_t f32_to_bf16_rn_bits(float f) noexcept {
    uint32_t u = 0;
#if defined(__HIP_DEVICE_COMPILE__)
    u = __float_as_uint(f);
#else
    std::memcpy(&u, &f, sizeof(u));
#endif
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FFFu;
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
}  // namespace tqllm_hip_bf16_detail

#if defined(__HIPCC__)
static __host__ __device__ __forceinline__ __nv_bfloat16 __float2bfloat16_rn(float f) {
    return __ushort_as_bfloat16(tqllm_hip_bf16_detail::f32_to_bf16_rn_bits(f));
}

static __host__ __device__ __forceinline__ __nv_bfloat162 __floats2bfloat162_rn(float a, float b) {
    return __nv_bfloat162(__float2bfloat16_rn(a), __float2bfloat16_rn(b));
}

__device__ __forceinline__ __nv_bfloat16 __ldg(const __nv_bfloat16 * ptr) { return *ptr; }
#else
static inline float bf16_bits_to_f32(unsigned short bits) noexcept {
    const uint32_t u = uint32_t(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct __attribute__((aligned(2))) __hip_bfloat16 {
  protected:
    unsigned short __x;

  public:
    __hip_bfloat16() = default;
    __hip_bfloat16(double) = delete;  // avoid silent float double-rounding on host
    explicit operator float() const noexcept { return bf16_bits_to_f32(__x); }
};

static_assert(sizeof(__hip_bfloat16) == 2 && alignof(__hip_bfloat16) == 2 &&
              std::is_trivially_copyable_v<__hip_bfloat16>);

using __nv_bfloat16 = __hip_bfloat16;

static inline unsigned short __bfloat16_as_ushort(__nv_bfloat16 v) noexcept {
    return std::bit_cast<unsigned short>(v);
}

static inline __nv_bfloat16 __ushort_as_bfloat16(unsigned short u) noexcept {
    return std::bit_cast<__nv_bfloat16>(u);
}

static inline float __bfloat162float(__nv_bfloat16 v) noexcept {
    return bf16_bits_to_f32(__bfloat16_as_ushort(v));
}

static inline __nv_bfloat16 __float2bfloat16_rn(float f) noexcept {
    return __ushort_as_bfloat16(tqllm_hip_bf16_detail::f32_to_bf16_rn_bits(f));
}
#endif
