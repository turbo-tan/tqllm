#pragma once
// Native AMD ROCm/HIP wave32 device primitives for RDNA3 / RDNA4 (gfx11xx / gfx12xx).
// Route, never emulate: no software emulation of NVIDIA mma.sync m16n8 or ldmatrix.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__GFX11__) && !defined(__GFX12__)
#error "tqLLM HIP device code requires wave32 RDNA3/RDNA4 (gfx11xx / gfx12xx)"
#endif
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-pragma"
#endif
#if !defined(__AMDGCN_WAVEFRONT_SIZE__) || __AMDGCN_WAVEFRONT_SIZE__ != 32
#error "tqLLM HIP device code requires wave32 compilation"
#endif
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#endif

namespace tqllm_hip {

// Consume any launch error before throwing so caught failures (e.g. fit_try_load) never leave a sticky error.
inline void check_launch(const char * what) {
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

constexpr uint32_t kWave32Mask = 0xffffffffu;

// Wave32 wrappers over ROCm 7.x 64-bit warp-sync builtins (keeps native warp-sync enabled globally).
// Cast to unsigned long long (not uint64_t / unsigned long) so non-template overloads like __hip_bfloat162 match on LP64.
template <class T>
__device__ __forceinline__ T shfl(uint32_t mask, T val, int src_lane, int width = 32) {
    return __shfl_sync(static_cast<unsigned long long>(mask), val, src_lane, width);
}

template <class T>
__device__ __forceinline__ T shfl_xor(uint32_t mask, T val, int lane_mask, int width = 32) {
    return __shfl_xor_sync(static_cast<unsigned long long>(mask), val, lane_mask, width);
}

template <class T>
__device__ __forceinline__ T shfl_down(uint32_t mask, T val, unsigned int delta, int width = 32) {
    return __shfl_down_sync(static_cast<unsigned long long>(mask), val, delta, width);
}

__device__ __forceinline__ uint32_t ballot(uint32_t mask, int pred) {
    return static_cast<uint32_t>(::__ballot_sync(static_cast<unsigned long long>(mask), pred));
}

// Bitwise OR across the lanes in `mask` (avoids ROCm 7.1's __reduce_or_sync fallback which uses logical ||).
__device__ __forceinline__ unsigned int reduce_or(uint32_t mask, unsigned int val) {
    const unsigned long long m64 = static_cast<unsigned long long>(mask);
    if (mask == kWave32Mask) {
        val |= ::__shfl_xor_sync(m64, val, 16, 32);
        val |= ::__shfl_xor_sync(m64, val, 8, 32);
        val |= ::__shfl_xor_sync(m64, val, 4, 32);
        val |= ::__shfl_xor_sync(m64, val, 2, 32);
        val |= ::__shfl_xor_sync(m64, val, 1, 32);
        return val;
    }
    if (mask == 0x0000ffffu || mask == 0xffff0000u) {
        val |= ::__shfl_xor_sync(m64, val, 8, 16);
        val |= ::__shfl_xor_sync(m64, val, 4, 16);
        val |= ::__shfl_xor_sync(m64, val, 2, 16);
        val |= ::__shfl_xor_sync(m64, val, 1, 16);
        return val;
    }
    unsigned int rem = mask;
    unsigned int acc = 0u;
    while (rem) {
        const int src = __ffs(static_cast<int>(rem)) - 1;
        acc |= ::__shfl_sync(m64, val, src, 32);
        rem &= rem - 1u;
    }
    return acc;
}

// Native 4-way 8-bit integer dot-product accumulate (v_dot4_i32_iu8 on gfx11 / gfx12).
__device__ __forceinline__ int dp4a_s8(int a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    (void) a;
    (void) b;
    return c;
#endif
}

__device__ __forceinline__ int dp4a_u8s8(unsigned int a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sudot4(false, static_cast<int>(a), true, b, c, false);
#else
    (void) a;
    (void) b;
    return c;
#endif
}

}  // namespace tqllm_hip
