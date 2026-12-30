#pragma once
// Native AMD ROCm/HIP wave32 device primitives for RDNA3 / RDNA4 (gfx11xx / gfx12xx).
// Route, never emulate: no software emulation of NVIDIA mma.sync m16n8 or ldmatrix.
#include <cuda_runtime.h>
#ifndef TQLLM_HIP_SHIM_API
#error "hip_device.cuh requires src/backends/hip/shim ahead of system CUDA headers"
#endif

#include <cstdint>
#include <stdexcept>
#include <string>

namespace tqllm_hip {

// Consume any launch error before throwing so caught failures (e.g. fit_try_load) never leave a sticky error.
inline void check_launch(const char * what) {
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

constexpr uint32_t kWave32Mask = 0xffffffffu;

// Wave32 warp-shuffle & vote primitives on RDNA3/RDNA4 (gfx11xx / gfx12xx).
// Delegates to the single wave32 implementation in shim/cuda_runtime.h (no ROCm __hip_check_mask
// waterfall loop; native DPP / ds_swizzle / permlanex16 / readlane fast paths for compile-time constants).
template <class T>
__device__ __forceinline__ T shfl(uint32_t mask, T val, int src_lane, int width = 32) {
    return ::__shfl_sync(mask, val, src_lane, width);
}

template <class T>
__device__ __forceinline__ T shfl_xor(uint32_t mask, T val, int lane_mask, int width = 32) {
    return ::__shfl_xor_sync(mask, val, lane_mask, width);
}

template <class T>
__device__ __forceinline__ T shfl_down(uint32_t mask, T val, unsigned int delta, int width = 32) {
    return ::__shfl_down_sync(mask, val, delta, width);
}

__device__ __forceinline__ uint32_t ballot(uint32_t mask, int pred) {
    return ::__ballot_sync(mask, pred);
}

// Bitwise OR across the lanes in `mask` (avoids ROCm 7.1's __reduce_or_sync fallback which uses logical ||).
__device__ __forceinline__ unsigned int reduce_or(uint32_t mask, unsigned int val) {
    if (mask == kWave32Mask) {
        val |= shfl_xor(mask, val, 16, 32);
        val |= shfl_xor(mask, val, 8, 32);
        val |= shfl_xor(mask, val, 4, 32);
        val |= shfl_xor(mask, val, 2, 32);
        val |= shfl_xor(mask, val, 1, 32);
        return val;
    }
    if (mask == 0x0000ffffu || mask == 0xffff0000u) {
        val |= shfl_xor(mask, val, 8, 16);
        val |= shfl_xor(mask, val, 4, 16);
        val |= shfl_xor(mask, val, 2, 16);
        val |= shfl_xor(mask, val, 1, 16);
        return val;
    }
    unsigned int rem = mask;
    unsigned int acc = 0u;
    while (rem) {
        const int src = __ffs(static_cast<int>(rem)) - 1;
        acc |= shfl(mask, val, src, 32);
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
