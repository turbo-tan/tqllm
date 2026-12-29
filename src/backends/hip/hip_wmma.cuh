#pragma once
// Generic wave32 16x16x16 INT8 WMMA primitives for AMD RDNA3 (gfx11xx) and RDNA4 (gfx12xx).
// Encapsulates all architecture-specific fragment layouts and Clang builtins in one header so kernels
// remain architecture-neutral with zero #ifdef __GFX11__ / __GFX12__ branching.
#include "hip_device.cuh"

#include <cstdint>

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__GFX11__) && !defined(__GFX12__)
#error "hip_wmma.cuh requires wave32 RDNA3/RDNA4 (__GFX11__ or __GFX12__)"
#endif

namespace tqllm_hip::wmma {

constexpr int kAccRegs = 8;

using I32Acc = int __attribute__((ext_vector_type(8)));

#if defined(__GFX12__)
using I8Frag = int __attribute__((ext_vector_type(2)));
#else
using I8Frag = int __attribute__((ext_vector_type(4)));
#endif

__device__ __forceinline__ I32Acc zero_i32() {
    return I32Acc{0, 0, 0, 0, 0, 0, 0, 0};
}

// Output matrix coordinates for C[a_row][b_row] += sum_{k=0..15} A[a_row][k] * B[b_row][k]:
//   - a_row = out_a_idx(lane, i) for register i in [0, 8)
//   - b_row = out_b_idx(lane)    = lane & 15
__device__ __forceinline__ int out_a_idx(uint32_t lane, int i) {
#if defined(__GFX12__)
    return int((lane >> 4) << 3) + i;
#else
    return (i << 1) + int(lane >> 4);
#endif
}

__device__ __forceinline__ int out_b_idx(uint32_t lane) {
    return int(lane & 15u);
}

// Wavefront-local LDS ordering barrier (no cross-warp CTA stall).
// Ensures LDS stores written by one lane are visible to subsequent LDS loads by other lanes in the same wave32.
__device__ __forceinline__ void wave_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
#endif
}

// Load one 16x16 signed int8 fragment from an 8-byte-aligned 4-uint32 row segment for row = (lane & 15).
__device__ __forceinline__ I8Frag load_i8_frag_seg4(const uint32_t * seg4, uint32_t lane) {
#if defined(__GFX12__)
    const uint2 v = *reinterpret_cast<const uint2 *>(seg4 + ((lane >> 4) << 1));
    return I8Frag{int(v.x), int(v.y)};
#else
    (void) lane;
    const auto * p = reinterpret_cast<const uint2 *>(seg4);
    const uint2 v0 = p[0], v1 = p[1];
    return I8Frag{int(v0.x), int(v0.y), int(v1.x), int(v1.y)};
#endif
}

// Compute C[a][b] += sum_{k=0..15} A[a][k] * B[b][k] across wave32.
// AMD WMMA maps operand A to output index out_a_idx(lane, i) and operand B to out_b_idx(lane) = (lane & 15).
__device__ __forceinline__ I32Acc mma_i8(I8Frag a, I8Frag b, I32Acc c) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#elif defined(__HIP_DEVICE_COMPILE__)
#error "hip_wmma.cuh: unsupported HIP device target for INT8 WMMA"
#else
    (void) a;
    (void) b;
    return c;
#endif
}

}  // namespace tqllm_hip::wmma
