#pragma once
// Generic wave32 16x16x16 INT8 and FP16 WMMA primitives for AMD RDNA3 (gfx11xx) and RDNA4 (gfx12xx).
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
using F32Acc = float __attribute__((ext_vector_type(8)));

#if defined(__GFX12__)
using I8Frag = int __attribute__((ext_vector_type(2)));
using F16Frag = _Float16 __attribute__((ext_vector_type(8)));
#else
using I8Frag = int __attribute__((ext_vector_type(4)));
using F16Frag = _Float16 __attribute__((ext_vector_type(16)));
#endif

__device__ __forceinline__ I32Acc zero_i32() {
    return I32Acc{0, 0, 0, 0, 0, 0, 0, 0};
}

__device__ __forceinline__ F32Acc zero_f32() {
    return F32Acc{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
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

// Load one 16x16 FP16 fragment from a 16-byte-aligned 16-half (32-byte) row for row = (lane & 15).
__device__ __forceinline__ F16Frag load_f16_frag_row(const uint16_t * row16, uint32_t lane) {
#if defined(__GFX12__)
    const uint4 v = *reinterpret_cast<const uint4 *>(row16 + ((lane >> 4) << 3));
    return __builtin_bit_cast(F16Frag, v);
#else
    (void) lane;
    const auto * p = reinterpret_cast<const uint4 *>(row16);
    struct U4x2 { uint4 a, b; };
    return __builtin_bit_cast(F16Frag, U4x2{p[0], p[1]});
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

__device__ __forceinline__ F32Acc mma_f16(F16Frag a, F16Frag b, F32Acc c) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#elif defined(__HIP_DEVICE_COMPILE__)
#error "hip_wmma.cuh: unsupported HIP device target for FP16 WMMA"
#else
    (void) a;
    (void) b;
    return c;
#endif
}

}  // namespace tqllm_hip::wmma
