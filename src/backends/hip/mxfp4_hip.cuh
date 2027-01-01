#pragma once
// Shared native AMD ROCm/HIP wave32 decode and dot helpers for GGML_MXFP4 (type 39).
#include "hip_device.cuh"
#include "quant_kernels.cuh"

#include <cstdint>

namespace tqllm_hip::mxfp4 {

__device__ __forceinline__ float e8m0(uint8_t e) {
    if (e >= 2) return __int_as_float((int(e) - 1) << 23);
    return e ? __int_as_float(0x00400000) : __int_as_float(0x00200000);
}

__device__ __forceinline__ float e2m1(uint32_t nib) {
    // Matches dequant.cpp kvals[16]: 0, 1, 2, 3, 4, 6, 8, 12 (with sign bit 3, preserving -0.0f).
    const uint32_t m = nib & 7u;
    const float mag = (m <= 4u) ? float(m) : (m == 5u ? 6.f : (m == 6u ? 8.f : 12.f));
    return (nib & 8u) ? -mag : mag;
}

// Decode two E2M1 nibbles directly into packed IEEE-754 FP16x2 bits (zero FP32->FP16 conversion).
// Low bytes of e2m1({0..7}) in FP16 are always 0x00 (byte 0 of 0x42403C00u); high bytes are {00,3C,40,42,44,46,48,4A}.
__device__ __forceinline__ uint32_t e2m1_f16x2(uint32_t n0, uint32_t n1) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t sel = ((n0 & 7u) << 8) | ((n1 & 7u) << 24);
    const uint32_t mag = __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, sel);
    return mag | ((n0 & 8u) << 12) | ((n1 & 8u) << 28);
#else
    (void) n0;
    (void) n1;
    return 0u;
#endif
}

// Populate a 64-byte CTA-shared E2M1 float LUT in LDS (eliminates per-nibble LUT loads/ALU in the K-loop).
// Must be called at a CTA-uniform point (before any per-thread early return) with a 1D CTA
// (blockDim.x >= 16, blockDim.y == blockDim.z == 1).
__device__ __forceinline__ void init_e2m1_lds(float (&lut)[16]) {
    if (threadIdx.x < 16u) lut[threadIdx.x] = e2m1(threadIdx.x);
    __syncthreads();
}

// Unpack one 32-weight MXFP4 block (16 bytes: low nibbles = 0..15, high nibbles = 16..31) into 32 floats
// using a CTA-shared 16-entry LDS LUT.
__device__ __forceinline__ void unpack32_f32(uint4 q, const float * __restrict__ lut, float w[32]) {
    const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t v = qw[i];
        w[4 * i + 0] = lut[v & 15u];
        w[4 * i + 1] = lut[(v >> 8) & 15u];
        w[4 * i + 2] = lut[(v >> 16) & 15u];
        w[4 * i + 3] = lut[(v >> 24) & 15u];
        w[16 + 4 * i + 0] = lut[(v >> 4) & 15u];
        w[16 + 4 * i + 1] = lut[(v >> 12) & 15u];
        w[16 + 4 * i + 2] = lut[(v >> 20) & 15u];
        w[16 + 4 * i + 3] = lut[v >> 28];
    }
}

__device__ __forceinline__ float dot32_unpacked_acc(const float w[32], float d, const __half * __restrict__ x, float acc) {
    float s = 0.0f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint4 xv = *reinterpret_cast<const uint4 *>(x + (g << 3));
        const __half2 * xp = reinterpret_cast<const __half2 *>(&xv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 xf = __half22float2(xp[i]);
            const int base = (g << 3) + (i << 1);
            s = fmaf(w[base], xf.x, fmaf(w[base + 1], xf.y, s));
        }
    }
    return fmaf(s, d, acc);
}

__device__ __forceinline__ float dot32_acc(uint4 q, float d, const __half * __restrict__ x,
                                           const float * __restrict__ lut, float acc) {
    float w[32];
    unpack32_f32(q, lut, w);
    return dot32_unpacked_acc(w, d, x, acc);
}

}  // namespace tqllm_hip::mxfp4
