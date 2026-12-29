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
    static constexpr float kLut[16] = {
        0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f,
        -0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f,
    };
    return kLut[nib & 15u];
}

// Unpack one 32-weight MXFP4 block (16 bytes: low nibbles = 0..15, high nibbles = 16..31) into 32 floats.
__device__ __forceinline__ void unpack32_f32(uint4 q, float w[32]) {
    const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t v = qw[i];
        w[4 * i + 0] = e2m1(v & 15u);
        w[4 * i + 1] = e2m1((v >> 8) & 15u);
        w[4 * i + 2] = e2m1((v >> 16) & 15u);
        w[4 * i + 3] = e2m1((v >> 24) & 15u);
        w[16 + 4 * i + 0] = e2m1((v >> 4) & 15u);
        w[16 + 4 * i + 1] = e2m1((v >> 12) & 15u);
        w[16 + 4 * i + 2] = e2m1((v >> 20) & 15u);
        w[16 + 4 * i + 3] = e2m1((v >> 28) & 15u);
    }
}

__device__ __forceinline__ float dot32_unpacked(const float w[32], float d, const __half * __restrict__ x) {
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
    return s * d;
}

__device__ __forceinline__ float dot32(uint4 q, float d, const __half * __restrict__ x) {
    float w[32];
    unpack32_f32(q, w);
    return dot32_unpacked(w, d, x);
}

}  // namespace tqllm_hip::mxfp4
