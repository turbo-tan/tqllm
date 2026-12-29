#pragma once
// Exact packed FP4 compressed KV (E2M1 + block-16 E4M3FN) and indexer key (E2M1 + block-32 E8M0) helpers.
// Row layout: [dim / 2 bytes packed nibbles (even in low 4 bits, odd in high 4 bits)]
//             [align_up(dim / blk, 16) bytes scale codes, trailing pad zeroed].
// For dim multiple of 32, both sections and the row stride are 16-byte aligned.
#include <cstddef>
#include <cstdint>
#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)
#include <cuda_runtime.h>
#endif

namespace tqllm_cuda {

#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)
#define DS41_FP4_HD __host__ __device__ __forceinline__
#else
#define DS41_FP4_HD inline
#endif

DS41_FP4_HD constexpr size_t ds41_fp4_scales_padded(int dim, int blk) {
    return (size_t(dim / blk) + 15u) & ~size_t(15u);
}

DS41_FP4_HD constexpr size_t ds41_fp4_row_bytes(int dim, int blk) {
    return size_t(dim / 2) + ds41_fp4_scales_padded(dim, blk);
}

#undef DS41_FP4_HD

#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)

// Exact branchless E2M1 decode for all 16 4-bit codes, preserving -0.0f for code 8.
__device__ __forceinline__ float ds41_decode_e2m1_f32(uint32_t c) {
    const uint32_t m = c & 7u;
    const uint32_t mag = m <= 1u ? (m ? 0x3f000000u : 0u) : (0x3f000000u + (m << 22));
    return __uint_as_float(((c & 8u) << 28) | mag);
}

// Positive E4M3FN scale decode for codes 1..126, plus +Inf sentinel at code 127 (nonfinite block).
__device__ __forceinline__ float ds41_decode_e4m3_pos_f32(uint32_t u) {
    if (u == 127u) return __uint_as_float(0x7f800000u);
    const uint32_t e = u >> 3;
    const uint32_t m = u & 7u;
    if (e == 0u) return float(m) * (1.0f / 512.0f);
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

// E8M0 scale decode (codes 1..254 are exact powers of two 2^(u-127); 255 is +Inf).
__device__ __forceinline__ float ds41_decode_e8m0_f32(uint32_t u) {
    return __uint_as_float((u & 0xffu) << 23);
}

__device__ __forceinline__ float ds41_load_ckv_fp4_elem(const uint8_t * row, int D, int d) {
    const uint8_t b = row[d >> 1];
    const uint32_t c = (uint32_t(b) >> ((d & 1) << 2)) & 0xfu;
    const float s = ds41_decode_e4m3_pos_f32(row[(D >> 1) + (d >> 4)]);
    return ds41_decode_e2m1_f32(c) * s;
}

__device__ __forceinline__ float ds41_load_ik_fp4_elem(const uint8_t * row, int idx_d, int d) {
    const uint8_t b = row[d >> 1];
    const uint32_t c = (uint32_t(b) >> ((d & 1) << 2)) & 0xfu;
    const float s = ds41_decode_e8m0_f32(row[(idx_d >> 1) + (d >> 5)]);
    return ds41_decode_e2m1_f32(c) * s;
}

// Unpack 8 consecutive E2M1 nibbles sharing one scale into two float4 vectors.
__device__ __forceinline__ void ds41_unpack8_e2m1_f4(uint32_t pack, float scale, float4 & v0, float4 & v1) {
    v0.x = ds41_decode_e2m1_f32((pack >> 0) & 0xfu) * scale;
    v0.y = ds41_decode_e2m1_f32((pack >> 4) & 0xfu) * scale;
    v0.z = ds41_decode_e2m1_f32((pack >> 8) & 0xfu) * scale;
    v0.w = ds41_decode_e2m1_f32((pack >> 12) & 0xfu) * scale;
    v1.x = ds41_decode_e2m1_f32((pack >> 16) & 0xfu) * scale;
    v1.y = ds41_decode_e2m1_f32((pack >> 20) & 0xfu) * scale;
    v1.z = ds41_decode_e2m1_f32((pack >> 24) & 0xfu) * scale;
    v1.w = ds41_decode_e2m1_f32((pack >> 28) & 0xfu) * scale;
}

#endif

}  // namespace tqllm_cuda
