#pragma once
// Exact packed FP4 compressed KV (E2M1 + block-16 E4M3FN) and indexer key (E2M1 + block-32 E8M0) helpers.
// Row layout: [dim / 2 bytes packed nibbles (even in low 4 bits, odd in high 4 bits)]
//             [align_up(dim / blk, 16) bytes scale codes, trailing pad zeroed].
// For dim multiple of 32, both sections and the row stride are 16-byte aligned.
#include <cstddef>
#include <cstdint>
#ifdef __CUDACC__
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace tqllm_cuda {

#ifdef __CUDACC__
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

#ifdef __CUDACC__

__device__ __forceinline__ float ds41_round_e4m3fn_dev(float x) {
    const uint32_t u = __float_as_uint(x);
    const uint32_t au = u & 0x7FFFFFFFu;
    if (au >= 0x7F800000u) return x;  // NaN / Inf
    const uint32_t sign = u & 0x80000000u;
    if (au >= 0x43E00000u) return __uint_as_float(sign | 0x43E00000u);  // clamp to +-448.0f
    if (au >= 0x3C800000u) {
        // Normal E4M3 range [2^-6, 448): round mantissa to 3 bits (ties-to-even); carry increments exponent cleanly.
        uint32_t rounded = (au + 0x0007FFFFu + ((au >> 20) & 1u)) & 0xFFF00000u;
        if (rounded > 0x43E00000u) rounded = 0x43E00000u;
        return __uint_as_float(sign | rounded);
    }
    const float best = rintf(__uint_as_float(au) * 512.0f) * 0.001953125f;
    return __uint_as_float(sign | __float_as_uint(best));
}

// Exact E8M0 power-of-2 ceiling scale s = 2^ceil(log2(q)) and exact reciprocal inv_s = 1/s
// for finite positive normal floats q in [2^-126, 2^126).
__device__ __forceinline__ void ds41_ceil_pow2_scale_inv(float q, float & s, float & inv_s) {
    const uint32_t qu = __float_as_uint(q);
    if (qu >= 0x00800000u && qu < 0x7E800000u) {
        const uint32_t su = (qu + 0x007FFFFFu) & 0x7F800000u;
        s = __uint_as_float(su);
        inv_s = __uint_as_float(0x7F000000u - su);
    } else {
        s = exp2f(ceilf(log2f(q)));
        inv_s = 1.0f / s;
    }
}

// Clamp finite values to the FP16 representable range so outlier inputs never convert to +/-Inf
// and trigger Inf * 0 -> NaN in Tensor Core MMA. Preserves non-finite sentinels if already present.
__device__ __forceinline__ float ds41_clamp_h16(float x) {
    return isfinite(x) ? fminf(fmaxf(x, -65504.0f), 65504.0f) : x;
}

// Positive E4M3FN scale decode to exact FP16 (codes 1..126 are exact FP16 normals; 127 is +Inf sentinel).
__device__ __forceinline__ __half ds41_decode_e4m3_pos_h(uint32_t u) {
    u &= 0x7fu;
    if (u == 127u) {
        const uint16_t inf_h = 0x7c00u;
        return *reinterpret_cast<const __half *>(&inf_h);
    }
    const uint32_t e = u >> 3;
    const uint32_t m = u & 7u;
    if (e != 0u) {
        const uint16_t bits = uint16_t(((e + 8u) << 10) | (m << 7));
        return *reinterpret_cast<const __half *>(&bits);
    }
    return __float2half_rn(float(m) * (1.0f / 512.0f));
}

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
