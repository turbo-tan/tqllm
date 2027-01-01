#pragma once
// Shared wave32 OCP MXFP8 (E4M3fn + block-32 E8M0) conversion and scale helpers for AMD ROCm/HIP.
#include "hip_device.cuh"

#include <cmath>
#include <cstdint>

namespace tqllm_hip {

constexpr float kMxfp8E4M3Max = 448.0f;
// Max finite magnitude guaranteeing finite FP16 dequantization: scale 256 (e_biased=135) * E4M3 240 = 61440 < 65504.
// (256 * 256 = 65536 overflows FP16 to +Inf; finite normal weights are orders of magnitude below 61440.)
constexpr float kMaxMxfp8Finite = 240.0f * 256.0f;

// Decode UE8M0 scale byte as 2^(s - 127); s == 255 returns +Inf (matching CUDA mxfp8.cu & dequant.cpp;
// self-quantized blocks clamp e_biased to [1, 253]).
__device__ __forceinline__ float e8m0_to_f32(uint8_t s) {
    return s ? __uint_as_float(uint32_t(s) << 23) : 5.8774717541114375e-39f;  // 2^(s - 127)
}

// Compute block-32 UE8M0 scale byte and exact reciprocal 2^(127 - e_biased) for finite amax >= 0.
__device__ __forceinline__ void mxfp8_ue8m0_from_amax(float amax, uint8_t & sc_u8, float & inv) {
    sc_u8 = 127u;
    inv = 1.0f;
    if (amax > 0.0f) {
        const float need = amax * (1.0f / kMxfp8E4M3Max);
        const uint32_t bits = __float_as_uint(need);
        int exp_unbiased = int((bits >> 23) & 0xFFu) - 127;
        if (bits & 0x7FFFFFu) ++exp_unbiased;
        int e_biased = exp_unbiased + 127;
        if (e_biased < 1) e_biased = 1;
        if (e_biased > 253) e_biased = 253;
        sc_u8 = uint8_t(e_biased);
        inv = __uint_as_float(uint32_t(254 - e_biased) << 23);
    }
}

// Exact software OCP E4M3fn -> FP32 decode (used on gfx11xx and for LDS LUT initialization).
__device__ __forceinline__ float e4m3_to_f32_sw(uint8_t b) {
    const uint32_t s = uint32_t(b & 0x80u) << 24;
    const uint32_t e = (b >> 3) & 0x0Fu;
    const uint32_t m = b & 0x07u;
    if (e == 15u && m == 7u) return __uint_as_float(s | 0x7FC00000u);
    if (e == 0u) {
        const float v = float(m) * (1.0f / 512.0f);
        return __uint_as_float(s | __float_as_uint(v));
    }
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}

// Exact software OCP E4M3fn RNE saturated encoder for finite inputs ([-448, 448], NaN -> 0).
__device__ __forceinline__ uint8_t f32_to_e4m3_sw(float x) {
    if (isnan(x)) return 0u;
    const uint32_t xb = __float_as_uint(x);
    const uint8_t sign = uint8_t((xb >> 24) & 0x80u);
    const float ax = fabsf(x);
    if (ax >= kMxfp8E4M3Max) return uint8_t(sign | 0x7Eu);
    if (ax < 0.015625f) {
        const int q = __float2int_rn(ax * 512.0f);  // 0..8; 8 carries cleanly into 0x08 (e=1, m=0)
        return uint8_t(sign | uint8_t(q));
    }
    const uint32_t ab = xb & 0x7FFFFFFFu;
    const uint32_t f_exp = (ab >> 23) & 0xFFu;
    const uint32_t f_man = ab & 0x7FFFFFu;
    const uint32_t round_bias = 0x7FFFFu + ((f_man >> 20) & 1u);
    const uint32_t rounded = ((f_exp - 120u) << 3) + ((f_man + round_bias) >> 20);
    const uint32_t clamped = rounded > 0x7Eu ? 0x7Eu : rounded;
    return uint8_t(sign | uint8_t(clamped));
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
__device__ __forceinline__ float clamp_e4m3_f32(float v) {
    return isnan(v) ? 0.0f : fminf(kMxfp8E4M3Max, fmaxf(-kMxfp8E4M3Max, v));
}
#endif

// Encode four floats to four packed OCP E4M3fn bytes (RNE, clamped to [-448, 448], NaN -> 0).
__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float v0, float v1, float v2, float v3) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    uint32_t pk = 0u;
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(clamp_e4m3_f32(v0), clamp_e4m3_f32(v1), pk, false);
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(clamp_e4m3_f32(v2), clamp_e4m3_f32(v3), pk, true);
    return pk;
#else
    return uint32_t(f32_to_e4m3_sw(v0)) |
           (uint32_t(f32_to_e4m3_sw(v1)) << 8) |
           (uint32_t(f32_to_e4m3_sw(v2)) << 16) |
           (uint32_t(f32_to_e4m3_sw(v3)) << 24);
#endif
}

__device__ __forceinline__ uint8_t f32_to_e4m3_sat(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    return uint8_t(__builtin_amdgcn_cvt_pk_fp8_f32(clamp_e4m3_f32(v), 0.0f, 0u, false) & 0xFFu);
#else
    return f32_to_e4m3_sw(v);
#endif
}

// Decode 4 packed OCP E4M3fn bytes into 4 floats (hardware v_cvt_pk_f32_fp8 on gfx12, exact SW on gfx11).
__device__ __forceinline__ void e4m3_u32_to_f32x4(uint32_t u, float & f0, float & f1, float & f2, float & f3) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    const auto lo = __builtin_amdgcn_cvt_pk_f32_fp8(u, false);
    const auto hi = __builtin_amdgcn_cvt_pk_f32_fp8(u, true);
    f0 = lo[0];
    f1 = lo[1];
    f2 = hi[0];
    f3 = hi[1];
#else
    f0 = e4m3_to_f32_sw(uint8_t(u & 0xFFu));
    f1 = e4m3_to_f32_sw(uint8_t((u >> 8) & 0xFFu));
    f2 = e4m3_to_f32_sw(uint8_t((u >> 16) & 0xFFu));
    f3 = e4m3_to_f32_sw(uint8_t((u >> 24) & 0xFFu));
#endif
}

// Plain row-major MXFP8 block-32 quantize + store (8 consecutive wave32 lanes = 1 block of 32 elements).
// Sanitizes non-finite inputs (NaN -> 0, +/-Inf -> +/-inf_clamp) so one overflow never poisons a block scale.
__device__ __forceinline__ void mxfp8_quant_vec4_store(
    float v0, float v1, float v2, float v3, int row, int kb, int cols, int lane8,
    uint8_t * __restrict__ x8, uint8_t * __restrict__ sx, float inf_clamp = 65504.0f
) {
    auto san = [inf_clamp](float v) -> float {
        if (isnan(v)) return 0.0f;
        if (!isfinite(v)) return copysignf(inf_clamp, v);
        return v;
    };
    v0 = san(v0);
    v1 = san(v1);
    v2 = san(v2);
    v3 = san(v3);
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, shfl_xor(kWave32Mask, amax, 4));
    amax = fmaxf(amax, shfl_xor(kWave32Mask, amax, 2));
    amax = fmaxf(amax, shfl_xor(kWave32Mask, amax, 1));
    uint8_t sc_u8 = 127u;
    float inv = 1.0f;
    mxfp8_ue8m0_from_amax(amax, sc_u8, inv);
    const uint32_t pk = f32x4_to_e4m3x4(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
    reinterpret_cast<uint32_t *>(x8 + int64_t(row) * cols + int64_t(kb) * 32 + lane8 * 4)[0] = pk;
    if (lane8 == 0) sx[int64_t(row) * (cols >> 5) + kb] = sc_u8;
}

// Internal hook invoked by q8_hip.hip's dense_requant_from_fp(dst_fmt == 1).
void dense_requant_mxfp8_from_fp(bool src_bf16, const void * src_dev, uint8_t * dst_w, int rows, int k, cudaStream_t s);

}  // namespace tqllm_hip
