#pragma once
// Shared device decode/dot helpers for GGML_MXFP4 (type 39): 32-weight blocks with 16 bytes of
// E2M1 nibbles (low = 0..15, high = 16..31) in `w` and 1 byte of E8M0 scale (d = 2^(e - 128)) in `aux`.
#include "device_caps.hpp"
#include "quant_kernels.cuh"
#include "sm70_compat.cuh"

#include <cstdint>

namespace tqllm_cuda::mxfp4_detail {

__device__ __forceinline__ float e8m0(uint8_t e) {
    if (e >= 2) return __int_as_float((int(e) - 1) << 23);  // 2^(e - 128), exact FP32 normal
    return e ? __int_as_float(0x00400000) : __int_as_float(0x00200000);  // 2^-127 or 2^-128
}

__device__ __forceinline__ float e2m1(uint32_t nib) {
    // Matches dequant.cpp kvals[16]: 0, 1, 2, 3, 4, 6, 8, 12 (with sign bit 3).
    const uint32_t m = nib & 7u;
    const float mag = (m <= 4u) ? float(m) : (m == 5u ? 6.f : (m == 6u ? 8.f : 12.f));
    return (nib & 8u) ? -mag : mag;
}

// Decode 4 packed 4-bit E2M1 nibbles (bits 0..15) into 4 bytes of (128 + signed_value) in 3 instructions.
__device__ __forceinline__ uint32_t codes4(uint32_t nibs4) {
    constexpr uint32_t L0 = 0x83828180u, L1 = 0x8C888684u;
    constexpr uint32_t L2 = 0x7D7E7F80u, L3 = 0x74787A7Cu;
    const uint32_t sel = nibs4 & 0x7777u;
    return __byte_perm(__byte_perm(L0, L1, sel), __byte_perm(L2, L3, sel), 0x3210u | ((nibs4 >> 1) & 0x4444u));
}

// Convert 2 bytes of (128 + v) selected by `sel` into exact __half2 (v0, v1) via FP16 1024-bias trick (0x6400 - 1152).
__device__ __forceinline__ __half2 u8_to_h2(uint32_t codes, uint32_t sel) {
    const uint32_t u = __byte_perm(codes, 0x64646464u, sel);
    const uint32_t neg1152 = 0xE480E480u;
    return __hadd2(*reinterpret_cast<const __half2 *>(&u), *reinterpret_cast<const __half2 *>(&neg1152));
}

// Pack the low 4-bit nibbles of 4 bytes into bits 0..15 in 3 instructions.
__device__ __forceinline__ uint32_t pack_lo_nibbles4(uint32_t x) {
    const uint32_t m = x & 0x0F0F0F0Fu;
    return __byte_perm(m | (m >> 4), 0u, 0x4420u);
}

// Decode 4 packed MXFP4 bytes (8 E2M1 nibbles: 4 low -> lo_a/lo_b, 4 high -> hi_a/hi_b) into 4 __half2 pairs.
__device__ __forceinline__ void decode4(uint32_t packed,
                                        __half2 & lo_a, __half2 & lo_b,
                                        __half2 & hi_a, __half2 & hi_b) {
    const uint32_t cl = codes4(pack_lo_nibbles4(packed));
    lo_a = u8_to_h2(cl, 0x5140u);
    lo_b = u8_to_h2(cl, 0x5342u);
    const uint32_t ch = codes4(pack_lo_nibbles4(packed >> 4));
    hi_a = u8_to_h2(ch, 0x5140u);
    hi_b = u8_to_h2(ch, 0x5342u);
}

// Unpack one 32-weight MXFP4 block (uint4 `q`) into 16 __half2 weights (w[0..7] = low nibbles 0..15, w[8..15] = high 16..31).
__device__ __forceinline__ void unpack32(uint4 q, __half2 w[16]) {
    const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        decode4(qw[i], w[2 * i + 0], w[2 * i + 1], w[8 + 2 * i + 0], w[8 + 2 * i + 1]);
    }
}

// Convert a packed 32-bit pair of IEEE-754 FP16 values into float2 without pointer type-punning.
__device__ __forceinline__ float2 unpack_h2_f2(uint32_t u) {
    return __half22float2(__halves2half2(__ushort_as_half(uint16_t(u)), __ushort_as_half(uint16_t(u >> 16))));
}

// Convert two packed 32-bit pairs of IEEE-754 FP16 values into float4 without pointer type-punning.
__device__ __forceinline__ float4 unpack_h4_f4(uint32_t u0, uint32_t u1) {
    const float2 f0 = unpack_h2_f2(u0), f1 = unpack_h2_f2(u1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

// Decode the 4 low E2M1 nibbles of `raw` directly into exact IEEE-754 FP32 values
// ({+-0, +-1, +-2, +-3, +-4, +-6, +-8, +-12}, all exact with zero low-16 bits) in pure INT32 ops
// with zero HADD2, HADD2.F32, FADD, or LDS traffic.
__device__ __forceinline__ float4 decode4_f32(uint32_t raw) {
    const uint32_t m = raw & 0x07070707u;
    const uint32_t sel = __byte_perm(m | (m >> 4), 0u, 0x4420u);
    const uint32_t b3 = __byte_perm(0x40403F00u, 0x41414040u, sel) | ((raw & 0x08080808u) << 4);
    const uint32_t b2 = __byte_perm(0x40008000u, 0x4000C080u, sel);
    const uint32_t p01 = __byte_perm(b2, b3, 0x5140u);
    const uint32_t p23 = __byte_perm(b2, b3, 0x7362u);
    return make_float4(
        __uint_as_float(p01 << 16),
        __uint_as_float(p01 & 0xFFFF0000u),
        __uint_as_float(p23 << 16),
        __uint_as_float(p23 & 0xFFFF0000u));
}

// Exact pair-wise FMA chain matching dot32_unpacked bit-for-bit.
__device__ __forceinline__ float fma4_exact(float4 w, float4 x, float s) {
    s = __fmaf_rn(w.x, x.x, __fmaf_rn(w.y, x.y, s));
    s = __fmaf_rn(w.z, x.z, __fmaf_rn(w.w, x.w, s));
    return s;
}

// Dot 16 unpacked __half2 weights (scale `d`) with 32 FP16 activations `x` using exact FP32 accumulation.
// Loads one uint4 (8 FP16 values) at a time to minimize live register pressure in multi-column kernels.
__device__ __forceinline__ float dot32_unpacked(const __half2 w[16], float d, const __half * __restrict__ x) {
    float s = 0.f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4 *>(x + (g << 3)));
        const __half2 * xp = reinterpret_cast<const __half2 *>(&xv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 a = __half22float2(w[(g << 2) + i]);
            const float2 b = __half22float2(xp[i]);
            s = __fmaf_rn(a.x, b.x, __fmaf_rn(a.y, b.y, s));
        }
    }
    return s * d;
}

// Streaming 32-weight FP32 dot product: bit-identical to dot32_unpacked(unpack32(q), d, x) with
// zero FP16-pipe weight conversion and minimal live registers.
__device__ __forceinline__ float dot32(uint4 q, float d, const __half * __restrict__ x) {
    float s = 0.f;
    auto step8 = [&](uint32_t qlo, uint32_t qhi, int off) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4 *>(x + off));
        s = fma4_exact(decode4_f32(qlo), unpack_h4_f4(xv.x, xv.y), s);
        s = fma4_exact(decode4_f32(qhi), unpack_h4_f4(xv.z, xv.w), s);
    };
    step8(q.x, q.y, 0);
    step8(q.z, q.w, 8);
    step8(q.x >> 4, q.y >> 4, 16);
    step8(q.z >> 4, q.w >> 4, 24);
    return s * d;
}

}  // namespace tqllm_cuda::mxfp4_detail
