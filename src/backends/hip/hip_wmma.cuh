#pragma once
// Generic wave32 16x16x16 INT8, FP16, and BF16 WMMA primitives for AMD RDNA3 (gfx11xx) and RDNA4 (gfx12xx).
// Encapsulates all architecture-specific fragment layouts and Clang builtins in one header so kernels
// remain architecture-neutral with zero #ifdef __GFX11__ / __GFX12__ branching.
#include "hip_device.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__GFX11__) && !defined(__GFX12__)
#error "hip_wmma.cuh requires wave32 RDNA3/RDNA4 (__GFX11__ or __GFX12__)"
#endif

namespace tqllm_hip::wmma {

constexpr int kAccRegs = 8;

using I32Acc = int __attribute__((ext_vector_type(8)));
using F32Acc = float __attribute__((ext_vector_type(8)));
using Fp8Frag = int __attribute__((ext_vector_type(2)));

#if defined(__GFX12__)
constexpr bool kOutAContiguousHalf = true;
using I8Frag = int __attribute__((ext_vector_type(2)));
using F16Frag = _Float16 __attribute__((ext_vector_type(8)));
using BF16Frag = short __attribute__((ext_vector_type(8)));
#else
constexpr bool kOutAContiguousHalf = false;
using I8Frag = int __attribute__((ext_vector_type(4)));
using F16Frag = _Float16 __attribute__((ext_vector_type(16)));
using BF16Frag = short __attribute__((ext_vector_type(16)));
#endif

__device__ __forceinline__ I32Acc zero_i32() {
    return I32Acc{0, 0, 0, 0, 0, 0, 0, 0};
}

__device__ __forceinline__ F32Acc zero_f32() {
    return F32Acc{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
}

__device__ __forceinline__ F16Frag zero_f16() {
    F16Frag z{};
    return z;
}

__device__ __forceinline__ BF16Frag zero_bf16() {
    BF16Frag z{};
    return z;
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

namespace detail {
template <class FragT>
__device__ __forceinline__ FragT load_16bit_frag_row(const uint16_t * row16, uint32_t lane) {
#if defined(__GFX12__)
    const uint4 v = *reinterpret_cast<const uint4 *>(row16 + ((lane >> 4) << 3));
    return __builtin_bit_cast(FragT, v);
#else
    (void) lane;
    const auto * p = reinterpret_cast<const uint4 *>(row16);
    struct U4x2 { uint4 a, b; };
    return __builtin_bit_cast(FragT, U4x2{p[0], p[1]});
#endif
}
template <int kStride, class FragT>
__device__ __forceinline__ FragT load_16bit_frag_col(const uint16_t * base, uint32_t lane) {
    static_assert(kStride >= 16 && (kStride & 15) == 8,
                  "load_16bit_frag_col requires kStride >= 16 and kStride % 16 == 8 for 0% bank conflicts");
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t c_even = lane & 14u;
    const uint32_t odd = lane & 1u;
    const uint32_t hi = (lane >> 4) & 1u;
    const uint32_t rA = hi ? 12u : 0u;
    const uint32_t rB = hi ? 8u : 4u;
    const uint32_t p0 = *reinterpret_cast<const uint32_t *>(base + (rA + 2u * odd) * kStride + c_even);
    const uint32_t p1 = *reinterpret_cast<const uint32_t *>(base + (rA + 1u + 2u * odd) * kStride + c_even);
    const uint32_t p2 = *reinterpret_cast<const uint32_t *>(base + (rB + 2u * odd) * kStride + c_even);
    const uint32_t p3 = *reinterpret_cast<const uint32_t *>(base + (rB + 1u + 2u * odd) * kStride + c_even);
    const uint32_t q0 = tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, p0, 1);
    const uint32_t q1 = tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, p1, 1);
    const uint32_t q2 = tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, p2, 1);
    const uint32_t q3 = tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, p3, 1);
    const uint32_t sel = odd ? 0x07060302u : 0x05040100u;
    const uint32_t uA0 = __builtin_amdgcn_perm(odd ? q1 : p1, odd ? q0 : p0, sel);
    const uint32_t uA1 = __builtin_amdgcn_perm(odd ? p1 : q1, odd ? p0 : q0, sel);
    const uint32_t uB0 = __builtin_amdgcn_perm(odd ? q3 : p3, odd ? q2 : p2, sel);
    const uint32_t uB1 = __builtin_amdgcn_perm(odd ? p3 : q3, odd ? p2 : q2, sel);
    const uint4 half8 = make_uint4(hi ? uB0 : uA0, hi ? uB1 : uA1, hi ? uA0 : uB0, hi ? uA1 : uB1);
#if defined(__GFX12__)
    return __builtin_bit_cast(FragT, half8);
#else
    const uint4 other = make_uint4(
        tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, half8.x, 16),
        tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, half8.y, 16),
        tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, half8.z, 16),
        tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, half8.w, 16));
    struct U4x2 { uint4 a, b; };
    return __builtin_bit_cast(FragT, U4x2{hi ? other : half8, hi ? half8 : other});
#endif
#else
    (void) base;
    (void) lane;
    FragT z{};
    return z;
#endif
}
}  // namespace detail

// Load one 16x16 FP16 fragment from a 16-byte-aligned 16-half (32-byte) row for row = (lane & 15).
__device__ __forceinline__ F16Frag load_f16_frag_row(const uint16_t * row16, uint32_t lane) {
    return detail::load_16bit_frag_row<F16Frag>(row16, lane);
}

// Load one 16x16 BF16 fragment from a 16-byte-aligned 16-bf16 (32-byte) row for row = (lane & 15).
__device__ __forceinline__ BF16Frag load_bf16_frag_row(const uint16_t * row16, uint32_t lane) {
    return detail::load_16bit_frag_row<BF16Frag>(row16, lane);
}

// Load one transposed 16x16 FP16 fragment (B^T[c][r] = base[r * kStride + c], r in [0,16), c = lane & 15)
// from 16-byte-aligned row-major LDS with kStride >= 16 and kStride % 16 == 8 (0% bank conflicts on ds_load_b32).
template <int kStride>
__device__ __forceinline__ F16Frag load_f16_frag_col(const uint16_t * base, uint32_t lane) {
    return detail::load_16bit_frag_col<kStride, F16Frag>(base, lane);
}

// Load one transposed 16x16 BF16 fragment (B^T[c][r] = base[r * kStride + c], r in [0,16), c = lane & 15)
// from 16-byte-aligned row-major LDS with kStride >= 16 and kStride % 16 == 8 (0% bank conflicts on ds_load_b32).
template <int kStride>
__device__ __forceinline__ BF16Frag load_bf16_frag_col(const uint16_t * base, uint32_t lane) {
    return detail::load_16bit_frag_col<kStride, BF16Frag>(base, lane);
}

// Clamp finite values to the FP16 representable range while preserving non-finite sentinels (+/-Inf, NaN).
__device__ __forceinline__ float clamp_f16_finite(float x) {
    return isfinite(x) ? fminf(fmaxf(x, -65504.0f), 65504.0f) : x;
}

__device__ __forceinline__ uint2 pack4_f32_to_f16_finite(float4 f) {
    const __half2 h0 = __floats2half2_rn(clamp_f16_finite(f.x), clamp_f16_finite(f.y));
    const __half2 h1 = __floats2half2_rn(clamp_f16_finite(f.z), clamp_f16_finite(f.w));
    return make_uint2(*reinterpret_cast<const uint32_t *>(&h0), *reinterpret_cast<const uint32_t *>(&h1));
}

// Unconditionally saturate to [-65504, 65504] (matching CUDA idx_clamp_h16 for E8M0 overflow saturation).
__device__ __forceinline__ float clamp_f16_sat(float x) {
    return fminf(fmaxf(x, -65504.0f), 65504.0f);
}

namespace detail {
template <class FragT, class Pack4Fn>
__device__ __forceinline__ FragT load_16bit_frag_from_f32(const float * row16, uint32_t lane, Pack4Fn && pack4) {
#if defined(__GFX12__)
    const float * p = row16 + ((lane >> 4) << 3);
    struct U2x2 { uint2 a, b; };
    return __builtin_bit_cast(FragT, U2x2{
        pack4(*reinterpret_cast<const float4 *>(p)),
        pack4(*reinterpret_cast<const float4 *>(p + 4))});
#else
    (void) lane;
    struct U2x4 { uint2 a, b, c, d; };
    return __builtin_bit_cast(FragT, U2x4{
        pack4(*reinterpret_cast<const float4 *>(row16 + 0)),
        pack4(*reinterpret_cast<const float4 *>(row16 + 4)),
        pack4(*reinterpret_cast<const float4 *>(row16 + 8)),
        pack4(*reinterpret_cast<const float4 *>(row16 + 12))});
#endif
}

__device__ __forceinline__ void split4_f32_to_f16_pair(float4 f, uint2 & hi, uint2 & lo) {
    const __half2 h0 = __floats2half2_rn(clamp_f16_finite(f.x), clamp_f16_finite(f.y));
    const __half2 h1 = __floats2half2_rn(clamp_f16_finite(f.z), clamp_f16_finite(f.w));
    const float2 hf0 = __half22float2(h0);
    const float2 hf1 = __half22float2(h1);
    const float r0 = (isfinite(f.x) && isfinite(hf0.x)) ? clamp_f16_finite(f.x - hf0.x) : 0.0f;
    const float r1 = (isfinite(f.y) && isfinite(hf0.y)) ? clamp_f16_finite(f.y - hf0.y) : 0.0f;
    const float r2 = (isfinite(f.z) && isfinite(hf1.x)) ? clamp_f16_finite(f.z - hf1.x) : 0.0f;
    const float r3 = (isfinite(f.w) && isfinite(hf1.y)) ? clamp_f16_finite(f.w - hf1.y) : 0.0f;
    const __half2 l0 = __floats2half2_rn(r0, r1);
    const __half2 l1 = __floats2half2_rn(r2, r3);
    hi = make_uint2(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1));
    lo = make_uint2(__builtin_bit_cast(uint32_t, l0), __builtin_bit_cast(uint32_t, l1));
}
}  // namespace detail

using detail::split4_f32_to_f16_pair;

// Convert a 16-byte-aligned 16-float row directly into a wave32 16x16 FP16 fragment, preserving non-finite sentinels.
__device__ __forceinline__ F16Frag load_f16_frag_from_f32_finite(const float * row16, uint32_t lane) {
    return detail::load_16bit_frag_from_f32<F16Frag>(row16, lane, pack4_f32_to_f16_finite);
}

// Convert a 16-byte-aligned 16-float row into residual-split hi + lo FP16 fragments (~22-bit precision) in one load.
__device__ __forceinline__ void load_f16_frag_pair_from_f32(const float * row16, uint32_t lane,
                                                            F16Frag & hi, F16Frag & lo) {
#if defined(__GFX12__)
    const float * p = row16 + ((lane >> 4) << 3);
    struct U2x2 { uint2 a, b; };
    U2x2 h{}, l{};
    detail::split4_f32_to_f16_pair(*reinterpret_cast<const float4 *>(p), h.a, l.a);
    detail::split4_f32_to_f16_pair(*reinterpret_cast<const float4 *>(p + 4), h.b, l.b);
    hi = __builtin_bit_cast(F16Frag, h);
    lo = __builtin_bit_cast(F16Frag, l);
#else
    (void) lane;
    struct U2x4 { uint2 a, b, c, d; };
    U2x4 h{}, l{};
    detail::split4_f32_to_f16_pair(*reinterpret_cast<const float4 *>(row16 + 0), h.a, l.a);
    detail::split4_f32_to_f16_pair(*reinterpret_cast<const float4 *>(row16 + 4), h.b, l.b);
    detail::split4_f32_to_f16_pair(*reinterpret_cast<const float4 *>(row16 + 8), h.c, l.c);
    detail::split4_f32_to_f16_pair(*reinterpret_cast<const float4 *>(row16 + 12), h.d, l.d);
    hi = __builtin_bit_cast(F16Frag, h);
    lo = __builtin_bit_cast(F16Frag, l);
#endif
}

// Convert a 16-byte-aligned 16-float row directly into a wave32 16x16 FP16 fragment, saturating +/-Inf to +/-65504.
__device__ __forceinline__ F16Frag load_f16_frag_from_f32_sat(const float * row16, uint32_t lane) {
    return detail::load_16bit_frag_from_f32<F16Frag>(row16, lane, [](float4 f) -> uint2 {
        const __half2 h0 = __floats2half2_rn(clamp_f16_sat(f.x), clamp_f16_sat(f.y));
        const __half2 h1 = __floats2half2_rn(clamp_f16_sat(f.z), clamp_f16_sat(f.w));
        return make_uint2(*reinterpret_cast<const uint32_t *>(&h0), *reinterpret_cast<const uint32_t *>(&h1));
    });
}

namespace detail {
__device__ __forceinline__ uint32_t pack2_f32_to_bf16(float a, float b) {
    return uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(a))) |
           (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(b))) << 16);
}
}  // namespace detail

using detail::pack2_f32_to_bf16;

// Convert a 16-byte-aligned 16-float row (optionally prescaled) directly into a wave32 16x16 BF16 fragment.
template <bool kScaled = false>
__device__ __forceinline__ BF16Frag load_bf16_frag_from_f32(const float * row16, uint32_t lane, float scale = 1.0f) {
    return detail::load_16bit_frag_from_f32<BF16Frag>(row16, lane, [scale](float4 f) -> uint2 {
        const float f0 = kScaled ? (f.x * scale) : f.x;
        const float f1 = kScaled ? (f.y * scale) : f.y;
        const float f2 = kScaled ? (f.z * scale) : f.z;
        const float f3 = kScaled ? (f.w * scale) : f.w;
        return make_uint2(detail::pack2_f32_to_bf16(f0, f1), detail::pack2_f32_to_bf16(f2, f3));
    });
}

// Convert a wave32 WMMA F32Acc holding M[b_row = lane & 15][a_row = out_a_idx(lane, i)] in registers directly
// into a wave32 BF16Frag representing M[row = lane & 15][k = 0..15] with zero LDS staging (all 32 lanes must enter).
__device__ __forceinline__ BF16Frag f32_acc_to_bf16_frag(F32Acc acc, uint32_t lane) {
    uint32_t u[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        u[j] = detail::pack2_f32_to_bf16(acc[2 * j + 0], acc[2 * j + 1]);
    }
#if defined(__GFX12__)
    (void) lane;
    return __builtin_bit_cast(BF16Frag, make_uint4(u[0], u[1], u[2], u[3]));
#elif defined(__HIP_DEVICE_COMPILE__)
    const uint32_t hi = lane >> 4;
    struct U4x2 { uint4 a, b; };
    uint32_t w[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t partner = tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, u[j], 16);
        const uint32_t ev = hi ? partner : u[j];
        const uint32_t od = hi ? u[j] : partner;
        w[2 * j + 0] = __builtin_amdgcn_perm(od, ev, 0x05040100u);
        w[2 * j + 1] = __builtin_amdgcn_perm(od, ev, 0x07060302u);
    }
    return __builtin_bit_cast(BF16Frag, U4x2{make_uint4(w[0], w[1], w[2], w[3]),
                                             make_uint4(w[4], w[5], w[6], w[7])});
#else
    (void) lane;
    BF16Frag z{};
    return z;
#endif
}

// Scale a wave32 WMMA F32Acc holding O[b_row = lane & 15][a_row = out_a_idx(lane, i)], round to BF16,
// and write 16 contiguous BF16 values to 16-byte-aligned dst16 when non-null (all 32 lanes must enter).
__device__ __forceinline__ void store_f32_acc_row_bf16(__nv_bfloat16 * dst16, F32Acc acc, float scale, uint32_t lane) {
    uint32_t u[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        u[j] = detail::pack2_f32_to_bf16(acc[2 * j + 0] * scale, acc[2 * j + 1] * scale);
    }
    const uint32_t hi = lane >> 4;
#if defined(__GFX12__)
    // LLVM 21 omits convergent on gfx12 WMMA intrinsics; anchor packed outputs before the divergent
    // `if (dst16)` branch so a single-tile WMMA producer cannot be sunk under a partial EXEC mask.
    asm volatile("" : "+v"(u[0]), "+v"(u[1]), "+v"(u[2]), "+v"(u[3]));
    const uint4 vec = make_uint4(u[0], u[1], u[2], u[3]);
#elif defined(__HIP_DEVICE_COMPILE__)
    const uint32_t p0 = tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, hi ? u[0] : u[2], 16);
    const uint32_t p1 = tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, hi ? u[1] : u[3], 16);
    const uint32_t e0 = hi ? p0 : u[0];
    const uint32_t o0 = hi ? u[2] : p0;
    const uint32_t e1 = hi ? p1 : u[1];
    const uint32_t o1 = hi ? u[3] : p1;
    const uint4 vec = make_uint4(
        __builtin_amdgcn_perm(o0, e0, 0x05040100u),
        __builtin_amdgcn_perm(o0, e0, 0x07060302u),
        __builtin_amdgcn_perm(o1, e1, 0x05040100u),
        __builtin_amdgcn_perm(o1, e1, 0x07060302u));
#else
    const uint4 vec = make_uint4(0u, 0u, 0u, 0u);
#endif
    if (dst16) {
        __builtin_memcpy(__builtin_assume_aligned(dst16 + (hi << 3), 16), &vec, sizeof(vec));
    }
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

__device__ __forceinline__ F32Acc mma_bf16(BF16Frag a, BF16Frag b, F32Acc c) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#elif defined(__HIP_DEVICE_COMPILE__)
#error "hip_wmma.cuh: unsupported HIP device target for BF16 WMMA"
#else
    (void) a;
    (void) b;
    return c;
#endif
}

// Native RDNA4 (gfx12xx) wave32 16x16x16 OCP FP8 E4M3 x FP8 E4M3 -> FP32 WMMA.
// Callers must gate launches on hip_mxfp8_wmma_supported() so gfx11xx never executes this path.
__device__ __forceinline__ F32Acc mma_fp8(Fp8Frag a, Fp8Frag b, F32Acc c) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
#else
    (void) a;
    (void) b;
    return c;
#endif
}

}  // namespace tqllm_hip::wmma
