#pragma once
// Shared native AMD ROCm/HIP wave32 K-quant (K4/Q4_K, K5/Q5_K, K6/Q6_K) and IQ4 (IQ4N/IQ4_XS, IQ4L/IQ4_NL)
// decode primitives, dense matvec/dequant kernel templates, and launcher declarations (RDNA3 / RDNA4: gfx11xx / gfx12xx).
// Binary layouts match CUDA q4.cpp / kpack.hpp and CPU cpu_kquant.hpp / cpu_iq.hpp:
//   - K4   (1003, GGML_Q4_K  12): 16 B K-order nibbles / 32 weights + 16 B header (d, dmin, scales[12]) / 256.
//   - K5   (1010, GGML_Q5_K  13): 20 B (16 B K-order + 4 B qh) / 32 + 16 B header / 256.
//   - K6   (1011, GGML_Q6_K  14): 24 B (16 B K-order + 8 B 2b highs) / 32 + 20 B (int8 scales[16], d, pad) / 256.
//   - IQ4N (1008, GGML_IQ4_XS 23): 16 B natural nibbles / 32 + 8 B (d, scales_h, scales_l[4]) / 256.
//   - IQ4L (1009, GGML_IQ4_NL 20): 16 B natural nibbles / 32 + 2 B (d) / 32.
#include "device_caps.hpp"
#include "hip_device.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace tqllm_hip::kquant {

enum class KqFmt : int { K4 = 0, K5 = 1, K6 = 2, Iq4n = 3, Iq4l = 4 };

template <KqFmt Fmt>
constexpr int kq_block_bytes() noexcept {
    if constexpr (Fmt == KqFmt::K5) return 20;
    else if constexpr (Fmt == KqFmt::K6) return 24;
    else return 16;
}

template <KqFmt Fmt>
constexpr int kq_col_align() noexcept {
    return (Fmt == KqFmt::Iq4l) ? 32 : 256;
}

template <KqFmt Fmt>
constexpr int kq_bank_col_align() noexcept {
    return (Fmt == KqFmt::Iq4l) ? 128 : 256;
}

template <KqFmt Fmt>
constexpr bool kq_has_min() noexcept {
    return Fmt == KqFmt::K4 || Fmt == KqFmt::K5;
}

template <KqFmt Fmt>
constexpr bool kq_has_two_scales() noexcept {
    return Fmt == KqFmt::K6;
}

template <KqFmt Fmt>
constexpr size_t kq_row_bytes(int cols) noexcept {
    if (cols <= 0 || (cols % kq_col_align<Fmt>()) != 0) return 0u;
    return (size_t(cols) / 32u) * size_t(kq_block_bytes<Fmt>());
}

template <KqFmt Fmt>
constexpr size_t kq_aux_row_bytes(int cols) noexcept {
    if (cols <= 0 || (cols % kq_col_align<Fmt>()) != 0) return 0u;
    if constexpr (Fmt == KqFmt::K4 || Fmt == KqFmt::K5) return (size_t(cols) / 256u) * 16u;
    else if constexpr (Fmt == KqFmt::K6) return (size_t(cols) / 256u) * 20u;
    else if constexpr (Fmt == KqFmt::Iq4n) return (size_t(cols) / 256u) * 8u;
    else return (size_t(cols) / 32u) * 2u;
}

#define TQLLM_KQ_OP_TAGS(FMT, PFX)                                                         \
    template <> struct KqOpTags<FMT> {                                                     \
        static constexpr const char * kMatvec = PFX "_matvec";                             \
        static constexpr const char * kDequant = PFX "_dequant_h";                         \
        static constexpr const char * kExpMatvec = PFX "_expert_matvec";                   \
        static constexpr const char * kExpMatvec2 = PFX "_expert_matvec2";                 \
        static constexpr const char * kExpMatvec2Swiglu = PFX "_expert_matvec2_swiglu";    \
        static constexpr const char * kExpDedup = PFX "_expert_matvec_dedup";              \
        static constexpr const char * kExpDedup2 = PFX "_expert_matvec_dedup2";            \
        static constexpr const char * kExpDedup2Swiglu = PFX "_expert_matvec_dedup2_swiglu"; \
        static constexpr const char * kExpGemm = PFX "_expert_gemm";                       \
        static constexpr const char * kExpGemmHost = PFX "_expert_gemm_with_host_counts";  \
        static constexpr const char * kExpGemmRelu = PFX "_expert_gemm_clamped_relu_sqr_h";\
        static constexpr const char * kExpGemmGu = PFX "_expert_gemm_gateup";              \
    };

template <KqFmt Fmt>
struct KqOpTags;

TQLLM_KQ_OP_TAGS(KqFmt::K4, "k4")
TQLLM_KQ_OP_TAGS(KqFmt::K5, "k5")
TQLLM_KQ_OP_TAGS(KqFmt::K6, "k6")
TQLLM_KQ_OP_TAGS(KqFmt::Iq4n, "iq4n")
TQLLM_KQ_OP_TAGS(KqFmt::Iq4l, "iq4l")
#undef TQLLM_KQ_OP_TAGS

// Convert two unsigned bytes in [0..241] inside `q_bytes` into IEEE FP16x2 via exact 1024.0h mantissa placement
// (0x6400 | u = 1024.0 + u, exact for u in [0..1023]), subtracting `offset` (1024, 1056, or 1152).
__device__ __forceinline__ f16x2 unpack_u8_pair_f16x2(uint32_t q_bytes, uint32_t sel, float offset) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t pk = __builtin_amdgcn_perm(0x00000064u, q_bytes, sel);
#else
    const uint32_t b0 = (q_bytes >> ((sel & 3u) * 8u)) & 0xFFu;
    const uint32_t b1 = (q_bytes >> (((sel >> 16) & 3u) * 8u)) & 0xFFu;
    const uint32_t pk = 0x64006400u | b0 | (b1 << 16);
#endif
    const f16x2 raw = __builtin_bit_cast(f16x2, pk);
    const f16x2 sub = {static_cast<_Float16>(offset), static_cast<_Float16>(offset)};
    return raw - sub;
}

__device__ __forceinline__ void unpack_u8x4_f16x2(uint32_t q_bytes, float offset, f16x2 & p01, f16x2 & p23) {
    p01 = unpack_u8_pair_f16x2(q_bytes, 0x04010400u, offset);
    p23 = unpack_u8_pair_f16x2(q_bytes, 0x04030402u, offset);
}

// Spread 4 high bits (K5) into bit 4 of each of 4 bytes: bit j -> byte j bit 4 (0x10 << 8*j).
__device__ __forceinline__ uint32_t spread_k5_hi4(uint32_t bits4) {
    return ((bits4 & 0x0Fu) * 0x02040810u) & 0x10101010u;
}

// Spread 8 high bits (K6: four 2-bit pairs) into bits 4..5 of each of 4 bytes.
__device__ __forceinline__ uint32_t spread_k6_hi8(uint32_t b8) {
    return ((b8 & 0x03u) << 4) | ((b8 & 0x0Cu) << 10) | ((b8 & 0x30u) << 16) | ((b8 & 0xC0u) << 22);
}

// Register-only 16-entry LUT lookup for 4 nibbles -> kvalues_iq4nl[n] + 128 in [1..241] (zero LDS / constant cache).
// kvalues_iq4nl = {-127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38,53,69,89,113}.
__device__ __forceinline__ uint32_t iq4_lut4(uint32_t nib4) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t sel = nib4 & 0x07070707u;
    const uint32_t v_lo = __builtin_amdgcn_perm(0x766A5D4Fu, 0x3F2D1801u, sel);
    const uint32_t v_hi = __builtin_amdgcn_perm(0xF1D9C5B5u, 0xA6998D81u, sel);
    const uint32_t mask = ((nib4 & 0x08080808u) >> 3) * 0xFFu;
    return (v_hi & mask) | (v_lo & ~mask);
#else
    static constexpr uint8_t kLutBias[16] = {
        1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241
    };
    uint32_t out = 0u;
    for (int i = 0; i < 4; ++i) out |= uint32_t(kLutBias[(nib4 >> (8 * i)) & 15u]) << (8 * i);
    return out;
#endif
}

__device__ __forceinline__ void decode_k4_16(uint32_t u0, uint32_t u1, f16x2 (&wh)[8]) {
    unpack_u8x4_f16x2(u0 & 0x0F0F0F0Fu, 1024.0f, wh[0], wh[1]);
    unpack_u8x4_f16x2((u0 >> 4) & 0x0F0F0F0Fu, 1024.0f, wh[2], wh[3]);
    unpack_u8x4_f16x2(u1 & 0x0F0F0F0Fu, 1024.0f, wh[4], wh[5]);
    unpack_u8x4_f16x2((u1 >> 4) & 0x0F0F0F0Fu, 1024.0f, wh[6], wh[7]);
}

__device__ __forceinline__ void decode_k5_16(uint32_t u0, uint32_t u1, uint32_t qh16, f16x2 (&wh)[8]) {
    unpack_u8x4_f16x2((u0 & 0x0F0F0F0Fu) | spread_k5_hi4(qh16), 1024.0f, wh[0], wh[1]);
    unpack_u8x4_f16x2(((u0 >> 4) & 0x0F0F0F0Fu) | spread_k5_hi4(qh16 >> 4), 1024.0f, wh[2], wh[3]);
    unpack_u8x4_f16x2((u1 & 0x0F0F0F0Fu) | spread_k5_hi4(qh16 >> 8), 1024.0f, wh[4], wh[5]);
    unpack_u8x4_f16x2(((u1 >> 4) & 0x0F0F0F0Fu) | spread_k5_hi4(qh16 >> 12), 1024.0f, wh[6], wh[7]);
}

__device__ __forceinline__ void decode_k6_16(uint32_t u0, uint32_t u1, uint32_t qh32, f16x2 (&wh)[8]) {
    unpack_u8x4_f16x2((u0 & 0x0F0F0F0Fu) | spread_k6_hi8(qh32), 1056.0f, wh[0], wh[1]);
    unpack_u8x4_f16x2(((u0 >> 4) & 0x0F0F0F0Fu) | spread_k6_hi8(qh32 >> 8), 1056.0f, wh[2], wh[3]);
    unpack_u8x4_f16x2((u1 & 0x0F0F0F0Fu) | spread_k6_hi8(qh32 >> 16), 1056.0f, wh[4], wh[5]);
    unpack_u8x4_f16x2(((u1 >> 4) & 0x0F0F0F0Fu) | spread_k6_hi8(qh32 >> 24), 1056.0f, wh[6], wh[7]);
}

__device__ __forceinline__ void decode_iq4_8_pair(uint32_t u, f16x2 & w0, f16x2 & w1, f16x2 & w2, f16x2 & w3) {
    const uint32_t ev = iq4_lut4(u & 0x0F0F0F0Fu);         // [v0, v2, v4, v6]
    const uint32_t od = iq4_lut4((u >> 4) & 0x0F0F0F0Fu);  // [v1, v3, v5, v7]
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t q0123 = __builtin_amdgcn_perm(od, ev, 0x05010400u);
    const uint32_t q4567 = __builtin_amdgcn_perm(od, ev, 0x07030602u);
#else
    const uint32_t q0123 = (ev & 0xFFu) | ((od & 0xFFu) << 8) |
                           ((ev & 0xFF00u) << 8) | ((od & 0xFF00u) << 16);
    const uint32_t q4567 = ((ev >> 16) & 0xFFu) | (((od >> 16) & 0xFFu) << 8) |
                           ((ev >> 8) & 0xFF0000u) | (od & 0xFF000000u);
#endif
    unpack_u8x4_f16x2(q0123, 1152.0f, w0, w1);
    unpack_u8x4_f16x2(q4567, 1152.0f, w2, w3);
}

__device__ __forceinline__ void decode_iq4_16(uint32_t u0, uint32_t u1, f16x2 (&wh)[8]) {
    decode_iq4_8_pair(u0, wh[0], wh[1], wh[2], wh[3]);
    decode_iq4_8_pair(u1, wh[4], wh[5], wh[6], wh[7]);
}

// Per-block scale/min decoders (all use alignment-safe memcpy for 2-byte aux fields).
__device__ __forceinline__ void decode_k4_scale_min(const uint8_t * hdr16, int ib, float & dl, float & ml) {
    __half hd, hdm;
    std::memcpy(&hd, hdr16, 2u);
    std::memcpy(&hdm, hdr16 + 2u, 2u);
    const uint8_t * q = hdr16 + 4u;
    uint8_t sc, mn;
    if (ib < 4) {
        sc = q[ib] & 63u;
        mn = q[ib + 4] & 63u;
    } else {
        sc = uint8_t((q[ib + 4] & 0x0Fu) | ((q[ib - 4] >> 6) << 4));
        mn = uint8_t((q[ib + 4] >> 4) | ((q[ib] >> 6) << 4));
    }
    dl = __half2float(hd) * float(sc);
    ml = __half2float(hdm) * float(mn);
}

__device__ __forceinline__ void decode_k6_scales(const uint8_t * rec20, int ib, float & d0, float & d1) {
    __half hd;
    std::memcpy(&hd, rec20 + 16u, 2u);
    const float d = __half2float(hd);
    d0 = d * float(static_cast<int8_t>(rec20[2 * ib]));
    d1 = d * float(static_cast<int8_t>(rec20[2 * ib + 1]));
}

__device__ __forceinline__ float decode_iq4n_scale(const uint8_t * rec8, int ib) {
    __half hd;
    uint16_t sh = 0u;
    std::memcpy(&hd, rec8, 2u);
    std::memcpy(&sh, rec8 + 2u, 2u);
    const uint8_t sl = rec8[4u + (ib >> 1)];
    const int ls = int((sl >> (4 * (ib & 1))) & 0x0Fu) | (int((sh >> (2 * ib)) & 3u) << 4);
    return __half2float(hd) * float(ls - 32);
}

__device__ __forceinline__ float decode_iq4l_scale(const uint8_t * aux_row, int b) {
    __half hd;
    std::memcpy(&hd, aux_row + size_t(b) * 2u, 2u);
    return __half2float(hd);
}

template <KqFmt Fmt>
__device__ __forceinline__ void decode_scales(const uint8_t * ar, int b, float & s0, float & s1, float & m0) {
    if constexpr (Fmt == KqFmt::K4 || Fmt == KqFmt::K5) {
        decode_k4_scale_min(ar + size_t(b >> 3) * 16u, b & 7, s0, m0);
        s1 = s0;
    } else if constexpr (Fmt == KqFmt::K6) {
        decode_k6_scales(ar + size_t(b >> 3) * 20u, b & 7, s0, s1);
        m0 = 0.0f;
    } else if constexpr (Fmt == KqFmt::Iq4n) {
        s0 = decode_iq4n_scale(ar + size_t(b >> 3) * 8u, b & 7);
        s1 = s0;
        m0 = 0.0f;
    } else {
        s0 = decode_iq4l_scale(ar, b);
        s1 = s0;
        m0 = 0.0f;
    }
}

// Decode one 16-weight half (w_h in {0, 1}) of 32-weight block `b` into 8 FP16x2 pairs (16B-aligned bank rows).
template <KqFmt Fmt>
__device__ __forceinline__ void decode_half16(const uint8_t * wr, int b, int w_h, f16x2 (&wh)[8]) {
    const uint8_t * bp = wr + size_t(b) * size_t(kq_block_bytes<Fmt>());
    if constexpr (Fmt == KqFmt::K5) {
        const uint32_t * p32 = reinterpret_cast<const uint32_t *>(bp);
        const uint32_t u0 = p32[w_h * 2 + 0];
        const uint32_t u1 = p32[w_h * 2 + 1];
        const uint32_t qh = p32[4];
        decode_k5_16(u0, u1, w_h ? (qh >> 16) : (qh & 0xFFFFu), wh);
    } else if constexpr (Fmt == KqFmt::K6) {
        const uint2 u = reinterpret_cast<const uint2 *>(bp)[w_h];
        const uint32_t qh = reinterpret_cast<const uint32_t *>(bp)[4 + w_h];
        decode_k6_16(u.x, u.y, qh, wh);
    } else {
        const uint2 u = reinterpret_cast<const uint2 *>(bp)[w_h];
        if constexpr (Fmt == KqFmt::K4) decode_k4_16(u.x, u.y, wh);
        else decode_iq4_16(u.x, u.y, wh);
    }
}

template <KqFmt Fmt, bool VecW = true>
__device__ __forceinline__ void decode_block32(
    const uint8_t * wr, const uint8_t * ar, int b,
    f16x2 (&wh0)[8], f16x2 (&wh1)[8], float & s0, float & s1, float & m0
) {
    decode_scales<Fmt>(ar, b, s0, s1, m0);
    const uint8_t * bp = wr + size_t(b) * size_t(kq_block_bytes<Fmt>());
    if constexpr (Fmt == KqFmt::K5) {
        uint32_t u[5];
        if constexpr (VecW) {
            const uint32_t * p32 = reinterpret_cast<const uint32_t *>(bp);
#pragma unroll
            for (int i = 0; i < 5; ++i) u[i] = p32[i];
        } else {
            std::memcpy(u, bp, sizeof(u));
        }
        decode_k5_16(u[0], u[1], u[4] & 0xFFFFu, wh0);
        decode_k5_16(u[2], u[3], u[4] >> 16, wh1);
    } else if constexpr (Fmt == KqFmt::K6) {
        uint2 u[3];
        if constexpr (VecW) {
            const uint2 * p64 = reinterpret_cast<const uint2 *>(bp);
            u[0] = p64[0];
            u[1] = p64[1];
            u[2] = p64[2];
        } else {
            std::memcpy(u, bp, sizeof(u));
        }
        decode_k6_16(u[0].x, u[0].y, u[2].x, wh0);
        decode_k6_16(u[1].x, u[1].y, u[2].y, wh1);
    } else {
        uint4 v{};
        if constexpr (VecW) v = *reinterpret_cast<const uint4 *>(bp);
        else std::memcpy(&v, bp, sizeof(v));
        if constexpr (Fmt == KqFmt::K4) {
            decode_k4_16(v.x, v.y, wh0);
            decode_k4_16(v.z, v.w, wh1);
        } else {
            decode_iq4_16(v.x, v.y, wh0);
            decode_iq4_16(v.z, v.w, wh1);
        }
    }
}

template <bool VecX>
__device__ __forceinline__ void dot16_with_xsum(
    const f16x2 (&wh)[8], const __half * __restrict__ x16, float & qdot, float & xsum
) {
    const f16x2 ones = {static_cast<_Float16>(1.0f), static_cast<_Float16>(1.0f)};
    if constexpr (VecX) {
        const uint4 xv0 = reinterpret_cast<const uint4 *>(x16)[0];
        const uint4 xv1 = reinterpret_cast<const uint4 *>(x16)[1];
        const f16x2 xh[8] = {
            __builtin_bit_cast(f16x2, xv0.x), __builtin_bit_cast(f16x2, xv0.y),
            __builtin_bit_cast(f16x2, xv0.z), __builtin_bit_cast(f16x2, xv0.w),
            __builtin_bit_cast(f16x2, xv1.x), __builtin_bit_cast(f16x2, xv1.y),
            __builtin_bit_cast(f16x2, xv1.z), __builtin_bit_cast(f16x2, xv1.w),
        };
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            qdot = fdot2_h2(wh[j], xh[j], qdot);
            xsum = fdot2_h2(ones, xh[j], xsum);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            f16x2 xh;
            std::memcpy(&xh, x16 + 2 * j, sizeof(xh));
            qdot = fdot2_h2(wh[j], xh, qdot);
            xsum = fdot2_h2(ones, xh, xsum);
        }
    }
}

__device__ __forceinline__ float dot16_affine_unfactored(
    const f16x2 (&wh)[8], float s0, float m0, const __half * __restrict__ x16, float acc
) {
#pragma unroll 1
    for (int j = 0; j < 8; ++j) {
        acc = fmaf(fmaf(s0, float(wh[j][0]), -m0), __half2float(x16[2 * j + 0]), acc);
        acc = fmaf(fmaf(s0, float(wh[j][1]), -m0), __half2float(x16[2 * j + 1]), acc);
    }
    return acc;
}

template <KqFmt Fmt, bool VecX = true>
__device__ __forceinline__ float dot32_unpacked_acc(
    const f16x2 (&wh0)[8], const f16x2 (&wh1)[8], float s0, float s1, float m0,
    const __half * __restrict__ x32, float acc
) {
    if constexpr (kq_has_min<Fmt>()) {
        float d0 = 0.0f, d1 = 0.0f, xsum = 0.0f;
        dot16_with_xsum<VecX>(wh0, x32, d0, xsum);
        dot16_with_xsum<VecX>(wh1, x32 + 16, d1, xsum);
        // Sum of 32 finite FP16 values is <= 2.1e6 (always finite in FP32); non-finite xsum implies +/-Inf or NaN in x32.
        // Fall back to exact unfactored (s0 * q - m0) * x so m0 == 0 or q == 0 never yields spurious 0 * Inf = NaN.
        if (__builtin_expect(isfinite(xsum), 1)) {
            return fmaf(-m0, xsum, fmaf(s0, d0 + d1, acc));
        }
        acc = dot16_affine_unfactored(wh0, s0, m0, x32, acc);
        return dot16_affine_unfactored(wh1, s0, m0, x32 + 16, acc);
    } else {
        float d0, d1;
        if constexpr (VecX) {
            d0 = dot16_h2_vec(wh0, x32);
            d1 = dot16_h2_vec(wh1, x32 + 16);
        } else {
            d0 = dot16_h2_scalar(wh0, x32);
            d1 = dot16_h2_scalar(wh1, x32 + 16);
        }
        if constexpr (kq_has_two_scales<Fmt>()) return fmaf(d1, s1, fmaf(d0, s0, acc));
        else return fmaf(d0 + d1, s0, acc);
    }
}

// ---- Dense dequant + matvec kernel templates (instantiated per format TU to stay well within build budget) ----

template <KqFmt Fmt>
__global__ void __launch_bounds__(256) kq_dequant_h_k(
    const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
    __half * __restrict__ out, int r0, int nr, int k
) {
    const uint32_t nb = uint32_t(k >> 5);
    const uint32_t total = uint32_t(nr) * nb;
    const uint32_t stride = uint32_t(gridDim.x) * 256u;
    const size_t w_rb = kq_row_bytes<Fmt>(k);
    const size_t a_rb = kq_aux_row_bytes<Fmt>(k);
    for (uint32_t idx = uint32_t(blockIdx.x) * 256u + uint32_t(threadIdx.x); idx < total; idx += stride) {
        const int r = r0 + int(idx / nb);
        const int b = int(idx % nb);
        const uint8_t * wr = w + size_t(r) * w_rb;
        const uint8_t * ar = aux + size_t(r) * a_rb;
        __half * out_r = out + size_t(r) * size_t(k);
        const bool vec_w = (reinterpret_cast<uintptr_t>(wr) & 15u) == 0u;
        const bool vec_o = (reinterpret_cast<uintptr_t>(out_r) & 15u) == 0u;
        f16x2 wh0[8], wh1[8];
        float s0 = 0.0f, s1 = 0.0f, m0 = 0.0f;
        if (vec_w) decode_block32<Fmt, true>(wr, ar, b, wh0, wh1, s0, s1, m0);
        else decode_block32<Fmt, false>(wr, ar, b, wh0, wh1, s0, s1, m0);
        __align__(16) __half v[32];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if constexpr (kq_has_min<Fmt>()) {
                v[2 * j + 0] = __float2half_rn(float(wh0[j][0]) * s0 - m0);
                v[2 * j + 1] = __float2half_rn(float(wh0[j][1]) * s0 - m0);
                v[16 + 2 * j + 0] = __float2half_rn(float(wh1[j][0]) * s0 - m0);
                v[16 + 2 * j + 1] = __float2half_rn(float(wh1[j][1]) * s0 - m0);
            } else {
                v[2 * j + 0] = __float2half_rn(float(wh0[j][0]) * s0);
                v[2 * j + 1] = __float2half_rn(float(wh0[j][1]) * s0);
                v[16 + 2 * j + 0] = __float2half_rn(float(wh1[j][0]) * s1);
                v[16 + 2 * j + 1] = __float2half_rn(float(wh1[j][1]) * s1);
            }
        }
        if (vec_o) {
            uint4 o[4];
            std::memcpy(o, v, sizeof(o));
            uint4 * dst4 = reinterpret_cast<uint4 *>(out_r) + size_t(b) * 4u;
#pragma unroll
            for (int j = 0; j < 4; ++j) dst4[j] = o[j];
        } else {
            std::memcpy(out_r + size_t(b) * 32u, v, sizeof(v));
        }
    }
}

template <KqFmt Fmt, int N, bool Vec>
__device__ __forceinline__ void accum_kq_32(
    const uint8_t * wr, const uint8_t * ar, int b,
    const __half * __restrict__ x, int k, float (&acc)[N]
) {
    f16x2 wh0[8], wh1[8];
    float s0 = 0.0f, s1 = 0.0f, m0 = 0.0f;
    decode_block32<Fmt, Vec>(wr, ar, b, wh0, wh1, s0, s1, m0);
    const size_t col = size_t(b) << 5;
#pragma unroll
    for (int c = 0; c < N; ++c) {
        acc[c] = dot32_unpacked_acc<Fmt, Vec>(wh0, wh1, s0, s1, m0, x + size_t(c) * size_t(k) + col, acc[c]);
    }
}

template <KqFmt Fmt, int N, bool F32>
__global__ void __launch_bounds__(128) kq_matvec_k(
    const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
    const __half * __restrict__ x, void * __restrict__ y,
    int rows, int k, int ldy
) {
    const int row = int(blockIdx.x) * (int(blockDim.x) >> 5) + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (row >= rows) return;
    const size_t col0 = size_t(blockIdx.y) * 16u;
    x += col0 * size_t(k);
    const int nb = k >> 5;
    const uint8_t * wr = w + size_t(row) * kq_row_bytes<Fmt>(k);
    const uint8_t * ar = aux + size_t(row) * kq_aux_row_bytes<Fmt>(k);
    float acc[N] = {};
    const bool vec16 = ((reinterpret_cast<uintptr_t>(wr) | reinterpret_cast<uintptr_t>(x)) & 15u) == 0u;
    if (vec16) {
        for (int b = lane; b < nb; b += 32) accum_kq_32<Fmt, N, true>(wr, ar, b, x, k, acc);
    } else {
        for (int b = lane; b < nb; b += 32) accum_kq_32<Fmt, N, false>(wr, ar, b, x, k, acc);
    }
#pragma unroll
    for (int c = 0; c < N; ++c) {
        float v = acc[c];
#pragma unroll
        for (int o = 16; o; o >>= 1) v += shfl_xor(kWave32Mask, v, o);
        if (lane == 0) {
            const size_t idx = (col0 + size_t(c)) * size_t(ldy) + size_t(row);
            if constexpr (F32) static_cast<float *>(y)[idx] = v;
            else static_cast<__nv_bfloat16 *>(y)[idx] = __float2bfloat16_rn(v);
        }
    }
}

template <KqFmt Fmt, int N, bool F32>
__global__ void __launch_bounds__(128) kq_matvec_splitk4_k(
    const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
    const __half * __restrict__ x, void * __restrict__ y,
    int rows, int k, int ldy
) {
    __shared__ float sm[4][N];
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const size_t col0 = size_t(blockIdx.y) * 16u;
    x += col0 * size_t(k);
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int nb = k >> 5;
    const uint8_t * wr = w + size_t(row) * kq_row_bytes<Fmt>(k);
    const uint8_t * ar = aux + size_t(row) * kq_aux_row_bytes<Fmt>(k);
    float acc[N] = {};
    const bool vec16 = ((reinterpret_cast<uintptr_t>(wr) | reinterpret_cast<uintptr_t>(x)) & 15u) == 0u;
    if (vec16) {
        for (int b = warp * 32 + lane; b < nb; b += 128) accum_kq_32<Fmt, N, true>(wr, ar, b, x, k, acc);
    } else {
        for (int b = warp * 32 + lane; b < nb; b += 128) accum_kq_32<Fmt, N, false>(wr, ar, b, x, k, acc);
    }
#pragma unroll
    for (int c = 0; c < N; ++c) {
        float v = acc[c];
#pragma unroll
        for (int o = 16; o; o >>= 1) v += shfl_xor(kWave32Mask, v, o);
        if (lane == 0) sm[warp][c] = v;
    }
    __syncthreads();
    if (warp == 0 && lane < N) {
        const float out_v = sm[0][lane] + sm[1][lane] + sm[2][lane] + sm[3][lane];
        const size_t idx = (col0 + size_t(lane)) * size_t(ldy) + size_t(row);
        if constexpr (F32) static_cast<float *>(y)[idx] = out_v;
        else static_cast<__nv_bfloat16 *>(y)[idx] = __float2bfloat16_rn(out_v);
    }
}

template <KqFmt Fmt, bool F32>
inline void launch_dense_matvec_impl(const uint8_t * w, const uint8_t * aux, const __half * x, void * y,
                                     int rows, int k, int n, cudaStream_t s, int ldy) {
    constexpr const char * tag = KqOpTags<Fmt>::kMatvec;
    tqllm::require_bf16(tag);
    if (n < 1) throw std::invalid_argument(std::string(tag) + ": n must be >= 1");
    if (rows <= 0 || k <= 0) return;
    if ((k % kq_col_align<Fmt>()) != 0)
        throw std::invalid_argument(std::string(tag) + ": k must be a multiple of " + std::to_string(kq_col_align<Fmt>()));
    if (!w || !aux || !x || !y) throw std::invalid_argument(std::string(tag) + ": null pointer");
    if (ldy < 0 || (ldy > 0 && ldy < rows)) throw std::invalid_argument(std::string(tag) + ": invalid ldy");
    if (!ldy) ldy = rows;
    dispatch_matvec_tiles<F32>(n, k, ldy, x, y, tag,
                               [&]<int N>(const __half * xt, void * yt, unsigned gy) {
        const bool splitk4 = rows <= 2048 && k >= 2048;
        const unsigned gx = pad_grid_x(splitk4 ? uint64_t(rows) : (uint64_t(rows) + 3u) / 4u, tag);
        if (splitk4) {
            kq_matvec_splitk4_k<Fmt, N, F32><<<dim3{gx, gy, 1u}, 128, 0, s>>>(w, aux, xt, yt, rows, k, ldy);
        } else {
            kq_matvec_k<Fmt, N, F32><<<dim3{gx, gy, 1u}, 128, 0, s>>>(w, aux, xt, yt, rows, k, ldy);
        }
        check_launch(tag);
    });
}

template <KqFmt Fmt>
void dense_matvec_bf16(const uint8_t * w, const uint8_t * aux, const __half * x, __nv_bfloat16 * y,
                       int rows, int k, int n, int ldy, cudaStream_t s) {
    launch_dense_matvec_impl<Fmt, false>(w, aux, x, y, rows, k, n, s, ldy);
}

template <KqFmt Fmt>
void dense_matvec_f32(const uint8_t * w, const uint8_t * aux, const __half * x, float * y,
                      int rows, int k, int n, cudaStream_t s) {
    launch_dense_matvec_impl<Fmt, true>(w, aux, x, y, rows, k, n, s, 0);
}

template <KqFmt Fmt>
void dense_dequant_h(const uint8_t * w, const uint8_t * aux, __half * out, int rows, int k, cudaStream_t s) {
    constexpr const char * tag = KqOpTags<Fmt>::kDequant;
    tqllm::require_bf16(tag);
    if (rows <= 0 || k <= 0) return;
    if ((k % kq_col_align<Fmt>()) != 0)
        throw std::invalid_argument(std::string(tag) + ": k must be a multiple of " + std::to_string(kq_col_align<Fmt>()));
    if (!w || !aux || !out) throw std::invalid_argument(std::string(tag) + ": null pointer");
    const uint32_t nb = uint32_t(k >> 5);
    const int max_nr = int(std::max<uint32_t>(1u, (1u << 24) / nb));
    for (int r0 = 0; r0 < rows; ) {
        const int nr = std::min(max_nr, rows - r0);
        const uint32_t total = uint32_t(nr) * nb;
        const unsigned gx = unsigned(std::min<uint32_t>(65535u, (total + 255u) / 256u));
        kq_dequant_h_k<Fmt><<<gx, 256, 0, s>>>(w, aux, out, r0, nr, k);
        check_launch(tag);
        r0 += nr;
    }
}

// Per-format routed-expert entry points (defined in kquant_experts_hip.cuh, explicitly instantiated across
// kquant_experts_hip.hip and iq4_experts_hip.hip).
template <KqFmt Fmt>
void expert_matvec(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                   int rows, int k, int max_experts, const int * ids, int n, int topk,
                   bool per_expert_input, cudaStream_t s);
template <KqFmt Fmt>
void expert_matvec2(const void * wa, const void * auxa, const void * wb, const void * auxb,
                    const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                    int rows, int k, int max_experts, const int * ids, int n, int topk, cudaStream_t s);
template <KqFmt Fmt>
void expert_matvec2_swiglu(const void * wg, const void * auxg, const void * wu, const void * auxu,
                           const __half * x, __half * ax,
                           int rows, int k, int max_experts, const int * ids, int n, int topk, cudaStream_t s);
template <KqFmt Fmt>
void expert_matvec_dedup(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                         int rows, int k, int max_experts, const int * dmap, int groups, cudaStream_t s);
template <KqFmt Fmt>
void expert_matvec_dedup2(const void * wa, const void * auxa, const void * wb, const void * auxb,
                          const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                          int rows, int k, int max_experts, const int * dmap, int groups, cudaStream_t s);
template <KqFmt Fmt>
void expert_matvec_dedup2_swiglu(const void * wg, const void * auxg, const void * wu, const void * auxu,
                                 const __half * x, __half * ax,
                                 int rows, int k, int max_experts, const int * dmap, int groups, cudaStream_t s);
template <KqFmt Fmt>
void expert_gemm(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                 int rows, int k, const int * counts, const int * groups, int capacity,
                 int experts, int topk, bool per_expert_input, cudaStream_t s);
template <KqFmt Fmt>
void expert_gemm_with_host_counts(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                                  int rows, int k, const int * counts, const int * host_counts,
                                  const int * groups, int capacity, int experts, int topk,
                                  bool per_expert_input, cudaStream_t s);
template <KqFmt Fmt>
void expert_gemm_clamped_relu_sqr_h(const void * w, const void * aux, const __half * x, __half * y,
                                    int rows, int k, float clamp_scale, const int * counts,
                                    const int * host_counts, const int * groups, int capacity,
                                    int experts, int topk, bool per_expert_input, cudaStream_t s);
template <KqFmt Fmt>
void expert_gemm_gateup(const void * wg, const void * auxg, const void * wu, const void * auxu,
                        const __half * x, __half * y, int rows, int k, const int * counts,
                        const int * groups, int capacity, int experts, int topk, cudaStream_t s);

#define TQLLM_KQ_DECLARE_EXTERN(FMT)                                                                           \
    extern template void dense_matvec_bf16<FMT>(const uint8_t *, const uint8_t *, const __half *,              \
                                                __nv_bfloat16 *, int, int, int, int, cudaStream_t);            \
    extern template void dense_matvec_f32<FMT>(const uint8_t *, const uint8_t *, const __half *, float *,      \
                                               int, int, int, cudaStream_t);                                   \
    extern template void dense_dequant_h<FMT>(const uint8_t *, const uint8_t *, __half *, int, int,            \
                                              cudaStream_t);                                                   \
    extern template void expert_matvec<FMT>(const void *, const void *, const __half *, __nv_bfloat16 *,       \
                                            int, int, int, const int *, int, int, bool, cudaStream_t);         \
    extern template void expert_matvec2<FMT>(const void *, const void *, const void *, const void *,           \
                                             const __half *, __nv_bfloat16 *, __nv_bfloat16 *, int, int, int,  \
                                             const int *, int, int, cudaStream_t);                             \
    extern template void expert_matvec2_swiglu<FMT>(const void *, const void *, const void *, const void *,    \
                                                    const __half *, __half *, int, int, int, const int *, int, \
                                                    int, cudaStream_t);                                        \
    extern template void expert_matvec_dedup<FMT>(const void *, const void *, const __half *, __nv_bfloat16 *, \
                                                  int, int, int, const int *, int, cudaStream_t);              \
    extern template void expert_matvec_dedup2<FMT>(const void *, const void *, const void *, const void *,     \
                                                   const __half *, __nv_bfloat16 *, __nv_bfloat16 *, int, int, \
                                                   int, const int *, int, cudaStream_t);                       \
    extern template void expert_matvec_dedup2_swiglu<FMT>(const void *, const void *, const void *,            \
                                                          const void *, const __half *, __half *, int, int,    \
                                                          int, const int *, int, cudaStream_t);                \
    extern template void expert_gemm<FMT>(const void *, const void *, const __half *, __nv_bfloat16 *, int,    \
                                          int, const int *, const int *, int, int, int, bool, cudaStream_t);   \
    extern template void expert_gemm_with_host_counts<FMT>(const void *, const void *, const __half *,         \
                                                           __nv_bfloat16 *, int, int, const int *,             \
                                                           const int *, const int *, int, int, int, bool,      \
                                                           cudaStream_t);                                      \
    extern template void expert_gemm_clamped_relu_sqr_h<FMT>(const void *, const void *, const __half *,       \
                                                             __half *, int, int, float, const int *,           \
                                                             const int *, const int *, int, int, int, bool,    \
                                                             cudaStream_t);                                    \
    extern template void expert_gemm_gateup<FMT>(const void *, const void *, const void *, const void *,       \
                                                 const __half *, __half *, int, int, const int *, const int *, \
                                                 int, int, int, cudaStream_t);

TQLLM_KQ_DECLARE_EXTERN(KqFmt::K4)
TQLLM_KQ_DECLARE_EXTERN(KqFmt::K5)
TQLLM_KQ_DECLARE_EXTERN(KqFmt::K6)
TQLLM_KQ_DECLARE_EXTERN(KqFmt::Iq4n)
TQLLM_KQ_DECLARE_EXTERN(KqFmt::Iq4l)
#undef TQLLM_KQ_DECLARE_EXTERN

}  // namespace tqllm_hip::kquant

#define TQLLM_HIP_INSTANTIATE_KQUANT_DENSE(FMT)                                                                \
namespace tqllm_hip::kquant {                                                                                  \
template void dense_matvec_bf16<FMT>(const uint8_t *, const uint8_t *, const __half *, __nv_bfloat16 *,        \
                                     int, int, int, int, cudaStream_t);                                        \
template void dense_matvec_f32<FMT>(const uint8_t *, const uint8_t *, const __half *, float *,                 \
                                    int, int, int, cudaStream_t);                                              \
template void dense_dequant_h<FMT>(const uint8_t *, const uint8_t *, __half *, int, int, cudaStream_t);        \
}

namespace tqllm::formats {
// Called from nvfp4_hip.hip::register_q4() inside the registry's call_once.
void register_kquant_hip();
}  // namespace tqllm::formats
