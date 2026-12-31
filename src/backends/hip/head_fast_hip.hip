// Native AMD ROCm/HIP wave32 fast LM head kernels (q5k_to_i8, q6k_to_i8, k3_from_i8h, u4h_from_i8h,
// u4h/k3 matvec & fused top-16, and exact Q6_K/Q5_K candidate rescore argmax) for RDNA3 / RDNA4 (gfx11xx / gfx12xx).
#include "device_caps.hpp"
#include "hip_wmma.cuh"
#include "kquant_hip.cuh"
#include "quant_kernels.cuh"
#include "zero_copy_guard.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace {

using tqllm_hip::ballot;
using tqllm_hip::check_launch;
using tqllm_hip::f16x2;
using tqllm_hip::fdot2_h2;
using tqllm_hip::kWave32Mask;
using tqllm_hip::pad_grid_x;
using tqllm_hip::shfl;
using tqllm_hip::shfl_up;
using tqllm_hip::shfl_xor;
using tqllm_hip::kquant::KqFmt;
using tqllm_hip::kquant::accum_kq_32;
using tqllm_hip::kquant::decode_k4_16;
using tqllm_hip::kquant::decode_k4_scale_min;
using tqllm_hip::kquant::decode_k6_scales;
using tqllm_hip::kquant::kq_aux_row_bytes;
using tqllm_hip::kquant::kq_row_bytes;
using tqllm_hip::kquant::unpack_u8x4_f16x2;

constexpr int kTopkChunks = 256;          // <= 256 so nchunks * 16 <= 4096 fits k6_merge_rescore_argmax
constexpr int kWmmaMt = 2;                // 32 rows per WMMA tile (2 x 16) matching CUDA quant_u4h_topk.cu

enum class HeadFmt : int { U4h = 0, K3 = 1 };

__device__ __forceinline__ bool topk_beats(float a, uint32_t ai, float b, uint32_t bi) {
    return a > b || (a == b && ai < bi);
}

// ---- Load-time head conversion kernels (zero stack arrays -> 0 B scratch) ----

__global__ void __launch_bounds__(256) q5k_to_i8_k(
    const uint8_t * __restrict__ w, int8_t * __restrict__ w8, __half * __restrict__ sc, int64_t ngroups
) {
    const int64_t stride = int64_t(gridDim.x) * 256;
    for (int64_t gi = int64_t(blockIdx.x) * 256 + int64_t(threadIdx.x); gi < ngroups; gi += stride) {
        const uint8_t * blk = w + (gi >> 4) * 176;
        const int e0 = int(gi & 15) * 16;
        const int j = e0 >> 5;
        float d = 0.0f, mn = 0.0f;
        decode_k4_scale_min(blk, j, d, mn);
        const uint8_t * qh = blk + 16;
        const uint8_t * qsj = blk + 48 + 32 * (j >> 1);
        const int l0 = e0 & 31;

        float amax = 0.0f;
#pragma unroll 1
        for (int t = 0; t < 16; ++t) {
            const int l = l0 + t;
            const uint8_t q = qsj[l];
            const int c = ((j & 1) ? (q >> 4) : (q & 0xF)) + (((qh[l] >> j) & 1) << 4);
            amax = fmaxf(amax, fabsf(d * float(c) - mn));
        }
        const __half sh = __float2half_rn(amax / 127.0f);
        const float st = __half2float(sh);
        const float inv = st > 0.0f ? (1.0f / st) : 0.0f;
        int8_t * dst = w8 + gi * 16;
#pragma unroll 1
        for (int t = 0; t < 16; ++t) {
            const int l = l0 + t;
            const uint8_t q = qsj[l];
            const int c = ((j & 1) ? (q >> 4) : (q & 0xF)) + (((qh[l] >> j) & 1) << 4);
            const float v = d * float(c) - mn;
            dst[t] = int8_t(max(-127, min(127, __float2int_rn(v * inv))));
        }
        sc[gi] = sh;
    }
}

__global__ void __launch_bounds__(256) q6k_to_i8_k(
    const uint8_t * __restrict__ w, int8_t * __restrict__ w8, __half * __restrict__ sc, int64_t ngroups
) {
    const int64_t stride = int64_t(gridDim.x) * 256;
    for (int64_t gi = int64_t(blockIdx.x) * 256 + int64_t(threadIdx.x); gi < ngroups; gi += stride) {
        const uint8_t * blk = w + (gi >> 4) * 210;
        const int el0 = int(gi & 15) * 16;
        const int h = el0 >> 7;
        const int q = (el0 & 127) >> 5;
        const int is = (el0 & 31) >> 4;
        const uint8_t * ql = blk + h * 64 + ((q & 1) ? 32 : 0);
        const uint8_t * qh = blk + 128 + h * 32;
        const int8_t * scl = reinterpret_cast<const int8_t *>(blk + 192) + h * 8;
        __half hd;
        __builtin_memcpy(&hd, blk + 208, 2u);
        sc[gi] = __float2half_rn(__half2float(hd) * float(scl[is + 2 * q]));
        const int l0 = is * 16;
        const int lo_shift = (q >= 2) ? 4 : 0;
        const int hi_shift = q * 2;
        int8_t * dst = w8 + gi * 16;
#pragma unroll 1
        for (int t = 0; t < 16; ++t) {
            const int l = l0 + t;
            const int v = ((ql[l] >> lo_shift) & 0xF) | (((qh[l] >> hi_shift) & 3) << 4);
            dst[t] = int8_t(v - 32);
        }
    }
}

__global__ void __launch_bounds__(128) k3_from_i8h_k(
    const int8_t * __restrict__ w8, const __half * __restrict__ sc,
    uint8_t * __restrict__ w3, uint8_t * __restrict__ kr, int64_t nblk
) {
    const int64_t stride = int64_t(gridDim.x) * 128;
    for (int64_t b = int64_t(blockIdx.x) * 128 + int64_t(threadIdx.x); b < nblk; b += stride) {
        const int8_t * w_blk = w8 + b * 256;
        const __half * s_blk = sc + b * 16;
        float dmax = 0.0f;
#pragma unroll 1
        for (int j = 0; j < 16; ++j) {
            const float sj_in = __half2float(s_blk[j]);
            const int8_t * wg = w_blk + j * 16;
            float lo = 0.0f, hi = 0.0f;
            for (int i = 0; i < 16; ++i) {
                const float v = float(wg[i]) * sj_in;
                lo = fminf(lo, v);
                hi = fmaxf(hi, v);
            }
            dmax = fmaxf(dmax, fmaxf(hi / 3.0f, -lo / 4.0f));
        }
        const __half hd = __float2half_rn(dmax / 31.0f);
        const float d = __half2float(hd);
        uint8_t * o = w3 + b * 96;
        uint8_t * r = kr + b * 20;
#pragma unroll 1
        for (int sub32 = 0; sub32 < 8; ++sub32) {
            uint32_t l0 = 0u, l1 = 0u, h_word = 0u;
#pragma unroll 1
            for (int g = 0; g < 2; ++g) {
                const int j = sub32 * 2 + g;
                const float sj_in = __half2float(s_blk[j]);
                const int8_t * wg = w_blk + j * 16;
                float lo = 0.0f, hi = 0.0f;
                for (int i = 0; i < 16; ++i) {
                    const float v = float(wg[i]) * sj_in;
                    lo = fminf(lo, v);
                    hi = fmaxf(hi, v);
                }
                const float scl_j = fmaxf(hi / 3.0f, -lo / 4.0f);
                const int sj = d > 0.0f ? max(scl_j > 0.0f ? 1 : 0, min(31, __float2int_rn(scl_j / d))) : 0;
                r[j] = uint8_t(int8_t(sj));
                const float s = d * float(sj);
                uint32_t lw = 0u;
                for (int i = 0; i < 16; ++i) {
                    const float v = float(wg[i]) * sj_in;
                    const int q = s > 0.0f ? max(-4, min(3, __float2int_rn(v / s))) : 0;
                    const uint32_t code = uint32_t(q + 4);
                    const int u = i >> 2;
                    const int jj = i & 3;
                    lw |= (code & 3u) << (8 * jj + 2 * u);
                    h_word |= (code >> 2) << (8 * jj + u + 4 * g);
                }
                if (g == 0) l0 = lw;
                else l1 = lw;
            }
            uint8_t * ob = o + sub32 * 12;
            __builtin_memcpy(ob + 0, &l0, 4u);
            __builtin_memcpy(ob + 4, &l1, 4u);
            __builtin_memcpy(ob + 8, &h_word, 4u);
        }
        __builtin_memcpy(r + 16, &hd, 2u);
        r[18] = 0u;
        r[19] = 0u;
    }
}

__global__ void __launch_bounds__(256) u4h_from_i8h_k(
    const int8_t * __restrict__ w8, const __half * __restrict__ sc,
    uint8_t * __restrict__ w4, __half2 * __restrict__ sm, int64_t nblk
) {
    const int64_t stride = int64_t(gridDim.x) * 256;
    for (int64_t b = int64_t(blockIdx.x) * 256 + int64_t(threadIdx.x); b < nblk; b += stride) {
        const int8_t * w_blk = w8 + b * 32;
        const float sc0 = __half2float(sc[b * 2]);
        const float sc1 = __half2float(sc[b * 2 + 1]);
        float lo = 1e30f, hi = -1e30f;
#pragma unroll 1
        for (int i = 0; i < 32; ++i) {
            const float v = float(w_blk[i]) * (i < 16 ? sc0 : sc1);
            lo = fminf(lo, v);
            hi = fmaxf(hi, v);
        }
        const __half hs = __float2half_rn((hi - lo) / 15.0f);
        const __half hm = __float2half_rn(lo);
        const float s = __half2float(hs);
        const float m = __half2float(hm);

        auto pack8 = [&](const int8_t * src, float sc_g, int u0) -> uint32_t {
            uint32_t word = 0u;
#pragma unroll
            for (int du = 0; du < 2; ++du) {
                const int base = (u0 + du) * 4;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float v = float(src[base + j]) * sc_g;
                    const uint32_t q = s > 0.0f ? uint32_t(max(0, min(15, __float2int_rn((v - m) / s)))) : 0u;
                    word |= q << (8 * j + du * 4);
                }
            }
            return word;
        };

        const uint4 out4 = make_uint4(
            pack8(w_blk, sc0, 0),
            pack8(w_blk, sc0, 2),
            pack8(w_blk + 16, sc1, 0),
            pack8(w_blk + 16, sc1, 2));
        __builtin_memcpy(w4 + b * 16, &out4, sizeof(out4));
        sm[b] = __halves2half2(hs, hm);
    }
}

// ---- Shared U4H / K3 32-weight FP16 dequantizers (matching CUDA quant_u4h_topk.cu hfma2u rounding) ----

__device__ __forceinline__ void decode_k3_codes16(uint32_t l_word, uint32_t h_word, int g, f16x2 (&wh)[8]) {
    const int hshift = g << 2;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const uint32_t c4 = ((l_word >> (2 * u)) & 0x03030303u) |
                            (((h_word >> (u + hshift)) & 0x01010101u) << 2);
        unpack_u8x4_f16x2(c4, 1024.0f, wh[2 * u], wh[2 * u + 1]);
    }
}

template <HeadFmt Fmt, bool Vec>
__device__ __forceinline__ void decode_head_block32(
    const uint8_t * wr, const void * aux_row, int b, f16x2 (&wh0)[8], f16x2 (&wh1)[8]
) {
    if constexpr (Fmt == HeadFmt::U4h) {
        uint4 v{};
        const uint8_t * bp = wr + size_t(b) * 16u;
        if constexpr (Vec) v = *reinterpret_cast<const uint4 *>(bp);
        else __builtin_memcpy(&v, bp, sizeof(v));
        decode_k4_16(v.x, v.y, wh0);
        decode_k4_16(v.z, v.w, wh1);
        const __half2 p = static_cast<const __half2 *>(aux_row)[b];
        const __half2 hs = __low2half2(p);
        const __half2 hm = __high2half2(p);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            wh0[j] = __hfma2(__half2{wh0[j]}, hs, hm).data;
            wh1[j] = __hfma2(__half2{wh1[j]}, hs, hm).data;
        }
    } else {
        uint32_t u[3];
        const uint8_t * bp = wr + size_t(b) * 12u;
        if constexpr (Vec) {
            const auto * p32 = reinterpret_cast<const uint32_t *>(bp);
            u[0] = p32[0];
            u[1] = p32[1];
            u[2] = p32[2];
        } else {
            __builtin_memcpy(u, bp, sizeof(u));
        }
        decode_k3_codes16(u[0], u[2], 0, wh0);
        decode_k3_codes16(u[1], u[2], 1, wh1);
        float s0 = 0.0f, s1 = 0.0f;
        decode_k6_scales(static_cast<const uint8_t *>(aux_row) + size_t(b >> 3) * 20u, b & 7, s0, s1);
        const __half2 p0 = __floats2half2_rn(s0, -4.0f * s0);
        const __half2 p1 = __floats2half2_rn(s1, -4.0f * s1);
        const __half2 sa0 = __low2half2(p0), ma0 = __high2half2(p0);
        const __half2 sa1 = __low2half2(p1), ma1 = __high2half2(p1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            wh0[j] = __hfma2(__half2{wh0[j]}, sa0, ma0).data;
            wh1[j] = __hfma2(__half2{wh1[j]}, sa1, ma1).data;
        }
    }
}

__device__ __forceinline__ float dot16_h2_u4(const f16x2 (&wh)[8], uint4 xv0, uint4 xv1, float acc) {
    acc = fdot2_h2(wh[0], __builtin_bit_cast(f16x2, xv0.x), acc);
    acc = fdot2_h2(wh[1], __builtin_bit_cast(f16x2, xv0.y), acc);
    acc = fdot2_h2(wh[2], __builtin_bit_cast(f16x2, xv0.z), acc);
    acc = fdot2_h2(wh[3], __builtin_bit_cast(f16x2, xv0.w), acc);
    acc = fdot2_h2(wh[4], __builtin_bit_cast(f16x2, xv1.x), acc);
    acc = fdot2_h2(wh[5], __builtin_bit_cast(f16x2, xv1.y), acc);
    acc = fdot2_h2(wh[6], __builtin_bit_cast(f16x2, xv1.z), acc);
    return fdot2_h2(wh[7], __builtin_bit_cast(f16x2, xv1.w), acc);
}

template <HeadFmt Fmt>
__host__ __device__ constexpr size_t head_w_row_bytes(int k) noexcept {
    if constexpr (Fmt == HeadFmt::U4h) return (size_t(k) >> 5) * 16u;
    else return (size_t(k) >> 8) * 96u;
}

template <HeadFmt Fmt>
__host__ __device__ constexpr size_t head_aux_row_bytes(int k) noexcept {
    if constexpr (Fmt == HeadFmt::U4h) return (size_t(k) >> 5) * 4u;
    else return (size_t(k) >> 8) * 20u;
}

template <HeadFmt Fmt, bool VecW>
__device__ __forceinline__ void decode_head_block32_wmma(
    const uint8_t * wr, const void * aux_row, int b, uint32_t lane,
    tqllm_hip::wmma::F16Frag & fw0, tqllm_hip::wmma::F16Frag & fw1
) {
    namespace wmma = tqllm_hip::wmma;
#if defined(__GFX12__)
    const uint32_t hi16 = lane >> 4;
    f16x2 wh0[4], wh1[4];
    if constexpr (Fmt == HeadFmt::U4h) {
        const uint8_t * bp = wr + size_t(b) * 16u;
        uint32_t u0 = 0u, u1 = 0u;
        if constexpr (VecW) {
            const auto * p32 = reinterpret_cast<const uint32_t *>(bp);
            u0 = p32[hi16];
            u1 = p32[2u + hi16];
        } else {
            __builtin_memcpy(&u0, bp + hi16 * 4u, 4u);
            __builtin_memcpy(&u1, bp + 8u + hi16 * 4u, 4u);
        }
        unpack_u8x4_f16x2(u0 & 0x0F0F0F0Fu, 1024.0f, wh0[0], wh0[1]);
        unpack_u8x4_f16x2((u0 >> 4) & 0x0F0F0F0Fu, 1024.0f, wh0[2], wh0[3]);
        unpack_u8x4_f16x2(u1 & 0x0F0F0F0Fu, 1024.0f, wh1[0], wh1[1]);
        unpack_u8x4_f16x2((u1 >> 4) & 0x0F0F0F0Fu, 1024.0f, wh1[2], wh1[3]);
        const __half2 p = static_cast<const __half2 *>(aux_row)[b];
        const __half2 hs = __low2half2(p);
        const __half2 hm = __high2half2(p);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wh0[j] = __hfma2(__half2{wh0[j]}, hs, hm).data;
            wh1[j] = __hfma2(__half2{wh1[j]}, hs, hm).data;
        }
    } else {
        uint32_t u[3];
        const uint8_t * bp = wr + size_t(b) * 12u;
        if constexpr (VecW) {
            const auto * p32 = reinterpret_cast<const uint32_t *>(bp);
            u[0] = p32[0];
            u[1] = p32[1];
            u[2] = p32[2];
        } else {
            __builtin_memcpy(u, bp, sizeof(u));
        }
        const int u_base = hi16 ? 2 : 0;
#pragma unroll
        for (int du = 0; du < 2; ++du) {
            const int ui = u_base + du;
            const uint32_t c4_0 = ((u[0] >> (2 * ui)) & 0x03030303u) | (((u[2] >> ui) & 0x01010101u) << 2);
            const uint32_t c4_1 = ((u[1] >> (2 * ui)) & 0x03030303u) | (((u[2] >> (ui + 4)) & 0x01010101u) << 2);
            unpack_u8x4_f16x2(c4_0, 1024.0f, wh0[2 * du], wh0[2 * du + 1]);
            unpack_u8x4_f16x2(c4_1, 1024.0f, wh1[2 * du], wh1[2 * du + 1]);
        }
        float s0 = 0.0f, s1 = 0.0f;
        decode_k6_scales(static_cast<const uint8_t *>(aux_row) + size_t(b >> 3) * 20u, b & 7, s0, s1);
        const __half2 p0 = __floats2half2_rn(s0, -4.0f * s0);
        const __half2 p1 = __floats2half2_rn(s1, -4.0f * s1);
        const __half2 sa0 = __low2half2(p0), ma0 = __high2half2(p0);
        const __half2 sa1 = __low2half2(p1), ma1 = __high2half2(p1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wh0[j] = __hfma2(__half2{wh0[j]}, sa0, ma0).data;
            wh1[j] = __hfma2(__half2{wh1[j]}, sa1, ma1).data;
        }
    }
    fw0 = __builtin_bit_cast(wmma::F16Frag, wh0);
    fw1 = __builtin_bit_cast(wmma::F16Frag, wh1);
#else
    (void) lane;
    f16x2 wh0[8], wh1[8];
    decode_head_block32<Fmt, VecW>(wr, aux_row, b, wh0, wh1);
    fw0 = __builtin_bit_cast(wmma::F16Frag, wh0);
    fw1 = __builtin_bit_cast(wmma::F16Frag, wh1);
#endif
}

template <bool VecX>
__device__ __forceinline__ tqllm_hip::wmma::F16Frag load_f16_frag_x(const __half * row16, uint32_t lane) {
    namespace wmma = tqllm_hip::wmma;
    if constexpr (VecX) {
        return wmma::load_f16_frag_row(reinterpret_cast<const uint16_t *>(row16), lane);
    } else {
#if defined(__GFX12__)
        uint4 v{};
        __builtin_memcpy(&v, row16 + ((lane >> 4) << 3), sizeof(v));
        return __builtin_bit_cast(wmma::F16Frag, v);
#else
        (void) lane;
        struct U4x2 { uint4 a, b; };
        U4x2 v{};
        __builtin_memcpy(&v.a, row16 + 0, 16u);
        __builtin_memcpy(&v.b, row16 + 8, 16u);
        return __builtin_bit_cast(wmma::F16Frag, v);
#endif
    }
}

template <HeadFmt Fmt, int MAX_C, bool Vec>
__device__ __forceinline__ void accum_head_row_global(
    const uint8_t * wr, const void * ar, const __half * __restrict__ xh,
    int k, int nb, int nc, int lane, float (&acc)[MAX_C]
) {
    for (int b = lane; b < nb; b += 32) {
        f16x2 wh0[8], wh1[8];
        decode_head_block32<Fmt, Vec>(wr, ar, b, wh0, wh1);
        const size_t col = size_t(b) << 5;
#pragma unroll
        for (int c = 0; c < MAX_C; ++c) {
            if (c < nc) {
                const __half * xp = xh + size_t(c) * size_t(k) + col;
                uint4 x0{}, x1{}, x2{}, x3{};
                if constexpr (Vec) {
                    const auto * p4 = reinterpret_cast<const uint4 *>(xp);
                    x0 = p4[0];
                    x1 = p4[1];
                    x2 = p4[2];
                    x3 = p4[3];
                } else {
                    __builtin_memcpy(&x0, xp + 0, 16u);
                    __builtin_memcpy(&x1, xp + 8, 16u);
                    __builtin_memcpy(&x2, xp + 16, 16u);
                    __builtin_memcpy(&x3, xp + 24, 16u);
                }
                acc[c] = dot16_h2_u4(wh0, x0, x1, acc[c]);
                acc[c] = dot16_h2_u4(wh1, x2, x3, acc[c]);
            }
        }
    }
}

// ---- Dense FP32 matvec (fallback logits path for draft_head_logits_bf16) ----

template <HeadFmt Fmt, int MAX_C>
__global__ void __launch_bounds__(128) head_matvec_f32_k(
    const uint8_t * __restrict__ w, const void * __restrict__ aux,
    const __half * __restrict__ xh, float * __restrict__ y,
    int rows, int k, int nc
) {
    const int row = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (row >= rows) return;
    const int nb = k >> 5;
    const uint8_t * wr = w + size_t(row) * head_w_row_bytes<Fmt>(k);
    const uint8_t * ar = static_cast<const uint8_t *>(aux) + size_t(row) * head_aux_row_bytes<Fmt>(k);
    const bool vec_w = (Fmt == HeadFmt::U4h)
        ? ((reinterpret_cast<uintptr_t>(wr) & 15u) == 0u)
        : ((reinterpret_cast<uintptr_t>(wr) & 3u) == 0u);
    const bool vec_x = (reinterpret_cast<uintptr_t>(xh) & 15u) == 0u;
    float acc[MAX_C] = {};
    if (vec_w && vec_x) accum_head_row_global<Fmt, MAX_C, true>(wr, ar, xh, k, nb, nc, lane, acc);
    else accum_head_row_global<Fmt, MAX_C, false>(wr, ar, xh, k, nb, nc, lane, acc);
#pragma unroll
    for (int c = 0; c < MAX_C; ++c) {
        if (c < nc) {
            float v = acc[c];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += shfl_xor(kWave32Mask, v, o);
            if (lane == 0) y[size_t(c) * size_t(rows) + size_t(row)] = v;
        }
    }
}

template <HeadFmt Fmt>
void launch_head_matvec_f32(const uint8_t * w, const void * aux, const __half * xh, float * y,
                            int rows, int k, int ncols, cudaStream_t s, const char * tag) {
    tqllm::require_bf16(tag);
    if (ncols < 1) throw std::invalid_argument(std::string(tag) + ": ncols must be >= 1");
    if (rows <= 0 || k <= 0) return;
    const int k_align = (Fmt == HeadFmt::K3) ? 256 : 32;
    if ((k % k_align) != 0)
        throw std::invalid_argument(std::string(tag) + ": k must be a multiple of " + std::to_string(k_align));
    if (!w || !aux || !xh || !y) throw std::invalid_argument(std::string(tag) + ": null pointer");
    const unsigned gx = pad_grid_x((uint64_t(rows) + 3u) / 4u, tag);
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = std::min(8, ncols - c0);
        const __half * xc = xh + size_t(c0) * size_t(k);
        float * yc = y + size_t(c0) * size_t(rows);
        if (nc == 1) head_matvec_f32_k<Fmt, 1><<<gx, 128, 0, s>>>(w, aux, xc, yc, rows, k, 1);
        else if (nc == 2) head_matvec_f32_k<Fmt, 2><<<gx, 128, 0, s>>>(w, aux, xc, yc, rows, k, 2);
        else if (nc <= 4) head_matvec_f32_k<Fmt, 4><<<gx, 128, 0, s>>>(w, aux, xc, yc, rows, k, nc);
        else head_matvec_f32_k<Fmt, 8><<<gx, 128, 0, s>>>(w, aux, xc, yc, rows, k, nc);
        check_launch(tag);
    }
}

// ---- Fused U4H / K3 matvec + per-CTA wave32 register top-16 ----
// Shared wave32 register top-16 insertion (lanes 0..15 hold sorted descending top-16, ties -> lower row id).
__device__ __forceinline__ void warp_insert_top16(
    float val, uint32_t row_base, int n_active, int lane,
    float & my_v, uint32_t & my_i, float & mv, uint32_t & mi
) {
    const bool active = lane < n_active;
    const uint32_t rid = row_base + uint32_t(lane);
    uint32_t hmask = ballot(kWave32Mask, active && topk_beats(val, rid, mv, mi));
    while (hmask) {
        const int bit = __ffs(int(hmask)) - 1;
        hmask &= hmask - 1u;
        const float nv = shfl(kWave32Mask, val, bit);
        const uint32_t ni = row_base + uint32_t(bit);
        if (!topk_beats(nv, ni, mv, mi)) continue;
        const uint32_t better = ballot(kWave32Mask, (lane < 16) && topk_beats(my_v, my_i, nv, ni));
        const int pos = __popc(better);
        const float up_v = shfl_up(kWave32Mask, my_v, 1u);
        const uint32_t up_i = shfl_up(kWave32Mask, my_i, 1u);
        if (lane == pos) {
            my_v = nv;
            my_i = ni;
        } else if (lane > pos && lane < 16) {
            my_v = up_v;
            my_i = up_i;
        }
        mv = shfl(kWave32Mask, my_v, 15);
        mi = shfl(kWave32Mask, my_i, 15);
    }
}

template <HeadFmt Fmt, bool Vec>
__device__ __forceinline__ void accum_head_tile_wmma(
    const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux_b, const __half * __restrict__ xh,
    size_t w_rb, size_t a_rb, int rows, int k, int nb, int nc, int base_row0,
    int warp, int lane, tqllm_hip::wmma::F32Acc (&acc)[kWmmaMt]
) {
    namespace wmma = tqllm_hip::wmma;
    const int r16 = lane & 15;
    const bool x_ok = r16 < nc;
    for (int b = warp; b < nb; b += 8) {
        wmma::F16Frag fx0 = wmma::zero_f16();
        wmma::F16Frag fx1 = wmma::zero_f16();
        if (x_ok) {
            const __half * xp = xh + size_t(r16) * size_t(k) + (size_t(b) << 5);
            fx0 = load_f16_frag_x<Vec>(xp, uint32_t(lane));
            fx1 = load_f16_frag_x<Vec>(xp + 16, uint32_t(lane));
        }
#pragma unroll
        for (int m = 0; m < kWmmaMt; ++m) {
            const int row0 = base_row0 + m * 16;
            if (row0 < rows) {
                const int row = min(row0 + r16, rows - 1);
                const uint8_t * wr = w + size_t(row) * w_rb;
                const void * ar = aux_b + size_t(row) * a_rb;
                wmma::F16Frag fw0, fw1;
                decode_head_block32_wmma<Fmt, Vec>(wr, ar, b, uint32_t(lane), fw0, fw1);
                acc[m] = wmma::mma_f16(fx0, fw0, acc[m]);
                acc[m] = wmma::mma_f16(fx1, fw1, acc[m]);
            }
        }
    }
}

// Native wave32 FP16 WMMA fused top-16 for all widths 1 <= nc <= 16 (matching CUDA quant_u4h_topk.cu):
// 8 warps split K across 16x16x16 WMMA tiles (kWmmaMt=2 -> 32 rows/tile, batch-invariant across all nc),
// reduce across K-warps via 8 KiB LDS, then each warp updates its column(s)' running register top-16.
template <HeadFmt Fmt, int PASSES>
__global__ void __launch_bounds__(256) head_topk16_wmma_k(
    const uint8_t * __restrict__ w, const void * __restrict__ aux,
    const __half * __restrict__ xh, int rows, int k, int nc,
    float * __restrict__ cv, uint32_t * __restrict__ ci, int nchunks
) {
    namespace wmma = tqllm_hip::wmma;
    __shared__ float s_red[8][16][16];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int nb = k >> 5;
    const int total_tiles = (rows + 16 * kWmmaMt - 1) / (16 * kWmmaMt);
    const bool vec_w = (Fmt == HeadFmt::U4h)
        ? ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u)
        : ((reinterpret_cast<uintptr_t>(w) & 3u) == 0u);
    const bool vec_x = (reinterpret_cast<uintptr_t>(xh) & 15u) == 0u;
    const size_t w_rb = head_w_row_bytes<Fmt>(k);
    const size_t a_rb = head_aux_row_bytes<Fmt>(k);
    const auto * aux_b = static_cast<const uint8_t *>(aux);

    float my_v[PASSES], mv[PASSES];
    uint32_t my_i[PASSES], mi[PASSES];
#pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        my_v[p] = -INFINITY;
        my_i[p] = 0xffffffffu;
        mv[p] = -INFINITY;
        mi[p] = 0xffffffffu;
    }

    for (int tile = int(blockIdx.x); tile < total_tiles; tile += nchunks) {
        const int base_row0 = tile * 16 * kWmmaMt;
        wmma::F32Acc acc[kWmmaMt];
#pragma unroll
        for (int m = 0; m < kWmmaMt; ++m) acc[m] = wmma::zero_f32();
        if (vec_w && vec_x) {
            accum_head_tile_wmma<Fmt, true>(w, aux_b, xh, w_rb, a_rb, rows, k, nb, nc, base_row0, warp, lane, acc);
        } else {
            accum_head_tile_wmma<Fmt, false>(w, aux_b, xh, w_rb, a_rb, rows, k, nb, nc, base_row0, warp, lane, acc);
        }

#pragma unroll
        for (int m = 0; m < kWmmaMt; ++m) {
            const int row0 = base_row0 + m * 16;
            if (row0 < rows) {
                __syncthreads();
#pragma unroll
                for (int i = 0; i < wmma::kAccRegs; ++i) {
                    const int col = wmma::out_a_idx(uint32_t(lane), i);
                    s_red[warp][col][r16] = acc[m][i];
                }
                __syncthreads();
                const int n_act = min(16, rows - row0);
#pragma unroll
                for (int p = 0; p < PASSES; ++p) {
                    const int col = p * 8 + warp;
                    if (col < nc) {
                        float val = 0.0f;
                        if (lane < n_act) {
#pragma unroll
                            for (int kw = 0; kw < 8; ++kw) val += s_red[kw][col][lane];
                        }
                        warp_insert_top16(val, uint32_t(row0), n_act, lane, my_v[p], my_i[p], mv[p], mi[p]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int col = p * 8 + warp;
        if (col < nc && lane < 16) {
            const int64_t dst = (int64_t(col) * int64_t(nchunks) + int64_t(blockIdx.x)) * 16 + lane;
            cv[dst] = my_v[p];
            ci[dst] = my_i[p];
        }
    }
}

template <int kItems>
__device__ __forceinline__ void warp_select_top16(
    const float (&vals)[kItems], const uint32_t (&ids)[kItems], int lane,
    float * out_v, uint32_t * out_i
) {
    float lv = INFINITY;
    uint32_t li = 0xffffffffu;
    for (int r = 0; r < 16; ++r) {
        float bv = -INFINITY;
        uint32_t bi = 0xffffffffu;
#pragma unroll
        for (int j = 0; j < kItems; ++j) {
            const float a = vals[j];
            const uint32_t id = ids[j];
            if (id != 0xffffffffu && (r == 0 || a < lv || (a == lv && id > li)) && topk_beats(a, id, bv, bi)) {
                bv = a;
                bi = id;
            }
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = shfl_xor(kWave32Mask, bv, o);
            const uint32_t oi = shfl_xor(kWave32Mask, bi, o);
            if (oi != 0xffffffffu && topk_beats(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            out_v[r] = bv;
            out_i[r] = bi;
        }
        lv = bv;
        li = bi;
    }
}

// Merge up to 4096 chunk candidates (16 items/lane x 256 threads) into the exact top-16 (descending, ties -> lower id).
__device__ __forceinline__ void head_topk16_merge_body(
    const float * __restrict__ cv, const uint32_t * __restrict__ ci, int ncand, int row,
    float * __restrict__ out_vals, uint32_t * __restrict__ out_idx
) {
    constexpr int kItems = 16;
    __shared__ float sv[8][16];
    __shared__ uint32_t si[8][16];
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float * v = cv + int64_t(row) * int64_t(ncand);
    const uint32_t * ix = ci + int64_t(row) * int64_t(ncand);

    float mv[kItems];
    uint32_t mi[kItems];
    const int base = warp * 32 * kItems;
#pragma unroll
    for (int j = 0; j < kItems; ++j) {
        const int i = base + lane + j * 32;
        mv[j] = (i < ncand) ? v[i] : -INFINITY;
        mi[j] = (i < ncand) ? ix[i] : 0xffffffffu;
    }
    warp_select_top16<kItems>(mv, mi, lane, sv[warp], si[warp]);
    __syncthreads();

    if (warp == 0) {
        float c_v[4];
        uint32_t c_i[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k2 = lane + j * 32;
            c_v[j] = sv[k2 >> 4][k2 & 15];
            c_i[j] = si[k2 >> 4][k2 & 15];
        }
        warp_select_top16<4>(c_v, c_i, lane, out_vals, out_idx);
    }
}

__global__ void __launch_bounds__(256) head_topk16_merge_k(
    const float * __restrict__ cv, const uint32_t * __restrict__ ci, int ncand,
    float * __restrict__ vals, uint32_t * __restrict__ idx
) {
    const int row = int(blockIdx.x);
    head_topk16_merge_body(cv, ci, ncand, row, vals + int64_t(row) * 16, idx + int64_t(row) * 16);
}

// ---- Exact Q6_K / Q5_K 16-candidate rescore + argmax (matches 1-wave full-vocab kq_matvec_k<Fmt, 1, true>) ----

template <KqFmt Fmt>
__device__ __forceinline__ void k6_rescore_argmax_body(
    const uint8_t * __restrict__ w, const uint8_t * __restrict__ kr,
    const __half * __restrict__ xh, const uint32_t * cand_row,
    int k, int c, uint32_t * __restrict__ out
) {
    __shared__ float sv[16];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = k >> 5;
    const size_t w_rb = kq_row_bytes<Fmt>(k);
    const size_t a_rb = kq_aux_row_bytes<Fmt>(k);
    const __half * xr = xh + size_t(c) * size_t(k);

#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int j = warp + pass * 8;
        const uint32_t id = cand_row[j];
        if (id == 0xffffffffu) {
            if (lane == 0) sv[j] = -INFINITY;
            continue;
        }
        const uint8_t * wr = w + size_t(id) * w_rb;
        const uint8_t * ar = kr + size_t(id) * a_rb;
        const bool vec16 = ((reinterpret_cast<uintptr_t>(wr) | reinterpret_cast<uintptr_t>(xr)) & 15u) == 0u;
        float acc[1] = {0.0f};
        if (vec16) {
            for (int b = lane; b < nb; b += 32) accum_kq_32<Fmt, 1, true>(wr, ar, b, xr, k, acc);
        } else {
            for (int b = lane; b < nb; b += 32) accum_kq_32<Fmt, 1, false>(wr, ar, b, xr, k, acc);
        }
        float v = acc[0];
#pragma unroll
        for (int o = 16; o; o >>= 1) v += shfl_xor(kWave32Mask, v, o);
        if (lane == 0) sv[j] = v;
    }
    __syncthreads();

    if (tid == 0) {
        // NaN scores never win; 0xffffffffu when no candidate has a non-NaN score.
        float bv = -INFINITY;
        uint32_t bi = 0xffffffffu;
        for (int j = 0; j < 16; ++j) {
            const uint32_t id = cand_row[j];
            if (id != 0xffffffffu && topk_beats(sv[j], id, bv, bi)) {
                bv = sv[j];
                bi = id;
            }
        }
        out[c] = bi;
    }
}

template <KqFmt Fmt>
__global__ void __launch_bounds__(256) k6_rescore_argmax_k(
    const uint8_t * __restrict__ w, const uint8_t * __restrict__ kr,
    const __half * __restrict__ xh, const uint32_t * __restrict__ cand,
    int k, uint32_t * __restrict__ out
) {
    const int c = int(blockIdx.x);
    k6_rescore_argmax_body<Fmt>(w, kr, xh, cand + size_t(c) * 16u, k, c, out);
}

template <KqFmt Fmt>
__global__ void __launch_bounds__(256) k6_merge_rescore_argmax_k(
    const uint8_t * __restrict__ w, const uint8_t * __restrict__ kr,
    const __half * __restrict__ xh, const float * __restrict__ cv,
    const uint32_t * __restrict__ ci, int ncand, int k, uint32_t * __restrict__ out
) {
    __shared__ float cand_v[16];
    __shared__ uint32_t cand_i[16];
    const int c = int(blockIdx.x);
    head_topk16_merge_body(cv, ci, ncand, c, cand_v, cand_i);
    __syncthreads();
    k6_rescore_argmax_body<Fmt>(w, kr, xh, cand_i, k, c, out);
}

// Per-device CU-aligned chunk count (<= kTopkChunks = 256 so nchunks * 16 <= 4096).
inline int topk16_nchunks(int rows) {
    const int sms = tqllm::device_caps().sm_count;
    const int max_chunks = (sms > 0 && sms <= kTopkChunks) ? (kTopkChunks / sms) * sms : kTopkChunks;
    const int tile_rows = 16 * kWmmaMt;
    const int ntiles = (rows + tile_rows - 1) / tile_rows;
    return std::max(1, std::min(max_chunks, ntiles));
}

template <HeadFmt Fmt>
void launch_head_topk16_batch(const uint8_t * w, const void * aux, const __half * xh,
                              int rows, int k, int nc, float * cv, uint32_t * ci,
                              int nchunks, cudaStream_t s, const char * tag) {
    if (nc <= 8) {
        head_topk16_wmma_k<Fmt, 1><<<unsigned(nchunks), 256, 0, s>>>(w, aux, xh, rows, k, nc, cv, ci, nchunks);
    } else {
        head_topk16_wmma_k<Fmt, 2><<<unsigned(nchunks), 256, 0, s>>>(w, aux, xh, rows, k, nc, cv, ci, nchunks);
    }
    check_launch(tag);
}

template <HeadFmt Fmt>
void launch_head_topk16_impl(const uint8_t * w, const void * aux, const __half * xh,
                             int rows, int k, int ncols, float * vals, uint32_t * idx,
                             void * scratch, cudaStream_t s, bool tiled, const char * tag) {
    tqllm::require_bf16(tag);
    if (tiled) throw std::invalid_argument(std::string(tag) + ": tiled head layout is not supported on HIP");
    if (rows <= 0 || k <= 0 || ncols < 1) throw std::invalid_argument(std::string(tag) + ": invalid shape");
    if ((Fmt == HeadFmt::K3 && (k % 256) != 0) || (k % 64) != 0)
        throw std::invalid_argument(std::string(tag) + ": incompatible k");
    if (!w || !aux || !xh || !vals || !idx || !scratch)
        throw std::invalid_argument(std::string(tag) + ": null pointer");
    const int nchunks = topk16_nchunks(rows);
    auto * cv = static_cast<float *>(scratch);
    auto * ci = reinterpret_cast<uint32_t *>(cv + size_t(std::min(16, ncols)) * size_t(nchunks) * 16u);
    for (int b = 0; b < ncols; b += 16) {
        const int nc = std::min(16, ncols - b);
        launch_head_topk16_batch<Fmt>(w, aux, xh + size_t(b) * size_t(k), rows, k, nc, cv, ci, nchunks, s, tag);
        head_topk16_merge_k<<<unsigned(nc), 256, 0, s>>>(cv, ci, nchunks * 16,
                                                         vals + size_t(b) * 16u, idx + size_t(b) * 16u);
        check_launch(tag);
    }
}

template <HeadFmt Fmt>
int launch_head_topk16_chunks_impl(const uint8_t * w, const void * aux, const __half * xh,
                                   int rows, int k, int ncols, void * scratch, cudaStream_t s,
                                   bool tiled, const char * tag) {
    tqllm::require_bf16(tag);
    if (tiled) throw std::invalid_argument(std::string(tag) + ": tiled head layout is not supported on HIP");
    if (rows <= 0 || k <= 0 || ncols < 1 || ncols > 16)
        throw std::invalid_argument(std::string(tag) + ": invalid shape");
    if ((Fmt == HeadFmt::K3 && (k % 256) != 0) || (k % 64) != 0)
        throw std::invalid_argument(std::string(tag) + ": incompatible k");
    if (!w || !aux || !xh || !scratch) throw std::invalid_argument(std::string(tag) + ": null pointer");
    const int nchunks = topk16_nchunks(rows);
    auto * cv = static_cast<float *>(scratch);
    auto * ci = reinterpret_cast<uint32_t *>(cv + size_t(ncols) * size_t(nchunks) * 16u);
    launch_head_topk16_batch<Fmt>(w, aux, xh, rows, k, ncols, cv, ci, nchunks, s, tag);
    return nchunks * 16;
}

}  // namespace

namespace tqllm_cuda {

void q5k_to_i8(const void * q5k, int8_t * w8, __half * sc, int rows, int k, cudaStream_t s) {
    if (rows <= 0 || k <= 0) return;
    if ((k % 256) != 0 || !q5k || !w8 || !sc)
        throw std::invalid_argument("q5k_to_i8: invalid shape or null pointer");
    require_device_memory(q5k, "q5k_to_i8 input");
    require_device_memory(w8, "q5k_to_i8 int8 rows");
    require_device_memory(sc, "q5k_to_i8 scales");
    const int64_t ng = (int64_t(rows) * int64_t(k)) >> 4;
    const unsigned gx = unsigned(std::min<int64_t>(65535, (ng + 255) / 256));
    q5k_to_i8_k<<<gx, 256, 0, s>>>(static_cast<const uint8_t *>(q5k), w8, sc, ng);
    check_launch("q5k_to_i8");
}

void q6k_to_i8(const void * q6k, int8_t * w8, __half * sc, int rows, int k, cudaStream_t s) {
    if (rows <= 0 || k <= 0) return;
    if ((k % 256) != 0 || !q6k || !w8 || !sc)
        throw std::invalid_argument("q6k_to_i8: invalid shape or null pointer");
    require_device_memory(q6k, "q6k_to_i8 input");
    require_device_memory(w8, "q6k_to_i8 int8 rows");
    require_device_memory(sc, "q6k_to_i8 scales");
    const int64_t ng = (int64_t(rows) * int64_t(k)) >> 4;
    const unsigned gx = unsigned(std::min<int64_t>(65535, (ng + 255) / 256));
    q6k_to_i8_k<<<gx, 256, 0, s>>>(static_cast<const uint8_t *>(q6k), w8, sc, ng);
    check_launch("q6k_to_i8");
}

void k3_from_i8h(const int8_t * w8, const __half * sc, uint8_t * w3, uint8_t * kr, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    if ((n % 256) != 0 || !w8 || !sc || !w3 || !kr)
        throw std::invalid_argument("k3_from_i8h: invalid length or null pointer");
    require_device_memory(w8, "k3_from_i8h int8 rows");
    require_device_memory(sc, "k3_from_i8h scales");
    require_device_memory(w3, "k3_from_i8h output");
    require_device_memory(kr, "k3_from_i8h scale records");
    const int64_t nblk = n >> 8;
    const unsigned gx = unsigned(std::min<int64_t>(65535, (nblk + 127) / 128));
    k3_from_i8h_k<<<gx, 128, 0, s>>>(w8, sc, w3, kr, nblk);
    check_launch("k3_from_i8h");
}

void u4h_from_i8h(const int8_t * w8, const __half * sc, uint8_t * w4, __half2 * sm, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    if ((n % 32) != 0 || !w8 || !sc || !w4 || !sm)
        throw std::invalid_argument("u4h_from_i8h: invalid length or null pointer");
    require_device_memory(w8, "u4h_from_i8h int8 rows");
    require_device_memory(sc, "u4h_from_i8h scales");
    require_device_memory(w4, "u4h_from_i8h output");
    require_device_memory(sm, "u4h_from_i8h scale/min");
    const int64_t nblk = n >> 5;
    const unsigned gx = unsigned(std::min<int64_t>(65535, (nblk + 255) / 256));
    u4h_from_i8h_k<<<gx, 256, 0, s>>>(w8, sc, w4, sm, nblk);
    check_launch("u4h_from_i8h");
}

void u4h_matvec(const uint8_t * w4, const __half2 * sm, const __half * xh, float * y,
                int rows, int k, int ncols, cudaStream_t s) {
    launch_head_matvec_f32<HeadFmt::U4h>(w4, sm, xh, y, rows, k, ncols, s, "u4h_matvec");
}

void k3_matvec(const uint8_t * w3, const uint8_t * kr, const __half * xh, float * y,
               int rows, int k, int ncols, cudaStream_t s) {
    launch_head_matvec_f32<HeadFmt::K3>(w3, kr, xh, y, rows, k, ncols, s, "k3_matvec");
}

size_t u4h_topk16_scratch_bytes(int ncols) {
    return size_t(std::min(16, std::max(1, ncols))) * size_t(kTopkChunks) * 16u * 8u;
}

void u4h_topk16(const uint8_t * w4, const __half2 * sm, const __half * xh, int rows, int k, int ncols,
                float * vals, uint32_t * idx, void * scratch, cudaStream_t s, bool tiled) {
    launch_head_topk16_impl<HeadFmt::U4h>(w4, sm, xh, rows, k, ncols, vals, idx, scratch, s, tiled, "u4h_topk16");
}

void k3_topk16(const uint8_t * w3, const uint8_t * kr, const __half * xh, int rows, int k, int ncols,
               float * vals, uint32_t * idx, void * scratch, cudaStream_t s, bool tiled) {
    launch_head_topk16_impl<HeadFmt::K3>(w3, kr, xh, rows, k, ncols, vals, idx, scratch, s, tiled, "k3_topk16");
}

int u4h_topk16_chunks(const uint8_t * w4, const __half2 * sm, const __half * xh, int rows, int k, int ncols,
                      void * scratch, cudaStream_t s, bool tiled) {
    return launch_head_topk16_chunks_impl<HeadFmt::U4h>(w4, sm, xh, rows, k, ncols, scratch, s, tiled, "u4h_topk16_chunks");
}

int k3_topk16_chunks(const uint8_t * w3, const uint8_t * kr, const __half * xh, int rows, int k, int ncols,
                     void * scratch, cudaStream_t s, bool tiled) {
    return launch_head_topk16_chunks_impl<HeadFmt::K3>(w3, kr, xh, rows, k, ncols, scratch, s, tiled, "k3_topk16_chunks");
}

void k6_rescore_argmax(const uint8_t * w6, const uint8_t * kr, bool tiled, const __half * xh,
                       const uint32_t * cand, int k, int ncols, uint32_t * out, cudaStream_t s, int fmt) {
    tqllm::require_bf16("k6_rescore_argmax");
    if (tiled) throw std::invalid_argument("k6_rescore_argmax: tiled head layout is not supported on HIP");
    if ((fmt != 6 && fmt != 7) || !w6 || !kr || !xh || !cand || !out || k <= 0 || (k % 256) != 0 || ncols <= 0)
        throw std::invalid_argument("k6_rescore_argmax: invalid argument");
    if (fmt == 6) k6_rescore_argmax_k<KqFmt::K5><<<unsigned(ncols), 256, 0, s>>>(w6, kr, xh, cand, k, out);
    else k6_rescore_argmax_k<KqFmt::K6><<<unsigned(ncols), 256, 0, s>>>(w6, kr, xh, cand, k, out);
    check_launch("k6_rescore_argmax");
}

void k6_merge_rescore_argmax(const uint8_t * w6, const uint8_t * kr, bool tiled, const __half * xh,
                             const void * scratch, int ncand, int k, int ncols, uint32_t * out,
                             cudaStream_t s, int fmt) {
    tqllm::require_bf16("k6_merge_rescore_argmax");
    if (tiled) throw std::invalid_argument("k6_merge_rescore_argmax: tiled head layout is not supported on HIP");
    if ((fmt != 6 && fmt != 7) || !w6 || !kr || !xh || !scratch || !out ||
        ncand <= 0 || ncand > 16 * kTopkChunks || k <= 0 || (k % 256) != 0 || ncols <= 0 || ncols > 16)
        throw std::invalid_argument("k6_merge_rescore_argmax: invalid argument");
    const auto * cv = static_cast<const float *>(scratch);
    const auto * ci = reinterpret_cast<const uint32_t *>(cv + size_t(ncols) * size_t(ncand));
    if (fmt == 6) k6_merge_rescore_argmax_k<KqFmt::K5><<<unsigned(ncols), 256, 0, s>>>(w6, kr, xh, cv, ci, ncand, k, out);
    else k6_merge_rescore_argmax_k<KqFmt::K6><<<unsigned(ncols), 256, 0, s>>>(w6, kr, xh, cv, ci, ncand, k, out);
    check_launch("k6_merge_rescore_argmax");
}

}  // namespace tqllm_cuda
