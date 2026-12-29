#pragma once
// Shared native AMD ROCm/HIP wave32 helpers and sudot4 (dp4a_s8) kernels for FITQ 2.0 (RDNA3 / RDNA4).
// Reuses src/formats/weight/fitq/fitq_codes.cuh directly for all 16 codecs (zero duplicated codec math,
// zero software mma.sync emulation).
#include "hip_device.cuh"
#include "fitq2.hpp"
#include "fitq_codes.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace tqllm::fitq::hip_detail {

// ROCm's HIPLaunchParams multiplies grid.x * block.x in uint32_t; validate 64-bit work-item and gridDim.y bounds.
inline void v2_check_grid(dim3 grid, unsigned block, const char * what) {
    if (grid.x == 0u || grid.y == 0u || grid.z == 0u || block == 0u)
        throw std::invalid_argument(std::string(what) + ": empty launch grid");
    if (grid.y > unsigned(kMaxGridY) || grid.z > unsigned(kMaxGridY))
        throw std::invalid_argument(std::string(what) + ": launch grid exceeds gridDim.y/z limit");
    if (uint64_t(grid.x) * uint64_t(block) > uint64_t(std::numeric_limits<uint32_t>::max()))
        throw std::invalid_argument(std::string(what) + ": launch grid.x * block.x overflows uint32");
}

__device__ __forceinline__ const uint8_t * in_signs(const FitqSlot & h) {
    return reinterpret_cast<const uint8_t *>(&h + 1);
}

__device__ __forceinline__ const uint8_t * out_signs(const FitqSlot & h) {
    return in_signs(h) + h.sign_bytes + h.row_scale_bytes;
}

__device__ __forceinline__ void v2_apply_sign_nib(float (&v)[4], uint32_t nib) {
    if (nib & 1u) v[0] = -v[0];
    if (nib & 2u) v[1] = -v[1];
    if (nib & 4u) v[2] = -v[2];
    if (nib & 8u) v[3] = -v[3];
}

__device__ __forceinline__ void v2_apply_signs4(float (&v)[4], const uint8_t * __restrict__ signs, int idx0) {
    const uint32_t nib = (uint32_t(__ldg(signs + (idx0 >> 3))) >> (idx0 & 4)) & 0x0Fu;
    v2_apply_sign_nib(v, nib);
}

// Bit-exact wave32 warp-register FWHT-128 (zero shared memory, zero CTA barriers).
__device__ __forceinline__ void fwht_warp_128(float & v0, float & v1, float & v2, float & v3, int lane) {
    float a0 = __fadd_rn(v0, v1), a1 = __fsub_rn(v0, v1);
    float a2 = __fadd_rn(v2, v3), a3 = __fsub_rn(v2, v3);
    v0 = __fadd_rn(a0, a2); v2 = __fsub_rn(a0, a2);
    v1 = __fadd_rn(a1, a3); v3 = __fsub_rn(a1, a3);
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const float p0 = tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, v0, m);
        const float p1 = tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, v1, m);
        const float p2 = tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, v2, m);
        const float p3 = tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, v3, m);
        const bool hi = (lane & m) != 0;
        v0 = hi ? __fsub_rn(p0, v0) : __fadd_rn(v0, p0);
        v1 = hi ? __fsub_rn(p1, v1) : __fadd_rn(v1, p1);
        v2 = hi ? __fsub_rn(p2, v2) : __fadd_rn(v2, p2);
        v3 = hi ? __fsub_rn(p3, v3) : __fadd_rn(v3, p3);
    }
}

__device__ __forceinline__ void quant_store_sum4(float4 f, float inv, uint32_t * q32, int c0, int * sums,
                                                 int group, int lane) {
    const int q0 = __float2int_rn(fminf(127.f, fmaxf(-127.f, __fmul_rn(f.x, inv))));
    const int q1 = __float2int_rn(fminf(127.f, fmaxf(-127.f, __fmul_rn(f.y, inv))));
    const int q2 = __float2int_rn(fminf(127.f, fmaxf(-127.f, __fmul_rn(f.z, inv))));
    const int q3 = __float2int_rn(fminf(127.f, fmaxf(-127.f, __fmul_rn(f.w, inv))));
    q32[c0 >> 2] = (uint32_t(q0 & 255)) | (uint32_t(q1 & 255) << 8) |
                   (uint32_t(q2 & 255) << 16) | (uint32_t(q3 & 255) << 24);
    int sum = q0 + q1 + q2 + q3;
#pragma unroll
    for (int step = 16; step > 0; step >>= 1) sum += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, sum, step);
    if (lane == 0) sums[group] = sum;
}

enum class V2PreAct : uint8_t {
    None = 0,
    ClampedReluSqr = 1,
    ClampedReluSqrF16 = 2,
};

__device__ __forceinline__ float v2_input_float(float v) { return v; }
__device__ __forceinline__ float v2_input_float(__half v) { return __half2float(v); }
__device__ __forceinline__ float v2_input_float(__nv_bfloat16 v) { return __bfloat162float(v); }

template<class T, V2PreAct PreAct = V2PreAct::None>
__device__ __forceinline__ void v2_activate_block128(
    const T * __restrict__ in_row, int b, int nb, const uint8_t * __restrict__ signs,
    A8Act act, int act_row, int lane, float clamp_scale = 0.0f) {
    const int c0 = (b << 7) + (lane << 2);
    const bool in_vec = (reinterpret_cast<uintptr_t>(in_row) & (sizeof(T) == 4 ? 15u : 7u)) == 0u;
    float r[4];
    if (in_vec) {
        if constexpr (std::is_same_v<T, float>) {
            const float4 f = *reinterpret_cast<const float4 *>(in_row + c0);
            r[0] = f.x; r[1] = f.y; r[2] = f.z; r[3] = f.w;
        } else if constexpr (std::is_same_v<T, __half>) {
            const uint2 u = *reinterpret_cast<const uint2 *>(in_row + c0);
            const __half2 h0 = *reinterpret_cast<const __half2 *>(&u.x);
            const __half2 h1 = *reinterpret_cast<const __half2 *>(&u.y);
            r[0] = __low2float(h0); r[1] = __high2float(h0);
            r[2] = __low2float(h1); r[3] = __high2float(h1);
        } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            const uint2 u = *reinterpret_cast<const uint2 *>(in_row + c0);
            r[0] = __uint_as_float(u.x << 16);
            r[1] = __uint_as_float(u.x & 0xFFFF0000u);
            r[2] = __uint_as_float(u.y << 16);
            r[3] = __uint_as_float(u.y & 0xFFFF0000u);
        } else {
            static_assert(std::is_same_v<T, float>, "v2_activate_block128: unsupported input type");
        }
    } else {
        r[0] = v2_input_float(in_row[c0 + 0]); r[1] = v2_input_float(in_row[c0 + 1]);
        r[2] = v2_input_float(in_row[c0 + 2]); r[3] = v2_input_float(in_row[c0 + 3]);
    }
    if constexpr (PreAct != V2PreAct::None) {
        if (__any_sync(tqllm_hip::kWave32Mask, (r[0] > 0.0f) | (r[1] > 0.0f) | (r[2] > 0.0f) | (r[3] > 0.0f))) {
            const uint32_t cs_bits = __float_as_uint(clamp_scale);
            const bool cs_pow2 = ((cs_bits & 0x007FFFFFu) == 0u) &&
                                 (cs_bits >= 0x01000000u) && (cs_bits <= 0x7E800000u);
            const float inv_cs = cs_pow2 ? __uint_as_float(0x7F000000u - cs_bits) : 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float y = 0.0f;
                if (r[i] > 0.0f) {
                    const float c = (clamp_scale > 0.0f)
                        ? (clamp_scale * tanhf(cs_pow2 ? (r[i] * inv_cs) : (r[i] / clamp_scale)))
                        : r[i];
                    y = c * c;
                    if constexpr (PreAct == V2PreAct::ClampedReluSqrF16) {
                        y = __half2float(__float2half(y));
                    }
                }
                r[i] = y;
            }
        } else {
            r[0] = 0.0f; r[1] = 0.0f; r[2] = 0.0f; r[3] = 0.0f;
        }
    }
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(__float2bfloat16_rn(r[i]));
    if (signs) {
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __fmul_rn(v[i], kV2Gain128);
        v2_apply_signs4(v, signs, c0);
        fwht_warp_128(v[0], v[1], v[2], v[3], lane);
    }

    float peak = fmaxf(1e-8f, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        peak = fmaxf(peak, tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, peak, off));
    }
    const size_t meta_idx = size_t(act_row) * size_t(nb) + size_t(b);
    float inv = 0.f;
    if (lane == 0) {
        act.amax[meta_idx] = __fdiv_rn(peak, 127.f);
        inv = __fdiv_rn(127.f, peak);
    }
    inv = tqllm_hip::shfl(tqllm_hip::kWave32Mask, inv, 0);

    auto * q32 = reinterpret_cast<uint32_t *>(act.q + size_t(act_row) * (size_t(nb) << 7));
    int * sums = act.sum + size_t(act_row) * size_t(nb);
    quant_store_sum4(make_float4(v[0], v[1], v[2], v[3]), inv, q32, c0, sums, b, lane);
}

template<bool HasCentre>
__device__ __forceinline__ void v2_fold_block128_pair(
    float & acc_lo, float & acc_hi, int dot_lo, int dot_hi, float centre_shift,
    float step, int qsum) {
    if constexpr (HasCentre) {
        const float ct = __fmul_rn(centre_shift, float(qsum));
        acc_lo = __fadd_rn(acc_lo, __fmul_rn(__fsub_rn(float(dot_lo), ct), step));
        acc_hi = __fadd_rn(acc_hi, __fmul_rn(__fsub_rn(float(dot_hi), ct), step));
    } else {
        acc_lo = __fadd_rn(acc_lo, __fmul_rn(float(dot_lo), step));
        acc_hi = __fadd_rn(acc_hi, __fmul_rn(float(dot_hi), step));
    }
}

__device__ __forceinline__ void v2_finish_block128(
    const FitqSlot & h, float4 acc, float4 sc, bool has_rot_out, float gain, int r0, int lane, float (&v)[4]) {
    v[0] = __fmul_rn(acc.x, __fmul_rn(__fmul_rn(h.unit, sc.x), gain));
    v[1] = __fmul_rn(acc.y, __fmul_rn(__fmul_rn(h.unit, sc.y), gain));
    v[2] = __fmul_rn(acc.z, __fmul_rn(__fmul_rn(h.unit, sc.z), gain));
    v[3] = __fmul_rn(acc.w, __fmul_rn(__fmul_rn(h.unit, sc.w), gain));
    if (has_rot_out) {
        fwht_warp_128(v[0], v[1], v[2], v[3], lane);
        v2_apply_signs4(v, out_signs(h), r0);
    }
}

__device__ __forceinline__ void store_out(void * out, size_t idx, float value, A8OutMode mode) {
    switch (mode) {
        case A8OutMode::F32:         static_cast<float *>(out)[idx] = value; break;
        case A8OutMode::BF16:        static_cast<__nv_bfloat16 *>(out)[idx] = __float2bfloat16_rn(value); break;
        case A8OutMode::BF16AsF32:   static_cast<float *>(out)[idx] = __bfloat162float(__float2bfloat16_rn(value)); break;
        case A8OutMode::F16FromBf16: static_cast<__half *>(out)[idx] = __float2half_rn(__bfloat162float(__float2bfloat16_rn(value))); break;
    }
}

__device__ __forceinline__ uint2 v2_pack_bf16x4(const float (&v)[4]) {
    const __nv_bfloat162 b0 = __halves2bfloat162(__float2bfloat16_rn(v[0]), __float2bfloat16_rn(v[1]));
    const __nv_bfloat162 b1 = __halves2bfloat162(__float2bfloat16_rn(v[2]), __float2bfloat16_rn(v[3]));
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t *>(&b0);
    u.y = *reinterpret_cast<const uint32_t *>(&b1);
    return u;
}

__device__ __forceinline__ void v2_store_vec4(void * values, size_t dst, const float (&v)[4], bool bf16) {
    if (bf16) {
        *reinterpret_cast<uint2 *>(static_cast<__nv_bfloat16 *>(values) + dst) = v2_pack_bf16x4(v);
    } else {
        *reinterpret_cast<float4 *>(static_cast<float *>(values) + dst) = make_float4(v[0], v[1], v[2], v[3]);
    }
}

__device__ __forceinline__ void v2_store_dense_out4(void * out, size_t dst, const float (&v)[4], A8OutMode mode) {
    if (mode == A8OutMode::F32 && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)) {
        *reinterpret_cast<float4 *>(static_cast<float *>(out) + dst) = make_float4(v[0], v[1], v[2], v[3]);
    } else if (mode == A8OutMode::BF16AsF32 && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)) {
        *reinterpret_cast<float4 *>(static_cast<float *>(out) + dst) = make_float4(
            __bfloat162float(__float2bfloat16_rn(v[0])), __bfloat162float(__float2bfloat16_rn(v[1])),
            __bfloat162float(__float2bfloat16_rn(v[2])), __bfloat162float(__float2bfloat16_rn(v[3])));
    } else if (mode == A8OutMode::BF16 && ((reinterpret_cast<uintptr_t>(out) & 7u) == 0u)) {
        *reinterpret_cast<uint2 *>(static_cast<__nv_bfloat16 *>(out) + dst) = v2_pack_bf16x4(v);
    } else if (mode == A8OutMode::F16FromBf16 && ((reinterpret_cast<uintptr_t>(out) & 7u) == 0u)) {
        const __half2 h0 = __halves2half2(__float2half_rn(__bfloat162float(__float2bfloat16_rn(v[0]))),
                                          __float2half_rn(__bfloat162float(__float2bfloat16_rn(v[1]))));
        const __half2 h1 = __halves2half2(__float2half_rn(__bfloat162float(__float2bfloat16_rn(v[2]))),
                                          __float2half_rn(__bfloat162float(__float2bfloat16_rn(v[3]))));
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t *>(&h0);
        u.y = *reinterpret_cast<const uint32_t *>(&h1);
        *reinterpret_cast<uint2 *>(static_cast<__half *>(out) + dst) = u;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) store_out(out, dst + size_t(i), v[i], mode);
    }
}

// 4-lane parallel sum butterfly: across lanes t in {0, 1, 2, 3} of a row, reduces 4 token dot products
// (v0, v1, v2, v3) simultaneously in 3 shuffles so lane t receives sum_{k=0..3} v_t(lane k).
__device__ __forceinline__ int reduce4_4way(int v0, int v1, int v2, int v3, uint32_t t) {
    const int p0 = (t & 1u) ? v0 : v1;
    const int q0 = ((t & 1u) ? v1 : v0) + tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, p0, 1);
    const int p2 = (t & 1u) ? v2 : v3;
    const int q2 = ((t & 1u) ? v3 : v2) + tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, p2, 1);
    const int r = (t & 2u) ? q0 : q2;
    return ((t & 2u) ? q2 : q0) + tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, r, 2);
}

// Shared 32-column x 128-row prefill LDS layout (16.5 KiB static LDS, 0 bank conflicts).
constexpr int kV2PrefillCols = 32;
constexpr int kV2PrefillRows = 128;
constexpr int kV2PrefillSmemStride = kV2PrefillRows + 4;  // 132 floats: 16B-aligned

struct V2PrefillActStage {
    alignas(16) uint32_t q[kV2PrefillCols][36];  // 4,608 B (stride 144 B -> 16B-aligned, 0 bank conflicts)
    alignas(16) float step[kV2PrefillCols];      // 128 B
    alignas(16) int qsum[kV2PrefillCols];        // 128 B
};

union V2PrefillSmem {
    V2PrefillActStage stage;                                         // 4,864 B
    alignas(16) float dots[kV2PrefillCols * kV2PrefillSmemStride];   // 16,896 B
};

struct V2OffsetRowMap {
    int base;
    __device__ __forceinline__ int operator()(int c) const { return base + c; }
};

struct V2ArrayRowMap {
    const int * rows;
    __device__ __forceinline__ int operator()(int c) const { return rows[c]; }
};

template<class RowMap>
__device__ __forceinline__ void v2_stage_prefill32_block(
    const A8Act & act, const uint32_t * __restrict__ x_base, bool q_aligned16,
    int words, int nb, const RowMap & row_map, int count,
    uint32_t warp, uint32_t lane, int b, V2PrefillActStage & st, bool stage_qsum) {
    const uint32_t * x_blk = x_base + size_t(b << 5);
    const int c_vec = int(threadIdx.x) >> 3;
    const int v4 = int(threadIdx.x) & 7;
    if (q_aligned16) {
        if (c_vec < count) {
            *reinterpret_cast<uint4 *>(&st.q[c_vec][v4 << 2]) =
                __ldg(reinterpret_cast<const uint4 *>(x_blk + size_t(row_map(c_vec)) * size_t(words) + (v4 << 2)));
        }
    } else {
        for (int c = int(warp); c < count; c += 8) {
            st.q[c][lane] = __ldg(x_blk + size_t(row_map(c)) * size_t(words) + lane);
        }
    }
    if (int(threadIdx.x) < kV2PrefillCols) {
        const int c = int(threadIdx.x);
        if (c < count) {
            const size_t sidx = size_t(row_map(c)) * size_t(nb) + size_t(b);
            st.step[c] = __ldg(act.amax + sidx);
            if (stage_qsum) st.qsum[c] = __ldg(act.sum + sidx);
        } else {
            st.step[c] = 0.f;
            if (stage_qsum) st.qsum[c] = 0;
        }
    }
    __syncthreads();
}

// Native wave32 sudot4 (dp4a_s8) step over up to 32 staged tokens in LDS, chunked by 4 for wave-uniform early exit.
__device__ __forceinline__ void v2_sudot32_step(
    const V2PrefillActStage & cur, int count, uint32_t t, int s,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    int (&d_lo)[kV2PrefillCols], int (&d_hi)[kV2PrefillCols]) {
    const uint32_t s_off = uint32_t(s << 3) + t;
#pragma unroll
    for (int cg = 0; cg < kV2PrefillCols / 4; ++cg) {
        const int base = cg << 2;
        if (base >= count) break;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int c = base + k;
            if (c < count) {
                const uint32_t x0 = cur.q[c][s_off];
                const uint32_t x1 = cur.q[c][s_off + 4u];
                d_lo[c] = tqllm_hip::dp4a_s8(int(a0), int(x0), d_lo[c]);
                d_lo[c] = tqllm_hip::dp4a_s8(int(a2), int(x1), d_lo[c]);
                d_hi[c] = tqllm_hip::dp4a_s8(int(a1), int(x0), d_hi[c]);
                d_hi[c] = tqllm_hip::dp4a_s8(int(a3), int(x1), d_hi[c]);
            }
        }
    }
}

template<bool HasCentre>
__device__ __forceinline__ void v2_sudot32_fold_block(
    const V2PrefillActStage & cur, int count, uint32_t t, float centre_shift,
    const int (&d_lo)[kV2PrefillCols], const int (&d_hi)[kV2PrefillCols],
    float (&acc_lo)[kV2PrefillCols / 4], float (&acc_hi)[kV2PrefillCols / 4]) {
#pragma unroll
    for (int cg = 0; cg < kV2PrefillCols / 4; ++cg) {
        const int base = cg << 2;
        if (base >= count) break;
        const int s_lo = reduce4_4way(d_lo[base + 0], d_lo[base + 1], d_lo[base + 2], d_lo[base + 3], t);
        const int s_hi = reduce4_4way(d_hi[base + 0], d_hi[base + 1], d_hi[base + 2], d_hi[base + 3], t);
        const int c = base + int(t);
        if (c < count) {
            v2_fold_block128_pair<HasCentre>(acc_lo[cg], acc_hi[cg], s_lo, s_hi, centre_shift,
                                             cur.step[c], HasCentre ? cur.qsum[c] : 0);
        }
    }
}

// Compile-time specialized 32-column x 128-row prefill K-loop using native wave32 sudot4.
template<int Code, class RowMap>
__device__ __forceinline__ void v2_prefill32_loop(
    const Mat & m, const A8Act & act, const RowMap & row_map, int count,
    int rb, uint32_t warp, uint32_t lane, V2PrefillSmem & smem,
    float (&acc_lo)[kV2PrefillCols / 4], float (&acc_hi)[kV2PrefillCols / 4]) {
    constexpr uint32_t tw = uint32_t(fitq_tile_words(Code));
    constexpr float kCentreShift = fitq_v2_gpu_centre_shift(uint8_t(Code));
    constexpr bool kHasCentre = kCentreShift != 0.f;
    constexpr bool kXor = fitq_v2_gpu_xor_sign(uint8_t(Code));
    constexpr uint8_t kBias = fitq_v2_gpu_bias(uint8_t(Code));
    const uint32_t t = lane & 3u;
    const int nb = m.cols >> 7;
    const int words = m.cols >> 2;
    const uint32_t nt = uint32_t(m.rows) >> 4;
    const uint32_t row_tile = uint32_t(rb) >> 4;
    const size_t k_tile_stride = size_t(nt) * tw;
    const uint32_t * w_base = static_cast<const uint32_t *>(m.p);
    const auto * x_base = reinterpret_cast<const uint32_t *>(act.q);
    const bool q_aligned16 = (reinterpret_cast<uintptr_t>(act.q) & 15u) == 0u;
    const WarpTileDecoder<Code> dec(lane);

    for (int b = 0; b < nb; ++b) {
        v2_stage_prefill32_block(act, x_base, q_aligned16, words, nb, row_map, count, warp, lane, b, smem.stage, kHasCentre);
        const uint32_t * tile0 = w_base + (size_t(uint32_t(b) << 3) * nt + row_tile) * tw;
        int d_lo[kV2PrefillCols] = {}, d_hi[kV2PrefillCols] = {};
#pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            uint32_t a0, a1, a2, a3;
            dec.template decode_tile_pair<kXor, kBias>(tile0, tile0 + k_tile_stride, lane, a0, a1, a2, a3);
            tile0 += 2u * k_tile_stride;
            v2_sudot32_step(smem.stage, count, t, s, a0, a1, a2, a3, d_lo, d_hi);
        }
        v2_sudot32_fold_block<kHasCentre>(smem.stage, count, t, kCentreShift, d_lo, d_hi, acc_lo, acc_hi);
        __syncthreads();
    }
}

// Runtime-code 32-column x 128-row prefill K-loop for mixed-code FITQ 2.0 expert banks.
template<class RowMap>
__device__ __forceinline__ void v2_prefill32_loop_rt(
    uint8_t code, const Mat & m, const A8Act & act, const RowMap & row_map, int count,
    int rb, uint32_t warp, uint32_t lane, V2PrefillSmem & smem,
    float (&acc_lo)[kV2PrefillCols / 4], float (&acc_hi)[kV2PrefillCols / 4]) {
    const V2RuntimeTileDecoder dec(code, lane);
    const uint32_t tw = dec.tile_words();
    const float cshift = fitq_v2_gpu_centre_shift(code);
    const bool has_centre = (cshift != 0.f);
    const uint32_t t = lane & 3u;
    const int nb = m.cols >> 7;
    const int words = m.cols >> 2;
    const uint32_t nt = uint32_t(m.rows) >> 4;
    const size_t k_tile_stride = size_t(nt) * tw;
    const uint32_t * tile0 = static_cast<const uint32_t *>(m.p) + (uint32_t(rb) >> 4) * tw;
    const auto * x_base = reinterpret_cast<const uint32_t *>(act.q);
    const bool q_aligned16 = (reinterpret_cast<uintptr_t>(act.q) & 15u) == 0u;

    for (int b = 0; b < nb; ++b) {
        v2_stage_prefill32_block(act, x_base, q_aligned16, words, nb, row_map, count, warp, lane, b, smem.stage, has_centre);
        int d_lo[kV2PrefillCols] = {}, d_hi[kV2PrefillCols] = {};
#pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            uint32_t a0, a1, a2, a3;
            dec.decode_tile_pair(tile0, tile0 + k_tile_stride, lane, a0, a1, a2, a3);
            tile0 += 2u * k_tile_stride;
            v2_sudot32_step(smem.stage, count, t, s, a0, a1, a2, a3, d_lo, d_hi);
        }
        if (has_centre) v2_sudot32_fold_block<true>(smem.stage, count, t, cshift, d_lo, d_hi, acc_lo, acc_hi);
        else v2_sudot32_fold_block<false>(smem.stage, count, t, 0.f, d_lo, d_hi, acc_lo, acc_hi);
        __syncthreads();
    }
}

__device__ __forceinline__ void v2_transpose_acc32_to_smem(
    const float (&acc_lo)[kV2PrefillCols / 4], const float (&acc_hi)[kV2PrefillCols / 4],
    int count, uint32_t warp, uint32_t lane, V2PrefillSmem & smem) {
    const int local_r = int(warp) * 16 + int(lane >> 2);
    const uint32_t t = lane & 3u;
#pragma unroll
    for (int cg = 0; cg < kV2PrefillCols / 4; ++cg) {
        const int c = (cg << 2) + int(t);
        if (c < count) {
            float * dest = smem.dots + c * kV2PrefillSmemStride + local_r;
            dest[0] = acc_lo[cg];
            dest[8] = acc_hi[cg];
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void v2_dense_epilogue32(
    const Mat & m, int token0, int block_row0, int tok_count, uint32_t warp, uint32_t lane,
    const V2PrefillSmem & smem, void * out, A8OutMode mode) {
    const auto & h = *static_cast<const FitqSlot *>(m.meta);
    const bool has_rot_out = h.rot_out_log2 != 0u;
    const float gain = has_rot_out ? kV2Gain128 : 1.f;
    const int r0 = block_row0 + (int(lane) << 2);
    const float4 sc = *reinterpret_cast<const float4 *>(static_cast<const float *>(m.aux) + r0);

    const int c_iters = (tok_count + 7) >> 3;
    for (int it = 0; it < c_iters; ++it) {
        const int c = (it << 3) + int(warp);
        if (c >= tok_count) break;
        const float4 d4 = *reinterpret_cast<const float4 *>(smem.dots + c * kV2PrefillSmemStride + (int(lane) << 2));
        float v[4];
        v2_finish_block128(h, d4, sc, has_rot_out, gain, r0, int(lane), v);
        v2_store_dense_out4(out, size_t(token0 + c) * size_t(m.rows) + size_t(r0), v, mode);
    }
}

// ---- Dense packed-code kernels (instantiated across fitq2_dense_lo_hip.hip & fitq2_dense_hi_hip.hip) ----

// Decode / small-batch Block-128 sudot4 kernel for all 15 packed codes (fq0p5..fq6).
// 128 threads = 1 row-tile (16 rows) x 4 K-warps per CTA; each K-warp walks b = b0 + kp; b < b1; b += 4.
// Bit-identical across tokens 1..8 (exact same per-block fold and warp reduction order for every column).
template<int Code, int MaxTok>
__global__ void __launch_bounds__(128) fitq2_decode_k(
    Mat m, A8Act act, int tokens, float * __restrict__ accum, void * __restrict__ out, A8OutMode mode) {
    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t kp = uint32_t(threadIdx.x) >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;

    const int row0 = int(blockIdx.x * 16u);
    const int token0 = int(blockIdx.y * 8u);
    const int n_tok = min(8, tokens - token0);
    const int nb = m.cols >> 7;
    const int words = m.cols >> 2;
    const bool fused = (accum == nullptr);
    const int splits = fused ? 1 : int(gridDim.z);
    const int split = fused ? 0 : int(blockIdx.z);
    const int b0 = (splits == 1) ? 0 : int((uint32_t(nb) * uint32_t(split)) / uint32_t(splits));
    const int b1 = (splits == 1) ? nb : int((uint32_t(nb) * uint32_t(split + 1)) / uint32_t(splits));

    constexpr uint32_t tw = uint32_t(fitq_tile_words(Code));
    constexpr float kCentreShift = fitq_v2_gpu_centre_shift(uint8_t(Code));
    constexpr bool kHasCentre = kCentreShift != 0.f;
    constexpr bool kXor = fitq_v2_gpu_xor_sign(uint8_t(Code));
    constexpr uint8_t kBias = fitq_v2_gpu_bias(uint8_t(Code));

    const uint32_t nt = uint32_t(m.rows) >> 4;
    const uint32_t row_tile = uint32_t(row0) >> 4;
    const size_t k_tile_stride = size_t(nt) * tw;
    const uint32_t * w_base = static_cast<const uint32_t *>(m.p);
    const auto * x_base = reinterpret_cast<const uint32_t *>(act.q) + size_t(token0) * size_t(words) + t;
    const WarpTileDecoder<Code> dec(lane);

    float acc_lo[MaxTok] = {}, acc_hi[MaxTok] = {};
    for (int b = b0 + int(kp); b < b1; b += 4) {
        int d_lo[MaxTok] = {}, d_hi[MaxTok] = {};
        const uint32_t * tile0 = w_base + (size_t(uint32_t(b) << 3) * nt + row_tile) * tw;
        const size_t xb_off = size_t(b << 5);
#pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            uint32_t a0, a1, a2, a3;
            dec.template decode_tile_pair<kXor, kBias>(tile0, tile0 + k_tile_stride, lane, a0, a1, a2, a3);
            tile0 += 2u * k_tile_stride;
            const size_t s_off = xb_off + size_t(s << 3);
#pragma unroll
            for (int c = 0; c < MaxTok; ++c) {
                if (MaxTok == 1 || c < n_tok) {
                    const uint32_t * xr = x_base + size_t(c) * size_t(words) + s_off;
                    const uint32_t x0 = __ldg(xr);
                    const uint32_t x1 = __ldg(xr + 4u);
                    d_lo[c] = tqllm_hip::dp4a_s8(int(a0), int(x0), d_lo[c]);
                    d_lo[c] = tqllm_hip::dp4a_s8(int(a2), int(x1), d_lo[c]);
                    d_hi[c] = tqllm_hip::dp4a_s8(int(a1), int(x0), d_hi[c]);
                    d_hi[c] = tqllm_hip::dp4a_s8(int(a3), int(x1), d_hi[c]);
                }
            }
        }
#pragma unroll
        for (int c = 0; c < MaxTok; ++c) {
            if (MaxTok == 1 || c < n_tok) {
                d_lo[c] += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, d_lo[c], 1);
                d_lo[c] += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, d_lo[c], 2);
                d_hi[c] += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, d_hi[c], 1);
                d_hi[c] += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, d_hi[c], 2);
                if (t == 0u) {
                    const size_t idx = size_t(token0 + c) * size_t(nb) + size_t(b);
                    v2_fold_block128_pair<kHasCentre>(acc_lo[c], acc_hi[c], d_lo[c], d_hi[c], kCentreShift,
                                                     __ldg(act.amax + idx), kHasCentre ? __ldg(act.sum + idx) : 0);
                }
            }
        }
    }

    __shared__ float red[4][MaxTok][16];
    if (t == 0u) {
#pragma unroll
        for (int c = 0; c < MaxTok; ++c) {
            if (MaxTok == 1 || c < n_tok) {
                red[kp][c][g] = acc_lo[c];
                red[kp][c][g + 8u] = acc_hi[c];
            }
        }
    }
    __syncthreads();

    const int tid = int(threadIdx.x);
    if (tid < MaxTok * 16) {
        const int c = tid >> 4;
        const int lr = tid & 15;
        if (MaxTok == 1 || c < n_tok) {
            float sum = __fadd_rn(__fadd_rn(__fadd_rn(red[0][c][lr], red[1][c][lr]), red[2][c][lr]), red[3][c][lr]);
            const int r = row0 + lr;
            if (fused) {
                const auto & h = *static_cast<const FitqSlot *>(m.meta);
                const float sc = __fmul_rn(h.unit, __ldg(static_cast<const float *>(m.aux) + r));
                store_out(out, size_t(token0 + c) * size_t(m.rows) + size_t(r), __fmul_rn(sum, sc), mode);
            } else {
                auto * dst = accum + size_t(split) * size_t(tokens) * size_t(m.rows);
                dst[size_t(token0 + c) * size_t(m.rows) + size_t(r)] = sum;
            }
        }
    }
}

template<int Code>
__global__ void __launch_bounds__(256) fitq2_prefill32_fused_k(
    Mat m, A8Act act, int tokens, void * __restrict__ out, A8OutMode mode) {
    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const int token0 = int(blockIdx.x) * kV2PrefillCols;
    const int block_row0 = int(blockIdx.y) * kV2PrefillRows;
    const int tok_count = min(kV2PrefillCols, tokens - token0);

    __shared__ V2PrefillSmem smem;
    float acc_lo[kV2PrefillCols / 4] = {}, acc_hi[kV2PrefillCols / 4] = {};
    v2_prefill32_loop<Code>(m, act, V2OffsetRowMap{token0}, tok_count,
                            block_row0 + int(warp) * 16, warp, lane, smem, acc_lo, acc_hi);
    v2_transpose_acc32_to_smem(acc_lo, acc_hi, tok_count, warp, lane, smem);
    v2_dense_epilogue32(m, token0, block_row0, tok_count, warp, lane, smem, out, mode);
}

template<int Code>
void launch_v2_decode_code(const Mat & m, A8Act act, int tokens, dim3 grid, float * accum,
                           void * out, A8OutMode mode, cudaStream_t s) {
    v2_check_grid(grid, 128u, "FITQ2 decode");
    if (tokens == 1) {
        fitq2_decode_k<Code, 1><<<grid, 128, 0, s>>>(m, act, tokens, accum, out, mode);
    } else if (tokens <= 4) {
        fitq2_decode_k<Code, 4><<<grid, 128, 0, s>>>(m, act, tokens, accum, out, mode);
    } else {
        fitq2_decode_k<Code, 8><<<grid, 128, 0, s>>>(m, act, tokens, accum, out, mode);
    }
}

template<int Code>
void launch_v2_dense_hip(const Mat & m, A8Act act, int tokens, int tile, int splits, float * accum,
                         void * out, A8OutMode mode, cudaStream_t s) {
    if (tokens <= 0) return;
    if (m.rows <= 0 || (m.rows & 127) != 0 || m.cols <= 0 || (m.cols & 127) != 0)
        throw std::invalid_argument("FITQ2 hip: rows and cols must be positive multiples of 128");
    if (splits <= 0) throw std::invalid_argument("FITQ2 hip: splits must be positive");
    require_v2_s8("FITQ2 hip");
    if (tile == 8) {
        const unsigned gy = unsigned((uint64_t(tokens) + 7u) / 8u);
        const dim3 grid(unsigned(m.rows >> 4), gy, unsigned(splits));
        if (splits == 1 && (m.layout >> 8) == 0u && !accum) {
            if (!out || !m.meta || !m.aux) throw std::invalid_argument("FITQ2 decode: fused out/meta/aux must be non-null");
            launch_v2_decode_code<Code>(m, act, tokens, grid, nullptr, out, mode, s);
        } else {
            if (!accum) throw std::invalid_argument("FITQ2 decode: accum must be non-null");
            launch_v2_decode_code<Code>(m, act, tokens, grid, accum, nullptr, mode, s);
        }
    } else if (tile == 32 && splits == 1) {
        if (!out || !m.meta || !m.aux) throw std::invalid_argument("FITQ2 prefill: out/meta/aux must be non-null");
        const dim3 grid(unsigned((uint64_t(tokens) + 31u) / 32u), unsigned(m.rows >> 7), 1u);
        v2_check_grid(grid, 256u, "FITQ2 prefill");
        fitq2_prefill32_fused_k<Code><<<grid, 256, 0, s>>>(m, act, tokens, out, mode);
    } else {
        throw std::invalid_argument("FITQ2 hip: unsupported tile/splits combination");
    }
    tqllm_hip::check_launch("FITQ2 dense");
}

}  // namespace tqllm::fitq::hip_detail
