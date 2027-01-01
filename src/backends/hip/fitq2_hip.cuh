#pragma once
// Shared native AMD ROCm/HIP wave32 helpers, sudot4 decode, and WMMA INT8 prefill kernels for FITQ 2.0
// (RDNA3 / RDNA4). Reuses src/formats/weight/fitq/fitq_codes.cuh directly for all 16 codecs (zero duplicated
// codec math, zero software mma.sync emulation).
#include "hip_device.cuh"
#include "hip_wmma.cuh"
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

// Shared 64-column x 128-row WMMA INT8 prefill LDS union (16.5 KiB for V2PrefillSmem; grouped experts add
// 512 B for tile assignment/input maps = 17.0 KiB total). Padding to 34 uint32s/token (136 B) and
// 10 uint32s/weight-row (40 B) keeps all rows 8-byte aligned with 0% LDS bank conflicts on wave32 WMMA loads.
constexpr int kV2PrefillCols = 64;
constexpr int kV2PrefillColGroups = kV2PrefillCols / 16;   // 4 x 16-col WMMA tiles
constexpr int kV2PrefillRows = 128;
constexpr int kV2PrefillSmemStride = kV2PrefillRows + 4;   // 132 floats: 16B-aligned
constexpr int kV2WmmaActStride = 34;                       // 32 uint32s + 2 pad (8B aligned, 0% bank conflicts)
constexpr int kV2WmmaWStride = 10;                         // 8 uint32s + 2 pad (8B aligned, 0% bank conflicts)

struct V2PrefillWmmaStage {
    alignas(16) uint32_t x[kV2PrefillCols][kV2WmmaActStride];
    alignas(16) uint32_t w[8][16][kV2WmmaWStride];  // warp-private 16x32 int8 tile (no cross-warp barrier)
    alignas(16) float step[kV2PrefillCols];
    alignas(16) int qsum[kV2PrefillCols];
};

union V2PrefillSmem {
    V2PrefillWmmaStage stage;
    // Epilogue transpose buffer processes 32 columns per pass (16,896 B = 16.5 KiB).
    alignas(16) float dots[32 * kV2PrefillSmemStride];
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
__device__ __forceinline__ void v2_stage_prefill_block(
    const A8Act & act, const uint32_t * __restrict__ x_base, bool q_aligned16,
    int words, int nb, const RowMap & row_map, int count,
    int b, V2PrefillWmmaStage & st, bool stage_qsum) {
    const uint32_t * x_blk = x_base + size_t(b << 5);
    const int active_cols = (count + 15) & ~15;
    const int c_vec = int(threadIdx.x) >> 2;
    const int seg = int(threadIdx.x) & 3;
    const int w_off = seg << 3;
    if (c_vec < count) {
        const uint32_t * src = x_blk + size_t(row_map(c_vec)) * size_t(words) + w_off;
        if (q_aligned16) {
            const uint4 v0 = __ldg(reinterpret_cast<const uint4 *>(src));
            const uint4 v1 = __ldg(reinterpret_cast<const uint4 *>(src + 4));
            *reinterpret_cast<uint2 *>(&st.x[c_vec][w_off + 0]) = make_uint2(v0.x, v0.y);
            *reinterpret_cast<uint2 *>(&st.x[c_vec][w_off + 2]) = make_uint2(v0.z, v0.w);
            *reinterpret_cast<uint2 *>(&st.x[c_vec][w_off + 4]) = make_uint2(v1.x, v1.y);
            *reinterpret_cast<uint2 *>(&st.x[c_vec][w_off + 6]) = make_uint2(v1.z, v1.w);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) st.x[c_vec][w_off + i] = __ldg(src + i);
        }
    } else if (c_vec < active_cols) {
        *reinterpret_cast<uint2 *>(&st.x[c_vec][w_off + 0]) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2 *>(&st.x[c_vec][w_off + 2]) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2 *>(&st.x[c_vec][w_off + 4]) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2 *>(&st.x[c_vec][w_off + 6]) = make_uint2(0u, 0u);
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

// Unified compile-time (FixedCode >= 0) vs runtime (FixedCode < 0) tile decoder adapter for FITQ 2.0 kernels.
template<int FixedCode>
struct V2TileDecoder {
    static constexpr uint32_t kTw = uint32_t(fitq_tile_words(FixedCode));
    static constexpr float kCentreShift = fitq_v2_gpu_centre_shift(uint8_t(FixedCode));
    static constexpr bool kHasCentre = kCentreShift != 0.f;
    static constexpr bool kXor = fitq_v2_gpu_xor_sign(uint8_t(FixedCode));
    static constexpr uint8_t kBias = fitq_v2_gpu_bias(uint8_t(FixedCode));

    WarpTileDecoder<FixedCode> dec;

    __device__ __forceinline__ V2TileDecoder(uint8_t /*rt_code*/, uint32_t lane) : dec(lane) {}
    __device__ __forceinline__ constexpr uint32_t tile_words() const { return kTw; }
    __device__ __forceinline__ constexpr bool has_centre() const { return kHasCentre; }
    __device__ __forceinline__ void decode_pair(
        const uint32_t * t0, const uint32_t * t1, uint32_t lane,
        uint32_t & a0, uint32_t & a1, uint32_t & a2, uint32_t & a3) const {
        dec.template decode_tile_pair<kXor, kBias>(t0, t1, lane, a0, a1, a2, a3);
    }
    __device__ __forceinline__ void fold_pair(
        float & acc_lo, float & acc_hi, int d_lo, int d_hi, const A8Act & act, size_t idx) const {
        v2_fold_block128_pair<kHasCentre>(
            acc_lo, acc_hi, d_lo, d_hi, kCentreShift, __ldg(act.amax + idx), kHasCentre ? __ldg(act.sum + idx) : 0);
    }
    __device__ __forceinline__ void fold_wmma(
        const V2PrefillWmmaStage & st, int count, uint32_t lane,
        const tqllm_hip::wmma::I32Acc (&d)[kV2PrefillColGroups],
        float (&acc)[kV2PrefillColGroups][tqllm_hip::wmma::kAccRegs]) const;
};

template<>
struct V2TileDecoder<-1> {
    V2RuntimeTileDecoder dec;
    float cshift;

    __device__ __forceinline__ V2TileDecoder(uint8_t rt_code, uint32_t lane)
        : dec(rt_code, lane), cshift(fitq_v2_gpu_centre_shift(rt_code)) {}
    __device__ __forceinline__ uint32_t tile_words() const { return dec.tile_words(); }
    __device__ __forceinline__ bool has_centre() const { return cshift != 0.f; }
    __device__ __forceinline__ void decode_pair(
        const uint32_t * t0, const uint32_t * t1, uint32_t lane,
        uint32_t & a0, uint32_t & a1, uint32_t & a2, uint32_t & a3) const {
        dec.decode_tile_pair(t0, t1, lane, a0, a1, a2, a3);
    }
    __device__ __forceinline__ void fold_pair(
        float & acc_lo, float & acc_hi, int d_lo, int d_hi, const A8Act & act, size_t idx) const {
        if (cshift != 0.f) {
            v2_fold_block128_pair<true>(acc_lo, acc_hi, d_lo, d_hi, cshift, __ldg(act.amax + idx), __ldg(act.sum + idx));
        } else {
            v2_fold_block128_pair<false>(acc_lo, acc_hi, d_lo, d_hi, 0.f, __ldg(act.amax + idx), 0);
        }
    }
    __device__ __forceinline__ void fold_wmma(
        const V2PrefillWmmaStage & st, int count, uint32_t lane,
        const tqllm_hip::wmma::I32Acc (&d)[kV2PrefillColGroups],
        float (&acc)[kV2PrefillColGroups][tqllm_hip::wmma::kAccRegs]) const;
};

// Single source of truth for hot routed-expert codes specialized at compile time.
constexpr uint8_t kV2HotCodes[5] = {
    kFitqCodeFq3p5,
    kFitqCodeFq3,
    kFitqCodeFq2p5,
    kFitqCodeFq4,
    kFitqCodeFq2,
};

template<class Fn>
__host__ __device__ __forceinline__ bool v2_dispatch_hot_code(uint8_t code, Fn && fn) {
    static_assert(sizeof(kV2HotCodes) == 5u);
    switch (code) {
        case kFitqCodeFq3p5: fn.template operator()<kFitqCodeFq3p5>(); return true;
        case kFitqCodeFq3:   fn.template operator()<kFitqCodeFq3>();   return true;
        case kFitqCodeFq2p5: fn.template operator()<kFitqCodeFq2p5>(); return true;
        case kFitqCodeFq4:   fn.template operator()<kFitqCodeFq4>();   return true;
        case kFitqCodeFq2:   fn.template operator()<kFitqCodeFq2>();   return true;
        default: return false;
    }
}

// One 32-element K-step (2 x 16x16x16 INT8 WMMAs per active 16-column group) over warp-private st.w[warp] and st.x.
// Enforces wavefront-local LDS ordering before reading st.w[warp] and before the next step overwrites it.
__device__ __forceinline__ void v2_wmma_step(
    const V2PrefillWmmaStage & st, int count, uint32_t warp, uint32_t lane, int s,
    tqllm_hip::wmma::I32Acc (&d)[kV2PrefillColGroups]) {
    namespace wmma = tqllm_hip::wmma;
    wmma::wave_lds_barrier();
    const int r = wmma::out_b_idx(lane);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const wmma::I8Frag fa = wmma::load_i8_frag_seg4(&st.w[warp][r][half << 2], lane);
        const int x_col = (s << 3) + (half << 2);
#pragma unroll
        for (int cg = 0; cg < kV2PrefillColGroups; ++cg) {
            if (cg * 16 >= count) break;
            const wmma::I8Frag fb = wmma::load_i8_frag_seg4(&st.x[cg * 16 + r][x_col], lane);
            d[cg] = wmma::mma_i8(fa, fb, d[cg]);
        }
    }
    if (s < 3) wmma::wave_lds_barrier();
}

template<bool HasCentre>
__device__ __forceinline__ void v2_wmma_fold_block(
    const V2PrefillWmmaStage & st, int count, uint32_t lane, float centre_shift,
    const tqllm_hip::wmma::I32Acc (&d)[kV2PrefillColGroups],
    float (&acc)[kV2PrefillColGroups][tqllm_hip::wmma::kAccRegs]) {
    namespace wmma = tqllm_hip::wmma;
    const int b_idx = wmma::out_b_idx(lane);
#pragma unroll
    for (int cg = 0; cg < kV2PrefillColGroups; ++cg) {
        if (cg * 16 >= count) break;
        const int c = cg * 16 + b_idx;
        if (c < count) {
            const float step = st.step[c];
            const float ct = HasCentre ? __fmul_rn(centre_shift, float(st.qsum[c])) : 0.f;
#pragma unroll
            for (int i = 0; i < wmma::kAccRegs; ++i) {
                const float dot = HasCentre ? __fsub_rn(float(d[cg][i]), ct) : float(d[cg][i]);
                acc[cg][i] = __fadd_rn(acc[cg][i], __fmul_rn(dot, step));
            }
        }
    }
}

template<int FixedCode>
__device__ __forceinline__ void V2TileDecoder<FixedCode>::fold_wmma(
    const V2PrefillWmmaStage & st, int count, uint32_t lane,
    const tqllm_hip::wmma::I32Acc (&d)[kV2PrefillColGroups],
    float (&acc)[kV2PrefillColGroups][tqllm_hip::wmma::kAccRegs]) const {
    v2_wmma_fold_block<kHasCentre>(st, count, lane, kCentreShift, d, acc);
}

__device__ __forceinline__ void V2TileDecoder<-1>::fold_wmma(
    const V2PrefillWmmaStage & st, int count, uint32_t lane,
    const tqllm_hip::wmma::I32Acc (&d)[kV2PrefillColGroups],
    float (&acc)[kV2PrefillColGroups][tqllm_hip::wmma::kAccRegs]) const {
    if (cshift != 0.f) v2_wmma_fold_block<true>(st, count, lane, cshift, d, acc);
    else v2_wmma_fold_block<false>(st, count, lane, 0.f, d, acc);
}

// 64-column x 128-row prefill K-loop using native wave32 INT8 WMMA.
// FixedCode >= 0 specializes WarpTileDecoder<FixedCode> at compile time; FixedCode < 0 uses V2RuntimeTileDecoder.
template<int FixedCode, class RowMap>
__device__ __forceinline__ void v2_prefill_loop(
    uint8_t rt_code, const Mat & m, const A8Act & act, const RowMap & row_map, int count,
    int rb, uint32_t warp, uint32_t lane, V2PrefillSmem & smem,
    float (&acc)[kV2PrefillColGroups][tqllm_hip::wmma::kAccRegs]) {
    namespace wmma = tqllm_hip::wmma;
    const V2TileDecoder<FixedCode> dec(rt_code, lane);
    const uint32_t tw = dec.tile_words();
    const bool has_centre = dec.has_centre();
    const uint32_t g = lane >> 2, t = lane & 3u;
    const int nb = m.cols >> 7;
    const int words = m.cols >> 2;
    const uint32_t nt = uint32_t(m.rows) >> 4;
    const size_t k_tile_stride = size_t(nt) * tw;
    const uint32_t * tile0 = static_cast<const uint32_t *>(m.p) + (uint32_t(rb) >> 4) * tw;
    const auto * x_base = reinterpret_cast<const uint32_t *>(act.q);
    const bool q_aligned16 = (reinterpret_cast<uintptr_t>(act.q) & 15u) == 0u;

    for (int b = 0; b < nb; ++b) {
        v2_stage_prefill_block(act, x_base, q_aligned16, words, nb, row_map, count, b, smem.stage, has_centre);
        wmma::I32Acc d[kV2PrefillColGroups];
#pragma unroll
        for (int cg = 0; cg < kV2PrefillColGroups; ++cg) d[cg] = wmma::zero_i32();
#pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            uint32_t a0, a1, a2, a3;
            dec.decode_pair(tile0, tile0 + k_tile_stride, lane, a0, a1, a2, a3);
            tile0 += 2u * k_tile_stride;
            smem.stage.w[warp][g][t] = a0;
            smem.stage.w[warp][g + 8u][t] = a1;
            smem.stage.w[warp][g][4u + t] = a2;
            smem.stage.w[warp][g + 8u][4u + t] = a3;
            v2_wmma_step(smem.stage, count, warp, lane, s, d);
        }
        dec.fold_wmma(smem.stage, count, lane, d, acc);
        __syncthreads();
    }
}

// Transpose one 32-column pass (2 WMMA column groups: cg = pass*2 + {0, 1}) into smem.dots[32][132].
__device__ __forceinline__ void v2_transpose_wmma_acc_to_smem(
    const float (&acc)[kV2PrefillColGroups][tqllm_hip::wmma::kAccRegs],
    int pass, int pass_cnt, uint32_t warp, uint32_t lane, V2PrefillSmem & smem) {
    namespace wmma = tqllm_hip::wmma;
    const int b_idx = wmma::out_b_idx(lane);
    const int warp_r0 = int(warp) * 16;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int cg = pass * 2 + j;
        const int local_c = j * 16 + b_idx;
        if (local_c < pass_cnt) {
            float * dst = smem.dots + local_c * kV2PrefillSmemStride + warp_r0;
#pragma unroll
            for (int i = 0; i < wmma::kAccRegs; ++i) {
                dst[wmma::out_a_idx(lane, i)] = acc[cg][i];
            }
        }
    }
    __syncthreads();
}

// Shared 2-pass 32-column WMMA epilogue (transpose -> optional output FWHT-128 + signs -> store4).
template<class OutRowMap, class StoreFn>
__device__ __forceinline__ void v2_prefill_epilogue(
    const FitqSlot & h, const float * sc_base, int block_row0, int count, uint32_t warp, uint32_t lane,
    const float (&acc)[kV2PrefillColGroups][tqllm_hip::wmma::kAccRegs],
    V2PrefillSmem & smem, const OutRowMap & out_row_map, StoreFn && store4) {
    const bool has_rot_out = h.rot_out_log2 != 0u;
    const float gain = has_rot_out ? kV2Gain128 : 1.f;
    const int r0 = block_row0 + (int(lane) << 2);
    const float4 sc = *reinterpret_cast<const float4 *>(sc_base + r0);

#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int c_off = pass * 32;
        if (c_off >= count) break;
        const int pass_cnt = min(32, count - c_off);
        v2_transpose_wmma_acc_to_smem(acc, pass, pass_cnt, warp, lane, smem);
        const int c_iters = (pass_cnt + 7) >> 3;
        for (int it = 0; it < c_iters; ++it) {
            const int c = (it << 3) + int(warp);
            if (c >= pass_cnt) break;
            const float4 d4 = *reinterpret_cast<const float4 *>(smem.dots + c * kV2PrefillSmemStride + (int(lane) << 2));
            float v[4];
            v2_finish_block128(h, d4, sc, has_rot_out, gain, r0, int(lane), v);
            store4(out_row_map(c_off + c), r0, v);
        }
        if (pass == 0 && count > 32) __syncthreads();
    }
}

__device__ __forceinline__ void v2_dense_epilogue(
    const Mat & m, int token0, int block_row0, int tok_count, uint32_t warp, uint32_t lane,
    const float (&acc)[kV2PrefillColGroups][tqllm_hip::wmma::kAccRegs],
    V2PrefillSmem & smem, void * out, A8OutMode mode) {
    const auto & h = *static_cast<const FitqSlot *>(m.meta);
    v2_prefill_epilogue(
        h, static_cast<const float *>(m.aux), block_row0, tok_count, warp, lane, acc, smem,
        V2OffsetRowMap{token0},
        [&](int tok, int r0, const float (&v)[4]) {
            v2_store_dense_out4(out, size_t(tok) * size_t(m.rows) + size_t(r0), v, mode);
        });
}

// ---- Shared warp-private permuted LDS activation staging & sudot4 micro-helpers ----
// Permutes lane = (s << 3) | (half << 2) | t -> (s << 3) | (t << 1) | half (bijection on 0..31) so each
// (8*s + t, 8*s + t + 4) word pair becomes contiguous and 8B-aligned for a single ds_load_b64 without UB.
struct alignas(16) V2WarpSxBlock {
    uint32_t w[32];
    __device__ __forceinline__ static constexpr uint32_t write_idx(uint32_t lane) noexcept {
        return (lane & 24u) | ((lane & 3u) << 1) | ((lane >> 2) & 1u);
    }
    __device__ __forceinline__ uint2 load_pair(uint32_t s_off) const {
        uint2 v;
        __builtin_memcpy(&v, __builtin_assume_aligned(&w[s_off], 8), sizeof(v));
        return v;
    }
};

__device__ __forceinline__ void v2_dp4a_pair(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t x0, uint32_t x1, int & d_lo, int & d_hi) {
    d_lo = tqllm_hip::dp4a_s8(int(a0), int(x0), d_lo);
    d_lo = tqllm_hip::dp4a_s8(int(a2), int(x1), d_lo);
    d_hi = tqllm_hip::dp4a_s8(int(a1), int(x0), d_hi);
    d_hi = tqllm_hip::dp4a_s8(int(a3), int(x1), d_hi);
}

__device__ __forceinline__ void v2_reduce4_pair(int & d_lo, int & d_hi) {
    d_lo += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, d_lo, 1);
    d_lo += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, d_lo, 2);
    d_hi += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, d_hi, 1);
    d_hi += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, d_hi, 2);
}

// ---- Dense packed-code kernels (instantiated across fitq2_dense_lo_hip.hip & fitq2_dense_hi_hip.hip) ----

// Shared K-warp reduction and output epilogue for fitq2_decode_k and fitq2_decode_wmma_k.
// Preserves exact left-associative ((r0+r1)+r2)+r3 order and uses accum indexing directly to avoid flat stores.
template<int KW, int MaxTok, int RowStride>
__device__ __forceinline__ void v2_decode_reduce_store(
    const float (&red)[4 / KW][KW][MaxTok][RowStride], const V2DenseSlices & slices,
    int grp, uint32_t rt_local, uint32_t kp, uint32_t lane,
    int row0, int rows, int token0, int tokens, int n_tok,
    bool fused, int split, float * __restrict__ accum, void * __restrict__ out, A8OutMode mode) {
    const int local_tid = int(kp * 32u + lane);
    const int active_elems = (MaxTok == 1) ? 16 : (n_tok * 16);
    if (local_tid >= active_elems) return;
    const int lr = local_tid & 15;
    const int r = row0 + lr;
    const int groups = slices.groups;
    float sc = 0.f;
    size_t dst_base = 0u;
    if (fused) {
        const auto & h = *static_cast<const FitqSlot *>(slices.meta.ptr[grp]);
        sc = __fmul_rn(h.unit, __ldg(static_cast<const float *>(slices.aux.ptr[grp]) + r));
    } else {
        dst_base = (size_t(split) * size_t(groups) + size_t(grp)) * size_t(tokens) * size_t(rows);
    }
#pragma unroll
    for (int tid = local_tid; tid < MaxTok * 16; tid += KW * 32) {
        const int c = tid >> 4;
        if (MaxTok == 1 || c < n_tok) {
            float sum = __fadd_rn(red[rt_local][0][c][lr], red[rt_local][1][c][lr]);
            if constexpr (KW == 4) {
                sum = __fadd_rn(__fadd_rn(sum, red[rt_local][2][c][lr]), red[rt_local][3][c][lr]);
            }
            if (fused) {
                store_out(out, (size_t(token0 + c) * size_t(groups) + size_t(grp)) * size_t(rows) + size_t(r),
                          __fmul_rn(sum, sc), mode);
            } else {
                accum[dst_base + size_t(token0 + c) * size_t(rows) + size_t(r)] = sum;
            }
        }
    }
}

// Decode / small-batch Block-128 sudot4 kernel for all 15 packed codes (fq0p5..fq6).
// 128 threads = (4 / KW) row-tiles (16 rows each) x KW K-warps per CTA (KW in {2, 4});
// each K-warp walks b = b0 + kp; b < b1; b += KW. Short-K splits (nb <= 10 * splits) use KW=2 (2 row-tiles/CTA)
// to reduce K-warp imbalance and halve LDS reduction overhead; longer splits use KW=4 (1 row-tile/CTA).
// Bit-identical across tokens 1..8 (KW depends only on cols and splits, never on tokens).
template<int Code, int MaxTok, int KW>
__global__ void __launch_bounds__(128) fitq2_decode_k(
    V2DenseSlices slices, int rows, int cols, A8Act act, int tokens,
    float * __restrict__ accum, void * __restrict__ out, A8OutMode mode) {
    static_assert(KW == 2 || KW == 4, "fitq2_decode_k: KW must be 2 or 4");
    constexpr int RT = 4 / KW;
    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t wid = uint32_t(threadIdx.x) >> 5;
    const uint32_t rt_local = wid / uint32_t(KW);
    const uint32_t kp = wid % uint32_t(KW);
    const uint32_t g = lane >> 2, t = lane & 3u;

    const int groups = slices.groups;
    const int grp = (groups > 1) ? int(blockIdx.y) : 0;
    const uint32_t row_tile = blockIdx.x * uint32_t(RT) + rt_local;
    const int row0 = int(row_tile << 4);
    const int token0 = (groups > 1) ? 0 : int(blockIdx.y * 8u);
    const int n_tok = min(MaxTok, tokens - token0);
    const int act_base = (groups > 1) ? (grp * tokens) : token0;
    const int nb = cols >> 7;
    const int words = cols >> 2;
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

    const uint32_t nt = uint32_t(rows) >> 4;
    const size_t k_tile_stride = size_t(nt) * tw;
    const uint32_t * w_base = static_cast<const uint32_t *>(slices.p.ptr[grp]);
    const auto * x_tok0 = reinterpret_cast<const uint32_t *>(act.q) + size_t(act_base) * size_t(words);
    const WarpTileDecoder<Code> dec(lane);

    __shared__ float red[RT][KW][MaxTok][16];
    if constexpr (MaxTok == 1) {
        const uint32_t * x_base = x_tok0 + t;
        float acc_lo = 0.f, acc_hi = 0.f;
        for (int b = b0 + int(kp); b < b1; b += KW) {
            int d_lo = 0, d_hi = 0;
            const uint32_t * tile0 = w_base + (size_t(uint32_t(b) << 3) * nt + row_tile) * tw;
            const size_t xb_off = size_t(b << 5);
#pragma unroll 1
            for (int s = 0; s < 4; ++s) {
                uint32_t a0, a1, a2, a3;
                dec.template decode_tile_pair<kXor, kBias>(tile0, tile0 + k_tile_stride, lane, a0, a1, a2, a3);
                tile0 += 2u * k_tile_stride;
                const uint32_t * xr = x_base + xb_off + size_t(s << 3);
                v2_dp4a_pair(a0, a1, a2, a3, __ldg(xr), __ldg(xr + 4u), d_lo, d_hi);
            }
            v2_reduce4_pair(d_lo, d_hi);
            if (t == 0u) {
                const size_t idx = size_t(act_base) * size_t(nb) + size_t(b);
                v2_fold_block128_pair<kHasCentre>(acc_lo, acc_hi, d_lo, d_hi, kCentreShift,
                                                 __ldg(act.amax + idx), kHasCentre ? __ldg(act.sum + idx) : 0);
            }
        }
        if (t == 0u) {
            red[rt_local][kp][0][g] = acc_lo;
            red[rt_local][kp][0][g + 8u] = acc_hi;
        }
    } else {
        // Multi-token path: burst-load each token's 128B block once per Block-128 into warp-private
        // permuted LDS (8x fewer VMEM activation load instructions, paired ds_load_b64, zero CTA barriers).
        __shared__ V2WarpSxBlock sx[4][MaxTok];
        const uint32_t * x_base = x_tok0 + lane;
        const uint32_t sx_wr = V2WarpSxBlock::write_idx(lane);
        float acc_lo[MaxTok] = {}, acc_hi[MaxTok] = {};
        for (int b = b0 + int(kp); b < b1; b += KW) {
            const uint32_t * xb = x_base + size_t(b << 5);
            uint32_t xv[MaxTok];
#pragma unroll
            for (int c = 0; c < MaxTok; ++c) {
                if (c >= n_tok) break;
                xv[c] = __ldg(xb + size_t(c) * size_t(words));
            }
#pragma unroll
            for (int c = 0; c < MaxTok; ++c) {
                if (c >= n_tok) break;
                sx[wid][c].w[sx_wr] = xv[c];
            }
            tqllm_hip::wmma::wave_lds_barrier();

            int d_lo[MaxTok] = {}, d_hi[MaxTok] = {};
            const uint32_t * tile0 = w_base + (size_t(uint32_t(b) << 3) * nt + row_tile) * tw;
#pragma unroll 1
            for (int s = 0; s < 4; ++s) {
                uint32_t a0, a1, a2, a3;
                dec.template decode_tile_pair<kXor, kBias>(tile0, tile0 + k_tile_stride, lane, a0, a1, a2, a3);
                tile0 += 2u * k_tile_stride;
                const uint32_t s_off = uint32_t(s << 3) + (t << 1);
#pragma unroll
                for (int c = 0; c < MaxTok; ++c) {
                    if (c >= n_tok) break;
                    const uint2 x01 = sx[wid][c].load_pair(s_off);
                    v2_dp4a_pair(a0, a1, a2, a3, x01.x, x01.y, d_lo[c], d_hi[c]);
                }
            }
            tqllm_hip::wmma::wave_lds_barrier();

#pragma unroll
            for (int c = 0; c < MaxTok; ++c) {
                if (c >= n_tok) break;
                v2_reduce4_pair(d_lo[c], d_hi[c]);
                if (t == 0u) {
                    const size_t idx = size_t(act_base + c) * size_t(nb) + size_t(b);
                    v2_fold_block128_pair<kHasCentre>(acc_lo[c], acc_hi[c], d_lo[c], d_hi[c], kCentreShift,
                                                     __ldg(act.amax + idx), kHasCentre ? __ldg(act.sum + idx) : 0);
                }
            }
        }
        if (t == 0u) {
#pragma unroll
            for (int c = 0; c < MaxTok; ++c) {
                if (c >= n_tok) break;
                red[rt_local][kp][c][g] = acc_lo[c];
                red[rt_local][kp][c][g + 8u] = acc_hi[c];
            }
        }
    }
    __syncthreads();
    v2_decode_reduce_store<KW>(
        red, slices, grp, rt_local, kp, lane, row0, rows, token0, tokens, n_tok, fused, split, accum, out, mode);
}

__device__ __forceinline__ uint4 v2_load_u4_aligned4(const char * base, size_t byte_off) {
    uint4 v;
    __builtin_memcpy(&v, __builtin_assume_aligned(base + byte_off, 4), sizeof(v));
    return v;
}

// Multi-token (4..8 tokens/tile, plus 1..8 tail tiles for tokens > 8) Block-128 wave32 INT8 WMMA
// dense decode/verify kernel for packed codes. Placing w[16][10] at offset 0 lets LLVM coalesce
// weight LDS writes into 2x ds_store_2addr_b32 and reads into 1x ds_load_2addr_b64; padding
// x[8][36] (144 B/row, 16B-aligned) eliminates ds_load_b64 bank conflicts within the same 7,168 B
// LDS allocation granule (zero CTA barriers inside the K-loop). Preserves exact modulo-KW K-warp
// striding and left-associative ((r0+r1)+r2)+r3 reduction order so outputs remain bit-identical to
// fitq2_decode_k<Code, 1, KW> across all tokens, single & grouped slices, and fused & split-K paths.
template<int Code, int KW>
__global__ void __launch_bounds__(128) fitq2_decode_wmma_k(
    V2DenseSlices slices, int rows, int cols, A8Act act, int tokens,
    float * __restrict__ accum, void * __restrict__ out, A8OutMode mode) {
    namespace wmma = tqllm_hip::wmma;
    static_assert(KW == 2 || KW == 4, "fitq2_decode_wmma_k: KW must be 2 or 4");
    constexpr int RT = 4 / KW;
    struct WarpStage {
        alignas(16) uint32_t w[16][kV2WmmaWStride];  // 640 B (offset 0, 16B-multiple)
        alignas(16) uint32_t x[8][36];               // 1,152 B (144 B/row -> 0 read bank conflicts)
    };
    union Shared {
        WarpStage stage[4];
        alignas(16) float red[RT][KW][8][17];
    };
    static_assert(sizeof(Shared) == 7168u, "fitq2_decode_wmma_k: LDS must stay <= 7168 B");
    __shared__ Shared smem;

    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t wid = uint32_t(threadIdx.x) >> 5;
    const uint32_t rt_local = wid / uint32_t(KW);
    const uint32_t kp = wid % uint32_t(KW);
    const uint32_t g = lane >> 2, t = lane & 3u;

    const int groups = slices.groups;
    const int grp = (groups > 1) ? int(blockIdx.y) : 0;
    const uint32_t row_tile = blockIdx.x * uint32_t(RT) + rt_local;
    const int row0 = int(row_tile << 4);
    const int token0 = (groups > 1) ? 0 : int(blockIdx.y * 8u);
    const int n_tok = min(8, tokens - token0);
    if (n_tok <= 0) return;

    const int act_base = (groups > 1) ? (grp * tokens) : token0;
    const int nb = cols >> 7;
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

    const uint32_t nt = uint32_t(rows) >> 4;
    const size_t k_tile_stride = size_t(nt) * tw;
    const uint32_t * w_base = static_cast<const uint32_t *>(slices.p.ptr[grp]);
    const WarpTileDecoder<Code> dec(lane);

    const int r_load = int(lane >> 3);  // 0..3
    const int v_load = int(lane & 7u);  // 0..7
    const int lds_col = v_load << 2;
    const bool load_x0 = (r_load < n_tok);
    const bool load_x1 = ((4 + r_load) < n_tok);
    const auto * const q_bytes = reinterpret_cast<const char *>(act.q);
    const char * const x0_base = q_bytes + size_t(act_base + (load_x0 ? r_load : 0)) * size_t(cols) + size_t(v_load << 4);
    const char * const x1_base = q_bytes + size_t(act_base + (load_x1 ? (4 + r_load) : 0)) * size_t(cols) + size_t(v_load << 4);

    const int w_r = wmma::out_b_idx(lane);
    const bool tok_ok = (w_r < n_tok);
    const int x_r = tok_ok ? w_r : 0;
    const size_t amax_row = tok_ok ? (size_t(act_base + w_r) * size_t(nb)) : 0u;

    WarpStage & st = smem.stage[wid];
    float acc[wmma::kAccRegs] = {};

    for (int b = b0 + int(kp); b < b1; b += KW) {
        const size_t x_off = size_t(b) << 7;
        uint4 xv0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 xv1 = make_uint4(0u, 0u, 0u, 0u);
        if (load_x0) xv0 = v2_load_u4_aligned4(x0_base, x_off);
        if (load_x1) xv1 = v2_load_u4_aligned4(x1_base, x_off);

        const uint32_t * tile0 = w_base + (size_t(uint32_t(b) << 3) * nt + row_tile) * tw;
        uint32_t cw0, fw0, cw1, fw1;
        dec.load_raw(tile0, lane, cw0, fw0);
        dec.load_raw(tile0 + k_tile_stride, lane, cw1, fw1);

        if (load_x0) __builtin_memcpy(__builtin_assume_aligned(&st.x[r_load][lds_col], 16), &xv0, sizeof(xv0));
        if (load_x1) __builtin_memcpy(__builtin_assume_aligned(&st.x[4 + r_load][lds_col], 16), &xv1, sizeof(xv1));

        wmma::I32Acc d = wmma::zero_i32();
#pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            uint32_t a0, a1, a2, a3;
            dec.template decode_loaded<kXor, kBias>(cw0, fw0, a0, a1);
            dec.template decode_loaded<kXor, kBias>(cw1, fw1, a2, a3);
            st.w[g][t] = a0;
            st.w[g + 8u][t] = a1;
            st.w[g][4u + t] = a2;
            st.w[g + 8u][4u + t] = a3;
            wmma::wave_lds_barrier();
            uint32_t ncw0 = 0u, nfw0 = 0u, ncw1 = 0u, nfw1 = 0u;
            if (s < 3) {
                // Advance only when prefetching s+1 (never forms a pointer past the final pair)
                // and load into fresh locals so VMEM overlaps with ds_load + 2x WMMA.
                tile0 += 2u * k_tile_stride;
                dec.load_raw(tile0, lane, ncw0, nfw0);
                dec.load_raw(tile0 + k_tile_stride, lane, ncw1, nfw1);
            }
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const wmma::I8Frag fa = wmma::load_i8_frag_seg4(&st.w[w_r][half << 2], lane);
                const wmma::I8Frag fb = wmma::load_i8_frag_seg4(&st.x[x_r][(s << 3) + (half << 2)], lane);
                d = wmma::mma_i8(fa, fb, d);
            }
            cw0 = ncw0; fw0 = nfw0; cw1 = ncw1; fw1 = nfw1;
            wmma::wave_lds_barrier();
        }

        // Load Block-128 scale/sum after the s=0..3 loop so they stay off the s-loop VGPR budget
        // and never stall the initial s=0 weight-pair prefetch.
        const float step = tok_ok ? __ldg(act.amax + amax_row + size_t(b)) : 0.f;
        const int qsum = (kHasCentre && tok_ok) ? __ldg(act.sum + amax_row + size_t(b)) : 0;
        const float ct = (kHasCentre && tok_ok) ? __fmul_rn(kCentreShift, float(qsum)) : 0.f;
#pragma unroll
        for (int i = 0; i < wmma::kAccRegs; ++i) {
            const float dot = kHasCentre ? __fsub_rn(float(d[i]), ct) : float(d[i]);
            acc[i] = __fadd_rn(acc[i], __fmul_rn(dot, step));
        }
    }

    __syncthreads();
    if (tok_ok) {
#pragma unroll
        for (int i = 0; i < wmma::kAccRegs; ++i) {
            smem.red[rt_local][kp][w_r][wmma::out_a_idx(lane, i)] = acc[i];
        }
    }
    __syncthreads();
    v2_decode_reduce_store<KW>(
        smem.red, slices, grp, rt_local, kp, lane, row0, rows, token0, tokens, n_tok, fused, split, accum, out, mode);
}

template<int Code>
__global__ void __launch_bounds__(256) fitq2_prefill64_fused_k(
    Mat m, A8Act act, int tokens, void * __restrict__ out, A8OutMode mode) {
    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const int token0 = int(blockIdx.x) * kV2PrefillCols;
    const int block_row0 = int(blockIdx.y) * kV2PrefillRows;
    const int tok_count = min(kV2PrefillCols, tokens - token0);

    __shared__ V2PrefillSmem smem;
    float acc[kV2PrefillColGroups][tqllm_hip::wmma::kAccRegs] = {};
    v2_prefill_loop<Code>(
        uint8_t(Code), m, act, V2OffsetRowMap{token0}, tok_count, block_row0 + int(warp) * 16, warp, lane, smem, acc);
    v2_dense_epilogue(m, token0, block_row0, tok_count, warp, lane, acc, smem, out, mode);
}

constexpr bool v2_decode_use_kw2(int cols, int splits) noexcept {
    return int64_t(cols >> 7) <= 10ll * int64_t(splits);
}
static_assert(v2_decode_use_kw2(1280, 1) && !v2_decode_use_kw2(1408, 1));
static_assert(v2_decode_use_kw2(2560, 2) && !v2_decode_use_kw2(2688, 2));

template<int Code, int KW>
void launch_v2_decode_code(const V2DenseSlices & slices, int rows, int cols, A8Act act, int tokens,
                           unsigned gy, int splits, float * accum, void * out, A8OutMode mode, cudaStream_t s) {
    constexpr uint64_t kRt = uint64_t(4 / KW);
    const dim3 grid(unsigned((uint64_t(rows) >> 4) / kRt), gy, unsigned(splits));
    v2_check_grid(grid, 128u, "FITQ2 decode");
    if (tokens == 1) {
        fitq2_decode_k<Code, 1, KW><<<grid, 128, 0, s>>>(slices, rows, cols, act, tokens, accum, out, mode);
    } else if (tokens <= 3) {
        // Keep MaxTok=4 (power-of-2 sx/red strides) for tokens 2..3; MaxTok=3 regresses small-batch fq3p5.
        fitq2_decode_k<Code, 4, KW><<<grid, 128, 0, s>>>(slices, rows, cols, act, tokens, accum, out, mode);
    } else {
        fitq2_decode_wmma_k<Code, KW><<<grid, 128, 0, s>>>(slices, rows, cols, act, tokens, accum, out, mode);
    }
}

template<int Code>
void launch_v2_dense_hip(const Mat & m, A8Act act, int tokens, int tile, int splits, float * accum,
                         void * out, A8OutMode mode, cudaStream_t s,
                         const V2DenseSlices * slices = nullptr) {
    if (tokens <= 0) return;
    if (m.rows <= 0 || (m.rows & 127) != 0 || m.cols <= 0 || (m.cols & 127) != 0)
        throw std::invalid_argument("FITQ2 hip: rows and cols must be positive multiples of 128");
    if (splits <= 0) throw std::invalid_argument("FITQ2 hip: splits must be positive");
    if (uint64_t(uint32_t(m.cols >> 7)) * uint64_t(uint32_t(splits)) > uint64_t(UINT32_MAX))
        throw std::invalid_argument("FITQ2 hip: cols/splits product exceeds 32-bit split range");
    require_v2_s8("FITQ2 hip");
    if (tile == 8) {
        const bool fused = (splits == 1 && (m.layout >> 8) == 0u && !accum);
        const V2DenseSlices tbl = v2_resolve_dense_slices(m, slices, tile, tokens, fused, "FITQ2 decode");
        const unsigned gy = (tbl.groups > 1) ? unsigned(tbl.groups) : unsigned((uint64_t(tokens) + 7u) / 8u);
        void * launch_out = nullptr;
        if (fused) {
            if (!out) throw std::invalid_argument("FITQ2 decode: fused out must be non-null");
            launch_out = out;
        } else {
            if (!accum) throw std::invalid_argument("FITQ2 decode: accum must be non-null");
        }
        if (v2_decode_use_kw2(m.cols, splits))
            launch_v2_decode_code<Code, 2>(tbl, m.rows, m.cols, act, tokens, gy, splits, accum, launch_out, mode, s);
        else
            launch_v2_decode_code<Code, 4>(tbl, m.rows, m.cols, act, tokens, gy, splits, accum, launch_out, mode, s);
    } else if (tile == 32 && splits == 1) {
        if (slices) throw std::invalid_argument("FITQ2 prefill: grouped slices require tile=8");
        // plan_v2_dense_mma() uses tile == 32 as the shared prefill-mode sentinel; HIP tiles 64 columns via WMMA.
        if (!out || !m.meta || !m.aux) throw std::invalid_argument("FITQ2 prefill: out/meta/aux must be non-null");
        const dim3 grid(unsigned((uint64_t(tokens) + uint64_t(kV2PrefillCols - 1)) / uint64_t(kV2PrefillCols)),
                        unsigned(m.rows >> 7), 1u);
        v2_check_grid(grid, 256u, "FITQ2 prefill");
        fitq2_prefill64_fused_k<Code><<<grid, 256, 0, s>>>(m, act, tokens, out, mode);
    } else {
        throw std::invalid_argument("FITQ2 hip: unsupported tile/splits combination");
    }
    tqllm_hip::check_launch("FITQ2 dense");
}

}  // namespace tqllm::fitq::hip_detail
