#pragma once

#include "common.cuh"
#include "device_caps.hpp"
#include "fitq.hpp"
#include "fitq_codes.cuh"

namespace tqllm::fitq {

inline bool fitq_s8_supported() {
    const auto caps = tqllm::device_caps();
    return caps.mma_m16n8 || caps.dp4a;
}

inline void require_fitq_s8(const char * what) {
    if (!fitq_s8_supported()) {
        throw std::runtime_error(std::string(what) + " requires sm_61+ (dp4a or INT8 MMA)");
    }
}

// Exact bit-for-bit INT32 emulation of mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
// using hardware __dp4a + warp shuffles on Volta/Turing (cc < 80).
// On sm_80+, dispatches directly to tqllm_dev::mma_s8.
__device__ __forceinline__ void fitq_mma_s8(
    int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800) || TQLLM_SM70_PATH
    const int t = int(threadIdx.x) & 3;
    const int c_lo = t * 2;
    const int c_hi = c_lo + 1;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int src = n * 4 + t;
        const uint32_t bn0 = __shfl_sync(0xffffffffu, b0, src);
        const uint32_t bn1 = __shfl_sync(0xffffffffu, b1, src);
        int s0 = __dp4a(int(a0), int(bn0), 0);
        s0 = __dp4a(int(a2), int(bn1), s0);
        int s1 = __dp4a(int(a1), int(bn0), 0);
        s1 = __dp4a(int(a3), int(bn1), s1);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        if (n == c_lo) { c[0] += s0; c[2] += s1; }
        if (n == c_hi) { c[1] += s0; c[3] += s1; }
    }
#else
    tqllm_dev::mma_s8(c, a0, a1, a2, a3, b0, b1);
#endif
}

__device__ __forceinline__ const uint8_t * in_signs(const FitqSlot & h) {
    return reinterpret_cast<const uint8_t *>(&h + 1);
}

__device__ __forceinline__ const uint8_t * out_signs(const FitqSlot & h) {
    return in_signs(h) + h.sign_bytes + h.row_scale_bytes;
}

__device__ __forceinline__ float signed_value(float x, const uint8_t * bits, int i) {
    return (bits[i / 8] >> (i % 8)) & 1 ? -x : x;
}

// Plain8 slices advance the weight and scale pointers; the sign table is
// still indexed in the original matrix's rows.
__device__ __forceinline__ int output_sign_row(const Mat & m, const FitqSlot & h, int row) {
    const auto * scales = in_signs(h) + h.sign_bytes;
    return row + int((static_cast<const uint8_t *>(m.aux) - scales) / sizeof(__half));
}

// Bit-exact warp-register FWHT for block == 128 (zero branches, zero smem, zero barriers).
__device__ __forceinline__ void fwht_warp_128(float & v0, float & v1, float & v2, float & v3, int lane) {
    float a0 = __fadd_rn(v0, v1), a1 = __fsub_rn(v0, v1);
    float a2 = __fadd_rn(v2, v3), a3 = __fsub_rn(v2, v3);
    v0 = __fadd_rn(a0, a2); v2 = __fsub_rn(a0, a2);
    v1 = __fadd_rn(a1, a3); v3 = __fsub_rn(a1, a3);
    #pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const float p0 = __shfl_xor_sync(0xffffffffu, v0, m);
        const float p1 = __shfl_xor_sync(0xffffffffu, v1, m);
        const float p2 = __shfl_xor_sync(0xffffffffu, v2, m);
        const float p3 = __shfl_xor_sync(0xffffffffu, v3, m);
        const bool hi = (lane & m) != 0;
        v0 = hi ? __fsub_rn(p0, v0) : __fadd_rn(v0, p0);
        v1 = hi ? __fsub_rn(p1, v1) : __fadd_rn(v1, p1);
        v2 = hi ? __fsub_rn(p2, v2) : __fadd_rn(v2, p2);
        v3 = hi ? __fsub_rn(p3, v3) : __fadd_rn(v3, p3);
    }
}

// Bit-exact warp-register FWHT for power-of-two block sizes up to 128.
// Lane l holds elements 4*l + 0..3 of a 128-element segment.
// Uses the exact Sylvester radix-2 order (step = 1, 2, 4, 8, 16, 32, 64) with __fadd_rn / __fsub_rn.
__device__ __forceinline__ void fwht_warp_le128(float & v0, float & v1, float & v2, float & v3, int lane, int block) {
    if (block == 128) {
        fwht_warp_128(v0, v1, v2, v3, lane);
        return;
    }
    if (block >= 2) {
        const float a0 = __fadd_rn(v0, v1), a1 = __fsub_rn(v0, v1);
        const float a2 = __fadd_rn(v2, v3), a3 = __fsub_rn(v2, v3);
        v0 = a0; v1 = a1; v2 = a2; v3 = a3;
    }
    if (block >= 4) {
        const float a0 = __fadd_rn(v0, v2), a2 = __fsub_rn(v0, v2);
        const float a1 = __fadd_rn(v1, v3), a3 = __fsub_rn(v1, v3);
        v0 = a0; v1 = a1; v2 = a2; v3 = a3;
    }
    #pragma unroll
    for (int m = 1; m < 16; m <<= 1) {
        if (block >= (m << 3)) {
            const float p0 = __shfl_xor_sync(0xffffffffu, v0, m);
            const float p1 = __shfl_xor_sync(0xffffffffu, v1, m);
            const float p2 = __shfl_xor_sync(0xffffffffu, v2, m);
            const float p3 = __shfl_xor_sync(0xffffffffu, v3, m);
            const bool hi = (lane & m) != 0;
            v0 = hi ? __fsub_rn(p0, v0) : __fadd_rn(v0, p0);
            v1 = hi ? __fsub_rn(p1, v1) : __fadd_rn(v1, p1);
            v2 = hi ? __fsub_rn(p2, v2) : __fadd_rn(v2, p2);
            v3 = hi ? __fsub_rn(p3, v3) : __fadd_rn(v3, p3);
        }
    }
}

// Each CTA owns complete rotation blocks. Bitwise indexing avoids runtime integer division.
__device__ inline void fwht_from(float * data, int count, int block, int start_step) {
    for (int step = start_step; step < block; step <<= 1) {
        const int mask = step - 1;
        for (int pair = threadIdx.x; pair < count / 2; pair += blockDim.x) {
            const int a = ((pair & ~mask) << 1) | (pair & mask);
            const float x = data[a], y = data[a + step];
            data[a] = __fadd_rn(x, y);
            data[a + step] = __fsub_rn(x, y);
        }
        __syncthreads();
    }
}

__device__ inline void fwht(float * data, int count, int block) {
    fwht_from(data, count, block, 1);
}

template<int Code>
__device__ __forceinline__ uint32_t weight4(const Mat & m, int row, int col) {
    const auto * w = static_cast<const uint32_t *>(m.p);
    if constexpr (Code == 7) {
        return w[(size_t(row) * m.cols + col) / 4];
    } else {
        const auto tile = size_t(col / 16) * (m.rows / 16) + row / 16;
        return decode4<Code, 256>(w + tile * fitq_tile_words(Code), 4 * (row % 16) + (col % 16) / 4);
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

__device__ inline float scaled_dot(const FitqSlot & h, int acc, int total, float step, float row_scale) {
    if (h.code == 7) return __fmul_rn(__fmul_rn(float(acc), step), row_scale);
    const int centre = __float2int_rn(__fmul_rn(__fsub_rn(h.centre, 128.f), 256.f));
    const int64_t numerator = int64_t(acc) * 256 - int64_t(centre) * total;
    const float scaled_num = __fmul_rn(float(numerator), 1.f / 256.f);
    return __fmul_rn(__fmul_rn(__fmul_rn(scaled_num, step), h.unit), row_scale);
}

} // namespace tqllm::fitq
