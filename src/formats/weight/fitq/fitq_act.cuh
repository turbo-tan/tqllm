#pragma once

#include "fitq_kernels.cuh"

namespace tqllm::fitq {

__device__ inline float activation_float(float value) { return value; }
__device__ inline float activation_float(__half value) { return __half2float(value); }

__device__ __forceinline__ float prep_in_elem(float raw, const uint8_t * signs, int block, float gain, int c) {
    const float v = __bfloat162float(__float2bfloat16_rn(raw));
    return block == 1 ? v : signed_value(__fmul_rn(v, gain), signs, c);
}

// One 256-thread block owns a complete vector, so the amax covers all rotation blocks.
// When cols is a multiple of 128, stages 1..min(block,128) run purely in warp registers
// with zero shared-memory traffic and zero barriers; remaining stages (for block > 128)
// use bitwise shared-memory butterflies. Quantized int8 outputs are written as packed u32.
template<class T>
__device__ void activate_row(const T * in, int cols, const uint8_t * signs, int block, float gain,
                             A8Act act, int token, float * x, float * maxima) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float peak = 1e-8f;
    const bool reg_fast = act_in_registers(cols, block);
    const bool smem_vec = (cols & 127) == 0 && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0);
    float4 rbuf[5];

    if (reg_fast) {
        const int ng = cols >> 7;
        const int n_iters = (ng + 7) >> 3;
        const bool in_vec = (reinterpret_cast<uintptr_t>(in) & (sizeof(T) == 4 ? 15u : 7u)) == 0;
        #pragma unroll
        for (int it = 0; it < 5; ++it) {
            if (it < n_iters) {
                const int g = (it << 3) + warp;
                const bool ok = g < ng;
                const int sg = ok ? g : 0;
                const int c0 = (sg << 7) + (lane << 2);
                float r0, r1, r2, r3;
                if (in_vec) {
                    if constexpr (sizeof(T) == 4) {
                        const float4 f = *reinterpret_cast<const float4 *>(in + c0);
                        r0 = f.x; r1 = f.y; r2 = f.z; r3 = f.w;
                    } else {
                        const uint2 u = *reinterpret_cast<const uint2 *>(in + c0);
                        const __half2 h0 = *reinterpret_cast<const __half2 *>(&u.x);
                        const __half2 h1 = *reinterpret_cast<const __half2 *>(&u.y);
                        r0 = __low2float(h0); r1 = __high2float(h0);
                        r2 = __low2float(h1); r3 = __high2float(h1);
                    }
                } else {
                    r0 = activation_float(in[c0 + 0]); r1 = activation_float(in[c0 + 1]);
                    r2 = activation_float(in[c0 + 2]); r3 = activation_float(in[c0 + 3]);
                }
                float v0 = prep_in_elem(r0, signs, block, gain, c0 + 0);
                float v1 = prep_in_elem(r1, signs, block, gain, c0 + 1);
                float v2 = prep_in_elem(r2, signs, block, gain, c0 + 2);
                float v3 = prep_in_elem(r3, signs, block, gain, c0 + 3);
                if (block > 1) fwht_warp_le128(v0, v1, v2, v3, lane, block);
                rbuf[it] = make_float4(v0, v1, v2, v3);
                if (ok) {
                    peak = fmaxf(peak, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
                }
            }
        }
    } else if (smem_vec) {
        const int ng = cols >> 7;
        const int full_g = ng >> 3;
        const int reg_block = block < 128 ? block : 128;
        const bool in_vec = (reinterpret_cast<uintptr_t>(in) & (sizeof(T) == 4 ? 15u : 7u)) == 0;
        auto do_group = [&](int g, bool ok) {
            const int sg = ok ? g : 0;
            const int c0 = (sg << 7) + (lane << 2);
            float r0, r1, r2, r3;
            if (in_vec) {
                if constexpr (sizeof(T) == 4) {
                    const float4 f = *reinterpret_cast<const float4 *>(in + c0);
                    r0 = f.x; r1 = f.y; r2 = f.z; r3 = f.w;
                } else {
                    const uint2 u = *reinterpret_cast<const uint2 *>(in + c0);
                    const __half2 h0 = *reinterpret_cast<const __half2 *>(&u.x);
                    const __half2 h1 = *reinterpret_cast<const __half2 *>(&u.y);
                    r0 = __low2float(h0); r1 = __high2float(h0);
                    r2 = __low2float(h1); r3 = __high2float(h1);
                }
            } else {
                r0 = activation_float(in[c0 + 0]); r1 = activation_float(in[c0 + 1]);
                r2 = activation_float(in[c0 + 2]); r3 = activation_float(in[c0 + 3]);
            }
            float v0 = prep_in_elem(r0, signs, block, gain, c0 + 0);
            float v1 = prep_in_elem(r1, signs, block, gain, c0 + 1);
            float v2 = prep_in_elem(r2, signs, block, gain, c0 + 2);
            float v3 = prep_in_elem(r3, signs, block, gain, c0 + 3);
            if (reg_block > 1) fwht_warp_le128(v0, v1, v2, v3, lane, reg_block);
            if (ok) {
                *reinterpret_cast<float4 *>(x + c0) = make_float4(v0, v1, v2, v3);
                if (block <= 128) {
                    peak = fmaxf(peak, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
                }
            }
        };
        for (int it = 0; it < full_g; ++it) do_group((it << 3) + warp, true);
        if (ng & 7) {
            const int g = (full_g << 3) + warp;
            do_group(g, g < ng);
        }
        if (block > 128) {
            __syncthreads();
            fwht_from(x, cols, block, 128);
            for (int c = threadIdx.x << 2; c < cols; c += blockDim.x << 2) {
                const float4 f = *reinterpret_cast<const float4 *>(x + c);
                peak = fmaxf(peak, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
            }
        }
    } else {
        for (int c = threadIdx.x; c < cols; c += blockDim.x)
            x[c] = prep_in_elem(activation_float(in[c]), signs, block, gain, c);
        __syncthreads();
        fwht(x, cols, block);
        for (int c = threadIdx.x; c < cols; c += blockDim.x) peak = fmaxf(peak, fabsf(x[c]));
    }

    #pragma unroll
    for (int step = 16; step > 0; step >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
    if (lane == 0) maxima[warp] = peak;
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) peak = fmaxf(peak, maxima[i]);
    if (threadIdx.x == 0) act.amax[token] = peak;
    const float inv = __fdiv_rn(127.f, peak);

    int8_t * q = act.q + size_t(token) * act_stride(cols);
    int * sums = act.sum + size_t(token) * sum_stride(cols);
    if (reg_fast) {
        const int ng = cols >> 7;
        const int n_iters = (ng + 7) >> 3;
        auto * q32 = reinterpret_cast<uint32_t *>(q);
        #pragma unroll
        for (int it = 0; it < 5; ++it) {
            if (it < n_iters) {
                const int group = (it << 3) + warp;
                const bool ok = group < ng;
                const int c0 = (group << 7) + (lane << 2);
                const float4 f = rbuf[it];
                const int q0 = __float2int_rn(fminf(127.f, fmaxf(-127.f, __fmul_rn(f.x, inv))));
                const int q1 = __float2int_rn(fminf(127.f, fmaxf(-127.f, __fmul_rn(f.y, inv))));
                const int q2 = __float2int_rn(fminf(127.f, fmaxf(-127.f, __fmul_rn(f.z, inv))));
                const int q3 = __float2int_rn(fminf(127.f, fmaxf(-127.f, __fmul_rn(f.w, inv))));
                if (ok) {
                    q32[c0 >> 2] = (uint32_t(q0 & 255)) | (uint32_t(q1 & 255) << 8) |
                                   (uint32_t(q2 & 255) << 16) | (uint32_t(q3 & 255) << 24);
                }
                int sum = q0 + q1 + q2 + q3;
                #pragma unroll
                for (int step = 16; step > 0; step >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, step);
                if (ok && lane == 0) sums[group] = sum;
            }
        }
    } else if (smem_vec) {
        const int ng = cols >> 7;
        const int full_g = ng >> 3;
        auto * q32 = reinterpret_cast<uint32_t *>(q);
        auto quant_group = [&](int group, bool ok) {
            const int sg = ok ? group : 0;
            const int c0 = (sg << 7) + (lane << 2);
            const float4 f = *reinterpret_cast<const float4 *>(x + c0);
            const int q0 = __float2int_rn(fminf(127.f, fmaxf(-127.f, __fmul_rn(f.x, inv))));
            const int q1 = __float2int_rn(fminf(127.f, fmaxf(-127.f, __fmul_rn(f.y, inv))));
            const int q2 = __float2int_rn(fminf(127.f, fmaxf(-127.f, __fmul_rn(f.z, inv))));
            const int q3 = __float2int_rn(fminf(127.f, fmaxf(-127.f, __fmul_rn(f.w, inv))));
            if (ok) {
                q32[c0 >> 2] = (uint32_t(q0 & 255)) | (uint32_t(q1 & 255) << 8) |
                               (uint32_t(q2 & 255) << 16) | (uint32_t(q3 & 255) << 24);
            }
            int sum = q0 + q1 + q2 + q3;
            #pragma unroll
            for (int step = 16; step > 0; step >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, step);
            if (ok && lane == 0) sums[group] = sum;
        };
        for (int it = 0; it < full_g; ++it) quant_group((it << 3) + warp, true);
        if (ng & 7) {
            const int group = (full_g << 3) + warp;
            quant_group(group, group < ng);
        }
    } else {
        for (int group = warp; group < sum_stride(cols); group += 8) {
            int sum = 0;
            for (int i = 0; i < 4; ++i) {
                const int c = 128 * group + 32 * i + lane;
                const int value = c < cols ? __float2int_rn(fminf(127.f, fmaxf(-127.f, __fmul_rn(x[c], inv)))) : 0;
                if (c < act_stride(cols)) q[c] = int8_t(value);
                sum += value;
            }
            for (int step = 16; step > 0; step >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, step);
            if (lane == 0) sums[group] = sum;
        }
    }
}

} // namespace tqllm::fitq
