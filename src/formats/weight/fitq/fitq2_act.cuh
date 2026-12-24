#pragma once

#include "fitq2_kernels.cuh"
#include "fitq_act.cuh"

namespace tqllm::fitq {

// One warp owns one complete 128-element input block (4 consecutive elements per lane).
// Zero shared memory, zero CTA barriers, supports arbitrary cols % 128 == 0.
// Stores pre-divided block step (__fdiv_rn(peak, 127.f)) into act.amax for zero-division consumers.
template<class T>
__device__ __forceinline__ void v2_activate_block128(
    const T * __restrict__ in_row, int b, int nb, const uint8_t * __restrict__ signs,
    A8Act act, int act_row, int lane) {
    const int c0 = (b << 7) + (lane << 2);
    const bool in_vec = (reinterpret_cast<uintptr_t>(in_row) & (sizeof(T) == 4 ? 15u : 7u)) == 0;
    float r[4];
    if (in_vec) {
        if constexpr (sizeof(T) == 4) {
            const float4 f = *reinterpret_cast<const float4 *>(in_row + c0);
            r[0] = f.x; r[1] = f.y; r[2] = f.z; r[3] = f.w;
        } else {
            const uint2 u = *reinterpret_cast<const uint2 *>(in_row + c0);
            const __half2 h0 = *reinterpret_cast<const __half2 *>(&u.x);
            const __half2 h1 = *reinterpret_cast<const __half2 *>(&u.y);
            r[0] = __low2float(h0); r[1] = __high2float(h0);
            r[2] = __low2float(h1); r[3] = __high2float(h1);
        }
    } else {
        r[0] = activation_float(in_row[c0 + 0]); r[1] = activation_float(in_row[c0 + 1]);
        r[2] = activation_float(in_row[c0 + 2]); r[3] = activation_float(in_row[c0 + 3]);
    }
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = __fmul_rn(__bfloat162float(__float2bfloat16_rn(r[i])), kV2Gain128);
    }
    v2_apply_signs4(v, signs, c0);
    fwht_warp_128(v[0], v[1], v[2], v[3], lane);

    float peak = fmaxf(1e-8f, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, off));
    }
    const size_t meta_idx = size_t(act_row) * size_t(nb) + size_t(b);
    if (lane == 0) act.amax[meta_idx] = __fdiv_rn(peak, 127.f);
    const float inv = __fdiv_rn(127.f, peak);

    auto * q32 = reinterpret_cast<uint32_t *>(act.q + size_t(act_row) * (size_t(nb) << 7));
    int * sums = act.sum + size_t(act_row) * size_t(nb);
    quant_store_sum4(make_float4(v[0], v[1], v[2], v[3]), inv, q32, c0, sums, b, true, lane);
}

} // namespace tqllm::fitq
