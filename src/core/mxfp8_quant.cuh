#pragma once

#include <cuda_fp8.h>

#include <cstddef>
#include <cstdint>

namespace tqllm_cuda {

// |W8 . X8| <= 448 * 448 * k; with alpha = 1 / 448^2 the FP16 output holds sum |w / sw| |x / sx| <= k (k <= 32768)
constexpr float kMxfp8E4M3Max = 448.f;

__device__ __forceinline__ size_t mxfp8_swiz_idx(int r, int kb, int k_tiles) {
    return (size_t(r >> 7) * size_t(k_tiles) + size_t(kb >> 2)) * 512 +
           size_t(r & 31) * 16 + size_t((r & 127) >> 5) * 4 + size_t(kb & 3);
}

__device__ __forceinline__ void mxfp8_ue8m0_from_amax(float amax, uint8_t & sc_u8, float & inv) {
    sc_u8 = 127;
    inv = 1.f;
    if (amax > 0.f) {
        const float need = amax * (1.f / kMxfp8E4M3Max);
        const uint32_t bits = __float_as_uint(need);
        int exp_unbiased = int((bits >> 23) & 0xFF) - 127;
        if (bits & 0x7FFFFFu) ++exp_unbiased;
        int e_biased = exp_unbiased + 127;
        if (e_biased < 1) e_biased = 1;
        if (e_biased > 253) e_biased = 253;
        sc_u8 = uint8_t(e_biased);
        inv = __uint_as_float(uint32_t(254 - e_biased) << 23);
    }
}

// Quantize 32 elements (8 consecutive threads holding 4 floats each) into row-major E4M3 + 128x4 swizzled UE8M0 scales.
__device__ __forceinline__ void mxfp8_quant_vec4_store(float v0, float v1, float v2, float v3, int r, int kb, int k_tiles,
                                                       int cols, int lane8, uint8_t * __restrict__ out,
                                                       uint8_t * __restrict__ scale_swiz) {
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    for (int o = 4; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    uint8_t sc_u8 = 127;
    float inv = 1.f;
    mxfp8_ue8m0_from_amax(amax, sc_u8, inv);
    const uint32_t q0 = __nv_fp8_e4m3(v0 * inv).__x;
    const uint32_t q1 = __nv_fp8_e4m3(v1 * inv).__x;
    const uint32_t q2 = __nv_fp8_e4m3(v2 * inv).__x;
    const uint32_t q3 = __nv_fp8_e4m3(v3 * inv).__x;
    *reinterpret_cast<uint32_t *>(out + size_t(r) * cols + kb * 32 + (lane8 << 2)) =
        q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    if (lane8 == 0) scale_swiz[mxfp8_swiz_idx(r, kb, k_tiles)] = sc_u8;
}

}  // namespace tqllm_cuda
