#pragma once

#include "fitq2.hpp"
#include "fitq_kernels.cuh"

namespace tqllm::fitq {

// Apply 4 consecutive sign bits starting at a 4-aligned index with a single byte load.
__device__ __forceinline__ void v2_apply_signs4(float (&v)[4], const uint8_t * __restrict__ signs, int idx0) {
    const uint32_t nib = (uint32_t(__ldg(signs + (idx0 >> 3))) >> (idx0 & 4)) & 0x0Fu;
    if (nib & 1u) v[0] = -v[0];
    if (nib & 2u) v[1] = -v[1];
    if (nib & 4u) v[2] = -v[2];
    if (nib & 8u) v[3] = -v[3];
}

// Fold one completed 128-element signed int32 dot pair (row g, row g+8) into FP32 using
// the pre-divided block step stored in act.amax[act_row * nb + b].
template<int Code>
__device__ __forceinline__ void v2_fold_block128_pair(
    float & acc_lo, float & acc_hi, int dot_lo, int dot_hi,
    const A8Act & act, int act_row, int nb, int b) {
    constexpr float kCentreShift = fitq_code_centre(uint8_t(Code)) - 128.f;
    const size_t idx = size_t(act_row) * size_t(nb) + size_t(b);
    const float step = __ldg(act.amax + idx);
    const float ct = __fmul_rn(kCentreShift, float(__ldg(act.sum + idx)));
    acc_lo = __fadd_rn(acc_lo, __fmul_rn(__fsub_rn(float(dot_lo), ct), step));
    acc_hi = __fadd_rn(acc_hi, __fmul_rn(__fsub_rn(float(dot_hi), ct), step));
}

template<int Code>
__device__ __forceinline__ void v2_fold_block128(
    float (&acc)[4], const int (&dot)[4], const A8Act & act, int nb, int b,
    int tok_e, bool tok_e_ok, int tok_o, bool tok_o_ok) {
    if (tok_e_ok) v2_fold_block128_pair<Code>(acc[0], acc[2], dot[0], dot[2], act, tok_e, nb, b);
    if (tok_o_ok) v2_fold_block128_pair<Code>(acc[1], acc[3], dot[1], dot[3], act, tok_o, nb, b);
}

// 4-step (128-element) input_major tile decode + INT8 MMA across 1..4 8-column groups.
template<int Code, int NCols>
__device__ __forceinline__ void v2_mma_block128(
    const WarpTileDecoder<Code> & dec, const uint32_t * __restrict__ w_base,
    uint32_t nt, uint32_t row_tile, int b, uint32_t lane,
    const uint32_t * __restrict__ x_base, int words, const int (&x_tok)[NCols],
    int count_lim, int (&dot)[NCols][4]) {
    constexpr uint32_t tw = uint32_t(fitq_tile_words(Code));
    const size_t k_tile_stride = size_t(nt) * tw;
    const uint32_t t = lane & 3u;
    #pragma unroll 1
    for (int s = 0; s < 4; ++s) {
        const int k = (b << 2) + s;
        const uint32_t kt0 = uint32_t(k) << 1;
        const uint32_t * tile0 = w_base + (size_t(kt0) * nt + row_tile) * tw;
        uint32_t a0, a1, a2, a3;
        dec.decode_tile(tile0, lane, a0, a1);
        dec.decode_tile(tile0 + k_tile_stride, lane, a2, a3);
        const size_t c4 = size_t(k << 3) + t;
        #pragma unroll
        for (int j = 0; j < NCols; ++j) {
            if (j == 0 || (j << 3) < count_lim) {
                const int tok = x_tok[j];
                const uint32_t b0_w = tok >= 0 ? __ldg(x_base + size_t(tok) * size_t(words) + c4) : 0u;
                const uint32_t b1_w = tok >= 0 ? __ldg(x_base + size_t(tok) * size_t(words) + c4 + 4) : 0u;
                fitq_mma_s8(dot[j], a0, a1, a2, a3, b0_w, b1_w);
            }
        }
    }
}

// Warp-128 epilogue tail: unit * s_row * gain_out -> optional FWHT-128 + out_signs.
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

} // namespace tqllm::fitq
