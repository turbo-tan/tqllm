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

// Vectorized 4-element dense store for any A8OutMode (falls back to scalar store_out when `out` is unaligned).
// Caller guarantees `dst` is a multiple of 4.
__device__ __forceinline__ void v2_store_dense_out4(void * out, size_t dst, const float (&v)[4], A8OutMode mode) {
    if (mode == A8OutMode::F32 && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0)) {
        *reinterpret_cast<float4 *>(static_cast<float *>(out) + dst) = make_float4(v[0], v[1], v[2], v[3]);
    } else if (mode == A8OutMode::BF16AsF32 && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0)) {
        *reinterpret_cast<float4 *>(static_cast<float *>(out) + dst) = make_float4(
            __bfloat162float(__float2bfloat16_rn(v[0])), __bfloat162float(__float2bfloat16_rn(v[1])),
            __bfloat162float(__float2bfloat16_rn(v[2])), __bfloat162float(__float2bfloat16_rn(v[3])));
    } else if (mode == A8OutMode::BF16 && ((reinterpret_cast<uintptr_t>(out) & 7u) == 0)) {
        *reinterpret_cast<uint2 *>(static_cast<__nv_bfloat16 *>(out) + dst) = v2_pack_bf16x4(v);
    } else if (mode == A8OutMode::F16FromBf16 && ((reinterpret_cast<uintptr_t>(out) & 7u) == 0)) {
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

// Shared 32-column x 128-row prefill SMEM layout and Block-128 MMA loop used by both dense
// fitq2_mma32_fused_k and grouped fitq2_expert_prefill_k (256 threads = 8 warps = 1 FWHT-128 block).
// Double-buffers two 4,864 B activation stages (9,728 B total) inside the 16,896 B epilogue transpose
// union: zero extra SMEM bytes, half the __syncthreads() barriers, guarded 128-bit activation staging
// (zero bank conflicts via stride 36), and 64-bit float2/int2 fold loads.
constexpr int kV2PrefillCols = 32;
constexpr int kV2PrefillRows = 128;
constexpr int kV2PrefillSmemStride = kV2PrefillRows + 4;  // 132 floats: 16B-aligned, bank-conflict-free

struct V2PrefillActStage {
    __align__(16) uint32_t q[kV2PrefillCols][36];  // 4,608 B (stride 144 B -> 16B-aligned, 0 bank conflicts)
    __align__(16) float step[kV2PrefillCols];      // 128 B
    __align__(16) int qsum[kV2PrefillCols];        // 128 B
};

union V2PrefillSmem {
    V2PrefillActStage act[2];                                      // 9,728 B
    __align__(16) float dots[kV2PrefillCols * kV2PrefillSmemStride];  // 16,896 B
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
    uint32_t warp, uint32_t lane, int b, V2PrefillActStage & st) {
    const uint32_t * x_blk = x_base + size_t(b << 5);
    const int c_vec = int(threadIdx.x) >> 3;
    const int v4 = int(threadIdx.x) & 7;
    if (q_aligned16) {
        if (c_vec < count) {
            *reinterpret_cast<uint4 *>(&st.q[c_vec][v4 << 2]) =
                __ldg(reinterpret_cast<const uint4 *>(x_blk + size_t(row_map(c_vec)) * size_t(words) + (v4 << 2)));
        }
    } else {
        #pragma unroll
        for (int c = int(warp); c < count; c += 8) {
            st.q[c][lane] = __ldg(x_blk + size_t(row_map(c)) * size_t(words) + lane);
        }
    }
    if (int(threadIdx.x) < kV2PrefillCols) {
        if (int(threadIdx.x) < count) {
            const size_t sidx = size_t(row_map(int(threadIdx.x))) * size_t(nb) + size_t(b);
            st.step[threadIdx.x] = __ldg(act.amax + sidx);
            st.qsum[threadIdx.x] = __ldg(act.sum + sidx);
        } else {
            st.step[threadIdx.x] = 0.f;
            st.qsum[threadIdx.x] = 0;
        }
    }
}

template<int Code, class RowMap>
__device__ __forceinline__ void v2_mma32_smem_loop(
    const Mat & m, const A8Act & act, const RowMap & row_map, int count,
    int rb, uint32_t warp, uint32_t lane, V2PrefillSmem & smem, float (&acc)[kV2PrefillCols / 8][4]) {
    constexpr uint32_t tw = uint32_t(fitq_tile_words(Code));
    constexpr float kCentreShift = fitq_code_centre(uint8_t(Code)) - 128.f;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const int nb = m.cols >> 7;
    const int words = m.cols >> 2;
    const uint32_t nt = uint32_t(m.rows) >> 4;
    const uint32_t row_tile = uint32_t(rb) >> 4;
    const size_t k_tile_stride = size_t(nt) * tw;
    const uint32_t * w_base = static_cast<const uint32_t *>(m.p);
    const auto * x_base = reinterpret_cast<const uint32_t *>(act.q);
    const bool q_aligned16 = (reinterpret_cast<uintptr_t>(act.q) & 15u) == 0u;

    v2_stage_prefill32_block(act, x_base, q_aligned16, words, nb, row_map, count, warp, lane, 0, smem.act[0]);
    __syncthreads();

    const WarpTileDecoder<Code> dec(lane);
    for (int b = 0; b < nb; ++b) {
        const V2PrefillActStage & cur = smem.act[b & 1];
        if (b + 1 < nb) {
            v2_stage_prefill32_block(
                act, x_base, q_aligned16, words, nb, row_map, count, warp, lane, b + 1, smem.act[(b + 1) & 1]);
        }

        int dot[kV2PrefillCols / 8][4] = {};
        #pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            const int k = (b << 2) + s;
            const uint32_t kt0 = uint32_t(k) << 1;
            const uint32_t * tile0 = w_base + (size_t(kt0) * nt + row_tile) * tw;
            uint32_t a0, a1, a2, a3;
            dec.decode_tile(tile0, lane, a0, a1);
            dec.decode_tile(tile0 + k_tile_stride, lane, a2, a3);
            const uint32_t s_off = uint32_t(s << 3) + t;
            #pragma unroll
            for (int j = 0; j < kV2PrefillCols / 8; ++j) {
                if (j == 0 || (j << 3) < count) {
                    const int c = (j << 3) + int(g);
                    const uint32_t b0_w = c < count ? cur.q[c][s_off] : 0u;
                    const uint32_t b1_w = c < count ? cur.q[c][s_off + 4u] : 0u;
                    fitq_mma_s8(dot[j], a0, a1, a2, a3, b0_w, b1_w);
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < kV2PrefillCols / 8; ++j) {
            if (j == 0 || (j << 3) < count) {
                const int ce = (j << 3) + int(2u * t);
                if (ce < count) {
                    const float2 step2 = *reinterpret_cast<const float2 *>(&cur.step[ce]);
                    const int2 qsum2 = *reinterpret_cast<const int2 *>(&cur.qsum[ce]);
                    const float ct0 = __fmul_rn(kCentreShift, float(qsum2.x));
                    acc[j][0] = __fadd_rn(acc[j][0], __fmul_rn(__fsub_rn(float(dot[j][0]), ct0), step2.x));
                    acc[j][2] = __fadd_rn(acc[j][2], __fmul_rn(__fsub_rn(float(dot[j][2]), ct0), step2.x));
                    if (ce + 1 < count) {
                        const float ct1 = __fmul_rn(kCentreShift, float(qsum2.y));
                        acc[j][1] = __fadd_rn(acc[j][1], __fmul_rn(__fsub_rn(float(dot[j][1]), ct1), step2.y));
                        acc[j][3] = __fadd_rn(acc[j][3], __fmul_rn(__fsub_rn(float(dot[j][3]), ct1), step2.y));
                    }
                }
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void v2_transpose_acc32_to_smem(
    const float (&acc)[kV2PrefillCols / 8][4], int count, uint32_t warp, uint32_t lane, V2PrefillSmem & smem) {
    const int local_r = int(warp) * 16 + int(lane >> 2);
    const uint32_t t = lane & 3u;
    #pragma unroll
    for (int j = 0; j < kV2PrefillCols / 8; ++j) {
        if (j == 0 || (j << 3) < count) {
            const int c = (j << 3) + int(2u * t);
            float * dest = smem.dots + c * kV2PrefillSmemStride + local_r;
            if (c < count) { dest[0] = acc[j][0]; dest[8] = acc[j][2]; }
            if (c + 1 < count) { dest[kV2PrefillSmemStride] = acc[j][1]; dest[kV2PrefillSmemStride + 8] = acc[j][3]; }
        }
    }
    __syncthreads();
}

} // namespace tqllm::fitq
