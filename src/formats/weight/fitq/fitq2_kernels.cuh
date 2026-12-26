#pragma once

#include "common.cuh"
#include "fitq2.hpp"
#include "fitq_kernels.cuh"

namespace tqllm::fitq {

__device__ __forceinline__ void v2_apply_sign_nib(float (&v)[4], uint32_t nib) {
    if (nib & 1u) v[0] = -v[0];
    if (nib & 2u) v[1] = -v[1];
    if (nib & 4u) v[2] = -v[2];
    if (nib & 8u) v[3] = -v[3];
}

// Apply 4 consecutive sign bits starting at a 4-aligned index with a single byte load.
__device__ __forceinline__ void v2_apply_signs4(float (&v)[4], const uint8_t * __restrict__ signs, int idx0) {
    const uint32_t nib = (uint32_t(__ldg(signs + (idx0 >> 3))) >> (idx0 & 4)) & 0x0Fu;
    v2_apply_sign_nib(v, nib);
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

// Software-pipelined K-loop over Block-128 MMA blocks [b0, b1) stepping by BStep.
// Overlaps the next 32-element pair's __ldg weight loads with decode + INT8 MMA of the current pair:
// - Single-load codes (FQ3P5, cw == fw): also prefetches next block b+BStep's s=0 pair during s=3 + fold.
// - Two-load codes (FQ5/FQ6): pipelines strictly within each 128-block so single-code dense kernels stay
//   at <= 64 regs with zero stack spills across sm_80..sm_120.
// `x_row` is pre-offset to `x_base + x_tok * words + (lane & 3)` (or nullptr when out of range).
// Bit-exact vs sequential block-128 decode + fold for the same (b0, b1, BStep).
template<int Code, int BStep>
__device__ __forceinline__ void v2_mma_k_loop(
    const uint32_t * __restrict__ w_base,
    uint32_t nt, uint32_t row_tile, int nb, int b0, int b1, uint32_t kp, uint32_t lane,
    const uint32_t * __restrict__ x_row, const A8Act & act,
    int tok_e, bool tok_e_ok, int tok_o, bool tok_o_ok, float (&acc)[4]) {
    const WarpTileDecoder<Code> dec(lane);
    const int b_start = b0 + int(kp);
    if (b_start >= b1) return;
    constexpr uint32_t tw = uint32_t(fitq_tile_words(Code));
    constexpr bool kCrossB = WarpTileDecoder<Code>::single_load;
    const size_t k_tile_stride = size_t(nt) * tw;
    const size_t b_tile_stride = size_t(BStep << 3) * k_tile_stride;
    size_t b_off = (size_t(uint32_t(b_start) << 3) * nt + row_tile) * tw;

    uint32_t cw0 = 0, fw0 = 0, cw1 = 0, fw1 = 0;
    if constexpr (kCrossB) {
        dec.load_raw(w_base + b_off, lane, cw0, fw0);
        dec.load_raw(w_base + b_off + k_tile_stride, lane, cw1, fw1);
    }
    for (int b = b_start; b < b1; b += BStep) {
        int dot[4] = {0, 0, 0, 0};
        size_t t_off = b_off;
        const size_t next_b_off = b_off + b_tile_stride;
        const uint32_t * xb = x_row ? (x_row + size_t(b << 5)) : nullptr;
        if constexpr (!kCrossB) {
            dec.load_raw(w_base + t_off, lane, cw0, fw0);
            dec.load_raw(w_base + t_off + k_tile_stride, lane, cw1, fw1);
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t b0_w = xb ? __ldg(xb + size_t(s << 3)) : 0u;
            const uint32_t b1_w = xb ? __ldg(xb + size_t(s << 3) + 4u) : 0u;
            uint32_t ncw0 = 0, nfw0 = 0, ncw1 = 0, nfw1 = 0;
            if (s < 3) {
                const size_t nt_off = t_off + 2u * k_tile_stride;
                dec.load_raw(w_base + nt_off, lane, ncw0, nfw0);
                dec.load_raw(w_base + nt_off + k_tile_stride, lane, ncw1, nfw1);
            } else if constexpr (kCrossB) {
                if (b + BStep < b1) {
                    dec.load_raw(w_base + next_b_off, lane, ncw0, nfw0);
                    dec.load_raw(w_base + next_b_off + k_tile_stride, lane, ncw1, nfw1);
                }
            }
            uint32_t a0, a1, a2, a3;
            dec.decode_loaded(cw0, fw0, a0, a1);
            dec.decode_loaded(cw1, fw1, a2, a3);
            fitq_mma_s8(dot, a0, a1, a2, a3, b0_w, b1_w);
            cw0 = ncw0; fw0 = nfw0; cw1 = ncw1; fw1 = nfw1;
            t_off += 2u * k_tile_stride;
        }
        v2_fold_block128<Code>(acc, dot, act, nb, b, tok_e, tok_e_ok, tok_o, tok_o_ok);
        b_off = next_b_off;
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !TQLLM_SM70_PATH
        const bool ok = c_vec < count;
        const uint32_t r_idx = ok ? uint32_t(row_map(c_vec)) : 0u;
        tqllm_dev::cp_async_cg16(&st.q[c_vec][v4 << 2], x_blk + size_t(r_idx) * size_t(uint32_t(words)) + (v4 << 2),
                                 ok ? 16 : 0);
#else
        if (c_vec < count) {
            *reinterpret_cast<uint4 *>(&st.q[c_vec][v4 << 2]) =
                __ldg(reinterpret_cast<const uint4 *>(x_blk + size_t(row_map(c_vec)) * size_t(words) + (v4 << 2)));
        }
#endif
    } else {
        #pragma unroll
        for (int c = int(warp); c < count; c += 8) {
            st.q[c][lane] = __ldg(x_blk + size_t(row_map(c)) * size_t(words) + lane);
        }
    }
    if (int(threadIdx.x) < kV2PrefillCols) {
        const int c = int(threadIdx.x);
        if (c < count) {
            const size_t sidx = size_t(row_map(c)) * size_t(nb) + size_t(b);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !TQLLM_SM70_PATH
            tqllm_dev::cp_async_ca4(&st.step[c], act.amax + sidx);
            tqllm_dev::cp_async_ca4(&st.qsum[c], act.sum + sidx);
#else
            st.step[c] = __ldg(act.amax + sidx);
            st.qsum[c] = __ldg(act.sum + sidx);
#endif
        } else {
            st.step[c] = 0.f;
            st.qsum[c] = 0;
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !TQLLM_SM70_PATH
    tqllm_dev::cp_async_commit();
#endif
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !TQLLM_SM70_PATH
    tqllm_dev::cp_async_wait<0>();
#endif
    __syncthreads();

    const WarpTileDecoder<Code> dec(lane);
    for (int b = 0; b < nb; ++b) {
        const V2PrefillActStage & cur = smem.act[b & 1];
        if (b + 1 < nb) {
            v2_stage_prefill32_block(
                act, x_base, q_aligned16, words, nb, row_map, count, warp, lane, b + 1, smem.act[(b + 1) & 1]);
        }

        int dot[kV2PrefillCols / 8][4] = {};
        const uint32_t * tile0 = w_base + (size_t(uint32_t(b) << 3) * nt + row_tile) * tw;
        #pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            uint32_t a0, a1, a2, a3;
            dec.decode_tile_pair(tile0, tile0 + k_tile_stride, lane, a0, a1, a2, a3);
            tile0 += 2u * k_tile_stride;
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !TQLLM_SM70_PATH
        if (b + 1 < nb) tqllm_dev::cp_async_wait<0>();
#endif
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

// Cooperative 2-stage double-buffered 128-column x 128-row prefill SMEM layout and Block-128 MMA loop
// (512 threads = 16 warps, 66 KiB dynamic SMEM via PerDevice set_dyn_smem on sm_80+):
//   - Cuts CTA-wide barriers from 2 to 1 per 128-K block by double-buffering both act[2] (34 KiB) and
//     w[2] (32 KiB).
//   - Overlaps block b+1's cp.async activation DMA and 4-way weight __ldg loads + interleaved decode_loaded
//     directly underneath block b's Tensor Core mma_s8 loop (0 spills on sm_86/sm_120).
//   - Epilogue reuses the same dynamic SMEM union in two 64-column passes (33 KiB, 16 warps active).
//   - Exact same Block-128 accumulation order as v2_mma32_smem_loop (100% bit-exact).
constexpr int kV2Prefill128Cols = 128;

struct V2Prefill128ActStage {
    __align__(16) uint32_t q[kV2Prefill128Cols * 32];  // 16,384 B (XOR-swizzled: 0 bank conflicts, 0 padding)
    __align__(16) float step[kV2Prefill128Cols];       //    512 B
    __align__(16) int qsum[kV2Prefill128Cols];         //    512 B
};

struct V2Prefill128Pipeline {
    V2Prefill128ActStage act[2];                       // 34,816 B
    __align__(16) uint2 w[2][4][8][2][32];             // 32,768 B (2 stages x 4 s-steps x 8 row-tiles x 2 K-halves x 32 lanes)
};  // 67,584 B (66.0 KiB)

union V2Prefill128Smem {
    V2Prefill128Pipeline pipe;                         // 67,584 B
    __align__(16) float dots[64 * kV2PrefillSmemStride];  // 33,792 B (2 epilogue passes of 64 cols)
};

// Opt a kernel into >48 KiB dynamic SMEM once per device, temporarily relaxing thread capture mode
// so a cold first launch inside cudaStreamBeginCapture never fails with cudaErrorStreamCaptureUnsupported.
template<class Kernel>
inline void v2_set_dyn_smem_once(tqllm_dev::PerDevice & optin, Kernel kern, size_t bytes, const char * name) {
    optin.once([&] {
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
        if (!swapped) (void)cudaGetLastError();
        struct Restore {
            cudaStreamCaptureMode m;
            bool active;
            ~Restore() { if (active) (void)cudaThreadExchangeStreamCaptureMode(&m); }
        } restore{mode, swapped};
        tqllm_dev::set_dyn_smem(kern, bytes, name);
    });
}

template<class RowMap>
__device__ __forceinline__ void v2_stage_prefill128_block(
    const A8Act & act, const uint32_t * __restrict__ x_base, bool q_aligned16,
    int words, int nb, const RowMap & row_map, int count,
    uint32_t warp, uint32_t lane, int b, V2Prefill128ActStage & dst) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800 || TQLLM_SM70_PATH
    (void)act; (void)x_base; (void)q_aligned16; (void)words; (void)nb;
    (void)row_map; (void)count; (void)warp; (void)lane; (void)b; (void)dst;
#else
    const uint32_t g = lane >> 2, t = lane & 3u;
    const int c0_vec = int(threadIdx.x) >> 3;
    const int v4 = int(threadIdx.x) & 7;
    const uint32_t * x_blk = x_base + size_t(b << 5);
    if (q_aligned16) {
        const int c1_vec = c0_vec + 64;
        const bool ok0 = c0_vec < count;
        const bool ok1 = c1_vec < count;
        const uint32_t r0_idx = ok0 ? uint32_t(row_map(c0_vec)) : 0u;
        const uint32_t r1_idx = ok1 ? uint32_t(row_map(c1_vec)) : 0u;
        const uint32_t * p0 = x_blk + size_t(r0_idx) * size_t(uint32_t(words)) + (v4 << 2);
        const uint32_t * p1 = x_blk + size_t(r1_idx) * size_t(uint32_t(words)) + (v4 << 2);
        tqllm_dev::cp_async_cg16(dst.q + (c0_vec << 5) + ((v4 ^ (c0_vec & 7)) << 2), p0, ok0 ? 16 : 0);
        tqllm_dev::cp_async_cg16(dst.q + (c1_vec << 5) + ((v4 ^ (c1_vec & 7)) << 2), p1, ok1 ? 16 : 0);
    } else {
        #pragma unroll 1
        for (int c = int(warp); c < kV2Prefill128Cols; c += 16) {
            dst.q[(c << 5) + ((g ^ uint32_t(c & 7)) << 2) + t] =
                (c < count) ? __ldg(x_blk + size_t(row_map(c)) * size_t(words) + lane) : 0u;
        }
    }
    if (int(threadIdx.x) < kV2Prefill128Cols) {
        const int c = int(threadIdx.x);
        if (c < count) {
            const size_t sidx = size_t(row_map(c)) * size_t(nb) + size_t(b);
            tqllm_dev::cp_async_ca4(&dst.step[c], act.amax + sidx);
            tqllm_dev::cp_async_ca4(&dst.qsum[c], act.sum + sidx);
        } else {
            dst.step[c] = 0.f;
            dst.qsum[c] = 0;
        }
    }
    tqllm_dev::cp_async_commit();
#endif
}

template<int Code, class RowMap>
__device__ __forceinline__ void v2_mma128_smem_loop(
    const Mat & m, const A8Act & act, const RowMap & row_map, int count,
    int block_row0, uint32_t warp, uint32_t lane, V2Prefill128Smem & smem, float (&acc)[2][4][4]) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800 || TQLLM_SM70_PATH
    (void)m; (void)act; (void)row_map; (void)count; (void)block_row0;
    (void)warp; (void)lane; (void)smem; (void)acc;
    tqllm_dev::sm70::no_tensor_mma();
#else
    constexpr uint32_t tw = uint32_t(fitq_tile_words(Code));
    constexpr float kCentreShift = fitq_code_centre(uint8_t(Code)) - 128.f;
    const uint32_t t = lane & 3u;
    const int nb = m.cols >> 7;
    const int words = m.cols >> 2;
    const uint32_t nt = uint32_t(m.rows) >> 4;
    const size_t k_tile_stride = size_t(nt) * tw;
    const uint32_t dec_rt = warp >> 1;
    const uint32_t dec_half = warp & 1u;
    const uint32_t dec_row_tile = (uint32_t(block_row0) >> 4) + dec_rt;
    const uint32_t rt0 = (warp >> 2) << 1;
    const int col_base = int(warp & 3u) << 5;
    const uint32_t * w_base = static_cast<const uint32_t *>(m.p);
    const auto * x_base = reinterpret_cast<const uint32_t *>(act.q);
    const bool q_aligned16 = (reinterpret_cast<uintptr_t>(act.q) & 15u) == 0u;
    const WarpTileDecoder<Code> dec(lane);

    // Per-lane SMEM column offset for ldmatrix.x4 loading 8-col x 32-int8 B-tiles (2 ldsm per s-step).
    const uint32_t ld_r = lane & 7u;
    const uint32_t ld_h = (lane >> 3) & 1u;
    const uint32_t ld_col_off = uint32_t(col_base + int((lane >> 4) << 3) + int(ld_r)) << 5;

    // Prologue: stage block 0 activations via cp.async + 4-way load_raw / decode_loaded into stage 0.
    v2_stage_prefill128_block(act, x_base, q_aligned16, words, nb, row_map, count, warp, lane, 0, smem.pipe.act[0]);
    {
        const uint32_t * wp = w_base + (size_t(dec_half) * nt + dec_row_tile) * tw;
        uint32_t cw[4], fw[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) dec.load_raw(wp + size_t(s << 1) * k_tile_stride, lane, cw[s], fw[s]);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t q_lo, q_hi;
            dec.decode_loaded(cw[s], fw[s], q_lo, q_hi);
            smem.pipe.w[0][s][dec_rt][dec_half][lane] = make_uint2(q_lo, q_hi);
        }
    }
    tqllm_dev::cp_async_wait<0>();
    __syncthreads();

    for (int b = 0; b < nb; ++b) {
        const int cur = b & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (b + 1) < nb;

        // 1. Launch block b+1 activation cp.async + 4-way weight __ldg loads before MMA for full MLP.
        uint32_t n_cw[4], n_fw[4];
        if (has_next) {
            v2_stage_prefill128_block(
                act, x_base, q_aligned16, words, nb, row_map, count, warp, lane, b + 1, smem.pipe.act[nxt]);
            const uint32_t * wp = w_base + (size_t(((b + 1) << 3) + int(dec_half)) * nt + dec_row_tile) * tw;
            #pragma unroll
            for (int s = 0; s < 4; ++s) dec.load_raw(wp + size_t(s << 1) * k_tile_stride, lane, n_cw[s], n_fw[s]);
        }

        // 2. Interleave block b's Tensor Core MMA with block b+1's weight decode_loaded into stage nxt.
        const uint32_t * ld_base = smem.pipe.act[cur].q + ld_col_off;
        int dot[2][4][4] = {};
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (col_base < count) {
                const uint32_t s_off = ((uint32_t(s << 1) | ld_h) ^ ld_r) << 2;
                uint32_t b01[4], b23[4];
                tqllm_dev::ldsm<4, false>(b01, ld_base + s_off);
                tqllm_dev::ldsm<4, false>(b23, ld_base + 512u + s_off);
                #pragma unroll
                for (int ri = 0; ri < 2; ++ri) {
                    const uint2 w_lo = smem.pipe.w[cur][s][rt0 + uint32_t(ri)][0][lane];
                    const uint2 w_hi = smem.pipe.w[cur][s][rt0 + uint32_t(ri)][1][lane];
                    fitq_mma_s8(dot[ri][0], w_lo.x, w_lo.y, w_hi.x, w_hi.y, b01[0], b01[1]);
                    fitq_mma_s8(dot[ri][1], w_lo.x, w_lo.y, w_hi.x, w_hi.y, b01[2], b01[3]);
                    fitq_mma_s8(dot[ri][2], w_lo.x, w_lo.y, w_hi.x, w_hi.y, b23[0], b23[1]);
                    fitq_mma_s8(dot[ri][3], w_lo.x, w_lo.y, w_hi.x, w_hi.y, b23[2], b23[3]);
                }
            }
            if (has_next) {
                uint32_t q_lo, q_hi;
                dec.decode_loaded(n_cw[s], n_fw[s], q_lo, q_hi);
                smem.pipe.w[nxt][s][dec_rt][dec_half][lane] = make_uint2(q_lo, q_hi);
            }
        }
        if (col_base < count) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ce = col_base + (j << 3) + int(2u * t);
                const float2 step2 = *reinterpret_cast<const float2 *>(&smem.pipe.act[cur].step[ce]);
                const int2 qsum2 = *reinterpret_cast<const int2 *>(&smem.pipe.act[cur].qsum[ce]);
                const float ct0 = __fmul_rn(kCentreShift, float(qsum2.x));
                const float ct1 = __fmul_rn(kCentreShift, float(qsum2.y));
                #pragma unroll
                for (int ri = 0; ri < 2; ++ri) {
                    acc[ri][j][0] = __fadd_rn(acc[ri][j][0], __fmul_rn(__fsub_rn(float(dot[ri][j][0]), ct0), step2.x));
                    acc[ri][j][2] = __fadd_rn(acc[ri][j][2], __fmul_rn(__fsub_rn(float(dot[ri][j][2]), ct0), step2.x));
                    acc[ri][j][1] = __fadd_rn(acc[ri][j][1], __fmul_rn(__fsub_rn(float(dot[ri][j][1]), ct1), step2.y));
                    acc[ri][j][3] = __fadd_rn(acc[ri][j][3], __fmul_rn(__fsub_rn(float(dot[ri][j][3]), ct1), step2.y));
                }
            }
        }
        if (has_next) {
            tqllm_dev::cp_async_wait<0>();
            __syncthreads();
        }
    }
    __syncthreads();
#endif
}

struct V2DenseStore4 {
    void * out;
    int token0, rows;
    A8OutMode mode;
    __device__ __forceinline__ void operator()(int c, int r0, const float (&v)[4]) const {
        v2_store_dense_out4(out, size_t(token0 + c) * size_t(rows) + size_t(r0), v, mode);
    }
};

struct V2ExpertStore4 {
    void * values;
    const int * assignments;
    int rows;
    bool bf16;
    __device__ __forceinline__ void operator()(int c, int r0, const float (&v)[4]) const {
        v2_store_vec4(values, size_t(assignments[c]) * size_t(rows) + size_t(r0), v, bf16);
    }
};

template<class StoreCol>
__device__ __forceinline__ void v2_epilogue128_from_acc(
    const FitqSlot & h, const float * __restrict__ scales, int block_row0,
    const float (&acc)[2][4][4], int count, uint32_t warp, uint32_t lane,
    V2Prefill128Smem & smem, const StoreCol & store_col) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800 || TQLLM_SM70_PATH
    (void)h; (void)scales; (void)block_row0; (void)acc; (void)count;
    (void)warp; (void)lane; (void)smem; (void)store_col;
    tqllm_dev::sm70::no_tensor_mma();
#else
    const uint32_t rw = warp >> 2;
    const uint32_t cw = warp & 3u;
    const uint32_t rt0 = rw << 1;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const bool has_rot_out = h.rot_out_log2 != 0u;
    const float gain = has_rot_out ? kV2Gain128 : 1.f;
    const int r0 = block_row0 + (int(lane) << 2);

    for (int hp = 0; hp < 2; ++hp) {
        const int col_start = hp << 6;
        if (col_start >= count) break;
        const int pass_cols = min(64, count - col_start);
        if (int(cw >> 1) == hp) {
            const int c_off = int(cw & 1u) << 5;
            #pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const int local_r = int(rt0 + ri) * 16 + int(g);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c_local = c_off + (j << 3) + int(2u * t);
                    float * dest = smem.dots + c_local * kV2PrefillSmemStride + local_r;
                    dest[0] = acc[ri][j][0];
                    dest[8] = acc[ri][j][2];
                    dest[kV2PrefillSmemStride] = acc[ri][j][1];
                    dest[kV2PrefillSmemStride + 8] = acc[ri][j][3];
                }
            }
        }
        __syncthreads();
        const float4 sc = *reinterpret_cast<const float4 *>(scales + r0);
        const float unit = h.unit;
        const float4 sc_eff = make_float4(
            __fmul_rn(__fmul_rn(unit, sc.x), gain), __fmul_rn(__fmul_rn(unit, sc.y), gain),
            __fmul_rn(__fmul_rn(unit, sc.z), gain), __fmul_rn(__fmul_rn(unit, sc.w), gain));
        const uint32_t out_nib = has_rot_out
            ? ((uint32_t(__ldg(out_signs(h) + (r0 >> 3))) >> (r0 & 4)) & 0x0Fu)
            : 0u;
        for (int c_local = int(warp); c_local < pass_cols; c_local += 16) {
            const int c = col_start + c_local;
            const float4 d4 = *reinterpret_cast<const float4 *>(
                smem.dots + c_local * kV2PrefillSmemStride + (int(lane) << 2));
            float v[4] = {
                __fmul_rn(d4.x, sc_eff.x), __fmul_rn(d4.y, sc_eff.y),
                __fmul_rn(d4.z, sc_eff.z), __fmul_rn(d4.w, sc_eff.w),
            };
            if (has_rot_out) {
                fwht_warp_128(v[0], v[1], v[2], v[3], int(lane));
                v2_apply_sign_nib(v, out_nib);
            }
            store_col(c, r0, v);
        }
        if (hp == 0 && count > 64) __syncthreads();
    }
#endif
}

} // namespace tqllm::fitq
