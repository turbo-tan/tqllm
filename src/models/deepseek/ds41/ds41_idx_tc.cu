#include "ds41_kernels.cuh"
#include "ds41_fp4_kv.cuh"
#include "common.cuh"
#include "device_caps.hpp"

#include <algorithm>
#include <cstdint>

namespace tqllm_cuda {
namespace {

constexpr int kIdxTcHeads = 32;
constexpr int kIdxTcDim = 128;
constexpr int kIdxTcBlock = 8;
constexpr int kIdxTcWarps = 4;
// Dynamic SMEM for k_idx_score_tc_f16_t4_masked (0 B static SMEM, 16B-aligned = 49,424 B, 2 CTAs/SM on 100 KB SMs):
// iq_s[4][32][128] (32,768 B) + ik_s[2][32][128] (16,384 B) + s_act[128] (256 B) + s_warp_cnt[4] (16 B).
constexpr size_t kMaskedSmemBytes =
    size_t(4 * kIdxTcHeads + 2 * 32) * size_t(kIdxTcDim) * sizeof(__half) +
    128u * sizeof(uint16_t) + 4u * sizeof(int);
static_assert((kMaskedSmemBytes % 16u) == 0u, "kMaskedSmemBytes must be 16-byte aligned");

#if !TQLLM_SM70_PATH

constexpr int kIdxTcLd = 136;  // +8 halfs padding eliminates 32-bank conflicts on ldmatrix (k_idx_score_tc_fp4)

__device__ __forceinline__ float idx_clamp_h16(float v) {
    return fminf(fmaxf(v, -65504.0f), 65504.0f);
}

// XOR-swizzled 128-half row offset: zero 32-bank conflicts for 16B cp.async and ldmatrix.x4 without padding bytes,
// keeping the 4-token double-buffered tile inside 48 KB (2 CTAs/SM on sm_80+).
__device__ __forceinline__ int idx_swiz_c8(int row, int c8) {
    return (c8 ^ (row & 7)) << 3;
}
__device__ __forceinline__ int idx_swiz_c4(int row, int c4) {
    return (c4 ^ ((row & 7) << 1)) << 2;
}

__device__ __forceinline__ void idx_load_iq_warp(const float * __restrict__ iq, const float * __restrict__ iw,
                                                 __half (&iq_w)[kIdxTcHeads][kIdxTcDim],
                                                 int t, int lane, int group,
                                                 float & iw0, float & iw1, float & iw2, float & iw3) {
    const float4 * iq_f4 = reinterpret_cast<const float4 *>(iq + size_t(t) * kIdxTcHeads * kIdxTcDim);
    #pragma unroll 4
    for (int i = lane; i < (kIdxTcHeads * kIdxTcDim) / 4; i += 32) {
        const int r = i >> 5;
        const int c4 = i & 31;
        const float4 f = iq_f4[i];
        __half2 * dst = reinterpret_cast<__half2 *>(&iq_w[r][idx_swiz_c4(r, c4)]);
        dst[0] = __floats2half2_rn(idx_clamp_h16(f.x), idx_clamp_h16(f.y));
        dst[1] = __floats2half2_rn(idx_clamp_h16(f.z), idx_clamp_h16(f.w));
    }
    const float * iw_t = iw + size_t(t) * kIdxTcHeads;
    iw0 = iw_t[group];
    iw1 = iw_t[group + 8];
    iw2 = iw_t[group + 16];
    iw3 = iw_t[group + 24];
}

__device__ __forceinline__ void idx_emit_block_f32(const float (&d0)[4], const float (&d1)[4],
                                                   float iw0, float iw1, float iw2, float iw3,
                                                   int group, int tg, float * out_b, int left) {
    float acc_even = 0.0f, acc_odd = 0.0f;
    if (d0[0] > 0.0f) acc_even = __fmaf_rn(d0[0], iw0, acc_even);
    if (d0[2] > 0.0f) acc_even = __fmaf_rn(d0[2], iw1, acc_even);
    if (d1[0] > 0.0f) acc_even = __fmaf_rn(d1[0], iw2, acc_even);
    if (d1[2] > 0.0f) acc_even = __fmaf_rn(d1[2], iw3, acc_even);
    if (d0[1] > 0.0f) acc_odd  = __fmaf_rn(d0[1], iw0, acc_odd);
    if (d0[3] > 0.0f) acc_odd  = __fmaf_rn(d0[3], iw1, acc_odd);
    if (d1[1] > 0.0f) acc_odd  = __fmaf_rn(d1[1], iw2, acc_odd);
    if (d1[3] > 0.0f) acc_odd  = __fmaf_rn(d1[3], iw3, acc_odd);
    acc_even += __shfl_xor_sync(0xffffffffu, acc_even, 16);
    acc_odd  += __shfl_xor_sync(0xffffffffu, acc_odd, 16);
    acc_even += __shfl_xor_sync(0xffffffffu, acc_even, 8);
    acc_odd  += __shfl_xor_sync(0xffffffffu, acc_odd, 8);
    acc_even += __shfl_xor_sync(0xffffffffu, acc_even, 4);
    acc_odd  += __shfl_xor_sync(0xffffffffu, acc_odd, 4);
    if (group == 0) {
        const int k_even = 2 * tg;
        if (k_even < left) out_b[k_even] = acc_even;
        if (k_even + 1 < left) out_b[k_even + 1] = acc_odd;
    }
}

template <int N_BLK>
__device__ __forceinline__ void idx_mma_swiz(const __half (&iq_w)[kIdxTcHeads][kIdxTcDim],
                                             const __half (&ik_st)[32][kIdxTcDim],
                                             int ik_row0, int lane,
                                             float (&d0)[N_BLK][4], float (&d1)[N_BLK][4]) {
    static_assert(N_BLK == 1 || N_BLK == 2 || N_BLK == 4);
    const int r_a = lane & 15;
    const int c8_a_off = (lane >> 4) & 1;
    const int r_b = (N_BLK == 1) ? (lane & 7) : (((lane & 16) ? 8 : 0) + (lane & 7));
    const int c8_b_off = (lane >> 3) & 1;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int col_a = idx_swiz_c8(r_a, ks * 2 + c8_a_off);
        const int col_b = idx_swiz_c8(r_b, ks * 2 + c8_b_off);
        uint32_t a0[4], a1[4];
        tqllm_dev::ldsm<4, false>(a0, &iq_w[r_a][col_a]);
        if constexpr (N_BLK == 4) {
            uint32_t bv0[4], bv1[4];
            tqllm_dev::ldsm<4, false>(bv0, &ik_st[ik_row0 + r_b][col_b]);
            tqllm_dev::mma_f16(d0[0], a0[0], a0[1], a0[2], a0[3], bv0[0], bv0[1]);
            tqllm_dev::mma_f16(d0[1], a0[0], a0[1], a0[2], a0[3], bv0[2], bv0[3]);
            tqllm_dev::ldsm<4, false>(a1, &iq_w[16 + r_a][col_a]);
            tqllm_dev::mma_f16(d1[0], a1[0], a1[1], a1[2], a1[3], bv0[0], bv0[1]);
            tqllm_dev::mma_f16(d1[1], a1[0], a1[1], a1[2], a1[3], bv0[2], bv0[3]);
            tqllm_dev::ldsm<4, false>(bv1, &ik_st[ik_row0 + 16 + r_b][col_b]);
            tqllm_dev::mma_f16(d0[2], a0[0], a0[1], a0[2], a0[3], bv1[0], bv1[1]);
            tqllm_dev::mma_f16(d0[3], a0[0], a0[1], a0[2], a0[3], bv1[2], bv1[3]);
            tqllm_dev::mma_f16(d1[2], a1[0], a1[1], a1[2], a1[3], bv1[0], bv1[1]);
            tqllm_dev::mma_f16(d1[3], a1[0], a1[1], a1[2], a1[3], bv1[2], bv1[3]);
        } else if constexpr (N_BLK == 2) {
            uint32_t bv[4];
            tqllm_dev::ldsm<4, false>(a1, &iq_w[16 + r_a][col_a]);
            tqllm_dev::ldsm<4, false>(bv, &ik_st[ik_row0 + r_b][col_b]);
            tqllm_dev::mma_f16(d0[0], a0[0], a0[1], a0[2], a0[3], bv[0], bv[1]);
            tqllm_dev::mma_f16(d1[0], a1[0], a1[1], a1[2], a1[3], bv[0], bv[1]);
            tqllm_dev::mma_f16(d0[1], a0[0], a0[1], a0[2], a0[3], bv[2], bv[3]);
            tqllm_dev::mma_f16(d1[1], a1[0], a1[1], a1[2], a1[3], bv[2], bv[3]);
        } else {
            uint32_t bv[2];
            tqllm_dev::ldsm<4, false>(a1, &iq_w[16 + r_a][col_a]);
            tqllm_dev::ldsm<2, false>(bv, &ik_st[ik_row0 + r_b][col_b]);
            tqllm_dev::mma_f16(d0[0], a0[0], a0[1], a0[2], a0[3], bv[0], bv[1]);
            tqllm_dev::mma_f16(d1[0], a1[0], a1[1], a1[2], a1[3], bv[0], bv[1]);
        }
    }
}

// Positive E8M0 power-of-two scale (2^(e - 127)) to exact FP16 for normal ik ranges (clamped to 65504.0h for e > 142;
// note 6 * 2^(e - 127) exceeds FP16 max above e = 140, far beyond normalized indexer keys).
__device__ __forceinline__ __half decode_e8m0_pos_h(uint8_t e) {
    uint16_t bits = 0u;
    if (e >= 113u && e <= 142u) {
        bits = uint16_t((uint32_t(e) - 112u) << 10);
    } else if (e >= 103u && e < 113u) {
        bits = uint16_t(1u << (uint32_t(e) - 103u));
    } else if (e > 142u) {
        bits = 0x7bffu;  // 65504.0h
    }
    return *reinterpret_cast<const __half *>(&bits);
}

#endif

// Tensor Core FP16 MMA indexer scoring for idx_h == 32, idx_d == 128, cand_blk_size == 8, FP4 E2M1xE8M0 ik & iq:
// Both E2M1xE8M0 inputs have <= 3 mantissa bits and are exact in FP16 across normal activation ranges; mma.m16n8k16
// accumulates in FP32. Each CTA stages iq[t, 32, 128] once into shared memory and walks `blocks_per_warp` 8-key
// candidate blocks per warp, skipping masked-out blocks with zero MMA work.
__global__ void __launch_bounds__(128, 4) k_idx_score_tc_fp4(
        const float * __restrict__ iq, const float * __restrict__ iw, const void * __restrict__ ik_cache,
        const uint8_t * __restrict__ cand_blk_in, float * __restrict__ scores, bool use_cand_mask,
        int ratio, int pos0, int max_valid_stride, int max_blocks_stride, int blocks_per_warp,
        const int * __restrict__ d_pos) {
#if TQLLM_SM70_PATH
    __trap();  // mma.m16n8k16 and ldmatrix require sm_80+; host routes via has_mma_m16n8().
#else
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tg = lane & 3;
    const int t = blockIdx.y;
    const int p0 = d_pos ? *d_pos : pos0;
    const int valid_len = (p0 + t + 1) / ratio;
    const int blocks_per_cta = kIdxTcWarps * blocks_per_warp;
    const int b_cta = int(blockIdx.x) * blocks_per_cta;
    if (b_cta * kIdxTcBlock >= valid_len) return;

    __shared__ __half iq_s[kIdxTcHeads][kIdxTcLd];               // 8,704 B
    __shared__ __half ik_s[kIdxTcWarps][kIdxTcBlock][kIdxTcLd];  // 8,704 B

    const float4 * iq_f4 = reinterpret_cast<const float4 *>(iq + size_t(t) * kIdxTcHeads * kIdxTcDim);
    #pragma unroll
    for (int i = tid; i < (kIdxTcHeads * kIdxTcDim) / 4; i += kIdxTcWarps * 32) {
        const int r = i >> 5;
        const int c = (i & 31) * 4;
        const float4 f = iq_f4[i];
        __half2 * dst = reinterpret_cast<__half2 *>(&iq_s[r][c]);
        dst[0] = __floats2half2_rn(idx_clamp_h16(f.x), idx_clamp_h16(f.y));
        dst[1] = __floats2half2_rn(idx_clamp_h16(f.z), idx_clamp_h16(f.w));
    }

    const float * iw_t = iw + size_t(t) * kIdxTcHeads;
    const float iw0 = iw_t[group];
    const float iw1 = iw_t[group + 8];
    const float iw2 = iw_t[group + 16];
    const float iw3 = iw_t[group + 24];

    const uint32_t m = lane & 7u;
    const uint32_t mag = m <= 1u ? (m ? 0x3800u : 0u) : (0x3800u + (m << 9));
    const uint32_t e2m1_lut = ((lane & 8u) << 12) | mag;
    __syncthreads();

    constexpr size_t kIkFp4RowBytes = ds41_fp4_row_bytes(kIdxTcDim, 32);
    const int k_loc = lane >> 2;
    const int blk = lane & 3;
    const int r_a = lane & 15;
    const int c_a = (lane & 16) ? 8 : 0;
    const int r_b = lane & 7;
    const int c_b = (lane & 8) ? 8 : 0;

    for (int bi = 0; bi < blocks_per_warp; ++bi) {
        const int b = b_cta + bi * kIdxTcWarps + warp;
        const int first = b * kIdxTcBlock;
        const int left = valid_len - first;
        if (left <= 0) break;

        float * out_b = scores + size_t(t) * max_valid_stride + first;
        if (use_cand_mask && (b >= max_blocks_stride || !cand_blk_in[size_t(t) * max_blocks_stride + b])) {
            if (lane < kIdxTcBlock && lane < left) out_b[lane] = -INFINITY;
            continue;
        }

        const size_t row = size_t(first) + (k_loc < left ? size_t(k_loc) : 0u);
        const uint8_t * row_p = static_cast<const uint8_t *>(ik_cache) + row * kIkFp4RowBytes;
        const uint4 nib4 = reinterpret_cast<const uint4 *>(row_p)[blk];
        const uint8_t eb = row_p[(kIdxTcDim / 2) + blk];
        const bool normal_e = (eb >= 103u && eb <= 140u);
        const __half2 sc = normal_e ? __half2half2(decode_e8m0_pos_h(eb)) : __floats2half2_rn(0.0f, 0.0f);
        const float sc_f = normal_e ? 0.0f : ds41_decode_e8m0_f32(eb);
        const uint32_t words[4] = {nib4.x, nib4.y, nib4.z, nib4.w};
        __half2 * dst = reinterpret_cast<__half2 *>(&ik_s[warp][k_loc][blk * 32]);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = words[w];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t byte = (v >> (j * 8)) & 0xffu;
                const uint32_t h0_b = __shfl_sync(0xffffffffu, e2m1_lut, int(byte & 0xfu), 16);
                const uint32_t h1_b = __shfl_sync(0xffffffffu, e2m1_lut, int((byte >> 4) & 0xfu), 16);
                const uint32_t packed = h0_b | (h1_b << 16);
                const __half2 h2 = *reinterpret_cast<const __half2 *>(&packed);
                if (normal_e) {
                    dst[w * 4 + j] = __hmul2(h2, sc);
                } else {
                    const float2 f2 = __half22float2(h2);
                    dst[w * 4 + j] = __floats2half2_rn(idx_clamp_h16(f2.x * sc_f), idx_clamp_h16(f2.y * sc_f));
                }
            }
        }
        __syncwarp();

        float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int col_k = ks * 16;
            uint32_t a0[4], a1[4], bv[2];
            tqllm_dev::ldsm<4, false>(a0, &iq_s[r_a][col_k + c_a]);
            tqllm_dev::ldsm<4, false>(a1, &iq_s[16 + r_a][col_k + c_a]);
            tqllm_dev::ldsm<2, false>(bv, &ik_s[warp][r_b][col_k + c_b]);
            tqllm_dev::mma_f16(d0, a0[0], a0[1], a0[2], a0[3], bv[0], bv[1]);
            tqllm_dev::mma_f16(d1, a1[0], a1[1], a1[2], a1[3], bv[0], bv[1]);
        }

        idx_emit_block_f32(d0, d1, iw0, iw1, iw2, iw3, group, tg, out_b, left);
        __syncwarp();
    }
#endif
}

__global__ void __launch_bounds__(128, 4) k_dequant_ik_fp4_to_f16(
        const void * __restrict__ ik_cache, __half * __restrict__ ik_f16, int n_rows) {
#if TQLLM_SM70_PATH
    __trap();
#else
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t row_base = (size_t(blockIdx.x) * 4u + size_t(warp)) * 8u;
    if (row_base >= size_t(n_rows)) return;
    const int k_loc = lane >> 2;
    const int blk = lane & 3;
    const size_t row = min(row_base + size_t(k_loc), size_t(n_rows - 1));
    const uint32_t m = lane & 7u;
    const uint32_t mag = m <= 1u ? (m ? 0x3800u : 0u) : (0x3800u + (m << 9));
    const uint32_t e2m1_lut = ((lane & 8u) << 12) | mag;
    constexpr size_t kIkFp4RowBytes = ds41_fp4_row_bytes(kIdxTcDim, 32);
    const uint8_t * row_p = static_cast<const uint8_t *>(ik_cache) + row * kIkFp4RowBytes;
    const uint4 nib4 = reinterpret_cast<const uint4 *>(row_p)[blk];
    const uint8_t eb = row_p[(kIdxTcDim / 2) + blk];
    const bool normal_e = (eb >= 103u && eb <= 140u);
    const __half2 sc = normal_e ? __half2half2(decode_e8m0_pos_h(eb)) : __floats2half2_rn(0.0f, 0.0f);
    const float sc_f = normal_e ? 0.0f : ds41_decode_e8m0_f32(eb);
    const uint32_t words[4] = {nib4.x, nib4.y, nib4.z, nib4.w};
    __half2 * dst = reinterpret_cast<__half2 *>(ik_f16 + row * size_t(kIdxTcDim) + blk * 32);
    const bool write_ok = (row_base + size_t(k_loc)) < size_t(n_rows);
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t v = words[w];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t byte = (v >> (j * 8)) & 0xffu;
            const uint32_t h0_b = __shfl_sync(0xffffffffu, e2m1_lut, int(byte & 0xfu), 16);
            const uint32_t h1_b = __shfl_sync(0xffffffffu, e2m1_lut, int((byte >> 4) & 0xfu), 16);
            const uint32_t packed = h0_b | (h1_b << 16);
            const __half2 h2 = *reinterpret_cast<const __half2 *>(&packed);
            const __half2 out_h2 = normal_e
                ? __hmul2(h2, sc)
                : [&]() {
                      const float2 f2 = __half22float2(h2);
                      return __floats2half2_rn(idx_clamp_h16(f2.x * sc_f), idx_clamp_h16(f2.y * sc_f));
                  }();
            if (write_ok) dst[w * 4 + j] = out_h2;
        }
    }
#endif
}

// Unmasked 4-token TC indexer scoring on pre-dequantized FP16 ik_f16:
// - XOR-swizzled 128-half shared layout fits 4 tokens + 2-stage 32-key cp.async ring in exact 48 KB (2 CTAs/SM).
// - Grid maps blockIdx.x = token tile, blockIdx.y = key chunk so concurrent CTAs stream the same ik_f16 slice from L2.
// - Dynamic groups_per_cta (up to 64 = 2048 keys/CTA) cuts iq_s HBM reloads by up to 16x vs 4-group CTAs.
__global__ void __launch_bounds__(128, 2) k_idx_score_tc_f16_t4_unmasked(
        const float * __restrict__ iq, const float * __restrict__ iw, const __half * __restrict__ ik_f16,
        float * __restrict__ scores, int ratio, int pos0, int max_valid_stride, int groups_per_cta, int T) {
#if TQLLM_SM70_PATH
    __trap();
#else
    alignas(16) __shared__ __half iq_s[4][kIdxTcHeads][kIdxTcDim];  // 32,768 B
    alignas(16) __shared__ __half ik_s[2][32][kIdxTcDim];           // 16,384 B -> 49,152 B exact (2 CTAs/SM)

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tg = lane & 3;
    const int t0 = int(blockIdx.x) * 4;
    const int t_last = min(T - 1, t0 + 3);
    const int max_vl_cta = (pos0 + t_last + 1) / ratio;
    const int b_cta = int(blockIdx.y) * groups_per_cta * 4;
    if (b_cta * kIdxTcBlock >= max_vl_cta) return;

    const int g_end = min(groups_per_cta, (max_vl_cta - b_cta * kIdxTcBlock + 31) / 32);

    const int r_ld = tid >> 4;
    const int c8_ld = tid & 15;
    const int col_s_ld = idx_swiz_c8(r_ld, c8_ld);
    const int col_g_ld = c8_ld << 3;
    auto prefetch_group = [&](int g, int st) {
        const int first0 = (b_cta + g * 4) * kIdxTcBlock;
        #pragma unroll
        for (int bk = 0; bk < 4; ++bk) {
            const int row = min(first0 + bk * kIdxTcBlock + r_ld, max_vl_cta - 1);
            tqllm_dev::cp_async_cg16(&ik_s[st][bk * kIdxTcBlock + r_ld][col_s_ld],
                                     ik_f16 + size_t(row) * size_t(kIdxTcDim) + col_g_ld);
        }
        tqllm_dev::cp_async_commit();
    };
    prefetch_group(0, 0);

    const int t = t0 + warp;
    float iw0 = 0.0f, iw1 = 0.0f, iw2 = 0.0f, iw3 = 0.0f;
    if (t < T) idx_load_iq_warp(iq, iw, iq_s[warp], t, lane, group, iw0, iw1, iw2, iw3);

    const int valid_len = (t < T) ? ((pos0 + t + 1) / ratio) : 0;
    float * score_row = (t < T) ? (scores + size_t(t) * max_valid_stride) : nullptr;

    for (int g = 0; g < g_end; ++g) {
        const int st = g & 1;
        if (g + 1 < g_end) {
            prefetch_group(g + 1, st ^ 1);
            tqllm_dev::cp_async_wait<1>();
        } else {
            tqllm_dev::cp_async_wait<0>();
        }
        __syncthreads();

        const int first0 = (b_cta + g * 4) * kIdxTcBlock;
        if (t < T && first0 < valid_len) {
            float d0[4][4] = {}, d1[4][4] = {};
            idx_mma_swiz<4>(iq_s[warp], ik_s[st], 0, lane, d0, d1);
            const int rem = valid_len - first0;
            #pragma unroll
            for (int bk = 0; bk < 4; ++bk) {
                if (rem > bk * kIdxTcBlock) {
                    idx_emit_block_f32(d0[bk], d1[bk], iw0, iw1, iw2, iw3, group, tg,
                                       score_row + first0 + bk * kIdxTcBlock, min(kIdxTcBlock, rem - bk * kIdxTcBlock));
                }
            }
        }
        __syncthreads();
    }
#endif
}

// Masked 4-token TC indexer scoring on pre-dequantized FP16 ik_f16:
// - Walks candidate blocks in 128-block windows and compacts only blocks active for >= 1 of the 4 tokens
//   into a 256-byte shared table (window-relative offset + 4-bit token mask), eliminating per-4-block atomicOr
//   barriers and skipping empty windows/CTAs with zero iq_s load (lazy iq load on first active window).
// - When SKIP_INF is true (caller's k_idx_topk masks unwritten blocks on fallback), skips dead -INFINITY writes.
template <bool SKIP_INF>
__global__ void __launch_bounds__(128, 2) k_idx_score_tc_f16_t4_masked(
        const float * __restrict__ iq, const float * __restrict__ iw, const __half * __restrict__ ik_f16,
        const uint8_t * __restrict__ cand_blk_in, float * __restrict__ scores,
        int ratio, int pos0, int max_valid_stride, int max_blocks_stride, int blocks_per_cta, int T) {
#if TQLLM_SM70_PATH
    __trap();
#else
    extern __shared__ __align__(16) __half smem[];
    __half (*iq_s)[kIdxTcHeads][kIdxTcDim] = reinterpret_cast<__half (*)[kIdxTcHeads][kIdxTcDim]>(smem);
    __half (*ik_s)[32][kIdxTcDim] = reinterpret_cast<__half (*)[32][kIdxTcDim]>(smem + 4 * kIdxTcHeads * kIdxTcDim);
    uint16_t * s_act = reinterpret_cast<uint16_t *>(smem + (4 * kIdxTcHeads + 2 * 32) * kIdxTcDim);
    int * s_warp_cnt = reinterpret_cast<int *>(s_act + 128);

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tg = lane & 3;
    const int t0 = int(blockIdx.x) * 4;
    const int t_last = min(T - 1, t0 + 3);
    const int max_vl_cta = (pos0 + t_last + 1) / ratio;
    const int b_start = int(blockIdx.y) * blocks_per_cta;
    const int nb_cta = (max_vl_cta + kIdxTcBlock - 1) / kIdxTcBlock;
    const int b_end = min(b_start + blocks_per_cta, nb_cta);
    if (b_start >= b_end) return;

    const int t = t0 + warp;
    const int valid_len = (t < T) ? ((pos0 + t + 1) / ratio) : 0;
    float * score_row = (t < T) ? (scores + size_t(t) * max_valid_stride) : nullptr;
    float iw0 = 0.0f, iw1 = 0.0f, iw2 = 0.0f, iw3 = 0.0f;
    bool iq_loaded = false;

    const int r_ld = tid >> 4;
    const int c8_ld = tid & 15;
    const int col_s_ld = idx_swiz_c8(r_ld, c8_ld);
    const int col_g_ld = c8_ld << 3;

    const int ntok = min(4, T - t0);
    for (int wb = b_start; wb < b_end; wb += 128) {
        const int b = wb + tid;
        uint8_t tmask = 0u;
        if (b < b_end && b < max_blocks_stride) {
            #pragma unroll
            for (int tw = 0; tw < 4; ++tw) {
                if (tw < ntok && b * kIdxTcBlock < ((pos0 + t0 + tw + 1) / ratio) &&
                    cand_blk_in[size_t(t0 + tw) * max_blocks_stride + b]) {
                    tmask |= uint8_t(1u << tw);
                }
            }
        }
        const unsigned m = __ballot_sync(0xffffffffu, tmask != 0u);
        const int lane_off = __popc(m & ((1u << lane) - 1u));
        if (lane == 0) s_warp_cnt[warp] = __popc(m);
        __syncthreads();
        int woff = 0, n_act = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < warp) woff += s_warp_cnt[w];
            n_act += s_warp_cnt[w];
        }
        if (tmask != 0u) s_act[woff + lane_off] = uint16_t(tid | (int(tmask) << 8));
        if constexpr (!SKIP_INF) {
            if (t < T) {
                const int b_lim = min(b_end, wb + 128);
                for (int bb = wb + (lane >> 2); bb < b_lim; bb += 8) {
                    const int first = bb * kIdxTcBlock;
                    if (first >= valid_len) break;
                    if (bb >= max_blocks_stride || !cand_blk_in[size_t(t) * max_blocks_stride + bb]) {
                        const int k0 = first + (lane & 3) * 2;
                        if (k0 < valid_len) score_row[k0] = -INFINITY;
                        if (k0 + 1 < valid_len) score_row[k0 + 1] = -INFINITY;
                    }
                }
            }
        }
        __syncthreads();
        if (n_act == 0) continue;

        const int ng = (n_act + 3) >> 2;
        auto prefetch_act = [&](int gi, int st) {
            const int base = gi * 4;
            #pragma unroll
            for (int bk = 0; bk < 4; ++bk) {
                const int b_i = wb + int(s_act[min(base + bk, n_act - 1)] & 0xffu);
                const int row = min(b_i * kIdxTcBlock + r_ld, max_vl_cta - 1);
                tqllm_dev::cp_async_cg16(&ik_s[st][bk * kIdxTcBlock + r_ld][col_s_ld],
                                         ik_f16 + size_t(row) * size_t(kIdxTcDim) + col_g_ld);
            }
            tqllm_dev::cp_async_commit();
        };
        prefetch_act(0, 0);

        if (!iq_loaded) {
            if (t < T) idx_load_iq_warp(iq, iw, iq_s[warp], t, lane, group, iw0, iw1, iw2, iw3);
            iq_loaded = true;
        }

        for (int gi = 0; gi < ng; ++gi) {
            const int st = gi & 1;
            if (gi + 1 < ng) {
                prefetch_act(gi + 1, st ^ 1);
                tqllm_dev::cp_async_wait<1>();
            } else {
                tqllm_dev::cp_async_wait<0>();
            }
            __syncthreads();

            if (t < T) {
                const int base = gi * 4;
                const uint16_t es[4] = {
                    (base + 0 < n_act) ? s_act[base + 0] : uint16_t(0u),
                    (base + 1 < n_act) ? s_act[base + 1] : uint16_t(0u),
                    (base + 2 < n_act) ? s_act[base + 2] : uint16_t(0u),
                    (base + 3 < n_act) ? s_act[base + 3] : uint16_t(0u),
                };
                const uint16_t wbit = uint16_t(1u << (warp + 8));
                const bool acts[4] = {
                    (es[0] & wbit) != 0u, (es[1] & wbit) != 0u,
                    (es[2] & wbit) != 0u, (es[3] & wbit) != 0u,
                };
                if (acts[0] && acts[1] && acts[2] && acts[3]) {
                    float d0[4][4] = {}, d1[4][4] = {};
                    idx_mma_swiz<4>(iq_s[warp], ik_s[st], 0, lane, d0, d1);
                    #pragma unroll
                    for (int bk = 0; bk < 4; ++bk) {
                        const int fb = (wb + int(es[bk] & 0xffu)) * kIdxTcBlock;
                        idx_emit_block_f32(d0[bk], d1[bk], iw0, iw1, iw2, iw3, group, tg,
                                           score_row + fb, min(kIdxTcBlock, valid_len - fb));
                    }
                } else {
                    #pragma unroll
                    for (int pair = 0; pair < 2; ++pair) {
                        const bool pa = acts[pair * 2], pb = acts[pair * 2 + 1];
                        if (pa && pb) {
                            float d0[2][4] = {}, d1[2][4] = {};
                            idx_mma_swiz<2>(iq_s[warp], ik_s[st], pair * 16, lane, d0, d1);
                            const int fa = (wb + int(es[pair * 2] & 0xffu)) * kIdxTcBlock;
                            const int fb = (wb + int(es[pair * 2 + 1] & 0xffu)) * kIdxTcBlock;
                            idx_emit_block_f32(d0[0], d1[0], iw0, iw1, iw2, iw3, group, tg,
                                               score_row + fa, min(kIdxTcBlock, valid_len - fa));
                            idx_emit_block_f32(d0[1], d1[1], iw0, iw1, iw2, iw3, group, tg,
                                               score_row + fb, min(kIdxTcBlock, valid_len - fb));
                        } else if (pa || pb) {
                            const int bk = pair * 2 + (pa ? 0 : 1);
                            const uint16_t eb = pa ? es[pair * 2] : es[pair * 2 + 1];
                            float d0[1][4] = {}, d1[1][4] = {};
                            idx_mma_swiz<1>(iq_s[warp], ik_s[st], bk * kIdxTcBlock, lane, d0, d1);
                            const int fb = (wb + int(eb & 0xffu)) * kIdxTcBlock;
                            idx_emit_block_f32(d0[0], d1[0], iw0, iw1, iw2, iw3, group, tg,
                                               score_row + fb, min(kIdxTcBlock, valid_len - fb));
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
#endif
}

template <bool SKIP_INF>
bool launch_masked_tc_f16(const float * iq, const float * iw, const __half * ik_f16,
                          const uint8_t * cand_blk_in, float * scores,
                          int ratio, int pos0, int max_valid_stride, int max_blocks_stride,
                          int blocks_per_cta, int T, dim3 grid, cudaStream_t s) {
    // Avoid calling cudaFuncSetAttribute during CUDA graph capture; fall back to static-SMEM k_idx_score_tc_fp4.
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return false;
    static tqllm_dev::PerDevice opt_in;
    opt_in.once([] {
        tqllm_dev::set_dyn_smem(k_idx_score_tc_f16_t4_masked<SKIP_INF>, kMaskedSmemBytes,
                                "ds41_idx_score_tc_f16_t4_masked");
    });
    k_idx_score_tc_f16_t4_masked<SKIP_INF><<<grid, 128, kMaskedSmemBytes, s>>>(
        iq, iw, ik_f16, cand_blk_in, scores,
        ratio, pos0, max_valid_stride, max_blocks_stride, blocks_per_cta, T);
    return true;
}

}  // namespace

bool ds41_dequant_ik_fp4_to_f16(const void * ik_cache, __half * ik_f16, int n_rows, int idx_d, cudaStream_t s) {
    const bool aligned16 = (reinterpret_cast<uintptr_t>(ik_cache) & 15) == 0 &&
                           (reinterpret_cast<uintptr_t>(ik_f16) & 15) == 0;
    if (idx_d != kIdxTcDim || n_rows <= 0 || !aligned16 || !tqllm::has_mma_m16n8()) return false;
    k_dequant_ik_fp4_to_f16<<<unsigned((n_rows + 31) / 32), 128, 0, s>>>(ik_cache, ik_f16, n_rows);
    return true;
}

bool ds41_idx_score_tc_fp4(const float * iq, const float * iw, const void * ik_cache,
                           const uint8_t * cand_blk_in, float * scores,
                           int idx_h, int idx_d, int cand_blk_size, bool use_cand_mask,
                           int ratio, int pos0, int max_valid, int max_valid_stride,
                           int max_blocks_stride, int T, cudaStream_t s, const int * d_pos,
                           const __half * ik_f16, bool skip_masked_writes) {
    const bool aligned16 = (reinterpret_cast<uintptr_t>(iq) & 15) == 0 &&
                           (reinterpret_cast<uintptr_t>(ik_cache) & 15) == 0;
    if (idx_h != kIdxTcHeads || idx_d != kIdxTcDim || cand_blk_size != kIdxTcBlock ||
        max_valid <= 0 || T <= 0 || T > 65535 || !aligned16 || !tqllm::has_mma_m16n8() ||
        (use_cand_mask && !cand_blk_in))
        return false;
    const int nb_max = (max_valid + kIdxTcBlock - 1) / kIdxTcBlock;
    if (ik_f16 != nullptr && !d_pos && T >= 4 && (reinterpret_cast<uintptr_t>(ik_f16) & 15) == 0) {
        const int grid_tok = (T + 3) / 4;
        const int min_key_grid = std::max(1, (512 + grid_tok - 1) / grid_tok);
        if (!use_cand_mask) {
            const int total_g = (nb_max + 3) / 4;
            int groups_per_cta = std::clamp((total_g + min_key_grid - 1) / min_key_grid, 4, 64);
            groups_per_cta = std::max(groups_per_cta, (total_g + 65534) / 65535);
            const int grid_key = (total_g + groups_per_cta - 1) / groups_per_cta;
            k_idx_score_tc_f16_t4_unmasked<<<dim3(unsigned(grid_tok), unsigned(grid_key)), 128, 0, s>>>(
                iq, iw, ik_f16, scores, ratio, pos0, max_valid_stride, groups_per_cta, T);
            return true;
        }
        if (tqllm_dev::smem_optin() >= kMaskedSmemBytes) {
            int blocks_per_cta = ((nb_max + min_key_grid - 1) / min_key_grid + 127) & ~127;
            blocks_per_cta = std::clamp(blocks_per_cta, 128, 256);
            blocks_per_cta = std::max(blocks_per_cta, ((nb_max + 65534) / 65535 + 127) & ~127);
            const int grid_key = (nb_max + blocks_per_cta - 1) / blocks_per_cta;
            const dim3 grid{unsigned(grid_tok), unsigned(grid_key)};
            const bool launched = skip_masked_writes
                ? launch_masked_tc_f16<true>(iq, iw, ik_f16, cand_blk_in, scores, ratio, pos0,
                                             max_valid_stride, max_blocks_stride, blocks_per_cta, T, grid, s)
                : launch_masked_tc_f16<false>(iq, iw, ik_f16, cand_blk_in, scores, ratio, pos0,
                                              max_valid_stride, max_blocks_stride, blocks_per_cta, T, grid, s);
            if (launched) return true;
        }
    }
    const int blocks_per_warp = (T <= 4) ? 1 : 4;
    const int blocks_per_cta = kIdxTcWarps * blocks_per_warp;
    const dim3 grid(unsigned((nb_max + blocks_per_cta - 1) / blocks_per_cta), unsigned(T));
    k_idx_score_tc_fp4<<<grid, kIdxTcWarps * 32, 0, s>>>(
        iq, iw, ik_cache, cand_blk_in, scores, use_cand_mask,
        ratio, pos0, max_valid_stride, max_blocks_stride, blocks_per_warp, d_pos);
    return true;
}

}  // namespace tqllm_cuda
