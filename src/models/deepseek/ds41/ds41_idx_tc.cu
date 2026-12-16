#include "ds41_kernels.cuh"
#include "ds41_fp4_kv.cuh"
#include "common.cuh"
#include "device_caps.hpp"

#include <climits>
#include <cstdint>

namespace tqllm_cuda {
namespace {

constexpr int kIdxTcHeads = 32;
constexpr int kIdxTcDim = 128;
constexpr int kIdxTcBlock = 8;
constexpr int kIdxTcLd = 136;  // +8 halfs padding eliminates 32-bank conflicts on ldmatrix
constexpr int kIdxTcWarps = 4;

#if !TQLLM_SM70_PATH

__device__ __forceinline__ float idx_clamp_h16(float v) {
    return fminf(fmaxf(v, -65504.0f), 65504.0f);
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
                if (__builtin_expect(normal_e, 1)) {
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
        __syncwarp();
    }
#endif
}

}  // namespace

bool ds41_idx_score_tc_fp4(const float * iq, const float * iw, const void * ik_cache,
                           const uint8_t * cand_blk_in, float * scores,
                           int idx_h, int idx_d, int cand_blk_size, bool use_cand_mask,
                           int ratio, int pos0, int max_valid, int max_valid_stride,
                           int max_blocks_stride, int T, cudaStream_t s, const int * d_pos) {
    const bool aligned16 = (reinterpret_cast<uintptr_t>(iq) & 15) == 0 &&
                           (reinterpret_cast<uintptr_t>(ik_cache) & 15) == 0;
    if (idx_h != kIdxTcHeads || idx_d != kIdxTcDim || cand_blk_size != kIdxTcBlock ||
        max_valid <= 0 || T <= 0 || T > 65535 || !aligned16 || !tqllm::has_mma_m16n8())
        return false;
    const int nb_max = (max_valid + kIdxTcBlock - 1) / kIdxTcBlock;
    const int blocks_per_warp = (T <= 4) ? 1 : 4;
    const int blocks_per_cta = kIdxTcWarps * blocks_per_warp;
    const dim3 grid(unsigned((nb_max + blocks_per_cta - 1) / blocks_per_cta), unsigned(T));
    k_idx_score_tc_fp4<<<grid, kIdxTcWarps * 32, 0, s>>>(
        iq, iw, ik_cache, cand_blk_in, scores, use_cand_mask,
        ratio, pos0, max_valid_stride, max_blocks_stride, blocks_per_warp, d_pos);
    return true;
}

}  // namespace tqllm_cuda
