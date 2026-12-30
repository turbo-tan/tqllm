// Native AMD ROCm/HIP wave32 FP16 WMMA DeepSeek-V4.1 Lightning Indexer scoring & FP4 key dequantization.
// Zero #ifdef __GFX11__ / __GFX12__ branching inside kernels: all arch-specific WMMA layouts live in hip_wmma.cuh.
#include "device_caps.hpp"
#include "ds41_fp4_hip.cuh"
#include "ds41_fp4_kv.cuh"
#include "ds41_kernels.cuh"
#include "hip_wmma.cuh"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>

namespace tqllm_cuda {
namespace {

namespace wmma = tqllm_hip::wmma;
namespace ds41_hip = tqllm_hip::ds41;

constexpr int kIdxTcHeads = 32;
constexpr int kIdxTcDim = 128;
constexpr int kIdxTcBlock = 8;
constexpr int kIdxTcLd = 136;  // +8 halfs padding (272 B/row, 16B aligned, 0% bank conflicts on ds_load_b128)
constexpr size_t kIkFp4RowBytes = ds41_fp4_row_bytes(kIdxTcDim, 32);

// Positive E8M0 power-of-two scale (2^(e - 127)) to exact FP16 for normal ik ranges (e in [103, 140]).
__device__ __forceinline__ __half decode_e8m0_pos_h(uint8_t e) {
    const uint16_t bits = (e >= 113u) ? uint16_t((uint32_t(e) - 112u) << 10)
                                      : uint16_t(1u << (uint32_t(e) - 103u));
    return *reinterpret_cast<const __half *>(&bits);
}

// Decode one 32-element FP4 E2M1xE8M0 indexer block (16 packed bytes + 1 E8M0 scale) into four uint4 (32 halfs).
// Non-normal scales (including E8M0 253..255 overflow) saturate to [-65504, 65504] matching CUDA ds41_idx_tc.cu.
__device__ __forceinline__ void dequant_ik_blk32_to_u4(uint4 nib4, uint8_t eb, uint4 (&out4)[4]) {
    const bool normal_e = (eb >= 103u && eb <= 140u);
    const __half2 sc = normal_e ? __half2half2(decode_e8m0_pos_h(eb)) : __floats2half2_rn(0.0f, 0.0f);
    const float sc_f = normal_e ? 0.0f : ds41_decode_e8m0_f32(eb);
    const uint32_t words[4] = {nib4.x, nib4.y, nib4.z, nib4.w};
    auto decode_pair = [&](uint32_t byte) -> uint32_t {
        const uint32_t p = ds41_hip::e2m1_f16x2(byte, byte >> 4);
        const __half2 h2 = *reinterpret_cast<const __half2 *>(&p);
        __half2 r;
        if (normal_e) {
            r = __hmul2(h2, sc);
        } else {
            const float2 f2 = __half22float2(h2);
            r = __floats2half2_rn(wmma::clamp_f16_sat(f2.x * sc_f), wmma::clamp_f16_sat(f2.y * sc_f));
        }
        return *reinterpret_cast<const uint32_t *>(&r);
    };
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t v = words[w];
        out4[w] = make_uint4(decode_pair(v), decode_pair(v >> 8), decode_pair(v >> 16), decode_pair(v >> 24));
    }
}

// Load 16 heads (wh*16 .. wh*16+15) x 128 dims of iq[t] into registers (8 FP16 WMMA A-fragments) + 8 iw weights.
__device__ __forceinline__ void load_iq_iw_half_wave(
    const float * __restrict__ iq, const float * __restrict__ iw,
    int t, int wh, uint32_t lane, wmma::F16Frag (&q_reg)[8], float (&iw_reg)[wmma::kAccRegs]) {
    const int r_lane = wmma::out_b_idx(lane);
    const float * iq_row = iq + (size_t(t) * kIdxTcHeads + size_t(wh * 16 + r_lane)) * kIdxTcDim;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        q_reg[ks] = wmma::load_f16_frag_from_f32_sat(iq_row + ks * 16, lane);
    }
    const float * iw_t = iw + size_t(t) * kIdxTcHeads + wh * 16;
#pragma unroll
    for (int i = 0; i < wmma::kAccRegs; ++i) {
        iw_reg[i] = iw_t[wmma::out_a_idx(lane, i)];
    }
}

// Reduce one 16-head x 16-key FP32 WMMA accumulator via ReLU + iw-weighted sum across both halves of wave32.
// Works identically on RDNA3 (even/odd head split) and RDNA4 (low8/high8 head split): shfl_xor(16) sums all 16 heads.
__device__ __forceinline__ float reduce_16h_relu_sum(wmma::F32Acc acc, const float (&iw_reg)[wmma::kAccRegs]) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < wmma::kAccRegs; ++i) {
        if (acc[i] > 0.0f) sum = fmaf(acc[i], iw_reg[i], sum);
    }
    sum += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, sum, 16);
    return sum;
}

__global__ void __launch_bounds__(256) k_dequant_ik_fp4_to_f16(
    const void * __restrict__ ik_cache, __half * __restrict__ ik_f16, int n_rows) {
    const int tid = int(threadIdx.x);
    const size_t row = size_t(blockIdx.x) * 64u + size_t(tid >> 2);
    if (row >= size_t(n_rows)) return;
    const int blk = tid & 3;
    const uint8_t * row_p = static_cast<const uint8_t *>(ik_cache) + row * kIkFp4RowBytes;
    const uint4 nib4 = reinterpret_cast<const uint4 *>(row_p)[blk];
    const uint8_t eb = row_p[(kIdxTcDim / 2) + blk];
    uint4 out4[4];
    dequant_ik_blk32_to_u4(nib4, eb, out4);
    uint4 * dst = reinterpret_cast<uint4 *>(ik_f16 + row * size_t(kIdxTcDim) + size_t(blk * 32));
#pragma unroll
    for (int w = 0; w < 4; ++w) dst[w] = out4[w];
}

// Unmasked 4-token wave32 FP16 WMMA indexer scoring on pre-dequantized FP16 ik_f16:
//   - 256 threads (8 waves = 4 tokens x 2 waves/token), Q held in registers (zero iq_s LDS).
//   - Stages 64 keys per step into ik_s[64][136] (17,408 B) + s_red[4][64] (1,024 B) = 18 KiB static LDS.
//   - Processes 64 keys as two 32-key passes (acc0/acc1) so VGPRs stay low with 0 scratch spills on gfx11 & gfx12.
__global__ void __launch_bounds__(256) k_idx_score_wmma_f16_t4_unmasked(
    const float * __restrict__ iq, const float * __restrict__ iw, const __half * __restrict__ ik_f16,
    float * __restrict__ scores, int ratio, int pos0, int max_valid, int max_valid_stride,
    int groups_per_cta, int T) {
    alignas(16) __shared__ uint16_t ik_s[64][kIdxTcLd];  // 17,408 B
    alignas(16) __shared__ float s_red[4][64];           //  1,024 B -> 18,432 B (18 KiB)

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const uint32_t lane = uint32_t(tid) & 31u;
    const int r_lane = wmma::out_b_idx(lane);
    const int tok_loc = warp >> 1;
    const int wh = warp & 1;

    const int t0 = int(blockIdx.x) * 4;
    const int t_last = min(T - 1, t0 + 3);
    const int max_vl_cta = int(min<int64_t>(int64_t(max_valid), (int64_t(pos0) + int64_t(t_last) + 1) / ratio));
    const int64_t k_cta = int64_t(blockIdx.y) * int64_t(groups_per_cta) * 64;
    if (k_cta >= int64_t(max_vl_cta)) return;

    const int g_end = min(groups_per_cta, int((int64_t(max_vl_cta) - k_cta + 63) / 64));
    const int t = t0 + tok_loc;
    const bool t_valid = (t < T);
    const int valid_len = t_valid ? int(min<int64_t>(int64_t(max_valid), (int64_t(pos0) + int64_t(t) + 1) / ratio)) : 0;
    float * score_row = t_valid ? (scores + size_t(t) * size_t(max_valid_stride)) : nullptr;

    wmma::F16Frag q_reg[8];
    float iw_reg[wmma::kAccRegs];
    if (t_valid && int64_t(valid_len) > k_cta) {
        load_iq_iw_half_wave(iq, iw, t, wh, lane, q_reg, iw_reg);
    }

    const int r_base = tid >> 4;   // 0..15
    const int c8 = (tid & 15) << 3;
    const auto * ik_u16 = reinterpret_cast<const uint16_t *>(ik_f16);

    for (int g = 0; g < g_end; ++g) {
        const int64_t first0 = k_cta + int64_t(g) * 64;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r_loc = s * 16 + r_base;
            const int64_t row = min<int64_t>(first0 + r_loc, int64_t(max_vl_cta - 1));
            *reinterpret_cast<uint4 *>(&ik_s[r_loc][c8]) =
                *reinterpret_cast<const uint4 *>(ik_u16 + size_t(row) * size_t(kIdxTcDim) + size_t(c8));
        }
        __syncthreads();

        float own0 = 0.0f, own1 = 0.0f, own2 = 0.0f, own3 = 0.0f;
        const bool tok_active = t_valid && first0 < int64_t(valid_len);
        if (tok_active) {
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const int k_off = half * 32;
                wmma::F32Acc acc0 = wmma::zero_f32();
                wmma::F32Acc acc1 = wmma::zero_f32();
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const wmma::F16Frag fk0 = wmma::load_f16_frag_row(&ik_s[k_off + r_lane][ks * 16], lane);
                    const wmma::F16Frag fk1 = wmma::load_f16_frag_row(&ik_s[k_off + 16 + r_lane][ks * 16], lane);
                    acc0 = wmma::mma_f16(q_reg[ks], fk0, acc0);
                    acc1 = wmma::mma_f16(q_reg[ks], fk1, acc1);
                }
                const float s0 = reduce_16h_relu_sum(acc0, iw_reg);
                const float s1 = reduce_16h_relu_sum(acc1, iw_reg);
                if (wh == 1) {
                    if (lane < 16u) {
                        s_red[tok_loc][k_off + int(lane)] = s0;
                        s_red[tok_loc][k_off + 16 + int(lane)] = s1;
                    }
                } else if (half == 0) {
                    own0 = s0;
                    own1 = s1;
                } else {
                    own2 = s0;
                    own3 = s1;
                }
            }
        }
        __syncthreads();

        if (tok_active && wh == 0 && lane < 16u) {
            const int l = int(lane);
            if (first0 + l < int64_t(valid_len)) score_row[first0 + l] = own0 + s_red[tok_loc][l];
            if (first0 + 16 + l < int64_t(valid_len)) score_row[first0 + 16 + l] = own1 + s_red[tok_loc][16 + l];
            if (first0 + 32 + l < int64_t(valid_len)) score_row[first0 + 32 + l] = own2 + s_red[tok_loc][32 + l];
            if (first0 + 48 + l < int64_t(valid_len)) score_row[first0 + 48 + l] = own3 + s_red[tok_loc][48 + l];
        }
    }
}

// Masked 4-token wave32 FP16 WMMA indexer scoring on pre-dequantized FP16 ik_f16:
//   - 256 threads (8 waves = 4 tokens x 2 waves/token), static 9.3 KiB LDS (no dynamic SMEM, HIP-graph safe).
//   - Walks 128-block windows, compacts blocks active for >= 1 of the 4 tokens, lazy-loads Q on first active window,
//     and runs 16-key WMMA halves only for active pairs.
template <bool SKIP_INF>
__global__ void __launch_bounds__(256) k_idx_score_wmma_f16_t4_masked(
    const float * __restrict__ iq, const float * __restrict__ iw, const __half * __restrict__ ik_f16,
    const uint8_t * __restrict__ cand_blk_in, float * __restrict__ scores,
    int ratio, int pos0, int max_valid, int max_valid_stride, int max_blocks_stride,
    int blocks_per_cta, int T) {
    alignas(16) __shared__ uint16_t ik_s[32][kIdxTcLd];  // 8,704 B
    alignas(16) __shared__ float s_red[4][32];           //   512 B
    __shared__ uint16_t s_act[128];                      //   256 B
    __shared__ int s_warp_cnt[4];                        //    16 B -> 9,488 B static LDS

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const uint32_t lane = uint32_t(tid) & 31u;
    const int r_lane = wmma::out_b_idx(lane);
    const int tok_loc = warp >> 1;
    const int wh = warp & 1;

    const int t0 = int(blockIdx.x) * 4;
    const int t_last = min(T - 1, t0 + 3);
    const int max_vl_cta = int(min<int64_t>(int64_t(max_valid), (int64_t(pos0) + int64_t(t_last) + 1) / ratio));
    const int nb_cta = (max_vl_cta > 0) ? (1 + (max_vl_cta - 1) / kIdxTcBlock) : 0;
    const int b_start = int(blockIdx.y) * blocks_per_cta;
    const int b_end = min(b_start + blocks_per_cta, nb_cta);
    if (b_start >= b_end) return;

    const int t = t0 + tok_loc;
    const bool t_valid = (t < T);
    const int valid_len = t_valid ? int(min<int64_t>(int64_t(max_valid), (int64_t(pos0) + int64_t(t) + 1) / ratio)) : 0;
    float * score_row = t_valid ? (scores + size_t(t) * size_t(max_valid_stride)) : nullptr;
    const int ntok = min(4, T - t0);

    wmma::F16Frag q_reg[8];
    float iw_reg[wmma::kAccRegs];
    bool iq_loaded = false;

    const int r_base = tid >> 4;   // 0..15
    const int c8 = (tid & 15) << 3;
    const auto * ik_u16 = reinterpret_cast<const uint16_t *>(ik_f16);
    const int t_lane = (wh << 5) | int(lane);  // 0..63 per token

    for (int wb = b_start; wb < b_end; wb += 128) {
        uint8_t tmask = 0u;
        int lane_off = 0;
        if (tid < 128) {
            const int b = wb + tid;
            if (b < b_end && b < max_blocks_stride) {
#pragma unroll
                for (int tw = 0; tw < 4; ++tw) {
                    if (tw < ntok) {
                        const int vl_tw = int(min<int64_t>(int64_t(max_valid), (int64_t(pos0) + int64_t(t0 + tw) + 1) / ratio));
                        if (int64_t(b) * kIdxTcBlock < int64_t(vl_tw) &&
                            cand_blk_in[size_t(t0 + tw) * size_t(max_blocks_stride) + size_t(b)] != 0u) {
                            tmask |= uint8_t(1u << tw);
                        }
                    }
                }
            }
            const uint32_t m = tqllm_hip::ballot(tqllm_hip::kWave32Mask, tmask != 0u);
            lane_off = __popc(m & ((1u << lane) - 1u));
            if (lane == 0u) s_warp_cnt[warp] = __popc(m);
        }
        __syncthreads();

        int woff = 0;
        int n_act = 0;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < warp) woff += s_warp_cnt[w];
            n_act += s_warp_cnt[w];
        }
        if (tid < 128 && tmask != 0u) {
            s_act[woff + lane_off] = uint16_t(tid | (int(tmask) << 8));
        }
        if constexpr (!SKIP_INF) {
            if (t_valid) {
                const int b_lim = min(b_end, wb + 128);
                for (int bb = wb + (t_lane >> 3); bb < b_lim; bb += 8) {
                    const int64_t first = int64_t(bb) * kIdxTcBlock;
                    if (first >= int64_t(valid_len)) break;
                    if (bb >= max_blocks_stride ||
                        cand_blk_in[size_t(t) * size_t(max_blocks_stride) + size_t(bb)] == 0u) {
                        const int64_t k_idx = first + (t_lane & 7);
                        if (k_idx < int64_t(valid_len)) score_row[k_idx] = -INFINITY;
                    }
                }
            }
        }
        __syncthreads();
        if (n_act == 0) continue;

        if (!iq_loaded) {
            if (t_valid) load_iq_iw_half_wave(iq, iw, t, wh, lane, q_reg, iw_reg);
            iq_loaded = true;
        }

        const int ng = (n_act + 3) >> 2;
        const uint16_t tbit = uint16_t(1u << (tok_loc + 8));
        for (int gi = 0; gi < ng; ++gi) {
            const int base = gi * 4;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int r_loc = s * 16 + r_base;  // 0..31
                const int bk = r_loc >> 3;          // 0..3
                const int b_i = wb + int(s_act[min(base + bk, n_act - 1)] & 0xffu);
                const int64_t row = min<int64_t>(int64_t(b_i) * kIdxTcBlock + (r_loc & 7), int64_t(max_vl_cta - 1));
                *reinterpret_cast<uint4 *>(&ik_s[r_loc][c8]) =
                    *reinterpret_cast<const uint4 *>(ik_u16 + size_t(row) * size_t(kIdxTcDim) + size_t(c8));
            }
            __syncthreads();

            uint16_t e0 = 0u, e1 = 0u, e2 = 0u, e3 = 0u;
            bool a0 = false, a1 = false, a2 = false, a3 = false;
            float own0 = 0.0f, own1 = 0.0f;
            if (t_valid) {
                e0 = (base + 0 < n_act) ? s_act[base + 0] : uint16_t(0u);
                e1 = (base + 1 < n_act) ? s_act[base + 1] : uint16_t(0u);
                e2 = (base + 2 < n_act) ? s_act[base + 2] : uint16_t(0u);
                e3 = (base + 3 < n_act) ? s_act[base + 3] : uint16_t(0u);
                a0 = (e0 & tbit) != 0u;
                a1 = (e1 & tbit) != 0u;
                a2 = (e2 & tbit) != 0u;
                a3 = (e3 & tbit) != 0u;

                if (a0 || a1) {
                    wmma::F32Acc acc = wmma::zero_f32();
#pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        const wmma::F16Frag fk = wmma::load_f16_frag_row(&ik_s[r_lane][ks * 16], lane);
                        acc = wmma::mma_f16(q_reg[ks], fk, acc);
                    }
                    const float s0 = reduce_16h_relu_sum(acc, iw_reg);
                    if (wh == 1) {
                        if (lane < 16u) s_red[tok_loc][int(lane)] = s0;
                    } else {
                        own0 = s0;
                    }
                }
                if (a2 || a3) {
                    wmma::F32Acc acc = wmma::zero_f32();
#pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        const wmma::F16Frag fk = wmma::load_f16_frag_row(&ik_s[16 + r_lane][ks * 16], lane);
                        acc = wmma::mma_f16(q_reg[ks], fk, acc);
                    }
                    const float s1 = reduce_16h_relu_sum(acc, iw_reg);
                    if (wh == 1) {
                        if (lane < 16u) s_red[tok_loc][16 + int(lane)] = s1;
                    } else {
                        own1 = s1;
                    }
                }
            }
            __syncthreads();

            if (t_valid && wh == 0 && lane < 16u) {
                const int l = int(lane);
                const int k_in = l & 7;
                if (l < 8) {
                    if (a0) {
                        const int64_t dst_k = int64_t(wb + int(e0 & 0xffu)) * kIdxTcBlock + k_in;
                        if (dst_k < int64_t(valid_len)) score_row[dst_k] = own0 + s_red[tok_loc][l];
                    }
                    if (a2) {
                        const int64_t dst_k = int64_t(wb + int(e2 & 0xffu)) * kIdxTcBlock + k_in;
                        if (dst_k < int64_t(valid_len)) score_row[dst_k] = own1 + s_red[tok_loc][16 + l];
                    }
                } else {
                    if (a1) {
                        const int64_t dst_k = int64_t(wb + int(e1 & 0xffu)) * kIdxTcBlock + k_in;
                        if (dst_k < int64_t(valid_len)) score_row[dst_k] = own0 + s_red[tok_loc][l];
                    }
                    if (a3) {
                        const int64_t dst_k = int64_t(wb + int(e3 & 0xffu)) * kIdxTcBlock + k_in;
                        if (dst_k < int64_t(valid_len)) score_row[dst_k] = own1 + s_red[tok_loc][16 + l];
                    }
                }
            }
        }
    }
}

// On-the-fly FP4 E2M1xE8M0 wave32 FP16 WMMA indexer scoring (supports T = 1..65535, d_pos != nullptr, HIP graphs):
//   - 64 threads (2 waves = 1 token), 16 keys (2 candidate blocks) decoded 1:1 per step into ik_s[16][136] (4.3 KiB LDS).
//   - Skips completely masked pairs with zero FP4 decode and zero WMMA; lazy-loads Q on first active pair.
__global__ void __launch_bounds__(64) k_idx_score_wmma_fp4(
    const float * __restrict__ iq, const float * __restrict__ iw, const void * __restrict__ ik_cache,
    const uint8_t * __restrict__ cand_blk_in, float * __restrict__ scores, bool use_cand_mask,
    bool skip_masked_writes, int ratio, int pos0, int max_valid, int max_valid_stride,
    int max_blocks_stride, int pairs_per_cta, const int * __restrict__ d_pos) {
    alignas(16) __shared__ uint16_t ik_s[16][kIdxTcLd];  // 4,352 B
    alignas(16) __shared__ float s_red[16];              //    64 B -> 4,416 B

    const int tid = int(threadIdx.x);
    const int wh = tid >> 5;
    const uint32_t lane = uint32_t(tid) & 31u;
    const int r_lane = wmma::out_b_idx(lane);
    const int t = int(blockIdx.y);

    const int64_t p_tok = int64_t(d_pos ? *d_pos : pos0) + int64_t(t);
    const int valid_len = (p_tok >= 0) ? int(min<int64_t>(int64_t(max_valid), (p_tok + 1) / ratio)) : 0;
    const int b_cta = int(blockIdx.x) * pairs_per_cta * 2;
    if (int64_t(b_cta) * kIdxTcBlock >= int64_t(valid_len)) return;

    float * score_row = scores + size_t(t) * size_t(max_valid_stride);
    const int k_loc = tid >> 2;  // 0..15
    const int blk = tid & 3;     // 0..3

    wmma::F16Frag q_reg[8];
    float iw_reg[wmma::kAccRegs];
    bool iq_loaded = false;

    for (int pi = 0; pi < pairs_per_cta; ++pi) {
        const int b0 = b_cta + pi * 2;
        const int b1 = b0 + 1;
        const int64_t first0 = int64_t(b0) * kIdxTcBlock;
        if (first0 >= int64_t(valid_len)) break;

        const bool has1 = (first0 + kIdxTcBlock < int64_t(valid_len));
        const bool active0 = !use_cand_mask ||
            (b0 < max_blocks_stride && cand_blk_in[size_t(t) * size_t(max_blocks_stride) + size_t(b0)] != 0u);
        const bool active1 = has1 && (!use_cand_mask ||
            (b1 < max_blocks_stride && cand_blk_in[size_t(t) * size_t(max_blocks_stride) + size_t(b1)] != 0u));

        if (!skip_masked_writes) {
            if (!active0 && tid < kIdxTcBlock && first0 + tid < int64_t(valid_len)) {
                score_row[first0 + tid] = -INFINITY;
            }
            if (has1 && !active1 && tid >= kIdxTcBlock && tid < 16 && first0 + tid < int64_t(valid_len)) {
                score_row[first0 + tid] = -INFINITY;
            }
        }
        if (!active0 && !active1) continue;

        if (!iq_loaded) {
            load_iq_iw_half_wave(iq, iw, t, wh, lane, q_reg, iw_reg);
            iq_loaded = true;
        }

        const int64_t row = first0 + k_loc;
        const bool row_active = (k_loc < kIdxTcBlock ? active0 : active1) && (row < int64_t(valid_len));
        uint4 * dst = reinterpret_cast<uint4 *>(&ik_s[k_loc][blk * 32]);
        if (row_active) {
            const uint8_t * row_p = static_cast<const uint8_t *>(ik_cache) + size_t(row) * kIkFp4RowBytes;
            const uint4 nib4 = reinterpret_cast<const uint4 *>(row_p)[blk];
            const uint8_t eb = row_p[(kIdxTcDim / 2) + blk];
            uint4 out4[4];
            dequant_ik_blk32_to_u4(nib4, eb, out4);
#pragma unroll
            for (int w = 0; w < 4; ++w) dst[w] = out4[w];
        } else {
            const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int w = 0; w < 4; ++w) dst[w] = zero;
        }
        __syncthreads();

        wmma::F32Acc acc = wmma::zero_f32();
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const wmma::F16Frag fk = wmma::load_f16_frag_row(&ik_s[r_lane][ks * 16], lane);
            acc = wmma::mma_f16(q_reg[ks], fk, acc);
        }
        const float sum = reduce_16h_relu_sum(acc, iw_reg);
        if (wh == 1 && lane < 16u) s_red[int(lane)] = sum;
        __syncthreads();

        if (wh == 0 && lane < 16u) {
            const int l = int(lane);
            const bool keep = (l < kIdxTcBlock) ? active0 : active1;
            if (keep && first0 + l < int64_t(valid_len)) {
                score_row[first0 + l] = sum + s_red[l];
            }
        }
    }
}

}  // namespace

bool ds41_dequant_ik_fp4_to_f16(const void * ik_cache, __half * ik_f16, int n_rows, int idx_d, cudaStream_t s) {
    if (!tqllm::has_bf16() || !ik_cache || !ik_f16 || idx_d != kIdxTcDim || n_rows <= 0) return false;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(ik_cache) & 15u) == 0 &&
                           (reinterpret_cast<uintptr_t>(ik_f16) & 15u) == 0;
    if (!aligned16) return false;
    const uint64_t gx = uint64_t(n_rows - 1) / 64u + 1u;
    if (gx * 256u > uint64_t(std::numeric_limits<uint32_t>::max())) return false;
    k_dequant_ik_fp4_to_f16<<<unsigned(gx), 256, 0, s>>>(ik_cache, ik_f16, n_rows);
    tqllm_hip::check_launch("ds41_dequant_ik_fp4_to_f16");
    return true;
}

bool ds41_idx_score_tc_fp4(const float * iq, const float * iw, const void * ik_cache,
                           const uint8_t * cand_blk_in, float * scores,
                           int idx_h, int idx_d, int cand_blk_size, bool use_cand_mask,
                           int ratio, int pos0, int max_valid, int max_valid_stride,
                           int max_blocks_stride, int T, cudaStream_t s, const int * d_pos,
                           const __half * ik_f16, bool skip_masked_writes) {
    if (!tqllm::has_bf16()) return false;
    if (!iq || !iw || !scores || idx_h != kIdxTcHeads || idx_d != kIdxTcDim || cand_blk_size != kIdxTcBlock ||
        ratio <= 0 || max_valid <= 0 || max_valid_stride < max_valid || T <= 0 || T > 65535 ||
        (!d_pos && (pos0 < 0 || pos0 > INT_MAX - T)) ||
        (use_cand_mask && (!cand_blk_in || max_blocks_stride < 0))) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(iq) & 15u) != 0) return false;
    const int nb_max = int((int64_t(max_valid) + kIdxTcBlock - 1) / kIdxTcBlock);

    const bool use_ik_f16 = (ik_f16 != nullptr) && !d_pos && T >= 4 &&
                            ((reinterpret_cast<uintptr_t>(ik_f16) & 15u) == 0);
    if (use_ik_f16) {
        const int grid_tok = (T + 3) / 4;
        const int min_key_grid = std::max(1, (256 + grid_tok - 1) / grid_tok);
        if (!use_cand_mask) {
            const int total_g = int((int64_t(max_valid) + 63) / 64);
            int groups_per_cta = std::clamp((total_g + min_key_grid - 1) / min_key_grid, 2, 32);
            groups_per_cta = std::max(groups_per_cta, int((int64_t(total_g) + 65534) / 65535));
            const int grid_key = (total_g + groups_per_cta - 1) / groups_per_cta;
            k_idx_score_wmma_f16_t4_unmasked<<<dim3(unsigned(grid_tok), unsigned(grid_key)), 256, 0, s>>>(
                iq, iw, ik_f16, scores, ratio, pos0, max_valid, max_valid_stride, groups_per_cta, T);
            tqllm_hip::check_launch("ds41_idx_score_tc_fp4");
            return true;
        }
        int blocks_per_cta = ((nb_max + min_key_grid - 1) / min_key_grid + 127) & ~127;
        blocks_per_cta = std::clamp(blocks_per_cta, 128, 256);
        blocks_per_cta = std::max(blocks_per_cta, int(((int64_t(nb_max) + 65534) / 65535 + 127) & ~127));
        const int grid_key = (nb_max + blocks_per_cta - 1) / blocks_per_cta;
        const dim3 grid{unsigned(grid_tok), unsigned(grid_key)};
        if (skip_masked_writes) {
            k_idx_score_wmma_f16_t4_masked<true><<<grid, 256, 0, s>>>(
                iq, iw, ik_f16, cand_blk_in, scores, ratio, pos0, max_valid, max_valid_stride,
                max_blocks_stride, blocks_per_cta, T);
        } else {
            k_idx_score_wmma_f16_t4_masked<false><<<grid, 256, 0, s>>>(
                iq, iw, ik_f16, cand_blk_in, scores, ratio, pos0, max_valid, max_valid_stride,
                max_blocks_stride, blocks_per_cta, T);
        }
        tqllm_hip::check_launch("ds41_idx_score_tc_fp4");
        return true;
    }

    if (!ik_cache || (reinterpret_cast<uintptr_t>(ik_cache) & 15u) != 0) return false;
    const int total_pairs = (nb_max + 1) / 2;
    int pairs_per_cta = (T <= 4) ? 2 : 8;
    pairs_per_cta = std::max(pairs_per_cta, int((int64_t(total_pairs) + 65534) / 65535));
    const int grid_x = (total_pairs + pairs_per_cta - 1) / pairs_per_cta;
    k_idx_score_wmma_fp4<<<dim3(unsigned(grid_x), unsigned(T)), 64, 0, s>>>(
        iq, iw, ik_cache, cand_blk_in, scores, use_cand_mask, skip_masked_writes,
        ratio, pos0, max_valid, max_valid_stride, max_blocks_stride, pairs_per_cta, d_pos);
    tqllm_hip::check_launch("ds41_idx_score_tc_fp4");
    return true;
}

}  // namespace tqllm_cuda
