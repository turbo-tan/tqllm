#pragma once
// DeepSeek-V4.1 CUDA kernel declarations (mHC lagged pre, RoPE/YaRN, FP8/FP4 activation rounding,
// compressor pair softmax, Engram gating, SqrtSoftplus MoE routing, clamped SwiGLU, indexer & sparse attention).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace tqllm_cuda {

// ---- ds41_kernels.cu ----

// Initialize lagged mHC pre weights: pre[t, 0] = 1, pre[t, 1..hc-1] = 0.
void ds41_init_pre(float * pre, int hc, int T, cudaStream_t s);

// Broadcast token embeddings src[T, H] across all hc streams into dst[T, hc, H].
void ds41_broadcast_embed(const float * src, float * dst, int hc, int H, int T, cudaStream_t s);

// out[t, d] = sum_{s=0}^{hc-1} pre[t, s] * h[t, s, d]
void ds41_hc_pre(const float * h, const float * pre, float * out, int hc, int H, int T, cudaStream_t s);

// Compute next sublayer mHC pre[T, hc], post[T, hc], comb[T, hc, hc] from unmodified h[T, hc, H]
// and raw_mix[T, (2+hc)*hc] = h @ hc_fn^T (or from precomputed h_ss_in[T] when non-null).
void ds41_hc_mixes(const float * h, const float * raw_mix, const float * scale, const float * base,
                   float * pre_out, float * post_out, float * comb_out,
                   int hc, int H, int iters, float rms_eps, float hc_eps, int T, cudaStream_t s,
                   const double * h_ss_in = nullptr);

// Fused mHC pre collapse + norm + h sum-of-squares for hc == 4, H <= 8192 (returns false to fall back).
bool ds41_hc_pre_rmsnorm_ss(const float * h, const float * pre, const float * norm_w,
                            float * x_out, __half * x_h_out, double * h_ss_out,
                            int hc, int H, float rms_eps, int T, cudaStream_t s);

// out[t, c, d] = post[t, c] * y[t, d] + sum_{r=0}^{hc-1} comb[t, r, c] * res[t, r, d] (safe in-place when out == res)
void ds41_hc_post(const float * y, const float * res, const float * post, const float * comb,
                  float * out, int hc, int H, int T, cudaStream_t s);

// Fused BF16 residual read + mHC post combine:
// out[t, c, d] = post[t, c] * y[t, d] + sum_{r=0}^{hc-1} comb[t, r, c] * float(res_bf16[t, r, d])
void ds41_hc_post_from_bf16(const float * y, const __nv_bfloat16 * res_bf16, const float * post,
                            const float * comb, float * out, int hc, int H, int T, cudaStream_t s);

// Apply forward or inverse RoPE on the tail [stride_d - rd, stride_d) of v[T, rows_per_tok, stride_d],
// using position pos0 + t * pos_step for token t (or *d_pos with optional div_ratio floor when d_pos != nullptr).
void ds41_rope_tail(float * v, int rows_per_tok, int stride_d, int rd, const float * freqs,
                    int pos0, int pos_step, bool inverse, int T, cudaStream_t s,
                    const int * d_pos = nullptr, int div_ratio = 0);

// OCP FP8 E4M3fn block-32 E8M0 activation rounding in place (width % 32 == 0).
void ds41_fp8_round(float * data, int rows, int width, cudaStream_t s);
// Fused OCP FP8 E4M3fn block-32 E8M0 activation rounding directly into FP16 output (width % 32 == 0).
void ds41_fp8_round_to_half(const float * in, __half * out, int rows, int width, cudaStream_t s);

// FP4 E2M1 activation rounding in place: e4m3_scale=true -> blk 16 E4M3; false -> blk 32 E8M0.
void ds41_fp4_round(float * data, int rows, int width, int blk, bool e4m3_scale, cudaStream_t s);

// Quantize and pack n_rows of ckv[n_rows, D] (E2M1 + blk-16 E4M3FN) and ik[n_rows, idx_d] (E2M1 + blk-32 E8M0)
// into compressed KV caches starting at row dst_row0 (or *d_pos / ratio when d_pos != nullptr).
void ds41_ckv_write_fp4(const float * ckv, const float * ik, void * ckv_dst, void * ik_dst,
                        int D, int idx_d, int dst_row0, int n_rows, cudaStream_t s,
                        const int * d_pos = nullptr, int ratio = 1);

// Pairwise softmax compression for ratio 2, starting with the pending token when has_pend is set.
void ds41_compress_pairs(const float * kvc, const float * sc, const float * pend_kvc, const float * pend_sc,
                         bool has_pend, float * out, int D, int T, cudaStream_t s);

// Engram gating and residual add on h[T, hc, H] from kv[T, hc + 1, H] (keys 0..hc-1, val hc) and egate[hc, H].
// Optional skip_tok[T] (non-zero for image tokens): leaves h untouched for skipped positions (gate = 0).
void ds41_engram_apply(float * h, const float * kv, const float * egate,
                       int hc, int H, float rms_eps, int T, cudaStream_t s,
                       const uint8_t * skip_tok = nullptr);

// Clamped SwiGLU (limit > 1e-6f clamps gate <= limit and up in [-limit, limit]).
void ds41_swiglu_clamp_f32_to_f32(const float * g, const float * u, float * out,
                                  int n, float limit, cudaStream_t s);
void ds41_swiglu_clamp_f32_to_half(const float * g, const float * u, __half * out,
                                   int n, float limit, cudaStream_t s);
// Fused scaled int32 gate/up -> clamped SwiGLU -> FP16 (shared_down stays FP16 for KLD accuracy).
void ds41_swiglu_clamp_i32_to_half(const int32_t * g, const int32_t * u, const float * sw_g, const float * sw_u,
                                   const float * sx_in, __half * out_h,
                                   int rows, int width, float limit, cudaStream_t s);

// Scale an FP32 buffer in place: x[i] *= scale.
void ds41_scale_f32(float * x, float scale, int n, cudaStream_t s);

// Scatter out[t * total_out + col_off + j] = in[t * width + j], j < width, t < T.
void ds41_scatter_cols(const float * in, int width, int total_out, int col_off, int T, float * out, cudaStream_t s);

// Gather half rows: dst[r, c] = src[row_ids[r], c] for r < rows, c < width.
void ds41_gather_rows_h(const __half * src, const int * row_ids, __half * dst, int rows, int width, cudaStream_t s);

// Scatter BF16 rows: dst[row_ids[r], c] = src[r, c] for r < rows, c < width.
void ds41_scatter_rows_bf16(const __nv_bfloat16 * src, const int * row_ids, __nv_bfloat16 * dst,
                            int rows, int width, cudaStream_t s);
void ds41_scatter_rows_f16_to_bf16(const __half * src, const int * row_ids, __nv_bfloat16 * dst,
                                   int rows, int width, cudaStream_t s);

// Weighted scatter-add BF16 expert rows into FP32 token accumulator:
// dst[asg_ids[r] / top_k, c] += weights[asg_ids[r]] * float(src[r, c]) for r < rows, c < width.
void ds41_weighted_scatter_add_bf16_f32(const __nv_bfloat16 * src, const int * asg_ids, const float * weights,
                                        float * dst, int rows, int width, int top_k, cudaStream_t s);
void ds41_weighted_scatter_add_f16_f32(const __half * src, const int * asg_ids, const float * weights,
                                       float * dst, int rows, int width, int top_k, cudaStream_t s);
void ds41_weighted_scatter_add_f16_f32_unique(const __half * src, const int * asg_ids, const float * weights,
                                              float * dst, int rows, int width, int top_k, cudaStream_t s);

// Bulk FP32 <-> BF16 conversions for compact super-window residual staging.
void ds41_f32_to_bf16(const float * src, __nv_bfloat16 * dst, size_t n, cudaStream_t s);
void ds41_bf16_to_f32(const __nv_bfloat16 * src, float * dst, size_t n, cudaStream_t s);

// Bit-pack/unpack 0/1 candidate block masks (8:1 VRAM savings across super-window layers).
void ds41_pack_cand_bits(const uint8_t * src, uint8_t * dst_bits, int rows, int src_stride, int dst_stride, cudaStream_t s);
void ds41_unpack_cand_bits(const uint8_t * src_bits, uint8_t * dst, int rows, int src_stride, int dst_stride, cudaStream_t s);

// ---- ds41_attn.cu ----

// Write kv[T, D] into ring[(pos0 + t) % ring_cap, D] (FP32 when !swa_fp16, clamped FP16 when swa_fp16).
void ds41_swa_write_ring(const float * kv, void * ring, int D, int ring_cap, int pos0, int T, cudaStream_t s,
                         bool swa_fp16 = false, const int * d_pos = nullptr);

// Write n_rows of ckv[n_rows, D] and ik[n_rows, idx_d] into caches starting at row dst_row0.
void ds41_ckv_write(const float * ckv, const float * ik, float * ckv_dst, float * ik_dst,
                    int D, int idx_d, int dst_row0, int n_rows, cudaStream_t s);

// Two-level indexer scoring, optional candidate-block selection / masking, and exact radix top-k selection.
// scores_scratch: [T, max_valid_stride] float; bmax_scratch: [T, bmax_stride] float (only when is_cand_src).
// cand_blk_in / cand_blk_out use row pitch max_blocks_stride; bmax_stride defaults to max_blocks_stride.
// Stays here on purpose; it is not the QSA selection of src/formats/kv/qsa_select.cu with other sizes:
//   score   sum over 32 heads of weight * relu(q . k) with signed weights, FP4 keys (or FP32 / FP16); QSA: 4 heads,
//           no weights, FP32 keys
//   key     scores may be negative and a masked key is -inf; QSA compares raw score bits, so a negative or masked key
//           would rank above every positive one (qsa_rules.hpp rejects such scores)
//   output  key ids in ascending order plus a count, for any top_k; QSA: (score, ~block) by falling score, at most 1,024.
//           The attention adds rows in id order, so another order changes the last bits of its output
//   mask    a candidate mask per block; scans only the kept blocks when they hold at least top_k keys above -inf (and
//           are at most 2,048 blocks), else the whole row; QSA has no mask and scans every complete block
// When skip_masked_writes is true on a masked non-candidate-source layer, masked-out entries in scores_scratch are left
// unwritten (k_idx_topk masks them on the fly if it falls back to full-row scan); callers must not read scores_scratch.
void ds41_indexer_select(const float * iq, const float * iw, const void * ik_cache,
                         const uint8_t * cand_blk_in, uint8_t * cand_blk_out,
                         int * topk_out, int * topk_count_out,
                         float * scores_scratch, float * bmax_scratch,
                         int idx_h, int idx_d, int top_k, int cand_blk_size, int cand_top_k_blocks,
                         bool is_cand_src, bool use_cand_mask, int ratio, int pos0,
                         int max_valid_stride, int max_blocks_stride, int T, cudaStream_t s,
                         int bmax_stride = -1, bool ik_fp4 = false, bool iq_fp4 = false,
                         const int * d_pos = nullptr, int max_valid_cap = 0,
                         const __half * ik_f16 = nullptr, bool skip_masked_writes = false);

// ---- ds41_idx_tc.cu ----

// Pre-dequantize FP4 E2M1xE8M0 ik_cache[n_rows, 128] into FP16 ik_f16[n_rows, 128].
bool ds41_dequant_ik_fp4_to_f16(const void * ik_cache, __half * ik_f16, int n_rows, int idx_d, cudaStream_t s);

// Tensor-core FP16 MMA indexer scoring for FP4 E2M1xE8M0 ik & iq on sm_80+; returns false to fall back to ds41_attn.cu.
// With skip_masked_writes == true (masked pre-dequantized ik_f16 path), masked-out slots in scores are left untouched.
bool ds41_idx_score_tc_fp4(const float * iq, const float * iw, const void * ik_cache,
                           const uint8_t * cand_blk_in, float * scores,
                           int idx_h, int idx_d, int cand_blk_size, bool use_cand_mask,
                           int ratio, int pos0, int max_valid, int max_valid_stride,
                           int max_blocks_stride, int T, cudaStream_t s,
                           const int * d_pos = nullptr, const __half * ik_f16 = nullptr,
                           bool skip_masked_writes = false);

// Sparse SWA + compressed attention for T tokens starting at pos0.
// SWA window uses ring[(p) % ring_cap] for p in [max(0, pos - win + 1), pos].
// Optional split_scratch ([split_k, nh, D + 2] floats) enables Split-K FlashDecoding when T == 1.
void ds41_sparse_attn(const float * q, const float * sinks, const void * swa_ring, const void * ckv_cache,
                      const int * topk_ids, const int * topk_counts, float * out,
                      int nh, int D, int win, int ring_cap, int pos0, int max_topk,
                      float scale, bool has_ckv, int T, cudaStream_t s,
                      float * split_scratch = nullptr, int split_k = 0, bool ckv_fp4 = false, bool swa_fp16 = false,
                      const int * d_pos = nullptr, bool fast_fp16 = false);

// ---- ds41_attn_mqa.cu ----

// Multi-head MQA shared-KV variant of ds41_sparse_attn; returns false when geometry/alignment falls back to ds41_attn.cu.
bool ds41_sparse_attn_mqa(const float * q, const float * sinks, const void * swa_ring, const void * ckv_cache,
                          const int * topk_ids, const int * topk_counts, float * out,
                          int nh, int D, int win, int ring_cap, int pos0, int max_topk,
                          float scale, bool has_ckv, int T, cudaStream_t s,
                          float * split_scratch = nullptr, int split_k = 0, bool ckv_fp4 = false, bool swa_fp16 = false,
                          const int * d_pos = nullptr, bool fast_fp16 = false);

// ---- ds41_attn_mqa_tc.cu ----

// Pre-dequantize FP4 E2M1xE4M3FN ckv_cache rows [row0, row0 + n_rows) into FP16 ckv_f16[n_rows, 512].
bool ds41_dequant_ckv_fp4_to_f16(const void * ckv_cache, __half * ckv_f16, int row0, int n_rows, int D, cudaStream_t s);

// Tensor-core FP16 MMA prefill MQA for D == 512, nh >= 16 on sm_80+; returns false to fall back to ds41_attn_mqa.cu.
bool ds41_sparse_attn_mqa_tc(const float * q, const float * sinks, const void * swa_ring, const void * ckv_cache,
                             const int * topk_ids, const int * topk_counts, float * out,
                             int nh, int D, int win, int ring_cap, int pos0, int max_topk,
                             float scale, bool has_ckv, int T, cudaStream_t s, bool ckv_fp4 = false, bool swa_fp16 = false,
                             bool fast_fp16 = false, const __half * ckv_f16 = nullptr);
// Fused 32-head/CTA FlashAttention + inverse RoPE + block-32 E4M3FN rounding directly to FP16 out_h[T, nh, 512].
bool ds41_sparse_attn_mqa_tc_f16_fp8(const float * q, const float * sinks, const void * swa_ring, const void * ckv_cache,
                                     const __half * ckv_f16, const int * topk_ids, const int * topk_counts,
                                     __half * out_h, const float * rope_freqs, int nh, int D, int rd,
                                     int win, int ring_cap, int pos0, int max_topk, float scale, bool has_ckv,
                                     int T, cudaStream_t s, bool ckv_fp4 = true, bool swa_fp16 = true);
bool ds41_sparse_attn_mqa_tc_split(const float * q, const float * sinks, const void * swa_ring, const void * ckv_cache,
                                   const int * topk_ids, const int * topk_counts, float * part_acc, float * part_md,
                                   int nh, int D, int win, int ring_cap, int pos0, int max_topk,
                                   float scale, bool has_ckv, int split_k, cudaStream_t s, bool ckv_fp4 = false,
                                   bool swa_fp16 = false, const int * d_pos = nullptr, int T = 1);
// sm_80+ cp.async 4-row packed MQA path for D == 512, T > 1; returns false on non-MMA devices to fall back to ds41_attn_mqa.cu.
bool ds41_sparse_attn_mqa_pack4(const float * q, const float * sinks, const void * swa_ring, const void * ckv_cache,
                                const int * topk_ids, const int * topk_counts, float * out,
                                int nh, int D, int win, int ring_cap, int pos0, int max_topk,
                                float scale, bool has_ckv, int T, cudaStream_t s, bool ckv_fp4 = false,
                                bool swa_fp16 = false);

// ---- ds41_dspark_kernels.cu / ds41_dspark_attn.cu ----
enum class DsparkRowType : uint8_t { F32 = 0, F16 = 1, BF16 = 2 };

void ds41_dspark_swa_attn(const float * q, const float * sinks, const float * ctx_ring, const float * blk_kv,
                          float * out, int nh, int D, int win, int ring_cap, int anchor_pos, int B,
                          float scale, cudaStream_t s, const int * anchor_pos_dev = nullptr);
void ds41_hc_collapse_into(const float * h, const float * pre, float * dst,
                           int col_off, int stride, int hc, int H, int n, cudaStream_t s);
void ds41_dspark_gather_row(const void * table, DsparkRowType dtype, const int * tok_id,
                            float * out_f32, __half * out_h, int rows, int width, cudaStream_t s);
// Per-step coupled Gumbel-max parameters read by CUDA-graphed DSpark head selection.
inline constexpr float kDsparkCoupledDraftShare = 0.02f;

struct DsparkDraftNoise {
    uint64_t seed;
    uint32_t pos_base;  // Gumbel position of slot 0 (anchor_pos + 1); slot k uses pos_base + uint32_t(k)
    float temp;         // positive finite temperature T
    float inv_temp;     // 1.0f / T (may be +Inf for subnormal T or 0.0f under FTZ for huge T)
    float log_cut;      // ln(share) when use_log_cut is true, -INFINITY for full-vocab draw
};
static_assert(sizeof(DsparkDraftNoise) == 24, "DsparkDraftNoise layout");

// Fused read-only logits + bias -> 2-stage multi-CTA parallel argmax (128 CTAs; tie breaks to lowest index).
// tmp_vals and tmp_idx must each hold at least kDsparkArgmaxBlocks (128) elements.
inline constexpr int kDsparkArgmaxBlocks = 128;
void ds41_dspark_add_argmax(const float * logits, const float * add, int n, float * tmp_vals, int * tmp_idx,
                            int * out_tok, cudaStream_t s);
// Coupled Gumbel-max variant using `gumbel_key(noise->seed, noise->pos_base + uint32_t(pos_step))`.
// When `use_log_cut` is true, `row_max_buf` must point to a 1-float device buffer disjoint from
// `tmp_vals[0..kDsparkArgmaxBlocks-1]` (e.g. `tmp_vals + kDsparkArgmaxBlocks`).
void ds41_dspark_add_argmax_coupled(const float * logits, const float * add, int n,
                                    const DsparkDraftNoise * noise, int pos_step, bool use_log_cut,
                                    float * row_max_buf, float * tmp_vals, int * tmp_idx,
                                    int * out_tok, cudaStream_t s);
void ds41_dspark_conf_dot(const float * conf_w, const float * h_norm, const float * m_vec,
                          int H, int R, float * out_prob, cudaStream_t s, float conf_bias = 0.0f);
void ds41_dspark_f32_to_half_rowscale(const float * x, __half * out_h, float * row_scales,
                                      int rows, int cols, cudaStream_t s);
void ds41_dspark_scale_rows(float * y, const float * row_scales, int rows, int cols, cudaStream_t s);

}  // namespace tqllm_cuda
