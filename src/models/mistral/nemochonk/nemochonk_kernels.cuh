#pragma once
// CUDA kernel declarations for NemoChonk (Wide Residual, Clamped ReLU^2, Router, MoE Combine,
// Gated DeltaProduct, and DSA Lightning Indexer + NoPE Sparse MQA).
#include "nemochonk_decode_rules.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tqllm::nemochonk_cuda {

// Replicate embeddings [n, hidden] into 3-stream wide residual [n, hc_mult, hidden].
void hc_init_streams(const float * emb, float * streams, int hc_mult, int hidden, int n, cudaStream_t s);

// Fused 3-stream wide-residual weighted read + RMSNorm:
//   raw[t, d] = sum_{s=0..2} w_read[s] * streams[t, s, d]
//   if raw_out != nullptr: raw_out[t, d] = raw[t, d]
//   if norm_w != nullptr: out_f32[t, d] = rms_norm(raw[t], norm_w, eps), out_h[t, d] = __float2half(out_f32[t, d])
void hc_read_rmsnorm(const float * streams, const float * w_read, const float * norm_w,
                     float * out_f32, __half * out_h, int hidden, float eps, int n, cudaStream_t s,
                     float * raw_out = nullptr);

// Native MTP input fusion: RMSNorm(emb, enorm_w) and RMSNorm(h, hnorm_w) concatenated into [n, 2*hidden].
// Order: [enorm(e), hnorm(h)] when h_first == false, else [hnorm(h), enorm(e)].
void mtp_cat_norms_f32(const float * emb, const float * h, const float * enorm_w, const float * hnorm_w,
                       float * out_f32, __half * out_h, int hidden, float eps, bool h_first, int n, cudaStream_t s);

inline constexpr int kProbScratchBlocks = 64;
inline constexpr size_t kProbScratchFloats = size_t(kProbScratchBlocks) * 3u;  // [val, id_bits, lsum] x 64

// Single-pass online softmax + argmax over `logits[vocab]` (skips non-finite values, lowest-index tie-break).
// Optional `scratch` (kProbScratchFloats floats) enables 2-stage 64-CTA parallel reduction for vocab > 4096.
void argmax_top1_prob(const float * logits, int vocab, int * out_id, float * out_prob, cudaStream_t s,
                      float * scratch = nullptr);

// Single-pass softmax probability of `picked_id[0]` at temperature `1 / inv_temp` over `logits[vocab]`.
// Optional `scratch` (kProbScratchFloats floats) enables 2-stage 64-CTA parallel reduction for vocab > 4096.
void token_softmax_prob(const float * logits, int vocab, const int * picked_id, float inv_temp,
                        float * out_prob, cudaStream_t s, float * scratch = nullptr);

// In-place 3-stream wide-residual write:
//   streams_new[t, s, d] = sum_{k=0..2} mix[s * 3 + k] * streams[t, k, d] + w_write[s] * update[t, d]
void hc_write_inplace(float * streams, const float * update, const float * mix, const float * w_write,
                      int hidden, int n, cudaStream_t s);

// Full LayerNorm (mean subtraction + variance + affine weight & bias, eps=1e-6 for DSA indexer).
void layernorm_f32(const float * x, const float * w, const float * b,
                   float * out_f32, __half * out_h, int dim, float eps, int n, cudaStream_t s);

// Clamped squared-ReLU: x <= 0 ? 0 : (clamp * tanh(x / clamp))^2 (or x^2 if clamp <= 0).
void clamped_relu_sqr_f32(const float * in, float * out_f32, __half * out_h,
                          size_t count, float clamp_scale, cudaStream_t s);
void clamped_relu_sqr_f32_to_bf16(const float * in, __nv_bfloat16 * out,
                                  size_t count, float clamp_scale, cudaStream_t s);
void clamped_relu_sqr_bf16_to_half(const __nv_bfloat16 * in, __half * out,
                                   size_t count, float clamp_scale, cudaStream_t s);
void clamped_relu_sqr_bf16_to_half_grouped(const __nv_bfloat16 * in, __half * out,
                                           const int * counts, const int * groups,
                                           int n_slots, int group_cap, int width,
                                           float clamp_scale, cudaStream_t s);

// Gather [count, width] FP16 rows from src[src_idx[r], :] into dst[r, :].
void gather_rows_half(const __half * src, const int * src_idx, __half * dst,
                      int count, int width, cudaStream_t s);

// Scatter [count, width] BF16 rows into dst[dst_idx[r], :].
void scatter_rows_bf16(const __nv_bfloat16 * src, const int * dst_idx, __nv_bfloat16 * dst,
                       int count, int width, cudaStream_t s);

// Gather [count, width] FP16 rows: dst[r, :] = src[src_idx[r], :].
void gather_rows_h(const __half * src, const int * src_idx, __half * dst,
                   int count, int width, cudaStream_t s);

// Weighted atomic scatter-add of [count, width] BF16 expert outputs into FP32 [tokens, width] accumulator:
//   a = asg_idx[r]; tok = a / top_k; dst[tok, d] += weights[a] * float(src[r, d]).
void weighted_scatter_add_bf16_f32(const __nv_bfloat16 * src, const int * asg_idx, const float * weights,
                                   float * dst, int count, int width, int top_k, cudaStream_t s);

// Deterministic form of the above: rows sorted by assignment id (sorted_asg[i], source row src_row[i]); each token's
// rows are added in that order by one thread per column, so the sum is independent of scheduling.
void weighted_sorted_add_bf16_f32(const __nv_bfloat16 * src, const int * sorted_asg, const int * src_row,
                                  const float * weights, float * dst, int tokens, int count, int width, int top_k,
                                  cudaStream_t s);

// Unpack row-fused projection outputs [n, sum(w_i)] into separate contiguous buffers [n, w_i] (for n > 1).
void split_2_f32(const float * src, float * d0, int w0, float * d1, int w1, int n, cudaStream_t s);
void split_3_f32(const float * src, float * d0, int w0, float * d1, int w1, float * d2, int w2, int n, cudaStream_t s);
void split_4_f32(const float * src, float * d0, int w0, float * d1, int w1, float * d2, int w2,
                 float * d3, int w3, int n, cudaStream_t s);
void split_5_f32(const float * src, float * d0, int w0, float * d1, int w1, float * d2, int w2,
                 float * d3, int w3, float * d4, int w4, int n, cudaStream_t s);
void split_6_f32(const float * src, float * d0, int w0, float * d1, int w1, float * d2, int w2,
                 float * d3, int w3, float * d4, int w4, float * d5, int w5, int n, cudaStream_t s);

// Weighted combine of [n, top_k, latent_dim] routed outputs + RMSNorm(ffn_routed_norm) -> [n, latent_dim].
void moe_combine_rmsnorm_bf16(const __nv_bfloat16 * routed_lat, const float * weights, const float * norm_w,
                              float * out_f32, __half * out_h, int top_k, int latent_dim, float eps,
                              int n, cudaStream_t s);
void moe_combine_rmsnorm_f32(const float * routed_lat, const float * weights, const float * norm_w,
                             float * out_f32, __half * out_h, int top_k, int latent_dim, float eps,
                             int n, cudaStream_t s);

// ---- Gated DeltaProduct (GDP) ----
// Causal depthwise conv1d (k=4) + SiLU directly from separate [q_raw, k_raw, v_raw] projections
// (or row-strided slices inside a fused projection buffer when `qkv_in_stride > 0`).
// Updates conv_state [channels, conv_k - 1] in place.
void gdp_conv1d_silu(const float * q_raw, const float * k_raw, const float * v_raw,
                     const float * conv_w, float * conv_state,
                     float * q_act, float * k_act, float * v_act,
                     int H, int dk, int dv, int R, int conv_k, int n, cudaStream_t s,
                     int qkv_in_stride = 0);

// Fused 3-Householder rectangular recurrence (S [H, dk, dv] FP32) + Mamba2 gate + per-head RMSNorm.
// Updates state in place. When `gdp_out == nullptr` (verify rollback replay), skips readout/gate/norm.
// `v_hr_order` / `beta_hr_order`: true when v_act / beta_raw stay in Mistral (H, R) head-major order
// (e.g. EXL3 wv with dv=64 not 128-aligned for offline Hadamard row permutation).
// `gate_row_stride`: row stride in floats for `gate_raw` (0 uses packed `H * dv`).
void gdp_recurrence_mamba2(const float * q_act, const float * k_act, const float * v_act,
                           const float * gate_raw, const float * alpha_raw, const float * beta_raw,
                           const float * ssm_a, const float * dt_bias, const float * ssm_norm,
                           float * state, float * gdp_out,
                           int H, int dk, int dv, int R, float decay_min, float rms_eps,
                           int n, cudaStream_t s,
                           bool v_hr_order = false, bool beta_hr_order = false,
                           int gate_row_stride = 0);

// ---- DSA Lightning Indexer + NoPE Sparse MQA ----
inline constexpr int kDsaTopkBlocks = 32;
inline constexpr int kDsaTopkScratchStride = 2048 + 4 + 2 * kDsaTopkBlocks;  // uint32_t per token
inline constexpr int kDsaMqaMaxSplitTokens = kNemoChonkMqaSplitTokens;
inline constexpr int kDsaMqaMaxSplits = kNemoChonkMqaSplits;
inline constexpr int kDsaMqaSplitStride = 256 + 4;  // 16-byte aligned floats per (token, split, head)

// Append K/V (BF16) and Indexer K (BF16) for positions [pos, pos + n).
void dsa_kv_write(const float * k_in, const float * v_in, const float * ik_in,
                  __nv_bfloat16 * k_cache, __nv_bfloat16 * v_cache, __nv_bfloat16 * ik_cache,
                  int head_dim, int idx_dim, int pos, int n, cudaStream_t s, const int * d_pos = nullptr);

// Dense causal NoPE MQA (used when pos + n <= top_k).
void dsa_dense_mqa(const float * q, const __nv_bfloat16 * k_cache, const __nv_bfloat16 * v_cache,
                   float * out, int n_head, int head_dim, int pos, int n, float scale, cudaStream_t s,
                   float * split_scratch = nullptr, const int * d_pos = nullptr);

// DSA Lightning Indexer: compute causal scores [n, seq_len] and exact top-K indices [n, top_k].
// `scores_buf` must have at least `n * seq_len` floats (where seq_len = pos + n).
// Optional `topk_scratch` (n * kDsaTopkScratchStride uint32_t) enables multi-block parallel top-K for seq_len > 16384.
void dsa_indexer_topk(const float * iq, const float * iw, const __nv_bfloat16 * ik_cache,
                      float * scores_buf, int * topk_ids,
                      int idx_n_head, int idx_dim, int pos, int n, int top_k, cudaStream_t s,
                      uint32_t * topk_scratch = nullptr, const int * d_pos = nullptr,
                      int seq_stride = 0, int force_use_mb = -1);

// Sparse NoPE MQA over top-K selected key indices [n, top_k] (falls back to dense prefix for tokens with pos+t+1 <= top_k).
void dsa_sparse_mqa(const float * q, const __nv_bfloat16 * k_cache, const __nv_bfloat16 * v_cache,
                    const int * topk_ids, float * out,
                    int n_head, int head_dim, int pos, int n, int top_k, float scale, cudaStream_t s,
                    float * split_scratch = nullptr, const int * d_pos = nullptr);

// Tensor-Core prefill paths (sm_80+ MMA; dispatched only when has_mma_m16n8() is true).
void dsa_mqa_16x256_tc(bool sparse, const float * q, const __nv_bfloat16 * k_cache, const __nv_bfloat16 * v_cache,
                       const int * topk_ids, float * out, int n_head, int pos, int n, int top_k, float scale,
                       cudaStream_t s, const int * d_pos = nullptr);
void dsa_indexer_scores_tc128(const float * iq, const float * iw, const __nv_bfloat16 * ik_cache, float * scores_buf,
                              int idx_n_head, int pos, int n, int seq_len, cudaStream_t s);

}  // namespace tqllm::nemochonk_cuda
