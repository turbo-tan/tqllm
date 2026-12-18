#pragma once
// CUDA kernel declarations for NemoChonk (Wide Residual, Clamped ReLU^2, Router, MoE Combine,
// Gated DeltaProduct, and DSA Lightning Indexer + NoPE Sparse MQA).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tqllm::nemochonk_cuda {

// Replicate embeddings [n, hidden] into 3-stream wide residual [n, hc_mult, hidden].
void hc_init_streams(const float * emb, float * streams, int hc_mult, int hidden, int n, cudaStream_t s);

// Fused wide-residual weighted read + RMSNorm:
//   raw[t, d] = sum_{s=0..hc_mult-1} w_read[s] * streams[t, s, d]
//   out_f32[t, d] = rms_norm(raw[t], norm_w, eps)
//   if out_h != nullptr: out_h[t, d] = __float2half(out_f32[t, d])
void hc_read_rmsnorm(const float * streams, const float * w_read, const float * norm_w,
                     float * out_f32, __half * out_h, int hc_mult, int hidden, float eps, int n, cudaStream_t s);

// In-place wide-residual write:
//   streams_new[t, s, d] = sum_{k=0..hc_mult-1} mix[s * hc_mult + k] * streams[t, k, d] + w_write[s] * update[t, d]
void hc_write_inplace(float * streams, const float * update, const float * mix, const float * w_write,
                      int hc_mult, int hidden, int n, cudaStream_t s);

// Full LayerNorm (mean subtraction + variance + affine weight & bias, eps=1e-6 for DSA indexer).
void layernorm_f32(const float * x, const float * w, const float * b,
                   float * out_f32, __half * out_h, int dim, float eps, int n, cudaStream_t s);

// Clamped squared-ReLU: x <= 0 ? 0 : (clamp * tanh(x / clamp))^2 (or x^2 if clamp <= 0).
void clamped_relu_sqr_f32(const float * in, float * out_f32, __half * out_h,
                          int count, float clamp_scale, cudaStream_t s);
void clamped_relu_sqr_bf16_to_half(const __nv_bfloat16 * in, __half * out,
                                   int count, float clamp_scale, cudaStream_t s);

// FP32 -> BF16 cast for native cuBLAS BF16 GEMM inputs.
void f32_to_bf16(const float * src, __nv_bfloat16 * dst, int count, cudaStream_t s);

// Elementwise FP32 add: out[i] = a[i] + b[i].
void add_f32(const float * a, const float * b, float * out, int count, cudaStream_t s);

// Scatter [count, width] BF16 rows into dst[dst_idx[r], :].
void scatter_rows_bf16(const __nv_bfloat16 * src, const int * dst_idx, __nv_bfloat16 * dst,
                       int count, int width, cudaStream_t s);

// Unpack row-fused projection outputs [n, sum(w_i)] into separate contiguous buffers [n, w_i] (for n > 1).
void split_2_f32(const float * src, float * d0, int w0, float * d1, int w1, int n, cudaStream_t s);
void split_5_f32(const float * src, float * d0, int w0, float * d1, int w1, float * d2, int w2,
                 float * d3, int w3, float * d4, int w4, int n, cudaStream_t s);
void split_6_f32(const float * src, float * d0, int w0, float * d1, int w1, float * d2, int w2,
                 float * d3, int w3, float * d4, int w4, float * d5, int w5, int n, cudaStream_t s);

// Fused MTP input preparation: out[t, 0..H-1] = rmsnorm(e[t], norm_e), out[t, H..2H-1] = rmsnorm(h[t], norm_h).
void rmsnorm_concat_f32(const float * e, const float * norm_e, const float * h, const float * norm_h,
                        float * out_f32, __half * out_h, int hidden, float eps, int n, cudaStream_t s);

// Fused residual add + RMSNorm: sum_out[t] = a[t] + b[t]; norm_f32[t] = rmsnorm(sum_out[t], norm_w, eps).
// sum_out may alias a or b (or be nullptr if only normalized output is needed).
void add_rmsnorm_f32(const float * a, const float * b, const float * norm_w,
                     float * sum_out, float * norm_f32, __half * norm_h,
                     int hidden, float eps, int n, cudaStream_t s);

// NemoChonk router: sigmoid(logits) + bias (score or logit space) -> top-K + optional renorm * routed_scale.
void router_topk(const float * logits, const float * bias, int * top_ids, float * top_weights,
                 int n_expert, int top_k, bool norm_weights, float routed_scale,
                 bool bias_on_logits, int n, cudaStream_t s);

// Weighted combine of [n, top_k, latent_dim] routed outputs + RMSNorm(ffn_routed_norm) -> [n, latent_dim].
void moe_combine_rmsnorm_bf16(const __nv_bfloat16 * routed_lat, const float * weights, const float * norm_w,
                              float * out_f32, __half * out_h, int top_k, int latent_dim, float eps,
                              int n, cudaStream_t s);
void moe_combine_rmsnorm_f32(const float * routed_lat, const float * weights, const float * norm_w,
                             float * out_f32, __half * out_h, int top_k, int latent_dim, float eps,
                             int n, cudaStream_t s);

// ---- Gated DeltaProduct (GDP) ----
// Causal depthwise conv1d (k=4) + SiLU directly from separate [q_raw, k_raw, v_raw] projections.
// Updates conv_state [channels, conv_k - 1] in place.
void gdp_conv1d_silu(const float * q_raw, const float * k_raw, const float * v_raw,
                     const float * conv_w, float * conv_state,
                     float * q_act, float * k_act, float * v_act,
                     int H, int dk, int dv, int R, int conv_k, int n, cudaStream_t s);

// Fused 3-Householder rectangular recurrence (S [H, dk, dv] FP32) + Mamba2 gate + per-head RMSNorm.
// Updates state in place and writes gdp_out [n, H * dv] FP32.
void gdp_recurrence_mamba2(const float * q_act, const float * k_act, const float * v_act,
                           const float * gate_raw, const float * alpha_raw, const float * beta_raw,
                           const float * ssm_a, const float * dt_bias, const float * ssm_norm,
                           float * state, float * gdp_out,
                           int H, int dk, int dv, int R, float decay_min, float rms_eps,
                           int n, cudaStream_t s);

// ---- DSA Lightning Indexer + NoPE Sparse MQA ----
// Append K/V (BF16) and Indexer K (FP32) for positions [pos, pos + n).
void dsa_kv_write(const float * k_in, const float * v_in, const float * ik_in,
                  __nv_bfloat16 * k_cache, __nv_bfloat16 * v_cache, float * ik_cache,
                  int head_dim, int idx_dim, int pos, int n, cudaStream_t s);

// Dense causal NoPE MQA (used when pos + n <= top_k).
void dsa_dense_mqa(const float * q, const __nv_bfloat16 * k_cache, const __nv_bfloat16 * v_cache,
                   float * out, int n_head, int head_dim, int pos, int n, float scale, cudaStream_t s);

// DSA Lightning Indexer: compute causal scores [n, seq_len] and exact top-K indices [n, top_k].
// `scores_buf` must have at least `n * seq_len` floats (where seq_len = pos + n).
void dsa_indexer_topk(const float * iq, const float * iw, const float * ik_cache,
                      float * scores_buf, int * topk_ids,
                      int idx_n_head, int idx_dim, int pos, int n, int top_k, cudaStream_t s);

// Sparse NoPE MQA over top-K selected key indices [n, top_k] (falls back to dense prefix for tokens with pos+t+1 <= top_k).
void dsa_sparse_mqa(const float * q, const __nv_bfloat16 * k_cache, const __nv_bfloat16 * v_cache,
                    const int * topk_ids, float * out,
                    int n_head, int head_dim, int pos, int n, int top_k, float scale, cudaStream_t s);

}  // namespace tqllm::nemochonk_cuda
