#pragma once
// CUDA kernels for DeepSeek-V4.1-Flash-1214 (mHC, Engram, RoPE, Compressor, Indexer, Sparse Attention, MoE).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tqllm_cuda {

void ds41_hc_mixes(const float * h, const float * mixes_raw, const float * scale, const float * base, uint32_t hc,
                   uint32_t H, uint32_t iters, float hc_eps, float norm_eps, float * pre_out, float * post_out,
                   float * comb_out, cudaStream_t s, uint32_t n = 1);

void ds41_hc_pre_rmsnorm(const float * h, const float * pre, const float * norm_w, uint32_t hc, uint32_t H,
                         float norm_eps, float * out_f32, __half * out_f16, cudaStream_t s, uint32_t n = 1);

void ds41_hc_post(const float * f, const float * h_in, const float * post, const float * comb, uint32_t hc, uint32_t H,
                  float * h_out, cudaStream_t s, uint32_t n = 1);

void ds41_engram_gate_add(float * h, const float * ekv, const float * egate, uint32_t hc, uint32_t H, float norm_eps,
                          cudaStream_t s, uint32_t n = 1);

void ds41_rope_interleaved_last(float * vec, uint32_t n_vecs, uint32_t full_dim, uint32_t rope_dim,
                                const float * cos_row, const float * sin_row, bool inverse, cudaStream_t s);

void ds41_rope_interleaved_last_batch(float * vec, uint32_t n, uint32_t vecs_per_tok, uint32_t full_dim,
                                      uint32_t rope_dim, const float * cos_table, const float * sin_table,
                                      uint32_t pos0, uint32_t pos_step, bool inverse, cudaStream_t s);

void ds41_compress_store_and_pool(const float * ckv, const float * cgate, const float * norm_w, float * comp_kv_state,
                                  float * comp_sc_state, uint32_t pos, uint32_t ratio, uint32_t kd, float norm_eps,
                                  float * latent_out, cudaStream_t s);

void ds41_compress_store_and_pool_batch(const float * ckv, const float * cgate, const float * norm_w,
                                        float * comp_kv_state, float * comp_sc_state, uint32_t pos0, uint32_t n,
                                        uint32_t ratio, uint32_t kd, float norm_eps, float * compress_kv,
                                        float * idx_latent_out, cudaStream_t s);

void ds41_indexer_score(const float * iq, const float * iw, const float * idx_k_cache, uint32_t compress_len,
                        uint32_t ih, uint32_t ikd, float iw_scale, float * scores_out, cudaStream_t s);

size_t ds41_select_scratch_bytes(uint32_t max_compress_len);

void ds41_select_topk(float * scores, uint32_t compress_len, uint32_t topk, bool is_cand_src, bool use_cand,
                      uint32_t cand_bs, uint32_t cand_topk_blks, uint8_t * cand_mask, void * scratch,
                      size_t scratch_bytes, int32_t * out_idxs, cudaStream_t s);

void ds41_sparse_attn_sink(const float * q, const float * win_kv, const float * compress_kv, const int32_t * topk_idxs,
                           const float * attn_sinks, uint32_t pos, uint32_t win_size, uint32_t kd, uint32_t heads,
                           uint32_t n_comp, float * o_out, cudaStream_t s);

void ds41_sparse_attn_sink_batch(const float * q, const float * win_kv, const float * chunk_kv,
                                 const float * compress_kv, const int32_t * topk_idxs, uint32_t topk_cap,
                                 const float * attn_sinks, uint32_t pos0, uint32_t n, uint32_t win_size, uint32_t kd,
                                 uint32_t heads, uint32_t ratio, float * o_out, cudaStream_t s);

void ds41_commit_win_kv(const float * chunk_kv, float * win_kv, uint32_t pos0, uint32_t n, uint32_t win_size,
                        uint32_t kd, cudaStream_t s);

void ds41_snapshot_win_kv(const float * win_kv, float * bak, uint32_t pos0, uint32_t n, uint32_t win_size, uint32_t kd,
                          cudaStream_t s);

void ds41_restore_win_kv(const float * bak, float * win_kv, uint32_t pos0, uint32_t k, uint32_t n, uint32_t win_size,
                         uint32_t kd, cudaStream_t s);

void ds41_route_sqrtsoftplus(const float * logits, const float * bias, uint32_t n_exp, uint32_t k, bool norm,
                             float scale, int32_t * ids_out, float * weights_out, cudaStream_t s, uint32_t n = 1);

void ds41_swiglu_clamp_f32(const float * gate, const float * up, __half * out, float * out_f32, uint32_t n, float limit,
                           cudaStream_t s);

void ds41_swiglu_clamp_bf16(const __nv_bfloat16 * gate, const __nv_bfloat16 * up, __half * out, uint32_t n,
                            float limit, cudaStream_t s);

// FP32 fallback grouped-expert matvec when weights are stored in uncompressed F32 (e.g. small unit tests).
void ds41_expert_mv_f32(const float * exps, const __half * x, __nv_bfloat16 * y, int rows, int cols,
                        const int * ids, int topk, bool per_expert_input, cudaStream_t s);

void ds41_pack_strided_h(const __half * src, __half * dst, uint32_t n, uint32_t cols, uint32_t lds, cudaStream_t s);

void ds41_unpack_strided_f32(const float * src, float * dst, uint32_t n, uint32_t cols, uint32_t ldd, cudaStream_t s);

}  // namespace tqllm_cuda
