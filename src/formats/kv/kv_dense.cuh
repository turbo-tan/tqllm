#pragma once
// Dense K/V caches (BF16, and int8 with one FP16 scale per 32 values), head_dim 256: the cache writers (kv_write.cu) and
// the multi-query attention over them (kv_attn256.cu). Used by the bf16 KvFormat (kv_dense.cpp) and the embedding forward.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tqllm_cuda {
// KV cache write for n tokens at positions pos0 + i; k/v of token i at k0/v0 + i * ts. ring > 0: slot = pos % ring.
void cache_write_multi(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int ts, int n, __nv_bfloat16 * kc,
                       __nv_bfloat16 * vc, const int * dpos0, int kvheads, int dim, cudaStream_t, int ring = 0);
// int8 KV cache write (q8_0 style): one FP16 max-abs scale per 32 values, ksc / vsc [pos][kv head][dim / 32].
void cache_write_multi_q8(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int ts, int n, int8_t * kc, int8_t * vc,
                          __half * ksc, __half * vsc, const int * dpos0, int kvheads, int dim, cudaStream_t);
// Multi-query attention for head_dim 256: query z sees keys [0, *dseq0 + z). Linear blocks are split to fit 48 rows.
// K/V tiles are
// loaded once per block for all queries; fixed split count (no context-dependent grid). part: attention_mq_partial_floats.
int attention_mq_partial_floats(int heads, int nq, int nsplit);
// par (device, nq entries, parent column or -1): two-part tree attention (BF16 K/V; partials need nsplit + 1 splits)
void attention_mq256(const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc, __nv_bfloat16 * y,
                     float * part, const int * dseq0, int nq, int heads, int kvheads, float scale, int nsplit,
                     cudaStream_t, int query_offset = 0, const int * par = nullptr,
                     const int * dep = nullptr);  // dep: node depths (tree), or null for a chain
// attention_mq256's two-part verify block with QSA rows (qwen35_qsa.cuh): a row whose split point is >= from takes its
// cache part from its selected blocks sel [nq][512] instead of every key below the split point.
// mixed: the block crosses `from`, so its other rows take the dense cache part
void attention_mq256_qsa(const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc, __nv_bfloat16 * y,
                         float * part, const int * dseq0, int nq, int heads, int kvheads, float scale, int nsplit,
                         cudaStream_t, const int * par, const int * dep, const int32_t * sel, int from, bool mixed);
// Prefill chunk (any nq): the verify kernel's 8-query groups, many per launch (grid.z) as part_floats allows; per query
// the same arithmetic as attention_mq256 with query_offset
void attention_mq256_prefill(const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc,
                             __nv_bfloat16 * y, float * part, size_t part_floats, const int * dseq0, int nq, int heads,
                             int kvheads, float scale, int nsplit, cudaStream_t);
// Same with an int8 cache and one FP16 scale per 32 values: ksc / vsc [pos][kv head][8] (cache_write_multi_q8).
void attention_mq256_q8(const __nv_bfloat16 * q, const int8_t * kc, const int8_t * vc, const __half * ksc,
                        const __half * vsc, __nv_bfloat16 * y, float * part, const int * dseq0, int nq, int heads,
                        int kvheads, float scale, int nsplit, cudaStream_t, int query_offset = 0);
// Bidirectional prefill attention over BF16 q [nq][h][256], k / v [nq + seq0 - 1][kh][256] (*dseq0 = 1 for a fresh
// sequence): every query sees every key. The causal kernel (attention_mq256_prefill) is the same code, CAUSAL = true.
void attention_mq256_prefill_bidir(const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc,
                                   __nv_bfloat16 * y, const int * dseq0, int nq, int h, int kh, float scale, cudaStream_t);
// Varlen packed bidirectional attention over multiple independent segments in one launch; vc row stride is v_stride
// BF16 elements (allows reading V directly from the fused QKV projection without a 2D copy; must be a multiple of 8).
struct BidirAttnTile {
    int seg_start;
    int seg_len;
    int r0;
};
// query rows per tile on the current device (16 per warp of the block that fits its shared memory; Volta: its kernel's)
int bidir_attn_tile_rows();
void attention_mq256_prefill_bidir_varlen(const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc,
                                          int v_stride, __nv_bfloat16 * y, const BidirAttnTile * tiles, int ntiles,
                                          int h, int kh, float scale, cudaStream_t);
}  // namespace tqllm_cuda
