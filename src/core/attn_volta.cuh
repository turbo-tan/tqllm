#pragma once
// Attention for GPUs without the sm_80 tensor-core instructions (Volta, sm_70): WMMA m16n16k16 FP16 tiles with FP32
// accumulation and an FP32 online softmax. K / V tiles (BF16, int8 Q8 or TQ3_0 records) are converted to FP16 in
// shared memory; Q is scaled before its conversion, values beyond the FP16 range saturate (NaN kept). The launchers
// (kv_attn256.cu, kv_tq3.cu) route here when tqllm_dev::attn_volta() is true; these entry points always run the Volta
// kernels (also on newer GPUs, for tests).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tqllm_cuda {

enum class VoltaKv { bf16 = 0, q8 = 1, tq3 = 2 };

// Cache part of the multi-query verify attention (head_dim 256, nq * group <= 48 rows), the drop-in for attn_mq_k:
// grid (kvheads, nsplit, gridz), partials [z][head][pstride][258] in the layout attn_gen_merge_k / attn_blk_k read.
// Same key ranges as attn_mq_k: blk = 0 keys [0, seq0 + z); blk = 1 keys below tq_split_point(query position) (dep:
// node depths of a tree block); sel (QSA, gridz = nq): one row per grid z over its 512 selected blocks of 4 keys, rows
// whose split point is below `from` are left alone. q8: int8 K/V with one FP16 scale per 32 values (ksc / vsc).
// tq3: Tq3KV256 records; the partials are in the TQ3_0 rotated basis (the caller rotates the merged output back).
void volta_mq_part(const __nv_bfloat16 * q, const void * kc, const void * vc, const __half * ksc, const __half * vsc,
                   VoltaKv kv, float * part, const int * dseq0, int nq, int heads, int kvheads, float scale, int nsplit,
                   int query_offset, int pstride, int blk, const int * dep, const int32_t * sel, int from, int gridz,
                   cudaStream_t s);

// Prefill attention, normalised BF16 output: query i sees keys [0, *dseq0 + i) (causal) or [0, *dseq0 + nq - 1)
// (bidirectional, contextual embedders). Any nq. kv: bf16 or tq3 (output in the rotated basis).
void volta_prefill(const __nv_bfloat16 * q, const void * kc, const void * vc, __nv_bfloat16 * y, const int * dseq0, int nq,
                   int heads, int kvheads, float scale, bool causal, VoltaKv kv, cudaStream_t s);
// The same kernel over packed segments (attention_mq256_prefill_bidir_varlen on Volta): BF16 K, V rows v_stride elements
// apart; tiles holds ntiles x {seg_start, seg_len, r0} (BidirAttnTile), each tile volta_prefill_rows() query rows.
int volta_prefill_rows();
void volta_prefill_bidir_varlen(const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc, int v_stride,
                                __nv_bfloat16 * y, const int * tiles, int ntiles, int heads, int kvheads, float scale,
                                cudaStream_t s);

}  // namespace tqllm_cuda
