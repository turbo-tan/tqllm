#pragma once
// TQ3_0 family K/V caches (kv_records.hpp codecs), head_dim 256: cache writers and attention (kv_tq3.cu, kv_tq3_k_*.cu).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "kv_records.hpp"

namespace tqllm_cuda {
// TQ3_0 K and V (Tq3KV256 records). Attention reads them in the rotated basis; see attention_tq3kv.
// TQ3_0 K + V attention. nq * group <= 64: verify shape (4 warps, nsplit key splits, part = attention_mq_partial_floats);
// larger nq: prefill shape (8 warps, 128 rows per block, no split). y: BF16, rotation already undone.
void attention_tq3kv(const __nv_bfloat16 * q, const Tq3KV256 * kc, const Tq3KV256 * vc, __nv_bfloat16 * y, float * part,
                     const int * dseq0, int nq, int heads, int kvheads, float scale, int nsplit, cudaStream_t);
void cache_write_multi_tq3kv(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int ts, int n, Tq3KV256 * kc,
                             Tq3KV256 * vc, const int * dpos0, int kvheads, int dim, cudaStream_t);
void attention_tq3k_tq2v(const __nv_bfloat16 * q, const Tq3KV256 * kc, const Tq2V256 * vc, __nv_bfloat16 * y,
                         float * part, const int * dseq0, int nq, int heads, int kvheads, float scale, int nsplit,
                         cudaStream_t);
void cache_write_multi_tq3k_tq2v(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int ts, int n, Tq3KV256 * kc,
                                 Tq2V256 * vc, const int * dpos0, int kvheads, int dim, cudaStream_t);
void attention_kv_split(KvCodec kcodec, KvCodec vcodec, const __nv_bfloat16 * q, const void * kc, const void * vc,
                        __nv_bfloat16 * y, float * part, const int * dseq0, int nq, int heads, int kvheads, float scale,
                        int nsplit, cudaStream_t, const int * par = nullptr, const int * dep = nullptr,
                        const KvCompactSeg * cs = nullptr,
                        // QSA rows of a two-part verify block (qwen35_qsa.cuh): selected blocks [nq][512]; a row whose
                        // split point is >= qsa_from attends to them; qsa_mixed: the block crosses qsa_from
                        const int32_t * qsa_sel = nullptr, int qsa_from = 0, bool qsa_mixed = false,
                        size_t part_cap = 0);  // floats at part; prefill chunks split long prefixes when it has room
// floats of attention partials that prefill chunks of up to nbuf tokens use for key splits (attention_kv_split part_cap)
size_t kv_prefill_partial_floats(int nbuf, int heads, int kvheads);
void cache_write_kv_side(KvCodec codec, const __nv_bfloat16 * x0, int ts, int n, void * c, const int * dpos0, int kvheads,
                         int dim, cudaStream_t);
}  // namespace tqllm_cuda
