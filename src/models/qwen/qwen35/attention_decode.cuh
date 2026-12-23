#pragma once
// One-token split-KV decode attention of the Qwen2 / Qwen3.5 step paths (attention_decode.cu).
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace tqllm_cuda {
// Fused split-KV decode attention (head_dim 64 or 256, <= 8 query heads per KV head). `part` needs
// attention_partial_floats(heads, context, dim) floats.
int attention_partial_floats(int heads, int context, int dim);
void attention_decode(const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc, __nv_bfloat16 * y,
                      float * part, int seq, int heads, int kvheads, int dim, float scale, cudaStream_t);
// nq queries (q, y: [nq][heads * dim]) at consecutive positions: query z attends to keys [0, *dseq0 + z), the first
// query's sequence length read from the device and the grid sized for max_seq (the longest sequence any query can have),
// so the launch can live in a CUDA graph. `part` needs nq * attention_partial_floats(heads, max_seq, dim) floats.
void attention_decode_multi_dev(const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc,
                                __nv_bfloat16 * y, float * part, const int * dseq0, int max_seq, int nq, int heads,
                                int kvheads, int dim, float scale, cudaStream_t);
}  // namespace tqllm_cuda
