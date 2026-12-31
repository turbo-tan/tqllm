#pragma once
// Multi-query attention with per-query key ranges for drafters (src/core/attention_gen.cu).
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace tqllm_cuda {
// head_dim 128 multi-query attention with per-query key ranges (see attention_gen.cu): nq queries at positions
// *dpos + z; causal or block-non-causal; sliding window (0 = none). `part`: attention_gen_partial_floats floats.
// ring > 0 (needs a window): the cache holds position p at slot p % ring (ring a multiple of 64, >= window + nq + 64)
// and only the window is scanned, so cost and memory do not grow with the context.
int attention_gen_partial_floats(int heads, int context, int nq);
void attention_gen128(const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc, __nv_bfloat16 * y,
                      float * part, const int * dpos, int nq, int max_seq, int heads, int kvheads, float scale,
                      bool causal, int window, cudaStream_t, int ring = 0);
// causal multi-query prefill form (see attention_gen.cu); part as for attention_gen128
void attention_gen128_mq(const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc, __nv_bfloat16 * y, float * part,
                         const int * dpos, int nq, int max_seq, int h, int kh, float scale, cudaStream_t s);
void attention_gen128_multi(const __nv_bfloat16 * q, const __nv_bfloat16 * const * kc_ptrs,
                            const __nv_bfloat16 * const * vc_ptrs, __nv_bfloat16 * y, float * part,
                            int q_seq_stride, int part_seq_stride, const int * dpos, int nq, int max_seq,
                            int heads, int kvheads, float scale, bool causal, int window, int S,
                            cudaStream_t, int ring = 0);
// The same for head_dim 256 (DSpark drafter), full context (no window / ring); part: attention_gen256_partial_floats.
void attention_gen256(const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc, __nv_bfloat16 * y,
                      float * part, const int * dpos, int nq, int max_seq, int heads, int kvheads, float scale,
                      bool causal, cudaStream_t);
int attention_gen256_partial_floats(int heads, int context, int nq);
// merge of attention_gen256-style partials (also used by the TQ3 KV verify path)
void attention_merge256(const float * part, __nv_bfloat16 * y, int nsplit, int heads, int nq, cudaStream_t);
// Optional backend-native non-causal BF16 tensor-core / WMMA split-K pass for head_dim 128.
// Returns the split count written to `part` (> 0), or 0 to fall back to the scalar kernel.
int attention_gen128_noncausal_tc(const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc,
                                  float * part, const int * dpos, int nq, int h, int kh, int nsplit,
                                  float scale, int window, int ring, cudaStream_t s,
                                  const __nv_bfloat16 * const * kc_ptrs = nullptr,
                                  const __nv_bfloat16 * const * vc_ptrs = nullptr,
                                  int q_seq_stride = 0, int part_seq_stride = 0, int S = 1);
}  // namespace tqllm_cuda
