#pragma once
// Shared MoE routing, activations and expert output accumulation.
#include "common_kernels.cuh"

namespace tqllm_cuda::moe_common {
// sigmoid routing: p = sigmoid(logits); select top-k of p + bias; weights = p[sel] (normalised if `norm`, times `scale`
// unless it is 0 or 1). ids / w [k]
// n tokens: logits [n][experts], ids / w [n][k]
void route(const float * logits, const float * bias, int * ids, float * w, int experts, int k, bool norm, float scale,
                cudaStream_t s, int n = 1);
void route_sqrt_softplus(const float *logits, const float *bias, int *ids, float *w, int experts, int k,
                         bool norm, float scale, cudaStream_t s, int n);
// Generalized sigmoid top-k routing (supports up to 2048 experts, k <= 64, score- or logit-space bias,
// deterministic smaller-index tie breaking, and NaN/-Inf safe selection).
void route_sigmoid_topk(const float * logits, const float * bias, int * ids, float * w,
                        int experts, int k, bool norm, float scale, bool bias_on_logits, int n, cudaStream_t s);
// the same routing over the split-k partials of a router matvec instead of over summed logits: partial
// [(t * experts + e) * splits + sp] is what a split-k router pass writes (mm_mv_f32_splitk). The block sums its
// expert's splits in the ascending order router_sum_k used and runs the same top-k walk, so logits / ids / w are the
// bits glm_route of those logits would give, with one launch fewer per layer. `logits` may be null.
void route_partial(const float * partial, float * logits, const float * bias, int * ids, float * w, int experts,
                       int k, bool norm, float scale, cudaStream_t s, int n, int splits);
// BF16 to FP16; limit > 1e-6f clamps gate from above and up to [-limit, limit]. The caller checks CUDA errors.
void swiglu_clamp_bf16(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __half * out,
                       int n, float limit, cudaStream_t s);
void swiglu_clamp_f16(const __half * g, const __half * u, __half * out,
                      int n, float limit, cudaStream_t s);
// out[j] = shared[j] + sum_i w[i] y[i][j]   y BF16 [k][hidden]
// n tokens: y [n][k][hidden], w [n][k], shared / out [n][hidden]
void moe_sum(const __nv_bfloat16 * y, const float * w, const float * shared, float * out, int k, int hidden,
                  cudaStream_t s, int n = 1);
void moe_sum(const float *y, const float *w, const float *shared, float *out, int k, int hidden, cudaStream_t s, int n);
void expert_matvec_f32(const float *weights, const float *x, float *y, int rows, int cols,
                       const int *ids, int n, int k, bool per_expert_input, cudaStream_t s);
}  // namespace tqllm_cuda::moe_common
