#pragma once
// CUDA kernels for Nemotron-H Mamba-2 selective-scan decode, causal depthwise conv1d,
// grouped RMSNorm, squared-ReLU MLP / MoE activations, and Nemotron-H engine primitives.
// Portable across sm_70 (Volta FP16/FP32) and sm_86/sm_120/sm_121 (Ampere/Blackwell BF16/FP16/FP32).
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace tqllm_nemotron {

using bf16 = __nv_bfloat16;
using f16 = __half;

// Single-token causal depthwise 1D convolution + conv_state shift + optional bias + SiLU.
//   xbc_in:     [n_seqs, in_stride] (reads [0..d_conv_ch-1] per sequence; allows zero-copy slice of ssm_in)
//   conv_state: [n_seqs, d_conv_ch, d_conv - 1] FP32 (in/out; oldest at index 0, newest at d_conv - 2)
//   conv_w:     [d_conv_ch, d_conv] FP32 (GGUF ssm_conv1d.weight {d_conv, d_conv_ch})
//   conv_b:     [d_conv_ch] FP32 (nullable)
//   xbc_out:    [n_seqs, d_conv_ch]
void mamba2_conv1d_step_bf16(
    const bf16 * xbc_in, float * conv_state, const float * conv_w, const float * conv_b,
    bf16 * xbc_out, int n_seqs, int d_conv_ch, int d_conv, int in_stride, cudaStream_t stream);

void mamba2_conv1d_step_f16(
    const f16 * xbc_in, float * conv_state, const float * conv_w, const float * conv_b,
    f16 * xbc_out, int n_seqs, int d_conv_ch, int d_conv, int in_stride, cudaStream_t stream);

void mamba2_conv1d_step_f32(
    const float * xbc_in, float * conv_state, const float * conv_w, const float * conv_b,
    float * xbc_out, int n_seqs, int d_conv_ch, int d_conv, int in_stride, cudaStream_t stream);

// Multi-token prefill causal depthwise 1D convolution for one sequence (n_tok consecutive tokens):
// keeps conv_state[d_conv_ch, d_conv - 1] in registers across all t = 0..n_tok-1 and writes back once.
void mamba2_conv1d_prefill_bf16(
    const bf16 * xbc_in, float * conv_state, const float * conv_w, const float * conv_b,
    bf16 * xbc_out, int n_tok, int d_conv_ch, int d_conv, int in_stride, cudaStream_t stream);

// Single-token Mamba-2 selective-scan step + D skip + SiLU(z) gate -> FP32 y_gated [n_seqs, d_inner].
//   state:   [n_seqs, n_head, head_dim, d_state] FP32 (in/out, d_state contiguous)
//   xbc:     [n_seqs, d_inner + 2 * n_group * d_state] (post-conv1d+SiLU)
//   z:       [n_seqs, z_stride] (reads [0..d_inner-1] per sequence)
//   dt_in:   [n_seqs, dt_stride] (reads [0..n_head-1] per sequence)
//   dt_bias: [n_head] FP32
//   A:       [n_head] FP32 (GGUF ssm_a = -exp(A_log) < 0)
//   D:       [n_head] FP32 (GGUF ssm_d)
//   y_gated: [n_seqs, d_inner] FP32
void mamba2_step_bf16(
    float * state, const bf16 * xbc, const bf16 * z, const bf16 * dt_in,
    const float * dt_bias, const float * A, const float * D, float * y_gated,
    int n_seqs, int n_head, int head_dim, int d_state, int n_group,
    int z_stride, int dt_stride, float dt_min, cudaStream_t stream);

void mamba2_step_f16(
    float * state, const f16 * xbc, const f16 * z, const f16 * dt_in,
    const float * dt_bias, const float * A, const float * D, float * y_gated,
    int n_seqs, int n_head, int head_dim, int d_state, int n_group,
    int z_stride, int dt_stride, float dt_min, cudaStream_t stream);

void mamba2_step_f32(
    float * state, const float * xbc, const float * z, const float * dt_in,
    const float * dt_bias, const float * A, const float * D, float * y_gated,
    int n_seqs, int n_head, int head_dim, int d_state, int n_group,
    int z_stride, int dt_stride, float dt_min, cudaStream_t stream);

// Multi-token prefill Mamba-2 selective scan for one sequence (n_tok consecutive tokens):
// keeps ssm_state in registers across all t = 0..n_tok-1 (for d_state <= 128) and writes back once.
void mamba2_scan_prefill_bf16(
    float * state, const bf16 * xbc, const bf16 * z, const bf16 * dt_in,
    const float * dt_bias, const float * A, const float * D, float * y_gated,
    int n_tok, int n_head, int head_dim, int d_state, int n_group,
    int z_stride, int dt_stride, float dt_min, cudaStream_t stream);

// Per-group RMSNorm on y_gated [n_seqs, d_inner] FP32 using norm_w [d_inner] FP32.
// Optional out_h writes FP16 copy of the BF16 output in the same pass to avoid a separate bf16_to_f16 launch.
void mamba2_group_rmsnorm_bf16(
    const float * y_gated, const float * norm_w, bf16 * out,
    int n_seqs, int d_inner, int n_group, float eps, cudaStream_t stream,
    f16 * out_h = nullptr);

void mamba2_group_rmsnorm_f16(
    const float * y_gated, const float * norm_w, f16 * out,
    int n_seqs, int d_inner, int n_group, float eps, cudaStream_t stream);

void mamba2_group_rmsnorm_f32(
    const float * y_gated, const float * norm_w, float * out,
    int n_seqs, int d_inner, int n_group, float eps, cudaStream_t stream);

// Squared-ReLU activation with optional elementwise multiplier and scalar scale:
//   y[i] = max(0, x[i])^2 * (mul ? mul[i] : 1) * scale
// Optional y_h writes FP16 copy of the BF16 output in the same pass.
void relu2_mul_bf16(const bf16 * x, const bf16 * mul, bf16 * y, size_t n, float scale, cudaStream_t stream, f16 * y_h = nullptr);
void relu2_mul_f16(const f16 * x, const f16 * mul, f16 * y, size_t n, float scale, cudaStream_t stream);
void relu2_mul_f32(const float * x, const float * mul, float * y, size_t n, float scale, cudaStream_t stream);

// Engine helper kernels for NemotronHEngine (BF16 activations, FP32 weights/norms/accumulators).
void gather_bf16(const bf16 * table, const uint32_t * tokens, bf16 * y, int rows, int hidden, cudaStream_t stream);
void rmsnorm_bf16(
    const bf16 * x, const float * w, bf16 * y, int rows, int n, float eps, cudaStream_t stream,
    f16 * y_h = nullptr, int8_t * q8_out = nullptr, float2 * ds_out = nullptr);
void quantize_q8_1_bf16(const bf16 * x, int8_t * q8_out, float2 * ds_out, int n_elems, cudaStream_t stream);
void dp4a_matvec_bf16(
    int fmt, const void * w, const void * aux, const int8_t * xq, const float2 * xds,
    bf16 * y, int rows, int cols, cudaStream_t stream);
void dp4a_matvec_f32(
    int fmt, const void * w, const void * aux, const int8_t * xq, const float2 * xds,
    float * y, int rows, int cols, cudaStream_t stream);
void dp4a_expert_matvec_bf16(
    int fmt, const void * w, const void * aux, const int8_t * xq, const float2 * xds,
    bf16 * y, int rows, int cols, const int * expert_ids, int topk, bool per_expert_input,
    cudaStream_t stream);
void cache_write_bf16(const bf16 * k, const bf16 * v, bf16 * kc, bf16 * vc, int rows, int kv_dim, const int * dpos, cudaStream_t stream);
void nope_gqa_prefill_bf16(
    const bf16 * q, const bf16 * kc, const bf16 * vc, bf16 * out,
    const int * dpos, int n_tok, int n_head, int n_head_kv, int head_dim,
    float scale, cudaStream_t stream);
int nope_gqa_decode_partial_floats(int n_head, int head_dim);
void nope_gqa_decode_bf16(
    const bf16 * q, const bf16 * kc, const bf16 * vc, bf16 * out, float * part,
    const int * dpos, int n_head, int n_head_kv, int head_dim,
    float scale, cudaStream_t stream);
void residual_add_bf16(bf16 * x, const bf16 * y, size_t n, cudaStream_t stream);
void add_bias_bf16(bf16 * y, const float * bias, int rows, int cols, cudaStream_t stream);
void bf16_to_f16(const bf16 * x, f16 * y, size_t n, cudaStream_t stream);
void f16_to_bf16(const f16 * x, bf16 * y, size_t n, cudaStream_t stream);
void moe_weighted_sum_bf16(const bf16 * exp_out, const float * weights, bf16 * out, int rows, int topk, int dim, cudaStream_t stream, f16 * out_h = nullptr);
void argmax_f32(const float * x, int n, uint32_t * out, cudaStream_t stream);

}  // namespace tqllm_nemotron
