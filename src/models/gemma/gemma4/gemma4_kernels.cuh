#pragma once
// Gemma 4 CUDA kernels: BF16 activations, FP32 accumulation, sm_70 through sm_121a compatible.
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace tqllm_gemma4 {

using bf16 = __nv_bfloat16;

// y[r, j] = bf16(float(table[tokens[r], j]) * scale)
void embed_gather_scale(
    const bf16 * table,
    const uint32_t * tokens,
    bf16 * y,
    int rows,
    int hidden,
    float scale,
    cudaStream_t stream
);

// Gather+dequant+scale from quantized int8 + FP16-scale embedding table (I8H: scale_group=16, Q8E: scale_group=32).
void embed_gather_i8_scale(
    const int8_t * q,
    const __half * sc,
    int scale_group,
    const uint32_t * tokens,
    bf16 * y,
    int rows,
    int hidden,
    float scale,
    cudaStream_t stream
);

// Gather+dequant raw GGUF Q8_0 rows on device: q8_blocks has row stride (cols / 32) * 34 bytes.
void ple_gather_q8_0(
    const uint8_t * q8_blocks,
    const uint32_t * tokens,
    bf16 * out,
    int rows,
    int cols,
    cudaStream_t stream
);

// Gemma 4 RMSNorm (direct weight multiply, NO +1.0 offset).
// When w == nullptr (with_scale = false, used for v_norm), applies unscaled RMSNorm.
// y may alias x.
void rmsnorm(
    const bf16 * x,
    const bf16 * w,
    bf16 * y,
    int rows,
    int dim,
    float eps,
    cudaStream_t stream
);

// Gemma 4 RMSNorm with FP32 weight (matches GGUF F32 norm tensors and HF float() precision).
// When w == nullptr (with_scale = false), applies unscaled RMSNorm. y may alias x.
void rmsnorm_f32w(
    const bf16 * x,
    const float * w,
    bf16 * y,
    int rows,
    int dim,
    float eps,
    cudaStream_t stream
);

// Fused Gemma 4 RMSNorm (FP32 weight) writing FP16 directly (BF16-rounded for exact parity with rmsnorm_f32w + bf16_to_f16).
void rmsnorm_f32w_to_f16(
    const bf16 * x,
    const float * w,
    __half * y,
    int rows,
    int dim,
    float eps,
    cudaStream_t stream
);

// Fused post-norm + residual add + optional layer_output_scale:
// residual[r, j] = bf16((float(residual[r, j]) + rmsnorm(x[r], w, eps)[j]) * out_scale).
// w may be nullptr (unscaled RMSNorm).
void post_norm_residual_add(
    bf16 * residual,
    const bf16 * x,
    const float * w,
    int rows,
    int dim,
    float eps,
    float out_scale,
    cudaStream_t stream
);

// In-place scalar multiply: x[i] = bf16(float(x[i]) * scale).
void scale_inplace(bf16 * x, float scale, size_t n, cudaStream_t stream);

// Fused GeGLU: y[i] = bf16(gelu_pytorch_tanh(float(gate[i])) * float(up[i])).
void geglu(const bf16 * gate, const bf16 * up, bf16 * y, size_t n, cudaStream_t stream);

// Fused GeGLU writing FP16 directly (BF16-rounded for exact parity with geglu + bf16_to_f16).
void geglu_to_f16(const bf16 * gate, const bf16 * up, __half * y, size_t n, cudaStream_t stream);

// Fused GeGLU from row-concatenated gate_up [rows][2 * ff] writing FP16 [rows][ff] directly.
void geglu_packed_to_f16(const bf16 * gate_up, __half * y, int rows, int ff, cudaStream_t stream);

// Fused GeGLU from row-concatenated gate_up [rows][2 * ff] writing BF16 [rows][ff].
void geglu_packed(const bf16 * gate_up, bf16 * y, int rows, int ff, cudaStream_t stream);

// Fused GeGLU + TQ4 128-element Hadamard rotation into FP16 xh (for Basis::Tq4Rot128 down_proj).
// Requires n % 128 == 0.
void geglu_rot128(const bf16 * gate, const bf16 * up, __half * xh, int rows, int n, cudaStream_t stream);

// Gemma 4 NeoX split-half RoPE with optional per-dim freq_factors (proportional partial RoPE on global layers)
// and optional rot_dim <= head_dim (even). Row r uses position (*dpos + r).
// When freq_factors != nullptr (length rot_dim / 2): angle = pos * freq_base^(-2*d/rot_dim) / freq_factors[d],
// with non-finite or zero freq_factors[d] producing angle = 0 (unrotated tail dims).
void rope_proportional(
    bf16 * x,
    int rows,
    int heads,
    int head_dim,
    const int * dpos,
    float freq_base,
    const float * freq_factors,
    int rot_dim,
    cudaStream_t stream
);

// Fused Q RMSNorm (FP32 q_norm_w) + proportional/SWA NeoX RoPE in place on q [rows][n_head][head_dim].
void prep_q_norm_rope(
    bf16 * q,
    const float * q_norm_w,
    int rows,
    int n_head,
    int head_dim,
    const int * dpos,
    float eps,
    float freq_base,
    const float * freq_factors,
    int rot_dim,
    cudaStream_t stream
);

// Fused K/V prep and KV-cache write for KV-producing layers:
//   kc[slot] = RoPE(RMSNorm(k_raw, k_norm_w, eps))
//   vc[slot] = RMSNorm_no_scale(v_raw, eps)   (with_scale = false, no RoPE)
// where slot = (kv_cap > 0) ? ((*dpos + r) % kv_cap) : (*dpos + r).
// v_raw may equal k_raw (for k_eq_v layers); kc and vc must be distinct buffers.
void prep_kv_write(
    const bf16 * k_raw,
    const bf16 * v_raw,
    const float * k_norm_w,
    bf16 * kc,
    bf16 * vc,
    int rows,
    int n_head_kv,
    int head_dim,
    const int * dpos,
    int kv_cap,
    float eps,
    float freq_base,
    const float * freq_factors,
    int rot_dim,
    cudaStream_t stream
);

// Per-Layer Embeddings (PLE) input preparation:
//   model_proj: [rows][n_layer][ple_dim] BF16 (output of inp_scaled @ per_layer_model_proj^T)
//   tok_ple:    [rows][n_layer][ple_dim] BF16 (raw gathered rows of per_layer_token_embd.weight)
//   proj_norm_w:[ple_dim] FP32 (per_layer_proj_norm.weight)
//   out_layers: [n_layer][rows][ple_dim] BF16 (layer-major output)
// Computes per (r, l): (rmsnorm(model_proj / sqrt(n_embd), proj_norm_w, eps) + tok_ple * sqrt(ple_dim)) / sqrt(2).
void ple_prepare_inputs(
    const bf16 * model_proj,
    const bf16 * tok_ple,
    const float * proj_norm_w,
    bf16 * out_layers,
    int rows,
    int n_layer,
    int ple_dim,
    int n_embd,
    float eps,
    cudaStream_t stream
);

// Per-layer PLE gate multiply: out[i] = bf16(gelu_pytorch_tanh(float(gate[i])) * float(ple_in[i])).
void ple_gate_mul(const bf16 * gate, const bf16 * ple_in, bf16 * out, size_t n, cudaStream_t stream);

// Per-layer PLE post-norm + residual combine + layer_output_scale:
//   hidden[r, j] = bf16((float(hidden[r, j]) + rmsnorm(ple_proj[r], post_norm_w, eps)[j]) * layer_output_scale).
void ple_combine_residual(
    bf16 * hidden,
    const bf16 * ple_proj,
    const float * post_norm_w,
    int rows,
    int hidden_size,
    float eps,
    float layer_output_scale,
    cudaStream_t stream
);

// Final logit softcapping in place: logits[i] = softcap * tanhf(logits[i] / softcap) when softcap > 0.
void logit_softcap(float * logits, int n, float softcap, cudaStream_t stream);

// Required FP32 scratch elements for attention_swa split-K decode path.
size_t attention_swa_split_floats(int n_head, int head_dim, int max_splits);

// Computes the span hint used to pick split-K vs direct decode in attention_swa.
// Host k_min_pos acts as a sizing hint even when d_k_min_pos != nullptr (pass 0 during CUDA
// graph capture so launch topology stays invariant across normal and sparse MKKV requests).
inline int attention_swa_effective_seq(int seq_hint, int sliding_window, int k_min_pos) {
    int effective_seq = seq_hint;
    if (sliding_window > 0 && (effective_seq <= 0 || effective_seq > sliding_window)) {
        effective_seq = sliding_window;
    }
    if (k_min_pos > 0 && seq_hint > k_min_pos) {
        const int span = seq_hint - k_min_pos;
        if (effective_seq <= 0 || span < effective_seq) {
            effective_seq = span;
        }
    }
    return effective_seq;
}

// SWA + KV-sharing GQA attention (supports head_dim up to 512, arbitrary sliding_window, ring-buffered kv_cap).
//   q:          [rows][n_head][head_dim] BF16
//   kc, vc:     [kv_cap][n_head_kv][head_dim] BF16 (from own layer or donor layer when kv_shared)
//   out:        [rows][n_head][head_dim] BF16
//   sliding_window: >0 clamps keys to [max(0, q_pos - sliding_window + 1), q_pos]; <=0 is full causal [0, q_pos].
//   scale:      attention logit scale (1.0f for Gemma 4).
//   split_part: optional FP32 scratch buffer for rows == 1 split-K decode (size >= attention_swa_split_floats).
//   seq_hint:   upper bound on attended keys for choosing split count (e.g. bucket size inside a CUDA graph).
//   k_min_pos:  optional lower bound on attended key positions (>=0, default 0; used by sparse global-only KV hydration).
//               When d_k_min_pos != nullptr, k_min_pos only guides effective_seq sizing (pass 0 in CUDA graph capture).
//   d_k_min_pos: optional device-memory pointer to a per-layer int32 lower bound (authoritative mask bound when non-null).
void attention_swa(
    const bf16 * q,
    const bf16 * kc,
    const bf16 * vc,
    bf16 * out,
    int rows,
    int n_head,
    int n_head_kv,
    int head_dim,
    const int * dpos,
    int kv_cap,
    int sliding_window,
    float scale,
    float * split_part,
    int max_splits,
    int seq_hint,
    cudaStream_t stream,
    int k_min_pos = 0,
    const int * d_k_min_pos = nullptr
);

// Type conversions and deterministic FP32 argmax (lowest index on ties).
void bf16_to_f16(const bf16 * x, __half * y, size_t n, cudaStream_t stream);
void f16_to_bf16(const __half * x, bf16 * y, size_t n, cudaStream_t stream);
void f32_to_bf16(const float * x, bf16 * y, size_t n, cudaStream_t stream);
void argmax_f32(const float * x, int n, uint32_t * out, cudaStream_t stream);

}  // namespace tqllm_gemma4
