#pragma once
// CUDA kernel helpers for the Muse family (Muse Glimmer dense + Muse Spark residual primitives).
// BF16 activations with FP32 accumulation (Gemma-style casting), sm_70+ compatible.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace tqllm_muse {

using bf16 = __nv_bfloat16;

// y[r] = row(tokens[r]) of embedding table; tokens on device.
void gather(const bf16 * table, const uint32_t * tokens, bf16 * y, int rows, int hidden, cudaStream_t s);

// Scale-free RMSNorm: y = x * rsqrt(mean(x^2) + eps) in FP32, cast to BF16.
// Used for Muse Glimmer embed_norm and Muse Spark weightless attention output / post-attention norms.
void rms_scaleless(const bf16 * x, bf16 * y, int rows, int n, float eps, cudaStream_t s);

// Centered / standard RMSNorm: y = (w + offset) * (x * rsqrt(mean(x^2) + eps)) in FP32, cast to BF16.
// Pass offset = 0.0f for GGUF weights (where +1 was folded at conversion) and final output_norm;
// pass offset = 1.0f for raw HF MuseGlimmerTextCenteredRMSNorm weights.
void rms_centered(const bf16 * x, const float * w, bf16 * y, int rows, int n, float eps, float offset, cudaStream_t s);

// Per-head QK-norm on [rows][heads][head_dim] with per-dimension scale w[head_dim] (in-place or out-of-place).
// In Muse GGUFs, attn_q_norm carries qk_scale_factor and attn_k_norm is ones.
void qk_norm(const bf16 * x, const float * w, bf16 * y, int rows, int heads, int head_dim, float eps, cudaStream_t s);

// Rotary embedding on [rows][heads][head_dim] at positions (*dpos + row), rotating first rot_dim dims.
// interleaved = true: NORM layout (pairs (2d, 2d+1), used by llama.cpp Muse GGUFs).
// interleaved = false: NeoX rotate_half layout (pairs (d, d + rot_dim/2), used by raw HF checkpoints).
void rope(bf16 * x, int rows, int heads, int head_dim, int rot_dim, const int * dpos, float theta,
          bool interleaved, cudaStream_t s);

// Writes k, v [rows][kv_dim] into cache at slot (*dpos + row) (or (*dpos + row) % ring when ring > 0).
void cache_write(const bf16 * k, const bf16 * v, bf16 * kc, bf16 * vc, int rows, int kv_dim,
                 const int * dpos, int ring, cudaStream_t s);

// Muse attention output gate before o_proj: y[i] = attn_out[i] * sigmoid(gate[i]).
void attn_sigmoid_gate(const bf16 * attn_out, const bf16 * gate, bf16 * y, size_t n, cudaStream_t s);

// Muse SwiGLU MLP activation: y[i] = silu(gate[i]) * up[i].
void swiglu(const bf16 * gate, const bf16 * up, bf16 * y, size_t n, cudaStream_t s);

// Standard residual add (Muse Glimmer): x[i] += y[i].
void residual_add(bf16 * x, const bf16 * y, size_t n, cudaStream_t s);

// Norm-preserving residual gate (Muse Spark): out[r, d] = alpha[d] * stream[r, d] + beta[d] * branch[r, d].
void norm_preserving_residual(const bf16 * stream, const bf16 * branch, const bf16 * alpha, const bf16 * beta,
                              bf16 * out, int rows, int hidden, cudaStream_t s);

// Final logit output_multiplier and optional tanh softcap:
// logits[i] = (softcap > 0) ? softcap * tanh((logits[i] * logit_scale) / softcap) : (logits[i] * logit_scale).
void logit_scale_softcap(float * logits, size_t n, float logit_scale, float softcap, cudaStream_t s);

// Volta (sm_70) FP16 GEMM interop helpers.
void bf16_to_f16(const bf16 * x, __half * y, size_t n, cudaStream_t s);
void f16_to_bf16(const __half * x, bf16 * y, size_t n, cudaStream_t s);
void bf16_to_f32(const bf16 * x, float * y, size_t n, cudaStream_t s);

}  // namespace tqllm_muse
