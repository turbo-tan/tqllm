#pragma once
// CUDA kernel helpers for the Muse family (Muse Glimmer dense + Muse Spark residual primitives).
// BF16 activations with FP32 accumulation (Gemma-style casting), sm_70+ compatible.
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace tqllm_muse {

using bf16 = __nv_bfloat16;

enum class PrepOut : int {
    Bf16 = 0,
    F16Plain = 1,
    F16Tq3Rot32 = 2,
    F16Tq4Rot128 = 3,
};

static constexpr int kAttnSplitScratchRows = 16;
static constexpr int kAttnDecodeMaxSplits = 64;
static constexpr int kAttnDecodeSplitStride = 132;
static constexpr int kArgmaxBlocks = 256;

// y[r] = row(tokens[r]) of embedding table; tokens on device.
void gather(const bf16 * table, const uint32_t * tokens, bf16 * y, int rows, int hidden, cudaStream_t s);

// Scale-free RMSNorm: y = x * rsqrt(mean(x^2) + eps) in FP32, cast to BF16.
// Used for Muse Glimmer embed_norm and Muse Spark weightless attention output / post-attention norms.
void rms_scaleless(const bf16 * x, bf16 * y, int rows, int n, float eps, cudaStream_t s);

// Centered / standard RMSNorm: y = (w + offset) * (x * rsqrt(mean(x^2) + eps)) in FP32, cast to BF16.
// Pass offset = 0.0f for GGUF weights (where +1 was folded at conversion) and final output_norm;
// pass offset = 1.0f for raw HF MuseGlimmerTextCenteredRMSNorm weights.
void rms_centered(const bf16 * x, const float * w, bf16 * y, int rows, int n, float eps, float offset, cudaStream_t s);

// Fused in-place scale-free embed_norm on x [rows, n] + layer-0 attn_norm into prenorm_out.
// When part != nullptr with sufficient capacity, sm_70 small-row calls split across multiple CTAs per row.
void rms_scaleless_and_prenorm(bf16 * x, const float * attn_norm_w, void * prenorm_out,
                               int rows, int n, float eps, float offset, PrepOut mode, cudaStream_t s,
                               float * part = nullptr, size_t part_floats = 0);

// Centered RMSNorm with direct basis conversion (Bf16 / F16Plain / F16Tq3Rot32 / F16Tq4Rot128).
// When part != nullptr with sufficient capacity, sm_70 small-row calls split across multiple CTAs per row.
void rms_centered_prep(const bf16 * x, const float * w, void * out,
                       int rows, int n, float eps, float offset, PrepOut mode, cudaStream_t s,
                       float * part = nullptr, size_t part_floats = 0);

// Fused norm / residual / SwiGLU -> FQ4 per-token INT8 B-fragment tiles + Fq4ActGrp metadata (1 <= rows <= 16, n <= 8192 / ff <= 20480).
void rms_scaleless_and_prenorm_fq4(bf16 * x, const float * attn_norm_w, void * x_tiles, void * act_meta,
                                   int rows, int n, float eps, float offset, cudaStream_t s);
void rms_centered_prep_fq4(const bf16 * x, const float * w, void * x_tiles, void * act_meta,
                           int rows, int n, float eps, float offset, cudaStream_t s);
void post_resid_prenorm_prep_fq4(const bf16 * pr, const float * post_w, float post_eps, float post_offset,
                                 bf16 * x, const float * next_w, float next_eps, float next_offset,
                                 void * x_tiles, void * act_meta, int rows, int n, cudaStream_t s,
                                 bf16 * feat_dst = nullptr, size_t feat_stride = 0);
void swiglu_prep_fq4(const bf16 * gate_in, const bf16 * up_in, size_t in_stride,
                     void * x_tiles, void * act_meta, void * scratch_f16, int rows, int ff, cudaStream_t s);
void swiglu_prep_fq4_part1(const bf16 * gate_in, const bf16 * up_in, size_t in_stride,
                           void * scratch_f16, float * local_amax_out, bool sysmem_out,
                           int rows, int ff, cudaStream_t s);
void swiglu_prep_fq4_part2(const void * scratch_f16, const float * peer_amax, bool sysmem_peer,
                           void * x_tiles, void * act_meta, int rows, int ff, cudaStream_t s);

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

// Fused per-head QK-norm + optional RoPE + KV cache write (supports packed qkvg or unpacked q/k/v).
void prep_qkv(const bf16 * q_in, size_t q_in_stride,
              const bf16 * k_in, size_t k_in_stride,
              const bf16 * v_in, size_t v_in_stride,
              const float * q_norm_w, const float * k_norm_w,
              bf16 * q_out, bf16 * kc, bf16 * vc,
              int rows, int n_head, int n_head_kv, int head_dim, int rot_dim,
              float eps, const int * dpos, bool do_rope, float theta, bool interleaved,
              int ring, cudaStream_t s, const int * d_tree_dep = nullptr);

// Same as prep_qkv for HD = 128 global layers (ring == 0), writing symmetric Q4-g32 K/V planes:
// kc_q/vc_q: [pos][n_head_kv][64 bytes], kc_s/vc_s: [pos][n_head_kv][4 half scales].
void prep_qkv_q4(const bf16 * q_in, size_t q_in_stride,
                 const bf16 * k_in, size_t k_in_stride,
                 const bf16 * v_in, size_t v_in_stride,
                 const float * q_norm_w, const float * k_norm_w,
                 bf16 * q_out, uint8_t * kc_q, uint8_t * vc_q,
                 __half * kc_s, __half * vc_s,
                 int rows, int n_head, int n_head_kv, int head_dim, int rot_dim,
                 float eps, const int * dpos, bool do_rope, float theta, bool interleaved,
                 cudaStream_t s);

// Generalized global NoPE KV writer (HD = 128, ring == 0) with independent k_bits and v_bits in {16, 8, 4}:
// 16: BF16 [pos][n_head_kv][128 bf16], 8: symmetric Q8-g32 [pos][n_head_kv][128 int8] + [4 half],
// 4: symmetric Q4-g32 [pos][n_head_kv][64 uint8] + [4 half].
void prep_qkv_quant(const bf16 * q_in, size_t q_in_stride,
                    const bf16 * k_in, size_t k_in_stride,
                    const bf16 * v_in, size_t v_in_stride,
                    const float * q_norm_w, const float * k_norm_w,
                    bf16 * q_out, void * kc, void * vc,
                    __half * kc_s, __half * vc_s,
                    int k_bits, int v_bits,
                    int rows, int n_head, int n_head_kv, int head_dim,
                    float eps, const int * dpos, cudaStream_t s);

// Fused causal / SWA GQA attention (HD = 128) + sigmoid output gate + basis preparation for o_proj.
// `gate` and `gate_stride` (in bf16 elements) must satisfy 8-byte alignment (gate_stride % 4 == 0).
// When `picks != nullptr`, reads picked KV cache positions directly (`picks[row * pick_width + k]`) for active
// rows in `row_mask` without gathering K/V rows (bit-identical to gathering into a contiguous buffer).
void attention_hd128_gated(const bf16 * q, const bf16 * kc, const bf16 * vc,
                           const bf16 * gate, size_t gate_stride,
                           void * out, float * part, const int * dpos,
                           int rows, int seq_hint, int n_head, int n_head_kv,
                           float scale, int window, int ring, PrepOut mode, cudaStream_t s,
                           const int * d_tree_dep = nullptr, const uint16_t * d_tree_anc = nullptr,
                           const int32_t * picks = nullptr, int pick_width = 0,
                           uint32_t row_mask = 0xffffffffu);

// Same as attention_hd128_gated for Q4-g32 K/V planes (global NoPE layers, ring == 0).
void attention_hd128_gated_q4(const bf16 * q, const uint8_t * kc_q, const uint8_t * vc_q,
                              const __half * kc_s, const __half * vc_s,
                              const bf16 * gate, size_t gate_stride,
                              void * out, float * part, const int * dpos,
                              int rows, int seq_hint, int n_head, int n_head_kv,
                              float scale, PrepOut mode, cudaStream_t s);

// Generalized global NoPE GQA attention (HD = 128, ring == 0) with independent k_bits and v_bits in {16, 8, 4}.
void attention_hd128_gated_quant(const bf16 * q, const void * kc, const void * vc,
                                 const __half * kc_s, const __half * vc_s,
                                 int k_bits, int v_bits,
                                 const bf16 * gate, size_t gate_stride,
                                 void * out, float * part, const int * dpos,
                                 int rows, int seq_hint, int n_head, int n_head_kv,
                                 float scale, PrepOut mode, cudaStream_t s,
                                 const int * d_tree_dep = nullptr, const uint16_t * d_tree_anc = nullptr,
                                 const int32_t * picks = nullptr, int pick_width = 0,
                                 uint32_t row_mask = 0xffffffffu);

// Per-layer KV plane compaction descriptor for speculative tree verification commit.
struct MuseTreeKvDesc {
    void * kc = nullptr;
    void * vc = nullptr;
    __half * kc_s = nullptr;
    __half * vc_s = nullptr;
    size_t row_bytes_k = 0;
    size_t row_bytes_v = 0;
    size_t row_bytes_s = 0;
    int ring = 0;
};

void compact_tree_kv(const MuseTreeKvDesc * d_descs, int n_layers, const int * d_path, int m, int pos, cudaStream_t s);
void compact_tree_feat(bf16 * feat, size_t feat_dim, const int * d_path, int m, cudaStream_t s);

// Shared split-K partial merge + sigmoid output gate + basis prep for HD = 128 decode/verify.
void attention_hd128_merge_gate(const float * part, const bf16 * gate, size_t gate_stride,
                                void * out, int rows, int n_head, int n_splits,
                                PrepOut mode, cudaStream_t s,
                                uint32_t row_mask = 0xffffffffu);

// Muse attention output gate before o_proj: y[i] = attn_out[i] * sigmoid(gate[i]).
void attn_sigmoid_gate(const bf16 * attn_out, const bf16 * gate, bf16 * y, size_t n, cudaStream_t s);

// Fused post-norm on pr + residual add into x + optional next pre-norm with basis preparation.
// When part != nullptr with sufficient capacity, sm_70 small-row calls split across multiple CTAs per row.
void post_resid_prenorm_prep(const bf16 * pr, const float * post_w, float post_eps, float post_offset,
                             bf16 * x, const float * next_w, float next_eps, float next_offset,
                             void * next_out, int rows, int n, PrepOut next_mode, cudaStream_t s,
                             float * part = nullptr, size_t part_floats = 0);

// Muse SwiGLU MLP activation: y[i] = silu(gate[i]) * up[i].
void swiglu(const bf16 * gate, const bf16 * up, bf16 * y, size_t n, cudaStream_t s);

// Fused SwiGLU + basis preparation (supports packed gate_up [rows, 2*ff] or unpacked gate/up [rows, ff]).
void swiglu_prep(const bf16 * gate_in, const bf16 * up_in, size_t in_stride,
                 void * out, int rows, int ff, PrepOut mode, cudaStream_t s);

// Standard residual add (Muse Glimmer): x[i] += y[i].
void residual_add(bf16 * x, const bf16 * y, size_t n, cudaStream_t s);

// Norm-preserving residual gate (Muse Spark): out[r, d] = alpha[d] * stream[r, d] + beta[d] * branch[r, d].
void norm_preserving_residual(const bf16 * stream, const bf16 * branch, const bf16 * alpha, const bf16 * beta,
                              bf16 * out, int rows, int hidden, cudaStream_t s);

// Final logit output_multiplier and optional tanh softcap:
// logits[i] = (softcap > 0) ? softcap * tanh((logits[i] * logit_scale) / softcap) : (logits[i] * logit_scale).
void logit_scale_softcap(float * logits, size_t n, float logit_scale, float softcap, cudaStream_t s);

// Fused logit scale + tanh softcap (in-place on logits) + deterministic greedy argmax into *out_amax.
void logit_scale_softcap_argmax(float * logits, size_t n, float logit_scale, float softcap,
                                float * part_v, uint32_t * part_i, uint32_t * out_amax, cudaStream_t s);

// Batched fused logit scale + tanh softcap + deterministic greedy argmax across `rows` contiguous rows.
// part_v and part_i must hold rows * kArgmaxBlocks elements; out_amax must hold rows elements.
void logit_scale_softcap_argmax_rows(float * logits, int rows, size_t n, float logit_scale, float softcap,
                                     float * part_v, uint32_t * part_i, uint32_t * out_amax, cudaStream_t s);

// Volta (sm_70) FP16 GEMM interop helpers.
void bf16_to_f16(const bf16 * x, __half * y, size_t n, cudaStream_t s);
void f16_to_bf16(const __half * x, bf16 * y, size_t n, cudaStream_t s);
void bf16_to_f32(const bf16 * x, float * y, size_t n, cudaStream_t s);

// In-process 2-GPU Tensor Parallel (TP=2) zero-copy mapped host staging and fused all-reduce + norm + basis prep.
void tp_stage_sysmem_bf16(const bf16 * src, bf16 * dst_sysmem, size_t n_bf16, cudaStream_t s);
void tp_stage_sysmem_u32(const void * src, void * dst_sysmem, size_t n_u32, cudaStream_t s);
void tp_sysmem_bf16_to_local(const bf16 * src_sysmem, bf16 * dst_local, size_t n_bf16, cudaStream_t s);
void tp_stage_pos_and_tokens_u32(int * dpos, int pos_val, const uint32_t * src_tok,
                                 uint32_t * dst_sysmem, size_t n_tok, cudaStream_t s);
void tp_load_pos_and_tokens_u32(const uint32_t * src_sysmem, const int * src_dpos, const uint32_t * src_tok,
                                int * dst_dpos, uint32_t * dst_tok, size_t n_tok, cudaStream_t s);
void tp_stage_pair_sysmem_u2(const void * src_a, size_t bytes_a, const void * src_b, size_t bytes_b,
                             void * dst_sysmem, cudaStream_t s);
void tp_load_pair_sysmem_u2(const void * src_sysmem, void * dst_a, size_t bytes_a,
                            void * dst_b, size_t bytes_b, cudaStream_t s);

void tp_post_resid_prenorm_prep(const bf16 * pr0, const bf16 * pr1,
                                const float * post_w, float post_eps, float post_offset,
                                bf16 * x, const float * next_w, float next_eps, float next_offset,
                                void * next_out, int rows, int n, PrepOut next_mode, cudaStream_t s,
                                bool sysmem_p0 = false, bool sysmem_p1 = false);

void tp_stage_sysmem_f16s(const float * src_f32, __half * dst_f16s, int rows, int n, cudaStream_t s);

void tp_post_resid_prenorm_prep_f32q16(const float * local_f32, const float * peer_f32,
                                       const __half * peer_f16s, bool use_sysmem_f16s,
                                       const float * post_w, float post_eps, float post_offset,
                                       bf16 * x, const float * next_w, float next_eps, float next_offset,
                                       void * next_out, void * fq4_xt, void * fq4_meta, bool emit_fq4,
                                       int rows, int n, PrepOut next_mode, cudaStream_t s,
                                       bf16 * feat_dst = nullptr, size_t feat_stride = 0);

// TP=2 sharded vocab logit scale + softcap + per-half argmax across `rows` rows.
void tp_logit_scale_softcap_half_argmax_rows(float * logits_half, int rows, size_t v_half, uint32_t vocab_offset,
                                             float logit_scale, float softcap,
                                             float * part_v, uint32_t * part_i,
                                             float * out_best_v, uint32_t * out_best_i, cudaStream_t s);

// TP=2 merge of Rank 0 and Rank 1 per-row (best_v, best_i) into global greedy argmax indices.
void tp_merge_argmax_rows(const float * v0, const uint32_t * i0,
                          const float * v1, const uint32_t * i1,
                          uint32_t * out_amax, int rows, cudaStream_t s,
                          uint32_t * out_host_map = nullptr);

// TP=2 full-vocab logit gather [rows][v_half] + [rows][v_full - v_half] -> [rows][v_full].
void tp_gather_vocab_rows(const float * half0, const float * half1,
                          float * full_out, int rows, size_t v_half, size_t v_full, cudaStream_t s);

// TP=2 merge of Rank 0 and Rank 1 per-row top-16 candidates into global top-16 (for DFlash2 HeadTopkFn).
void tp_merge_topk16_rows(const float * v0, const uint32_t * i0,
                          const float * v1, const uint32_t * i1, uint32_t vocab_offset1,
                          float * out_v, uint32_t * out_i, int rows, cudaStream_t s);

}  // namespace tqllm_muse
