#pragma once
#include "kv_qsa.cuh"  // QsaDeviceSelection, selected attention (src/formats/kv)
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <climits>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace tqllm_cuda {
#ifdef __CUDACC__
__device__ __forceinline__ float gdn_ld(const float * p, int64_t i, bool f16) {
    return f16 ? __half2float(__ldg(reinterpret_cast<const __half *>(p) + i)) : __ldg(p + i);
}
__device__ __forceinline__ void gdn_st(float * p, int64_t i, float v, bool f16) {
    if (f16) reinterpret_cast<__half *>(p)[i] = __float2half_rn(v);
    else p[i] = v;
}
#endif
// F32 residual and norm tensors use [tokens][streams][hidden], matching reference HC math.
void hc_init(const float * embedding, float * residual, int hidden, int streams, int tokens, cudaStream_t);
void fn_gather_q5k_rows_f32(const uint8_t * table, const int * ids, float * out, int hidden, int n, int vocab, cudaStream_t);
void fn_gather_q5k_rows_bf16(const uint8_t * table, const int * ids, __nv_bfloat16 * out, int hidden, int n, int vocab, cudaStream_t);
// Device PLE gather (IQ4_NL): hashes tokens + history tail on device and dequantizes into [n][hidden] fp32.
constexpr int kMaxPleNgram = 8;
constexpr int kPleMetaInts = 8;  // [0] = hist_tail_len, [1..7] = hist_tail[0..6] (most recent first)
struct PleHashDevice {
    int ngram = 0, heads_per_ngram = 0, eos = 0, ple_dim = 0;
    const uint64_t * multipliers = nullptr;
    const uint64_t * offsets = nullptr;
    const uint64_t * vocab_sizes = nullptr;
};
void fn_gather_ple_iq4nl(const uint8_t * table, const int * meta, const int * toks, float * out,
                         const PleHashDevice & cfg, int n, cudaStream_t);
// Fused MTP pre-projection: Q5_K token_embd gather + enorm + hnorm + [en | hn] concat across streams into [n][hc][2*h].
bool fn_mtp_embed_hnorm_cat(const uint8_t * table, const int * ids, const float * h_rows,
                             const float * enorm_w, const float * hnorm_w, float * cat,
                             int h, int hc, int n, int vocab, float eps, cudaStream_t);
// DFlash2 features: each token's residual [streams][hidden] averaged over the streams, BF16 rows y_stride apart
void hc_mean_bf16(const float * x, int n, int streams, int hidden, __nv_bfloat16 * y, int64_t y_stride, cudaStream_t);
void hc_mean_bf16(const __nv_bfloat16 * x, int n, int streams, int hidden, __nv_bfloat16 * y, int64_t y_stride, cudaStream_t);
// hc_combine (out of place) followed by hc_norm_bf16 on its output in one launch: bit-identical to the pair
void hc_combine_norm_bf16(const float * residual, const float * block_out, const float * inject_logits, const float * gamma, float * combined,
                          float * normalized, __nv_bfloat16 * normalized_bf16, int hidden, int streams, int tokens, float epsilon, cudaStream_t);
void hc_combine_norm(const float * residual, const float * block, const float * inject, const float * gamma, float * combined, float * normed,
                     int h, int c, int n, float eps, cudaStream_t s);
void hc_norm(const float * residual, const float * gamma, float * normalized,
              int hidden, int streams, int tokens, float epsilon, cudaStream_t);
void hc_low_silu(float * low_rank, int count, int streams, cudaStream_t);
// rows [n][ld] of the stacked down + inject GEMM -> FP16 silu(low / streams) [n][low] (= hc_low_silu then the conversion)
// and inject [n][streams] (columns low .. low + streams)
void hc_low_split_h(const float * stacked, int ld, int low, int streams, __half * low_h, float * inject, int n, cudaStream_t);
// _bf16 variants: the same results plus their BF16 images (bit-identical to f32_to_bf16 of the f32 outputs)
void hc_norm_bf16(const float * residual, const float * gamma, float * normalized, __nv_bfloat16 * normalized_bf16,
                  int hidden, int streams, int tokens, float eps, cudaStream_t);
void hc_low_silu_bf16(float * low_rank, __nv_bfloat16 * low_rank_bf16, int count, int streams, cudaStream_t);
// _rs variants: the norm keeps only its row scale (rs [tokens * streams]) and BF16 image; the mix recomputes the normalized
// value from (residual, rs, gamma) exactly as hc_norm does, so hc_mix_rs == hc_mix(hc_norm(...)) bit for bit
void hc_norm_rs_bf16(const float * residual, const float * gamma, float * rs, __nv_bfloat16 * normalized_bf16,
                     int hidden, int streams, int tokens, float eps, cudaStream_t);
// the same with an FP16 image (mixer weights in a quantised format read FP16 activations)
// normalized_bf16 (optional): also the BF16 image, for a BF16 projection beside the quantised one (8-bit mixers: BF16 inject)
void hc_norm_rs_h(const float * residual, const float * gamma, float * rs, __half * normalized_h, int h, int c, int n, float eps,
                  cudaStream_t stream, __nv_bfloat16 * normalized_bf16 = nullptr,
                  uint8_t * mxfp8_out = nullptr, uint8_t * mxfp8_scales = nullptr);
void hc_combine_norm_rs_h(const float * residual, const float * block_out, const float * inject_logits, float * out, const float * gamma,
                          float * rs, __half * normalized_h, int h, int c, int n, float eps, cudaStream_t stream,
                          __nv_bfloat16 * normalized_bf16 = nullptr,
                          uint8_t * mxfp8_out = nullptr, uint8_t * mxfp8_scales = nullptr);
// BF16 wide rows (the layer-major prefill's residual storage): read as fp32, the combined rows written rounded to BF16, their
// sum of squares and image taken from the rounded values; the fp32-input form writes BF16 rows from fp32 ones (after a PLE)
void hc_norm_rs_h(const __nv_bfloat16 * residual, const float * gamma, float * rs, __half * normalized_h, int h, int c, int n, float eps,
                  cudaStream_t stream, __nv_bfloat16 * normalized_bf16 = nullptr,
                  uint8_t * mxfp8_out = nullptr, uint8_t * mxfp8_scales = nullptr);
void hc_combine_norm_rs_h(const float * residual, const float * block_out, const float * inject_logits, __nv_bfloat16 * out, const float * gamma,
                          float * rs, __half * normalized_h, int h, int c, int n, float eps, cudaStream_t stream,
                          __nv_bfloat16 * normalized_bf16 = nullptr,
                          uint8_t * mxfp8_out = nullptr, uint8_t * mxfp8_scales = nullptr);
void hc_combine_norm_rs_h(const __nv_bfloat16 * residual, const float * block_out, const float * inject_logits, __nv_bfloat16 * out, const float * gamma,
                          float * rs, __half * normalized_h, int h, int c, int n, float eps, cudaStream_t stream,
                          __nv_bfloat16 * normalized_bf16 = nullptr,
                          uint8_t * mxfp8_out = nullptr, uint8_t * mxfp8_scales = nullptr);
void wide_unpack(const __nv_bfloat16 * rows, float * out, int64_t count, cudaStream_t);
void wide_pack(const float * rows, __nv_bfloat16 * out, int64_t count, cudaStream_t);
void hc_mix_rs(const float * residual, const float * rs, const float * gamma, const float * gate_logits, float * mixed,
               int hidden, int streams, int tokens, cudaStream_t, __half * mixed_h = nullptr);
void hc_mix_rs_h(const float * residual, const float * rs, const float * gamma, const __half * gate_logits, float * mixed,
                 int hidden, int streams, int tokens, cudaStream_t, __half * mixed_h = nullptr, __nv_bfloat16 * mixed_bf16 = nullptr);  // FP16 gate logits; mixed_h: + FP16 image
void hc_mix_rs_h(const __nv_bfloat16 * residual, const float * rs, const float * gamma, const __half * gate_logits, float * mixed,
                 int hidden, int streams, int tokens, cudaStream_t, __half * mixed_h = nullptr, __nv_bfloat16 * mixed_bf16 = nullptr);
void hc_up_mix_rs_h(const __half * up_w, const __half * lowh, const __nv_bfloat16 * residual, const float * rs, const float * gamma,
                    int h, int c, int lr, int n, __half * outh, __nv_bfloat16 * outb, cudaStream_t);
void hc_mix(const float * normalized, const float * gate_logits, float * mixed,
             int hidden, int streams, int tokens, cudaStream_t);
// Decode blocks (1-8 rows) on BF16 mixer weights, bit-identical to the launches they replace (tests/glue_fuse.cu):
// the down projection with hc_low_silu_bf16 on its rows and the inject projection, both on the norm's BF16 image, in one
// launch (fn_gemv_bf16x_tokens' block-per-row shapes only; false: not taken, nothing launched)
bool hc_down_inject_bf16x(const __nv_bfloat16 * w_down, const __nv_bfloat16 * w_inject, const __nv_bfloat16 * normalized_bf16,
                          float * low_rank, __nv_bfloat16 * low_rank_bf16, float * inject, int low_rows, int streams, int cols,
                          int tokens, int c, cudaStream_t);
// the up projection (fn_gemv_bf16_tokens' short-row path) and hc_mix in one launch (4 streams); mixed_h / mixed_bf16: the
// FP16 / BF16 images of the mixed rows (optional); false: not taken
bool hc_up_mix_bf16(const __nv_bfloat16 * w_up, const float * low_rank, const float * normalized, float * mixed, __half * mixed_h,
                    __nv_bfloat16 * mixed_bf16, int hidden, int streams, int low_rows, int tokens, cudaStream_t);
// hc_combine followed by hc_norm_rs_bf16 in one kernel (out may alias residual): bit-identical to the pair
void hc_combine_norm_rs_bf16(const float * residual, const float * block_out, const float * inject_logits, float * out, const float * gamma,
                             float * rs, __nv_bfloat16 * normalized_bf16, int h, int c, int tokens, float epsilon, cudaStream_t);
void hc_combine(const float * residual, const float * block_out, const float * inject_logits, float * out,
                 int hidden, int streams, int tokens, cudaStream_t);
void ple_gate(const float * key_norm, const float * query_norm, float * gates,
               int hidden, int streams, int tokens, cudaStream_t);
void ple_broadcast(const float * value, const float * gates, float * gated,
                    int hidden, int streams, int tokens, cudaStream_t);
// History is oldest-first [(kernel-1)*dilation][channels]. All buffers must be disjoint.
void ple_conv(const float * normalized, const float * history, const float * kernel, float * out, float * next_history,
               int channels, int tokens, int kernel_size, int dilation, cudaStream_t);
void ple_apply(const float * hidden, const float * gated, const float * conv, float * out, int count, cudaStream_t);
// Packed Q/K/V [tokens][2*kheads*dim + vheads*dim]; state [vheads][value][key].
// Inputs and state stay F32. GGUF tiles value heads; FITQ keeps the source
// checkpoint's adjacent groups of value heads per key head.
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr int gdn_key_head(int head, int kh, int vh, bool grouped) {
    return grouped ? head / (vh / kh) : head % kh;
}
size_t fn_gdn_workspace_bytes();
void fn_gdn_release_workspaces();
void fn_gdn(const float * qkv, const float * alpha, const float * beta, const float * neg_a,
            const float * dt_bias, const float * state, float * next_state, float * out,
            int kheads, int vheads, int dim, int tokens, float epsilon, cudaStream_t, bool state_f16 = false, bool grouped = false);
void fn_gdn_fused(const float * qkv, const float * history, const float * conv_w, float * next_history, float * conv_out,
                  const float * alpha, const float * beta, const float * neg_a, const float * bias,
                  const float * state, float * next_state, float * out,
                  int kh, int vh, int dim, int n, float eps, cudaStream_t, bool state_f16 = false, bool grouped = false);
struct GdnFusedSeqs {
    static constexpr int kMax = 128;
    int count = 0, off[kMax] = {}, n[kMax] = {};
    const float * history[kMax] = {};
    float * next_history[kMax] = {};
    float * conv_out[kMax] = {};
    const float * state[kMax] = {};
    float * next_state[kMax] = {};
    bool f16 = false;
};
void fn_gdn_fused_multi(const float * qkv, const float * conv_w, const float * alpha, const float * beta, const float * neg_a,
                        const float * bias, const GdnFusedSeqs & seqs, float * out,
                        int kh, int vh, int dim, float eps, cudaStream_t, bool grouped = false);
// Decode blocks of several sequences in one launch: rows [off, off + n) of qkv / alpha / beta / out belong to sequence q
// (contiguous, in order), which reads state[q] and writes next[q]. Per sequence the same per-token math as fn_gdn
// (bit-identical) for blocks under the chunked-kernel threshold.
struct GdnSeqs {
    static constexpr int kMax = 128;
    int count = 0, off[kMax] = {}, n[kMax] = {};
    const float * state[kMax] = {};
    float * next[kMax] = {};
    bool f16 = false;
};
void fn_gdn_multi(const float * qkv, const float * alpha, const float * beta, const float * neg_a, const float * dt_bias,
                  const GdnSeqs & seqs, float * out, int kheads, int vheads, int dim, float epsilon, cudaStream_t, bool grouped = false);
// Same as fn_gdn, also writing the state after every token to states[t][vheads][value][key] (speculative rollback).
// Prefills of at least n tokens use the chunked gated-delta kernel (0: never; default 64). Tests.
void fn_gdn_set_chunk_min(int n);
void fn_gdn_set_kh(int on);
// the per-token kernel's value columns per warp, 2 / 4 / 8 (tests; 0: by device)
void fn_gdn_set_vpw(int v);
// fn_gdn's first launch: q / k normalised ([n][2 kh][dim], q times 1 / sqrt(dim)) and the gates ([n][vh][decay, beta])
void fn_gdn_prep_gates(const float * qkv, const float * alpha, const float * beta, const float * neg_a, const float * bias, float * qk,
                       float * gates, int kh, int vh, int dim, int tokens, float eps, cudaStream_t);
void h_to_f32(const __half * x, float * y, int64_t n, cudaStream_t);
// the FP16 image of fn_gated_rms / fn_attention_gate's output (the input of a quantised projection; same values)
void fn_gated_rms_h(const float * x, const float * gate, const float * weight, __half * out, int heads, int dim, int tokens, float eps, cudaStream_t,
                    uint8_t * x8 = nullptr, uint8_t * mx_sx = nullptr);
void fn_gated_rms_h(const float * x, const __half * gate, const float * weight, __half * out, int heads, int dim, int tokens, float eps, cudaStream_t,
                    uint8_t * x8 = nullptr, uint8_t * mx_sx = nullptr);
// ple_conv on FP16 input rows (the GDN qkv projection's FP16 output in prefill); history and output stay fp32
void ple_conv(const __half * x, const float * history, const float * kernel, float * out, float * next_history,
              int channels, int tokens, int taps, int dilation, cudaStream_t);
void fn_attention_gate_h(const float * in, const float * qg, __half * out, int heads, int dim, int tokens, cudaStream_t,
                         uint8_t * x8 = nullptr, uint8_t * mx_sx = nullptr);
// out_h (decode blocks, < 64 rows): also the FP16 image of out (what a conversion of it gives)
void fn_gated_rms(const float * x, const float * gate, const float * weight, float * out,
                  int heads, int dim, int tokens, float epsilon, cudaStream_t, __half * out_h = nullptr);
// Text-only positions. An interleaved query input stores [q|gate] per head.
void fn_norm_rope(const float * x, const float * weight, float * out, int heads, int dim,
                  int tokens, int position, int rotary, float theta, float epsilon, bool interleaved, cudaStream_t);
// cosine / sine of every position 0 .. last (at least) for one (rotary, theta) on the current device, [position][rotary / 2]:
// the double expressions of fn_norm_rope's per-element path, so the same floats. Built (grown) outside graph capture only:
// nullptr inside a capture that would need a larger table, or with fn_set_rope_positions(false) (tests: the reference path).
const float2 * fn_rope_positions(int64_t last, int rotary, float theta, cudaStream_t);
void fn_set_rope_positions(bool on);
// Image prompts (interleaved M-RoPE): one sequence's own table in fn_rope_positions' layout, indexed by K/V position.
// Position c < npos takes (t, h, w) = mpos[3 c ..] (device ints) per pair (ggml IMROPE: pair j reads h when j % 3 == 1 and
// j < 3 * sec_h, w when j % 3 == 2 and j < 3 * sec_w, else t); later positions are text at c - rdelta. The same double
// expressions as fn_rope_positions, so a text position's floats equal the shared table's at its RoPE position.
void fn_rope_table_mrope(float2 * table, int64_t positions, const int * mpos, int npos, int rdelta, int rotary, float theta,
                         int sec_h, int sec_w, cudaStream_t);
// While set (table non-null), every norm / RoPE of this rotary and theta reads `table` (positions rows) in place of the
// shared one: fn_rope_positions returns it, fn_norm_rope's prefill blocks read it, the multi-sequence table refuses.
// One sequence at a time (the engine sets it around that sequence's prefill and decode steps); nullptr clears it.
void fn_set_rope_override(const float2 * table, int64_t positions, int rotary, float theta);
bool fn_rope_override_on();
// a decode block (< 64 rows) of one sequence: fn_norm_rope of q (interleaved) and of k, k written as BF16 to k_cache and v
// converted to BF16 into v_cache (rows [n][kvheads][dim] from the sequence's position), in one launch; bit-identical to
// fn_norm_rope + fn_norm_rope + f32_to_bf16 x 2 + the row copies. false (nothing launched): no position table (fn_rope_positions)
bool fn_attention_prep(const float * qg, const float * k, const float * v, const float * q_weight, const float * k_weight, float * q,
                       __nv_bfloat16 * k_cache, __nv_bfloat16 * v_cache, int heads, int kvheads, int dim, int tokens, int position,
                       int rotary, float theta, float epsilon, cudaStream_t, bool cache_linear = false);
bool fn_attention_prep_dpos(const float * qg, const float * k, const float * v, const float * q_weight, const float * k_weight, float * q,
                            __nv_bfloat16 * k_cache_base, __nv_bfloat16 * v_cache_base, int heads, int kvheads, int dim, int tokens,
                            const int * d_pos, int max_pos, int rotary, float theta, float epsilon, cudaStream_t,
                            bool cache_linear = false);
// Correctness path below the indexer's budget; refuses longer contexts instead of omitting QSA.
void fn_dense_attention(const float * query, const __nv_bfloat16 * keys, const __nv_bfloat16 * values,
                        float * out, int heads, int kvheads, int dim, int tokens, int position, cudaStream_t,
                        float * workspace = nullptr);
void fn_dense_attention_dpos(const float * query, const __nv_bfloat16 * keys, const __nv_bfloat16 * values,
                             float * out, int heads, int kvheads, int dim, int tokens, const int * d_pos, int max_pos,
                             cudaStream_t, float * workspace = nullptr);
void fn_attention_split_gqa(const float * q, const __nv_bfloat16 * k, const __nv_bfloat16 * v, float * part,
                            int heads, int kvheads, int dim, int n, int pos, const int * d_pos, int chunk, int splits, cudaStream_t s);
// Tree-verify equivalents (d_par[0]=-1, d_par[i]<i, d_dep[i]=depth of node i); qwen4exp_tree.cu
void ple_conv_tree(const float * x, const float * history, const float * kernel, const int * d_par, float * out,
                   int channels, int tokens, int taps, int dilation, cudaStream_t);
void ple_conv_tree(const __half * x, const float * history, const float * kernel, const int * d_par, float * out,
                   int channels, int tokens, int taps, int dilation, cudaStream_t);
void fn_gdn_tree(const float * qkv, const float * alpha, const float * beta, const float * neg_a, const float * bias,
                 const float * state, float * out, const int * d_par, float * qk_ws, float * gates_ws,
                 int kheads, int vheads, int dim, int tokens, float epsilon, cudaStream_t, bool state_f16 = false);
bool fn_attention_prep_tree(const float * qg, const float * k, const float * v, const float * q_weight, const float * k_weight,
                            float * q, __nv_bfloat16 * k_cache_base, __nv_bfloat16 * v_cache_base, int heads, int kvheads, int dim,
                            int tokens, const int * d_pos, const int * d_dep, int max_pos, int rotary, float theta, float epsilon,
                            cudaStream_t, bool cache_linear = false);
void fn_dense_attention_tree(const float * query, const __nv_bfloat16 * keys, const __nv_bfloat16 * values, float * out,
                             int heads, int kvheads, int dim, int tokens, const int * d_pos, const int * d_par,
                             int max_pos, cudaStream_t, float * workspace);
// floats of split workspace fn_dense_attention uses (0: none); a caller's workspace keeps the call free of allocations
// (capturable: a cudaMallocAsync in a CUDA graph becomes graph-owned memory mapped at every launch)
size_t fn_dense_attention_workspace(int heads, int dim, int tokens, int position);
// Decode blocks of several sequences in one launch: rows [off, off + n) of the batch are sequence q's tokens at positions
// pos, pos + 1, ..., its K/V cache k / v. Per sequence the same bits as fn_norm_rope / fn_dense_attention.
struct AttnSeqs {
    static constexpr int kMax = 128;
    int count = 0, off[kMax] = {}, n[kMax] = {}, pos[kMax] = {};
    const __nv_bfloat16 * k[kMax] = {}, * v[kMax] = {};
};
// the RoPE cosine / sine of every row (rows x rotary / 2), shared by the query and key norm / RoPE of the batch
void fn_rope_table_multi(float2 * table, const AttnSeqs & seqs, int rotary, float theta, cudaStream_t);
void fn_norm_rope_table(const float * x, const float * weight, float * out, const float2 * table, int heads, int dim, int tokens,
                        int rotary, float epsilon, bool interleaved, cudaStream_t);
size_t fn_dense_attention_multi_workspace(int heads, int dim, const AttnSeqs & seqs);
void fn_dense_attention_multi(const float * query, const AttnSeqs & seqs, float * out, int heads, int kvheads, int dim,
                              float * workspace, cudaStream_t);
void fn_attention_gate(float * out, const float * query_gate, int heads, int dim, int tokens, cudaStream_t, __half * out_h = nullptr);
// Decode elementwise ops (device-resident step): routed SwiGLU BF16 -> FP16, shared SwiGLU F32, and
// out[t] = sum_k w[t][k] * routed[t][k] + shared_w[t] * shared[t].
// Single-token BF16 GEMV: y[r] = sum_c W[r][c] * bf16(x[c]), F32 accumulate. One warp per row; cols % 8 == 0.
void fn_gemv_bf16(const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols, cudaStream_t);
// tokens columns at once ([tokens][cols] -> [tokens][rows]); per-token sums as fn_gemv_bf16. rows_per_block: rows of one
// weight block per CUDA block (x read once per block); 0 = the dispatch's rule, 1 = one row per block.
void fn_gemv_bf16_tokens(const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols, int tokens, cudaStream_t, int rows_per_block = 0);
// fn_gemv_bf16_tokens for a block-per-row shape (rows <= 1024, cols >= 1024) of at most 8 tokens on the input's BF16 image
// (fn_round_bf16 of x): the same bits, half the activation bytes, half the rows per block; false: other shapes
bool fn_gemv_bf16x_tokens(const __nv_bfloat16 * w, const __nv_bfloat16 * xb, float * y, int rows, int cols, int tokens, cudaStream_t);
// F32 weights (Unsloth keeps the router, ssm_alpha / ssm_beta and hc_*_inject in F32): [tokens][cols] -> [tokens][rows], one
// warp per row with up to 8 tokens per weight read, F32 sums; capturable in a CUDA graph (the cuBLAS SGEMM on the legacy stream is not)
void fn_gemv_f32_tokens(const float * w, const float * x, float * y, int rows, int cols, int tokens, cudaStream_t);
// the same with output row t at y + t * ldy (the router writes straight into its [n][experts + 1] logits)
void fn_gemv_f32_tokens_ld(const float * w, const float * x, float * y, int rows, int cols, int tokens, int64_t ldy, cudaStream_t,
                           const float * w_extra = nullptr);
// Prefill chunks on the block-per-row layout (rows <= 16, or rows <= 1024 with cols >= 1024): sums bit-identical to
// fn_gemv_bf16_tokens, x read once per 8 rows; output row t at y + t * ldy.
void fn_gemv_bf16_chunk(const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols, int tokens, int64_t ldy, cudaStream_t);
void fn_round_bf16(const float * x, __nv_bfloat16 * xb, int64_t n, cudaStream_t);
// out[0] = top softmax probability of x[0..n), *out_id (optional) = its index (ties -> lower); out holds
// 1 + kFnSoftmaxPeakScratch floats (out[1..] scratch)
constexpr int kFnSoftmaxPeakScratch = 96;
void fn_softmax_peak(const float * x, int n, float * out, cudaStream_t, uint32_t * out_id = nullptr, const uint32_t * id_map = nullptr);
// Coupled draft pick (sampled requests): the draft token is the Gumbel-max argmax of x / T + g(key, token) over the rows
// within `log_cut` of the row maximum, g the noise the target's own draw at that output position uses (gumbel.hpp,
// key = gumbel_key(seed, pos + pos_step)). Drafter and target then pick the same token whenever their distributions are
// close, instead of only when the target's draw happens to be the drafter's top token; the target's draw stays an exact
// sample whatever is drafted. Runs after fn_softmax_peak on the same row (peak_part: its out + 1, the 32 warp maxima) and
// replaces *out_id; a no-op while noise->on is 0 (greedy requests), so one captured graph serves both.
struct FnDraftNoise { uint64_t seed; uint32_t pos; uint32_t on; float inv_temp; float log_cut; };
constexpr int kFnCoupledPickScratch = 64;  // 32 scores, 32 tokens
void fn_coupled_pick(const float * x, int n, const float * peak_part, uint32_t * out_id, const uint32_t * id_map,
                     const FnDraftNoise * noise, float * scratch, int pos_step, cudaStream_t);
void fn_gemv_bf16_chunk_bx(const __nv_bfloat16 * w, const __nv_bfloat16 * x, float * y, int rows, int cols, int tokens, int64_t ldy, cudaStream_t);
// fn_gemv_bf16_tokens on its block-per-row path with output row t at y + t * ldy (same sums, bit-identical).
void fn_gemv_bf16_tokens_ld(const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols, int tokens, int64_t ldy, cudaStream_t, int rows_per_block = 0);
constexpr int kGemvSegs = 4;
struct GemvSegs { int n = 0; int start[kGemvSegs + 1] = {}; const __nv_bfloat16 * w[kGemvSegs] = {}; float * y[kGemvSegs] = {}; int64_t ld[kGemvSegs] = {}; };
// Only for row-blocks that fn_gemv_bf16_tokens runs on its block-per-row path (rows <= 16, or rows <= 1024 with cols >= 1024).
// rows_per_block as in fn_gemv_bf16_tokens: R rows of a segment per block, bit-identical.
void fn_gemv_bf16_segments(const GemvSegs & g, const float * x, int cols, int tokens, cudaStream_t, int rows_per_block = 0);
void fn_swiglu_bf16_h(const __nv_bfloat16 * gate, const __nv_bfloat16 * up, __half * out, int64_t count, cudaStream_t);
// fn_swiglu_bf16_h on active assignments (slots[a] < 0 skips), rows of ff
void fn_swiglu_bf16_h_slots(const __nv_bfloat16 * gate, const __nv_bfloat16 * up, __half * out,
                            const int * slots, int assignments, int ff, cudaStream_t);
// fn_swiglu_bf16_h on the assignments listed per slot (counts[slots], groups[slots][capacity] of assignment indices, rows of ff)
void fn_swiglu_bf16_h_groups(const __nv_bfloat16 * gate, const __nv_bfloat16 * up, __half * out, const int * counts, const int * groups,
                             int slots, int capacity, int ff, cudaStream_t);
void fn_swiglu_f32(const float * gate, const float * up, float * out, int64_t count, cudaStream_t, __half * out_h = nullptr);
// fn_moe_combine + hc_combine in place over `wide` ([n][c][h]) in one pass (same values)
// ablate_dir / ablate_coef (optional): the FFN output loses ablate_coef[t] * ablate_dir before the update (fn_ablate_moe_coef)
void fn_moe_hc_combine(const __nv_bfloat16 * routed, const float * weights, const float * shared, const float * shared_weights, const float * inject,
                       float * wide, int hidden, int topk, int streams, int tokens, cudaStream_t,
                       const float * ablate_dir = nullptr, const float * ablate_coef = nullptr);
void fn_moe_hc_combine(const __nv_bfloat16 * routed, const float * weights, const float * shared, const float * shared_weights, const float * inject,
                       __nv_bfloat16 * wide, int hidden, int topk, int streams, int tokens, cudaStream_t,
                       const float * ablate_dir = nullptr, const float * ablate_coef = nullptr);
// Directional ablation (--ablate): rows [n][h] in place, x -= weight * (x . dir) dir (dir unit length)
// ndirs (1..4) orthonormal directions [ndirs][hidden], every one projected out of every row
void fn_ablate_rows(float * x, const float * dir, float weight, int hidden, int tokens, cudaStream_t, int ndirs = 1);
void fn_ablate_rows(__nv_bfloat16 * x, const float * dir, float weight, int hidden, int tokens, cudaStream_t, int ndirs = 1);  // BF16 rows (stored rounded)
// coef[t] = weight * (fo[t] . dir), fo the FFN output fn_moe_hc_combine forms from the same inputs
void fn_ablate_moe_coef(const __nv_bfloat16 * routed, const float * weights, const float * shared, const float * shared_weights, const float * dir,
                        float weight, float * coef, int hidden, int topk, int tokens, cudaStream_t);
void fn_moe_combine(const __nv_bfloat16 * routed, const float * weights, const float * shared, const float * shared_weights,
                    float * out, int hidden, int topk, int tokens, cudaStream_t);
// fn_moe_combine then hc_combine(residual, that, inject) -> out ([n][c][h], out != residual) in one pass (same values)
void fn_moe_hc_combine_to(const __nv_bfloat16 * routed, const float * weights, const float * shared, const float * shared_weights,
                          const float * inject, const float * residual, float * out, int hidden, int topk, int streams, int tokens, cudaStream_t);

// Keys and query are already normalized and rotated: [blocks][dim], [heads][dim].
// Rectify each head's dot product before summing its contribution to a block.
void qsa_score_bits(const float * pooled_keys, const float * query, uint32_t * scores, int blocks, int tokens, int first_position,
                    int ratio, cudaStream_t stream, int tc = -1, void * ws = nullptr, size_t ws_bytes = 0);
// part: the split path's workspace (tokens x kQsaTopkSplits x 1024 x 8 B); path -1 picks as decode does, 0 one block per row, 1 split
constexpr int kQsaTopkSplits = 16;
void qsa_topk_bits(const uint32_t * scores, uint64_t * out, int blocks, int tokens, int first_position, int ratio, int need_cap,
                   cudaStream_t stream, uint64_t * part = nullptr, int path = -1);
void qsa_score_blocks(const float * pooled_keys, const float * query, float * scores,
                      int blocks, int heads, int dim, cudaStream_t);
// pooled_ring: block b of `pooled` at b % pooled_ring (0: linear)
void qsa_norm_rope_blocks(const float * pooled, const float * weight, float * normalized,
                          int first_block, int blocks, int ratio, int dim, int rotary,
                          float theta, float epsilon, cudaStream_t, int pooled_ring = 0);

// Raw indexer keys stay on device. Completed blocks are updated only when new
// keys make them complete; truncate invalidates later blocks for speculative rollback.
// Raw keys are read only while their block is being pooled, so they live in a ring of the newest cells (one append + two
// blocks + a rollback margin, grown on a larger append): 10-28 the full-context FP32 copy took ~1 GB of a 128K decode's VRAM.
// A pinned host mirror of every appended key serves a truncate further back than the ring (same values, any rollback).
// per cache: blocks [first, first + blocks) to pool (raw ring -> pooled) or to norm / RoPE (pooled -> normalized)
struct QsaBlockJobs {
    static constexpr int kMax = 128;
    int count = 0, first[kMax] = {}, blocks[kMax] = {}, ring[kMax] = {}, pring[kMax] = {};  // pring: the pooled ring (0: linear)
    const float * in[kMax] = {};
    float * out[kMax] = {};
};
class QsaRawKeyCache {
public:
    // ring: initial raw-key cells (0: min(max_cells, 4096 + 2 x ratio + kRollback))
    QsaRawKeyCache(int max_cells, int ratio, int dim, int ring = 0);
    // append + normalize_new of several caches (one per sequence; keys rows [off, off + tokens) of one buffer): the ring
    // copies in one launch, the pooling in one, the norm / RoPE in one. Per cache the same values as append + normalize_new.
    static void append_multi(const std::vector<QsaRawKeyCache *> & caches, const float * keys, const std::vector<int> & off,
                             const std::vector<int> & tokens, const float * weight, int rotary, float theta, float epsilon,
                             cudaStream_t stream);
    ~QsaRawKeyCache();
    QsaRawKeyCache(const QsaRawKeyCache &) = delete;
    QsaRawKeyCache & operator=(const QsaRawKeyCache &) = delete;
    void append(const float * keys, int tokens, cudaStream_t stream);
    void normalize_new(const float * weight, int rotary, float theta, float epsilon, cudaStream_t stream);
    void reserve_dpos(int max_tokens, cudaStream_t stream);
    void append_norm_dpos(const float * keys, int tokens, const float * weight, int rotary, float theta, float epsilon,
                          const int * d_pos, int max_pos, cudaStream_t stream);
    void advance_dpos(int tokens) { size_ += tokens; normalized_blocks_ = size_ / ratio_; }
    void truncate(int cells);
    int size() const { return size_; }
    int complete_blocks() const { return size_ / ratio_; }
    const float * raw() const { return raw_; }
    const float * host_raw() const { return host_raw_; }
    const float * pooled() const { return pooled_; }  // block b at (b % pooled_ring()) x dim
    int pooled_ring() const { return pooled_ring_; }
    const float * normalized() const { return normalized_; }

    int ring() const { return ring_; }
    int dim() const { return dim_; }
    int ratio() const { return ratio_; }
    int normalized_blocks() const { return normalized_blocks_; }
    // the first `cells` cells as host rows (a kept conversation's state): raw keys [cells][dim], pooled [cells / ratio][dim],
    // normalized [min(normalized_blocks, cells / ratio)][dim]; queued on `stream` (pinned destinations: no host wait)
    void export_cells(int cells, float * raw, float * pooled, float * normalized, cudaStream_t stream) const;
    // an empty cache takes those rows back: the same raw ring tail, host mirror, pooled and normalized blocks as the cache
    // that wrote them had after a truncate to `cells` (the same keys and selections from there on)
    void import_cells(int cells, int normalized_blocks, const float * raw, const float * pooled, const float * normalized, cudaStream_t stream);
    // the same from another cache's first `cells` cells (a kept sequence grown to a larger capacity): its host mirror, or
    // without one its ring, which then holds every cell from 0; the other cache's queued copies must have landed
    void import_from(const QsaRawKeyCache & other, int cells, cudaStream_t stream);
    static constexpr int kRollback = 64;  // cells a truncate may go back (a verify block is <= 8)

private:
    void reserve_ring(int cells, cudaStream_t stream);
    void reserve_pooled(int blocks, cudaStream_t stream);
    // append / normalize_new with the ring copies and the kernels recorded instead of issued
    void append_deferred(const float * keys, int tokens, std::vector<std::pair<const float *, float *>> & runs, std::vector<size_t> & bytes,
                         QsaBlockJobs & pools, cudaStream_t stream);
    void normalize_deferred(QsaBlockJobs & norms);
    // pooled blocks are read only to normalize them once: a ring of the blocks not yet normalized (it grows to a prefill
    // chunk's blocks), not max_cells / ratio of them (3090 VRAM account 11-19: 58 MB at 32K, 203 MB at 128K)
    int max_cells_, ratio_, dim_, size_ = 0, ring_ = 0, pooled_ring_ = 0;
    float * raw_ = nullptr;
    float * host_raw_ = nullptr;  // pinned, max_cells x dim
    float * pooled_ = nullptr;
    float * normalized_ = nullptr;
    int normalized_blocks_ = 0;
};

// Persistent scratch for one stream. Input scores cover complete ratio-sized blocks; the
// incomplete tail is selected first. Output positions are logical sequence positions.
class QsaSelector {
public:
    QsaSelector(int max_cells, int ratio, int top_k);
    ~QsaSelector();
    QsaSelector(const QsaSelector &) = delete;
    QsaSelector & operator=(const QsaSelector &) = delete;
    int select(const float * block_scores, int cells, int query_position,
               int32_t * positions, uint8_t * valid, cudaStream_t stream);

private:
    int max_cells_, ratio_, top_k_;
    uint64_t * keys_ = nullptr;
    uint64_t * sorted_ = nullptr;
    void * temp_ = nullptr;
    size_t temp_bytes_ = 0;
};


// Flat all-device BF16 KV baseline. Invalid selected entries are zero-filled;
// attention must still apply the returned validity mask.
void qsa_gather_flat_bf16(const __nv_bfloat16 * keys, const __nv_bfloat16 * values,
                          const QsaDeviceSelection & selected, __nv_bfloat16 * gathered_keys,
                          __nv_bfloat16 * gathered_values, int cells, int heads, int dim, cudaStream_t);
void qsa_attention_selected(const float * query, const __nv_bfloat16 * gathered_keys,
                            const __nv_bfloat16 * gathered_values, const uint8_t * valid,
                            float * output, int width, int heads, int kv_heads, int dim, cudaStream_t);

// Scratch for selecting a chunk of queries at once; one instance can serve every layer on one stream.
class QsaBatchScratch {
public:
    QsaBatchScratch(int max_queries, int max_cells, int ratio, int top_k);
    ~QsaBatchScratch();
    QsaBatchScratch(const QsaBatchScratch &) = delete;
    QsaBatchScratch & operator=(const QsaBatchScratch &) = delete;
    int max_queries, max_blocks, width_cap;
    float * query = nullptr;
    uint64_t * keys = nullptr;
    uint64_t * sorted = nullptr;
    uint64_t * topk_part = nullptr;
    int * offsets = nullptr;
    void * temp = nullptr;
    size_t temp_bytes = 0;
    int32_t * positions = nullptr;  // [max_queries][width_cap]
    uint8_t * valid = nullptr;
    // lean: only the top-k path can run (every query needs <= 1024 blocks and the context has >= 1024): keys holds 32-bit
    // score bits and sorted 1024 keys per query, no sort temp; full() switches to the full-sort buffers (TQLLM_DEBUG=qsa_check)
    bool lean = false;
    void full();
};

// Selected attention reading K/V cells in place (no gather): query/output [tokens][heads][dim], selection rows
// [tokens][width]; token t sees cells below first_cells + t. Same arithmetic as gather + qsa_attention_selected.
// Indexer block scores packed as sort keys (score bits | inverted block) for each of `tokens` queries; fixed = 1 the
// 4-head x 128 kernel, 0 the generic one (bit-identical keys), -1 the default (fixed).
void qsa_score_pack(const float * pooled_keys, const float * query, uint64_t * keys, int blocks, int first_position, int ratio,
                    int heads, int dim, int tokens, cudaStream_t stream, int fixed = -1);

// Single-sequence text path. The caller supplies projected raw indexer keys
// and query; output is borrowed until the next select on this instance.
class QsaIndexer {
public:
    QsaIndexer(int max_cells, int ratio, int top_k, int heads, int dim, int rotary,
               float theta, float epsilon);
    ~QsaIndexer();
    QsaIndexer(const QsaIndexer &) = delete;
    QsaIndexer & operator=(const QsaIndexer &) = delete;
    void append(const float * raw_keys, int tokens, const float * key_norm, cudaStream_t stream);
    void reserve_dpos(int max_tokens, cudaStream_t stream) { keys_.reserve_dpos(max_tokens, stream); }
    const float2 * prepare_rope(int max_pos, cudaStream_t stream);
    void append_dpos(const float * raw_keys, int tokens, const float * key_norm, const int * d_pos, int max_pos, cudaStream_t stream);
    void advance_dpos(int tokens) { keys_.advance_dpos(tokens); }
    // append for several indexers of one layer (the same shape), raw key rows [off, off + tokens) each
    static void append_multi(const std::vector<QsaIndexer *> & indexers, const float * raw_keys, const std::vector<int> & off,
                             const std::vector<int> & tokens, const float * key_norm, cudaStream_t stream);
    void truncate(int cells) { keys_.truncate(cells); }
    QsaRawKeyCache & keys() { return keys_; }
    const QsaRawKeyCache & keys() const { return keys_; }
    QsaDeviceSelection select(const float * raw_query, const float * query_norm,
                              int query_position, cudaStream_t stream);
    // Queries at first_position .. first_position + tokens - 1 in one pass; rows of the result are strided by its width.
    QsaDeviceSelection select_batch(const float * raw_queries, const float * query_norm, int first_position,
                                    int tokens, QsaBatchScratch & scratch, cudaStream_t stream);
    QsaDeviceSelection select_batch_dpos(const float * raw_queries, const float * query_norm, const int * d_pos,
                                         int max_pos, int tokens, QsaBatchScratch & scratch, cudaStream_t stream);
    QsaDeviceSelection select_batch_tree_dpos(const float * raw_queries, const float * query_norm, const float * raw_keys_saved,
                                              const int * d_pos, const int * d_dep, const int * d_par, const float * key_norm,
                                              int max_pos, int tokens, QsaBatchScratch & scratch, cudaStream_t stream);
    int size() const { return keys_.size(); }

private:
    void ensure_select();
    QsaRawKeyCache keys_;
    std::unique_ptr<QsaSelector> selector_;
    int max_cells_, ratio_, top_k_, heads_, dim_, rotary_;
    float theta_, epsilon_;
    float * query_ = nullptr;
    float * scores_ = nullptr;
    int32_t * positions_ = nullptr;
    uint8_t * valid_ = nullptr;
};

// Selected K/V rows copied into one compact device buffer before decode attention, when part of the K/V lives in host
// memory (TQFN_KV_HOST): every selected row is read once, in wide loads, instead of once per query head by the attention
// kernel over PCIe. Positions are renumbered in the same order with the same causal cut, so the attention result is
// identical to reading the rows in place.
// qsa_gather_set_scan(true): gathers made afterwards mark the selected cells with a pass over every cell (flags, scan,
// one warp per cell: the first version; A/B and benches). Default: O(selected) marking, the same rows for every pick.
void qsa_gather_set_scan(bool on);
class QsaGather {
public:
    // cache_rows > 0: rows of cells below run()'s host_cells stay in a direct-mapped device cache between calls
    // max_rows > 0: the compact buffers are allocated now for calls up to that many selections (tokens x width), so a call
    // inside CUDA graph capture never allocates; max_cells likewise sizes the cell maps for the longest context
    // shared: the per-call buffers (cell marks / map, compact K / V rows, positions) are one set for every shared gather
    // of the process (decode runs the layers one after another on one stream; 12 x 34 MB at 8 x 2051 rows); the row cache
    // stays per gather
    QsaGather(int max_cells, size_t row_bytes, int cache_rows = 0, int max_rows = 0, bool shared = false)
        : QsaGather(max_cells, row_bytes, row_bytes, cache_rows, max_rows, shared) {}
    QsaGather(int max_cells, size_t row_k_bytes, size_t row_v_bytes, int cache_rows = 0, int max_rows = 0, bool shared = false);
    ~QsaGather();
    QsaGather(const QsaGather &) = delete;
    QsaGather & operator=(const QsaGather &) = delete;
    // positions / valid [tokens][width]; query t sees cells below first_cells + t; keys / values: row_k_bytes / row_v_bytes per cell.
    // Every valid pick below its cut gets a compact row index in positions() (-1 otherwise); distinct cells get distinct rows
    // holding the cell's K / V row (their order is not the cell order)
    void reset_cache(const void * keys, cudaStream_t stream);
    void run(const int32_t * positions, const uint8_t * valid, int tokens, int width, int first_cells,
             const void * keys, const void * values, cudaStream_t stream, int host_cells = 0, int written_from = INT_MAX,
             const int * d_pos = nullptr, int d_pos_add = 1);
    // the shared per-call rows back to max_rows when larger (a long prompt's prefill grew them): frees device memory for
    // the expert bank refill; never inside graph capture. Returns the bytes freed: when not 0, captured graphs that read the
    // old rows must be dropped (the caller bumps the K/V epoch)
    static size_t shrink_shared(int max_rows);
    struct Stats { uint64_t host_rows = 0, cache_hits = 0; };  // rows of host cells copied, of those served by the cache
    Stats stats() const;
    const void * keys() const;
    const void * values() const;
    const int32_t * positions() const;  // [tokens][width], -1 for rows the attention skips
    struct Scratch;

private:
    size_t row_k_bytes_ = 0, row_v_bytes_ = 0;
    Scratch * sc_ = nullptr; std::unique_ptr<Scratch> own_;
    int cache_rows_ = 0; int * tag_ = nullptr; int * claim_ = nullptr; void * ck_ = nullptr; void * cv_ = nullptr;
    unsigned long long * counters_ = nullptr;  // host rows, cache hits
    const void * cached_keys_ = nullptr; int cached_below_ = 0;  // the K/V the cache holds rows of, cells it may hold
};
void fn_add_broadcast_f32(const float * src, float * dst, int h, int hc, int n, cudaStream_t stream);
} // namespace tqllm_cuda
