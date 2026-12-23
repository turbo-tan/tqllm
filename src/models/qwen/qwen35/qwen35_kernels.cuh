#pragma once
// Qwen3.5 (qwen3_5) decode kernels: norms, RoPE, GDN, gates. K/V writers and attention over a K/V cache belong to their
// format (src/formats/kv: kv_dense.cuh, kv_turbo.cuh, kv_tq3.cuh, kv_compact.cuh). Numerics follow transformers 5.17 modeling_qwen3_5.py.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace tqllm_cuda {

// RMSNorm over `rows` vectors of length n: y = bf16(x * rsqrt(mean(x^2) + eps) * w), FP32 math. Qwen3.5's
// zero-centred norm is this with w = 1 + weight, baked in at load (GGUF files already store 1 + weight).
// Row r reads x + r*x_stride and writes y + r*y_stride (used to peel q out of the interleaved [q | gate] layout).
void rms_f(const __nv_bfloat16 * x, int x_stride, const float * w, __nv_bfloat16 * y, int y_stride, int n, int rows,
           float eps, cudaStream_t);
// RoPE on the first `rot` dims of each head (rotate-half within those dims), cos/sin rounded to BF16 as in HF.
// RoPE scaling for every qwen35 rotation: frequency factor per rotary pair (pairs <= 256; null: 1) and cos / sin scale
void set_rope_scaling(const float * mul, int pairs, float mscale);
// KV host tail staging: copies *nbytes (device, multiple of 16; read at run time so captured graphs stay valid)
// off (device, bytes, multiple of 16; null = 0): bytes below it are not copied (a TqCache-compacted prefix)
void kv_stage_copy(const void * src, void * dst, const int64_t * nbytes, int blocks, cudaStream_t, const int64_t * off = nullptr);
void rope_partial(__nv_bfloat16 * x, int heads, int dim, int rot, int pos, float theta, cudaStream_t);
// o[h*dim + d] *= sigmoid(qg[h*2*dim + dim + d])  (gated attention output)
void sigmoid_gate(__nv_bfloat16 * o, const __nv_bfloat16 * qg, int heads, int dim, cudaStream_t);
// Causal depthwise conv (kernel 4) decode step + SiLU. state: [3][channels] BF16, oldest first; updated in place.
// w: [channels][4] FP32.
void conv_step(const __nv_bfloat16 * x, __nv_bfloat16 * state, const float * w, __nv_bfloat16 * y, int channels,
               cudaStream_t);
// Gated delta rule decode step. qkv: conv output [q(kh*dk) | k(kh*dk) | v(vh*dv)]; a, b: [vh]; neg_a = -exp(A_log),
// dt_bias: [vh] FP32; state: [vh][dk][dv] FP32. Value head h reads key head h / (vh/kh) (HF "grouped" order) or
// h % kh ("tiled" order, as written by llama.cpp's GGUF converter).
// f16_state: the state is stored as FP16 (__half), else FP32 (see gdn_multi)
void gdn_step(const __nv_bfloat16 * qkv, const __nv_bfloat16 * a, const __nv_bfloat16 * b, const float * neg_a,
              const float * dt_bias, void * state, __nv_bfloat16 * out, int kheads, int vheads, int dk, int dv,
              bool tiled, cudaStream_t, bool f16_state = false);
// Same, reading the recurrent state from `in` and writing the updated state to `out`.
void gdn_step2(const __nv_bfloat16 * qkv, const __nv_bfloat16 * a, const __nv_bfloat16 * b, const float * neg_a,
               const float * dt_bias, const float * in, float * out, __nv_bfloat16 * y, int kheads, int vheads, int dk,
               int dv, bool tiled, cudaStream_t);
// ---- multi-token (verify) versions ----
// Causal conv over n tokens: x[i] = xin + i * x_stride (C channels); state read from `in`, final state (after all n)
// written to `out` (may alias `in`); y [n][C].
// Deferred commit (tree verify): the previous step's accepted path is replayed inside the next verify's kernels first
// (pend tokens, device count; 0 = none), its state written to smid, then the tree runs from that state. The final state
// after the tree is not written in this mode.
struct ConvReplay {
    const __nv_bfloat16 * x = nullptr;  // pend rows of conv inputs, same stride as xin
    const int * pend = nullptr;
    __nv_bfloat16 * smid = nullptr;     // conv state after the replay
    __nv_bfloat16 * y = nullptr;        // pend rows of conv outputs (the GDN replay's q / k / v)
};
struct GdnReplay {
    const __nv_bfloat16 * qkv = nullptr;  // pend rows of conv outputs
    const __nv_bfloat16 * a0 = nullptr;
    const __nv_bfloat16 * b0 = nullptr;
    int abs_ = 0;
    const int * pend = nullptr;
    void * smid = nullptr;                // recurrent state after the replay (the state's storage type)
};
void conv_multi(const __nv_bfloat16 * xin, int x_stride, int n, const __nv_bfloat16 * in, __nv_bfloat16 * out,
                const float * w, __nv_bfloat16 * y, int channels, cudaStream_t, const int * par = nullptr,
                const ConvReplay & rp = {});
// Gated delta rule over n tokens: qkv [n][qkv_dim] (conv output), a[i] = a0 + i * ab_stride, b likewise; state read
// from `in`, final state written to `out` (may alias: each thread reads its state elements before it writes them;
// nullptr: not written); y [n][vh * dv]. Each thread keeps one state column in registers. GdnReplay::smid may alias
// `in` likewise. f16_state: the state is stored as FP16 (__half) and rounded to it after every token (the math stays
// FP32), else FP32.
void gdn_multi(const __nv_bfloat16 * qkv, int n, const __nv_bfloat16 * a0, const __nv_bfloat16 * b0, int ab_stride,
               const float * neg_a, const float * dt_bias, const void * in, void * out, __nv_bfloat16 * y, int kheads,
               int vheads, int dk, int dv, bool tiled, cudaStream_t, const int * par = nullptr,
               const GdnReplay & rp = {}, bool f16_state = false);
// Batched helpers for n tokens whose vectors sit `ts` elements apart ("token stride").
// RMSNorm of `rows` vectors (length len) per token: x of token i, row r at x + i*xts + r*xrs; y at y + i*yts + r*yrs.
void rms_f_multi(const __nv_bfloat16 * x, int xts, int xrs, const float * w, __nv_bfloat16 * y, int yts, int yrs,
                 int len, int rows, int n, float eps, cudaStream_t);
// Partial RoPE for n tokens at positions pos0 + i; x of token i at x + i * ts.
// mpos (optional, [n][4]: unused, t, h, w): interleaved M-RoPE per token with sections sec (Qwen3-VL image tokens);
// positions then come from mpos instead of pos0 / dep.
// rms_f_multi (len == head dim, one row per block) + rope_partial_multi of the result: same arithmetic, one kernel.
void rms_rope_multi(const __nv_bfloat16 * x, int xts, int xrs, const float * w, __nv_bfloat16 * y, int yts, int yrs, int len,
                    int rows, int n, float eps, int rot, const int * dpos0, float theta, cudaStream_t, const int * dep = nullptr,
                    const int * mpos = nullptr, int3 sec = {0, 0, 0});
// DFlash retrieval window: scores 16-token far chunks (positions < pos - recent) against the anchor query, keeps the top
// `chunks` per KV head, and builds a contiguous scratch K/V [R retrieved (re-rotated) | recent | nq]; returns R (or -1
// when there is no far context). Attend the scratch with query position R + recent and window R + recent + nq.
// Only the newest kDflRetrMaxChunks chunks are scored, so kc / vc may be a ring (position p at row p % ring, ring a
// multiple of kDflRetrChunk; 0 = full context) that holds kDflRetrMaxChunks x kDflRetrChunk + recent + nq positions.
// score: kvheads x kDflRetrMaxChunks floats, sel: kvheads x min(chunks, 128) ints, sk / sv: (128 x 16 + recent + nq) x kd.
constexpr int kDflRetrChunk = 16, kDflRetrMaxChunks = 4096;
int dflash_retrieve_build(const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc, int kd, int heads,
                          int kvheads, int pos, int nq, int recent, int chunks, float theta, float * score, int * sel,
                          __nv_bfloat16 * sk, __nv_bfloat16 * sv, cudaStream_t s, int ring = 0);
void rope_partial_multi(__nv_bfloat16 * x, int ts, int n, int heads, int dim, int rot, const int * dpos0, float theta,
                        cudaStream_t, const int * dep = nullptr, const int * mpos = nullptr, int3 sec = {0, 0, 0});
// o[i] *= sigmoid(gate) for n tokens: o [n][heads*dim] contiguous, qg of token i at qg0 + i * ts.
void sigmoid_gate_multi(__nv_bfloat16 * o, const __nv_bfloat16 * qg0, int ts, int n, int heads, int dim, cudaStream_t);
// act[i][f] = silu(gu[i][f]) * gu[i][F + f] for n tokens, gu rows 2F apart, act [n][F].
void swiglu_multi(const __nv_bfloat16 * gu, int n, int F, __nv_bfloat16 * act, cudaStream_t);
// Fused with the TQ3 32-point input rotation (identical to the op followed by tq3_rotate_h): FP16 matmul input in xh.
void swiglu_rot_h(const __nv_bfloat16 * gu, int n, int F, __half * xh, cudaStream_t);
void gated_rms_rot_h(const __nv_bfloat16 * x, const __nv_bfloat16 * z0, int z_stride, int n, const float * w, __half * xh,
                     int heads, int dim, float eps, cudaStream_t);
void sigmoid_gate_rot_h(__nv_bfloat16 * o, const __nv_bfloat16 * qg0, int ts, int n, int heads, int dim, __half * xh,
                        cudaStream_t);
// Per-head gated RMSNorm: y = bf16(w * bf16(x * rsqrt(mean(x^2)+eps)) * silu(z)), w FP32. [heads][dim].
void gated_rms(const __nv_bfloat16 * x, const __nv_bfloat16 * z, const float * w, __nv_bfloat16 * y, int heads, int dim,
               float eps, cudaStream_t);
// Same over n tokens: x, y [n][heads * dim] contiguous; z of token i at z0 + i * z_stride. w_alt: used instead of w when
// the device float *sel is nonzero (a tqSense mode's own norm, selected by its adapter scale when the kernel runs)
void gated_rms_multi(const __nv_bfloat16 * x, const __nv_bfloat16 * z0, int z_stride, int n, const float * w,
                     __nv_bfloat16 * y, int heads, int dim, float eps, cudaStream_t, const float * w_alt = nullptr,
                     const float * sel = nullptr);

} // namespace tqllm_cuda
