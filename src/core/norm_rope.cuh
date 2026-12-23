#pragma once
// RMS norm with the rotary embedding, from the FP64 angle or a shared cosine / sine table of every position (norm_rope.cu):
// attention q / k (Flash-Next, Qwen4) and the QSA indexer's queries and block keys.
#include <cuda_runtime.h>
#include <cstdint>

namespace tqllm_cuda {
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
// rows of several positions: `table` [tokens][rotary / 2] holds each token's cosine / sine
void fn_norm_rope_table(const float * x, const float * weight, float * out, const float2 * table, int heads, int dim, int tokens,
                        int rotary, float epsilon, bool interleaved, cudaStream_t);

}  // namespace tqllm_cuda
