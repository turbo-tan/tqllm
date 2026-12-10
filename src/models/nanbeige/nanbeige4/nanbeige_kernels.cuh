#pragma once
// Kernels of the Nanbeige4 engine: BF16 activations, FP32 accumulation, one token or nq consecutive tokens (rows).
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace tqllm_nanbeige {
using bf16 = __nv_bfloat16;
// y[r] = row (tokens[r]) of the embedding table; tokens: device ids
void gather(const bf16 * table, const uint32_t * tokens, bf16 * y, int rows, int hidden, cudaStream_t);
// y = w * rmsnorm(x) per row
void rms(const bf16 * x, const bf16 * w, bf16 * y, int rows, int n, float eps, cudaStream_t);
// x += res (BF16 rounded, stored), then y = w * rmsnorm(x); res may be null; y may alias x; n <= 12288
void res_rms(bf16 * x, const bf16 * res, const bf16 * w, bf16 * y, int rows, int n, float eps, cudaStream_t);
// NeoX rotary on rows [rows][heads][dim] at positions *dpos + row
void rope(bf16 * x, int rows, int heads, int dim, const int * dpos, float theta, cudaStream_t);
// k, v rows [rows][kvh * dim] to the cache at positions *dpos + row
void cache_write(const bf16 * k, const bf16 * v, bf16 * kc, bf16 * vc, int rows, int kvd, const int * dpos, cudaStream_t);
void residual(bf16 * x, const bf16 * y, size_t n, cudaStream_t);
void swiglu(const bf16 * gate, const bf16 * up, bf16 * y, size_t n, cudaStream_t);
void bf16_to_f16(const bf16 * x, __half * y, size_t n, cudaStream_t);
void f16_to_bf16(const __half * x, bf16 * y, size_t n, cudaStream_t);
void bf16_to_f32(const bf16 * x, float * y, size_t n, cudaStream_t);
// one token (head_dim 128, heads / kvheads <= 8) at *dpos, keys 0 .. *dpos; part holds heads * ceil(max_seq / 32) * 130 floats
void attention_decode(const bf16 * q, const bf16 * kc, const bf16 * vc, bf16 * y, float * part, const int * dpos, int max_seq, int heads, int kvheads, float scale, cudaStream_t);
}  // namespace tqllm_nanbeige
