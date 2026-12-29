#pragma once
// Shared CUDA kernels and device reductions: FP32 row matvec (plain and split-k), RMSNorm, column gather,
// type conversions, BF16 residual add / cache write / SwiGLU / gather, FP32 add, and argmax variants.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cstdint>

namespace tqllm_cuda::common {
// Pre-Ampere (< sm_80) and host IEEE-754 round-to-nearest-even FP32 -> BF16 bit conversion;
// canonicalizes all signaling and quiet NaNs to quiet 0x7FFFu (matching CUDA __float2bfloat16_rn).
inline __host__ __device__ uint16_t f32_to_bf16_rn_bits(uint32_t u) {
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FFFu;
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)  // device helpers for the shared kernels and the engines' own kernels
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// block-wide sum, every thread gets the result; blockDim.x multiple of 32, <= 1024
__device__ __forceinline__ float block_sum(float v, float * red) {
    v = warp_sum(v);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = lane < nw ? red[lane] : 0.f;
    t = warp_sum(t);
    return t;
}
__device__ __forceinline__ float block_max(float v, float * red) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = lane < nw ? red[lane] : -FLT_MAX;
    for (int o = 16; o; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
    return t;
}
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
#endif

// y[r] = W[r] . x for an FP32 row-major [rows][cols] matrix
// y[t][r] = W[r] . x[t] for t < n
void mv_f32(const float * w, const float * x, float * y, int rows, int cols, int n, cudaStream_t s);
// same result for matrices with few rows: each row split over `splits` blocks; partials [n][rows][splits] summed in
// order (deterministic, no atomics). partial must hold n * rows * splits floats.
void mv_f32_splitk(const float * w, const float * x, float * y, float * partial, int rows, int cols, int n, int splits,
                       cudaStream_t s);
// out[t][j] = in[t * stride + off + j], j < width, t < n
void gather_cols(const float * in, int stride, int off, int width, int n, float * out, cudaStream_t s);
void bf16_to_f16(const __nv_bfloat16 * x, __half * y, int64_t n, cudaStream_t s);
void f16_to_bf16(const __half * x, __nv_bfloat16 * y, int64_t n, cudaStream_t s);
void bf16_to_f32(const __nv_bfloat16 * x, float * y, int64_t n, cudaStream_t s);
void f32_to_bf16(const float * x, __nv_bfloat16 * y, int64_t n, cudaStream_t s);
void half_to_f32(const __half * x, float * y, int64_t n, cudaStream_t s);
void f32_to_half(const float * x, __half * y, int64_t n, cudaStream_t s);
// x[i] = bf16(float(x[i]) + float(y[i]))
void residual_add_bf16(__nv_bfloat16 * x, const __nv_bfloat16 * y, int64_t n, cudaStream_t s);
// kc[pos][h][d] = k[h][d], vc[pos][h][d] = v[h][d]
void cache_write_bf16(const __nv_bfloat16 * k, const __nv_bfloat16 * v, __nv_bfloat16 * kc, __nv_bfloat16 * vc,
                      int pos, int kvheads, int dim, cudaStream_t s);
// y[i] = bf16(a * sigm(a) * float(u[i])), a = float(g[i]); y may alias g or u
void swiglu_bf16(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __nv_bfloat16 * y, int64_t n, cudaStream_t s);
// out[r][c] = table[ids[r]][c], c < hidden, r < rows
void gather_bf16(const __nv_bfloat16 * table, const uint32_t * ids, __nv_bfloat16 * out, int rows, int hidden, cudaStream_t s);
// out[c] = table[token][c], c < hidden
void gather_bf16_row(const __nv_bfloat16 * table, int token, __nv_bfloat16 * out, int hidden, cudaStream_t s);
// y = x / sqrt(mean(x^2) + eps) * w (w may be null); writes FP32 and / or FP16 copies (either may be null)
void rmsnorm(const float * x, const float * w, float * y, __half * yh, int n, float eps, cudaStream_t s, int rows = 1);
// rows of length n: each normalised on its own (KDA output heads)
void rmsnorm_rows(const float * x, const float * w, float * y, int rows, int n, float eps, cudaStream_t s);
// a += b
void add(float * a, const float * b, int64_t n, cudaStream_t s);
// index of the largest value (first on ties; returns 0 when all <= -FLT_MAX or NaN)
void argmax(const float * x, int n, int * out, cudaStream_t s);
void argmax_u32(const float * x, int n, uint32_t * out, cudaStream_t s);
// index of largest value > -INFINITY (first on ties; returns empty_marker when none > -INFINITY)
void argmax_gt_neginf_u32(const float * x, int n, uint32_t * out, uint32_t empty_marker, cudaStream_t s);
// index of largest non-NaN value >= -INFINITY (first on ties, so all -INFINITY returns 0; returns empty_marker only when all NaN)
void argmax_ge_neginf_u32(const float * x, int n, uint32_t * out, uint32_t empty_marker, cudaStream_t s);
// per row of x [rows][n]
void argmax_rows(const float * x, int n, int rows, int * out, cudaStream_t s);
// finite-aware per-row argmax: ignores NaN/+Inf/-Inf, lowest-ID tie break, writes -1 if no finite value exists
void argmax_finite_rows(const float * x, int n, int rows, int * out, cudaStream_t s);
}  // namespace tqllm_cuda::common
