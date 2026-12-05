#pragma once
// qwen4exp.cu split for build parallelism (AGENTS.md rule 12): the bf16 row-block GEMV kernels (R rows x T tokens per
// block) and their launchers, instantiated per (R, T) or per R in the qwen4exp_gemv_*.cu files; qwen4exp.cu declares
// them extern, so each kernel builds in one file only.
#include "common.cuh"
#include "qwen4exp_kernels.cuh"
#include <cuda_bf16.h>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace tqllm_cuda {
inline void hc_shape(int hidden, int streams, int tokens) {
    if (hidden <= 0 || streams <= 0 || tokens <= 0 || int64_t(hidden) * streams > std::numeric_limits<int>::max() ||
        int64_t(hidden) * streams * tokens > std::numeric_limits<int>::max())
        throw std::invalid_argument("HC: invalid shape");
}
__device__ __forceinline__ __nv_bfloat16 f32_to_bf16_fast(float f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    const uint32_t u = __float_as_uint(f);
    const uint16_t raw = uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    __nv_bfloat16 out;
    memcpy(&out, &raw, 2);
    return out;
#else
    return __float2bfloat16_rn(f);
#endif
}
__device__ __forceinline__ float rdf(float v) { return v; }
__device__ __forceinline__ float rdf(__nv_bfloat16 v) { return __bfloat162float(v); }
template<class R> __device__ __forceinline__ R wr(float v);
template<> __device__ __forceinline__ float wr<float>(float v) { return v; }
template<> __device__ __forceinline__ __nv_bfloat16 wr<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
template<class T> __device__ __forceinline__ T img16(float v);
template<> __device__ __forceinline__ __nv_bfloat16 img16<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
template<> __device__ __forceinline__ __half img16<__half>(float v) { return __float2half_rn(v); }
// Shared exact-rounding HC helpers so combine + norm_rs and fused combine_norm_rs emit identical FP32 instructions
// across compilers (CUDA 13.1 FMA contraction can otherwise differ between unfused and fused callers).
__device__ __forceinline__ float hc_scatter(float inj, int c) {
    return __fdiv_rn(2.f, __fadd_rn(1.f, expf(__fdiv_rn(-inj, float(c)))));
}
__device__ __forceinline__ float hc_sq_acc(float sum, float v) {
    return fmaf(v, v, sum);
}
__device__ __forceinline__ float hc_sq_acc4(float sum, const float4 & v) {
    sum = fmaf(v.x, v.x, sum);
    sum = fmaf(v.y, v.y, sum);
    sum = fmaf(v.z, v.z, sum);
    return fmaf(v.w, v.w, sum);
}
__device__ __forceinline__ float hc_rsqrt_mean(float sum, int h, float eps) {
    return rsqrtf(__fadd_rn(__fdiv_rn(sum, float(h)), eps));
}
__device__ __forceinline__ float bf16_to_f32_fast(__nv_bfloat16 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return __uint_as_float(uint32_t(*reinterpret_cast<const uint16_t *>(&b)) << 16);
#else
    return __bfloat162float(b);
#endif
}
__device__ __forceinline__ float f32_round_bf16_fast(float f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    const uint32_t u = __float_as_uint(f);
    return __uint_as_float((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u);
#else
    return __bfloat162float(__float2bfloat16_rn(f));
#endif
}
// fn_gemv_bf16_few_k for a prefill chunk: R rows x T tokens per block, so x is read once per R rows instead of once
// per row. Each (row, token) sum keeps fn_gemv_bf16_few_k's order (same thread count, columns per thread, reductions).
// TF: blockIdx.x is the token tile and blockIdx.y the row block, so the blocks that share weight rows run together and
// all but the first read them from L2 (more than T tokens in one launch instead of one launch per T tokens)
template<int R, int T, bool TF = false> __global__ void fn_gemv_bf16_tiles_k(const __nv_bfloat16 * w, const float * x, float * y, int rows,
                                                            int cols, int tokens, int64_t ldy) {
    const int row0 = (TF ? blockIdx.y : blockIdx.x) * R, t0 = (TF ? blockIdx.x : blockIdx.y) * T, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    float sum[R][T];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < T; ++t) sum[r][t] = 0.f;
#pragma unroll 4  // several columns' weight loads in flight (one accumulation order per sum, as before)
    for (int v = threadIdx.x; v < cols / 8; v += blockDim.x) {
        float xs[T][8];
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const int tt = min(t0 + t, tokens - 1);
            const float4 xa = reinterpret_cast<const float4 *>(x + int64_t(tt) * cols)[2 * v], xb = reinterpret_cast<const float4 *>(x + int64_t(tt) * cols)[2 * v + 1];
            xs[t][0] = xa.x; xs[t][1] = xa.y; xs[t][2] = xa.z; xs[t][3] = xa.w; xs[t][4] = xb.x; xs[t][5] = xb.y; xs[t][6] = xb.z; xs[t][7] = xb.w;
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint4 packed = reinterpret_cast<const uint4 *>(w + int64_t(min(row0 + r, rows - 1)) * cols)[v];
            const __nv_bfloat16 * wv = reinterpret_cast<const __nv_bfloat16 *>(&packed);
            #pragma unroll
            for (int t = 0; t < T; ++t)
                #pragma unroll
                for (int k = 0; k < 8; ++k) sum[r][t] += bf16_to_f32_fast(wv[k]) * f32_round_bf16_fast(xs[t][k]);
        }
    }
    __shared__ float part[R * T][8];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            float s = sum[r][t];
            for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
            if (!lane) part[r * T + t][warp] = s;
        }
    __syncthreads();
    for (int i = threadIdx.x; i < R * T; i += blockDim.x) {
        const int r = i / T, t = i % T;
        if (row0 + r >= rows || t0 + t >= tokens) continue;
        float s = 0.f;
        for (int k = 0; k < int(blockDim.x / 32); ++k) s += part[i][k];
        y[int64_t(t0 + t) * ldy + row0 + r] = s;
    }
}
// fn_gemv_bf16_tiles_k on an input already rounded to bf16 (fn_round_bf16): the kernel rounds x to bf16 before every
// product anyway, so the sums are the same bits and each 8-column load is 16 bytes instead of 32.
template<int R, int T> __global__ void fn_gemv_bf16x_tiles_k(const __nv_bfloat16 * w, const __nv_bfloat16 * x, float * y, int rows,
                                                             int cols, int tokens, int64_t ldy) {
    const int row0 = blockIdx.x * R, t0 = blockIdx.y * T, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    float sum[R][T];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < T; ++t) sum[r][t] = 0.f;
#pragma unroll 4  // several columns' weight loads in flight (one accumulation order per sum, as before)
    for (int v = threadIdx.x; v < cols / 8; v += blockDim.x) {
        float xs[T][8];
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const uint4 p = reinterpret_cast<const uint4 *>(x + int64_t(min(t0 + t, tokens - 1)) * cols)[v];
            const __nv_bfloat16 * xv = reinterpret_cast<const __nv_bfloat16 *>(&p);
            #pragma unroll
            for (int k = 0; k < 8; ++k) xs[t][k] = bf16_to_f32_fast(xv[k]);
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint4 packed = reinterpret_cast<const uint4 *>(w + int64_t(min(row0 + r, rows - 1)) * cols)[v];
            const __nv_bfloat16 * wv = reinterpret_cast<const __nv_bfloat16 *>(&packed);
            #pragma unroll
            for (int t = 0; t < T; ++t)
                #pragma unroll
                for (int k = 0; k < 8; ++k) sum[r][t] += bf16_to_f32_fast(wv[k]) * xs[t][k];
        }
    }
    __shared__ float part[R * T][8];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            float s = sum[r][t];
            for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
            if (!lane) part[r * T + t][warp] = s;
        }
    __syncthreads();
    for (int i = threadIdx.x; i < R * T; i += blockDim.x) {
        const int r = i / T, t = i % T;
        if (row0 + r >= rows || t0 + t >= tokens) continue;
        float s = 0.f;
        for (int k = 0; k < int(blockDim.x / 32); ++k) s += part[i][k];
        y[int64_t(t0 + t) * ldy + row0 + r] = s;
    }
}
// The segment of a block and its pointers without indexing the parameter struct by a register: g.w[seg] with a computed
// seg made every thread copy the whole GemvSegs to local memory (the segmented launches ran ~2x slower than
// fn_gemv_bf16_tiles_k on the same rows). R rows per block: a segment owns ceil(rows / R) consecutive blocks.
struct SegPick { const __nv_bfloat16 * w; float * y; int64_t ld; int rows, base_block; };
template<int R> __device__ __forceinline__ SegPick seg_pick(const GemvSegs & g) {
    SegPick p{g.w[0], g.y[0], g.ld[0], g.start[1] - g.start[0], 0};
    int base = (g.start[1] - g.start[0] + R - 1) / R;
#pragma unroll
    for (int s = 1; s < kGemvSegs; ++s) {
        if (s < g.n && int(blockIdx.x) >= base) {
            p = SegPick{g.w[s], g.y[s], g.ld[s], g.start[s + 1] - g.start[s], base};
            base += (g.start[s + 1] - g.start[s] + R - 1) / R;
        }
    }
    return p;
}
// R rows of one segment per block (fn_gemv_bf16_seg_k with the tiles kernel's idea): x is read once per R rows instead of
// once per row. A segment owns ceil(rows / R) consecutive blocks, its block range starting at the prefix sum over the
// earlier segments; rows past the segment's end are clamped and never written. Each (row, token) sum keeps seg_k's order
// (same threads, same columns per thread, same reductions), so the output is bit-identical.
template<int R, int T> __global__ void fn_gemv_bf16_seg_rows_k(GemvSegs g, const float * x, int cols) {
    const SegPick sp = seg_pick<R>(g);
    const int rows = sp.rows, row0 = (int(blockIdx.x) - sp.base_block) * R;
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    float sum[R][T];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < T; ++t) sum[r][t] = 0.f;
#pragma unroll 4  // several columns' weight loads in flight (one accumulation order per sum, as before)
    for (int v = threadIdx.x; v < cols / 8; v += blockDim.x) {
        float xs[T][8];
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 xa = reinterpret_cast<const float4 *>(x + int64_t(t) * cols)[2 * v], xb = reinterpret_cast<const float4 *>(x + int64_t(t) * cols)[2 * v + 1];
            xs[t][0] = xa.x; xs[t][1] = xa.y; xs[t][2] = xa.z; xs[t][3] = xa.w; xs[t][4] = xb.x; xs[t][5] = xb.y; xs[t][6] = xb.z; xs[t][7] = xb.w;
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint4 packed = reinterpret_cast<const uint4 *>(sp.w + int64_t(min(row0 + r, rows - 1)) * cols)[v];
            const __nv_bfloat16 * wv = reinterpret_cast<const __nv_bfloat16 *>(&packed);
            #pragma unroll
            for (int t = 0; t < T; ++t)
                #pragma unroll
                for (int k = 0; k < 8; ++k) sum[r][t] += bf16_to_f32_fast(wv[k]) * f32_round_bf16_fast(xs[t][k]);
        }
    }
    __shared__ float part[R * T][8];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            float s = sum[r][t];
            for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
            if (!lane) part[r * T + t][warp] = s;
        }
    __syncthreads();
    for (int i = threadIdx.x; i < R * T; i += blockDim.x) {
        const int r = i / T, t = i % T;
        if (row0 + r >= rows) continue;
        float s = 0.f;
        for (int k = 0; k < int(blockDim.x / 32); ++k) s += part[i][k];
        sp.y[int64_t(t) * sp.ld + row0 + r] = s;
    }
}
template<int R, int T> __global__ void hc_down_inject_k(const __nv_bfloat16 * wd, const __nv_bfloat16 * wi, const __nv_bfloat16 * x,
                                                        float * low, __nv_bfloat16 * lowb, float * inject, int low_rows, int streams,
                                                        int cols, int c) {
    const int nb0 = (low_rows + R - 1) / R, seg = int(blockIdx.x) >= nb0;
    const int rows = seg ? streams : low_rows, row0 = (seg ? int(blockIdx.x) - nb0 : int(blockIdx.x)) * R;
    const __nv_bfloat16 * w = seg ? wi : wd;
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    float sum[R][T];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < T; ++t) sum[r][t] = 0.f;
#pragma unroll 4
    for (int v = threadIdx.x; v < cols / 8; v += blockDim.x) {
        float xs[T][8];
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const uint4 p = reinterpret_cast<const uint4 *>(x + int64_t(t) * cols)[v];
            const __nv_bfloat16 * xv = reinterpret_cast<const __nv_bfloat16 *>(&p);
            #pragma unroll
            for (int k = 0; k < 8; ++k) xs[t][k] = bf16_to_f32_fast(xv[k]);
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint4 packed = reinterpret_cast<const uint4 *>(w + int64_t(min(row0 + r, rows - 1)) * cols)[v];
            const __nv_bfloat16 * wv = reinterpret_cast<const __nv_bfloat16 *>(&packed);
            #pragma unroll
            for (int t = 0; t < T; ++t)
                #pragma unroll
                for (int k = 0; k < 8; ++k) sum[r][t] += bf16_to_f32_fast(wv[k]) * xs[t][k];
        }
    }
    __shared__ float part[R * T][8];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            float s = sum[r][t];
            for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
            if (!lane) part[r * T + t][warp] = s;
        }
    __syncthreads();
    for (int i = threadIdx.x; i < R * T; i += blockDim.x) {
        const int r = i / T, t = i % T;
        if (row0 + r >= rows) continue;
        float s = 0.f;
        for (int k = 0; k < int(blockDim.x / 32); ++k) s += part[i][k];
        if (seg) inject[int64_t(t) * streams + row0 + r] = s;
        else {
            const int64_t at = int64_t(t) * low_rows + row0 + r;
            const float v = s / c; const float y = v / (1.f + expf(-v)); low[at] = y; lowb[at] = __float2bfloat16_rn(y);
        }
    }
}
// fn_gemv_bf16_tokens' block-per-row path with R rows per block: fn_gemv_bf16_tiles_k (bit-identical to few_k) with one
// token tile of T tokens; seg_rows_t: the segmented launch of the same tile. One (R, T) per function so the instantiations
// spread over files (TQ_GEMV_FEW_T / TQ_GEMV_SEG_T); the token switches below stay inline.
template <int R, int T> void few_rows_t(unsigned g, int thr, cudaStream_t s, const __nv_bfloat16 * w, const float * x, float * y,
                                        int rows, int cols, int64_t ldy) {
    fn_gemv_bf16_tiles_k<R, T><<<g, thr, 0, s>>>(w, x, y, rows, cols, T, ldy);
}
template <int R, int T> void seg_rows_t(int blocks, int thr, cudaStream_t s, const GemvSegs & g, const float * x, int cols) {
    fn_gemv_bf16_seg_rows_k<R, T><<<blocks, thr, 0, s>>>(g, x, cols);
}
template <int R> static void few_rows_by_tokens(int k, int rows, int thr, cudaStream_t s, const __nv_bfloat16 * w, const float * x,
                                                float * y, int cols, int64_t ldy) {
    const unsigned g = unsigned((rows + R - 1) / R);
    switch (k) {
    case 1: few_rows_t<R, 1>(g, thr, s, w, x, y, rows, cols, ldy); break; case 2: few_rows_t<R, 2>(g, thr, s, w, x, y, rows, cols, ldy); break;
    case 3: few_rows_t<R, 3>(g, thr, s, w, x, y, rows, cols, ldy); break; case 4: few_rows_t<R, 4>(g, thr, s, w, x, y, rows, cols, ldy); break;
    case 5: few_rows_t<R, 5>(g, thr, s, w, x, y, rows, cols, ldy); break; case 6: few_rows_t<R, 6>(g, thr, s, w, x, y, rows, cols, ldy); break;
    case 7: few_rows_t<R, 7>(g, thr, s, w, x, y, rows, cols, ldy); break; default: few_rows_t<R, 8>(g, thr, s, w, x, y, rows, cols, ldy); break;
    }
}
template <int R> static void seg_rows_by_tokens(int tokens, int blocks, int thr, cudaStream_t s, const GemvSegs & g, const float * x, int cols) {
    switch (tokens) {
    case 1: seg_rows_t<R, 1>(blocks, thr, s, g, x, cols); break; case 2: seg_rows_t<R, 2>(blocks, thr, s, g, x, cols); break;
    case 3: seg_rows_t<R, 3>(blocks, thr, s, g, x, cols); break; case 4: seg_rows_t<R, 4>(blocks, thr, s, g, x, cols); break;
    case 5: seg_rows_t<R, 5>(blocks, thr, s, g, x, cols); break; case 6: seg_rows_t<R, 6>(blocks, thr, s, g, x, cols); break;
    case 7: seg_rows_t<R, 7>(blocks, thr, s, g, x, cols); break; default: seg_rows_t<R, 8>(blocks, thr, s, g, x, cols); break;
    }
}
template <int R> void bx_rows_by_tokens(int k, unsigned g, int thr, cudaStream_t s, const __nv_bfloat16 * w, const __nv_bfloat16 * xb,
                                               float * y, int rows, int cols) {
    switch (k) {
    case 1: fn_gemv_bf16x_tiles_k<R, 1><<<g, thr, 0, s>>>(w, xb, y, rows, cols, 1, rows); break; case 2: fn_gemv_bf16x_tiles_k<R, 2><<<g, thr, 0, s>>>(w, xb, y, rows, cols, 2, rows); break;
    case 3: fn_gemv_bf16x_tiles_k<R, 3><<<g, thr, 0, s>>>(w, xb, y, rows, cols, 3, rows); break; case 4: fn_gemv_bf16x_tiles_k<R, 4><<<g, thr, 0, s>>>(w, xb, y, rows, cols, 4, rows); break;
    case 5: fn_gemv_bf16x_tiles_k<R, 5><<<g, thr, 0, s>>>(w, xb, y, rows, cols, 5, rows); break; case 6: fn_gemv_bf16x_tiles_k<R, 6><<<g, thr, 0, s>>>(w, xb, y, rows, cols, 6, rows); break;
    case 7: fn_gemv_bf16x_tiles_k<R, 7><<<g, thr, 0, s>>>(w, xb, y, rows, cols, 7, rows); break; default: fn_gemv_bf16x_tiles_k<R, 8><<<g, thr, 0, s>>>(w, xb, y, rows, cols, 8, rows); break;
    }
}
// R: half of fn_gemv_bf16_tokens' rows per block (x is half the bytes; GB10 hyper-connection down 320 x 10240, 3-6 tokens
// 32-37 -> 29.5-30.5 us with cold weights); R does not change the bits
template <int R> void down_inject_by_tokens(int k, unsigned g, int thr, cudaStream_t s, const __nv_bfloat16 * wd, const __nv_bfloat16 * wi,
                                                   const __nv_bfloat16 * x, float * low, __nv_bfloat16 * lowb, float * inject, int lr, int st, int cols, int c) {
    switch (k) {
    case 1: hc_down_inject_k<R, 1><<<g, thr, 0, s>>>(wd, wi, x, low, lowb, inject, lr, st, cols, c); break;
    case 2: hc_down_inject_k<R, 2><<<g, thr, 0, s>>>(wd, wi, x, low, lowb, inject, lr, st, cols, c); break;
    case 3: hc_down_inject_k<R, 3><<<g, thr, 0, s>>>(wd, wi, x, low, lowb, inject, lr, st, cols, c); break;
    case 4: hc_down_inject_k<R, 4><<<g, thr, 0, s>>>(wd, wi, x, low, lowb, inject, lr, st, cols, c); break;
    case 5: hc_down_inject_k<R, 5><<<g, thr, 0, s>>>(wd, wi, x, low, lowb, inject, lr, st, cols, c); break;
    case 6: hc_down_inject_k<R, 6><<<g, thr, 0, s>>>(wd, wi, x, low, lowb, inject, lr, st, cols, c); break;
    case 7: hc_down_inject_k<R, 7><<<g, thr, 0, s>>>(wd, wi, x, low, lowb, inject, lr, st, cols, c); break;
    default: hc_down_inject_k<R, 8><<<g, thr, 0, s>>>(wd, wi, x, low, lowb, inject, lr, st, cols, c); break;
    }
}

#define TQ_GEMV_FEW_T(R, T) template void few_rows_t<R, T>(unsigned, int, cudaStream_t, const __nv_bfloat16 *, const float *, float *, int, int, int64_t)
#define TQ_GEMV_SEG_T(R, T) template void seg_rows_t<R, T>(int, int, cudaStream_t, const GemvSegs &, const float *, int)
#define TQ_GEMV_FEW_SEG_T(R, T) TQ_GEMV_FEW_T(R, T); TQ_GEMV_SEG_T(R, T)
// every token count of an R, extern (X = extern) or instantiated (X empty)
#define TQ_GEMV_ALL_T_(X, M, R) X M(R, 1); X M(R, 2); X M(R, 3); X M(R, 4); X M(R, 5); X M(R, 6); X M(R, 7); X M(R, 8)
#define TQ_GEMV_EXTERN_FEW_SEG \
    TQ_GEMV_ALL_T_(extern, TQ_GEMV_FEW_T, 2); TQ_GEMV_ALL_T_(extern, TQ_GEMV_FEW_T, 4); TQ_GEMV_ALL_T_(extern, TQ_GEMV_FEW_T, 8); \
    TQ_GEMV_ALL_T_(extern, TQ_GEMV_FEW_T, 16); TQ_GEMV_ALL_T_(extern, TQ_GEMV_SEG_T, 2); TQ_GEMV_ALL_T_(extern, TQ_GEMV_SEG_T, 4); \
    TQ_GEMV_ALL_T_(extern, TQ_GEMV_SEG_T, 8); TQ_GEMV_ALL_T_(extern, TQ_GEMV_SEG_T, 16)
#define TQ_GEMV_BX(R) template void bx_rows_by_tokens<R>(int, unsigned, int, cudaStream_t, const __nv_bfloat16 *, const __nv_bfloat16 *, float *, int, int)
#define TQ_GEMV_INJ(R) template void down_inject_by_tokens<R>(int, unsigned, int, cudaStream_t, const __nv_bfloat16 *, const __nv_bfloat16 *, \
                                                           const __nv_bfloat16 *, float *, __nv_bfloat16 *, float *, int, int, int, int)
}  // namespace tqllm_cuda
