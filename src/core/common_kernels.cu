// Shared kernels (common_kernels.cuh): elementwise conversions/adds, gather, RMSNorm, FP32 GEMV, argmax.
#include "common_kernels.cuh"
#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace tqllm_cuda::common {
namespace {
void check_launch(const char * what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + cudaGetErrorString(e));
}
int blocks(int n, int t) { return (n + t - 1) / t; }
unsigned grid_capped(int64_t n, int t = 256) { return unsigned(std::min<int64_t>((n + t - 1) / t, 65535)); }
bool aligned_ptr(const void * p, uintptr_t mask) { return (reinterpret_cast<uintptr_t>(p) & mask) == 0; }

// one warp per row
__global__ void mv_f32_k(const float * w, const float * x, float * y, int rows, int cols) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31, t = blockIdx.y;
    if (r >= rows) return;
    const float * row = w + size_t(r) * cols, * xt = x + size_t(t) * cols;
    float acc = 0.f;
    for (int c = lane; c < cols; c += 32) acc += row[c] * xt[c];
    acc = warp_sum(acc);
    if (lane == 0) y[size_t(t) * rows + r] = acc;
}

// grid (rows, splits, n): block sums its column slice of one row
__global__ void mv_splitk_k(const float * w, const float * x, float * partial, int rows, int cols, int splits) {
    __shared__ float red[32];
    const int r = blockIdx.x, sp = blockIdx.y, t = blockIdx.z;
    const int per = (cols + splits - 1) / splits, c0 = sp * per, c1 = min(cols, c0 + per);
    const float * row = w + size_t(r) * cols, * xt = x + size_t(t) * cols;
    float acc = 0.f;
    for (int c = c0 + threadIdx.x; c < c1; c += blockDim.x) acc += row[c] * xt[c];
    acc = block_sum(acc, red);
    if (threadIdx.x == 0) partial[(size_t(t) * rows + r) * splits + sp] = acc;
}

// grid (rows, splits, input groups of NT): the same column slices and block sums as mv_splitk_k for NT inputs at once
// (each weight read once per group instead of once per input; per input the same products in the same order, so the
// same bits). A prompt chunk of 512 rows re-read the FP32 mHC / router / gate matrices 512 times (GB10 1.5K prompt: 2.5 s
// of 14 s GPU time).
template <int NT>
__global__ void mv_splitk_n_k(const float * w, const float * x, float * partial, int rows, int cols, int splits, int n_all) {
    __shared__ float red[32];
    const int r = blockIdx.x, sp = blockIdx.y, t0 = blockIdx.z * NT, n = min(NT, n_all - t0);
    x += size_t(t0) * cols;
    partial += size_t(t0) * rows * splits;
    const int per = (cols + splits - 1) / splits, c0 = sp * per, c1 = min(cols, c0 + per);
    const float * row = w + size_t(r) * cols;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.f;
    for (int c = c0 + threadIdx.x; c < c1; c += blockDim.x) {
        const float wv = row[c];
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (t < n) acc[t] += wv * x[size_t(t) * cols + c];
    }
    for (int t = 0; t < n; ++t) {
        const float v = block_sum(acc[t], red);
        if (threadIdx.x == 0) partial[(size_t(t) * rows + r) * splits + sp] = v;
    }
}

__global__ void splitk_sum_k(const float * partial, float * y, int count, int splits) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float v = 0.f;
    for (int sp = 0; sp < splits; ++sp) v += partial[size_t(i) * splits + sp];
    y[i] = v;
}

__global__ void gather_cols_k(const float * in, int stride, int off, int width, int count, float * out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = in[size_t(i / width) * stride + off + i % width];
}

__global__ void bf16_to_f16_vec8_k(const uint4 * __restrict__ x, uint4 * __restrict__ y, int64_t nvec) {
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < nvec; i += stride) {
        const uint4 xv = x[i];
        const __nv_bfloat162 * x2 = reinterpret_cast<const __nv_bfloat162 *>(&xv);
        uint4 yv{};
        __half2 * y2 = reinterpret_cast<__half2 *>(&yv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(x2[j]);
            y2[j] = __floats2half2_rn(f.x, f.y);
        }
        y[i] = yv;
    }
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16_rn_dev(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __float2bfloat16_rn(x);
#else
    __nv_bfloat16_raw r{f32_to_bf16_rn_bits(__float_as_uint(x))};
    return __nv_bfloat16(r);
#endif
}

__device__ __forceinline__ __nv_bfloat162 f32x2_to_bf162_rn_dev(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __floats2bfloat162_rn(a, b);
#else
    return __nv_bfloat162(f32_to_bf16_rn_dev(a), f32_to_bf16_rn_dev(b));
#endif
}

__global__ void f16_to_bf16_vec8_k(const uint4 * __restrict__ x, uint4 * __restrict__ y, int64_t nvec) {
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < nvec; i += stride) {
        const uint4 xv = x[i];
        const __half2 * x2 = reinterpret_cast<const __half2 *>(&xv);
        uint4 yv{};
        __nv_bfloat162 * y2 = reinterpret_cast<__nv_bfloat162 *>(&yv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(x2[j]);
            y2[j] = f32x2_to_bf162_rn_dev(f.x, f.y);
        }
        y[i] = yv;
    }
}

__global__ void bf16_to_f16_k(const __nv_bfloat16 * __restrict__ x, __half * __restrict__ y, int64_t n) {
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride)
        y[i] = __float2half_rn(__bfloat162float(x[i]));
}

__global__ void f16_to_bf16_k(const __half * __restrict__ x, __nv_bfloat16 * __restrict__ y, int64_t n) {
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride)
        y[i] = f32_to_bf16_rn_dev(__half2float(x[i]));
}

__global__ void bf16_to_f32_vec4_k(const uint2 * __restrict__ x, float4 * __restrict__ y, int64_t n4) {
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const uint2 in = x[i];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&in.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&in.y));
        y[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
}

__global__ void bf16_to_f32_k(const __nv_bfloat16 * __restrict__ x, float * __restrict__ y, int64_t n) {
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) y[i] = __bfloat162float(x[i]);
}

__global__ void f32_to_bf16_vec4_k(const float4 * __restrict__ x, uint2 * __restrict__ y, int64_t n4) {
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const float4 v = x[i];
        const __nv_bfloat162 lo = f32x2_to_bf162_rn_dev(v.x, v.y);
        const __nv_bfloat162 hi = f32x2_to_bf162_rn_dev(v.z, v.w);
        uint2 out;
        out.x = *reinterpret_cast<const unsigned int *>(&lo);
        out.y = *reinterpret_cast<const unsigned int *>(&hi);
        y[i] = out;
    }
}

__global__ void f32_to_bf16_k(const float * __restrict__ x, __nv_bfloat16 * __restrict__ y, int64_t n) {
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) y[i] = f32_to_bf16_rn_dev(x[i]);
}

__global__ void f32_to_half_k(const float * __restrict__ x, __half * __restrict__ y, int64_t n) {
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) y[i] = __float2half_rn(x[i]);
}

__global__ void half_to_f32_k(const __half * __restrict__ x, float * __restrict__ y, int64_t n) {
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) y[i] = __half2float(x[i]);
}

__global__ void residual_add_bf16_vec8_k(uint4 * __restrict__ x, const uint4 * __restrict__ y, int64_t nvec) {
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < nvec; i += stride) {
        const uint4 ux = x[i], uy = y[i];
        const __nv_bfloat162 * bx2 = reinterpret_cast<const __nv_bfloat162 *>(&ux);
        const __nv_bfloat162 * by2 = reinterpret_cast<const __nv_bfloat162 *>(&uy);
        uint4 uo{};
        __nv_bfloat162 * bo2 = reinterpret_cast<__nv_bfloat162 *>(&uo);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 fx = __bfloat1622float2(bx2[j]), fy = __bfloat1622float2(by2[j]);
            bo2[j] = f32x2_to_bf162_rn_dev(fx.x + fy.x, fx.y + fy.y);
        }
        x[i] = uo;
    }
}

__global__ void residual_add_bf16_k(__nv_bfloat16 * __restrict__ x, const __nv_bfloat16 * __restrict__ y, int64_t n) {
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride)
        x[i] = f32_to_bf16_rn_dev(__bfloat162float(x[i]) + __bfloat162float(y[i]));
}

__global__ void gather_bf16_k(const __nv_bfloat16 * __restrict__ table, const uint32_t * __restrict__ ids,
                              __nv_bfloat16 * __restrict__ out, int rows, int hidden) {
    for (int r = blockIdx.y; r < rows; r += gridDim.y) {
        const size_t src = size_t(ids[r]) * hidden;
        const size_t dst = size_t(r) * hidden;
        for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < hidden; c += gridDim.x * blockDim.x)
            out[dst + c] = table[src + c];
    }
}

__global__ void gather_bf16_row_k(const __nv_bfloat16 * __restrict__ table, int token,
                                  __nv_bfloat16 * __restrict__ out, int hidden) {
    const size_t src = size_t(token) * hidden;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < hidden; c += gridDim.x * blockDim.x)
        out[c] = table[src + c];
}

__global__ void gather_rows_f32_k(const float * __restrict__ src, const int * __restrict__ idx,
                                  float * __restrict__ dst, int rows, int cols) {
    for (int r = int(blockIdx.x); r < rows; r += int(gridDim.x)) {
        const float * s = src + int64_t(idx[r]) * cols;
        float * y = dst + int64_t(r) * cols;
        for (int c = int(threadIdx.x); c < cols; c += int(blockDim.x)) y[c] = s[c];
    }
}

__global__ void gather_rows_bytes_k(const uint8_t * __restrict__ src, uint8_t * __restrict__ dst,
                                    const uint32_t * __restrict__ ids, int rows, int64_t row_bytes) {
    for (int r = int(blockIdx.x); r < rows; r += int(gridDim.x)) {
        const uint8_t * s = src + size_t(ids[r]) * size_t(row_bytes);
        uint8_t * d = dst + size_t(r) * size_t(row_bytes);
        if (((reinterpret_cast<uintptr_t>(s) | reinterpret_cast<uintptr_t>(d)) & 15u) == 0u) {
            const int64_t n16 = row_bytes >> 4;
            const auto * s16 = reinterpret_cast<const uint4 *>(s);
            auto * d16 = reinterpret_cast<uint4 *>(d);
            for (int64_t i = int64_t(threadIdx.x); i < n16; i += int64_t(blockDim.x)) d16[i] = s16[i];
            for (int64_t i = (n16 << 4) + int64_t(threadIdx.x); i < row_bytes; i += int64_t(blockDim.x)) d[i] = s[i];
        } else {
            for (int64_t i = int64_t(threadIdx.x); i < row_bytes; i += int64_t(blockDim.x)) d[i] = s[i];
        }
    }
}

__global__ void gather_f32_ids_k(const float * __restrict__ src, const int * __restrict__ ids,
                                 float * __restrict__ dst, int n) {
    const int stride = int(gridDim.x) * int(blockDim.x);
    for (int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x); i < n; i += stride)
        dst[i] = src[ids[i]];
}

__global__ void gather_f32_row_dev_id_k(const float * __restrict__ table, const int * __restrict__ id_dev,
                                        float * __restrict__ out, int width) {
    const size_t src = size_t(*id_dev) * size_t(width);
    const int stride = int(gridDim.x) * int(blockDim.x);
    for (int j = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x); j < width; j += stride)
        out[j] = table[src + size_t(j)];
}

// one block per row
__global__ void rmsnorm_k(const float * x, const float * w, float * y, __half * yh, int n, float eps) {
    __shared__ float red[32];
    const float * xr = x + size_t(blockIdx.x) * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss, red);
    const float s = rsqrtf(ss / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i] * s * (w ? w[i] : 1.f);
        if (y) y[size_t(blockIdx.x) * n + i] = v;
        if (yh) yh[size_t(blockIdx.x) * n + i] = __float2half(v);
    }
}

// short rows (per-head q / k norms): one warp per row, 8 rows per block
__global__ void rmsnorm_warp_k(const float * x, const float * w, float * y, __half * yh, int n, float eps, int rows) {
    const int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (r >= rows) return;
    const float * xr = x + size_t(r) * n;
    float ss = 0.f;
    for (int i = lane; i < n; i += 32) ss += xr[i] * xr[i];
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float s = rsqrtf(ss / n + eps);
    for (int i = lane; i < n; i += 32) {
        const float v = xr[i] * s * (w ? w[i] : 1.f);
        if (y) y[size_t(r) * n + i] = v;
        if (yh) yh[size_t(r) * n + i] = __float2half(v);
    }
}

__global__ void add_k(float * __restrict__ a, const float * __restrict__ b, int64_t n) {
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) a[i] += b[i];
}

template <typename IdxT, bool FiniteOnly, bool NegInfInit, bool AllowNegInf = false>
__global__ void argmax_k(const float * x, int n, IdxT * out, IdxT empty_marker) {
    __shared__ float bv[1024];
    __shared__ IdxT bi[1024];
    x += size_t(blockIdx.x) * n; out += blockIdx.x;
    float v = (FiniteOnly || NegInfInit) ? -INFINITY : -FLT_MAX;
    IdxT idx = (FiniteOnly || NegInfInit) ? empty_marker : IdxT(0);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float xi = x[i];
        const IdxT ui = IdxT(i);
        if constexpr (FiniteOnly) {
            if (isfinite(xi) && (idx == empty_marker || xi > v)) { v = xi; idx = ui; }
        } else if constexpr (NegInfInit && AllowNegInf) {
            if (xi >= -INFINITY && (idx == empty_marker || xi > v || (xi == v && ui < idx))) { v = xi; idx = ui; }
        } else if constexpr (NegInfInit) {
            if (xi > -INFINITY && (idx == empty_marker || xi > v || (xi == v && ui < idx))) { v = xi; idx = ui; }
        } else {
            if (xi > v) { v = xi; idx = ui; }
        }
    }
    bv[threadIdx.x] = v; bi[threadIdx.x] = idx;
    __syncthreads();
    for (int s = blockDim.x / 2; s; s >>= 1) {
        if (threadIdx.x < s) {
            const float o = bv[threadIdx.x + s];
            const IdxT oi = bi[threadIdx.x + s];
            const bool better = (FiniteOnly || NegInfInit)
                ? (oi != empty_marker && (bi[threadIdx.x] == empty_marker || o > bv[threadIdx.x] || (o == bv[threadIdx.x] && oi < bi[threadIdx.x])))
                : (o > bv[threadIdx.x] || (o == bv[threadIdx.x] && oi < bi[threadIdx.x]));
            if (better) { bv[threadIdx.x] = o; bi[threadIdx.x] = oi; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = bi[0];
}
}  // namespace

void mv_f32(const float * w, const float * x, float * y, int rows, int cols, int n, cudaStream_t s) {
    if (rows <= 0 || cols <= 0 || n <= 0) return;
    mv_f32_k<<<dim3(blocks(rows, 8), n), 256, 0, s>>>(w, x, y, rows, cols);
    check_launch("common kernel: ");
}
void mv_f32_splitk(const float * w, const float * x, float * y, float * partial, int rows, int cols, int n, int splits,
                       cudaStream_t s) {
    if (rows <= 0 || cols <= 0 || n <= 0 || splits <= 0) return;
    // groups of 8 inputs (16 / 32 spill: GB10 2,800 x 288 x 4096 takes 16 / 22 / 41 ms at 8 / 16 / 32)
    if (n > 1) mv_splitk_n_k<8><<<dim3(rows, splits, (n + 7) / 8), 256, 0, s>>>(w, x, partial, rows, cols, splits, n);
    else mv_splitk_k<<<dim3(rows, splits, n), 256, 0, s>>>(w, x, partial, rows, cols, splits);
    check_launch("common kernel: ");
    splitk_sum_k<<<blocks(rows * n, 256), 256, 0, s>>>(partial, y, rows * n, splits);
    check_launch("common kernel: ");
}
void gather_cols(const float * in, int stride, int off, int width, int n, float * out, cudaStream_t s) {
    if (width <= 0 || n <= 0) return;
    gather_cols_k<<<blocks(width * n, 256), 256, 0, s>>>(in, stride, off, width, width * n, out);
    check_launch("common kernel: ");
}
void bf16_to_f16(const __nv_bfloat16 * x, __half * y, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    if ((n & 7) == 0 && aligned_ptr(x, 15) && aligned_ptr(y, 15)) {
        const int64_t nv = n >> 3;
        bf16_to_f16_vec8_k<<<grid_capped(nv), 256, 0, s>>>(reinterpret_cast<const uint4 *>(x), reinterpret_cast<uint4 *>(y), nv);
    } else {
        bf16_to_f16_k<<<grid_capped(n), 256, 0, s>>>(x, y, n);
    }
    check_launch("common bf16_to_f16: ");
}
void f16_to_bf16(const __half * x, __nv_bfloat16 * y, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    if ((n & 7) == 0 && aligned_ptr(x, 15) && aligned_ptr(y, 15)) {
        const int64_t nv = n >> 3;
        f16_to_bf16_vec8_k<<<grid_capped(nv), 256, 0, s>>>(reinterpret_cast<const uint4 *>(x), reinterpret_cast<uint4 *>(y), nv);
    } else {
        f16_to_bf16_k<<<grid_capped(n), 256, 0, s>>>(x, y, n);
    }
    check_launch("common f16_to_bf16: ");
}
void bf16_to_f32(const __nv_bfloat16 * x, float * y, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    if ((n & 3) == 0 && aligned_ptr(x, 7) && aligned_ptr(y, 15)) {
        const int64_t n4 = n >> 2;
        bf16_to_f32_vec4_k<<<grid_capped(n4), 256, 0, s>>>(reinterpret_cast<const uint2 *>(x), reinterpret_cast<float4 *>(y), n4);
    } else {
        bf16_to_f32_k<<<grid_capped(n), 256, 0, s>>>(x, y, n);
    }
    check_launch("common bf16_to_f32: ");
}
void f32_to_bf16(const float * x, __nv_bfloat16 * y, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    if ((n & 3) == 0 && aligned_ptr(x, 15) && aligned_ptr(y, 7)) {
        const int64_t n4 = n >> 2;
        f32_to_bf16_vec4_k<<<grid_capped(n4), 256, 0, s>>>(reinterpret_cast<const float4 *>(x), reinterpret_cast<uint2 *>(y), n4);
    } else {
        f32_to_bf16_k<<<grid_capped(n), 256, 0, s>>>(x, y, n);
    }
    check_launch("common f32_to_bf16: ");
}
void f32_to_half(const float * x, __half * y, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    f32_to_half_k<<<grid_capped(n), 256, 0, s>>>(x, y, n);
    check_launch("common f32_to_half: ");
}
void half_to_f32(const __half * x, float * y, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    half_to_f32_k<<<grid_capped(n), 256, 0, s>>>(x, y, n);
    check_launch("common half_to_f32: ");
}
void residual_add_bf16(__nv_bfloat16 * x, const __nv_bfloat16 * y, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    if ((n & 7) == 0 && aligned_ptr(x, 15) && aligned_ptr(y, 15)) {
        const int64_t nv = n >> 3;
        residual_add_bf16_vec8_k<<<grid_capped(nv), 256, 0, s>>>(reinterpret_cast<uint4 *>(x), reinterpret_cast<const uint4 *>(y), nv);
    } else {
        residual_add_bf16_k<<<grid_capped(n), 256, 0, s>>>(x, y, n);
    }
    check_launch("common residual_add_bf16: ");
}
void gather_bf16(const __nv_bfloat16 * table, const uint32_t * ids, __nv_bfloat16 * out, int rows, int hidden, cudaStream_t s) {
    if (rows <= 0 || hidden <= 0) return;
    gather_bf16_k<<<dim3(grid_capped(hidden), unsigned(std::min(rows, 65535))), 256, 0, s>>>(table, ids, out, rows, hidden);
    check_launch("common gather_bf16: ");
}
void gather_bf16_row(const __nv_bfloat16 * table, int token, __nv_bfloat16 * out, int hidden, cudaStream_t s) {
    if (hidden <= 0) return;
    gather_bf16_row_k<<<grid_capped(hidden), 256, 0, s>>>(table, token, out, hidden);
    check_launch("common gather_bf16_row: ");
}
void gather_rows_f32(const float * src, const int * idx, float * dst, int rows, int cols, cudaStream_t s) {
    if (rows <= 0 || cols <= 0) return;
    gather_rows_f32_k<<<grid_capped(rows, 1), 256, 0, s>>>(src, idx, dst, rows, cols);
    check_launch("common gather_rows_f32: ");
}
void gather_rows_bytes(const void * src, void * dst, const uint32_t * ids, int rows, int64_t row_bytes, cudaStream_t s) {
    if (rows <= 0 || row_bytes <= 0) return;
    gather_rows_bytes_k<<<grid_capped(rows, 1), 256, 0, s>>>(
        static_cast<const uint8_t *>(src), static_cast<uint8_t *>(dst), ids, rows, row_bytes);
    check_launch("common gather_rows_bytes: ");
}
void gather_f32_ids(const float * src, const int * ids, float * dst, int n, cudaStream_t s) {
    if (n <= 0) return;
    gather_f32_ids_k<<<grid_capped(n), 256, 0, s>>>(src, ids, dst, n);
    check_launch("common gather_f32_ids: ");
}
void gather_f32_row_dev_id(const float * table, const int * id_dev, float * out, int width, cudaStream_t s) {
    if (width <= 0) return;
    gather_f32_row_dev_id_k<<<grid_capped(width), 256, 0, s>>>(table, id_dev, out, width);
    check_launch("common gather_f32_row_dev_id: ");
}
void rmsnorm(const float * x, const float * w, float * y, __half * yh, int n, float eps, cudaStream_t s, int rows) {
    if (rows <= 0 || n <= 0) return;
    if (n <= 256) rmsnorm_warp_k<<<(rows + 7) / 8, 256, 0, s>>>(x, w, y, yh, n, eps, rows);
    else rmsnorm_k<<<rows, 1024, 0, s>>>(x, w, y, yh, n, eps);
    check_launch("common kernel: ");
}
void rmsnorm_rows(const float * x, const float * w, float * y, int rows, int n, float eps, cudaStream_t s) {
    if (rows <= 0 || n <= 0) return;
    rmsnorm_k<<<rows, 128, 0, s>>>(x, w, y, nullptr, n, eps);
    check_launch("common kernel: ");
}
void add(float * a, const float * b, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    add_k<<<grid_capped(n), 256, 0, s>>>(a, b, n);
    check_launch("common kernel: ");
}
void argmax(const float * x, int n, int * out, cudaStream_t s) {
    if (n <= 0) return;
    argmax_k<int, false, false><<<1, 1024, 0, s>>>(x, n, out, 0);
    check_launch("common kernel: ");
}
void argmax_u32(const float * x, int n, uint32_t * out, cudaStream_t s) {
    if (n <= 0) return;
    argmax_k<uint32_t, false, false><<<1, 1024, 0, s>>>(x, n, out, 0u);
    check_launch("common argmax_u32: ");
}
void argmax_gt_neginf_u32(const float * x, int n, uint32_t * out, uint32_t empty_marker, cudaStream_t s) {
    if (n <= 0) return;
    argmax_k<uint32_t, false, true, false><<<1, 1024, 0, s>>>(x, n, out, empty_marker);
    check_launch("common argmax_gt_neginf_u32: ");
}
void argmax_ge_neginf_u32(const float * x, int n, uint32_t * out, uint32_t empty_marker, cudaStream_t s) {
    if (n <= 0) return;
    argmax_k<uint32_t, false, true, true><<<1, 1024, 0, s>>>(x, n, out, empty_marker);
    check_launch("common argmax_ge_neginf_u32: ");
}
void argmax_rows(const float * x, int n, int rows, int * out, cudaStream_t s) {
    if (rows <= 0 || n <= 0) return;
    argmax_k<int, false, false><<<rows, 1024, 0, s>>>(x, n, out, 0);
    check_launch("common kernel: ");
}
void argmax_finite_rows(const float * x, int n, int rows, int * out, cudaStream_t s) {
    if (rows <= 0 || n <= 0) return;
    argmax_k<int, true, false><<<rows, 1024, 0, s>>>(x, n, out, -1);
    check_launch("common kernel: ");
}
}  // namespace tqllm_cuda::common

namespace {
__global__ void debug_device_fault_k(int * p) { p[threadIdx.x] = 1; }
}
namespace tqllm_cuda {
void debug_device_fault(cudaStream_t stream) { debug_device_fault_k<<<1, 32, 0, stream>>>(reinterpret_cast<int *>(uintptr_t(0x10))); }
}  // namespace tqllm_cuda
