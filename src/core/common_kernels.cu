// Shared FP32 kernels (common_kernels.cuh): the GLM-5.3 engine's originals, unchanged.
#include "common_kernels.cuh"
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

__global__ void bf16_to_f32_k(const __nv_bfloat16 * x, float * y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __bfloat162float(x[i]);
}

__global__ void f32_to_half_k(const float * x, __half * y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

__global__ void half_to_f32_k(const __half * x, float * y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __half2float(x[i]);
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

__global__ void add_k(float * a, const float * b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

template <bool FiniteOnly>
__global__ void argmax_k(const float * x, int n, int * out) {
    __shared__ float bv[1024];
    __shared__ int bi[1024];
    x += size_t(blockIdx.x) * n; out += blockIdx.x;
    float v = FiniteOnly ? -INFINITY : -FLT_MAX;
    int idx = FiniteOnly ? -1 : 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float xi = x[i];
        if constexpr (FiniteOnly) {
            if (isfinite(xi) && (idx < 0 || xi > v)) { v = xi; idx = i; }
        } else {
            if (xi > v) { v = xi; idx = i; }
        }
    }
    bv[threadIdx.x] = v; bi[threadIdx.x] = idx;
    __syncthreads();
    for (int s = blockDim.x / 2; s; s >>= 1) {
        if (threadIdx.x < s) {
            const float o = bv[threadIdx.x + s];
            const int oi = bi[threadIdx.x + s];
            const bool better = FiniteOnly
                ? (oi >= 0 && (bi[threadIdx.x] < 0 || o > bv[threadIdx.x] || (o == bv[threadIdx.x] && oi < bi[threadIdx.x])))
                : (o > bv[threadIdx.x] || (o == bv[threadIdx.x] && oi < bi[threadIdx.x]));
            if (better) { bv[threadIdx.x] = o; bi[threadIdx.x] = oi; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = bi[0];
}

__device__ __forceinline__ bool finite_better(float av, int ai, float bv, int bi) {
    return ai >= 0 && (bi < 0 || av > bv || (av == bv && ai < bi));
}

template <bool VEC4>
__global__ void __launch_bounds__(256) argmax_finite_p1_k(
        const float * __restrict__ x, int n, float * __restrict__ sv, int * __restrict__ si) {
    const int row = int(blockIdx.y);
    const float * xr = x + size_t(row) * size_t(n);
    float bv = -INFINITY;
    int bi = -1;
    if constexpr (VEC4) {
        const int n4 = n >> 2;
        const float4 * x4 = reinterpret_cast<const float4 *>(xr);
        for (int i4 = int(blockIdx.x) * 256 + int(threadIdx.x); i4 < n4;
             i4 += tqllm_cuda::common::kArgmax2PassBlocks * 256) {
            const float4 v4 = x4[i4];
            const int base = i4 << 2;
            const float vals[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float xi = vals[j];
                if (isfinite(xi) && finite_better(xi, base + j, bv, bi)) {
                    bv = xi;
                    bi = base + j;
                }
            }
        }
    } else {
        for (int i = int(blockIdx.x) * 256 + int(threadIdx.x); i < n;
             i += tqllm_cuda::common::kArgmax2PassBlocks * 256) {
            const float xi = xr[i];
            if (isfinite(xi) && finite_better(xi, i, bv, bi)) {
                bv = xi;
                bi = i;
            }
        }
    }
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (finite_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sbv[8];
    __shared__ int sbi[8];
    if (lane == 0) { sbv[warp] = bv; sbi[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        bv = (lane < 8) ? sbv[lane] : -INFINITY;
        bi = (lane < 8) ? sbi[lane] : -1;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (finite_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            const int out_idx = row * tqllm_cuda::common::kArgmax2PassBlocks + int(blockIdx.x);
            sv[out_idx] = bv;
            si[out_idx] = bi;
        }
    }
}

__global__ void __launch_bounds__(tqllm_cuda::common::kArgmax2PassBlocks) argmax_finite_p2_k(
        const float * __restrict__ sv, const int * __restrict__ si, int * __restrict__ out) {
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int NWARPS = tqllm_cuda::common::kArgmax2PassBlocks >> 5;
    const int idx = row * tqllm_cuda::common::kArgmax2PassBlocks + tid;
    float bv = sv[idx];
    int bi = si[idx];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (finite_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sbv[NWARPS];
    __shared__ int sbi[NWARPS];
    if (lane == 0) { sbv[warp] = bv; sbi[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        bv = (lane < NWARPS) ? sbv[lane] : -INFINITY;
        bi = (lane < NWARPS) ? sbi[lane] : -1;
#pragma unroll
        for (int o = (NWARPS >> 1); o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (finite_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) out[row] = bi;
    }
}
}  // namespace

void mv_f32(const float * w, const float * x, float * y, int rows, int cols, int n, cudaStream_t s) {
    mv_f32_k<<<dim3(blocks(rows, 8), n), 256, 0, s>>>(w, x, y, rows, cols);
    check_launch("common kernel: ");
}
void mv_f32_splitk(const float * w, const float * x, float * y, float * partial, int rows, int cols, int n, int splits,
                       cudaStream_t s) {
    // groups of 8 inputs (16 / 32 spill: GB10 2,800 x 288 x 4096 takes 16 / 22 / 41 ms at 8 / 16 / 32)
    if (n > 1) mv_splitk_n_k<8><<<dim3(rows, splits, (n + 7) / 8), 256, 0, s>>>(w, x, partial, rows, cols, splits, n);
    else mv_splitk_k<<<dim3(rows, splits, n), 256, 0, s>>>(w, x, partial, rows, cols, splits);
    check_launch("common kernel: ");
    splitk_sum_k<<<blocks(rows * n, 256), 256, 0, s>>>(partial, y, rows * n, splits);
    check_launch("common kernel: ");
}
void gather_cols(const float * in, int stride, int off, int width, int n, float * out, cudaStream_t s) {
    gather_cols_k<<<blocks(width * n, 256), 256, 0, s>>>(in, stride, off, width, width * n, out);
    check_launch("common kernel: ");
}
void bf16_to_f32(const __nv_bfloat16 * x, float * y, int n, cudaStream_t s) {
    bf16_to_f32_k<<<blocks(n, 256), 256, 0, s>>>(x, y, n);
    check_launch("common kernel: ");
}
void f32_to_half(const float * x, __half * y, int n, cudaStream_t s) {
    f32_to_half_k<<<blocks(n, 256), 256, 0, s>>>(x, y, n);
    check_launch("common kernel: ");
}
void half_to_f32(const __half * x, float * y, int n, cudaStream_t s) {
    half_to_f32_k<<<blocks(n, 256), 256, 0, s>>>(x, y, n);
    check_launch("common half_to_f32: ");
}
void rmsnorm(const float * x, const float * w, float * y, __half * yh, int n, float eps, cudaStream_t s, int rows) {
    if (n <= 256) rmsnorm_warp_k<<<(rows + 7) / 8, 256, 0, s>>>(x, w, y, yh, n, eps, rows);
    else rmsnorm_k<<<rows, 1024, 0, s>>>(x, w, y, yh, n, eps);
    check_launch("common kernel: ");
}
void rmsnorm_rows(const float * x, const float * w, float * y, int rows, int n, float eps, cudaStream_t s) {
    rmsnorm_k<<<rows, 128, 0, s>>>(x, w, y, nullptr, n, eps);
    check_launch("common kernel: ");
}
void add(float * a, const float * b, int n, cudaStream_t s) {
    add_k<<<blocks(n, 256), 256, 0, s>>>(a, b, n);
    check_launch("common kernel: ");
}
void argmax(const float * x, int n, int * out, cudaStream_t s) {
    argmax_k<false><<<1, 1024, 0, s>>>(x, n, out);
    check_launch("common kernel: ");
}
void argmax_rows(const float * x, int n, int rows, int * out, cudaStream_t s) {
    argmax_k<false><<<rows, 1024, 0, s>>>(x, n, out);
    check_launch("common kernel: ");
}
void argmax_finite_rows(const float * x, int n, int rows, int * out, cudaStream_t s) {
    if (rows <= 0 || n <= 0) return;
    argmax_k<true><<<rows, 1024, 0, s>>>(x, n, out);
    check_launch("common kernel: ");
}
void argmax_finite_rows_2pass(const float * x, int n, int rows, int * out,
                              float * scratch_v, int * scratch_i, cudaStream_t s) {
    if (rows <= 0 || n <= 0) return;
    if (n < 16384 || !scratch_v || !scratch_i) {
        argmax_finite_rows(x, n, rows, out, s);
        return;
    }
    const dim3 g1{unsigned(kArgmax2PassBlocks), unsigned(rows)};
    if ((n & 3) == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0) {
        argmax_finite_p1_k<true><<<g1, 256, 0, s>>>(x, n, scratch_v, scratch_i);
    } else {
        argmax_finite_p1_k<false><<<g1, 256, 0, s>>>(x, n, scratch_v, scratch_i);
    }
    check_launch("common argmax_finite_p1: ");
    argmax_finite_p2_k<<<rows, kArgmax2PassBlocks, 0, s>>>(scratch_v, scratch_i, out);
    check_launch("common argmax_finite_p2: ");
}
}  // namespace tqllm_cuda::common

namespace {
__global__ void debug_device_fault_k(int * p) { p[threadIdx.x] = 1; }
}
namespace tqllm_cuda {
void debug_device_fault(cudaStream_t stream) { debug_device_fault_k<<<1, 32, 0, stream>>>(reinterpret_cast<int *>(uintptr_t(0x10))); }
}  // namespace tqllm_cuda
