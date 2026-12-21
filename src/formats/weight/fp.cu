// Dense BF16 / F16 matrices: one warp per row, FP32 accumulation, up to 16 input columns per launch. Each column keeps
// its own accumulator, the same per-lane walk and the same warp tree, so a column's bits do not depend on how many
// columns the launch holds - which is what lets a batched verify run wider than the matvec dispatch cap.
#include "common.cuh"
#include "device_caps.hpp"
#include "quant_kernels.cuh"

#include <algorithm>
#include <stdexcept>

namespace {
template <typename T> __device__ __forceinline__ float to_f(T v);
template <> __device__ __forceinline__ float to_f<__half>(__half v) { return __half2float(v); }
template <> __device__ __forceinline__ float to_f<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T, int N, bool F32>
__global__ void fp_matvec_k(const T * __restrict__ w, const __half * __restrict__ x, void * y, int rows, int k, int ldy) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    const T * wr = w + size_t(row) * k;
    float acc[N] = {};
    if (k % 8 == 0) {
        for (int i = lane * 8; i < k; i += 256) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4 *>(wr + i));
            const T * we = reinterpret_cast<const T *>(&wv);
#pragma unroll
            for (int c = 0; c < N; ++c) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4 *>(x + size_t(c) * k + i));
                const __half * xe = reinterpret_cast<const __half *>(&xv);
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[c] += to_f(we[j]) * __half2float(xe[j]);
            }
        }
    } else {
        for (int i = lane; i < k; i += 32) {
            const float wv = to_f(wr[i]);
#pragma unroll
            for (int c = 0; c < N; ++c) acc[c] += wv * __half2float(x[size_t(c) * k + i]);
        }
    }
#pragma unroll
    for (int c = 0; c < N; ++c) {
        float v = acc[c];
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) {
            if constexpr (F32) static_cast<float *>(y)[size_t(c) * ldy + row] = v;
            else static_cast<__nv_bfloat16 *>(y)[size_t(c) * ldy + row] = __float2bfloat16(v);
        }
    }
}

template <typename T>
__global__ void fp_dequant_h_k(const T * __restrict__ w, __half * out, size_t n) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        out[i] = __float2half(to_f(w[i]));
}

template <typename T, int N, bool F32>
__global__ void __launch_bounds__(128) fp_matvec_splitk4_k(
    const T * __restrict__ w, const __half * __restrict__ x, void * y, int rows, int k, int ldy
) {
    __shared__ float sm[4][N];
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const T * wr = w + size_t(row) * size_t(k);
    float acc[N] = {};
    for (int i = (warp * 32 + lane) * 8; i < k; i += 1024) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4 *>(wr + i));
        const T * we = reinterpret_cast<const T *>(&wv);
#pragma unroll
        for (int c = 0; c < N; ++c) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4 *>(x + size_t(c) * size_t(k) + i));
            const __half * xe = reinterpret_cast<const __half *>(&xv);
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[c] += to_f(we[j]) * __half2float(xe[j]);
        }
    }
#pragma unroll
    for (int c = 0; c < N; ++c) {
        float v = acc[c];
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) sm[warp][c] = v;
    }
    __syncthreads();
    if (warp == 0 && lane < N) {
        const float s = sm[0][lane] + sm[1][lane] + sm[2][lane] + sm[3][lane];
        if constexpr (F32) static_cast<float *>(y)[size_t(lane) * size_t(ldy) + size_t(row)] = s;
        else static_cast<__nv_bfloat16 *>(y)[size_t(lane) * size_t(ldy) + size_t(row)] = __float2bfloat16(s);
    }
}

template <typename T, bool F32>
void launch(const T * w, const __half * x, void * y, int rows, int k, int n, cudaStream_t s, int ldy) {
    if (!ldy) ldy = rows;
    if (rows <= 2048 && k >= 2048 && (k % 8) == 0) {
        const dim3 grid{unsigned(rows), 1u, 1u}, block{128u, 1u, 1u};
        switch (n) {
            case 1: fp_matvec_splitk4_k<T, 1, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); return;
            case 2: fp_matvec_splitk4_k<T, 2, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); return;
            case 3: fp_matvec_splitk4_k<T, 3, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); return;
            case 4: fp_matvec_splitk4_k<T, 4, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); return;
            case 5: fp_matvec_splitk4_k<T, 5, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); return;
            case 6: fp_matvec_splitk4_k<T, 6, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); return;
            case 7: fp_matvec_splitk4_k<T, 7, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); return;
            case 8: fp_matvec_splitk4_k<T, 8, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); return;
            case 9: fp_matvec_splitk4_k<T, 9, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); return;
            case 10: fp_matvec_splitk4_k<T, 10, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); return;
            case 11: fp_matvec_splitk4_k<T, 11, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); return;
            case 12: fp_matvec_splitk4_k<T, 12, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); return;
            case 13: fp_matvec_splitk4_k<T, 13, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); return;
            case 14: fp_matvec_splitk4_k<T, 14, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); return;
            case 15: fp_matvec_splitk4_k<T, 15, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); return;
            case 16: fp_matvec_splitk4_k<T, 16, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); return;
            default: break;
        }
    }
    const dim3 grid((rows + 3) / 4), block(128);
    switch (n) {
        case 1: fp_matvec_k<T, 1, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); break;
        case 2: fp_matvec_k<T, 2, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); break;
        case 3: fp_matvec_k<T, 3, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); break;
        case 4: fp_matvec_k<T, 4, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); break;
        case 5: fp_matvec_k<T, 5, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); break;
        case 6: fp_matvec_k<T, 6, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); break;
        case 7: fp_matvec_k<T, 7, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); break;
        case 8: fp_matvec_k<T, 8, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); break;
        case 9: fp_matvec_k<T, 9, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); break;
        case 10: fp_matvec_k<T, 10, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); break;
        case 11: fp_matvec_k<T, 11, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); break;
        case 12: fp_matvec_k<T, 12, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); break;
        case 13: fp_matvec_k<T, 13, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); break;
        case 14: fp_matvec_k<T, 14, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); break;
        case 15: fp_matvec_k<T, 15, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); break;
        case 16: fp_matvec_k<T, 16, F32><<<grid, block, 0, s>>>(w, x, y, rows, k, ldy); break;
        default: throw std::invalid_argument("fp_matvec: 1..16 columns");
    }
}

template <int NT, int KS, bool F32>
__global__ void __launch_bounds__(32 * KS) bf16_tc_matvec_k(
    const __nv_bfloat16 * __restrict__ w,
    const __nv_bfloat16 * __restrict__ x,
    void * __restrict__ y,
    int rows,
    int k,
    int n,
    int ldy
) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const int r0 = blockIdx.x * 16;
    const int ra = r0 + g, rb = r0 + g + 8;
    const __nv_bfloat16 * wa = w + size_t(min(ra, rows - 1)) * size_t(k) + 8 * t;
    const __nv_bfloat16 * wb = w + size_t(min(rb, rows - 1)) * size_t(k) + 8 * t;
    const bool oka = ra < rows, okb = rb < rows;
    const __nv_bfloat16 * xc[NT];
    bool okx[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        const int col = 8 * j + g;
        okx[j] = col < n;
        xc[j] = x + size_t(okx[j] ? col : 0) * size_t(k) + 8 * t;
    }
    float acc[NT][4] = {};
    const int nch = k / 32;
#pragma unroll 2
    for (int ch = warp; ch < nch; ch += KS) {
        const int off = ch * 32;
        const uint4 A = oka ? __ldg(reinterpret_cast<const uint4 *>(wa + off)) : make_uint4(0, 0, 0, 0);
        const uint4 B = okb ? __ldg(reinterpret_cast<const uint4 *>(wb + off)) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const uint4 X = okx[j] ? __ldg(reinterpret_cast<const uint4 *>(xc[j] + off)) : make_uint4(0, 0, 0, 0);
            tqllm_dev::mma_bf16(acc[j], A.x, B.x, A.y, B.y, X.x, X.y);
            tqllm_dev::mma_bf16(acc[j], A.z, B.z, A.w, B.w, X.z, X.w);
        }
    }
    __shared__ float part[KS][NT][16][8];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        part[warp][j][g][2 * t] = acc[j][0];
        part[warp][j][g][2 * t + 1] = acc[j][1];
        part[warp][j][g + 8][2 * t] = acc[j][2];
        part[warp][j][g + 8][2 * t + 1] = acc[j][3];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < NT * 128; i += 32 * KS) {
        const int j = i / 128, r = (i / 8) % 16, c = i % 8, col = 8 * j + c, row = r0 + r;
        if (row >= rows || col >= n) continue;
        float v = part[0][j][r][c];
#pragma unroll
        for (int q = 1; q < KS; ++q) v += part[q][j][r][c];
        if constexpr (F32) static_cast<float *>(y)[size_t(col) * size_t(ldy) + size_t(row)] = v;
        else static_cast<__nv_bfloat16 *>(y)[size_t(col) * size_t(ldy) + size_t(row)] = __float2bfloat16(v);
    }
}

template <int NT, bool F32>
void launch_bf16_tc(const __nv_bfloat16 * w, const __nv_bfloat16 * x, void * y, int rows, int k, int n, cudaStream_t s, int ldy) {
    tqllm::require_mma("fp_matvec_bf16");
    const dim3 grid(unsigned((rows + 15) / 16));
    if (rows <= 1408 && k >= 512) bf16_tc_matvec_k<NT, 16, F32><<<grid, 512, 0, s>>>(w, x, y, rows, k, n, ldy);
    else if (rows <= 2816) bf16_tc_matvec_k<NT, 8, F32><<<grid, 256, 0, s>>>(w, x, y, rows, k, n, ldy);
    else bf16_tc_matvec_k<NT, 4, F32><<<grid, 128, 0, s>>>(w, x, y, rows, k, n, ldy);
}
}  // namespace

namespace tqllm_cuda {
void fp_matvec(bool bf16, const void * w, const __half * x, void * y, bool f32_out, int rows, int k, int n, cudaStream_t s, int ldy) {
    if (bf16) f32_out ? launch<__nv_bfloat16, true>(static_cast<const __nv_bfloat16 *>(w), x, y, rows, k, n, s, ldy)
                      : launch<__nv_bfloat16, false>(static_cast<const __nv_bfloat16 *>(w), x, y, rows, k, n, s, ldy);
    else f32_out ? launch<__half, true>(static_cast<const __half *>(w), x, y, rows, k, n, s, ldy)
                 : launch<__half, false>(static_cast<const __half *>(w), x, y, rows, k, n, s, ldy);
}
void fp_matvec_bf16(const void * w, const __nv_bfloat16 * x, void * y, bool f32_out, int rows, int k, int n, cudaStream_t s, int ldy) {
    if (rows <= 0 || k <= 0 || n <= 0) return;
    if (k % 32) throw std::invalid_argument("fp_matvec_bf16: columns must be a multiple of 32");
    if (!ldy) ldy = rows;
    const auto * wb = static_cast<const __nv_bfloat16 *>(w);
    for (int c0 = 0; c0 < n; c0 += 16) {
        const int b = std::min(16, n - c0);
        const __nv_bfloat16 * xb = x + size_t(c0) * size_t(k);
        void * yb = f32_out ? static_cast<void *>(static_cast<float *>(y) + size_t(c0) * size_t(ldy))
                            : static_cast<void *>(static_cast<__nv_bfloat16 *>(y) + size_t(c0) * size_t(ldy));
        if (b <= 8) {
            f32_out ? launch_bf16_tc<1, true>(wb, xb, yb, rows, k, b, s, ldy)
                    : launch_bf16_tc<1, false>(wb, xb, yb, rows, k, b, s, ldy);
        } else {
            f32_out ? launch_bf16_tc<2, true>(wb, xb, yb, rows, k, b, s, ldy)
                    : launch_bf16_tc<2, false>(wb, xb, yb, rows, k, b, s, ldy);
        }
    }
}
void fp_dequant_h(bool bf16, const void * w, __half * out, size_t n, cudaStream_t s) {
    const int blocks = int(std::min<size_t>((n + 255) / 256, 4096));
    if (bf16) fp_dequant_h_k<<<blocks, 256, 0, s>>>(static_cast<const __nv_bfloat16 *>(w), out, n);
    else fp_dequant_h_k<<<blocks, 256, 0, s>>>(static_cast<const __half *>(w), out, n);
}
}  // namespace tqllm_cuda
