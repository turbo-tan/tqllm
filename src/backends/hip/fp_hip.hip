// Native AMD ROCm/HIP wave32 dense BF16 / F16 kernels (RDNA3 / RDNA4: gfx11xx / gfx12xx).
// One wave32 per row, FP32 accumulation, up to 16 input columns per CTA (tiled across blockIdx.y for n > 16).
// Each column keeps its own accumulator, per-lane walk, and reduction tree so output bits are independent of batch width.
#include "hip_device.cuh"
#include "common_kernels.cuh"
#include "quant_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

using tqllm_hip::out_col;
using tqllm_hip::pad_grid_x;
using tqllm_hip::to_f;

template <typename T, typename InT, int N, bool F32>
__global__ void __launch_bounds__(128) fp_matvec_k(
    const T * __restrict__ w, const InT * __restrict__ x, void * __restrict__ y, int rows, int k, int ldy
) {
    const int row = int(blockIdx.x) * (int(blockDim.x) >> 5) + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (row >= rows) return;
    const size_t col0 = size_t(blockIdx.y) * 16u;
    x += col0 * size_t(k);
    const T * wr = w + size_t(row) * size_t(k);
    float acc[N] = {};
    const bool vec8 = ((k & 7) == 0) &&
                      (((reinterpret_cast<uintptr_t>(wr) | reinterpret_cast<uintptr_t>(x)) & 15u) == 0u);
    if (vec8) {
        for (int64_t i = int64_t(lane) * 8; i < k; i += 256) {
            const uint4 wv = *reinterpret_cast<const uint4 *>(wr + i);
            T we[8];
            std::memcpy(we, &wv, sizeof(we));
#pragma unroll
            for (int c = 0; c < N; ++c) {
                const uint4 xv = *reinterpret_cast<const uint4 *>(x + size_t(c) * size_t(k) + size_t(i));
                InT xe[8];
                std::memcpy(xe, &xv, sizeof(xe));
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[c] = fmaf(to_f(we[j]), to_f(xe[j]), acc[c]);
            }
        }
    } else {
        for (int64_t i = lane; i < k; i += 32) {
            const float wv = to_f(wr[i]);
#pragma unroll
            for (int c = 0; c < N; ++c) acc[c] = fmaf(wv, to_f(x[size_t(c) * size_t(k) + size_t(i)]), acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < N; ++c) {
        float v = acc[c];
#pragma unroll
        for (int o = 16; o; o >>= 1) v += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, v, o);
        if (lane == 0) {
            const size_t idx = (col0 + size_t(c)) * size_t(ldy) + size_t(row);
            if constexpr (F32) static_cast<float *>(y)[idx] = v;
            else static_cast<__nv_bfloat16 *>(y)[idx] = __float2bfloat16_rn(v);
        }
    }
}

template <typename T, typename InT, int N, bool F32>
__global__ void __launch_bounds__(128) fp_matvec_splitk4_k(
    const T * __restrict__ w, const InT * __restrict__ x, void * __restrict__ y, int rows, int k, int ldy
) {
    __shared__ float sm[4][N];
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const size_t col0 = size_t(blockIdx.y) * 16u;
    x += col0 * size_t(k);
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const T * wr = w + size_t(row) * size_t(k);
    float acc[N] = {};
    for (int64_t i = int64_t(warp * 32 + lane) * 8; i < k; i += 1024) {
        const uint4 wv = *reinterpret_cast<const uint4 *>(wr + i);
        T we[8];
        std::memcpy(we, &wv, sizeof(we));
#pragma unroll
        for (int c = 0; c < N; ++c) {
            const uint4 xv = *reinterpret_cast<const uint4 *>(x + size_t(c) * size_t(k) + size_t(i));
            InT xe[8];
            std::memcpy(xe, &xv, sizeof(xe));
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[c] = fmaf(to_f(we[j]), to_f(xe[j]), acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < N; ++c) {
        float v = acc[c];
#pragma unroll
        for (int o = 16; o; o >>= 1) v += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, v, o);
        if (lane == 0) sm[warp][c] = v;
    }
    __syncthreads();
    if (warp == 0 && lane < N) {
        const float s = sm[0][lane] + sm[1][lane] + sm[2][lane] + sm[3][lane];
        const size_t idx = (col0 + size_t(lane)) * size_t(ldy) + size_t(row);
        if constexpr (F32) static_cast<float *>(y)[idx] = s;
        else static_cast<__nv_bfloat16 *>(y)[idx] = __float2bfloat16_rn(s);
    }
}

__device__ __forceinline__ void amax_merge(float & v, uint32_t & ix, float ov, uint32_t oi) {
    if (ov > v || (ov == v && oi < ix)) {
        v = ov;
        ix = oi;
    }
}

__global__ void __launch_bounds__(256) argmax_cols1_k(
    const float * __restrict__ x, int len, float * __restrict__ pv, uint32_t * __restrict__ pi, int nb
) {
    const int n = int(blockIdx.y);
    const float * xn = x + int64_t(n) * len;
    float v = -INFINITY;
    uint32_t ix = 0xffffffffu;
    for (int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x); i < len;
         i += int(gridDim.x) * int(blockDim.x)) {
        amax_merge(v, ix, xn[i], uint32_t(i));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        amax_merge(v, ix, tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, v, o),
                   tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, ix, o));
    }
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    if ((threadIdx.x & 31u) == 0u) {
        sv[threadIdx.x >> 5] = v;
        si[threadIdx.x >> 5] = ix;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        for (int w = 1; w < 8; ++w) amax_merge(v, ix, sv[w], si[w]);
        pv[int64_t(n) * nb + blockIdx.x] = v;
        pi[int64_t(n) * nb + blockIdx.x] = ix;
    }
}

__global__ void __launch_bounds__(32) argmax_cols2_k(
    const float * __restrict__ pv, const uint32_t * __restrict__ pi, int nb, uint32_t * __restrict__ out
) {
    const int n = int(blockIdx.x);
    float v = -INFINITY;
    uint32_t ix = 0xffffffffu;
    for (int i = int(threadIdx.x); i < nb; i += 32) {
        amax_merge(v, ix, pv[int64_t(n) * nb + i], pi[int64_t(n) * nb + i]);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        amax_merge(v, ix, tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, v, o),
                   tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, ix, o));
    }
    if (threadIdx.x == 0u) out[n] = ix;
}

template <bool REG>
__global__ void __launch_bounds__(256) topk16_chunk_k(
    const float * __restrict__ x, int len, int chunk, float * __restrict__ cv, uint32_t * __restrict__ ci
) {
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    __shared__ float lv_s;
    __shared__ uint32_t li_s;
    const int row = int(blockIdx.y), c = int(blockIdx.x);
    const int beg = c * chunk, end = min(len, beg + chunk);
    const float * xr = x + int64_t(row) * len;
    if (threadIdx.x == 0u) {
        lv_s = INFINITY;
        li_s = 0xffffffffu;
    }
    __syncthreads();
    float my_v[REG ? 16 : 1];
    int my_n = 0;
    for (int r = 0; r < 16; ++r) {
        float bv = -INFINITY;
        uint32_t bi = 0xffffffffu;
        const float lv = lv_s;
        const uint32_t li = li_s;
        if constexpr (REG) {
            if (r == 0) {
                for (int i = beg + int(threadIdx.x); i < end; i += int(blockDim.x)) {
                    const float v = xr[i];
                    my_v[my_n++] = v;
                    amax_merge(bv, bi, v, uint32_t(i));
                }
            } else {
                for (int j = 0; j < my_n; ++j) {
                    const uint32_t i = uint32_t(beg + int(threadIdx.x) + j * int(blockDim.x));
                    const float v = my_v[j];
                    const bool below = v < lv || (v == lv && i > li);
                    if (below) amax_merge(bv, bi, v, i);
                }
            }
        } else {
            for (int i = beg + int(threadIdx.x); i < end; i += int(blockDim.x)) {
                const float v = xr[i];
                const bool below = (r == 0) || (v < lv || (v == lv && uint32_t(i) > li));
                if (below) amax_merge(bv, bi, v, uint32_t(i));
            }
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            amax_merge(bv, bi, tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, bv, o),
                       tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, bi, o));
        }
        if ((threadIdx.x & 31u) == 0u) {
            sv[threadIdx.x >> 5] = bv;
            si[threadIdx.x >> 5] = bi;
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            for (int w = 1; w < 8; ++w) amax_merge(bv, bi, sv[w], si[w]);
            const int64_t o = (int64_t(row) * int(gridDim.x) + c) * 16 + r;
            cv[o] = bv;
            ci[o] = bi;
            lv_s = bv;
            li_s = bi;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) topk16_merge_k(
    const float * __restrict__ cv, const uint32_t * __restrict__ ci, int ncand,
    float * __restrict__ vals, uint32_t * __restrict__ idx
) {
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    __shared__ float lv_s;
    __shared__ uint32_t li_s;
    const int row = int(blockIdx.x), tid = int(threadIdx.x);
    const float * v = cv + int64_t(row) * ncand;
    const uint32_t * ix = ci + int64_t(row) * ncand;
    if (tid == 0) {
        lv_s = INFINITY;
        li_s = 0xffffffffu;
    }
    __syncthreads();
    float mv[4];
    uint32_t mi[4];
    int mn = 0;
    for (int i = tid; i < ncand && mn < 4; i += 256) {
        mv[mn] = v[i];
        mi[mn] = ix[i];
        ++mn;
    }
    for (int r = 0; r < 16; ++r) {
        float bv = -INFINITY;
        uint32_t bi = 0xffffffffu;
        const float lv = lv_s;
        const uint32_t li = li_s;
        for (int j = 0; j < mn; ++j) {
            const float cv_j = mv[j];
            const uint32_t ci_j = mi[j];
            if (ci_j == 0xffffffffu) continue;
            const bool below = (r == 0) || cv_j < lv || (cv_j == lv && ci_j > li);
            if (below) amax_merge(bv, bi, cv_j, ci_j);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            amax_merge(bv, bi, tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, bv, o),
                       tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, bi, o));
        }
        if ((tid & 31) == 0) {
            sv[tid >> 5] = bv;
            si[tid >> 5] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            for (int w = 1; w < 8; ++w) amax_merge(bv, bi, sv[w], si[w]);
            vals[int64_t(row) * 16 + r] = bv;
            idx[int64_t(row) * 16 + r] = bi;
            lv_s = bv;
            li_s = bi;
        }
        __syncthreads();
    }
}

template <typename T>
__global__ void fp_dequant_h_k(const T * __restrict__ w, __half * __restrict__ out, size_t n) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        out[i] = __float2half_rn(to_f(w[i]));
    }
}

template <typename T>
__global__ void __launch_bounds__(128) fp_expert_matvec_k(
    const T * __restrict__ w, const __half * __restrict__ x, __nv_bfloat16 * __restrict__ y,
    int rows, int k, const int * __restrict__ ids, int64_t assign0, int topk, bool per_expert_input
) {
    const int row = int(blockIdx.x) * (int(blockDim.x) >> 5) + (int(threadIdx.x) >> 5);
    if (row >= rows) return;
    const int64_t assign = assign0 + int64_t(blockIdx.y);
    const int e = ids[assign];
    if (e < 0) return;
    const int lane = int(threadIdx.x) & 31;
    const int64_t x_row = per_expert_input ? assign : (assign / topk);
    const T * wr = w + (size_t(e) * size_t(rows) + size_t(row)) * size_t(k);
    const __half * xr = x + size_t(x_row) * size_t(k);
    float acc = 0.0f;
    const bool vec8 = ((k & 7) == 0) &&
                      (((reinterpret_cast<uintptr_t>(wr) | reinterpret_cast<uintptr_t>(xr)) & 15u) == 0u);
    if (vec8) {
        for (int64_t i = int64_t(lane) * 8; i < k; i += 256) {
            const uint4 wv = *reinterpret_cast<const uint4 *>(wr + i);
            const uint4 xv = *reinterpret_cast<const uint4 *>(xr + i);
            T we[8];
            __half xe[8];
            std::memcpy(we, &wv, sizeof(we));
            std::memcpy(xe, &xv, sizeof(xe));
#pragma unroll
            for (int j = 0; j < 8; ++j) acc = fmaf(to_f(we[j]), __half2float(xe[j]), acc);
        }
    } else {
        for (int64_t i = lane; i < k; i += 32) acc = fmaf(to_f(wr[i]), __half2float(xr[i]), acc);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) acc += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, acc, o);
    if (lane == 0) y[size_t(assign) * size_t(rows) + size_t(row)] = __float2bfloat16_rn(acc);
}

template <typename T, typename InT, bool F32>
void launch_fp(const T * w, const InT * x, void * y, int rows, int k, int n, cudaStream_t s, int ldy) {
    if (n < 1) throw std::invalid_argument("fp_matvec: n must be >= 1");
    if (rows <= 0 || k <= 0) return;
    if (!w || !x || !y) throw std::invalid_argument("fp_matvec: null pointer");
    if (ldy < 0 || (ldy > 0 && ldy < rows)) throw std::invalid_argument("fp_matvec: invalid ldy");
    if (!ldy) ldy = rows;
    tqllm_hip::dispatch_col_tiles(n, "fp_matvec", [&]<int N>(int c0, unsigned gy) {
        const InT * xt = x + size_t(c0) * size_t(k);
        void * yt = out_col<F32>(y, c0, ldy);
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(xt)) & 15u) == 0u;
        const bool splitk4 = aligned16 && rows <= 2048 && k >= 2048 && (k % 8) == 0;
        const unsigned gx = pad_grid_x(splitk4 ? uint64_t(rows) : (uint64_t(rows) + 3u) / 4u, "fp_matvec");
        if (splitk4) {
            fp_matvec_splitk4_k<T, InT, N, F32><<<dim3{gx, gy, 1u}, 128, 0, s>>>(w, xt, yt, rows, k, ldy);
        } else {
            fp_matvec_k<T, InT, N, F32><<<dim3{gx, gy, 1u}, 128, 0, s>>>(w, xt, yt, rows, k, ldy);
        }
        tqllm_hip::check_launch("fp_matvec");
    });
}

}  // namespace

namespace tqllm_cuda {

void f32_to_bf16(const float * x, __nv_bfloat16 * y, int64_t n, cudaStream_t s) {
    tqllm_cuda::common::f32_to_bf16(x, y, n, s);
}

void bf16_to_h(const __nv_bfloat16 * x, __half * y, int n, cudaStream_t s) {
    tqllm_cuda::common::bf16_to_f16(x, y, int64_t(n), s);
}

void argmax_cols(const float * x, int len, int ncols, uint32_t * out, void * scratch, cudaStream_t s) {
    if (len <= 0 || ncols <= 0) return;
    if (!x || !out || !scratch) throw std::invalid_argument("argmax_cols: null pointer");
    constexpr int NB = 128;
    auto * pv = static_cast<float *>(scratch);
    auto * pi = reinterpret_cast<uint32_t *>(pv + size_t(ncols) * NB);
    for (int c0 = 0; c0 < ncols; c0 += 65535) {
        const int nc = std::min(65535, ncols - c0);
        argmax_cols1_k<<<dim3(unsigned(NB), unsigned(nc), 1u), 256, 0, s>>>(
            x + int64_t(c0) * len, len, pv + int64_t(c0) * NB, pi + int64_t(c0) * NB, NB);
        tqllm_hip::check_launch("argmax_cols1");
    }
    argmax_cols2_k<<<unsigned(ncols), 32, 0, s>>>(pv, pi, NB, out);
    tqllm_hip::check_launch("argmax_cols2");
}

void topk16_big(const float * x, int len, int rows, float * vals, uint32_t * idx, void * scratch, cudaStream_t s) {
    if (len <= 0 || rows <= 0) return;
    if (!x || !vals || !idx || !scratch) throw std::invalid_argument("topk16_big: null pointer");
    constexpr int NCH = 64;
    const int chunk = (len + NCH - 1) / NCH;
    auto * cv = static_cast<float *>(scratch);
    auto * ci = reinterpret_cast<uint32_t *>(cv + size_t(rows) * NCH * 16);
    for (int r0 = 0; r0 < rows; r0 += 65535) {
        const int nr = std::min(65535, rows - r0);
        if (chunk <= 256 * 16) {
            topk16_chunk_k<true><<<dim3(unsigned(NCH), unsigned(nr), 1u), 256, 0, s>>>(
                x + int64_t(r0) * len, len, chunk, cv + int64_t(r0) * NCH * 16, ci + int64_t(r0) * NCH * 16);
        } else {
            topk16_chunk_k<false><<<dim3(unsigned(NCH), unsigned(nr), 1u), 256, 0, s>>>(
                x + int64_t(r0) * len, len, chunk, cv + int64_t(r0) * NCH * 16, ci + int64_t(r0) * NCH * 16);
        }
        tqllm_hip::check_launch("topk16_big_chunk");
    }
    topk16_merge_k<<<unsigned(rows), 256, 0, s>>>(cv, ci, NCH * 16, vals, idx);
    tqllm_hip::check_launch("topk16_big_merge");
}

void fp_matvec(bool bf16, const void * w, const __half * x, void * y, bool f32_out, int rows, int k, int n,
               cudaStream_t s, int ldy) {
    if (bf16) {
        if (f32_out) launch_fp<__nv_bfloat16, __half, true>(static_cast<const __nv_bfloat16 *>(w), x, y, rows, k, n, s, ldy);
        else launch_fp<__nv_bfloat16, __half, false>(static_cast<const __nv_bfloat16 *>(w), x, y, rows, k, n, s, ldy);
    } else {
        if (f32_out) launch_fp<__half, __half, true>(static_cast<const __half *>(w), x, y, rows, k, n, s, ldy);
        else launch_fp<__half, __half, false>(static_cast<const __half *>(w), x, y, rows, k, n, s, ldy);
    }
}

void fp_matvec_bf16(const void * w, const __nv_bfloat16 * x, void * y, bool f32_out, int rows, int k, int n,
                    cudaStream_t s, int ldy) {
    if (rows <= 0 || k <= 0 || n <= 0) return;
    if ((k % 32) != 0) throw std::invalid_argument("fp_matvec_bf16: columns must be a multiple of 32");
    if (f32_out) launch_fp<__nv_bfloat16, __nv_bfloat16, true>(static_cast<const __nv_bfloat16 *>(w), x, y, rows, k, n, s, ldy);
    else launch_fp<__nv_bfloat16, __nv_bfloat16, false>(static_cast<const __nv_bfloat16 *>(w), x, y, rows, k, n, s, ldy);
}

void fp_dequant_h(bool bf16, const void * w, __half * out, size_t n, cudaStream_t s) {
    if (!n) return;
    if (!w || !out) throw std::invalid_argument("fp_dequant_h: null pointer");
    const unsigned blocks = unsigned(std::min<size_t>((n + 255u) / 256u, 4096u));
    if (bf16) fp_dequant_h_k<<<blocks, 256, 0, s>>>(static_cast<const __nv_bfloat16 *>(w), out, n);
    else fp_dequant_h_k<<<blocks, 256, 0, s>>>(static_cast<const __half *>(w), out, n);
    tqllm_hip::check_launch("fp_dequant_h");
}

void fp_expert_matvec(bool bf16, const void * w, const __half * x, __nv_bfloat16 * y, int rows, int k,
                      const int * ids, int n, int topk, bool per_expert_input, cudaStream_t s) {
    if (rows <= 0 || k <= 0 || n <= 0 || topk <= 0) return;
    if (!w || !x || !y || !ids) throw std::invalid_argument("fp_expert_matvec: null pointer");
    const int64_t total = int64_t(n) * int64_t(topk);
    const unsigned gx = pad_grid_x((uint64_t(rows) + 3u) / 4u, "fp_expert_matvec");
    for (int64_t a0 = 0; a0 < total; a0 += 65535) {
        const unsigned gy = unsigned(std::min<int64_t>(65535, total - a0));
        const dim3 grid{gx, gy, 1u}, block{128u, 1u, 1u};
        if (bf16) {
            fp_expert_matvec_k<__nv_bfloat16><<<grid, block, 0, s>>>(
                static_cast<const __nv_bfloat16 *>(w), x, y, rows, k, ids, a0, topk, per_expert_input);
        } else {
            fp_expert_matvec_k<__half><<<grid, block, 0, s>>>(
                static_cast<const __half *>(w), x, y, rows, k, ids, a0, topk, per_expert_input);
        }
        tqllm_hip::check_launch("fp_expert_matvec");
    }
}

}  // namespace tqllm_cuda
