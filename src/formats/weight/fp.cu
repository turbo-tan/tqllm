// Dense BF16 / F16 matrices: one warp per row, FP32 accumulation, up to 16 input columns per CTA (and arbitrary n >= 1
// tiled by 16 columns across blockIdx.y). Each column keeps its own accumulator, the same per-lane walk and the same
// warp tree, so a column's bits do not depend on how many columns the launch holds.
#include "common.cuh"
#include "device_caps.hpp"
#include "mxfp8_quant.cuh"
#include "quant_kernels.cuh"

#include <cuda_fp8.h>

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
    const size_t col0 = size_t(blockIdx.y) * 16u;
    x += col0 * size_t(k);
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
            if constexpr (F32) static_cast<float *>(y)[(col0 + size_t(c)) * size_t(ldy) + size_t(row)] = v;
            else static_cast<__nv_bfloat16 *>(y)[(col0 + size_t(c)) * size_t(ldy) + size_t(row)] = __float2bfloat16(v);
        }
    }
}

template <typename T>
__global__ void fp_dequant_h_k(const T * __restrict__ w, __half * out, size_t n) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        out[i] = __float2half(to_f(w[i]));
}

template <typename T>
__global__ void fp_expert_matvec_k(const T * __restrict__ w, const __half * __restrict__ x,
                                   __nv_bfloat16 * __restrict__ y, int rows, int k,
                                   const int * __restrict__ ids, int assign0, int topk, bool per_expert_input) {
    const int assign = assign0 + int(blockIdx.y);
    const int e = ids[assign];
    if (e < 0) return;
    const int row = int(blockIdx.x) * (int(blockDim.x) / 32) + int(threadIdx.x) / 32;
    if (row >= rows) return;
    const int lane = int(threadIdx.x) & 31;
    const int x_row = per_expert_input ? assign : (assign / topk);
    const T * wr = w + (size_t(e) * size_t(rows) + size_t(row)) * size_t(k);
    const __half * xr = x + size_t(x_row) * size_t(k);
    float acc = 0.0f;
    if ((k % 8) == 0) {
        for (int i = lane * 8; i < k; i += 256) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4 *>(wr + i));
            const uint4 xv = __ldg(reinterpret_cast<const uint4 *>(xr + i));
            const T * we = reinterpret_cast<const T *>(&wv);
            const __half * xe = reinterpret_cast<const __half *>(&xv);
#pragma unroll
            for (int j = 0; j < 8; ++j) acc += to_f(we[j]) * __half2float(xe[j]);
        }
    } else {
        for (int i = lane; i < k; i += 32) acc += to_f(wr[i]) * __half2float(xr[i]);
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[size_t(assign) * size_t(rows) + size_t(row)] = __float2bfloat16(acc);
}

template <typename T, int N, bool F32>
__global__ void __launch_bounds__(128) fp_matvec_splitk4_k(
    const T * __restrict__ w, const __half * __restrict__ x, void * y, int rows, int k, int ldy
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
        if constexpr (F32) static_cast<float *>(y)[(col0 + size_t(lane)) * size_t(ldy) + size_t(row)] = s;
        else static_cast<__nv_bfloat16 *>(y)[(col0 + size_t(lane)) * size_t(ldy) + size_t(row)] = __float2bfloat16(s);
    }
}

template <typename T, bool F32>
void launch_tile(const T * w, const __half * x, void * y, int rows, int k, int n, unsigned gy,
                 cudaStream_t s, int ldy) {
    if (rows <= 2048 && k >= 2048 && (k % 8) == 0) {
        const dim3 grid{unsigned(rows), gy, 1u}, block{128u, 1u, 1u};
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
    const dim3 grid{unsigned((rows + 3) / 4), gy, 1u}, block{128u, 1u, 1u};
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
        default: throw std::invalid_argument("fp_matvec: invalid column tile");
    }
}

template <typename T, bool F32>
void launch(const T * w, const __half * x, void * y, int rows, int k, int n, cudaStream_t s, int ldy) {
    if (n < 1) throw std::invalid_argument("fp_matvec: n must be >= 1");
    if (rows <= 0 || k <= 0) return;
    if (!ldy) ldy = rows;
    auto * yf = static_cast<float *>(y);
    auto * yb = static_cast<__nv_bfloat16 *>(y);
    int c0 = 0;
    while (n - c0 >= 16) {
        const int tiles = std::min((n - c0) / 16, 65535);
        void * yp = F32 ? static_cast<void *>(yf + size_t(c0) * size_t(ldy))
                        : static_cast<void *>(yb + size_t(c0) * size_t(ldy));
        launch_tile<T, F32>(w, x + size_t(c0) * size_t(k), yp, rows, k, 16, unsigned(tiles), s, ldy);
        c0 += tiles * 16;
    }
    if (c0 < n) {
        void * yp = F32 ? static_cast<void *>(yf + size_t(c0) * size_t(ldy))
                        : static_cast<void *>(yb + size_t(c0) * size_t(ldy));
        launch_tile<T, F32>(w, x + size_t(c0) * size_t(k), yp, rows, k, n - c0, 1u, s, ldy);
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

__device__ __forceinline__ uint8_t nvf4_quant_elem_fp(float v) {
    const uint8_t sign = v < 0.0f ? 8u : 0u;
    const float a = fabsf(v);
    uint8_t mag = 0u;
    if (a >= 0.25f) {
        if (a < 0.75f) mag = 1u;
        else if (a < 1.25f) mag = 2u;
        else if (a < 1.75f) mag = 3u;
        else if (a < 2.5f) mag = 4u;
        else if (a < 3.5f) mag = 5u;
        else if (a < 5.0f) mag = 6u;
        else mag = 7u;
    }
    return sign | mag;
}

// Parameterized load-time requantizer from BF16/F16 [rows, k] to Q8E (0), MXFP8 (1), or NVF4 (2).
template <typename SrcT, int DstFmt>
__global__ void __launch_bounds__(256) dense_requant_row_k(
    const SrcT * __restrict__ src, uint8_t * __restrict__ dst_w, void * __restrict__ dst_aux, int rows, int k
) {
    const int r = int(blockIdx.x), tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    if (r >= rows) return;
    const SrcT * wr = src + size_t(r) * size_t(k);

    if constexpr (DstFmt == 0 || DstFmt == 1) {
        const int nb = k >> 5;
        uint8_t * dr = (DstFmt == 0) ? (dst_w + size_t(r) * size_t(k)) : (dst_w + size_t(r) * size_t(k + nb));
        __half * ar = (DstFmt == 0) ? (static_cast<__half *>(dst_aux) + size_t(r) * size_t(nb)) : nullptr;
        for (int b = warp; b < nb; b += 8) {
            const float v = to_f(wr[size_t(b) * 32u + size_t(lane)]);
            float amax = fabsf(v);
#pragma unroll
            for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            if constexpr (DstFmt == 0) {
                const __half dh = __float2half(amax / 127.0f);
                const float d = __half2float(dh);
                const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
                int q = __float2int_rn(v * inv);
                q = max(-127, min(127, q));
                dr[size_t(b) * 32u + size_t(lane)] = uint8_t(int8_t(q));
                if (lane == 0) ar[b] = dh;
            } else {
                uint8_t sc_u8 = 127;
                float inv = 1.0f;
                tqllm_cuda::mxfp8_ue8m0_from_amax(amax, sc_u8, inv);
                dr[size_t(b) * 32u + size_t(lane)] = (amax > 0.0f) ? __nv_fp8_e4m3(v * inv).__x : 0u;
                if (lane == 0) dr[size_t(k) + size_t(b)] = sc_u8;
            }
        }
    } else {
        const int ng = k >> 4;
        uint8_t * cr = dst_w + size_t(r) * size_t(k >> 1);
        uint8_t * ar = static_cast<uint8_t *>(dst_aux) + size_t(r) * size_t(ng + 4);
        float amax = 0.0f;
        for (int c = tid; c < k; c += 256) amax = fmaxf(amax, fabsf(to_f(wr[c])));
#pragma unroll
        for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        __shared__ float wmax[8], g_s;
        if (lane == 0) wmax[warp] = amax;
        __syncthreads();
        if (tid == 0) {
            float m = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) m = fmaxf(m, wmax[i]);
            g_s = m > 0.0f ? (m / (6.0f * 256.0f)) : 1.0f;
            *reinterpret_cast<float *>(ar + ng) = g_s;
        }
        __syncthreads();
        const float gl = g_s;
        const float inv_gl = 1.0f / gl;
        for (int g = tid; g < ng; g += 256) {
            float vals[16];
            float gm = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                vals[j] = to_f(wr[size_t(g) * 16u + size_t(j)]);
                gm = fmaxf(gm, fabsf(vals[j]));
            }
            const float sf = gm > 0.0f ? (gm * inv_gl) / 6.0f : 0.0f;
            uint8_t sc = 0;
            if (sf > 0.0f) {
                sc = __nv_fp8_e4m3(sf).__x;
                if ((sc & 0x7fu) > 0x7eu) sc = 0x7eu;
            }
            __nv_fp8_e4m3 s8;
            s8.__x = sc;
            const float step = float(s8) * gl;
            const float inv = step > 0.0f ? (1.0f / step) : 0.0f;
            uint8_t packed[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const uint8_t lo = nvf4_quant_elem_fp(vals[2 * u] * inv);
                const uint8_t hi = nvf4_quant_elem_fp(vals[2 * u + 1] * inv);
                packed[u] = uint8_t(lo | (hi << 4));
            }
            *reinterpret_cast<uint64_t *>(cr + size_t(g) * 8u) = *reinterpret_cast<const uint64_t *>(packed);
            ar[g] = sc;
        }
    }
}
}  // namespace

namespace tqllm_cuda {
void dense_requant_from_fp(bool src_bf16, int dst_fmt, const void * src_dev, uint8_t * dst_w, void * dst_aux,
                           int rows, int k, cudaStream_t s) {
    if (!src_dev || !dst_w || rows <= 0 || k <= 0 || (k % 32) != 0)
        throw std::invalid_argument("dense_requant_from_fp: invalid shape or pointer");
    if (dst_fmt < 0 || dst_fmt > 2)
        throw std::invalid_argument("dense_requant_from_fp: dst_fmt must be 0 (Q8E), 1 (MXFP8), or 2 (NVF4)");
    if (dst_fmt != 1 && !dst_aux)
        throw std::invalid_argument("dense_requant_from_fp: Q8E and NVF4 require dst_aux");
    if ((dst_fmt == 0 || dst_fmt == 2) && (k % 64) != 0)
        throw std::invalid_argument("dense_requant_from_fp: Q8E and NVF4 require k % 64 == 0");
    if (src_bf16) {
        const auto * sp = static_cast<const __nv_bfloat16 *>(src_dev);
        if (dst_fmt == 0) dense_requant_row_k<__nv_bfloat16, 0><<<unsigned(rows), 256, 0, s>>>(sp, dst_w, dst_aux, rows, k);
        else if (dst_fmt == 1) dense_requant_row_k<__nv_bfloat16, 1><<<unsigned(rows), 256, 0, s>>>(sp, dst_w, dst_aux, rows, k);
        else dense_requant_row_k<__nv_bfloat16, 2><<<unsigned(rows), 256, 0, s>>>(sp, dst_w, dst_aux, rows, k);
    } else {
        const auto * sp = static_cast<const __half *>(src_dev);
        if (dst_fmt == 0) dense_requant_row_k<__half, 0><<<unsigned(rows), 256, 0, s>>>(sp, dst_w, dst_aux, rows, k);
        else if (dst_fmt == 1) dense_requant_row_k<__half, 1><<<unsigned(rows), 256, 0, s>>>(sp, dst_w, dst_aux, rows, k);
        else dense_requant_row_k<__half, 2><<<unsigned(rows), 256, 0, s>>>(sp, dst_w, dst_aux, rows, k);
    }
    const cudaError_t err = cudaPeekAtLastError();
    if (err != cudaSuccess) throw std::runtime_error(std::string("dense_requant_from_fp: ") + cudaGetErrorString(err));
}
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
void fp_expert_matvec(bool bf16, const void * w, const __half * x, __nv_bfloat16 * y, int rows, int k,
                      const int * ids, int n, int topk, bool per_expert_input, cudaStream_t s) {
    if (rows <= 0 || k <= 0 || n <= 0 || topk <= 0) return;
    const int total = n * topk;
    const unsigned gx = unsigned((rows + 3) / 4);
    for (int a0 = 0; a0 < total; a0 += 65535) {
        const unsigned gy = unsigned(std::min(65535, total - a0));
        const dim3 grid{gx, gy, 1u}, block{128u, 1u, 1u};
        if (bf16) {
            fp_expert_matvec_k<__nv_bfloat16><<<grid, block, 0, s>>>(
                static_cast<const __nv_bfloat16 *>(w), x, y, rows, k, ids, a0, topk, per_expert_input);
        } else {
            fp_expert_matvec_k<__half><<<grid, block, 0, s>>>(
                static_cast<const __half *>(w), x, y, rows, k, ids, a0, topk, per_expert_input);
        }
    }
}
}  // namespace tqllm_cuda
