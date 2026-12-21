// NVFP4 (modelopt) weight kernels, the Qwen3.8-Flash-Next expert format: codes [rows][k / 2] (E2M1 pairs, low nibble =
// even column), FP8 E4M3 scale per 16 [rows][k / 16], FP32 global scale; w = e2m1 * fp8(scale) * global.
// First version: correctness reference for the Flash-Next engine (one warp per row, FP32 accumulate), not tuned.
#include "common.cuh"
#include "quant_kernels.cuh"

#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace tqllm_cuda {
namespace {
__device__ __constant__ float E2M1[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                          -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

// grid (rows / 8), 256 threads: warp = row, lanes stride over the 16-weight groups; up to 8 columns
template <int NCOL>
__global__ void __launch_bounds__(256) nvfp4_matvec_k(const uint8_t * w, const uint8_t * sc, float gscale,
                                                      const __nv_bfloat16 * x, float * y, int rows, int k) {
    const int lane = threadIdx.x % 32, row = blockIdx.x * 8 + threadIdx.x / 32;
    if (row >= rows) return;
    const int ng = k / 16;
    const uint8_t * wr = w + int64_t(row) * (k / 2);
    const uint8_t * sr = sc + int64_t(row) * ng;
    float acc[NCOL] = {};
    for (int g = lane; g < ng; g += 32) {
        __nv_fp8_e4m3 s8;
        s8.__x = sr[g];
        const float s = float(s8);
        const uint64_t codes = *reinterpret_cast<const uint64_t *>(wr + g * 8);  // 16 nibbles
#pragma unroll
        for (int e = 0; e < 16; ++e) {
            const float wv = E2M1[(codes >> (4 * e)) & 15u] * s;
#pragma unroll
            for (int c = 0; c < NCOL; ++c) acc[c] += wv * __bfloat162float(x[int64_t(c) * k + g * 16 + e]);
        }
    }
#pragma unroll
    for (int c = 0; c < NCOL; ++c) {
        float v = acc[c];
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) y[int64_t(c) * rows + row] = v * gscale;
    }
}

// NVF4 device layout (q4.cpp): codes [rows][k / 2] natural nibbles (low = even column); aux row = k / 16 E4M3 group scales,
// then the row's F32 global. FP16 of the exact value e2m1 * scale * global.
__global__ void nvf4_dequant_h_k(const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux, __half * out, int64_t row0,
                                 int64_t n, int k, bool tiled) {
    const int64_t ab = k / 16 + 4;
    const int nb = k / 32;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x) {
        const int64_t r = row0 + i / k, c = i % k;
        const uint8_t * a = aux + r * ab;
        __nv_fp8_e4m3 s8;
        s8.__x = a[c / 16];
        const float gl = *reinterpret_cast<const float *>(a + k / 16);
        const int64_t off = tiled
            ? (((int64_t(r >> 4) * (nb >> 2) + ((c >> 5) >> 2)) * 16 + (int(r) & 15)) * 4 + ((int(c) >> 5) & 3)) * 16 + ((c & 31) >> 1)
            : (r * (k / 2) + c / 2);
        const uint8_t q = w[off];
        out[i] = __float2half(E2M1[(c & 1) ? q >> 4 : q & 15] * float(s8) * gl);
    }
}

__device__ __forceinline__ uint8_t nvf4_quant_elem(float v) {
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

__global__ void __launch_bounds__(256) nvf4_quantize_h_k(const __half * __restrict__ w, int rows, int k,
                                                           uint8_t * __restrict__ codes,
                                                           uint8_t * __restrict__ aux) {
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (r >= rows) return;
    const __half * wr = w + int64_t(r) * k;
    float amax = 0.0f;
    for (int c = tid * 2; c < k; c += blockDim.x * 2) {
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(wr + c));
        amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
    }
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    __shared__ float wmax[8], g_s;
    if (lane == 0) wmax[warp] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
        for (int i = 0; i < 8; ++i) m = fmaxf(m, wmax[i]);
        g_s = m > 0.0f ? m / (6.0f * 256.0f) : 1.0f;
        *reinterpret_cast<float *>(aux + int64_t(r) * (k / 16 + 4) + k / 16) = g_s;
    }
    __syncthreads();
    const float gl = g_s;
    const float inv_gl = 1.0f / gl;
    const int ng = k >> 4;
    uint8_t * cr = codes + int64_t(r) * (k >> 1);
    uint8_t * sr = aux + int64_t(r) * (ng + 4);
    for (int g = tid; g < ng; g += blockDim.x) {
        const uint4 * gp = reinterpret_cast<const uint4 *>(wr + g * 16);
        const uint4 v0 = gp[0], v1 = gp[1];
        const __half * h0 = reinterpret_cast<const __half *>(&v0);
        const __half * h1 = reinterpret_cast<const __half *>(&v1);
        float vals[16];
        float gm = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            vals[j] = __half2float(h0[j]);
            vals[j + 8] = __half2float(h1[j]);
            gm = fmaxf(gm, fmaxf(fabsf(vals[j]), fabsf(vals[j + 8])));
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
        const float inv = step > 0.0f ? 1.0f / step : 0.0f;
        uint8_t packed[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint8_t lo = nvf4_quant_elem(vals[2 * u] * inv);
            const uint8_t hi = nvf4_quant_elem(vals[2 * u + 1] * inv);
            packed[u] = uint8_t(lo | (hi << 4));
        }
        *reinterpret_cast<uint64_t *>(cr + g * 8) = *reinterpret_cast<const uint64_t *>(packed);
        sr[g] = sc;
    }
}
}  // namespace

void nvf4_dequant_h(const uint8_t * w, const void * aux, __half * out, int row0, int nrows, int k, cudaStream_t s, bool tiled) {
    const int64_t n = int64_t(nrows) * k;
    nvf4_dequant_h_k<<<int(std::min<int64_t>((n + 255) / 256, 4096)), 256, 0, s>>>(w, static_cast<const uint8_t *>(aux), out, row0, n, k, tiled);
}

void nvf4_quantize_h(const __half * w, int rows, int k, uint8_t * codes, void * aux, cudaStream_t s) {
    if (!w || !codes || !aux || rows <= 0 || k <= 0 || (k % 32) != 0)
        throw std::invalid_argument("nvf4_quantize_h: invalid shape or pointer");
    nvf4_quantize_h_k<<<unsigned(rows), 256, 0, s>>>(w, rows, k, codes, static_cast<uint8_t *>(aux));
}

void nvfp4_matvec(const uint8_t * w, const uint8_t * sc, float gscale, const __nv_bfloat16 * x, float * y, int rows,
                  int k, int ncols, cudaStream_t s) {
    const dim3 grid((rows + 7) / 8);
    switch (ncols) {
        case 1: nvfp4_matvec_k<1><<<grid, 256, 0, s>>>(w, sc, gscale, x, y, rows, k); break;
        case 2: nvfp4_matvec_k<2><<<grid, 256, 0, s>>>(w, sc, gscale, x, y, rows, k); break;
        case 4: nvfp4_matvec_k<4><<<grid, 256, 0, s>>>(w, sc, gscale, x, y, rows, k); break;
        case 8: nvfp4_matvec_k<8><<<grid, 256, 0, s>>>(w, sc, gscale, x, y, rows, k); break;
        default:
            for (int c0 = 0; c0 < ncols; ++c0)
                nvfp4_matvec_k<1><<<grid, 256, 0, s>>>(w, sc, gscale, x + int64_t(c0) * k, y + int64_t(c0) * rows, rows, k);
    }
}

namespace {
__global__ void __launch_bounds__(64) embed_multi_nvfp4g_k(const uint8_t * __restrict__ w,
                                                           const uint32_t * __restrict__ dtok,
                                                           __nv_bfloat16 * __restrict__ y,
                                                           int k) {
    const int b = int(blockIdx.x);
    const int tok_i = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int nb = k >> 7;
    const uint32_t row = dtok[tok_i];
    const uint8_t * blk = w + (int64_t(row) * nb + b) * 76;
    const float g = *reinterpret_cast<const float *>(blk);
    __nv_fp8_e4m3 s8;
    s8.__x = blk[4 + (tid >> 3)];
    const float sc = float(s8) * g;
    const uint8_t q = blk[12 + tid];
    const float v0 = E2M1[q & 15u] * sc;
    const float v1 = E2M1[q >> 4] * sc;
    *reinterpret_cast<__nv_bfloat162 *>(y + int64_t(tok_i) * k + b * 128 + 2 * tid) =
        __floats2bfloat162_rn(v0, v1);
}
}  // namespace

void embed_multi_nvfp4g(const void * w, const uint32_t * dtok, int n, __nv_bfloat16 * y, int k, cudaStream_t s) {
    if (n <= 0) return;
    if (!w || !dtok || !y || k <= 0 || (k & 127)) {
        throw std::invalid_argument("embed_multi_nvfp4g: invalid shape");
    }
    embed_multi_nvfp4g_k<<<dim3(unsigned(k >> 7), unsigned(n)), 64, 0, s>>>(
        static_cast<const uint8_t *>(w), dtok, y, k);
}
}  // namespace tqllm_cuda
