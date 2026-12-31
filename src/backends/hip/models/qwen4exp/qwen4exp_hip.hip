// Native AMD ROCm/HIP wave32 FlashNext / Qwen4 core kernels (HC, gated RMS, SwiGLU, MoE combine,
// ablation, softmax peak, coupled draft pick) for RDNA3 / RDNA4 (gfx11xx / gfx12xx).
#include "hip_device.cuh"
#include "hip_wmma.cuh"
#include "mxfp8_hip.cuh"

#include "common_kernels.cuh"
#include "gumbel.hpp"
#include "models/qwen/qwen4exp/qwen4exp_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace tqllm_cuda {
namespace {

using tqllm_hip::kWave32Mask;
using tqllm_hip::load_bf16_4;
using tqllm_hip::load_f16_4;
using tqllm_hip::mxfp8_quant_vec4_store;
using tqllm_hip::shfl_xor;
using tqllm_hip::store_bf16_4;
using tqllm_hip::store_f16_4;

constexpr int kNormKept = 16;
constexpr int kPeakWarps = 32;

inline void hc_shape(int hidden, int streams, int tokens) {
    if (hidden <= 0 || streams <= 0 || tokens <= 0 ||
        int64_t(hidden) * streams > std::numeric_limits<int>::max() ||
        int64_t(hidden) * streams * tokens > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("HC: invalid shape");
    }
}

__device__ __forceinline__ float rdf(float v) { return v; }
__device__ __forceinline__ float rdf(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float ldf(float v) { return v; }
__device__ __forceinline__ float ldf(__half v) { return __half2float(v); }

template <class R>
__device__ __forceinline__ R wr(float v);
template <>
__device__ __forceinline__ float wr<float>(float v) { return v; }
template <>
__device__ __forceinline__ __nv_bfloat16 wr<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

template <class T>
__device__ __forceinline__ T img16(float v);
template <>
__device__ __forceinline__ __nv_bfloat16 img16<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
template <>
__device__ __forceinline__ __half img16<__half>(float v) { return __float2half_rn(v); }

__device__ __forceinline__ float hc_scatter(float inj, int c) {
    return __fdiv_rn(2.f, __fadd_rn(1.f, expf(__fdiv_rn(-inj, float(c)))));
}

__device__ __forceinline__ float hc_sq_acc(float sum, float v) { return fmaf(v, v, sum); }

__device__ __forceinline__ float hc_sq_acc4(float sum, const float4 & v) {
    sum = fmaf(v.x, v.x, sum);
    sum = fmaf(v.y, v.y, sum);
    sum = fmaf(v.z, v.z, sum);
    return fmaf(v.w, v.w, sum);
}

__device__ __forceinline__ float hc_rsqrt_mean(float sum, int h, float eps) {
    return rsqrtf(__fadd_rn(__fdiv_rn(sum, float(h)), eps));
}

__device__ __forceinline__ void norm_images(__nv_bfloat16 * outb, __half * outh, int64_t at, float v) {
    if (outb) outb[at] = __float2bfloat16_rn(v);
    if (outh) outh[at] = __float2half_rn(v);
}

template <bool TrailingSync = false>
__device__ __forceinline__ float hc_block_inv_rms(
    float sum, float (&ws)[8], float * rs, int row, int h, float eps, int lane, int warp
) {
    for (int d = 16; d; d >>= 1) sum = __fadd_rn(sum, shfl_xor(kWave32Mask, sum, d));
    if (!lane) ws[warp] = sum;
    __syncthreads();
    if (!warp) {
        float v = lane < 8 ? ws[lane] : 0.f;
        for (int d = 4; d; d >>= 1) v = __fadd_rn(v, shfl_xor(kWave32Mask, v, d));
        if (!lane) {
            ws[0] = hc_rsqrt_mean(v, h, eps);
            rs[row] = ws[0];
        }
    }
    __syncthreads();
    const float inv = ws[0];
    if constexpr (TrailingSync) __syncthreads();
    return inv;
}

template <class T>
constexpr bool ptr_aligned_for_v4(const T * p) noexcept {
    return !p || (reinterpret_cast<uintptr_t>(p) & (sizeof(T) * 4u - 1u)) == 0u;
}

// ---- HC init / norm / combine / low-rank / mix ----

__global__ void init_k(const float * embedding, float * residual, int h, int c, int count) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i < count) residual[i] = embedding[int64_t(i / (c * h)) * h + i % h];
}

__global__ void norm_k(const float * x, const float * gamma, float * out, int h, int c, float eps) {
    const int row = int(blockIdx.x), tid = int(threadIdx.x);
    const float * src = x + int64_t(row) * h;
    float sum = 0.f;
    for (int j = tid; j < h; j += int(blockDim.x)) sum += src[j] * src[j];
    __shared__ float partial[256];
    partial[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(partial[0] / h + eps);
    for (int j = tid; j < h; j += int(blockDim.x)) {
        out[int64_t(row) * h + j] = __fmul_rn(__fmul_rn(src[j], inv), gamma[(row % c) * h + j]);
    }
}

__global__ void norm_bf16_k(const float * x, const float * gamma, float * out, __nv_bfloat16 * outb, __half * outh,
                            int h, int c, float eps) {
    const int row = int(blockIdx.x), tid = int(threadIdx.x), nt = int(blockDim.x);
    const float * src = x + int64_t(row) * h;
    const bool kept = h <= kNormKept * nt;
    float kv[kNormKept], gv[kNormKept];
    float sum = 0.f;
    if (kept) {
#pragma unroll
        for (int k = 0; k < kNormKept; ++k) {
            const int j = tid + nt * k;
            kv[k] = j < h ? src[j] : 0.f;
            gv[k] = j < h ? gamma[(row % c) * h + j] : 0.f;
        }
#pragma unroll
        for (int k = 0; k < kNormKept; ++k) {
            if (tid + nt * k < h) sum += kv[k] * kv[k];
        }
    } else {
        for (int j = tid; j < h; j += nt) sum += src[j] * src[j];
    }
    __shared__ float partial[256];
    partial[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride >= 32; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid < 32) {
        float ws = partial[tid];
        for (int d = 16; d; d >>= 1) ws += shfl_xor(kWave32Mask, ws, d);
        if (!tid) partial[0] = ws;
    }
    __syncthreads();
    const float inv = rsqrtf(partial[0] / h + eps);
    if (kept) {
#pragma unroll
        for (int k = 0; k < kNormKept; ++k) {
            const int j = tid + nt * k;
            if (j < h) {
                const float v = __fmul_rn(__fmul_rn(kv[k], inv), gv[k]);
                out[int64_t(row) * h + j] = v;
                norm_images(outb, outh, int64_t(row) * h + j, v);
            }
        }
        return;
    }
    for (int j = tid; j < h; j += nt) {
        const float v = __fmul_rn(__fmul_rn(src[j], inv), gamma[(row % c) * h + j]);
        out[int64_t(row) * h + j] = v;
        norm_images(outb, outh, int64_t(row) * h + j, v);
    }
}

__global__ void combine_k(const float * residual, const float * block, const float * inject, float * out,
                          int h, int c, int count) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i >= count) return;
    const int token = i / (h * c), stream = (i / h) % c, j = i % h;
    const float scatter = hc_scatter(inject[token * c + stream], c);
    out[i] = __fadd_rn(residual[i], __fmul_rn(block[int64_t(token) * h + j], scatter));
}

__global__ void combine_norm_bf16_k(const float * residual, const float * block, const float * inject,
                                    const float * gamma, float * combined, float * normed, __nv_bfloat16 * normb,
                                    __half * normh, int h, int c, float eps) {
    const int row = int(blockIdx.x), token = row / c, stream = row % c, tid = int(threadIdx.x), nt = int(blockDim.x);
    const float scatter = hc_scatter(inject[token * c + stream], c);
    float kv[kNormKept], gv[kNormKept];
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < kNormKept; ++k) {
        const int j = tid + nt * k;
        kv[k] = j < h ? __fadd_rn(residual[int64_t(row) * h + j], __fmul_rn(block[int64_t(token) * h + j], scatter)) : 0.f;
        gv[k] = j < h ? gamma[stream * h + j] : 0.f;
    }
#pragma unroll
    for (int k = 0; k < kNormKept; ++k) {
        if (tid + nt * k < h) {
            combined[int64_t(row) * h + tid + nt * k] = kv[k];
            sum += kv[k] * kv[k];
        }
    }
    __shared__ float partial[256];
    partial[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride >= 32; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid < 32) {
        float ws = partial[tid];
        for (int d = 16; d; d >>= 1) ws += shfl_xor(kWave32Mask, ws, d);
        if (!tid) partial[0] = ws;
    }
    __syncthreads();
    const float inv = rsqrtf(partial[0] / h + eps);
#pragma unroll
    for (int k = 0; k < kNormKept; ++k) {
        const int j = tid + nt * k;
        if (j < h) {
            const float v = __fmul_rn(__fmul_rn(kv[k], inv), gv[k]);
            normed[int64_t(row) * h + j] = v;
            norm_images(normb, normh, int64_t(row) * h + j, v);
        }
    }
}

template <class T, bool Mxfp8 = false>
__device__ __forceinline__ void store_norm4(
    const float4 & v, const float4 & g, float inv, T * ob, __nv_bfloat16 * ob2, int b,
    uint8_t * out8, uint8_t * mx_sx, int token, int stream, int h, int c, int lane8, int j
) {
    const float a0 = __fmul_rn(__fmul_rn(v.x, inv), g.x);
    const float a1 = __fmul_rn(__fmul_rn(v.y, inv), g.y);
    const float a2 = __fmul_rn(__fmul_rn(v.z, inv), g.z);
    const float a3 = __fmul_rn(__fmul_rn(v.w, inv), g.w);
    if (ob) {
        if constexpr (std::is_same_v<T, __half>) store_f16_4(ob + b, a0, a1, a2, a3);
        else store_bf16_4(ob + b, a0, a1, a2, a3);
    }
    if (ob2) store_bf16_4(ob2 + b, a0, a1, a2, a3);
    if constexpr (Mxfp8) {
        if (out8) {
            const int width = c * h;
            const int kb = stream * (h >> 5) + (j >> 3);
            const float h0 = __half2float(__float2half_rn(a0));
            const float h1 = __half2float(__float2half_rn(a1));
            const float h2 = __half2float(__float2half_rn(a2));
            const float h3 = __half2float(__float2half_rn(a3));
            mxfp8_quant_vec4_store(h0, h1, h2, h3, token, kb, width, lane8, out8, mx_sx);
        }
    }
}

template <class T, class R = float, bool Mxfp8 = false, int MAX4 = 4>
__global__ void __launch_bounds__(256) norm_rs_k(
    const R * __restrict__ x, const float * __restrict__ gamma, float * __restrict__ rs,
    T * __restrict__ outb, int h, int c, float eps, __nv_bfloat16 * __restrict__ outb2 = nullptr,
    uint8_t * __restrict__ out8 = nullptr, uint8_t * __restrict__ mx_sx = nullptr
) {
    const int row = int(blockIdx.x), tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5, n4 = h >> 2;
    const int token = row / c, stream = row % c;
    const R * src = x + int64_t(row) * h;
    const float * gm = gamma + stream * h;
    float sum = 0.f;
    float4 kv4[MAX4];
    const bool v4 = (h & 3) == 0 && h <= MAX4 * 1024 &&
                    ptr_aligned_for_v4(src) && ptr_aligned_for_v4(gm) &&
                    ptr_aligned_for_v4(outb) && ptr_aligned_for_v4(outb2);
    if (v4) {
#pragma unroll
        for (int k = 0; k < MAX4; ++k) {
            const int j = tid + 256 * k;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (j < n4) {
                if constexpr (std::is_same_v<R, float>) v = reinterpret_cast<const float4 *>(src)[j];
                else v = load_bf16_4(src + (j << 2));
            }
            kv4[k] = v;
            sum = hc_sq_acc4(sum, v);
        }
    } else {
        for (int j = tid; j < h; j += 256) sum = hc_sq_acc(sum, rdf(src[j]));
    }
    __shared__ float ws[8];
    const float inv = hc_block_inv_rms<false>(sum, ws, rs, row, h, eps, lane, warp);
    if (v4) {
        const float4 * g4 = reinterpret_cast<const float4 *>(gm);
        T * ob = outb ? outb + int64_t(row) * h : nullptr;
        __nv_bfloat16 * ob2 = outb2 ? outb2 + int64_t(row) * h : nullptr;
        const int lane8 = lane & 7;
#pragma unroll
        for (int k = 0; k < MAX4; ++k) {
            const int j = tid + 256 * k;
            if (j < n4) store_norm4<T, Mxfp8>(kv4[k], g4[j], inv, ob, ob2, j << 2, out8, mx_sx, token, stream, h, c, lane8, j);
        }
        return;
    }
    for (int j = tid; j < h; j += 256) {
        const float v = __fmul_rn(__fmul_rn(rdf(src[j]), inv), gm[j]);
        if (outb) outb[int64_t(row) * h + j] = img16<T>(v);
        if (outb2) outb2[int64_t(row) * h + j] = __float2bfloat16_rn(v);
    }
}

template <class T, class RI = float, class RO = float, bool Mxfp8 = false, int MAX4 = 4>
__global__ void __launch_bounds__(256) combine_norm_rs_k(
    const RI * residual, const float * __restrict__ block, const float * __restrict__ inject,
    RO * out, const float * __restrict__ gamma, float * __restrict__ rs, T * __restrict__ outb,
    int h, int c, float eps, __nv_bfloat16 * __restrict__ outb2 = nullptr,
    uint8_t * __restrict__ out8 = nullptr, uint8_t * __restrict__ mx_sx = nullptr
) {
    const int row = int(blockIdx.x), tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int token = row / c, stream = row % c, n4 = h >> 2;
    const float scatter = hc_scatter(inject[token * c + stream], c);
    const RI * res = residual + int64_t(row) * h;
    const float * blk = block + int64_t(token) * h;
    RO * dst = out + int64_t(row) * h;
    const float * gm = gamma + stream * h;
    float sum = 0.f;
    float4 kv4[MAX4];
    const bool v4 = (h & 3) == 0 && h <= MAX4 * 1024 &&
                    ptr_aligned_for_v4(res) && ptr_aligned_for_v4(blk) && ptr_aligned_for_v4(dst) &&
                    ptr_aligned_for_v4(gm) && ptr_aligned_for_v4(outb) && ptr_aligned_for_v4(outb2);
    if (v4) {
        const float4 * b4 = reinterpret_cast<const float4 *>(blk);
#pragma unroll
        for (int k = 0; k < MAX4; ++k) {
            const int j = tid + 256 * k;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (j < n4) {
                float4 rv;
                if constexpr (std::is_same_v<RI, float>) rv = reinterpret_cast<const float4 *>(res)[j];
                else rv = load_bf16_4(res + (j << 2));
                const float4 bv = b4[j];
                v = make_float4(rdf(wr<RO>(__fadd_rn(rv.x, __fmul_rn(bv.x, scatter)))),
                                rdf(wr<RO>(__fadd_rn(rv.y, __fmul_rn(bv.y, scatter)))),
                                rdf(wr<RO>(__fadd_rn(rv.z, __fmul_rn(bv.z, scatter)))),
                                rdf(wr<RO>(__fadd_rn(rv.w, __fmul_rn(bv.w, scatter)))));
                if constexpr (std::is_same_v<RO, float>) reinterpret_cast<float4 *>(dst)[j] = v;
                else store_bf16_4(dst + (j << 2), v.x, v.y, v.z, v.w);
            }
            kv4[k] = v;
            sum = hc_sq_acc4(sum, v);
        }
    } else {
        for (int j = tid; j < h; j += 256) {
            const float v = rdf(wr<RO>(__fadd_rn(rdf(res[j]), __fmul_rn(blk[j], scatter))));
            dst[j] = wr<RO>(v);
            sum = hc_sq_acc(sum, v);
        }
    }
    __shared__ float ws[8];
    const float inv = hc_block_inv_rms<false>(sum, ws, rs, row, h, eps, lane, warp);
    if (v4) {
        const float4 * g4 = reinterpret_cast<const float4 *>(gm);
        T * ob = outb ? outb + int64_t(row) * h : nullptr;
        __nv_bfloat16 * ob2 = outb2 ? outb2 + int64_t(row) * h : nullptr;
        const int lane8 = lane & 7;
#pragma unroll
        for (int k = 0; k < MAX4; ++k) {
            const int j = tid + 256 * k;
            if (j < n4) store_norm4<T, Mxfp8>(kv4[k], g4[j], inv, ob, ob2, j << 2, out8, mx_sx, token, stream, h, c, lane8, j);
        }
        return;
    }
    for (int j = tid; j < h; j += 256) {
        const float v = __fmul_rn(__fmul_rn(rdf(dst[j]), inv), gm[j]);
        if (outb) outb[int64_t(row) * h + j] = img16<T>(v);
        if (outb2) outb2[int64_t(row) * h + j] = __float2bfloat16_rn(v);
    }
}

template <class T, class RI = float, class RO = float, bool Mxfp8 = false, int NK = 4>
__global__ void __launch_bounds__(256) combine_norm_rs4_k(
    const RI * residual, const float * __restrict__ block, const float * __restrict__ inject,
    RO * out, const float * __restrict__ gamma, float * __restrict__ rs, T * __restrict__ outb,
    int h, float eps, __nv_bfloat16 * __restrict__ outb2 = nullptr,
    uint8_t * __restrict__ out8 = nullptr, uint8_t * __restrict__ mx_sx = nullptr
) {
    const int token = int(blockIdx.x), tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int n4 = h >> 2, lane8 = lane & 7;
    const float4 * b4 = reinterpret_cast<const float4 *>(block + int64_t(token) * h);
    float4 bv[NK];
#pragma unroll
    for (int k = 0; k < NK; ++k) {
        const int j = tid + 256 * k;
        bv[k] = j < n4 ? b4[j] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __shared__ float ws[8];
#pragma unroll
    for (int stream = 0; stream < 4; ++stream) {
        const int row = token * 4 + stream;
        const float scatter = hc_scatter(inject[row], 4);
        const RI * res = residual + int64_t(row) * h;
        RO * dst = out + int64_t(row) * h;
        const float * gm = gamma + stream * h;
        float sum = 0.f;
        float4 kv4[NK];
#pragma unroll
        for (int k = 0; k < NK; ++k) {
            const int j = tid + 256 * k;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (j < n4) {
                float4 rv;
                if constexpr (std::is_same_v<RI, float>) rv = reinterpret_cast<const float4 *>(res)[j];
                else rv = load_bf16_4(res + (j << 2));
                v = make_float4(rdf(wr<RO>(__fadd_rn(rv.x, __fmul_rn(bv[k].x, scatter)))),
                                rdf(wr<RO>(__fadd_rn(rv.y, __fmul_rn(bv[k].y, scatter)))),
                                rdf(wr<RO>(__fadd_rn(rv.z, __fmul_rn(bv[k].z, scatter)))),
                                rdf(wr<RO>(__fadd_rn(rv.w, __fmul_rn(bv[k].w, scatter)))));
                if constexpr (std::is_same_v<RO, float>) reinterpret_cast<float4 *>(dst)[j] = v;
                else store_bf16_4(dst + (j << 2), v.x, v.y, v.z, v.w);
            }
            kv4[k] = v;
            sum = hc_sq_acc4(sum, v);
        }
        const float inv = hc_block_inv_rms<true>(sum, ws, rs, row, h, eps, lane, warp);
        const float4 * g4 = reinterpret_cast<const float4 *>(gm);
        T * ob = outb ? outb + int64_t(row) * h : nullptr;
        __nv_bfloat16 * ob2 = outb2 ? outb2 + int64_t(row) * h : nullptr;
#pragma unroll
        for (int k = 0; k < NK; ++k) {
            const int j = tid + 256 * k;
            if (j < n4) store_norm4<T, Mxfp8>(kv4[k], g4[j], inv, ob, ob2, j << 2, out8, mx_sx, token, stream, h, 4, lane8, j);
        }
    }
}

__global__ void low_bf16_k(float * x, __nv_bfloat16 * xb, int count, int c) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i < count) {
        const float v = x[i] / c;
        const float y = v / (1.f + expf(-v));
        x[i] = y;
        xb[i] = __float2bfloat16_rn(y);
    }
}

__global__ void low_split_h_k(const float * y, int ld, int low, int streams, __half * lowh, float * inject,
                              int count, int c) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i >= count) return;
    const int t = i / ld, j = i % ld;
    const float v = y[i];
    if (j < low) {
        const float x = v / c;
        lowh[int64_t(t) * low + j] = __float2half_rn(x / (1.f + expf(-x)));
    } else if (j < low + streams) {
        inject[int64_t(t) * streams + j - low] = v;
    }
}

__global__ void low_k(float * x, int count, int c) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i < count) {
        const float v = x[i] / c;
        x[i] = v / (1.f + expf(-v));
    }
}

__global__ void mix_k(const float * norm, const float * logits, float * out, __half * outh, int h, int c, int count) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i >= count) return;
    const int token = i / h, j = i % h;
    float sum = 0.f;
    for (int stream = 0; stream < c; ++stream) {
        const int64_t at = (int64_t(token) * c + stream) * h + j;
        const float gate = 1.f / (1.f + expf(-logits[at]));
        sum = __fadd_rn(sum, __fmul_rn(norm[at], gate));
    }
    const float v = sum / c;
    out[i] = v;
    if (outh) outh[i] = __float2half_rn(v);
}

__global__ void mix_rs_k(const float * x, const float * rs, const float * gamma, const float * logits, float * out,
                         int h, int c, int count, __half * outh) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i >= count) return;
    const int token = i / h, j = i % h;
    float sum = 0.f;
    for (int stream = 0; stream < c; ++stream) {
        const int64_t at = (int64_t(token) * c + stream) * h + j;
        const float normed = __fmul_rn(__fmul_rn(x[at], rs[token * c + stream]), gamma[stream * h + j]);
        const float gate = 1.f / (1.f + expf(-logits[at]));
        sum = __fadd_rn(sum, __fmul_rn(normed, gate));
    }
    const float v = sum / c;
    out[i] = v;
    if (outh) outh[i] = __float2half_rn(v);
}

template <class R>
__global__ void mix_rs_h_k(const R * x, const float * rs, const float * gamma, const __half * logits, float * out,
                           int h, int c, int count, __half * outh, __nv_bfloat16 * outb) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i >= count) return;
    const int token = i / h, j = i % h;
    float sum = 0.f;
    for (int stream = 0; stream < c; ++stream) {
        const int64_t at = (int64_t(token) * c + stream) * h + j;
        const float normed = __fmul_rn(__fmul_rn(rdf(x[at]), rs[token * c + stream]), gamma[stream * h + j]);
        const float gate = 1.f / (1.f + expf(-__half2float(logits[at])));
        sum = __fadd_rn(sum, __fmul_rn(normed, gate));
    }
    const float v = sum / c;
    if (out) out[i] = v;
    if (outh) outh[i] = __float2half_rn(v);
    if (outb) outb[i] = __float2bfloat16_rn(v);
}

template <class R>
__global__ void mix_rs_h_v4_k(const R * __restrict__ x, const float * __restrict__ rs, const float * __restrict__ gamma,
                              const __half * __restrict__ logits, float * __restrict__ out, int h, int c, int count4,
                              __half * __restrict__ outh, __nv_bfloat16 * __restrict__ outb) {
    const int i4 = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i4 >= count4) return;
    const int n4 = h >> 2, token = i4 / n4, j = (i4 % n4) << 2;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    for (int stream = 0; stream < c; ++stream) {
        const int64_t at = (int64_t(token) * c + stream) * h + j;
        const float rsv = rs[token * c + stream];
        const float4 gm = *reinterpret_cast<const float4 *>(gamma + stream * h + j);
        const float4 lg = load_f16_4(logits + at);
        float4 xv;
        if constexpr (std::is_same_v<R, float>) xv = *reinterpret_cast<const float4 *>(x + at);
        else xv = load_bf16_4(x + at);
        s0 = __fadd_rn(s0, __fmul_rn(__fmul_rn(__fmul_rn(xv.x, rsv), gm.x), 1.f / (1.f + expf(-lg.x))));
        s1 = __fadd_rn(s1, __fmul_rn(__fmul_rn(__fmul_rn(xv.y, rsv), gm.y), 1.f / (1.f + expf(-lg.y))));
        s2 = __fadd_rn(s2, __fmul_rn(__fmul_rn(__fmul_rn(xv.z, rsv), gm.z), 1.f / (1.f + expf(-lg.z))));
        s3 = __fadd_rn(s3, __fmul_rn(__fmul_rn(__fmul_rn(xv.w, rsv), gm.w), 1.f / (1.f + expf(-lg.w))));
    }
    const float v0 = s0 / c, v1 = s1 / c, v2 = s2 / c, v3 = s3 / c;
    const int64_t o4 = int64_t(i4) << 2;
    if (out) *reinterpret_cast<float4 *>(out + o4) = make_float4(v0, v1, v2, v3);
    if (outh) store_f16_4(outh + o4, v0, v1, v2, v3);
    if (outb) store_bf16_4(outb + o4, v0, v1, v2, v3);
}

// Native wave32 FP16 WMMA fused up-projection + HC mix (zero sLogit LDS round-trip, 34 KiB static LDS).
__global__ void __launch_bounds__(256) hc_up_mix_rs_h_wmma_k(
    const __half * __restrict__ up_w, const __half * __restrict__ lowh,
    const __nv_bfloat16 * __restrict__ residual, const float * __restrict__ rs,
    const float * __restrict__ gamma, int h, int c, int lr, int n,
    __half * __restrict__ outh, __nv_bfloat16 * __restrict__ outb
) {
    namespace wmma = tqllm_hip::wmma;
    constexpr int NT = 32, NH = 64, LX = 264, LW = 136;
    alignas(16) __shared__ uint16_t sX[NT][LX];
    alignas(16) __shared__ uint16_t sW[NH][LW];
    const int tid = int(threadIdx.x);
    const uint32_t warp = uint32_t(tid) >> 5;
    const uint32_t lane = uint32_t(tid) & 31u;
    const int wt = int(warp >> 2);
    const int wh = int(warp & 3u);
    const int r_lane = wmma::out_b_idx(lane);
    const int t0 = int(blockIdx.y) * NT;
    const int c0 = int(blockIdx.x) * NH;
    const int n_x8 = lr >> 3;
    for (int i = tid; i < NT * n_x8; i += 256) {
        const int dt = i / n_x8, k8 = (i % n_x8) << 3;
        *reinterpret_cast<uint4 *>(&sX[dt][k8]) = (t0 + dt < n)
            ? *reinterpret_cast<const uint4 *>(lowh + int64_t(t0 + dt) * lr + k8)
            : make_uint4(0u, 0u, 0u, 0u);
    }

    const int col = c0 + wh * 16 + r_lane;
    float acc[wmma::kAccRegs] = {};

    for (int stream = 0; stream < c; ++stream) {
        wmma::F32Acc lacc = wmma::zero_f32();
        for (int k0 = 0; k0 < lr; k0 += 128) {
            const int valid_k = min(128, lr - k0), vk8 = valid_k >> 3;
            __syncthreads();
            for (int i = tid; i < NH * vk8; i += 256) {
                const int r = i / vk8, k8 = (i % vk8) << 3;
                *reinterpret_cast<uint4 *>(&sW[r][k8]) =
                    *reinterpret_cast<const uint4 *>(up_w + int64_t(stream * h + c0 + r) * lr + k0 + k8);
            }
            __syncthreads();
            for (int kk = 0; kk < valid_k; kk += 16) {
                const wmma::F16Frag fa = wmma::load_f16_frag_row(&sX[wt * 16 + r_lane][k0 + kk], lane);
                const wmma::F16Frag fb = wmma::load_f16_frag_row(&sW[wh * 16 + r_lane][kk], lane);
                lacc = wmma::mma_f16(fa, fb, lacc);
            }
        }
        const float gm = gamma[stream * h + col];
#pragma unroll
        for (int i = 0; i < wmma::kAccRegs; ++i) {
            const int tr = t0 + wt * 16 + wmma::out_a_idx(lane, i);
            if (tr < n) {
                const int64_t at = (int64_t(tr) * c + stream) * h + col;
                const float xv = __bfloat162float(residual[at]);
                const float rsv = rs[tr * c + stream];
                const float gate = 1.f / (1.f + expf(-lacc[i]));
                acc[i] = __fadd_rn(acc[i], __fmul_rn(__fmul_rn(__fmul_rn(xv, rsv), gm), gate));
            }
        }
    }

    const float inv_c = 1.f / float(c);
#pragma unroll
    for (int i = 0; i < wmma::kAccRegs; ++i) {
        const int tr = t0 + wt * 16 + wmma::out_a_idx(lane, i);
        if (tr < n) {
            const float v = acc[i] * inv_c;
            const int64_t dst = int64_t(tr) * h + col;
            if (outh) outh[dst] = __float2half_rn(v);
            if (outb) outb[dst] = __float2bfloat16_rn(v);
        }
    }
}

template <typename T>
__global__ void hc_mean_bf16_k(const T * x, int n, int c, int h, __nv_bfloat16 * y, int64_t ys) {
    const int64_t i = int64_t(blockIdx.x) * int64_t(blockDim.x) + int64_t(threadIdx.x);
    if (i >= int64_t(n) * h) return;
    const int64_t t = i / h, d = i % h;
    float s = 0.f;
    for (int k = 0; k < c; ++k) s += rdf(x[(t * c + k) * h + d]);
    y[t * ys + d] = __float2bfloat16_rn(s / float(c));
}

__global__ void h_to_f32_k(const __half * x, float * y, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * int64_t(blockDim.x) + int64_t(threadIdx.x);
    if (i < n) y[i] = __half2float(x[i]);
}

__global__ void h_to_f32_v8_k(const __half * __restrict__ x, float * __restrict__ y, int64_t n8) {
    const int64_t i = int64_t(blockIdx.x) * int64_t(blockDim.x) + int64_t(threadIdx.x);
    if (i >= n8) return;
    const __half * xp = x + i * 8;
    reinterpret_cast<float4 *>(y)[2 * i + 0] = load_f16_4(xp + 0);
    reinterpret_cast<float4 *>(y)[2 * i + 1] = load_f16_4(xp + 4);
}

// ---- Gated RMS / Attention gate / SwiGLU / MoE combine / Ablate / Softmax peak / Coupled pick ----

__global__ void __launch_bounds__(32) fn_gated_rms_k(
    const float * x, const float * __restrict__ gate, const float * __restrict__ weight,
    float * out, int dim, float eps, __half * __restrict__ outh = nullptr
) {
    const int row = int(blockIdx.x), lane = int(threadIdx.x);
    const int64_t base = int64_t(row) * dim;
    if (dim == 128) {
        float vx[4];
        float squared = 0.f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float xv = x[base + p * 32 + lane];
            vx[p] = xv;
            squared += xv * xv;
        }
        for (int delta = 16; delta; delta >>= 1) squared += shfl_xor(kWave32Mask, squared, delta);
        const float inv = rsqrtf(squared / 128.f + eps);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int i = p * 32 + lane;
            const int64_t at = base + i;
            const float v = __fmul_rn(__fmul_rn(__fmul_rn(vx[p], inv), weight[i]), 1.f / (1.f + expf(-gate[at])));
            out[at] = v;
            if (outh) outh[at] = __float2half_rn(v);
        }
        return;
    }
    float squared = 0.f;
    for (int i = lane; i < dim; i += 32) squared += x[base + i] * x[base + i];
    for (int delta = 16; delta; delta >>= 1) squared += shfl_xor(kWave32Mask, squared, delta);
    const float inv = rsqrtf(squared / dim + eps);
    for (int i = lane; i < dim; i += 32) {
        const int64_t at = base + i;
        const float v = __fmul_rn(__fmul_rn(__fmul_rn(x[at], inv), weight[i]), 1.f / (1.f + expf(-gate[at])));
        out[at] = v;
        if (outh) outh[at] = __float2half_rn(v);
    }
}

template <class G, class OutT>
__global__ void fn_gated_rms8_k(const float * x, const G * gate, const float * weight, OutT * out,
                                int rows, int dim, float eps) {
    const int row = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5), lane = int(threadIdx.x) & 31;
    if (row >= rows) return;
    float squared = 0.f;
    for (int i = lane; i < dim; i += 32) squared += x[int64_t(row) * dim + i] * x[int64_t(row) * dim + i];
    for (int delta = 16; delta; delta >>= 1) squared += shfl_xor(kWave32Mask, squared, delta);
    const float inv = rsqrtf(squared / dim + eps);
    for (int i = lane; i < dim; i += 32) {
        const int64_t at = int64_t(row) * dim + i;
        const float v = __fmul_rn(__fmul_rn(__fmul_rn(x[at], inv), weight[i]), 1.f / (1.f + expf(-ldf(gate[at]))));
        if constexpr (std::is_same_v<OutT, __half>) out[at] = __float2half_rn(v);
        else out[at] = v;
    }
}

template <class G>
__global__ void fn_gated_rms8_mxfp8_k(const float * __restrict__ x, const G * __restrict__ gate,
                                      const float * __restrict__ weight, int heads, int dim, int n, float eps,
                                      uint8_t * __restrict__ x8, uint8_t * __restrict__ mx_sx) {
    const int row = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5), lane = int(threadIdx.x) & 31;
    if (row >= heads * n) return;
    const int r = row / heads, head = row % heads, cols = heads * dim;
    const int kb = head * (dim >> 5) + (lane >> 3), lane8 = lane & 7;
    const int64_t row_off = int64_t(row) * dim;
    const float4 xv = *reinterpret_cast<const float4 *>(x + row_off + lane * 4);
    float squared = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    for (int delta = 16; delta; delta >>= 1) squared += shfl_xor(kWave32Mask, squared, delta);
    const float inv = rsqrtf(squared / dim + eps);
    const float4 wv = *reinterpret_cast<const float4 *>(weight + lane * 4);
    float4 gv;
    if constexpr (sizeof(G) == 4) gv = *reinterpret_cast<const float4 *>(gate + row_off + lane * 4);
    else gv = load_f16_4(gate + row_off + lane * 4);
    const float v0 = __half2float(__float2half_rn(__fmul_rn(__fmul_rn(__fmul_rn(xv.x, inv), wv.x), 1.f / (1.f + expf(-gv.x)))));
    const float v1 = __half2float(__float2half_rn(__fmul_rn(__fmul_rn(__fmul_rn(xv.y, inv), wv.y), 1.f / (1.f + expf(-gv.y)))));
    const float v2 = __half2float(__float2half_rn(__fmul_rn(__fmul_rn(__fmul_rn(xv.z, inv), wv.z), 1.f / (1.f + expf(-gv.z)))));
    const float v3 = __half2float(__float2half_rn(__fmul_rn(__fmul_rn(__fmul_rn(xv.w, inv), wv.w), 1.f / (1.f + expf(-gv.w)))));
    mxfp8_quant_vec4_store(v0, v1, v2, v3, r, kb, cols, lane8, x8, mx_sx);
}

__global__ void fn_attention_gate_k(float * out, const float * qg, int dim, int count, __half * outh = nullptr) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i >= count) return;
    const float v = out[i] * (1.f / (1.f + expf(-qg[(int64_t(i) / dim) * 2 * dim + dim + i % dim])));
    out[i] = v;
    if (outh) outh[i] = __float2half_rn(v);
}

__global__ void fn_attention_gate_h_k(const float * in, const float * qg, __half * out, int dim, int count) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i < count) out[i] = __float2half_rn(in[i] * (1.f / (1.f + expf(-qg[(int64_t(i) / dim) * 2 * dim + dim + i % dim]))));
}

__global__ void fn_attention_gate_mxfp8_k(const float * __restrict__ in, const float * __restrict__ qg,
                                          int heads, int dim, int n, uint8_t * __restrict__ x8,
                                          uint8_t * __restrict__ mx_sx) {
    const int cols = heads * dim, warps_per_tok = cols >> 7;
    const int warp_id = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5), lane = int(threadIdx.x) & 31;
    const int r = warp_id / warps_per_tok, c128 = warp_id % warps_per_tok;
    if (r >= n) return;
    const int kb = c128 * 4 + (lane >> 3), lane8 = lane & 7;
    const int col_base = c128 * 128 + lane * 4;
    const int head = col_base / dim, d_in = col_base % dim;
    const float4 iv = *reinterpret_cast<const float4 *>(in + int64_t(r) * cols + col_base);
    const float4 gv = *reinterpret_cast<const float4 *>(qg + (int64_t(r) * heads + head) * (2 * dim) + dim + d_in);
    const float v0 = __half2float(__float2half_rn(iv.x * (1.f / (1.f + expf(-gv.x)))));
    const float v1 = __half2float(__float2half_rn(iv.y * (1.f / (1.f + expf(-gv.y)))));
    const float v2 = __half2float(__float2half_rn(iv.z * (1.f / (1.f + expf(-gv.z)))));
    const float v3 = __half2float(__float2half_rn(iv.w * (1.f / (1.f + expf(-gv.w)))));
    mxfp8_quant_vec4_store(v0, v1, v2, v3, r, kb, cols, lane8, x8, mx_sx);
}

__global__ void fn_swiglu_bf16_h_k(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __half * o, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * int64_t(blockDim.x) + int64_t(threadIdx.x);
    if (i >= n) return;
    const float a = __bfloat162float(g[i]);
    o[i] = __float2half_rn(a / (1.f + expf(-a)) * __bfloat162float(u[i]));
}

template <bool Grouped>
__global__ void fn_swiglu_bf16_h_groups_k(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __half * o,
                                          const int * counts, const int * groups, int capacity, int ff) {
    if constexpr (!Grouped) {
        if (groups[blockIdx.x] < 0) return;
    }
    const int slot = int(blockIdx.y), n = Grouped ? min(counts[slot], capacity) : capacity;
    for (int col = int(blockIdx.x); col < n; col += int(gridDim.x)) {
        const int64_t base = int64_t(Grouped ? groups[int64_t(slot) * capacity + col] : col) * ff;
        for (int j = int(threadIdx.x); j < ff; j += int(blockDim.x)) {
            const int64_t i = base + j;
            const float a = __bfloat162float(g[i]);
            o[i] = __float2half_rn(__fmul_rn(__fdiv_rn(a, __fadd_rn(1.f, expf(-a))), __bfloat162float(u[i])));
        }
    }
}

__global__ void fn_swiglu_f32_k(const float * g, const float * u, float * o, int64_t n, __half * oh = nullptr) {
    const int64_t i = int64_t(blockIdx.x) * int64_t(blockDim.x) + int64_t(threadIdx.x);
    if (i >= n) return;
    const float a = g[i], v = a / (1.f + expf(-a)) * u[i];
    o[i] = v;
    if (oh) oh[i] = __float2half_rn(v);
}

__global__ void fn_moe_combine_k(const __nv_bfloat16 * r, const float * w, const float * sh, const float * sw,
                                 float * o, int h, int k, int n) {
    const int64_t i = int64_t(blockIdx.x) * int64_t(blockDim.x) + int64_t(threadIdx.x);
    if (i >= int64_t(n) * h) return;
    const int t = int(i / h), j = int(i % h);
    float v = 0.f;
    for (int e = 0; e < k; ++e) v += w[t * k + e] * __bfloat162float(r[(int64_t(t) * k + e) * h + j]);
    o[i] = v + sw[t] * sh[i];
}

template <class R>
__global__ void fn_moe_hc_combine_k(const __nv_bfloat16 * r, const float * w, const float * sh, const float * sw,
                                    const float * inject, R * wide, int h, int k, int c, int n,
                                    const float * ar, const float * coef) {
    const int64_t i = int64_t(blockIdx.x) * int64_t(blockDim.x) + int64_t(threadIdx.x);
    if (i >= int64_t(n) * h) return;
    const int t = int(i / h), j = int(i % h);
    float v = 0.f;
    for (int e = 0; e < k; ++e) v += w[t * k + e] * __bfloat162float(r[(int64_t(t) * k + e) * h + j]);
    float fo = v + sw[t] * sh[i];
    if (ar) fo = __fsub_rn(fo, __fmul_rn(coef[t], ar[j]));
    for (int stream = 0; stream < c; ++stream) {
        const float scatter = hc_scatter(inject[t * c + stream], c);
        const int64_t at = (int64_t(t) * c + stream) * h + j;
        wide[at] = wr<R>(__fadd_rn(rdf(wide[at]), __fmul_rn(fo, scatter)));
    }
}

template <class R>
__global__ void fn_moe_hc_combine_v4_k(const __nv_bfloat16 * __restrict__ r, const float * __restrict__ w,
                                       const float * __restrict__ sh, const float * __restrict__ sw,
                                       const float * __restrict__ inject, R * __restrict__ wide,
                                       int h, int k, int c, int n) {
    const int n4 = h >> 2;
    const int64_t i4 = int64_t(blockIdx.x) * int64_t(blockDim.x) + int64_t(threadIdx.x);
    if (i4 >= int64_t(n) * n4) return;
    const int t = int(i4 / n4), j = int(i4 % n4) << 2;
    float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
    for (int e = 0; e < k; ++e) {
        const float we = w[t * k + e];
        const float4 rf = load_bf16_4(r + (int64_t(t) * k + e) * h + j);
        v0 += we * rf.x;
        v1 += we * rf.y;
        v2 += we * rf.z;
        v3 += we * rf.w;
    }
    const float swt = sw[t];
    const float4 sh4 = *reinterpret_cast<const float4 *>(sh + int64_t(t) * h + j);
    const float fo0 = v0 + swt * sh4.x, fo1 = v1 + swt * sh4.y, fo2 = v2 + swt * sh4.z, fo3 = v3 + swt * sh4.w;
    for (int stream = 0; stream < c; ++stream) {
        const float sc = hc_scatter(inject[t * c + stream], c);
        const int64_t at = (int64_t(t) * c + stream) * h + j;
        if constexpr (std::is_same_v<R, float>) {
            float4 w4 = *reinterpret_cast<const float4 *>(wide + at);
            w4.x = __fadd_rn(w4.x, __fmul_rn(fo0, sc));
            w4.y = __fadd_rn(w4.y, __fmul_rn(fo1, sc));
            w4.z = __fadd_rn(w4.z, __fmul_rn(fo2, sc));
            w4.w = __fadd_rn(w4.w, __fmul_rn(fo3, sc));
            *reinterpret_cast<float4 *>(wide + at) = w4;
        } else {
            const float4 w4 = load_bf16_4(wide + at);
            store_bf16_4(wide + at,
                         __fadd_rn(w4.x, __fmul_rn(fo0, sc)),
                         __fadd_rn(w4.y, __fmul_rn(fo1, sc)),
                         __fadd_rn(w4.z, __fmul_rn(fo2, sc)),
                         __fadd_rn(w4.w, __fmul_rn(fo3, sc)));
        }
    }
}

template <int K_FIX = 0, int C_FIX = 0>
__global__ void __launch_bounds__(K_FIX && C_FIX ? 64 : 256) fn_moe_hc_combine_to_k(
    const __nv_bfloat16 * __restrict__ r, const float * __restrict__ w,
    const float * __restrict__ sh, const float * __restrict__ sw,
    const float * __restrict__ inject, const float * __restrict__ residual,
    float * __restrict__ out, int h, int k, int c, int n
) {
    const int64_t i = int64_t(blockIdx.x) * int64_t(blockDim.x) + int64_t(threadIdx.x);
    if (i >= int64_t(n) * h) return;
    const int kk = K_FIX ? K_FIX : k, cc = C_FIX ? C_FIX : c;
    const int t = int(i / h), j = int(i % h);
    float v = 0.f;
    if constexpr (K_FIX > 0) {
#pragma unroll
        for (int e = 0; e < K_FIX; ++e) v += w[t * K_FIX + e] * __bfloat162float(r[(int64_t(t) * K_FIX + e) * h + j]);
    } else {
        for (int e = 0; e < kk; ++e) v += w[t * kk + e] * __bfloat162float(r[(int64_t(t) * kk + e) * h + j]);
    }
    const float fo = v + sw[t] * sh[i];
    if constexpr (C_FIX > 0) {
        float sc_arr[C_FIX];
#pragma unroll
        for (int stream = 0; stream < C_FIX; ++stream) sc_arr[stream] = hc_scatter(inject[t * C_FIX + stream], C_FIX);
#pragma unroll
        for (int stream = 0; stream < C_FIX; ++stream) {
            const int64_t at = (int64_t(t) * C_FIX + stream) * h + j;
            out[at] = __fadd_rn(residual[at], __fmul_rn(fo, sc_arr[stream]));
        }
    } else {
        for (int stream = 0; stream < cc; ++stream) {
            const float scatter = hc_scatter(inject[t * cc + stream], cc);
            const int64_t at = (int64_t(t) * cc + stream) * h + j;
            out[at] = __fadd_rn(residual[at], __fmul_rn(fo, scatter));
        }
    }
}

template <class R>
__global__ void fn_ablate_rows_k(R * x, const float * dir, float weight, int h, int ndirs) {
    R * row = x + int64_t(blockIdx.x) * h;
    float sum[4] = {0.f, 0.f, 0.f, 0.f};
    for (int j = int(threadIdx.x); j < h; j += int(blockDim.x)) {
        const float v = rdf(row[j]);
        for (int k = 0; k < ndirs; ++k) sum[k] += v * dir[int64_t(k) * h + j];
    }
    __shared__ float part[4][256];
    __shared__ float coef[4];
    for (int k = 0; k < ndirs; ++k) part[k][threadIdx.x] = sum[k];
    __syncthreads();
    for (int o = int(blockDim.x) / 2; o > 0; o >>= 1) {
        if (int(threadIdx.x) < o) {
            for (int k = 0; k < ndirs; ++k) part[k][threadIdx.x] += part[k][threadIdx.x + o];
        }
        __syncthreads();
    }
    if (int(threadIdx.x) < ndirs) coef[threadIdx.x] = weight * part[threadIdx.x][0];
    __syncthreads();
    for (int j = int(threadIdx.x); j < h; j += int(blockDim.x)) {
        float v = rdf(row[j]);
        for (int k = 0; k < ndirs; ++k) v = __fsub_rn(v, __fmul_rn(coef[k], dir[int64_t(k) * h + j]));
        row[j] = wr<R>(v);
    }
}

__global__ void fn_ablate_moe_coef_k(const __nv_bfloat16 * r, const float * w, const float * sh, const float * sw,
                                     const float * dir, float weight, float * coef, int h, int k) {
    const int t = int(blockIdx.x);
    float sum = 0.f;
    for (int j = int(threadIdx.x); j < h; j += int(blockDim.x)) {
        float v = 0.f;
        for (int e = 0; e < k; ++e) v += w[t * k + e] * __bfloat162float(r[(int64_t(t) * k + e) * h + j]);
        sum += (v + sw[t] * sh[int64_t(t) * h + j]) * dir[j];
    }
    __shared__ float part[256];
    part[threadIdx.x] = sum;
    __syncthreads();
    for (int o = int(blockDim.x) / 2; o > 0; o >>= 1) {
        if (int(threadIdx.x) < o) part[threadIdx.x] += part[threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x == 0) coef[t] = weight * part[0];
}

__device__ __forceinline__ void peak_take(float & m, uint32_t & bi, float ov, uint32_t oi) {
    if (ov > m || (ov == m && oi < bi)) {
        m = ov;
        bi = oi;
    }
}

static_assert(3 * kPeakWarps == kFnSoftmaxPeakScratch, "fn_softmax_peak scratch: 32 maxima, 32 sums, 32 ids");
static_assert(2 * kPeakWarps == kFnCoupledPickScratch, "fn_coupled_pick scratch: 32 scores, 32 tokens");

__global__ void fn_softmax_peak_max_k(const float * x, int n, float * part) {
    const int lane = int(threadIdx.x), t = int(blockIdx.x) * 32 + lane;
    float m = -INFINITY;
    uint32_t bi = 0;
    for (int i = t; i < n; i += kPeakWarps * 32) peak_take(m, bi, x[i], uint32_t(i));
    for (int d = 16; d; d >>= 1) peak_take(m, bi, shfl_xor(kWave32Mask, m, d), shfl_xor(kWave32Mask, bi, d));
    if (!lane) {
        part[blockIdx.x] = m;
        reinterpret_cast<uint32_t *>(part + 2 * kPeakWarps)[blockIdx.x] = bi;
    }
}

__global__ void fn_softmax_peak_sum_k(const float * x, int n, float * part, uint32_t * out_id, const uint32_t * id_map) {
    const int lane = int(threadIdx.x), t = int(blockIdx.x) * 32 + lane;
    float v = part[lane];
    uint32_t vi = reinterpret_cast<const uint32_t *>(part + 2 * kPeakWarps)[lane];
    for (int d = 16; d; d >>= 1) peak_take(v, vi, shfl_xor(kWave32Mask, v, d), shfl_xor(kWave32Mask, vi, d));
    if (!blockIdx.x && !lane && out_id) *out_id = id_map ? id_map[vi] : vi;
    const float mx = v;
    float s = 0.f;
    for (int i = t; i < n; i += kPeakWarps * 32) s += expf(x[i] - mx);
    for (int d = 16; d; d >>= 1) s += shfl_xor(kWave32Mask, s, d);
    if (!lane) part[kPeakWarps + blockIdx.x] = s;
}

__global__ void fn_softmax_peak_end_k(const float * part, float * out) {
    float v = part[kPeakWarps + threadIdx.x];
    for (int d = 16; d; d >>= 1) v += shfl_xor(kWave32Mask, v, d);
    if (!threadIdx.x) *out = 1.f / v;
}

__global__ void fn_coupled_pick_k(const float * x, int n, const float * peak_part, const uint32_t * id_map,
                                  const FnDraftNoise * noise, float * scratch, int pos_step) {
    const FnDraftNoise p = *noise;
    if (!p.on) return;
    const int lane = int(threadIdx.x), t = int(blockIdx.x) * 32 + lane;
    float mx = peak_part[lane];
    for (int d = 16; d; d >>= 1) mx = fmaxf(mx, shfl_xor(kWave32Mask, mx, d));
    const uint64_t key = tqllm::gumbel_key(p.seed, p.pos + uint32_t(pos_step));
    float best = -INFINITY;
    uint32_t bi = 0xffffffffu;
    for (int i = t; i < n; i += kPeakWarps * 32) {
        const float d = (x[i] - mx) * p.inv_temp;
        if (d < p.log_cut) continue;
        const uint32_t tok = id_map ? id_map[i] : uint32_t(i);
        const float u = (float(tqllm::gumbel_bits(key, tok)) + 0.5f) * tqllm::kGumbelUnit;
        peak_take(best, bi, d - logf(-logf(u)), tok);
    }
    for (int d = 16; d; d >>= 1) peak_take(best, bi, shfl_xor(kWave32Mask, best, d), shfl_xor(kWave32Mask, bi, d));
    if (!lane) {
        scratch[blockIdx.x] = best;
        reinterpret_cast<uint32_t *>(scratch + kPeakWarps)[blockIdx.x] = bi;
    }
}

__global__ void fn_coupled_pick_end_k(const FnDraftNoise * noise, const float * scratch, uint32_t * out_id) {
    if (!noise->on) return;
    float v = scratch[threadIdx.x];
    uint32_t vi = reinterpret_cast<const uint32_t *>(scratch + kPeakWarps)[threadIdx.x];
    for (int d = 16; d; d >>= 1) peak_take(v, vi, shfl_xor(kWave32Mask, v, d), shfl_xor(kWave32Mask, vi, d));
    if (!threadIdx.x && vi != 0xffffffffu) *out_id = vi;
}

__global__ void fn_add_broadcast_f32_k(const float * __restrict__ src, float * __restrict__ dst, int h, int hc, int n) {
    const int col = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (col >= h) return;
    for (int tok = int(blockIdx.y); tok < n; tok += int(gridDim.y)) {
        const float a = src[size_t(tok) * h + col];
        float * d = dst + size_t(tok) * hc * h + col;
        for (int s = 0; s < hc; ++s) d[size_t(s) * h] += a;
    }
}

template <class RI, class RO>
void combine_norm_rs_h_run(const RI * residual, const float * block, const float * inject, RO * out, const float * gamma,
                           float * rs, __half * outh, int h, int c, int n, float eps, cudaStream_t s,
                           __nv_bfloat16 * outb, uint8_t * out8, uint8_t * mx_sx) {
    hc_shape(h, c, n);
    if (!residual || !block || !inject || !out || !gamma || !rs || (!outh && !out8) || (out8 && !mx_sx) ||
        !std::isfinite(eps) || eps <= 0.f) {
        throw std::invalid_argument("HC combine + norm (rs, fp16): invalid pointer or epsilon");
    }
    const bool aligned_v4 = ptr_aligned_for_v4(residual) && ptr_aligned_for_v4(block) && ptr_aligned_for_v4(out) &&
                            ptr_aligned_for_v4(gamma) && ptr_aligned_for_v4(outh) && ptr_aligned_for_v4(outb);
    if (out8 && ((h & 127) != 0 || h > 4096 || !aligned_v4 || (reinterpret_cast<uintptr_t>(out8) & 3u) != 0u)) {
        throw std::invalid_argument("HC combine + norm (rs, fp16): fused MXFP8 requires aligned h <= 4096, h % 128 == 0");
    }
    if (out8) {
        if (c == 4 && h <= 2048)
            combine_norm_rs4_k<__half, RI, RO, true, 2><<<unsigned(n), 256, 0, s>>>(residual, block, inject, out, gamma, rs, outh, h, eps, outb, out8, mx_sx);
        else if (c == 4 && h <= 4096)
            combine_norm_rs4_k<__half, RI, RO, true, 4><<<unsigned(n), 256, 0, s>>>(residual, block, inject, out, gamma, rs, outh, h, eps, outb, out8, mx_sx);
        else
            combine_norm_rs_k<__half, RI, RO, true><<<unsigned(c * n), 256, 0, s>>>(residual, block, inject, out, gamma, rs, outh, h, c, eps, outb, out8, mx_sx);
    } else if (aligned_v4 && c == 4 && (h & 3) == 0 && h <= 2048 && n >= 16) {
        combine_norm_rs4_k<__half, RI, RO, false, 2><<<unsigned(n), 256, 0, s>>>(residual, block, inject, out, gamma, rs, outh, h, eps, outb);
    } else if (aligned_v4 && c == 4 && (h & 3) == 0 && h <= 4096 && n >= 16) {
        combine_norm_rs4_k<__half, RI, RO, false, 4><<<unsigned(n), 256, 0, s>>>(residual, block, inject, out, gamma, rs, outh, h, eps, outb);
    } else if ((h & 3) == 0 && h <= 2048) {
        combine_norm_rs_k<__half, RI, RO, false, 2><<<unsigned(c * n), 256, 0, s>>>(residual, block, inject, out, gamma, rs, outh, h, c, eps, outb);
    } else {
        combine_norm_rs_k<__half, RI, RO, false><<<unsigned(c * n), 256, 0, s>>>(residual, block, inject, out, gamma, rs, outh, h, c, eps, outb);
    }
    tqllm_hip::check_launch("hc_combine_norm_rs_h");
}

template <class R>
void norm_rs_h_run(const R * x, const float * gamma, float * rs, __half * outh, int h, int c, int n, float eps,
                   cudaStream_t s, __nv_bfloat16 * outb, uint8_t * out8, uint8_t * mx_sx) {
    hc_shape(h, c, n);
    if (!x || !gamma || !rs || (!outh && !out8) || (out8 && !mx_sx) || !std::isfinite(eps) || eps <= 0.f) {
        throw std::invalid_argument("HC norm (rs, fp16): invalid pointer or epsilon");
    }
    const bool aligned_v4 = ptr_aligned_for_v4(x) && ptr_aligned_for_v4(gamma) &&
                            ptr_aligned_for_v4(outh) && ptr_aligned_for_v4(outb);
    if (out8 && ((h & 127) != 0 || h > 4096 || !aligned_v4 || (reinterpret_cast<uintptr_t>(out8) & 3u) != 0u)) {
        throw std::invalid_argument("HC norm (rs, fp16): fused MXFP8 requires aligned h <= 4096, h % 128 == 0");
    }
    if (out8) {
        norm_rs_k<__half, R, true><<<unsigned(c * n), 256, 0, s>>>(x, gamma, rs, outh, h, c, eps, outb, out8, mx_sx);
    } else if ((h & 3) == 0 && h <= 2048) {
        norm_rs_k<__half, R, false, 2><<<unsigned(c * n), 256, 0, s>>>(x, gamma, rs, outh, h, c, eps, outb);
    } else {
        norm_rs_k<__half, R, false><<<unsigned(c * n), 256, 0, s>>>(x, gamma, rs, outh, h, c, eps, outb);
    }
    tqllm_hip::check_launch("hc_norm_rs_h");
}

template <class R>
void mix_rs_h_run(const R * x, const float * rs, const float * gamma, const __half * logits, float * out, int h, int c,
                  int n, cudaStream_t s, __half * outh, __nv_bfloat16 * outb) {
    hc_shape(h, c, n);
    if (!x || !rs || !gamma || !logits || (!out && !outh && !outb)) {
        throw std::invalid_argument("HC mix (rs, fp16 logits): null pointer");
    }
    if ((h & 3) == 0 && (reinterpret_cast<uintptr_t>(x) & 7u) == 0u &&
        (!std::is_same_v<R, float> || (reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
        (reinterpret_cast<uintptr_t>(logits) & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(gamma) & 15u) == 0u &&
        (!out || (reinterpret_cast<uintptr_t>(out) & 15u) == 0u) &&
        (!outh || (reinterpret_cast<uintptr_t>(outh) & 7u) == 0u) &&
        (!outb || (reinterpret_cast<uintptr_t>(outb) & 7u) == 0u)) {
        const int count4 = (h >> 2) * n;
        mix_rs_h_v4_k<<<unsigned((int64_t(count4) + 255) / 256), 256, 0, s>>>(x, rs, gamma, logits, out, h, c, count4, outh, outb);
    } else {
        const int count = h * n;
        mix_rs_h_k<<<unsigned((int64_t(count) + 255) / 256), 256, 0, s>>>(x, rs, gamma, logits, out, h, c, count, outh, outb);
    }
    tqllm_hip::check_launch("hc_mix_rs_h");
}

template <class R>
void moe_hc_combine_run(const __nv_bfloat16 * r, const float * w, const float * sh, const float * sw,
                        const float * inject, R * wide, int h, int k, int c, int n, cudaStream_t s,
                        const float * ar, const float * coef) {
    if (h <= 0 || k <= 0 || c <= 0 || n <= 0 || !r || !w || !sh || !sw || !inject || !wide || (ar && !coef)) {
        throw std::invalid_argument("Flash-Next moe + hc combine: invalid shape or pointer");
    }
    if (!ar && (h & 3) == 0 && (reinterpret_cast<uintptr_t>(r) & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(sh) & 15u) == 0u && (reinterpret_cast<uintptr_t>(wide) & 7u) == 0u &&
        (!std::is_same_v<R, float> || (reinterpret_cast<uintptr_t>(wide) & 15u) == 0u)) {
        fn_moe_hc_combine_v4_k<<<unsigned((int64_t(n) * (h >> 2) + 255) / 256), 256, 0, s>>>(r, w, sh, sw, inject, wide, h, k, c, n);
    } else {
        fn_moe_hc_combine_k<<<unsigned((int64_t(n) * h + 255) / 256), 256, 0, s>>>(r, w, sh, sw, inject, wide, h, k, c, n, ar, coef);
    }
    tqllm_hip::check_launch("fn_moe_hc_combine");
}

template <class G>
void fn_gated_rms_h_run(const float * x, const G * gate, const float * weight, __half * out, int heads, int dim, int n,
                        float eps, cudaStream_t s, uint8_t * x8, uint8_t * mx_sx, const char * tag) {
    if (heads <= 0 || dim <= 0 || n <= 0 || int64_t(heads) * dim > std::numeric_limits<int>::max() / n ||
        !std::isfinite(eps) || eps <= 0.f || !x || !gate || !weight) {
        throw std::invalid_argument("Flash-Next gated RMS (fp16): invalid shape, pointer or epsilon");
    }
    const bool use_mxfp8 = x8 && mx_sx && dim == 128 && ((heads * dim) % 128) == 0 &&
                           ptr_aligned_for_v4(x) && ptr_aligned_for_v4(gate) && ptr_aligned_for_v4(weight) &&
                           (reinterpret_cast<uintptr_t>(x8) & 3u) == 0u;
    if (use_mxfp8) {
        fn_gated_rms8_mxfp8_k<<<unsigned((heads * n + 7) / 8), 256, 0, s>>>(x, gate, weight, heads, dim, n, eps, x8, mx_sx);
    } else {
        if (!out) throw std::invalid_argument("Flash-Next gated RMS (fp16): null out for non-MXFP8 path");
        fn_gated_rms8_k<G, __half><<<unsigned((heads * n + 7) / 8), 256, 0, s>>>(x, gate, weight, out, heads * n, dim, eps);
    }
    tqllm_hip::check_launch(tag);
}

}  // namespace

// ---- Public API definitions ----

void hc_mean_bf16(const float * x, int n, int c, int h, __nv_bfloat16 * y, int64_t y_stride, cudaStream_t s) {
    if (n <= 0 || c <= 0 || h <= 0) return;
    if (!x || !y || y_stride < h) throw std::invalid_argument("hc_mean_bf16: invalid pointer or stride");
    const int64_t count = int64_t(n) * h;
    hc_mean_bf16_k<<<unsigned((count + 255) / 256), 256, 0, s>>>(x, n, c, h, y, y_stride);
    tqllm_hip::check_launch("hc_mean_bf16");
}

void hc_mean_bf16(const __nv_bfloat16 * x, int n, int c, int h, __nv_bfloat16 * y, int64_t y_stride, cudaStream_t s) {
    if (n <= 0 || c <= 0 || h <= 0) return;
    if (!x || !y || y_stride < h) throw std::invalid_argument("hc_mean_bf16: invalid pointer or stride");
    const int64_t count = int64_t(n) * h;
    hc_mean_bf16_k<<<unsigned((count + 255) / 256), 256, 0, s>>>(x, n, c, h, y, y_stride);
    tqllm_hip::check_launch("hc_mean_bf16");
}

void hc_init(const float * embedding, float * residual, int h, int c, int n, cudaStream_t s) {
    hc_shape(h, c, n);
    if (!embedding || !residual) throw std::invalid_argument("HC init: null pointer");
    const int count = h * c * n;
    init_k<<<unsigned((int64_t(count) + 255) / 256), 256, 0, s>>>(embedding, residual, h, c, count);
    tqllm_hip::check_launch("hc_init");
}

void hc_norm(const float * x, const float * gamma, float * out, int h, int c, int n, float eps, cudaStream_t s) {
    hc_shape(h, c, n);
    if (!x || !gamma || !out || !std::isfinite(eps) || eps <= 0.f) throw std::invalid_argument("HC norm: invalid pointer or epsilon");
    norm_k<<<unsigned(c * n), 256, 0, s>>>(x, gamma, out, h, c, eps);
    tqllm_hip::check_launch("hc_norm");
}

void hc_norm_bf16(const float * x, const float * gamma, float * out, __nv_bfloat16 * outb, int h, int c, int n,
                  float eps, cudaStream_t s, __half * outh) {
    hc_shape(h, c, n);
    if (!x || !gamma || !out || (!outb && !outh) || !std::isfinite(eps) || eps <= 0.f) {
        throw std::invalid_argument("HC norm: invalid pointer or epsilon");
    }
    norm_bf16_k<<<unsigned(c * n), 256, 0, s>>>(x, gamma, out, outb, outh, h, c, eps);
    tqllm_hip::check_launch("hc_norm_bf16");
}

void hc_combine(const float * residual, const float * block, const float * inject, float * out,
                int h, int c, int n, cudaStream_t s) {
    hc_shape(h, c, n);
    if (!residual || !block || !inject || !out) throw std::invalid_argument("HC combine: null pointer");
    const int count = h * c * n;
    combine_k<<<unsigned((int64_t(count) + 255) / 256), 256, 0, s>>>(residual, block, inject, out, h, c, count);
    tqllm_hip::check_launch("hc_combine");
}

void hc_combine_norm_bf16(const float * residual, const float * block, const float * inject, const float * gamma,
                          float * combined, float * normed, __nv_bfloat16 * normb, int h, int c, int n, float eps,
                          cudaStream_t s, __half * normh) {
    hc_shape(h, c, n);
    if (!residual || !block || !inject || !gamma || !combined || !normed || (!normb && !normh) ||
        combined == residual || !std::isfinite(eps) || eps <= 0.f) {
        throw std::invalid_argument("HC combine+norm (BF16 image): invalid pointer or epsilon");
    }
    if (h > kNormKept * 256) {
        hc_combine(residual, block, inject, combined, h, c, n, s);
        hc_norm_bf16(combined, gamma, normed, normb, h, c, n, eps, s, normh);
        return;
    }
    combine_norm_bf16_k<<<unsigned(c * n), 256, 0, s>>>(residual, block, inject, gamma, combined, normed, normb, normh, h, c, eps);
    tqllm_hip::check_launch("hc_combine_norm_bf16");
}

void hc_norm_rs_bf16(const float * x, const float * gamma, float * rs, __nv_bfloat16 * outb, int h, int c, int n,
                     float eps, cudaStream_t s) {
    hc_shape(h, c, n);
    if (!x || !gamma || !rs || !outb || !std::isfinite(eps) || eps <= 0.f) {
        throw std::invalid_argument("HC norm (rs): invalid pointer or epsilon");
    }
    norm_rs_k<<<unsigned(c * n), 256, 0, s>>>(x, gamma, rs, outb, h, c, eps);
    tqllm_hip::check_launch("hc_norm_rs_bf16");
}

void hc_norm_rs_h(const float * x, const float * gamma, float * rs, __half * outh, int h, int c, int n, float eps,
                  cudaStream_t s, __nv_bfloat16 * outb, uint8_t * out8, uint8_t * mx_sx) {
    norm_rs_h_run(x, gamma, rs, outh, h, c, n, eps, s, outb, out8, mx_sx);
}

void hc_norm_rs_h(const __nv_bfloat16 * x, const float * gamma, float * rs, __half * outh, int h, int c, int n,
                  float eps, cudaStream_t s, __nv_bfloat16 * outb, uint8_t * out8, uint8_t * mx_sx) {
    norm_rs_h_run(x, gamma, rs, outh, h, c, n, eps, s, outb, out8, mx_sx);
}

void hc_combine_norm_rs_bf16(const float * residual, const float * block, const float * inject, float * out,
                             const float * gamma, float * rs, __nv_bfloat16 * outb, int h, int c, int n, float eps,
                             cudaStream_t s) {
    hc_shape(h, c, n);
    if (!residual || !block || !inject || !out || !gamma || !rs || !outb || !std::isfinite(eps) || eps <= 0.f) {
        throw std::invalid_argument("HC combine + norm (rs): invalid pointer or epsilon");
    }
    combine_norm_rs_k<<<unsigned(c * n), 256, 0, s>>>(residual, block, inject, out, gamma, rs, outb, h, c, eps);
    tqllm_hip::check_launch("hc_combine_norm_rs_bf16");
}

void hc_combine_norm_rs_h(const float * residual, const float * block, const float * inject, float * out,
                          const float * gamma, float * rs, __half * outh, int h, int c, int n, float eps,
                          cudaStream_t s, __nv_bfloat16 * outb, uint8_t * out8, uint8_t * mx_sx) {
    combine_norm_rs_h_run(residual, block, inject, out, gamma, rs, outh, h, c, n, eps, s, outb, out8, mx_sx);
}

void hc_combine_norm_rs_h(const float * residual, const float * block, const float * inject, __nv_bfloat16 * out,
                          const float * gamma, float * rs, __half * outh, int h, int c, int n, float eps,
                          cudaStream_t s, __nv_bfloat16 * outb, uint8_t * out8, uint8_t * mx_sx) {
    combine_norm_rs_h_run(residual, block, inject, out, gamma, rs, outh, h, c, n, eps, s, outb, out8, mx_sx);
}

void hc_combine_norm_rs_h(const __nv_bfloat16 * residual, const float * block, const float * inject, __nv_bfloat16 * out,
                          const float * gamma, float * rs, __half * outh, int h, int c, int n, float eps,
                          cudaStream_t s, __nv_bfloat16 * outb, uint8_t * out8, uint8_t * mx_sx) {
    combine_norm_rs_h_run(residual, block, inject, out, gamma, rs, outh, h, c, n, eps, s, outb, out8, mx_sx);
}

void wide_unpack(const __nv_bfloat16 * x, float * y, int64_t count, cudaStream_t s) {
    if (!x || !y || count <= 0) throw std::invalid_argument("wide unpack: invalid shape or pointer");
    tqllm_cuda::common::bf16_to_f32(x, y, count, s);
}

void wide_pack(const float * x, __nv_bfloat16 * y, int64_t count, cudaStream_t s) {
    if (!x || !y || count <= 0) throw std::invalid_argument("wide pack: invalid shape or pointer");
    tqllm_cuda::common::f32_to_bf16(x, y, count, s);
}

void hc_low_silu(float * x, int count, int c, cudaStream_t s) {
    if (!x || count <= 0 || c <= 0) throw std::invalid_argument("HC low-rank: invalid shape or pointer");
    low_k<<<unsigned((int64_t(count) + 255) / 256), 256, 0, s>>>(x, count, c);
    tqllm_hip::check_launch("hc_low_silu");
}

void hc_low_silu_bf16(float * x, __nv_bfloat16 * xb, int count, int c, cudaStream_t s) {
    if (!x || !xb || count <= 0 || c <= 0) throw std::invalid_argument("HC low-rank: invalid shape or pointer");
    low_bf16_k<<<unsigned((int64_t(count) + 255) / 256), 256, 0, s>>>(x, xb, count, c);
    tqllm_hip::check_launch("hc_low_silu_bf16");
}

void hc_low_split_h(const float * y, int ld, int low, int streams, __half * lowh, float * inject, int n, cudaStream_t s) {
    if (!y || !lowh || !inject || n <= 0 || low <= 0 || streams <= 0 || ld < low + streams) {
        throw std::invalid_argument("HC low split: invalid shape or pointer");
    }
    const int count = n * ld;
    low_split_h_k<<<unsigned((int64_t(count) + 255) / 256), 256, 0, s>>>(y, ld, low, streams, lowh, inject, count, streams);
    tqllm_hip::check_launch("hc_low_split_h");
}

void hc_mix(const float * norm, const float * logits, float * out, int h, int c, int n, cudaStream_t s, __half * outh) {
    hc_shape(h, c, n);
    if (!norm || !logits || !out) throw std::invalid_argument("HC mix: null pointer");
    const int count = h * n;
    mix_k<<<unsigned((int64_t(count) + 255) / 256), 256, 0, s>>>(norm, logits, out, outh, h, c, count);
    tqllm_hip::check_launch("hc_mix");
}

void hc_mix_rs(const float * x, const float * rs, const float * gamma, const float * logits, float * out,
               int h, int c, int n, cudaStream_t s, __half * outh) {
    hc_shape(h, c, n);
    if (!x || !rs || !gamma || !logits || !out) throw std::invalid_argument("HC mix (rs): null pointer");
    const int count = h * n;
    mix_rs_k<<<unsigned((int64_t(count) + 255) / 256), 256, 0, s>>>(x, rs, gamma, logits, out, h, c, count, outh);
    tqllm_hip::check_launch("hc_mix_rs");
}

void hc_mix_rs_h(const float * x, const float * rs, const float * gamma, const __half * logits, float * out,
                 int h, int c, int n, cudaStream_t s, __half * outh, __nv_bfloat16 * outb) {
    mix_rs_h_run(x, rs, gamma, logits, out, h, c, n, s, outh, outb);
}

void hc_mix_rs_h(const __nv_bfloat16 * x, const float * rs, const float * gamma, const __half * logits, float * out,
                 int h, int c, int n, cudaStream_t s, __half * outh, __nv_bfloat16 * outb) {
    mix_rs_h_run(x, rs, gamma, logits, out, h, c, n, s, outh, outb);
}

void hc_up_mix_rs_h(const __half * up_w, const __half * lowh, const __nv_bfloat16 * residual, const float * rs,
                    const float * gamma, int h, int c, int lr, int n, __half * outh, __nv_bfloat16 * outb,
                    cudaStream_t s) {
    hc_shape(h, c, n);
    if (!up_w || !lowh || !residual || !rs || !gamma || (!outh && !outb) ||
        (h % 64) != 0 || lr <= 0 || (lr % 16) != 0 || lr > 256 ||
        ((reinterpret_cast<uintptr_t>(up_w) | reinterpret_cast<uintptr_t>(lowh)) & 15u) != 0u) {
        throw std::invalid_argument("HC up+mix (rs, fp16): invalid shape, alignment, or pointer");
    }
    hc_up_mix_rs_h_wmma_k<<<dim3(unsigned(h / 64), unsigned((n + 31) / 32)), 256, 0, s>>>(
        up_w, lowh, residual, rs, gamma, h, c, lr, n, outh, outb);
    tqllm_hip::check_launch("hc_up_mix_rs_h");
}

void h_to_f32(const __half * x, float * y, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    if (!x || !y) throw std::invalid_argument("h_to_f32: null pointer");
    if ((n & 7) == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u && (reinterpret_cast<uintptr_t>(y) & 15u) == 0u) {
        const int64_t n8 = n >> 3;
        h_to_f32_v8_k<<<unsigned((n8 + 255) / 256), 256, 0, s>>>(x, y, n8);
    } else {
        h_to_f32_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(x, y, n);
    }
    tqllm_hip::check_launch("h_to_f32");
}

void fn_gated_rms(const float * x, const float * gate, const float * weight, float * out,
                  int heads, int dim, int n, float eps, cudaStream_t s, __half * out_h) {
    if (heads <= 0 || dim <= 0 || n <= 0 || int64_t(heads) * dim > std::numeric_limits<int>::max() / n ||
        !std::isfinite(eps) || eps <= 0.f || !x || !gate || !weight || !out || out == weight) {
        throw std::invalid_argument("Flash-Next gated RMS: invalid shape, pointer or epsilon");
    }
    if (n >= 64 && !out_h) {
        fn_gated_rms8_k<float, float><<<unsigned((heads * n + 7) / 8), 256, 0, s>>>(x, gate, weight, out, heads * n, dim, eps);
    } else {
        fn_gated_rms_k<<<unsigned(heads * n), 32, 0, s>>>(x, gate, weight, out, dim, eps, out_h);
    }
    tqllm_hip::check_launch("fn_gated_rms");
}

void fn_gated_rms_h(const float * x, const float * gate, const float * weight, __half * out, int heads, int dim, int n,
                    float eps, cudaStream_t s, uint8_t * x8, uint8_t * mx_sx) {
    fn_gated_rms_h_run(x, gate, weight, out, heads, dim, n, eps, s, x8, mx_sx, "fn_gated_rms_h");
}

void fn_gated_rms_h(const float * x, const __half * gate, const float * weight, __half * out, int heads, int dim, int n,
                    float eps, cudaStream_t s, uint8_t * x8, uint8_t * mx_sx) {
    fn_gated_rms_h_run(x, gate, weight, out, heads, dim, n, eps, s, x8, mx_sx, "fn_gated_rms_h(half)");
}

void fn_attention_gate(float * out, const float * qg, int heads, int dim, int n, cudaStream_t s, __half * out_h) {
    if (heads <= 0 || dim <= 0 || n <= 0 || int64_t(heads) * dim > std::numeric_limits<int>::max() / n ||
        !out || !qg || out == qg) {
        throw std::invalid_argument("Flash-Next attention gate: invalid shape or pointer");
    }
    const int count = heads * dim * n;
    fn_attention_gate_k<<<unsigned((int64_t(count) + 255) / 256), 256, 0, s>>>(out, qg, dim, count, out_h);
    tqllm_hip::check_launch("fn_attention_gate");
}

void fn_attention_gate_h(const float * in, const float * qg, __half * out, int heads, int dim, int n, cudaStream_t s,
                         uint8_t * x8, uint8_t * mx_sx) {
    if (heads <= 0 || dim <= 0 || n <= 0 || int64_t(heads) * dim > std::numeric_limits<int>::max() / n ||
        !in || !qg) {
        throw std::invalid_argument("Flash-Next attention gate (fp16): invalid shape or pointer");
    }
    const bool use_mxfp8 = x8 && mx_sx && (dim % 128) == 0 && ((heads * dim) % 128) == 0 &&
                           ptr_aligned_for_v4(in) && ptr_aligned_for_v4(qg) &&
                           (reinterpret_cast<uintptr_t>(x8) & 3u) == 0u;
    if (use_mxfp8) {
        const int warps = n * ((heads * dim) >> 7);
        fn_attention_gate_mxfp8_k<<<unsigned((warps + 7) / 8), 256, 0, s>>>(in, qg, heads, dim, n, x8, mx_sx);
    } else {
        if (!out) throw std::invalid_argument("Flash-Next attention gate (fp16): null out for non-MXFP8 path");
        const int count = heads * dim * n;
        fn_attention_gate_h_k<<<unsigned((int64_t(count) + 255) / 256), 256, 0, s>>>(in, qg, out, dim, count);
    }
    tqllm_hip::check_launch("fn_attention_gate_h");
}

void fn_swiglu_bf16_h(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __half * o, int64_t n, cudaStream_t s) {
    if (n <= 0 || !g || !u || !o) throw std::invalid_argument("Flash-Next swiglu: invalid shape or pointer");
    fn_swiglu_bf16_h_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(g, u, o, n);
    tqllm_hip::check_launch("fn_swiglu_bf16_h");
}

void fn_swiglu_bf16_h_groups(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __half * o, const int * counts,
                             const int * groups, int slots, int capacity, int ff, cudaStream_t s) {
    if (slots <= 0 || slots > 65535 || capacity <= 0 || ff <= 0 || !g || !u || !o || !counts || !groups) {
        throw std::invalid_argument("Flash-Next grouped swiglu: invalid shape or pointer");
    }
    fn_swiglu_bf16_h_groups_k<true><<<dim3(unsigned(std::min(capacity, 64)), unsigned(slots)), 256, 0, s>>>(
        g, u, o, counts, groups, capacity, ff);
    tqllm_hip::check_launch("fn_swiglu_bf16_h_groups");
}

void fn_swiglu_bf16_h_slots(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __half * o, const int * slots,
                            int assignments, int ff, cudaStream_t s) {
    if (assignments == 0) return;
    if (assignments < 0 || ff <= 0 || !g || !u || !o || !slots) {
        throw std::invalid_argument("Flash-Next slotted swiglu: invalid shape or pointer");
    }
    fn_swiglu_bf16_h_groups_k<false><<<unsigned(assignments), 256, 0, s>>>(g, u, o, nullptr, slots, assignments, ff);
    tqllm_hip::check_launch("fn_swiglu_bf16_h_slots");
}

void fn_swiglu_f32(const float * g, const float * u, float * o, int64_t n, cudaStream_t s, __half * o_h) {
    if (n <= 0 || !g || !u || !o) throw std::invalid_argument("Flash-Next swiglu: invalid shape or pointer");
    fn_swiglu_f32_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(g, u, o, n, o_h);
    tqllm_hip::check_launch("fn_swiglu_f32");
}

void fn_moe_combine(const __nv_bfloat16 * r, const float * w, const float * sh, const float * sw, float * o,
                    int h, int k, int n, cudaStream_t s) {
    if (h <= 0 || k <= 0 || n <= 0 || !r || !w || !sh || !sw || !o) {
        throw std::invalid_argument("Flash-Next moe combine: invalid shape or pointer");
    }
    fn_moe_combine_k<<<unsigned((int64_t(n) * h + 255) / 256), 256, 0, s>>>(r, w, sh, sw, o, h, k, n);
    tqllm_hip::check_launch("fn_moe_combine");
}

void fn_moe_hc_combine(const __nv_bfloat16 * r, const float * w, const float * sh, const float * sw,
                       const float * inject, float * wide, int h, int k, int c, int n, cudaStream_t s,
                       const float * ar, const float * coef) {
    moe_hc_combine_run(r, w, sh, sw, inject, wide, h, k, c, n, s, ar, coef);
}

void fn_moe_hc_combine(const __nv_bfloat16 * r, const float * w, const float * sh, const float * sw,
                       const float * inject, __nv_bfloat16 * wide, int h, int k, int c, int n, cudaStream_t s,
                       const float * ar, const float * coef) {
    moe_hc_combine_run(r, w, sh, sw, inject, wide, h, k, c, n, s, ar, coef);
}

void fn_moe_hc_combine_to(const __nv_bfloat16 * r, const float * w, const float * sh, const float * sw,
                          const float * inject, const float * residual, float * out, int h, int k, int c, int n,
                          cudaStream_t s) {
    if (!r || !w || !sh || !sw || !inject || !residual || !out || out == residual || h <= 0 || k <= 0 || c <= 0 || n <= 0) {
        throw std::invalid_argument("Flash-Next MoE + HC combine: invalid shape or pointer");
    }
    if (k == 8 && c == 4) {
        fn_moe_hc_combine_to_k<8, 4><<<unsigned((int64_t(n) * h + 63) / 64), 64, 0, s>>>(r, w, sh, sw, inject, residual, out, h, k, c, n);
    } else {
        fn_moe_hc_combine_to_k<><<<unsigned((int64_t(n) * h + 255) / 256), 256, 0, s>>>(r, w, sh, sw, inject, residual, out, h, k, c, n);
    }
    tqllm_hip::check_launch("fn_moe_hc_combine_to");
}

void fn_ablate_rows(float * x, const float * dir, float weight, int h, int n, cudaStream_t s, int ndirs) {
    if (h <= 0 || n <= 0 || ndirs <= 0 || ndirs > 4 || !x || !dir) {
        throw std::invalid_argument("Flash-Next ablation: invalid shape or pointer");
    }
    fn_ablate_rows_k<<<unsigned(n), 256, 0, s>>>(x, dir, weight, h, ndirs);
    tqllm_hip::check_launch("fn_ablate_rows");
}

void fn_ablate_rows(__nv_bfloat16 * x, const float * dir, float weight, int h, int n, cudaStream_t s, int ndirs) {
    if (h <= 0 || n <= 0 || ndirs <= 0 || ndirs > 4 || !x || !dir) {
        throw std::invalid_argument("Flash-Next ablation: invalid shape or pointer");
    }
    fn_ablate_rows_k<<<unsigned(n), 256, 0, s>>>(x, dir, weight, h, ndirs);
    tqllm_hip::check_launch("fn_ablate_rows(bf16)");
}

void fn_ablate_moe_coef(const __nv_bfloat16 * r, const float * w, const float * sh, const float * sw,
                        const float * dir, float weight, float * coef, int h, int k, int n, cudaStream_t s) {
    if (h <= 0 || k <= 0 || n <= 0 || !r || !w || !sh || !sw || !dir || !coef) {
        throw std::invalid_argument("Flash-Next ablation coef: invalid shape or pointer");
    }
    fn_ablate_moe_coef_k<<<unsigned(n), 256, 0, s>>>(r, w, sh, sw, dir, weight, coef, h, k);
    tqllm_hip::check_launch("fn_ablate_moe_coef");
}

void fn_round_bf16(const float * x, __nv_bfloat16 * xb, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    if (!x || !xb) throw std::invalid_argument("fn_round_bf16: null pointer");
    tqllm_cuda::common::f32_to_bf16(x, xb, n, s);
}

void fn_softmax_peak(const float * x, int n, float * out, cudaStream_t s, uint32_t * out_id, const uint32_t * id_map) {
    if (n <= 0 || !x || !out) throw std::invalid_argument("Flash-Next softmax peak: invalid shape or pointer");
    float * part = out + 1;
    fn_softmax_peak_max_k<<<kPeakWarps, 32, 0, s>>>(x, n, part);
    tqllm_hip::check_launch("fn_softmax_peak_max");
    fn_softmax_peak_sum_k<<<kPeakWarps, 32, 0, s>>>(x, n, part, out_id, id_map);
    tqllm_hip::check_launch("fn_softmax_peak_sum");
    fn_softmax_peak_end_k<<<1, 32, 0, s>>>(part, out);
    tqllm_hip::check_launch("fn_softmax_peak_end");
}

void fn_coupled_pick(const float * x, int n, const float * peak_part, uint32_t * out_id, const uint32_t * id_map,
                     const FnDraftNoise * noise, float * scratch, int pos_step, cudaStream_t s) {
    if (n <= 0 || !x || !peak_part || !out_id || !noise || !scratch) {
        throw std::invalid_argument("Flash-Next coupled pick: invalid shape or pointer");
    }
    fn_coupled_pick_k<<<kPeakWarps, 32, 0, s>>>(x, n, peak_part, id_map, noise, scratch, pos_step);
    tqllm_hip::check_launch("fn_coupled_pick");
    fn_coupled_pick_end_k<<<1, 32, 0, s>>>(noise, scratch, out_id);
    tqllm_hip::check_launch("fn_coupled_pick_end");
}

void fn_add_broadcast_f32(const float * src, float * dst, int h, int hc, int n, cudaStream_t s) {
    if (h <= 0 || hc <= 0 || n <= 0) return;
    if (!src || !dst) throw std::invalid_argument("Flash-Next add broadcast: null pointer");
    const dim3 grid(unsigned((h + 255) / 256), unsigned(std::min(n, 65535)));
    fn_add_broadcast_f32_k<<<grid, 256, 0, s>>>(src, dst, h, hc, n);
    tqllm_hip::check_launch("fn_add_broadcast_f32");
}

}  // namespace tqllm_cuda
