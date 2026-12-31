// Shared kernels (common_kernels.cuh): elementwise conversions/adds/SwiGLU, cache write, gather, RMSNorm, FP32 GEMV, argmax.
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

// Accumulate NT tokens per thread group across [c0, c1) with stride Step.
// Dispatch invariant (enforced by dispatch_mv): only NT == 8 may receive a partial token group (n < NT).
template <int NT, bool Full, int Step>
__device__ __forceinline__ void mv_acc_vec4(const float4 * __restrict__ row4, const float4 * __restrict__ x4,
                                            int c4, int c0, int c1, int tid, int n, float (&acc)[NT]) {
    if constexpr (Full) (void) n;
    for (int c = c0 + tid; c < c1; c += Step) {
        const float4 wv = row4[c];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if constexpr (!Full) {
                if (t >= n) continue;
            }
            const float4 xv = x4[size_t(t) * size_t(c4) + size_t(c)];
            acc[t] += wv.x * xv.x;
            acc[t] += wv.y * xv.y;
            acc[t] += wv.z * xv.z;
            acc[t] += wv.w * xv.w;
        }
    }
}

template <int NT, bool Full, int Step>
__device__ __forceinline__ void mv_acc_scalar(const float * __restrict__ row, const float * __restrict__ x,
                                              int cols, int c0, int c1, int tid, int n, float (&acc)[NT]) {
    if constexpr (Full) {
        (void) n;
        for (int c = c0 + tid; c < c1; c += Step) {
            const float wv = row[c];
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[t] += wv * x[size_t(t) * size_t(cols) + size_t(c)];
        }
    } else {
        // Callers guard n >= 1; clamping unused tail tokens to token 0 avoids per-load branching on !vec4 tails.
        const float * xp[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) xp[t] = x + size_t(t < n ? t : 0) * size_t(cols);
        for (int c = c0 + tid; c < c1; c += Step) {
            const float wv = row[c];
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[t] += wv * xp[t][c];
        }
    }
}

template <int NT, bool Vec4, bool Full, int Step>
__device__ __forceinline__ void mv_acc_impl(const float * __restrict__ row, const float * __restrict__ x,
                                            int ne, int c0, int c1, int tid, int n, float (&acc)[NT]) {
    if constexpr (Vec4)
        mv_acc_vec4<NT, Full, Step>(reinterpret_cast<const float4 *>(row), reinterpret_cast<const float4 *>(x),
                                    ne, c0, c1, tid, n, acc);
    else
        mv_acc_scalar<NT, Full, Step>(row, x, ne, c0, c1, tid, n, acc);
}

template <int NT, bool Vec4, int Step>
__device__ __forceinline__ void mv_acc(const float * __restrict__ row, const float * __restrict__ x,
                                       int ne, int c0, int c1, int tid, int n, float (&acc)[NT]) {
    if constexpr (NT < 8) mv_acc_impl<NT, Vec4, true, Step>(row, x, ne, c0, c1, tid, n, acc);
    else if (n == NT) mv_acc_impl<NT, Vec4, true, Step>(row, x, ne, c0, c1, tid, n, acc);
    else mv_acc_impl<NT, Vec4, false, Step>(row, x, ne, c0, c1, tid, n, acc);
}

// One warp per row, 4 warps/CTA, NT tokens per CTA so W is read once per token group (0-ULP identical to n=1).
template <int NT, bool Vec4>
__global__ void __launch_bounds__(128) mv_f32_n_k(const float * __restrict__ w, const float * __restrict__ x,
                                                  float * __restrict__ y, int rows, int cols, int n_all) {
    const int r = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5), lane = int(threadIdx.x) & 31;
    const int t0 = int(blockIdx.y) * NT, n = (NT < 8) ? NT : min(NT, n_all - t0);
    if (r >= rows || n <= 0) return;
    const float * row = w + size_t(r) * size_t(cols);
    x += size_t(t0) * size_t(cols);
    y += size_t(t0) * size_t(rows);
    float acc[NT] = {};
    const int ne = Vec4 ? (cols >> 2) : cols;
    mv_acc<NT, Vec4, 32>(row, x, ne, 0, ne, lane, n, acc);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (NT < 8 || t < n) {
            const float v = warp_sum(acc[t]);
            if (lane == 0) y[size_t(t) * size_t(rows) + size_t(r)] = v;
        }
    }
}

// Grid (rows, splits, input groups of NT): column slices summed per block with a single barrier across NT tokens
// (each weight read once per group; per input the same products and reduction tree as NT=1, so bit-identical).
template <int NT, bool Vec4>
__global__ void __launch_bounds__(256) mv_splitk_n_k(const float * __restrict__ w, const float * __restrict__ x,
                                                     float * __restrict__ partial, int rows, int cols, int splits,
                                                     int n_all) {
    static_assert(NT >= 1 && NT <= 8, "mv_splitk_n_k requires NT <= 8 (one warp per token)");
    __shared__ float red[NT][8];
    const int r = int(blockIdx.x), sp = int(blockIdx.y), t0 = int(blockIdx.z) * NT;
    const int n = (NT < 8) ? NT : min(NT, n_all - t0);
    if (n <= 0) return;
    x += size_t(t0) * size_t(cols);
    partial += size_t(t0) * size_t(rows) * size_t(splits);
    const float * row = w + size_t(r) * size_t(cols);
    float acc[NT] = {};
    const int ne = Vec4 ? (cols >> 2) : cols;
    const int per = int((int64_t(ne) + int64_t(splits) - 1) / int64_t(splits));
    const int64_t c0_64 = int64_t(sp) * int64_t(per);
    const int c0 = c0_64 < int64_t(ne) ? int(c0_64) : ne;
    const int c1 = (c0_64 + int64_t(per)) < int64_t(ne) ? int(c0_64 + int64_t(per)) : ne;
    mv_acc<NT, Vec4, 256>(row, x, ne, c0, c1, int(threadIdx.x), n, acc);
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (NT < 8 || t < n) {
            const float v = warp_sum(acc[t]);
            if (lane == 0) red[t][warp] = v;
        }
    }
    __syncthreads();
    if (warp < n) {
        const float v = warp_sum(lane < 8 ? red[warp][lane] : 0.f);
        if (lane == 0) partial[(size_t(warp) * size_t(rows) + size_t(r)) * size_t(splits) + size_t(sp)] = v;
    }
}

__global__ void splitk_sum_k(const float * partial, float * y, int64_t count, int splits) {
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        float v = 0.f;
        for (int sp = 0; sp < splits; ++sp) v += partial[size_t(i) * size_t(splits) + size_t(sp)];
        y[i] = v;
    }
}

template <int NT, bool Vec4> struct MvCfg {
    static constexpr int nt = NT;
    static constexpr bool vec4 = Vec4;
};

template <class Launch>
void dispatch_mv(const float * w, const float * x, int cols, int n, bool spread_scalar, Launch && launch) {
    const bool vec4 = ((cols & 3) == 0) && aligned_ptr(w, 15) && aligned_ptr(x, 15);
    constexpr int kMaxChunk = 8 * 65535;
    for (int t0 = 0; t0 < n;) {
        const int cn = std::min(kMaxChunk, n - t0);
        const unsigned gt = unsigned((cn + 7) / 8);
        if (vec4) {
            switch (cn) {
                case 1: launch(MvCfg<1, true>{}, t0, cn, 1u); break;
                case 2: launch(MvCfg<2, true>{}, t0, cn, 1u); break;
                case 3: launch(MvCfg<3, true>{}, t0, cn, 1u); break;
                case 4: launch(MvCfg<4, true>{}, t0, cn, 1u); break;
                case 5: launch(MvCfg<5, true>{}, t0, cn, 1u); break;
                case 6: launch(MvCfg<6, true>{}, t0, cn, 1u); break;
                case 7: launch(MvCfg<7, true>{}, t0, cn, 1u); break;
                default: launch(MvCfg<8, true>{}, t0, cn, gt); break;
            }
        } else if (cn == 1 || (spread_scalar && cn <= 65535)) {
            launch(MvCfg<1, false>{}, t0, cn, unsigned(cn));
        } else {
            launch(MvCfg<8, false>{}, t0, cn, gt);
        }
        check_launch("common kernel: ");
        t0 += cn;
    }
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

__global__ void cache_write_bf16_k(const __nv_bfloat16 * __restrict__ k, const __nv_bfloat16 * __restrict__ v,
                                   __nv_bfloat16 * __restrict__ kc, __nv_bfloat16 * __restrict__ vc,
                                   int pos, int64_t width) {
    const int64_t base = int64_t(pos) * width;
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < width; i += stride) {
        const int64_t dst = base + i;
        kc[dst] = k[i];
        vc[dst] = v[i];
    }
}

__global__ void swiglu_bf16_k(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __nv_bfloat16 * y, int64_t n) {
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float a = __bfloat162float(g[i]);
        y[i] = f32_to_bf16_rn_dev(a * sigm(a) * __bfloat162float(u[i]));
    }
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
    const unsigned gx = unsigned((int64_t(rows) + 3) / 4);
    // Small L2-resident scalar matrices (<= 1 MiB, <= 64 rows, <= 64 tokens) underfill SMs at NT=8;
    // spreading tokens across grid.y with NT=1 increases available parallelism with 0-ULP parity to n=1.
    constexpr int64_t kSmallMatFloats = (1LL << 20) / int64_t(sizeof(float));
    const bool spread_scalar = (rows <= 64 && int64_t(rows) * int64_t(cols) <= kSmallMatFloats && n <= 64);
    dispatch_mv(w, x, cols, n, spread_scalar, [&](auto cfg, int t0, int cn, unsigned gt) {
        using C = decltype(cfg);
        mv_f32_n_k<C::nt, C::vec4><<<dim3(gx, gt), 128, 0, s>>>(
            w, x + size_t(t0) * size_t(cols), y + size_t(t0) * size_t(rows), rows, cols, cn);
    });
}
void mv_f32_splitk(const float * w, const float * x, float * y, float * partial, int rows, int cols, int n, int splits,
                       cudaStream_t s) {
    if (rows <= 0 || cols <= 0 || n <= 0 || splits <= 0) return;
    // groups of up to 8 inputs (16 / 32 spill: GB10 2,800 x 288 x 4096 takes 16 / 22 / 41 ms at 8 / 16 / 32)
    dispatch_mv(w, x, cols, n, /*spread_scalar=*/false, [&](auto cfg, int t0, int cn, unsigned gt) {
        using C = decltype(cfg);
        mv_splitk_n_k<C::nt, C::vec4><<<dim3(unsigned(rows), unsigned(splits), gt), 256, 0, s>>>(
            w, x + size_t(t0) * size_t(cols), partial + size_t(t0) * size_t(rows) * size_t(splits),
            rows, cols, splits, cn);
    });
    const int64_t total_out = int64_t(rows) * int64_t(n);
    splitk_sum_k<<<grid_capped(total_out, 256), 256, 0, s>>>(partial, y, total_out, splits);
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
void cache_write_bf16(const __nv_bfloat16 * k, const __nv_bfloat16 * v, __nv_bfloat16 * kc, __nv_bfloat16 * vc,
                      int pos, int kvheads, int dim, cudaStream_t s) {
    if (pos < 0 || kvheads <= 0 || dim <= 0) return;
    const int64_t width = int64_t(kvheads) * dim;
    cache_write_bf16_k<<<grid_capped(width), 256, 0, s>>>(k, v, kc, vc, pos, width);
    check_launch("common cache_write_bf16: ");
}
void swiglu_bf16(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __nv_bfloat16 * y, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    swiglu_bf16_k<<<grid_capped(n), 256, 0, s>>>(g, u, y, n);
    check_launch("common swiglu_bf16: ");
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
