#include <algorithm>
#include <cstdint>
#include "device_caps.hpp"
#include "dev_alloc.cuh"
#include "int8_gemm.cuh"

#include <stdexcept>
#include <type_traits>
#include <string>

namespace tqllm_cuda {
namespace {
void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("int8 gemm: ") + what + ": " + cudaGetErrorString(e));
}
void cl(cublasStatus_t e, const char * what) {
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("int8 gemm: ") + what + ": cublas status " + std::to_string(int(e)));
}

__device__ __forceinline__ float block_amax_256(float m) {
    __shared__ float red[8];
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        m = threadIdx.x < 8 ? red[threadIdx.x] : 0.f;
        for (int o = 4; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        if (threadIdx.x == 0) red[0] = m;
    }
    __syncthreads();
    return red[0];
}

__device__ __forceinline__ void safe_scale_inv(float amax, float & sc, float & inv) {
    const bool valid = isfinite(amax) && amax > 1e-30f;
    sc = valid ? (amax / 127.f) : 1.f;
    inv = valid ? (1.f / sc) : 0.f;
}

__device__ __forceinline__ int8_t quant_i8(float v) {
    return (v == v) ? int8_t(__float2int_rn(fminf(fmaxf(v, -127.f), 127.f))) : int8_t(0);
}

__device__ __forceinline__ void quant_half_row_256(const __half * row, int cols, int8_t * o, float * scale_out, bool vec8) {
    float m = 0.f;
    if (vec8) {
        const int c8 = cols >> 3;
        const uint4 * row4 = reinterpret_cast<const uint4 *>(row);
        for (int i = threadIdx.x; i < c8; i += 256) {
            const uint4 u = row4[i];
            const __half2 * h2 = reinterpret_cast<const __half2 *>(&u);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __half22float2(h2[e]);
                m = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
    } else {
        for (int c = threadIdx.x; c < cols; c += 256) m = fmaxf(m, fabsf(__half2float(row[c])));
    }
    float sc = 1.f, inv = 0.f;
    safe_scale_inv(block_amax_256(m), sc, inv);
    if (threadIdx.x == 0) *scale_out = sc;
    if (vec8) {
        const int c8 = cols >> 3;
        const uint4 * row4 = reinterpret_cast<const uint4 *>(row);
        uint2 * o2 = reinterpret_cast<uint2 *>(o);
        for (int i = threadIdx.x; i < c8; i += 256) {
            const uint4 u = row4[i];
            const __half2 * h2 = reinterpret_cast<const __half2 *>(&u);
            __align__(8) int8_t q[8];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __half22float2(h2[e]);
                q[e * 2 + 0] = quant_i8(f.x * inv);
                q[e * 2 + 1] = quant_i8(f.y * inv);
            }
            o2[i] = *reinterpret_cast<const uint2 *>(q);
        }
    } else {
        for (int c = threadIdx.x; c < cols; c += 256) o[c] = quant_i8(__half2float(row[c]) * inv);
    }
}

__global__ void __launch_bounds__(256) quant_rows_k(const __half * in, int cols, int ld_in, int8_t * out, float * scale) {
    const int r = blockIdx.x;
    const bool vec8 = ((cols & 7) == 0 && (ld_in & 7) == 0 &&
                       (reinterpret_cast<uintptr_t>(in) & 15u) == 0u &&
                       (reinterpret_cast<uintptr_t>(out) & 7u) == 0u);
    quant_half_row_256(in + size_t(r) * ld_in, cols, out + size_t(r) * cols, scale + r, vec8);
}

__global__ void __launch_bounds__(256) quant_rows_f32_k(const float * in, int cols, int ld_in, int8_t * out, float * scale) {
    const int r = blockIdx.x;
    const float * row = in + size_t(r) * ld_in;
    float m = 0.f;
    const bool vec8 = ((cols & 7) == 0 && (ld_in & 7) == 0 &&
                       (reinterpret_cast<uintptr_t>(in) & 15u) == 0u &&
                       (reinterpret_cast<uintptr_t>(out) & 7u) == 0u);
    if (vec8) {
        const int c8 = cols >> 3;
        const float4 * row4 = reinterpret_cast<const float4 *>(row);
        for (int i = threadIdx.x; i < c8; i += 256) {
            const float4 a = row4[2 * i];
            const float4 b = row4[2 * i + 1];
            m = fmaxf(m, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
            m = fmaxf(m, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
        }
    } else {
        for (int c = threadIdx.x; c < cols; c += 256) m = fmaxf(m, fabsf(row[c]));
    }
    float sc = 1.f, inv = 0.f;
    safe_scale_inv(block_amax_256(m), sc, inv);
    if (threadIdx.x == 0) scale[r] = sc;
    int8_t * o = out + size_t(r) * cols;
    if (vec8) {
        const int c8 = cols >> 3;
        const float4 * row4 = reinterpret_cast<const float4 *>(row);
        uint2 * o2 = reinterpret_cast<uint2 *>(o);
        for (int i = threadIdx.x; i < c8; i += 256) {
            const float4 a = row4[2 * i];
            const float4 b = row4[2 * i + 1];
            __align__(8) int8_t q[8];
            q[0] = quant_i8(a.x * inv);
            q[1] = quant_i8(a.y * inv);
            q[2] = quant_i8(a.z * inv);
            q[3] = quant_i8(a.w * inv);
            q[4] = quant_i8(b.x * inv);
            q[5] = quant_i8(b.y * inv);
            q[6] = quant_i8(b.z * inv);
            q[7] = quant_i8(b.w * inv);
            o2[i] = *reinterpret_cast<const uint2 *>(q);
        }
    } else {
        for (int c = threadIdx.x; c < cols; c += 256) o[c] = quant_i8(row[c] * inv);
    }
}

__global__ void __launch_bounds__(256) quant_grouped_rows_k(
        const __half * __restrict__ in, int ntok, int groups, int width,
        int8_t * __restrict__ out, float * __restrict__ scale) {
    const int m = int(blockIdx.x);
    const int g = int(blockIdx.y);
    const __half * row = in + (size_t(m) * size_t(groups) + size_t(g)) * size_t(width);
    const size_t dst_row = size_t(g) * size_t(ntok) + size_t(m);
    const bool vec8 = ((width & 7) == 0 &&
                       (reinterpret_cast<uintptr_t>(in) & 15u) == 0u &&
                       (reinterpret_cast<uintptr_t>(out) & 7u) == 0u);
    quant_half_row_256(row, width, out + dst_row * size_t(width), scale + dst_row, vec8);
}

// quant_rows_k with column factors: row r of in * cm (MUL) or / cm (!MUL), quantised with its own amax/127
template <bool MUL>
__global__ void __launch_bounds__(256) quant_rows_cm_k(const __half * in, int cols, int ld_in, int8_t * out, float * scale, const float * cm) {
    const int r = blockIdx.x;
    const __half * row = in + size_t(r) * ld_in;
    auto val = [&](int c) { const float v = __half2float(row[c]); return MUL ? v * cm[c] : v / cm[c]; };
    float m = 0.f;
    for (int c = threadIdx.x; c < cols; c += 256) m = fmaxf(m, fabsf(val(c)));
    __shared__ float red[8];
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = m;
    __syncthreads();
    m = red[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) m = fmaxf(m, red[i]);
    const float sc = m > 0.f ? m / 127.f : 1.f, inv = 1.f / sc;
    if (threadIdx.x == 0) scale[r] = sc;
    int8_t * o = out + size_t(r) * cols;
    for (int c = threadIdx.x; c < cols; c += 256) o[c] = int8_t(__float2int_rn(fminf(fmaxf(val(c) * inv, -127.f), 127.f)));
}

// quant_rows_cm_k<false> (x / cm) with 16-byte loads and 8-byte stores: cols and ld multiples of 8
__global__ void __launch_bounds__(256) quant_rows_div8_k(const __half * in, int cols, int ld_in, int8_t * out, float * scale, const float * cm) {
    const int r = blockIdx.x, c8 = cols / 8;
    const uint4 * row = reinterpret_cast<const uint4 *>(in + size_t(r) * ld_in);
    const float4 * cm4 = reinterpret_cast<const float4 *>(cm);
    auto load = [&](int i, float (&f)[8]) {
        const uint4 u = row[i];
        const __half * h = reinterpret_cast<const __half *>(&u);
        const float4 a = cm4[2 * i], b = cm4[2 * i + 1];
        const float d[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int e = 0; e < 8; ++e) f[e] = __half2float(h[e]) / d[e];
    };
    float m = 0.f;
    for (int i = threadIdx.x; i < c8; i += 256) {
        float f[8];
        load(i, f);
#pragma unroll
        for (int e = 0; e < 8; ++e) m = fmaxf(m, fabsf(f[e]));
    }
    __shared__ float red[8];
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = m;
    __syncthreads();
    m = red[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) m = fmaxf(m, red[i]);
    const float sc = m > 0.f ? m / 127.f : 1.f, inv = 1.f / sc;
    if (threadIdx.x == 0) scale[r] = sc;
    uint2 * o = reinterpret_cast<uint2 *>(out + size_t(r) * cols);
    for (int i = threadIdx.x; i < c8; i += 256) {
        float f[8];
        load(i, f);
        __align__(8) int8_t q[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) q[e] = int8_t(__float2int_rn(fminf(fmaxf(f[e] * inv, -127.f), 127.f)));
        o[i] = *reinterpret_cast<const uint2 *>(q);
    }
}

// out[c] = max(out[c], max_r |a[r][c]|), 8 columns per thread (16-byte loads); grid.y splits the rows (non-negative
// floats order as their int bits, so atomicMax on the bits is a float max)
__global__ void colmax_k(const __half * a, int rows, int cols, int ld, float * out) {
    const int c0 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (c0 >= cols) return;
    float m[8] = {};
    for (int r = blockIdx.y; r < rows; r += gridDim.y) {
        const uint4 u = *reinterpret_cast<const uint4 *>(a + size_t(r) * ld + c0);
        const __half * h = reinterpret_cast<const __half *>(&u);
#pragma unroll
        for (int e = 0; e < 8; ++e) m[e] = fmaxf(m[e], fabsf(__half2float(h[e])));
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) atomicMax(reinterpret_cast<int *>(out + c0 + e), __float_as_int(m[e]));
}

__global__ void smooth_k(const float * ax, const float * aw, float * s, int cols, float alpha) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    const float x = fmaxf(ax[c], 1e-5f), w = fmaxf(aw[c], 1e-5f);
    s[c] = fminf(fmaxf(powf(x, alpha) / powf(w, 1.f - alpha), 1e-3f), 1e3f);
}

template <class T>
__global__ void i32_scaled_k(const int32_t * c, T * out, int ntok, int ldo, const float * __restrict__ sw,
                             const float * __restrict__ sx) {
    const int n = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (n >= ldo) return;
    const float sv = sw[n];
    for (int m = int(blockIdx.y); m < ntok; m += int(gridDim.y)) {
        const size_t i = size_t(m) * size_t(ldo) + size_t(n);
        const float v = float(c[i]) * sv * sx[m];
        if constexpr (std::is_same_v<T, float>) out[i] = v;
        else if constexpr (sizeof(T) == 2 && std::is_same_v<T, __half>) out[i] = __float2half(v);
        else out[i] = __float2bfloat16(v);
    }
}

__global__ void __launch_bounds__(256) i32_scaled_h_vec8_k(
        const int32_t * __restrict__ c, __half * __restrict__ out, int ntok, int ldo8,
        const float * __restrict__ sw, const float * __restrict__ sx) {
    const int n8 = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (n8 >= ldo8) return;
    const float4 sa = reinterpret_cast<const float4 *>(sw)[2 * n8];
    const float4 sb = reinterpret_cast<const float4 *>(sw)[2 * n8 + 1];
    for (int m = int(blockIdx.y); m < ntok; m += int(gridDim.y)) {
        const size_t idx8 = size_t(m) * size_t(ldo8) + size_t(n8);
        const int4 ca = reinterpret_cast<const int4 *>(c)[2 * idx8];
        const int4 cb = reinterpret_cast<const int4 *>(c)[2 * idx8 + 1];
        const float xm = sx[m];
        __align__(16) __half2 h[4];
        h[0] = __floats2half2_rn(float(ca.x) * sa.x * xm, float(ca.y) * sa.y * xm);
        h[1] = __floats2half2_rn(float(ca.z) * sa.z * xm, float(ca.w) * sa.w * xm);
        h[2] = __floats2half2_rn(float(cb.x) * sb.x * xm, float(cb.y) * sb.y * xm);
        h[3] = __floats2half2_rn(float(cb.z) * sb.z * xm, float(cb.w) * sb.w * xm);
        reinterpret_cast<uint4 *>(out)[idx8] = *reinterpret_cast<const uint4 *>(h);
    }
}

__global__ void __launch_bounds__(256) i32_scaled_f32_vec4_k(
        const int32_t * c, float * out, int ntok, int ldo4,
        const float * __restrict__ sw, const float * __restrict__ sx) {
    const int n4 = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (n4 >= ldo4) return;
    const float4 sv = reinterpret_cast<const float4 *>(sw)[n4];
    for (int m = int(blockIdx.y); m < ntok; m += int(gridDim.y)) {
        const size_t idx4 = size_t(m) * size_t(ldo4) + size_t(n4);
        const int4 cv = reinterpret_cast<const int4 *>(c)[idx4];
        const float xm = sx[m];
        reinterpret_cast<float4 *>(out)[idx4] = make_float4(
            float(cv.x) * sv.x * xm, float(cv.y) * sv.y * xm,
            float(cv.z) * sv.z * xm, float(cv.w) * sv.w * xm);
    }
}

__global__ void __launch_bounds__(256) i32_scaled_f32_split2_vec4_k(
        const int32_t * __restrict__ c, float * __restrict__ d0, float * __restrict__ d1,
        int w0_4, int w1_4, int ldo4, const float * __restrict__ sw, const float * __restrict__ sx) {
    const int n4 = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int m = int(blockIdx.y);
    if (n4 >= ldo4) return;
    const size_t idx4 = size_t(m) * size_t(ldo4) + size_t(n4);
    const int4 cv = reinterpret_cast<const int4 *>(c)[idx4];
    const float4 sv = reinterpret_cast<const float4 *>(sw)[n4];
    const float xm = sx[m];
    const float4 v = make_float4(
        float(cv.x) * sv.x * xm, float(cv.y) * sv.y * xm,
        float(cv.z) * sv.z * xm, float(cv.w) * sv.w * xm);
    if (n4 < w0_4) reinterpret_cast<float4 *>(d0)[size_t(m) * size_t(w0_4) + size_t(n4)] = v;
    else reinterpret_cast<float4 *>(d1)[size_t(m) * size_t(w1_4) + size_t(n4 - w0_4)] = v;
}

__global__ void __launch_bounds__(256) i32_scaled_f32_split3_vec4_k(
        const int32_t * __restrict__ c, float * __restrict__ d0, float * __restrict__ d1, float * __restrict__ d2,
        int w0_4, int w1_4, int w2_4, int o1_4, int o2_4, int ldo4,
        const float * __restrict__ sw, const float * __restrict__ sx) {
    const int n4 = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int m = int(blockIdx.y);
    if (n4 >= ldo4) return;
    const size_t idx4 = size_t(m) * size_t(ldo4) + size_t(n4);
    const int4 cv = reinterpret_cast<const int4 *>(c)[idx4];
    const float4 sv = reinterpret_cast<const float4 *>(sw)[n4];
    const float xm = sx[m];
    const float4 v = make_float4(
        float(cv.x) * sv.x * xm, float(cv.y) * sv.y * xm,
        float(cv.z) * sv.z * xm, float(cv.w) * sv.w * xm);
    if (n4 < o1_4) reinterpret_cast<float4 *>(d0)[size_t(m) * size_t(w0_4) + size_t(n4)] = v;
    else if (n4 < o2_4) reinterpret_cast<float4 *>(d1)[size_t(m) * size_t(w1_4) + size_t(n4 - o1_4)] = v;
    else reinterpret_cast<float4 *>(d2)[size_t(m) * size_t(w2_4) + size_t(n4 - o2_4)] = v;
}

__global__ void __launch_bounds__(256) i32_scaled_f32_split4_vec4_k(
        const int32_t * __restrict__ c,
        float * __restrict__ d0, float * __restrict__ d1, float * __restrict__ d2, float * __restrict__ d3,
        int w0_4, int w1_4, int w2_4, int w3_4, int o1_4, int o2_4, int o3_4, int ldo4,
        const float * __restrict__ sw, const float * __restrict__ sx) {
    const int n4 = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int m = int(blockIdx.y);
    if (n4 >= ldo4) return;
    const size_t idx4 = size_t(m) * size_t(ldo4) + size_t(n4);
    const int4 cv = reinterpret_cast<const int4 *>(c)[idx4];
    const float4 sv = reinterpret_cast<const float4 *>(sw)[n4];
    const float xm = sx[m];
    const float4 v = make_float4(
        float(cv.x) * sv.x * xm, float(cv.y) * sv.y * xm,
        float(cv.z) * sv.z * xm, float(cv.w) * sv.w * xm);
    if (n4 < o1_4) reinterpret_cast<float4 *>(d0)[size_t(m) * size_t(w0_4) + size_t(n4)] = v;
    else if (n4 < o2_4) reinterpret_cast<float4 *>(d1)[size_t(m) * size_t(w1_4) + size_t(n4 - o1_4)] = v;
    else if (n4 < o3_4) reinterpret_cast<float4 *>(d2)[size_t(m) * size_t(w2_4) + size_t(n4 - o2_4)] = v;
    else reinterpret_cast<float4 *>(d3)[size_t(m) * size_t(w3_4) + size_t(n4 - o3_4)] = v;
}

struct Int8SplitPlan {
    float * dst[Int8SplitDesc::kMax]{};
    int width[Int8SplitDesc::kMax]{};
    int off[Int8SplitDesc::kMax + 1]{};
    int count = 0;
};

__global__ void __launch_bounds__(256) i32_scaled_f32_split_k(
        const int32_t * __restrict__ c, Int8SplitPlan plan, int ldo,
        const float * __restrict__ sw, const float * __restrict__ sx) {
    const int m = int(blockIdx.y);
    const int n = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (n >= ldo) return;
    const float v = float(c[size_t(m) * size_t(ldo) + size_t(n)]) * sw[n] * sx[m];
    for (int k = 0; k < plan.count; ++k) {
        if (n < plan.off[k + 1]) {
            plan.dst[k][size_t(m) * size_t(plan.width[k]) + size_t(n - plan.off[k])] = v;
            return;
        }
    }
}
__global__ void __launch_bounds__(256) i32_grouped_to_f32_vec4_k(
        const int32_t * c, float * out, int ntok, int r4, int ldo4,
        const float * __restrict__ sw, const float * __restrict__ sx, int sx_stride) {
    const int n4 = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (n4 >= ldo4) return;
    const int g = n4 / r4;
    const float4 sv = reinterpret_cast<const float4 *>(sw)[n4];
    for (int m = int(blockIdx.y); m < ntok; m += int(gridDim.y)) {
        const size_t idx4 = size_t(m) * size_t(ldo4) + size_t(n4);
        const int4 cv = reinterpret_cast<const int4 *>(c)[idx4];
        const float xm = sx[size_t(g) * size_t(sx_stride) + size_t(m)];
        reinterpret_cast<float4 *>(out)[idx4] = make_float4(
            float(cv.x) * sv.x * xm, float(cv.y) * sv.y * xm,
            float(cv.z) * sv.z * xm, float(cv.w) * sv.w * xm);
    }
}

__global__ void __launch_bounds__(256) i32_grouped_to_f32_k(
        const int32_t * c, float * out, int ntok, int rank, int ldo,
        const float * __restrict__ sw, const float * __restrict__ sx, int sx_stride) {
    const int n = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (n >= ldo) return;
    const int g = n / rank;
    const float sv = sw[n];
    for (int m = int(blockIdx.y); m < ntok; m += int(gridDim.y)) {
        const size_t idx = size_t(m) * size_t(ldo) + size_t(n);
        out[idx] = float(c[idx]) * sv * sx[size_t(g) * size_t(sx_stride) + size_t(m)];
    }
}

__global__ void __launch_bounds__(256) i32_grouped_to_i8_k(
        const int32_t * __restrict__ c, int8_t * __restrict__ out, float * __restrict__ out_sx,
        int groups, int rank, const float * __restrict__ sw, const float * __restrict__ sx, int sx_stride) {
    const int m = int(blockIdx.x);
    const int ldo = groups * rank;
    const int32_t * crow = c + size_t(m) * size_t(ldo);
    float am = 0.f;
    const bool vec8 = ((rank & 7) == 0 &&
                       (reinterpret_cast<uintptr_t>(c) & 15u) == 0u &&
                       (reinterpret_cast<uintptr_t>(sw) & 15u) == 0u &&
                       (reinterpret_cast<uintptr_t>(out) & 7u) == 0u);
    if (vec8) {
        const int r8 = rank >> 3;
        const int c8 = ldo >> 3;
        const int4 * c4 = reinterpret_cast<const int4 *>(crow);
        const float4 * sw4 = reinterpret_cast<const float4 *>(sw);
        for (int i = threadIdx.x; i < c8; i += 256) {
            const int g = i / r8;
            const float xm = sx[size_t(g) * size_t(sx_stride) + size_t(m)];
            const int4 a = c4[2 * i], b = c4[2 * i + 1];
            const float4 sa = sw4[2 * i], sb = sw4[2 * i + 1];
            am = fmaxf(am, fmaxf(fmaxf(fabsf(float(a.x) * sa.x * xm), fabsf(float(a.y) * sa.y * xm)),
                                 fmaxf(fabsf(float(a.z) * sa.z * xm), fabsf(float(a.w) * sa.w * xm))));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(float(b.x) * sb.x * xm), fabsf(float(b.y) * sb.y * xm)),
                                 fmaxf(fabsf(float(b.z) * sb.z * xm), fabsf(float(b.w) * sb.w * xm))));
        }
    } else {
        for (int col = threadIdx.x; col < ldo; col += 256) {
            const int g = col / rank;
            const float v = float(crow[col]) * sw[col] * sx[size_t(g) * size_t(sx_stride) + size_t(m)];
            am = fmaxf(am, fabsf(v));
        }
    }
    float sc = 1.f, inv = 0.f;
    safe_scale_inv(block_amax_256(am), sc, inv);
    if (threadIdx.x == 0) out_sx[m] = sc;
    int8_t * orow = out + size_t(m) * size_t(ldo);
    if (vec8) {
        const int r8 = rank >> 3;
        const int c8 = ldo >> 3;
        const int4 * c4 = reinterpret_cast<const int4 *>(crow);
        const float4 * sw4 = reinterpret_cast<const float4 *>(sw);
        uint2 * o2 = reinterpret_cast<uint2 *>(orow);
        for (int i = threadIdx.x; i < c8; i += 256) {
            const int g = i / r8;
            const float xm = sx[size_t(g) * size_t(sx_stride) + size_t(m)];
            const int4 a = c4[2 * i], b = c4[2 * i + 1];
            const float4 sa = sw4[2 * i], sb = sw4[2 * i + 1];
            __align__(8) int8_t q[8];
            q[0] = quant_i8((float(a.x) * sa.x * xm) * inv);
            q[1] = quant_i8((float(a.y) * sa.y * xm) * inv);
            q[2] = quant_i8((float(a.z) * sa.z * xm) * inv);
            q[3] = quant_i8((float(a.w) * sa.w * xm) * inv);
            q[4] = quant_i8((float(b.x) * sb.x * xm) * inv);
            q[5] = quant_i8((float(b.y) * sb.y * xm) * inv);
            q[6] = quant_i8((float(b.z) * sb.z * xm) * inv);
            q[7] = quant_i8((float(b.w) * sb.w * xm) * inv);
            o2[i] = *reinterpret_cast<const uint2 *>(q);
        }
    } else {
        for (int col = threadIdx.x; col < ldo; col += 256) {
            const int g = col / rank;
            const float v = (float(crow[col]) * sw[col] * sx[size_t(g) * size_t(sx_stride) + size_t(m)]) * inv;
            orow[col] = quant_i8(v);
        }
    }
}

struct LtOpGuard {
    cublasLtMatmulDesc_t h = nullptr;
    ~LtOpGuard() { if (h) cublasLtMatmulDescDestroy(h); }
};
struct LtLayoutGuard {
    cublasLtMatrixLayout_t h = nullptr;
    ~LtLayoutGuard() { if (h) cublasLtMatrixLayoutDestroy(h); }
};
struct LtPrefGuard {
    cublasLtMatmulPreference_t h = nullptr;
    ~LtPrefGuard() { if (h) cublasLtMatmulPreferenceDestroy(h); }
};
struct CudaEventGuard {
    cudaEvent_t h = nullptr;
    ~CudaEventGuard() { if (h) cudaEventDestroy(h); }
};
}  // namespace

void int8_quant_rows(const __half * in, int rows, int cols, int ld_in, int8_t * out, float * scale, cudaStream_t s) {
    if (rows > 0) quant_rows_k<<<rows, 256, 0, s>>>(in, cols, ld_in, out, scale);
}
void int8_colmax_h(const __half * a, int rows, int cols, int ld, float * out, cudaStream_t s) {
    if (cols % 8 || ld % 8) throw std::invalid_argument("int8 colmax: columns and ld must be multiples of 8");
    if (rows > 0) colmax_k<<<dim3((cols / 8 + 127) / 128, std::min(128, rows)), 128, 0, s>>>(a, rows, cols, ld, out);
}
void int8_smooth_scales(const float * ax, const float * aw, float * scale, int cols, float alpha, cudaStream_t s) {
    if (cols > 0) smooth_k<<<(cols + 255) / 256, 256, 0, s>>>(ax, aw, scale, cols, alpha);
}
void int8_i32_to_bf16_scaled(const int32_t * c, __nv_bfloat16 * out, int ntok, int ldo, const float * sw, const float * sx, cudaStream_t s) {
    if (ntok > 0 && ldo > 0)
        i32_scaled_k<__nv_bfloat16><<<dim3(unsigned((ldo + 255) / 256), unsigned(std::min(ntok, 65535))), 256, 0, s>>>(c, out, ntok, ldo, sw, sx);
}
void int8_i32_to_h_scaled(const int32_t * c, __half * out, int ntok, int ldo, const float * sw, const float * sx, cudaStream_t s) {
    if (ntok <= 0 || ldo <= 0) return;
    const unsigned gy = unsigned(std::min(ntok, 65535));
    const std::uintptr_t cb = reinterpret_cast<std::uintptr_t>(c);
    const std::uintptr_t ob = reinterpret_cast<std::uintptr_t>(out);
    const size_t n_el = size_t(ntok) * size_t(ldo);
    const bool disjoint = (ob <= cb && cb - ob >= n_el * sizeof(__half)) ||
                          (cb <= ob && ob - cb >= n_el * sizeof(int32_t));
    if (!disjoint) throw std::invalid_argument("int8_i32_to_h_scaled: c and out must not overlap");
    if ((ldo & 7) == 0 && (cb & 15u) == 0u && (ob & 15u) == 0u &&
        (reinterpret_cast<std::uintptr_t>(sw) & 15u) == 0u) {
        const int ldo8 = ldo >> 3;
        i32_scaled_h_vec8_k<<<dim3(unsigned((ldo8 + 255) / 256), gy), 256, 0, s>>>(c, out, ntok, ldo8, sw, sx);
        return;
    }
    i32_scaled_k<__half><<<dim3(unsigned((ldo + 255) / 256), gy), 256, 0, s>>>(c, out, ntok, ldo, sw, sx);
}
void int8_i32_to_f32_scaled(const int32_t * c, float * out, int ntok, int ldo, const float * sw, const float * sx, cudaStream_t s) {
    if (ntok <= 0 || ldo <= 0) return;
    const unsigned gy = unsigned(std::min(ntok, 65535));
    if ((ldo & 3) == 0 && (reinterpret_cast<uintptr_t>(c) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(out) & 15u) == 0 && (reinterpret_cast<uintptr_t>(sw) & 15u) == 0) {
        const int ldo4 = ldo >> 2;
        i32_scaled_f32_vec4_k<<<dim3(unsigned((ldo4 + 255) / 256), gy), 256, 0, s>>>(c, out, ntok, ldo4, sw, sx);
        return;
    }
    i32_scaled_k<float><<<dim3(unsigned((ldo + 255) / 256), gy), 256, 0, s>>>(c, out, ntok, ldo, sw, sx);
}

void int8_i32_to_f32_scaled_split(const int32_t * c, const Int8SplitDesc & splits, int ntok, int ldo,
                                  const float * sw, const float * sx, cudaStream_t s) {
    if (ntok <= 0 || ldo <= 0 || splits.count <= 0 || splits.count > Int8SplitDesc::kMax) return;
    Int8SplitPlan plan;
    plan.count = splits.count;
    plan.off[0] = 0;
    bool ok4 = ((ldo & 3) == 0) && ((reinterpret_cast<uintptr_t>(c) & 15u) == 0) &&
               ((reinterpret_cast<uintptr_t>(sw) & 15u) == 0);
    for (int k = 0; k < splits.count; ++k) {
        plan.dst[k] = splits.dst[k];
        plan.width[k] = splits.width[k];
        plan.off[k + 1] = plan.off[k] + splits.width[k];
        if ((splits.width[k] & 3) != 0 || (reinterpret_cast<uintptr_t>(splits.dst[k]) & 15u) != 0) ok4 = false;
    }
    if (plan.off[splits.count] != ldo)
        throw std::invalid_argument("int8_i32_to_f32_scaled_split: split width sum != ldo");
    if (ok4) {
        const int ldo4 = ldo >> 2;
        const dim3 grid{unsigned((ldo4 + 255) / 256), unsigned(ntok)};
        if (splits.count == 2) {
            i32_scaled_f32_split2_vec4_k<<<grid, 256, 0, s>>>(
                c, plan.dst[0], plan.dst[1], plan.width[0] >> 2, plan.width[1] >> 2, ldo4, sw, sx);
            return;
        }
        if (splits.count == 3) {
            i32_scaled_f32_split3_vec4_k<<<grid, 256, 0, s>>>(
                c, plan.dst[0], plan.dst[1], plan.dst[2],
                plan.width[0] >> 2, plan.width[1] >> 2, plan.width[2] >> 2,
                plan.off[1] >> 2, plan.off[2] >> 2, ldo4, sw, sx);
            return;
        }
        if (splits.count == 4) {
            i32_scaled_f32_split4_vec4_k<<<grid, 256, 0, s>>>(
                c, plan.dst[0], plan.dst[1], plan.dst[2], plan.dst[3],
                plan.width[0] >> 2, plan.width[1] >> 2, plan.width[2] >> 2, plan.width[3] >> 2,
                plan.off[1] >> 2, plan.off[2] >> 2, plan.off[3] >> 2, ldo4, sw, sx);
            return;
        }
    }
    i32_scaled_f32_split_k<<<dim3((ldo + 255) / 256, ntok), 256, 0, s>>>(c, plan, ldo, sw, sx);
}

void int8_quant_grouped_rows(const __half * in, int ntok, int groups, int width, int8_t * out, float * scale, cudaStream_t s) {
    if (ntok <= 0 || groups <= 0 || width <= 0) return;
    if (groups > 65535) throw std::invalid_argument("int8_quant_grouped_rows: groups exceeds CUDA grid.y limit");
    quant_grouped_rows_k<<<dim3(unsigned(ntok), unsigned(groups)), 256, 0, s>>>(in, ntok, groups, width, out, scale);
}

void int8_i32_grouped_to_f32_scaled(const int32_t * c, float * out, int ntok, int groups, int rank,
                                    const float * sw, const float * sx, cudaStream_t s, int sx_stride) {
    if (ntok <= 0 || groups <= 0 || rank <= 0) return;
    if (sx_stride < 0 || (sx_stride > 0 && sx_stride < ntok))
        throw std::invalid_argument("int8_i32_grouped_to_f32_scaled: invalid sx_stride");
    const int eff_stride = sx_stride > 0 ? sx_stride : ntok;
    const int ldo = groups * rank;
    const unsigned gy = unsigned(std::min(ntok, 65535));
    if ((rank & 3) == 0 && (reinterpret_cast<std::uintptr_t>(c) & 15u) == 0u &&
        (reinterpret_cast<std::uintptr_t>(out) & 15u) == 0u && (reinterpret_cast<std::uintptr_t>(sw) & 15u) == 0u) {
        const int ldo4 = ldo >> 2;
        i32_grouped_to_f32_vec4_k<<<dim3(unsigned((ldo4 + 255) / 256), gy), 256, 0, s>>>(c, out, ntok, rank >> 2, ldo4, sw, sx, eff_stride);
        return;
    }
    i32_grouped_to_f32_k<<<dim3(unsigned((ldo + 255) / 256), gy), 256, 0, s>>>(c, out, ntok, rank, ldo, sw, sx, eff_stride);
}

void int8_i32_grouped_to_i8_scaled(const int32_t * c, int8_t * out, float * out_sx, int ntok, int groups, int rank,
                                   const float * sw, const float * sx, cudaStream_t s, int sx_stride) {
    if (ntok <= 0 || groups <= 0 || rank <= 0) return;
    if (sx_stride < 0 || (sx_stride > 0 && sx_stride < ntok))
        throw std::invalid_argument("int8_i32_grouped_to_i8_scaled: invalid sx_stride");
    const int eff_stride = sx_stride > 0 ? sx_stride : ntok;
    i32_grouped_to_i8_k<<<unsigned(ntok), 256, 0, s>>>(c, out, out_sx, groups, rank, sw, sx, eff_stride);
}

bool Int8Gemm::supported() { return tqllm::has_mma_m16n8(); }

bool Int8Gemm::default_on() {
    int dev = 0, ma = 0, mi = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev);
    const int cc = ma * 10 + mi;
    // Ampere: 3090 20.7K prompt 1640 -> 2123 tok/s; RTX 50 (sm_120): 5060 Ti 27.5K 1066 -> 1200 (+11-13 %, 2026-10-09);
    // RTX 40 (sm_89) by analogy (same full-rate int8 vs half-rate FP32-accumulate FP16/FP8 on GeForce), not measured
    return (ma == 8 && mi < 9) || cc == 89 || cc == 120;
}

void Int8Gemm::init(size_t max_w, size_t max_x, int max_rows, int max_tok, int8_t * w8, void * ws, size_t ws_bytes) {
    cl(cublasLtCreate(&lt_), "create");
    max_w_ = max_w, max_x_ = max_x, max_rows_ = max_rows, max_tok_ = max_tok;
    own_w8_ = !w8;
    own_ws_ = !ws;
    if (w8) w8_ = w8;
    else ck(tqllm_cuda::dev_malloc(&w8_, max_w), "w8");
    ck(tqllm_cuda::dev_malloc(&x8_, max_x), "x8");
    ck(tqllm_cuda::dev_malloc(&sw_, size_t(max_rows) * 4), "sw");
    ck(tqllm_cuda::dev_malloc(&sx_, size_t(max_tok) * 4), "sx");
    if (ws) ws_ = ws, ws_bytes_ = ws_bytes;
    else ck(tqllm_cuda::dev_malloc(&ws_, ws_bytes_), "workspace");
}

Int8Gemm::~Int8Gemm() {
    for (void * p : {own_w8_ ? static_cast<void *>(w8_) : nullptr, static_cast<void *>(x8_), static_cast<void *>(sw_),
                     static_cast<void *>(sx_), own_ws_ ? ws_ : nullptr})
        if (p) tqllm_cuda::dev_free(p);
    if (lt_) cublasLtDestroy(lt_);
}

void Int8Gemm::quant_x(const __half * x, int ldx, int tok, int k, cudaStream_t s, const float * col_div) {
    if (tok > max_tok_ || size_t(tok) * size_t(k) > max_x_) throw std::invalid_argument("int8 gemm: more input than init() reserved");
    if (!col_div) int8_quant_rows(x, tok, k, ldx, x8_, sx_, s);
    else if (tok > 0 && k % 8 == 0 && ldx % 8 == 0) quant_rows_div8_k<<<tok, 256, 0, s>>>(x, k, ldx, x8_, sx_, col_div);
    else if (tok > 0) quant_rows_cm_k<false><<<tok, 256, 0, s>>>(x, k, ldx, x8_, sx_, col_div);
}

void Int8Gemm::quant_x_f32(const float * x, int ldx, int tok, int k, cudaStream_t s) {
    if (tok > max_tok_ || size_t(tok) * size_t(k) > max_x_) throw std::invalid_argument("int8 gemm: more input than init() reserved");
    if (tok > 0 && k > 0) quant_rows_f32_k<<<tok, 256, 0, s>>>(x, k, ldx, x8_, sx_);
}

// cuBLASLt int8 x int8 -> int32 from w8/x8 buffers (resident w8_/x8_ or caller-supplied); y [tok][ldo] unscaled
// (scales applied by the int8_i32_to_* pass). Algorithm picked once per shape and cached.
void Int8Gemm::matmul(const int8_t * w8, const int8_t * x8, int rows, int k, int tok, int32_t * y, int ldo, cudaStream_t s,
                      int batch, int64_t stride_w, int64_t stride_x, int64_t stride_y) {
    if (rows <= 0 || k <= 0 || tok <= 0 || batch <= 0) return;
    if (k % 4 || ldo % 4) throw std::invalid_argument("int8 gemm: k and ldo must be multiples of 4");
    if (rows > ldo) throw std::invalid_argument("int8 gemm: rows exceeds ldo");
    const int8_t * use_w = w8 ? w8 : w8_;
    const int8_t * use_x = x8 ? x8 : x8_;
    if (!w8 && (rows > max_rows_ || size_t(rows) * size_t(k) > max_w_))
        throw std::invalid_argument("int8 gemm: larger weights than init() reserved");
    if (!x8 && (tok > max_tok_ || size_t(tok) * size_t(k) > max_x_))
        throw std::invalid_argument("int8 gemm: more input than init() reserved");
    LtOpGuard op;
    cl(cublasLtMatmulDescCreate(&op.h, CUBLAS_COMPUTE_32I, CUDA_R_32I), "desc");
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    cl(cublasLtMatmulDescSetAttribute(op.h, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)), "transa");
    cl(cublasLtMatmulDescSetAttribute(op.h, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)), "transb");
    LtLayoutGuard la, lb, lc;
    cl(cublasLtMatrixLayoutCreate(&la.h, CUDA_R_8I, k, rows, k), "la");
    cl(cublasLtMatrixLayoutCreate(&lb.h, CUDA_R_8I, k, tok, k), "lb");
    cl(cublasLtMatrixLayoutCreate(&lc.h, CUDA_R_32I, rows, tok, ldo), "lc");
    if (batch > 1) {
        cl(cublasLtMatrixLayoutSetAttribute(la.h, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)), "la batch");
        cl(cublasLtMatrixLayoutSetAttribute(la.h, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_w, sizeof(stride_w)), "la stride");
        cl(cublasLtMatrixLayoutSetAttribute(lb.h, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)), "lb batch");
        cl(cublasLtMatrixLayoutSetAttribute(lb.h, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_x, sizeof(stride_x)), "lb stride");
        cl(cublasLtMatrixLayoutSetAttribute(lc.h, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)), "lc batch");
        cl(cublasLtMatrixLayoutSetAttribute(lc.h, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_y, sizeof(stride_y)), "lc stride");
    }
    const int32_t alpha = 1, beta = 0;
    const int aligned16 = ((reinterpret_cast<uintptr_t>(use_w) | reinterpret_cast<uintptr_t>(use_x) |
                            reinterpret_cast<uintptr_t>(y)) & 15u) == 0u ? 1 : 0;
    const AlgoKey key{rows, k, tok, ldo, batch, aligned16,
                      batch > 1 ? stride_w : int64_t(0),
                      batch > 1 ? stride_x : int64_t(0),
                      batch > 1 ? stride_y : int64_t(0)};
    auto it = algos_.find(key);
    cublasLtMatmulAlgo_t picked{};
    bool need_cache = (it == algos_.end());
    if (need_cache) {  // time heuristic candidates once per canonical shape (first picks are not always fastest)
        LtPrefGuard pref;
        cl(cublasLtMatmulPreferenceCreate(&pref.h), "pref");
        cl(cublasLtMatmulPreferenceSetAttribute(pref.h, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes_, sizeof(ws_bytes_)), "pref ws");
        cublasLtMatmulHeuristicResult_t h[8]{};
        int nh = 0;
        cl(cublasLtMatmulAlgoGetHeuristic(lt_, op.h, la.h, lb.h, lc.h, lc.h, pref.h, 8, h, &nh), "heuristic");
        if (!nh) throw std::runtime_error("int8 gemm: no cuBLASLt algorithm for this shape");
        // Skip synchronous timing inside graph capture and on unaligned prompt tails to avoid sync storms.
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(s, &cap);
        const bool autotune = (cap == cudaStreamCaptureStatusNone) && (tok >= 32) && ((tok & 15) == 0);
        int best = 0;
        if (autotune && nh > 1) {
            CudaEventGuard e0, e1;
            ck(cudaEventCreate(&e0.h), "event0");
            ck(cudaEventCreate(&e1.h), "event1");
            float best_ms = 1e30f;
            const int try_n = std::min(nh, 3);
            for (int i = 0; i < try_n; ++i) {
                if (cublasLtMatmul(lt_, op.h, &alpha, use_w, la.h, use_x, lb.h, &beta, y, lc.h, y, lc.h, &h[i].algo, ws_, ws_bytes_, s) != CUBLAS_STATUS_SUCCESS) continue;
                cudaEventRecord(e0.h, s);
                const bool ok = cublasLtMatmul(lt_, op.h, &alpha, use_w, la.h, use_x, lb.h, &beta, y, lc.h, y, lc.h, &h[i].algo, ws_, ws_bytes_, s) == CUBLAS_STATUS_SUCCESS;
                cudaEventRecord(e1.h, s);
                cudaEventSynchronize(e1.h);
                float ms = 0.f;
                cudaEventElapsedTime(&ms, e0.h, e1.h);
                if (ok && ms < best_ms) best_ms = ms, best = i;
            }
        }
        picked = h[best].algo;
    } else {
        picked = it->second;
    }
    cl(cublasLtMatmul(lt_, op.h, &alpha, use_w, la.h, use_x, lb.h, &beta, y, lc.h, y, lc.h, &picked, ws_, ws_bytes_, s), "matmul");
    if (need_cache) algos_.emplace(key, picked);
}

void Int8Gemm::gemm(const __half * w, int rows, int k, int tok, int32_t * y, int ldo, float * sw_out, cudaStream_t s,
                    const float * col_mul) {
    if (k % 4 || ldo % 4) throw std::invalid_argument("int8 gemm: k and ldo must be multiples of 4");
    if (rows > max_rows_ || size_t(rows) * size_t(k) > max_w_) throw std::invalid_argument("int8 gemm: larger weights than init() reserved");
    if (!col_mul) int8_quant_rows(w, rows, k, k, w8_, sw_, s);
    else if (rows > 0) quant_rows_cm_k<true><<<rows, 256, 0, s>>>(w, k, k, w8_, sw_, col_mul);
    matmul(nullptr, nullptr, rows, k, tok, y, ldo, s);
    if (sw_out) ck(cudaMemcpyAsync(sw_out, sw_, size_t(rows) * 4, cudaMemcpyDeviceToDevice, s), "row scales");
}

// Weights already quantised into w8_ (a format's straight-to-int8 reconstruct with load-time row scales): multiply
// only; the caller has placed the row scales where the output conversion reads them.
void Int8Gemm::gemm_prequant(int rows, int k, int tok, int32_t * y, int ldo, cudaStream_t s) {
    matmul(nullptr, nullptr, rows, k, tok, y, ldo, s);
}

void Int8Gemm::gemm_prequant_ext(const int8_t * w8, const int8_t * x8, int rows, int k, int tok, int32_t * y, int ldo, cudaStream_t s) {
    matmul(w8, x8, rows, k, tok, y, ldo, s);
}

void Int8Gemm::gemm_prequant_batched(const int8_t * w8, int64_t stride_w, const int8_t * x8, int64_t stride_x,
                                     int rows, int k, int tok, int32_t * y, int ldo, int64_t stride_y, int batch, cudaStream_t s) {
    if (!w8 || !x8) throw std::invalid_argument("int8 gemm: batched multiply requires explicit w8 and x8 buffers");
    matmul(w8, x8, rows, k, tok, y, ldo, s, batch, stride_w, stride_x, stride_y);
}

}  // namespace tqllm_cuda
