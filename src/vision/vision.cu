#include "vision_kernels.cuh"
#include "common_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace tqllm_cuda {
namespace {

void check_launch(const char * what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

unsigned grid_capped_256(int64_t work) {
    if (work <= 0) return 0u;
    const int64_t g = (work - 1) / 256 + 1;
    return unsigned(std::min<int64_t>(g, 65535));
}

unsigned checked_grid_1d(int64_t blocks, int block_threads, const char * what) {
    constexpr int64_t kMaxWorkItems = int64_t(std::numeric_limits<uint32_t>::max());
    if (blocks <= 0 || block_threads <= 0 || blocks > kMaxWorkItems / int64_t(block_threads)) {
        throw std::invalid_argument(std::string(what) + ": launch grid exceeds 32-bit work-item limit");
    }
    return unsigned(blocks);
}

__device__ __forceinline__ float block_max_inf(float v, float * sh) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    const int nw = int(blockDim.x) >> 5;
    __syncthreads();
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    float t = (lane < nw) ? sh[lane] : -INFINITY;
    for (int o = 16; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xFFFFFFFFu, t, o));
    return t;
}

__device__ __forceinline__ float vis_to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float vis_to_f32(__half x) { return __half2float(x); }

template <class T>
__device__ __forceinline__ T vis_from_f32(float x);

template <>
__device__ __forceinline__ float vis_from_f32<float>(float x) { return x; }

template <>
__device__ __forceinline__ __nv_bfloat16 vis_from_f32<__nv_bfloat16>(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __float2bfloat16_rn(x);
#else
    __nv_bfloat16_raw r{tqllm_cuda::common::f32_to_bf16_rn_bits(__float_as_uint(x))};
    return __nv_bfloat16(r);
#endif
}

template <>
__device__ __forceinline__ __half vis_from_f32<__half>(float x) {
    return __float2half_rn(x);
}

template <class T>
__device__ __forceinline__ uint32_t vis_pack2(float a, float b);

template <>
__device__ __forceinline__ uint32_t vis_pack2<__nv_bfloat16>(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    uint32_t u = 0u;
    memcpy(&u, &v, 4);
    return u;
#else
    const uint16_t lo = tqllm_cuda::common::f32_to_bf16_rn_bits(__float_as_uint(a));
    const uint16_t hi = tqllm_cuda::common::f32_to_bf16_rn_bits(__float_as_uint(b));
    return uint32_t(lo) | (uint32_t(hi) << 16);
#endif
}

template <>
__device__ __forceinline__ uint32_t vis_pack2<__half>(float a, float b) {
    const __half2 v = __floats2half2_rn(a, b);
    uint32_t u = 0u;
    memcpy(&u, &v, 4);
    return u;
}

template <class T>
__device__ __forceinline__ void vis_unpack2(uint32_t p, float & a, float & b);

template <>
__device__ __forceinline__ void vis_unpack2<__nv_bfloat16>(uint32_t p, float & a, float & b) {
    const __nv_bfloat16_raw r0{uint16_t(p & 0xFFFFu)}, r1{uint16_t(p >> 16)};
    a = __bfloat162float(__nv_bfloat16(r0));
    b = __bfloat162float(__nv_bfloat16(r1));
}

template <>
__device__ __forceinline__ void vis_unpack2<__half>(uint32_t p, float & a, float & b) {
    a = __half2float(__ushort_as_half(uint16_t(p & 0xFFFFu)));
    b = __half2float(__ushort_as_half(uint16_t(p >> 16)));
}

__global__ void __launch_bounds__(256)
layer_norm_k(const float * x, const float * w, const float * b, float * y, int d, float eps) {
    __shared__ float sh[32];
    const float * xr = x + size_t(blockIdx.x) * size_t(d);
    float * yr = y + size_t(blockIdx.x) * size_t(d);
    float s = 0.f;
    for (int i = int(threadIdx.x); i < d; i += int(blockDim.x)) s += xr[i];
    const float mean = tqllm_cuda::common::block_sum(s, sh) / float(d);
    float v = 0.f;
    for (int i = int(threadIdx.x); i < d; i += int(blockDim.x)) {
        const float diff = xr[i] - mean;
        v += diff * diff;
    }
    const float inv = rsqrtf(tqllm_cuda::common::block_sum(v, sh) / float(d) + eps);
    for (int i = int(threadIdx.x); i < d; i += int(blockDim.x)) yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
}

template <class T>
__global__ void __launch_bounds__(256)
rms_norm_t_k(const float * x, const float * w, T * y, int d, float eps) {
    __shared__ float sh[32];
    const float * xr = x + size_t(blockIdx.x) * size_t(d);
    T * yr = y + size_t(blockIdx.x) * size_t(d);
    float v = 0.f;
    for (int i = int(threadIdx.x); i < d; i += int(blockDim.x)) v += xr[i] * xr[i];
    const float inv = rsqrtf(tqllm_cuda::common::block_sum(v, sh) / float(d) + eps);
    for (int i = int(threadIdx.x); i < d; i += int(blockDim.x)) yr[i] = vis_from_f32<T>(xr[i] * inv * (w ? w[i] : 1.0f));
}

__global__ void __launch_bounds__(256)
gather_rows_k(const float * src, const int * idx, float * dst, int d) {
    const int row = int(blockIdx.x);
    const int srow = idx[row];
    const float * s = src + size_t(srow) * size_t(d);
    float * y = dst + size_t(row) * size_t(d);
    for (int i = int(threadIdx.x); i < d; i += int(blockDim.x)) y[i] = s[i];
}

__global__ void __launch_bounds__(256)
bias_k(float * y, const float * b, int64_t n, int d, bool gelu) {
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        float v = b ? (y[i] + b[i % d]) : y[i];
        if (gelu) v = 0.5f * v * (1.f + tanhf(0.7978845608028654f * v * (1.f + 0.044715f * v * v)));
        y[i] = v;
    }
}

__global__ void __launch_bounds__(256)
bias_gelu_erf_k(float * y, const float * b, int64_t n, int d) {
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = b ? (y[i] + b[i % d]) : y[i];
        y[i] = 0.5f * v * (1.f + erff(v * 0.7071067811865475244f));
    }
}

__global__ void __launch_bounds__(256)
swiglu_k(const float * gate, const float * up, float * out, int64_t n) {
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float g = gate[i];
        out[i] = (g / (1.f + expf(-g))) * up[i];
    }
}

template <class T>
__global__ void __launch_bounds__(256)
unfold_merge_t_k(const float * x, T * out, int ph, int pw, int d, int merge, int nx) {
    const int g = int(blockIdx.x);
    const int gy = g / nx, gx = g % nx;
    const int m2 = merge * merge;
    const int out_w = d * m2;
    T * dst = out + size_t(g) * size_t(out_w);
    for (int col = int(threadIdx.x); col < out_w; col += int(blockDim.x)) {
        const int c = col / m2;
        const int rem = col % m2;
        const int dy = rem / merge;
        const int dx = rem % merge;
        const int py = gy * merge + dy;
        const int px = gx * merge + dx;
        dst[col] = vis_from_f32<T>((py < ph && px < pw) ? x[(size_t(py) * size_t(pw) + size_t(px)) * size_t(d) + size_t(c)] : 0.f);
    }
}

__global__ void __launch_bounds__(256)
assemble_ds41_k(const float * grid, const float * img_start, const float * image_newline,
                const float * img_end, float * out, int nx, int ny, int proj) {
    const int row = int(blockIdx.x);
    const int n_out = ny * (nx + 1) + 2;
    const float * src = nullptr;
    if (row == 0) {
        src = img_start;
    } else if (row == n_out - 1) {
        src = img_end;
    } else {
        const int body = row - 1;
        const int gy = body / (nx + 1);
        const int gx = body % (nx + 1);
        src = (gx == nx) ? image_newline : (grid + (size_t(gy) * size_t(nx) + size_t(gx)) * size_t(proj));
    }
    float * dst = out + size_t(row) * size_t(proj);
    for (int i = int(threadIdx.x); i < proj; i += int(blockDim.x)) dst[i] = src[i];
}

__global__ void __launch_bounds__(256)
assemble_pixtral_k(const float * grid, const float * img_break, const float * img_end,
                   float * out, int nx, int ny, int proj) {
    const int row = int(blockIdx.x);
    const int gy = row / (nx + 1);
    const int gx = row % (nx + 1);
    const float * src = (gx < nx) ? (grid + (size_t(gy) * size_t(nx) + size_t(gx)) * size_t(proj))
                                  : ((gy + 1 < ny) ? img_break : img_end);
    float * dst = out + size_t(row) * size_t(proj);
    for (int i = int(threadIdx.x); i < proj; i += int(blockDim.x)) dst[i] = src[i];
}

// one block per row, one thread per (head, pair) of q and of k
__global__ void __launch_bounds__(256)
rope_k(float * qkv, const int * pos, int heads, int hd, int ld, float base) {
    const int r = int(blockIdx.x), half = hd / 2, quarter = hd / 4;
    float * row = qkv + size_t(r) * size_t(ld);
    const int total = 2 * heads * half;
    for (int t = int(threadIdx.x); t < total; t += int(blockDim.x)) {
        const int m = t / (heads * half), h = (t / half) % heads, j = t % half;  // m: 0 = q, 1 = k
        const float p = float(pos[size_t(2) * size_t(r) + size_t(j < quarter ? 0 : 1)]);
        const int e = j < quarter ? j : j - quarter;
        const float theta = p * powf(base, -2.f * float(e) / float(half));
        float s, c;
        sincosf(theta, &s, &c);
        float * v = row + (size_t(m) * size_t(heads) + size_t(h)) * size_t(hd);
        const float x0 = v[j], x1 = v[j + half];
        v[j] = x0 * c - x1 * s;
        v[j + half] = x0 * s + x1 * c;
    }
}

__global__ void __launch_bounds__(256)
softmax_k(float * s, int cols) {
    __shared__ float sh[32];
    float * r = s + size_t(blockIdx.x) * size_t(cols);
    float m = -INFINITY;
    for (int i = int(threadIdx.x); i < cols; i += int(blockDim.x)) m = fmaxf(m, r[i]);
    m = block_max_inf(m, sh);
    float z = 0.f;
    for (int i = int(threadIdx.x); i < cols; i += int(blockDim.x)) {
        const float e = __expf(r[i] - m);
        r[i] = e;
        z += e;
    }
    const float inv = 1.f / tqllm_cuda::common::block_sum(z, sh);
    for (int i = int(threadIdx.x); i < cols; i += int(blockDim.x)) r[i] *= inv;
}

__global__ void __launch_bounds__(256)
scatter_k(__nv_bfloat16 * x, const int * tab, const __nv_bfloat16 * img, int h) {
    const int src = tab[size_t(4) * size_t(blockIdx.x)];
    if (src < 0) return;
    __nv_bfloat16 * dst = x + size_t(blockIdx.x) * size_t(h);
    const __nv_bfloat16 * sp = img + size_t(src) * size_t(h);
    for (int i = int(threadIdx.x); i < h; i += int(blockDim.x)) dst[i] = sp[i];
}

__device__ __forceinline__ float vis_silu_mul(float g, float u) {
    return __fdividef(g, 1.f + __expf(-g)) * u;
}

template <class T>
__global__ void __launch_bounds__(256)
swiglu_16_k(T * __restrict__ gate, const T * __restrict__ up, int64_t n, bool aligned16) {
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    if (aligned16) {
        const int64_t work = (n - 1) / 8 + 1;
        for (int64_t tid = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; tid < work; tid += stride) {
            const int64_t base = tid * 8;
            if (base + 8 <= n) {
                uint4 gv, uv;
                memcpy(&gv, gate + base, 16);
                memcpy(&uv, up + base, 16);
                const uint32_t ga[4] = {gv.x, gv.y, gv.z, gv.w};
                const uint32_t ua[4] = {uv.x, uv.y, uv.z, uv.w};
                uint32_t oa[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float g0, g1, u0, u1;
                    vis_unpack2<T>(ga[k], g0, g1);
                    vis_unpack2<T>(ua[k], u0, u1);
                    oa[k] = vis_pack2<T>(vis_silu_mul(g0, u0), vis_silu_mul(g1, u1));
                }
                const uint4 ov = make_uint4(oa[0], oa[1], oa[2], oa[3]);
                memcpy(gate + base, &ov, 16);
            } else {
                for (int64_t i = base; i < n; ++i) {
                    gate[i] = vis_from_f32<T>(vis_silu_mul(vis_to_f32(gate[i]), vis_to_f32(up[i])));
                }
            }
        }
        return;
    }
    for (int64_t tid = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; tid < n; tid += stride) {
        gate[tid] = vis_from_f32<T>(vis_silu_mul(vis_to_f32(gate[tid]), vis_to_f32(up[tid])));
    }
}

// Compute each row's (cos, sin) table once in SMEM (half <= 256) and reuse across all 2 * heads Q/K heads
// with 32-bit paired loads/stores, eliminating 32x redundant powf+sincosf per row.
template <class T>
__global__ void __launch_bounds__(256)
rope_pixtral_16_k(T * __restrict__ qkv, const int * __restrict__ pos,
                  int heads, int hd, int ld, float neg_log2_base_over_hd, bool aligned4) {
    __shared__ float sh_c[256];
    __shared__ float sh_s[256];
    const int r = int(blockIdx.x), half = hd / 2, quarter = hd / 4;
    const float py = float(pos[size_t(2) * size_t(r)]);
    const float px = float(pos[size_t(2) * size_t(r) + 1u]);
    const bool use_sh = (half <= 256);
    if (use_sh) {
        for (int j = int(threadIdx.x); j < half; j += int(blockDim.x)) {
            const bool is_h = (j < quarter);
            const int e = is_h ? j : (j - quarter);
            const float exp_num = is_h ? float(4 * e) : float(4 * e + 2);
            const float theta = (is_h ? py : px) * exp2f(exp_num * neg_log2_base_over_hd);
            float s, c;
            __sincosf(theta, &s, &c);
            sh_c[j] = c;
            sh_s[j] = s;
        }
        __syncthreads();
    }
    T * row = qkv + size_t(r) * size_t(ld);
    const int total = 2 * heads * half;
    for (int t = int(threadIdx.x); t < total; t += int(blockDim.x)) {
        const int m = t / (heads * half), h = (t / half) % heads, j = t % half;
        float c, s;
        if (use_sh) {
            c = sh_c[j];
            s = sh_s[j];
        } else {
            const bool is_h = (j < quarter);
            const int e = is_h ? j : (j - quarter);
            const float exp_num = is_h ? float(4 * e) : float(4 * e + 2);
            const float theta = (is_h ? py : px) * exp2f(exp_num * neg_log2_base_over_hd);
            __sincosf(theta, &s, &c);
        }
        T * v = row + (size_t(m) * size_t(heads) + size_t(h)) * size_t(hd) + size_t(2 * j);
        if (aligned4) {
            uint32_t raw = 0u;
            memcpy(&raw, v, 4);
            float x0, x1;
            vis_unpack2<T>(raw, x0, x1);
            const uint32_t out_raw = vis_pack2<T>(x0 * c - x1 * s, x0 * s + x1 * c);
            memcpy(v, &out_raw, 4);
        } else {
            const float x0 = vis_to_f32(v[0]), x1 = vis_to_f32(v[1]);
            v[0] = vis_from_f32<T>(x0 * c - x1 * s);
            v[1] = vis_from_f32<T>(x0 * s + x1 * c);
        }
    }
}

// Portable warp-per-query bidirectional online-softmax FlashAttention for any hd > 0 and BF16/FP16.
template <class T>
__global__ void __launch_bounds__(128)
flash_attn_generic_k(const T * __restrict__ qkv, T * __restrict__ out,
                     int N, int heads, int hd, float scale) {
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qr = int(blockIdx.x) * 4 + warp;
    const int h = int(blockIdx.y);
    if (qr >= N) return;

    const size_t ld = size_t(3) * size_t(heads) * size_t(hd);
    const size_t ld_o = size_t(heads) * size_t(hd);
    const T * q_ptr = qkv + size_t(qr) * ld + size_t(h) * size_t(hd);
    T * o_ptr = out + size_t(qr) * ld_o + size_t(h) * size_t(hd);

    if (hd <= 256) {
        float q_r[8] = {}, o_r[8] = {};
        const int nc = (hd + 31) >> 5;
        for (int c = 0; c < nc; ++c) {
            const int d = c * 32 + lane;
            if (d < hd) q_r[c] = vis_to_f32(q_ptr[d]);
        }
        float m = -INFINITY, l = 0.f;
        for (int kv = 0; kv < N; ++kv) {
            const T * base = qkv + size_t(kv) * ld;
            const T * k_ptr = base + (size_t(heads) + size_t(h)) * size_t(hd);
            const T * v_ptr = base + (size_t(2) * size_t(heads) + size_t(h)) * size_t(hd);
            float dot = 0.f;
            for (int c = 0; c < nc; ++c) {
                const int d = c * 32 + lane;
                if (d < hd) dot += q_r[c] * vis_to_f32(k_ptr[d]);
            }
            dot = tqllm_cuda::common::warp_sum(dot);
            const float s = dot * scale;
            const float new_m = fmaxf(m, s);
            const float alpha = (m == -INFINITY) ? 0.f : __expf(m - new_m);
            const float p = (s == -INFINITY) ? 0.f : __expf(s - new_m);
            for (int c = 0; c < nc; ++c) {
                const int d = c * 32 + lane;
                o_r[c] = o_r[c] * alpha + (d < hd ? p * vis_to_f32(v_ptr[d]) : 0.f);
            }
            l = l * alpha + p;
            m = new_m;
        }
        const float inv = (l > 0.f) ? (1.f / l) : 0.f;
        for (int c = 0; c < nc; ++c) {
            const int d = c * 32 + lane;
            if (d < hd) o_ptr[d] = vis_from_f32<T>(o_r[c] * inv);
        }
        return;
    }

    // Rare hd > 256 fallback: two-pass online softmax over 256-dim chunks
    float m = -INFINITY, l = 0.f;
    for (int kv = 0; kv < N; ++kv) {
        const T * k_ptr = qkv + size_t(kv) * ld + (size_t(heads) + size_t(h)) * size_t(hd);
        float dot = 0.f;
        for (int d = lane; d < hd; d += 32) dot += vis_to_f32(q_ptr[d]) * vis_to_f32(k_ptr[d]);
        dot = tqllm_cuda::common::warp_sum(dot);
        const float s = dot * scale;
        const float new_m = fmaxf(m, s);
        const float alpha = (m == -INFINITY) ? 0.f : __expf(m - new_m);
        l = l * alpha + ((s == -INFINITY) ? 0.f : __expf(s - new_m));
        m = new_m;
    }
    const float inv = (l > 0.f) ? (1.f / l) : 0.f;
    for (int d0 = 0; d0 < hd; d0 += 256) {
        float acc[8] = {};
        const int nc = min(8, (hd - d0 + 31) >> 5);
        for (int kv = 0; kv < N; ++kv) {
            const T * base = qkv + size_t(kv) * ld;
            const T * k_ptr = base + (size_t(heads) + size_t(h)) * size_t(hd);
            const T * v_ptr = base + (size_t(2) * size_t(heads) + size_t(h)) * size_t(hd);
            float dot = 0.f;
            for (int d = lane; d < hd; d += 32) dot += vis_to_f32(q_ptr[d]) * vis_to_f32(k_ptr[d]);
            dot = tqllm_cuda::common::warp_sum(dot);
            const float s = dot * scale;
            const float p = (s == -INFINITY) ? 0.f : (__expf(s - m) * inv);
            for (int c = 0; c < nc; ++c) {
                const int d = d0 + c * 32 + lane;
                if (d < hd) acc[c] += p * vis_to_f32(v_ptr[d]);
            }
        }
        for (int c = 0; c < nc; ++c) {
            const int d = d0 + c * 32 + lane;
            if (d < hd) o_ptr[d] = vis_from_f32<T>(acc[c]);
        }
    }
}

}  // namespace

void vis_layer_norm(const float * x, const float * w, const float * b, float * y, int n, int d, float eps, cudaStream_t s) {
    if (n <= 0 || d <= 0) return;
    layer_norm_k<<<checked_grid_1d(n, 256, "vis_layer_norm"), 256, 0, s>>>(x, w, b, y, d, eps);
    check_launch("vis_layer_norm");
}
void vis_rms_norm(const float * x, const float * w, float * y, int n, int d, float eps, cudaStream_t s) {
    if (n <= 0 || d <= 0) return;
    rms_norm_t_k<<<checked_grid_1d(n, 256, "vis_rms_norm"), 256, 0, s>>>(x, w, y, d, eps);
    check_launch("vis_rms_norm");
}
void vis_gather_rows(const float * src, const int * idx, float * dst, int n, int d, cudaStream_t s) {
    if (n <= 0 || d <= 0) return;
    gather_rows_k<<<checked_grid_1d(n, 256, "vis_gather_rows"), 256, 0, s>>>(src, idx, dst, d);
    check_launch("vis_gather_rows");
}
void vis_bias(float * y, const float * b, int n, int d, bool gelu, cudaStream_t s) {
    if (n <= 0 || d <= 0) return;
    const int64_t total = int64_t(n) * int64_t(d);
    bias_k<<<grid_capped_256(total), 256, 0, s>>>(y, b, total, d, gelu);
    check_launch("vis_bias");
}
void vis_bias_gelu_erf(float * y, const float * b, int n, int d, cudaStream_t s) {
    if (n <= 0 || d <= 0) return;
    const int64_t total = int64_t(n) * int64_t(d);
    bias_gelu_erf_k<<<grid_capped_256(total), 256, 0, s>>>(y, b, total, d);
    check_launch("vis_bias_gelu_erf");
}
void vis_swiglu(const float * gate, const float * up, float * out, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    swiglu_k<<<grid_capped_256(n), 256, 0, s>>>(gate, up, out, n);
    check_launch("vis_swiglu");
}
void vis_add(float * y, const float * x, int64_t n, cudaStream_t s) { tqllm_cuda::common::add(y, x, n, s); }
void vis_f32_to_h(const float * x, __half * y, int64_t n, cudaStream_t s) {
    tqllm_cuda::common::f32_to_half(x, y, n, s);
}
void vis_f32_to_bf16(const float * x, __nv_bfloat16 * y, int64_t n, cudaStream_t s) {
    tqllm_cuda::common::f32_to_bf16(x, y, n, s);
}
void vis_rope(float * qkv, const int * pos, int n, int heads, int hd, int ld, float base, cudaStream_t s) {
    if (n <= 0 || heads <= 0 || hd <= 0) return;
    rope_k<<<checked_grid_1d(n, 256, "vis_rope"), 256, 0, s>>>(qkv, pos, heads, hd, ld, base);
    check_launch("vis_rope");
}
void vis_unfold_merge(const float * x, float * out, int ph, int pw, int d, int merge, cudaStream_t s) {
    if (ph <= 0 || pw <= 0 || d <= 0 || merge <= 0) return;
    const int64_t nx = (int64_t(pw) + int64_t(merge) - 1) / int64_t(merge);
    const int64_t ny = (int64_t(ph) + int64_t(merge) - 1) / int64_t(merge);
    unfold_merge_t_k<<<checked_grid_1d(nx * ny, 256, "vis_unfold_merge"), 256, 0, s>>>(x, out, ph, pw, d, merge, int(nx));
    check_launch("vis_unfold_merge");
}
void vis_assemble_ds41(const float * grid, const float * img_start, const float * image_newline, const float * img_end,
                       float * out, int nx, int ny, int proj, cudaStream_t s) {
    if (nx <= 0 || ny <= 0 || proj <= 0) return;
    const int64_t n_out = int64_t(ny) * (int64_t(nx) + 1) + 2;
    assemble_ds41_k<<<checked_grid_1d(n_out, 256, "vis_assemble_ds41"), 256, 0, s>>>(
        grid, img_start, image_newline, img_end, out, nx, ny, proj);
    check_launch("vis_assemble_ds41");
}
void vis_assemble_pixtral(const float * grid, const float * img_break, const float * img_end,
                          float * out, int nx, int ny, int proj, cudaStream_t s) {
    if (nx <= 0 || ny <= 0 || proj <= 0) return;
    const int64_t n_out = int64_t(ny) * (int64_t(nx) + 1) - (img_end ? 0 : 1);
    if (n_out <= 0) return;
    assemble_pixtral_k<<<checked_grid_1d(n_out, 256, "vis_assemble_pixtral"), 256, 0, s>>>(
        grid, img_break, img_end, out, nx, ny, proj);
    check_launch("vis_assemble_pixtral");
}
void mm_scatter(__nv_bfloat16 * x, const int * tab, int n, const __nv_bfloat16 * img, int h, cudaStream_t s) {
    if (n <= 0 || h <= 0) return;
    scatter_k<<<checked_grid_1d(n, 256, "mm_scatter"), 256, 0, s>>>(x, tab, img, h);
    check_launch("mm_scatter");
}
void vis_softmax_rows(float * s, int rows, int cols, cudaStream_t st) {
    if (rows <= 0 || cols <= 0) return;
    softmax_k<<<checked_grid_1d(rows, 256, "vis_softmax_rows"), 256, 0, st>>>(s, cols);
    check_launch("vis_softmax_rows");
}

void vis_rms_norm_16(const float * x, const float * w, void * y16, int n, int d, float eps, bool bf16, cudaStream_t s) {
    if (n <= 0 || d <= 0) return;
    const unsigned gx = checked_grid_1d(n, 256, "vis_rms_norm_16");
    if (bf16) rms_norm_t_k<<<gx, 256, 0, s>>>(x, w, static_cast<__nv_bfloat16 *>(y16), d, eps);
    else rms_norm_t_k<<<gx, 256, 0, s>>>(x, w, static_cast<__half *>(y16), d, eps);
    check_launch("vis_rms_norm_16");
}

void vis_swiglu_16(void * gate16, const void * up16, int64_t n, bool bf16, cudaStream_t s) {
    if (n <= 0) return;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(gate16) | reinterpret_cast<uintptr_t>(up16)) & 15u) == 0;
    const int64_t work = aligned16 ? ((n - 1) / 8 + 1) : n;
    const unsigned gx = grid_capped_256(work);
    if (bf16) {
        swiglu_16_k<<<gx, 256, 0, s>>>(static_cast<__nv_bfloat16 *>(gate16),
                                       static_cast<const __nv_bfloat16 *>(up16), n, aligned16);
    } else {
        swiglu_16_k<<<gx, 256, 0, s>>>(static_cast<__half *>(gate16),
                                       static_cast<const __half *>(up16), n, aligned16);
    }
    check_launch("vis_swiglu_16");
}

void vis_rope_pixtral_16(void * qkv16, const int * pos, int n, int heads, int hd, int ld, float base, bool bf16,
                         cudaStream_t s) {
    if (n <= 0 || heads <= 0 || hd <= 0) return;
    const float neg_log2_base_over_hd = -std::log2(base) / float(hd);
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(qkv16) & 3u) == 0) && ((hd & 1) == 0) && ((ld & 1) == 0);
    const unsigned gx = checked_grid_1d(n, 256, "vis_rope_pixtral_16");
    if (bf16) {
        rope_pixtral_16_k<<<gx, 256, 0, s>>>(static_cast<__nv_bfloat16 *>(qkv16), pos, heads, hd, ld,
                                             neg_log2_base_over_hd, aligned4);
    } else {
        rope_pixtral_16_k<<<gx, 256, 0, s>>>(static_cast<__half *>(qkv16), pos, heads, hd, ld,
                                             neg_log2_base_over_hd, aligned4);
    }
    check_launch("vis_rope_pixtral_16");
}

void vis_unfold_merge_16(const float * x, void * out16, int ph, int pw, int d, int merge, bool bf16, cudaStream_t s) {
    if (ph <= 0 || pw <= 0 || d <= 0 || merge <= 0) return;
    const int64_t nx = (int64_t(pw) + int64_t(merge) - 1) / int64_t(merge);
    const int64_t ny = (int64_t(ph) + int64_t(merge) - 1) / int64_t(merge);
    const unsigned gx = checked_grid_1d(nx * ny, 256, "vis_unfold_merge_16");
    if (bf16) unfold_merge_t_k<<<gx, 256, 0, s>>>(x, static_cast<__nv_bfloat16 *>(out16), ph, pw, d, merge, int(nx));
    else unfold_merge_t_k<<<gx, 256, 0, s>>>(x, static_cast<__half *>(out16), ph, pw, d, merge, int(nx));
    check_launch("vis_unfold_merge_16");
}

void vis_flash_attn_16(const void * qkv16, void * out16, int n, int heads, int hd, float scale, bool bf16,
                       cudaStream_t s) {
    if (n <= 0 || heads <= 0 || hd <= 0) return;
    if (heads > 65535) throw std::invalid_argument("vis_flash_attn_16: heads exceeds grid.y limit (65535)");
    if (bf16 && hd == 128 &&
        vis_flash_attn_bf16_128_tc(static_cast<const __nv_bfloat16 *>(qkv16),
                                   static_cast<__nv_bfloat16 *>(out16), n, heads, scale, s)) {
        return;
    }
    const unsigned gx = checked_grid_1d((int64_t(n) + 3) / 4, 128, "vis_flash_attn_16");
    const dim3 grid(gx, unsigned(heads));
    if (bf16) {
        flash_attn_generic_k<<<grid, 128, 0, s>>>(static_cast<const __nv_bfloat16 *>(qkv16),
                                                  static_cast<__nv_bfloat16 *>(out16), n, heads, hd, scale);
    } else {
        flash_attn_generic_k<<<grid, 128, 0, s>>>(static_cast<const __half *>(qkv16),
                                                  static_cast<__half *>(out16), n, heads, hd, scale);
    }
    check_launch("vis_flash_attn_16");
}

}  // namespace tqllm_cuda
