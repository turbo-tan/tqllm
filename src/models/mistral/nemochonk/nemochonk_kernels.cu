#include "nemochonk_kernels.cuh"

#include <cmath>
#include <cstdint>

namespace tqllm::nemochonk_cuda {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float block_sum(float v, float * smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float out = 0.0f;
    if (warp == 0) {
        out = (lane < n_warps) ? smem[lane] : 0.0f;
        out = warp_sum(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float clamped_relu_sqr_dev(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    const float c = (clamp_scale > 0.0f) ? (clamp_scale * tanhf(x / clamp_scale)) : x;
    return c * c;
}

__global__ void hc_init_streams_k(const float * __restrict__ emb, float * __restrict__ streams,
                                  int hc_mult, int hidden, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n * hidden;
    if (idx >= total) return;
    const int t = idx / hidden;
    const int d = idx - t * hidden;
    const float v = emb[idx];
    float * dst = streams + size_t(t) * size_t(hc_mult) * size_t(hidden) + d;
    for (int s = 0; s < hc_mult; ++s) {
        dst[size_t(s) * size_t(hidden)] = v;
    }
}

__global__ void hc_read_rmsnorm_k(const float * __restrict__ streams, const float * __restrict__ w_read,
                                  const float * __restrict__ norm_w, float * __restrict__ out_f32,
                                  __half * __restrict__ out_h, int hc_mult, int hidden, float eps) {
    const int t = blockIdx.x;
    const float * st = streams + size_t(t) * size_t(hc_mult) * size_t(hidden);
    float * yt = out_f32 + size_t(t) * size_t(hidden);
    __half * yh = out_h ? (out_h + size_t(t) * size_t(hidden)) : nullptr;

    // Cache w_read (typically hc_mult == 3) in registers
    float wr0 = hc_mult > 0 ? w_read[0] : 0.0f;
    float wr1 = hc_mult > 1 ? w_read[1] : 0.0f;
    float wr2 = hc_mult > 2 ? w_read[2] : 0.0f;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        float acc = 0.0f;
        if (hc_mult == 3) {
            acc = wr0 * st[d] + wr1 * st[hidden + d] + wr2 * st[2 * hidden + d];
        } else {
            for (int s = 0; s < hc_mult; ++s) acc += w_read[s] * st[size_t(s) * size_t(hidden) + d];
        }
        yt[d] = acc;
        ss += acc * acc;
    }
    __shared__ float smem[32];
    const float total_ss = block_sum(ss, smem);
    const float inv = rsqrtf(total_ss / float(hidden) + eps);
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float v = yt[d] * inv * norm_w[d];
        yt[d] = v;
        if (yh) yh[d] = __float2half(v);
    }
}

__global__ void hc_write_inplace_k(float * __restrict__ streams, const float * __restrict__ update,
                                   const float * __restrict__ mix, const float * __restrict__ w_write,
                                   int hc_mult, int hidden, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n * hidden;
    if (idx >= total) return;
    const int t = idx / hidden;
    const int d = idx - t * hidden;
    float * st = streams + size_t(t) * size_t(hc_mult) * size_t(hidden) + d;
    const float u = update[idx];

    if (hc_mult == 3) {
        const float s0 = st[0];
        const float s1 = st[hidden];
        const float s2 = st[2 * hidden];
        const float n0 = mix[0] * s0 + mix[1] * s1 + mix[2] * s2 + w_write[0] * u;
        const float n1 = mix[3] * s0 + mix[4] * s1 + mix[5] * s2 + w_write[1] * u;
        const float n2 = mix[6] * s0 + mix[7] * s1 + mix[8] * s2 + w_write[2] * u;
        st[0] = n0;
        st[hidden] = n1;
        st[2 * hidden] = n2;
    } else {
        float vals[8];
        for (int s = 0; s < hc_mult; ++s) vals[s] = st[size_t(s) * size_t(hidden)];
        for (int s = 0; s < hc_mult; ++s) {
            float acc = w_write[s] * u;
            for (int k = 0; k < hc_mult; ++k) acc += mix[s * hc_mult + k] * vals[k];
            st[size_t(s) * size_t(hidden)] = acc;
        }
    }
}

__global__ void layernorm_f32_k(const float * __restrict__ x, const float * __restrict__ w,
                                const float * __restrict__ b, float * __restrict__ out_f32,
                                __half * __restrict__ out_h, int dim, float eps) {
    const int t = blockIdx.x;
    const float * xt = x + size_t(t) * size_t(dim);
    float * yt = out_f32 + size_t(t) * size_t(dim);
    __half * yh = out_h ? (out_h + size_t(t) * size_t(dim)) : nullptr;

    float sum = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) sum += xt[d];
    __shared__ float smem[32];
    const float mean = block_sum(sum, smem) / float(dim);

    float var = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const float diff = xt[d] - mean;
        var += diff * diff;
    }
    const float inv = rsqrtf(block_sum(var, smem) / float(dim) + eps);

    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const float v = (xt[d] - mean) * inv * w[d] + b[d];
        yt[d] = v;
        if (yh) yh[d] = __float2half(v);
    }
}

__global__ void clamped_relu_sqr_f32_k(const float * __restrict__ in, float * __restrict__ out_f32,
                                       __half * __restrict__ out_h, int count, float clamp_scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float v = clamped_relu_sqr_dev(in[i], clamp_scale);
    if (out_f32) out_f32[i] = v;
    if (out_h) out_h[i] = __float2half(v);
}

__global__ void clamped_relu_sqr_bf16_to_half_k(const __nv_bfloat16 * __restrict__ in, __half * __restrict__ out,
                                                int count, float clamp_scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float v = clamped_relu_sqr_dev(__bfloat162float(in[i]), clamp_scale);
    out[i] = __float2half(v);
}

__global__ void f32_to_bf16_k(const float * __restrict__ src, __nv_bfloat16 * __restrict__ dst, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void add_f32_k(const float * __restrict__ a, const float * __restrict__ b, float * __restrict__ out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    out[i] = a[i] + b[i];
}

__global__ void scatter_rows_bf16_k(const __nv_bfloat16 * __restrict__ src, const int * __restrict__ dst_idx,
                                    __nv_bfloat16 * __restrict__ dst, int count, int width) {
    const int r = blockIdx.y;
    if (r >= count) return;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= width) return;
    const int out_r = dst_idx[r];
    if (out_r < 0) return;
    dst[size_t(out_r) * size_t(width) + d] = src[size_t(r) * size_t(width) + d];
}

__global__ void split_2_f32_k(const float * __restrict__ src, float * __restrict__ d0, int w0,
                              float * __restrict__ d1, int w1, int n) {
    const int stride = w0 + w1;
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n || i >= stride) return;
    const float v = src[size_t(t) * size_t(stride) + size_t(i)];
    if (i < w0) d0[size_t(t) * size_t(w0) + size_t(i)] = v;
    else d1[size_t(t) * size_t(w1) + size_t(i - w0)] = v;
}

__global__ void split_5_f32_k(const float * __restrict__ src,
                              float * __restrict__ d0, int w0, float * __restrict__ d1, int w1,
                              float * __restrict__ d2, int w2, float * __restrict__ d3, int w3,
                              float * __restrict__ d4, int w4, int n) {
    const int o1 = w0, o2 = o1 + w1, o3 = o2 + w2, o4 = o3 + w3, stride = o4 + w4;
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n || i >= stride) return;
    const float v = src[size_t(t) * size_t(stride) + size_t(i)];
    if (i < o1) d0[size_t(t) * size_t(w0) + size_t(i)] = v;
    else if (i < o2) d1[size_t(t) * size_t(w1) + size_t(i - o1)] = v;
    else if (i < o3) d2[size_t(t) * size_t(w2) + size_t(i - o2)] = v;
    else if (i < o4) d3[size_t(t) * size_t(w3) + size_t(i - o3)] = v;
    else d4[size_t(t) * size_t(w4) + size_t(i - o4)] = v;
}

__global__ void split_6_f32_k(const float * __restrict__ src,
                              float * __restrict__ d0, int w0, float * __restrict__ d1, int w1,
                              float * __restrict__ d2, int w2, float * __restrict__ d3, int w3,
                              float * __restrict__ d4, int w4, float * __restrict__ d5, int w5, int n) {
    const int o1 = w0, o2 = o1 + w1, o3 = o2 + w2, o4 = o3 + w3, o5 = o4 + w4, stride = o5 + w5;
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n || i >= stride) return;
    const float v = src[size_t(t) * size_t(stride) + size_t(i)];
    if (i < o1) d0[size_t(t) * size_t(w0) + size_t(i)] = v;
    else if (i < o2) d1[size_t(t) * size_t(w1) + size_t(i - o1)] = v;
    else if (i < o3) d2[size_t(t) * size_t(w2) + size_t(i - o2)] = v;
    else if (i < o4) d3[size_t(t) * size_t(w3) + size_t(i - o3)] = v;
    else if (i < o5) d4[size_t(t) * size_t(w4) + size_t(i - o4)] = v;
    else d5[size_t(t) * size_t(w5) + size_t(i - o5)] = v;
}

// Grid: (2 * n), where blockIdx.x == 2*t handles e[t] -> [0..H-1] and 2*t+1 handles h[t] -> [H..2H-1].
__global__ void rmsnorm_concat_f32_k(const float * __restrict__ e, const float * __restrict__ norm_e,
                                     const float * __restrict__ h, const float * __restrict__ norm_h,
                                     float * __restrict__ out_f32, __half * __restrict__ out_h,
                                     int hidden, float eps) {
    const int t = blockIdx.x >> 1;
    const int side = blockIdx.x & 1;
    const float * src = (side == 0 ? e : h) + size_t(t) * size_t(hidden);
    const float * nw = (side == 0 ? norm_e : norm_h);
    const size_t dst_off = size_t(t) * size_t(2 * hidden) + size_t(side) * size_t(hidden);
    float * yf = out_f32 + dst_off;
    __half * yh = out_h ? (out_h + dst_off) : nullptr;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float v = src[d];
        ss += v * v;
    }
    __shared__ float smem[32];
    const float inv = rsqrtf(block_sum(ss, smem) / float(hidden) + eps);
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float v = src[d] * inv * nw[d];
        yf[d] = v;
        if (yh) yh[d] = __float2half(v);
    }
}

__global__ void add_rmsnorm_f32_k(const float * __restrict__ a, const float * __restrict__ b,
                                  const float * __restrict__ norm_w,
                                  float * __restrict__ sum_out, float * __restrict__ norm_f32,
                                  __half * __restrict__ norm_h, int hidden, float eps) {
    const int t = blockIdx.x;
    const size_t off = size_t(t) * size_t(hidden);
    const float * at = a + off;
    const float * bt = b + off;
    float * st = sum_out ? (sum_out + off) : nullptr;
    float * nf = norm_f32 + off;
    __half * nh = norm_h ? (norm_h + off) : nullptr;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float v = at[d] + bt[d];
        if (st) st[d] = v;
        nf[d] = v;
        ss += v * v;
    }
    __shared__ float smem[32];
    const float inv = rsqrtf(block_sum(ss, smem) / float(hidden) + eps);
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float v = nf[d] * inv * norm_w[d];
        nf[d] = v;
        if (nh) nh[d] = __float2half(v);
    }
}

// Single-block-per-token exact top-K router (handles up to 2048 experts, typical E = 512, K = 10).
__global__ void router_topk_k(const float * __restrict__ logits, const float * __restrict__ bias,
                              int * __restrict__ top_ids, float * __restrict__ top_weights,
                              int n_expert, int top_k, bool norm_weights, float routed_scale,
                              bool bias_on_logits) {
    const int t = blockIdx.x;
    const float * lt = logits + size_t(t) * size_t(n_expert);
    extern __shared__ float sh[];
    float * s_probs = sh;                // [n_expert]
    float * s_sel = sh + n_expert;       // [n_expert]

    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) {
        const float l = lt[e];
        const float p = 1.0f / (1.0f + expf(-l));
        const float b = bias ? bias[e] : 0.0f;
        s_probs[e] = p;
        s_sel[e] = (bias_on_logits ? l : p) + b;
    }
    __syncthreads();

    __shared__ float w_best_val[32];
    __shared__ int w_best_idx[32];
    __shared__ int picked_ids[64];
    __shared__ float picked_probs[64];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;

    for (int k = 0; k < top_k; ++k) {
        float best_v = -3.402823466e+38f;
        int best_i = n_expert;
        for (int e = threadIdx.x; e < n_expert; e += blockDim.x) {
            const float v = s_sel[e];
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
        // Warp-level argmax with deterministic smaller-index tie break
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            const int oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            w_best_val[warp] = best_v;
            w_best_idx[warp] = best_i;
        }
        __syncthreads();
        if (warp == 0) {
            float bv = (lane < n_warps) ? w_best_val[lane] : -3.402823466e+38f;
            int bi = (lane < n_warps) ? w_best_idx[lane] : n_expert;
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int oi = __shfl_down_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                picked_ids[k] = bi;
                picked_probs[k] = s_probs[bi];
                s_sel[bi] = -3.402823466e+38f;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) wsum += picked_probs[k];
        const float inv = (norm_weights && wsum > 1e-20f) ? (1.0f / wsum) : 1.0f;
        int * out_ids = top_ids + size_t(t) * size_t(top_k);
        float * out_w = top_weights + size_t(t) * size_t(top_k);
        for (int k = 0; k < top_k; ++k) {
            out_ids[k] = picked_ids[k];
            out_w[k] = picked_probs[k] * inv * routed_scale;
        }
    }
}

template <typename T>
__device__ __forceinline__ float load_f32(T v);

template <>
__device__ __forceinline__ float load_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float load_f32<float>(float v) {
    return v;
}

template <typename T>
__global__ void moe_combine_rmsnorm_k(const T * __restrict__ routed_lat, const float * __restrict__ weights,
                                      const float * __restrict__ norm_w, float * __restrict__ out_f32,
                                      __half * __restrict__ out_h, int top_k, int latent_dim, float eps) {
    const int t = blockIdx.x;
    const T * base = routed_lat + size_t(t) * size_t(top_k) * size_t(latent_dim);
    const float * wt = weights + size_t(t) * size_t(top_k);
    float * yt = out_f32 + size_t(t) * size_t(latent_dim);
    __half * yh = out_h ? (out_h + size_t(t) * size_t(latent_dim)) : nullptr;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < latent_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            acc += wt[k] * load_f32<T>(base[size_t(k) * size_t(latent_dim) + d]);
        }
        yt[d] = acc;
        ss += acc * acc;
    }
    __shared__ float smem[32];
    const float total_ss = block_sum(ss, smem);
    const float inv = rsqrtf(total_ss / float(latent_dim) + eps);
    for (int d = threadIdx.x; d < latent_dim; d += blockDim.x) {
        const float v = yt[d] * inv * norm_w[d];
        yt[d] = v;
        if (yh) yh[d] = __float2half(v);
    }
}

}  // namespace

void hc_init_streams(const float * emb, float * streams, int hc_mult, int hidden, int n, cudaStream_t s) {
    if (n <= 0 || hidden <= 0) return;
    const int total = n * hidden;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    hc_init_streams_k<<<blocks, threads, 0, s>>>(emb, streams, hc_mult, hidden, n);
}

void hc_read_rmsnorm(const float * streams, const float * w_read, const float * norm_w,
                     float * out_f32, __half * out_h, int hc_mult, int hidden, float eps, int n, cudaStream_t s) {
    if (n <= 0 || hidden <= 0) return;
    const int threads = (hidden >= 512) ? 256 : 128;
    hc_read_rmsnorm_k<<<n, threads, 0, s>>>(streams, w_read, norm_w, out_f32, out_h, hc_mult, hidden, eps);
}

void hc_write_inplace(float * streams, const float * update, const float * mix, const float * w_write,
                      int hc_mult, int hidden, int n, cudaStream_t s) {
    if (n <= 0 || hidden <= 0) return;
    const int total = n * hidden;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    hc_write_inplace_k<<<blocks, threads, 0, s>>>(streams, update, mix, w_write, hc_mult, hidden, n);
}

void layernorm_f32(const float * x, const float * w, const float * b,
                   float * out_f32, __half * out_h, int dim, float eps, int n, cudaStream_t s) {
    if (n <= 0 || dim <= 0) return;
    const int threads = (dim >= 512) ? 256 : 128;
    layernorm_f32_k<<<n, threads, 0, s>>>(x, w, b, out_f32, out_h, dim, eps);
}

void clamped_relu_sqr_f32(const float * in, float * out_f32, __half * out_h,
                          int count, float clamp_scale, cudaStream_t s) {
    if (count <= 0) return;
    const int threads = 256;
    const int blocks = (count + threads - 1) / threads;
    clamped_relu_sqr_f32_k<<<blocks, threads, 0, s>>>(in, out_f32, out_h, count, clamp_scale);
}

void clamped_relu_sqr_bf16_to_half(const __nv_bfloat16 * in, __half * out,
                                   int count, float clamp_scale, cudaStream_t s) {
    if (count <= 0) return;
    const int threads = 256;
    const int blocks = (count + threads - 1) / threads;
    clamped_relu_sqr_bf16_to_half_k<<<blocks, threads, 0, s>>>(in, out, count, clamp_scale);
}

void f32_to_bf16(const float * src, __nv_bfloat16 * dst, int count, cudaStream_t s) {
    if (count <= 0) return;
    const int threads = 256;
    const int blocks = (count + threads - 1) / threads;
    f32_to_bf16_k<<<blocks, threads, 0, s>>>(src, dst, count);
}

void add_f32(const float * a, const float * b, float * out, int count, cudaStream_t s) {
    if (count <= 0) return;
    const int threads = 256;
    const int blocks = (count + threads - 1) / threads;
    add_f32_k<<<blocks, threads, 0, s>>>(a, b, out, count);
}

void scatter_rows_bf16(const __nv_bfloat16 * src, const int * dst_idx, __nv_bfloat16 * dst,
                       int count, int width, cudaStream_t s) {
    if (count <= 0 || width <= 0) return;
    const int threads = 256;
    const dim3 grid((width + threads - 1) / threads, count);
    scatter_rows_bf16_k<<<grid, threads, 0, s>>>(src, dst_idx, dst, count, width);
}

void split_2_f32(const float * src, float * d0, int w0, float * d1, int w1, int n, cudaStream_t s) {
    const int stride = w0 + w1;
    if (n <= 0 || stride <= 0) return;
    const int threads = 256;
    const dim3 grid((stride + threads - 1) / threads, n);
    split_2_f32_k<<<grid, threads, 0, s>>>(src, d0, w0, d1, w1, n);
}

void split_5_f32(const float * src, float * d0, int w0, float * d1, int w1, float * d2, int w2,
                 float * d3, int w3, float * d4, int w4, int n, cudaStream_t s) {
    const int stride = w0 + w1 + w2 + w3 + w4;
    if (n <= 0 || stride <= 0) return;
    const int threads = 256;
    const dim3 grid((stride + threads - 1) / threads, n);
    split_5_f32_k<<<grid, threads, 0, s>>>(src, d0, w0, d1, w1, d2, w2, d3, w3, d4, w4, n);
}

void split_6_f32(const float * src, float * d0, int w0, float * d1, int w1, float * d2, int w2,
                 float * d3, int w3, float * d4, int w4, float * d5, int w5, int n, cudaStream_t s) {
    const int stride = w0 + w1 + w2 + w3 + w4 + w5;
    if (n <= 0 || stride <= 0) return;
    const int threads = 256;
    const dim3 grid((stride + threads - 1) / threads, n);
    split_6_f32_k<<<grid, threads, 0, s>>>(src, d0, w0, d1, w1, d2, w2, d3, w3, d4, w4, d5, w5, n);
}

void rmsnorm_concat_f32(const float * e, const float * norm_e, const float * h, const float * norm_h,
                        float * out_f32, __half * out_h, int hidden, float eps, int n, cudaStream_t s) {
    if (n <= 0 || hidden <= 0) return;
    const int threads = (hidden >= 512) ? 256 : 128;
    rmsnorm_concat_f32_k<<<2 * n, threads, 0, s>>>(e, norm_e, h, norm_h, out_f32, out_h, hidden, eps);
}

void add_rmsnorm_f32(const float * a, const float * b, const float * norm_w,
                     float * sum_out, float * norm_f32, __half * norm_h,
                     int hidden, float eps, int n, cudaStream_t s) {
    if (n <= 0 || hidden <= 0) return;
    const int threads = (hidden >= 512) ? 256 : 128;
    add_rmsnorm_f32_k<<<n, threads, 0, s>>>(a, b, norm_w, sum_out, norm_f32, norm_h, hidden, eps);
}

void router_topk(const float * logits, const float * bias, int * top_ids, float * top_weights,
                 int n_expert, int top_k, bool norm_weights, float routed_scale,
                 bool bias_on_logits, int n, cudaStream_t s) {
    if (n <= 0 || n_expert <= 0 || top_k <= 0) return;
    const int threads = (n_expert >= 256) ? 256 : 128;
    const size_t smem_bytes = size_t(2 * n_expert) * sizeof(float);
    router_topk_k<<<n, threads, smem_bytes, s>>>(logits, bias, top_ids, top_weights, n_expert, top_k,
                                                 norm_weights, routed_scale, bias_on_logits);
}

void moe_combine_rmsnorm_bf16(const __nv_bfloat16 * routed_lat, const float * weights, const float * norm_w,
                              float * out_f32, __half * out_h, int top_k, int latent_dim, float eps,
                              int n, cudaStream_t s) {
    if (n <= 0 || latent_dim <= 0) return;
    const int threads = (latent_dim >= 512) ? 256 : 128;
    moe_combine_rmsnorm_k<__nv_bfloat16><<<n, threads, 0, s>>>(routed_lat, weights, norm_w, out_f32, out_h,
                                                               top_k, latent_dim, eps);
}

void moe_combine_rmsnorm_f32(const float * routed_lat, const float * weights, const float * norm_w,
                             float * out_f32, __half * out_h, int top_k, int latent_dim, float eps,
                             int n, cudaStream_t s) {
    if (n <= 0 || latent_dim <= 0) return;
    const int threads = (latent_dim >= 512) ? 256 : 128;
    moe_combine_rmsnorm_k<float><<<n, threads, 0, s>>>(routed_lat, weights, norm_w, out_f32, out_h,
                                                       top_k, latent_dim, eps);
}

}  // namespace tqllm::nemochonk_cuda
