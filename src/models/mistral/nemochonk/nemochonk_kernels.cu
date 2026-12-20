#include "nemochonk_kernels.cuh"
#include "common_kernels.cuh"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace tqllm::nemochonk_cuda {
namespace {

using tqllm_cuda::common::block_sum;

void check_launch(const char * what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemochonk: ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float clamped_relu_sqr_dev(float x, float clamp_scale) {
    if (!(x > 0.0f)) return 0.0f;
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
                                  __half * __restrict__ out_h, float * __restrict__ raw_out,
                                  int hidden, float eps) {
    const int t = blockIdx.x;
    const float * st = streams + size_t(t) * 3u * size_t(hidden);
    float * yt = out_f32 ? (out_f32 + size_t(t) * size_t(hidden)) : nullptr;
    __half * yh = out_h ? (out_h + size_t(t) * size_t(hidden)) : nullptr;
    float * rt = raw_out ? (raw_out + size_t(t) * size_t(hidden)) : nullptr;

    const float wr0 = w_read[0], wr1 = w_read[1], wr2 = w_read[2];
    float ss = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float acc = wr0 * st[d] + wr1 * st[hidden + d] + wr2 * st[2 * hidden + d];
        if (rt) rt[d] = acc;
        if (yt) yt[d] = acc;
        ss += acc * acc;
    }
    if (!norm_w || (!yt && !yh)) return;
    __shared__ float smem[32];
    const float total_ss = block_sum(ss, smem);
    const float inv = rsqrtf(total_ss / float(hidden) + eps);
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float raw = yt ? yt[d] : (rt ? rt[d] : (wr0 * st[d] + wr1 * st[hidden + d] + wr2 * st[2 * hidden + d]));
        const float v = raw * inv * norm_w[d];
        if (yt) yt[d] = v;
        if (yh) yh[d] = __float2half(v);
    }
}

__global__ void mtp_cat_norms_f32_k(const float * __restrict__ emb, const float * __restrict__ h,
                                    const float * __restrict__ enorm_w, const float * __restrict__ hnorm_w,
                                    float * __restrict__ out_f32, __half * __restrict__ out_h,
                                    int hidden, float eps, bool h_first) {
    const int t = blockIdx.x;
    const float * et = emb + size_t(t) * size_t(hidden);
    const float * ht = h + size_t(t) * size_t(hidden);
    float * yt = out_f32 + size_t(t) * 2u * size_t(hidden);
    __half * yh = out_h ? (out_h + size_t(t) * 2u * size_t(hidden)) : nullptr;

    float sse = 0.0f, ssh = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float ev = et[d], hv = ht[d];
        sse += ev * ev;
        ssh += hv * hv;
    }
    __shared__ float smem[32];
    const float inv_e = rsqrtf(block_sum(sse, smem) / float(hidden) + eps);
    const float inv_h = rsqrtf(block_sum(ssh, smem) / float(hidden) + eps);
    const int off_e = h_first ? hidden : 0;
    const int off_h = h_first ? 0 : hidden;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float ve = et[d] * inv_e * enorm_w[d];
        const float vh = ht[d] * inv_h * hnorm_w[d];
        yt[off_e + d] = ve;
        yt[off_h + d] = vh;
        if (yh) {
            yh[off_e + d] = __float2half(ve);
            yh[off_h + d] = __float2half(vh);
        }
    }
}

__global__ void hc_write_inplace_k(float * __restrict__ streams, const float * __restrict__ update,
                                   const float * __restrict__ mix, const float * __restrict__ w_write,
                                   int hidden, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n * hidden;
    if (idx >= total) return;
    const int t = idx / hidden;
    const int d = idx - t * hidden;
    float * st = streams + size_t(t) * 3u * size_t(hidden) + d;
    const float u = update[idx];

    const float s0 = st[0];
    const float s1 = st[hidden];
    const float s2 = st[2 * hidden];
    st[0]          = mix[0] * s0 + mix[1] * s1 + mix[2] * s2 + w_write[0] * u;
    st[hidden]     = mix[3] * s0 + mix[4] * s1 + mix[5] * s2 + w_write[1] * u;
    st[2 * hidden] = mix[6] * s0 + mix[7] * s1 + mix[8] * s2 + w_write[2] * u;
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

__global__ void clamped_relu_sqr_f32_k(const float * in, float * out_f32,
                                       __half * __restrict__ out_h, int count, float clamp_scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float v = clamped_relu_sqr_dev(in[i], clamp_scale);
    if (out_f32) out_f32[i] = v;
    if (out_h) out_h[i] = __float2half(v);
}

__global__ void clamped_relu_sqr_bf16_to_half_k(const __nv_bfloat16 * in, __half * out,
                                                int count, float clamp_scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float v = clamped_relu_sqr_dev(__bfloat162float(in[i]), clamp_scale);
    out[i] = __float2half(v);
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

__global__ void gather_rows_h_k(const __half * __restrict__ src, const int * __restrict__ src_idx,
                                __half * __restrict__ dst, int count, int width) {
    const int r = blockIdx.y;
    if (r >= count) return;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= width) return;
    const int in_r = src_idx[r];
    dst[size_t(r) * size_t(width) + size_t(d)] = (in_r >= 0) ? src[size_t(in_r) * size_t(width) + size_t(d)] : __float2half(0.0f);
}

__global__ void weighted_scatter_add_bf16_f32_k(const __nv_bfloat16 * __restrict__ src,
                                                const int * __restrict__ asg_idx,
                                                const float * __restrict__ weights,
                                                float * __restrict__ dst, int count, int width, int top_k) {
    const int r = blockIdx.y;
    if (r >= count) return;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= width) return;
    const int a = asg_idx[r];
    if (a < 0) return;
    const int tok = a / top_k;
    const float w = weights[a];
    const float v = __bfloat162float(src[size_t(r) * size_t(width) + size_t(d)]);
    atomicAdd(&dst[size_t(tok) * size_t(width) + size_t(d)], w * v);
}

template <int N>
struct SplitPlan {
    float * dst[N];
    int width[N];
    int off[N + 1];
};

template <int N>
__global__ void split_n_f32_k(const float * __restrict__ src, SplitPlan<N> plan, int n) {
    const int stride = plan.off[N];
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n || i >= stride) return;
    const float v = src[size_t(t) * size_t(stride) + size_t(i)];
#pragma unroll
    for (int k = 0; k < N; ++k) {
        if (i < plan.off[k + 1]) {
            plan.dst[k][size_t(t) * size_t(plan.width[k]) + size_t(i - plan.off[k])] = v;
            return;
        }
    }
}

template <int N>
void launch_split_n(const float * src, const SplitPlan<N> & plan, int n, cudaStream_t s) {
    const int stride = plan.off[N];
    if (n <= 0 || stride <= 0) return;
    const int threads = 256;
    const dim3 grid((stride + threads - 1) / threads, n);
    split_n_f32_k<N><<<grid, threads, 0, s>>>(src, plan, n);
    check_launch("split_n_f32");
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

__device__ __forceinline__ float scaled_exp_diff(float diff_nonpos, float inv_temp) {
    if (diff_nonpos >= 0.0f) return 1.0f;
    if (isinf(inv_temp)) return 0.0f;
    return expf(diff_nonpos * inv_temp);
}

__device__ __forceinline__ void combine_online_argmax(float & vA, int & iA, float & lA,
                                                      float vB, int iB, float lB, float inv_temp) {
    if (iB < 0) return;
    if (iA < 0) {
        vA = vB; iA = iB; lA = lB;
        return;
    }
    if (vB > vA || (vB == vA && iB < iA)) {
        lA = lA * scaled_exp_diff(vA - vB, inv_temp) + lB;
        vA = vB;
        iA = iB;
    } else {
        lA += lB * scaled_exp_diff(vB - vA, inv_temp);
    }
}

__device__ __forceinline__ void block_online_argmax(float & bv, int & bi, float & ls, float inv_temp) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        const float ol = __shfl_xor_sync(0xffffffffu, ls, o);
        combine_online_argmax(bv, bi, ls, ov, oi, ol, inv_temp);
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ float sl[32];
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
        sl[warp] = ls;
    }
    __syncthreads();
    if (warp == 0) {
        bv = sv[lane];
        bi = si[lane];
        ls = sl[lane];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            const float ol = __shfl_xor_sync(0xffffffffu, ls, o);
            combine_online_argmax(bv, bi, ls, ov, oi, ol, inv_temp);
        }
    }
}

__global__ void __launch_bounds__(1024) argmax_top1_prob_k(const float * __restrict__ logits, int vocab,
                                                           int * __restrict__ out_id, float * __restrict__ out_prob) {
    float bv = -INFINITY;
    int bi = -1;
    float ls = 0.0f;
    for (int i = threadIdx.x; i < vocab; i += 1024) {
        const float v = logits[i];
        if (!isfinite(v)) continue;
        if (bi < 0) {
            bv = v; bi = i; ls = 1.0f;
        } else if (v > bv) {
            ls = ls * expf(bv - v) + 1.0f;
            bv = v; bi = i;
        } else {
            ls += expf(v - bv);
        }
    }
    block_online_argmax(bv, bi, ls, 1.0f);
    if (threadIdx.x == 0) {
        out_id[0] = bi;
        out_prob[0] = (bi >= 0 && ls > 0.0f) ? (1.0f / ls) : 0.0f;
    }
}

__global__ void __launch_bounds__(1024) token_softmax_prob_k(const float * __restrict__ logits, int vocab,
                                                             const int * __restrict__ picked_id, float inv_temp,
                                                             float * __restrict__ out_prob) {
    if (!(inv_temp > 0.0f)) {
        if (threadIdx.x == 0) out_prob[0] = 0.0f;
        return;
    }
    float bv = -INFINITY;
    int bi = -1;
    float ls = 0.0f;
    for (int i = threadIdx.x; i < vocab; i += 1024) {
        const float v = logits[i];
        if (!isfinite(v)) continue;
        if (bi < 0) {
            bv = v; bi = i; ls = 1.0f;
        } else if (v > bv) {
            ls = ls * scaled_exp_diff(bv - v, inv_temp) + 1.0f;
            bv = v; bi = i;
        } else {
            ls += scaled_exp_diff(v - bv, inv_temp);
        }
    }
    block_online_argmax(bv, bi, ls, inv_temp);
    if (threadIdx.x == 0) {
        const int pid = picked_id[0];
        float p = 0.0f;
        if (bi >= 0 && ls > 0.0f && pid >= 0 && pid < vocab) {
            const float rv = logits[pid];
            if (isfinite(rv)) p = scaled_exp_diff(rv - bv, inv_temp) / ls;
        }
        out_prob[0] = p;
    }
}

}  // namespace

void hc_init_streams(const float * emb, float * streams, int hc_mult, int hidden, int n, cudaStream_t s) {
    if (n <= 0 || hidden <= 0) return;
    const int total = n * hidden;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    hc_init_streams_k<<<blocks, threads, 0, s>>>(emb, streams, hc_mult, hidden, n);
    check_launch("hc_init_streams");
}

void hc_read_rmsnorm(const float * streams, const float * w_read, const float * norm_w,
                     float * out_f32, __half * out_h, int hidden, float eps, int n, cudaStream_t s,
                     float * raw_out) {
    if (n <= 0 || hidden <= 0) return;
    const int threads = (hidden >= 512) ? 256 : 128;
    hc_read_rmsnorm_k<<<n, threads, 0, s>>>(streams, w_read, norm_w, out_f32, out_h, raw_out, hidden, eps);
    check_launch("hc_read_rmsnorm");
}

void mtp_cat_norms_f32(const float * emb, const float * h, const float * enorm_w, const float * hnorm_w,
                       float * out_f32, __half * out_h, int hidden, float eps, bool h_first, int n, cudaStream_t s) {
    if (n <= 0 || hidden <= 0) return;
    const int threads = (hidden >= 512) ? 256 : 128;
    mtp_cat_norms_f32_k<<<n, threads, 0, s>>>(emb, h, enorm_w, hnorm_w, out_f32, out_h, hidden, eps, h_first);
    check_launch("mtp_cat_norms_f32");
}

void argmax_top1_prob(const float * logits, int vocab, int * out_id, float * out_prob, cudaStream_t s) {
    if (vocab <= 0 || !logits || !out_id || !out_prob) return;
    argmax_top1_prob_k<<<1, 1024, 0, s>>>(logits, vocab, out_id, out_prob);
    check_launch("argmax_top1_prob");
}

void token_softmax_prob(const float * logits, int vocab, const int * picked_id, float inv_temp,
                        float * out_prob, cudaStream_t s) {
    if (vocab <= 0 || !logits || !picked_id || !out_prob) return;
    token_softmax_prob_k<<<1, 1024, 0, s>>>(logits, vocab, picked_id, inv_temp, out_prob);
    check_launch("token_softmax_prob");
}

void hc_write_inplace(float * streams, const float * update, const float * mix, const float * w_write,
                      int hidden, int n, cudaStream_t s) {
    if (n <= 0 || hidden <= 0) return;
    const int total = n * hidden;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    hc_write_inplace_k<<<blocks, threads, 0, s>>>(streams, update, mix, w_write, hidden, n);
    check_launch("hc_write_inplace");
}

void layernorm_f32(const float * x, const float * w, const float * b,
                   float * out_f32, __half * out_h, int dim, float eps, int n, cudaStream_t s) {
    if (n <= 0 || dim <= 0) return;
    const int threads = (dim >= 512) ? 256 : 128;
    layernorm_f32_k<<<n, threads, 0, s>>>(x, w, b, out_f32, out_h, dim, eps);
    check_launch("layernorm_f32");
}

void clamped_relu_sqr_f32(const float * in, float * out_f32, __half * out_h,
                          int count, float clamp_scale, cudaStream_t s) {
    if (count <= 0) return;
    const int threads = 256;
    const int blocks = (count + threads - 1) / threads;
    clamped_relu_sqr_f32_k<<<blocks, threads, 0, s>>>(in, out_f32, out_h, count, clamp_scale);
    check_launch("clamped_relu_sqr_f32");
}

void clamped_relu_sqr_bf16_to_half(const __nv_bfloat16 * in, __half * out,
                                   int count, float clamp_scale, cudaStream_t s) {
    if (count <= 0) return;
    const int threads = 256;
    const int blocks = (count + threads - 1) / threads;
    clamped_relu_sqr_bf16_to_half_k<<<blocks, threads, 0, s>>>(in, out, count, clamp_scale);
    check_launch("clamped_relu_sqr_bf16_to_half");
}

void scatter_rows_bf16(const __nv_bfloat16 * src, const int * dst_idx, __nv_bfloat16 * dst,
                       int count, int width, cudaStream_t s) {
    if (count <= 0 || width <= 0) return;
    const int threads = 256;
    const dim3 grid((width + threads - 1) / threads, count);
    scatter_rows_bf16_k<<<grid, threads, 0, s>>>(src, dst_idx, dst, count, width);
    check_launch("scatter_rows_bf16");
}

void gather_rows_h(const __half * src, const int * src_idx, __half * dst,
                   int count, int width, cudaStream_t s) {
    if (count <= 0 || width <= 0) return;
    const int threads = 256;
    const dim3 grid((width + threads - 1) / threads, count);
    gather_rows_h_k<<<grid, threads, 0, s>>>(src, src_idx, dst, count, width);
    check_launch("gather_rows_h");
}

void weighted_scatter_add_bf16_f32(const __nv_bfloat16 * src, const int * asg_idx, const float * weights,
                                   float * dst, int count, int width, int top_k, cudaStream_t s) {
    if (count <= 0 || width <= 0 || top_k <= 0) return;
    const int threads = 256;
    const dim3 grid((width + threads - 1) / threads, count);
    weighted_scatter_add_bf16_f32_k<<<grid, threads, 0, s>>>(src, asg_idx, weights, dst, count, width, top_k);
    check_launch("weighted_scatter_add_bf16_f32");
}

void split_2_f32(const float * src, float * d0, int w0, float * d1, int w1, int n, cudaStream_t s) {
    SplitPlan<2> p{{d0, d1}, {w0, w1}, {0, w0, w0 + w1}};
    launch_split_n(src, p, n, s);
}

void split_3_f32(const float * src, float * d0, int w0, float * d1, int w1, float * d2, int w2, int n, cudaStream_t s) {
    const int o1 = w0, o2 = o1 + w1, o3 = o2 + w2;
    SplitPlan<3> p{{d0, d1, d2}, {w0, w1, w2}, {0, o1, o2, o3}};
    launch_split_n(src, p, n, s);
}

void split_4_f32(const float * src, float * d0, int w0, float * d1, int w1, float * d2, int w2,
                 float * d3, int w3, int n, cudaStream_t s) {
    const int o1 = w0, o2 = o1 + w1, o3 = o2 + w2, o4 = o3 + w3;
    SplitPlan<4> p{{d0, d1, d2, d3}, {w0, w1, w2, w3}, {0, o1, o2, o3, o4}};
    launch_split_n(src, p, n, s);
}

void split_5_f32(const float * src, float * d0, int w0, float * d1, int w1, float * d2, int w2,
                 float * d3, int w3, float * d4, int w4, int n, cudaStream_t s) {
    const int o1 = w0, o2 = o1 + w1, o3 = o2 + w2, o4 = o3 + w3, o5 = o4 + w4;
    SplitPlan<5> p{{d0, d1, d2, d3, d4}, {w0, w1, w2, w3, w4}, {0, o1, o2, o3, o4, o5}};
    launch_split_n(src, p, n, s);
}

void split_6_f32(const float * src, float * d0, int w0, float * d1, int w1, float * d2, int w2,
                 float * d3, int w3, float * d4, int w4, float * d5, int w5, int n, cudaStream_t s) {
    const int o1 = w0, o2 = o1 + w1, o3 = o2 + w2, o4 = o3 + w3, o5 = o4 + w4, o6 = o5 + w5;
    SplitPlan<6> p{{d0, d1, d2, d3, d4, d5}, {w0, w1, w2, w3, w4, w5}, {0, o1, o2, o3, o4, o5, o6}};
    launch_split_n(src, p, n, s);
}

void moe_combine_rmsnorm_bf16(const __nv_bfloat16 * routed_lat, const float * weights, const float * norm_w,
                              float * out_f32, __half * out_h, int top_k, int latent_dim, float eps,
                              int n, cudaStream_t s) {
    if (n <= 0 || latent_dim <= 0) return;
    const int threads = (latent_dim >= 512) ? 256 : 128;
    moe_combine_rmsnorm_k<__nv_bfloat16><<<n, threads, 0, s>>>(routed_lat, weights, norm_w, out_f32, out_h,
                                                               top_k, latent_dim, eps);
    check_launch("moe_combine_rmsnorm_bf16");
}

void moe_combine_rmsnorm_f32(const float * routed_lat, const float * weights, const float * norm_w,
                             float * out_f32, __half * out_h, int top_k, int latent_dim, float eps,
                             int n, cudaStream_t s) {
    if (n <= 0 || latent_dim <= 0) return;
    const int threads = (latent_dim >= 512) ? 256 : 128;
    moe_combine_rmsnorm_k<float><<<n, threads, 0, s>>>(routed_lat, weights, norm_w, out_f32, out_h,
                                                       top_k, latent_dim, eps);
    check_launch("moe_combine_rmsnorm_f32");
}

}  // namespace tqllm::nemochonk_cuda
