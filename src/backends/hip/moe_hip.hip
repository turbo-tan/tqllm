// Native AMD ROCm/HIP wave32 MoE routing, top-k, dedup maps, EP helpers,
// logit filtering, scatter-copy, and CPU-pool mailbox kernels (RDNA3 / RDNA4: gfx11xx / gfx12xx).
#include "hip_device.cuh"
#include "core/debug.hpp"
#include "moe_cpu_link.hpp"
#include "moe_kernels.cuh"
#include "quant_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace {

using tqllm_hip::ballot;
using tqllm_hip::kWave32Mask;
using tqllm_hip::shfl;
using tqllm_hip::shfl_down;
using tqllm_hip::shfl_xor;

__device__ unsigned long long g_dedup_stats[3] = {0ull, 0ull, 0ull};

__device__ __forceinline__ float safe_prob(float p) { return isfinite(p) ? p : 0.f; }

__device__ __forceinline__ void apply_tail_skip(int * id, float * w, int k, int tail_r, int renorm) {
    float all = 0.f, off = 0.f;
    for (int i = 0; i < k; ++i) {
        all += w[i];
        if (i >= tail_r - 1) off += w[i];
    }
    const float f = renorm && all - off > 0.f ? all / (all - off) : 1.f;
    for (int i = 0; i < k; ++i) {
        if (i >= tail_r - 1) { w[i] = 0.f; id[i] = id[0]; }
        else if (renorm) w[i] *= f;
    }
}

__global__ void router_k(const float * w, const float * shared, const float * x, float * logits, int h, int e) {
    const int row = int(blockIdx.x), token = int(blockIdx.y), tid = int(threadIdx.x);
    const float * wr = row == e ? shared : w + int64_t(row) * h;
    const float * xr = x + int64_t(token) * h;
    float sum = 0.f;
    for (int j = tid; j < h; j += int(blockDim.x)) sum += wr[j] * xr[j];
    for (int d = 16; d; d >>= 1) sum += shfl_down(kWave32Mask, sum, d);
    __shared__ float partial[8];
    if ((tid & 31) == 0) partial[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        sum = tid < 8 ? partial[tid] : 0.f;
        for (int d = 16; d; d >>= 1) sum += shfl_down(kWave32Mask, sum, d);
        if (tid == 0) logits[int64_t(token) * (e + 1) + row] = sum;
    }
}

__global__ void topk_k(const float * logits, int * ids, float * weights, float * shared_weights,
                       int e, int k, float scale) {
    const int token = int(blockIdx.x), tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const float * x = logits + int64_t(token) * (e + 1);
    extern __shared__ float probs[];
    __shared__ float reduce[256];
    __shared__ int indices[8];
    __shared__ float selected_sum;
    float m = -INFINITY;
    for (int j = tid; j < e; j += int(blockDim.x)) m = fmaxf(m, x[j]);
    for (int d = 16; d; d >>= 1) m = fmaxf(m, shfl_xor(kWave32Mask, m, d));
    if (!lane) reduce[warp] = m;
    __syncthreads();
    m = reduce[0];
    for (int w = 1; w < 8; ++w) m = fmaxf(m, reduce[w]);
    __syncthreads();
    float sum = 0.f;
    for (int j = tid; j < e; j += int(blockDim.x)) {
        const float pv = safe_prob(expf(x[j] - m));
        probs[j] = pv;
        sum += pv;
    }
    reduce[tid] = sum;
    __syncthreads();
    for (int d = 128; d >= 32; d >>= 1) {
        if (tid < d) reduce[tid] += reduce[tid + d];
        __syncthreads();
    }
    if (warp == 0) {
        sum = reduce[tid];
        for (int d = 16; d; d >>= 1) sum += shfl_down(kWave32Mask, sum, d);
        if (!lane) reduce[0] = sum;
    }
    __syncthreads();
    sum = reduce[0];
    for (int j = tid; j < e; j += int(blockDim.x)) probs[j] = safe_prob(probs[j] / sum);
    if (!tid) selected_sum = 0.f;
    __syncthreads();
    for (int i = 0; i < k; ++i) {
        float value = -INFINITY;
        int best = e;
        for (int j = tid; j < e; j += int(blockDim.x)) {
            if (probs[j] > value || (probs[j] == value && j < best)) {
                value = probs[j];
                best = j;
            }
        }
        for (int d = 16; d; d >>= 1) {
            const float v = shfl_down(kWave32Mask, value, d);
            const int b = shfl_down(kWave32Mask, best, d);
            if (v > value || (v == value && b < best)) {
                value = v;
                best = b;
            }
        }
        if (!lane) {
            reduce[warp] = value;
            indices[warp] = best;
        }
        __syncthreads();
        if (!tid) {
            value = reduce[0];
            best = indices[0];
            for (int w = 1; w < 8; ++w) {
                if (reduce[w] > value || (reduce[w] == value && indices[w] < best)) {
                    value = reduce[w];
                    best = indices[w];
                }
            }
            if (best < 0 || best >= e) best = 0;
            const float pv = probs[best] >= 0.f ? probs[best] : 0.f;
            ids[int64_t(token) * k + i] = best;
            weights[int64_t(token) * k + i] = pv;
            selected_sum += pv;
            probs[best] = -1.f;
        }
        __syncthreads();
    }
    if (tid == 0) {
        const float total = fmaxf(selected_sum, 6.103515625e-5f);
        const float factor = (scale == 0.f ? 1.f : scale) / total;
        for (int i = 0; i < k; ++i) weights[int64_t(token) * k + i] *= factor;
        shared_weights[token] = 1.f / (1.f + expf(-x[e]));
    }
}

template <int R, int K_FIX = 0>
__device__ __forceinline__ void topk_warp_body(const float * logits, int * ids, float * weights, float * shared_weights,
                                               int e, int k, float scale, int token, int lane) {
    const int kk = K_FIX > 0 ? K_FIX : k;
    const float * x = logits + int64_t(token) * (e + 1);
    const float shared_logit = x[e];
    float p[8][R];
    float m = -INFINITY;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int j = lane + 32 * q + 256 * r;
            p[q][r] = j < e ? x[j] : -INFINITY;
            m = fmaxf(m, p[q][r]);
        }
    }
    for (int d = 16; d; d >>= 1) m = fmaxf(m, shfl_xor(kWave32Mask, m, d));
    float s[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        s[q] = 0.f;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int j = lane + 32 * q + 256 * r;
            if (j < e) {
                p[q][r] = safe_prob(expf(p[q][r] - m));
                s[q] += p[q][r];
            } else {
                p[q][r] = -2.f;
            }
        }
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) s[q] += s[q + 4];
#pragma unroll
    for (int q = 0; q < 2; ++q) s[q] += s[q + 2];
    float sum = s[0] + s[1];
    for (int d = 16; d; d >>= 1) sum += shfl_down(kWave32Mask, sum, d);
    sum = shfl(kWave32Mask, sum, 0);
#pragma unroll
    for (int q = 0; q < 8; ++q) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int j = lane + 32 * q + 256 * r;
            if (j < e) p[q][r] = safe_prob(p[q][r] / sum);
        }
    }
    float selected = 0.f;
    float my_kept = 0.f;
    for (int i = 0; i < (K_FIX > 0 ? K_FIX : kk); ++i) {
        float value = -INFINITY;
        int best = e;
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int j = lane + 32 * q + 256 * r;
                if (j < e && (p[q][r] > value || (p[q][r] == value && j < best))) {
                    value = p[q][r];
                    best = j;
                }
            }
        }
        for (int d = 16; d; d >>= 1) {
            const float v = shfl_xor(kWave32Mask, value, d);
            const int b = shfl_xor(kWave32Mask, best, d);
            if (v > value || (v == value && b < best)) {
                value = v;
                best = b;
            }
        }
        if (best < 0 || best >= e) {
            best = 0;
            value = 0.f;
        }
        const float wv = value >= 0.f ? value : 0.f;
        if (kk <= 32) {
            if (lane == i) my_kept = wv;
        } else if (!lane) {
            weights[int64_t(token) * kk + i] = wv;
        }
        if (!lane) ids[int64_t(token) * kk + i] = best;
        selected += wv;
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                if (lane + 32 * q + 256 * r == best) p[q][r] = -1.f;
            }
        }
    }
    const float total = fmaxf(selected, 6.103515625e-5f);
    const float factor = (scale == 0.f ? 1.f : scale) / total;
    if (kk <= 32) {
        if (lane < kk) weights[int64_t(token) * kk + lane] = my_kept * factor;
    } else if (!lane) {
        for (int i = 0; i < kk; ++i) weights[int64_t(token) * kk + i] *= factor;
    }
    if (!lane) shared_weights[token] = 1.f / (1.f + expf(-shared_logit));
}

template <int R>
__global__ void topk_warp_k(const float * logits, int * ids, float * weights, float * shared_weights,
                            int e, int k, float scale) {
    topk_warp_body<R>(logits, ids, weights, shared_weights, e, k, scale, int(blockIdx.x), int(threadIdx.x));
}

template <int R>
__global__ void topk_warp_slots_k(const float * logits, const int * slot_of, int * ids, int * slots, float * weights,
                                  float * shared_weights, int e, int k, float scale, int tail_r, int tail_renorm) {
    topk_warp_body<R>(logits, ids, weights, shared_weights, e, k, scale, int(blockIdx.x), int(threadIdx.x));
    __syncthreads();
    const int lane = int(threadIdx.x), token = int(blockIdx.x);
    if (!lane) {
        int * id = ids + int64_t(token) * k;
        int * sl = slots + int64_t(token) * k;
        float * w = weights + int64_t(token) * k;
        if (tail_r > 0) apply_tail_skip(id, w, k, tail_r, tail_renorm);
        for (int i = 0; i < k; ++i) sl[i] = slot_of[id[i]];
    }
}

struct TopkSet {
    const float * logits;
    int * ids;
    float * weights;
    float * shared_weights;
};

template <int R>
__global__ void topk_warp2_k(TopkSet a, TopkSet b, int e, int k, float scale) {
    const TopkSet & t = blockIdx.y ? b : a;
    topk_warp_body<R>(t.logits, t.ids, t.weights, t.shared_weights, e, k, scale, int(blockIdx.x), int(threadIdx.x));
}

__global__ void __launch_bounds__(256) topk_slots_256_k(
    const float * logits, const int * slot_of, int * ids, int * slots, float * weights, float * shared_weights,
    int e, int k, float scale, int tail_r, int tail_renorm
) {
    const int token = int(blockIdx.x);
    const float * row = logits + int64_t(token) * (e + 1);
    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    float v = tid < e ? row[tid] : -INFINITY;
    __shared__ float ws[8], red[256];
    __shared__ int wi[8];
    __shared__ float smx, ssum;
    __shared__ int sel_id[32];
    __shared__ float sel_w[32];
    float m = v;
    for (int d = 16; d; d >>= 1) m = fmaxf(m, shfl_xor(kWave32Mask, m, d));
    if (!lane) ws[warp] = m;
    __syncthreads();
    if (!warp) {
        float x = lane < 8 ? ws[lane] : -INFINITY;
        for (int d = 4; d; d >>= 1) x = fmaxf(x, shfl_xor(kWave32Mask, x, d));
        if (!lane) smx = x;
    }
    __syncthreads();
    const float mx = smx;
    float p = tid < e ? safe_prob(expf(v - mx)) : 0.f;
    red[tid] = p;
    __syncthreads();
    for (int d = 128; d >= 32; d >>= 1) {
        if (tid < d) red[tid] += red[tid + d];
        __syncthreads();
    }
    if (!warp) {
        float s = red[tid];
        for (int d = 16; d; d >>= 1) s += shfl_down(kWave32Mask, s, d);
        if (!lane) ssum = s;
    }
    __syncthreads();
    p = tid < e ? safe_prob(p / ssum) : -2.f;
    float selected = 0.f;
    for (int i = 0; i < k; ++i) {
        float bv = p;
        int bi = tid < e ? tid : e;
        for (int d = 16; d; d >>= 1) {
            const float ov = shfl_xor(kWave32Mask, bv, d);
            const int oi = shfl_xor(kWave32Mask, bi, d);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (!lane) { ws[warp] = bv; wi[warp] = bi; }
        __syncthreads();
        if (!warp) {
            float wv = lane < 8 ? ws[lane] : -INFINITY;
            int wbi = lane < 8 ? wi[lane] : e;
            for (int d = 4; d; d >>= 1) {
                const float ov = shfl_xor(kWave32Mask, wv, d);
                const int oi = shfl_xor(kWave32Mask, wbi, d);
                if (ov > wv || (ov == wv && oi < wbi)) { wv = ov; wbi = oi; }
            }
            if (!lane) {
                if (wbi < 0 || wbi >= e) { wbi = 0; wv = 0.f; }
                sel_id[i] = wbi;
                sel_w[i] = wv >= 0.f ? wv : 0.f;
            }
        }
        __syncthreads();
        if (tid == sel_id[i]) p = -1.f;
        selected += sel_w[i];
    }
    if (!tid) {
        shared_weights[token] = 1.f / (1.f + expf(-row[e]));
    }
    if (tid < k) {
        const float factor = (scale == 0.f ? 1.f : scale) / fmaxf(selected, 6.103515625e-5f);
        float w = sel_w[tid] * factor;
        int id = sel_id[tid];
        if (tail_r > 0) {
            float all = 0.f, off = 0.f;
            for (int i = 0; i < k; ++i) {
                const float wi_v = sel_w[i] * factor;
                all += wi_v;
                if (i >= tail_r - 1) off += wi_v;
            }
            const float f = tail_renorm && all - off > 0.f ? all / (all - off) : 1.f;
            if (tid >= tail_r - 1) { w = 0.f; id = sel_id[0]; }
            else if (tail_renorm) w *= f;
        }
        ids[int64_t(token) * k + tid] = id;
        weights[int64_t(token) * k + tid] = w;
        slots[int64_t(token) * k + tid] = slot_of[id];
    }
}

__global__ void __launch_bounds__(256) route_f32_row_k(
    const float * __restrict__ w_gate, const float * __restrict__ w_shared, const float * __restrict__ x,
    float * __restrict__ logits, int e, int h
) {
    const int row = int(blockIdx.x), tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const float * wr_f = row < e ? w_gate + int64_t(row) * h : w_shared;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(wr_f) | reinterpret_cast<uintptr_t>(x)) & 15u) == 0u;
    float sum = 0.f;
    if (h == 2048 && aligned16) {
        const float4 * wr = reinterpret_cast<const float4 *>(wr_f);
        const float4 * xr = reinterpret_cast<const float4 *>(x);
        const float4 w0 = wr[tid], w1 = wr[tid + 256];
        const float4 x0 = xr[tid], x1 = xr[tid + 256];
        sum += w0.x * x0.x + w0.y * x0.y + w0.z * x0.z + w0.w * x0.w;
        sum += w1.x * x1.x + w1.y * x1.y + w1.z * x1.z + w1.w * x1.w;
    } else if ((h & 3) == 0 && aligned16) {
        const float4 * wr = reinterpret_cast<const float4 *>(wr_f);
        const float4 * xr = reinterpret_cast<const float4 *>(x);
        const int n4 = h >> 2;
        for (int i = tid; i < n4; i += 256) {
            const float4 a = wr[i], b = xr[i];
            sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    } else {
        for (int i = tid; i < h; i += 256) sum += wr_f[i] * x[i];
    }
    for (int d = 16; d; d >>= 1) sum += shfl_xor(kWave32Mask, sum, d);
    __shared__ float ws[8];
    if (!lane) ws[warp] = sum;
    __syncthreads();
    if (!tid) {
        float tot = 0.f;
        for (int q = 0; q < 8; ++q) tot += ws[q];
        logits[row] = tot;
    }
}

__device__ __forceinline__ int float_to_ord(float f) {
    const int b = __float_as_int(f);
    return b >= 0 ? b : int(unsigned(~b) | 0x80000000u);
}

__device__ __forceinline__ float ord_to_float(int o) {
    return __int_as_float(o >= 0 ? o : int(unsigned(~o) | 0x80000000u));
}

__global__ void __launch_bounds__(256) logits_row_max_k(const float * __restrict__ logits, int V,
                                                        int * __restrict__ row_max_bits) {
    const int row = int(blockIdx.y), tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const float * src = logits + int64_t(row) * V;
    const int stride = int(gridDim.x) * 256;
    float m = -INFINITY;
    for (int i = int(blockIdx.x) * 256 + tid; i < V; i += stride) m = fmaxf(m, src[i]);
    for (int d = 16; d; d >>= 1) m = fmaxf(m, shfl_xor(kWave32Mask, m, d));
    __shared__ float ws[8];
    if (!lane) ws[warp] = m;
    __syncthreads();
    if (!warp) {
        float x = lane < 8 ? ws[lane] : -INFINITY;
        for (int d = 4; d; d >>= 1) x = fmaxf(x, shfl_xor(kWave32Mask, x, d));
        if (!lane) atomicMax(&row_max_bits[row], float_to_ord(x));
    }
}

__global__ void __launch_bounds__(256) logits_filter_exp_k(
    const float * __restrict__ logits, int V, float inv_temp, float delta_thresh,
    const int * __restrict__ row_max_bits, float * __restrict__ out_p, int * __restrict__ out_id,
    int * __restrict__ out_count, int max_cand
) {
    const int row = int(blockIdx.y), tid = int(threadIdx.x);
    const float mx = ord_to_float(row_max_bits[row]);
    const float cut = mx + delta_thresh;
    const float * src = logits + int64_t(row) * V;
    const int stride = int(gridDim.x) * 256;
    float * dp = out_p + int64_t(row) * max_cand;
    int * di = out_id + int64_t(row) * max_cand;
    for (int i = int(blockIdx.x) * 256 + tid; i < V; i += stride) {
        const float v = src[i];
        if (v > cut) {
            const float p = expf((v - mx) * inv_temp);
            const int pos = atomicAdd(&out_count[row], 1);
            if (pos < max_cand) { dp[pos] = p; di[pos] = i; }
        }
    }
}

__global__ void logits_filter_init_k(int * __restrict__ row_max_bits, int * __restrict__ out_count, int n) {
    for (int i = int(threadIdx.x); i < n; i += int(blockDim.x)) {
        row_max_bits[i] = int(0x80000000u);
        out_count[i] = 0;
    }
}

__global__ void __launch_bounds__(256) logits_filter_exp_packed_k(
    const float * __restrict__ logits, int V, const float * __restrict__ d_params,
    const int * __restrict__ row_max_bits, tqllm_cuda::FilterCand * __restrict__ out_cand,
    int * __restrict__ out_count, int max_cand
) {
    const int row = int(blockIdx.y), tid = int(threadIdx.x), lane = tid & 31;
    const float inv_temp = d_params[0];
    const float delta_thresh = d_params[1];
    const float mx = ord_to_float(row_max_bits[row]);
    const float cut = mx + delta_thresh;
    const float * src = logits + int64_t(row) * V;
    const int stride = int(gridDim.x) * 256;
    tqllm_cuda::FilterCand * dst = out_cand + int64_t(row) * max_cand;
    for (int base = int(blockIdx.x) * 256; base < V; base += stride) {
        const int i = base + tid;
        const bool in_range = i < V;
        const float v = in_range ? src[i] : 0.f;
        const bool keep = in_range && (v > cut);
        const uint32_t mask = ballot(kWave32Mask, keep);
        if (mask) {
            int pos0 = 0;
            if (lane == 0) pos0 = atomicAdd(&out_count[row], __popc(mask));
            pos0 = shfl(kWave32Mask, pos0, 0);
            if (keep) {
                const int pos = pos0 + __popc(mask & ((1u << lane) - 1u));
                if (pos < max_cand) dst[pos] = {expf((v - mx) * inv_temp), i};
            }
        }
    }
}

__global__ void __launch_bounds__(256) logits_topk_select_k(
    const tqllm_cuda::FilterCand * __restrict__ in_cand, const int * __restrict__ in_count,
    const float * __restrict__ d_params, int max_cand, tqllm_cuda::FilterCand * __restrict__ out_topk, int topk_stride
) {
    const int k_want = int(d_params[2]);
    if (k_want <= 0 || k_want > topk_stride) return;
    const int row = int(blockIdx.x);
    const int c = in_count[row];
    if (c <= 0 || c > max_cand) return;
    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const tqllm_cuda::FilterCand * src = in_cand + int64_t(row) * max_cand;
    tqllm_cuda::FilterCand * dst = out_topk + int64_t(row) * topk_stride;
    __shared__ float sp[4096];
    __shared__ int si[4096];
    for (int i = tid; i < c; i += 256) {
        const tqllm_cuda::FilterCand fc = src[i];
        sp[i] = fc.p;
        si[i] = fc.id;
    }
    __syncthreads();
    __shared__ float wp[8];
    __shared__ int wi[8], wx[8];
    const int take = c < k_want ? c : k_want;
    for (int t = 0; t < take; ++t) {
        float bp = -1.f;
        int bi = 0x7fffffff, bx = -1;
        for (int i = tid; i < c; i += 256) {
            const float p = sp[i];
            const int id = si[i];
            if (p > bp || (p == bp && id < bi)) { bp = p; bi = id; bx = i; }
        }
        for (int d = 16; d; d >>= 1) {
            const float op = shfl_xor(kWave32Mask, bp, d);
            const int oi = shfl_xor(kWave32Mask, bi, d);
            const int ox = shfl_xor(kWave32Mask, bx, d);
            if (op > bp || (op == bp && oi < bi)) { bp = op; bi = oi; bx = ox; }
        }
        if (!lane) { wp[warp] = bp; wi[warp] = bi; wx[warp] = bx; }
        __syncthreads();
        if (!warp) {
            float p = lane < 8 ? wp[lane] : -1.f;
            int id = lane < 8 ? wi[lane] : 0x7fffffff;
            int ix = lane < 8 ? wx[lane] : -1;
            for (int d = 4; d; d >>= 1) {
                const float op = shfl_xor(kWave32Mask, p, d);
                const int oi = shfl_xor(kWave32Mask, id, d);
                const int ox = shfl_xor(kWave32Mask, ix, d);
                if (op > p || (op == p && oi < id)) { p = op; id = oi; ix = ox; }
            }
            if (!lane) {
                dst[t] = {p, id};
                if (ix >= 0) sp[ix] = -1.f;
            }
        }
        __syncthreads();
    }
}

__global__ void skip_weights_k(float * w, const int * skip, int n, int topk, int renorm) {
    const int t = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (t >= n) return;
    float * r = w + int64_t(t) * topk;
    const int * m = skip + int64_t(t) * topk;
    float all = 0.f, cut = 0.f;
    for (int i = 0; i < topk; ++i) { all += r[i]; if (m[i]) cut += r[i]; }
    const float f = renorm && all - cut > 0.f ? all / (all - cut) : 1.f;
    for (int i = 0; i < topk; ++i) r[i] = m[i] ? 0.f : (renorm ? r[i] * f : r[i]);
}

__global__ void tail_skip_k(int * ids, float * w, int n, int topk, int r, int renorm) {
    const int t = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (t >= n) return;
    apply_tail_skip(ids + int64_t(t) * topk, w + int64_t(t) * topk, topk, r, renorm);
}

__global__ void logits_mask_k(float * logits, const float * mask, int ld, int experts) {
    const int t = int(blockIdx.x);
    for (int e = int(threadIdx.x); e < experts; e += int(blockDim.x)) logits[size_t(t) * ld + e] += mask[e];
}

struct ScatterBatch {
    int n;
    tqllm_cuda::ScatterItem it[tqllm_cuda::kScatterMax];
};

__global__ void scatter_copy_k(ScatterBatch b) {
    const tqllm_cuda::ScatterItem e = b.it[blockIdx.x];
    const unsigned long long part = blockIdx.y;
    const unsigned long long parts = gridDim.y;
    const bool vec = ((reinterpret_cast<uintptr_t>(e.src) | reinterpret_cast<uintptr_t>(e.dst) | e.bytes) & 15u) == 0u;
    if (vec) {
        const uint4 * s = reinterpret_cast<const uint4 *>(e.src);
        uint4 * d = reinterpret_cast<uint4 *>(e.dst);
        const unsigned long long n16 = e.bytes / 16u;
        for (unsigned long long i = part * blockDim.x + threadIdx.x; i < n16; i += parts * blockDim.x) d[i] = s[i];
    } else {
        for (unsigned long long i = part * blockDim.x + threadIdx.x; i < e.bytes; i += parts * blockDim.x) e.dst[i] = e.src[i];
    }
}

__device__ __forceinline__ int routed_expert_id(const int * __restrict__ ids, int a, int topk, int extra) {
    if (extra < 0) return ids[a];
    return (a % topk == topk - 1) ? extra : ids[(a / topk) * (topk - 1) + (a % topk)];
}

__global__ void slots_only_k(const int * __restrict__ ids, const int * __restrict__ slot_of,
                             int count, int topk, int * __restrict__ slots, int extra) {
    const int64_t a = int64_t(blockIdx.x) * int64_t(blockDim.x) + int64_t(threadIdx.x);
    if (a >= count) return;
    const int id = routed_expert_id(ids, int(a), topk, extra);
    slots[a] = id >= 0 ? slot_of[id] : -1;
}

__device__ __forceinline__ void dedup_maps_body(
    const int * ids, const int * slot_of, int count, int topk, int * slots,
    int * gu, int * dn, int groups, int extra, bool stats
) {
    constexpr int DS = tqllm_cuda::kDedupStride;
    constexpr int DC = tqllm_cuda::kDedupCols;
    const int a = int(threadIdx.x);
    __shared__ int slot[1024];
    __shared__ unsigned char opens[1024];
    const int id = (a >= count) ? -1 : routed_expert_id(ids, a, topk, extra);
    const int s = (id >= 0) ? slot_of[id] : -1;
    if (a < count) {
        slot[a] = s;
        if (slots) slots[a] = s;
    }
    __syncthreads();

    int rank = 0;
    int total = 0;
    int opener = a;
    if (a < count && s >= 0) {
        for (int b = 0; b < count; ++b) {
            if (slot[b] == s) {
                if (b <= a && (rank % DC) == 0) opener = b;
                if (b < a) ++rank;
                ++total;
            }
        }
    }
    if (a < count) opens[a] = (s >= 0 && (rank % DC) == 0) ? 1u : 0u;
    __syncthreads();

    const int groups_here = __syncthreads_count(a < count && opens[a]);
    const int distinct = __syncthreads_count(a < count && s >= 0 && rank == 0);
    if (stats && a == 0) {
        atomicAdd(&g_dedup_stats[0], 1ull);
        atomicAdd(&g_dedup_stats[1], static_cast<unsigned long long>(groups_here));
        atomicAdd(&g_dedup_stats[2], static_cast<unsigned long long>(distinct));
    }
    for (int g = groups_here + a; g < groups; g += int(blockDim.x)) {
        if (gu) gu[int64_t(g) * DS] = -1;
        if (dn) dn[int64_t(g) * DS] = -1;
    }
    if (a >= count || s < 0) return;

    const int chunk = rank / DC;
    const int col = rank % DC;
    int g = 0;
    for (int b = 0; b < opener; ++b) g += opens[b];
    const int cols = min(DC, total - chunk * DC);
    for (int part = 0; part < 2; ++part) {
        int * e = part ? dn : gu;
        if (!e) continue;
        e += int64_t(g) * DS;
        if (col == 0) {
            e[0] = s;
            e[1] = cols;
        }
        e[2 + col] = part ? a : (a / topk);
        e[2 + DC + col] = a;
    }
}

__global__ void dedup_maps_k(const int * __restrict__ ids, const int * __restrict__ slot_of,
                             int count, int topk, int * __restrict__ slots,
                             int * __restrict__ gu, int * __restrict__ dn, int groups, int extra, bool stats) {
    constexpr int DS = tqllm_cuda::kDedupStride;
    const int64_t init_elems = int64_t(groups) * int64_t(DS);
    for (int64_t i = int64_t(threadIdx.x); i < init_elems; i += int64_t(blockDim.x)) {
        if (gu) gu[i] = -1;
        if (dn) dn[i] = -1;
    }
    __syncthreads();
    dedup_maps_body(ids, slot_of, count, topk, slots, gu, dn, groups, extra, stats);
}

template <int K_FIX = 0>
__global__ void __launch_bounds__(1024) topk_dedup_k(
    const float * logits, int * ids, float * weights, float * shared_weights, int e, int k, float scale, int n,
    const int * slot_of, int * slots, int * gu, int * dn, int groups, bool stats, int tail_r, int renorm
) {
    const int warp = int(threadIdx.x) >> 5;
    if (warp < n) {
        topk_warp_body<1, K_FIX>(logits, ids, weights, shared_weights, e, k, scale, warp, int(threadIdx.x) & 31);
    }
    __syncthreads();
    if (tail_r > 0) {
        for (int t = int(threadIdx.x); t < n; t += int(blockDim.x)) {
            apply_tail_skip(ids + int64_t(t) * k, weights + int64_t(t) * k, k, tail_r, renorm);
        }
        __syncthreads();
    }
    dedup_maps_body(ids, slot_of, n * k, k, slots, gu, dn, groups, -1, stats);
}

__global__ void moe_group_slots_k(const int * __restrict__ slots, int count, int experts, int cap,
                                  int * __restrict__ counts, int * __restrict__ groups) {
    const int64_t a = int64_t(blockIdx.x) * int64_t(blockDim.x) + int64_t(threadIdx.x);
    if (a >= count) return;
    const int e = slots[a];
    if (e < 0 || e >= experts) return;
    const int pos = atomicAdd(&counts[e], 1);
    if (pos < cap) groups[int64_t(e) * int64_t(cap) + pos] = int(a);
}

__device__ int ep_rank_of(const int * ids, int i, int on) {
    const int e = ids[i];
    if (e < 0 || (e & 1) != on) return -1;
    int k = 0;
    for (int j = 0; j < i; ++j) k += (ids[j] >= 0 && (ids[j] & 1) == on) ? 1 : 0;
    return k;
}

__global__ void ep_local_ids_k(const int * ids, int A, const int * peer_ids, int Ap, int rank, int cap, int * local_ids) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i < A) {
        const int e = ids[i];
        local_ids[i] = e < 0 ? -1 : ((e & 1) == rank ? e : (ep_rank_of(ids, i, 1 - rank) >= cap ? e : -1));
    } else if (i < A + Ap) {
        const int b = i - A, k = ep_rank_of(peer_ids, b, rank);
        local_ids[i] = k >= 0 && k < cap ? peer_ids[b] : -1;
    }
}

__global__ void ep_gather_k(const __nv_bfloat16 * ed, int A, const int * peer_ids, int rank, int cap,
                            __nv_bfloat16 * send, int h, int Ap) {
    const int b = int(blockIdx.x);
    if (b >= Ap) return;
    __shared__ int k;
    if (threadIdx.x == 0) k = ep_rank_of(peer_ids, b, rank);
    __syncthreads();
    if (k < 0 || k >= cap) return;
    for (int j = int(threadIdx.x); j < h; j += int(blockDim.x)) send[size_t(k) * h + j] = ed[size_t(A + b) * h + j];
}

__global__ void ep_scatter_k(const __nv_bfloat16 * recv, const int * ids, int A, int rank, int cap,
                             __nv_bfloat16 * ed, int h) {
    const int a = int(blockIdx.x);
    if (a >= A) return;
    __shared__ int k;
    if (threadIdx.x == 0) k = ep_rank_of(ids, a, 1 - rank);
    __syncthreads();
    if (k < 0 || k >= cap) return;
    for (int j = int(threadIdx.x); j < h; j += int(blockDim.x)) ed[size_t(a) * h + j] = recv[size_t(k) * h + j];
}

__global__ void res_count_k(const int * log, int stride, int a0, int count, int experts, unsigned long long * counts) {
    const int l = int(blockIdx.y);
    for (int a = int(threadIdx.x); a < count; a += int(blockDim.x)) {
        const int e = log[size_t(l) * stride + a0 + a];
        if (e >= 0 && e < experts) atomicAdd(counts + size_t(l) * experts + e, 1ull);
    }
}

__global__ void cpu_post_k(const int * ids, int n, int k, int kv, const int * cpu_slot, int layer, const __half * x, int h,
                           tqllm::MoeCpuReq * req, __half * xmap, unsigned * job, unsigned * want, int * asg, int * cnt,
                           tqllm_cuda::MoeResLink res) {
    __shared__ int c;
    if (threadIdx.x == 0) {
        int m = 0, r = 0;
        for (int a = 0; a < n * k; ++a) {
            const int e = ids[a];
            if (res.log) res.log[a] = e;
            int s = e >= 0 ? cpu_slot[e] : -1;
            if (s >= 0 && res.remap && res.remap[res.cold_slot[e]] >= 0) { s = -1; ++r; }
            if (s < 0 || m >= tqllm::MoeCpuReq::kMaxAssign) continue;
            const int t = a / k, o = t * kv + (a % k);
            req->asg[m] = o;
            req->expert[m] = s;
            req->token[m] = t;
            asg[m] = o;
            ++m;
        }
        if (res.stats) {
            res.stats[0] += 1ull;
            res.stats[1] += static_cast<unsigned long long>(m);
            res.stats[2] += static_cast<unsigned long long>(r);
            res.stats[3] += static_cast<unsigned long long>(n * k);
        }
        c = m;
        *cnt = m;
        if (m) {
            req->n = n;
            req->count = m;
            req->layer = layer;
        }
    }
    __syncthreads();
    if (c == 0) {
        if (threadIdx.x == 0) *want = 0u;
        return;
    }
    const uint4 * src = reinterpret_cast<const uint4 *>(x);
    uint4 * dst = reinterpret_cast<uint4 *>(xmap);
    const int64_t n16 = int64_t(n) * int64_t(h) / 8;
    for (int64_t i = int64_t(threadIdx.x); i < n16; i += int64_t(blockDim.x)) dst[i] = src[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned s = *job + 1u;
        if (s == 0u) s = 1u;
        *job = s;
        *want = s;
        __hip_atomic_store(const_cast<uint32_t *>(&req->seq), s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ void cpu_wait_k(const unsigned * want, const unsigned * done, const __nv_bfloat16 * rows, const int * asg,
                           const int * cnt, __nv_bfloat16 * out, int h, uint64_t timeout_ticks) {
    const unsigned w = *want;
    if (!w) return;
    if (threadIdx.x == 0) {
        const uint64_t t0 = static_cast<uint64_t>(wall_clock64());
        while (int(__hip_atomic_load(const_cast<unsigned *>(done), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - w) < 0) {
            __builtin_amdgcn_s_sleep(2);
            if (static_cast<uint64_t>(wall_clock64()) - t0 > timeout_ticks) __builtin_trap();
        }
    }
    __syncthreads();
    __threadfence_system();
    const int c = *cnt;
    const int64_t n8 = int64_t(h) / 4;
    for (int r = int(blockIdx.x); r < c; r += int(gridDim.x)) {
        const size_t row_off = size_t(asg[r]) * size_t(h);
        const uint64_t * s = reinterpret_cast<const uint64_t *>(rows + row_off);
        uint64_t * d = reinterpret_cast<uint64_t *>(out + row_off);
        for (int64_t i = int64_t(threadIdx.x); i < n8; i += int64_t(blockDim.x)) {
            d[i] = __hip_atomic_load(const_cast<uint64_t *>(s + i), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

uint64_t cpu_wait_timeout_ticks(cudaStream_t stream) {
    constexpr uint64_t kDefaultTicks = 2000000000ull;
    tqllm_hip::check_launch("moe_cpu_wait");
    int dev = -1;
    if (stream && stream != hipStreamPerThread && stream != hipStreamLegacy) {
        hipDevice_t sdev = -1;
        const hipError_t de = hipStreamGetDevice(stream, &sdev);
        if (de != hipSuccess) {
            (void) hipGetLastError();
            throw std::runtime_error(std::string("moe_cpu_wait: hipStreamGetDevice: ") + hipGetErrorString(de));
        }
        dev = static_cast<int>(sdev);
    } else {
        const hipError_t de = hipGetDevice(&dev);
        if (de != hipSuccess) {
            (void) hipGetLastError();
            throw std::runtime_error(std::string("moe_cpu_wait: hipGetDevice: ") + hipGetErrorString(de));
        }
    }
    int khz = 0;
    const hipError_t ae = hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev);
    if (ae == hipSuccess && khz > 0) return static_cast<uint64_t>(khz) * 20000ull;
    if (ae == hipSuccess) return kDefaultTicks;
    if (ae == hipErrorInvalidValue || ae == hipErrorNotSupported) {
        (void) hipGetLastError();
        return kDefaultTicks;
    }
    (void) hipGetLastError();
    throw std::runtime_error(std::string("moe_cpu_wait: hipDeviceGetAttribute: ") + hipGetErrorString(ae));
}

}  // namespace

namespace tqllm_cuda {

void moe_router_f32(const float * router, const float * shared, const float * x, float * logits,
                    int h, int e, int n, cudaStream_t stream) {
    if (h <= 0 || e <= 0 || n <= 0 || !router || !shared || !x || !logits) {
        throw std::invalid_argument("moe_router_f32: invalid shape or pointer");
    }
    router_k<<<dim3(unsigned(e + 1), unsigned(n)), 256, 0, stream>>>(router, shared, x, logits, h, e);
    tqllm_hip::check_launch("moe_router_f32");
}

void scatter_copy(const ScatterItem * items, int n, cudaStream_t stream, int parts) {
    if (n <= 0) return;
    if (!items) throw std::invalid_argument("scatter_copy: null items");
    parts = std::clamp(parts, 1, 65535);
    for (int off = 0; off < n; off += kScatterMax) {
        ScatterBatch b{};
        b.n = std::min(kScatterMax, n - off);
        for (int i = 0; i < b.n; ++i) b.it[i] = items[off + i];
        scatter_copy_k<<<dim3(unsigned(b.n), unsigned(parts)), 256, 0, stream>>>(b);
        tqllm_hip::check_launch("scatter_copy");
    }
}

void moe_topk(const float * logits, int * ids, float * weights, float * shared_weights,
              int e, int k, int n, float scale, cudaStream_t stream) {
    moe_topk_variant(logits, ids, weights, shared_weights, e, k, n, scale, true, stream);
}

void moe_topk_variant(const float * logits, int * ids, float * weights, float * shared_weights,
                      int e, int k, int n, float scale, bool warp, cudaStream_t stream) {
    if (e <= 0 || e > 4096 || k <= 0 || k > e || n <= 0 || !logits || !ids || !weights || !shared_weights) {
        throw std::invalid_argument("moe_topk: invalid shape or pointer");
    }
    if (warp && e <= 256) topk_warp_k<1><<<unsigned(n), 32, 0, stream>>>(logits, ids, weights, shared_weights, e, k, scale);
    else if (warp && e <= 512) topk_warp_k<2><<<unsigned(n), 32, 0, stream>>>(logits, ids, weights, shared_weights, e, k, scale);
    else if (warp && e <= 1024) topk_warp_k<4><<<unsigned(n), 32, 0, stream>>>(logits, ids, weights, shared_weights, e, k, scale);
    else topk_k<<<unsigned(n), 256, size_t(e) * sizeof(float), stream>>>(logits, ids, weights, shared_weights, e, k, scale);
    tqllm_hip::check_launch("moe_topk");
}

void moe_topk_slots(const float * logits, const int * slot_of, int * ids, int * slots, float * weights,
                    float * shared_weights, int e, int k, int n, float scale, int tail_r, bool tail_renorm,
                    cudaStream_t stream) {
    if (e <= 0 || e > 1024 || k <= 0 || k > e || n <= 0 ||
        !logits || !slot_of || !ids || !slots || !weights || !shared_weights) {
        throw std::invalid_argument("moe_topk_slots: invalid shape or pointer");
    }
    if (e <= 256 && k <= 32) {
        topk_slots_256_k<<<unsigned(n), 256, 0, stream>>>(logits, slot_of, ids, slots, weights, shared_weights, e, k, scale, tail_r, tail_renorm ? 1 : 0);
    } else if (e <= 512) {
        topk_warp_slots_k<2><<<unsigned(n), 32, 0, stream>>>(logits, slot_of, ids, slots, weights, shared_weights, e, k, scale, tail_r, tail_renorm ? 1 : 0);
    } else {
        topk_warp_slots_k<4><<<unsigned(n), 32, 0, stream>>>(logits, slot_of, ids, slots, weights, shared_weights, e, k, scale, tail_r, tail_renorm ? 1 : 0);
    }
    tqllm_hip::check_launch("moe_topk_slots");
}

void moe_route_topk_slots_f32(const float * w_gate, const float * w_shared, const float * x, float * logits,
                              const int * slot_of, int * ids, int * slots, float * weights, float * shared_weights,
                              int e, int h, int k, float scale, int tail_r, bool tail_renorm, cudaStream_t stream) {
    if (e <= 0 || e > 256 || h <= 0 || (h & 3) != 0 || k <= 0 || k > 32 || k > e ||
        !w_gate || !w_shared || !x || !logits || !slot_of || !ids || !slots || !weights || !shared_weights) {
        throw std::invalid_argument("moe_route_topk_slots_f32: invalid shape or pointer");
    }
    // Two stream-ordered kernels avoid any device-global completion counter across concurrent streams.
    route_f32_row_k<<<unsigned(e + 1), 256, 0, stream>>>(w_gate, w_shared, x, logits, e, h);
    tqllm_hip::check_launch("moe_route_f32");
    topk_slots_256_k<<<1u, 256, 0, stream>>>(
        logits, slot_of, ids, slots, weights, shared_weights, e, k, scale, tail_r, tail_renorm ? 1 : 0);
    tqllm_hip::check_launch("moe_route_topk_slots_f32");
}

void logits_filter_exp(const float * logits, int V, int n, float temp, float min_p, int * row_max_bits,
                       float * out_p, int * out_id, int * out_count, int max_cand, cudaStream_t stream) {
    if (!logits || !row_max_bits || !out_p || !out_id || !out_count || V <= 0 || n <= 0 || temp <= 0.f || max_cand <= 0) {
        throw std::invalid_argument("logits_filter_exp: invalid args");
    }
    logits_filter_init_k<<<1, 32, 0, stream>>>(row_max_bits, out_count, n);
    tqllm_hip::check_launch("logits_filter_init");
    const unsigned bx = unsigned(std::min(64, std::max(1, (V + 255) / 256)));
    logits_row_max_k<<<dim3(bx, unsigned(n)), 256, 0, stream>>>(logits, V, row_max_bits);
    tqllm_hip::check_launch("logits_row_max");
    const float delta_thresh = std::log(min_p) * temp;
    logits_filter_exp_k<<<dim3(bx, unsigned(n)), 256, 0, stream>>>(
        logits, V, 1.f / temp, delta_thresh, row_max_bits, out_p, out_id, out_count, max_cand);
    tqllm_hip::check_launch("logits_filter_exp");
}

void logits_filter_exp_packed(const float * logits, int V, int n, const float * d_params, int * row_max_bits,
                              FilterCand * out_cand, int * out_count, int max_cand, cudaStream_t stream,
                              FilterCand * out_topk, int topk_stride) {
    if (!logits || !d_params || !row_max_bits || !out_cand || !out_count || V <= 0 || n <= 0 || max_cand <= 0) {
        throw std::invalid_argument("logits_filter_exp_packed: invalid args");
    }
    if (out_topk && topk_stride > 0 && max_cand > 4096) {
        throw std::invalid_argument("logits_filter_exp_packed: max_cand > 4096 not supported with out_topk");
    }
    logits_filter_init_k<<<1, 32, 0, stream>>>(row_max_bits, out_count, n);
    tqllm_hip::check_launch("logits_filter_init");
    const unsigned bx = unsigned(std::min(64, std::max(1, (V + 255) / 256)));
    logits_row_max_k<<<dim3(bx, unsigned(n)), 256, 0, stream>>>(logits, V, row_max_bits);
    tqllm_hip::check_launch("logits_row_max");
    logits_filter_exp_packed_k<<<dim3(bx, unsigned(n)), 256, 0, stream>>>(
        logits, V, d_params, row_max_bits, out_cand, out_count, max_cand);
    tqllm_hip::check_launch("logits_filter_exp_packed");
    if (out_topk && topk_stride > 0) {
        logits_topk_select_k<<<unsigned(n), 256, 0, stream>>>(out_cand, out_count, d_params, max_cand, out_topk, topk_stride);
        tqllm_hip::check_launch("logits_topk_select");
    }
}

void moe_skip_weights(float * weights, const int * skip, int n, int topk, bool renorm, cudaStream_t stream) {
    if (n <= 0 || topk <= 0 || !weights || !skip) throw std::invalid_argument("moe_skip_weights: invalid shape or pointer");
    skip_weights_k<<<unsigned((n + 127) / 128), 128, 0, stream>>>(weights, skip, n, topk, renorm ? 1 : 0);
    tqllm_hip::check_launch("moe_skip_weights");
}

void moe_tail_skip(int * ids, float * weights, int n, int topk, int r, bool renorm, cudaStream_t stream) {
    if (n <= 0 || topk <= 0 || !ids || !weights) throw std::invalid_argument("moe_tail_skip: invalid shape or pointer");
    if (r <= 0) return;
    tail_skip_k<<<unsigned((n + 127) / 128), 128, 0, stream>>>(ids, weights, n, topk, r, renorm ? 1 : 0);
    tqllm_hip::check_launch("moe_tail_skip");
}

void logits_mask(float * logits, const float * mask, int n, int ld, int experts, cudaStream_t stream) {
    if (n <= 0 || experts <= 0) return;
    if (!logits || !mask || ld < experts) throw std::invalid_argument("logits_mask: invalid shape or pointer");
    logits_mask_k<<<unsigned(n), 256, 0, stream>>>(logits, mask, ld, experts);
    tqllm_hip::check_launch("logits_mask");
}

void moe_topk2(const float * logits, int * ids, float * weights, float * shared_weights,
               const float * logits2, int * ids2, float * weights2, float * shared_weights2,
               int e, int k, int n, float scale, cudaStream_t stream) {
    if (e <= 0 || e > 1024 || k <= 0 || k > e || n <= 0 ||
        !logits || !ids || !weights || !shared_weights || !logits2 || !ids2 || !weights2 || !shared_weights2) {
        throw std::invalid_argument("moe_topk2: invalid shape or pointer");
    }
    const TopkSet a{logits, ids, weights, shared_weights}, b{logits2, ids2, weights2, shared_weights2};
    if (e <= 512) topk_warp2_k<2><<<dim3(unsigned(n), 2u), 32, 0, stream>>>(a, b, e, k, scale);
    else topk_warp2_k<4><<<dim3(unsigned(n), 2u), 32, 0, stream>>>(a, b, e, k, scale);
    tqllm_hip::check_launch("moe_topk2");
}

void moe_dedup_maps(const int * ids, const int * slot_of, int count, int topk, int * slots,
                    int * gu, int * dn, int groups, cudaStream_t stream, int extra) {
    if (!ids || !slot_of || count <= 0 || topk <= 0)
        throw std::invalid_argument("moe_dedup_maps: invalid shape");
    if (extra >= 0 && topk < 2)
        throw std::invalid_argument("moe_dedup_maps: an extra expert needs topk >= 2");
    if (!gu && !dn) {
        if (!slots) throw std::invalid_argument("moe_dedup_maps: null slots");
        const unsigned grid = unsigned((int64_t(count) + 255) / 256);
        slots_only_k<<<grid, 256, 0, stream>>>(ids, slot_of, count, topk, slots, extra);
        tqllm_hip::check_launch("moe_dedup_maps(slots_only)");
        return;
    }
    if (count > 1024 || groups < count)
        throw std::invalid_argument("moe_dedup_maps: invalid shape");
    const unsigned threads = unsigned(((count + 31) / 32) * 32);
    const bool stats = tqllm::debug_on("mem");
    dedup_maps_k<<<1, threads, 0, stream>>>(ids, slot_of, count, topk, slots, gu, dn, groups, extra, stats);
    tqllm_hip::check_launch("moe_dedup_maps");
}

bool moe_topk_dedup(const float * logits, int * ids, float * weights, float * shared_weights, int e, int k, int n,
                    float scale, const int * slot_of, int * slots, int * gu, int * dn, int groups,
                    cudaStream_t stream, int tail_r, bool renorm) {
    if (e <= 0 || e > 256 || k <= 0 || k > e || n <= 0 || n > 32 ||
        !logits || !ids || !weights || !shared_weights || !slot_of) {
        return false;
    }
    const int64_t count64 = int64_t(n) * int64_t(k);
    if (count64 > 1024 || groups < count64) return false;
    const int count = int(count64);
    const int threads = std::max(32 * n, ((count + 31) / 32) * 32);
    if (threads > 1024) return false;
    const bool stats = tqllm::debug_on("mem");
    if (k == 8) {
        topk_dedup_k<8><<<1, unsigned(threads), 0, stream>>>(
            logits, ids, weights, shared_weights, e, k, scale, n, slot_of, slots, gu, dn, groups, stats, tail_r,
            renorm ? 1 : 0);
    } else {
        topk_dedup_k<0><<<1, unsigned(threads), 0, stream>>>(
            logits, ids, weights, shared_weights, e, k, scale, n, slot_of, slots, gu, dn, groups, stats, tail_r,
            renorm ? 1 : 0);
    }
    tqllm_hip::check_launch("moe_topk_dedup");
    return true;
}

void moe_dedup_stats(unsigned long long out[3]) {
    if (!out) throw std::invalid_argument("moe_dedup_stats: null out");
    const hipError_t e = hipMemcpyFromSymbol(out, HIP_SYMBOL(g_dedup_stats), sizeof(unsigned long long) * 3u);
    if (e != hipSuccess) {
        (void) hipGetLastError();
        out[0] = out[1] = out[2] = 0ull;
    }
}

void moe_group_slots(const int * slots, int count, int experts, int cap, int * counts, int * groups,
                     cudaStream_t stream) {
    if (!slots || !counts || !groups || count <= 0 || experts <= 0 || cap <= 0)
        throw std::invalid_argument("moe_group_slots: invalid shape or pointer");
    const hipError_t me = hipMemsetAsync(counts, 0, size_t(experts) * sizeof(int), stream);
    if (me != hipSuccess) {
        (void) hipGetLastError();
        throw std::runtime_error(std::string("moe_group_slots: hipMemsetAsync: ") + hipGetErrorString(me));
    }
    const unsigned grid = unsigned((int64_t(count) + 255) / 256);
    moe_group_slots_k<<<grid, 256, 0, stream>>>(slots, count, experts, cap, counts, groups);
    tqllm_hip::check_launch("moe_group_slots");
}

void ep_local_ids(const int * ids, int A, const int * peer_ids, int Ap, int rank, int cap, int * local_ids,
                  cudaStream_t stream) {
    if (A < 0 || Ap < 0 || (rank & ~1) != 0 || cap < 0) throw std::invalid_argument("ep_local_ids: invalid shape");
    if (A + Ap > 0) {
        ep_local_ids_k<<<unsigned((A + Ap + 127) / 128), 128, 0, stream>>>(ids, A, peer_ids, Ap, rank, cap, local_ids);
        tqllm_hip::check_launch("ep_local_ids");
    }
}

void ep_gather(const __nv_bfloat16 * ed, int A, const int * peer_ids, int Ap, int rank, int cap, __nv_bfloat16 * send,
               int h, cudaStream_t stream) {
    if (Ap > 0 && cap > 0) {
        ep_gather_k<<<unsigned(Ap), 256, 0, stream>>>(ed, A, peer_ids, rank, cap, send, h, Ap);
        tqllm_hip::check_launch("ep_gather");
    }
}

void ep_scatter(const __nv_bfloat16 * recv, const int * ids, int A, int rank, int cap, __nv_bfloat16 * ed,
                int h, cudaStream_t stream) {
    if (A > 0 && cap > 0) {
        ep_scatter_k<<<unsigned(A), 256, 0, stream>>>(recv, ids, A, rank, cap, ed, h);
        tqllm_hip::check_launch("ep_scatter");
    }
}

void moe_cpu_post(const int * ids, int n, int k, int kv, const int * cpu_slot, int layer, const __half * x, int hidden,
                  MoeCpuLink link, cudaStream_t stream, MoeResLink res) {
    if (!ids || !cpu_slot || !x || !link.req || !link.x || !link.job || !link.want || !link.asg || !link.count ||
        n <= 0 || n > tqllm::MoeCpuReq::kMaxTokens || k <= 0 || kv < k || hidden <= 0 || (hidden % 8) != 0 ||
        int64_t(n - 1) * int64_t(kv) + int64_t(k) > tqllm::MoeCpuReq::kMaxAssign) {
        throw std::invalid_argument("moe_cpu_post: invalid shape or pointer");
    }
    if (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(link.x)) & 15u) != 0u) {
        throw std::invalid_argument("moe_cpu_post: x and link.x must be 16-byte aligned");
    }
    if (res.remap && !res.cold_slot) {
        throw std::invalid_argument("moe_cpu_post: a resident table needs the cold slots");
    }
    cpu_post_k<<<1, 256, 0, stream>>>(ids, n, k, kv, cpu_slot, layer, x, hidden,
                                      static_cast<tqllm::MoeCpuReq *>(link.req), link.x,
                                      link.job, link.want, link.asg, link.count, res);
    tqllm_hip::check_launch("moe_cpu_post");
}

void moe_res_count(const int * log, int stride, int layers, int col0, int cols, int k, int experts,
                   unsigned long long * counts, cudaStream_t stream) {
    if (cols <= 0 || layers <= 0) return;
    if (col0 < 0 || (col0 + cols) * k > stride) throw std::invalid_argument("moe_res_count: columns outside the log");
    res_count_k<<<dim3(1u, unsigned(layers)), 128, 0, stream>>>(log, stride, col0 * k, cols * k, experts, counts);
    tqllm_hip::check_launch("moe_res_count");
}

void moe_cpu_wait(MoeCpuLink link, __nv_bfloat16 * out, int hidden, cudaStream_t stream) {
    if (!link.out || !link.done || !link.want || !link.asg || !link.count || !out || hidden <= 0 || (hidden % 8) != 0) {
        throw std::invalid_argument("moe_cpu_wait: invalid pointer or shape");
    }
    if (((reinterpret_cast<uintptr_t>(link.out) | reinterpret_cast<uintptr_t>(out)) & 7u) != 0u) {
        throw std::invalid_argument("moe_cpu_wait: link.out and out must be 8-byte aligned");
    }
    const uint64_t timeout_ticks = cpu_wait_timeout_ticks(stream);
    cpu_wait_k<<<8, 256, 0, stream>>>(link.want, link.done, link.out, link.asg, link.count, out, hidden, timeout_ticks);
    tqllm_hip::check_launch("moe_cpu_wait");
}

}  // namespace tqllm_cuda
