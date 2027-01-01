#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include "moe_kernels.cuh"
#include "moe_cpu_link.hpp"
#include "core/debug.hpp"
#include "core/platform/cuda_device.cuh"
#include "formats/weight/quant_kernels.cuh"
#include <math_constants.h>

namespace tqllm_cuda {
namespace {
__device__ __forceinline__ float safe_prob(float p) { return isfinite(p) ? p : 0.f; }
__device__ float router_value(float value) { return value; }
__device__ float router_value(__half value) { return __half2float(value); }
template<class Input> __global__ void router_k(const float * w, const float * shared, const Input * x, float * logits,
                         int h, int e) {
    const int row = blockIdx.x, token = blockIdx.y;
    const float * wr = row == e ? shared : w + int64_t(row) * h;
    const Input * xr = x + int64_t(token) * h;
    float sum = 0.f;
    for (int j = threadIdx.x; j < h; j += blockDim.x) sum += wr[j] * router_value(xr[j]);
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
    __shared__ float partial[8];
    if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        sum = threadIdx.x < 8 ? partial[threadIdx.x] : 0.f;
        for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
        if (threadIdx.x == 0) logits[int64_t(token) * (e + 1) + row] = sum;
    }
}

// Several tokens: one block per router row, so the row is read from memory once and the other tokens hit the cache.
// Each (row, token) sum keeps router_k's per-thread order and reduction tree: logits bit-identical to router_k.
constexpr int kRouterTok = 8;
template<class Input> __global__ void router_rows_k(const float * w, const float * shared, const Input * x, float * logits,
                                                    int h, int e, int n) {
    const int row = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const float * wr = row == e ? shared : w + int64_t(row) * h;
    __shared__ float partial[kRouterTok][8];
    for (int t0 = 0; t0 < n; t0 += kRouterTok) {
        const int nt = min(kRouterTok, n - t0);
        float sum[kRouterTok];
#pragma unroll
        for (int t = 0; t < kRouterTok; ++t) sum[t] = 0.f;
        for (int j = threadIdx.x; j < h; j += blockDim.x) {
            const float wv = wr[j];
#pragma unroll
            for (int t = 0; t < kRouterTok; ++t)
                if (t < nt) sum[t] += wv * router_value(x[int64_t(t0 + t) * h + j]);
        }
#pragma unroll
        for (int t = 0; t < kRouterTok; ++t) {
            float v = sum[t];
            for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
            if (!lane) partial[t][warp] = v;
        }
        __syncthreads();
        for (int t = warp; t < nt; t += 8) {
            float v = lane < 8 ? partial[t][lane] : 0.f;
            for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
            if (!lane) logits[int64_t(t0 + t) * (e + 1) + row] = v;
        }
        __syncthreads();
    }
}

__global__ void topk_k(const float * logits, int * ids, float * weights, float * shared_weights,
                       int e, int k, float scale) {
    // 256 threads. Reductions use warp shuffles; the softmax sum keeps the same pairing order as a 256-wide tree
    // (128, 64, 32 in shared memory, then 16..1 within warp 0), so every probability is bit-identical. Max and argmax
    // (ties -> lower index) do not depend on the order.
    const int token = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float * x = logits + int64_t(token) * (e + 1);
    extern __shared__ float probs[];
    __shared__ float reduce[256];
    __shared__ int indices[8];
    __shared__ float selected_sum;
    float m = -CUDART_INF_F;
    for (int j = tid; j < e; j += blockDim.x) m = fmaxf(m, x[j]);
    for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    if (!lane) reduce[warp] = m;
    __syncthreads();
    m = reduce[0]; for (int w = 1; w < 8; ++w) m = fmaxf(m, reduce[w]);
    __syncthreads();
    float sum = 0.f;
    for (int j = tid; j < e; j += blockDim.x) { probs[j] = expf(x[j] - m); sum += probs[j]; }
    reduce[tid] = sum;
    __syncthreads();
    for (int d = 128; d >= 32; d >>= 1) { if (tid < d) reduce[tid] += reduce[tid + d]; __syncthreads(); }
    if (warp == 0) {
        sum = reduce[tid];
        for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
        if (!lane) reduce[0] = sum;
    }
    __syncthreads();
    sum = reduce[0];
    for (int j = tid; j < e; j += blockDim.x) probs[j] = safe_prob(probs[j] / sum);
    if (!tid) selected_sum = 0.f;
    __syncthreads();
    for (int i = 0; i < k; ++i) {
        float value = -CUDART_INF_F; int best = e;
        for (int j = tid; j < e; j += blockDim.x)
            if (probs[j] > value || (probs[j] == value && j < best)) { value = probs[j]; best = j; }
        for (int d = 16; d; d >>= 1) {
            const float v = __shfl_down_sync(0xffffffffu, value, d); const int b = __shfl_down_sync(0xffffffffu, best, d);
            if (v > value || (v == value && b < best)) { value = v; best = b; }
        }
        if (!lane) { reduce[warp] = value; indices[warp] = best; }
        __syncthreads();
        if (!tid) {
            value = reduce[0]; best = indices[0];
            for (int w = 1; w < 8; ++w) if (reduce[w] > value || (reduce[w] == value && indices[w] < best)) { value = reduce[w]; best = indices[w]; }
            if (best < 0 || best >= e) { best = 0; value = 0.f; }
            const float wv = safe_prob(probs[best]);
            ids[int64_t(token) * k + i] = best;
            weights[int64_t(token) * k + i] = wv;
            selected_sum += wv;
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

// One warp per token, bit-identical to topk_k: lane l plays the 256-thread block's threads l + 32 q (q < 8), with the
// same per-thread sums (j = t, t + 256, ...), the same 128/64/32 tree and the same final warp reduction; the argmax rule
// (larger value, ties -> lower index) has one answer whatever the order. No block barriers.
template <int R, int K_FIX = 0>
__device__ __forceinline__ void topk_warp_body(const float * logits, int * ids, float * weights, float * shared_weights, int e, int k, float scale,
                                               int token, int lane, int * s_ids = nullptr) {
    const int kk = K_FIX > 0 ? K_FIX : k;
    const float * x = logits + int64_t(token) * (e + 1);
    const float shared_logit = x[e];  // loaded with the row (read at the end)
    float p[8][R];
    float m = -CUDART_INF_F;
#pragma unroll
    for (int q = 0; q < 8; ++q)
#pragma unroll
        for (int r = 0; r < R; ++r) { const int j = lane + 32 * q + 256 * r; p[q][r] = j < e ? x[j] : -CUDART_INF_F; m = fmaxf(m, p[q][r]); }
    for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    float s[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        s[q] = 0.f;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int j = lane + 32 * q + 256 * r;
            if (j < e) { p[q][r] = expf(p[q][r] - m); s[q] += p[q][r]; }
            else p[q][r] = -2.f;
        }
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) s[q] += s[q + 4];
#pragma unroll
    for (int q = 0; q < 2; ++q) s[q] += s[q + 2];
    float sum = s[0] + s[1];
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
    sum = __shfl_sync(0xffffffffu, sum, 0);
#pragma unroll
    for (int q = 0; q < 8; ++q)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int j = lane + 32 * q + 256 * r;
            if (j < e) p[q][r] = safe_prob(p[q][r] / sum);
        }
    float selected = 0.f;
    // For kk <= 32, each lane holds one winner (lane == i) in scalar registers instead of a
    // lane-0 kept[32] array, avoiding local-array stack/scratch spills and enabling coalesced
    // parallel stores across the warp.
    float my_wv = 0.f;
    int my_id = 0;
#pragma unroll
    for (int i = 0; i < (K_FIX > 0 ? K_FIX : kk); ++i) {
        float value = -CUDART_INF_F; int best = e;
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int j = lane + 32 * q + 256 * r;
                if (j < e && (p[q][r] > value || (p[q][r] == value && j < best))) { value = p[q][r]; best = j; }
            }
#if __CUDA_ARCH__ >= 800
        // the same winner in two warp reductions: the largest value (its bits in an order-preserving unsigned form; a lane's
        // value is never NaN), then the lowest index among the lanes that hold it
        {
            const unsigned bits = __float_as_uint(value), key = bits & 0x80000000u ? ~bits : bits | 0x80000000u;
            const unsigned top = __reduce_max_sync(0xffffffffu, key);
            best = int(__reduce_min_sync(0xffffffffu, key == top ? unsigned(best) : 0xffffffffu));
            value = __uint_as_float(top & 0x80000000u ? top & 0x7fffffffu : ~top);
        }
#else
        for (int d = 16; d; d >>= 1) {
            const float v = __shfl_xor_sync(0xffffffffu, value, d); const int b = __shfl_xor_sync(0xffffffffu, best, d);
            if (v > value || (v == value && b < best)) { value = v; best = b; }
        }
#endif
        if (best < 0 || best >= e) { best = 0; value = 0.f; }
        const float wv = safe_prob(value);
        if (kk <= 32) {
            if (lane == i) { my_id = best; my_wv = wv; }
        } else if (!lane) {
            ids[int64_t(token) * kk + i] = best;
            if (s_ids) s_ids[int64_t(token) * kk + i] = best;
            weights[int64_t(token) * kk + i] = wv;
        }
        selected += wv;
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int q = 0; q < 8; ++q) if (lane + 32 * q + 256 * r == best) p[q][r] = -1.f;
    }
    const float total = fmaxf(selected, 6.103515625e-5f);
    const float factor = (scale == 0.f ? 1.f : scale) / total;
    if (kk <= 32) {
        if (lane < kk) {
            ids[int64_t(token) * kk + lane] = my_id;
            if (s_ids) s_ids[int64_t(token) * kk + lane] = my_id;
            weights[int64_t(token) * kk + lane] = my_wv * factor;
        }
    } else if (!lane) {
        for (int i = 0; i < kk; ++i) weights[int64_t(token) * kk + i] *= factor;
    }
    if (!lane) shared_weights[token] = 1.f / (1.f + expf(-shared_logit));
}
template <int R>
__global__ void topk_warp_k(const float * logits, int * ids, float * weights, float * shared_weights, int e, int k, float scale) {
    topk_warp_body<R>(logits, ids, weights, shared_weights, e, k, scale, blockIdx.x, threadIdx.x);
}
template <int R>
__global__ void topk_warp_slots_k(const float * logits, const int * slot_of, int * ids, int * slots, float * weights,
                                  float * shared_weights, int e, int k, float scale, int tail_r, int tail_renorm) {
    topk_warp_body<R>(logits, ids, weights, shared_weights, e, k, scale, blockIdx.x, threadIdx.x);
    __syncthreads();  // ensure lane 0 observes parallel warp stores to ids/weights before tail_skip and slot lookup
    const int lane = threadIdx.x, token = blockIdx.x;
    if (!lane) {
        int * id = ids + int64_t(token) * k;
        int * sl = slots + int64_t(token) * k;
        float * w = weights + int64_t(token) * k;
        if (tail_r > 0) {
            float all = 0.f, off = 0.f;
            for (int i = 0; i < k; ++i) { all += w[i]; if (i >= tail_r - 1) off += w[i]; }
            const float f = tail_renorm && all - off > 0.f ? all / (all - off) : 1.f;
            for (int i = 0; i < k; ++i) {
                if (i >= tail_r - 1) { w[i] = 0.f; id[i] = id[0]; }
                else if (tail_renorm) w[i] *= f;
            }
        }
        for (int i = 0; i < k; ++i) sl[i] = slot_of[id[i]];
    }
}
// Two routings in one launch (blockIdx.y picks the set): each token's selection is topk_warp_k's.
struct TopkSet { const float * logits; int * ids; float * weights; float * shared_weights; };
template <int R>
__global__ void topk_warp2_k(TopkSet a, TopkSet b, int e, int k, float scale) {
    const TopkSet & t = blockIdx.y ? b : a;
    topk_warp_body<R>(t.logits, t.ids, t.weights, t.shared_weights, e, k, scale, blockIdx.x, threadIdx.x);
}

__global__ void group_k(const int * ids, int * counts, int * groups, int n, int k) {
    const int group = blockIdx.x * blockDim.x + threadIdx.x;
    if (group < n * k) {
        const int expert = ids[group];
        if (expert < 0) return;
        const int slot = atomicAdd(counts + expert, 1);
        groups[int64_t(expert) * n + slot] = group;
    }
}

__device__ __forceinline__ int cold_of(const int * cold_slot, const int * remap, int e) {
    const int c = cold_slot[e];
    return remap && c >= 0 ? remap[c] : c;
}
__global__ void split_ids_k(const int * ids, const int * hot_slot, const int * cold_slot, int * hot_ids, int * cold_ids,
                            int count, const int * remap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) { const int e = ids[i]; hot_ids[i] = hot_slot[e]; cold_ids[i] = cold_of(cold_slot, remap, e); }
}
__global__ void count_k(const int * ids, unsigned long long * counts, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) atomicAdd(counts + ids[i], 1ull);
}

__global__ void swiglu_k(const __nv_bfloat16 * gate, const __nv_bfloat16 * up, __half * act, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const float g = __bfloat162float(gate[i]), u = __bfloat162float(up[i]);
        const auto v = __float2bfloat16_rn(g / (1.f + expf(-g)) * u);
        act[i] = __float2half_rn(__bfloat162float(v));
    }
}

__global__ void sum_strided_k(const __nv_bfloat16 * routed, int slots, const __nv_bfloat16 * shared, int shared_ld,
                              const float * weights, const float * shared_weights, __nv_bfloat16 * out, int h, int k, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const int token = i / h, j = i % h;
        float sum = 0.f;
        for (int s = 0; s < k; ++s)
            sum += weights[int64_t(token) * k + s] * __bfloat162float(routed[(int64_t(token) * slots + s) * h + j]);
        sum += shared_weights[token] * __bfloat162float(shared[int64_t(token) * shared_ld + j]);
        out[i] = __float2bfloat16_rn(sum);
    }
}
__global__ void extend_ids_k(const int * ids, const int * hot_slot, const int * cold_slot, int * out, int * cold_out, int k, int count,
                             int extra, const int * remap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int t = i / (k + 1), s = i % (k + 1);
    if (s == k) {
        out[i] = extra;
        if (cold_out) cold_out[i] = -1;
        return;
    }
    const int e = ids[t * k + s];
    out[i] = hot_slot ? hot_slot[e] : e;
    if (cold_out) cold_out[i] = cold_of(cold_slot, remap, e);
}
__global__ void sum_k(const __nv_bfloat16 * routed, const __nv_bfloat16 * shared, const float * weights,
                      const float * shared_weights, __nv_bfloat16 * out, int h, int k, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const int token = i / h, j = i % h;
        float sum = 0.f;
        for (int s = 0; s < k; ++s)
            sum += weights[int64_t(token) * k + s] * __bfloat162float(routed[(int64_t(token) * k + s) * h + j]);
        sum += shared_weights[token] * __bfloat162float(shared[i]);
        out[i] = __float2bfloat16_rn(sum);
    }
}
}  // namespace

void moe_router(const float * router, const float * shared, const __half * x, float * logits,
                int h, int e, int n, cudaStream_t stream) {
    if (h <= 0 || e <= 0 || n <= 0) throw std::invalid_argument("moe_router: invalid shape");
    if (n > 1) router_rows_k<<<unsigned(e + 1), 256, 0, stream>>>(router, shared, x, logits, h, e, n);
    else router_k<<<dim3(unsigned(e + 1), 1u), 256, 0, stream>>>(router, shared, x, logits, h, e);
}
void moe_router_f32(const float * router, const float * shared, const float * x, float * logits,
                    int h, int e, int n, cudaStream_t stream) {
    if (h <= 0 || e <= 0 || n <= 0 || !router || !shared || !x || !logits)
        throw std::invalid_argument("moe_router_f32: invalid shape or pointer");
    router_k<<<dim3(unsigned(e + 1), unsigned(n)), 256, 0, stream>>>(router, shared, x, logits, h, e);
}
__global__ void skip_weights_k(float * w, const int * skip, int n, int topk, int renorm) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    float * r = w + int64_t(t) * topk; const int * m = skip + int64_t(t) * topk;
    float all = 0.f, cut = 0.f;
    for (int i = 0; i < topk; ++i) { all += r[i]; if (m[i]) cut += r[i]; }
    const float f = renorm && all - cut > 0.f ? all / (all - cut) : 1.f;
    for (int i = 0; i < topk; ++i) r[i] = m[i] ? 0.f : renorm ? r[i] * f : r[i];
}
__global__ void tail_skip_k(int * ids, float * w, int n, int topk, int r, int renorm) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    float * x = w + int64_t(t) * topk; int * id = ids + int64_t(t) * topk;
    float all = 0.f, off = 0.f;
    for (int i = 0; i < topk; ++i) { all += x[i]; if (i >= r - 1) off += x[i]; }
    const float f = renorm && all - off > 0.f ? all / (all - off) : 1.f;
    for (int i = 0; i < topk; ++i) {
        if (i >= r - 1) { x[i] = 0.f; id[i] = id[0]; }
        else if (renorm) x[i] *= f;
    }
}
void moe_tail_skip(int * ids, float * weights, int n, int topk, int r, bool renorm, cudaStream_t stream) {
    if (n <= 0 || topk <= 0 || !ids || !weights) throw std::invalid_argument("moe_tail_skip: invalid shape or pointer");
    if (r <= 0) return;
    tail_skip_k<<<(n + 127) / 128, 128, 0, stream>>>(ids, weights, n, topk, r, renorm ? 1 : 0);
}
void moe_skip_weights(float * weights, const int * skip, int n, int topk, bool renorm, cudaStream_t stream) {
    if (n <= 0 || topk <= 0 || !weights || !skip) throw std::invalid_argument("moe_skip_weights: invalid shape or pointer");
    skip_weights_k<<<(n + 127) / 128, 128, 0, stream>>>(weights, skip, n, topk, renorm ? 1 : 0);
}
void moe_topk(const float * logits, int * ids, float * weights, float * shared_weights,
              int e, int k, int n, float scale, cudaStream_t stream) {
    if (e <= 0 || e > 4096 || k <= 0 || k > e || n <= 0)
        throw std::invalid_argument("moe_topk: invalid shape");
    moe_topk_variant(logits, ids, weights, shared_weights, e, k, n, scale, true, stream);  // one warp per token
}
void moe_topk_variant(const float * logits, int * ids, float * weights, float * shared_weights,
                      int e, int k, int n, float scale, bool warp, cudaStream_t stream) {
    if (e <= 0 || e > 4096 || k <= 0 || k > e || n <= 0) throw std::invalid_argument("moe_topk: invalid shape");
    if (warp && e <= 256) topk_warp_k<1><<<n, 32, 0, stream>>>(logits, ids, weights, shared_weights, e, k, scale);
    else if (warp && e <= 512) topk_warp_k<2><<<n, 32, 0, stream>>>(logits, ids, weights, shared_weights, e, k, scale);
    else if (warp && e <= 1024) topk_warp_k<4><<<n, 32, 0, stream>>>(logits, ids, weights, shared_weights, e, k, scale);
    else topk_k<<<n, 256, size_t(e) * sizeof(float), stream>>>(logits, ids, weights, shared_weights, e, k, scale);
}
// Parallel 256-thread (8-warp) softmax + top-k + slot_of body for e <= 256 (one expert per thread).
__device__ __forceinline__ void topk_slots_256_body(const float * row, const int * slot_of, int * ids, int * slots,
                                                    float * weights, float * shared_weights, int token, int e, int k,
                                                    float scale, int tail_r, int tail_renorm) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float v = tid < e ? __ldcg(&row[tid]) : -CUDART_INF_F;
    __shared__ float ws[8], red[256];
    __shared__ int wi[8];
    __shared__ float smx, ssum;
    __shared__ int sel_id[32];
    __shared__ float sel_w[32];
    float m = v;
    for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    if (!lane) ws[warp] = m;
    __syncthreads();
    if (!warp) {
        float x = lane < 8 ? ws[lane] : -CUDART_INF_F;
        for (int d = 4; d; d >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, d));
        if (!lane) smx = x;
    }
    __syncthreads();
    const float mx = smx;
    float p = tid < e ? expf(v - mx) : 0.f;
    // Same 128/64/32 shared-memory tree + warp-0 __shfl_down_sync as topk_k / topk_warp_body.
    red[tid] = p;
    __syncthreads();
    for (int d = 128; d >= 32; d >>= 1) {
        if (tid < d) red[tid] += red[tid + d];
        __syncthreads();
    }
    if (!warp) {
        float s = red[tid];
        for (int d = 16; d; d >>= 1) s += __shfl_down_sync(0xffffffffu, s, d);
        if (!lane) ssum = s;
    }
    __syncthreads();
    p = tid < e ? safe_prob(p / ssum) : -2.f;
    float selected = 0.f;
    for (int i = 0; i < k; ++i) {
        float bv = p; int bi = tid < e ? tid : e;
#if __CUDA_ARCH__ >= 800
        {
            const unsigned bits = __float_as_uint(bv), key = bits & 0x80000000u ? ~bits : bits | 0x80000000u;
            const unsigned top = __reduce_max_sync(0xffffffffu, key);
            bi = int(__reduce_min_sync(0xffffffffu, key == top ? unsigned(bi) : 0xffffffffu));
            bv = __uint_as_float(top & 0x80000000u ? top & 0x7fffffffu : ~top);
        }
#else
        for (int d = 16; d; d >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, d); const int oi = __shfl_xor_sync(0xffffffffu, bi, d);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
#endif
        if (!lane) { ws[warp] = bv; wi[warp] = bi; }
        __syncthreads();
        if (!warp) {
            float wv = lane < 8 ? ws[lane] : -CUDART_INF_F;
            int wbi = lane < 8 ? wi[lane] : e;
            for (int d = 4; d; d >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, wv, d); const int oi = __shfl_xor_sync(0xffffffffu, wbi, d);
                if (ov > wv || (ov == wv && oi < wbi)) { wv = ov; wbi = oi; }
            }
            if (!lane) {
                if (wbi < 0 || wbi >= e) { wbi = 0; wv = 0.f; }
                sel_id[i] = wbi;
                sel_w[i] = safe_prob(wv);
            }
        }
        __syncthreads();
        if (tid == sel_id[i]) p = -1.f;
        selected += sel_w[i];
    }
    if (!tid) shared_weights[token] = 1.f / (1.f + expf(-__ldcg(&row[e])));
    if (tid < k) {
        const float factor = (scale == 0.f ? 1.f : scale) / fmaxf(selected, 6.103515625e-5f);
        float w = sel_w[tid] * factor;
        int id = sel_id[tid];
        if (tail_r > 0) {
            float all = 0.f, off = 0.f;
            for (int i = 0; i < k; ++i) { const float wi_v = sel_w[i] * factor; all += wi_v; if (i >= tail_r - 1) off += wi_v; }
            const float f = tail_renorm && all - off > 0.f ? all / (all - off) : 1.f;
            if (tid >= tail_r - 1) { w = 0.f; id = sel_id[0]; }
            else if (tail_renorm) w *= f;
        }
        ids[int64_t(token) * k + tid] = id;
        weights[int64_t(token) * k + tid] = w;
        slots[int64_t(token) * k + tid] = slot_of[id];
    }
}
__global__ void __launch_bounds__(256) topk_slots_256_k(const float * logits, const int * slot_of, int * ids, int * slots,
                                                        float * weights, float * shared_weights, int e, int k, float scale,
                                                        int tail_r, int tail_renorm) {
    const int token = blockIdx.x;
    topk_slots_256_body(logits + int64_t(token) * (e + 1), slot_of, ids, slots, weights, shared_weights, token, e, k, scale, tail_r, tail_renorm);
}
static __device__ unsigned g_route_done = 0u;
__global__ void __launch_bounds__(256) route_topk_slots_256_f32_k(const float * __restrict__ w_gate, const float * __restrict__ w_shared,
                                                                  const float * __restrict__ x, float * __restrict__ logits,
                                                                  const int * __restrict__ slot_of, int * __restrict__ ids,
                                                                  int * __restrict__ slots, float * __restrict__ weights,
                                                                  float * __restrict__ shared_weights, int e, int h, int k,
                                                                  float scale, int tail_r, int tail_renorm) {
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float4 * wr = reinterpret_cast<const float4 *>(row < e ? w_gate + int64_t(row) * h : w_shared);
    const float4 * xr = reinterpret_cast<const float4 *>(x);
    const int n4 = h >> 2;
    float sum = 0.f;
    // Match fn_gemv_f32_k<1> dot-product and warp-reduction order bit-for-bit.
    if (h == 2048) {
        const float4 w0 = __ldg(wr + tid), w1 = __ldg(wr + tid + 256);
        const float4 x0 = __ldg(xr + tid);
        sum += w0.x * x0.x + w0.y * x0.y + w0.z * x0.z + w0.w * x0.w;
        const float4 x1 = __ldg(xr + tid + 256);
        sum += w1.x * x1.x + w1.y * x1.y + w1.z * x1.z + w1.w * x1.w;
    } else {
        for (int i = tid; i < n4; i += 256) {
            const float4 a = __ldg(wr + i), b = __ldg(xr + i);
            sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    }
    for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    __shared__ float ws[8];
    __shared__ int is_last;
    if (!lane) ws[warp] = sum;
    __syncthreads();
    if (!tid) {
        float tot = 0.f;
        for (int q = 0; q < 8; ++q) tot += ws[q];
        __stcg(&logits[row], tot);
        __threadfence();
        const unsigned prev = atomicAdd(&g_route_done, 1u);
        is_last = (prev == unsigned(e)) ? 1 : 0;
        if (is_last) atomicExch(&g_route_done, 0u);
    }
    __syncthreads();
    if (is_last) {
        __threadfence();
        if ((e == 256 || e == 128) && k <= 32 && tail_r == 0) {
            if (warp == 0) {
                float vals[8], st[8];
                float mx = -CUDART_INF_F;
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const int idx = s * 32 + lane;
                    vals[s] = idx < e ? __ldcg(&logits[idx]) : -CUDART_INF_F;
                    mx = fmaxf(mx, vals[s]);
                }
                for (int d = 16; d; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
                // Match topk_warp_body<1> tree reduction and division order bit-for-bit.
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const int idx = s * 32 + lane;
                    vals[s] = idx < e ? expf(vals[s] - mx) : 0.f;
                    st[s] = vals[s];
                }
#pragma unroll
                for (int q = 0; q < 4; ++q) st[q] += st[q + 4];
#pragma unroll
                for (int q = 0; q < 2; ++q) st[q] += st[q + 2];
                float psum = st[0] + st[1];
                for (int d = 16; d; d >>= 1) psum += __shfl_down_sync(0xffffffffu, psum, d);
                psum = __shfl_sync(0xffffffffu, psum, 0);
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const int idx = s * 32 + lane;
                    vals[s] = idx < e ? safe_prob(vals[s] / psum) : -2.f;
                }
                float selected = 0.f;
                int sel_id = 0;
                float sel_w = 0.f;
                for (int i = 0; i < k; ++i) {
                    float bv = vals[0];
                    int bi = lane;
#pragma unroll
                    for (int s = 1; s < 8; ++s) {
                        const int idx = s * 32 + lane;
                        if (idx < e && vals[s] > bv) { bv = vals[s]; bi = idx; }
                    }
                    for (int d = 16; d; d >>= 1) {
                        const float ov = __shfl_xor_sync(0xffffffffu, bv, d);
                        const int oi = __shfl_xor_sync(0xffffffffu, bi, d);
                        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                    }
                    if (bi < 0 || bi >= e) { bi = 0; bv = 0.f; }
                    bv = safe_prob(bv);
#pragma unroll
                    for (int s = 0; s < 8; ++s) if (bi == s * 32 + lane) vals[s] = -2.f;
                    if (lane == i) { sel_id = bi; sel_w = bv; }
                    selected += bv;
                }
                if (lane == 0) shared_weights[0] = 1.f / (1.f + expf(-__ldcg(&logits[e])));
                if (lane < k) {
                    const float factor = (scale == 0.f ? 1.f : scale) / fmaxf(selected, 6.103515625e-5f);
                    ids[lane] = sel_id;
                    weights[lane] = sel_w * factor;
                    slots[lane] = slot_of[sel_id];
                }
            }
            return;
        }
        topk_slots_256_body(logits, slot_of, ids, slots, weights, shared_weights, 0, e, k, scale, tail_r, tail_renorm);
    }
}
void moe_route_topk_slots_f32(const float * w_gate, const float * w_shared, const float * x, float * logits,
                              const int * slot_of, int * ids, int * slots, float * weights, float * shared_weights,
                              int e, int h, int k, float scale, int tail_r, bool tail_renorm, cudaStream_t stream) {
    if (e <= 0 || e > 256 || h <= 0 || k <= 0 || k > 32 || k > e || (h & 3) || !w_gate || !w_shared || !x ||
        !logits || !slot_of || !ids || !slots || !weights || !shared_weights)
        throw std::invalid_argument("moe_route_topk_slots_f32: invalid shape");
    if (((uintptr_t(w_gate) | uintptr_t(w_shared) | uintptr_t(x)) & 15u) != 0u) {
        moe_router_f32(w_gate, w_shared, x, logits, h, e, 1, stream);
        moe_topk_slots(logits, slot_of, ids, slots, weights, shared_weights, e, k, 1, scale, tail_r, tail_renorm, stream);
        return;
    }
    route_topk_slots_256_f32_k<<<e + 1, 256, 0, stream>>>(w_gate, w_shared, x, logits, slot_of, ids, slots, weights,
                                                          shared_weights, e, h, k, scale, tail_r, tail_renorm ? 1 : 0);
}
static __device__ __forceinline__ int float_to_ord(float f) {
    const int b = __float_as_int(f);
    return b >= 0 ? b : int(unsigned(~b) | 0x80000000u);
}
static __device__ __forceinline__ float ord_to_float(int o) {
    return __int_as_float(o >= 0 ? o : int(unsigned(~o) | 0x80000000u));
}
__global__ void __launch_bounds__(256) logits_row_max_k(const float * __restrict__ logits, int V, int * __restrict__ row_max_bits) {
    const int row = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float * src = logits + int64_t(row) * V;
    const int stride = int(gridDim.x) * 256;
    float m = -CUDART_INF_F;
    for (int i = int(blockIdx.x) * 256 + tid; i < V; i += stride) m = fmaxf(m, __ldg(src + i));
    for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    __shared__ float ws[8];
    if (!lane) ws[warp] = m;
    __syncthreads();
    if (!warp) {
        float x = lane < 8 ? ws[lane] : -CUDART_INF_F;
        for (int d = 4; d; d >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, d));
        if (!lane) atomicMax(&row_max_bits[row], float_to_ord(x));
    }
}
__global__ void __launch_bounds__(256) logits_filter_exp_k(const float * __restrict__ logits, int V, float inv_temp, float delta_thresh,
                                                           const int * __restrict__ row_max_bits, float * __restrict__ out_p,
                                                           int * __restrict__ out_id, int * __restrict__ out_count, int max_cand) {
    const int row = blockIdx.y, tid = threadIdx.x;
    const float mx = ord_to_float(row_max_bits[row]);
    const float cut = mx + delta_thresh;
    const float * src = logits + int64_t(row) * V;
    const int stride = int(gridDim.x) * 256;
    float * dp = out_p + int64_t(row) * max_cand;
    int * di = out_id + int64_t(row) * max_cand;
    for (int i = int(blockIdx.x) * 256 + tid; i < V; i += stride) {
        const float v = __ldg(src + i);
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
void logits_filter_exp(const float * logits, int V, int n, float temp, float min_p,
                       int * row_max_bits, float * out_p, int * out_id, int * out_count, int max_cand, cudaStream_t stream) {
    if (!logits || !row_max_bits || !out_p || !out_id || !out_count || V <= 0 || n <= 0 || temp <= 0.f || max_cand <= 0)
        throw std::invalid_argument("logits_filter_exp: invalid args");
    logits_filter_init_k<<<1, 32, 0, stream>>>(row_max_bits, out_count, n);
    const unsigned bx = unsigned(std::min(64, std::max(1, (V + 255) / 256)));
    logits_row_max_k<<<dim3(bx, unsigned(n)), 256, 0, stream>>>(logits, V, row_max_bits);
    const float delta_thresh = std::log(min_p) * temp;
    logits_filter_exp_k<<<dim3(bx, unsigned(n)), 256, 0, stream>>>(logits, V, 1.f / temp, delta_thresh,
                                                                   row_max_bits, out_p, out_id, out_count, max_cand);
}
__global__ void __launch_bounds__(256) logits_filter_exp_packed_k(const float * __restrict__ logits, int V,
                                                                  const float * __restrict__ d_params,
                                                                  const int * __restrict__ row_max_bits,
                                                                  FilterCand * __restrict__ out_cand,
                                                                  int * __restrict__ out_count, int max_cand) {
    const int row = blockIdx.y, tid = threadIdx.x, lane = tid & 31;
    const float inv_temp = d_params[0];
    const float delta_thresh = d_params[1];
    const float mx = ord_to_float(row_max_bits[row]);
    const float cut = mx + delta_thresh;
    const float * src = logits + int64_t(row) * V;
    const int stride = int(gridDim.x) * 256;
    FilterCand * dst = out_cand + int64_t(row) * max_cand;
    for (int base = int(blockIdx.x) * 256; base < V; base += stride) {
        const int i = base + tid;
        const bool in_range = i < V;
        const float v = in_range ? __ldg(src + i) : 0.f;
        const bool keep = in_range && (v > cut);
        const unsigned mask = __ballot_sync(0xffffffffu, keep);
        if (mask) {
            int pos0 = 0;
            if (lane == 0) pos0 = atomicAdd(&out_count[row], __popc(mask));
            pos0 = __shfl_sync(0xffffffffu, pos0, 0);
            if (keep) {
                const int pos = pos0 + __popc(mask & ((1u << lane) - 1u));
                if (pos < max_cand) dst[pos] = {expf((v - mx) * inv_temp), i};
            }
        }
    }
}
__global__ void __launch_bounds__(256) logits_topk_select_k(const FilterCand * __restrict__ in_cand,
                                                            const int * __restrict__ in_count,
                                                            const float * __restrict__ d_params,
                                                            int max_cand, FilterCand * __restrict__ out_topk,
                                                            int topk_stride) {
    const int k_want = int(d_params[2]);
    if (k_want <= 0 || k_want > topk_stride) return;
    const int row = int(blockIdx.x);
    const int c = in_count[row];
    if (c <= 0 || c > max_cand) return;
    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const FilterCand * src = in_cand + int64_t(row) * max_cand;
    FilterCand * dst = out_topk + int64_t(row) * topk_stride;
    // Copy row's filtered candidates into shared memory (4096 * 8 = 32 KB, fits in 48 KB static smem).
    __shared__ float sp[4096];
    __shared__ int si[4096];
    for (int i = tid; i < c; i += 256) {
        const FilterCand fc = src[i];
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
            const float op = __shfl_xor_sync(0xffffffffu, bp, d);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, d);
            const int ox = __shfl_xor_sync(0xffffffffu, bx, d);
            if (op > bp || (op == bp && oi < bi)) { bp = op; bi = oi; bx = ox; }
        }
        if (!lane) { wp[warp] = bp; wi[warp] = bi; wx[warp] = bx; }
        __syncthreads();
        if (!warp) {
            float p = lane < 8 ? wp[lane] : -1.f;
            int id = lane < 8 ? wi[lane] : 0x7fffffff;
            int ix = lane < 8 ? wx[lane] : -1;
            for (int d = 4; d; d >>= 1) {
                const float op = __shfl_xor_sync(0xffffffffu, p, d);
                const int oi = __shfl_xor_sync(0xffffffffu, id, d);
                const int ox = __shfl_xor_sync(0xffffffffu, ix, d);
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
void logits_filter_exp_packed(const float * logits, int V, int n, const float * d_params,
                              int * row_max_bits, FilterCand * out_cand, int * out_count, int max_cand, cudaStream_t stream,
                              FilterCand * out_topk, int topk_stride) {
    if (!logits || !d_params || !row_max_bits || !out_cand || !out_count || V <= 0 || n <= 0 || max_cand <= 0)
        throw std::invalid_argument("logits_filter_exp_packed: invalid args");
    if (out_topk && topk_stride > 0 && max_cand > 4096)
        throw std::invalid_argument("logits_filter_exp_packed: max_cand > 4096 not supported with out_topk");
    logits_filter_init_k<<<1, 32, 0, stream>>>(row_max_bits, out_count, n);
    const unsigned bx = unsigned(std::min(64, std::max(1, (V + 255) / 256)));
    logits_row_max_k<<<dim3(bx, unsigned(n)), 256, 0, stream>>>(logits, V, row_max_bits);
    logits_filter_exp_packed_k<<<dim3(bx, unsigned(n)), 256, 0, stream>>>(logits, V, d_params, row_max_bits, out_cand, out_count, max_cand);
    if (out_topk && topk_stride > 0) {
        logits_topk_select_k<<<unsigned(n), 256, 0, stream>>>(out_cand, out_count, d_params, max_cand, out_topk, topk_stride);
    }
}
void moe_topk_slots(const float * logits, const int * slot_of, int * ids, int * slots, float * weights, float * shared_weights,
                    int e, int k, int n, float scale, int tail_r, bool tail_renorm, cudaStream_t stream) {
    if (e <= 0 || e > 1024 || k <= 0 || k > e || n <= 0 || !slot_of || !slots) throw std::invalid_argument("moe_topk_slots: invalid shape");
    if (e <= 256 && k <= 32) topk_slots_256_k<<<n, 256, 0, stream>>>(logits, slot_of, ids, slots, weights, shared_weights, e, k, scale, tail_r, tail_renorm ? 1 : 0);
    else if (e <= 512) topk_warp_slots_k<2><<<n, 32, 0, stream>>>(logits, slot_of, ids, slots, weights, shared_weights, e, k, scale, tail_r, tail_renorm ? 1 : 0);
    else topk_warp_slots_k<4><<<n, 32, 0, stream>>>(logits, slot_of, ids, slots, weights, shared_weights, e, k, scale, tail_r, tail_renorm ? 1 : 0);
}
void moe_topk2(const float * logits, int * ids, float * weights, float * shared_weights,
               const float * logits2, int * ids2, float * weights2, float * shared_weights2, int e, int k, int n, float scale, cudaStream_t stream) {
    if (e <= 0 || e > 1024 || k <= 0 || k > e || n <= 0) throw std::invalid_argument("moe_topk2: invalid shape");
    const TopkSet a{logits, ids, weights, shared_weights}, b{logits2, ids2, weights2, shared_weights2};
    if (e <= 512) topk_warp2_k<2><<<dim3(unsigned(n), 2u), 32, 0, stream>>>(a, b, e, k, scale);
    else topk_warp2_k<4><<<dim3(unsigned(n), 2u), 32, 0, stream>>>(a, b, e, k, scale);
}
void moe_group(const int * ids, int * counts, int * groups, int e, int n, int k, cudaStream_t stream) {
    if (e <= 0 || n <= 0 || k <= 0) throw std::invalid_argument("moe_group: invalid shape");  // k > e is fine: ids outside the set are -1
    const auto rc = cudaMemsetAsync(counts, 0, size_t(e) * sizeof(int), stream);
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    group_k<<<(n * k + 255) / 256, 256, 0, stream>>>(ids, counts, groups, n, k);
}
void moe_split_ids(const int * ids, const int * hot_slot, const int * cold_slot, int * hot_ids, int * cold_ids,
                   int count, cudaStream_t stream, const int * remap) {
    if (count <= 0) return;
    split_ids_k<<<(count + 255) / 256, 256, 0, stream>>>(ids, hot_slot, cold_slot, hot_ids, cold_ids, count, remap);
}
void moe_count(const int * ids, unsigned long long * counts, int count, cudaStream_t stream) {
    if (count <= 0) return;
    count_k<<<(count + 255) / 256, 256, 0, stream>>>(ids, counts, count);
}
struct MoeStageArgs { MoeStageSpan s[kMoeStageSpans]; };
// wide coalesced reads: zero-copy loads of host memory reach PCIe bandwidth only as long contiguous runs
__global__ void __launch_bounds__(256) stage_k(MoeStageArgs a, const int * cold_ids, int * stage_ids) {
    const int slot = blockIdx.y, c = cold_ids[slot];
    int first = slot;  // an expert routed by several tokens of the window is copied once, into its first assignment's slot
    if (c >= 0)
        for (int j = 0; j < slot; ++j)
            if (cold_ids[j] == c) { first = j; break; }
    if (blockIdx.x == 0 && blockIdx.z == 0 && threadIdx.x == 0) stage_ids[slot] = c >= 0 ? first : -1;
    if (c < 0 || first != slot) return;
    const MoeStageSpan sp = a.s[blockIdx.z];
    const long long n16 = sp.bytes / 16;
    const uint4 * src = static_cast<const uint4 *>(sp.src) + c * n16;
    uint4 * dst = static_cast<uint4 *>(sp.dst) + slot * n16;
    constexpr int U = 4;
    for (long long i = (long long)blockIdx.x * blockDim.x * U + threadIdx.x; i < n16; i += (long long)gridDim.x * blockDim.x * U) {
        uint4 v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) if (i + u * blockDim.x < n16) v[u] = src[i + u * blockDim.x];
#pragma unroll
        for (int u = 0; u < U; ++u) if (i + u * blockDim.x < n16) dst[i + u * blockDim.x] = v[u];
    }
}
__global__ void res_take_k(int * cold_ids, const int * slot_of_cold, int * pool_ids, int count) {
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= count) return;
    const int c = cold_ids[a], s = c >= 0 ? slot_of_cold[c] : -1;
    pool_ids[a] = s;
    if (s >= 0) cold_ids[a] = -1;
}
void moe_res_take(int * cold_ids, const int * slot_of_cold, int * pool_ids, int count, cudaStream_t stream) {
    if (count <= 0) return;
    if (!cold_ids || !slot_of_cold || !pool_ids) throw std::invalid_argument("moe_res_take: null pointer");
    res_take_k<<<(count + 255) / 256, 256, 0, stream>>>(cold_ids, slot_of_cold, pool_ids, count);
}
void moe_stage(const MoeStageSpan (&spans)[kMoeStageSpans], int nspans, const int * cold_ids, int * stage_ids, int count,
               cudaStream_t stream) {
    if (count <= 0 || nspans <= 0 || nspans > kMoeStageSpans) throw std::invalid_argument("moe_stage: invalid shape");
    MoeStageArgs a{};
    long long most = 0;
    for (int i = 0; i < nspans; ++i) {
        const auto & sp = spans[i];
        if (sp.bytes <= 0 || sp.bytes % 16 || reinterpret_cast<uintptr_t>(sp.src) % 16 || reinterpret_cast<uintptr_t>(sp.dst) % 16)
            throw std::invalid_argument("moe_stage: spans must be 16-byte aligned multiples");
        a.s[i] = sp; most = std::max(most, sp.bytes);
    }
    const int bx = int(std::min<long long>(64, (most / 16 + 1023) / 1024));
    stage_k<<<dim3(unsigned(std::max(1, bx)), unsigned(count), unsigned(nspans)), 256, 0, stream>>>(a, cold_ids, stage_ids);
}
__global__ void cache_lookup_k(const int * cold_ids, int count, int base, int * table, MoeCachePool p, int * slot_ids, int * fill_src) {
    if (threadIdx.x) return;
    for (int a = 0; a < count; ++a) {  // pin the hits of this step: ref 2 is never evicted
        const int c = cold_ids[a];
        if (c >= 0 && table[base + c] >= 0) p.ref[table[base + c]] = 2;
    }
    int hand = *p.hand;
    for (int a = 0; a < count; ++a) {
        const int c = cold_ids[a];
        fill_src[a] = -1, slot_ids[a] = -1;
        if (c < 0) continue;
        const int key = base + c;
        int s = table[key];
        if (s < 0) {
            for (;;) {
                if (p.ref[hand] == 2) { hand = (hand + 1) % p.slots; continue; }
                if (p.ref[hand] == 1) { p.ref[hand] = 0; hand = (hand + 1) % p.slots; continue; }
                break;
            }
            s = hand; hand = (hand + 1) % p.slots;
            if (p.slot_key[s] >= 0) table[p.slot_key[s]] = -1;
            p.slot_key[s] = key; table[key] = s; p.ref[s] = 2;
            fill_src[a] = c;
        }
        slot_ids[a] = s;
    }
    for (int a = 0; a < count; ++a) if (slot_ids[a] >= 0) p.ref[slot_ids[a]] = 1;
    *p.hand = hand;
}
__global__ void __launch_bounds__(256) cache_fill_k(MoeStageArgs a, const int * fill_src, const int * slot_ids) {
    const int slot = blockIdx.y, c = fill_src[slot];
    if (c < 0) return;
    const MoeStageSpan sp = a.s[blockIdx.z];
    const long long n16 = sp.bytes / 16;
    const uint4 * src = static_cast<const uint4 *>(sp.src) + c * n16;
    uint4 * dst = static_cast<uint4 *>(sp.dst) + (long long)slot_ids[slot] * n16;
    constexpr int U = 4;
    for (long long i = (long long)blockIdx.x * blockDim.x * U + threadIdx.x; i < n16; i += (long long)gridDim.x * blockDim.x * U) {
        uint4 v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) if (i + u * blockDim.x < n16) v[u] = src[i + u * blockDim.x];
#pragma unroll
        for (int u = 0; u < U; ++u) if (i + u * blockDim.x < n16) dst[i + u * blockDim.x] = v[u];
    }
}
void moe_cache_lookup(const int * cold_ids, int count, int base, int * table, MoeCachePool pool, int * slot_ids, int * fill_src,
                      cudaStream_t stream) {
    if (count <= 0 || pool.slots < 2 * count) throw std::invalid_argument("moe_cache_lookup: needs at least 2 slots per assignment");
    cache_lookup_k<<<1, 32, 0, stream>>>(cold_ids, count, base, table, pool, slot_ids, fill_src);
}
void moe_cache_fill(const MoeStageSpan (&spans)[kMoeStageSpans], int nspans, const int * fill_src, const int * slot_ids,
                    int count, cudaStream_t stream) {
    if (count <= 0 || nspans <= 0 || nspans > kMoeStageSpans) throw std::invalid_argument("moe_cache_fill: invalid shape");
    MoeStageArgs a{};
    long long most = 0;
    for (int i = 0; i < nspans; ++i) {
        const auto & sp = spans[i];
        if (sp.bytes <= 0 || sp.bytes % 16 || reinterpret_cast<uintptr_t>(sp.src) % 16 || reinterpret_cast<uintptr_t>(sp.dst) % 16)
            throw std::invalid_argument("moe_cache_fill: spans must be 16-byte aligned multiples");
        a.s[i] = sp; most = std::max(most, sp.bytes);
    }
    const int bx = int(std::min<long long>(64, (most / 16 + 1023) / 1024));
    cache_fill_k<<<dim3(unsigned(std::max(1, bx)), unsigned(count), unsigned(nspans)), 256, 0, stream>>>(a, fill_src, slot_ids);
}
void moe_extend_ids(const int * ids, const int * hot_slot, const int * cold_slot, int * out, int * cold_out, int k, int n,
                    int extra, cudaStream_t stream, const int * remap) {
    if (k <= 0 || n <= 0 || (cold_out && !cold_slot)) throw std::invalid_argument("moe_extend_ids: invalid shape");
    const int count = n * (k + 1);
    extend_ids_k<<<(count + 255) / 256, 256, 0, stream>>>(ids, hot_slot, cold_slot, out, cold_out, k, count, extra, remap);
}
void moe_sum_strided(const __nv_bfloat16 * routed, int slots, const __nv_bfloat16 * shared, int shared_ld, const float * weights,
                     const float * shared_weights, __nv_bfloat16 * out, int hidden, int topk, int n, cudaStream_t stream) {
    const int count = hidden * n;
    sum_strided_k<<<(count + 255) / 256, 256, 0, stream>>>(routed, slots, shared, shared_ld, weights, shared_weights, out, hidden,
                                                           topk, count);
}
__global__ void cpu_post_k(const int * ids, int n, int k, int kv, const int * cpu_slot, int layer, const __half * x, int h,
                           tqllm::MoeCpuReq * req, __half * xmap, unsigned * job, unsigned * want, int * asg, int * cnt,
                           MoeResLink res) {
    __shared__ int c;
    if (threadIdx.x == 0) {  // in assignment order: the threads' plan does not depend on scheduling
        int m = 0, r = 0;
        for (int a = 0; a < n * k; ++a) {
            const int e = ids[a];
            if (res.log) res.log[a] = e;
            int s = e >= 0 ? cpu_slot[e] : -1;
            if (s >= 0 && res.remap && res.remap[res.cold_slot[e]] >= 0) s = -1, ++r;  // resident: the GPU computes it
            if (s < 0 || m >= tqllm::MoeCpuReq::kMaxAssign) continue;
            const int t = a / k, o = t * kv + a % k;
            req->asg[m] = o, req->expert[m] = s, req->token[m] = t, asg[m] = o, ++m;
        }
        if (res.stats) res.stats[0] += 1, res.stats[1] += (unsigned long long)m, res.stats[2] += (unsigned long long)r, res.stats[3] += (unsigned long long)(n * k);
        c = m, *cnt = m;
        if (m) req->n = n, req->count = m, req->layer = layer;
    }
    __syncthreads();
    if (c == 0) {
        if (threadIdx.x == 0) *want = 0;
        return;
    }
    const uint4 * src = reinterpret_cast<const uint4 *>(x);
    uint4 * dst = reinterpret_cast<uint4 *>(xmap);
    for (int i = threadIdx.x; i < n * h / 8; i += blockDim.x) dst[i] = src[i];
    __threadfence_system();  // every thread's mapped writes before the job number
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned s = *job + 1u;
        if (s == 0u) s = 1u;
        *job = s, *want = s;
        tqllm_dev::store_sys_release_u32(const_cast<uint32_t *>(&req->seq), s);
    }
}
__global__ void cpu_wait_k(const unsigned * want, const volatile unsigned * done, const __nv_bfloat16 * rows, const int * asg,
                           const int * cnt, __nv_bfloat16 * out, int h, uint64_t timeout_ticks) {
    const unsigned w = *want;
    if (!w) return;
    if (threadIdx.x == 0) {
        const uint64_t t0 = tqllm_dev::global_timer_ticks();
        while (int(tqllm_dev::load_sys_acquire_u32(done) - w) < 0) {
            tqllm_dev::spin_sleep_short();
            if (tqllm_dev::global_timer_ticks() - t0 > timeout_ticks) __trap();  // no answer in 20 s: the CPU threads are gone, fail instead of hanging
        }
    }
    __syncthreads();
    __threadfence_system();
    const int c = *cnt, n16 = h / 8;
    for (int r = blockIdx.x; r < c; r += gridDim.x) {
        const uint4 * s = reinterpret_cast<const uint4 *>(rows + size_t(asg[r]) * h);
        uint4 * d = reinterpret_cast<uint4 *>(out + size_t(asg[r]) * h);
        for (int i = threadIdx.x; i < n16; i += blockDim.x) d[i] = __ldcv(s + i);  // host rows: never a cached copy
    }
}
void moe_cpu_post(const int * ids, int n, int k, int kv, const int * cpu_slot, int layer, const __half * x, int hidden,
                  MoeCpuLink link, cudaStream_t stream, MoeResLink res) {
    if (!ids || !cpu_slot || !x || !link.req || !link.x || !link.job || !link.want || !link.asg || !link.count || n <= 0 ||
        n > tqllm::MoeCpuReq::kMaxTokens || k <= 0 || kv < k || hidden <= 0 || (hidden % 8) != 0 ||
        int64_t(n - 1) * kv + k > tqllm::MoeCpuReq::kMaxAssign ||
        ((uintptr_t(x) | uintptr_t(link.x)) & 15u) != 0u)
        throw std::invalid_argument("moe_cpu_post: invalid shape or pointer");
    if (res.remap && !res.cold_slot) throw std::invalid_argument("moe_cpu_post: a resident table needs the cold slots");
    cpu_post_k<<<1, 256, 0, stream>>>(ids, n, k, kv, cpu_slot, layer, x, hidden, static_cast<tqllm::MoeCpuReq *>(link.req), link.x,
                                     link.job, link.want, link.asg, link.count, res);
}
__global__ void res_count_k(const int * log, int stride, int a0, int count, int experts, unsigned long long * counts) {
    const int l = blockIdx.y;
    for (int a = threadIdx.x; a < count; a += blockDim.x) {
        const int e = log[size_t(l) * stride + a0 + a];
        if (e >= 0 && e < experts) atomicAdd(counts + size_t(l) * experts + e, 1ull);
    }
}
void moe_res_count(const int * log, int stride, int layers, int col0, int cols, int k, int experts, unsigned long long * counts,
                   cudaStream_t stream) {
    if (cols <= 0 || layers <= 0) return;
    if (col0 < 0 || (col0 + cols) * k > stride) throw std::invalid_argument("moe_res_count: columns outside the log");
    res_count_k<<<dim3(1, unsigned(layers)), 128, 0, stream>>>(log, stride, col0 * k, cols * k, experts, counts);
}
void moe_cpu_wait(MoeCpuLink link, __nv_bfloat16 * out, int hidden, cudaStream_t stream) {
    if (!link.out || !link.done || !link.want || !link.asg || !link.count || !out || hidden <= 0 || (hidden % 8) != 0 ||
        ((uintptr_t(link.out) | uintptr_t(out)) & 15u) != 0u)
        throw std::invalid_argument("moe_cpu_wait: invalid pointer");
    const uint64_t timeout_ticks = tqllm_dev::global_timer_ticks_for_seconds(20u, stream);
    cpu_wait_k<<<8, 256, 0, stream>>>(link.want, link.done, link.out, link.asg, link.count, out, hidden, timeout_ticks);
}
void moe_swiglu(const __nv_bfloat16 * gate, const __nv_bfloat16 * up, __half * act, int count, cudaStream_t stream) {
    swiglu_k<<<(count + 255) / 256, 256, 0, stream>>>(gate, up, act, count);
}
void moe_sum(const __nv_bfloat16 * routed, const __nv_bfloat16 * shared, const float * weights,
             const float * shared_weights, __nv_bfloat16 * out, int h, int k, int n, cudaStream_t stream) {
    sum_k<<<(n * h + 255) / 256, 256, 0, stream>>>(routed, shared, weights, shared_weights, out, h, k, n * h);
}

struct ScatterBatch { int n; ScatterItem it[kScatterMax]; };
// grid (n, 8): 8 blocks share one piece; 16-byte copies when source, destination and size allow, bytes otherwise
__global__ void scatter_copy_k(ScatterBatch b) {
    const ScatterItem e = b.it[blockIdx.x];
    const unsigned long long part = blockIdx.y, parts = gridDim.y;
    const bool vec = ((reinterpret_cast<uintptr_t>(e.src) | reinterpret_cast<uintptr_t>(e.dst) | e.bytes) & 15) == 0;
    if (vec) {
        const uint4 * s = reinterpret_cast<const uint4 *>(e.src);
        uint4 * d = reinterpret_cast<uint4 *>(e.dst);
        const unsigned long long n16 = e.bytes / 16;
        for (unsigned long long i = part * blockDim.x + threadIdx.x; i < n16; i += parts * blockDim.x) d[i] = s[i];
    } else {
        for (unsigned long long i = part * blockDim.x + threadIdx.x; i < e.bytes; i += parts * blockDim.x) e.dst[i] = e.src[i];
    }
}
void scatter_copy(const ScatterItem * items, int n, cudaStream_t stream, int parts) {
    for (int off = 0; off < n; off += kScatterMax) {
        ScatterBatch b;
        b.n = std::min(kScatterMax, n - off);
        for (int i = 0; i < b.n; ++i) b.it[i] = items[off + i];
        scatter_copy_k<<<dim3(unsigned(b.n), unsigned(parts)), 256, 0, stream>>>(b);
    }
}
// Small host data (slot and dedup maps) carried in the kernel parameters: no read of host memory, no copy engine.
template <int BYTES> struct ParamBlob { unsigned n; uint4 w[BYTES / 16]; };
template <int BYTES> __global__ void param_copy_k(ParamBlob<BYTES> b, uint4 * dst) { for (unsigned i = threadIdx.x; i < b.n; i += blockDim.x) dst[i] = b.w[i]; }
template <int BYTES> static void param_launch(const char * src, size_t len, uint4 * dst, cudaStream_t stream) {
    ParamBlob<BYTES> b; b.n = unsigned(len / 16); std::memcpy(b.w, src, len);
    param_copy_k<BYTES><<<1, 256, 0, stream>>>(b, dst);
}
void param_copy(const void * host, size_t bytes, void * dst, cudaStream_t stream) {
    if (bytes % 16 || reinterpret_cast<uintptr_t>(dst) % 16) throw std::invalid_argument("param_copy: 16-byte multiples only");
    for (size_t off = 0; off < bytes; off += kParamCopyMax) {
        const size_t len = std::min(bytes - off, size_t(kParamCopyMax));
        const char * src = static_cast<const char *>(host) + off; uint4 * d = reinterpret_cast<uint4 *>(static_cast<char *>(dst) + off);
        if (len <= 1024) param_launch<1024>(src, len, d, stream);
        else if (len <= 2048) param_launch<2048>(src, len, d, stream);
        else if (len <= 4096) param_launch<4096>(src, len, d, stream);
        else param_launch<kParamCopyMax>(src, len, d, stream);
    }
}
// Expert pruning (TQLLM_DEBUG=keep_map): logits[t][e] += mask[e] for e < experts (0 kept, -inf pruned); the shared-expert column stays.
__global__ void logits_mask_k(float * logits, const float * mask, int ld, int experts) {
    const int t = blockIdx.x;
    for (int e = threadIdx.x; e < experts; e += blockDim.x) logits[size_t(t) * ld + e] += mask[e];
}
void logits_mask(float * logits, const float * mask, int n, int ld, int experts, cudaStream_t stream) {
    if (n > 0) logits_mask_k<<<unsigned(n), 256, 0, stream>>>(logits, mask, ld, experts);
}
}  // namespace tqllm_cuda

namespace {
__device__ unsigned long long g_dedup_stats[3];  // calls, groups, distinct experts (TQLLM_DEBUG=mem LEDGER)
__device__ __forceinline__ void dedup_maps_small_body(const int * ids, const int * slot_of, int count, int topk, int * slots, int * gu, int * dn, int groups,
                                                      int extra, bool stats, const int * s_ids = nullptr) {
    constexpr int DS = tqllm_cuda::kDedupStride, DC = tqllm_cuda::kDedupCols;
    const int a = threadIdx.x, warp = a >> 5;
    __shared__ int slot[64];
    __shared__ unsigned int open_w[2], distinct_w[2];
    __shared__ unsigned long long smask[256];
    if (a < 64) slot[a] = -1;
    if (a < 2) { open_w[a] = 0u; distinct_w[a] = 0u; }
    int s = -1;
    if (a < count) {
        const int id = extra < 0 ? (s_ids ? s_ids[a] : ids[a]) : a % topk == topk - 1 ? extra : ids[a / topk * (topk - 1) + a % topk];
        s = id >= 0 ? slot_of[id] : -1;
        slot[a] = s;
        if (slots) slots[a] = s;
    }
    const bool fast_map = (__syncthreads_and(a >= count || s < 256) != 0);
    if (fast_map) {
        for (int i = a; i < 256; i += blockDim.x) smask[i] = 0ULL;
        __syncthreads();
        if (a < count && s >= 0) atomicOr(&smask[s], 1ULL << a);
        __syncthreads();
    }
    unsigned long long eq = 0ULL;
    int rank = 0, total = 0, chunk = 0, col = 0;
    if (a < count && s >= 0) {
        if (fast_map) eq = smask[s];
        else for (int b = 0; b < count; ++b) if (slot[b] == s) eq |= (1ULL << b);
        total = __popcll(eq);
        rank = __popcll(eq & ((1ULL << a) - 1ULL));
        chunk = rank / DC;
        col = rank % DC;
    }
    const unsigned int om_w = __ballot_sync(0xffffffffu, a < count && s >= 0 && col == 0);
    const unsigned int dm_w = __ballot_sync(0xffffffffu, a < count && s >= 0 && rank == 0);
    if ((a & 31) == 0 && warp < 2) { open_w[warp] = om_w; distinct_w[warp] = dm_w; }
    __syncthreads();
    const unsigned long long om = (unsigned long long)(open_w[0]) | ((unsigned long long)(open_w[1]) << 32);
    const int groups_here = __popcll(om);
    if (stats && a == 0) {
        const unsigned long long dm = (unsigned long long)(distinct_w[0]) | ((unsigned long long)(distinct_w[1]) << 32);
        atomicAdd(&g_dedup_stats[0], 1ull);
        atomicAdd(&g_dedup_stats[1], (unsigned long long) groups_here);
        atomicAdd(&g_dedup_stats[2], (unsigned long long) __popcll(dm));
    }
    for (int g = groups_here + a; g < groups; g += blockDim.x) { if (gu) gu[g * DS] = -1; if (dn) dn[g * DS] = -1; }
    if (a >= count || s < 0) return;
    int opener = a;
    if (col != 0) {
        unsigned long long mm = eq;
        for (int i = 0; i < chunk * DC; ++i) mm &= mm - 1ULL;
        opener = __ffsll(mm) - 1;
    }
    const int g = __popcll(om & ((1ULL << opener) - 1ULL));
    const int cols = min(DC, total - chunk * DC);
    for (int part = 0; part < 2; ++part) {
        int * e = (part ? dn : gu);
        if (!e) continue;
        e += g * DS;
        if (col == 0) { e[0] = s; e[1] = cols; }
        e[2 + col] = part ? a : a / topk; e[2 + DC + col] = a;
    }
}
template <int WORDS>
__device__ __forceinline__ void dedup_maps_med_body(const int * ids, const int * slot_of, int count, int topk, int * slots, int * gu, int * dn, int groups,
                                                    int extra, bool stats, const int * s_ids = nullptr) {
    constexpr int DS = tqllm_cuda::kDedupStride, DC = tqllm_cuda::kDedupCols;
    const int a = threadIdx.x, warp = a >> 5;
    __shared__ int slot[WORDS * 64];
    __shared__ unsigned int open_w[WORDS * 2], distinct_w[WORDS * 2];
    __shared__ unsigned long long smask[WORDS <= 16 ? 256 : 1][WORDS];
    for (int i = a; i < WORDS * 64; i += blockDim.x) slot[i] = -1;
    if (a < WORDS * 2) { open_w[a] = 0u; distinct_w[a] = 0u; }
    int s = -1;
    if (a < count) {
        const int id = extra < 0 ? (s_ids ? s_ids[a] : ids[a]) : a % topk == topk - 1 ? extra : ids[a / topk * (topk - 1) + a % topk];
        s = id >= 0 ? slot_of[id] : -1;
        slot[a] = s;
        if (slots) slots[a] = s;
    }
    const bool fast_map = (WORDS <= 16) && (__syncthreads_and(a >= count || s < 256) != 0);
    if constexpr (WORDS <= 16) {
        if (fast_map) {
            for (int i = a; i < 256 * WORDS; i += blockDim.x) smask[i / WORDS][i % WORDS] = 0ULL;
            __syncthreads();
            if (a < count && s >= 0) atomicOr(&smask[s][a >> 6], 1ULL << (a & 63));
            __syncthreads();
        }
    } else {
        __syncthreads();
    }
    const int aw = a >> 6, ab = a & 63;
    const unsigned long long lo_mask = (1ULL << ab) - 1ULL;
    auto eq_word = [&](int w) -> unsigned long long {
        if constexpr (WORDS <= 16) {
            if (fast_map) return smask[s][w];
        }
        unsigned long long m = 0ULL;
        const int base = w * 64, end = min(64, count - base);
        for (int bit = 0; bit < end; ++bit) if (slot[base + bit] == s) m |= (1ULL << bit);
        return m;
    };
    int rank = 0, total = 0, chunk = 0, col = 0;
    if (a < count && s >= 0) {
#pragma unroll
        for (int w = 0; w < WORDS; ++w) {
            const unsigned long long ew = eq_word(w);
            total += __popcll(ew);
            if (w < aw) rank += __popcll(ew);
            else if (w == aw) rank += __popcll(ew & lo_mask);
        }
        chunk = rank / DC;
        col = rank % DC;
    }
    const unsigned int om_w = __ballot_sync(0xffffffffu, a < count && s >= 0 && col == 0);
    const unsigned int dm_w = __ballot_sync(0xffffffffu, a < count && s >= 0 && rank == 0);
    if ((a & 31) == 0 && warp < WORDS * 2) { open_w[warp] = om_w; distinct_w[warp] = dm_w; }
    __syncthreads();
    unsigned long long open_mask[WORDS];
    int groups_here = 0, distinct = 0;
#pragma unroll
    for (int w = 0; w < WORDS; ++w) {
        open_mask[w] = (unsigned long long)(open_w[2 * w]) | ((unsigned long long)(open_w[2 * w + 1]) << 32);
        groups_here += __popcll(open_mask[w]);
        if (stats) {
            const unsigned long long dm = (unsigned long long)(distinct_w[2 * w]) | ((unsigned long long)(distinct_w[2 * w + 1]) << 32);
            distinct += __popcll(dm);
        }
    }
    if (stats && a == 0) {
        atomicAdd(&g_dedup_stats[0], 1ull);
        atomicAdd(&g_dedup_stats[1], (unsigned long long) groups_here);
        atomicAdd(&g_dedup_stats[2], (unsigned long long) distinct);
    }
    for (int g = groups_here + a; g < groups; g += blockDim.x) { if (gu) gu[g * DS] = -1; if (dn) dn[g * DS] = -1; }
    if (a >= count || s < 0) return;
    int opener = a;
    if (col != 0) {
        int rem = chunk * DC;
#pragma unroll
        for (int w = 0; w < WORDS; ++w) {
            const unsigned long long ew = eq_word(w);
            const int c = __popcll(ew);
            if (rem < c) {
                unsigned long long mm = ew;
                for (int i = 0; i < rem; ++i) mm &= mm - 1ULL;
                opener = w * 64 + (__ffsll(mm) - 1);
                break;
            }
            rem -= c;
        }
    }
    const int ow = opener >> 6, ob = opener & 63;
    int g = 0;
#pragma unroll
    for (int w = 0; w < WORDS; ++w) {
        if (w < ow) g += __popcll(open_mask[w]);
        else if (w == ow) g += __popcll(open_mask[w] & ((1ULL << ob) - 1ULL));
    }
    const int cols = min(DC, total - chunk * DC);
    for (int part = 0; part < 2; ++part) {
        int * e = (part ? dn : gu);
        if (!e) continue;
        e += g * DS;
        if (col == 0) { e[0] = s; e[1] = cols; }
        e[2 + col] = part ? a : a / topk; e[2 + DC + col] = a;
    }
}
__device__ __forceinline__ void dedup_maps_body(const int * ids, const int * slot_of, int count, int topk, int * slots, int * gu, int * dn, int groups,
                                                int extra, bool stats) {
    if (count <= 64 && blockDim.x >= 64) {
        dedup_maps_small_body(ids, slot_of, count, topk, slots, gu, dn, groups, extra, stats);
        return;
    }
    if (count <= 128 && blockDim.x >= 128) {
        dedup_maps_med_body<2>(ids, slot_of, count, topk, slots, gu, dn, groups, extra, stats);
        return;
    }
    if (count <= 256 && blockDim.x >= 256) {
        dedup_maps_med_body<4>(ids, slot_of, count, topk, slots, gu, dn, groups, extra, stats);
        return;
    }
    constexpr int DS = tqllm_cuda::kDedupStride, DC = tqllm_cuda::kDedupCols;
    const int a = threadIdx.x;
    __shared__ int slot[1024]; __shared__ unsigned char opens[1024];
    // extra >= 0: ids hold topk - 1 routed ids per token and every token's last assignment is expert `extra`
    const int id = a >= count ? -1 : extra < 0 ? ids[a] : a % topk == topk - 1 ? extra : ids[a / topk * (topk - 1) + a % topk];
    const int s = id >= 0 ? slot_of[id] : -1;
    if (a < count) { slot[a] = s; if (slots) slots[a] = s; }
    __syncthreads();
    int rank = 0, total = 0;
    if (a < count && s >= 0) for (int b = 0; b < count; ++b) if (slot[b] == s) { rank += b < a; ++total; }
    if (a < count) opens[a] = s >= 0 && rank % DC == 0;
    __syncthreads();
    // LEDGER counters: block-wide counts (a serial count in one thread was O(count^2): np 8 lost 15 % of its decode)
    const int groups_here = __syncthreads_count(a < count && opens[a]);
    const int distinct = __syncthreads_count(a < count && s >= 0 && rank == 0);
    if (stats && a == 0) { atomicAdd(&g_dedup_stats[0], 1ull); atomicAdd(&g_dedup_stats[1], (unsigned long long) groups_here); atomicAdd(&g_dedup_stats[2], (unsigned long long) distinct); }
    for (int g = groups_here + a; g < groups; g += blockDim.x) { if (gu) gu[g * DS] = -1; if (dn) dn[g * DS] = -1; }
    if (a >= count || s < 0) return;
    const int chunk = rank / DC, col = rank % DC;
    int opener = a;  // the assignment that opened this one's group: the (chunk * DC)-th of its slot
    for (int b = 0, seen = 0; b <= a; ++b) if (slot[b] == s) { if (seen == chunk * DC) { opener = b; break; } ++seen; }
    int g = 0;
    for (int b = 0; b < opener; ++b) g += opens[b];
    const int cols = min(DC, total - chunk * DC);
    for (int part = 0; part < 2; ++part) {
        int * e = (part ? dn : gu);
        if (!e) continue;
        e += g * DS;
        if (col == 0) { e[0] = s; e[1] = cols; }
        e[2 + col] = part ? a : a / topk; e[2 + DC + col] = a;
    }
}
__global__ void dedup_maps_k(const int * ids, const int * slot_of, int count, int topk, int * slots, int * gu, int * dn, int groups,
                             int extra, bool stats) {
    constexpr int DS = tqllm_cuda::kDedupStride;
    for (int i = threadIdx.x; i < groups * DS; i += blockDim.x) { if (gu) gu[i] = -1; if (dn) dn[i] = -1; }
    __syncthreads();
    dedup_maps_body(ids, slot_of, count, topk, slots, gu, dn, groups, extra, stats);
}
template <int WORDS>
__global__ void __launch_bounds__(1024, 1) dedup_maps_med_k(const int * ids, const int * slot_of, int count, int topk, int * slots, int * gu, int * dn, int groups,
                                 int extra, bool stats) {
    constexpr int DS = tqllm_cuda::kDedupStride;
    for (int i = threadIdx.x; i < groups * DS; i += blockDim.x) { if (gu) gu[i] = -1; if (dn) dn[i] = -1; }
    __syncthreads();
    dedup_maps_med_body<WORDS>(ids, slot_of, count, topk, slots, gu, dn, groups, extra, stats);
}
template <int R, int K_FIX = 0, int MODE = 0>
__global__ void __launch_bounds__(MODE == 1 ? 256 : (MODE == 2 ? 512 : 1024)) topk_dedup_k(
    const float * logits, int * ids, float * weights, float * shared_weights, int e, int k, float scale, int n,
    const int * slot_of, int * slots, int * gu, int * dn, int groups, bool stats, int tail_r, int renorm) {
    __shared__ int s_ids[MODE == 1 ? 64 : (MODE == 2 ? 128 : 1)];
    const int warp = threadIdx.x / 32;
    if (warp < n) tqllm_cuda::topk_warp_body<R, K_FIX>(logits, ids, weights, shared_weights, e, k, scale, warp, threadIdx.x & 31, MODE > 0 ? s_ids : nullptr);
    __syncthreads();
    if (tail_r > 0) {  // moe_tail_skip's arithmetic per token, between the top-k and the maps (as the three launches ran)
        for (int t = threadIdx.x; t < n; t += blockDim.x) {
            float * x = weights + int64_t(t) * k; int * id = ids + int64_t(t) * k;
            float all = 0.f, off = 0.f;
            for (int i = 0; i < k; ++i) { all += x[i]; if (i >= tail_r - 1) off += x[i]; }
            const float f = renorm && all - off > 0.f ? all / (all - off) : 1.f;
            for (int i = 0; i < k; ++i) {
                if (i >= tail_r - 1) {
                    x[i] = 0.f;
                    id[i] = id[0];
                    if constexpr (MODE > 0) s_ids[t * k + i] = id[0];
                } else if (renorm) x[i] *= f;
            }
        }
        __syncthreads();
    }
    if constexpr (MODE == 1) dedup_maps_small_body(ids, slot_of, n * k, k, slots, gu, dn, groups, -1, stats, s_ids);
    else if constexpr (MODE == 2) dedup_maps_med_body<2>(ids, slot_of, n * k, k, slots, gu, dn, groups, -1, stats, s_ids);
    else dedup_maps_body(ids, slot_of, n * k, k, slots, gu, dn, groups, -1, stats);
}
__global__ void slots_only_k(const int * ids, const int * slot_of, int count, int topk, int * slots, int extra) {
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= count) return;
    const int id = extra < 0 ? ids[a] : (a % topk == topk - 1 ? extra : ids[a / topk * (topk - 1) + a % topk]);
    slots[a] = id >= 0 ? slot_of[id] : -1;
}
__global__ void moe_group_slots_k(const int * __restrict__ slots, int count, int experts, int cap,
                                  int * __restrict__ counts, int * __restrict__ groups) {
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= count) return;
    const int e = slots[a];
    if (e < 0 || e >= experts) return;
    const int pos = atomicAdd(&counts[e], 1);
    if (pos < cap) groups[int64_t(e) * cap + pos] = a;
}
}
namespace tqllm_cuda {
bool moe_topk_dedup(const float * logits, int * ids, float * weights, float * shared_weights, int e, int k, int n, float scale,
                    const int * slot_of, int * slots, int * gu, int * dn, int groups, cudaStream_t stream, int tail_r, bool renorm) {
    const int count = n * k, threads = std::max(32 * n, (count + 31) / 32 * 32);
    if (e <= 0 || e > 256 || k <= 0 || k > e || n <= 0 || threads > 1024 || !logits || !ids || !weights || !shared_weights || !slot_of ||
        groups < count) return false;
    const bool stats = tqllm::debug_on("mem");
    if (k == 8 && count <= 64 && threads >= 64) topk_dedup_k<1, 8, 1><<<1, threads, 0, stream>>>(logits, ids, weights, shared_weights, e, k, scale, n, slot_of, slots, gu, dn, groups, stats, tail_r, renorm ? 1 : 0);
    else if (k == 8 && count <= 128 && threads >= 128) topk_dedup_k<1, 8, 2><<<1, threads, 0, stream>>>(logits, ids, weights, shared_weights, e, k, scale, n, slot_of, slots, gu, dn, groups, stats, tail_r, renorm ? 1 : 0);
    else if (k == 8) topk_dedup_k<1, 8, 0><<<1, threads, 0, stream>>>(logits, ids, weights, shared_weights, e, k, scale, n, slot_of, slots, gu, dn, groups, stats, tail_r, renorm ? 1 : 0);
    else topk_dedup_k<1, 0, 0><<<1, threads, 0, stream>>>(logits, ids, weights, shared_weights, e, k, scale, n, slot_of, slots, gu, dn, groups, stats, tail_r, renorm ? 1 : 0);
    return true;
}
void moe_dedup_stats(unsigned long long out[3]) {
    if (!out) return;
    if (cudaMemcpyFromSymbol(out, g_dedup_stats, sizeof(unsigned long long) * 3) != cudaSuccess) {
        (void) cudaGetLastError();
        out[0] = out[1] = out[2] = 0ull;
    }
}
void moe_dedup_maps(const int * ids, const int * slot_of, int count, int topk, int * slots, int * gu, int * dn, int groups,
                    cudaStream_t stream, int extra) {
    if (!ids || !slot_of || count <= 0 || topk <= 0) throw std::invalid_argument("moe_dedup_maps: invalid shape");
    if (extra >= 0 && topk < 2) throw std::invalid_argument("moe_dedup_maps: an extra expert needs topk >= 2");
    if (!gu && !dn) {
        if (!slots) throw std::invalid_argument("moe_dedup_maps: null slots");
        slots_only_k<<<(count + 255) / 256, 256, 0, stream>>>(ids, slot_of, count, topk, slots, extra);
        return;
    }
    if (count > 1024 || groups < count) throw std::invalid_argument("moe_dedup_maps: invalid shape");
    const int threads = (count + 31) / 32 * 32;
    const bool stats = tqllm::debug_on("mem");
    if (count > 256 && count <= 512)
        dedup_maps_med_k<8><<<1, threads, 0, stream>>>(ids, slot_of, count, topk, slots, gu, dn, groups, extra, stats);
    else if (count > 512 && count <= 1024)
        dedup_maps_med_k<16><<<1, threads, 0, stream>>>(ids, slot_of, count, topk, slots, gu, dn, groups, extra, stats);
    else
        dedup_maps_k<<<1, threads, 0, stream>>>(ids, slot_of, count, topk, slots, gu, dn, groups, extra, stats);
}
void moe_group_slots(const int * slots, int count, int experts, int cap, int * counts, int * groups, cudaStream_t stream) {
    if (!slots || !counts || !groups || count <= 0 || experts <= 0 || cap <= 0)
        throw std::invalid_argument("moe_group_slots: invalid shape or pointer");
    cudaMemsetAsync(counts, 0, size_t(experts) * sizeof(int), stream);
    moe_group_slots_k<<<(count + 255) / 256, 256, 0, stream>>>(slots, count, experts, cap, counts, groups);
}
}

namespace {
// k-th position of item i among the items of `ids` (count n) whose expert lives on rank `on`, or -1 when i is not one
__device__ int ep_rank_of(const int * ids, int n, int i, int on) {
    (void) n;
    const int e = ids[i];
    if (e < 0 || (e & 1) != on) return -1;
    int k = 0;
    for (int j = 0; j < i; ++j) k += ids[j] >= 0 && (ids[j] & 1) == on;
    return k;
}
__global__ void ep_local_ids_k(const int * ids, int A, const int * peer_ids, int Ap, int rank, int cap, int * local_ids) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < A) {
        const int e = ids[i];
        local_ids[i] = e < 0 ? -1 : (e & 1) == rank ? e : ep_rank_of(ids, A, i, 1 - rank) >= cap ? e : -1;
    } else if (i < A + Ap) {
        const int b = i - A, k = ep_rank_of(peer_ids, Ap, b, rank);
        local_ids[i] = k >= 0 && k < cap ? peer_ids[b] : -1;
    }
}
__global__ void ep_gather_k(const __nv_bfloat16 * ed, int A, const int * peer_ids, int rank, int cap, __nv_bfloat16 * send, int h, int Ap) {
    const int b = blockIdx.x; if (b >= Ap) return;
    __shared__ int k; if (threadIdx.x == 0) k = ep_rank_of(peer_ids, Ap, b, rank);
    __syncthreads();
    if (k < 0 || k >= cap) return;
    for (int j = threadIdx.x; j < h; j += blockDim.x) send[size_t(k) * h + j] = ed[size_t(A + b) * h + j];
}
__global__ void ep_scatter_k(const __nv_bfloat16 * recv, const int * ids, int A, int rank, int cap, __nv_bfloat16 * ed, int h) {
    const int a = blockIdx.x; if (a >= A) return;
    __shared__ int k; if (threadIdx.x == 0) k = ep_rank_of(ids, A, a, 1 - rank);
    __syncthreads();
    if (k < 0 || k >= cap) return;
    for (int j = threadIdx.x; j < h; j += blockDim.x) ed[size_t(a) * h + j] = recv[size_t(k) * h + j];
}
}
namespace tqllm_cuda {
void ep_local_ids(const int * ids, int A, const int * peer_ids, int Ap, int rank, int cap, int * local_ids, cudaStream_t stream) {
    if (A < 0 || Ap < 0 || (rank & ~1) || cap < 0) throw std::invalid_argument("ep_local_ids: invalid shape");
    if (A + Ap > 0) ep_local_ids_k<<<(A + Ap + 127) / 128, 128, 0, stream>>>(ids, A, peer_ids, Ap, rank, cap, local_ids);
}
void ep_gather(const __nv_bfloat16 * ed, int A, const int * peer_ids, int Ap, int rank, int cap, __nv_bfloat16 * send, int h, cudaStream_t stream) {
    if (Ap > 0 && cap > 0) ep_gather_k<<<Ap, 256, 0, stream>>>(ed, A, peer_ids, rank, cap, send, h, Ap);
}
void ep_scatter(const __nv_bfloat16 * recv, const int * ids, int A, int rank, int cap, __nv_bfloat16 * ed, int h, cudaStream_t stream) {
    if (A > 0 && cap > 0) ep_scatter_k<<<A, 256, 0, stream>>>(recv, ids, A, rank, cap, ed, h);
}
}
