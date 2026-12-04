#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include "moe_kernels.cuh"
#include "formats/weight/quant_kernels.cuh"
#include <stdexcept>
#include <math_constants.h>

namespace tqllm_cuda {
namespace {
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
    for (int j = tid; j < e; j += blockDim.x) probs[j] /= sum;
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
            ids[int64_t(token) * k + i] = best;
            weights[int64_t(token) * k + i] = probs[best];
            selected_sum += probs[best];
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
template <int R>
__device__ __forceinline__ void topk_warp_body(const float * logits, int * ids, float * weights, float * shared_weights, int e, int k, float scale,
                                               int token, int lane) {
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
        for (int r = 0; r < R; ++r) { const int j = lane + 32 * q + 256 * r; if (j < e) { p[q][r] = expf(p[q][r] - m); s[q] += p[q][r]; } }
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
        for (int r = 0; r < R; ++r) { const int j = lane + 32 * q + 256 * r; p[q][r] = j < e ? p[q][r] / sum : -2.f; }
    float selected = 0.f;
    constexpr int KR = 32;  // lane 0 keeps up to KR selected weights in registers and writes each once, scaled (no reload)
    float kept[KR];
    for (int i = 0; i < k; ++i) {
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
        if (!lane) { ids[int64_t(token) * k + i] = best; if (k <= KR) kept[i < KR ? i : 0] = value; else weights[int64_t(token) * k + i] = value; }
        selected += value;
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int q = 0; q < 8; ++q) if (lane + 32 * q + 256 * r == best) p[q][r] = -1.f;
    }
    if (!lane) {
        const float total = fmaxf(selected, 6.103515625e-5f);
        const float factor = (scale == 0.f ? 1.f : scale) / total;
        if (k <= KR) {
#pragma unroll
            for (int i = 0; i < KR; ++i) if (i < k) weights[int64_t(token) * k + i] = kept[i] * factor;
        } else for (int i = 0; i < k; ++i) weights[int64_t(token) * k + i] *= factor;
        shared_weights[token] = 1.f / (1.f + expf(-shared_logit));
    }
}
template <int R>
__global__ void topk_warp_k(const float * logits, int * ids, float * weights, float * shared_weights, int e, int k, float scale) {
    topk_warp_body<R>(logits, ids, weights, shared_weights, e, k, scale, blockIdx.x, threadIdx.x);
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

__global__ void split_ids_k(const int * ids, const int * hot_slot, const int * cold_slot, int * hot_ids, int * cold_ids,
                            int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) { const int e = ids[i]; hot_ids[i] = hot_slot[e]; cold_ids[i] = cold_slot[e]; }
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
                             int extra) {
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
    if (cold_out) cold_out[i] = cold_slot[e];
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
    // e <= 256: R = 1 (the R = 2 kernel's second register set is all -inf there: the same sums and selections)
    if (warp && e <= 256) topk_warp_k<1><<<n, 32, 0, stream>>>(logits, ids, weights, shared_weights, e, k, scale);
    else if (warp && e <= 512) topk_warp_k<2><<<n, 32, 0, stream>>>(logits, ids, weights, shared_weights, e, k, scale);
    else if (warp && e <= 1024) topk_warp_k<4><<<n, 32, 0, stream>>>(logits, ids, weights, shared_weights, e, k, scale);
    else topk_k<<<n, 256, size_t(e) * sizeof(float), stream>>>(logits, ids, weights, shared_weights, e, k, scale);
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
                   int count, cudaStream_t stream) {
    if (count <= 0) return;
    split_ids_k<<<(count + 255) / 256, 256, 0, stream>>>(ids, hot_slot, cold_slot, hot_ids, cold_ids, count);
}
void moe_count(const int * ids, unsigned long long * counts, int count, cudaStream_t stream) {
    if (count <= 0) return;
    count_k<<<(count + 255) / 256, 256, 0, stream>>>(ids, counts, count);
}
struct MoeStageArgs { MoeStageSpan s[kMoeStageSpans]; };
// wide coalesced reads: zero-copy loads of host memory reach PCIe bandwidth only as long contiguous runs
__global__ void stage_k(MoeStageArgs a, const int * cold_ids, int * stage_ids) {
    const int slot = blockIdx.y, c = cold_ids[slot];
    if (blockIdx.x == 0 && blockIdx.z == 0 && threadIdx.x == 0) stage_ids[slot] = c >= 0 ? slot : -1;
    if (c < 0) return;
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
__global__ void cache_fill_k(MoeStageArgs a, const int * fill_src, const int * slot_ids) {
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
                    int extra, cudaStream_t stream) {
    if (k <= 0 || n <= 0 || (cold_out && !cold_slot)) throw std::invalid_argument("moe_extend_ids: invalid shape");
    const int count = n * (k + 1);
    extend_ids_k<<<(count + 255) / 256, 256, 0, stream>>>(ids, hot_slot, cold_slot, out, cold_out, k, count, extra);
}
void moe_sum_strided(const __nv_bfloat16 * routed, int slots, const __nv_bfloat16 * shared, int shared_ld, const float * weights,
                     const float * shared_weights, __nv_bfloat16 * out, int hidden, int topk, int n, cudaStream_t stream) {
    const int count = hidden * n;
    sum_strided_k<<<(count + 255) / 256, 256, 0, stream>>>(routed, slots, shared, shared_ld, weights, shared_weights, out, hidden,
                                                           topk, count);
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
__global__ void logits_mask_k(float * logits, const float * mask, int n, int ld, int experts) {
    const int t = blockIdx.x;
    for (int e = threadIdx.x; e < experts; e += blockDim.x) logits[size_t(t) * ld + e] += mask[e];
}
void logits_mask(float * logits, const float * mask, int n, int ld, int experts, cudaStream_t stream) {
    if (n > 0) logits_mask_k<<<unsigned(n), 256, 0, stream>>>(logits, mask, n, ld, experts);
}
}  // namespace tqllm_cuda

namespace {
__device__ unsigned long long g_dedup_stats[3];  // calls, groups, distinct experts (TQLLM_DEBUG=mem LEDGER)
__device__ __forceinline__ void dedup_maps_body(const int * ids, const int * slot_of, int count, int topk, int * slots, int * gu, int * dn, int groups,
                                                int extra) {
    constexpr int DS = tqllm_cuda::kDedupStride, DC = tqllm_cuda::kDedupCols;
    __shared__ int slot[1024]; __shared__ unsigned char opens[1024];
    const int a = threadIdx.x;
    for (int i = a; i < groups * DS; i += blockDim.x) { if (gu) gu[i] = -1; if (dn) dn[i] = -1; }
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
    if (a == 0) { atomicAdd(&g_dedup_stats[0], 1ull); atomicAdd(&g_dedup_stats[1], (unsigned long long) groups_here); atomicAdd(&g_dedup_stats[2], (unsigned long long) distinct); }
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
                             int extra) {
    dedup_maps_body(ids, slot_of, count, topk, slots, gu, dn, groups, extra);
}
// moe_topk (one warp per token, warp w = token w) then moe_dedup_maps over the ids it wrote, in one block (the ids reach
// the dedup threads through global memory after the barrier): the same ids, weights and maps as the two launches
template <int R>
__global__ void topk_dedup_k(const float * logits, int * ids, float * weights, float * shared_weights, int e, int k, float scale, int n,
                             const int * slot_of, int * slots, int * gu, int * dn, int groups) {
    const int warp = threadIdx.x / 32;
    if (warp < n) tqllm_cuda::topk_warp_body<R>(logits, ids, weights, shared_weights, e, k, scale, warp, threadIdx.x & 31);
    __syncthreads();
    dedup_maps_body(ids, slot_of, n * k, k, slots, gu, dn, groups, -1);
}
}
namespace tqllm_cuda {
bool moe_topk_dedup(const float * logits, int * ids, float * weights, float * shared_weights, int e, int k, int n, float scale,
                    const int * slot_of, int * slots, int * gu, int * dn, int groups, cudaStream_t stream) {
    const int count = n * k, threads = std::max(32 * n, (count + 31) / 32 * 32);
    if (e <= 0 || e > 256 || k <= 0 || k > e || n <= 0 || threads > 1024 || !logits || !ids || !weights || !shared_weights || !slot_of ||
        groups < count) return false;
    topk_dedup_k<1><<<1, threads, 0, stream>>>(logits, ids, weights, shared_weights, e, k, scale, n, slot_of, slots, gu, dn, groups);
    return true;
}
void moe_dedup_stats(unsigned long long out[3]) {
    cudaMemcpyFromSymbol(out, g_dedup_stats, sizeof(unsigned long long) * 3);
}
void moe_dedup_maps(const int * ids, const int * slot_of, int count, int topk, int * slots, int * gu, int * dn, int groups,
                    cudaStream_t stream, int extra) {
    if (!ids || !slot_of || count <= 0 || count > 1024 || topk <= 0 || groups < count) throw std::invalid_argument("moe_dedup_maps: invalid shape");
    if (extra >= 0 && topk < 2) throw std::invalid_argument("moe_dedup_maps: an extra expert needs topk >= 2");
    dedup_maps_k<<<1, (count + 31) / 32 * 32, 0, stream>>>(ids, slot_of, count, topk, slots, gu, dn, groups, extra);
}
}

namespace {
// k-th position of item i among the items of `ids` (count n) whose expert lives on rank `on`, or -1 when i is not one
__device__ int ep_rank_of(const int * ids, int n, int i, int on) {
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
