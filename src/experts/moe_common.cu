// Shared MoE kernels (moe_common.cuh).
#include "moe_common.cuh"
#include <cfloat>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace tqllm_cuda::moe_common {
using common::warp_sum; using common::block_sum; using common::block_max; using common::sigm;
namespace {
void check_launch(const char * what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + cudaGetErrorString(e));
}
int blocks(int n, int t) { return (n + t - 1) / t; }

// one block per token; experts <= 1024 (288 for GLM-5.3-Flash). Stable top-k: larger biased prob first, then lower
// index; each round is a block-wide argmax over (value, -index).
template<bool SqrtSoftplus = false>
__global__ void route_k(const float * logits, const float * bias, int * ids, float * w, int experts, int k, bool norm,
                        float scale) {
    __shared__ float p[1024], sel[1024];
    __shared__ int chosen[64];
    __shared__ float rv[32];
    __shared__ int ri[32];
    logits += size_t(blockIdx.x) * experts; ids += blockIdx.x * k; w += blockIdx.x * k;
    for (int i = threadIdx.x; i < experts; i += blockDim.x) {
        const float x = logits[i];
        if constexpr (SqrtSoftplus) p[i] = sqrtf(x > 20.f ? x : log1pf(expf(x)));
        else p[i] = sigm(x);
        sel[i] = p[i] + (bias ? bias[i] : 0.f);
        if constexpr (SqrtSoftplus) {
            if (!isfinite(sel[i])) { sel[i] = -FLT_MAX; p[i] = 0.f; }
        }
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int r = 0; r < k; ++r) {
        float bv = -FLT_MAX;
        int bi = 0x7fffffff;
        for (int i = threadIdx.x; i < experts; i += blockDim.x)
            if (sel[i] > bv || (sel[i] == bv && i < bi)) { bv = sel[i]; bi = i; }
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { rv[warp] = bv; ri[warp] = bi; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float v = rv[0];
            int ix = ri[0];
            for (int q = 1; q < nw; ++q)
                if (rv[q] > v || (rv[q] == v && ri[q] < ix)) { v = rv[q]; ix = ri[q]; }
            chosen[r] = ix;
            if constexpr (SqrtSoftplus) sel[ix] = -INFINITY;
            else sel[ix] = -FLT_MAX;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float sum = 0.f;
        for (int r = 0; r < k; ++r) sum += p[chosen[r]];
        if constexpr (SqrtSoftplus) sum += 1e-20f;
        else sum = fmaxf(sum, 6.103515625e-5f);
        for (int r = 0; r < k; ++r) {
            float v = p[chosen[r]];
            if (norm) v /= sum;
            if constexpr (SqrtSoftplus) v *= scale;
            else if (scale != 0.f && scale != 1.f) v *= scale;
            ids[r] = chosen[r];
            w[r] = v;
        }
    }
}

// route_k over the split-k partials: the same sum router_sum_k did (the splits of one expert, ascending) and the same
// top-k walk, so the logits, the ids and the weights are the bits of the two-launch path with one launch fewer.
__global__ void route_partial_k(const float * __restrict__ partial, float * __restrict__ logits,
                                const float * __restrict__ bias, int * __restrict__ ids, float * __restrict__ w,
                                int experts, int k, bool norm, float scale, int splits) {
    __shared__ float p[1024], sel[1024];
    __shared__ int chosen[64];
    __shared__ float rv[32];
    __shared__ int ri[32];
    const float * pp = partial + size_t(blockIdx.x) * experts * splits;
    ids += blockIdx.x * k; w += blockIdx.x * k;
    if (logits) logits += size_t(blockIdx.x) * experts;
    for (int i = threadIdx.x; i < experts; i += blockDim.x) {
        float v = 0.f;
        for (int sp = 0; sp < splits; ++sp) v += pp[size_t(i) * splits + sp];
        if (logits) logits[i] = v;
        p[i] = sigm(v);
        sel[i] = p[i] + (bias ? bias[i] : 0.f);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int r = 0; r < k; ++r) {
        float bv = -FLT_MAX;
        int bi = 0x7fffffff;
        for (int i = threadIdx.x; i < experts; i += blockDim.x)
            if (sel[i] > bv || (sel[i] == bv && i < bi)) { bv = sel[i]; bi = i; }
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { rv[warp] = bv; ri[warp] = bi; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float v = rv[0];
            int ix = ri[0];
            for (int q = 1; q < nw; ++q)
                if (rv[q] > v || (rv[q] == v && ri[q] < ix)) { v = rv[q]; ix = ri[q]; }
            chosen[r] = ix;
            sel[ix] = -FLT_MAX;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float sum = 0.f;
        for (int r = 0; r < k; ++r) sum += p[chosen[r]];
        sum = fmaxf(sum, 6.103515625e-5f);
        for (int r = 0; r < k; ++r) {
            float v = p[chosen[r]];
            if (norm) v /= sum;
            if (scale != 0.f && scale != 1.f) v *= scale;
            ids[r] = chosen[r];
            w[r] = v;
        }
    }
}

// route_partial_k with one warp per token and the top-k walk in registers. The block-per-token walk is latency, not
// work: at the decode router's shape (128 experts, k 8) it costs ~8 us per call, 0.5 ms of a 147 ms step and flat in n,
// because a round is a scan, a warp tree, two __syncthreads and thread 0's serial pick over the warp partials, with the
// other 255 threads idle in it. Here a lane owns ceil(experts / 32) candidates in registers (biased value, sigmoid,
// index) and a round is one warp reduction on the order the block version scans by - larger biased value first, ties to
// the lower index. That order is total, so the tree's max is the scan's max: the same expert wins every round, removing
// it is the same `sel = -FLT_MAX`, and the split sums (ascending), the sigmoids, the normalisation sum over the chosen
// in round order and the ids / weights are the block version's bits.
template <int MAXE>
__global__ void route_partial_warp_k(const float * __restrict__ partial, float * __restrict__ logits,
                                     const float * __restrict__ bias, int * __restrict__ ids, float * __restrict__ w,
                                     int experts, int k, bool norm, float scale, int splits, int tokens) {
    __shared__ int chosen[8][64];
    __shared__ float pv[8][64];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int tok = blockIdx.x * 8 + warp;
    if (tok >= tokens) return;
    const float * pp = partial + size_t(tok) * experts * splits;
    float sel[MAXE], p[MAXE];
    int ix[MAXE];
    for (int j = 0; j < MAXE; ++j) {
        const int e = lane + j * 32;
        if (e < experts) {
            float v = 0.f;
            for (int sp = 0; sp < splits; ++sp) v += pp[size_t(e) * splits + sp];
            if (logits) logits[size_t(tok) * experts + e] = v;
            p[j] = sigm(v);
            sel[j] = p[j] + (bias ? bias[e] : 0.f);
            ix[j] = e;
        } else { sel[j] = -FLT_MAX; p[j] = 0.f; ix[j] = 0x7fffffff; }
    }
    float sum = 0.f;
    for (int r = 0; r < k; ++r) {
        float bv = -FLT_MAX;
        int bi = 0x7fffffff;
        for (int j = 0; j < MAXE; ++j)
            if (sel[j] > bv || (sel[j] == bv && ix[j] < bi)) { bv = sel[j]; bi = ix[j]; }
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        float mine = 0.f;
        for (int j = 0; j < MAXE; ++j)
            if (ix[j] == bi) { mine = p[j]; sel[j] = -FLT_MAX; }
        const float got = __shfl_sync(0xffffffffu, mine, bi & 31);   // the lane that owns the winner holds its sigmoid
        sum += got;
        if (lane == 0) { chosen[warp][r] = bi; pv[warp][r] = got; }
    }
    if (lane == 0) {
        ids += tok * k; w += tok * k;
        sum = fmaxf(sum, 6.103515625e-5f);
        for (int r = 0; r < k; ++r) {
            float v = pv[warp][r];
            if (norm) v /= sum;
            if (scale != 0.f && scale != 1.f) v *= scale;
            ids[r] = chosen[warp][r];
            w[r] = v;
        }
    }
}

__global__ void swiglu_clamp_bf16_k(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __half * out, int n, float limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gate = __bfloat162float(g[i]), up = __bfloat162float(u[i]);
    if (limit > 1e-6f) {
        gate = fminf(gate, limit);
        up = fminf(fmaxf(up, -limit), limit);
    }
    out[i] = __float2half((gate / (1.0f + expf(-gate))) * up);
}

__global__ void swiglu_clamp_f16_k(const __half * g, const __half * u, __half * out, int n, float limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gate = __half2float(g[i]), up = __half2float(u[i]);
    if (limit > 1e-6f) {
        gate = fminf(gate, limit);
        up = fminf(fmaxf(up, -limit), limit);
    }
    out[i] = __float2half((gate / (1.0f + expf(-gate))) * up);
}

__global__ void swiglu_clamp_f16_vec4_k(const uint2 * __restrict__ g4, const uint2 * __restrict__ u4,
                                        uint2 * __restrict__ out4, int n4, float limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const uint2 gv = g4[i], uv = u4[i];
    const __half2 * gh = reinterpret_cast<const __half2 *>(&gv);
    const __half2 * uh = reinterpret_cast<const __half2 *>(&uv);
    __half2 oh[2];
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        float2 gf = __half22float2(gh[k]);
        float2 uf = __half22float2(uh[k]);
        if (limit > 1e-6f) {
            gf.x = fminf(gf.x, limit);
            gf.y = fminf(gf.y, limit);
            uf.x = fminf(fmaxf(uf.x, -limit), limit);
            uf.y = fminf(fmaxf(uf.y, -limit), limit);
        }
        oh[k] = __floats2half2_rn((gf.x / (1.0f + expf(-gf.x))) * uf.x,
                                   (gf.y / (1.0f + expf(-gf.y))) * uf.y);
    }
    out4[i] = *reinterpret_cast<const uint2 *>(oh);
}

template<class T>
__global__ void moe_sum_k(const T * y, const float * w, const float * shared, float * out, int k, int hidden) {
    const int j = blockIdx.y * blockDim.x + threadIdx.x, t = blockIdx.x;
    if (j >= hidden) return;
    y += size_t(t) * k * hidden; w += size_t(t) * k; out += size_t(t) * hidden;
    if (shared) shared += size_t(t) * hidden;
    float v = shared ? shared[j] : 0.f;
    for (int i = 0; i < k; ++i) v += w[i] * float(y[size_t(i) * hidden + j]);
    out[j] = v;
}

__global__ void expert_matvec_f32_k(const float *weights, const float *x, float *y, int rows, int cols,
                                    const int *ids, int k, bool per_expert_input) {
    const int row = blockIdx.x, assignment = blockIdx.y;
    const float *w = weights + (size_t(ids[assignment]) * rows + row) * cols;
    const float *input = x + size_t(per_expert_input ? assignment : assignment / k) * cols;
    float sum = 0;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) sum += w[c] * input[c];
    __shared__ float scratch[32];
    sum = block_sum(sum, scratch);
    if (threadIdx.x == 0) y[size_t(assignment) * rows + row] = sum;
}

__device__ __forceinline__ bool route_better_gen(float av, int ai, float bv, int bi) {
    if (ai < 0) return false;
    if (bi < 0) return true;
    return av > bv || (av == bv && ai < bi);
}

// Generalized single-block-per-token exact top-K sigmoid router (up to 2048 experts, K <= 64, NaN/-Inf safe).
__global__ void route_sigmoid_topk_k(const float * __restrict__ logits, const float * __restrict__ bias,
                                     int * __restrict__ top_ids, float * __restrict__ top_weights,
                                     int n_expert, int top_k, bool norm_weights, float routed_scale,
                                     bool bias_on_logits) {
    const int t = blockIdx.x;
    const float * lt = logits + size_t(t) * size_t(n_expert);
    extern __shared__ float sh[];
    float * s_probs = sh;
    float * s_sel = sh + n_expert;
    uint8_t * s_picked = reinterpret_cast<uint8_t *>(sh + 2 * n_expert);

    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) {
        const float l = lt[e];
        const float p = sigm(l);
        const float b = bias ? bias[e] : 0.0f;
        const float sv = (bias_on_logits ? l : p) + b;
        s_probs[e] = isnan(p) ? 0.0f : p;
        s_sel[e] = isnan(sv) ? -INFINITY : sv;
        s_picked[e] = 0;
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
        float best_v = -INFINITY;
        int best_i = -1;
        for (int e = threadIdx.x; e < n_expert; e += blockDim.x) {
            if (s_picked[e]) continue;
            const float v = s_sel[e];
            if (route_better_gen(v, e, best_v, best_i)) { best_v = v; best_i = e; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            const int oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (route_better_gen(ov, oi, best_v, best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) { w_best_val[warp] = best_v; w_best_idx[warp] = best_i; }
        __syncthreads();
        if (warp == 0) {
            float bv = (lane < n_warps) ? w_best_val[lane] : -INFINITY;
            int bi = (lane < n_warps) ? w_best_idx[lane] : -1;
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int oi = __shfl_down_sync(0xffffffffu, bi, off);
                if (route_better_gen(ov, oi, bv, bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                picked_ids[k] = bi;
                picked_probs[k] = s_probs[bi];
                s_picked[bi] = 1;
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

// Fast zero-SMEM, zero-barrier warp-per-token exact top-K sigmoid router for n_expert <= 1024, top_k <= 32.
// Each warp (32 lanes) keeps SLOTS = ceil(n_expert / 32) experts in registers across all top_k selections.
template <int SLOTS>
__global__ void __launch_bounds__(256)
route_sigmoid_topk_warp_k(const float * __restrict__ logits, const float * __restrict__ bias,
                            int * __restrict__ top_ids, float * __restrict__ top_weights,
                            int n_expert, int top_k, bool norm_weights, float routed_scale,
                            bool bias_on_logits, int n_tokens) {
    const int warp_global = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    if (warp_global >= n_tokens) return;
    const int lane = int(threadIdx.x) & 31;
    const float * lt = logits + size_t(warp_global) * size_t(n_expert);

    float my_probs[SLOTS];
    float my_sel[SLOTS];
    uint32_t picked_mask = 0u;
#pragma unroll
    for (int s = 0; s < SLOTS; ++s) {
        const int e = s * 32 + lane;
        if (e < n_expert) {
            const float l = lt[e];
            const float p = sigm(l);
            const float b = bias ? bias[e] : 0.0f;
            const float sv = (bias_on_logits ? l : p) + b;
            my_probs[s] = isnan(p) ? 0.0f : p;
            my_sel[s] = isnan(sv) ? -INFINITY : sv;
        } else {
            my_probs[s] = 0.0f;
            my_sel[s] = -INFINITY;
            picked_mask |= (1u << s);
        }
    }

    int out_id = -1;
    float out_prob = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float best_v = -INFINITY;
        int best_i = -1;
        int best_s = -1;
        float best_p = 0.0f;
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            if (picked_mask & (1u << s)) continue;
            const int e = s * 32 + lane;
            const float v = my_sel[s];
            if (route_better_gen(v, e, best_v, best_i)) {
                best_v = v;
                best_i = e;
                best_s = s;
                best_p = my_probs[s];
            }
        }
        float rv = best_v;
        int ri = best_i;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, rv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, ri, off);
            if (route_better_gen(ov, oi, rv, ri)) { rv = ov; ri = oi; }
        }
        const float win_p = __shfl_sync(0xffffffffu, best_p, uint32_t(ri) & 31u);
        if (best_i == ri && best_s >= 0) picked_mask |= (1u << best_s);
        if (lane == k) {
            out_id = ri;
            out_prob = win_p;
        }
    }

    float wsum = (lane < top_k) ? out_prob : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wsum += __shfl_xor_sync(0xffffffffu, wsum, off);
    }
    if (lane < top_k) {
        const float inv = (norm_weights && wsum > 1e-20f) ? (1.0f / wsum) : 1.0f;
        top_ids[size_t(warp_global) * size_t(top_k) + size_t(lane)] = out_id;
        top_weights[size_t(warp_global) * size_t(top_k) + size_t(lane)] = out_prob * inv * routed_scale;
    }
}

// Multi-warp single-block-per-token exact top-K sigmoid router for small decode/verify batches
// (n <= 8, 128 < experts <= 1024, top_k <= 32). Parallelizes across all threads in the CTA instead of 1 warp.
template <int THREADS, int SLOTS>
__global__ void __launch_bounds__(THREADS)
route_sigmoid_topk_block_k(const float * __restrict__ logits, const float * __restrict__ bias,
                             int * __restrict__ top_ids, float * __restrict__ top_weights,
                             int n_expert, int top_k, bool norm_weights, float routed_scale,
                             bool bias_on_logits) {
    constexpr int NWARPS = THREADS >> 5;
    const int t = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float * lt = logits + size_t(t) * size_t(n_expert);

    float my_probs[SLOTS];
    float my_sel[SLOTS];
    uint32_t picked_mask = 0u;
#pragma unroll
    for (int s = 0; s < SLOTS; ++s) {
        const int e = s * THREADS + tid;
        if (e < n_expert) {
            const float l = lt[e];
            const float p = sigm(l);
            const float b = bias ? bias[e] : 0.0f;
            const float sv = (bias_on_logits ? l : p) + b;
            my_probs[s] = isnan(p) ? 0.0f : p;
            my_sel[s] = isnan(sv) ? -INFINITY : sv;
        } else {
            my_probs[s] = 0.0f;
            my_sel[s] = -INFINITY;
            picked_mask |= (1u << s);
        }
    }

    __shared__ float w_best_val[NWARPS];
    __shared__ int w_best_idx[NWARPS];
    __shared__ float w_best_prob[NWARPS];
    __shared__ int s_out_id[32];
    __shared__ float s_out_prob[32];
    __shared__ int s_win_id;

    for (int k = 0; k < top_k; ++k) {
        float best_v = -INFINITY;
        int best_i = -1;
        float best_p = 0.0f;
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            if (picked_mask & (1u << s)) continue;
            const int e = s * THREADS + tid;
            const float v = my_sel[s];
            if (route_better_gen(v, e, best_v, best_i)) {
                best_v = v;
                best_i = e;
                best_p = my_probs[s];
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            const float op = __shfl_xor_sync(0xffffffffu, best_p, off);
            if (route_better_gen(ov, oi, best_v, best_i)) {
                best_v = ov;
                best_i = oi;
                best_p = op;
            }
        }
        if (lane == 0) {
            w_best_val[warp] = best_v;
            w_best_idx[warp] = best_i;
            w_best_prob[warp] = best_p;
        }
        __syncthreads();
        if (warp == 0) {
            float bv = (lane < NWARPS) ? w_best_val[lane] : -INFINITY;
            int bi = (lane < NWARPS) ? w_best_idx[lane] : -1;
            float bp = (lane < NWARPS) ? w_best_prob[lane] : 0.0f;
#pragma unroll
            for (int off = (NWARPS >> 1); off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                const float op = __shfl_xor_sync(0xffffffffu, bp, off);
                if (route_better_gen(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                    bp = op;
                }
            }
            if (lane == 0) {
                s_win_id = bi;
                s_out_id[k] = bi;
                s_out_prob[k] = bp;
            }
        }
        if (k + 1 < top_k) {
            __syncthreads();
            const int wid = s_win_id;
            if (wid >= 0) {
#pragma unroll
                for (int s = 0; s < SLOTS; ++s) {
                    if (s * THREADS + tid == wid) picked_mask |= (1u << s);
                }
            }
        }
    }

    if (warp == 0) {
        __syncwarp();
        const int out_id = (lane < top_k) ? s_out_id[lane] : -1;
        const float out_prob = (lane < top_k) ? s_out_prob[lane] : 0.0f;
        float wsum = out_prob;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            wsum += __shfl_xor_sync(0xffffffffu, wsum, off);
        }
        if (lane < top_k) {
            const float inv = (norm_weights && wsum > 1e-20f) ? (1.0f / wsum) : 1.0f;
            top_ids[size_t(t) * size_t(top_k) + size_t(lane)] = out_id;
            top_weights[size_t(t) * size_t(top_k) + size_t(lane)] = out_prob * inv * routed_scale;
        }
    }
}
}  // namespace

void route(const float * logits, const float * bias, int * ids, float * w, int experts, int k, bool norm, float scale,
               cudaStream_t s, int n) {
    if (experts > 1024 || k > 64 || k > experts) throw std::invalid_argument("glm_route: experts <= 1024, k <= 64");
    route_k<><<<n, 256, 0, s>>>(logits, bias, ids, w, experts, k, norm, scale);
    check_launch("moe_common kernel: ");
}
void route_sqrt_softplus(const float *logits, const float *bias, int *ids, float *w, int experts, int k,
                         bool norm, float scale, cudaStream_t s, int n) {
    if (experts > 1024 || k > 64 || k > experts || k <= 0 || n <= 0)
        throw std::invalid_argument("sqrt-softplus router: invalid geometry");
    route_k<true><<<n, 256, 0, s>>>(logits, bias, ids, w, experts, k, norm && k > 1, scale);
    check_launch("sqrt-softplus router: ");
}
void route_partial(const float * partial, float * logits, const float * bias, int * ids, float * w, int experts,
                       int k, bool norm, float scale, cudaStream_t s, int n, int splits) {
    if (experts > 1024 || k > 64 || k > experts) throw std::invalid_argument("glm_route_partial: experts <= 1024, k <= 64");
    if (experts <= 128) {   // the decode router: eight tokens per block, one warp each, no barrier in the walk
        route_partial_warp_k<4><<<(n + 7) / 8, 256, 0, s>>>(partial, logits, bias, ids, w, experts, k, norm, scale, splits, n);
    } else {
        route_partial_k<<<n, 256, 0, s>>>(partial, logits, bias, ids, w, experts, k, norm, scale, splits);
    }
    check_launch("moe_common kernel: ");
}
void swiglu_clamp_bf16(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __half * out,
                       int n, float limit, cudaStream_t s) {
    swiglu_clamp_bf16_k<<<blocks(n, 256), 256, 0, s>>>(g, u, out, n, limit);
}
void swiglu_clamp_f16(const __half * g, const __half * u, __half * out,
                      int n, float limit, cudaStream_t s) {
    if (n <= 0) return;
    if ((n & 3) == 0 && (reinterpret_cast<uintptr_t>(g) & 7u) == 0 &&
        (reinterpret_cast<uintptr_t>(u) & 7u) == 0 && (reinterpret_cast<uintptr_t>(out) & 7u) == 0) {
        const int n4 = n >> 2;
        swiglu_clamp_f16_vec4_k<<<blocks(n4, 256), 256, 0, s>>>(
            reinterpret_cast<const uint2 *>(g), reinterpret_cast<const uint2 *>(u),
            reinterpret_cast<uint2 *>(out), n4, limit);
        return;
    }
    swiglu_clamp_f16_k<<<blocks(n, 256), 256, 0, s>>>(g, u, out, n, limit);
}
void moe_sum(const __nv_bfloat16 * y, const float * w, const float * shared, float * out, int k, int hidden,
                 cudaStream_t s, int n) {
    if (n <= 0 || hidden <= 0) return;
    moe_sum_k<<<dim3(unsigned(n), blocks(hidden, 256)), 256, 0, s>>>(y, w, shared, out, k, hidden);
    check_launch("moe_common kernel: ");
}
void moe_sum(const float *y, const float *w, const float *shared, float *out, int k, int hidden, cudaStream_t s, int n) {
    if (n <= 0 || hidden <= 0) return;
    moe_sum_k<<<dim3(unsigned(n), blocks(hidden, 256)), 256, 0, s>>>(y, w, shared, out, k, hidden);
    check_launch("moe_common FP32 sum: ");
}

void expert_matvec_f32(const float *weights, const float *x, float *y, int rows, int cols,
                       const int *ids, int n, int k, bool per_expert_input, cudaStream_t s) {
    expert_matvec_f32_k<<<dim3(rows, n * k), 128, 0, s>>>(weights, x, y, rows, cols, ids, k, per_expert_input);
    check_launch("moe_common FP32 expert matvec: ");
}

void route_sigmoid_topk(const float * logits, const float * bias, int * ids, float * w,
                        int experts, int k, bool norm, float scale, bool bias_on_logits, int n, cudaStream_t s) {
    if (n <= 0 || experts <= 0 || k <= 0) return;
    if (k > 64 || k > experts || experts > 2048)
        throw std::invalid_argument("moe_common::route_sigmoid_topk: unsupported experts=" + std::to_string(experts) +
                                    " k=" + std::to_string(k));
    if (experts <= 1024 && k <= 32) {
        if (n <= 8 && experts > 128) {
            if (experts <= 256) {
                route_sigmoid_topk_block_k<256, 1><<<n, 256, 0, s>>>(
                    logits, bias, ids, w, experts, k, norm, scale, bias_on_logits);
            } else if (experts <= 512) {
                route_sigmoid_topk_block_k<512, 1><<<n, 512, 0, s>>>(
                    logits, bias, ids, w, experts, k, norm, scale, bias_on_logits);
            } else {
                route_sigmoid_topk_block_k<512, 2><<<n, 512, 0, s>>>(
                    logits, bias, ids, w, experts, k, norm, scale, bias_on_logits);
            }
            check_launch("moe_common route_sigmoid_topk_block: ");
            return;
        }
        const int warps_blocks = (n + 7) / 8;
        if (experts <= 128) {
            route_sigmoid_topk_warp_k<4><<<warps_blocks, 256, 0, s>>>(
                logits, bias, ids, w, experts, k, norm, scale, bias_on_logits, n);
        } else if (experts <= 256) {
            route_sigmoid_topk_warp_k<8><<<warps_blocks, 256, 0, s>>>(
                logits, bias, ids, w, experts, k, norm, scale, bias_on_logits, n);
        } else if (experts <= 512) {
            route_sigmoid_topk_warp_k<16><<<warps_blocks, 256, 0, s>>>(
                logits, bias, ids, w, experts, k, norm, scale, bias_on_logits, n);
        } else {
            route_sigmoid_topk_warp_k<32><<<warps_blocks, 256, 0, s>>>(
                logits, bias, ids, w, experts, k, norm, scale, bias_on_logits, n);
        }
        check_launch("moe_common route_sigmoid_topk_warp: ");
        return;
    }
    const int threads = (experts >= 256) ? 256 : 128;
    const size_t smem = size_t(2 * experts) * sizeof(float) + size_t(experts) * sizeof(uint8_t);
    route_sigmoid_topk_k<<<n, threads, smem, s>>>(logits, bias, ids, w, experts, k, norm, scale, bias_on_logits);
    check_launch("moe_common route_sigmoid_topk: ");
}
}  // namespace tqllm_cuda::moe_common
