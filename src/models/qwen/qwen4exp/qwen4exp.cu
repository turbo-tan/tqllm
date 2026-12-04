#include <algorithm>
#include "qwen4exp_kernels.cuh"
#include <cuda_bf16.h>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <stdexcept>
#include <vector>
#include <map>
#include <mutex>
#include <tuple>
#include "gdn_seq_fast.cuh"

namespace tqllm_cuda {
namespace {
void shape(int hidden, int streams, int tokens) {
    if (hidden <= 0 || streams <= 0 || tokens <= 0 || int64_t(hidden) * streams > std::numeric_limits<int>::max() ||
        int64_t(hidden) * streams * tokens > std::numeric_limits<int>::max())
        throw std::invalid_argument("HC: invalid shape");
}
__global__ void init_k(const float * embedding, float * residual, int h, int c, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) residual[i] = embedding[int64_t(i / (c * h)) * h + i % h];
}
__global__ void norm_k(const float * x, const float * gamma, float * out, int h, int c, float eps) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const float * src = x + int64_t(row) * h;
    float sum = 0.f;
    for (int j = tid; j < h; j += blockDim.x) sum += src[j] * src[j];
    __shared__ float partial[256];
    partial[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(partial[0] / h + eps);
    for (int j = tid; j < h; j += blockDim.x)
        out[int64_t(row) * h + j] = __fmul_rn(__fmul_rn(src[j], inv), gamma[(row % c) * h + j]);
}
// norm_k with the BF16 image of its output (what f32_to_bf16 of `out` gives) for the BF16 projections that read it
// a row of up to kNormKept values per thread stays in registers: its loads are issued together (the strided loop issued one
// dependent load per value: 7.8 us for a 4 x 2560 decode row block on GB10) and the row is read once; same sums, same order
constexpr int kNormKept = 16;
__global__ void norm_bf16_k(const float * x, const float * gamma, float * out, __nv_bfloat16 * outb, int h, int c, float eps) {
    const int row = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    const float * src = x + int64_t(row) * h;
    const bool kept = h <= kNormKept * nt;
    float kv[kNormKept], gv[kNormKept];  // gamma is loaded with the row (its latency overlaps the reduction)
    float sum = 0.f;
    if (kept) {
#pragma unroll
        for (int k = 0; k < kNormKept; ++k) { const int j = tid + nt * k; kv[k] = j < h ? src[j] : 0.f; gv[k] = j < h ? gamma[(row % c) * h + j] : 0.f; }
#pragma unroll
        for (int k = 0; k < kNormKept; ++k) if (tid + nt * k < h) sum += kv[k] * kv[k];
    } else
        for (int j = tid; j < h; j += nt) sum += src[j] * src[j];
    __shared__ float partial[256];
    partial[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(partial[0] / h + eps);
    if (kept) {
#pragma unroll
        for (int k = 0; k < kNormKept; ++k) {
            const int j = tid + nt * k;
            if (j < h) {
                const float v = __fmul_rn(__fmul_rn(kv[k], inv), gv[k]);
                out[int64_t(row) * h + j] = v; outb[int64_t(row) * h + j] = __float2bfloat16_rn(v);
            }
        }
        return;
    }
    for (int j = tid; j < h; j += nt) {
        const float v = __fmul_rn(__fmul_rn(src[j], inv), gamma[(row % c) * h + j]);
        out[int64_t(row) * h + j] = v; outb[int64_t(row) * h + j] = __float2bfloat16_rn(v);
    }
}
// norm_bf16_k without the fp32 output (row scale + BF16 image only); mix_rs_k recomputes the normalized value
// from the residual, the row scale and gamma with norm_k's two roundings, so its result equals mix_k on norm_k's output
// the 16-bit image the mixer projections read: BF16 for BF16 mixer weights, FP16 for quantised ones (same rounding of the
// same fp32 value as the conversion of norm_k's output, so either image equals what the plain path hands the projections)
template<class T> __device__ __forceinline__ T img16(float v);
// residual rows stored fp32 (decode, MTP) or BF16 (the layer-major prefill's wide rows): read as fp32, written rounded
__device__ __forceinline__ float rdf(float v) { return v; }
__device__ __forceinline__ float rdf(__nv_bfloat16 v) { return __bfloat162float(v); }
template<class R> __device__ __forceinline__ R wr(float v);
template<> __device__ __forceinline__ float wr<float>(float v) { return v; }
template<> __device__ __forceinline__ __nv_bfloat16 wr<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
template<> __device__ __forceinline__ __nv_bfloat16 img16<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
template<> __device__ __forceinline__ __half img16<__half>(float v) { return __float2half_rn(v); }
// outb2 (optional): a BF16 image beside the T image, for a BF16 projection next to a quantised one (8-bit mixers: BF16 inject)
template<class T, class R = float> __global__ void norm_rs_k(const R * x, const float * gamma, float * rs, T * outb, int h, int c, float eps,
                                                         __nv_bfloat16 * outb2 = nullptr) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const R * src = x + int64_t(row) * h;
    float sum = 0.f;
    for (int j = tid; j < h; j += blockDim.x) sum += rdf(src[j]) * rdf(src[j]);
    __shared__ float partial[256];
    partial[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(partial[0] / h + eps);
    if (tid == 0) rs[row] = inv;
    for (int j = tid; j < h; j += blockDim.x)
    {   const float v = __fmul_rn(__fmul_rn(rdf(src[j]), inv), gamma[(row % c) * h + j]);
        outb[int64_t(row) * h + j] = img16<T>(v); if (outb2) outb2[int64_t(row) * h + j] = __float2bfloat16_rn(v); }
}
__global__ void mix_rs_k(const float * x, const float * rs, const float * gamma, const float * logits, float * out, int h, int c, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int token = i / h, j = i % h;
    float sum = 0.f;
    for (int stream = 0; stream < c; ++stream) {
        const int64_t at = (int64_t(token) * c + stream) * h + j;
        const float normed = __fmul_rn(__fmul_rn(x[at], rs[token * c + stream]), gamma[stream * h + j]);
        const float gate = 1.f / (1.f + expf(-logits[at]));
        sum = __fadd_rn(sum, __fmul_rn(normed, gate));
    }
    out[i] = sum / c;
}
// mix_rs_k with FP16 gate logits (the mixer's up projection writes them in FP16)
template<class R> __global__ void mix_rs_h_k(const R * x, const float * rs, const float * gamma, const __half * logits, float * out, int h, int c,
                                             int count, __half * outh, __nv_bfloat16 * outb) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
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
    out[i] = v; if (outh) outh[i] = __float2half_rn(v);  // the FP16 / BF16 images a conversion of `out` gives
    if (outb) outb[i] = __float2bfloat16_rn(v);
}
__global__ void low_bf16_k(float * x, __nv_bfloat16 * xb, int count, int c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) { const float v = x[i] / c; const float y = v / (1.f + expf(-v)); x[i] = y; xb[i] = __float2bfloat16_rn(y); }
}
// the stacked down + inject GEMM's rows [tokens][ld] split: low_k then the FP16 conversion on the first `low` columns
// (the up projection's input), the next `streams` columns are the inject values
__global__ void low_split_h_k(const float * y, int ld, int low, int streams, __half * lowh, float * inject, int count, int c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int t = i / ld, j = i % ld; const float v = y[i];
    if (j < low) { const float x = v / c; lowh[t * low + j] = __float2half_rn(x / (1.f + expf(-x))); }
    else if (j < low + streams) inject[t * streams + j - low] = v;
}
__global__ void low_k(float * x, int count, int c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) { const float v = x[i] / c; x[i] = v / (1.f + expf(-v)); }
}
__global__ void mix_k(const float * norm, const float * logits, float * out, int h, int c, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int token = i / h, j = i % h;
    float sum = 0.f;
    for (int stream = 0; stream < c; ++stream) {
        const int64_t at = (int64_t(token) * c + stream) * h + j;
        const float gate = 1.f / (1.f + expf(-logits[at]));
        sum = __fadd_rn(sum, __fmul_rn(norm[at], gate));
    }
    out[i] = sum / c;
}
__global__ void combine_k(const float * residual, const float * block, const float * inject, float * out,
                          int h, int c, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int token = i / (h * c), stream = (i / h) % c, j = i % h;
    const float scatter = 2.f / (1.f + expf(-inject[token * c + stream] / c));
    out[i] = __fadd_rn(residual[i], __fmul_rn(block[token * h + j], scatter));
}
// combine_k followed by norm_k in one launch (same arithmetic, same order): row = token * c + stream
__global__ void combine_norm_k(const float * residual, const float * block, const float * inject, const float * gamma,
                               float * combined, float * normed, int h, int c, float eps) {
    const int row = blockIdx.x, token = row / c, stream = row % c, tid = threadIdx.x;
    const float scatter = 2.f / (1.f + expf(-inject[token * c + stream] / c));
    float sum = 0.f;
    for (int j = tid; j < h; j += blockDim.x) {
        const int64_t i = int64_t(row) * h + j;
        const float v = __fadd_rn(residual[i], __fmul_rn(block[int64_t(token) * h + j], scatter));
        combined[i] = v; sum += v * v;
    }
    __shared__ float partial[256];
    partial[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(partial[0] / h + eps);
    for (int j = tid; j < h; j += blockDim.x) {
        const int64_t i = int64_t(row) * h + j;
        normed[i] = __fmul_rn(__fmul_rn(combined[i], inv), gamma[stream * h + j]);
    }
}
// combine_k followed by norm_bf16_k in one launch (out of place): the combined row stays in registers (kNormKept per thread)
// for its norm, the same values, sums and order as the two kernels
__global__ void combine_norm_bf16_k(const float * residual, const float * block, const float * inject, const float * gamma,
                                    float * combined, float * normed, __nv_bfloat16 * normb, int h, int c, float eps) {
    const int row = blockIdx.x, token = row / c, stream = row % c, tid = threadIdx.x, nt = blockDim.x;
    const float scatter = 2.f / (1.f + expf(-inject[token * c + stream] / c));
    float kv[kNormKept], gv[kNormKept];  // gamma is loaded with the row (its latency overlaps the reduction)
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < kNormKept; ++k) {
        const int j = tid + nt * k;
        kv[k] = j < h ? __fadd_rn(residual[int64_t(row) * h + j], __fmul_rn(block[int64_t(token) * h + j], scatter)) : 0.f;
        gv[k] = j < h ? gamma[stream * h + j] : 0.f;
    }
#pragma unroll
    for (int k = 0; k < kNormKept; ++k) if (tid + nt * k < h) { combined[int64_t(row) * h + tid + nt * k] = kv[k]; sum += kv[k] * kv[k]; }
    __shared__ float partial[256];
    partial[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(partial[0] / h + eps);
#pragma unroll
    for (int k = 0; k < kNormKept; ++k) {
        const int j = tid + nt * k;
        if (j < h) {
            const float v = __fmul_rn(__fmul_rn(kv[k], inv), gv[k]);
            normed[int64_t(row) * h + j] = v; normb[int64_t(row) * h + j] = __float2bfloat16_rn(v);
        }
    }
}
__global__ void ple_gate_k(const float * key, const float * query, float * gates, int h) {
    const int row = blockIdx.x, tid = threadIdx.x;
    float sum = 0.f;
    for (int j = tid; j < h; j += blockDim.x) {
        const int64_t at = int64_t(row) * h + j;
        sum += key[at] * query[at];
    }
    __shared__ float reduce[256]; reduce[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (tid < stride) reduce[tid] += reduce[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        const float score = reduce[0] / sqrtf(float(h));
        const float magnitude = sqrtf(fmaxf(fabsf(score), 1e-6f));
        const float signed_root = score > 0.f ? magnitude : score < 0.f ? -magnitude : 0.f;
        gates[row] = 1.f / (1.f + expf(-signed_root));
    }
}
__global__ void ple_broadcast_k(const float * value, const float * gates, float * out, int h, int c, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const int token = i / (h * c), stream = (i / h) % c;
        out[i] = __fmul_rn(value[token * h + i % h], gates[token * c + stream]);
    }
}
__device__ __forceinline__ float ldf(float v) { return v; }
__device__ __forceinline__ float ldf(__half v) { return __half2float(v); }
// the causal conv (threads [0, channels * n): silu of the taps over history + x) and the next history (the following
// channels * hist threads) in one launch
template<class T> __global__ void ple_conv_hist_k(const T * x, const float * history, const float * kernel, float * out, float * next,
                                                  int channels, int n, int taps, int dilation, int hist) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < channels * n) {
        const int token = i / channels, channel = i % channels;
        float sum = 0.f;
        for (int tap = 0; tap < taps; ++tap) {
            const int position = token + tap * dilation;
            const float value = position < hist ? history[int64_t(position) * channels + channel]
                                                : ldf(x[int64_t(position - hist) * channels + channel]);
            sum = __fadd_rn(sum, __fmul_rn(value, kernel[channel * taps + tap]));
        }
        out[i] = sum / (1.f + expf(-sum));
        return;
    }
    const int k = i - channels * n;
    if (k >= hist * channels) return;
    const int position = n + k / channels, channel = k % channels;
    next[k] = position < hist ? history[int64_t(position) * channels + channel]
                              : ldf(x[int64_t(position - hist) * channels + channel]);
}
__global__ void ple_apply_k(const float * hidden, const float * gated, const float * conv, float * out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = __fadd_rn(hidden[i], __fadd_rn(gated[i], conv[i]));
}
// not launched: the reference the TQFN_GDN_FAST kernels below reproduce bit for bit
[[maybe_unused]] __global__ void fn_gdn_k(const float * qkv, const float * alpha, const float * beta,
                         const float * neg_a, const float * bias, const float * state, float * next,
                         float * out, int kh, int vh, int dim, int n, float eps, float * states = nullptr) {
    const int head = blockIdx.x, value = blockIdx.y * 4 + threadIdx.y, lane = threadIdx.x;
    const int key_head = head % kh, channels = (2 * kh + vh) * dim;
    float column[8];
    const int pieces = dim / 32;
    const int64_t base = (int64_t(head) * dim + value) * dim;
    for (int r = 0; r < pieces; ++r) column[r] = state[base + r * 32 + lane];
    for (int t = 0; t < n; ++t) {
        const float * row = qkv + int64_t(t) * channels;
        float q[8], k[8], qq = 0.f, kk = 0.f;
        for (int r = 0; r < pieces; ++r) {
            const int key = r * 32 + lane;
            q[r] = row[key_head * dim + key]; k[r] = row[kh * dim + key_head * dim + key];
            qq += q[r] * q[r]; kk += k[r] * k[r];
        }
        for (int delta = 16; delta; delta >>= 1) {
            qq += __shfl_xor_sync(0xffffffffu, qq, delta);
            kk += __shfl_xor_sync(0xffffffffu, kk, delta);
        }
        const float qscale = rsqrtf(fmaxf(qq, eps * eps)) / sqrtf(float(dim));
        const float kscale = rsqrtf(fmaxf(kk, eps * eps));
        float memory = 0.f;
        for (int r = 0; r < pieces; ++r) { q[r] *= qscale; k[r] *= kscale; memory += column[r] * k[r]; }
        for (int delta = 16; delta; delta >>= 1) memory += __shfl_xor_sync(0xffffffffu, memory, delta);
        const float a = alpha[t * vh + head] + bias[head];
        const float softplus = fmaxf(a, 0.f) + log1pf(expf(-fabsf(a)));
        const float decay = expf(neg_a[head] * softplus);
        const float b = 1.f / (1.f + expf(-beta[t * vh + head]));
        const float delta_v = (row[2 * kh * dim + head * dim + value] - decay * memory) * b;
        float result = 0.f;
        for (int r = 0; r < pieces; ++r) { column[r] = decay * column[r] + k[r] * delta_v; result += column[r] * q[r]; }
        for (int delta = 16; delta; delta >>= 1) result += __shfl_xor_sync(0xffffffffu, result, delta);
        if (!lane) out[(int64_t(t) * vh + head) * dim + value] = result;
        if (states) for (int r = 0; r < pieces; ++r) states[int64_t(t) * vh * dim * dim + base + r * 32 + lane] = column[r];
    }
    for (int r = 0; r < pieces; ++r) next[base + r * 32 + lane] = column[r];
}
// TQFN_GDN_FAST: the per-(token, key head) q/k normalisation and per-(token, head) gates are computed once instead of by
// every value warp; the recurrence then runs the same float operations in the same order (bit-identical to fn_gdn_k).
// per (token, key head) block: the q / k normalisation, and the gates [t][head][decay, beta] of the key head's vh / kh value heads
__global__ void fn_gdn_prep_gates_k(const float * qkv, float * qk, const float * alpha, const float * beta, const float * neg_a,
                                    const float * bias, float * gates, int kh, int vh, int dim, float eps) {
    const int t = blockIdx.x, key_head = blockIdx.y, lane = threadIdx.x, channels = (2 * kh + vh) * dim, pieces = dim / 32;
    const int per = vh / kh;
    for (int hd = key_head * per + lane; hd < (key_head + 1) * per; hd += 32) {
        const int i = t * vh + hd, head = hd;
        const float a = alpha[i] + bias[head];
        const float softplus = fmaxf(a, 0.f) + log1pf(expf(-fabsf(a)));
        gates[2 * i] = expf(neg_a[head] * softplus);
        gates[2 * i + 1] = 1.f / (1.f + expf(-beta[i]));
    }
    const float * row = qkv + int64_t(t) * channels;
    float q[8], k[8], qq = 0.f, kk = 0.f;
    for (int r = 0; r < pieces; ++r) {
        const int key = r * 32 + lane;
        q[r] = row[key_head * dim + key]; k[r] = row[kh * dim + key_head * dim + key];
        qq += q[r] * q[r]; kk += k[r] * k[r];
    }
    for (int delta = 16; delta; delta >>= 1) {
        qq += __shfl_xor_sync(0xffffffffu, qq, delta);
        kk += __shfl_xor_sync(0xffffffffu, kk, delta);
    }
    const float qscale = rsqrtf(fmaxf(qq, eps * eps)) / sqrtf(float(dim));
    const float kscale = rsqrtf(fmaxf(kk, eps * eps));
    float * qo = qk + (int64_t(t) * 2 * kh + key_head) * dim, * ko = qk + (int64_t(t) * 2 * kh + kh + key_head) * dim;
    for (int r = 0; r < pieces; ++r) { q[r] *= qscale; k[r] *= kscale; qo[r * 32 + lane] = q[r]; ko[r * 32 + lane] = k[r]; }
}
template <int VPW, int P = 0>  // value columns per warp: independent chains for latency hiding, same per-column op order; P > 0: dim = 32 P
__device__ __forceinline__ void gdn_main_body(const float * qkv, const float * qk, const float * gates, const float * state, float * next,
                                              float * out, int kh, int vh, int dim, int n) {
    const int head = blockIdx.x, value0 = (blockIdx.y * 4 + threadIdx.y) * VPW, lane = threadIdx.x;
    const int key_head = head % kh, channels = (2 * kh + vh) * dim;
    float column[VPW][8];
    const int pieces = P > 0 ? P : dim / 32;
    for (int v = 0; v < VPW; ++v) {
        const int64_t base = (int64_t(head) * dim + value0 + v) * dim;
        for (int r = 0; r < pieces; ++r) column[v][r] = state[base + r * 32 + lane];
    }
    for (int t = 0; t < n; ++t) {
        const float * qp = qk + (int64_t(t) * 2 * kh + key_head) * dim, * kp = qk + (int64_t(t) * 2 * kh + kh + key_head) * dim;
        float q[8], k[8], memory[VPW];
        for (int r = 0; r < pieces; ++r) { q[r] = qp[r * 32 + lane]; k[r] = kp[r * 32 + lane]; }
        for (int v = 0; v < VPW; ++v) { memory[v] = 0.f; for (int r = 0; r < pieces; ++r) memory[v] += column[v][r] * k[r]; }
        for (int delta = 16; delta; delta >>= 1) for (int v = 0; v < VPW; ++v) memory[v] += __shfl_xor_sync(0xffffffffu, memory[v], delta);
        const float decay = gates[2 * (t * vh + head)], b = gates[2 * (t * vh + head) + 1];
        float result[VPW];
        for (int v = 0; v < VPW; ++v) {
            const float delta_v = (qkv[int64_t(t) * channels + 2 * kh * dim + head * dim + value0 + v] - decay * memory[v]) * b;
            result[v] = 0.f;
            for (int r = 0; r < pieces; ++r) { column[v][r] = decay * column[v][r] + k[r] * delta_v; result[v] += column[v][r] * q[r]; }
        }
        for (int delta = 16; delta; delta >>= 1) for (int v = 0; v < VPW; ++v) result[v] += __shfl_xor_sync(0xffffffffu, result[v], delta);
        if (!lane) for (int v = 0; v < VPW; ++v) out[(int64_t(t) * vh + head) * dim + value0 + v] = result[v];
    }
    for (int v = 0; v < VPW; ++v) {
        const int64_t base = (int64_t(head) * dim + value0 + v) * dim;
        for (int r = 0; r < pieces; ++r) next[base + r * 32 + lane] = column[v][r];
    }
}
template <int VPW, int P = 0>
__global__ void fn_gdn_main_k(const float * qkv, const float * qk, const float * gates, const float * state, float * next,
                              float * out, int kh, int vh, int dim, int n) {
    gdn_main_body<VPW, P>(qkv, qk, gates, state, next, out, kh, vh, dim, n);
}
// several sequences in one launch (blockIdx.z = sequence): each runs fn_gdn_main_k's math on its own rows and state
template <int VPW, int P = 0>
__global__ void fn_gdn_main_multi_k(const float * qkv, const float * qk, const float * gates, const tqllm_cuda::GdnSeqs seqs,
                                    float * out, int kh, int vh, int dim) {
    const int q = blockIdx.z, off = seqs.off[q], channels = (2 * kh + vh) * dim;
    gdn_main_body<VPW, P>(qkv + int64_t(off) * channels, qk + int64_t(off) * 2 * kh * dim, gates + int64_t(off) * 2 * vh,
                       seqs.state[q], seqs.next[q], out + int64_t(off) * vh * dim, kh, vh, dim, seqs.n[q]);
}
// Key-head GDN prefill: the gated delta rule token by token over the whole sub-chunk, one block per (key head, 32 value columns) and
// its VPK value heads (they share q and k); the state slice in registers (thread (c, rg): rows rg*32..+31 of column c),
// q / k / v / gates staged 8 tokens at a time with cp.async, double-buffered. Design after Strata's gdn_rec_kh_kernel
// (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors); own code on our layouts: state [head][value][key],
// q and k from fn_gdn_prep_gates_k (q carries 1 / sqrt(dim)), gates [t][head][decay, beta] from it too.
namespace gdnkh {
constexpr int S = 128, CB = 32, RG = 4, RPG = S / RG, TB = 8;
__device__ __forceinline__ void cp16(void * d, const void * g) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"((unsigned) __cvta_generic_to_shared(d)), "l"(g));
#else
    *reinterpret_cast<float4 *>(d) = *reinterpret_cast<const float4 *>(g);
#endif
}
__device__ __forceinline__ void cp4(void * d, const void * g) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"((unsigned) __cvta_generic_to_shared(d)), "l"(g));
#else
    *reinterpret_cast<float *>(d) = *reinterpret_cast<const float *>(g);
#endif
}
__device__ __forceinline__ void commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void wait_prev() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 1;\n" ::);
#endif
}
}  // namespace gdnkh
template <int VPK>
__global__ void __launch_bounds__(gdnkh::CB * gdnkh::RG) fn_gdn_kh_k(const float * __restrict__ qkv, const float * __restrict__ qk,
                                                                   const float * __restrict__ gates, const float * __restrict__ state,
                                                                   float * __restrict__ next, float * __restrict__ out, int kh, int vh, int n) {
    using namespace gdnkh;
    constexpr int NT = CB * RG, QP = S / 4, VP = CB / 4;
    __shared__ __align__(16) float sq[2][TB][S];
    __shared__ __align__(16) float sk[2][TB][S];
    __shared__ __align__(16) float sv[2][TB][VPK][CB];
    __shared__ float sg[2][TB][VPK], sb[2][TB][VPK], rkv[VPK][RG][CB], ro[VPK][RG][CB];
    const int ncb = S / CB, qh = blockIdx.x / ncb, cb = blockIdx.x % ncb;
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * CB + c, col = cb * CB + c;
    const int64_t channels = int64_t(2 * kh + vh) * S;
    float st[VPK][RPG];
#pragma unroll
    for (int j = 0; j < VPK; ++j) {
        const float4 * src = reinterpret_cast<const float4 *>(state + (int64_t(qh + j * kh) * S + col) * S + rg * RPG);
#pragma unroll
        for (int r = 0; r < RPG / 4; ++r) { const float4 v = src[r]; st[j][4 * r] = v.x; st[j][4 * r + 1] = v.y; st[j][4 * r + 2] = v.z; st[j][4 * r + 3] = v.w; }
    }
    const int nblk = (n + TB - 1) / TB;
    auto stage = [&](int k) {
        const int bb = k & 1, t0 = k * TB;
        for (int p = tid; p < TB * 2 * QP; p += NT) {
            const int i = p / (2 * QP), w = p % (2 * QP), isk = w / QP, jj = (w % QP) * 4;
            if (t0 + i < n) cp16(isk ? &sk[bb][i][jj] : &sq[bb][i][jj], qk + (int64_t(t0 + i) * 2 * kh + (isk ? kh : 0) + qh) * S + jj);
        }
        for (int p = tid; p < TB * VPK * VP; p += NT) {
            const int i = p / (VPK * VP), w = p % (VPK * VP), j = w / VP, jj = (w % VP) * 4;
            if (t0 + i < n) cp16(&sv[bb][i][j][jj], qkv + int64_t(t0 + i) * channels + int64_t(2 * kh) * S + int64_t(qh + j * kh) * S + cb * CB + jj);
        }
        for (int p = tid; p < 2 * TB * VPK; p += NT) {
            const int isb = p / (TB * VPK), w = p % (TB * VPK), i = w / VPK, j = w % VPK;
            if (t0 + i < n) cp4(isb ? &sb[bb][i][j] : &sg[bb][i][j], gates + 2 * (int64_t(t0 + i) * vh + qh + j * kh) + isb);
        }
    };
    if (nblk > 0) stage(0);
    commit();
    for (int k = 0; k < nblk; ++k) {
        if (k + 1 < nblk) stage(k + 1);  // buffer (k + 1) & 1 was last read in block k - 1, before its last __syncthreads
        commit();
        wait_prev();
        __syncthreads();
        const int bb = k & 1, cnt = min(TB, n - k * TB);
        for (int i = 0; i < cnt; ++i) {
            const int64_t t = int64_t(k) * TB + i;
            float kc[RPG];
#pragma unroll
            for (int r = 0; r < RPG; ++r) kc[r] = sk[bb][i][rg * RPG + r];
            float kv[VPK], o[VPK], delta[VPK];
#pragma unroll
            for (int j = 0; j < VPK; ++j) { kv[j] = 0.f; o[j] = 0.f; }
#pragma unroll
            for (int r = 0; r < RPG; ++r)
#pragma unroll
                for (int j = 0; j < VPK; ++j) kv[j] = fmaf(st[j][r], kc[r], kv[j]);
#pragma unroll
            for (int j = 0; j < VPK; ++j) rkv[j][rg][c] = kv[j];
            __syncthreads();
#pragma unroll
            for (int j = 0; j < VPK; ++j) {
                const float mem = rkv[j][0][c] + rkv[j][1][c] + rkv[j][2][c] + rkv[j][3][c];
                delta[j] = (sv[bb][i][j][c] - sg[bb][i][j] * mem) * sb[bb][i][j];
            }
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                const float qr = sq[bb][i][rg * RPG + r];
#pragma unroll
                for (int j = 0; j < VPK; ++j) { st[j][r] = fmaf(sg[bb][i][j], st[j][r], kc[r] * delta[j]); o[j] = fmaf(st[j][r], qr, o[j]); }
            }
#pragma unroll
            for (int j = 0; j < VPK; ++j) ro[j][rg][c] = o[j];
            __syncthreads();
            if (rg < VPK) out[(t * vh + qh + rg * kh) * S + col] = ro[rg][0][c] + ro[rg][1][c] + ro[rg][2][c] + ro[rg][3][c];
        }
    }
#pragma unroll
    for (int j = 0; j < VPK; ++j) {
        float4 * dst = reinterpret_cast<float4 *>(next + (int64_t(qh + j * kh) * S + col) * S + rg * RPG);
#pragma unroll
        for (int r = 0; r < RPG / 4; ++r) dst[r] = make_float4(st[j][4 * r], st[j][4 * r + 1], st[j][4 * r + 2], st[j][4 * r + 3]);
    }
}
// Chunked gated delta rule for long prefills (the chunkwise / WY form of flash-linear-attention, MIT; own code).
// S_t = a_t S_{t-1} + e_t k_t^T, e_t = b_t (v_t - a_t S_{t-1} k_t). With g_t = prod a within a chunk, (I + A) E = R where
// A_tj = b_t (g_t / g_j) k_t.k_j (j < t) and R = b V - b g (K S0^T); then O = g (Q S0^T) + M E with M_tj = (g_t / g_j) q_t.k_j
// (j <= t) and S_C = g_C S0 + sum_j (g_C / g_j) e_j k_j^T. Only the C-token chunks are sequential. Block = one value head x
// VS value columns (columns are independent), state slice in shared memory.
// K K^T and Q K^T of every C-token chunk and key head, all chunks at once: [kh][chunks][2][C][C] (lower triangle used)
template <int C>
__global__ void __launch_bounds__(256) fn_gdn_chunk_gram_k(const float * qk, float * gram, int kh, int dim, int n) {
    extern __shared__ float sm[];
    const int P = dim + 1, key_head = blockIdx.x, chunk = blockIdx.y, t0 = chunk * C, cn = min(C, n - t0), tid = threadIdx.x;
    float * K = sm; float * Q = K + C * P;
    for (int i = tid; i < C * dim; i += blockDim.x) {
        const int t = i / dim, d = i % dim;
        K[t * P + d] = t < cn ? qk[(int64_t(t0 + t) * 2 * kh + kh + key_head) * dim + d] : 0.f;
        Q[t * P + d] = t < cn ? qk[(int64_t(t0 + t) * 2 * kh + key_head) * dim + d] : 0.f;
    }
    __syncthreads();
    float * g = gram + (int64_t(key_head) * gridDim.y + chunk) * 2 * C * C;
    for (int i = tid; i < C * C; i += blockDim.x) {
        const int t = i / C, j = i % C;
        float kk = 0.f, qq = 0.f;
        if (j <= t) for (int d = 0; d < dim; ++d) { kk += K[t * P + d] * K[j * P + d]; qq += Q[t * P + d] * K[j * P + d]; }
        g[i] = kk; g[C * C + i] = qq;
    }
}
template <int C, int VS>
__global__ void __launch_bounds__(256) fn_gdn_chunk_k(const float * qkv, const float * qk, const float * gates, const float * gram,
                                                      const float * state, float * next, float * out, int kh, int vh, int dim, int n) {
    extern __shared__ float sm[];
    const int P = dim + 1;               // padded row stride: rows of a warp's accesses land in different banks
    float * S = sm;                      // [VS][P]
    float * K = S + VS * P;              // [C][P]
    float * Q = K + C * P;               // [C][P]
    float * A = Q + C * P;               // [C][C]
    float * M = A + C * C;               // [C][C]
    float * E = M + C * C;               // [C][VS] (R, then E)
    float * lg = E + C * VS;             // [C] log of the running decay
    float * bt = lg + C;                 // [C]
    float * eg = bt + C;                 // [C] g_t
    float * rg = eg + C;                 // [C] g_C / g_t
    const int head = blockIdx.x, v0 = blockIdx.y * VS, tid = threadIdx.x, key_head = head % kh;
    const int channels = (2 * kh + vh) * dim;
    for (int i = tid; i < VS * dim; i += blockDim.x) S[(i / dim) * P + i % dim] = state[(int64_t(head) * dim + v0 + i / dim) * dim + i % dim];
    for (int t0 = 0; t0 < n; t0 += C) {
        const int cn = min(C, n - t0);
        __syncthreads();
        for (int i = tid; i < C * dim; i += blockDim.x) {
            const int t = i / dim, d = i % dim;
            K[t * P + d] = t < cn ? qk[(int64_t(t0 + t) * 2 * kh + kh + key_head) * dim + d] : 0.f;
            Q[t * P + d] = t < cn ? qk[(int64_t(t0 + t) * 2 * kh + key_head) * dim + d] : 0.f;
        }
        if (tid == 0) {
            float acc = 0.f;
            for (int t = 0; t < C; ++t) {
                if (t < cn) { acc += logf(fmaxf(gates[2 * (int64_t(t0 + t) * vh + head)], 1e-30f)); bt[t] = gates[2 * (int64_t(t0 + t) * vh + head) + 1]; }
                else bt[t] = 0.f;
                lg[t] = acc;
            }
            for (int t = 0; t < C; ++t) { eg[t] = expf(lg[t]); rg[t] = t < cn ? expf(lg[cn - 1] - lg[t]) : 0.f; }
        }
        __syncthreads();
        const float * g = gram + (int64_t(key_head) * ((n + C - 1) / C) + t0 / C) * 2 * C * C;
        for (int i = tid; i < C * C; i += blockDim.x) {  // A (strict lower) and M (lower incl. diagonal) from the shared grams
            const int t = i / C, j = i % C;
            float a = 0.f, m = 0.f;
            if (j <= t && t < cn) {
                const float ratio = expf(lg[t] - lg[j]);
                if (j < t) a = bt[t] * ratio * g[i];
                m = ratio * g[C * C + i];
            }
            A[i] = a; M[i] = m;
        }
        for (int i = tid; i < C * VS; i += blockDim.x) {  // R = b v - b g (K S0^T)
            const int t = i / VS, v = i % VS;
            float r = 0.f;
            if (t < cn) {
                float ks = 0.f;
                for (int d = 0; d < dim; ++d) ks += K[t * P + d] * S[v * P + d];
                const float val = qkv[int64_t(t0 + t) * channels + 2 * kh * dim + head * dim + v0 + v];
                r = bt[t] * (val - eg[t] * ks);
            }
            E[i] = r;
        }
        __syncthreads();
        if (tid < VS)  // forward substitution, one value column per thread
            for (int t = 1; t < cn; ++t) {
                float e = E[t * VS + tid];
                for (int j = 0; j < t; ++j) e -= A[t * C + j] * E[j * VS + tid];
                E[t * VS + tid] = e;
            }
        __syncthreads();
        for (int i = tid; i < C * VS; i += blockDim.x) {  // O = g (Q S0^T) + M E
            const int t = i / VS, v = i % VS;
            if (t >= cn) continue;
            float o = 0.f;
            for (int d = 0; d < dim; ++d) o += Q[t * P + d] * S[v * P + d];
            o *= eg[t];
            for (int j = 0; j <= t; ++j) o += M[t * C + j] * E[j * VS + v];
            out[(int64_t(t0 + t) * vh + head) * dim + v0 + v] = o;
        }
        __syncthreads();
        const float gc = eg[cn - 1];
        for (int i = tid; i < VS * dim; i += blockDim.x) {  // S = g_C S0 + sum_j (g_C / g_j) e_j k_j^T
            const int v = i / dim, d = i % dim;
            float acc = gc * S[v * P + d];
            for (int j = 0; j < cn; ++j) acc += rg[j] * E[j * VS + v] * K[j * P + d];
            S[v * P + d] = acc;
        }
    }
    __syncthreads();
    for (int i = tid; i < VS * dim; i += blockDim.x) next[(int64_t(head) * dim + v0 + i / dim) * dim + i % dim] = S[(i / dim) * P + i % dim];
}
// WY form of the same chunked rule, split so that only state-dependent work stays sequential. Every chunk, in parallel:
// T = (I + A)^-1 (unit lower triangular), U = T (b V), W = T (b g K), M as above; then E = U - W S0^T. Layouts per
// value head and chunk: U, W [C][dim], M [C][C], lg [C] (running log decay inside the chunk).
template <int C>
__global__ void __launch_bounds__(256) fn_gdn_wy_k(const float * qkv, const float * qk, const float * gates, float * U, float * W,
                                                   float * Mg, float * lgo, int kh, int vh, int dim, int n) {
    extern __shared__ float sm[];
    const int P = dim + 1, head = blockIdx.x, chunk = blockIdx.y, t0 = chunk * C, cn = min(C, n - t0), tid = threadIdx.x;
    const int key_head = head % kh, channels = (2 * kh + vh) * dim;
    float * K = sm; float * Q = K + C * P; float * V = Q + C * P;
    float * A = V + C * P; float * T = A + C * (C + 1);
    float * lg = T + C * (C + 1); float * bt = lg + C; float * eg = bt + C;
    for (int i = tid; i < C * dim; i += blockDim.x) {
        const int t = i / dim, d = i % dim; const bool in = t < cn; const int64_t tt = int64_t(t0 + t);
        K[t * P + d] = in ? qk[(tt * 2 * kh + kh + key_head) * dim + d] : 0.f;
        Q[t * P + d] = in ? qk[(tt * 2 * kh + key_head) * dim + d] : 0.f;
        V[t * P + d] = in ? qkv[tt * channels + 2 * kh * dim + head * dim + d] : 0.f;
    }
    if (tid < 32) {  // C == 32: one lane per token, inclusive scan of the log decay
        const bool in = tid < cn;
        float x = in ? logf(fmaxf(gates[2 * ((int64_t(t0) + tid) * vh + head)], 1e-30f)) : 0.f;
        for (int o = 1; o < 32; o <<= 1) { const float y = __shfl_up_sync(0xffffffffu, x, o); if (tid >= o) x += y; }
        lg[tid] = x; eg[tid] = expf(x); bt[tid] = in ? gates[2 * ((int64_t(t0) + tid) * vh + head) + 1] : 0.f;
    }
    __syncthreads();
    float * Mo = Mg + (int64_t(head) * gridDim.y + chunk) * C * C;
    for (int i = tid; i < C * C; i += blockDim.x) {
        const int t = i / C, j = i % C;
        float a = 0.f, m = 0.f;
        if (j <= t && t < cn) {
            float kk = 0.f, qq = 0.f;
            for (int d = 0; d < dim; ++d) { const float kj = K[j * P + d]; kk += K[t * P + d] * kj; qq += Q[t * P + d] * kj; }
            const float ratio = expf(lg[t] - lg[j]);
            if (j < t) a = bt[t] * ratio * kk;
            m = ratio * qq;
        }
        A[t * (C + 1) + j] = a; Mo[i] = m;
    }
    __syncthreads();
    if (tid < C) {  // column tid of (I + A)^-1 by forward substitution; columns are independent
        const int c = tid;
        for (int t = 0; t < C; ++t) T[t * (C + 1) + c] = t == c ? 1.f : 0.f;
        for (int t = c + 1; t < C; ++t) {
            float acc = 0.f;
            for (int j = c; j < t; ++j) acc += A[t * (C + 1) + j] * T[j * (C + 1) + c];
            T[t * (C + 1) + c] = -acc;
        }
    }
    __syncthreads();
    float * Uo = U + (int64_t(head) * gridDim.y + chunk) * C * dim, * Wo = W + (int64_t(head) * gridDim.y + chunk) * C * dim;
    for (int i = tid; i < C * dim; i += blockDim.x) {
        const int t = i / dim, d = i % dim;
        float u = 0.f, w = 0.f;
        for (int j = 0; j <= t; ++j) { const float tb = T[t * (C + 1) + j] * bt[j]; u += tb * V[j * P + d]; w += tb * eg[j] * K[j * P + d]; }
        Uo[i] = u; Wo[i] = w;
    }
    if (tid < C) lgo[(int64_t(head) * gridDim.y + chunk) * C + tid] = lg[tid];
}
// The sequential part: per C-token chunk E = U - W S^T, O = g (Q S^T) + M E, S = g_C S + sum_j (g_C / g_j) e_j k_j^T.
// Block = one value head x VS value columns; a thread owns output rows t = tid / 8 and columns v = tid % 8 + 8 k.
template <int C, int VS>
__global__ void __launch_bounds__(256) fn_gdn_seq_k(const float * qk, const float * U, const float * W, const float * Mg,
                                                    const float * lgi, const float * state, float * next, float * out,
                                                    int kh, int vh, int dim, int n, int chunks) {
    extern __shared__ float sm[];
    const int P = dim + 1, head = blockIdx.x, v0 = blockIdx.y * VS, tid = threadIdx.x, key_head = head % kh;
    float * S = sm; float * Wc = S + VS * P; float * Qc = Wc + C * P; float * Kc = Qc + C * P;
    float * E = Kc + C * P; float * M = E + C * (VS + 1); float * eg = M + C * C; float * rg = eg + C;
    for (int i = tid; i < VS * dim; i += blockDim.x) S[(i / dim) * P + i % dim] = state[(int64_t(head) * dim + v0 + i / dim) * dim + i % dim];
    constexpr int CPT = VS / 8;  // value columns per thread in the E / O phase
    const int et = tid / 8, ev = tid % 8;
    for (int c = 0; c < chunks; ++c) {
        const int t0 = c * C, cn = min(C, n - t0);
        __syncthreads();
        const float * Ug = U + (int64_t(head) * chunks + c) * C * dim, * Wg = W + (int64_t(head) * chunks + c) * C * dim;
        for (int i = tid; i < C * dim; i += blockDim.x) {
            const int t = i / dim, d = i % dim; const bool in = t < cn; const int64_t tt = int64_t(t0 + t);
            Wc[t * P + d] = Wg[i];
            Qc[t * P + d] = in ? qk[(tt * 2 * kh + key_head) * dim + d] : 0.f;
            Kc[t * P + d] = in ? qk[(tt * 2 * kh + kh + key_head) * dim + d] : 0.f;
        }
        for (int i = tid; i < C * VS; i += blockDim.x) E[(i / VS) * (VS + 1) + i % VS] = Ug[(i / VS) * dim + v0 + i % VS];
        for (int i = tid; i < C * C; i += blockDim.x) M[i] = Mg[(int64_t(head) * chunks + c) * C * C + i];
        if (tid < C) {
            const float * l = lgi + (int64_t(head) * chunks + c) * C;
            eg[tid] = expf(l[tid]); rg[tid] = tid < cn ? expf(l[cn - 1] - l[tid]) : 0.f;
        }
        __syncthreads();
        float ws[CPT], qs[CPT];
        for (int k = 0; k < CPT; ++k) { ws[k] = 0.f; qs[k] = 0.f; }
        for (int d = 0; d < dim; ++d) {
            const float w = Wc[et * P + d], q = Qc[et * P + d];
            for (int k = 0; k < CPT; ++k) { const float sv = S[(ev + 8 * k) * P + d]; ws[k] += w * sv; qs[k] += q * sv; }
        }
        for (int k = 0; k < CPT; ++k) E[et * (VS + 1) + ev + 8 * k] -= ws[k];
        __syncthreads();
        if (et < cn)
            for (int k = 0; k < CPT; ++k) {
                const int v = ev + 8 * k;
                float o = eg[et] * qs[k];
                for (int j = 0; j <= et; ++j) o += M[et * C + j] * E[j * (VS + 1) + v];
                out[(int64_t(t0 + et) * vh + head) * dim + v0 + v] = o;
            }
        __syncthreads();
        const float gc = expf(lgi[(int64_t(head) * chunks + c) * C + cn - 1]);
        const int sv_ = tid / 8, sd0 = tid % 8;  // S update: thread owns value row sv_ (VS == 32) and key columns sd0 + 8 k
        for (int k = sd0; k < dim; k += 8) {
            float acc = gc * S[sv_ * P + k];
            for (int j = 0; j < cn; ++j) acc += rg[j] * E[j * (VS + 1) + sv_] * Kc[j * P + k];
            S[sv_ * P + k] = acc;
        }
    }
    __syncthreads();
    for (int i = tid; i < VS * dim; i += blockDim.x) next[(int64_t(head) * dim + v0 + i / dim) * dim + i % dim] = S[(i / dim) * P + i % dim];
}
__global__ void fn_gated_rms_k(const float * x, const float * gate, const float * weight, float * out,
                               int dim, float eps, __half * outh = nullptr) {
    const int row = blockIdx.x, lane = threadIdx.x;
    float squared = 0.f;
    for (int i = lane; i < dim; i += 32) squared += x[int64_t(row) * dim + i] * x[int64_t(row) * dim + i];
    for (int delta = 16; delta; delta >>= 1) squared += __shfl_xor_sync(0xffffffffu, squared, delta);
    const float inv = rsqrtf(squared / dim + eps);
    for (int i = lane; i < dim; i += 32) {
        const int64_t at = int64_t(row) * dim + i;
        const float v = __fmul_rn(__fmul_rn(__fmul_rn(x[at], inv), weight[i]), 1.f / (1.f + expf(-gate[at])));
        out[at] = v; if (outh) outh[at] = __float2half_rn(v);
    }
}
// fn_gated_rms8_k writing the FP16 image of its output (what a conversion of the fp32 output gives) for the next projection
template<class G> __global__ void fn_gated_rms8_h_k(const float * x, const G * gate, const float * weight, __half * out, int rows, int dim, float eps) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= rows) return;
    float squared = 0.f;
    for (int i = lane; i < dim; i += 32) squared += x[int64_t(row) * dim + i] * x[int64_t(row) * dim + i];
    for (int delta = 16; delta; delta >>= 1) squared += __shfl_xor_sync(0xffffffffu, squared, delta);
    const float inv = rsqrtf(squared / dim + eps);
    for (int i = lane; i < dim; i += 32) {
        const int64_t at = int64_t(row) * dim + i;
        out[at] = __float2half_rn(__fmul_rn(__fmul_rn(__fmul_rn(x[at], inv), weight[i]), 1.f / (1.f + expf(-ldf(gate[at])))));
    }
}
// fn_gated_rms_k at 8 rows per block (prefill blocks; the same per-row arithmetic)
__global__ void fn_gated_rms8_k(const float * x, const float * gate, const float * weight, float * out, int rows, int dim, float eps) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= rows) return;
    float squared = 0.f;
    for (int i = lane; i < dim; i += 32) squared += x[int64_t(row) * dim + i] * x[int64_t(row) * dim + i];
    for (int delta = 16; delta; delta >>= 1) squared += __shfl_xor_sync(0xffffffffu, squared, delta);
    const float inv = rsqrtf(squared / dim + eps);
    for (int i = lane; i < dim; i += 32) {
        const int64_t at = int64_t(row) * dim + i;
        out[at] = __fmul_rn(__fmul_rn(__fmul_rn(x[at], inv), weight[i]), 1.f / (1.f + expf(-gate[at])));
    }
}
__global__ void fn_norm_rope_k(const float * x, const float * weight, float * out,
                               int heads, int dim, int pos, int rotary, float theta, float eps, int input_heads) {
    const int row = blockIdx.x, head = row % heads, token = row / heads, lane = threadIdx.x;
    const float * src = x + (int64_t(token) * heads + head) * dim * input_heads;
    float ss = 0.f;
    for (int d = lane; d < dim; d += 32) ss += src[d] * src[d];
    for (int step = 16; step; step >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, step);
    const float inv = rsqrtf(ss / dim + eps);
    const int half = rotary / 2;
    for (int d = lane; d < dim; d += 32) {
        float v = __fmul_rn(__fmul_rn(src[d], inv), weight[d]);
        if (d < rotary) {
            const int pair = d % half;
            const double angle = double(pos + token) / pow(double(theta), double(2 * pair) / rotary);
            const float cosine = float(cos(angle)), sine = float(sin(angle));
            const float other = __fmul_rn(__fmul_rn(src[d < half ? d + half : d - half], inv), weight[d < half ? d + half : d - half]);
            v = d < half ? v * cosine - other * sine : v * cosine + other * sine;
        }
        out[int64_t(row) * dim + d] = v;
    }
}
// fn_norm_rope_k's cosine / sine per (token, pair) once (the same double expressions, so the same floats), and the norm
// with 8 rows per block reading them: bit-identical, without the per-head FP64 pow / cos / sin (GB10: FP64 at 1/64 rate)
__global__ void fn_rope_table_k(float2 * tab, int n, int pos, int rotary, float theta) {
    const int half = rotary / 2, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * half) return;
    const int token = i / half, pair = i % half;
    const double angle = double(pos + token) / pow(double(theta), double(2 * pair) / rotary);
    tab[i] = make_float2(float(cos(angle)), float(sin(angle)));
}
__global__ void fn_norm_rope_tab_k(const float * x, const float * weight, float * out, const float2 * tab,
                                   int rows, int heads, int dim, int rotary, float eps, int input_heads) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= rows) return;
    const int head = row % heads, token = row / heads;
    const float * src = x + (int64_t(token) * heads + head) * dim * input_heads;
    float ss = 0.f;
    for (int d = lane; d < dim; d += 32) ss += src[d] * src[d];
    for (int step = 16; step; step >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, step);
    const float inv = rsqrtf(ss / dim + eps);
    const int half = rotary / 2;
    for (int d = lane; d < dim; d += 32) {
        float v = __fmul_rn(__fmul_rn(src[d], inv), weight[d]);
        if (d < rotary) {
            const float2 cs = tab[int64_t(token) * half + d % half];
            const float cosine = cs.x, sine = cs.y;
            const float other = __fmul_rn(__fmul_rn(src[d < half ? d + half : d - half], inv), weight[d < half ? d + half : d - half]);
            v = d < half ? v * cosine - other * sine : v * cosine + other * sine;
        }
        out[int64_t(row) * dim + d] = v;
    }
}
__global__ void fn_attention_k(const float * q, const __nv_bfloat16 * k, const __nv_bfloat16 * v,
                               float * out, int heads, int kvheads, int dim, int pos) {
    const int head = blockIdx.x, token = blockIdx.y, tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int kh = head / (heads / kvheads), count = pos + token + 1;
    const float * query = q + (int64_t(token) * heads + head) * dim;
    extern __shared__ float scores[];
    __shared__ float reduction[128];
    for (int key = warp; key < count; key += 4) {
        float dot = 0.f;
        for (int d = lane; d < dim; d += 32) dot += query[d] * __bfloat162float(k[(int64_t(key) * kvheads + kh) * dim + d]);
        for (int step = 16; step; step >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, step);
        if (!lane) scores[key] = dot / sqrtf(float(dim));
    }
    __syncthreads();
    float maximum = -INFINITY;
    for (int key = tid; key < count; key += 128) maximum = fmaxf(maximum, scores[key]);
    reduction[tid] = maximum; __syncthreads();
    for (int step = 64; step; step >>= 1) { if (tid < step) reduction[tid] = fmaxf(reduction[tid], reduction[tid + step]); __syncthreads(); }
    maximum = reduction[0];
    // Every thread must finish reading the maximum before reduction is reused.
    __syncthreads();
    float sum = 0.f;
    for (int key = tid; key < count; key += 128) { scores[key] = expf(scores[key] - maximum); sum += scores[key]; }
    reduction[tid] = sum; __syncthreads();
    for (int step = 64; step; step >>= 1) { if (tid < step) reduction[tid] += reduction[tid + step]; __syncthreads(); }
    const float inv = 1.f / reduction[0];
    for (int d = tid; d < dim; d += 128) {
        float value = 0.f;
        for (int key = 0; key < count; ++key) value += scores[key] * __bfloat162float(v[(int64_t(key) * kvheads + kh) * dim + d]);
        out[(int64_t(token) * heads + head) * dim + d] = value * inv;
    }
}
__global__ void fn_attention_gate_k(float * out, const float * qg, int dim, int count, __half * outh = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float v = out[i] * (1.f / (1.f + expf(-qg[(int64_t(i) / dim) * 2 * dim + dim + i % dim])));
    out[i] = v; if (outh) outh[i] = __float2half_rn(v);
}
__global__ void fn_attention_gate_h_k(const float * in, const float * qg, __half * out, int dim, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = __float2half_rn(in[i] * (1.f / (1.f + expf(-qg[(int64_t(i) / dim) * 2 * dim + dim + i % dim]))));
}
} // namespace

__global__ void fn_swiglu_bf16_h_k(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __half * o, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; if (i >= n) return;
    const float a = __bfloat162float(g[i]); o[i] = __float2half_rn(a / (1.f + expf(-a)) * __bfloat162float(u[i]));
}
// same element arithmetic as fn_swiglu_bf16_h_k, only on the assignments of a grouped-expert pass (slot lists); blockIdx.x
// strides over the slot's rows (a cap x slots grid would launch mostly empty blocks)
__global__ void fn_swiglu_bf16_h_groups_k(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __half * o, const int * counts,
                                               const int * groups, int capacity, int ff) {
    const int slot = blockIdx.y, n = counts[slot];
    for (int col = blockIdx.x; col < n; col += gridDim.x) {
        const int64_t base = int64_t(groups[int64_t(slot) * capacity + col]) * ff;
        for (int j = threadIdx.x; j < ff; j += blockDim.x) {
            const int64_t i = base + j;
            const float a = __bfloat162float(g[i]); o[i] = __float2half_rn(__fmul_rn(__fdiv_rn(a, __fadd_rn(1.f, expf(-a))), __bfloat162float(u[i])));
        }
    }
}
__global__ void fn_swiglu_f32_k(const float * g, const float * u, float * o, int64_t n, __half * oh = nullptr) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; if (i >= n) return;
    const float a = g[i], v = a / (1.f + expf(-a)) * u[i]; o[i] = v; if (oh) oh[i] = __float2half_rn(v);
}
__global__ void fn_moe_combine_k(const __nv_bfloat16 * r, const float * w, const float * sh, const float * sw, float * o, int h, int k, int n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; if (i >= int64_t(n) * h) return;
    const int t = int(i / h), j = int(i % h); float v = 0.f;
    for (int e = 0; e < k; ++e) v += w[t * k + e] * __bfloat162float(r[(int64_t(t) * k + e) * h + j]);
    o[i] = v + sw[t] * sh[i];
}
// fn_moe_combine_k then combine_k in place over the wide rows, one thread per (token, column) for all streams: the expert
// sum is formed once and never stored (the same arithmetic as the two kernels)
// ar / coef (optional, directional ablation): the FFN output loses coef[t] * ar (coef from fn_ablate_moe_coef)
template<class R> __global__ void fn_moe_hc_combine_k(const __nv_bfloat16 * r, const float * w, const float * sh, const float * sw,
                                                      const float * inject, R * wide, int h, int k, int c, int n,
                                                      const float * ar, const float * coef) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; if (i >= int64_t(n) * h) return;
    const int t = int(i / h), j = int(i % h); float v = 0.f;
    for (int e = 0; e < k; ++e) v += w[t * k + e] * __bfloat162float(r[(int64_t(t) * k + e) * h + j]);
    float fo = v + sw[t] * sh[i];
    if (ar) fo = __fsub_rn(fo, __fmul_rn(coef[t], ar[j]));
    for (int stream = 0; stream < c; ++stream) {
        const float scatter = 2.f / (1.f + expf(-inject[t * c + stream] / c));
        const int64_t at = (int64_t(t) * c + stream) * h + j;
        wide[at] = wr<R>(__fadd_rn(rdf(wide[at]), __fmul_rn(fo, scatter)));
    }
}
// gridDim.y splits the columns: block (b, k) covers vectors [k*span, (k+1)*span) and writes part[k][row] (or y when
// gridDim.y == 1); fn_gemv_sum_k then adds the partials in a fixed order (deterministic).
__global__ void fn_gemv_bf16_k(const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uint4 * wr = reinterpret_cast<const uint4 *>(w + int64_t(row) * cols);
    const int nv = cols / 8, span = (nv + gridDim.y - 1) / gridDim.y, v0 = blockIdx.y * span, v1 = min(nv, v0 + span);
    float sum = 0.f;
    for (int v = v0 + lane; v < v1; v += 32) {
        const uint4 packed = wr[v];
        const __nv_bfloat16 * wv = reinterpret_cast<const __nv_bfloat16 *>(&packed);
        const float4 xa = reinterpret_cast<const float4 *>(x)[2 * v], xb = reinterpret_cast<const float4 *>(x)[2 * v + 1];
        const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum += __bfloat162float(wv[k]) * __bfloat162float(__float2bfloat16_rn(xs[k]));
    }
    for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if (!lane) y[int64_t(blockIdx.y) * rows + row] = sum;
}
__global__ void fn_gemv_sum_k(const float * part, float * y, int rows, int splits) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x; if (r >= rows) return;
    float t = 0.f; for (int k = 0; k < splits; ++k) t += part[int64_t(k) * rows + r]; y[r] = t;
}
// Split-K attention (flash decoding): block (head, token, split) scores keys [split*chunk, ...) with 8 warps, lanes over
// dims (dim <= 256, multiple of 32); partials (max, sum, acc[dim]) are merged by fn_attention_merge_k.
__device__ __forceinline__ void attention_split_body(const float * query, const __nv_bfloat16 * k, const __nv_bfloat16 * v, float * out,
                                                     int kh, int kvheads, int dim, int count, int split, int chunk) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int begin = split * chunk, end = min(count, begin + chunk);
    extern __shared__ float sm[];  // scores[chunk] then acc[8][dim]
    float * scores = sm; float * acc = sm + chunk;
    __shared__ float red[8];
    if (begin >= end) { if (!tid) { out[dim] = -INFINITY; out[dim + 1] = 0.f; } return; }
    const float scale = 1.f / sqrtf(float(dim));
    for (int key = begin + warp; key < end; key += 8) {
        float dot = 0.f;
        const __nv_bfloat16 * kr = k + (int64_t(key) * kvheads + kh) * dim;
        for (int d = lane; d < dim; d += 32) dot += query[d] * __bfloat162float(kr[d]);
        for (int st = 16; st; st >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, st);
        if (!lane) scores[key - begin] = dot * scale;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int i = tid; i < end - begin; i += blockDim.x) m = fmaxf(m, scores[i]);
    for (int st = 16; st; st >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, st));
    if (!lane) red[warp] = m;
    __syncthreads();
    m = red[0]; for (int w = 1; w < 8; ++w) m = fmaxf(m, red[w]);
    __syncthreads();
    float l = 0.f;
    for (int i = tid; i < end - begin; i += blockDim.x) { const float e = expf(scores[i] - m); scores[i] = e; l += e; }
    for (int st = 16; st; st >>= 1) l += __shfl_xor_sync(0xffffffffu, l, st);
    if (!lane) red[warp] = l;
    __syncthreads();
    float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const int per = dim / 32;
    for (int key = begin + warp; key < end; key += 8) {
        const float w = scores[key - begin]; const __nv_bfloat16 * vr = v + (int64_t(key) * kvheads + kh) * dim;
        for (int j = 0; j < per; ++j) a[j] += w * __bfloat162float(vr[lane + 32 * j]);
    }
    for (int j = 0; j < per; ++j) acc[warp * dim + lane + 32 * j] = a[j];
    __syncthreads();
    for (int d = tid; d < dim; d += blockDim.x) { float t = 0.f; for (int w = 0; w < 8; ++w) t += acc[w * dim + d]; out[d] = t; }
    if (!tid) { float t = 0.f; for (int w = 0; w < 8; ++w) t += red[w]; out[dim] = m; out[dim + 1] = t; }
}
__global__ void fn_attention_split_k(const float * q, const __nv_bfloat16 * k, const __nv_bfloat16 * v, float * part,
                                     int heads, int kvheads, int dim, int pos, int chunk, int splits) {
    const int head = blockIdx.x, token = blockIdx.y, split = blockIdx.z;
    attention_split_body(q + (int64_t(token) * heads + head) * dim, k, v, part + ((int64_t(token) * heads + head) * splits + split) * (dim + 2),
                         head / (heads / kvheads), kvheads, dim, pos + token + 1, split, chunk);
}
__device__ __forceinline__ int attn_seq_of(const AttnSeqs & s, int row) {
    int q = 0;
    while (q + 1 < s.count && row >= s.off[q + 1]) ++q;
    return q;
}
// row = a token of the batch; its sequence's K/V and causal count. Splits past a sequence's own count write the empty
// partial (-inf), which the merge skips: the same bits as fn_attention_split_k with that sequence's split count.
__global__ void fn_attention_split_multi_k(const float * q, const AttnSeqs seqs, float * part, int heads, int kvheads, int dim,
                                           int chunk, int splits) {
    const int head = blockIdx.x, row = blockIdx.y, split = blockIdx.z, sq = attn_seq_of(seqs, row);
    attention_split_body(q + (int64_t(row) * heads + head) * dim, seqs.k[sq], seqs.v[sq], part + ((int64_t(row) * heads + head) * splits + split) * (dim + 2),
                         head / (heads / kvheads), kvheads, dim, seqs.pos[sq] + row - seqs.off[sq] + 1, split, chunk);
}
__global__ void fn_rope_table_multi_k(float2 * tab, const AttnSeqs seqs, int n, int rotary, float theta) {
    const int half = rotary / 2, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * half) return;
    const int row = i / half, pair = i % half, sq = attn_seq_of(seqs, row);
    const double angle = double(seqs.pos[sq] + row - seqs.off[sq]) / pow(double(theta), double(2 * pair) / rotary);
    tab[i] = make_float2(float(cos(angle)), float(sin(angle)));
}
__global__ void fn_attention_merge_k(const float * part, float * out, int heads, int dim, int splits) {
    const int head = blockIdx.x, token = blockIdx.y;
    const float * p = part + (int64_t(token) * heads + head) * splits * (dim + 2);
    float M = -INFINITY; for (int s = 0; s < splits; ++s) M = fmaxf(M, p[s * (dim + 2) + dim]);
    float L = 0.f; for (int s = 0; s < splits; ++s) { const float mm = p[s * (dim + 2) + dim]; if (mm > -INFINITY) L += expf(mm - M) * p[s * (dim + 2) + dim + 1]; }
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float t = 0.f;
        for (int s = 0; s < splits; ++s) { const float mm = p[s * (dim + 2) + dim]; if (mm > -INFINITY) t += expf(mm - M) * p[s * (dim + 2) + d]; }
        out[(int64_t(token) * heads + head) * dim + d] = t / L;
    }
}
template<int T> __global__ void fn_gemv_bf16_multi_k(const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uint4 * wr = reinterpret_cast<const uint4 *>(w + int64_t(row) * cols);
    float sum[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.f;
    for (int v = lane; v < cols / 8; v += 32) {
        const uint4 packed = wr[v];
        const __nv_bfloat16 * wv = reinterpret_cast<const __nv_bfloat16 *>(&packed);
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 xa = reinterpret_cast<const float4 *>(x + int64_t(t) * cols)[2 * v], xb = reinterpret_cast<const float4 *>(x + int64_t(t) * cols)[2 * v + 1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum[t] += __bfloat162float(wv[k]) * __bfloat162float(__float2bfloat16_rn(xs[k]));
        }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        for (int d = 16; d; d >>= 1) sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], d);
        if (!lane) y[int64_t(t) * rows + row] = sum[t];
    }
}
// One block per row (<= 256 threads): the columns spread over several warps instead of one.
template<int T> __global__ void fn_gemv_bf16_few_k(const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols, int64_t ldy) {
    const int row = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const uint4 * wr = reinterpret_cast<const uint4 *>(w + int64_t(row) * cols);
    float sum[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.f;
#pragma unroll 4  // several columns' weight loads in flight (one accumulation order per sum, as before)
    for (int v = threadIdx.x; v < cols / 8; v += blockDim.x) {
        const uint4 packed = wr[v];
        const __nv_bfloat16 * wv = reinterpret_cast<const __nv_bfloat16 *>(&packed);
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 xa = reinterpret_cast<const float4 *>(x + int64_t(t) * cols)[2 * v], xb = reinterpret_cast<const float4 *>(x + int64_t(t) * cols)[2 * v + 1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum[t] += __bfloat162float(wv[k]) * __bfloat162float(__float2bfloat16_rn(xs[k]));
        }
    }
    __shared__ float part[T][8];
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        for (int d = 16; d; d >>= 1) sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], d);
        if (!lane) part[t][warp] = sum[t];
    }
    __syncthreads();
    if (threadIdx.x < T) {
        float r = 0.f;
        for (int k = 0; k < int(blockDim.x / 32); ++k) r += part[threadIdx.x][k];
        y[int64_t(threadIdx.x) * ldy + row] = r;
    }
}
// fn_gemv_bf16_few_k for a prefill chunk: R rows x T tokens per block, so x is read once per R rows instead of once
// per row. Each (row, token) sum keeps fn_gemv_bf16_few_k's order (same thread count, columns per thread, reductions).
// TF: blockIdx.x is the token tile and blockIdx.y the row block, so the blocks that share weight rows run together and
// all but the first read them from L2 (more than T tokens in one launch instead of one launch per T tokens)
template<int R, int T, bool TF = false> __global__ void fn_gemv_bf16_tiles_k(const __nv_bfloat16 * w, const float * x, float * y, int rows,
                                                            int cols, int tokens, int64_t ldy) {
    const int row0 = (TF ? blockIdx.y : blockIdx.x) * R, t0 = (TF ? blockIdx.x : blockIdx.y) * T, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    float sum[R][T];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < T; ++t) sum[r][t] = 0.f;
#pragma unroll 4  // several columns' weight loads in flight (one accumulation order per sum, as before)
    for (int v = threadIdx.x; v < cols / 8; v += blockDim.x) {
        float xs[T][8];
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const int tt = min(t0 + t, tokens - 1);
            const float4 xa = reinterpret_cast<const float4 *>(x + int64_t(tt) * cols)[2 * v], xb = reinterpret_cast<const float4 *>(x + int64_t(tt) * cols)[2 * v + 1];
            xs[t][0] = xa.x; xs[t][1] = xa.y; xs[t][2] = xa.z; xs[t][3] = xa.w; xs[t][4] = xb.x; xs[t][5] = xb.y; xs[t][6] = xb.z; xs[t][7] = xb.w;
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint4 packed = reinterpret_cast<const uint4 *>(w + int64_t(min(row0 + r, rows - 1)) * cols)[v];
            const __nv_bfloat16 * wv = reinterpret_cast<const __nv_bfloat16 *>(&packed);
            #pragma unroll
            for (int t = 0; t < T; ++t)
                #pragma unroll
                for (int k = 0; k < 8; ++k) sum[r][t] += __bfloat162float(wv[k]) * __bfloat162float(__float2bfloat16_rn(xs[t][k]));
        }
    }
    __shared__ float part[R * T][8];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            float s = sum[r][t];
            for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
            if (!lane) part[r * T + t][warp] = s;
        }
    __syncthreads();
    for (int i = threadIdx.x; i < R * T; i += blockDim.x) {
        const int r = i / T, t = i % T;
        if (row0 + r >= rows || t0 + t >= tokens) continue;
        float s = 0.f;
        for (int k = 0; k < int(blockDim.x / 32); ++k) s += part[i][k];
        y[int64_t(t0 + t) * ldy + row0 + r] = s;
    }
}
// fn_gemv_bf16_tiles_k on an input already rounded to bf16 (fn_round_bf16): the kernel rounds x to bf16 before every
// product anyway, so the sums are the same bits and each 8-column load is 16 bytes instead of 32.
template<int R, int T> __global__ void fn_gemv_bf16x_tiles_k(const __nv_bfloat16 * w, const __nv_bfloat16 * x, float * y, int rows,
                                                             int cols, int tokens, int64_t ldy) {
    const int row0 = blockIdx.x * R, t0 = blockIdx.y * T, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    float sum[R][T];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < T; ++t) sum[r][t] = 0.f;
#pragma unroll 4  // several columns' weight loads in flight (one accumulation order per sum, as before)
    for (int v = threadIdx.x; v < cols / 8; v += blockDim.x) {
        float xs[T][8];
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const uint4 p = reinterpret_cast<const uint4 *>(x + int64_t(min(t0 + t, tokens - 1)) * cols)[v];
            const __nv_bfloat16 * xv = reinterpret_cast<const __nv_bfloat16 *>(&p);
            #pragma unroll
            for (int k = 0; k < 8; ++k) xs[t][k] = __bfloat162float(xv[k]);
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint4 packed = reinterpret_cast<const uint4 *>(w + int64_t(min(row0 + r, rows - 1)) * cols)[v];
            const __nv_bfloat16 * wv = reinterpret_cast<const __nv_bfloat16 *>(&packed);
            #pragma unroll
            for (int t = 0; t < T; ++t)
                #pragma unroll
                for (int k = 0; k < 8; ++k) sum[r][t] += __bfloat162float(wv[k]) * xs[t][k];
        }
    }
    __shared__ float part[R * T][8];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            float s = sum[r][t];
            for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
            if (!lane) part[r * T + t][warp] = s;
        }
    __syncthreads();
    for (int i = threadIdx.x; i < R * T; i += blockDim.x) {
        const int r = i / T, t = i % T;
        if (row0 + r >= rows || t0 + t >= tokens) continue;
        float s = 0.f;
        for (int k = 0; k < int(blockDim.x / 32); ++k) s += part[i][k];
        y[int64_t(t0 + t) * ldy + row0 + r] = s;
    }
}
__global__ void fn_round_bf16_k(const float * x, __nv_bfloat16 * xb, int64_t n) {
    const int64_t i = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        const float4 v = *reinterpret_cast<const float4 *>(x + i);
        xb[i] = __float2bfloat16_rn(v.x); xb[i + 1] = __float2bfloat16_rn(v.y); xb[i + 2] = __float2bfloat16_rn(v.z); xb[i + 3] = __float2bfloat16_rn(v.w);
    } else for (int64_t j = i; j < n; ++j) xb[j] = __float2bfloat16_rn(x[j]);
}
// Short rows (<= 512 columns): 8 lanes per row, 4 rows per warp, so each lane keeps several loads in flight.
// tokens > T: blockIdx.x is the token tile (tiles of one row block run together, weights from L2), blockIdx.y the row
// block; each (row, token) sum is the same as with one launch per T tokens
template<int T> __global__ void fn_gemv_bf16_short_k(const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols, int tokens = T) {
    const bool tiled = tokens > T;
    const int rb = tiled ? blockIdx.y : blockIdx.x, t0 = tiled ? int(blockIdx.x) * T : 0;
    const int row = (rb * blockDim.x + threadIdx.x) / 8, sub = threadIdx.x & 7;
    const bool live = row < rows;
    x += int64_t(t0) * cols; y += int64_t(t0) * rows;
    const uint4 * wr = reinterpret_cast<const uint4 *>(w + int64_t(live ? row : 0) * cols);
    float sum[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.f;
    for (int v = sub; live && v < cols / 8; v += 8) {
        const uint4 packed = wr[v];
        const __nv_bfloat16 * wv = reinterpret_cast<const __nv_bfloat16 *>(&packed);
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 xa = reinterpret_cast<const float4 *>(x + int64_t(min(t, tokens - 1 - t0)) * cols)[2 * v], xb = reinterpret_cast<const float4 *>(x + int64_t(min(t, tokens - 1 - t0)) * cols)[2 * v + 1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum[t] += __bfloat162float(wv[k]) * __bfloat162float(__float2bfloat16_rn(xs[k]));
        }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        for (int d = 4; d; d >>= 1) sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], d);
        if (live && !sub && t0 + t < tokens) y[int64_t(t) * rows + row] = sum[t];
    }
}
// DFlash2 target features: token t's residual [c][h] (stream-major) averaged over the c streams, BF16, row t at y + t * ys
template <typename T>
__global__ void hc_mean_bf16_k(const T * x, int n, int c, int h, __nv_bfloat16 * y, int64_t ys) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= int64_t(n) * h) return;
    const int64_t t = i / h, d = i % h;
    float s = 0.f;
    for (int k = 0; k < c; ++k) s += float(x[(t * c + k) * h + d]);
    y[t * ys + d] = __float2bfloat16_rn(s / float(c));
}
void hc_mean_bf16(const float * x, int n, int c, int h, __nv_bfloat16 * y, int64_t y_stride, cudaStream_t s) {
    const int64_t count = int64_t(n) * h;
    if (count) hc_mean_bf16_k<<<unsigned((count + 255) / 256), 256, 0, s>>>(x, n, c, h, y, y_stride);
}
void hc_mean_bf16(const __nv_bfloat16 * x, int n, int c, int h, __nv_bfloat16 * y, int64_t y_stride, cudaStream_t s) {
    const int64_t count = int64_t(n) * h;
    if (count) hc_mean_bf16_k<<<unsigned((count + 255) / 256), 256, 0, s>>>(x, n, c, h, y, y_stride);
}
void hc_init(const float * embedding, float * residual, int h, int c, int n, cudaStream_t s) {
    shape(h, c, n);
    if (!embedding || !residual) throw std::invalid_argument("HC init: null pointer");
    const int count = h * c * n;
    init_k<<<(int64_t(count) + 255) / 256, 256, 0, s>>>(embedding, residual, h, c, count);
}
void hc_combine_norm(const float * residual, const float * block, const float * inject, const float * gamma, float * combined, float * normed,
                     int h, int c, int n, float eps, cudaStream_t s) {
    shape(h, c, n);
    if (!residual || !block || !inject || !gamma || !combined || !normed || !std::isfinite(eps) || eps <= 0.f) throw std::invalid_argument("HC combine+norm: invalid pointer or epsilon");
    combine_norm_k<<<c * n, 256, 0, s>>>(residual, block, inject, gamma, combined, normed, h, c, eps);
}
void hc_combine_norm_bf16(const float * residual, const float * block, const float * inject, const float * gamma, float * combined,
                          float * normed, __nv_bfloat16 * normb, int h, int c, int n, float eps, cudaStream_t s) {
    shape(h, c, n);
    if (!residual || !block || !inject || !gamma || !combined || !normed || !normb || combined == residual || !std::isfinite(eps) || eps <= 0.f)
        throw std::invalid_argument("HC combine+norm (BF16 image): invalid pointer or epsilon");
    if (h > kNormKept * 256) {
        hc_combine(residual, block, inject, combined, h, c, n, s);
        hc_norm_bf16(combined, gamma, normed, normb, h, c, n, eps, s);
        return;
    }
    combine_norm_bf16_k<<<c * n, 256, 0, s>>>(residual, block, inject, gamma, combined, normed, normb, h, c, eps);
}
void hc_norm(const float * x, const float * gamma, float * out, int h, int c, int n, float eps, cudaStream_t s) {
    shape(h, c, n);
    if (!x || !gamma || !out || !std::isfinite(eps) || eps <= 0.f) throw std::invalid_argument("HC norm: invalid pointer or epsilon");
    norm_k<<<c * n, 256, 0, s>>>(x, gamma, out, h, c, eps);
}
void hc_norm_bf16(const float * x, const float * gamma, float * out, __nv_bfloat16 * outb, int h, int c, int n, float eps, cudaStream_t s) {
    shape(h, c, n);
    if (!x || !gamma || !out || !outb || !std::isfinite(eps) || eps <= 0.f) throw std::invalid_argument("HC norm: invalid pointer or epsilon");
    norm_bf16_k<<<c * n, 256, 0, s>>>(x, gamma, out, outb, h, c, eps);
}
// combine_k and norm_rs_bf16_k in one pass over the row (token, stream): out = residual + block * scatter is written
// once and its sum of squares taken in the same loop (the same per-thread strides and reduction as norm_rs_bf16_k, so rs
// and the bf16 image are bit-identical to the two kernels); the second pass reads the fresh row back from L2
// RO = BF16 (layer-major prefill): the sum of squares and the image use the stored (rounded) value the next read sees
template<class T, class RI = float, class RO = float>
__global__ void combine_norm_rs_k(const RI * residual, const float * block, const float * inject, RO * out,
                                  const float * gamma, float * rs, T * outb, int h, int c, float eps, __nv_bfloat16 * outb2 = nullptr) {
    const int row = blockIdx.x, tid = threadIdx.x, token = row / c, stream = row % c;
    const float scatter = 2.f / (1.f + expf(-inject[token * c + stream] / c));
    const RI * res = residual + int64_t(row) * h; const float * blk = block + int64_t(token) * h; RO * dst = out + int64_t(row) * h;
    float sum = 0.f;
    for (int j = tid; j < h; j += blockDim.x) {
        const float v = rdf(wr<RO>(__fadd_rn(rdf(res[j]), __fmul_rn(blk[j], scatter)))); dst[j] = wr<RO>(v); sum += v * v; }
    __shared__ float partial[256];
    partial[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(partial[0] / h + eps);
    if (tid == 0) rs[row] = inv;
    for (int j = tid; j < h; j += blockDim.x)
    {   const float v = __fmul_rn(__fmul_rn(rdf(dst[j]), inv), gamma[stream * h + j]);
        outb[int64_t(row) * h + j] = img16<T>(v); if (outb2) outb2[int64_t(row) * h + j] = __float2bfloat16_rn(v); }
}
void hc_combine_norm_rs_bf16(const float * residual, const float * block, const float * inject, float * out, const float * gamma,
                             float * rs, __nv_bfloat16 * outb, int h, int c, int n, float eps, cudaStream_t s) {
    shape(h, c, n);
    if (!residual || !block || !inject || !out || !gamma || !rs || !outb || !std::isfinite(eps) || eps <= 0.f)
        throw std::invalid_argument("HC combine + norm (rs): invalid pointer or epsilon");
    combine_norm_rs_k<<<c * n, 256, 0, s>>>(residual, block, inject, out, gamma, rs, outb, h, c, eps);
}
template<class RI, class RO> static void combine_norm_rs_h_run(const RI * residual, const float * block, const float * inject, RO * out, const float * gamma,
                                                               float * rs, __half * outh, int h, int c, int n, float eps, cudaStream_t s, __nv_bfloat16 * outb) {
    shape(h, c, n);
    if (!residual || !block || !inject || !out || !gamma || !rs || !outh || !std::isfinite(eps) || eps <= 0.f)
        throw std::invalid_argument("HC combine + norm (rs, fp16): invalid pointer or epsilon");
    combine_norm_rs_k<<<c * n, 256, 0, s>>>(residual, block, inject, out, gamma, rs, outh, h, c, eps, outb);
}
void hc_combine_norm_rs_h(const float * residual, const float * block, const float * inject, float * out, const float * gamma,
                          float * rs, __half * outh, int h, int c, int n, float eps, cudaStream_t s, __nv_bfloat16 * outb) {
    combine_norm_rs_h_run(residual, block, inject, out, gamma, rs, outh, h, c, n, eps, s, outb); }
void hc_combine_norm_rs_h(const float * residual, const float * block, const float * inject, __nv_bfloat16 * out, const float * gamma,
                          float * rs, __half * outh, int h, int c, int n, float eps, cudaStream_t s, __nv_bfloat16 * outb) {
    combine_norm_rs_h_run(residual, block, inject, out, gamma, rs, outh, h, c, n, eps, s, outb); }
void hc_combine_norm_rs_h(const __nv_bfloat16 * residual, const float * block, const float * inject, __nv_bfloat16 * out, const float * gamma,
                          float * rs, __half * outh, int h, int c, int n, float eps, cudaStream_t s, __nv_bfloat16 * outb) {
    combine_norm_rs_h_run(residual, block, inject, out, gamma, rs, outh, h, c, n, eps, s, outb); }
void hc_norm_rs_bf16(const float * x, const float * gamma, float * rs, __nv_bfloat16 * outb, int h, int c, int n, float eps, cudaStream_t s) {
    shape(h, c, n);
    if (!x || !gamma || !rs || !outb || !std::isfinite(eps) || eps <= 0.f) throw std::invalid_argument("HC norm (rs): invalid pointer or epsilon");
    norm_rs_k<<<c * n, 256, 0, s>>>(x, gamma, rs, outb, h, c, eps);
}
template<class R> static void norm_rs_h_run(const R * x, const float * gamma, float * rs, __half * outh, int h, int c, int n, float eps, cudaStream_t s,
                                            __nv_bfloat16 * outb) {
    shape(h, c, n);
    if (!x || !gamma || !rs || !outh || !std::isfinite(eps) || eps <= 0.f) throw std::invalid_argument("HC norm (rs, fp16): invalid pointer or epsilon");
    norm_rs_k<<<c * n, 256, 0, s>>>(x, gamma, rs, outh, h, c, eps, outb);
}
void hc_norm_rs_h(const float * x, const float * gamma, float * rs, __half * outh, int h, int c, int n, float eps, cudaStream_t s,
                  __nv_bfloat16 * outb) { norm_rs_h_run(x, gamma, rs, outh, h, c, n, eps, s, outb); }
void hc_norm_rs_h(const __nv_bfloat16 * x, const float * gamma, float * rs, __half * outh, int h, int c, int n, float eps, cudaStream_t s,
                  __nv_bfloat16 * outb) { norm_rs_h_run(x, gamma, rs, outh, h, c, n, eps, s, outb); }
__global__ void bf16_rows_to_f32_k(const __nv_bfloat16 * x, float * y, int64_t count) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; if (i < count) y[i] = __bfloat162float(x[i]);
}
__global__ void f32_rows_to_bf16_k(const float * x, __nv_bfloat16 * y, int64_t count) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; if (i < count) y[i] = __float2bfloat16_rn(x[i]);
}
void wide_unpack(const __nv_bfloat16 * x, float * y, int64_t count, cudaStream_t s) {
    if (!x || !y || count <= 0) throw std::invalid_argument("wide unpack: invalid shape or pointer");
    bf16_rows_to_f32_k<<<(count + 255) / 256, 256, 0, s>>>(x, y, count);
}
void wide_pack(const float * x, __nv_bfloat16 * y, int64_t count, cudaStream_t s) {
    if (!x || !y || count <= 0) throw std::invalid_argument("wide pack: invalid shape or pointer");
    f32_rows_to_bf16_k<<<(count + 255) / 256, 256, 0, s>>>(x, y, count);
}
void hc_mix_rs(const float * x, const float * rs, const float * gamma, const float * logits, float * out, int h, int c, int n, cudaStream_t s) {
    shape(h, c, n);
    if (!x || !rs || !gamma || !logits || !out) throw std::invalid_argument("HC mix (rs): null pointer");
    const int count = h * n;
    mix_rs_k<<<(int64_t(count) + 255) / 256, 256, 0, s>>>(x, rs, gamma, logits, out, h, c, count);
}
template<class R> static void mix_rs_h_run(const R * x, const float * rs, const float * gamma, const __half * logits, float * out, int h, int c, int n,
                                           cudaStream_t s, __half * outh, __nv_bfloat16 * outb) {
    shape(h, c, n);
    if (!x || !rs || !gamma || !logits || !out) throw std::invalid_argument("HC mix (rs, fp16 logits): null pointer");
    const int count = h * n;
    mix_rs_h_k<<<(int64_t(count) + 255) / 256, 256, 0, s>>>(x, rs, gamma, logits, out, h, c, count, outh, outb);
}
void hc_mix_rs_h(const float * x, const float * rs, const float * gamma, const __half * logits, float * out, int h, int c, int n, cudaStream_t s,
                 __half * outh, __nv_bfloat16 * outb) { mix_rs_h_run(x, rs, gamma, logits, out, h, c, n, s, outh, outb); }
void hc_mix_rs_h(const __nv_bfloat16 * x, const float * rs, const float * gamma, const __half * logits, float * out, int h, int c, int n, cudaStream_t s,
                 __half * outh, __nv_bfloat16 * outb) { mix_rs_h_run(x, rs, gamma, logits, out, h, c, n, s, outh, outb); }
void hc_low_silu_bf16(float * x, __nv_bfloat16 * xb, int count, int c, cudaStream_t s) {
    if (!x || !xb || count <= 0 || c <= 0) throw std::invalid_argument("HC low-rank: invalid shape or pointer");
    low_bf16_k<<<(int64_t(count) + 255) / 256, 256, 0, s>>>(x, xb, count, c);
}
void hc_low_split_h(const float * y, int ld, int low, int streams, __half * lowh, float * inject, int n, cudaStream_t s) {
    if (!y || !lowh || !inject || n <= 0 || low <= 0 || streams <= 0 || ld < low + streams) throw std::invalid_argument("HC low split: invalid shape or pointer");
    const int count = n * ld;
    low_split_h_k<<<(int64_t(count) + 255) / 256, 256, 0, s>>>(y, ld, low, streams, lowh, inject, count, streams);
}
void hc_low_silu(float * x, int count, int c, cudaStream_t s) {
    if (!x || count <= 0 || c <= 0) throw std::invalid_argument("HC low-rank: invalid shape or pointer");
    low_k<<<(int64_t(count) + 255) / 256, 256, 0, s>>>(x, count, c);
}
void hc_mix(const float * norm, const float * logits, float * out, int h, int c, int n, cudaStream_t s) {
    shape(h, c, n);
    if (!norm || !logits || !out) throw std::invalid_argument("HC mix: null pointer");
    const int count = h * n;
    mix_k<<<(int64_t(count) + 255) / 256, 256, 0, s>>>(norm, logits, out, h, c, count);
}
void hc_combine(const float * residual, const float * block, const float * inject, float * out,
                 int h, int c, int n, cudaStream_t s) {
    shape(h, c, n);
    if (!residual || !block || !inject || !out) throw std::invalid_argument("HC combine: null pointer");
    const int count = h * c * n;
    combine_k<<<(int64_t(count) + 255) / 256, 256, 0, s>>>(residual, block, inject, out, h, c, count);
}
void ple_gate(const float * key, const float * query, float * gates, int h, int c, int n, cudaStream_t s) {
    shape(h, c, n);
    if (!key || !query || !gates) throw std::invalid_argument("PLE gate: null pointer");
    ple_gate_k<<<c * n, 256, 0, s>>>(key, query, gates, h);
}
void ple_broadcast(const float * value, const float * gates, float * out, int h, int c, int n, cudaStream_t s) {
    shape(h, c, n);
    if (!value || !gates || !out) throw std::invalid_argument("PLE broadcast: null pointer");
    const int count = h * c * n;
    ple_broadcast_k<<<(int64_t(count) + 255) / 256, 256, 0, s>>>(value, gates, out, h, c, count);
}
void ple_conv(const float * x, const float * history, const float * kernel, float * out, float * next,
               int channels, int n, int taps, int dilation, cudaStream_t s) {
    const int64_t hist64 = (int64_t(taps) - 1) * dilation;
    if (channels <= 0 || n <= 0 || taps < 2 || dilation <= 0 || hist64 > std::numeric_limits<int>::max() ||
        hist64 * channels > std::numeric_limits<int>::max() || int64_t(channels) * n > std::numeric_limits<int>::max() ||
        int64_t(channels) * taps > std::numeric_limits<int>::max() || hist64 + n > std::numeric_limits<int>::max() ||
        !x || !history || !kernel || !out || !next || next == history || next == x || next == kernel ||
        next == out || out == x || out == history || out == kernel)
        throw std::invalid_argument("PLE convolution: invalid shape, pointer or aliased history");
    const int hist = int(hist64);
    if (int64_t(channels) * (n + hist64) > std::numeric_limits<int>::max()) throw std::invalid_argument("convolution: too many rows for one launch");
    ple_conv_hist_k<<<(int64_t(channels) * (n + hist) + 255) / 256, 256, 0, s>>>(x, history, kernel, out, next, channels, n, taps, dilation, hist);
}
void ple_conv(const __half * x, const float * history, const float * kernel, float * out, float * next,
               int channels, int n, int taps, int dilation, cudaStream_t s) {
    const int64_t hist64 = (int64_t(taps) - 1) * dilation;
    if (channels <= 0 || n <= 0 || taps < 2 || dilation <= 0 || hist64 * channels > std::numeric_limits<int>::max() ||
        int64_t(channels) * n > std::numeric_limits<int>::max() || !x || !history || !kernel || !out || !next || next == history ||
        static_cast<const void *>(next) == x || next == kernel || next == out || static_cast<const void *>(out) == x || out == history || out == kernel)
        throw std::invalid_argument("convolution (fp16 input): invalid shape, pointer or aliased history");
    const int hist = int(hist64);
    if (int64_t(channels) * (n + hist64) > std::numeric_limits<int>::max()) throw std::invalid_argument("convolution: too many rows for one launch");
    ple_conv_hist_k<<<(int64_t(channels) * (n + hist) + 255) / 256, 256, 0, s>>>(x, history, kernel, out, next, channels, n, taps, dilation, hist);
}
void ple_apply(const float * hidden, const float * gated, const float * conv, float * out, int count, cudaStream_t s) {
    if (count <= 0 || !hidden || !gated || !conv || !out) throw std::invalid_argument("PLE apply: invalid shape or pointer");
    ple_apply_k<<<(int64_t(count) + 255) / 256, 256, 0, s>>>(hidden, gated, conv, out, count);
}
static int g_gdn_chunk_min = -1;
static int g_gdn_kh = 1;
static int g_gdn_vpw = 0;  // per-token kernel's value columns per warp (fn_gdn_set_vpw, tests); 0: by device  // key-head prefill kernel (fn_gdn_set_kh(0): the per-token kernel, tests)
void fn_gdn_set_chunk_min(int n) { g_gdn_chunk_min = n; }
// grow-only GDN prefill workspaces (sized by the largest chunk), visible to the server's memory ledger and released after
// a prompt (decode steps are small)
static struct { float * work = nullptr; size_t cap = 0; float * gram = nullptr; size_t gcap = 0; float * wbuf = nullptr; size_t wcap = 0; } g_gdn_ws;
// grows a GDN workspace; inside a CUDA graph capture (decode graphs: the first decode step after a prefill released the
// workspaces) the buffer is taken outside the graph and the old one freed after the capture
static bool gdn_ws_grow(float *& p, size_t & cap, size_t need, cudaStream_t s) {
    static std::vector<float *> later;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone; cudaStreamIsCapturing(s, &cs);
    const bool capturing = cs != cudaStreamCaptureStatusNone;
    if (!capturing) { for (float * q : later) cudaFree(q); later.clear(); }
    if (p) { if (capturing) later.push_back(p); else cudaFree(p); }
    p = nullptr; cap = 0;
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    if (capturing) cudaThreadExchangeStreamCaptureMode(&mode);
    const bool ok = cudaMalloc(&p, need * sizeof(float)) == cudaSuccess;
    if (capturing) cudaThreadExchangeStreamCaptureMode(&mode);
    if (ok) cap = need; else { cudaGetLastError(); p = nullptr; }
    return ok;
}
size_t fn_gdn_workspace_bytes() { return (g_gdn_ws.cap + g_gdn_ws.gcap + g_gdn_ws.wcap) * sizeof(float); }
void fn_gdn_release_workspaces() {
    cudaDeviceSynchronize();
    cudaFree(g_gdn_ws.work); cudaFree(g_gdn_ws.gram); cudaFree(g_gdn_ws.wbuf);
    g_gdn_ws.work = g_gdn_ws.gram = g_gdn_ws.wbuf = nullptr; g_gdn_ws.cap = g_gdn_ws.gcap = g_gdn_ws.wcap = 0;
}
void fn_gdn(const float * qkv, const float * alpha, const float * beta, const float * neg_a,
            const float * bias, const float * state, float * next, float * out,
            int kh, int vh, int dim, int n, float eps, cudaStream_t s) {
    if (kh <= 0 || vh <= 0 || vh % kh || dim < 32 || dim > 256 || dim % 32 || n <= 0 ||
        vh > 65535 || (int64_t(2) * kh + vh) * dim * n > std::numeric_limits<int>::max() ||
        int64_t(vh) * dim * dim > std::numeric_limits<int>::max() || !std::isfinite(eps) || eps <= 0.f ||
        !qkv || !alpha || !beta || !neg_a || !bias || !state || !next || !out ||
        next == qkv || next == alpha || next == beta || next == neg_a || next == bias || next == out ||
        out == qkv || out == alpha || out == beta || out == neg_a || out == bias || out == state)
        throw std::invalid_argument("Flash-Next GDN: invalid shape, pointer, epsilon or buffer alias");
    {
        float *& work = g_gdn_ws.work; size_t & cap = g_gdn_ws.cap;
        const size_t need = size_t(n) * 2 * kh * dim + size_t(n) * vh * 2;
        if (need > cap && !gdn_ws_grow(work, cap, need, s)) throw std::runtime_error("Flash-Next GDN: workspace allocation failed");
        float * qk = work, * gates = work + size_t(n) * 2 * kh * dim;
        fn_gdn_prep_gates_k<<<dim3(n, kh), 32, 0, s>>>(qkv, qk, alpha, beta, neg_a, bias, gates, kh, vh, dim, eps);
        // the key-head kernel (fn_gdn_kh_k) for prefills of 64+ tokens at the Flash-Next shape (dim 128,
        // 3 value heads per key head): one launch walks the sub-chunk with the state in registers
        if (g_gdn_kh > 0 && n >= 64 && dim == 128 && vh == 3 * kh) {
            fn_gdn_kh_k<3><<<unsigned(kh * (128 / gdnkh::CB)), dim3(gdnkh::CB, gdnkh::RG), 0, s>>>(qkv, qk, gates, state, next, out, kh, vh, n);
            return;
        }
        // from 64 tokens (tests may set another value; 0 = off) prefills use the chunked kernel (C 32, 32 value columns)
        if (g_gdn_chunk_min < 0) g_gdn_chunk_min = 64;  // WY chunked path beats the per-token kernel from 64 tokens
        const int chunk_min = g_gdn_chunk_min;
        if (chunk_min > 0 && n >= chunk_min && dim <= 128 && dim % 32 == 0) {
            constexpr int C = 32, VS = 32;
            const size_t smem = (size_t(VS) * (dim + 1) + 2 * size_t(C) * (dim + 1) + 2 * C * C + size_t(C) * VS + 4 * C) * sizeof(float);
            static bool attr = false;
            if (!attr) { cudaFuncSetAttribute(fn_gdn_chunk_k<C, VS>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)); attr = true; }
            const int chunks = (n + C - 1) / C;
            float *& gram = g_gdn_ws.gram; size_t & gcap = g_gdn_ws.gcap;
            const size_t gneed = size_t(kh) * chunks * 2 * C * C;
            if (gneed > gcap && !gdn_ws_grow(gram, gcap, gneed, s)) throw std::runtime_error("GDN chunk: gram allocation failed");
            constexpr bool wy = true;  // the WY form (739a8fb: 4K prefill 894.5 -> 958.6 tok/s, identical tokens)
            if (wy) {  // parallel per-chunk WY terms, then the sequential state pass
                float *& wbuf = g_gdn_ws.wbuf; size_t & wcap = g_gdn_ws.wcap;
                const size_t per = size_t(vh) * chunks;
                const size_t wneed = per * C * dim * 2 + per * C * C + per * C;
                if (wneed > wcap && !gdn_ws_grow(wbuf, wcap, wneed, s)) throw std::runtime_error("GDN WY: allocation failed");
                float * U = wbuf, * W = U + per * C * dim, * Mg = W + per * C * dim, * lg = Mg + per * C * C;
                const size_t wsm = (3 * size_t(C) * (dim + 1) + 2 * size_t(C) * (C + 1) + 3 * C) * sizeof(float);
                const size_t ssm = (size_t(VS) * (dim + 1) + 3 * size_t(C) * (dim + 1) + size_t(C) * (VS + 1) + size_t(C) * C + 2 * C) * sizeof(float);
                static bool wattr = false;
                if (!wattr) {
                    cudaFuncSetAttribute(fn_gdn_wy_k<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(wsm));
                    cudaFuncSetAttribute(fn_gdn_seq_k<C, VS>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(ssm));
                    wattr = true;
                }
                fn_gdn_wy_k<C><<<dim3(vh, chunks), 256, wsm, s>>>(qkv, qk, gates, U, W, Mg, lg, kh, vh, dim, n);
                // Omega's sequential pass (gdn_seq_fast.cuh) at dim 128; else fn_gdn_seq_k
                constexpr bool seq_fast = true;  // the fast sequential pass at dim 128
                if (seq_fast && dim == 128) fn_gdn_seq_fast(qk, U, W, Mg, lg, state, next, out, kh, vh, dim, n, chunks, s);
                else fn_gdn_seq_k<C, VS><<<dim3(vh, dim / VS), 256, ssm, s>>>(qk, U, W, Mg, lg, state, next, out, kh, vh, dim, n, chunks);
                return;
            }
            const size_t gsmem = 2 * size_t(C) * (dim + 1) * sizeof(float);
            fn_gdn_chunk_gram_k<C><<<dim3(kh, chunks), 256, gsmem, s>>>(qk, gram, kh, dim, n);
            fn_gdn_chunk_k<C, VS><<<dim3(vh, dim / VS), 256, smem, s>>>(qkv, qk, gates, gram, state, next, out, kh, vh, dim, n);
            return;
        }
        // value columns per warp (same per-column order: bit-identical): 8 on discrete cards; unified-memory GPUs (GB10)
        // stall on load latency with 192 blocks, so 2 (<= 4 tokens) / 4: GB10 4 tokens 79.5 -> 61.7 us, 8 tokens 117.8 -> 90.7
        static const bool unified = [] { int dev = 0, on = 0; cudaGetDevice(&dev); return cudaDeviceGetAttribute(&on, cudaDevAttrIntegrated, dev) == cudaSuccess && on; }();
        const int vpw = g_gdn_vpw ? g_gdn_vpw : !unified ? 8 : n <= 4 ? 2 : 4;
        auto go = [&](auto pc) {  // P = dim / 32 at compile time for dim 128 (as fn_gdn_multi)
            constexpr int P = decltype(pc)::value;
            if (vpw == 2) fn_gdn_main_k<2, P><<<dim3(vh, dim / 8), dim3(32, 4), 0, s>>>(qkv, qk, gates, state, next, out, kh, vh, dim, n);
            else if (vpw == 4) fn_gdn_main_k<4, P><<<dim3(vh, dim / 16), dim3(32, 4), 0, s>>>(qkv, qk, gates, state, next, out, kh, vh, dim, n);
            else if (vpw == 8) fn_gdn_main_k<8, P><<<dim3(vh, dim / 32), dim3(32, 4), 0, s>>>(qkv, qk, gates, state, next, out, kh, vh, dim, n);
            else fn_gdn_main_k<1, P><<<dim3(vh, dim / 4), dim3(32, 4), 0, s>>>(qkv, qk, gates, state, next, out, kh, vh, dim, n);
        };
        if (dim == 128) go(std::integral_constant<int, 4>{}); else go(std::integral_constant<int, 0>{});
    }
}
void fn_gdn_prep_gates(const float * qkv, const float * alpha, const float * beta, const float * neg_a, const float * bias, float * qk,
                       float * gates, int kh, int vh, int dim, int n, float eps, cudaStream_t s) {
    if (kh <= 0 || vh <= 0 || vh % kh || dim < 32 || dim > 256 || dim % 32 || n <= 0 || !qkv || !alpha || !beta || !neg_a || !bias || !qk || !gates)
        throw std::invalid_argument("Flash-Next GDN prep: invalid shape or pointer");
    fn_gdn_prep_gates_k<<<dim3(n, kh), 32, 0, s>>>(qkv, qk, alpha, beta, neg_a, bias, gates, kh, vh, dim, eps);
}
void fn_gdn_set_kh(int on) { g_gdn_kh = on; }
void fn_gdn_multi(const float * qkv, const float * alpha, const float * beta, const float * neg_a, const float * bias,
                  const GdnSeqs & seqs, float * out, int kh, int vh, int dim, float eps, cudaStream_t s) {
    int rows = 0, nmax = 0;
    for (int q = 0; q < seqs.count; ++q) {
        if (seqs.n[q] <= 0 || seqs.off[q] != rows || !seqs.state[q] || !seqs.next[q] || seqs.state[q] == seqs.next[q])
            throw std::invalid_argument("Flash-Next GDN (multi): sequences must be contiguous, non-empty, with distinct states");
        rows += seqs.n[q]; nmax = std::max(nmax, seqs.n[q]);
    }
    if (seqs.count <= 0 || seqs.count > GdnSeqs::kMax || kh <= 0 || vh <= 0 || vh % kh || dim < 32 || dim > 256 || dim % 32 ||
        vh > 65535 || (int64_t(2) * kh + vh) * dim * rows > std::numeric_limits<int>::max() || !std::isfinite(eps) || eps <= 0.f ||
        !qkv || !alpha || !beta || !neg_a || !bias || !out)
        throw std::invalid_argument("Flash-Next GDN (multi): invalid shape, pointer or epsilon");
    float *& work = g_gdn_ws.work; size_t & cap = g_gdn_ws.cap;
    const size_t need = size_t(rows) * 2 * kh * dim + size_t(rows) * vh * 2;
    if (need > cap && !gdn_ws_grow(work, cap, need, s)) throw std::runtime_error("Flash-Next GDN: workspace allocation failed");
    float * qk = work, * gates = work + size_t(rows) * 2 * kh * dim;
    // the row-wise prep and gates once for all rows (per row the same math as per sequence)
    fn_gdn_prep_gates_k<<<dim3(rows, kh), 32, 0, s>>>(qkv, qk, alpha, beta, neg_a, bias, gates, kh, vh, dim, eps);
    static const bool unified = [] { int dev = 0, on = 0; cudaGetDevice(&dev); return cudaDeviceGetAttribute(&on, cudaDevAttrIntegrated, dev) == cudaSuccess && on; }();
    const int vpw = g_gdn_vpw ? g_gdn_vpw : !unified ? 8 : nmax <= 4 ? 2 : 4;
    const unsigned z = unsigned(seqs.count);
    auto go = [&](auto pc) {  // P = dim / 32 at compile time for Flash-Next's dim 128 (same ops, fewer guarded steps)
        constexpr int P = decltype(pc)::value;
        if (vpw == 1) fn_gdn_main_multi_k<1, P><<<dim3(vh, dim / 4, z), dim3(32, 4), 0, s>>>(qkv, qk, gates, seqs, out, kh, vh, dim);
        else if (vpw == 2) fn_gdn_main_multi_k<2, P><<<dim3(vh, dim / 8, z), dim3(32, 4), 0, s>>>(qkv, qk, gates, seqs, out, kh, vh, dim);
        else if (vpw == 4) fn_gdn_main_multi_k<4, P><<<dim3(vh, dim / 16, z), dim3(32, 4), 0, s>>>(qkv, qk, gates, seqs, out, kh, vh, dim);
        else fn_gdn_main_multi_k<8, P><<<dim3(vh, dim / 32, z), dim3(32, 4), 0, s>>>(qkv, qk, gates, seqs, out, kh, vh, dim);
    };
    if (dim == 128) go(std::integral_constant<int, 4>{}); else go(std::integral_constant<int, 0>{});
}
void fn_gdn_set_vpw(int v) { g_gdn_vpw = v == 1 || v == 2 || v == 4 || v == 8 ? v : 0; }
__global__ void h_to_f32_k(const __half * x, float * y, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; if (i < n) y[i] = __half2float(x[i]);
}
void h_to_f32(const __half * x, float * y, int64_t n, cudaStream_t s) {
    if (n > 0) h_to_f32_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(x, y, n);
}
void fn_gated_rms(const float * x, const float * gate, const float * weight, float * out,
                  int heads, int dim, int n, float eps, cudaStream_t s, __half * out_h) {
    if (heads <= 0 || dim <= 0 || n <= 0 || int64_t(heads) * dim > std::numeric_limits<int>::max() / n ||
        !std::isfinite(eps) || eps <= 0.f || !x || !gate || !weight || !out || out == weight)
        throw std::invalid_argument("Flash-Next gated RMS: invalid shape, pointer or epsilon");
    if (n >= 64 && out_h) throw std::invalid_argument("Flash-Next gated RMS: the FP16 image is for decode blocks (< 64 rows)");
    if (n >= 64) { fn_gated_rms8_k<<<(heads * n + 7) / 8, 256, 0, s>>>(x, gate, weight, out, heads * n, dim, eps); return; }
    fn_gated_rms_k<<<heads * n, 32, 0, s>>>(x, gate, weight, out, dim, eps, out_h);
}
static bool g_rope_positions = true;
void fn_set_rope_positions(bool on) { g_rope_positions = on; }
// decode / verify blocks read their cosine / sine here instead of an FP64 pow / cos / sin per element (14-18 us per call on
// GB10, FP64 at 1/64 rate; 36 calls per Flash-Next decode step); 8 bytes x rotary / 2 per position (128K positions: 32 MB
// at rotary 64), grown to at least twice its size when a position outside a capture passes its end
const float2 * fn_rope_positions(int64_t last, int rot, float theta, cudaStream_t s) {
    if (!g_rope_positions || last < 0 || rot < 2 || rot % 2 || !std::isfinite(theta) || theta <= 0.f) return nullptr;
    struct Table { float2 * p = nullptr; int64_t positions = 0; };
    static std::mutex mu; static std::map<std::tuple<int, int, float>, Table> tables;
    int dev = 0; if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return nullptr; }
    const std::lock_guard<std::mutex> lock(mu);
    Table & t = tables[{dev, rot, theta}];
    if (last < t.positions) return t.p;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) { cudaGetLastError(); return nullptr; }
    const int half = rot / 2;
    constexpr int64_t kStep = 8192;
    const int64_t want = (std::max(last + 1, 2 * t.positions) + kStep - 1) / kStep * kStep;
    if (want * half > std::numeric_limits<int>::max()) return nullptr;
    float2 * p = nullptr;
    if (cudaMalloc(&p, size_t(want) * half * sizeof(float2)) != cudaSuccess) { cudaGetLastError(); return nullptr; }
    fn_rope_table_k<<<unsigned((want * half + 255) / 256), 256, 0, s>>>(p, int(want), 0, rot, theta);
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("RoPE position table: launch failed");
    if (t.p) { cudaDeviceSynchronize(); cudaFree(t.p); }
    t.p = p; t.positions = want;
    return p;
}
void fn_norm_rope(const float * x, const float * weight, float * out, int heads, int dim,
                  int n, int pos, int rot, float theta, float eps, bool interleaved, cudaStream_t s) {
    if (heads <= 0 || dim <= 0 || n <= 0 || int64_t(heads) * dim > std::numeric_limits<int>::max() / n ||
        pos < 0 || int64_t(pos) + n > std::numeric_limits<int>::max() || rot < 2 || rot > dim || rot % 2 ||
        !std::isfinite(theta) || theta <= 0.f || !std::isfinite(eps) || eps <= 0.f || !x || !weight || !out || out == x || out == weight)
        throw std::invalid_argument("Flash-Next norm/RoPE: invalid shape, position, pointer or epsilon");
    if (n >= 64) {  // prefill blocks: the angle table once per token
        const int half = rot / 2; float2 * tab = nullptr;
        if (cudaMallocAsync(reinterpret_cast<void **>(&tab), size_t(n) * half * sizeof(float2), s) == cudaSuccess) {
            fn_rope_table_k<<<(n * half + 255) / 256, 256, 0, s>>>(tab, n, pos, rot, theta);
            const int rows = heads * n;
            fn_norm_rope_tab_k<<<(rows + 7) / 8, 256, 0, s>>>(x, weight, out, tab, rows, heads, dim, rot, eps, interleaved ? 2 : 1);
            cudaFreeAsync(tab, s);
            return;
        }
        cudaGetLastError();
    } else if (const float2 * tab = fn_rope_positions(int64_t(pos) + n - 1, rot, theta, s)) {
        const int rows = heads * n;
        fn_norm_rope_tab_k<<<(rows + 7) / 8, 256, 0, s>>>(x, weight, out, tab + size_t(pos) * (rot / 2), rows, heads, dim, rot, eps, interleaved ? 2 : 1);
        return;
    }
    fn_norm_rope_k<<<heads * n, 32, 0, s>>>(x, weight, out, heads, dim, pos, rot, theta, eps, interleaved ? 2 : 1);
}
size_t fn_dense_attention_workspace(int heads, int dim, int n, int pos) {
    if (heads <= 0 || dim <= 0 || n <= 0 || pos < 0 || dim % 32 || dim > 256) return 0;
    const int chunk = 128, max_splits = (pos + n + chunk - 1) / chunk;
    const size_t per_query = size_t(heads) * max_splits * (dim + 2);
    return std::max<size_t>(1, std::min<size_t>(size_t(n), (size_t(64) << 20) / (per_query * sizeof(float)))) * per_query;
}
void fn_dense_attention(const float * q, const __nv_bfloat16 * k, const __nv_bfloat16 * v, float * out,
                        int heads, int kvheads, int dim, int n, int pos, cudaStream_t s, float * workspace) {
    if (heads <= 0 || heads > 65535 || kvheads <= 0 || heads % kvheads || dim <= 0 || dim > 256 || n <= 0 ||
        pos < 0 || int64_t(pos) + n > (1 << 20) || !q || !k || !v || !out || out == q)
        throw std::invalid_argument("Flash-Next dense attention: invalid shape or context exceeds QSA budget");
    if (dim % 32 == 0 && dim <= 256) {
        const int chunk = 128, max_splits = (pos + n + chunk - 1) / chunk;
        // queries in blocks so the split workspace stays <= 64 MB (each block is the same causal call at pos + b)
        const size_t per_query = size_t(heads) * max_splits * (dim + 2) * sizeof(float);
        const int block = int(std::max<size_t>(1, std::min<size_t>(size_t(n), (size_t(64) << 20) / per_query)));
        float * part = workspace;
        if (!part && cudaMallocAsync(reinterpret_cast<void **>(&part), size_t(block) * per_query, s) != cudaSuccess)
            throw std::runtime_error("Flash-Next attention: workspace allocation failed");
        for (int b = 0; b < n; b += block) {
            const int nb = std::min(block, n - b), splits = (pos + b + nb + chunk - 1) / chunk;
            const float * qb = q + int64_t(b) * heads * dim; float * ob = out + int64_t(b) * heads * dim;
            fn_attention_split_k<<<dim3(heads, nb, splits), 256, (chunk + 8 * dim) * sizeof(float), s>>>(qb, k, v, part, heads, kvheads, dim, pos + b, chunk, splits);
            fn_attention_merge_k<<<dim3(heads, nb), 128, 0, s>>>(part, ob, heads, dim, splits);
        }
        if (!workspace) cudaFreeAsync(part, s);
        return;
    }
    fn_attention_k<<<dim3(heads, n), 128, (pos + n) * sizeof(float), s>>>(q, k, v, out, heads, kvheads, dim, pos);
}
static int attn_seqs_rows(const AttnSeqs & seqs, bool need_kv) {
    int rows = 0;
    if (seqs.count <= 0 || seqs.count > AttnSeqs::kMax) throw std::invalid_argument("Flash-Next attention (multi): 1..32 sequences");
    for (int q = 0; q < seqs.count; ++q) {
        if (seqs.off[q] != rows || seqs.n[q] <= 0 || seqs.pos[q] < 0 || int64_t(seqs.pos[q]) + seqs.n[q] > (1 << 20) ||
            (need_kv && (!seqs.k[q] || !seqs.v[q])))
            throw std::invalid_argument("Flash-Next attention (multi): sequences must be contiguous, non-empty, with K/V");
        rows += seqs.n[q];
    }
    return rows;
}
static int attn_seqs_splits(const AttnSeqs & seqs) {
    int splits = 1;
    for (int q = 0; q < seqs.count; ++q) splits = std::max(splits, (seqs.pos[q] + seqs.n[q] + 127) / 128);
    return splits;
}
void fn_rope_table_multi(float2 * table, const AttnSeqs & seqs, int rot, float theta, cudaStream_t s) {
    const int n = attn_seqs_rows(seqs, false);
    if (rot < 2 || rot % 2 || !std::isfinite(theta) || theta <= 0.f || !table) throw std::invalid_argument("Flash-Next RoPE table (multi): invalid rotary or pointer");
    fn_rope_table_multi_k<<<(n * (rot / 2) + 255) / 256, 256, 0, s>>>(table, seqs, n, rot, theta);
}
void fn_norm_rope_table(const float * x, const float * weight, float * out, const float2 * table, int heads, int dim, int n,
                        int rot, float eps, bool interleaved, cudaStream_t s) {
    if (heads <= 0 || dim <= 0 || n <= 0 || int64_t(heads) * dim > std::numeric_limits<int>::max() / n || rot < 2 || rot > dim || rot % 2 ||
        !std::isfinite(eps) || eps <= 0.f || !x || !weight || !out || !table || out == x || out == weight)
        throw std::invalid_argument("Flash-Next norm/RoPE (table): invalid shape, pointer or epsilon");
    const int rows = heads * n;
    fn_norm_rope_tab_k<<<(rows + 7) / 8, 256, 0, s>>>(x, weight, out, table, rows, heads, dim, rot, eps, interleaved ? 2 : 1);
}
size_t fn_dense_attention_multi_workspace(int heads, int dim, const AttnSeqs & seqs) {
    return size_t(attn_seqs_rows(seqs, false)) * heads * attn_seqs_splits(seqs) * (dim + 2);
}
void fn_dense_attention_multi(const float * q, const AttnSeqs & seqs, float * out, int heads, int kvheads, int dim, float * workspace, cudaStream_t s) {
    const int n = attn_seqs_rows(seqs, true);
    if (heads <= 0 || heads > 65535 || kvheads <= 0 || heads % kvheads || dim <= 0 || dim > 256 || dim % 32 || n > 65535 ||
        !q || !out || !workspace || out == q)
        throw std::invalid_argument("Flash-Next dense attention (multi): invalid shape or pointer");
    const int chunk = 128, splits = attn_seqs_splits(seqs);
    fn_attention_split_multi_k<<<dim3(heads, n, splits), 256, (chunk + 8 * dim) * sizeof(float), s>>>(q, seqs, workspace, heads, kvheads, dim, chunk, splits);
    fn_attention_merge_k<<<dim3(heads, n), 128, 0, s>>>(workspace, out, heads, dim, splits);
}
void fn_attention_gate_h(const float * in, const float * qg, __half * out, int heads, int dim, int n, cudaStream_t s) {
    if (heads <= 0 || dim <= 0 || n <= 0 || int64_t(heads) * dim > std::numeric_limits<int>::max() / n || !in || !qg || !out)
        throw std::invalid_argument("Flash-Next attention gate (fp16): invalid shape or pointer");
    const int count = heads * dim * n;
    fn_attention_gate_h_k<<<(int64_t(count) + 255) / 256, 256, 0, s>>>(in, qg, out, dim, count);
}
void fn_gated_rms_h(const float * x, const float * gate, const float * weight, __half * out, int heads, int dim, int n, float eps, cudaStream_t s) {
    if (heads <= 0 || dim <= 0 || n <= 0 || int64_t(heads) * dim > std::numeric_limits<int>::max() / n ||
        !std::isfinite(eps) || eps <= 0.f || !x || !gate || !weight || !out)
        throw std::invalid_argument("Flash-Next gated RMS (fp16): invalid shape, pointer or epsilon");
    fn_gated_rms8_h_k<<<(heads * n + 7) / 8, 256, 0, s>>>(x, gate, weight, out, heads * n, dim, eps);
}
void fn_gated_rms_h(const float * x, const __half * gate, const float * weight, __half * out, int heads, int dim, int n, float eps, cudaStream_t s) {
    if (heads <= 0 || dim <= 0 || n <= 0 || int64_t(heads) * dim > std::numeric_limits<int>::max() / n ||
        !std::isfinite(eps) || eps <= 0.f || !x || !gate || !weight || !out)
        throw std::invalid_argument("Flash-Next gated RMS (fp16 gate): invalid shape, pointer or epsilon");
    fn_gated_rms8_h_k<<<(heads * n + 7) / 8, 256, 0, s>>>(x, gate, weight, out, heads * n, dim, eps);
}
void fn_attention_gate(float * out, const float * qg, int heads, int dim, int n, cudaStream_t s, __half * out_h) {
    if (heads <= 0 || dim <= 0 || n <= 0 || int64_t(heads) * dim > std::numeric_limits<int>::max() / n || !out || !qg || out == qg)
        throw std::invalid_argument("Flash-Next attention gate: invalid shape or pointer");
    const int count = heads * dim * n;
    fn_attention_gate_k<<<(int64_t(count) + 255) / 256, 256, 0, s>>>(out, qg, dim, count, out_h);
}
void fn_swiglu_bf16_h(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __half * o, int64_t n, cudaStream_t s) {
    if (n <= 0 || !g || !u || !o) throw std::invalid_argument("Flash-Next swiglu: invalid shape or pointer");
    fn_swiglu_bf16_h_k<<<(n + 255) / 256, 256, 0, s>>>(g, u, o, n);
}
void fn_swiglu_bf16_h_groups(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __half * o, const int * counts, const int * groups,
                             int slots, int capacity, int ff, cudaStream_t s) {
    if (slots <= 0 || slots > 65535 || capacity <= 0 || ff <= 0 || !g || !u || !o || !counts || !groups)
        throw std::invalid_argument("Flash-Next grouped swiglu: invalid shape or pointer");
    fn_swiglu_bf16_h_groups_k<<<dim3(unsigned(std::min(capacity, 64)), unsigned(slots)), 256, 0, s>>>(g, u, o, counts, groups, capacity, ff);
}
void fn_swiglu_f32(const float * g, const float * u, float * o, int64_t n, cudaStream_t s, __half * o_h) {
    if (n <= 0 || !g || !u || !o) throw std::invalid_argument("Flash-Next swiglu: invalid shape or pointer");
    fn_swiglu_f32_k<<<(n + 255) / 256, 256, 0, s>>>(g, u, o, n, o_h);
}
template<class R> static void moe_hc_combine_run(const __nv_bfloat16 * r, const float * w, const float * sh, const float * sw, const float * inject, R * wide,
                                                 int h, int k, int c, int n, cudaStream_t s, const float * ar, const float * coef) {
    if (h <= 0 || k <= 0 || c <= 0 || n <= 0 || !r || !w || !sh || !sw || !inject || !wide) throw std::invalid_argument("Flash-Next moe + hc combine: invalid shape or pointer");
    fn_moe_hc_combine_k<<<(int64_t(n) * h + 255) / 256, 256, 0, s>>>(r, w, sh, sw, inject, wide, h, k, c, n, ar, coef);
}
void fn_moe_hc_combine(const __nv_bfloat16 * r, const float * w, const float * sh, const float * sw, const float * inject, float * wide,
                       int h, int k, int c, int n, cudaStream_t s, const float * ar, const float * coef) { moe_hc_combine_run(r, w, sh, sw, inject, wide, h, k, c, n, s, ar, coef); }
void fn_moe_hc_combine(const __nv_bfloat16 * r, const float * w, const float * sh, const float * sw, const float * inject, __nv_bfloat16 * wide,
                       int h, int k, int c, int n, cudaStream_t s, const float * ar, const float * coef) { moe_hc_combine_run(r, w, sh, sw, inject, wide, h, k, c, n, s, ar, coef); }
// Directional ablation (--ablate): one block of 256 threads per row, x -= weight * sum_k (x . d_k) d_k over ndirs
// (1..4) orthonormal directions [ndirs][h]; the dots reduce in a fixed order (deterministic)
template<class R> __global__ void fn_ablate_rows_k(R * x, const float * dir, float weight, int h, int ndirs) {
    R * row = x + int64_t(blockIdx.x) * h;
    float sum[4] = {0.f, 0.f, 0.f, 0.f};
    for (int j = threadIdx.x; j < h; j += blockDim.x) {
        const float v = rdf(row[j]);
        for (int k = 0; k < ndirs; ++k) sum[k] += v * dir[int64_t(k) * h + j];
    }
    __shared__ float part[4][256];
    __shared__ float coef[4];
    for (int k = 0; k < ndirs; ++k) part[k][threadIdx.x] = sum[k];
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) for (int k = 0; k < ndirs; ++k) part[k][threadIdx.x] += part[k][threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x < ndirs) coef[threadIdx.x] = weight * part[threadIdx.x][0];
    __syncthreads();
    for (int j = threadIdx.x; j < h; j += blockDim.x) {
        float v = rdf(row[j]);
        for (int k = 0; k < ndirs; ++k) v = __fsub_rn(v, __fmul_rn(coef[k], dir[int64_t(k) * h + j]));
        row[j] = wr<R>(v);
    }
}
void fn_ablate_rows(float * x, const float * dir, float weight, int h, int n, cudaStream_t s, int ndirs) {
    if (h <= 0 || n <= 0 || ndirs <= 0 || ndirs > 4 || !x || !dir) throw std::invalid_argument("Flash-Next ablation: invalid shape or pointer");
    fn_ablate_rows_k<<<n, 256, 0, s>>>(x, dir, weight, h, ndirs);
}
void fn_ablate_rows(__nv_bfloat16 * x, const float * dir, float weight, int h, int n, cudaStream_t s, int ndirs) {
    if (h <= 0 || n <= 0 || ndirs <= 0 || ndirs > 4 || !x || !dir) throw std::invalid_argument("Flash-Next ablation: invalid shape or pointer");
    fn_ablate_rows_k<<<n, 256, 0, s>>>(x, dir, weight, h, ndirs);
}
// coef[t] = weight * (fo[t] . dir) with fo[t] the FFN output fn_moe_hc_combine_k forms (same per-column arithmetic)
__global__ void fn_ablate_moe_coef_k(const __nv_bfloat16 * r, const float * w, const float * sh, const float * sw, const float * dir,
                                     float weight, float * coef, int h, int k) {
    const int t = blockIdx.x;
    float sum = 0.f;
    for (int j = threadIdx.x; j < h; j += blockDim.x) {
        float v = 0.f;
        for (int e = 0; e < k; ++e) v += w[t * k + e] * __bfloat162float(r[(int64_t(t) * k + e) * h + j]);
        sum += (v + sw[t] * sh[int64_t(t) * h + j]) * dir[j];
    }
    __shared__ float part[256];
    part[threadIdx.x] = sum; __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) { if (threadIdx.x < o) part[threadIdx.x] += part[threadIdx.x + o]; __syncthreads(); }
    if (threadIdx.x == 0) coef[t] = weight * part[0];
}
void fn_ablate_moe_coef(const __nv_bfloat16 * r, const float * w, const float * sh, const float * sw, const float * dir, float weight,
                        float * coef, int h, int k, int n, cudaStream_t s) {
    if (h <= 0 || k <= 0 || n <= 0 || !r || !w || !sh || !sw || !dir || !coef) throw std::invalid_argument("Flash-Next ablation coef: invalid shape or pointer");
    fn_ablate_moe_coef_k<<<n, 256, 0, s>>>(r, w, sh, sw, dir, weight, coef, h, k);
}
void fn_moe_combine(const __nv_bfloat16 * r, const float * w, const float * sh, const float * sw, float * o, int h, int k, int n, cudaStream_t s) {
    if (h <= 0 || k <= 0 || n <= 0 || !r || !w || !sh || !sw || !o) throw std::invalid_argument("Flash-Next moe combine: invalid shape or pointer");
    fn_moe_combine_k<<<(int64_t(n) * h + 255) / 256, 256, 0, s>>>(r, w, sh, sw, o, h, k, n);
}
void fn_gemv_bf16(const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols, cudaStream_t s) {
    if (rows <= 0 || cols <= 0 || cols % 8 || !w || !x || !y) throw std::invalid_argument("Flash-Next bf16 gemv: invalid shape or pointer");
    const int warps = 8, blocks = (rows + warps - 1) / warps;
    fn_gemv_bf16_k<<<blocks, warps * 32, 0, s>>>(w, x, y, rows, cols);  // column splits measured slower at n=1 (launch cost)
}
// Several row-blocks of bf16 weights against the same few-token input in one launch (router + shared gate of this and
// the next layer). Each row is computed exactly as fn_gemv_bf16_few_k (same threads, same order); outputs go to
// y[s] + t * ld[s] + row.
// The segment of a block and its pointers without indexing the parameter struct by a register: g.w[seg] with a computed
// seg made every thread copy the whole GemvSegs to local memory (the segmented launches ran ~2x slower than
// fn_gemv_bf16_tiles_k on the same rows). R rows per block: a segment owns ceil(rows / R) consecutive blocks.
struct SegPick { const __nv_bfloat16 * w; float * y; int64_t ld; int rows, base_block; };
template<int R> __device__ __forceinline__ SegPick seg_pick(const GemvSegs & g) {
    SegPick p{g.w[0], g.y[0], g.ld[0], g.start[1] - g.start[0], 0};
    int base = (g.start[1] - g.start[0] + R - 1) / R;
#pragma unroll
    for (int s = 1; s < kGemvSegs; ++s) {
        if (s < g.n && int(blockIdx.x) >= base) {
            p = SegPick{g.w[s], g.y[s], g.ld[s], g.start[s + 1] - g.start[s], base};
            base += (g.start[s + 1] - g.start[s] + R - 1) / R;
        }
    }
    return p;
}
template<int T> __global__ void fn_gemv_bf16_seg_k(GemvSegs g, const float * x, int cols) {
    const SegPick sp = seg_pick<1>(g);
    const int row = int(blockIdx.x) - sp.base_block, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const uint4 * wr = reinterpret_cast<const uint4 *>(sp.w + int64_t(row) * cols);
    float sum[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.f;
    for (int v = threadIdx.x; v < cols / 8; v += blockDim.x) {
        const uint4 packed = wr[v];
        const __nv_bfloat16 * wv = reinterpret_cast<const __nv_bfloat16 *>(&packed);
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 xa = reinterpret_cast<const float4 *>(x + int64_t(t) * cols)[2 * v], xb = reinterpret_cast<const float4 *>(x + int64_t(t) * cols)[2 * v + 1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum[t] += __bfloat162float(wv[k]) * __bfloat162float(__float2bfloat16_rn(xs[k]));
        }
    }
    __shared__ float part[T][8];
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        for (int d = 16; d; d >>= 1) sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], d);
        if (!lane) part[t][warp] = sum[t];
    }
    __syncthreads();
    if (threadIdx.x < T) {
        float r = 0.f;
        for (int k = 0; k < int(blockDim.x / 32); ++k) r += part[threadIdx.x][k];
        sp.y[int64_t(threadIdx.x) * sp.ld + row] = r;
    }
}
// R rows of one segment per block (fn_gemv_bf16_seg_k with the tiles kernel's idea): x is read once per R rows instead of
// once per row. A segment owns ceil(rows / R) consecutive blocks, its block range starting at the prefix sum over the
// earlier segments; rows past the segment's end are clamped and never written. Each (row, token) sum keeps seg_k's order
// (same threads, same columns per thread, same reductions), so the output is bit-identical.
template<int R, int T> __global__ void fn_gemv_bf16_seg_rows_k(GemvSegs g, const float * x, int cols) {
    const SegPick sp = seg_pick<R>(g);
    const int rows = sp.rows, row0 = (int(blockIdx.x) - sp.base_block) * R;
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    float sum[R][T];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < T; ++t) sum[r][t] = 0.f;
#pragma unroll 4  // several columns' weight loads in flight (one accumulation order per sum, as before)
    for (int v = threadIdx.x; v < cols / 8; v += blockDim.x) {
        float xs[T][8];
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 xa = reinterpret_cast<const float4 *>(x + int64_t(t) * cols)[2 * v], xb = reinterpret_cast<const float4 *>(x + int64_t(t) * cols)[2 * v + 1];
            xs[t][0] = xa.x; xs[t][1] = xa.y; xs[t][2] = xa.z; xs[t][3] = xa.w; xs[t][4] = xb.x; xs[t][5] = xb.y; xs[t][6] = xb.z; xs[t][7] = xb.w;
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint4 packed = reinterpret_cast<const uint4 *>(sp.w + int64_t(min(row0 + r, rows - 1)) * cols)[v];
            const __nv_bfloat16 * wv = reinterpret_cast<const __nv_bfloat16 *>(&packed);
            #pragma unroll
            for (int t = 0; t < T; ++t)
                #pragma unroll
                for (int k = 0; k < 8; ++k) sum[r][t] += __bfloat162float(wv[k]) * __bfloat162float(__float2bfloat16_rn(xs[t][k]));
        }
    }
    __shared__ float part[R * T][8];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            float s = sum[r][t];
            for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
            if (!lane) part[r * T + t][warp] = s;
        }
    __syncthreads();
    for (int i = threadIdx.x; i < R * T; i += blockDim.x) {
        const int r = i / T, t = i % T;
        if (row0 + r >= rows) continue;
        float s = 0.f;
        for (int k = 0; k < int(blockDim.x / 32); ++k) s += part[i][k];
        sp.y[int64_t(t) * sp.ld + row0 + r] = s;
    }
}
// up to 8 tokens per launch: a verify block (5 drafts + 1) reads each weight row once (with chunks of 4 it read it twice);
// each token's sum keeps its order, so the output does not depend on how the tokens are grouped
template <template <int> class K, class... A> static void bf16_by_tokens(int k, A... a) {
    switch (k) {
    case 1: K<1>::go(a...); break; case 2: K<2>::go(a...); break; case 3: K<3>::go(a...); break; case 4: K<4>::go(a...); break;
    case 5: K<5>::go(a...); break; case 6: K<6>::go(a...); break; case 7: K<7>::go(a...); break; default: K<8>::go(a...); break;
    }
}
template <int T> struct FewL { static void go(unsigned g, int thr, cudaStream_t s, const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols, int64_t ldy) {
    fn_gemv_bf16_few_k<T><<<g, thr, 0, s>>>(w, x, y, rows, cols, ldy); } };
template <int T> struct ShortL { static void go(unsigned g, int thr, cudaStream_t s, const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols, int64_t) {
    fn_gemv_bf16_short_k<T><<<g, thr, 0, s>>>(w, x, y, rows, cols); } };
template <int T> struct MultiL { static void go(unsigned g, int thr, cudaStream_t s, const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols, int64_t) {
    fn_gemv_bf16_multi_k<T><<<g, thr, 0, s>>>(w, x, y, rows, cols); } };
// fn_gemv_bf16_tokens' block-per-row path with R rows per block: fn_gemv_bf16_tiles_k (bit-identical to few_k) with one
// token tile of k tokens.
template <int R> static void few_rows_by_tokens(int k, int rows, int thr, cudaStream_t s, const __nv_bfloat16 * w, const float * x,
                                                float * y, int cols, int64_t ldy) {
    const unsigned g = unsigned((rows + R - 1) / R);
    switch (k) {
    case 1: fn_gemv_bf16_tiles_k<R, 1><<<g, thr, 0, s>>>(w, x, y, rows, cols, 1, ldy); break; case 2: fn_gemv_bf16_tiles_k<R, 2><<<g, thr, 0, s>>>(w, x, y, rows, cols, 2, ldy); break;
    case 3: fn_gemv_bf16_tiles_k<R, 3><<<g, thr, 0, s>>>(w, x, y, rows, cols, 3, ldy); break; case 4: fn_gemv_bf16_tiles_k<R, 4><<<g, thr, 0, s>>>(w, x, y, rows, cols, 4, ldy); break;
    case 5: fn_gemv_bf16_tiles_k<R, 5><<<g, thr, 0, s>>>(w, x, y, rows, cols, 5, ldy); break; case 6: fn_gemv_bf16_tiles_k<R, 6><<<g, thr, 0, s>>>(w, x, y, rows, cols, 6, ldy); break;
    case 7: fn_gemv_bf16_tiles_k<R, 7><<<g, thr, 0, s>>>(w, x, y, rows, cols, 7, ldy); break; default: fn_gemv_bf16_tiles_k<R, 8><<<g, thr, 0, s>>>(w, x, y, rows, cols, 8, ldy); break;
    }
}
template <int R> static void seg_rows_by_tokens(int tokens, int blocks, int thr, cudaStream_t s, const GemvSegs & g, const float * x, int cols) {
    switch (tokens) {
    case 1: fn_gemv_bf16_seg_rows_k<R, 1><<<blocks, thr, 0, s>>>(g, x, cols); break; case 2: fn_gemv_bf16_seg_rows_k<R, 2><<<blocks, thr, 0, s>>>(g, x, cols); break;
    case 3: fn_gemv_bf16_seg_rows_k<R, 3><<<blocks, thr, 0, s>>>(g, x, cols); break; case 4: fn_gemv_bf16_seg_rows_k<R, 4><<<blocks, thr, 0, s>>>(g, x, cols); break;
    case 5: fn_gemv_bf16_seg_rows_k<R, 5><<<blocks, thr, 0, s>>>(g, x, cols); break; case 6: fn_gemv_bf16_seg_rows_k<R, 6><<<blocks, thr, 0, s>>>(g, x, cols); break;
    case 7: fn_gemv_bf16_seg_rows_k<R, 7><<<blocks, thr, 0, s>>>(g, x, cols); break; default: fn_gemv_bf16_seg_rows_k<R, 8><<<blocks, thr, 0, s>>>(g, x, cols); break;
    }
}
// the R a block-per-row launch takes: R rows per block read x once per R rows, so the grid shrinks R-fold; the GPU still
// needs blocks in flight, and T tokens per launch give every thread T times the work, so the floor drops from 128 blocks
// (1-2 tokens) to 24 (a full verify block). Measured on the 3090 step shapes (PROGRESS_GEMV.md): 320 x 10240 wants R=2
// at T=1-2 and R=8 from T=4 on (1.24 vs 1.51 ms/step), the 1026-row router R=8 at every T, 48-128 row blocks R=2-4.
static int gemv_rows_per_block(int blocks_at_one_row, int tokens, int pin) {
    if (pin > 0) return pin;  // the perf test's A/B: 1 = the old one row per block
    const int need = tokens <= 2 ? 128 : 24;
    int r = 8;
    while (r > 1 && (blocks_at_one_row + r - 1) / r < need) r /= 2;
    return r;
}
static int gemv_seg_blocks(const GemvSegs & g, int r) { int b = 0; for (int s = 0; s < g.n; ++s) b += (g.start[s + 1] - g.start[s] + r - 1) / r; return b; }
// the block-per-row launch of one row-block: R rows per block (x read once per R rows) when the grid stays wide enough,
// few_k otherwise; both give the same bits.
static void bf16_few_launch(int k, int rows, int cols, int thr, cudaStream_t s, const __nv_bfloat16 * w, const float * x, float * y, int64_t ldy, int pin) {
    switch (gemv_rows_per_block(rows, k, pin)) {
    case 2: few_rows_by_tokens<2>(k, rows, thr, s, w, x, y, cols, ldy); return;
    case 4: few_rows_by_tokens<4>(k, rows, thr, s, w, x, y, cols, ldy); return;
    case 8: few_rows_by_tokens<8>(k, rows, thr, s, w, x, y, cols, ldy); return;
    case 16: few_rows_by_tokens<16>(k, rows, thr, s, w, x, y, cols, ldy); return;
    default: bf16_by_tokens<FewL>(k, unsigned(rows), thr, s, w, x, y, rows, cols, ldy); return;
    }
}
// more than 8 tokens (several sequences' verify rows): one launch, token tile fastest, instead of one launch per 8
// tokens that re-read every weight row from DRAM; same (row, token) sums. false: the caller keeps its per-8 loop.
static bool bf16_tiles_one_launch(bool few, bool shrt, int tokens, int rows, int cols, int thr, cudaStream_t s, const __nv_bfloat16 * w,
                                  const float * x, float * y, int64_t ldy, int pin) {
    if (tokens <= 8) return false;
    constexpr int T = 8;
    const unsigned tiles = unsigned((tokens + T - 1) / T);
    if (few) {
        // the token tiles add blocks, so a block can take more rows (x, fp32, is re-read once per row block): the
        // largest R that still leaves 24 blocks in flight; R does not change the bits
        int r = pin > 0 ? pin : 16;
        while (pin <= 0 && r > 1 && int64_t((rows + r - 1) / r) * tiles < 24) r /= 2;
        const unsigned rb = unsigned((rows + r - 1) / r);
        switch (r) {
        case 2: fn_gemv_bf16_tiles_k<2, T, true><<<dim3(tiles, rb), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy); return true;
        case 4: fn_gemv_bf16_tiles_k<4, T, true><<<dim3(tiles, rb), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy); return true;
        case 8: fn_gemv_bf16_tiles_k<8, T, true><<<dim3(tiles, rb), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy); return true;
        case 16: fn_gemv_bf16_tiles_k<16, T, true><<<dim3(tiles, rb), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy); return true;
        default: fn_gemv_bf16_tiles_k<1, T, true><<<dim3(tiles, rb), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy); return true;
        }
    }
    if (shrt && ldy == rows) {
        fn_gemv_bf16_short_k<T><<<dim3(tiles, unsigned((rows * 8 + 255) / 256)), 256, 0, s>>>(w, x, y, rows, cols, tokens);
        return true;
    }
    return false;
}
void fn_gemv_bf16_segments(const GemvSegs & g, const float * x, int cols, int tokens, cudaStream_t s, int rpb) {
    if (g.n <= 0 || g.n > kGemvSegs || cols <= 0 || cols % 8 || tokens <= 0 || tokens > 8 || !x) throw std::invalid_argument("bf16 gemv segments: invalid shape");
    const int thr = std::min(256, std::max(32, (cols / 8 / 4 + 31) / 32 * 32));
    const int total = g.start[g.n];
    const int r = gemv_rows_per_block(total, tokens, rpb);  // one row per block = total blocks
    switch (r) {
    case 2: seg_rows_by_tokens<2>(tokens, gemv_seg_blocks(g, 2), thr, s, g, x, cols); return;
    case 4: seg_rows_by_tokens<4>(tokens, gemv_seg_blocks(g, 4), thr, s, g, x, cols); return;
    case 8: seg_rows_by_tokens<8>(tokens, gemv_seg_blocks(g, 8), thr, s, g, x, cols); return;
    case 16: seg_rows_by_tokens<16>(tokens, gemv_seg_blocks(g, 16), thr, s, g, x, cols); return;
    default: break;
    }
    switch (tokens) {  // up to 8: a verify block (5 drafts + 1) routes in one launch; per-token sums keep their order
    case 1: fn_gemv_bf16_seg_k<1><<<total, thr, 0, s>>>(g, x, cols); break; case 2: fn_gemv_bf16_seg_k<2><<<total, thr, 0, s>>>(g, x, cols); break;
    case 3: fn_gemv_bf16_seg_k<3><<<total, thr, 0, s>>>(g, x, cols); break; case 4: fn_gemv_bf16_seg_k<4><<<total, thr, 0, s>>>(g, x, cols); break;
    case 5: fn_gemv_bf16_seg_k<5><<<total, thr, 0, s>>>(g, x, cols); break; case 6: fn_gemv_bf16_seg_k<6><<<total, thr, 0, s>>>(g, x, cols); break;
    case 7: fn_gemv_bf16_seg_k<7><<<total, thr, 0, s>>>(g, x, cols); break; default: fn_gemv_bf16_seg_k<8><<<total, thr, 0, s>>>(g, x, cols); break;
    }
}
void fn_gemv_bf16_chunk(const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols, int tokens, int64_t ldy, cudaStream_t s) {
    if (rows <= 0 || cols <= 0 || cols % 8 || tokens <= 0 || ldy < rows || !w || !x || !y) throw std::invalid_argument("Flash-Next bf16 chunk gemv: invalid shape or pointer");
    if (!(rows <= 16 || (rows <= 1024 && cols >= 1024))) throw std::invalid_argument("Flash-Next bf16 chunk gemv: rows take the warp-per-row path");
    const int thr = std::min(256, std::max(32, (cols / 8 / 4 + 31) / 32 * 32));
    // Each (row, token) sum depends only on the thread count and the columns per thread, not on the R x T tile, so the
    // tile is free to choose (same bits): 8 (8 x 8), 16 (16 x 8, default: 0.47 vs 0.56 ms per 2K-token call, same output hash), 164 (16 x 4), 32 (32 x 2:
    // measured slower, the weight rows are re-read per 2-token tile).
    constexpr int tile = 16;  // router GEMV tile (8 / 16 / 32 give the same output bits; 16 fastest)
    if (rows >= 32 && tile == 32) {
        constexpr int R = 32, T = 2;
        fn_gemv_bf16_tiles_k<R, T><<<dim3(unsigned((rows + R - 1) / R), unsigned((tokens + T - 1) / T)), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy);
        return;
    }
    if (rows >= 16 && tile == 16) {
        constexpr int R = 16, T = 8;
        fn_gemv_bf16_tiles_k<R, T><<<dim3(unsigned((rows + R - 1) / R), unsigned((tokens + T - 1) / T)), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy);
        return;
    }
    if (rows >= 16 && tile == 164) {
        constexpr int R = 16, T = 4;
        fn_gemv_bf16_tiles_k<R, T><<<dim3(unsigned((rows + R - 1) / R), unsigned((tokens + T - 1) / T)), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy);
        return;
    }
    constexpr int T = 8;
    const unsigned tiles = unsigned((tokens + T - 1) / T);
    if (rows >= 8) fn_gemv_bf16_tiles_k<8, T><<<dim3(unsigned((rows + 7) / 8), tiles), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy);
    else fn_gemv_bf16_tiles_k<1, T><<<dim3(unsigned(rows), tiles), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy);
}
// Top softmax probability of one logit row (1 / sum exp(l - max)): the MTP draft confidence. The sums are those of one
// 1024-thread block (thread t: x[t], x[t + 1024], ... in order; warp butterflies; the 32 warp values in a final butterfly),
// with warp w of that block run as block w of a 32-block grid: three launches of 32 SMs each instead of one block that
// streamed the whole row through one SM (65536-row draft vocabulary: 31 us -> a few us). Same bits.
constexpr int kPeakWarps = 32;
static_assert(2 * kPeakWarps == kFnSoftmaxPeakScratch, "fn_softmax_peak scratch: 2 x 32 partials");
__global__ void fn_softmax_peak_max_k(const float * x, int n, float * part) {
    const int lane = threadIdx.x, t = blockIdx.x * 32 + lane;
    float m = -INFINITY;
#pragma unroll 8
    for (int i = t; i < n; i += kPeakWarps * 32) m = fmaxf(m, x[i]);
    for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    if (!lane) part[blockIdx.x] = m;
}
__global__ void fn_softmax_peak_sum_k(const float * x, int n, float * part) {
    const int lane = threadIdx.x, t = blockIdx.x * 32 + lane;
    float v = part[lane];
    for (int d = 16; d; d >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
    const float mx = v;
    float s = 0.f;
#pragma unroll 8
    for (int i = t; i < n; i += kPeakWarps * 32) s += __expf(x[i] - mx);
    for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
    if (!lane) part[kPeakWarps + blockIdx.x] = s;
}
__global__ void fn_softmax_peak_end_k(const float * part, float * out) {
    float v = part[kPeakWarps + threadIdx.x];
    for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    if (!threadIdx.x) *out = 1.f / v;
}
void fn_softmax_peak(const float * x, int n, float * out, cudaStream_t s) {
    if (n <= 0 || !x || !out) throw std::invalid_argument("Flash-Next softmax peak: invalid shape or pointer");
    float * part = out + 1;  // the 2 x 32 partials in the caller's buffer
    fn_softmax_peak_max_k<<<kPeakWarps, 32, 0, s>>>(x, n, part);
    fn_softmax_peak_sum_k<<<kPeakWarps, 32, 0, s>>>(x, n, part);
    fn_softmax_peak_end_k<<<1, 32, 0, s>>>(part, out);
}
void fn_round_bf16(const float * x, __nv_bfloat16 * xb, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    fn_round_bf16_k<<<unsigned((n / 4 + 255) / 256 + 1), 256, 0, s>>>(x, xb, n);
}
// fn_gemv_bf16_chunk with x from fn_round_bf16: same bits; 8 x 8 tiles (0.66 vs 0.79 ms for the 16 x 8 fp32-input kernel
// on the router's 512 x 2560 x 2048 tokens, RTX 3090)
void fn_gemv_bf16_chunk_bx(const __nv_bfloat16 * w, const __nv_bfloat16 * x, float * y, int rows, int cols, int tokens, int64_t ldy, cudaStream_t s) {
    if (rows <= 0 || cols <= 0 || cols % 8 || tokens <= 0 || ldy < rows || !w || !x || !y) throw std::invalid_argument("Flash-Next bf16 chunk gemv: invalid shape or pointer");
    if (!(rows <= 16 || (rows <= 1024 && cols >= 1024))) throw std::invalid_argument("Flash-Next bf16 chunk gemv: rows take the warp-per-row path");
    const int thr = std::min(256, std::max(32, (cols / 8 / 4 + 31) / 32 * 32));
    constexpr int T = 8;
    const unsigned tiles = unsigned((tokens + T - 1) / T);
    if (rows >= 8) fn_gemv_bf16x_tiles_k<8, T><<<dim3(unsigned((rows + 7) / 8), tiles), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy);
    else fn_gemv_bf16x_tiles_k<1, T><<<dim3(unsigned(rows), tiles), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy);
}
// block per row (as many blocks as rows: the whole GPU busy at 512 router rows), every token of the call in registers, so
// each weight is read once per call (the block-per-(row, token) kernel read the matrix once per token; a warp-per-row
// version left the 3090 at 64 blocks: UD decode 125.6 -> 99.4 tok/s)
template <int T>
// w2 (optional): one more row after the `rows` of w (block `rows`, output column `rows`): the router and the shared gate
__global__ void __launch_bounds__(256) fn_gemv_f32_k(const float * w, const float * x, float * y, int rows, int cols, int tokens, int64_t ldy,
                                                     const float * w2 = nullptr) {
    __shared__ float red[8][T];
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float * wr = r < rows ? w + int64_t(r) * cols : w2;
    float acc[T] = {};
    for (int c = tid; c < cols; c += 256) {
        const float wv = wr[c];
#pragma unroll
        for (int t = 0; t < T; ++t) if (t < tokens) acc[t] += wv * x[int64_t(t) * cols + c];
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = acc[t];
        for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
        if (lane == 0) red[warp][t] = v;
    }
    __syncthreads();
    if (tid < T && tid < tokens) {
        float v = 0.f;
        for (int k = 0; k < 8; ++k) v += red[k][tid];
        y[int64_t(tid) * ldy + r] = v;
    }
}
void fn_gemv_f32_tokens_ld(const float * w, const float * x, float * y, int rows, int cols, int tokens, int64_t ldy, cudaStream_t s) {
    if (rows <= 0 || cols <= 0 || tokens <= 0 || ldy < rows || !w || !x || !y) throw std::invalid_argument("Flash-Next f32 gemv: invalid shape or pointer");
    const unsigned blocks = unsigned(rows);
    for (int t0 = 0; t0 < tokens; t0 += 8) {
        const int n = std::min(8, tokens - t0);
        const float * xt = x + int64_t(t0) * cols; float * yt = y + int64_t(t0) * ldy;
        if (n <= 1) fn_gemv_f32_k<1><<<blocks, 256, 0, s>>>(w, xt, yt, rows, cols, n, ldy);
        else if (n <= 2) fn_gemv_f32_k<2><<<blocks, 256, 0, s>>>(w, xt, yt, rows, cols, n, ldy);
        else if (n <= 4) fn_gemv_f32_k<4><<<blocks, 256, 0, s>>>(w, xt, yt, rows, cols, n, ldy);
        else fn_gemv_f32_k<8><<<blocks, 256, 0, s>>>(w, xt, yt, rows, cols, n, ldy);
    }
}
// the routed experts' rows and the shared gate's one row (w2, output column rows) in one launch: each row's sum is
// fn_gemv_f32_tokens_ld's; ldy > rows
void fn_gemv_f32_tokens_ld2(const float * w, const float * w2, const float * x, float * y, int rows, int cols, int tokens, int64_t ldy, cudaStream_t s) {
    if (rows <= 0 || cols <= 0 || tokens <= 0 || ldy <= rows || !w || !w2 || !x || !y) throw std::invalid_argument("Flash-Next f32 gemv2: invalid shape or pointer");
    const unsigned blocks = unsigned(rows + 1);
    for (int t0 = 0; t0 < tokens; t0 += 8) {
        const int n = std::min(8, tokens - t0);
        const float * xt = x + int64_t(t0) * cols; float * yt = y + int64_t(t0) * ldy;
        if (n <= 1) fn_gemv_f32_k<1><<<blocks, 256, 0, s>>>(w, xt, yt, rows, cols, n, ldy, w2);
        else if (n <= 2) fn_gemv_f32_k<2><<<blocks, 256, 0, s>>>(w, xt, yt, rows, cols, n, ldy, w2);
        else if (n <= 4) fn_gemv_f32_k<4><<<blocks, 256, 0, s>>>(w, xt, yt, rows, cols, n, ldy, w2);
        else fn_gemv_f32_k<8><<<blocks, 256, 0, s>>>(w, xt, yt, rows, cols, n, ldy, w2);
    }
}
void fn_gemv_f32_tokens(const float * w, const float * x, float * y, int rows, int cols, int tokens, cudaStream_t s) {
    fn_gemv_f32_tokens_ld(w, x, y, rows, cols, tokens, rows, s);
}
void fn_gemv_bf16_tokens(const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols, int tokens, cudaStream_t s, int rpb) {
    if (rows <= 0 || cols <= 0 || cols % 8 || tokens <= 0 || !w || !x || !y) throw std::invalid_argument("Flash-Next bf16 gemv: invalid shape or pointer");
    const int warps = 8, blocks = (rows + warps - 1) / warps;
    // Block per row when a warp per row leaves the GPU half empty and each row is long enough to share.
    const bool few = rows <= 16 || (rows <= 1024 && cols >= 1024);
    const bool shrt = !few && cols <= 512 && rows >= 2048;
    const int thr = std::min(256, std::max(32, (cols / 8 / 4 + 31) / 32 * 32));
    if (bf16_tiles_one_launch(few, shrt, tokens, rows, cols, thr, s, w, x, y, int64_t(rows), rpb)) return;
    for (int t0 = 0; t0 < tokens; t0 += 8) {
        const int k = std::min(8, tokens - t0); const float * xt = x + int64_t(t0) * cols; float * yt = y + int64_t(t0) * rows;
        if (few) bf16_few_launch(k, rows, cols, thr, s, w, xt, yt, int64_t(rows), rpb);
        else if (shrt) bf16_by_tokens<ShortL>(k, unsigned((rows * 8 + 255) / 256), 256, s, w, xt, yt, rows, cols, int64_t(rows));
        else bf16_by_tokens<MultiL>(k, unsigned(blocks), warps * 32, s, w, xt, yt, rows, cols, int64_t(rows));
    }
}
template <int R> static void bx_rows_by_tokens(int k, unsigned g, int thr, cudaStream_t s, const __nv_bfloat16 * w, const __nv_bfloat16 * xb,
                                               float * y, int rows, int cols) {
    switch (k) {
    case 1: fn_gemv_bf16x_tiles_k<R, 1><<<g, thr, 0, s>>>(w, xb, y, rows, cols, 1, rows); break; case 2: fn_gemv_bf16x_tiles_k<R, 2><<<g, thr, 0, s>>>(w, xb, y, rows, cols, 2, rows); break;
    case 3: fn_gemv_bf16x_tiles_k<R, 3><<<g, thr, 0, s>>>(w, xb, y, rows, cols, 3, rows); break; case 4: fn_gemv_bf16x_tiles_k<R, 4><<<g, thr, 0, s>>>(w, xb, y, rows, cols, 4, rows); break;
    case 5: fn_gemv_bf16x_tiles_k<R, 5><<<g, thr, 0, s>>>(w, xb, y, rows, cols, 5, rows); break; case 6: fn_gemv_bf16x_tiles_k<R, 6><<<g, thr, 0, s>>>(w, xb, y, rows, cols, 6, rows); break;
    case 7: fn_gemv_bf16x_tiles_k<R, 7><<<g, thr, 0, s>>>(w, xb, y, rows, cols, 7, rows); break; default: fn_gemv_bf16x_tiles_k<R, 8><<<g, thr, 0, s>>>(w, xb, y, rows, cols, 8, rows); break;
    }
}
// R: half of fn_gemv_bf16_tokens' rows per block (x is half the bytes; GB10 hyper-connection down 320 x 10240, 3-6 tokens
// 32-37 -> 29.5-30.5 us with cold weights); R does not change the bits
bool fn_gemv_bf16x_tokens(const __nv_bfloat16 * w, const __nv_bfloat16 * xb, float * y, int rows, int cols, int tokens, cudaStream_t s) {
    if (rows <= 0 || cols <= 0 || cols % 8 || tokens <= 0 || tokens > 8 || !w || !xb || !y) return false;
    if (!(rows <= 16 || (rows <= 1024 && cols >= 1024))) return false;
    const int thr = std::min(256, std::max(32, (cols / 8 / 4 + 31) / 32 * 32));
    const int r = std::max(1, gemv_rows_per_block(rows, tokens, 0) / 2);
    const unsigned g = unsigned((rows + r - 1) / r);
    switch (r) {
    case 1: bx_rows_by_tokens<1>(tokens, g, thr, s, w, xb, y, rows, cols); break; case 2: bx_rows_by_tokens<2>(tokens, g, thr, s, w, xb, y, rows, cols); break;
    case 4: bx_rows_by_tokens<4>(tokens, g, thr, s, w, xb, y, rows, cols); break; default: bx_rows_by_tokens<8>(tokens, g, thr, s, w, xb, y, rows, cols); break;
    }
    return true;
}
void fn_gemv_bf16_tokens_ld(const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols, int tokens, int64_t ldy, cudaStream_t s, int rpb) {
    if (rows <= 0 || cols <= 0 || cols % 8 || tokens <= 0 || ldy < rows || !w || !x || !y) throw std::invalid_argument("Flash-Next bf16 strided gemv: invalid shape or pointer");
    if (!(rows <= 16 || (rows <= 1024 && cols >= 1024))) throw std::invalid_argument("Flash-Next bf16 strided gemv: rows take the warp-per-row path");
    const int thr = std::min(256, std::max(32, (cols / 8 / 4 + 31) / 32 * 32));
    if (bf16_tiles_one_launch(true, false, tokens, rows, cols, thr, s, w, x, y, ldy, rpb)) return;
    for (int t0 = 0; t0 < tokens; t0 += 8) {
        const int k = std::min(8, tokens - t0); const float * xt = x + int64_t(t0) * cols; float * yt = y + int64_t(t0) * ldy;
        bf16_few_launch(k, rows, cols, thr, s, w, xt, yt, ldy, rpb);
    }
}
// ---- decode glue fusions (each bit-identical to the launches it replaces: tests/glue_fuse.cu) ----
// The hyper-connection down projection (low_rows rows, silu(x / c) of low_bf16_k as its epilogue: fp32 rows and their BF16
// image) and the inject projection (streams rows) on the same BF16 image in one launch. Each row's sum is
// fn_gemv_bf16x_tiles_k's (same threads, columns per thread, reductions); R rows of one segment per block.
template<int R, int T> __global__ void hc_down_inject_k(const __nv_bfloat16 * wd, const __nv_bfloat16 * wi, const __nv_bfloat16 * x,
                                                        float * low, __nv_bfloat16 * lowb, float * inject, int low_rows, int streams,
                                                        int cols, int c) {
    const int nb0 = (low_rows + R - 1) / R, seg = int(blockIdx.x) >= nb0;
    const int rows = seg ? streams : low_rows, row0 = (seg ? int(blockIdx.x) - nb0 : int(blockIdx.x)) * R;
    const __nv_bfloat16 * w = seg ? wi : wd;
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    float sum[R][T];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < T; ++t) sum[r][t] = 0.f;
#pragma unroll 4
    for (int v = threadIdx.x; v < cols / 8; v += blockDim.x) {
        float xs[T][8];
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const uint4 p = reinterpret_cast<const uint4 *>(x + int64_t(t) * cols)[v];
            const __nv_bfloat16 * xv = reinterpret_cast<const __nv_bfloat16 *>(&p);
            #pragma unroll
            for (int k = 0; k < 8; ++k) xs[t][k] = __bfloat162float(xv[k]);
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint4 packed = reinterpret_cast<const uint4 *>(w + int64_t(min(row0 + r, rows - 1)) * cols)[v];
            const __nv_bfloat16 * wv = reinterpret_cast<const __nv_bfloat16 *>(&packed);
            #pragma unroll
            for (int t = 0; t < T; ++t)
                #pragma unroll
                for (int k = 0; k < 8; ++k) sum[r][t] += __bfloat162float(wv[k]) * xs[t][k];
        }
    }
    __shared__ float part[R * T][8];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            float s = sum[r][t];
            for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
            if (!lane) part[r * T + t][warp] = s;
        }
    __syncthreads();
    for (int i = threadIdx.x; i < R * T; i += blockDim.x) {
        const int r = i / T, t = i % T;
        if (row0 + r >= rows) continue;
        float s = 0.f;
        for (int k = 0; k < int(blockDim.x / 32); ++k) s += part[i][k];
        if (seg) inject[int64_t(t) * streams + row0 + r] = s;
        else {
            const int64_t at = int64_t(t) * low_rows + row0 + r;
            const float v = s / c; const float y = v / (1.f + expf(-v)); low[at] = y; lowb[at] = __float2bfloat16_rn(y);
        }
    }
}
template <int R> static void down_inject_by_tokens(int k, unsigned g, int thr, cudaStream_t s, const __nv_bfloat16 * wd, const __nv_bfloat16 * wi,
                                                   const __nv_bfloat16 * x, float * low, __nv_bfloat16 * lowb, float * inject, int lr, int st, int cols, int c) {
    switch (k) {
    case 1: hc_down_inject_k<R, 1><<<g, thr, 0, s>>>(wd, wi, x, low, lowb, inject, lr, st, cols, c); break;
    case 2: hc_down_inject_k<R, 2><<<g, thr, 0, s>>>(wd, wi, x, low, lowb, inject, lr, st, cols, c); break;
    case 3: hc_down_inject_k<R, 3><<<g, thr, 0, s>>>(wd, wi, x, low, lowb, inject, lr, st, cols, c); break;
    case 4: hc_down_inject_k<R, 4><<<g, thr, 0, s>>>(wd, wi, x, low, lowb, inject, lr, st, cols, c); break;
    case 5: hc_down_inject_k<R, 5><<<g, thr, 0, s>>>(wd, wi, x, low, lowb, inject, lr, st, cols, c); break;
    case 6: hc_down_inject_k<R, 6><<<g, thr, 0, s>>>(wd, wi, x, low, lowb, inject, lr, st, cols, c); break;
    case 7: hc_down_inject_k<R, 7><<<g, thr, 0, s>>>(wd, wi, x, low, lowb, inject, lr, st, cols, c); break;
    default: hc_down_inject_k<R, 8><<<g, thr, 0, s>>>(wd, wi, x, low, lowb, inject, lr, st, cols, c); break;
    }
}
bool hc_down_inject_bf16x(const __nv_bfloat16 * wd, const __nv_bfloat16 * wi, const __nv_bfloat16 * xb, float * low, __nv_bfloat16 * lowb,
                          float * inject, int low_rows, int streams, int cols, int tokens, int c, cudaStream_t s) {
    auto block_rows = [&](int rows) { return rows <= 16 || (rows <= 1024 && cols >= 1024); };  // fn_gemv_bf16x_tokens' shapes
    if (!wd || !wi || !xb || !low || !lowb || !inject || low_rows <= 0 || streams <= 0 || c <= 0 || cols <= 0 || cols % 8 ||
        tokens <= 0 || tokens > 8 || !block_rows(low_rows) || !block_rows(streams)) return false;
    const int thr = std::min(256, std::max(32, (cols / 8 / 4 + 31) / 32 * 32));
    const int r = std::max(1, gemv_rows_per_block(low_rows, tokens, 0) / 2);
    const unsigned g = unsigned((low_rows + r - 1) / r + (streams + r - 1) / r);
    switch (r) {
    case 1: down_inject_by_tokens<1>(tokens, g, thr, s, wd, wi, xb, low, lowb, inject, low_rows, streams, cols, c); break;
    case 2: down_inject_by_tokens<2>(tokens, g, thr, s, wd, wi, xb, low, lowb, inject, low_rows, streams, cols, c); break;
    case 4: down_inject_by_tokens<4>(tokens, g, thr, s, wd, wi, xb, low, lowb, inject, low_rows, streams, cols, c); break;
    default: down_inject_by_tokens<8>(tokens, g, thr, s, wd, wi, xb, low, lowb, inject, low_rows, streams, cols, c); break;
    }
    return true;
}
// The hyper-connection up projection (fn_gemv_bf16_short_k: 8 lanes per row, the same per-row sums) and hc_mix in one launch:
// a block holds the 4 streams' rows of 8 columns, keeps their logits in shared memory and mixes them as mix_k does.
// mixed_h / mixed_b (optional): the FP16 / BF16 images of the mixed rows (what a conversion gives).
template<int T> __global__ void __launch_bounds__(256) hc_up_mix_k(const __nv_bfloat16 * w, const float * x, const float * norm, float * out,
                                                                   __half * outh, __nv_bfloat16 * outb, int h, int cols) {
    constexpr int c = 4;
    const int g = threadIdx.x / 8, sub = threadIdx.x & 7, stream = g / 8, j0 = blockIdx.x * 8, row = stream * h + j0 + g % 8;
    const uint4 * wr = reinterpret_cast<const uint4 *>(w + int64_t(row) * cols);
    float sum[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.f;
#pragma unroll 4  // several columns' weight loads in flight (one accumulation order per sum, as short_k)
    for (int v = sub; v < cols / 8; v += 8) {
        const uint4 packed = wr[v];
        const __nv_bfloat16 * wv = reinterpret_cast<const __nv_bfloat16 *>(&packed);
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 xa = reinterpret_cast<const float4 *>(x + int64_t(t) * cols)[2 * v], xb = reinterpret_cast<const float4 *>(x + int64_t(t) * cols)[2 * v + 1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum[t] += __bfloat162float(wv[k]) * __bfloat162float(__float2bfloat16_rn(xs[k]));
        }
    }
    __shared__ float lg[T][c][8];
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        for (int d = 4; d; d >>= 1) sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], d);
        if (!sub) lg[t][stream][g % 8] = sum[t];
    }
    __syncthreads();
    if (threadIdx.x >= T * 8) return;
    const int t = threadIdx.x / 8, jj = threadIdx.x % 8, j = j0 + jj;
    float acc = 0.f;
    for (int st = 0; st < c; ++st) {
        const int64_t at = (int64_t(t) * c + st) * h + j;
        const float gate = 1.f / (1.f + expf(-lg[t][st][jj]));
        acc = __fadd_rn(acc, __fmul_rn(norm[at], gate));
    }
    const float v = acc / c; const int64_t o = int64_t(t) * h + j;
    out[o] = v; if (outh) outh[o] = __float2half_rn(v);
    if (outb) outb[o] = __float2bfloat16_rn(v);
}
bool hc_up_mix_bf16(const __nv_bfloat16 * w, const float * low, const float * norm, float * mixed, __half * mixed_h, __nv_bfloat16 * mixed_b,
                    int h, int c, int low_rows, int tokens, cudaStream_t s) {
    const int rows = h * c;  // fn_gemv_bf16_tokens' short-row path: !few, cols <= 512, rows >= 2048
    if (!w || !low || !norm || !mixed || c != 4 || h <= 0 || h % 8 || low_rows <= 0 || low_rows % 8 || low_rows > 512 || rows < 2048 ||
        tokens <= 0 || tokens > 8) return false;
    const unsigned g = unsigned(h / 8);
    switch (tokens) {
    case 1: hc_up_mix_k<1><<<g, 256, 0, s>>>(w, low, norm, mixed, mixed_h, mixed_b, h, low_rows); break;
    case 2: hc_up_mix_k<2><<<g, 256, 0, s>>>(w, low, norm, mixed, mixed_h, mixed_b, h, low_rows); break;
    case 3: hc_up_mix_k<3><<<g, 256, 0, s>>>(w, low, norm, mixed, mixed_h, mixed_b, h, low_rows); break;
    case 4: hc_up_mix_k<4><<<g, 256, 0, s>>>(w, low, norm, mixed, mixed_h, mixed_b, h, low_rows); break;
    case 5: hc_up_mix_k<5><<<g, 256, 0, s>>>(w, low, norm, mixed, mixed_h, mixed_b, h, low_rows); break;
    case 6: hc_up_mix_k<6><<<g, 256, 0, s>>>(w, low, norm, mixed, mixed_h, mixed_b, h, low_rows); break;
    case 7: hc_up_mix_k<7><<<g, 256, 0, s>>>(w, low, norm, mixed, mixed_h, mixed_b, h, low_rows); break;
    default: hc_up_mix_k<8><<<g, 256, 0, s>>>(w, low, norm, mixed, mixed_h, mixed_b, h, low_rows); break;
    }
    return true;
}
// fn_moe_combine_k then combine_k out of place (residual -> out, [n][c][h]): the expert sum is formed once, never stored
__global__ void fn_moe_hc_combine_to_k(const __nv_bfloat16 * r, const float * w, const float * sh, const float * sw, const float * inject,
                                       const float * residual, float * out, int h, int k, int c, int n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; if (i >= int64_t(n) * h) return;
    const int t = int(i / h), j = int(i % h); float v = 0.f;
    for (int e = 0; e < k; ++e) v += w[t * k + e] * __bfloat162float(r[(int64_t(t) * k + e) * h + j]);
    const float fo = v + sw[t] * sh[i];
    for (int stream = 0; stream < c; ++stream) {
        const float scatter = 2.f / (1.f + expf(-inject[t * c + stream] / c));
        const int64_t at = (int64_t(t) * c + stream) * h + j;
        out[at] = __fadd_rn(residual[at], __fmul_rn(fo, scatter));
    }
}
void fn_moe_hc_combine_to(const __nv_bfloat16 * r, const float * w, const float * sh, const float * sw, const float * inject, const float * residual,
                          float * out, int h, int k, int c, int n, cudaStream_t s) {
    if (!r || !w || !sh || !sw || !inject || !residual || !out || out == residual || h <= 0 || k <= 0 || c <= 0 || n <= 0)
        throw std::invalid_argument("Flash-Next MoE + HC combine: invalid shape or pointer");
    fn_moe_hc_combine_to_k<<<(int64_t(n) * h + 255) / 256, 256, 0, s>>>(r, w, sh, sw, inject, residual, out, h, k, c, n);
}
// Decode blocks: the q norm / RoPE (fn_norm_rope_tab_k on the interleaved [q|gate] rows), the k norm / RoPE written as BF16
// straight into the KV cache rows, and v's BF16 conversion into its cache rows, in one launch (a warp per row: q rows first,
// then k rows, whose warp also converts the same v row). The same floats as fn_norm_rope + f32_to_bf16 + the row copies.
__global__ void fn_attention_prep_k(const float * qg, const float * k, const float * v, const float * qw, const float * kw, float * q,
                                    __nv_bfloat16 * kc, __nv_bfloat16 * vc, const float2 * tab, int heads, int kvheads, int dim, int n,
                                    int rotary, float eps) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31, qrows = heads * n;
    if (row >= qrows + kvheads * n) return;
    const bool is_q = row < qrows;
    const int r = is_q ? row : row - qrows, hs = is_q ? heads : kvheads, head = r % hs, token = r / hs;
    const float * src = is_q ? qg + (int64_t(token) * heads + head) * dim * 2 : k + (int64_t(token) * kvheads + head) * dim;
    const float * weight = is_q ? qw : kw;
    float ss = 0.f;
    for (int d = lane; d < dim; d += 32) ss += src[d] * src[d];
    for (int step = 16; step; step >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, step);
    const float inv = rsqrtf(ss / dim + eps);
    const int half = rotary / 2;
    for (int d = lane; d < dim; d += 32) {
        float val = __fmul_rn(__fmul_rn(src[d], inv), weight[d]);
        if (d < rotary) {
            const float2 cs = tab[int64_t(token) * half + d % half];
            const float cosine = cs.x, sine = cs.y;
            const float other = __fmul_rn(__fmul_rn(src[d < half ? d + half : d - half], inv), weight[d < half ? d + half : d - half]);
            val = d < half ? val * cosine - other * sine : val * cosine + other * sine;
        }
        if (is_q) q[int64_t(r) * dim + d] = val;
        else { kc[int64_t(r) * dim + d] = __float2bfloat16_rn(val); vc[int64_t(r) * dim + d] = __float2bfloat16_rn(v[int64_t(r) * dim + d]); }
    }
}
bool fn_attention_prep(const float * qg, const float * k, const float * v, const float * q_weight, const float * k_weight, float * q,
                       __nv_bfloat16 * k_cache, __nv_bfloat16 * v_cache, int heads, int kvheads, int dim, int n, int pos, int rot,
                       float theta, float eps, cudaStream_t s) {
    if (heads <= 0 || kvheads <= 0 || dim <= 0 || n <= 0 || n >= 64 || pos < 0 || rot < 2 || rot > dim || rot % 2 || !std::isfinite(theta) ||
        theta <= 0.f || !std::isfinite(eps) || eps <= 0.f || !qg || !k || !v || !q_weight || !k_weight || !q || !k_cache || !v_cache)
        throw std::invalid_argument("Flash-Next attention prep: invalid shape, position, pointer or epsilon");
    const float2 * tab = fn_rope_positions(int64_t(pos) + n - 1, rot, theta, s);
    if (!tab) return false;
    const int rows = (heads + kvheads) * n;
    fn_attention_prep_k<<<(rows + 7) / 8, 256, 0, s>>>(qg, k, v, q_weight, k_weight, q, k_cache, v_cache, tab + size_t(pos) * (rot / 2), heads,
                                                      kvheads, dim, n, rot, eps);
    return true;
}
} // namespace tqllm_cuda
