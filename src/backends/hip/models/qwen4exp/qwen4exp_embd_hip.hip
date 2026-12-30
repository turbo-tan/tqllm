// Native AMD ROCm/HIP wave32 FlashNext / Qwen4 embedding gather, PLE hash gather, and PLE convolution kernels
// for RDNA3 / RDNA4 (gfx11xx / gfx12xx).
#include "hip_device.cuh"

#include "gguf.hpp"
#include "models/qwen/qwen4exp/qwen4exp_kernels.cuh"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace tqllm_cuda {
namespace {

using tqllm_hip::bf16_u16_to_f32;
using tqllm_hip::kWave32Mask;
using tqllm_hip::load_f16_4;

constexpr int kTreeMaxN = 16;

inline void hc_shape(int hidden, int streams, int tokens) {
    if (hidden <= 0 || streams <= 0 || tokens <= 0 ||
        int64_t(hidden) * streams > std::numeric_limits<int>::max() ||
        int64_t(hidden) * streams * tokens > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("HC: invalid shape");
    }
}

__device__ __forceinline__ float ldf(float v) { return v; }
__device__ __forceinline__ float ldf(__half v) { return __half2float(v); }

template <class R>
__device__ __forceinline__ R wr(float v);
template <>
__device__ __forceinline__ float wr<float>(float v) { return v; }
template <>
__device__ __forceinline__ __nv_bfloat16 wr<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

// ---- Embeddings & PLE ----

__device__ __forceinline__ uint16_t fn_ld_u16(const uint8_t * p) {
    return *reinterpret_cast<const uint16_t *>(p);
}

template <uint32_t TYPE>
__device__ __forceinline__ float fn_decode_embd_elem(const uint8_t * __restrict__ table, int id, int col, int hidden) {
    if constexpr (TYPE == tqllm::GGML_Q5_K) {
        const int blk = col >> 8, j = (col & 255) >> 5, l = col & 31;
        const size_t row_bytes = size_t(hidden >> 8) * 176u;
        const uint8_t * b = table + size_t(id) * row_bytes + size_t(blk) * 176u;
        const float d = __half2float(__ushort_as_half(fn_ld_u16(b)));
        const float mn = __half2float(__ushort_as_half(fn_ld_u16(b + 2)));
        const uint8_t * sc = b + 4, * qh = b + 16, * q = b + 48;
        uint8_t s, m;
        if (j < 4) { s = sc[j] & 63u; m = sc[j + 4] & 63u; }
        else { s = (sc[j + 4] & 0xFu) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
        const uint8_t qb = q[32 * (j >> 1) + l];
        const int v = ((j & 1) ? (qb >> 4) : (qb & 0xFu)) + (((qh[l] >> j) & 1u) << 4);
        return __fsub_rn(__fmul_rn(__fmul_rn(d, float(s)), float(v)), __fmul_rn(mn, float(m)));
    } else if constexpr (TYPE == tqllm::GGML_Q6_K) {
        const int blk = col >> 8, off = col & 255, n128 = off >> 7, q32 = (off >> 5) & 3, l = off & 31;
        const size_t row_bytes = size_t(hidden >> 8) * 210u;
        const uint8_t * b = table + size_t(id) * row_bytes + size_t(blk) * 210u;
        const uint8_t * ql = b + n128 * 64;
        const uint8_t * qh = b + 128 + n128 * 32;
        const int8_t * sc = reinterpret_cast<const int8_t *>(b + 192 + n128 * 8);
        const float d = __half2float(__ushort_as_half(fn_ld_u16(b + 208)));
        const uint8_t ql_b = ql[((q32 & 1) << 5) + l];
        const int ql_nib = (q32 & 2) ? (ql_b >> 4) : (ql_b & 0xFu);
        const int qh_bits = (qh[l] >> (q32 << 1)) & 3;
        const int qv = (ql_nib | (qh_bits << 4)) - 32;
        const int8_t s = sc[(q32 << 1) + (l >> 4)];
        return __fmul_rn(__fmul_rn(d, float(s)), float(qv));
    } else if constexpr (TYPE == tqllm::GGML_Q4_K) {
        const int blk = col >> 8, j = (col & 255) >> 5, l = col & 31;
        const size_t row_bytes = size_t(hidden >> 8) * 144u;
        const uint8_t * b = table + size_t(id) * row_bytes + size_t(blk) * 144u;
        const float d = __half2float(__ushort_as_half(fn_ld_u16(b)));
        const float mn = __half2float(__ushort_as_half(fn_ld_u16(b + 2)));
        const uint8_t * sc = b + 4, * q = b + 16;
        uint8_t s, m;
        if (j < 4) { s = sc[j] & 63u; m = sc[j + 4] & 63u; }
        else { s = (sc[j + 4] & 0xFu) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
        const uint8_t qb = q[32 * (j >> 1) + l];
        const int v = (j & 1) ? (qb >> 4) : (qb & 0xFu);
        return __fsub_rn(__fmul_rn(__fmul_rn(d, float(s)), float(v)), __fmul_rn(mn, float(m)));
    } else if constexpr (TYPE == tqllm::GGML_Q8_0) {
        const int blk = col >> 5, l = col & 31;
        const size_t row_bytes = size_t(hidden >> 5) * 34u;
        const uint8_t * b = table + size_t(id) * row_bytes + size_t(blk) * 34u;
        return __fmul_rn(__half2float(__ushort_as_half(fn_ld_u16(b))), float(int8_t(b[2 + l])));
    } else if constexpr (TYPE == tqllm::GGML_BF16) {
        const uint8_t * p = table + (size_t(id) * size_t(hidden) + size_t(col)) * 2u;
        return bf16_u16_to_f32(fn_ld_u16(p));
    } else {
        static_assert(TYPE == tqllm::GGML_F16, "unsupported embedding type");
        const uint8_t * p = table + (size_t(id) * size_t(hidden) + size_t(col)) * 2u;
        return __half2float(__ushort_as_half(fn_ld_u16(p)));
    }
}

template <uint32_t TYPE, typename OutT>
__global__ void fn_gather_embd_rows_k(const uint8_t * __restrict__ table, const int * __restrict__ ids,
                                      OutT * __restrict__ out, int hidden, int vocab) {
    const int row = int(blockIdx.x), blk = int(blockIdx.y);
    const int col = blk * 256 + int(threadIdx.x);
    const int id = ids[row];
    const size_t dst = size_t(row) * size_t(hidden) + size_t(col);
    if (id < 0 || id >= vocab) {
        out[dst] = wr<OutT>(0.f);
        return;
    }
    const float val = fn_decode_embd_elem<TYPE>(table, id, col, hidden);
    out[dst] = wr<OutT>(val);
}

__constant__ int8_t c_ple_iq4nl[16] = {
#include "formats/weight/kvalues_iq4nl.inc"
};

template <uint32_t TYPE>
__global__ void __launch_bounds__(256) fn_gather_ple_k(
    const uint8_t * __restrict__ table, const int * __restrict__ meta, const int * __restrict__ toks,
    float * __restrict__ out, PleHashDevice cfg, int n, const int * __restrict__ parents
) {
    const int warp_id = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int num_heads = (cfg.ngram - 1) * cfg.heads_per_ngram;
    if (warp_id >= n * num_heads) return;
    const int t = warp_id / num_heads, hd = warp_id % num_heads;
    unsigned long long row_ull = 0;
    if (lane == 0) {
        const int hist_len = meta[0];
        const int * hist_tail = meta + 1;
        const int length = 2 + hd / cfg.heads_per_ngram;
        const uint64_t eos_u = uint64_t(cfg.eos);
        uint64_t hash = uint64_t(toks[t]) * cfg.multipliers[0];
        bool stopped = false;
        if (parents) {
            int a = t, past = 0;
            for (int back = 1; back < length; ++back) {
                uint64_t v = eos_u;
                if (!stopped) {
                    int32_t prior = cfg.eos;
                    if (a >= 0) {
                        a = parents[a];
                        if (a >= 0) prior = toks[a];
                    }
                    if (a < 0) {
                        ++past;
                        if (past > hist_len) stopped = true;
                        else prior = hist_tail[past - 1];
                    }
                    if (!stopped) {
                        if (prior == cfg.eos) stopped = true;
                        else v = uint64_t(prior);
                    }
                }
                hash ^= v * cfg.multipliers[back];
            }
        } else {
            for (int back = 1; back < length; ++back) {
                uint64_t v = eos_u;
                if (!stopped) {
                    if (back > hist_len + t) {
                        stopped = true;
                    } else {
                        const int32_t prior = (t >= back) ? toks[t - back] : hist_tail[back - 1 - t];
                        if (prior == cfg.eos) stopped = true;
                        else v = uint64_t(prior);
                    }
                }
                hash ^= v * cfg.multipliers[back];
            }
        }
        row_ull = static_cast<unsigned long long>((hash % cfg.vocab_sizes[hd]) + cfg.offsets[hd]);
    }
    const uint64_t row = uint64_t(tqllm_hip::shfl(kWave32Mask, row_ull, 0));
    const int nb = cfg.ple_dim >> 5;
    constexpr size_t kBlkBytes =
        (TYPE == tqllm::GGML_IQ4_NL || TYPE == tqllm::GGML_Q4_0) ? 18u :
        (TYPE == tqllm::GGML_Q8_0) ? 34u : 64u;
    const size_t stride = size_t(nb) * kBlkBytes;
    const uint8_t * row_ptr = table + row * stride;
    float * dst = out + (int64_t(t) * num_heads + hd) * cfg.ple_dim;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = row_ptr + size_t(b) * kBlkBytes;
        if constexpr (TYPE == tqllm::GGML_IQ4_NL) {
            const float d = __half2float(__ushort_as_half(fn_ld_u16(blk)));
            const uint8_t q = blk[2 + (lane & 15)];
            const int idx = (lane < 16) ? int(q & 0xfu) : int(q >> 4);
            dst[b * 32 + lane] = __fmul_rn(d, float(c_ple_iq4nl[idx]));
        } else if constexpr (TYPE == tqllm::GGML_Q8_0) {
            const float d = __half2float(__ushort_as_half(fn_ld_u16(blk)));
            dst[b * 32 + lane] = __fmul_rn(d, float(int8_t(blk[2 + lane])));
        } else if constexpr (TYPE == tqllm::GGML_Q4_0) {
            const float d = __half2float(__ushort_as_half(fn_ld_u16(blk)));
            const uint8_t q = blk[2 + (lane & 15)];
            const int v = (lane < 16) ? int(q & 0xfu) : int(q >> 4);
            dst[b * 32 + lane] = __fmul_rn(float(v - 8), d);
        } else if constexpr (TYPE == tqllm::GGML_BF16) {
            dst[b * 32 + lane] = bf16_u16_to_f32(fn_ld_u16(blk + size_t(lane) * 2u));
        } else {
            static_assert(TYPE == tqllm::GGML_F16, "unsupported PLE dtype");
            dst[b * 32 + lane] = __half2float(__ushort_as_half(fn_ld_u16(blk + size_t(lane) * 2u)));
        }
    }
}

template <uint32_t TYPE, int MAX_K>
__global__ void __launch_bounds__(256) fn_mtp_embed_hnorm_cat_k(
    const uint8_t * __restrict__ table, const int * __restrict__ ids, const float * __restrict__ h_rows,
    const float * __restrict__ enorm_w, const float * __restrict__ hnorm_w, float * __restrict__ cat,
    int h, int hc, int n, int vocab, float eps
) {
    const int tid = int(threadIdx.x), bidx = int(blockIdx.x);
    __shared__ float partial[256];
    float vals[MAX_K];
    float sum = 0.f;
    if (bidx < n) {
        const int id = ids[bidx];
#pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            const int col = k * 256 + tid;
            float val = 0.f;
            if (col < h) {
                val = (id >= 0 && id < vocab) ? fn_decode_embd_elem<TYPE>(table, id, col, h) : 0.f;
                sum += val * val;
            }
            vals[k] = val;
        }
        partial[tid] = sum;
        __syncthreads();
        for (int stride = 128; stride; stride >>= 1) {
            if (tid < stride) partial[tid] += partial[tid + stride];
            __syncthreads();
        }
        const float inv = rsqrtf(partial[0] / h + eps);
#pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            const int col = k * 256 + tid;
            if (col < h) {
                const float v = __fmul_rn(__fmul_rn(vals[k], inv), enorm_w[col]);
                for (int s = 0; s < hc; ++s) cat[(int64_t(bidx) * hc + s) * 2 * h + col] = v;
            }
        }
    } else {
        const int r = bidx - n, t = r / hc, s = r % hc;
        const float * src = h_rows + int64_t(r) * h;
#pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            const int col = k * 256 + tid;
            float x = 0.f;
            if (col < h) {
                x = src[col];
                sum += x * x;
            }
            vals[k] = x;
        }
        partial[tid] = sum;
        __syncthreads();
        for (int stride = 128; stride; stride >>= 1) {
            if (tid < stride) partial[tid] += partial[tid + stride];
            __syncthreads();
        }
        const float inv = rsqrtf(partial[0] / h + eps);
        const float * gw = hnorm_w + int64_t(s) * h;
        float * dst = cat + (int64_t(t) * hc + s) * 2 * h + h;
#pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            const int col = k * 256 + tid;
            if (col < h) dst[col] = __fmul_rn(__fmul_rn(vals[k], inv), gw[col]);
        }
    }
}

__global__ void ple_gate_k(const float * key, const float * query, float * gates, int h) {
    const int row = int(blockIdx.x), tid = int(threadIdx.x);
    float sum = 0.f;
    for (int j = tid; j < h; j += int(blockDim.x)) {
        const int64_t at = int64_t(row) * h + j;
        sum += key[at] * query[at];
    }
    __shared__ float reduce[256];
    reduce[tid] = sum;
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
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i < count) {
        const int token = i / (h * c), stream = (i / h) % c;
        out[i] = __fmul_rn(value[int64_t(token) * h + i % h], gates[token * c + stream]);
    }
}

template <class T>
__device__ __forceinline__ float4 ple_load_v4(const T * x, const float * history, int position, int hist,
                                              int channels, int c4) {
    if (position < hist) return *reinterpret_cast<const float4 *>(history + int64_t(position) * channels + c4);
    if constexpr (std::is_same_v<T, __half>) return load_f16_4(x + int64_t(position - hist) * channels + c4);
    else return *reinterpret_cast<const float4 *>(x + int64_t(position - hist) * channels + c4);
}

template <class T, int BT>
__device__ __forceinline__ void ple_conv_v4_t4_body(
    const T * __restrict__ x, const float * __restrict__ history, const float * __restrict__ kernel,
    float * __restrict__ out, float * __restrict__ next, int channels, int n, int nb
) {
    const int c4 = (int(blockIdx.x) * 64 + int(threadIdx.x)) * 4;
    if (c4 >= channels) return;
    if (int(blockIdx.y) == nb) {
        for (int k = 0; k < 3; ++k) {
            *reinterpret_cast<float4 *>(next + int64_t(k) * channels + c4) = ple_load_v4(x, history, n + k, 3, channels, c4);
        }
        return;
    }
    const float4 * k4 = reinterpret_cast<const float4 *>(kernel + int64_t(c4) * 4);
    const float4 kr0 = k4[0], kr1 = k4[1], kr2 = k4[2], kr3 = k4[3];
    const int row0 = int(blockIdx.y) * BT;
    float4 v0 = ple_load_v4(x, history, row0 + 0, 3, channels, c4);
    float4 v1 = ple_load_v4(x, history, row0 + 1, 3, channels, c4);
    float4 v2 = ple_load_v4(x, history, row0 + 2, 3, channels, c4);
#pragma unroll
    for (int t = 0; t < BT; ++t) {
        const int row = row0 + t;
        if (row >= n) break;
        const float4 v3 = ple_load_v4(x, history, row + 3, 3, channels, c4);
        float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
        s.x = __fadd_rn(s.x, __fmul_rn(v0.x, kr0.x)); s.x = __fadd_rn(s.x, __fmul_rn(v1.x, kr0.y));
        s.x = __fadd_rn(s.x, __fmul_rn(v2.x, kr0.z)); s.x = __fadd_rn(s.x, __fmul_rn(v3.x, kr0.w));
        s.y = __fadd_rn(s.y, __fmul_rn(v0.y, kr1.x)); s.y = __fadd_rn(s.y, __fmul_rn(v1.y, kr1.y));
        s.y = __fadd_rn(s.y, __fmul_rn(v2.y, kr1.z)); s.y = __fadd_rn(s.y, __fmul_rn(v3.y, kr1.w));
        s.z = __fadd_rn(s.z, __fmul_rn(v0.z, kr2.x)); s.z = __fadd_rn(s.z, __fmul_rn(v1.z, kr2.y));
        s.z = __fadd_rn(s.z, __fmul_rn(v2.z, kr2.z)); s.z = __fadd_rn(s.z, __fmul_rn(v3.z, kr2.w));
        s.w = __fadd_rn(s.w, __fmul_rn(v0.w, kr3.x)); s.w = __fadd_rn(s.w, __fmul_rn(v1.w, kr3.y));
        s.w = __fadd_rn(s.w, __fmul_rn(v2.w, kr3.z)); s.w = __fadd_rn(s.w, __fmul_rn(v3.w, kr3.w));
        *reinterpret_cast<float4 *>(out + int64_t(row) * channels + c4) = make_float4(
            s.x / (1.f + expf(-s.x)), s.y / (1.f + expf(-s.y)),
            s.z / (1.f + expf(-s.z)), s.w / (1.f + expf(-s.w)));
        v0 = v1; v1 = v2; v2 = v3;
    }
}

template <class T, int BT>
__global__ void __launch_bounds__(64) ple_conv_hist_v4_t4_k(
    const T * __restrict__ x, const float * __restrict__ history, const float * __restrict__ kernel,
    float * __restrict__ out, float * __restrict__ next, int channels, int n, int nb
) {
    ple_conv_v4_t4_body<T, BT>(x, history, kernel, out, next, channels, n, nb);
}

template <class T>
__global__ void ple_conv_hist_v4_k(const T * __restrict__ x, const float * __restrict__ history,
                                   const float * __restrict__ kernel, float * __restrict__ out,
                                   float * __restrict__ next, int channels, int n, int taps, int dilation, int hist) {
    const int c4 = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) * 4;
    if (c4 >= channels) return;
    const int row = int(blockIdx.y);
    if (row < n) {
        float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int tap = 0; tap < taps; ++tap) {
            const float4 v = ple_load_v4(x, history, row + tap * dilation, hist, channels, c4);
            const float * kp = kernel + int64_t(c4) * taps + tap;
            sum.x = __fadd_rn(sum.x, __fmul_rn(v.x, kp[0]));
            sum.y = __fadd_rn(sum.y, __fmul_rn(v.y, kp[taps]));
            sum.z = __fadd_rn(sum.z, __fmul_rn(v.z, kp[2 * taps]));
            sum.w = __fadd_rn(sum.w, __fmul_rn(v.w, kp[3 * taps]));
        }
        *reinterpret_cast<float4 *>(out + int64_t(row) * channels + c4) = make_float4(
            sum.x / (1.f + expf(-sum.x)), sum.y / (1.f + expf(-sum.y)),
            sum.z / (1.f + expf(-sum.z)), sum.w / (1.f + expf(-sum.w)));
        return;
    }
    const int k = row - n;
    *reinterpret_cast<float4 *>(next + int64_t(k) * channels + c4) = ple_load_v4(x, history, n + k, hist, channels, c4);
}

template <class T>
__global__ void ple_conv_hist_k(const T * x, const float * history, const float * kernel, float * out, float * next,
                                int channels, int n, int taps, int dilation, int hist) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i < channels * n) {
        const int token = i / channels, channel = i % channels;
        float sum = 0.f;
        for (int tap = 0; tap < taps; ++tap) {
            const int position = token + tap * dilation;
            const float value = position < hist ? history[int64_t(position) * channels + channel]
                                                : ldf(x[int64_t(position - hist) * channels + channel]);
            sum = __fadd_rn(sum, __fmul_rn(value, kernel[int64_t(channel) * taps + tap]));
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

template <int BT>
__global__ void __launch_bounds__(64) ple_conv_multi_v4_t4_k(
    const float * __restrict__ x, const PleConvSeqs seqs, const float * __restrict__ kernel,
    float * __restrict__ out, int channels
) {
    const int sq = int(blockIdx.z), n = seqs.n[sq], nb = (n + BT - 1) / BT;
    if (int(blockIdx.y) > nb) return;
    ple_conv_v4_t4_body<float, BT>(
        x + int64_t(seqs.off[sq]) * channels, seqs.hist[sq], kernel,
        out + int64_t(seqs.off[sq]) * channels, seqs.next[sq], channels, n, nb);
}

template <class T>
__global__ void ple_conv_tree_k(const T * x, const float * history, const float * kernel, const int * d_par,
                                float * out, int channels, int n, int taps, int dilation) {
    __shared__ int spar[kTreeMaxN];
    if (int(threadIdx.x) < n) spar[threadIdx.x] = d_par[threadIdx.x];
    __syncthreads();
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i >= channels * n) return;
    const int token = i / channels, channel = i % channels;
    float vals[8];
    vals[taps - 1] = ldf(x[int64_t(token) * channels + channel]);
    int cur = token, dist = 0, tap = taps - 2, next_back = dilation;
    while (tap >= 0 && cur >= 0) {
        cur = spar[cur];
        ++dist;
        if (cur < 0) break;
        if (dist == next_back) {
            vals[tap--] = ldf(x[int64_t(cur) * channels + channel]);
            next_back += dilation;
        }
    }
    if (cur < 0) {
        const int D = dist - 1;
        for (; tap >= 0; --tap) vals[tap] = history[int64_t(D + tap * dilation) * channels + channel];
    }
    float sum = 0.f;
    for (int t = 0; t < taps; ++t) sum = __fadd_rn(sum, __fmul_rn(vals[t], kernel[int64_t(channel) * taps + t]));
    out[i] = sum / (1.f + expf(-sum));
}

__global__ void ple_apply_k(const float * hidden, const float * gated, const float * conv, float * out, int count) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i < count) out[i] = __fadd_rn(hidden[i], __fadd_rn(gated[i], conv[i]));
}


template <typename OutT>
void fn_gather_embd_rows_dispatch(uint32_t type, const uint8_t * table, const int * ids, OutT * out,
                                  int hidden, int n, int vocab, cudaStream_t s) {
    if (n <= 0 || uint64_t(n) > uint64_t(UINT32_MAX) / 256u ||
        hidden <= 0 || (hidden % 256) != 0 || (hidden / 256) > 65535 ||
        !table || (reinterpret_cast<uintptr_t>(table) & 1u) != 0u || !ids || !out || vocab <= 0) {
        throw std::invalid_argument("Flash-Next gather embd: invalid shape, alignment, or pointer");
    }
    const dim3 grid(unsigned(n), unsigned(hidden / 256));
    switch (type) {
        case tqllm::GGML_Q5_K: fn_gather_embd_rows_k<tqllm::GGML_Q5_K, OutT><<<grid, 256, 0, s>>>(table, ids, out, hidden, vocab); break;
        case tqllm::GGML_Q6_K: fn_gather_embd_rows_k<tqllm::GGML_Q6_K, OutT><<<grid, 256, 0, s>>>(table, ids, out, hidden, vocab); break;
        case tqllm::GGML_Q4_K: fn_gather_embd_rows_k<tqllm::GGML_Q4_K, OutT><<<grid, 256, 0, s>>>(table, ids, out, hidden, vocab); break;
        case tqllm::GGML_Q8_0: fn_gather_embd_rows_k<tqllm::GGML_Q8_0, OutT><<<grid, 256, 0, s>>>(table, ids, out, hidden, vocab); break;
        case tqllm::GGML_BF16: fn_gather_embd_rows_k<tqllm::GGML_BF16, OutT><<<grid, 256, 0, s>>>(table, ids, out, hidden, vocab); break;
        case tqllm::GGML_F16:  fn_gather_embd_rows_k<tqllm::GGML_F16,  OutT><<<grid, 256, 0, s>>>(table, ids, out, hidden, vocab); break;
        default: throw std::invalid_argument("Flash-Next gather embd: unsupported dtype");
    }
    tqllm_hip::check_launch("fn_gather_embd_rows");
}

template <class T>
void ple_conv_run(const T * x, const float * history, const float * kernel, float * out, float * next,
                  int channels, int n, int taps, int dilation, cudaStream_t s, const char * tag) {
    const int64_t hist64 = (int64_t(taps) - 1) * dilation;
    if (channels <= 0 || n <= 0 || taps < 2 || dilation <= 0 || hist64 > std::numeric_limits<int>::max() ||
        hist64 * channels > std::numeric_limits<int>::max() || int64_t(channels) * n > std::numeric_limits<int>::max() ||
        int64_t(channels) * taps > std::numeric_limits<int>::max() || hist64 + n > std::numeric_limits<int>::max() ||
        !x || !history || !kernel || !out || !next || next == history || static_cast<const void *>(next) == x ||
        next == kernel || next == out || static_cast<const void *>(out) == x || out == history || out == kernel) {
        throw std::invalid_argument("PLE convolution: invalid shape, pointer or aliased history");
    }
    const int hist = int(hist64);
    if (int64_t(channels) * (n + hist64) > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("convolution: too many rows for one launch");
    }
    const uintptr_t x_align = std::is_same_v<T, __half> ? 7u : 15u;
    if ((channels & 3) == 0 && (reinterpret_cast<uintptr_t>(x) & x_align) == 0u &&
        (reinterpret_cast<uintptr_t>(history) & 15u) == 0u && (reinterpret_cast<uintptr_t>(out) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(next) & 15u) == 0u) {
        if (taps == 4 && dilation == 1 && (reinterpret_cast<uintptr_t>(kernel) & 15u) == 0u) {
            constexpr int kBt = 16;
            const int nb = (n + kBt - 1) / kBt;
            if (nb + 1 <= 65535) {
                ple_conv_hist_v4_t4_k<T, kBt><<<dim3(unsigned((channels / 4 + 63) / 64), unsigned(nb + 1)), 64, 0, s>>>(
                    x, history, kernel, out, next, channels, n, nb);
                tqllm_hip::check_launch(tag);
                return;
            }
        }
        if (n + hist <= 65535) {
            ple_conv_hist_v4_k<<<dim3(unsigned((channels / 4 + 255) / 256), unsigned(n + hist)), 256, 0, s>>>(
                x, history, kernel, out, next, channels, n, taps, dilation, hist);
            tqllm_hip::check_launch(tag);
            return;
        }
    }
    ple_conv_hist_k<<<unsigned((int64_t(channels) * (n + hist) + 255) / 256), 256, 0, s>>>(
        x, history, kernel, out, next, channels, n, taps, dilation, hist);
    tqllm_hip::check_launch(tag);
}

template <class T>
void ple_conv_tree_run(const T * x, const float * history, const float * kernel, const int * d_par, float * out,
                       int channels, int tokens, int taps, int dilation, cudaStream_t s, const char * tag) {
    const int64_t hist64 = (int64_t(taps) - 1) * dilation;
    if (channels <= 0 || tokens <= 0 || tokens > kTreeMaxN || taps < 2 || taps > 8 || dilation <= 0 ||
        hist64 > std::numeric_limits<int>::max() || hist64 * channels > std::numeric_limits<int>::max() ||
        int64_t(channels) * tokens > std::numeric_limits<int>::max() || int64_t(channels) * taps > std::numeric_limits<int>::max() ||
        !x || !history || !kernel || !d_par || !out) {
        throw std::invalid_argument("PLE tree conv: invalid shape or pointer");
    }
    ple_conv_tree_k<<<unsigned((int64_t(channels) * tokens + 255) / 256), 256, 0, s>>>(
        x, history, kernel, d_par, out, channels, tokens, taps, dilation);
    tqllm_hip::check_launch(tag);
}

template <int MAX_K>
bool fn_mtp_embed_hnorm_cat_dispatch(uint32_t type, const uint8_t * table, const int * ids, const float * h_rows,
                                     const float * enorm_w, const float * hnorm_w, float * cat,
                                     int h, int hc, int n, int vocab, float eps, unsigned blocks, cudaStream_t s) {
    switch (type) {
        case tqllm::GGML_Q5_K: fn_mtp_embed_hnorm_cat_k<tqllm::GGML_Q5_K, MAX_K><<<blocks, 256, 0, s>>>(table, ids, h_rows, enorm_w, hnorm_w, cat, h, hc, n, vocab, eps); break;
        case tqllm::GGML_Q6_K: fn_mtp_embed_hnorm_cat_k<tqllm::GGML_Q6_K, MAX_K><<<blocks, 256, 0, s>>>(table, ids, h_rows, enorm_w, hnorm_w, cat, h, hc, n, vocab, eps); break;
        case tqllm::GGML_Q4_K: fn_mtp_embed_hnorm_cat_k<tqllm::GGML_Q4_K, MAX_K><<<blocks, 256, 0, s>>>(table, ids, h_rows, enorm_w, hnorm_w, cat, h, hc, n, vocab, eps); break;
        case tqllm::GGML_Q8_0: fn_mtp_embed_hnorm_cat_k<tqllm::GGML_Q8_0, MAX_K><<<blocks, 256, 0, s>>>(table, ids, h_rows, enorm_w, hnorm_w, cat, h, hc, n, vocab, eps); break;
        case tqllm::GGML_BF16: fn_mtp_embed_hnorm_cat_k<tqllm::GGML_BF16, MAX_K><<<blocks, 256, 0, s>>>(table, ids, h_rows, enorm_w, hnorm_w, cat, h, hc, n, vocab, eps); break;
        case tqllm::GGML_F16:  fn_mtp_embed_hnorm_cat_k<tqllm::GGML_F16,  MAX_K><<<blocks, 256, 0, s>>>(table, ids, h_rows, enorm_w, hnorm_w, cat, h, hc, n, vocab, eps); break;
        default: return false;
    }
    tqllm_hip::check_launch("fn_mtp_embed_hnorm_cat");
    return true;
}

}  // namespace

// ---- Public API definitions ----

bool fn_embd_gpu_type_supported(uint32_t type) {
    switch (type) {
        case tqllm::GGML_F16:
        case tqllm::GGML_Q8_0:
        case tqllm::GGML_Q4_K:
        case tqllm::GGML_Q5_K:
        case tqllm::GGML_Q6_K:
        case tqllm::GGML_BF16:
            return true;
        default:
            return false;
    }
}

bool fn_ple_gpu_type_supported(uint32_t type) {
    switch (type) {
        case tqllm::GGML_F16:
        case tqllm::GGML_Q4_0:
        case tqllm::GGML_Q8_0:
        case tqllm::GGML_IQ4_NL:
        case tqllm::GGML_BF16:
            return true;
        default:
            return false;
    }
}

void fn_gather_embd_rows_f32(uint32_t type, const uint8_t * table, const int * ids, float * out,
                             int hidden, int n, int vocab, cudaStream_t s) {
    fn_gather_embd_rows_dispatch<float>(type, table, ids, out, hidden, n, vocab, s);
}

void fn_gather_embd_rows_bf16(uint32_t type, const uint8_t * table, const int * ids, __nv_bfloat16 * out,
                              int hidden, int n, int vocab, cudaStream_t s) {
    fn_gather_embd_rows_dispatch<__nv_bfloat16>(type, table, ids, out, hidden, n, vocab, s);
}

void fn_gather_ple(uint32_t type, const uint8_t * table, const int * meta, const int * toks, float * out,
                   const PleHashDevice & cfg, int n, cudaStream_t s, const int * parents) {
    if (n <= 0 || !table || (reinterpret_cast<uintptr_t>(table) & 1u) != 0u || !meta || !toks || !out ||
        cfg.ngram < 2 || cfg.ngram > kMaxPleNgram || cfg.heads_per_ngram <= 0 ||
        cfg.ple_dim <= 0 || (cfg.ple_dim & 31) != 0 || !cfg.multipliers || !cfg.offsets || !cfg.vocab_sizes) {
        throw std::invalid_argument("Flash-Next gather PLE: invalid shape, alignment, or pointer");
    }
    const int64_t warps64 = int64_t(n) * int64_t(cfg.ngram - 1) * int64_t(cfg.heads_per_ngram);
    const int64_t blocks64 = (warps64 + 7) / 8;
    if (warps64 <= 0 || warps64 > int64_t(INT_MAX) - 7 || uint64_t(blocks64) > uint64_t(UINT32_MAX) / 256u) {
        throw std::invalid_argument("Flash-Next gather PLE: warp count overflow");
    }
    const unsigned blocks = unsigned(blocks64);
    switch (type) {
        case tqllm::GGML_IQ4_NL: fn_gather_ple_k<tqllm::GGML_IQ4_NL><<<blocks, 256, 0, s>>>(table, meta, toks, out, cfg, n, parents); break;
        case tqllm::GGML_Q8_0:   fn_gather_ple_k<tqllm::GGML_Q8_0>  <<<blocks, 256, 0, s>>>(table, meta, toks, out, cfg, n, parents); break;
        case tqllm::GGML_Q4_0:   fn_gather_ple_k<tqllm::GGML_Q4_0>  <<<blocks, 256, 0, s>>>(table, meta, toks, out, cfg, n, parents); break;
        case tqllm::GGML_BF16:   fn_gather_ple_k<tqllm::GGML_BF16>  <<<blocks, 256, 0, s>>>(table, meta, toks, out, cfg, n, parents); break;
        case tqllm::GGML_F16:    fn_gather_ple_k<tqllm::GGML_F16>   <<<blocks, 256, 0, s>>>(table, meta, toks, out, cfg, n, parents); break;
        default: throw std::invalid_argument("Flash-Next gather PLE: unsupported dtype");
    }
    tqllm_hip::check_launch("fn_gather_ple");
}

bool fn_mtp_embed_hnorm_cat(uint32_t type, const uint8_t * table, const int * ids, const float * h_rows,
                            const float * enorm_w, const float * hnorm_w, float * cat,
                            int h, int hc, int n, int vocab, float eps, cudaStream_t s) {
    if (!table || (reinterpret_cast<uintptr_t>(table) & 1u) != 0u || !ids || !h_rows || !enorm_w || !hnorm_w || !cat ||
        h <= 0 || h > 4096 || (h % 256) != 0 || hc <= 0 || n <= 0 || vocab <= 0 ||
        !std::isfinite(eps) || eps <= 0.f) {
        return false;
    }
    const int64_t blocks64 = int64_t(n) * (int64_t(1) + int64_t(hc));
    if (blocks64 <= 0 || uint64_t(blocks64) > uint64_t(UINT32_MAX) / 256u) return false;
    const unsigned blocks = unsigned(blocks64);
    if (h <= 2048) return fn_mtp_embed_hnorm_cat_dispatch<8>(type, table, ids, h_rows, enorm_w, hnorm_w, cat, h, hc, n, vocab, eps, blocks, s);
    return fn_mtp_embed_hnorm_cat_dispatch<16>(type, table, ids, h_rows, enorm_w, hnorm_w, cat, h, hc, n, vocab, eps, blocks, s);
}

void ple_gate(const float * key, const float * query, float * gates, int h, int c, int n, cudaStream_t s) {
    hc_shape(h, c, n);
    if (!key || !query || !gates) throw std::invalid_argument("PLE gate: null pointer");
    ple_gate_k<<<unsigned(c * n), 256, 0, s>>>(key, query, gates, h);
    tqllm_hip::check_launch("ple_gate");
}

void ple_broadcast(const float * value, const float * gates, float * out, int h, int c, int n, cudaStream_t s) {
    hc_shape(h, c, n);
    if (!value || !gates || !out) throw std::invalid_argument("PLE broadcast: null pointer");
    const int count = h * c * n;
    ple_broadcast_k<<<unsigned((int64_t(count) + 255) / 256), 256, 0, s>>>(value, gates, out, h, c, count);
    tqllm_hip::check_launch("ple_broadcast");
}

void ple_conv(const float * x, const float * history, const float * kernel, float * out, float * next,
              int channels, int n, int taps, int dilation, cudaStream_t s) {
    ple_conv_run(x, history, kernel, out, next, channels, n, taps, dilation, s, "ple_conv");
}

void ple_conv(const __half * x, const float * history, const float * kernel, float * out, float * next,
              int channels, int n, int taps, int dilation, cudaStream_t s) {
    ple_conv_run(x, history, kernel, out, next, channels, n, taps, dilation, s, "ple_conv(half)");
}

void ple_conv_multi(const float * x, const PleConvSeqs & seqs, const float * kernel, float * out,
                    int channels, int taps, int dilation, cudaStream_t s) {
    if (seqs.count <= 0 || seqs.count > PleConvSeqs::kMax || channels <= 0 || (channels & 3) != 0 ||
        taps != 4 || dilation != 1 || !x || !kernel || !out ||
        (reinterpret_cast<uintptr_t>(x) & 15u) != 0u || (reinterpret_cast<uintptr_t>(kernel) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(out) & 15u) != 0u) {
        throw std::invalid_argument("PLE multi conv: invalid shape or alignment");
    }
    int max_nb = 0;
    for (int i = 0; i < seqs.count; ++i) {
        if (seqs.n[i] <= 0 || seqs.off[i] < 0 || !seqs.hist[i] || !seqs.next[i] || seqs.hist[i] == seqs.next[i] ||
            (reinterpret_cast<uintptr_t>(seqs.hist[i]) & 15u) != 0u ||
            (reinterpret_cast<uintptr_t>(seqs.next[i]) & 15u) != 0u) {
            throw std::invalid_argument("PLE multi conv: invalid sequence descriptor");
        }
        max_nb = std::max(max_nb, (seqs.n[i] + 15) / 16);
    }
    if (max_nb + 1 > 65535) throw std::invalid_argument("PLE multi conv: too many blocks");
    ple_conv_multi_v4_t4_k<16><<<dim3(unsigned((channels / 4 + 63) / 64), unsigned(max_nb + 1), unsigned(seqs.count)), 64, 0, s>>>(
        x, seqs, kernel, out, channels);
    tqllm_hip::check_launch("ple_conv_multi");
}

void ple_conv_tree(const float * x, const float * history, const float * kernel, const int * d_par, float * out,
                   int channels, int tokens, int taps, int dilation, cudaStream_t s) {
    ple_conv_tree_run(x, history, kernel, d_par, out, channels, tokens, taps, dilation, s, "ple_conv_tree");
}

void ple_conv_tree(const __half * x, const float * history, const float * kernel, const int * d_par, float * out,
                   int channels, int tokens, int taps, int dilation, cudaStream_t s) {
    ple_conv_tree_run(x, history, kernel, d_par, out, channels, tokens, taps, dilation, s, "ple_conv_tree(half)");
}

void ple_apply(const float * hidden, const float * gated, const float * conv, float * out, int count, cudaStream_t s) {
    if (count <= 0 || !hidden || !gated || !conv || !out) throw std::invalid_argument("PLE apply: invalid shape or pointer");
    ple_apply_k<<<unsigned((int64_t(count) + 255) / 256), 256, 0, s>>>(hidden, gated, conv, out, count);
    tqllm_hip::check_launch("ple_apply");
}

}  // namespace tqllm_cuda
