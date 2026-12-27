#include "muse_kernels.cuh"
#include "common.cuh"
#include "quant_kernels.cuh"

#include <algorithm>
#include <cfloat>
#include <stdexcept>

namespace {
using tqllm_muse::bf16;
using tqllm_muse::PrepOut;
using tqllm_muse::kArgmaxBlocks;
using tqllm_muse::kAttnDecodeMaxSplits;
using tqllm_muse::kAttnDecodeSplitStride;

// Exact RHT sign pattern matching TQ3_4S (quant_tq3.inc).
__device__ __constant__ float kMuseTq3Signs[32] = {
    +1.0f, -1.0f, +1.0f, -1.0f, +1.0f, +1.0f, -1.0f, +1.0f,
    -1.0f, -1.0f, +1.0f, -1.0f, +1.0f, +1.0f, -1.0f, +1.0f,
    -1.0f, -1.0f, +1.0f, -1.0f, +1.0f, -1.0f, -1.0f, +1.0f,
    -1.0f, +1.0f, +1.0f, -1.0f, +1.0f, -1.0f, -1.0f, +1.0f,
};

// Exact TQ4 128-element Hadamard sign pattern (matching tq4_rotate_h_k / trellis_common.cuh).
__device__ __constant__ uint32_t kMuseTq4S1[4] = {0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u};

__device__ __forceinline__ float muse_tq4_sign(int d) {
    return ((kMuseTq4S1[d >> 5] >> (d & 31)) & 1u) ? -1.0f : 1.0f;
}

// 256-thread block helper: two independent 128-element TQ4 rotations per step (i = i0 + threadIdx.x).
// All 256 threads in the CTA must execute this helper together; sm_rot has 512 floats (ping-ponged across stages 32/64).
__device__ __forceinline__ void emit_prep_tq4_256(
    __half * out, size_t base, int i0, int n, float val, float * sm_rot
) {
    const int tid = int(threadIdx.x);
    const int i = i0 + tid;
    const int d = tid & 127;
    float v = 0.0f;
    if (i < n) {
        const bf16 b = __float2bfloat16_rn(val);
        v = __bfloat162float(b) * muse_tq4_sign(d);
    }
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, v, s);
        v = (d & s) ? (o - v) : (v + o);
    }
    sm_rot[tid] = v;
    __syncthreads();
    v = (d & 32) ? (sm_rot[tid ^ 32] - v) : (v + sm_rot[tid ^ 32]);
    sm_rot[256 + tid] = v;
    __syncthreads();
    v = (d & 64) ? (sm_rot[256 + (tid ^ 64)] - v) : (v + sm_rot[256 + (tid ^ 64)]);
    if (i < n) {
        out[base + size_t(i)] = __float2half_rn(v * 0.08838834764831845f);
    }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float * smem) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) {
        smem[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        total += smem[w];
    }
    __syncthreads();
    return total;
}

__device__ __forceinline__ float muse_wht32(float v, int lane) {
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, v, s);
        v = (lane & s) ? (o - v) : (v + o);
    }
    return v * 0.17677669529663687f;
}

template <PrepOut MODE>
__device__ __forceinline__ void emit_prep_elem(void * out, size_t idx, float val, int lane) {
    const bf16 b = __float2bfloat16_rn(val);
    if constexpr (MODE == PrepOut::Bf16) {
        static_cast<bf16 *>(out)[idx] = b;
    } else if constexpr (MODE == PrepOut::F16Plain) {
        static_cast<__half *>(out)[idx] = __float2half_rn(__bfloat162float(b));
    } else {
        const float r = muse_wht32(__bfloat162float(b) * kMuseTq3Signs[lane], lane);
        static_cast<__half *>(out)[idx] = __float2half_rn(r);
    }
}

__global__ void muse_gather_k(const bf16 * w, const uint32_t * tok, bf16 * y, int hidden) {
    const int r = blockIdx.y;
    const size_t src_row = size_t(tok[r]) * size_t(hidden);
    const size_t dst_row = size_t(r) * size_t(hidden);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hidden; i += gridDim.x * blockDim.x) {
        y[dst_row + i] = w[src_row + i];
    }
}

__global__ void muse_rms_scaleless_k(const bf16 * x, bf16 * y, int n, float eps) {
    __shared__ float smem[8];
    const bf16 * xr = x + size_t(blockIdx.x) * size_t(n);
    bf16 * yr = y + size_t(blockIdx.x) * size_t(n);
    float v = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float a = __bfloat162float(xr[i]);
        v += a * a;
    }
    const float inv = rsqrtf(block_sum_256(v, smem) / float(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        yr[i] = __float2bfloat16_rn(__bfloat162float(xr[i]) * inv);
    }
}

__global__ void muse_rms_centered_k(const bf16 * x, const float * w, bf16 * y, int n, float eps, float offset) {
    __shared__ float smem[8];
    const bf16 * xr = x + size_t(blockIdx.x) * size_t(n);
    bf16 * yr = y + size_t(blockIdx.x) * size_t(n);
    float v = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float a = __bfloat162float(xr[i]);
        v += a * a;
    }
    const float inv = rsqrtf(block_sum_256(v, smem) / float(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float scale = w[i] + offset;
        yr[i] = __float2bfloat16_rn(scale * (__bfloat162float(xr[i]) * inv));
    }
}

template <PrepOut MODE>
__global__ void __launch_bounds__(256) muse_rms_scaleless_and_prenorm_k(
    bf16 * x, const float * attn_norm_w, void * prenorm_out, int n, float eps, float offset
) {
    __shared__ float smem[8];
    __shared__ float sm_rot[MODE == PrepOut::F16Tq4Rot128 ? 512 : 1];
    const size_t base = size_t(blockIdx.x) * size_t(n);
    bf16 * xr = x + base;
    const int lane = threadIdx.x & 31;

    if (n <= 8192) {
        float cache[32];
        float sum0 = 0.0f;
        int c = 0;
        for (int i = threadIdx.x; i < n; i += 256) {
            const float a = __bfloat162float(xr[i]);
            cache[c++] = a;
            sum0 += a * a;
        }
        const float inv0 = rsqrtf(block_sum_256(sum0, smem) / float(n) + eps);

        float sum1 = 0.0f;
        c = 0;
        for (int i = threadIdx.x; i < n; i += 256) {
            const bf16 xb = __float2bfloat16_rn(cache[c] * inv0);
            xr[i] = xb;
            const float xn = __bfloat162float(xb);
            cache[c++] = xn;
            sum1 += xn * xn;
        }
        const float inv1 = rsqrtf(block_sum_256(sum1, smem) / float(n) + eps);

        c = 0;
        if constexpr (MODE == PrepOut::F16Tq4Rot128) {
            for (int i0 = 0; i0 < n; i0 += 256) {
                const int i = i0 + int(threadIdx.x);
                const float scaled = (i < n) ? ((attn_norm_w[i] + offset) * (cache[c++] * inv1)) : 0.0f;
                emit_prep_tq4_256(static_cast<__half *>(prenorm_out), base, i0, n, scaled, sm_rot);
            }
        } else {
            for (int i = threadIdx.x; i < n; i += 256) {
                const float scaled = (attn_norm_w[i] + offset) * (cache[c++] * inv1);
                emit_prep_elem<MODE>(prenorm_out, base + size_t(i), scaled, lane);
            }
        }
        return;
    }

    float sum0 = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) {
        const float a = __bfloat162float(xr[i]);
        sum0 += a * a;
    }
    const float inv0 = rsqrtf(block_sum_256(sum0, smem) / float(n) + eps);

    float sum1 = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) {
        const bf16 xb = __float2bfloat16_rn(__bfloat162float(xr[i]) * inv0);
        xr[i] = xb;
        const float xn = __bfloat162float(xb);
        sum1 += xn * xn;
    }
    const float inv1 = rsqrtf(block_sum_256(sum1, smem) / float(n) + eps);

    if constexpr (MODE == PrepOut::F16Tq4Rot128) {
        for (int i0 = 0; i0 < n; i0 += 256) {
            const int i = i0 + int(threadIdx.x);
            const float scaled = (i < n) ? ((attn_norm_w[i] + offset) * (__bfloat162float(xr[i]) * inv1)) : 0.0f;
            emit_prep_tq4_256(static_cast<__half *>(prenorm_out), base, i0, n, scaled, sm_rot);
        }
    } else {
        for (int i = threadIdx.x; i < n; i += 256) {
            const float scaled = (attn_norm_w[i] + offset) * (__bfloat162float(xr[i]) * inv1);
            emit_prep_elem<MODE>(prenorm_out, base + size_t(i), scaled, lane);
        }
    }
}

template <PrepOut MODE>
__global__ void __launch_bounds__(256) muse_rms_centered_prep_k(
    const bf16 * x, const float * w, void * out, int n, float eps, float offset
) {
    __shared__ float smem[8];
    __shared__ float sm_rot[MODE == PrepOut::F16Tq4Rot128 ? 512 : 1];
    const size_t base = size_t(blockIdx.x) * size_t(n);
    const bf16 * xr = x + base;
    const int lane = threadIdx.x & 31;

    if (n <= 8192) {
        float cache[32];
        float sum = 0.0f;
        int c = 0;
        for (int i = threadIdx.x; i < n; i += 256) {
            const float a = __bfloat162float(xr[i]);
            cache[c++] = a;
            sum += a * a;
        }
        const float inv = rsqrtf(block_sum_256(sum, smem) / float(n) + eps);
        c = 0;
        if constexpr (MODE == PrepOut::F16Tq4Rot128) {
            for (int i0 = 0; i0 < n; i0 += 256) {
                const int i = i0 + int(threadIdx.x);
                const float scaled = (i < n) ? ((w[i] + offset) * (cache[c++] * inv)) : 0.0f;
                emit_prep_tq4_256(static_cast<__half *>(out), base, i0, n, scaled, sm_rot);
            }
        } else {
            for (int i = threadIdx.x; i < n; i += 256) {
                const float scaled = (w[i] + offset) * (cache[c++] * inv);
                emit_prep_elem<MODE>(out, base + size_t(i), scaled, lane);
            }
        }
        return;
    }

    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) {
        const float a = __bfloat162float(xr[i]);
        sum += a * a;
    }
    const float inv = rsqrtf(block_sum_256(sum, smem) / float(n) + eps);
    if constexpr (MODE == PrepOut::F16Tq4Rot128) {
        for (int i0 = 0; i0 < n; i0 += 256) {
            const int i = i0 + int(threadIdx.x);
            const float scaled = (i < n) ? ((w[i] + offset) * (__bfloat162float(xr[i]) * inv)) : 0.0f;
            emit_prep_tq4_256(static_cast<__half *>(out), base, i0, n, scaled, sm_rot);
        }
    } else {
        for (int i = threadIdx.x; i < n; i += 256) {
            const float scaled = (w[i] + offset) * (__bfloat162float(xr[i]) * inv);
            emit_prep_elem<MODE>(out, base + size_t(i), scaled, lane);
        }
    }
}

__global__ void muse_qk_norm_k(const bf16 * x, const float * w, bf16 * y, int head_dim, float eps) {
    __shared__ float s[128];
    const size_t off = size_t(blockIdx.x) * size_t(head_dim);
    const bf16 * xr = x + off;
    bf16 * yr = y + off;
    float v = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        const float a = __bfloat162float(xr[i]);
        v += a * a;
    }
    s[threadIdx.x] = v;
    __syncthreads();
    for (int d = blockDim.x / 2; d > 0; d >>= 1) {
        if (threadIdx.x < d) {
            s[threadIdx.x] += s[threadIdx.x + d];
        }
        __syncthreads();
    }
    const float inv = rsqrtf(s[0] / float(head_dim) + eps);
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        yr[i] = __float2bfloat16_rn(w[i] * (__bfloat162float(xr[i]) * inv));
    }
}

__global__ void muse_rope_k(bf16 * x, int heads, int head_dim, int rot_dim, const int * dpos, float theta,
                            int interleaved) {
    const int row = blockIdx.y;
    const int half = rot_dim / 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= heads * half) {
        return;
    }
    const int h = idx / half;
    const int d = idx % half;
    bf16 * p = x + (size_t(row) * size_t(heads) + size_t(h)) * size_t(head_dim);
    const float ang = float(*dpos + row) * powf(theta, -float(2 * d) / float(rot_dim));
    const float c = cosf(ang);
    const float s = sinf(ang);
    if (interleaved) {
        const float a = __bfloat162float(p[2 * d]);
        const float b = __bfloat162float(p[2 * d + 1]);
        p[2 * d] = __float2bfloat16_rn(a * c - b * s);
        p[2 * d + 1] = __float2bfloat16_rn(a * s + b * c);
    } else {
        const float a = __bfloat162float(p[d]);
        const float b = __bfloat162float(p[d + half]);
        p[d] = __float2bfloat16_rn(a * c - b * s);
        p[d + half] = __float2bfloat16_rn(b * c + a * s);
    }
}

__global__ void muse_cache_write_k(const bf16 * k, const bf16 * v, bf16 * kc, bf16 * vc, int kv_dim,
                                   const int * dpos, int ring) {
    const int row = blockIdx.y;
    const int pos = *dpos + row;
    const int slot = (ring > 0) ? (pos % ring) : pos;
    const size_t src = size_t(row) * size_t(kv_dim);
    const size_t dst = size_t(slot) * size_t(kv_dim);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < kv_dim; i += gridDim.x * blockDim.x) {
        kc[dst + i] = k[src + i];
        vc[dst + i] = v[src + i];
    }
}

// Grid: dim3(n_head + n_head_kv, rows), blockDim.x = 128.
// CTAs [0 .. n_head): q_norm + optional RoPE -> q_out [rows, n_head * head_dim].
// CTAs [n_head .. n_head + n_head_kv): k_norm + optional RoPE -> kc[slot], plus v copy -> vc[slot].
__global__ void __launch_bounds__(128) muse_prep_qkv_k(
    const bf16 * __restrict__ q_in, size_t q_in_stride,
    const bf16 * __restrict__ k_in, size_t k_in_stride,
    const bf16 * __restrict__ v_in, size_t v_in_stride,
    const float * __restrict__ q_norm_w,
    const float * __restrict__ k_norm_w,
    bf16 * __restrict__ q_out,
    bf16 * __restrict__ kc,
    bf16 * __restrict__ vc,
    int n_head,
    int n_head_kv,
    int head_dim,
    int rot_dim,
    float eps,
    const int * __restrict__ dpos,
    int do_rope,
    float theta,
    int interleaved,
    int ring,
    const int * __restrict__ tree_dep = nullptr
) {
    __shared__ float s_red[4];
    __shared__ float s_vec[256];

    const int h_idx = int(blockIdx.x);
    const int row = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int pos = *dpos + row;
    const int rope_pos = tree_dep ? (*dpos + tree_dep[row]) : pos;
    const bool is_k = (h_idx >= n_head);
    const int kh = h_idx - n_head;

    const bf16 * src = nullptr;
    const float * nw = nullptr;
    bf16 * dst = nullptr;

    if (!is_k) {
        src = q_in + size_t(row) * q_in_stride + size_t(h_idx) * size_t(head_dim);
        nw = q_norm_w;
        dst = q_out + (size_t(row) * size_t(n_head) + size_t(h_idx)) * size_t(head_dim);
    } else {
        const int slot = (ring > 0) ? (pos % ring) : pos;
        const size_t cache_off = (size_t(slot) * size_t(n_head_kv) + size_t(kh)) * size_t(head_dim);
        src = k_in + size_t(row) * k_in_stride + size_t(kh) * size_t(head_dim);
        nw = k_norm_w;
        dst = kc + cache_off;

        const bf16 * v_src = v_in + size_t(row) * v_in_stride + size_t(kh) * size_t(head_dim);
        bf16 * v_dst = vc + cache_off;
        for (int i = tid; i < head_dim; i += 128) {
            v_dst[i] = v_src[i];
        }
    }

    float sum = 0.0f;
    for (int i = tid; i < head_dim; i += 128) {
        const float a = __bfloat162float(src[i]);
        sum += a * a;
    }
    sum = warp_sum(sum);
    if ((tid & 31) == 0) {
        s_red[tid >> 5] = sum;
    }
    __syncthreads();
    const float total = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    const float inv = rsqrtf(total / float(head_dim) + eps);

    if (!do_rope || rot_dim <= 0) {
        for (int i = tid; i < head_dim; i += 128) {
            dst[i] = __float2bfloat16_rn(nw[i] * (__bfloat162float(src[i]) * inv));
        }
        return;
    }

    for (int i = tid; i < head_dim; i += 128) {
        const bf16 nb = __float2bfloat16_rn(nw[i] * (__bfloat162float(src[i]) * inv));
        s_vec[i] = __bfloat162float(nb);
    }
    __syncthreads();

    const int half = rot_dim / 2;
    for (int d = tid; d < half; d += 128) {
        const float ang = float(rope_pos) * powf(theta, -float(2 * d) / float(rot_dim));
        const float c = cosf(ang);
        const float s = sinf(ang);
        if (interleaved) {
            const float a = s_vec[2 * d];
            const float b = s_vec[2 * d + 1];
            dst[2 * d] = __float2bfloat16_rn(a * c - b * s);
            dst[2 * d + 1] = __float2bfloat16_rn(a * s + b * c);
        } else {
            const float a = s_vec[d];
            const float b = s_vec[d + half];
            dst[d] = __float2bfloat16_rn(a * c - b * s);
            dst[d + half] = __float2bfloat16_rn(b * c + a * s);
        }
    }
    for (int i = rot_dim + tid; i < head_dim; i += 128) {
        dst[i] = __float2bfloat16_rn(s_vec[i]);
    }
}

// Shared-memory tiled GQA prefill attention for HD = 128 with fused sigmoid output gate and PrepOut.
// Grid: dim3(n_head_kv, (rows * gqa + 7) / 8), blockDim.x = 256 (8 warps), BK = 32 keys (16 KB smem).
template <PrepOut MODE, int BK = 32>
__global__ void __launch_bounds__(256) muse_attn_prefill_hd128_k(
    const bf16 * __restrict__ q,
    const bf16 * __restrict__ kc,
    const bf16 * __restrict__ vc,
    const bf16 * __restrict__ gate,
    size_t gate_stride,
    void * __restrict__ out,
    const int * __restrict__ dpos,
    int rows,
    int n_head,
    int n_head_kv,
    float scale,
    int window,
    int ring,
    const int * __restrict__ tree_dep = nullptr,
    const uint16_t * __restrict__ tree_anc = nullptr
) {
    __shared__ uint2 sk[BK * 32];
    __shared__ uint2 sv[BK * 32];
    __shared__ float ss[8][BK];

    const int kv_h = int(blockIdx.x);
    const int gqa = n_head / n_head_kv;
    const int total_q = rows * gqa;
    const int q_idx_base = int(blockIdx.y) * 8;
    if (q_idx_base >= total_q) {
        return;
    }

    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int my_q_idx = q_idx_base + warp;
    const bool active = (my_q_idx < total_q);
    const int row = active ? (my_q_idx / gqa) : 0;
    const int h_local = active ? (my_q_idx % gqa) : 0;
    const int h = kv_h * gqa + h_local;

    const int row_min = q_idx_base / gqa;
    const int row_max = min(total_q - 1, q_idx_base + 7) / gqa;
    const int base_pos = *dpos;
    const int blk_qpos_min = base_pos + row_min;
    const int blk_qpos_max = base_pos + row_max;
    const int blk_k_start = (window > 0 && blk_qpos_min + 1 > window) ? (blk_qpos_min + 1 - window) : 0;
    const int blk_k_end = blk_qpos_max + 1;

    const int my_q_pos = base_pos + row;
    const int my_k_start = (window > 0 && my_q_pos + 1 > window) ? (my_q_pos + 1 - window) : 0;

    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        const size_t q_off = (size_t(row) * size_t(n_head) + size_t(h)) * 128u;
        const uint2 qraw = reinterpret_cast<const uint2 *>(q + q_off)[lane];
        const __nv_bfloat162 * q2 = reinterpret_cast<const __nv_bfloat162 *>(&qraw);
        const float2 f0 = __bfloat1622float2(q2[0]);
        const float2 f1 = __bfloat1622float2(q2[1]);
        qv[0] = f0.x;
        qv[1] = f0.y;
        qv[2] = f1.x;
        qv[3] = f1.y;
    }

    float m = -FLT_MAX;
    float l = 0.0f;
    const uint2 * kc_u2 = reinterpret_cast<const uint2 *>(kc);
    const uint2 * vc_u2 = reinterpret_cast<const uint2 *>(vc);

    for (int k0 = blk_k_start; k0 < blk_k_end; k0 += BK) {
        const int k_tile = min(BK, blk_k_end - k0);
        const int total_u2 = k_tile * 32;
        const int slot0 = (ring > 0) ? (k0 % ring) : k0;
        for (int idx = int(threadIdx.x); idx < total_u2; idx += 256) {
            const int j = idx >> 5;
            const int u = idx & 31;
            int slot = slot0 + j;
            if (ring > 0 && slot >= ring) {
                slot -= ring;
            }
            const size_t base = (size_t(slot) * size_t(n_head_kv) + size_t(kv_h)) * 32u + size_t(u);
            sk[idx] = __ldg(kc_u2 + base);
            sv[idx] = __ldg(vc_u2 + base);
        }
        __syncthreads();

        if (active) {
            const bool full_valid = (k0 >= my_k_start) && (k0 + k_tile - 1 <= my_q_pos);
            const int j_beg = full_valid ? 0 : max(0, my_k_start - k0);
            const int j_end = full_valid ? k_tile : min(k_tile, my_q_pos - k0 + 1);
            if (j_beg < j_end) {
                float m_tile = -FLT_MAX;
                for (int j = j_beg; j < j_end; ++j) {
                    const uint2 kraw = sk[j * 32 + lane];
                    const __nv_bfloat162 * k2 = reinterpret_cast<const __nv_bfloat162 *>(&kraw);
                    const float2 kf0 = __bfloat1622float2(k2[0]);
                    const float2 kf1 = __bfloat1622float2(k2[1]);
                    const float dot = qv[0] * kf0.x + qv[1] * kf0.y + qv[2] * kf1.x + qv[3] * kf1.y;
                    const float score = warp_sum(dot) * scale;
                    if (lane == 0) {
                        ss[warp][j] = score;
                    }
                    m_tile = fmaxf(m_tile, score);
                }
                __syncwarp();

                const float m_new = fmaxf(m, m_tile);
                const float alpha = (l > 0.0f) ? __expf(m - m_new) : 0.0f;
                l *= alpha;
                acc[0] *= alpha;
                acc[1] *= alpha;
                acc[2] *= alpha;
                acc[3] *= alpha;
                m = m_new;

                for (int j = j_beg; j < j_end; ++j) {
                    const float beta = __expf(ss[warp][j] - m_new);
                    l += beta;
                    const uint2 vraw = sv[j * 32 + lane];
                    const __nv_bfloat162 * v2 = reinterpret_cast<const __nv_bfloat162 *>(&vraw);
                    const float2 vf0 = __bfloat1622float2(v2[0]);
                    const float2 vf1 = __bfloat1622float2(v2[1]);
                    acc[0] += beta * vf0.x;
                    acc[1] += beta * vf0.y;
                    acc[2] += beta * vf1.x;
                    acc[3] += beta * vf1.y;
                }
            }
        }
        __syncthreads();
    }

    if (!active) {
        return;
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const bf16 * gr = gate + size_t(row) * gate_stride + size_t(h) * 128u;
    const uint2 graw = reinterpret_cast<const uint2 *>(gr)[lane];
    const __nv_bfloat162 * g2 = reinterpret_cast<const __nv_bfloat162 *>(&graw);
    const float2 gf0 = __bfloat1622float2(g2[0]);
    const float2 gf1 = __bfloat1622float2(g2[1]);
    const float gv[4] = {gf0.x, gf0.y, gf1.x, gf1.y};

    float gated[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a_bf16 = __bfloat162float(__float2bfloat16_rn(acc[j] * inv_l));
        const float sig = 1.0f / (1.0f + expf(-gv[j]));
        gated[j] = __bfloat162float(__float2bfloat16_rn(a_bf16 * sig));
    }

    const size_t out_off = (size_t(row) * size_t(n_head) + size_t(h)) * 128u;
    if constexpr (MODE == PrepOut::Bf16) {
        uint2 outv;
        __nv_bfloat162 * o2 = reinterpret_cast<__nv_bfloat162 *>(&outv);
        o2[0] = __floats2bfloat162_rn(gated[0], gated[1]);
        o2[1] = __floats2bfloat162_rn(gated[2], gated[3]);
        reinterpret_cast<uint2 *>(static_cast<bf16 *>(out) + out_off)[lane] = outv;
    } else if constexpr (MODE == PrepOut::F16Plain) {
        uint2 outv;
        __half2 * o2 = reinterpret_cast<__half2 *>(&outv);
        o2[0] = __floats2half2_rn(gated[0], gated[1]);
        o2[1] = __floats2half2_rn(gated[2], gated[3]);
        reinterpret_cast<uint2 *>(static_cast<__half *>(out) + out_off)[lane] = outv;
    } else if constexpr (MODE == PrepOut::F16Tq4Rot128) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = gated[j] * muse_tq4_sign(4 * lane + j);
        }
        float a = v[0], b = v[1];
        v[0] = a + b;
        v[1] = a - b;
        a = v[2];
        b = v[3];
        v[2] = a + b;
        v[3] = a - b;
        a = v[0];
        b = v[2];
        v[0] = a + b;
        v[2] = a - b;
        a = v[1];
        b = v[3];
        v[1] = a + b;
        v[3] = a - b;
#pragma unroll
        for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float other = __shfl_xor_sync(0xffffffffu, v[j], m);
                v[j] = (lane & m) ? (other - v[j]) : (v[j] + other);
            }
        }
        uint2 outv;
        __half2 * o2 = reinterpret_cast<__half2 *>(&outv);
        o2[0] = __floats2half2_rn(v[0] * 0.08838834764831845f, v[1] * 0.08838834764831845f);
        o2[1] = __floats2half2_rn(v[2] * 0.08838834764831845f, v[3] * 0.08838834764831845f);
        reinterpret_cast<uint2 *>(static_cast<__half *>(out) + out_off)[lane] = outv;
    } else {
        float (*sm_warp)[128] = reinterpret_cast<float (*)[128]>(sk);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sm_warp[warp][4 * lane + j] = gated[j];
        }
        __syncwarp();
        __half * yh = static_cast<__half *>(out) + out_off;
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            const int d = blk * 32 + lane;
            const float r = muse_wht32(sm_warp[warp][d] * kMuseTq3Signs[lane], lane);
            yh[d] = __float2half_rn(r);
        }
    }
}

#include "muse_attn_tc.cuh"
#include "muse_attn_tc_volta.cuh"

// Warp-GQA split-K decode attention (HD == 128; rows >= 1 via blockIdx.z).
// Grid: dim3(n_splits, n_head_kv * gqa_chunks, rows), blockDim.x = min(gqa, 16) * 32.
__global__ void __launch_bounds__(512) muse_attn_decode_split_hd128_k(
    const bf16 * __restrict__ q,
    const bf16 * __restrict__ kc,
    const bf16 * __restrict__ vc,
    float * __restrict__ part,
    const int * __restrict__ dpos,
    int n_head,
    int n_head_kv,
    int gqa_chunks,
    int n_splits,
    float scale,
    int window,
    int ring,
    const int * __restrict__ tree_dep = nullptr,
    const uint16_t * __restrict__ tree_anc = nullptr,
    const int32_t * __restrict__ picks = nullptr,
    int pick_width = 0,
    uint32_t row_mask = 0xffffffffu
) {
    const int split_id = int(blockIdx.x);
    const int kv_chunk = int(blockIdx.y);
    const int kv_h = kv_chunk / gqa_chunks;
    const int gqa = n_head / n_head_kv;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int h_local = (kv_chunk % gqa_chunks) * 16 + warp;
    if (h_local >= gqa) {
        return;
    }
    const int h = kv_h * gqa + h_local;
    const int row = int(blockIdx.z);
    if (picks && row_mask != 0xffffffffu && (row >= 32 || !((row_mask >> row) & 1u))) {
        return;
    }

    const int eff_window = picks ? 0 : window;
    const int eff_ring = picks ? 0 : ring;
    const int * eff_tdep = picks ? nullptr : tree_dep;
    const uint16_t * eff_tanc = picks ? nullptr : tree_anc;
    const int32_t * row_picks = picks ? (picks + size_t(row) * size_t(pick_width)) : nullptr;

    const int base_pos = picks ? (pick_width - 1) : *dpos;
    const int q_pos = picks ? (pick_width - 1) : (base_pos + row);
    const int rope_qpos = picks ? (pick_width - 1) : (base_pos + (eff_tdep ? eff_tdep[row] : row));
    const uint16_t tree_mask = eff_tanc ? eff_tanc[row] : 0xffffu;
    const int k_start = (eff_window > 0 && rope_qpos + 1 > eff_window) ? (rope_qpos + 1 - eff_window) : 0;
    const int k_end = picks ? pick_width : (q_pos + 1);
    const int k_len = k_end - k_start;
    const int chunk = (k_len + n_splits - 1) / n_splits;
    const int s_beg = k_start + split_id * chunk;
    const int s_end = min(k_end, s_beg + chunk);

    float * rec = part + ((size_t(row) * size_t(n_head) + size_t(h)) * size_t(n_splits) + size_t(split_id)) * size_t(kAttnDecodeSplitStride);
    if (s_beg >= s_end) {
        if (lane == 0) {
            rec[0] = -FLT_MAX;
            rec[1] = 0.0f;
        }
        return;
    }

    const uint2 qraw = reinterpret_cast<const uint2 *>(q + (size_t(row) * size_t(n_head) + size_t(h)) * 128u)[lane];
    const __nv_bfloat162 * q2 = reinterpret_cast<const __nv_bfloat162 *>(&qraw);
    const float2 qf0 = __bfloat1622float2(q2[0]);
    const float2 qf1 = __bfloat1622float2(q2[1]);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    float m = -FLT_MAX;
    float l = 0.0f;

    const uint2 * kc_u2 = reinterpret_cast<const uint2 *>(kc);
    const uint2 * vc_u2 = reinterpret_cast<const uint2 *>(vc);

    int kpos = s_beg;
    for (; kpos + 3 < s_end && (!eff_tanc || kpos + 3 < base_pos); kpos += 4) {
        const int slot0 = row_picks ? __ldg(row_picks + kpos + 0) : ((eff_ring > 0) ? ((kpos + 0) % eff_ring) : (kpos + 0));
        const int slot1 = row_picks ? __ldg(row_picks + kpos + 1) : ((eff_ring > 0) ? ((kpos + 1) % eff_ring) : (kpos + 1));
        const int slot2 = row_picks ? __ldg(row_picks + kpos + 2) : ((eff_ring > 0) ? ((kpos + 2) % eff_ring) : (kpos + 2));
        const int slot3 = row_picks ? __ldg(row_picks + kpos + 3) : ((eff_ring > 0) ? ((kpos + 3) % eff_ring) : (kpos + 3));

        const size_t b0 = (size_t(slot0) * size_t(n_head_kv) + size_t(kv_h)) * 32u + size_t(lane);
        const size_t b1 = (size_t(slot1) * size_t(n_head_kv) + size_t(kv_h)) * 32u + size_t(lane);
        const size_t b2 = (size_t(slot2) * size_t(n_head_kv) + size_t(kv_h)) * 32u + size_t(lane);
        const size_t b3 = (size_t(slot3) * size_t(n_head_kv) + size_t(kv_h)) * 32u + size_t(lane);

        const uint2 kr0 = __ldg(kc_u2 + b0);
        const uint2 kr1 = __ldg(kc_u2 + b1);
        const uint2 kr2 = __ldg(kc_u2 + b2);
        const uint2 kr3 = __ldg(kc_u2 + b3);

        const uint2 vr0 = __ldg(vc_u2 + b0);
        const uint2 vr1 = __ldg(vc_u2 + b1);
        const uint2 vr2 = __ldg(vc_u2 + b2);
        const uint2 vr3 = __ldg(vc_u2 + b3);

        float sc[4];
        const uint2 krs[4] = {kr0, kr1, kr2, kr3};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const __nv_bfloat162 * k2 = reinterpret_cast<const __nv_bfloat162 *>(&krs[u]);
            const float2 kf0 = __bfloat1622float2(k2[0]);
            const float2 kf1 = __bfloat1622float2(k2[1]);
            const float dot = qf0.x * kf0.x + qf0.y * kf0.y + qf1.x * kf1.x + qf1.y * kf1.y;
            sc[u] = warp_sum(dot) * scale;
        }

        const float m_blk = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
        const float m_new = fmaxf(m, m_blk);
        const float alpha = (l > 0.0f) ? __expf(m - m_new) : 0.0f;
        const float bt0 = __expf(sc[0] - m_new);
        const float bt1 = __expf(sc[1] - m_new);
        const float bt2 = __expf(sc[2] - m_new);
        const float bt3 = __expf(sc[3] - m_new);
        l = l * alpha + (bt0 + bt1 + bt2 + bt3);
        m = m_new;

        acc0 *= alpha;
        acc1 *= alpha;
        acc2 *= alpha;
        acc3 *= alpha;

        const uint2 vrs[4] = {vr0, vr1, vr2, vr3};
        const float bts[4] = {bt0, bt1, bt2, bt3};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const __nv_bfloat162 * v2 = reinterpret_cast<const __nv_bfloat162 *>(&vrs[u]);
            const float2 vf0 = __bfloat1622float2(v2[0]);
            const float2 vf1 = __bfloat1622float2(v2[1]);
            acc0 += bts[u] * vf0.x;
            acc1 += bts[u] * vf0.y;
            acc2 += bts[u] * vf1.x;
            acc3 += bts[u] * vf1.y;
        }
    }

    for (; kpos < s_end; ++kpos) {
        if (eff_tanc && kpos >= base_pos && !((tree_mask >> (kpos - base_pos)) & 1u)) {
            continue;
        }
        const int slot = row_picks ? __ldg(row_picks + kpos) : ((eff_ring > 0) ? (kpos % eff_ring) : kpos);
        const size_t base = (size_t(slot) * size_t(n_head_kv) + size_t(kv_h)) * 32u + size_t(lane);

        const uint2 kraw = __ldg(kc_u2 + base);
        const __nv_bfloat162 * k2 = reinterpret_cast<const __nv_bfloat162 *>(&kraw);
        const float2 kf0 = __bfloat1622float2(k2[0]);
        const float2 kf1 = __bfloat1622float2(k2[1]);
        const float dot = qf0.x * kf0.x + qf0.y * kf0.y + qf1.x * kf1.x + qf1.y * kf1.y;
        const float score = warp_sum(dot) * scale;

        const float m_new = fmaxf(m, score);
        const float alpha = (l > 0.0f) ? __expf(m - m_new) : 0.0f;
        const float beta = __expf(score - m_new);
        l = l * alpha + beta;
        m = m_new;

        const uint2 vraw = __ldg(vc_u2 + base);
        const __nv_bfloat162 * v2 = reinterpret_cast<const __nv_bfloat162 *>(&vraw);
        const float2 vf0 = __bfloat1622float2(v2[0]);
        const float2 vf1 = __bfloat1622float2(v2[1]);
        acc0 = acc0 * alpha + beta * vf0.x;
        acc1 = acc1 * alpha + beta * vf0.y;
        acc2 = acc2 * alpha + beta * vf1.x;
        acc3 = acc3 * alpha + beta * vf1.y;
    }

    if (lane == 0) {
        rec[0] = m;
        rec[1] = l;
    }
    *reinterpret_cast<float4 *>(rec + 4 + 4 * lane) = make_float4(acc0, acc1, acc2, acc3);
}

// Fast 128-thread float4-vectorized split-K merge + sigmoid gate for Bf16 / F16Plain (4x fewer threads & loads).
template <bool IS_BF16>
__global__ void __launch_bounds__(128) muse_attn_decode_merge_gate_plain_hd128_k(
    const float * __restrict__ part,
    const bf16 * __restrict__ gate,
    size_t gate_stride,
    void * __restrict__ out,
    int n_head,
    int n_splits,
    uint32_t row_mask = 0xffffffffu
) {
    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ alignas(16) float sm_acc[4][128];

    const int h = int(blockIdx.x);
    const int row = int(blockIdx.y);
    if (row_mask != 0xffffffffu && (row >= 32 || !((row_mask >> row) & 1u))) {
        return;
    }
    const int d4 = int(threadIdx.x);  // 0..31 -> d0 = 4 * d4
    const int p = int(threadIdx.y);   // 0..3
    const float * h_part = part + (size_t(row) * size_t(n_head) + size_t(h)) * size_t(n_splits) * size_t(kAttnDecodeSplitStride);

    float m = -FLT_MAX;
    float l = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = p; s < n_splits; s += 4) {
        const float * rec = h_part + size_t(s) * size_t(kAttnDecodeSplitStride);
        const float li = __ldg(rec + 1);
        if (li <= 0.0f) continue;
        const float mi = __ldg(rec);
        const float m_new = fmaxf(m, mi);
        const float alpha = (l > 0.0f) ? __expf(m - m_new) : 0.0f;
        const float beta = __expf(mi - m_new);
        const float4 v = __ldg(reinterpret_cast<const float4 *>(rec + 4 + 4 * d4));
        acc.x = acc.x * alpha + beta * v.x;
        acc.y = acc.y * alpha + beta * v.y;
        acc.z = acc.z * alpha + beta * v.z;
        acc.w = acc.w * alpha + beta * v.w;
        l = l * alpha + beta * li;
        m = m_new;
    }

    if (d4 == 0) {
        sm_m[p] = m;
        sm_l[p] = l;
    }
    *reinterpret_cast<float4 *>(&sm_acc[p][4 * d4]) = acc;
    __syncthreads();

    if (p != 0) return;

    float gm = -FLT_MAX;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (sm_l[q] > 0.0f) gm = fmaxf(gm, sm_m[q]);
    }
    float gl = 0.0f;
    float4 gacc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float lq = sm_l[q];
        if (lq > 0.0f) {
            const float w = __expf(sm_m[q] - gm);
            gl += w * lq;
            const float4 sq = *reinterpret_cast<const float4 *>(&sm_acc[q][4 * d4]);
            gacc.x += w * sq.x;
            gacc.y += w * sq.y;
            gacc.z += w * sq.z;
            gacc.w += w * sq.w;
        }
    }

    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    const size_t idx0 = (size_t(row) * size_t(n_head) + size_t(h)) * 128u + size_t(4 * d4);
    const size_t g0 = size_t(row) * gate_stride + size_t(h) * 128u + size_t(4 * d4);
    const uint2 gv = __ldg(reinterpret_cast<const uint2 *>(gate + g0));
    const bf16 * gb = reinterpret_cast<const bf16 *>(&gv);
    const float gs[4] = {gacc.x, gacc.y, gacc.z, gacc.w};
    uint2 out_u2{};
    if constexpr (IS_BF16) {
        bf16 * ob = reinterpret_cast<bf16 *>(&out_u2);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = __bfloat162float(__float2bfloat16_rn(gs[j] * inv_l));
            const float sig = 1.0f / (1.0f + expf(-__bfloat162float(gb[j])));
            ob[j] = __float2bfloat16_rn(a * sig);
        }
        *reinterpret_cast<uint2 *>(static_cast<bf16 *>(out) + idx0) = out_u2;
    } else {
        __half * oh = reinterpret_cast<__half *>(&out_u2);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = __bfloat162float(__float2bfloat16_rn(gs[j] * inv_l));
            const float sig = 1.0f / (1.0f + expf(-__bfloat162float(gb[j])));
            oh[j] = __float2half_rn(__bfloat162float(__float2bfloat16_rn(a * sig)));
        }
        *reinterpret_cast<uint2 *>(static_cast<__half *>(out) + idx0) = out_u2;
    }
}

// Merges split-K partials in 4 parallel slices, applies sigmoid(gate), and outputs PrepOut directly for o_proj.
// Grid: n_head CTAs, blockDim = dim3(128, 4) (512 threads).
template <PrepOut MODE>
__global__ void __launch_bounds__(512) muse_attn_decode_merge_gate_hd128_k(
    const float * __restrict__ part,
    const bf16 * __restrict__ gate,
    size_t gate_stride,
    void * __restrict__ out,
    int n_head,
    int n_splits,
    uint32_t row_mask = 0xffffffffu
) {
    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_acc[4][128];

    const int h = int(blockIdx.x);
    const int row = int(blockIdx.y);
    if (row_mask != 0xffffffffu && (row >= 32 || !((row_mask >> row) & 1u))) {
        return;
    }
    const int d = int(threadIdx.x);
    const int p = int(threadIdx.y);
    const float * h_part = part + (size_t(row) * size_t(n_head) + size_t(h)) * size_t(n_splits) * size_t(kAttnDecodeSplitStride);

    float m = -FLT_MAX;
    float l = 0.0f;
    float acc = 0.0f;
    for (int s = p; s < n_splits; s += 4) {
        const float * rec = h_part + size_t(s) * size_t(kAttnDecodeSplitStride);
        const float li = __ldg(rec + 1);
        if (li <= 0.0f) {
            continue;
        }
        const float mi = __ldg(rec);
        const float m_new = fmaxf(m, mi);
        const float alpha = (l > 0.0f) ? __expf(m - m_new) : 0.0f;
        const float beta = __expf(mi - m_new);
        acc = acc * alpha + beta * __ldg(rec + 4 + d);
        l = l * alpha + beta * li;
        m = m_new;
    }

    if (d == 0) {
        sm_m[p] = m;
        sm_l[p] = l;
    }
    sm_acc[p][d] = acc;
    __syncthreads();

    if constexpr (MODE != PrepOut::F16Tq4Rot128) {
        if (p != 0) {
            return;
        }
    }

    float tq4_v = 0.0f;
    const size_t idx = size_t(row) * size_t(n_head) * 128u + size_t(h) * 128u + size_t(d);
    const size_t g_idx = size_t(row) * gate_stride + size_t(h) * 128u + size_t(d);
    if (p == 0) {
        float gm = -FLT_MAX;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (sm_l[q] > 0.0f) {
                gm = fmaxf(gm, sm_m[q]);
            }
        }
        float gl = 0.0f;
        float gacc = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float lq = sm_l[q];
            if (lq > 0.0f) {
                const float w = __expf(sm_m[q] - gm);
                gl += w * lq;
                gacc += w * sm_acc[q][d];
            }
        }

        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        const float a_bf16 = __bfloat162float(__float2bfloat16_rn(gacc * inv_l));
        const float g = __bfloat162float(gate[g_idx]);
        const float sig = 1.0f / (1.0f + expf(-g));
        if constexpr (MODE == PrepOut::F16Tq4Rot128) {
            tq4_v = __bfloat162float(__float2bfloat16_rn(a_bf16 * sig)) * muse_tq4_sign(d);
#pragma unroll
            for (int s = 1; s < 32; s <<= 1) {
                const float o = __shfl_xor_sync(0xffffffffu, tq4_v, s);
                tq4_v = (d & s) ? (o - tq4_v) : (tq4_v + o);
            }
            sm_acc[0][d] = tq4_v;
        } else {
            emit_prep_elem<MODE>(out, idx, a_bf16 * sig, d & 31);
        }
    }
    if constexpr (MODE == PrepOut::F16Tq4Rot128) {
        __syncthreads();
        if (p == 0) {
            tq4_v = (d & 32) ? (sm_acc[0][d ^ 32] - tq4_v) : (tq4_v + sm_acc[0][d ^ 32]);
            sm_acc[1][d] = tq4_v;
        }
        __syncthreads();
        if (p == 0) {
            tq4_v = (d & 64) ? (sm_acc[1][d ^ 64] - tq4_v) : (tq4_v + sm_acc[1][d ^ 64]);
            static_cast<__half *>(out)[idx] = __float2half_rn(tq4_v * 0.08838834764831845f);
        }
    }
}

__global__ void muse_attn_sigmoid_gate_k(const bf16 * attn_out, const bf16 * gate, bf16 * y, size_t n) {
    const size_t i = size_t(blockIdx.x) * size_t(blockDim.x) + threadIdx.x;
    if (i < n) {
        const float g = __bfloat162float(gate[i]);
        const float sig = 1.0f / (1.0f + expf(-g));
        y[i] = __float2bfloat16_rn(__bfloat162float(attn_out[i]) * sig);
    }
}

__global__ void __launch_bounds__(256) muse_post_resid_only_k(
    const bf16 * __restrict__ pr,
    const float * __restrict__ post_w,
    float post_eps,
    float post_offset,
    bf16 * __restrict__ x,
    int n
) {
    __shared__ float smem[8];
    const size_t base = size_t(blockIdx.x) * size_t(n);
    const bf16 * prr = pr + base;
    bf16 * xr = x + base;

    if (n <= 8192) {
        float cache[32];
        float sum = 0.0f;
        int c = 0;
        for (int i = threadIdx.x; i < n; i += 256) {
            const float a = __bfloat162float(prr[i]);
            cache[c++] = a;
            sum += a * a;
        }
        const float inv = rsqrtf(block_sum_256(sum, smem) / float(n) + post_eps);
        c = 0;
        for (int i = threadIdx.x; i < n; i += 256) {
            const bf16 po = __float2bfloat16_rn((post_w[i] + post_offset) * (cache[c++] * inv));
            xr[i] = __float2bfloat16_rn(__bfloat162float(xr[i]) + __bfloat162float(po));
        }
        return;
    }

    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) {
        const float a = __bfloat162float(prr[i]);
        sum += a * a;
    }
    const float inv = rsqrtf(block_sum_256(sum, smem) / float(n) + post_eps);
    for (int i = threadIdx.x; i < n; i += 256) {
        const bf16 po = __float2bfloat16_rn((post_w[i] + post_offset) * (__bfloat162float(prr[i]) * inv));
        xr[i] = __float2bfloat16_rn(__bfloat162float(xr[i]) + __bfloat162float(po));
    }
}

template <PrepOut MODE>
__global__ void __launch_bounds__(256) muse_post_resid_prenorm_prep_k(
    const bf16 * __restrict__ pr,
    const float * __restrict__ post_w,
    float post_eps,
    float post_offset,
    bf16 * __restrict__ x,
    const float * __restrict__ next_w,
    float next_eps,
    float next_offset,
    void * __restrict__ next_out,
    int n
) {
    __shared__ float smem[8];
    __shared__ float sm_rot[MODE == PrepOut::F16Tq4Rot128 ? 512 : 1];
    const size_t base = size_t(blockIdx.x) * size_t(n);
    const bf16 * prr = pr + base;
    bf16 * xr = x + base;
    const int lane = threadIdx.x & 31;

    if (n <= 8192) {
        float cache[32];
        float sum_pr = 0.0f;
        int c = 0;
        for (int i = threadIdx.x; i < n; i += 256) {
            const float a = __bfloat162float(prr[i]);
            cache[c++] = a;
            sum_pr += a * a;
        }
        const float inv_post = rsqrtf(block_sum_256(sum_pr, smem) / float(n) + post_eps);

        float sum_x = 0.0f;
        c = 0;
        for (int i = threadIdx.x; i < n; i += 256) {
            const bf16 po = __float2bfloat16_rn((post_w[i] + post_offset) * (cache[c] * inv_post));
            const bf16 x_new = __float2bfloat16_rn(__bfloat162float(xr[i]) + __bfloat162float(po));
            xr[i] = x_new;
            const float xn = __bfloat162float(x_new);
            cache[c++] = xn;
            sum_x += xn * xn;
        }
        const float inv_next = rsqrtf(block_sum_256(sum_x, smem) / float(n) + next_eps);

        c = 0;
        if constexpr (MODE == PrepOut::F16Tq4Rot128) {
            for (int i0 = 0; i0 < n; i0 += 256) {
                const int i = i0 + int(threadIdx.x);
                const float scaled = (i < n) ? ((next_w[i] + next_offset) * (cache[c++] * inv_next)) : 0.0f;
                emit_prep_tq4_256(static_cast<__half *>(next_out), base, i0, n, scaled, sm_rot);
            }
        } else {
            for (int i = threadIdx.x; i < n; i += 256) {
                const float scaled = (next_w[i] + next_offset) * (cache[c++] * inv_next);
                emit_prep_elem<MODE>(next_out, base + size_t(i), scaled, lane);
            }
        }
        return;
    }

    float sum_pr = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) {
        const float a = __bfloat162float(prr[i]);
        sum_pr += a * a;
    }
    const float inv_post = rsqrtf(block_sum_256(sum_pr, smem) / float(n) + post_eps);

    float sum_x = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) {
        const bf16 po = __float2bfloat16_rn((post_w[i] + post_offset) * (__bfloat162float(prr[i]) * inv_post));
        const bf16 x_new = __float2bfloat16_rn(__bfloat162float(xr[i]) + __bfloat162float(po));
        xr[i] = x_new;
        const float xn = __bfloat162float(x_new);
        sum_x += xn * xn;
    }
    const float inv_next = rsqrtf(block_sum_256(sum_x, smem) / float(n) + next_eps);

    if constexpr (MODE == PrepOut::F16Tq4Rot128) {
        for (int i0 = 0; i0 < n; i0 += 256) {
            const int i = i0 + int(threadIdx.x);
            const float scaled = (i < n) ? ((next_w[i] + next_offset) * (__bfloat162float(xr[i]) * inv_next)) : 0.0f;
            emit_prep_tq4_256(static_cast<__half *>(next_out), base, i0, n, scaled, sm_rot);
        }
    } else {
        for (int i = threadIdx.x; i < n; i += 256) {
            const float scaled = (next_w[i] + next_offset) * (__bfloat162float(xr[i]) * inv_next);
            emit_prep_elem<MODE>(next_out, base + size_t(i), scaled, lane);
        }
    }
}

__global__ void muse_swiglu_k(const bf16 * g, const bf16 * u, bf16 * y, size_t n) {
    const size_t i = size_t(blockIdx.x) * size_t(blockDim.x) + threadIdx.x;
    if (i < n) {
        const float a = __bfloat162float(g[i]);
        const float silu = a / (1.0f + expf(-a));
        y[i] = __float2bfloat16_rn(silu * __bfloat162float(u[i]));
    }
}

template <PrepOut MODE>
__global__ void __launch_bounds__(256) muse_swiglu_prep_k(
    const bf16 * __restrict__ gate_in,
    const bf16 * __restrict__ up_in,
    size_t in_stride,
    void * __restrict__ out,
    int ff
) {
    __shared__ float sm_rot[MODE == PrepOut::F16Tq4Rot128 ? 512 : 1];
    const int row = int(blockIdx.y);
    const int i0 = int(blockIdx.x) * 256;
    const int i = i0 + int(threadIdx.x);
    if constexpr (MODE == PrepOut::F16Tq3Rot32) {
        const int warp_base = i0 + (int(threadIdx.x) & ~31);
        if (warp_base >= ff) {
            return;
        }
    } else if constexpr (MODE != PrepOut::F16Tq4Rot128) {
        if (i >= ff) {
            return;
        }
    }
    float val = 0.0f;
    if (i < ff) {
        const size_t in_off = size_t(row) * in_stride + size_t(i);
        const float a = __bfloat162float(gate_in[in_off]);
        const float u = __bfloat162float(up_in[in_off]);
        const float silu = a / (1.0f + expf(-a));
        val = silu * u;
    }
    if constexpr (MODE == PrepOut::F16Tq4Rot128) {
        emit_prep_tq4_256(static_cast<__half *>(out), size_t(row) * size_t(ff), i0, ff, val, sm_rot);
    } else {
        emit_prep_elem<MODE>(out, size_t(row) * size_t(ff) + size_t(i), val, int(threadIdx.x) & 31);
    }
}

__global__ void muse_residual_add_k(bf16 * x, const bf16 * y, size_t n) {
    const size_t i = size_t(blockIdx.x) * size_t(blockDim.x) + threadIdx.x;
    if (i < n) {
        x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + __bfloat162float(y[i]));
    }
}

__global__ void muse_norm_preserving_residual_k(const bf16 * stream, const bf16 * branch, const bf16 * alpha,
                                                const bf16 * beta, bf16 * out, int hidden) {
    const int r = blockIdx.y;
    const size_t base = size_t(r) * size_t(hidden);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hidden; i += gridDim.x * blockDim.x) {
        const float s = __bfloat162float(stream[base + i]) * __bfloat162float(alpha[i]);
        const float b = __bfloat162float(branch[base + i]) * __bfloat162float(beta[i]);
        out[base + i] = __float2bfloat16_rn(s + b);
    }
}

__global__ void muse_logit_scale_softcap_k(float * logits, size_t n, float logit_scale, float softcap) {
    const size_t i = size_t(blockIdx.x) * size_t(blockDim.x) + threadIdx.x;
    if (i < n) {
        float v = logits[i] * logit_scale;
        if (softcap > 0.0f) {
            v = softcap * tanhf(v / softcap);
        }
        logits[i] = v;
    }
}

__global__ void __launch_bounds__(256) muse_logit_scale_softcap_argmax1_k(
    float * __restrict__ logits,
    size_t n,
    float logit_scale,
    float softcap,
    float * __restrict__ part_v,
    uint32_t * __restrict__ part_i
) {
    __shared__ float smem_v[8];
    __shared__ uint32_t smem_i[8];

    float best_v = -FLT_MAX;
    uint32_t best_i = 0xffffffffu;
    const size_t stride = size_t(gridDim.x) * 256u;
    for (size_t i = size_t(blockIdx.x) * 256u + size_t(threadIdx.x); i < n; i += stride) {
        float v = logits[i] * logit_scale;
        if (softcap > 0.0f) {
            v = softcap * tanhf(v / softcap);
        }
        logits[i] = v;
        const uint32_t ui = uint32_t(i);
        if (v > best_v || (v == best_v && ui < best_i)) {
            best_v = v;
            best_i = ui;
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    if (lane == 0) {
        smem_v[warp] = best_v;
        smem_i[warp] = best_i;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float gv = smem_v[0];
        uint32_t gi = smem_i[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float wv = smem_v[w];
            const uint32_t wi = smem_i[w];
            if (wv > gv || (wv == gv && wi < gi)) {
                gv = wv;
                gi = wi;
            }
        }
        part_v[blockIdx.x] = gv;
        part_i[blockIdx.x] = gi;
    }
}

__global__ void __launch_bounds__(256) muse_argmax2_k(
    const float * __restrict__ part_v,
    const uint32_t * __restrict__ part_i,
    uint32_t * __restrict__ out_amax
) {
    __shared__ float smem_v[8];
    __shared__ uint32_t smem_i[8];

    float best_v = part_v[threadIdx.x];
    uint32_t best_i = part_i[threadIdx.x];

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    if (lane == 0) {
        smem_v[warp] = best_v;
        smem_i[warp] = best_i;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float gv = smem_v[0];
        uint32_t gi = smem_i[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float wv = smem_v[w];
            const uint32_t wi = smem_i[w];
            if (wv > gv || (wv == gv && wi < gi)) {
                gv = wv;
                gi = wi;
            }
        }
        *out_amax = (gi == 0xffffffffu) ? 0u : gi;
    }
}

__global__ void muse_to_f16_vec8_k(const uint4 * __restrict__ x, uint4 * __restrict__ y, size_t nvec) {
    const size_t i = size_t(blockIdx.x) * size_t(blockDim.x) + threadIdx.x;
    if (i < nvec) {
        const uint4 xv = x[i];
        const __nv_bfloat162 * x2 = reinterpret_cast<const __nv_bfloat162 *>(&xv);
        uint4 yv;
        __half2 * y2 = reinterpret_cast<__half2 *>(&yv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(x2[j]);
            y2[j] = __floats2half2_rn(f.x, f.y);
        }
        y[i] = yv;
    }
}

__global__ void muse_from_f16_vec8_k(const uint4 * __restrict__ x, uint4 * __restrict__ y, size_t nvec) {
    const size_t i = size_t(blockIdx.x) * size_t(blockDim.x) + threadIdx.x;
    if (i < nvec) {
        const uint4 xv = x[i];
        const __half2 * x2 = reinterpret_cast<const __half2 *>(&xv);
        uint4 yv;
        __nv_bfloat162 * y2 = reinterpret_cast<__nv_bfloat162 *>(&yv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(x2[j]);
            y2[j] = __floats2bfloat162_rn(f.x, f.y);
        }
        y[i] = yv;
    }
}

__global__ void muse_to_f16_k(const bf16 * x, __half * y, size_t n) {
    const size_t i = size_t(blockIdx.x) * size_t(blockDim.x) + threadIdx.x;
    if (i < n) {
        y[i] = __float2half_rn(__bfloat162float(x[i]));
    }
}

__global__ void muse_from_f16_k(const __half * x, bf16 * y, size_t n) {
    const size_t i = size_t(blockIdx.x) * size_t(blockDim.x) + threadIdx.x;
    if (i < n) {
        y[i] = __float2bfloat16_rn(__half2float(x[i]));
    }
}

__global__ void muse_to_f32_k(const bf16 * x, float * y, size_t n) {
    const size_t i = size_t(blockIdx.x) * size_t(blockDim.x) + threadIdx.x;
    if (i < n) {
        y[i] = __bfloat162float(x[i]);
    }
}

#include "muse_norm_multicta.cuh"

}  // namespace

namespace tqllm_muse {

void gather(const bf16 * table, const uint32_t * tokens, bf16 * y, int rows, int hidden, cudaStream_t s) {
    muse_gather_k<<<dim3((hidden + 255) / 256, rows), 256, 0, s>>>(table, tokens, y, hidden);
}

void rms_scaleless(const bf16 * x, bf16 * y, int rows, int n, float eps, cudaStream_t s) {
    muse_rms_scaleless_k<<<rows, 256, 0, s>>>(x, y, n, eps);
}

void rms_centered(const bf16 * x, const float * w, bf16 * y, int rows, int n, float eps, float offset, cudaStream_t s) {
    muse_rms_centered_k<<<rows, 256, 0, s>>>(x, w, y, n, eps, offset);
}

void rms_scaleless_and_prenorm(bf16 * x, const float * attn_norm_w, void * prenorm_out,
                               int rows, int n, float eps, float offset, PrepOut mode, cudaStream_t s,
                               float * part, size_t part_floats) {
    if (rows <= 0 || n <= 0) {
        return;
    }
    const int n_splits = norm_multi_cta_splits(rows, n, part, part_floats);
    if (n_splits > 1) {
        const dim3 grid{unsigned(n_splits), unsigned(rows), 1u};
        muse_norm_sum_sq_part_k<<<grid, 128, 0, s>>>(x, part, n);
        muse_rms_scaleless_update_part_k<<<grid, 128, 0, s>>>(x, part, n, eps);
        launch_prenorm_prep_from_part(x, attn_norm_w, part, prenorm_out, rows, n, n_splits, eps, offset, mode, s);
        return;
    }
    switch (mode) {
        case PrepOut::Bf16:
            muse_rms_scaleless_and_prenorm_k<PrepOut::Bf16><<<rows, 256, 0, s>>>(
                x, attn_norm_w, prenorm_out, n, eps, offset);
            break;
        case PrepOut::F16Plain:
            muse_rms_scaleless_and_prenorm_k<PrepOut::F16Plain><<<rows, 256, 0, s>>>(
                x, attn_norm_w, prenorm_out, n, eps, offset);
            break;
        case PrepOut::F16Tq3Rot32:
            muse_rms_scaleless_and_prenorm_k<PrepOut::F16Tq3Rot32><<<rows, 256, 0, s>>>(
                x, attn_norm_w, prenorm_out, n, eps, offset);
            break;
        case PrepOut::F16Tq4Rot128:
            muse_rms_scaleless_and_prenorm_k<PrepOut::F16Tq4Rot128><<<rows, 256, 0, s>>>(
                x, attn_norm_w, prenorm_out, n, eps, offset);
            break;
    }
}

void rms_centered_prep(const bf16 * x, const float * w, void * out,
                       int rows, int n, float eps, float offset, PrepOut mode, cudaStream_t s) {
    switch (mode) {
        case PrepOut::Bf16:
            muse_rms_centered_prep_k<PrepOut::Bf16><<<rows, 256, 0, s>>>(x, w, out, n, eps, offset);
            break;
        case PrepOut::F16Plain:
            muse_rms_centered_prep_k<PrepOut::F16Plain><<<rows, 256, 0, s>>>(x, w, out, n, eps, offset);
            break;
        case PrepOut::F16Tq3Rot32:
            muse_rms_centered_prep_k<PrepOut::F16Tq3Rot32><<<rows, 256, 0, s>>>(x, w, out, n, eps, offset);
            break;
        case PrepOut::F16Tq4Rot128:
            muse_rms_centered_prep_k<PrepOut::F16Tq4Rot128><<<rows, 256, 0, s>>>(x, w, out, n, eps, offset);
            break;
    }
}

void qk_norm(const bf16 * x, const float * w, bf16 * y, int rows, int heads, int head_dim, float eps, cudaStream_t s) {
    muse_qk_norm_k<<<rows * heads, 128, 0, s>>>(x, w, y, head_dim, eps);
}

void rope(bf16 * x, int rows, int heads, int head_dim, int rot_dim, const int * dpos, float theta,
          bool interleaved, cudaStream_t s) {
    const int half = rot_dim / 2;
    muse_rope_k<<<dim3((heads * half + 255) / 256, rows), 256, 0, s>>>(
        x, heads, head_dim, rot_dim, dpos, theta, interleaved ? 1 : 0);
}

void cache_write(const bf16 * k, const bf16 * v, bf16 * kc, bf16 * vc, int rows, int kv_dim,
                 const int * dpos, int ring, cudaStream_t s) {
    muse_cache_write_k<<<dim3((kv_dim + 255) / 256, rows), 256, 0, s>>>(k, v, kc, vc, kv_dim, dpos, ring);
}

void prep_qkv(const bf16 * q_in, size_t q_in_stride,
              const bf16 * k_in, size_t k_in_stride,
              const bf16 * v_in, size_t v_in_stride,
              const float * q_norm_w, const float * k_norm_w,
              bf16 * q_out, bf16 * kc, bf16 * vc,
              int rows, int n_head, int n_head_kv, int head_dim, int rot_dim,
              float eps, const int * dpos, bool do_rope, float theta, bool interleaved,
              int ring, cudaStream_t s, const int * d_tree_dep) {
    const dim3 grid(unsigned(n_head + n_head_kv), unsigned(rows));
    muse_prep_qkv_k<<<grid, 128, 0, s>>>(
        q_in, q_in_stride, k_in, k_in_stride, v_in, v_in_stride,
        q_norm_w, k_norm_w, q_out, kc, vc,
        n_head, n_head_kv, head_dim, rot_dim, eps, dpos,
        do_rope ? 1 : 0, theta, interleaved ? 1 : 0, ring, d_tree_dep);
}

void prep_qkv_q4(const bf16 * q_in, size_t q_in_stride,
                 const bf16 * k_in, size_t k_in_stride,
                 const bf16 * v_in, size_t v_in_stride,
                 const float * q_norm_w, const float * k_norm_w,
                 bf16 * q_out, uint8_t * kc_q, uint8_t * vc_q,
                 __half * kc_s, __half * vc_s,
                 int rows, int n_head, int n_head_kv, int head_dim, int rot_dim,
                 float eps, const int * dpos, bool do_rope, float theta, bool interleaved,
                 cudaStream_t s) {
    (void)rot_dim;
    (void)do_rope;
    (void)theta;
    (void)interleaved;
    prep_qkv_quant(q_in, q_in_stride, k_in, k_in_stride, v_in, v_in_stride,
                   q_norm_w, k_norm_w, q_out, kc_q, vc_q, kc_s, vc_s,
                   4, 4, rows, n_head, n_head_kv, head_dim, eps, dpos, s);
}

void attention_hd128_merge_gate(const float * part, const bf16 * gate, size_t gate_stride,
                                void * out, int rows, int n_head, int n_splits,
                                PrepOut mode, cudaStream_t s, uint32_t row_mask) {
    if (rows <= 0 || row_mask == 0u) return;
    const dim3 merge_grid{unsigned(n_head), unsigned(rows)};
    const dim3 merge_block(128u, 4u);
    const dim3 plain_block(32u, 4u);
    switch (mode) {
        case PrepOut::Bf16:
            muse_attn_decode_merge_gate_plain_hd128_k<true><<<merge_grid, plain_block, 0, s>>>(
                part, gate, gate_stride, out, n_head, n_splits, row_mask);
            break;
        case PrepOut::F16Plain:
            muse_attn_decode_merge_gate_plain_hd128_k<false><<<merge_grid, plain_block, 0, s>>>(
                part, gate, gate_stride, out, n_head, n_splits, row_mask);
            break;
        case PrepOut::F16Tq3Rot32:
            muse_attn_decode_merge_gate_hd128_k<PrepOut::F16Tq3Rot32><<<merge_grid, merge_block, 0, s>>>(
                part, gate, gate_stride, out, n_head, n_splits, row_mask);
            break;
        case PrepOut::F16Tq4Rot128:
            muse_attn_decode_merge_gate_hd128_k<PrepOut::F16Tq4Rot128><<<merge_grid, merge_block, 0, s>>>(
                part, gate, gate_stride, out, n_head, n_splits, row_mask);
            break;
    }
}

void attention_hd128_gated(const bf16 * q, const bf16 * kc, const bf16 * vc,
                           const bf16 * gate, size_t gate_stride,
                           void * out, float * part, const int * dpos,
                           int rows, int seq_hint, int n_head, int n_head_kv,
                           float scale, int window, int ring, PrepOut mode, cudaStream_t s,
                           const int * d_tree_dep, const uint16_t * d_tree_anc,
                           const int32_t * picks, int pick_width, uint32_t row_mask) {
    if (picks) {
        if (rows <= 0 || pick_width <= 0 || row_mask == 0u) return;
        if (rows > 32) {
            throw std::invalid_argument("muse: indirect QSA attention supports at most 32 rows");
        }
    }
    const int gqa = n_head / n_head_kv;
    const bool tc_ok = muse_dev_has_tc_sm80();
    if (rows > 16 && !picks) {
        if (tc_ok) {
            const dim3 grid64(static_cast<unsigned>(n_head_kv), static_cast<unsigned>((rows * gqa + 63) / 64), 1u);
            const dim3 grid128(static_cast<unsigned>(n_head_kv), static_cast<unsigned>((rows * gqa + 127) / 128), 1u);
            switch (mode) {
                case PrepOut::Bf16:
                    tqllm_dev::prefer_l1(reinterpret_cast<const void *>(muse_attn_prefill_tc_hd128_k<PrepOut::Bf16, 128>), 256);
                    muse_attn_prefill_tc_hd128_k<PrepOut::Bf16, 128><<<grid128, 256, 0, s>>>(
                        q, kc, vc, nullptr, nullptr, gate, gate_stride, out, dpos, rows, n_head, n_head_kv, scale, window, ring);
                    break;
                case PrepOut::F16Plain:
                    tqllm_dev::prefer_l1(reinterpret_cast<const void *>(muse_attn_prefill_tc_hd128_k<PrepOut::F16Plain, 128>), 256);
                    muse_attn_prefill_tc_hd128_k<PrepOut::F16Plain, 128><<<grid128, 256, 0, s>>>(
                        q, kc, vc, nullptr, nullptr, gate, gate_stride, out, dpos, rows, n_head, n_head_kv, scale, window, ring);
                    break;
                case PrepOut::F16Tq3Rot32:
                    muse_attn_prefill_tc_hd128_k<PrepOut::F16Tq3Rot32><<<grid64, 128, 0, s>>>(
                        q, kc, vc, nullptr, nullptr, gate, gate_stride, out, dpos, rows, n_head, n_head_kv, scale, window, ring);
                    break;
                case PrepOut::F16Tq4Rot128:
                    muse_attn_prefill_tc_hd128_k<PrepOut::F16Tq4Rot128><<<grid64, 128, 0, s>>>(
                        q, kc, vc, nullptr, nullptr, gate, gate_stride, out, dpos, rows, n_head, n_head_kv, scale, window, ring);
                    break;
            }
            return;
        }
        const dim3 grid(unsigned(n_head_kv), unsigned((rows * gqa + 7) / 8));
        switch (mode) {
            case PrepOut::Bf16:
                muse_attn_prefill_hd128_k<PrepOut::Bf16><<<grid, 256, 0, s>>>(
                    q, kc, vc, gate, gate_stride, out, dpos, rows, n_head, n_head_kv, scale, window, ring);
                break;
            case PrepOut::F16Plain:
                muse_attn_prefill_hd128_k<PrepOut::F16Plain><<<grid, 256, 0, s>>>(
                    q, kc, vc, gate, gate_stride, out, dpos, rows, n_head, n_head_kv, scale, window, ring);
                break;
            case PrepOut::F16Tq3Rot32:
                muse_attn_prefill_hd128_k<PrepOut::F16Tq3Rot32><<<grid, 256, 0, s>>>(
                    q, kc, vc, gate, gate_stride, out, dpos, rows, n_head, n_head_kv, scale, window, ring);
                break;
            case PrepOut::F16Tq4Rot128:
                muse_attn_prefill_hd128_k<PrepOut::F16Tq4Rot128><<<grid, 256, 0, s>>>(
                    q, kc, vc, gate, gate_stride, out, dpos, rows, n_head, n_head_kv, scale, window, ring);
                break;
        }
        return;
    }

    const int eff_window = picks ? 0 : window;
    const int eff_ring = picks ? 0 : ring;
    const int eff_seq = picks ? std::max(1, pick_width)
                              : ((eff_window > 0 && seq_hint > eff_window) ? eff_window : std::max(1, seq_hint));
    const uint32_t active_mask = picks ? row_mask : 0xffffffffu;
    auto chunk_row_mask = [&](int row_offset, int chunk_rows) -> uint32_t {
        if (active_mask == 0xffffffffu) return 0xffffffffu;
        const uint32_t shifted = active_mask >> row_offset;
        const uint32_t low = (chunk_rows >= 32) ? 0xffffffffu : ((1u << chunk_rows) - 1u);
        return shifted & low;
    };

    static_assert(sizeof(bf16) == sizeof(__half), "muse: PrepOut elements must share 2-byte stride");
    constexpr int scratch_rows = kAttnSplitScratchRows;
    const size_t row_elems = size_t(n_head) * 128u;
    if (tc_ok) {
        const int n_splits = (n_head >= 32)
            ? ((eff_window > 0) ? std::clamp((eff_seq + 63) / 64, 4, 20) : std::clamp((eff_seq + 63) / 64, 4, 24))
            : ((eff_window > 0) ? std::clamp((eff_seq + 255) / 256, 4, 8) : std::clamp((eff_seq + 63) / 64, 4, 24));
        for (int row_offset = 0; row_offset < rows; row_offset += scratch_rows) {
            const int chunk_rows = std::min(rows - row_offset, scratch_rows);
            const uint32_t cmask = chunk_row_mask(row_offset, chunk_rows);
            if (cmask == 0u) continue;
            const size_t offset = size_t(row_offset) * row_elems;
            const int32_t * chunk_picks = picks ? (picks + size_t(row_offset) * size_t(pick_width)) : nullptr;
            // For indirect QSA verify, keep row*q_blk innermost so Wave 1 runs all chunk_rows on the same
            // KV splits concurrently and shares common selected KV pages in L2.
            const dim3 tc_grid = picks
                ? dim3{static_cast<unsigned>(chunk_rows * ((gqa + 63) / 64)),
                       static_cast<unsigned>(n_splits),
                       static_cast<unsigned>(n_head_kv)}
                : dim3{static_cast<unsigned>(n_splits),
                       static_cast<unsigned>(n_head_kv),
                       static_cast<unsigned>((chunk_rows * gqa + 63) / 64)};
            muse_attn_decode_tc_split_hd128_k<64, 32, 16, 16><<<tc_grid, 128, 0, s>>>(
                q + offset, kc, vc, nullptr, nullptr, part, dpos, chunk_rows, n_head, n_head_kv, n_splits,
                scale, eff_window, eff_ring,
                picks ? nullptr : d_tree_dep, picks ? nullptr : d_tree_anc,
                chunk_picks, pick_width, cmask);
            attention_hd128_merge_gate(part, gate + size_t(row_offset) * gate_stride, gate_stride,
                                       static_cast<char *>(out) + offset * sizeof(bf16),
                                       chunk_rows, n_head, n_splits, mode, s, cmask);
        }
        return;
    }
    if (muse_dev_is_sm70() && eff_seq > 1024) {
        const int n_splits = (eff_window > 0)
            ? std::clamp((eff_seq + 63) / 64, 4, 20)
            : std::clamp((eff_seq + 63) / 64, 4, 24);
        for (int row_offset = 0; row_offset < rows; row_offset += scratch_rows) {
            const int chunk_rows = std::min(rows - row_offset, scratch_rows);
            const uint32_t cmask = chunk_row_mask(row_offset, chunk_rows);
            if (cmask == 0u) continue;
            const size_t offset = size_t(row_offset) * row_elems;
            const int32_t * chunk_picks = picks ? (picks + size_t(row_offset) * size_t(pick_width)) : nullptr;
            const dim3 tc_grid = picks
                ? dim3{unsigned(chunk_rows * ((gqa + 31) / 32)), unsigned(n_splits), unsigned(n_head_kv)}
                : dim3{unsigned(n_splits), unsigned(n_head_kv), unsigned((chunk_rows * gqa + 31) / 32)};
            muse_attn_decode_tc_volta_split_hd128_k<16, 16><<<tc_grid, 128, 0, s>>>(
                q + offset, kc, vc, nullptr, nullptr, part, dpos, chunk_rows, n_head, n_head_kv,
                n_splits, row_offset, scale, eff_window, eff_ring,
                picks ? nullptr : d_tree_dep, picks ? nullptr : d_tree_anc,
                chunk_picks, pick_width, cmask);
            attention_hd128_merge_gate(part, gate + size_t(row_offset) * gate_stride, gate_stride,
                                       static_cast<char *>(out) + offset * sizeof(bf16),
                                       chunk_rows, n_head, n_splits, mode, s, cmask);
        }
        return;
    }
    const int n_splits = std::clamp((eff_seq + 15) / 16, 4, 40);
    const int gqa_chunks = (gqa + 15) / 16;
    const int threads = std::min(gqa, 16) * 32;
    for (int row_offset = 0; row_offset < rows; row_offset += scratch_rows) {
        const int chunk_rows = std::min(rows - row_offset, scratch_rows);
        const uint32_t cmask = chunk_row_mask(row_offset, chunk_rows);
        if (cmask == 0u) continue;
        const size_t offset = size_t(row_offset) * row_elems;
        const int32_t * chunk_picks = picks ? (picks + size_t(row_offset) * size_t(pick_width)) : nullptr;
        const dim3 split_grid(unsigned(n_splits), unsigned(n_head_kv * gqa_chunks), unsigned(chunk_rows));
        muse_attn_decode_split_hd128_k<<<split_grid, unsigned(threads), 0, s>>>(
            q + offset, kc, vc, part, dpos, n_head, n_head_kv, gqa_chunks, n_splits,
            scale, eff_window, eff_ring,
            picks ? nullptr : d_tree_dep, picks ? nullptr : d_tree_anc,
            chunk_picks, pick_width, cmask);
        attention_hd128_merge_gate(part, gate + size_t(row_offset) * gate_stride, gate_stride,
                                   static_cast<char *>(out) + offset * sizeof(bf16),
                                   chunk_rows, n_head, n_splits, mode, s, cmask);
    }
}

void attention_hd128_gated_q4(const bf16 * q, const uint8_t * kc_q, const uint8_t * vc_q,
                              const __half * kc_s, const __half * vc_s,
                              const bf16 * gate, size_t gate_stride,
                              void * out, float * part, const int * dpos,
                              int rows, int seq_hint, int n_head, int n_head_kv,
                              float scale, PrepOut mode, cudaStream_t s) {
    attention_hd128_gated_quant(q, kc_q, vc_q, kc_s, vc_s, 4, 4,
                                gate, gate_stride, out, part, dpos,
                                rows, seq_hint, n_head, n_head_kv, scale, mode, s);
}

void attn_sigmoid_gate(const bf16 * attn_out, const bf16 * gate, bf16 * y, size_t n, cudaStream_t s) {
    muse_attn_sigmoid_gate_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(attn_out, gate, y, n);
}

void post_resid_prenorm_prep(const bf16 * pr, const float * post_w, float post_eps, float post_offset,
                             bf16 * x, const float * next_w, float next_eps, float next_offset,
                             void * next_out, int rows, int n, PrepOut next_mode, cudaStream_t s,
                             float * part, size_t part_floats) {
    if (rows <= 0 || n <= 0) {
        return;
    }
    if (!next_w) {
        muse_post_resid_only_k<<<rows, 256, 0, s>>>(pr, post_w, post_eps, post_offset, x, n);
        return;
    }
    const int n_splits = norm_multi_cta_splits(rows, n, part, part_floats);
    if (n_splits > 1) {
        const dim3 grid{unsigned(n_splits), unsigned(rows), 1u};
        muse_norm_sum_sq_part_k<<<grid, 128, 0, s>>>(pr, part, n);
        muse_post_resid_update_part_k<<<grid, 128, 0, s>>>(pr, post_w, post_eps, post_offset, x, part, n);
        launch_prenorm_prep_from_part(x, next_w, part, next_out, rows, n, n_splits, next_eps, next_offset, next_mode, s);
        return;
    }
    switch (next_mode) {
        case PrepOut::Bf16:
            muse_post_resid_prenorm_prep_k<PrepOut::Bf16><<<rows, 256, 0, s>>>(
                pr, post_w, post_eps, post_offset, x, next_w, next_eps, next_offset, next_out, n);
            break;
        case PrepOut::F16Plain:
            muse_post_resid_prenorm_prep_k<PrepOut::F16Plain><<<rows, 256, 0, s>>>(
                pr, post_w, post_eps, post_offset, x, next_w, next_eps, next_offset, next_out, n);
            break;
        case PrepOut::F16Tq3Rot32:
            muse_post_resid_prenorm_prep_k<PrepOut::F16Tq3Rot32><<<rows, 256, 0, s>>>(
                pr, post_w, post_eps, post_offset, x, next_w, next_eps, next_offset, next_out, n);
            break;
        case PrepOut::F16Tq4Rot128:
            muse_post_resid_prenorm_prep_k<PrepOut::F16Tq4Rot128><<<rows, 256, 0, s>>>(
                pr, post_w, post_eps, post_offset, x, next_w, next_eps, next_offset, next_out, n);
            break;
    }
}

void swiglu(const bf16 * gate, const bf16 * up, bf16 * y, size_t n, cudaStream_t s) {
    muse_swiglu_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(gate, up, y, n);
}

void swiglu_prep(const bf16 * gate_in, const bf16 * up_in, size_t in_stride,
                 void * out, int rows, int ff, PrepOut mode, cudaStream_t s) {
    const dim3 grid(unsigned((ff + 255) / 256), unsigned(rows));
    switch (mode) {
        case PrepOut::Bf16:
            muse_swiglu_prep_k<PrepOut::Bf16><<<grid, 256, 0, s>>>(gate_in, up_in, in_stride, out, ff);
            break;
        case PrepOut::F16Plain:
            muse_swiglu_prep_k<PrepOut::F16Plain><<<grid, 256, 0, s>>>(gate_in, up_in, in_stride, out, ff);
            break;
        case PrepOut::F16Tq3Rot32:
            muse_swiglu_prep_k<PrepOut::F16Tq3Rot32><<<grid, 256, 0, s>>>(gate_in, up_in, in_stride, out, ff);
            break;
        case PrepOut::F16Tq4Rot128:
            muse_swiglu_prep_k<PrepOut::F16Tq4Rot128><<<grid, 256, 0, s>>>(gate_in, up_in, in_stride, out, ff);
            break;
    }
}

void residual_add(bf16 * x, const bf16 * y, size_t n, cudaStream_t s) {
    muse_residual_add_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(x, y, n);
}

void norm_preserving_residual(const bf16 * stream, const bf16 * branch, const bf16 * alpha, const bf16 * beta,
                              bf16 * out, int rows, int hidden, cudaStream_t s) {
    muse_norm_preserving_residual_k<<<dim3((hidden + 255) / 256, rows), 256, 0, s>>>(
        stream, branch, alpha, beta, out, hidden);
}

void logit_scale_softcap(float * logits, size_t n, float logit_scale, float softcap, cudaStream_t s) {
    muse_logit_scale_softcap_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(logits, n, logit_scale, softcap);
}

__global__ void __launch_bounds__(256) muse_logit_scale_softcap_argmax1_rows_k(
    float * __restrict__ logits,
    size_t n,
    float logit_scale,
    float softcap,
    float * __restrict__ part_v,
    uint32_t * __restrict__ part_i
) {
    __shared__ float smem_v[8];
    __shared__ uint32_t smem_i[8];

    const int row = int(blockIdx.y);
    float * lr = logits + size_t(row) * n;
    float best_v = -FLT_MAX;
    uint32_t best_i = 0xffffffffu;
    const size_t stride = size_t(gridDim.x) * 256u;
    for (size_t i = size_t(blockIdx.x) * 256u + size_t(threadIdx.x); i < n; i += stride) {
        float v = lr[i] * logit_scale;
        if (softcap > 0.0f) {
            v = softcap * tanhf(v / softcap);
        }
        lr[i] = v;
        const uint32_t ui = uint32_t(i);
        if (v > best_v || (v == best_v && ui < best_i)) {
            best_v = v;
            best_i = ui;
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    if (lane == 0) {
        smem_v[warp] = best_v;
        smem_i[warp] = best_i;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float gv = smem_v[0];
        uint32_t gi = smem_i[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float wv = smem_v[w];
            const uint32_t wi = smem_i[w];
            if (wv > gv || (wv == gv && wi < gi)) {
                gv = wv;
                gi = wi;
            }
        }
        const size_t out_off = size_t(row) * size_t(gridDim.x) + size_t(blockIdx.x);
        part_v[out_off] = gv;
        part_i[out_off] = gi;
    }
}

__global__ void __launch_bounds__(256) muse_argmax2_rows_k(
    const float * __restrict__ part_v,
    const uint32_t * __restrict__ part_i,
    uint32_t * __restrict__ out_amax
) {
    __shared__ float smem_v[8];
    __shared__ uint32_t smem_i[8];

    const int row = int(blockIdx.x);
    const size_t base = size_t(row) * size_t(kArgmaxBlocks);
    float best_v = part_v[base + size_t(threadIdx.x)];
    uint32_t best_i = part_i[base + size_t(threadIdx.x)];

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    if (lane == 0) {
        smem_v[warp] = best_v;
        smem_i[warp] = best_i;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float gv = smem_v[0];
        uint32_t gi = smem_i[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float wv = smem_v[w];
            const uint32_t wi = smem_i[w];
            if (wv > gv || (wv == gv && wi < gi)) {
                gv = wv;
                gi = wi;
            }
        }
        out_amax[row] = (gi == 0xffffffffu) ? 0u : gi;
    }
}

void logit_scale_softcap_argmax(float * logits, size_t n, float logit_scale, float softcap,
                                float * part_v, uint32_t * part_i, uint32_t * out_amax, cudaStream_t s) {
    muse_logit_scale_softcap_argmax1_k<<<kArgmaxBlocks, 256, 0, s>>>(
        logits, n, logit_scale, softcap, part_v, part_i);
    muse_argmax2_k<<<1, kArgmaxBlocks, 0, s>>>(part_v, part_i, out_amax);
}

void logit_scale_softcap_argmax_rows(float * logits, int rows, size_t n, float logit_scale, float softcap,
                                     float * part_v, uint32_t * part_i, uint32_t * out_amax, cudaStream_t s) {
    if (rows <= 0) {
        return;
    }
    if (rows == 1) {
        logit_scale_softcap_argmax(logits, n, logit_scale, softcap, part_v, part_i, out_amax, s);
        return;
    }
    const dim3 grid1(static_cast<unsigned>(kArgmaxBlocks), static_cast<unsigned>(rows), 1u);
    muse_logit_scale_softcap_argmax1_rows_k<<<grid1, 256, 0, s>>>(
        logits, n, logit_scale, softcap, part_v, part_i);
    muse_argmax2_rows_k<<<unsigned(rows), kArgmaxBlocks, 0, s>>>(part_v, part_i, out_amax);
}

void bf16_to_f16(const bf16 * x, __half * y, size_t n, cudaStream_t s) {
    if (n == 0) {
        return;
    }
    if ((n & 7u) == 0 && (uintptr_t(x) & 15u) == 0 && (uintptr_t(y) & 15u) == 0) {
        const size_t nvec = n >> 3;
        muse_to_f16_vec8_k<<<unsigned((nvec + 255) / 256), 256, 0, s>>>(
            reinterpret_cast<const uint4 *>(x), reinterpret_cast<uint4 *>(y), nvec);
        return;
    }
    muse_to_f16_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(x, y, n);
}

void f16_to_bf16(const __half * x, bf16 * y, size_t n, cudaStream_t s) {
    if (n == 0) {
        return;
    }
    if ((n & 7u) == 0 && (uintptr_t(x) & 15u) == 0 && (uintptr_t(y) & 15u) == 0) {
        const size_t nvec = n >> 3;
        muse_from_f16_vec8_k<<<unsigned((nvec + 255) / 256), 256, 0, s>>>(
            reinterpret_cast<const uint4 *>(x), reinterpret_cast<uint4 *>(y), nvec);
        return;
    }
    muse_from_f16_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(x, y, n);
}

void bf16_to_f32(const bf16 * x, float * y, size_t n, cudaStream_t s) {
    muse_to_f32_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(x, y, n);
}

}  // namespace tqllm_muse
