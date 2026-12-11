#include "gemma4_kernels.cuh"

#include <cfloat>
#include <cmath>
#include <stdexcept>

namespace {

using tqllm_gemma4::bf16;

constexpr int kBlockThreads = 256;
constexpr int kAttnThreads = 128;
constexpr int kMaxHeadDim = 512;
constexpr int kAttnPerThread = kMaxHeadDim / kAttnThreads;  // 4 floats per thread for head_dim <= 512

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float * smem) {
    v = warp_sum(v);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        smem[warp] = v;
    }
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        total += smem[i];
    }
    __syncthreads();
    return total;
}

__device__ __forceinline__ float block_sum_128(float v, float * smem) {
    v = warp_sum(v);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        smem[warp] = v;
    }
    __syncthreads();
    float total = smem[0] + smem[1] + smem[2] + smem[3];
    __syncthreads();
    return total;
}

__device__ __forceinline__ float gelu_pytorch_tanh(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    const float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float rope_angle(int pos, int d, int rot_dim, float freq_base, const float * freq_factors) {
    const float theta_base = static_cast<float>(pos) * powf(freq_base, -2.0f * static_cast<float>(d) / static_cast<float>(rot_dim));
    if (!freq_factors) {
        return theta_base;
    }
    const float ff = freq_factors[d];
    if (ff == 0.0f || !isfinite(ff)) {
        return 0.0f;
    }
    return theta_base / ff;
}

__global__ void embed_gather_scale_k(
    const bf16 * table,
    const uint32_t * tokens,
    bf16 * y,
    int hidden,
    float scale
) {
    const int row = blockIdx.y;
    const size_t tok = static_cast<size_t>(tokens[row]);
    const bf16 * src = table + tok * static_cast<size_t>(hidden);
    bf16 * dst = y + static_cast<size_t>(row) * static_cast<size_t>(hidden);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hidden; i += gridDim.x * blockDim.x) {
        dst[i] = __float2bfloat16_rn(__bfloat162float(src[i]) * scale);
    }
}

__global__ void __launch_bounds__(kBlockThreads) rmsnorm_bf16w_k(
    const bf16 * x,
    const bf16 * w,
    bf16 * y,
    int dim,
    float eps
) {
    __shared__ float smem[8];
    const size_t base = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(dim);
    const bf16 * xr = x + base;
    bf16 * yr = y + base;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += kBlockThreads) {
        const float v = __bfloat162float(xr[i]);
        sum += v * v;
    }
    const float total = block_sum_256(sum, smem);
    const float inv = rsqrtf(total / static_cast<float>(dim) + eps);

    for (int i = threadIdx.x; i < dim; i += kBlockThreads) {
        const float v = __bfloat162float(xr[i]) * inv;
        const float scaled = w ? (v * __bfloat162float(w[i])) : v;
        yr[i] = __float2bfloat16_rn(scaled);
    }
}

__global__ void __launch_bounds__(kBlockThreads) rmsnorm_f32w_k(
    const bf16 * x,
    const float * w,
    bf16 * y,
    int dim,
    float eps
) {
    __shared__ float smem[8];
    const size_t base = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(dim);
    const bf16 * xr = x + base;
    bf16 * yr = y + base;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += kBlockThreads) {
        const float v = __bfloat162float(xr[i]);
        sum += v * v;
    }
    const float total = block_sum_256(sum, smem);
    const float inv = rsqrtf(total / static_cast<float>(dim) + eps);

    for (int i = threadIdx.x; i < dim; i += kBlockThreads) {
        const float v = __bfloat162float(xr[i]) * inv;
        const float scaled = w ? (v * w[i]) : v;
        yr[i] = __float2bfloat16_rn(scaled);
    }
}

__global__ void __launch_bounds__(kBlockThreads) post_norm_residual_add_k(
    bf16 * residual,
    const bf16 * x,
    const float * w,
    int dim,
    float eps,
    float out_scale
) {
    __shared__ float smem[8];
    const size_t base = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(dim);
    const bf16 * xr = x + base;
    bf16 * rr = residual + base;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += kBlockThreads) {
        const float v = __bfloat162float(xr[i]);
        sum += v * v;
    }
    const float total = block_sum_256(sum, smem);
    const float inv = rsqrtf(total / static_cast<float>(dim) + eps);

    for (int i = threadIdx.x; i < dim; i += kBlockThreads) {
        const float norm_v = __bfloat162float(xr[i]) * inv * (w ? w[i] : 1.0f);
        const float combined = (__bfloat162float(rr[i]) + norm_v) * out_scale;
        rr[i] = __float2bfloat16_rn(combined);
    }
}

__global__ void scale_inplace_k(bf16 * x, float scale, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) * scale);
    }
}

__global__ void geglu_k(const bf16 * gate, const bf16 * up, bf16 * y, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = __bfloat162float(gate[i]);
        const float u = __bfloat162float(up[i]);
        y[i] = __float2bfloat16_rn(gelu_pytorch_tanh(g) * u);
    }
}

// TQ4 128-element Hadamard input rotation (identical sign vector & WHT to tq4_rotate_h_k).
__constant__ uint32_t kGemma4RotS1[4] = {0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u};

__device__ __forceinline__ void rot128_store(float (&v)[4], int lane, __half * out) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if ((kGemma4RotS1[lane / 8] >> ((lane * 4 + j) % 32)) & 1u) {
            v[j] = -v[j];
        }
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
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        out[lane * 4 + j] = __float2half_rn(v[j] * 0.08838834764831845f);
    }
}

__global__ void __launch_bounds__(256) geglu_rot128_k(
    const bf16 * gate,
    const bf16 * up,
    __half * xh,
    int n
) {
    const int chunk = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (chunk * 128 >= n) {
        return;
    }
    const int lane = threadIdx.x & 31;
    const size_t base = static_cast<size_t>(blockIdx.y) * static_cast<size_t>(n) + static_cast<size_t>(chunk) * 128u;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const size_t idx = base + static_cast<size_t>(lane * 4 + j);
        const float g = __bfloat162float(gate[idx]);
        const float u = __bfloat162float(up[idx]);
        v[j] = __bfloat162float(__float2bfloat16_rn(gelu_pytorch_tanh(g) * u));
    }
    rot128_store(v, lane, xh + base);
}

__global__ void rope_proportional_k(
    bf16 * x,
    int heads,
    int head_dim,
    const int * dpos,
    float freq_base,
    const float * freq_factors,
    int rot_dim
) {
    const int row = blockIdx.y;
    const int half = rot_dim / 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= heads * half) {
        return;
    }
    const int h = idx / half;
    const int d = idx % half;
    bf16 * p = x + (static_cast<size_t>(row) * static_cast<size_t>(heads) + static_cast<size_t>(h)) *
                       static_cast<size_t>(head_dim);
    const float a = __bfloat162float(p[d]);
    const float b = __bfloat162float(p[d + half]);
    const float ang = rope_angle(*dpos + row, d, rot_dim, freq_base, freq_factors);
    const float c = cosf(ang);
    const float s = sinf(ang);
    p[d] = __float2bfloat16_rn(a * c - b * s);
    p[d + half] = __float2bfloat16_rn(b * c + a * s);
}

__global__ void __launch_bounds__(kBlockThreads) prep_q_norm_rope_k(
    bf16 * q,
    const float * q_norm_w,
    int n_head,
    int head_dim,
    const int * dpos,
    float eps,
    float freq_base,
    const float * freq_factors,
    int rot_dim
) {
    __shared__ float smem[8];
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    bf16 * p = q + (static_cast<size_t>(row) * static_cast<size_t>(n_head) + static_cast<size_t>(h)) *
                       static_cast<size_t>(head_dim);

    float sum = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += kBlockThreads) {
        const float v = __bfloat162float(p[i]);
        sum += v * v;
    }
    const float total = block_sum_256(sum, smem);
    const float inv = rsqrtf(total / static_cast<float>(head_dim) + eps);

    const int pos = *dpos + row;
    const int half = rot_dim / 2;
    for (int d = threadIdx.x; d < half; d += kBlockThreads) {
        const float x0 = __bfloat162float(p[d]) * inv * (q_norm_w ? q_norm_w[d] : 1.0f);
        const float x1 = __bfloat162float(p[d + half]) * inv * (q_norm_w ? q_norm_w[d + half] : 1.0f);
        const float ang = rope_angle(pos, d, rot_dim, freq_base, freq_factors);
        const float c = cosf(ang);
        const float s = sinf(ang);
        p[d] = __float2bfloat16_rn(x0 * c - x1 * s);
        p[d + half] = __float2bfloat16_rn(x1 * c + x0 * s);
    }
    for (int i = rot_dim + threadIdx.x; i < head_dim; i += kBlockThreads) {
        const float v = __bfloat162float(p[i]) * inv * (q_norm_w ? q_norm_w[i] : 1.0f);
        p[i] = __float2bfloat16_rn(v);
    }
}

__global__ void __launch_bounds__(kBlockThreads) prep_kv_write_k(
    const bf16 * k_raw,
    const bf16 * v_raw,
    const float * k_norm_w,
    bf16 * kc,
    bf16 * vc,
    int n_head_kv,
    int head_dim,
    const int * dpos,
    int kv_cap,
    float eps,
    float freq_base,
    const float * freq_factors,
    int rot_dim
) {
    __shared__ float smem[8];
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int pos = *dpos + row;
    const int slot = (kv_cap > 0) ? (pos % kv_cap) : pos;

    const size_t src_off = (static_cast<size_t>(row) * static_cast<size_t>(n_head_kv) + static_cast<size_t>(h)) *
                           static_cast<size_t>(head_dim);
    const size_t dst_off = (static_cast<size_t>(slot) * static_cast<size_t>(n_head_kv) + static_cast<size_t>(h)) *
                           static_cast<size_t>(head_dim);

    const bf16 * kr = k_raw + src_off;
    const bf16 * vr = v_raw + src_off;
    bf16 * kd = kc + dst_off;
    bf16 * vd = vc + dst_off;

    // K path: RMSNorm(k_raw, k_norm_w) + RoPE -> kc[slot]
    float sum_k = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += kBlockThreads) {
        const float v = __bfloat162float(kr[i]);
        sum_k += v * v;
    }
    const float inv_k = rsqrtf(block_sum_256(sum_k, smem) / static_cast<float>(head_dim) + eps);

    const int half = rot_dim / 2;
    for (int d = threadIdx.x; d < half; d += kBlockThreads) {
        const float x0 = __bfloat162float(kr[d]) * inv_k * (k_norm_w ? k_norm_w[d] : 1.0f);
        const float x1 = __bfloat162float(kr[d + half]) * inv_k * (k_norm_w ? k_norm_w[d + half] : 1.0f);
        const float ang = rope_angle(pos, d, rot_dim, freq_base, freq_factors);
        const float c = cosf(ang);
        const float s = sinf(ang);
        kd[d] = __float2bfloat16_rn(x0 * c - x1 * s);
        kd[d + half] = __float2bfloat16_rn(x1 * c + x0 * s);
    }
    for (int i = rot_dim + threadIdx.x; i < head_dim; i += kBlockThreads) {
        const float v = __bfloat162float(kr[i]) * inv_k * (k_norm_w ? k_norm_w[i] : 1.0f);
        kd[i] = __float2bfloat16_rn(v);
    }

    // V path: unscaled RMSNorm(v_raw, with_scale=false, no RoPE) -> vc[slot]
    float sum_v = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += kBlockThreads) {
        const float v = __bfloat162float(vr[i]);
        sum_v += v * v;
    }
    const float inv_v = rsqrtf(block_sum_256(sum_v, smem) / static_cast<float>(head_dim) + eps);
    for (int i = threadIdx.x; i < head_dim; i += kBlockThreads) {
        vd[i] = __float2bfloat16_rn(__bfloat162float(vr[i]) * inv_v);
    }
}

__global__ void __launch_bounds__(kBlockThreads) ple_prepare_inputs_k(
    const bf16 * model_proj,
    const bf16 * tok_ple,
    const float * proj_norm_w,
    bf16 * out_layers,
    int rows,
    int n_layer,
    int ple_dim,
    float proj_scale,
    float tok_scale,
    float eps
) {
    __shared__ float smem[8];
    const int l = blockIdx.x;
    const int r = blockIdx.y;
    const size_t in_off = (static_cast<size_t>(r) * static_cast<size_t>(n_layer) + static_cast<size_t>(l)) *
                          static_cast<size_t>(ple_dim);
    const size_t out_off = (static_cast<size_t>(l) * static_cast<size_t>(rows) + static_cast<size_t>(r)) *
                           static_cast<size_t>(ple_dim);

    const bf16 * mp = model_proj + in_off;
    const bf16 * tp = tok_ple + in_off;
    bf16 * dst = out_layers + out_off;

    float sum = 0.0f;
    for (int d = threadIdx.x; d < ple_dim; d += kBlockThreads) {
        const float v = __bfloat162float(mp[d]) * proj_scale;
        sum += v * v;
    }
    const float inv = rsqrtf(block_sum_256(sum, smem) / static_cast<float>(ple_dim) + eps);
    constexpr float kInvSqrt2 = 0.70710678118654752440f;

    for (int d = threadIdx.x; d < ple_dim; d += kBlockThreads) {
        const float p_norm = (__bfloat162float(mp[d]) * proj_scale) * inv * proj_norm_w[d];
        const float t_val = __bfloat162float(tp[d]) * tok_scale;
        dst[d] = __float2bfloat16_rn((p_norm + t_val) * kInvSqrt2);
    }
}

__global__ void logit_softcap_k(float * logits, int n, float softcap, float inv_softcap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        logits[i] = softcap * tanhf(logits[i] * inv_softcap);
    }
}

// Online-softmax SWA/global attention: one 128-thread block per (head, row). Supports head_dim <= 512.
__global__ void __launch_bounds__(kAttnThreads) attention_swa_direct_k(
    const bf16 * q,
    const bf16 * kc,
    const bf16 * vc,
    bf16 * out,
    int n_head,
    int n_head_kv,
    int head_dim,
    const int * dpos,
    int kv_cap,
    int sliding_window,
    float scale
) {
    __shared__ float smem[4];
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int kv_h = (h * n_head_kv) / n_head;
    const int q_pos = *dpos + row;
    const int k_start = (sliding_window > 0 && q_pos + 1 > sliding_window) ? (q_pos + 1 - sliding_window) : 0;

    const size_t q_off = (static_cast<size_t>(row) * static_cast<size_t>(n_head) + static_cast<size_t>(h)) *
                         static_cast<size_t>(head_dim);
    const bf16 * qr = q + q_off;
    bf16 * yr = out + q_off;

    float qv[kAttnPerThread];
    float acc[kAttnPerThread];
#pragma unroll
    for (int j = 0; j < kAttnPerThread; ++j) {
        const int d = threadIdx.x + j * kAttnThreads;
        qv[j] = (d < head_dim) ? __bfloat162float(qr[d]) : 0.0f;
        acc[j] = 0.0f;
    }

    float m = -FLT_MAX;
    float l = 0.0f;
    const size_t kv_stride = static_cast<size_t>(n_head_kv) * static_cast<size_t>(head_dim);
    const size_t h_off = static_cast<size_t>(kv_h) * static_cast<size_t>(head_dim);

    for (int k_pos = k_start; k_pos <= q_pos; ++k_pos) {
        const int slot = (kv_cap > 0) ? (k_pos % kv_cap) : k_pos;
        const size_t base = static_cast<size_t>(slot) * kv_stride + h_off;
        const bf16 * kp = kc + base;
        const bf16 * vp = vc + base;

        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < kAttnPerThread; ++j) {
            const int d = threadIdx.x + j * kAttnThreads;
            if (d < head_dim) {
                dot += qv[j] * __bfloat162float(kp[d]);
            }
        }
        const float score = block_sum_128(dot, smem) * scale;
        const float m_new = fmaxf(m, score);
        const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        const float beta = expf(score - m_new);
        l = l * alpha + beta;
        m = m_new;

#pragma unroll
        for (int j = 0; j < kAttnPerThread; ++j) {
            const int d = threadIdx.x + j * kAttnThreads;
            if (d < head_dim) {
                acc[j] = acc[j] * alpha + beta * __bfloat162float(vp[d]);
            }
        }
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
#pragma unroll
    for (int j = 0; j < kAttnPerThread; ++j) {
        const int d = threadIdx.x + j * kAttnThreads;
        if (d < head_dim) {
            yr[d] = __float2bfloat16_rn(acc[j] * inv_l);
        }
    }
}

// Split-K Phase 1 for decode (rows == 1): grid = (n_splits, n_head), block = 128.
// Writes partial record [head_dim + 2] floats: [m, l, acc[0..head_dim-1]].
__global__ void __launch_bounds__(kAttnThreads) attention_swa_split_p1_k(
    const bf16 * q,
    const bf16 * kc,
    const bf16 * vc,
    float * part,
    int n_head,
    int n_head_kv,
    int head_dim,
    const int * dpos,
    int kv_cap,
    int sliding_window,
    float scale,
    int n_splits
) {
    __shared__ float smem[4];
    const int sp = blockIdx.x;
    const int h = blockIdx.y;
    const int kv_h = (h * n_head_kv) / n_head;
    const int q_pos = *dpos;
    const int k_start = (sliding_window > 0 && q_pos + 1 > sliding_window) ? (q_pos + 1 - sliding_window) : 0;
    const int n_keys = q_pos - k_start + 1;
    const int chunk = (n_keys + n_splits - 1) / n_splits;
    const int s_beg = k_start + sp * chunk;
    const int s_end = min(q_pos + 1, s_beg + chunk);

    const size_t rec_stride = static_cast<size_t>(head_dim) + 2u;
    float * rec = part + (static_cast<size_t>(h) * static_cast<size_t>(n_splits) + static_cast<size_t>(sp)) * rec_stride;

    if (s_beg >= s_end) {
        if (threadIdx.x == 0) {
            rec[0] = -FLT_MAX;
            rec[1] = 0.0f;
        }
        return;
    }

    const bf16 * qr = q + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
    float qv[kAttnPerThread];
    float acc[kAttnPerThread];
#pragma unroll
    for (int j = 0; j < kAttnPerThread; ++j) {
        const int d = threadIdx.x + j * kAttnThreads;
        qv[j] = (d < head_dim) ? __bfloat162float(qr[d]) : 0.0f;
        acc[j] = 0.0f;
    }

    float m = -FLT_MAX;
    float l = 0.0f;
    const size_t kv_stride = static_cast<size_t>(n_head_kv) * static_cast<size_t>(head_dim);
    const size_t h_off = static_cast<size_t>(kv_h) * static_cast<size_t>(head_dim);

    for (int k_pos = s_beg; k_pos < s_end; ++k_pos) {
        const int slot = (kv_cap > 0) ? (k_pos % kv_cap) : k_pos;
        const size_t base = static_cast<size_t>(slot) * kv_stride + h_off;
        const bf16 * kp = kc + base;
        const bf16 * vp = vc + base;

        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < kAttnPerThread; ++j) {
            const int d = threadIdx.x + j * kAttnThreads;
            if (d < head_dim) {
                dot += qv[j] * __bfloat162float(kp[d]);
            }
        }
        const float score = block_sum_128(dot, smem) * scale;
        const float m_new = fmaxf(m, score);
        const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        const float beta = expf(score - m_new);
        l = l * alpha + beta;
        m = m_new;

#pragma unroll
        for (int j = 0; j < kAttnPerThread; ++j) {
            const int d = threadIdx.x + j * kAttnThreads;
            if (d < head_dim) {
                acc[j] = acc[j] * alpha + beta * __bfloat162float(vp[d]);
            }
        }
    }

    if (threadIdx.x == 0) {
        rec[0] = m;
        rec[1] = l;
    }
#pragma unroll
    for (int j = 0; j < kAttnPerThread; ++j) {
        const int d = threadIdx.x + j * kAttnThreads;
        if (d < head_dim) {
            rec[2 + d] = acc[j];
        }
    }
}

// Split-K Phase 2 merge for decode (rows == 1): grid = (n_head), block = 128.
__global__ void __launch_bounds__(kAttnThreads) attention_swa_split_p2_k(
    const float * part,
    bf16 * out,
    int head_dim,
    int n_splits
) {
    const int h = blockIdx.x;
    const size_t rec_stride = static_cast<size_t>(head_dim) + 2u;
    const float * base = part + static_cast<size_t>(h) * static_cast<size_t>(n_splits) * rec_stride;

    float m_max = -FLT_MAX;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float * rec = base + static_cast<size_t>(sp) * rec_stride;
        if (rec[1] > 0.0f) {
            m_max = fmaxf(m_max, rec[0]);
        }
    }

    float l_sum = 0.0f;
    float acc[kAttnPerThread];
#pragma unroll
    for (int j = 0; j < kAttnPerThread; ++j) {
        acc[j] = 0.0f;
    }

    for (int sp = 0; sp < n_splits; ++sp) {
        const float * rec = base + static_cast<size_t>(sp) * rec_stride;
        const float l_s = rec[1];
        if (l_s <= 0.0f) {
            continue;
        }
        const float w = expf(rec[0] - m_max);
        l_sum += l_s * w;
#pragma unroll
        for (int j = 0; j < kAttnPerThread; ++j) {
            const int d = threadIdx.x + j * kAttnThreads;
            if (d < head_dim) {
                acc[j] += rec[2 + d] * w;
            }
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    bf16 * yr = out + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
#pragma unroll
    for (int j = 0; j < kAttnPerThread; ++j) {
        const int d = threadIdx.x + j * kAttnThreads;
        if (d < head_dim) {
            yr[d] = __float2bfloat16_rn(acc[j] * inv_l);
        }
    }
}

__global__ void bf16_to_f16_k(const bf16 * x, __half * y, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = __float2half_rn(__bfloat162float(x[i]));
    }
}

__global__ void f16_to_bf16_k(const __half * x, bf16 * y, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = __float2bfloat16_rn(__half2float(x[i]));
    }
}

__global__ void f32_to_bf16_k(const float * x, bf16 * y, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = __float2bfloat16_rn(x[i]);
    }
}

__global__ void __launch_bounds__(kBlockThreads) argmax_f32_k(const float * x, int n, uint32_t * out) {
    __shared__ float smem_v[8];
    __shared__ uint32_t smem_i[8];

    float best_v = -FLT_MAX;
    uint32_t best_i = 0;
    for (int i = threadIdx.x; i < n; i += kBlockThreads) {
        const float v = x[i];
        const uint32_t ui = static_cast<uint32_t>(i);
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

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        smem_v[warp] = best_v;
        smem_i[warp] = best_i;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float gv = smem_v[0];
        uint32_t gi = smem_i[0];
        for (int w = 1; w < 8; ++w) {
            if (smem_v[w] > gv || (smem_v[w] == gv && smem_i[w] < gi)) {
                gv = smem_v[w];
                gi = smem_i[w];
            }
        }
        *out = gi;
    }
}

}  // namespace

namespace tqllm_gemma4 {

void embed_gather_scale(
    const bf16 * table,
    const uint32_t * tokens,
    bf16 * y,
    int rows,
    int hidden,
    float scale,
    cudaStream_t stream
) {
    if (rows <= 0 || hidden <= 0) {
        return;
    }
    const dim3 grid(static_cast<unsigned>((hidden + kBlockThreads - 1) / kBlockThreads), static_cast<unsigned>(rows));
    embed_gather_scale_k<<<grid, kBlockThreads, 0, stream>>>(table, tokens, y, hidden, scale);
}

void rmsnorm(
    const bf16 * x,
    const bf16 * w,
    bf16 * y,
    int rows,
    int dim,
    float eps,
    cudaStream_t stream
) {
    if (rows <= 0 || dim <= 0) {
        return;
    }
    rmsnorm_bf16w_k<<<static_cast<unsigned>(rows), kBlockThreads, 0, stream>>>(x, w, y, dim, eps);
}

void rmsnorm_f32w(
    const bf16 * x,
    const float * w,
    bf16 * y,
    int rows,
    int dim,
    float eps,
    cudaStream_t stream
) {
    if (rows <= 0 || dim <= 0) {
        return;
    }
    rmsnorm_f32w_k<<<static_cast<unsigned>(rows), kBlockThreads, 0, stream>>>(x, w, y, dim, eps);
}

void post_norm_residual_add(
    bf16 * residual,
    const bf16 * x,
    const float * w,
    int rows,
    int dim,
    float eps,
    float out_scale,
    cudaStream_t stream
) {
    if (rows <= 0 || dim <= 0) {
        return;
    }
    post_norm_residual_add_k<<<static_cast<unsigned>(rows), kBlockThreads, 0, stream>>>(
        residual, x, w, dim, eps, out_scale);
}

void scale_inplace(bf16 * x, float scale, size_t n, cudaStream_t stream) {
    if (n == 0) {
        return;
    }
    const unsigned blocks = static_cast<unsigned>((n + kBlockThreads - 1) / kBlockThreads);
    scale_inplace_k<<<blocks, kBlockThreads, 0, stream>>>(x, scale, n);
}

void geglu(const bf16 * gate, const bf16 * up, bf16 * y, size_t n, cudaStream_t stream) {
    if (n == 0) {
        return;
    }
    const unsigned blocks = static_cast<unsigned>((n + kBlockThreads - 1) / kBlockThreads);
    geglu_k<<<blocks, kBlockThreads, 0, stream>>>(gate, up, y, n);
}

void geglu_rot128(const bf16 * gate, const bf16 * up, __half * xh, int rows, int n, cudaStream_t stream) {
    if (rows <= 0 || n <= 0) {
        return;
    }
    if ((n % 128) != 0) {
        throw std::invalid_argument("gemma4 geglu_rot128: n must be a multiple of 128");
    }
    const int chunks = n / 128;
    const dim3 grid(static_cast<unsigned>((chunks + 7) / 8), static_cast<unsigned>(rows));
    geglu_rot128_k<<<grid, 256, 0, stream>>>(gate, up, xh, n);
}

void rope_proportional(
    bf16 * x,
    int rows,
    int heads,
    int head_dim,
    const int * dpos,
    float freq_base,
    const float * freq_factors,
    int rot_dim,
    cudaStream_t stream
) {
    if (rows <= 0 || heads <= 0 || rot_dim <= 0) {
        return;
    }
    if (rot_dim > head_dim || (rot_dim & 1) != 0) {
        throw std::invalid_argument("gemma4 rope_proportional: rot_dim must be even and <= head_dim");
    }
    const int pairs = heads * (rot_dim / 2);
    const dim3 grid(static_cast<unsigned>((pairs + kBlockThreads - 1) / kBlockThreads), static_cast<unsigned>(rows));
    rope_proportional_k<<<grid, kBlockThreads, 0, stream>>>(x, heads, head_dim, dpos, freq_base, freq_factors, rot_dim);
}

void prep_q_norm_rope(
    bf16 * q,
    const float * q_norm_w,
    int rows,
    int n_head,
    int head_dim,
    const int * dpos,
    float eps,
    float freq_base,
    const float * freq_factors,
    int rot_dim,
    cudaStream_t stream
) {
    if (rows <= 0 || n_head <= 0 || head_dim <= 0) {
        return;
    }
    if (rot_dim <= 0 || rot_dim > head_dim || (rot_dim & 1) != 0) {
        throw std::invalid_argument("gemma4 prep_q_norm_rope: invalid rot_dim");
    }
    const dim3 grid(static_cast<unsigned>(n_head), static_cast<unsigned>(rows));
    prep_q_norm_rope_k<<<grid, kBlockThreads, 0, stream>>>(
        q, q_norm_w, n_head, head_dim, dpos, eps, freq_base, freq_factors, rot_dim);
}

void prep_kv_write(
    const bf16 * k_raw,
    const bf16 * v_raw,
    const float * k_norm_w,
    bf16 * kc,
    bf16 * vc,
    int rows,
    int n_head_kv,
    int head_dim,
    const int * dpos,
    int kv_cap,
    float eps,
    float freq_base,
    const float * freq_factors,
    int rot_dim,
    cudaStream_t stream
) {
    if (rows <= 0 || n_head_kv <= 0 || head_dim <= 0) {
        return;
    }
    if (rot_dim <= 0 || rot_dim > head_dim || (rot_dim & 1) != 0) {
        throw std::invalid_argument("gemma4 prep_kv_write: invalid rot_dim");
    }
    const dim3 grid(static_cast<unsigned>(n_head_kv), static_cast<unsigned>(rows));
    prep_kv_write_k<<<grid, kBlockThreads, 0, stream>>>(
        k_raw, v_raw, k_norm_w, kc, vc, n_head_kv, head_dim, dpos, kv_cap, eps, freq_base, freq_factors, rot_dim);
}

void ple_prepare_inputs(
    const bf16 * model_proj,
    const bf16 * tok_ple,
    const float * proj_norm_w,
    bf16 * out_layers,
    int rows,
    int n_layer,
    int ple_dim,
    int n_embd,
    float eps,
    cudaStream_t stream
) {
    if (rows <= 0 || n_layer <= 0 || ple_dim <= 0) {
        return;
    }
    const float proj_scale = 1.0f / std::sqrt(static_cast<float>(n_embd));
    const float tok_scale = std::sqrt(static_cast<float>(ple_dim));
    const dim3 grid(static_cast<unsigned>(n_layer), static_cast<unsigned>(rows));
    ple_prepare_inputs_k<<<grid, kBlockThreads, 0, stream>>>(
        model_proj, tok_ple, proj_norm_w, out_layers, rows, n_layer, ple_dim, proj_scale, tok_scale, eps);
}

void ple_gate_mul(const bf16 * gate, const bf16 * ple_in, bf16 * out, size_t n, cudaStream_t stream) {
    geglu(gate, ple_in, out, n, stream);
}

void ple_combine_residual(
    bf16 * hidden,
    const bf16 * ple_proj,
    const float * post_norm_w,
    int rows,
    int hidden_size,
    float eps,
    float layer_output_scale,
    cudaStream_t stream
) {
    post_norm_residual_add(hidden, ple_proj, post_norm_w, rows, hidden_size, eps, layer_output_scale, stream);
}

void logit_softcap(float * logits, int n, float softcap, cudaStream_t stream) {
    if (n <= 0 || softcap <= 0.0f) {
        return;
    }
    const unsigned blocks = static_cast<unsigned>((n + kBlockThreads - 1) / kBlockThreads);
    logit_softcap_k<<<blocks, kBlockThreads, 0, stream>>>(logits, n, softcap, 1.0f / softcap);
}

size_t attention_swa_split_floats(int n_head, int head_dim, int max_splits) {
    if (n_head <= 0 || head_dim <= 0 || max_splits <= 0) {
        return 0;
    }
    return static_cast<size_t>(n_head) * static_cast<size_t>(max_splits) * (static_cast<size_t>(head_dim) + 2u);
}

void attention_swa(
    const bf16 * q,
    const bf16 * kc,
    const bf16 * vc,
    bf16 * out,
    int rows,
    int n_head,
    int n_head_kv,
    int head_dim,
    const int * dpos,
    int kv_cap,
    int sliding_window,
    float scale,
    float * split_part,
    int max_splits,
    int seq_hint,
    cudaStream_t stream
) {
    if (rows <= 0 || n_head <= 0 || head_dim <= 0) {
        return;
    }
    if (head_dim > kMaxHeadDim) {
        throw std::invalid_argument("gemma4 attention_swa: head_dim exceeds 512");
    }
    if (n_head_kv <= 0 || (n_head % n_head_kv) != 0) {
        throw std::invalid_argument("gemma4 attention_swa: n_head must be divisible by n_head_kv");
    }

    int effective_seq = seq_hint;
    if (sliding_window > 0 && (effective_seq <= 0 || effective_seq > sliding_window)) {
        effective_seq = sliding_window;
    }
    if (rows == 1 && split_part != nullptr && max_splits > 1 && effective_seq > 128) {
        int n_splits = (effective_seq + 63) / 64;
        if (n_splits > max_splits) {
            n_splits = max_splits;
        }
        if (n_splits > 1) {
            const dim3 grid_p1(static_cast<unsigned>(n_splits), static_cast<unsigned>(n_head));
            attention_swa_split_p1_k<<<grid_p1, kAttnThreads, 0, stream>>>(
                q, kc, vc, split_part, n_head, n_head_kv, head_dim, dpos, kv_cap, sliding_window, scale, n_splits);
            attention_swa_split_p2_k<<<static_cast<unsigned>(n_head), kAttnThreads, 0, stream>>>(
                split_part, out, head_dim, n_splits);
            return;
        }
    }

    const dim3 grid(static_cast<unsigned>(n_head), static_cast<unsigned>(rows));
    attention_swa_direct_k<<<grid, kAttnThreads, 0, stream>>>(
        q, kc, vc, out, n_head, n_head_kv, head_dim, dpos, kv_cap, sliding_window, scale);
}

void bf16_to_f16(const bf16 * x, __half * y, size_t n, cudaStream_t stream) {
    if (n == 0) {
        return;
    }
    const unsigned blocks = static_cast<unsigned>((n + kBlockThreads - 1) / kBlockThreads);
    bf16_to_f16_k<<<blocks, kBlockThreads, 0, stream>>>(x, y, n);
}

void f16_to_bf16(const __half * x, bf16 * y, size_t n, cudaStream_t stream) {
    if (n == 0) {
        return;
    }
    const unsigned blocks = static_cast<unsigned>((n + kBlockThreads - 1) / kBlockThreads);
    f16_to_bf16_k<<<blocks, kBlockThreads, 0, stream>>>(x, y, n);
}

void f32_to_bf16(const float * x, bf16 * y, size_t n, cudaStream_t stream) {
    if (n == 0) {
        return;
    }
    const unsigned blocks = static_cast<unsigned>((n + kBlockThreads - 1) / kBlockThreads);
    f32_to_bf16_k<<<blocks, kBlockThreads, 0, stream>>>(x, y, n);
}

void argmax_f32(const float * x, int n, uint32_t * out, cudaStream_t stream) {
    if (n <= 0) {
        return;
    }
    argmax_f32_k<<<1, kBlockThreads, 0, stream>>>(x, n, out);
}

}  // namespace tqllm_gemma4
