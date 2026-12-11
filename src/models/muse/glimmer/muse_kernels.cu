#include "muse_kernels.cuh"

namespace {
using tqllm_muse::bf16;

__global__ void muse_gather_k(const bf16 * w, const uint32_t * tok, bf16 * y, int hidden) {
    const int r = blockIdx.y;
    const size_t src_row = size_t(tok[r]) * size_t(hidden);
    const size_t dst_row = size_t(r) * size_t(hidden);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hidden; i += gridDim.x * blockDim.x) {
        y[dst_row + i] = w[src_row + i];
    }
}

__global__ void muse_rms_scaleless_k(const bf16 * x, bf16 * y, int n, float eps) {
    __shared__ float s[256];
    const bf16 * xr = x + size_t(blockIdx.x) * size_t(n);
    bf16 * yr = y + size_t(blockIdx.x) * size_t(n);
    float v = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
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
    const float inv = rsqrtf(s[0] / float(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        yr[i] = __float2bfloat16_rn(__bfloat162float(xr[i]) * inv);
    }
}

__global__ void muse_rms_centered_k(const bf16 * x, const bf16 * w, bf16 * y, int n, float eps, float offset) {
    __shared__ float s[256];
    const bf16 * xr = x + size_t(blockIdx.x) * size_t(n);
    bf16 * yr = y + size_t(blockIdx.x) * size_t(n);
    float v = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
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
    const float inv = rsqrtf(s[0] / float(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float scale = __bfloat162float(w[i]) + offset;
        yr[i] = __float2bfloat16_rn(scale * (__bfloat162float(xr[i]) * inv));
    }
}

__global__ void muse_qk_norm_k(const bf16 * x, const bf16 * w, bf16 * y, int head_dim, float eps) {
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
        yr[i] = __float2bfloat16_rn(__bfloat162float(w[i]) * (__bfloat162float(xr[i]) * inv));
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

__global__ void muse_attn_sigmoid_gate_k(const bf16 * attn_out, const bf16 * gate, bf16 * y, size_t n) {
    const size_t i = size_t(blockIdx.x) * size_t(blockDim.x) + threadIdx.x;
    if (i < n) {
        const float g = __bfloat162float(gate[i]);
        const float sig = 1.0f / (1.0f + expf(-g));
        y[i] = __float2bfloat16_rn(__bfloat162float(attn_out[i]) * sig);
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

}  // namespace

namespace tqllm_muse {

void gather(const bf16 * table, const uint32_t * tokens, bf16 * y, int rows, int hidden, cudaStream_t s) {
    muse_gather_k<<<dim3((hidden + 255) / 256, rows), 256, 0, s>>>(table, tokens, y, hidden);
}

void rms_scaleless(const bf16 * x, bf16 * y, int rows, int n, float eps, cudaStream_t s) {
    muse_rms_scaleless_k<<<rows, 256, 0, s>>>(x, y, n, eps);
}

void rms_centered(const bf16 * x, const bf16 * w, bf16 * y, int rows, int n, float eps, float offset, cudaStream_t s) {
    muse_rms_centered_k<<<rows, 256, 0, s>>>(x, w, y, n, eps, offset);
}

void qk_norm(const bf16 * x, const bf16 * w, bf16 * y, int rows, int heads, int head_dim, float eps, cudaStream_t s) {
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

void attn_sigmoid_gate(const bf16 * attn_out, const bf16 * gate, bf16 * y, size_t n, cudaStream_t s) {
    muse_attn_sigmoid_gate_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(attn_out, gate, y, n);
}

void swiglu(const bf16 * gate, const bf16 * up, bf16 * y, size_t n, cudaStream_t s) {
    muse_swiglu_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(gate, up, y, n);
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

void bf16_to_f16(const bf16 * x, __half * y, size_t n, cudaStream_t s) {
    muse_to_f16_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(x, y, n);
}

void f16_to_bf16(const __half * x, bf16 * y, size_t n, cudaStream_t s) {
    muse_from_f16_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(x, y, n);
}

void bf16_to_f32(const bf16 * x, float * y, size_t n, cudaStream_t s) {
    muse_to_f32_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(x, y, n);
}

}  // namespace tqllm_muse
