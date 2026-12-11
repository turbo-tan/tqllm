#include "mamba2_scan.cuh"

#include <cfloat>
#include <cmath>

namespace {

using tqllm_nemotron::bf16;
using tqllm_nemotron::f16;

__device__ __forceinline__ float to_f32(float v) { return v; }
__device__ __forceinline__ float to_f32(f16 v) { return __half2float(v); }
__device__ __forceinline__ float to_f32(bf16 v) { return __bfloat162float(v); }

template <typename T>
__device__ __forceinline__ T from_f32(float v);

template <>
__device__ __forceinline__ float from_f32<float>(float v) { return v; }

template <>
__device__ __forceinline__ f16 from_f32<f16>(float v) { return __float2half_rn(v); }

template <>
__device__ __forceinline__ bf16 from_f32<bf16>(float v) { return __float2bfloat16_rn(v); }

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

template <typename T>
__global__ void mamba2_conv1d_step_k(
    const T * __restrict__ xbc_in,
    float * __restrict__ conv_state,
    const float * __restrict__ conv_w,
    const float * __restrict__ conv_b,
    T * __restrict__ xbc_out,
    int d_conv_ch,
    int d_conv,
    int in_stride
) {
    const int seq = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d_conv_ch) {
        return;
    }

    const int hist = d_conv - 1;
    const float * w = conv_w + size_t(c) * d_conv;
    float * st = conv_state + (size_t(seq) * d_conv_ch + c) * hist;
    const float x_cur = to_f32(xbc_in[size_t(seq) * in_stride + c]);

    float acc = 0.0f;
    for (int k = 0; k < hist; ++k) {
        acc += st[k] * w[k];
    }
    acc += x_cur * w[hist];
    if (conv_b != nullptr) {
        acc += conv_b[c];
    }

    for (int k = 0; k < hist - 1; ++k) {
        st[k] = st[k + 1];
    }
    if (hist > 0) {
        st[hist - 1] = x_cur;
    }

    xbc_out[size_t(seq) * d_conv_ch + c] = from_f32<T>(silu_f32(acc));
}

// One warp (32 threads) per (seq, head, d); lanes reduce across d_state with warp shuffles.
template <typename T>
__global__ void mamba2_step_k(
    float * __restrict__ state,
    const T * __restrict__ xbc,
    const T * __restrict__ z,
    const T * __restrict__ dt_in,
    const float * __restrict__ dt_bias,
    const float * __restrict__ A,
    const float * __restrict__ D,
    float * __restrict__ y_gated,
    int n_head,
    int head_dim,
    int d_state,
    int n_group,
    int z_stride,
    int dt_stride,
    float dt_min
) {
    const int h = blockIdx.x;
    const int d = blockIdx.y;
    const int seq = blockIdx.z;
    const int lane = threadIdx.x;

    const int d_inner = n_head * head_dim;
    const int d_conv_ch = d_inner + 2 * n_group * d_state;
    const int g = h / (n_head / n_group);

    // GGUF ssm_a stores A = -exp(A_log) < 0 directly.
    const float dt_raw = to_f32(dt_in[size_t(seq) * dt_stride + h]) + dt_bias[h];
    float dt = softplus_f32(dt_raw);
    if (dt < dt_min) {
        dt = dt_min;
    }
    const float dA = expf(dt * A[h]);

    const size_t xbc_base = size_t(seq) * d_conv_ch;
    const float x_val = to_f32(xbc[xbc_base + h * head_dim + d]);
    const T * B_ptr = xbc + xbc_base + d_inner + size_t(g) * d_state;
    const T * C_ptr = B_ptr + size_t(n_group) * d_state;

    float * s_ptr = state + ((size_t(seq) * n_head + h) * head_dim + d) * d_state;

    float y_acc = 0.0f;
    for (int n = lane; n < d_state; n += 32) {
        const float b_val = to_f32(B_ptr[n]);
        const float c_val = to_f32(C_ptr[n]);
        const float s_new = dA * s_ptr[n] + (dt * b_val) * x_val;
        s_ptr[n] = s_new;
        y_acc += s_new * c_val;
    }

    for (int off = 16; off > 0; off >>= 1) {
        y_acc += __shfl_down_sync(0xffffffffu, y_acc, off);
    }

    if (lane == 0) {
        const float y_val = y_acc + D[h] * x_val;
        const float z_val = to_f32(z[size_t(seq) * z_stride + h * head_dim + d]);
        y_gated[size_t(seq) * d_inner + h * head_dim + d] = y_val * silu_f32(z_val);
    }
}

// Multi-token prefill conv1d for a single sequence: keeps history (d_conv <= 8) and weights in registers across t = 0..n_tok-1.
__global__ void mamba2_conv1d_prefill_bf16_k(
    const bf16 * __restrict__ xbc_in,
    float * __restrict__ conv_state,
    const float * __restrict__ conv_w,
    const float * __restrict__ conv_b,
    bf16 * __restrict__ xbc_out,
    int n_tok,
    int d_conv_ch,
    int d_conv,
    int in_stride
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d_conv_ch) {
        return;
    }
    const int hist = d_conv - 1;
    const float * w_ptr = conv_w + size_t(c) * d_conv;
    float * st_ptr = conv_state + size_t(c) * hist;
    const float bias = conv_b ? conv_b[c] : 0.0f;

    float w[8];
    float st[8];
    for (int k = 0; k < d_conv; ++k) {
        w[k] = w_ptr[k];
    }
    for (int k = 0; k < hist; ++k) {
        st[k] = st_ptr[k];
    }

    for (int t = 0; t < n_tok; ++t) {
        const float x_cur = to_f32(xbc_in[size_t(t) * in_stride + c]);
        float acc = bias;
        for (int k = 0; k < hist; ++k) {
            acc += st[k] * w[k];
        }
        acc += x_cur * w[hist];
        for (int k = 0; k < hist - 1; ++k) {
            st[k] = st[k + 1];
        }
        if (hist > 0) {
            st[hist - 1] = x_cur;
        }
        xbc_out[size_t(t) * d_conv_ch + c] = from_f32<bf16>(silu_f32(acc));
    }

    for (int k = 0; k < hist; ++k) {
        st_ptr[k] = st[k];
    }
}

// Multi-token prefill Mamba-2 selective scan for a single sequence (d_state <= 128):
// one warp per (head, d); keeps ssm_state in registers across all t = 0..n_tok-1.
__global__ void mamba2_scan_prefill_bf16_k(
    float * __restrict__ state,
    const bf16 * __restrict__ xbc,
    const bf16 * __restrict__ z,
    const bf16 * __restrict__ dt_in,
    const float * __restrict__ dt_bias,
    const float * __restrict__ A,
    const float * __restrict__ D,
    float * __restrict__ y_gated,
    int n_tok,
    int n_head,
    int head_dim,
    int d_state,
    int n_group,
    int z_stride,
    int dt_stride,
    float dt_min
) {
    const int h = blockIdx.x;
    const int d = blockIdx.y;
    const int lane = threadIdx.x;

    const int d_inner = n_head * head_dim;
    const int d_conv_ch = d_inner + 2 * n_group * d_state;
    const int g = h / (n_head / n_group);

    const float dt_b = dt_bias[h];
    const float a_h = A[h];
    const float d_h = D[h];

    float * s_ptr = state + (size_t(h) * head_dim + d) * d_state;
    float s_reg[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int n = lane + k * 32;
        s_reg[k] = (n < d_state) ? s_ptr[n] : 0.0f;
    }

    for (int t = 0; t < n_tok; ++t) {
        const float dt_raw = to_f32(dt_in[size_t(t) * dt_stride + h]) + dt_b;
        float dt = softplus_f32(dt_raw);
        if (dt < dt_min) {
            dt = dt_min;
        }
        const float dA = expf(dt * a_h);

        const size_t xbc_base = size_t(t) * d_conv_ch;
        const float x_val = to_f32(xbc[xbc_base + h * head_dim + d]);
        const bf16 * B_ptr = xbc + xbc_base + d_inner + size_t(g) * d_state;
        const bf16 * C_ptr = B_ptr + size_t(n_group) * d_state;

        float y_acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int n = lane + k * 32;
            if (n < d_state) {
                const float b_val = to_f32(B_ptr[n]);
                const float c_val = to_f32(C_ptr[n]);
                const float s_new = dA * s_reg[k] + (dt * b_val) * x_val;
                s_reg[k] = s_new;
                y_acc += s_new * c_val;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            y_acc += __shfl_down_sync(0xffffffffu, y_acc, off);
        }
        if (lane == 0) {
            const float y_val = y_acc + d_h * x_val;
            const float z_val = to_f32(z[size_t(t) * z_stride + h * head_dim + d]);
            y_gated[size_t(t) * d_inner + h * head_dim + d] = y_val * silu_f32(z_val);
        }
    }

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int n = lane + k * 32;
        if (n < d_state) {
            s_ptr[n] = s_reg[k];
        }
    }
}

__global__ void argmax_f32_k(const float * __restrict__ x, int n, uint32_t * __restrict__ out) {
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    float bv = -FLT_MAX;
    uint32_t bi = 0;
    for (int i = threadIdx.x; i < n; i += 256) {
        const float v = x[i];
        const uint32_t ui = static_cast<uint32_t>(i);
        if (v > bv || (v == bv && ui < bi)) {
            bv = v;
            bi = ui;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float gv = sv[0];
        uint32_t gi = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > gv || (sv[w] == gv && si[w] < gi)) {
                gv = sv[w];
                gi = si[w];
            }
        }
        *out = gi;
    }
}

template <typename T>
__global__ void mamba2_group_rmsnorm_k(
    const float * __restrict__ y_gated,
    const float * __restrict__ norm_w,
    T * __restrict__ out,
    int d_inner,
    int n_group,
    float eps
) {
    __shared__ float smem[256];
    const int g = blockIdx.x;
    const int seq = blockIdx.y;
    const int group_dim = d_inner / n_group;
    const int base = g * group_dim;

    const float * y_row = y_gated + size_t(seq) * d_inner + base;
    const float * w_row = norm_w + base;
    T * o_row = out + size_t(seq) * d_inner + base;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < group_dim; i += blockDim.x) {
        const float v = y_row[i];
        sum_sq += v * v;
    }
    smem[threadIdx.x] = sum_sq;
    __syncthreads();
    for (int d = blockDim.x / 2; d > 0; d >>= 1) {
        if (threadIdx.x < d) {
            smem[threadIdx.x] += smem[threadIdx.x + d];
        }
        __syncthreads();
    }

    const float inv_rms = rsqrtf(smem[0] / float(group_dim) + eps);
    for (int i = threadIdx.x; i < group_dim; i += blockDim.x) {
        o_row[i] = from_f32<T>((y_row[i] * inv_rms) * w_row[i]);
    }
}

template <typename T>
__global__ void relu2_mul_k(
    const T * __restrict__ x,
    const T * __restrict__ mul,
    T * __restrict__ y,
    size_t n,
    float scale
) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float v = to_f32(x[i]);
    float out_v = (v > 0.0f) ? (v * v) : 0.0f;
    if (mul != nullptr) {
        out_v *= to_f32(mul[i]);
    }
    y[i] = from_f32<T>(out_v * scale);
}

__global__ void gather_bf16_k(const bf16 * __restrict__ w, const uint32_t * __restrict__ tok, bf16 * __restrict__ y, int hidden) {
    const int r = blockIdx.y;
    const size_t src = size_t(tok[r]) * hidden;
    const size_t dst = size_t(r) * hidden;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hidden; i += gridDim.x * blockDim.x) {
        y[dst + i] = w[src + i];
    }
}

__global__ void rmsnorm_bf16_k(const bf16 * __restrict__ x, const float * __restrict__ w, bf16 * __restrict__ y, int n, float eps) {
    __shared__ float smem[256];
    const bf16 * xr = x + size_t(blockIdx.x) * n;
    bf16 * yr = y + size_t(blockIdx.x) * n;
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = __bfloat162float(xr[i]);
        sum_sq += v * v;
    }
    smem[threadIdx.x] = sum_sq;
    __syncthreads();
    for (int d = blockDim.x / 2; d > 0; d >>= 1) {
        if (threadIdx.x < d) {
            smem[threadIdx.x] += smem[threadIdx.x + d];
        }
        __syncthreads();
    }
    const float inv = rsqrtf(smem[0] / float(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        yr[i] = __float2bfloat16_rn((__bfloat162float(xr[i]) * inv) * w[i]);
    }
}

__global__ void cache_write_bf16_k(
    const bf16 * __restrict__ k, const bf16 * __restrict__ v,
    bf16 * __restrict__ kc, bf16 * __restrict__ vc,
    int kv_dim, const int * __restrict__ dpos
) {
    const int r = blockIdx.y;
    const size_t dst = size_t(*dpos + r) * kv_dim;
    const size_t src = size_t(r) * kv_dim;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < kv_dim; i += gridDim.x * blockDim.x) {
        kc[dst + i] = k[src + i];
        vc[dst + i] = v[src + i];
    }
}

__global__ void residual_add_bf16_k(bf16 * __restrict__ x, const bf16 * __restrict__ y, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + __bfloat162float(y[i]));
    }
}

__global__ void add_bias_bf16_k(bf16 * __restrict__ y, const float * __restrict__ bias, int cols) {
    const int r = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < cols) {
        const size_t idx = size_t(r) * cols + c;
        y[idx] = __float2bfloat16_rn(__bfloat162float(y[idx]) + bias[c]);
    }
}

__global__ void bf16_to_f16_k(const bf16 * __restrict__ x, f16 * __restrict__ y, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = __float2half_rn(__bfloat162float(x[i]));
    }
}

__global__ void f16_to_bf16_k(const f16 * __restrict__ x, bf16 * __restrict__ y, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = __float2bfloat16_rn(__half2float(x[i]));
    }
}

__global__ void moe_weighted_sum_bf16_k(
    const bf16 * __restrict__ exp_out,
    const float * __restrict__ weights,
    bf16 * __restrict__ out,
    int topk,
    int dim
) {
    const int r = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= dim) {
        return;
    }
    const bf16 * row_exp = exp_out + size_t(r) * topk * dim;
    const float * row_w = weights + size_t(r) * topk;
    float acc = 0.0f;
    for (int k = 0; k < topk; ++k) {
        acc += row_w[k] * __bfloat162float(row_exp[size_t(k) * dim + j]);
    }
    out[size_t(r) * dim + j] = __float2bfloat16_rn(acc);
}

template <typename T>
void launch_conv1d(
    const T * xbc_in, float * conv_state, const float * conv_w, const float * conv_b,
    T * xbc_out, int n_seqs, int d_conv_ch, int d_conv, int in_stride, cudaStream_t stream
) {
    if (n_seqs <= 0 || d_conv_ch <= 0 || d_conv <= 0) {
        return;
    }
    const dim3 grid{static_cast<unsigned>((d_conv_ch + 255) / 256), static_cast<unsigned>(n_seqs)};
    mamba2_conv1d_step_k<T><<<grid, 256, 0, stream>>>(
        xbc_in, conv_state, conv_w, conv_b, xbc_out, d_conv_ch, d_conv, in_stride);
}

template <typename T>
void launch_step(
    float * state, const T * xbc, const T * z, const T * dt_in,
    const float * dt_bias, const float * A, const float * D, float * y_gated,
    int n_seqs, int n_head, int head_dim, int d_state, int n_group,
    int z_stride, int dt_stride, float dt_min, cudaStream_t stream
) {
    if (n_seqs <= 0 || n_head <= 0 || head_dim <= 0 || d_state <= 0 || n_group <= 0) {
        return;
    }
    const dim3 grid{static_cast<unsigned>(n_head), static_cast<unsigned>(head_dim), static_cast<unsigned>(n_seqs)};
    mamba2_step_k<T><<<grid, 32, 0, stream>>>(
        state, xbc, z, dt_in, dt_bias, A, D, y_gated,
        n_head, head_dim, d_state, n_group, z_stride, dt_stride, dt_min);
}

template <typename T>
void launch_group_rmsnorm(
    const float * y_gated, const float * norm_w, T * out,
    int n_seqs, int d_inner, int n_group, float eps, cudaStream_t stream
) {
    if (n_seqs <= 0 || d_inner <= 0 || n_group <= 0) {
        return;
    }
    const dim3 grid{static_cast<unsigned>(n_group), static_cast<unsigned>(n_seqs)};
    mamba2_group_rmsnorm_k<T><<<grid, 256, 0, stream>>>(y_gated, norm_w, out, d_inner, n_group, eps);
}

template <typename T>
void launch_relu2_mul(const T * x, const T * mul, T * y, size_t n, float scale, cudaStream_t stream) {
    if (n == 0) {
        return;
    }
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    relu2_mul_k<T><<<blocks, 256, 0, stream>>>(x, mul, y, n, scale);
}

}  // namespace

namespace tqllm_nemotron {

void mamba2_conv1d_step_bf16(
    const bf16 * xbc_in, float * conv_state, const float * conv_w, const float * conv_b,
    bf16 * xbc_out, int n_seqs, int d_conv_ch, int d_conv, int in_stride, cudaStream_t stream
) {
    launch_conv1d(xbc_in, conv_state, conv_w, conv_b, xbc_out, n_seqs, d_conv_ch, d_conv, in_stride, stream);
}

void mamba2_conv1d_step_f16(
    const f16 * xbc_in, float * conv_state, const float * conv_w, const float * conv_b,
    f16 * xbc_out, int n_seqs, int d_conv_ch, int d_conv, int in_stride, cudaStream_t stream
) {
    launch_conv1d(xbc_in, conv_state, conv_w, conv_b, xbc_out, n_seqs, d_conv_ch, d_conv, in_stride, stream);
}

void mamba2_conv1d_step_f32(
    const float * xbc_in, float * conv_state, const float * conv_w, const float * conv_b,
    float * xbc_out, int n_seqs, int d_conv_ch, int d_conv, int in_stride, cudaStream_t stream
) {
    launch_conv1d(xbc_in, conv_state, conv_w, conv_b, xbc_out, n_seqs, d_conv_ch, d_conv, in_stride, stream);
}

void mamba2_conv1d_prefill_bf16(
    const bf16 * xbc_in, float * conv_state, const float * conv_w, const float * conv_b,
    bf16 * xbc_out, int n_tok, int d_conv_ch, int d_conv, int in_stride, cudaStream_t stream
) {
    if (n_tok <= 0 || d_conv_ch <= 0 || d_conv <= 0) {
        return;
    }
    if (d_conv <= 8) {
        const unsigned blocks = static_cast<unsigned>((d_conv_ch + 255) / 256);
        mamba2_conv1d_prefill_bf16_k<<<blocks, 256, 0, stream>>>(
            xbc_in, conv_state, conv_w, conv_b, xbc_out, n_tok, d_conv_ch, d_conv, in_stride);
        return;
    }
    for (int t = 0; t < n_tok; ++t) {
        launch_conv1d(xbc_in + size_t(t) * in_stride, conv_state, conv_w, conv_b,
                      xbc_out + size_t(t) * d_conv_ch, 1, d_conv_ch, d_conv, in_stride, stream);
    }
}

void mamba2_step_bf16(
    float * state, const bf16 * xbc, const bf16 * z, const bf16 * dt_in,
    const float * dt_bias, const float * A, const float * D, float * y_gated,
    int n_seqs, int n_head, int head_dim, int d_state, int n_group,
    int z_stride, int dt_stride, float dt_min, cudaStream_t stream
) {
    launch_step(state, xbc, z, dt_in, dt_bias, A, D, y_gated,
                n_seqs, n_head, head_dim, d_state, n_group, z_stride, dt_stride, dt_min, stream);
}

void mamba2_step_f16(
    float * state, const f16 * xbc, const f16 * z, const f16 * dt_in,
    const float * dt_bias, const float * A, const float * D, float * y_gated,
    int n_seqs, int n_head, int head_dim, int d_state, int n_group,
    int z_stride, int dt_stride, float dt_min, cudaStream_t stream
) {
    launch_step(state, xbc, z, dt_in, dt_bias, A, D, y_gated,
                n_seqs, n_head, head_dim, d_state, n_group, z_stride, dt_stride, dt_min, stream);
}

void mamba2_step_f32(
    float * state, const float * xbc, const float * z, const float * dt_in,
    const float * dt_bias, const float * A, const float * D, float * y_gated,
    int n_seqs, int n_head, int head_dim, int d_state, int n_group,
    int z_stride, int dt_stride, float dt_min, cudaStream_t stream
) {
    launch_step(state, xbc, z, dt_in, dt_bias, A, D, y_gated,
                n_seqs, n_head, head_dim, d_state, n_group, z_stride, dt_stride, dt_min, stream);
}

void mamba2_scan_prefill_bf16(
    float * state, const bf16 * xbc, const bf16 * z, const bf16 * dt_in,
    const float * dt_bias, const float * A, const float * D, float * y_gated,
    int n_tok, int n_head, int head_dim, int d_state, int n_group,
    int z_stride, int dt_stride, float dt_min, cudaStream_t stream
) {
    if (n_tok <= 0 || n_head <= 0 || head_dim <= 0 || d_state <= 0) {
        return;
    }
    if (d_state <= 128) {
        const dim3 grid{static_cast<unsigned>(n_head), static_cast<unsigned>(head_dim)};
        mamba2_scan_prefill_bf16_k<<<grid, 32, 0, stream>>>(
            state, xbc, z, dt_in, dt_bias, A, D, y_gated,
            n_tok, n_head, head_dim, d_state, n_group, z_stride, dt_stride, dt_min);
        return;
    }
    const int d_inner = n_head * head_dim;
    const int d_conv_ch = d_inner + 2 * n_group * d_state;
    for (int t = 0; t < n_tok; ++t) {
        launch_step(state, xbc + size_t(t) * d_conv_ch, z + size_t(t) * z_stride, dt_in + size_t(t) * dt_stride,
                    dt_bias, A, D, y_gated + size_t(t) * d_inner,
                    1, n_head, head_dim, d_state, n_group, z_stride, dt_stride, dt_min, stream);
    }
}

void mamba2_group_rmsnorm_bf16(
    const float * y_gated, const float * norm_w, bf16 * out,
    int n_seqs, int d_inner, int n_group, float eps, cudaStream_t stream
) {
    launch_group_rmsnorm(y_gated, norm_w, out, n_seqs, d_inner, n_group, eps, stream);
}

void mamba2_group_rmsnorm_f16(
    const float * y_gated, const float * norm_w, f16 * out,
    int n_seqs, int d_inner, int n_group, float eps, cudaStream_t stream
) {
    launch_group_rmsnorm(y_gated, norm_w, out, n_seqs, d_inner, n_group, eps, stream);
}

void mamba2_group_rmsnorm_f32(
    const float * y_gated, const float * norm_w, float * out,
    int n_seqs, int d_inner, int n_group, float eps, cudaStream_t stream
) {
    launch_group_rmsnorm(y_gated, norm_w, out, n_seqs, d_inner, n_group, eps, stream);
}

void relu2_mul_bf16(const bf16 * x, const bf16 * mul, bf16 * y, size_t n, float scale, cudaStream_t stream) {
    launch_relu2_mul(x, mul, y, n, scale, stream);
}

void relu2_mul_f16(const f16 * x, const f16 * mul, f16 * y, size_t n, float scale, cudaStream_t stream) {
    launch_relu2_mul(x, mul, y, n, scale, stream);
}

void relu2_mul_f32(const float * x, const float * mul, float * y, size_t n, float scale, cudaStream_t stream) {
    launch_relu2_mul(x, mul, y, n, scale, stream);
}

void gather_bf16(const bf16 * table, const uint32_t * tokens, bf16 * y, int rows, int hidden, cudaStream_t stream) {
    if (rows <= 0 || hidden <= 0) return;
    const dim3 grid{static_cast<unsigned>((hidden + 255) / 256), static_cast<unsigned>(rows)};
    gather_bf16_k<<<grid, 256, 0, stream>>>(table, tokens, y, hidden);
}

void rmsnorm_bf16(const bf16 * x, const float * w, bf16 * y, int rows, int n, float eps, cudaStream_t stream) {
    if (rows <= 0 || n <= 0) return;
    rmsnorm_bf16_k<<<static_cast<unsigned>(rows), 256, 0, stream>>>(x, w, y, n, eps);
}

void cache_write_bf16(const bf16 * k, const bf16 * v, bf16 * kc, bf16 * vc, int rows, int kv_dim, const int * dpos, cudaStream_t stream) {
    if (rows <= 0 || kv_dim <= 0) return;
    const dim3 grid{static_cast<unsigned>((kv_dim + 255) / 256), static_cast<unsigned>(rows)};
    cache_write_bf16_k<<<grid, 256, 0, stream>>>(k, v, kc, vc, kv_dim, dpos);
}

void residual_add_bf16(bf16 * x, const bf16 * y, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    residual_add_bf16_k<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(x, y, n);
}

void add_bias_bf16(bf16 * y, const float * bias, int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0 || bias == nullptr) return;
    const dim3 grid{static_cast<unsigned>((cols + 255) / 256), static_cast<unsigned>(rows)};
    add_bias_bf16_k<<<grid, 256, 0, stream>>>(y, bias, cols);
}

void bf16_to_f16(const bf16 * x, f16 * y, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    bf16_to_f16_k<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(x, y, n);
}

void f16_to_bf16(const f16 * x, bf16 * y, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    f16_to_bf16_k<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(x, y, n);
}

void moe_weighted_sum_bf16(const bf16 * exp_out, const float * weights, bf16 * out, int rows, int topk, int dim, cudaStream_t stream) {
    if (rows <= 0 || topk <= 0 || dim <= 0) return;
    const dim3 grid{static_cast<unsigned>((dim + 255) / 256), static_cast<unsigned>(rows)};
    moe_weighted_sum_bf16_k<<<grid, 256, 0, stream>>>(exp_out, weights, out, topk, dim);
}

void argmax_f32(const float * x, int n, uint32_t * out, cudaStream_t stream) {
    if (n <= 0) return;
    argmax_f32_k<<<1, 256, 0, stream>>>(x, n, out);
}

}  // namespace tqllm_nemotron
