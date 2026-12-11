#include "mamba2_scan.cuh"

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
    const unsigned blocks = unsigned((n + 255) / 256);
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

}  // namespace tqllm_nemotron
