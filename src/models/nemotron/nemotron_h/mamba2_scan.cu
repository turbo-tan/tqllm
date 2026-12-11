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

// Eight warps (dim3(32, 8) = 256 threads) per CTA: each warp handles one (seq, head, d) row and shares B/C/dt/A/D in L1.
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
    const int d = int(blockIdx.y) * 8 + int(threadIdx.y);
    const int seq = blockIdx.z;
    const int lane = threadIdx.x;
    if (d >= head_dim) {
        return;
    }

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
// eight warps (dim3(32, 8) = 256 threads) per CTA; each warp keeps ssm_state in registers across all t = 0..n_tok-1.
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
    const int d = int(blockIdx.y) * 8 + int(threadIdx.y);
    const int lane = threadIdx.x;
    if (d >= head_dim) {
        return;
    }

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

__device__ __forceinline__ float block_reduce_sum_256(float val) {
    __shared__ float ws[8];
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, off);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        ws[warp] = val;
    }
    __syncthreads();
    float tot = (threadIdx.x < 8) ? ws[threadIdx.x] : 0.0f;
    if (warp == 0) {
        for (int off = 4; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xffffffffu, tot, off);
        }
        if (lane == 0) {
            ws[0] = tot;
        }
    }
    __syncthreads();
    return ws[0];
}

template <typename T>
__global__ void mamba2_group_rmsnorm_k(
    const float * __restrict__ y_gated,
    const float * __restrict__ norm_w,
    T * __restrict__ out,
    int d_inner,
    int n_group,
    float eps,
    f16 * __restrict__ out_h = nullptr
) {
    const int g = blockIdx.x;
    const int seq = blockIdx.y;
    const int group_dim = d_inner / n_group;
    const int base = g * group_dim;

    const float * y_row = y_gated + size_t(seq) * d_inner + base;
    const float * w_row = norm_w + base;
    T * o_row = out + size_t(seq) * d_inner + base;
    f16 * oh_row = out_h ? (out_h + size_t(seq) * d_inner + base) : nullptr;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < group_dim; i += blockDim.x) {
        const float v = y_row[i];
        sum_sq += v * v;
    }
    const float inv_rms = rsqrtf(block_reduce_sum_256(sum_sq) / float(group_dim) + eps);
    for (int i = threadIdx.x; i < group_dim; i += blockDim.x) {
        const T ov = from_f32<T>((y_row[i] * inv_rms) * w_row[i]);
        o_row[i] = ov;
        if (oh_row != nullptr) {
            oh_row[i] = __float2half_rn(to_f32(ov));
        }
    }
}

template <typename T>
__global__ void relu2_mul_k(
    const T * __restrict__ x,
    const T * __restrict__ mul,
    T * __restrict__ y,
    size_t n,
    float scale,
    f16 * __restrict__ y_h = nullptr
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
    const T ov = from_f32<T>(out_v * scale);
    y[i] = ov;
    if (y_h != nullptr) {
        y_h[i] = __float2half_rn(to_f32(ov));
    }
}

__global__ void gather_bf16_k(const bf16 * __restrict__ w, const uint32_t * __restrict__ tok, bf16 * __restrict__ y, int hidden) {
    const int r = blockIdx.y;
    const size_t src = size_t(tok[r]) * hidden;
    const size_t dst = size_t(r) * hidden;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hidden; i += gridDim.x * blockDim.x) {
        y[dst + i] = w[src + i];
    }
}

__device__ __forceinline__ int dp4a_s8(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    const int8_t * pa = reinterpret_cast<const int8_t *>(&a);
    const int8_t * pb = reinterpret_cast<const int8_t *>(&b);
    return c + int(pa[0]) * int(pb[0]) + int(pa[1]) * int(pb[1]) + int(pa[2]) * int(pb[2]) + int(pa[3]) * int(pb[3]);
#endif
}

__device__ __forceinline__ void quantize_row_q8_1_warp(
    const bf16 * __restrict__ yr,
    int8_t * __restrict__ qdst,
    float2 * __restrict__ dsdst,
    int nb,
    int warp,
    int lane,
    int nwarps
) {
    for (int b = warp; b < nb; b += nwarps) {
        const float v = __bfloat162float(yr[b * 32 + lane]);
        float amax = fabsf(v);
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const float d = amax * (1.0f / 127.0f);
        const int q = (amax > 0.0f) ? __float2int_rn(v * (127.0f / amax)) : 0;
        qdst[b * 32 + lane] = static_cast<int8_t>(q);
        int sq = q;
        for (int off = 16; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, off);
        }
        if (lane == 0) {
            dsdst[b] = make_float2(d, d * static_cast<float>(sq));
        }
    }
}

__global__ void __launch_bounds__(256) quantize_q8_1_bf16_k(
    const bf16 * __restrict__ x,
    int8_t * __restrict__ q_out,
    float2 * __restrict__ ds_out,
    int n_blocks
) {
    const int b = int(blockIdx.x) * 8 + int(threadIdx.x >> 5);
    const int lane = int(threadIdx.x & 31);
    if (b >= n_blocks) {
        return;
    }
    const float v = __bfloat162float(x[size_t(b) * 32 + lane]);
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float d = amax * (1.0f / 127.0f);
    const int q = (amax > 0.0f) ? __float2int_rn(v * (127.0f / amax)) : 0;
    q_out[size_t(b) * 32 + lane] = static_cast<int8_t>(q);
    int sq = q;
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    if (lane == 0) {
        ds_out[b] = make_float2(d, d * static_cast<float>(sq));
    }
}

__device__ __forceinline__ int dp4a_u5_block(const uint4 & w4, uint32_t hi, const int4 & x0, const int4 & x1) {
    auto expand4 = [](uint32_t nib) -> uint32_t {
        return (((nib & 0xFu) * 0x00204081u) & 0x01010101u) << 4;
    };
    int s = 0;
    s = dp4a_s8(static_cast<int>((w4.x & 0x0F0F0F0Fu) | expand4(hi >> 0)), x0.x, s);
    s = dp4a_s8(static_cast<int>(((w4.x >> 4) & 0x0F0F0F0Fu) | expand4(hi >> 4)), x0.y, s);
    s = dp4a_s8(static_cast<int>((w4.y & 0x0F0F0F0Fu) | expand4(hi >> 8)), x0.z, s);
    s = dp4a_s8(static_cast<int>(((w4.y >> 4) & 0x0F0F0F0Fu) | expand4(hi >> 12)), x0.w, s);
    s = dp4a_s8(static_cast<int>((w4.z & 0x0F0F0F0Fu) | expand4(hi >> 16)), x1.x, s);
    s = dp4a_s8(static_cast<int>(((w4.z >> 4) & 0x0F0F0F0Fu) | expand4(hi >> 20)), x1.y, s);
    s = dp4a_s8(static_cast<int>((w4.w & 0x0F0F0F0Fu) | expand4(hi >> 24)), x1.z, s);
    s = dp4a_s8(static_cast<int>(((w4.w >> 4) & 0x0F0F0F0Fu) | expand4(hi >> 28)), x1.w, s);
    return s;
}

__device__ __forceinline__ int dp4a_q8_block(const int4 & w0, const int4 & w1, const int4 & x0, const int4 & x1) {
    int s = 0;
    s = dp4a_s8(w0.x, x0.x, s);
    s = dp4a_s8(w0.y, x0.y, s);
    s = dp4a_s8(w0.z, x0.z, s);
    s = dp4a_s8(w0.w, x0.w, s);
    s = dp4a_s8(w1.x, x1.x, s);
    s = dp4a_s8(w1.y, x1.y, s);
    s = dp4a_s8(w1.z, x1.z, s);
    s = dp4a_s8(w1.w, x1.w, s);
    return s;
}

// Coalesced warp-per-row-pair single-token INT8 dp4a matvec for Q8E (18), U5H (19), and U5S (20).
// All 32 lanes of a warp walk contiguous 32-weight blocks b = lane, lane + 32, ... of RPW adjacent rows,
// achieving 100% coalesced 512-byte / 1024-byte DRAM bursts on untiled rows (including cols = 1856).
template <int FMT, typename OUT, bool GROUPED, int RPW>
__global__ void __launch_bounds__(128) dp4a_matvec_k(
    const void * __restrict__ w,
    const void * __restrict__ aux,
    const int8_t * __restrict__ xq,
    const float2 * __restrict__ xds,
    OUT * __restrict__ y,
    int rows,
    int nb,
    const int * __restrict__ expert_ids,
    bool per_expert_input
) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int row0 = (int(blockIdx.x) * 4 + warp) * RPW;
    if (row0 >= rows) {
        return;
    }

    int src_row_base = 0;
    const int4 * xq_vec = reinterpret_cast<const int4 *>(xq);
    const float2 * xds_row = xds;
    OUT * y_row = y;
    if constexpr (GROUPED) {
        const int g = blockIdx.y;
        const int exp_id = expert_ids[g];
        if (exp_id < 0) {
            return;
        }
        src_row_base = exp_id * rows;
        if (per_expert_input) {
            xq_vec += size_t(g) * nb * 2;
            xds_row += size_t(g) * nb;
        }
        y_row += size_t(g) * rows;
    }

    float acc[RPW] = {};
    for (int b = lane; b < nb; b += 32) {
        const int4 x0 = __ldg(xq_vec + b * 2 + 0);
        const int4 x1 = __ldg(xq_vec + b * 2 + 1);
        const float2 ds = __ldg(xds_row + b);
#pragma unroll
        for (int p = 0; p < RPW; ++p) {
            const int r = row0 + p;
            if (r < rows) {
                const int64_t sr = int64_t(src_row_base + r);
                if constexpr (FMT == 18) {
                    const int4 * rw = static_cast<const int4 *>(w) + sr * nb * 2;
                    const __half * rsc = static_cast<const __half *>(aux) + sr * nb;
                    const int4 w0 = __ldg(rw + b * 2 + 0);
                    const int4 w1 = __ldg(rw + b * 2 + 1);
                    const float dw = __half2float(__ldg(rsc + b));
                    acc[p] += (dw * ds.x) * static_cast<float>(dp4a_q8_block(w0, w1, x0, x1));
                } else if constexpr (FMT == 19) {
                    const uint4 * rw = static_cast<const uint4 *>(w) + sr * nb;
                    const uint2 * raux = static_cast<const uint2 *>(aux) + sr * nb;
                    const uint4 w4 = __ldg(rw + b);
                    const uint2 qa = __ldg(raux + b);
                    const __half2 hsm = *reinterpret_cast<const __half2 *>(&qa.y);
                    const float dw = __half2float(__low2half(hsm));
                    const float mw = __half2float(__high2half(hsm));
                    acc[p] += (dw * ds.x) * static_cast<float>(dp4a_u5_block(w4, qa.x, x0, x1)) + mw * ds.y;
                } else {
                    const uint4 * rw = static_cast<const uint4 *>(w) + sr * nb;
                    const uint8_t * raux = static_cast<const uint8_t *>(aux) + sr * nb * 6;
                    const uint4 w4 = __ldg(rw + b);
                    const uint32_t hi = __ldg(reinterpret_cast<const uint32_t *>(raux) + b);
                    const float dw = __half2float(__ldg(reinterpret_cast<const __half *>(raux + nb * 4) + b));
                    acc[p] += dw * (ds.x * static_cast<float>(dp4a_u5_block(w4, hi, x0, x1)) - 16.0f * ds.y);
                }
            }
        }
    }

#pragma unroll
    for (int p = 0; p < RPW; ++p) {
        for (int off = 16; off > 0; off >>= 1) {
            acc[p] += __shfl_xor_sync(0xffffffffu, acc[p], off);
        }
        if (lane == 0 && (row0 + p) < rows) {
            y_row[row0 + p] = from_f32<OUT>(acc[p]);
        }
    }
}

template <typename OUT, bool GROUPED>
void launch_dp4a_matvec(
    int fmt, const void * w, const void * aux, const int8_t * xq, const float2 * xds,
    OUT * y, int rows, int cols, const int * expert_ids, int topk, bool per_expert_input,
    cudaStream_t stream
) {
    if (rows <= 0 || cols <= 0 || (cols & 31) != 0) return;
    const int nb = cols >> 5;
    const unsigned gy = GROUPED ? static_cast<unsigned>(topk) : 1u;
    const dim3 block{32u, 4u, 1u};
    if (rows >= 512) {
        const dim3 grid{static_cast<unsigned>((rows + 7) / 8), gy, 1u};
        if (fmt == 18) dp4a_matvec_k<18, OUT, GROUPED, 2><<<grid, block, 0, stream>>>(w, aux, xq, xds, y, rows, nb, expert_ids, per_expert_input);
        else if (fmt == 19) dp4a_matvec_k<19, OUT, GROUPED, 2><<<grid, block, 0, stream>>>(w, aux, xq, xds, y, rows, nb, expert_ids, per_expert_input);
        else if (fmt == 20) dp4a_matvec_k<20, OUT, GROUPED, 2><<<grid, block, 0, stream>>>(w, aux, xq, xds, y, rows, nb, expert_ids, per_expert_input);
    } else {
        const dim3 grid{static_cast<unsigned>((rows + 3) / 4), gy, 1u};
        if (fmt == 18) dp4a_matvec_k<18, OUT, GROUPED, 1><<<grid, block, 0, stream>>>(w, aux, xq, xds, y, rows, nb, expert_ids, per_expert_input);
        else if (fmt == 19) dp4a_matvec_k<19, OUT, GROUPED, 1><<<grid, block, 0, stream>>>(w, aux, xq, xds, y, rows, nb, expert_ids, per_expert_input);
        else if (fmt == 20) dp4a_matvec_k<20, OUT, GROUPED, 1><<<grid, block, 0, stream>>>(w, aux, xq, xds, y, rows, nb, expert_ids, per_expert_input);
    }
}

__global__ void rmsnorm_bf16_k(
    const bf16 * __restrict__ x,
    const float * __restrict__ w,
    bf16 * __restrict__ y,
    int n,
    float eps,
    f16 * __restrict__ y_h,
    int8_t * __restrict__ q8_out,
    float2 * __restrict__ ds_out
) {
    const bf16 * xr = x + size_t(blockIdx.x) * n;
    bf16 * yr = y + size_t(blockIdx.x) * n;
    f16 * yhr = y_h ? (y_h + size_t(blockIdx.x) * n) : nullptr;
    float sum_sq = 0.0f;

    // Fast 128-bit vectorized register-cached path for 8-aligned hidden dims up to 4096 (e.g. 2688, 4096).
    if ((n & 7) == 0 && n <= 4096 && ((reinterpret_cast<uintptr_t>(xr) | reinterpret_cast<uintptr_t>(yr) |
                                       reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(yhr)) & 15u) == 0) {
        const int nvec = n >> 3;
        float reg[2][8];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int vi = int(threadIdx.x) + p * 256;
            if (vi < nvec) {
                const uint4 raw = reinterpret_cast<const uint4 *>(xr)[vi];
                const bf16 * bv = reinterpret_cast<const bf16 *>(&raw);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float fv = __bfloat162float(bv[e]);
                    reg[p][e] = fv;
                    sum_sq += fv * fv;
                }
            }
        }
        const float inv = rsqrtf(block_reduce_sum_256(sum_sq) / float(n) + eps);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int vi = int(threadIdx.x) + p * 256;
            if (vi < nvec) {
                const float4 w0 = reinterpret_cast<const float4 *>(w)[vi * 2];
                const float4 w1 = reinterpret_cast<const float4 *>(w)[vi * 2 + 1];
                const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                __align__(16) bf16 obv[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    obv[e] = __float2bfloat16_rn((reg[p][e] * inv) * wf[e]);
                }
                reinterpret_cast<uint4 *>(yr)[vi] = *reinterpret_cast<const uint4 *>(obv);
                if (yhr != nullptr) {
                    __align__(16) f16 ohv[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        ohv[e] = __float2half_rn(__bfloat162float(obv[e]));
                    }
                    reinterpret_cast<uint4 *>(yhr)[vi] = *reinterpret_cast<const uint4 *>(ohv);
                }
            }
        }
    } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const float v = __bfloat162float(xr[i]);
            sum_sq += v * v;
        }
        const float inv = rsqrtf(block_reduce_sum_256(sum_sq) / float(n) + eps);
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const bf16 ov = __float2bfloat16_rn((__bfloat162float(xr[i]) * inv) * w[i]);
            yr[i] = ov;
            if (yhr != nullptr) {
                yhr[i] = __float2half_rn(__bfloat162float(ov));
            }
        }
    }

    if (q8_out != nullptr && ds_out != nullptr && (n & 31) == 0) {
        __syncthreads();
        const int nb = n >> 5;
        quantize_row_q8_1_warp(
            yr,
            q8_out + size_t(blockIdx.x) * n,
            ds_out + size_t(blockIdx.x) * nb,
            nb,
            int(threadIdx.x >> 5),
            int(threadIdx.x & 31),
            8);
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

// Tiled shared-KV online-softmax causal NoPE GQA prefill kernel (HD = 128 or 256).
// 8 warps (dim3(32, 8) = 256 threads) process up to 16 GQA query heads of one (kv_head, query_token) pair while
// sharing 16-key K and V tiles in shared memory (16x KV reuse for Nemotron-3-Nano 32Q / 2KV).
template <int HD>
__global__ void __launch_bounds__(256) nope_gqa_prefill_bf16_k(
    const bf16 * __restrict__ q,
    const bf16 * __restrict__ kc,
    const bf16 * __restrict__ vc,
    bf16 * __restrict__ out,
    const int * __restrict__ dpos,
    int n_head,
    int n_head_kv,
    float scale
) {
    constexpr int TILE_K = 16;
    constexpr int ELEMS = HD / 32;
    __shared__ float ks[TILE_K][HD + 4];
    __shared__ float vs[TILE_K][HD + 4];

    const int kv_h = blockIdx.x;
    const int t_q = blockIdx.y;
    const int g_base = int(blockIdx.z) * 16;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    const int gqa = n_head / n_head_kv;
    const int kv_stride = n_head_kv * HD;
    const int n_keys = *dpos + t_q + 1;

    const int gh0 = g_base + 2 * warp;
    const int gh1 = gh0 + 1;
    const bool act0 = (gh0 < gqa);
    const bool act1 = (gh1 < gqa);
    const int qh0 = kv_h * gqa + gh0;
    const int qh1 = kv_h * gqa + gh1;
    const int d0 = lane * ELEMS;

    float q0[ELEMS] = {};
    float q1[ELEMS] = {};
    if (act0) {
        const bf16 * qp0 = q + (size_t(t_q) * n_head + qh0) * HD + d0;
#pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            q0[e] = __bfloat162float(qp0[e]) * scale;
        }
    }
    if (act1) {
        const bf16 * qp1 = q + (size_t(t_q) * n_head + qh1) * HD + d0;
#pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            q1[e] = __bfloat162float(qp1[e]) * scale;
        }
    }

    float m0 = -FLT_MAX, l0 = 0.0f, o0[ELEMS] = {};
    float m1 = -FLT_MAX, l1 = 0.0f, o1[ELEMS] = {};

    for (int kb = 0; kb < n_keys; kb += TILE_K) {
        const int valid_k = (n_keys - kb < TILE_K) ? (n_keys - kb) : TILE_K;
        const int total = valid_k * HD;
        for (int idx = tid; idx < total; idx += 256) {
            const int ki = idx / HD;
            const int di = idx % HD;
            const size_t off = size_t(kb + ki) * kv_stride + size_t(kv_h) * HD + di;
            ks[ki][di] = __bfloat162float(kc[off]);
            vs[ki][di] = __bfloat162float(vc[off]);
        }
        __syncthreads();

        for (int ki = 0; ki < valid_k; ++ki) {
            if (act0) {
                float dot0 = 0.0f;
#pragma unroll
                for (int e = 0; e < ELEMS; ++e) {
                    dot0 += q0[e] * ks[ki][d0 + e];
                }
                for (int off = 16; off > 0; off >>= 1) {
                    dot0 += __shfl_xor_sync(0xffffffffu, dot0, off);
                }
                const float mn = fmaxf(m0, dot0);
                const float alpha = expf(m0 - mn);
                const float beta = expf(dot0 - mn);
                l0 = l0 * alpha + beta;
                m0 = mn;
#pragma unroll
                for (int e = 0; e < ELEMS; ++e) {
                    o0[e] = o0[e] * alpha + beta * vs[ki][d0 + e];
                }
            }
            if (act1) {
                float dot1 = 0.0f;
#pragma unroll
                for (int e = 0; e < ELEMS; ++e) {
                    dot1 += q1[e] * ks[ki][d0 + e];
                }
                for (int off = 16; off > 0; off >>= 1) {
                    dot1 += __shfl_xor_sync(0xffffffffu, dot1, off);
                }
                const float mn = fmaxf(m1, dot1);
                const float alpha = expf(m1 - mn);
                const float beta = expf(dot1 - mn);
                l1 = l1 * alpha + beta;
                m1 = mn;
#pragma unroll
                for (int e = 0; e < ELEMS; ++e) {
                    o1[e] = o1[e] * alpha + beta * vs[ki][d0 + e];
                }
            }
        }
        __syncthreads();
    }

    if (act0) {
        const float inv0 = 1.0f / l0;
        bf16 * op0 = out + (size_t(t_q) * n_head + qh0) * HD + d0;
#pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            op0[e] = __float2bfloat16_rn(o0[e] * inv0);
        }
    }
    if (act1) {
        const float inv1 = 1.0f / l1;
        bf16 * op1 = out + (size_t(t_q) * n_head + qh1) * HD + d0;
#pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            op1[e] = __float2bfloat16_rn(o1[e] * inv1);
        }
    }
}

// Fixed-split single-token NoPE GQA decode attention (NSPLIT = 8, CUDA-Graph-invariant grid across all positions).
template <int HD, int NSPLIT = 8>
__global__ void __launch_bounds__(256) nope_gqa_decode_split_k(
    const bf16 * __restrict__ q,
    const bf16 * __restrict__ kc,
    const bf16 * __restrict__ vc,
    float * __restrict__ part,
    const int * __restrict__ dpos,
    int n_head,
    int n_head_kv,
    float scale
) {
    constexpr int TILE_K = 16;
    constexpr int ELEMS = HD / 32;
    __shared__ float ks[TILE_K][HD + 4];
    __shared__ float vs[TILE_K][HD + 4];

    const int kv_h = blockIdx.x;
    const int sp = blockIdx.y;
    const int g_base = int(blockIdx.z) * 16;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    const int gqa = n_head / n_head_kv;
    const int kv_stride = n_head_kv * HD;
    const int n_keys = *dpos + 1;
    const int k_lo = int((int64_t(n_keys) * sp) / NSPLIT);
    const int k_hi = int((int64_t(n_keys) * (sp + 1)) / NSPLIT);

    const int gh0 = g_base + 2 * warp;
    const int gh1 = gh0 + 1;
    const bool act0 = (gh0 < gqa);
    const bool act1 = (gh1 < gqa);
    const int qh0 = kv_h * gqa + gh0;
    const int qh1 = kv_h * gqa + gh1;
    const int d0 = lane * ELEMS;

    if (k_lo >= k_hi) {
        if (lane == 0) {
            if (act0) {
                float * p0 = part + size_t(qh0 * NSPLIT + sp) * (HD + 2);
                p0[HD] = -FLT_MAX;
                p0[HD + 1] = 0.0f;
            }
            if (act1) {
                float * p1 = part + size_t(qh1 * NSPLIT + sp) * (HD + 2);
                p1[HD] = -FLT_MAX;
                p1[HD + 1] = 0.0f;
            }
        }
        return;
    }

    float q0[ELEMS] = {};
    float q1[ELEMS] = {};
    if (act0) {
        const bf16 * qp0 = q + size_t(qh0) * HD + d0;
#pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            q0[e] = __bfloat162float(qp0[e]) * scale;
        }
    }
    if (act1) {
        const bf16 * qp1 = q + size_t(qh1) * HD + d0;
#pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            q1[e] = __bfloat162float(qp1[e]) * scale;
        }
    }

    float m0 = -FLT_MAX, l0 = 0.0f, o0[ELEMS] = {};
    float m1 = -FLT_MAX, l1 = 0.0f, o1[ELEMS] = {};

    for (int kb = k_lo; kb < k_hi; kb += TILE_K) {
        const int valid_k = (k_hi - kb < TILE_K) ? (k_hi - kb) : TILE_K;
        const int total = valid_k * HD;
        for (int idx = tid; idx < total; idx += 256) {
            const int ki = idx / HD;
            const int di = idx % HD;
            const size_t off = size_t(kb + ki) * kv_stride + size_t(kv_h) * HD + di;
            ks[ki][di] = __bfloat162float(kc[off]);
            vs[ki][di] = __bfloat162float(vc[off]);
        }
        __syncthreads();

        for (int ki = 0; ki < valid_k; ++ki) {
            if (act0) {
                float dot0 = 0.0f;
#pragma unroll
                for (int e = 0; e < ELEMS; ++e) {
                    dot0 += q0[e] * ks[ki][d0 + e];
                }
                for (int off = 16; off > 0; off >>= 1) {
                    dot0 += __shfl_xor_sync(0xffffffffu, dot0, off);
                }
                const float mn = fmaxf(m0, dot0);
                const float alpha = expf(m0 - mn);
                const float beta = expf(dot0 - mn);
                l0 = l0 * alpha + beta;
                m0 = mn;
#pragma unroll
                for (int e = 0; e < ELEMS; ++e) {
                    o0[e] = o0[e] * alpha + beta * vs[ki][d0 + e];
                }
            }
            if (act1) {
                float dot1 = 0.0f;
#pragma unroll
                for (int e = 0; e < ELEMS; ++e) {
                    dot1 += q1[e] * ks[ki][d0 + e];
                }
                for (int off = 16; off > 0; off >>= 1) {
                    dot1 += __shfl_xor_sync(0xffffffffu, dot1, off);
                }
                const float mn = fmaxf(m1, dot1);
                const float alpha = expf(m1 - mn);
                const float beta = expf(dot1 - mn);
                l1 = l1 * alpha + beta;
                m1 = mn;
#pragma unroll
                for (int e = 0; e < ELEMS; ++e) {
                    o1[e] = o1[e] * alpha + beta * vs[ki][d0 + e];
                }
            }
        }
        __syncthreads();
    }

    if (act0) {
        float * p0 = part + size_t(qh0 * NSPLIT + sp) * (HD + 2);
#pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            p0[d0 + e] = o0[e];
        }
        if (lane == 0) {
            p0[HD] = m0;
            p0[HD + 1] = l0;
        }
    }
    if (act1) {
        float * p1 = part + size_t(qh1 * NSPLIT + sp) * (HD + 2);
#pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            p1[d0 + e] = o1[e];
        }
        if (lane == 0) {
            p1[HD] = m1;
            p1[HD + 1] = l1;
        }
    }
}

template <int HD, int NSPLIT = 8>
__global__ void __launch_bounds__(32) nope_gqa_decode_merge_k(
    const float * __restrict__ part,
    bf16 * __restrict__ out
) {
    constexpr int ELEMS = HD / 32;
    const int qh = blockIdx.x;
    const int d0 = int(threadIdx.x) * ELEMS;
    float m_tot = -FLT_MAX;
    float l_tot = 0.0f;
    float o_tot[ELEMS] = {};

#pragma unroll
    for (int sp = 0; sp < NSPLIT; ++sp) {
        const float * ps = part + size_t(qh * NSPLIT + sp) * (HD + 2);
        const float l_s = ps[HD + 1];
        if (l_s > 0.0f) {
            const float m_s = ps[HD];
            const float mn = fmaxf(m_tot, m_s);
            const float alpha = (l_tot > 0.0f) ? expf(m_tot - mn) : 0.0f;
            const float beta = expf(m_s - mn);
            l_tot = l_tot * alpha + l_s * beta;
            m_tot = mn;
#pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                o_tot[e] = o_tot[e] * alpha + beta * ps[d0 + e];
            }
        }
    }

    const float inv = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    bf16 * op = out + size_t(qh) * HD + d0;
#pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        op[e] = __float2bfloat16_rn(o_tot[e] * inv);
    }
}

__global__ void moe_weighted_sum_bf16_k(
    const bf16 * __restrict__ exp_out,
    const float * __restrict__ weights,
    bf16 * __restrict__ out,
    int topk,
    int dim,
    f16 * __restrict__ out_h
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
    const bf16 ov = __float2bfloat16_rn(acc);
    out[size_t(r) * dim + j] = ov;
    if (out_h != nullptr) {
        out_h[size_t(r) * dim + j] = __float2half_rn(__bfloat162float(ov));
    }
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
    const dim3 grid{static_cast<unsigned>(n_head), static_cast<unsigned>((head_dim + 7) / 8), static_cast<unsigned>(n_seqs)};
    const dim3 block{32u, 8u, 1u};
    mamba2_step_k<T><<<grid, block, 0, stream>>>(
        state, xbc, z, dt_in, dt_bias, A, D, y_gated,
        n_head, head_dim, d_state, n_group, z_stride, dt_stride, dt_min);
}

template <typename T>
void launch_group_rmsnorm(
    const float * y_gated, const float * norm_w, T * out,
    int n_seqs, int d_inner, int n_group, float eps, cudaStream_t stream,
    f16 * out_h = nullptr
) {
    if (n_seqs <= 0 || d_inner <= 0 || n_group <= 0) {
        return;
    }
    const dim3 grid{static_cast<unsigned>(n_group), static_cast<unsigned>(n_seqs)};
    mamba2_group_rmsnorm_k<T><<<grid, 256, 0, stream>>>(y_gated, norm_w, out, d_inner, n_group, eps, out_h);
}

template <typename T>
void launch_relu2_mul(const T * x, const T * mul, T * y, size_t n, float scale, cudaStream_t stream, f16 * y_h = nullptr) {
    if (n == 0) {
        return;
    }
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    relu2_mul_k<T><<<blocks, 256, 0, stream>>>(x, mul, y, n, scale, y_h);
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
        const dim3 grid{static_cast<unsigned>(n_head), static_cast<unsigned>((head_dim + 7) / 8)};
        const dim3 block{32u, 8u, 1u};
        mamba2_scan_prefill_bf16_k<<<grid, block, 0, stream>>>(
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
    int n_seqs, int d_inner, int n_group, float eps, cudaStream_t stream,
    f16 * out_h
) {
    launch_group_rmsnorm(y_gated, norm_w, out, n_seqs, d_inner, n_group, eps, stream, out_h);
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

void relu2_mul_bf16(const bf16 * x, const bf16 * mul, bf16 * y, size_t n, float scale, cudaStream_t stream, f16 * y_h) {
    launch_relu2_mul(x, mul, y, n, scale, stream, y_h);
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

void rmsnorm_bf16(
    const bf16 * x, const float * w, bf16 * y, int rows, int n, float eps, cudaStream_t stream,
    f16 * y_h, int8_t * q8_out, float2 * ds_out
) {
    if (rows <= 0 || n <= 0) return;
    rmsnorm_bf16_k<<<static_cast<unsigned>(rows), 256, 0, stream>>>(x, w, y, n, eps, y_h, q8_out, ds_out);
}

void quantize_q8_1_bf16(const bf16 * x, int8_t * q8_out, float2 * ds_out, int n_elems, cudaStream_t stream) {
    if (n_elems <= 0 || (n_elems & 31) != 0) return;
    const int nb = n_elems >> 5;
    quantize_q8_1_bf16_k<<<static_cast<unsigned>((nb + 7) / 8), 256, 0, stream>>>(x, q8_out, ds_out, nb);
}

void dp4a_matvec_bf16(
    int fmt, const void * w, const void * aux, const int8_t * xq, const float2 * xds,
    bf16 * y, int rows, int cols, cudaStream_t stream
) {
    launch_dp4a_matvec<bf16, false>(fmt, w, aux, xq, xds, y, rows, cols, nullptr, 1, false, stream);
}

void dp4a_matvec_f32(
    int fmt, const void * w, const void * aux, const int8_t * xq, const float2 * xds,
    float * y, int rows, int cols, cudaStream_t stream
) {
    launch_dp4a_matvec<float, false>(fmt, w, aux, xq, xds, y, rows, cols, nullptr, 1, false, stream);
}

void dp4a_expert_matvec_bf16(
    int fmt, const void * w, const void * aux, const int8_t * xq, const float2 * xds,
    bf16 * y, int rows, int cols, const int * expert_ids, int topk, bool per_expert_input,
    cudaStream_t stream
) {
    launch_dp4a_matvec<bf16, true>(fmt, w, aux, xq, xds, y, rows, cols, expert_ids, topk, per_expert_input, stream);
}

void cache_write_bf16(const bf16 * k, const bf16 * v, bf16 * kc, bf16 * vc, int rows, int kv_dim, const int * dpos, cudaStream_t stream) {
    if (rows <= 0 || kv_dim <= 0) return;
    const dim3 grid{static_cast<unsigned>((kv_dim + 255) / 256), static_cast<unsigned>(rows)};
    cache_write_bf16_k<<<grid, 256, 0, stream>>>(k, v, kc, vc, kv_dim, dpos);
}

void nope_gqa_prefill_bf16(
    const bf16 * q, const bf16 * kc, const bf16 * vc, bf16 * out,
    const int * dpos, int n_tok, int n_head, int n_head_kv, int head_dim,
    float scale, cudaStream_t stream
) {
    if (n_tok <= 0 || n_head <= 0 || n_head_kv <= 0) return;
    const int gqa = n_head / n_head_kv;
    const dim3 grid{static_cast<unsigned>(n_head_kv), static_cast<unsigned>(n_tok), static_cast<unsigned>((gqa + 15) / 16)};
    const dim3 block{32u, 8u, 1u};
    if (head_dim == 128) {
        nope_gqa_prefill_bf16_k<128><<<grid, block, 0, stream>>>(q, kc, vc, out, dpos, n_head, n_head_kv, scale);
    } else if (head_dim == 256) {
        nope_gqa_prefill_bf16_k<256><<<grid, block, 0, stream>>>(q, kc, vc, out, dpos, n_head, n_head_kv, scale);
    }
}

int nope_gqa_decode_partial_floats(int n_head, int head_dim) {
    return n_head * 8 * (head_dim + 2);
}

void nope_gqa_decode_bf16(
    const bf16 * q, const bf16 * kc, const bf16 * vc, bf16 * out, float * part,
    const int * dpos, int n_head, int n_head_kv, int head_dim,
    float scale, cudaStream_t stream
) {
    if (n_head <= 0 || n_head_kv <= 0) return;
    constexpr int NSPLIT = 8;
    const int gqa = n_head / n_head_kv;
    const dim3 grid{static_cast<unsigned>(n_head_kv), static_cast<unsigned>(NSPLIT), static_cast<unsigned>((gqa + 15) / 16)};
    const dim3 block{32u, 8u, 1u};
    if (head_dim == 128) {
        nope_gqa_decode_split_k<128, NSPLIT><<<grid, block, 0, stream>>>(q, kc, vc, part, dpos, n_head, n_head_kv, scale);
        nope_gqa_decode_merge_k<128, NSPLIT><<<static_cast<unsigned>(n_head), 32u, 0, stream>>>(part, out);
    } else if (head_dim == 256) {
        nope_gqa_decode_split_k<256, NSPLIT><<<grid, block, 0, stream>>>(q, kc, vc, part, dpos, n_head, n_head_kv, scale);
        nope_gqa_decode_merge_k<256, NSPLIT><<<static_cast<unsigned>(n_head), 32u, 0, stream>>>(part, out);
    }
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

void moe_weighted_sum_bf16(const bf16 * exp_out, const float * weights, bf16 * out, int rows, int topk, int dim, cudaStream_t stream, f16 * out_h) {
    if (rows <= 0 || topk <= 0 || dim <= 0) return;
    const dim3 grid{static_cast<unsigned>((dim + 255) / 256), static_cast<unsigned>(rows)};
    moe_weighted_sum_bf16_k<<<grid, 256, 0, stream>>>(exp_out, weights, out, topk, dim, out_h);
}

void argmax_f32(const float * x, int n, uint32_t * out, cudaStream_t stream) {
    if (n <= 0) return;
    argmax_f32_k<<<1, 256, 0, stream>>>(x, n, out);
}

}  // namespace tqllm_nemotron
