#include "nemochonk_kernels.cuh"
#include "common_kernels.cuh"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace tqllm::nemochonk_cuda {
namespace {

using tqllm_cuda::common::block_sum;
using tqllm_cuda::common::warp_sum;

void check_gdp_launch(const char * what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemochonk: ") + what + ": " + cudaGetErrorString(e));
}

constexpr float kGdpL2Eps = 1e-6f;

__device__ __forceinline__ float silu_dev(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_dev(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

template<int FixedK>
__global__ void gdp_conv1d_silu_k(const float * __restrict__ q_raw, const float * __restrict__ k_raw,
                                  const float * __restrict__ v_raw, const float * __restrict__ conv_w,
                                  float * __restrict__ conv_state,
                                  float * __restrict__ q_act, float * __restrict__ k_act, float * __restrict__ v_act,
                                  int q_dim, int k_dim, int v_dim, int conv_k, int n, int qkv_in_stride) {
    const int ch = q_dim + k_dim + v_dim;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;

    const float * in_base = nullptr;
    float * out_base = nullptr;
    int out_stride = 0;
    if (c < q_dim) {
        in_base = q_raw + c;
        out_base = q_act + c;
        out_stride = q_dim;
    } else if (c < q_dim + k_dim) {
        const int off = c - q_dim;
        in_base = k_raw + off;
        out_base = k_act + off;
        out_stride = k_dim;
    } else {
        const int off = c - q_dim - k_dim;
        in_base = v_raw + off;
        out_base = v_act + off;
        out_stride = v_dim;
    }
    const int in_stride = qkv_in_stride > 0 ? qkv_in_stride : out_stride;

    const int ck = (FixedK > 0) ? FixedK : conv_k;
    const int hist = ck - 1;
    const float * wc = conv_w + size_t(c) * size_t(ck);
    float * stp = conv_state + size_t(c) * size_t(hist);

    constexpr int kWCap = (FixedK > 0) ? FixedK : 8;
    constexpr int kStCap = (FixedK > 1) ? (FixedK - 1) : ((FixedK > 0) ? 1 : 7);
    float w[kWCap];
    float st[kStCap];
    #pragma unroll
    for (int j = 0; j < kWCap; ++j) if (FixedK > 0 || j < ck) w[j] = wc[j];
    #pragma unroll
    for (int j = 0; j < kStCap; ++j) if (FixedK > 1 || j < hist) st[j] = stp[j];

    for (int t = 0; t < n; ++t) {
        const float x = in_base[size_t(t) * size_t(in_stride)];
        float acc = x * w[hist];
        #pragma unroll
        for (int j = 0; j < kStCap; ++j) if (FixedK > 1 || j < hist) acc += st[j] * w[j];
        #pragma unroll
        for (int j = 0; j + 1 < kStCap; ++j) if (FixedK > 1 || j + 1 < hist) st[j] = st[j + 1];
        if (hist > 0) st[hist - 1] = x;
        out_base[size_t(t) * size_t(out_stride)] = silu_dev(acc);
    }

    #pragma unroll
    for (int j = 0; j < kStCap; ++j) if (FixedK > 1 || j < hist) stp[j] = st[j];
}

// Parallelized conv1d+SiLU prefill kernel across (channel, 16-token tile) when n >= 16 (n > hist).
// Keeps 100% coalesced channel reads and exact sliding-window register state, with 64x higher GPU occupancy.
template<int FixedK>
__global__ void __launch_bounds__(256) gdp_conv1d_silu_prefill_k(
        const float * __restrict__ q_raw, const float * __restrict__ k_raw,
        const float * __restrict__ v_raw, const float * __restrict__ conv_w,
        float * __restrict__ conv_state,
        float * __restrict__ q_act, float * __restrict__ k_act, float * __restrict__ v_act,
        int q_dim, int k_dim, int v_dim, int conv_k, int n, int qkv_in_stride) {
    const int ch = q_dim + k_dim + v_dim;
    const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (c >= ch) return;

    const int t0 = int(blockIdx.y) * 16;
    const int t_end = min(n, t0 + 16);

    const float * in_base = nullptr;
    float * out_base = nullptr;
    int out_stride = 0;
    if (c < q_dim) {
        in_base = q_raw + c;
        out_base = q_act + c;
        out_stride = q_dim;
    } else if (c < q_dim + k_dim) {
        const int off = c - q_dim;
        in_base = k_raw + off;
        out_base = k_act + off;
        out_stride = k_dim;
    } else {
        const int off = c - q_dim - k_dim;
        in_base = v_raw + off;
        out_base = v_act + off;
        out_stride = v_dim;
    }
    const int in_stride = qkv_in_stride > 0 ? qkv_in_stride : out_stride;

    const int ck = (FixedK > 0) ? FixedK : conv_k;
    const int hist = ck - 1;
    const float * wc = conv_w + size_t(c) * size_t(ck);
    constexpr int kWCap = (FixedK > 0) ? FixedK : 8;
    constexpr int kStCap = (FixedK > 1) ? (FixedK - 1) : ((FixedK > 0) ? 1 : 7);
    float w[kWCap];
    #pragma unroll
    for (int j = 0; j < kWCap; ++j) if (FixedK > 0 || j < ck) w[j] = wc[j];

    float st[kStCap];
    if (t0 == 0) {
        const float * stp = conv_state + size_t(c) * size_t(hist);
        #pragma unroll
        for (int j = 0; j < kStCap; ++j) if (FixedK > 1 || j < hist) st[j] = stp[j];
    } else {
        #pragma unroll
        for (int j = 0; j < kStCap; ++j)
            if (FixedK > 1 || j < hist) st[j] = __ldg(in_base + size_t(t0 - hist + j) * size_t(in_stride));
    }

    for (int t = t0; t < t_end; ++t) {
        const float x = __ldg(in_base + size_t(t) * size_t(in_stride));
        float acc = x * w[hist];
        #pragma unroll
        for (int j = 0; j < kStCap; ++j) if (FixedK > 1 || j < hist) acc += st[j] * w[j];
        #pragma unroll
        for (int j = 0; j + 1 < kStCap; ++j) if (FixedK > 1 || j + 1 < hist) st[j] = st[j + 1];
        if (hist > 0) st[hist - 1] = x;
        out_base[size_t(t) * size_t(out_stride)] = silu_dev(acc);
    }

    // conv_state is NOT written here: the tile-0 block of this channel reads it, and blocks run in no fixed order,
    // so a last-tile write could land before that read. gdp_conv_state_store_k updates it after this kernel.
}

// New conv state after a prefill of n >= 16 > hist tokens: the last `hist` raw inputs (stream-ordered after the
// prefill kernel, which reads the old state).
__global__ void gdp_conv_state_store_k(const float * __restrict__ q_raw, const float * __restrict__ k_raw,
                                       const float * __restrict__ v_raw, float * __restrict__ conv_state,
                                       int q_dim, int k_dim, int v_dim, int hist, int n, int qkv_in_stride) {
    const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (c >= q_dim + k_dim + v_dim) return;
    const float * in_base;
    int stride;
    if (c < q_dim) { in_base = q_raw + c; stride = q_dim; }
    else if (c < q_dim + k_dim) { in_base = k_raw + (c - q_dim); stride = k_dim; }
    else { in_base = v_raw + (c - q_dim - k_dim); stride = v_dim; }
    if (qkv_in_stride > 0) stride = qkv_in_stride;
    float * stp = conv_state + size_t(c) * size_t(hist);
    for (int j = 0; j < hist; ++j) stp[j] = in_base[size_t(n - hist + j) * size_t(stride)];
}

__device__ __forceinline__ float gdp_decay_dev(float alpha, float dt_b, float a_h, float decay_min) {
    float g = softplus_dev(alpha + dt_b) * a_h;
    if (decay_min < 0.0f && !isnan(g)) g = fminf(fmaxf(g, decay_min), 0.0f);
    return expf(g);
}

// Bit-exact shared primitives between gdp_recurrence_128x64_k (n < 4) and
// gdp_recurrence_128x64_smem_prefill_k + gdp_rmsnorm_64_inplace_k (n >= 4):
// identical L2-norm, 4+4 FMA + 16-way binary reduction tree, and warp RMSNorm FP32 order.
template <bool kScaled>
__device__ __forceinline__ void gdp_l2_norm_128_warp(
        const float * __restrict__ src, float * __restrict__ dst_smem, float scale, bool vec_aligned, int lane) {
    const int lr0 = lane * 4;
    float4 v4;
    if (vec_aligned) {
        v4 = __ldg(reinterpret_cast<const float4 *>(src + lr0));
    } else {
        v4 = make_float4(__ldg(src + lr0 + 0), __ldg(src + lr0 + 1), __ldg(src + lr0 + 2), __ldg(src + lr0 + 3));
    }
    const float sq = fmaf(v4.w, v4.w, fmaf(v4.z, v4.z, fmaf(v4.y, v4.y, v4.x * v4.x)));
    float inv = rsqrtf(warp_sum(sq) + kGdpL2Eps);
    if constexpr (kScaled) inv *= scale;
    *reinterpret_cast<float4 *>(dst_smem + lr0) = make_float4(v4.x * inv, v4.y * inv, v4.z * inv, v4.w * inv);
}

__device__ __forceinline__ float gdp_dot4_pair(
        float s0, float s1, float s2, float s3, float s4, float s5, float s6, float s7, float4 a0, float4 a1) {
    const float d0 = fmaf(s3, a0.w, fmaf(s2, a0.z, fmaf(s1, a0.y, s0 * a0.x)));
    const float d1 = fmaf(s7, a1.w, fmaf(s6, a1.z, fmaf(s5, a1.y, s4 * a1.x)));
    return d0 + d1;
}

__device__ __forceinline__ float gdp_half_dot_64(
        const float s_lo[32], const float s_hi[32], const float * __restrict__ s_qk, int row0) {
    float p[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int g = i * 2;
        const int ra = row0 + g * 4;
        const int rb = ra + 4;
        const float da = gdp_dot4_pair(s_lo[g * 4 + 0], s_lo[g * 4 + 1], s_lo[g * 4 + 2], s_lo[g * 4 + 3],
                                       s_hi[g * 4 + 0], s_hi[g * 4 + 1], s_hi[g * 4 + 2], s_hi[g * 4 + 3],
                                       *reinterpret_cast<const float4 *>(s_qk + ra),
                                       *reinterpret_cast<const float4 *>(s_qk + 64 + ra));
        const float db = gdp_dot4_pair(s_lo[g * 4 + 4], s_lo[g * 4 + 5], s_lo[g * 4 + 6], s_lo[g * 4 + 7],
                                       s_hi[g * 4 + 4], s_hi[g * 4 + 5], s_hi[g * 4 + 6], s_hi[g * 4 + 7],
                                       *reinterpret_cast<const float4 *>(s_qk + rb),
                                       *reinterpret_cast<const float4 *>(s_qk + 64 + rb));
        p[i] = da + db;
    }
    return (p[0] + p[1]) + (p[2] + p[3]);
}

__device__ __forceinline__ float gdp_dot16_halfwarp(
        float s0, float s1, float s2, float s3, float s4, float s5, float s6, float s7, float4 a0, float4 a1) {
    float dot = gdp_dot4_pair(s0, s1, s2, s3, s4, s5, s6, s7, a0, a1);
    // Ascending butterfly (1, 2, 4, 8) yields the exact binary tree of gdp_half_dot_64 + s_part[j] + s_part[64+j].
    dot += __shfl_xor_sync(0xffffffffu, dot, 1);
    dot += __shfl_xor_sync(0xffffffffu, dot, 2);
    dot += __shfl_xor_sync(0xffffffffu, dot, 4);
    dot += __shfl_xor_sync(0xffffffffu, dot, 8);
    return dot;
}

__device__ __forceinline__ void gdp_rmsnorm_64_warp(
        const float * src, float * dst, float w0, float w1, float rms_eps, int lane) {
    const float v0 = src[lane];
    const float v1 = src[lane + 32];
    const float oss = warp_sum(v0 * v0) + warp_sum(v1 * v1);
    // Broadcast lane 0's scale so all 64 columns share one exact inv_o even if FMA-contraction differs across half-warps.
    const float inv_o = __shfl_sync(0xffffffffu, rsqrtf(fmaf(oss, 1.0f / 64.0f, rms_eps)), 0);
    dst[lane] = v0 * inv_o * w0;
    dst[lane + 32] = v1 * inv_o * w1;
}

// Fast specialized kernel for NemoChonk Nano/Flash (D_k == 128, D_v == 64):
// 1 block of 128 threads (4 warps) per head. Splits S[128, 64] as 2 threads per column j:
// half=0 owns rows [0..31] & [64..95], half=1 owns rows [32..63] & [96..127],
// matching gdp_recurrence_128x64_smem_prefill_k bit-for-bit across all n >= 1.
__global__ void __launch_bounds__(128) gdp_recurrence_128x64_k(
        const float * __restrict__ q_act, const float * __restrict__ k_act,
        const float * __restrict__ v_act, const float * __restrict__ gate_raw,
        const float * __restrict__ alpha_raw, const float * __restrict__ beta_raw,
        const float * __restrict__ ssm_a, const float * __restrict__ dt_bias,
        const float * __restrict__ ssm_norm, float * __restrict__ state,
        float * __restrict__ gdp_out,
        int H, int R, float decay_min, float rms_eps, int n,
        bool v_hr_order, bool beta_hr_order, int gate_row_stride) {
    const int h = int(blockIdx.x);
    const int tx = int(threadIdx.x);
    const int j = tx & 63;
    const int row0 = (tx >> 6) * 32;  // 0 or 32

    float * sh_ptr = state + size_t(h) * 128u * 64u;
    float s_lo[32], s_hi[32];
#pragma unroll
    for (int m = 0; m < 32; ++m) {
        s_lo[m] = sh_ptr[(row0 + m) * 64 + j];
        s_hi[m] = sh_ptr[(64 + row0 + m) * 64 + j];
    }

    __shared__ __align__(16) float s_qk[128];
    __shared__ float s_v[64];
    __shared__ float s_part[128];
    __shared__ float s_o[64];

    const bool vec_aligned =
        ((reinterpret_cast<uintptr_t>(k_act) | (gdp_out ? reinterpret_cast<uintptr_t>(q_act) : uintptr_t(0))) & 15u) == 0u;
    const float a_h = ssm_a[h];
    const float dt_b = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);
    float w0 = 0.0f, w1 = 0.0f;
    if (gdp_out && tx < 32) {
        w0 = __ldg(ssm_norm + size_t(h) * 64u + size_t(tx));
        w1 = __ldg(ssm_norm + size_t(h) * 64u + size_t(tx + 32));
    }

    for (int t = 0; t < n; ++t) {
        // Decay applied once per token before r = 0
        const float decay = gdp_decay_dev(__ldg(alpha_raw + size_t(t) * size_t(H) + size_t(h)), dt_b, a_h, decay_min);
#pragma unroll
        for (int m = 0; m < 32; ++m) {
            s_lo[m] *= decay;
            s_hi[m] *= decay;
        }

        // R Householder updates
        for (int r = 0; r < R; ++r) {
            const size_t rh = (size_t(t) * size_t(R) + size_t(r)) * size_t(H) + size_t(h);
            const size_t hr = (size_t(t) * size_t(H) + size_t(h)) * size_t(R) + size_t(r);
            const size_t v_idx = v_hr_order ? hr : rh;
            const size_t b_idx = beta_hr_order ? hr : rh;
            if (tx < 32) {
                gdp_l2_norm_128_warp<false>(k_act + rh * 128u, s_qk, 1.0f, vec_aligned, tx);
            } else if (tx >= 64) {
                s_v[tx - 64] = __ldg(v_act + v_idx * 64u + size_t(tx - 64));
            }
            __syncthreads();

            s_part[tx] = gdp_half_dot_64(s_lo, s_hi, s_qk, row0);
            __syncthreads();

            const float beta = tqllm_cuda::common::sigm(__ldg(beta_raw + b_idx));
            const float dot = s_part[j] + s_part[64 + j];
            const float delta = beta * (s_v[j] - dot);
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int r0 = row0 + g * 4;
                const float4 k0 = *reinterpret_cast<const float4 *>(s_qk + r0);
                const float4 k1 = *reinterpret_cast<const float4 *>(s_qk + 64 + r0);
                s_lo[g * 4 + 0] = fmaf(k0.x, delta, s_lo[g * 4 + 0]);
                s_lo[g * 4 + 1] = fmaf(k0.y, delta, s_lo[g * 4 + 1]);
                s_lo[g * 4 + 2] = fmaf(k0.z, delta, s_lo[g * 4 + 2]);
                s_lo[g * 4 + 3] = fmaf(k0.w, delta, s_lo[g * 4 + 3]);
                s_hi[g * 4 + 0] = fmaf(k1.x, delta, s_hi[g * 4 + 0]);
                s_hi[g * 4 + 1] = fmaf(k1.y, delta, s_hi[g * 4 + 1]);
                s_hi[g * 4 + 2] = fmaf(k1.z, delta, s_hi[g * 4 + 2]);
                s_hi[g * 4 + 3] = fmaf(k1.w, delta, s_hi[g * 4 + 3]);
            }
            __syncthreads();
        }

        if (!gdp_out) continue;

        // Readout after r = R - 1 with L2-normalized q scaled by 1/sqrt(128)
        const size_t th = size_t(t) * size_t(H) + size_t(h);
        if (tx < 32) {
            gdp_l2_norm_128_warp<true>(q_act + th * 128u, s_qk, q_scale, vec_aligned, tx);
        }
        __syncthreads();

        s_part[tx] = gdp_half_dot_64(s_lo, s_hi, s_qk, row0);
        __syncthreads();

        if (tx < 64) {
            const size_t g_off = gate_row_stride > 0
                ? (size_t(t) * size_t(gate_row_stride) + size_t(h) * 64u + size_t(tx))
                : (th * 64u + size_t(tx));
            const float gv = __ldg(gate_raw + g_off);
            s_o[tx] = (s_part[tx] + s_part[64 + tx]) * silu_dev(gv);
        }
        __syncthreads();
        if (tx < 32) {
            gdp_rmsnorm_64_warp(s_o, gdp_out + th * 64u, w0, w1, rms_eps, tx);
        }
        if (t + 1 < n) __syncthreads();
    }

#pragma unroll
    for (int m = 0; m < 32; ++m) {
        sh_ptr[(row0 + m) * 64 + j] = s_lo[m];
        sh_ptr[(64 + row0 + m) * 64 + j] = s_hi[m];
    }
}

// 16-token bank-conflict-free half-warp SMEM kernel (D_k == 128, D_v == 64, R == 3, n >= 4):
// Grid (2, H) = 80 CTAs for Flash H=40 (32 columns/CTA, 512 threads = 16 warps, 16 threads/column = 2 columns/warp).
// Half-warp lane `hlane` in [0..15] owns rows [hlane*4 .. +3] and [64 + hlane*4 .. +3] in 8 registers (s0..s7):
//   - Only 2x K/Q HBM reads & L2-norms per head (1 warp per token in the B=16 staging loop)
//   - 4-stage ascending half-warp shuffle reduction (1, 2, 4, 8) + split 4+4 FMA dot chains (bit-exact with 128x64_k)
//   - Both half-warps broadcast the same 16 float4 SMEM addresses across 2 conflict-free 32-bank wavefronts
//   - Deferred parallel SiLU + coalesced 512-thread gdp_out writeback (48 regs/thread on sm_86, 0 spills, 40.25 KiB SMEM).
__global__ void __launch_bounds__(512, 2) gdp_recurrence_128x64_smem_prefill_k(
        const float * __restrict__ q_act, const float * __restrict__ k_act,
        const float * __restrict__ v_act, const float * __restrict__ gate_raw,
        const float * __restrict__ alpha_raw, const float * __restrict__ beta_raw,
        const float * __restrict__ ssm_a, const float * __restrict__ dt_bias,
        float * __restrict__ state, float * __restrict__ gdp_out,
        int H, float decay_min, int n,
        bool v_hr_order, bool beta_hr_order, int gate_row_stride) {
    constexpr int R = 3;
    constexpr int B = 16;
    constexpr int CTA_COLS = 32;

    const int j0 = int(blockIdx.x) * CTA_COLS;
    const int h = int(blockIdx.y);
    const int tx = int(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int col = tx >> 4;          // 0..31
    const int hlane = tx & 15;        // 0..15
    const int r0 = hlane * 4;         // 0..60
    const int r1 = 64 + hlane * 4;    // 64..124
    const int j = j0 + col;

    float * sh_ptr = state + size_t(h) * 128u * 64u;
    float s0 = sh_ptr[(r0 + 0) * 64 + j];
    float s1 = sh_ptr[(r0 + 1) * 64 + j];
    float s2 = sh_ptr[(r0 + 2) * 64 + j];
    float s3 = sh_ptr[(r0 + 3) * 64 + j];
    float s4 = sh_ptr[(r1 + 0) * 64 + j];
    float s5 = sh_ptr[(r1 + 1) * 64 + j];
    float s6 = sh_ptr[(r1 + 2) * 64 + j];
    float s7 = sh_ptr[(r1 + 3) * 64 + j];

    __shared__ __align__(16) float s_k[B][R][128];
    __shared__ __align__(16) float s_q[B][128];
    __shared__ float s_v[B][R][CTA_COLS];
    __shared__ float s_out[B][CTA_COLS];
    __shared__ float s_decay[B];
    __shared__ float s_beta[B][R];

    const bool vec_aligned =
        ((reinterpret_cast<uintptr_t>(k_act) | (gdp_out ? reinterpret_cast<uintptr_t>(q_act) : uintptr_t(0))) & 15u) == 0u;
    const float a_h = ssm_a[h];
    const float dt_b = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);
    const size_t h_stride128 = size_t(H) * 128u;

    for (int t0 = 0; t0 < n; t0 += B) {
        const int cur_b = min(B, n - t0);
        if (warp < cur_b) {
            const int t = t0 + warp;
            const float * kp = k_act + (size_t(t) * size_t(R) * size_t(H) + size_t(h)) * 128u;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                gdp_l2_norm_128_warp<false>(kp + size_t(r) * h_stride128, s_k[warp][r], 1.0f, vec_aligned, lane);
            }
            if (gdp_out) {
                const float * qp = q_act + (size_t(t) * size_t(H) + size_t(h)) * 128u;
                gdp_l2_norm_128_warp<true>(qp, s_q[warp], q_scale, vec_aligned, lane);
            }
        }

        const int n_vg = cur_b * CTA_COLS;
        if (tx < n_vg) {
            const int u = tx >> 5;
            const int c = tx & 31;
            const int t = t0 + u;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const size_t rh = (size_t(t) * size_t(R) + size_t(r)) * size_t(H) + size_t(h);
                const size_t hr = (size_t(t) * size_t(H) + size_t(h)) * size_t(R) + size_t(r);
                s_v[u][r][c] = __ldg(v_act + (v_hr_order ? hr : rh) * 64u + size_t(j0 + c));
            }
        }
        if (tx < cur_b) {
            s_decay[tx] = gdp_decay_dev(__ldg(alpha_raw + size_t(t0 + tx) * size_t(H) + size_t(h)), dt_b, a_h, decay_min);
        }
        if (tx >= 32 && tx < 32 + cur_b * R) {
            const int bi = tx - 32;
            const int u = bi / R;
            const int r = bi - u * R;
            const int t = t0 + u;
            const size_t rh = (size_t(t) * size_t(R) + size_t(r)) * size_t(H) + size_t(h);
            const size_t hr = (size_t(t) * size_t(H) + size_t(h)) * size_t(R) + size_t(r);
            s_beta[u][r] = tqllm_cuda::common::sigm(__ldg(beta_raw + (beta_hr_order ? hr : rh)));
        }
        __syncthreads();

        for (int u = 0; u < cur_b; ++u) {
            const float decay = s_decay[u];
            s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
            s4 *= decay; s5 *= decay; s6 *= decay; s7 *= decay;

#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float4 k0 = *reinterpret_cast<const float4 *>(s_k[u][r] + r0);
                const float4 k1 = *reinterpret_cast<const float4 *>(s_k[u][r] + r1);
                const float dot = gdp_dot16_halfwarp(s0, s1, s2, s3, s4, s5, s6, s7, k0, k1);
                const float delta = s_beta[u][r] * (s_v[u][r][col] - dot);
                s0 = fmaf(k0.x, delta, s0); s1 = fmaf(k0.y, delta, s1);
                s2 = fmaf(k0.z, delta, s2); s3 = fmaf(k0.w, delta, s3);
                s4 = fmaf(k1.x, delta, s4); s5 = fmaf(k1.y, delta, s5);
                s6 = fmaf(k1.z, delta, s6); s7 = fmaf(k1.w, delta, s7);
            }

            if (gdp_out) {
                const float4 q0 = *reinterpret_cast<const float4 *>(s_q[u] + r0);
                const float4 q1 = *reinterpret_cast<const float4 *>(s_q[u] + r1);
                const float oacc = gdp_dot16_halfwarp(s0, s1, s2, s3, s4, s5, s6, s7, q0, q1);
                if (hlane == 0) s_out[u][col] = oacc;
            }
        }

        if (gdp_out) {
            __syncthreads();
            if (tx < n_vg) {
                const int u = tx >> 5;
                const int c = tx & 31;
                const size_t th = size_t(t0 + u) * size_t(H) + size_t(h);
                const size_t g_off = gate_row_stride > 0
                    ? (size_t(t0 + u) * size_t(gate_row_stride) + size_t(h) * 64u + size_t(j0 + c))
                    : (th * 64u + size_t(j0 + c));
                const float gv = __ldg(gate_raw + g_off);
                gdp_out[th * 64u + size_t(j0 + c)] = s_out[u][c] * silu_dev(gv);
            }
        } else if (t0 + B < n) {
            __syncthreads();
        }
    }

    sh_ptr[(r0 + 0) * 64 + j] = s0;
    sh_ptr[(r0 + 1) * 64 + j] = s1;
    sh_ptr[(r0 + 2) * 64 + j] = s2;
    sh_ptr[(r0 + 3) * 64 + j] = s3;
    sh_ptr[(r1 + 0) * 64 + j] = s4;
    sh_ptr[(r1 + 1) * 64 + j] = s5;
    sh_ptr[(r1 + 2) * 64 + j] = s6;
    sh_ptr[(r1 + 3) * 64 + j] = s7;
}

// 2D-grid warp-per-row RMSNorm (0 SMEM, 0 __syncthreads(), 0 64-bit modulo; shares ssm_norm[h] across 8 warps).
__global__ void __launch_bounds__(256) gdp_rmsnorm_64_inplace_k(
        float * __restrict__ gdp_out, const float * __restrict__ ssm_norm,
        int H, float rms_eps, int n) {
    const int h = int(blockIdx.x);
    const int lane = int(threadIdx.x);  // 0..31 (each lane handles j = lane and j = lane + 32)
    const float w0 = __ldg(ssm_norm + size_t(h) * 64u + size_t(lane));
    const float w1 = __ldg(ssm_norm + size_t(h) * 64u + size_t(lane + 32));
    for (int t = int(blockIdx.y) * 8 + int(threadIdx.y); t < n; t += int(gridDim.y) * 8) {
        float * row = gdp_out + (size_t(t) * size_t(H) + size_t(h)) * 64u;
        gdp_rmsnorm_64_warp(row, row, w0, w1, rms_eps, lane);
    }
}

// General fallback kernel for arbitrary (D_k, D_v) (synthetic unit tests and non-128x64 configs).
__global__ void gdp_recurrence_generic_k(const float * __restrict__ q_act, const float * __restrict__ k_act,
                                         const float * __restrict__ v_act, const float * __restrict__ gate_raw,
                                         const float * __restrict__ alpha_raw, const float * __restrict__ beta_raw,
                                         const float * __restrict__ ssm_a, const float * __restrict__ dt_bias,
                                         const float * __restrict__ ssm_norm, float * __restrict__ state,
                                         float * __restrict__ gdp_out,
                                         int H, int dk, int dv, int R, float decay_min, float rms_eps, int n,
                                         bool v_hr_order, bool beta_hr_order, int gate_row_stride) {
    const int h = blockIdx.x;
    const int tx = threadIdx.x;
    extern __shared__ float sh[];
    float * s_qk = sh;             // [dk]
    float * s_delta = s_qk + dk;   // [dv]
    float * s_o = s_delta + dv;    // [dv]
    __shared__ float s_red[4];

    float * sh_ptr = state + size_t(h) * size_t(dk) * size_t(dv);
    const float a_h = ssm_a[h];
    const float dt_b = dt_bias[h];
    const float q_scale = rsqrtf(float(dk));

    for (int t = 0; t < n; ++t) {
        const float decay = gdp_decay_dev(alpha_raw[size_t(t) * size_t(H) + h], dt_b, a_h, decay_min);
        for (int idx = tx; idx < dk * dv; idx += blockDim.x) sh_ptr[idx] *= decay;
        __syncthreads();

        for (int r = 0; r < R; ++r) {
            const size_t rh = (size_t(t) * size_t(R) + size_t(r)) * size_t(H) + size_t(h);
            const size_t hr = (size_t(t) * size_t(H) + size_t(h)) * size_t(R) + size_t(r);
            const size_t v_idx = v_hr_order ? hr : rh;
            const size_t b_idx = beta_hr_order ? hr : rh;
            float kss_p = 0.0f;
            for (int i = tx; i < dk; i += blockDim.x) {
                const float kv = k_act[rh * size_t(dk) + size_t(i)];
                s_qk[i] = kv;
                kss_p += kv * kv;
            }
            const float inv_k = rsqrtf(block_sum(kss_p, s_red) + kGdpL2Eps);
            for (int i = tx; i < dk; i += blockDim.x) s_qk[i] *= inv_k;
            __syncthreads();

            const float beta = tqllm_cuda::common::sigm(beta_raw[b_idx]);
            for (int j = tx; j < dv; j += blockDim.x) {
                float mem = 0.0f;
                for (int i = 0; i < dk; ++i) mem += sh_ptr[i * dv + j] * s_qk[i];
                s_delta[j] = beta * (v_act[v_idx * size_t(dv) + size_t(j)] - mem);
            }
            __syncthreads();

            for (int idx = tx; idx < dk * dv; idx += blockDim.x) {
                const int i = idx / dv;
                const int j = idx - i * dv;
                sh_ptr[idx] += s_qk[i] * s_delta[j];
            }
            __syncthreads();
        }

        if (!gdp_out) continue;

        const size_t th = size_t(t) * size_t(H) + size_t(h);
        float qss_p = 0.0f;
        for (int i = tx; i < dk; i += blockDim.x) {
            const float qv = q_act[th * size_t(dk) + size_t(i)];
            s_qk[i] = qv;
            qss_p += qv * qv;
        }
        const float inv_q = rsqrtf(block_sum(qss_p, s_red) + kGdpL2Eps) * q_scale;
        for (int i = tx; i < dk; i += blockDim.x) s_qk[i] *= inv_q;
        __syncthreads();

        float oss_p = 0.0f;
        for (int j = tx; j < dv; j += blockDim.x) {
            float acc = 0.0f;
            for (int i = 0; i < dk; ++i) acc += sh_ptr[i * dv + j] * s_qk[i];
            const size_t g_off = gate_row_stride > 0
                ? (size_t(t) * size_t(gate_row_stride) + size_t(h) * size_t(dv) + size_t(j))
                : (th * size_t(dv) + size_t(j));
            const float val = acc * silu_dev(gate_raw[g_off]);
            s_o[j] = val;
            oss_p += val * val;
        }
        const float inv_o = rsqrtf(block_sum(oss_p, s_red) / float(dv) + rms_eps);
        for (int j = tx; j < dv; j += blockDim.x) {
            gdp_out[th * size_t(dv) + size_t(j)] = s_o[j] * inv_o * ssm_norm[size_t(h) * size_t(dv) + size_t(j)];
        }
        __syncthreads();
    }
}

}  // namespace

void gdp_conv1d_silu(const float * q_raw, const float * k_raw, const float * v_raw,
                     const float * conv_w, float * conv_state,
                     float * q_act, float * k_act, float * v_act,
                     int H, int dk, int dv, int R, int conv_k, int n, cudaStream_t s,
                     int qkv_in_stride) {
    if (n <= 0 || H <= 0) return;
    if (conv_k < 1 || conv_k > 8)
        throw std::invalid_argument("nemochonk: gdp_conv1d_silu conv_k out of range [1, 8]");
    const int q_dim = H * dk;
    const int k_dim = R * H * dk;
    const int v_dim = R * H * dv;
    const int ch = q_dim + k_dim + v_dim;
    const int threads = 256;
    const int blocks = (ch + threads - 1) / threads;
    if (n >= 16) {
        const dim3 grid(unsigned(blocks), unsigned((n + 15) / 16));
        if (conv_k == 4) {
            gdp_conv1d_silu_prefill_k<4><<<grid, threads, 0, s>>>(q_raw, k_raw, v_raw, conv_w, conv_state,
                                                                  q_act, k_act, v_act, q_dim, k_dim, v_dim, 4, n, qkv_in_stride);
        } else {
            gdp_conv1d_silu_prefill_k<0><<<grid, threads, 0, s>>>(q_raw, k_raw, v_raw, conv_w, conv_state,
                                                                  q_act, k_act, v_act, q_dim, k_dim, v_dim, conv_k, n, qkv_in_stride);
        }
        check_gdp_launch("gdp_conv1d_silu_prefill");
        if (conv_k > 1) {
            gdp_conv_state_store_k<<<blocks, threads, 0, s>>>(q_raw, k_raw, v_raw, conv_state,
                                                             q_dim, k_dim, v_dim, conv_k - 1, n, qkv_in_stride);
            check_gdp_launch("gdp_conv_state_store");
        }
        return;
    }
    if (conv_k == 4) {
        gdp_conv1d_silu_k<4><<<blocks, threads, 0, s>>>(q_raw, k_raw, v_raw, conv_w, conv_state,
                                                        q_act, k_act, v_act, q_dim, k_dim, v_dim, 4, n, qkv_in_stride);
    } else {
        gdp_conv1d_silu_k<0><<<blocks, threads, 0, s>>>(q_raw, k_raw, v_raw, conv_w, conv_state,
                                                        q_act, k_act, v_act, q_dim, k_dim, v_dim, conv_k, n, qkv_in_stride);
    }
    check_gdp_launch("gdp_conv1d_silu");
}

void gdp_recurrence_mamba2(const float * q_act, const float * k_act, const float * v_act,
                           const float * gate_raw, const float * alpha_raw, const float * beta_raw,
                           const float * ssm_a, const float * dt_bias, const float * ssm_norm,
                           float * state, float * gdp_out,
                           int H, int dk, int dv, int R, float decay_min, float rms_eps,
                           int n, cudaStream_t s,
                           bool v_hr_order, bool beta_hr_order, int gate_row_stride) {
    if (n <= 0 || H <= 0) return;
    if (dk == 128 && dv == 64) {
        // Both 128x64 paths share identical L2-norm, dot-tree, and RMSNorm FP32 order (bit-exact for all n >= 1);
        // n >= 4 is the CUDA/HIP crossover where 2-CTA/head SMEM staging beats single-launch 128x64_k.
        if (n >= 4 && R == 3) {
            const dim3 grid(2u, unsigned(H));
            gdp_recurrence_128x64_smem_prefill_k<<<grid, 512, 0, s>>>(
                q_act, k_act, v_act, gate_raw, alpha_raw, beta_raw,
                ssm_a, dt_bias, state, gdp_out, H, decay_min, n, v_hr_order, beta_hr_order, gate_row_stride);
            check_gdp_launch("gdp_recurrence_128x64_smem_prefill");
            if (gdp_out) {
                const unsigned gy = unsigned(std::min((n + 7) / 8, 65535));
                gdp_rmsnorm_64_inplace_k<<<dim3(unsigned(H), gy), dim3(32u, 8u), 0, s>>>(
                    gdp_out, ssm_norm, H, rms_eps, n);
                check_gdp_launch("gdp_rmsnorm_64_inplace");
            }
        } else {
            gdp_recurrence_128x64_k<<<H, 128, 0, s>>>(q_act, k_act, v_act, gate_raw, alpha_raw, beta_raw,
                                                      ssm_a, dt_bias, ssm_norm, state, gdp_out,
                                                      H, R, decay_min, rms_eps, n, v_hr_order, beta_hr_order, gate_row_stride);
            check_gdp_launch("gdp_recurrence_128x64");
        }
    } else {
        const size_t smem = size_t(dk + 2 * dv) * sizeof(float);
        if (smem + 4u * sizeof(float) > 48u * 1024u)
            throw std::invalid_argument("nemochonk: gdp_recurrence_generic shared memory exceeds 48 KiB");
        gdp_recurrence_generic_k<<<H, 128, smem, s>>>(q_act, k_act, v_act, gate_raw, alpha_raw, beta_raw,
                                                      ssm_a, dt_bias, ssm_norm, state, gdp_out,
                                                      H, dk, dv, R, decay_min, rms_eps, n, v_hr_order, beta_hr_order, gate_row_stride);
        check_gdp_launch("gdp_recurrence_generic");
    }
}

}  // namespace tqllm::nemochonk_cuda
