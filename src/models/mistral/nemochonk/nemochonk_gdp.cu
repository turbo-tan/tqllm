#include "nemochonk_kernels.cuh"
#include "common_kernels.cuh"
#include "debug.hpp"

#include <atomic>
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

__global__ void gdp_conv1d_silu_k(const float * __restrict__ q_raw, const float * __restrict__ k_raw,
                                  const float * __restrict__ v_raw, const float * __restrict__ conv_w,
                                  float * __restrict__ conv_state,
                                  float * __restrict__ q_act, float * __restrict__ k_act, float * __restrict__ v_act,
                                  int q_dim, int k_dim, int v_dim, int conv_k, int n) {
    const int ch = q_dim + k_dim + v_dim;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;

    const float * in_base = nullptr;
    float * out_base = nullptr;
    int stride = 0;
    if (c < q_dim) {
        in_base = q_raw + c;
        out_base = q_act + c;
        stride = q_dim;
    } else if (c < q_dim + k_dim) {
        const int off = c - q_dim;
        in_base = k_raw + off;
        out_base = k_act + off;
        stride = k_dim;
    } else {
        const int off = c - q_dim - k_dim;
        in_base = v_raw + off;
        out_base = v_act + off;
        stride = v_dim;
    }

    const int hist = conv_k - 1;
    const float * wc = conv_w + size_t(c) * size_t(conv_k);
    float * stp = conv_state + size_t(c) * size_t(hist);

    float w[8];
    float st[7];
    for (int j = 0; j < conv_k; ++j) w[j] = wc[j];
    for (int j = 0; j < hist; ++j) st[j] = stp[j];

    for (int t = 0; t < n; ++t) {
        const float x = in_base[size_t(t) * size_t(stride)];
        float acc = x * w[hist];
        for (int j = 0; j < hist; ++j) acc += st[j] * w[j];
        for (int j = 0; j + 1 < hist; ++j) st[j] = st[j + 1];
        if (hist > 0) st[hist - 1] = x;
        out_base[size_t(t) * size_t(stride)] = silu_dev(acc);
    }

    for (int j = 0; j < hist; ++j) stp[j] = st[j];
}

// Parallelized conv1d+SiLU prefill kernel across (channel, 16-token tile) when n >= 16 (n > hist).
// Keeps 100% coalesced channel reads and exact sliding-window register state, with 64x higher GPU occupancy.
__global__ void __launch_bounds__(256) gdp_conv1d_silu_prefill_k(
        const float * __restrict__ q_raw, const float * __restrict__ k_raw,
        const float * __restrict__ v_raw, const float * __restrict__ conv_w,
        float * __restrict__ conv_state,
        float * __restrict__ q_act, float * __restrict__ k_act, float * __restrict__ v_act,
        int q_dim, int k_dim, int v_dim, int conv_k, int n) {
    const int ch = q_dim + k_dim + v_dim;
    const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (c >= ch) return;

    const int t0 = int(blockIdx.y) * 16;
    const int t_end = min(n, t0 + 16);

    const float * in_base = nullptr;
    float * out_base = nullptr;
    int stride = 0;
    if (c < q_dim) {
        in_base = q_raw + c;
        out_base = q_act + c;
        stride = q_dim;
    } else if (c < q_dim + k_dim) {
        const int off = c - q_dim;
        in_base = k_raw + off;
        out_base = k_act + off;
        stride = k_dim;
    } else {
        const int off = c - q_dim - k_dim;
        in_base = v_raw + off;
        out_base = v_act + off;
        stride = v_dim;
    }

    const int hist = conv_k - 1;
    const float * wc = conv_w + size_t(c) * size_t(conv_k);
    float w[8];
    for (int j = 0; j < conv_k; ++j) w[j] = wc[j];

    float st[7];
    if (t0 == 0) {
        const float * stp = conv_state + size_t(c) * size_t(hist);
        for (int j = 0; j < hist; ++j) st[j] = stp[j];
    } else {
        for (int j = 0; j < hist; ++j) st[j] = __ldg(in_base + size_t(t0 - hist + j) * size_t(stride));
    }

    for (int t = t0; t < t_end; ++t) {
        const float x = __ldg(in_base + size_t(t) * size_t(stride));
        float acc = x * w[hist];
        for (int j = 0; j < hist; ++j) acc += st[j] * w[j];
        for (int j = 0; j + 1 < hist; ++j) st[j] = st[j + 1];
        if (hist > 0) st[hist - 1] = x;
        out_base[size_t(t) * size_t(stride)] = silu_dev(acc);
    }

    // conv_state is NOT written here: the tile-0 block of this channel reads it, and blocks run in no fixed order,
    // so a last-tile write could land before that read. gdp_conv_state_store_k updates it after this kernel.
}

// New conv state after a prefill of n >= 16 > hist tokens: the last `hist` raw inputs (stream-ordered after the
// prefill kernel, which reads the old state).
__global__ void gdp_conv_state_store_k(const float * __restrict__ q_raw, const float * __restrict__ k_raw,
                                       const float * __restrict__ v_raw, float * __restrict__ conv_state,
                                       int q_dim, int k_dim, int v_dim, int hist, int n) {
    const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (c >= q_dim + k_dim + v_dim) return;
    const float * in_base;
    int stride;
    if (c < q_dim) { in_base = q_raw + c; stride = q_dim; }
    else if (c < q_dim + k_dim) { in_base = k_raw + (c - q_dim); stride = k_dim; }
    else { in_base = v_raw + (c - q_dim - k_dim); stride = v_dim; }
    float * stp = conv_state + size_t(c) * size_t(hist);
    for (int j = 0; j < hist; ++j) stp[j] = in_base[size_t(n - hist + j) * size_t(stride)];
}

// Fast specialized kernel for NemoChonk Nano (D_k == 128, D_v == 64):
// 1 block of 128 threads (4 warps) per head. Splits S[128, 64] as 2 threads per column j:
// thread tx has j = tx & 63 and half = tx >> 6 (rows [half*64 .. half*64+63]).
// Entire rectangular state stays in registers across all n tokens (1 HBM read + 1 HBM write per chunk).
__global__ void gdp_recurrence_128x64_k(const float * __restrict__ q_act, const float * __restrict__ k_act,
                                        const float * __restrict__ v_act, const float * __restrict__ gate_raw,
                                        const float * __restrict__ alpha_raw, const float * __restrict__ beta_raw,
                                        const float * __restrict__ ssm_a, const float * __restrict__ dt_bias,
                                        const float * __restrict__ ssm_norm, float * __restrict__ state,
                                        float * __restrict__ gdp_out,
                                        int H, int R, float decay_min, float rms_eps, int n,
                                        bool v_hr_order, bool beta_hr_order) {
    const int h = blockIdx.x;
    const int tx = threadIdx.x;
    const int j = tx & 63;
    const int half = tx >> 6;  // 0 or 1
    const int row0 = half * 64;

    float * sh_ptr = state + size_t(h) * 128u * 64u;
    float s_reg[64];
#pragma unroll
    for (int m = 0; m < 64; ++m) {
        s_reg[m] = sh_ptr[(row0 + m) * 64 + j];
    }

    __shared__ float s_qk[128];
    __shared__ float s_v[64];
    __shared__ float s_part[128];
    __shared__ float s_o[64];
    __shared__ float s_red[4];

    const float a_h = ssm_a[h];
    const float dt_b = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);

    for (int t = 0; t < n; ++t) {
        // Decay applied once per token before r = 0
        float g = softplus_dev(alpha_raw[size_t(t) * size_t(H) + h] + dt_b) * a_h;
        if (decay_min < 0.0f && !isnan(g)) g = fminf(fmaxf(g, decay_min), 0.0f);
        const float decay = expf(g);
#pragma unroll
        for (int m = 0; m < 64; ++m) s_reg[m] *= decay;

        // R Householder updates
        for (int r = 0; r < R; ++r) {
            const size_t rh = (size_t(t) * size_t(R) + size_t(r)) * size_t(H) + size_t(h);
            const size_t hr = (size_t(t) * size_t(H) + size_t(h)) * size_t(R) + size_t(r);
            const size_t v_idx = v_hr_order ? hr : rh;
            const size_t b_idx = beta_hr_order ? hr : rh;
            const float kv = k_act[rh * 128u + size_t(tx)];
            const float kss = block_sum(kv * kv, s_red);
            s_qk[tx] = kv * rsqrtf(kss + kGdpL2Eps);
            if (tx < 64) s_v[tx] = v_act[v_idx * 64u + size_t(tx)];
            __syncthreads();

            float acc = 0.0f;
#pragma unroll
            for (int m = 0; m < 64; ++m) acc += s_reg[m] * s_qk[row0 + m];
            s_part[half * 64 + j] = acc;
            __syncthreads();

            const float beta = tqllm_cuda::common::sigm(beta_raw[b_idx]);
            const float delta = beta * (s_v[j] - (s_part[j] + s_part[64 + j]));
#pragma unroll
            for (int m = 0; m < 64; ++m) s_reg[m] += s_qk[row0 + m] * delta;
            __syncthreads();
        }

        if (!gdp_out) continue;

        // Readout after r = R - 1 with L2-normalized q scaled by 1/sqrt(128)
        const size_t th = size_t(t) * size_t(H) + size_t(h);
        const float qv = q_act[th * 128u + size_t(tx)];
        const float qss = block_sum(qv * qv, s_red);
        s_qk[tx] = qv * rsqrtf(qss + kGdpL2Eps) * q_scale;
        __syncthreads();

        float oacc = 0.0f;
#pragma unroll
        for (int m = 0; m < 64; ++m) oacc += s_reg[m] * s_qk[row0 + m];
        s_part[half * 64 + j] = oacc;
        __syncthreads();

        float osq = 0.0f;
        if (tx < 64) {
            const float gv = gate_raw[th * 64u + size_t(tx)];
            const float val = (s_part[tx] + s_part[64 + tx]) * silu_dev(gv);
            s_o[tx] = val;
            osq = val * val;
        }
        const float oss = block_sum(osq, s_red);
        if (tx < 64) {
            const float inv_o = rsqrtf(oss / 64.0f + rms_eps);
            gdp_out[th * 64u + size_t(tx)] = s_o[tx] * inv_o * ssm_norm[size_t(h) * 64u + size_t(tx)];
        }
        __syncthreads();
    }

#pragma unroll
    for (int m = 0; m < 64; ++m) {
        sh_ptr[(row0 + m) * 64 + j] = s_reg[m];
    }
}

// Zero-barrier, zero-shared-memory multi-block prefill kernel for NemoChonk Nano (D_k == 128, D_v == 64, n >= 16):
// Columns j in [0..63] of S_h[128, 64] are 100% independent across all n tokens and R Householder updates.
// Grid (32, H) = 768 CTAs for H=24 (2 warps = 64 threads/CTA, 1 warp of 32 lanes per column j = cg*2 + warp).
// Lane `lane` in [0..31] owns the 4 contiguous rows [4*lane .. 4*lane+3] of column j in 4 registers (s0..s3)
// and loads 1 float4 of k_act / q_act (32 * 4 == 128 == D_k!), computing L2 norms and dot products purely via
// warp_sum shuffles with ZERO __syncthreads() across all n tokens!
__global__ void __launch_bounds__(64) gdp_recurrence_128x64_prefill_k(
        const float * __restrict__ q_act, const float * __restrict__ k_act,
        const float * __restrict__ v_act, const float * __restrict__ gate_raw,
        const float * __restrict__ alpha_raw, const float * __restrict__ beta_raw,
        const float * __restrict__ ssm_a, const float * __restrict__ dt_bias,
        float * __restrict__ state, float * __restrict__ gdp_out,
        int H, int R, float decay_min, int n,
        bool v_hr_order, bool beta_hr_order) {
    const int cg = int(blockIdx.x);   // 0..31 (2 columns per CTA)
    const int h = int(blockIdx.y);    // 0..H-1
    const int tx = int(threadIdx.x);  // 0..63
    const int warp = tx >> 5;         // 0..1
    const int lane = tx & 31;         // 0..31
    const int j = cg * 2 + warp;      // 0..63
    const int r0 = lane * 4;

    float * sh_ptr = state + size_t(h) * 128u * 64u;
    float s0 = sh_ptr[(r0 + 0) * 64 + j];
    float s1 = sh_ptr[(r0 + 1) * 64 + j];
    float s2 = sh_ptr[(r0 + 2) * 64 + j];
    float s3 = sh_ptr[(r0 + 3) * 64 + j];

    const bool vec_aligned = ((reinterpret_cast<uintptr_t>(k_act) | reinterpret_cast<uintptr_t>(q_act)) & 15u) == 0u;
    const float a_h = ssm_a[h];
    const float dt_b = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);

    for (int t = 0; t < n; ++t) {
        float g = softplus_dev(alpha_raw[size_t(t) * size_t(H) + size_t(h)] + dt_b) * a_h;
        if (decay_min < 0.0f && !isnan(g)) g = fminf(fmaxf(g, decay_min), 0.0f);
        const float decay = expf(g);
        s0 *= decay;
        s1 *= decay;
        s2 *= decay;
        s3 *= decay;

        for (int r = 0; r < R; ++r) {
            const size_t rh = (size_t(t) * size_t(R) + size_t(r)) * size_t(H) + size_t(h);
            const size_t hr = (size_t(t) * size_t(H) + size_t(h)) * size_t(R) + size_t(r);
            const size_t v_idx = v_hr_order ? hr : rh;
            const size_t b_idx = beta_hr_order ? hr : rh;
            const float * kp = k_act + rh * 128u + size_t(r0);
            float k0, k1, k2, k3;
            if (vec_aligned) {
                const float4 kv4 = __ldg(reinterpret_cast<const float4 *>(kp));
                k0 = kv4.x; k1 = kv4.y; k2 = kv4.z; k3 = kv4.w;
            } else {
                k0 = __ldg(kp + 0); k1 = __ldg(kp + 1); k2 = __ldg(kp + 2); k3 = __ldg(kp + 3);
            }
            const float kss = warp_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
            const float inv_k = rsqrtf(kss + kGdpL2Eps);
            k0 *= inv_k;
            k1 *= inv_k;
            k2 *= inv_k;
            k3 *= inv_k;

            const float mem = warp_sum(s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3);
            const float beta = tqllm_cuda::common::sigm(beta_raw[b_idx]);
            const float delta = beta * (v_act[v_idx * 64u + size_t(j)] - mem);
            s0 += k0 * delta;
            s1 += k1 * delta;
            s2 += k2 * delta;
            s3 += k3 * delta;
        }

        if (!gdp_out) continue;

        const size_t th = size_t(t) * size_t(H) + size_t(h);
        const float * qp = q_act + th * 128u + size_t(r0);
        float q0, q1, q2, q3;
        if (vec_aligned) {
            const float4 qv4 = __ldg(reinterpret_cast<const float4 *>(qp));
            q0 = qv4.x; q1 = qv4.y; q2 = qv4.z; q3 = qv4.w;
        } else {
            q0 = __ldg(qp + 0); q1 = __ldg(qp + 1); q2 = __ldg(qp + 2); q3 = __ldg(qp + 3);
        }
        const float qss = warp_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        const float inv_q = rsqrtf(qss + kGdpL2Eps) * q_scale;
        const float oacc = warp_sum(s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3) * inv_q;
        if (lane == 0) {
            gdp_out[th * 64u + size_t(j)] = oacc * silu_dev(gate_raw[th * 64u + size_t(j)]);
        }
    }

    sh_ptr[(r0 + 0) * 64 + j] = s0;
    sh_ptr[(r0 + 1) * 64 + j] = s1;
    sh_ptr[(r0 + 2) * 64 + j] = s2;
    sh_ptr[(r0 + 3) * 64 + j] = s3;
}

// 8-token SMEM-staged + pre-normalized 1-warp/column prefill kernel (D_k == 128, D_v == 64, R == 3, n >= 16):
// Grid (16, H) = 384+ CTAs (4 columns/CTA), 128 threads/CTA (4 warps; 4 rows/thread in registers s0..s3).
__global__ void __launch_bounds__(128) gdp_recurrence_128x64_smem_prefill_k(
        const float * __restrict__ q_act, const float * __restrict__ k_act,
        const float * __restrict__ v_act, const float * __restrict__ gate_raw,
        const float * __restrict__ alpha_raw, const float * __restrict__ beta_raw,
        const float * __restrict__ ssm_a, const float * __restrict__ dt_bias,
        float * __restrict__ state, float * __restrict__ gdp_out,
        int H, float decay_min, int n,
        bool v_hr_order, bool beta_hr_order) {
    constexpr int R = 3;
    constexpr int B = 8;
    const int j0 = int(blockIdx.x) * 4;
    const int h = int(blockIdx.y);
    const int tx = int(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int col_local = warp;
    const int j = j0 + col_local;
    const int r0 = lane * 4;

    float * sh_ptr = state + size_t(h) * 128u * 64u;
    float s0 = sh_ptr[(r0 + 0) * 64 + j];
    float s1 = sh_ptr[(r0 + 1) * 64 + j];
    float s2 = sh_ptr[(r0 + 2) * 64 + j];
    float s3 = sh_ptr[(r0 + 3) * 64 + j];

    __shared__ float s_k[B][R][128];
    __shared__ float s_q[B][128];
    __shared__ float s_v[B][R][4];
    __shared__ float s_gate[B][4];
    __shared__ float s_decay[B];
    __shared__ float s_beta[B][R];

    const bool vec_aligned = ((reinterpret_cast<uintptr_t>(k_act) | reinterpret_cast<uintptr_t>(q_act)) & 15u) == 0u;
    const float a_h = ssm_a[h];
    const float dt_b = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);

    for (int t0 = 0; t0 < n; t0 += B) {
        const int cur_b = min(B, n - t0);
        const int n_vecs = cur_b * 4;
        for (int vi = warp; vi < n_vecs; vi += 4) {
            const int is_q = (vi >= cur_b * 3);
            const int u = is_q ? (vi - cur_b * 3) : (vi / 3);
            const int r = is_q ? 0 : (vi % 3);
            const int t = t0 + u;
            const float * src = is_q
                ? (q_act + (size_t(t) * size_t(H) + size_t(h)) * 128u + size_t(r0))
                : (k_act + ((size_t(t) * size_t(R) + size_t(r)) * size_t(H) + size_t(h)) * 128u + size_t(r0));
            float x0, x1, x2, x3;
            if (vec_aligned) {
                const float4 v4 = __ldg(reinterpret_cast<const float4 *>(src));
                x0 = v4.x; x1 = v4.y; x2 = v4.z; x3 = v4.w;
            } else {
                x0 = __ldg(src + 0); x1 = __ldg(src + 1); x2 = __ldg(src + 2); x3 = __ldg(src + 3);
            }
            const float ss = warp_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
            const float inv = rsqrtf(ss + kGdpL2Eps) * (is_q ? q_scale : 1.0f);
            float * dst = is_q ? (s_q[u] + r0) : (s_k[u][r] + r0);
            *reinterpret_cast<float4 *>(dst) = make_float4(x0 * inv, x1 * inv, x2 * inv, x3 * inv);
        }

        const int n_vg = cur_b * 4;
        for (int idx = tx; idx < n_vg; idx += 128) {
            const int u = idx >> 2;
            const int c = idx & 3;
            const int t = t0 + u;
            if (gdp_out) {
                s_gate[u][c] = __ldg(gate_raw + (size_t(t) * size_t(H) + size_t(h)) * 64u + size_t(j0 + c));
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const size_t rh = (size_t(t) * size_t(R) + size_t(r)) * size_t(H) + size_t(h);
                const size_t hr = (size_t(t) * size_t(H) + size_t(h)) * size_t(R) + size_t(r);
                s_v[u][r][c] = __ldg(v_act + (v_hr_order ? hr : rh) * 64u + size_t(j0 + c));
            }
        }
        if (tx < cur_b) {
            float g = softplus_dev(__ldg(alpha_raw + size_t(t0 + tx) * size_t(H) + size_t(h)) + dt_b) * a_h;
            if (decay_min < 0.0f && !isnan(g)) g = fminf(fmaxf(g, decay_min), 0.0f);
            s_decay[tx] = expf(g);
        }
        if (tx >= 32 && tx < 32 + cur_b * R) {
            const int bi = tx - 32;
            const int u = bi / R;
            const int r = bi % R;
            const int t = t0 + u;
            const size_t rh = (size_t(t) * size_t(R) + size_t(r)) * size_t(H) + size_t(h);
            const size_t hr = (size_t(t) * size_t(H) + size_t(h)) * size_t(R) + size_t(r);
            s_beta[u][r] = tqllm_cuda::common::sigm(__ldg(beta_raw + (beta_hr_order ? hr : rh)));
        }
        __syncthreads();

        for (int u = 0; u < cur_b; ++u) {
            const float decay = s_decay[u];
            s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;

#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float4 kv4 = *reinterpret_cast<const float4 *>(s_k[u][r] + r0);
                const float dot = warp_sum(s0 * kv4.x + s1 * kv4.y + s2 * kv4.z + s3 * kv4.w);
                const float delta = s_beta[u][r] * (s_v[u][r][col_local] - dot);
                s0 += kv4.x * delta; s1 += kv4.y * delta; s2 += kv4.z * delta; s3 += kv4.w * delta;
            }

            if (gdp_out) {
                const float4 qv4 = *reinterpret_cast<const float4 *>(s_q[u] + r0);
                const float oacc = warp_sum(s0 * qv4.x + s1 * qv4.y + s2 * qv4.z + s3 * qv4.w);
                if (lane == 0) {
                    const size_t th = size_t(t0 + u) * size_t(H) + size_t(h);
                    gdp_out[th * 64u + size_t(j)] = oacc * silu_dev(s_gate[u][col_local]);
                }
            }
        }
        if (t0 + B < n) __syncthreads();
    }

    sh_ptr[(r0 + 0) * 64 + j] = s0;
    sh_ptr[(r0 + 1) * 64 + j] = s1;
    sh_ptr[(r0 + 2) * 64 + j] = s2;
    sh_ptr[(r0 + 3) * 64 + j] = s3;
}

// Multi-column-per-warp SMEM-staged prefill kernel (D_k == 128, D_v == 64, R == 3, n >= 16):
// 2 warps/CTA (64 threads), CPW columns/warp in registers (reuses normalized s_k/s_q float4 across CPW columns).
template <int CPW>
__global__ void __launch_bounds__(64) gdp_recurrence_128x64_smem_prefill_wide_k(
        const float * __restrict__ q_act, const float * __restrict__ k_act,
        const float * __restrict__ v_act, const float * __restrict__ gate_raw,
        const float * __restrict__ alpha_raw, const float * __restrict__ beta_raw,
        const float * __restrict__ ssm_a, const float * __restrict__ dt_bias,
        float * __restrict__ state, float * __restrict__ gdp_out,
        int H, float decay_min, int n,
        bool v_hr_order, bool beta_hr_order) {
    constexpr int R = 3;
    constexpr int B = 8;
    constexpr int COL_BLK = 2 * CPW;
    const int j0 = int(blockIdx.x) * COL_BLK;
    const int h = int(blockIdx.y);
    const int tx = int(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int r0 = lane * 4;

    float * sh_ptr = state + size_t(h) * 128u * 64u;
    float s[CPW][4];
#pragma unroll
    for (int c = 0; c < CPW; ++c) {
        const int j = j0 + warp * CPW + c;
        s[c][0] = sh_ptr[(r0 + 0) * 64 + j];
        s[c][1] = sh_ptr[(r0 + 1) * 64 + j];
        s[c][2] = sh_ptr[(r0 + 2) * 64 + j];
        s[c][3] = sh_ptr[(r0 + 3) * 64 + j];
    }

    __shared__ float s_k[B][R][128];
    __shared__ float s_q[B][128];
    __shared__ float s_v[B][R][COL_BLK];
    __shared__ float s_gate[B][COL_BLK];
    __shared__ float s_decay[B];
    __shared__ float s_beta[B][R];

    const bool vec_aligned = ((reinterpret_cast<uintptr_t>(k_act) | reinterpret_cast<uintptr_t>(q_act)) & 15u) == 0u;
    const float a_h = ssm_a[h];
    const float dt_b = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);

    for (int t0 = 0; t0 < n; t0 += B) {
        const int cur_b = min(B, n - t0);
        const int n_vecs = cur_b * 4;
        for (int vi = warp; vi < n_vecs; vi += 2) {
            const int is_q = (vi >= cur_b * 3);
            const int u = is_q ? (vi - cur_b * 3) : (vi / 3);
            const int r = is_q ? 0 : (vi % 3);
            const int t = t0 + u;
            const float * src = is_q
                ? (q_act + (size_t(t) * size_t(H) + size_t(h)) * 128u + size_t(r0))
                : (k_act + ((size_t(t) * size_t(R) + size_t(r)) * size_t(H) + size_t(h)) * 128u + size_t(r0));
            float x0, x1, x2, x3;
            if (vec_aligned) {
                const float4 v4 = __ldg(reinterpret_cast<const float4 *>(src));
                x0 = v4.x; x1 = v4.y; x2 = v4.z; x3 = v4.w;
            } else {
                x0 = __ldg(src + 0); x1 = __ldg(src + 1); x2 = __ldg(src + 2); x3 = __ldg(src + 3);
            }
            const float ss = warp_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
            const float inv = rsqrtf(ss + kGdpL2Eps) * (is_q ? q_scale : 1.0f);
            float * dst = is_q ? (s_q[u] + r0) : (s_k[u][r] + r0);
            *reinterpret_cast<float4 *>(dst) = make_float4(x0 * inv, x1 * inv, x2 * inv, x3 * inv);
        }

        const int n_vg = cur_b * COL_BLK;
        for (int idx = tx; idx < n_vg; idx += 64) {
            const int u = idx / COL_BLK;
            const int c = idx % COL_BLK;
            const int t = t0 + u;
            if (gdp_out) {
                s_gate[u][c] = __ldg(gate_raw + (size_t(t) * size_t(H) + size_t(h)) * 64u + size_t(j0 + c));
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const size_t rh = (size_t(t) * size_t(R) + size_t(r)) * size_t(H) + size_t(h);
                const size_t hr = (size_t(t) * size_t(H) + size_t(h)) * size_t(R) + size_t(r);
                s_v[u][r][c] = __ldg(v_act + (v_hr_order ? hr : rh) * 64u + size_t(j0 + c));
            }
        }
        if (tx < cur_b) {
            float g = softplus_dev(__ldg(alpha_raw + size_t(t0 + tx) * size_t(H) + size_t(h)) + dt_b) * a_h;
            if (decay_min < 0.0f && !isnan(g)) g = fminf(fmaxf(g, decay_min), 0.0f);
            s_decay[tx] = expf(g);
        }
        if (tx >= 32 && tx < 32 + cur_b * R) {
            const int bi = tx - 32;
            const int u = bi / R;
            const int r = bi % R;
            const int t = t0 + u;
            const size_t rh = (size_t(t) * size_t(R) + size_t(r)) * size_t(H) + size_t(h);
            const size_t hr = (size_t(t) * size_t(H) + size_t(h)) * size_t(R) + size_t(r);
            s_beta[u][r] = tqllm_cuda::common::sigm(__ldg(beta_raw + (beta_hr_order ? hr : rh)));
        }
        __syncthreads();

        for (int u = 0; u < cur_b; ++u) {
            const float decay = s_decay[u];
#pragma unroll
            for (int c = 0; c < CPW; ++c) {
                s[c][0] *= decay; s[c][1] *= decay; s[c][2] *= decay; s[c][3] *= decay;
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float4 kv4 = *reinterpret_cast<const float4 *>(s_k[u][r] + r0);
                const float beta_ur = s_beta[u][r];
#pragma unroll
                for (int c = 0; c < CPW; ++c) {
                    const float dot = warp_sum(s[c][0] * kv4.x + s[c][1] * kv4.y + s[c][2] * kv4.z + s[c][3] * kv4.w);
                    const float delta = beta_ur * (s_v[u][r][warp * CPW + c] - dot);
                    s[c][0] += kv4.x * delta; s[c][1] += kv4.y * delta; s[c][2] += kv4.z * delta; s[c][3] += kv4.w * delta;
                }
            }
            if (gdp_out) {
                const float4 qv4 = *reinterpret_cast<const float4 *>(s_q[u] + r0);
                const size_t th = size_t(t0 + u) * size_t(H) + size_t(h);
#pragma unroll
                for (int c = 0; c < CPW; ++c) {
                    const float oacc = warp_sum(s[c][0] * qv4.x + s[c][1] * qv4.y + s[c][2] * qv4.z + s[c][3] * qv4.w);
                    if (lane == 0) {
                        const int j = j0 + warp * CPW + c;
                        gdp_out[th * 64u + size_t(j)] = oacc * silu_dev(s_gate[u][warp * CPW + c]);
                    }
                }
            }
        }
        if (t0 + B < n) __syncthreads();
    }

#pragma unroll
    for (int c = 0; c < CPW; ++c) {
        const int j = j0 + warp * CPW + c;
        sh_ptr[(r0 + 0) * 64 + j] = s[c][0];
        sh_ptr[(r0 + 1) * 64 + j] = s[c][1];
        sh_ptr[(r0 + 2) * 64 + j] = s[c][2];
        sh_ptr[(r0 + 3) * 64 + j] = s[c][3];
    }
}

std::atomic<int> g_gdp_pf_wide{-1};

__global__ void __launch_bounds__(256) gdp_rmsnorm_64_inplace_k(
        float * __restrict__ gdp_out, const float * __restrict__ ssm_norm,
        int H, float rms_eps, size_t total_th) {
    const int j = int(threadIdx.x);   // 0..63 (2 warps per (t, h) row)
    const int ry = int(threadIdx.y);  // 0..3  (4 rows per CTA)
    const size_t th = size_t(blockIdx.x) * 4u + size_t(ry);
    const int warp = j >> 5;
    const int lane = j & 31;

    __shared__ float s_wsum[4][2];

    float val = 0.0f;
    if (th < total_th) {
        val = gdp_out[th * 64u + size_t(j)];
    }
    const float wsum = warp_sum(val * val);
    if (lane == 0) s_wsum[ry][warp] = wsum;
    __syncthreads();

    if (th < total_th) {
        const int h = int(th % size_t(H));
        const float oss = s_wsum[ry][0] + s_wsum[ry][1];
        const float inv_o = rsqrtf(oss * (1.0f / 64.0f) + rms_eps);
        gdp_out[th * 64u + size_t(j)] = val * inv_o * ssm_norm[size_t(h) * 64u + size_t(j)];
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
                                         bool v_hr_order, bool beta_hr_order) {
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
        float g = softplus_dev(alpha_raw[size_t(t) * size_t(H) + h] + dt_b) * a_h;
        if (decay_min < 0.0f && !isnan(g)) g = fminf(fmaxf(g, decay_min), 0.0f);
        const float decay = expf(g);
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
            const float val = acc * silu_dev(gate_raw[th * size_t(dv) + size_t(j)]);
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

void set_gdp_prefill_wide_mode(int mode) {
    g_gdp_pf_wide.store((mode == 1 || mode == 2) ? mode : 0, std::memory_order_relaxed);
}

int gdp_prefill_wide_mode() {
    int m = g_gdp_pf_wide.load(std::memory_order_relaxed);
    if (m < 0) {
        const int v = tqllm::debug_int("nc_gdp_pf_wide");
        m = (v == 1 || v == 2) ? v : 0;
        g_gdp_pf_wide.store(m, std::memory_order_relaxed);
    }
    return m;
}

void gdp_conv1d_silu(const float * q_raw, const float * k_raw, const float * v_raw,
                     const float * conv_w, float * conv_state,
                     float * q_act, float * k_act, float * v_act,
                     int H, int dk, int dv, int R, int conv_k, int n, cudaStream_t s) {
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
        gdp_conv1d_silu_prefill_k<<<grid, threads, 0, s>>>(q_raw, k_raw, v_raw, conv_w, conv_state,
                                                           q_act, k_act, v_act, q_dim, k_dim, v_dim, conv_k, n);
        check_gdp_launch("gdp_conv1d_silu_prefill");
        if (conv_k > 1) {
            gdp_conv_state_store_k<<<blocks, threads, 0, s>>>(q_raw, k_raw, v_raw, conv_state,
                                                             q_dim, k_dim, v_dim, conv_k - 1, n);
            check_gdp_launch("gdp_conv_state_store");
        }
        return;
    }
    gdp_conv1d_silu_k<<<blocks, threads, 0, s>>>(q_raw, k_raw, v_raw, conv_w, conv_state,
                                                 q_act, k_act, v_act, q_dim, k_dim, v_dim, conv_k, n);
    check_gdp_launch("gdp_conv1d_silu");
}

void gdp_recurrence_mamba2(const float * q_act, const float * k_act, const float * v_act,
                           const float * gate_raw, const float * alpha_raw, const float * beta_raw,
                           const float * ssm_a, const float * dt_bias, const float * ssm_norm,
                           float * state, float * gdp_out,
                           int H, int dk, int dv, int R, float decay_min, float rms_eps,
                           int n, cudaStream_t s,
                           bool v_hr_order, bool beta_hr_order) {
    if (n <= 0 || H <= 0) return;
    if (dk == 128 && dv == 64) {
        if (n >= 16) {
            if (R == 3) {
                const int wide_mode = gdp_prefill_wide_mode();
                if (wide_mode == 1) {
                    const dim3 grid(8u, unsigned(H));
                    gdp_recurrence_128x64_smem_prefill_wide_k<4><<<grid, 64, 0, s>>>(
                        q_act, k_act, v_act, gate_raw, alpha_raw, beta_raw,
                        ssm_a, dt_bias, state, gdp_out, H, decay_min, n, v_hr_order, beta_hr_order);
                } else if (wide_mode == 2) {
                    const dim3 grid(16u, unsigned(H));
                    gdp_recurrence_128x64_smem_prefill_wide_k<2><<<grid, 64, 0, s>>>(
                        q_act, k_act, v_act, gate_raw, alpha_raw, beta_raw,
                        ssm_a, dt_bias, state, gdp_out, H, decay_min, n, v_hr_order, beta_hr_order);
                } else {
                    const dim3 grid(16u, unsigned(H));
                    gdp_recurrence_128x64_smem_prefill_k<<<grid, 128, 0, s>>>(
                        q_act, k_act, v_act, gate_raw, alpha_raw, beta_raw,
                        ssm_a, dt_bias, state, gdp_out, H, decay_min, n, v_hr_order, beta_hr_order);
                }
            } else {
                const dim3 grid(32u, unsigned(H));
                gdp_recurrence_128x64_prefill_k<<<grid, 64, 0, s>>>(
                    q_act, k_act, v_act, gate_raw, alpha_raw, beta_raw,
                    ssm_a, dt_bias, state, gdp_out, H, R, decay_min, n, v_hr_order, beta_hr_order);
            }
            check_gdp_launch("gdp_recurrence_128x64_prefill");
            if (gdp_out) {
                const size_t total_th = size_t(n) * size_t(H);
                const unsigned norm_blocks = unsigned((total_th + 3u) / 4u);
                gdp_rmsnorm_64_inplace_k<<<norm_blocks, dim3(64u, 4u), 0, s>>>(
                    gdp_out, ssm_norm, H, rms_eps, total_th);
                check_gdp_launch("gdp_rmsnorm_64_inplace");
            }
        } else {
            gdp_recurrence_128x64_k<<<H, 128, 0, s>>>(q_act, k_act, v_act, gate_raw, alpha_raw, beta_raw,
                                                      ssm_a, dt_bias, ssm_norm, state, gdp_out,
                                                      H, R, decay_min, rms_eps, n, v_hr_order, beta_hr_order);
            check_gdp_launch("gdp_recurrence_128x64");
        }
    } else {
        const size_t smem = size_t(dk + 2 * dv) * sizeof(float);
        if (smem + 4u * sizeof(float) > 48u * 1024u)
            throw std::invalid_argument("nemochonk: gdp_recurrence_generic shared memory exceeds 48 KiB");
        gdp_recurrence_generic_k<<<H, 128, smem, s>>>(q_act, k_act, v_act, gate_raw, alpha_raw, beta_raw,
                                                      ssm_a, dt_bias, ssm_norm, state, gdp_out,
                                                      H, dk, dv, R, decay_min, rms_eps, n, v_hr_order, beta_hr_order);
        check_gdp_launch("gdp_recurrence_generic");
    }
}

}  // namespace tqllm::nemochonk_cuda
