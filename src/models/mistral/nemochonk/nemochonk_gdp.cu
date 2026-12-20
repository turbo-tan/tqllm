#include "nemochonk_kernels.cuh"
#include "common_kernels.cuh"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace tqllm::nemochonk_cuda {
namespace {

using tqllm_cuda::common::block_sum;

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
        gdp_recurrence_128x64_k<<<H, 128, 0, s>>>(q_act, k_act, v_act, gate_raw, alpha_raw, beta_raw,
                                                  ssm_a, dt_bias, ssm_norm, state, gdp_out,
                                                  H, R, decay_min, rms_eps, n, v_hr_order, beta_hr_order);
        check_gdp_launch("gdp_recurrence_128x64");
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
