#include "common.cuh"
#include "decode_rules.hpp"
#include "device_caps.hpp"
#include "qwen4exp_kernels.cuh"
#include "gdn_seq_fast.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace tqllm_cuda {
namespace {

template <int MAXN, int VPW = 4, bool TREE = false>
__device__ __forceinline__ void gdn_fused_body(
    const float * __restrict__ qkv, const float * __restrict__ history, const float * __restrict__ conv_w,
    float * __restrict__ next_history, float * __restrict__ conv_out,
    const float * __restrict__ alpha, const float * __restrict__ beta,
    const float * __restrict__ neg_a, const float * __restrict__ bias,
    const float * __restrict__ state, float * __restrict__ next_state, float * __restrict__ out,
    int kh, int vh, int n, float eps, bool state_f16, bool grouped,
    const int * __restrict__ d_par = nullptr) {
    constexpr int D = 128, VCHUNK = 4 * VPW;
    const int head = int(blockIdx.x), v0 = int(blockIdx.y) * VCHUNK;
    const int key_head = gdn_key_head(head, kh, vh, grouped);
    const int channels = (2 * kh + vh) * D;
    const int lane = int(threadIdx.x), warp = int(threadIdx.y), tid = warp * 32 + lane;

    __shared__ float sm_q[MAXN][D];
    __shared__ float sm_k[MAXN][D];
    __shared__ float sm_v[MAXN][VCHUNK];
    __shared__ float sm_decay[MAXN];
    __shared__ float sm_beta[MAXN];
    __shared__ int spar[TREE ? MAXN : 1];
    if constexpr (TREE) {
        if (tid < n) spar[tid] = d_par[tid];
        __syncthreads();
    }

    auto conv_ch = [&](int ch, float * dst, int dst_stride, bool write_global) {
        const float * cw = conv_w + int64_t(ch) * 4;
        const float w0 = __ldg(cw + 0), w1 = __ldg(cw + 1), w2 = __ldg(cw + 2), w3 = __ldg(cw + 3);
        float vals[MAXN + 3];
        for (int k = 0; k < 3; ++k) vals[k] = __ldg(history + int64_t(k) * channels + ch);
        for (int t = 0; t < n; ++t) vals[3 + t] = __ldg(qkv + int64_t(t) * channels + ch);
        for (int t = 0; t < n; ++t) {
            float v0c, v1c, v2c, v3c;
            if constexpr (TREE) {
                const int p1 = spar[t];
                const int p2 = p1 >= 0 ? spar[p1] : -1;
                const int p3 = p2 >= 0 ? spar[p2] : -1;
                v3c = vals[3 + t];
                v2c = p1 >= 0 ? vals[3 + p1] : vals[2];
                v1c = p2 >= 0 ? vals[3 + p2] : (p1 >= 0 ? vals[2] : vals[1]);
                v0c = p3 >= 0 ? vals[3 + p3] : (p2 >= 0 ? vals[2] : (p1 >= 0 ? vals[1] : vals[0]));
            } else {
                v0c = vals[t + 0]; v1c = vals[t + 1]; v2c = vals[t + 2]; v3c = vals[t + 3];
            }
            float sum = 0.f;
            sum = __fadd_rn(sum, __fmul_rn(v0c, w0));
            sum = __fadd_rn(sum, __fmul_rn(v1c, w1));
            sum = __fadd_rn(sum, __fmul_rn(v2c, w2));
            sum = __fadd_rn(sum, __fmul_rn(v3c, w3));
            const float s = sum / (1.f + expf(-sum));
            dst[t * dst_stride] = s;
            if (conv_out && write_global) conv_out[int64_t(t) * channels + ch] = s;
        }
        if constexpr (!TREE) {
            if (write_global) {
                for (int k = 0; k < 3; ++k) next_history[int64_t(k) * channels + ch] = vals[n + k];
            }
        }
    };

    const bool write_qk = (grouped ? head % (vh / kh) == 0 : head < kh) && blockIdx.y == 0;
    conv_ch(key_head * D + tid, &sm_q[0][tid], D, write_qk);
    conv_ch((kh + key_head) * D + tid, &sm_k[0][tid], D, write_qk);
    if (tid < VCHUNK) conv_ch((2 * kh + head) * D + v0 + tid, &sm_v[0][tid], VCHUNK, true);
    if (tid < n) {
        const int i = tid * vh + head;
        const float a = __ldg(alpha + i) + __ldg(bias + head);
        const float softplus = fmaxf(a, 0.f) + log1pf(expf(-fabsf(a)));
        sm_decay[tid] = expf(__ldg(neg_a + head) * softplus);
        sm_beta[tid] = 1.f / (1.f + expf(-__ldg(beta + i)));
    }
    __syncthreads();

    for (int t = warp; t < n; t += 4) {
        const float4 q4 = *reinterpret_cast<const float4 *>(&sm_q[t][lane * 4]);
        const float4 k4 = *reinterpret_cast<const float4 *>(&sm_k[t][lane * 4]);
        float qq = q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w;
        float kk = k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w;
        for (int d = 16; d; d >>= 1) {
            qq += __shfl_xor_sync(0xffffffffu, qq, d);
            kk += __shfl_xor_sync(0xffffffffu, kk, d);
        }
        const float qscale = rsqrtf(fmaxf(qq, eps * eps)) / sqrtf(float(D));
        const float kscale = rsqrtf(fmaxf(kk, eps * eps));
        *reinterpret_cast<float4 *>(&sm_q[t][lane * 4]) = make_float4(q4.x * qscale, q4.y * qscale, q4.z * qscale, q4.w * qscale);
        *reinterpret_cast<float4 *>(&sm_k[t][lane * 4]) = make_float4(k4.x * kscale, k4.y * kscale, k4.z * kscale, k4.w * kscale);
    }
    __syncthreads();

    const int value0 = v0 + warp * VPW;
    float column[VPW][4];
#pragma unroll
    for (int v = 0; v < VPW; ++v) {
        const int64_t base = (int64_t(head) * D + value0 + v) * D;
        if (state_f16) {
            const uint2 u = __ldg(reinterpret_cast<const uint2 *>(reinterpret_cast<const __half *>(state) + base) + lane);
            const __half2 * h2 = reinterpret_cast<const __half2 *>(&u);
            const float2 a = __half22float2(h2[0]), b = __half22float2(h2[1]);
            column[v][0] = a.x; column[v][1] = a.y; column[v][2] = b.x; column[v][3] = b.y;
        } else {
            const float4 s4 = __ldg(reinterpret_cast<const float4 *>(state + base) + lane);
            column[v][0] = s4.x; column[v][1] = s4.y; column[v][2] = s4.z; column[v][3] = s4.w;
        }
    }
    auto step_tok = [&](int t, bool write_out) {
        const float4 q4 = *reinterpret_cast<const float4 *>(&sm_q[t][lane * 4]);
        const float4 k4 = *reinterpret_cast<const float4 *>(&sm_k[t][lane * 4]);
        const float q[4] = {q4.x, q4.y, q4.z, q4.w}, k[4] = {k4.x, k4.y, k4.z, k4.w};
        float memory[VPW];
#pragma unroll
        for (int v = 0; v < VPW; ++v) {
            memory[v] = 0.f;
#pragma unroll
            for (int r = 0; r < 4; ++r) memory[v] += column[v][r] * k[r];
        }
        for (int d = 16; d; d >>= 1) {
#pragma unroll
            for (int v = 0; v < VPW; ++v) memory[v] += __shfl_xor_sync(0xffffffffu, memory[v], d);
        }
        const float decay = sm_decay[t], b = sm_beta[t];
        float result[VPW];
#pragma unroll
        for (int v = 0; v < VPW; ++v) {
            const float delta_v = (sm_v[t][warp * VPW + v] - decay * memory[v]) * b;
            result[v] = 0.f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                column[v][r] = decay * column[v][r] + k[r] * delta_v;
                result[v] += column[v][r] * q[r];
            }
        }
        for (int d = 16; d; d >>= 1) {
#pragma unroll
            for (int v = 0; v < VPW; ++v) result[v] += __shfl_xor_sync(0xffffffffu, result[v], d);
        }
        if (write_out && !lane) {
#pragma unroll
            for (int v = 0; v < VPW; ++v) out[(int64_t(t) * vh + head) * D + value0 + v] = result[v];
        }
    };
    if constexpr (TREE) {
        __shared__ float S0[4][VPW][4][32];
        step_tok(0, true);
#pragma unroll
        for (int v = 0; v < VPW; ++v)
#pragma unroll
            for (int r = 0; r < 4; ++r) S0[warp][v][r][lane] = column[v][r];
        int prev = 0;
        for (int nd = 1; nd < n; ++nd) {
            const int p = spar[nd];
            if (p != prev) {
#pragma unroll
                for (int v = 0; v < VPW; ++v)
#pragma unroll
                    for (int r = 0; r < 4; ++r) column[v][r] = S0[warp][v][r][lane];
                int path[MAXN], plen = 0;
                for (int a = p; a > 0; a = spar[a]) path[plen++] = a;
                for (int qi = plen - 1; qi >= 0; --qi) step_tok(path[qi], false);
            }
            step_tok(nd, true);
            prev = nd;
        }
    } else {
        for (int t = 0; t < n; ++t) step_tok(t, true);
#pragma unroll
        for (int v = 0; v < VPW; ++v) {
            const int64_t base = (int64_t(head) * D + value0 + v) * D;
            if (state_f16) {
                uint2 u;
                __half2 * h2 = reinterpret_cast<__half2 *>(&u);
                h2[0] = __floats2half2_rn(column[v][0], column[v][1]);
                h2[1] = __floats2half2_rn(column[v][2], column[v][3]);
                reinterpret_cast<uint2 *>(reinterpret_cast<__half *>(next_state) + base)[lane] = u;
            } else {
                reinterpret_cast<float4 *>(next_state + base)[lane] =
                    make_float4(column[v][0], column[v][1], column[v][2], column[v][3]);
            }
        }
    }
}

template <int MAXN, bool TREE = false>
__global__ void __launch_bounds__(128) fn_gdn_fused_decode_k(
    const float * __restrict__ qkv, const float * __restrict__ history, const float * __restrict__ conv_w,
    float * __restrict__ next_history, float * __restrict__ conv_out,
    const float * __restrict__ alpha, const float * __restrict__ beta,
    const float * __restrict__ neg_a, const float * __restrict__ bias,
    const float * __restrict__ state, float * __restrict__ next_state, float * __restrict__ out,
    int kh, int vh, int n, float eps, bool state_f16, bool grouped,
    const int * __restrict__ d_par = nullptr) {
    gdn_fused_body<MAXN, 4, TREE>(qkv, history, conv_w, next_history, conv_out, alpha, beta, neg_a, bias, state, next_state, out, kh, vh, n, eps, state_f16, grouped, d_par);
}

template <int MAXN, int VPW>
__global__ void __launch_bounds__(128) fn_gdn_fused_multi_k(
    const float * __restrict__ qkv, const float * __restrict__ conv_w,
    const float * __restrict__ alpha, const float * __restrict__ beta,
    const float * __restrict__ neg_a, const float * __restrict__ bias,
    const GdnFusedSeqs seqs, float * __restrict__ out, int kh, int vh, float eps, bool grouped) {
    const int q = int(blockIdx.z), off = seqs.off[q], channels = (2 * kh + vh) * 128;
    gdn_fused_body<MAXN, VPW>(
        qkv + int64_t(off) * channels, seqs.history[q], conv_w, seqs.next_history[q], seqs.conv_out[q],
        alpha + int64_t(off) * vh, beta + int64_t(off) * vh, neg_a, bias,
        seqs.state[q], seqs.next_state[q], out + int64_t(off) * vh * 128,
        kh, vh, seqs.n[q], eps, seqs.f16, grouped);
}

// The per-(token, key head) q/k normalisation and per-(token, head) gates are computed once instead of by every value
// warp; the recurrence then runs the same float operations in the same order as a per-warp kernel would.
// per (token, key head) block: the q / k normalisation, and the gates [t][head][decay, beta] of the key head's vh / kh value heads
__global__ void __launch_bounds__(128) fn_gdn_prep_gates4_k(const float * __restrict__ qkv, float * __restrict__ qk,
                                                             const float * __restrict__ alpha, const float * __restrict__ beta,
                                                             const float * __restrict__ neg_a, const float * __restrict__ bias,
                                                             float * __restrict__ gates, int kh, int vh, int dim, int n, float eps) {
    const int w = threadIdx.y, t = int(blockIdx.x) * 4 + w;
    if (t >= n) return;
    const int key_head = blockIdx.y, lane = threadIdx.x, channels = (2 * kh + vh) * dim;
    const int per = vh / kh;
    for (int hd = key_head * per + lane; hd < (key_head + 1) * per; hd += 32) {
        const int i = t * vh + hd;
        const float a = alpha[i] + bias[hd];
        const float softplus = fmaxf(a, 0.f) + log1pf(expf(-fabsf(a)));
        gates[2 * i] = expf(neg_a[hd] * softplus);
        gates[2 * i + 1] = 1.f / (1.f + expf(-beta[i]));
    }
    const float * row = qkv + int64_t(t) * channels;
    const float4 qv = *reinterpret_cast<const float4 *>(row + key_head * dim + lane * 4);
    const float4 kv = *reinterpret_cast<const float4 *>(row + kh * dim + key_head * dim + lane * 4);
    float qq = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
    float kk = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
    for (int delta = 16; delta; delta >>= 1) {
        qq += __shfl_xor_sync(0xffffffffu, qq, delta);
        kk += __shfl_xor_sync(0xffffffffu, kk, delta);
    }
    const float qscale = rsqrtf(fmaxf(qq, eps * eps)) / sqrtf(float(dim));
    const float kscale = rsqrtf(fmaxf(kk, eps * eps));
    *reinterpret_cast<float4 *>(qk + (int64_t(t) * 2 * kh + key_head) * dim + lane * 4) =
        make_float4(qv.x * qscale, qv.y * qscale, qv.z * qscale, qv.w * qscale);
    *reinterpret_cast<float4 *>(qk + (int64_t(t) * 2 * kh + kh + key_head) * dim + lane * 4) =
        make_float4(kv.x * kscale, kv.y * kscale, kv.z * kscale, kv.w * kscale);
}

__global__ void fn_gdn_prep_gates_k(const float * qkv, float * qk, const float * alpha, const float * beta, const float * neg_a,
                                    const float * bias, float * gates, int kh, int vh, int dim, float eps) {
    const int t = blockIdx.x, key_head = blockIdx.y, lane = threadIdx.x, channels = (2 * kh + vh) * dim, pieces = dim / 32;
    const int per = vh / kh;
    for (int hd = key_head * per + lane; hd < (key_head + 1) * per; hd += 32) {
        const int i = t * vh + hd, head = hd;
        const float a = alpha[i] + bias[head];
        const float softplus = fmaxf(a, 0.f) + log1pf(expf(-fabsf(a)));
        gates[2 * i] = expf(neg_a[head] * softplus);
        gates[2 * i + 1] = 1.f / (1.f + expf(-beta[i]));
    }
    const float * row = qkv + int64_t(t) * channels;
    if (dim == 128) {
        const float4 qv = *reinterpret_cast<const float4 *>(row + key_head * 128 + lane * 4);
        const float4 kv = *reinterpret_cast<const float4 *>(row + kh * 128 + key_head * 128 + lane * 4);
        float qq = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
        float kk = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
        for (int delta = 16; delta; delta >>= 1) {
            qq += __shfl_xor_sync(0xffffffffu, qq, delta);
            kk += __shfl_xor_sync(0xffffffffu, kk, delta);
        }
        const float qscale = rsqrtf(fmaxf(qq, eps * eps)) / sqrtf(float(dim));
        const float kscale = rsqrtf(fmaxf(kk, eps * eps));
        *reinterpret_cast<float4 *>(qk + (int64_t(t) * 2 * kh + key_head) * 128 + lane * 4) =
            make_float4(qv.x * qscale, qv.y * qscale, qv.z * qscale, qv.w * qscale);
        *reinterpret_cast<float4 *>(qk + (int64_t(t) * 2 * kh + kh + key_head) * 128 + lane * 4) =
            make_float4(kv.x * kscale, kv.y * kscale, kv.z * kscale, kv.w * kscale);
        return;
    }
    float q[8], k[8], qq = 0.f, kk = 0.f;
    for (int r = 0; r < pieces; ++r) {
        const int key = r * 32 + lane;
        q[r] = row[key_head * dim + key]; k[r] = row[kh * dim + key_head * dim + key];
        qq += q[r] * q[r]; kk += k[r] * k[r];
    }
    for (int delta = 16; delta; delta >>= 1) {
        qq += __shfl_xor_sync(0xffffffffu, qq, delta);
        kk += __shfl_xor_sync(0xffffffffu, kk, delta);
    }
    const float qscale = rsqrtf(fmaxf(qq, eps * eps)) / sqrtf(float(dim));
    const float kscale = rsqrtf(fmaxf(kk, eps * eps));
    float * qo = qk + (int64_t(t) * 2 * kh + key_head) * dim, * ko = qk + (int64_t(t) * 2 * kh + kh + key_head) * dim;
    for (int r = 0; r < pieces; ++r) { q[r] *= qscale; k[r] *= kscale; qo[r * 32 + lane] = q[r]; ko[r * 32 + lane] = k[r]; }
}
template <int VPW, int P = 0>  // value columns per warp: independent chains for latency hiding, same per-column op order; P > 0: dim = 32 P
__device__ __forceinline__ void gdn_main_body(const float * qkv, const float * qk, const float * gates, const float * state, float * next,
                                              float * out, int kh, int vh, int dim, int n, bool state_f16, bool grouped) {
    const int head = blockIdx.x, value0 = (blockIdx.y * 4 + threadIdx.y) * VPW, lane = threadIdx.x;
    const int key_head = gdn_key_head(head, kh, vh, grouped), channels = (2 * kh + vh) * dim;
    float column[VPW][8];
    const int pieces = P > 0 ? P : dim / 32;
    for (int v = 0; v < VPW; ++v) {
        const int64_t base = (int64_t(head) * dim + value0 + v) * dim;
        if constexpr (P == 4) {
            if (state_f16) {
                const uint2 u = __ldg(reinterpret_cast<const uint2 *>(reinterpret_cast<const __half *>(state) + base) + lane);
                const __half2 * h2 = reinterpret_cast<const __half2 *>(&u);
                const float2 a = __half22float2(h2[0]), b = __half22float2(h2[1]);
                column[v][0] = a.x; column[v][1] = a.y; column[v][2] = b.x; column[v][3] = b.y;
            } else {
                const float4 s4 = __ldg(reinterpret_cast<const float4 *>(state + base) + lane);
                column[v][0] = s4.x; column[v][1] = s4.y; column[v][2] = s4.z; column[v][3] = s4.w;
            }
        } else {
            for (int r = 0; r < pieces; ++r) column[v][r] = gdn_ld(state, base + r * 32 + lane, state_f16);
        }
    }
    for (int t = 0; t < n; ++t) {
        const float * qp = qk + (int64_t(t) * 2 * kh + key_head) * dim, * kp = qk + (int64_t(t) * 2 * kh + kh + key_head) * dim;
        float q[8], k[8], memory[VPW];
        if constexpr (P == 4) {
            const float4 q4 = __ldg(reinterpret_cast<const float4 *>(qp) + lane);
            const float4 k4 = __ldg(reinterpret_cast<const float4 *>(kp) + lane);
            q[0] = q4.x; q[1] = q4.y; q[2] = q4.z; q[3] = q4.w;
            k[0] = k4.x; k[1] = k4.y; k[2] = k4.z; k[3] = k4.w;
        } else {
            for (int r = 0; r < pieces; ++r) { q[r] = __ldg(&qp[r * 32 + lane]); k[r] = __ldg(&kp[r * 32 + lane]); }
        }
        for (int v = 0; v < VPW; ++v) { memory[v] = 0.f; for (int r = 0; r < pieces; ++r) memory[v] += column[v][r] * k[r]; }
        for (int delta = 16; delta; delta >>= 1) for (int v = 0; v < VPW; ++v) memory[v] += __shfl_xor_sync(0xffffffffu, memory[v], delta);
        const float decay = __ldg(&gates[2 * (t * vh + head)]), b = __ldg(&gates[2 * (t * vh + head) + 1]);
        float result[VPW];
        for (int v = 0; v < VPW; ++v) {
            const float delta_v = (__ldg(&qkv[int64_t(t) * channels + 2 * kh * dim + head * dim + value0 + v]) - decay * memory[v]) * b;
            result[v] = 0.f;
            for (int r = 0; r < pieces; ++r) { column[v][r] = decay * column[v][r] + k[r] * delta_v; result[v] += column[v][r] * q[r]; }
        }
        for (int delta = 16; delta; delta >>= 1) for (int v = 0; v < VPW; ++v) result[v] += __shfl_xor_sync(0xffffffffu, result[v], delta);
        if (!lane) for (int v = 0; v < VPW; ++v) out[(int64_t(t) * vh + head) * dim + value0 + v] = result[v];
    }
    for (int v = 0; v < VPW; ++v) {
        const int64_t base = (int64_t(head) * dim + value0 + v) * dim;
        if constexpr (P == 4) {
            if (state_f16) {
                uint2 u;
                __half2 * h2 = reinterpret_cast<__half2 *>(&u);
                h2[0] = __floats2half2_rn(column[v][0], column[v][1]);
                h2[1] = __floats2half2_rn(column[v][2], column[v][3]);
                reinterpret_cast<uint2 *>(reinterpret_cast<__half *>(next) + base)[lane] = u;
            } else {
                reinterpret_cast<float4 *>(next + base)[lane] =
                    make_float4(column[v][0], column[v][1], column[v][2], column[v][3]);
            }
        } else {
            for (int r = 0; r < pieces; ++r) gdn_st(next, base + r * 32 + lane, column[v][r], state_f16);
        }
    }
}
template <int VPW, int P = 0>
__global__ void fn_gdn_main_k(const float * qkv, const float * qk, const float * gates, const float * state, float * next,
                              float * out, int kh, int vh, int dim, int n, bool state_f16, bool grouped) {
    gdn_main_body<VPW, P>(qkv, qk, gates, state, next, out, kh, vh, dim, n, state_f16, grouped);
}
// several sequences in one launch (blockIdx.z = sequence): each runs fn_gdn_main_k's math on its own rows and state
template <int VPW, int P = 0>
__global__ void fn_gdn_main_multi_k(const float * qkv, const float * qk, const float * gates, const tqllm_cuda::GdnSeqs seqs,
                                    float * out, int kh, int vh, int dim, bool grouped) {
    const int q = blockIdx.z, off = seqs.off[q], channels = (2 * kh + vh) * dim;
    gdn_main_body<VPW, P>(qkv + int64_t(off) * channels, qk + int64_t(off) * 2 * kh * dim, gates + int64_t(off) * 2 * vh,
                       seqs.state[q], seqs.next[q], out + int64_t(off) * vh * dim, kh, vh, dim, seqs.n[q], seqs.f16, grouped);
}
// Key-head GDN prefill: the gated delta rule token by token over the whole sub-chunk, one block per (key head, 32 value columns) and
// its VPK value heads (they share q and k); the state slice in registers (thread (c, rg): rows rg*32..+31 of column c),
// q / k / v / gates staged 8 tokens at a time with cp.async, double-buffered. Design after Strata's gdn_rec_kh_kernel
// (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors); own code on our layouts: state [head][value][key],
// q and k from fn_gdn_prep_gates_k (q carries 1 / sqrt(dim)), gates [t][head][decay, beta] from it too.
namespace gdnkh {
constexpr int S = 128, CB = 32, RG = 4, RPG = S / RG, TB = 8;
// async copies through the shared helpers (plain loads below sm_80)
__device__ __forceinline__ void cp16(void * d, const void * g) { tqllm_dev::cp_async_cg16(d, g); }
__device__ __forceinline__ void cp4(void * d, const void * g) { tqllm_dev::cp_async_ca4(d, g); }
__device__ __forceinline__ void commit() { tqllm_dev::cp_async_commit(); }
__device__ __forceinline__ void wait_prev() { tqllm_dev::cp_async_wait<1>(); }
}  // namespace gdnkh
template <int VPK>
__global__ void __launch_bounds__(gdnkh::CB * gdnkh::RG) fn_gdn_kh_k(const float * __restrict__ qkv, const float * __restrict__ qk,
                                                                   const float * __restrict__ gates, const float * __restrict__ state,
                                                                   float * __restrict__ next, float * __restrict__ out, int kh, int vh, int n, bool state_f16, bool grouped) {
    using namespace gdnkh;
    constexpr int NT = CB * RG, QP = S / 4, VP = CB / 4;
    __shared__ __align__(16) float sq[2][TB][S];
    __shared__ __align__(16) float sk[2][TB][S];
    __shared__ __align__(16) float sv[2][TB][VPK][CB];
    __shared__ float sg[2][TB][VPK], sb[2][TB][VPK], rkv[VPK][RG][CB], ro[VPK][RG][CB];
    const int ncb = S / CB, blk = blockIdx.x / ncb, qh = VPK == 1 ? gdn_key_head(blk, kh, vh, grouped) : blk, cb = blockIdx.x % ncb;
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * CB + c, col = cb * CB + c;
    const int64_t channels = int64_t(2 * kh + vh) * S;
    auto hd_idx = [&](int j) -> int { return VPK == 1 ? blk : (grouped ? qh * (vh / kh) + j : qh + j * kh); };
    float st[VPK][RPG];
#pragma unroll
    for (int j = 0; j < VPK; ++j) {
        const int64_t base = (int64_t(hd_idx(j)) * S + col) * S + rg * RPG;
        if (state_f16) {
            const uint2 * src = reinterpret_cast<const uint2 *>(reinterpret_cast<const __half *>(state) + base);
#pragma unroll
            for (int r = 0; r < RPG / 4; ++r) {
                const uint2 raw = src[r];
                const __half2 * h2 = reinterpret_cast<const __half2 *>(&raw);
                const float2 a = __half22float2(h2[0]), b = __half22float2(h2[1]);
                st[j][4 * r] = a.x; st[j][4 * r + 1] = a.y; st[j][4 * r + 2] = b.x; st[j][4 * r + 3] = b.y;
            }
        } else {
            const float4 * src = reinterpret_cast<const float4 *>(state + base);
#pragma unroll
            for (int r = 0; r < RPG / 4; ++r) { const float4 v = src[r]; st[j][4 * r] = v.x; st[j][4 * r + 1] = v.y; st[j][4 * r + 2] = v.z; st[j][4 * r + 3] = v.w; }
        }
    }
    const int nblk = (n + TB - 1) / TB;
    auto stage = [&](int k) {
        const int bb = k & 1, t0 = k * TB;
        for (int p = tid; p < TB * 2 * QP; p += NT) {
            const int i = p / (2 * QP), w = p % (2 * QP), isk = w / QP, jj = (w % QP) * 4;
            if (t0 + i < n) cp16(isk ? &sk[bb][i][jj] : &sq[bb][i][jj], qk + (int64_t(t0 + i) * 2 * kh + (isk ? kh : 0) + qh) * S + jj);
        }
        for (int p = tid; p < TB * VPK * VP; p += NT) {
            const int i = p / (VPK * VP), w = p % (VPK * VP), j = w / VP, jj = (w % VP) * 4;
            if (t0 + i < n) cp16(&sv[bb][i][j][jj], qkv + int64_t(t0 + i) * channels + int64_t(2 * kh) * S + int64_t(hd_idx(j)) * S + cb * CB + jj);
        }
        for (int p = tid; p < 2 * TB * VPK; p += NT) {
            const int isb = p / (TB * VPK), w = p % (TB * VPK), i = w / VPK, j = w % VPK;
            if (t0 + i < n) cp4(isb ? &sb[bb][i][j] : &sg[bb][i][j], gates + 2 * (int64_t(t0 + i) * vh + hd_idx(j)) + isb);
        }
    };
    if (nblk > 0) stage(0);
    commit();
    for (int k = 0; k < nblk; ++k) {
        if (k + 1 < nblk) stage(k + 1);  // buffer (k + 1) & 1 was last read in block k - 1, before its last __syncthreads
        commit();
        wait_prev();
        __syncthreads();
        const int bb = k & 1, cnt = min(TB, n - k * TB);
        for (int i = 0; i < cnt; ++i) {
            const int64_t t = int64_t(k) * TB + i;
            float kc[RPG];
#pragma unroll
            for (int r = 0; r < RPG; ++r) kc[r] = sk[bb][i][rg * RPG + r];
            float kv[VPK], o[VPK], delta[VPK];
#pragma unroll
            for (int j = 0; j < VPK; ++j) { kv[j] = 0.f; o[j] = 0.f; }
#pragma unroll
            for (int r = 0; r < RPG; ++r)
#pragma unroll
                for (int j = 0; j < VPK; ++j) kv[j] = fmaf(st[j][r], kc[r], kv[j]);
#pragma unroll
            for (int j = 0; j < VPK; ++j) rkv[j][rg][c] = kv[j];
            __syncthreads();
#pragma unroll
            for (int j = 0; j < VPK; ++j) {
                float mem = 0.f;
#pragma unroll
                for (int q = 0; q < RG; ++q) mem += rkv[j][q][c];
                delta[j] = (sv[bb][i][j][c] - sg[bb][i][j] * mem) * sb[bb][i][j];
            }
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                const float qr = sq[bb][i][rg * RPG + r];
#pragma unroll
                for (int j = 0; j < VPK; ++j) { st[j][r] = fmaf(sg[bb][i][j], st[j][r], kc[r] * delta[j]); o[j] = fmaf(st[j][r], qr, o[j]); }
            }
#pragma unroll
            for (int j = 0; j < VPK; ++j) ro[j][rg][c] = o[j];
            __syncthreads();
            if (rg < VPK) {
                float ov = 0.f;
#pragma unroll
                for (int q = 0; q < RG; ++q) ov += ro[rg][q][c];
                out[(t * vh + hd_idx(rg)) * S + col] = ov;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < VPK; ++j) {
        const int64_t base = (int64_t(hd_idx(j)) * S + col) * S + rg * RPG;
        if (state_f16) {
            uint2 * dst = reinterpret_cast<uint2 *>(reinterpret_cast<__half *>(next) + base);
#pragma unroll
            for (int r = 0; r < RPG / 4; ++r) {
                const __half2 h0 = __floats2half2_rn(st[j][4 * r], st[j][4 * r + 1]);
                const __half2 h1 = __floats2half2_rn(st[j][4 * r + 2], st[j][4 * r + 3]);
                uint2 u;
                const uint32_t * p0 = reinterpret_cast<const uint32_t *>(&h0);
                const uint32_t * p1 = reinterpret_cast<const uint32_t *>(&h1);
                u.x = *p0; u.y = *p1; dst[r] = u;
            }
        } else {
            float4 * dst = reinterpret_cast<float4 *>(next + base);
#pragma unroll
            for (int r = 0; r < RPG / 4; ++r) dst[r] = make_float4(st[j][4 * r], st[j][4 * r + 1], st[j][4 * r + 2], st[j][4 * r + 3]);
        }
    }
}
// Chunked gated delta rule for long prefills (the chunkwise / WY form of flash-linear-attention, MIT; own code).
// S_t = a_t S_{t-1} + e_t k_t^T, e_t = b_t (v_t - a_t S_{t-1} k_t). With g_t = prod a within a chunk, (I + A) E = R where
// A_tj = b_t (g_t / g_j) k_t.k_j (j < t) and R = b V - b g (K S0^T); then O = g (Q S0^T) + M E with M_tj = (g_t / g_j) q_t.k_j
// (j <= t) and S_C = g_C S0 + sum_j (g_C / g_j) e_j k_j^T. Only the C-token chunks are sequential. Block = one value head x
// VS value columns (columns are independent), state slice in shared memory.
// K K^T and Q K^T of every C-token chunk and key head, all chunks at once: [kh][chunks][2][C][C] (lower triangle used)
template <int C>
__global__ void __launch_bounds__(256) fn_gdn_chunk_gram_k(const float * qk, float * gram, int kh, int dim, int n) {
    extern __shared__ float sm[];
    const int P = dim + 1, key_head = blockIdx.x, chunk = blockIdx.y, t0 = chunk * C, cn = min(C, n - t0), tid = threadIdx.x;
    float * K = sm; float * Q = K + C * P;
    for (int i = tid; i < C * dim; i += blockDim.x) {
        const int t = i / dim, d = i % dim;
        K[t * P + d] = t < cn ? qk[(int64_t(t0 + t) * 2 * kh + kh + key_head) * dim + d] : 0.f;
        Q[t * P + d] = t < cn ? qk[(int64_t(t0 + t) * 2 * kh + key_head) * dim + d] : 0.f;
    }
    __syncthreads();
    float * g = gram + (int64_t(key_head) * gridDim.y + chunk) * 2 * C * C;
    for (int i = tid; i < C * C; i += blockDim.x) {
        const int t = i / C, j = i % C;
        float kk = 0.f, qq = 0.f;
        if (j <= t) for (int d = 0; d < dim; ++d) { kk += K[t * P + d] * K[j * P + d]; qq += Q[t * P + d] * K[j * P + d]; }
        g[i] = kk; g[C * C + i] = qq;
    }
}
template <int C, int VS>
__global__ void __launch_bounds__(256) fn_gdn_chunk_k(const float * qkv, const float * qk, const float * gates, const float * gram,
                                                      const float * state, float * next, float * out, int kh, int vh, int dim, int n, bool state_f16, bool grouped) {
    extern __shared__ float sm[];
    const int P = dim + 1;               // padded row stride: rows of a warp's accesses land in different banks
    float * S = sm;                      // [VS][P]
    float * K = S + VS * P;              // [C][P]
    float * Q = K + C * P;               // [C][P]
    float * A = Q + C * P;               // [C][C]
    float * M = A + C * C;               // [C][C]
    float * E = M + C * C;               // [C][VS] (R, then E)
    float * lg = E + C * VS;             // [C] log of the running decay
    float * bt = lg + C;                 // [C]
    float * eg = bt + C;                 // [C] g_t
    float * rg = eg + C;                 // [C] g_C / g_t
    const int head = blockIdx.x, v0 = blockIdx.y * VS, tid = threadIdx.x;
    const int key_head = gdn_key_head(head, kh, vh, grouped);
    const int channels = (2 * kh + vh) * dim;
    for (int i = tid; i < VS * dim; i += blockDim.x) S[(i / dim) * P + i % dim] = gdn_ld(state, (int64_t(head) * dim + v0 + i / dim) * dim + i % dim, state_f16);
    for (int t0 = 0; t0 < n; t0 += C) {
        const int cn = min(C, n - t0);
        __syncthreads();
        for (int i = tid; i < C * dim; i += blockDim.x) {
            const int t = i / dim, d = i % dim;
            K[t * P + d] = t < cn ? qk[(int64_t(t0 + t) * 2 * kh + kh + key_head) * dim + d] : 0.f;
            Q[t * P + d] = t < cn ? qk[(int64_t(t0 + t) * 2 * kh + key_head) * dim + d] : 0.f;
        }
        if (tid == 0) {
            float acc = 0.f;
            for (int t = 0; t < C; ++t) {
                if (t < cn) { acc += logf(fmaxf(gates[2 * (int64_t(t0 + t) * vh + head)], 1e-30f)); bt[t] = gates[2 * (int64_t(t0 + t) * vh + head) + 1]; }
                else bt[t] = 0.f;
                lg[t] = acc;
            }
            for (int t = 0; t < C; ++t) { eg[t] = expf(lg[t]); rg[t] = t < cn ? expf(lg[cn - 1] - lg[t]) : 0.f; }
        }
        __syncthreads();
        const float * g = gram + (int64_t(key_head) * ((n + C - 1) / C) + t0 / C) * 2 * C * C;
        for (int i = tid; i < C * C; i += blockDim.x) {  // A (strict lower) and M (lower incl. diagonal) from the shared grams
            const int t = i / C, j = i % C;
            float a = 0.f, m = 0.f;
            if (j <= t && t < cn) {
                const float ratio = expf(lg[t] - lg[j]);
                if (j < t) a = bt[t] * ratio * g[i];
                m = ratio * g[C * C + i];
            }
            A[i] = a; M[i] = m;
        }
        for (int i = tid; i < C * VS; i += blockDim.x) {  // R = b v - b g (K S0^T)
            const int t = i / VS, v = i % VS;
            float r = 0.f;
            if (t < cn) {
                float ks = 0.f;
                for (int d = 0; d < dim; ++d) ks += K[t * P + d] * S[v * P + d];
                const float val = qkv[int64_t(t0 + t) * channels + 2 * kh * dim + head * dim + v0 + v];
                r = bt[t] * (val - eg[t] * ks);
            }
            E[i] = r;
        }
        __syncthreads();
        if (tid < VS)  // forward substitution, one value column per thread
            for (int t = 1; t < cn; ++t) {
                float e = E[t * VS + tid];
                for (int j = 0; j < t; ++j) e -= A[t * C + j] * E[j * VS + tid];
                E[t * VS + tid] = e;
            }
        __syncthreads();
        for (int i = tid; i < C * VS; i += blockDim.x) {  // O = g (Q S0^T) + M E
            const int t = i / VS, v = i % VS;
            if (t >= cn) continue;
            float o = 0.f;
            for (int d = 0; d < dim; ++d) o += Q[t * P + d] * S[v * P + d];
            o *= eg[t];
            for (int j = 0; j <= t; ++j) o += M[t * C + j] * E[j * VS + v];
            out[(int64_t(t0 + t) * vh + head) * dim + v0 + v] = o;
        }
        __syncthreads();
        const float gc = eg[cn - 1];
        for (int i = tid; i < VS * dim; i += blockDim.x) {  // S = g_C S0 + sum_j (g_C / g_j) e_j k_j^T
            const int v = i / dim, d = i % dim;
            float acc = gc * S[v * P + d];
            for (int j = 0; j < cn; ++j) acc += rg[j] * E[j * VS + v] * K[j * P + d];
            S[v * P + d] = acc;
        }
    }
    __syncthreads();
    for (int i = tid; i < VS * dim; i += blockDim.x) gdn_st(next, (int64_t(head) * dim + v0 + i / dim) * dim + i % dim, S[(i / dim) * P + i % dim], state_f16);
}
// WY form of the same chunked rule, split so that only state-dependent work stays sequential. Every chunk, in parallel:
// T = (I + A)^-1 (unit lower triangular), U = T (b V), W = T (b g K), M as above; then E = U - W S0^T. Layouts per
// value head and chunk: U, W [C][dim], M [C][C], lg [C] (running log decay inside the chunk).
template <int C>
__global__ void __launch_bounds__(256) fn_gdn_wy_k(const float * qkv, const float * qk, const float * gates, float * U, float * W,
                                                   float * Mg, float * lgo, int kh, int vh, int dim, int n, bool grouped) {
    extern __shared__ float sm[];
    const int P = dim + 1, head = blockIdx.x, chunk = blockIdx.y, t0 = chunk * C, cn = min(C, n - t0), tid = threadIdx.x;
    const int key_head = gdn_key_head(head, kh, vh, grouped), channels = (2 * kh + vh) * dim;
    float * K = sm; float * Q = K + C * P; float * V = Q + C * P;
    float * A = V + C * P; float * T = A + C * (C + 1);
    float * lg = T + C * (C + 1); float * bt = lg + C; float * eg = bt + C;
    for (int i = tid; i < C * dim; i += blockDim.x) {
        const int t = i / dim, d = i % dim; const bool in = t < cn; const int64_t tt = int64_t(t0 + t);
        K[t * P + d] = in ? qk[(tt * 2 * kh + kh + key_head) * dim + d] : 0.f;
        Q[t * P + d] = in ? qk[(tt * 2 * kh + key_head) * dim + d] : 0.f;
        V[t * P + d] = in ? qkv[tt * channels + 2 * kh * dim + head * dim + d] : 0.f;
    }
    if (tid < 32) {  // C == 32: one lane per token, inclusive scan of the log decay
        const bool in = tid < cn;
        float x = in ? logf(fmaxf(gates[2 * ((int64_t(t0) + tid) * vh + head)], 1e-30f)) : 0.f;
        for (int o = 1; o < 32; o <<= 1) { const float y = __shfl_up_sync(0xffffffffu, x, o); if (tid >= o) x += y; }
        lg[tid] = x; eg[tid] = expf(x); bt[tid] = in ? gates[2 * ((int64_t(t0) + tid) * vh + head) + 1] : 0.f;
    }
    __syncthreads();
    float * Mo = Mg + (int64_t(head) * gridDim.y + chunk) * C * C;
    for (int i = tid; i < C * C; i += blockDim.x) {
        const int t = i / C, j = i % C;
        float a = 0.f, m = 0.f;
        if (j <= t && t < cn) {
            float kk = 0.f, qq = 0.f;
            for (int d = 0; d < dim; ++d) { const float kj = K[j * P + d]; kk += K[t * P + d] * kj; qq += Q[t * P + d] * kj; }
            const float ratio = expf(lg[t] - lg[j]);
            if (j < t) a = bt[t] * ratio * kk;
            m = ratio * qq;
        }
        A[t * (C + 1) + j] = a; Mo[i] = m;
    }
    __syncthreads();
    if (tid < C) {  // column tid of (I + A)^-1 by forward substitution; columns are independent
        const int c = tid;
        for (int t = 0; t < C; ++t) T[t * (C + 1) + c] = t == c ? 1.f : 0.f;
        for (int t = c + 1; t < C; ++t) {
            float acc = 0.f;
            for (int j = c; j < t; ++j) acc += A[t * (C + 1) + j] * T[j * (C + 1) + c];
            T[t * (C + 1) + c] = -acc;
        }
    }
    __syncthreads();
    float * Uo = U + (int64_t(head) * gridDim.y + chunk) * C * dim, * Wo = W + (int64_t(head) * gridDim.y + chunk) * C * dim;
    for (int i = tid; i < C * dim; i += blockDim.x) {
        const int t = i / dim, d = i % dim;
        float u = 0.f, w = 0.f;
        for (int j = 0; j <= t; ++j) { const float tb = T[t * (C + 1) + j] * bt[j]; u += tb * V[j * P + d]; w += tb * eg[j] * K[j * P + d]; }
        Uo[i] = u; Wo[i] = w;
    }
    if (tid < C) lgo[(int64_t(head) * gridDim.y + chunk) * C + tid] = lg[tid];
}
// The sequential part: per C-token chunk E = U - W S^T, O = g (Q S^T) + M E, S = g_C S + sum_j (g_C / g_j) e_j k_j^T.
// Block = one value head x VS value columns; a thread owns output rows t = tid / 8 and columns v = tid % 8 + 8 k.
template <int C, int VS>
__global__ void __launch_bounds__(256) fn_gdn_seq_k(const float * qk, const float * U, const float * W, const float * Mg,
                                                    const float * lgi, const float * state, float * next, float * out,
                                                    int kh, int vh, int dim, int n, int chunks, bool state_f16, bool grouped) {
    extern __shared__ float sm[];
    const int P = dim + 1, head = blockIdx.x, v0 = blockIdx.y * VS, tid = threadIdx.x;
    const int key_head = gdn_key_head(head, kh, vh, grouped);
    float * S = sm; float * Wc = S + VS * P; float * Qc = Wc + C * P; float * Kc = Qc + C * P;
    float * E = Kc + C * P; float * M = E + C * (VS + 1); float * eg = M + C * C; float * rg = eg + C;
    for (int i = tid; i < VS * dim; i += blockDim.x) S[(i / dim) * P + i % dim] = gdn_ld(state, (int64_t(head) * dim + v0 + i / dim) * dim + i % dim, state_f16);
    constexpr int CPT = VS / 8;  // value columns per thread in the E / O phase
    const int et = tid / 8, ev = tid % 8;
    for (int c = 0; c < chunks; ++c) {
        const int t0 = c * C, cn = min(C, n - t0);
        __syncthreads();
        const float * Ug = U + (int64_t(head) * chunks + c) * C * dim, * Wg = W + (int64_t(head) * chunks + c) * C * dim;
        for (int i = tid; i < C * dim; i += blockDim.x) {
            const int t = i / dim, d = i % dim; const bool in = t < cn; const int64_t tt = int64_t(t0 + t);
            Wc[t * P + d] = Wg[i];
            Qc[t * P + d] = in ? qk[(tt * 2 * kh + key_head) * dim + d] : 0.f;
            Kc[t * P + d] = in ? qk[(tt * 2 * kh + kh + key_head) * dim + d] : 0.f;
        }
        for (int i = tid; i < C * VS; i += blockDim.x) E[(i / VS) * (VS + 1) + i % VS] = Ug[(i / VS) * dim + v0 + i % VS];
        for (int i = tid; i < C * C; i += blockDim.x) M[i] = Mg[(int64_t(head) * chunks + c) * C * C + i];
        if (tid < C) {
            const float * l = lgi + (int64_t(head) * chunks + c) * C;
            eg[tid] = expf(l[tid]); rg[tid] = tid < cn ? expf(l[cn - 1] - l[tid]) : 0.f;
        }
        __syncthreads();
        float ws[CPT], qs[CPT];
        for (int k = 0; k < CPT; ++k) { ws[k] = 0.f; qs[k] = 0.f; }
        for (int d = 0; d < dim; ++d) {
            const float w = Wc[et * P + d], q = Qc[et * P + d];
            for (int k = 0; k < CPT; ++k) { const float sv = S[(ev + 8 * k) * P + d]; ws[k] += w * sv; qs[k] += q * sv; }
        }
        for (int k = 0; k < CPT; ++k) E[et * (VS + 1) + ev + 8 * k] -= ws[k];
        __syncthreads();
        if (et < cn)
            for (int k = 0; k < CPT; ++k) {
                const int v = ev + 8 * k;
                float o = eg[et] * qs[k];
                for (int j = 0; j <= et; ++j) o += M[et * C + j] * E[j * (VS + 1) + v];
                out[(int64_t(t0 + et) * vh + head) * dim + v0 + v] = o;
            }
        __syncthreads();
        const float gc = expf(lgi[(int64_t(head) * chunks + c) * C + cn - 1]);
        const int sv_ = tid / 8, sd0 = tid % 8;  // S update: thread owns value row sv_ (VS == 32) and key columns sd0 + 8 k
        for (int k = sd0; k < dim; k += 8) {
            float acc = gc * S[sv_ * P + k];
            for (int j = 0; j < cn; ++j) acc += rg[j] * E[j * (VS + 1) + sv_] * Kc[j * P + k];
            S[sv_ * P + k] = acc;
        }
    }
    __syncthreads();
    for (int i = tid; i < VS * dim; i += blockDim.x) gdn_st(next, (int64_t(head) * dim + v0 + i / dim) * dim + i % dim, S[(i / dim) * P + i % dim], state_f16);
}
}  // namespace

void fn_gdn_fused(const float * qkv, const float * history, const float * conv_w, float * next_history, float * conv_out,
                  const float * alpha, const float * beta, const float * neg_a, const float * bias,
                  const float * state, float * next_state, float * out,
                  int kh, int vh, int dim, int n, float eps, cudaStream_t s, bool state_f16, bool grouped,
                  const int * d_par) {
    if (kh <= 0 || vh <= 0 || vh % kh || dim != 128 || n <= 0 || n > 16 || vh > 65535 ||
        !std::isfinite(eps) || eps <= 0.f || !qkv || !history || !conv_w ||
        !alpha || !beta || !neg_a || !bias || !state || !out ||
        (!d_par && (!next_history || !next_state || next_history == history || next_state == state)))
        throw std::invalid_argument("fn_gdn_fused: invalid shape, pointer, or buffer alias");
    const dim3 grid(unsigned(vh), unsigned(dim / 16));
    const dim3 block(32, 4);
    if (d_par) {
        if (n <= 8)
            fn_gdn_fused_decode_k<8, true><<<grid, block, 0, s>>>(
                qkv, history, conv_w, next_history, conv_out, alpha, beta, neg_a, bias, state, next_state, out, kh, vh, n, eps, state_f16, grouped, d_par);
        else
            fn_gdn_fused_decode_k<16, true><<<grid, block, 0, s>>>(
                qkv, history, conv_w, next_history, conv_out, alpha, beta, neg_a, bias, state, next_state, out, kh, vh, n, eps, state_f16, grouped, d_par);
    } else if (n <= 8) {
        fn_gdn_fused_decode_k<8, false><<<grid, block, 0, s>>>(
            qkv, history, conv_w, next_history, conv_out, alpha, beta, neg_a, bias, state, next_state, out, kh, vh, n, eps, state_f16, grouped);
    } else {
        fn_gdn_fused_decode_k<16, false><<<grid, block, 0, s>>>(
            qkv, history, conv_w, next_history, conv_out, alpha, beta, neg_a, bias, state, next_state, out, kh, vh, n, eps, state_f16, grouped);
    }
    const cudaError_t err = cudaPeekAtLastError();
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

void fn_gdn_fused_multi(const float * qkv, const float * conv_w, const float * alpha, const float * beta, const float * neg_a,
                        const float * bias, const GdnFusedSeqs & seqs, float * out,
                        int kh, int vh, int dim, float eps, cudaStream_t s, bool grouped) {
    int nmax = 0;
    for (int q = 0; q < seqs.count; ++q) {
        if (seqs.n[q] <= 0 || seqs.n[q] > 16 || !seqs.history[q] || !seqs.next_history[q] ||
            seqs.next_history[q] == seqs.history[q] || !seqs.state[q] || !seqs.next_state[q] ||
            seqs.next_state[q] == seqs.state[q])
            throw std::invalid_argument("fn_gdn_fused_multi: invalid sequence descriptor");
        nmax = std::max(nmax, seqs.n[q]);
    }
    if (seqs.count <= 0 || seqs.count > GdnFusedSeqs::kMax || kh <= 0 || vh <= 0 || vh % kh || dim != 128 ||
        vh > 65535 || !std::isfinite(eps) || eps <= 0.f || !qkv || !conv_w || !alpha || !beta || !neg_a || !bias || !out)
        throw std::invalid_argument("fn_gdn_fused_multi: invalid shape or pointer");
    const dim3 block(32, 4);
    const unsigned z = unsigned(seqs.count);
    const int vpw = (seqs.count >= 4) ? 8 : 4;
    if (vpw == 8) {
        const dim3 grid(unsigned(vh), unsigned(dim / 32), z);
        if (nmax <= 8)
            fn_gdn_fused_multi_k<8, 8><<<grid, block, 0, s>>>(qkv, conv_w, alpha, beta, neg_a, bias, seqs, out, kh, vh, eps, grouped);
        else
            fn_gdn_fused_multi_k<16, 8><<<grid, block, 0, s>>>(qkv, conv_w, alpha, beta, neg_a, bias, seqs, out, kh, vh, eps, grouped);
    } else {
        const dim3 grid(unsigned(vh), unsigned(dim / 16), z);
        if (nmax <= 8)
            fn_gdn_fused_multi_k<8, 4><<<grid, block, 0, s>>>(qkv, conv_w, alpha, beta, neg_a, bias, seqs, out, kh, vh, eps, grouped);
        else
            fn_gdn_fused_multi_k<16, 4><<<grid, block, 0, s>>>(qkv, conv_w, alpha, beta, neg_a, bias, seqs, out, kh, vh, eps, grouped);
    }
    const cudaError_t err = cudaPeekAtLastError();
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

static int g_gdn_chunk_min = -1;
static int g_gdn_kh = 1;
static int g_gdn_vpw = 0;  // per-token kernel's value columns per warp (fn_gdn_set_vpw, tests); 0: by device  // key-head prefill kernel (fn_gdn_set_kh(0): the per-token kernel, tests)
void fn_gdn_set_chunk_min(int n) { g_gdn_chunk_min = n; }
// Prefill workspaces grow with chunk size and are released after a prompt; decode/verify graphs keep
// a small persistent scratch buffer (and pin any large captured buffer) so graph replays never dangle.
static constexpr size_t kGdnDecodeFloats = size_t(3) << 19;  // 6 MB (~378 Flash-Next rows)
struct GdnBuf {
    float * p = nullptr;
    size_t cap = 0;
    bool captured = false;
};
static struct {
    GdnBuf work, gram, wbuf;
    float * decode_work = nullptr;
    size_t decode_cap = 0;
    std::vector<float *> pinned;
} g_gdn_ws;
static std::mutex g_gdn_ws_mu;
static bool gdn_is_capturing(cudaStream_t s) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(s, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone;
}
static bool gdn_alloc_persistent(float *& p, size_t need, bool capturing) {
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    if (capturing) cudaThreadExchangeStreamCaptureMode(&mode);
    const bool ok = cudaMalloc(&p, need * sizeof(float)) == cudaSuccess;
    if (capturing) cudaThreadExchangeStreamCaptureMode(&mode);
    if (!ok) { cudaGetLastError(); p = nullptr; }
    return ok;
}
static float * gdn_ws_acquire(GdnBuf & b, size_t need, cudaStream_t s) {
    const std::lock_guard<std::mutex> lock(g_gdn_ws_mu);
    const bool capturing = gdn_is_capturing(s);
    if (need > b.cap) {
        if (b.p) {
            if (capturing || b.captured) g_gdn_ws.pinned.push_back(b.p);
            else cudaFree(b.p);
        }
        b.p = nullptr; b.cap = 0; b.captured = false;
        if (!gdn_alloc_persistent(b.p, need, capturing)) return nullptr;
        b.cap = need;
    }
    if (capturing) b.captured = true;
    return b.p;
}
static float * gdn_work_acquire(size_t need, cudaStream_t s) {
    if (need <= kGdnDecodeFloats) {
        const std::lock_guard<std::mutex> lock(g_gdn_ws_mu);
        if (!g_gdn_ws.decode_work) {
            if (gdn_alloc_persistent(g_gdn_ws.decode_work, kGdnDecodeFloats, gdn_is_capturing(s)))
                g_gdn_ws.decode_cap = kGdnDecodeFloats;
        }
        if (g_gdn_ws.decode_work && need <= g_gdn_ws.decode_cap) return g_gdn_ws.decode_work;
    }
    return gdn_ws_acquire(g_gdn_ws.work, need, s);
}
size_t fn_gdn_workspace_bytes() {
    const std::lock_guard<std::mutex> lock(g_gdn_ws_mu);
    return (g_gdn_ws.decode_cap + g_gdn_ws.work.cap + g_gdn_ws.gram.cap + g_gdn_ws.wbuf.cap) * sizeof(float);
}
void fn_gdn_release_workspaces() {
    cudaDeviceSynchronize();
    const std::lock_guard<std::mutex> lock(g_gdn_ws_mu);
    for (GdnBuf * b : {&g_gdn_ws.work, &g_gdn_ws.gram, &g_gdn_ws.wbuf}) {
        if (!b->p) continue;
        if (b->captured) g_gdn_ws.pinned.push_back(b->p);
        else cudaFree(b->p);
        b->p = nullptr; b->cap = 0; b->captured = false;
    }
}
void fn_gdn(const float * qkv, const float * alpha, const float * beta, const float * neg_a,
            const float * bias, const float * state, float * next, float * out,
            int kh, int vh, int dim, int n, float eps, cudaStream_t s, bool state_f16, bool grouped) {
    if (kh <= 0 || vh <= 0 || vh % kh || dim < 32 || dim > 256 || dim % 32 || n <= 0 ||
        vh > 65535 || (int64_t(2) * kh + vh) * dim * n > std::numeric_limits<int>::max() ||
        int64_t(vh) * dim * dim > std::numeric_limits<int>::max() || !std::isfinite(eps) || eps <= 0.f ||
        !qkv || !alpha || !beta || !neg_a || !bias || !state || !next || !out ||
        next == qkv || next == alpha || next == beta || next == neg_a || next == bias || next == out ||
        out == qkv || out == alpha || out == beta || out == neg_a || out == bias || out == state)
        throw std::invalid_argument("Flash-Next GDN: invalid shape, pointer, epsilon or buffer alias");
    {
        const size_t need = size_t(n) * 2 * kh * dim + size_t(n) * vh * 2;
        float * work = gdn_work_acquire(need, s);
        if (!work) throw std::runtime_error("Flash-Next GDN: workspace allocation failed");
        float * qk = work, * gates = work + size_t(n) * 2 * kh * dim;
        static const bool sm80 = [] { int dev = 0, ma = 0; cudaGetDevice(&dev); return cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && ma >= 8; }();
        if (sm80 && dim == 128 && n >= 16)
            fn_gdn_prep_gates4_k<<<dim3(unsigned((n + 3) / 4), unsigned(kh)), dim3(32, 4), 0, s>>>(qkv, qk, alpha, beta, neg_a, bias, gates, kh, vh, dim, n, eps);
        else
            fn_gdn_prep_gates_k<<<dim3(n, kh), 32, 0, s>>>(qkv, qk, alpha, beta, neg_a, bias, gates, kh, vh, dim, eps);
        // the key-head kernel (fn_gdn_kh_k) for prefills of 64+ tokens at the Flash-Next shape (dim 128,
        // 2 or 3 value heads per key head: one launch walks the sub-chunk with the state in registers
        if (g_gdn_kh > 0 && n >= 64 && dim == 128 && (vh == 2 * kh || vh == 3 * kh)) {
            fn_gdn_kh_k<1><<<unsigned(vh * (128 / gdnkh::CB)), dim3(gdnkh::CB, gdnkh::RG), 0, s>>>(qkv, qk, gates, state, next, out, kh, vh, n, state_f16, grouped);
            return;
        }
        // from 64 tokens (tests may set another value; 0 = off) prefills use the chunked kernel (C 32, 32 value columns)
        if (g_gdn_chunk_min < 0) g_gdn_chunk_min = 64;  // WY chunked path beats the per-token kernel from 64 tokens
        const int chunk_min = g_gdn_chunk_min;
        if (chunk_min > 0 && n >= chunk_min && dim <= 128 && dim % 32 == 0) {
            constexpr int C = 32, VS = 32;
            const size_t smem = (size_t(VS) * (dim + 1) + 2 * size_t(C) * (dim + 1) + 2 * C * C + size_t(C) * VS + 4 * C) * sizeof(float);
            static tqllm_dev::PerDevice opt_in;
            opt_in.raise(smem, [&] { tqllm_dev::set_dyn_smem(fn_gdn_chunk_k<C, VS>, int(smem), "fn_gdn_chunk_k<C, VS>"); });
            const int chunks = (n + C - 1) / C;
            const size_t gneed = size_t(kh) * chunks * 2 * C * C;
            float * gram = gdn_ws_acquire(g_gdn_ws.gram, gneed, s);
            if (!gram) throw std::runtime_error("GDN chunk: gram allocation failed");
            constexpr bool wy = true;  // the WY form (739a8fb: 4K prefill 894.5 -> 958.6 tok/s, identical tokens)
            if (wy) {  // parallel per-chunk WY terms, then the sequential state pass
                const size_t per = size_t(vh) * chunks;
                const size_t wneed = per * C * dim * 2 + per * C * C + per * C;
                float * wbuf = gdn_ws_acquire(g_gdn_ws.wbuf, wneed, s);
                if (!wbuf) throw std::runtime_error("GDN WY: allocation failed");
                float * U = wbuf, * W = U + per * C * dim, * Mg = W + per * C * dim, * lg = Mg + per * C * C;
                const size_t wsm = (3 * size_t(C) * (dim + 1) + 2 * size_t(C) * (C + 1) + 3 * C) * sizeof(float);
                const size_t ssm = (size_t(VS) * (dim + 1) + 3 * size_t(C) * (dim + 1) + size_t(C) * (VS + 1) + size_t(C) * C + 2 * C) * sizeof(float);
                static tqllm_dev::PerDevice wy_opt_in;
                wy_opt_in.raise(ssm, [&] {
                    tqllm_dev::set_dyn_smem(fn_gdn_wy_k<C>, int(wsm), "fn_gdn_wy_k<C>");
                    tqllm_dev::set_dyn_smem(fn_gdn_seq_k<C, VS>, int(ssm), "fn_gdn_seq_k<C, VS>");
                });
                fn_gdn_wy_k<C><<<dim3(vh, chunks), 256, wsm, s>>>(qkv, qk, gates, U, W, Mg, lg, kh, vh, dim, n, grouped);
                // Omega's sequential pass (gdn_seq_fast.cuh) at dim 128; else fn_gdn_seq_k
                constexpr bool seq_fast = true;  // the fast sequential pass at dim 128
                if (seq_fast && dim == 128) fn_gdn_seq_fast(qk, U, W, Mg, lg, state, next, out, kh, vh, dim, n, chunks, s, state_f16, grouped);
                else fn_gdn_seq_k<C, VS><<<dim3(vh, dim / VS), 256, ssm, s>>>(qk, U, W, Mg, lg, state, next, out, kh, vh, dim, n, chunks, state_f16, grouped);
                return;
            }
            const size_t gsmem = 2 * size_t(C) * (dim + 1) * sizeof(float);
            fn_gdn_chunk_gram_k<C><<<dim3(kh, chunks), 256, gsmem, s>>>(qk, gram, kh, dim, n);
            fn_gdn_chunk_k<C, VS><<<dim3(vh, dim / VS), 256, smem, s>>>(qkv, qk, gates, gram, state, next, out, kh, vh, dim, n, state_f16, grouped);
            return;
        }
        // value columns per warp (same per-column order: bit-identical): 8 on discrete cards; unified-memory GPUs (GB10)
        // stall on load latency with 192 blocks, so 2 (<= 4 tokens) / 4: GB10 4 tokens 79.5 -> 61.7 us, 8 tokens 117.8 -> 90.7
        static const bool unified = [] { int dev = 0, on = 0; cudaGetDevice(&dev); return cudaDeviceGetAttribute(&on, cudaDevAttrIntegrated, dev) == cudaSuccess && on; }();
        const int vpw = g_gdn_vpw ? g_gdn_vpw : tqllm::flashnext::gdn_vpw(tqllm::device_caps().cc, unified, n);
        auto go = [&](auto pc) {  // P = dim / 32 at compile time for dim 128 (as fn_gdn_multi)
            constexpr int P = decltype(pc)::value;
            if (vpw == 2) fn_gdn_main_k<2, P><<<dim3(vh, dim / 8), dim3(32, 4), 0, s>>>(qkv, qk, gates, state, next, out, kh, vh, dim, n, state_f16, grouped);
            else if (vpw == 4) fn_gdn_main_k<4, P><<<dim3(vh, dim / 16), dim3(32, 4), 0, s>>>(qkv, qk, gates, state, next, out, kh, vh, dim, n, state_f16, grouped);
            else if (vpw == 8) fn_gdn_main_k<8, P><<<dim3(vh, dim / 32), dim3(32, 4), 0, s>>>(qkv, qk, gates, state, next, out, kh, vh, dim, n, state_f16, grouped);
            else fn_gdn_main_k<1, P><<<dim3(vh, dim / 4), dim3(32, 4), 0, s>>>(qkv, qk, gates, state, next, out, kh, vh, dim, n, state_f16, grouped);
        };
        if (dim == 128) go(std::integral_constant<int, 4>{}); else go(std::integral_constant<int, 0>{});
    }
}
void fn_gdn_prep_gates(const float * qkv, const float * alpha, const float * beta, const float * neg_a, const float * bias, float * qk,
                       float * gates, int kh, int vh, int dim, int n, float eps, cudaStream_t s) {
    if (kh <= 0 || vh <= 0 || vh % kh || dim < 32 || dim > 256 || dim % 32 || n <= 0 || !qkv || !alpha || !beta || !neg_a || !bias || !qk || !gates)
        throw std::invalid_argument("Flash-Next GDN prep: invalid shape or pointer");
    fn_gdn_prep_gates_k<<<dim3(n, kh), 32, 0, s>>>(qkv, qk, alpha, beta, neg_a, bias, gates, kh, vh, dim, eps);
}
void fn_gdn_set_kh(int on) { g_gdn_kh = on; }
void fn_gdn_multi(const float * qkv, const float * alpha, const float * beta, const float * neg_a, const float * bias,
                  const GdnSeqs & seqs, float * out, int kh, int vh, int dim, float eps, cudaStream_t s, bool grouped) {
    int rows = 0, nmax = 0;
    for (int q = 0; q < seqs.count; ++q) {
        if (seqs.n[q] <= 0 || seqs.off[q] != rows || !seqs.state[q] || !seqs.next[q] || seqs.state[q] == seqs.next[q])
            throw std::invalid_argument("Flash-Next GDN (multi): sequences must be contiguous, non-empty, with distinct states");
        rows += seqs.n[q]; nmax = std::max(nmax, seqs.n[q]);
    }
    if (seqs.count <= 0 || seqs.count > GdnSeqs::kMax || kh <= 0 || vh <= 0 || vh % kh || dim < 32 || dim > 256 || dim % 32 ||
        vh > 65535 || (int64_t(2) * kh + vh) * dim * rows > std::numeric_limits<int>::max() || !std::isfinite(eps) || eps <= 0.f ||
        !qkv || !alpha || !beta || !neg_a || !bias || !out)
        throw std::invalid_argument("Flash-Next GDN (multi): invalid shape, pointer or epsilon");
    const size_t need = size_t(rows) * 2 * kh * dim + size_t(rows) * vh * 2;
    float * work = gdn_work_acquire(need, s);
    if (!work) throw std::runtime_error("Flash-Next GDN: workspace allocation failed");
    float * qk = work, * gates = work + size_t(rows) * 2 * kh * dim;
    // the row-wise prep and gates once for all rows (per row the same math as per sequence)
    fn_gdn_prep_gates_k<<<dim3(rows, kh), 32, 0, s>>>(qkv, qk, alpha, beta, neg_a, bias, gates, kh, vh, dim, eps);
    static const bool unified = [] { int dev = 0, on = 0; cudaGetDevice(&dev); return cudaDeviceGetAttribute(&on, cudaDevAttrIntegrated, dev) == cudaSuccess && on; }();
    const int vpw = g_gdn_vpw ? g_gdn_vpw : tqllm::flashnext::gdn_vpw(tqllm::device_caps().cc, unified, nmax, true);
    const unsigned z = unsigned(seqs.count);
    auto go = [&](auto pc) {  // P = dim / 32 at compile time for Flash-Next's dim 128 (same ops, fewer guarded steps)
        constexpr int P = decltype(pc)::value;
        if (vpw == 1) fn_gdn_main_multi_k<1, P><<<dim3(vh, dim / 4, z), dim3(32, 4), 0, s>>>(qkv, qk, gates, seqs, out, kh, vh, dim, grouped);
        else if (vpw == 2) fn_gdn_main_multi_k<2, P><<<dim3(vh, dim / 8, z), dim3(32, 4), 0, s>>>(qkv, qk, gates, seqs, out, kh, vh, dim, grouped);
        else if (vpw == 4) fn_gdn_main_multi_k<4, P><<<dim3(vh, dim / 16, z), dim3(32, 4), 0, s>>>(qkv, qk, gates, seqs, out, kh, vh, dim, grouped);
        else fn_gdn_main_multi_k<8, P><<<dim3(vh, dim / 32, z), dim3(32, 4), 0, s>>>(qkv, qk, gates, seqs, out, kh, vh, dim, grouped);
    };
    if (dim == 128) go(std::integral_constant<int, 4>{}); else go(std::integral_constant<int, 0>{});
}
void fn_gdn_set_vpw(int v) { g_gdn_vpw = v == 1 || v == 2 || v == 4 || v == 8 ? v : 0; }
}  // namespace tqllm_cuda
