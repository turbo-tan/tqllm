// Native AMD ROCm/HIP wave32 Gated Delta Net (GDN) kernels for FlashNext / Qwen4
// (RDNA3 / RDNA4: gfx11xx / gfx12xx).
// Covers decode/verify (fused conv+GDN, single/multi-seq, tree), key-head double-buffered prefill
// (plain LDS staging, zero cp.async), and WY chunked prefill sized strictly within 64 KiB RDNA LDS.
#include "hip_device.cuh"
#include "core/device_caps.hpp"
#include "models/qwen/qwen4exp/decode_rules.hpp"
#include "models/qwen/qwen4exp/qwen4exp_kernels.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace tqllm_cuda {
namespace {

using tqllm_hip::kWave32Mask;
using tqllm_hip::load_f16_4;
using tqllm_hip::shfl_up;
using tqllm_hip::shfl_xor;
using tqllm_hip::store_f16_4;

constexpr int kTreeMaxN = 16;

__device__ __forceinline__ int gdn_key_head_dev(int head, int kh, int vh, bool grouped) {
    return grouped ? head / (vh / kh) : head % kh;
}

__device__ __forceinline__ float gdn_ld_dev(const float * p, int64_t i, bool f16) {
    return f16 ? __half2float(reinterpret_cast<const __half *>(p)[i]) : p[i];
}

__device__ __forceinline__ void gdn_st_dev(float * p, int64_t i, float v, bool f16) {
    if (f16) reinterpret_cast<__half *>(p)[i] = __float2half_rn(v);
    else p[i] = v;
}

template <int MAXN, int VPW = 4, bool TREE = false>
__device__ __forceinline__ void gdn_fused_body(
    const float * __restrict__ qkv, const float * __restrict__ history, const float * __restrict__ conv_w,
    float * __restrict__ next_history, float * __restrict__ conv_out,
    const float * __restrict__ alpha, const float * __restrict__ beta,
    const float * __restrict__ neg_a, const float * __restrict__ bias,
    const float * __restrict__ state, float * __restrict__ next_state, float * __restrict__ out,
    int kh, int vh, int n, float eps, bool state_f16, bool grouped, const int * __restrict__ d_par = nullptr
) {
    constexpr int D = 128, VCHUNK = 4 * VPW;
    const int head = int(blockIdx.x), v0 = int(blockIdx.y) * VCHUNK;
    const int key_head = gdn_key_head_dev(head, kh, vh, grouped);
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
        const float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
        float vals[MAXN + 3];
        for (int k = 0; k < 3; ++k) vals[k] = history[int64_t(k) * channels + ch];
        for (int t = 0; t < n; ++t) vals[3 + t] = qkv[int64_t(t) * channels + ch];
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
            float sum = __fmul_rn(v0c, w0);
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

    const bool write_qk = (grouped ? (head % (vh / kh)) == 0 : head < kh) && blockIdx.y == 0;
    conv_ch(key_head * D + tid, &sm_q[0][tid], D, write_qk);
    conv_ch((kh + key_head) * D + tid, &sm_k[0][tid], D, write_qk);
    if (tid < VCHUNK) conv_ch((2 * kh + head) * D + v0 + tid, &sm_v[0][tid], VCHUNK, true);
    if (tid < n) {
        const int i = tid * vh + head;
        const float a = alpha[i] + bias[head];
        const float softplus = fmaxf(a, 0.f) + log1pf(expf(-fabsf(a)));
        sm_decay[tid] = expf(neg_a[head] * softplus);
        sm_beta[tid] = 1.f / (1.f + expf(-beta[i]));
    }
    __syncthreads();

    for (int t = warp; t < n; t += 4) {
        float qv[4], kv[4], qq = 0.f, kk = 0.f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            qv[r] = sm_q[t][r * 32 + lane];
            kv[r] = sm_k[t][r * 32 + lane];
            qq += qv[r] * qv[r];
            kk += kv[r] * kv[r];
        }
        for (int d = 16; d; d >>= 1) {
            qq += shfl_xor(kWave32Mask, qq, d);
            kk += shfl_xor(kWave32Mask, kk, d);
        }
        const float qscale = rsqrtf(fmaxf(qq, eps * eps)) / sqrtf(float(D));
        const float kscale = rsqrtf(fmaxf(kk, eps * eps));
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            sm_q[t][r * 32 + lane] = qv[r] * qscale;
            sm_k[t][r * 32 + lane] = kv[r] * kscale;
        }
    }
    __syncthreads();

    const int value0 = v0 + warp * VPW;
    float column[VPW][4];
#pragma unroll
    for (int v = 0; v < VPW; ++v) {
        const int64_t base = (int64_t(head) * D + value0 + v) * D;
#pragma unroll
        for (int r = 0; r < 4; ++r) column[v][r] = gdn_ld_dev(state, base + r * 32 + lane, state_f16);
    }

    auto step_tok = [&](int t, bool write_out) {
        float q[4], k[4], memory[VPW];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            q[r] = sm_q[t][r * 32 + lane];
            k[r] = sm_k[t][r * 32 + lane];
        }
#pragma unroll
        for (int v = 0; v < VPW; ++v) {
            memory[v] = 0.f;
#pragma unroll
            for (int r = 0; r < 4; ++r) memory[v] += column[v][r] * k[r];
        }
        for (int d = 16; d; d >>= 1) {
#pragma unroll
            for (int v = 0; v < VPW; ++v) memory[v] += shfl_xor(kWave32Mask, memory[v], d);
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
            for (int v = 0; v < VPW; ++v) result[v] += shfl_xor(kWave32Mask, result[v], d);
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
#pragma unroll
            for (int r = 0; r < 4; ++r) gdn_st_dev(next_state, base + r * 32 + lane, column[v][r], state_f16);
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
    int kh, int vh, int n, float eps, bool state_f16, bool grouped, const int * __restrict__ d_par = nullptr
) {
    gdn_fused_body<MAXN, 4, TREE>(qkv, history, conv_w, next_history, conv_out, alpha, beta, neg_a, bias,
                                  state, next_state, out, kh, vh, n, eps, state_f16, grouped, d_par);
}

template <int MAXN, int VPW>
__global__ void __launch_bounds__(128) fn_gdn_fused_multi_k(
    const float * __restrict__ qkv, const float * __restrict__ conv_w,
    const float * __restrict__ alpha, const float * __restrict__ beta,
    const float * __restrict__ neg_a, const float * __restrict__ bias,
    const GdnFusedSeqs seqs, float * __restrict__ out, int kh, int vh, float eps, bool grouped
) {
    const int q = int(blockIdx.z), off = seqs.off[q], channels = (2 * kh + vh) * 128;
    gdn_fused_body<MAXN, VPW>(
        qkv + int64_t(off) * channels, seqs.history[q], conv_w, seqs.next_history[q], seqs.conv_out[q],
        alpha + int64_t(off) * vh, beta + int64_t(off) * vh, neg_a, bias,
        seqs.state[q], seqs.next_state[q], out + int64_t(off) * vh * 128,
        kh, vh, seqs.n[q], eps, seqs.f16, grouped);
}

__global__ void __launch_bounds__(128) fn_gdn_prep_gates4_k(
    const float * __restrict__ qkv, float * __restrict__ qk, const float * __restrict__ alpha,
    const float * __restrict__ beta, const float * __restrict__ neg_a, const float * __restrict__ bias,
    float * __restrict__ gates, int kh, int vh, int dim, int n, float eps
) {
    const int w = int(threadIdx.y), t = int(blockIdx.x) * 4 + w;
    if (t >= n) return;
    const int key_head = int(blockIdx.y), lane = int(threadIdx.x), channels = (2 * kh + vh) * dim;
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
        qq += shfl_xor(kWave32Mask, qq, delta);
        kk += shfl_xor(kWave32Mask, kk, delta);
    }
    const float qscale = rsqrtf(fmaxf(qq, eps * eps)) / sqrtf(float(dim));
    const float kscale = rsqrtf(fmaxf(kk, eps * eps));
    *reinterpret_cast<float4 *>(qk + (int64_t(t) * 2 * kh + key_head) * dim + lane * 4) =
        make_float4(qv.x * qscale, qv.y * qscale, qv.z * qscale, qv.w * qscale);
    *reinterpret_cast<float4 *>(qk + (int64_t(t) * 2 * kh + kh + key_head) * dim + lane * 4) =
        make_float4(kv.x * kscale, kv.y * kscale, kv.z * kscale, kv.w * kscale);
}

__global__ void fn_gdn_prep_gates_k(const float * qkv, float * qk, const float * alpha, const float * beta,
                                    const float * neg_a, const float * bias, float * gates, int kh, int vh,
                                    int dim, float eps) {
    const int t = int(blockIdx.x), key_head = int(blockIdx.y), lane = int(threadIdx.x);
    const int channels = (2 * kh + vh) * dim, pieces = dim / 32, per = vh / kh;
    for (int hd = key_head * per + lane; hd < (key_head + 1) * per; hd += 32) {
        const int i = t * vh + hd;
        const float a = alpha[i] + bias[hd];
        const float softplus = fmaxf(a, 0.f) + log1pf(expf(-fabsf(a)));
        gates[2 * i] = expf(neg_a[hd] * softplus);
        gates[2 * i + 1] = 1.f / (1.f + expf(-beta[i]));
    }
    const float * row = qkv + int64_t(t) * channels;
    float q[8], k[8], qq = 0.f, kk = 0.f;
    for (int r = 0; r < pieces; ++r) {
        const int key = r * 32 + lane;
        q[r] = row[key_head * dim + key];
        k[r] = row[kh * dim + key_head * dim + key];
        qq += q[r] * q[r];
        kk += k[r] * k[r];
    }
    for (int delta = 16; delta; delta >>= 1) {
        qq += shfl_xor(kWave32Mask, qq, delta);
        kk += shfl_xor(kWave32Mask, kk, delta);
    }
    const float qscale = rsqrtf(fmaxf(qq, eps * eps)) / sqrtf(float(dim));
    const float kscale = rsqrtf(fmaxf(kk, eps * eps));
    float * qo = qk + (int64_t(t) * 2 * kh + key_head) * dim;
    float * ko = qk + (int64_t(t) * 2 * kh + kh + key_head) * dim;
    for (int r = 0; r < pieces; ++r) {
        qo[r * 32 + lane] = q[r] * qscale;
        ko[r * 32 + lane] = k[r] * kscale;
    }
}

template <int VPW>
__device__ __forceinline__ void gdn_step_tok(
    int t, bool write_out, float (&column)[VPW][8],
    const float * qkv, const float * qk, const float * gates, float * out,
    int head, int key_head, int value0, int kh, int vh, int dim, int pieces, int lane
) {
    const int channels = (2 * kh + vh) * dim;
    const float * qp = qk + (int64_t(t) * 2 * kh + key_head) * dim;
    const float * kp = qk + (int64_t(t) * 2 * kh + kh + key_head) * dim;
    float q[8], k[8], memory[VPW];
    for (int r = 0; r < pieces; ++r) {
        q[r] = qp[r * 32 + lane];
        k[r] = kp[r * 32 + lane];
    }
    for (int v = 0; v < VPW; ++v) {
        memory[v] = 0.f;
        for (int r = 0; r < pieces; ++r) memory[v] += column[v][r] * k[r];
    }
    for (int delta = 16; delta; delta >>= 1) {
        for (int v = 0; v < VPW; ++v) memory[v] += shfl_xor(kWave32Mask, memory[v], delta);
    }
    const float decay = gates[2 * (t * vh + head)], b = gates[2 * (t * vh + head) + 1];
    float result[VPW];
    for (int v = 0; v < VPW; ++v) {
        const float delta_v = (qkv[int64_t(t) * channels + 2 * kh * dim + head * dim + value0 + v] - decay * memory[v]) * b;
        result[v] = 0.f;
        for (int r = 0; r < pieces; ++r) {
            column[v][r] = decay * column[v][r] + k[r] * delta_v;
            result[v] += column[v][r] * q[r];
        }
    }
    for (int delta = 16; delta; delta >>= 1) {
        for (int v = 0; v < VPW; ++v) result[v] += shfl_xor(kWave32Mask, result[v], delta);
    }
    if (write_out && !lane) {
        for (int v = 0; v < VPW; ++v) out[(int64_t(t) * vh + head) * dim + value0 + v] = result[v];
    }
}

template <int VPW, int P = 0>
__device__ __forceinline__ void gdn_main_body(const float * qkv, const float * qk, const float * gates,
                                              const float * state, float * next, float * out, int kh, int vh,
                                              int dim, int n, bool state_f16, bool grouped) {
    const int head = int(blockIdx.x), value0 = (int(blockIdx.y) * 4 + int(threadIdx.y)) * VPW;
    const int lane = int(threadIdx.x);
    const int key_head = gdn_key_head_dev(head, kh, vh, grouped);
    float column[VPW][8];
    const int pieces = P > 0 ? P : dim / 32;
    for (int v = 0; v < VPW; ++v) {
        const int64_t base = (int64_t(head) * dim + value0 + v) * dim;
        for (int r = 0; r < pieces; ++r) column[v][r] = gdn_ld_dev(state, base + r * 32 + lane, state_f16);
    }
    for (int t = 0; t < n; ++t) {
        gdn_step_tok<VPW>(t, true, column, qkv, qk, gates, out, head, key_head, value0, kh, vh, dim, pieces, lane);
    }
    for (int v = 0; v < VPW; ++v) {
        const int64_t base = (int64_t(head) * dim + value0 + v) * dim;
        for (int r = 0; r < pieces; ++r) gdn_st_dev(next, base + r * 32 + lane, column[v][r], state_f16);
    }
}

template <int VPW, int P = 0>
__global__ void fn_gdn_main_k(const float * qkv, const float * qk, const float * gates, const float * state,
                              float * next, float * out, int kh, int vh, int dim, int n, bool state_f16, bool grouped) {
    gdn_main_body<VPW, P>(qkv, qk, gates, state, next, out, kh, vh, dim, n, state_f16, grouped);
}

template <int VPW, int P = 0>
__global__ void fn_gdn_main_multi_k(const float * qkv, const float * qk, const float * gates, const GdnSeqs seqs,
                                    float * out, int kh, int vh, int dim, bool grouped) {
    const int q = int(blockIdx.z), off = seqs.off[q], channels = (2 * kh + vh) * dim;
    gdn_main_body<VPW, P>(qkv + int64_t(off) * channels, qk + int64_t(off) * 2 * kh * dim,
                          gates + int64_t(off) * 2 * vh, seqs.state[q], seqs.next[q],
                          out + int64_t(off) * vh * dim, kh, vh, dim, seqs.n[q], seqs.f16, grouped);
}

template <int VPW, int P = 0>
__global__ void fn_gdn_tree_main_k(const float * qkv, const float * qk, const float * gates, const float * state,
                                   float * out, const int * d_par, int kh, int vh, int dim, int n, bool state_f16) {
    const int head = int(blockIdx.x), value0 = (int(blockIdx.y) * 4 + int(threadIdx.y)) * VPW, lane = int(threadIdx.x);
    const int key_head = head % kh;
    const int pieces = P > 0 ? P : dim / 32;
    __shared__ int spar[kTreeMaxN];
    __shared__ float S0[4][VPW][P > 0 ? P : 8][32];
    const int tid = int(threadIdx.y) * 32 + lane;
    if (tid < n) spar[tid] = d_par[tid];
    float column[VPW][8];
    for (int v = 0; v < VPW; ++v) {
        const int64_t base = (int64_t(head) * dim + value0 + v) * dim;
        for (int r = 0; r < pieces; ++r) column[v][r] = gdn_ld_dev(state, base + r * 32 + lane, state_f16);
    }
    __syncthreads();

    gdn_step_tok<VPW>(0, true, column, qkv, qk, gates, out, head, key_head, value0, kh, vh, dim, pieces, lane);
    for (int v = 0; v < VPW; ++v)
        for (int r = 0; r < pieces; ++r) S0[threadIdx.y][v][r][lane] = column[v][r];
    __syncthreads();
    int prev = 0;
    for (int nd = 1; nd < n; ++nd) {
        const int p = spar[nd];
        if (p != prev) {
            for (int v = 0; v < VPW; ++v)
                for (int r = 0; r < pieces; ++r) column[v][r] = S0[threadIdx.y][v][r][lane];
            int path[kTreeMaxN], plen = 0;
            for (int a = p; a > 0; a = spar[a]) path[plen++] = a;
            for (int qi = plen - 1; qi >= 0; --qi) {
                gdn_step_tok<VPW>(path[qi], false, column, qkv, qk, gates, out, head, key_head, value0, kh, vh, dim, pieces, lane);
            }
        }
        gdn_step_tok<VPW>(nd, true, column, qkv, qk, gates, out, head, key_head, value0, kh, vh, dim, pieces, lane);
        prev = nd;
    }
}

// Native wave32 key-head GDN prefill kernel (1 head/block, 32 cols x 4 row-groups, 8-token tile, 18.4 KiB static LDS).
__global__ void __launch_bounds__(128) fn_gdn_kh_k(
    const float * __restrict__ qkv, const float * __restrict__ qk, const float * __restrict__ gates,
    const float * __restrict__ state, float * __restrict__ next, float * __restrict__ out,
    int kh, int vh, int n, bool state_f16, bool grouped
) {
    constexpr int S = 128, CB = 32, RG = 4, TB = 8, RPG = S / RG, NT = CB * RG, QP = S / 4, VP = CB / 4;
    alignas(16) __shared__ float sq[TB][S];
    alignas(16) __shared__ float sk[TB][S];
    alignas(16) __shared__ float sv[TB][CB];
    __shared__ float sg[TB], sb[TB], rkv[RG][CB], ro[RG][CB];
    const int ncb = S / CB;
    const int head = int(blockIdx.x) / ncb;
    const int qh = gdn_key_head_dev(head, kh, vh, grouped);
    const int cb = int(blockIdx.x) % ncb;
    const int c = int(threadIdx.x), rg = int(threadIdx.y), tid = rg * CB + c, col = cb * CB + c;
    const int64_t channels = int64_t(2 * kh + vh) * S;
    float st[RPG];
    {
        const int64_t base = (int64_t(head) * S + col) * S + rg * RPG;
        if (state_f16) {
            const __half * src = reinterpret_cast<const __half *>(state) + base;
#pragma unroll
            for (int r = 0; r < RPG / 4; ++r) {
                const float4 v = load_f16_4(src + 4 * r);
                st[4 * r + 0] = v.x; st[4 * r + 1] = v.y; st[4 * r + 2] = v.z; st[4 * r + 3] = v.w;
            }
        } else {
            const float4 * src = reinterpret_cast<const float4 *>(state + base);
#pragma unroll
            for (int r = 0; r < RPG / 4; ++r) {
                const float4 v = src[r];
                st[4 * r + 0] = v.x; st[4 * r + 1] = v.y; st[4 * r + 2] = v.z; st[4 * r + 3] = v.w;
            }
        }
    }
    const int nblk = (n + TB - 1) / TB;
    for (int k = 0; k < nblk; ++k) {
        const int t0 = k * TB, cnt = min(TB, n - t0);
        for (int p = tid; p < cnt * 2 * QP; p += NT) {
            const int i = p / (2 * QP), w = p % (2 * QP), isk = w / QP, jj = (w % QP) * 4;
            float * dst = isk ? &sk[i][jj] : &sq[i][jj];
            const float * src = qk + (int64_t(t0 + i) * 2 * kh + (isk ? kh : 0) + qh) * S + jj;
            *reinterpret_cast<float4 *>(dst) = *reinterpret_cast<const float4 *>(src);
        }
        for (int p = tid; p < cnt * VP; p += NT) {
            const int i = p / VP, jj = (p % VP) * 4;
            *reinterpret_cast<float4 *>(&sv[i][jj]) = *reinterpret_cast<const float4 *>(
                qkv + int64_t(t0 + i) * channels + int64_t(2 * kh + head) * S + cb * CB + jj);
        }
        for (int p = tid; p < 2 * cnt; p += NT) {
            const int isb = p / cnt, i = p % cnt;
            const float val = gates[2 * (int64_t(t0 + i) * vh + head) + isb];
            if (isb) sb[i] = val;
            else sg[i] = val;
        }
        __syncthreads();
        for (int i = 0; i < cnt; ++i) {
            const int64_t t = int64_t(t0) + i;
            float kc[RPG];
#pragma unroll
            for (int r = 0; r < RPG; ++r) kc[r] = sk[i][rg * RPG + r];
            float kv = 0.f, o = 0.f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) kv = fmaf(st[r], kc[r], kv);
            rkv[rg][c] = kv;
            __syncthreads();
            float mem = 0.f;
#pragma unroll
            for (int q = 0; q < RG; ++q) mem += rkv[q][c];
            const float delta = (sv[i][c] - sg[i] * mem) * sb[i];
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                st[r] = fmaf(sg[i], st[r], kc[r] * delta);
                o = fmaf(st[r], sq[i][rg * RPG + r], o);
            }
            ro[rg][c] = o;
            __syncthreads();
            if (rg == 0) {
                float ov = 0.f;
#pragma unroll
                for (int q = 0; q < RG; ++q) ov += ro[q][c];
                out[(t * vh + head) * S + col] = ov;
            }
        }
        __syncthreads();
    }
    {
        const int64_t base = (int64_t(head) * S + col) * S + rg * RPG;
        if (state_f16) {
            __half * dst = reinterpret_cast<__half *>(next) + base;
#pragma unroll
            for (int r = 0; r < RPG / 4; ++r) {
                store_f16_4(dst + 4 * r, st[4 * r + 0], st[4 * r + 1], st[4 * r + 2], st[4 * r + 3]);
            }
        } else {
            float4 * dst = reinterpret_cast<float4 *>(next + base);
#pragma unroll
            for (int r = 0; r < RPG / 4; ++r) {
                dst[r] = make_float4(st[4 * r + 0], st[4 * r + 1], st[4 * r + 2], st[4 * r + 3]);
            }
        }
    }
}

// WY chunked prefill sized for C = 16, VS = 32 (max dynamic LDS <= 44.5 KiB for dim = 128, well within 64 KiB RDNA LDS).
template <int C>
__global__ void __launch_bounds__(256) fn_gdn_wy_k(const float * qkv, const float * qk, const float * gates,
                                                   float * U, float * W, float * Mg, float * lgo,
                                                   int kh, int vh, int dim, int n, bool grouped) {
    extern __shared__ float sm[];
    const int P = dim + 1, head = int(blockIdx.x), chunk = int(blockIdx.y);
    const int t0 = chunk * C, cn = min(C, n - t0), tid = int(threadIdx.x);
    const int key_head = gdn_key_head_dev(head, kh, vh, grouped), channels = (2 * kh + vh) * dim;
    float * K = sm;
    float * Q = K + C * P;
    float * V = Q + C * P;
    float * A = V + C * P;
    float * T = A + C * (C + 1);
    float * lg = T + C * (C + 1);
    float * bt = lg + C;
    float * eg = bt + C;
    for (int i = tid; i < C * dim; i += int(blockDim.x)) {
        const int t = i / dim, d = i % dim;
        const bool in = t < cn;
        const int64_t tt = int64_t(t0 + t);
        K[t * P + d] = in ? qk[(tt * 2 * kh + kh + key_head) * dim + d] : 0.f;
        Q[t * P + d] = in ? qk[(tt * 2 * kh + key_head) * dim + d] : 0.f;
        V[t * P + d] = in ? qkv[tt * channels + 2 * kh * dim + head * dim + d] : 0.f;
    }
    if (tid < 32) {
        const bool in = tid < cn;
        float x = in ? logf(fmaxf(gates[2 * ((int64_t(t0) + tid) * vh + head)], 1e-30f)) : 0.f;
        for (int o = 1; o < C; o <<= 1) {
            const float y = shfl_up(kWave32Mask, x, o);
            if (tid >= o) x += y;
        }
        if (tid < C) {
            lg[tid] = x;
            eg[tid] = expf(x);
            bt[tid] = in ? gates[2 * ((int64_t(t0) + tid) * vh + head) + 1] : 0.f;
        }
    }
    __syncthreads();
    float * Mo = Mg + (int64_t(head) * int(gridDim.y) + chunk) * C * C;
    for (int i = tid; i < C * C; i += int(blockDim.x)) {
        const int t = i / C, j = i % C;
        float a = 0.f, m = 0.f;
        if (j <= t && t < cn) {
            float kk = 0.f, qq = 0.f;
            for (int d = 0; d < dim; ++d) {
                const float kj = K[j * P + d];
                kk += K[t * P + d] * kj;
                qq += Q[t * P + d] * kj;
            }
            const float ratio = expf(lg[t] - lg[j]);
            if (j < t) a = bt[t] * ratio * kk;
            m = ratio * qq;
        }
        A[t * (C + 1) + j] = a;
        Mo[i] = m;
    }
    __syncthreads();
    if (tid < C) {
        const int c = tid;
        for (int t = 0; t < C; ++t) T[t * (C + 1) + c] = t == c ? 1.f : 0.f;
        for (int t = c + 1; t < C; ++t) {
            float acc = 0.f;
            for (int j = c; j < t; ++j) acc += A[t * (C + 1) + j] * T[j * (C + 1) + c];
            T[t * (C + 1) + c] = -acc;
        }
    }
    __syncthreads();
    float * Uo = U + (int64_t(head) * int(gridDim.y) + chunk) * C * dim;
    float * Wo = W + (int64_t(head) * int(gridDim.y) + chunk) * C * dim;
    for (int i = tid; i < C * dim; i += int(blockDim.x)) {
        const int t = i / dim, d = i % dim;
        float u = 0.f, w = 0.f;
        for (int j = 0; j <= t; ++j) {
            const float tb = T[t * (C + 1) + j] * bt[j];
            u += tb * V[j * P + d];
            w += tb * eg[j] * K[j * P + d];
        }
        Uo[i] = u;
        Wo[i] = w;
    }
    if (tid < C) lgo[(int64_t(head) * int(gridDim.y) + chunk) * C + tid] = lg[tid];
}

template <int C, int VS>
__global__ void __launch_bounds__(256) fn_gdn_seq_k(const float * qk, const float * U, const float * W,
                                                    const float * Mg, const float * lgi, const float * state,
                                                    float * next, float * out, int kh, int vh, int dim, int n,
                                                    int chunks, bool state_f16, bool grouped) {
    extern __shared__ float sm[];
    const int P = dim + 1, head = int(blockIdx.x), v0 = int(blockIdx.y) * VS, tid = int(threadIdx.x);
    const int key_head = gdn_key_head_dev(head, kh, vh, grouped);
    float * S = sm;
    float * Wc = S + VS * P;
    float * Qc = Wc + C * P;
    float * Kc = Qc + C * P;
    float * E = Kc + C * P;
    float * M = E + C * (VS + 1);
    float * eg = M + C * C;
    float * rg = eg + C;
    for (int i = tid; i < VS * dim; i += int(blockDim.x)) {
        S[(i / dim) * P + i % dim] = gdn_ld_dev(state, (int64_t(head) * dim + v0 + i / dim) * dim + i % dim, state_f16);
    }
    // 256 threads cover C * VS = 16 * 32 = 512 elements (2 value cols per thread: et = tid / 16, ev = tid % 16).
    constexpr int TCOLS = 256 / C;
    constexpr int CPT = VS / TCOLS;
    const int et = tid / TCOLS, ev = tid % TCOLS;
    for (int c = 0; c < chunks; ++c) {
        const int t0 = c * C, cn = min(C, n - t0);
        __syncthreads();
        const float * Ug = U + (int64_t(head) * chunks + c) * C * dim;
        const float * Wg = W + (int64_t(head) * chunks + c) * C * dim;
        for (int i = tid; i < C * dim; i += int(blockDim.x)) {
            const int t = i / dim, d = i % dim;
            const bool in = t < cn;
            const int64_t tt = int64_t(t0 + t);
            Wc[t * P + d] = Wg[i];
            Qc[t * P + d] = in ? qk[(tt * 2 * kh + key_head) * dim + d] : 0.f;
            Kc[t * P + d] = in ? qk[(tt * 2 * kh + kh + key_head) * dim + d] : 0.f;
        }
        for (int i = tid; i < C * VS; i += int(blockDim.x)) {
            E[(i / VS) * (VS + 1) + i % VS] = Ug[(i / VS) * dim + v0 + i % VS];
        }
        for (int i = tid; i < C * C; i += int(blockDim.x)) M[i] = Mg[(int64_t(head) * chunks + c) * C * C + i];
        if (tid < C) {
            const float * l = lgi + (int64_t(head) * chunks + c) * C;
            eg[tid] = expf(l[tid]);
            rg[tid] = tid < cn ? expf(l[cn - 1] - l[tid]) : 0.f;
        }
        __syncthreads();
        float ws[CPT], qs[CPT];
#pragma unroll
        for (int k = 0; k < CPT; ++k) { ws[k] = 0.f; qs[k] = 0.f; }
        for (int d = 0; d < dim; ++d) {
            const float w = Wc[et * P + d], q = Qc[et * P + d];
#pragma unroll
            for (int k = 0; k < CPT; ++k) {
                const float sv = S[(ev + TCOLS * k) * P + d];
                ws[k] += w * sv;
                qs[k] += q * sv;
            }
        }
#pragma unroll
        for (int k = 0; k < CPT; ++k) E[et * (VS + 1) + ev + TCOLS * k] -= ws[k];
        __syncthreads();
        if (et < cn) {
#pragma unroll
            for (int k = 0; k < CPT; ++k) {
                const int v = ev + TCOLS * k;
                float o = eg[et] * qs[k];
                for (int j = 0; j <= et; ++j) o += M[et * C + j] * E[j * (VS + 1) + v];
                out[(int64_t(t0 + et) * vh + head) * dim + v0 + v] = o;
            }
        }
        __syncthreads();
        const float gc = expf(lgi[(int64_t(head) * chunks + c) * C + cn - 1]);
        const int sv_ = tid / 8, sd0 = tid % 8;
        for (int k = sd0; k < dim; k += 8) {
            float acc = gc * S[sv_ * P + k];
            for (int j = 0; j < cn; ++j) acc += rg[j] * E[j * (VS + 1) + sv_] * Kc[j * P + k];
            S[sv_ * P + k] = acc;
        }
    }
    __syncthreads();
    for (int i = tid; i < VS * dim; i += int(blockDim.x)) {
        gdn_st_dev(next, (int64_t(head) * dim + v0 + i / dim) * dim + i % dim, S[(i / dim) * P + i % dim], state_f16);
    }
}

// ---- Per-(device, stream) workspace management ----

std::atomic<int> g_gdn_kh{1};

constexpr size_t kGdnDecodeFloats = size_t(3) << 19;  // 6 MB
constexpr int kGdnChunkMin = 64;

struct GdnBuf {
    float * p = nullptr;
    size_t cap = 0;
    bool captured = false;
};

struct GdnWsPool {
    struct Key {
        int dev;
        cudaStream_t stream;
        uint64_t owner;  // non-zero only for hipStreamPerThread, which differs per host thread
        bool operator<(const Key & o) const noexcept {
            return std::tie(dev, stream, owner) < std::tie(o.dev, o.stream, o.owner);
        }
    };
    struct Slot {
        GdnBuf decode_work, work, wbuf;
    };
    std::mutex mu;
    std::map<Key, Slot> slots;
    std::map<int, std::vector<float *>> reserved_decode;  // pre-allocated kGdnDecodeFloats per device for side-stream capture
    std::vector<std::pair<float *, size_t>> pinned;

    static Key key_of(int dev, cudaStream_t s) {
        s = tqllm_hip_shim::normalize_stream(s);
        return {dev, s, s == hipStreamPerThread ? tqllm_hip_shim::current_thread_epoch() : 0u};
    }

    static bool is_capturing(cudaStream_t s) {
        const hipStream_t hs = tqllm_hip_shim::normalize_stream(s);
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        const hipError_t e = cudaStreamIsCapturing(hs, &cs);
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            return true;  // fail-closed
        }
        return cs != cudaStreamCaptureStatusNone;
    }

    static bool alloc_buf(float *& p, size_t need) {
        tqllm_hip_shim::ScopedRelaxedCapture relaxed;
        const bool ok = cudaMalloc(&p, need * sizeof(float)) == cudaSuccess;
        if (!ok) {
            (void) cudaGetLastError();
            p = nullptr;
        }
        return ok;
    }

    void ensure_decode_reserve(int dev, cudaStream_t s) {
        if (is_capturing(s)) return;
        std::lock_guard<std::mutex> lk(mu);
        auto & res = reserved_decode[dev];
        if (!res.empty()) return;
        float * p = nullptr;
        if (alloc_buf(p, kGdnDecodeFloats)) res.push_back(p);
    }

    float * acquire_buf(int dev, cudaStream_t s, bool is_wbuf, size_t need) {
        const bool capturing = is_capturing(s);
        std::lock_guard<std::mutex> lk(mu);
        Slot & slot = slots[key_of(dev, s)];
        if (!is_wbuf && need <= kGdnDecodeFloats) {
            if (!slot.decode_work.p) {
                auto & res = reserved_decode[dev];
                if (!res.empty()) {
                    slot.decode_work.p = res.back();
                    slot.decode_work.cap = kGdnDecodeFloats;
                    res.pop_back();
                } else if (!capturing && alloc_buf(slot.decode_work.p, kGdnDecodeFloats)) {
                    slot.decode_work.cap = kGdnDecodeFloats;
                }
            }
            if (slot.decode_work.p && need <= slot.decode_work.cap) {
                if (capturing) slot.decode_work.captured = true;
                return slot.decode_work.p;
            }
            if (capturing) return nullptr;
        }
        GdnBuf & b = is_wbuf ? slot.wbuf : slot.work;
        if (need > b.cap) {
            if (capturing) return nullptr;
            if (b.p) {
                if (b.captured) pinned.push_back({b.p, b.cap});
                else {
                    (void) cudaStreamSynchronize(tqllm_hip_shim::normalize_stream(s));
                    (void) cudaFree(b.p);
                }
                b.p = nullptr;
                b.cap = 0;
                b.captured = false;
            }
            if (!alloc_buf(b.p, need)) return nullptr;
            b.cap = need;
        }
        if (capturing) b.captured = true;
        return b.p;
    }

    size_t total_bytes() {
        std::lock_guard<std::mutex> lk(mu);
        size_t floats = 0;
        for (const auto & [k, sl] : slots) floats += sl.decode_work.cap + sl.work.cap + sl.wbuf.cap;
        for (const auto & [dev, res] : reserved_decode) floats += res.size() * kGdnDecodeFloats;
        for (const auto & [p, cap] : pinned) floats += cap;
        return floats * sizeof(float);
    }

    void release_prefill(int dev) {
        if (is_capturing(nullptr)) return;
        const Key caller = key_of(dev, nullptr);
        {
            std::lock_guard<std::mutex> lk(mu);
            const auto it = slots.find(caller);
            if (it == slots.end()) return;
            const bool need_sync = (it->second.work.p && !it->second.work.captured) ||
                                   (it->second.wbuf.p && !it->second.wbuf.captured);
            if (!need_sync) {
                for (GdnBuf * b : {&it->second.work, &it->second.wbuf}) {
                    if (!b->p) continue;
                    pinned.push_back({b->p, b->cap});
                    b->p = nullptr;
                    b->cap = 0;
                    b->captured = false;
                }
                if (!it->second.decode_work.p && !it->second.work.p && !it->second.wbuf.p) slots.erase(it);
                return;
            }
        }
        {
            tqllm_hip_shim::ScopedRelaxedCapture relaxed;
            if (cudaStreamSynchronize(caller.stream) != cudaSuccess) {
                (void) cudaGetLastError();
                return;
            }
        }
        float * to_free[2] = {nullptr, nullptr};
        int n_free = 0;
        {
            std::lock_guard<std::mutex> lk(mu);
            const auto it = slots.find(caller);
            if (it != slots.end()) {
                for (GdnBuf * b : {&it->second.work, &it->second.wbuf}) {
                    if (!b->p) continue;
                    if (b->captured) pinned.push_back({b->p, b->cap});
                    else to_free[n_free++] = b->p;
                    b->p = nullptr;
                    b->cap = 0;
                    b->captured = false;
                }
                if (!it->second.decode_work.p && !it->second.work.p && !it->second.wbuf.p) slots.erase(it);
            }
        }
        if (n_free > 0) {
            tqllm_hip_shim::ScopedRelaxedCapture relaxed;
            for (int i = 0; i < n_free; ++i) (void) cudaFree(to_free[i]);
        }
    }
};

GdnWsPool & gdn_ws_pool() {
    // Intentionally leaked: freeing HIP allocations in a static destructor can run after the runtime is gone.
    static GdnWsPool * pool = new GdnWsPool;
    return *pool;
}

int gdn_current_device() {
    int dev = 0;
    tqllm_hip::check_hip(cudaGetDevice(&dev), "fn_gdn(getDevice)");
    return dev;
}

bool gdn_device_integrated(int dev) {
    static std::array<std::atomic<uint8_t>, 64> cache{};
    const bool cacheable = dev >= 0 && dev < int(cache.size());
    if (cacheable) {
        const uint8_t v = cache[size_t(dev)].load(std::memory_order_relaxed);
        if (v != 0u) return v == 2u;
    }
    int on = 0;
    if (cudaDeviceGetAttribute(&on, cudaDevAttrIntegrated, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const bool integrated = on != 0;
    if (cacheable) cache[size_t(dev)].store(integrated ? 2u : 1u, std::memory_order_relaxed);
    return integrated;
}

}  // namespace

size_t fn_gdn_workspace_bytes() { return gdn_ws_pool().total_bytes(); }

void fn_gdn_release_workspaces() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    gdn_ws_pool().release_prefill(dev);
}

void fn_gdn_set_kh(int on) { g_gdn_kh.store(on, std::memory_order_relaxed); }

void fn_gdn_prep_gates(const float * qkv, const float * alpha, const float * beta, const float * neg_a,
                       const float * bias, float * qk, float * gates, int kh, int vh, int dim, int n,
                       float eps, cudaStream_t s) {
    if (kh <= 0 || vh <= 0 || (vh % kh) != 0 || dim < 32 || dim > 256 || (dim % 32) != 0 || n <= 0 ||
        !qkv || !alpha || !beta || !neg_a || !bias || !qk || !gates) {
        throw std::invalid_argument("Flash-Next GDN prep: invalid shape or pointer");
    }
    fn_gdn_prep_gates_k<<<dim3(unsigned(n), unsigned(kh)), 32, 0, s>>>(qkv, qk, alpha, beta, neg_a, bias, gates, kh, vh, dim, eps);
    tqllm_hip::check_launch("fn_gdn_prep_gates");
}

void fn_gdn_fused(const float * qkv, const float * history, const float * conv_w, float * next_history,
                  float * conv_out, const float * alpha, const float * beta, const float * neg_a, const float * bias,
                  const float * state, float * next_state, float * out, int kh, int vh, int dim, int n, float eps,
                  cudaStream_t s, bool state_f16, bool grouped, const int * d_par) {
    if (kh <= 0 || vh <= 0 || (vh % kh) != 0 || dim != 128 || n <= 0 || n > 16 || vh > 65535 ||
        !std::isfinite(eps) || eps <= 0.f || !qkv || !history || !conv_w ||
        !alpha || !beta || !neg_a || !bias || !state || !out ||
        (!d_par && (!next_history || !next_state || next_history == history || next_state == state))) {
        throw std::invalid_argument("fn_gdn_fused: invalid shape, pointer, or buffer alias");
    }
    gdn_ws_pool().ensure_decode_reserve(gdn_current_device(), s);
    const dim3 grid(unsigned(vh), unsigned(dim / 16));
    const dim3 block(32, 4);
    if (d_par) {
        if (n <= 8) {
            fn_gdn_fused_decode_k<8, true><<<grid, block, 0, s>>>(
                qkv, history, conv_w, next_history, conv_out, alpha, beta, neg_a, bias, state, next_state, out,
                kh, vh, n, eps, state_f16, grouped, d_par);
        } else {
            fn_gdn_fused_decode_k<16, true><<<grid, block, 0, s>>>(
                qkv, history, conv_w, next_history, conv_out, alpha, beta, neg_a, bias, state, next_state, out,
                kh, vh, n, eps, state_f16, grouped, d_par);
        }
    } else if (n <= 8) {
        fn_gdn_fused_decode_k<8, false><<<grid, block, 0, s>>>(
            qkv, history, conv_w, next_history, conv_out, alpha, beta, neg_a, bias, state, next_state, out,
            kh, vh, n, eps, state_f16, grouped);
    } else {
        fn_gdn_fused_decode_k<16, false><<<grid, block, 0, s>>>(
            qkv, history, conv_w, next_history, conv_out, alpha, beta, neg_a, bias, state, next_state, out,
            kh, vh, n, eps, state_f16, grouped);
    }
    tqllm_hip::check_launch("fn_gdn_fused");
}

void fn_gdn_fused_multi(const float * qkv, const float * conv_w, const float * alpha, const float * beta,
                        const float * neg_a, const float * bias, const GdnFusedSeqs & seqs, float * out,
                        int kh, int vh, int dim, float eps, cudaStream_t s, bool grouped) {
    if (seqs.count <= 0 || seqs.count > GdnFusedSeqs::kMax || kh <= 0 || vh <= 0 || (vh % kh) != 0 || dim != 128 ||
        vh > 65535 || !std::isfinite(eps) || eps <= 0.f || !qkv || !conv_w || !alpha || !beta || !neg_a || !bias || !out) {
        throw std::invalid_argument("fn_gdn_fused_multi: invalid shape or pointer");
    }
    int nmax = 0;
    for (int q = 0; q < seqs.count; ++q) {
        if (seqs.off[q] < 0 || seqs.n[q] <= 0 || seqs.n[q] > 16 || !seqs.history[q] || !seqs.next_history[q] ||
            seqs.next_history[q] == seqs.history[q] || !seqs.state[q] || !seqs.next_state[q] ||
            seqs.next_state[q] == seqs.state[q]) {
            throw std::invalid_argument("fn_gdn_fused_multi: invalid sequence descriptor");
        }
        nmax = std::max(nmax, seqs.n[q]);
    }
    gdn_ws_pool().ensure_decode_reserve(gdn_current_device(), s);
    const dim3 block(32, 4);
    const unsigned z = unsigned(seqs.count);
    const int vpw = (seqs.count >= 4) ? 8 : 4;
    if (vpw == 8) {
        const dim3 grid(unsigned(vh), unsigned(dim / 32), z);
        if (nmax <= 8) fn_gdn_fused_multi_k<8, 8><<<grid, block, 0, s>>>(qkv, conv_w, alpha, beta, neg_a, bias, seqs, out, kh, vh, eps, grouped);
        else fn_gdn_fused_multi_k<16, 8><<<grid, block, 0, s>>>(qkv, conv_w, alpha, beta, neg_a, bias, seqs, out, kh, vh, eps, grouped);
    } else {
        const dim3 grid(unsigned(vh), unsigned(dim / 16), z);
        if (nmax <= 8) fn_gdn_fused_multi_k<8, 4><<<grid, block, 0, s>>>(qkv, conv_w, alpha, beta, neg_a, bias, seqs, out, kh, vh, eps, grouped);
        else fn_gdn_fused_multi_k<16, 4><<<grid, block, 0, s>>>(qkv, conv_w, alpha, beta, neg_a, bias, seqs, out, kh, vh, eps, grouped);
    }
    tqllm_hip::check_launch("fn_gdn_fused_multi");
}

void fn_gdn(const float * qkv, const float * alpha, const float * beta, const float * neg_a, const float * bias,
            const float * state, float * next, float * out, int kh, int vh, int dim, int n, float eps,
            cudaStream_t s, bool state_f16, bool grouped, bool /*fast*/) {
    if (kh <= 0 || vh <= 0 || (vh % kh) != 0 || dim < 32 || dim > 256 || (dim % 32) != 0 || n <= 0 ||
        vh > 65535 || (int64_t(2) * kh + vh) * dim * n > std::numeric_limits<int>::max() ||
        int64_t(vh) * dim * dim > std::numeric_limits<int>::max() || !std::isfinite(eps) || eps <= 0.f ||
        !qkv || !alpha || !beta || !neg_a || !bias || !state || !next || !out ||
        next == qkv || next == alpha || next == beta || next == neg_a || next == bias || next == out ||
        out == qkv || out == alpha || out == beta || out == neg_a || out == bias || out == state) {
        throw std::invalid_argument("Flash-Next GDN: invalid shape, pointer, epsilon or buffer alias");
    }
    const int dev = gdn_current_device();
    auto & pool = gdn_ws_pool();
    const size_t need = size_t(n) * 2 * size_t(kh) * size_t(dim) + size_t(n) * size_t(vh) * 2;
    float * work = pool.acquire_buf(dev, s, false, need);
    if (!work) throw std::runtime_error("Flash-Next GDN: workspace unavailable or allocation forbidden during capture");
    pool.ensure_decode_reserve(dev, s);
    float * qk = work, * gates = work + size_t(n) * 2 * size_t(kh) * size_t(dim);
    // Keep n < kGdnChunkMin bit-identical to fn_gdn_multi by using fn_gdn_prep_gates_k's reduction order.
    const bool use_prep4 = dim == 128 && n >= kGdnChunkMin &&
                           ((reinterpret_cast<uintptr_t>(qkv) | reinterpret_cast<uintptr_t>(qk)) & 15u) == 0u;
    if (use_prep4) {
        fn_gdn_prep_gates4_k<<<dim3(unsigned((n + 3) / 4), unsigned(kh)), dim3(32, 4), 0, s>>>(
            qkv, qk, alpha, beta, neg_a, bias, gates, kh, vh, dim, n, eps);
    } else {
        fn_gdn_prep_gates_k<<<dim3(unsigned(n), unsigned(kh)), 32, 0, s>>>(
            qkv, qk, alpha, beta, neg_a, bias, gates, kh, vh, dim, eps);
    }
    tqllm_hip::check_launch("fn_gdn_prep");

    const bool kh_aligned = ((reinterpret_cast<uintptr_t>(qkv) | reinterpret_cast<uintptr_t>(qk)) & 15u) == 0u &&
                            ((reinterpret_cast<uintptr_t>(state) | reinterpret_cast<uintptr_t>(next)) & (state_f16 ? 7u : 15u)) == 0u;
    if (g_gdn_kh.load(std::memory_order_relaxed) > 0 && n >= kGdnChunkMin && dim == 128 &&
        (vh == 2 * kh || vh == 3 * kh) && kh_aligned) {
        fn_gdn_kh_k<<<unsigned(vh * (128 / 32)), dim3(32, 4), 0, s>>>(
            qkv, qk, gates, state, next, out, kh, vh, n, state_f16, grouped);
        tqllm_hip::check_launch("fn_gdn_kh");
        return;
    }

    if (n >= kGdnChunkMin && dim <= 128 && (dim % 32) == 0) {
        constexpr int C = 16, VS = 32;
        const int chunks = (n + C - 1) / C;
        if (chunks <= 65535) {
            const size_t per = size_t(vh) * size_t(chunks);
            const size_t wneed = per * C * size_t(dim) * 2 + per * C * C + per * C;
            float * wbuf = pool.acquire_buf(dev, s, true, wneed);
            if (!wbuf) throw std::runtime_error("GDN WY: workspace unavailable or allocation forbidden during capture");
            float * U = wbuf, * W = U + per * C * size_t(dim);
            float * Mg = W + per * C * size_t(dim), * lg = Mg + per * C * C;
            const size_t wsm = (3 * size_t(C) * size_t(dim + 1) + 2 * size_t(C) * size_t(C + 1) + 3 * C) * sizeof(float);
            const size_t ssm = (size_t(VS) * size_t(dim + 1) + 3 * size_t(C) * size_t(dim + 1) +
                                size_t(C) * size_t(VS + 1) + size_t(C) * C + 2 * C) * sizeof(float);
            fn_gdn_wy_k<C><<<dim3(unsigned(vh), unsigned(chunks)), 256, wsm, s>>>(qkv, qk, gates, U, W, Mg, lg, kh, vh, dim, n, grouped);
            tqllm_hip::check_launch("fn_gdn_wy");
            fn_gdn_seq_k<C, VS><<<dim3(unsigned(vh), unsigned(dim / VS)), 256, ssm, s>>>(
                qk, U, W, Mg, lg, state, next, out, kh, vh, dim, n, chunks, state_f16, grouped);
            tqllm_hip::check_launch("fn_gdn_seq");
            return;
        }
    }

    const bool unified = gdn_device_integrated(dev);
    const int vpw = tqllm::flashnext::gdn_vpw(tqllm::device_caps().cc, unified, n);
    auto go = [&](auto pc) {
        constexpr int P = decltype(pc)::value;
        if (vpw == 2) fn_gdn_main_k<2, P><<<dim3(unsigned(vh), unsigned(dim / 8)), dim3(32, 4), 0, s>>>(qkv, qk, gates, state, next, out, kh, vh, dim, n, state_f16, grouped);
        else if (vpw == 4) fn_gdn_main_k<4, P><<<dim3(unsigned(vh), unsigned(dim / 16)), dim3(32, 4), 0, s>>>(qkv, qk, gates, state, next, out, kh, vh, dim, n, state_f16, grouped);
        else if (vpw == 8) fn_gdn_main_k<8, P><<<dim3(unsigned(vh), unsigned(dim / 32)), dim3(32, 4), 0, s>>>(qkv, qk, gates, state, next, out, kh, vh, dim, n, state_f16, grouped);
        else fn_gdn_main_k<1, P><<<dim3(unsigned(vh), unsigned(dim / 4)), dim3(32, 4), 0, s>>>(qkv, qk, gates, state, next, out, kh, vh, dim, n, state_f16, grouped);
    };
    if (dim == 128) go(std::integral_constant<int, 4>{});
    else go(std::integral_constant<int, 0>{});
    tqllm_hip::check_launch("fn_gdn_main");
}

void fn_gdn_multi(const float * qkv, const float * alpha, const float * beta, const float * neg_a, const float * bias,
                  const GdnSeqs & seqs, float * out, int kh, int vh, int dim, float eps, cudaStream_t s, bool grouped) {
    if (seqs.count <= 0 || seqs.count > GdnSeqs::kMax || kh <= 0 || vh <= 0 || (vh % kh) != 0 ||
        dim < 32 || dim > 256 || (dim % 32) != 0 || vh > 65535 ||
        !std::isfinite(eps) || eps <= 0.f || !qkv || !alpha || !beta || !neg_a || !bias || !out) {
        throw std::invalid_argument("Flash-Next GDN (multi): invalid shape, pointer or epsilon");
    }
    int64_t rows = 0;
    int nmax = 0;
    for (int q = 0; q < seqs.count; ++q) {
        if (seqs.n[q] <= 0 || int64_t(seqs.off[q]) != rows || !seqs.state[q] || !seqs.next[q]) {
            throw std::invalid_argument("Flash-Next GDN (multi): sequences must be contiguous, non-empty, with valid states");
        }
        rows += seqs.n[q];
        nmax = std::max(nmax, seqs.n[q]);
    }
    if (rows > std::numeric_limits<int>::max() ||
        (int64_t(2) * kh + vh) * dim * rows > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("Flash-Next GDN (multi): total rows overflow");
    }
    const int dev = gdn_current_device();
    auto & pool = gdn_ws_pool();
    const size_t need = size_t(rows) * 2 * size_t(kh) * size_t(dim) + size_t(rows) * size_t(vh) * 2;
    float * work = pool.acquire_buf(dev, s, false, need);
    if (!work) throw std::runtime_error("Flash-Next GDN: workspace unavailable or allocation forbidden during capture");
    pool.ensure_decode_reserve(dev, s);
    float * qk = work, * gates = work + size_t(rows) * 2 * size_t(kh) * size_t(dim);
    fn_gdn_prep_gates_k<<<dim3(unsigned(rows), unsigned(kh)), 32, 0, s>>>(qkv, qk, alpha, beta, neg_a, bias, gates, kh, vh, dim, eps);
    tqllm_hip::check_launch("fn_gdn_multi_prep");
    const bool unified = gdn_device_integrated(dev);
    const int vpw = tqllm::flashnext::gdn_vpw(tqllm::device_caps().cc, unified, nmax, true);
    const unsigned z = unsigned(seqs.count);
    auto go = [&](auto pc) {
        constexpr int P = decltype(pc)::value;
        if (vpw == 1) fn_gdn_main_multi_k<1, P><<<dim3(unsigned(vh), unsigned(dim / 4), z), dim3(32, 4), 0, s>>>(qkv, qk, gates, seqs, out, kh, vh, dim, grouped);
        else if (vpw == 2) fn_gdn_main_multi_k<2, P><<<dim3(unsigned(vh), unsigned(dim / 8), z), dim3(32, 4), 0, s>>>(qkv, qk, gates, seqs, out, kh, vh, dim, grouped);
        else if (vpw == 4) fn_gdn_main_multi_k<4, P><<<dim3(unsigned(vh), unsigned(dim / 16), z), dim3(32, 4), 0, s>>>(qkv, qk, gates, seqs, out, kh, vh, dim, grouped);
        else fn_gdn_main_multi_k<8, P><<<dim3(unsigned(vh), unsigned(dim / 32), z), dim3(32, 4), 0, s>>>(qkv, qk, gates, seqs, out, kh, vh, dim, grouped);
    };
    if (dim == 128) go(std::integral_constant<int, 4>{});
    else go(std::integral_constant<int, 0>{});
    tqllm_hip::check_launch("fn_gdn_multi");
}

void fn_gdn_tree(const float * qkv, const float * alpha, const float * beta, const float * neg_a, const float * bias,
                 const float * state, float * out, const int * d_par, float * qk_ws, float * gates_ws,
                 int kh, int vh, int dim, int n, float eps, cudaStream_t s, bool state_f16) {
    if (kh <= 0 || vh <= 0 || (vh % kh) != 0 || dim < 32 || dim > 256 || (dim % 32) != 0 || n <= 0 || n > kTreeMaxN ||
        !qkv || !alpha || !beta || !neg_a || !bias || !state || !out || !d_par || !qk_ws || !gates_ws ||
        !std::isfinite(eps) || eps <= 0.f) {
        throw std::invalid_argument("Flash-Next GDN tree: invalid shape, pointer or epsilon");
    }
    fn_gdn_prep_gates(qkv, alpha, beta, neg_a, bias, qk_ws, gates_ws, kh, vh, dim, n, eps, s);
    if (dim == 128) {
        fn_gdn_tree_main_k<4, 4><<<dim3(unsigned(vh), unsigned(dim / 16)), dim3(32, 4), 0, s>>>(qkv, qk_ws, gates_ws, state, out, d_par, kh, vh, dim, n, state_f16);
    } else {
        fn_gdn_tree_main_k<4, 0><<<dim3(unsigned(vh), unsigned(dim / 16)), dim3(32, 4), 0, s>>>(qkv, qk_ws, gates_ws, state, out, d_par, kh, vh, dim, n, state_f16);
    }
    tqllm_hip::check_launch("fn_gdn_tree");
}

}  // namespace tqllm_cuda
