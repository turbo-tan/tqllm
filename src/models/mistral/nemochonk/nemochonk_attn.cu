#include "nemochonk_kernels.cuh"
#include "common_kernels.cuh"
#include "radix_topk.cuh"
#include "device_caps.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace tqllm::nemochonk_cuda {
namespace {

using tqllm_cuda::common::float_to_sortable_u32;
using tqllm_cuda::common::radix_compact_threshold_256;
using tqllm_cuda::common::radix_reduce_bins_256;
using tqllm_cuda::common::radix_topk_threshold_11_11_10_256;
using tqllm_cuda::common::warp_sum;

void check_attn_launch(const char * what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemochonk: ") + what + ": " + cudaGetErrorString(e));
}

constexpr float kNegInf = -3.402823466e+38f;

__device__ __forceinline__ float max_nan(float a, float b) {
    return (isnan(a) || isnan(b)) ? NAN : fmaxf(a, b);
}

__device__ __forceinline__ float2 unpack_bf16x2(uint32_t raw) {
    return make_float2(__bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(raw & 0xFFFFu))),
                       __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(raw >> 16))));
}

__device__ __forceinline__ void rescale_mqa_head(float & m, float & l, float (&o)[8], float m_tile) {
    const float m_new = max_nan(m, m_tile);
    if (m_new != m || !isfinite(m_new) || isnan(l)) {
        const float a = (l > 0.0f || isnan(l) || isnan(m_new)) ? expf(m - m_new) : 0.0f;
        l *= a;
#pragma unroll
        for (int k = 0; k < 8; ++k) o[k] *= a;
        m = m_new;
    }
}

__global__ void dsa_kv_write_k(const float * __restrict__ k_in, const float * __restrict__ v_in,
                               const float * __restrict__ ik_in,
                               __nv_bfloat16 * __restrict__ k_cache, __nv_bfloat16 * __restrict__ v_cache,
                               __nv_bfloat16 * __restrict__ ik_cache, int head_dim, int idx_dim,
                               int pos, int n, const int * __restrict__ d_pos) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const int base_pos = d_pos ? *d_pos : pos;
    const size_t dst_pos = size_t(base_pos + t);
    if (d < head_dim) {
        k_cache[dst_pos * size_t(head_dim) + d] = __float2bfloat16_rn(k_in[size_t(t) * size_t(head_dim) + d]);
        v_cache[dst_pos * size_t(head_dim) + d] = __float2bfloat16_rn(v_in[size_t(t) * size_t(head_dim) + d]);
    }
    if (d < idx_dim) {
        ik_cache[dst_pos * size_t(idx_dim) + d] = __float2bfloat16_rn(ik_in[size_t(t) * size_t(idx_dim) + d]);
    }
}

// Generic 4-warp online softmax NoPE MQA kernel (supports arbitrary n_head and head_dim <= 512).
template <bool kSparse>
__global__ void dsa_mqa_k(const float * __restrict__ q, const __nv_bfloat16 * __restrict__ k_cache,
                          const __nv_bfloat16 * __restrict__ v_cache, const int * __restrict__ topk_ids,
                          float * __restrict__ out, int n_head, int head_dim, int pos, int top_k, float scale,
                          const int * __restrict__ d_pos) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;  // 0..31

    const int base_pos = d_pos ? *d_pos : pos;
    const int valid_len = base_pos + t + 1;
    const bool use_sparse = kSparse && (valid_len > top_k);
    const int n_sel = use_sparse ? top_k : valid_len;
    const int * sel_row = use_sparse ? (topk_ids + size_t(t) * size_t(top_k)) : nullptr;

    const float * qh = q + (size_t(t) * size_t(n_head) + size_t(h)) * size_t(head_dim);
    constexpr int kMaxRegs = 16;  // up to head_dim = 512

    // Fully unrolled compile-time indexing keeps q_reg / o_reg in registers (0 local stack spills).
    float q_reg[kMaxRegs];
    float o_reg[kMaxRegs];
#pragma unroll
    for (int i = 0; i < kMaxRegs; ++i) {
        const int d = i * 32 + lane;
        q_reg[i] = (d < head_dim) ? (qh[d] * scale) : 0.0f;
        o_reg[i] = 0.0f;
    }

    float m_w = -INFINITY;
    float l_w = 0.0f;

    for (int si = warp; si < n_sel; si += 4) {
        const int j = use_sparse ? sel_row[si] : si;
        if (j < 0) continue;
        const __nv_bfloat16 * kj = k_cache + size_t(j) * size_t(head_dim);
        const __nv_bfloat16 * vj = v_cache + size_t(j) * size_t(head_dim);

        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < kMaxRegs; ++i) {
            const int d = i * 32 + lane;
            if (d < head_dim) dot += q_reg[i] * __bfloat162float(kj[d]);
        }
        const float sc = warp_sum(dot);

        const float m_new = max_nan(m_w, sc);
        const float alpha = (l_w > 0.0f || isnan(l_w) || isnan(m_new)) ? expf(m_w - m_new) : 0.0f;
        const float p = (m_new == -INFINITY) ? 0.0f : expf(sc - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;

#pragma unroll
        for (int i = 0; i < kMaxRegs; ++i) {
            const int d = i * 32 + lane;
            if (d < head_dim) o_reg[i] = o_reg[i] * alpha + p * __bfloat162float(vj[d]);
        }
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    extern __shared__ float s_o[];  // [4 * head_dim]

    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
#pragma unroll
    for (int i = 0; i < kMaxRegs; ++i) {
        const int d = i * 32 + lane;
        if (d < head_dim) s_o[warp * head_dim + d] = o_reg[i];
    }
    __syncthreads();

    const bool any_nan = isnan(s_m[0]) || isnan(s_m[1]) || isnan(s_m[2]) || isnan(s_m[3]) ||
                         isnan(s_l[0]) || isnan(s_l[1]) || isnan(s_l[2]) || isnan(s_l[3]);
    float m_all = any_nan ? NAN : fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    auto warp_w = [m_all](float l, float m) -> float {
        return (l > 0.0f && m_all > -INFINITY) ? expf(m - m_all) : 0.0f;
    };
    const float w0 = warp_w(s_l[0], s_m[0]);
    const float w1 = warp_w(s_l[1], s_m[1]);
    const float w2 = warp_w(s_l[2], s_m[2]);
    const float w3 = warp_w(s_l[3], s_m[3]);
    const float denom = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
    const float inv_l = any_nan ? NAN : ((denom > 0.0f) ? (1.0f / denom) : 0.0f);

    float * oh = out + (size_t(t) * size_t(n_head) + size_t(h)) * size_t(head_dim);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const float v = w0 * s_o[0 * head_dim + d] + w1 * s_o[1 * head_dim + d] +
                        w2 * s_o[2 * head_dim + d] + w3 * s_o[3 * head_dim + d];
        oh[d] = any_nan ? NAN : (v * inv_l);
    }
}

// Shared-KV 16-head-group x 256-dim MQA with optional Split-K (NemoChonk Nano n_head=16 & Flash n_head=32).
// 8 warps (256 threads) per block: each warp handles 2 Q heads; 16 Q heads share one coalesced
// 8-key BF16 SMEM tile (16x less K/V global DRAM bandwidth than 1-block-per-head).
template <bool kSparse, bool kSplit>
__global__ void __launch_bounds__(256) dsa_mqa_16x256_k(
        const float * __restrict__ q, const __nv_bfloat16 * __restrict__ k_cache,
        const __nv_bfloat16 * __restrict__ v_cache, const int * __restrict__ topk_ids,
        float * __restrict__ out, float * __restrict__ split_buf,
        int n_head, int pos, int top_k, int splits, float scale, const int * __restrict__ d_pos) {
    const int sp = kSplit ? int(blockIdx.x) : 0;
    const int t = int(blockIdx.y);
    const int hg = kSplit ? int(blockIdx.z) : int(blockIdx.x);
    const int warp = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;  // 0..31

    const int base_pos = d_pos ? *d_pos : pos;
    const int valid_len = base_pos + t + 1;
    const bool use_sparse = kSparse && (valid_len > top_k);
    const int n_sel = use_sparse ? top_k : valid_len;
    const int * sel_row = use_sparse ? (topk_ids + size_t(t) * size_t(top_k)) : nullptr;

    const int chunk_k = kSplit ? ((n_sel + splits - 1) / splits) : n_sel;
    const int split_lo = sp * chunk_k;
    const int split_hi = min(n_sel, split_lo + chunk_k);

    const int h0 = hg * 16 + warp * 2;
    const int h1 = h0 + 1;
    const float * q0_p = q + (size_t(t) * size_t(n_head) + size_t(h0)) * 256u + lane * 8;
    const float * q1_p = q + (size_t(t) * size_t(n_head) + size_t(h1)) * 256u + lane * 8;

    const float4 q0a = *reinterpret_cast<const float4 *>(q0_p);
    const float4 q0b = *reinterpret_cast<const float4 *>(q0_p + 4);
    const float4 q1a = *reinterpret_cast<const float4 *>(q1_p);
    const float4 q1b = *reinterpret_cast<const float4 *>(q1_p + 4);

    const float q0[8] = {q0a.x * scale, q0a.y * scale, q0a.z * scale, q0a.w * scale,
                         q0b.x * scale, q0b.y * scale, q0b.z * scale, q0b.w * scale};
    const float q1[8] = {q1a.x * scale, q1a.y * scale, q1a.z * scale, q1a.w * scale,
                         q1b.x * scale, q1b.y * scale, q1b.z * scale, q1b.w * scale};

    float o0[8] = {};
    float o1[8] = {};
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    __shared__ __align__(16) __nv_bfloat16 s_k[8][256];
    __shared__ __align__(16) __nv_bfloat16 s_v[8][256];
    __shared__ int s_valid[8];

    for (int ti = split_lo; ti < split_hi; ti += 8) {
        const int idx = ti + warp;
        int j = -1;
        if (idx < split_hi) j = use_sparse ? sel_row[idx] : idx;
        if (j >= 0) {
            reinterpret_cast<uint4 *>(s_k[warp])[lane] =
                __ldg(reinterpret_cast<const uint4 *>(k_cache + size_t(j) * 256u) + lane);
            reinterpret_cast<uint4 *>(s_v[warp])[lane] =
                __ldg(reinterpret_cast<const uint4 *>(v_cache + size_t(j) * 256u) + lane);
            if (lane == 0) s_valid[warp] = 1;
        } else {
            if (lane == 0) s_valid[warp] = 0;
        }
        __syncthreads();

        // 8-key tile online softmax: computes all 8 scores before one shared max/rescale per tile,
        // cutting alpha-expf/rescale work 8x while staying bit-identical between n == 1 decode and n = 2..8 verify.
        float sc0[8], sc1[8];
        float m0_tile = -INFINITY, m1_tile = -INFINITY;
        bool any_valid = false;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (!s_valid[r]) continue;
            any_valid = true;
            const uint4 kr = reinterpret_cast<const uint4 *>(s_k[r])[lane];
            const float2 kf0 = unpack_bf16x2(kr.x);
            const float2 kf1 = unpack_bf16x2(kr.y);
            const float2 kf2 = unpack_bf16x2(kr.z);
            const float2 kf3 = unpack_bf16x2(kr.w);

            const float dot0 = q0[0] * kf0.x + q0[1] * kf0.y + q0[2] * kf1.x + q0[3] * kf1.y +
                               q0[4] * kf2.x + q0[5] * kf2.y + q0[6] * kf3.x + q0[7] * kf3.y;
            const float dot1 = q1[0] * kf0.x + q1[1] * kf0.y + q1[2] * kf1.x + q1[3] * kf1.y +
                               q1[4] * kf2.x + q1[5] * kf2.y + q1[6] * kf3.x + q1[7] * kf3.y;

            const float s0 = warp_sum(dot0);
            const float s1 = warp_sum(dot1);
            sc0[r] = s0;
            sc1[r] = s1;
            m0_tile = max_nan(m0_tile, s0);
            m1_tile = max_nan(m1_tile, s1);
        }

        if (any_valid) {
            rescale_mqa_head(m0, l0, o0, m0_tile);
            rescale_mqa_head(m1, l1, o1, m1_tile);

            float l0_tile = 0.0f, l1_tile = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (!s_valid[r]) continue;
                const float p0 = (m0 == -INFINITY) ? 0.0f : expf(sc0[r] - m0);
                const float p1 = (m1 == -INFINITY) ? 0.0f : expf(sc1[r] - m1);
                l0_tile += p0;
                l1_tile += p1;

                const uint4 vr = reinterpret_cast<const uint4 *>(s_v[r])[lane];
                const float2 vf0 = unpack_bf16x2(vr.x);
                const float2 vf1 = unpack_bf16x2(vr.y);
                const float2 vf2 = unpack_bf16x2(vr.z);
                const float2 vf3 = unpack_bf16x2(vr.w);

                o0[0] = fmaf(p0, vf0.x, o0[0]); o0[1] = fmaf(p0, vf0.y, o0[1]);
                o0[2] = fmaf(p0, vf1.x, o0[2]); o0[3] = fmaf(p0, vf1.y, o0[3]);
                o0[4] = fmaf(p0, vf2.x, o0[4]); o0[5] = fmaf(p0, vf2.y, o0[5]);
                o0[6] = fmaf(p0, vf3.x, o0[6]); o0[7] = fmaf(p0, vf3.y, o0[7]);

                o1[0] = fmaf(p1, vf0.x, o1[0]); o1[1] = fmaf(p1, vf0.y, o1[1]);
                o1[2] = fmaf(p1, vf1.x, o1[2]); o1[3] = fmaf(p1, vf1.y, o1[3]);
                o1[4] = fmaf(p1, vf2.x, o1[4]); o1[5] = fmaf(p1, vf2.y, o1[5]);
                o1[6] = fmaf(p1, vf3.x, o1[6]); o1[7] = fmaf(p1, vf3.y, o1[7]);
            }
            l0 += l0_tile;
            l1 += l1_tile;
        }
        __syncthreads();
    }

    if constexpr (!kSplit) {
        const bool nan0 = isnan(m0) || isnan(l0);
        const bool nan1 = isnan(m1) || isnan(l1);
        const float inv0 = nan0 ? NAN : ((l0 > 0.0f) ? (1.0f / l0) : 0.0f);
        const float inv1 = nan1 ? NAN : ((l1 > 0.0f) ? (1.0f / l1) : 0.0f);
        float * out0 = out + (size_t(t) * size_t(n_head) + size_t(h0)) * 256u + lane * 8;
        float * out1 = out + (size_t(t) * size_t(n_head) + size_t(h1)) * 256u + lane * 8;
        *reinterpret_cast<float4 *>(out0)     = make_float4(o0[0] * inv0, o0[1] * inv0, o0[2] * inv0, o0[3] * inv0);
        *reinterpret_cast<float4 *>(out0 + 4) = make_float4(o0[4] * inv0, o0[5] * inv0, o0[6] * inv0, o0[7] * inv0);
        *reinterpret_cast<float4 *>(out1)     = make_float4(o1[0] * inv1, o1[1] * inv1, o1[2] * inv1, o1[3] * inv1);
        *reinterpret_cast<float4 *>(out1 + 4) = make_float4(o1[4] * inv1, o1[5] * inv1, o1[6] * inv1, o1[7] * inv1);
    } else {
        float * dst0 = split_buf + ((size_t(t) * size_t(splits) + size_t(sp)) * size_t(n_head) + size_t(h0)) * size_t(kDsaMqaSplitStride);
        float * dst1 = split_buf + ((size_t(t) * size_t(splits) + size_t(sp)) * size_t(n_head) + size_t(h1)) * size_t(kDsaMqaSplitStride);
        *reinterpret_cast<float4 *>(dst0 + lane * 8)     = make_float4(o0[0], o0[1], o0[2], o0[3]);
        *reinterpret_cast<float4 *>(dst0 + lane * 8 + 4) = make_float4(o0[4], o0[5], o0[6], o0[7]);
        *reinterpret_cast<float4 *>(dst1 + lane * 8)     = make_float4(o1[0], o1[1], o1[2], o1[3]);
        *reinterpret_cast<float4 *>(dst1 + lane * 8 + 4) = make_float4(o1[4], o1[5], o1[6], o1[7]);
        if (lane == 0) {
            dst0[256] = m0; dst0[257] = l0;
            dst1[256] = m1; dst1[257] = l1;
        }
    }
}

__global__ void dsa_mqa_16x256_merge_k(const float * __restrict__ split_buf, float * __restrict__ out,
                                       int n_head, int splits) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;  // 0..255

    __shared__ float s_m[kDsaMqaMaxSplits];
    __shared__ float s_l[kDsaMqaMaxSplits];
    __shared__ float s_w[kDsaMqaMaxSplits];
    __shared__ float s_inv_l;
    __shared__ int s_any_nan;

    const size_t nh = size_t(n_head);
    const size_t t_base = size_t(t) * size_t(splits) * nh * size_t(kDsaMqaSplitStride);
    if (d < splits) {
        const float * sb = split_buf + t_base + (size_t(d) * nh + size_t(h)) * size_t(kDsaMqaSplitStride);
        s_m[d] = sb[256];
        s_l[d] = sb[257];
    }
    __syncthreads();

    if (d == 0) {
        bool any_nan = false;
        float m_all = -INFINITY;
        for (int sp = 0; sp < splits; ++sp) {
            if (isnan(s_m[sp]) || isnan(s_l[sp])) {
                any_nan = true;
            } else if (s_l[sp] > 0.0f) {
                m_all = fmaxf(m_all, s_m[sp]);
            }
        }
        float denom = 0.0f;
        for (int sp = 0; sp < splits; ++sp) {
            const float w = (!any_nan && s_l[sp] > 0.0f && m_all > -INFINITY) ? expf(s_m[sp] - m_all) : 0.0f;
            s_w[sp] = w;
            denom += s_l[sp] * w;
        }
        s_any_nan = any_nan ? 1 : 0;
        s_inv_l = any_nan ? NAN : ((denom > 0.0f) ? (1.0f / denom) : 0.0f);
    }
    __syncthreads();

    float acc = 0.0f;
    for (int sp = 0; sp < splits; ++sp) {
        const float w = s_w[sp];
        if (w != 0.0f) {
            const float * sb = split_buf + t_base + (size_t(sp) * nh + size_t(h)) * size_t(kDsaMqaSplitStride);
            acc += w * sb[d];
        }
    }
    out[(size_t(t) * nh + size_t(h)) * 256u + size_t(d)] = s_any_nan ? NAN : (acc * s_inv_l);
}

__device__ __forceinline__ void unpack_bf16x4(uint32_t raw0, uint32_t raw1, float2 & k0, float2 & k1) {
    k0 = unpack_bf16x2(raw0);
    k1 = unpack_bf16x2(raw1);
}

__device__ __forceinline__ float acc_f4(float acc, float4 qv, float2 k0, float2 k1) {
    acc = fmaf(qv.x, k0.x, acc);
    acc = fmaf(qv.y, k0.y, acc);
    acc = fmaf(qv.z, k1.x, acc);
    acc = fmaf(qv.w, k1.y, acc);
    return acc;
}

template <int kIdxH, int kU>
__device__ __forceinline__ void score_indexer_tok(
        const uint4 (&s_k)[16][128], const float * __restrict__ iq_t, const float * __restrict__ iw_t,
        float * __restrict__ score_row, uint32_t lane, uint32_t j_tile, uint32_t kc_base, uint32_t active_keys,
        int64_t max_j_t, float w_scale) {
    const float4 * iq4 = reinterpret_cast<const float4 *>(iq_t);
    float dot[kU][kIdxH] = {};
#pragma unroll 1
    for (int c = 0; c < 16; ++c) {
        uint4 raw[kU];
#pragma unroll
        for (int u = 0; u < kU; ++u) raw[u] = s_k[c][((kc_base + uint32_t(u)) * 32u + lane) ^ uint32_t(c)];

        float2 k0[kU], k1[kU];
#pragma unroll
        for (int u = 0; u < kU; ++u) unpack_bf16x4(raw[u].x, raw[u].y, k0[u], k1[u]);
#pragma unroll
        for (int h = 0; h < kIdxH; ++h) {
            const float4 q0 = __ldg(iq4 + h * 32 + c * 2);
#pragma unroll
            for (int u = 0; u < kU; ++u) dot[u][h] = acc_f4(dot[u][h], q0, k0[u], k1[u]);
        }
#pragma unroll
        for (int u = 0; u < kU; ++u) unpack_bf16x4(raw[u].z, raw[u].w, k0[u], k1[u]);
#pragma unroll
        for (int h = 0; h < kIdxH; ++h) {
            const float4 q1 = __ldg(iq4 + h * 32 + c * 2 + 1);
#pragma unroll
            for (int u = 0; u < kU; ++u) dot[u][h] = acc_f4(dot[u][h], q1, k0[u], k1[u]);
        }
    }

    float iw_s[kIdxH];
#pragma unroll
    for (int h = 0; h < kIdxH; ++h) iw_s[h] = __ldg(iw_t + h) * w_scale;

#pragma unroll
    for (int u = 0; u < kU; ++u) {
        const uint32_t j = j_tile + (kc_base + uint32_t(u)) * 32u + lane;
        if (j < active_keys) {
            float total = 0.0f;
#pragma unroll
            for (int h = 0; h < kIdxH; ++h) {
                if (dot[u][h] > 0.0f) total = fmaf(dot[u][h], iw_s[h], total);
            }
            score_row[size_t(j)] = (int64_t(j) <= max_j_t) ? total : kNegInf;
        }
    }
}

__device__ __forceinline__ void fill_indexer_tail_neginf(
        float * __restrict__ scores_buf, int t0, int nt, int seq_len, uint32_t active_keys, uint32_t tid) {
    const int64_t tail_n = int64_t(seq_len) - int64_t(active_keys);
    if (tail_n > 0) {
        const int64_t stride = int64_t(gridDim.x) * 128;
        for (int t = 0; t < nt; ++t) {
            float * row = scores_buf + size_t(t0 + t) * size_t(seq_len) + size_t(active_keys);
            for (int64_t j = int64_t(blockIdx.x) * 128 + int64_t(tid); j < tail_n; j += stride) {
                row[size_t(j)] = kNegInf;
            }
        }
    }
}

// Lightweight single-token (n == 1) zero-shuffle persistent indexer scoring (NemoChonk Nano kIdxH=4 & Flash kIdxH=8).
// Uses warp-private 8 KiB uint4[16][32] SMEM tiles (16 KiB/CTA, 0 CTA barriers) and the exact same c = 0..15
// unpack_bf16x4 + acc_f4 FMA chain as dsa_indexer_scores_128_k so n == 1 and n = 2..8 are bit-identical.
template <int kIdxH>
__global__ void __launch_bounds__(64) dsa_indexer_scores_128_n1_k(
        const float * __restrict__ iq, const float * __restrict__ iw,
        const __nv_bfloat16 * __restrict__ ik_cache, float * __restrict__ scores_buf,
        int pos, int seq_len, const int * __restrict__ d_pos) {
    constexpr uint32_t kWarps = 2u;
    constexpr uint32_t kTileKeys = kWarps * 32u;  // 64 keys per CTA step
    const uint32_t tid = uint32_t(threadIdx.x);
    const uint32_t warp = tid >> 5;  // 0..1
    const uint32_t lane = tid & 31u;  // 0..31

    __shared__ __align__(16) uint4 s_k[kWarps][16][32];  // 16 KiB exact (8 KiB/warp, 0 bank conflicts on 128-bit R/W)

    const int64_t base_pos = int64_t(d_pos ? *d_pos : pos);
    const int64_t active_64 = base_pos + 1;
    const uint32_t active_keys =
        (active_64 <= 0) ? 0u : ((active_64 < int64_t(seq_len)) ? uint32_t(active_64) : uint32_t(seq_len));
    const uint32_t active_tiles = (active_keys > 0u) ? (1u + (active_keys - 1u) / kTileKeys) : 0u;

    const float w_scale = rsqrtf(float(kIdxH * 128));
    const float4 * iq4 = reinterpret_cast<const float4 *>(iq);
    float iw_s[kIdxH];
#pragma unroll
    for (int h = 0; h < kIdxH; ++h) iw_s[h] = __ldg(iw + h) * w_scale;

    const uint32_t k_half = lane >> 4;  // 0..1
    const uint32_t col8 = lane & 15u;   // 0..15

    for (uint32_t tile = uint32_t(blockIdx.x); tile < active_tiles; tile += uint32_t(gridDim.x)) {
        const uint32_t j0 = tile * kTileKeys + warp * 32u;
        if (j0 >= active_keys) break;

        if (j0 + 32u <= active_keys) {
#pragma unroll 4
            for (uint32_t rk = 0u; rk < 16u; ++rk) {
                const uint32_t k_loc = rk + k_half * 16u;
                s_k[warp][col8][k_loc ^ col8] =
                    __ldg(reinterpret_cast<const uint4 *>(ik_cache + size_t(j0 + k_loc) * 128u) + col8);
            }
        } else {
            for (uint32_t rk = 0u; rk < 16u; ++rk) {
                const uint32_t k_loc = rk + k_half * 16u;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (j0 + k_loc < active_keys) {
                    v = __ldg(reinterpret_cast<const uint4 *>(ik_cache + size_t(j0 + k_loc) * 128u) + col8);
                }
                s_k[warp][col8][k_loc ^ col8] = v;
            }
        }
        __syncwarp();

        float dot[kIdxH] = {};
#pragma unroll 1
        for (int c = 0; c < 16; ++c) {
            const uint4 raw = s_k[warp][c][lane ^ uint32_t(c)];
            float2 k0, k1;
            unpack_bf16x4(raw.x, raw.y, k0, k1);
#pragma unroll
            for (int h = 0; h < kIdxH; ++h) {
                const float4 q0 = __ldg(iq4 + h * 32 + c * 2);
                dot[h] = acc_f4(dot[h], q0, k0, k1);
            }
            unpack_bf16x4(raw.z, raw.w, k0, k1);
#pragma unroll
            for (int h = 0; h < kIdxH; ++h) {
                const float4 q1 = __ldg(iq4 + h * 32 + c * 2 + 1);
                dot[h] = acc_f4(dot[h], q1, k0, k1);
            }
        }
        const uint32_t j = j0 + lane;
        if (j < active_keys) {
            float total = 0.0f;
#pragma unroll
            for (int h = 0; h < kIdxH; ++h) {
                if (dot[h] > 0.0f) total = fmaf(dot[h], iw_s[h], total);
            }
            scores_buf[size_t(j)] = total;
        }
        __syncwarp();
    }

    const int64_t tail_n = int64_t(seq_len) - int64_t(active_keys);
    if (tail_n > 0) {
        float * row = scores_buf + size_t(active_keys);
        const int64_t stride = int64_t(gridDim.x) * int64_t(kTileKeys);
        for (int64_t j = int64_t(blockIdx.x) * int64_t(kTileKeys) + int64_t(tid); j < tail_n; j += stride) {
            row[size_t(j)] = kNegInf;
        }
    }
}

template <int kIdxH>
__device__ __forceinline__ void store_indexer_scores_u2(
        const float (&dot)[2][kIdxH], const float * __restrict__ iw, float * __restrict__ scores_buf,
        uint32_t j_base, uint32_t active_keys, int tok, int base_pos, int seq_len) {
    const float w_scale = rsqrtf(float(kIdxH * 128));
    const float * iw_t = iw + size_t(tok) * size_t(kIdxH);
    float * score_row = scores_buf + size_t(tok) * size_t(seq_len);
    const int64_t max_j_t = int64_t(base_pos) + int64_t(tok);
    float iw_s[kIdxH];
#pragma unroll
    for (int h = 0; h < kIdxH; ++h) iw_s[h] = __ldg(iw_t + h) * w_scale;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const uint32_t j = j_base + uint32_t(u) * 32u;
        if (j < active_keys) {
            float total = 0.0f;
#pragma unroll
            for (int h = 0; h < kIdxH; ++h) {
                if (dot[u][h] > 0.0f) total = fmaf(dot[u][h], iw_s[h], total);
            }
            score_row[size_t(j)] = (int64_t(j) <= max_j_t) ? total : kNegInf;
        }
    }
}

// Two-token (n == 2, MTP=1 decode) 16 KiB half-striped persistent indexer scoring.
// Stages each 128-key tile in two 128B cache-line halves (uint2[16][128], 16 KiB -> 2x occupancy vs 32 KiB,
// 0 bank conflicts on 64-bit R/W) with wave-uniform token branching so query loads stay scalar/uniform (bit-exact with n == 1).
template <int kIdxH>
__global__ void __launch_bounds__(128) dsa_indexer_scores_128_n2_k(
        const float * __restrict__ iq, const float * __restrict__ iw,
        const __nv_bfloat16 * __restrict__ ik_cache, float * __restrict__ scores_buf,
        int pos, int seq_len, const int * __restrict__ d_pos) {
    constexpr uint32_t kTileKeys = 128u;
    const int base_pos = d_pos ? *d_pos : pos;
    const uint32_t tid = uint32_t(threadIdx.x);
    const uint32_t warp = tid >> 5;   // 0..3 (warps 0..1 -> token 0, warps 2..3 -> token 1)
    const uint32_t lane = tid & 31u;  // 0..31

    __shared__ __align__(16) uint2 s_k[16][128];  // 16 KiB exact (0 bank conflicts on 64-bit R/W)

    const int64_t max_j_tile = int64_t(base_pos) + 1;
    const uint32_t active_keys =
        (max_j_tile < 0) ? 0u : ((max_j_tile + 1 < int64_t(seq_len)) ? uint32_t(max_j_tile + 1) : uint32_t(seq_len));
    const uint32_t active_tiles = (active_keys > 0u) ? (1u + (active_keys - 1u) / kTileKeys) : 0u;

    const uint32_t r0 = tid >> 3;     // 0..15 (16 keys per load pass)
    const uint32_t col8 = tid & 7u;   // 0..7 (8 uint4 = 128B cache line per half)
    const uint32_t swz_w = col8 << 1;
    const uint32_t kc = (warp & 1u) * 2u;

    for (uint32_t tile = uint32_t(blockIdx.x); tile < active_tiles; tile += uint32_t(gridDim.x)) {
        const uint32_t j_tile = tile * kTileKeys;
        const bool full_tile = (j_tile + kTileKeys <= active_keys);
        float dot[2][kIdxH] = {};

        for (int ch = 0; ch < 2; ++ch) {
            const uint32_t c_base = uint32_t(ch * 8);
            if (full_tile) {
#pragma unroll 4
                for (uint32_t rk = 0u; rk < 8u; ++rk) {
                    const uint32_t k_loc = rk * 16u + r0;
                    const uint4 v =
                        __ldg(reinterpret_cast<const uint4 *>(ik_cache + size_t(j_tile + k_loc) * 128u) + (c_base + col8));
                    s_k[swz_w][k_loc ^ swz_w] = make_uint2(v.x, v.y);
                    s_k[swz_w + 1u][k_loc ^ swz_w] = make_uint2(v.z, v.w);
                }
            } else {
                for (uint32_t rk = 0u; rk < 8u; ++rk) {
                    const uint32_t k_loc = rk * 16u + r0;
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (j_tile + k_loc < active_keys) {
                        v = __ldg(reinterpret_cast<const uint4 *>(ik_cache + size_t(j_tile + k_loc) * 128u) + (c_base + col8));
                    }
                    s_k[swz_w][k_loc ^ swz_w] = make_uint2(v.x, v.y);
                    s_k[swz_w + 1u][k_loc ^ swz_w] = make_uint2(v.z, v.w);
                }
            }
            __syncthreads();

            auto step_half = [&](const float4 * iq4) {
#pragma unroll 1
                for (int c = 0; c < 16; ++c) {
                    const uint32_t swz = uint32_t(c) & ~1u;
                    const uint2 r0v = s_k[c][(kc * 32u + lane) ^ swz];
                    const uint2 r1v = s_k[c][((kc + 1u) * 32u + lane) ^ swz];
                    float2 k0a, k1a, k0b, k1b;
                    unpack_bf16x4(r0v.x, r0v.y, k0a, k1a);
                    unpack_bf16x4(r1v.x, r1v.y, k0b, k1b);
                    const int cg = ch * 16 + c;
#pragma unroll
                    for (int h = 0; h < kIdxH; ++h) {
                        const float4 qv = __ldg(iq4 + h * 32 + cg);
                        dot[0][h] = acc_f4(dot[0][h], qv, k0a, k1a);
                        dot[1][h] = acc_f4(dot[1][h], qv, k0b, k1b);
                    }
                }
            };
            if (warp < 2u) step_half(reinterpret_cast<const float4 *>(iq));
            else step_half(reinterpret_cast<const float4 *>(iq + size_t(kIdxH * 128)));
            __syncthreads();
        }

        const uint32_t j_base = j_tile + kc * 32u + lane;
        if (warp < 2u) store_indexer_scores_u2<kIdxH>(dot, iw, scores_buf, j_base, active_keys, 0, base_pos, seq_len);
        else store_indexer_scores_u2<kIdxH>(dot, iw, scores_buf, j_base, active_keys, 1, base_pos, seq_len);
    }

    fill_indexer_tail_neginf(scores_buf, 0, 2, seq_len, active_keys, tid);
}

template <int kIdxH>
__device__ __forceinline__ void score_indexer_tok_n34(
        const uint2 (&s_k)[32][64], const float * __restrict__ iq, const float * __restrict__ iw,
        float * __restrict__ scores_buf, uint32_t lane, uint32_t j_tile, uint32_t active_keys,
        int tok, int base_pos, int seq_len) {
    const float4 * iq4 = reinterpret_cast<const float4 *>(iq + size_t(tok) * size_t(kIdxH * 128));
    float dot[2][kIdxH] = {};
#pragma unroll 1
    for (int c = 0; c < 32; ++c) {
        const uint32_t swz = uint32_t(c >> 1);
        uint2 raw[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) raw[u] = s_k[c][(uint32_t(u) * 32u + lane) ^ swz];
        float2 k0[2], k1[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) unpack_bf16x4(raw[u].x, raw[u].y, k0[u], k1[u]);
#pragma unroll
        for (int h = 0; h < kIdxH; ++h) {
            const float4 qv = __ldg(iq4 + h * 32 + c);
#pragma unroll
            for (int u = 0; u < 2; ++u) dot[u][h] = acc_f4(dot[u][h], qv, k0[u], k1[u]);
        }
    }
    store_indexer_scores_u2<kIdxH>(dot, iw, scores_buf, j_tile + lane, active_keys, tok, base_pos, seq_len);
}

// Small-batch (n in {3, 4}) 64-key 16 KiB single-pass kU=2 persistent indexer scoring.
// Each warp scores one token across all 64 keys with wave-uniform token branching (0 extra passes at n == 3,
// half the SMEM/VGPR footprint of dsa_indexer_scores_128_k, bit-exact with n == 1).
template <int kIdxH>
__global__ void __launch_bounds__(128) dsa_indexer_scores_128_n34_k(
        const float * __restrict__ iq, const float * __restrict__ iw,
        const __nv_bfloat16 * __restrict__ ik_cache, float * __restrict__ scores_buf,
        int pos, int n, int seq_len, const int * __restrict__ d_pos) {
    constexpr uint32_t kTileKeys = 64u;
    const int base_pos = d_pos ? *d_pos : pos;
    const uint32_t tid = uint32_t(threadIdx.x);
    const uint32_t warp = tid >> 5;   // 0..3 -> token 0..3
    const uint32_t lane = tid & 31u;  // 0..31

    __shared__ __align__(16) uint2 s_k[32][64];  // 16 KiB exact (0 bank conflicts on 64-bit R/W)

    const int64_t max_j_tile = int64_t(base_pos) + int64_t(n - 1);
    const uint32_t active_keys =
        (max_j_tile < 0) ? 0u : ((max_j_tile + 1 < int64_t(seq_len)) ? uint32_t(max_j_tile + 1) : uint32_t(seq_len));
    const uint32_t active_tiles = (active_keys > 0u) ? (1u + (active_keys - 1u) / kTileKeys) : 0u;

    const uint32_t r0 = tid >> 4;     // 0..7 (8 keys per load pass)
    const uint32_t col8 = tid & 15u;  // 0..15

    for (uint32_t tile = uint32_t(blockIdx.x); tile < active_tiles; tile += uint32_t(gridDim.x)) {
        const uint32_t j_tile = tile * kTileKeys;
        if (j_tile + kTileKeys <= active_keys) {
#pragma unroll 4
            for (uint32_t rk = 0u; rk < 8u; ++rk) {
                const uint32_t k_loc = rk * 8u + r0;
                const uint4 v =
                    __ldg(reinterpret_cast<const uint4 *>(ik_cache + size_t(j_tile + k_loc) * 128u) + col8);
                s_k[col8 * 2u][k_loc ^ col8] = make_uint2(v.x, v.y);
                s_k[col8 * 2u + 1u][k_loc ^ col8] = make_uint2(v.z, v.w);
            }
        } else {
            for (uint32_t rk = 0u; rk < 8u; ++rk) {
                const uint32_t k_loc = rk * 8u + r0;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (j_tile + k_loc < active_keys) {
                    v = __ldg(reinterpret_cast<const uint4 *>(ik_cache + size_t(j_tile + k_loc) * 128u) + col8);
                }
                s_k[col8 * 2u][k_loc ^ col8] = make_uint2(v.x, v.y);
                s_k[col8 * 2u + 1u][k_loc ^ col8] = make_uint2(v.z, v.w);
            }
        }
        __syncthreads();

        auto score_tok = [&](int tok) {
            score_indexer_tok_n34<kIdxH>(s_k, iq, iw, scores_buf, lane, j_tile, active_keys, tok, base_pos, seq_len);
        };
        if (warp == 0u) score_tok(0);
        else if (warp == 1u) score_tok(1);
        else if (warp == 2u) score_tok(2);
        else if (n == 4) score_tok(3);
        __syncthreads();
    }

    fill_indexer_tail_neginf(scores_buf, 0, n, seq_len, active_keys, tid);
}

// Zero-shuffle 128-key shared-tile persistent indexer scoring for NemoChonk Nano (kIdxH=4) & Flash (kIdxH=8).
// 4 warps cooperatively transpose 128 BF16 ik_cache rows via coalesced uint4 loads into a bank-conflict-free
// XOR-swizzled 32 KiB uint4[16][128] SMEM tile (STS.128 / LDS.128), then reuse each uniform float4 iq broadcast
// across up to 4 keys per lane (0 warp shuffles, 100% warp utilization for all nt = 1..8). Every kU in {1, 2, 4}
// executes the exact same c = 0..15 unpack_bf16x4 + acc_f4 FMA chain, guaranteeing bit-identical scores to n == 1.
template <int kIdxH, int kTileT>
__global__ void __launch_bounds__(128) dsa_indexer_scores_128_k(
        const float * __restrict__ iq, const float * __restrict__ iw,
        const __nv_bfloat16 * __restrict__ ik_cache, float * __restrict__ scores_buf,
        int pos, int n, int seq_len, const int * __restrict__ d_pos) {
    constexpr uint32_t kTileKeys = 128u;

    const int64_t base_pos = int64_t(d_pos ? *d_pos : pos);
    const int t0 = int(blockIdx.y) * kTileT;
    const int nt = min(kTileT, n - t0);
    const uint32_t tid = uint32_t(threadIdx.x);
    const uint32_t warp = tid >> 5;   // 0..3
    const uint32_t lane = tid & 31u;  // 0..31

    __shared__ __align__(16) uint4 s_k[16][128];  // 32 KiB exact (0 bank conflicts on 128-bit R/W)

    const float w_scale = rsqrtf(float(kIdxH * 128));
    const float * iq_base = iq + size_t(t0) * size_t(kIdxH * 128);
    const float * iw_base = iw + size_t(t0) * size_t(kIdxH);

    const int64_t max_j_tile = base_pos + int64_t(t0 + nt - 1);
    const uint32_t active_keys =
        (max_j_tile < 0) ? 0u : ((max_j_tile + 1 < int64_t(seq_len)) ? uint32_t(max_j_tile + 1) : uint32_t(seq_len));
    const uint32_t active_tiles = (active_keys > 0u) ? (1u + (active_keys - 1u) / kTileKeys) : 0u;

    const uint32_t r0 = tid >> 4;     // 0..7 (8 keys per load pass)
    const uint32_t col8 = tid & 15u;  // 0..15 (8 BF16 = 16 B per lane -> 16 lanes = 1 full 256 B key)

    for (uint32_t tile = uint32_t(blockIdx.x); tile < active_tiles; tile += uint32_t(gridDim.x)) {
        const uint32_t j_tile = tile * kTileKeys;
        if (j_tile + kTileKeys <= active_keys) {
#pragma unroll 4
            for (uint32_t rk = 0u; rk < 16u; ++rk) {
                const uint32_t k_loc = rk * 8u + r0;
                s_k[col8][k_loc ^ col8] =
                    __ldg(reinterpret_cast<const uint4 *>(ik_cache + size_t(j_tile + k_loc) * 128u) + col8);
            }
        } else {
            for (uint32_t rk = 0u; rk < 16u; ++rk) {
                const uint32_t k_loc = rk * 8u + r0;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (j_tile + k_loc < active_keys) {
                    v = __ldg(reinterpret_cast<const uint4 *>(ik_cache + size_t(j_tile + k_loc) * 128u) + col8);
                }
                s_k[col8][k_loc ^ col8] = v;
            }
        }
        __syncthreads();

        int tb = 0;
        for (; tb + 4 <= nt; tb += 4) {
            const int lt = tb + int(warp);
            score_indexer_tok<kIdxH, 4>(
                s_k, iq_base + size_t(lt) * size_t(kIdxH * 128), iw_base + size_t(lt) * size_t(kIdxH),
                scores_buf + size_t(t0 + lt) * size_t(seq_len), lane, j_tile, 0u, active_keys,
                base_pos + int64_t(t0 + lt), w_scale);
        }
        const int rem = nt - tb;
        if (rem >= 2) {
            const int lt = tb + int(warp >> 1);
            const uint32_t kc = (warp & 1u) * 2u;
            score_indexer_tok<kIdxH, 2>(
                s_k, iq_base + size_t(lt) * size_t(kIdxH * 128), iw_base + size_t(lt) * size_t(kIdxH),
                scores_buf + size_t(t0 + lt) * size_t(seq_len), lane, j_tile, kc, active_keys,
                base_pos + int64_t(t0 + lt), w_scale);
            tb += 2;
        }
        if (tb < nt) {
            const int lt = tb;
            score_indexer_tok<kIdxH, 1>(
                s_k, iq_base + size_t(lt) * size_t(kIdxH * 128), iw_base + size_t(lt) * size_t(kIdxH),
                scores_buf + size_t(t0 + lt) * size_t(seq_len), lane, j_tile, warp, active_keys,
                base_pos + int64_t(t0 + lt), w_scale);
        }
        __syncthreads();
    }

    fill_indexer_tail_neginf(scores_buf, t0, nt, seq_len, active_keys, tid);
}

// Alignment-safe fallback for idx_dim == 128 (idx_n_head in {4, 8}) matching the exact sequential d = 0..127
// fmaf accumulation order of dsa_indexer_scores_128[_n1]_k so mixed-alignment calls stay bit-identical.
__global__ void dsa_indexer_scores_128_unaligned_k(
        const float * __restrict__ iq, const float * __restrict__ iw,
        const __nv_bfloat16 * __restrict__ ik_cache, float * __restrict__ scores_buf,
        int idx_n_head, int pos, int seq_len, const int * __restrict__ d_pos) {
    const int64_t j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int t = int(blockIdx.y);
    if (j >= int64_t(seq_len)) return;
    const int64_t max_j = int64_t(d_pos ? *d_pos : pos) + int64_t(t);
    float * out = scores_buf + size_t(t) * size_t(seq_len) + size_t(j);
    if (j > max_j) {
        *out = kNegInf;
        return;
    }
    const float w_scale = (idx_n_head == 4) ? rsqrtf(512.0f) : rsqrtf(1024.0f);
    const __nv_bfloat16 * kj = ik_cache + size_t(j) * 128u;
    const float * iq_t = iq + size_t(t) * size_t(idx_n_head * 128);
    const float * iw_t = iw + size_t(t) * size_t(idx_n_head);
    float total = 0.0f;
    for (int h = 0; h < idx_n_head; ++h) {
        const float * qh = iq_t + size_t(h) * 128u;
        float acc = 0.0f;
        for (int d = 0; d < 128; ++d) acc = fmaf(qh[d], __bfloat162float(kj[d]), acc);
        if (acc > 0.0f) total = fmaf(acc, iw_t[h] * w_scale, total);
    }
    *out = total;
}

// Coalesced warp-per-key generic indexer scoring for arbitrary (idx_n_head, idx_dim <= 512).
__global__ void dsa_indexer_scores_generic_k(const float * __restrict__ iq, const float * __restrict__ iw,
                                             const __nv_bfloat16 * __restrict__ ik_cache, float * __restrict__ scores_buf,
                                             int idx_n_head, int idx_dim, int pos, int seq_len,
                                             const int * __restrict__ d_pos) {
    const int base_pos = d_pos ? *d_pos : pos;
    const int t = int(blockIdx.y);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int j = int(blockIdx.x) * 4 + warp;

    extern __shared__ float sh[];
    float * s_iq = sh;                                // [idx_n_head * idx_dim]
    float * s_iw = s_iq + idx_n_head * idx_dim;       // [idx_n_head]

    const float * iq_t = iq + size_t(t) * size_t(idx_n_head) * size_t(idx_dim);
    const float * iw_t = iw + size_t(t) * size_t(idx_n_head);
    const float w_scale = rsqrtf(float(idx_n_head * idx_dim));
    const int q_elems = idx_n_head * idx_dim;
    for (int i = threadIdx.x; i < q_elems; i += blockDim.x) s_iq[i] = iq_t[i];
    for (int h = threadIdx.x; h < idx_n_head; h += blockDim.x) s_iw[h] = iw_t[h] * w_scale;
    __syncthreads();

    if (j >= seq_len) return;
    if (j > base_pos + t) {
        if (lane == 0) scores_buf[size_t(t) * size_t(seq_len) + size_t(j)] = kNegInf;
        return;
    }

    const __nv_bfloat16 * ik_j = ik_cache + size_t(j) * size_t(idx_dim);
    float kv[16];
    int ne = 0;
    for (int d = lane; d < idx_dim && ne < 16; d += 32, ++ne) kv[ne] = __bfloat162float(ik_j[d]);

    float total = 0.0f;
    for (int h = 0; h < idx_n_head; ++h) {
        const float * qh = s_iq + h * idx_dim;
        float dot = 0.0f;
        int e = 0;
        for (int d = lane; d < idx_dim && e < 16; d += 32, ++e) dot += qh[d] * kv[e];
        for (int d = lane + 16 * 32; d < idx_dim; d += 32) dot += qh[d] * __bfloat162float(ik_j[d]);
        dot = warp_sum(dot);
        if (lane == 0 && dot > 0.0f) total += dot * s_iw[h];
    }
    if (lane == 0) scores_buf[size_t(t) * size_t(seq_len) + size_t(j)] = total;
}

// Complete 1-block 3-pass (11, 11, 10)-bit radix top-K + ascending-index selection for float scores (256 threads).
__device__ __forceinline__ void radix_select_topk_1b_256(const float * __restrict__ sc,
                                                         int valid, int top_k,
                                                         int * __restrict__ out_row,
                                                         uint32_t * hist2048, uint32_t * warp_tot,
                                                         uint32_t & s_pref, uint32_t & s_rem) {
    if (top_k <= 0) return;
    const int tx = int(threadIdx.x);
    if (valid <= top_k) {
        for (int i = tx; i < top_k; i += 256) out_row[i] = (i < valid) ? i : -1;
        return;
    }
    struct FloatKey {
        const float * p;
        __device__ __forceinline__ uint32_t operator()(int j) const { return float_to_sortable_u32<true>(p[j]); }
        __device__ __forceinline__ uint32_t operator()(int j, bool &, int &) const {
            return float_to_sortable_u32<true>(p[j]);
        }
    };
    struct RowEmit {
        int * out;
        int cap;
        __device__ __forceinline__ void operator()(uint32_t dst, int j) const {
            if (int(dst) < cap) out[dst] = j;
        }
    };
    const FloatKey kf{sc};
    radix_topk_threshold_11_11_10_256(valid, top_k, hist2048, warp_tot, s_pref, s_rem, kf);
    radix_compact_threshold_256(0, valid, s_pref, s_rem, warp_tot, kf, RowEmit{out_row, top_k});
}

// Fast single-block 3-pass (11, 11, 10)-bit radix threshold + single-pass warp-ballot compaction.
// Produces exact ascending key indices matching std::stable_sort tie-breaking.
__global__ void __launch_bounds__(256) dsa_select_topk_1b_k(const float * __restrict__ scores_buf,
                                                            int * __restrict__ topk_ids,
                                                            int pos, int seq_len, int top_k,
                                                            const int * __restrict__ d_pos) {
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t warp_tot[8];
    __shared__ uint32_t s_pref;
    __shared__ uint32_t s_rem;
    const int t = blockIdx.x;
    const int valid = (d_pos ? *d_pos : pos) + t + 1;
    radix_select_topk_1b_256(scores_buf + size_t(t) * size_t(seq_len),
                             valid, top_k, topk_ids + size_t(t) * size_t(top_k),
                             hist, warp_tot, s_pref, s_rem);
}

// ---- Multi-block parallel 3-pass (11, 11, 10)-bit radix top-K for long contexts (seq_len > 16384) ----
// Scratch layout per token t (stride = kDsaTopkScratchStride = 2116 uint32_t):
//   [0..2047]      : g_hist
//   [2048..2049]   : meta[0] = prefix_val / thresh, meta[1] = rem_k / eq_take
//   [2052..2083]   : blk_gt[32]
//   [2084..2115]   : blk_eq[32]

__global__ void dsa_topk_zero_hist_k(uint32_t * __restrict__ scratch) {
    const int t = blockIdx.x;
    uint32_t * g_hist = scratch + size_t(t) * size_t(kDsaTopkScratchStride);
    for (int i = threadIdx.x; i < 2048; i += 256) g_hist[i] = 0u;
}

template <int kPass>
__global__ void __launch_bounds__(256) dsa_topk_mb_hist_k(const float * __restrict__ scores_buf,
                                                          uint32_t * __restrict__ scratch,
                                                          int pos, int seq_len, const int * __restrict__ d_pos) {
    constexpr int kShift = (kPass == 0) ? 21 : (kPass == 1) ? 10 : 0;
    constexpr int kNbins = (kPass == 2) ? 1024 : 2048;
    constexpr uint32_t kBinMask = uint32_t(kNbins - 1);
    constexpr uint32_t kPrevMask = (kPass == 0) ? 0u : (kPass == 1) ? 0xffe00000u : 0xfffffc00u;

    const int b = blockIdx.x;
    const int t = blockIdx.y;
    const int tx = threadIdx.x;
    const int valid = (d_pos ? *d_pos : pos) + t + 1;
    const int chunk_sz = (valid + kDsaTopkBlocks - 1) / kDsaTopkBlocks;
    const int b_lo = b * chunk_sz;
    const int b_hi = min(valid, b_lo + chunk_sz);

    uint32_t * base = scratch + size_t(t) * size_t(kDsaTopkScratchStride);
    uint32_t * g_hist = base;
    const uint32_t cur_pref = (kPass == 0) ? 0u : base[2048];

    __shared__ uint32_t sh_hist[kNbins];
    for (int i = tx; i < kNbins; i += 256) sh_hist[i] = 0u;
    __syncthreads();

    const float * sc = scores_buf + size_t(t) * size_t(seq_len);
    for (int j = b_lo + tx; j < b_hi; j += 256) {
        const uint32_t key = float_to_sortable_u32<true>(sc[j]);
        if constexpr (kPass == 0) {
            atomicAdd(&sh_hist[(key >> kShift) & kBinMask], 1u);
        } else {
            if ((key & kPrevMask) == cur_pref) atomicAdd(&sh_hist[(key >> kShift) & kBinMask], 1u);
        }
    }
    __syncthreads();

    for (int i = tx; i < kNbins; i += 256) {
        const uint32_t c = sh_hist[i];
        if (c) atomicAdd(&g_hist[i], c);
    }
}

template <int kPass>
__global__ void __launch_bounds__(256) dsa_topk_mb_reduce_k(uint32_t * __restrict__ scratch, int top_k) {
    constexpr int kShift = (kPass == 0) ? 21 : (kPass == 1) ? 10 : 0;
    constexpr int kNbins = (kPass == 2) ? 1024 : 2048;

    const int t = blockIdx.x;
    const int tx = threadIdx.x;
    uint32_t * base = scratch + size_t(t) * size_t(kDsaTopkScratchStride);
    uint32_t * g_hist = base;
    uint32_t * meta = base + 2048;

    __shared__ uint32_t warp_tot[8];
    const uint32_t cur_pref = (kPass == 0) ? 0u : meta[0];
    const uint32_t cur_rem = (kPass == 0) ? uint32_t(top_k) : meta[1];

    radix_reduce_bins_256<kShift, kNbins>(g_hist, cur_pref, cur_rem, warp_tot, meta[0], meta[1]);
    __syncthreads();

    // Zero g_hist in place for the next pass (pass 0 -> 2048, pass 1 -> 1024).
    if constexpr (kPass == 0) {
        for (int i = tx; i < 2048; i += 256) g_hist[i] = 0u;
    } else if constexpr (kPass == 1) {
        for (int i = tx; i < 1024; i += 256) g_hist[i] = 0u;
    }
}

__global__ void __launch_bounds__(256) dsa_topk_mb_count_k(const float * __restrict__ scores_buf,
                                                           uint32_t * __restrict__ scratch,
                                                           int pos, int seq_len, const int * __restrict__ d_pos) {
    const int b = blockIdx.x;
    const int t = blockIdx.y;
    const int tx = threadIdx.x;
    const int valid = (d_pos ? *d_pos : pos) + t + 1;
    const int chunk_sz = (valid + kDsaTopkBlocks - 1) / kDsaTopkBlocks;
    const int b_lo = b * chunk_sz;
    const int b_hi = min(valid, b_lo + chunk_sz);

    uint32_t * base = scratch + size_t(t) * size_t(kDsaTopkScratchStride);
    const uint32_t thresh = base[2048];
    const float * sc = scores_buf + size_t(t) * size_t(seq_len);

    uint32_t gt_c = 0u, eq_c = 0u;
    for (int j = b_lo + tx; j < b_hi; j += 256) {
        const uint32_t key = float_to_sortable_u32<true>(sc[j]);
        if (key > thresh) ++gt_c;
        else if (key == thresh) ++eq_c;
    }

    const int lane = tx & 31;
    const int warp = tx >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gt_c += __shfl_xor_sync(0xffffffffu, gt_c, o);
        eq_c += __shfl_xor_sync(0xffffffffu, eq_c, o);
    }
    __shared__ uint32_t s_gt[8];
    __shared__ uint32_t s_eq[8];
    if (lane == 0) {
        s_gt[warp] = gt_c;
        s_eq[warp] = eq_c;
    }
    __syncthreads();
    if (tx == 0) {
        uint32_t tgt = 0u, teq = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tgt += s_gt[w];
            teq += s_eq[w];
        }
        base[2052 + b] = tgt;
        base[2052 + kDsaTopkBlocks + b] = teq;
    }
}

__global__ void dsa_topk_mb_scan_k(uint32_t * __restrict__ scratch) {
    static_assert(kDsaTopkBlocks == 32, "dsa_topk_mb_scan_k expects 32 blocks per token");
    const int t = blockIdx.x;
    const int lane = threadIdx.x;  // 0..31
    uint32_t * base = scratch + size_t(t) * size_t(kDsaTopkScratchStride);
    uint32_t gt_v = base[2052 + lane];
    uint32_t eq_v = base[2052 + 32 + lane];
    uint32_t gt_s = gt_v, eq_s = eq_v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t ng = __shfl_up_sync(0xffffffffu, gt_s, off);
        const uint32_t ne = __shfl_up_sync(0xffffffffu, eq_s, off);
        if (lane >= off) {
            gt_s += ng;
            eq_s += ne;
        }
    }
    base[2052 + lane] = gt_s - gt_v;
    base[2052 + 32 + lane] = eq_s - eq_v;
}

__global__ void __launch_bounds__(256) dsa_topk_mb_scatter_k(const float * __restrict__ scores_buf,
                                                             const uint32_t * __restrict__ scratch,
                                                             int * __restrict__ topk_ids,
                                                             int pos, int seq_len, int top_k,
                                                             const int * __restrict__ d_pos) {
    const int b = blockIdx.x;
    const int t = blockIdx.y;
    const int valid = (d_pos ? *d_pos : pos) + t + 1;
    const int chunk_sz = (valid + kDsaTopkBlocks - 1) / kDsaTopkBlocks;
    const int b_lo = b * chunk_sz;
    const int b_hi = min(valid, b_lo + chunk_sz);
    if (b_lo >= b_hi) return;

    const uint32_t * base = scratch + size_t(t) * size_t(kDsaTopkScratchStride);
    const uint32_t thresh = base[2048];
    const uint32_t eq_take = base[2049];
    const uint32_t gt_off = base[2052 + b];
    const uint32_t eq_before = base[2052 + kDsaTopkBlocks + b];
    const uint32_t eq_rem = (eq_take > eq_before) ? (eq_take - eq_before) : 0u;
    const uint32_t out_base = gt_off + min(eq_take, eq_before);

    const float * sc = scores_buf + size_t(t) * size_t(seq_len);
    int * out_row = topk_ids + size_t(t) * size_t(top_k);
    __shared__ uint32_t warp_tot[8];

    radix_compact_threshold_256(
        b_lo, b_hi, thresh, eq_rem, warp_tot,
        [&](int j, bool &, int &) -> uint32_t { return float_to_sortable_u32<true>(sc[j]); },
        [&](uint32_t local_off, int j) {
            const uint32_t dst = out_base + local_off;
            if (int(dst) < top_k) out_row[dst] = j;
        });
}

template <bool kSparse>
void launch_dsa_mqa(const float * q, const __nv_bfloat16 * k_cache, const __nv_bfloat16 * v_cache,
                    const int * topk_ids, float * out, int n_head, int head_dim, int pos, int n,
                    int top_k, float scale, cudaStream_t s, float * split_scratch, const char * tag,
                    const int * d_pos = nullptr) {
    if (n <= 0 || n_head <= 0) return;
    if (head_dim < 1 || head_dim > 512)
        throw std::invalid_argument(std::string("nemochonk: ") + tag + " head_dim out of range [1, 512]");

    if ((n_head % 16) == 0 && head_dim == 256) {
        const unsigned n_groups = unsigned(n_head / 16);
        const int splits = nemochonk_mqa_splits(n, n_head, head_dim, split_scratch != nullptr);
        if (splits > 0) {
            const dim3 grid{unsigned(splits), unsigned(n), n_groups};
            dsa_mqa_16x256_k<kSparse, true><<<grid, 256, 0, s>>>(
                q, k_cache, v_cache, topk_ids, out, split_scratch, n_head, pos, top_k, splits, scale, d_pos);
            check_attn_launch(tag);
            dsa_mqa_16x256_merge_k<<<dim3(unsigned(n_head), unsigned(n)), 256, 0, s>>>(
                split_scratch, out, n_head, splits);
            check_attn_launch("dsa_mqa_16x256_merge");
            return;
        }
        if (n > kDsaMqaMaxSplitTokens && tqllm::has_bf16()) {
            dsa_mqa_16x256_tc(kSparse, q, k_cache, v_cache, topk_ids, out, n_head, pos, n, top_k, scale, s, d_pos);
            check_attn_launch(tag);
            return;
        }
        dsa_mqa_16x256_k<kSparse, false><<<dim3(n_groups, unsigned(n)), 256, 0, s>>>(
            q, k_cache, v_cache, topk_ids, out, nullptr, n_head, pos, top_k, 1, scale, d_pos);
        check_attn_launch(tag);
        return;
    }

    const dim3 grid{unsigned(n_head), unsigned(n)};
    const size_t smem = size_t(4 * head_dim) * sizeof(float);
    dsa_mqa_k<kSparse><<<grid, 128, smem, s>>>(q, k_cache, v_cache, topk_ids, out, n_head, head_dim, pos, top_k, scale, d_pos);
    check_attn_launch(tag);
}

template <int kIdxH>
void launch_dsa_indexer_scores_128(
        const float * iq, const float * iw, const __nv_bfloat16 * ik_cache, float * scores_buf,
        int pos, int n, int seq_len, cudaStream_t s, const int * d_pos) {
    const int sm_count = tqllm::device_caps().sm_count;
    auto persistent_grid_x = [&](int tile_keys, int ctas_per_sm) -> unsigned {
        const int key_tiles = 1 + (seq_len - 1) / tile_keys;
        const int persistent = (sm_count > 0) ? (ctas_per_sm * sm_count) : key_tiles;
        return unsigned((key_tiles < persistent) ? key_tiles : persistent);
    };
    if (n == 1) {
        dsa_indexer_scores_128_n1_k<kIdxH><<<persistent_grid_x(64, 8), 64, 0, s>>>(
            iq, iw, ik_cache, scores_buf, pos, seq_len, d_pos);
        check_attn_launch(kIdxH == 4 ? "dsa_indexer_scores_128x4_n1" : "dsa_indexer_scores_128x8_n1");
    } else if (n == 2) {
        dsa_indexer_scores_128_n2_k<kIdxH><<<persistent_grid_x(128, 8), 128, 0, s>>>(
            iq, iw, ik_cache, scores_buf, pos, seq_len, d_pos);
        check_attn_launch(kIdxH == 4 ? "dsa_indexer_scores_128x4_n2" : "dsa_indexer_scores_128x8_n2");
    } else if (n == 3 || (n == 4 && seq_len >= 32768)) {
        dsa_indexer_scores_128_n34_k<kIdxH><<<persistent_grid_x(64, 8), 128, 0, s>>>(
            iq, iw, ik_cache, scores_buf, pos, n, seq_len, d_pos);
        check_attn_launch(kIdxH == 4 ? "dsa_indexer_scores_128x4_n34" : "dsa_indexer_scores_128x8_n34");
    } else {
        const dim3 grid(persistent_grid_x(128, 4), unsigned((n + 7) / 8));
        dsa_indexer_scores_128_k<kIdxH, 8><<<grid, 128, 0, s>>>(
            iq, iw, ik_cache, scores_buf, pos, n, seq_len, d_pos);
        check_attn_launch(kIdxH == 4 ? "dsa_indexer_scores_128x4" : "dsa_indexer_scores_128x8");
    }
}

}  // namespace

void dsa_kv_write(const float * k_in, const float * v_in, const float * ik_in,
                  __nv_bfloat16 * k_cache, __nv_bfloat16 * v_cache, __nv_bfloat16 * ik_cache,
                  int head_dim, int idx_dim, int pos, int n, cudaStream_t s, const int * d_pos) {
    if (n <= 0) return;
    const int width = (head_dim > idx_dim) ? head_dim : idx_dim;
    const int threads = 256;
    const dim3 grid((width + threads - 1) / threads, n);
    dsa_kv_write_k<<<grid, threads, 0, s>>>(k_in, v_in, ik_in, k_cache, v_cache, ik_cache, head_dim, idx_dim, pos, n, d_pos);
    check_attn_launch("dsa_kv_write");
}

void dsa_dense_mqa(const float * q, const __nv_bfloat16 * k_cache, const __nv_bfloat16 * v_cache,
                   float * out, int n_head, int head_dim, int pos, int n, float scale, cudaStream_t s,
                   float * split_scratch, const int * d_pos) {
    launch_dsa_mqa<false>(q, k_cache, v_cache, nullptr, out, n_head, head_dim, pos, n, 0, scale, s,
                          split_scratch, "dsa_dense_mqa", d_pos);
}

void dsa_indexer_topk(const float * iq, const float * iw, const __nv_bfloat16 * ik_cache,
                      float * scores_buf, int * topk_ids,
                      int idx_n_head, int idx_dim, int pos, int n, int top_k, cudaStream_t s,
                      uint32_t * topk_scratch, const int * d_pos, int seq_stride, int force_use_mb) {
    if (n <= 0 || top_k <= 0) return;
    const int seq_len = (seq_stride > 0) ? seq_stride : (pos + n);
    if (seq_len <= 0) return;
    // Keep decode & speculative verify (n <= kDsaMqaMaxSplitTokens = 8) or dynamic d_pos on FP32 query scoring so
    // verify selects bit-identical top-K keys to single-token decode; use BF16 TC/WMMA for prefill (n > 8, !d_pos).
    const bool fast_idx_shape = (idx_dim == 128) && (idx_n_head == 4 || idx_n_head == 8);
    const bool use_tc = (n > kDsaMqaMaxSplitTokens) && !d_pos && fast_idx_shape && tqllm::has_bf16();
    if (use_tc) {
        dsa_indexer_scores_tc128(iq, iw, ik_cache, scores_buf, idx_n_head, pos, n, seq_len, s);
        check_attn_launch("dsa_indexer_scores_tc128");
    } else if (fast_idx_shape && ((reinterpret_cast<uintptr_t>(iq) & 15u) == 0u) &&
               ((reinterpret_cast<uintptr_t>(ik_cache) & 15u) == 0u)) {
        if (idx_n_head == 4) {
            launch_dsa_indexer_scores_128<4>(iq, iw, ik_cache, scores_buf, pos, n, seq_len, s, d_pos);
        } else {
            launch_dsa_indexer_scores_128<8>(iq, iw, ik_cache, scores_buf, pos, n, seq_len, s, d_pos);
        }
    } else if (fast_idx_shape) {
        const dim3 grid(unsigned(1 + (seq_len - 1) / 256), unsigned(n));
        dsa_indexer_scores_128_unaligned_k<<<grid, 256, 0, s>>>(iq, iw, ik_cache, scores_buf, idx_n_head, pos, seq_len, d_pos);
        check_attn_launch("dsa_indexer_scores_128_unaligned");
    } else {
        const size_t smem = size_t(idx_n_head * idx_dim + idx_n_head) * sizeof(float);
        if (smem > 48u * 1024u)
            throw std::invalid_argument("nemochonk: dsa_indexer_topk shared memory exceeds 48 KiB");
        const dim3 grid(unsigned((seq_len + 3) / 4), unsigned(n));
        dsa_indexer_scores_generic_k<<<grid, 128, smem, s>>>(iq, iw, ik_cache, scores_buf, idx_n_head, idx_dim, pos, seq_len, d_pos);
        check_attn_launch("dsa_indexer_scores");
    }

    const bool use_mb = (force_use_mb >= 0)
                            ? (topk_scratch != nullptr && force_use_mb != 0)
                            : (topk_scratch != nullptr && pos + 1 > top_k && (seq_len > 16384 || (n <= 8 && seq_len > 4096)));
    if (use_mb) {
        const dim3 mb_grid{unsigned(kDsaTopkBlocks), unsigned(n)};
        dsa_topk_zero_hist_k<<<unsigned(n), 256, 0, s>>>(topk_scratch);
        dsa_topk_mb_hist_k<0><<<mb_grid, 256, 0, s>>>(scores_buf, topk_scratch, pos, seq_len, d_pos);
        dsa_topk_mb_reduce_k<0><<<unsigned(n), 256, 0, s>>>(topk_scratch, top_k);
        dsa_topk_mb_hist_k<1><<<mb_grid, 256, 0, s>>>(scores_buf, topk_scratch, pos, seq_len, d_pos);
        dsa_topk_mb_reduce_k<1><<<unsigned(n), 256, 0, s>>>(topk_scratch, top_k);
        dsa_topk_mb_hist_k<2><<<mb_grid, 256, 0, s>>>(scores_buf, topk_scratch, pos, seq_len, d_pos);
        dsa_topk_mb_reduce_k<2><<<unsigned(n), 256, 0, s>>>(topk_scratch, top_k);
        dsa_topk_mb_count_k<<<mb_grid, 256, 0, s>>>(scores_buf, topk_scratch, pos, seq_len, d_pos);
        dsa_topk_mb_scan_k<<<unsigned(n), 32, 0, s>>>(topk_scratch);
        dsa_topk_mb_scatter_k<<<mb_grid, 256, 0, s>>>(scores_buf, topk_scratch, topk_ids, pos, seq_len, top_k, d_pos);
        check_attn_launch("dsa_select_topk_mb");
    } else {
        dsa_select_topk_1b_k<<<unsigned(n), 256, 0, s>>>(scores_buf, topk_ids, pos, seq_len, top_k, d_pos);
        check_attn_launch("dsa_select_topk");
    }
}

void dsa_sparse_mqa(const float * q, const __nv_bfloat16 * k_cache, const __nv_bfloat16 * v_cache,
                    const int * topk_ids, float * out,
                    int n_head, int head_dim, int pos, int n, int top_k, float scale, cudaStream_t s,
                    float * split_scratch, const int * d_pos) {
    launch_dsa_mqa<true>(q, k_cache, v_cache, topk_ids, out, n_head, head_dim, pos, n, top_k, scale, s,
                         split_scratch, "dsa_sparse_mqa", d_pos);
}

}  // namespace tqllm::nemochonk_cuda
