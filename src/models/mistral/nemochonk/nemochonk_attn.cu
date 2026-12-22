#include "nemochonk_kernels.cuh"
#include "common.cuh"
#include "common_kernels.cuh"
#include "device_caps.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace tqllm::nemochonk_cuda {
namespace {

using tqllm_cuda::common::warp_sum;

void check_attn_launch(const char * what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemochonk: ") + what + ": " + cudaGetErrorString(e));
}

constexpr float kNegInf = -3.402823466e+38f;

__device__ __forceinline__ uint32_t float_to_order_key(float f) {
    if (isnan(f)) return 0u;  // sort NaN lowest so it never displaces finite scores
    if (f == 0.0f) f = 0.0f;  // canonicalize -0.0f -> +0.0f
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Exclusive prefix sum over 256 threads of arbitrary uint32_t values; returns block total.
__device__ __forceinline__ uint32_t block_excl_scan_256_u32(uint32_t v, uint32_t * warp_tot, uint32_t & excl) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    uint32_t x = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) x += n;
    }
    if (lane == 31) warp_tot[warp] = x;
    __syncthreads();
    if (warp == 0) {
        uint32_t wt = (lane < 8) ? warp_tot[lane] : 0u;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const uint32_t n = __shfl_up_sync(0xffffffffu, wt, off);
            if (lane >= off) wt += n;
        }
        if (lane < 8) warp_tot[lane] = wt;
    }
    __syncthreads();
    const uint32_t warp_off = (warp > 0) ? warp_tot[warp - 1] : 0u;
    excl = warp_off + (x - v);
    return warp_tot[7];
}

// Fast 1-bit exclusive prefix sum over 256 threads via __ballot_sync + __popc (2 syncthreads, 0 loops).
__device__ __forceinline__ uint32_t block_excl_scan_256_bit(int bit, uint32_t * warp_tot, uint32_t & excl) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const uint32_t mask = __ballot_sync(0xffffffffu, bit != 0);
    const uint32_t lane_excl = uint32_t(__popc(mask & ((1u << lane) - 1u)));
    if (lane == 31) warp_tot[warp] = uint32_t(__popc(mask));
    __syncthreads();
    uint32_t warp_off = 0u;
    uint32_t total = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp) warp_off += warp_tot[w];
        total += warp_tot[w];
    }
    __syncthreads();
    excl = warp_off + lane_excl;
    return total;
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
    const int n_iters = (head_dim + 31) >> 5;

    float q_reg[kMaxRegs];
    float o_reg[kMaxRegs];
    for (int i = 0; i < n_iters; ++i) {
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
        for (int i = 0; i < n_iters; ++i) {
            const int d = i * 32 + lane;
            if (d < head_dim) dot += q_reg[i] * __bfloat162float(kj[d]);
        }
        const float sc = warp_sum(dot);

        const float m_new = (isnan(m_w) || isnan(sc)) ? NAN : fmaxf(m_w, sc);
        const float alpha = (l_w > 0.0f || isnan(l_w) || isnan(m_new)) ? expf(m_w - m_new) : 0.0f;
        const float p = (m_new == -INFINITY) ? 0.0f : expf(sc - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;

        for (int i = 0; i < n_iters; ++i) {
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
    for (int i = 0; i < n_iters; ++i) {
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

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (!s_valid[r]) continue;
            const uint4 kr = reinterpret_cast<const uint4 *>(s_k[r])[lane];
            const __nv_bfloat162 kb0 = *reinterpret_cast<const __nv_bfloat162 *>(&kr.x);
            const __nv_bfloat162 kb1 = *reinterpret_cast<const __nv_bfloat162 *>(&kr.y);
            const __nv_bfloat162 kb2 = *reinterpret_cast<const __nv_bfloat162 *>(&kr.z);
            const __nv_bfloat162 kb3 = *reinterpret_cast<const __nv_bfloat162 *>(&kr.w);
            const float2 kf0 = __bfloat1622float2(kb0);
            const float2 kf1 = __bfloat1622float2(kb1);
            const float2 kf2 = __bfloat1622float2(kb2);
            const float2 kf3 = __bfloat1622float2(kb3);

            float dot0 = q0[0] * kf0.x + q0[1] * kf0.y + q0[2] * kf1.x + q0[3] * kf1.y +
                         q0[4] * kf2.x + q0[5] * kf2.y + q0[6] * kf3.x + q0[7] * kf3.y;
            float dot1 = q1[0] * kf0.x + q1[1] * kf0.y + q1[2] * kf1.x + q1[3] * kf1.y +
                         q1[4] * kf2.x + q1[5] * kf2.y + q1[6] * kf3.x + q1[7] * kf3.y;

            const float sc0 = warp_sum(dot0);
            const float sc1 = warp_sum(dot1);

            const float m0_new = (isnan(m0) || isnan(sc0)) ? NAN : fmaxf(m0, sc0);
            const float a0 = (l0 > 0.0f || isnan(l0) || isnan(m0_new)) ? expf(m0 - m0_new) : 0.0f;
            const float p0 = (m0_new == -INFINITY) ? 0.0f : expf(sc0 - m0_new);
            l0 = l0 * a0 + p0;
            m0 = m0_new;

            const float m1_new = (isnan(m1) || isnan(sc1)) ? NAN : fmaxf(m1, sc1);
            const float a1 = (l1 > 0.0f || isnan(l1) || isnan(m1_new)) ? expf(m1 - m1_new) : 0.0f;
            const float p1 = (m1_new == -INFINITY) ? 0.0f : expf(sc1 - m1_new);
            l1 = l1 * a1 + p1;
            m1 = m1_new;

            const uint4 vr = reinterpret_cast<const uint4 *>(s_v[r])[lane];
            const __nv_bfloat162 vb0 = *reinterpret_cast<const __nv_bfloat162 *>(&vr.x);
            const __nv_bfloat162 vb1 = *reinterpret_cast<const __nv_bfloat162 *>(&vr.y);
            const __nv_bfloat162 vb2 = *reinterpret_cast<const __nv_bfloat162 *>(&vr.z);
            const __nv_bfloat162 vb3 = *reinterpret_cast<const __nv_bfloat162 *>(&vr.w);
            const float2 vf0 = __bfloat1622float2(vb0);
            const float2 vf1 = __bfloat1622float2(vb1);
            const float2 vf2 = __bfloat1622float2(vb2);
            const float2 vf3 = __bfloat1622float2(vb3);

            o0[0] = o0[0] * a0 + p0 * vf0.x; o0[1] = o0[1] * a0 + p0 * vf0.y;
            o0[2] = o0[2] * a0 + p0 * vf1.x; o0[3] = o0[3] * a0 + p0 * vf1.y;
            o0[4] = o0[4] * a0 + p0 * vf2.x; o0[5] = o0[5] * a0 + p0 * vf2.y;
            o0[6] = o0[6] * a0 + p0 * vf3.x; o0[7] = o0[7] * a0 + p0 * vf3.y;

            o1[0] = o1[0] * a1 + p1 * vf0.x; o1[1] = o1[1] * a1 + p1 * vf0.y;
            o1[2] = o1[2] * a1 + p1 * vf1.x; o1[3] = o1[3] * a1 + p1 * vf1.y;
            o1[4] = o1[4] * a1 + p1 * vf2.x; o1[5] = o1[5] * a1 + p1 * vf2.y;
            o1[6] = o1[6] * a1 + p1 * vf3.x; o1[7] = o1[7] * a1 + p1 * vf3.y;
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

#if !TQLLM_SM70_PATH
__device__ __forceinline__ float max_nan(float a, float b) {
    return (isnan(a) || isnan(b)) ? NAN : fmaxf(a, b);
}
#endif

// BF16 Tensor-Core NoPE MQA for prefill (n > kDsaMqaMaxSplitTokens, head_dim == 256, n_head % 16 == 0).
// Processes kHeads in {16, 32} Q heads of one token per block over 32-key tiles:
//   - Q @ K^T: mma.m16n8k16 (FP32 accum), 2x4 warp grid (kHeads=32) or 1x4 warp grid (kHeads=16).
//   - Online softmax in FP32 with exact NaN preservation and masked-key handling.
//   - P @ V: mma.m16n8k16 (FP32 accum) via transposed ldmatrix.x2 on shared V tile.
// For Flash (kHeads=32), all 32 Q heads share ONE K/V load (2x less KV bandwidth vs 16-head groups).
template <bool kSparse, int kHeads>
__global__ void __launch_bounds__(kHeads * 8) dsa_mqa_16x256_tc_k(
        const float * __restrict__ q, const __nv_bfloat16 * __restrict__ k_cache,
        const __nv_bfloat16 * __restrict__ v_cache, const int * __restrict__ topk_ids,
        float * __restrict__ out, int n_head, int pos, int top_k, float scale, const int * __restrict__ d_pos) {
#if TQLLM_SM70_PATH
    (void)q; (void)k_cache; (void)v_cache; (void)topk_ids; (void)out;
    (void)n_head; (void)pos; (void)top_k; (void)scale; (void)d_pos;
    tqllm_dev::sm70::no_tensor_mma();
#else
    static_assert(kHeads == 16 || kHeads == 32, "dsa_mqa_16x256_tc_k supports kHeads in {16, 32}");
    constexpr int kMGroups = kHeads / 16;          // 1 (Nano) or 2 (Flash)
    constexpr int kWarps = kMGroups * 4;           // 4 (128 threads) or 8 (256 threads)
    constexpr int kThreads = kWarps * 32;
    constexpr int BN = 32;                         // 32 keys per tile (4 N-warps x 8 keys)
    constexpr int kLoadIters = BN / kWarps;        // 8 (kHeads=16) or 4 (kHeads=32)
    constexpr int LDS_D = 256 + 8;                 // 264 bf16 (528 B: 16B-aligned, 0 bank conflicts)
    constexpr int LDS_P = BN + 8;                  // 40 bf16 (80 B: 16B-aligned, 0 bank conflicts)

    const int hg = int(blockIdx.x);
    const int t = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;                      // 0..kMGroups-1
    const int wn = warp & 3;                       // 0..3
    const int g = lane >> 2;                       // 0..7
    const int tl = lane & 3;                       // 0..3
    const int r0 = wm * 16 + g;
    const int r1 = r0 + 8;

    const int valid_len = (d_pos ? *d_pos : pos) + t + 1;
    const bool use_sparse = kSparse && (valid_len > top_k);
    const int n_sel = use_sparse ? top_k : valid_len;
    const int * sel_row = use_sparse ? (topk_ids + size_t(t) * size_t(top_k)) : nullptr;

    __shared__ __align__(16) __nv_bfloat16 s_q[kHeads][LDS_D];   // 8,448 B (16) or 16,896 B (32)
    __shared__ __align__(16) __nv_bfloat16 s_kv[BN][LDS_D];      // 16,896 B (reused for K then V)
    __shared__ __align__(16) __nv_bfloat16 s_p[kHeads][LDS_P];   // 1,280 B (16) or 2,560 B (32)
    __shared__ float s_m_tile[kMGroups][16][4];                  // 256 B (16) or 512 B (32)
    __shared__ float s_l_tile[kMGroups][16][4];                  // 256 B (16) or 512 B (32)
    __shared__ uint8_t s_valid[BN];                              // 32 B

    // Load Q[kHeads, 256] once into BF16 SMEM, prescaled by scale.
    for (int idx = tid; idx < kHeads * 32; idx += kThreads) {
        const int h_loc = idx >> 5;
        const int c8 = (idx & 31) << 3;
        const float * qp = q + (size_t(t) * size_t(n_head) + size_t(hg * kHeads + h_loc)) * 256u + size_t(c8);
        const float4 f0 = __ldg(reinterpret_cast<const float4 *>(qp));
        const float4 f1 = __ldg(reinterpret_cast<const float4 *>(qp + 4));
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * scale, f0.y * scale);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(f0.z * scale, f0.w * scale);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(f1.x * scale, f1.y * scale);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(f1.z * scale, f1.w * scale);
        *reinterpret_cast<uint4 *>(&s_q[h_loc][c8]) = make_uint4(
            *reinterpret_cast<const uint32_t *>(&b0),
            *reinterpret_cast<const uint32_t *>(&b1),
            *reinterpret_cast<const uint32_t *>(&b2),
            *reinterpret_cast<const uint32_t *>(&b3));
    }
    __syncthreads();

    float o_acc[8][4] = {};
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const int k_a = wn * 8 + 2 * tl;
    const int k_b = k_a + 1;
    const int d_warp = wn * 64;

    for (int ti = 0; ti < n_sel; ti += BN) {
        int j_reg[kLoadIters];
#pragma unroll
        for (int it = 0; it < kLoadIters; ++it) {
            const int r = warp + it * kWarps;
            const int idx = ti + r;
            const int j = (idx < n_sel) ? (use_sparse ? __ldg(sel_row + idx) : idx) : -1;
            j_reg[it] = j;
            if (lane == 0) s_valid[r] = (j >= 0) ? 1u : 0u;
            uint4 k4 = zero4;
            if (j >= 0) k4 = __ldg(reinterpret_cast<const uint4 *>(k_cache + size_t(j) * 256u) + lane);
            reinterpret_cast<uint4 *>(&s_kv[r][0])[lane] = k4;
        }
        __syncthreads();

        // Step 1: S[16, 8] = Q[wm*16..+16, 256] @ K[wn*8..+8, 256]^T
        float s_acc[4] = {};
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const int kk = ks * 16;
            uint32_t aq[4], bk[2];
            tqllm_dev::ldsm<4, false>(aq, &s_q[wm * 16 + (lane & 15)][kk + ((lane & 16) ? 8 : 0)]);
            tqllm_dev::ldsm<2, false>(bk, &s_kv[wn * 8 + (lane & 7)][kk + ((lane & 8) ? 8 : 0)]);
            tqllm_dev::mma_bf16(s_acc, aq[0], aq[1], aq[2], aq[3], bk[0], bk[1]);
        }

        const bool va = (s_valid[k_a] != 0u);
        const bool vb = (s_valid[k_b] != 0u);
        const float sc0 = va ? s_acc[0] : -INFINITY;
        const float sc1 = vb ? s_acc[1] : -INFINITY;
        const float sc2 = va ? s_acc[2] : -INFINITY;
        const float sc3 = vb ? s_acc[3] : -INFINITY;

        float m0_w = max_nan(sc0, sc1);
        float m1_w = max_nan(sc2, sc3);
        m0_w = max_nan(m0_w, __shfl_xor_sync(0xffffffffu, m0_w, 1));
        m0_w = max_nan(m0_w, __shfl_xor_sync(0xffffffffu, m0_w, 2));
        m1_w = max_nan(m1_w, __shfl_xor_sync(0xffffffffu, m1_w, 1));
        m1_w = max_nan(m1_w, __shfl_xor_sync(0xffffffffu, m1_w, 2));
        if (tl == 0) {
            s_m_tile[wm][g][wn] = m0_w;
            s_m_tile[wm][g + 8][wn] = m1_w;
        }
        __syncthreads();

        // Step 2: Online softmax weights P -> BF16 s_p, rescale o_acc, and stage V into s_kv.
        const float m_tile0 = max_nan(max_nan(s_m_tile[wm][g][0], s_m_tile[wm][g][1]),
                                      max_nan(s_m_tile[wm][g][2], s_m_tile[wm][g][3]));
        const float m_tile1 = max_nan(max_nan(s_m_tile[wm][g + 8][0], s_m_tile[wm][g + 8][1]),
                                      max_nan(s_m_tile[wm][g + 8][2], s_m_tile[wm][g + 8][3]));
        const float m0_new = max_nan(m0, m_tile0);
        const float m1_new = max_nan(m1, m_tile1);
        const float a0 = (l0 > 0.0f || isnan(l0) || isnan(m0_new)) ? expf(m0 - m0_new) : 0.0f;
        const float a1 = (l1 > 0.0f || isnan(l1) || isnan(m1_new)) ? expf(m1 - m1_new) : 0.0f;
        const float p0 = va ? (isnan(m0_new) ? NAN : ((m0_new == -INFINITY) ? 0.0f : expf(sc0 - m0_new))) : 0.0f;
        const float p1 = vb ? (isnan(m0_new) ? NAN : ((m0_new == -INFINITY) ? 0.0f : expf(sc1 - m0_new))) : 0.0f;
        const float p2 = va ? (isnan(m1_new) ? NAN : ((m1_new == -INFINITY) ? 0.0f : expf(sc2 - m1_new))) : 0.0f;
        const float p3 = vb ? (isnan(m1_new) ? NAN : ((m1_new == -INFINITY) ? 0.0f : expf(sc3 - m1_new))) : 0.0f;
        m0 = m0_new;
        m1 = m1_new;

        const __nv_bfloat162 pb0 = __floats2bfloat162_rn(p0, p1);
        const __nv_bfloat162 pb1 = __floats2bfloat162_rn(p2, p3);
        *reinterpret_cast<uint32_t *>(&s_p[r0][k_a]) = *reinterpret_cast<const uint32_t *>(&pb0);
        *reinterpret_cast<uint32_t *>(&s_p[r1][k_a]) = *reinterpret_cast<const uint32_t *>(&pb1);

        float lp0 = p0 + p1;
        float lp1 = p2 + p3;
        lp0 += __shfl_xor_sync(0xffffffffu, lp0, 1);
        lp0 += __shfl_xor_sync(0xffffffffu, lp0, 2);
        lp1 += __shfl_xor_sync(0xffffffffu, lp1, 1);
        lp1 += __shfl_xor_sync(0xffffffffu, lp1, 2);
        if (tl == 0) {
            s_l_tile[wm][g][wn] = lp0;
            s_l_tile[wm][g + 8][wn] = lp1;
        }

#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] *= a0;
            o_acc[nt][1] *= a0;
            o_acc[nt][2] *= a1;
            o_acc[nt][3] *= a1;
        }

#pragma unroll
        for (int it = 0; it < kLoadIters; ++it) {
            const int r = warp + it * kWarps;
            const int j = j_reg[it];
            uint4 v4 = zero4;
            if (j >= 0) v4 = __ldg(reinterpret_cast<const uint4 *>(v_cache + size_t(j) * 256u) + lane);
            reinterpret_cast<uint4 *>(&s_kv[r][0])[lane] = v4;
        }
        __syncthreads();

        // Step 3: Accumulate denominator and O[16, 64] += P[16, 32] @ V[32, 64].
        const float l_tile0 = (s_l_tile[wm][g][0] + s_l_tile[wm][g][1]) +
                              (s_l_tile[wm][g][2] + s_l_tile[wm][g][3]);
        const float l_tile1 = (s_l_tile[wm][g + 8][0] + s_l_tile[wm][g + 8][1]) +
                              (s_l_tile[wm][g + 8][2] + s_l_tile[wm][g + 8][3]);
        l0 = l0 * a0 + l_tile0;
        l1 = l1 * a1 + l_tile1;

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k0 = ks * 16;
            uint32_t ap[4];
            tqllm_dev::ldsm<4, false>(ap, &s_p[wm * 16 + (lane & 15)][k0 + ((lane & 16) ? 8 : 0)]);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                uint32_t bv[2];
                tqllm_dev::ldsm<2, true>(bv, &s_kv[k0 + (lane & 15)][d_warp + nt * 8]);
                tqllm_dev::mma_bf16(o_acc[nt], ap[0], ap[1], ap[2], ap[3], bv[0], bv[1]);
            }
        }
        if (ti + BN < n_sel) __syncthreads();
    }

    const bool nan0 = isnan(m0) || isnan(l0);
    const bool nan1 = isnan(m1) || isnan(l1);
    const float inv0 = nan0 ? NAN : ((l0 > 0.0f) ? (1.0f / l0) : 0.0f);
    const float inv1 = nan1 ? NAN : ((l1 > 0.0f) ? (1.0f / l1) : 0.0f);
    float * out0 = out + (size_t(t) * size_t(n_head) + size_t(hg * kHeads + r0)) * 256u + size_t(d_warp);
    float * out1 = out + (size_t(t) * size_t(n_head) + size_t(hg * kHeads + r1)) * 256u + size_t(d_warp);
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int c = nt * 8 + 2 * tl;
        out0[c]     = o_acc[nt][0] * inv0;
        out0[c + 1] = o_acc[nt][1] * inv0;
        out1[c]     = o_acc[nt][2] * inv1;
        out1[c + 1] = o_acc[nt][3] * inv1;
    }
#endif
}

// Fast coalesced warp-per-key indexer scoring for NemoChonk Nano (idx_n_head=4, tile=8) & Flash (idx_n_head=8, tile=4).
// Reads each BF16 ik_cache row ONCE via 64-bit coalesced loads and scores up to kTileT query tokens x kIdxH heads.
template <int kIdxH, int kTileT>
__global__ void __launch_bounds__(128) dsa_indexer_scores_128_k(
        const float * __restrict__ iq, const float * __restrict__ iw,
        const __nv_bfloat16 * __restrict__ ik_cache, float * __restrict__ scores_buf,
        int pos, int n, int seq_len, const int * __restrict__ d_pos) {
    const int base_pos = d_pos ? *d_pos : pos;
    const int t0 = int(blockIdx.y) * kTileT;
    const int nt = min(kTileT, n - t0);
    const int warp = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;  // 0..31
    const int j = int(blockIdx.x) * 4 + warp;

    extern __shared__ __align__(16) float sh[];
    float * s_iq = sh;                        // [nt * kIdxH * 128] (<= 16 KiB)
    float * s_iw = s_iq + nt * kIdxH * 128;   // [nt * kIdxH]

    const float w_scale = rsqrtf(float(kIdxH * 128));
    const int q_elems = nt * (kIdxH * 128);
    const float * iq_base = iq + size_t(t0) * size_t(kIdxH * 128);
    for (int i = threadIdx.x; i < q_elems; i += 128) s_iq[i] = iq_base[i];
    const int w_elems = nt * kIdxH;
    const float * iw_base = iw + size_t(t0) * size_t(kIdxH);
    for (int i = threadIdx.x; i < w_elems; i += 128) s_iw[i] = iw_base[i] * w_scale;
    __syncthreads();

    if (j >= seq_len) return;
    if (j > base_pos + t0 + nt - 1) {
        if (lane == 0) {
            for (int t = 0; t < nt; ++t) scores_buf[size_t(t0 + t) * size_t(seq_len) + size_t(j)] = kNegInf;
        }
        return;
    }

    const uint2 raw = __ldg(reinterpret_cast<const uint2 *>(ik_cache + size_t(j) * 128u) + lane);
    const __nv_bfloat162 b01 = *reinterpret_cast<const __nv_bfloat162 *>(&raw.x);
    const __nv_bfloat162 b23 = *reinterpret_cast<const __nv_bfloat162 *>(&raw.y);
    const float2 f01 = __bfloat1622float2(b01);
    const float2 f23 = __bfloat1622float2(b23);

    for (int t = 0; t < nt; ++t) {
        if (j > base_pos + t0 + t) {
            if (lane == 0) scores_buf[size_t(t0 + t) * size_t(seq_len) + size_t(j)] = kNegInf;
            continue;
        }
        float total = 0.0f;
#pragma unroll
        for (int h = 0; h < kIdxH; ++h) {
            const float4 qv = reinterpret_cast<const float4 *>(s_iq + (t * kIdxH + h) * 128)[lane];
            const float dh = warp_sum(qv.x * f01.x + qv.y * f01.y + qv.z * f23.x + qv.w * f23.y);
            if (lane == 0 && dh > 0.0f) total += dh * s_iw[t * kIdxH + h];
        }
        if (lane == 0) {
            scores_buf[size_t(t0 + t) * size_t(seq_len) + size_t(j)] = total;
        }
    }
}

// BF16 Tensor-Core (sm_80+ mma.sync.aligned.m16n8k16, FP32 accumulate) indexer scoring for idx_dim == 128,
// idx_n_head in {4, 8}. Keeps one [64, 128] BF16 key tile stationary in SMEM while streaming up to 32 query tokens
// (256 rows for Flash idx_n_head=8, 128 rows for Nano idx_n_head=4), reading ik_cache once per 32 tokens (8x less
// DRAM traffic and ~20-30x higher math throughput than scalar warp_sum at long contexts).
template <int kIdxH>
__global__ void __launch_bounds__(256) dsa_indexer_scores_tc128_k(
        const float * __restrict__ iq, const float * __restrict__ iw,
        const __nv_bfloat16 * __restrict__ ik_cache, float * __restrict__ scores_buf,
        int pos, int n, int seq_len) {
#if TQLLM_SM70_PATH
    (void)iq; (void)iw; (void)ik_cache; (void)scores_buf; (void)pos; (void)n; (void)seq_len;
    tqllm_dev::sm70::no_tensor_mma();
#else
    static_assert(kIdxH == 4 || kIdxH == 8, "dsa_indexer_scores_tc128_k supports kIdxH in {4, 8}");
    constexpr int kWarps = 8;
    constexpr int BM = kWarps * 16;          // 128 flattened (token, head) rows per pass
    constexpr int kPassT = BM / kIdxH;       // 16 tokens/pass (Flash) or 32 tokens/pass (Nano)
    constexpr int kTileT = 32;               // 32 tokens per block (matches kNemoChonkIdxChunk)
    constexpr int BN = 64;                   // 64 keys per block (8 MMA N-tiles)
    constexpr int LDS_K = 128 + 8;           // 136 bf16 (272 B, bank-conflict-free)
    constexpr int LDS_Q = 64 + 8;            // 72 bf16 per 64-dim half (144 B, bank-conflict-free)

    const int j0 = int(blockIdx.x) * BN;
    const int t0 = int(blockIdx.y) * kTileT;
    const int nt = min(kTileT, n - t0);
    const int jn = min(BN, seq_len - j0);
    if (nt <= 0 || jn <= 0) return;

    const int tid = int(threadIdx.x);
    if (j0 > pos + t0 + nt - 1) {
        const int total_out = nt * jn;
        for (int idx = tid; idx < total_out; idx += 256) {
            const int lt = idx / jn;
            const int lj = idx % jn;
            scores_buf[size_t(t0 + lt) * size_t(seq_len) + size_t(j0 + lj)] = kNegInf;
        }
        return;
    }

    __shared__ __align__(16) __nv_bfloat16 sk[BN][LDS_K];   // 17,408 B
    __shared__ __align__(16) __nv_bfloat16 sq[BM][LDS_Q];   // 18,432 B  (total 35.0 KiB <= 48 KiB)

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    for (int idx = tid; idx < (BN * 128) / 8; idx += 256) {
        const int lj = idx >> 4;          // 0..63
        const int c8 = (idx & 15) << 3;   // 0, 8, ..., 120
        uint4 v = zero4;
        if (lj < jn) {
            v = __ldg(reinterpret_cast<const uint4 *>(ik_cache + size_t(j0 + lj) * 128u + size_t(c8)));
        }
        *reinterpret_cast<uint4 *>(&sk[lj][c8]) = v;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;   // 0..7
    const int tl = lane & 3;   // 0..3
    const int wm = warp * 16;
    const int r0 = wm + g;
    const int r1 = wm + g + 8;
    const int lt0 = r0 / kIdxH;
    const int h0 = r0 % kIdxH;
    const int lt1 = r1 / kIdxH;
    const float w_scale = rsqrtf(float(kIdxH * 128));

    const int q_passes = (nt + kPassT - 1) / kPassT;
    for (int qp = 0; qp < q_passes; ++qp) {
        const int pt0 = t0 + qp * kPassT;
        const int pnt = min(kPassT, t0 + nt - pt0);
        const int p_q_rows = pnt * kIdxH;

        float acc[8][4] = {};
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int d_base = kh * 64;
            for (int idx = tid; idx < (BM * 64) / 8; idx += 256) {
                const int r = idx >> 3;          // 0..127
                const int c8 = (idx & 7) << 3;   // 0, 8, ..., 56
                uint4 v = zero4;
                if (r < p_q_rows) {
                    const float * p = iq + (size_t(pt0) * size_t(kIdxH) + size_t(r)) * 128u + size_t(d_base + c8);
                    const float4 f0 = __ldg(reinterpret_cast<const float4 *>(p));
                    const float4 f1 = __ldg(reinterpret_cast<const float4 *>(p + 4));
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(f0.z, f0.w);
                    const __nv_bfloat162 b2 = __floats2bfloat162_rn(f1.x, f1.y);
                    const __nv_bfloat162 b3 = __floats2bfloat162_rn(f1.z, f1.w);
                    v = make_uint4(*reinterpret_cast<const uint32_t *>(&b0),
                                   *reinterpret_cast<const uint32_t *>(&b1),
                                   *reinterpret_cast<const uint32_t *>(&b2),
                                   *reinterpret_cast<const uint32_t *>(&b3));
                }
                *reinterpret_cast<uint4 *>(&sq[r][c8]) = v;
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kk_q = ks * 16;
                const int kk_k = d_base + ks * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t *>(&sq[wm + g][kk_q + 2 * tl]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t *>(&sq[wm + g + 8][kk_q + 2 * tl]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t *>(&sq[wm + g][kk_q + 8 + 2 * tl]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t *>(&sq[wm + g + 8][kk_q + 8 + 2 * tl]);
#pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&sk[ni * 8 + g][kk_k + 2 * tl]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t *>(&sk[ni * 8 + g][kk_k + 8 + 2 * tl]);
                    tqllm_dev::mma_bf16(acc[ni], a0, a1, a2, a3, b0, b1);
                }
            }
            if (kh == 0 || qp + 1 < q_passes) __syncthreads();
        }

        const float w0 = (lt0 < pnt) ? (__ldg(iw + size_t(pt0 + lt0) * size_t(kIdxH) + size_t(h0)) * w_scale) : 0.0f;
        const float w1 = (lt1 < pnt) ? (__ldg(iw + size_t(pt0 + lt1) * size_t(kIdxH) + size_t(h0)) * w_scale) : 0.0f;

#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            float v0 = (acc[ni][0] > 0.0f) ? (acc[ni][0] * w0) : 0.0f;
            float v1 = (acc[ni][1] > 0.0f) ? (acc[ni][1] * w0) : 0.0f;
            float v2 = (acc[ni][2] > 0.0f) ? (acc[ni][2] * w1) : 0.0f;
            float v3 = (acc[ni][3] > 0.0f) ? (acc[ni][3] * w1) : 0.0f;
            if constexpr (kIdxH == 8) {
                v0 += __shfl_xor_sync(0xffffffffu, v0, 16);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 16);
                v2 += __shfl_xor_sync(0xffffffffu, v2, 16);
                v3 += __shfl_xor_sync(0xffffffffu, v3, 16);
            }
            v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
            v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
            v2 += __shfl_xor_sync(0xffffffffu, v2, 8);
            v3 += __shfl_xor_sync(0xffffffffu, v3, 8);
            v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
            v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
            v2 += __shfl_xor_sync(0xffffffffu, v2, 4);
            v3 += __shfl_xor_sync(0xffffffffu, v3, 4);

            if (h0 == 0) {
                const int j_a = j0 + ni * 8 + 2 * tl;
                const int j_b = j_a + 1;
                if (lt0 < pnt) {
                    const int max_j0 = pos + pt0 + lt0;
                    float * row0 = scores_buf + size_t(pt0 + lt0) * size_t(seq_len);
                    if (j_a < seq_len) row0[j_a] = (j_a <= max_j0) ? v0 : kNegInf;
                    if (j_b < seq_len) row0[j_b] = (j_b <= max_j0) ? v1 : kNegInf;
                }
                if (lt1 < pnt) {
                    const int max_j1 = pos + pt0 + lt1;
                    float * row1 = scores_buf + size_t(pt0 + lt1) * size_t(seq_len);
                    if (j_a < seq_len) row1[j_a] = (j_a <= max_j1) ? v2 : kNegInf;
                    if (j_b < seq_len) row1[j_b] = (j_b <= max_j1) ? v3 : kNegInf;
                }
            }
        }
    }
#endif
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

// Helper: find chosen bucket & update (prefix_val, rem_k) from a 1024- or 2048-bin histogram across 256 threads.
template <int kShift, int kNbins>
__device__ __forceinline__ void radix_reduce_bins_256(const uint32_t * __restrict__ hist,
                                                      uint32_t cur_pref, uint32_t cur_rem,
                                                      uint32_t * warp_tot,
                                                      uint32_t & out_pref, uint32_t & out_rem) {
    constexpr int kBinsPerThread = kNbins / 256;
    const int tx = threadIdx.x;
    const int b_hi = kNbins - 1 - tx * kBinsPerThread;

    uint32_t my_sum = 0u;
#pragma unroll
    for (int i = 0; i < kBinsPerThread; ++i) my_sum += hist[b_hi - i];

    uint32_t excl = 0u;
    (void)block_excl_scan_256_u32(my_sum, warp_tot, excl);
    const uint32_t incl = excl + my_sum;

    if (excl < cur_rem && cur_rem <= incl) {
        uint32_t acc = excl;
#pragma unroll
        for (int i = 0; i < kBinsPerThread; ++i) {
            const int b = b_hi - i;
            const uint32_t c = hist[b];
            if (acc + c >= cur_rem) {
                out_pref = cur_pref | (uint32_t(b) << kShift);
                out_rem = cur_rem - acc;
                break;
            }
            acc += c;
        }
    }
}

// Fast single-block 3-pass (11, 11, 10)-bit radix threshold + single-pass warp-ballot compaction.
// Produces exact ascending key indices matching std::stable_sort tie-breaking.
__global__ void __launch_bounds__(256) dsa_select_topk_1b_k(const float * __restrict__ scores_buf,
                                                            int * __restrict__ topk_ids,
                                                            int pos, int seq_len, int top_k,
                                                            const int * __restrict__ d_pos) {
    const int t = blockIdx.x;
    const int tx = threadIdx.x;  // 0..255
    const int valid = (d_pos ? *d_pos : pos) + t + 1;
    int * out_row = topk_ids + size_t(t) * size_t(top_k);

    if (valid <= top_k) {
        for (int i = tx; i < top_k; i += 256) out_row[i] = (i < valid) ? i : -1;
        return;
    }

    const float * sc = scores_buf + size_t(t) * size_t(seq_len);
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t warp_tot[8];
    __shared__ uint32_t s_pref;
    __shared__ uint32_t s_rem;

    if (tx == 0) {
        s_pref = 0u;
        s_rem = uint32_t(top_k);
    }
    __syncthreads();

    // Pass 0: top 11 bits (shift 21, 2048 bins)
    for (int i = tx; i < 2048; i += 256) hist[i] = 0u;
    __syncthreads();
    for (int j = tx; j < valid; j += 256) {
        const uint32_t key = float_to_order_key(sc[j]);
        atomicAdd(&hist[(key >> 21) & 0x7ffu], 1u);
    }
    __syncthreads();
    radix_reduce_bins_256<21, 2048>(hist, 0u, uint32_t(top_k), warp_tot, s_pref, s_rem);
    __syncthreads();

    // Pass 1: middle 11 bits (shift 10, 2048 bins)
    for (int i = tx; i < 2048; i += 256) hist[i] = 0u;
    __syncthreads();
    {
        const uint32_t cur_pref = s_pref;
        for (int j = tx; j < valid; j += 256) {
            const uint32_t key = float_to_order_key(sc[j]);
            if ((key & 0xffe00000u) == cur_pref) atomicAdd(&hist[(key >> 10) & 0x7ffu], 1u);
        }
        __syncthreads();
        radix_reduce_bins_256<10, 2048>(hist, cur_pref, s_rem, warp_tot, s_pref, s_rem);
        __syncthreads();
    }

    // Pass 2: low 10 bits (shift 0, 1024 bins)
    for (int i = tx; i < 1024; i += 256) hist[i] = 0u;
    __syncthreads();
    {
        const uint32_t cur_pref = s_pref;
        for (int j = tx; j < valid; j += 256) {
            const uint32_t key = float_to_order_key(sc[j]);
            if ((key & 0xfffffc00u) == cur_pref) atomicAdd(&hist[key & 0x3ffu], 1u);
        }
        __syncthreads();
        radix_reduce_bins_256<0, 1024>(hist, cur_pref, s_rem, warp_tot, s_pref, s_rem);
        __syncthreads();
    }

    const uint32_t thresh = s_pref;
    const uint32_t eq_take = s_rem;
    uint32_t eq_seen = 0u;
    uint32_t out_written = 0u;

    for (int base = 0; base < valid; base += 256) {
        const int j = base + tx;
        const bool in_range = (j < valid);
        const uint32_t key = in_range ? float_to_order_key(sc[j]) : 0u;
        const int is_gt = (in_range && key > thresh) ? 1 : 0;
        const int is_eq = (in_range && key == thresh) ? 1 : 0;
        uint32_t eq_off = 0u;
        const uint32_t blk_eq = block_excl_scan_256_bit(is_eq, warp_tot, eq_off);
        const int take = (is_gt || (is_eq && (eq_seen + eq_off < eq_take))) ? 1 : 0;
        uint32_t out_off = 0u;
        const uint32_t blk_take = block_excl_scan_256_bit(take, warp_tot, out_off);
        if (take && int(out_written + out_off) < top_k) out_row[out_written + out_off] = j;
        eq_seen += blk_eq;
        out_written += blk_take;
    }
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
        const uint32_t key = float_to_order_key(sc[j]);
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
        const uint32_t key = float_to_order_key(sc[j]);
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
    const int tx = threadIdx.x;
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

    uint32_t eq_local = 0u;
    uint32_t out_local = 0u;
    for (int off = b_lo; off < b_hi; off += 256) {
        const int j = off + tx;
        const bool in_range = (j < b_hi);
        const uint32_t key = in_range ? float_to_order_key(sc[j]) : 0u;
        const int is_gt = (in_range && key > thresh) ? 1 : 0;
        const int is_eq = (in_range && key == thresh) ? 1 : 0;
        uint32_t eq_off = 0u;
        const uint32_t blk_eq = block_excl_scan_256_bit(is_eq, warp_tot, eq_off);
        const int take = (is_gt || (is_eq && (eq_local + eq_off < eq_rem))) ? 1 : 0;
        uint32_t out_off = 0u;
        const uint32_t blk_take = block_excl_scan_256_bit(take, warp_tot, out_off);
        if (take) {
            const uint32_t dst = out_base + out_local + out_off;
            if (int(dst) < top_k) out_row[dst] = j;
        }
        eq_local += blk_eq;
        out_local += blk_take;
    }
}

template <bool kSparse>
void launch_dsa_mqa(const float * q, const __nv_bfloat16 * k_cache, const __nv_bfloat16 * v_cache,
                    const int * topk_ids, float * out, int n_head, int head_dim, int pos, int n,
                    int top_k, float scale, cudaStream_t s, float * split_scratch, const char * tag,
                    const int * d_pos = nullptr, int max_sel_override = 0) {
    if (n <= 0 || n_head <= 0) return;
    if (head_dim < 1 || head_dim > 512)
        throw std::invalid_argument(std::string("nemochonk: ") + tag + " head_dim out of range [1, 512]");

    if ((n_head % 16) == 0 && head_dim == 256) {
        const unsigned n_groups = unsigned(n_head / 16);
        const int max_sel = (max_sel_override > 0)
                                ? max_sel_override
                                : (kSparse ? ((pos + n > top_k) ? top_k : (pos + n)) : (pos + n));
        const bool use_split = (split_scratch != nullptr && n <= kDsaMqaMaxSplitTokens && max_sel >= 512);
        if (use_split) {
            int splits = (n <= 2) ? 16 : (n <= 4) ? 12 : 8;
            splits = std::min(splits, kDsaMqaMaxSplits);
            splits = std::max(2, std::min(splits, max_sel / 64));
            const dim3 grid{unsigned(splits), unsigned(n), n_groups};
            dsa_mqa_16x256_k<kSparse, true><<<grid, 256, 0, s>>>(
                q, k_cache, v_cache, topk_ids, out, split_scratch, n_head, pos, top_k, splits, scale, d_pos);
            check_attn_launch(tag);
            dsa_mqa_16x256_merge_k<<<dim3(unsigned(n_head), unsigned(n)), 256, 0, s>>>(
                split_scratch, out, n_head, splits);
            check_attn_launch("dsa_mqa_16x256_merge");
            return;
        }
        if (n > kDsaMqaMaxSplitTokens && tqllm::has_mma_m16n8()) {
            if ((n_head % 32) == 0) {
                dsa_mqa_16x256_tc_k<kSparse, 32><<<dim3(unsigned(n_head / 32), unsigned(n)), 256, 0, s>>>(
                    q, k_cache, v_cache, topk_ids, out, n_head, pos, top_k, scale, d_pos);
            } else {
                dsa_mqa_16x256_tc_k<kSparse, 16><<<dim3(n_groups, unsigned(n)), 128, 0, s>>>(
                    q, k_cache, v_cache, topk_ids, out, n_head, pos, top_k, scale, d_pos);
            }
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
                   float * split_scratch, const int * d_pos, int max_sel_override) {
    launch_dsa_mqa<false>(q, k_cache, v_cache, nullptr, out, n_head, head_dim, pos, n, 0, scale, s,
                          split_scratch, "dsa_dense_mqa", d_pos, max_sel_override);
}

void dsa_indexer_topk(const float * iq, const float * iw, const __nv_bfloat16 * ik_cache,
                      float * scores_buf, int * topk_ids,
                      int idx_n_head, int idx_dim, int pos, int n, int top_k, cudaStream_t s,
                      uint32_t * topk_scratch, const int * d_pos, int seq_stride, int force_use_mb) {
    if (n <= 0 || top_k <= 0) return;
    const int seq_len = (seq_stride > 0) ? seq_stride : (pos + n);
    // Keep decode & speculative verify (n <= kDsaMqaMaxSplitTokens = 8) on FP32 query scoring so verify
    // selects bit-identical top-K keys to single-token decode; use BF16 Tensor Cores for prefill (n > 8).
    const bool use_tc = (n > kDsaMqaMaxSplitTokens) &&
                        (idx_dim == 128) && (idx_n_head == 4 || idx_n_head == 8) && tqllm::has_mma_m16n8();
    if (use_tc && idx_n_head == 4) {
        const dim3 grid(unsigned((seq_len + 63) / 64), unsigned((n + 31) / 32));
        dsa_indexer_scores_tc128_k<4><<<grid, 256, 0, s>>>(iq, iw, ik_cache, scores_buf, pos, n, seq_len);
        check_attn_launch("dsa_indexer_scores_tc128x4");
    } else if (use_tc && idx_n_head == 8) {
        const dim3 grid(unsigned((seq_len + 63) / 64), unsigned((n + 31) / 32));
        dsa_indexer_scores_tc128_k<8><<<grid, 256, 0, s>>>(iq, iw, ik_cache, scores_buf, pos, n, seq_len);
        check_attn_launch("dsa_indexer_scores_tc128x8");
    } else if (idx_dim == 128 && idx_n_head == 4) {
        const int nt_max = (n < 8) ? n : 8;
        const size_t smem = size_t(nt_max * (4 * 128 + 4)) * sizeof(float);
        const dim3 grid(unsigned((seq_len + 3) / 4), unsigned((n + 7) / 8));
        dsa_indexer_scores_128_k<4, 8><<<grid, 128, smem, s>>>(iq, iw, ik_cache, scores_buf, pos, n, seq_len, d_pos);
        check_attn_launch("dsa_indexer_scores_128x4");
    } else if (idx_dim == 128 && idx_n_head == 8) {
        const int nt_max = (n < 4) ? n : 4;
        const size_t smem = size_t(nt_max * (8 * 128 + 8)) * sizeof(float);
        const dim3 grid(unsigned((seq_len + 3) / 4), unsigned((n + 3) / 4));
        dsa_indexer_scores_128_k<8, 4><<<grid, 128, smem, s>>>(iq, iw, ik_cache, scores_buf, pos, n, seq_len, d_pos);
        check_attn_launch("dsa_indexer_scores_128x8");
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
                    float * split_scratch, const int * d_pos, int max_sel_override) {
    launch_dsa_mqa<true>(q, k_cache, v_cache, topk_ids, out, n_head, head_dim, pos, n, top_k, scale, s,
                         split_scratch, "dsa_sparse_mqa", d_pos, max_sel_override);
}

}  // namespace tqllm::nemochonk_cuda
