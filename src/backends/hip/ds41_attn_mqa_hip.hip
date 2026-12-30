// Native AMD ROCm/HIP wave32 FP16 WMMA DeepSeek-V4.1 sparse MQA attention (prefill, fused Inv-RoPE+FP8, Split-K)
// and FP4 CKV dequantization. Zero #ifdef __GFX11__ / __GFX12__ inside kernels (all arch layouts live in hip_wmma.cuh).
#include "device_caps.hpp"
#include "ds41_fp4_hip.cuh"
#include "ds41_fp4_kv.cuh"
#include "ds41_kernels.cuh"
#include "hip_wmma.cuh"

#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>

namespace tqllm_cuda {
namespace {

namespace wmma = tqllm_hip::wmma;
namespace ds41_hip = tqllm_hip::ds41;

constexpr int kTcHeads = 16;
constexpr int kTcHeads32 = 32;
constexpr int kTcDim = 512;
constexpr int kTcTileN = 16;
constexpr int kTcLdKv = 520;   // 520 % 16 == 8 -> 16B aligned, 0% bank conflicts on row & transposed col WMMA loads
constexpr int kTcLdP = 24;     // 24 halfs = 48 B/row -> 16B aligned, 0% bank conflicts on ds_load_b128
constexpr int kTcMaxIds = 512;
constexpr size_t kCkvFp4RowBytes = ds41_fp4_row_bytes(kTcDim, 16);

__device__ __forceinline__ float max_nan(float a, float b) {
    return (isnan(a) || isnan(b)) ? (isnan(a) ? a : b) : fmaxf(a, b);
}

__device__ __forceinline__ float round_e4m3fn_dev(float x) {
    const uint32_t u = __float_as_uint(x);
    const uint32_t au = u & 0x7FFFFFFFu;
    if (au >= 0x7F800000u) return x;  // NaN / Inf
    const uint32_t sign = u & 0x80000000u;
    if (au >= 0x43E00000u) return __uint_as_float(sign | 0x43E00000u);  // clamp to +-448.0f
    if (au >= 0x3C800000u) {
        uint32_t rounded = (au + 0x0007FFFFu + ((au >> 20) & 1u)) & 0xFFF00000u;
        if (rounded > 0x43E00000u) rounded = 0x43E00000u;
        return __uint_as_float(sign | rounded);
    }
    const float best = rintf(__uint_as_float(au) * 512.0f) * 0.001953125f;
    return __uint_as_float(sign | __float_as_uint(best));
}

__device__ __forceinline__ void ceil_pow2_scale_inv(float q, float & s, float & inv_s) {
    const uint32_t qu = __float_as_uint(q);
    if (qu >= 0x00800000u && qu < 0x7E800000u) {
        const uint32_t su = (qu + 0x007FFFFFu) & 0x7F800000u;
        s = __uint_as_float(su);
        inv_s = __uint_as_float(0x7F000000u - su);
    } else {
        s = exp2f(ceilf(log2f(q)));
        inv_s = 1.0f / s;
    }
}

// Positive E4M3FN scale decode to exact FP16 (codes 1..126 are exact FP16 normals; 127 is +Inf sentinel).
__device__ __forceinline__ __half decode_e4m3_pos_h(uint32_t u) {
    u &= 0x7fu;
    if (u == 127u) {
        const uint16_t inf_h = 0x7c00u;
        return *reinterpret_cast<const __half *>(&inf_h);
    }
    const uint32_t e = u >> 3;
    const uint32_t m = u & 7u;
    if (e != 0u) {
        const uint16_t bits = uint16_t(((e + 8u) << 10) | (m << 7));
        return *reinterpret_cast<const __half *>(&bits);
    }
    return __float2half_rn(float(m) * (1.0f / 512.0f));
}

// Decode two consecutive 16-element FP4 E2M1xE4M3FN CKV blocks (32 weights = 16 bytes + 2 scales) into four uint4.
__device__ __forceinline__ void dequant_ckv_blk32_to_u4(const uint8_t * __restrict__ row_ptr, int c_blk,
                                                        uint4 (&out4)[4]) {
    const uint4 nib4 = reinterpret_cast<const uint4 *>(row_ptr)[c_blk];
    const uint16_t sc2 = reinterpret_cast<const uint16_t *>(row_ptr + 256u)[c_blk];
    const __half2 sc0 = __half2half2(decode_e4m3_pos_h(sc2));
    const __half2 sc1 = __half2half2(decode_e4m3_pos_h(sc2 >> 8));
    const uint32_t words[4] = {nib4.x, nib4.y, nib4.z, nib4.w};
    auto dec = [](uint32_t byte, __half2 sc) -> uint32_t {
        const uint32_t p = ds41_hip::e2m1_f16x2(byte, byte >> 4);
        const __half2 r = __hmul2(*reinterpret_cast<const __half2 *>(&p), sc);
        return *reinterpret_cast<const uint32_t *>(&r);
    };
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const __half2 sc = (w < 2) ? sc0 : sc1;
        const uint32_t v = words[w];
        out4[w] = make_uint4(dec(v, sc), dec(v >> 8, sc), dec(v >> 16, sc), dec(v >> 24, sc));
    }
}

template <bool SWA_FP16, bool CKV_IS_F16>
__device__ __forceinline__ void stage_kv_tile(
    uint16_t (&kv_s)[kTcTileN][kTcLdKv],
    const void * __restrict__ swa_ring, const void * __restrict__ ckv_ptr,
    const int * __restrict__ comp_ids,
    int tid, int base, int count, int n_swa, int first, int ring_cap) {
    const int r_load = tid >> 4;   // 0..15
    const int c_blk = tid & 15;    // 0..15 (32 elements = 4 uint4 per thread)
    const int col0 = c_blk * 32;
    uint4 * dst = reinterpret_cast<uint4 *>(&kv_s[r_load][col0]);
    if (r_load < count) {
        const int k_idx = base + r_load;
        if (k_idx < n_swa) {
            int slot = first + k_idx;
            if (slot >= ring_cap) slot -= ring_cap;
            if constexpr (SWA_FP16) {
                const uint4 * src = reinterpret_cast<const uint4 *>(
                    static_cast<const __half *>(swa_ring) + size_t(slot) * kTcDim + col0);
#pragma unroll
                for (int i = 0; i < 4; ++i) dst[i] = src[i];
            } else {
                const float4 * src = reinterpret_cast<const float4 *>(
                    static_cast<const float *>(swa_ring) + size_t(slot) * kTcDim + col0);
                uint2 * dst_u2 = reinterpret_cast<uint2 *>(&kv_s[r_load][col0]);
#pragma unroll
                for (int i = 0; i < 8; ++i) dst_u2[i] = wmma::pack4_f32_to_f16_finite(src[i]);
            }
        } else {
            const int cid = comp_ids[k_idx - n_swa];
            if (cid >= 0) {
                if constexpr (CKV_IS_F16) {
                    const uint4 * src = reinterpret_cast<const uint4 *>(
                        static_cast<const __half *>(ckv_ptr) + size_t(cid) * kTcDim + col0);
#pragma unroll
                    for (int i = 0; i < 4; ++i) dst[i] = src[i];
                } else {
                    const uint8_t * row_ptr = static_cast<const uint8_t *>(ckv_ptr) + size_t(cid) * kCkvFp4RowBytes;
                    uint4 out4[4];
                    dequant_ckv_blk32_to_u4(row_ptr, c_blk, out4);
#pragma unroll
                    for (int i = 0; i < 4; ++i) dst[i] = out4[i];
                }
            } else {
                const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (int i = 0; i < 4; ++i) dst[i] = zero;
            }
        }
    } else {
        const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = zero;
    }
}

// Reduce s_part[0..7][0..15][0..15] across all 256 threads (h_loc = tid >> 4, r_loc = tid & 15) and update
// online softmax state m_s / den_s / alpha_s plus FP16 P weights (and optional residual P_lo).
template <bool WRITE_LO>
__device__ __forceinline__ void softmax_reduce_16h(
    const float (&s_part)[8][16][16], float * __restrict__ m_s, float * __restrict__ den_s,
    float * __restrict__ alpha_s, uint16_t (*p_hi)[kTcLdP], uint16_t (*p_lo)[kTcLdP],
    int tid, int count, float scale) {
    const int h_loc = tid >> 4;
    const int r_loc = tid & 15;
    float dot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) dot += s_part[w][h_loc][r_loc];
    const float sc = (r_loc < count) ? (dot * scale) : -INFINITY;
    float tmax = sc;
#pragma unroll
    for (int o = 8; o; o >>= 1) {
        tmax = max_nan(tmax, tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, tmax, o, 16));
    }
    const float old_m = m_s[h_loc];
    const float new_m = max_nan(old_m, tmax);
    const float alpha = (old_m == new_m) ? 1.0f : expf(old_m - new_m);
    const float pw = (r_loc < count) ? expf(sc - new_m) : 0.0f;
    float psum = pw;
#pragma unroll
    for (int o = 8; o; o >>= 1) {
        psum += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, psum, o, 16);
    }
    if (r_loc == 0) {
        alpha_s[h_loc] = alpha;
        m_s[h_loc] = new_m;
        den_s[h_loc] = den_s[h_loc] * alpha + psum;
    }
    const __half ph = __float2half_rn(pw);
    p_hi[h_loc][r_loc] = __half_as_ushort(ph);
    if constexpr (WRITE_LO) {
        const float pf = __half2float(ph);
        p_lo[h_loc][r_loc] = __half_as_ushort(__float2half_rn(isfinite(pf) ? (pw - pf) : 0.0f));
    }
}

__global__ void __launch_bounds__(256) k_dequant_ckv_fp4_to_f16(
    const void * __restrict__ ckv_cache, __half * __restrict__ ckv_f16, int row0, int n_rows) {
    const int tid = int(threadIdx.x);
    const int r_loc = tid >> 4;
    const int c_blk = tid & 15;
    const size_t rel_row = size_t(blockIdx.x) * 16u + size_t(r_loc);
    if (rel_row >= size_t(n_rows)) return;
    const size_t row = size_t(row0) + rel_row;
    const uint8_t * row_ptr = static_cast<const uint8_t *>(ckv_cache) + row * kCkvFp4RowBytes;
    uint4 out4[4];
    dequant_ckv_blk32_to_u4(row_ptr, c_blk, out4);
    uint4 * dst = reinterpret_cast<uint4 *>(ckv_f16 + row * size_t(kTcDim) + size_t(c_blk * 32));
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = out4[i];
}

__device__ __forceinline__ void load_q_pair_512(
    const float * __restrict__ q, int t, int h0, int nh, int d_warp, uint32_t lane,
    wmma::F16Frag (&q_hi)[4], wmma::F16Frag (&q_lo)[4]) {
    const int h_q = h0 + wmma::out_b_idx(lane);
    const float * q_row = (h_q < nh) ? (q + (size_t(t) * size_t(nh) + size_t(h_q)) * kTcDim + d_warp) : nullptr;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        if (q_row) {
            wmma::load_f16_frag_pair_from_f32(q_row + ks * 16, lane, q_hi[ks], q_lo[ks]);
        } else {
            q_hi[ks] = wmma::zero_f16();
            q_lo[ks] = wmma::zero_f16();
        }
    }
}

template <bool SWA_FP16>
__device__ __forceinline__ void mqa_dual_f16_tile_loop(
    uint16_t (&kv_s)[kTcTileN][kTcLdKv], float (&s_part)[8][16][16],
    float (&m_s)[16], float (&den_s)[16], float (&alpha_s)[16],
    uint16_t (&p_s_hi)[16][kTcLdP], uint16_t (&p_s_lo)[16][kTcLdP],
    const wmma::F16Frag (&q_hi)[4], const wmma::F16Frag (&q_lo)[4], wmma::F32Acc (&acc)[4],
    const void * __restrict__ swa_ring, const void * __restrict__ ckv_cache, const int * __restrict__ comp_ids,
    int tid, int warp, uint32_t lane, int d_warp, int k0, int k1, int n_swa, int first, int ring_cap, float scale) {
    const int r_lane = wmma::out_b_idx(lane);
    for (int base = k0; base < k1; base += kTcTileN) {
        const int count = min(kTcTileN, k1 - base);
        stage_kv_tile<SWA_FP16, false>(kv_s, swa_ring, ckv_cache, comp_ids, tid, base, count, n_swa, first, ring_cap);
        __syncthreads();

        wmma::F32Acc s_acc = wmma::zero_f32();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const wmma::F16Frag fk = wmma::load_f16_frag_row(&kv_s[r_lane][d_warp + ks * 16], lane);
            s_acc = wmma::mma_f16(q_hi[ks], fk, s_acc);
            s_acc = wmma::mma_f16(q_lo[ks], fk, s_acc);
        }
#pragma unroll
        for (int i = 0; i < wmma::kAccRegs; ++i) {
            s_part[warp][wmma::out_a_idx(lane, i)][r_lane] = s_acc[i];
        }
        __syncthreads();

        softmax_reduce_16h<true>(s_part, m_s, den_s, alpha_s, p_s_hi, p_s_lo, tid, count, scale);
        __syncthreads();

#pragma unroll
        for (int i = 0; i < wmma::kAccRegs; ++i) {
            const float a = alpha_s[wmma::out_a_idx(lane, i)];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) acc[nt][i] *= a;
        }
        const wmma::F16Frag ph = wmma::load_f16_frag_row(&p_s_hi[r_lane][0], lane);
        const wmma::F16Frag pl = wmma::load_f16_frag_row(&p_s_lo[r_lane][0], lane);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const wmma::F16Frag fv = wmma::load_f16_frag_col<kTcLdKv>(&kv_s[0][d_warp + nt * 16], lane);
            acc[nt] = wmma::mma_f16(ph, fv, acc[nt]);
            acc[nt] = wmma::mma_f16(pl, fv, acc[nt]);
        }
        if (base + kTcTileN < k1) __syncthreads();
    }
}

// Dual-FP16 residual-split wave32 WMMA FlashAttention MQA prefill kernel for D == 512, FP4 CKV:
//   - 16 heads/CTA, 8 waves (256 threads), 64 dims/wave, 16 KV rows/tile, 27.9 KiB LDS (2 CTAs/WGP).
//   - Q = Q_hi + Q_lo and P = P_hi + P_lo give ~22-24 bit precision matching FP32 MQA to <1e-5.
template <bool SWA_FP16>
__global__ void __launch_bounds__(256) k_mqa_wmma_512(
    const float * __restrict__ q, const float * __restrict__ sinks,
    const void * __restrict__ swa_ring, const void * __restrict__ ckv_cache,
    const int * __restrict__ topk_ids, const int * __restrict__ topk_counts,
    float * __restrict__ out, int nh, int win, int ring_cap, int pos0,
    int max_topk, float scale, bool has_ckv, int pos_mod) {
    alignas(16) __shared__ uint16_t kv_s[kTcTileN][kTcLdKv];  // 16,640 B
    alignas(16) __shared__ float s_part[8][16][16];           //  8,192 B
    alignas(16) __shared__ uint16_t p_s_hi[16][kTcLdP];       //    768 B
    alignas(16) __shared__ uint16_t p_s_lo[16][kTcLdP];       //    768 B
    __shared__ float m_s[16];                                 //     64 B
    __shared__ float den_s[16];                               //     64 B
    __shared__ float alpha_s[16];                             //     64 B
    __shared__ int ids_s[kTcMaxIds];                          //  2,048 B -> 28,608 B

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const uint32_t lane = uint32_t(tid) & 31u;
    const int r_lane = wmma::out_b_idx(lane);
    const int h0 = int(blockIdx.x) * kTcHeads;
    const int t = int(blockIdx.y);
    const int pos = pos0 + t;
    const int n_swa = min(pos + 1, win);
    const int n_comp = (has_ckv && ckv_cache && max_topk > 0) ? min(max(topk_counts[t], 0), max_topk) : 0;
    const int total = n_swa + n_comp;

    if (n_comp) {
        for (int i = tid; i < n_comp; i += 256) ids_s[i] = topk_ids[size_t(t) * size_t(max_topk) + size_t(i)];
    }
    if (tid < 16) {
        const int h = h0 + tid;
        const float sink = (h < nh) ? sinks[h] : -1e30f;
        const float m0 = fmaxf(sink, -1e30f);
        m_s[tid] = m0;
        den_s[tid] = expf(sink - m0);
    }

    const int d_warp = warp * 64;
    wmma::F16Frag q_hi[4], q_lo[4];
    load_q_pair_512(q, t, h0, nh, d_warp, lane, q_hi, q_lo);

    wmma::F32Acc acc[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) acc[nt] = wmma::zero_f32();

    int first = pos_mod + t + 1 - n_swa;
    if (first < 0) first += ring_cap;
    if (first >= ring_cap) first -= ring_cap;
    __syncthreads();

    mqa_dual_f16_tile_loop<SWA_FP16>(kv_s, s_part, m_s, den_s, alpha_s, p_s_hi, p_s_lo,
                                     q_hi, q_lo, acc, swa_ring, ckv_cache, ids_s,
                                     tid, warp, lane, d_warp, 0, total, n_swa, first, ring_cap, scale);

#pragma unroll
    for (int i = 0; i < wmma::kAccRegs; ++i) {
        const int h_loc = wmma::out_a_idx(lane, i);
        const int h = h0 + h_loc;
        if (h < nh) {
            const float den = den_s[h_loc];
            const float inv = (den <= 0.0f) ? 0.0f : (1.0f / den);
            float * oh = out + (size_t(t) * size_t(nh) + size_t(h)) * kTcDim + d_warp;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) oh[nt * 16 + r_lane] = acc[nt][i] * inv;
        }
    }
}

// Dual-FP16 residual-split wave32 WMMA Split-K FlashDecoding kernel for T = 1..8, D == 512, compact FP4 CKV.
// Supports d_pos != nullptr for HIP graph capture & replay; writes partials for k_sparse_attn_mqa_reduce.
template <bool SWA_FP16>
__global__ void __launch_bounds__(256) k_mqa_wmma_512_split(
    const float * __restrict__ q, const float * __restrict__ sinks,
    const void * __restrict__ swa_ring, const void * __restrict__ ckv_cache,
    const int * __restrict__ topk_ids, const int * __restrict__ topk_counts,
    float * __restrict__ part_acc, float * __restrict__ part_md,
    int nh, int win, int ring_cap, int pos0, int max_topk,
    float scale, bool has_ckv, int pos_mod, int splits, const int * __restrict__ d_pos) {
    alignas(16) __shared__ uint16_t kv_s[kTcTileN][kTcLdKv];  // 16,640 B
    alignas(16) __shared__ float s_part[8][16][16];           //  8,192 B
    alignas(16) __shared__ uint16_t p_s_hi[16][kTcLdP];       //    768 B
    alignas(16) __shared__ uint16_t p_s_lo[16][kTcLdP];       //    768 B
    __shared__ float m_s[16];                                 //     64 B
    __shared__ float den_s[16];                               //     64 B
    __shared__ float alpha_s[16];                             //     64 B -> 26,560 B

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const uint32_t lane = uint32_t(tid) & 31u;
    const int r_lane = wmma::out_b_idx(lane);
    const int h0 = int(blockIdx.x) * kTcHeads;
    const int sp = int(blockIdx.y);
    const int t = int(blockIdx.z);

    const int64_t p0_64 = int64_t(d_pos ? *d_pos : pos0) + int64_t(t);
    const int n_swa = (p0_64 >= 0) ? int(min<int64_t>(p0_64 + 1, int64_t(win))) : 0;
    const int pm = d_pos ? ((p0_64 >= 0) ? int(p0_64 % int64_t(ring_cap)) : 0) : ((pos_mod + t) % ring_cap);
    const int * tids = (topk_ids && max_topk > 0) ? (topk_ids + size_t(t) * size_t(max_topk)) : nullptr;
    const int n_comp = (has_ckv && ckv_cache && max_topk > 0) ? min(max(topk_counts[t], 0), max_topk) : 0;
    const int64_t total64 = int64_t(n_swa) + int64_t(n_comp);
    const int64_t chunk64 = (total64 > 0) ? (1 + (total64 - 1) / splits) : 0;
    const int64_t k0_64 = int64_t(sp) * chunk64;
    const int64_t k1_64 = min(total64, k0_64 + chunk64);
    const size_t t_sp_base = (size_t(t) * size_t(splits) + size_t(sp)) * size_t(nh);

    if (sp > 0 && k0_64 >= k1_64) {
        if (tid < 16) {
            const int h = h0 + tid;
            if (h < nh) {
                const size_t slot = t_sp_base + size_t(h);
                part_md[slot * 2 + 0] = -1e30f;
                part_md[slot * 2 + 1] = 0.0f;
            }
        }
        return;
    }

    if (tid < 16) {
        const int h = h0 + tid;
        if (sp == 0 && h < nh) {
            const float sink = sinks[h];
            const float m0 = fmaxf(sink, -1e30f);
            m_s[tid] = m0;
            den_s[tid] = expf(sink - m0);
        } else {
            m_s[tid] = -1e30f;
            den_s[tid] = 0.0f;
        }
    }

    const int d_warp = warp * 64;
    wmma::F16Frag q_hi[4], q_lo[4];
    load_q_pair_512(q, t, h0, nh, d_warp, lane, q_hi, q_lo);

    wmma::F32Acc acc[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) acc[nt] = wmma::zero_f32();

    int first = pm + 1 - n_swa;
    if (first < 0) first += ring_cap;
    if (first >= ring_cap) first -= ring_cap;

    mqa_dual_f16_tile_loop<SWA_FP16>(kv_s, s_part, m_s, den_s, alpha_s, p_s_hi, p_s_lo,
                                     q_hi, q_lo, acc, swa_ring, ckv_cache, tids,
                                     tid, warp, lane, d_warp, int(k0_64), int(k1_64), n_swa, first, ring_cap, scale);

    if (tid < 16) {
        const int h = h0 + tid;
        if (h < nh) {
            const size_t slot = t_sp_base + size_t(h);
            part_md[slot * 2 + 0] = m_s[tid];
            part_md[slot * 2 + 1] = den_s[tid];
        }
    }
#pragma unroll
    for (int i = 0; i < wmma::kAccRegs; ++i) {
        const int h = h0 + wmma::out_a_idx(lane, i);
        if (h < nh) {
            float * oh = part_acc + (t_sp_base + size_t(h)) * kTcDim + d_warp;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) oh[nt * 16 + r_lane] = acc[nt][i];
        }
    }
}

// 32-head/CTA single-FP16 wave32 WMMA FlashAttention MQA prefill kernel for D == 512, FP16 SWA:
//   - Reuses one 8 KiB s_part[8][16][16] buffer sequentially across the two 16-head halves -> 28.1 KiB LDS (2 CTAs/WGP).
//   - Optionally reads pre-dequantized FP16 CKV and optionally fuses inverse RoPE + block-32 E4M3FN rounding -> __half.
template <bool CKV_IS_F16, bool FUSED_ROPE_FP8_F16>
__global__ void __launch_bounds__(256) k_mqa_wmma_512_h32(
    const float * __restrict__ q, const float * __restrict__ sinks,
    const void * __restrict__ swa_ring, const void * __restrict__ ckv_ptr,
    const int * __restrict__ topk_ids, const int * __restrict__ topk_counts,
    void * __restrict__ out, const float * __restrict__ rope_freqs,
    int nh, int win, int ring_cap, int pos0, int max_topk,
    float scale, bool has_ckv, int pos_mod) {
    alignas(16) __shared__ uint16_t kv_s[kTcTileN][kTcLdKv];  // 16,640 B
    alignas(16) __shared__ float s_part[8][16][16];           //  8,192 B (reused for hc=0 then hc=1)
    alignas(16) __shared__ uint16_t p_s[32][kTcLdP];          //  1,536 B
    __shared__ float m_s[32];                                 //    128 B
    __shared__ float den_s[32];                               //    128 B
    __shared__ float alpha_s[32];                             //    128 B
    __shared__ int ids_s[kTcMaxIds];                          //  2,048 B -> 28,800 B (28.1 KiB)

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const uint32_t lane = uint32_t(tid) & 31u;
    const int r_lane = wmma::out_b_idx(lane);
    const int h0 = int(blockIdx.x) * kTcHeads32;
    const int t = int(blockIdx.y);
    const int pos = pos0 + t;
    const int n_swa = min(pos + 1, win);
    const int n_comp = (has_ckv && ckv_ptr && max_topk > 0) ? min(max(topk_counts[t], 0), max_topk) : 0;
    const int total = n_swa + n_comp;

    if (n_comp) {
        for (int i = tid; i < n_comp; i += 256) ids_s[i] = topk_ids[size_t(t) * size_t(max_topk) + size_t(i)];
    }
    if (tid < 32) {
        const int h = h0 + tid;
        const float sink = (h < nh) ? sinks[h] : -1e30f;
        const float m0 = fmaxf(sink, -1e30f);
        m_s[tid] = m0;
        den_s[tid] = expf(sink - m0);
    }

    const int d_warp = warp * 64;
    wmma::F16Frag q_hi[2][4];
#pragma unroll
    for (int hc = 0; hc < 2; ++hc) {
        const int h_q = h0 + hc * 16 + r_lane;
        const float * q_row = (h_q < nh) ? (q + (size_t(t) * size_t(nh) + size_t(h_q)) * kTcDim + d_warp) : nullptr;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            q_hi[hc][ks] = q_row ? wmma::load_f16_frag_from_f32_finite(q_row + ks * 16, lane) : wmma::zero_f16();
        }
    }

    wmma::F32Acc acc[2][4];
#pragma unroll
    for (int hc = 0; hc < 2; ++hc) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) acc[hc][nt] = wmma::zero_f32();
    }

    int first = pos_mod + t + 1 - n_swa;
    if (first < 0) first += ring_cap;
    if (first >= ring_cap) first -= ring_cap;
    __syncthreads();

    for (int base = 0; base < total; base += kTcTileN) {
        const int count = min(kTcTileN, total - base);
        stage_kv_tile<true, CKV_IS_F16>(kv_s, swa_ring, ckv_ptr, ids_s, tid, base, count, n_swa, first, ring_cap);
        __syncthreads();

        wmma::F32Acc s_acc0 = wmma::zero_f32();
        wmma::F32Acc s_acc1 = wmma::zero_f32();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const wmma::F16Frag fk = wmma::load_f16_frag_row(&kv_s[r_lane][d_warp + ks * 16], lane);
            s_acc0 = wmma::mma_f16(q_hi[0][ks], fk, s_acc0);
            s_acc1 = wmma::mma_f16(q_hi[1][ks], fk, s_acc1);
        }
#pragma unroll
        for (int i = 0; i < wmma::kAccRegs; ++i) {
            s_part[warp][wmma::out_a_idx(lane, i)][r_lane] = s_acc0[i];
        }
        __syncthreads();
        softmax_reduce_16h<false>(s_part, m_s, den_s, alpha_s, p_s, nullptr, tid, count, scale);
        __syncthreads();

#pragma unroll
        for (int i = 0; i < wmma::kAccRegs; ++i) {
            s_part[warp][wmma::out_a_idx(lane, i)][r_lane] = s_acc1[i];
        }
        __syncthreads();
        softmax_reduce_16h<false>(s_part, m_s + 16, den_s + 16, alpha_s + 16, p_s + 16, nullptr, tid, count, scale);
        __syncthreads();

#pragma unroll
        for (int hc = 0; hc < 2; ++hc) {
#pragma unroll
            for (int i = 0; i < wmma::kAccRegs; ++i) {
                const float a = alpha_s[hc * 16 + wmma::out_a_idx(lane, i)];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) acc[hc][nt][i] *= a;
            }
        }
        const wmma::F16Frag ph0 = wmma::load_f16_frag_row(&p_s[r_lane][0], lane);
        const wmma::F16Frag ph1 = wmma::load_f16_frag_row(&p_s[16 + r_lane][0], lane);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const wmma::F16Frag fv = wmma::load_f16_frag_col<kTcLdKv>(&kv_s[0][d_warp + nt * 16], lane);
            acc[0][nt] = wmma::mma_f16(ph0, fv, acc[0][nt]);
            acc[1][nt] = wmma::mma_f16(ph1, fv, acc[1][nt]);
        }
        if (base + kTcTileN < total) __syncthreads();
    }

    float cv_r[4], sv_r[4];
    if constexpr (FUSED_ROPE_FP8_F16) {
        if (warp == 7) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const float ang = float(pos) * rope_freqs[nt * 8 + (r_lane >> 1)];
                sincosf(ang, &sv_r[nt], &cv_r[nt]);
                sv_r[nt] = -sv_r[nt];
            }
        }
    }

#pragma unroll
    for (int hc = 0; hc < 2; ++hc) {
#pragma unroll
        for (int i = 0; i < wmma::kAccRegs; ++i) {
            const int h_loc = hc * 16 + wmma::out_a_idx(lane, i);
            const int h = h0 + h_loc;
            const float den = den_s[h_loc];
            const float inv = (den <= 0.0f) ? 0.0f : (1.0f / den);
            if constexpr (FUSED_ROPE_FP8_F16) {
                const float sign_odd = (r_lane & 1) ? 1.0f : -1.0f;
                __half * oh_base = (h < nh)
                    ? (static_cast<__half *>(out) + (size_t(t) * size_t(nh) + size_t(h)) * kTcDim + d_warp)
                    : nullptr;
#pragma unroll
                for (int blk = 0; blk < 2; ++blk) {
                    const int nt0 = blk * 2;
                    const int nt1 = nt0 + 1;
                    float v0 = acc[hc][nt0][i] * inv;
                    float v1 = acc[hc][nt1][i] * inv;
                    if (warp == 7) {
                        const float p0 = tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, v0, 1);
                        const float p1 = tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, v1, 1);
                        v0 = v0 * cv_r[nt0] + (sign_odd * p0) * sv_r[nt0];
                        v1 = v1 * cv_r[nt1] + (sign_odd * p1) * sv_r[nt1];
                    }
                    float amax = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
                    for (int o = 8; o; o >>= 1) {
                        amax = fmaxf(amax, tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, amax, o, 16));
                    }
                    amax = fmaxf(amax, 1e-4f);
                    float s = 0.0f, inv_s = 0.0f;
                    ceil_pow2_scale_inv(amax / 448.0f, s, inv_s);
                    if (oh_base) {
                        const float q0 = round_e4m3fn_dev(fminf(fmaxf(v0 * inv_s, -448.0f), 448.0f)) * s;
                        const float q1 = round_e4m3fn_dev(fminf(fmaxf(v1 * inv_s, -448.0f), 448.0f)) * s;
                        oh_base[blk * 32 + r_lane] = __float2half_rn(q0);
                        oh_base[blk * 32 + 16 + r_lane] = __float2half_rn(q1);
                    }
                }
            } else if (h < nh) {
                float * oh = static_cast<float *>(out) + (size_t(t) * size_t(nh) + size_t(h)) * kTcDim + d_warp;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) oh[nt * 16 + r_lane] = acc[hc][nt][i] * inv;
            }
        }
    }
}

}  // namespace

bool ds41_dequant_ckv_fp4_to_f16(const void * ckv_cache, __half * ckv_f16, int row0, int n_rows, int D, cudaStream_t s) {
    if (!tqllm::has_bf16() || D != kTcDim || row0 < 0 || n_rows <= 0 || !ckv_cache || !ckv_f16) return false;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(ckv_cache) & 15u) == 0 &&
                           (reinterpret_cast<uintptr_t>(ckv_f16) & 15u) == 0;
    if (!aligned16) return false;
    const uint64_t gx = uint64_t(n_rows - 1) / 16u + 1u;
    if (gx * 256u > uint64_t(std::numeric_limits<uint32_t>::max())) return false;
    k_dequant_ckv_fp4_to_f16<<<unsigned(gx), 256, 0, s>>>(ckv_cache, ckv_f16, row0, n_rows);
    tqllm_hip::check_launch("ds41_dequant_ckv_fp4_to_f16");
    return true;
}

bool ds41_sparse_attn_mqa_tc_split(const float * q, const float * sinks, const void * swa_ring, const void * ckv_cache,
                                   const int * topk_ids, const int * topk_counts, float * part_acc, float * part_md,
                                   int nh, int D, int win, int ring_cap, int pos0, int max_topk,
                                   float scale, bool has_ckv, int split_k, cudaStream_t s,
                                   bool ckv_fp4, bool swa_fp16, const int * d_pos, int T) {
    const bool aligned16 = (reinterpret_cast<uintptr_t>(q) & 15u) == 0 &&
                           (reinterpret_cast<uintptr_t>(swa_ring) & 15u) == 0 &&
                           (!ckv_cache || (reinterpret_cast<uintptr_t>(ckv_cache) & 15u) == 0);
    if (!tqllm::has_bf16() || !q || !sinks || !swa_ring || !part_acc || !part_md ||
        !ckv_fp4 || (has_ckv && !ckv_cache) || (has_ckv && max_topk > 0 && (!topk_ids || !topk_counts)) ||
        D != kTcDim || nh < kTcHeads || T < 1 || T > 8 ||
        split_k < 2 || split_k > 32 || pos0 < 0 || pos0 > INT_MAX - T ||
        win <= 0 || ring_cap < win || ring_cap < T || ring_cap > INT_MAX / 2 ||
        max_topk < 0 || int64_t(win) + int64_t(max_topk) > int64_t(INT_MAX) - kTcTileN || !aligned16) {
        return false;
    }
    const uint64_t gx = (uint64_t(nh) + kTcHeads - 1) / kTcHeads;
    if (gx * 256u > uint64_t(std::numeric_limits<uint32_t>::max())) return false;
    const dim3 grid{unsigned(gx), unsigned(split_k), unsigned(T)};
    if (swa_fp16) {
        k_mqa_wmma_512_split<true><<<grid, 256, 0, s>>>(
            q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, part_acc, part_md,
            nh, win, ring_cap, pos0, max_topk, scale, has_ckv, pos0 % ring_cap, split_k, d_pos);
    } else {
        k_mqa_wmma_512_split<false><<<grid, 256, 0, s>>>(
            q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, part_acc, part_md,
            nh, win, ring_cap, pos0, max_topk, scale, has_ckv, pos0 % ring_cap, split_k, d_pos);
    }
    tqllm_hip::check_launch("ds41_sparse_attn_mqa_tc_split");
    return true;
}

bool ds41_sparse_attn_mqa_tc(const float * q, const float * sinks, const void * swa_ring, const void * ckv_cache,
                             const int * topk_ids, const int * topk_counts, float * out,
                             int nh, int D, int win, int ring_cap, int pos0, int max_topk,
                             float scale, bool has_ckv, int T, cudaStream_t s, bool ckv_fp4, bool swa_fp16,
                             bool fast_fp16, const __half * ckv_f16) {
    const bool use_h32 = fast_fp16 && swa_fp16 && (nh % kTcHeads32) == 0;
    const void * active_ckv = (use_h32 && ckv_f16) ? static_cast<const void *>(ckv_f16) : ckv_cache;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(q) & 15u) == 0 &&
                           (reinterpret_cast<uintptr_t>(swa_ring) & 15u) == 0 &&
                           (!active_ckv || (reinterpret_cast<uintptr_t>(active_ckv) & 15u) == 0);
    if (!tqllm::has_bf16() || !q || !sinks || !swa_ring || !out ||
        !ckv_fp4 || (has_ckv && !active_ckv) || (has_ckv && max_topk > 0 && (!topk_ids || !topk_counts)) ||
        D != kTcDim || nh < kTcHeads || T <= 1 || T > 65535 ||
        pos0 < 0 || pos0 > INT_MAX - T ||
        win <= 0 || ring_cap < win || ring_cap < T || ring_cap > INT_MAX / 2 ||
        max_topk < 0 || max_topk > kTcMaxIds || !aligned16) {
        return false;
    }
    if (use_h32) {
        const uint64_t gx = uint64_t(nh / kTcHeads32);
        if (gx * 256u > uint64_t(std::numeric_limits<uint32_t>::max())) return false;
        const dim3 grid32{unsigned(gx), unsigned(T)};
        if (ckv_f16) {
            k_mqa_wmma_512_h32<true, false><<<grid32, 256, 0, s>>>(
                q, sinks, swa_ring, active_ckv, topk_ids, topk_counts, out, nullptr,
                nh, win, ring_cap, pos0, max_topk, scale, has_ckv, pos0 % ring_cap);
        } else {
            k_mqa_wmma_512_h32<false, false><<<grid32, 256, 0, s>>>(
                q, sinks, swa_ring, active_ckv, topk_ids, topk_counts, out, nullptr,
                nh, win, ring_cap, pos0, max_topk, scale, has_ckv, pos0 % ring_cap);
        }
        tqllm_hip::check_launch("ds41_sparse_attn_mqa_tc");
        return true;
    }
    const uint64_t gx = (uint64_t(nh) + kTcHeads - 1) / kTcHeads;
    if (gx * 256u > uint64_t(std::numeric_limits<uint32_t>::max())) return false;
    const dim3 grid{unsigned(gx), unsigned(T)};
    if (swa_fp16) {
        k_mqa_wmma_512<true><<<grid, 256, 0, s>>>(
            q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, out,
            nh, win, ring_cap, pos0, max_topk, scale, has_ckv, pos0 % ring_cap);
    } else {
        k_mqa_wmma_512<false><<<grid, 256, 0, s>>>(
            q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, out,
            nh, win, ring_cap, pos0, max_topk, scale, has_ckv, pos0 % ring_cap);
    }
    tqllm_hip::check_launch("ds41_sparse_attn_mqa_tc");
    return true;
}

bool ds41_sparse_attn_mqa_tc_f16_fp8(const float * q, const float * sinks, const void * swa_ring, const void * ckv_cache,
                                     const __half * ckv_f16, const int * topk_ids, const int * topk_counts,
                                     __half * out_h, const float * rope_freqs, int nh, int D, int rd,
                                     int win, int ring_cap, int pos0, int max_topk, float scale, bool has_ckv,
                                     int T, cudaStream_t s, bool ckv_fp4, bool swa_fp16) {
    const void * active_ckv = ckv_f16 ? static_cast<const void *>(ckv_f16) : ckv_cache;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(q) & 15u) == 0 &&
                           (reinterpret_cast<uintptr_t>(swa_ring) & 15u) == 0 &&
                           (reinterpret_cast<uintptr_t>(out_h) & 15u) == 0 &&
                           (!active_ckv || (reinterpret_cast<uintptr_t>(active_ckv) & 15u) == 0);
    if (!tqllm::has_bf16() || !q || !sinks || !swa_ring || !out_h || !rope_freqs ||
        !ckv_fp4 || !swa_fp16 || (has_ckv && !active_ckv) || (has_ckv && max_topk > 0 && (!topk_ids || !topk_counts)) ||
        D != kTcDim || rd != 64 || nh < kTcHeads32 || (nh % kTcHeads32) != 0 ||
        T <= 1 || T > 65535 || pos0 < 0 || pos0 > INT_MAX - T || win <= 0 || ring_cap < win ||
        ring_cap < T || ring_cap > INT_MAX / 2 || max_topk < 0 || max_topk > kTcMaxIds || !aligned16) {
        return false;
    }
    const uint64_t gx = uint64_t(nh / kTcHeads32);
    if (gx * 256u > uint64_t(std::numeric_limits<uint32_t>::max())) return false;
    const dim3 grid32{unsigned(gx), unsigned(T)};
    if (ckv_f16) {
        k_mqa_wmma_512_h32<true, true><<<grid32, 256, 0, s>>>(
            q, sinks, swa_ring, active_ckv, topk_ids, topk_counts, out_h, rope_freqs,
            nh, win, ring_cap, pos0, max_topk, scale, has_ckv, pos0 % ring_cap);
    } else {
        k_mqa_wmma_512_h32<false, true><<<grid32, 256, 0, s>>>(
            q, sinks, swa_ring, active_ckv, topk_ids, topk_counts, out_h, rope_freqs,
            nh, win, ring_cap, pos0, max_topk, scale, has_ckv, pos0 % ring_cap);
    }
    tqllm_hip::check_launch("ds41_sparse_attn_mqa_tc_f16_fp8");
    return true;
}

}  // namespace tqllm_cuda
