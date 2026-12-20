#include "ds41_kernels.cuh"
#include "ds41_fp4_kv.cuh"
#include "common.cuh"
#include "device_caps.hpp"

#include <climits>
#include <cstdint>

namespace tqllm_cuda {
namespace {

constexpr int kTcHeads = 16;
constexpr int kTcHeads32 = 32;
constexpr int kTcDim = 512;
constexpr int kTcTileN = 16;
constexpr int kTcLdKv = 520;  // +8 halfs padding eliminates 32-bank conflicts on ldmatrix
constexpr int kTcMaxIds = 512;

#if !TQLLM_SM70_PATH

__device__ __forceinline__ float round_e4m3fn_dev(float x) {
    const uint32_t u = __float_as_uint(x);
    const uint32_t au = u & 0x7FFFFFFFu;
    if (au >= 0x7F800000u) return x;  // NaN / Inf
    const uint32_t sign = u & 0x80000000u;
    if (au >= 0x43E00000u) return __uint_as_float(sign | 0x43E00000u);  // clamp to +-448.0f
    if (au >= 0x3C800000u) {
        // Normal E4M3 range [2^-6, 448): round mantissa to 3 bits (ties-to-even); carry increments exponent cleanly.
        uint32_t rounded = (au + 0x0007FFFFu + ((au >> 20) & 1u)) & 0xFFF00000u;
        if (rounded > 0x43E00000u) rounded = 0x43E00000u;
        return __uint_as_float(sign | rounded);
    }
    const float best = rintf(__uint_as_float(au) * 512.0f) * 0.001953125f;
    return __uint_as_float(sign | __float_as_uint(best));
}

// Exact E8M0 power-of-2 ceiling scale s = 2^ceil(log2(q)) and exact reciprocal inv_s = 1/s
// for finite positive normal floats q in [2^-126, 2^126).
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

// Clamp finite values to the FP16 representable range so outlier inputs never convert to +/-Inf
// and trigger Inf * 0 -> NaN in Tensor Core MMA. Preserves non-finite sentinels if already present.
__device__ __forceinline__ float clamp_h16(float x) {
    return isfinite(x) ? fminf(fmaxf(x, -65504.0f), 65504.0f) : x;
}

// Split an FP32 pair into hi + residual FP16 halves (~22-bit mantissa precision, finite up to +/-131008).
__device__ __forceinline__ void split_f32_to_h2(float a, float b, uint32_t & hi, uint32_t & lo) {
    const __half2 h = __floats2half2_rn(clamp_h16(a), clamp_h16(b));
    const float2 hf = __half22float2(h);
    const float ra = isfinite(a) && isfinite(hf.x) ? clamp_h16(a - hf.x) : 0.0f;
    const float rb = isfinite(b) && isfinite(hf.y) ? clamp_h16(b - hf.y) : 0.0f;
    const __half2 l = __floats2half2_rn(ra, rb);
    hi = *reinterpret_cast<const uint32_t *>(&h);
    lo = *reinterpret_cast<const uint32_t *>(&l);
}

__device__ __forceinline__ uint32_t pack_h2_clamped(float a, float b) {
    const __half2 h = __floats2half2_rn(clamp_h16(a), clamp_h16(b));
    return *reinterpret_cast<const uint32_t *>(&h);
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

#endif

// Dual-FP16 residual-split Tensor Core FlashAttention MQA prefill kernel for D == 512:
// 16 heads per CTA, 8 warps (256 threads), 64 dims/warp, 16 KV rows per tile.
// Under reference_quant, CKV (E2M1*E4M3, <=6 sig bits) is exact in FP16 and SWA (E4M3*E8M0, <=4 sig bits) is exact
// above the FP16 subnormal floor (<=3e-8 abs error below); Q = Q_hi + Q_lo and P = P_hi + P_lo give ~22-24 bit precision.
template <bool CKV_FP4, bool SWA_FP16, bool DUAL_FP16 = true, int MIN_CTAS = 2>
__global__ void __launch_bounds__(256, MIN_CTAS) k_mqa_tc_512(
        const float * __restrict__ q, const float * __restrict__ sinks,
        const void * __restrict__ swa_ring, const void * __restrict__ ckv_cache,
        const int * __restrict__ topk_ids, const int * __restrict__ topk_counts,
        float * __restrict__ out, int nh, int win, int ring_cap, int pos0,
        int max_topk, float scale, bool has_ckv, int pos_mod) {
#if TQLLM_SM70_PATH
    __trap();  // mma.m16n8k16 and ldmatrix require sm_80+; host routes via has_mma_m16n8().
#else
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tg = lane & 3;
    const int h0 = blockIdx.x * kTcHeads;
    const int t = blockIdx.y;
    const int pos = pos0 + t;
    const int n_swa = min(pos + 1, win);
    const int n_comp = (has_ckv && ckv_cache) ? min(max(topk_counts[t], 0), max_topk) : 0;
    const int total = n_swa + n_comp;

    __shared__ __half kv_s[kTcTileN][kTcLdKv];  // 16,640 B
    __shared__ float s_part[8][16][16];         //  8,192 B
    __shared__ __half p_s_hi[16][16];           //    512 B
    __shared__ __half p_s_lo[DUAL_FP16 ? 16 : 1][DUAL_FP16 ? 16 : 1];  // 512 B (or 2 B when single-FP16)
    __shared__ float m_s[16];                   //     64 B
    __shared__ float den_s[16];                 //     64 B
    __shared__ float alpha_s[16];               //     64 B
    __shared__ int ids_s[kTcMaxIds];            //  2,048 B

    if (n_comp) {
        for (int i = tid; i < n_comp; i += 256) ids_s[i] = topk_ids[size_t(t) * max_topk + i];
    }
    if (tid < 16) {
        const int h = h0 + tid;
        const float sink = (h < nh) ? sinks[h] : -1e30f;
        const float m0 = fmaxf(sink, -1e30f);
        m_s[tid] = m0;
        den_s[tid] = expf(sink - m0);
    }

    // Load Q[h0..h0+15, warp*64..warp*64+63] into hi + lo FP16 MMA A-fragments (2x16 regs).
    uint32_t q_hi[4][4], q_lo[4][4];
    const int d_warp = warp * 64;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int d0 = d_warp + ks * 16 + tg * 2;
        const int h_lo = h0 + group;
        const int h_hi = h0 + group + 8;
        const float * p_lo = (h_lo < nh) ? (q + (size_t(t) * nh + h_lo) * kTcDim) : nullptr;
        const float * p_hi = (h_hi < nh) ? (q + (size_t(t) * nh + h_hi) * kTcDim) : nullptr;
        if constexpr (DUAL_FP16) {
            split_f32_to_h2(p_lo ? p_lo[d0] : 0.0f, p_lo ? p_lo[d0 + 1] : 0.0f, q_hi[ks][0], q_lo[ks][0]);
            split_f32_to_h2(p_hi ? p_hi[d0] : 0.0f, p_hi ? p_hi[d0 + 1] : 0.0f, q_hi[ks][1], q_lo[ks][1]);
            split_f32_to_h2(p_lo ? p_lo[d0 + 8] : 0.0f, p_lo ? p_lo[d0 + 9] : 0.0f, q_hi[ks][2], q_lo[ks][2]);
            split_f32_to_h2(p_hi ? p_hi[d0 + 8] : 0.0f, p_hi ? p_hi[d0 + 9] : 0.0f, q_hi[ks][3], q_lo[ks][3]);
        } else {
            q_hi[ks][0] = pack_h2_clamped(p_lo ? p_lo[d0] : 0.0f, p_lo ? p_lo[d0 + 1] : 0.0f);
            q_hi[ks][1] = pack_h2_clamped(p_hi ? p_hi[d0] : 0.0f, p_hi ? p_hi[d0 + 1] : 0.0f);
            q_hi[ks][2] = pack_h2_clamped(p_lo ? p_lo[d0 + 8] : 0.0f, p_lo ? p_lo[d0 + 9] : 0.0f);
            q_hi[ks][3] = pack_h2_clamped(p_hi ? p_hi[d0 + 8] : 0.0f, p_hi ? p_hi[d0 + 9] : 0.0f);
        }
    }

    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    // Duplicate 16-entry E2M1 FP16 bit LUT in both half-warps (lane & 15) so width-16 shuffles
    // remain converged on partial tiles and SWA/CKV seams where one half-warp takes another branch.
    uint32_t e2m1_lut = 0u;
    {
        const uint32_t m = lane & 7u;
        const uint32_t mag = m <= 1u ? (m ? 0x3800u : 0u) : (0x3800u + (m << 9));
        e2m1_lut = ((lane & 8u) << 12) | mag;
    }

    int first = pos_mod + t + 1 - n_swa;
    if (first < 0) first += ring_cap;
    if (first >= ring_cap) first -= ring_cap;
    __syncthreads();

    constexpr size_t kCkvFp4RowBytes = ds41_fp4_row_bytes(kTcDim, 16);

    for (int base = 0; base < total; base += kTcTileN) {
        const int count = min(kTcTileN, total - base);

        // 16 threads per row (r_load = tid >> 4, c_blk = tid & 15 -> 32 elements = 2 FP4 blocks per thread).
        const int r_load = tid >> 4;
        const int c_blk = tid & 15;
        const int col0 = c_blk * 32;
        if (r_load < count) {
            const int k_idx = base + r_load;
            if (k_idx < n_swa) {
                int slot = first + k_idx;
                if (slot >= ring_cap) slot -= ring_cap;
                if constexpr (SWA_FP16) {
                    const uint4 * src = reinterpret_cast<const uint4 *>(
                        static_cast<const __half *>(swa_ring) + size_t(slot) * kTcDim + col0);
                    uint4 * dst = reinterpret_cast<uint4 *>(&kv_s[r_load][col0]);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) dst[i] = src[i];
                } else {
                    const float4 * src = reinterpret_cast<const float4 *>(
                        static_cast<const float *>(swa_ring) + size_t(slot) * kTcDim + col0);
                    __half2 * dst = reinterpret_cast<__half2 *>(&kv_s[r_load][col0]);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float4 f = src[i];
                        dst[2 * i] = __floats2half2_rn(clamp_h16(f.x), clamp_h16(f.y));
                        dst[2 * i + 1] = __floats2half2_rn(clamp_h16(f.z), clamp_h16(f.w));
                    }
                }
            } else {
                const int cid = ids_s[k_idx - n_swa];
                if constexpr (CKV_FP4) {
                    const unsigned half_mask = 0xffffu << (lane & 16);  // branch is uniform per half-warp
                    const uint8_t * row_ptr = static_cast<const uint8_t *>(ckv_cache) + size_t(cid) * kCkvFp4RowBytes;
                    const uint4 nib4 = reinterpret_cast<const uint4 *>(row_ptr)[c_blk];
                    const uint16_t sc2 = reinterpret_cast<const uint16_t *>(row_ptr + 256u)[c_blk];
                    const __half2 sc0 = __half2half2(decode_e4m3_pos_h(sc2));
                    const __half2 sc1 = __half2half2(decode_e4m3_pos_h(sc2 >> 8));
                    const uint32_t words[4] = {nib4.x, nib4.y, nib4.z, nib4.w};
                    __half2 * dst = reinterpret_cast<__half2 *>(&kv_s[r_load][col0]);
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const __half2 sc = (w < 2) ? sc0 : sc1;
                        const uint32_t v = words[w];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t byte = (v >> (j * 8)) & 0xffu;
                            const uint32_t h0_b = __shfl_sync(half_mask, e2m1_lut, int(byte & 0xfu), 16);
                            const uint32_t h1_b = __shfl_sync(half_mask, e2m1_lut, int((byte >> 4) & 0xfu), 16);
                            const uint32_t packed = h0_b | (h1_b << 16);
                            dst[w * 4 + j] = __hmul2(*reinterpret_cast<const __half2 *>(&packed), sc);
                        }
                    }
                } else {
                    const float4 * src = reinterpret_cast<const float4 *>(
                        static_cast<const float *>(ckv_cache) + size_t(cid) * kTcDim + col0);
                    __half2 * dst = reinterpret_cast<__half2 *>(&kv_s[r_load][col0]);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float4 f = src[i];
                        dst[2 * i] = __floats2half2_rn(f.x, f.y);
                        dst[2 * i + 1] = __floats2half2_rn(f.z, f.w);
                    }
                }
            }
        } else {
            uint4 * dst = reinterpret_cast<uint4 *>(&kv_s[r_load][col0]);
            const uint4 zero = make_uint4(0, 0, 0, 0);
            #pragma unroll
            for (int i = 0; i < 4; ++i) dst[i] = zero;
        }
        __syncthreads();

        // QK^T partial: S_w[16, 16] = (Q_hi + Q_lo)[16, 64] * K_w[16, 64]^T
        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int d0 = d_warp + ks * 16;
            uint32_t b[2];
            {
                const int r_ld = lane & 7;
                const int c_ld = d0 + ((lane & 8) ? 8 : 0);
                tqllm_dev::ldsm<2, false>(b, &kv_s[r_ld][c_ld]);
                tqllm_dev::mma_f16(s0, q_hi[ks][0], q_hi[ks][1], q_hi[ks][2], q_hi[ks][3], b[0], b[1]);
                if constexpr (DUAL_FP16) {
                    tqllm_dev::mma_f16(s0, q_lo[ks][0], q_lo[ks][1], q_lo[ks][2], q_lo[ks][3], b[0], b[1]);
                }
            }
            {
                const int r_ld = 8 + (lane & 7);
                const int c_ld = d0 + ((lane & 8) ? 8 : 0);
                tqllm_dev::ldsm<2, false>(b, &kv_s[r_ld][c_ld]);
                tqllm_dev::mma_f16(s1, q_hi[ks][0], q_hi[ks][1], q_hi[ks][2], q_hi[ks][3], b[0], b[1]);
                if constexpr (DUAL_FP16) {
                    tqllm_dev::mma_f16(s1, q_lo[ks][0], q_lo[ks][1], q_lo[ks][2], q_lo[ks][3], b[0], b[1]);
                }
            }
        }
        s_part[warp][group][2 * tg] = s0[0];
        s_part[warp][group][2 * tg + 1] = s0[1];
        s_part[warp][group + 8][2 * tg] = s0[2];
        s_part[warp][group + 8][2 * tg + 1] = s0[3];
        s_part[warp][group][8 + 2 * tg] = s1[0];
        s_part[warp][group][8 + 2 * tg + 1] = s1[1];
        s_part[warp][group + 8][8 + 2 * tg] = s1[2];
        s_part[warp][group + 8][8 + 2 * tg + 1] = s1[3];
        __syncthreads();

        // Reduce 16 heads x 16 keys across 8 warps and compute split softmax weights P = P_hi + P_lo.
        {
            const int h_loc = tid >> 4;
            const int r_loc = tid & 15;
            float dot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) dot += s_part[w][h_loc][r_loc];
            const float sc = (r_loc < count) ? (dot * scale) : -INFINITY;
            float tmax = sc;
            #pragma unroll
            for (int o = 8; o; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o, 16));
            const float old_m = __shfl_sync(0xffffffffu, (r_loc == 0) ? m_s[h_loc] : 0.0f, 0, 16);
            const float new_m = fmaxf(old_m, tmax);
            const float alpha = (old_m == new_m) ? 1.0f : expf(old_m - new_m);
            const float pw = (r_loc < count) ? expf(sc - new_m) : 0.0f;
            float psum = pw;
            #pragma unroll
            for (int o = 8; o; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o, 16);
            if (r_loc == 0) {
                alpha_s[h_loc] = alpha;
                m_s[h_loc] = new_m;
                den_s[h_loc] = den_s[h_loc] * alpha + psum;
            }
            const __half ph = __float2half_rn(pw);
            p_s_hi[h_loc][r_loc] = ph;
            if constexpr (DUAL_FP16) {
                const float pf = __half2float(ph);
                p_s_lo[h_loc][r_loc] = __float2half_rn(isfinite(pf) ? (pw - pf) : 0.0f);
            }
        }
        __syncthreads();

        // Rescale O accumulators and accumulate PV: O[16, 64] += (P_hi + P_lo)[16, 16] * V[16, 64].
        const float a_lo = alpha_s[group];
        const float a_hi = alpha_s[group + 8];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            acc[nt][0] *= a_lo;
            acc[nt][1] *= a_lo;
            acc[nt][2] *= a_hi;
            acc[nt][3] *= a_hi;
        }
        uint32_t ph[4], pl[4];
        {
            const int r_ld = lane & 15;
            const int c_ld = (lane & 16) ? 8 : 0;
            tqllm_dev::ldsm<4, false>(ph, &p_s_hi[r_ld][c_ld]);
            if constexpr (DUAL_FP16) {
                tqllm_dev::ldsm<4, false>(pl, &p_s_lo[r_ld][c_ld]);
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int col_n = d_warp + nt * 8;
            uint32_t v[2];
            tqllm_dev::ldsm<2, true>(v, &kv_s[lane & 15][col_n]);
            tqllm_dev::mma_f16(acc[nt], ph[0], ph[1], ph[2], ph[3], v[0], v[1]);
            if constexpr (DUAL_FP16) {
                tqllm_dev::mma_f16(acc[nt], pl[0], pl[1], pl[2], pl[3], v[0], v[1]);
            }
        }
        __syncthreads();
    }

    const float inv_lo = den_s[group] > 0.0f ? (1.0f / den_s[group]) : 0.0f;
    const float inv_hi = den_s[group + 8] > 0.0f ? (1.0f / den_s[group + 8]) : 0.0f;
    const int h_lo = h0 + group;
    const int h_hi = h0 + group + 8;
    float * o_lo = (h_lo < nh) ? (out + (size_t(t) * nh + h_lo) * kTcDim + d_warp) : nullptr;
    float * o_hi = (h_hi < nh) ? (out + (size_t(t) * nh + h_hi) * kTcDim + d_warp) : nullptr;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int c = nt * 8 + 2 * tg;
        if (o_lo) {
            o_lo[c] = acc[nt][0] * inv_lo;
            o_lo[c + 1] = acc[nt][1] * inv_lo;
        }
        if (o_hi) {
            o_hi[c] = acc[nt][2] * inv_hi;
            o_hi[c + 1] = acc[nt][3] * inv_hi;
        }
    }
#endif
}

// Dual-FP16 residual-split Tensor Core Split-K FlashDecoding kernel for T = 1..8, D == 512, compact FP4 CKV.
// Writes un-normalized partial accumulators and (m, den) for k_sparse_attn_mqa_reduce.
template <bool SWA_FP16>
__global__ void __launch_bounds__(256, 2) k_mqa_tc_512_split_fp4(
        const float * __restrict__ q, const float * __restrict__ sinks,
        const void * __restrict__ swa_ring, const void * __restrict__ ckv_cache,
        const int * __restrict__ topk_ids, const int * __restrict__ topk_counts,
        float * __restrict__ part_acc, float * __restrict__ part_md,
        int nh, int win, int ring_cap, int pos0, int max_topk,
        float scale, bool has_ckv, int pos_mod, int splits, const int * __restrict__ d_pos) {
#if TQLLM_SM70_PATH
    __trap();
#else
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tg = lane & 3;
    const int h0 = blockIdx.x * kTcHeads;
    const int sp = blockIdx.y;
    const int t = int(blockIdx.z);
    const int p0 = (d_pos ? *d_pos : pos0) + t;
    const int pm = d_pos ? (p0 % ring_cap) : ((pos_mod + t) % ring_cap);
    const int n_swa = min(p0 + 1, win);
    const int * tids = topk_ids + size_t(t) * size_t(max_topk);
    const int n_comp = (has_ckv && ckv_cache) ? min(max(topk_counts[t], 0), max_topk) : 0;
    const int total = n_swa + n_comp;
    const int chunk_k = (total + splits - 1) / splits;
    const int k0 = sp * chunk_k;
    const int k1 = min(total, k0 + chunk_k);
    const size_t t_sp_base = (size_t(t) * size_t(splits) + size_t(sp)) * size_t(nh);

    if (sp > 0 && k0 >= k1) {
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

    __shared__ __half kv_s[kTcTileN][kTcLdKv];  // 16,640 B
    __shared__ float s_part[8][16][16];         //  8,192 B
    __shared__ __half p_s_hi[16][16];           //    512 B
    __shared__ __half p_s_lo[16][16];           //    512 B
    __shared__ float m_s[16];                   //     64 B
    __shared__ float den_s[16];                 //     64 B
    __shared__ float alpha_s[16];               //     64 B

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

    uint32_t q_hi[4][4], q_lo[4][4];
    const int d_warp = warp * 64;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int d0 = d_warp + ks * 16 + tg * 2;
        const int h_lo = h0 + group;
        const int h_hi = h0 + group + 8;
        const float * p_lo = (h_lo < nh) ? (q + (size_t(t) * nh + h_lo) * kTcDim) : nullptr;
        const float * p_hi = (h_hi < nh) ? (q + (size_t(t) * nh + h_hi) * kTcDim) : nullptr;
        split_f32_to_h2(p_lo ? p_lo[d0] : 0.0f, p_lo ? p_lo[d0 + 1] : 0.0f, q_hi[ks][0], q_lo[ks][0]);
        split_f32_to_h2(p_hi ? p_hi[d0] : 0.0f, p_hi ? p_hi[d0 + 1] : 0.0f, q_hi[ks][1], q_lo[ks][1]);
        split_f32_to_h2(p_lo ? p_lo[d0 + 8] : 0.0f, p_lo ? p_lo[d0 + 9] : 0.0f, q_hi[ks][2], q_lo[ks][2]);
        split_f32_to_h2(p_hi ? p_hi[d0 + 8] : 0.0f, p_hi ? p_hi[d0 + 9] : 0.0f, q_hi[ks][3], q_lo[ks][3]);
    }

    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    uint32_t e2m1_lut = 0u;
    {
        const uint32_t m = lane & 7u;
        const uint32_t mag = m <= 1u ? (m ? 0x3800u : 0u) : (0x3800u + (m << 9));
        e2m1_lut = ((lane & 8u) << 12) | mag;
    }

    int first = pm + 1 - n_swa;
    if (first < 0) first += ring_cap;
    if (first >= ring_cap) first -= ring_cap;
    __syncthreads();

    constexpr size_t kCkvFp4RowBytes = ds41_fp4_row_bytes(kTcDim, 16);

    for (int base = k0; base < k1; base += kTcTileN) {
        const int count = min(kTcTileN, k1 - base);
        const int r_load = tid >> 4;
        const int c_blk = tid & 15;
        const int col0 = c_blk * 32;
        if (r_load < count) {
            const int k_idx = base + r_load;
            if (k_idx < n_swa) {
                int slot = first + k_idx;
                if (slot >= ring_cap) slot -= ring_cap;
                if constexpr (SWA_FP16) {
                    const uint4 * src = reinterpret_cast<const uint4 *>(
                        static_cast<const __half *>(swa_ring) + size_t(slot) * kTcDim + col0);
                    uint4 * dst = reinterpret_cast<uint4 *>(&kv_s[r_load][col0]);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) dst[i] = src[i];
                } else {
                    const float4 * src = reinterpret_cast<const float4 *>(
                        static_cast<const float *>(swa_ring) + size_t(slot) * kTcDim + col0);
                    __half2 * dst = reinterpret_cast<__half2 *>(&kv_s[r_load][col0]);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float4 f = src[i];
                        dst[2 * i] = __floats2half2_rn(clamp_h16(f.x), clamp_h16(f.y));
                        dst[2 * i + 1] = __floats2half2_rn(clamp_h16(f.z), clamp_h16(f.w));
                    }
                }
            } else {
                const int cid = __ldg(tids + (k_idx - n_swa));
                const unsigned half_mask = 0xffffu << (lane & 16);
                const uint8_t * row_ptr = static_cast<const uint8_t *>(ckv_cache) + size_t(cid) * kCkvFp4RowBytes;
                const uint4 nib4 = reinterpret_cast<const uint4 *>(row_ptr)[c_blk];
                const uint16_t sc2 = reinterpret_cast<const uint16_t *>(row_ptr + 256u)[c_blk];
                const __half2 sc0 = __half2half2(decode_e4m3_pos_h(sc2));
                const __half2 sc1 = __half2half2(decode_e4m3_pos_h(sc2 >> 8));
                const uint32_t words[4] = {nib4.x, nib4.y, nib4.z, nib4.w};
                __half2 * dst = reinterpret_cast<__half2 *>(&kv_s[r_load][col0]);
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const __half2 sc = (w < 2) ? sc0 : sc1;
                    const uint32_t v = words[w];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t byte = (v >> (j * 8)) & 0xffu;
                        const uint32_t h0_b = __shfl_sync(half_mask, e2m1_lut, int(byte & 0xfu), 16);
                        const uint32_t h1_b = __shfl_sync(half_mask, e2m1_lut, int((byte >> 4) & 0xfu), 16);
                        const uint32_t packed = h0_b | (h1_b << 16);
                        dst[w * 4 + j] = __hmul2(*reinterpret_cast<const __half2 *>(&packed), sc);
                    }
                }
            }
        } else {
            uint4 * dst = reinterpret_cast<uint4 *>(&kv_s[r_load][col0]);
            const uint4 zero = make_uint4(0, 0, 0, 0);
            #pragma unroll
            for (int i = 0; i < 4; ++i) dst[i] = zero;
        }
        __syncthreads();

        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int d0 = d_warp + ks * 16;
            uint32_t b[2];
            {
                const int r_ld = lane & 7;
                const int c_ld = d0 + ((lane & 8) ? 8 : 0);
                tqllm_dev::ldsm<2, false>(b, &kv_s[r_ld][c_ld]);
                tqllm_dev::mma_f16(s0, q_hi[ks][0], q_hi[ks][1], q_hi[ks][2], q_hi[ks][3], b[0], b[1]);
                tqllm_dev::mma_f16(s0, q_lo[ks][0], q_lo[ks][1], q_lo[ks][2], q_lo[ks][3], b[0], b[1]);
            }
            {
                const int r_ld = 8 + (lane & 7);
                const int c_ld = d0 + ((lane & 8) ? 8 : 0);
                tqllm_dev::ldsm<2, false>(b, &kv_s[r_ld][c_ld]);
                tqllm_dev::mma_f16(s1, q_hi[ks][0], q_hi[ks][1], q_hi[ks][2], q_hi[ks][3], b[0], b[1]);
                tqllm_dev::mma_f16(s1, q_lo[ks][0], q_lo[ks][1], q_lo[ks][2], q_lo[ks][3], b[0], b[1]);
            }
        }
        s_part[warp][group][2 * tg] = s0[0];
        s_part[warp][group][2 * tg + 1] = s0[1];
        s_part[warp][group + 8][2 * tg] = s0[2];
        s_part[warp][group + 8][2 * tg + 1] = s0[3];
        s_part[warp][group][8 + 2 * tg] = s1[0];
        s_part[warp][group][8 + 2 * tg + 1] = s1[1];
        s_part[warp][group + 8][8 + 2 * tg] = s1[2];
        s_part[warp][group + 8][8 + 2 * tg + 1] = s1[3];
        __syncthreads();

        {
            const int h_loc = tid >> 4;
            const int r_loc = tid & 15;
            float dot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) dot += s_part[w][h_loc][r_loc];
            const float sc = (r_loc < count) ? (dot * scale) : -INFINITY;
            float tmax = sc;
            #pragma unroll
            for (int o = 8; o; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o, 16));
            const float old_m = __shfl_sync(0xffffffffu, (r_loc == 0) ? m_s[h_loc] : 0.0f, 0, 16);
            const float new_m = fmaxf(old_m, tmax);
            const float alpha = (old_m == new_m) ? 1.0f : expf(old_m - new_m);
            const float pw = (r_loc < count) ? expf(sc - new_m) : 0.0f;
            float psum = pw;
            #pragma unroll
            for (int o = 8; o; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o, 16);
            if (r_loc == 0) {
                alpha_s[h_loc] = alpha;
                m_s[h_loc] = new_m;
                den_s[h_loc] = den_s[h_loc] * alpha + psum;
            }
            const __half ph = __float2half_rn(pw);
            const float pf = __half2float(ph);
            p_s_hi[h_loc][r_loc] = ph;
            p_s_lo[h_loc][r_loc] = __float2half_rn(isfinite(pf) ? (pw - pf) : 0.0f);
        }
        __syncthreads();

        const float a_lo = alpha_s[group];
        const float a_hi = alpha_s[group + 8];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            acc[nt][0] *= a_lo;
            acc[nt][1] *= a_lo;
            acc[nt][2] *= a_hi;
            acc[nt][3] *= a_hi;
        }
        uint32_t ph[4], pl[4];
        {
            const int r_ld = lane & 15;
            const int c_ld = (lane & 16) ? 8 : 0;
            tqllm_dev::ldsm<4, false>(ph, &p_s_hi[r_ld][c_ld]);
            tqllm_dev::ldsm<4, false>(pl, &p_s_lo[r_ld][c_ld]);
        }
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int col_n = d_warp + nt * 8;
            uint32_t v[2];
            tqllm_dev::ldsm<2, true>(v, &kv_s[lane & 15][col_n]);
            tqllm_dev::mma_f16(acc[nt], ph[0], ph[1], ph[2], ph[3], v[0], v[1]);
            tqllm_dev::mma_f16(acc[nt], pl[0], pl[1], pl[2], pl[3], v[0], v[1]);
        }
        __syncthreads();
    }

    if (tid < 16) {
        const int h = h0 + tid;
        if (h < nh) {
            const size_t slot = t_sp_base + size_t(h);
            part_md[slot * 2 + 0] = m_s[tid];
            part_md[slot * 2 + 1] = den_s[tid];
        }
    }
    const int h_lo = h0 + group;
    const int h_hi = h0 + group + 8;
    float * o_lo = (h_lo < nh) ? (part_acc + (t_sp_base + size_t(h_lo)) * kTcDim + d_warp) : nullptr;
    float * o_hi = (h_hi < nh) ? (part_acc + (t_sp_base + size_t(h_hi)) * kTcDim + d_warp) : nullptr;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int c = nt * 8 + 2 * tg;
        if (o_lo) {
            o_lo[c] = acc[nt][0];
            o_lo[c + 1] = acc[nt][1];
        }
        if (o_hi) {
            o_hi[c] = acc[nt][2];
            o_hi[c + 1] = acc[nt][3];
        }
    }
#endif
}

__global__ void __launch_bounds__(256, 4) k_dequant_ckv_fp4_to_f16(
        const void * __restrict__ ckv_cache, __half * __restrict__ ckv_f16, int row0, int n_rows) {
#if TQLLM_SM70_PATH
    __trap();
#else
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int r_loc = tid >> 4;
    const int c_blk = tid & 15;
    const size_t rel_row = size_t(blockIdx.x) * 16u + size_t(r_loc);
    const size_t row = size_t(row0) + min(rel_row, size_t(n_rows - 1));
    const uint32_t m = lane & 7u;
    const uint32_t mag = m <= 1u ? (m ? 0x3800u : 0u) : (0x3800u + (m << 9));
    const uint32_t e2m1_lut = ((lane & 8u) << 12) | mag;
    constexpr size_t kCkvFp4RowBytes = ds41_fp4_row_bytes(kTcDim, 16);
    const uint8_t * row_ptr = static_cast<const uint8_t *>(ckv_cache) + row * kCkvFp4RowBytes;
    const uint4 nib4 = reinterpret_cast<const uint4 *>(row_ptr)[c_blk];
    const uint16_t sc2 = reinterpret_cast<const uint16_t *>(row_ptr + 256u)[c_blk];
    const __half2 sc0 = __half2half2(decode_e4m3_pos_h(sc2));
    const __half2 sc1 = __half2half2(decode_e4m3_pos_h(sc2 >> 8));
    const uint32_t words[4] = {nib4.x, nib4.y, nib4.z, nib4.w};
    __half2 out_h2[16];
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const __half2 sc = (w < 2) ? sc0 : sc1;
        const uint32_t v = words[w];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t byte = (v >> (j * 8)) & 0xffu;
            const uint32_t h0_b = __shfl_sync(0xffffffffu, e2m1_lut, int(byte & 0xfu), 16);
            const uint32_t h1_b = __shfl_sync(0xffffffffu, e2m1_lut, int((byte >> 4) & 0xfu), 16);
            const uint32_t packed = h0_b | (h1_b << 16);
            out_h2[w * 4 + j] = __hmul2(*reinterpret_cast<const __half2 *>(&packed), sc);
        }
    }
    if (rel_row < size_t(n_rows)) {
        const uint4 * src_u4 = reinterpret_cast<const uint4 *>(out_h2);
        uint4 * dst_u4 = reinterpret_cast<uint4 *>(ckv_f16 + row * size_t(kTcDim) + c_blk * 32);
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst_u4[i] = src_u4[i];
    }
#endif
}

// 32-head/CTA single-FP16 FlashAttention MQA prefill kernel for D == 512 using FP32 mma.m16n8k16 + ldsm_x4:
// optionally reads pre-dequantized FP16 CKV and optionally fuses inverse RoPE + block-32 E4M3FN rounding -> __half.
template <bool CKV_IS_F16, bool SWA_FP16, bool FUSED_ROPE_FP8_F16>
__global__ void __launch_bounds__(256, 2) k_mqa_tc_512_h32(
        const float * __restrict__ q, const float * __restrict__ sinks,
        const void * __restrict__ swa_ring, const void * __restrict__ ckv_ptr,
        const int * __restrict__ topk_ids, const int * __restrict__ topk_counts,
        void * __restrict__ out, const float * __restrict__ rope_freqs,
        int nh, int win, int ring_cap, int pos0, int max_topk,
        float scale, bool has_ckv, int pos_mod) {
#if TQLLM_SM70_PATH
    __trap();
#else
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tg = lane & 3;
    const int h0 = int(blockIdx.x) * kTcHeads32;
    const int t = int(blockIdx.y);
    const int pos = pos0 + t;
    const int n_swa = min(pos + 1, win);
    const int n_comp = (has_ckv && ckv_ptr) ? min(max(topk_counts[t], 0), max_topk) : 0;
    const int total = n_swa + n_comp;

    __shared__ __half kv_s[kTcTileN][kTcLdKv];  // 16,640 B
    __shared__ float s_part[8][32][17];          // 17,408 B
    __shared__ __half p_s_hi[32][16];            //  1,024 B
    __shared__ float m_s[32];                    //    128 B
    __shared__ float den_s[32];                  //    128 B
    __shared__ float alpha_s[32];                //    128 B
    __shared__ int ids_s[kTcMaxIds];             //  2,048 B

    if (n_comp) {
        for (int i = tid; i < n_comp; i += 256) ids_s[i] = topk_ids[size_t(t) * max_topk + i];
    }
    if (tid < 32) {
        const int h = h0 + tid;
        const float sink = (h < nh) ? sinks[h] : -1e30f;
        const float m0 = fmaxf(sink, -1e30f);
        m_s[tid] = m0;
        den_s[tid] = expf(sink - m0);
    }

    uint32_t q_hi[2][4][4];
    const int d_warp = warp * 64;
    #pragma unroll
    for (int hc = 0; hc < 2; ++hc) {
        const int h_lo = h0 + hc * 16 + group;
        const int h_hi = h0 + hc * 16 + group + 8;
        const float * p_lo = (h_lo < nh) ? (q + (size_t(t) * nh + h_lo) * kTcDim) : nullptr;
        const float * p_hi = (h_hi < nh) ? (q + (size_t(t) * nh + h_hi) * kTcDim) : nullptr;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int d0 = d_warp + ks * 16 + tg * 2;
            q_hi[hc][ks][0] = pack_h2_clamped(p_lo ? p_lo[d0] : 0.0f, p_lo ? p_lo[d0 + 1] : 0.0f);
            q_hi[hc][ks][1] = pack_h2_clamped(p_hi ? p_hi[d0] : 0.0f, p_hi ? p_hi[d0 + 1] : 0.0f);
            q_hi[hc][ks][2] = pack_h2_clamped(p_lo ? p_lo[d0 + 8] : 0.0f, p_lo ? p_lo[d0 + 9] : 0.0f);
            q_hi[hc][ks][3] = pack_h2_clamped(p_hi ? p_hi[d0 + 8] : 0.0f, p_hi ? p_hi[d0 + 9] : 0.0f);
        }
    }

    float acc[2][8][4];
    #pragma unroll
    for (int hc = 0; hc < 2; ++hc) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            acc[hc][nt][0] = 0.0f;
            acc[hc][nt][1] = 0.0f;
            acc[hc][nt][2] = 0.0f;
            acc[hc][nt][3] = 0.0f;
        }
    }

    uint32_t e2m1_lut = 0u;
    if constexpr (!CKV_IS_F16) {
        const uint32_t m = lane & 7u;
        const uint32_t mag = m <= 1u ? (m ? 0x3800u : 0u) : (0x3800u + (m << 9));
        e2m1_lut = ((lane & 8u) << 12) | mag;
    }

    int first = pos_mod + t + 1 - n_swa;
    if (first < 0) first += ring_cap;
    if (first >= ring_cap) first -= ring_cap;
    __syncthreads();

    constexpr size_t kCkvFp4RowBytes = ds41_fp4_row_bytes(kTcDim, 16);
    const int r_b4 = ((lane & 16) ? 8 : 0) + (lane & 7);
    const int c_b4 = (lane & 8) ? 8 : 0;
    const int r_p = lane & 15;
    const int c_p = (lane & 16) ? 8 : 0;
    const int r_v4 = lane & 15;
    const int c_v4 = (lane & 16) ? 8 : 0;

    for (int base = 0; base < total; base += kTcTileN) {
        const int count = min(kTcTileN, total - base);
        const int r_load = tid >> 4;
        const int c_blk = tid & 15;
        const int col0 = c_blk * 32;
        if (r_load < count) {
            const int k_idx = base + r_load;
            if (k_idx < n_swa) {
                int slot = first + k_idx;
                if (slot >= ring_cap) slot -= ring_cap;
                if constexpr (SWA_FP16) {
                    const uint4 * src = reinterpret_cast<const uint4 *>(
                        static_cast<const __half *>(swa_ring) + size_t(slot) * kTcDim + col0);
                    uint4 * dst = reinterpret_cast<uint4 *>(&kv_s[r_load][col0]);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) dst[i] = src[i];
                } else {
                    const float4 * src = reinterpret_cast<const float4 *>(
                        static_cast<const float *>(swa_ring) + size_t(slot) * kTcDim + col0);
                    __half2 * dst = reinterpret_cast<__half2 *>(&kv_s[r_load][col0]);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float4 f = src[i];
                        dst[2 * i] = __floats2half2_rn(clamp_h16(f.x), clamp_h16(f.y));
                        dst[2 * i + 1] = __floats2half2_rn(clamp_h16(f.z), clamp_h16(f.w));
                    }
                }
            } else {
                const int cid = ids_s[k_idx - n_swa];
                if constexpr (CKV_IS_F16) {
                    const uint4 * src = reinterpret_cast<const uint4 *>(
                        static_cast<const __half *>(ckv_ptr) + size_t(cid) * kTcDim + col0);
                    uint4 * dst = reinterpret_cast<uint4 *>(&kv_s[r_load][col0]);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) dst[i] = src[i];
                } else {
                    const unsigned half_mask = 0xffffu << (lane & 16);
                    const uint8_t * row_ptr = static_cast<const uint8_t *>(ckv_ptr) + size_t(cid) * kCkvFp4RowBytes;
                    const uint4 nib4 = reinterpret_cast<const uint4 *>(row_ptr)[c_blk];
                    const uint16_t sc2 = reinterpret_cast<const uint16_t *>(row_ptr + 256u)[c_blk];
                    const __half2 sc0 = __half2half2(decode_e4m3_pos_h(sc2));
                    const __half2 sc1 = __half2half2(decode_e4m3_pos_h(sc2 >> 8));
                    const uint32_t words[4] = {nib4.x, nib4.y, nib4.z, nib4.w};
                    __half2 * dst = reinterpret_cast<__half2 *>(&kv_s[r_load][col0]);
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const __half2 sc = (w < 2) ? sc0 : sc1;
                        const uint32_t v = words[w];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t byte = (v >> (j * 8)) & 0xffu;
                            const uint32_t h0_b = __shfl_sync(half_mask, e2m1_lut, int(byte & 0xfu), 16);
                            const uint32_t h1_b = __shfl_sync(half_mask, e2m1_lut, int((byte >> 4) & 0xfu), 16);
                            const uint32_t packed = h0_b | (h1_b << 16);
                            dst[w * 4 + j] = __hmul2(*reinterpret_cast<const __half2 *>(&packed), sc);
                        }
                    }
                }
            }
        } else {
            uint4 * dst = reinterpret_cast<uint4 *>(&kv_s[r_load][col0]);
            const uint4 zero = make_uint4(0, 0, 0, 0);
            #pragma unroll
            for (int i = 0; i < 4; ++i) dst[i] = zero;
        }
        __syncthreads();

        float s0_0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, s1_0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s0_1[4] = {0.0f, 0.0f, 0.0f, 0.0f}, s1_1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int d0 = d_warp + ks * 16;
            uint32_t b4[4];
            tqllm_dev::ldsm_x4(b4, &kv_s[r_b4][d0 + c_b4]);
            tqllm_dev::mma_f16(s0_0, q_hi[0][ks][0], q_hi[0][ks][1], q_hi[0][ks][2], q_hi[0][ks][3], b4[0], b4[1]);
            tqllm_dev::mma_f16(s1_0, q_hi[0][ks][0], q_hi[0][ks][1], q_hi[0][ks][2], q_hi[0][ks][3], b4[2], b4[3]);
            tqllm_dev::mma_f16(s0_1, q_hi[1][ks][0], q_hi[1][ks][1], q_hi[1][ks][2], q_hi[1][ks][3], b4[0], b4[1]);
            tqllm_dev::mma_f16(s1_1, q_hi[1][ks][0], q_hi[1][ks][1], q_hi[1][ks][2], q_hi[1][ks][3], b4[2], b4[3]);
        }
        s_part[warp][group][2 * tg] = s0_0[0];
        s_part[warp][group][2 * tg + 1] = s0_0[1];
        s_part[warp][group + 8][2 * tg] = s0_0[2];
        s_part[warp][group + 8][2 * tg + 1] = s0_0[3];
        s_part[warp][group][8 + 2 * tg] = s1_0[0];
        s_part[warp][group][8 + 2 * tg + 1] = s1_0[1];
        s_part[warp][group + 8][8 + 2 * tg] = s1_0[2];
        s_part[warp][group + 8][8 + 2 * tg + 1] = s1_0[3];
        s_part[warp][16 + group][2 * tg] = s0_1[0];
        s_part[warp][16 + group][2 * tg + 1] = s0_1[1];
        s_part[warp][24 + group][2 * tg] = s0_1[2];
        s_part[warp][24 + group][2 * tg + 1] = s0_1[3];
        s_part[warp][16 + group][8 + 2 * tg] = s1_1[0];
        s_part[warp][16 + group][8 + 2 * tg + 1] = s1_1[1];
        s_part[warp][24 + group][8 + 2 * tg] = s1_1[2];
        s_part[warp][24 + group][8 + 2 * tg + 1] = s1_1[3];
        __syncthreads();

        #pragma unroll
        for (int hc = 0; hc < 2; ++hc) {
            const int h_loc = hc * 16 + (tid >> 4);
            const int r_loc = tid & 15;
            float dot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) dot += s_part[w][h_loc][r_loc];
            const float sc = (r_loc < count) ? (dot * scale) : -INFINITY;
            float tmax = sc;
            #pragma unroll
            for (int o = 8; o; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o, 16));
            const float old_m = __shfl_sync(0xffffffffu, (r_loc == 0) ? m_s[h_loc] : 0.0f, 0, 16);
            const float new_m = fmaxf(old_m, tmax);
            const float alpha = (old_m == new_m) ? 1.0f : expf(old_m - new_m);
            const float pw = (r_loc < count) ? expf(sc - new_m) : 0.0f;
            float psum = pw;
            #pragma unroll
            for (int o = 8; o; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o, 16);
            if (r_loc == 0) {
                alpha_s[h_loc] = alpha;
                m_s[h_loc] = new_m;
                den_s[h_loc] = den_s[h_loc] * alpha + psum;
            }
            p_s_hi[h_loc][r_loc] = __float2half_rn(pw);
        }
        __syncthreads();

        uint32_t ph0[4], ph1[4];
        tqllm_dev::ldsm<4, false>(ph0, &p_s_hi[r_p][c_p]);
        tqllm_dev::ldsm<4, false>(ph1, &p_s_hi[16 + r_p][c_p]);
        #pragma unroll
        for (int hc = 0; hc < 2; ++hc) {
            const float a_lo = alpha_s[hc * 16 + group];
            const float a_hi = alpha_s[hc * 16 + group + 8];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                acc[hc][nt][0] *= a_lo;
                acc[hc][nt][1] *= a_lo;
                acc[hc][nt][2] *= a_hi;
                acc[hc][nt][3] *= a_hi;
            }
        }
        #pragma unroll
        for (int np = 0; np < 4; ++np) {
            const int col_n = d_warp + np * 16;
            uint32_t vb[4];
            tqllm_dev::ldsm_x4_t(vb, &kv_s[r_v4][col_n + c_v4]);
            const int nt0 = 2 * np, nt1 = nt0 + 1;
            tqllm_dev::mma_f16(acc[0][nt0], ph0[0], ph0[1], ph0[2], ph0[3], vb[0], vb[1]);
            tqllm_dev::mma_f16(acc[0][nt1], ph0[0], ph0[1], ph0[2], ph0[3], vb[2], vb[3]);
            tqllm_dev::mma_f16(acc[1][nt0], ph1[0], ph1[1], ph1[2], ph1[3], vb[0], vb[1]);
            tqllm_dev::mma_f16(acc[1][nt1], ph1[0], ph1[1], ph1[2], ph1[3], vb[2], vb[3]);
        }
        __syncthreads();
    }

    float cv_r[8], sv_r[8];
    if constexpr (FUSED_ROPE_FP8_F16) {
        if (warp == 7) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const float ang = float(pos) * rope_freqs[nt * 4 + tg];
                sincosf(ang, &sv_r[nt], &cv_r[nt]);
                sv_r[nt] = -sv_r[nt];
            }
        }
    }

    #pragma unroll
    for (int hc = 0; hc < 2; ++hc) {
        const float inv_lo = den_s[hc * 16 + group] > 0.0f ? (1.0f / den_s[hc * 16 + group]) : 0.0f;
        const float inv_hi = den_s[hc * 16 + group + 8] > 0.0f ? (1.0f / den_s[hc * 16 + group + 8]) : 0.0f;
        const int h_lo = h0 + hc * 16 + group;
        const int h_hi = h0 + hc * 16 + group + 8;
        if constexpr (FUSED_ROPE_FP8_F16) {
            float v_lo[8][2], v_hi[8][2];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                v_lo[nt][0] = acc[hc][nt][0] * inv_lo;
                v_lo[nt][1] = acc[hc][nt][1] * inv_lo;
                v_hi[nt][0] = acc[hc][nt][2] * inv_hi;
                v_hi[nt][1] = acc[hc][nt][3] * inv_hi;
                if (warp == 7) {
                    const float x0 = v_lo[nt][0], x1 = v_lo[nt][1];
                    v_lo[nt][0] = x0 * cv_r[nt] - x1 * sv_r[nt];
                    v_lo[nt][1] = x0 * sv_r[nt] + x1 * cv_r[nt];
                    const float y0 = v_hi[nt][0], y1 = v_hi[nt][1];
                    v_hi[nt][0] = y0 * cv_r[nt] - y1 * sv_r[nt];
                    v_hi[nt][1] = y0 * sv_r[nt] + y1 * cv_r[nt];
                }
            }
            __half2 * oh_lo = (h_lo < nh) ? reinterpret_cast<__half2 *>(
                static_cast<__half *>(out) + (size_t(t) * nh + h_lo) * kTcDim + d_warp) : nullptr;
            __half2 * oh_hi = (h_hi < nh) ? reinterpret_cast<__half2 *>(
                static_cast<__half *>(out) + (size_t(t) * nh + h_hi) * kTcDim + d_warp) : nullptr;
            #pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const int nt0 = blk * 4;
                float amax_lo = 0.0f, amax_hi = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    amax_lo = fmaxf(amax_lo, fmaxf(fabsf(v_lo[nt0 + k][0]), fabsf(v_lo[nt0 + k][1])));
                    amax_hi = fmaxf(amax_hi, fmaxf(fabsf(v_hi[nt0 + k][0]), fabsf(v_hi[nt0 + k][1])));
                }
                amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xffffffffu, amax_lo, 1, 4));
                amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xffffffffu, amax_lo, 2, 4));
                amax_lo = fmaxf(amax_lo, 1e-4f);
                amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xffffffffu, amax_hi, 1, 4));
                amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xffffffffu, amax_hi, 2, 4));
                amax_hi = fmaxf(amax_hi, 1e-4f);
                float s_lo = 0.0f, inv_s_lo = 0.0f, s_hi = 0.0f, inv_s_hi = 0.0f;
                ceil_pow2_scale_inv(amax_lo / 448.0f, s_lo, inv_s_lo);
                ceil_pow2_scale_inv(amax_hi / 448.0f, s_hi, inv_s_hi);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int c2 = (nt0 + k) * 4 + tg;
                    if (oh_lo) {
                        const float q0 = round_e4m3fn_dev(fminf(fmaxf(v_lo[nt0 + k][0] * inv_s_lo, -448.0f), 448.0f)) * s_lo;
                        const float q1 = round_e4m3fn_dev(fminf(fmaxf(v_lo[nt0 + k][1] * inv_s_lo, -448.0f), 448.0f)) * s_lo;
                        oh_lo[c2] = __floats2half2_rn(q0, q1);
                    }
                    if (oh_hi) {
                        const float q0 = round_e4m3fn_dev(fminf(fmaxf(v_hi[nt0 + k][0] * inv_s_hi, -448.0f), 448.0f)) * s_hi;
                        const float q1 = round_e4m3fn_dev(fminf(fmaxf(v_hi[nt0 + k][1] * inv_s_hi, -448.0f), 448.0f)) * s_hi;
                        oh_hi[c2] = __floats2half2_rn(q0, q1);
                    }
                }
            }
        } else {
            float * o_lo = (h_lo < nh) ? (static_cast<float *>(out) + (size_t(t) * nh + h_lo) * kTcDim + d_warp) : nullptr;
            float * o_hi = (h_hi < nh) ? (static_cast<float *>(out) + (size_t(t) * nh + h_hi) * kTcDim + d_warp) : nullptr;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c = nt * 8 + 2 * tg;
                if (o_lo) {
                    o_lo[c] = acc[hc][nt][0] * inv_lo;
                    o_lo[c + 1] = acc[hc][nt][1] * inv_lo;
                }
                if (o_hi) {
                    o_hi[c] = acc[hc][nt][2] * inv_hi;
                    o_hi[c + 1] = acc[hc][nt][3] * inv_hi;
                }
            }
        }
    }
#endif
}

}  // namespace

// Note: T == 1..8 decode/verify uses the Dual-FP16 TC Split-K path when ckv_fp4 + D == 512, else FP32 Split-K / unsplit MQA.
bool ds41_sparse_attn_mqa_tc_split(const float * q, const float * sinks, const void * swa_ring, const void * ckv_cache,
                                   const int * topk_ids, const int * topk_counts, float * part_acc, float * part_md,
                                   int nh, int D, int win, int ring_cap, int pos0, int max_topk,
                                   float scale, bool has_ckv, int split_k, cudaStream_t s,
                                   bool ckv_fp4, bool swa_fp16, const int * d_pos, int T) {
    const bool aligned16 = (reinterpret_cast<uintptr_t>(swa_ring) & 15) == 0 &&
                           (!ckv_cache || (reinterpret_cast<uintptr_t>(ckv_cache) & 15) == 0);
    if (!ckv_fp4 || D != kTcDim || nh < kTcHeads || T < 1 || T > 8 ||
        split_k < 2 || split_k > 32 || pos0 < 0 || pos0 > INT_MAX - T ||
        win <= 0 || ring_cap < win || ring_cap < T || ring_cap > INT_MAX / 2 || max_topk < 0 ||
        !aligned16 || !tqllm::has_mma_m16n8())
        return false;
    const dim3 grid(unsigned((nh + kTcHeads - 1) / kTcHeads), unsigned(split_k), unsigned(T));
    if (swa_fp16) {
        k_mqa_tc_512_split_fp4<true><<<grid, 256, 0, s>>>(
            q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, part_acc, part_md,
            nh, win, ring_cap, pos0, max_topk, scale, has_ckv, pos0 % ring_cap, split_k, d_pos);
    } else {
        k_mqa_tc_512_split_fp4<false><<<grid, 256, 0, s>>>(
            q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, part_acc, part_md,
            nh, win, ring_cap, pos0, max_topk, scale, has_ckv, pos0 % ring_cap, split_k, d_pos);
    }
    return true;
}

bool ds41_dequant_ckv_fp4_to_f16(const void * ckv_cache, __half * ckv_f16, int row0, int n_rows, int D, cudaStream_t s) {
    const bool aligned16 = (reinterpret_cast<uintptr_t>(ckv_cache) & 15) == 0 &&
                           (reinterpret_cast<uintptr_t>(ckv_f16) & 15) == 0;
    if (D != kTcDim || row0 < 0 || n_rows <= 0 || !ckv_cache || !ckv_f16 || !aligned16 || !tqllm::has_mma_m16n8())
        return false;
    k_dequant_ckv_fp4_to_f16<<<unsigned((n_rows + 15) / 16), 256, 0, s>>>(ckv_cache, ckv_f16, row0, n_rows);
    return true;
}

bool ds41_sparse_attn_mqa_tc(const float * q, const float * sinks, const void * swa_ring, const void * ckv_cache,
                             const int * topk_ids, const int * topk_counts, float * out,
                             int nh, int D, int win, int ring_cap, int pos0, int max_topk,
                             float scale, bool has_ckv, int T, cudaStream_t s, bool ckv_fp4, bool swa_fp16,
                             bool fast_fp16, const __half * ckv_f16) {
    const void * active_ckv = ckv_f16 ? static_cast<const void *>(ckv_f16) : ckv_cache;
    const bool ckv_is_f16 = ckv_f16 != nullptr;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(swa_ring) & 15) == 0 &&
                           (!active_ckv || (reinterpret_cast<uintptr_t>(active_ckv) & 15) == 0);
    if (D != kTcDim || nh < kTcHeads || T <= 1 || T > 65535 || pos0 < 0 || pos0 > INT_MAX - T ||
        win <= 0 || ring_cap < win || ring_cap < T || ring_cap > INT_MAX / 2 ||
        max_topk < 0 || max_topk > kTcMaxIds || !aligned16 || !tqllm::has_mma_m16n8())
        return false;
    if (!ckv_fp4) return false;
    if (fast_fp16 && (nh % kTcHeads32) == 0) {
        const dim3 grid32(unsigned(nh / kTcHeads32), unsigned(T));
        if (ckv_is_f16) {
            if (swa_fp16) {
                k_mqa_tc_512_h32<true, true, false><<<grid32, 256, 0, s>>>(
                    q, sinks, swa_ring, active_ckv, topk_ids, topk_counts, out, nullptr,
                    nh, win, ring_cap, pos0, max_topk, scale, has_ckv, pos0 % ring_cap);
            } else {
                k_mqa_tc_512_h32<true, false, false><<<grid32, 256, 0, s>>>(
                    q, sinks, swa_ring, active_ckv, topk_ids, topk_counts, out, nullptr,
                    nh, win, ring_cap, pos0, max_topk, scale, has_ckv, pos0 % ring_cap);
            }
        } else {
            if (swa_fp16) {
                k_mqa_tc_512_h32<false, true, false><<<grid32, 256, 0, s>>>(
                    q, sinks, swa_ring, active_ckv, topk_ids, topk_counts, out, nullptr,
                    nh, win, ring_cap, pos0, max_topk, scale, has_ckv, pos0 % ring_cap);
            } else {
                k_mqa_tc_512_h32<false, false, false><<<grid32, 256, 0, s>>>(
                    q, sinks, swa_ring, active_ckv, topk_ids, topk_counts, out, nullptr,
                    nh, win, ring_cap, pos0, max_topk, scale, has_ckv, pos0 % ring_cap);
            }
        }
        return true;
    }
    const dim3 grid(unsigned((nh + kTcHeads - 1) / kTcHeads), unsigned(T));
    if (fast_fp16) {
        if (swa_fp16) {
            k_mqa_tc_512<true, true, false, 3><<<grid, 256, 0, s>>>(
                q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, out,
                nh, win, ring_cap, pos0, max_topk, scale, has_ckv, pos0 % ring_cap);
        } else {
            k_mqa_tc_512<true, false, false, 3><<<grid, 256, 0, s>>>(
                q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, out,
                nh, win, ring_cap, pos0, max_topk, scale, has_ckv, pos0 % ring_cap);
        }
    } else if (swa_fp16) {
        k_mqa_tc_512<true, true, true, 2><<<grid, 256, 0, s>>>(
            q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, out,
            nh, win, ring_cap, pos0, max_topk, scale, has_ckv, pos0 % ring_cap);
    } else {
        k_mqa_tc_512<true, false, true, 2><<<grid, 256, 0, s>>>(
            q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, out,
            nh, win, ring_cap, pos0, max_topk, scale, has_ckv, pos0 % ring_cap);
    }
    return true;
}

bool ds41_sparse_attn_mqa_tc_f16_fp8(const float * q, const float * sinks, const void * swa_ring, const void * ckv_cache,
                                     const __half * ckv_f16, const int * topk_ids, const int * topk_counts,
                                     __half * out_h, const float * rope_freqs, int nh, int D, int rd,
                                     int win, int ring_cap, int pos0, int max_topk, float scale, bool has_ckv,
                                     int T, cudaStream_t s, bool ckv_fp4, bool swa_fp16) {
    const void * active_ckv = ckv_f16 ? static_cast<const void *>(ckv_f16) : ckv_cache;
    const bool ckv_is_f16 = ckv_f16 != nullptr;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(swa_ring) & 15) == 0 &&
                           (reinterpret_cast<uintptr_t>(out_h) & 15) == 0 &&
                           (!active_ckv || (reinterpret_cast<uintptr_t>(active_ckv) & 15) == 0);
    if (!ckv_fp4 || D != kTcDim || rd != 64 || nh < kTcHeads32 || (nh % kTcHeads32) != 0 ||
        T <= 1 || T > 65535 || pos0 < 0 || pos0 > INT_MAX - T || win <= 0 || ring_cap < win ||
        ring_cap < T || ring_cap > INT_MAX / 2 || max_topk < 0 || max_topk > kTcMaxIds ||
        !rope_freqs || !out_h || !aligned16 || !tqllm::has_mma_m16n8())
        return false;
    const dim3 grid32(unsigned(nh / kTcHeads32), unsigned(T));
    if (ckv_is_f16) {
        if (swa_fp16) {
            k_mqa_tc_512_h32<true, true, true><<<grid32, 256, 0, s>>>(
                q, sinks, swa_ring, active_ckv, topk_ids, topk_counts, out_h, rope_freqs,
                nh, win, ring_cap, pos0, max_topk, scale, has_ckv, pos0 % ring_cap);
        } else {
            k_mqa_tc_512_h32<true, false, true><<<grid32, 256, 0, s>>>(
                q, sinks, swa_ring, active_ckv, topk_ids, topk_counts, out_h, rope_freqs,
                nh, win, ring_cap, pos0, max_topk, scale, has_ckv, pos0 % ring_cap);
        }
    } else {
        if (swa_fp16) {
            k_mqa_tc_512_h32<false, true, true><<<grid32, 256, 0, s>>>(
                q, sinks, swa_ring, active_ckv, topk_ids, topk_counts, out_h, rope_freqs,
                nh, win, ring_cap, pos0, max_topk, scale, has_ckv, pos0 % ring_cap);
        } else {
            k_mqa_tc_512_h32<false, false, true><<<grid32, 256, 0, s>>>(
                q, sinks, swa_ring, active_ckv, topk_ids, topk_counts, out_h, rope_freqs,
                nh, win, ring_cap, pos0, max_topk, scale, has_ckv, pos0 % ring_cap);
        }
    }
    return true;
}

}  // namespace tqllm_cuda
