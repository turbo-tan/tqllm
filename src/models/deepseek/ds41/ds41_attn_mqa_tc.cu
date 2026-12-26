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
constexpr int kTcMaxIds = 512;

#if !TQLLM_SM70_PATH

constexpr int kTcTileN = 16;
constexpr int kTcLdKv = 520;  // +8 halfs padding eliminates 32-bank conflicts on ldmatrix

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

// Decode two packed E2M1 nibbles (lo=bits[3:0], hi=bits[7:4]) to FP16 via 1-instruction byte permute and scale.
__device__ __forceinline__ __half2 decode_e2m1_byte_prmt(uint32_t byte, __half2 sc) {
    const uint32_t sel = ((byte & 7u) << 4) | (((byte >> 4) & 7u) << 12);
    uint32_t mag;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag) : "r"(0x3e3c3800u), "r"(0x46444240u), "r"(sel));
    const uint32_t packed = mag | ((byte & 0x08u) << 12) | ((byte & 0x80u) << 24);
    return __hmul2(*reinterpret_cast<const __half2 *>(&packed), sc);
}

// Decode one 32-element (2x16) FP4 CKV slice at (row_ptr, c_blk) into 16 __half2 outputs.
__device__ __forceinline__ void decode_ckv_fp4_blk32(const uint8_t * row_ptr, int c_blk, __half2 * dst) {
    const uint4 nib4 = reinterpret_cast<const uint4 *>(row_ptr)[c_blk];
    const uint16_t sc2 = reinterpret_cast<const uint16_t *>(row_ptr + 256u)[c_blk];
    const __half2 sc0 = __half2half2(decode_e4m3_pos_h(sc2));
    const __half2 sc1 = __half2half2(decode_e4m3_pos_h(sc2 >> 8));
    auto dec4 = [](uint32_t v, __half2 sc, __half2 * d) {
        d[0] = decode_e2m1_byte_prmt(v & 0xffu, sc);
        d[1] = decode_e2m1_byte_prmt((v >> 8) & 0xffu, sc);
        d[2] = decode_e2m1_byte_prmt((v >> 16) & 0xffu, sc);
        d[3] = decode_e2m1_byte_prmt((v >> 24) & 0xffu, sc);
    };
    dec4(nib4.x, sc0, dst);
    dec4(nib4.y, sc0, dst + 4);
    dec4(nib4.z, sc1, dst + 8);
    dec4(nib4.w, sc1, dst + 12);
}

// Match src/core/int8_gemm.cu safe_scale_inv() and quant_i8() bit-for-bit so fused GroupedI8 output is
// bitwise identical to F16Fp8 + int8_quant_grouped_rows().
__device__ __forceinline__ void safe_i8_scale_inv(float amax, float & sc, float & inv) {
    const bool valid = isfinite(amax) && amax > 1e-30f;
    sc = valid ? (amax / 127.0f) : 1.0f;
    inv = valid ? (1.0f / sc) : 0.0f;
}

__device__ __forceinline__ int8_t quant_i8_dev(float v) {
    return (v == v) ? int8_t(__float2int_rn(fminf(fmaxf(v, -127.0f), 127.0f))) : int8_t(0);
}

__device__ __forceinline__ uint4 pack_16_i8(const __half * src, float inv_q) {
    uint32_t out4[4];
    const __half2 * h2p = reinterpret_cast<const __half2 *>(src);
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const float2 a = __half22float2(h2p[2 * w]);
        const float2 b = __half22float2(h2p[2 * w + 1]);
        out4[w] = uint32_t(uint8_t(quant_i8_dev(a.x * inv_q))) |
                  (uint32_t(uint8_t(quant_i8_dev(a.y * inv_q))) << 8) |
                  (uint32_t(uint8_t(quant_i8_dev(b.x * inv_q))) << 16) |
                  (uint32_t(uint8_t(quant_i8_dev(b.y * inv_q))) << 24);
    }
    return make_uint4(out4[0], out4[1], out4[2], out4[3]);
}

#endif

enum class MqaH32Out : int { F32 = 0, F16Fp8 = 1, GroupedI8 = 2 };

// Dual-FP16 residual-split Tensor Core FlashAttention MQA prefill kernel for D == 512, FP4 CKV:
// 16 heads per CTA, 8 warps (256 threads), 64 dims/warp, 16 KV rows per tile.
// Under reference_quant, CKV (E2M1*E4M3, <=6 sig bits) is exact in FP16 and SWA (E4M3*E8M0, <=4 sig bits) is exact
// above the FP16 subnormal floor (<=3e-8 abs error below); Q = Q_hi + Q_lo and P = P_hi + P_lo give ~22-24 bit precision.
template <bool SWA_FP16>
__global__ void __launch_bounds__(256, 2) k_mqa_tc_512(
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
    const int n_comp = (has_ckv && ckv_cache && max_topk > 0) ? min(max(topk_counts[t], 0), max_topk) : 0;
    const int total = n_swa + n_comp;

    __shared__ __half kv_s[kTcTileN][kTcLdKv];  // 16,640 B
    __shared__ float s_part[8][16][16];         //  8,192 B
    __shared__ __half p_s_hi[16][16];           //    512 B
    __shared__ __half p_s_lo[16][16];           //    512 B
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
            const float pf = __half2float(ph);
            p_s_hi[h_loc][r_loc] = ph;
            p_s_lo[h_loc][r_loc] = __float2half_rn(isfinite(pf) ? (pw - pf) : 0.0f);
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
    const int n_comp = (has_ckv && ckv_cache && max_topk > 0) ? min(max(topk_counts[t], 0), max_topk) : 0;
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
    const int r_loc = tid >> 4;
    const int c_blk = tid & 15;
    const size_t rel_row = size_t(blockIdx.x) * 16u + size_t(r_loc);
    if (rel_row >= size_t(n_rows)) return;
    const size_t row = size_t(row0) + rel_row;
    constexpr size_t kCkvFp4RowBytes = ds41_fp4_row_bytes(kTcDim, 16);
    const uint8_t * row_ptr = static_cast<const uint8_t *>(ckv_cache) + row * kCkvFp4RowBytes;
    __align__(16) __half2 out_h2[16];
    decode_ckv_fp4_blk32(row_ptr, c_blk, out_h2);
    const uint4 * src_u4 = reinterpret_cast<const uint4 *>(out_h2);
    uint4 * dst_u4 = reinterpret_cast<uint4 *>(ckv_f16 + row * size_t(kTcDim) + c_blk * 32);
    #pragma unroll
    for (int i = 0; i < 4; ++i) dst_u4[i] = src_u4[i];
#endif
}

// 32-head/CTA FlashAttention MQA prefill kernel for D == 512, FP16 SWA (2 head-groups x 4 dim-warps, 128 dims/warp):
// - 2-stage cp.async.cg KV pipeline (3 barriers/tile) when reading pre-dequantized FP16 CKV (or SWA-only)
// - FP32-accumulated QK^T (with FP32 cross-warp reduction) + pre-scaled FP16-accumulated PV MMA (p_s = pw / 32 so
//   sum(p_s) <= 0.5, overflow-proof for all finite FP16 V) folded directly into FP32 acc (single HADD2.F32) and
//   rescaled by 32 / den_s once in the epilogue
// - Optionally reads FP16 Q with fused forward RoPE and writes FP32, FP16 E4M3FN, or grouped OA INT8 + per-group scales.
template <bool Q16_FWD_ROPE, bool CKV_IS_F16, MqaH32Out OUT_MODE>
__global__ void __launch_bounds__(256, 2) k_mqa_tc_512_h32(
        const void * __restrict__ q_ptr, const float * __restrict__ sinks,
        const void * __restrict__ swa_ring, const void * __restrict__ ckv_ptr,
        const int * __restrict__ topk_ids, const int * __restrict__ topk_counts,
        void * __restrict__ out, float * __restrict__ out_sx,
        const float * __restrict__ rope_freqs,
        int nh, int win, int ring_cap, int pos0, int max_topk,
        float scale, bool has_ckv, int pos_mod, int T_tot) {
#if TQLLM_SM70_PATH
    __trap();
#else
    __shared__ __align__(16) __half kv_s[2][kTcTileN][kTcLdKv];  // 33,280 B (reused as stage_h for GroupedI8)
    __shared__ float sp_f[4][kTcHeads32][17];                    //  8,704 B
    __shared__ __align__(16) __half p_s[kTcHeads32][16];         //  1,024 B
    __shared__ int ids_s[kTcMaxIds];                             //  2,048 B
    __shared__ float m_s[kTcHeads32];                            //    128 B (reused as grp_amax for GroupedI8)
    __shared__ float den_s[kTcHeads32];                          //    128 B
    __shared__ float alpha_s[kTcHeads32];                        //    128 B (Total = 45,440 B <= 48 KiB)
    constexpr float kPvScale = 0.03125f;                         // 1/32 -> sum(p_s) <= 0.5 -> |P*V| <= 32752 < 65504
    constexpr float kPvInvScale = 32.0f;

    const int tid = int(threadIdx.x);
    const int h0 = int(blockIdx.x) * kTcHeads32;
    const int t = int(blockIdx.y);
    const int pos = pos0 + t;
    const int n_swa = min(pos + 1, win);
    const int n_comp = (has_ckv && ckv_ptr && max_topk > 0) ? min(max(topk_counts[t], 0), max_topk) : 0;
    const int total = n_swa + n_comp;

    if (n_comp) {
        for (int i = tid; i < n_comp; i += 256) ids_s[i] = topk_ids[size_t(t) * max_topk + i];
    }
    if (tid < kTcHeads32) {
        const float sink = sinks[h0 + tid];
        const float m0 = fmaxf(sink, -1e30f);
        m_s[tid] = m0;
        den_s[tid] = expf(sink - m0);
    }
    int first = pos_mod + t + 1 - n_swa;
    if (first < 0) first += ring_cap;
    if (first >= ring_cap) first -= ring_cap;
    __syncthreads();

    constexpr size_t kCkvFp4RowBytes = ds41_fp4_row_bytes(kTcDim, 16);
    const __half * const swa_h = static_cast<const __half *>(swa_ring);

    auto load_tile = [&](int st, int base) {
        const int r = tid >> 4;
        const int c_blk = tid & 15;
        const int col0 = c_blk * 32;
        const int k_idx = base + r;
        const bool ok = k_idx < total;
        if constexpr (CKV_IS_F16) {
            const __half * src = swa_h;  // valid 16B-aligned non-null pointer when bytes == 0
            if (ok) {
                if (k_idx < n_swa) {
                    int slot = first + k_idx;
                    if (slot >= ring_cap) slot -= ring_cap;
                    src = swa_h + size_t(slot) * kTcDim + col0;
                } else {
                    src = static_cast<const __half *>(ckv_ptr) + size_t(ids_s[k_idx - n_swa]) * kTcDim + col0;
                }
            }
            const int bytes = ok ? 16 : 0;
            __half * dst = &kv_s[st][r][col0];
            #pragma unroll
            for (int i = 0; i < 4; ++i) tqllm_dev::cp_async_cg16(dst + i * 8, src + i * 8, bytes);
            tqllm_dev::cp_async_commit();
        } else {
            if (ok) {
                if (k_idx < n_swa) {
                    int slot = first + k_idx;
                    if (slot >= ring_cap) slot -= ring_cap;
                    const uint4 * src = reinterpret_cast<const uint4 *>(swa_h + size_t(slot) * kTcDim + col0);
                    uint4 * dst = reinterpret_cast<uint4 *>(&kv_s[st][r][col0]);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) dst[i] = src[i];
                } else {
                    const int cid = ids_s[k_idx - n_swa];
                    const uint8_t * row_ptr = static_cast<const uint8_t *>(ckv_ptr) + size_t(cid) * kCkvFp4RowBytes;
                    decode_ckv_fp4_blk32(row_ptr, c_blk, reinterpret_cast<__half2 *>(&kv_s[st][r][col0]));
                }
            } else {
                uint4 * dst = reinterpret_cast<uint4 *>(&kv_s[st][r][col0]);
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) dst[i] = z;
            }
        }
    };

    if constexpr (CKV_IS_F16) {
        if (total > 0) load_tile(0, 0);
    }

    // Load Q[h0..h0+31, dw*128..dw*128+127] into 8x4 FP16 MMA A-fragments, optionally applying forward RoPE on [448..512).
    uint32_t q_hi[8][4];
    {
        const int warp = tid >> 5, hg = warp >> 2, dw = warp & 3;
        const int lane = tid & 31, group = lane >> 2, tg = lane & 3;
        const int d_warp = dw * 128;
        const int h_lo = h0 + hg * 16 + group;
        const int h_hi = h_lo + 8;
        if constexpr (Q16_FWD_ROPE) {
            const uint32_t * p_lo = reinterpret_cast<const uint32_t *>(
                static_cast<const __half *>(q_ptr) + (size_t(t) * nh + h_lo) * kTcDim);
            const uint32_t * p_hi = reinterpret_cast<const uint32_t *>(
                static_cast<const __half *>(q_ptr) + (size_t(t) * nh + h_hi) * kTcDim);
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int d2 = (d_warp + ks * 16 + tg * 2) >> 1;
                uint32_t r0 = p_lo[d2], r1 = p_hi[d2], r2 = p_lo[d2 + 4], r3 = p_hi[d2 + 4];
                if (dw == 3 && ks >= 4) {
                    const int rk = ks - 4;
                    float s0, c0, s1, c1;
                    sincosf(float(pos) * rope_freqs[(2 * rk) * 4 + tg], &s0, &c0);
                    sincosf(float(pos) * rope_freqs[(2 * rk + 1) * 4 + tg], &s1, &c1);
                    auto rot_h2 = [](uint32_t raw, float c, float s) -> uint32_t {
                        const float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&raw));
                        return pack_h2_clamped(f.x * c - f.y * s, f.x * s + f.y * c);
                    };
                    r0 = rot_h2(r0, c0, s0);
                    r1 = rot_h2(r1, c0, s0);
                    r2 = rot_h2(r2, c1, s1);
                    r3 = rot_h2(r3, c1, s1);
                }
                q_hi[ks][0] = r0;
                q_hi[ks][1] = r1;
                q_hi[ks][2] = r2;
                q_hi[ks][3] = r3;
            }
        } else {
            const float * p_lo = static_cast<const float *>(q_ptr) + (size_t(t) * nh + h_lo) * kTcDim;
            const float * p_hi = static_cast<const float *>(q_ptr) + (size_t(t) * nh + h_hi) * kTcDim;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int d0 = d_warp + ks * 16 + tg * 2;
                q_hi[ks][0] = pack_h2_clamped(p_lo[d0], p_lo[d0 + 1]);
                q_hi[ks][1] = pack_h2_clamped(p_hi[d0], p_hi[d0 + 1]);
                q_hi[ks][2] = pack_h2_clamped(p_lo[d0 + 8], p_lo[d0 + 9]);
                q_hi[ks][3] = pack_h2_clamped(p_hi[d0 + 8], p_hi[d0 + 9]);
            }
        }
    }

    float acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    int st = 0;
    for (int base = 0; base < total; base += kTcTileN, st ^= 1) {
        const int count = min(kTcTileN, total - base);
        const int cur_st = CKV_IS_F16 ? st : 0;
        if constexpr (CKV_IS_F16) {
            tqllm_dev::cp_async_wait<0>();
            __syncthreads();
            if (base + kTcTileN < total) load_tile(st ^ 1, base + kTcTileN);
        } else {
            if (base > 0) __syncthreads();
            load_tile(0, base);
            __syncthreads();
        }

        const int warp = tid >> 5, hg = warp >> 2, dw = warp & 3;
        const int lane = tid & 31, group = lane >> 2, tg = lane & 3;
        const int d_warp = dw * 128, hb = hg * 16;

        // 1) QK^T partial in FP32: S_{hg,dw}[16, 16] = Q_hi[16, 128] * K[16, 128]^T
        {
            const int r_b4 = ((lane & 16) ? 8 : 0) + (lane & 7);
            const int c_b4 = (lane & 8) ? 8 : 0;
            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t b4[4];
                tqllm_dev::ldsm_x4(b4, &kv_s[cur_st][r_b4][d_warp + ks * 16 + c_b4]);
                tqllm_dev::mma_f16(s0, q_hi[ks][0], q_hi[ks][1], q_hi[ks][2], q_hi[ks][3], b4[0], b4[1]);
                tqllm_dev::mma_f16(s1, q_hi[ks][0], q_hi[ks][1], q_hi[ks][2], q_hi[ks][3], b4[2], b4[3]);
            }
            sp_f[dw][hb + group][2 * tg] = s0[0];
            sp_f[dw][hb + group][2 * tg + 1] = s0[1];
            sp_f[dw][hb + group + 8][2 * tg] = s0[2];
            sp_f[dw][hb + group + 8][2 * tg + 1] = s0[3];
            sp_f[dw][hb + group][8 + 2 * tg] = s1[0];
            sp_f[dw][hb + group][8 + 2 * tg + 1] = s1[1];
            sp_f[dw][hb + group + 8][8 + 2 * tg] = s1[2];
            sp_f[dw][hb + group + 8][8 + 2 * tg + 1] = s1[3];
        }
        __syncthreads();

        // 2) Cross-warp FP32 reduction + online softmax -> pre-scaled FP16 P[32, 16] (p_s = pw / 32, sum <= 0.5)
        #pragma unroll
        for (int hc = 0; hc < 2; ++hc) {
            const int h_loc = hc * 16 + (tid >> 4);
            const int r_loc = tid & 15;
            const float dot = (sp_f[0][h_loc][r_loc] + sp_f[1][h_loc][r_loc]) +
                              (sp_f[2][h_loc][r_loc] + sp_f[3][h_loc][r_loc]);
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
            p_s[h_loc][r_loc] = __float2half_rn(pw * kPvScale);
        }
        __syncthreads();

        // 3) Rescale FP32 acc + pre-scaled FP16 PV MMA folded per 16-key tile directly into FP32 acc
        {
            const float a_lo = alpha_s[hb + group];
            const float a_hi = alpha_s[hb + group + 8];
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                acc[nt][0] *= a_lo;
                acc[nt][1] *= a_lo;
                acc[nt][2] *= a_hi;
                acc[nt][3] *= a_hi;
            }
            uint32_t ph[4];
            const int r_p = lane & 15, c_p = (lane & 16) ? 8 : 0;
            tqllm_dev::ldsm<4, false>(ph, &p_s[hb + r_p][c_p]);
            #pragma unroll
            for (int np = 0; np < 8; ++np) {
                uint32_t vb[4];
                tqllm_dev::ldsm_x4_t(vb, &kv_s[cur_st][r_p][d_warp + np * 16 + c_p]);
                uint32_t d0[2] = {0u, 0u}, d1[2] = {0u, 0u};
                tqllm_dev::mma_f16acc(d0, ph[0], ph[1], ph[2], ph[3], vb[0], vb[1]);
                tqllm_dev::mma_f16acc(d1, ph[0], ph[1], ph[2], ph[3], vb[2], vb[3]);
                const int nt0 = 2 * np, nt1 = nt0 + 1;
                const float2 f00 = __half22float2(*reinterpret_cast<const __half2 *>(&d0[0]));
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2 *>(&d0[1]));
                acc[nt0][0] += f00.x;
                acc[nt0][1] += f00.y;
                acc[nt0][2] += f01.x;
                acc[nt0][3] += f01.y;
                const float2 f10 = __half22float2(*reinterpret_cast<const __half2 *>(&d1[0]));
                const float2 f11 = __half22float2(*reinterpret_cast<const __half2 *>(&d1[1]));
                acc[nt1][0] += f10.x;
                acc[nt1][1] += f10.y;
                acc[nt1][2] += f11.x;
                acc[nt1][3] += f11.y;
            }
        }
    }

    const int warp = tid >> 5, hg = warp >> 2, dw = warp & 3;
    const int lane = tid & 31, group = lane >> 2, tg = lane & 3;
    const int d_warp = dw * 128, hb = hg * 16;
    const float inv_lo = den_s[hb + group] > 0.0f ? (kPvInvScale / den_s[hb + group]) : 0.0f;
    const float inv_hi = den_s[hb + group + 8] > 0.0f ? (kPvInvScale / den_s[hb + group + 8]) : 0.0f;
    const int h_lo = h0 + hb + group;
    const int h_hi = h_lo + 8;

    if constexpr (OUT_MODE == MqaH32Out::F32) {
        float * o_lo = static_cast<float *>(out) + (size_t(t) * nh + h_lo) * kTcDim + d_warp;
        float * o_hi = static_cast<float *>(out) + (size_t(t) * nh + h_hi) * kTcDim + d_warp;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int c = nt * 8 + 2 * tg;
            o_lo[c] = acc[nt][0] * inv_lo;
            o_lo[c + 1] = acc[nt][1] * inv_lo;
            o_hi[c] = acc[nt][2] * inv_hi;
            o_hi[c + 1] = acc[nt][3] * inv_hi;
        }
    } else {
        // F16Fp8 / GroupedI8: shared inverse-RoPE + E4M3FN rounding. GroupedI8 stages rounded FP16 into kv_s
        // (32,768 B <= 33,280 B), reduces per-OA-group amax across 8 heads x 512 dims, and writes INT8 [o_groups, T, 4096].
        constexpr bool kGroupedI8 = (OUT_MODE == MqaH32Out::GroupedI8);
        __half * stage_h = nullptr;
        __half2 * s_lo = nullptr, * s_hi = nullptr;
        __half2 * oh_lo = nullptr, * oh_hi = nullptr;
        float gmax_lo = 0.0f, gmax_hi = 0.0f;
        if constexpr (kGroupedI8) {
            __syncthreads();  // wait for any last PV reads of kv_s before reusing it as stage_h
            stage_h = &kv_s[0][0][0];
            s_lo = reinterpret_cast<__half2 *>(stage_h + (hb + group) * kTcDim + d_warp);
            s_hi = reinterpret_cast<__half2 *>(stage_h + (hb + 8 + group) * kTcDim + d_warp);
        } else {
            oh_lo = reinterpret_cast<__half2 *>(static_cast<__half *>(out) + (size_t(t) * nh + h_lo) * kTcDim + d_warp);
            oh_hi = reinterpret_cast<__half2 *>(static_cast<__half *>(out) + (size_t(t) * nh + h_hi) * kTcDim + d_warp);
        }
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            const int nt0 = blk * 4;
            float vl[4][2], vh[4][2];
            float amax_lo = 0.0f, amax_hi = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int nt = nt0 + k;
                float lx0 = acc[nt][0] * inv_lo, lx1 = acc[nt][1] * inv_lo;
                float hx0 = acc[nt][2] * inv_hi, hx1 = acc[nt][3] * inv_hi;
                if (dw == 3 && nt >= 8) {
                    float s, c;
                    sincosf(float(pos) * rope_freqs[(nt - 8) * 4 + tg], &s, &c);
                    const float nl0 = lx0 * c + lx1 * s, nl1 = -lx0 * s + lx1 * c;
                    const float nh0 = hx0 * c + hx1 * s, nh1 = -hx0 * s + hx1 * c;
                    lx0 = nl0; lx1 = nl1; hx0 = nh0; hx1 = nh1;
                }
                vl[k][0] = lx0; vl[k][1] = lx1;
                vh[k][0] = hx0; vh[k][1] = hx1;
                amax_lo = fmaxf(amax_lo, fmaxf(fabsf(lx0), fabsf(lx1)));
                amax_hi = fmaxf(amax_hi, fmaxf(fabsf(hx0), fabsf(hx1)));
            }
            amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xffffffffu, amax_lo, 1, 4));
            amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xffffffffu, amax_lo, 2, 4));
            amax_lo = fmaxf(amax_lo, 1e-4f);
            amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xffffffffu, amax_hi, 1, 4));
            amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xffffffffu, amax_hi, 2, 4));
            amax_hi = fmaxf(amax_hi, 1e-4f);
            float s_l = 0.0f, inv_sl = 0.0f, s_h = 0.0f, inv_sh = 0.0f;
            ceil_pow2_scale_inv(amax_lo / 448.0f, s_l, inv_sl);
            ceil_pow2_scale_inv(amax_hi / 448.0f, s_h, inv_sh);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int c2 = (nt0 + k) * 4 + tg;
                const __half2 hl = __floats2half2_rn(
                    round_e4m3fn_dev(fminf(fmaxf(vl[k][0] * inv_sl, -448.0f), 448.0f)) * s_l,
                    round_e4m3fn_dev(fminf(fmaxf(vl[k][1] * inv_sl, -448.0f), 448.0f)) * s_l);
                const __half2 hh = __floats2half2_rn(
                    round_e4m3fn_dev(fminf(fmaxf(vh[k][0] * inv_sh, -448.0f), 448.0f)) * s_h,
                    round_e4m3fn_dev(fminf(fmaxf(vh[k][1] * inv_sh, -448.0f), 448.0f)) * s_h);
                if constexpr (kGroupedI8) {
                    s_lo[c2] = hl;
                    s_hi[c2] = hh;
                    const float2 fl = __half22float2(hl), fh = __half22float2(hh);
                    gmax_lo = fmaxf(gmax_lo, fmaxf(fabsf(fl.x), fabsf(fl.y)));
                    gmax_hi = fmaxf(gmax_hi, fmaxf(fabsf(fh.x), fabsf(fh.y)));
                } else {
                    oh_lo[c2] = hl;
                    oh_hi[c2] = hh;
                }
            }
        }
        if constexpr (kGroupedI8) {
            #pragma unroll
            for (int o = 16; o; o >>= 1) {
                gmax_lo = fmaxf(gmax_lo, __shfl_xor_sync(0xffffffffu, gmax_lo, o));
                gmax_hi = fmaxf(gmax_hi, __shfl_xor_sync(0xffffffffu, gmax_hi, o));
            }
            float * grp_amax = m_s;
            if (lane == 0) {
                grp_amax[(hg * 2 + 0) * 4 + dw] = gmax_lo;
                grp_amax[(hg * 2 + 1) * 4 + dw] = gmax_hi;
            }
            __syncthreads();
            int8_t * const out_x8 = static_cast<int8_t *>(out);
            const int g0 = h0 >> 3;
            #pragma unroll
            for (int lg = 0; lg < 4; ++lg) {
                const float tot = fmaxf(fmaxf(grp_amax[lg * 4 + 0], grp_amax[lg * 4 + 1]),
                                        fmaxf(grp_amax[lg * 4 + 2], grp_amax[lg * 4 + 3]));
                float sc = 1.0f, inv_q = 0.0f;
                safe_i8_scale_inv(tot, sc, inv_q);
                const int gg = g0 + lg;
                const size_t dst_row = size_t(gg) * size_t(T_tot) + size_t(t);
                if (tid == 0) out_sx[dst_row] = sc;
                uint4 * dst = reinterpret_cast<uint4 *>(out_x8 + dst_row * size_t(8 * kTcDim));
                dst[tid] = pack_16_i8(stage_h + size_t(lg) * size_t(8 * kTcDim) + size_t(tid) * 16u, inv_q);
            }
        }
    }
#endif
}

template <bool Q16_FWD_ROPE, MqaH32Out OUT_MODE>
bool launch_mqa_tc_h32(const void * q_ptr, const float * sinks, const void * swa_ring, const void * ckv_cache,
                       const __half * ckv_f16, const int * topk_ids, const int * topk_counts,
                       void * out, float * out_sx, const float * rope_freqs, int nh, int D, int rd, int o_groups,
                       int win, int ring_cap, int pos0, int max_topk, float scale, bool has_ckv,
                       int T, cudaStream_t s, bool ckv_fp4, bool swa_fp16) {
    const void * active_ckv = has_ckv ? (ckv_f16 ? static_cast<const void *>(ckv_f16) : ckv_cache) : nullptr;
    const bool aligned16 = (!Q16_FWD_ROPE || (reinterpret_cast<std::uintptr_t>(q_ptr) & 15) == 0) &&
                           (reinterpret_cast<std::uintptr_t>(swa_ring) & 15) == 0 &&
                           (OUT_MODE == MqaH32Out::F32 || (reinterpret_cast<std::uintptr_t>(out) & 15) == 0) &&
                           (!active_ckv || (reinterpret_cast<std::uintptr_t>(active_ckv) & 15) == 0);
    if (!ckv_fp4 || !swa_fp16 || !q_ptr || !sinks || !swa_ring || !out ||
        (OUT_MODE != MqaH32Out::F32 && (!rope_freqs || rd != 64)) ||
        (OUT_MODE == MqaH32Out::GroupedI8 && (!out_sx || o_groups <= 0 || nh != o_groups * 8)) ||
        (has_ckv && !active_ckv) || (has_ckv && max_topk > 0 && (!topk_ids || !topk_counts)) ||
        D != kTcDim || nh < kTcHeads32 || (nh % kTcHeads32) != 0 ||
        T <= 1 || T > 65535 || pos0 < 0 || pos0 > INT_MAX - T || win <= 0 || ring_cap < win ||
        ring_cap < T || ring_cap > INT_MAX / 2 || max_topk < 0 || max_topk > kTcMaxIds ||
        !aligned16 || !tqllm::has_mma_m16n8())
        return false;
    const dim3 grid32(unsigned(nh / kTcHeads32), unsigned(T));
    if (!has_ckv || ckv_f16) {
        k_mqa_tc_512_h32<Q16_FWD_ROPE, true, OUT_MODE><<<grid32, 256, 0, s>>>(
            q_ptr, sinks, swa_ring, active_ckv, topk_ids, topk_counts, out, out_sx, rope_freqs,
            nh, win, ring_cap, pos0, max_topk, scale, has_ckv, pos0 % ring_cap, T);
    } else {
        k_mqa_tc_512_h32<Q16_FWD_ROPE, false, OUT_MODE><<<grid32, 256, 0, s>>>(
            q_ptr, sinks, swa_ring, active_ckv, topk_ids, topk_counts, out, out_sx, rope_freqs,
            nh, win, ring_cap, pos0, max_topk, scale, has_ckv, pos0 % ring_cap, T);
    }
    return true;
}

}  // namespace

// Note: T == 1..8 decode/verify uses the Dual-FP16 TC Split-K path when ckv_fp4 + D == 512, else FP32 Split-K / unsplit MQA.
bool ds41_sparse_attn_mqa_tc_split(const float * q, const float * sinks, const void * swa_ring, const void * ckv_cache,
                                   const int * topk_ids, const int * topk_counts, float * part_acc, float * part_md,
                                   int nh, int D, int win, int ring_cap, int pos0, int max_topk,
                                   float scale, bool has_ckv, int split_k, cudaStream_t s,
                                   bool ckv_fp4, bool swa_fp16, const int * d_pos, int T) {
    const bool aligned16 = (reinterpret_cast<std::uintptr_t>(swa_ring) & 15) == 0 &&
                           (!ckv_cache || (reinterpret_cast<std::uintptr_t>(ckv_cache) & 15) == 0);
    if (!ckv_fp4 || (has_ckv && !ckv_cache) || D != kTcDim || nh < kTcHeads || T < 1 || T > 8 ||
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
    const bool aligned16 = (reinterpret_cast<std::uintptr_t>(ckv_cache) & 15) == 0 &&
                           (reinterpret_cast<std::uintptr_t>(ckv_f16) & 15) == 0;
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
    if (fast_fp16 && swa_fp16 && (nh % kTcHeads32) == 0) {
        return launch_mqa_tc_h32<false, MqaH32Out::F32>(
            q, sinks, swa_ring, ckv_cache, ckv_f16, topk_ids, topk_counts, out, nullptr, nullptr,
            nh, D, 0, 0, win, ring_cap, pos0, max_topk, scale, has_ckv, T, s, ckv_fp4, swa_fp16);
    }
    const bool aligned16 = (reinterpret_cast<std::uintptr_t>(swa_ring) & 15) == 0 &&
                           (!ckv_cache || (reinterpret_cast<std::uintptr_t>(ckv_cache) & 15) == 0);
    if (!ckv_fp4 || !q || !sinks || !swa_ring || !out || (has_ckv && !ckv_cache) ||
        (has_ckv && max_topk > 0 && (!topk_ids || !topk_counts)) ||
        D != kTcDim || nh < kTcHeads || T <= 1 || T > 65535 ||
        pos0 < 0 || pos0 > INT_MAX - T ||
        win <= 0 || ring_cap < win || ring_cap < T || ring_cap > INT_MAX / 2 ||
        max_topk < 0 || max_topk > kTcMaxIds || !aligned16 || !tqllm::has_mma_m16n8())
        return false;
    const dim3 grid(unsigned((nh + kTcHeads - 1) / kTcHeads), unsigned(T));
    if (swa_fp16) {
        k_mqa_tc_512<true><<<grid, 256, 0, s>>>(
            q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, out,
            nh, win, ring_cap, pos0, max_topk, scale, has_ckv, pos0 % ring_cap);
    } else {
        k_mqa_tc_512<false><<<grid, 256, 0, s>>>(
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
    return launch_mqa_tc_h32<false, MqaH32Out::F16Fp8>(
        q, sinks, swa_ring, ckv_cache, ckv_f16, topk_ids, topk_counts, out_h, nullptr, rope_freqs,
        nh, D, rd, 0, win, ring_cap, pos0, max_topk, scale, has_ckv, T, s, ckv_fp4, swa_fp16);
}

bool ds41_sparse_attn_mqa_tc_q16_fp8(const __half * q_h, const float * sinks, const void * swa_ring, const void * ckv_cache,
                                     const __half * ckv_f16, const int * topk_ids, const int * topk_counts,
                                     __half * out_h, const float * rope_freqs, int nh, int D, int rd,
                                     int win, int ring_cap, int pos0, int max_topk, float scale, bool has_ckv,
                                     int T, cudaStream_t s, bool ckv_fp4, bool swa_fp16) {
    return launch_mqa_tc_h32<true, MqaH32Out::F16Fp8>(
        q_h, sinks, swa_ring, ckv_cache, ckv_f16, topk_ids, topk_counts, out_h, nullptr, rope_freqs,
        nh, D, rd, 0, win, ring_cap, pos0, max_topk, scale, has_ckv, T, s, ckv_fp4, swa_fp16);
}

bool ds41_sparse_attn_mqa_tc_q16_i8(const __half * q_h, const float * sinks, const void * swa_ring, const void * ckv_cache,
                                    const __half * ckv_f16, const int * topk_ids, const int * topk_counts,
                                    int8_t * out_x8, float * out_sx, const float * rope_freqs, int nh, int D, int rd,
                                    int o_groups, int win, int ring_cap, int pos0, int max_topk, float scale, bool has_ckv,
                                    int T, cudaStream_t s, bool ckv_fp4, bool swa_fp16) {
    return launch_mqa_tc_h32<true, MqaH32Out::GroupedI8>(
        q_h, sinks, swa_ring, ckv_cache, ckv_f16, topk_ids, topk_counts, out_x8, out_sx, rope_freqs,
        nh, D, rd, o_groups, win, ring_cap, pos0, max_topk, scale, has_ckv, T, s, ckv_fp4, swa_fp16);
}

}  // namespace tqllm_cuda
