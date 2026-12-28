#pragma once
// Volta (sm_70) Tensor-Core FlashAttention-2 split-K decode/verify kernel for Muse Glimmer HD = 128
// using mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32.
// Supports BF16 (16), Q8-g32 (8), and Q4-g32 (4) K/V caches independently.
// Shares K/V loads across BM = 32 flattened (row, h_local) queries per CTA (4 warps x 8 rows).
// Included from muse_kernels.cu and muse_kv_quant.cu inside their anonymous namespaces.

inline bool muse_dev_is_sm70() {
    static int8_t cache[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        return false;
    }
    int8_t c = cache[dev];
    if (c == 0) {
        int maj = 0, min = 0;
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
        c = (maj == 7 && min == 0) ? 1 : -1;
        cache[dev] = c;
    }
    return c > 0;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
__device__ __forceinline__ void muse_volta_mma884(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
        "{%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t muse_volta_pk_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t *>(&h);
}

template <int BITS>
__device__ __forceinline__ void muse_volta_load_kv4_h2(
    const void * __restrict__ plane,
    const __half * __restrict__ scales,
    size_t h_idx,
    int d4,
    __half2 * dst
) {
    static_assert(BITS == 16 || BITS == 8 || BITS == 4, "BITS must be 16, 8, or 4");
    if constexpr (BITS == 16) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2 *>(plane) + h_idx * 32u + size_t(d4));
        const __nv_bfloat162 * b2 = reinterpret_cast<const __nv_bfloat162 *>(&raw);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        dst[0] = __floats2half2_rn(f0.x, f0.y);
        dst[1] = __floats2half2_rn(f1.x, f1.y);
    } else if constexpr (BITS == 8) {
        const uint32_t pk = __ldg(reinterpret_cast<const uint32_t *>(plane) + h_idx * 32u + size_t(d4));
        const float sc = __half2float(__ldg(scales + h_idx * 4u + size_t(d4 >> 3)));
        dst[0] = __floats2half2_rn(float(int8_t(pk & 0xFFu)) * sc, float(int8_t((pk >> 8) & 0xFFu)) * sc);
        dst[1] = __floats2half2_rn(float(int8_t((pk >> 16) & 0xFFu)) * sc, float(int8_t((pk >> 24) & 0xFFu)) * sc);
    } else {
        const uint16_t pk = __ldg(reinterpret_cast<const uint16_t *>(plane) + h_idx * 32u + size_t(d4));
        const float sc = __half2float(__ldg(scales + h_idx * 4u + size_t(d4 >> 3)));
        dst[0] = __floats2half2_rn(float(int(pk & 0xFu) - 8) * sc, float(int((pk >> 4) & 0xFu) - 8) * sc);
        dst[1] = __floats2half2_rn(float(int((pk >> 8) & 0xFu) - 8) * sc, float(int((pk >> 12) & 0xFu) - 8) * sc);
    }
}
#endif

// Dense grid: dim3(n_splits, n_head_kv, (rows * gqa + 31) / 32), blockDim = 128 (4 warps).
// Indirect QSA picks grid (`picks != nullptr`): dim3(rows * ((gqa + 31) / 32), n_splits, n_head_kv).
// Writes the exact `part` layout expected by attention_hd128_merge_gate().
template <int K_BITS, int V_BITS>
__global__ void __launch_bounds__(128) muse_attn_decode_tc_volta_split_hd128_k(
    const bf16 * __restrict__ q,
    const void * __restrict__ kc,
    const void * __restrict__ vc,
    const __half * __restrict__ kc_s,
    const __half * __restrict__ vc_s,
    float * __restrict__ part,
    const int * __restrict__ dpos,
    int rows,
    int n_head,
    int n_head_kv,
    int n_splits,
    int row_offset,
    float scale,
    int window,
    int ring,
    const int * __restrict__ tree_dep = nullptr,
    const uint16_t * __restrict__ tree_anc = nullptr,
    const int32_t * __restrict__ picks = nullptr,
    int pick_width = 0,
    uint32_t row_mask = 0xffffffffu
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    constexpr int BM = 32;
    constexpr int BN = 32;
    constexpr int WARPS = 4;
    constexpr int KSTR = 136;
    __shared__ __half sK[BN][KSTR];
    __shared__ __half sV[BN][KSTR];
    __shared__ __half sP[WARPS][8][36];

    const int split_id = picks ? int(blockIdx.y) : int(blockIdx.x);
    const int gqa = n_head / n_head_kv;
    const int q_total = rows * gqa;
    const int q_blocks_per_row = (gqa + BM - 1) / BM;
    const int kv_h = picks ? int(blockIdx.z) : int(blockIdx.y);
    const int pick_row = picks ? (int(blockIdx.x) / q_blocks_per_row) : 0;
    if (picks) {
        if (pick_row >= rows || (row_mask != 0xffffffffu && (pick_row >= 32 || !((row_mask >> pick_row) & 1u)))) {
            return;
        }
    }
    const int qb = picks ? (int(blockIdx.x) % q_blocks_per_row) : int(blockIdx.z);
    const int q_base = qb * BM;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int frag = (lane & 3) + (lane >= 16 ? 4 : 0);
    const int r0_off = (lane & 1) + (lane >= 16 ? 4 : 0);
    const int c0_off = lane & 2;

    const int my_q = q_base + warp * 8 + frag;
    const bool my_q_ok = picks ? (my_q < gqa) : (my_q < q_total);
    const int my_row = my_q_ok ? (picks ? pick_row : (my_q / gqa)) : 0;
    const int my_h = kv_h * gqa + (my_q_ok ? (picks ? my_q : (my_q % gqa)) : 0);

    const int eff_window = picks ? 0 : window;
    const int eff_ring = picks ? 0 : ring;
    const int * eff_tdep = picks ? nullptr : tree_dep;
    const uint16_t * eff_tanc = picks ? nullptr : tree_anc;
    const int32_t * row_picks = picks ? (picks + size_t(pick_row) * size_t(pick_width)) : nullptr;

    const int global_base_pos = picks ? (pick_width - 1) : *dpos;
    const int base_pos = picks ? (pick_width - 1) : (global_base_pos + row_offset);
    const int row_lo = picks ? 0 : min(q_base / gqa, rows - 1);
    const int row_hi = picks ? 0 : min(min(q_base + BM - 1, q_total - 1) / gqa, rows - 1);
    const int qp_lo = eff_tdep ? base_pos : (base_pos + row_lo);
    const int qp_hi = base_pos + row_hi;
    const int k_min = (eff_window > 0 && qp_lo + 1 > eff_window) ? (qp_lo + 1 - eff_window) : 0;
    const int k_max = picks ? pick_width : (qp_hi + 1);
    const int t_beg = k_min / BN;
    const int t_end = (k_max + BN - 1) / BN;
    const int rem = t_beg % n_splits;
    const int delta = (split_id >= rem) ? (split_id - rem) : (n_splits - rem + split_id);
    const int t_first = t_beg + delta;

    const int out_q0 = q_base + warp * 8 + r0_off;
    const int out_q1 = out_q0 + 2;
    const bool out_ok0 = picks ? (out_q0 < gqa) : (out_q0 < q_total);
    const bool out_ok1 = picks ? (out_q1 < gqa) : (out_q1 < q_total);
    const int out_r0 = out_ok0 ? (picks ? pick_row : (out_q0 / gqa)) : -1;
    const int out_h0 = out_ok0 ? (kv_h * gqa + (picks ? out_q0 : (out_q0 % gqa))) : 0;
    const int out_r1 = out_ok1 ? (picks ? pick_row : (out_q1 / gqa)) : -1;
    const int out_h1 = out_ok1 ? (kv_h * gqa + (picks ? out_q1 : (out_q1 % gqa))) : 0;

    if (t_first >= t_end) {
        if (c0_off == 0 && qp == 0) {
            if (out_r0 >= 0) {
                float * rec = part + ((size_t(out_r0) * size_t(n_head) + size_t(out_h0)) * size_t(n_splits) + size_t(split_id)) * size_t(kAttnDecodeSplitStride);
                rec[0] = -FLT_MAX;
                rec[1] = 0.0f;
            }
            if (out_r1 >= 0) {
                float * rec = part + ((size_t(out_r1) * size_t(n_head) + size_t(out_h1)) * size_t(n_splits) + size_t(split_id)) * size_t(kAttnDecodeSplitStride);
                rec[0] = -FLT_MAX;
                rec[1] = 0.0f;
            }
        }
        return;
    }

    uint32_t q_reg[8][2];
    if (my_q_ok) {
        const bf16 * qptr = q + (size_t(my_row) * size_t(n_head) + size_t(my_h)) * 128u + qp * 32;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint2 raw = __ldg(reinterpret_cast<const uint2 *>(qptr + u * 4));
            const __nv_bfloat162 * b2 = reinterpret_cast<const __nv_bfloat162 *>(&raw);
            const float2 f0 = __bfloat1622float2(b2[0]);
            const float2 f1 = __bfloat1622float2(b2[1]);
            q_reg[u][0] = muse_volta_pk_h2(f0.x, f0.y);
            q_reg[u][1] = muse_volta_pk_h2(f1.x, f1.y);
        }
    } else {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            q_reg[u][0] = 0u;
            q_reg[u][1] = 0u;
        }
    }

    const int slot_qpr0 = (out_r0 >= 0) ? (picks ? (pick_width - 1) : (base_pos + out_r0)) : -1;
    const int slot_qpr1 = (out_r1 >= 0) ? (picks ? (pick_width - 1) : (base_pos + out_r1)) : -1;
    const int qp_row0 = (out_r0 >= 0) ? (picks ? (pick_width - 1) : (global_base_pos + (eff_tdep ? eff_tdep[row_offset + out_r0] : (row_offset + out_r0)))) : -1;
    const int qp_row1 = (out_r1 >= 0) ? (picks ? (pick_width - 1) : (global_base_pos + (eff_tdep ? eff_tdep[row_offset + out_r1] : (row_offset + out_r1)))) : -1;
    const uint16_t mask_r0 = (out_r0 >= 0 && eff_tanc) ? eff_tanc[row_offset + out_r0] : 0xffffu;
    const uint16_t mask_r1 = (out_r1 >= 0 && eff_tanc) ? eff_tanc[row_offset + out_r1] : 0xffffu;
    const int kmin0 = (eff_window > 0 && qp_row0 + 1 > eff_window) ? (qp_row0 + 1 - eff_window) : 0;
    const int kmin1 = (eff_window > 0 && qp_row1 + 1 > eff_window) ? (qp_row1 + 1 - eff_window) : 0;

    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;
    float o_acc[4][8] = {};

    for (int tile = t_first; tile < t_end; tile += n_splits) {
        const int t0 = tile * BN;
        const int tn = min(BN, k_max - t0);
        for (int idx = tid; idx < BN * 32; idx += 128) {
            const int r = idx >> 5;
            const int d4 = idx & 31;
            if (r < tn) {
                const int kp = t0 + r;
                const int slot = row_picks ? __ldg(row_picks + kp) : ((eff_ring > 0) ? (kp % eff_ring) : kp);
                const size_t h_idx = size_t(slot) * size_t(n_head_kv) + size_t(kv_h);
                muse_volta_load_kv4_h2<K_BITS>(kc, kc_s, h_idx, d4, reinterpret_cast<__half2 *>(&sK[r][d4 * 4]));
                muse_volta_load_kv4_h2<V_BITS>(vc, vc_s, h_idx, d4, reinterpret_cast<__half2 *>(&sV[r][d4 * 4]));
            } else {
                *reinterpret_cast<uint2 *>(&sK[r][d4 * 4]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2 *>(&sV[r][d4 * 4]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        // Unconditional mma.sync across all 32 lanes (Volta sm_70 requires identical PC).
        float s_acc[4][8] = {};
#pragma unroll
        for (int jn = 0; jn < 4; ++jn) {
            const int kn = jn * 8 + frag;
            const bool ok_k = (kn < tn);
            const __half * kptr = &sK[ok_k ? kn : 0][qp * 32];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const uint2 kv = ok_k ? *reinterpret_cast<const uint2 *>(kptr + u * 4) : make_uint2(0u, 0u);
                muse_volta_mma884(s_acc[jn], q_reg[u][0], q_reg[u][1], kv.x, kv.y);
            }
        }
#pragma unroll
        for (int jn = 0; jn < 4; ++jn) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float v = s_acc[jn][e];
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                s_acc[jn][e] = v * scale;
            }
        }

        float m0_blk = -FLT_MAX, m1_blk = -FLT_MAX;
#pragma unroll
        for (int jn = 0; jn < 4; ++jn) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int col_local = jn * 8 + c0_off + (e & 1) + (e >= 4 ? 4 : 0);
                const int kp = t0 + col_local;
                const bool is_r1 = (e >> 1) & 1;
                const int qpr = is_r1 ? slot_qpr1 : slot_qpr0;
                const int kmn = is_r1 ? kmin1 : kmin0;
                const uint16_t msk = is_r1 ? mask_r1 : mask_r0;
                const bool tree_ok = !eff_tanc || kp < global_base_pos || ((msk >> (kp - global_base_pos)) & 1u) != 0;
                const bool ok = (col_local < tn) && (kp >= kmn) && (kp <= qpr) && tree_ok;
                const float sv = ok ? s_acc[jn][e] : -FLT_MAX;
                s_acc[jn][e] = sv;
                if (is_r1) m1_blk = fmaxf(m1_blk, sv);
                else m0_blk = fmaxf(m0_blk, sv);
            }
        }
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(0xffffffffu, m0_blk, 2));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(0xffffffffu, m1_blk, 2));
        const float m0_new = fmaxf(m0, m0_blk);
        const float m1_new = fmaxf(m1, m1_blk);
        const float a0 = (l0 > 0.0f && m0_new > -FLT_MAX * 0.5f) ? __expf(m0 - m0_new) : 0.0f;
        const float a1 = (l1 > 0.0f && m1_new > -FLT_MAX * 0.5f) ? __expf(m1 - m1_new) : 0.0f;

        float l0_blk = 0.0f, l1_blk = 0.0f;
#pragma unroll
        for (int jn = 0; jn < 4; ++jn) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const bool is_r1 = (e >> 1) & 1;
                const float mn = is_r1 ? m1_new : m0_new;
                const float p = (s_acc[jn][e] > -FLT_MAX * 0.5f) ? __expf(s_acc[jn][e] - mn) : 0.0f;
                s_acc[jn][e] = p;
                if (is_r1) l1_blk += p;
                else l0_blk += p;
            }
        }
        l0_blk += __shfl_xor_sync(0xffffffffu, l0_blk, 2);
        l1_blk += __shfl_xor_sync(0xffffffffu, l1_blk, 2);
        l0 = l0 * a0 + l0_blk;
        m0 = m0_new;
        l1 = l1 * a1 + l1_blk;
        m1 = m1_new;

#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                o_acc[dt][e] *= ((e >> 1) & 1) ? a1 : a0;
            }
        }

        if (qp == 0) {
#pragma unroll
            for (int jn = 0; jn < 4; ++jn) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r = r0_off + ((e >> 1) & 1) * 2;
                    const int c = jn * 8 + c0_off + (e & 1) + (e >= 4 ? 4 : 0);
                    sP[warp][r][c] = __float2half_rn(s_acc[jn][e]);
                }
            }
        }
        __syncwarp();

#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint2 pv = *reinterpret_cast<const uint2 *>(&sP[warp][frag][u * 4]);
            const int kb = u * 4;
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const int d = qp * 32 + dt * 8 + frag;
                const __half2 vh0 = __halves2half2(sV[kb + 0][d], sV[kb + 1][d]);
                const __half2 vh1 = __halves2half2(sV[kb + 2][d], sV[kb + 3][d]);
                muse_volta_mma884(o_acc[dt], pv.x, pv.y,
                                  *reinterpret_cast<const uint32_t *>(&vh0),
                                  *reinterpret_cast<const uint32_t *>(&vh1));
            }
        }
        __syncthreads();
    }

    if (c0_off == 0 && qp == 0) {
        if (out_r0 >= 0) {
            float * rec = part + ((size_t(out_r0) * size_t(n_head) + size_t(out_h0)) * size_t(n_splits) + size_t(split_id)) * size_t(kAttnDecodeSplitStride);
            rec[0] = m0;
            rec[1] = l0;
        }
        if (out_r1 >= 0) {
            float * rec = part + ((size_t(out_r1) * size_t(n_head) + size_t(out_h1)) * size_t(n_splits) + size_t(split_id)) * size_t(kAttnDecodeSplitStride);
            rec[0] = m1;
            rec[1] = l1;
        }
    }
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const bool is_r1 = (e >> 1) & 1;
            const int rr = is_r1 ? out_r1 : out_r0;
            if (rr >= 0) {
                const int hh = is_r1 ? out_h1 : out_h0;
                const int d = qp * 32 + dt * 8 + c0_off + (e & 1) + (e >= 4 ? 4 : 0);
                float * rec = part + ((size_t(rr) * size_t(n_head) + size_t(hh)) * size_t(n_splits) + size_t(split_id)) * size_t(kAttnDecodeSplitStride);
                rec[4 + d] = o_acc[dt][e];
            }
        }
    }
#else
    (void)q; (void)kc; (void)vc; (void)kc_s; (void)vc_s; (void)part; (void)dpos;
    (void)rows; (void)n_head; (void)n_head_kv; (void)n_splits; (void)row_offset;
    (void)scale; (void)window; (void)ring; (void)tree_dep; (void)tree_anc;
    (void)picks; (void)pick_width; (void)row_mask;
#endif
}
