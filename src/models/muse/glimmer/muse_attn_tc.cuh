#pragma once
// Tensor-Core FlashAttention-2 prefill kernel for Muse Glimmer HD = 128 (sm_80+, mma.m16n8k16 bf16->f32).
// Included from muse_kernels.cu inside its anonymous namespace so helpers (muse_tq4_sign, muse_wht32, etc.) stay shared.

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t muse_pack_bf16_2(bf16 lo, bf16 hi) {
    return uint32_t(__bfloat16_as_ushort(lo)) | (uint32_t(__bfloat16_as_ushort(hi)) << 16);
}

template <int BITS>
__device__ __forceinline__ uint4 muse_load_kv_tile_vec8(
    const void * __restrict__ plane,
    const __half * __restrict__ scales,
    size_t h_idx,
    int c16
) {
    static_assert(BITS == 16 || BITS == 8 || BITS == 4, "BITS must be 16, 8, or 4");
    if constexpr (BITS == 16) {
        return __ldg(reinterpret_cast<const uint4 *>(plane) + h_idx * 16u + size_t(c16));
    } else if constexpr (BITS == 8) {
        const uint2 pk2 = __ldg(reinterpret_cast<const uint2 *>(plane) + h_idx * 16u + size_t(c16));
        const float s = __half2float(__ldg(scales + h_idx * 4u + size_t(c16 >> 2)));
        const uint32_t w0 = pk2.x;
        const uint32_t w1 = pk2.y;
        uint32_t o[4];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int8_t q0 = int8_t((w0 >> (16 * u)) & 0xFFu);
            const int8_t q1 = int8_t((w0 >> (16 * u + 8)) & 0xFFu);
            const int8_t q2 = int8_t((w1 >> (16 * u)) & 0xFFu);
            const int8_t q3 = int8_t((w1 >> (16 * u + 8)) & 0xFFu);
            o[u] = muse_pack_bf16_2(__float2bfloat16_rn(float(q0) * s), __float2bfloat16_rn(float(q1) * s));
            o[u + 2] = muse_pack_bf16_2(__float2bfloat16_rn(float(q2) * s), __float2bfloat16_rn(float(q3) * s));
        }
        return make_uint4(o[0], o[1], o[2], o[3]);
    } else {
        const uint32_t pk = __ldg(reinterpret_cast<const uint32_t *>(plane) + h_idx * 16u + size_t(c16));
        const float s = __half2float(__ldg(scales + h_idx * 4u + size_t(c16 >> 2)));
        uint32_t o[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t b = (pk >> (8 * u)) & 0xFFu;
            const bf16 h0 = __float2bfloat16_rn(float(int(b & 0xFu) - 8) * s);
            const bf16 h1 = __float2bfloat16_rn(float(int(b >> 4) - 8) * s);
            o[u] = muse_pack_bf16_2(h0, h1);
        }
        return make_uint4(o[0], o[1], o[2], o[3]);
    }
}
#endif

// Grid: dim3(n_head_kv, (rows * gqa + 63) / 64), blockDim.x = 128 (4 warps).
// Each block handles BM=64 flattened (row, h_local) queries for one KV head, tiling keys by BN=32.
template <PrepOut MODE, int BM = 64, int BN = 32, int K_BITS = 16, int V_BITS = 16>
__global__ void __launch_bounds__(128) muse_attn_prefill_tc_hd128_k(
    const bf16 * __restrict__ q,
    const void * __restrict__ kc,
    const void * __restrict__ vc,
    const __half * __restrict__ kc_s,
    const __half * __restrict__ vc_s,
    const bf16 * __restrict__ gate,
    size_t gate_stride,
    void * __restrict__ out,
    const int * __restrict__ dpos,
    int rows,
    int n_head,
    int n_head_kv,
    float scale,
    int window,
    int ring
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int D = 128;
    constexpr int LDS = D + 8;  // 136 bf16 = 272 bytes (avoids 32-way bank conflicts)
    __shared__ __align__(16) bf16 sq[BM][LDS];
    __shared__ __align__(16) bf16 sk[BN][LDS];
    __shared__ __align__(16) bf16 sv[BN][LDS];

    const int kv_h = int(blockIdx.x);
    const int gqa = n_head / n_head_kv;
    const int total_q = rows * gqa;
    const int q_blk_base = int(blockIdx.y) * BM;
    if (q_blk_base >= total_q) {
        return;
    }

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wm = warp * 16;

    // Load Q tile [BM, 128] into shared memory (uint4 = 8 bf16 per thread).
    constexpr int q_vecs = (BM * D) / 8;
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    for (int idx = tid; idx < q_vecs; idx += 128) {
        const int r = idx >> 4;
        const int c8 = (idx & 15) * 8;
        const int q_idx = q_blk_base + r;
        uint4 v = zero4;
        if (q_idx < total_q) {
            const int row = q_idx / gqa;
            const int h_local = q_idx % gqa;
            const int h = kv_h * gqa + h_local;
            const size_t q_off = (size_t(row) * size_t(n_head) + size_t(h)) * D + size_t(c8);
            v = __ldg(reinterpret_cast<const uint4 *>(q + q_off));
        }
        *reinterpret_cast<uint4 *>(&sq[r][c8]) = v;
    }

    const int base_pos = *dpos;
    const int row_min = q_blk_base / gqa;
    const int row_max = min(total_q - 1, q_blk_base + BM - 1) / gqa;
    const int blk_qpos_min = base_pos + row_min;
    const int blk_qpos_max = base_pos + row_max;
    const int blk_k_start = (window > 0 && blk_qpos_min + 1 > window) ? (blk_qpos_min + 1 - window) : 0;
    const int blk_k_end = blk_qpos_max + 1;

    // Per-thread query positions for MMA rows g and g + 8.
    const int qi0 = q_blk_base + wm + g;
    const int qi1 = qi0 + 8;
    const bool act0 = qi0 < total_q;
    const bool act1 = qi1 < total_q;
    const int qpos0 = act0 ? (base_pos + qi0 / gqa) : -1;
    const int qpos1 = act1 ? (base_pos + qi1 / gqa) : -1;
    const int kbeg0 = (window > 0 && qpos0 + 1 > window) ? (qpos0 + 1 - window) : 0;
    const int kbeg1 = (window > 0 && qpos1 + 1 > window) ? (qpos1 + 1 - window) : 0;
    const int blk_kbeg_max = (window > 0 && blk_qpos_max + 1 > window) ? (blk_qpos_max + 1 - window) : 0;

    float o_acc[16][4] = {};
    float m0 = -FLT_MAX;
    float m1 = -FLT_MAX;
    float l0 = 0.0f;
    float l1 = 0.0f;

    constexpr int kv_vecs = (BN * D) / 8;

    __syncthreads();

    for (int k0 = blk_k_start; k0 < blk_k_end; k0 += BN) {
        const int k_tile = min(BN, blk_k_end - k0);
        const int slot0 = (ring > 0) ? (k0 % ring) : k0;
        for (int idx = tid; idx < kv_vecs; idx += 128) {
            const int j = idx >> 4;
            const int c16 = idx & 15;
            if (j < k_tile) {
                int slot = slot0 + j;
                if (ring > 0 && slot >= ring) {
                    slot -= ring;
                }
                const size_t h_idx = size_t(slot) * size_t(n_head_kv) + size_t(kv_h);
                *reinterpret_cast<uint4 *>(&sk[j][c16 * 8]) = muse_load_kv_tile_vec8<K_BITS>(kc, kc_s, h_idx, c16);
                *reinterpret_cast<uint4 *>(&sv[j][c16 * 8]) = muse_load_kv_tile_vec8<V_BITS>(vc, vc_s, h_idx, c16);
            } else {
                *reinterpret_cast<uint4 *>(&sk[j][c16 * 8]) = zero4;
                *reinterpret_cast<uint4 *>(&sv[j][c16 * 8]) = zero4;
            }
        }
        __syncthreads();

        // 1) S = Q @ K^T  ([16, 128] @ [32, 128]^T -> [16, 32])
        float s_acc[4][4] = {};
#pragma unroll
        for (int kstep = 0; kstep < 8; ++kstep) {
            const int kk = kstep * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t *>(&sq[wm + g][kk + 2 * t]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t *>(&sq[wm + g + 8][kk + 2 * t]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t *>(&sq[wm + g][kk + 8 + 2 * t]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t *>(&sq[wm + g + 8][kk + 8 + 2 * t]);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int kn = ni * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&sk[kn][kk + 2 * t]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t *>(&sk[kn][kk + 8 + 2 * t]);
                tqllm_dev::mma_f32_bf16_k16r(
                    s_acc[ni][0], s_acc[ni][1], s_acc[ni][2], s_acc[ni][3],
                    a0, a1, a2, a3, b0, b1);
            }
        }

        // 2) Apply scale + causal/SWA mask + online softmax in registers.
        const bool full_valid = (k0 >= blk_kbeg_max) && (k0 + BN - 1 <= blk_qpos_min) && (k_tile == BN);
        float mt0 = -FLT_MAX;
        float mt1 = -FLT_MAX;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int kc0 = k0 + ni * 8 + 2 * t;
            const int kc1 = kc0 + 1;
            float v00 = s_acc[ni][0] * scale;
            float v01 = s_acc[ni][1] * scale;
            float v10 = s_acc[ni][2] * scale;
            float v11 = s_acc[ni][3] * scale;
            if (!full_valid) {
                if (!act0 || kc0 < kbeg0 || kc0 > qpos0 || kc0 >= k0 + k_tile) v00 = -FLT_MAX;
                if (!act0 || kc1 < kbeg0 || kc1 > qpos0 || kc1 >= k0 + k_tile) v01 = -FLT_MAX;
                if (!act1 || kc0 < kbeg1 || kc0 > qpos1 || kc0 >= k0 + k_tile) v10 = -FLT_MAX;
                if (!act1 || kc1 < kbeg1 || kc1 > qpos1 || kc1 >= k0 + k_tile) v11 = -FLT_MAX;
            }
            s_acc[ni][0] = v00;
            s_acc[ni][1] = v01;
            s_acc[ni][2] = v10;
            s_acc[ni][3] = v11;
            mt0 = fmaxf(mt0, fmaxf(v00, v01));
            mt1 = fmaxf(mt1, fmaxf(v10, v11));
        }
#pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, off));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, off));
        }

        const float mn0 = fmaxf(m0, mt0);
        const float mn1 = fmaxf(m1, mt1);
        const float alpha0 = (l0 > 0.0f && mn0 > -FLT_MAX * 0.5f) ? __expf(m0 - mn0) : 0.0f;
        const float alpha1 = (l1 > 0.0f && mn1 > -FLT_MAX * 0.5f) ? __expf(m1 - mn1) : 0.0f;
        m0 = mn0;
        m1 = mn1;
        l0 *= alpha0;
        l1 *= alpha1;
#pragma unroll
        for (int di = 0; di < 16; ++di) {
            o_acc[di][0] *= alpha0;
            o_acc[di][1] *= alpha0;
            o_acc[di][2] *= alpha1;
            o_acc[di][3] *= alpha1;
        }

        float lt0 = 0.0f;
        float lt1 = 0.0f;
        uint32_t p_frag[2][4];
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int n0 = ks * 2;
            const int n1 = ks * 2 + 1;
            const float p00 = (s_acc[n0][0] > -FLT_MAX * 0.5f) ? __expf(s_acc[n0][0] - mn0) : 0.0f;
            const float p01 = (s_acc[n0][1] > -FLT_MAX * 0.5f) ? __expf(s_acc[n0][1] - mn0) : 0.0f;
            const float p10 = (s_acc[n0][2] > -FLT_MAX * 0.5f) ? __expf(s_acc[n0][2] - mn1) : 0.0f;
            const float p11 = (s_acc[n0][3] > -FLT_MAX * 0.5f) ? __expf(s_acc[n0][3] - mn1) : 0.0f;
            const float q00 = (s_acc[n1][0] > -FLT_MAX * 0.5f) ? __expf(s_acc[n1][0] - mn0) : 0.0f;
            const float q01 = (s_acc[n1][1] > -FLT_MAX * 0.5f) ? __expf(s_acc[n1][1] - mn0) : 0.0f;
            const float q10 = (s_acc[n1][2] > -FLT_MAX * 0.5f) ? __expf(s_acc[n1][2] - mn1) : 0.0f;
            const float q11 = (s_acc[n1][3] > -FLT_MAX * 0.5f) ? __expf(s_acc[n1][3] - mn1) : 0.0f;
            lt0 += (p00 + p01) + (q00 + q01);
            lt1 += (p10 + p11) + (q10 + q11);
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(p00, p01);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(p10, p11);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(q00, q01);
            const __nv_bfloat162 b3 = __floats2bfloat162_rn(q10, q11);
            p_frag[ks][0] = *reinterpret_cast<const uint32_t *>(&b0);
            p_frag[ks][1] = *reinterpret_cast<const uint32_t *>(&b1);
            p_frag[ks][2] = *reinterpret_cast<const uint32_t *>(&b2);
            p_frag[ks][3] = *reinterpret_cast<const uint32_t *>(&b3);
        }
#pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            lt0 += __shfl_xor_sync(0xffffffffu, lt0, off);
            lt1 += __shfl_xor_sync(0xffffffffu, lt1, off);
        }
        l0 += lt0;
        l1 += lt1;

        // 3) O += P @ V  ([16, 32] @ [32, 128] -> [16, 128])
#pragma unroll
        for (int di = 0; di < 16; ++di) {
            const int d = di * 8 + g;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int kk = ks * 16;
                const uint32_t b0 = muse_pack_bf16_2(sv[kk + 2 * t][d], sv[kk + 2 * t + 1][d]);
                const uint32_t b1 = muse_pack_bf16_2(sv[kk + 8 + 2 * t][d], sv[kk + 8 + 2 * t + 1][d]);
                tqllm_dev::mma_f32_bf16_k16r(
                    o_acc[di][0], o_acc[di][1], o_acc[di][2], o_acc[di][3],
                    p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
                    b0, b1);
            }
        }
        __syncthreads();
    }

    // 4) Epilogue: normalize, sigmoid gate, and emit PrepOut (reusing sq for rotated modes).
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int r0_idx = act0 ? (qi0 / gqa) : 0;
    const int h0 = act0 ? (kv_h * gqa + (qi0 % gqa)) : 0;
    const int r1_idx = act1 ? (qi1 / gqa) : 0;
    const int h1 = act1 ? (kv_h * gqa + (qi1 % gqa)) : 0;
    const bf16 * gr0 = gate + size_t(r0_idx) * gate_stride + size_t(h0) * D;
    const bf16 * gr1 = gate + size_t(r1_idx) * gate_stride + size_t(h1) * D;
    const size_t out0 = (size_t(r0_idx) * size_t(n_head) + size_t(h0)) * D;
    const size_t out1 = (size_t(r1_idx) * size_t(n_head) + size_t(h1)) * D;

#pragma unroll
    for (int di = 0; di < 16; ++di) {
        const int d = di * 8 + 2 * t;
        if (act0) {
            const float a0 = __bfloat162float(__float2bfloat16_rn(o_acc[di][0] * inv_l0));
            const float a1 = __bfloat162float(__float2bfloat16_rn(o_acc[di][1] * inv_l0));
            const float g0 = __bfloat162float(gr0[d]);
            const float g1 = __bfloat162float(gr0[d + 1]);
            const float y0 = __bfloat162float(__float2bfloat16_rn(a0 / (1.0f + expf(-g0))));
            const float y1 = __bfloat162float(__float2bfloat16_rn(a1 / (1.0f + expf(-g1))));
            if constexpr (MODE == PrepOut::Bf16) {
                static_cast<bf16 *>(out)[out0 + d] = __float2bfloat16_rn(y0);
                static_cast<bf16 *>(out)[out0 + d + 1] = __float2bfloat16_rn(y1);
            } else if constexpr (MODE == PrepOut::F16Plain) {
                static_cast<__half *>(out)[out0 + d] = __float2half_rn(y0);
                static_cast<__half *>(out)[out0 + d + 1] = __float2half_rn(y1);
            } else {
                sq[wm + g][d] = __float2bfloat16_rn(y0);
                sq[wm + g][d + 1] = __float2bfloat16_rn(y1);
            }
        }
        if (act1) {
            const float a0 = __bfloat162float(__float2bfloat16_rn(o_acc[di][2] * inv_l1));
            const float a1 = __bfloat162float(__float2bfloat16_rn(o_acc[di][3] * inv_l1));
            const float g0 = __bfloat162float(gr1[d]);
            const float g1 = __bfloat162float(gr1[d + 1]);
            const float y0 = __bfloat162float(__float2bfloat16_rn(a0 / (1.0f + expf(-g0))));
            const float y1 = __bfloat162float(__float2bfloat16_rn(a1 / (1.0f + expf(-g1))));
            if constexpr (MODE == PrepOut::Bf16) {
                static_cast<bf16 *>(out)[out1 + d] = __float2bfloat16_rn(y0);
                static_cast<bf16 *>(out)[out1 + d + 1] = __float2bfloat16_rn(y1);
            } else if constexpr (MODE == PrepOut::F16Plain) {
                static_cast<__half *>(out)[out1 + d] = __float2half_rn(y0);
                static_cast<__half *>(out)[out1 + d + 1] = __float2half_rn(y1);
            } else {
                sq[wm + g + 8][d] = __float2bfloat16_rn(y0);
                sq[wm + g + 8][d + 1] = __float2bfloat16_rn(y1);
            }
        }
    }

    if constexpr (MODE == PrepOut::F16Tq4Rot128) {
        __syncwarp();
        for (int r = 0; r < 16; ++r) {
            const int qi = q_blk_base + wm + r;
            if (qi >= total_q) continue;
            const int row = qi / gqa;
            const int h = kv_h * gqa + (qi % gqa);
            const size_t out_off = (size_t(row) * size_t(n_head) + size_t(h)) * D;
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] = __bfloat162float(sq[wm + r][4 * lane + j]) * muse_tq4_sign(4 * lane + j);
            }
            float a = v[0], b = v[1];
            v[0] = a + b; v[1] = a - b;
            a = v[2]; b = v[3];
            v[2] = a + b; v[3] = a - b;
            a = v[0]; b = v[2];
            v[0] = a + b; v[2] = a - b;
            a = v[1]; b = v[3];
            v[1] = a + b; v[3] = a - b;
#pragma unroll
            for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float other = __shfl_xor_sync(0xffffffffu, v[j], m);
                    v[j] = (lane & m) ? (other - v[j]) : (v[j] + other);
                }
            }
            uint2 outv;
            __half2 * o2 = reinterpret_cast<__half2 *>(&outv);
            o2[0] = __floats2half2_rn(v[0] * 0.08838834764831845f, v[1] * 0.08838834764831845f);
            o2[1] = __floats2half2_rn(v[2] * 0.08838834764831845f, v[3] * 0.08838834764831845f);
            reinterpret_cast<uint2 *>(static_cast<__half *>(out) + out_off)[lane] = outv;
        }
    } else if constexpr (MODE == PrepOut::F16Tq3Rot32) {
        __syncwarp();
        for (int r = 0; r < 16; ++r) {
            const int qi = q_blk_base + wm + r;
            if (qi >= total_q) continue;
            const int row = qi / gqa;
            const int h = kv_h * gqa + (qi % gqa);
            const size_t out_off = (size_t(row) * size_t(n_head) + size_t(h)) * D;
            __half * yh = static_cast<__half *>(out) + out_off;
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                const int d = blk * 32 + lane;
                const float rv = muse_wht32(__bfloat162float(sq[wm + r][d]) * kMuseTq3Signs[lane], lane);
                yh[d] = __float2half_rn(rv);
            }
        }
    }
#else
    (void)q; (void)kc; (void)vc; (void)kc_s; (void)vc_s; (void)gate; (void)gate_stride; (void)out;
    (void)dpos; (void)rows; (void)n_head; (void)n_head_kv; (void)scale; (void)window; (void)ring;
#endif
}
