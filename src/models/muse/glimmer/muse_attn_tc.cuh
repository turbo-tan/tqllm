#pragma once
// Tensor-Core FlashAttention-2 prefill and split-K decode/verify kernels for Muse Glimmer HD = 128 (sm_80+, mma.m16n8k16 bf16->f32).
// Included from muse_kernels.cu and muse_kv_quant.cu inside their anonymous namespaces so helpers stay shared.

inline bool muse_dev_has_tc_sm80() {
    static int8_t cache[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        return false;
    }
    int8_t c = cache[dev];
    if (c == 0) {
        int maj = 0;
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        c = (maj >= 8) ? 1 : -1;
        cache[dev] = c;
    }
    return c > 0;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void muse_cp_async16_cg(void * smem_ptr, const void * gmem_ptr, bool pred) {
    const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s_addr), "l"(gmem_ptr), "r"(src_bytes));
}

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

// Grid: dim3(n_head_kv, (rows * gqa + BM - 1) / BM), blockDim.x = (BM / 16) * 32.
// Each block handles BM flattened (row, h_local) queries for one KV head, tiling keys by BN=32.
template <PrepOut MODE, int BM = 64, int BN = 32, int K_BITS = 16, int V_BITS = 16>
__global__ void __launch_bounds__((BM / 16) * 32, (BM >= 128 && (MODE == PrepOut::Bf16 || MODE == PrepOut::F16Plain)) ? 2 : 1)
muse_attn_prefill_tc_hd128_k(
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
    constexpr int THREADS = (BM / 16) * 32;
    constexpr bool Q_IN_REGS = (MODE == PrepOut::Bf16 || MODE == PrepOut::F16Plain);
    constexpr int STAGES = (Q_IN_REGS && K_BITS == 16 && V_BITS == 16) ? 2 : 1;
    __shared__ __align__(16) bf16 sq[Q_IN_REGS ? 1 : BM][LDS];
    __shared__ __align__(16) bf16 sk[STAGES][BN][LDS];
    __shared__ __align__(16) bf16 sv[STAGES][BN][LDS];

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

    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    if constexpr (!Q_IN_REGS) {
        constexpr int q_vecs = (BM * D) / 8;
        for (int idx = tid; idx < q_vecs; idx += THREADS) {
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

    uint32_t q_frag[8][4];
    if constexpr (Q_IN_REGS) {
        const bf16 * qp0 = act0 ? (q + (size_t(qi0 / gqa) * size_t(n_head) + size_t(kv_h * gqa + (qi0 % gqa))) * D) : nullptr;
        const bf16 * qp1 = act1 ? (q + (size_t(qi1 / gqa) * size_t(n_head) + size_t(kv_h * gqa + (qi1 % gqa))) * D) : nullptr;
#pragma unroll
        for (int kstep = 0; kstep < 8; ++kstep) {
            const int kk = kstep * 16;
            q_frag[kstep][0] = act0 ? __ldg(reinterpret_cast<const uint32_t *>(qp0 + kk + 2 * t)) : 0u;
            q_frag[kstep][1] = act1 ? __ldg(reinterpret_cast<const uint32_t *>(qp1 + kk + 2 * t)) : 0u;
            q_frag[kstep][2] = act0 ? __ldg(reinterpret_cast<const uint32_t *>(qp0 + kk + 8 + 2 * t)) : 0u;
            q_frag[kstep][3] = act1 ? __ldg(reinterpret_cast<const uint32_t *>(qp1 + kk + 8 + 2 * t)) : 0u;
        }
    }

    float o_acc[16][4] = {};
    float m0 = -FLT_MAX;
    float m1 = -FLT_MAX;
    float l0 = 0.0f;
    float l1 = 0.0f;

    constexpr int kv_vecs = (BN * D) / 8;

    if constexpr (!Q_IN_REGS) {
        __syncthreads();
    }

    auto load_kv_stage = [&](int st, int k_base) {
        const int k_tile = min(BN, blk_k_end - k_base);
        const int slot0 = (ring > 0) ? (k_base % ring) : k_base;
        for (int idx = tid; idx < kv_vecs; idx += THREADS) {
            const int j = idx >> 4;
            const int c16 = idx & 15;
            if (j < k_tile) {
                int slot = slot0 + j;
                if (ring > 0 && slot >= ring) {
                    slot -= ring;
                }
                const size_t h_idx = size_t(slot) * size_t(n_head_kv) + size_t(kv_h);
                if constexpr (STAGES == 2) {
                    const uint4 * kp = reinterpret_cast<const uint4 *>(kc) + h_idx * 16u + size_t(c16);
                    const uint4 * vp = reinterpret_cast<const uint4 *>(vc) + h_idx * 16u + size_t(c16);
                    tqllm_dev::cp_async_cg16(&sk[st][j][c16 * 8], kp, 16);
                    tqllm_dev::cp_async_cg16(&sv[st][j][c16 * 8], vp, 16);
                } else {
                    *reinterpret_cast<uint4 *>(&sk[st][j][c16 * 8]) = muse_load_kv_tile_vec8<K_BITS>(kc, kc_s, h_idx, c16);
                    *reinterpret_cast<uint4 *>(&sv[st][j][c16 * 8]) = muse_load_kv_tile_vec8<V_BITS>(vc, vc_s, h_idx, c16);
                }
            } else {
                *reinterpret_cast<uint4 *>(&sk[st][j][c16 * 8]) = zero4;
                *reinterpret_cast<uint4 *>(&sv[st][j][c16 * 8]) = zero4;
            }
        }
    };

    if constexpr (STAGES == 2) {
        if (blk_k_start < blk_k_end) {
            load_kv_stage(0, blk_k_start);
            tqllm_dev::cp_async_commit();
        }
    }

    for (int k0 = blk_k_start, step = 0; k0 < blk_k_end; k0 += BN, ++step) {
        const int st = (STAGES == 2) ? (step & 1) : 0;
        const int k_tile = min(BN, blk_k_end - k0);
        if constexpr (STAGES == 2) {
            tqllm_dev::cp_async_wait<0>();
            __syncthreads();
            if (k0 + BN < blk_k_end) {
                load_kv_stage(st ^ 1, k0 + BN);
                tqllm_dev::cp_async_commit();
            }
        } else {
            load_kv_stage(0, k0);
            __syncthreads();
        }

        // 1) S = Q @ K^T  ([16, 128] @ [32, 128]^T -> [16, 32])
        float s_acc[4][4] = {};
#pragma unroll
        for (int kstep = 0; kstep < 8; ++kstep) {
            const int kk = kstep * 16;
            uint32_t a0, a1, a2, a3;
            if constexpr (Q_IN_REGS) {
                a0 = q_frag[kstep][0];
                a1 = q_frag[kstep][1];
                a2 = q_frag[kstep][2];
                a3 = q_frag[kstep][3];
            } else {
                a0 = *reinterpret_cast<const uint32_t *>(&sq[wm + g][kk + 2 * t]);
                a1 = *reinterpret_cast<const uint32_t *>(&sq[wm + g + 8][kk + 2 * t]);
                a2 = *reinterpret_cast<const uint32_t *>(&sq[wm + g][kk + 8 + 2 * t]);
                a3 = *reinterpret_cast<const uint32_t *>(&sq[wm + g + 8][kk + 8 + 2 * t]);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                uint32_t kb[2];
                tqllm_dev::ldsm<2, false>(kb, &sk[st][ni * 8 + (lane & 7)][kk + ((lane >> 3) & 1) * 8]);
                tqllm_dev::mma_f32_bf16_k16r(
                    s_acc[ni][0], s_acc[ni][1], s_acc[ni][2], s_acc[ni][3],
                    a0, a1, a2, a3, kb[0], kb[1]);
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

        // 3) O += P @ V  ([16, 32] @ [32, 128] -> [16, 128]) via hardware transposed ldmatrix.x4
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kk = ks * 16;
#pragma unroll
            for (int di2 = 0; di2 < 8; ++di2) {
                const int di0 = di2 * 2;
                const int di1 = di0 + 1;
                uint32_t vb[4];
                tqllm_dev::ldsm<4, true>(vb, &sv[st][kk + ((lane >> 3) & 1) * 8 + (lane & 7)][di2 * 16 + (lane >> 4) * 8]);
                tqllm_dev::mma_f32_bf16_k16r(
                    o_acc[di0][0], o_acc[di0][1], o_acc[di0][2], o_acc[di0][3],
                    p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
                    vb[0], vb[1]);
                tqllm_dev::mma_f32_bf16_k16r(
                    o_acc[di1][0], o_acc[di1][1], o_acc[di1][2], o_acc[di1][3],
                    p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
                    vb[2], vb[3]);
            }
        }
        if constexpr (STAGES == 1) {
            __syncthreads();
        }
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

// Split-K Tensor-Core FlashAttention-2 for decode & speculative verify (1 <= rows <= 16, HD = 128, sm_80+).
// Global tile-to-split mapping (k0 / 32) % n_splits == split_id keeps every query's FP32 accumulation order
// 100% invariant to rows (M=1 plain decode vs M=8/16 DFlash2 verify) and base_pos, while reading KV once per
// 64 flattened (row, gqa_head) queries instead of once per row.
// Dense grid: dim3(n_splits, n_head_kv, (rows * gqa + 63) / 64).
// Indirect QSA picks grid (`picks != nullptr`): dim3(rows * ((gqa + 63) / 64), n_splits, n_head_kv), scheduling
// all active verify rows on the same KV split together in Wave 1 for L2 locality while reading KV directly via `picks`.
template <int BM = 64, int BN = 32, int K_BITS = 16, int V_BITS = 16>
__global__ void __launch_bounds__(128, 2) muse_attn_decode_tc_split_hd128_k(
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
    float scale,
    int window,
    int ring,
    const int * __restrict__ tree_dep = nullptr,
    const uint16_t * __restrict__ tree_anc = nullptr,
    const int32_t * __restrict__ picks = nullptr,
    int pick_width = 0,
    uint32_t row_mask = 0xffffffffu
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int D = 128;
    constexpr int LDS = D + 8;
    __shared__ __align__(16) bf16 sk[BN][LDS];
    __shared__ __align__(16) bf16 sv[BN][LDS];

    const int split_id = picks ? int(blockIdx.y) : int(blockIdx.x);
    const int gqa = n_head / n_head_kv;
    const int total_q = rows * gqa;
    const int q_blocks_per_row = (gqa + BM - 1) / BM;
    const int kv_h = picks ? int(blockIdx.z) : int(blockIdx.y);
    const int pick_row = picks ? (int(blockIdx.x) / q_blocks_per_row) : 0;
    if (picks) {
        if (pick_row >= rows || (row_mask != 0xffffffffu && (pick_row >= 32 || !((row_mask >> pick_row) & 1u)))) {
            return;
        }
    }
    const int q_blk_base = picks ? ((int(blockIdx.x) % q_blocks_per_row) * BM) : (int(blockIdx.z) * BM);
    if (!picks && q_blk_base >= total_q) {
        return;
    }

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wm = warp * 16;

    const int qi0 = q_blk_base + wm + g;
    const int qi1 = qi0 + 8;
    const bool warp_active = picks ? ((q_blk_base + wm) < gqa) : ((q_blk_base + wm) < total_q);
    const bool act0 = picks ? (qi0 < gqa) : (qi0 < total_q);
    const bool act1 = picks ? (qi1 < gqa) : (qi1 < total_q);

    const int eff_window = picks ? 0 : window;
    const int eff_ring = picks ? 0 : ring;
    const int * eff_tdep = picks ? nullptr : tree_dep;
    const uint16_t * eff_tanc = picks ? nullptr : tree_anc;
    const int32_t * row_picks = picks ? (picks + size_t(pick_row) * size_t(pick_width)) : nullptr;

    const int base_pos = picks ? (pick_width - 1) : *dpos;
    const int row_min = picks ? 0 : (q_blk_base / gqa);
    const int row_max = picks ? 0 : (min(total_q - 1, q_blk_base + BM - 1) / gqa);
    const int blk_qpos_min = eff_tdep ? base_pos : (base_pos + row_min);
    const int blk_qpos_max = base_pos + row_max;
    const int blk_k_start = (eff_window > 0 && blk_qpos_min + 1 > eff_window) ? (blk_qpos_min + 1 - eff_window) : 0;
    const int blk_k_end = picks ? pick_width : (blk_qpos_max + 1);

    const int t_beg = blk_k_start / BN;
    const int t_end = (blk_k_end + BN - 1) / BN;
    const int rem = t_beg % n_splits;
    const int delta = (split_id >= rem) ? (split_id - rem) : (n_splits - rem + split_id);
    const int t_first = t_beg + delta;

    if (t_first >= t_end) {
        if (t == 0) {
            if (act0) {
                const int r0 = picks ? pick_row : (qi0 / gqa);
                const int h0 = kv_h * gqa + (picks ? qi0 : (qi0 % gqa));
                float * rec0 = part + ((size_t(r0) * size_t(n_head) + size_t(h0)) * size_t(n_splits) + size_t(split_id)) * size_t(kAttnDecodeSplitStride);
                rec0[0] = -FLT_MAX;
                rec0[1] = 0.0f;
            }
            if (act1) {
                const int r1 = picks ? pick_row : (qi1 / gqa);
                const int h1 = kv_h * gqa + (picks ? qi1 : (qi1 % gqa));
                float * rec1 = part + ((size_t(r1) * size_t(n_head) + size_t(h1)) * size_t(n_splits) + size_t(split_id)) * size_t(kAttnDecodeSplitStride);
                rec1[0] = -FLT_MAX;
                rec1[1] = 0.0f;
            }
        }
        return;
    }

    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    uint32_t q_frag[8][4];
    if (warp_active) {
        const int r0 = act0 ? (picks ? pick_row : (qi0 / gqa)) : 0;
        const int h0 = act0 ? (kv_h * gqa + (picks ? qi0 : (qi0 % gqa))) : 0;
        const int r1 = act1 ? (picks ? pick_row : (qi1 / gqa)) : 0;
        const int h1 = act1 ? (kv_h * gqa + (picks ? qi1 : (qi1 % gqa))) : 0;
        const bf16 * q_ptr0 = act0 ? (q + (size_t(r0) * size_t(n_head) + size_t(h0)) * D) : nullptr;
        const bf16 * q_ptr1 = act1 ? (q + (size_t(r1) * size_t(n_head) + size_t(h1)) * D) : nullptr;
#pragma unroll
        for (int kstep = 0; kstep < 8; ++kstep) {
            const int kk = kstep * 16;
            q_frag[kstep][0] = act0 ? __ldg(reinterpret_cast<const uint32_t *>(q_ptr0 + kk + 2 * t)) : 0u;
            q_frag[kstep][1] = act1 ? __ldg(reinterpret_cast<const uint32_t *>(q_ptr1 + kk + 2 * t)) : 0u;
            q_frag[kstep][2] = act0 ? __ldg(reinterpret_cast<const uint32_t *>(q_ptr0 + kk + 8 + 2 * t)) : 0u;
            q_frag[kstep][3] = act1 ? __ldg(reinterpret_cast<const uint32_t *>(q_ptr1 + kk + 8 + 2 * t)) : 0u;
        }
    }

    const int qr0 = (act0 && !picks) ? (qi0 / gqa) : 0;
    const int qr1 = (act1 && !picks) ? (qi1 / gqa) : 0;
    const int slot_qpos0 = act0 ? (base_pos + qr0) : -1;
    const int slot_qpos1 = act1 ? (base_pos + qr1) : -1;
    const int qpos0 = act0 ? (base_pos + (eff_tdep ? eff_tdep[qr0] : qr0)) : -1;
    const int qpos1 = act1 ? (base_pos + (eff_tdep ? eff_tdep[qr1] : qr1)) : -1;
    const uint16_t mask0 = (act0 && eff_tanc) ? eff_tanc[qr0] : 0xffffu;
    const uint16_t mask1 = (act1 && eff_tanc) ? eff_tanc[qr1] : 0xffffu;
    const int kbeg0 = (eff_window > 0 && qpos0 + 1 > eff_window) ? (qpos0 + 1 - eff_window) : 0;
    const int kbeg1 = (eff_window > 0 && qpos1 + 1 > eff_window) ? (qpos1 + 1 - eff_window) : 0;
    const int blk_kbeg_max = (eff_window > 0 && blk_qpos_max + 1 > eff_window) ? (blk_qpos_max + 1 - eff_window) : 0;

    float o_acc[16][4] = {};
    float m0 = -FLT_MAX;
    float m1 = -FLT_MAX;
    float l0 = 0.0f;
    float l1 = 0.0f;

    constexpr int kv_vecs = (BN * D) / 8;

    auto issue_cp_tile = [&](bf16 dst[BN][LDS], const uint4 * src_v, int tile_idx) {
        const int tk0 = tile_idx * BN;
        const int tk_len = min(BN, blk_k_end - tk0);
        if (row_picks) {
            const int last_k = blk_k_end - 1;
#pragma unroll
            for (int step = 0; step < kv_vecs; step += 128) {
                const int idx = step + tid;
                const int j = idx >> 4;
                const int c16 = idx & 15;
                const bool pred = (j < tk_len);
                // Clamp index so pick load is always in-bounds; when !pred, cp.async src_bytes=0 zeroes SMEM without touching global memory.
                const int slot = __ldg(row_picks + min(tk0 + j, last_k));
                const size_t h_idx = size_t(slot) * size_t(n_head_kv) + size_t(kv_h);
                muse_cp_async16_cg(&dst[j][c16 * 8], src_v + h_idx * 16u + size_t(c16), pred);
            }
        } else {
            const int tslot0 = (eff_ring > 0) ? (tk0 % eff_ring) : tk0;
#pragma unroll
            for (int step = 0; step < kv_vecs; step += 128) {
                const int idx = step + tid;
                const int j = idx >> 4;
                const int c16 = idx & 15;
                const bool pred = (j < tk_len);
                int slot = tslot0 + j;
                if (eff_ring > 0 && slot >= eff_ring) {
                    slot -= eff_ring;
                }
                const size_t h_idx = size_t(slot) * size_t(n_head_kv) + size_t(kv_h);
                muse_cp_async16_cg(&dst[j][c16 * 8], pred ? (src_v + h_idx * 16u + size_t(c16)) : src_v, pred);
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    if constexpr (K_BITS == 16 && V_BITS == 16) {
        issue_cp_tile(sk, reinterpret_cast<const uint4 *>(kc), t_first);
    }

    for (int t_tile = t_first; t_tile < t_end; t_tile += n_splits) {
        const int k0 = t_tile * BN;
        const int k_tile = min(BN, blk_k_end - k0);
        if constexpr (K_BITS == 16 && V_BITS == 16) {
            issue_cp_tile(sv, reinterpret_cast<const uint4 *>(vc), t_tile);
            asm volatile("cp.async.wait_group 1;\n");
            __syncthreads();
        } else {
            if (row_picks) {
                for (int idx = tid; idx < kv_vecs; idx += 128) {
                    const int j = idx >> 4;
                    const int c16 = idx & 15;
                    if (j < k_tile) {
                        const int slot = __ldg(row_picks + k0 + j);
                        const size_t h_idx = size_t(slot) * size_t(n_head_kv) + size_t(kv_h);
                        *reinterpret_cast<uint4 *>(&sk[j][c16 * 8]) = muse_load_kv_tile_vec8<K_BITS>(kc, kc_s, h_idx, c16);
                        *reinterpret_cast<uint4 *>(&sv[j][c16 * 8]) = muse_load_kv_tile_vec8<V_BITS>(vc, vc_s, h_idx, c16);
                    } else {
                        *reinterpret_cast<uint4 *>(&sk[j][c16 * 8]) = zero4;
                        *reinterpret_cast<uint4 *>(&sv[j][c16 * 8]) = zero4;
                    }
                }
            } else {
                const int slot0 = (eff_ring > 0) ? (k0 % eff_ring) : k0;
                for (int idx = tid; idx < kv_vecs; idx += 128) {
                    const int j = idx >> 4;
                    const int c16 = idx & 15;
                    if (j < k_tile) {
                        int slot = slot0 + j;
                        if (eff_ring > 0 && slot >= eff_ring) {
                            slot -= eff_ring;
                        }
                        const size_t h_idx = size_t(slot) * size_t(n_head_kv) + size_t(kv_h);
                        *reinterpret_cast<uint4 *>(&sk[j][c16 * 8]) = muse_load_kv_tile_vec8<K_BITS>(kc, kc_s, h_idx, c16);
                        *reinterpret_cast<uint4 *>(&sv[j][c16 * 8]) = muse_load_kv_tile_vec8<V_BITS>(vc, vc_s, h_idx, c16);
                    } else {
                        *reinterpret_cast<uint4 *>(&sk[j][c16 * 8]) = zero4;
                        *reinterpret_cast<uint4 *>(&sv[j][c16 * 8]) = zero4;
                    }
                }
            }
            __syncthreads();
        }

        float s_acc[4][4] = {};
        if (warp_active) {
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int kn_ld = ni * 8 + (lane & 7);
#pragma unroll
                for (int kpair = 0; kpair < 4; ++kpair) {
                    uint32_t bk[4];
                    tqllm_dev::ldsm<4, false>(bk, &sk[kn_ld][kpair * 32 + (lane >> 3) * 8]);
                    const int ks0 = kpair * 2;
                    const int ks1 = ks0 + 1;
                    tqllm_dev::mma_f32_bf16_k16r(
                        s_acc[ni][0], s_acc[ni][1], s_acc[ni][2], s_acc[ni][3],
                        q_frag[ks0][0], q_frag[ks0][1], q_frag[ks0][2], q_frag[ks0][3],
                        bk[0], bk[1]);
                    tqllm_dev::mma_f32_bf16_k16r(
                        s_acc[ni][0], s_acc[ni][1], s_acc[ni][2], s_acc[ni][3],
                        q_frag[ks1][0], q_frag[ks1][1], q_frag[ks1][2], q_frag[ks1][3],
                        bk[2], bk[3]);
                }
            }
        }
        const bool tree_tile = (eff_tanc != nullptr) && (k0 + BN - 1 >= base_pos);
        if constexpr (K_BITS == 16 && V_BITS == 16) {
            if (!tree_tile && t_tile + n_splits < t_end) {
                __syncthreads();
                issue_cp_tile(sk, reinterpret_cast<const uint4 *>(kc), t_tile + n_splits);
            }
        }

        if (tree_tile) {
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int kc0 = k0 + ni * 8 + 2 * t;
                const int kc1 = kc0 + 1;
                float v00 = s_acc[ni][0] * scale;
                float v01 = s_acc[ni][1] * scale;
                float v10 = s_acc[ni][2] * scale;
                float v11 = s_acc[ni][3] * scale;
                auto key_ok = [&](bool act, int kbeg, int slot_qp, uint16_t mask, int kc_i) -> bool {
                    if (!act || kc_i < kbeg || kc_i > slot_qp || kc_i >= k0 + k_tile) return false;
                    if (eff_tanc && kc_i >= base_pos) return ((mask >> (kc_i - base_pos)) & 1u) != 0;
                    return true;
                };
                if (!key_ok(act0, kbeg0, slot_qpos0, mask0, kc0)) v00 = -FLT_MAX;
                if (!key_ok(act0, kbeg0, slot_qpos0, mask0, kc1)) v01 = -FLT_MAX;
                if (!key_ok(act1, kbeg1, slot_qpos1, mask1, kc0)) v10 = -FLT_MAX;
                if (!key_ok(act1, kbeg1, slot_qpos1, mask1, kc1)) v11 = -FLT_MAX;
                s_acc[ni][0] = v00;
                s_acc[ni][1] = v01;
                s_acc[ni][2] = v10;
                s_acc[ni][3] = v11;
            }
            if constexpr (K_BITS == 16 && V_BITS == 16) {
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncthreads();
            float raw00[4], raw01[4], raw10[4], raw11[4];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                raw00[ni] = s_acc[ni][0];
                raw01[ni] = s_acc[ni][1];
                raw10[ni] = s_acc[ni][2];
                raw11[ni] = s_acc[ni][3];
            }
            const int prefix_len = max(0, base_pos - k0);
            const int prefix_keep = min(prefix_len, k_tile);
            for (int r = row_min; r <= row_max; ++r) {
                int8_t phys_of_eff[BN];
#pragma unroll
                for (int j = 0; j < BN; ++j) {
                    phys_of_eff[j] = (j < prefix_keep) ? int8_t(j) : int8_t(-1);
                }
                const uint16_t anc_r = eff_tanc[r];
                for (int c = 0; c < 16 && (prefix_len + c) < k_tile; ++c) {
                    if (((anc_r >> c) & 1u) != 0) {
                        const int j_eff = prefix_len + eff_tdep[c];
                        if (j_eff >= 0 && j_eff < BN) {
                            phys_of_eff[j_eff] = int8_t(prefix_len + c);
                        }
                    }
                }
                for (int idx = tid; idx < kv_vecs; idx += 128) {
                    const int j_eff = idx >> 4;
                    const int c16 = idx & 15;
                    const int phys = int(phys_of_eff[j_eff]);
                    *reinterpret_cast<uint4 *>(&sk[j_eff][c16 * 8]) =
                        (phys >= 0) ? *reinterpret_cast<const uint4 *>(&sv[phys][c16 * 8]) : zero4;
                }
                __syncthreads();

                auto shfl_score = [&](const float raw_a[4], const float raw_b[4], int phys) -> float {
                    const int safe_p = (phys >= 0) ? phys : 0;
                    const int src_lane = (g * 4) + ((safe_p & 7) >> 1);
                    const int src_ni = safe_p >> 3;
                    const int src_odd = safe_p & 1;
                    float got = -FLT_MAX;
#pragma unroll
                    for (int kni = 0; kni < 4; ++kni) {
                        const float fa = __shfl_sync(0xffffffffu, raw_a[kni], src_lane);
                        const float fb = __shfl_sync(0xffffffffu, raw_b[kni], src_lane);
                        if (phys >= 0 && src_ni == kni) {
                            got = src_odd ? fb : fa;
                        }
                    }
                    return got;
                };

                float r_mt0 = -FLT_MAX;
                float r_mt1 = -FLT_MAX;
                float e_acc[4][4];
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int je0 = ni * 8 + 2 * t;
                    const int je1 = je0 + 1;
                    e_acc[ni][0] = shfl_score(raw00, raw01, int(phys_of_eff[je0]));
                    e_acc[ni][1] = shfl_score(raw00, raw01, int(phys_of_eff[je1]));
                    e_acc[ni][2] = shfl_score(raw10, raw11, int(phys_of_eff[je0]));
                    e_acc[ni][3] = shfl_score(raw10, raw11, int(phys_of_eff[je1]));
                    r_mt0 = fmaxf(r_mt0, fmaxf(e_acc[ni][0], e_acc[ni][1]));
                    r_mt1 = fmaxf(r_mt1, fmaxf(e_acc[ni][2], e_acc[ni][3]));
                }
#pragma unroll
                for (int off = 1; off < 4; off <<= 1) {
                    r_mt0 = fmaxf(r_mt0, __shfl_xor_sync(0xffffffffu, r_mt0, off));
                    r_mt1 = fmaxf(r_mt1, __shfl_xor_sync(0xffffffffu, r_mt1, off));
                }
                const bool valid0 = act0 && (qr0 == r) && (r_mt0 > -FLT_MAX * 0.5f);
                const bool valid1 = act1 && (qr1 == r) && (r_mt1 > -FLT_MAX * 0.5f);
                const float mn0 = valid0 ? fmaxf(m0, r_mt0) : m0;
                const float mn1 = valid1 ? fmaxf(m1, r_mt1) : m1;
                const float alpha0 = (valid0 && l0 > 0.0f) ? __expf(m0 - mn0) : 0.0f;
                const float alpha1 = (valid1 && l1 > 0.0f) ? __expf(m1 - mn1) : 0.0f;

                float lt0 = 0.0f;
                float lt1 = 0.0f;
                uint32_t p_frag[2][4];
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int n0 = ks * 2;
                    const int n1 = ks * 2 + 1;
                    const float p00 = (valid0 && e_acc[n0][0] > -FLT_MAX * 0.5f) ? __expf(e_acc[n0][0] - mn0) : 0.0f;
                    const float p01 = (valid0 && e_acc[n0][1] > -FLT_MAX * 0.5f) ? __expf(e_acc[n0][1] - mn0) : 0.0f;
                    const float p10 = (valid1 && e_acc[n0][2] > -FLT_MAX * 0.5f) ? __expf(e_acc[n0][2] - mn1) : 0.0f;
                    const float p11 = (valid1 && e_acc[n0][3] > -FLT_MAX * 0.5f) ? __expf(e_acc[n0][3] - mn1) : 0.0f;
                    const float q00 = (valid0 && e_acc[n1][0] > -FLT_MAX * 0.5f) ? __expf(e_acc[n1][0] - mn0) : 0.0f;
                    const float q01 = (valid0 && e_acc[n1][1] > -FLT_MAX * 0.5f) ? __expf(e_acc[n1][1] - mn0) : 0.0f;
                    const float q10 = (valid1 && e_acc[n1][2] > -FLT_MAX * 0.5f) ? __expf(e_acc[n1][2] - mn1) : 0.0f;
                    const float q11 = (valid1 && e_acc[n1][3] > -FLT_MAX * 0.5f) ? __expf(e_acc[n1][3] - mn1) : 0.0f;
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
                if (valid0) {
                    m0 = mn0;
                    l0 = l0 * alpha0 + lt0;
                }
                if (valid1) {
                    m1 = mn1;
                    l1 = l1 * alpha1 + lt1;
                }
#pragma unroll
                for (int dpair = 0; dpair < 8; ++dpair) {
                    const int di0 = dpair * 2;
                    const int di1 = di0 + 1;
                    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
                    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
#pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        uint32_t bv[4];
                        tqllm_dev::ldsm<4, true>(bv, &sk[ks * 16 + (lane & 15)][dpair * 16 + (lane >> 4) * 8]);
                        tqllm_dev::mma_f32_bf16_k16r(
                            e0, e1, e2, e3,
                            p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
                            bv[0], bv[1]);
                        tqllm_dev::mma_f32_bf16_k16r(
                            f0, f1, f2, f3,
                            p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
                            bv[2], bv[3]);
                    }
                    if (valid0) {
                        o_acc[di0][0] = (o_acc[di0][0] * alpha0 + (e0 + 0.0f)) + 0.0f;
                        o_acc[di0][1] = (o_acc[di0][1] * alpha0 + (e1 + 0.0f)) + 0.0f;
                        o_acc[di1][0] = (o_acc[di1][0] * alpha0 + (f0 + 0.0f)) + 0.0f;
                        o_acc[di1][1] = (o_acc[di1][1] * alpha0 + (f1 + 0.0f)) + 0.0f;
                    }
                    if (valid1) {
                        o_acc[di0][2] = (o_acc[di0][2] * alpha1 + (e2 + 0.0f)) + 0.0f;
                        o_acc[di0][3] = (o_acc[di0][3] * alpha1 + (e3 + 0.0f)) + 0.0f;
                        o_acc[di1][2] = (o_acc[di1][2] * alpha1 + (f2 + 0.0f)) + 0.0f;
                        o_acc[di1][3] = (o_acc[di1][3] * alpha1 + (f3 + 0.0f)) + 0.0f;
                    }
                }
                __syncthreads();
            }
            if constexpr (K_BITS == 16 && V_BITS == 16) {
                if (t_tile + n_splits < t_end) {
                    issue_cp_tile(sk, reinterpret_cast<const uint4 *>(kc), t_tile + n_splits);
                }
            }
            continue;
        }

        bool valid0 = false;
        bool valid1 = false;
        float alpha0 = 0.0f;
        float alpha1 = 0.0f;
        uint32_t p_frag[2][4];
        if (warp_active) {
            const bool full_valid = act0 && act1 && (k0 >= blk_kbeg_max) && (k0 + BN - 1 <= base_pos + row_min) && (k_tile == BN);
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
                    auto key_ok = [&](bool act, int kbeg, int slot_qp, int kc_i) -> bool {
                        return act && kc_i >= kbeg && kc_i <= slot_qp && kc_i < k0 + k_tile;
                    };
                    if (!key_ok(act0, kbeg0, slot_qpos0, kc0)) v00 = -FLT_MAX;
                    if (!key_ok(act0, kbeg0, slot_qpos0, kc1)) v01 = -FLT_MAX;
                    if (!key_ok(act1, kbeg1, slot_qpos1, kc0)) v10 = -FLT_MAX;
                    if (!key_ok(act1, kbeg1, slot_qpos1, kc1)) v11 = -FLT_MAX;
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

            valid0 = act0 && (mt0 > -FLT_MAX * 0.5f);
            valid1 = act1 && (mt1 > -FLT_MAX * 0.5f);
            const float mn0 = valid0 ? fmaxf(m0, mt0) : m0;
            const float mn1 = valid1 ? fmaxf(m1, mt1) : m1;
            alpha0 = (valid0 && l0 > 0.0f) ? __expf(m0 - mn0) : 0.0f;
            alpha1 = (valid1 && l1 > 0.0f) ? __expf(m1 - mn1) : 0.0f;

            float lt0 = 0.0f;
            float lt1 = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int n0 = ks * 2;
                const int n1 = ks * 2 + 1;
                const float p00 = (valid0 && s_acc[n0][0] > -FLT_MAX * 0.5f) ? __expf(s_acc[n0][0] - mn0) : 0.0f;
                const float p01 = (valid0 && s_acc[n0][1] > -FLT_MAX * 0.5f) ? __expf(s_acc[n0][1] - mn0) : 0.0f;
                const float p10 = (valid1 && s_acc[n0][2] > -FLT_MAX * 0.5f) ? __expf(s_acc[n0][2] - mn1) : 0.0f;
                const float p11 = (valid1 && s_acc[n0][3] > -FLT_MAX * 0.5f) ? __expf(s_acc[n0][3] - mn1) : 0.0f;
                const float q00 = (valid0 && s_acc[n1][0] > -FLT_MAX * 0.5f) ? __expf(s_acc[n1][0] - mn0) : 0.0f;
                const float q01 = (valid0 && s_acc[n1][1] > -FLT_MAX * 0.5f) ? __expf(s_acc[n1][1] - mn0) : 0.0f;
                const float q10 = (valid1 && s_acc[n1][2] > -FLT_MAX * 0.5f) ? __expf(s_acc[n1][2] - mn1) : 0.0f;
                const float q11 = (valid1 && s_acc[n1][3] > -FLT_MAX * 0.5f) ? __expf(s_acc[n1][3] - mn1) : 0.0f;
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
            if (valid0) {
                m0 = mn0;
                l0 = l0 * alpha0 + lt0;
            }
            if (valid1) {
                m1 = mn1;
                l1 = l1 * alpha1 + lt1;
            }
        }

        if constexpr (K_BITS == 16 && V_BITS == 16) {
            if (t_tile + n_splits < t_end) {
                asm volatile("cp.async.wait_group 1;\n");
            } else {
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncthreads();
        }

        if (warp_active) {
#pragma unroll
            for (int dpair = 0; dpair < 8; ++dpair) {
                const int di0 = dpair * 2;
                const int di1 = di0 + 1;
                float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
                float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint32_t bv[4];
                    tqllm_dev::ldsm<4, true>(bv, &sv[ks * 16 + (lane & 15)][dpair * 16 + (lane >> 4) * 8]);
                    tqllm_dev::mma_f32_bf16_k16r(
                        e0, e1, e2, e3,
                        p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
                        bv[0], bv[1]);
                    tqllm_dev::mma_f32_bf16_k16r(
                        f0, f1, f2, f3,
                        p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
                        bv[2], bv[3]);
                }
                if (valid0) {
                    o_acc[di0][0] = (o_acc[di0][0] * alpha0 + (e0 + 0.0f)) + 0.0f;
                    o_acc[di0][1] = (o_acc[di0][1] * alpha0 + (e1 + 0.0f)) + 0.0f;
                    o_acc[di1][0] = (o_acc[di1][0] * alpha0 + (f0 + 0.0f)) + 0.0f;
                    o_acc[di1][1] = (o_acc[di1][1] * alpha0 + (f1 + 0.0f)) + 0.0f;
                }
                if (valid1) {
                    o_acc[di0][2] = (o_acc[di0][2] * alpha1 + (e2 + 0.0f)) + 0.0f;
                    o_acc[di0][3] = (o_acc[di0][3] * alpha1 + (e3 + 0.0f)) + 0.0f;
                    o_acc[di1][2] = (o_acc[di1][2] * alpha1 + (f2 + 0.0f)) + 0.0f;
                    o_acc[di1][3] = (o_acc[di1][3] * alpha1 + (f3 + 0.0f)) + 0.0f;
                }
            }
        }
        __syncthreads();
    }

    if (act0) {
        const int r0 = picks ? pick_row : (qi0 / gqa);
        const int h0 = kv_h * gqa + (picks ? qi0 : (qi0 % gqa));
        float * rec0 = part + ((size_t(r0) * size_t(n_head) + size_t(h0)) * size_t(n_splits) + size_t(split_id)) * size_t(kAttnDecodeSplitStride);
        if (t == 0) {
            rec0[0] = m0;
            rec0[1] = l0;
        }
#pragma unroll
        for (int di = 0; di < 16; ++di) {
            *reinterpret_cast<float2 *>(rec0 + 4 + di * 8 + 2 * t) = make_float2(o_acc[di][0], o_acc[di][1]);
        }
    }
    if (act1) {
        const int r1 = picks ? pick_row : (qi1 / gqa);
        const int h1 = kv_h * gqa + (picks ? qi1 : (qi1 % gqa));
        float * rec1 = part + ((size_t(r1) * size_t(n_head) + size_t(h1)) * size_t(n_splits) + size_t(split_id)) * size_t(kAttnDecodeSplitStride);
        if (t == 0) {
            rec1[0] = m1;
            rec1[1] = l1;
        }
#pragma unroll
        for (int di = 0; di < 16; ++di) {
            *reinterpret_cast<float2 *>(rec1 + 4 + di * 8 + 2 * t) = make_float2(o_acc[di][2], o_acc[di][3]);
        }
    }
#else
    (void)q; (void)kc; (void)vc; (void)kc_s; (void)vc_s; (void)part;
    (void)dpos; (void)rows; (void)n_head; (void)n_head_kv; (void)n_splits; (void)scale; (void)window; (void)ring;
    (void)tree_dep; (void)tree_anc; (void)picks; (void)pick_width; (void)row_mask;
#endif
}
