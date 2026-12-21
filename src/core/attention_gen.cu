// Multi-query attention with per-query key ranges and an optional sliding window / ring cache (drafters: DFlash2,
// DSpark), head_dim 128 or 256. Moved from src/models/qwen/qwen35/attention.cu so components (src/spec) can use it.
#include <cfloat>
#include <cstdint>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <stdexcept>

#include "attention_gen.cuh"
#include "attention_gen_kernels.cuh"
#include "common.cuh"
using namespace tqllm_attn_gen;

namespace {

inline bool attn_gen_has_tc_sm80() {
    static int8_t cache[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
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
__device__ __forceinline__ void ag_cp_async16_cg(void * smem_ptr, const void * gmem_ptr, bool pred) {
    const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ uint32_t ag_pack_bf16_2(__nv_bfloat16 lo, __nv_bfloat16 hi) {
    return uint32_t(__bfloat16_as_ushort(lo)) | (uint32_t(__bfloat16_as_ushort(hi)) << 16);
}
#endif

// Tensor-Core non-causal multi-query split-K attention for block-diffusion drafters (DFlash2, HD = 128, sm_80+).
// Writes partials into the standard (128 + 2) float layout consumed by attn_gen_merge_k<128>.
template <int BM = 64, int BN = 32>
__global__ void __launch_bounds__(128, 2) attn_gen_noncausal_tc_split_128_k(
    const __nv_bfloat16 * __restrict__ q,
    const __nv_bfloat16 * __restrict__ kc,
    const __nv_bfloat16 * __restrict__ vc,
    float * __restrict__ part,
    const int * __restrict__ dpos,
    int rows,
    int n_head,
    int n_head_kv,
    int n_splits,
    float scale,
    int window,
    int ring,
    const __nv_bfloat16 * const * __restrict__ kc_ptrs = nullptr,
    const __nv_bfloat16 * const * __restrict__ vc_ptrs = nullptr,
    int q_seq_stride = 0,
    int part_seq_stride = 0,
    int q_blocks_per_seq = 1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int D = 128;
    constexpr int LDS = D + 8;
    constexpr int STRIDE = D + 2;
    __shared__ __align__(16) __nv_bfloat16 sq[BM][LDS];
    __shared__ __align__(16) __nv_bfloat16 sk[BN][LDS];
    __shared__ __align__(16) __nv_bfloat16 sv[BN][LDS];

    const int split_id = int(blockIdx.x);
    const int kv_h = int(blockIdx.y);
    const int gqa = n_head / n_head_kv;
    const int total_q = rows * gqa;
    int q_blk_idx = int(blockIdx.z);
    if (kc_ptrs) {
        const int seq = q_blk_idx / q_blocks_per_seq;
        q_blk_idx %= q_blocks_per_seq;
        q += size_t(seq) * size_t(q_seq_stride);
        kc = kc_ptrs[seq];
        vc = vc_ptrs[seq];
        part += size_t(seq) * size_t(part_seq_stride);
        dpos += seq;
    }
    const int q_blk_base = q_blk_idx * BM;
    if (q_blk_base >= total_q) return;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wm = warp * 16;

    const int qi0 = q_blk_base + wm + g;
    const int qi1 = qi0 + 8;
    const bool act0 = qi0 < total_q;
    const bool act1 = qi1 < total_q;

    const int base_pos = *dpos;
    const int row_min = q_blk_base / gqa;
    const int row_max = min(total_q - 1, q_blk_base + BM - 1) / gqa;
    const int blk_qpos_min = base_pos + row_min;
    const int blk_qpos_max = base_pos + row_max;
    const int blk_k_start = (window > 0 && blk_qpos_min + 1 > window) ? (blk_qpos_min + 1 - window) : 0;
    const int blk_k_end = base_pos + rows;

    const int t_beg = blk_k_start / BN;
    const int t_end = (blk_k_end + BN - 1) / BN;
    const int rem = t_beg % n_splits;
    const int delta = (split_id >= rem) ? (split_id - rem) : (n_splits - rem + split_id);
    const int t_first = t_beg + delta;

    if (t_first >= t_end) {
        if (t == 0) {
            if (act0) {
                const int r0 = qi0 / gqa;
                const int h0 = kv_h * gqa + (qi0 % gqa);
                float * rec0 = part + ((size_t(r0) * size_t(n_head) + size_t(h0)) * size_t(n_splits) + size_t(split_id)) * STRIDE;
                rec0[D] = -CUDART_INF_F;
                rec0[D + 1] = 0.0f;
            }
            if (act1) {
                const int r1 = qi1 / gqa;
                const int h1 = kv_h * gqa + (qi1 % gqa);
                float * rec1 = part + ((size_t(r1) * size_t(n_head) + size_t(h1)) * size_t(n_splits) + size_t(split_id)) * STRIDE;
                rec1[D] = -CUDART_INF_F;
                rec1[D + 1] = 0.0f;
            }
        }
        return;
    }

    constexpr int q_vecs = (BM * D) / 8;
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    for (int idx = tid; idx < q_vecs; idx += 128) {
        const int r = idx >> 4;
        const int c8 = (idx & 15) * 8;
        const int q_idx = q_blk_base + r;
        uint4 v = zero4;
        if (q_idx < total_q) {
            const int row = q_idx / gqa;
            const int h = kv_h * gqa + (q_idx % gqa);
            v = __ldg(reinterpret_cast<const uint4 *>(q + (size_t(row) * size_t(n_head) + size_t(h)) * D + size_t(c8)));
        }
        *reinterpret_cast<uint4 *>(&sq[r][c8]) = v;
    }

    const int qpos0 = act0 ? (base_pos + qi0 / gqa) : -1;
    const int qpos1 = act1 ? (base_pos + qi1 / gqa) : -1;
    const int kbeg0 = (window > 0 && qpos0 + 1 > window) ? (qpos0 + 1 - window) : 0;
    const int kbeg1 = (window > 0 && qpos1 + 1 > window) ? (qpos1 + 1 - window) : 0;
    const int blk_kbeg_max = (window > 0 && blk_qpos_max + 1 > window) ? (blk_qpos_max + 1 - window) : 0;

    float o_acc[16][4] = {};
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F;
    float l0 = 0.0f, l1 = 0.0f;
    constexpr int kv_vecs = (BN * D) / 8;
    const auto * kc_v = reinterpret_cast<const uint4 *>(kc);
    const auto * vc_v = reinterpret_cast<const uint4 *>(vc);

    __syncthreads();

    for (int t_tile = t_first; t_tile < t_end; t_tile += n_splits) {
        const int k0 = t_tile * BN;
        const int k_tile = min(BN, blk_k_end - k0);
        const int slot0 = (ring > 0) ? (k0 % ring) : k0;

        for (int idx = tid; idx < kv_vecs; idx += 128) {
            const int j = idx >> 4;
            const int c16 = idx & 15;
            const bool pred = (j < k_tile);
            int slot = slot0 + j;
            if (ring > 0 && slot >= ring) slot -= ring;
            const size_t h_idx = size_t(slot) * size_t(n_head_kv) + size_t(kv_h);
            ag_cp_async16_cg(&sk[j][c16 * 8], pred ? (kc_v + h_idx * 16u + size_t(c16)) : kc_v, pred);
        }
        asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n");
        __syncthreads();

        for (int idx = tid; idx < kv_vecs; idx += 128) {
            const int j = idx >> 4;
            const int c16 = idx & 15;
            const bool pred = (j < k_tile);
            int slot = slot0 + j;
            if (ring > 0 && slot >= ring) slot -= ring;
            const size_t h_idx = size_t(slot) * size_t(n_head_kv) + size_t(kv_h);
            ag_cp_async16_cg(&sv[j][c16 * 8], pred ? (vc_v + h_idx * 16u + size_t(c16)) : vc_v, pred);
        }
        asm volatile("cp.async.commit_group;\n");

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

        const bool full_valid = act0 && act1 && (k0 >= blk_kbeg_max) && (k0 + BN <= blk_k_end) && (k_tile == BN);
        float mt0 = -FLT_MAX, mt1 = -FLT_MAX;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int kc0 = k0 + ni * 8 + 2 * t;
            const int kc1 = kc0 + 1;
            float v00 = s_acc[ni][0] * scale;
            float v01 = s_acc[ni][1] * scale;
            float v10 = s_acc[ni][2] * scale;
            float v11 = s_acc[ni][3] * scale;
            if (!full_valid) {
                if (!act0 || kc0 < kbeg0 || kc0 >= k0 + k_tile) v00 = -FLT_MAX;
                if (!act0 || kc1 < kbeg0 || kc1 >= k0 + k_tile) v01 = -FLT_MAX;
                if (!act1 || kc0 < kbeg1 || kc0 >= k0 + k_tile) v10 = -FLT_MAX;
                if (!act1 || kc1 < kbeg1 || kc1 >= k0 + k_tile) v11 = -FLT_MAX;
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

        const bool valid0 = act0 && (mt0 > -FLT_MAX * 0.5f);
        const bool valid1 = act1 && (mt1 > -FLT_MAX * 0.5f);
        const float mn0 = valid0 ? fmaxf(m0, mt0) : m0;
        const float mn1 = valid1 ? fmaxf(m1, mt1) : m1;
        const float alpha0 = (valid0 && l0 > 0.0f) ? __expf(m0 - mn0) : 0.0f;
        const float alpha1 = (valid1 && l1 > 0.0f) ? __expf(m1 - mn1) : 0.0f;

        float lt0 = 0.0f, lt1 = 0.0f;
        uint32_t p_frag[2][4];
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
        if (valid0) { m0 = mn0; l0 = l0 * alpha0 + lt0; }
        if (valid1) { m1 = mn1; l1 = l1 * alpha1 + lt1; }

        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

#pragma unroll
        for (int di = 0; di < 16; ++di) {
            const int d = di * 8 + g;
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int kk = ks * 16;
                const uint32_t b0 = ag_pack_bf16_2(sv[kk + 2 * t][d], sv[kk + 2 * t + 1][d]);
                const uint32_t b1 = ag_pack_bf16_2(sv[kk + 8 + 2 * t][d], sv[kk + 8 + 2 * t + 1][d]);
                tqllm_dev::mma_f32_bf16_k16r(t0, t1, t2, t3, p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], b0, b1);
            }
            if (valid0) {
                o_acc[di][0] = o_acc[di][0] * alpha0 + t0;
                o_acc[di][1] = o_acc[di][1] * alpha0 + t1;
            }
            if (valid1) {
                o_acc[di][2] = o_acc[di][2] * alpha1 + t2;
                o_acc[di][3] = o_acc[di][3] * alpha1 + t3;
            }
        }
        __syncthreads();
    }

    if (act0) {
        const int r0 = qi0 / gqa;
        const int h0 = kv_h * gqa + (qi0 % gqa);
        float * rec0 = part + ((size_t(r0) * size_t(n_head) + size_t(h0)) * size_t(n_splits) + size_t(split_id)) * STRIDE;
#pragma unroll
        for (int di = 0; di < 16; ++di) {
            *reinterpret_cast<float2 *>(rec0 + di * 8 + 2 * t) = make_float2(o_acc[di][0], o_acc[di][1]);
        }
        if (t == 0) {
            rec0[D] = (l0 > 0.0f) ? m0 : -CUDART_INF_F;
            rec0[D + 1] = l0;
        }
    }
    if (act1) {
        const int r1 = qi1 / gqa;
        const int h1 = kv_h * gqa + (qi1 % gqa);
        float * rec1 = part + ((size_t(r1) * size_t(n_head) + size_t(h1)) * size_t(n_splits) + size_t(split_id)) * STRIDE;
#pragma unroll
        for (int di = 0; di < 16; ++di) {
            *reinterpret_cast<float2 *>(rec1 + di * 8 + 2 * t) = make_float2(o_acc[di][2], o_acc[di][3]);
        }
        if (t == 0) {
            rec1[D] = (l1 > 0.0f) ? m1 : -CUDART_INF_F;
            rec1[D + 1] = l1;
        }
    }
#else
    (void)q; (void)kc; (void)vc; (void)part; (void)dpos;
    (void)rows; (void)n_head; (void)n_head_kv; (void)n_splits; (void)scale; (void)window; (void)ring;
    (void)kc_ptrs; (void)vc_ptrs; (void)q_seq_stride; (void)part_seq_stride; (void)q_blocks_per_seq;
#endif
}

}  // namespace

namespace tqllm_cuda {

int attention_gen_partial_floats(int heads, int context, int nq) {
    return nq * heads * ((context + gen_chunk<128>() - 1) / gen_chunk<128>()) * (128 + 2);
}

void attention_gen128(const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc, __nv_bfloat16 * y,
                      float * part, const int * dpos, int nq, int max_seq, int h, int kh, float scale, bool causal,
                      int window, cudaStream_t s, int ring) {
    if (h % kh || h / kh > gen_maxg<128>()) throw std::invalid_argument("attention_gen128: <= 16 query heads per KV head");
    constexpr int CH = gen_chunk<128>();
    if (ring && (window <= 0 || ring % CH || ring < window + nq + CH))
        throw std::invalid_argument("attention_gen128: ring needs a window, ring % 64 == 0, ring >= window + nq + 64");
    const int nsplit = ring ? (window + nq + CH - 1) / CH + 1 : (max_seq + CH - 1) / CH;
    if (!causal && nq >= 2 && attn_gen_has_tc_sm80()) {
        const int total_q = nq * (h / kh);
        const int q_blocks = (total_q + 63) / 64;
        const int base_tiles = (kh * q_blocks > 0) ? (kh * q_blocks) : 1;
        int max_tc = 64 / base_tiles;
        if (max_tc < 4) max_tc = 4;
        if (max_tc > 16) max_tc = 16;
        const int nsplit_tc = (nsplit < max_tc) ? nsplit : max_tc;
        attn_gen_noncausal_tc_split_128_k<64, 32><<<dim3(unsigned(nsplit_tc), unsigned(kh), unsigned(q_blocks)), 128, 0, s>>>(
            q, kc, vc, part, dpos, nq, h, kh, nsplit_tc, scale, window, ring);
        attn_gen_merge_k<128><<<dim3(h, nq), 128, 0, s>>>(part, y, nsplit_tc, h);
        return;
    }
    // Causal target decoding and verification must use the same reduction at every batch width.
    const int g = h / kh, q_per = 32 / g;
    if (!causal && q_per > 1) {
        const int nz = (nq + q_per - 1) / q_per;
        attn_gen_mq_k<128><<<dim3(kh, nsplit, nz), 128, 0, s>>>(q, kc, vc, part, dpos, nq, h, kh, scale, nsplit,
                                                                causal ? 1 : 0, window, ring);
    } else
        attn_gen_split_k<128><<<dim3(kh, nsplit, nq), 128, 0, s>>>(q, kc, vc, part, dpos, nq, h, kh, scale, nsplit,
                                                                   causal ? 1 : 0, window, ring);
    attn_gen_merge_k<128><<<dim3(h, nq), 128, 0, s>>>(part, y, nsplit, h);
}

// Multi-query form of attention_gen128 for causal prefill chunks: one CTA serves q_per query rows of a KV head, so each K/V chunk is
// read once per q_per queries instead of once per query. Same partials and merge as attention_gen128; the reduction order differs
// from the per-query kernel, so callers that must match single-token decode bit for bit keep attention_gen128.
void attention_gen128_mq(const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc, __nv_bfloat16 * y,
                         float * part, const int * dpos, int nq, int max_seq, int h, int kh, float scale, cudaStream_t s) {
    if (h % kh || h / kh > GEN_MAXG) throw std::invalid_argument("attention_gen128_mq: <= 8 query heads per KV head");
    constexpr int CH = gen_chunk<128>();
    const int nsplit = (max_seq + CH - 1) / CH, g = h / kh, q_per = 32 / g, nz = (nq + q_per - 1) / q_per;
    attn_gen_mq_k<128><<<dim3(kh, nsplit, nz), 128, 0, s>>>(q, kc, vc, part, dpos, nq, h, kh, scale, nsplit, 1, 0, 0);
    attn_gen_merge_k<128><<<dim3(h, nq), 128, 0, s>>>(part, y, nsplit, h);
}

void attention_gen128_multi(const __nv_bfloat16 * q, const __nv_bfloat16 * const * kc_ptrs,
                            const __nv_bfloat16 * const * vc_ptrs, __nv_bfloat16 * y, float * part,
                            int q_seq_stride, int part_seq_stride, const int * dpos, int nq, int max_seq,
                            int h, int kh, float scale, bool causal, int window, int S,
                            cudaStream_t s, int ring) {
    if (S <= 0) return;
    if (h % kh || h / kh > gen_maxg<128>()) throw std::invalid_argument("attention_gen128_multi: <= 16 query heads per KV head");
    constexpr int CH = gen_chunk<128>();
    if (ring && (window <= 0 || ring % CH || ring < window + nq + CH))
        throw std::invalid_argument("attention_gen128_multi: ring needs a window, ring % 64 == 0, ring >= window + nq + 64");
    const int nsplit = ring ? (window + nq + CH - 1) / CH + 1 : (max_seq + CH - 1) / CH;
    if (!causal && nq >= 2 && attn_gen_has_tc_sm80()) {
        const int total_q = nq * (h / kh);
        const int q_blocks = (total_q + 63) / 64;
        const int base_tiles = (kh * q_blocks > 0) ? (kh * q_blocks) : 1;
        int max_tc = 64 / base_tiles;
        if (max_tc < 4) max_tc = 4;
        if (max_tc > 16) max_tc = 16;
        const int nsplit_tc = (nsplit < max_tc) ? nsplit : max_tc;
        attn_gen_noncausal_tc_split_128_k<64, 32><<<dim3(unsigned(nsplit_tc), unsigned(kh), unsigned(q_blocks * S)), 128, 0, s>>>(
            q, nullptr, nullptr, part, dpos, nq, h, kh, nsplit_tc, scale, window, ring,
            kc_ptrs, vc_ptrs, q_seq_stride, part_seq_stride, q_blocks);
        attn_gen_merge_multi_k<128><<<dim3(h, nq, S), 128, 0, s>>>(part, y, q_seq_stride, part_seq_stride, nsplit_tc, h);
        return;
    }
    const int g = h / kh, q_per = 32 / g;
    if (!causal && q_per > 1) {
        const int nz = (nq + q_per - 1) / q_per;
        attn_gen_mq_multi_k<128><<<dim3(kh, nsplit, nz * S), 128, 0, s>>>(
            q, kc_ptrs, vc_ptrs, part, q_seq_stride, part_seq_stride, dpos, nq, h, kh, scale, nsplit, 0, window, ring, nz);
    } else {
        attn_gen_split_multi_k<128><<<dim3(kh, nsplit, nq * S), 128, 0, s>>>(
            q, kc_ptrs, vc_ptrs, part, q_seq_stride, part_seq_stride, dpos, nq, h, kh, scale, nsplit, causal ? 1 : 0, window, ring);
    }
    attn_gen_merge_multi_k<128><<<dim3(h, nq, S), 128, 0, s>>>(part, y, q_seq_stride, part_seq_stride, nsplit, h);
}

void attention_gen256(const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc, __nv_bfloat16 * y,
                      float * part, const int * dpos, int nq, int max_seq, int h, int kh, float scale, bool causal,
                      cudaStream_t s) {
    if (h % kh || h / kh > gen_maxg<256>()) throw std::invalid_argument("attention_gen256: <= 8 query heads per KV head");
    const int nsplit = (max_seq + gen_chunk<256>() - 1) / gen_chunk<256>();
    attn_gen_split_k<256><<<dim3(kh, nsplit, nq), 128, 0, s>>>(q, kc, vc, part, dpos, nq, h, kh, scale, nsplit,
                                                               causal ? 1 : 0, 0, 0);
    attn_gen_merge_k<256><<<dim3(h, nq), 256, 0, s>>>(part, y, nsplit, h);
}

int attention_gen256_partial_floats(int heads, int context, int nq) {
    return nq * heads * ((context + gen_chunk<256>() - 1) / gen_chunk<256>()) * (256 + 2);
}

void attention_merge256(const float * part, __nv_bfloat16 * y, int nsplit, int heads, int nq, cudaStream_t s) {
    attn_gen_merge_k<256><<<dim3(heads, nq), 256, 0, s>>>(part, y, nsplit, heads);
}

}  // namespace tqllm_cuda
