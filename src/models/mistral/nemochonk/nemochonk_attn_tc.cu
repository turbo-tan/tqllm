// Tensor-Core (sm_80+ mma.sync.aligned.m16n8k16) DSA attention and Lightning Indexer prefill kernels for NemoChonk.
// Split from nemochonk_attn.cu so the pure-SIMT kernels compile without PTX/MMA headers and build in parallel.
#include "nemochonk_kernels.cuh"
#include "common.cuh"
#include "device_caps.hpp"

#include <cmath>
#include <cstdint>

namespace tqllm::nemochonk_cuda {
namespace {

#if !TQLLM_SM70_PATH
constexpr float kNegInf = -3.402823466e+38f;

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
    if (n_sel <= 0) {
        float * out0 = out + (size_t(t) * size_t(n_head) + size_t(hg * kHeads + r0)) * 256u + size_t(wn * 64);
        float * out1 = out + (size_t(t) * size_t(n_head) + size_t(hg * kHeads + r1)) * 256u + size_t(wn * 64);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c = nt * 8 + 2 * tl;
            out0[c] = 0.0f;
            out0[c + 1] = 0.0f;
            out1[c] = 0.0f;
            out1[c + 1] = 0.0f;
        }
        return;
    }
    const int * sel_row = use_sparse ? (topk_ids + size_t(t) * size_t(top_k)) : nullptr;

    // Q is loaded into registers once, so its SMEM overlaps the double-buffered K (buf 0) / V (buf 1) stages.
    __shared__ __align__(16) union {
        __nv_bfloat16 q[kHeads][LDS_D];
        __nv_bfloat16 kv[2][BN][LDS_D];
    } s_u;
    __shared__ __align__(16) __nv_bfloat16 s_p[kHeads][LDS_P];   // 1,280 B (16) or 2,560 B (32)
    __shared__ float s_m_tile[kMGroups][16][4];                  // 256 B (16) or 512 B (32)
    __shared__ float s_l_tile[kMGroups][16][4];                  // 256 B (16) or 512 B (32)
    __shared__ uint8_t s_valid[BN];                              // 32 B

    // Load Q[kHeads, 256] once into BF16 SMEM, prescaled by scale, then keep fragments in registers.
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
        *reinterpret_cast<uint4 *>(&s_u.q[h_loc][c8]) = make_uint4(
            *reinterpret_cast<const uint32_t *>(&b0),
            *reinterpret_cast<const uint32_t *>(&b1),
            *reinterpret_cast<const uint32_t *>(&b2),
            *reinterpret_cast<const uint32_t *>(&b3));
    }
    __syncthreads();

    uint32_t q_frag[16][4];
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
        const int kk = ks * 16;
        tqllm_dev::ldsm<4, false>(q_frag[ks], &s_u.q[wm * 16 + (lane & 15)][kk + ((lane & 16) ? 8 : 0)]);
    }
    // Wait until every warp has copied Q into registers before cp.async reuses s_u for K/V.
    __syncthreads();

    float o_acc[8][4] = {};
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    const int k_a = wn * 8 + 2 * tl;
    const int k_b = k_a + 1;
    const int d_warp = wn * 64;

    auto stage_kv = [&](const __nv_bfloat16 * cache, int ti_base, int buf, bool mark_valid) {
#pragma unroll
        for (int it = 0; it < kLoadIters; ++it) {
            const int r = warp + it * kWarps;
            const int idx = ti_base + r;
            const int j = (idx < n_sel) ? (use_sparse ? __ldg(sel_row + idx) : idx) : -1;
            if (mark_valid && lane == 0) s_valid[r] = (j >= 0) ? 1u : 0u;
            const int src_j = (j >= 0) ? j : 0;
            tqllm_dev::cp_async_cg16(&s_u.kv[buf][r][lane * 8],
                                     cache + size_t(src_j) * 256u + size_t(lane * 8),
                                     (j >= 0) ? 16 : 0);
        }
        tqllm_dev::cp_async_commit();
    };

    stage_kv(k_cache, 0, 0, true);
    tqllm_dev::cp_async_wait_all();
    __syncthreads();

    for (int ti = 0; ti < n_sel; ti += BN) {
        // Overlap V[ti] gather in s_u.kv[1] behind Q@K^T and online softmax.
        stage_kv(v_cache, ti, 1, false);

        // Step 1: S[16, 8] = Q[wm*16..+16, 256] @ K[wn*8..+8, 256]^T
        float s_acc[4] = {};
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const int kk = ks * 16;
            uint32_t bk[2];
            tqllm_dev::ldsm<2, false>(bk, &s_u.kv[0][wn * 8 + (lane & 7)][kk + ((lane & 8) ? 8 : 0)]);
            tqllm_dev::mma_bf16(s_acc, q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3], bk[0], bk[1]);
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

        // Step 2: Online softmax weights P -> BF16 s_p and rescale o_acc while V[ti] finishes arriving.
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

        tqllm_dev::cp_async_wait_all();
        __syncthreads();

        // K[ti] and s_valid are dead past the barrier above; prefetch K[ti+BN] behind P@V[ti].
        const bool has_next = (ti + BN < n_sel);
        if (has_next) stage_kv(k_cache, ti + BN, 0, true);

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
                tqllm_dev::ldsm<2, true>(bv, &s_u.kv[1][k0 + (lane & 15)][d_warp + nt * 8]);
                tqllm_dev::mma_bf16(o_acc[nt], ap[0], ap[1], ap[2], ap[3], bv[0], bv[1]);
            }
        }
        if (has_next) {
            tqllm_dev::cp_async_wait_all();
            __syncthreads();
        }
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

// Persistent BF16 Tensor-Core (sm_80+ mma.sync.aligned.m16n8k16, FP32 accumulate) indexer scoring for
// idx_dim == 128, idx_n_head in {4, 8}. Keeps flattened query rows in registers (32 uint32_t/thread) across
// strided 64-key tiles while double-buffering key tiles in SMEM via cp.async.cg.16.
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
    constexpr int BM = kWarps * 16;          // 128 flattened (token, head) rows per block
    constexpr int kPassT = BM / kIdxH;       // 32 tokens (Nano) or 16 tokens (Flash)
    constexpr int BN = 64;                   // 64 keys per tile (8 MMA N-tiles)
    constexpr int LDS_K = 128 + 8;           // 136 bf16 (272 B, bank-conflict-free)

    const int pt0 = int(blockIdx.y) * kPassT;
    const int pnt = min(kPassT, n - pt0);
    if (pnt <= 0 || seq_len <= 0) return;

    const int tid = int(threadIdx.x);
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
    const int p_q_rows = pnt * kIdxH;
    const float w_scale = rsqrtf(float(kIdxH * 128));
    const float w0 = (lt0 < pnt) ? (__ldg(iw + size_t(pt0 + lt0) * size_t(kIdxH) + size_t(h0)) * w_scale) : 0.0f;
    const float w1 = (lt1 < pnt) ? (__ldg(iw + size_t(pt0 + lt1) * size_t(kIdxH) + size_t(h0)) * w_scale) : 0.0f;

    uint32_t q_reg[2][4][4];
    auto load_q_pair = [&](int r, int d) -> uint32_t {
        if (r >= p_q_rows) return 0u;
        const float2 f = __ldg(reinterpret_cast<const float2 *>(
            iq + (size_t(pt0) * size_t(kIdxH) + size_t(r)) * 128u + size_t(d)));
        const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
        return *reinterpret_cast<const uint32_t *>(&b);
    };
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int d = kh * 64 + ks * 16 + 2 * tl;
            q_reg[kh][ks][0] = load_q_pair(r0, d);
            q_reg[kh][ks][1] = load_q_pair(r1, d);
            q_reg[kh][ks][2] = load_q_pair(r0, d + 8);
            q_reg[kh][ks][3] = load_q_pair(r1, d + 8);
        }
    }

    __shared__ __align__(16) __nv_bfloat16 sk[2][BN][LDS_K];   // 34,816 B (<= 48 KiB)

    const int key_tiles = (seq_len + BN - 1) / BN;
    const int max_j = pos + pt0 + pnt - 1;
    const int active_tiles = (max_j < 0) ? 0 : min(key_tiles, max_j / BN + 1);

    auto stage_k = [&](int kt, int buf) {
        const int j0 = kt * BN;
        const int jn = min(BN, seq_len - j0);
        for (int idx = tid; idx < (BN * 128) / 8; idx += 256) {
            const int lj = idx >> 4;
            const int c8 = (idx & 15) << 3;
            const bool valid = (lj < jn);
            const int src_j = valid ? (j0 + lj) : 0;
            tqllm_dev::cp_async_cg16(&sk[buf][lj][c8],
                                     ik_cache + size_t(src_j) * 128u + size_t(c8),
                                     valid ? 16 : 0);
        }
        tqllm_dev::cp_async_commit();
    };

    int kt = int(blockIdx.x);
    if (kt < active_tiles) {
        stage_k(kt, 0);
        for (int step = 0; kt < active_tiles; kt += int(gridDim.x), ++step) {
            const int cur = step & 1;
            const int kt_next = kt + int(gridDim.x);
            tqllm_dev::cp_async_wait_all();
            __syncthreads();
            if (kt_next < active_tiles) stage_k(kt_next, cur ^ 1);

            const int j0 = kt * BN;
            float acc[8][4] = {};
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int kk_k = kh * 64 + ks * 16;
                    const uint32_t a0 = q_reg[kh][ks][0];
                    const uint32_t a1 = q_reg[kh][ks][1];
                    const uint32_t a2 = q_reg[kh][ks][2];
                    const uint32_t a3 = q_reg[kh][ks][3];
#pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&sk[cur][ni * 8 + g][kk_k + 2 * tl]);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t *>(&sk[cur][ni * 8 + g][kk_k + 8 + 2 * tl]);
                        tqllm_dev::mma_bf16(acc[ni], a0, a1, a2, a3, b0, b1);
                    }
                }
            }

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
    }
    for (; kt < key_tiles; kt += int(gridDim.x)) {
        const int j0 = kt * BN;
        const int jn = min(BN, seq_len - j0);
        const int total_out = pnt * jn;
        for (int idx = tid; idx < total_out; idx += 256) {
            const int lt = idx / jn;
            const int lj = idx % jn;
            scores_buf[size_t(pt0 + lt) * size_t(seq_len) + size_t(j0 + lj)] = kNegInf;
        }
    }
#endif
}

template <bool kSparse>
void launch_dsa_mqa_tc(const float * q, const __nv_bfloat16 * k_cache, const __nv_bfloat16 * v_cache,
                       const int * topk_ids, float * out, int n_head, int pos, int n, int top_k, float scale,
                       cudaStream_t s, const int * d_pos) {
    if ((n_head % 32) == 0) {
        dsa_mqa_16x256_tc_k<kSparse, 32><<<dim3(unsigned(n_head / 32), unsigned(n)), 256, 0, s>>>(
            q, k_cache, v_cache, topk_ids, out, n_head, pos, top_k, scale, d_pos);
    } else {
        dsa_mqa_16x256_tc_k<kSparse, 16><<<dim3(unsigned(n_head / 16), unsigned(n)), 128, 0, s>>>(
            q, k_cache, v_cache, topk_ids, out, n_head, pos, top_k, scale, d_pos);
    }
}

}  // namespace

void dsa_mqa_16x256_tc(bool sparse, const float * q, const __nv_bfloat16 * k_cache, const __nv_bfloat16 * v_cache,
                       const int * topk_ids, float * out, int n_head, int pos, int n, int top_k, float scale,
                       cudaStream_t s, const int * d_pos) {
    tqllm::require_mma("dsa_mqa_16x256_tc");
    if (sparse) launch_dsa_mqa_tc<true>(q, k_cache, v_cache, topk_ids, out, n_head, pos, n, top_k, scale, s, d_pos);
    else launch_dsa_mqa_tc<false>(q, k_cache, v_cache, topk_ids, out, n_head, pos, n, top_k, scale, s, d_pos);
}

void dsa_indexer_scores_tc128(const float * iq, const float * iw, const __nv_bfloat16 * ik_cache, float * scores_buf,
                              int idx_n_head, int pos, int n, int seq_len, cudaStream_t s) {
    tqllm::require_mma("dsa_indexer_scores_tc128");
    const int pass_t = (idx_n_head == 4) ? 32 : 16;
    const int key_tiles = (seq_len + 63) / 64;
    const int sm_count = tqllm::device_caps().sm_count;
    const int persistent = (sm_count > 0) ? 2 * sm_count : key_tiles;
    const int grid_x = (key_tiles < persistent) ? key_tiles : persistent;
    const dim3 grid(unsigned(grid_x), unsigned((n + pass_t - 1) / pass_t));
    if (idx_n_head == 4) {
        dsa_indexer_scores_tc128_k<4><<<grid, 256, 0, s>>>(iq, iw, ik_cache, scores_buf, pos, n, seq_len);
    } else {
        dsa_indexer_scores_tc128_k<8><<<grid, 256, 0, s>>>(iq, iw, ik_cache, scores_buf, pos, n, seq_len);
    }
}

}  // namespace tqllm::nemochonk_cuda
