// Native AMD ROCm/HIP wave32 BF16 WMMA DSA attention and Lightning Indexer prefill kernels for NemoChonk.
// Architecture-neutral across RDNA3 (gfx11xx) and RDNA4 (gfx12xx) via hip_wmma.cuh.
#include "nemochonk_kernels.cuh"
#include "device_caps.hpp"
#include "hip_wmma.cuh"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace tqllm::nemochonk_cuda {
namespace {

constexpr float kNegInf = -3.402823466e+38f;

__device__ __forceinline__ float max_nan(float a, float b) {
    return (isnan(a) || isnan(b)) ? NAN : fmaxf(a, b);
}

// Native wave32 BF16 WMMA NoPE MQA for prefill (n > kDsaMqaMaxSplitTokens, head_dim == 256, n_head % 16 == 0).
// - Processes kHeads in {16, 32} Q heads of one token per CTA over 32-key tiles:
//   * 4 D-warps split head_dim=256 (64 dims/warp), kMGroups in {1, 2} split kHeads (16 heads/group).
//   * Q stays in registers (4 BF16Frags/warp) across all K/V tiles with zero Q LDS staging.
//   * K/V tiles [32][264] and Q@K^T partial sums [kMGroups][4][16][32] share one 16,896 B union ->
//     total LDS 18.1 KiB (kHeads=16) / 19.5 KiB (kHeads=32), enabling high CTA occupancy on RDNA3/4.
//   * Softmax assigns 4 heads per warp with 1 key per lane (32 lanes = 32 keys), exact NaN propagation,
//     and masked -1 slot handling.
//   * P @ V reads V^T directly from row-major s_u.kv via bank-conflict-free load_bf16_frag_col<264>.
template <bool kSparse, int kHeads>
__global__ void __launch_bounds__(kHeads * 8) dsa_mqa_16x256_wmma_k(
        const float * __restrict__ q, const __nv_bfloat16 * __restrict__ k_cache,
        const __nv_bfloat16 * __restrict__ v_cache, const int * __restrict__ topk_ids,
        float * __restrict__ out, int n_head, int pos, int top_k, float scale, const int * __restrict__ d_pos) {
    static_assert(kHeads == 16 || kHeads == 32, "dsa_mqa_16x256_wmma_k supports kHeads in {16, 32}");
    namespace wmma = tqllm_hip::wmma;
    constexpr int kMGroups = kHeads / 16;          // 1 (Nano) or 2 (Flash)
    constexpr int kWarps = kMGroups * 4;           // 4 (128 threads) or 8 (256 threads)
    constexpr int kThreads = kWarps * 32;
    constexpr int BN = 32;                         // 32 keys per tile (2 x 16-key WMMA tiles)
    constexpr int kLoadIters = BN / kWarps;        // 8 (kHeads=16) or 4 (kHeads=32)
    constexpr int LDS_D = 256 + 8;                 // 264 bf16 (528 B: 16B aligned, 0% bank conflicts)
    constexpr int LDS_P = BN + 8;                  // 40 bf16 (80 B: 16B aligned, 0% bank conflicts)
    constexpr int PART_LD = BN;                    // 32 floats (contiguous 32-lane read, 0% bank conflicts)

    const int hg = int(blockIdx.x);
    const int t = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const uint32_t warp = uint32_t(tid) >> 5;
    const uint32_t lane = uint32_t(tid) & 31u;
    const int wm = int(warp >> 2);                 // 0..kMGroups-1
    const int wn = int(warp & 3u);                 // 0..3
    const int d_warp = wn * 64;
    const int r_lane = wmma::out_b_idx(lane);

    const int64_t valid_len = int64_t(d_pos ? *d_pos : pos) + int64_t(t) + 1;
    const bool use_sparse = kSparse && (valid_len > int64_t(top_k));
    const int64_t n_sel = use_sparse ? int64_t(top_k) : valid_len;
    if (n_sel <= 0) {
        float * obase = out + (size_t(t) * size_t(n_head) + size_t(hg * kHeads)) * 256u;
        for (int idx = tid; idx < kHeads * 256; idx += kThreads) obase[idx] = 0.0f;
        return;
    }
    const int * sel_row = use_sparse ? (topk_ids + size_t(t) * size_t(top_k)) : nullptr;

    alignas(16) __shared__ union {
        uint16_t kv[BN][LDS_D];                    // 16,896 B
        float part[kMGroups][4][16][PART_LD];      //  8,192 B (kHeads=16) or 16,384 B (kHeads=32)
    } s_u;
    alignas(16) __shared__ uint16_t s_p[kHeads][LDS_P];  // 1,280 B (16) or 2,560 B (32)
    __shared__ float s_m[kHeads];
    __shared__ float s_l[kHeads];
    __shared__ float s_alpha[kHeads];
    __shared__ int s_j[BN];

    if (tid < kHeads) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }

    // Prescale and load Q[hg*kHeads + wm*16 + r_lane, d_warp..+63] once into 4 BF16 WMMA fragments.
    wmma::BF16Frag q_frag[4];
    const float * q_row = q + (size_t(t) * size_t(n_head) + size_t(hg * kHeads + wm * 16 + r_lane)) * 256u +
                          size_t(d_warp);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        q_frag[ks] = wmma::load_bf16_frag_from_f32<true>(q_row + ks * 16, lane, scale);
    }

    wmma::F32Acc o_acc[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) o_acc[nt] = wmma::zero_f32();

    for (int64_t ti = 0; ti < n_sel; ti += BN) {
        // 1. Cooperatively stage K[ti..ti+31, 0..255] into s_u.kv and record normalized key indices in s_j.
#pragma unroll
        for (int it = 0; it < kLoadIters; ++it) {
            const int r = int(warp) + it * kWarps;
            const int64_t idx = ti + r;
            const int raw_j = (idx < n_sel) ? (use_sparse ? sel_row[idx] : int(idx)) : -1;
            const int j = (raw_j >= 0 && int64_t(raw_j) < valid_len) ? raw_j : -1;
            if (lane == 0u) s_j[r] = j;
            *reinterpret_cast<uint4 *>(&s_u.kv[r][lane * 8u]) = (j >= 0)
                ? reinterpret_cast<const uint4 *>(k_cache + size_t(j) * 256u)[lane]
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        // 2. Partial Q @ K^T across warp's 64 dims: S_part[wm][wn][16 heads][32 keys].
        wmma::F32Acc s_acc[2] = {wmma::zero_f32(), wmma::zero_f32()};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int d0 = d_warp + ks * 16;
            const wmma::BF16Frag fq = q_frag[ks];
            const wmma::BF16Frag fk0 = wmma::load_bf16_frag_row(&s_u.kv[r_lane][d0], lane);
            const wmma::BF16Frag fk1 = wmma::load_bf16_frag_row(&s_u.kv[16 + r_lane][d0], lane);
            s_acc[0] = wmma::mma_bf16(fq, fk0, s_acc[0]);
            s_acc[1] = wmma::mma_bf16(fq, fk1, s_acc[1]);
        }
        // Wait until all warps finish reading s_u.kv before reusing s_u for s_u.part.
        __syncthreads();

#pragma unroll
        for (int i = 0; i < wmma::kAccRegs; ++i) {
            const int h_loc = wmma::out_a_idx(lane, i);
            s_u.part[wm][wn][h_loc][r_lane] = s_acc[0][i];
            s_u.part[wm][wn][h_loc][16 + r_lane] = s_acc[1][i];
        }
        __syncthreads();

        // 3. Online softmax: each warp handles 4 heads; all 32 lanes map 1-to-1 to the 32 keys.
        const bool valid_r = (s_j[lane] >= 0);
#pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            const int h = int(warp) * 4 + hi;
            const int hm = h >> 4;
            const int hl = h & 15;
            const float dot = (s_u.part[hm][0][hl][lane] + s_u.part[hm][1][hl][lane]) +
                              (s_u.part[hm][2][hl][lane] + s_u.part[hm][3][hl][lane]);
            const float sc = valid_r ? dot : -INFINITY;
            float m_tile = sc;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                m_tile = max_nan(m_tile, tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, m_tile, o));
            }
            const float m_old = s_m[h];
            const float l_old = s_l[h];
            const float m_new = max_nan(m_old, m_tile);
            const float alpha = (l_old > 0.0f || isnan(l_old) || isnan(m_new)) ? expf(m_old - m_new) : 0.0f;
            const float p = valid_r ? (isnan(m_new) ? NAN : ((m_new == -INFINITY) ? 0.0f : expf(sc - m_new))) : 0.0f;
            float l_tile = p;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                l_tile += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, l_tile, o);
            }
            s_p[h][lane] = __bfloat16_as_ushort(__float2bfloat16_rn(p));
            if (lane == 0u) {
                s_m[h] = m_new;
                s_l[h] = l_old * alpha + l_tile;
                s_alpha[h] = alpha;
            }
        }
        // Wait until all warps finish reading s_u.part and writing s_p/s_alpha before staging V into s_u.kv.
        __syncthreads();

        // 4. Stage V[ti..ti+31, 0..255] into s_u.kv while rescaling o_acc with s_alpha.
#pragma unroll
        for (int it = 0; it < kLoadIters; ++it) {
            const int r = int(warp) + it * kWarps;
            const int j = s_j[r];
            *reinterpret_cast<uint4 *>(&s_u.kv[r][lane * 8u]) = (j >= 0)
                ? reinterpret_cast<const uint4 *>(v_cache + size_t(j) * 256u)[lane]
                : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int i = 0; i < wmma::kAccRegs; ++i) {
            const float a = s_alpha[wm * 16 + wmma::out_a_idx(lane, i)];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) o_acc[nt][i] *= a;
        }
        __syncthreads();

        // 5. O[wm*16..+15, d_warp..+63] += P[wm*16..+15, 0..31] @ V[0..31, d_warp..+63].
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k0 = ks * 16;
            const wmma::BF16Frag fp = wmma::load_bf16_frag_row(&s_p[wm * 16 + r_lane][k0], lane);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const wmma::BF16Frag fv = wmma::load_bf16_frag_col<LDS_D>(&s_u.kv[k0][d_warp + nt * 16], lane);
                o_acc[nt] = wmma::mma_bf16(fp, fv, o_acc[nt]);
            }
        }
        if (ti + BN < n_sel) __syncthreads();
    }

    // 6. Final normalization and coalesced 64B stores.
#pragma unroll
    for (int i = 0; i < wmma::kAccRegs; ++i) {
        const int h_loc = wm * 16 + wmma::out_a_idx(lane, i);
        const float mh = s_m[h_loc];
        const float lh = s_l[h_loc];
        const float inv = (isnan(mh) || isnan(lh)) ? NAN : ((lh > 0.0f) ? (1.0f / lh) : 0.0f);
        float * oh = out + (size_t(t) * size_t(n_head) + size_t(hg * kHeads + h_loc)) * 256u + size_t(d_warp);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) oh[nt * 16 + r_lane] = o_acc[nt][i] * inv;
    }
}

// Persistent wave32 BF16 WMMA Lightning Indexer scoring for idx_dim == 128, idx_n_head in {4, 8}.
// Keeps 128 flattened (token, head) query rows in registers (8 BF16Frags/warp) across strided 64-key
// LDS tiles (17 KiB LDS, 0% bank conflicts), reducing weighted ReLU heads in registers (gfx12) or
// one half-wave shuffle (gfx11) and emitting coalesced 64B score stores.
template <int kIdxH>
__global__ void __launch_bounds__(256) dsa_indexer_scores_wmma128_k(
        const float * __restrict__ iq, const float * __restrict__ iw,
        const __nv_bfloat16 * __restrict__ ik_cache, float * __restrict__ scores_buf,
        int pos, int n, int seq_len) {
    static_assert(kIdxH == 4 || kIdxH == 8, "dsa_indexer_scores_wmma128_k supports kIdxH in {4, 8}");
    namespace wmma = tqllm_hip::wmma;
    constexpr int kWarps = 8;
    constexpr int BM = kWarps * 16;                // 128 flattened (token, head) rows per CTA
    constexpr int kPassT = BM / kIdxH;             // 32 tokens (Nano) or 16 tokens (Flash)
    constexpr int kToksPerWarp = 16 / kIdxH;       // 4 tokens/warp (Nano) or 2 tokens/warp (Flash)
    constexpr int BN = 64;                         // 64 keys per tile (4 x 16-key WMMA tiles)
    constexpr int LDS_K = 128 + 8;                 // 136 bf16 (272 B: 16B aligned, 0% bank conflicts)

    const int pt0 = int(blockIdx.y) * kPassT;
    const int pnt = min(kPassT, n - pt0);
    if (pnt <= 0 || seq_len <= 0) return;

    const int tid = int(threadIdx.x);
    const uint32_t warp = uint32_t(tid) >> 5;
    const uint32_t lane = uint32_t(tid) & 31u;
    const int wm = int(warp) * 16;
    const int r_lane = wmma::out_b_idx(lane);
    const int p_q_rows = pnt * kIdxH;
    const float w_scale = rsqrtf(float(kIdxH * 128));

    // Preload per-register scaled head weights once.
    float w_reg[wmma::kAccRegs];
#pragma unroll
    for (int i = 0; i < wmma::kAccRegs; ++i) {
        const int r = wm + wmma::out_a_idx(lane, i);
        const int lt = r / kIdxH;
        const int h = r % kIdxH;
        w_reg[i] = (lt < pnt) ? (iw[size_t(pt0 + lt) * size_t(kIdxH) + size_t(h)] * w_scale) : 0.0f;
    }

    // Load flattened query rows [wm..wm+15, 0..127] into 8 BF16 WMMA fragments (persists across all key tiles).
    wmma::BF16Frag q_reg[8];
    const int q_row_idx = wm + r_lane;
    const float * q_row = (q_row_idx < p_q_rows)
        ? (iq + (size_t(pt0) * size_t(kIdxH) + size_t(q_row_idx)) * 128u)
        : nullptr;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        q_reg[ks] = q_row ? wmma::load_bf16_frag_from_f32<false>(q_row + ks * 16, lane) : wmma::zero_bf16();
    }

    alignas(16) __shared__ uint16_t s_k[BN][LDS_K];  // 17,408 B (17 KiB)

    const int key_tiles = 1 + (seq_len - 1) / BN;
    const int64_t max_j = int64_t(pos) + int64_t(pt0) + int64_t(pnt) - 1;
    const int active_tiles = (max_j < 0) ? 0 : int(min<int64_t>(key_tiles, max_j / BN + 1));

    const int half = int(lane >> 4);
    const int tw_lo = half * (kToksPerWarp / 2);

    int kt = int(blockIdx.x);
    for (; kt < active_tiles; kt += int(gridDim.x)) {
        const int64_t j0 = int64_t(kt) * BN;
        // Bound ik_cache loads by both seq_len and causal max_j so padded score strides never read past history.
        const int jn = int(min<int64_t>(min<int64_t>(BN, int64_t(seq_len) - j0), max_j - j0 + 1));
        // Cooperatively stage up to 64 keys x 128 bf16 (1024 uint4s across 256 threads = 4 uint4s/thread).
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 256;
            const int lj = idx >> 4;
            const int c8 = (idx & 15) << 3;
            *reinterpret_cast<uint4 *>(&s_k[lj][c8]) = (lj < jn)
                ? *reinterpret_cast<const uint4 *>(ik_cache + size_t(j0 + lj) * 128u + size_t(c8))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        // Process 64 keys as two 32-key WMMA passes (acc[2]) to keep VGPRs well below 256 with 0 spills on gfx11/gfx12.
#pragma unroll 1
        for (int nb2 = 0; nb2 < 2; ++nb2) {
            const int ni_base = nb2 * 2;
            wmma::F32Acc acc[2] = {wmma::zero_f32(), wmma::zero_f32()};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int k0 = ks * 16;
                const wmma::BF16Frag fq = q_reg[ks];
                const wmma::BF16Frag fk0 = wmma::load_bf16_frag_row(&s_k[(ni_base + 0) * 16 + r_lane][k0], lane);
                const wmma::BF16Frag fk1 = wmma::load_bf16_frag_row(&s_k[(ni_base + 1) * 16 + r_lane][k0], lane);
                acc[0] = wmma::mma_bf16(fq, fk0, acc[0]);
                acc[1] = wmma::mma_bf16(fq, fk1, acc[1]);
            }

#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int64_t j = j0 + int64_t(ni_base + ni) * 16 + r_lane;
                auto relu_fma = [&]<int kCnt>(int i0) -> float {
                    float s = 0.0f;
#pragma unroll
                    for (int k = 0; k < kCnt; ++k) {
                        const float v = acc[ni][i0 + k];
                        if (v > 0.0f) s = fmaf(v, w_reg[i0 + k], s);
                    }
                    return s;
                };
                auto store_tok = [&](int dt, float val) {
                    const int lt = int(warp) * kToksPerWarp + tw_lo + dt;
                    if (j < int64_t(seq_len) && lt < pnt) {
                        const int64_t max_j_t = int64_t(pos) + int64_t(pt0 + lt);
                        scores_buf[size_t(pt0 + lt) * size_t(seq_len) + size_t(j)] =
                            (j <= max_j_t) ? val : kNegInf;
                    }
                };
                if constexpr (wmma::kOutAContiguousHalf) {
                    if constexpr (kIdxH == 4) {
                        store_tok(0, relu_fma.template operator()<4>(0));
                        store_tok(1, relu_fma.template operator()<4>(4));
                    } else {
                        store_tok(0, relu_fma.template operator()<8>(0));
                    }
                } else {
                    auto red16 = [](float x) -> float {
                        return x + tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, x, 16);
                    };
                    if constexpr (kIdxH == 4) {
                        const float s0 = red16(relu_fma.template operator()<2>(0));
                        const float s1 = red16(relu_fma.template operator()<2>(2));
                        const float s2 = red16(relu_fma.template operator()<2>(4));
                        const float s3 = red16(relu_fma.template operator()<2>(6));
                        store_tok(0, half ? s2 : s0);
                        store_tok(1, half ? s3 : s1);
                    } else {
                        const float s0 = red16(relu_fma.template operator()<4>(0));
                        const float s1 = red16(relu_fma.template operator()<4>(4));
                        store_tok(0, half ? s1 : s0);
                    }
                }
            }
        }
        if (kt + int(gridDim.x) < active_tiles) __syncthreads();
    }

    for (; kt < key_tiles; kt += int(gridDim.x)) {
        const int64_t j0 = int64_t(kt) * BN;
        const int jn = int(min<int64_t>(BN, int64_t(seq_len) - j0));
        const int total_out = pnt * jn;
        for (int idx = tid; idx < total_out; idx += 256) {
            const int lt = idx / jn;
            const int lj = idx % jn;
            scores_buf[size_t(pt0 + lt) * size_t(seq_len) + size_t(j0 + lj)] = kNegInf;
        }
    }
}

template <bool kSparse>
void launch_dsa_mqa_wmma(const float * q, const __nv_bfloat16 * k_cache, const __nv_bfloat16 * v_cache,
                         const int * topk_ids, float * out, int n_head, int pos, int n, int top_k, float scale,
                         cudaStream_t s, const int * d_pos) {
    if ((n_head % 32) == 0) {
        dsa_mqa_16x256_wmma_k<kSparse, 32><<<dim3(unsigned(n_head / 32), unsigned(n)), 256, 0, s>>>(
            q, k_cache, v_cache, topk_ids, out, n_head, pos, top_k, scale, d_pos);
    } else {
        dsa_mqa_16x256_wmma_k<kSparse, 16><<<dim3(unsigned(n_head / 16), unsigned(n)), 128, 0, s>>>(
            q, k_cache, v_cache, topk_ids, out, n_head, pos, top_k, scale, d_pos);
    }
}

}  // namespace

void dsa_mqa_16x256_tc(bool sparse, const float * q, const __nv_bfloat16 * k_cache, const __nv_bfloat16 * v_cache,
                       const int * topk_ids, float * out, int n_head, int pos, int n, int top_k, float scale,
                       cudaStream_t s, const int * d_pos) {
    tqllm::require_bf16("dsa_mqa_16x256_tc");
    if (n <= 0 || n_head <= 0) return;
    if (!q || !k_cache || !v_cache || !out || (n_head % 16) != 0 || (sparse && top_k < 0))
        throw std::invalid_argument("dsa_mqa_16x256_tc: invalid arguments");
    if (sparse && top_k > 0 && !topk_ids && (d_pos != nullptr || int64_t(pos) + int64_t(n) > int64_t(top_k)))
        throw std::invalid_argument("dsa_mqa_16x256_tc: sparse mode requires topk_ids");
    if ((reinterpret_cast<uintptr_t>(q) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(k_cache) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(v_cache) & 15u) != 0u) {
        throw std::invalid_argument("dsa_mqa_16x256_tc: q, k_cache, and v_cache must be 16-byte aligned");
    }
    if (n > 65535)
        throw std::invalid_argument("dsa_mqa_16x256_tc: token count exceeds grid.y limit");
    if (uint64_t(n_head) * 8u > uint64_t(std::numeric_limits<uint32_t>::max()))
        throw std::invalid_argument("dsa_mqa_16x256_tc: launch grid overflows uint32");
    if (sparse) launch_dsa_mqa_wmma<true>(q, k_cache, v_cache, topk_ids, out, n_head, pos, n, top_k, scale, s, d_pos);
    else launch_dsa_mqa_wmma<false>(q, k_cache, v_cache, topk_ids, out, n_head, pos, n, top_k, scale, s, d_pos);
    tqllm_hip::check_launch("dsa_mqa_16x256_tc");
}

void dsa_indexer_scores_tc128(const float * iq, const float * iw, const __nv_bfloat16 * ik_cache, float * scores_buf,
                              int idx_n_head, int pos, int n, int seq_len, cudaStream_t s) {
    tqllm::require_bf16("dsa_indexer_scores_tc128");
    if (n <= 0 || seq_len <= 0) return;
    if (!iq || !iw || !ik_cache || !scores_buf || (idx_n_head != 4 && idx_n_head != 8))
        throw std::invalid_argument("dsa_indexer_scores_tc128: invalid arguments");
    if ((reinterpret_cast<uintptr_t>(iq) & 15u) != 0u || (reinterpret_cast<uintptr_t>(ik_cache) & 15u) != 0u)
        throw std::invalid_argument("dsa_indexer_scores_tc128: iq and ik_cache must be 16-byte aligned");
    const int pass_t = (idx_n_head == 4) ? 32 : 16;
    const int64_t gy = (int64_t(n) + pass_t - 1) / pass_t;
    if (gy > 65535)
        throw std::invalid_argument("dsa_indexer_scores_tc128: token count exceeds grid.y limit");
    const int key_tiles = int((int64_t(seq_len) + 63) / 64);
    const int sm_count = tqllm::device_caps().sm_count;
    const int persistent = (sm_count > 0) ? 4 * sm_count : key_tiles;
    const int grid_x = (key_tiles < persistent) ? key_tiles : persistent;
    if (grid_x <= 0 || uint64_t(grid_x) * 256u > uint64_t(std::numeric_limits<uint32_t>::max()))
        throw std::invalid_argument("dsa_indexer_scores_tc128: launch grid overflows uint32");
    const dim3 grid{unsigned(grid_x), unsigned(gy)};
    if (idx_n_head == 4) {
        dsa_indexer_scores_wmma128_k<4><<<grid, 256, 0, s>>>(iq, iw, ik_cache, scores_buf, pos, n, seq_len);
    } else {
        dsa_indexer_scores_wmma128_k<8><<<grid, 256, 0, s>>>(iq, iw, ik_cache, scores_buf, pos, n, seq_len);
    }
    tqllm_hip::check_launch("dsa_indexer_scores_tc128");
}

}  // namespace tqllm::nemochonk_cuda
