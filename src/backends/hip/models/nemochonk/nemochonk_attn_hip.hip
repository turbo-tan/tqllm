// Native AMD ROCm/HIP wave32 BF16 WMMA DSA attention and Lightning Indexer prefill kernels for NemoChonk.
// Architecture-neutral across RDNA3 (gfx11xx) and RDNA4 (gfx12xx) via hip_wmma.cuh.
#include "nemochonk_kernels.cuh"
#include "device_caps.hpp"
#include "hip_wmma.cuh"

#include <algorithm>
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

__device__ __forceinline__ int read_uniform_lane(int val, int src_lane) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_readlane(val, src_lane);
#else
    return tqllm_hip::shfl(tqllm_hip::kWave32Mask, val, src_lane);
#endif
}

template <typename T>
__device__ __forceinline__ uint4 load_u4_aligned16(const T * __restrict__ ptr) {
    uint4 v;
    __builtin_memcpy(&v, __builtin_assume_aligned(ptr, 16), sizeof(v));
    return v;
}

template <typename T>
__device__ __forceinline__ void store_u4_aligned16(T * ptr, uint4 v) {
    __builtin_memcpy(ptr, &v, sizeof(v));
}

// Native wave32 BF16 WMMA NoPE MQA for prefill (n > kDsaMqaMaxSplitTokens, head_dim == 256, n_head % 16 == 0).
// - Always runs 8 warps (256 threads) per CTA over 32-key tiles:
//   * kHeads=16 (used when n_head % 32 != 0 or n <= 2*sm_count): 2 K-halves (16 keys each) x 4 D-warps
//     (64 dims each). Keeps kv[32][264] and part[1][4][16][32] disjoint at 26.0 KiB LDS (2 CTAs/CU) so
//     V[ti] overlaps Q@K^T and K[ti+32] overlaps P@V; all 32 key indices load in one coalesced wave load
//     (zero s_j LDS traffic) and the two K-halves merge once at epilogue.
//   * kHeads=32 (used when n_head % 32 == 0 and n > 2*sm_count): 2 M-groups (16 heads each) x 4 D-warps
//     (64 dims each). Unions kv[32][264] and part[2][4][16][32] at 19.5 KiB LDS and <= 128 VGPR (3 CTAs/CU
//     on gfx12) while halving KV cache bandwidth; separated index loading + 4 parallel branchless
//     global_load_b128s eliminate serialized per-row VMEM waits.
template <bool kSparse, int kHeads>
__global__ void __launch_bounds__(256) dsa_mqa_16x256_wmma_k(
        const float * __restrict__ q, const __nv_bfloat16 * __restrict__ k_cache,
        const __nv_bfloat16 * __restrict__ v_cache, const int * __restrict__ topk_ids,
        float * __restrict__ out, int n_head, int pos, int top_k, float scale, const int * __restrict__ d_pos) {
    static_assert(kHeads == 16 || kHeads == 32, "dsa_mqa_16x256_wmma_k supports kHeads in {16, 32}");
    namespace wmma = tqllm_hip::wmma;
    constexpr int kWarps = 8;
    constexpr int kThreads = kWarps * 32;
    constexpr int kMGroups = kHeads / 16;          // 1 (kHeads=16) or 2 (kHeads=32)
    constexpr int kKHalves = (kHeads == 16) ? 2 : 1;
    constexpr int kHeadsPerWarp = kHeads / kWarps; // 2 (kHeads=16) or 4 (kHeads=32)
    constexpr int BN = 32;                         // 32 keys per tile (2 x 16-key WMMA tiles)
    constexpr int kLoadIters = BN / kWarps;        // 4 uint4s/thread for both kHeads=16 and kHeads=32
    constexpr int LDS_D = 256 + 8;                 // 264 bf16 (528 B: 16B aligned, 0% bank conflicts)
    constexpr int LDS_P = BN + 8;                  // 40 bf16 (80 B: 16B aligned, 0% bank conflicts)
    constexpr int PART_LD = BN;                    // 32 floats (contiguous 32-lane read, 0% bank conflicts)

    const int hg = int(blockIdx.x);
    const int t = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const uint32_t warp = uint32_t(tid) >> 5;
    const uint32_t lane = uint32_t(tid) & 31u;
    const int wm = (kMGroups == 2) ? int(warp >> 2) : 0;
    const int wk = (kKHalves == 2) ? int(warp >> 2) : 0;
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

    struct SeparateSmem {
        alignas(16) union {
            uint16_t kv[BN][LDS_D];
            float o_merge[4][16][64];
        };
        alignas(16) float part[1][4][16][PART_LD];
    };
    union UnionSmem {
        alignas(16) uint16_t kv[BN][LDS_D];
        alignas(16) float part[kMGroups][4][16][PART_LD];
    };
    using MainSmem = typename std::conditional<(kHeads == 16), SeparateSmem, UnionSmem>::type;
    alignas(16) __shared__ MainSmem s_u;
    alignas(16) __shared__ uint16_t s_p[kHeads][LDS_P];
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

    // kHeads=16 coalesced 32-key wave load (zero s_j LDS traffic).
    auto load_tile_j = [&](int64_t ti_base) -> int {
        const int64_t idx = ti_base + int64_t(lane);
        int j = -1;
        if (idx < n_sel) {
            const int raw_j = use_sparse ? sel_row[idx] : int(idx);
            if (raw_j >= 0 && int64_t(raw_j) < valid_len) j = raw_j;
        }
        return j;
    };
    auto extract_j_rows = [&](int j_lane_in, int (&jr_out)[kLoadIters]) {
#pragma unroll
        for (int it = 0; it < kLoadIters; ++it) {
            jr_out[it] = read_uniform_lane(j_lane_in, int(warp) + it * kWarps);
        }
    };
    // kHeads=32 wave-uniform index load staged into s_j so live VGPRs stay <= 128 on gfx12 (3 CTAs/CU).
    auto load_j_rows_uniform = [&](int64_t ti_base, int (&jr_out)[kLoadIters]) {
#pragma unroll
        for (int it = 0; it < kLoadIters; ++it) {
            const int r = int(warp) + it * kWarps;
            const int64_t idx = ti_base + r;
            const int raw_j = (idx < n_sel) ? (use_sparse ? sel_row[idx] : int(idx)) : -1;
            jr_out[it] = (raw_j >= 0 && int64_t(raw_j) < valid_len) ? raw_j : -1;
        }
        if (lane == 0u) {
#pragma unroll
            for (int it = 0; it < kLoadIters; ++it) s_j[int(warp) + it * kWarps] = jr_out[it];
        }
    };
    // n_sel > 0 guarantees valid_len >= 1, so row 0 is always in-bounds for branchless masked loads.
    auto load_kv_regs = [&](const __nv_bfloat16 * cache, const int (&jr_in)[kLoadIters], uint4 (&reg)[kLoadIters]) {
#pragma unroll
        for (int it = 0; it < kLoadIters; ++it) {
            const int safe_j = (jr_in[it] >= 0) ? jr_in[it] : 0;
            reg[it] = load_u4_aligned16(cache + size_t(safe_j) * 256u + size_t(lane) * 8u);
        }
    };
    auto store_kv_lds = [&](const int (&jr_in)[kLoadIters], const uint4 (&reg)[kLoadIters]) {
#pragma unroll
        for (int it = 0; it < kLoadIters; ++it) {
            const int r = int(warp) + it * kWarps;
            store_u4_aligned16(&s_u.kv[r][lane * 8u], (jr_in[it] >= 0) ? reg[it] : make_uint4(0u, 0u, 0u, 0u));
        }
    };

    // Prologue: stage K[0..31] for kHeads=16 (pipelined K_next) before entering the tile loop.
    int j_lane = 0;
    int jr[kLoadIters];
    if constexpr (kHeads == 16) {
        j_lane = load_tile_j(0);
        extract_j_rows(j_lane, jr);
        uint4 k0_reg[kLoadIters];
        load_kv_regs(k_cache, jr, k0_reg);
        store_kv_lds(jr, k0_reg);
        __syncthreads();
    }

    for (int64_t ti = 0; ti < n_sel; ti += BN) {
        uint4 v_reg[kLoadIters];
        if constexpr (kHeads == 16) {
            // kHeads=16 has half the Q@K^T VGPR footprint, so overlap V[ti] loads directly behind Q@K^T.
            load_kv_regs(v_cache, jr, v_reg);
        } else {
            int jr_k[kLoadIters];
            load_j_rows_uniform(ti, jr_k);
            uint4 k_reg[kLoadIters];
            load_kv_regs(k_cache, jr_k, k_reg);
            store_kv_lds(jr_k, k_reg);
            __syncthreads();
        }

        // 1. Partial Q @ K^T across warp's 64 dims -> s_u.part.
        if constexpr (kKHalves == 2) {
            wmma::F32Acc s_acc = wmma::zero_f32();
            const int k_row = wk * 16 + r_lane;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int d0 = d_warp + ks * 16;
                const wmma::BF16Frag fk = wmma::load_bf16_frag_row(&s_u.kv[k_row][d0], lane);
                s_acc = wmma::mma_bf16(q_frag[ks], fk, s_acc);
            }
#pragma unroll
            for (int i = 0; i < wmma::kAccRegs; ++i) {
                s_u.part[0][wn][wmma::out_a_idx(lane, i)][k_row] = s_acc[i];
            }
            // Barrier 1: s_u.part ready AND all warps finished reading K from s_u.kv.
            __syncthreads();
            // Stage V[ti] into s_u.kv concurrently with softmax (disjoint from s_u.part).
            store_kv_lds(jr, v_reg);
        } else {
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
            // Wait until all warps finish reading s_u.kv before writing unioned s_u.part.
            __syncthreads();
#pragma unroll
            for (int i = 0; i < wmma::kAccRegs; ++i) {
                const int h_loc = wmma::out_a_idx(lane, i);
                s_u.part[wm][wn][h_loc][r_lane] = s_acc[0][i];
                s_u.part[wm][wn][h_loc][16 + r_lane] = s_acc[1][i];
            }
            __syncthreads();
        }

        // 2. Online softmax: each warp handles kHeadsPerWarp (2 for kHeads=16, 4 for kHeads=32); 32 lanes = 32 keys.
        const bool valid_r = ((kHeads == 16) ? j_lane : s_j[lane]) >= 0;
#pragma unroll
        for (int hi = 0; hi < kHeadsPerWarp; ++hi) {
            const int h = int(warp) * kHeadsPerWarp + hi;
            const int hm = (kMGroups == 2) ? (h >> 4) : 0;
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
        // Barrier: for kHeads=16, s_u.kv (V) and s_p/s_alpha are ready; for kHeads=32, s_u.part is dead & s_p/s_alpha ready.
        __syncthreads();

        int jr_v[kLoadIters];
        if constexpr (kHeads == 32) {
#pragma unroll
            for (int it = 0; it < kLoadIters; ++it) jr_v[it] = s_j[int(warp) + it * kWarps];
            load_kv_regs(v_cache, jr_v, v_reg);
        }
#pragma unroll
        for (int i = 0; i < wmma::kAccRegs; ++i) {
            const float a = s_alpha[wm * 16 + wmma::out_a_idx(lane, i)];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) o_acc[nt][i] *= a;
        }
        if constexpr (kHeads == 32) {
            store_kv_lds(jr_v, v_reg);
            __syncthreads();
        }

        // 3. For kHeads=16, prefetch K[ti+32] right behind P@V; kHeads=32 stages K at top of next tile.
        const bool has_next = (ti + BN < n_sel);
        int j_next = -1;
        int jr_next[kLoadIters];
        uint4 k_reg[kLoadIters];
        if constexpr (kHeads == 16) {
            if (has_next) {
                j_next = load_tile_j(ti + BN);
                extract_j_rows(j_next, jr_next);
                load_kv_regs(k_cache, jr_next, k_reg);
            }
        }

        // 4. O[wm*16..+15, d_warp..+63] += P @ V from s_p and s_u.kv.
        constexpr int kPvSteps = 2 / kKHalves;
#pragma unroll
        for (int ks = 0; ks < kPvSteps; ++ks) {
            const int k0 = (wk + ks) * 16;
            const wmma::BF16Frag fp = wmma::load_bf16_frag_row(&s_p[wm * 16 + r_lane][k0], lane);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const wmma::BF16Frag fv = wmma::load_bf16_frag_col<LDS_D>(&s_u.kv[k0][d_warp + nt * 16], lane);
                o_acc[nt] = wmma::mma_bf16(fp, fv, o_acc[nt]);
            }
        }

        if (has_next) {
            if constexpr (kHeads == 16) {
                // Wait until all warps finish reading V from s_u.kv before staging K[ti+32].
                __syncthreads();
                store_kv_lds(jr_next, k_reg);
                j_lane = j_next;
#pragma unroll
                for (int it = 0; it < kLoadIters; ++it) jr[it] = jr_next[it];
            }
            __syncthreads();
        }
    }

    // 5. Final normalization (merging the 2 K-halves once for kHeads=16) and coalesced 64B stores.
    if constexpr (kKHalves == 2) {
        __syncthreads();
        if (wk == 1) {
#pragma unroll
            for (int i = 0; i < wmma::kAccRegs; ++i) {
                const int h_loc = wmma::out_a_idx(lane, i);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) s_u.o_merge[wn][h_loc][nt * 16 + r_lane] = o_acc[nt][i];
            }
        }
        __syncthreads();
        if (wk != 0) return;
    }
#pragma unroll
    for (int i = 0; i < wmma::kAccRegs; ++i) {
        const int h_loc = wm * 16 + wmma::out_a_idx(lane, i);
        const float mh = s_m[h_loc];
        const float lh = s_l[h_loc];
        const float inv = (isnan(mh) || isnan(lh)) ? NAN : ((lh > 0.0f) ? (1.0f / lh) : 0.0f);
        float * oh = out + (size_t(t) * size_t(n_head) + size_t(hg * kHeads + h_loc)) * 256u + size_t(d_warp);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col = nt * 16 + r_lane;
            float acc = o_acc[nt][i];
            if constexpr (kKHalves == 2) acc += s_u.o_merge[wn][h_loc][col];
            oh[col] = acc * inv;
        }
    }
}

// Persistent wave32 BF16 WMMA Lightning Indexer scoring for idx_dim == 128, idx_n_head in {4, 8}.
// Keeps 128 flattened (token, head) query rows in registers (8 BF16Frags/warp) across strided 64-key
// LDS tiles (17 KiB LDS, 0% bank conflicts), software-pipelining the next tile's 4 branchless
// global_load_b128s behind the current tile's 32 WMMAs (16 per pass) and emitting coalesced 64B score stores.
template <int kIdxH>
__global__ void __launch_bounds__(256) dsa_indexer_scores_wmma128_k(
        const float * __restrict__ iq, const float * __restrict__ iw,
        const __nv_bfloat16 * __restrict__ ik_cache, float * __restrict__ scores_buf,
        int pos, int n, int seq_len) {
    static_assert(kIdxH == 4 || kIdxH == 8, "dsa_indexer_scores_wmma128_k supports kIdxH in {4, 8}");
    namespace wmma = tqllm_hip::wmma;
    constexpr int kWarps = 8;
    constexpr int BM = kWarps * 16;                // 128 flattened (token, head) rows per CTA
    constexpr int kPassT = BM / kIdxH;             // 32 tokens (idx_h=4) or 16 tokens (idx_h=8)
    constexpr int kToksPerWarp = 16 / kIdxH;       // 4 tokens/warp (idx_h=4) or 2 tokens/warp (idx_h=8)
    constexpr uint32_t BN = 64u;                   // 64 keys per tile (4 x 16-key WMMA tiles)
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

    // Preload per-register scaled head weights without per-element branching stalls.
    float w_reg[wmma::kAccRegs];
    const float * iw_base = iw + size_t(pt0) * size_t(kIdxH);
#pragma unroll
    for (int i = 0; i < wmma::kAccRegs; ++i) {
        const int r = wm + wmma::out_a_idx(lane, i);
        const int safe_r = (r < p_q_rows) ? r : 0;
        const float wv = iw_base[safe_r];
        w_reg[i] = (r < p_q_rows) ? (wv * w_scale) : 0.0f;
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

    const uint32_t key_tiles = 1u + uint32_t(seq_len - 1) / BN;
    const int64_t max_j = int64_t(pos) + int64_t(pt0) + int64_t(pnt) - 1;
    const uint32_t active_keys = (max_j < 0) ? 0u : uint32_t(min<int64_t>(seq_len, max_j + 1));
    const uint32_t active_tiles = (active_keys == 0u) ? 0u : (1u + (active_keys - 1u) / BN);

    const int half = int(lane >> 4);
    const int tw_lo = half * (kToksPerWarp / 2);
    const uint32_t stride_tiles = uint32_t(gridDim.x);

    // Precompute per-thread (lj, c8) coordinates for the 4 uint4 loads covering 64 keys x 128 bf16.
    const uint32_t lj0 = uint32_t(tid) >> 4;
    const uint32_t c8 = (uint32_t(tid) & 15u) << 3;

    // active_keys > 0 whenever kt < active_tiles, so row 0 is always in-bounds for branchless masked loads.
    auto load_k_regs = [&](uint32_t tile, uint4 (&buf)[4]) {
        const uint32_t j0 = tile * BN;
        const uint32_t jn = min(BN, active_keys - j0);
        if (jn == BN) {
#pragma unroll
            for (uint32_t it = 0; it < 4u; ++it) {
                const uint32_t lj = lj0 + it * 16u;
                buf[it] = load_u4_aligned16(ik_cache + size_t(j0 + lj) * 128u + size_t(c8));
            }
        } else {
#pragma unroll
            for (uint32_t it = 0; it < 4u; ++it) {
                const uint32_t lj = lj0 + it * 16u;
                const uint32_t row = (lj < jn) ? (j0 + lj) : 0u;
                buf[it] = load_u4_aligned16(ik_cache + size_t(row) * 128u + size_t(c8));
            }
        }
    };
    auto store_k_lds = [&](uint32_t tile, const uint4 (&buf)[4]) {
        const uint32_t j0 = tile * BN;
        const uint32_t jn = min(BN, active_keys - j0);
#pragma unroll
        for (uint32_t it = 0; it < 4u; ++it) {
            const uint32_t lj = lj0 + it * 16u;
            store_u4_aligned16(&s_k[lj][c8], (lj < jn) ? buf[it] : make_uint4(0u, 0u, 0u, 0u));
        }
    };

    uint32_t kt = uint32_t(blockIdx.x);
    if (kt < active_tiles) {
        uint4 k0_buf[4];
        load_k_regs(kt, k0_buf);
        store_k_lds(kt, k0_buf);
        __syncthreads();
    }

    for (; kt < active_tiles; kt += stride_tiles) {
        const uint32_t kt_next = kt + stride_tiles;
        const bool has_next = (kt_next < active_tiles);
        uint4 k_next[4];
        if (has_next) {
            load_k_regs(kt_next, k_next);
        }

        const int64_t j0 = int64_t(kt) * int64_t(BN);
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
        if (has_next) {
            __syncthreads();
            store_k_lds(kt_next, k_next);
            __syncthreads();
        }
    }

    for (int64_t kt_tail = int64_t(kt); kt_tail < int64_t(key_tiles); kt_tail += int64_t(stride_tiles)) {
        const int64_t j0 = kt_tail * int64_t(BN);
        const int jn = int(min<int64_t>(int64_t(BN), int64_t(seq_len) - j0));
        const int total_out = pnt * jn;
        for (int idx = tid; idx < total_out; idx += 256) {
            const int lt = idx / jn;
            const int lj = idx % jn;
            scores_buf[size_t(pt0 + lt) * size_t(seq_len) + size_t(j0 + lj)] = kNegInf;
        }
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
    // For small token counts (n <= 2*sm_count), prefer kHeads=16 to double grid CTAs and use pipelined K/V
    // with 2 K-halves; for larger batches, kHeads=32 halves KV cache bandwidth by sharing K/V across 32 Q heads.
    const int sm_count = tqllm::device_caps().sm_count;
    const bool use_32 = ((n_head % 32) == 0) && (sm_count <= 0 || n > 2 * sm_count);
    const uint64_t gx = uint64_t(use_32 ? (n_head / 32) : (n_head / 16));
    if (gx * 256u > uint64_t(std::numeric_limits<uint32_t>::max()))
        throw std::invalid_argument("dsa_mqa_16x256_tc: launch grid overflows uint32");
    const dim3 grid{unsigned(gx), unsigned(n)};
    auto launch = [&]<bool kSparse, int kHeads>() {
        dsa_mqa_16x256_wmma_k<kSparse, kHeads><<<grid, 256, 0, s>>>(
            q, k_cache, v_cache, topk_ids, out, n_head, pos, top_k, scale, d_pos);
    };
    if (sparse) {
        if (use_32) launch.template operator()<true, 32>();
        else launch.template operator()<true, 16>();
    } else {
        if (use_32) launch.template operator()<false, 32>();
        else launch.template operator()<false, 16>();
    }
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
    const int key_tiles = 1 + (seq_len - 1) / 64;
    const int sm_count = tqllm::device_caps().sm_count;
    // Scale grid_x with gy so total CTAs stay near 8*sm_count instead of multiplying redundant iq/iw loads by gy.
    int grid_x = key_tiles;
    if (sm_count > 0) {
        const int64_t persistent_x = (int64_t(8) * sm_count + gy - 1) / gy;
        grid_x = int(std::min<int64_t>(key_tiles, persistent_x));
    }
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
