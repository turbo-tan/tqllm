// Native AMD ROCm/HIP wave32 BF16 WMMA non-causal split-K attention for block-diffusion drafters (DFlash2, HD = 128).
// Architecture-neutral across RDNA3 (gfx11xx) and RDNA4 (gfx12xx) via hip_wmma.cuh.
// Writes partials into the standard (128 + 2) float layout consumed by attn_gen_merge_k<128> (src/core/attention_gen.cu).
#include "attention_gen.cuh"
#include "device_caps.hpp"
#include "hip_device.cuh"
#include "hip_wmma.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace tqllm_cuda {
namespace {

constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ void copy_16b_safe(void * dst, const void * src, bool aligned) {
    uint4 v;
    if (aligned) __builtin_memcpy(&v, __builtin_assume_aligned(src, 16), sizeof(v));
    else __builtin_memcpy(&v, src, sizeof(v));
    __builtin_memcpy(__builtin_assume_aligned(dst, 16), &v, sizeof(v));
}

__device__ __forceinline__ void zero_16b(void * dst) {
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    __builtin_memcpy(__builtin_assume_aligned(dst, 16), &z, sizeof(z));
}

// Native wave32 BF16 WMMA non-causal split-K attention for head_dim == 128.
// - BM = 32 (64 threads, 2 wave32 warps, 17,408 B LDS) for total_q <= 32 (DFlash2 B=8, GQA=4 -> 32 rows, 100% active).
// - BM = 64 (128 threads, 4 wave32 warps, 26,112 B LDS) for total_q > 32.
// - Computes S^T = K @ Q^T and O^T = V^T @ P^T so lane & 15 owns one query row paired with lane ^ 16:
//   tile softmax needs zero LDS and only two wave32 XOR-16 shuffles, and P converts in registers to BF16Frag.
template <int BM>
__global__ void __launch_bounds__(BM * 2) attn_gen_noncausal_wmma128_k(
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
    const __nv_bfloat16 * const * __restrict__ kc_ptrs,
    const __nv_bfloat16 * const * __restrict__ vc_ptrs,
    int q_seq_stride,
    int part_seq_stride,
    int q_blocks_per_seq
) {
    namespace wmma = tqllm_hip::wmma;
    constexpr int kThreads = BM * 2;
    constexpr int kLoadStep = kThreads >> 4;  // 4 rows/step (BM=32) or 8 rows/step (BM=64)
    constexpr int BN = 32;
    constexpr int D = 128;
    constexpr int LDS_D = D + 8;  // 136 bf16 (272 B): 16B aligned, row stride % 16 == 8 for load_bf16_frag_col
    constexpr int kPartStride = D + 2;

    alignas(16) __shared__ uint16_t sQ[BM * LDS_D];
    alignas(16) __shared__ uint16_t sKV[BN * LDS_D];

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
    const uint32_t warp = uint32_t(tid) >> 5;
    const uint32_t lane = uint32_t(tid) & 31u;
    const int r_lane = wmma::out_b_idx(lane);
    const int q_lds_row = int(warp) * 16 + r_lane;
    const int q_idx = q_blk_base + q_lds_row;
    const bool act = q_idx < total_q;

    const int base_pos = *dpos;
    const int row_min = q_blk_base / gqa;
    const int row_max = min(total_q - 1, q_blk_base + BM - 1) / gqa;
    const int blk_qpos_min = base_pos + row_min;
    const int blk_qpos_max = base_pos + row_max;
    const int blk_k_start = (window > 0 && blk_qpos_min + 1 > window) ? (blk_qpos_min + 1 - window) : 0;
    const int blk_k_end = base_pos + rows;

    const int t_beg = blk_k_start / BN;
    const int t_end = (blk_k_end > 0) ? ((blk_k_end + BN - 1) / BN) : 0;
    const int rem = t_beg % n_splits;
    const int delta = (split_id >= rem) ? (split_id - rem) : (n_splits - rem + split_id);
    const int t_first = t_beg + delta;

    if (t_first >= t_end) {
        if (act && lane < 16u) {
            const int r0 = q_idx / gqa;
            const int h0 = kv_h * gqa + (q_idx % gqa);
            float * rec = part + ((size_t(r0) * size_t(n_head) + size_t(h0)) * size_t(n_splits) + size_t(split_id)) * kPartStride;
            rec[D] = -INFINITY;
            rec[D + 1] = 0.0f;
        }
        return;
    }

    const auto * q_u16 = reinterpret_cast<const uint16_t *>(q);
    const auto * kc_u16 = reinterpret_cast<const uint16_t *>(kc);
    const auto * vc_u16 = reinterpret_cast<const uint16_t *>(vc);
    const bool kv_aligned = ((reinterpret_cast<uintptr_t>(kc) | reinterpret_cast<uintptr_t>(vc)) & 15u) == 0u;

    const int load_r = tid >> 4;
    const int load_c = (tid & 15) * 8;

#pragma unroll
    for (int r = 0; r < BM; r += kLoadStep) {
        const int row = r + load_r;
        const int qi = q_blk_base + row;
        uint16_t * dst_q = sQ + row * LDS_D + load_c;
        if (qi < total_q) {
            const int qr = qi / gqa;
            const int qh = kv_h * gqa + (qi % gqa);
            copy_16b_safe(dst_q, q_u16 + (size_t(qr) * size_t(n_head) + size_t(qh)) * D + load_c, true);
        } else {
            zero_16b(dst_q);
        }
    }

    const int qpos = act ? (base_pos + q_idx / gqa) : -1;
    const int kbeg = (window > 0 && qpos + 1 > window) ? (qpos + 1 - window) : 0;
    const int blk_kbeg_max = (window > 0 && blk_qpos_max + 1 > window) ? (blk_qpos_max + 1 - window) : 0;

    wmma::F32Acc o_acc[8];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) o_acc[dt] = wmma::zero_f32();
    float m = -INFINITY;
    float l = 0.0f;

    for (int t_tile = t_first; t_tile < t_end; t_tile += n_splits) {
        const int k0 = t_tile * BN;
        const int k_tile = min(BN, blk_k_end - k0);
        const int slot0 = (ring > 0) ? (k0 % ring) : k0;

        auto load_kv_tile = [&](const uint16_t * src_u16) {
#pragma unroll
            for (int r = 0; r < BN; r += kLoadStep) {
                const int j = r + load_r;
                uint16_t * dst = sKV + j * LDS_D + load_c;
                if (j < k_tile && k0 + j >= blk_k_start) {
                    int slot = slot0 + j;
                    if (ring > 0 && slot >= ring) slot -= ring;
                    const size_t h_idx = size_t(slot) * size_t(n_head_kv) + size_t(kv_h);
                    copy_16b_safe(dst, src_u16 + h_idx * D + load_c, kv_aligned);
                } else {
                    zero_16b(dst);
                }
            }
        };

        load_kv_tile(kc_u16);
        __syncthreads();

        wmma::F32Acc s_acc[2] = {wmma::zero_f32(), wmma::zero_f32()};
#pragma unroll 1
        for (int ks = 0; ks < 8; ++ks) {
            const int d0 = ks * 16;
            const wmma::BF16Frag fq = wmma::load_bf16_frag_row(&sQ[q_lds_row * LDS_D + d0], lane);
            const wmma::BF16Frag fk0 = wmma::load_bf16_frag_row(&sKV[r_lane * LDS_D + d0], lane);
            const wmma::BF16Frag fk1 = wmma::load_bf16_frag_row(&sKV[(16 + r_lane) * LDS_D + d0], lane);
            s_acc[0] = wmma::mma_bf16(fk0, fq, s_acc[0]);
            s_acc[1] = wmma::mma_bf16(fk1, fq, s_acc[1]);
        }
        __syncthreads();

        // Issue V global loads into sKV so latency overlaps with tile softmax ALU.
        load_kv_tile(vc_u16);

        const bool full_valid = act && (k0 >= blk_kbeg_max) && (k_tile == BN);
        float m_tile = -INFINITY;
        if (full_valid) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (int i = 0; i < wmma::kAccRegs; ++i) {
                    const float sv = s_acc[nt][i] * scale;
                    s_acc[nt][i] = sv;
                    m_tile = fmaxf(m_tile, sv);
                }
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (int i = 0; i < wmma::kAccRegs; ++i) {
                    const int kc_pos = k0 + nt * 16 + wmma::out_a_idx(lane, i);
                    const bool ok = act && (kc_pos >= kbeg) && (kc_pos < k0 + k_tile);
                    const float sv = ok ? (s_acc[nt][i] * scale) : -INFINITY;
                    s_acc[nt][i] = sv;
                    m_tile = fmaxf(m_tile, sv);
                }
            }
        }
        m_tile = fmaxf(m_tile, tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, m_tile, 16));

        const bool has_valid = act && (m_tile > -INFINITY);
        const float new_m = has_valid ? fmaxf(m, m_tile) : m;
        // Preserve prior o_acc when this tile has no valid keys for this query (window boundary).
        const float alpha = has_valid ? ((m == -INFINITY) ? 0.0f : exp2f((m - new_m) * kLog2e)) : 1.0f;
        if (t_tile > t_first) {
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
                for (int i = 0; i < wmma::kAccRegs; ++i) {
                    o_acc[dt][i] *= alpha;
                }
            }
        }

        float l_tile = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int i = 0; i < wmma::kAccRegs; ++i) {
                const float s = s_acc[nt][i];
                const float p = (has_valid && s > -INFINITY) ? exp2f((s - new_m) * kLog2e) : 0.0f;
                s_acc[nt][i] = p;
                l_tile += p;
            }
        }
        l_tile += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, l_tile, 16);
        l = l * alpha + l_tile;
        m = new_m;

        __syncthreads();

#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const wmma::BF16Frag fp = wmma::f32_acc_to_bf16_frag(s_acc[nt], lane);
            const int k_off = nt * 16;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const wmma::BF16Frag fv = wmma::load_bf16_frag_col<LDS_D>(&sKV[k_off * LDS_D + dt * 16], lane);
                o_acc[dt] = wmma::mma_bf16(fv, fp, o_acc[dt]);
            }
        }
        if (t_tile + n_splits < t_end) __syncthreads();
    }

#if defined(__GFX12__)
    // LLVM 21 omits convergent on gfx12 WMMA intrinsics; anchor accumulators before the divergent `if (act)` epilogue.
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
        for (int i = 0; i < wmma::kAccRegs; ++i) {
            asm volatile("" : "+v"(o_acc[dt][i]));
        }
    }
#endif

    if (act) {
        const int r0 = q_idx / gqa;
        const int h0 = kv_h * gqa + (q_idx % gqa);
        float * rec = part + ((size_t(r0) * size_t(n_head) + size_t(h0)) * size_t(n_splits) + size_t(split_id)) * kPartStride;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            if constexpr (wmma::kOutAContiguousHalf) {
                const int d_base = dt * 16 + int((lane >> 4) << 3);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f2 = make_float2(o_acc[dt][2 * j], o_acc[dt][2 * j + 1]);
                    __builtin_memcpy(rec + d_base + 2 * j, &f2, sizeof(f2));
                }
            } else {
#pragma unroll
                for (int i = 0; i < wmma::kAccRegs; ++i) {
                    rec[dt * 16 + wmma::out_a_idx(lane, i)] = o_acc[dt][i];
                }
            }
        }
        if (lane < 16u) {
            rec[D] = (l > 0.0f) ? m : -INFINITY;
            rec[D + 1] = l;
        }
    }
}

}  // namespace

int attention_gen128_noncausal_tc(const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc,
                                  float * part, const int * dpos, int nq, int h, int kh, int nsplit,
                                  float scale, int window, int ring, cudaStream_t s,
                                  const __nv_bfloat16 * const * kc_ptrs,
                                  const __nv_bfloat16 * const * vc_ptrs,
                                  int q_seq_stride, int part_seq_stride, int S) {
    if (!tqllm::has_bf16() || nq < 2 || h <= 0 || kh <= 0 || (h % kh) != 0 ||
        nsplit <= 0 || S <= 0 || !std::isfinite(scale) || !q || !part || !dpos) {
        return 0;
    }
    if (kc_ptrs) {
        if (!vc_ptrs || (reinterpret_cast<uintptr_t>(q) & 15u) != 0u || (q_seq_stride & 7) != 0) return 0;
    } else {
        if (!kc || !vc || ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(kc) |
                            reinterpret_cast<uintptr_t>(vc)) & 15u) != 0u) {
            return 0;
        }
    }
    const int gqa = h / kh;
    const int total_q = nq * gqa;
    const bool use_bm32 = total_q <= 32;
    const int bm = use_bm32 ? 32 : 64;
    const int q_blocks = (total_q + bm - 1) / bm;
    if (kh > 65535 || int64_t(q_blocks) * int64_t(S) > 65535) return 0;

    // Exclude S from split sizing (matching attention_gen_tc.cu) so single-seq and multi-seq share identical splits.
    const int sm = tqllm::device_caps().sm_count;
    const int cu = (sm > 0) ? sm : 64;
    const int64_t base_tiles = std::max<int64_t>(1, int64_t(kh) * int64_t(q_blocks));
    const int64_t target_ctas = use_bm32 ? int64_t(cu) * 2 : int64_t(cu);
    const int max_tc = int(std::clamp<int64_t>((target_ctas + base_tiles - 1) / base_tiles, 4, 32));
    const int nsplit_tc = std::min(nsplit, max_tc);
    const dim3 grid(unsigned(nsplit_tc), unsigned(kh), unsigned(q_blocks * S));
    if (use_bm32) {
        attn_gen_noncausal_wmma128_k<32><<<grid, 64, 0, s>>>(
            q, kc, vc, part, dpos, nq, h, kh, nsplit_tc, scale, window, ring,
            kc_ptrs, vc_ptrs, q_seq_stride, part_seq_stride, q_blocks);
    } else {
        attn_gen_noncausal_wmma128_k<64><<<grid, 128, 0, s>>>(
            q, kc, vc, part, dpos, nq, h, kh, nsplit_tc, scale, window, ring,
            kc_ptrs, vc_ptrs, q_seq_stride, part_seq_stride, q_blocks);
    }
    tqllm_hip::check_launch("attention_gen128_noncausal_tc");
    return nsplit_tc;
}

}  // namespace tqllm_cuda
