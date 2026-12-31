// Native AMD ROCm/HIP wave32 dense FITQ 2.0 PLAIN8 (code 7) decode GEMV and fused prefill kernels.
#include "fitq2_hip.cuh"

#include <stdexcept>

namespace tqllm::fitq {
namespace {

using namespace hip_detail;

__device__ __forceinline__ uint4 v2_load_u4(const void * base, size_t byte_off, bool vec16) {
    const auto * p = static_cast<const char *>(base) + byte_off;
    if (vec16) return __ldg(reinterpret_cast<const uint4 *>(p));
    const auto * w = reinterpret_cast<const uint32_t *>(p);
    return make_uint4(__ldg(w), __ldg(w + 1), __ldg(w + 2), __ldg(w + 3));
}

__device__ __forceinline__ int v2_p8_block_dot16(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint4 xv) {
    int d = tqllm_hip::dp4a_s8(int(w0), int(xv.x), 0);
    d = tqllm_hip::dp4a_s8(int(w1), int(xv.y), d);
    d = tqllm_hip::dp4a_s8(int(w2), int(xv.z), d);
    d = tqllm_hip::dp4a_s8(int(w3), int(xv.w), d);
    d += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, d, 1);
    d += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, d, 2);
    d += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, d, 4);
    return d;
}

// Coalesced Block-128 plain8 sudot4 GEMV for single-token decode (zero LDS, zero barriers).
// 1 wave32 per output row reads 512 contiguous bytes/iter (4 Block-128s); every 8 lanes reduce one block.
__global__ void __launch_bounds__(128) fitq2_p8_gemv1_k(
    V2DenseSlices slices, int rows, int cols, A8Act act,
    float * __restrict__ accum, void * __restrict__ out, A8OutMode mode) {
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int row = int(blockIdx.x) * 4 + warp;
    if (row >= rows) return;

    const int groups = slices.groups;
    const int grp = (groups > 1) ? int(blockIdx.y) : 0;
    const int nb = cols >> 7;
    const int blk_in_iter = lane >> 3;
    const int vec_in_blk = lane & 7;
    const auto * w_row = static_cast<const char *>(slices.p.ptr[grp]) + size_t(row) * size_t(cols);
    const bool w_vec16 = (reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u;
    const bool x_vec16 = (reinterpret_cast<uintptr_t>(act.q) & 15u) == 0u;

    float acc = 0.f;
    for (int blk0 = 0; blk0 < nb; blk0 += 4) {
        const int blk = blk0 + blk_in_iter;
        if (blk < nb) {
            const size_t off = (size_t(blk) << 7) + (size_t(vec_in_blk) << 4);
            const uint4 wv = v2_load_u4(w_row, off, w_vec16);
            const uint4 xv = v2_load_u4(act.q, size_t(grp) * size_t(cols) + off, x_vec16);
            const int d = v2_p8_block_dot16(wv.x ^ 0x80808080u, wv.y ^ 0x80808080u,
                                            wv.z ^ 0x80808080u, wv.w ^ 0x80808080u, xv);
            if (vec_in_blk == 0) {
                const float step = __ldg(act.amax + size_t(grp) * size_t(nb) + size_t(blk));
                acc = __fadd_rn(acc, __fmul_rn(float(d), step));
            }
        }
    }

    acc = __fadd_rn(acc, tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, acc, 8));
    acc = __fadd_rn(acc, tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, acc, 16));

    if (lane == 0) {
        const size_t out_idx = size_t(grp) * size_t(rows) + size_t(row);
        if (!accum) {
            const auto & h = *static_cast<const FitqSlot *>(slices.meta.ptr[grp]);
            const float scale = __fmul_rn(h.unit, __ldg(static_cast<const float *>(slices.aux.ptr[grp]) + row));
            store_out(out, out_idx, __fmul_rn(acc, scale), mode);
        } else {
            accum[out_idx] = acc;
        }
    }
}

// Multi-token (2..8 tokens/tile) plain8 sudot4 GEMV: 8 warps = 8 output rows per CTA cooperatively stage
// 4 Block-128s of act.q + act.amax into ping-pong LDS (1 __syncthreads()/iter, 8x fewer VMEM act loads).
// Requires rows % 8 == 0 (enforced by v2_mma_plain8's 128-row check). Bit-identical to fitq2_p8_gemv1_k.
template<int MaxTok>
__global__ void __launch_bounds__(256) fitq2_p8_gemv_mt_k(
    V2DenseSlices slices, int rows, int cols, A8Act act, int tokens,
    float * __restrict__ accum, void * __restrict__ out, A8OutMode mode) {
    if (int(blockIdx.x) * 8 >= rows) return;
    struct Stage {
        alignas(16) uint4 q[2][MaxTok][32];
        alignas(16) float amax[2][MaxTok][4];
    };
    __shared__ Stage smem;

    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int row = int(blockIdx.x) * 8 + warp;

    const int groups = slices.groups;
    const int grp = (groups > 1) ? int(blockIdx.y) : 0;
    const int token0 = (groups > 1) ? 0 : int(blockIdx.y) * 8;
    const int n_tok = min(MaxTok, tokens - token0);
    const int act_base = (groups > 1) ? (grp * tokens) : token0;
    const int nb = cols >> 7;
    const int blk_in_iter = lane >> 3;
    const int vec_in_blk = lane & 7;
    const auto * w_row = static_cast<const char *>(slices.p.ptr[grp]) + size_t(row) * size_t(cols);
    const bool w_vec16 = (reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u;
    const bool x_vec16 = (reinterpret_cast<uintptr_t>(act.q) & 15u) == 0u;

    float acc[MaxTok] = {};
    for (int blk0 = 0, buf = 0; blk0 < nb; blk0 += 4, buf ^= 1) {
        const int blk = blk0 + blk_in_iter;
        const bool blk_ok = blk < nb;
        const size_t off = (size_t(blk) << 7) + (size_t(vec_in_blk) << 4);
        if (warp < n_tok && blk_ok) {
            smem.q[buf][warp][lane] = v2_load_u4(act.q, size_t(act_base + warp) * size_t(cols) + off, x_vec16);
            if (vec_in_blk == 0) {
                smem.amax[buf][warp][blk_in_iter] = __ldg(act.amax + size_t(act_base + warp) * size_t(nb) + size_t(blk));
            }
        }
        __syncthreads();

        if (blk_ok) {
            const uint4 wv = v2_load_u4(w_row, off, w_vec16);
            const uint32_t w0 = wv.x ^ 0x80808080u;
            const uint32_t w1 = wv.y ^ 0x80808080u;
            const uint32_t w2 = wv.z ^ 0x80808080u;
            const uint32_t w3 = wv.w ^ 0x80808080u;
#pragma unroll
            for (int c = 0; c < MaxTok; ++c) {
                if (c >= n_tok) break;
                const int d = v2_p8_block_dot16(w0, w1, w2, w3, smem.q[buf][c][lane]);
                if (vec_in_blk == 0) {
                    acc[c] = __fadd_rn(acc[c], __fmul_rn(float(d), smem.amax[buf][c][blk_in_iter]));
                }
            }
        }
    }

#pragma unroll
    for (int c = 0; c < MaxTok; ++c) {
        if (c >= n_tok) break;
        acc[c] = __fadd_rn(acc[c], tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, acc[c], 8));
        acc[c] = __fadd_rn(acc[c], tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, acc[c], 16));
    }

    if (lane == 0) {
        if (!accum) {
            const auto & h = *static_cast<const FitqSlot *>(slices.meta.ptr[grp]);
            const float scale = __fmul_rn(h.unit, __ldg(static_cast<const float *>(slices.aux.ptr[grp]) + row));
#pragma unroll
            for (int c = 0; c < MaxTok; ++c) {
                if (c >= n_tok) break;
                store_out(out, (size_t(token0 + c) * size_t(groups) + size_t(grp)) * size_t(rows) + size_t(row),
                          __fmul_rn(acc[c], scale), mode);
            }
        } else {
            auto * dst = accum + size_t(grp) * size_t(tokens) * size_t(rows);
#pragma unroll
            for (int c = 0; c < MaxTok; ++c) {
                if (c >= n_tok) break;
                dst[size_t(token0 + c) * size_t(rows) + size_t(row)] = acc[c];
            }
        }
    }
}

void launch_v2_p8_gemv(const V2DenseSlices & slices, int rows, int cols, A8Act act, int tokens,
                       float * accum, void * out, A8OutMode mode, cudaStream_t s) {
    const unsigned gy = (slices.groups > 1) ? unsigned(slices.groups) : unsigned((uint64_t(tokens) + 7u) / 8u);
    if (tokens == 1) {
        const dim3 grid(unsigned(uint64_t(rows) >> 2), gy, 1u);
        v2_check_grid(grid, 128u, "FITQ2 plain8");
        fitq2_p8_gemv1_k<<<grid, 128, 0, s>>>(slices, rows, cols, act, accum, out, mode);
        return;
    }
    const dim3 grid(unsigned(uint64_t(rows) >> 3), gy, 1u);
    v2_check_grid(grid, 256u, "FITQ2 plain8");
    if (tokens <= 4) fitq2_p8_gemv_mt_k<4><<<grid, 256, 0, s>>>(slices, rows, cols, act, tokens, accum, out, mode);
    else             fitq2_p8_gemv_mt_k<8><<<grid, 256, 0, s>>>(slices, rows, cols, act, tokens, accum, out, mode);
}

// Fused prefill Block-128 plain8 WMMA INT8 + epilogue kernel (64 tokens x 128 output rows).
__global__ void __launch_bounds__(256) fitq2_p8_prefill64_fused_k(
    Mat m, A8Act act, int tokens, void * __restrict__ out, A8OutMode mode) {
    namespace wmma = tqllm_hip::wmma;
    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const int token0 = int(blockIdx.x) * kV2PrefillCols;
    const int block_row0 = int(blockIdx.y) * kV2PrefillRows;
    const int tok_count = min(kV2PrefillCols, tokens - token0);
    const int nb = m.cols >> 7;
    const int words = m.cols >> 2;
    const int rb = block_row0 + int(warp) * 16;
    const int w_r = int(lane >> 1);
    const int w_half = int(lane & 1u);
    const size_t w_row_base = size_t(rb + w_r) * size_t(m.cols) + size_t(w_half << 4);
    const bool w_vec16 = (reinterpret_cast<uintptr_t>(m.p) & 15u) == 0u;
    const auto * x_base = reinterpret_cast<const uint32_t *>(act.q);
    const bool q_aligned16 = (reinterpret_cast<uintptr_t>(act.q) & 15u) == 0u;
    const V2OffsetRowMap row_map{token0};

    __shared__ V2PrefillSmem smem;
    float acc[kV2PrefillColGroups][wmma::kAccRegs] = {};
    for (int b = 0; b < nb; ++b) {
        v2_stage_prefill_block(act, x_base, q_aligned16, words, nb, row_map, tok_count, b, smem.stage, false);
        const size_t w_blk_base = w_row_base + size_t(b << 7);
        wmma::I32Acc d[kV2PrefillColGroups];
#pragma unroll
        for (int cg = 0; cg < kV2PrefillColGroups; ++cg) d[cg] = wmma::zero_i32();
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint4 wv = v2_load_u4(m.p, w_blk_base + size_t(s << 5), w_vec16);
            *reinterpret_cast<uint2 *>(&smem.stage.w[warp][w_r][(w_half << 2) + 0]) =
                make_uint2(wv.x ^ 0x80808080u, wv.y ^ 0x80808080u);
            *reinterpret_cast<uint2 *>(&smem.stage.w[warp][w_r][(w_half << 2) + 2]) =
                make_uint2(wv.z ^ 0x80808080u, wv.w ^ 0x80808080u);
            v2_wmma_step(smem.stage, tok_count, warp, lane, s, d);
        }
        v2_wmma_fold_block<false>(smem.stage, tok_count, lane, 0.f, d, acc);
        __syncthreads();
    }

    v2_dense_epilogue(m, token0, block_row0, tok_count, warp, lane, acc, smem, out, mode);
}

}  // namespace

void v2_mma_plain8(const Mat & m, A8Act act, int tokens, int tile, int splits, float * accum,
                   void * out, A8OutMode mode, cudaStream_t s,
                   const V2DenseSlices * slices) {
    if (tokens <= 0) return;
    if (m.rows <= 0 || (m.rows & 127) != 0 || m.cols <= 0 || (m.cols & 127) != 0)
        throw std::invalid_argument("FITQ2 plain8: rows and cols must be positive multiples of 128");
    if (splits != 1) throw std::invalid_argument("FITQ2 plain8: splits must be 1");
    require_v2_s8("FITQ2 plain8");
    if (tile == 8) {
        const bool fused = ((m.layout >> 8) == 0u && !accum);
        const V2DenseSlices tbl = v2_resolve_dense_slices(m, slices, tile, tokens, fused, "FITQ2 plain8");
        if (fused) {
            if (!out) throw std::invalid_argument("FITQ2 plain8: fused out must be non-null");
            launch_v2_p8_gemv(tbl, m.rows, m.cols, act, tokens, nullptr, out, mode, s);
        } else {
            if (!accum) throw std::invalid_argument("FITQ2 plain8: accum must be non-null");
            launch_v2_p8_gemv(tbl, m.rows, m.cols, act, tokens, accum, nullptr, mode, s);
        }
    } else if (tile == 32) {
        if (slices) throw std::invalid_argument("FITQ2 plain8: grouped slices require tile=8");
        // plan_v2_dense_mma() uses tile == 32 as the shared prefill-mode sentinel; HIP tiles 64 columns via WMMA.
        if (!out || !m.meta || !m.aux) throw std::invalid_argument("FITQ2 plain8: out/meta/aux must be non-null");
        const dim3 grid(unsigned((uint64_t(tokens) + uint64_t(kV2PrefillCols - 1)) / uint64_t(kV2PrefillCols)),
                        unsigned(m.rows >> 7), 1u);
        v2_check_grid(grid, 256u, "FITQ2 plain8 prefill");
        fitq2_p8_prefill64_fused_k<<<grid, 256, 0, s>>>(m, act, tokens, out, mode);
    } else {
        throw std::invalid_argument("FITQ2 plain8: unsupported tile");
    }
    tqllm_hip::check_launch("FITQ2 plain8");
}

}  // namespace tqllm::fitq
