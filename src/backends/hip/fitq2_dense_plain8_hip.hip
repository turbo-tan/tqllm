// Native AMD ROCm/HIP wave32 dense FITQ 2.0 PLAIN8 (code 7) WMMA INT8 decode/verify and fused prefill kernels.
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

__device__ __forceinline__ uint4 v2_xor_sign_u4(uint4 v) {
    return make_uint4(v.x ^ 0x80808080u, v.y ^ 0x80808080u, v.z ^ 0x80808080u, v.w ^ 0x80808080u);
}

__device__ __forceinline__ void v2_store_u4_as_u2(uint32_t * dst, uint4 v) {
    *reinterpret_cast<uint2 *>(dst) = make_uint2(v.x, v.y);
    *reinterpret_cast<uint2 *>(dst + 2) = make_uint2(v.z, v.w);
}

// Wave32 INT8 WMMA plain8 decode/verify kernel (1..8 tokens/tile, single or grouped slices):
// 16 output rows x 4 K-warps per CTA (128 threads, 12.75 KiB LDS).
// Each K-warp loads 16 rows x 128 B of weights (4 wave-wide 4-row x 128 B uint4 loads) and <= 8 tokens x 128 B
// of activations into warp-private LDS padded to 34 uint32s/row (136 B, 8B-aligned for conflict-free
// ds_store_b64 and ds_load_b64 on gfx11/gfx12), then runs 8 wave32 16x16x16 INT8 WMMAs with zero CTA
// barriers inside the K-loop. The 4-way modulo-4 K-warp accumulation and pairwise ((s0+s1)+(s2+s3)) reduction
// keep outputs bit-identical across tokens 1..8, single vs grouped slices, and fused vs unfused epilogue.
__global__ void __launch_bounds__(128) fitq2_p8_wmma8_k(
    V2DenseSlices slices, int rows, int cols, A8Act act, int tokens,
    float * __restrict__ accum, void * __restrict__ out, A8OutMode mode) {
    namespace wmma = tqllm_hip::wmma;
    constexpr int kKWarps = 4;
    constexpr int kSmemStride = 34;  // 32 uint32s + 2 pad (136 B, 8B-aligned, 0% bank conflicts on ds_store_b64/ds_load_b64)
    struct WarpStage {
        alignas(8) uint32_t w[16][kSmemStride];
        alignas(8) uint32_t x[8][kSmemStride];
    };
    union Shared {
        WarpStage stage[kKWarps];
        alignas(16) float red[kKWarps][8][17];  // +1 float pad avoids transpose bank conflicts
    };
    __shared__ Shared smem;

    const uint32_t kp = uint32_t(threadIdx.x) >> 5;
    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const int row0 = int(blockIdx.x) << 4;
    const int groups = slices.groups;
    const int grp = (groups > 1) ? int(blockIdx.y) : 0;
    const int token0 = (groups > 1) ? 0 : int(blockIdx.y) * 8;
    const int n_tok = min(8, tokens - token0);
    if (row0 >= rows || n_tok <= 0) return;

    const int act_base = (groups > 1) ? (grp * tokens) : token0;
    const int nb = cols >> 7;

    const auto * w_base = static_cast<const char *>(slices.p.ptr[grp]) + size_t(row0) * size_t(cols);
    const bool w_vec16 = (reinterpret_cast<uintptr_t>(w_base) & 15u) == 0u;
    const bool x_vec16 = (reinterpret_cast<uintptr_t>(act.q) & 15u) == 0u;

    const int r_load = int(lane >> 3);      // 0..3 (4 rows per wave-wide uint4 load)
    const int v_load = int(lane & 7u);      // 0..7 (8 x 16B = 128B full cache line per row)
    const int lds_col = v_load << 2;
    const int w_r = wmma::out_b_idx(lane);  // 0..15
    const int tok = w_r;
    const bool tok_ok = (tok < n_tok);
    const int x_r = tok_ok ? tok : 0;
    const bool load_x0 = (r_load < n_tok);
    const bool load_x1 = (4 + r_load) < n_tok;
    const size_t amax_row = tok_ok ? (size_t(act_base + tok) * size_t(nb)) : 0u;

    WarpStage & st = smem.stage[kp];
    float acc[wmma::kAccRegs] = {};

    for (int b = int(kp); b < nb; b += kKWarps) {
        const size_t off = (size_t(b) << 7) + (size_t(v_load) << 4);
        uint4 wv[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            wv[k] = v2_load_u4(w_base, size_t((k << 2) + r_load) * size_t(cols) + off, w_vec16);
        }
        uint4 xv0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 xv1 = make_uint4(0u, 0u, 0u, 0u);
        if (load_x0) xv0 = v2_load_u4(act.q, size_t(act_base + r_load) * size_t(cols) + off, x_vec16);
        if (load_x1) xv1 = v2_load_u4(act.q, size_t(act_base + 4 + r_load) * size_t(cols) + off, x_vec16);
        const float step = tok_ok ? __ldg(act.amax + amax_row + size_t(b)) : 0.f;

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            v2_store_u4_as_u2(&st.w[(k << 2) + r_load][lds_col], v2_xor_sign_u4(wv[k]));
        }
        if (load_x0) v2_store_u4_as_u2(&st.x[r_load][lds_col], xv0);
        if (load_x1) v2_store_u4_as_u2(&st.x[4 + r_load][lds_col], xv1);
        wmma::wave_lds_barrier();

        wmma::I32Acc d = wmma::zero_i32();
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const wmma::I8Frag fa = wmma::load_i8_frag_seg4(&st.w[w_r][s << 2], lane);
            const wmma::I8Frag fb = wmma::load_i8_frag_seg4(&st.x[x_r][s << 2], lane);
            d = wmma::mma_i8(fa, fb, d);
        }
        wmma::wave_lds_barrier();

        // Unconditional fold across all 32 lanes keeps every WMMA output live under the full EXEC mask
        // (step == 0 for tok >= n_tok), avoiding partial-EXEC sinking on gfx12.
#pragma unroll
        for (int i = 0; i < wmma::kAccRegs; ++i) {
            acc[i] = __fadd_rn(acc[i], __fmul_rn(float(d[i]), step));
        }
    }

    __syncthreads();
    if (tok_ok) {
#pragma unroll
        for (int i = 0; i < wmma::kAccRegs; ++i) {
            smem.red[kp][tok][wmma::out_a_idx(lane, i)] = acc[i];
        }
    }
    __syncthreads();

    const int tid = int(threadIdx.x);
    if (tid < n_tok * 16) {
        const int c = tid >> 4;
        const int lr = tid & 15;
        const int r = row0 + lr;
        const float s01 = __fadd_rn(smem.red[0][c][lr], smem.red[1][c][lr]);
        const float s23 = __fadd_rn(smem.red[2][c][lr], smem.red[3][c][lr]);
        const float sum = __fadd_rn(s01, s23);
        if (!accum) {
            const auto & h = *static_cast<const FitqSlot *>(slices.meta.ptr[grp]);
            const float scale = __fmul_rn(h.unit, __ldg(static_cast<const float *>(slices.aux.ptr[grp]) + r));
            store_out(out, (size_t(token0 + c) * size_t(groups) + size_t(grp)) * size_t(rows) + size_t(r),
                      __fmul_rn(sum, scale), mode);
        } else {
            accum[(size_t(act_base) + size_t(c)) * size_t(rows) + size_t(r)] = sum;
        }
    }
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
    if (!fitq2_rows_ok(m.rows, true, (m.layout >> 8) != 0u || tile != 8) || m.cols <= 0 || (m.cols & 127) != 0)
        throw std::invalid_argument("FITQ2 plain8: cols must be a multiple of 128, rows of 16 (of 128 for prefill or output rotation)");
    if (splits != 1) throw std::invalid_argument("FITQ2 plain8: splits must be 1");
    require_v2_s8("FITQ2 plain8");
    if (tile == 8) {
        const bool fused = ((m.layout >> 8) == 0u && !accum);
        const V2DenseSlices tbl = v2_resolve_dense_slices(m, slices, tile, tokens, fused, "FITQ2 plain8");
        if (fused && !out) throw std::invalid_argument("FITQ2 plain8: fused out must be non-null");
        if (!fused && !accum) throw std::invalid_argument("FITQ2 plain8: accum must be non-null");
        const unsigned gx = tqllm_hip::pad_grid_x(uint64_t(m.rows) >> 4, "FITQ2 plain8");
        const unsigned gy = (tbl.groups > 1) ? unsigned(tbl.groups) : unsigned((uint64_t(tokens) + 7u) / 8u);
        const dim3 grid(gx, gy, 1u);
        v2_check_grid(grid, 128u, "FITQ2 plain8");
        fitq2_p8_wmma8_k<<<grid, 128, 0, s>>>(tbl, m.rows, m.cols, act, tokens,
                                              fused ? nullptr : accum, fused ? out : nullptr, mode);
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
