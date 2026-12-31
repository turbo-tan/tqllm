#pragma once

#include "fitq2_kernels.cuh"

#include <stdexcept>

namespace tqllm::fitq {

// Decode / small-batch Block-128 MMA kernel for FITQ 2.0 (all 15 packed codes fq0p5..fq6).
// 128 threads = 1 row-tile (16 output rows) x 4 K-warps per CTA (8 CTAs/SM at <= 64 regs, 2 KiB SMEM);
// each K-warp owns whole 128-blocks and software-pipelines weight loads via v2_mma_k_loop.
// When FusedNoRotOut is true (splits == 1 && rot_out == 1, e.g. lm_head fq6), folds unit * s_row in-place
// and transposes via the existing reduction SMEM for contiguous 16-row coalesced stores directly to `out`.
template<int Code, bool FusedNoRotOut>
__global__ void __launch_bounds__(128, 8) fitq2_mma8_k(
    V2DenseSlices slices, int rows, int cols, A8Act act, int tokens,
    float * __restrict__ accum, void * __restrict__ out, A8OutMode mode) {
    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t kp = uint32_t(threadIdx.x) >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;

    const int groups = slices.groups;
    const int grp = (groups > 1) ? int(blockIdx.y) : 0;
    const int row0 = int(blockIdx.x * 16u);
    const int token0 = (groups > 1) ? 0 : int(blockIdx.y * 8u);
    const int act_base = (groups > 1) ? (grp * tokens) : token0;
    const int nb = cols >> 7;
    const int words = cols >> 2;
    const int splits = FusedNoRotOut ? 1 : int(gridDim.z);
    const int split = FusedNoRotOut ? 0 : int(blockIdx.z);
    const int b0 = (FusedNoRotOut || splits == 1) ? 0 : int((uint32_t(nb) * uint32_t(split)) / uint32_t(splits));
    const int b1 = (FusedNoRotOut || splits == 1) ? nb : int((uint32_t(nb) * uint32_t(split + 1)) / uint32_t(splits));

    const uint32_t nt = uint32_t(rows) >> 4;
    const uint32_t * w_base = static_cast<const uint32_t *>(slices.p.ptr[grp]);
    const uint32_t row_tile = uint32_t(row0) >> 4;
    const auto * x_base = reinterpret_cast<const uint32_t *>(act.q);

    const int tok_in = token0 + int(g);
    const uint32_t * x_row = tok_in < tokens ? (x_base + size_t(act_base + int(g)) * size_t(words) + t) : nullptr;
    const int col_e = int(2u * t);
    const bool tok_e_ok = (token0 + col_e) < tokens;
    const bool tok_o_ok = (token0 + col_e + 1) < tokens;

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    v2_mma_k_loop<Code, 4>(w_base, nt, row_tile, nb, b0, b1, kp, lane, x_row, act,
                           act_base + col_e, tok_e_ok, act_base + col_e + 1, tok_o_ok, acc);

    union RedSlot {
        float lanes[32][4];
        float out[8][16];
    };
    __shared__ RedSlot red[4];
    if (kp != 0u) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) red[kp].lanes[lane][i] = acc[i];
    }
    __syncthreads();

    if (kp == 0u) {
        #pragma unroll
        for (int q = 1; q < 4; ++q) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = __fadd_rn(acc[i], red[q].lanes[lane][i]);
        }
        const int row = row0 + int(g);
        if constexpr (FusedNoRotOut) {
            const auto & h = *static_cast<const FitqSlot *>(slices.meta.ptr[grp]);
            const auto * sc = static_cast<const float *>(slices.aux.ptr[grp]);
            const float s0 = __fmul_rn(h.unit, __ldg(sc + row));
            const float s1 = __fmul_rn(h.unit, __ldg(sc + row + 8));
            if (tok_e_ok) {
                red[0].out[col_e][g] = __fmul_rn(acc[0], s0);
                red[0].out[col_e][g + 8u] = __fmul_rn(acc[2], s1);
            }
            if (tok_o_ok) {
                red[0].out[col_e + 1][g] = __fmul_rn(acc[1], s0);
                red[0].out[col_e + 1][g + 8u] = __fmul_rn(acc[3], s1);
            }
        } else {
            auto * dst = accum + (size_t(split) * size_t(groups) + size_t(grp)) * size_t(tokens) * size_t(rows);
            if (tok_e_ok) {
                dst[size_t(token0 + col_e) * size_t(rows) + size_t(row)] = acc[0];
                dst[size_t(token0 + col_e) * size_t(rows) + size_t(row + 8)] = acc[2];
            }
            if (tok_o_ok) {
                dst[size_t(token0 + col_e + 1) * size_t(rows) + size_t(row)] = acc[1];
                dst[size_t(token0 + col_e + 1) * size_t(rows) + size_t(row + 8)] = acc[3];
            }
        }
    }
    if constexpr (FusedNoRotOut) {
        __syncthreads();
        if (lane >= 16u) return;
        const int n_tok = min(8, tokens - token0);
        const int r = row0 + int(lane);
        const int c0 = int(kp);
        if (c0 < n_tok) {
            store_out(out, (size_t(token0 + c0) * size_t(groups) + size_t(grp)) * size_t(rows) + size_t(r),
                      red[0].out[c0][lane], mode);
            if (c0 + 4 < n_tok) {
                store_out(out, (size_t(token0 + c0 + 4) * size_t(groups) + size_t(grp)) * size_t(rows) + size_t(r),
                          red[0].out[c0 + 4][lane], mode);
            }
        }
    }
}

// Fused prefill Block-128 MMA + epilogue kernel (32 tokens x 128 output rows = 1 exact FWHT-128 block per CTA).
// Shares double-buffered V2PrefillSmem + v2_mma32_smem_loop + v2_transpose_acc32_to_smem with grouped experts,
// eliminating 100% of intermediate accum HBM traffic and the separate v2_epilogue launch.
template<int Code>
__global__ void __launch_bounds__(256, 4) fitq2_mma32_fused_k(
    Mat m, A8Act act, int tokens, void * __restrict__ out, A8OutMode mode) {
    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const int token0 = int(blockIdx.x) * kV2PrefillCols;
    const int block_row0 = int(blockIdx.y) * kV2PrefillRows;
    const int tok_count = min(kV2PrefillCols, tokens - token0);

    __shared__ V2PrefillSmem smem;
    float acc[kV2PrefillCols / 8][4] = {};
    v2_mma32_smem_loop<Code>(
        m, act, V2OffsetRowMap{token0}, tok_count,
        block_row0 + int(warp) * 16, warp, lane, smem, acc);
    v2_transpose_acc32_to_smem(acc, tok_count, warp, lane, smem);
    v2_dense_epilogue32(m, token0, block_row0, tok_count, warp, lane, smem, out, mode);
}

// Cooperative 2-stage pipelined 128-column x 128-row prefill Block-128 MMA + epilogue kernel
// (512 threads = 16 warps, 66 KiB dynamic SMEM via PerDevice set_dyn_smem, sm_80+).
template<int Code>
__global__ void __launch_bounds__(512, 1) fitq2_mma128_fused_k(
    Mat m, A8Act act, int tokens, void * __restrict__ out, A8OutMode mode) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800 || TQLLM_SM70_PATH
    (void)m; (void)act; (void)tokens; (void)out; (void)mode;
    tqllm_dev::sm70::no_tensor_mma();
#else
    extern __shared__ __align__(16) char dyn_smem[];
    auto & smem = *reinterpret_cast<V2Prefill128Smem *>(dyn_smem);
    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const int token0 = int(blockIdx.x) * kV2Prefill128Cols;
    const int block_row0 = int(blockIdx.y) * kV2PrefillRows;
    const int tok_count = min(kV2Prefill128Cols, tokens - token0);

    float acc[2][4][4] = {};
    v2_mma128_smem_loop<Code>(
        m, act, V2OffsetRowMap{token0}, tok_count,
        block_row0, warp, lane, smem, acc);

    const auto & h = *static_cast<const FitqSlot *>(m.meta);
    v2_epilogue128_from_acc(
        h, static_cast<const float *>(m.aux), block_row0, acc, tok_count, warp, lane, smem,
        V2DenseStore4{out, token0, m.rows, mode});
#endif
}

template<int Code>
void launch_v2_mma(const Mat & m, A8Act act, int tokens, int tile, int splits, float * accum,
                   void * out, A8OutMode mode, cudaStream_t s,
                   const V2DenseSlices * slices = nullptr) {
    if (tokens <= 0) return;
    if (m.rows <= 0 || (m.rows & 127) != 0 || m.cols <= 0 || (m.cols & 127) != 0)
        throw std::invalid_argument("FITQ2 mma: rows and cols must be positive multiples of 128");
    if (splits <= 0) throw std::invalid_argument("FITQ2 mma: splits must be positive");
    require_v2_s8("FITQ2 mma");
    if (tile == 8) {
        const bool fused = (splits == 1 && (m.layout >> 8) == 0u && !accum);
        const V2DenseSlices tbl = v2_resolve_dense_slices(m, slices, tile, tokens, fused, "FITQ2 mma8");
        const int gy = (tbl.groups > 1) ? tbl.groups : ((tokens + 7) / 8);
        if (gy > kMaxGridY) throw std::invalid_argument("FITQ2 mma8: token batch exceeds gridDim.y");
        const dim3 grid(m.rows >> 4, gy, splits);
        if (fused) {
            if (!out) throw std::invalid_argument("FITQ2 mma8: fused out must be non-null");
            static tqllm_dev::PerDevice l1_fused;
            v2_prefer_l1_once(l1_fused, reinterpret_cast<const void *>(fitq2_mma8_k<Code, true>), 128);
            fitq2_mma8_k<Code, true><<<grid, 128, 0, s>>>(tbl, m.rows, m.cols, act, tokens, nullptr, out, mode);
        } else {
            if (!accum) throw std::invalid_argument("FITQ2 mma8: accum must be non-null");
            static tqllm_dev::PerDevice l1_split;
            v2_prefer_l1_once(l1_split, reinterpret_cast<const void *>(fitq2_mma8_k<Code, false>), 128);
            fitq2_mma8_k<Code, false><<<grid, 128, 0, s>>>(tbl, m.rows, m.cols, act, tokens, accum, nullptr, mode);
        }
    } else if (tile == 32 && splits == 1) {
        if (slices) throw std::invalid_argument("FITQ2 mma32: grouped slices require tile=8");
        if (!out || !m.meta || !m.aux) throw std::invalid_argument("FITQ2 mma32: out/meta/aux must be non-null");
        const int gy = m.rows >> 7;
        if (gy > kMaxGridY) throw std::invalid_argument("FITQ2 mma32: row count exceeds gridDim.y");
        constexpr size_t kWideSmem = sizeof(V2Prefill128Smem);
        if (v2_host_allow_wide128() && v2_use_dense_wide128(tokens, tqllm::has_mma_m16n8()) &&
            tqllm_dev::smem_optin() >= kWideSmem) {
            static tqllm_dev::PerDevice wide_optin;
            v2_set_dyn_smem_once(wide_optin, fitq2_mma128_fused_k<Code>, kWideSmem, "fitq2_mma128_fused_k");
            const dim3 grid((tokens + kV2Prefill128Cols - 1) / kV2Prefill128Cols, gy, 1);
            fitq2_mma128_fused_k<Code><<<grid, 512, kWideSmem, s>>>(m, act, tokens, out, mode);
        } else {
            const dim3 grid((tokens + 31) / 32, gy, 1);
            fitq2_mma32_fused_k<Code><<<grid, 256, 0, s>>>(m, act, tokens, out, mode);
        }
    } else {
        throw std::invalid_argument("FITQ2 mma: unsupported tile/splits combination");
    }
    check_cuda(cudaGetLastError());
}

} // namespace tqllm::fitq
