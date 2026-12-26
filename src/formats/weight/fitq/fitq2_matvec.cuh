#pragma once

#include "fitq2_kernels.cuh"

#include <stdexcept>

namespace tqllm::fitq {

// Decode / small-batch Block-128 MMA kernel for FITQ 2.0 (fq3p5/fq5/fq6).
// 256 threads = 2 row-tiles (32 output rows) x 4 K-warps per CTA; each K-warp owns whole 128-blocks.
// When FusedNoRotOut is true (splits == 1 && rot_out == 1, e.g. lm_head fq6), folds unit * s_row in-place
// and transposes via the existing reduction SMEM for contiguous 16-row coalesced stores directly to `out`.
template<int Code, bool FusedNoRotOut>
__global__ void __launch_bounds__(256) fitq2_mma8_k(
    Mat m, A8Act act, int tokens, float * __restrict__ accum, void * __restrict__ out, A8OutMode mode) {
    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const uint32_t rt = warp >> 2, kp = warp & 3u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    const int row0 = int(blockIdx.x * 32u + rt * 16u);
    const int token0 = int(blockIdx.y * 8u);
    const int nb = m.cols >> 7;
    const int words = m.cols >> 2;
    const int splits = FusedNoRotOut ? 1 : int(gridDim.z);
    const int split = FusedNoRotOut ? 0 : int(blockIdx.z);
    const int b0 = (FusedNoRotOut || splits == 1) ? 0 : int((uint32_t(nb) * uint32_t(split)) / uint32_t(splits));
    const int b1 = (FusedNoRotOut || splits == 1) ? nb : int((uint32_t(nb) * uint32_t(split + 1)) / uint32_t(splits));

    const WarpTileDecoder<Code> dec(lane);
    const uint32_t nt = uint32_t(m.rows) >> 4;
    const uint32_t * w_base = static_cast<const uint32_t *>(m.p);
    const uint32_t row_tile = uint32_t(row0) >> 4;
    const auto * x_base = reinterpret_cast<const uint32_t *>(act.q);

    const int tok_in = token0 + int(g);
    const uint32_t * x_row = tok_in < tokens ? (x_base + size_t(tok_in) * size_t(words) + t) : nullptr;
    const int tok_e = token0 + int(2u * t);
    const bool tok_e_ok = tok_e < tokens;
    const int tok_o = tok_e + 1;
    const bool tok_o_ok = tok_o < tokens;

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int b = b0 + int(kp); b < b1; b += 4) {
        int dot[4] = {0, 0, 0, 0};
        v2_mma_block128<Code>(dec, w_base, nt, row_tile, b, lane, x_row, dot);
        v2_fold_block128<Code>(acc, dot, act, nb, b, tok_e, tok_e_ok, tok_o, tok_o_ok);
    }

    union RedSlot {
        float lanes[32][4];
        float out[8][16];
    };
    __shared__ RedSlot red[2][4];
    if (kp != 0u) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) red[rt][kp].lanes[lane][i] = acc[i];
    }
    __syncthreads();

    if (kp == 0u) {
        #pragma unroll
        for (int q = 1; q < 4; ++q) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = __fadd_rn(acc[i], red[rt][q].lanes[lane][i]);
        }
        const int row = row0 + int(g);
        if constexpr (FusedNoRotOut) {
            const auto & h = *static_cast<const FitqSlot *>(m.meta);
            const auto * sc = static_cast<const float *>(m.aux);
            const float s0 = __fmul_rn(h.unit, __ldg(sc + row));
            const float s1 = __fmul_rn(h.unit, __ldg(sc + row + 8));
            const int col = int(2u * t);
            if (tok_e_ok) {
                red[rt][0].out[col][g] = __fmul_rn(acc[0], s0);
                red[rt][0].out[col][g + 8u] = __fmul_rn(acc[2], s1);
            }
            if (tok_o_ok) {
                red[rt][0].out[col + 1][g] = __fmul_rn(acc[1], s0);
                red[rt][0].out[col + 1][g + 8u] = __fmul_rn(acc[3], s1);
            }
        } else {
            auto * dst = accum + size_t(split) * size_t(tokens) * size_t(m.rows);
            if (tok_e_ok) {
                dst[size_t(tok_e) * size_t(m.rows) + row] = acc[0];
                dst[size_t(tok_e) * size_t(m.rows) + row + 8] = acc[2];
            }
            if (tok_o_ok) {
                dst[size_t(tok_o) * size_t(m.rows) + row] = acc[1];
                dst[size_t(tok_o) * size_t(m.rows) + row + 8] = acc[3];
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
            store_out(out, size_t(token0 + c0) * size_t(m.rows) + size_t(r), red[rt][0].out[c0][lane], mode);
            if (c0 + 4 < n_tok) {
                store_out(out, size_t(token0 + c0 + 4) * size_t(m.rows) + size_t(r),
                          red[rt][0].out[c0 + 4][lane], mode);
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

    const auto & h = *static_cast<const FitqSlot *>(m.meta);
    const bool has_rot_out = h.rot_out_log2 != 0u;
    const float gain = has_rot_out ? kV2Gain128 : 1.f;
    const int r0 = block_row0 + (int(lane) << 2);
    const float4 sc = *reinterpret_cast<const float4 *>(static_cast<const float *>(m.aux) + r0);

    const int c_iters = (tok_count + 7) >> 3;
    for (int it = 0; it < c_iters; ++it) {
        const int c = (it << 3) + int(warp);
        if (c >= tok_count) break;
        const float4 d4 = *reinterpret_cast<const float4 *>(smem.dots + c * kV2PrefillSmemStride + (int(lane) << 2));
        float v[4];
        v2_finish_block128(h, d4, sc, has_rot_out, gain, r0, int(lane), v);
        v2_store_dense_out4(out, size_t(token0 + c) * size_t(m.rows) + size_t(r0), v, mode);
    }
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
                   void * out, A8OutMode mode, cudaStream_t s) {
    if (tokens <= 0) return;
    if (m.rows <= 0 || (m.rows & 127) != 0 || m.cols <= 0 || (m.cols & 127) != 0)
        throw std::invalid_argument("FITQ2 mma: rows and cols must be positive multiples of 128");
    if (splits <= 0) throw std::invalid_argument("FITQ2 mma: splits must be positive");
    require_v2_s8("FITQ2 mma");
    if (tile == 8) {
        const int gy = (tokens + 7) / 8;
        if (gy > kMaxGridY) throw std::invalid_argument("FITQ2 mma8: token batch exceeds gridDim.y");
        const dim3 grid(m.rows >> 5, gy, splits);
        if (splits == 1 && (m.layout >> 8) == 0u && !accum) {
            if (!out || !m.meta || !m.aux) throw std::invalid_argument("FITQ2 mma8: fused out/meta/aux must be non-null");
            tqllm_dev::prefer_l1(reinterpret_cast<const void *>(fitq2_mma8_k<Code, true>), 256);
            fitq2_mma8_k<Code, true><<<grid, 256, 0, s>>>(m, act, tokens, nullptr, out, mode);
        } else {
            if (!accum) throw std::invalid_argument("FITQ2 mma8: accum must be non-null");
            tqllm_dev::prefer_l1(reinterpret_cast<const void *>(fitq2_mma8_k<Code, false>), 256);
            fitq2_mma8_k<Code, false><<<grid, 256, 0, s>>>(m, act, tokens, accum, nullptr, mode);
        }
    } else if (tile == 32 && splits == 1) {
        if (!out) throw std::invalid_argument("FITQ2 mma32: out must be non-null");
        const int gy = m.rows >> 7;
        if (gy > kMaxGridY) throw std::invalid_argument("FITQ2 mma32: row count exceeds gridDim.y");
        constexpr size_t kWideSmem = sizeof(V2Prefill128Smem);
        if (v2_use_dense_wide128(tokens, tqllm::has_mma_m16n8()) && tqllm_dev::smem_optin() >= kWideSmem) {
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
