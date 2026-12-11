#pragma once

#include "common.cuh"
#include "device_caps.hpp"
#include "fitq_kernels.cuh"

namespace tqllm::fitq {

// Decode / small-batch MMA kernel for packed trellis codes (0..6).
// 256 threads = 2 row-tiles (32 output rows) x 4 K-warps per CTA for high SM occupancy.
// Uses WarpTileDecoder<Code> so tile fetches are coalesced and all bit offsets/multipliers are loop-invariant.
template<int Code, bool AlignedK>
__global__ void __launch_bounds__(256) fitq_mma8_k(Mat m, A8Act act, int tokens, int * accum) {
    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const uint32_t rt = warp >> 2, kp = warp & 3u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    const int row0 = int(blockIdx.x * 32u + rt * 16u);
    const int token0 = int(blockIdx.y * 8u);
    const int stride = act_stride(m.cols);
    const int words = stride >> 2, steps = stride >> 5;
    const int splits = int(gridDim.z), split = int(blockIdx.z);
    const auto * x = reinterpret_cast<const uint32_t *>(act.q);

    int sums[4] = {};
    const WarpTileDecoder<Code> dec(lane);
    const uint32_t nt = uint32_t(m.rows) >> 4;
    const uint32_t kt_total = uint32_t(m.cols) >> 4;
    constexpr uint32_t tw = uint32_t(tile_words<Code>);
    const uint32_t * w_base = static_cast<const uint32_t *>(m.p);
    const int k0 = steps * split / splits;
    const int k1 = steps * (split + 1) / splits;
    const int tok = token0 + int(g);
    const bool tok_ok = tok < tokens;
    const uint32_t * x_row = tok_ok ? (x + size_t(tok) * words + t) : nullptr;
    const size_t k_tile_stride = size_t(nt) * tw;
    const uint32_t row_tile = uint32_t(min(row0, m.rows - 16)) >> 4;

    const int total_k = k1 - k0;
    const int full_k = total_k >> 2;
    for (int it = 0; it < full_k; ++it) {
        const int k = k0 + (it << 2) + int(kp);
        const uint32_t kt0 = uint32_t(k) << 1;
        const uint32_t * tile0 = w_base + (size_t(kt0) * nt + row_tile) * tw;
        uint32_t a0, a1, a2, a3;
        dec.decode_tile(tile0, lane, a0, a1);
        if constexpr (AlignedK) {
            dec.decode_tile(tile0 + k_tile_stride, lane, a2, a3);
        } else {
            const bool has_hi = kt0 + 1u < kt_total;
            dec.decode_tile(has_hi ? (tile0 + k_tile_stride) : tile0, lane, a2, a3);
            if (!has_hi) { a2 = 0u; a3 = 0u; }
        }
        const uint32_t b0 = tok_ok ? __ldg(x_row + (k << 3)) : 0u;
        const uint32_t b1 = tok_ok ? __ldg(x_row + (k << 3) + 4) : 0u;
        tqllm_dev::mma_s8(sums, a0, a1, a2, a3, b0, b1);
    }
    if (total_k & 3) {
        const int k = k0 + (full_k << 2) + int(kp);
        const bool ok = k < k1;
        const int sk = ok ? k : k0;
        const uint32_t kt0 = uint32_t(sk) << 1;
        const uint32_t * tile0 = w_base + (size_t(kt0) * nt + row_tile) * tw;
        uint32_t a0, a1, a2, a3;
        dec.decode_tile(tile0, lane, a0, a1);
        if constexpr (AlignedK) {
            dec.decode_tile(tile0 + k_tile_stride, lane, a2, a3);
        } else {
            const bool has_hi = kt0 + 1u < kt_total;
            dec.decode_tile(has_hi ? (tile0 + k_tile_stride) : tile0, lane, a2, a3);
            if (!has_hi) { a2 = 0u; a3 = 0u; }
        }
        const uint32_t b0 = (ok && tok_ok) ? __ldg(x_row + (sk << 3)) : 0u;
        const uint32_t b1 = (ok && tok_ok) ? __ldg(x_row + (sk << 3) + 4) : 0u;
        tqllm_dev::mma_s8(sums, a0, a1, a2, a3, b0, b1);
    }

    __shared__ int red[2][4][32][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) red[rt][kp][lane][i] = sums[i];
    __syncthreads();

    if (kp == 0u && row0 < m.rows) {
        #pragma unroll
        for (int q = 1; q < 4; ++q) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) sums[i] += red[rt][q][lane][i];
        }
        auto * dst = accum + size_t(split) * tokens * m.rows;
        const int row = row0 + int(g);
        const int token = token0 + int(2u * t);
        if (token < tokens) {
            dst[size_t(token) * m.rows + row] = sums[0];
            dst[size_t(token) * m.rows + row + 8] = sums[2];
        }
        if (token + 1 < tokens) {
            dst[size_t(token + 1) * m.rows + row] = sums[1];
            dst[size_t(token + 1) * m.rows + row + 8] = sums[3];
        }
    }
}

// A is a 16-row output tile; columns of B and C are tokens. Reuse A's decoded
// registers across all four token groups in the 32-token tile.
template<int Code, int Tokens, bool AlignedK>
__global__ void fitq_mma_k(Mat m, A8Act act, int tokens, int * accum) {
    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const int row0 = int(blockIdx.x * 64u + (uint32_t(threadIdx.x) >> 5) * 16u);
    if (row0 >= m.rows) return;
    const int row = row0 + int(g);
    const int token0 = int(blockIdx.y) * Tokens, stride = act_stride(m.cols);
    const int words = stride >> 2, steps = stride >> 5;
    const int splits = int(gridDim.z), split = int(blockIdx.z);
    const auto * x = reinterpret_cast<const uint32_t *>(act.q);
    int sums[Tokens / 8][4] = {};

    const int k0 = steps * split / splits;
    const int k1 = steps * (split + 1) / splits;

    if constexpr (Code == 7) {
        const auto * w = static_cast<const uint32_t *>(m.p);
        const size_t w_stride = size_t(m.cols) >> 2;
        const bool r0_ok = row < m.rows, r8_ok = row + 8 < m.rows;
        for (int k = k0; k < k1; ++k) {
            const int col = (k << 5) + int(4u * t);
            const size_t c4 = size_t(col) >> 2;
            const uint32_t a0 = (r0_ok && (AlignedK || col < m.cols)) ? (__ldg(w + size_t(row) * w_stride + c4) ^ 0x80808080u) : 0u;
            const uint32_t a1 = (r8_ok && (AlignedK || col < m.cols)) ? (__ldg(w + size_t(row + 8) * w_stride + c4) ^ 0x80808080u) : 0u;
            const uint32_t a2 = (r0_ok && (AlignedK || col + 16 < m.cols)) ? (__ldg(w + size_t(row) * w_stride + c4 + 4) ^ 0x80808080u) : 0u;
            const uint32_t a3 = (r8_ok && (AlignedK || col + 16 < m.cols)) ? (__ldg(w + size_t(row + 8) * w_stride + c4 + 4) ^ 0x80808080u) : 0u;
            #pragma unroll
            for (int j = 0; j < Tokens / 8; ++j) {
                const int token = token0 + 8 * j + int(g);
                const size_t addr = size_t(token) * words + c4;
                const uint32_t b0 = token < tokens ? __ldg(x + addr) : 0u;
                const uint32_t b1 = token < tokens ? __ldg(x + addr + 4) : 0u;
                tqllm_dev::mma_s8(sums[j], a0, a1, a2, a3, b0, b1);
            }
        }
    } else {
        const WarpTileDecoder<Code> dec(lane);
        const uint32_t nt = uint32_t(m.rows) >> 4;
        const uint32_t kt_total = uint32_t(m.cols) >> 4;
        constexpr uint32_t tw = uint32_t(tile_words<Code>);
        const uint32_t * w_base = static_cast<const uint32_t *>(m.p);
        const size_t k_tile_stride = size_t(nt) * tw;
        const uint32_t row_tile = uint32_t(row0) >> 4;

        for (int k = k0; k < k1; ++k) {
            const uint32_t kt0 = uint32_t(k) << 1;
            const uint32_t * tile0 = w_base + (size_t(kt0) * nt + row_tile) * tw;
            uint32_t a0, a1, a2 = 0u, a3 = 0u;
            dec.decode_tile(tile0, lane, a0, a1);
            if constexpr (AlignedK) {
                dec.decode_tile(tile0 + k_tile_stride, lane, a2, a3);
            } else {
                if (kt0 + 1u < kt_total) dec.decode_tile(tile0 + k_tile_stride, lane, a2, a3);
            }
            const size_t c4 = size_t(k << 3) + t;
            #pragma unroll
            for (int j = 0; j < Tokens / 8; ++j) {
                const int token = token0 + 8 * j + int(g);
                const size_t addr = size_t(token) * words + c4;
                const uint32_t b0 = token < tokens ? __ldg(x + addr) : 0u;
                const uint32_t b1 = token < tokens ? __ldg(x + addr + 4) : 0u;
                tqllm_dev::mma_s8(sums[j], a0, a1, a2, a3, b0, b1);
            }
        }
    }

    auto * dst = accum + size_t(split) * tokens * m.rows;
    #pragma unroll
    for (int j = 0; j < Tokens / 8; ++j) {
        const int token = token0 + 8 * j + int(2u * t);
        if (token < tokens) {
            if (Code != 7 || row < m.rows) dst[size_t(token) * m.rows + row] = sums[j][0];
            if (Code != 7 || row + 8 < m.rows) dst[size_t(token) * m.rows + row + 8] = sums[j][2];
        }
        if (token + 1 < tokens) {
            if (Code != 7 || row < m.rows) dst[size_t(token + 1) * m.rows + row] = sums[j][1];
            if (Code != 7 || row + 8 < m.rows) dst[size_t(token + 1) * m.rows + row + 8] = sums[j][3];
        }
    }
}

template<int Code>
void launch_mma(const Mat & m, A8Act act, int tokens, int tile, int splits, int * accum, cudaStream_t s) {
    tqllm::require_mma("FITQ mma");
    const bool aligned_k = (m.cols & 31) == 0;
    if constexpr (Code < 7) {
        if (tile == 8) {
            const dim3 grid((m.rows + 31) / 32, (tokens + 7) / 8, splits);
            if (aligned_k) fitq_mma8_k<Code, true><<<grid, 256, 0, s>>>(m, act, tokens, accum);
            else fitq_mma8_k<Code, false><<<grid, 256, 0, s>>>(m, act, tokens, accum);
        } else {
            const dim3 grid((m.rows + 63) / 64, (tokens + 31) / 32, splits);
            if (aligned_k) fitq_mma_k<Code, 32, true><<<grid, 128, 0, s>>>(m, act, tokens, accum);
            else fitq_mma_k<Code, 32, false><<<grid, 128, 0, s>>>(m, act, tokens, accum);
        }
    } else {
        const dim3 grid((m.rows + 63) / 64, (tokens + tile - 1) / tile, splits);
        if (tile == 8) {
            if (aligned_k) fitq_mma_k<7, 8, true><<<grid, 128, 0, s>>>(m, act, tokens, accum);
            else fitq_mma_k<7, 8, false><<<grid, 128, 0, s>>>(m, act, tokens, accum);
        } else {
            if (aligned_k) fitq_mma_k<7, 32, true><<<grid, 128, 0, s>>>(m, act, tokens, accum);
            else fitq_mma_k<7, 32, false><<<grid, 128, 0, s>>>(m, act, tokens, accum);
        }
    }
    check_cuda(cudaGetLastError());
}

} // namespace tqllm::fitq
