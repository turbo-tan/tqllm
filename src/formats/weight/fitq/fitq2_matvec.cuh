#pragma once

#include "fitq2_kernels.cuh"

#include <stdexcept>

namespace tqllm::fitq {

// Decode / small-batch Block-128 MMA kernel for FITQ 2.0 (fq3p5/fq5/fq6).
// 256 threads = 2 row-tiles (32 output rows) x 4 K-warps per CTA; each K-warp owns whole 128-blocks.
template<int Code>
__global__ void __launch_bounds__(256) fitq2_mma8_k(Mat m, A8Act act, int tokens, float * __restrict__ accum) {
    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const uint32_t rt = warp >> 2, kp = warp & 3u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    const int row0 = int(blockIdx.x * 32u + rt * 16u);
    const int token0 = int(blockIdx.y * 8u);
    const int nb = m.cols >> 7;
    const int words = m.cols >> 2;
    const int splits = int(gridDim.z), split = int(blockIdx.z);
    const int b0 = int(int64_t(nb) * split / splits);
    const int b1 = int(int64_t(nb) * (split + 1) / splits);

    const WarpTileDecoder<Code> dec(lane);
    const uint32_t nt = uint32_t(m.rows) >> 4;
    const uint32_t * w_base = static_cast<const uint32_t *>(m.p);
    const uint32_t row_tile = uint32_t(row0) >> 4;
    const auto * x_base = reinterpret_cast<const uint32_t *>(act.q);

    const int tok_in = token0 + int(g);
    const int x_tok[1] = {tok_in < tokens ? tok_in : -1};
    const int tok_e = token0 + int(2u * t);
    const bool tok_e_ok = tok_e < tokens;
    const int tok_o = tok_e + 1;
    const bool tok_o_ok = tok_o < tokens;

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int b = b0 + int(kp); b < b1; b += 4) {
        int dot[1][4] = {{0, 0, 0, 0}};
        v2_mma_block128<Code, 1>(dec, w_base, nt, row_tile, b, lane, x_base, words, x_tok, 8, dot);
        v2_fold_block128<Code>(acc, dot[0], act, nb, b, tok_e, tok_e_ok, tok_o, tok_o_ok);
    }

    __shared__ float red[2][4][32][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) red[rt][kp][lane][i] = acc[i];
    __syncthreads();

    if (kp == 0u) {
        #pragma unroll
        for (int q = 1; q < 4; ++q) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = __fadd_rn(acc[i], red[rt][q][lane][i]);
        }
        auto * dst = accum + size_t(split) * size_t(tokens) * size_t(m.rows);
        const int row = row0 + int(g);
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

// Prefill Block-128 MMA kernel (32 tokens per tile, 64 output rows per CTA).
// blockIdx.x = token tile, blockIdx.y = row block so all token tiles of a 64-row slab share L2 weight tiles.
template<int Code>
__global__ void __launch_bounds__(128) fitq2_mma32_k(Mat m, A8Act act, int tokens, float * __restrict__ accum) {
    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const int token0 = int(blockIdx.x) * 32;
    const int row0 = int(blockIdx.y * 64u + (uint32_t(threadIdx.x) >> 5) * 16u);
    const int tok_count = min(32, tokens - token0);

    const int nb = m.cols >> 7;
    const int words = m.cols >> 2;
    const int splits = int(gridDim.z), split = int(blockIdx.z);
    const int b0 = int(int64_t(nb) * split / splits);
    const int b1 = int(int64_t(nb) * (split + 1) / splits);

    const WarpTileDecoder<Code> dec(lane);
    const uint32_t nt = uint32_t(m.rows) >> 4;
    const uint32_t * w_base = static_cast<const uint32_t *>(m.p);
    const uint32_t row_tile = uint32_t(row0) >> 4;
    const auto * x_base = reinterpret_cast<const uint32_t *>(act.q);

    int x_tok[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int tok = token0 + 8 * j + int(g);
        x_tok[j] = tok < tokens ? tok : -1;
    }

    float acc[4][4] = {};
    for (int b = b0; b < b1; ++b) {
        int dot[4][4] = {};
        v2_mma_block128<Code, 4>(dec, w_base, nt, row_tile, b, lane, x_base, words, x_tok, tok_count, dot);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j == 0 || (j << 3) < tok_count) {
                const int tok_e = token0 + 8 * j + int(2u * t);
                v2_fold_block128<Code>(acc[j], dot[j], act, nb, b, tok_e, tok_e < tokens, tok_e + 1, tok_e + 1 < tokens);
            }
        }
    }

    auto * dst = accum + size_t(split) * size_t(tokens) * size_t(m.rows);
    const int row = row0 + int(g);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j == 0 || (j << 3) < tok_count) {
            const int tok_e = token0 + 8 * j + int(2u * t);
            if (tok_e < tokens) {
                dst[size_t(tok_e) * size_t(m.rows) + row] = acc[j][0];
                dst[size_t(tok_e) * size_t(m.rows) + row + 8] = acc[j][2];
            }
            if (tok_e + 1 < tokens) {
                dst[size_t(tok_e + 1) * size_t(m.rows) + row] = acc[j][1];
                dst[size_t(tok_e + 1) * size_t(m.rows) + row + 8] = acc[j][3];
            }
        }
    }
}

template<int Code>
void launch_v2_mma(const Mat & m, A8Act act, int tokens, int tile, int splits, float * accum, cudaStream_t s) {
    if (tokens <= 0) return;
    if (splits <= 0) throw std::invalid_argument("FITQ2 mma: splits must be positive");
    require_v2_s8("FITQ2 mma");
    if (tile == 8) {
        tqllm_dev::prefer_l1(reinterpret_cast<const void *>(fitq2_mma8_k<Code>), 256);
        const int gy = (tokens + 7) / 8;
        if (gy > kMaxGridY) throw std::invalid_argument("FITQ2 mma8: token batch exceeds gridDim.y");
        const dim3 grid(m.rows >> 5, gy, splits);
        fitq2_mma8_k<Code><<<grid, 256, 0, s>>>(m, act, tokens, accum);
    } else {
        const int gy = m.rows >> 6;
        if (gy > kMaxGridY) throw std::invalid_argument("FITQ2 mma32: row count exceeds gridDim.y");
        const dim3 grid((tokens + 31) / 32, gy, splits);
        fitq2_mma32_k<Code><<<grid, 128, 0, s>>>(m, act, tokens, accum);
    }
    check_cuda(cudaGetLastError());
}

} // namespace tqllm::fitq
