#include "qwen4exp_gemv.cuh"  // split from qwen4exp.cu: the prefill chunk GEMV and the row-block launchers whose tiles it shares (R 16 x T 4, 8; R 8 x T 8)

#include <algorithm>
#include <stdexcept>

namespace tqllm_cuda {
TQ_GEMV_FEW_SEG_T(16, 4);
TQ_GEMV_FEW_SEG_T(16, 8);
TQ_GEMV_FEW_T(8, 8);

void fn_gemv_bf16_chunk(const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols, int tokens, int64_t ldy, cudaStream_t s) {
    if (rows <= 0 || cols <= 0 || cols % 8 || tokens <= 0 || ldy < rows || !w || !x || !y) throw std::invalid_argument("Flash-Next bf16 chunk gemv: invalid shape or pointer");
    if (!(rows <= 16 || (rows <= 1024 && cols >= 1024))) throw std::invalid_argument("Flash-Next bf16 chunk gemv: rows take the warp-per-row path");
    const int thr = std::min(256, std::max(32, (cols / 8 / 4 + 31) / 32 * 32));
    // Each (row, token) sum depends only on the thread count and the columns per thread, not on the R x T tile, so the
    // tile is free to choose (same bits): 8 (8 x 8), 16 (16 x 8, default: 0.47 vs 0.56 ms per 2K-token call, same output hash), 164 (16 x 4), 32 (32 x 2:
    // measured slower, the weight rows are re-read per 2-token tile).
    constexpr int tile = 16;  // router GEMV tile (8 / 16 / 32 give the same output bits; 16 fastest)
    if (rows >= 32 && tile == 32) {
        constexpr int R = 32, T = 2;
        fn_gemv_bf16_tiles_k<R, T><<<dim3(unsigned((rows + R - 1) / R), unsigned((tokens + T - 1) / T)), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy);
        return;
    }
    if (rows >= 16 && tile == 16) {
        constexpr int R = 16, T = 8;
        fn_gemv_bf16_tiles_k<R, T><<<dim3(unsigned((rows + R - 1) / R), unsigned((tokens + T - 1) / T)), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy);
        return;
    }
    if (rows >= 16 && tile == 164) {
        constexpr int R = 16, T = 4;
        fn_gemv_bf16_tiles_k<R, T><<<dim3(unsigned((rows + R - 1) / R), unsigned((tokens + T - 1) / T)), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy);
        return;
    }
    constexpr int T = 8;
    const unsigned tiles = unsigned((tokens + T - 1) / T);
    if (rows >= 8) fn_gemv_bf16_tiles_k<8, T><<<dim3(unsigned((rows + 7) / 8), tiles), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy);
    else fn_gemv_bf16_tiles_k<1, T><<<dim3(unsigned(rows), tiles), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy);
}
}  // namespace tqllm_cuda
