#include "qwen4exp_gemv.cuh"  // split from qwen4exp.cu: the row-block GEMV launchers of R = 2 and 1, the bf16-input R = 8 one, and the bf16-input chunk GEMV (its tiles are theirs)

#include <algorithm>
#include <stdexcept>

namespace tqllm_cuda {
TQ_GEMV_ALL_T_(, TQ_GEMV_FEW_T, 2);
TQ_GEMV_ALL_T_(, TQ_GEMV_SEG_T, 2);
TQ_GEMV_BX(2);
TQ_GEMV_INJ(2);
TQ_GEMV_BX(1);
TQ_GEMV_INJ(1);
TQ_GEMV_BX(8);

// fn_gemv_bf16_chunk with x from fn_round_bf16: same bits; 8 x 8 tiles (0.66 vs 0.79 ms for the 16 x 8 fp32-input kernel
// on the router's 512 x 2560 x 2048 tokens, RTX 3090)
void fn_gemv_bf16_chunk_bx(const __nv_bfloat16 * w, const __nv_bfloat16 * x, float * y, int rows, int cols, int tokens, int64_t ldy, cudaStream_t s) {
    if (rows <= 0 || cols <= 0 || cols % 8 || tokens <= 0 || ldy < rows || !w || !x || !y) throw std::invalid_argument("Flash-Next bf16 chunk gemv: invalid shape or pointer");
    if (!(rows <= 16 || (rows <= 1024 && cols >= 1024))) throw std::invalid_argument("Flash-Next bf16 chunk gemv: rows take the warp-per-row path");
    const int thr = std::min(256, std::max(32, (cols / 8 / 4 + 31) / 32 * 32));
    constexpr int T = 8;
    const unsigned tiles = unsigned((tokens + T - 1) / T);
    if (rows >= 8) fn_gemv_bf16x_tiles_k<8, T><<<dim3(unsigned((rows + 7) / 8), tiles), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy);
    else fn_gemv_bf16x_tiles_k<1, T><<<dim3(unsigned(rows), tiles), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy);
}
}  // namespace tqllm_cuda
