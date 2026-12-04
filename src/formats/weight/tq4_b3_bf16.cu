#include "tq4_matvec.cuh"  // split from tq4.cu: one instantiation set per file (build parallelism)

namespace tqllm_cuda {
void tq4b3_matvec_bf16_ld(const uint8_t * w3, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                        int ncols, int ldy, cudaStream_t s) {
    tq4_launch_v<__nv_bfloat16, 3>(w3, sc, xh, y, rows, k, ncols, 0, s, ldy);
}
void tq4b3_matvec_variant(const uint8_t * w3, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                          int ncols, int v, cudaStream_t s) {
    tq4_launch_v<__nv_bfloat16, 3>(w3, sc, xh, y, rows, k, ncols, v, s);
}
}  // namespace tqllm_cuda
