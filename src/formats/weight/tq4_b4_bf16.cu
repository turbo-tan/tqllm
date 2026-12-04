#include "tq4_matvec.cuh"  // split from tq4.cu: one instantiation set per file (build parallelism)

namespace tqllm_cuda {
TQ4_NCOL_HIGH(extern, __nv_bfloat16, 4);  // tq4_b4_bf16_c5.cu
void tq4_matvec_bf16_ld(const uint8_t * w4, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                        int ncols, int ldy, cudaStream_t s) {
    tq4_launch(w4, sc, xh, y, rows, k, ncols, s, ldy);
}
void tq4_matvec_variant(const uint8_t * w4, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                        int ncols, int v, cudaStream_t s) {
    tq4_launch_v(w4, sc, xh, y, rows, k, ncols, v, s);
}
void tq4_matvec_bf16(const uint8_t * w4, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                     int ncols, cudaStream_t s) {
    tq4_launch(w4, sc, xh, y, rows, k, ncols, s);
}
}  // namespace tqllm_cuda
