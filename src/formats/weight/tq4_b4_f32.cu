#include "tq4_matvec.cuh"  // split from tq4.cu: one instantiation set per file (build parallelism)

namespace tqllm_cuda {
TQ4_NCOL_HIGH(extern, float, 4);  // tq4_b4_f32_c5.cu
void tq4_matvec(const uint8_t * w4, const __half * sc, const __half * xh, float * y, int rows, int k, int ncols,
                cudaStream_t s) {
    tq4_launch(w4, sc, xh, y, rows, k, ncols, s);
}
}  // namespace tqllm_cuda
