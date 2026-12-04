#include "tq4_matvec.cuh"  // split from tq4.cu: one instantiation set per file (build parallelism)

namespace tqllm_cuda {
void tq4b3_matvec(const uint8_t * w3, const __half * sc, const __half * xh, float * y, int rows, int k, int ncols,
                cudaStream_t s) {
    tq4_launch_v<float, 3>(w3, sc, xh, y, rows, k, ncols, 0, s);
}
}  // namespace tqllm_cuda
