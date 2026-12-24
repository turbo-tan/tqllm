#include "fitq2_matvec.cuh"

namespace tqllm::fitq {
void v2_mma_fq3p5(const Mat & m, A8Act a, int n, int tile, int splits, float * out, cudaStream_t s) {
    launch_v2_mma<3>(m, a, n, tile, splits, out, s);
}
} // namespace tqllm::fitq
