#include "fitq2_matvec.cuh"

namespace tqllm::fitq {
void v2_mma_fq6(const Mat & m, A8Act a, int n, int tile, int splits, float * out, cudaStream_t s) {
    launch_v2_mma<kFitqCodeFq6>(m, a, n, tile, splits, out, s);
}
} // namespace tqllm::fitq
