#include "fitq2_matvec.cuh"

namespace tqllm::fitq {
void v2_mma_fq6(const Mat & m, A8Act a, int n, int tile, int splits, float * accum,
                void * out, A8OutMode mode, cudaStream_t s) {
    launch_v2_mma<kFitqCodeFq6>(m, a, n, tile, splits, accum, out, mode, s);
}
} // namespace tqllm::fitq
