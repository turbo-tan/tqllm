#include "fitq_matvec.cuh"

namespace tqllm::fitq {
void mma_t2p5(const Mat & m, A8Act a, int n, int tile, int splits, int * out, cudaStream_t s) {
    launch_mma<1>(m, a, n, tile, splits, out, s);
}
}
