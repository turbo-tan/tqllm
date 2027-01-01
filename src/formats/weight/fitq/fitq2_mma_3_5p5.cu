#include "fitq2_matvec.cuh"

namespace tqllm::fitq {
void v2_mma_fq3(const Mat & m, A8Act a, int n, int tile, int splits, float * accum,
                void * out, A8OutMode mode, cudaStream_t s, const V2DenseSlices * slices) {
    launch_v2_mma<kFitqCodeFq3>(m, a, n, tile, splits, accum, out, mode, s, slices);
}
void v2_mma_fq4(const Mat & m, A8Act a, int n, int tile, int splits, float * accum,
                void * out, A8OutMode mode, cudaStream_t s, const V2DenseSlices * slices) {
    launch_v2_mma<kFitqCodeFq4>(m, a, n, tile, splits, accum, out, mode, s, slices);
}
void v2_mma_fq4p5(const Mat & m, A8Act a, int n, int tile, int splits, float * accum,
                  void * out, A8OutMode mode, cudaStream_t s, const V2DenseSlices * slices) {
    launch_v2_mma<kFitqCodeFq4p5>(m, a, n, tile, splits, accum, out, mode, s, slices);
}
void v2_mma_fq5p5(const Mat & m, A8Act a, int n, int tile, int splits, float * accum,
                  void * out, A8OutMode mode, cudaStream_t s, const V2DenseSlices * slices) {
    launch_v2_mma<kFitqCodeFq5p5>(m, a, n, tile, splits, accum, out, mode, s, slices);
}
} // namespace tqllm::fitq
