#include "fitq2_matvec.cuh"

namespace tqllm::fitq {
void v2_mma_fq1p5(const Mat & m, A8Act a, int n, int tile, int splits, float * accum,
                  void * out, A8OutMode mode, cudaStream_t s, const V2DenseSlices * slices) {
    launch_v2_mma<kFitqCodeFq1p5>(m, a, n, tile, splits, accum, out, mode, s, slices);
}
void v2_mma_fq1p75(const Mat & m, A8Act a, int n, int tile, int splits, float * accum,
                   void * out, A8OutMode mode, cudaStream_t s, const V2DenseSlices * slices) {
    launch_v2_mma<kFitqCodeFq1p75>(m, a, n, tile, splits, accum, out, mode, s, slices);
}
void v2_mma_fq2(const Mat & m, A8Act a, int n, int tile, int splits, float * accum,
                void * out, A8OutMode mode, cudaStream_t s, const V2DenseSlices * slices) {
    launch_v2_mma<kFitqCodeFq2>(m, a, n, tile, splits, accum, out, mode, s, slices);
}
void v2_mma_fq2p5(const Mat & m, A8Act a, int n, int tile, int splits, float * accum,
                  void * out, A8OutMode mode, cudaStream_t s, const V2DenseSlices * slices) {
    launch_v2_mma<kFitqCodeFq2p5>(m, a, n, tile, splits, accum, out, mode, s, slices);
}
} // namespace tqllm::fitq
