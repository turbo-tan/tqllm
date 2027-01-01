#include "fitq2_matvec.cuh"

namespace tqllm::fitq {
void v2_mma_fq0p5(const Mat & m, A8Act a, int n, int tile, int splits, float * accum,
                  void * out, A8OutMode mode, cudaStream_t s, const V2DenseSlices * slices) {
    launch_v2_mma<kFitqCodeFq0p5>(m, a, n, tile, splits, accum, out, mode, s, slices);
}
void v2_mma_fq0p75(const Mat & m, A8Act a, int n, int tile, int splits, float * accum,
                   void * out, A8OutMode mode, cudaStream_t s, const V2DenseSlices * slices) {
    launch_v2_mma<kFitqCodeFq0p75>(m, a, n, tile, splits, accum, out, mode, s, slices);
}
void v2_mma_fq1(const Mat & m, A8Act a, int n, int tile, int splits, float * accum,
                void * out, A8OutMode mode, cudaStream_t s, const V2DenseSlices * slices) {
    launch_v2_mma<kFitqCodeFq1>(m, a, n, tile, splits, accum, out, mode, s, slices);
}
void v2_mma_fq1p25(const Mat & m, A8Act a, int n, int tile, int splits, float * accum,
                   void * out, A8OutMode mode, cudaStream_t s, const V2DenseSlices * slices) {
    launch_v2_mma<kFitqCodeFq1p25>(m, a, n, tile, splits, accum, out, mode, s, slices);
}
} // namespace tqllm::fitq
