// Native AMD ROCm/HIP wave32 dense FITQ 2.0 kernels for low-bit codes (fq0p5..fq2p5).
#include "fitq2_hip.cuh"

namespace tqllm::fitq {

#define TQLLM_HIP_FITQ2_DENSE(fn, code)                                                              \
    void fn(const Mat & m, A8Act act, int tokens, int tile, int splits, float * accum,               \
            void * out, A8OutMode mode, cudaStream_t s, const V2DenseSlices * slices) {              \
        hip_detail::launch_v2_dense_hip<code>(m, act, tokens, tile, splits, accum, out, mode, s, slices); \
    }

TQLLM_HIP_FITQ2_DENSE(v2_mma_fq0p5,  kFitqCodeFq0p5)
TQLLM_HIP_FITQ2_DENSE(v2_mma_fq0p75, kFitqCodeFq0p75)
TQLLM_HIP_FITQ2_DENSE(v2_mma_fq1,    kFitqCodeFq1)
TQLLM_HIP_FITQ2_DENSE(v2_mma_fq1p25, kFitqCodeFq1p25)
TQLLM_HIP_FITQ2_DENSE(v2_mma_fq1p5,  kFitqCodeFq1p5)
TQLLM_HIP_FITQ2_DENSE(v2_mma_fq1p75, kFitqCodeFq1p75)
TQLLM_HIP_FITQ2_DENSE(v2_mma_fq2,    kFitqCodeFq2)
TQLLM_HIP_FITQ2_DENSE(v2_mma_fq2p5,  kFitqCodeFq2p5)

#undef TQLLM_HIP_FITQ2_DENSE

}  // namespace tqllm::fitq
