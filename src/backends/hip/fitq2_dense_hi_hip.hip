// Native AMD ROCm/HIP wave32 dense FITQ 2.0 kernels for mid/high-bit codes (fq3..fq6).
#include "fitq2_hip.cuh"

namespace tqllm::fitq {

#define TQLLM_HIP_FITQ2_DENSE(fn, code)                                                              \
    void fn(const Mat & m, A8Act act, int tokens, int tile, int splits, float * accum,               \
            void * out, A8OutMode mode, cudaStream_t s, const V2DenseSlices * slices) {              \
        hip_detail::launch_v2_dense_hip<code>(m, act, tokens, tile, splits, accum, out, mode, s, slices); \
    }

TQLLM_HIP_FITQ2_DENSE(v2_mma_fq3,   kFitqCodeFq3)
TQLLM_HIP_FITQ2_DENSE(v2_mma_fq3p5, kFitqCodeFq3p5)
TQLLM_HIP_FITQ2_DENSE(v2_mma_fq4,   kFitqCodeFq4)
TQLLM_HIP_FITQ2_DENSE(v2_mma_fq4p5, kFitqCodeFq4p5)
TQLLM_HIP_FITQ2_DENSE(v2_mma_fq5,   kFitqCodeFq5)
TQLLM_HIP_FITQ2_DENSE(v2_mma_fq5p5, kFitqCodeFq5p5)
TQLLM_HIP_FITQ2_DENSE(v2_mma_fq6,   kFitqCodeFq6)

#undef TQLLM_HIP_FITQ2_DENSE

}  // namespace tqllm::fitq
