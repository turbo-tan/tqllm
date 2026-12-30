// Unavailable stub for sm_80+ CUDA-only cp.async pack4 DeepSeek-V4.1 MQA accelerator on AMD ROCm/HIP.
// Returns false so non-FP4 callers fall back to the native wave32 SIMT MQA path (FP4 uses ds41_attn_mqa_hip.hip).
#include "ds41_kernels.cuh"

namespace tqllm_cuda {

bool ds41_sparse_attn_mqa_pack4(const float *, const float *, const void *, const void *,
                                const int *, const int *, float *, int, int, int, int, int, int,
                                float, bool, int, cudaStream_t, bool, bool) {
    return false;
}

}  // namespace tqllm_cuda
