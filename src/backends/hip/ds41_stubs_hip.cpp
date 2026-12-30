// Unavailable stubs for sm_80+ CUDA-only tensor-core and cp.async DeepSeek-V4.1 MQA accelerators on AMD ROCm/HIP.
// Every optional accelerator returns false so the host falls back to the native wave32 SIMT / hipBLAS / FITQ 2.0 path.
#include "ds41_kernels.cuh"

namespace tqllm_cuda {

// ---- ds41_attn_mqa_tc.cu / ds41_attn_mqa_pack4.cu (sm_80+ FP16 MMA & cp.async MQA) ----
bool ds41_dequant_ckv_fp4_to_f16(const void *, __half *, int, int, int, cudaStream_t) { return false; }

bool ds41_sparse_attn_mqa_tc(const float *, const float *, const void *, const void *,
                             const int *, const int *, float *, int, int, int, int, int, int,
                             float, bool, int, cudaStream_t, bool, bool, bool, const __half *) {
    return false;
}

bool ds41_sparse_attn_mqa_tc_f16_fp8(const float *, const float *, const void *, const void *,
                                     const __half *, const int *, const int *, __half *, const float *,
                                     int, int, int, int, int, int, int, float, bool, int, cudaStream_t, bool, bool) {
    return false;
}

bool ds41_sparse_attn_mqa_tc_split(const float *, const float *, const void *, const void *,
                                   const int *, const int *, float *, float *, int, int, int, int, int, int,
                                   float, bool, int, cudaStream_t, bool, bool, const int *, int) {
    return false;
}

bool ds41_sparse_attn_mqa_pack4(const float *, const float *, const void *, const void *,
                                const int *, const int *, float *, int, int, int, int, int, int,
                                float, bool, int, cudaStream_t, bool, bool) {
    return false;
}

}  // namespace tqllm_cuda
