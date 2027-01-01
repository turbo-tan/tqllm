#pragma once
// Internal native AMD ROCm/HIP wave32 fast path for tall-skinny TN FP32 SGEMM (called by blas_hip.cpp).
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif

#include <cuda_runtime.h>
#include <hipblas/hipblas.h>

#include <optional>

namespace tqllm_hip_blas {

// Launches a deterministic wave32 TN FP32 SGEMM when (transa, transb, m, n, k) falls in the
// tall-skinny / small-output regime where ROCm rocBLAS under-saturates CUs on RDNA3/RDNA4.
// Returns std::nullopt when the call should fall through to hipblasSgemm.
// Preconditions:
//   - Caller has already selected the handle's HIP device.
//   - `stream` is already PTDS-normalized for the handle.
//   - `alpha` and `beta` are host pointers (tqllm handles always use HIPBLAS_POINTER_MODE_HOST).
std::optional<hipblasStatus_t> try_tn_sgemm(
    cudaStream_t stream, hipblasOperation_t transa, hipblasOperation_t transb,
    int m, int n, int k, const float * alpha,
    const float * A, int lda, const float * B, int ldb,
    const float * beta, float * C, int ldc) noexcept;

}  // namespace tqllm_hip_blas
