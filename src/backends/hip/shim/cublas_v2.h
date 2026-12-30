#pragma once
// Isolated BEFORE PRIVATE cuBLAS -> hipBLAS / hipBLASLt v2 spelling aliases for AMD ROCm/HIP targets.
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif

#include <cuda_runtime.h>
#include <hipblas/hipblas.h>

#include <cstddef>
#include <cstdint>

#if defined(__GNUC__) || defined(__clang__)
#define TQLLM_HIP_BLAS_API __attribute__((visibility("default")))
#else
#define TQLLM_HIP_BLAS_API
#endif

namespace tqllm_hip_blas {

struct Handle;

TQLLM_HIP_BLAS_API hipblasStatus_t create(Handle ** out);
TQLLM_HIP_BLAS_API hipblasStatus_t destroy(Handle * h);
TQLLM_HIP_BLAS_API hipblasStatus_t set_stream(Handle * h, cudaStream_t s);
TQLLM_HIP_BLAS_API hipblasStatus_t set_workspace(Handle * h, void * workspace, size_t bytes);
TQLLM_HIP_BLAS_API hipblasStatus_t sgemm(Handle * h, hipblasOperation_t transa, hipblasOperation_t transb,
                                         int m, int n, int k, const float * alpha,
                                         const float * A, int lda, const float * B, int ldb,
                                         const float * beta, float * C, int ldc);
TQLLM_HIP_BLAS_API hipblasStatus_t gemm_ex(Handle * h, hipblasOperation_t transa, hipblasOperation_t transb,
                                           int m, int n, int k, const void * alpha,
                                           const void * A, hipDataType Atype, int lda,
                                           const void * B, hipDataType Btype, int ldb,
                                           const void * beta, void * C, hipDataType Ctype, int ldc,
                                           hipblasComputeType_t computeType, hipblasGemmAlgo_t algo);
TQLLM_HIP_BLAS_API hipblasStatus_t gemm_strided_batched_ex(
    Handle * h, hipblasOperation_t transa, hipblasOperation_t transb,
    int m, int n, int k, const void * alpha,
    const void * A, hipDataType Atype, int lda, long long strideA,
    const void * B, hipDataType Btype, int ldb, long long strideB,
    const void * beta, void * C, hipDataType Ctype, int ldc, long long strideC,
    int batchCount, hipblasComputeType_t computeType, hipblasGemmAlgo_t algo);
TQLLM_HIP_BLAS_API bool lt_active(const Handle * h) noexcept;
TQLLM_HIP_BLAS_API uint64_t lt_hits(const Handle * h) noexcept;

}  // namespace tqllm_hip_blas

using cublasHandle_t = tqllm_hip_blas::Handle *;
using cublasStatus_t = hipblasStatus_t;
using cudaDataType_t = hipDataType;
using cudaDataType = hipDataType;
using cublasMath_t = int;

#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define CUBLAS_STATUS_ALLOC_FAILED HIPBLAS_STATUS_ALLOC_FAILED

#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUBLAS_OP_T HIPBLAS_OP_T

#define CUDA_R_16F HIP_R_16F
#define CUDA_R_16BF HIP_R_16BF
#define CUDA_R_32F HIP_R_32F

#define CUBLAS_COMPUTE_16F HIPBLAS_COMPUTE_16F
#define CUBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F
// Compile-only spelling alias (all TF32 callers are gated on has_mma_m16n8() == false on HIP).
#define CUBLAS_COMPUTE_32F_FAST_TF32 HIPBLAS_COMPUTE_32F
#define CUBLAS_GEMM_DEFAULT HIPBLAS_GEMM_DEFAULT
#define CUBLAS_PEDANTIC_MATH 1

inline cublasStatus_t cublasCreate(cublasHandle_t * handle) {
    return tqllm_hip_blas::create(handle);
}

inline cublasStatus_t cublasDestroy(cublasHandle_t handle) {
    return tqllm_hip_blas::destroy(handle);
}

inline cublasStatus_t cublasSetStream(cublasHandle_t handle, cudaStream_t s) {
    return tqllm_hip_blas::set_stream(handle, s);
}

inline cublasStatus_t cublasSetWorkspace(cublasHandle_t handle, void * workspace, size_t bytes) {
    return tqllm_hip_blas::set_workspace(handle, workspace, bytes);
}

inline cublasStatus_t cublasSetMathMode(cublasHandle_t handle, cublasMath_t mode) {
    (void) mode;
    return handle ? CUBLAS_STATUS_SUCCESS : HIPBLAS_STATUS_NOT_INITIALIZED;
}

inline cublasStatus_t cublasSgemm(cublasHandle_t handle, hipblasOperation_t transa, hipblasOperation_t transb,
                                  int m, int n, int k, const float * alpha,
                                  const float * A, int lda, const float * B, int ldb,
                                  const float * beta, float * C, int ldc) {
    return tqllm_hip_blas::sgemm(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

inline cublasStatus_t cublasGemmEx(cublasHandle_t handle, hipblasOperation_t transa, hipblasOperation_t transb,
                                   int m, int n, int k, const void * alpha,
                                   const void * A, hipDataType Atype, int lda,
                                   const void * B, hipDataType Btype, int ldb,
                                   const void * beta, void * C, hipDataType Ctype, int ldc,
                                   hipblasComputeType_t computeType, hipblasGemmAlgo_t algo) {
    return tqllm_hip_blas::gemm_ex(handle, transa, transb, m, n, k, alpha,
                                   A, Atype, lda, B, Btype, ldb, beta, C, Ctype, ldc, computeType, algo);
}

inline cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t handle, hipblasOperation_t transa, hipblasOperation_t transb,
    int m, int n, int k, const void * alpha,
    const void * A, hipDataType Atype, int lda, long long strideA,
    const void * B, hipDataType Btype, int ldb, long long strideB,
    const void * beta, void * C, hipDataType Ctype, int ldc, long long strideC,
    int batchCount, hipblasComputeType_t computeType, hipblasGemmAlgo_t algo) {
    return tqllm_hip_blas::gemm_strided_batched_ex(
        handle, transa, transb, m, n, k, alpha,
        A, Atype, lda, strideA, B, Btype, ldb, strideB,
        beta, C, Ctype, ldc, strideC, batchCount, computeType, algo);
}
