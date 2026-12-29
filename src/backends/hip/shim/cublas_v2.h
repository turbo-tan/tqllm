#pragma once
// Isolated BEFORE PRIVATE cuBLAS -> hipBLAS v2 spelling aliases for AMD ROCm/HIP targets.
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif

#include <cuda_runtime.h>
#include <hipblas/hipblas.h>

using cublasHandle_t = hipblasHandle_t;
using cublasStatus_t = hipblasStatus_t;

#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define CUBLAS_STATUS_ALLOC_FAILED HIPBLAS_STATUS_ALLOC_FAILED

#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUBLAS_OP_T HIPBLAS_OP_T

#define CUDA_R_16F HIP_R_16F
#define CUDA_R_16BF HIP_R_16BF
#define CUDA_R_32F HIP_R_32F

#define CUBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F
// Compile-only spelling alias (all TF32 callers are gated on has_mma_m16n8() == false on HIP).
#define CUBLAS_COMPUTE_32F_FAST_TF32 HIPBLAS_COMPUTE_32F
#define CUBLAS_GEMM_DEFAULT HIPBLAS_GEMM_DEFAULT

#define cublasDestroy hipblasDestroy
#define cublasSetWorkspace hipblasSetWorkspace
#define cublasSgemm hipblasSgemm
#define cublasGemmEx hipblasGemmEx
#define cublasGemmStridedBatchedEx hipblasGemmStridedBatchedEx

// Bind newly created handles to hipStreamPerThread under PTDS so default-stream callers never fall back to the legacy null stream.
inline cublasStatus_t cublasCreate(cublasHandle_t * handle) {
    cublasStatus_t st = hipblasCreate(handle);
#ifdef HIP_API_PER_THREAD_DEFAULT_STREAM
    if (st == HIPBLAS_STATUS_SUCCESS && handle && *handle) {
        st = hipblasSetStream(*handle, hipStreamPerThread);
        if (st != HIPBLAS_STATUS_SUCCESS) {
            (void) hipblasDestroy(*handle);
            *handle = nullptr;
        }
    }
#endif
    return st;
}

// Match per-thread default stream semantics when callers pass a null stream.
inline cublasStatus_t cublasSetStream(cublasHandle_t handle, cudaStream_t s) {
#ifdef HIP_API_PER_THREAD_DEFAULT_STREAM
    if (!s) s = hipStreamPerThread;
#endif
    return hipblasSetStream(handle, s);
}
