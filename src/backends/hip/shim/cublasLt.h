#pragma once
// Minimal opaque cuBLASLt placeholder types so shared optional INT8/FP8 GEMM headers parse on AMD ROCm/HIP.
// Int8Gemm::supported() and Fp8Gemm::supported() return false on HIP; Fp8Gemm::mxfp8_supported() is true on RDNA4.
#include <cuda_runtime.h>
#include <hip/library_types.h>

#include <cstdint>

using cudaDataType_t = hipDataType;
using cublasLtHandle_t = void *;
using cublasLtMatmulDesc_t = void *;
using cublasLtMatrixLayout_t = void *;

struct cublasLtMatmulAlgo_t {
    uint64_t data[8];
};
