#pragma once
// Minimal CUDA profiler API shim for compiling shared profiling hooks on AMD ROCm/HIP.
#include <cuda_runtime.h>

inline cudaError_t cudaProfilerStart() noexcept { return cudaSuccess; }
inline cudaError_t cudaProfilerStop() noexcept { return cudaSuccess; }
