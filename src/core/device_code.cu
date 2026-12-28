#include "device_code.hpp"

#include <cuda_runtime.h>

namespace tqllm {
namespace {
__global__ void device_code_probe_k() {}  // compiled for the same architectures as every other kernel; never launched
}  // namespace

void require_gpu_code(const std::vector<int> & devices) {
    int current = 0;
    if (cudaGetDevice(&current) != cudaSuccess) { (void) cudaGetLastError(); return; }
    for (const int dev : devices) {
        cudaFuncAttributes attr{};
        cudaError_t e = cudaSetDevice(dev);
        if (e == cudaSuccess) e = cudaFuncGetAttributes(&attr, device_code_probe_k);
        if (e != cudaSuccess) (void) cudaGetLastError();
        cudaDeviceProp prop{};
        const bool named = e == cudaErrorNoKernelImageForDevice && cudaGetDeviceProperties(&prop, dev) == cudaSuccess;
        (void) cudaSetDevice(current);
        if (named) throw std::runtime_error(missing_gpu_code_message(prop.name, prop.major, prop.minor));
    }
}
}  // namespace tqllm
