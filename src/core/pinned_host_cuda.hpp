#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include "device_free.hpp"
#include "pinned_host.hpp"

namespace tqllm {

// cudaHostAlloc that asks the caches to give pinned memory back before it fails. quiet: the caller has another way.
inline cudaError_t pin_host(void ** p, size_t bytes, bool quiet = false, unsigned flags = cudaHostAllocDefault) {
    *p = nullptr;
    cudaError_t e = cudaSuccess;
    const auto ask = [&] { e = cudaHostAlloc(p, bytes, flags); if (e != cudaSuccess) { (void) cudaGetLastError(); *p = nullptr; } return e == cudaSuccess; };
    if (pin_or_give_back(bytes, ask)) return e;
    if (!quiet) std::fprintf(stderr, "tqllm: %s\n", pin_refused_text(bytes, is_wsl()).c_str());
    return e;
}

}  // namespace tqllm
