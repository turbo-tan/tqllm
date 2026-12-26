#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include "device_free.hpp"
#include "pinned_host.hpp"

namespace tqllm {

inline bool pin_short(cudaError_t e) { return e == cudaErrorMemoryAllocation || e == cudaErrorOperatingSystem; }

// cudaHostAlloc that asks the caches to give pinned memory back before it fails for memory. No error stays set in the CUDA
// runtime, the caller has it as the result. quiet: the caller has another way, or its own text.
inline cudaError_t pin_host(void ** p, size_t bytes, bool quiet = false, unsigned flags = cudaHostAllocDefault) noexcept {
    *p = nullptr;
    cudaError_t e = cudaSuccess;
    const auto ask = [&] { e = cudaHostAlloc(p, bytes, flags); if (e != cudaSuccess) { (void) cudaGetLastError(); *p = nullptr; } return e == cudaSuccess; };
    if (pin_or_give_back(bytes, ask, [&] { return pin_short(e); })) return e;
    if (!quiet && pin_short(e)) try { std::fprintf(stderr, "tqllm: %s\n", pin_refused_text(bytes, is_wsl()).c_str()); } catch (...) {}
    return e;
}

}  // namespace tqllm
