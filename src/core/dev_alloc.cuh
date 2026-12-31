#pragma once
// Counted device allocations: the memory fit reads dev_bytes() where the driver cannot report free memory (WSL / WDDM).
#include "tp_comm_rules.hpp"
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace tqllm_cuda {
inline std::atomic<size_t> & dev_bytes_counter() { static std::atomic<size_t> n{0}; return n; }
inline std::unordered_map<void *, size_t> & dev_sizes() { static std::unordered_map<void *, size_t> m; return m; }
inline std::mutex & dev_mutex() { static std::mutex m; return m; }
inline cudaError_t dev_malloc_v(void ** p, size_t n) {
    const cudaError_t e = cudaMalloc(p, n);
    if (e == cudaSuccess && n) {
        std::lock_guard<std::mutex> lock(dev_mutex());
        dev_sizes()[*p] = n;
        dev_bytes_counter() += n;
    }
    return e;
}
template <class T> cudaError_t dev_malloc(T ** p, size_t n) { return dev_malloc_v(reinterpret_cast<void **>(p), n); }
inline cudaError_t dev_free(void * p) {
    if (p) {
        std::lock_guard<std::mutex> lock(dev_mutex());
        const auto it = dev_sizes().find(p);
        if (it != dev_sizes().end()) dev_bytes_counter() -= it->second, dev_sizes().erase(it);
    }
    return cudaFree(p);
}
inline size_t dev_bytes() { return dev_bytes_counter().load(); }

// Move-only RAII wrapper for counted device allocations (dev_malloc / dev_free).
struct DevBuf {
    void * p = nullptr;
    size_t bytes = 0;

    DevBuf() = default;
    explicit DevBuf(size_t n) : DevBuf() {
        if (!n) return;
        const cudaError_t e = dev_malloc(&p, n);
        if (e != cudaSuccess) {
            p = nullptr;
            if (e == cudaErrorMemoryAllocation) {
                size_t fr = 0, tot = 0;
                if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) {
                    (void)cudaGetLastError();
                    fr = tot = 0;
                }
                throw std::runtime_error(tqllm::format_card_oom_error(fr, tot));
            }
            throw std::runtime_error(std::string("cuda: ") + cudaGetErrorString(e));
        }
        bytes = n;
    }
    ~DevBuf() noexcept { reset(); }
    DevBuf(DevBuf && o) noexcept
        : p(std::exchange(o.p, nullptr)), bytes(std::exchange(o.bytes, 0)) {}
    DevBuf & operator=(DevBuf && o) noexcept {
        if (this != &o) {
            reset();
            p = std::exchange(o.p, nullptr);
            bytes = std::exchange(o.bytes, 0);
        }
        return *this;
    }
    DevBuf(const DevBuf &) = delete;
    DevBuf & operator=(const DevBuf &) = delete;

    void reset() noexcept {
        if (p) {
            (void)dev_free(p);
            p = nullptr;
        }
        bytes = 0;
    }
    template <class T> T * as() const noexcept { return static_cast<T *>(p); }
};
}  // namespace tqllm_cuda
