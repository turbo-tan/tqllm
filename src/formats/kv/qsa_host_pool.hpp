#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <stdexcept>
#include <string>
#include "device_free.hpp"
#include "host_slab_pool.hpp"
#include "pinned_host_cuda.hpp"

namespace tqllm_cuda {

struct QsaHostPool {
    tqllm::HostSlabPool<float> pool;
    tqllm::PinnedGiver idle{[this](size_t) { return pool.clear(); }, /*first=*/true};  // its idle slabs go before a cache's experts

    QsaHostPool()
        : pool(
              [](size_t need) -> float * {
                  float * p = nullptr;
                  const cudaError_t e = tqllm::pin_host(reinterpret_cast<void **>(&p), need, /*quiet=*/true, cudaHostAllocMapped);
                  if (e != cudaSuccess)
                      throw std::runtime_error(tqllm::pin_short(e) ? tqllm::pin_refused_text(need, tqllm::is_wsl())
                                                                   : std::string("QSA host keys: ") + cudaGetErrorString(e));
                  return p;
              },
              [](float * p) { cudaFreeHost(p); },
              [](size_t need) { tqllm::require_host_ram_for("QSA host_raw_", need); }) {
        tqllm::register_host_reclaim([this] { clear(); });
    }

    float * alloc(size_t need) { return pool.alloc(need); }
    void put(float * p) { pool.put(p); }
    void clear() { (void) pool.clear(); }
};

inline QsaHostPool & qsa_host_pool() {
    static QsaHostPool pool;
    return pool;
}

}  // namespace tqllm_cuda
