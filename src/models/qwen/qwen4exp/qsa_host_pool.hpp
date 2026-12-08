#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include "device_free.hpp"

namespace tqllm_cuda {

struct QsaHostPool {
    struct Slab { float * ptr = nullptr; size_t bytes = 0; };
    std::mutex mu;
    std::vector<Slab> free_slabs;
    std::unordered_map<const float *, size_t> live_bytes;
    size_t free_total = 0;
    static constexpr size_t kCap = size_t(2) << 30;

    QsaHostPool() { tqllm::register_host_reclaim([this] { clear(); }); }

    float * take(size_t need) {
        std::lock_guard<std::mutex> lk(mu);
        size_t best = SIZE_MAX;
        const size_t max_bytes = std::max(need * 2, need + (size_t(64) << 20));
        for (size_t i = 0; i < free_slabs.size(); ++i) {
            if (free_slabs[i].bytes >= need && free_slabs[i].bytes <= max_bytes &&
                (best == SIZE_MAX || free_slabs[i].bytes < free_slabs[best].bytes)) {
                best = i;
            }
        }
        if (best == SIZE_MAX) return nullptr;
        const Slab s = free_slabs[best];
        free_total -= s.bytes;
        free_slabs.erase(free_slabs.begin() + ptrdiff_t(best));
        live_bytes[s.ptr] = s.bytes;
        return s.ptr;
    }

    float * alloc(size_t need) {
        if (float * p = take(need)) return p;
        tqllm::require_host_ram_for("QSA host_raw_", need);
        float * p = nullptr;
        const cudaError_t e = cudaHostAlloc(reinterpret_cast<void **>(&p), need, cudaHostAllocMapped);
        if (e != cudaSuccess) {
            throw std::runtime_error(std::string(cudaGetErrorString(e)) + " (qsa_host_pool.hpp)");
        }
        std::lock_guard<std::mutex> lk(mu);
        live_bytes[p] = need;
        return p;
    }

    void put(float * p) {
        if (!p) return;
        std::vector<float *> drop;
        {
            std::lock_guard<std::mutex> lk(mu);
            auto it = live_bytes.find(p);
            const size_t bytes = it != live_bytes.end() ? it->second : 0;
            if (it != live_bytes.end()) live_bytes.erase(it);
            if (!bytes || bytes > kCap) {
                drop.push_back(p);
            } else {
                free_slabs.push_back({p, bytes});
                free_total += bytes;
                while (free_total > kCap && !free_slabs.empty()) {
                    drop.push_back(free_slabs.front().ptr);
                    free_total -= free_slabs.front().bytes;
                    free_slabs.erase(free_slabs.begin());
                }
            }
        }
        for (float * q : drop) cudaFreeHost(q);
    }

    void clear() {
        std::vector<Slab> drop;
        {
            std::lock_guard<std::mutex> lk(mu);
            drop.swap(free_slabs);
            free_total = 0;
        }
        for (const auto & s : drop) {
            if (s.ptr) cudaFreeHost(s.ptr);
        }
    }
};

inline QsaHostPool & qsa_host_pool() {
    static QsaHostPool pool;
    return pool;
}

}  // namespace tqllm_cuda
