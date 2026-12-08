#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace tqllm {

// Generic best-fit slab pool for reusable host buffers (e.g. pinned QSA raw-key slabs).
// Pure C++ so its sizing, eviction, reclaim, and retry-after-clear invariants are unit-tested without CUDA.
template <class T>
struct HostSlabPool {
    struct Slab { T * ptr = nullptr; size_t bytes = 0; };

    using AllocFn = std::function<T *(size_t)>;
    using FreeFn = std::function<void(T *)>;
    using GuardFn = std::function<void(size_t)>;

    size_t cap_bytes = size_t(2) << 30;
    size_t slack_bytes = size_t(64) << 20;
    AllocFn alloc_fn;
    FreeFn free_fn;
    GuardFn guard_fn;

    std::mutex mu;
    std::vector<Slab> free_slabs;
    std::unordered_map<const T *, size_t> live_bytes;
    size_t free_total = 0;

    HostSlabPool(AllocFn a, FreeFn f, GuardFn g = {}, size_t cap = size_t(2) << 30, size_t slack = size_t(64) << 20)
        : cap_bytes(cap), slack_bytes(slack), alloc_fn(std::move(a)), free_fn(std::move(f)), guard_fn(std::move(g)) {}

    T * take(size_t need) {
        std::lock_guard<std::mutex> lk(mu);
        size_t best = SIZE_MAX;
        const size_t max_bytes = std::max(need * 2, need + slack_bytes);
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

    T * alloc(size_t need) {
        if (T * p = take(need)) return p;
        if (guard_fn) guard_fn(need);
        T * p = nullptr;
        try {
            p = alloc_fn(need);
        } catch (...) {
            if (clear() == 0) throw;
            if (guard_fn) guard_fn(need);
            p = alloc_fn(need);
        }
        if (!p && clear() > 0) {
            if (guard_fn) guard_fn(need);
            p = alloc_fn(need);
        }
        if (!p) throw std::runtime_error("HostSlabPool: allocator returned null");
        std::lock_guard<std::mutex> lk(mu);
        live_bytes[p] = need;
        return p;
    }

    void put(T * p) {
        if (!p) return;
        std::vector<T *> drop;
        {
            std::lock_guard<std::mutex> lk(mu);
            auto it = live_bytes.find(p);
            const size_t bytes = it != live_bytes.end() ? it->second : 0;
            if (it != live_bytes.end()) live_bytes.erase(it);
            if (!bytes || bytes > cap_bytes) {
                drop.push_back(p);
            } else {
                free_slabs.push_back({p, bytes});
                free_total += bytes;
                while (free_total > cap_bytes && !free_slabs.empty()) {
                    drop.push_back(free_slabs.front().ptr);
                    free_total -= free_slabs.front().bytes;
                    free_slabs.erase(free_slabs.begin());
                }
            }
        }
        for (T * q : drop) free_fn(q);
    }

    size_t clear() {
        std::vector<Slab> drop;
        size_t freed = 0;
        {
            std::lock_guard<std::mutex> lk(mu);
            drop.swap(free_slabs);
            freed = free_total;
            free_total = 0;
        }
        for (const auto & s : drop) {
            if (s.ptr) free_fn(s.ptr);
        }
        return freed;
    }

    size_t cached_bytes() {
        std::lock_guard<std::mutex> lk(mu);
        return free_total;
    }
    size_t live_count() {
        std::lock_guard<std::mutex> lk(mu);
        return live_bytes.size();
    }
};

}  // namespace tqllm
