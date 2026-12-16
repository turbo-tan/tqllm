#pragma once

#include "expert_route_history.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace tqllm {

// Host-only writer. The little-endian v1 format is described by tools/perf/ds41_route_replay.py.
class Ds41RouteTrace {
public:
    struct Geometry { int layers, experts, top_k, lo, hi, hidden, ff; };

    Ds41RouteTrace() = default;
    Ds41RouteTrace(const Ds41RouteTrace &) = delete;
    Ds41RouteTrace &operator=(const Ds41RouteTrace &) = delete;
    ~Ds41RouteTrace();

    void open(const char *setting, Geometry g, int rank) noexcept;
    void seed(int layer, uint32_t pos, int cap, uint64_t block, bool by_heat, uint64_t clock,
              const int *slots, const uint64_t *ages, const ExpertRouteHistory *history, int experts) noexcept;
    void routes(bool is_prefill, int layer, uint32_t pos, uint32_t tokens, int cap,
                uint32_t requested, uint32_t misses, uint64_t bytes, const int *ids, size_t count,
                const uint8_t *missed = nullptr) noexcept;
    void flush() noexcept;
    void disable(const char *reason) noexcept;

    bool on = false;
    bool prefill = false;
    bool seed_pending = false;

private:
    // Limit memory on long requests; normal decode runs write only at request end.
    static constexpr size_t kBufferLimit = 8u << 20;
    std::FILE *file_ = nullptr;
    std::vector<uint8_t> buffer_;

    void put(uint64_t value, unsigned bytes);
    void reserve_record(size_t bytes);
};

}  // namespace tqllm
