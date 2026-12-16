#include "ds41_route_trace.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>

#ifndef TQLLM_COMMIT
#define TQLLM_COMMIT "dev"
#endif

namespace tqllm {

Ds41RouteTrace::~Ds41RouteTrace() {
    flush();
    if (file_ && std::fclose(file_) != 0) {
        file_ = nullptr;
        disable("close failed");
    }
}

void Ds41RouteTrace::put(uint64_t value, unsigned bytes) {
    for (unsigned i = 0; i < bytes; ++i) {
        buffer_.push_back(uint8_t(value));
        value >>= 8;
    }
}

void Ds41RouteTrace::reserve_record(size_t bytes) {
    if (bytes > kBufferLimit) throw std::length_error("record too large");
    if (buffer_.size() + bytes > kBufferLimit) flush();
    if (on && buffer_.capacity() < buffer_.size() + bytes)
        buffer_.reserve(std::max(buffer_.size() + bytes, std::min(kBufferLimit, 2 * buffer_.capacity())));
}

void Ds41RouteTrace::open(const char *setting, Geometry g, int rank) noexcept {
    if (!setting || !*setting) return;
    try {
        prefill = std::strncmp(setting, "all:", 4) == 0;
        if (prefill) setting += 4;
        if (!*setting) return disable("missing output path");
        if (g.layers < 1 || g.layers > UINT16_MAX || g.experts < 1 || g.experts > UINT16_MAX ||
            g.top_k < 1 || g.top_k > g.experts || g.lo < 0 || g.lo >= g.hi || g.hi > g.layers ||
            g.hidden < 1 || g.ff < 1)
            return disable("unsupported geometry");
        std::string path(setting);
        if (rank >= 0) path += ".rank" + std::to_string(rank);
        file_ = std::fopen(path.c_str(), "wbx");  // protect existing traces and concurrent writers
        if (!file_) return disable(("cannot create " + path + ": " + std::strerror(errno)).c_str());
        buffer_.reserve(256u << 10);
        constexpr char magic[] = "DS41RTRC";
        buffer_.insert(buffer_.end(), magic, magic + 8);
        put(1, 2);
        for (int field : {g.layers, g.experts, g.top_k, g.lo, g.hi}) put(field, 2);
        put(g.hidden, 4);
        put(g.ff, 4);
        const auto now = std::chrono::system_clock::now().time_since_epoch();
        put(std::chrono::duration_cast<std::chrono::seconds>(now).count(), 8);
        constexpr char commit[] = TQLLM_COMMIT;
        for (size_t i = 0; i < 40; ++i) put(i < sizeof(commit) - 1 ? commit[i] : 0, 1);
        on = seed_pending = true;
        flush();
    } catch (const std::exception &e) {
        disable(e.what());
    }
}

void Ds41RouteTrace::seed(int layer, uint32_t pos, int cap, uint64_t block, bool by_heat, uint64_t clock,
                         const int *slots, const uint64_t *ages, const ExpertRouteHistory *history, int experts) noexcept {
    if (!on) return;
    try {
        reserve_record(26 + size_t(cap) * 10 + size_t(experts) * 13);
        if (!on) return;
        put(1, 1);
        put(layer, 2);
        put(pos, 4);
        put(cap, 2);
        put(block, 8);
        put(by_heat, 1);
        put(clock, 8);
        for (int i = 0; i < cap; ++i) {
            put(uint16_t(slots[i]), 2);
            put(ages[i], 8);
        }
        for (int i = 0; i < experts; ++i) {
            uint32_t bits;
            static_assert(sizeof(bits) == sizeof(float));
            std::memcpy(&bits, &history[i].heat, sizeof(bits));
            put(bits, 4);
            put(history[i].elapsed, 1);
            put(history[i].frequency, 8);
        }
    } catch (const std::exception &e) {
        disable(e.what());
    }
}

void Ds41RouteTrace::routes(bool is_prefill, int layer, uint32_t pos, uint32_t tokens, int cap,
                            uint32_t requested, uint32_t misses, uint64_t bytes, const int *ids, size_t count,
                            const uint8_t *missed) noexcept {
    if (!on || (is_prefill && !prefill)) return;
    try {
        reserve_record(29 + count * 2 + (is_prefill ? 0 : (count + 7) / 8));
        if (!on) return;
        put(is_prefill ? 3 : 2, 1);
        put(layer, 2);
        put(pos, 4);
        put(tokens, 4);
        put(cap, 2);
        put(requested, 4);
        put(misses, 4);
        put(bytes, 8);
        for (size_t i = 0; i < count; ++i) put(ids[i], 2);
        if (!is_prefill) {
            for (size_t i = 0; i < count; i += 8) {
                uint8_t mask = 0;
                if (missed) {
                    for (size_t j = i; j < std::min(i + 8, count); ++j)
                        if (missed[j]) mask |= 1u << (j - i);
                }
                put(mask, 1);
            }
        }
    } catch (const std::exception &e) {
        disable(e.what());
    }
}

void Ds41RouteTrace::flush() noexcept {
    if (!on || buffer_.empty()) return;
    if (std::fwrite(buffer_.data(), 1, buffer_.size(), file_) != buffer_.size() || std::fflush(file_) != 0)
        return disable("write failed");
    buffer_.clear();
}

void Ds41RouteTrace::disable(const char *reason) noexcept {
    std::fprintf(stderr, "deepseek41 route trace warning: %s; tracing disabled\n", reason);
    on = prefill = seed_pending = false;
    if (file_) std::fclose(file_);
    file_ = nullptr;
    std::vector<uint8_t>().swap(buffer_);
}

}  // namespace tqllm
