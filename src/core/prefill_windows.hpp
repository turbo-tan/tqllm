#pragma once
// How an engine reads a long prompt in windows (#332): window sizes, what split ranks agree on, and the cursor that walks
// the prompt. No CUDA (tests/prefill_windows.cpp runs everywhere). What one pass does stays in the engine.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <type_traits>
#include <vector>

namespace tqllm {

// The window for the fewest passes of about equal length. A short rest is spread over the passes that run anyway, as long
// as none of them grows past `stretch_to`; otherwise one more pass is added.
inline int balanced_prefill_window(int total, int window, int stretch_to) {
    if (total <= 0 || window <= 0) return std::max(0, total);
    if (total <= window) return total;
    const auto split = [total](int passes) { return (total + passes - 1) / passes; };
    const int full = total / window;
    if (full >= 2 && split(full) <= stretch_to) return split(full);
    return split((total + window - 1) / window);
}

// The largest window that fits: `total` itself, then the multiples of `unit` below it, down to two units (one unit is the
// plain path). `attempt(window)` returns an optional plan; the first one wins.
template <class Attempt>
auto largest_prefill_window(int total, int unit, Attempt && attempt) -> std::invoke_result_t<Attempt &, int> {
    if (unit <= 0 || total <= unit) return std::nullopt;
    if (auto plan = attempt(total)) return plan;
    for (int n = (total - 1) / unit; n >= 2; --n)
        if (auto plan = attempt(n * unit)) return plan;
    return std::nullopt;
}

// Split ranks run the same window: the smallest vote. 0 when that is not more than the plain path's `unit`.
template <class Int>
int agreed_prefill_window(const std::vector<Int> & votes, int unit) {
    if (votes.empty()) return 0;
    const int least = int(*std::min_element(votes.begin(), votes.end()));
    return least > unit ? least : 0;
}

// Where a prompt stands. Positions are absolute: [begin, end) is read, what lies before `begin` came from the cache.
struct PrefillCursor {
    size_t begin = 0, end = 0, at = 0;
    int passes = 0;

    PrefillCursor() = default;
    PrefillCursor(size_t from, size_t to) : begin(from), end(std::max(from, to)), at(from) {}
    size_t left() const noexcept { return end - at; }
    bool done() const noexcept { return at >= end; }
    // The next pass: at most `limit` tokens, and not across a stop (a position whose state is kept; 0 = none).
    int next(int limit, std::initializer_list<size_t> stops = {}) const noexcept {
        return next(limit, stops.begin(), stops.size());
    }
    int next(int limit, const std::vector<size_t> & stops) const noexcept {
        return next(limit, stops.data(), stops.size());
    }
    int next(int limit, const size_t * stops, size_t n_stops) const noexcept {
        size_t to = std::min(end, at + size_t(std::max(0, limit)));
        for (size_t i = 0; i < n_stops; ++i)
            if (stops[i] > at && stops[i] < to) to = stops[i];
        return int(to - at);
    }
    bool last(int n) const noexcept { return at + size_t(std::max(0, n)) >= end; }
    void take(int n) noexcept { at = std::min(end, at + size_t(std::max(0, n))); ++passes; }
};

// Progress goes to the client; an observer that throws does not stop the prompt.
template <class Observer>
void report_prefill(const Observer & observer, const PrefillCursor & c) noexcept {
    if (!observer) return;
    try { observer(uint32_t(c.at), uint32_t(c.end), uint32_t(c.begin)); } catch (...) {}
}

}  // namespace tqllm
