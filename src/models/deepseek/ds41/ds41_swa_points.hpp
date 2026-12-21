// Host save points of the sliding-window (SWA) ring. The compressed KV keeps every position, the ring only the last
// ring_rows: a reply longer than that overwrote the rows a rewind needs, and the whole prompt was read again (#294).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tqllm {

// Which rows [from, end) each point holds and in which buffer. Pure bookkeeping, identical on every rank of a split.
class Ds41SwaPoints {
public:
    static constexpr int kMax = 8;
    struct Point { uint32_t from, end; int slot; };

    // Rows per point: the window, plus room for a rewind that lands a little before the end of the prompt.
    static int rows(int sliding_window, uint32_t align) { return sliding_window + int(align) + 32; }

    static uint32_t oldest_needed(uint32_t resume, uint32_t window) { return resume >= window ? resume - window + 1 : 0; }

    const std::vector<Point> & points() const { return pts_; }  // ascending end
    void clear() { pts_.clear(); }

    // The cache now ends at pos: later rows belong to dropped tokens.
    void truncate(uint32_t pos) {
        if (pts_.empty() || pts_.back().end <= pos) return;
        for (auto & p : pts_) p.end = std::min(p.end, pos);
        std::vector<Point> kept;
        for (const auto & p : pts_)
            if (p.from < p.end && (kept.empty() || p.end > kept.back().end)) kept.push_back(p);
        pts_ = std::move(kept);
    }

    // Buffer for a new newest point. When full, drops the point whose neighbours are closest, so old turns stay covered.
    int add(uint32_t from, uint32_t end) {
        truncate(end);
        if (!pts_.empty() && pts_.back().end == end) pts_.pop_back();
        if (int(pts_.size()) == kMax) {
            size_t drop = 1;
            uint32_t best = UINT32_MAX;
            for (size_t i = 1; i < pts_.size(); ++i) {
                const uint32_t next = i + 1 < pts_.size() ? pts_[i + 1].end : end;
                if (next - pts_[i - 1].end < best) best = next - pts_[i - 1].end, drop = i;
            }
            pts_.erase(pts_.begin() + std::ptrdiff_t(drop));
        }
        int slot = 0;
        while (std::any_of(pts_.begin(), pts_.end(), [&](const Point & p) { return p.slot == slot; })) ++slot;
        pts_.push_back({from, end, slot});
        return slot;
    }

    // Newest point that can restore the window for `resume`; nullptr when none does.
    const Point * find(uint32_t resume, uint32_t window) const {
        for (auto p = pts_.rbegin(); p != pts_.rend(); ++p)
            if (resume <= p->end && oldest_needed(resume, window) >= p->from) return &*p;
        return nullptr;
    }

private:
    std::vector<Point> pts_;
};

}  // namespace tqllm
