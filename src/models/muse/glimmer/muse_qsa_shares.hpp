#pragma once
// #324 study, host side: which positions the baselines keep, and how much of a query's dense attention a pick holds.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace tqllm {

struct MuseQsaMass {  // one query row of one layer: shares of its dense attention, mean over the 32 heads
    int layer = 0, pos = 0, budget = 0;
    float indexer = 0, indexer_min_head = 0, recent = 0, head_recent = 0, oracle = 0;
    float start = 0;  // on the first 16 positions
    // shares of what is neither on the first 16 positions nor among the last `budget`: the old text a query looks up
    float old_mass = 0, indexer_old = 0, oracle_old = 0;
};

// Baseline picks of the query at `pos`: `width` ascending positions, all below pos + 1 (pos + 1 >= width).
inline void muse_qsa_baseline(int pos, int width, bool keep_head, int32_t * out) {
    const int head = keep_head ? (width < 128 ? width / 2 : 64) : 0;
    for (int i = 0; i < head; ++i) out[i] = i;
    for (int i = head; i < width; ++i) out[i] = pos + 1 - width + i;
}

// Shares of one query's attention. p [heads][cells]: softmax rows; picked [cells]: the indexer's positions.
inline MuseQsaMass muse_qsa_shares(const std::vector<float> & p, int heads, int cells, const std::vector<uint8_t> & picked, int budget,
                            int ratio) {
    constexpr int kStart = 16;
    MuseQsaMass m;
    m.budget = budget;
    std::vector<double> mean(size_t(cells), 0.0);
    double worst = 1.0;
    for (int h = 0; h < heads; ++h) {
        const float * r = p.data() + size_t(h) * size_t(cells);
        double in = 0.0;
        for (int c = 0; c < cells; ++c) {
            mean[size_t(c)] += double(r[c]) / heads;
            if (picked[size_t(c)]) in += r[c];
        }
        worst = std::min(worst, in);
    }
    m.indexer_min_head = float(worst);
    const int recent_from = std::max(0, cells - budget), head_from = std::max(0, cells - (budget - 64));
    double in = 0, rec = 0, hrec = 0, start = 0, old = 0, in_old = 0;
    for (int c = 0; c < cells; ++c) {
        const double v = mean[size_t(c)];
        if (picked[size_t(c)]) in += v;
        if (c >= recent_from) rec += v;
        if (c < 64 || c >= head_from) hrec += v;
        if (c < kStart) start += v;
        if (c >= kStart && c < recent_from) {
            old += v;
            if (picked[size_t(c)]) in_old += v;
        }
    }
    // the best a selector of whole blocks can do for the mean of the heads: over everything, then over the old text only
    const int blocks = cells / ratio, take = std::min(blocks, budget / ratio);
    std::vector<double> all(size_t(blocks), 0.0), olds(size_t(blocks), 0.0);
    double tail = 0;
    for (int c = 0; c < cells; ++c) {
        if (c / ratio >= blocks) { tail += mean[size_t(c)]; continue; }
        all[size_t(c / ratio)] += mean[size_t(c)];
    }
    std::vector<int> order(static_cast<size_t>(blocks));
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + take, order.end(), [&](int a, int b) { return all[size_t(a)] > all[size_t(b)]; });
    double best = tail, best_old = 0;
    for (int i = 0; i < take; ++i) {
        const int b = order[size_t(i)];
        best += all[size_t(b)];
        for (int c = b * ratio; c < (b + 1) * ratio; ++c)
            if (c >= kStart && c < recent_from) best_old += mean[size_t(c)];
    }
    m.indexer = float(in), m.recent = float(rec), m.head_recent = float(hrec), m.oracle = float(best), m.start = float(start);
    m.old_mass = float(old), m.indexer_old = float(in_old), m.oracle_old = float(best_old);
    return m;
}

}  // namespace tqllm
