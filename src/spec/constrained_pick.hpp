#pragma once
// A constrained draw from a row's logits (tqllm::TokenConstraint). No CUDA (test: grammar).
#include "tqllm/token_constraint.hpp"
#include <algorithm>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace tqllm {
// The allowed tokens whose logit is within `margin` of the best allowed one (margin 0: that one), best first, equal logits
// by id; empty when the constraint allows nothing. Most rows want a token near the top, so the 256 highest logits are asked
// about first and the rest of the vocabulary only when they cannot settle it: the result never depends on that.
inline std::vector<std::pair<float, int>> allowed_top(const TokenConstraint & c, const std::vector<float> & lg, float margin) {
    const size_t V = lg.size(), head = std::min<size_t>(256, V);
    std::vector<int> ids(V);
    std::iota(ids.begin(), ids.end(), 0);
    auto before = [&](int a, int b) { return lg[size_t(a)] > lg[size_t(b)] || (lg[size_t(a)] == lg[size_t(b)] && a < b); };
    std::partial_sort(ids.begin(), ids.begin() + long(head), ids.end(), before);
    std::vector<uint8_t> keep(V, 0);
    std::vector<int> ok;
    auto ask = [&](size_t from, size_t to) {
        c.allowed(ids.data() + from, to - from, keep.data() + from);
        for (size_t i = from; i < to; ++i) if (keep[i]) ok.push_back(ids[i]);
    };
    ask(0, head);
    const bool settled = !ok.empty() && (margin <= 0.f || lg[size_t(ids[head - 1])] < lg[size_t(ok[0])] - margin);
    if (!settled && head < V) { ask(head, V); std::sort(ok.begin(), ok.end(), before); }
    std::vector<std::pair<float, int>> out;
    for (const int id : ok) {
        if (!out.empty() && (margin <= 0.f || lg[size_t(id)] < out[0].first - margin)) break;
        out.push_back({lg[size_t(id)], id});
    }
    return out;
}

// The constraint after the output and then after each row of a verify block (row i: the output, then its path of drafts).
// Null for a row behind a draft the constraint forbids: the pick before it cannot be that draft, so the row is never read.
class ConstraintRows {
public:
    ConstraintRows(const TokenConstraint & after_output, const int * block, const int * parents, int n)
        : first_(after_output), block_(block), parents_(parents), own_(size_t(n)), made_(size_t(n), 0) {}
    const TokenConstraint * row(int i) {
        if (i == 0) return &first_;
        if (!made_[size_t(i)]) {
            made_[size_t(i)] = 1;
            if (const auto * p = row(parents_ ? parents_[i] : i - 1)) {
                auto c = p->clone();
                if (c->accept(uint32_t(block_[i]))) own_[size_t(i)] = std::move(c);
            }
        }
        return own_[size_t(i)].get();
    }
private:
    const TokenConstraint & first_;
    const int * block_, * parents_;
    std::vector<std::unique_ptr<TokenConstraint>> own_;
    std::vector<uint8_t> made_;
};

// Greedy rows under a constraint: a token it forbids becomes the best allowed one of that row (row_logits(i): its logits).
// A row behind a draft that was not the pick is never read, so it stays as it is and costs nothing.
template <class RowLogits>
inline void constrain_rows(std::vector<int> & v, const TokenConstraint & now, const int * block, const int * parents, RowLogits && row_logits) {
    ConstraintRows states(now, block, parents, int(v.size()));
    std::vector<uint8_t> read(v.size(), 1);
    for (int i = 0; i < int(v.size()); ++i) {
        if (i > 0) {
            const size_t p = size_t(parents ? parents[i] : i - 1);
            read[size_t(i)] = read[p] && v[p] == block[i];
            if (!read[size_t(i)]) continue;
        }
        const auto * st = states.row(i);  // the pick before it was allowed, so there is one
        uint8_t ok = 0;
        st->allowed(&v[size_t(i)], 1, &ok);
        if (ok) continue;
        const auto top = allowed_top(*st, row_logits(i), 0.f);
        if (top.empty()) throw ConstraintError("the grammar allows no token here");
        v[size_t(i)] = top[0].second;
    }
}

// One slot's step among others: when its constraint cannot go on, the reason goes to `error`, its reply ends here (false) and
// the slots after it still step. Any other error is the caller's.
template <class Step>
inline bool step_or_end(std::string & error, Step && step) {
    try { return step(); }
    catch (const ConstraintError & e) { error = e.what(); return false; }
}
}  // namespace tqllm
