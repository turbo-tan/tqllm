#pragma once
// The routed work of one MoE layer over a prompt window, sorted by expert, and the lists the grouped GEMMs read.
// An assignment is (token * K + rank): one of the K experts of one token.
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tqllm {

// The last tokens of a prompt say best which experts the reply will need.
inline constexpr int kRouteTailTokens = 256;

inline int route_tail_start(int tokens, int k) { return std::max(0, tokens - kRouteTailTokens) * k; }

struct RouteCounts {
    std::vector<int> total, tail;  // assignments of each expert, and how many of them are at tail_start or later

    void count(const int * ids, size_t n, int experts, int tail_start, const char * who) {
        total.assign(size_t(experts), 0);
        tail.assign(size_t(experts), 0);
        for (size_t a = 0; a < n; ++a) {
            const int e = ids[a];
            if (e < 0 || e >= experts)
                throw std::runtime_error(std::string(who) + ": routed expert " + std::to_string(e) + " of assignment " +
                                         std::to_string(a) + " is outside 0.." + std::to_string(experts - 1));
            ++total[size_t(e)];
            tail[size_t(e)] += int(a) >= tail_start;
        }
    }
};

struct RoutedWork : RouteCounts {
    std::vector<std::vector<int>> of;  // of[e]: the assignments routed to expert e, ascending

    void build(const int * ids, size_t n, int experts, int tail_start, const char * who) {
        count(ids, n, experts, tail_start, who);
        of.resize(size_t(experts));
        for (size_t e = 0; e < of.size(); ++e) { of[e].clear(); of[e].reserve(size_t(total[e])); }
        for (size_t a = 0; a < n; ++a) of[size_t(ids[a])].push_back(int(a));
    }
};

// The ids with the highest scores, best first; equal scores by lower id.
template <class Score>
std::vector<int> take_top_scored(std::vector<std::pair<Score, int>> & scored, size_t max_n) {
    const size_t n = std::min(scored.size(), max_n);
    std::partial_sort(scored.begin(), scored.begin() + std::ptrdiff_t(n), scored.end(), [](const auto & a, const auto & b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    std::vector<int> ids(n);
    for (size_t i = 0; i < n; ++i) ids[i] = scored[i].second;
    return ids;
}

// One grouped GEMM call over gathered rows: for each expert a range of its assignments, in the bank slot that holds it.
struct GatheredSlice {
    struct Span {
        int slot, expert;
        size_t begin, end;
        int at;  // the first of its rows
        int count() const { return int(end - begin); }
    };
    std::vector<Span> spans;
    int rows = 0;  // all assignments
    int cap = 0;   // the longest range
    void add(int slot, int expert, size_t begin, size_t end) {
        const int n = int(end - begin);
        spans.push_back({slot, expert, begin, end, rows});
        rows += n;
        cap = std::max(cap, n);
    }
};

// Cuts a lot of loaded experts into slices of at most max_rows rows. An expert with more than max_group assignments gets
// slices of its own; the others share. Calls run(slice) in the order of the lot.
template <class Run>
void for_each_slice(const std::vector<int> & experts, const std::vector<int> & slots, const std::vector<std::vector<int>> & of,
                    int max_rows, int max_group, Run && run) {
    max_group = std::max(1, std::min(max_group, max_rows));
    GatheredSlice open;
    auto close = [&] {
        if (open.rows > 0) run(std::as_const(open));
        open = {};
    };
    for (size_t i = 0; i < experts.size(); ++i) {
        const int e = experts[i], slot = slots[i];
        const size_t n = of[size_t(e)].size();
        if (n == 0) continue;
        if (n > size_t(max_group)) {
            close();
            for (size_t at = 0; at < n; at += size_t(max_group)) {
                open.add(slot, e, at, std::min(n, at + size_t(max_group)));
                close();
            }
            continue;
        }
        if (size_t(open.rows) + n > size_t(max_rows)) close();
        open.add(slot, e, 0, n);
    }
    close();
}

// The host lists of a slice, one after the other in one block: rows per slot, row numbers per slot (cap wide), then for each
// row its token and its assignment.
struct GatheredLists {
    int * counts, * groups, * token, * assignment;
    static size_t ints(int slots, const GatheredSlice & s) {
        return size_t(slots) * (1 + size_t(s.cap)) + 2 * size_t(s.rows);
    }
    GatheredLists(int * block, int slots, const GatheredSlice & s, const std::vector<std::vector<int>> & of, int k)
        : counts(block), groups(counts + slots), token(groups + size_t(slots) * size_t(s.cap)), assignment(token + s.rows) {
        std::memset(counts, 0, size_t(slots) * sizeof(int));
        for (const auto & sp : s.spans) {
            const int * from = of[size_t(sp.expert)].data() + sp.begin;
            int * row = groups + size_t(sp.slot) * size_t(s.cap);
            const int n = sp.count();
            counts[sp.slot] = n;
            for (int j = 0; j < n; ++j) {
                row[j] = sp.at + j;
                token[sp.at + j] = from[j] / k;
                assignment[sp.at + j] = from[j];
            }
        }
    }
};

}  // namespace tqllm
