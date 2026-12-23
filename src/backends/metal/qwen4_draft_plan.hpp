#pragma once
// Which rows one Qwen4 verify step checks (host only). Two proposals meet here: the drafter's token tree and a copy chain,
// the tokens that followed an earlier repeat of the text's last tokens (suffix_copy.hpp). They are merged into one tree
// without equal siblings, every row gets the chance that the target accepts it, and the step takes the rows, best first,
// that give the most expected tokens per unit of time. Greedy text does not depend on the choice.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace tqllm::mlx_backend {

constexpr int kQwen4VerifyRows = 16;  // most rows of a planned step
// Step time over rows on M5 Pro is close to kStepFixed + rows (unit: one row; 4-12 rows measured, short and 8K-20K prompts)
constexpr double kQwen4StepFixedRows = 16.0;

// The chance that the next copied token is right, by the length of the repeat; learned from the steps served
class CopyOdds {
public:
    double chance(int match) const {
        const auto& b = buckets_[bucket(match)];
        return b.hits / b.tries;
    }
    void record(int match, int accepted, bool missed) {
        auto& b = buckets_[bucket(match)];
        b.hits += accepted;
        b.tries += accepted + (missed ? 1 : 0);
        if (b.tries > 256) { b.hits *= 0.5; b.tries *= 0.5; }
    }
    void reset() { *this = CopyOdds{}; }
private:
    struct Bucket { double hits, tries; };
    static size_t bucket(int match) { return match < 6 ? 0 : match < 10 ? 1 : match < 16 ? 2 : match < 32 ? 3 : 4; }
    std::array<Bucket, 5> buckets_{{{8.0, 16.0}, {10.5, 16.0}, {12.8, 16.0}, {14.4, 16.0}, {15.4, 16.0}}};
};

struct Qwen4StepPlan {
    std::vector<uint32_t> ids;      // row 0 is the anchor
    std::vector<int32_t> parents;   // -1 for the anchor; a parent precedes its rows, the likeliest path comes first
    std::vector<int32_t> depth;
    std::vector<int32_t> copy_rows; // the copy chain's rows, in order (a prefix of the chain)
    double expected = 1.0;          // tokens the step should give
    int max_depth() const { return *std::max_element(depth.begin(), depth.end()); }
};

// ids / parents / path_lp: the drafted tree, best first (row 0 = anchor, path_lp = log chance of the whole path).
inline Qwen4StepPlan qwen4_plan_step(const std::vector<uint32_t>& ids, const std::vector<int32_t>& parents, const std::vector<float>& path_lp,
                                     const std::vector<uint32_t>& copy, double copy_chance, int max_rows = kQwen4VerifyRows) {
    if (ids.empty() || parents.size() != ids.size() || path_lp.size() != ids.size() || max_rows < 1)
        throw std::invalid_argument("qwen4 step plan: invalid draft tree");
    struct Node { uint32_t id; int parent; double given_parent; double path; bool copied; };
    std::vector<Node> nodes;
    for (size_t i = 0; i < ids.size(); ++i) {
        const int p = parents[i];
        if (i == 0 ? p != -1 : (p < 0 || p >= int(i))) throw std::invalid_argument("qwen4 step plan: a parent must precede its row");
        nodes.push_back({ids[i], p, i ? std::min(1.0, std::exp(double(path_lp[i]) - double(path_lp[size_t(p)]))) : 1.0, 1.0, false});
    }
    int at = 0;
    for (const uint32_t token : copy) {
        int same = -1;
        double others = 0.0;
        for (int c = at + 1; c < int(nodes.size()); ++c) {
            if (nodes[size_t(c)].parent != at) continue;
            if (nodes[size_t(c)].id == token) same = c;
            else others += nodes[size_t(c)].given_parent;
        }
        const double drafted = same < 0 ? 0.0 : nodes[size_t(same)].given_parent;
        const double chance = 1.0 - (1.0 - drafted) * (1.0 - copy_chance);  // two sources that agree
        if (others > 1.0 - chance)  // the target picks one token after the parent
            for (int c = at + 1; c < int(nodes.size()); ++c)
                if (nodes[size_t(c)].parent == at && c != same) nodes[size_t(c)].given_parent *= (1.0 - chance) / others;
        if (same < 0) {
            same = int(nodes.size());
            nodes.push_back({token, at, chance, 1.0, true});
        }
        nodes[size_t(same)].given_parent = chance;
        nodes[size_t(same)].copied = true;
        at = same;
    }
    for (size_t i = 1; i < nodes.size(); ++i) nodes[i].path = nodes[size_t(nodes[i].parent)].path * nodes[i].given_parent;
    std::vector<int> order(nodes.size() - 1);
    std::iota(order.begin(), order.end(), 1);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return nodes[size_t(a)].path > nodes[size_t(b)].path; });
    Qwen4StepPlan plan;
    size_t take = 0;
    double sum = 1.0, best = 0.0;
    for (size_t k = 0; k < order.size() && int(k) + 2 <= max_rows; ++k) {
        sum += nodes[size_t(order[k])].path;
        const double rate = sum / (kQwen4StepFixedRows + double(k) + 2.0);
        if (rate > best) { best = rate; take = k + 1; plan.expected = sum; }
    }
    // rows in preorder, the likeliest child first: the usual accepted path is then the step's first rows
    std::vector<std::vector<int>> children(nodes.size());
    for (size_t k = 0; k < take; ++k) children[size_t(nodes[size_t(order[k])].parent)].push_back(order[k]);
    std::vector<std::pair<int, int>> stack{{0, -1}};  // node, its parent's row
    while (!stack.empty()) {
        const auto [n, parent_row] = stack.back();
        stack.pop_back();
        const int row = int(plan.ids.size());
        plan.ids.push_back(nodes[size_t(n)].id);
        plan.parents.push_back(parent_row);
        plan.depth.push_back(parent_row < 0 ? 0 : plan.depth[size_t(parent_row)] + 1);
        if (nodes[size_t(n)].copied) plan.copy_rows.push_back(row);
        const auto& kids = children[size_t(n)];
        for (size_t c = kids.size(); c-- > 0;) stack.push_back({kids[c], row});
    }
    return plan;
}

// The tokens the target took along the tree: rows of the accepted path, the anchor first
inline std::vector<int32_t> qwen4_walk(const Qwen4StepPlan& plan, const uint32_t* choices) {
    std::vector<int32_t> path{0};
    for (int r = 1; r < int(plan.ids.size()); ++r)
        if (plan.parents[size_t(r)] == path.back() && plan.ids[size_t(r)] == choices[path.back()]) path.push_back(r);
    return path;
}

}  // namespace tqllm::mlx_backend
