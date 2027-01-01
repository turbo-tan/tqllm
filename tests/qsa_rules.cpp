// QSA selection rule (src/formats/kv/qsa_rules.hpp, no CUDA) at the shapes engines use: which positions a query attends to
// for any block ratio, against a second, set-based statement of the rule; and the raw-key ring size.
#include "formats/kv/qsa_rules.hpp"
#include "formats/kv/qsa_gather_state.hpp"
#include <cstdio>
#include <random>
#include <set>
#include <string>

using namespace tqllm;
static int failures = 0;
static void check(bool ok, const std::string & what) { if (!ok) { std::printf("FAIL %s\n", what.c_str()); ++failures; } }

// The rule, stated on sets: the query's incomplete block first, then whole blocks by score (ties: the lower block) until
// top_k + ratio - 1 positions are taken; nothing after the query is valid.
static bool follows_rule(const QsaSelection & s, const std::vector<float> & scores, int cells, int query, int ratio, int top_k) {
    const int width = std::min(cells, top_k + ratio - 1), complete = (query + 1) / ratio;
    if (int(s.positions.size()) != width || int(s.valid.size()) != width) return false;
    std::set<int> seen;
    int at = 0;
    for (int p = complete * ratio; p <= query && at < width; ++p, ++at)
        if (!s.valid[at] || s.positions[at] != p) return false;
    std::set<int> left;
    for (int b = 0; b < complete; ++b) left.insert(b);
    while (at < width && !left.empty()) {
        int best = *left.begin();
        for (int b : left) if (scores[b] > scores[best]) best = b;
        left.erase(best);
        for (int r = 0; r < ratio && at < width; ++r, ++at)
            if (!s.valid[at] || s.positions[at] != best * ratio + r) return false;
    }
    for (; at < width; ++at) if (s.valid[at]) return false;
    for (int i = 0; i < width; ++i) if (s.valid[i] && (s.positions[i] > query || !seen.insert(s.positions[i]).second)) return false;
    return true;
}

int main() {
    std::mt19937 rng(5);
    for (int ratio : {1, 4, 8, 16}) for (int top_k : {16, 256}) for (int query : {0, 3, 7, 8, 255, 256, 700, 1023}) {
        const int cells = 1024;
        std::vector<float> scores(size_t(cells / ratio));
        for (float & s : scores) s = float(rng() % 9);  // many ties
        const auto got = qsa_select_visible(scores, cells, query, ratio, top_k);
        const std::string at = "ratio " + std::to_string(ratio) + " top_k " + std::to_string(top_k) + " query " + std::to_string(query);
        check(follows_rule(got, scores, cells, query, ratio, top_k), "selection at " + at);
        if (query == 1023) {  // the check itself notices a wrong pick
            auto bad = got; std::swap(bad.positions.front(), bad.positions.back());
            check(!follows_rule(bad, scores, cells, query, ratio, top_k), "a swapped pick goes unnoticed at " + at);
        }
    }
    check(qsa_key_ring_cells(true, 32768) == 32768 && qsa_key_ring_cells(false, 32768) == 0,
          "QSA key ring + host mirror on discrete GPUs only (GB10: the full array, no mirror)");
    // 4-way set-associative cache set mapping: exact 4-to-1 bijection on [0, 4 * sets), disperses stride-16384 blocks,
    // and stripes aligned 4-token QSA blocks across 4 distinct consecutive sets.
    for (int sets : {1, 3, 4, 16, 65, 4096, 8192}) {
        std::vector<int> counts(size_t(sets), 0);
        bool in_range = true;
        for (int c = 0; c < 4 * sets; ++c) {
            const int s = tqllm_cuda::qsa_cache_set(c, sets);
            if (s < 0 || s >= sets) { in_range = false; break; }
            ++counts[size_t(s)];
        }
        bool exact_four = in_range;
        for (int cnt : counts) if (cnt != 4) exact_four = false;
        check(exact_four, "qsa_cache_set 4-to-1 bijection at sets " + std::to_string(sets));
    }
    {
        std::set<int> stride_sets, block_sets;
        for (int k = 0; k < 16; ++k) stride_sets.insert(tqllm_cuda::qsa_cache_set(40 + k * 16384, 4096));
        for (int j = 0; j < 4; ++j) block_sets.insert(tqllm_cuda::qsa_cache_set(4096 * 7 + 120 + j, 4096));
        check(stride_sets.size() == 16, "qsa_cache_set disperses stride-16384 cells across 16 distinct sets");
        check(block_sets.size() == 4, "qsa_cache_set stripes 4-token aligned QSA block across 4 distinct sets");
    }
    std::puts(failures ? "QSA_RULES FAIL" : "QSA_RULES PASS");
    return failures ? 1 : 0;
}
