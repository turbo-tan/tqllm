// The #324 study's host maths: baseline picks, and the shares of a hand-made attention row that each pick holds.
#include "muse_qsa_shares.hpp"

#include <cmath>
#include <cstdio>
#include <set>

static int fails = 0;
static void near(double got, double want, const char * what) {
    if (std::fabs(got - want) > 1e-5) std::printf("FAIL %s: %.6f, expected %.6f\n", what, got, want), ++fails;
}
static void check(bool ok, const char * what) { if (!ok) std::printf("FAIL %s\n", what), ++fails; }

int main() {
    for (bool head : {false, true}) {
        std::vector<int32_t> p(200);
        tqllm::muse_qsa_baseline(999, 200, head, p.data());
        const std::set<int32_t> s(p.begin(), p.end());
        check(s.size() == 200 && *s.begin() == (head ? 0 : 800) && *s.rbegin() == 999, "baseline: distinct, ends at the query");
        check(s.count(63) == size_t(head) && s.count(64) == 0, "baseline: the first 64 only with keep_head");
        std::vector<int32_t> all(100);
        tqllm::muse_qsa_baseline(99, 100, head, all.data());  // as wide as the text: every position once
        check(std::set<int32_t>(all.begin(), all.end()).size() == 100, "baseline: full width covers the text");
    }
    // 2 heads, 1,001 cells (250 blocks of 4 and one more cell), budget 100
    constexpr int cells = 1001;
    std::vector<float> p(2 * cells, 0.f);
    p[0] = 0.5f, p[401] = 0.3f, p[1000] = 0.2f;                              // head 0: start, old, the query itself
    p[cells + 0] = 0.1f, p[cells + 401] = 0.1f, p[cells + 600] = 0.6f, p[cells + 990] = 0.2f;
    std::vector<uint8_t> picked(cells, 0);
    picked[0] = picked[401] = picked[1000] = 1;                               // misses 600 and 990
    const auto m = tqllm::muse_qsa_shares(p, 2, cells, picked, 100, 4);
    near(m.indexer, 0.6, "indexer"), near(m.indexer_min_head, 0.2, "worst head"), near(m.recent, 0.2, "recent");
    near(m.head_recent, 0.5, "head + recent"), near(m.oracle, 1.0, "oracle"), near(m.start, 0.3, "start");
    near(m.old_mass, 0.5, "old"), near(m.indexer_old, 0.2, "indexer, old text"), near(m.oracle_old, 0.5, "oracle, old text");
    std::puts(fails ? "MUSE_QSA_SHARES FAIL" : "MUSE_QSA_SHARES PASS");
    return fails != 0;
}
