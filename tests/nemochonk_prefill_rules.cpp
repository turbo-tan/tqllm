// CPU unit tests for NemoChonk prefill chunk, super-window, and deterministic scatter-sort rules.
#include "nemochonk_prefill_rules.hpp"
#include "tqllm/options.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace tqllm;

namespace {

int fails = 0;

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++fails;
    }
}

bool parse_pair(const char * flag, const char * val, EngineOptions & o) {
    char arg0[] = "tqserve";
    std::string a1(flag), a2(val);
    char * argv[] = {arg0, a1.data(), a2.data()};
    int i = 1;
    return parse_engine_option(3, argv, i, o);
}

void test_chunk_and_super_max_rules() {
    bool clamped = false;
    check(nemochonk_resolve_chunk(0, 512, 10, &clamped) == 512 && !clamped, "resolve_chunk: 0 uses default");
    check(nemochonk_resolve_chunk(-1, 1024, 10, &clamped) == 1024 && !clamped, "resolve_chunk: negative uses default");
    check(nemochonk_resolve_chunk(2048, 512, 10, &clamped) == 2048 && !clamped, "resolve_chunk: valid override");
    check(nemochonk_resolve_chunk(8192, 512, 10, &clamped) == 6553 && clamped,
          "resolve_chunk: clamps 8192 x 10 to 6553");
    check(nemochonk_resolve_chunk(8192, 512, 8, &clamped) == 8191 && clamped,
          "resolve_chunk: clamps 8192 x 8 to 8191");
    check(nemochonk_resolve_chunk(4096, 512, 0, &clamped) == 4096 && !clamped,
          "resolve_chunk: guards top_k=0");
    check(nemochonk_resolve_chunk(0, 1024, 64, &clamped) == 1023 && clamped,
          "resolve_chunk: clamps default_chunk 1024 x 64 to 1023");
    check(nemochonk_resolve_chunk(-1, 512, 200, &clamped) == 327 && clamped,
          "resolve_chunk: clamps negative override default_chunk 512 x 200 to 327");
    bool threw = false;
    try { (void)nemochonk_resolve_chunk(16, 512, 10); } catch (const std::invalid_argument &) { threw = true; }
    check(threw, "resolve_chunk: rejects < 32");
    threw = false;
    try { (void)nemochonk_resolve_chunk(9000, 512, 10); } catch (const std::invalid_argument &) { threw = true; }
    check(threw, "resolve_chunk: rejects > 8192");

    check(nemochonk_resolve_super_max(0, 32768) == 32768, "resolve_super_max: 0 uses default");
    check(nemochonk_resolve_super_max(4096, 32768) == 4096, "resolve_super_max: valid override");
    check(nemochonk_resolve_super_max(64, 32768) == 64, "resolve_super_max: min boundary");
    check(nemochonk_resolve_super_max(131072, 32768) == 131072, "resolve_super_max: max boundary");
    threw = false;
    try { (void)nemochonk_resolve_super_max(32, 32768); } catch (const std::invalid_argument &) { threw = true; }
    check(threw, "resolve_super_max: rejects < 64");
    threw = false;
    try { (void)nemochonk_resolve_super_max(200000, 32768); } catch (const std::invalid_argument &) { threw = true; }
    check(threw, "resolve_super_max: rejects > 131072");

    EngineOptions o;
    check(parse_pair("--nemochonk-chunk", "2048", o) && o.nemo_chunk == 2048, "cli: parses --nemochonk-chunk");
    check(parse_pair("--nemochonk-super-max", "4096", o) && o.nemo_super_max == 4096,
          "cli: parses --nemochonk-super-max");
}

void test_sorted_scatter_map() {
    auto verify_matches_std_sort = [](const std::vector<int> & asg, const char * label) {
        const int n = int(asg.size());
        const int cap = n + 7;
        std::vector<int> got(size_t(2 * cap), -999);
        nemochonk_fill_sorted_scatter_map(asg.data(), n, cap, got.data());
        std::vector<std::pair<int, int>> want(static_cast<size_t>(n));
        for (int r = 0; r < n; ++r) want[size_t(r)] = {asg[size_t(r)], r};
        std::sort(want.begin(), want.end());
        for (int i = 0; i < n; ++i) {
            if (got[size_t(i)] != want[size_t(i)].first || got[size_t(cap + i)] != want[size_t(i)].second) {
                check(false, label);
                return;
            }
        }
        check(true, label);
    };
    verify_matches_std_sort({}, "scatter_sort: empty");
    verify_matches_std_sort({7, 3, 7, 0, 3, 2, 7, 0, 1}, "scatter_sort: dense duplicates preserve order");
    verify_matches_std_sort({5, -1, 3, -1, 0, 5}, "scatter_sort: negative fallback");
    verify_matches_std_sort({1000, 2, 500, 0}, "scatter_sort: sparse fallback");
    std::vector<int> big(512);
    uint32_t s = 1234567u;
    for (int & v : big) {
        s = s * 1664525u + 1013904223u;
        v = int((s >> 10) % 1024u);
    }
    verify_matches_std_sort(big, "scatter_sort: randomized dense");
    verify_matches_std_sort({42}, "scatter_sort: single element");
    verify_matches_std_sort({7, 7, 7, 7, 7}, "scatter_sort: all equal");
    verify_matches_std_sort({0, 1, 2, 2, 10, 500, 500, 327679}, "scatter_sort: already sorted");
    verify_matches_std_sort({327679, 65535, 255, 0, -1, std::numeric_limits<int>::min(),
                             std::numeric_limits<int>::max(), -1, 0, 327679},
                            "scatter_sort: signed extremes and duplicates");
    // Real super-window sparse assignment range: W = 32768, K = 10 (max_a = 327679), n = 5120.
    std::vector<int> sw(5120);
    s = 987654321u;
    for (size_t i = 0; i < sw.size(); ++i) {
        s = s * 1664525u + 1013904223u;
        sw[i] = (i % 17u == 0u) ? 327679 : int(s % 327680u);
    }
    sw[0] = 327679;
    sw[2560] = 0;
    sw[5119] = 327679;
    verify_matches_std_sort(sw, "scatter_sort: W=32768 K=10 n=5120 sparse with duplicates");
}

}  // namespace

int main() {
    test_chunk_and_super_max_rules();
    test_sorted_scatter_map();
    if (fails) {
        std::fprintf(stderr, "nemochonk_prefill_rules: %d FAILED\n", fails);
        return 1;
    }
    std::printf("nemochonk_prefill_rules: ok\n");
    return 0;
}
