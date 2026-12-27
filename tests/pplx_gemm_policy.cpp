// Pure CPU unit tests for pplx_embed BF16 cuBLASLt algorithm selection policy (issue #515).
#include "pplx_gemm_policy.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <utility>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

void test_row_invariant() {
    constexpr size_t kMaxWs = size_t(32) << 20;
    check(tqllm::pplx_bf16_algo_row_invariant(1, 0u, 0, kMaxWs), "splitk=1 red=0 ws=0 accepted");
    check(tqllm::pplx_bf16_algo_row_invariant(0, 0u, 1024, kMaxWs), "splitk=0 red=0 ws=1024 accepted");
    check(tqllm::pplx_bf16_algo_row_invariant(1, 0u, kMaxWs, kMaxWs), "ws==max_ws accepted");
    check(tqllm::pplx_bf16_algo_row_invariant(1, 0u, 0, 0), "max_ws=0 ws=0 accepted");

    check(!tqllm::pplx_bf16_algo_row_invariant(-1, 0u, 0, kMaxWs), "splitk=-1 rejected");
    check(!tqllm::pplx_bf16_algo_row_invariant(2, 0u, 0, kMaxWs), "splitk=2 rejected");
    check(!tqllm::pplx_bf16_algo_row_invariant(8, 0u, 0, kMaxWs), "splitk=8 rejected");
    check(!tqllm::pplx_bf16_algo_row_invariant(1, 1u, 0, kMaxWs), "red_scheme=1 (inplace) rejected");
    check(!tqllm::pplx_bf16_algo_row_invariant(1, 2u, 0, kMaxWs), "red_scheme=2 (compute_type) rejected");
    check(!tqllm::pplx_bf16_algo_row_invariant(1, 0u, kMaxWs + 1, kMaxWs), "ws>max_ws rejected");
    check(!tqllm::pplx_bf16_algo_row_invariant(1, 0u, 1, 0), "max_ws=0 ws=1 rejected");
}

void test_probe_and_check_rows() {
    const auto probes = tqllm::pplx_bf16_probe_rows();
    const std::array<int, 2> want_probes = {1024, 4096};
    check(probes == want_probes, "canonical probe rows are {1024, 4096}");

    const std::vector<int> want_24k = {1, 8, 24, 128, 1024, 4096, 24576};
    check(tqllm::pplx_bf16_check_rows(24576) == want_24k, "check rows for pass_tokens=24576");

    const std::vector<int> want_12k = {1, 8, 24, 128, 1024, 4096, 12288};
    check(tqllm::pplx_bf16_check_rows(12288) == want_12k, "check rows for pass_tokens=12288");

    const std::vector<int> want_small = {1, 8, 24, 128, 1024, 4096, 4096};
    check(tqllm::pplx_bf16_check_rows(512) == want_small, "check rows clamp max to 4096 when pass_tokens<4096");
}

void test_select_algo_filters_and_checks() {
    constexpr size_t kMaxWs = size_t(32) << 20;
    constexpr int kPassTokens = 24576;
    const std::vector<tqllm::PplxBf16AlgoCandidate> cands = {
        {2, 0u, 0},           // 0: splitK > 1
        {1, 1u, 0},           // 1: non-zero reduction scheme
        {1, 0u, kMaxWs + 1},  // 2: workspace too large
        {1, 0u, 4096},        // 3: fails check_fn at max pass row
        {1, 0u, 4096},        // 4: fails check_fn at small row 1
        {1, 0u, 4096},        // 5: fails check_fn at row 24
        {1, 0u, 4096},        // 6: valid across all canonical rows
    };

    std::vector<int> checked_by_cand[7];
    const int picked = tqllm::pplx_bf16_select_algo(cands, kMaxWs, kPassTokens, [&](size_t idx, int cr) {
        checked_by_cand[idx].push_back(cr);
        if (idx == 3 && cr == kPassTokens) return false;
        if (idx == 4 && cr == 1) return false;
        if (idx == 5 && cr == 24) return false;
        return true;
    });

    check(picked == 6, "selects first row-invariant candidate passing all canonical rows");
    check(checked_by_cand[0].empty(), "splitK>1 candidate skipped before check_fn");
    check(checked_by_cand[1].empty(), "non-zero reduction candidate skipped before check_fn");
    check(checked_by_cand[2].empty(), "oversized workspace candidate skipped before check_fn");
    check(checked_by_cand[6] == tqllm::pplx_bf16_check_rows(kPassTokens),
          "selected candidate verified at every canonical check row");

    const int none = tqllm::pplx_bf16_select_algo(cands, kMaxWs, kPassTokens, [](size_t, int) { return false; });
    check(none == -1, "returns -1 when no candidate passes check_fn");

    const int empty = tqllm::pplx_bf16_select_algo({}, kMaxWs, kPassTokens, [](size_t, int) { return true; });
    check(empty == -1, "returns -1 on empty candidate list");
}

void test_order_independence() {
    constexpr size_t kMaxWs = size_t(32) << 20;
    constexpr int kPassTokens = 24576;
    // Heuristic returns different candidate lists depending on probe_r, modeling cuBLASLt behavior.
    auto heuristic_for_probe = [](int probe_r) -> std::vector<std::pair<int, tqllm::PplxBf16AlgoCandidate>> {
        if (probe_r == 19) return {{101, {1, 0u, 0}}};
        if (probe_r == 12288) return {{202, {2, 0u, 0}}, {203, {1, 0u, 0}}};
        if (probe_r == 1024) return {{301, {2, 0u, 0}}, {302, {1, 1u, 0}}};  // none qualify at 1024 -> fallback to 4096
        if (probe_r == 4096) return {{401, {1, 0u, 4096}}, {402, {1, 0u, 0}}};
        return {};
    };

    auto run_sequence = [&](const std::vector<int> & call_rows) {
        std::map<std::pair<int, int>, int> cache;
        std::vector<int> chosen;
        const int out = 1024, in = 1024;
        for (int r : call_rows) {
            (void)r;  // selection must ignore caller row count
            const auto key = std::make_pair(out, in);
            auto it = cache.find(key);
            if (it == cache.end()) {
                int algo_id = -1;
                for (int probe_r : tqllm::pplx_bf16_probe_rows()) {
                    const auto list = heuristic_for_probe(probe_r);
                    std::vector<tqllm::PplxBf16AlgoCandidate> cands;
                    for (const auto & item : list) cands.push_back(item.second);
                    const int idx = tqllm::pplx_bf16_select_algo(cands, kMaxWs, kPassTokens, [](size_t, int) { return true; });
                    if (idx >= 0) {
                        algo_id = list[size_t(idx)].first;
                        break;
                    }
                }
                it = cache.emplace(key, algo_id).first;
            }
            chosen.push_back(it->second);
        }
        return chosen;
    };

    const auto batch_first = run_sequence({12288, 19, 773, 512});
    const auto single_first = run_sequence({19, 512, 773, 12288});
    check(batch_first == single_first, "batch-first and single-first select identical algo sequence");
    check(batch_first.front() == 401, "falls back from probe_r=1024 to probe_r=4096 when 1024 has no qualifying algo");
}

}  // namespace

int main() {
    test_row_invariant();
    test_probe_and_check_rows();
    test_select_algo_filters_and_checks();
    test_order_independence();
    if (failures) return 1;
    std::puts("pplx_gemm_policy: ok");
    return 0;
}
