// Qwen4 row check (needs TQLLM_TEST_MODEL=<model folder>; skips without it): a prompt, then K tokens fed (a) one at a
// time and (b) as one K-row verify block under --exact on. Prints, per forward stage in order, whether row i of (b)
// equals step i of (a) bit for bit, and the first (layer, stage) that differs. Run with TQLLM_DEBUG=no_matrix_unit
// for the pre-M5 path. TQLLM_TEST_PROMPT_LEN (default 3000), TQLLM_TEST_ROWS (default 4).
#include "qwen4.hpp"
#include <mlx/mlx.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace mx = mlx::core;
using namespace tqllm::mlx_backend;

struct Tap {
    int layer;
    std::string stage;
    mx::array a;
};

int main() {
    const char* path = std::getenv("TQLLM_TEST_MODEL");
    if (!path) { std::printf("QWEN4_ROWCHECK_SKIP (TQLLM_TEST_MODEL not set)\n"); return 0; }
    const int plen = std::getenv("TQLLM_TEST_PROMPT_LEN") ? std::atoi(std::getenv("TQLLM_TEST_PROMPT_LEN")) : 3000;
    const int k = std::getenv("TQLLM_TEST_ROWS") ? std::atoi(std::getenv("TQLLM_TEST_ROWS")) : 4;
    Qwen4 model(path, plen + 64);
    model.set_exact(true);
    std::vector<uint32_t> prompt(static_cast<size_t>(plen)), tail(static_cast<size_t>(k));
    uint32_t x = 12345;
    for (auto& t : prompt) { x = x * 1103515245u + 12345u; t = 1000 + (x >> 8) % 40000; }
    for (auto& t : tail) { x = x * 1103515245u + 12345u; t = 1000 + (x >> 8) % 40000; }

    std::vector<Tap>* sink = nullptr;
    model.set_stage_tap([&](int l, const char* s, const mx::array& a) { if (sink) sink->push_back({l, s, a}); });
    mx::eval(model.forward(prompt));
    const auto snap = model.checkpoint();

    std::vector<std::vector<Tap>> ar(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) {
        sink = &ar[size_t(i)];
        mx::eval(model.forward(std::vector<uint32_t>{tail[size_t(i)]}));
        for (auto& t : ar[size_t(i)]) mx::eval(t.a);
    }
    model.restore(snap);
    std::vector<Tap> blk;
    sink = &blk;
    Qwen4::Verification batch;
    mx::eval(model.verify(tail, batch));
    for (auto& t : blk) mx::eval(t.a);
    sink = nullptr;

    int first_bad = -1, bad = 0;
    for (size_t j = 0; j < blk.size(); ++j) {
        const auto& b = blk[j];
        int eq = 0;
        float maxd = 0.f;
        for (int i = 0; i < k; ++i) {
            if (j >= ar[size_t(i)].size() || ar[size_t(i)][j].stage != b.stage) { std::printf("stage order differs at %zu\n", j); return 1; }
            const auto& a = ar[size_t(i)][j].a;
            auto start = b.a.shape();
            std::fill(start.begin(), start.end(), 0);
            auto stop = b.a.shape();
            start[0] = i; stop[0] = i + 1;
            auto row = mx::reshape(mx::slice(b.a, start, stop), {-1});
            auto ref = mx::reshape(a, {-1});
            if (row.size() != ref.size()) { std::printf("shape differs at L%d %s\n", b.layer, b.stage.c_str()); return 1; }
            if (mx::array_equal(row, ref).item<bool>()) ++eq;
            else maxd = std::max(maxd, mx::max(mx::abs(mx::subtract(mx::astype(row, mx::float32), mx::astype(ref, mx::float32)))).item<float>());
        }
        const bool ok = eq == k;
        if (!ok && first_bad < 0) first_bad = int(j);
        if (!ok) ++bad;
        if ((!ok && bad <= 40) || b.layer < 1 || b.layer >= model.layer_count())
            std::printf("L%-2d %-13s rows_equal=%d/%d max_abs=%.3g%s\n", b.layer, b.stage.c_str(), eq, k, maxd,
                        int(j) == first_bad ? "  <- first difference" : "");
    }
    std::printf("QWEN4_ROWCHECK prompt=%d rows=%d stages=%zu differing=%d first=%s\n", plen, k, blk.size(), bad,
                first_bad < 0 ? "none" : (std::string("L") + std::to_string(blk[size_t(first_bad)].layer) + " " +
                                          blk[size_t(first_bad)].stage).c_str());

    // after a partial accept (TQLLM_TEST_ACCEPT = a rows kept, 1..rows): the next one-row steps must equal decoding the
    // same a tokens one by one and then the same next tokens; first differing (step, layer, stage) per a
    const char* acc_env = std::getenv("TQLLM_TEST_ACCEPT");
    for (int a = 1; acc_env && a <= k; ++a) {
        if (std::string(acc_env) != "all" && std::atoi(acc_env) != a) continue;
        const int steps = 3;
        std::vector<uint32_t> next(static_cast<size_t>(steps));
        for (auto& t : next) { x = x * 1103515245u + 12345u; t = 1000 + (x >> 8) % 40000; }
        auto run = [&](bool via_verify) {
            model.restore(snap);
            if (via_verify) {
                Qwen4::Verification vb;
                mx::eval(model.verify(tail, vb));
                model.accept_prefix(vb, size_t(a));
            } else {
                for (int i = 0; i < a; ++i) mx::eval(model.forward(std::vector<uint32_t>{tail[size_t(i)]}));
            }
            std::vector<std::vector<Tap>> taps(static_cast<size_t>(steps));
            for (int s2 = 0; s2 < steps; ++s2) {
                sink = &taps[size_t(s2)];
                mx::eval(model.forward(std::vector<uint32_t>{next[size_t(s2)]}));
                for (auto& t : taps[size_t(s2)]) mx::eval(t.a);
            }
            sink = nullptr;
            return taps;
        };
        const auto ref = run(false), got = run(true);
        std::string first = "none";
        for (int s2 = 0; s2 < steps && first == "none"; ++s2)
            for (size_t j = 0; j < ref[size_t(s2)].size() && j < got[size_t(s2)].size(); ++j)
                if (!mx::array_equal(ref[size_t(s2)][j].a, got[size_t(s2)][j].a).item<bool>()) {
                    first = "step " + std::to_string(s2) + " L" + std::to_string(ref[size_t(s2)][j].layer) + " " + ref[size_t(s2)][j].stage;
                    break;
                }
        std::printf("QWEN4_ROWCHECK_ACCEPT prompt=%d rows=%d accept=%d next_steps=%d first=%s\n", plen, k, a, steps, first.c_str());
    }
    return 0;
}
