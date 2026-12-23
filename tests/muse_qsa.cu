// Muse Glimmer --qsa-from (#324): the prompt is read dense, decode and verify rows past the threshold read the indexer's picks.
#include "muse_engine.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace tqllm {

// dir: muse_mini_qsa.gguf (indexers on its global layer) and the drafter of run_muse15_sampled_spec_case
int run_muse_qsa_case(const std::filesystem::path & dir) {
    constexpr uint32_t kContext = 12288, kVocab = 64;
    const GgufFile f = gguf_open((dir / "muse_mini_qsa.gguf").string());
    int fails = 0;
    auto check = [&](bool ok, const std::string & what) {
        if (ok) return;
        std::printf("FAIL [muse_qsa] %s\n", what.c_str());
        ++fails;
    };
    const MuseQsaRule rule{4096, 4092};
    check(rule.dense_rows(0, 1, false) == 1 && rule.dense_rows(4094, 1, false) == 1 && rule.dense_rows(4095, 1, false) == 0, "rule: from");
    check(rule.dense_rows(4090, 8, false) == 5 && rule.dense_rows(4090, 8, true) == 8, "rule: a block across the threshold, a prompt");
    check(MuseQsaRule{4096, 8188}.dense_rows(8000, 1, false) == 1, "rule: never fewer keys than the budget");

    std::vector<uint32_t> text(9000);
    for (size_t i = 0; i < text.size(); ++i) text[i] = uint32_t(1 + (i * 7 + i / 5 + i * i / 97) % 58);
    auto prompt = [&](size_t n) { return std::vector<uint32_t>(text.begin(), text.begin() + long(n)); };
    auto rows = [&](Engine & e, uint32_t pos, int n) {  // logits of n verify rows of `text` at pos
        std::vector<uint32_t> next(static_cast<size_t>(n));
        e.verify(text.data() + pos, n, pos, next.data());
        std::vector<float> h(size_t(n) * kVocab);
        cudaMemcpy(h.data(), e.verify_logits(), h.size() * 4, cudaMemcpyDeviceToHost);
        return h;
    };
    auto worst = [](const std::vector<float> & a, const std::vector<float> & b) {
        float w = a.size() == b.size() && !a.empty() ? 0.f : INFINITY;
        for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) w = std::max(w, std::fabs(a[i] - b[i]));
        return w;
    };
    MuseQsaRule & over = muse_qsa_override();
    struct Reset { MuseQsaRule & r; ~Reset() { r = {-1, 4092}; } } reset{over};
    for (const char * kv : {"bf16", "q8/q8", "q4/q4"}) {
        const std::string tag = std::string(kv) + ": ";
        auto make = [&](int from) { return make_muse_engine_gguf(f, "", kContext, "", kv, false, {}, {}, false, 1, 0, from); };
        auto dense = make(0), sparse = make(4096);
        // the row that sees exactly budget + 3 keys picks all of them (budget 8188: the wide top-k)
        dense->prefill_state(prompt(8190), 0), sparse->prefill_state(prompt(8190), 0);
        over = {4096, 8188};
        const auto full = rows(*dense, 8190, 1);
        const float same = worst(full, rows(*sparse, 8190, 1));  // other order of the same keys, BF16 result
        check(same < 0.02f, tag + "all keys picked: differs from dense by " + std::to_string(same));
        over = {4096, 64};
        const float few = worst(full, rows(*sparse, 8190, 1));
        check(few > 5 * same && few > 0.05f, tag + "64 positions: the row is not sparse, " + std::to_string(few));
        std::printf("muse_qsa %s: all keys %.6f, 64 positions %.6f from dense\n", kv, double(same), double(few));
        over = {-1, 4092};
        // verify rows = single steps, also in a block across the threshold, and after rejected drafts
        for (uint32_t pos : {4090u, 8190u}) {
            sparse->prefill_state(prompt(pos), 0);
            const auto block = rows(*sparse, pos, 8);
            std::vector<float> steps;
            for (uint32_t i = 0; i < 8; ++i) {
                const auto one = rows(*sparse, pos + i, 1);
                steps.insert(steps.end(), one.begin(), one.end());
            }
            const float w = worst(block, steps);
            check(w == 0.f, tag + "verify rows at " + std::to_string(pos) + " differ from steps by " + std::to_string(w));
        }
        // captured graphs: the third and later runs of the same shape replay
        std::vector<float> first;
        for (int i = 0; i < 4; ++i) {
            const auto r = rows(*sparse, 8190, 4);
            if (i == 0) first = r;
            check(worst(first, r) == 0.f, tag + "run " + std::to_string(i) + " of the same block differs");
        }
    }
    // greedy text with the drafter = without it, as with dense attention
    for (int from : {0, 4096}) {
        auto generate = [&](const std::string & draft) {
            auto e = make_muse_engine_gguf(f, "", kContext, draft, "bf16", false, {}, {}, false, 1, 0, from);
            e->set_ignore_eos(true);
            e->spec_begin(prompt(5000), 48, 0);
            while (e->spec_advance()) {}
            return e->spec_finish(nullptr);
        };
        const auto plain = generate(""), drafted = generate((dir / "muse15_bf16_dflash_hf").string());
        const size_t at = size_t(std::mismatch(plain.begin(), plain.end(), drafted.begin(), drafted.end()).first - plain.begin());
        check(plain.size() == 48 && drafted == plain, "from " + std::to_string(from) + ": the text with the drafter differs at token " +
              std::to_string(at) + " of " + std::to_string(plain.size()) + " / " + std::to_string(drafted.size()));
    }
    std::printf("muse_qsa: -> %s\n", fails ? "FAIL" : "PASS");
    return fails;
}

}  // namespace tqllm
