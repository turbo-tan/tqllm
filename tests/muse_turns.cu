// Muse Glimmer 1.5 with --prompt-cache on: a follow-up turn after a long answer reads only the new tokens (#383).
#include "muse_engine.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace tqllm {

// Uses the target and drafter files of run_muse15_sampled_spec_case.
int run_muse15_turn_reuse_case(const std::filesystem::path & dir, int gpu_count) {
    const GgufFile target = gguf_open((dir / "muse15_tqt3_3090_quant.gguf").string());
    const std::string drafter = (dir / "muse15_bf16_dflash_hf").string();
    constexpr uint32_t kContext = 8192, kLong = 2600;  // the answer passes the window ring (rows + window + slack) once
    std::vector<uint32_t> first(300);
    for (size_t i = 0; i < first.size(); ++i) first[i] = uint32_t(1 + (i * 7 + i / 5) % 58);
    std::vector<uint32_t> second = first;
    for (uint32_t t : {9u, 21u, 33u, 5u, 47u, 2u, 18u}) second.push_back(t);

    int fails = 0;
    auto check = [&](bool ok, const char * mode, const char * what) {
        if (ok) return;
        std::printf("FAIL [muse15_turns:%s] %s\n", mode, what);
        ++fails;
    };
    auto run = [](Engine & e, const std::vector<uint32_t> & p, uint32_t n) {
        e.set_ignore_eos(true);
        e.spec_begin(p, n, 0);
        while (e.spec_advance()) {}
        return e.spec_finish(nullptr);
    };
    auto test = [&](const char * mode, const std::string & draft, bool layers, bool tp) {
        const std::vector<int> devs = layers || tp ? std::vector<int>{0, 1} : std::vector<int>{};
        auto make = [&](bool cache) {
            auto e = make_muse_engine_gguf(target, "", kContext, draft, "bf16", layers, layers ? std::vector<uint32_t>{2u} : std::vector<uint32_t>{}, devs, tp);
            e->set_prompt_cache(cache);
            return e;
        };
        auto e = make(true);
        // the state right after the first prompt, continued: the same bits the return after a long answer must give
        run(*e, first, 2);
        check(e->prefix_reuse(0, second) == first.size(), mode, "short answer: the prompt is kept");
        const auto want = run(*e, second, 64);
        e->spec_abort(0);
        run(*e, first, kLong);
        check(e->prefix_reuse(0, second) == first.size(), mode, "long answer: the prompt is kept");
        check(run(*e, second, 64) == want, mode, "long answer: the reply equals the one after a short answer");
        // and again from the turn that was itself resumed
        std::vector<uint32_t> third = second;
        third.insert(third.end(), {11u, 13u, 17u});
        check(e->prefix_reuse(0, third) == second.size(), mode, "third turn");
        // a thinking budget: the answer is cut and continued by a second prompt that holds it; the turn still ends at the first prompt
        for (uint32_t before : {500u, kLong}) {
            e->spec_abort(0);
            e->set_continuation(1);
            const auto cut = run(*e, first, before);
            std::vector<uint32_t> rest = first;
            rest.insert(rest.end(), cut.begin(), cut.end() - 4);
            rest.insert(rest.end(), {7u, 3u, 29u, 41u});
            e->set_continuation(2);
            check(e->prefix_reuse(0, rest) == rest.size() - 4u, mode, "cut answer: the second part keeps the first");
            run(*e, rest, kLong - before + 200u);
            e->set_continuation(0);
            check(e->prefix_reuse(0, second) == first.size(), mode, "cut answer: the prompt is kept");
            check(run(*e, second, 64) == want, mode, "cut answer: the reply equals the one after a short answer");
        }
        // a chat shortened twice: rows overwritten before the first cut are gone after it too, so the second cut reads afresh.
        // The lengths follow from the smallest ring: the first prompt laps it, the first cut fits it, the second ends in the lapped rows.
        const auto & m = static_cast<const muse_detail::MuseEngine &>(*e);
        const auto d = m.drafter_ring(m.sl(0)), t = m.model_ring(m.sl(0));
        const uint32_t ring = uint32_t(d.ring > 0 && d.ring < t.ring ? d.ring : t.ring), window = uint32_t(d.ring > 0 && d.ring < t.ring ? d.window : t.window);
        std::vector<uint32_t> text(2u * ring - window - 48u);
        for (size_t i = 0; i < text.size(); ++i) text[i] = uint32_t(1 + (i * 11 + i / 7) % 58);
        const std::vector<uint32_t> cut1(text.begin(), text.begin() + ring - 24), cut2(text.begin(), text.begin() + ring - window - 40);
        e->spec_abort(0);
        const auto fresh = run(*e, cut2, 64);
        e->spec_abort(0);
        run(*e, text, 1);
        check(e->prefix_reuse(0, cut1) == cut1.size() - 1u, mode, "first cut: the prompt is kept");
        run(*e, cut1, 1);
        check(e->prefix_reuse(0, cut2) == 0u, mode, "second cut: overwritten rows are not reused");
        check(run(*e, cut2, 64) == fresh, mode, "chat shortened twice: the reply equals a fresh one");
        auto off = make(false);
        run(*off, first, kLong);
        check(off->prefix_reuse(0, second) == 0u, mode, "cache off: nothing is kept");
    };
    test("plain", "", false, false);
    test("drafter", drafter, false, false);
    if (gpu_count >= 2) {
        test("layers", drafter, true, false);
        test("tp", drafter, false, true);
    }
    // Three slots on a card with room for one slot's K/V: a finished slot's kept K/V makes room for the next request, a running
    // slot's does not (16 GB, three users: "out of memory growing VMM KV cache to 128 tokens" with nothing running)
    if (muse_detail::MuseVmmBuffer::vmm_supported(0)) {
        using muse_detail::MuseVmmBuffer;
        static size_t limit = SIZE_MAX;
        const auto map_memory = MuseVmmBuffer::map_memory;
        MuseVmmBuffer::map_memory = [](CUmemGenericAllocationHandle * h, size_t bytes, const CUmemAllocationProp * prop) {
            return tqllm_cuda::dev_bytes_counter() + bytes > limit ? CUDA_ERROR_OUT_OF_MEMORY : cuMemCreate(h, bytes, prop, 0);
        };
        auto e = make_muse_engine_gguf(target, "", 131072u, drafter, "bf16", false, {}, {}, false, /*slots=*/3);
        const auto a = run(*e, first, 40), b = [&] { e->select_slot(1); return run(*e, second, 40); }();
        size_t one = tqllm_cuda::dev_bytes_counter();
        e->spec_abort(0);
        one -= tqllm_cuda::dev_bytes_counter();
        e->spec_abort(1);
        limit = tqllm_cuda::dev_bytes_counter() + one;
        e->select_slot(0);
        check(one > 0 && run(*e, first, 40) == a, "room for one", "first slot");
        e->select_slot(1);
        std::string error;
        try {
            e->set_ignore_eos(true);
            e->spec_begin(second, 40, 0);
        } catch (const std::exception & x) { error = x.what(); }
        check(error.empty() && e->prefix_reuse(0, second) == 0u, "room for one", "a finished slot makes room for the next request");
        if (error.empty()) {
            e->select_slot(2);
            try { e->spec_begin(first, 40, 0); } catch (const std::exception & x) { error = x.what(); }
            check(error.find("out of memory") != std::string::npos, "room for one", "a running slot keeps its K/V: the next one waits");
            e->spec_abort(2);
            e->select_slot(1);
            while (e->spec_advance()) {}
            check(e->spec_finish(nullptr) == b, "room for one", "the running answer is the same");
        }
        MuseVmmBuffer::map_memory = map_memory;
    }
    return fails;
}

}  // namespace tqllm
