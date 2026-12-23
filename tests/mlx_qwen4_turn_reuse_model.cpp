// Turn reuse of the Qwen4 Metal engine with a model (run by hand). Every resumed turn must give the text, steps, drafted
// and accepted tokens of a read of the same prompt from 0: next turns, the same prompt again, a turn after a cancelled answer,
// after another conversation, after an edit, and after the answer was read while idle. Two engines, one after the other: the
// first keeps no parked conversation, so an unrelated request between two prompts makes the second one a cold read.
// usage: test-mlx-qwen4-turn-reuse-model MODEL DRAFTER|- [history tokens, default 6000] [tokens per answer, default 48]
#include "engine_qwen4_mlx.hpp"
#include "tqllm/options.hpp"
#include "tqllm/tokenizer.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <thread>
#include <vector>

namespace {
struct Run {std::vector<uint32_t> out; std::array<uint64_t, 5> stats{};};
Run run(tqllm::Engine& e, const std::vector<uint32_t>& prompt, uint32_t count) {
    Run r;
    std::exception_ptr error;
    std::thread([&] {  // tqserve serves each request on its own thread
        try {
            e.spec_begin(prompt, count, 0);
            while (e.spec_advance()) {}
            r.out = e.spec_finish(r.stats.data());
        } catch (...) {error = std::current_exception();}
    }).join();
    if (error) std::rethrow_exception(error);
    return r;
}
int failures = 0;
void check(bool ok, const char* what) {std::printf("%s %s\n", ok ? "ok  " : "FAIL", what); if (!ok) ++failures;}
void same(const char* what, uint32_t reuse, uint32_t least, const Run& r, const Run& cold) {
    const bool text = r.out == cold.out, counts = std::equal(r.stats.begin(), r.stats.begin() + 3, cold.stats.begin()), resumed = reuse >= least;
    std::printf("%s %s: text %s, steps %llu / %llu, accepted %llu / %llu, reused %u, prefill %.2f s, %.2f s from 0\n",
                text && counts && resumed ? "ok  " : "FAIL", what, text ? "equal" : "DIFFERS", (unsigned long long) r.stats[0],
                (unsigned long long) cold.stats[0], (unsigned long long) r.stats[2], (unsigned long long) cold.stats[2], reuse,
                double(r.stats[4]) / 1e6, double(cold.stats[4]) / 1e6);
    if (!text || !counts || !resumed) ++failures;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {std::fprintf(stderr, "usage: test-mlx-qwen4-turn-reuse-model MODEL DRAFTER|- [history] [answer tokens]\n"); return 2;}
    const int history = argc > 3 ? std::atoi(argv[3]) : 6000;
    const uint32_t count = argc > 4 ? uint32_t(std::atoi(argv[4])) : 48;
    try {
        tqllm::Tokenizer tok; tok.load(argv[1]);
        auto records = [&](int tokens, int salt) {
            std::string doc;
            for (int n = 1; int(tok.encode(doc).size()) < tokens; n += 20)
                for (int k = n; k < n + 20; ++k)
                    doc += "Record " + std::to_string(k) + ": station " + std::to_string((k * 7 + salt) % 113) + " logged " + std::to_string(k * 13 % 97) +
                           " mm of rain and a wind of " + std::to_string(k * 5 % 31) + " knots.\n";
            return doc;
        };
        const std::string gen = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        auto message = [](const char* role, const std::string& text) {return "<|im_start|>" + std::string(role) + "\n" + text + "<|im_end|>\n";};
        auto answer = [&](const Run& r) {
            auto ids = r.out;
            while (!ids.empty() && tok.is_eog(ids.back())) ids.pop_back();
            return message("assistant", tok.decode(ids));  // as a client sends it back: no reasoning
        };
        tqllm::EngineOptions options;
        if (std::string(argv[2]) != "-") options.draft_model = argv[2];
        const uint32_t context = uint32_t(history) * 2 + 16384;
        const std::string system = message("system", "You answer from the records.\n" + records(1500, 3));
        const std::string h1 = system + message("user", records(history, 0) + "\nWhich station logged the most rain? Two sentences.");
        const auto p1 = tok.encode(h1 + gen), other = tok.encode(system.substr(0, 80) + records(1200, 40) + "<|im_end|>\n" + message("user", "Say hello.") + gen);
        const std::string long_answer = message("assistant", records(1400, 9));
        std::map<std::string, std::vector<uint32_t>> prompts;
        std::map<std::string, Run> cold;
        std::string h2, h3;
        {
            options.prompt_park = 0;
            auto e = tqllm::make_mlx_qwen4_engine(argv[1], "", context, 1, options);
            auto from0 = [&](const std::string& name, const std::vector<uint32_t>& p) {
                run(*e, other, 4);
                check(e->prefix_reuse(0, p) == 0, ("cold read: " + name).c_str());
                prompts[name] = p;
                return cold[name] = run(*e, p, count);
            };
            h2 = h1 + answer(from0("turn 1", p1)) + message("user", "And which record has the strongest wind? Two sentences.");
            h3 = h2 + answer(from0("turn 2", tok.encode(h2 + gen))) + message("user", records(600, 5) + "Compare these with the first records in one sentence.");
            const auto a3 = from0("turn 3", tok.encode(h3 + gen));
            from0("turn 4", tok.encode(h3 + answer(a3) + message("user", "Shorter, please.") + gen));
            from0("edited", tok.encode(system + message("user", records(history / 2, 1) + "\nWhich station is named first?") + gen));
            from0("long answer", tok.encode(h1 + long_answer + message("user", "Which record is the last one above?") + gen));
        }
        options.prompt_park = -1;
        auto e = tqllm::make_mlx_qwen4_engine(argv[1], "", context, 1, options);
        auto turn = [&](const char* what, const std::string& name, size_t least) {
            const auto& p = prompts.at(name);
            const uint32_t reuse = e->prefix_reuse(0, p);
            same(what, reuse, uint32_t(least), run(*e, p, count), cold.at(name));
        };
        const size_t most = p1.size() - 16, sys = tok.encode(system).size();
        turn("turn 1", "turn 1", 0);
        turn("turn 2", "turn 2", most);
        turn("turn 3", "turn 3", most);
        turn("turn 4", "turn 4", prompts["turn 2"].size());
        turn("turn 4 again", "turn 4", prompts["turn 2"].size());
        turn("back to turn 2", "turn 2", most);
        std::thread([&] {e->spec_begin(prompts["turn 3"], count, 0); e->spec_advance(); e->spec_advance(); e->spec_abort(0);}).join();
        turn("turn 3 after a cancelled answer", "turn 3", most);
        run(*e, other, 4);
        turn("turn 4 after another conversation", "turn 4", most);
        turn("another conversation on the same system message", "edited", sys);
        turn("turn 4 after it", "turn 4", most);
        check(!e->prefill_ahead(0, tok.encode(h1 + message("assistant", "Station 7."))), "a short answer is not read ahead");
        turn("turn 1 again", "turn 1", most);
        bool ahead = false;
        std::thread([&] {ahead = e->prefill_ahead(0, tok.encode(h1 + long_answer));}).join();
        check(ahead, "a long answer is read ahead");
        turn("the turn after a long answer", "long answer", p1.size() + 1000);
        turn("turn 2 instead of it", "turn 2", most);
    } catch (const std::exception& e) {std::fprintf(stderr, "FAIL %s\n", e.what()); return 1;}
    std::printf(failures ? "FAIL %d checks\n" : "PASS Qwen4 turn reuse: resumed turns equal cold reads\n", failures);
    return failures ? 1 : 0;
}
