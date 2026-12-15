// tqvk-run: greedy generation with the Vulkan backend (tqllm::Model over the engine the Vulkan build registers).
// Prints the text, the token ids (--ids) and prefill / decode token rates.
#include "backends/vulkan/engine_vulkan.hpp"
#include "tqllm/model.hpp"
#include "tqllm/options.hpp"
#include "tqllm/tokenizer.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void usage() {
    std::cerr << "tqvk-run --model FILE.gguf --prompt TEXT [--raw] [--max-tokens 64] [--context 4096] [--ids] [--ignore-eos]\n"
                 "  --raw: the prompt is the exact text to continue (default: one user turn, thinking off)\n"
                 "  --prompt-file FILE: the prompt text from a file; --ids: print prompt and output token ids\n"
                 "  --force FILE: feed these output ids (e.g. another engine's greedy output) instead of our own and print,\n"
                 "  per position, our top-1 / top-2 logit margin and where our greedy choice differs\n"
                 "  --lookup: greedy Inkling decode with verified four-token prompt lookup (requires batched prefill)\n"
                 "  --verify-four FILE: check four-token Inkling verification and partial commits on forced IDs\n"
                 "  --profile: GPU time per kernel of one decode step after the prompt\n"
                 "  --profile-prefill: GPU time per kernel of one prefill chunk of the prompt\n"
                 "  --moe-times: MoE decode time split into GPU segments and CPU experts (--max-tokens steps)\n";
}
// Choose the longest previous suffix match, preferring the most recent continuation.
std::vector<uint32_t> lookup(const std::vector<uint32_t> & history) {
    const size_t n = history.size();
    if (n < 7) return {};
    const size_t first = n > 1024 ? n - 1024 : 0;
    for (size_t length = std::min<size_t>(8, n); length >= 4; --length) {
        for (size_t end = n - 3; end >= first + length; --end) {
            if (std::equal(history.end() - length, history.end(), history.begin() + end - length))
                return {history.back(), history[end], history[end + 1], history[end + 2]};
        }
    }
    return {};
}
using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }
}  // namespace

int main(int argc, char ** argv) {
    try {
        std::string path, prompt, force_path, verify_path, verify8_path, draft_path;
        uint32_t max_tokens = 64, context = 4096, repeats = 1;
        int draft_depth = 0;
        bool prompt_lookup = false, raw = false, ids = false, ignore_eos = false, profile = false, profile_prefill = false, moe_times = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto value = [&]() -> std::string {
                if (++i >= argc) throw std::invalid_argument("missing value for " + arg);
                return argv[i];
            };
            if (arg == "--model") path = value();
            else if (arg == "--prompt") prompt = value();
            else if (arg == "--prompt-file") {
                std::ifstream f(value(), std::ios::binary);
                prompt.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
            }
            else if (arg == "--max-tokens") max_tokens = uint32_t(std::stoul(value()));
            else if (arg == "--context") context = uint32_t(std::stoul(value()));
            else if (arg == "--raw") raw = true;
            else if (arg == "--ids") ids = true;
            else if (arg == "--ignore-eos") ignore_eos = true;
            else if (arg == "--lookup") prompt_lookup = true;
            else if (arg == "--force") force_path = value();
            else if (arg == "--verify-four") verify_path = value();
            else if (arg == "--verify-eight") verify8_path = value();
            else if (arg == "--profile") profile = true;
            else if (arg == "--profile-prefill") profile_prefill = true;
            else if (arg == "--draft-model" || arg == "-md") draft_path = value();
            else if (arg == "--draft-depth") draft_depth = std::stoi(value());
            else if (arg == "--repeats") repeats = uint32_t(std::stoul(value()));
            else if (arg == "--moe-times") moe_times = true;
            else { usage(); return 2; }
        }
        if (path.empty() || prompt.empty()) { usage(); return 2; }
        tqllm::Tokenizer tokenizer;
        tokenizer.load(path);
        const std::string text = raw ? prompt
                                     : "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        const auto input = tokenizer.encode(text);
        if (input.empty()) throw std::invalid_argument("empty prompt");
        const auto t0 = Clock::now();
        if (moe_times) {  // MoE: where a decode step's time goes (GPU segments vs CPU experts)
            auto engine = tqllm::make_vulkan_qwen35_engine(path, path, context, 1, tqllm::EngineOptions{});
            uint32_t next = 0;
            for (uint32_t i = 0; i < input.size(); ++i) next = engine->step(input[i], i, true, nullptr);
            const auto before = tqllm::vulkan_moe_seconds(*engine);
            const auto t0 = Clock::now();
            for (uint32_t i = 0; i < max_tokens; ++i) next = engine->step(next, uint32_t(input.size()) + i, true, nullptr);
            const double total = seconds(t0, Clock::now());
            const auto after = tqllm::vulkan_moe_seconds(*engine);
            std::cout << max_tokens << " decode steps: " << max_tokens / total << " tok/s; per step " << 1e3 * total / max_tokens
                      << " ms = GPU segments " << 1e3 * (after.first - before.first) / max_tokens << " ms + CPU experts "
                      << 1e3 * (after.second - before.second) / max_tokens << " ms; experts on the card "
                      << 100 * tqllm::vulkan_moe_hit_rate(*engine) << " % (" << engine->note << ")\n";
            return 0;
        }
        if (profile_prefill) {  // GPU time per kernel of one prefill chunk of the prompt
            const bool qwen4 = tqllm::vulkan_qwen4_supported(path);
            auto engine = qwen4 ? tqllm::make_vulkan_qwen4_engine(path, path, context, 1, tqllm::EngineOptions{})
                                : tqllm::make_vulkan_qwen35_engine(path, path, context, 1, tqllm::EngineOptions{});
            if (qwen4) {
                for (uint32_t i = 0; i < input.size(); ++i) engine->step(input[i], i, true, nullptr);
                std::vector<uint32_t> blk(8, input.back());
                for (size_t i = 0; i < 8 && i < input.size(); ++i) blk[i] = input[i];
                std::cout << tqllm::vulkan_qwen4_profile_b8(*engine, blk, uint32_t(input.size()));
            } else {
                std::cout << tqllm::vulkan_profile_prefill(*engine, input);
            }
            return 0;
        }
        if (profile) {  // GPU time per kernel of one decode step after the prompt
            const bool qwen4 = tqllm::vulkan_qwen4_supported(path);
            auto engine = qwen4 ? tqllm::make_vulkan_qwen4_engine(path, path, context, 1, tqllm::EngineOptions{})
                                : tqllm::make_vulkan_qwen35_engine(path, path, context, 1, tqllm::EngineOptions{});
            for (uint32_t i = 0; i < input.size(); ++i) engine->step(input[i], i, true, nullptr);
            std::cout << (qwen4 ? tqllm::vulkan_qwen4_profile(*engine, input.back(), uint32_t(input.size()))
                                : tqllm::vulkan_profile(*engine, input.back(), uint32_t(input.size())));
            return 0;
        }
        if (!verify8_path.empty()) {
            if (!tqllm::vulkan_qwen4_supported(path)) throw std::invalid_argument("verify-eight is for Qwen4 Vulkan");
            std::ifstream f(verify8_path);
            std::vector<uint32_t> forced;
            for (uint32_t id; f >> id;) forced.push_back(id);
            if (forced.size() < 8 || input.size() < 2) throw std::invalid_argument("verify-eight requires a prompt and >= 8 forced IDs");
            auto engine = tqllm::make_vulkan_qwen4_engine(path, path, context, 1, tqllm::EngineOptions{});
            const uint32_t pos = uint32_t(input.size() - 1);
            engine->prefill_state({input.begin(), input.end() - 1}, 0);
            std::vector<uint32_t> predictions;
            size_t n = 0, rounds = 0, passed = 0;
            double verify_seconds = 0, commit_seconds = 0, cold_verify_seconds = 0;
            while (n + 8 <= forced.size()) {
                uint32_t src[8];
                src[0] = n == 0 ? input.back() : forced[n - 1];
                for (int j = 1; j < 8; ++j) src[j] = forced[n + size_t(j - 1)];
                uint32_t next[8];
                const auto before = Clock::now();
                engine->verify(src, 8, pos + uint32_t(n), next);
                const auto after = Clock::now();
                const int keep = 1 + int((rounds * 3 + 4) % 8);  // tests partial commits (1..8) and full commit (8)
                engine->commit(keep);
                if (rounds) {
                    verify_seconds += seconds(before, after);
                    commit_seconds += seconds(after, Clock::now());
                } else cold_verify_seconds = seconds(before, after);
                for (int i = 0; i < keep; ++i) {
                    predictions.push_back(next[i]);
                    passed += next[i] == forced[n + size_t(i)];
                }
                n += size_t(keep);
                ++rounds;
            }
            const size_t warm = rounds > 1 ? rounds - 1 : 1;
            std::cout << "verify-eight " << rounds << " rounds, " << passed << '/' << n << " reference IDs"
                      << ", cold verify " << 1e3 * cold_verify_seconds << " ms"
                      << ", warm verify " << 1e3 * verify_seconds / warm << " ms/round"
                      << ", warm commit " << 1e3 * commit_seconds / warm << " ms/round\nverify_ids:";
            for (const auto id : predictions) std::cout << ' ' << id;
            std::cout << '\n';
            return 0;
        }
        if (!verify_path.empty()) {
            if (!tqllm::vulkan_inkling_supported(path)) throw std::invalid_argument("verify-four is for Inkling Vulkan");
            std::ifstream f(verify_path);
            std::vector<uint32_t> forced;
            for (uint32_t id; f >> id;) forced.push_back(id);
            if (forced.size() < 4 || input.size() < 2) throw std::invalid_argument("verify-four requires a prompt and forced IDs");
            auto engine = tqllm::make_vulkan_inkling_engine(path, path, context, 1, tqllm::EngineOptions{});
            const uint32_t pos = uint32_t(input.size() - 1);
            engine->prefill_state({input.begin(), input.end() - 1}, 0);
            std::vector<uint32_t> predictions;
            size_t n = 0, rounds = 0, passed = 0;
            double verify_seconds = 0, commit_seconds = 0, cold_verify_seconds = 0;
            while (n + 4 <= forced.size()) {
                const uint32_t src[] = {n == 0 ? input.back() : forced[n - 1], forced[n], forced[n + 1], forced[n + 2]};
                uint32_t next[4];
                const auto before = Clock::now();
                engine->verify(src, 4, pos + uint32_t(n), next);
                const auto after = Clock::now();
                const int keep = 1 + int(rounds % 4);
                engine->commit(keep);
                if (rounds) {
                    verify_seconds += seconds(before, after);
                    commit_seconds += seconds(after, Clock::now());
                } else cold_verify_seconds = seconds(before, after);
                for (int i = 0; i < keep; ++i) {
                    predictions.push_back(next[i]);
                    passed += next[i] == forced[n + size_t(i)];
                }
                n += size_t(keep);
                ++rounds;
            }
            engine->synchronize();
            const size_t warm = rounds > 1 ? rounds - 1 : 1;
            std::cout << "verify-four " << rounds << " rounds, " << passed << '/' << n << " reference IDs"
                      << ", cold verify " << 1e3 * cold_verify_seconds << " ms"
                      << ", warm verify " << 1e3 * verify_seconds / warm << " ms/round"
                      << ", warm commit " << 1e3 * commit_seconds / warm << " ms/round\nverify_ids:";
            for (const auto id : predictions) std::cout << ' ' << id;
            std::cout << '\n';
            return 0;
        }
        if (!force_path.empty()) {
            std::ifstream f(force_path);
            std::vector<uint32_t> forced;
            for (uint32_t id; f >> id;) forced.push_back(id);
            const bool inkling = tqllm::vulkan_inkling_supported(path);
            const bool qwen4 = !inkling && tqllm::vulkan_qwen4_supported(path);
            const auto make_engine = inkling ? &tqllm::make_vulkan_inkling_engine
                                             : (qwen4 ? &tqllm::make_vulkan_qwen4_engine : &tqllm::make_vulkan_qwen35_engine);
            auto engine = make_engine(path, path, context, 1, tqllm::EngineOptions{});
            const uint32_t n = uint32_t(input.size());
            if (n > 1) engine->prefill_state(std::vector<uint32_t>(input.begin(), input.end() - 1), 0);  // the path a normal run takes
            uint32_t cur = input[n - 1];
            int differ = 0;
            for (uint32_t i = 0; i < forced.size(); ++i) {
                const uint32_t ours = engine->step(cur, n - 1 + i, true, nullptr);
                auto l = inkling ? tqllm::vulkan_inkling_last_logits(*engine)
                                 : (qwen4 ? tqllm::vulkan_qwen4_last_logits(*engine) : tqllm::vulkan_last_logits(*engine));
                uint32_t t1 = 0, t2 = 1;
                if (l[t2] > l[t1]) std::swap(t1, t2);
                for (uint32_t v = 2; v < l.size(); ++v) {
                    if (l[v] > l[t1]) { t2 = t1; t1 = v; } else if (l[v] > l[t2]) t2 = v;
                }
                if (forced[i] >= l.size()) throw std::invalid_argument("forced token exceeds vocabulary");
                const bool same = ours == forced[i];
                differ += !same;
                std::cout << "pos " << i << " forced " << forced[i] << " ours " << ours << " top2 " << t2 << " margin " << (l[t1] - l[t2])
                          << " forced_gap " << (l[t1] - l[forced[i]]) << (same ? "" : "  <-- differs") << "\n";
                cur = forced[i];
            }
            std::cout << "forced " << forced.size() << " positions, our greedy differs at " << differ << "\n";
            return 0;
        }
        if (prompt_lookup && !tqllm::vulkan_inkling_supported(path)) throw std::invalid_argument("lookup requires Inkling Vulkan");
        tqllm::EngineOptions opts;
        opts.draft_model = draft_path;
        tqllm::Model model(path, path, context, 1, opts);
        const auto t1 = Clock::now();
        std::cerr << "engine: " << model.kernels() << "; load " << seconds(t0, t1) << " s\n";
        if (input.size() + max_tokens > model.context()) throw std::invalid_argument("prompt + max tokens exceed the context");
        if (model.has_drafter()) {
            model.set_ignore_eos(ignore_eos);
            std::vector<uint32_t> out;
            for (uint32_t rep = 0; rep < repeats; ++rep) {
                uint64_t stats[5] = {};
                out = model.generate_spec(input, max_tokens, draft_depth, stats);
                const double pref_s = double(stats[4]) / 1e6;
                const double dec_s = double(stats[3]) / 1e6;
                const double dec_toks = out.size() > 1 ? double(out.size() - 1) : 0.0;
                const double acc_len = stats[0] > 1 ? dec_toks / double(stats[0] - 1) : 0.0;
                std::cerr << "run " << (rep + 1) << "/" << repeats << ": prefill " << input.size() << " tok in " << pref_s
                          << " s (" << (pref_s > 0 ? input.size() / pref_s : 0.0) << " tok/s), decode " << dec_toks
                          << " tok in " << dec_s << " s (" << (dec_s > 0 ? dec_toks / dec_s : 0.0)
                          << " tok/s), rounds=" << (stats[0] > 0 ? stats[0] - 1 : 0) << ", drafted=" << stats[1]
                          << ", accepted=" << stats[2] << " (mean " << acc_len << " tok/round)\n";
            }
            std::cout << tokenizer.decode(out) << "\n";
            if (ids) {
                std::cout << "prompt_ids:";
                for (auto t : input) std::cout << ' ' << t;
                std::cout << "\noutput_ids:";
                for (auto t : out) std::cout << ' ' << t;
                std::cout << "\n";
            }
            return 0;
        }
        const uint32_t n = uint32_t(input.size());
        const auto p0 = Clock::now();
        if (n > 1) model.prefill_state(std::vector<uint32_t>(input.begin(), input.end() - 1), 0);
        uint32_t next = model.forward(input[n - 1], n - 1, true);
        const auto p1 = Clock::now();
        std::vector<uint32_t> out;
        auto history = prompt_lookup ? input : std::vector<uint32_t>{};
        uint32_t rounds = 0, accepted = 0;
        if (max_tokens) out.push_back(next);
        while (out.size() < max_tokens && (ignore_eos || !tokenizer.is_eog(out.back()))) {
            const auto pos = n + uint32_t(out.size()) - 1;
            if (prompt_lookup) history.push_back(out.back());
            const auto candidates = prompt_lookup && max_tokens - out.size() >= 4 ? lookup(history) : std::vector<uint32_t>{};
            if (candidates.empty()) {
                out.push_back(model.forward(out.back(), pos, true));
                continue;
            }
            std::vector<uint32_t> predictions;
            model.verify(candidates, pos, predictions);
            ++rounds;
            uint32_t keep = 0;
            for (uint32_t j = 0; j < 4; ++j) {
                if (j) history.push_back(candidates[j]);
                out.push_back(predictions[j]);
                ++keep;
                if (!ignore_eos && tokenizer.is_eog(out.back())) break;
                if (j == 3 || predictions[j] != candidates[j + 1]) break;
                ++accepted;
            }
            model.commit(int(keep));
        }
        const auto d1 = Clock::now();
        model.synchronize();
        if (prompt_lookup) std::cerr << "lookup rounds " << rounds << ", accepted draft IDs " << accepted << "\n";
        std::cout << tokenizer.decode(out) << "\n";
        if (ids) {
            std::cout << "prompt_ids:";
            for (auto t : input) std::cout << ' ' << t;
            std::cout << "\noutput_ids:";
            for (auto t : out) std::cout << ' ' << t;
            std::cout << "\n";
        }
        const double pf = seconds(p0, p1), dc = seconds(p1, d1);
        std::cerr << "prompt " << n << " tokens, prefill " << (n / pf) << " tok/s; decode " << (out.size() - 1) << " tokens "
                  << (out.size() > 1 ? double(out.size() - 1) / dc : 0.) << " tok/s\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "tqvk-run: " << e.what() << '\n';
        return 1;
    }
}
