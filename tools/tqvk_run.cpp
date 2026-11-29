// tqvk-run: greedy generation with the Vulkan backend (tqllm::Model over the engine the Vulkan build registers).
// Prints the text, the token ids (--ids) and prefill / decode token rates.
#include "backends/vulkan/engine_vulkan.hpp"
#include "tqllm/model.hpp"
#include "tqllm/options.hpp"
#include "tqllm/tokenizer.hpp"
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
                 "  --profile: GPU time per kernel of one decode step after the prompt\n"
                 "  --profile-prefill: GPU time per kernel of one prefill chunk of the prompt\n"
                 "  --moe-times: MoE decode time split into GPU segments and CPU experts (--max-tokens steps)\n";
}
using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }
}  // namespace

int main(int argc, char ** argv) {
    try {
        std::string path, prompt, force_path;
        uint32_t max_tokens = 64, context = 4096;
        bool raw = false, ids = false, ignore_eos = false, profile = false, profile_prefill = false, moe_times = false;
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
            else if (arg == "--force") force_path = value();
            else if (arg == "--profile") profile = true;
            else if (arg == "--profile-prefill") profile_prefill = true;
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
            auto engine = tqllm::make_vulkan_qwen35_engine(path, path, context, 1, tqllm::EngineOptions{});
            std::cout << tqllm::vulkan_profile_prefill(*engine, input);
            return 0;
        }
        if (profile) {  // GPU time per kernel of one decode step after the prompt
            auto engine = tqllm::make_vulkan_qwen35_engine(path, path, context, 1, tqllm::EngineOptions{});
            for (uint32_t i = 0; i < input.size(); ++i) engine->step(input[i], i, true, nullptr);
            std::cout << tqllm::vulkan_profile(*engine, input.back(), uint32_t(input.size()));
            return 0;
        }
        if (!force_path.empty()) {
            std::ifstream f(force_path);
            std::vector<uint32_t> forced;
            for (uint32_t id; f >> id;) forced.push_back(id);
            auto engine = tqllm::make_vulkan_qwen35_engine(path, path, context, 1, tqllm::EngineOptions{});
            const uint32_t n = uint32_t(input.size());
            if (n > 1) engine->prefill_state(std::vector<uint32_t>(input.begin(), input.end() - 1), 0);  // the path a normal run takes
            uint32_t cur = input[n - 1];
            int differ = 0;
            for (uint32_t i = 0; i < forced.size(); ++i) {
                const uint32_t ours = engine->step(cur, n - 1 + i, true, nullptr);
                auto l = tqllm::vulkan_last_logits(*engine);
                uint32_t t1 = 0, t2 = 1;
                if (l[t2] > l[t1]) std::swap(t1, t2);
                for (uint32_t v = 2; v < l.size(); ++v) {
                    if (l[v] > l[t1]) { t2 = t1; t1 = v; } else if (l[v] > l[t2]) t2 = v;
                }
                const bool same = ours == forced[i];
                differ += !same;
                std::cout << "pos " << i << " forced " << forced[i] << " ours " << ours << " top2 " << t2 << " margin " << (l[t1] - l[t2])
                          << " forced_gap " << (l[t1] - l[forced[i]]) << (same ? "" : "  <-- differs") << "\n";
                cur = forced[i];
            }
            std::cout << "forced " << forced.size() << " positions, our greedy differs at " << differ << "\n";
            return 0;
        }
        tqllm::Model model(path, path, context, 1, tqllm::EngineOptions{});
        const auto t1 = Clock::now();
        std::cerr << "engine: " << model.kernels() << "; load " << seconds(t0, t1) << " s\n";
        if (input.size() + max_tokens > model.context()) throw std::invalid_argument("prompt + max tokens exceed the context");
        const uint32_t n = uint32_t(input.size());
        const auto p0 = Clock::now();
        if (n > 1) model.prefill_state(std::vector<uint32_t>(input.begin(), input.end() - 1), 0);
        uint32_t next = model.forward(input[n - 1], n - 1, true);
        const auto p1 = Clock::now();
        std::vector<uint32_t> out;
        for (uint32_t i = 0; i < max_tokens; ++i) {
            out.push_back(next);
            if (!ignore_eos && tokenizer.is_eog(next)) break;
            if (i + 1 < max_tokens) next = model.forward(next, n + i, true);
        }
        const auto d1 = Clock::now();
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
