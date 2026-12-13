// Qwen4 prefill profiler (needs TQLLM_TEST_MODEL=<model folder>; run by hand under the GPU lock): tokenises the
// bench_ab.py prefill prompt TQLLM_TEST_CASE (2k_cold, 2k_warm, 8k, 32k, 64k; comma list) with the model's tokenizer in
// a chat frame, then prefills it as the engine does (--exact on, warm_up, 4096-row chunks, 3 GB cache limit) and
// prints the wall ms of every chunk. TQLLM_TEST_REPS (default 2) repeats each case; TQLLM_TEST_CHUNK overrides the
// chunk; TQLLM_TEST_STAGES=1 adds the synchronising per-stage times (intrusive). TQLLM_TEST_IDS=FILE writes the ids.
#include "qwen4.hpp"
#include "tqllm/tokenizer.hpp"
#include <mlx/mlx.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace mx = mlx::core;
using namespace tqllm::mlx_backend;

static std::string make_text(int words, uint32_t seed) {
    static const char* vocab[] = {"matrix", "kernel", "memory", "stream", "cache", "prefill", "decode", "vector",
                                  "tensor", "buffer", "shader", "thread", "signal", "packet", "module", "bridge",
                                  "offset", "stride", "window", "layout", "header", "cursor", "branch", "target",
                                  "sample", "metric", "report", "status", "server", "client", "worker", "engine"};
    std::string out;
    uint64_t x = seed;
    for (int i = 0; i < words; ++i) {
        x = (x * 1103515245ull + 12345ull) & 0x7FFFFFFFull;
        if (i) out += ' ';
        out += vocab[(x >> 16) % 32];
    }
    return out + "\n\nSummarize the dominant theme in one short sentence.";
}

int main() {
    const char* path = std::getenv("TQLLM_TEST_MODEL");
    if (!path) { std::printf("QWEN4_PFPROF_SKIP (TQLLM_TEST_MODEL not set)\n"); return 0; }
    const std::string cases = std::getenv("TQLLM_TEST_CASE") ? std::getenv("TQLLM_TEST_CASE") : "8k";
    const int reps = std::getenv("TQLLM_TEST_REPS") ? std::atoi(std::getenv("TQLLM_TEST_REPS")) : 2;
    const bool stages = std::getenv("TQLLM_TEST_STAGES") && std::atoi(std::getenv("TQLLM_TEST_STAGES"));
    const std::map<std::string, std::pair<int, uint32_t>> table{
        {"2k_cold", {1900, 101}}, {"2k_warm", {1900, 202}}, {"8k", {7800, 303}}, {"32k", {31000, 404}}, {"64k", {62000, 505}}};
    tqllm::Tokenizer tok;
    tok.load(path);
    Qwen4 model(path, 80000);
    model.set_exact(true);
    const auto max_ws = std::get<size_t>(mx::device_info(mx::Device::gpu).at("max_recommended_working_set_size"));
    const int chunk = std::getenv("TQLLM_TEST_CHUNK") ? std::atoi(std::getenv("TQLLM_TEST_CHUNK"))
                                                      : (max_ws >= (size_t(28) << 30) ? 4096 : 2048);
    model.warm_up(1, chunk);
    const size_t cache_mb = std::getenv("TQLLM_TEST_CACHE_MB") ? size_t(std::atol(std::getenv("TQLLM_TEST_CACHE_MB"))) : 3072;
    mx::set_cache_limit(cache_mb << 20);
    if (const char* pw = std::getenv("TQLLM_TEST_PREWARM")) {  // rows of pseudo-random ids prefilled once before the cases
        std::vector<uint32_t> w(size_t(std::atoi(pw)));
        uint32_t x = 12345;
        for (auto& t : w) { x = x * 1103515245u + 12345u; t = 1000 + (x >> 8) % 40000; }
        model.reset();
        model.reserve_kv(int(w.size()) + 64);
        for (size_t at = 0; at < w.size(); at += size_t(chunk))
            mx::eval(model.forward(std::span<const uint32_t>(w).subspan(at, std::min(size_t(chunk), w.size() - at))));
    }
    std::stringstream ss(cases);
    for (std::string name; std::getline(ss, name, ',');) {
        const auto it = table.find(name);
        if (it == table.end()) { std::printf("unknown case %s\n", name.c_str()); return 1; }
        const std::string text = "<|im_start|>user\n" + make_text(it->second.first, it->second.second) +
                                 "<|im_end|>\n<|im_start|>assistant\n<think>\n";
        const auto ids = tok.encode(text);
        if (const char* f = std::getenv("TQLLM_TEST_IDS")) {
            std::ofstream o(std::string(f) + "." + name, std::ios::binary);
            o.write(reinterpret_cast<const char*>(ids.data()), std::streamsize(ids.size() * 4));
        }
        for (int r = 0; r < reps; ++r) {
            model.reset();
            model.release_kv();
            model.reserve_kv(int(ids.size()) + 16 + 32);
            model.profile_stages(stages);
            std::map<std::string, double> tot;
            double sum = 0;
            for (size_t at = 0; at < ids.size(); at += size_t(chunk)) {
                const size_t take = std::min(size_t(chunk), ids.size() - at);
                if (at + take < ids.size())
                    model.prefetch_next(std::span<const uint32_t>(ids).subspan(at + take, std::min(size_t(chunk), ids.size() - at - take)));
                const auto t0 = std::chrono::steady_clock::now();
                auto lg = model.forward(std::span<const uint32_t>(ids).subspan(at, take));
                mx::eval(lg);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                sum += ms;
                std::printf("PFP %s r=%d at=%zu take=%zu ms=%.2f", name.c_str(), r, at, take, ms);
                if (stages)
                    for (const auto& [k, v] : model.stage_timings()) { std::printf(" %s=%.1f", k.c_str(), v); tot[k] += v; }
                std::printf("\n");
            }
            std::printf("PFP_TOTAL %s r=%d n=%zu ms=%.1f tps=%.1f", name.c_str(), r, ids.size(), sum, 1000.0 * double(ids.size()) / sum);
            for (const auto& [k, v] : tot) std::printf(" %s=%.1f", k.c_str(), v);
            std::printf("\n");
            std::fflush(stdout);
        }
    }
    return 0;
}
