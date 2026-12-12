// Qwen4 decode parity dump (needs TQLLM_TEST_MODEL=<model folder>; skips without it). Prefills a fixed prompt, then
// runs TQLLM_TEST_STEPS (default 48) single-token decode steps and writes each step's logits as FP32 [steps, vocab] to
// TQLLM_TEST_OUT.f32 and the fed token ids to TQLLM_TEST_OUT.ids.
// Without TQLLM_TEST_REF the run is greedy (its own argmax is fed back). With TQLLM_TEST_REF=<ids file> the reference
// ids are fed instead (teacher forcing), so a path that diverges at step k still sees the reference inputs afterwards
// and every step's logits stay comparable. Compare two dumps with tests/qwen4_decode_parity.py.
// Run once plain and once with TQLLM_DEBUG=q4_metal_decode; the last line reports how many steps each path served.
#include "qwen4.hpp"
#include "qwen4_probes.hpp"
#include "tokenizer_path.hpp"
#include "tqllm/tokenizer.hpp"
#include <mlx/mlx.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

namespace mx = mlx::core;
using namespace tqllm::mlx_backend;

int main() {
    const char* path = std::getenv("TQLLM_TEST_MODEL");
    const char* out = std::getenv("TQLLM_TEST_OUT");
    if (!path || !out) { std::printf("QWEN4_PARITY_SKIP (TQLLM_TEST_MODEL/OUT not set)\n"); return 0; }
    const int steps = std::getenv("TQLLM_TEST_STEPS") ? std::atoi(std::getenv("TQLLM_TEST_STEPS")) : 48;
    std::vector<uint32_t> ref;
    if (const char* rp = std::getenv("TQLLM_TEST_REF")) {
        std::ifstream in(rp, std::ios::binary | std::ios::ate);
        ref.resize(size_t(in.tellg()) / 4);
        in.seekg(0);
        in.read(reinterpret_cast<char*>(ref.data()), std::streamsize(ref.size() * 4));
        if (int(ref.size()) < steps) { std::printf("reference has %zu ids, need %d\n", ref.size(), steps); return 1; }
    }
    tqllm::Tokenizer tok;
    tok.load(tqllm::tokenizer_for(path, ""));
    const std::string prompt = "<|im_start|>user\nWrite an idiomatic C++20 iterative quicksort function with "
                               "median-of-three pivot selection and briefly explain its time and space complexity."
                               "<|im_end|>\n<|im_start|>assistant\n";
    const auto ids = tok.encode(prompt);
    Qwen4 model(path, int(ids.size()) + steps + 64);
    model.set_exact(true);
    model.reserve_kv(int(ids.size()) + steps + 16);
    auto logits = model.forward(std::span<const uint32_t>(ids));
    std::ofstream lf(std::string(out) + ".f32", std::ios::binary), idf(std::string(out) + ".ids", std::ios::binary);
    uint32_t next = mx::argmax(mx::reshape(logits, {-1}), -1).item<uint32_t>();
    const auto c0_raw = qwen4_path_counts().raw.load(), c0_mlx = qwen4_path_counts().mlx.load();
    std::vector<double> ms;
    // TQLLM_TEST_TAP=PREFIX (MLX path only: a stage tap turns the raw runner off): decode step 0's post-attention
    // residual, FFN input, MoE output and layer residual per layer but the last, F32, to PREFIX.mlx.f32; the layout of
    // TQLLM_DEBUG=q4d_dump:PREFIX (PREFIX.raw.f32)
    const char* tap_prefix = std::getenv("TQLLM_TEST_TAP");
    std::vector<std::vector<mx::array>> taps;
    for (int s = 0; s < steps; ++s) {
        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t feed = ref.empty() ? next : ref[size_t(s)];
        idf.write(reinterpret_cast<const char*>(&feed), 4);
        if (tap_prefix && s == 0)
            model.set_stage_tap([&](int l, const char* k, const mx::array& a) {
                static const char* keys[] = {"hc_attn_comb", "hc_ffn", "moe", "hc_ffn_comb"};
                for (int i = 0; i < 4; ++i)
                    if (std::string(k) == keys[i]) {
                        if (int(taps.size()) <= l) taps.resize(size_t(l) + 1);
                        taps[size_t(l)].push_back(mx::astype(a, mx::float32));
                    }
            });
        auto lg = mx::astype(mx::reshape(model.forward(std::span<const uint32_t>(&feed, 1)), {-1}), mx::float32);
        mx::eval(lg);
        if (tap_prefix && s == 0) {
            model.set_stage_tap(nullptr);
            std::ofstream tf(std::string(tap_prefix) + ".mlx.f32", std::ios::binary);
            for (size_t l = 0; l + 1 < taps.size(); ++l)
                for (auto& a : taps[l]) {
                    mx::eval(a);
                    tf.write(reinterpret_cast<const char*>(a.data<float>()), std::streamsize(a.nbytes()));
                }
        }
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        lf.write(reinterpret_cast<const char*>(lg.data<float>()), std::streamsize(lg.nbytes()));
        next = mx::argmax(lg, -1).item<uint32_t>();
    }
    std::sort(ms.begin(), ms.end());
    std::printf("QWEN4_PARITY prompt=%zu steps=%d vocab=%d raw_steps=%ld mlx_steps=%ld median_ms=%.3f\n", ids.size(),
                steps, model.vocabulary(), qwen4_path_counts().raw.load() - c0_raw,
                qwen4_path_counts().mlx.load() - c0_mlx, ms[ms.size() / 2]);
    return 0;
}
