// The sizes and counts the engines and drafters read from a model file: a value that is negative, not a whole number, too
// large for its type or no number at all is refused, and the message names the key; so are sizes whose product does not
// fit and layers outside the model. 0 is refused or harmless, never a division by it. Files of metadata only; no weights are loaded.
#include "core/platform/os_file.hpp"
#include "engine/engine.hpp"
#include "spec/dflash2_drafter.hpp"

#include <cuda_runtime.h>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using S = std::string;
using Numbers = std::vector<std::pair<S, double>>;
using Texts = std::map<S, S>;
using Cases = std::vector<std::pair<Numbers, S>>;  // numbers to change together, a key the refusal names

static int failures = 0;
static fs::path file;

template <class T> static void put(S & o, T v) { o.append(reinterpret_cast<const char *>(&v), sizeof v); }
static void str(S & o, const S & s) { put<uint64_t>(o, s.size()); o += s; }

// `reals`: values that need not be whole numbers, always valid
// `layer`: the one entry of the drafter's target_layers array (kNone: no array); `embedding`: declare a small token table
constexpr int kNone = -1000;
static void write_model(const Texts & texts, const Numbers & numbers, int layer, bool embedding) {
    const bool layers = layer != kNone;
    S o = "GGUF";
    put<uint32_t>(o, 3); put<uint64_t>(o, embedding ? 1 : 0); put<uint64_t>(o, texts.size() + numbers.size() + (layers ? 1 : 0));
    for (const auto & [k, v] : texts) { str(o, k); put<uint32_t>(o, 8); str(o, v); }
    for (const auto & [k, v] : numbers) { str(o, k); put<uint32_t>(o, 12); put(o, v); }  // F64: holds every value tried here
    if (layers) { str(o, "dflash.target_layers"); put<uint32_t>(o, 9); put<uint32_t>(o, 5); put<uint64_t>(o, 1); put<int32_t>(o, layer); }
    if (embedding) { str(o, "token_embd.weight"); put<uint32_t>(o, 2); put<uint64_t>(o, 32); put<uint64_t>(o, 4); put<uint32_t>(o, 0); put<uint64_t>(o, 0); }
    o.resize((o.size() + 31) / 32 * 32 + 512);
    std::ofstream(file, std::ios::binary | std::ios::trunc) << o;
}

static S message(const std::function<void()> & load) {
    try { load(); } catch (const std::exception & e) { return e.what(); }
    return {};
}

static bool names(const S & m, const S & key) {  // the whole key, not the start of a longer one
    for (size_t at = m.find(key); at != S::npos; at = m.find(key, at + 1))
        if (at + key.size() == m.size() || S("abcdefghijklmnopqrstuvwxyz_.").find(m[at + key.size()]) == S::npos) return true;
    return false;
}

static void each_number(const S & what, const Texts & texts, const Numbers & numbers, const Numbers & reals, const std::function<void()> & load,
                        const Cases & cases, int layer = kNone, bool embedding = false) {
    auto with_reals = [&](Numbers n) { n.insert(n.end(), reals.begin(), reals.end()); return n; };
    write_model(texts, with_reals(numbers), layer, embedding);
    const S good = message(load);  // no weights in the file: at most a missing tensor
    for (const auto & [key, value] : numbers) {
        if (names(good, key)) { std::printf("FAIL: %s: %s = %g refused: %s\n", what.c_str(), key.c_str(), value, good.c_str()); ++failures; }
        for (const double bad : {-1.0, value + 0.5, value + 4294967296.0, 1e300}) {  // the third wraps to `value` in 32 bits
            Numbers n = numbers;
            for (auto & [k, v] : n) if (k == key) v = bad;
            write_model(texts, with_reals(n), layer, embedding);
            const S m = message(load);
            if (names(m, key)) continue;
            std::printf("FAIL: %s: %s = %g not refused (%s)\n", what.c_str(), key.c_str(), bad, m.empty() ? "loaded" : m.c_str());
            ++failures;
        }
        Numbers rest;
        for (const auto & kv : numbers) if (kv.first != key) rest.push_back(kv);
        Texts words = texts;
        for (const char * word : {"x", ""}) {
            words[key] = word;
            write_model(words, with_reals(rest), layer, embedding);
            if (!names(message(load), key)) { std::printf("FAIL: %s: the text '%s' as %s not refused\n", what.c_str(), word, key.c_str()); ++failures; }
        }
        rest.emplace_back(key, 0);
        write_model(texts, with_reals(rest), layer, embedding);
        message(load);
    }
    for (const auto & [changes, key] : cases) {
        Numbers n = numbers;
        for (const auto & [k, v] : changes) for (auto & [k0, v0] : n) if (k0.substr(k0.find('.') + 1) == k) v0 = v;
        write_model(texts, with_reals(n), layer, embedding);
        const S m = message(load);
        if (names(m, key)) continue;
        std::printf("FAIL: %s: sizes together out of range (%s) not refused (%s)\n", what.c_str(), key.c_str(), m.empty() ? "loaded" : m.c_str());
        ++failures;
    }
    std::printf("%s: %zu numbers, %zu cases\n", what.c_str(), numbers.size(), cases.size());
}

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 1 << 16);
    file = fs::temp_directory_path() / ("engine_numbers_" + std::to_string(tqllm::os::process_id()) + ".gguf");
    const S path = file.string();
    auto named = [](const S & prefix, Numbers n) { for (auto & [k, v] : n) k = prefix + k; return n; };

    const auto costs = [&] {
        std::vector<uint64_t> cost; uint64_t fixed = 0;
        tqllm::qwen35_split_costs(path, 64, 1, {}, cost, fixed);
    };
    const Numbers qwen = {{"block_count", 2}, {"nextn_predict_layers", 0}, {"embedding_length", 32}, {"attention.head_count", 2},
                          {"attention.head_count_kv", 1}, {"attention.key_length", 16}, {"rope.dimension_count", 16}, {"context_length", 64},
                          {"ssm.group_count", 2}, {"ssm.time_step_rank", 2}, {"ssm.state_size", 16}, {"ssm.inner_size", 32}, {"ssm.conv_kernel", 4},
                          {"full_attention_interval", 2}, {"feed_forward_length", 64}};
    each_number("qwen35", {{"general.architecture", "qwen35"}}, named("qwen35.", qwen),
                named("qwen35.", {{"rope.freq_base", 10000}, {"attention.layer_norm_rms_epsilon", 1e-6}}), costs,
                {{{{"attention.head_count", 65536}, {"attention.key_length", 65536}}, "head size"}, {{{"rope.dimension_count", 32}}, "head size"}, {{{"block_count", 2147483647}}, "block_count"},
                 {{{"ssm.time_step_rank", 65536}, {"ssm.inner_size", 65536}, {"ssm.state_size", 65536}}, "head size"}, {{{"ssm.time_step_rank", 3}}, "heads"},
                 {{{"attention.head_count", 3}, {"attention.head_count_kv", 2}}, "heads"}}, kNone, true);

    const Numbers draft = {{"embedding_length", 32}, {"feed_forward_length", 64}, {"attention.head_count", 2}, {"attention.head_count_kv", 1},
                           {"attention.key_length", 128}, {"block_size", 8}, {"conv_group_size", 8}, {"attention.sliding_window", 64},
                           {"selector_rank", 8}, {"selector_top_k", 16}, {"conv_kernel_size", 2}, {"block_count", 1}};
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) {
        std::puts("no device: the drafter and the engines that open one first are not checked");
    } else {
        each_number("DFlash2 drafter", {{"general.architecture", "dflash"}}, named("dflash.", draft),
                    {{"dflash.rope.freq_base", 10000}, {"tokenizer.ggml.mask_token_id", 1}},
                    [&] { tqllm::Dflash2Drafter d(path, 32, 4, 1e-6f, nullptr); },
                    {{{{"attention.head_count", 16777216}}, "attention.head_count"}, {{{"feed_forward_length", 2147483647}}, "feed_forward_length"},
                     {{{"block_count", 2147483647}}, "shape"}, {{{"conv_group_size", 5}}, "shape"},
                     {{{"attention.sliding_window", 2147483647}}, "shape"}}, 1);
        for (const int bad : {-1, 0, 2147483647}) {
            Numbers n = named("dflash.", draft);
            n.insert(n.end(), {{"dflash.rope.freq_base", 10000}, {"tokenizer.ggml.mask_token_id", 1}});
            write_model({{"general.architecture", "dflash"}}, n, bad, false);
            if (names(message([&] { tqllm::Dflash2Drafter d(path, 32, 4, 1e-6f, nullptr); }), "target_layers")) continue;
            std::printf("FAIL: DFlash2 drafter: target layer %d not refused\n", bad);
            ++failures;
        }
        each_number("minimax", {{"general.architecture", "minimax-m3"}}, named("minimax-m3.", {
            {"embedding_length", 32}, {"attention.head_count", 2}, {"attention.head_count_kv", 1}, {"attention.key_length", 16},
            {"rope.dimension_count", 16}, {"expert_count", 4}, {"expert_used_count", 2}, {"expert_feed_forward_length", 32},
            {"feed_forward_length", 64}, {"expert_shared_feed_forward_length", 32}, {"leading_dense_block_count", 1}, {"vocab_size", 4},
            {"indexer.head_count", 2}, {"indexer.key_length", 16}, {"indexer.top_k_blocks", 2}, {"indexer.block_size", 16},
            {"indexer.local_blocks", 1}, {"context_length", 64}, {"block_count", 2}}),
            named("minimax-m3.", {{"rope.freq_base", 10000}, {"expert_weights_scale", 1}, {"swiglu_alpha", 1}, {"swiglu_limit", 1}, {"attention.layer_norm_rms_epsilon", 1e-6}}),
            [&] { tqllm::make_minimax_engine(path, 64); },
            {{{{"attention.head_count", 65536}, {"attention.key_length", 65536}}, "attention.key_length"}, {{{"leading_dense_block_count", 2}}, "leading_dense_block_count"},
             {{{"expert_used_count", 5}}, "expert_used_count"}, {{{"block_count", 2147483647}}, "block_count"}, {{{"expert_count", 2147483647}}, "expert_count"},
             {{{"rope.dimension_count", 18}}, "rope.dimension_count"},
             {{{"indexer.head_count", 2147483647}}, "indexer.head_count"}, {{{"feed_forward_length", 2147483647}}, "width"},
             {{{"attention.head_count", 3}, {"attention.head_count_kv", 2}}, "attention.head_count_kv"},
             {{{"expert_count", 65536}, {"expert_used_count", 65536}, {"embedding_length", 65536}}, "expert_used_count"}});
        each_number("glm5next", {{"general.architecture", "glm5next"}}, named("glm5next.", {
            {"block_count", 2}, {"nextn_predict_layers", 0}, {"embedding_length", 32}, {"attention.head_count", 2}, {"leading_dense_block_count", 1},
            {"expert_count", 4}, {"expert_used_count", 2}, {"attention.q_lora_rank", 8}, {"attention.kv_lora_rank", 8},
            {"attention.key_length_mla", 16}, {"attention.value_length_mla", 16}, {"kda.head_dim", 16}, {"ssm.conv_kernel", 4},
            {"hyper_connection.sinkhorn_iterations", 2}, {"vocab_size", 4}, {"expert_feed_forward_length", 32}, {"feed_forward_length", 64},
            {"attention.indexer.top_k", 64}, {"expert_shared_feed_forward_length", 32}, {"attention.indexer.head_count", 32},
            {"attention.indexer.key_length", 32}, {"attention.indexer.kpool", 1}, {"hyper_connection.count", 4}}),
            named("glm5next.", {{"attention.layer_norm_rms_epsilon", 1e-6}, {"hyper_connection.epsilon", 1e-6}, {"kda.gate_lower_bound", 0}}),
            [&] { tqllm::make_glm5next_engine(path, 64); },
            {{{{"attention.head_count", 65536}, {"kda.head_dim", 65536}}, "kda.head_dim"}, {{{"leading_dense_block_count", 2}}, "leading_dense_block_count"},
             {{{"expert_used_count", 5}}, "expert_used_count"}, {{{"block_count", 2147483647}}, "block_count"}, {{{"expert_count", 2147483647}}, "expert_count"},
             {{{"nextn_predict_layers", 2}}, "nextn_predict_layers"},
             {{{"attention.kv_lora_rank", 2147483647}}, "attention.head_count"}, {{{"embedding_length", 2147483647}, {"expert_used_count", 1}}, "embedding_length"}});
        each_number("inkling2", {{"general.architecture", "inkling2-loop"}, {"inkling2-loop.attention.full_layers", "01"}}, named("inkling2-loop.", {
            {"embedding_length", 32}, {"block_count", 2}, {"attention.head_count", 2}, {"attention.head_count_kv", 1}, {"expert_count", 4},
            {"expert_used_count", 2}, {"expert_feed_forward_length", 32}, {"output_vocab_size", 4}, {"vocab_size", 4}, {"attention.sliding_window", 64},
            {"attention.relative_extent", 64}, {"loop.core_start", 0}, {"loop.core_end", 1}, {"loop.num_passes", 1}, {"loop.gate_rank", 4},
            {"attention.key_length", 128}, {"attention.relative_length", 16}, {"shortconv.l_cache", 4}, {"attn_res.block_size", 6}}),
            named("inkling2-loop.", {{"attention.layer_norm_rms_epsilon", 1e-6}, {"attention.qk_clip", 1}, {"attention.relative_clip", 1},
                {"attention.log_scale_alpha", 1}, {"attention.log_scale_floor", 0}, {"expert_weights_scale", 1}, {"expert_gate_softcap", 1},
                {"expert_up_softcap", 1}, {"final_logit_softcapping", 1}}), [&] { tqllm::make_inkling2_engine(path, 64, false); },
            {{{{"attention.head_count", 16777216}}, "attention.head_count"}, {{{"expert_used_count", 5}}, "shape"}, {{{"loop.core_end", 3}}, "block_count"},
             {{{"block_count", 3}}, "block_count"}, {{{"attention.sliding_window", 2147483647}}, "shape"}, {{{"embedding_length", 2147483647}}, "embedding_length"},
             {{{"expert_feed_forward_length", 2147483647}}, "expert_feed_forward_length"}});
    }
    fs::remove(file);
    if (failures) { std::printf("%d failed\n", failures); return 1; }
    std::puts("engine_numbers: ok");
}
