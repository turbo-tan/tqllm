// The sizes and counts the engines and drafters read from a model file: a value that is negative, not a whole number, too
// large for its type or no number at all is refused, and the message names the key; so are sizes whose product does not
// fit and layers outside the model. 0 is refused or harmless, never a division by it. Files of metadata only; no weights are loaded.
#include "core/platform/os_file.hpp"
#include "engine/engine.hpp"
#include "models/inkling2/loop/inkling2_self_spec.hpp"
#include "models/qwen/qwen35/qwen35_engine.hpp"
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
using Cases = std::vector<std::pair<Numbers, S>>;  // numbers to change together, a key the refusal names; no key: valid
struct Tensor { S name; std::vector<uint64_t> ne; };             // the one tensor a file declares; no name: none

static int failures = 0;
static fs::path file;

template <class T> static void put(S & o, T v) { o.append(reinterpret_cast<const char *>(&v), sizeof v); }
static void str(S & o, const S & s) { put<uint64_t>(o, s.size()); o += s; }

// `reals`: values that need not be whole numbers, always valid
// `layer`: the one entry of the drafter's target_layers array (kNone: no array)
constexpr int kNone = -1000;
static void write_model(const Texts & texts, const Numbers & numbers, int layer, const Tensor & tensor) {
    const bool layers = layer != kNone;
    S o = "GGUF";
    put<uint32_t>(o, 3); put<uint64_t>(o, tensor.name.empty() ? 0 : 1); put<uint64_t>(o, texts.size() + numbers.size() + (layers ? 1 : 0));
    for (const auto & [k, v] : texts) { str(o, k); put<uint32_t>(o, 8); str(o, v); }
    for (const auto & [k, v] : numbers) { str(o, k); put<uint32_t>(o, 12); put(o, v); }  // F64: holds every value tried here
    if (layers) { str(o, "dflash.target_layers"); put<uint32_t>(o, 9); put<uint32_t>(o, 5); put<uint64_t>(o, 1); put<int32_t>(o, layer); }
    if (!tensor.name.empty()) {
        str(o, tensor.name); put<uint32_t>(o, uint32_t(tensor.ne.size()));
        for (const uint64_t n : tensor.ne) put(o, n);
        put<uint32_t>(o, 0); put<uint64_t>(o, 0);
    }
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
                        const Cases & cases, int layer = kNone, const Tensor & tensor = {}) {
    auto with_reals = [&](Numbers n) { n.insert(n.end(), reals.begin(), reals.end()); return n; };
    write_model(texts, with_reals(numbers), layer, tensor);
    const S good = message(load);  // no weights in the file: at most a missing tensor
    std::printf("%s: %s\n", what.c_str(), good.empty() ? "read" : good.c_str());
    for (const auto & [key, value] : numbers) {
        if (names(good, key)) { std::printf("FAIL: %s: %s = %g refused: %s\n", what.c_str(), key.c_str(), value, good.c_str()); ++failures; }
        for (const double bad : {-1.0, value + 0.5, value + 4294967296.0, 1e300}) {  // the third wraps to `value` in 32 bits
            Numbers n = numbers;
            for (auto & [k, v] : n) if (k == key) v = bad;
            write_model(texts, with_reals(n), layer, tensor);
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
            write_model(words, with_reals(rest), layer, tensor);
            if (!names(message(load), key)) { std::printf("FAIL: %s: the text '%s' as %s not refused\n", what.c_str(), word, key.c_str()); ++failures; }
        }
        rest.emplace_back(key, 0);
        write_model(texts, with_reals(rest), layer, tensor);
        message(load);
    }
    for (const auto & [changes, key] : cases) {
        Numbers n = numbers;
        for (const auto & [k, v] : changes) for (auto & [k0, v0] : n) if (k0.substr(k0.find('.') + 1) == k) v0 = v;
        write_model(texts, with_reals(n), layer, tensor);
        const S m = message(load);
        if (key.empty() && m != good) { std::printf("FAIL: %s: valid numbers refused: %s\n", what.c_str(), m.c_str()); ++failures; }
        if (key.empty() || names(m, key)) continue;
        std::printf("FAIL: %s: sizes together out of range (%s) not refused (%s)\n", what.c_str(), key.c_str(), m.empty() ? "loaded" : m.c_str());
        ++failures;
    }
    std::printf("%s: %zu numbers, %zu cases\n", what.c_str(), numbers.size(), cases.size());
}

// config.json of Inkling 2's drafter folder
static void inkling2_draft() {
    const fs::path dir = file.string() + ".d";
    fs::create_directories(dir);
    const std::vector<std::pair<S, S>> good = {{"hidden_size", "32"}, {"head_dim", "128"}, {"num_key_value_heads", "8"}, {"num_attention_heads", "32"},
        {"num_hidden_layers", "5"}, {"intermediate_size", "64"}, {"sliding_window", "64"}, {"conv_group_size", "16"}, {"mask_token_id", "1"}, {"block_size", "8"},
        {"conv_kernel_size", "2"}, {"selector_top_k", "16"}, {"selector_rank", "256"}};
    auto load = [&](const S & key, const S & value) {
        S a, b;
        for (size_t i = 0; i < good.size(); ++i) (i < 7 ? a : b) += "\"" + good[i].first + "\": " + (good[i].first == key ? value : good[i].second) + ", ";
        std::ofstream(dir / "config.json", std::ios::trunc) << "{" + a + "\"dflash_config\": {" + b +
            "\"target_layer_ids\": [5, 23, 41, 48], \"selector_softcap_mode\": \"after_correction\"}}";
        return message([&] { tqllm::inkling2_selfspec::read_dflash2_config(dir.string(), 32, 8, 8); });
    };
    if (const S m = load("", ""); !m.empty()) { std::printf("FAIL: inkling2 DFlash2 config: refused: %s\n", m.c_str()); ++failures; }
    std::vector<std::pair<S, S>> bad = {{"num_hidden_layers", "2147483647"}, {"num_attention_heads", "16777216"}, {"intermediate_size", "1073741824"}};
    for (const auto & [key, value] : good) for (const char * v : {"-1", "1.5", "4294967304", "\"x\""}) bad.emplace_back(key, v);
    for (const auto & [key, value] : bad)
        if (!names(load(key, value), key)) { std::printf("FAIL: inkling2 DFlash2 config: %s = %s not refused\n", key.c_str(), value.c_str()); ++failures; }
    std::printf("inkling2 DFlash2 config: %zu numbers\n", good.size());
    fs::remove_all(dir);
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
                 {{{"attention.head_count", 3}, {"attention.head_count_kv", 2}}, "heads"},
                 {{{"nextn_predict_layers", 2}}, "block_count"}, {{{"feed_forward_length", 0}}, "feed_forward_length"}}, kNone, {"token_embd.weight", {32, 4}});
    {   // a token table written with four sizes, the last two 1
        Numbers n = named("qwen35.", qwen);
        n.insert(n.end(), {{"qwen35.rope.freq_base", 10000}, {"qwen35.attention.layer_norm_rms_epsilon", 1e-6}});
        write_model({{"general.architecture", "qwen35"}}, n, kNone, {"token_embd.weight", {32, 4, 1, 1}});
        if (const S m = message(costs); !m.empty()) { std::printf("FAIL: qwen35: a token table of four sizes refused: %s\n", m.c_str()); ++failures; }
    }

    const Numbers draft = {{"embedding_length", 32}, {"feed_forward_length", 64}, {"attention.head_count", 2}, {"attention.head_count_kv", 1},
                           {"attention.key_length", 128}, {"block_size", 8}, {"conv_group_size", 8}, {"attention.sliding_window", 64},
                           {"selector_rank", 8}, {"selector_top_k", 16}, {"conv_kernel_size", 2}, {"block_count", 1}};
    const auto with_mask = [&] { Numbers n = named("dflash.", draft); n.emplace_back("tokenizer.ggml.mask_token_id", 1); return n; }();
    const Cases draft_cases = {{{{"attention.head_count", 16777216}}, "attention.head_count"}, {{{"feed_forward_length", 2147483647}}, "feed_forward_length"},
                               {{{"ggml.mask_token_id", 3}}, ""}, {{{"ggml.mask_token_id", 4}}, "tokenizer.ggml.mask_token_id"}};
    auto target_layers = [&](const S & what, const std::function<void()> & load, const std::vector<int> & good, const std::vector<int> & bad) {
        Numbers n = with_mask;
        n.emplace_back("dflash.rope.freq_base", 10000);
        for (const auto & [ids, valid] : {std::pair(good, true), std::pair(bad, false)})
            for (const int id : ids) {
                write_model({{"general.architecture", "dflash"}}, n, id, {});
                if (names(message(load), "target_layers") != valid) continue;
                std::printf("FAIL: %s: target layer %d %s\n", what.c_str(), id, valid ? "refused" : "not refused");
                ++failures;
            }
    };
    // the qwen35 engine's own drafter: a target of 4 layers and 4 tokens
    const auto qwen_draft = [&] {
        tqllm::qwen35_detail::Config target{};
        target.hidden = 32; target.layers = 4; target.vocab = 4;
        tqllm::qwen35_detail::DFlash d;
        tqllm::qwen35_detail::read_dflash_numbers(d, tqllm::gguf_open(path), target, {}, 16);
    };
    each_number("qwen35 DFlash drafter", {{"general.architecture", "dflash"}}, with_mask, {}, qwen_draft, draft_cases, 1);
    target_layers("qwen35 DFlash drafter", qwen_draft, {0, 3}, {-1, 4, 2147483647});
    inkling2_draft();
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) {
        std::puts("no device: the drafter and the engines that open one first are not checked");
    } else {
        const auto shared_draft = [&] { tqllm::Dflash2Drafter d(path, 32, 4, 1e-6f, nullptr); };
        Cases cases = draft_cases;
        cases.insert(cases.end(), {{{{"block_count", 2147483647}}, "shape"}, {{{"conv_group_size", 5}}, "shape"}, {{{"attention.sliding_window", 2147483647}}, "shape"}});
        each_number("DFlash2 drafter", {{"general.architecture", "dflash"}}, with_mask, {{"dflash.rope.freq_base", 10000}}, shared_draft, cases, 1);
        target_layers("DFlash2 drafter", shared_draft, {1, 4}, {-1, 0, 2147483647});
#ifdef TQLLM_HAS_MOE_ENGINES
        each_number("minimax", {{"general.architecture", "minimax-m3"}}, named("minimax-m3.", {
            {"embedding_length", 32}, {"attention.head_count", 2}, {"attention.head_count_kv", 1}, {"attention.key_length", 16},
            {"rope.dimension_count", 16}, {"expert_count", 4}, {"expert_used_count", 2}, {"expert_feed_forward_length", 32},
            {"feed_forward_length", 64}, {"expert_shared_feed_forward_length", 32}, {"leading_dense_block_count", 1}, {"vocab_size", 4},
            {"indexer.head_count", 2}, {"indexer.key_length", 16}, {"indexer.top_k_blocks", 2}, {"indexer.block_size", 16},
            {"indexer.local_blocks", 1}, {"context_length", 64}, {"block_count", 2}}),
            named("minimax-m3.", {{"rope.freq_base", 10000}, {"expert_weights_scale", 1}, {"swiglu_alpha", 1}, {"swiglu_limit", 1}, {"attention.layer_norm_rms_epsilon", 1e-6}}),
            [&] { tqllm::make_minimax_engine(path, 64); },
            {{{{"attention.head_count", 65536}, {"attention.key_length", 65536}}, "attention.key_length"}, {{{"leading_dense_block_count", 2}}, ""},
             {{{"leading_dense_block_count", 3}, {"block_count", 1}}, ""},  // the first layers of a model, all of them dense
             {{{"expert_used_count", 5}}, "expert_used_count"}, {{{"block_count", 2147483647}}, "block_count"}, {{{"expert_count", 2147483647}}, "expert_count"},
             {{{"rope.dimension_count", 18}}, "rope.dimension_count"},
             {{{"indexer.head_count", 2147483647}}, "indexer.head_count"}, {{{"feed_forward_length", 2147483647}}, "width"},
             {{{"attention.head_count", 3}, {"attention.head_count_kv", 2}}, "attention.head_count_kv"},
             {{{"expert_count", 65536}, {"expert_used_count", 65536}, {"embedding_length", 65536}}, "expert_used_count"}});
        const Numbers glm = named("glm5next.", {
            {"block_count", 2}, {"nextn_predict_layers", 0}, {"embedding_length", 32}, {"attention.head_count", 2}, {"leading_dense_block_count", 1},
            {"expert_count", 4}, {"expert_used_count", 2}, {"attention.q_lora_rank", 8}, {"attention.kv_lora_rank", 8},
            {"attention.key_length_mla", 16}, {"attention.value_length_mla", 16}, {"kda.head_dim", 16}, {"ssm.conv_kernel", 4},
            {"hyper_connection.sinkhorn_iterations", 2}, {"vocab_size", 4}, {"expert_feed_forward_length", 32}, {"feed_forward_length", 64},
            {"attention.indexer.top_k", 64}, {"expert_shared_feed_forward_length", 32}, {"attention.indexer.head_count", 32},
            {"attention.indexer.key_length", 32}, {"attention.indexer.kpool", 1}, {"hyper_connection.count", 4}});
        // the older name of kpool holds 0: not read beside kpool
        const Numbers glm_reals = named("glm5next.", {{"attention.layer_norm_rms_epsilon", 1e-6}, {"hyper_connection.epsilon", 1e-6}, {"kda.gate_lower_bound", 0},
                                                      {"attention.indexer.block_size", 0}});
        const auto load_glm = [&] { tqllm::make_glm5next_engine(path, 64); };
        each_number("glm5next", {{"general.architecture", "glm5next"}}, glm, glm_reals, load_glm,
            {{{{"attention.head_count", 65536}, {"kda.head_dim", 65536}}, "kda.head_dim"}, {{{"leading_dense_block_count", 2}}, "leading_dense_block_count"},
             {{{"expert_used_count", 5}}, "expert_used_count"}, {{{"block_count", 2147483647}}, "block_count"}, {{{"expert_count", 2147483647}}, "expert_count"},
             {{{"nextn_predict_layers", 2}}, "nextn_predict_layers"}, {{{"attention.indexer.kpool", 0}}, ""},
             {{{"attention.kv_lora_rank", 2147483647}}, "attention.head_count"}, {{{"embedding_length", 2147483647}, {"expert_used_count", 1}}, "embedding_length"}});
        // a file with indexer weights, at a context the selection is not needed for: its buffers are sized all the same
        each_number("glm5next with an indexer", {{"general.architecture", "glm5next"}}, glm, glm_reals, load_glm,
            {{{{"attention.indexer.kpool", 0}}, "attention.indexer.kpool"}, {{{"attention.indexer.top_k", 2147483647}}, "attention.indexer.top_k"},
             {{{"attention.indexer.head_count", 2147483647}}, "attention.indexer.key_length"}, {{{"attention.indexer.head_count", 4}}, ""}},
            kNone, {"blk.0.indexer.attn_k.weight", {2, 2}});
#endif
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
