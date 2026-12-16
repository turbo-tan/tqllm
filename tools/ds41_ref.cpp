// DeepSeek-V4.1 CPU reference bring-up tool (no CUDA): validates schema, tokenizes text,
// and dumps float32 logits / greedy tokens for parity checks against maya-ds4.
#include "ds41_config.hpp"
#include "ds41_cpu_ref.hpp"
#include "gguf.hpp"
#include "tqllm/tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tqllm;

namespace {

int32_t parse_nonneg_int_strict(const std::string & field, const char * label) {
    if (field.empty() || !std::all_of(field.begin(), field.end(), [](unsigned char c) { return std::isdigit(c); }))
        throw std::runtime_error(std::string("ds41-ref: invalid ") + label + " \"" + field + "\"");
    size_t consumed = 0;
    const long long v = std::stoll(field, &consumed, 10);
    if (consumed != field.size() || v < 0 || v > INT32_MAX)
        throw std::runtime_error(std::string("ds41-ref: invalid ") + label + " \"" + field + "\"");
    return static_cast<int32_t>(v);
}

std::vector<int32_t> parse_ids_strict(const std::string & s) {
    std::vector<int32_t> out;
    size_t pos = 0;
    while (pos <= s.size()) {
        const size_t comma = s.find(',', pos);
        const std::string field = comma == std::string::npos ? s.substr(pos) : s.substr(pos, comma - pos);
        if (field.empty()) throw std::runtime_error("ds41-ref: empty token id in --ids \"" + s + "\"");
        out.push_back(parse_nonneg_int_strict(field, "token id"));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    if (out.empty()) throw std::runtime_error("ds41-ref: --ids must contain at least one token");
    return out;
}

int run(int argc, char ** argv) {
    std::string model_path, ids_str, text_str, dump_logits_path;
    Ds41ActQuant act_quant = Ds41ActQuant::Reference;
    int gen = 0;
    bool schema_only = false;
    bool incremental = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if (a == "--model") model_path = next();
        else if (a == "--ids") ids_str = next();
        else if (a == "--text") text_str = next();
        else if (a == "--gen") gen = parse_nonneg_int_strict(next(), "--gen");
        else if (a == "--dump-logits") dump_logits_path = next();
        else if (a == "--schema-only") schema_only = true;
        else if (a == "--incremental") incremental = true;
        else if (a == "--act-quant") {
            const std::string mode = next();
            if (mode == "ref") act_quant = Ds41ActQuant::Reference;
            else if (mode == "fp32") act_quant = Ds41ActQuant::None;
            else throw std::runtime_error("ds41-ref: --act-quant must be ref or fp32");
        } else {
            std::fprintf(stderr, "usage: ds41-ref --model <gguf> [--ids I,J,... | --text STR] [--gen N] "
                                 "[--dump-logits FILE] [--incremental] [--act-quant ref|fp32] [--schema-only]\n");
            return 2;
        }
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "ds41-ref: --model is required\n");
        return 2;
    }

    const GgufFile g = gguf_open(model_path);
    const Ds41Config cfg = ds41_parse_config(g);
    ds41_validate_schema(g, cfg);
    std::fprintf(stderr, "ds41-ref: schema OK: layers=%d hidden=%d vocab=%d heads=%d D=%d experts=%d/%d engram_layers=%zu\n",
                 cfg.n_layer, cfg.hidden, cfg.vocab, cfg.n_heads, cfg.head_dim, cfg.n_experts_used, cfg.n_experts,
                 cfg.engram_layers.size());
    if (!cfg.engram_layers.empty()) {
        const auto & et = g.tensors.at("per_layer_token_embd.weight");
        std::fprintf(stderr, "ds41-ref: engram table dtype=%u shape=%s bytes=%.2f GB\n",
                     et.type, gguf_shape_string(et).c_str(), double(et.bytes) / 1e9);
    }
    if (schema_only) return 0;

    std::vector<int32_t> ids;
    if (!ids_str.empty()) {
        ids = parse_ids_strict(ids_str);
    } else if (!text_str.empty()) {
        Tokenizer tok;
        tok.load(model_path);
        const auto enc = tok.encode(text_str);
        ids.assign(enc.begin(), enc.end());
        if (ids.empty()) throw std::runtime_error("ds41-ref: --text produced zero tokens");
        std::fprintf(stderr, "ds41-ref: tokenized %zu ids:", ids.size());
        for (size_t i = 0; i < std::min<size_t>(ids.size(), 16); ++i) std::fprintf(stderr, " %d", ids[i]);
        std::fprintf(stderr, "\n");
    } else {
        std::fprintf(stderr, "ds41-ref: pass --ids or --text (or --schema-only)\n");
        return 2;
    }

    Ds41CpuRef ref(g, cfg, act_quant);
    const bool use_inc = incremental || gen > 0;
    const bool keep_all = !dump_logits_path.empty();
    std::vector<float> logits;
    if (use_inc) {
        if (keep_all) logits.reserve(ids.size() * static_cast<size_t>(cfg.vocab));
        for (int32_t id : ids) {
            auto row = ref.step(id);
            if (keep_all) logits.insert(logits.end(), row.begin(), row.end());
            else logits = std::move(row);
        }
    } else {
        logits = ref.forward_sequence(ids);
    }

    if (!dump_logits_path.empty()) {
        std::ofstream out(dump_logits_path, std::ios::binary);
        out.write(reinterpret_cast<const char *>(logits.data()), std::streamsize(logits.size() * sizeof(float)));
        if (!out) throw std::runtime_error("failed writing " + dump_logits_path);
        std::fprintf(stderr, "ds41-ref: wrote %zu float32 logits to %s\n", logits.size(), dump_logits_path.c_str());
    }

    auto print_top = [&](const float * row) -> int32_t {
        std::vector<int> ord(static_cast<size_t>(cfg.vocab));
        for (int v = 0; v < cfg.vocab; ++v) ord[static_cast<size_t>(v)] = v;
        const int k = std::min(5, cfg.vocab);
        std::partial_sort(ord.begin(), ord.begin() + k, ord.end(),
                          [&](int a, int b) { return row[a] > row[b]; });
        std::fprintf(stderr, "top%d:", k);
        for (int i = 0; i < k; ++i) std::fprintf(stderr, " %d(%.4f)", ord[static_cast<size_t>(i)], row[ord[static_cast<size_t>(i)]]);
        std::fprintf(stderr, "\n");
        return ord[0];
    };

    const float * last_row = logits.data() + (logits.size() - static_cast<size_t>(cfg.vocab));
    int32_t next_id = print_top(last_row);
    if (gen > 0) {
        std::vector<int32_t> generated;
        generated.reserve(static_cast<size_t>(gen));
        for (int g_i = 0; g_i < gen; ++g_i) {
            generated.push_back(next_id);
            if (g_i + 1 < gen) {
                auto row = ref.step(next_id);
                next_id = print_top(row.data());
            }
        }
        std::printf("generated:");
        for (int32_t id : generated) std::printf(" %d", id);
        std::printf("\n");
    }
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "ds41-ref: error: %s\n", e.what());
        return 1;
    }
}
