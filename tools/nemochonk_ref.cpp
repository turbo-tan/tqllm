// NemoChonk CPU reference bring-up tool (no CUDA): validates schema across HF / Maya / llama.cpp GGUFs,
// tokenizes text with Tekken v15, and dumps float32 logits / greedy tokens for parity checks.
#include "gguf.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_cpu_ref.hpp"
#include "nemochonk_plan.hpp"
#include "tqllm/tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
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
        throw std::runtime_error(std::string("nemochonk-ref: invalid ") + label + " \"" + field + "\"");
    size_t consumed = 0;
    const long long v = std::stoll(field, &consumed, 10);
    if (consumed != field.size() || v < 0 || v > INT32_MAX)
        throw std::runtime_error(std::string("nemochonk-ref: invalid ") + label + " \"" + field + "\"");
    return static_cast<int32_t>(v);
}

std::vector<int32_t> parse_ids_strict(const std::string & s) {
    std::vector<int32_t> out;
    size_t pos = 0;
    while (pos <= s.size()) {
        const size_t comma = s.find(',', pos);
        const std::string field = comma == std::string::npos ? s.substr(pos) : s.substr(pos, comma - pos);
        if (field.empty()) throw std::runtime_error("nemochonk-ref: empty token id in --ids \"" + s + "\"");
        out.push_back(parse_nonneg_int_strict(field, "token id"));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    if (out.empty()) throw std::runtime_error("nemochonk-ref: --ids must contain at least one token");
    return out;
}

int run(int argc, char ** argv) {
    std::string model_path, ids_str, text_str, dump_logits_path;
    int gen = 0;
    int top_n = 5;
    uint32_t plan_ctx = 32768;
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
        else if (a == "--top") top_n = std::max(1, int(parse_nonneg_int_strict(next(), "--top")));
        else if (a == "--ctx") plan_ctx = uint32_t(parse_nonneg_int_strict(next(), "--ctx"));
        else if (a == "--dump-logits") dump_logits_path = next();
        else if (a == "--schema-only") schema_only = true;
        else if (a == "--incremental") incremental = true;
        else {
            std::fprintf(stderr, "usage: nemochonk-ref --model <gguf|hf-dir> [--ids I,J,... | --text STR] "
                                 "[--gen N] [--top K] [--ctx N] [--dump-logits FILE] [--incremental] [--schema-only]\n");
            return 2;
        }
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "nemochonk-ref: --model is required\n");
        return 2;
    }

    const GgufFile g = gguf_open(model_path);
    const NemoChonkConfig cfg = nemochonk_parse_config(g);
    nemochonk_validate_schema(g, cfg);
    const NemoChonkVramPlan plan = nemochonk_plan_vram(g, cfg, plan_ctx);
    std::fprintf(stderr,
                 "nemochonk-ref: schema OK (%s): blocks=%d (gdp=%d dsa=%d dense=%d moe=%d) hidden=%d vocab=%d "
                 "experts=%d/%d latent=%d nextn=%d\n"
                 "nemochonk-ref: footprint @ ctx=%u: dense=%.2f GiB tok=%.2f GiB head=%.2f GiB "
                 "experts=%.2f GiB (%.2f MiB/slot) kv+idx=%.3f GiB gdp_state=%.1f MiB\n",
                 cfg.dialect == NemoChonkDialect::Maya ? "maya" : "llama.cpp",
                 cfg.n_layer, cfg.n_gdp_layers(), cfg.n_attn_layers(), cfg.n_dense_layers(), cfg.n_moe_layers(),
                 cfg.hidden, cfg.vocab, cfg.n_expert_used, cfg.n_expert, cfg.moe_latent_dim, cfg.n_layer_nextn,
                 plan_ctx,
                 double(plan.non_expert_bytes) / double(1ull << 30),
                 double(plan.tok_embd_bytes) / double(1ull << 30),
                 double(plan.head_bytes) / double(1ull << 30),
                 double(plan.routed_expert_bytes) / double(1ull << 30),
                 double(plan.max_expert_slot_bytes) / double(1ull << 20),
                 double(plan.kv_total_bytes) / double(1ull << 30),
                 double(plan.gdp_state_bytes) / double(1ull << 20));
    if (schema_only) return 0;

    std::vector<int32_t> ids;
    if (!ids_str.empty()) {
        ids = parse_ids_strict(ids_str);
    } else if (!text_str.empty()) {
        Tokenizer tok;
        tok.load(model_path);
        const auto enc = tok.encode(text_str);
        ids.assign(enc.begin(), enc.end());
        if (ids.empty()) throw std::runtime_error("nemochonk-ref: --text produced zero tokens");
        std::fprintf(stderr, "nemochonk-ref: tokenized %zu ids:", ids.size());
        for (size_t i = 0; i < std::min<size_t>(ids.size(), 16); ++i) std::fprintf(stderr, " %d", ids[i]);
        std::fprintf(stderr, "\n");
    } else {
        std::fprintf(stderr, "nemochonk-ref: pass --ids or --text (or --schema-only)\n");
        return 2;
    }

    NemoChonkCpuRef ref(g, cfg);
    const bool use_inc = incremental || gen > 0;
    const bool keep_all = !dump_logits_path.empty();
    std::vector<float> logits;
    if (use_inc) {
        if (keep_all) logits.reserve(ids.size() * size_t(cfg.vocab));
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
        std::fprintf(stderr, "nemochonk-ref: wrote %zu float32 logits to %s\n", logits.size(), dump_logits_path.c_str());
    }

    auto print_top = [&](const float * row) -> int32_t {
        std::vector<int> ord(size_t(cfg.vocab));
        for (int v = 0; v < cfg.vocab; ++v) ord[size_t(v)] = v;
        const int k = std::min(top_n, cfg.vocab);
        std::partial_sort(ord.begin(), ord.begin() + k, ord.end(), [&](int a, int b) {
            const bool fa = std::isfinite(row[a]), fb = std::isfinite(row[b]);
            if (fa != fb) return fa;
            if (!fa) return a < b;
            return row[a] > row[b] || (row[a] == row[b] && a < b);
        });
        std::fprintf(stderr, "top%d:", k);
        for (int i = 0; i < k; ++i) std::fprintf(stderr, " %d(%.4f)", ord[size_t(i)], row[ord[size_t(i)]]);
        std::fprintf(stderr, "\n");
        return ord[0];
    };

    const float * last_row = logits.data() + (logits.size() - size_t(cfg.vocab));
    int32_t next_id = print_top(last_row);
    if (gen > 0) {
        std::vector<int32_t> generated;
        generated.reserve(size_t(gen));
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
        std::fprintf(stderr, "nemochonk-ref: error: %s\n", e.what());
        return 1;
    }
}
