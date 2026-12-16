#include "deepseek41_arch.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace tqllm {

namespace {

std::string blk(uint32_t l, const char * suffix) {
    return "blk." + std::to_string(l) + "." + suffix;
}

const GgufValue & req_kv(const GgufFile & gguf, const std::string & key) {
    const auto it = gguf.kv.find(key);
    if (it == gguf.kv.end()) {
        throw std::runtime_error("deepseek41: missing GGUF metadata key " + key);
    }
    return it->second;
}

uint32_t req_u32(const GgufFile & gguf, const std::string & key) {
    const double v = gguf.num(key);
    if (!std::isfinite(v) || v < 0.0 || v > 4294967295.0) {
        throw std::runtime_error("deepseek41: invalid uint32 metadata " + key);
    }
    return static_cast<uint32_t>(std::llround(v));
}

int32_t req_i32(const GgufFile & gguf, const std::string & key) {
    const double v = gguf.num(key);
    if (!std::isfinite(v) || v < -2147483648.0 || v > 2147483647.0) {
        throw std::runtime_error("deepseek41: invalid int32 metadata " + key);
    }
    return static_cast<int32_t>(std::llround(v));
}

float req_f32(const GgufFile & gguf, const std::string & key) {
    const double v = gguf.num(key);
    if (!std::isfinite(v)) {
        throw std::runtime_error("deepseek41: non-finite metadata " + key);
    }
    return static_cast<float>(v);
}

std::vector<uint32_t> req_u32_vec(const GgufFile & gguf, const std::string & key) {
    const auto & val = req_kv(gguf, key);
    std::vector<uint32_t> out;
    out.reserve(val.arr.size());
    for (double d : val.arr) {
        if (!std::isfinite(d) || d < 0.0 || d > 4294967295.0) {
            throw std::runtime_error("deepseek41: invalid uint32 element in " + key);
        }
        out.push_back(static_cast<uint32_t>(std::llround(d)));
    }
    return out;
}

std::vector<uint64_t> req_u64_vec(const GgufFile & gguf, const std::string & key) {
    const auto & val = req_kv(gguf, key);
    std::vector<uint64_t> out;
    out.reserve(val.arr.size());
    for (double d : val.arr) {
        // Exact integer round-trip in IEEE-754 double holds up to 2^53.
        if (!std::isfinite(d) || d < 0.0 || d > 9007199254740992.0) {
            throw std::runtime_error("deepseek41: uint64 element out of exact double range in " + key);
        }
        out.push_back(static_cast<uint64_t>(std::llround(d)));
    }
    return out;
}

std::vector<int32_t> req_i32_vec(const GgufFile & gguf, const std::string & key) {
    const auto & val = req_kv(gguf, key);
    std::vector<int32_t> out;
    out.reserve(val.arr.size());
    for (double d : val.arr) {
        if (!std::isfinite(d) || d < -2147483648.0 || d > 2147483647.0) {
            throw std::runtime_error("deepseek41: invalid int32 element in " + key);
        }
        out.push_back(static_cast<int32_t>(std::llround(d)));
    }
    return out;
}

std::vector<float> parse_per_layer_f32(const GgufFile & gguf, const std::string & key, uint32_t min_len,
                                       uint32_t n_layer) {
    const auto & val = req_kv(gguf, key);
    if (val.arr.empty()) {
        return std::vector<float>(n_layer, static_cast<float>(val.num));
    }
    if (val.arr.size() < min_len) {
        throw std::runtime_error("deepseek41: " + key + " shorter than block_count");
    }
    std::vector<float> out(n_layer, 0.0f);
    for (uint32_t i = 0; i < n_layer; ++i) {
        out[i] = static_cast<float>(val.arr[i]);
    }
    return out;
}

void need(bool ok, const std::string & msg) {
    if (!ok) {
        throw std::runtime_error("deepseek41: " + msg);
    }
}

uint32_t infer_vocab_size(const GgufFile & gguf, const DeepSeek41Config & cfg) {
    const auto it_emb = gguf.tensors.find("token_embd.weight");
    if (it_emb != gguf.tensors.end() && it_emb->second.ne.size() == 2) {
        return static_cast<uint32_t>(it_emb->second.ne[1]);
    }
    if (!cfg.engram_token_map.empty()) {
        return static_cast<uint32_t>(cfg.engram_token_map.size());
    }
    const auto it_tok = gguf.kv.find("tokenizer.ggml.tokens");
    if (it_tok != gguf.kv.end() && !it_tok->second.strs.empty()) {
        return static_cast<uint32_t>(it_tok->second.strs.size());
    }
    if (gguf.has("deepseek41.vocab_size")) {
        return req_u32(gguf, "deepseek41.vocab_size");
    }
    throw std::runtime_error("deepseek41: cannot determine vocab_size");
}

}  // namespace

bool is_deepseek41_gguf(const std::string & path) {
    return gguf_architecture(path) == "deepseek41";
}

DeepSeek41Config deepseek41_parse_config(const GgufFile & gguf) {
    need(gguf.str("general.architecture") == "deepseek41", "expected general.architecture == deepseek41");

    DeepSeek41Config cfg;
    cfg.block_count = req_u32(gguf, "deepseek41.block_count");
    cfg.embedding_length = req_u32(gguf, "deepseek41.embedding_length");
    cfg.context_length = req_u32(gguf, "deepseek41.context_length");
    cfg.ple_dim = gguf.has("deepseek41.embedding_length_per_layer_input")
                      ? req_u32(gguf, "deepseek41.embedding_length_per_layer_input")
                      : 0;
    need(cfg.block_count > 0 && cfg.embedding_length > 0 && cfg.context_length > 0, "invalid core dimensions");

    // Hyper-Connections
    cfg.hc_streams = req_u32(gguf, "deepseek41.hyper_connection.count");
    cfg.hc_eps = req_f32(gguf, "deepseek41.hyper_connection.epsilon");
    cfg.hc_sinkhorn_iters = req_u32(gguf, "deepseek41.hyper_connection.sinkhorn_iterations");
    need(cfg.hc_streams > 0 && cfg.hc_sinkhorn_iters >= 1 && cfg.hc_eps > 0.0f, "invalid hyper_connection config");

    // Attention + Compressor + Indexer
    cfg.head_count = req_u32(gguf, "deepseek41.attention.head_count");
    cfg.head_count_kv = gguf.has("deepseek41.attention.head_count_kv")
                            ? req_u32(gguf, "deepseek41.attention.head_count_kv")
                            : 1;
    cfg.key_length = req_u32(gguf, "deepseek41.attention.key_length");
    cfg.value_length = req_u32(gguf, "deepseek41.attention.value_length");
    cfg.q_lora_rank = req_u32(gguf, "deepseek41.attention.q_lora_rank");
    cfg.o_lora_rank = req_u32(gguf, "deepseek41.attention.output_lora_rank");
    cfg.o_group_count = req_u32(gguf, "deepseek41.attention.output_group_count");
    cfg.sliding_window = req_u32(gguf, "deepseek41.attention.sliding_window");
    cfg.norm_eps = req_f32(gguf, "deepseek41.attention.layer_norm_rms_epsilon");
    cfg.compress_rope_theta = req_f32(gguf, "deepseek41.attention.compress_rope_freq_base");

    need(cfg.head_count > 0 && cfg.head_count_kv == 1 && cfg.key_length > 0 && cfg.key_length == cfg.value_length,
         "attention requires head_count_kv == 1 and key_length == value_length > 0");
    need(cfg.o_group_count > 0 && (cfg.head_count % cfg.o_group_count) == 0,
         "head_count must be divisible by output_group_count");

    auto all_ratios = req_u32_vec(gguf, "deepseek41.attention.compress_ratios");
    need(all_ratios.size() >= cfg.block_count, "compress_ratios shorter than block_count");
    cfg.compress_ratios.assign(all_ratios.begin(), all_ratios.begin() + cfg.block_count);

    if (gguf.has("deepseek41.attention.kv_source_layers")) {
        cfg.kv_source_layers = req_u32_vec(gguf, "deepseek41.attention.kv_source_layers");
    }
    cfg.indexer_head_count = req_u32(gguf, "deepseek41.attention.indexer.head_count");
    cfg.indexer_key_length = req_u32(gguf, "deepseek41.attention.indexer.key_length");
    cfg.indexer_top_k = req_u32(gguf, "deepseek41.attention.indexer.top_k");
    if (gguf.has("deepseek41.attention.indexer.source_layers")) {
        cfg.index_source_layers = req_u32_vec(gguf, "deepseek41.attention.indexer.source_layers");
    }
    cfg.candidate_source_layer = gguf.has("deepseek41.attention.indexer.candidate_source_layer")
                                     ? req_i32(gguf, "deepseek41.attention.indexer.candidate_source_layer")
                                     : -1;
    cfg.candidate_block_size = gguf.has("deepseek41.attention.indexer.candidate_block_size")
                                   ? req_u32(gguf, "deepseek41.attention.indexer.candidate_block_size")
                                   : 0;
    cfg.candidate_top_k_blocks = gguf.has("deepseek41.attention.indexer.candidate_top_k_blocks")
                                     ? req_u32(gguf, "deepseek41.attention.indexer.candidate_top_k_blocks")
                                     : 0;
    if (cfg.candidate_source_layer >= 0) {
        need(static_cast<uint32_t>(cfg.candidate_source_layer) < cfg.block_count,
             "candidate_source_layer out of range");
        need(cfg.candidate_block_size > 0 && cfg.candidate_top_k_blocks > 0,
             "candidate_block_size and candidate_top_k_blocks must be > 0");
    }

    // RoPE + YaRN
    cfg.rope_dim = req_u32(gguf, "deepseek41.rope.dimension_count");
    need(cfg.rope_dim > 0 && (cfg.rope_dim % 2) == 0 && cfg.rope_dim <= cfg.key_length &&
             cfg.rope_dim <= cfg.indexer_key_length,
         "invalid rope.dimension_count");
    cfg.rope_theta = req_f32(gguf, "deepseek41.rope.freq_base");
    if (gguf.has("deepseek41.rope.scaling.type")) {
        need(gguf.str("deepseek41.rope.scaling.type") == "yarn", "unsupported rope.scaling.type");
        cfg.rope_yarn_factor = req_f32(gguf, "deepseek41.rope.scaling.factor");
        cfg.rope_orig_ctx = req_u32(gguf, "deepseek41.rope.scaling.original_context_length");
        cfg.rope_yarn_beta_fast = req_f32(gguf, "deepseek41.rope.scaling.yarn_beta_fast");
        cfg.rope_yarn_beta_slow = req_f32(gguf, "deepseek41.rope.scaling.yarn_beta_slow");
    } else {
        cfg.rope_orig_ctx = 0;
    }

    // Engram / PLE
    if (gguf.has("deepseek41.ple.layers")) {
        cfg.ple_layers = req_u32_vec(gguf, "deepseek41.ple.layers");
    }
    if (!cfg.ple_layers.empty()) {
        need(cfg.ple_dim > 0, "ple.layers present without embedding_length_per_layer_input");
        cfg.engram_pad_token_id = req_u32(gguf, "deepseek41.engram.pad_token_id");
        cfg.engram_token_map = req_i32_vec(gguf, "deepseek41.engram.token_map");
        cfg.ple_ngram_size = req_u32(gguf, "deepseek41.ple.ngram_size");
        cfg.ple_heads_per_ngram = req_u32(gguf, "deepseek41.ple.heads_per_ngram");
        cfg.ple_layer_multipliers = req_u64_vec(gguf, "deepseek41.ple.layer_multipliers");
        cfg.ple_head_vocab_sizes = req_u64_vec(gguf, "deepseek41.ple.head_vocab_sizes");
        cfg.ple_head_offsets = req_u64_vec(gguf, "deepseek41.ple.head_offsets");
        need(cfg.ple_ngram_size >= 2 && cfg.ple_heads_per_ngram >= 1, "invalid ple ngram config");
        const size_t n_e = cfg.ple_layers.size();
        const size_t n_heads_total = n_e * (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram;
        need(cfg.ple_layer_multipliers.size() == n_e * cfg.ple_ngram_size, "ple.layer_multipliers size mismatch");
        need(cfg.ple_head_vocab_sizes.size() == n_heads_total, "ple.head_vocab_sizes size mismatch");
        need(cfg.ple_head_offsets.size() == n_heads_total, "ple.head_offsets size mismatch");
        for (uint64_t p : cfg.ple_head_vocab_sizes) {
            need(p > 0, "ple.head_vocab_sizes entries must be > 0");
        }
    }

    cfg.vocab_size = infer_vocab_size(gguf, cfg);
    need(cfg.vocab_size > 0, "vocab_size must be > 0");
    if (!cfg.engram_token_map.empty()) {
        need(cfg.engram_token_map.size() == cfg.vocab_size, "engram.token_map length != vocab_size");
        need(cfg.engram_pad_token_id < cfg.vocab_size, "engram.pad_token_id out of range");
        for (int32_t mapped : cfg.engram_token_map) {
            need(mapped >= 0, "engram.token_map entries must be non-negative");
        }
    }

    // MoE
    cfg.expert_count = req_u32(gguf, "deepseek41.expert_count");
    cfg.expert_used_count = req_u32(gguf, "deepseek41.expert_used_count");
    cfg.expert_shared_count = gguf.has("deepseek41.expert_shared_count")
                                  ? req_u32(gguf, "deepseek41.expert_shared_count")
                                  : 1;
    cfg.expert_ff = req_u32(gguf, "deepseek41.expert_feed_forward_length");
    cfg.shared_ff = gguf.has("deepseek41.expert_shared_feed_forward_length")
                        ? req_u32(gguf, "deepseek41.expert_shared_feed_forward_length")
                        : cfg.expert_ff;
    if (const auto it_sh = gguf.tensors.find("blk.0.ffn_gate_shexp.weight");
        it_sh != gguf.tensors.end() && it_sh->second.ne.size() == 2) {
        cfg.shared_ff = static_cast<uint32_t>(it_sh->second.ne[1]);
    }
    cfg.expert_gating_func = req_u32(gguf, "deepseek41.expert_gating_func");
    need(cfg.expert_gating_func == 4, "deepseek41 requires expert_gating_func == 4 (sqrtsoftplus)");
    cfg.expert_weights_norm = gguf.num("deepseek41.expert_weights_norm", 1.0) != 0.0;
    cfg.expert_weights_scale = req_f32(gguf, "deepseek41.expert_weights_scale");
    cfg.swiglu_clamp_exp = parse_per_layer_f32(gguf, "deepseek41.swiglu_clamp_exp", cfg.block_count, cfg.block_count);
    cfg.swiglu_clamp_shexp = gguf.has("deepseek41.swiglu_clamp_shexp")
                                 ? parse_per_layer_f32(gguf, "deepseek41.swiglu_clamp_shexp", cfg.block_count, cfg.block_count)
                                 : cfg.swiglu_clamp_exp;

    // Resolve per-layer KV source, index source, and engram indices.
    cfg.is_kv_source.assign(cfg.block_count, false);
    for (uint32_t l : cfg.kv_source_layers) {
        need(l < cfg.block_count && cfg.compress_ratios[l] > 0, "invalid kv_source_layers entry");
        cfg.is_kv_source[l] = true;
    }
    cfg.is_index_source.assign(cfg.block_count, false);
    for (uint32_t l : cfg.index_source_layers) {
        need(l < cfg.block_count && cfg.compress_ratios[l] > 0, "invalid index_source_layers entry");
        cfg.is_index_source[l] = true;
    }

    cfg.layer_kv_source.assign(cfg.block_count, -1);
    cfg.layer_index_source.assign(cfg.block_count, -1);
    int32_t active_idx = -1;
    for (uint32_t l = 0; l < cfg.block_count; ++l) {
        if (cfg.is_index_source[l]) {
            active_idx = static_cast<int32_t>(l);
        }
        if (cfg.compress_ratios[l] == 0) {
            continue;
        }
        int32_t kv_src = -1;
        for (uint32_t s : cfg.kv_source_layers) {
            if (s <= l && cfg.compress_ratios[s] == cfg.compress_ratios[l]) {
                kv_src = static_cast<int32_t>(s);
            }
        }
        need(kv_src >= 0, "layer with compress_ratio > 0 has no matching kv_source_layer");
        need(active_idx >= 0, "layer with compress_ratio > 0 has no preceding index_source_layer");
        cfg.layer_kv_source[l] = kv_src;
        cfg.layer_index_source[l] = active_idx;
    }
    if (cfg.candidate_source_layer >= 0) {
        need(cfg.is_index_source[static_cast<size_t>(cfg.candidate_source_layer)],
             "candidate_source_layer must be an index_source_layer");
    }

    cfg.layer_engram_index.assign(cfg.block_count, -1);
    for (size_t e = 0; e < cfg.ple_layers.size(); ++e) {
        const uint32_t l = cfg.ple_layers[e];
        need(l < cfg.block_count && cfg.layer_engram_index[l] < 0, "invalid or duplicate ple.layers entry");
        cfg.layer_engram_index[l] = static_cast<int32_t>(e);
    }

    return cfg;
}

std::vector<DeepSeek41TensorSpec> deepseek41_required_tensors(const DeepSeek41Config & cfg) {
    std::vector<DeepSeek41TensorSpec> specs;
    const uint64_t h = cfg.embedding_length;
    const uint64_t v = cfg.vocab_size;
    const uint64_t hc = cfg.hc_streams;
    const uint64_t mix_hc = (2 + hc) * hc;
    const uint64_t q_bytes = uint64_t(cfg.head_count) * cfg.key_length;
    const uint64_t o_group_in = q_bytes / cfg.o_group_count;
    const uint64_t o_mid = uint64_t(cfg.o_group_count) * cfg.o_lora_rank;

    specs.push_back({"token_embd.weight", {h, v}});
    specs.push_back({"output_norm.weight", {h}});
    specs.push_back({"output.weight", {h, v}});

    if (cfg.has_engram()) {
        uint64_t total_ple_rows = 0;
        for (size_t i = 0; i < cfg.ple_head_vocab_sizes.size(); ++i) {
            const uint64_t end = cfg.ple_head_offsets[i] + cfg.ple_head_vocab_sizes[i];
            if (end > total_ple_rows) {
                total_ple_rows = end;
            }
        }
        specs.push_back({"per_layer_token_embd.weight", {cfg.ple_dim, total_ple_rows}});
    }

    for (uint32_t l = 0; l < cfg.block_count; ++l) {
        specs.push_back({blk(l, "attn_norm.weight"), {h}});
        specs.push_back({blk(l, "ffn_norm.weight"), {h}});
        specs.push_back({blk(l, "hc_attn_fn.weight"), {hc * h, mix_hc}});
        specs.push_back({blk(l, "hc_attn_base.weight"), {mix_hc}});
        specs.push_back({blk(l, "hc_attn_scale.weight"), {3}});
        specs.push_back({blk(l, "hc_ffn_fn.weight"), {hc * h, mix_hc}});
        specs.push_back({blk(l, "hc_ffn_base.weight"), {mix_hc}});
        specs.push_back({blk(l, "hc_ffn_scale.weight"), {3}});

        specs.push_back({blk(l, "attn_q_a.weight"), {h, cfg.q_lora_rank}});
        specs.push_back({blk(l, "attn_q_a_norm.weight"), {cfg.q_lora_rank}});
        specs.push_back({blk(l, "attn_q_b.weight"), {cfg.q_lora_rank, q_bytes}});
        specs.push_back({blk(l, "attn_kv.weight"), {h, cfg.key_length}});
        specs.push_back({blk(l, "attn_kv_a_norm.weight"), {cfg.key_length}});
        specs.push_back({blk(l, "attn_sinks.weight"), {cfg.head_count}});
        specs.push_back({blk(l, "attn_output_a.weight"), {o_group_in, o_mid}});
        specs.push_back({blk(l, "attn_output_b.weight"), {o_mid, h}});

        if (cfg.is_kv_source[l]) {
            specs.push_back({blk(l, "attn_compressor_kv.weight"), {h, cfg.key_length}});
            specs.push_back({blk(l, "attn_compressor_norm.weight"), {cfg.key_length}});
            if (cfg.compress_ratios[l] > 1) {
                specs.push_back({blk(l, "attn_compressor_gate.weight"), {h, cfg.key_length}});
            }
            specs.push_back({blk(l, "indexer.attn_k.weight"), {cfg.key_length, cfg.indexer_key_length}});
            specs.push_back({blk(l, "indexer.k_norm.weight"), {cfg.indexer_key_length}});
        }
        if (cfg.is_index_source[l]) {
            const uint64_t idx_q_out = uint64_t(cfg.indexer_head_count) * cfg.indexer_key_length;
            specs.push_back({blk(l, "indexer.attn_q_b.weight"), {cfg.q_lora_rank, idx_q_out}});
            specs.push_back({blk(l, "indexer.proj.weight"), {h, cfg.indexer_head_count}});
        }
        if (cfg.layer_engram_index[l] >= 0) {
            const uint64_t n_hash_cols = uint64_t(cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram;
            specs.push_back({blk(l, "engram_gate.weight"), {h, hc}});
            specs.push_back({blk(l, "engram_kv.weight"), {n_hash_cols * cfg.ple_dim, (hc + 1) * h}});
        }

        specs.push_back({blk(l, "ffn_gate_inp.weight"), {h, cfg.expert_count}});
        specs.push_back({blk(l, "exp_probs_b.bias"), {cfg.expert_count}});
        specs.push_back({blk(l, "ffn_gate_exps.weight"), {h, cfg.expert_ff, cfg.expert_count}});
        specs.push_back({blk(l, "ffn_up_exps.weight"), {h, cfg.expert_ff, cfg.expert_count}});
        specs.push_back({blk(l, "ffn_down_exps.weight"), {cfg.expert_ff, h, cfg.expert_count}});
        specs.push_back({blk(l, "ffn_gate_shexp.weight"), {h, cfg.shared_ff}});
        specs.push_back({blk(l, "ffn_up_shexp.weight"), {h, cfg.shared_ff}});
        specs.push_back({blk(l, "ffn_down_shexp.weight"), {cfg.shared_ff, h}});
    }
    return specs;
}

DeepSeek41Config deepseek41_validate_gguf(const GgufFile & gguf) {
    const DeepSeek41Config cfg = deepseek41_parse_config(gguf);
    const auto specs = deepseek41_required_tensors(cfg);
    for (const auto & spec : specs) {
        const auto it = gguf.tensors.find(spec.name);
        if (it == gguf.tensors.end()) {
            throw std::runtime_error("deepseek41: missing tensor " + spec.name);
        }
        if (it->second.ne != spec.dims) {
            throw std::runtime_error("deepseek41: tensor " + spec.name + " has shape " +
                                     gguf_shape_string(it->second) + " != expected");
        }
    }
    return cfg;
}

std::vector<uint32_t> deepseek41_valid_split_points(const DeepSeek41Config & cfg) {
    std::vector<uint32_t> valid;
    const uint32_t nl = cfg.block_count;
    if (nl < 2) return valid;
    for (uint32_t b = 1; b < nl; ++b) {
        bool ok = true;
        for (uint32_t l = b; l < nl; ++l) {
            if (l < cfg.layer_kv_source.size() && cfg.layer_kv_source[l] >= 0 &&
                uint32_t(cfg.layer_kv_source[l]) < b) {
                ok = false;
                break;
            }
            if (l < cfg.layer_index_source.size() && cfg.layer_index_source[l] >= 0 &&
                uint32_t(cfg.layer_index_source[l]) < b) {
                ok = false;
                break;
            }
            if (l < cfg.is_index_source.size() && cfg.is_index_source[l] && cfg.candidate_source_layer >= 0 &&
                int32_t(l) > cfg.candidate_source_layer && uint32_t(cfg.candidate_source_layer) < b) {
                ok = false;
                break;
            }
        }
        if (ok) valid.push_back(b);
    }
    return valid;
}

void deepseek41_validate_split(const DeepSeek41Config & cfg, const std::vector<LayerRange> & ranges) {
    if (ranges.size() <= 1) return;
    const auto valid = deepseek41_valid_split_points(cfg);
    auto fmt_valid = [&]() {
        std::string s;
        for (size_t i = 0; i < valid.size(); ++i) {
            if (i) s += ",";
            s += std::to_string(valid[i]);
        }
        return s.empty() ? std::string("none") : s;
    };
    for (size_t r = 1; r < ranges.size(); ++r) {
        const uint32_t b = ranges[r].lo;
        if (std::find(valid.begin(), valid.end(), b) == valid.end()) {
            throw std::invalid_argument("deepseek41: --split-at boundary " + std::to_string(b) +
                                        " crosses a shared KV/index/candidate layer dependency (valid cut points: " +
                                        fmt_valid() + ")");
        }
    }
}

std::vector<uint32_t> deepseek41_choose_split_at(const DeepSeek41Config & cfg,
                                                 const std::vector<uint64_t> & cost,
                                                 const std::vector<uint64_t> & budget) {
    const size_t W = budget.size();
    const uint32_t nl = cfg.block_count;
    if (W < 2) return {};
    if (cost.size() != nl) {
        throw std::invalid_argument("deepseek41: split cost vector size mismatch");
    }
    const auto valid = deepseek41_valid_split_points(cfg);
    const size_t K = W - 1;
    if (valid.size() < K) {
        throw std::invalid_argument("deepseek41: only " + std::to_string(valid.size()) +
                                    " dependency-clean split boundaries for " + std::to_string(W) + " ranks");
    }
    std::vector<double> pref(size_t(nl) + 1, 0.0);
    for (uint32_t l = 0; l < nl; ++l) pref[size_t(l) + 1] = pref[l] + double(cost[l]);
    if (pref[nl] <= 0.0) {
        for (uint32_t l = 0; l < nl; ++l) pref[size_t(l) + 1] = double(l + 1);
    }
    double sum_b = 0.0;
    for (uint64_t b : budget) sum_b += double(b ? b : 1);
    std::vector<double> target(K, 0.0);
    double run_b = 0.0;
    for (size_t r = 0; r < K; ++r) {
        run_b += double(budget[r] ? budget[r] : 1);
        target[r] = pref[nl] * (run_b / sum_b);
    }
    const size_t M = valid.size();
    const double kInf = 1e300;
    std::vector<std::vector<double>> dp(K, std::vector<double>(M, kInf));
    std::vector<std::vector<int>> par(K, std::vector<int>(M, -1));
    for (size_t i = 0; i < M; ++i) dp[0][i] = std::abs(pref[valid[i]] - target[0]);
    for (size_t r = 1; r < K; ++r) {
        for (size_t i = r; i < M; ++i) {
            const double err = std::abs(pref[valid[i]] - target[r]);
            for (size_t p = r - 1; p < i; ++p) {
                const double cand = dp[r - 1][p] + err;
                if (cand < dp[r][i]) {
                    dp[r][i] = cand;
                    par[r][i] = int(p);
                }
            }
        }
    }
    size_t best_i = K - 1;
    for (size_t i = K; i < M; ++i) {
        if (dp[K - 1][i] < dp[K - 1][best_i]) best_i = i;
    }
    std::vector<uint32_t> bounds(K, 0);
    int cur = int(best_i);
    for (size_t r = K; r-- > 0;) {
        bounds[r] = valid[size_t(cur)];
        cur = par[r][size_t(cur)];
    }
    return bounds;
}

}  // namespace tqllm
