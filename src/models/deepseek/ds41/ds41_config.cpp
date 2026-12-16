#include "ds41_config.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace tqllm {
namespace {

std::vector<int> int_array(const GgufFile & g, const std::string & k, bool required = true) {
    const auto it = g.kv.find(k);
    if (it == g.kv.end()) {
        if (required) throw std::runtime_error("deepseek41: missing GGUF array " + k);
        return {};
    }
    const auto & v = it->second;
    std::vector<int> out;
    out.reserve(v.arr.size());
    for (double x : v.arr) out.push_back(int(std::llround(x)));
    return out;
}

std::vector<uint64_t> u64_array(const GgufFile & g, const std::string & k) {
    const auto it = g.kv.find(k);
    if (it == g.kv.end()) throw std::runtime_error("deepseek41: missing GGUF array " + k);
    const auto & v = it->second;
    if (!v.uarr.empty()) return v.uarr;
    if (!v.iarr.empty()) {
        std::vector<uint64_t> out;
        out.reserve(v.iarr.size());
        for (int64_t x : v.iarr) {
            if (x < 0) throw std::runtime_error("deepseek41: negative value in " + k);
            out.push_back(static_cast<uint64_t>(x));
        }
        return out;
    }
    std::vector<uint64_t> out;
    out.reserve(v.arr.size());
    for (double x : v.arr) {
        if (x < 0.0) throw std::runtime_error("deepseek41: negative value in " + k);
        out.push_back(static_cast<uint64_t>(std::llround(x)));
    }
    return out;
}

std::vector<float> float_or_array(const GgufFile & g, const std::string & k, int n, float fallback) {
    const auto it = g.kv.find(k);
    if (it == g.kv.end()) return std::vector<float>(static_cast<size_t>(n), fallback);
    const auto & v = it->second;
    if (v.arr.empty()) return std::vector<float>(static_cast<size_t>(n), float(v.num));
    if (int(v.arr.size()) < n)
        throw std::runtime_error("deepseek41: array " + k + " shorter than block_count");
    std::vector<float> out(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) out[static_cast<size_t>(i)] = float(v.arr[static_cast<size_t>(i)]);
    return out;
}

int uniform_int_or_scalar(const GgufFile & g, const std::string & k, int n) {
    const auto it = g.kv.find(k);
    if (it == g.kv.end()) throw std::runtime_error("deepseek41: missing GGUF key " + k);
    const auto & v = it->second;
    if (v.arr.empty()) return int(std::llround(v.num));
    if (int(v.arr.size()) < n)
        throw std::runtime_error("deepseek41: array " + k + " shorter than block_count");
    const int first = int(std::llround(v.arr[0]));
    for (int i = 1; i < n; ++i) {
        if (int(std::llround(v.arr[static_cast<size_t>(i)])) != first) {
            throw std::runtime_error("deepseek41: nonuniform array " + k + " is not supported");
        }
    }
    return first;
}

const GgufTensor & require_tensor(const GgufFile & g, const std::string & name,
                                  const std::vector<uint64_t> & expected_ne,
                                  bool allow_2d_3d_equiv = false) {
    const auto it = g.tensors.find(name);
    if (it == g.tensors.end())
        throw std::runtime_error("deepseek41: missing tensor " + name);
    const auto & t = it->second;
    if (t.ne == expected_ne) return t;
    if (allow_2d_3d_equiv && expected_ne.size() == 3 && t.ne.size() == 2 &&
        t.ne[0] == expected_ne[0] && t.ne[1] == expected_ne[1] * expected_ne[2]) {
        return t;
    }
    std::string want = "[";
    for (size_t i = 0; i < expected_ne.size(); ++i) {
        if (i) want += ",";
        want += std::to_string(expected_ne[i]);
    }
    want += "]";
    throw std::runtime_error("deepseek41: tensor " + name + " has shape " + gguf_shape_string(t) + ", expected " + want);
}

}  // namespace

int Ds41Config::engram_index(int layer) const {
    for (size_t i = 0; i < engram_layers.size(); ++i) {
        if (engram_layers[i] == layer) return int(i);
    }
    return -1;
}

uint64_t Ds41Config::engram_min_rows() const {
    uint64_t rows = 0;
    const size_t total = engram_layers.size() * static_cast<size_t>(engram_cols);
    for (size_t c = 0; c < total; ++c) {
        if (engram_head_offsets[c] > std::numeric_limits<uint64_t>::max() - engram_head_primes[c])
            throw std::runtime_error("deepseek41: Engram head offset + vocab size overflow");
        rows = std::max(rows, engram_head_offsets[c] + engram_head_primes[c]);
    }
    return rows;
}

Ds41Config ds41_parse_config(const GgufFile & g) {
    const std::string arch = g.has("general.architecture") ? g.str("general.architecture") : "";
    if (arch != "deepseek41")
        throw std::runtime_error("deepseek41: expected general.architecture == \"deepseek41\", got \"" + arch + "\"");
    const std::string a = arch + ".";

    Ds41Config c;
    c.n_layer = int(g.num(a + "block_count"));
    c.hidden = int(g.num(a + "embedding_length"));
    c.n_heads = int(g.num(a + "attention.head_count"));
    const int n_heads_kv = int(g.num(a + "attention.head_count_kv", 1));
    if (n_heads_kv != 1)
        throw std::runtime_error("deepseek41: expected attention.head_count_kv == 1, got " + std::to_string(n_heads_kv));
    c.head_dim = int(g.num(a + "attention.key_length"));
    const int v_dim = int(g.num(a + "attention.value_length", c.head_dim));
    if (v_dim != c.head_dim)
        throw std::runtime_error("deepseek41: value_length != key_length");
    c.rope_dim = int(g.num(a + "rope.dimension_count"));
    c.q_lora_rank = int(g.num(a + "attention.q_lora_rank"));
    c.o_groups = int(g.num(a + "attention.output_group_count"));
    c.o_lora_rank = int(g.num(a + "attention.output_lora_rank"));
    c.sliding_window = int(g.num(a + "attention.sliding_window"));

    c.hc_mult = int(g.num(a + "hyper_connection.count"));
    c.hc_sinkhorn_iters = int(g.num(a + "hyper_connection.sinkhorn_iterations", 20));
    c.hc_eps = float(g.num(a + "hyper_connection.epsilon", 1e-6));
    c.rms_eps = float(g.num(a + "attention.layer_norm_rms_epsilon", 1e-20));

    c.rope_theta = float(g.num(a + "rope.freq_base", 10000.0));
    c.compress_rope_theta = float(g.num(a + "attention.compress_rope_freq_base", 160000.0));
    c.rope_factor = float(g.num(a + "rope.scaling.factor", 1.0));
    c.rope_orig_ctx = int(g.num(a + "rope.scaling.original_context_length", 0));
    c.rope_beta_fast = float(g.num(a + "rope.scaling.yarn_beta_fast", 32.0));
    c.rope_beta_slow = float(g.num(a + "rope.scaling.yarn_beta_slow", 1.0));

    c.indexer_heads = int(g.num(a + "attention.indexer.head_count"));
    c.indexer_head_dim = int(g.num(a + "attention.indexer.key_length"));
    c.indexer_top_k = int(g.num(a + "attention.indexer.top_k"));
    c.candidate_source_layer = int(g.num(a + "attention.indexer.candidate_source_layer", -1));
    c.candidate_top_k_blocks = int(g.num(a + "attention.indexer.candidate_top_k_blocks", 0));
    c.candidate_block_size = int(g.num(a + "attention.indexer.candidate_block_size", 0));

    c.n_experts = int(g.num(a + "expert_count"));
    c.n_experts_used = int(g.num(a + "expert_used_count"));
    c.n_expert_shared = int(g.num(a + "expert_shared_count", 1));
    c.ff_exp = c.n_layer > 0 ? uniform_int_or_scalar(g, a + "expert_feed_forward_length", c.n_layer) : 0;
    const int gating_func = int(g.num(a + "expert_gating_func", 4));
    c.expert_weights_scale = float(g.num(a + "expert_weights_scale", 1.0));
    c.expert_weights_norm = g.num(a + "expert_weights_norm", 1) != 0;

    if (c.n_layer <= 0 || c.hidden <= 0 || c.n_heads <= 0 || c.head_dim <= 0 ||
        c.rope_dim <= 0 || c.rope_dim > c.head_dim || (c.rope_dim % 2) != 0 ||
        c.q_lora_rank <= 0 || c.o_groups <= 0 || (c.n_heads % c.o_groups) != 0 || c.o_lora_rank <= 0 ||
        c.sliding_window <= 0 || c.hc_mult <= 0 || c.hc_sinkhorn_iters <= 0 ||
        c.indexer_heads <= 0 || c.indexer_head_dim <= 0 || c.rope_dim > c.indexer_head_dim || c.indexer_top_k <= 0 ||
        c.n_experts <= 0 || c.n_experts_used <= 0 || c.n_experts_used > c.n_experts ||
        c.n_expert_shared < 0 || c.ff_exp <= 0) {
        throw std::runtime_error("deepseek41: invalid core geometry in GGUF metadata");
    }
    if (gating_func != 4) {
        throw std::runtime_error("deepseek41: expected expert_gating_func == 4 (sqrt_softplus), got " +
                                 std::to_string(gating_func));
    }

    c.swiglu_clamp_exp = float_or_array(g, a + "swiglu_clamp_exp", c.n_layer, 10.0f);
    c.swiglu_clamp_shexp = g.has(a + "swiglu_clamp_shexp")
                               ? float_or_array(g, a + "swiglu_clamp_shexp", c.n_layer, c.swiglu_clamp_exp[0])
                               : c.swiglu_clamp_exp;

    const auto raw_ratios = int_array(g, a + "attention.compress_ratios", true);
    if (int(raw_ratios.size()) < c.n_layer)
        throw std::runtime_error("deepseek41: attention.compress_ratios shorter than block_count");
    c.compress_ratios.assign(raw_ratios.begin(), raw_ratios.begin() + c.n_layer);

    const auto kv_sources = int_array(g, a + "attention.kv_source_layers", true);
    const auto idx_sources = int_array(g, a + "attention.indexer.source_layers", true);
    for (int l : kv_sources)
        if (l < 0 || l >= c.n_layer) throw std::runtime_error("deepseek41: kv_source_layer out of range");
    for (int l : idx_sources)
        if (l < 0 || l >= c.n_layer) throw std::runtime_error("deepseek41: index_source_layer out of range");

    c.kv_src_of.assign(static_cast<size_t>(c.n_layer), -1);
    c.topk_src_of.assign(static_cast<size_t>(c.n_layer), -1);
    int last_kv = -1, last_idx = -1;
    for (int l = 0; l < c.n_layer; ++l) {
        const int ratio = c.compress_ratios[static_cast<size_t>(l)];
        if (ratio < 0 || ratio > 2)
            throw std::runtime_error("deepseek41: layer " + std::to_string(l) + " has unsupported compress_ratio " + std::to_string(ratio));
        const bool is_kv = std::find(kv_sources.begin(), kv_sources.end(), l) != kv_sources.end();
        const bool is_idx = std::find(idx_sources.begin(), idx_sources.end(), l) != idx_sources.end();
        if ((is_kv || is_idx) && ratio == 0)
            throw std::runtime_error("deepseek41: source layer " + std::to_string(l) + " has compress_ratio 0");
        if (is_kv) last_kv = l;
        if (is_idx) last_idx = l;
        if (ratio == 0) continue;
        if (last_kv < 0 || last_idx < last_kv ||
            c.compress_ratios[static_cast<size_t>(last_kv)] != ratio ||
            c.compress_ratios[static_cast<size_t>(last_idx)] != ratio) {
            throw std::runtime_error("deepseek41: layer " + std::to_string(l) + " has invalid compress/source mapping");
        }
        c.kv_src_of[static_cast<size_t>(l)] = last_kv;
        c.topk_src_of[static_cast<size_t>(l)] = last_idx;
    }

    if (c.candidate_source_layer >= 0) {
        const int cs = c.candidate_source_layer;
        if (cs >= c.n_layer || c.topk_src_of[static_cast<size_t>(cs)] != cs ||
            c.candidate_block_size <= 0 || c.candidate_top_k_blocks <= 0) {
            throw std::runtime_error("deepseek41: invalid candidate_source_layer configuration");
        }
        for (int l = cs + 1; l < c.n_layer; ++l) {
            if (c.topk_src_of[static_cast<size_t>(l)] == l &&
                c.compress_ratios[static_cast<size_t>(l)] != c.compress_ratios[static_cast<size_t>(cs)]) {
                throw std::runtime_error("deepseek41: candidate consumer layer " + std::to_string(l) +
                                         " does not match candidate_source compress_ratio");
            }
        }
    }

    const auto emb_it = g.tensors.find("token_embd.weight");
    if (emb_it == g.tensors.end() || emb_it->second.ne.size() != 2 || emb_it->second.ne[1] == 0)
        throw std::runtime_error("deepseek41: missing or invalid token_embd.weight");
    c.vocab = int(emb_it->second.ne[1]);

    // Engram (PLE combined-table dialect). Reject the older per-layer engram.layers dialect explicitly rather than
    // silently skipping Engram.
    c.engram_layers = int_array(g, a + "ple.layers", false);
    if (c.engram_layers.empty()) {
        if (g.has(a + "engram.layers") || g.has(a + "engram.layer_ids") || g.has(a + "engram.token_map")) {
            throw std::runtime_error("deepseek41: unsupported Engram metadata dialect (expected ple.layers + per_layer_token_embd.weight)");
        }
    } else {
        c.engram_ngram_size = int(g.num(a + "ple.ngram_size"));
        c.engram_heads_per_ngram = int(g.num(a + "ple.heads_per_ngram"));
        c.engram_head_dim = int(g.num(a + "embedding_length_per_layer_input"));
        c.engram_pad_token_id = int(g.num(a + "engram.pad_token_id"));
        if (c.engram_ngram_size < 2 || c.engram_heads_per_ngram <= 0 || c.engram_head_dim <= 0)
            throw std::runtime_error("deepseek41: invalid Engram geometry");
        c.engram_cols = (c.engram_ngram_size - 1) * c.engram_heads_per_ngram;
        const size_t n_e = c.engram_layers.size();
        for (size_t e = 0; e < n_e; ++e) {
            if (c.engram_layers[e] < 0 || c.engram_layers[e] >= c.n_layer ||
                (e > 0 && c.engram_layers[e] <= c.engram_layers[e - 1])) {
                throw std::runtime_error("deepseek41: ple.layers must be strictly increasing in [0, block_count)");
            }
        }
        const auto tm = int_array(g, a + "engram.token_map", true);
        if (static_cast<int>(tm.size()) < c.vocab)
            throw std::runtime_error("deepseek41: engram.token_map shorter than vocab");
        if (c.engram_pad_token_id < 0 || static_cast<size_t>(c.engram_pad_token_id) >= tm.size() ||
            tm[static_cast<size_t>(c.engram_pad_token_id)] < 0)
            throw std::runtime_error("deepseek41: engram.pad_token_id out of token_map range or unmapped");
        c.engram_token_map.assign(tm.begin(), tm.end());

        c.engram_multipliers = u64_array(g, a + "ple.layer_multipliers");
        c.engram_head_offsets = u64_array(g, a + "ple.head_offsets");
        c.engram_head_primes = u64_array(g, a + "ple.head_vocab_sizes");
        if (c.engram_multipliers.size() != n_e * static_cast<size_t>(c.engram_ngram_size) ||
            c.engram_head_offsets.size() != n_e * static_cast<size_t>(c.engram_cols) ||
            c.engram_head_primes.size() != n_e * static_cast<size_t>(c.engram_cols)) {
            throw std::runtime_error("deepseek41: Engram hash array sizes do not match ple.layers x ngram x heads");
        }
        for (uint64_t p : c.engram_head_primes) {
            if (p == 0) throw std::runtime_error("deepseek41: Engram head vocab size must be positive");
        }
    }
    return c;
}

void ds41_validate_schema(const GgufFile & g, const Ds41Config & c) {
    const uint64_t H = static_cast<uint64_t>(c.hidden);
    const uint64_t V = static_cast<uint64_t>(c.vocab);
    const uint64_t D = static_cast<uint64_t>(c.head_dim);
    const uint64_t nh = static_cast<uint64_t>(c.n_heads);
    const uint64_t qr = static_cast<uint64_t>(c.q_lora_rank);
    const uint64_t og = static_cast<uint64_t>(c.o_groups);
    const uint64_t orank = static_cast<uint64_t>(c.o_lora_rank);
    const uint64_t hc = static_cast<uint64_t>(c.hc_mult);
    const uint64_t hc_dim = hc * H;
    const uint64_t hc_mix = (2 + hc) * hc;
    const uint64_t idx_h = static_cast<uint64_t>(c.indexer_heads);
    const uint64_t idx_d = static_cast<uint64_t>(c.indexer_head_dim);
    const uint64_t E = static_cast<uint64_t>(c.n_experts);
    const uint64_t F = static_cast<uint64_t>(c.ff_exp);
    const uint64_t Fsh = F * static_cast<uint64_t>(c.n_expert_shared);

    require_tensor(g, "token_embd.weight", {H, V});
    require_tensor(g, "output_norm.weight", {H});
    require_tensor(g, "output.weight", {H, V});

    if (!c.engram_layers.empty()) {
        const auto it = g.tensors.find("per_layer_token_embd.weight");
        if (it == g.tensors.end())
            throw std::runtime_error("deepseek41: missing tensor per_layer_token_embd.weight");
        const auto & t = it->second;
        const uint64_t min_rows = c.engram_min_rows();
        if (t.ne.size() != 2 || t.ne[0] != static_cast<uint64_t>(c.engram_head_dim) || t.ne[1] < min_rows) {
            throw std::runtime_error("deepseek41: per_layer_token_embd.weight has shape " + gguf_shape_string(t) +
                                     ", expected [" + std::to_string(c.engram_head_dim) + ",>=" +
                                     std::to_string(min_rows) + "]");
        }
    }

    for (int i = 0; i < c.n_layer; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        require_tensor(g, p + "attn_norm.weight", {H});
        require_tensor(g, p + "attn_sinks.weight", {nh});
        require_tensor(g, p + "attn_q_a.weight", {H, qr});
        require_tensor(g, p + "attn_q_a_norm.weight", {qr});
        require_tensor(g, p + "attn_q_b.weight", {qr, nh * D});
        require_tensor(g, p + "attn_kv.weight", {H, D});
        require_tensor(g, p + "attn_kv_a_norm.weight", {D});
        if (g.tensors.count(p + "attn_output_a.slice.0.weight")) {
            for (uint64_t gr = 0; gr < og; ++gr)
                require_tensor(g, p + "attn_output_a.slice." + std::to_string(gr) + ".weight", {nh * D / og, orank});
        } else {
            require_tensor(g, p + "attn_output_a.weight", {nh * D / og, orank, og}, /*allow_2d_3d_equiv=*/true);
        }
        require_tensor(g, p + "attn_output_b.weight", {og * orank, H});

        require_tensor(g, p + "hc_attn_fn.weight", {hc_dim, hc_mix});
        require_tensor(g, p + "hc_attn_base.weight", {hc_mix});
        require_tensor(g, p + "hc_attn_scale.weight", {3});
        require_tensor(g, p + "hc_ffn_fn.weight", {hc_dim, hc_mix});
        require_tensor(g, p + "hc_ffn_base.weight", {hc_mix});
        require_tensor(g, p + "hc_ffn_scale.weight", {3});

        if (c.is_kv_source(i)) {
            require_tensor(g, p + "attn_compressor_kv.weight", {H, D});
            require_tensor(g, p + "attn_compressor_norm.weight", {D});
            if (c.compress_ratios[static_cast<size_t>(i)] > 1) {
                require_tensor(g, p + "attn_compressor_gate.weight", {H, D});
            }
            require_tensor(g, p + "indexer.attn_k.weight", {D, idx_d});
            require_tensor(g, p + "indexer.k_norm.weight", {idx_d});
        }
        if (c.is_topk_source(i)) {
            require_tensor(g, p + "indexer.attn_q_b.weight", {qr, idx_h * idx_d});
            require_tensor(g, p + "indexer.proj.weight", {H, idx_h});
        }
        if (c.engram_index(i) >= 0) {
            const uint64_t in_dim = static_cast<uint64_t>(c.engram_cols) * static_cast<uint64_t>(c.engram_head_dim);
            require_tensor(g, p + "engram_kv.weight", {in_dim, H * (hc + 1)});
            require_tensor(g, p + "engram_gate.weight", {H, hc});
        }

        require_tensor(g, p + "ffn_norm.weight", {H});
        require_tensor(g, p + "ffn_gate_inp.weight", {H, E});
        require_tensor(g, p + "exp_probs_b.bias", {E});
        require_tensor(g, p + "ffn_gate_exps.weight", {H, F, E});
        require_tensor(g, p + "ffn_up_exps.weight", {H, F, E});
        require_tensor(g, p + "ffn_down_exps.weight", {F, H, E});
        if (c.n_expert_shared > 0) {
            require_tensor(g, p + "ffn_gate_shexp.weight", {H, Fsh});
            require_tensor(g, p + "ffn_up_shexp.weight", {H, Fsh});
            require_tensor(g, p + "ffn_down_shexp.weight", {Fsh, H});
        }
    }
}

std::vector<float> ds41_rope_freqs(const Ds41Config &cfg, bool compressed) {
    const int rd = cfg.rope_dim;
    const float base = compressed ? cfg.compress_rope_theta : cfg.rope_theta;
    std::vector<float> freqs(size_t(rd / 2));
    for (size_t i = 0; i < freqs.size(); ++i)
        freqs[i] = 1.0f / std::pow(base, float(2 * i) / float(rd));
    if (compressed && cfg.rope_orig_ctx > 0 && cfg.rope_factor > 1.0f) {
        constexpr double two_pi = 6.283185307179586476925286766559;
        auto correction = [&](float rotations) {
            return double(rd) * std::log(double(cfg.rope_orig_ctx) / (double(rotations) * two_pi)) /
                   (2.0 * std::log(double(base)));
        };
        const double low = std::max(std::floor(correction(cfg.rope_beta_fast)), 0.0);
        const double high = std::min(std::ceil(correction(cfg.rope_beta_slow)), double(rd - 1));
        const double width = std::max(high - low, 1e-3);
        for (size_t i = 0; i < freqs.size(); ++i) {
            const double smooth = 1.0 - std::clamp((double(i) - low) / width, 0.0, 1.0);
            freqs[i] = float(double(freqs[i]) / double(cfg.rope_factor) * (1.0 - smooth) + double(freqs[i]) * smooth);
        }
    }
    return freqs;
}

}  // namespace tqllm
