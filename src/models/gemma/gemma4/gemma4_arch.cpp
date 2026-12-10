#include "gemma4_arch.hpp"

#include <stdexcept>

namespace tqllm {

namespace {

std::string blk_name(uint32_t layer, const char * suffix) {
    return "blk." + std::to_string(layer) + "." + suffix;
}

uint32_t req_u32(const GgufFile & gguf, const std::string & key) {
    double v = gguf.num(key);
    if (v < 0) {
        throw std::runtime_error("gemma4: negative value for " + key);
    }
    return static_cast<uint32_t>(v);
}

uint32_t opt_u32(const GgufFile & gguf, const std::string & key, uint32_t fallback) {
    return gguf.has(key) ? req_u32(gguf, key) : fallback;
}

std::vector<bool> parse_swa_pattern(const GgufFile & gguf, uint32_t n_layer) {
    const std::string key = "gemma4.attention.sliding_window_pattern";
    auto it = gguf.kv.find(key);
    if (it == gguf.kv.end()) {
        throw std::runtime_error("gemma4: missing " + key);
    }
    std::vector<bool> pat(n_layer, false);
    if (!it->second.arr.empty()) {
        if (it->second.arr.size() != n_layer) {
            throw std::runtime_error("gemma4: sliding_window_pattern length mismatch");
        }
        for (uint32_t i = 0; i < n_layer; ++i) {
            pat[i] = it->second.arr[i] != 0.0;
        }
        return pat;
    }
    uint32_t period = static_cast<uint32_t>(it->second.num);
    if (period == 0) {
        throw std::runtime_error("gemma4: sliding_window_pattern period must be > 0");
    }
    for (uint32_t i = 0; i < n_layer; ++i) {
        pat[i] = ((i + 1) % period) != 0;
    }
    return pat;
}

}  // namespace

bool Gemma4Hparams::is_swa(uint32_t layer) const {
    if (layer >= n_layer || layer >= is_swa_layer.size()) {
        throw std::out_of_range("gemma4: layer index out of range");
    }
    return is_swa_layer[layer];
}

bool Gemma4Hparams::has_kv(uint32_t layer) const {
    if (layer >= n_layer) {
        throw std::out_of_range("gemma4: layer index out of range");
    }
    return layer < n_layer_kv_from_start;
}

uint32_t Gemma4Hparams::kv_source_layer(uint32_t layer) const {
    if (has_kv(layer)) {
        return layer;
    }
    const bool want_swa = is_swa(layer);
    for (uint32_t src = n_layer_kv_from_start; src > 0; --src) {
        const uint32_t idx = src - 1;
        if (is_swa(idx) == want_swa) {
            return idx;
        }
    }
    throw std::runtime_error("gemma4: no preceding KV donor layer matching attention type");
}

uint32_t Gemma4Hparams::head_dim_k(uint32_t layer) const {
    return is_swa(layer) && n_embd_head_k_swa > 0 ? n_embd_head_k_swa : n_embd_head_k;
}

uint32_t Gemma4Hparams::head_dim_v(uint32_t layer) const {
    return is_swa(layer) && n_embd_head_v_swa > 0 ? n_embd_head_v_swa : n_embd_head_v;
}

float Gemma4Hparams::layer_rope_base(uint32_t layer) const {
    return is_swa(layer) ? rope_freq_base_swa : rope_freq_base;
}

Gemma4Variant gemma4_detect_variant(uint32_t n_layer, uint32_t n_expert, uint32_t n_embd_per_layer) {
    if (n_layer == 30 && n_expert > 0) {
        return Gemma4Variant::MoE26B_A4B;
    }
    if (n_layer == 35 && n_embd_per_layer > 0) {
        return Gemma4Variant::E2B;
    }
    if (n_layer == 42 && n_embd_per_layer > 0) {
        return Gemma4Variant::E4B;
    }
    if (n_layer == 60 && n_expert == 0) {
        return Gemma4Variant::Dense31B;
    }
    if (n_layer == 48 && n_expert == 0) {
        return Gemma4Variant::Dense12B;
    }
    return Gemma4Variant::Unknown;
}

const char * gemma4_variant_name(Gemma4Variant v) {
    switch (v) {
        case Gemma4Variant::E2B: return "gemma-4-E2B";
        case Gemma4Variant::E4B: return "gemma-4-E4B";
        case Gemma4Variant::Dense12B: return "gemma-4-12B";
        case Gemma4Variant::MoE26B_A4B: return "gemma-4-26B-A4B";
        case Gemma4Variant::Dense31B: return "gemma-4-31B";
        case Gemma4Variant::Unknown:
        default: return "gemma-4-unknown";
    }
}

Gemma4Hparams gemma4_parse_hparams(const GgufFile & gguf) {
    const std::string arch = gguf.str("general.architecture");
    if (arch != "gemma4") {
        throw std::runtime_error("gemma4: unexpected architecture '" + arch + "'");
    }

    Gemma4Hparams hp;
    hp.n_layer = req_u32(gguf, "gemma4.block_count");
    if (hp.n_layer == 0) {
        throw std::runtime_error("gemma4: block_count must be > 0");
    }
    hp.vocab_size = opt_u32(gguf, "gemma4.vocab_size", 262144);
    hp.n_embd = req_u32(gguf, "gemma4.embedding_length");
    hp.n_head = req_u32(gguf, "gemma4.attention.head_count");
    hp.n_head_kv = req_u32(gguf, "gemma4.attention.head_count_kv");
    hp.n_ff = req_u32(gguf, "gemma4.feed_forward_length");

    hp.n_embd_head_k = req_u32(gguf, "gemma4.attention.key_length");
    hp.n_embd_head_v = opt_u32(gguf, "gemma4.attention.value_length", hp.n_embd_head_k);
    if (hp.n_embd_head_k != hp.n_embd_head_v) {
        throw std::runtime_error("gemma4: requires key_length == value_length");
    }

    hp.n_embd_head_k_swa = opt_u32(gguf, "gemma4.attention.key_length_swa", hp.n_embd_head_k);
    hp.n_embd_head_v_swa = opt_u32(gguf, "gemma4.attention.value_length_swa", hp.n_embd_head_k_swa);
    if (hp.n_embd_head_k_swa != hp.n_embd_head_v_swa) {
        throw std::runtime_error("gemma4: requires key_length_swa == value_length_swa");
    }

    hp.n_swa = req_u32(gguf, "gemma4.attention.sliding_window");
    hp.is_swa_layer = parse_swa_pattern(gguf, hp.n_layer);

    hp.n_kv_shared_layers = opt_u32(gguf, "gemma4.attention.shared_kv_layers", 0);
    if (hp.n_kv_shared_layers >= hp.n_layer) {
        throw std::runtime_error("gemma4: shared_kv_layers must be < block_count");
    }
    hp.n_layer_kv_from_start = hp.n_layer - hp.n_kv_shared_layers;

    hp.n_embd_per_layer = opt_u32(gguf, "gemma4.embedding_length_per_layer_input", 0);
    hp.n_ff_exp = opt_u32(gguf, "gemma4.expert_feed_forward_length", 0);
    hp.n_expert = opt_u32(gguf, "gemma4.expert_count", 0);
    hp.n_expert_used = opt_u32(gguf, "gemma4.expert_used_count", 0);

    hp.f_norm_rms_eps = static_cast<float>(gguf.num("gemma4.attention.layer_norm_rms_epsilon", 1e-6));
    hp.f_attention_scale = 1.0f;
    hp.f_final_logit_softcapping = static_cast<float>(gguf.num("gemma4.final_logit_softcapping", 0.0));
    hp.rope_freq_base = static_cast<float>(gguf.num("gemma4.rope.freq_base", 1000000.0));
    hp.rope_freq_base_swa = static_cast<float>(gguf.num("gemma4.rope.freq_base_swa", 10000.0));

    hp.variant = gemma4_detect_variant(hp.n_layer, hp.n_expert, hp.n_embd_per_layer);
    return hp;
}

std::vector<std::string> gemma4_required_tensors(const Gemma4Hparams & hp) {
    std::vector<std::string> names;
    names.push_back("token_embd.weight");
    names.push_back("output_norm.weight");
    if (hp.has_ple()) {
        names.push_back("per_layer_token_embd.weight");
        names.push_back("per_layer_model_proj.weight");
        names.push_back("per_layer_proj_norm.weight");
    }
    for (uint32_t i = 0; i < hp.n_layer; ++i) {
        names.push_back(blk_name(i, "attn_norm.weight"));
        names.push_back(blk_name(i, "attn_q.weight"));
        names.push_back(blk_name(i, "attn_output.weight"));
        names.push_back(blk_name(i, "attn_q_norm.weight"));
        names.push_back(blk_name(i, "attn_post_norm.weight"));
        if (hp.has_kv(i)) {
            names.push_back(blk_name(i, "attn_k.weight"));
            names.push_back(blk_name(i, "attn_k_norm.weight"));
        }
        if (hp.uses_proportional_rope(i)) {
            names.push_back(blk_name(i, "rope_freqs.weight"));
        }
        names.push_back(blk_name(i, "ffn_norm.weight"));
        names.push_back(blk_name(i, "ffn_gate.weight"));
        names.push_back(blk_name(i, "ffn_up.weight"));
        names.push_back(blk_name(i, "ffn_down.weight"));
        names.push_back(blk_name(i, "ffn_post_norm.weight"));
        if (hp.has_moe()) {
            names.push_back(blk_name(i, "ffn_gate_inp.weight"));
            names.push_back(blk_name(i, "ffn_down_exps.weight"));
        }
        if (hp.has_ple()) {
            names.push_back(blk_name(i, "inp_gate.weight"));
            names.push_back(blk_name(i, "proj.weight"));
            names.push_back(blk_name(i, "post_norm.weight"));
        }
    }
    return names;
}

void gemma4_validate_gguf(const GgufFile & gguf) {
    const Gemma4Hparams hp = gemma4_parse_hparams(gguf);
    for (const auto & name : gemma4_required_tensors(hp)) {
        if (gguf.tensors.find(name) == gguf.tensors.end()) {
            throw std::runtime_error("gemma4: missing required tensor " + name);
        }
    }
    for (uint32_t i = 0; i < hp.n_layer; ++i) {
        if (!hp.has_kv(i)) {
            (void) hp.kv_source_layer(i);
        }
    }
}

}  // namespace tqllm
