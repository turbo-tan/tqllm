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

std::vector<uint32_t> parse_per_layer_u32(const GgufFile & gguf, const std::string & key, uint32_t n_layer) {
    auto it = gguf.kv.find(key);
    if (it == gguf.kv.end()) {
        throw std::runtime_error("gemma4: missing " + key);
    }
    if (!it->second.arr.empty()) {
        if (it->second.arr.size() != n_layer) {
            throw std::runtime_error("gemma4: " + key + " length mismatch");
        }
        std::vector<uint32_t> vals(n_layer, 0);
        for (uint32_t i = 0; i < n_layer; ++i) {
            if (it->second.arr[i] <= 0.0) {
                throw std::runtime_error("gemma4: " + key + " entries must be > 0");
            }
            vals[i] = static_cast<uint32_t>(it->second.arr[i]);
        }
        return vals;
    }
    if (it->second.num <= 0.0) {
        throw std::runtime_error("gemma4: " + key + " must be > 0");
    }
    return std::vector<uint32_t>(n_layer, static_cast<uint32_t>(it->second.num));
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

bool Gemma4Hparams::has_global_layers() const {
    for (uint32_t i = 0; i < n_layer; ++i) {
        if (!is_swa(i)) {
            return true;
        }
    }
    return false;
}

uint32_t Gemma4Hparams::n_kv_swa_layers() const {
    uint32_t count = 0;
    for (uint32_t i = 0; i < n_layer; ++i) {
        if (has_kv(i) && is_swa(i)) {
            ++count;
        }
    }
    return count;
}

uint32_t Gemma4Hparams::n_kv_global_layers() const {
    uint32_t count = 0;
    for (uint32_t i = 0; i < n_layer; ++i) {
        if (has_kv(i) && !is_swa(i)) {
            ++count;
        }
    }
    return count;
}

uint32_t Gemma4Hparams::head_count_kv(uint32_t layer) const {
    if (layer >= n_layer) {
        throw std::out_of_range("gemma4: layer index out of range");
    }
    if (!n_head_kv_per_layer.empty()) {
        if (layer >= n_head_kv_per_layer.size()) {
            throw std::out_of_range("gemma4: layer index out of range for head_count_kv");
        }
        return n_head_kv_per_layer[layer];
    }
    return n_head_kv;
}

uint32_t Gemma4Hparams::ff_dim(uint32_t layer) const {
    if (layer >= n_layer) {
        throw std::out_of_range("gemma4: layer index out of range");
    }
    if (!n_ff_per_layer.empty()) {
        if (layer >= n_ff_per_layer.size()) {
            throw std::out_of_range("gemma4: layer index out of range for feed_forward_length");
        }
        return n_ff_per_layer[layer];
    }
    return n_ff;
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

    if (gguf.has("gemma4.vocab_size")) {
        hp.vocab_size = req_u32(gguf, "gemma4.vocab_size");
    } else {
        auto tok_it = gguf.kv.find("tokenizer.ggml.tokens");
        if (tok_it != gguf.kv.end() && !tok_it->second.strs.empty()) {
            hp.vocab_size = static_cast<uint32_t>(tok_it->second.strs.size());
        } else {
            hp.vocab_size = 262144;
        }
    }
    if (hp.vocab_size == 0) {
        throw std::runtime_error("gemma4: vocab_size must be > 0");
    }

    hp.n_embd = req_u32(gguf, "gemma4.embedding_length");
    if (hp.n_embd == 0) {
        throw std::runtime_error("gemma4: embedding_length must be > 0");
    }
    hp.n_head = req_u32(gguf, "gemma4.attention.head_count");
    if (hp.n_head == 0) {
        throw std::runtime_error("gemma4: attention.head_count must be > 0");
    }

    hp.n_head_kv_per_layer = parse_per_layer_u32(gguf, "gemma4.attention.head_count_kv", hp.n_layer);
    hp.n_head_kv = hp.n_head_kv_per_layer[0];
    for (uint32_t i = 0; i < hp.n_layer; ++i) {
        const uint32_t kv_h = hp.n_head_kv_per_layer[i];
        if (kv_h > hp.n_head || (hp.n_head % kv_h) != 0) {
            throw std::runtime_error("gemma4: head_count must be divisible by head_count_kv at layer " +
                                     std::to_string(i));
        }
    }

    hp.n_ff_per_layer = parse_per_layer_u32(gguf, "gemma4.feed_forward_length", hp.n_layer);
    hp.n_ff = hp.n_ff_per_layer[0];

    hp.n_embd_head_k = req_u32(gguf, "gemma4.attention.key_length");
    hp.n_embd_head_v = opt_u32(gguf, "gemma4.attention.value_length", hp.n_embd_head_k);
    if (hp.n_embd_head_k == 0 || hp.n_embd_head_k != hp.n_embd_head_v) {
        throw std::runtime_error("gemma4: requires key_length == value_length > 0");
    }

    hp.n_embd_head_k_swa = opt_u32(gguf, "gemma4.attention.key_length_swa", hp.n_embd_head_k);
    hp.n_embd_head_v_swa = opt_u32(gguf, "gemma4.attention.value_length_swa", hp.n_embd_head_k_swa);
    if (hp.n_embd_head_k_swa == 0 || hp.n_embd_head_k_swa != hp.n_embd_head_v_swa) {
        throw std::runtime_error("gemma4: requires key_length_swa == value_length_swa > 0");
    }

    hp.n_swa = req_u32(gguf, "gemma4.attention.sliding_window");
    hp.is_swa_layer = parse_swa_pattern(gguf, hp.n_layer);

    bool any_swa = false;
    for (uint32_t i = 0; i < hp.n_layer; ++i) {
        any_swa = any_swa || hp.is_swa_layer[i];
    }
    if (any_swa && hp.n_swa == 0) {
        throw std::runtime_error("gemma4: sliding_window must be > 0 when SWA layers exist");
    }
    if (hp.has_global_layers() && (hp.n_embd_head_k % 2) != 0) {
        throw std::runtime_error("gemma4: global key_length must be even for proportional RoPE");
    }

    hp.n_kv_shared_layers = opt_u32(gguf, "gemma4.attention.shared_kv_layers", 0);
    if (hp.n_kv_shared_layers >= hp.n_layer) {
        throw std::runtime_error("gemma4: shared_kv_layers must be < block_count");
    }
    hp.n_layer_kv_from_start = hp.n_layer - hp.n_kv_shared_layers;

    for (uint32_t i = hp.n_layer_kv_from_start; i < hp.n_layer; ++i) {
        const uint32_t donor = hp.kv_source_layer(i);
        if (hp.head_count_kv(donor) != hp.head_count_kv(i) ||
            hp.head_dim_k(donor) != hp.head_dim_k(i) ||
            hp.head_dim_v(donor) != hp.head_dim_v(i)) {
            throw std::runtime_error("gemma4: shared-KV layer " + std::to_string(i) +
                                     " geometry does not match donor layer " + std::to_string(donor));
        }
    }

    hp.n_embd_per_layer = opt_u32(gguf, "gemma4.embedding_length_per_layer_input", 0);
    hp.n_ff_exp = opt_u32(gguf, "gemma4.expert_feed_forward_length", 0);
    hp.n_expert = opt_u32(gguf, "gemma4.expert_count", 0);
    hp.n_expert_used = opt_u32(gguf, "gemma4.expert_used_count", 0);

    if (hp.n_expert > 0) {
        if (hp.n_ff_exp == 0) {
            throw std::runtime_error("gemma4: MoE model requires expert_feed_forward_length > 0");
        }
        if (hp.n_expert_used == 0 || hp.n_expert_used > hp.n_expert) {
            throw std::runtime_error("gemma4: expert_used_count must be in [1, expert_count]");
        }
    } else if (hp.n_ff_exp > 0 || hp.n_expert_used > 0) {
        throw std::runtime_error("gemma4: expert_feed_forward_length/expert_used_count set without expert_count");
    }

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
    if (hp.has_global_layers()) {
        names.push_back("rope_freqs.weight");
    }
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
        names.push_back(blk_name(i, "post_attention_norm.weight"));
        if (hp.has_kv(i)) {
            names.push_back(blk_name(i, "attn_k.weight"));
            names.push_back(blk_name(i, "attn_k_norm.weight"));
        }
        names.push_back(blk_name(i, "ffn_norm.weight"));
        names.push_back(blk_name(i, "ffn_gate.weight"));
        names.push_back(blk_name(i, "ffn_up.weight"));
        names.push_back(blk_name(i, "ffn_down.weight"));
        names.push_back(blk_name(i, "post_ffw_norm.weight"));
        if (hp.has_moe()) {
            names.push_back(blk_name(i, "ffn_gate_inp.weight"));
            names.push_back(blk_name(i, "ffn_gate_inp.scale"));
            names.push_back(blk_name(i, "pre_ffw_norm_2.weight"));
            names.push_back(blk_name(i, "post_ffw_norm_1.weight"));
            names.push_back(blk_name(i, "post_ffw_norm_2.weight"));
            names.push_back(blk_name(i, "ffn_gate_up_exps.weight"));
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
    auto require_present = [&](const std::string & name) {
        if (gguf.tensors.find(name) == gguf.tensors.end()) {
            throw std::runtime_error("gemma4: missing required tensor " + name);
        }
    };

    require_present("token_embd.weight");
    require_present("output_norm.weight");
    if (hp.has_global_layers()) {
        require_present("rope_freqs.weight");
    }
    if (hp.has_ple()) {
        require_present("per_layer_token_embd.weight");
        require_present("per_layer_model_proj.weight");
        require_present("per_layer_proj_norm.weight");
    }
    for (uint32_t i = 0; i < hp.n_layer; ++i) {
        require_present(blk_name(i, "attn_norm.weight"));
        require_present(blk_name(i, "attn_q.weight"));
        require_present(blk_name(i, "attn_output.weight"));
        require_present(blk_name(i, "attn_q_norm.weight"));
        require_present(blk_name(i, "post_attention_norm.weight"));
        if (hp.has_kv(i)) {
            require_present(blk_name(i, "attn_k.weight"));
            require_present(blk_name(i, "attn_k_norm.weight"));
        }
        require_present(blk_name(i, "ffn_norm.weight"));
        require_present(blk_name(i, "ffn_gate.weight"));
        require_present(blk_name(i, "ffn_up.weight"));
        require_present(blk_name(i, "ffn_down.weight"));
        require_present(blk_name(i, "post_ffw_norm.weight"));
        if (hp.has_moe()) {
            require_present(blk_name(i, "ffn_gate_inp.weight"));
            require_present(blk_name(i, "ffn_gate_inp.scale"));
            require_present(blk_name(i, "pre_ffw_norm_2.weight"));
            require_present(blk_name(i, "post_ffw_norm_1.weight"));
            require_present(blk_name(i, "post_ffw_norm_2.weight"));
            const bool has_fused = gguf.tensors.find(blk_name(i, "ffn_gate_up_exps.weight")) != gguf.tensors.end();
            if (!has_fused) {
                require_present(blk_name(i, "ffn_gate_exps.weight"));
                require_present(blk_name(i, "ffn_up_exps.weight"));
            }
            require_present(blk_name(i, "ffn_down_exps.weight"));
        }
        if (hp.has_ple()) {
            require_present(blk_name(i, "inp_gate.weight"));
            require_present(blk_name(i, "proj.weight"));
            require_present(blk_name(i, "post_norm.weight"));
        }
    }
}

}  // namespace tqllm
