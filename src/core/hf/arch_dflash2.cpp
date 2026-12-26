// DFlash2DraftModel: native Hugging Face folder loader for BF16 and fractional_q4 DFlash2 drafters.
// Maps config.json + safetensors in place as a "dflash" GgufFile consumed by Dflash2Drafter.
#include "hf_arch.hpp"

#include "gguf.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm {

// HF target_layer_ids are zero-based layer indices whose OUTPUT feeds the drafter (the same convention the Metal loaders
// read with tap_offset = 1). dflash.target_layers is one-based: the CUDA/Vulkan drafters tap the output of layer (v - 1).
std::vector<double> dflash2_target_layers_from_hf(const std::vector<double> & hf_ids) {
    std::vector<double> out;
    out.reserve(hf_ids.size());
    for (double id : hf_ids) {
        if (!(id >= 0)) throw std::runtime_error("hf: DFlash2DraftModel negative target_layer_ids entry");
        out.push_back(id + 1.0);
    }
    return out;
}

// Muse-Glimmer-1.5-30B GGUF drafters converted before 3.6.1 hold the zero-based HF ids unchanged, so every tap was one
// layer early (#279, #300). Only that exact list at Muse's width is corrected; Meta's own file already has {2,14,26,38,50}.
std::vector<double> dflash2_target_layers_from_gguf(const std::vector<double> & stored, int hidden) {
    static const std::vector<double> muse_hf_ids = {1, 13, 25, 37, 49};
    return hidden == 6656 && stored == muse_hf_ids ? dflash2_target_layers_from_hf(stored) : stored;
}

namespace {

double req_num(const Json & o, const char * k) {
    const Json * v = o.get(k);
    if (!v || v->kind != Json::Number || !std::isfinite(v->num)) {
        throw std::runtime_error(std::string("hf: dflash2 missing/invalid ") + k);
    }
    return v->num;
}

double opt_num(const Json & o, const char * k, double fallback) {
    const Json * v = o.get(k);
    if (!v || v->kind == Json::Null) return fallback;
    if (v->kind != Json::Number || !std::isfinite(v->num)) {
        throw std::runtime_error(std::string("hf: dflash2 invalid number for ") + k);
    }
    return v->num;
}

}  // namespace

void hf_map_dflash2(const HfFolder & h, GgufFile & f) {
    const Json * dc = h.section("dflash_config");
    if (!dc) {
        throw std::runtime_error("hf: DFlash2DraftModel missing dflash_config");
    }

    const std::string A = "dflash.";
    auto key = [&](const std::string & k, double v) { f.kv[A + k].num = v; };

    const double hidden = req_num(h.config(), "hidden_size");
    const double heads = req_num(h.config(), "num_attention_heads");
    const double head_dim = opt_num(h.config(), "head_dim", hidden / heads);
    const int nl = hf_whole(req_num(h.config(), "num_hidden_layers"), "num_hidden_layers");

    double rope_theta = opt_num(h.config(), "rope_theta", 10000.0);
    if (const Json * rp = h.section("rope_parameters")) {
        rope_theta = opt_num(*rp, "rope_theta", rope_theta);
    } else if (const Json * rs = h.section("rope_scaling")) {
        rope_theta = opt_num(*rs, "rope_theta", rope_theta);
    }

    f.kv["general.name"].str = "DFlash2DraftModel";
    key("embedding_length", hidden);
    key("feed_forward_length", req_num(h.config(), "intermediate_size"));
    key("attention.head_count", heads);
    key("attention.head_count_kv", req_num(h.config(), "num_key_value_heads"));
    key("attention.key_length", head_dim);
    key("block_count", double(nl));
    key("block_size", req_num(*dc, "block_size"));
    key("conv_group_size", req_num(*dc, "conv_group_size"));
    key("conv_kernel_size", req_num(*dc, "conv_kernel_size"));
    key("attention.sliding_window", opt_num(h.config(), "sliding_window", 2048.0));
    key("selector_rank", req_num(*dc, "selector_rank"));
    key("selector_top_k", req_num(*dc, "selector_top_k"));
    key("rope.freq_base", rope_theta);
    key("attention.layer_norm_rms_epsilon", req_num(h.config(), "rms_norm_eps"));
    f.kv["tokenizer.ggml.mask_token_id"].num = req_num(*dc, "mask_token_id");

    const Json * tl = dc->get("target_layer_ids");
    if (!tl || tl->kind != Json::Array || tl->arr.empty()) {
        throw std::runtime_error("hf: DFlash2DraftModel missing dflash_config.target_layer_ids");
    }
    std::vector<double> ids;
    ids.reserve(tl->arr.size());
    for (const Json & v : tl->arr) {
        if (v.kind != Json::Number || !std::isfinite(v.num)) {
            throw std::runtime_error("hf: DFlash2DraftModel invalid target_layer_ids entry");
        }
        ids.push_back(v.num);
    }
    f.kv[A + "target_layers"].arr = dflash2_target_layers_from_hf(ids);

    const std::string P = (h.has("model.fc.weight") || h.has("model.fc.weight_packed")) ? "model." : "";
    auto & T = f.tensors;
    T["fc.weight"] = h.matrix(P + "fc");
    T["enc.output_norm.weight"] = h.norm(P + "hidden_norm.weight", false);
    T["output_norm.weight"] = h.norm(P + "norm.weight", false);
    T["selector_hidden.weight"] = h.matrix(P + "candidate_selector.hidden_projection");
    T["selector_predecessor.weight"] = h.plain(P + "candidate_selector.predecessor_codebook");
    T["selector_successor.weight"] = h.plain(P + "candidate_selector.successor_codebook");

    for (int l = 0; l < nl; ++l) {
        const std::string s = P + "layers." + std::to_string(l) + ".";
        const std::string d = "blk." + std::to_string(l) + ".";
        T[d + "attn_norm.weight"] = h.norm(s + "input_layernorm.weight", false);
        T[d + "attn_q_norm.weight"] = h.norm(s + "self_attn.q_norm.weight", false);
        T[d + "attn_k_norm.weight"] = h.norm(s + "self_attn.k_norm.weight", false);
        T[d + "ffn_norm.weight"] = h.norm(s + "post_attention_layernorm.weight", false);
        T[d + "attn_conv_base"] = h.plain(s + "attention_conv.base_kernel");
        T[d + "ffn_conv_base"] = h.plain(s + "mlp_conv.base_kernel");
        T[d + "attn_conv_proj.weight"] = h.matrix(s + "attention_conv.kernel_projection");
        T[d + "ffn_conv_proj.weight"] = h.matrix(s + "mlp_conv.kernel_projection");
        T[d + "attn_q.weight"] = h.matrix(s + "self_attn.q_proj");
        T[d + "attn_k.weight"] = h.matrix(s + "self_attn.k_proj");
        T[d + "attn_v.weight"] = h.matrix(s + "self_attn.v_proj");
        T[d + "attn_output.weight"] = h.matrix(s + "self_attn.o_proj");
        T[d + "ffn_gate.weight"] = h.matrix(s + "mlp.gate_proj");
        T[d + "ffn_up.weight"] = h.matrix(s + "mlp.up_proj");
        T[d + "ffn_down.weight"] = h.matrix(s + "mlp.down_proj");
    }
}

}  // namespace tqllm
