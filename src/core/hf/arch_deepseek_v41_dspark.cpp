// DeepSeek-V4.1 DSpark draft layers (`mtp.0..2`) inside a Hugging Face / EXL3 checkpoint folder.
// Maps only the MTP tensors into the same GGUF "dflash" naming used by standalone DSpark GGUF drafters,
// so non-MTP shards of a full checkpoint folder are never read.
#include "hf_arch.hpp"

#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm {

void hf_map_ds41_dspark(const HfFolder & h, GgufFile & f) {
    const std::string A = "dflash.";
    auto key = [&](const std::string & k, double v) { f.kv[A + k].num = v; };
    auto opt = [&](const char * k, double fallback) {
        const Json * v = h.config().get(k);
        return (v && (v->kind == Json::Number || v->kind == Json::Bool)) ? v->num : fallback;
    };
    auto checked_int = [](double v, const char * name, int lo, int hi) {
        if (!std::isfinite(v) || std::floor(v) != v || v < double(lo) || v > double(hi))
            throw std::runtime_error(std::string("hf: DeepSeek-V4.1 DSpark invalid ") + name);
        return int(v);
    };

    const int L = checked_int(opt("num_nextn_predict_layers", 0), "num_nextn_predict_layers", 1, 64);
    const int H = checked_int(h.num("hidden_size"), "hidden_size", 1, 131072);
    const int E = checked_int(h.num("dspark_n_routed_experts"), "dspark_n_routed_experts", 1, 1024);
    const int o_groups = checked_int(h.num("o_groups"), "o_groups", 1, 256);
    const int markov_rank = checked_int(h.num("dspark_markov_rank"), "dspark_markov_rank", 1, 65536);
    const double swiglu_lim = opt("swiglu_limit", 10.0);
    if (!std::isfinite(swiglu_lim) || swiglu_lim <= 0.0)
        throw std::runtime_error("hf: DeepSeek-V4.1 DSpark invalid swiglu_limit");

    f.kv["general.architecture"].str = "dflash";
    f.kv["general.name"].str = "DeepSeek-V4.1 DSpark draft";
    key("block_count", L);
    key("context_length", opt("max_position_embeddings", 1048576));
    key("embedding_length", H);
    key("feed_forward_length", h.num("moe_intermediate_size"));
    key("attention.head_count", h.num("num_attention_heads"));
    key("attention.head_count_kv", h.num("num_key_value_heads"));
    key("attention.key_length", h.num("head_dim"));
    key("attention.value_length", h.num("head_dim"));
    key("rope.dimension_count", h.num("qk_rope_head_dim"));
    key("rope.freq_base", h.num("rope_theta"));
    key("attention.layer_norm_rms_epsilon", h.num("rms_norm_eps"));
    key("attention.q_lora_rank", h.num("q_lora_rank"));
    key("attention.sliding_window", h.num("sliding_window"));
    key("attention.output_group_count", o_groups);
    key("attention.output_lora_rank", h.num("o_lora_rank"));
    key("expert_count", E);
    key("expert_used_count", h.num("dspark_num_experts_per_tok"));
    key("expert_feed_forward_length", h.num("moe_intermediate_size"));
    key("expert_shared_count", opt("n_shared_experts", 1));
    key("expert_weights_scale", opt("routed_scaling_factor", 1.5));
    key("expert_weights_norm", opt("norm_topk_prob", 1));
    key("expert_gating_func", 4);
    key("hyper_connection.count", opt("hc_mult", 4));
    key("hyper_connection.sinkhorn_iterations", opt("hc_sinkhorn_iters", 20));
    key("hyper_connection.epsilon", opt("hc_eps", 1e-6));
    key("hyper_connection.single_pass", 1);
    key("block_size", h.num("dspark_block_size"));
    key("sample_from_anchor", 1);
    key("has_confidence_head", 1);
    f.kv["tokenizer.ggml.mask_token_id"].num = h.num("dspark_noise_token_id");

    f.kv[A + "swiglu_clamp_exp"].arr.assign(size_t(L), swiglu_lim);
    f.kv[A + "swiglu_clamp_shexp"].arr.assign(size_t(L), swiglu_lim);
    f.kv[A + "attention.compress_ratios"].arr.assign(size_t(L), 0.0);

    const Json * tl = h.config().get("dspark_target_layer_ids");
    if (!tl || tl->kind != Json::Array || tl->arr.empty())
        throw std::runtime_error("hf: DeepSeek-V4.1 DSpark config has no dspark_target_layer_ids");
    auto & tarr = f.kv[A + "target_layers"].arr;
    tarr.clear();
    for (const auto & v : tl->arr) {
        if (v.kind != Json::Number)
            throw std::runtime_error("hf: DeepSeek-V4.1 DSpark dspark_target_layer_ids must be numbers");
        tarr.push_back(v.num);
    }

    auto & T = f.tensors;
    T["fc.weight"] = h.matrix("mtp.0.main_proj");
    T["enc.output_norm.weight"] = h.norm("mtp.0.main_norm.weight", false);

    for (int l = 0; l < L; ++l) {
        const std::string s = "mtp." + std::to_string(l) + ".";
        const std::string d = "blk." + std::to_string(l) + ".";
        T[d + "attn_norm.weight"] = h.norm(s + "attn_norm.weight", false);
        T[d + "ffn_norm.weight"] = h.norm(s + "ffn_norm.weight", false);
        T[d + "attn_q_a.weight"] = h.matrix(s + "attn.wq_a");
        T[d + "attn_q_a_norm.weight"] = h.norm(s + "attn.q_norm.weight", false);
        T[d + "attn_q_b.weight"] = h.matrix(s + "attn.wq_b");
        T[d + "attn_kv.weight"] = h.matrix(s + "attn.wkv");
        T[d + "attn_kv_a_norm.weight"] = h.norm(s + "attn.kv_norm.weight", false);
        T[d + "attn_sinks.weight"] = h.norm(s + "attn.attn_sink", false);
        if (h.has(s + "attn.wo_a.slice.0.trellis") || h.has(s + "attn.wo_a.slice.0.weight")) {
            for (int g = 0; g < o_groups; ++g)
                T[d + "attn_output_a.slice." + std::to_string(g) + ".weight"] =
                    h.matrix(s + "attn.wo_a.slice." + std::to_string(g));
        } else {
            T[d + "attn_output_a.weight"] = h.matrix(s + "attn.wo_a");
        }
        T[d + "attn_output_b.weight"] = h.matrix(s + "attn.wo_b");

        T[d + "hc_attn_fn.weight"] = h.plain(s + "hc_attn_fn");
        T[d + "hc_attn_base.weight"] = h.norm(s + "hc_attn_base", false);
        T[d + "hc_attn_scale.weight"] = h.norm(s + "hc_attn_scale", false);
        T[d + "hc_ffn_fn.weight"] = h.plain(s + "hc_ffn_fn");
        T[d + "hc_ffn_base.weight"] = h.norm(s + "hc_ffn_base", false);
        T[d + "hc_ffn_scale.weight"] = h.norm(s + "hc_ffn_scale", false);

        T[d + "ffn_gate_inp.weight"] = h.values(s + "ffn.gate.weight", GGML_F32, {uint64_t(E), uint64_t(H)});
        T[d + "exp_probs_b.bias"] = h.norm(s + "ffn.gate.bias", false);
        T[d + "ffn_gate_shexp.weight"] = h.matrix(s + "ffn.shared_experts.w1");
        T[d + "ffn_up_shexp.weight"] = h.matrix(s + "ffn.shared_experts.w3");
        T[d + "ffn_down_shexp.weight"] = h.matrix(s + "ffn.shared_experts.w2");

        std::vector<std::string> g_mods, u_mods, d_mods;
        g_mods.reserve(size_t(E));
        u_mods.reserve(size_t(E));
        d_mods.reserve(size_t(E));
        for (int e = 0; e < E; ++e) {
            const std::string ep = s + "ffn.experts." + std::to_string(e) + ".";
            g_mods.push_back(ep + "w1");
            u_mods.push_back(ep + "w3");
            d_mods.push_back(ep + "w2");
        }
        T[d + "ffn_gate_exps.weight"] = h.stack(g_mods);
        T[d + "ffn_up_exps.weight"] = h.stack(u_mods);
        T[d + "ffn_down_exps.weight"] = h.stack(d_mods);
    }

    const std::string last = "mtp." + std::to_string(L - 1) + ".";
    T["output_norm.weight"] = h.norm(last + "norm.weight", false);
    T["markov_w1.weight"] = h.matrix(last + "markov_head.markov_w1");
    T["markov_w2.weight"] = h.matrix(last + "markov_head.markov_w2");
    if (h.has(last + "confidence_head.proj.weight")) {
        T["conf_proj.weight"] = h.values(last + "confidence_head.proj.weight", GGML_F32,
                                         {1u, uint64_t(H + markov_rank)});
    }
}

GgufFile hf_open_ds41_dspark(const std::string & path) {
    const HfFolder h(path);
    const std::string arch = h.architecture();
    if (arch != "DeepseekV41ForCausalLM")
        throw std::runtime_error("hf: expected DeepseekV41ForCausalLM DSpark folder, got '" + arch + "' (" + path + ")");
    GgufFile f;
    f.path = path;
    hf_map_ds41_dspark(h, f);
    return f;
}

}  // namespace tqllm
