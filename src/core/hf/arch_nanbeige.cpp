// Nanbeige4.x (NanbeigeForCausalLM, Nanbeige/Nanbeige4.3-3B): the folder as published, BF16 as stored, in the engine's
// tensor names (src/models/nanbeige/nanbeige4/nanbeige_config.hpp holds the schema). The tokenizer is the folder's
// tokenizer.json (Llama-style BPE, Metaspace, byte fallback; pre "nanbeige" in src/core/tokenizer.cpp).
#include "hf_arch.hpp"

#include "gguf.hpp"

#include <filesystem>
#include <regex>
#include <stdexcept>
#include <string>

namespace tqllm {

void hf_map_nanbeige(const HfFolder & h, GgufFile & f) {
    const std::string A = "nanbeige.";
    auto key = [&](const std::string & k, double v) { f.kv[A + k].num = v; };
    const int L = h.count("num_hidden_layers");
    const Json * n_loops = h.config().get("num_loops");
    const int loops = n_loops && n_loops->kind != Json::Null ? h.count("num_loops") : 1;
    const Json * no_norm = h.config().get("skip_loop_final_norm");  // true / false
    const bool skip = no_norm && no_norm->num != 0;
    f.kv["general.name"].str = "Nanbeige4";
    key("block_count", L);
    key("context_length", h.num("max_position_embeddings"));
    key("embedding_length", h.num("hidden_size"));
    key("feed_forward_length", h.num("intermediate_size"));
    key("attention.head_count", h.num("num_attention_heads"));
    key("attention.head_count_kv", h.num("num_key_value_heads"));
    key("attention.key_length", h.num("head_dim"));
    key("attention.layer_norm_rms_epsilon", h.num("rms_norm_eps"));
    key("rope.freq_base", h.num("rope_theta"));
    key("vocab_size", h.num("vocab_size"));
    key("loop.num_passes", loops);
    key("loop.norm_each_pass", skip ? 0 : 1);

    if (std::filesystem::exists(h.dir() / "tokenizer.json")) h.tokenizer(f, "nanbeige", h.count("vocab_size"));  // the schema test folders carry none

    auto & T = f.tensors;
    T["token_embd.weight"] = h.plain("model.embed_tokens.weight");
    T["output_norm.weight"] = h.norm("model.norm.weight", false);
    T["output.weight"] = h.plain("lm_head.weight");
    for (int l = 0; l < L; ++l) {
        const std::string s = "model.layers." + std::to_string(l) + ".", d = "blk." + std::to_string(l) + ".";
        T[d + "attn_norm.weight"] = h.norm(s + "input_layernorm.weight", false);
        T[d + "attn_q.weight"] = h.matrix(s + "self_attn.q_proj");
        T[d + "attn_k.weight"] = h.matrix(s + "self_attn.k_proj");
        T[d + "attn_v.weight"] = h.matrix(s + "self_attn.v_proj");
        T[d + "attn_output.weight"] = h.matrix(s + "self_attn.o_proj");
        T[d + "ffn_norm.weight"] = h.norm(s + "post_attention_layernorm.weight", false);
        T[d + "ffn_gate.weight"] = h.matrix(s + "mlp.gate_proj");
        T[d + "ffn_up.weight"] = h.matrix(s + "mlp.up_proj");
        T[d + "ffn_down.weight"] = h.matrix(s + "mlp.down_proj");
    }
    // tqt_dense.gguf in the folder (optional, tools/convert/nanbeige/tqt_quant.py): the dense matrices as TQT (type 306, TQ4's rotated basis)
    const std::filesystem::path overlay = h.dir() / "tqt_dense.gguf";
    if (std::filesystem::exists(overlay)) {
        const GgufFile o = gguf_open(overlay.string());
        for (const auto & [name, t] : o.tensors) {
            auto it = T.find(name);
            if (it == T.end()) throw std::runtime_error("nanbeige: tqt_dense.gguf tensor " + name + " is not a tensor of the model");
            if (t.type != GGML_TQT) throw std::runtime_error("nanbeige: tqt_dense.gguf tensor " + name + " is not TQT");
            if (t.ne != it->second.ne) throw std::runtime_error("nanbeige: tqt_dense.gguf tensor " + name + " has another shape");
            GgufTensor g = t;
            g.file = overlay.string();
            it->second = g;
        }
        if (o.kv.count("tqllm.tqt.code")) f.kv["tqllm.tqt.code"] = o.kv.at("tqllm.tqt.code");
    }
}

}  // namespace tqllm
