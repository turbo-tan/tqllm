// Muse-Glimmer-1.5 (MuseGlimmerForConditionalGeneration): native Hugging Face folder loader.
// Maps text_config / root config + safetensors shards in place as a "muse-glimmer" GgufFile:
// - 4 per-layer centered norms are folded (+1.0 in F32), while final norm.weight stays unfolded (offset 0.0).
// - qk_scale_factor (3.87) is absorbed once into synthesized F32 attn_q_norm.weight (attn_k_norm.weight = 1.0).
// - NeoX rotate_half RoPE is flagged via muse-glimmer.rope.interleaved = 0.
// - Optional tqt_dense.gguf overlay replaces dense matrices in place (TQT / TQT3 / Q8_0).
#include "hf_arch.hpp"

#include "gguf.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm {
namespace {

const Json * find_cfg(const HfFolder & h, const char * key) {
    if (const Json * v = h.config().get(key)) return v;
    return h.root().get(key);
}

double req_cfg_num(const HfFolder & h, const char * key) {
    const Json * v = find_cfg(h, key);
    if (!v || v->kind != Json::Number || !std::isfinite(v->num)) {
        throw std::runtime_error(std::string("hf: muse-glimmer missing/invalid ") + key);
    }
    return v->num;
}

double opt_cfg_num(const HfFolder & h, const char * key, double fallback) {
    const Json * v = find_cfg(h, key);
    if (!v || v->kind == Json::Null) return fallback;
    if (v->kind != Json::Number || !std::isfinite(v->num)) {
        throw std::runtime_error(std::string("hf: muse-glimmer invalid number for ") + key);
    }
    return v->num;
}

bool extract_theta_entry(const Json * v, double & out) {
    if (!v) return false;
    if (v->kind == Json::Number && std::isfinite(v->num)) {
        out = v->num;
        return true;
    }
    if (v->kind == Json::Object) {
        const Json * rt = v->get("rope_theta");
        if (rt && rt->kind == Json::Number && std::isfinite(rt->num)) {
            out = rt->num;
            return true;
        }
    }
    return false;
}

GgufTensor make_const_f32(uint64_t n, float val) {
    GgufTensor t;
    t.type = GGML_F32;
    t.ne = {n};
    t.bytes = n * sizeof(float);
    t.make = [n, val]() {
        std::vector<char> raw(size_t(n) * sizeof(float));
        for (uint64_t i = 0; i < n; ++i) {
            std::memcpy(raw.data() + size_t(i) * sizeof(float), &val, sizeof(float));
        }
        return raw;
    };
    return t;
}

void set_special_id_from_tokens(GgufFile & f, const std::string & token_str, const char * kv_key) {
    if (f.has(kv_key)) return;
    const auto it = f.kv.find("tokenizer.ggml.tokens");
    if (it == f.kv.end()) return;
    const auto & toks = it->second.strs;
    for (size_t i = 0; i < toks.size(); ++i) {
        if (toks[i] == token_str) {
            f.kv[kv_key].num = double(i);
            return;
        }
    }
}

}  // namespace

void hf_map_muse_glimmer(const HfFolder & h, GgufFile & f) {
    const std::string A = "muse-glimmer.";
    auto key = [&](const std::string & k, double v) { f.kv[A + k].num = v; };

    const uint32_t n_layer = hf_whole(req_cfg_num(h, "num_hidden_layers"), "num_hidden_layers");
    const uint64_t vocab = hf_whole(req_cfg_num(h, "vocab_size"), "vocab_size");
    const uint64_t n_embd = hf_whole(req_cfg_num(h, "hidden_size"), "hidden_size");
    const uint64_t n_ff = hf_whole(req_cfg_num(h, "intermediate_size"), "intermediate_size");
    const uint64_t n_head = hf_whole(req_cfg_num(h, "num_attention_heads"), "num_attention_heads", 1);
    const uint64_t n_head_kv = hf_whole(req_cfg_num(h, "num_key_value_heads"), "num_key_value_heads");
    const uint64_t head_dim = hf_whole(opt_cfg_num(h, "head_dim", double(n_embd / n_head)), "head_dim");
    const uint64_t n_ctx = hf_whole(opt_cfg_num(h, "max_position_embeddings", 1048576.0), "max_position_embeddings");
    const double rms_eps = req_cfg_num(h, "rms_norm_eps");
    const double post_eps = opt_cfg_num(h, "post_norm_eps", 1e-8);
    const Json * window = find_cfg(h, "sliding_window");  // -1 or null: no window
    const double swa = window && window->kind == Json::Null ? -1 : opt_cfg_num(h, "sliding_window", 2048.0);
    const uint64_t n_swa = swa == -1 ? 0 : hf_whole(swa, "sliding_window");
    const double qk_scale = opt_cfg_num(h, "qk_scale_factor", 3.87);
    const double out_mult = opt_cfg_num(h, "output_multiplier", opt_cfg_num(h, "logit_scale", 1.0));
    const double softcap = opt_cfg_num(h, "final_logit_softcapping", 0.0);

    std::vector<double> swa_pat(n_layer, 0.0);
    if (const Json * lt = find_cfg(h, "layer_types"); lt && lt->kind == Json::Array) {
        if (lt->arr.size() != n_layer) {
            throw std::runtime_error("hf: muse-glimmer layer_types length mismatch");
        }
        for (uint32_t i = 0; i < n_layer; ++i) {
            if (lt->arr[i].kind != Json::String) {
                throw std::runtime_error("hf: muse-glimmer layer_types entry must be string");
            }
            const std::string & s = lt->arr[i].str;
            if (s == "sliding_attention" || s == "sliding_window") {
                swa_pat[i] = 1.0;
            } else if (s == "full_attention") {
                swa_pat[i] = 0.0;
            } else {
                throw std::runtime_error("hf: muse-glimmer unknown layer_types value '" + s + "'");
            }
        }
    } else {
        for (uint32_t i = 0; i < n_layer; ++i) {
            swa_pat[i] = ((i % 4u) < 3u) ? 1.0 : 0.0;
        }
    }

    double rope_theta_global = 0.0;
    double rope_theta_swa = 500000.0;
    bool have_swa_theta = false;
    bool have_global_theta = false;
    if (const Json * lrt = find_cfg(h, "layer_rope_theta")) {
        if (lrt->kind == Json::Object) {
            have_swa_theta = extract_theta_entry(lrt->get("sliding_attention"), rope_theta_swa);
            have_global_theta = extract_theta_entry(lrt->get("full_attention"), rope_theta_global);
        } else if (lrt->kind == Json::Array) {
            if (lrt->arr.size() != n_layer) {
                throw std::runtime_error("hf: muse-glimmer layer_rope_theta length mismatch");
            }
            for (uint32_t i = 0; i < n_layer; ++i) {
                double val = 0.0;
                if (!extract_theta_entry(&lrt->arr[i], val)) continue;
                if (swa_pat[i] != 0.0 && !have_swa_theta) {
                    rope_theta_swa = val;
                    have_swa_theta = true;
                } else if (swa_pat[i] == 0.0 && !have_global_theta) {
                    rope_theta_global = val;
                    have_global_theta = true;
                }
            }
        } else if (lrt->kind == Json::Number && std::isfinite(lrt->num)) {
            rope_theta_swa = lrt->num;
            rope_theta_global = lrt->num;
            have_swa_theta = true;
            have_global_theta = true;
        }
    }
    if (!have_swa_theta) {
        if (const Json * rp = find_cfg(h, "rope_parameters"); rp && rp->kind == Json::Object) {
            have_swa_theta = extract_theta_entry(rp->get("sliding_attention"), rope_theta_swa);
            if (!have_swa_theta) {
                have_swa_theta = extract_theta_entry(rp, rope_theta_swa);
            }
            if (!have_global_theta) {
                have_global_theta = extract_theta_entry(rp->get("full_attention"), rope_theta_global);
            }
        }
    }
    if (!have_swa_theta) {
        rope_theta_swa = opt_cfg_num(h, "rope_theta", 500000.0);
    }
    if (!have_global_theta) {
        rope_theta_global = 0.0;
    }

    f.kv["general.name"].str = "Muse-Glimmer-1.5";
    key("block_count", double(n_layer));
    key("vocab_size", double(vocab));
    key("context_length", double(n_ctx));
    key("embedding_length", double(n_embd));
    key("feed_forward_length", double(n_ff));
    key("attention.head_count", double(n_head));
    key("attention.head_count_kv", double(n_head_kv));
    key("attention.key_length", double(head_dim));
    key("attention.value_length", double(head_dim));
    key("attention.layer_norm_rms_epsilon", rms_eps);
    key("post_norm_eps", post_eps);
    key("attention.sliding_window", double(n_swa));
    f.kv[A + "attention.sliding_window_pattern"].arr = std::move(swa_pat);
    key("rope.dimension_count", double(head_dim));
    key("rope.freq_base", rope_theta_global);
    key("rope.freq_base_swa", rope_theta_swa);
    key("rope.interleaved", 0.0);
    key("logit_scale", out_mult);
    key("final_logit_softcapping", softcap);

    if (std::filesystem::exists(h.dir() / "tokenizer.json")) {
        h.tokenizer(f, "llama4", vocab);
        // Muse generation_config.json specifies EOG = [eos_token_id (200001), <|eot|> (200008)];
        // <|eom|> (200007) separates internal messages (e.g. to=self...<|eom|><|start|>assistant to=user) and must NOT stop generation.
        f.kv.erase("tokenizer.ggml.eom_token_id");
        set_special_id_from_tokens(f, "<|eot|>", "tokenizer.ggml.eot_token_id");
        if (!f.has("tokenizer.ggml.add_bos_token")) {
            f.kv["tokenizer.ggml.add_bos_token"].num = 0.0;
        }
    }

    const std::string P = (h.has("model.language_model.embed_tokens.weight") ||
                           h.has("model.language_model.embed_tokens.weight_packed") ||
                           h.has("model.language_model.embed_tokens.trellis") ||
                           h.has_fitq2_int8row("model.language_model.embed_tokens"))
        ? "model.language_model."
        : "model.";
    // Pre-quantized MLX affine/MXFP4 checkpoints store U32 packed weights + .scales/.biases;
    // Metal muse15-mlx reads safetensors directly, while Tokenizer/tqserve only need f.kv + tokenizer above.
    const std::string lm_w = h.has("lm_head.weight") ? "lm_head.weight" : (P + "embed_tokens.weight");
    const std::string q0_w = P + "layers.0.self_attn.q_proj.weight";
    if ((h.has(lm_w) && h.at(lm_w).dtype == "U32") || (h.has(q0_w) && h.at(q0_w).dtype == "U32")) {
        return;
    }
    auto & T = f.tensors;
    // FITQ 2.0: the token table int8row (.weight.q + .weight.scales), read by row.
    T["token_embd.weight"] = h.has_fitq2_int8row(P + "embed_tokens")
        ? h.fitq2_int8row(P + "embed_tokens")
        : h.has(P + "embed_tokens.trellis")
        ? h.rotated_table(P + "embed_tokens", n_embd)
        : (h.has(P + "embed_tokens.weight_packed") || h.has(P + "embed_tokens.weight_scale_2"))
            ? h.matrix(P + "embed_tokens")
            : h.plain(P + "embed_tokens.weight");
    // Final norm is unfolded MuseGlimmerRMSNorm (w, NOT 1 + w).
    T["output_norm.weight"] = h.norm(P + "norm.weight", false);
    std::string head = P + "embed_tokens";  // tied, unless the folder stores a head
    for (const std::string & m : {std::string("lm_head"), P + "lm_head"})
        if (h.has(m + ".weight") || h.has(m + ".weight_packed") || h.has(m + ".trellis") || h.has_fitq2_plain8(m) ||
            h.has_fitq2_packed(m)) {
            head = m;
            break;
        }
    if (head == P + "embed_tokens" && h.has(head + ".trellis")) {
        const auto & emb = T.at("token_embd.weight");
        if (!emb.gather || emb.ne.size() != 2 || !emb.ne[0] || !emb.ne[1] ||
            emb.ne[1] > std::numeric_limits<uint64_t>::max() / emb.ne[0] / 2u) {
            throw std::runtime_error("hf: muse-glimmer tied rotated embedding has invalid shape");
        }
        const uint64_t cols = emb.ne[0], rows = emb.ne[1];
        GgufTensor out;
        out.type = GGML_BF16;
        out.ne = {cols, rows};
        out.bytes = rows * cols * 2u;
        out.file = emb.file;
        out.make = [gather = emb.gather, rows, cols] {
            constexpr uint64_t kChunk = 256u;
            const uint64_t cap = std::min(kChunk, rows);
            std::vector<char> bytes(size_t(rows * cols * 2u));
            std::vector<uint64_t> ids;
            ids.reserve(size_t(cap));
            std::vector<float> buf(size_t(cap * cols));
            for (uint64_t r0 = 0; r0 < rows; r0 += kChunk) {
                const uint64_t nr = std::min(kChunk, rows - r0);
                ids.resize(size_t(nr));
                for (uint64_t i = 0; i < nr; ++i) ids[size_t(i)] = r0 + i;
                gather(ids, buf.data());
                const size_t n = size_t(nr * cols);
                char * dst = bytes.data() + size_t(r0 * cols * 2u);
                for (size_t i = 0; i < n; ++i) {
                    const uint16_t b = hf_to_bf16(buf[i]);
                    std::memcpy(dst + i * 2u, &b, 2);
                }
            }
            return bytes;
        };
        T["output.weight"] = std::move(out);
    } else {
        T["output.weight"] = h.matrix(head);
    }
    // An EXL3 head stores the vocabulary rounded up to its 128-row tile; the extra rows are not tokens.
    if (auto & o = T["output.weight"]; o.type == GGML_X3 && o.ne[1] > vocab && o.ne[1] == (uint64_t(vocab) + 127u) / 128u * 128u)
        o.ne[1] = vocab;

    const GgufTensor q_norm_synth = make_const_f32(head_dim, float(qk_scale));
    const GgufTensor k_norm_synth = make_const_f32(head_dim, 1.0f);

    for (uint32_t l = 0; l < n_layer; ++l) {
        const std::string s = P + "layers." + std::to_string(l) + ".";
        const std::string d = "blk." + std::to_string(l) + ".";

        // Per-layer norms are CenteredRMSNorm: fold +1.0 once in F32.
        T[d + "attn_norm.weight"] = h.norm(s + "input_layernorm.weight", true);
        T[d + "attn_post_norm.weight"] = h.norm(s + "post_attention_layernorm.weight", true);
        T[d + "ffn_norm.weight"] = h.norm(s + "pre_feedforward_layernorm.weight", true);
        T[d + "ffn_post_norm.weight"] = h.norm(s + "post_feedforward_layernorm.weight", true);

        T[d + "attn_q.weight"] = h.matrix(s + "self_attn.q_proj");
        T[d + "attn_k.weight"] = h.matrix(s + "self_attn.k_proj");
        T[d + "attn_v.weight"] = h.matrix(s + "self_attn.v_proj");
        T[d + "attn_gate.weight"] = h.matrix(s + "self_attn.gate_proj");
        T[d + "attn_output.weight"] = h.matrix(s + "self_attn.o_proj");

        // Single-absorption invariant: qk_scale_factor absorbed once into attn_q_norm.weight.
        T[d + "attn_q_norm.weight"] = h.has(s + "self_attn.q_norm.weight")
            ? h.norm(s + "self_attn.q_norm.weight", false)
            : q_norm_synth;
        T[d + "attn_k_norm.weight"] = h.has(s + "self_attn.k_norm.weight")
            ? h.norm(s + "self_attn.k_norm.weight", false)
            : k_norm_synth;

        T[d + "ffn_gate.weight"] = h.matrix(s + "mlp.gate_proj");
        T[d + "ffn_up.weight"] = h.matrix(s + "mlp.up_proj");
        T[d + "ffn_down.weight"] = h.matrix(s + "mlp.down_proj");
        auto read_isc = [&](const std::string & nm) -> double {
            if (!h.has(nm)) return 0.0;
            const auto & st = h.at(nm);
            if (st.dtype != "F32" || st.bytes != 4u) return 0.0;
            const auto raw = safetensors_read(st);
            if (raw.size() != 4u) return 0.0;
            float v = 0.0f;
            std::memcpy(&v, raw.data(), 4);
            return (std::isfinite(v) && v > 0.0f) ? double(v) : 0.0;
        };
        if (h.has(s + "mlp.gate_proj.input_scale") && h.has(s + "mlp.up_proj.input_scale")) {
            key("blk." + std::to_string(l) + ".ffn_gu_w4a4", 1.0);
            const double isc = std::max(read_isc(s + "mlp.gate_proj.input_scale"),
                                        read_isc(s + "mlp.up_proj.input_scale"));
            if (isc > 0.0) key("blk." + std::to_string(l) + ".ffn_gu_isc", isc);
        }
        if (h.has(s + "mlp.down_proj.input_scale")) {
            key("blk." + std::to_string(l) + ".ffn_down_w4a4", 1.0);
            const double isc = read_isc(s + "mlp.down_proj.input_scale");
            if (isc > 0.0) key("blk." + std::to_string(l) + ".ffn_down_isc", isc);
        }
        if (h.has(s + "self_attn.q_proj.input_scale") && h.has(s + "self_attn.k_proj.input_scale") &&
            h.has(s + "self_attn.v_proj.input_scale") && h.has(s + "self_attn.gate_proj.input_scale")) {
            key("blk." + std::to_string(l) + ".attn_qkvg_w4a4", 1.0);
            const double isc = std::max({read_isc(s + "self_attn.q_proj.input_scale"),
                                         read_isc(s + "self_attn.k_proj.input_scale"),
                                         read_isc(s + "self_attn.v_proj.input_scale"),
                                         read_isc(s + "self_attn.gate_proj.input_scale")});
            if (isc > 0.0) key("blk." + std::to_string(l) + ".attn_qkvg_isc", isc);
        }
        if (h.has(s + "self_attn.o_proj.input_scale")) {
            key("blk." + std::to_string(l) + ".attn_o_w4a4", 1.0);
            const double isc = read_isc(s + "self_attn.o_proj.input_scale");
            if (isc > 0.0) key("blk." + std::to_string(l) + ".attn_o_isc", isc);
        }
    }

    const std::filesystem::path overlay = h.dir() / "tqt_dense.gguf";
    if (std::filesystem::exists(overlay)) {
        const GgufFile o = gguf_open(overlay.string());
        for (const auto & [name, t] : o.tensors) {
            auto it = T.find(name);
            if (it == T.end()) {
                throw std::runtime_error("hf: muse-glimmer tqt_dense.gguf tensor " + name + " is not a tensor of the model");
            }
            if (t.type != GGML_TQT && t.type != GGML_TQT3 && t.type != GGML_Q8_0) {
                throw std::runtime_error("hf: muse-glimmer tqt_dense.gguf tensor " + name + " has unexpected type " + std::to_string(t.type));
            }
            if (t.ne != it->second.ne) {
                throw std::runtime_error("hf: muse-glimmer tqt_dense.gguf tensor " + name + " shape mismatch");
            }
            GgufTensor g = t;
            g.file = overlay.string();
            it->second = std::move(g);
        }
        for (const char * k : {"tqllm.tqt.code", "tqllm.tqt3.code"}) {
            if (o.kv.count(k)) f.kv[k] = o.kv.at(k);
        }
    }
}

}  // namespace tqllm
