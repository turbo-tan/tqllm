#include "nemotron_h_arch.hpp"
#include "mongrelkv.hpp"
#include "nemotron_h_engine.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace tqllm {

namespace {

std::string blk_name(uint32_t layer, const char * suffix) {
    return "blk." + std::to_string(layer) + "." + suffix;
}

std::string format_shape(const std::vector<uint64_t> & ne) {
    std::string s = "[";
    for (size_t i = 0; i < ne.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(ne[i]);
    }
    s += "]";
    return s;
}

uint32_t check_u32(double v, const std::string & key) {
    if (!std::isfinite(v) || v < 0.0 || v > double(std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error("nemotron_h: invalid uint32 value for " + key);
    }
    return static_cast<uint32_t>(v);
}

uint32_t req_u32(const GgufFile & gguf, const std::string & key) {
    return check_u32(gguf.num(key), key);
}

uint32_t opt_u32(const GgufFile & gguf, const std::string & key, uint32_t fallback) {
    return gguf.has(key) ? req_u32(gguf, key) : fallback;
}

bool opt_bool(const GgufFile & gguf, const std::string & key, bool fallback) {
    if (!gguf.has(key)) {
        return fallback;
    }
    return gguf.num(key) != 0.0;
}

std::vector<uint32_t> parse_layer_u32(
    const GgufFile & gguf,
    const std::string & key,
    uint32_t n_layer_all,
    bool required,
    uint32_t fallback
) {
    auto it = gguf.kv.find(key);
    if (it == gguf.kv.end()) {
        if (required) {
            throw std::runtime_error("nemotron_h: missing required key " + key);
        }
        return std::vector<uint32_t>(n_layer_all, fallback);
    }
    if (!it->second.arr.empty()) {
        if (it->second.arr.size() != n_layer_all) {
            throw std::runtime_error(
                "nemotron_h: key " + key + " array length " +
                std::to_string(it->second.arr.size()) + " != block_count " +
                std::to_string(n_layer_all));
        }
        std::vector<uint32_t> out(n_layer_all, 0);
        for (uint32_t i = 0; i < n_layer_all; ++i) {
            out[i] = check_u32(it->second.arr[i], key + "[" + std::to_string(i) + "]");
        }
        return out;
    }
    const uint32_t scalar = check_u32(it->second.num, key);
    return std::vector<uint32_t>(n_layer_all, scalar);
}

uint32_t resolve_vocab_size(const GgufFile & gguf, const std::string & prefix) {
    const std::string key = prefix + "vocab_size";
    if (gguf.has(key)) {
        const uint32_t v = req_u32(gguf, key);
        if (v == 0) {
            throw std::runtime_error("nemotron_h: vocab_size must be > 0");
        }
        return v;
    }
    auto tok_it = gguf.kv.find("tokenizer.ggml.tokens");
    if (tok_it != gguf.kv.end() && !tok_it->second.strs.empty()) {
        return static_cast<uint32_t>(tok_it->second.strs.size());
    }
    auto emb_it = gguf.tensors.find("token_embd.weight");
    if (emb_it != gguf.tensors.end() && emb_it->second.ne.size() >= 2 && emb_it->second.ne[1] > 0) {
        return static_cast<uint32_t>(emb_it->second.ne[1]);
    }
    return 131072;
}

bool shape_matches(const GgufTensor & t, const NemotronHTensorSpec & spec) {
    if (t.ne == spec.ne) {
        return true;
    }
    if (!spec.alt_ne.empty() && t.ne == spec.alt_ne) {
        return true;
    }
    return false;
}

uint64_t params_to_bytes(uint64_t params, double bits_per_weight) {
    if (params == 0 || bits_per_weight <= 0.0) {
        return 0;
    }
    return static_cast<uint64_t>(std::ceil(double(params) * bits_per_weight / 8.0));
}

bool is_routed_expert_tensor(const std::string & name) {
    return name.find(".ffn_up_exps.") != std::string::npos ||
           name.find(".ffn_down_exps.") != std::string::npos ||
           name.find(".ffn_gate_exps.") != std::string::npos;
}

void compute_state_budget(
    const NemotronHHparams & hp,
    uint32_t context_len,
    uint32_t slots,
    uint32_t kv_elem_bytes,
    uint32_t conv_elem_bytes,
    uint32_t ssm_elem_bytes,
    bool include_mtp_kv,
    NemotronHMemoryBudget & out
) {
    const uint64_t conv_hist = hp.ssm_d_conv > 1 ? uint64_t(hp.ssm_d_conv - 1) : 0;
    const uint64_t conv_per_layer = conv_hist * uint64_t(hp.ssm_conv_channels()) * uint64_t(conv_elem_bytes);
    const uint64_t ssm_per_layer = uint64_t(hp.ssm_d_inner) * uint64_t(hp.ssm_d_state) * uint64_t(ssm_elem_bytes);

    out.conv_state_bytes_per_slot = uint64_t(hp.n_mamba_layers) * conv_per_layer;
    out.ssm_state_bytes_per_slot = uint64_t(hp.n_mamba_layers) * ssm_per_layer;
    out.mamba_state_bytes_per_slot = out.conv_state_bytes_per_slot + out.ssm_state_bytes_per_slot;

    uint64_t kv_per_slot = 0;
    const uint32_t limit = include_mtp_kv ? hp.n_layer_all : hp.n_layer_trunk;
    for (uint32_t i = 0; i < limit; ++i) {
        const auto lt = hp.layer_types[i];
        if (lt == NemotronHLayerType::Attention || lt == NemotronHLayerType::MtpFolded) {
            const uint64_t k_elems = uint64_t(hp.n_head_kv[i]) * uint64_t(hp.n_embd_head_k);
            const uint64_t v_elems = uint64_t(hp.n_head_kv[i]) * uint64_t(hp.n_embd_head_v);
            kv_per_slot += uint64_t(context_len) * (k_elems + v_elems) * uint64_t(kv_elem_bytes);
        }
    }
    out.attn_kv_bytes_per_slot = kv_per_slot;
    out.total_state_bytes = uint64_t(slots) * (out.mamba_state_bytes_per_slot + out.attn_kv_bytes_per_slot);
}

}  // namespace

bool nemotron_h_is_arch(const std::string & arch) {
    return arch == "nemotron_h" || arch == "nemotron_h_moe";
}

bool is_nemotron_h_gguf(const std::string & path) {
    return nemotron_h_is_arch(gguf_architecture(path));
}

NemotronHLayerType NemotronHHparams::layer_type(uint32_t layer) const {
    if (layer >= n_layer_all || layer >= layer_types.size()) {
        throw std::out_of_range("nemotron_h: layer index out of range");
    }
    return layer_types[layer];
}

char nemotron_h_layer_char(NemotronHLayerType t) {
    switch (t) {
        case NemotronHLayerType::Mamba2: return 'M';
        case NemotronHLayerType::MoE: return 'E';
        case NemotronHLayerType::Attention: return 'A';
        case NemotronHLayerType::DenseMlp: return '-';
        case NemotronHLayerType::MtpFolded: return 'P';
        default: return '?';
    }
}

std::string NemotronHHparams::pattern_string() const {
    std::string out;
    out.reserve(layer_types.size());
    for (NemotronHLayerType t : layer_types) {
        out.push_back(nemotron_h_layer_char(t));
    }
    return out;
}

NemotronHVariant nemotron_h_detect_variant(const NemotronHHparams & hp) {
    if (hp.is_moe()) {
        if (hp.n_layer_trunk == 52 && hp.n_expert == 128 && hp.moe_latent_size == 0) {
            return NemotronHVariant::Nano30B_A3B;
        }
        if (hp.n_layer_trunk == 88 && hp.n_expert == 512 && hp.moe_latent_size > 0) {
            return NemotronHVariant::Super120B_A12B;
        }
        return NemotronHVariant::MoEGeneric;
    }
    if (hp.n_layer_trunk == 52) {
        return NemotronHVariant::Dense8B;
    }
    if (hp.n_layer_trunk == 56) {
        return NemotronHVariant::Dense9B;
    }
    if (hp.n_layer_trunk == 98) {
        return NemotronHVariant::Dense47B;
    }
    if (hp.n_layer_trunk == 118) {
        return NemotronHVariant::Dense56B;
    }
    return hp.n_layer_trunk > 0 ? NemotronHVariant::DenseGeneric : NemotronHVariant::Unknown;
}

const char * nemotron_h_variant_name(NemotronHVariant v) {
    switch (v) {
        case NemotronHVariant::Nano30B_A3B: return "nemotron-3-nano-30b-a3b";
        case NemotronHVariant::Super120B_A12B: return "nemotron-3.5-super-120b-a12b";
        case NemotronHVariant::Dense8B: return "nemotron-h-8b";
        case NemotronHVariant::Dense9B: return "nemotron-h-9b";
        case NemotronHVariant::Dense47B: return "nemotron-h-47b";
        case NemotronHVariant::Dense56B: return "nemotron-h-56b";
        case NemotronHVariant::MoEGeneric: return "nemotron-h-moe";
        case NemotronHVariant::DenseGeneric: return "nemotron-h-dense";
        case NemotronHVariant::Unknown:
        default: return "nemotron-h-unknown";
    }
}

NemotronHHparams nemotron_h_parse_hparams(const GgufFile & gguf) {
    const std::string arch = gguf.str("general.architecture");
    if (!nemotron_h_is_arch(arch)) {
        throw std::runtime_error("nemotron_h: unexpected architecture '" + arch + "'");
    }
    const std::string p = arch + ".";

    NemotronHHparams hp;
    hp.arch = arch;
    hp.n_layer_all = req_u32(gguf, p + "block_count");
    if (hp.n_layer_all == 0) {
        throw std::runtime_error("nemotron_h: block_count must be > 0");
    }
    hp.n_layer_nextn = opt_u32(gguf, p + "nextn_predict_layers", 0);
    if (hp.n_layer_nextn >= hp.n_layer_all) {
        throw std::runtime_error("nemotron_h: nextn_predict_layers must be < block_count");
    }
    hp.n_layer_trunk = hp.n_layer_all - hp.n_layer_nextn;

    hp.vocab_size = resolve_vocab_size(gguf, p);
    hp.context_length = opt_u32(gguf, p + "context_length", 1048576);
    hp.n_embd = req_u32(gguf, p + "embedding_length");
    if (hp.n_embd == 0) {
        throw std::runtime_error("nemotron_h: embedding_length must be > 0");
    }

    hp.f_norm_rms_eps = static_cast<float>(gguf.num(p + "attention.layer_norm_rms_epsilon", 1e-5));
    hp.f_norm_eps = static_cast<float>(gguf.num(p + "attention.layer_norm_epsilon", hp.f_norm_rms_eps));
    hp.f_attention_scale = static_cast<float>(gguf.num(p + "attention.scale", 0.0));

    // Per-layer head counts and FFN widths drive exact layer type classification.
    std::vector<uint32_t> raw_head = parse_layer_u32(gguf, p + "attention.head_count", hp.n_layer_all, true, 0);
    std::vector<uint32_t> raw_head_kv = parse_layer_u32(gguf, p + "attention.head_count_kv", hp.n_layer_all, true, 0);
    hp.n_ff = parse_layer_u32(gguf, p + "feed_forward_length", hp.n_layer_all, true, 0);

    // MoE parameters
    const bool expect_moe = (arch == "nemotron_h_moe");
    hp.n_expert = opt_u32(gguf, p + "expert_count", 0);
    if (expect_moe && hp.n_expert == 0) {
        throw std::runtime_error("nemotron_h: nemotron_h_moe requires expert_count > 0");
    }
    if (hp.n_expert > 0) {
        hp.n_expert_used = req_u32(gguf, p + "expert_used_count");
        if (hp.n_expert_used == 0 || hp.n_expert_used > hp.n_expert) {
            throw std::runtime_error("nemotron_h: expert_used_count must be in [1, expert_count]");
        }
        hp.n_ff_exp = opt_u32(gguf, p + "expert_feed_forward_length", 0);
        hp.n_ff_shexp = opt_u32(gguf, p + "expert_shared_feed_forward_length", 0);
        hp.n_expert_shared = opt_u32(gguf, p + "expert_shared_count", hp.n_ff_shexp > 0 ? 1u : 0u);
        hp.moe_latent_size = opt_u32(gguf, p + "moe_latent_size", 0);
        hp.expert_group_count = opt_u32(gguf, p + "expert_group_count", 1);
        hp.expert_weights_norm = opt_bool(gguf, p + "expert_weights_norm", true);
        hp.expert_weights_scale = static_cast<float>(gguf.num(p + "expert_weights_scale", 1.0));
    }

    // Mamba-2 SSM parameters (optional only if a model has zero Mamba layers)
    hp.ssm_d_conv = opt_u32(gguf, p + "ssm.conv_kernel", 0);
    hp.ssm_d_inner = opt_u32(gguf, p + "ssm.inner_size", 0);
    hp.ssm_d_state = opt_u32(gguf, p + "ssm.state_size", 0);
    hp.ssm_n_head = opt_u32(gguf, p + "ssm.time_step_rank", 0);
    hp.ssm_n_group = opt_u32(gguf, p + "ssm.group_count", 0);

    hp.n_head.assign(hp.n_layer_all, 0);
    hp.n_head_kv.assign(hp.n_layer_all, 0);
    hp.layer_types.resize(hp.n_layer_all);

    for (uint32_t i = 0; i < hp.n_layer_trunk; ++i) {
        const bool has_attn = (raw_head_kv[i] > 0) && (raw_head[i] > 0);
        const bool has_ff = (hp.n_ff[i] > 0);
        if (has_attn && has_ff) {
            throw std::runtime_error(
                "nemotron_h: trunk layer " + std::to_string(i) +
                " cannot have both attention (head_count_kv > 0) and FFN (feed_forward_length > 0)");
        }
        if (!has_attn && !has_ff) {
            hp.layer_types[i] = NemotronHLayerType::Mamba2;
            ++hp.n_mamba_layers;
        } else if (has_attn) {
            if (raw_head[i] % raw_head_kv[i] != 0) {
                throw std::runtime_error(
                    "nemotron_h: attention layer " + std::to_string(i) +
                    " head_count (" + std::to_string(raw_head[i]) +
                    ") must be divisible by head_count_kv (" + std::to_string(raw_head_kv[i]) + ")");
            }
            hp.n_head[i] = raw_head[i];
            hp.n_head_kv[i] = raw_head_kv[i];
            hp.layer_types[i] = NemotronHLayerType::Attention;
            ++hp.n_attn_layers;
        } else {
            if (hp.n_expert > 0) {
                hp.layer_types[i] = NemotronHLayerType::MoE;
                ++hp.n_moe_layers;
                if (hp.n_ff_exp == 0) {
                    hp.n_ff_exp = hp.n_ff[i];
                }
            } else {
                hp.layer_types[i] = NemotronHLayerType::DenseMlp;
                ++hp.n_mlp_layers;
            }
        }
    }

    for (uint32_t i = hp.n_layer_trunk; i < hp.n_layer_all; ++i) {
        if (raw_head[i] == 0 || raw_head_kv[i] == 0 || raw_head[i] % raw_head_kv[i] != 0) {
            throw std::runtime_error(
                "nemotron_h: MTP block " + std::to_string(i) +
                " requires valid attention head_count and head_count_kv");
        }
        if (hp.n_expert == 0) {
            throw std::runtime_error("nemotron_h: MTP folded blocks require a MoE model (expert_count > 0)");
        }
        hp.n_head[i] = raw_head[i];
        hp.n_head_kv[i] = raw_head_kv[i];
        hp.layer_types[i] = NemotronHLayerType::MtpFolded;
    }

    if (hp.n_mamba_layers > 0) {
        if (hp.ssm_d_conv == 0 || hp.ssm_d_inner == 0 || hp.ssm_d_state == 0 ||
            hp.ssm_n_head == 0 || hp.ssm_n_group == 0) {
            throw std::runtime_error(
                "nemotron_h: Mamba-2 layers present but ssm.{conv_kernel,inner_size,state_size,time_step_rank,group_count} incomplete");
        }
        if (hp.ssm_d_inner % hp.ssm_n_head != 0) {
            throw std::runtime_error("nemotron_h: ssm.inner_size must be divisible by ssm.time_step_rank (mamba_num_heads)");
        }
        if (hp.ssm_d_inner % hp.ssm_n_group != 0 || hp.ssm_n_head % hp.ssm_n_group != 0) {
            throw std::runtime_error("nemotron_h: ssm.inner_size and ssm.time_step_rank must be divisible by ssm.group_count");
        }
        hp.ssm_head_dim = hp.ssm_d_inner / hp.ssm_n_head;
    }

    if (hp.n_attn_layers > 0 || hp.n_layer_nextn > 0) {
        if (gguf.has(p + "attention.key_length")) {
            hp.n_embd_head_k = req_u32(gguf, p + "attention.key_length");
        } else {
            uint32_t ref_heads = 0;
            for (uint32_t h : hp.n_head) {
                if (h > 0) {
                    ref_heads = h;
                    break;
                }
            }
            if (ref_heads == 0 || hp.n_embd % ref_heads != 0) {
                throw std::runtime_error("nemotron_h: missing attention.key_length and embedding_length not divisible by head_count");
            }
            hp.n_embd_head_k = hp.n_embd / ref_heads;
        }
        hp.n_embd_head_v = opt_u32(gguf, p + "attention.value_length", hp.n_embd_head_k);
        if (hp.n_embd_head_k == 0 || hp.n_embd_head_k != hp.n_embd_head_v) {
            throw std::runtime_error("nemotron_h: requires attention.key_length == attention.value_length > 0");
        }
    }

    if (hp.n_moe_layers > 0 && hp.n_ff_exp == 0) {
        throw std::runtime_error("nemotron_h: MoE layers present but expert_feed_forward_length == 0");
    }

    hp.variant = nemotron_h_detect_variant(hp);
    return hp;
}

std::vector<NemotronHTensorSpec> nemotron_h_tensor_inventory(const NemotronHHparams & hp, bool include_mtp) {
    std::vector<NemotronHTensorSpec> specs;
    const uint64_t embd = hp.n_embd;
    const uint64_t vocab = hp.vocab_size;

    specs.push_back({"token_embd.weight", {embd, vocab}, {}, true});
    specs.push_back({"output_norm.weight", {embd}, {}, true});
    specs.push_back({"output.weight", {embd, vocab}, {}, false});

    const uint64_t d_conv = hp.ssm_d_conv;
    const uint64_t d_inner = hp.ssm_d_inner;
    const uint64_t d_state = hp.ssm_d_state;
    const uint64_t n_ssm_head = hp.ssm_n_head;
    const uint64_t n_group = hp.ssm_n_group;
    const uint64_t d_conv_ch = hp.ssm_conv_channels();
    const uint64_t d_in_proj = hp.ssm_in_proj_dim();
    const uint64_t moe_in = hp.moe_input_dim();

    for (uint32_t i = 0; i < hp.n_layer_trunk; ++i) {
        specs.push_back({blk_name(i, "attn_norm.weight"), {embd}, {}, true});

        switch (hp.layer_types[i]) {
            case NemotronHLayerType::Mamba2:
                specs.push_back({blk_name(i, "ssm_in.weight"), {embd, d_in_proj}, {}, true});
                specs.push_back({blk_name(i, "ssm_conv1d.weight"), {d_conv, d_conv_ch}, {}, true});
                specs.push_back({blk_name(i, "ssm_conv1d.bias"), {d_conv_ch}, {}, false});
                specs.push_back({blk_name(i, "ssm_dt.bias"), {n_ssm_head}, {}, true});
                specs.push_back({blk_name(i, "ssm_a"), {1, n_ssm_head}, {n_ssm_head}, true});
                specs.push_back({blk_name(i, "ssm_d"), {1, n_ssm_head}, {n_ssm_head}, true});
                specs.push_back({blk_name(i, "ssm_norm.weight"), {d_inner / n_group, n_group}, {d_inner}, true});
                specs.push_back({blk_name(i, "ssm_out.weight"), {d_inner, embd}, {}, true});
                break;

            case NemotronHLayerType::Attention: {
                const uint64_t q_dim = uint64_t(hp.n_head[i]) * uint64_t(hp.n_embd_head_k);
                const uint64_t k_dim = uint64_t(hp.n_head_kv[i]) * uint64_t(hp.n_embd_head_k);
                const uint64_t v_dim = uint64_t(hp.n_head_kv[i]) * uint64_t(hp.n_embd_head_v);
                specs.push_back({blk_name(i, "attn_q.weight"), {embd, q_dim}, {}, true});
                specs.push_back({blk_name(i, "attn_k.weight"), {embd, k_dim}, {}, true});
                specs.push_back({blk_name(i, "attn_v.weight"), {embd, v_dim}, {}, true});
                specs.push_back({blk_name(i, "attn_output.weight"), {q_dim, embd}, {}, true});
                specs.push_back({blk_name(i, "attn_output.bias"), {embd}, {}, false});
                break;
            }

            case NemotronHLayerType::MoE:
                specs.push_back({blk_name(i, "ffn_gate_inp.weight"), {embd, hp.n_expert}, {}, true});
                specs.push_back({blk_name(i, "ffn_exp_probs_b.bias"), {hp.n_expert}, {}, true});
                if (hp.has_latent_moe()) {
                    specs.push_back({blk_name(i, "ffn_latent_down.weight"), {embd, moe_in}, {}, true});
                    specs.push_back({blk_name(i, "ffn_latent_up.weight"), {moe_in, embd}, {}, true});
                }
                specs.push_back({blk_name(i, "ffn_up_exps.weight"), {moe_in, hp.n_ff_exp, hp.n_expert}, {}, true});
                specs.push_back({blk_name(i, "ffn_down_exps.weight"), {hp.n_ff_exp, moe_in, hp.n_expert}, {}, true});
                if (hp.n_ff_shexp > 0) {
                    specs.push_back({blk_name(i, "ffn_up_shexp.weight"), {embd, hp.n_ff_shexp}, {}, true});
                    specs.push_back({blk_name(i, "ffn_down_shexp.weight"), {hp.n_ff_shexp, embd}, {}, true});
                }
                break;

            case NemotronHLayerType::DenseMlp:
                specs.push_back({blk_name(i, "ffn_up.weight"), {embd, hp.n_ff[i]}, {}, true});
                specs.push_back({blk_name(i, "ffn_down.weight"), {hp.n_ff[i], embd}, {}, true});
                specs.push_back({blk_name(i, "ffn_up.bias"), {hp.n_ff[i]}, {}, false});
                specs.push_back({blk_name(i, "ffn_down.bias"), {embd}, {}, false});
                break;

            case NemotronHLayerType::MtpFolded:
                break;
        }
    }

    if (include_mtp) {
        for (uint32_t i = hp.n_layer_trunk; i < hp.n_layer_all; ++i) {
            const uint64_t q_dim = uint64_t(hp.n_head[i]) * uint64_t(hp.n_embd_head_k);
            const uint64_t k_dim = uint64_t(hp.n_head_kv[i]) * uint64_t(hp.n_embd_head_k);
            const uint64_t v_dim = uint64_t(hp.n_head_kv[i]) * uint64_t(hp.n_embd_head_v);
            specs.push_back({blk_name(i, "nextn.enorm.weight"), {embd}, {}, true});
            specs.push_back({blk_name(i, "nextn.hnorm.weight"), {embd}, {}, true});
            specs.push_back({blk_name(i, "nextn.eh_proj.weight"), {2 * embd, embd}, {}, true});
            specs.push_back({blk_name(i, "nextn.shared_head_norm.weight"), {embd}, {}, true});

            specs.push_back({blk_name(i, "attn_norm.weight"), {embd}, {}, true});
            specs.push_back({blk_name(i, "attn_q.weight"), {embd, q_dim}, {}, true});
            specs.push_back({blk_name(i, "attn_k.weight"), {embd, k_dim}, {}, true});
            specs.push_back({blk_name(i, "attn_v.weight"), {embd, v_dim}, {}, true});
            specs.push_back({blk_name(i, "attn_output.weight"), {q_dim, embd}, {}, true});
            specs.push_back({blk_name(i, "attn_output.bias"), {embd}, {}, false});

            specs.push_back({blk_name(i, "attn_post_norm.weight"), {embd}, {}, true});
            specs.push_back({blk_name(i, "ffn_gate_inp.weight"), {embd, hp.n_expert}, {}, true});
            specs.push_back({blk_name(i, "ffn_exp_probs_b.bias"), {hp.n_expert}, {}, true});
            std::vector<uint64_t> alt_up = hp.has_latent_moe() ? std::vector<uint64_t>{embd, hp.n_ff_exp, hp.n_expert} : std::vector<uint64_t>{};
            std::vector<uint64_t> alt_dn = hp.has_latent_moe() ? std::vector<uint64_t>{hp.n_ff_exp, embd, hp.n_expert} : std::vector<uint64_t>{};
            specs.push_back({blk_name(i, "ffn_up_exps.weight"), {moe_in, hp.n_ff_exp, hp.n_expert}, std::move(alt_up), true});
            specs.push_back({blk_name(i, "ffn_down_exps.weight"), {hp.n_ff_exp, moe_in, hp.n_expert}, std::move(alt_dn), true});
            if (hp.n_ff_shexp > 0) {
                specs.push_back({blk_name(i, "ffn_up_shexp.weight"), {embd, hp.n_ff_shexp}, {}, true});
                specs.push_back({blk_name(i, "ffn_down_shexp.weight"), {hp.n_ff_shexp, embd}, {}, true});
            }
        }
    }

    (void)d_state;
    return specs;
}

void nemotron_h_validate_gguf(const GgufFile & gguf, bool validate_shapes, bool include_mtp) {
    const NemotronHHparams hp = nemotron_h_parse_hparams(gguf);
    const auto specs = nemotron_h_tensor_inventory(hp, include_mtp);
    for (const auto & spec : specs) {
        auto it = gguf.tensors.find(spec.name);
        if (it == gguf.tensors.end()) {
            const auto pos = spec.name.find("ffn_exp_probs_b.bias");
            if (pos != std::string::npos) {
                std::string alt = spec.name;
                alt.replace(pos, 20, "exp_probs_b.bias");
                it = gguf.tensors.find(alt);
            }
        }
        if (it == gguf.tensors.end()) {
            if (spec.required) {
                throw std::runtime_error("nemotron_h: missing required tensor " + spec.name);
            }
            continue;
        }
        if (validate_shapes && !shape_matches(it->second, spec)) {
            std::string msg = "nemotron_h: tensor " + spec.name + " shape mismatch: got " +
                              gguf_shape_string(it->second) + ", expected " + format_shape(spec.ne);
            if (!spec.alt_ne.empty()) {
                msg += " or " + format_shape(spec.alt_ne);
            }
            throw std::runtime_error(msg);
        }
    }
}

NemotronHMemoryBudget nemotron_h_memory_budget(
    const NemotronHHparams & hp,
    uint32_t context_len,
    uint32_t slots,
    double bits_per_weight,
    uint32_t kv_elem_bytes,
    uint32_t conv_elem_bytes,
    uint32_t ssm_elem_bytes,
    bool include_mtp_kv
) {
    NemotronHMemoryBudget out;
    compute_state_budget(hp, context_len, slots, kv_elem_bytes, conv_elem_bytes, ssm_elem_bytes, include_mtp_kv, out);

    const uint64_t embd = hp.n_embd;
    const uint64_t vocab = hp.vocab_size;
    uint64_t non_expert_params = 2ull * embd * vocab + embd;  // token_embd + output + output_norm
    uint64_t routed_expert_params = 0;

    const uint64_t d_conv = hp.ssm_d_conv;
    const uint64_t d_inner = hp.ssm_d_inner;
    const uint64_t d_conv_ch = hp.ssm_conv_channels();
    const uint64_t d_in_proj = hp.ssm_in_proj_dim();
    const uint64_t moe_in = hp.moe_input_dim();

    for (uint32_t i = 0; i < hp.n_layer_trunk; ++i) {
        non_expert_params += embd;  // attn_norm
        switch (hp.layer_types[i]) {
            case NemotronHLayerType::Mamba2:
                non_expert_params += embd * d_in_proj;
                non_expert_params += d_conv * d_conv_ch + d_conv_ch;
                non_expert_params += 3ull * uint64_t(hp.ssm_n_head) + d_inner;
                non_expert_params += d_inner * embd;
                break;

            case NemotronHLayerType::Attention: {
                const uint64_t q_dim = uint64_t(hp.n_head[i]) * uint64_t(hp.n_embd_head_k);
                const uint64_t k_dim = uint64_t(hp.n_head_kv[i]) * uint64_t(hp.n_embd_head_k);
                const uint64_t v_dim = uint64_t(hp.n_head_kv[i]) * uint64_t(hp.n_embd_head_v);
                non_expert_params += embd * (q_dim + k_dim + v_dim) + q_dim * embd;
                break;
            }

            case NemotronHLayerType::MoE:
                non_expert_params += embd * uint64_t(hp.n_expert) + uint64_t(hp.n_expert);
                if (hp.has_latent_moe()) {
                    non_expert_params += 2ull * embd * moe_in;
                }
                if (hp.n_ff_shexp > 0) {
                    non_expert_params += 2ull * embd * uint64_t(hp.n_ff_shexp);
                }
                routed_expert_params += 2ull * moe_in * uint64_t(hp.n_ff_exp) * uint64_t(hp.n_expert);
                break;

            case NemotronHLayerType::DenseMlp:
                non_expert_params += 2ull * embd * uint64_t(hp.n_ff[i]);
                break;

            case NemotronHLayerType::MtpFolded:
                break;
        }
    }

    out.resident_non_expert_bytes = params_to_bytes(non_expert_params, bits_per_weight);
    out.routed_expert_bytes = params_to_bytes(routed_expert_params, bits_per_weight);
    out.total_weight_bytes = out.resident_non_expert_bytes + out.routed_expert_bytes;

    uint64_t active_routed_bytes = 0;
    if (hp.is_moe() && hp.n_expert > 0) {
        active_routed_bytes = static_cast<uint64_t>(
            std::ceil(double(out.routed_expert_bytes) * double(hp.n_expert_used) / double(hp.n_expert)));
    }
    out.active_weights_per_token_bytes = out.resident_non_expert_bytes + active_routed_bytes;
    return out;
}

NemotronHMemoryBudget nemotron_h_memory_budget_from_gguf(
    const GgufFile & gguf,
    uint32_t context_len,
    uint32_t slots,
    uint32_t kv_elem_bytes,
    uint32_t conv_elem_bytes,
    uint32_t ssm_elem_bytes,
    bool include_mtp_kv
) {
    const NemotronHHparams hp = nemotron_h_parse_hparams(gguf);
    NemotronHMemoryBudget out;
    compute_state_budget(hp, context_len, slots, kv_elem_bytes, conv_elem_bytes, ssm_elem_bytes, include_mtp_kv, out);

    for (const auto & kv : gguf.tensors) {
        const std::string & name = kv.first;
        const GgufTensor & t = kv.second;
        const uint64_t b = t.bytes > 0 ? t.bytes : gguf_tensor_bytes(t.type, t.ne, name);
        if (is_routed_expert_tensor(name)) {
            out.routed_expert_bytes += b;
        } else {
            out.resident_non_expert_bytes += b;
        }
    }
    out.total_weight_bytes = out.resident_non_expert_bytes + out.routed_expert_bytes;
    uint64_t active_routed_bytes = 0;
    if (hp.is_moe() && hp.n_expert > 0) {
        active_routed_bytes = static_cast<uint64_t>(
            std::ceil(double(out.routed_expert_bytes) * double(hp.n_expert_used) / double(hp.n_expert)));
    }
    out.active_weights_per_token_bytes = out.resident_non_expert_bytes + active_routed_bytes;
    return out;
}

NemotronHTierPlan nemotron_h_plan_tier(
    const NemotronHHparams & hp,
    const NemotronHMemoryBudget & budget,
    const std::string & tier_name,
    uint64_t vram_budget_bytes,
    uint64_t margin_bytes
) {
    NemotronHTierPlan plan;
    plan.tier_name = tier_name;
    plan.vram_budget_bytes = vram_budget_bytes;
    plan.margin_bytes = margin_bytes;
    plan.required_resident_bytes = budget.resident_non_expert_bytes + budget.total_state_bytes + margin_bytes;

    const uint64_t full_needed = plan.required_resident_bytes + budget.routed_expert_bytes;
    plan.fits_full_vram = (full_needed <= vram_budget_bytes);

    if (plan.required_resident_bytes <= vram_budget_bytes) {
        plan.expert_bank_vram_bytes = vram_budget_bytes - plan.required_resident_bytes;
        if (!hp.is_moe() || hp.n_moe_layers == 0 || hp.n_expert == 0) {
            plan.fits_with_expert_bank = plan.fits_full_vram;
            plan.resident_experts_per_moe_layer = 0;
        } else {
            const uint64_t bytes_per_expert_all_layers =
                std::max<uint64_t>(1, budget.routed_expert_bytes / uint64_t(hp.n_expert));
            const uint64_t raw_slots = plan.expert_bank_vram_bytes / bytes_per_expert_all_layers;
            plan.resident_experts_per_moe_layer = static_cast<uint32_t>(
                std::min<uint64_t>(raw_slots, uint64_t(hp.n_expert)));
            // Require at least top-k active experts per layer (or full fit) for an efficient bank.
            plan.fits_with_expert_bank = plan.fits_full_vram || (plan.resident_experts_per_moe_layer >= hp.n_expert_used);
        }
    }
    return plan;
}

std::vector<NemotronHTierPlan> nemotron_h_default_tier_plans(
    const NemotronHHparams & hp,
    const NemotronHMemoryBudget & budget
) {
    constexpr uint64_t GiB = 1024ull * 1024ull * 1024ull;
    std::vector<NemotronHTierPlan> plans;
    plans.push_back(nemotron_h_plan_tier(hp, budget, "16GB", 16 * GiB, 1536ull * 1024ull * 1024ull));
    plans.push_back(nemotron_h_plan_tier(hp, budget, "24GB", 24 * GiB, 2 * GiB));
    plans.push_back(nemotron_h_plan_tier(hp, budget, "Mac-64GB", 48 * GiB, 4 * GiB));
    plans.push_back(nemotron_h_plan_tier(hp, budget, "GB10-128GB", 118 * GiB, 6 * GiB));
    plans.push_back(nemotron_h_plan_tier(hp, budget, "Mac-128GB", 96 * GiB, 6 * GiB));
    return plans;
}

NemotronHLayerTable nemotron_h_build_layer_table(const NemotronHHparams & hp, bool include_mtp) {
    NemotronHLayerTable tbl;
    tbl.mamba_slot.assign(hp.n_layer_all, -1);
    tbl.attn_slot.assign(hp.n_layer_all, -1);
    tbl.moe_slot.assign(hp.n_layer_all, -1);

    const uint32_t limit = include_mtp ? hp.n_layer_all : hp.n_layer_trunk;
    for (uint32_t i = 0; i < limit; ++i) {
        switch (hp.layer_types[i]) {
            case NemotronHLayerType::Mamba2:
                tbl.mamba_slot[i] = static_cast<int32_t>(tbl.total_mamba_slots++);
                break;
            case NemotronHLayerType::Attention:
                tbl.attn_slot[i] = static_cast<int32_t>(tbl.total_attn_slots++);
                break;
            case NemotronHLayerType::MoE:
                tbl.moe_slot[i] = static_cast<int32_t>(tbl.total_moe_slots++);
                break;
            case NemotronHLayerType::MtpFolded:
                tbl.attn_slot[i] = static_cast<int32_t>(tbl.total_attn_slots++);
                tbl.moe_slot[i] = static_cast<int32_t>(tbl.total_moe_slots++);
                break;
            case NemotronHLayerType::DenseMlp:
                break;
        }
    }
    return tbl;
}

ChspTargetContract nemotron_h_build_chsp_contract(const NemotronHHparams & hp, uint32_t context_len) {
    ChspTargetContract contract;
    contract.supports_chsp = true;
    contract.context_length = context_len;
    contract.n_mamba = hp.n_mamba_layers;
    contract.n_attn = hp.n_attn_layers;
    contract.ssm_conv_channels = hp.ssm_conv_channels();
    contract.ssm_conv_kernel = hp.ssm_d_conv;
    contract.ssm_n_heads = hp.ssm_n_head;
    contract.ssm_head_dim = hp.ssm_head_dim;
    contract.ssm_d_state = hp.ssm_d_state;
    contract.rope_dim = 0;  // pure NoPE
    const uint32_t trunk = std::min<uint32_t>(hp.n_layer_trunk, static_cast<uint32_t>(hp.layer_types.size()));
    contract.expected_layer_pattern.reserve(trunk);
    for (uint32_t i = 0; i < trunk; ++i) {
        switch (hp.layer_types[i]) {
            case NemotronHLayerType::Mamba2:    contract.expected_layer_pattern.push_back('M'); break;
            case NemotronHLayerType::Attention: contract.expected_layer_pattern.push_back('*'); break;
            case NemotronHLayerType::DenseMlp:  contract.expected_layer_pattern.push_back('-'); break;
            case NemotronHLayerType::MoE:       contract.expected_layer_pattern.push_back('E'); break;
            case NemotronHLayerType::MtpFolded: break;  // folded MTP heads are outside the CHSP trunk
        }
        if (hp.layer_types[i] == NemotronHLayerType::Attention && contract.attn_kv_heads == 0 && i < hp.n_head_kv.size()) {
            contract.attn_kv_heads = hp.n_head_kv[i];
            contract.attn_head_dim = hp.n_embd_head_k;
        }
    }
    return contract;
}

}  // namespace tqllm
