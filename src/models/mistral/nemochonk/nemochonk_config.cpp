#include "nemochonk_config.hpp"

#include "cpu_x3.hpp"
#include "dequant.hpp"
#include "fitq_codec.hpp"
#include "fitq_v2.hpp"
#include "nemochonk_pattern.hpp"
#include "rate_group_slots.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>

namespace tqllm {
namespace {

float fn_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

std::vector<NemoChonkLayerCfg> parse_hybrid_pattern(const std::string & pattern, int n_kv_heads, int ff_dense, int ff_exp) {
    const auto parsed = parse_nemochonk_hybrid_pattern(pattern, "nemochonk");
    std::vector<NemoChonkLayerCfg> out;
    out.reserve(parsed.size());
    for (const auto & b : parsed) {
        NemoChonkLayerCfg lc;
        lc.is_gdp = b.is_gdp;
        lc.n_kv_heads = lc.is_gdp ? 0 : n_kv_heads;
        lc.megatron_mixer = b.mixer_megatron;
        lc.has_dense_ffn = b.has_dense;
        lc.has_moe = b.has_moe;
        lc.ff_dense = b.has_dense ? ff_dense : 0;
        lc.ff_exp = b.has_moe ? ff_exp : 0;
        lc.megatron_dense = b.has_dense ? b.ffn_megatron : -1;
        out.push_back(lc);
    }
    return out;
}

void check_tensor(const GgufFile & g, const std::string & name, const std::vector<uint64_t> & want_ne,
                  bool allow_squeezed = false) {
    const auto it = g.tensors.find(name);
    if (it == g.tensors.end())
        throw std::runtime_error("nemochonk: missing required tensor " + name);
    const auto & t = it->second;
    // Allow trailing singleton dimensions (GGUF exporters like ggml-org emit 4-D [cols, rows, E, 1] expert stacks).
    std::vector<uint64_t> norm_ne = t.ne;
    while (norm_ne.size() > want_ne.size() && norm_ne.back() == 1) norm_ne.pop_back();
    bool shape_ok = (norm_ne == want_ne);
    if (!shape_ok && allow_squeezed) {
        std::vector<uint64_t> sq;
        for (uint64_t d : t.ne) if (d != 1) sq.push_back(d);
        shape_ok = (sq == want_ne);
    }
    if (!shape_ok) {
        throw std::runtime_error("nemochonk: tensor " + name + " has shape " + gguf_shape_string(t) +
                                 ", expected " + std::to_string(want_ne.size()) + "-D matching config");
    }
    uint64_t blk_e = 0, blk_b = 0;
    if (gguf_block_layout(t.type, blk_e, blk_b)) {
        if (!t.ne.empty() && blk_e > 1 && (t.ne[0] % blk_e) != 0)
            throw std::runtime_error("nemochonk: tensor row width not aligned to quant block size for " + name);
        const uint64_t expect = gguf_tensor_bytes(t.type, t.ne, name);
        if (expect != t.bytes)
            throw std::runtime_error("nemochonk: tensor payload byte size mismatch for " + name);
    } else if (t.bytes == 0) {
        throw std::runtime_error("nemochonk: empty tensor payload for " + name);
    }
}

}  // namespace

int NemoChonkConfig::n_gdp_layers() const {
    int c = 0;
    for (const auto & l : layers) if (l.is_gdp) ++c;
    return c;
}
int NemoChonkConfig::n_attn_layers() const {
    int c = 0;
    for (const auto & l : layers) if (!l.is_gdp) ++c;
    return c;
}
int NemoChonkConfig::n_moe_layers() const {
    int c = 0;
    for (const auto & l : layers) if (l.has_moe) ++c;
    return c;
}
int NemoChonkConfig::n_dense_layers() const {
    int c = 0;
    for (const auto & l : layers) if (l.has_dense_ffn) ++c;
    return c;
}

bool nemochonk_is_arch(const std::string & arch) {
    return arch == "nemochonk";
}

bool is_nemochonk_gguf(const std::string & path) {
    try {
        return nemochonk_is_arch(gguf_architecture(path));
    } catch (const std::exception &) {
        return false;
    }
}

uint32_t nemochonk_eos_id(const GgufFile & g, const NemoChonkConfig & cfg) {
    if (!g.has("tokenizer.ggml.eos_token_id")) return std::min<uint32_t>(2u, uint32_t(cfg.vocab - 1));
    const double v = g.num("tokenizer.ggml.eos_token_id");
    if (!std::isfinite(v) || std::floor(v) != v || v < 0.0 || v >= double(cfg.vocab))
        throw std::runtime_error("nemochonk: invalid tokenizer.ggml.eos_token_id");
    return uint32_t(v);
}

NemoChonkConfig nemochonk_parse_config(const GgufFile & g) {
    const std::string arch = g.str("general.architecture");
    if (!nemochonk_is_arch(arch))
        throw std::runtime_error("nemochonk: unexpected general.architecture '" + arch + "'");

    NemoChonkConfig cfg;
    const bool is_maya = g.tensors.count("tok_embeddings.weight") > 0 ||
                         g.tensors.count("wide_residual_readout.read_logit") > 0;
    cfg.dialect = is_maya ? NemoChonkDialect::Maya : NemoChonkDialect::LlamaCpp;

    auto num_any = [&](const std::vector<const char *> & keys, double fallback, bool required = false) -> double {
        for (const char * k : keys) {
            if (g.has(k)) return g.num(k);
        }
        if (required) throw std::runtime_error(std::string("nemochonk: missing required metadata key ") + keys.front());
        return fallback;
    };
    auto checked_int = [](double v, const char * label, int lo_v = 0, int hi_v = std::numeric_limits<int>::max()) -> int {
        if (!std::isfinite(v) || std::floor(v) != v || v < double(lo_v) || v > double(hi_v))
            throw std::runtime_error(std::string("nemochonk: invalid integer metadata for ") + label);
        return int(v);
    };
    auto int_any = [&](const std::vector<const char *> & keys, int fallback, bool required = false,
                       int lo_v = 0, int hi_v = std::numeric_limits<int>::max()) -> int {
        return checked_int(num_any(keys, double(fallback), required), keys.front(), lo_v, hi_v);
    };
    auto f32_any = [&](const std::vector<const char *> & keys, double fallback, bool required = false) -> float {
        const double v = num_any(keys, fallback, required);
        if (!std::isfinite(v) || std::fabs(v) > double(std::numeric_limits<float>::max()))
            throw std::runtime_error(std::string("nemochonk: invalid float metadata for ") + keys.front());
        return float(v);
    };

    cfg.hidden = int_any({"nemochonk.embedding_length", "nemochonk.params.dim"}, 0, true, 1, 65536);
    cfg.n_head = int_any({"nemochonk.attention.head_count", "nemochonk.params.n_heads"}, 0, true, 1, 1024);
    cfg.head_dim = int_any({"nemochonk.attention.key_length", "nemochonk.params.head_dim"}, 256, false, 1, 512);
    cfg.rms_eps = f32_any({"nemochonk.attention.layer_norm_rms_epsilon", "nemochonk.params.norm_eps"}, 1e-5);
    cfg.idx_norm_eps = f32_any({"nemochonk.attention.layer_norm_epsilon", "nemochonk.params.dsa.norm_eps"}, 1e-6);

    cfg.idx_n_head = int_any({"nemochonk.attention.indexer.head_count", "nemochonk.params.dsa.n_heads"}, 4, false, 1, 256);
    cfg.idx_head_dim = int_any({"nemochonk.attention.indexer.key_length", "nemochonk.params.dsa.head_dim"}, 128, false, 1, 512);
    cfg.idx_top_k = int_any({"nemochonk.attention.indexer.top_k", "nemochonk.params.dsa.topk"}, 2048, false, 1, 1 << 20);

    cfg.gdp_conv_k = int_any({"nemochonk.ssm.conv_kernel", "nemochonk.params.gdp.conv_kernel_size"}, 4, false, 1, 8);
    cfg.gdp_n_head = int_any({"nemochonk.ssm.group_count", "nemochonk.params.gdp.n_qk_heads"}, 24, false, 1, 4096);
    cfg.gdp_dk = int_any({"nemochonk.ssm.state_size", "nemochonk.params.gdp.qk_head_dim"}, 128, false, 1, 16384);
    if (g.has("nemochonk.ssm.inner_size")) {
        cfg.gdp_inner = checked_int(g.num("nemochonk.ssm.inner_size"), "nemochonk.ssm.inner_size", 1);
        cfg.gdp_dv = cfg.gdp_n_head > 0 ? cfg.gdp_inner / cfg.gdp_n_head : 0;
        if (cfg.gdp_dv > 16384)
            throw std::runtime_error("nemochonk: GDP v_head_dim exceeds supported limit");
    } else {
        cfg.gdp_dv = int_any({"nemochonk.params.gdp.v_head_dim"}, 64, false, 1, 16384);
        const int64_t inner = int64_t(cfg.gdp_n_head) * int64_t(cfg.gdp_dv);
        if (inner <= 0 || inner > std::numeric_limits<int>::max())
            throw std::runtime_error("nemochonk: GDP inner_size overflow");
        cfg.gdp_inner = int(inner);
    }
    cfg.gdp_r = int_any({"nemochonk.params.gdp.num_householder"}, 3, false, 1, 16);
    if (g.has("nemochonk.ssm.decay_min")) {
        cfg.gdp_decay_min = f32_any({"nemochonk.ssm.decay_min"}, 0.0);
    } else if (const auto it = g.kv.find("nemochonk.params.gdp.decay.lower_bound");
               it != g.kv.end() && it->second.str.empty() && std::isfinite(it->second.num) &&
               std::fabs(it->second.num) <= double(std::numeric_limits<float>::max()) && it->second.num < 0.0) {
        cfg.gdp_decay_min = float(it->second.num);
    }
    cfg.gdp_v_hr_order = g.has("nemochonk.ssm.v_hr_order") && g.num("nemochonk.ssm.v_hr_order") != 0.0;
    cfg.gdp_beta_hr_order = g.has("nemochonk.ssm.beta_hr_order") && g.num("nemochonk.ssm.beta_hr_order") != 0.0;
    if (cfg.dialect == NemoChonkDialect::Maya && (cfg.gdp_v_hr_order || cfg.gdp_beta_hr_order))
        throw std::runtime_error("nemochonk: ssm.v_hr_order/beta_hr_order are unsupported in Maya dialect");

    cfg.hc_mult = int_any({"nemochonk.hyper_connection.count", "nemochonk.params.residual.wide_residual.num_residuals"}, 3, false, 1, 16);
    cfg.hc_max_forget = f32_any({"nemochonk.params.residual.wide_residual.retention.max_forget"}, 0.1);

    cfg.n_expert = int_any({"nemochonk.expert_count", "nemochonk.params.moe.num_experts"}, 512, false, 0, 2048);
    cfg.n_expert_used = int_any({"nemochonk.expert_used_count", "nemochonk.params.moe.num_experts_per_tok"}, 10, false, 0, 64);
    cfg.n_expert_shared = int_any({"nemochonk.expert_shared_count", "nemochonk.params.moe.num_shared_experts"}, 1, false, 0, 1);
    cfg.moe_latent_dim = int_any({"nemochonk.moe_latent_size", "nemochonk.params.moe.expert_latent_dim"}, 768, false, 1, 65536);
    cfg.routed_scale = f32_any({"nemochonk.expert_weights_scale", "nemochonk.params.moe.routed_scale"}, 3.16);
    cfg.relu_clamp = f32_any({"nemochonk.squared_relu_tanh_clamp_scale", "nemochonk.params.squared_relu_tanh_clamp_scale"}, 16.0);
    cfg.n_layer_nextn = int_any({"nemochonk.nextn_predict_layers"}, 0, false, 0, 64);

    if (g.has("nemochonk.expert_weights_norm")) {
        cfg.expert_weights_norm = g.num("nemochonk.expert_weights_norm") != 0.0;
    } else if (g.has("nemochonk.params.moe.renorm_strategy")) {
        const std::string renorm = g.str("nemochonk.params.moe.renorm_strategy");
        if (renorm != "NORMALIZED_SIGMOID" && renorm != "NONE" && renorm != "SIGMOID")
            throw std::runtime_error("nemochonk: unsupported moe.renorm_strategy '" + renorm + "'");
        cfg.expert_weights_norm = (renorm == "NORMALIZED_SIGMOID");
    }
    std::string bias_space = "score";
    if (g.has("nemochonk.router_bias_space")) bias_space = g.str("nemochonk.router_bias_space");
    else if (g.has("nemochonk.params.moe.router_bias_space")) bias_space = g.str("nemochonk.params.moe.router_bias_space");
    if (bias_space != "score" && bias_space != "logit")
        throw std::runtime_error("nemochonk: unsupported router_bias_space '" + bias_space + "'");
    cfg.router_bias_on_logits = (bias_space == "logit");

    if (g.has("nemochonk.vocab_size")) {
        cfg.vocab = checked_int(g.num("nemochonk.vocab_size"), "nemochonk.vocab_size", 1, 1 << 24);
    } else if (const auto it = g.tensors.find(is_maya ? "tok_embeddings.weight" : "token_embd.weight");
               it != g.tensors.end() && it->second.ne.size() >= 2 && it->second.ne[1] > 0 && it->second.ne[1] <= (1u << 24)) {
        cfg.vocab = int(it->second.ne[1]);
    } else {
        throw std::runtime_error("nemochonk: cannot determine vocab_size");
    }

    if (cfg.dialect == NemoChonkDialect::Maya) {
        const std::string pat = g.has("nemochonk.hybrid_layer_pattern")
                                    ? g.str("nemochonk.hybrid_layer_pattern")
                                    : g.str("nemochonk.params.hybrid_layer_pattern");
        if (pat.size() > 4096u) throw std::runtime_error("nemochonk: hybrid_layer_pattern exceeds 4096 entries");
        cfg.n_kv_head = int_any({"nemochonk.attention.head_count_kv", "nemochonk.params.n_kv_heads"}, 1, false, 1, 1);
        cfg.ff_dense_default = int_any({"nemochonk.feed_forward_length", "nemochonk.params.hidden_dim"}, 12288, false, 0, 262144);
        cfg.ff_exp_default = int_any({"nemochonk.expert_feed_forward_length", "nemochonk.params.moe.expert_hidden_dim"}, 4096, false, 0, 262144);
        cfg.ff_shared = int_any({"nemochonk.expert_shared_feed_forward_length"}, cfg.ff_exp_default, false, 0, 262144);
        cfg.layers = parse_hybrid_pattern(pat, cfg.n_kv_head, cfg.ff_dense_default, cfg.ff_exp_default);
        if (cfg.layers.empty() || cfg.layers.size() > 4096u) throw std::runtime_error("nemochonk: invalid block count");
        cfg.n_layer = int(cfg.layers.size());
        if (g.tensors.count("mtp_layers.0.attention.wq.weight") > 0 || g.tensors.count("mtp_linear.weight") > 0 ||
            g.tensors.count("mtp_layers.0.attention_norm.weight") > 0) {
            cfg.has_mtp = true;
            cfg.n_layer_nextn = 1;
            cfg.mtp_depth = int_any({"nemochonk.mtp.depth", "nemochonk.params.mtp.depth"}, 3, false, 1, 8);
            cfg.mtp_ff_exp = int_any({"nemochonk.mtp.expert_feed_forward_length"}, cfg.shared_ff(), false, 0, 262144);
        }
    } else {
        const int n_all = checked_int(g.num("nemochonk.block_count"), "nemochonk.block_count", 1, 4096);
        const bool has_mtp_prefix = g.tensors.count("mtp.eh_proj.weight") > 0 ||
                                    g.tensors.count("mtp.0.attn_norm.weight") > 0 ||
                                    int_any({"nemochonk.mtp.layer_count"}, 0, false, 0, 1) > 0;
        const bool last_is_trunk = n_all > 0 &&
                                   g.tensors.count("blk." + std::to_string(n_all - 1) + ".hc_attn_read.weight") > 0;
        if (cfg.n_layer_nextn > 0 && !last_is_trunk) {
            cfg.n_layer = n_all - cfg.n_layer_nextn;
        } else {
            cfg.n_layer = n_all;
        }
        if (cfg.n_layer <= 0 || cfg.n_layer > 4096) throw std::runtime_error("nemochonk: invalid block_count");
        const std::string blk_nx = "blk." + std::to_string(cfg.n_layer) + ".";
        const bool has_blk_mtp = !has_mtp_prefix &&
                                 (g.tensors.count(blk_nx + "nextn.eh_proj.weight") > 0 ||
                                  (cfg.n_layer_nextn > 0 && !last_is_trunk && g.tensors.count(blk_nx + "attn_norm.weight") > 0));
        if (has_mtp_prefix || has_blk_mtp) {
            cfg.has_mtp = true;
            cfg.mtp_blk_layout = has_blk_mtp;
            cfg.n_layer_nextn = 1;
            cfg.mtp_depth = int_any({"nemochonk.mtp.depth"}, 3, false, 1, 8);
        }
        auto kv_arr = [&](const char * k, int def_v) -> std::vector<int> {
            std::vector<int> res(size_t(cfg.n_layer), def_v);
            const auto it = g.kv.find(k);
            if (it == g.kv.end()) return res;
            if (!it->second.arr.empty()) {
                if (int(it->second.arr.size()) < cfg.n_layer)
                    throw std::runtime_error(std::string("nemochonk: array too short for ") + k);
                for (int i = 0; i < cfg.n_layer; ++i) res[size_t(i)] = checked_int(it->second.arr[size_t(i)], k, 0, 262144);
            } else {
                std::fill(res.begin(), res.end(), checked_int(it->second.num, k, 0, 262144));
            }
            return res;
        };
        const auto hkv = kv_arr("nemochonk.attention.head_count_kv", 0);
        const auto ffd = kv_arr("nemochonk.feed_forward_length", 0);
        const auto ffe = kv_arr("nemochonk.expert_feed_forward_length", 0);
        cfg.layers.resize(size_t(cfg.n_layer));
        cfg.n_kv_head = 1;
        cfg.ff_dense_default = 0;
        cfg.ff_exp_default = 0;
        for (int i = 0; i < cfg.n_layer; ++i) {
            auto & lc = cfg.layers[size_t(i)];
            lc.n_kv_heads = hkv[size_t(i)];
            if (lc.n_kv_heads < 0 || (lc.n_kv_heads != 0 && lc.n_kv_heads != 1))
                throw std::runtime_error("nemochonk: unsupported head_count_kv at layer " + std::to_string(i));
            lc.is_gdp = (lc.n_kv_heads == 0);
            if (!lc.is_gdp) cfg.n_kv_head = lc.n_kv_heads;
            lc.ff_dense = ffd[size_t(i)];
            lc.ff_exp = ffe[size_t(i)];
            if (lc.ff_dense < 0 || lc.ff_exp < 0)
                throw std::runtime_error("nemochonk: negative feed_forward_length at layer " + std::to_string(i));
            lc.has_dense_ffn = (lc.ff_dense > 0);
            lc.has_moe = (lc.ff_exp > 0);
            if (lc.has_dense_ffn && lc.has_moe)
                throw std::runtime_error("nemochonk: layer " + std::to_string(i) + " cannot be both dense FFN and MoE");
            if (lc.ff_dense > 0) cfg.ff_dense_default = std::max(cfg.ff_dense_default, lc.ff_dense);
            if (lc.ff_exp > 0) cfg.ff_exp_default = std::max(cfg.ff_exp_default, lc.ff_exp);
        }
        cfg.ff_shared = int_any({"nemochonk.expert_shared_feed_forward_length"}, 0, false, 0, 262144);
        if (cfg.has_mtp) {
            cfg.mtp_ff_exp = int_any({"nemochonk.mtp.expert_feed_forward_length"}, 0, false, 0, 262144);
            const auto it_ffe = g.kv.find("nemochonk.expert_feed_forward_length");
            if (cfg.mtp_ff_exp <= 0 && it_ffe != g.kv.end() && cfg.mtp_blk_layout &&
                int(it_ffe->second.arr.size()) > cfg.n_layer) {
                cfg.mtp_ff_exp = checked_int(it_ffe->second.arr[size_t(cfg.n_layer)],
                                             "nemochonk.expert_feed_forward_length", 0, 262144);
            }
            if (cfg.mtp_ff_exp <= 0) cfg.mtp_ff_exp = cfg.shared_ff();
            if (cfg.mtp_ff_exp <= 0 && it_ffe != g.kv.end()) {
                if (it_ffe->second.arr.empty()) {
                    cfg.mtp_ff_exp = checked_int(it_ffe->second.num, "nemochonk.expert_feed_forward_length", 0, 262144);
                } else {
                    for (size_t idx = size_t(cfg.n_layer); idx < it_ffe->second.arr.size(); ++idx) {
                        const int iv = checked_int(it_ffe->second.arr[idx], "nemochonk.expert_feed_forward_length", 0, 262144);
                        if (iv > 0) { cfg.mtp_ff_exp = iv; break; }
                    }
                }
            }
            if (cfg.ff_exp_default <= 0) cfg.ff_exp_default = cfg.mtp_ff_exp;
        }
    }

    if (cfg.hidden <= 0 || cfg.vocab <= 0 || cfg.n_layer <= 0 || cfg.hc_mult != 3 ||
        cfg.rms_eps <= 0.0f || cfg.idx_norm_eps <= 0.0f || cfg.n_kv_head != 1 || cfg.relu_clamp < 0.0f) {
        throw std::runtime_error("nemochonk: unsupported hyperparameter configuration");
    }
    if (cfg.n_gdp_layers() > 0) {
        const uint64_t state_per_head = (cfg.gdp_dk > 0 && cfg.gdp_dv > 0) ? uint64_t(cfg.gdp_dk) * uint64_t(cfg.gdp_dv) : 0u;
        // Include static __shared__ float s_red[4] in the 48 KiB per-block shared-memory budget.
        const size_t generic_smem = (cfg.gdp_dk > 0 && cfg.gdp_dv > 0)
            ? (size_t(cfg.gdp_dk) + 2u * size_t(cfg.gdp_dv) + 4u) * sizeof(float) : (48u * 1024u + 1u);
        const uint64_t conv_per_h = uint64_t(cfg.gdp_dk) + uint64_t(cfg.gdp_r) * (uint64_t(cfg.gdp_dk) + uint64_t(cfg.gdp_dv));
        if (cfg.gdp_r != 3 || cfg.gdp_conv_k != 4 || cfg.gdp_n_head <= 0 || cfg.gdp_dk <= 0 || cfg.gdp_dv <= 0 ||
            uint64_t(cfg.gdp_n_head) > (uint64_t(std::numeric_limits<int>::max()) / std::max<uint64_t>(conv_per_h, 1u)) ||
            uint64_t(cfg.gdp_n_head) > (uint64_t(std::numeric_limits<int>::max()) / uint64_t(cfg.gdp_dv)) ||
            cfg.gdp_inner != cfg.gdp_n_head * cfg.gdp_dv ||
            state_per_head > uint64_t(std::numeric_limits<int>::max()) ||
            uint64_t(cfg.gdp_n_head) > (uint64_t(1) << 28) / std::max<uint64_t>(state_per_head, 1u) ||
            generic_smem > 48u * 1024u) {
            throw std::runtime_error("nemochonk: unsupported GDP hyperparameter configuration");
        }
    } else {
        // Keep GDP dimensions bounded even on attention-only fixtures so channel helpers cannot overflow.
        cfg.gdp_n_head = 0;
        cfg.gdp_dk = 0;
        cfg.gdp_dv = 0;
        cfg.gdp_inner = 0;
    }
    if (cfg.n_dense_layers() > 0 && cfg.ff_dense_default <= 0) {
        throw std::runtime_error("nemochonk: invalid dense feed_forward_length");
    }
    if ((cfg.n_attn_layers() > 0 || cfg.has_mtp) &&
        (cfg.n_head <= 0 || cfg.head_dim <= 0 || cfg.head_dim > 512 || cfg.idx_n_head <= 0 ||
         cfg.idx_head_dim <= 0 || cfg.idx_top_k <= 0 ||
         size_t(cfg.idx_n_head) * size_t(cfg.idx_head_dim + 1) * sizeof(float) > 48u * 1024u)) {
        throw std::runtime_error("nemochonk: unsupported DSA attention hyperparameter configuration");
    }
    if ((cfg.n_moe_layers() > 0 || cfg.has_mtp) &&
        (cfg.n_expert <= 0 || cfg.n_expert > 2048 || cfg.n_expert_used < 1 ||
         cfg.n_expert_used > std::min(cfg.n_expert, 64) ||
         (cfg.n_expert_shared != 0 && cfg.n_expert_shared != 1) ||
         cfg.moe_latent_dim <= 0 || cfg.max_ff_exp() <= 0 ||
         (cfg.n_expert_shared > 0 && cfg.shared_ff() <= 0))) {
        throw std::runtime_error("nemochonk: unsupported MoE hyperparameter configuration");
    }
    return cfg;
}

std::string nemochonk_tensor_name(const NemoChonkConfig & cfg, int blk, NemoChonkRole role) {
    if (cfg.dialect == NemoChonkDialect::LlamaCpp) {
        switch (role) {
            case NemoChonkRole::TokenEmbd: return "token_embd.weight";
            case NemoChonkRole::Output: return "output.weight";
            case NemoChonkRole::OutputNorm: return "output_norm.weight";
            case NemoChonkRole::HcHeadRead: return "hc_head_read.weight";
            default: break;
        }
        const std::string p = "blk." + std::to_string(blk) + ".";
        switch (role) {
            case NemoChonkRole::AttnNorm: return p + "attn_norm.weight";
            case NemoChonkRole::HcAttnRead: return p + "hc_attn_read.weight";
            case NemoChonkRole::HcAttnWrite: return p + "hc_attn_write.weight";
            case NemoChonkRole::HcAttnMix: return p + "hc_attn_mix.weight";
            case NemoChonkRole::AttnQ: return p + "attn_q.weight";
            case NemoChonkRole::AttnK: return p + "attn_k.weight";
            case NemoChonkRole::AttnV: return p + "attn_v.weight";
            case NemoChonkRole::AttnOut: return p + "attn_output.weight";
            case NemoChonkRole::AttnGate: return p + "attn_gate.weight";
            case NemoChonkRole::SsmAlpha: return p + "ssm_alpha.weight";
            case NemoChonkRole::SsmBeta: return p + "ssm_beta.weight";
            case NemoChonkRole::SsmA: return p + "ssm_a.weight";
            case NemoChonkRole::SsmDtBias: return p + "ssm_dt.bias";
            case NemoChonkRole::SsmNorm: return p + "ssm_norm.weight";
            case NemoChonkRole::SsmConv1d: return p + "ssm_conv1d.weight";
            case NemoChonkRole::IdxQNormW: return p + "indexer.q_norm.weight";
            case NemoChonkRole::IdxQNormB: return p + "indexer.q_norm.bias";
            case NemoChonkRole::IdxKNormW: return p + "indexer.k_norm.weight";
            case NemoChonkRole::IdxKNormB: return p + "indexer.k_norm.bias";
            case NemoChonkRole::IdxAttnQB: return p + "indexer.attn_q_b.weight";
            case NemoChonkRole::IdxAttnK: return p + "indexer.attn_k.weight";
            case NemoChonkRole::IdxProj: return p + "indexer.proj.weight";
            case NemoChonkRole::FfnNorm: return p + "ffn_norm.weight";
            case NemoChonkRole::HcFfnRead: return p + "hc_ffn_read.weight";
            case NemoChonkRole::HcFfnWrite: return p + "hc_ffn_write.weight";
            case NemoChonkRole::HcFfnMix: return p + "hc_ffn_mix.weight";
            case NemoChonkRole::FfnUp: return p + "ffn_up.weight";
            case NemoChonkRole::FfnDown: return p + "ffn_down.weight";
            case NemoChonkRole::HcMoeRead: return p + "hc_moe_read.weight";
            case NemoChonkRole::FfnPreExpNorm: return p + "ffn_pre_exp_norm.weight";
            case NemoChonkRole::FfnGateInp: return p + "ffn_gate_inp.weight";
            case NemoChonkRole::ExpProbsBias: return p + "exp_probs_b.bias";
            case NemoChonkRole::FfnLatentDown: return p + "ffn_latent_down.weight";
            case NemoChonkRole::FfnLatentUp: return p + "ffn_latent_up.weight";
            case NemoChonkRole::FfnRoutedNorm: return p + "ffn_routed_norm.weight";
            case NemoChonkRole::FfnUpExps: return p + "ffn_up_exps.weight";
            case NemoChonkRole::FfnDownExps: return p + "ffn_down_exps.weight";
            case NemoChonkRole::FfnUpShexp: return p + "ffn_up_shexp.weight";
            case NemoChonkRole::FfnDownShexp: return p + "ffn_down_shexp.weight";
            default: break;
        }
        throw std::logic_error("nemochonk: unhandled LlamaCpp tensor role");
    }

    // Maya-L lossless Megatron dialect
    switch (role) {
        case NemoChonkRole::TokenEmbd: return "tok_embeddings.weight";
        case NemoChonkRole::Output: return "output.weight";
        case NemoChonkRole::OutputNorm: return "norm.weight";
        case NemoChonkRole::HcHeadRead: return "wide_residual_readout.read_logit";
        default: break;
    }
    const auto & lc = cfg.layers.at(size_t(blk));
    const std::string pm = "layers." + std::to_string(lc.megatron_mixer) + ".";
    const std::string pf = "layers." + std::to_string(lc.has_dense_ffn ? lc.megatron_dense : lc.megatron_mixer) + ".";
    switch (role) {
        case NemoChonkRole::AttnNorm: return pm + "attention_norm.weight";
        case NemoChonkRole::HcAttnRead: return pm + "attention_connection.reader.read_logit";
        case NemoChonkRole::HcAttnWrite: return pm + "attention_connection.writer.write_logit";
        case NemoChonkRole::HcAttnMix: return pm + "attention_connection.writer.discount.retention_logit";
        case NemoChonkRole::AttnQ: return pm + "attention.wq.weight";
        case NemoChonkRole::AttnK: return pm + "attention.wk.weight";
        case NemoChonkRole::AttnV: return pm + "attention.wv.weight";
        case NemoChonkRole::AttnOut: return pm + "attention.wo.weight";
        case NemoChonkRole::AttnGate: return pm + "attention.wo_gate.weight";
        case NemoChonkRole::SsmAlpha: return pm + "attention.w_decay.weight";
        case NemoChonkRole::SsmBeta: return pm + "attention.w_beta.weight";
        case NemoChonkRole::SsmA: return pm + "attention.decay.A_log";
        case NemoChonkRole::SsmDtBias: return pm + "attention.decay.dt_bias";
        case NemoChonkRole::SsmNorm: return pm + "attention.o_norm.weight";
        case NemoChonkRole::MayaQConv1d: return pm + "attention.q_conv1d.weight";
        case NemoChonkRole::MayaKConv1d: return pm + "attention.k_conv1d.weight";
        case NemoChonkRole::MayaVConv1d: return pm + "attention.v_conv1d.weight";
        case NemoChonkRole::IdxQNormW: return pm + "attention.indexer.q_input_norm.weight";
        case NemoChonkRole::IdxQNormB: return pm + "attention.indexer.q_input_norm.bias";
        case NemoChonkRole::IdxKNormW: return pm + "attention.indexer.k_norm.weight";
        case NemoChonkRole::IdxKNormB: return pm + "attention.indexer.k_norm.bias";
        case NemoChonkRole::IdxAttnQB: return pm + "attention.indexer.wq_b.weight";
        case NemoChonkRole::IdxAttnK: return pm + "attention.indexer.wk.weight";
        case NemoChonkRole::IdxProj: return pm + "attention.indexer.weights_proj.weight";
        case NemoChonkRole::FfnNorm: return pf + "ffn_norm.weight";
        case NemoChonkRole::HcFfnRead: return pf + "ffn_connection.reader.read_logit";
        case NemoChonkRole::HcFfnWrite: return pf + "ffn_connection.writer.write_logit";
        case NemoChonkRole::HcFfnMix: return pf + "ffn_connection.writer.discount.retention_logit";
        case NemoChonkRole::FfnUp: return pf + "ffn.ffn.w1.weight";
        case NemoChonkRole::FfnDown: return pf + "ffn.ffn.w2.weight";
        case NemoChonkRole::HcMoeRead: return pm + "shortcut_moe_reader.read_logit";
        case NemoChonkRole::FfnPreExpNorm: return pm + "shortcut_moe_pre_norm.weight";
        case NemoChonkRole::FfnGateInp: return pm + "gate.weight";
        case NemoChonkRole::ExpProbsBias: return pm + "router_biases";
        case NemoChonkRole::FfnLatentDown: return pm + "routed_expert_down_proj.weight";
        case NemoChonkRole::FfnLatentUp: return pm + "routed_expert_up_proj.weight";
        case NemoChonkRole::FfnRoutedNorm: return pm + "routed_expert_norm.weight";
        case NemoChonkRole::FfnUpExps: return pm + "experts.w1.weight";
        case NemoChonkRole::FfnDownExps: return pm + "experts.w2.weight";
        case NemoChonkRole::FfnUpShexp: return pm + "shared_experts.w1.weight";
        case NemoChonkRole::FfnDownShexp: return pm + "shared_experts.w2.weight";
        default: break;
    }
    throw std::logic_error("nemochonk: unhandled Maya tensor role");
}

std::string nemochonk_mtp_tensor_name(const NemoChonkConfig & cfg, NemoChonkRole role) {
    const bool maya = (cfg.dialect == NemoChonkDialect::Maya);
    if (!maya) {
        const std::string p_head = cfg.mtp_blk_layout ? ("blk." + std::to_string(cfg.n_layer) + ".nextn.") : "mtp.";
        const std::string p_blk = cfg.mtp_blk_layout ? ("blk." + std::to_string(cfg.n_layer) + ".") : "mtp.0.";
        switch (role) {
            case NemoChonkRole::MtpEnorm: return p_head + "enorm.weight";
            case NemoChonkRole::MtpHnorm: return p_head + "hnorm.weight";
            case NemoChonkRole::MtpEhProj: return p_head + "eh_proj.weight";
            case NemoChonkRole::MtpFinalNorm: return p_head + (cfg.mtp_blk_layout ? "shared_head_norm.weight" : "final_norm.weight");
            case NemoChonkRole::AttnNorm: return p_blk + "attn_norm.weight";
            case NemoChonkRole::AttnQ: return p_blk + "attn_q.weight";
            case NemoChonkRole::AttnK: return p_blk + "attn_k.weight";
            case NemoChonkRole::AttnV: return p_blk + "attn_v.weight";
            case NemoChonkRole::AttnOut: return p_blk + "attn_output.weight";
            case NemoChonkRole::IdxQNormW: return p_blk + "indexer.q_norm.weight";
            case NemoChonkRole::IdxQNormB: return p_blk + "indexer.q_norm.bias";
            case NemoChonkRole::IdxKNormW: return p_blk + "indexer.k_norm.weight";
            case NemoChonkRole::IdxKNormB: return p_blk + "indexer.k_norm.bias";
            case NemoChonkRole::IdxAttnQB: return p_blk + "indexer.attn_q_b.weight";
            case NemoChonkRole::IdxAttnK: return p_blk + "indexer.attn_k.weight";
            case NemoChonkRole::IdxProj: return p_blk + "indexer.proj.weight";
            case NemoChonkRole::FfnNorm: return p_blk + "ffn_norm.weight";
            case NemoChonkRole::FfnPreExpNorm: return p_blk + "ffn_pre_exp_norm.weight";
            case NemoChonkRole::FfnGateInp: return p_blk + "ffn_gate_inp.weight";
            case NemoChonkRole::ExpProbsBias: return p_blk + "exp_probs_b.bias";
            case NemoChonkRole::FfnLatentDown: return p_blk + "ffn_latent_down.weight";
            case NemoChonkRole::FfnLatentUp: return p_blk + "ffn_latent_up.weight";
            case NemoChonkRole::FfnRoutedNorm: return p_blk + "ffn_routed_norm.weight";
            case NemoChonkRole::FfnUpExps: return p_blk + "ffn_up_exps.weight";
            case NemoChonkRole::FfnDownExps: return p_blk + "ffn_down_exps.weight";
            case NemoChonkRole::FfnUpShexp: return p_blk + "ffn_up_shexp.weight";
            case NemoChonkRole::FfnDownShexp: return p_blk + "ffn_down_shexp.weight";
            default: break;
        }
        throw std::logic_error("nemochonk: unhandled MTP tensor role");
    }
    switch (role) {
        case NemoChonkRole::MtpEnorm: return "mtp_norm_e.weight";
        case NemoChonkRole::MtpHnorm: return "mtp_norm_h.weight";
        case NemoChonkRole::MtpEhProj: return "mtp_linear.weight";
        case NemoChonkRole::MtpFinalNorm: return "mtp_norm.weight";
        case NemoChonkRole::AttnNorm: return "mtp_layers.0.attention_norm.weight";
        case NemoChonkRole::AttnQ: return "mtp_layers.0.attention.wq.weight";
        case NemoChonkRole::AttnK: return "mtp_layers.0.attention.wk.weight";
        case NemoChonkRole::AttnV: return "mtp_layers.0.attention.wv.weight";
        case NemoChonkRole::AttnOut: return "mtp_layers.0.attention.wo.weight";
        case NemoChonkRole::IdxQNormW: return "mtp_layers.0.attention.indexer.q_input_norm.weight";
        case NemoChonkRole::IdxQNormB: return "mtp_layers.0.attention.indexer.q_input_norm.bias";
        case NemoChonkRole::IdxKNormW: return "mtp_layers.0.attention.indexer.k_norm.weight";
        case NemoChonkRole::IdxKNormB: return "mtp_layers.0.attention.indexer.k_norm.bias";
        case NemoChonkRole::IdxAttnQB: return "mtp_layers.0.attention.indexer.wq_b.weight";
        case NemoChonkRole::IdxAttnK: return "mtp_layers.0.attention.indexer.wk.weight";
        case NemoChonkRole::IdxProj: return "mtp_layers.0.attention.indexer.weights_proj.weight";
        case NemoChonkRole::FfnNorm: return "mtp_layers.0.ffn_norm.weight";
        case NemoChonkRole::FfnPreExpNorm: return "mtp_layers.0.shortcut_moe_pre_norm.weight";
        case NemoChonkRole::FfnGateInp: return "mtp_layers.0.gate.weight";
        case NemoChonkRole::ExpProbsBias: return "mtp_layers.0.router_biases";
        case NemoChonkRole::FfnLatentDown: return "mtp_layers.0.routed_expert_down_proj.weight";
        case NemoChonkRole::FfnLatentUp: return "mtp_layers.0.routed_expert_up_proj.weight";
        case NemoChonkRole::FfnRoutedNorm: return "mtp_layers.0.routed_expert_norm.weight";
        case NemoChonkRole::FfnUpExps: return "mtp_layers.0.experts.w1.weight";
        case NemoChonkRole::FfnDownExps: return "mtp_layers.0.experts.w2.weight";
        case NemoChonkRole::FfnUpShexp: return "mtp_layers.0.shared_experts.w1.weight";
        case NemoChonkRole::FfnDownShexp: return "mtp_layers.0.shared_experts.w2.weight";
        default: break;
    }
    throw std::logic_error("nemochonk: unhandled Maya MTP tensor role");
}

void nemochonk_validate_schema(const GgufFile & g, const NemoChonkConfig & cfg) {
    const uint64_t H = uint64_t(cfg.hidden);
    const uint64_t V = uint64_t(cfg.vocab);
    const uint64_t S = uint64_t(cfg.hc_mult);
    const bool maya = cfg.dialect == NemoChonkDialect::Maya;
    const std::vector<uint64_t> mix_ne = maya ? std::vector<uint64_t>{S} : std::vector<uint64_t>{S, S};

    auto check_expert_tensor = [&](const std::string & name, const std::vector<uint64_t> & expect) {
        check_tensor(g, name, expect);
        const auto & t = g.tensors.at(name);
        if (t.rate_groups) throw std::runtime_error("nemochonk: expert tensor " + name + " still has rate groups (rate_groups_as_slots)");
        if ((t.type == GGML_X3 || t.type == GGML_FITQ2_EXPS) && !t.make_slice) {
            throw std::runtime_error("nemochonk: physical GGUF " +
                                     std::string(t.type == GGML_FITQ2_EXPS ? "FITQ 2.0" : "X3") +
                                     " expert tensor " + name +
                                     " is unsupported (use an HF folder or non-virtual GGUF sidecar)");
        }
    };

    check_tensor(g, nemochonk_tensor_name(cfg, -1, NemoChonkRole::TokenEmbd), {H, V});
    check_tensor(g, nemochonk_tensor_name(cfg, -1, NemoChonkRole::Output), {H, V});
    check_tensor(g, nemochonk_tensor_name(cfg, -1, NemoChonkRole::OutputNorm), {H});
    check_tensor(g, nemochonk_tensor_name(cfg, -1, NemoChonkRole::HcHeadRead), {S});

    for (int i = 0; i < cfg.n_layer; ++i) {
        const auto & lc = cfg.layers[size_t(i)];
        check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::AttnNorm), {H});
        check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::HcAttnRead), {S});
        check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::HcAttnWrite), {S});
        check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::HcAttnMix), mix_ne);

        if (lc.is_gdp) {
            const uint64_t nh = uint64_t(cfg.gdp_n_head);
            const uint64_t d = uint64_t(cfg.gdp_dk) * nh;
            const uint64_t v = uint64_t(cfg.gdp_inner);
            const uint64_t r = uint64_t(cfg.gdp_r);
            const uint64_t k = uint64_t(cfg.gdp_conv_k);
            check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::AttnQ), {H, d});
            check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::AttnK), {H, d * r});
            check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::AttnV), {H, v * r});
            check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::AttnOut), {v, H});
            check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::AttnGate), {H, v});
            check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::SsmAlpha), {H, nh});
            check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::SsmBeta), {H, nh * r});
            check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::SsmA), {nh});
            check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::SsmDtBias), {nh});
            check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::SsmNorm), {v});
            if (maya) {
                check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::MayaQConv1d), {k, d}, true);
                check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::MayaKConv1d), {k, d * r}, true);
                check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::MayaVConv1d), {k, v * r}, true);
            } else {
                check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::SsmConv1d), {k, uint64_t(cfg.gdp_conv_channels())}, true);
            }
        } else {
            const uint64_t qdim = uint64_t(cfg.n_head) * uint64_t(cfg.head_dim);
            const uint64_t kvdim = uint64_t(lc.n_kv_heads) * uint64_t(cfg.head_dim);
            const uint64_t ih = uint64_t(cfg.idx_n_head);
            const uint64_t id = uint64_t(cfg.idx_head_dim);
            check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::AttnQ), {H, qdim});
            check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::AttnK), {H, kvdim});
            check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::AttnV), {H, kvdim});
            check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::AttnOut), {qdim, H});
            check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::IdxQNormW), {H});
            check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::IdxQNormB), {H});
            check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::IdxKNormW), {id});
            check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::IdxKNormB), {id});
            check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::IdxAttnQB), {H, ih * id});
            check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::IdxAttnK), {H, id});
            check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::IdxProj), {H, ih});
        }

        if (lc.has_dense_ffn || lc.has_moe) {
            check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::FfnNorm), {H});
            check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::HcFfnRead), {S});
            check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::HcFfnWrite), {S});
            check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::HcFfnMix), mix_ne);
            if (lc.has_dense_ffn) {
                const uint64_t F = uint64_t(lc.ff_dense);
                check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::FfnUp), {H, F});
                check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::FfnDown), {F, H});
            } else {
                const uint64_t F = uint64_t(lc.ff_exp);
                const uint64_t E = uint64_t(cfg.n_expert);
                const uint64_t L = uint64_t(cfg.moe_latent_dim);
                check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::HcMoeRead), {S});
                check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::FfnPreExpNorm), {H});
                check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::FfnGateInp), {H, E});
                check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::ExpProbsBias), {E});
                check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::FfnLatentDown), {H, L});
                check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::FfnLatentUp), {L, H});
                check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::FfnRoutedNorm), {L});
                check_expert_tensor(nemochonk_tensor_name(cfg, i, NemoChonkRole::FfnUpExps), {L, F, E});
                check_expert_tensor(nemochonk_tensor_name(cfg, i, NemoChonkRole::FfnDownExps), {F, L, E});
                if (cfg.n_expert_shared > 0) {
                    const uint64_t F_sh = uint64_t(cfg.shared_ff());
                    check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::FfnUpShexp), {H, F_sh});
                    check_tensor(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::FfnDownShexp), {F_sh, H});
                }
            }
        }
    }

    if (cfg.has_mtp) {
        const uint64_t qdim = uint64_t(cfg.n_head) * uint64_t(cfg.head_dim);
        const uint64_t kvdim = uint64_t(cfg.n_kv_head) * uint64_t(cfg.head_dim);
        const uint64_t ih = uint64_t(cfg.idx_n_head);
        const uint64_t id = uint64_t(cfg.idx_head_dim);
        const uint64_t F = uint64_t(cfg.mtp_ff());
        const uint64_t E = uint64_t(cfg.n_expert);
        const uint64_t L = uint64_t(cfg.moe_latent_dim);
        check_tensor(g, nemochonk_mtp_tensor_name(cfg, NemoChonkRole::MtpEnorm), {H});
        check_tensor(g, nemochonk_mtp_tensor_name(cfg, NemoChonkRole::MtpHnorm), {H});
        check_tensor(g, nemochonk_mtp_tensor_name(cfg, NemoChonkRole::MtpEhProj), {2u * H, H});
        check_tensor(g, nemochonk_mtp_tensor_name(cfg, NemoChonkRole::MtpFinalNorm), {H});
        check_tensor(g, nemochonk_mtp_tensor_name(cfg, NemoChonkRole::AttnNorm), {H});
        check_tensor(g, nemochonk_mtp_tensor_name(cfg, NemoChonkRole::AttnQ), {H, qdim});
        check_tensor(g, nemochonk_mtp_tensor_name(cfg, NemoChonkRole::AttnK), {H, kvdim});
        check_tensor(g, nemochonk_mtp_tensor_name(cfg, NemoChonkRole::AttnV), {H, kvdim});
        check_tensor(g, nemochonk_mtp_tensor_name(cfg, NemoChonkRole::AttnOut), {qdim, H});
        check_tensor(g, nemochonk_mtp_tensor_name(cfg, NemoChonkRole::IdxQNormW), {H});
        check_tensor(g, nemochonk_mtp_tensor_name(cfg, NemoChonkRole::IdxQNormB), {H});
        check_tensor(g, nemochonk_mtp_tensor_name(cfg, NemoChonkRole::IdxKNormW), {id});
        check_tensor(g, nemochonk_mtp_tensor_name(cfg, NemoChonkRole::IdxKNormB), {id});
        check_tensor(g, nemochonk_mtp_tensor_name(cfg, NemoChonkRole::IdxAttnQB), {H, ih * id});
        check_tensor(g, nemochonk_mtp_tensor_name(cfg, NemoChonkRole::IdxAttnK), {H, id});
        check_tensor(g, nemochonk_mtp_tensor_name(cfg, NemoChonkRole::IdxProj), {H, ih});
        check_tensor(g, nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnNorm), {H});
        const std::string mtp_pre_exp = nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnPreExpNorm);
        if (g.tensors.count(mtp_pre_exp) > 0) check_tensor(g, mtp_pre_exp, {H});
        check_tensor(g, nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnGateInp), {H, E});
        check_tensor(g, nemochonk_mtp_tensor_name(cfg, NemoChonkRole::ExpProbsBias), {E});
        check_tensor(g, nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnLatentDown), {H, L});
        check_tensor(g, nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnLatentUp), {L, H});
        check_tensor(g, nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnRoutedNorm), {L});
        check_expert_tensor(nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnUpExps), {L, F, E});
        check_expert_tensor(nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnDownExps), {F, L, E});
        if (cfg.n_expert_shared > 0) {
            check_tensor(g, nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnUpShexp), {H, F});
            check_tensor(g, nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnDownShexp), {F, H});
        }
    }
}

std::vector<float> nemochonk_read_f32_tensor(const GgufFile & g, const std::string & name) {
    const auto & t = g.tensors.at(name);
    uint64_t ne = 1;
    for (uint64_t d : t.ne) {
        if (d > 0 && ne > std::numeric_limits<uint64_t>::max() / d)
            throw std::runtime_error("nemochonk: tensor element count overflow for " + name);
        ne *= d;
    }
    const auto raw = g.read(t);
    std::vector<float> out(static_cast<size_t>(ne));
    if (t.type == GGML_X3) {
        if (t.ne.size() < 2 || t.ne[0] == 0)
            throw std::runtime_error("nemochonk: X3 tensor must be >= 2D: " + name);
        const int64_t cols = int64_t(t.ne[0]);
        const int64_t rows = int64_t(ne / t.ne[0]);
        cpu::x3_dequant_records_f32(raw.data(), raw.size(), out.data(), rows, cols, name);
        return out;
    }
    if (gguf_is_fitq2(t.type)) {
        if (t.ne.size() < 2 || t.ne[0] == 0 || t.type == GGML_FITQ2_EXPS)
            throw std::runtime_error("nemochonk: FITQ 2.0 dense tensor must be 2D: " + name);
        const int64_t cols = int64_t(t.ne[0]);
        const int64_t rows = int64_t(ne / t.ne[0]);
        const FitqMat hdr = fitq::validate_fitq2_header(raw, int(rows), int(cols), -1, 0, name.c_str());
        fitq::decode_mat_original(hdr.code, raw, rows, cols, out.data());
        return out;
    }
    if (t.ne.size() >= 2 && t.ne[0] > 0) {
        const int64_t cols = int64_t(t.ne[0]);
        const int64_t rows = int64_t(ne / t.ne[0]);
        dequantize_host_rows(t.type, raw.data(), raw.size(), out.data(), rows, cols);
    } else {
        dequantize_host(t.type, raw.data(), out.data(), int64_t(ne));
    }
    return out;
}

std::vector<float> nemochonk_load_hc_read(const GgufFile & g, const NemoChonkConfig & cfg, int blk, NemoChonkRole role) {
    auto v = nemochonk_read_f32_tensor(g, nemochonk_tensor_name(cfg, blk, role));
    if (cfg.dialect == NemoChonkDialect::Maya) {
        for (float & x : v) x = fn_sigmoid(x);
    }
    return v;
}

std::vector<float> nemochonk_load_hc_write(const GgufFile & g, const NemoChonkConfig & cfg, int blk, NemoChonkRole role) {
    auto v = nemochonk_read_f32_tensor(g, nemochonk_tensor_name(cfg, blk, role));
    if (cfg.dialect == NemoChonkDialect::Maya) {
        for (float & x : v) x = 2.0f * fn_sigmoid(x);
    }
    return v;
}

std::vector<float> nemochonk_load_hc_mix(const GgufFile & g, const NemoChonkConfig & cfg, int blk, NemoChonkRole role) {
    const auto v = nemochonk_read_f32_tensor(g, nemochonk_tensor_name(cfg, blk, role));
    const int S = cfg.hc_mult;
    if (cfg.dialect == NemoChonkDialect::Maya) {
        std::vector<float> mat(size_t(S * S), 0.0f);
        for (int s = 0; s < S; ++s) {
            mat[size_t(s * S + s)] = 1.0f - cfg.hc_max_forget * fn_sigmoid(-v[size_t(s)]);
        }
        return mat;
    }
    return v;
}

std::vector<float> nemochonk_load_ssm_a(const GgufFile & g, const NemoChonkConfig & cfg, int blk) {
    auto v = nemochonk_read_f32_tensor(g, nemochonk_tensor_name(cfg, blk, NemoChonkRole::SsmA));
    if (cfg.dialect == NemoChonkDialect::Maya) {
        for (float & x : v) x = -std::exp(x);
    }
    return v;
}

std::vector<float> nemochonk_load_conv1d(const GgufFile & g, const NemoChonkConfig & cfg, int blk) {
    if (cfg.dialect == NemoChonkDialect::LlamaCpp) {
        return nemochonk_read_f32_tensor(g, nemochonk_tensor_name(cfg, blk, NemoChonkRole::SsmConv1d));
    }
    const auto q = nemochonk_read_f32_tensor(g, nemochonk_tensor_name(cfg, blk, NemoChonkRole::MayaQConv1d));
    const auto k = nemochonk_read_f32_tensor(g, nemochonk_tensor_name(cfg, blk, NemoChonkRole::MayaKConv1d));
    const auto v = nemochonk_read_f32_tensor(g, nemochonk_tensor_name(cfg, blk, NemoChonkRole::MayaVConv1d));
    const int H = cfg.gdp_n_head, R = cfg.gdp_r, dk = cfg.gdp_dk, dv = cfg.gdp_dv, ck = cfg.gdp_conv_k;
    const size_t row_b = size_t(ck) * sizeof(float);
    auto reorder_f32 = [&](const std::vector<float> & src, int block_rows) {
        std::vector<char> raw(src.size() * sizeof(float));
        std::memcpy(raw.data(), src.data(), raw.size());
        return nemochonk_reorder_householder_bytes(raw, row_b, H, R, block_rows);
    };
    const auto kb = reorder_f32(k, dk);
    const auto vb = reorder_f32(v, dv);
    std::vector<float> merged(size_t(cfg.gdp_conv_channels()) * size_t(ck));
    size_t off = 0;
    std::memcpy(merged.data() + off, q.data(), q.size() * sizeof(float));
    off += q.size();
    std::memcpy(merged.data() + off, kb.data(), kb.size());
    off += kb.size() / sizeof(float);
    std::memcpy(merged.data() + off, vb.data(), vb.size());
    return merged;
}

std::vector<char> nemochonk_reorder_householder_bytes(const std::vector<char> & raw, size_t row_bytes,
                                                      int H, int R, int block_rows) {
    const size_t total_rows = size_t(H) * size_t(R) * size_t(block_rows);
    if (raw.size() != total_rows * row_bytes)
        throw std::runtime_error("nemochonk: householder reorder byte size mismatch");
    std::vector<char> out(raw.size());
    const size_t grp_bytes = size_t(block_rows) * row_bytes;
    for (int r = 0; r < R; ++r) {
        for (int h = 0; h < H; ++h) {
            const size_t src_g = size_t(h * R + r);
            const size_t dst_g = size_t(r * H + h);
            std::memcpy(out.data() + dst_g * grp_bytes, raw.data() + src_g * grp_bytes, grp_bytes);
        }
    }
    return out;
}

std::string nemochonk_discover_mtp_sidecar(const std::string & model_path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p(model_path);
    if (!fs::is_directory(p, ec)) return {};
    std::vector<std::string> matches;
    for (const auto & ent : fs::directory_iterator(p, ec)) {
        std::error_code fec;
        if (!ent.is_regular_file(fec)) continue;
        std::string name = ent.path().filename().string();
        std::string lower;
        lower.reserve(name.size());
        for (char c : name) lower.push_back((c >= 'A' && c <= 'Z') ? char(c - 'A' + 'a') : c);
        const bool is_mtp = (lower == "mtp.gguf") ||
                            (lower.size() > 9u && lower.compare(lower.size() - 9u, 9u, "-mtp.gguf") == 0);
        if (is_mtp) matches.push_back(ent.path().string());
    }
    if (matches.empty()) return {};
    std::sort(matches.begin(), matches.end());
    if (matches.size() > 1u) {
        std::string list;
        for (size_t i = 0; i < matches.size(); ++i) {
            if (i) list += ", ";
            list += fs::path(matches[i]).filename().string();
        }
        throw std::runtime_error("nemochonk: multiple MTP sidecar GGUF files found in " + model_path +
                                 " (" + list + "); pass -md <path> to select one or --no-mtp to disable");
    }
    return matches.front();
}

void nemochonk_overlay_mtp_gguf(GgufFile & base, const std::string & mtp_path) {
    if (mtp_path.empty()) throw std::invalid_argument("nemochonk: empty MTP sidecar path");
    const NemoChonkConfig base_cfg = nemochonk_parse_config(base);
    if (base_cfg.dialect != NemoChonkDialect::LlamaCpp)
        throw std::runtime_error("nemochonk: sidecar MTP overlay requires canonical LlamaCpp/HF dialect");

    GgufFile sidecar = gguf_open(mtp_path);
    rate_groups_as_slots(sidecar);
    if (!sidecar.has("general.architecture") || !nemochonk_is_arch(sidecar.str("general.architecture")))
        throw std::runtime_error("nemochonk: MTP sidecar GGUF is not a nemochonk model: " + mtp_path);

    const std::pair<const char *, int> checks[] = {
        {"nemochonk.embedding_length", base_cfg.hidden},
        {"nemochonk.vocab_size", base_cfg.vocab},
        {"nemochonk.attention.head_count", base_cfg.n_head},
        {"nemochonk.attention.key_length", base_cfg.head_dim},
        {"nemochonk.attention.value_length", base_cfg.head_dim},
        {"nemochonk.attention.indexer.head_count", base_cfg.idx_n_head},
        {"nemochonk.attention.indexer.key_length", base_cfg.idx_head_dim},
        {"nemochonk.attention.indexer.top_k", base_cfg.idx_top_k},
        {"nemochonk.expert_count", base_cfg.n_expert},
        {"nemochonk.expert_used_count", base_cfg.n_expert_used},
        {"nemochonk.expert_shared_count", base_cfg.n_expert_shared},
        {"nemochonk.moe_latent_size", base_cfg.moe_latent_dim},
    };
    for (const auto & [key, expect] : checks) {
        const auto it = sidecar.kv.find(key);
        if (it == sidecar.kv.end()) continue;
        const double v = it->second.num;
        if (!it->second.str.empty() || !it->second.arr.empty() || !it->second.strs.empty() ||
            !std::isfinite(v) || v != double(expect)) {
            throw std::runtime_error(std::string("nemochonk: MTP sidecar mismatch for ") + key +
                                     " (expected " + std::to_string(expect) + "): " + mtp_path);
        }
    }

    const std::string blk_prefix = "blk." + std::to_string(base_cfg.n_layer) + ".";
    const bool sidecar_blk = sidecar.tensors.count(blk_prefix + "nextn.eh_proj.weight") > 0;
    const bool sidecar_mtp = !sidecar_blk &&
                             (sidecar.tensors.count("mtp.eh_proj.weight") > 0 ||
                              sidecar.tensors.count("mtp.0.attn_norm.weight") > 0);
    if (!sidecar_blk && !sidecar_mtp) {
        for (const auto & kv : sidecar.tensors) {
            const std::string & tn = kv.first;
            if (tn.rfind("blk.", 0) == 0 && tn.find(".nextn.eh_proj.weight") != std::string::npos) {
                throw std::runtime_error("nemochonk: MTP sidecar block tensor " + tn +
                                         " does not match base model trunk block_count " +
                                         std::to_string(base_cfg.n_layer));
            }
        }
        throw std::runtime_error("nemochonk: MTP sidecar GGUF has no recognized MTP tensors: " + mtp_path);
    }

    const std::string src_prefix = sidecar_blk ? blk_prefix : std::string("mtp.");
    const std::string up_name = (sidecar_blk ? blk_prefix : std::string("mtp.0.")) + "ffn_up_exps.weight";
    const auto up_it = sidecar.tensors.find(up_name);
    if (up_it == sidecar.tensors.end() || up_it->second.ne.size() < 3)
        throw std::runtime_error("nemochonk: MTP sidecar missing routed expert tensor " + up_name);
    const auto & up_t = up_it->second;
    if (up_t.ne[0] != uint64_t(base_cfg.moe_latent_dim) || up_t.ne[2] != uint64_t(base_cfg.n_expert) ||
        up_t.ne[1] == 0 || up_t.ne[1] > 262144u) {
        throw std::runtime_error("nemochonk: MTP sidecar expert shape mismatch on " + up_name);
    }
    const int mtp_ff_exp = int(up_t.ne[1]);

    // Stage mutations into a local copy so validation errors never leave `base` partially mutated.
    GgufFile staged = base;

    // Strip any pre-existing MTP tensors and FITQ A8 descriptors so -md cleanly overrides an embedded MTP head.
    for (auto it = staged.tensors.begin(); it != staged.tensors.end();) {
        if (it->first.rfind("mtp.", 0) == 0 || it->first.rfind(blk_prefix, 0) == 0) {
            it = staged.tensors.erase(it);
        } else {
            ++it;
        }
    }
    const std::string a8_blk_prefix = "tqllm.a8." + blk_prefix;
    for (auto it = staged.kv.begin(); it != staged.kv.end();) {
        if (it->first.rfind("tqllm.a8.mtp.", 0) == 0 || it->first.rfind(a8_blk_prefix, 0) == 0) {
            it = staged.kv.erase(it);
        } else {
            ++it;
        }
    }

    for (const auto & kv : sidecar.tensors) {
        if (kv.first.rfind(src_prefix, 0) != 0) continue;
        GgufTensor t = kv.second;
        if (t.file.empty() && !t.built()) t.file = sidecar.path;
        staged.tensors[kv.first] = std::move(t);
    }
    const std::string a8_src_prefix = "tqllm.a8." + src_prefix;
    for (const auto & kv : sidecar.kv) {
        if (kv.first.rfind(a8_src_prefix, 0) == 0) staged.kv[kv.first] = kv.second;
    }

    auto set_layer_arr = [&](const char * key, auto base_val_fn, double mtp_val) {
        std::vector<double> arr(size_t(base_cfg.n_layer) + (sidecar_blk ? 1u : 0u), 0.0);
        for (int i = 0; i < base_cfg.n_layer; ++i) arr[size_t(i)] = double(base_val_fn(base_cfg.layers[size_t(i)]));
        if (sidecar_blk) arr[size_t(base_cfg.n_layer)] = mtp_val;
        GgufValue v{};
        v.arr = std::move(arr);
        staged.kv[key] = std::move(v);
    };

    if (sidecar_blk) {
        staged.kv["nemochonk.block_count"].num = double(base_cfg.n_layer + 1);
        staged.kv["nemochonk.nextn_predict_layers"].num = 1.0;
        staged.kv.erase("nemochonk.mtp.layer_count");
        staged.kv.erase("nemochonk.mtp.expert_feed_forward_length");
    } else {
        staged.kv["nemochonk.block_count"].num = double(base_cfg.n_layer);
        staged.kv["nemochonk.nextn_predict_layers"].num = 0.0;
        staged.kv["nemochonk.mtp.layer_count"].num = 1.0;
        staged.kv["nemochonk.mtp.expert_feed_forward_length"].num = double(mtp_ff_exp);
    }
    set_layer_arr("nemochonk.attention.head_count_kv", [](const NemoChonkLayerCfg & l) { return l.n_kv_heads; }, 1.0);
    set_layer_arr("nemochonk.feed_forward_length", [](const NemoChonkLayerCfg & l) { return l.ff_dense; }, 0.0);
    set_layer_arr("nemochonk.expert_feed_forward_length", [](const NemoChonkLayerCfg & l) { return l.ff_exp; }, double(mtp_ff_exp));
    if (sidecar.has("nemochonk.mtp.depth")) {
        staged.kv["nemochonk.mtp.depth"].num = sidecar.num("nemochonk.mtp.depth");
    } else if (!staged.has("nemochonk.mtp.depth")) {
        staged.kv["nemochonk.mtp.depth"].num = 3.0;
    }

    const NemoChonkConfig merged = nemochonk_parse_config(staged);
    nemochonk_validate_schema(staged, merged);
    base = std::move(staged);
}

}  // namespace tqllm
