#include "ds41_dspark_config.hpp"
#include "ds41_plan.hpp"

#include "cpu_kquant.hpp"
#include "cpu_x3.hpp"
#include "debug.hpp"
#include "hf_folder.hpp"
#include "host_tier_cpu_exec.hpp"
#include "moe_cpu_link.hpp"
#include "x3_record.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <filesystem>
#include <limits>
#include <stdexcept>

namespace tqllm {
namespace {

int checked_int(double v, const char * name, int lo = INT_MIN, int hi = INT_MAX) {
    if (!std::isfinite(v) || std::floor(v) != v || v < double(lo) || v > double(hi))
        throw std::runtime_error(std::string("deepseek41 dspark: invalid integer metadata ") + name);
    return int(v);
}

float checked_float(double v, const char * name, bool positive) {
    if (!std::isfinite(v) || (positive && v <= 0.0) || !std::isfinite(float(v)) || (positive && float(v) <= 0.0f))
        throw std::runtime_error(std::string("deepseek41 dspark: invalid float metadata ") + name);
    return float(v);
}

void require_tensor_shape(const GgufFile & g, const std::string & name, std::initializer_list<uint64_t> dims) {
    const auto it = g.tensors.find(name);
    if (it == g.tensors.end()) throw std::runtime_error("deepseek41 dspark: missing tensor " + name);
    const auto & ne = it->second.ne;
    if (ne.size() != dims.size()) throw std::runtime_error("deepseek41 dspark: bad rank for " + name);
    size_t i = 0;
    for (uint64_t d : dims) {
        if (ne[i] != d) throw std::runtime_error("deepseek41 dspark: bad shape for " + name);
        ++i;
    }
}

bool read_int_in(const GgufFile & g, const char * k, int lo, int hi, int & out) {
    if (!g.has(k)) return false;
    const double v = g.num(k);
    if (!std::isfinite(v) || std::floor(v) != v || v < double(lo) || v > double(hi)) return false;
    out = int(v);
    return true;
}

}  // namespace

GgufFile ds41_open_dspark(const std::string & path) {
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) return hf_open_ds41_dspark(path);
    return gguf_open(path);
}

bool ds41_dspark_cpu_x3_supported(const GgufFile & g) {
    // Honour explicit debug disable (TQLLM_DEBUG=moe_cpu_threads:0) consistently in both planner and loader.
    if (debug_on("moe_cpu_threads") && debug_int("moe_cpu_threads") <= 0) return false;
    int n_layer = 0, hidden = 0, ff_exp = 0, n_experts = 0, n_used = 0, block_size = 0;
    if (!read_int_in(g, "dflash.block_count", 1, 64, n_layer)) return false;
    if (!read_int_in(g, "dflash.embedding_length", 1, cpu::kMoeCpuMaxHidden, hidden)) return false;
    const char * ff_key = g.has("dflash.expert_feed_forward_length")
                              ? "dflash.expert_feed_forward_length"
                              : "dflash.feed_forward_length";
    if (!read_int_in(g, ff_key, 1, cpu::kMoeCpuMaxFf, ff_exp)) return false;
    if (!read_int_in(g, "dflash.expert_count", 1, 1024, n_experts)) return false;
    if (!read_int_in(g, "dflash.expert_used_count", 1, std::min(64, n_experts), n_used)) return false;
    if (!read_int_in(g, "dflash.block_size", 2, std::min(kDs41VerifyMax - 1, HostTierCpuExec::kMaxTokens), block_size))
        return false;
    if ((hidden % 128) != 0 || (ff_exp % 128) != 0) return false;
    if (int64_t(block_size) * int64_t(n_used) > int64_t(HostTierCpuExec::kMaxAssign)) return false;

    for (int l = 0; l < n_layer; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const auto ig = g.tensors.find(p + "ffn_gate_exps.weight");
        const auto iu = g.tensors.find(p + "ffn_up_exps.weight");
        const auto id = g.tensors.find(p + "ffn_down_exps.weight");
        if (ig == g.tensors.end() || iu == g.tensors.end() || id == g.tensors.end()) return false;
        const auto check_x3 = [&](const GgufTensor & t, int rows, int cols) {
            if (t.type != GGML_X3 || !t.uniform_slices || !t.read_slice_body) return false;
            if ((t.bytes % uint64_t(n_experts)) != 0) return false;
            const uint64_t slice_b = t.bytes / uint64_t(n_experts);
            if (slice_b <= sizeof(X3Record)) return false;
            return cpu::x3_body_kh(rows, cols, size_t(slice_b - sizeof(X3Record))) > 0;
        };
        if (!check_x3(ig->second, ff_exp, hidden) || !check_x3(iu->second, ff_exp, hidden) ||
            !check_x3(id->second, hidden, ff_exp))
            return false;
    }
    return true;
}

bool ds41_dspark_cpu_offload_supported(const GgufFile & g) {
    if (ds41_dspark_cpu_x3_supported(g)) return true;
    // Honour explicit debug disable (TQLLM_DEBUG=moe_cpu_threads:0) consistently in both planner and loader.
    if (debug_on("moe_cpu_threads") && debug_int("moe_cpu_threads") <= 0) return false;
    int n_layer = 0, hidden = 0, ff_exp = 0, n_experts = 0, n_used = 0, block_size = 0;
    if (!read_int_in(g, "dflash.block_count", 1, 64, n_layer)) return false;
    if (!read_int_in(g, "dflash.embedding_length", 1, cpu::kMoeCpuMaxHidden, hidden)) return false;
    const char * ff_key = g.has("dflash.expert_feed_forward_length")
                              ? "dflash.expert_feed_forward_length"
                              : "dflash.feed_forward_length";
    if (!read_int_in(g, ff_key, 1, cpu::kMoeCpuMaxFf, ff_exp)) return false;
    if (!read_int_in(g, "dflash.expert_count", 1, 1024, n_experts)) return false;
    if (!read_int_in(g, "dflash.expert_used_count", 1, std::min(64, n_experts), n_used)) return false;
    if (!read_int_in(g, "dflash.block_size", 2, std::min(kDs41VerifyMax - 1, MoeCpuReq::kMaxTokens), block_size))
        return false;
    if ((hidden % 32) != 0 || (ff_exp % 32) != 0) return false;
    if (int64_t(block_size) * int64_t(n_used) > int64_t(MoeCpuReq::kMaxAssign)) return false;

    for (int l = 0; l < n_layer; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const auto ig = g.tensors.find(p + "ffn_gate_exps.weight");
        const auto iu = g.tensors.find(p + "ffn_up_exps.weight");
        const auto id = g.tensors.find(p + "ffn_down_exps.weight");
        if (ig == g.tensors.end() || iu == g.tensors.end() || id == g.tensors.end()) return false;
        const auto & tg = ig->second;
        const auto & tu = iu->second;
        const auto & td = id->second;
        if (!cpu::kq_gguf_supported(tg.type) || !cpu::kq_gguf_supported(tu.type) || !cpu::kq_gguf_supported(td.type))
            return false;
        const int64_t rg = cpu::kq_gguf_row_bytes(tg.type, hidden);
        const int64_t ru = cpu::kq_gguf_row_bytes(tu.type, hidden);
        const int64_t rd = cpu::kq_gguf_row_bytes(td.type, ff_exp);
        if (rg <= 0 || ru != rg || rd <= 0 || cpu::kq_act_block(tg.type) != cpu::kq_act_block(tu.type))
            return false;
        const uint64_t exp_gu = uint64_t(rg) * uint64_t(ff_exp) * uint64_t(n_experts);
        const uint64_t exp_dn = uint64_t(rd) * uint64_t(hidden) * uint64_t(n_experts);
        if (tg.bytes != exp_gu || tu.bytes != exp_gu || td.bytes != exp_dn) return false;
    }
    return true;
}

Ds41DsparkSplitInfo ds41_dspark_split_info(const GgufFile & g) {
    Ds41DsparkSplitInfo info;
    size_t total = 0;
    size_t routed = 0;
    constexpr size_t kHeadroom = size_t(192) << 20;
    for (const auto & [name, t] : g.tensors) {
        if (t.bytes > std::numeric_limits<size_t>::max() - kHeadroom - total)
            throw std::runtime_error("deepseek41 dspark: tensor byte size overflow");
        total += size_t(t.bytes);
        if (name.find("_exps.weight") != std::string::npos) {
            routed += size_t(t.bytes);
            if (std::find(info.routed_expert_types.begin(), info.routed_expert_types.end(), t.type) ==
                info.routed_expert_types.end())
                info.routed_expert_types.push_back(t.type);
        }
    }
    // Headroom for context KV rings, block scratch, and alignment padding.
    info.vram_bytes = total + kHeadroom;
    info.routed_expert_bytes = routed;
    info.cpu_offload_supported = routed > 0 && ds41_dspark_cpu_offload_supported(g);
    const auto tl_it = g.kv.find("dflash.target_layers");
    if (tl_it != g.kv.end() && !tl_it->second.arr.empty()) {
        int mn = checked_int(tl_it->second.arr.front(), "dflash.target_layers", 0, INT_MAX);
        for (double v : tl_it->second.arr)
            mn = std::min(mn, checked_int(v, "dflash.target_layers", 0, INT_MAX));
        info.min_target_layer = mn;
    }
    return info;
}

Ds41DsparkSplitInfo ds41_dspark_split_info(const std::string & path) {
    return ds41_dspark_split_info(ds41_open_dspark(path));
}

Ds41DsparkConfig ds41_parse_dspark_config(const GgufFile & g, const Ds41Config & target) {
    const std::string arch = g.str("general.architecture");
    if (arch != "dflash")
        throw std::runtime_error("deepseek41 dspark: expected general.architecture == 'dflash', got '" + arch + "'");
    auto req_i = [&](const char * k, int lo = 1, int hi = INT_MAX) {
        if (!g.has(k)) throw std::runtime_error(std::string("deepseek41 dspark: missing metadata key ") + k);
        return checked_int(g.num(k), k, lo, hi);
    };
    auto opt_i = [&](const char * k, int fallback, int lo, int hi) {
        return g.has(k) ? checked_int(g.num(k), k, lo, hi) : fallback;
    };
    auto req_f = [&](const char * k, bool positive = true) {
        if (!g.has(k)) throw std::runtime_error(std::string("deepseek41 dspark: missing metadata key ") + k);
        return checked_float(g.num(k), k, positive);
    };
    auto opt_f = [&](const char * k, float fallback, bool positive = true) {
        return g.has(k) ? checked_float(g.num(k), k, positive) : fallback;
    };

    const int max_win = INT_MAX - std::max(kDs41VerifyMax + 16, kDs41PrefixSlack);
    Ds41DsparkConfig c;
    c.n_layer = req_i("dflash.block_count", 1, 64);
    c.hidden = req_i("dflash.embedding_length", 1, INT_MAX);
    c.ff_exp = g.has("dflash.expert_feed_forward_length")
                   ? req_i("dflash.expert_feed_forward_length", 1, INT_MAX)
                   : req_i("dflash.feed_forward_length", 1, INT_MAX);
    c.n_heads = req_i("dflash.attention.head_count", 1, INT_MAX);
    c.head_dim = req_i("dflash.attention.key_length", 1, INT_MAX);
    c.rope_dim = req_i("dflash.rope.dimension_count", 0, c.head_dim);
    c.q_lora_rank = req_i("dflash.attention.q_lora_rank", 1, INT_MAX);
    c.o_groups = req_i("dflash.attention.output_group_count", 1, INT_MAX);
    c.o_lora_rank = req_i("dflash.attention.output_lora_rank", 1, INT_MAX);
    c.sliding_window = req_i("dflash.attention.sliding_window", 1, max_win);
    c.rope_theta = req_f("dflash.rope.freq_base", true);
    c.rms_eps = req_f("dflash.attention.layer_norm_rms_epsilon", true);

    c.hc_mult = opt_i("dflash.hyper_connection.count", 4, 1, 16);
    c.hc_sinkhorn_iters = opt_i("dflash.hyper_connection.sinkhorn_iterations", 20, 1, 256);
    c.hc_eps = opt_f("dflash.hyper_connection.epsilon", 1e-6f, true);
    c.hc_single_pass = g.num("dflash.hyper_connection.single_pass", 1.0) != 0.0;

    c.n_experts = req_i("dflash.expert_count", 1, 1024);
    c.n_experts_used = req_i("dflash.expert_used_count", 1, std::min(64, c.n_experts));
    c.n_expert_shared = opt_i("dflash.expert_shared_count", 1, 0, 64);
    c.expert_weights_scale = opt_f("dflash.expert_weights_scale", 1.5f, true);
    c.expert_weights_norm = g.num("dflash.expert_weights_norm", 1.0) != 0.0;

    c.block_size = req_i("dflash.block_size", 2, kDs41VerifyMax - 1);
    const double mask_d = g.num("tokenizer.ggml.mask_token_id", 128799);
    if (!std::isfinite(mask_d) || mask_d < 0.0 || mask_d > double(UINT32_MAX) || std::floor(mask_d) != mask_d)
        throw std::runtime_error("deepseek41 dspark: invalid mask_token_id");
    c.noise_token_id = uint32_t(mask_d);
    c.sample_from_anchor = g.num("dflash.sample_from_anchor", 1.0) != 0.0;
    c.has_confidence_head = g.num("dflash.has_confidence_head", 0.0) != 0.0 && g.tensors.count("conf_proj.weight") != 0;

    if (target.n_layer <= 0)
        throw std::runtime_error("deepseek41 dspark: invalid target layer count");
    const auto tl_it = g.kv.find("dflash.target_layers");
    if (tl_it == g.kv.end() || tl_it->second.arr.empty())
        throw std::runtime_error("deepseek41 dspark: missing dflash.target_layers");
    c.target_layers.reserve(tl_it->second.arr.size());
    for (double v : tl_it->second.arr)
        c.target_layers.push_back(checked_int(v, "dflash.target_layers", 0, target.n_layer - 1));
    {
        auto sorted_tl = c.target_layers;
        std::sort(sorted_tl.begin(), sorted_tl.end());
        if (std::adjacent_find(sorted_tl.begin(), sorted_tl.end()) != sorted_tl.end())
            throw std::runtime_error("deepseek41 dspark: duplicate target_layers");
    }

    auto clamp_vec = [&](const char * k) {
        const auto it = g.kv.find(k);
        if (it != g.kv.end() && int(it->second.arr.size()) == c.n_layer) {
            std::vector<float> out;
            out.reserve(it->second.arr.size());
            for (double v : it->second.arr) out.push_back(checked_float(v, k, true));
            return out;
        }
        return std::vector<float>(size_t(c.n_layer), 10.0f);
    };
    c.swiglu_clamp_exp = clamp_vec("dflash.swiglu_clamp_exp");
    c.swiglu_clamp_shexp = clamp_vec("dflash.swiglu_clamp_shexp");

    const auto mw1 = g.tensors.find("markov_w1.weight");
    if (mw1 == g.tensors.end() || mw1->second.ne.size() != 2 ||
        mw1->second.ne[0] == 0 || mw1->second.ne[0] > uint64_t(INT_MAX) ||
        mw1->second.ne[1] == 0 || mw1->second.ne[1] > uint64_t(INT_MAX))
        throw std::runtime_error("deepseek41 dspark: missing or invalid markov_w1.weight");
    c.markov_rank = int(mw1->second.ne[0]);
    c.vocab = int(mw1->second.ne[1]);

    if (c.hidden != target.hidden || c.vocab != target.vocab || c.n_heads != target.n_heads ||
        c.head_dim != target.head_dim || c.rope_dim != target.rope_dim || c.o_groups != target.o_groups ||
        c.o_lora_rank != target.o_lora_rank || c.hc_mult != target.hc_mult)
        throw std::runtime_error("deepseek41 dspark: geometry does not match target DeepSeek-V4.1 model");
    if (c.noise_token_id >= uint32_t(c.vocab))
        throw std::runtime_error("deepseek41 dspark: mask_token_id out of vocab range");
    if (int64_t(c.n_heads) * int64_t(c.head_dim) > INT_MAX ||
        (int64_t(c.n_heads) * int64_t(c.head_dim)) % int64_t(c.o_groups) != 0 ||
        int64_t(c.o_groups) * int64_t(c.o_lora_rank) > INT_MAX ||
        int64_t(c.ff_exp) * int64_t(c.n_experts) > INT_MAX ||
        int64_t(c.hidden) * int64_t(c.n_experts) > INT_MAX ||
        int64_t(c.ff_exp) * int64_t(std::max(1, c.n_expert_shared)) > INT_MAX ||
        int64_t(c.target_layers.size()) * int64_t(c.hidden) > INT_MAX)
        throw std::runtime_error("deepseek41 dspark: tensor dimension exceeds 32-bit kernel bounds");
    return c;
}

void ds41_validate_dspark_schema(const GgufFile & g, const Ds41DsparkConfig & c) {
    const uint64_t H = uint64_t(c.hidden), F = uint64_t(c.ff_exp), D = uint64_t(c.head_dim);
    const uint64_t nh = uint64_t(c.n_heads), qr = uint64_t(c.q_lora_rank);
    const uint64_t og = uint64_t(c.o_groups), orank = uint64_t(c.o_lora_rank);
    const uint64_t E = uint64_t(c.n_experts), hc = uint64_t(c.hc_mult);
    const uint64_t hc_dim = hc * H, hc_mix = (2 + hc) * hc;
    const uint64_t n_taps = uint64_t(c.target_layers.size());

    require_tensor_shape(g, "fc.weight", {n_taps * H, H});
    require_tensor_shape(g, "enc.output_norm.weight", {H});
    require_tensor_shape(g, "output_norm.weight", {H});
    require_tensor_shape(g, "markov_w1.weight", {uint64_t(c.markov_rank), uint64_t(c.vocab)});
    require_tensor_shape(g, "markov_w2.weight", {uint64_t(c.markov_rank), uint64_t(c.vocab)});
    if (c.has_confidence_head)
        require_tensor_shape(g, "conf_proj.weight", {H + uint64_t(c.markov_rank), 1u});

    for (int l = 0; l < c.n_layer; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        require_tensor_shape(g, p + "attn_norm.weight", {H});
        require_tensor_shape(g, p + "ffn_norm.weight", {H});
        require_tensor_shape(g, p + "attn_q_a.weight", {H, qr});
        require_tensor_shape(g, p + "attn_q_a_norm.weight", {qr});
        require_tensor_shape(g, p + "attn_q_b.weight", {qr, nh * D});
        require_tensor_shape(g, p + "attn_kv.weight", {H, D});
        require_tensor_shape(g, p + "attn_kv_a_norm.weight", {D});
        require_tensor_shape(g, p + "attn_sinks.weight", {nh});
        if (g.tensors.count(p + "attn_output_a.slice.0.weight")) {
            for (int gr = 0; gr < c.o_groups; ++gr)
                require_tensor_shape(g, p + "attn_output_a.slice." + std::to_string(gr) + ".weight",
                                     {(nh * D) / og, orank});
        } else {
            require_tensor_shape(g, p + "attn_output_a.weight", {(nh * D) / og, og * orank});
        }
        require_tensor_shape(g, p + "attn_output_b.weight", {og * orank, H});
        require_tensor_shape(g, p + "hc_attn_fn.weight", {hc_dim, hc_mix});
        require_tensor_shape(g, p + "hc_attn_base.weight", {hc_mix});
        require_tensor_shape(g, p + "hc_attn_scale.weight", {3u});
        require_tensor_shape(g, p + "hc_ffn_fn.weight", {hc_dim, hc_mix});
        require_tensor_shape(g, p + "hc_ffn_base.weight", {hc_mix});
        require_tensor_shape(g, p + "hc_ffn_scale.weight", {3u});
        require_tensor_shape(g, p + "ffn_gate_inp.weight", {H, E});
        require_tensor_shape(g, p + "exp_probs_b.bias", {E});
        if (c.n_expert_shared) {
            require_tensor_shape(g, p + "ffn_gate_shexp.weight", {H, F * uint64_t(c.n_expert_shared)});
            require_tensor_shape(g, p + "ffn_up_shexp.weight", {H, F * uint64_t(c.n_expert_shared)});
            require_tensor_shape(g, p + "ffn_down_shexp.weight", {F * uint64_t(c.n_expert_shared), H});
        }
        require_tensor_shape(g, p + "ffn_gate_exps.weight", {H, F, E});
        require_tensor_shape(g, p + "ffn_up_exps.weight", {H, F, E});
        require_tensor_shape(g, p + "ffn_down_exps.weight", {F, H, E});
    }
}

}  // namespace tqllm
