#pragma once
// Pure CUDA-free VRAM / host-RAM budget planner and multi-GPU layer split planner for NemoChonk.
#include "nemochonk_config.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace tqllm {

inline constexpr int kNemoChonkChunk = 1024;
inline constexpr int kNemoChonkLargeChunk = 512;  // caps per-rank activation scratch on wide models (Flash H=5632)

inline constexpr int nemochonk_default_chunk(int hidden) noexcept {
    return (hidden > 4096) ? kNemoChonkLargeChunk : kNemoChonkChunk;
}

struct NemoChonkVramPlan {
    uint64_t non_expert_bytes = 0;       // dense weights + norms + KV + indexer K + GDP states (excluding tok_embd if host)
    uint64_t tok_embd_bytes = 0;         // token_embd.weight
    uint64_t head_bytes = 0;             // output.weight (last rank only)
    uint64_t scratch_per_rank_bytes = 0; // activation scratch + dequant_half per rank
    uint64_t routed_expert_bytes = 0;    // total 100% routed experts across all trunk (+ optional MTP) MoE layers
    uint64_t mtp_expert_bytes = 0;       // MTP routed expert bytes (weighted 1.6x in split_costs to match setup_experts)
    uint64_t max_expert_slot_bytes = 0;  // single expert (up + down) bank bytes
    uint64_t kv_total_bytes = 0;         // BF16 K + BF16 V + BF16 indexer K across all attention layers
    uint64_t gdp_state_bytes = 0;        // FP32 recurrent S [H, D_k, D_v] + conv1d history across all GDP layers
    std::vector<uint64_t> layer_non_expert_bytes;
    std::vector<uint64_t> layer_expert_bytes;
};

inline uint64_t nemochonk_tensor_bytes_safe(const GgufFile & g, const std::string & name) {
    const auto it = g.tensors.find(name);
    return it == g.tensors.end() ? 0u : it->second.bytes;
}

// Runtime GPU bytes of a dense matrix (Q8_0 expands 34->36 B/32 weights as I8H: 1 int8 + 1 FP16 scale per 16).
inline uint64_t nemochonk_dense_vram_bytes(const GgufFile & g, const std::string & name,
                                           uint64_t * max_dequant_half_bytes = nullptr) {
    const auto it = g.tensors.find(name);
    if (it == g.tensors.end()) return 0u;
    const auto & t = it->second;
    uint64_t b = t.bytes;
    if (t.type == GGML_Q8_0) {
        b = (t.bytes / 34u) * 36u + (t.bytes % 34u);
    }
    if (max_dequant_half_bytes && t.type != GGML_F32 && t.type != GGML_BF16 && t.type != GGML_F16 &&
        t.ne.size() >= 2 && t.ne[0] > 0) {
        uint64_t elems = 1;
        for (uint64_t d : t.ne) elems *= d;
        *max_dequant_half_bytes = std::max(*max_dequant_half_bytes, elems * 2u);
    }
    return b;
}

inline NemoChonkVramPlan nemochonk_plan_vram(const GgufFile & g, const NemoChonkConfig & cfg, uint32_t context,
                                             bool with_mtp = false) {
    NemoChonkVramPlan plan;
    plan.layer_non_expert_bytes.assign(size_t(cfg.n_layer), 0);
    plan.layer_expert_bytes.assign(size_t(cfg.n_layer), 0);
    plan.tok_embd_bytes = nemochonk_tensor_bytes_safe(g, nemochonk_tensor_name(cfg, -1, NemoChonkRole::TokenEmbd));
    plan.head_bytes = nemochonk_dense_vram_bytes(g, nemochonk_tensor_name(cfg, -1, NemoChonkRole::Output));
    uint64_t max_dq_b = 0;

    const uint64_t kv_per_attn = uint64_t(context) *
                                 (uint64_t(cfg.n_kv_head) * uint64_t(cfg.head_dim) * 4u +  // K (BF16) + V (BF16)
                                  uint64_t(cfg.idx_head_dim) * 2u);                        // indexer K (BF16)
    const uint64_t state_per_gdp = uint64_t(cfg.gdp_n_head) * uint64_t(cfg.gdp_dk) * uint64_t(cfg.gdp_dv) * 4u +
                                   uint64_t(cfg.gdp_conv_k - 1) * uint64_t(cfg.gdp_conv_channels()) * 4u;

    for (int i = 0; i < cfg.n_layer; ++i) {
        const auto & lc = cfg.layers[size_t(i)];
        uint64_t dense = 0;
        auto add_r = [&](NemoChonkRole r) { dense += nemochonk_dense_vram_bytes(g, nemochonk_tensor_name(cfg, i, r), &max_dq_b); };
        add_r(NemoChonkRole::AttnNorm);
        add_r(NemoChonkRole::AttnQ);
        add_r(NemoChonkRole::AttnK);
        add_r(NemoChonkRole::AttnV);
        add_r(NemoChonkRole::AttnOut);
        if (lc.is_gdp) {
            add_r(NemoChonkRole::AttnGate);
            add_r(NemoChonkRole::SsmAlpha);
            add_r(NemoChonkRole::SsmBeta);
            add_r(NemoChonkRole::SsmNorm);
            dense += state_per_gdp;
            plan.gdp_state_bytes += state_per_gdp;
        } else {
            add_r(NemoChonkRole::IdxAttnQB);
            add_r(NemoChonkRole::IdxAttnK);
            add_r(NemoChonkRole::IdxProj);
            dense += kv_per_attn;
            plan.kv_total_bytes += kv_per_attn;
        }
        if (lc.has_dense_ffn) {
            add_r(NemoChonkRole::FfnUp);
            add_r(NemoChonkRole::FfnDown);
        } else if (lc.has_moe) {
            add_r(NemoChonkRole::FfnGateInp);
            add_r(NemoChonkRole::FfnLatentDown);
            add_r(NemoChonkRole::FfnLatentUp);
            if (cfg.n_expert_shared > 0) {
                add_r(NemoChonkRole::FfnUpShexp);
                add_r(NemoChonkRole::FfnDownShexp);
            }
            const uint64_t up_b = nemochonk_tensor_bytes_safe(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::FfnUpExps));
            const uint64_t dn_b = nemochonk_tensor_bytes_safe(g, nemochonk_tensor_name(cfg, i, NemoChonkRole::FfnDownExps));
            const uint64_t exp_b = up_b + dn_b;
            plan.layer_expert_bytes[size_t(i)] = exp_b;
            plan.routed_expert_bytes += exp_b;
            if (cfg.n_expert > 0) {
                plan.max_expert_slot_bytes = std::max(plan.max_expert_slot_bytes, exp_b / uint64_t(cfg.n_expert));
            }
        }
        plan.layer_non_expert_bytes[size_t(i)] = dense;
        plan.non_expert_bytes += dense;
    }
    const uint64_t C = std::min<uint64_t>(context, uint64_t(nemochonk_default_chunk(cfg.hidden)));
    if (with_mtp && cfg.has_mtp && cfg.n_layer > 0) {
        const size_t last = size_t(cfg.n_layer - 1);
        uint64_t mtp_dense = kv_per_attn;
        auto add_m = [&](NemoChonkRole r) { mtp_dense += nemochonk_dense_vram_bytes(g, nemochonk_mtp_tensor_name(cfg, r), &max_dq_b); };
        add_m(NemoChonkRole::MtpEnorm);
        add_m(NemoChonkRole::MtpHnorm);
        add_m(NemoChonkRole::MtpEhProj);
        add_m(NemoChonkRole::MtpFinalNorm);
        add_m(NemoChonkRole::AttnNorm);
        add_m(NemoChonkRole::AttnQ);
        add_m(NemoChonkRole::AttnK);
        add_m(NemoChonkRole::AttnV);
        add_m(NemoChonkRole::AttnOut);
        add_m(NemoChonkRole::IdxAttnQB);
        add_m(NemoChonkRole::IdxAttnK);
        add_m(NemoChonkRole::IdxProj);
        add_m(NemoChonkRole::FfnNorm);
        add_m(NemoChonkRole::FfnPreExpNorm);
        add_m(NemoChonkRole::FfnGateInp);
        add_m(NemoChonkRole::FfnLatentDown);
        add_m(NemoChonkRole::FfnLatentUp);
        if (cfg.n_expert_shared > 0) {
            add_m(NemoChonkRole::FfnUpShexp);
            add_m(NemoChonkRole::FfnDownShexp);
        }
        // MTP activation scratch (5 * chunk * H + 10 * H floats)
        const uint64_t mtp_scratch = (5u * C + 10u) * uint64_t(cfg.hidden) * 4u;
        mtp_dense += mtp_scratch;
        const uint64_t up_b = nemochonk_tensor_bytes_safe(g, nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnUpExps));
        const uint64_t dn_b = nemochonk_tensor_bytes_safe(g, nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnDownExps));
        const uint64_t exp_b = up_b + dn_b;
        plan.layer_non_expert_bytes[last] += mtp_dense;
        plan.non_expert_bytes += mtp_dense;
        plan.kv_total_bytes += kv_per_attn;
        plan.layer_expert_bytes[last] += exp_b;
        plan.mtp_expert_bytes = exp_b;
        plan.routed_expert_bytes += exp_b;
        if (cfg.n_expert > 0) {
            plan.max_expert_slot_bytes = std::max(plan.max_expert_slot_bytes, exp_b / uint64_t(cfg.n_expert));
        }
    }
    // Per-rank activation scratch + dequant_half + transient scratch estimate (used for split fixed overhead).
    const uint64_t H = uint64_t(cfg.hidden);
    const uint64_t L = uint64_t(cfg.moe_latent_dim);
    const uint64_t K = uint64_t(std::max(1, cfg.n_expert_used));
    const uint64_t F_max = uint64_t(std::max({1, cfg.ff_dense_default, cfg.ff_exp_default}));
    const uint64_t qd_gdp = uint64_t(cfg.gdp_n_head) * uint64_t(cfg.gdp_dk);
    const uint64_t gdp_fused_w = qd_gdp + uint64_t(cfg.gdp_r) * (qd_gdp + uint64_t(cfg.gdp_inner)) +
                                 uint64_t(cfg.gdp_inner) + uint64_t(cfg.gdp_n_head) * uint64_t(1 + cfg.gdp_r);
    const uint64_t gdp_scr = C * (2u * (qd_gdp + uint64_t(cfg.gdp_r) * (qd_gdp + uint64_t(cfg.gdp_inner))) +
                                  2u * uint64_t(cfg.gdp_inner) + uint64_t(cfg.gdp_n_head) * uint64_t(1 + cfg.gdp_r)) * 4u;
    const uint64_t dsa_scr = C * (2u * uint64_t(cfg.n_head) * uint64_t(cfg.head_dim) +
                                  2u * uint64_t(cfg.head_dim) + H +
                                  uint64_t(cfg.idx_n_head + 2) * uint64_t(cfg.idx_head_dim)) * 4u;
    const uint64_t idx_scr = std::min<uint64_t>(C, 32u) * uint64_t(context) * 4u;
    const uint64_t layer_union = std::max({C * F_max * 4u, C * gdp_fused_w * 4u,
                                           C * K * uint64_t(std::max(1, cfg.ff_exp_default)) * 2u});
    const uint64_t core_scr = C * (8u * H + 2u * L + uint64_t(cfg.n_expert) + K) * 4u +
                              C * K * L * 2u + C * std::max(2u * H, F_max) * 4u;
    plan.scratch_per_rank_bytes = core_scr + gdp_scr + dsa_scr + idx_scr + layer_union + max_dq_b;
    return plan;
}

// Per-layer split weights for `--split layer`: balances dense + KV + proportional expert share across ranks.
inline std::vector<uint64_t> nemochonk_split_costs(const NemoChonkVramPlan & plan, uint64_t total_free_budget = 0) {
    const size_t n_layer = plan.layer_non_expert_bytes.size();
    const uint64_t fixed = plan.non_expert_bytes;
    double exp_frac = 1.0;
    if (total_free_budget > fixed && plan.routed_expert_bytes > 0) {
        exp_frac = std::clamp(double(total_free_budget - fixed) / double(plan.routed_expert_bytes), 0.15, 1.0);
    } else if (total_free_budget > 0 && total_free_budget <= fixed) {
        exp_frac = 0.15;
    }
    std::vector<uint64_t> costs(n_layer, 1u);
    for (size_t i = 0; i < n_layer; ++i) {
        double exp_share = double(plan.layer_expert_bytes[i]) * exp_frac;
        if (i + 1 == n_layer && plan.mtp_expert_bytes > 0) {
            const double trunk_b = double(plan.layer_expert_bytes[i] - plan.mtp_expert_bytes);
            exp_share = trunk_b * exp_frac + double(plan.mtp_expert_bytes) * std::min(1.0, exp_frac * 1.6);
        }
        const uint64_t c = plan.layer_non_expert_bytes[i] + uint64_t(exp_share);
        costs[i] = std::max<uint64_t>(c, 1u);
    }
    return costs;
}

}  // namespace tqllm
