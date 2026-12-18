#pragma once
// Pure CUDA-free VRAM / host-RAM budget planner and multi-GPU layer split planner for NemoChonk.
#include "nemochonk_config.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace tqllm {

inline constexpr int kNemoChonkChunk = 1024;
inline constexpr int kNemoChonkIdleDrainMs = 250;  // drain_idle refill time budget between requests (matches DS41)

struct NemoChonkVramPlan {
    uint64_t non_expert_bytes = 0;       // dense weights + norms + KV + indexer K + GDP states (excluding tok_embd if host)
    uint64_t tok_embd_bytes = 0;         // token_embd.weight
    uint64_t head_bytes = 0;             // output.weight (last rank only)
    uint64_t routed_expert_bytes = 0;    // total 100% routed experts across all trunk (+ optional MTP) MoE layers
    uint64_t mtp_expert_bytes = 0;       // MTP routed expert bytes (weighted 1.6x in split_costs to match setup_experts)
    uint64_t max_expert_slot_bytes = 0;  // single expert (up + down) bank bytes
    uint64_t kv_total_bytes = 0;         // BF16 K + BF16 V + FP32 indexer K across all attention layers
    uint64_t gdp_state_bytes = 0;        // FP32 recurrent S [H, D_k, D_v] + conv1d history across all GDP layers
    std::vector<uint64_t> layer_non_expert_bytes;
    std::vector<uint64_t> layer_expert_bytes;
};

inline uint64_t nemochonk_tensor_bytes_safe(const GgufFile & g, const std::string & name) {
    const auto it = g.tensors.find(name);
    return it == g.tensors.end() ? 0u : it->second.bytes;
}

inline NemoChonkVramPlan nemochonk_plan_vram(const GgufFile & g, const NemoChonkConfig & cfg, uint32_t context,
                                             bool with_mtp = false) {
    NemoChonkVramPlan plan;
    plan.layer_non_expert_bytes.assign(size_t(cfg.n_layer), 0);
    plan.layer_expert_bytes.assign(size_t(cfg.n_layer), 0);
    plan.tok_embd_bytes = nemochonk_tensor_bytes_safe(g, nemochonk_tensor_name(cfg, -1, NemoChonkRole::TokenEmbd));
    plan.head_bytes = nemochonk_tensor_bytes_safe(g, nemochonk_tensor_name(cfg, -1, NemoChonkRole::Output));

    const uint64_t kv_per_attn = uint64_t(context) *
                                 (uint64_t(cfg.n_kv_head) * uint64_t(cfg.head_dim) * 4u +  // K (BF16) + V (BF16)
                                  uint64_t(cfg.idx_head_dim) * 2u);                        // indexer K (BF16)
    const uint64_t state_per_gdp = uint64_t(cfg.gdp_n_head) * uint64_t(cfg.gdp_dk) * uint64_t(cfg.gdp_dv) * 4u +
                                   uint64_t(cfg.gdp_conv_k - 1) * uint64_t(cfg.gdp_conv_channels()) * 4u;

    for (int i = 0; i < cfg.n_layer; ++i) {
        const auto & lc = cfg.layers[size_t(i)];
        uint64_t dense = 0;
        auto add_r = [&](NemoChonkRole r) { dense += nemochonk_tensor_bytes_safe(g, nemochonk_tensor_name(cfg, i, r)); };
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
    if (with_mtp && cfg.has_mtp && cfg.n_layer > 0) {
        const size_t last = size_t(cfg.n_layer - 1);
        uint64_t mtp_dense = kv_per_attn;
        auto add_m = [&](NemoChonkRole r) { mtp_dense += nemochonk_tensor_bytes_safe(g, nemochonk_mtp_tensor_name(cfg, r)); };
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
        const uint64_t mtp_scratch = (5u * std::min<uint64_t>(context, uint64_t(kNemoChonkChunk)) + 10u) * uint64_t(cfg.hidden) * 4u;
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

// Maximum concurrent CPU-lane assignments staged per prefill chunk, derived from chunk * K
// (at least one full small-batch CPU wave `min(chunk, cpu_small_max) * K`, and ~20% of a full prefill chunk).
inline size_t nemochonk_cpu_pf_max_asg(int chunk, int n_expert_used, int cpu_small_max) {
    if (chunk <= 0 || n_expert_used <= 0) return 0;
    const size_t small_asg = size_t(std::min(chunk, std::max(1, cpu_small_max))) * size_t(n_expert_used);
    const size_t chunk_asg = size_t(chunk) * size_t(n_expert_used);
    return std::max(small_asg, chunk_asg / 5u);
}

// Double-buffered (2 * half) transient GPU scratch slots sized from top-K and spare VRAM after mandatory
// expert banks: caps scratch at <= 10% of spare VRAM so transient scratch never starves the bank on tight GPUs,
// stepping down by 2 (down to 0 if even 2 slots do not fit).
inline int nemochonk_transient_scratch_slots(size_t spare_vram, size_t max_slot_bytes,
                                             size_t padding_bytes, int n_expert, int n_expert_used) {
    if (max_slot_bytes == 0 || n_expert < 2 || n_expert_used <= 0) return 0;
    const size_t cap = spare_vram / 10u;
    if (cap <= padding_bytes) return 0;
    const int max_half = std::min(n_expert / 2, std::clamp(n_expert_used, 2, 8));
    for (int half = max_half; half >= 1; --half) {
        const size_t slots = size_t(half) * 2u;
        if (slots <= (cap - padding_bytes) / max_slot_bytes) return int(slots);
    }
    return 0;
}

// Byte budget per drain_idle() drip step (~10 ms of calibrated PCIe H2D, or conservative 2 GB/s fallback
// when refilling directly from storage/page-cache without a host tier), always >= one full expert slot.
inline size_t nemochonk_idle_drip_batch_bytes(size_t max_slot_bytes, double pcie_gbps,
                                              bool has_host_tier = true) {
    if (max_slot_bytes == 0) return 0;
    const double eff_gbps = has_host_tier
        ? std::clamp(pcie_gbps > 0.0 ? pcie_gbps : 12.0, 4.0, 128.0)
        : 2.0;
    const size_t target = size_t(eff_gbps * 10.0e6);  // GB/s * 10 ms = bytes
    const size_t clamped = std::clamp(target, size_t(16) << 20, size_t(256) << 20);
    return std::max(max_slot_bytes, clamped);
}

}  // namespace tqllm
