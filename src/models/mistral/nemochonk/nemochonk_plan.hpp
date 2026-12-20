#pragma once
// Pure CUDA-free VRAM / host-RAM budget planner and multi-GPU layer split planner for NemoChonk.
#include "nemochonk_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace tqllm {

inline constexpr int kNemoChonkChunk = 1024;
inline constexpr int kNemoChonkLargeChunk = 512;  // caps per-rank activation scratch on wide models (Flash H=5632)
inline constexpr int kNemoChonkLazyKvInitRows = 16384;  // initial VMM-mapped KV rows when capacity > 16K
inline constexpr int kNemoChonkLazyKvStepRows = 16384;  // VMM KV growth quantum above initial rows
inline constexpr int kNemoChonkIdleDrainMs = 250;  // drain_idle refill time budget between requests (matches DS41)

inline constexpr int nemochonk_default_chunk(int hidden) noexcept {
    return (hidden > 4096) ? kNemoChonkLargeChunk : kNemoChonkChunk;
}

struct NemoChonkVramPlan {
    uint64_t non_expert_bytes = 0;       // dense weights + norms + KV + indexer K + GDP states (excluding tok_embd if host)
    uint64_t tok_embd_bytes = 0;         // token_embd.weight
    uint64_t head_bytes = 0;             // output.weight (last rank only)
    uint64_t scratch_per_rank_bytes = 0; // activation scratch + dequant_half per rank
    uint64_t routed_expert_bytes = 0;    // total 100% routed experts across all trunk (+ optional MTP) MoE layers
    uint64_t mtp_expert_bytes = 0;       // MTP routed expert bytes (weighted 1.6x or 3.4x under NVMe spill to match setup_experts)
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

// Runtime GPU bytes of a dense matrix:
// - Q8_0 loads as compact Q8E (34 B/32) when cols % 64 == 0, else expands 34->36 B/32 as I8H.
// - IQ4_NL loads as native IQ4L (18 B/32) when cols % 128 == 0, else expands 18->36 B/32 via Q8_0/I8H.
// - Q6_K repacks 210 B/256 into 192 B codes + 20 B padded aux = 212 B/256 (K6 / K6T).
inline uint64_t nemochonk_dense_vram_bytes(const GgufFile & g, const std::string & name,
                                           uint64_t * max_dequant_half_bytes = nullptr,
                                           bool * any_bf16 = nullptr,
                                           uint64_t * max_i8_w_bytes = nullptr,
                                           bool * need_i8_slab = nullptr) {
    const auto it = g.tensors.find(name);
    if (it == g.tensors.end()) return 0u;
    const auto & t = it->second;
    uint64_t b = t.bytes;
    if (t.type == GGML_Q8_0 && (t.ne.empty() || (t.ne[0] % 64u) != 0u)) {
        b = (t.bytes / 34u) * 36u + (t.bytes % 34u);
    } else if (t.type == GGML_IQ4_NL && (t.ne.empty() || (t.ne[0] % 128u) != 0u)) {
        b = (t.bytes / 18u) * 36u + (t.bytes % 18u);
    } else if (t.type == GGML_Q6_K) {
        b = (t.bytes / 210u) * 212u + (t.bytes % 210u);
    }
    if (any_bf16 && t.type == GGML_BF16 && t.ne.size() >= 2) *any_bf16 = true;
    const bool is_float = (t.type == GGML_F32 || t.type == GGML_BF16 || t.type == GGML_F16);
    if (!is_float && t.ne.size() >= 2 && t.ne[0] > 0) {
        uint64_t elems = 1;
        for (uint64_t d : t.ne) elems *= d;
        const bool direct_i8 = (t.type == GGML_X3 || t.type == GGML_IQ4_XS);
        if (max_i8_w_bytes) {
            *max_i8_w_bytes = std::max(*max_i8_w_bytes, elems);
            if (need_i8_slab && !direct_i8) *need_i8_slab = true;
        }
        // Permanent dequant_half is omitted when dense projections have native fused GEMM (Q8_0/IQ4_NL/Q6_K)
        // or run via INT8 prefill (EXL3 aliases w8_ for FP16 slabs when INT8 is enabled).
        const bool needs_perm_dq =
            (t.type != GGML_Q8_0 && t.type != GGML_IQ4_NL && t.type != GGML_Q6_K) &&
            !(max_i8_w_bytes && t.type == GGML_X3);
        if (max_dequant_half_bytes && needs_perm_dq) {
            *max_dequant_half_bytes = std::max(*max_dequant_half_bytes, elems * 2u);
        }
    }
    return b;
}

inline NemoChonkVramPlan nemochonk_plan_vram(const GgufFile & g, const NemoChonkConfig & cfg, uint32_t context,
                                             bool with_mtp = false, bool use_prefill_int8 = false) {
    NemoChonkVramPlan plan;
    plan.layer_non_expert_bytes.assign(size_t(cfg.n_layer), 0);
    plan.layer_expert_bytes.assign(size_t(cfg.n_layer), 0);
    plan.tok_embd_bytes = nemochonk_tensor_bytes_safe(g, nemochonk_tensor_name(cfg, -1, NemoChonkRole::TokenEmbd));
    bool any_bf16_dense = false;
    plan.head_bytes = nemochonk_dense_vram_bytes(g, nemochonk_tensor_name(cfg, -1, NemoChonkRole::Output),
                                                 nullptr, &any_bf16_dense);
    uint64_t max_dq_b = 0;
    uint64_t max_i8_w_b = 0;
    bool need_i8_slab = false;
    uint64_t * i8_w_ptr = use_prefill_int8 ? &max_i8_w_b : nullptr;
    bool * i8_slab_ptr = use_prefill_int8 ? &need_i8_slab : nullptr;

    const uint64_t kv_per_attn = uint64_t(context) *
                                 (uint64_t(cfg.n_kv_head) * uint64_t(cfg.head_dim) * 4u +  // K (BF16) + V (BF16)
                                  uint64_t(cfg.idx_head_dim) * 2u);                        // indexer K (BF16)
    const uint64_t state_per_gdp = uint64_t(cfg.gdp_n_head) * uint64_t(cfg.gdp_dk) * uint64_t(cfg.gdp_dv) * 4u +
                                   uint64_t(cfg.gdp_conv_k - 1) * uint64_t(cfg.gdp_conv_channels()) * 4u;

    for (int i = 0; i < cfg.n_layer; ++i) {
        const auto & lc = cfg.layers[size_t(i)];
        uint64_t dense = 0;
        auto add_r = [&](NemoChonkRole r) {
            dense += nemochonk_dense_vram_bytes(g, nemochonk_tensor_name(cfg, i, r),
                                                &max_dq_b, &any_bf16_dense, i8_w_ptr, i8_slab_ptr);
        };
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
        auto add_m = [&](NemoChonkRole r) {
            mtp_dense += nemochonk_dense_vram_bytes(g, nemochonk_mtp_tensor_name(cfg, r),
                                                    &max_dq_b, &any_bf16_dense, i8_w_ptr, i8_slab_ptr);
        };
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
    const uint64_t max_in_cols = std::max(2u * H, F_max);
    const uint64_t in_conv_b = C * max_in_cols * (any_bf16_dense ? 4u : 2u);
    const uint64_t core_scr = C * (8u * H + 2u * L + uint64_t(cfg.n_expert) + K) * 4u +
                              C * K * L * 2u + in_conv_b;
    uint64_t i8_scr = 0;
    if (use_prefill_int8 && max_i8_w_b > 0) {
        const uint64_t slab_b = need_i8_slab
                                    ? std::min(max_i8_w_b, std::max<uint64_t>(uint64_t(4) << 20, 128u * max_in_cols)) * 2u
                                    : 0u;
        i8_scr = max_i8_w_b + C * max_in_cols + (uint64_t(32) << 20) + slab_b;
    }
    plan.scratch_per_rank_bytes = core_scr + std::max(gdp_scr, dsa_scr) + idx_scr + layer_union + max_dq_b + i8_scr;
    return plan;
}

// Pure planner helpers for DSA indexer score sizing & OOM-shrink guard (Rule 17 unit-tested on CPU).
inline size_t nemochonk_indexer_scores_elems(int n, int seq_len, uint32_t capacity, int chunk, int idx_chunk,
                                             bool lazy_kv) noexcept {
    if (n <= 0 || seq_len <= 0 || capacity == 0) return 0u;
    const size_t need = size_t(n) * size_t(seq_len);
    const size_t max_idx_rows = size_t(std::max(1, std::min(chunk, idx_chunk)));
    const size_t rows = (n == 1) ? 1u : std::max(size_t(n), max_idx_rows);
    const uint64_t target_seq = (lazy_kv && seq_len <= kNemoChonkLazyKvInitRows)
                                    ? std::min<uint64_t>(capacity, uint64_t(kNemoChonkLazyKvInitRows))
                                    : std::min<uint64_t>(capacity, uint64_t(seq_len) * 2u);
    return std::max(need, rows * size_t(target_seq));
}

inline size_t nemochonk_indexer_shrink_keep(size_t bank_keep_free, size_t min_decode_reserve) noexcept {
    // Cap at 64 MiB (matching super-window transient borrow pad) so transient prefill buffers never trigger
    // false permanent expert-bank shrinks while genuine VRAM pressure still shrinks cleanly before OOM.
    return std::min(std::max(bank_keep_free, min_decode_reserve), size_t(64) << 20);
}

inline constexpr uint64_t nemochonk_mul_div_u64(uint64_t x, uint64_t num, uint64_t den) noexcept {
    return (x / den) * num + ((x % den) * num) / den;
}

// Whether the model cannot coexist cleanly in OS page cache alongside a 60%-capped HostExpertTier
// (lifting the auto HostTier cap from 60% to 88% with O_DIRECT / 75% without, while keeping reserve_bytes free).
inline constexpr bool nemochonk_host_tier_high_cap(uint64_t model_experts_bytes, uint64_t model_total_bytes,
                                                   uint64_t host_total_ram) noexcept {
    if (host_total_ram == 0) return false;
    return model_total_bytes > host_total_ram || model_experts_bytes > nemochonk_mul_div_u64(host_total_ram, 3u, 5u);
}

// Whether VRAM covers < 60% of a rank's routed experts (heavy HostTier RAM offload):
// - Keeps layer-outer super-window prefill active (avoiding M-fold PCIe/CPU expert re-transfers).
// - Uses Tier-1 cumulative MTP probability gating even at 0% NVMe spill (avoiding wasted CPU-lane drafts).
inline constexpr bool nemochonk_heavy_ram_offload(uint64_t vram_bytes, uint64_t total_expert_bytes) noexcept {
    if (total_expert_bytes == 0) return false;
    return vram_bytes < nemochonk_mul_div_u64(total_expert_bytes, 3u, 5u);
}

// Classify rank decode-offload regime for adaptive MTP drafting (strictly ordered for cross-rank std::max):
//   0 = VRAM-heavy residency (no scan bypass AND >= 60% of experts resident in VRAM, or no HostTier)
//   1 = full-RAM heavy CPU-lane offload (no scan bypass AND < 60% VRAM coverage, 0% NVMe spill)
//   2 = light partial-RAM NVMe spill (scan bypass AND >= 75% VRAM+RAM coverage)
//   3 = deep NVMe spill (scan bypass AND < 75% VRAM+RAM coverage, frequent NVMe misses)
inline constexpr int nemochonk_nvme_spill_tier(bool scan_bypass, uint64_t covered_bytes,
                                               uint64_t total_expert_bytes,
                                               uint64_t vram_bytes = 0,
                                               bool host_tier_active = false) noexcept {
    if (!scan_bypass) {
        if (host_tier_active && nemochonk_heavy_ram_offload(vram_bytes, total_expert_bytes)) return 1;
        return 0;
    }
    if (total_expert_bytes > 0 && covered_bytes >= nemochonk_mul_div_u64(total_expert_bytes, 3u, 4u))
        return 2;
    return 3;
}

inline constexpr float nemochonk_mtp_draft_tau_tier(int d, int spill_tier) noexcept {
    // Rows:
    //   0 = VRAM-heavy (step prob)
    //   1 = full-RAM heavy CPU-lane (cum prob: softer d=0 captures sunk catch-up; higher d>=1 covers rollout+trunk)
    //   2 = light partial-RAM NVMe spill (>=75% cov, cum prob)
    //   3 = deep NVMe spill (<75% cov, cum prob)
    constexpr float kTau[4][5] = {
        {0.00f, 0.35f, 0.50f, 0.65f, 0.65f},
        {0.40f, 0.58f, 0.64f, 0.68f, 0.70f},
        {0.55f, 0.60f, 0.64f, 0.68f, 0.71f},
        {0.62f, 0.66f, 0.68f, 0.70f, 0.72f},
    };
    const int tier = (spill_tier <= 0) ? 0 : (spill_tier >= 3 ? 3 : spill_tier);
    const int idx = (d <= 0) ? 0 : (d >= 4 ? 4 : d);
    return kTau[tier][idx];
}

inline constexpr float nemochonk_mtp_draft_tau(int d, bool nvme_spill) noexcept {
    return nemochonk_mtp_draft_tau_tier(d, nvme_spill ? 3 : 0);
}

inline constexpr bool nemochonk_mtp_should_continue_tier(int d, float cum_prob, float step_prob,
                                                         bool adaptive_tau, int spill_tier) noexcept {
    if (!adaptive_tau) return true;
    const float tau = nemochonk_mtp_draft_tau_tier(d, spill_tier);
    return (spill_tier > 0) ? (cum_prob >= tau) : (step_prob >= tau);
}

// Post-rollout keep gate for d >= 1 after run_mtp_layer + lm_head already ran:
//   - Tier 0 / non-adaptive: always keep.
//   - Tier 1 (full-RAM CPU-lane): MTP rollout cost is sunk, so keep if cum_prob beats trunk-only d=0 break-even.
//   - Tier 2/3 (NVMe spill): keep only if cum_prob meets the depth tau (avoids expensive NVMe trunk misses).
inline constexpr bool nemochonk_mtp_keep_after_rollout_tier(int d, float cum_prob,
                                                            bool adaptive_tau, int spill_tier) noexcept {
    if (!adaptive_tau || spill_tier <= 0) return true;
    return cum_prob >= nemochonk_mtp_draft_tau_tier(spill_tier == 1 ? 0 : d, spill_tier);
}

inline constexpr bool nemochonk_mtp_should_continue(int d, float cum_prob, float step_prob,
                                                    bool adaptive_tau, bool nvme_spill) noexcept {
    return nemochonk_mtp_should_continue_tier(d, cum_prob, step_prob, adaptive_tau, nvme_spill ? 3 : 0);
}

inline constexpr int nemochonk_mtp_max_depth(int limit, bool nvme_spill) noexcept {
    return nvme_spill ? std::min(limit, 6) : limit;
}

inline constexpr double nemochonk_mtp_vram_spread(bool expect_nvme_spill) noexcept {
    return expect_nvme_spill ? 3.4 : 1.6;
}

// Per-layer split weights for `--split layer`: balances dense + KV + proportional expert share across ranks.
inline std::vector<uint64_t> nemochonk_split_costs(const NemoChonkVramPlan & plan, uint64_t total_free_budget = 0,
                                                   double mtp_spread = 1.6) {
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
            exp_share = trunk_b * exp_frac + double(plan.mtp_expert_bytes) * std::min(1.0, exp_frac * mtp_spread);
        }
        const uint64_t c = plan.layer_non_expert_bytes[i] + uint64_t(exp_share);
        costs[i] = std::max<uint64_t>(c, 1u);
    }
    return costs;
}

inline constexpr int kNemoChonkSuperMaxPartialRam = 32768;
inline constexpr int kNemoChonkSuperMinSingleChunk = 64;

// Transient GPU VRAM required for a layer-outer super-window of `tokens` tokens with sub-batch `batch_cap`:
// whole_lat_h [tokens, L] FP16 + whole_lat_acc [tokens, L] FP32 + whole_weights [tokens, K] FP32 +
// d_batch_xh [batch_cap, L] FP16 + double-buffered metadata (counts[E], groups[E * chunk], gather/scatter[2 * batch_cap]).
inline uint64_t nemochonk_super_prefill_dev_bytes(int tokens, int latent_dim, int top_k, int batch_cap,
                                                  int n_expert = 512, int chunk = 512) {
    if (tokens <= 0 || latent_dim <= 0 || top_k <= 0 || batch_cap <= 0) return 0;
    const uint64_t t = uint64_t(tokens), L = uint64_t(latent_dim), K = uint64_t(top_k), B = uint64_t(batch_cap);
    const uint64_t E = uint64_t(std::max(0, n_expert));
    const uint64_t C = uint64_t(std::max(0, chunk));
    const uint64_t meta_b = 2u * (E + E * C + 2u * B) * 4u;
    return t * (L * 6u + K * 4u) + B * L * 2u + meta_b + (uint64_t(4) << 20);
}

// Transient host RAM required for a layer-outer super-window of `tokens` tokens:
// - Standard mode (`!in_vram_streams`): h_host [tokens, hc_mult, hidden] FP32 + pinned_ids [tokens, K] int
//   + 4-slot pinned staging ring + optional NVMe ring.
// - In-VRAM single-chunk mode (`in_vram_streams`): pinned_ids [tokens, K] int + metadata slack + optional NVMe ring
//   (all `W <= chunk` tokens stay resident in GPU `streams_buf` with zero stream D2H/H2D bounce).
inline uint64_t nemochonk_super_prefill_host_bytes(int tokens, int hidden, int hc_mult, int top_k, int chunk = 512,
                                                   uint64_t nvme_stage_bytes = 0, bool in_vram_streams = false) {
    if (tokens <= 0 || hidden <= 0 || hc_mult <= 0 || top_k <= 0) return 0;
    const uint64_t t = uint64_t(tokens);
    const uint64_t base = in_vram_streams
        ? (t * uint64_t(top_k) * 4u + (uint64_t(16) << 20))
        : (t * (uint64_t(hc_mult) * uint64_t(hidden) * 4u + uint64_t(top_k) * 4u) +
           4u * uint64_t(std::max(1, chunk)) * uint64_t(hc_mult) * uint64_t(hidden) * 4u +
           (uint64_t(16) << 20));
    return (nvme_stage_bytes > std::numeric_limits<uint64_t>::max() - base)
               ? std::numeric_limits<uint64_t>::max()
               : (base + nvme_stage_bytes);
}

// Pick the largest layer-outer super-window in [chunk + 1 .. min(total, max_win)] that fits within
// free VRAM (leaving >= 256 MiB spare) and available host RAM (leaving >= 512 MiB/rank spare).
// When `allow_single_chunk` is true (NVMe-spill models), also allows single-chunk windows in
// [kNemoChonkSuperMinSingleChunk .. chunk] so incremental prefills reuse the 3-stage async NVMe pipeline
// while staying resident in GPU `streams_buf` (`single_chunk_in_vram = true`).
// For 2-chunk prompts (chunk < total < 2 * chunk), only the full `total` window avoids a second pass.
// Returns 0 if chunked prefill should be used instead.
inline int nemochonk_choose_super_window(int total, int chunk, int max_win,
                                         int hidden, int hc_mult, int latent_dim, int top_k,
                                         uint64_t free_vram, uint64_t avail_host_ram,
                                         int n_expert = 512, uint64_t nvme_stage_bytes = 0,
                                         bool allow_single_chunk = false,
                                         bool single_chunk_in_vram = true) {
    if (chunk <= 0 || total <= 0 || max_win <= 0) return 0;
    constexpr uint64_t kVramSpare = uint64_t(256) << 20;
    constexpr uint64_t kHostSpare = uint64_t(512) << 20;
    if (free_vram <= kVramSpare || avail_host_ram <= kHostSpare) return 0;
    const uint64_t v_lim = free_vram - kVramSpare;
    const uint64_t h_lim = avail_host_ram - kHostSpare;
    if (total <= chunk) {
        if (!allow_single_chunk || total < kNemoChonkSuperMinSingleChunk || total > max_win) return 0;
        const int batch_cap = total * std::max(1, top_k);
        if (nemochonk_super_prefill_dev_bytes(total, latent_dim, top_k, batch_cap, n_expert, total) > v_lim) return 0;
        const uint64_t host_need = nemochonk_super_prefill_host_bytes(
            total, hidden, hc_mult, top_k, total, nvme_stage_bytes, single_chunk_in_vram);
        return host_need <= h_lim ? total : 0;
    }
    if (max_win <= chunk) return 0;
    const int capped = std::min(total, max_win);
    const int batch_cap = chunk * std::max(1, top_k);
    auto fits = [&](int w) {
        return nemochonk_super_prefill_dev_bytes(w, latent_dim, top_k, batch_cap, n_expert, chunk) <= v_lim &&
               nemochonk_super_prefill_host_bytes(w, hidden, hc_mult, top_k, chunk, nvme_stage_bytes) <= h_lim;
    };
    if (capped < 2 * chunk) {
        return fits(capped) ? capped : 0;
    }
    for (int w = capped; w >= 2 * chunk;) {
        if (fits(w)) return w;
        if (w == 2 * chunk) break;
        const int half_w = (w / 2 / chunk) * chunk;
        w = std::max(2 * chunk, half_w);
    }
    return 0;
}

// Per-rank snapshot for closed-loop cross-rank HostExpertTier RAM rebalancing on multi-GPU `--split layer`.
struct NemoChonkRebalanceRank {
    int32_t attached = 0;
    int32_t max_chunks = 0;
    int32_t min_viable = 0;
    uint64_t decode_misses = 0;
    uint64_t chunk_bytes = 0;
    uint64_t vram_free = 0;
    uint64_t vram_keep = 0;
};

// Decaying per-step chunk shift cap (12 -> 6 -> 3 -> 2) so successive multi-rank HostExpertTier
// rebalance steps converge smoothly instead of oscillating +/-12 chunks (~6 GiB) between ranks.
inline constexpr int nemochonk_rebalance_max_shift(int step) noexcept {
    const int s = (step <= 0) ? 0 : (step >= 3 ? 3 : step);
    return std::max(2, 12 >> s);
}

// Plan a single damped cross-rank HostExpertTier chunk transfer (zero net RAM growth) from the most
// over-provisioned rank (ram_share > miss_share) to the most miss-heavy rank (miss_share > ram_share).
// Under Zipf/power-law miss curves M_i ~ C_i * R_i^(-alpha), minimizing sum_i M_i has equilibrium
// M_i / R_i = const (miss_share == ram_share); step gain 0.35 keeps Jacobian |1 - 0.35*(1 + alpha)| < 1
// even across steep cache knees (alpha up to 4.5).
// Returns per-rank chunk deltas (negative = donor detaches, positive = receiver attaches; all zeros = no-op).
inline std::vector<int> nemochonk_plan_host_tier_rebalance(const std::vector<NemoChonkRebalanceRank> & ranks,
                                                           int max_shift_chunks = 12,
                                                           uint64_t min_total_misses = 400) {
    std::vector<int> out(ranks.size(), 0);
    if (ranks.size() < 2u || max_shift_chunks < 2) return out;

    uint64_t total_misses = 0;
    uint64_t total_ram = 0;
    for (const auto & r : ranks) {
        if (r.attached < 0 || r.max_chunks < r.attached) return out;
        if (r.attached > 0 && r.chunk_bytes == 0) return out;
        if (r.decode_misses > std::numeric_limits<uint64_t>::max() - total_misses) return out;
        total_misses += r.decode_misses;
        if (r.chunk_bytes > 0 && uint64_t(r.attached) > std::numeric_limits<uint64_t>::max() / r.chunk_bytes) return out;
        const uint64_t rb = uint64_t(r.attached) * r.chunk_bytes;
        if (rb > std::numeric_limits<uint64_t>::max() - total_ram) return out;
        total_ram += rb;
    }
    if (total_misses < min_total_misses || total_ram == 0) return out;

    constexpr uint64_t kVramPtSpare = uint64_t(64) << 20;
    auto vram_pt_cap = [&](const NemoChonkRebalanceRank & r) -> int {
        if (r.chunk_bytes == 0) return 0;
        if (r.vram_keep > std::numeric_limits<uint64_t>::max() - kVramPtSpare) return 0;
        const uint64_t floor_b = r.vram_keep + kVramPtSpare;
        if (r.vram_free <= floor_b) return 0;
        // ~4 MiB CUDA host-mapping page-table VRAM per GiB of pinned host tier (min 1 MiB/chunk).
        const uint64_t pt_per_chunk = std::max<uint64_t>(uint64_t(1) << 20, r.chunk_bytes / 256u + ((r.chunk_bytes % 256u) != 0u ? 1u : 0u));
        const uint64_t cap = (r.vram_free - floor_b) / pt_per_chunk;
        return int(std::min<uint64_t>(cap, uint64_t(std::numeric_limits<int>::max())));
    };
    auto donor_floor = [](const NemoChonkRebalanceRank & r) -> int {
        return std::max(std::max(1, int(r.min_viable)), int(r.attached / 3));
    };

    // Pass 1: select the most miss-heavy eligible receiver with >= 2 chunks of metadata and VRAM PT headroom.
    int hot = -1;
    double hot_gap = 0.0;
    for (size_t i = 0; i < ranks.size(); ++i) {
        const auto & r = ranks[i];
        const double miss_share = double(r.decode_misses) / double(total_misses);
        const double ram_share = double(uint64_t(r.attached) * r.chunk_bytes) / double(total_ram);
        const double gap = miss_share - ram_share;
        if (r.chunk_bytes > 0 && (r.max_chunks - r.attached) >= 2 && vram_pt_cap(r) >= 2 && gap > hot_gap) {
            hot_gap = gap;
            hot = int(i);
        }
    }
    if (hot < 0 || hot_gap < 0.08 - 1e-9) return out;
    const auto & rh = ranks[size_t(hot)];

    // Pass 2: select the most over-provisioned eligible donor that can supply >= 2 receiver chunks.
    int cold = -1;
    double cold_surplus = 0.0;
    for (size_t i = 0; i < ranks.size(); ++i) {
        if (int(i) == hot) continue;
        const auto & r = ranks[i];
        const double miss_share = double(r.decode_misses) / double(total_misses);
        const double ram_share = double(uint64_t(r.attached) * r.chunk_bytes) / double(total_ram);
        const double surplus = ram_share - miss_share;
        const int slack = std::min(max_shift_chunks, int(r.attached) - donor_floor(r));
        if (r.chunk_bytes > 0 && slack >= 1 &&
            (uint64_t(slack) * r.chunk_bytes) / rh.chunk_bytes >= 2u &&
            surplus > cold_surplus) {
            cold_surplus = surplus;
            cold = int(i);
        }
    }
    if (cold < 0 || cold_surplus < 0.06 - 1e-9) return out;

    const auto & rc = ranks[size_t(cold)];
    const int recv_cap = std::min({max_shift_chunks, int(rh.max_chunks - rh.attached), vram_pt_cap(rh)});
    const int donor_cap = std::min(max_shift_chunks, int(rc.attached) - donor_floor(rc));

    const double shift_frac = 0.35 * std::min(hot_gap, cold_surplus);
    const double raw_recv = std::floor((shift_frac * double(total_ram)) / double(rh.chunk_bytes) + 1e-9);
    int d_recv = (raw_recv >= double(recv_cap)) ? recv_cap : int(std::max(0.0, raw_recv));
    if (d_recv < 2) return out;

    const uint64_t max_donor_bytes = uint64_t(donor_cap) * rc.chunk_bytes;
    const uint64_t max_recv_by_donor = max_donor_bytes / rh.chunk_bytes;
    if (uint64_t(d_recv) > max_recv_by_donor) {
        d_recv = int(max_recv_by_donor);
    }
    if (d_recv < 2) return out;

    const uint64_t recv_bytes = uint64_t(d_recv) * rh.chunk_bytes;
    const int d_donor = int(recv_bytes / rc.chunk_bytes + ((recv_bytes % rc.chunk_bytes) != 0u ? 1u : 0u));

    out[size_t(cold)] = -d_donor;
    out[size_t(hot)] = d_recv;
    return out;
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

// Dense INT8 prefill policy (--prefill-int8 on|off):
//   0  -> force OFF (100% FP16 dequant_h prefill)
//   1  -> force ON when hardware supports Int8Gemm (sm_80+)
//  -1  -> default ON on GPUs where Int8Gemm::default_on() is true (RTX 30/40/50)
inline bool nemochonk_use_prefill_int8(int prefill_int8, bool i8_supported, bool i8_default_on) noexcept {
    if (!i8_supported) return false;
    if (prefill_int8 == 0) return false;
    if (prefill_int8 == 1) return true;
    return i8_default_on;
}

enum class NemoChonkDenseI8Path { None, Direct, Slab };

// Format/shape eligibility shared between load_weights() scratch planning and project() dispatch:
//   Direct -> format implements straight-to-INT8 dequant_i8() (e.g. EXL3, IQ4N)
//   Slab   -> format implements aligned dequant_rows_h() for L2-warm slab -> int8_quant_rows (e.g. IQ4L, K6T, Q8ET)
inline constexpr NemoChonkDenseI8Path nemochonk_dense_i8_path(
    int rows, int cols, int dq_align, bool has_direct_i8) noexcept {
    constexpr int kMaxI8Cols = std::numeric_limits<int32_t>::max() / (127 * 127);
    if (rows <= 0 || cols <= 0 || cols > kMaxI8Cols || (rows % 4) != 0 || (cols % 4) != 0)
        return NemoChonkDenseI8Path::None;
    if (has_direct_i8) {
        const bool ok = dq_align > 0 ? ((rows % dq_align) == 0) : ((rows % 128) == 0 && (cols % 128) == 0);
        return ok ? NemoChonkDenseI8Path::Direct : NemoChonkDenseI8Path::None;
    }
    return (dq_align > 0 && (rows % dq_align) == 0) ? NemoChonkDenseI8Path::Slab : NemoChonkDenseI8Path::None;
}
}  // namespace tqllm
