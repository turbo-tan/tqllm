#pragma once
// Pure CPU unit tests for coordinated multi-GPU HostExpertTier planning, runtime packing/trim, policy digest, and rebalance guard.
#include "host_expert_tier.hpp"
#include "nemochonk_host_tier_split.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <vector>

namespace nemochonk_plan_tests {

template <typename CheckFn>
inline void run_split_host_tier_tests(CheckFn && check) {
    using namespace tqllm;
    constexpr size_t kMiB = size_t(1) << 20;
    constexpr size_t kGiB = size_t(1) << 30;
    constexpr size_t kChunk = kNemoChonkHostTierChunk;

    // Replay the EXACT runtime setup_experts() sizing -> capped packing -> lazy-KV trim -> cut_tier sequence
    // using `nemochonk_finalize_host_tier_packing()` directly (no reconstructed oracle).
    auto runtime_finalize_split = [&](size_t alloc_b, size_t chunk_b, int E, int K,
                                      const std::vector<size_t> & slots_b,
                                      const std::vector<std::shared_ptr<const SizedSlots>> & ht_sized,
                                      const std::vector<int> & plan_slots,
                                      const std::vector<int> & floor_slots,
                                      double max_ratio, bool fitq2_or_x3, bool high_ht_cap,
                                      bool use_coord = true, int local_ranks = 2) -> NemoChonkFinalizeTierState {
        NemoChonkFinalizeTierState st{};
        if (!chunk_b || !alloc_b || slots_b.empty()) return st;
        size_t max_sb = 0;
        size_t n_banked = 0;
        for (size_t sb : slots_b) {
            if (sb) { max_sb = std::max(max_sb, sb); ++n_banked; }
        }
        const size_t min_cls = size_t(std::max(K * 2, 32));
        const size_t min_tot = size_t(std::max(K * int(n_banked), 64));
        const auto init_pk = HostExpertTier::pack_chunk(slots_b, chunk_b, E, {}, max_ratio, 0, ht_sized);
        st.chunk_bytes = chunk_b;
        st.elastic_chunks = int(alloc_b / chunk_b);
        st.want_bytes = size_t(st.elastic_chunks) * chunk_b;
        st.min_viable_chunks = host_tier_min_chunks_for_classes(
            min_tot, size_t(init_pk.total_blocks), init_pk.per_class, init_pk.class_expert_counts, min_cls);
        st.tier_vram_slots = plan_slots;
        NemoChonkFinalizeTierOpts fo{};
        fo.n_expert = E;
        fo.local_ranks = local_ranks;
        fo.max_slot_b = max_sb;
        fo.max_tier_class_ratio = max_ratio;
        fo.min_total_blocks = min_tot;
        fo.min_class_blocks = min_cls;
        fo.fitq2_or_x3 = fitq2_or_x3;
        fo.high_ht_cap = high_ht_cap;
        fo.use_coord_budget = use_coord;
        fo.any_partial = true;
        fo.tier_ok = true;
        nemochonk_finalize_host_tier_packing(
            st, slots_b, floor_slots, fo,
            [&](size_t cb, const std::vector<int> & by_slots, int cap) {
                return HostExpertTier::pack_chunk(slots_b, cb, E, by_slots, max_ratio, cap, ht_sized);
            });
        return st;
    };
    auto runtime_selected_split_covers = [&](size_t alloc_b, size_t chunk_b, int E, int K,
                                             const std::vector<size_t> & slots_b,
                                             const std::vector<std::shared_ptr<const SizedSlots>> & ht_sized,
                                             const std::vector<int> & vram_have, double max_ratio,
                                             bool fitq2_or_x3 = true, bool high_ht_cap = true) -> bool {
        const auto st = runtime_finalize_split(
            alloc_b, chunk_b, E, K, slots_b, ht_sized, vram_have, vram_have, max_ratio, fitq2_or_x3, high_ht_cap);
        return st.holds_all_chunks > 0 && st.elastic_chunks >= st.holds_all_chunks && st.want_bytes <= alloc_b;
    };

    // 1. Chunk-aligned water-filler invariants: exact coverage, unaffordable filtering, empty active zeroing,
    //    cap spillover, heterogeneous chunks, huge finite weights, and SIZE_MAX/2+1 overflow safety.
    {
        const std::vector<size_t> ch3(3, kChunk);
        check(nemochonk_waterfill_ranked_chunks(100 * kChunk, {kChunk, kChunk}, {2, 2}, {40, 60}, {45, 66}, {80.0, 60.0}) ==
                  std::vector<size_t>({40 * kChunk, 60 * kChunk}),
              "waterfill: exact sum(need) meets every rank regardless of weights");

        check(nemochonk_waterfill_ranked_chunks(300 * kChunk, ch3, {2, 2, 2}, {27, 31, 36}, {29, 33, 38}) ==
                  std::vector<size_t>({29 * kChunk, 33 * kChunk, 38 * kChunk}),
              "waterfill: caps every rank at cap_ch when usable >= sum(caps)");

        check(nemochonk_waterfill_ranked_chunks(90 * kChunk, {kChunk, kChunk}, {2, 2}, {45, 70}, {45, 70}, {80.0, 60.0}) ==
                  std::vector<size_t>({45 * kChunk, 45 * kChunk}),
              "waterfill: partial-RAM caps rank 0 and spills surplus to rank 1");

        const size_t c502 = 502 * kMiB;
        const auto het = nemochonk_waterfill_ranked_chunks(40 * kGiB, {kChunk, c502}, {2, 2}, {50, 50}, {50, 50}, {1.0, 1.0});
        check(het[0] % kChunk == 0 && het[1] % c502 == 0 &&
                  het[0] + het[1] <= 40 * kGiB && (40 * kGiB - (het[0] + het[1])) < c502,
              "waterfill: heterogeneous chunk sizes align exactly with < 1 chunk leftover");

        // Individually unaffordable high-weight rank excluded upfront so affordable peer gets 100%.
        check(nemochonk_waterfill_ranked_chunks(3 * kChunk, {kChunk, kChunk}, {4, 2}, {10, 10}, {10, 10}, {2.0, 1.0}) ==
                  std::vector<size_t>({0u, 3 * kChunk}),
              "waterfill: excludes individually unaffordable rank (min=4 > pool=3) so viable peer gets all 3");
        check(nemochonk_waterfill_ranked_chunks(2 * kChunk, {kChunk, kChunk}, {3, 2}, {10, 10}, {10, 10}, {2.0, 1.0}) ==
                  std::vector<size_t>({0u, 2 * kChunk}),
              "waterfill: excludes individually unaffordable rank (min=3 > pool=2) so viable peer gets all 2");
        // Completely unviable pool returns all zeros (no stale sub-minimum grant).
        check(nemochonk_waterfill_ranked_chunks(1 * kChunk, {kChunk, kChunk}, {2, 2}, {10, 10}, {10, 10}, {2.0, 1.0}) ==
                  std::vector<size_t>({0u, 0u}),
              "waterfill: unviable pool (1 < min=2) returns all zeros");
        check(nemochonk_waterfill_ranked_chunks(2 * kChunk, {kChunk, kChunk}, {4, 4}, {10, 10}, {10, 10}, {2.0, 1.0}) ==
                  std::vector<size_t>({0u, 0u}),
              "waterfill: unviable pool (2 < min=4) returns all zeros");
        // Individually affordable ranks whose combined minimums exceed pool: drop lowest weight.
        check(nemochonk_waterfill_ranked_chunks(6 * kChunk, {kChunk, kChunk}, {4, 4}, {10, 10}, {10, 10}, {2.0, 1.0}) ==
                  std::vector<size_t>({6 * kChunk, 0u}),
              "waterfill: drops lower-weight rank when sum(mins) > pool");

        // Huge finite weights & SIZE_MAX/2+1 overflow safety & NaN fallback.
        check(nemochonk_waterfill_ranked_chunks(100 * kChunk, {kChunk, kChunk}, {2, 2}, {80, 80}, {80, 80}, {1e308, 1e308}) ==
                  std::vector<size_t>({50 * kChunk, 50 * kChunk}),
              "waterfill: normalizes huge finite weights without +inf sum collapse");
        const size_t half_ovf = (std::numeric_limits<size_t>::max() / 2u) + 1u;
        const auto ovf = nemochonk_waterfill_ranked_chunks(100 * kChunk, {kChunk, kChunk}, {2, 2}, {half_ovf, half_ovf}, {half_ovf, half_ovf});
        check(ovf.size() == 2 && ovf[0] + ovf[1] == 100 * kChunk && ovf[0] > 0 && ovf[1] > 0,
              "waterfill: handles SIZE_MAX/2+1 caps without wrap-around");
        // Extreme SIZE_MAX pool with chunk_b=2 and need=SIZE_MAX/2+1 must remain strictly chunk-aligned (never SIZE_MAX).
        const auto ext = nemochonk_waterfill_ranked_chunks(
            std::numeric_limits<size_t>::max(), {2u}, {1u}, {half_ovf}, {half_ovf});
        check(ext.size() == 1 && (ext[0] % 2u) == 0u && ext[0] == std::numeric_limits<size_t>::max() - 1u,
              "waterfill: extreme SIZE_MAX pool preserves exact chunk alignment without saturation bug");
        check(nemochonk_waterfill_ranked_chunks(60 * kChunk, {kChunk, kChunk}, {2, 2}, {40, 40}, {45, 45},
                                                {std::numeric_limits<double>::quiet_NaN(), -5.0}) ==
                  std::vector<size_t>({30 * kChunk, 30 * kChunk}),
              "waterfill: NaN/negative weights fall back cleanly to deficits");
    }

    // 2. plan_host_tier() rank_budget_override + single-host policy digest + retry fixed-floor adjustment.
    {
        const auto p_legacy = nemochonk_plan_host_tier(
            110 * kGiB, 125 * kGiB, 40 * kGiB, 120 * kGiB, 3, 3, 4 * kChunk, kChunk,
            2 * kMiB, true, {}, false, 1.0, 3.0, true, std::nullopt);
        check(p_legacy.elastic_chunks > 0 && p_legacy.want_bytes <= 40 * kGiB,
              "plan_host_tier: nullopt preserves legacy proportional weighting");

        const auto p_zero = nemochonk_plan_host_tier(
            110 * kGiB, 125 * kGiB, 40 * kGiB, 150 * kGiB, 3, 3, 4 * kChunk, kChunk,
            2 * kMiB, true, {}, false, 1.0, 2.0, true, std::optional<size_t>(0u));
        check(p_zero.elastic_chunks == 0 && p_zero.want_bytes == 0u,
              "plan_host_tier: explicit override=0 disables rank tier");

        const auto p_ov = nemochonk_plan_host_tier(
            110 * kGiB, 125 * kGiB, 43 * kGiB, 155 * kGiB, 3, 3, 4 * kChunk, kChunk,
            2 * kMiB, true, {}, false, 0.0, 0.0, true, std::optional<size_t>(28 * kGiB));
        check(p_ov.want_bytes == 28 * kGiB && p_ov.elastic_chunks == 56,
              "plan_host_tier: explicit override sets exact aligned chunk budget");

        const auto p_clamped = nemochonk_plan_host_tier(
            30 * kGiB, 125 * kGiB, 43 * kGiB, 155 * kGiB, 3, 3, 4 * kChunk, kChunk,
            2 * kMiB, true, {}, false, 0.0, 0.0, true, std::optional<size_t>(40 * kGiB));
        check(p_clamped.want_bytes <= 30 * kGiB - p_clamped.reserve_bytes,
              "plan_host_tier: explicit override never exceeds host usable RAM");

        const auto p_mn = nemochonk_plan_host_tier(
            110 * kGiB, 125 * kGiB, 40 * kGiB, 150 * kGiB, 1, 3, 4 * kChunk, kChunk,
            2 * kMiB, true, {}, false, 0.0, 0.0, true, std::optional<size_t>(0u));
        check(p_mn.want_bytes == 40 * kGiB, "plan_host_tier: multi-node ignores rank_budget_override");

        const auto p_res = nemochonk_plan_host_tier(
            50 * kGiB, 125 * kGiB, 40 * kGiB, 150 * kGiB, 2, 2, 4 * kChunk, kChunk,
            2 * kMiB, true, parse_host_tier_env("auto", "20", "nemochonk"), false, 0.0, 0.0, true,
            std::optional<size_t>(35 * kGiB));
        check(p_res.reserve_bytes == 20 * kGiB && p_res.want_bytes == 30 * kGiB,
              "plan_host_tier: respects explicit TQLLM_HOST_TIER_RESERVE");

        const auto p_wsl = nemochonk_plan_host_tier(
            80 * kGiB, 125 * kGiB, 40 * kGiB, 150 * kGiB, 2, 2, 4 * kChunk, kChunk,
            2 * kMiB, true, parse_host_tier_env("24", "auto", "nemochonk"), true, 0.0, 0.0, true,
            std::optional<size_t>(24 * kGiB));
        check(p_wsl.want_bytes == 24 * kGiB, "plan_host_tier: explicit TQLLM_HOST_TIER=24 works on WSL");

        // Policy digest diverges on cgroup host_total or env mismatch.
        const auto env_40 = parse_host_tier_env("40", "auto", "nemochonk");
        const uint64_t h64 = nemochonk_split_host_policy_hash(64 * kGiB, env_40, false, true);
        check(h64 != nemochonk_split_host_policy_hash(128 * kGiB, env_40, false, true),
              "policy_hash: differing cgroup host_total diverges");
        check(h64 != nemochonk_split_host_policy_hash(64 * kGiB, parse_host_tier_env("50", "auto", "nemochonk"), false, true),
              "policy_hash: differing cap diverges");
        check(h64 != nemochonk_split_host_policy_hash(64 * kGiB, parse_host_tier_env("40", "16", "nemochonk"), false, true),
              "policy_hash: differing reserve diverges");
        check(h64 != nemochonk_split_host_policy_hash(64 * kGiB, env_40, true, true) &&
                  h64 != nemochonk_split_host_policy_hash(64 * kGiB, env_40, false, false) &&
                  h64 != nemochonk_split_host_policy_hash(64 * kGiB, env_40, false, true, 0u, true),
              "policy_hash: differing WSL/direct_io/cpu_lane diverges");

        // Differing trunk quantization layouts with identical total bytes diverge layout_digest & policy_hash.
        GgufFile g_a{}, g_b{};
        NemoChonkConfig cfg_h{}; cfg_h.n_layer = 2; cfg_h.n_expert = 8; cfg_h.n_expert_used = 2;
        cfg_h.layers.resize(2);
        GgufTensor t_q8{}; t_q8.type = GGML_Q8_0; t_q8.ne = {4096u, 4096u}; t_q8.bytes = 17u * kMiB;
        GgufTensor t_mx{}; t_mx.type = GGML_MXFP4; t_mx.ne = {4096u, 4096u}; t_mx.bytes = 9u * kMiB;
        g_a.tensors["blk.0.attn_q.weight"] = t_q8; g_a.tensors["blk.1.attn_q.weight"] = t_mx;
        g_b.tensors["blk.0.attn_q.weight"] = t_mx; g_b.tensors["blk.1.attn_q.weight"] = t_q8;
        const auto ma = nemochonk_inspect_split_moe(g_a, cfg_h, false);
        const auto mb = nemochonk_inspect_split_moe(g_b, cfg_h, false);
        check(ma.model_total_bytes == mb.model_total_bytes && ma.layout_digest != mb.layout_digest &&
                  nemochonk_split_host_policy_hash(64 * kGiB, env_40, false, true, ma.layout_digest) !=
                      nemochonk_split_host_policy_hash(64 * kGiB, env_40, false, true, mb.layout_digest),
              "policy_hash: differing trunk quant distributions with identical total bytes diverge");
        GgufFile g_dc{};
        NemoChonkConfig cfg_dc{}; cfg_dc.n_layer = 1; cfg_dc.n_expert = 8; cfg_dc.n_expert_used = 2;
        cfg_dc.layers.resize(1); cfg_dc.layers[0].has_moe = true;
        g_dc.tensors["blk.0.ffn_up_exps.weight"] = t_mx; g_dc.tensors["blk.0.ffn_down_exps.weight"] = t_mx;
        const auto mdc1 = nemochonk_inspect_split_moe(
            g_dc, cfg_dc, false, split_ht_default_proj_has_aux,
            [](const GgufTensor &, const GgufTensor &) noexcept -> uint8_t { return 1u; });
        const auto mdc2 = nemochonk_inspect_split_moe(
            g_dc, cfg_dc, false, split_ht_default_proj_has_aux,
            [](const GgufTensor &, const GgufTensor &) noexcept -> uint8_t { return 2u; });
        check(mdc1.layout_digest != mdc2.layout_digest,
              "policy_hash: differing MXFP4 col-major down eligibility diverges layout_digest");

        // Retry scratch adjustment respects the 1 GiB fixed floor and saturates extreme uint64 inputs.
        const auto adj_floor = nemochonk_adjust_split_vram_budgets_for_retry(
            {20 * kGiB, 20 * kGiB}, 384 * kMiB, 500 * kMiB, 300 * kMiB);
        check(adj_floor == std::vector<uint64_t>({20 * kGiB, 20 * kGiB}),
              "retry_adjust: credits 0 when both base and retry stay below 1 GiB fixed floor");
        const auto adj_above = nemochonk_adjust_split_vram_budgets_for_retry(
            {20 * kGiB, 20 * kGiB}, 768 * kMiB, 600 * kMiB, 400 * kMiB);
        check(adj_above == std::vector<uint64_t>({20 * kGiB + 200 * kMiB, 20 * kGiB + 200 * kMiB}),
              "retry_adjust: credits exact delta above 1 GiB fixed floor");
        const uint64_t umax = std::numeric_limits<uint64_t>::max();
        const auto adj_sat = nemochonk_adjust_split_vram_budgets_for_retry({20 * kGiB}, umax - 10u, 100u, 50u);
        check(adj_sat == std::vector<uint64_t>({20 * kGiB}),
              "retry_adjust: saturates extreme margin + scratch without uint64 wrap-around");
    }

    // 3. Full-scale 52-layer pruned MoE + MTP fixture (3-GPU 2x24GB+32GB and 2-GPU 2x24GB on 125 GiB host):
    //    verifies runtime-selected split coverage, entropy vs proportional delta, and independent rank cap sum.
    {
        NemoChonkConfig cfg{};
        cfg.n_layer = 52;
        cfg.has_mtp = true;
        cfg.n_expert = 512;
        cfg.n_expert_used = 10;
        cfg.gdp_n_head = 40;
        cfg.gdp_dk = 128;
        cfg.gdp_dv = 64;
        cfg.gdp_r = 3;
        cfg.gdp_conv_k = 4;
        cfg.layers.resize(52);
        const std::vector<int> moe_blks = {
            3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16, 17, 19,
            20, 21, 23, 24, 25, 27, 28, 29, 30, 32, 33,
            34, 36, 37, 38, 40, 41, 42, 44, 45, 46, 48, 49
        };
        const std::vector<int> moe_ffs = {
            3328, 5632, 6656, 3072, 6272, 1792, 5376, 3584, 6016, 6400, 5248, 6528, 6912,
            6912, 7168, 7168, 7168, 7168, 7168, 7168, 7168, 7168, 7168, 7168,
            7168, 7168, 7168, 7168, 7168, 7168, 7168, 7168, 7168, 7168, 7168, 7168
        };
        NemoChonkVramPlan vp{};
        vp.layer_non_expert_bytes.assign(52, 115u * kMiB);
        vp.layer_non_expert_bytes[51] += 1300u * kMiB;
        std::vector<uint8_t> all_fq2;
        for (size_t i = 0; i < moe_blks.size(); ++i) {
            cfg.layers[size_t(moe_blks[i])].has_moe = true;
            const size_t sb = size_t((uint64_t(9686016) * uint64_t(moe_ffs[i])) / 7168u);
            vp.moe_bank.push_back({sb, nullptr});
            all_fq2.push_back(1u);
        }
        vp.moe_bank.push_back({11698176u, nullptr});  // MXFP4 MTP
        all_fq2.push_back(0u);

        const size_t host_total = size_t(131800348) * 1024u;
        const size_t host_avail = 110 * kGiB;
        auto make_opts = [&](bool spill = false, HostTierEnv env = {}, bool wsl = false) {
            NemoChonkSplitHostTierOpts o{};
            o.host_avail = host_avail;
            o.host_total = host_total;
            o.expect_nvme_spill = spill;
            o.env = env;
            o.wsl = wsl;
            o.direct_io_ok = true;
            o.model_total_bytes = 175 * kGiB;
            o.moe_fitq2 = all_fq2;
            return o;
        };

        auto verify_3gpu = [&](const std::vector<LayerRange> & ranges,
                               const std::vector<uint64_t> & vram, const char * label) {
            const auto budgets = nemochonk_plan_split_host_tier(cfg, vp, ranges, vram, make_opts(false));
            check(budgets.size() == 3 && budgets[0] + budgets[1] + budgets[2] <= 99 * kGiB, label);
            size_t mi_off = 0;
            for (size_t r = 0; r < 3; ++r) {
                std::vector<LayerBankBytes> rb;
                std::vector<size_t> rs;
                bool r_fq2 = false;
                uint64_t fixed = 0;
                for (uint32_t b = ranges[r].lo; b < ranges[r].hi; ++b) {
                    fixed += vp.layer_non_expert_bytes[b];
                    if (cfg.layers[b].has_moe) {
                        rb.push_back(vp.moe_bank[mi_off]);
                        rs.push_back(vp.moe_bank[mi_off].slot);
                        if (all_fq2[mi_off]) r_fq2 = true;
                        ++mi_off;
                    }
                }
                const bool has_mtp = (ranges[r].hi == 52u);
                if (has_mtp) {
                    rb.push_back(vp.moe_bank.back());
                    rs.push_back(vp.moe_bank.back().slot);
                }
                const size_t max_sb = *std::max_element(rs.begin(), rs.end());
                size_t va = size_t(vram[r] - fixed) - rb.size() * kExpertBankMaxPadding;
                size_t raw_tot = 0, min_b = 0;
                for (size_t i = 0; i < rb.size(); ++i) {
                    raw_tot += rs[i] * 512u;
                    min_b += rb[i].at(10);
                }
                // Replay runtime grant-based PT overhead, transient scratch, and runtime MTP spread (3.75 when
                // model exceeds host RAM) + 1,000 MiB initially unmapped lazy KV + per-layer floor shrinking!
                const size_t pt_b = ((budgets[r] + kGiB - 1u) >> 30) * (size_t(4) << 20);
                va -= (size_t(16) << 20) + pt_b;
                const int scr = nemochonk_transient_scratch_slots(va - min_b, max_sb, kExpertBankMaxPadding, 512, 10);
                if (scr >= 2) va -= max_sb * size_t(scr) + kExpertBankMaxPadding;
                std::vector<double> sp_w(rb.size(), has_mtp ? 1.0 : 0.0);
                if (has_mtp) sp_w.back() = nemochonk_mtp_vram_spread(/*expect_nvme_spill=*/true, r_fq2);
                const auto sp = expert_layer_slots(va, rb, sp_w, 10, 512);
                const size_t chunk_r = nemochonk_trim_homogeneous_chunk_bytes(kChunk, raw_tot, rs, max_sb, false);
                const std::vector<std::shared_ptr<const SizedSlots>> no_sz(rs.size());
                check(runtime_selected_split_covers(budgets[r], chunk_r, 512, 10, rs, no_sz, sp.slots,
                                                    r_fq2 ? kHostTierDefaultCoalesceRatio : 1.0, r_fq2, true),
                      label);
                const auto [sp_lazy, sp_fl] = nemochonk_lazy_layer_slots(va + 1000u * kMiB, va, rb, sp_w, 10, 512);
                const auto st_lazy = runtime_finalize_split(
                    budgets[r], chunk_r, 512, 10, rs, no_sz, sp_lazy.slots, sp_fl.slots,
                    r_fq2 ? kHostTierDefaultCoalesceRatio : 1.0, r_fq2, true);
                check(st_lazy.holds_all_chunks > 0 && st_lazy.elastic_chunks >= st_lazy.holds_all_chunks,
                      "split_host_tier: lazy-KV packing (incl. MTP spread 3.75) achieves full coverage within grant");
                // Replay actual lazy-KV bank shrink (built) AND unbuilt-bank capping with per-layer floor
                // `sp_fl.slots`, verifying post-shrink/post-cap capacities NEVER exceed `st_lazy.holds_all_chunks`.
                const auto post_shrink = shrink_waterfill_caps(sp_lazy.slots, sp_fl.slots, rb, 1000u * kMiB);
                const auto post_unbuilt =
                    nemochonk_cap_unbuilt_slots_with_floor(va, sp_lazy.slots, rb, sp_w, sp_fl.slots, 10, 512);
                const auto pk_final = HostExpertTier::pack_chunk(
                    rs, st_lazy.chunk_bytes, 512,
                    st_lazy.use_deficit_class_weights ? st_lazy.tier_vram_slots : std::vector<int>{},
                    r_fq2 ? kHostTierDefaultCoalesceRatio : 1.0, st_lazy.tier_cap_chunks, no_sz);
                const auto cls_b_r = host_tier_coalesce_size_classes(rs, r_fq2 ? kHostTierDefaultCoalesceRatio : 1.0);
                const int post_need = nemochonk_tier_need_chunks(cls_b_r, pk_final.per_layer, post_shrink, 512);
                const int unbuilt_need = nemochonk_tier_need_chunks(cls_b_r, pk_final.per_layer, post_unbuilt, 512);
                check(post_need <= st_lazy.holds_all_chunks && unbuilt_need <= st_lazy.holds_all_chunks &&
                          nemochonk_banks_meet_floor(rs, post_shrink, sp_fl.slots) &&
                          nemochonk_banks_meet_floor(rs, post_unbuilt, sp_fl.slots),
                      "split_host_tier: built shrink and unbuilt capping both preserve published holds_all_chunks floor");
                // Under emergency pressure below floor_bytes, unbuilt cap falls back to min_slots and
                // nemochonk_banks_meet_floor() returns false so rebalance invalidates holds_all / near_full.
                const auto post_emerg =
                    nemochonk_cap_unbuilt_slots_with_floor(va / 2u, sp_lazy.slots, rb, sp_w, sp_fl.slots, 10, 512);
                check(!nemochonk_banks_meet_floor(rs, post_emerg, sp_fl.slots),
                      "split_host_tier: emergency below-floor unbuilt cap invalidates floor guarantee for rebalance");
            }
        };

        verify_3gpu({{0u, 20u}, {20u, 34u}, {34u, 52u}},
                    {uint64_t(21600) * kMiB, uint64_t(22200) * kMiB, uint64_t(29600) * kMiB},
                    "split_host_tier: 3-GPU (2x24GB + 32GB on rank 2) runtime-selected split covers 100%");
        verify_3gpu({{0u, 20u}, {20u, 40u}, {40u, 52u}},
                    {uint64_t(21600) * kMiB, uint64_t(29600) * kMiB, uint64_t(22200) * kMiB},
                    "split_host_tier: 3-GPU (2x24GB + 32GB on rank 1) runtime-selected split covers 100%");

        // Coordinated capped floor packing (93 GiB cap): rank 0 has 9 MXFP4 layers (1x12.75 MiB + 8x14.875 MiB,
        // 12 GiB budget), rank 1 has 8 FITQ2 trunk layers (9,686,016 B) + 1 MXFP4 MTP layer (11,698,176 B, 20 GiB).
        // Uncapped deficit packing fails viability on rank 1 ({55,0}); capped floor packing ({54,1}) needs only
        // 48 chunks, letting {138, 48} = 93 GiB cover 100% of every size class on BOTH ranks!
        {
            NemoChonkConfig cfg_93{};
            cfg_93.n_layer = 17; cfg_93.n_expert = 512; cfg_93.n_expert_used = 10; cfg_93.has_mtp = true;
            cfg_93.layers.resize(17);
            NemoChonkVramPlan vp_93{};
            vp_93.layer_non_expert_bytes.assign(17, 0u);
            std::vector<uint8_t> fq2_93(18, 0u);
            for (int i = 0; i < 17; ++i) {
                cfg_93.layers[size_t(i)].has_moe = true;
                if (i == 0) vp_93.moe_bank.push_back({size_t(13056) * 1024u, nullptr});
                else if (i < 9) vp_93.moe_bank.push_back({size_t(15232) * 1024u, nullptr});
                else {
                    vp_93.moe_bank.push_back({9686016u, nullptr});
                    fq2_93[size_t(i)] = 1u;
                }
            }
            vp_93.moe_bank.push_back({11698176u, nullptr});  // MXFP4 MTP on rank 1
            NemoChonkSplitHostTierOpts o_93{};
            o_93.host_avail = 110 * kGiB; o_93.host_total = 122 * kGiB; o_93.model_total_bytes = 123 * kGiB;
            o_93.env = parse_host_tier_env("93", "auto", "nemochonk");
            o_93.moe_fitq2 = fq2_93;
            const std::vector<LayerRange> rng_93 = {{0u, 9u}, {9u, 17u}};
            const std::vector<uint64_t> vram_93 = {12 * kGiB, 20 * kGiB};
            const auto b_93 = nemochonk_plan_split_host_tier(cfg_93, vp_93, rng_93, vram_93, o_93);
            check(b_93 == std::vector<size_t>({138 * kChunk, 48 * kChunk}),
                  "split_host_tier: capped floor packing enables exact 93 GiB full coverage {138, 48}");

            // Shared replay helper for the 93 GiB fixture (avoids duplicating per-rank runtime verification).
            auto verify_93_pair = [&](const std::vector<uint64_t> & vram_in,
                                      const std::vector<size_t> & grants,
                                      size_t pt_mib, const std::vector<size_t> & side_ovh,
                                      const char * msg) {
                for (size_t r = 0; r < 2; ++r) {
                    const bool is_r1 = (r == 1);
                    std::vector<LayerBankBytes> rb;
                    std::vector<size_t> rs;
                    for (uint32_t blk = rng_93[r].lo; blk < rng_93[r].hi; ++blk) {
                        rb.push_back(vp_93.moe_bank[blk]);
                        rs.push_back(vp_93.moe_bank[blk].slot);
                    }
                    if (is_r1) { rb.push_back(vp_93.moe_bank[17]); rs.push_back(vp_93.moe_bank[17].slot); }
                    const size_t max_sb = *std::max_element(rs.begin(), rs.end());
                    size_t min_b = 0;
                    for (const auto & bk : rb) min_b += bk.at(10);
                    size_t va = size_t(vram_in[r]) - rb.size() * kExpertBankMaxPadding - (size_t(16) << 20) -
                                side_ovh[r] - ((grants[r] + kGiB - 1u) >> 30) * (pt_mib << 20);
                    const int scr = nemochonk_transient_scratch_slots(va - min_b, max_sb, kExpertBankMaxPadding, 512, 10);
                    if (scr >= 2) va -= max_sb * size_t(scr) + kExpertBankMaxPadding;
                    std::vector<double> sp_w(rb.size(), is_r1 ? 1.0 : 0.0);
                    if (is_r1) sp_w.back() = nemochonk_mtp_vram_spread(/*expect_nvme_spill=*/true, true);
                    const auto sp = expert_layer_slots(va, rb, sp_w, 10, 512);
                    const std::vector<std::shared_ptr<const SizedSlots>> no_sz(rs.size());
                    const double ratio = is_r1 ? kHostTierDefaultCoalesceRatio : 1.0;
                    const auto st = runtime_finalize_split(
                        grants[r], kChunk, 512, 10, rs, no_sz, sp.slots, sp.slots, ratio, is_r1, true, true, 2);
                    const auto pk = HostExpertTier::pack_chunk(
                        rs, st.chunk_bytes, 512, st.use_deficit_class_weights ? st.tier_vram_slots : std::vector<int>{},
                        ratio, st.tier_cap_chunks, no_sz);
                    const auto cls_b = host_tier_coalesce_size_classes(rs, ratio);
                    const int need_final = nemochonk_tier_need_chunks(cls_b, pk.per_layer, sp.slots, 512);
                    check(st.holds_all_chunks > 0 && st.elastic_chunks >= need_final && need_final <= int(grants[r] / kChunk),
                          msg);
                }
            };
            // Replay runtime finalization at both 2 and 4 MiB/GiB PT overhead and verify every class covers 100%.
            for (size_t pt_mib : {size_t(2), size_t(4)}) {
                verify_93_pair(vram_93, b_93, pt_mib, {0u, 0u},
                               "split_host_tier: 93 GiB capped floor allocation covers 100% of every class on both ranks");
            }

            // (a) Small-lazy-KV monotonicity boundary: rank budgets [12018, 20480] MiB with 54.5 MiB unmapped KV.
            //     Independent expert_layer_slots(va + 54.5 MiB) drops layer 0 from 98 -> 97 slots;
            //     nemochonk_lazy_layer_slots() guarantees plan.slots[l] >= floor_plan.slots[l] for all layers so
            //     both built shrink and unbuilt capping preserve 100% narrow-class coverage (414/414).
            {
                const std::vector<uint64_t> v_lkv = {uint64_t(12018) * kMiB, uint64_t(20480) * kMiB};
                const auto b_lkv = nemochonk_plan_split_host_tier(cfg_93, vp_93, rng_93, v_lkv, o_93);
                std::vector<LayerBankBytes> rb0(vp_93.moe_bank.begin(), vp_93.moe_bank.begin() + 9);
                std::vector<size_t> rs0;
                size_t min_b0 = 0;
                for (const auto & bk : rb0) { rs0.push_back(bk.slot); min_b0 += bk.at(10); }
                const size_t max_sb0 = *std::max_element(rs0.begin(), rs0.end());
                size_t fl_b = size_t(v_lkv[0]) - 9u * kExpertBankMaxPadding - (size_t(16) << 20) -
                              ((b_lkv[0] + kGiB - 1u) >> 30) * (size_t(4) << 20);
                const int scr0 = nemochonk_transient_scratch_slots(fl_b - min_b0, max_sb0, kExpertBankMaxPadding, 512, 10);
                if (scr0 >= 2) fl_b -= max_sb0 * size_t(scr0) + kExpertBankMaxPadding;
                const size_t extra_kv = size_t(54) * kMiB + 512u * 1024u;
                const std::vector<double> sp0(9, 0.0);
                const auto [pl0, fl0] = nemochonk_lazy_layer_slots(fl_b + extra_kv, fl_b, rb0, sp0, 10, 512);
                const auto built_sh = shrink_waterfill_caps(pl0.slots, fl0.slots, rb0, extra_kv);
                const auto unbuilt_cp = nemochonk_cap_unbuilt_slots_with_floor(fl_b, pl0.slots, rb0, sp0, fl0.slots, 10, 512);
                const std::vector<std::shared_ptr<const SizedSlots>> no_sz0(9);
                const auto st0 = runtime_finalize_split(
                    b_lkv[0], kChunk, 512, 10, rs0, no_sz0, pl0.slots, fl0.slots, 1.0, false, true, true, 2);
                const auto pk0 = HostExpertTier::pack_chunk(
                    rs0, st0.chunk_bytes, 512, st0.use_deficit_class_weights ? st0.tier_vram_slots : std::vector<int>{},
                    1.0, st0.tier_cap_chunks, no_sz0);
                const int need_built = nemochonk_tier_need_chunks(rs0, pk0.per_layer, built_sh, 512);
                const int need_unbuilt = nemochonk_tier_need_chunks(rs0, pk0.per_layer, unbuilt_cp, 512);
                check(nemochonk_banks_meet_floor(rs0, pl0.slots, fl0.slots) &&
                          nemochonk_banks_meet_floor(rs0, built_sh, fl0.slots) &&
                          nemochonk_banks_meet_floor(rs0, unbuilt_cp, fl0.slots) &&
                          st0.holds_all_chunks > 0 && need_built <= st0.holds_all_chunks &&
                          need_unbuilt <= st0.holds_all_chunks,
                      "split_host_tier: small-lazy-KV plan stays >= floor_plan across built and unbuilt shrinks");
            }

            // (b) Grant-dependent page-table VRAM boundary: rank budgets [12128, 21000] MiB at 4 MiB/GiB PT.
            //     Rank 0's raw missing payload is ~54.5 GiB (220 MiB PT), but its whole-chunk grant (69.5 GiB)
            //     costs 280 MiB PT, raising its need from 138 -> 139 while rank 1 needs 47 -> {139, 47} = 93 GiB!
            {
                const std::vector<uint64_t> v_pt = {uint64_t(12128) * kMiB, uint64_t(21000) * kMiB};
                const auto b_pt = nemochonk_plan_split_host_tier(cfg_93, vp_93, rng_93, v_pt, o_93);
                check(b_pt == std::vector<size_t>({139 * kChunk, 47 * kChunk}),
                      "split_host_tier: grant-based PT fixed point shifts 93 GiB split to {139, 47}");
                verify_93_pair(v_pt, b_pt, 4, {0u, 0u},
                               "split_host_tier: grant-based PT {139, 47} covers 100% of every class on both ranks");
            }

            // (c) CPU-lane + MXFP4 col-major transpose VRAM side reservations: [12144, 20688] MiB, latent=2048,
            //     pf_chunk=512 -> 18.879 MiB (rank 0) & 15.160 MiB (rank 1) side VRAM shifts 93 GiB to {139, 47}
            //     so both ranks achieve 100% finalized coverage!
            {
                NemoChonkConfig cfg_side = cfg_93;
                cfg_side.moe_latent_dim = 2048;
                NemoChonkSplitHostTierOpts o_side = o_93;
                o_side.pf_chunk = 512;
                o_side.cpu_lane_enabled = true;
                o_side.moe_down_col.assign(18, 0u);
                for (size_t i = 0; i < 9; ++i) o_side.moe_down_col[i] = 2u;  // MXFP4 rank 0
                o_side.moe_down_col[17] = 2u;                                 // MXFP4 MTP on rank 1
                const std::vector<uint64_t> v_side = {uint64_t(12144) * kMiB, uint64_t(20688) * kMiB};
                const auto b_side = nemochonk_plan_split_host_tier(cfg_side, vp_93, rng_93, v_side, o_side);
                check(b_side == std::vector<size_t>({139 * kChunk, 47 * kChunk}),
                      "split_host_tier: CPU-lane + MXFP4 transpose side VRAM shifts 93 GiB split to {139, 47}");
                const size_t cpu_v = nemochonk_cpu_pf_max_asg(512, 10, kNemoChonkCpuSmallMax) * (size_t(2048) * 2u + sizeof(int));
                verify_93_pair(v_side, b_side, 4, {cpu_v + size_t(15232) * 1024u, cpu_v + 11698176u},
                               "split_host_tier: {139, 47} with CPU-lane + transpose overhead covers 100% on both ranks");

                // Any ineligible MXFP4 col-layout layer (`1u`) on a rank disables down_trans_vram on that rank
                // (matching runtime `all_mxfp4_col_down`), restoring {138, 48} at [12144, 20688] MiB.
                NemoChonkSplitHostTierOpts o_inelig = o_side;
                o_inelig.moe_down_col[0] = 1u;
                const auto b_inelig = nemochonk_plan_split_host_tier(cfg_side, vp_93, rng_93, v_side, o_inelig);
                check(b_inelig == std::vector<size_t>({138 * kChunk, 48 * kChunk}),
                      "split_host_tier: ineligible MXFP4 col-layout layer disables rank transpose VRAM reservation");
            }

            // (d) Multiple PT fixed points: two identical 9-layer MXFP4 ranks at [12018, 12018] MiB under a 138 GiB
            //     HostTier cap (both 138 at 69 GiB PT and 139 at 70 GiB PT are valid fixed points for rank 0).
            //     Downward PT-bucket minimization picks minimal 138 -> {138, 138} with 100% coverage on both ranks
            //     (both without and with CPU-lane + transpose side reservations at [12037, 12037] MiB).
            {
                NemoChonkConfig cfg_sym{};
                cfg_sym.n_layer = 18; cfg_sym.n_expert = 512; cfg_sym.n_expert_used = 10;
                cfg_sym.moe_latent_dim = 2048;
                cfg_sym.layers.resize(18);
                NemoChonkVramPlan vp_sym{};
                vp_sym.layer_non_expert_bytes.assign(18, 0u);
                for (int i = 0; i < 18; ++i) {
                    cfg_sym.layers[size_t(i)].has_moe = true;
                    vp_sym.moe_bank.push_back({((i % 9) == 0) ? size_t(13056) * 1024u : size_t(15232) * 1024u, nullptr});
                }
                const std::vector<LayerRange> rng_sym = {{0u, 9u}, {9u, 18u}};
                auto verify_sym = [&](uint64_t v_mib, bool cpu_on, const char * msg) {
                    NemoChonkSplitHostTierOpts o_sym{};
                    o_sym.host_avail = 155 * kGiB; o_sym.host_total = 160 * kGiB; o_sym.model_total_bytes = 161 * kGiB;
                    o_sym.env = parse_host_tier_env("138", "auto", "nemochonk");
                    if (cpu_on) {
                        o_sym.pf_chunk = 512;
                        o_sym.cpu_lane_enabled = true;
                        o_sym.moe_down_col.assign(18, 2u);
                    }
                    const auto b_sym = nemochonk_plan_split_host_tier(
                        cfg_sym, vp_sym, rng_sym, {v_mib * kMiB, v_mib * kMiB}, o_sym);
                    check(b_sym == std::vector<size_t>({138 * kChunk, 138 * kChunk}), msg);
                    const size_t side_b = cpu_on
                        ? (nemochonk_cpu_pf_max_asg(512, 10, kNemoChonkCpuSmallMax) * (size_t(2048) * 2u + sizeof(int)) +
                           size_t(15232) * 1024u)
                        : 0u;
                    std::vector<LayerBankBytes> rb(vp_sym.moe_bank.begin(), vp_sym.moe_bank.begin() + 9);
                    std::vector<size_t> rs;
                    size_t min_b = 0;
                    for (const auto & bk : rb) { rs.push_back(bk.slot); min_b += bk.at(10); }
                    const size_t max_sb = *std::max_element(rs.begin(), rs.end());
                    size_t va = size_t(v_mib) * kMiB - 9u * kExpertBankMaxPadding - (size_t(16) << 20) - side_b -
                                ((b_sym[0] + kGiB - 1u) >> 30) * (size_t(4) << 20);
                    const int scr = nemochonk_transient_scratch_slots(va - min_b, max_sb, kExpertBankMaxPadding, 512, 10);
                    if (scr >= 2) va -= max_sb * size_t(scr) + kExpertBankMaxPadding;
                    const auto sp = expert_layer_slots(va, rb, std::vector<double>(9, 0.0), 10, 512);
                    const std::vector<std::shared_ptr<const SizedSlots>> no_sz(9);
                    const auto st = runtime_finalize_split(
                        b_sym[0], kChunk, 512, 10, rs, no_sz, sp.slots, sp.slots, 1.0, false, true, true, 2);
                    const auto pk = HostExpertTier::pack_chunk(
                        rs, st.chunk_bytes, 512, st.use_deficit_class_weights ? st.tier_vram_slots : std::vector<int>{},
                        1.0, st.tier_cap_chunks, no_sz);
                    const int need_f = nemochonk_tier_need_chunks(rs, pk.per_layer, sp.slots, 512);
                    check(st.holds_all_chunks > 0 && st.elastic_chunks >= need_f && need_f <= 138, msg);
                };
                verify_sym(12018u, false, "split_host_tier: minimal PT fixed point gives symmetric {138, 138} full coverage");
                verify_sym(12037u, true,  "split_host_tier: minimal PT fixed point with CPU-lane+transpose gives {138, 138}");
            }

            // (e) Deep downward PT-bucket search beyond 8 consecutive misses: 2 identical ranks, each with
            //     14 MXFP4 layers FF=4608 (10,027,008 B) + 1 MXFP4 layer FF=6400 (13,926,400 B), L=2048,
            //     pf_chunk=512, CPU lane+transpose on, [27883, 27883] MiB VRAM, 119/125 GiB host RAM, 97 GiB cap.
            //     Initial fixed point is 126 chunks (bucket 63); buckets 62..51 still need 126, while bucket 49
            //     flips packing from {49,3} to {47,4} and needs only 97 chunks -> {97, 97} = 97 GiB full coverage!
            {
                NemoChonkConfig cfg_dp{};
                cfg_dp.n_layer = 30; cfg_dp.n_expert = 512; cfg_dp.n_expert_used = 10; cfg_dp.moe_latent_dim = 2048;
                cfg_dp.layers.resize(30);
                NemoChonkVramPlan vp_dp{};
                vp_dp.layer_non_expert_bytes.assign(30, 0u);
                const size_t sb_4608 = size_t(4608) * 2176u;
                const size_t sb_6400 = size_t(6400) * 2176u;
                for (int i = 0; i < 30; ++i) {
                    cfg_dp.layers[size_t(i)].has_moe = true;
                    vp_dp.moe_bank.push_back({((i % 15) == 14) ? sb_6400 : sb_4608, nullptr});
                }
                NemoChonkSplitHostTierOpts o_dp{};
                o_dp.host_avail = 119 * kGiB; o_dp.host_total = 125 * kGiB; o_dp.model_total_bytes = 150 * kGiB;
                o_dp.env = parse_host_tier_env("97", "auto", "nemochonk");
                o_dp.pf_chunk = 512; o_dp.cpu_lane_enabled = true;
                o_dp.moe_down_col.assign(30, 2u);
                const auto b_dp = nemochonk_plan_split_host_tier(
                    cfg_dp, vp_dp, {{0u, 15u}, {15u, 30u}}, {uint64_t(27883) * kMiB, uint64_t(27883) * kMiB}, o_dp);
                check(b_dp == std::vector<size_t>({97 * kChunk, 97 * kChunk}),
                      "split_host_tier: deep PT-bucket search (bucket 63 -> 49) achieves {97, 97} full coverage");
                const size_t cpu_v = nemochonk_cpu_pf_max_asg(512, 10, kNemoChonkCpuSmallMax) * (size_t(2048) * 2u + sizeof(int));
                std::vector<LayerBankBytes> rb(vp_dp.moe_bank.begin(), vp_dp.moe_bank.begin() + 15);
                std::vector<size_t> rs; size_t min_b = 0;
                for (const auto & bk : rb) { rs.push_back(bk.slot); min_b += bk.at(10); }
                size_t va = size_t(27883) * kMiB - 15u * kExpertBankMaxPadding - (size_t(16) << 20) - cpu_v - sb_6400 -
                            ((b_dp[0] + kGiB - 1u) >> 30) * (size_t(4) << 20);
                const int scr = nemochonk_transient_scratch_slots(va - min_b, sb_6400, kExpertBankMaxPadding, 512, 10);
                if (scr >= 2) va -= sb_6400 * size_t(scr) + kExpertBankMaxPadding;
                const auto sp = expert_layer_slots(va, rb, std::vector<double>(15, 0.0), 10, 512);
                const std::vector<std::shared_ptr<const SizedSlots>> no_sz(15);
                const auto st = runtime_finalize_split(
                    b_dp[0], kChunk, 512, 10, rs, no_sz, sp.slots, sp.slots, 1.0, false, true, true, 2);
                const auto pk = HostExpertTier::pack_chunk(
                    rs, st.chunk_bytes, 512, st.use_deficit_class_weights ? st.tier_vram_slots : std::vector<int>{},
                    1.0, st.tier_cap_chunks, no_sz);
                const int need_f = nemochonk_tier_need_chunks(rs, pk.per_layer, sp.slots, 512);
                check(st.holds_all_chunks > 0 && st.elastic_chunks >= need_f && need_f <= 97,
                      "split_host_tier: deep PT-bucket {97, 97} covers 100% of wide and narrow classes");

                // THP host alignment: on a THP-enabled host (runtime PT2 = 2 MiB/GiB), coordinated ranks
                // consistently reserve `kHostPinnedPtBytes4kPerGib` (4 MiB/GiB) via `nemochonk_rank_pt_bytes_per_gib()`
                // so [27888, 27888] MiB under 126 GiB cap ({101, 101}) never flips {47,4} -> {49,3} at runtime,
                // while uncoordinated ranks preserve runtime PT2.
                check(nemochonk_rank_pt_bytes_per_gib(true, kHostPinnedPtBytes2mPerGib) == kHostPinnedPtBytes4kPerGib &&
                          nemochonk_rank_pt_bytes_per_gib(false, kHostPinnedPtBytes2mPerGib) == kHostPinnedPtBytes2mPerGib,
                      "split_host_tier: coordinated ranks reserve 4 MiB/GiB PT while uncoordinated keep runtime PT");
                NemoChonkSplitHostTierOpts o_thp = o_dp;
                o_thp.host_avail = 200 * kGiB; o_thp.host_total = 256 * kGiB; o_thp.model_total_bytes = 150 * kGiB;
                o_thp.env = parse_host_tier_env("126", "auto", "nemochonk");
                const auto b_thp = nemochonk_plan_split_host_tier(
                    cfg_dp, vp_dp, {{0u, 15u}, {15u, 30u}}, {uint64_t(27888) * kMiB, uint64_t(27888) * kMiB}, o_thp);
                check(b_thp == std::vector<size_t>({101 * kChunk, 101 * kChunk}),
                      "split_host_tier: THP alignment fixture grants {101, 101}");
                const size_t rt_pt = nemochonk_rank_pt_bytes_per_gib(true, kHostPinnedPtBytes2mPerGib);
                size_t va_thp = size_t(27888) * kMiB - 15u * kExpertBankMaxPadding - (size_t(16) << 20) - cpu_v - sb_6400 -
                                ((b_thp[0] + kGiB - 1u) >> 30) * rt_pt;
                const int scr_thp = nemochonk_transient_scratch_slots(va_thp - min_b, sb_6400, kExpertBankMaxPadding, 512, 10);
                if (scr_thp >= 2) va_thp -= sb_6400 * size_t(scr_thp) + kExpertBankMaxPadding;
                const auto sp_thp = expert_layer_slots(va_thp, rb, std::vector<double>(15, 0.0), 10, 512);
                const auto st_thp = runtime_finalize_split(
                    b_thp[0], kChunk, 512, 10, rs, no_sz, sp_thp.slots, sp_thp.slots, 1.0, false, false, true, 2);
                const auto pk_thp = HostExpertTier::pack_chunk(
                    rs, st_thp.chunk_bytes, 512, st_thp.use_deficit_class_weights ? st_thp.tier_vram_slots : std::vector<int>{},
                    1.0, st_thp.tier_cap_chunks, no_sz);
                const int need_thp = nemochonk_tier_need_chunks(rs, pk_thp.per_layer, sp_thp.slots, 512);
                check(st_thp.holds_all_chunks > 0 && st_thp.elastic_chunks >= need_thp && need_thp <= 101,
                      "split_host_tier: THP host coordinated rank preserves 100% wide coverage within 101-chunk grant");
            }

            // (e2) Starting PT bucket included in downward search: two identical ranks (14x FF=2944 + 4x FF=6912
            //      MXFP4, L=2048, pf_chunk=512, CPU+transpose on, [13637, 13637] MiB, 138/144 GiB RAM, 159 GiB
            //      model, 123 GiB cap). A 2-cycle (121 -> 124 -> 121) lands on 124 in bucket 62, where 123 is
            //      also feasible (need=121 <= 123) -> checking `p = best_pt` finds {123, 123} full coverage!
            {
                NemoChonkConfig cfg_2c{};
                cfg_2c.n_layer = 36; cfg_2c.n_expert = 512; cfg_2c.n_expert_used = 10; cfg_2c.moe_latent_dim = 2048;
                cfg_2c.layers.resize(36);
                NemoChonkVramPlan vp_2c{};
                vp_2c.layer_non_expert_bytes.assign(36, 0u);
                const size_t sb_2944 = size_t(2944) * 2176u;
                const size_t sb_6912 = size_t(6912) * 2176u;
                for (int i = 0; i < 36; ++i) {
                    cfg_2c.layers[size_t(i)].has_moe = true;
                    vp_2c.moe_bank.push_back({((i % 18) >= 14) ? sb_6912 : sb_2944, nullptr});
                }
                NemoChonkSplitHostTierOpts o_2c{};
                o_2c.host_avail = 138 * kGiB; o_2c.host_total = 144 * kGiB; o_2c.model_total_bytes = 159 * kGiB;
                o_2c.env = parse_host_tier_env("123", "auto", "nemochonk");
                o_2c.pf_chunk = 512; o_2c.cpu_lane_enabled = true;
                o_2c.moe_down_col.assign(36, 2u);
                const auto b_2c = nemochonk_plan_split_host_tier(
                    cfg_2c, vp_2c, {{0u, 18u}, {18u, 36u}}, {uint64_t(13637) * kMiB, uint64_t(13637) * kMiB}, o_2c);
                check(b_2c == std::vector<size_t>({123 * kChunk, 123 * kChunk}),
                      "split_host_tier: starting PT bucket search trims 2-cycle 124 -> {123, 123} full coverage");
                const size_t cpu_v = nemochonk_cpu_pf_max_asg(512, 10, kNemoChonkCpuSmallMax) * (size_t(2048) * 2u + sizeof(int));
                std::vector<LayerBankBytes> rb(vp_2c.moe_bank.begin(), vp_2c.moe_bank.begin() + 18);
                std::vector<size_t> rs; size_t min_b = 0;
                for (const auto & bk : rb) { rs.push_back(bk.slot); min_b += bk.at(10); }
                size_t va = size_t(13637) * kMiB - 18u * kExpertBankMaxPadding - (size_t(16) << 20) - cpu_v - sb_6912 -
                            ((b_2c[0] + kGiB - 1u) >> 30) * kHostPinnedPtBytes4kPerGib;
                const int scr = nemochonk_transient_scratch_slots(va - min_b, sb_6912, kExpertBankMaxPadding, 512, 10);
                if (scr >= 2) va -= sb_6912 * size_t(scr) + kExpertBankMaxPadding;
                const auto sp = expert_layer_slots(va, rb, std::vector<double>(18, 0.0), 10, 512);
                const std::vector<std::shared_ptr<const SizedSlots>> no_sz(18);
                const auto st = runtime_finalize_split(
                    b_2c[0], kChunk, 512, 10, rs, no_sz, sp.slots, sp.slots, 1.0, false, true, true, 2);
                const auto pk = HostExpertTier::pack_chunk(
                    rs, st.chunk_bytes, 512, st.use_deficit_class_weights ? st.tier_vram_slots : std::vector<int>{},
                    1.0, st.tier_cap_chunks, no_sz);
                const int need_2c = nemochonk_tier_need_chunks(rs, pk.per_layer, sp.slots, 512);
                check(st.holds_all_chunks > 0 && st.elastic_chunks >= need_2c && need_2c <= 123,
                      "split_host_tier: starting PT bucket {123, 123} covers 100% of every class on both ranks");
            }

            // (f) Multi-pass harmful surplus rejection across 3 ranks: 3 identical ranks, each with
            //     6 MXFP4 layers FF=3328 (7,241,728 B) + 2 MXFP4 layers FF=5760 (12,533,760 B), L=2048,
            //     69.5 GiB cap (139 chunks -> 46/46/46 + 1 surplus chunk). Giving 47 chunks to ANY rank bumps
            //     its PT bucket and flips packing {42,18} -> {44,17} (losing coverage 799/802); refining until
            //     stable rejects the harmful surplus on all 3 ranks and returns validated {46, 46, 46}!
            {
                NemoChonkConfig cfg_3r{};
                cfg_3r.n_layer = 24; cfg_3r.n_expert = 512; cfg_3r.n_expert_used = 10; cfg_3r.moe_latent_dim = 2048;
                cfg_3r.layers.resize(24);
                NemoChonkVramPlan vp_3r{};
                vp_3r.layer_non_expert_bytes.assign(24, 0u);
                const size_t sb_3328 = size_t(3328) * 2176u;
                const size_t sb_5760 = size_t(5760) * 2176u;
                for (int i = 0; i < 24; ++i) {
                    cfg_3r.layers[size_t(i)].has_moe = true;
                    vp_3r.moe_bank.push_back({((i % 8) >= 6) ? sb_5760 : sb_3328, nullptr});
                }
                const std::vector<LayerRange> rng_3r = {{0u, 8u}, {8u, 16u}, {16u, 24u}};
                auto verify_3r_surplus = [&](uint64_t v_mib, bool cpu_on, const char * msg) {
                    NemoChonkSplitHostTierOpts o_3r{};
                    o_3r.host_avail = 86 * kGiB; o_3r.host_total = 96 * kGiB; o_3r.model_total_bytes = 97 * kGiB;
                    o_3r.env.mode = HostTierEnv::CapGiB;
                    o_3r.env.cap_bytes = 139 * kChunk;  // 69.5 GiB
                    if (cpu_on) {
                        o_3r.pf_chunk = 512;
                        o_3r.cpu_lane_enabled = true;
                        o_3r.moe_down_col.assign(24, 2u);
                    }
                    const auto b_3r = nemochonk_plan_split_host_tier(
                        cfg_3r, vp_3r, rng_3r, {v_mib * kMiB, v_mib * kMiB, v_mib * kMiB}, o_3r);
                    check(b_3r == std::vector<size_t>({46 * kChunk, 46 * kChunk, 46 * kChunk}), msg);
                    const size_t side_b = cpu_on
                        ? (nemochonk_cpu_pf_max_asg(512, 10, kNemoChonkCpuSmallMax) * (size_t(2048) * 2u + sizeof(int)) + sb_5760)
                        : 0u;
                    std::vector<LayerBankBytes> rb(vp_3r.moe_bank.begin(), vp_3r.moe_bank.begin() + 8);
                    std::vector<size_t> rs; size_t min_b = 0;
                    for (const auto & bk : rb) { rs.push_back(bk.slot); min_b += bk.at(10); }
                    size_t va = size_t(v_mib) * kMiB - 8u * kExpertBankMaxPadding - (size_t(16) << 20) - side_b -
                                ((b_3r[0] + kGiB - 1u) >> 30) * (size_t(4) << 20);
                    const int scr = nemochonk_transient_scratch_slots(va - min_b, sb_5760, kExpertBankMaxPadding, 512, 10);
                    if (scr >= 2) va -= sb_5760 * size_t(scr) + kExpertBankMaxPadding;
                    const auto sp = expert_layer_slots(va, rb, std::vector<double>(8, 0.0), 10, 512);
                    const std::vector<std::shared_ptr<const SizedSlots>> no_sz(8);
                    const auto st = runtime_finalize_split(
                        b_3r[0], kChunk, 512, 10, rs, no_sz, sp.slots, sp.slots, 1.0, false, true, true, 3);
                    const auto pk = HostExpertTier::pack_chunk(
                        rs, st.chunk_bytes, 512, st.use_deficit_class_weights ? st.tier_vram_slots : std::vector<int>{},
                        1.0, st.tier_cap_chunks, no_sz);
                    const int need_f = nemochonk_tier_need_chunks(rs, pk.per_layer, sp.slots, 512);
                    check(st.holds_all_chunks > 0 && st.elastic_chunks >= need_f && need_f <= 46, msg);
                };
                verify_3r_surplus(11236u, true,  "split_host_tier: 3-rank surplus refinement validates all ranks -> {46,46,46} (CPU on)");
                verify_3r_surplus(11221u, false, "split_host_tier: 3-rank surplus refinement validates all ranks -> {46,46,46} (CPU off)");
            }
        }

        // 2-GPU partial-RAM entropy preference vs pure deficit-proportional allocation.
        const std::vector<LayerRange> r_2g = {{0u, 31u}, {31u, 52u}};
        const std::vector<uint64_t> v_2g = {uint64_t(22000) * kMiB, uint64_t(22000) * kMiB};
        auto o_prop = make_opts(true, parse_host_tier_env("80", "auto", "nemochonk"));
        o_prop.host_total = 300 * kGiB;
        const auto b_prop80 = nemochonk_plan_split_host_tier(cfg, vp, r_2g, v_2g, o_prop);
        const auto b_ent80 = nemochonk_plan_split_host_tier(cfg, vp, r_2g, v_2g,
                                                            make_opts(true, parse_host_tier_env("80", "auto", "nemochonk")));
        check(b_ent80[0] > b_prop80[0] + 2 * kGiB && b_ent80[1] < b_prop80[1] - 2 * kGiB,
              "split_host_tier: 2-GPU partial-RAM entropy weighting shifts >2 GiB toward early rank vs proportional");

        // Independent rank evaluations select identical budgets and strictly respect TQLLM_HOST_TIER=40.
        const auto b_r0 = nemochonk_plan_split_host_tier(cfg, vp, r_2g, v_2g,
                                                         make_opts(true, parse_host_tier_env("40", "auto", "nemochonk")));
        const auto b_r1 = nemochonk_plan_split_host_tier(cfg, vp, r_2g, v_2g,
                                                         make_opts(true, parse_host_tier_env("40", "auto", "nemochonk")));
        check(b_r0 == b_r1 && b_r0[0] + b_r1[1] <= 40 * kGiB,
              "split_host_tier: independent rank calls agree identically and sum <= TQLLM_HOST_TIER=40");

        // Comfortably all-in-VRAM peer yields 100%; env controls, zero host_avail/total, --no-mtp, invalid inputs.
        const auto b_asym = nemochonk_plan_split_host_tier(cfg, vp, r_2g, {110 * kGiB, 16 * kGiB}, make_opts(false));
        check(b_asym[0] == 0u && b_asym[1] >= 53 * kGiB, "split_host_tier: comfortably resident peer yields 100%");

        const std::vector<LayerRange> r_r2 = {{0u, 20u}, {20u, 34u}, {34u, 52u}};
        const std::vector<uint64_t> v_r2 = {uint64_t(21600) * kMiB, uint64_t(22200) * kMiB, uint64_t(29600) * kMiB};
        check(nemochonk_plan_split_host_tier(cfg, vp, r_r2, v_r2,
                                             make_opts(false, parse_host_tier_env("off", "auto", "nemochonk"))) ==
                  std::vector<size_t>({0u, 0u, 0u}),
              "split_host_tier: TQLLM_HOST_TIER=off returns zeros");
        const auto b_cap = nemochonk_plan_split_host_tier(
            cfg, vp, r_r2, v_r2, make_opts(false, parse_host_tier_env("60", "auto", "nemochonk")));
        check(b_cap[0] + b_cap[1] + b_cap[2] <= 60 * kGiB && b_cap[0] + b_cap[1] + b_cap[2] >= 59 * kGiB,
              "split_host_tier: TQLLM_HOST_TIER=60 caps cluster sum within 1 chunk");
        const auto b_res = nemochonk_plan_split_host_tier(
            cfg, vp, r_r2, v_r2, make_opts(false, parse_host_tier_env("auto", "60", "nemochonk")));
        check(b_res[0] + b_res[1] + b_res[2] <= 50 * kGiB && b_res[0] + b_res[1] + b_res[2] >= 48 * kGiB,
              "split_host_tier: TQLLM_HOST_TIER_RESERVE=60 bounds cluster sum to avail-60 GiB");
        check(nemochonk_plan_split_host_tier(cfg, vp, r_r2, v_r2, make_opts(false, {}, true)) ==
                  std::vector<size_t>({0u, 0u, 0u}),
              "split_host_tier: WSL auto mode returns zeros");
        const auto b_wsl_cap = nemochonk_plan_split_host_tier(
            cfg, vp, r_r2, v_r2, make_opts(false, parse_host_tier_env("40", "auto", "nemochonk"), true));
        check(b_wsl_cap[0] + b_wsl_cap[1] + b_wsl_cap[2] <= 40 * kGiB && b_wsl_cap[0] + b_wsl_cap[1] + b_wsl_cap[2] >= 38 * kGiB,
              "split_host_tier: WSL explicit cap honors budget");
        auto o_za = make_opts(false); o_za.host_avail = 0u;
        check(nemochonk_plan_split_host_tier(cfg, vp, r_r2, v_r2, o_za) == std::vector<size_t>({0u, 0u, 0u}),
              "split_host_tier: host_avail=0 returns zeros");
        auto o_zt = make_opts(false); o_zt.host_total = 0u;
        const auto b_zt = nemochonk_plan_split_host_tier(cfg, vp, r_r2, v_r2, o_zt);
        check(b_zt.size() == 3 && b_zt[0] > 0 && b_zt[1] > 0 && b_zt[2] > 0,
              "split_host_tier: host_total=0 falls back cleanly");
        NemoChonkVramPlan vp_nm = vp; vp_nm.moe_bank.pop_back();
        auto o_nm = make_opts(false); o_nm.moe_fitq2.pop_back();
        const auto b_nm = nemochonk_plan_split_host_tier(cfg, vp_nm, r_r2, v_r2, o_nm);
        check(b_nm.size() == 3 && b_nm[0] > 0 && b_nm[1] > 0 && b_nm[2] > 0, "split_host_tier: handles --no-mtp");

        NemoChonkConfig bad = cfg; bad.n_layer = -1;
        check(nemochonk_plan_split_host_tier(bad, vp, r_r2, v_r2, make_opts(false)).empty(), "split_host_tier: negative n_layer");
        bad = cfg; bad.n_expert_used = bad.n_expert + 1;
        check(nemochonk_plan_split_host_tier(bad, vp, r_r2, v_r2, make_opts(false)).empty(), "split_host_tier: K > E");
        check(nemochonk_plan_split_host_tier(cfg, vp, {{0u, 52u}}, {24 * kGiB}, make_opts(false)).empty(), "split_host_tier: single-rank");
        check(nemochonk_plan_split_host_tier(cfg, vp, r_r2, {24 * kGiB}, make_opts(false)).empty(), "split_host_tier: mismatched budgets");
    }

    // 4. Regression probes: compact FITQ2 pooled backing ceiling (beyond raw payload), low-cap MXFP4
    //    packing selection, mixed F32+quantized rank viability, borderline tight vs ample, spill transition.
    {
        // (a) Mixed-width compact FITQ2 (496 x 8 MiB + 16 x 16.03 MiB): raw payload = 4224.5 MiB (8 chunks),
        //     but pooled 16.03 MiB class needs 10 chunks at 2200 MiB VRAM (~284 missing) - must NOT truncate to 8!
        std::vector<SizedSlots::Size> entries(512);
        for (int e = 0; e < 512; ++e) {
            const uint32_t half_b = (e < 496) ? uint32_t(4 * kMiB) : uint32_t(8 * kMiB + 16384u);
            entries[size_t(e)] = {0u, half_b, half_b};
        }
        auto mixed_sz = std::make_shared<SizedSlots>(std::move(entries), 10);
        const size_t wide_slot = SizedSlots::total(mixed_sz->of(511));
        NemoChonkConfig cfg_m{}; cfg_m.n_layer = 2; cfg_m.n_expert = 512; cfg_m.n_expert_used = 10;
        cfg_m.layers.resize(2); cfg_m.layers[0].has_moe = true; cfg_m.layers[1].has_moe = true;
        NemoChonkVramPlan vp_m{}; vp_m.layer_non_expert_bytes = {100 * kMiB, 100 * kMiB};
        vp_m.moe_bank = {{wide_slot, mixed_sz}, {wide_slot, nullptr}};
        NemoChonkSplitHostTierOpts o_cmp{};
        o_cmp.host_avail = 40 * kGiB; o_cmp.host_total = 64 * kGiB; o_cmp.model_total_bytes = 20 * kGiB;
        o_cmp.moe_compact_sized = {1u, 0u}; o_cmp.moe_fitq2 = {1u, 0u};
        const auto b_cmp = nemochonk_plan_split_host_tier(
            cfg_m, vp_m, {{0u, 1u}, {1u, 2u}}, {2200 * kMiB, 2200 * kMiB}, o_cmp);
        // Rank 0 compact pooled class needs >= 10 chunks (> 8 raw-payload chunks = 4224.5 MiB), and strictly
        // less than rank 1's widest-slot bank (which fits fewer experts in 2200 MiB VRAM).
        check(b_cmp.size() == 2 && b_cmp[0] >= 10 * kChunk && b_cmp[0] < b_cmp[1],
              "split_host_tier: compact FITQ2 pooled backing demand (>=10 chunks) is not truncated to raw payload (8 chunks)");

        // Mismatched SizedSlots expert count fails closed.
        std::vector<SizedSlots::Size> bad_e(64, {0u, uint32_t(kMiB), uint32_t(kMiB)});
        NemoChonkVramPlan vp_bad_sz = vp_m;
        vp_bad_sz.moe_bank[0].sized = std::make_shared<SizedSlots>(std::move(bad_e), 10);
        check(nemochonk_plan_split_host_tier(cfg_m, vp_bad_sz, {{0u, 1u}, {1u, 2u}}, {4 * kGiB, 4 * kGiB}, o_cmp).empty(),
              "split_host_tier: mismatched SizedSlots experts_count returns empty");

        // (b) Low-cap MXFP4 rank (1 x 6.375 MiB + 4 x 17 MiB, 12 GiB VRAM): even needs 56 chunks, deficit needs 75;
        //     runtime nemochonk_cut_tier now selects even (56) on coordinated low-cap ranks and covers 100%!
        NemoChonkConfig cfg_lc{}; cfg_lc.n_layer = 10; cfg_lc.n_expert = 512; cfg_lc.n_expert_used = 10;
        cfg_lc.layers.resize(10);
        NemoChonkVramPlan vp_lc{}; vp_lc.layer_non_expert_bytes.assign(10, 0u);
        const std::vector<size_t> lc_slots = {
            size_t(6528) * 1024u, 17 * kMiB, 17 * kMiB, 17 * kMiB, 17 * kMiB,
            size_t(6528) * 1024u, 17 * kMiB, 17 * kMiB, 17 * kMiB, 17 * kMiB};
        for (int i = 0; i < 10; ++i) {
            cfg_lc.layers[size_t(i)].has_moe = true;
            vp_lc.moe_bank.push_back({lc_slots[size_t(i)], nullptr});
        }
        NemoChonkSplitHostTierOpts o_lc{};
        o_lc.host_avail = 160 * kGiB; o_lc.host_total = 256 * kGiB; o_lc.model_total_bytes = 80 * kGiB;
        const auto b_lc = nemochonk_plan_split_host_tier(cfg_lc, vp_lc, {{0u, 5u}, {5u, 10u}}, {12 * kGiB, 12 * kGiB}, o_lc);
        const std::vector<size_t> rs_lc(lc_slots.begin(), lc_slots.begin() + 5);
        std::vector<LayerBankBytes> rb_lc;
        for (size_t s : rs_lc) rb_lc.push_back({s, nullptr});
        size_t va_lc = 12 * kGiB - 5 * kExpertBankMaxPadding - (16 * kMiB) - 27 * (4 * kMiB);
        const int scr_lc = nemochonk_transient_scratch_slots(va_lc - 10 * (rs_lc[0] + 4 * rs_lc[1]), 17 * kMiB, kExpertBankMaxPadding, 512, 10);
        if (scr_lc >= 2) va_lc -= 17 * kMiB * size_t(scr_lc) + kExpertBankMaxPadding;
        const auto sp_lc = expert_layer_slots(va_lc, rb_lc, std::vector<double>(5, 0.0), 10, 512);
        check(b_lc.size() == 2 && runtime_selected_split_covers(
                  b_lc[0], kChunk, 512, 10, rs_lc, std::vector<std::shared_ptr<const SizedSlots>>(5), sp_lc.slots, 1.0, false, false),
              "split_host_tier: low-cap MXFP4 coordinated rank selects even packing and covers 100%");

        // (b2) Non-compact multi-class runtime backing ceiling (both coalesced FITQ2 and non-coalesced MXFP4):
        //      init_pack with experts_per_layer = cfg.n_expert populates class_expert_counts so runtime
        //      plan_host_tier() never truncates the coordinated grant to raw payload bytes!
        {
            // Case 1: 5 distinct pruned FITQ2 layers coalesced into 1 class.
            const std::vector<size_t> nc_slots = {
                9200u * 1024u, 8900u * 1024u, 8500u * 1024u, 8200u * 1024u, 7900u * 1024u};
            NemoChonkConfig cfg_nc{}; cfg_nc.n_layer = 10; cfg_nc.n_expert = 512; cfg_nc.n_expert_used = 10;
            cfg_nc.layers.resize(10);
            NemoChonkVramPlan vp_nc{}; vp_nc.layer_non_expert_bytes.assign(10, 0u);
            for (int i = 0; i < 10; ++i) {
                cfg_nc.layers[size_t(i)].has_moe = true;
                vp_nc.moe_bank.push_back({nc_slots[size_t(i % 5)], nullptr});
            }
            NemoChonkSplitHostTierOpts o_nc{};
            o_nc.host_avail = 80 * kGiB; o_nc.host_total = 128 * kGiB; o_nc.model_total_bytes = 50 * kGiB;
            o_nc.moe_fitq2.assign(10, 1u);
            const auto b_nc = nemochonk_plan_split_host_tier(
                cfg_nc, vp_nc, {{0u, 5u}, {5u, 10u}}, {1 * kGiB, 1 * kGiB}, o_nc);
            const auto init_nc = HostExpertTier::pack_chunk(
                nc_slots, kChunk, 512, {}, kHostTierDefaultCoalesceRatio, 0, {});
            const size_t max_ch_nc = nemochonk_host_tier_max_chunks(init_nc.per_class, init_nc.class_expert_counts);
            size_t raw_tot_nc = 0;
            for (size_t sb : nc_slots) raw_tot_nc += sb * 512u;
            const size_t tier_rank_b_nc = std::max(raw_tot_nc, max_ch_nc * kChunk);
            const auto ht_rt = nemochonk_plan_host_tier(
                80 * kGiB, 128 * kGiB, tier_rank_b_nc, 2u * raw_tot_nc, 2, 2,
                64u * nc_slots[0], kChunk, 4 * kMiB, false, {}, false, 0.0, 0.0, true, b_nc[0]);
            check(max_ch_nc > raw_tot_nc / kChunk && b_nc[0] > (raw_tot_nc / kChunk) * kChunk &&
                      ht_rt.want_bytes == b_nc[0],
                  "split_host_tier: non-compact coalesced FITQ2 runtime ceiling preserves full coordinated grant");

            // Case 2: Non-compact MXFP4 (1 x 12.75 MiB + 8 x 14.875 MiB, 12 GiB VRAM): runtime init_pack
            // with E=512 keeps full backing ceiling (142 chunks) instead of truncating to raw payload (131 chunks).
            const std::vector<size_t> mx_slots = {
                size_t(13056) * 1024u, size_t(15232) * 1024u, size_t(15232) * 1024u, size_t(15232) * 1024u,
                size_t(15232) * 1024u, size_t(15232) * 1024u, size_t(15232) * 1024u, size_t(15232) * 1024u,
                size_t(15232) * 1024u};
            NemoChonkConfig cfg_mx{}; cfg_mx.n_layer = 18; cfg_mx.n_expert = 512; cfg_mx.n_expert_used = 10;
            cfg_mx.layers.resize(18);
            NemoChonkVramPlan vp_mx{}; vp_mx.layer_non_expert_bytes.assign(18, 0u);
            for (int i = 0; i < 18; ++i) {
                cfg_mx.layers[size_t(i)].has_moe = true;
                vp_mx.moe_bank.push_back({mx_slots[size_t(i % 9)], nullptr});
            }
            NemoChonkSplitHostTierOpts o_mx{};
            o_mx.host_avail = 200 * kGiB; o_mx.host_total = 256 * kGiB; o_mx.model_total_bytes = 150 * kGiB;
            const auto b_mx = nemochonk_plan_split_host_tier(
                cfg_mx, vp_mx, {{0u, 9u}, {9u, 18u}}, {12 * kGiB, 12 * kGiB}, o_mx);
            const auto init_mx = HostExpertTier::pack_chunk(mx_slots, kChunk, 512, {}, 1.0, 0, {});
            const size_t max_ch_mx = nemochonk_host_tier_max_chunks(init_mx.per_class, init_mx.class_expert_counts);
            size_t raw_tot_mx = 0;
            for (size_t sb : mx_slots) raw_tot_mx += sb * 512u;
            const size_t tier_rank_b_mx = std::max(raw_tot_mx, max_ch_mx * kChunk);
            const auto ht_mx = nemochonk_plan_host_tier(
                200 * kGiB, 256 * kGiB, tier_rank_b_mx, 2u * raw_tot_mx, 2, 2,
                90u * mx_slots[1], kChunk, 4 * kMiB, false, {}, false, 0.0, 0.0, true, b_mx[0]);
            check(max_ch_mx > raw_tot_mx / kChunk && b_mx[0] > (raw_tot_mx / kChunk) * kChunk &&
                      ht_mx.want_bytes == b_mx[0],
                  "split_host_tier: non-compact MXFP4 runtime ceiling preserves full coordinated grant");
        }

        // (b3) Compact multi-class FITQ2 skewed SizedSlots::place() (256 wide + 256 narrow, 380 VRAM slots,
        //      178 wide prioritized before all 256 narrow -> EXACTLY 78 wide and 54 narrow missing):
        //      verifies coordinated (use_coord=true), multi-node uncoordinated (local_ranks=2, use_coord=false),
        //      proven-full cut, and rebalance guard exemption using the actual finalized flag.
        {
            std::vector<SizedSlots::Size> sk_e(512);
            for (int e = 0; e < 512; ++e) {
                const uint32_t hb = (e < 256) ? uint32_t(12 * kMiB) : uint32_t(28 * kMiB);
                sk_e[size_t(e)] = {0u, hb, hb};
            }
            auto sk_ss = std::make_shared<SizedSlots>(std::move(sk_e), 10);
            std::vector<int> skew_order(512);
            for (int i = 0; i < 178; ++i) skew_order[size_t(i)] = 256 + i;          // 178 wide first
            for (int i = 0; i < 256; ++i) skew_order[size_t(178 + i)] = i;          // all 256 narrow next
            for (int i = 0; i < 78; ++i) skew_order[size_t(434 + i)] = 256 + 178 + i;  // remaining 78 wide
            const auto placed = sk_ss->place(sk_ss->table(380), skew_order);
            int wide_seated = 0, narrow_seated = 0;
            for (int i = 0; i < 512; ++i) {
                if (placed[size_t(i)] == SizedSlots::kFree) continue;
                if (skew_order[size_t(i)] >= 256) ++wide_seated;
                else ++narrow_seated;
            }
            const int wide_missing = 256 - wide_seated;
            const int narrow_missing = 256 - narrow_seated;
            check(wide_missing == 78 && narrow_missing == 54,
                  "split_host_tier: skewed SizedSlots::place reproduces exact 78 wide + 54 narrow missing");
            const std::vector<size_t> sk_slots = {SizedSlots::total(sk_ss->widest())};
            const std::vector<std::shared_ptr<const SizedSlots>> sk_ht = {sk_ss};
            const auto st13 = runtime_finalize_split(
                13 * kChunk, kChunk, 512, 10, sk_slots, sk_ht, {380}, {380}, 1.05, true, true, true, 2);
            const auto pk13 = HostExpertTier::pack_chunk(
                sk_slots, st13.chunk_bytes, 512, st13.use_deficit_class_weights ? st13.tier_vram_slots : std::vector<int>{},
                1.05, st13.tier_cap_chunks, sk_ht);
            const int proven13 = nemochonk_proven_multi_class_need_chunks(
                pk13.per_class, pk13.layer_class_counts, {380}, 512);
            const int wide_cap13 = pk13.per_class[0] * st13.elastic_chunks;
            check(st13.elastic_chunks == 13 && st13.holds_all_chunks == proven13 && proven13 > 13 &&
                      wide_cap13 >= wide_missing,
                  "split_host_tier: skewed compact multi-class preserves 13 chunks and publishes proven worst-case ceiling");

            // Feed the actual finalized `st13.holds_all_chunks` into rebalance guard: free to grow up to
            // `proven13` (never frozen by `near_full_98`), and capped so rebalance never overshoots `proven13`.
            NemoChonkRebalanceRank mc0{13, 60, 4, 900, kChunk, 4 * kGiB, 1 * kGiB};
            NemoChonkRebalanceRank mc1{20, 60, 4, 100, kChunk, 4 * kGiB, 1 * kGiB};
            nemochonk_apply_rebalance_full_guard(mc0, st13.holds_all_chunks, /*near_full_98=*/true, st13.multi_class_estimated);
            nemochonk_apply_rebalance_full_guard(mc1, 0, false, false);
            const auto d_mc = nemochonk_plan_host_tier_rebalance({mc0, mc1}, 12);
            check(mc0.max_chunks == proven13 && d_mc[0] > 0 && d_mc[1] < 0,
                  "rebalance_guard: finalized compact multi-class stays free to grow up to proven ceiling without overshoot");

            // Multi-node uncoordinated host (local_ranks=2, world_ranks=4 -> use_coord=false, high_ht_cap=true):
            // must preserve single-local-rank cut eligibility and keep all 13 chunks (78 wide blocks).
            const auto st_mn = runtime_finalize_split(
                13 * kChunk, kChunk, 512, 10, sk_slots, sk_ht, {380}, {380}, 1.05, true, true, /*use_coord=*/false, /*local_ranks=*/2);
            check(st_mn.elastic_chunks == 13 && st_mn.holds_all_chunks == 0 && st_mn.multi_class_estimated,
                  "split_host_tier: uncoordinated multi-node (local_ranks=2) does not cut skewed compact tier");

            // When granted >= proven_all chunks, finalization safely cuts to proven_all + 1 and locks holds_all.
            const auto pk_even = HostExpertTier::pack_chunk(sk_slots, kChunk, 512, {}, 1.05, 0, sk_ht);
            const int proven_all = nemochonk_proven_multi_class_need_chunks(
                pk_even.per_class, pk_even.layer_class_counts, {380}, 512);
            const auto st_full = runtime_finalize_split(
                size_t(proven_all + 4) * kChunk, kChunk, 512, 10, sk_slots, sk_ht, {380}, {380}, 1.05, true, true, true, 2);
            check(proven_all > 13 && st_full.holds_all_chunks == proven_all &&
                      st_full.elastic_chunks == proven_all + 1 && !st_full.multi_class_estimated,
                  "split_host_tier: compact multi-class cuts and locks holds_all once per-class coverage is proven");
        }

        // (b4) Mixed padded FITQ2-up + MXFP4-down (aux_stride > 0 disables SizedSlots VRAM banks in runtime):
        //      4 layers where sized bank = 25.43 GiB vs unsized widest-slot bank = 28.93 GiB at 28 GiB VRAM
        //      must receive a non-zero HostTier grant when `moe_bank_sized[mi] == 0`.
        {
            std::vector<SizedSlots::Size> aux_e(512);
            for (int e = 0; e < 512; ++e) {
                const uint32_t up_b = (e < 384) ? uint32_t(5 * kMiB) : uint32_t(8 * kMiB);
                const uint32_t dn_b = uint32_t(6816u * 1024u);  // MXFP4 down with aux_stride > 0
                aux_e[size_t(e)] = {0u, up_b, dn_b};
            }
            auto aux_ss = std::make_shared<SizedSlots>(std::move(aux_e), 10);
            const size_t widest_b = SizedSlots::total(aux_ss->widest());  // 14.656 MiB -> 4*512 = 29.31 GiB
            NemoChonkConfig cfg_ax{}; cfg_ax.n_layer = 8; cfg_ax.n_expert = 512; cfg_ax.n_expert_used = 10;
            cfg_ax.layers.resize(8);
            NemoChonkVramPlan vp_ax{}; vp_ax.layer_non_expert_bytes.assign(8, 0u);
            for (int i = 0; i < 8; ++i) {
                cfg_ax.layers[size_t(i)].has_moe = true;
                vp_ax.moe_bank.push_back({widest_b, aux_ss});
            }
            NemoChonkSplitHostTierOpts o_ax{};
            o_ax.host_avail = 64 * kGiB; o_ax.host_total = 128 * kGiB; o_ax.model_total_bytes = 60 * kGiB;
            o_ax.env = parse_host_tier_env("8", "auto", "nemochonk");
            o_ax.moe_banked.assign(8, 1u);
            o_ax.moe_bank_sized.assign(8, 0u);  // MXFP4 down aux_stride > 0 disables VRAM SizedSlots
            o_ax.moe_fitq2.assign(8, 1u);
            const auto b_ax = nemochonk_plan_split_host_tier(
                cfg_ax, vp_ax, {{0u, 4u}, {4u, 8u}}, {28 * kGiB, 28 * kGiB}, o_ax);
            check(b_ax.size() == 2 && b_ax[0] > 0u && b_ax[1] > 0u,
                  "split_host_tier: aux_stride>0 disables sized VRAM bank estimate so partial rank gets non-zero grant");
        }

        // (c) Mixed F32 + quantized on SAME rank (1 F32 + 12 quantized on rank 0, 6 quantized on rank 1, 2 GiB cap):
        //     both planner and runtime use n_banked (12, 6), granting viable chunks to both ranks!
        NemoChonkConfig cfg_mf{}; cfg_mf.n_layer = 19; cfg_mf.n_expert = 512; cfg_mf.n_expert_used = 10;
        cfg_mf.layers.resize(19);
        NemoChonkVramPlan vp_mf{}; vp_mf.layer_non_expert_bytes.assign(19, 0u);
        std::vector<uint8_t> mf_banked(19, 1u);
        mf_banked[0] = 0u;  // layer 0 is direct-VRAM F32
        for (int i = 0; i < 19; ++i) {
            cfg_mf.layers[size_t(i)].has_moe = true;
            vp_mf.moe_bank.push_back({16 * kMiB, nullptr});
        }
        NemoChonkSplitHostTierOpts o_mf{};
        o_mf.host_avail = 40 * kGiB; o_mf.host_total = 64 * kGiB;
        o_mf.env = parse_host_tier_env("2", "auto", "nemochonk");
        o_mf.moe_banked = mf_banked;
        const auto b_mf = nemochonk_plan_split_host_tier(
            cfg_mf, vp_mf, {{0u, 13u}, {13u, 19u}}, {12 * kGiB, 12 * kGiB}, o_mf);
        // Rank 0 has 12 banked layers -> min_total_blocks=120 -> min_bytes=1920 MiB (4 chunks); rank 1 has 6 -> min=64 -> 2 chunks.
        // Under a 2 GiB (4 chunk) cap, rank 0 alone takes 4 chunks (or rank 1 gets >=2): EVERY non-zero grant MUST be >= rank's min_bytes!
        check(b_mf.size() == 2 && (b_mf[0] == 0u || b_mf[0] >= 4 * kChunk) && (b_mf[1] == 0u || b_mf[1] >= 2 * kChunk) &&
                  (b_mf[0] + b_mf[1] == 4 * kChunk),
              "split_host_tier: mixed F32+quantized rank uses n_banked viability without sub-minimum grants");

        // All-F32 rank beside quantized rank yields 100%.
        NemoChonkSplitHostTierOpts o_f32{};
        o_f32.host_avail = 40 * kGiB; o_f32.host_total = 64 * kGiB;
        o_f32.env = parse_host_tier_env("6", "auto", "nemochonk");
        o_f32.moe_banked = {0u, 1u};
        NemoChonkVramPlan vp_f32{}; vp_f32.layer_non_expert_bytes = {100 * kMiB, 100 * kMiB};
        vp_f32.moe_bank = {{16 * kMiB, nullptr}, {16 * kMiB, nullptr}};
        check(nemochonk_plan_split_host_tier(cfg_m, vp_f32, {{0u, 1u}, {1u, 2u}}, {2 * kGiB, 2 * kGiB}, o_f32) ==
                  std::vector<size_t>({0u, 6 * kGiB}),
              "split_host_tier: all-F32 rank yields 100% to quantized peer");

        // (d) Viable chunk rounding, borderline resident rank (tight yields 100%, ample gets viable cushion),
        //     and spill=true -> spill=false context-shrink transition (strictly increases demand).
        NemoChonkConfig cfg_v{}; cfg_v.n_layer = 20; cfg_v.n_expert = 512; cfg_v.n_expert_used = 10;
        cfg_v.layers.resize(20);
        NemoChonkVramPlan vp_v{}; vp_v.layer_non_expert_bytes.assign(20, 0u);
        for (int i = 0; i < 20; ++i) {
            cfg_v.layers[size_t(i)].has_moe = true;
            vp_v.moe_bank.push_back({8 * kMiB, nullptr});
        }
        NemoChonkSplitHostTierOpts o_v{};
        o_v.host_avail = 60 * kGiB; o_v.host_total = 128 * kGiB; o_v.model_total_bytes = 80 * kGiB;
        const auto b_viab = nemochonk_plan_split_host_tier(
            cfg_v, vp_v, {{0u, 10u}, {10u, 20u}}, {40 * kGiB - 64 * kMiB, 40 * kGiB - 64 * kMiB}, o_v);
        check(b_viab[0] >= 2 * kChunk && b_viab[1] >= 2 * kChunk,
              "split_host_tier: small-deficit rank receives >= min_viable (2 chunks)");

        const uint64_t pad10 = 10u * kExpertBankMaxPadding;
        auto o_tight = o_v; o_tight.env = parse_host_tier_env("4", "auto", "nemochonk");
        const auto b_tight = nemochonk_plan_split_host_tier(
            cfg_v, vp_v, {{0u, 10u}, {10u, 20u}}, {40 * kGiB + pad10 + 128 * kMiB, 30 * kGiB}, o_tight);
        check(b_tight[0] == 0u && b_tight[1] == 4 * kGiB,
              "split_host_tier: borderline resident rank yields 100% under tight RAM");
        const auto b_ample = nemochonk_plan_split_host_tier(
            cfg_v, vp_v, {{0u, 10u}, {10u, 20u}}, {40 * kGiB + pad10 + 128 * kMiB, 30 * kGiB}, o_v);
        check(b_ample[0] >= 2 * kChunk && b_ample[1] >= 10 * kGiB,
              "split_host_tier: borderline resident rank gets viable cushion from unused ample surplus");

        // Context-shrink spill=true -> spill=false: on fast-CPU non-FITQ2 ranks (MXFP4 col-major),
        // transient scratch (~768 MiB > 1 chunk) is reclaimed under spill=true and restored under spill=false,
        // while non-fast-CPU ranks keep permanent decode scratch in both regimes.
        NemoChonkVramPlan vp_sp{}; vp_sp.layer_non_expert_bytes.assign(20, 0u);
        for (int i = 0; i < 20; ++i) vp_sp.moe_bank.push_back({16 * kMiB, nullptr});
        NemoChonkSplitHostTierOpts o_sp{};
        o_sp.host_avail = 120 * kGiB; o_sp.host_total = 512 * kGiB; o_sp.model_total_bytes = 160 * kGiB;
        o_sp.cpu_lane_enabled = true;
        o_sp.moe_down_col.assign(20, 2u);
        o_sp.expect_nvme_spill = true;
        const auto b_sp_t = nemochonk_plan_split_host_tier(
            cfg_v, vp_sp, {{0u, 10u}, {10u, 20u}}, {60 * kGiB, 60 * kGiB}, o_sp);
        o_sp.expect_nvme_spill = false;
        const auto b_sp_f = nemochonk_plan_split_host_tier(
            cfg_v, vp_sp, {{0u, 10u}, {10u, 20u}}, {60 * kGiB, 60 * kGiB}, o_sp);
        check(b_sp_f[0] > b_sp_t[0] && b_sp_f[1] > b_sp_t[1],
              "split_host_tier: spill=true -> spill=false transition strictly increases planned demand for transient scratch");
        // Without fast CPU lane, spill=true keeps permanent decode scratch (matching runtime setup_experts()).
        NemoChonkSplitHostTierOpts o_sp_nocpu = o_sp;
        o_sp_nocpu.cpu_lane_enabled = false;
        o_sp_nocpu.expect_nvme_spill = true;
        const auto b_sp_nc_t = nemochonk_plan_split_host_tier(
            cfg_v, vp_sp, {{0u, 10u}, {10u, 20u}}, {60 * kGiB, 60 * kGiB}, o_sp_nocpu);
        o_sp_nocpu.expect_nvme_spill = false;
        const auto b_sp_nc_f = nemochonk_plan_split_host_tier(
            cfg_v, vp_sp, {{0u, 10u}, {10u, 20u}}, {60 * kGiB, 60 * kGiB}, o_sp_nocpu);
        check(b_sp_nc_t == b_sp_nc_f && b_sp_nc_t[0] > b_sp_t[0] && b_sp_nc_t[1] > b_sp_t[1],
              "split_host_tier: disabled CPU keeps permanent decode scratch even when expect_nvme_spill=true");

        // Dense-only rank (0 MoE layers) gets 0, peer with MoE gets full deficit.
        NemoChonkConfig cfg_d{}; cfg_d.n_layer = 4; cfg_d.n_expert = 512; cfg_d.n_expert_used = 10;
        cfg_d.layers.resize(4); cfg_d.layers[2].has_moe = true; cfg_d.layers[3].has_moe = true;
        NemoChonkVramPlan vp_d{}; vp_d.layer_non_expert_bytes.assign(4, 100 * kMiB);
        vp_d.moe_bank = {{16 * kMiB, nullptr}, {16 * kMiB, nullptr}};
        const auto b_dense = nemochonk_plan_split_host_tier(cfg_d, vp_d, {{0u, 2u}, {2u, 4u}}, {4 * kGiB, 4 * kGiB}, o_v);
        check(b_dense[0] == 0u && b_dense[1] >= 10 * kGiB, "split_host_tier: dense-only rank gets 0");
    }

    // 5. Rebalance guard: non-FITQ2 [85%,98%), proven full, 48/50 & 49/50 under-attached recovery,
    //    multi-class compact skewed SizedSlots::place() non-freeze, and detached rank.
    {
        NemoChonkRebalanceRank r0{90, 120, 10, 800, kChunk, 4 * kGiB, 1 * kGiB};
        NemoChonkRebalanceRank r1{90, 120, 10, 200, kChunk, 4 * kGiB, 1 * kGiB};
        nemochonk_apply_rebalance_full_guard(r0, 0, false, false);
        nemochonk_apply_rebalance_full_guard(r1, 0, false, false);
        const auto d_part = nemochonk_plan_host_tier_rebalance({r0, r1}, 12);
        check(d_part[0] > 0 && d_part[1] < 0, "rebalance_guard: non-FITQ2 90% coverage remains free to rebalance");

        NemoChonkRebalanceRank f0{54, 80, 10, 900, kChunk, 4 * kGiB, 1 * kGiB};
        NemoChonkRebalanceRank f1{72, 100, 10, 150, kChunk, 4 * kGiB, 1 * kGiB};
        nemochonk_apply_rebalance_full_guard(f0, 54, true, false);
        nemochonk_apply_rebalance_full_guard(f1, 72, true, false);
        check(nemochonk_plan_host_tier_rebalance({f0, f1}, 12) == std::vector<int>({0, 0}),
              "rebalance_guard: proven full-coverage ranks ignore cold-start miss skew");

        // 48/50 and 49/50 recovery from both ample donor (80/72) and normally trimmed 1-spare donor (73/72):
        // hits exact holds_all (50/50) with zero overshoot, respects donor floor (72), and preserves byte conservation.
        NemoChonkRebalanceRank u48{48, 70, 10, 900, kChunk, 4 * kGiB, 1 * kGiB};
        NemoChonkRebalanceRank u49{49, 70, 10, 900, kChunk, 4 * kGiB, 1 * kGiB};
        NemoChonkRebalanceRank don80{80, 100, 10, 100, kChunk, 4 * kGiB, 1 * kGiB};
        NemoChonkRebalanceRank don73{73, 100, 10, 100, kChunk, 4 * kGiB, 1 * kGiB};
        nemochonk_apply_rebalance_full_guard(u48, 50, false, false);
        nemochonk_apply_rebalance_full_guard(u49, 50, false, false);
        nemochonk_apply_rebalance_full_guard(don80, 72, true, false);
        nemochonk_apply_rebalance_full_guard(don73, 72, true, false);
        check(nemochonk_plan_host_tier_rebalance({u48, don80}, 12) == std::vector<int>({2, -2}),
              "rebalance_guard: 48/50 + 80/72 recovers exact +2/-2 to holds_all without overshoot");
        check(nemochonk_plan_host_tier_rebalance({u49, don80}, 12) == std::vector<int>({1, -1}),
              "rebalance_guard: 49/50 + 80/72 recovers exact +1/-1 to holds_all without overshoot");
        check(nemochonk_plan_host_tier_rebalance({u49, don73}, 12) == std::vector<int>({1, -1}),
              "rebalance_guard: 49/50 + 73/72 (normally trimmed donor) recovers exact +1/-1 to full coverage on both");
        check(nemochonk_plan_host_tier_rebalance({u48, don73}, 12) == std::vector<int>({1, -1}),
              "rebalance_guard: 48/50 + 73/72 transfers last spare chunk without crossing donor floor");

        // Heterogeneous 1-chunk boundary: strict byte conservation (502 MiB donor cannot fund 512 MiB receiver;
        // 512 MiB donor can fund 502 MiB receiver).
        NemoChonkRebalanceRank u49_512{49, 50, 10, 900, kChunk, 4 * kGiB, 1 * kGiB};
        NemoChonkRebalanceRank d73_502{73, 73, 72, 100, 502 * kMiB, 4 * kGiB, 1 * kGiB};
        check(nemochonk_plan_host_tier_rebalance({u49_512, d73_502}, 12) == std::vector<int>({0, 0}),
              "rebalance_guard: 1-chunk heterogeneous boundary rejects transfer violating byte conservation");
        NemoChonkRebalanceRank u49_502{49, 50, 10, 900, 502 * kMiB, 4 * kGiB, 1 * kGiB};
        NemoChonkRebalanceRank d73_512{73, 73, 72, 100, kChunk, 4 * kGiB, 1 * kGiB};
        check(nemochonk_plan_host_tier_rebalance({u49_502, d73_512}, 12) == std::vector<int>({1, -1}),
              "rebalance_guard: 1-chunk heterogeneous boundary allows byte-conserving +1/-1");

        // Heterogeneous 3-rank 1-chunk fallback: hottest rank 0 (512 MiB) cannot be funded by rank 2 (502 MiB),
        // so planner falls through to rank 1 (502 MiB) and transfers {0, +1, -1}.
        NemoChonkRebalanceRank h3_0{49, 50, 10, 520, kChunk, 4 * kGiB, 1 * kGiB};
        NemoChonkRebalanceRank h3_1{49, 50, 10, 450, 502 * kMiB, 4 * kGiB, 1 * kGiB};
        NemoChonkRebalanceRank h3_2{73, 73, 72, 30, 502 * kMiB, 4 * kGiB, 1 * kGiB};
        check(nemochonk_plan_host_tier_rebalance({h3_0, h3_1, h3_2}, 12) == std::vector<int>({0, 1, -1}),
              "rebalance_guard: 3-rank heterogeneous 1-chunk fallback skips unfundable rank 0 and funds rank 1");

        // Alternate-donor 1-chunk fallback: rank 1 has higher surplus (0.09) but fails >= 2 damping away from
        // 1-chunk boundary; rank 2 has 1 transferable chunk (surplus 0.07) and passes boundary damping -> {+1,0,-1}.
        NemoChonkRebalanceRank ad0{16, 18, 4, 480, kChunk, 4 * kGiB, 1 * kGiB};
        NemoChonkRebalanceRank ad1{19, 28, 6, 290, kChunk, 4 * kGiB, 1 * kGiB};
        NemoChonkRebalanceRank ad2{15, 15, 14, 230, kChunk, 4 * kGiB, 1 * kGiB};
        check(nemochonk_plan_host_tier_rebalance({ad0, ad1, ad2}, 12) == std::vector<int>({1, 0, -1}),
              "rebalance_guard: 1-chunk fallback skips damped multi-chunk donor and selects boundary-eligible donor");

        // Non-compact multi-class MXFP4 with aggregate >= 98% coverage but 1+ chunks short of exact full coverage:
        // finalization publishes the exact `holds_all_chunks > elastic_chunks` ceiling so rebalance stays free to
        // grow to 100% coverage while NEVER overshooting past `holds_all_chunks` and robbing peers!
        {
            const std::vector<size_t> nc_mx = {
                size_t(13056) * 1024u, size_t(15232) * 1024u, size_t(15232) * 1024u, size_t(15232) * 1024u,
                size_t(15232) * 1024u, size_t(15232) * 1024u, size_t(15232) * 1024u, size_t(15232) * 1024u,
                size_t(15232) * 1024u};
            const std::vector<int> vram_nc(9, 100);
            const auto st_nc = runtime_finalize_split(
                104 * kChunk, kChunk, 512, 10, nc_mx, std::vector<std::shared_ptr<const SizedSlots>>(9),
                vram_nc, vram_nc, 1.0, false, false, true, 2);
            const auto pk_nc = HostExpertTier::pack_chunk(
                nc_mx, st_nc.chunk_bytes, 512,
                st_nc.use_deficit_class_weights ? st_nc.tier_vram_slots : std::vector<int>{},
                1.0, st_nc.tier_cap_chunks, {});
            const int exact_nc = nemochonk_tier_need_chunks(
                host_tier_coalesce_size_classes(nc_mx, 1.0), pk_nc.per_layer, vram_nc, 512);
            check(exact_nc > 104 && st_nc.holds_all_chunks == exact_nc && st_nc.elastic_chunks == 104,
                  "rebalance_guard: under-covered non-compact multi-class publishes exact holds_all ceiling");
            NemoChonkRebalanceRank ncm0{104, 150, 10, 900, kChunk, 4 * kGiB, 1 * kGiB};
            NemoChonkRebalanceRank ncm1{104, 150, 10, 100, kChunk, 4 * kGiB, 1 * kGiB};
            nemochonk_apply_rebalance_full_guard(ncm0, st_nc.holds_all_chunks, /*near_full_98=*/true, st_nc.multi_class_estimated);
            nemochonk_apply_rebalance_full_guard(ncm1, 0, false, false);
            const auto d_ncm = nemochonk_plan_host_tier_rebalance({ncm0, ncm1}, 12);
            check(ncm0.max_chunks == exact_nc && d_ncm[0] > 0 && 104 + d_ncm[0] <= exact_nc && d_ncm[1] == -d_ncm[0],
                  "rebalance_guard: under-covered non-compact multi-class grows without overshooting exact_nc");

            // 1-chunk-short multi-class rank (55 vs 56) caps growth at exact +1 instead of overshooting (+9).
            NemoChonkRebalanceRank near0{55, 82, 10, 847, kChunk, 4 * kGiB, 1 * kGiB};
            NemoChonkRebalanceRank peer2{71, 105, 14, 351, kChunk, 4 * kGiB, 1 * kGiB};
            nemochonk_apply_rebalance_full_guard(near0, 56, /*near_full_98=*/true, /*multi_class_estimated=*/true);
            nemochonk_apply_rebalance_full_guard(peer2, 72, /*near_full_98=*/true, /*multi_class_estimated=*/true);
            const auto d_near = nemochonk_plan_host_tier_rebalance({near0, peer2}, 12);
            check(near0.max_chunks == 56 && d_near == std::vector<int>({1, -1}),
                  "rebalance_guard: 1-chunk-short rank caps growth at exact +1 instead of overshooting and robbing peer");

            // Single-class rank at >= 98% coverage but 1 chunk below exact full coverage (71/72, 99.22%):
            // retains the finite growth ceiling (`max_chunks = 72`) AND protects donor floor (`min_viable = 71`)
            // so a noisier partial peer (`66/80`) cannot drain it from 99.2% down to 89.8%.
            const std::vector<size_t> sc_slots(8, 16 * kMiB);
            const std::vector<int> sc_fl0(8, 224), sc_fl1(8, 192);
            const auto st_sc0 = runtime_finalize_split(
                71 * kChunk, kChunk, 512, 10, sc_slots, std::vector<std::shared_ptr<const SizedSlots>>(8),
                sc_fl0, sc_fl0, 1.0, false, true, true, 2);
            const auto st_sc1 = runtime_finalize_split(
                66 * kChunk, kChunk, 512, 10, sc_slots, std::vector<std::shared_ptr<const SizedSlots>>(8),
                sc_fl1, sc_fl1, 1.0, false, true, true, 2);
            const size_t sc_tot = 8u * 512u * 16u * kMiB;
            const size_t sc_vram0 = 8u * 224u * 16u * kMiB;
            const bool sc0_partial = host_tier_partial_ram(71 * kChunk, sc_tot, sc_vram0);
            const bool sc0_near_full = !nemochonk_host_tier_scan_guard(71 * kChunk, sc_tot, sc_vram0, sc0_partial);
            check(st_sc0.holds_all_chunks == 72 && !st_sc0.multi_class_estimated && sc0_near_full &&
                      st_sc1.holds_all_chunks == 80,
                  "rebalance_guard: single-class 71/72 publishes holds_all=72 with near_full_98=true");
            NemoChonkRebalanceRank sc0{71, 106, 3, 100, kChunk, 4 * kGiB, 1 * kGiB};
            NemoChonkRebalanceRank sc1{66, 99, 3, 900, kChunk, 4 * kGiB, 1 * kGiB};
            nemochonk_apply_rebalance_full_guard(sc0, st_sc0.holds_all_chunks, sc0_near_full, st_sc0.multi_class_estimated);
            nemochonk_apply_rebalance_full_guard(sc1, st_sc1.holds_all_chunks, false, st_sc1.multi_class_estimated);
            check(sc0.max_chunks == 72 && sc0.min_viable == 71 &&
                      nemochonk_plan_host_tier_rebalance({sc0, sc1}, 12) == std::vector<int>({0, 0}),
                  "rebalance_guard: single-class 71/72 preserves donor floor (no {-12,+12} drain) while allowing +1 growth");
            // Still allows +1 growth on sc0 from a genuine surplus donor (81/80).
            NemoChonkRebalanceRank sc0_hot{71, 106, 3, 900, kChunk, 4 * kGiB, 1 * kGiB};
            NemoChonkRebalanceRank sc_sur{81, 106, 3, 100, kChunk, 4 * kGiB, 1 * kGiB};
            nemochonk_apply_rebalance_full_guard(sc0_hot, st_sc0.holds_all_chunks, sc0_near_full, st_sc0.multi_class_estimated);
            nemochonk_apply_rebalance_full_guard(sc_sur, 80, true, false);
            check(nemochonk_plan_host_tier_rebalance({sc0_hot, sc_sur}, 12) == std::vector<int>({1, -1}),
                  "rebalance_guard: single-class 71/72 can still grow +1 to 72 from genuine surplus donor");
        }

        // Normal multi-chunk damping away from 1-chunk boundaries: raw_recv == 1 stays no-op when both have >= 2 room/slack.
        NemoChonkRebalanceRank dm0{25, 60, 5, 580, kChunk, 4 * kGiB, 1 * kGiB};  // gap 0.08 -> 0.35*0.08*50 = 1.4 -> raw=1
        NemoChonkRebalanceRank dm1{25, 60, 5, 420, kChunk, 4 * kGiB, 1 * kGiB};
        check(nemochonk_plan_host_tier_rebalance({dm0, dm1}, 12) == std::vector<int>({0, 0}),
              "rebalance_guard: preserves normal >= 2 multi-chunk damping away from 1-chunk boundaries");

        NemoChonkRebalanceRank nf{60, 90, 10, 500, kChunk, 4 * kGiB, 1 * kGiB};
        nemochonk_apply_rebalance_full_guard(nf, 0, true, false);
        check(nf.max_chunks == 60 && nf.min_viable == 60, "rebalance_guard: single-class near_full_98 protects rank");

        NemoChonkRebalanceRank det{0, 60, 10, 500, kChunk, 4 * kGiB, 1 * kGiB};
        nemochonk_apply_rebalance_full_guard(det, 50, true, false);
        check(det.max_chunks == 60 && det.min_viable == 10, "rebalance_guard: detached rank is untouched");
    }

    // Fast-CPU FITQ2 decode transient scratch reclamation in coordinated split planning:
    // Mirrors runtime `setup_experts()` reclaiming permanent decode scratch into `sw_transient_slots`
    // via `nemochonk_reclaim_decode_scratch(all_fast_cpu_decode, est_nvme_spill, fitq2_experts)`.
    {
        constexpr size_t kFq2Slot = 9686016u;
        constexpr size_t kMtpSlot = 11698176u;
        NemoChonkConfig cfg_fq{};
        cfg_fq.n_layer = 16; cfg_fq.n_expert = 512; cfg_fq.n_expert_used = 10;
        cfg_fq.moe_latent_dim = 2048; cfg_fq.has_mtp = true;
        cfg_fq.layers.resize(16);
        for (int i = 0; i < 16; ++i) cfg_fq.layers[size_t(i)].has_moe = true;
        NemoChonkVramPlan vp_fq{};
        vp_fq.layer_non_expert_bytes.assign(16, 0u);
        vp_fq.moe_bank.assign(16, {kFq2Slot, nullptr});
        vp_fq.moe_bank.push_back({kMtpSlot, nullptr});
        const std::vector<LayerRange> rng_fq = {{0u, 8u}, {8u, 16u}};
        const std::vector<uint64_t> vram_fq = {uint64_t(17200) * kMiB, uint64_t(19800) * kMiB};

        NemoChonkSplitHostTierOpts o_base{};
        o_base.host_avail = 200 * kGiB; o_base.host_total = 256 * kGiB; o_base.model_total_bytes = 82 * kGiB;
        o_base.expect_nvme_spill = false;
        o_base.env = parse_host_tier_env("110", "auto", "nemochonk");
        o_base.pf_chunk = 512;
        o_base.cpu_lane_enabled = true;
        o_base.moe_fitq2.assign(17, 1u); o_base.moe_fitq2[16] = 0u;
        o_base.moe_down_col.assign(17, 0u); o_base.moe_down_col[16] = 2u;  // eligible MXFP4 MTP

        NemoChonkSplitHostTierOpts o_fast = o_base;
        o_fast.moe_fast_fitq2 = o_base.moe_fitq2;
        auto plan_fq = [&](const NemoChonkSplitHostTierOpts & o) {
            return nemochonk_plan_split_host_tier(cfg_fq, vp_fq, rng_fq, vram_fq, o);
        };
        auto plan_mut = [&](auto fn) {
            auto o = o_fast;
            fn(o);
            return plan_fq(o);
        };

        const auto b_scalar = plan_fq(o_base);
        const auto b_fast = plan_fq(o_fast);
        check(b_scalar.size() == 2u && b_fast.size() == 2u &&
                  b_fast[0] < b_scalar[0] && b_fast[1] < b_scalar[1],
              "split_host_tier: fast-CPU FITQ2 reclaims decode transient scratch on both pure FITQ2 and FITQ2+MXFP4-MTP ranks");

        // Tight (non-cushioned) runtime replay through runtime_finalize_split (including runtime MTP <75%
        // weighting halving): proves reclaimed exact `need_c` covers 100% with 0 permanent decode scratch,
        // and would fall short if permanent decode scratch were still subtracted.
        const size_t cpu_v = nemochonk_cpu_pf_max_asg(512, 10, kNemoChonkCpuSmallMax) * (size_t(2048) * 2u + sizeof(int));
        for (size_t r = 0; r < 2; ++r) {
            const bool is_r1 = (r == 1);
            std::vector<LayerBankBytes> rb;
            std::vector<size_t> rs;
            size_t raw_tot = 0, max_sb = 0, min_b = 0;
            for (uint32_t blk = rng_fq[r].lo; blk < rng_fq[r].hi; ++blk) {
                rb.push_back(vp_fq.moe_bank[blk]);
                rs.push_back(vp_fq.moe_bank[blk].slot);
            }
            if (is_r1) { rb.push_back(vp_fq.moe_bank[16]); rs.push_back(kMtpSlot); }
            for (size_t i = 0; i < rs.size(); ++i) {
                raw_tot += rs[i] * size_t(cfg_fq.n_expert);
                max_sb = std::max(max_sb, rs[i]);
                min_b += rb[i].at(10);
            }
            const size_t chunk_r = nemochonk_trim_homogeneous_chunk_bytes(kChunk, raw_tot, rs, max_sb, false);
            check(b_fast[r] > 4u * chunk_r, "split_host_tier: fast-CPU FITQ2 grant exceeds 4-chunk low-cap cushion");
            const size_t tight_b = b_fast[r] - 4u * chunk_r;
            const size_t side = cpu_v + (is_r1 ? kMtpSlot : 0u);
            const size_t va_no_scr = size_t(vram_fq[r]) - rb.size() * kExpertBankMaxPadding - (size_t(16) << 20) -
                                     side - ((tight_b + kGiB - 1u) >> 30) * (size_t(4) << 20);
            std::vector<double> sp_w(rb.size(), is_r1 ? 1.0 : 0.0);
            if (is_r1) sp_w.back() = nemochonk_mtp_vram_spread(/*expect_nvme_spill=*/false, true);
            const auto sp_no_scr = expert_layer_slots(va_no_scr, rb, sp_w, 10, 512);
            std::vector<int> wt_slots = sp_no_scr.slots;
            if (is_r1 && wt_slots.back() < (512 * 3) / 4) wt_slots.back() /= 2;
            const auto st_ok = runtime_finalize_split(
                tight_b, chunk_r, 512, 10, rs, {}, wt_slots, sp_no_scr.slots,
                kHostTierDefaultCoalesceRatio, true, /*high_ht_cap=*/false, /*use_coord=*/true, 2);
            const auto pk_ok = HostExpertTier::pack_chunk(
                rs, st_ok.chunk_bytes, 512, st_ok.use_deficit_class_weights ? st_ok.tier_vram_slots : std::vector<int>{},
                kHostTierDefaultCoalesceRatio, st_ok.tier_cap_chunks, {});
            const auto cls_b = host_tier_coalesce_size_classes(rs, kHostTierDefaultCoalesceRatio);
            const int need_no_scr = nemochonk_tier_need_chunks(cls_b, pk_ok.per_layer, sp_no_scr.slots, 512);
            check(st_ok.holds_all_chunks > 0 && st_ok.elastic_chunks >= need_no_scr &&
                      need_no_scr <= int(tight_b / chunk_r),
                  "split_host_tier: tight fast-CPU FITQ2 grant covers 100% with 0 permanent decode scratch");

            const int scr_s = nemochonk_transient_scratch_slots(va_no_scr - min_b, max_sb, kExpertBankMaxPadding, 512, 10);
            const size_t va_with_scr = va_no_scr - (max_sb * size_t(scr_s) + kExpertBankMaxPadding);
            const auto sp_scr = expert_layer_slots(va_with_scr, rb, sp_w, 10, 512);
            std::vector<int> wt_scr = sp_scr.slots;
            if (is_r1 && wt_scr.back() < (512 * 3) / 4) wt_scr.back() /= 2;
            const auto st_scr = runtime_finalize_split(
                tight_b, chunk_r, 512, 10, rs, {}, wt_scr, sp_scr.slots,
                kHostTierDefaultCoalesceRatio, true, /*high_ht_cap=*/false, /*use_coord=*/true, 2);
            check(st_scr.holds_all_chunks == 0 || st_scr.holds_all_chunks > int(tight_b / chunk_r),
                  "split_host_tier: tight fast-CPU FITQ2 grant fails 100% coverage if permanent scratch is subtracted");
        }

        // Ineligible layer on rank 0 (fast_fitq2=0) or rank 1 (MXFP4 MTP down_col=1) disables reclaim ONLY on that rank.
        const auto b_bad0 = plan_mut([](auto & o) { o.moe_fast_fitq2[0] = 0u; });
        check(b_bad0[0] == b_scalar[0] && b_bad0[1] == b_fast[1],
              "split_host_tier: single ineligible FITQ2 layer disables scratch reclaim only on that rank");

        const auto b_bad1 = plan_mut([](auto & o) { o.moe_down_col[16] = 1u; });
        check(b_bad1[0] == b_fast[0] && b_bad1[1] > b_fast[1],
              "split_host_tier: ineligible MXFP4 MTP layer disables fast-CPU scratch reclaim on rank 1");

        // Disabled CPU lane, scalar FITQ2, or ineligible mixed layer keep permanent scratch even when spill=true.
        const auto b_nocpu = plan_mut([](auto & o) { o.cpu_lane_enabled = false; });
        check(b_nocpu[0] > b_fast[0] && b_nocpu[1] > b_fast[1],
              "split_host_tier: cpu_lane_enabled=false keeps permanent decode scratch even when moe_fast_fitq2 is set");

        const auto b_spill_scalar = plan_mut([](auto & o) {
            o.expect_nvme_spill = true;
            o.moe_fast_fitq2.assign(17, 0u);
        });
        const auto b_spill_fast = plan_mut([](auto & o) { o.expect_nvme_spill = true; });
        const auto b_spill_nocpu = plan_mut([](auto & o) {
            o.expect_nvme_spill = true;
            o.cpu_lane_enabled = false;
        });
        const auto b_spill_bad0 = plan_mut([](auto & o) {
            o.expect_nvme_spill = true;
            o.moe_fast_fitq2[0] = 0u;
        });
        check(b_spill_scalar[0] > b_spill_fast[0] && b_spill_scalar[1] > b_spill_fast[1] &&
                  b_spill_nocpu[0] > b_spill_fast[0] && b_spill_nocpu[1] > b_spill_fast[1] &&
                  b_spill_bad0[0] == b_spill_scalar[0] && b_spill_bad0[1] == b_spill_fast[1],
              "split_host_tier: expect_nvme_spill=true keeps permanent scratch on scalar/disabled/ineligible ranks");

        // Defensive gating: spurious moe_fast_fitq2=1 on a non-FITQ2 layer (moe_fitq2=0) does NOT reclaim scratch.
        const auto b_spurious = plan_mut([](auto & o) {
            o.moe_fitq2[0] = 0u;  // layer 0 not FITQ2 despite moe_fast_fitq2[0]=1
        });
        check(b_spurious[0] == b_scalar[0] && b_spurious[1] == b_fast[1],
              "split_host_tier: moe_fast_fitq2 on non-FITQ2 layer is ignored and keeps permanent scratch");

        // MXFP4-only fast-CPU ranks (rank_fitq2=false, moe_down_col=2): keep permanent scratch under no-spill
        // and reclaim under spill (Rank 1 compared at matching spill=true so mtp_spread=3.4 stays identical).
        const auto b_mx_nospill = plan_mut([](auto & o) {
            o.moe_fitq2.assign(17, 0u);
            o.moe_fast_fitq2.assign(17, 0u);
            o.moe_down_col.assign(17, 2u);
        });
        const auto b_mx_spill = plan_mut([](auto & o) {
            o.expect_nvme_spill = true;
            o.moe_fitq2.assign(17, 0u);
            o.moe_fast_fitq2.assign(17, 0u);
            o.moe_down_col.assign(17, 2u);
        });
        const auto b_mx_spill_bad1 = plan_mut([](auto & o) {
            o.expect_nvme_spill = true;
            o.moe_fitq2.assign(17, 0u);
            o.moe_fast_fitq2.assign(17, 0u);
            o.moe_down_col.assign(17, 2u);
            o.moe_down_col[16] = 1u;
        });
        check(b_mx_nospill[0] > b_mx_spill[0] && b_mx_spill_bad1[0] == b_mx_spill[0] &&
                  b_mx_spill_bad1[1] > b_mx_spill[1],
              "split_host_tier: MXFP4-only fast-CPU rank keeps decode scratch under no-spill and reclaims under spill");

        // nemochonk_inspect_split_moe 6-arg call populates fast_fitq2 for banked FITQ2 only and mixes into layout_digest.
        GgufFile g_fq{};
        NemoChonkConfig cfg_i{};
        cfg_i.n_layer = 2; cfg_i.n_expert = 8; cfg_i.n_expert_used = 2; cfg_i.has_mtp = true;
        cfg_i.layers.resize(2);
        cfg_i.layers[0].has_moe = true; cfg_i.layers[1].has_moe = true;
        auto add_pair = [&](const std::string & up_n, const std::string & dn_n, uint32_t ty) {
            GgufTensor tu{}; tu.type = ty; tu.bytes = 1024u; tu.ne = {64u, 64u, 8u};
            GgufTensor td = tu;
            g_fq.tensors[up_n] = std::move(tu);
            g_fq.tensors[dn_n] = std::move(td);
        };
        add_pair(nemochonk_tensor_name(cfg_i, 0, NemoChonkRole::FfnUpExps),
                 nemochonk_tensor_name(cfg_i, 0, NemoChonkRole::FfnDownExps), GGML_FITQ2_EXPS);
        add_pair(nemochonk_tensor_name(cfg_i, 1, NemoChonkRole::FfnUpExps),
                 nemochonk_tensor_name(cfg_i, 1, NemoChonkRole::FfnDownExps), GGML_F32);
        add_pair(nemochonk_mtp_tensor_name(cfg_i, NemoChonkRole::FfnUpExps),
                 nemochonk_mtp_tensor_name(cfg_i, NemoChonkRole::FfnDownExps), GGML_MXFP4);
        const auto m_off = nemochonk_inspect_split_moe(g_fq, cfg_i, true);
        const auto m_on = nemochonk_inspect_split_moe(
            g_fq, cfg_i, true, split_ht_default_proj_has_aux, split_ht_default_down_col,
            [](const GgufTensor &, const GgufTensor &) noexcept -> bool { return true; });
        check(m_on.banked == std::vector<uint8_t>({1u, 0u, 1u}) &&
                  m_off.fast_fitq2 == std::vector<uint8_t>({0u, 0u, 0u}) &&
                  m_on.fast_fitq2 == std::vector<uint8_t>({1u, 0u, 0u}) &&
                  m_on.layout_digest != m_off.layout_digest,
              "inspect_split_moe: fast_fitq2 tracks banked FITQ2 layers only (excluding F32 and MXFP4 MTP) and mixes into layout_digest");
    }

    {
        // In-VRAM streams super-window resilience, A8 dev arena sizing, host gates, and external scratch borrow.
        constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
        constexpr int kMaxI32 = std::numeric_limits<int>::max();
        const uint64_t dev_fp16 = nemochonk_super_prefill_dev_bytes(6656, 1536, 10, 5120, 512, 512, false);
        const uint64_t dev_a8 = nemochonk_super_prefill_dev_bytes(6656, 1536, 10, 5120, 512, 512, true);
        // Conservative all_a8 estimate must exceed actual FITQ2 block-128 activation storage (L + (L/128)*8 B/row).
        const uint64_t min_a8_payload = uint64_t(6656) * (1536u * 4u + 1536u + (1536u / 128u) * 8u + 10u * 4u);
        check(dev_a8 < dev_fp16 && dev_a8 > min_a8_payload &&
                  nemochonk_super_prefill_dev_bytes(kMaxI32, kMaxI32, kMaxI32, kMaxI32, kMaxI32, kMaxI32, false) == kMaxU64 &&
                  nemochonk_super_prefill_dev_bytes(kMaxI32, kMaxI32, kMaxI32, kMaxI32, kMaxI32, kMaxI32, true) == kMaxU64,
              "super_prefill_dev_bytes: all_a8 upper-bounds FITQ2 shared A8 arena and saturates on INT_MAX overflow");

        check(nemochonk_super_streams_vram_bytes(0, 5632, 3) == 0u &&
                  nemochonk_super_streams_vram_bytes(6656, 5632, 3) == uint64_t(6656) * 3u * 5632u * 4u &&
                  nemochonk_super_streams_vram_bytes(kMaxI32, kMaxI32, kMaxI32) == kMaxU64,
              "super_streams_vram_bytes: exact FP32 stream buffer size, zero on non-positive, saturates on overflow");

        const uint64_t slot9m = uint64_t(9437184);  // ~9 MiB Flash FITQ2 slot
        const uint64_t scr16 = nemochonk_super_ext_scratch_bytes(16, slot9m);
        check(nemochonk_super_ext_scratch_bytes(1, slot9m) == 0u &&
                  nemochonk_super_ext_scratch_bytes(17, slot9m) == scr16 &&
                  scr16 == 16u * slot9m + 6u * (uint64_t(65536) + 256u) &&
                  nemochonk_super_ext_scratch_bytes(2, kMaxU64) == kMaxU64,
              "super_ext_scratch_bytes: rounds odd slots down, adds 6-piece align pad, and saturates on overflow");

        // External transient scratch borrow steps down evenly above borrow_pad.
        check(nemochonk_borrow_ext_scratch_slots(40, slot9m, uint64_t(800) << 20, uint64_t(200) << 20) == 40 &&
                  nemochonk_borrow_ext_scratch_slots(40, slot9m, uint64_t(300) << 20, uint64_t(200) << 20) == 10 &&
                  nemochonk_borrow_ext_scratch_slots(40, slot9m, uint64_t(210) << 20, uint64_t(200) << 20) == 0 &&
                  nemochonk_borrow_ext_scratch_slots(40, slot9m, uint64_t(200) << 20, uint64_t(200) << 20) == 0,
              "borrow_ext_scratch_slots: selects max even slot count fitting above borrow_pad");

        // Unified total VRAM predicate + keep_pad saturation + host fit gates.
        check(nemochonk_super_in_vram_keep_pad(0u, 0u, 0u, 0u) == kNemoChonkInVramKeepFloorBytes &&
                  nemochonk_super_in_vram_keep_pad(0u, 0u, 0u, kNemoChonkUnifiedSystemFloor) ==
                      kNemoChonkUnifiedSystemFloor + kNemoChonkInVramKeepFloorBytes &&
                  nemochonk_super_in_vram_keep_pad(kMaxU64, 1u, 1u, 1u) == kMaxU64 &&
                  nemochonk_super_in_vram_total_vram_bytes(0, 512, 5632, 3, 1536, 10, 512, true, 0u, 0u) == kMaxU64 &&
                  nemochonk_super_in_vram_total_vram_bytes(512, 512, 0, 3, 1536, 10, 512, true, 0u, 0u) == kMaxU64 &&
                  nemochonk_super_in_vram_total_vram_bytes(kMaxI32, kMaxI32, 5632, 3, 1536, 10, 512, true, 0u, 0u) == kMaxU64,
              "super_in_vram_total_vram_bytes: honors floor/shared_floor and returns UINT64_MAX on invalid dims or overflow");

        check(nemochonk_in_vram_host_fits(0u, 0u, 0u) &&
                  !nemochonk_in_vram_host_fits(uint64_t(512) << 10, 0u, uint64_t(256) << 10) &&
                  nemochonk_in_vram_host_fits(uint64_t(2) << 20, 0u, uint64_t(256) << 10) &&
                  !nemochonk_in_vram_host_fits(uint64_t(20) << 20, uint64_t(8) << 20, 0u) &&
                  nemochonk_in_vram_host_fits(uint64_t(48) << 20, uint64_t(8) << 20, 0u),
              "in_vram_host_fits: allows 0-growth warm cache and enforces warm (1 MiB) vs cold (32 MiB) spare");

        // Guarded NVMe staging ring host admission (discrete cgroup vs unified memory).
        check(!nemochonk_super_nvme_ring_fits(24, slot9m, uint64_t(300) << 20, uint64_t(900) << 20, 0u) &&
                  nemochonk_super_nvme_ring_fits(12, slot9m, uint64_t(300) << 20, uint64_t(900) << 20, 0u) &&
                  nemochonk_super_nvme_ring_fits(24, slot9m, uint64_t(600) << 20, uint64_t(1800) << 20, 0u) &&
                  !nemochonk_super_nvme_ring_fits(24, slot9m, uint64_t(8) << 30, uint64_t(8) << 30, kNemoChonkUnifiedSystemFloor) &&
                  nemochonk_super_nvme_ring_fits(24, slot9m, uint64_t(9) << 30, uint64_t(9) << 30, kNemoChonkUnifiedSystemFloor),
              "super_nvme_ring_fits: blocks unbudgeted cold NVMe ring pinning under tight discrete or unified RAM");

        // Pass re-splitting and tight-host VRAM-only admission -> failed VRAM alloc step-down regression.
        const uint64_t fb_6656 = nemochonk_super_prefill_host_bytes(6656, 5632, 3, 10, 512, 0u, false);
        check(!nemochonk_super_host_fallback_fits(fb_6656, uint64_t(40) << 20, uint64_t(40) << 20, 0u) &&
                  nemochonk_super_host_fallback_fits(fb_6656, uint64_t(1) << 30, uint64_t(1) << 30, 0u) &&
                  !nemochonk_super_host_fallback_fits(fb_6656, uint64_t(2) << 30, uint64_t(2) << 30, kNemoChonkUnifiedSystemFloor) &&
                  nemochonk_super_step_down_vram_streams(6656, 512, 0u, [](int w) { return w <= 3072; }) == 3072 &&
                  nemochonk_super_step_down_vram_streams(6656, 512, 0u, [](int) { return false; }) == 512 &&
                  nemochonk_super_step_down_vram_streams(6656, 512, kNemoChonkUnifiedSystemFloor, [](int) { return true; }) == 512,
              "super_step_down_vram_streams: blocks unaffordable h_host fallback and steps down cleanly to VRAM or chunk");
        const auto sp_4k = nemochonk_split_passes_to_cap(19540, 512, 4096);
        const auto sp_1c = nemochonk_split_passes_to_cap(19540, 512, 512);
        const auto sum_v = [](const std::vector<int> & v) {
            int64_t s = 0;
            for (int x : v) s += x;
            return s;
        };
        check(sp_4k.size() == 5u && sum_v(sp_4k) == 19540 &&
                  *std::max_element(sp_4k.begin(), sp_4k.end()) <= 4096 &&
                  sp_1c.size() == 39u && sum_v(sp_1c) == 19540 &&
                  *std::max_element(sp_1c.begin(), sp_1c.end()) <= 512,
              "split_passes_to_cap: balances downgraded super-window passes cleanly down to single-chunk cap");

        // Discrete GPU under tight MemAvailable (e.g. high Linux watermark_scale_factor): falls back to in-VRAM super-window.
        const uint64_t free_1g = uint64_t(1100) << 20;
        const uint64_t host_64m = uint64_t(64) << 20;
        const int w_6656 = nemochonk_choose_in_vram_super_window(
            6656, 512, 32768, 5632, 3, 1536, 10, free_1g, 0u, scr16, 512, true, false, host_64m, 0u, 0u, 0u);
        check(w_6656 == 6656,
              "choose_in_vram_super_window: 6656-token pass fits in-VRAM on 1.1 GiB free discrete GPU");

        const int w_cap = nemochonk_choose_in_vram_super_window(
            19540, 512, 32768, 5632, 3, 1536, 10, uint64_t(2) << 30, 0u, scr16, 512, true, false, host_64m, 0u, 0u, 0u);
        check(w_cap == kNemoChonkInVramStreamsMaxTokens,
              "choose_in_vram_super_window: caps multi-chunk in-VRAM window at kNemoChonkInVramStreamsMaxTokens (8192)");

        const int w_step = nemochonk_choose_in_vram_super_window(
            19540, 512, 32768, 5632, 3, 1536, 10, uint64_t(750) << 20, 0u, scr16, 512, true, false, host_64m, 0u, 0u, 0u);
        check(w_step >= 1024 && w_step < 6656 && (w_step % 512) == 0,
              "choose_in_vram_super_window: steps down cleanly to largest chunk-aligned width fitting free VRAM");

        // Warm pinned_ids cache (4096 * 10) allows step-down from 8192 to 4096 even when avail_host == 0.
        const int w_warm_id = nemochonk_choose_in_vram_super_window(
            19540, 512, 32768, 5632, 3, 1536, 10, uint64_t(2) << 30, 0u, scr16, 512, true, false, 0u, 0u, 40960u, 0u);
        check(w_warm_id == 4096,
              "choose_in_vram_super_window: evaluates pinned_ids growth per candidate width (8192 -> 4096 at avail_host=0)");

        // Unified memory (shared_floor > 0), invalid dims, overflow, and cold host-OOM must NEVER bypass host guard.
        check(nemochonk_choose_in_vram_super_window(
                  6656, 512, 32768, 5632, 3, 1536, 10, uint64_t(16) << 30, 0u, scr16, 512, true, false,
                  host_64m, 0u, 0u, kNemoChonkUnifiedSystemFloor) == 0 &&
                  nemochonk_choose_in_vram_super_window(
                      6656, 512, 32768, 5632, 3, 1536, 10, uint64_t(2) << 30, 0u, scr16, 512, true, false,
                      0u, uint64_t(4) << 20, 0u, 0u) == 0 &&
                  nemochonk_choose_in_vram_super_window(
                      6656, 512, 32768, 0, 3, 1536, 10, uint64_t(2) << 30, 0u, scr16, 512, true, false,
                      host_64m, 0u, 0u, 0u) == 0 &&
                  nemochonk_choose_in_vram_super_window(
                      kMaxI32, kMaxI32, kMaxI32, 5632, 3, 1536, 10, uint64_t(2) << 30, 0u, scr16, 512, true, true,
                      host_64m, 0u, 0u, 0u) == 0,
              "choose_in_vram_super_window: rejects unified memory, cold host-OOM, non-positive dims, and INT_MAX overflow");

        // Single-chunk in-VRAM mode reuses streams_buf (0 stream VRAM) and respects allow_single_chunk + min threshold.
        check(nemochonk_choose_in_vram_super_window(
                  431, 512, 32768, 5632, 3, 1536, 10, uint64_t(512) << 20, 0u, scr16, 512, true, true, host_64m, 0u, 0u, 0u) == 431 &&
                  nemochonk_choose_in_vram_super_window(
                      431, 512, 32768, 5632, 3, 1536, 10, uint64_t(512) << 20, 0u, scr16, 512, true, false, host_64m, 0u, 0u, 0u) == 0 &&
                  nemochonk_choose_in_vram_super_window(
                      16, 512, 32768, 5632, 3, 1536, 10, uint64_t(512) << 20, 0u, scr16, 512, true, true, host_64m, 0u, 0u, 0u) == 0,
              "choose_in_vram_super_window: single-chunk mode honors allow_single_chunk and min threshold");
    }
}

}  // namespace nemochonk_plan_tests
