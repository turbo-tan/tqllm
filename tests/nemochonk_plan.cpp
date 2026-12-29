// Pure CPU unit tests for NemoChonk planner helpers and calibrated CPU/GPU HostTier co-execution (#265).
#include "host_expert_tier.hpp"
#include "host_tier_cpu_exec.hpp"
#include "nemochonk_decode_rules.hpp"
#include "nemochonk_plan.hpp"
#include "nemochonk_plan_chunk_tests.hpp"
#include "nemochonk_plan_preload_tests.hpp"

#include <cstdio>
#include <filesystem>
#include <limits>
#include <vector>

namespace nemochonk_test { void run_nemochonk_rate_group_tests(const std::filesystem::path & dir); }  // nemochonk_rate_groups.cpp

namespace {

int fails = 0;

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++fails;
    }
}

}  // namespace

int main() {
    using namespace tqllm;
    constexpr size_t kMiB = size_t(1) << 20;
    constexpr size_t kGiB = size_t(1) << 30;

    // 1. Derived prefill CPU assignment cap (#265.4): scales with chunk * K and floors at small-batch wave.
    check(nemochonk_cpu_pf_max_asg(1024, 10, 16) == 2048u, "cpu_pf_max_asg: 1024*10 -> 2048");
    check(nemochonk_cpu_pf_max_asg(64, 10, 16) == 160u, "cpu_pf_max_asg: short chunk floors at small-batch wave");
    check(nemochonk_cpu_pf_max_asg(1024, 16, 16) == 3276u, "cpu_pf_max_asg: scales up with top-K");
    check(nemochonk_cpu_pf_max_asg(0, 10, 16) == 0u && nemochonk_cpu_pf_max_asg(1024, 0, 16) == 0u,
          "cpu_pf_max_asg: zero chunk or top-K returns 0");

    // 2. Derived transient scratch slots (#265.4): bounded to <= 10% of spare VRAM and steps down cleanly by 2.
    check(nemochonk_transient_scratch_slots(10 * kGiB, 2400000u, 8 * kMiB, 512, 10) == 40,
          "transient_scratch_slots: ample VRAM gives 20+20 ping-pong slots (2*K)");
    check(nemochonk_transient_scratch_slots(1 * kGiB, 12 * kMiB, 8 * kMiB, 512, 10) == 6,
          "transient_scratch_slots: 1 GiB spare (102.4 MiB cap) with 12 MiB slots steps down to 3+3");
    check(nemochonk_transient_scratch_slots(1 * kGiB, 12000000u, 8 * kMiB, 512, 10) == 8,
          "transient_scratch_slots: 1 GiB spare with 12 MB decimal slots fits 4+4");
    check(nemochonk_transient_scratch_slots(200 * kMiB, 12 * kMiB, 8 * kMiB, 512, 10) == 0,
          "transient_scratch_slots: very tight VRAM disables scratch cleanly instead of starving banks");
    check(nemochonk_transient_scratch_slots(10 * kGiB, 2400000u, 8 * kMiB, 6, 2) == 6,
          "transient_scratch_slots: small E=6, K=2 caps at E/2 = 3+3");
    check(nemochonk_transient_scratch_slots(10 * kGiB, 2400000u, 8 * kMiB, 3, 2) == 2,
          "transient_scratch_slots: odd n_expert=3 rounds down to even 2 slots");
    check(nemochonk_transient_scratch_slots(10 * kGiB, 0u, 8 * kMiB, 512, 10) == 0,
          "transient_scratch_slots: zero slot bytes disables scratch");

    // 3. Calibrated idle drip step budget (#265.4): scales with PCIe bandwidth, always >= max_slot_bytes.
    check(nemochonk_idle_drip_batch_bytes(0u, 13.4, true) == 0u, "idle_drip: zero slot returns 0");
    const size_t drip_slow = nemochonk_idle_drip_batch_bytes(2400000u, 4.0, true);
    const size_t drip_mid = nemochonk_idle_drip_batch_bytes(2400000u, 13.4, true);
    const size_t drip_fast = nemochonk_idle_drip_batch_bytes(2400000u, 55.0, true);
    const size_t drip_disk = nemochonk_idle_drip_batch_bytes(2400000u, 13.4, false);
    check(drip_slow >= 16 * kMiB && drip_slow < drip_mid && drip_mid < drip_fast && drip_fast <= 256 * kMiB,
          "idle_drip: monotonic in PCIe speed within [16 MiB, 256 MiB]");
    check(drip_disk <= drip_mid, "idle_drip: no-host-tier fallback is conservative");
    check(nemochonk_idle_drip_batch_bytes(300 * kMiB, 13.4, true) == 300 * kMiB,
          "idle_drip: oversized expert slot still admits at least one expert");

    // 4. Calibrated shared decode CPU/GPU partition (#265.2) on NemoChonk 2.4 MB experts.
    {
        constexpr size_t kNcSlot = 2400000u;
        const HostTierCpuTiming fast_nc{0.05, 0.012, 8};
        const HostTierCpuTiming slow_nc{0.30, 0.060, 8};
        const auto p1 = host_tier_partition_cpu_gpu_misses({1}, kNcSlot, 8, 13.4, 0.0, 0.05, 64, &fast_nc, 45.0);
        check(p1.gpu_idx.empty() && p1.cpu_idx.size() == 1,
              "decode partition: single 2.4 MB miss stays on fast CPU");
        const auto p_many = host_tier_partition_cpu_gpu_misses(
            {1, 1, 1, 1, 1, 1}, kNcSlot, 8, 13.4, 0.0, 0.05, 64, &slow_nc, 80.0);
        check(!p_many.gpu_idx.empty() && !p_many.cpu_idx.empty(),
              "decode partition: 6 misses split across GPU transient scratch and slow CPU");
        const auto p_heavy = host_tier_partition_cpu_gpu_misses(
            {8, 1, 1, 1}, kNcSlot, 8, 13.4, 0.0, 0.05, 64, &slow_nc, 80.0);
        check(!p_heavy.gpu_idx.empty() && p_heavy.gpu_idx[0] == 0,
              "decode partition: heaviest multi-token expert goes to GPU scratch first");
        const auto p_ddr = host_tier_partition_cpu_gpu_misses(
            {1, 1, 1, 1}, kNcSlot, 8, 13.4, 0.0, 0.05, 64, &fast_nc, 36.0);
        check(p_ddr.gpu_idx.empty() && p_ddr.cpu_idx.size() == 4,
              "decode partition: DDR-saturated fast CPU skips redundant PCIe offload");
    }

    // 5. Calibrated shared prefill CPU offload with unbounded per-expert count (max_tok_per_expert = 0) (#265.2).
    {
        const int E = 200;
        std::vector<std::vector<int>> buckets(E);
        std::vector<uint8_t> res(E, 0), tier(E, 0);
        for (int e = 0; e < 40; ++e) {
            res[size_t(e)] = 1;
            buckets[size_t(e)].assign(20, e);
        }
        for (int e = 40; e < 200; ++e) {
            tier[size_t(e)] = 1;
            const int cnt = 2 + ((e - 40) % 45);  // spans 2..46 (> old hard-coded 32)
            buckets[size_t(e)].assign(size_t(cnt), e);
        }
        const HostTierCpuTiming fast_nc{0.05, 0.012, 8};
        const HostTierCpuTiming slow_nc{0.40, 0.080, 8};
        const auto pick_fast = host_tier_select_prefill_cpu_experts(
            buckets, res, tier, 2400000u, 8, 13.4, 4.0, /*max_tok_per_expert=*/0, /*max_total_asgs=*/2048, &fast_nc);
        const auto pick_slow = host_tier_select_prefill_cpu_experts(
            buckets, res, tier, 2400000u, 8, 13.4, 4.0, /*max_tok_per_expert=*/0, /*max_total_asgs=*/2048, &slow_nc);
        const auto pick_gen5 = host_tier_select_prefill_cpu_experts(
            buckets, res, tier, 2400000u, 8, 55.0, 4.0, /*max_tok_per_expert=*/0, /*max_total_asgs=*/2048, &fast_nc);
        check(!pick_fast.empty() && pick_fast.size() > pick_slow.size(),
              "prefill cpu select: fast calibrated CPU peels strictly more experts than slow CPU");
        check(!pick_gen5.empty(),
              "prefill cpu select: scaled min_gain still peels beneficial experts on PCIe Gen5");
        size_t total_asgs = 0;
        for (int e : pick_fast) {
            check(!res[size_t(e)] && tier[size_t(e)], "prefill cpu select: picks ONLY non-resident RAM hits");
            total_asgs += buckets[size_t(e)].size();
        }
        check(total_asgs <= 2048u, "prefill cpu select: respects derived max_total_asgs");

        // Unbounded mode admits experts > 32 tokens when makespan improves.
        std::vector<std::vector<int>> heavy(E);
        for (int e = 0; e < 40; ++e) heavy[size_t(e)].assign(20, e);
        for (int e = 40; e < 200; ++e) heavy[size_t(e)].assign(40, e);
        const auto pick_heavy = host_tier_select_prefill_cpu_experts(
            heavy, res, tier, 2400000u, 8, 13.4, 4.0, /*max_tok_per_expert=*/0, /*max_total_asgs=*/2048, &fast_nc);
        check(!pick_heavy.empty(), "prefill cpu select: max_tok_per_expert=0 admits >32-token experts when beneficial");
        const auto pick_max_asg = host_tier_select_prefill_cpu_experts(
            heavy, res, tier, 2400000u, 8, 13.4, 4.0, /*max_tok_per_expert=*/0,
            std::numeric_limits<int>::max(), &fast_nc);
        check(pick_max_asg.size() >= pick_heavy.size(),
              "prefill cpu select: INT_MAX max_total_asgs handles addition without signed overflow");
        const auto pick_ddr_contended = host_tier_select_prefill_cpu_experts(
            buckets, res, tier, 2400000u, 16, 26.3, 4.0, /*max_tok_per_expert=*/0,
            /*max_total_asgs=*/8704, &fast_nc, /*exclude_mask=*/nullptr, /*ddr_gbps=*/28.0);
        const auto pick_ddr_ample = host_tier_select_prefill_cpu_experts(
            buckets, res, tier, 2400000u, 16, 26.3, 4.0, /*max_tok_per_expert=*/0,
            /*max_total_asgs=*/8704, &fast_nc, /*exclude_mask=*/nullptr, /*ddr_gbps=*/200.0);
        check(pick_ddr_contended.size() < pick_ddr_ample.size(),
              "prefill cpu select: shared DDR bandwidth contention bounds CPU expert peeling");
    }

    // 6. Full-scale 95B-A7B 8 GiB (8,192 MiB) VRAM host-tier budget planner:
    //    proves token_embd stays on host, context right-sizes <= 32,768, banks hold >= top-10 slots,
    //    total planned VRAM stays strictly <= 8,192 MiB on TQ_Ultra & TQ_Compact, and stock BF16 is rejected.
    {
        NemoChonkConfig cfg;
        cfg.dialect = NemoChonkDialect::LlamaCpp;
        cfg.n_layer = 40;
        cfg.has_mtp = true;
        cfg.n_layer_nextn = 1;
        cfg.mtp_depth = 3;
        cfg.hidden = 3072;
        cfg.vocab = 262144;
        cfg.n_head = 16;
        cfg.n_kv_head = 1;
        cfg.head_dim = 256;
        cfg.idx_n_head = 4;
        cfg.idx_head_dim = 128;
        cfg.idx_top_k = 2048;
        cfg.gdp_n_head = 24;
        cfg.gdp_dk = 128;
        cfg.gdp_dv = 64;
        cfg.gdp_inner = 1536;
        cfg.gdp_conv_k = 4;
        cfg.gdp_r = 3;
        cfg.hc_mult = 3;
        cfg.n_expert = 512;
        cfg.n_expert_used = 10;
        cfg.n_expert_shared = 1;
        cfg.moe_latent_dim = 768;
        cfg.ff_dense_default = 12288;
        cfg.ff_exp_default = 4096;
        cfg.layers.resize(40);
        for (int i = 0; i < 40; ++i) {
            auto & lc = cfg.layers[size_t(i)];
            lc.is_gdp = ((i % 5) != 4);  // 32 GDP + 8 DSA
            lc.n_kv_heads = lc.is_gdp ? 0 : 1;
            if (i < 4) {
                lc.has_dense_ffn = true;
                lc.ff_dense = 12288;
            } else if (i >= 12) {  // 28 MoE layers (blocks 12..39), 8 no-FFN / 4 dense FFN
                lc.has_moe = true;
                lc.ff_exp = 4096;
            }
        }

        auto make_95b_desc = [&](uint32_t dense_t, uint32_t embd_t, uint32_t head_t,
                                 uint32_t exp_up_t, uint32_t exp_dn_t, uint32_t mtp_exp_t) {
            GgufFile g;
            auto put = [&](const std::string & name, uint32_t type, std::vector<uint64_t> ne) {
                GgufTensor t;
                t.type = type;
                t.ne = std::move(ne);
                t.bytes = gguf_tensor_bytes(type, t.ne, name);
                g.tensors[name] = std::move(t);
            };
            const uint64_t H = 3072, V = 262144, S = 3, E = 512, L = 768, Fe = 4096, Fd = 12288;
            put("token_embd.weight", embd_t, {H, V});
            put("output.weight", head_t, {H, V});
            put("output_norm.weight", GGML_F32, {H});
            put("hc_head_read.weight", GGML_F32, {S});
            for (int i = 0; i < 40; ++i) {
                const auto & lc = cfg.layers[size_t(i)];
                const std::string p = "blk." + std::to_string(i) + ".";
                put(p + "attn_norm.weight", GGML_F32, {H});
                put(p + "hc_attn_read.weight", GGML_F32, {S});
                put(p + "hc_attn_write.weight", GGML_F32, {S});
                put(p + "hc_attn_mix.weight", GGML_F32, {S, S});
                if (lc.is_gdp) {
                    put(p + "attn_q.weight", dense_t, {H, 3072});
                    put(p + "attn_k.weight", dense_t, {H, 9216});
                    put(p + "attn_v.weight", dense_t, {H, 4608});
                    put(p + "attn_output.weight", dense_t, {1536, H});
                    put(p + "attn_gate.weight", dense_t, {H, 1536});
                    put(p + "ssm_alpha.weight", dense_t, {H, 24});
                    put(p + "ssm_beta.weight", dense_t, {H, 72});
                    put(p + "ssm_a.weight", GGML_F32, {24});
                    put(p + "ssm_dt.bias", GGML_F32, {24});
                    put(p + "ssm_norm.weight", GGML_F32, {1536});
                    put(p + "ssm_conv1d.weight", GGML_F32, {4, uint64_t(cfg.gdp_conv_channels())});
                } else {
                    put(p + "attn_q.weight", dense_t, {H, 4096});
                    put(p + "attn_k.weight", dense_t, {H, 256});
                    put(p + "attn_v.weight", dense_t, {H, 256});
                    put(p + "attn_output.weight", dense_t, {4096, H});
                    put(p + "indexer.q_norm.weight", GGML_F32, {H});
                    put(p + "indexer.q_norm.bias", GGML_F32, {H});
                    put(p + "indexer.k_norm.weight", GGML_F32, {128});
                    put(p + "indexer.k_norm.bias", GGML_F32, {128});
                    put(p + "indexer.attn_q_b.weight", dense_t, {H, 512});
                    put(p + "indexer.attn_k.weight", dense_t, {H, 128});
                    put(p + "indexer.proj.weight", dense_t, {H, 4});
                }
                if (lc.has_dense_ffn || lc.has_moe) {
                    put(p + "ffn_norm.weight", GGML_F32, {H});
                    put(p + "hc_ffn_read.weight", GGML_F32, {S});
                    put(p + "hc_ffn_write.weight", GGML_F32, {S});
                    put(p + "hc_ffn_mix.weight", GGML_F32, {S, S});
                }
                if (lc.has_dense_ffn) {
                    put(p + "ffn_up.weight", dense_t, {H, Fd});
                    put(p + "ffn_down.weight", dense_t, {Fd, H});
                } else if (lc.has_moe) {
                    put(p + "hc_moe_read.weight", GGML_F32, {S});
                    put(p + "ffn_pre_exp_norm.weight", GGML_F32, {H});
                    put(p + "ffn_gate_inp.weight", dense_t, {H, E});
                    put(p + "exp_probs_b.bias", GGML_F32, {E});
                    put(p + "ffn_latent_down.weight", dense_t, {H, L});
                    put(p + "ffn_latent_up.weight", dense_t, {L, H});
                    put(p + "ffn_routed_norm.weight", GGML_F32, {L});
                    put(p + "ffn_up_shexp.weight", dense_t, {H, Fe});
                    put(p + "ffn_down_shexp.weight", dense_t, {Fe, H});
                    put(p + "ffn_up_exps.weight", exp_up_t, {L, Fe, E});
                    put(p + "ffn_down_exps.weight", exp_dn_t, {Fe, L, E});
                }
            }
            put("mtp.enorm.weight", GGML_F32, {H});
            put("mtp.hnorm.weight", GGML_F32, {H});
            put("mtp.eh_proj.weight", dense_t, {2 * H, H});
            put("mtp.final_norm.weight", GGML_F32, {H});
            put("mtp.0.attn_norm.weight", GGML_F32, {H});
            put("mtp.0.attn_q.weight", dense_t, {H, 4096});
            put("mtp.0.attn_k.weight", dense_t, {H, 256});
            put("mtp.0.attn_v.weight", dense_t, {H, 256});
            put("mtp.0.attn_output.weight", dense_t, {4096, H});
            put("mtp.0.indexer.q_norm.weight", GGML_F32, {H});
            put("mtp.0.indexer.q_norm.bias", GGML_F32, {H});
            put("mtp.0.indexer.k_norm.weight", GGML_F32, {128});
            put("mtp.0.indexer.k_norm.bias", GGML_F32, {128});
            put("mtp.0.indexer.attn_q_b.weight", dense_t, {H, 512});
            put("mtp.0.indexer.attn_k.weight", dense_t, {H, 128});
            put("mtp.0.indexer.proj.weight", dense_t, {H, 4});
            put("mtp.0.ffn_norm.weight", GGML_F32, {H});
            put("mtp.0.ffn_pre_exp_norm.weight", GGML_F32, {H});
            put("mtp.0.ffn_gate_inp.weight", dense_t, {H, E});
            put("mtp.0.exp_probs_b.bias", GGML_F32, {E});
            put("mtp.0.ffn_latent_down.weight", dense_t, {H, L});
            put("mtp.0.ffn_latent_up.weight", dense_t, {L, H});
            put("mtp.0.ffn_routed_norm.weight", GGML_F32, {L});
            put("mtp.0.ffn_up_shexp.weight", dense_t, {H, Fe});
            put("mtp.0.ffn_down_shexp.weight", dense_t, {Fe, H});
            put("mtp.0.ffn_up_exps.weight", mtp_exp_t, {L, Fe, E});
            put("mtp.0.ffn_down_exps.weight", mtp_exp_t, {Fe, L, E});
            return g;
        };

        constexpr uint64_t kCap8GiB = 8192ull * uint64_t(kMiB);

        // (a) Stock BF16 dense/head + MXFP4 routed experts exceeds 8,192 MiB before expert banks -> fails cleanly.
        const auto g_bf16 = make_95b_desc(GGML_BF16, GGML_BF16, GGML_BF16, GGML_MXFP4, GGML_MXFP4, GGML_MXFP4);
        const auto p_bf16 = nemochonk_plan_budget(g_bf16, cfg, 65536u, kCap8GiB);
        check(!p_bf16.fits, "8 GiB plan: stock BF16 dense+head (> 8.5 GiB) cleanly fails 8,192 MiB cap");

        // (b) TQ_Ultra (Q8_0 dense/head, Q6_K host token_embd, MXFP4 routed experts, Q2_K MTP experts).
        const auto g_ultra = make_95b_desc(GGML_Q8_0, GGML_Q6_K, GGML_Q8_0, GGML_MXFP4, GGML_MXFP4, GGML_Q2_K);
        const auto p_ultra = nemochonk_plan_budget(g_ultra, cfg, 65536u, kCap8GiB);
        check(p_ultra.fits, "8 GiB plan: TQ_Ultra fits within 8,192 MiB with native MTP enabled");
        check(p_ultra.embed_on_host && p_ultra.tok_embd_bytes > 600 * kMiB,
              "8 GiB plan: TQ_Ultra places Q6_K token_embd on host RAM (0 GPU VRAM)");
        check(p_ultra.chosen_context <= 32768u && p_ultra.chosen_context >= 16384u,
              "8 GiB plan: TQ_Ultra right-sizes 65,536 default context into [16384, 32768]");
        check(p_ultra.min_slots_per_layer >= cfg.n_expert_used,
              "8 GiB plan: TQ_Ultra sizes every MoE bank >= 10 active top-K slots");
        check(p_ultra.total_planned_vram + p_ultra.keep_free_bytes <= kCap8GiB &&
              p_ultra.total_planned_vram <= 7880ull * uint64_t(kMiB),
              "8 GiB plan: TQ_Ultra planned VRAM stays strictly <= 7,880 MiB (<= 8,192 MiB ceiling)");

        // (c) TQ_Compact (Q8_0 dense/head, Q6_K host token_embd, IQ3_XXS up + Q2_K down routed experts).
        const auto g_compact = make_95b_desc(GGML_Q8_0, GGML_Q6_K, GGML_Q8_0, GGML_IQ3_XXS, GGML_Q2_K, GGML_Q2_K);
        const auto p_compact = nemochonk_plan_budget(g_compact, cfg, 65536u, kCap8GiB);
        check(p_compact.fits, "8 GiB plan: TQ_Compact fits within 8,192 MiB with native MTP enabled");
        check(p_compact.embed_on_host, "8 GiB plan: TQ_Compact places token_embd on host RAM");
        check(p_compact.min_slots_per_layer > p_ultra.min_slots_per_layer && p_compact.min_slots_per_layer >= 20,
              "8 GiB plan: TQ_Compact fits strictly more hot expert slots per layer (>= 20) than TQ_Ultra");
        check(p_compact.total_planned_vram + p_compact.keep_free_bytes <= kCap8GiB &&
              p_compact.total_planned_vram <= 7880ull * uint64_t(kMiB),
              "8 GiB plan: TQ_Compact planned VRAM stays strictly <= 7,880 MiB (<= 8,192 MiB ceiling)");

        // (d) Production TQ_Compact v2 (Q6_K dense, Q8_0 head, Q3_K up + Q2_K down, IQ2_XXS MTP) at 8 GiB and 10 GiB.
        constexpr uint64_t kCap10GiB = 10240ull * uint64_t(kMiB);
        const auto g_cv2 = make_95b_desc(GGML_Q6_K, GGML_Q6_K, GGML_Q8_0, GGML_Q3_K, GGML_Q2_K, GGML_IQ2_XXS);
        const auto p_cv2_8 = nemochonk_plan_budget(g_cv2, cfg, 32768u, kCap8GiB, -1, /*with_mtp=*/false);
        const auto p_cv2_10 = nemochonk_plan_budget(g_cv2, cfg, 32768u, kCap10GiB, -1, /*with_mtp=*/false);
        check(p_cv2_8.fits && p_cv2_8.chosen_context == 32768u && p_cv2_8.min_slots_per_layer >= 30,
              "8 GiB plan: TQ_Compact v2 (--no-mtp) fits full 32,768 ctx + 1,024 prefill chunk with >= 30 slots/layer");
        check(p_cv2_10.fits && p_cv2_10.chosen_context == 32768u && p_cv2_10.min_slots_per_layer >= 60,
              "10 GiB plan: TQ_Compact v2 (--no-mtp) fits full 32,768 ctx + 1,024 prefill chunk with >= 60 slots/layer");
        nemochonk_plan_test::check_chunk_and_super_budget(g_cv2, cfg, check);
    }

    // 7. Auto speculative draft depth policy: disables unguided SuffixCopy under partial VRAM MoE residency.
    check(nemochonk_default_spec_drafts(/*mtp_enabled=*/false, /*any_partial_moe=*/true, /*requested_drafts=*/0, 8) == 0,
          "spec_drafts: partial VRAM + --no-mtp + auto drafts disables SuffixCopy B=5 thrashing");
    check(nemochonk_default_spec_drafts(/*mtp_enabled=*/false, /*any_partial_moe=*/true, /*requested_drafts=*/3, 8) == 3,
          "spec_drafts: explicit --lookup 3 still honored under partial VRAM");
    check(nemochonk_default_spec_drafts(/*mtp_enabled=*/true, /*any_partial_moe=*/true, /*requested_drafts=*/0, 8) == 4,
          "spec_drafts: native --mtp auto drafts stays enabled (adaptive up to 4)");
    check(nemochonk_default_spec_drafts(/*mtp_enabled=*/false, /*any_partial_moe=*/false, /*requested_drafts=*/0, 8) == 4,
          "spec_drafts: 100%-resident full-VRAM --no-mtp keeps zero-miss SuffixCopy enabled");
    check(nemochonk_default_spec_drafts(/*mtp_enabled=*/true, /*any_partial_moe=*/false, /*requested_drafts=*/-1, 8) == 0,
          "spec_drafts: negative requested_drafts disables drafting");

    // 8. Exclusive cold HostExpertTier sizing: holds 100% of disjoint cold experts + packing/swap slack
    //    without duplicating hot GPU VRAM experts (beating Strata's runtime VRAM + VmRSS footprint).
    {
        const size_t chunk_b = 512 * kMiB;
        const size_t compact_exp = size_t(31188) * kMiB;  // 30.457 GiB routed experts
        const size_t ultra_exp = size_t(43200) * kMiB;    // 42.188 GiB routed experts
        const size_t t_c8 = nemochonk_cold_host_tier_target_bytes(
            compact_exp, size_t(2304) * kMiB, chunk_b);
        const size_t t_c10 = nemochonk_cold_host_tier_target_bytes(
            compact_exp, size_t(4224) * kMiB, chunk_b);
        const size_t t_u8 = nemochonk_cold_host_tier_target_bytes(
            ultra_exp, size_t(2304) * kMiB, chunk_b);
        check(t_c8 >= (compact_exp - size_t(2304) * kMiB) && t_c8 < compact_exp,
              "cold_host_tier: TQ_Compact 8 GiB covers 100% of disjoint cold experts without duplicating VRAM banks");
        check(t_c10 >= (compact_exp - size_t(4224) * kMiB) && t_c10 < t_c8,
              "cold_host_tier: TQ_Compact 10 GiB reduces cold tier as VRAM banks grow");
        check(t_u8 >= (ultra_exp - size_t(2304) * kMiB) && t_u8 < ultra_exp,
              "cold_host_tier: TQ_Ultra 8 GiB covers 100% of disjoint cold experts without duplicating VRAM banks");
    }

    // 8b. #382: one GPU, experts above 60 % of RAM. The tier was planned for all of them; now for the ones without a VRAM slot,
    //     and every expert size must have its own blocks for them, at the start and with the whole context in use. The steps are
    //     those of setup_experts(): full plan, split by missing experts (or by bytes), cut.
    {
        struct Layout {
            const char * name;
            std::vector<size_t> block;  // one expert of each layer in the RAM tier
            std::vector<size_t> vram;   // the same in VRAM (EXL3 keeps mixed widths unpadded there)
            std::vector<double> spread;
            size_t ram;
        };
        const auto make = [](const char * name, std::vector<size_t> block, size_t ram) {
            return Layout{name, block, block, std::vector<double>(block.size(), 1.0), ram};
        };
        std::vector<Layout> all;
        // The file of the report, Flash 422B EXL3 1.75bpw, from its tensor headers: 36 layers whose widest expert has 2.5 bits in
        // both projections, and the MXFP4 draft layer. On average a trunk expert takes 4.63 MiB in VRAM.
        Layout flash = make("flash_422b_exl3", std::vector<size_t>(36, 6916352), size_t(131756448) * 1024u);
        flash.block.push_back(11698176);
        flash.vram.assign(36, 4854907);
        flash.vram.push_back(11698176);
        flash.spread.push_back(nemochonk_mtp_vram_spread(false, false));
        all.push_back(flash);
        all.push_back(make("one_size", std::vector<size_t>(28, 2281472), 48 * kGiB));
        auto two = make("two_sizes", std::vector<size_t>(37, size_t(6416) << 10), 125 * kGiB);
        two.block.back() = two.vram.back() = size_t(4100) << 10;
        two.spread.back() = 1.6;
        all.push_back(two);
        auto three = make("three_sizes", {}, 125 * kGiB);
        for (int l = 0; l < 37; ++l) three.block.push_back(size_t(l % 7 == 3 ? 4100 : l % 3 == 1 ? 5300 : 6416) << 10);
        three.vram = three.block;
        three.spread.assign(37, 1.0);
        all.push_back(three);
        const int E = 512, K = 10;
        const size_t chunk_b = 512 * kMiB;
        for (const Layout & f : all) {
            const size_t L = f.block.size();
            size_t tier_all = 0, vram_all = 0;
            for (size_t l = 0; l < L; ++l) { tier_all += f.block[l] * E; vram_all += f.vram[l] * E; }
            const size_t max_b = *std::max_element(f.block.begin(), f.block.end());
            const size_t min_blocks = std::max<size_t>(K * L, 64);
            check(nemochonk_host_tier_high_cap(tier_all, tier_all, f.ram), "tier_cut: the file is above 60 % of RAM");
            const auto t = nemochonk_plan_host_tier(f.ram - 6 * kGiB, f.ram, tier_all, tier_all, 1, 1, min_blocks * max_b, chunk_b,
                                                    2 * kMiB, true);
            // experts without a block, of all experts without a VRAM slot
            const auto homeless = [&](const std::vector<int> & per, int chunks, const std::vector<int> & slots) {
                std::vector<size_t> done;
                size_t none = 0;
                for (size_t l = 0; l < L; ++l) {
                    if (std::find(done.begin(), done.end(), f.block[l]) != done.end()) continue;
                    done.push_back(f.block[l]);
                    size_t missing = 0;
                    for (size_t k = 0; k < L; ++k) if (f.block[k] == f.block[l]) missing += size_t(E - slots[k]);
                    none += missing - std::min(missing, size_t(per[l]) * size_t(chunks));
                }
                return none;
            };
            int worse = 0, lost = 0, more = 0, cuts = 0, far = 0;
            std::vector<std::pair<size_t, size_t>> cases;  // VRAM bytes of experts without a slot, bytes the K/V still takes
            for (const size_t kv : {size_t(0), 1 * kGiB, 5 * kGiB})
                for (size_t out = 8 * kMiB; out + kv < vram_all * 9 / 10; out += out < 2 * kGiB ? 61 * kMiB : 1777 * kMiB) cases.push_back({out, kv});
            // The report: 81.9 GiB of experts in VRAM at the start, about 3 GiB less with all 262,144 tokens in use.
            const bool report = &f == &all.front();
            if (report) cases.push_back({vram_all - size_t(83866) * kMiB, 3 * kGiB});
            for (const auto & [out, kv] : cases) {
                const auto bank = uniform_bank_bytes(f.vram);
                const auto start = expert_layer_slots(vram_all - out, bank, f.spread, K, E).slots;
                const auto full = expert_layer_slots(vram_all - out - kv, bank, f.spread, K, E).slots;
                auto weigh = start;
                if (f.block[L - 1] != f.block[0] && weigh[L - 1] < E) weigh[L - 1] /= 2;  // the draft layer's own size class
                const auto by_bytes = HostExpertTier::pack_chunk(f.block, chunk_b);
                const auto by_missing = HostExpertTier::pack_chunk(f.block, chunk_b, E, weigh);
                const int even_min = host_tier_min_chunks(min_blocks, size_t(by_bytes.total_blocks), f.block, by_bytes.per_layer, 32);
                const int miss_min = host_tier_min_chunks(min_blocks, size_t(by_missing.total_blocks), f.block, by_missing.per_layer, 32);
                const bool weighted = miss_min <= t.elastic_chunks;
                const auto & main_per = weighted ? by_missing.per_layer : by_bytes.per_layer;
                const auto by_full = HostExpertTier::pack_chunk(f.block, chunk_b, E, full);
                const int full_min = host_tier_min_chunks(min_blocks, size_t(by_full.total_blocks), f.block, by_full.per_layer, 32);
                const auto cut = nemochonk_cut_tier(t.elastic_chunks, {
                    {nemochonk_tier_need_chunks(f.block, main_per, full, E), weighted ? miss_min : even_min},
                    {nemochonk_tier_need_chunks(f.block, by_bytes.per_layer, full, E), even_min},
                    {nemochonk_tier_need_chunks(f.block, by_full.per_layer, full, E), full_min}});
                const auto & new_per = cut.split == 2 ? by_full.per_layer : cut.split == 1 ? by_bytes.per_layer : main_per;
                const size_t was[] = {homeless(main_per, t.elastic_chunks, start), homeless(main_per, t.elastic_chunks, full)};
                const size_t now[] = {homeless(new_per, cut.chunks, start), homeless(new_per, cut.chunks, full)};
                worse += now[0] > was[0] || now[1] > was[1];
                lost += cut.holds_all && (now[0] || now[1]);
                more += cut.chunks > t.elastic_chunks;
                cuts += cut.chunks < t.elastic_chunks;
                size_t missing_b = 0;
                for (size_t l = 0; l < L; ++l) missing_b += f.block[l] * size_t(E - full[l]);
                // sizes that share a chunk unevenly cost some RAM; the minimum with two sizes is up to 8 GiB
                far += cut.holds_all && size_t(cut.chunks) * chunk_b > std::max(8 * kGiB, missing_b + missing_b * 3 / 4 + 2 * chunk_b);
                if (report && &out == &cases.back().first)
                    check(cut.holds_all && size_t(cut.chunks) * chunk_b <= missing_b + 3 * chunk_b,
                          "tier_cut: the machine of the report pins what is missing plus at most 1.5 GiB");
            }
            if (worse || lost || more || !cuts || far)
                std::printf("tier_cut %s: worse %d, lost %d, more %d, cuts %d, far %d\n", f.name, worse, lost, more, cuts, far);
            check(worse == 0, "tier_cut: never more experts without a block than before");
            check(lost == 0, "tier_cut: when the start reads all experts in, every size has a block for each missing one");
            check(more == 0 && cuts > 0, "tier_cut: pins less, never more");
            check(far == 0, "tier_cut: about what is missing, or the minimum");
        }
        const NemoChonkTierSplit none{std::numeric_limits<int>::max(), std::numeric_limits<int>::max()};
        check(nemochonk_cut_tier(20, {none}).chunks == 20 && nemochonk_cut_tier(20, {{25, 5}, {25, 5}}).chunks == 20 &&
                  nemochonk_cut_tier(20, {{25, 5}, {25, 5}}).split == 0 && !nemochonk_cut_tier(20, {{25, 5}, {25, 5}}).holds_all,
              "tier_cut: the missing experts do not fit, so nothing changes");
        check(nemochonk_cut_tier(20, {{3, 16}, {4, 6}}).split == 1 && nemochonk_cut_tier(20, {{3, 16}, {4, 6}}).chunks == 6 &&
                  nemochonk_cut_tier(4, {{4, 2}}).chunks == 4,
              "tier_cut: the split that needs less RAM, at least its minimum, at most the plan");
        check(nemochonk_ram_line(10 * kGiB, 9 * kGiB) ==
                  "RAM: up to 10.0 GiB pinned for the 9.0 GiB of experts not in VRAM at full context "
                  "(TQLLM_HOST_TIER=N caps it at N GiB, =off pins none)" &&
              nemochonk_ram_line(0, 9 * kGiB).find("read from the file") != std::string::npos &&
              nemochonk_ram_line(0, 0).find("all of them are in VRAM") != std::string::npos,
              "ram_line: says how much, for what, and the setting");
    }

    // 9. Static routing-frequency expert ranking for startup hot-VRAM pre-warming and cold-HostTier pre-population.
    {
        const auto ident = nemochonk_static_expert_order(nullptr, nullptr, 8);
        check(ident.size() == 8 && ident[0] == 0 && ident[7] == 7,
              "static_expert_order: null inputs preserve identity order");
        const float bias[4] = {-0.20f, 0.45f, 0.05f, 0.45f};
        const float l2[4] = {1.0f, 0.6f, 0.8f, 1.4f};
        const auto ord0 = nemochonk_static_expert_order(bias, l2, 4, 2, /*router_bias_on_logits=*/false);
        const auto ord1 = nemochonk_static_expert_order(bias, l2, 4, 2, /*router_bias_on_logits=*/true);
        check(ord0.size() == 4 && ord0[0] == 3 && ord0[1] == 1 && ord0[2] == 2 && ord0[3] == 0,
              "static_expert_order: ranks highest bias + row L2 first (post-sigmoid bias)");
        check(ord1.size() == 4 && ord1[0] == 3 && ord1[3] == 0,
              "static_expert_order: ranks highest bias + row L2 first (logit bias)");
    }

    // 6. Closed-loop cross-rank HostExpertTier RAM rebalancing (P1): zero net RAM growth, damped shift.
    {
        constexpr uint64_t kChunk502 = uint64_t(502) << 20;
        // Live Flash 422B imbalance: Rank 0 = 68.5% misses (93 chunks), Rank 1 = 31.5% misses (90 chunks).
        // gap = 0.685 - 93/183 = 0.1768 -> 0.35 * 0.1768 * 183 = 11.32 -> 11 chunks (damped).
        std::vector<NemoChonkRebalanceRank> r2 = {
            {93, 140, 1, 685, kChunk502, 750 * kMiB, 384 * kMiB},
            {90, 135, 1, 315, kChunk502, 770 * kMiB, 384 * kMiB},
        };
        const auto d_live = nemochonk_plan_host_tier_rebalance(r2);
        check(d_live.size() == 2 && d_live[0] == 11 && d_live[1] == -11,
              "rebalance: 68.5/31.5 imbalance shifts damped 11 chunks from rank 1 to rank 0");

        // Severe imbalance (80/20 on 90/90 -> gap 0.30 -> 0.35 * 0.30 * 180 = 18.9 -> clamped to max 12).
        std::vector<NemoChonkRebalanceRank> r_sev = {
            {90, 140, 1, 800, kChunk502, 750 * kMiB, 384 * kMiB},
            {90, 140, 1, 200, kChunk502, 750 * kMiB, 384 * kMiB},
        };
        const auto d_sev = nemochonk_plan_host_tier_rebalance(r_sev);
        check(d_sev[0] == 12 && d_sev[1] == -12,
              "rebalance: severe imbalance clamps cleanly at max_shift_chunks (12)");

        // Smaller imbalance (60/40 vs 50/50 -> gap 0.10 -> 0.35 * 0.10 * 180 = 6.3 -> 6 chunks).
        std::vector<NemoChonkRebalanceRank> r_mild = {
            {90, 140, 1, 600, kChunk502, 750 * kMiB, 384 * kMiB},
            {90, 140, 1, 400, kChunk502, 750 * kMiB, 384 * kMiB},
        };
        const auto d_mild = nemochonk_plan_host_tier_rebalance(r_mild);
        check(d_mild[0] == 6 && d_mild[1] == -6,
              "rebalance: 60/40 imbalance applies 0.35-damped shift (6 chunks)");

        // Already balanced (54/46 vs 50/50 -> gap 0.04 < 0.08) -> no-op.
        std::vector<NemoChonkRebalanceRank> r_bal = {
            {90, 140, 1, 540, kChunk502, 750 * kMiB, 384 * kMiB},
            {90, 140, 1, 460, kChunk502, 750 * kMiB, 384 * kMiB},
        };
        const auto d_bal = nemochonk_plan_host_tier_rebalance(r_bal);
        check(d_bal[0] == 0 && d_bal[1] == 0, "rebalance: balanced ranks stay unchanged");

        // Insufficient miss sample (< 400 default) -> no-op.
        std::vector<NemoChonkRebalanceRank> r_low = r2;
        r_low[0].decode_misses = 300;
        r_low[1].decode_misses = 50;
        const auto d_low = nemochonk_plan_host_tier_rebalance(r_low);
        check(d_low[0] == 0 && d_low[1] == 0, "rebalance: below min_total_misses (400) is a no-op");

        // Tight receiver VRAM page-table headroom (<= vram_keep + 64 MiB = 448 MiB) -> no-op;
        // default `--fit` headroom (750 MiB vs 384 MiB decode reserve) -> active!
        std::vector<NemoChonkRebalanceRank> r_tight_vram = r2;
        r_tight_vram[0].vram_free = 448 * kMiB;
        const auto d_tv = nemochonk_plan_host_tier_rebalance(r_tight_vram);
        check(d_tv[0] == 0 && d_tv[1] == 0, "rebalance: tight receiver VRAM (<= keep+64MiB) blocks growth");

        // Receiver capped at max_chunks -> no-op.
        std::vector<NemoChonkRebalanceRank> r_full = r2;
        r_full[0].max_chunks = r_full[0].attached;
        const auto d_full = nemochonk_plan_host_tier_rebalance(r_full);
        check(d_full[0] == 0 && d_full[1] == 0, "rebalance: receiver at max_chunks is a no-op");

        // Donor respects min_viable floor AND attached/3 floor.
        std::vector<NemoChonkRebalanceRank> r_floor = {
            {20, 40, 1, 900, kChunk502, 750 * kMiB, 384 * kMiB},
            {12, 40, 9, 100, kChunk502, 750 * kMiB, 384 * kMiB},
        };
        const auto d_fl = nemochonk_plan_host_tier_rebalance(r_floor);
        check(d_fl[0] == 3 && d_fl[1] == -3, "rebalance: donor respects min_viable floor (12 - 9 = 3)");

        std::vector<NemoChonkRebalanceRank> r_third = {
            {20, 40, 1, 950, kChunk502, 750 * kMiB, 384 * kMiB},
            {9, 40, 1, 50, kChunk502, 750 * kMiB, 384 * kMiB},
        };
        const auto d_th = nemochonk_plan_host_tier_rebalance(r_third, /*max_shift_chunks=*/12);
        check(d_th[0] == 2 && d_th[1] == -2, "rebalance: donor respects attached/3 floor (9 -> >= 3)");

        // 3-GPU fallthrough: rank 0 has highest gap but only 1 free slot -> rank 1 (with headroom) wins `hot`,
        // and rank 2 (cold donor) supplies it instead of returning a spurious no-op.
        std::vector<NemoChonkRebalanceRank> r_3gpu = {
            {60, 61, 1, 600, kChunk502, 750 * kMiB, 384 * kMiB},  // gap ~0.27, but max_chunks - attached == 1
            {60, 90, 1, 350, kChunk502, 750 * kMiB, 384 * kMiB},  // gap ~0.02? Make rank 1 clearly hot too:
            {60, 90, 1, 50, kChunk502, 750 * kMiB, 384 * kMiB},
        };
        r_3gpu[0].decode_misses = 520;  // 52% - 33.3% = +18.7% (ineligible: only 1 slot free)
        r_3gpu[1].decode_misses = 450;  // 45% - 33.3% = +11.7% (eligible!)
        r_3gpu[2].decode_misses = 30;   // 3%  - 33.3% = -30.3% (donor!)
        const auto d_3g = nemochonk_plan_host_tier_rebalance(r_3gpu);
        check(d_3g[0] == 0 && d_3g[1] > 0 && d_3g[2] == -d_3g[1],
              "rebalance: 3-GPU skips 1-slot hot rank and transfers to eligible hot peer");

        // 3-GPU heterogeneous donor fallthrough: coldest rank only has 1 small spare chunk (< 2*rh.chunk_bytes),
        // so Pass 2 selects the second-coldest donor with ample bytes.
        std::vector<NemoChonkRebalanceRank> r_3het = {
            {40, 80, 1, 900, 512 * kMiB, 750 * kMiB, 384 * kMiB},  // hot receiver (512 MiB chunks)
            {10, 40, 9, 0, 256 * kMiB, 750 * kMiB, 384 * kMiB},    // only 1*256 MiB spare (< 2*512 MiB!)
            {40, 80, 1, 100, 512 * kMiB, 750 * kMiB, 384 * kMiB},  // ample spare!
        };
        const auto d_3h = nemochonk_plan_host_tier_rebalance(r_3het);
        check(d_3h[0] > 0 && d_3h[1] == 0 && d_3h[2] < 0,
              "rebalance: 3-GPU heterogeneous donor pass skips undersized donor");

        // Heterogeneous chunk_bytes (both directions): strict byte conservation (d_recv * recv_b <= d_donor * donor_b).
        std::vector<NemoChonkRebalanceRank> r_het = {
            {40, 80, 1, 800, 256 * kMiB, 750 * kMiB, 384 * kMiB},
            {40, 80, 1, 200, 512 * kMiB, 750 * kMiB, 384 * kMiB},
        };
        const auto d_het = nemochonk_plan_host_tier_rebalance(r_het);
        check(d_het[0] > 0 && d_het[1] < 0 &&
              uint64_t(d_het[0]) * (256 * kMiB) <= uint64_t(-d_het[1]) * (512 * kMiB),
              "rebalance: heterogeneous chunk sizes (recv < donor) conserve total RAM bytes");

        std::vector<NemoChonkRebalanceRank> r_het_rev = {
            {40, 80, 1, 800, 512 * kMiB, 750 * kMiB, 384 * kMiB},
            {80, 120, 1, 200, 256 * kMiB, 750 * kMiB, 384 * kMiB},
        };
        const auto d_hrev = nemochonk_plan_host_tier_rebalance(r_het_rev);
        check(d_hrev[0] >= 2 && d_hrev[1] == -2 * d_hrev[0] &&
              uint64_t(d_hrev[0]) * (512 * kMiB) <= uint64_t(-d_hrev[1]) * (256 * kMiB),
              "rebalance: heterogeneous chunk sizes (donor < recv) conserve total RAM bytes");

        // Zero-tier rank mixed with tiered ranks does not crash or block transfer.
        std::vector<NemoChonkRebalanceRank> r_zero = {
            {0, 0, 0, 0, 0, 750 * kMiB, 384 * kMiB},
            r2[0],
            r2[1],
        };
        const auto d_z = nemochonk_plan_host_tier_rebalance(r_zero);
        check(d_z[0] == 0 && d_z[1] == 11 && d_z[2] == -11, "rebalance: zero-tier rank ignored cleanly");

        // Single rank & max_shift_chunks < 2 -> no-op.
        const auto d_one = nemochonk_plan_host_tier_rebalance({r2[0]});
        check(d_one.size() == 1 && d_one[0] == 0, "rebalance: single rank is a no-op");
        const auto d_small_cap = nemochonk_plan_host_tier_rebalance(r2, /*max_shift_chunks=*/1);
        check(d_small_cap[0] == 0 && d_small_cap[1] == 0, "rebalance: max_shift_chunks < 2 is a no-op");

        // Exact 58/42 boundary (0.08 gap -> 0.35 * 0.08 * 180 = 5.04 -> 5 chunks) and overflow-safe fields.
        std::vector<NemoChonkRebalanceRank> r_edge = {
            {90, 140, 1, 580, kChunk502, 750 * kMiB, 384 * kMiB},
            {90, 140, 1, 420, kChunk502, 750 * kMiB, 384 * kMiB},
        };
        const auto d_edge = nemochonk_plan_host_tier_rebalance(r_edge);
        check(d_edge[0] == 5 && d_edge[1] == -5, "rebalance: exact 58/42 boundary triggers damped shift (5 chunks)");

        std::vector<NemoChonkRebalanceRank> r_ovf = r2;
        r_ovf[0].vram_keep = std::numeric_limits<uint64_t>::max() - 1024u;
        const auto d_ovf = nemochonk_plan_host_tier_rebalance(r_ovf);
        check(d_ovf[0] == 0 && d_ovf[1] == 0, "rebalance: overflowing vram_keep fails closed");

        // Decaying rebalance step cap prevents +/-12 chunk ping-pong across successive turns.
        check(nemochonk_rebalance_max_shift(-1) == 12 &&
              nemochonk_rebalance_max_shift(0) == 12 &&
              nemochonk_rebalance_max_shift(1) == 6 &&
              nemochonk_rebalance_max_shift(2) == 3 &&
              nemochonk_rebalance_max_shift(3) == 2 &&
              nemochonk_rebalance_max_shift(10) == 2,
              "rebalance_max_shift: decays 12 -> 6 -> 3 -> 2 cleanly");
    }

    // 7. Single-chunk super-window planner: in-VRAM streams mode for [17..chunk] NVMe-spill deltas.
    {
        const uint64_t nvme_ring = uint64_t(180) << 20;
        check(kNemoChonkSuperMinSingleChunk == 64 && kNemoChonkSuperMinSingleChunkNvme == 17,
              "single-chunk SW: thresholds are 64 (full-RAM) and 17 (NVMe spill)");
        check(nemochonk_super_min_single_chunk(/*fitq2_experts=*/false, /*nvme_spill=*/true) == 64 &&
              nemochonk_super_min_single_chunk(/*fitq2_experts=*/false, /*nvme_spill=*/false) == 64,
              "single-chunk SW: formats other than FITQ 2.0 keep short prompts in the RAM tier");
        check(nemochonk_super_min_single_chunk(/*fitq2_experts=*/true, /*nvme_spill=*/true) == 17 &&
              nemochonk_super_min_single_chunk(/*fitq2_experts=*/true, /*nvme_spill=*/false) == 64,
              "single-chunk SW: FITQ 2.0 starts at 17 tokens only when experts spill to NVMe");
        check(nemochonk_choose_super_window(431, 512, 32768, 5632, 3, 1536, 10,
                                            uint64_t(1) << 30, uint64_t(2) << 30, 512, nvme_ring,
                                            /*allow_single_chunk=*/false) == 0,
              "single-chunk SW: disabled when allow_single_chunk=false");
        check(nemochonk_choose_super_window(16, 512, 32768, 5632, 3, 1536, 10,
                                            uint64_t(1) << 30, uint64_t(2) << 30, 512, nvme_ring,
                                            /*allow_single_chunk=*/true, /*single_chunk_in_vram=*/true) == 0,
              "single-chunk SW: 16 tokens stays on small CPU-lane path");
        check(nemochonk_choose_super_window(17, 512, 32768, 5632, 3, 1536, 10,
                                            uint64_t(1) << 30, uint64_t(2) << 30, 512, nvme_ring,
                                            /*allow_single_chunk=*/true, /*single_chunk_in_vram=*/true) == 17,
              "single-chunk SW: accepts exact boundary 17 tokens");
        check(nemochonk_choose_super_window(512, 512, 32768, 5632, 3, 1536, 10,
                                            uint64_t(1) << 30, uint64_t(2) << 30, 512, nvme_ring,
                                            /*allow_single_chunk=*/true, /*single_chunk_in_vram=*/true) == 512,
              "single-chunk SW: accepts exact upper boundary total == chunk (512)");
        check(nemochonk_choose_super_window(431, 512, 256, 5632, 3, 1536, 10,
                                            uint64_t(1) << 30, uint64_t(2) << 30, 512, nvme_ring,
                                            /*allow_single_chunk=*/true, /*single_chunk_in_vram=*/true) == 0,
              "single-chunk SW: rejects total > max_win cleanly");
        check(nemochonk_choose_super_window(431, 512, 32768, 5632, 3, 1536, 10,
                                            uint64_t(1) << 30, uint64_t(2) << 30, 512, nvme_ring,
                                            /*allow_single_chunk=*/true, /*single_chunk_in_vram=*/true) == 431,
              "single-chunk SW: accepts 431-token incremental delta");
        // Tight host RAM (~750 MiB): in-VRAM streams mode fits (512 + 16 + 180 = 708 MiB), host-bounce mode does not.
        check(nemochonk_choose_super_window(431, 512, 32768, 5632, 3, 1536, 10,
                                            uint64_t(1) << 30, uint64_t(750) << 20, 512, nvme_ring,
                                            /*allow_single_chunk=*/true, /*single_chunk_in_vram=*/true) == 431,
              "single-chunk SW: in-VRAM mode skips h_host + stream staging ring on tight host RAM");
        check(nemochonk_choose_super_window(431, 512, 32768, 5632, 3, 1536, 10,
                                            uint64_t(1) << 30, uint64_t(750) << 20, 512, nvme_ring,
                                            /*allow_single_chunk=*/true, /*single_chunk_in_vram=*/false) == 0,
              "single-chunk SW: host-bounce mode rejects tight host RAM cleanly");
        check(nemochonk_choose_super_window(431, 512, 32768, 5632, 3, 1536, 10,
                                            uint64_t(1) << 30, uint64_t(2) << 30, 512,
                                            std::numeric_limits<uint64_t>::max(),
                                            /*allow_single_chunk=*/true, /*single_chunk_in_vram=*/true) == 0,
              "single-chunk SW: saturates UINT64_MAX nvme_stage_bytes safely in in-VRAM mode");
        check(nemochonk_choose_super_window(431, 512, 32768, 5632, 3, 1536, 10,
                                            uint64_t(250) << 20, uint64_t(2) << 30, 512, nvme_ring,
                                            /*allow_single_chunk=*/true, /*single_chunk_in_vram=*/true) == 0,
              "single-chunk SW: respects 256 MiB VRAM spare floor");

        // Multi-pass & warm 2-GPU pipelined super-window pass planner.
        check(nemochonk_plan_super_passes(0, 512, 32768, 2, true).empty(), "super_passes: empty on total=0");
        check(nemochonk_plan_super_passes(431, 512, 431, 2, true) == std::vector<int>{431},
              "super_passes: single-chunk stays 1 pass");
        check(nemochonk_plan_super_passes(12997, 512, 12997, 2, true) == std::vector<int>{12997},
              "super_passes: below pipeline threshold stays 1 pass");
        check(nemochonk_plan_super_passes(30061, 512, 30061, 2, false) == std::vector<int>{30061},
              "super_passes: cold 2-GPU stays 1 pass (no extra NVMe sweep)");
        check(nemochonk_plan_super_passes(30061, 512, 30061, 1, true) == std::vector<int>{30061},
              "super_passes: 1-GPU stays 1 pass");
        check(nemochonk_plan_super_passes(30061, 512, 30061, 2, true) == std::vector<int>({15360, 14701}),
              "super_passes: warm 2-GPU 30K splits into 2 balanced chunk-aligned passes");
        check(nemochonk_plan_super_passes(48500, 512, 32768, 2, false) == std::vector<int>({24576, 23924}),
              "super_passes: unavoidable 2-pass balances evenly even when cold");
        check(nemochonk_plan_super_passes(100000, 512, 32768, 2, true) ==
                  std::vector<int>({25088, 25088, 25088, 24736}),
              "super_passes: 100K balances cleanly across 4 passes <= 32768");
        check(nemochonk_plan_super_passes(1025, 512, 1024, 2, false) == std::vector<int>({512, 513}),
              "super_passes: avoids 1-token trailing pass when balanced split fits agreed_cap");
        check(nemochonk_plan_super_passes(400, 512, 200, 2, true).empty(),
              "super_passes: empty when single-chunk total exceeds agreed_cap");
        check(nemochonk_plan_super_passes(1024, 512, 512, 2, true).empty(),
              "super_passes: empty when multi-chunk agreed_cap <= chunk");
        check(nemochonk_plan_super_passes(20000, 512, 12000, 2, true) == std::vector<int>({10240, 9760}),
              "super_passes: non-chunk-multiple agreed_cap stays <= agreed_cap");
        check(nemochonk_plan_super_passes(30061, 512, 30061, 4, true) == std::vector<int>({10240, 10240, 9581}),
              "super_passes: world_ranks=4 warm 30K split produces 3 balanced passes");

        // Coverage-adaptive pipeline thresholds & multi-pass P* scaling (P = 1..6, plus unavoidable > 6).
        check(nemochonk_super_pipeline_min_tokens(-5) == 0 && nemochonk_super_pipeline_min_tokens(49) == 0 &&
                  nemochonk_super_pipeline_min_tokens(50) == kNemoChonkSuperPipelineMinTokens &&
                  nemochonk_super_pipeline_min_tokens(69) == kNemoChonkSuperPipelineMinTokens &&
                  nemochonk_super_pipeline_min_tokens(70) == 10240 && nemochonk_super_pipeline_min_tokens(99) == 10240 &&
                  nemochonk_super_pipeline_min_tokens(100) == 8192 && nemochonk_super_pipeline_min_tokens(120) == 8192,
              "super_pipeline_min_tokens: coverage tiers monotonic and exact");
        auto check_plan = [](int tot, int ch, int cap, int r, bool warm, int tmin, size_t want_n, const char * msg) {
            const auto p = nemochonk_plan_super_passes(tot, ch, cap, r, warm, tmin);
            int64_t sum = 0;
            for (int w : p) { check(w > 0 && w <= cap, msg); sum += w; }
            check(p.size() == want_n && sum == tot, msg);
        };
        check_plan(10239, 512, 10239, 2, true, 10240, 1u, "70%+ cov: below 10240 stays 1 pass");
        check_plan(10240, 512, 10240, 2, true, 10240, 2u, "70%+ cov: exact 10240 splits to 2 passes");
        check(nemochonk_plan_super_passes(13298, 512, 13298, 2, true, 10240) == std::vector<int>({6656, 6642}) &&
                  nemochonk_plan_super_passes(35773, 512, 32768, 2, true, 10240) == std::vector<int>({12288, 11776, 11709}),
              "70%+ cov: 12K->2p and 35K->3p balanced splits");
        check_plan(30719, 512, 32768, 2, true, 10240, 2u, "70%+ cov: 30719 stays 2 passes");
        check_plan(30720, 512, 32768, 2, true, 10240, 3u, "70%+ cov: exact 30720 advances to 3 passes");
        check_plan(8191, 512, 8191, 2, true, 8192, 1u, "full-RAM: 8191 stays 1 pass");
        check_plan(8192, 512, 8192, 2, true, 8192, 2u, "full-RAM: exact 8192 splits to 2 passes");
        check_plan(24575, 512, 24575, 2, true, 8192, 2u, "full-RAM: 24575 stays 2 passes");
        check_plan(24576, 512, 24576, 2, true, 8192, 3u, "full-RAM: exact 24576 advances to 3 passes");
        check_plan(131072, 512, 32768, 2, true, 8192, size_t(kNemoChonkSuperPipelineMaxPasses), "full-RAM: caps at 6");
        check_plan(250000, 512, 32768, 2, true, 8192, 8u, "unavoidable > MaxPasses never capped");
        check_plan(20000, 512, 20000, 2, true, 0, 1u, "T_min=0 disables optional split");
        check_plan(48500, 512, 32768, 2, true, 0, 2u, "T_min=0 preserves unavoidable split");
        check_plan(3072, 512, 3072, 4, true, 8192, 1u, "4-GPU 3K clamped to 1 pass by min_pass_tok");
        check_plan(8192, 512, 8192, 4, true, 8192, 3u, "4-GPU 8K scales to 3 passes");
        check_plan(40960, 512, 32768, 4, true, 8192, size_t(kNemoChonkSuperPipelineMaxPasses), "4-GPU 40K caps at 6");
    }

    // 8. Pure indexer-score sizing, shrink-keep cap, MTP continuation gate, and nemochonk_plan_vram union/conditionals.
    {
        check(nemochonk_indexer_scores_elems(0, 8192, 65536, 512, 32, true) == 0u,
              "indexer_scores_elems: zero n returns 0");
        check(nemochonk_indexer_scores_elems(1, 4000, 400000, 512, 32, true) == size_t(kNemoChonkLazyKvInitRows),
              "indexer_scores_elems: n=1 lazy_kv caps at kNemoChonkLazyKvInitRows (16384)");
        check(nemochonk_indexer_scores_elems(6, 4000, 400000, 512, 32, true) == 32u * size_t(kNemoChonkLazyKvInitRows),
              "indexer_scores_elems: n=6 pads to max_idx_rows (32) x 16384");
        check(nemochonk_indexer_scores_elems(64, 20000, 400000, 512, 32, true) == 64u * 40000u,
              "indexer_scores_elems: n>32 above 16K doubles seq_len cleanly");
        check(nemochonk_indexer_scores_elems(6, 20000, 30000, 512, 32, false) == 32u * 30000u,
              "indexer_scores_elems: clamps doubled seq_len to capacity");

        check(nemochonk_indexer_shrink_keep(384 * kMiB, 384 * kMiB) == 64 * kMiB,
              "indexer_shrink_keep: caps 384 MiB decode reserve at 64 MiB borrow pad");
        check(nemochonk_indexer_shrink_keep(32 * kMiB, 16 * kMiB) == 32 * kMiB,
              "indexer_shrink_keep: preserves smaller keep_free below 64 MiB");

        // MTP continuation gating across full-RAM (step_prob) and NVMe-spill (cum_prob).
        check(nemochonk_mtp_should_continue(4, 0.01f, 0.01f, /*adaptive_tau=*/false, /*nvme_spill=*/true),
              "mtp_should_continue: fixed depth (!adaptive_tau) always continues");
        check(nemochonk_mtp_should_continue(0, 0.05f, 0.05f, true, false),
              "mtp_should_continue: full-RAM d=0 always continues");
        check(!nemochonk_mtp_should_continue(1, 0.90f, 0.34f, true, false) &&
              nemochonk_mtp_should_continue(1, 0.20f, 0.35f, true, false),
              "mtp_should_continue: full-RAM d=1 gates on step_prob >= 0.35");
        check(!nemochonk_mtp_should_continue(3, 0.90f, 0.64f, true, false) &&
              nemochonk_mtp_should_continue(3, 0.10f, 0.65f, true, false),
              "mtp_should_continue: full-RAM d=3 gates on step_prob >= 0.65");
        check(!nemochonk_mtp_should_continue(0, 0.61f, 0.99f, true, true) &&
              nemochonk_mtp_should_continue(0, 0.62f, 0.62f, true, true),
              "mtp_should_continue: NVMe-spill d=0 gates on cum_prob >= 0.62");
        check(!nemochonk_mtp_should_continue(2, 0.67f, 0.99f, true, true) &&
              nemochonk_mtp_should_continue(2, 0.68f, 0.68f, true, true),
              "mtp_should_continue: NVMe-spill d=2 gates on cum_prob >= 0.68");
        check(!nemochonk_mtp_should_continue(4, 0.71f, 0.99f, true, true) &&
              nemochonk_mtp_should_continue(4, 0.72f, 0.72f, true, true),
              "mtp_should_continue: NVMe-spill d=4 gates on cum_prob >= 0.72");

        // nemochonk_plan_vram: mixer union (max not sum), conditional input_bf16, and conditional max_dq_b.
        NemoChonkConfig cfg{};
        cfg.n_layer = 2;
        cfg.hidden = 512;
        cfg.vocab = 1024;
        cfg.n_head = 8;
        cfg.n_kv_head = 1;
        cfg.head_dim = 64;
        cfg.idx_n_head = 4;
        cfg.idx_head_dim = 64;
        cfg.gdp_n_head = 8;
        cfg.gdp_dk = 64;
        cfg.gdp_dv = 64;
        cfg.gdp_inner = 512;
        cfg.gdp_r = 3;
        cfg.gdp_conv_k = 4;
        cfg.ff_dense_default = 1024;
        cfg.ff_exp_default = 512;
        cfg.moe_latent_dim = 128;
        cfg.n_expert = 16;
        cfg.n_expert_used = 2;
        cfg.n_expert_shared = 1;
        cfg.layers.resize(2);
        cfg.layers[0].is_gdp = true;
        cfg.layers[0].has_dense_ffn = true;
        cfg.layers[1].is_gdp = false;
        cfg.layers[1].has_moe = true;

        auto make_tensor = [](uint32_t type, uint64_t ne0, uint64_t ne1, uint64_t bytes) {
            GgufTensor t{};
            t.type = type;
            t.ne = {ne0, ne1};
            t.bytes = bytes;
            return t;
        };
        GgufFile g_q8;
        g_q8.tensors[nemochonk_tensor_name(cfg, 0, NemoChonkRole::AttnQ)] =
            make_tensor(GGML_Q8_0, 512, 512, (512u * 512u / 32u) * 34u);
        const auto p_q8 = nemochonk_plan_vram(g_q8, cfg, 2048, false);

        GgufFile g_bf16 = g_q8;
        g_bf16.tensors[nemochonk_tensor_name(cfg, 0, NemoChonkRole::AttnK)] =
            make_tensor(GGML_BF16, 512, 512, 512u * 512u * 2u);
        const auto p_bf16 = nemochonk_plan_vram(g_bf16, cfg, 2048, false);
        const uint64_t C = uint64_t(nemochonk_default_chunk(cfg.hidden));
        const uint64_t expect_bf16_delta = C * std::max<uint64_t>(2u * 512u, 1024u) * 2u;
        check(p_bf16.scratch_per_rank_bytes - p_q8.scratch_per_rank_bytes == expect_bf16_delta,
              "plan_vram: input_bf16 charged only when BF16 dense mats exist");

        GgufFile g_q6k = g_q8;
        g_q6k.tensors[nemochonk_tensor_name(cfg, 0, NemoChonkRole::FfnUp)] =
            make_tensor(GGML_Q6_K, 512, 1024, (512u * 1024u / 256u) * 210u);
        const auto p_q6k = nemochonk_plan_vram(g_q6k, cfg, 2048, false);
        check(p_q6k.scratch_per_rank_bytes == p_q8.scratch_per_rank_bytes,
              "plan_vram: max_dq_b omitted for native-GEMM Q6_K dense mat");

        GgufFile g_mxfp4 = g_q8;
        g_mxfp4.tensors[nemochonk_tensor_name(cfg, 0, NemoChonkRole::FfnUp)] =
            make_tensor(GGML_MXFP4, 512, 1024, (512u * 1024u / 32u) * 17u);
        const auto p_mxfp4 = nemochonk_plan_vram(g_mxfp4, cfg, 2048, false);
        check(p_mxfp4.scratch_per_rank_bytes - p_q8.scratch_per_rank_bytes == 512u * 1024u * 2u,
              "plan_vram: max_dq_b added for non-native MXFP4 dense mat, omitted for native Q8_0/Q6_K");

        // use_prefill_int8=true budgets permanent Int8Gemm (w8 + x8 + 32 MiB ws + slab for Q6_K),
        // while replacing EXL3's 2x FP16 dequant_half with 1x w8 + 32 MiB ws + x8.
        const auto p_q6k_i8 = nemochonk_plan_vram(g_q6k, cfg, 2048, false, /*use_prefill_int8=*/true);
        const uint64_t expected_i8_delta =
            512u * 1024u + C * std::max<uint64_t>(2u * 512u, 1024u) + (uint64_t(32) << 20) + (512u * 1024u) * 2u;
        check(p_q6k_i8.scratch_per_rank_bytes - p_q6k.scratch_per_rank_bytes == expected_i8_delta,
              "plan_vram: use_prefill_int8=true accounts for Int8Gemm + slab on Q6_K dense");

        GgufFile g_x3;
        g_x3.tensors[nemochonk_tensor_name(cfg, 0, NemoChonkRole::FfnUp)] =
            make_tensor(GGML_X3, 512, 1024, 512u * 1024u / 2u);
        const auto p_x3_fp16 = nemochonk_plan_vram(g_x3, cfg, 2048, false, false);
        const auto p_x3_i8 = nemochonk_plan_vram(g_x3, cfg, 2048, false, true);
        const uint64_t x3_i8_scr = 512u * 1024u + C * std::max<uint64_t>(2u * 512u, 1024u) + (uint64_t(32) << 20);
        check(p_x3_i8.scratch_per_rank_bytes + 512u * 1024u * 2u == p_x3_fp16.scratch_per_rank_bytes + x3_i8_scr,
              "plan_vram: use_prefill_int8=true swaps EXL3 dequant_half for direct Int8Gemm (no slab)");
    }

    // Dense EXL3 INT8 prefill policy (--prefill-int8 on|off).
    check(nemochonk_use_prefill_int8(-1, true, true), "prefill_int8 default: ON when supported and default_on");
    check(!nemochonk_use_prefill_int8(-1, true, false), "prefill_int8 default: OFF when default_on is false");
    check(!nemochonk_use_prefill_int8(0, true, true), "prefill_int8=0: forces OFF even on default_on GPU");
    check(nemochonk_use_prefill_int8(1, true, false), "prefill_int8=1: forces ON on supported non-default GPU");
    check(!nemochonk_use_prefill_int8(1, false, true), "prefill_int8=1: stays OFF when unsupported");

    // 4-tier offload classification & adaptive MTP tau:
    //   0 = VRAM-heavy, 1 = full-RAM heavy CPU-lane, 2 = light partial-RAM (>=75% cov), 3 = deep NVMe spill (<75% cov).
    check(nemochonk_nvme_spill_tier(false, 50 * kGiB, 100 * kGiB) == 0, "spill_tier: no bypass -> tier 0");
    check(nemochonk_nvme_spill_tier(true, 90 * kGiB, 100 * kGiB) == 2, "spill_tier: 90% cov -> light tier 2");
    check(nemochonk_nvme_spill_tier(true, 75 * kGiB, 100 * kGiB) == 2, "spill_tier: 75% cov boundary -> light tier 2");
    check(nemochonk_nvme_spill_tier(true, 60 * kGiB, 100 * kGiB) == 3, "spill_tier: 60% cov -> deep tier 3");
    check(nemochonk_nvme_spill_tier(true, 0, 0) == 3, "spill_tier: unknown total -> safe deep tier 3");
    for (int d = 0; d <= 4; ++d) {
        check(nemochonk_mtp_draft_tau_tier(d, 1) <= nemochonk_mtp_draft_tau_tier(d, 2) &&
              nemochonk_mtp_draft_tau_tier(d, 2) < nemochonk_mtp_draft_tau_tier(d, 3),
              "mtp_tau: monotonic nondecreasing across tiers 1 <= 2 < 3 at every depth");
    }
    check(nemochonk_mtp_draft_tau_tier(0, 1) < nemochonk_mtp_draft_tau_tier(0, 2),
          "mtp_tau: full-RAM CPU-lane d=0 softer than light NVMe spill");
    check(nemochonk_mtp_draft_tau_tier(2, -5) == nemochonk_mtp_draft_tau_tier(2, 0) &&
          nemochonk_mtp_draft_tau_tier(2, 99) == nemochonk_mtp_draft_tau_tier(2, 3),
          "mtp_tau: clamps out-of-range tier indices");
    check(nemochonk_mtp_should_continue_tier(0, 0.45f, 0.45f, true, 1),
          "mtp_continue: cum=0.45 captures sunk d=0 in full-RAM CPU-lane tier 1");
    check(!nemochonk_mtp_should_continue_tier(0, 0.35f, 0.35f, true, 1),
          "mtp_continue: cum=0.35 (<0.40) stops d=0 in tier 1");
    check(nemochonk_mtp_keep_after_rollout_tier(1, 0.50f, true, 1) &&
          !nemochonk_mtp_keep_after_rollout_tier(1, 0.35f, true, 1),
          "mtp_keep: tier 1 keeps sunk rollout above d=0 trunk break-even");
    check(!nemochonk_mtp_keep_after_rollout_tier(1, 0.50f, true, 2) &&
          nemochonk_mtp_keep_after_rollout_tier(1, 0.61f, true, 2),
          "mtp_keep: tier 2 enforces depth tau after rollout");
    check(!nemochonk_mtp_keep_after_rollout_tier(1, 0.61f, true, 3) &&
          nemochonk_mtp_keep_after_rollout_tier(1, 0.67f, true, 3),
          "mtp_keep: tier 3 enforces deep-NVMe depth tau after rollout");
    check(nemochonk_mtp_keep_after_rollout_tier(2, 0.10f, true, 0) &&
          nemochonk_mtp_keep_after_rollout_tier(2, 0.10f, false, 1) &&
          nemochonk_mtp_keep_after_rollout_tier(2, 0.10f, false, 3),
          "mtp_keep: tier 0 and non-adaptive always keep after rollout");
    check(nemochonk_nvme_spill_tier(true, 80 * kGiB, 100 * kGiB, 10 * kGiB, true) == 2 &&
          nemochonk_nvme_spill_tier(true, 50 * kGiB, 100 * kGiB, 10 * kGiB, true) == 3,
          "spill_tier: scan_bypass tiers 2/3 supersede full-RAM tier 1");
    check(nemochonk_mtp_should_continue_tier(1, 0.61f, 0.70f, true, 2),
          "mtp_continue: cum=0.61 continues in light tier 2");
    check(!nemochonk_mtp_should_continue_tier(1, 0.61f, 0.70f, true, 3),
          "mtp_continue: cum=0.61 stops in deep tier 3");
    check(!nemochonk_mtp_should_continue_tier(0, 0.45f, 0.45f, true, 2),
          "mtp_continue: cum=0.45 (<0.55) stops even in light tier 2");
    check(nemochonk_mtp_vram_spread(false) == 1.6 && nemochonk_mtp_vram_spread(true) == 3.75,
          "mtp_vram_spread: 1.6x full-RAM, 3.75x under NVMe spill");
    check(nemochonk_mtp_vram_spread(true, /*fitq2_experts=*/false) == 3.4 && nemochonk_mtp_vram_spread(false, false) == 1.6,
          "mtp_vram_spread: files without FITQ 2.0 experts keep 3.4x");

    // High-cap HostTier trigger (84% cap for models whose experts exceed 60% of host RAM, e.g. IQ2_XXS on 128 GiB)
    // and heavy-RAM full-fit Tier-1 MTP gating.
    check(nemochonk_host_tier_high_cap(106 * kGiB, 116 * kGiB, 125 * kGiB),
          "high_cap: IQ2_XXS 116 GiB (106 GiB experts) on 125 GiB RAM lifts cap to 84%");
    check(nemochonk_host_tier_high_cap(148 * kGiB, 159 * kGiB, 125 * kGiB),
          "high_cap: EXL3 159 GiB on 125 GiB RAM lifts cap to 84%");
    check(!nemochonk_host_tier_high_cap(55 * kGiB, 62 * kGiB, 125 * kGiB),
          "high_cap: Nano 95B (~62 GiB) on 125 GiB RAM stays at default 60% cap");
    check(!nemochonk_host_tier_high_cap(0, 100 * kGiB, 125 * kGiB) &&
          !nemochonk_host_tier_high_cap(100 * kGiB, 100 * kGiB, 0),
          "high_cap: zero inputs fail closed");
    check(nemochonk_host_tier_high_cap(std::numeric_limits<uint64_t>::max(),
                                       std::numeric_limits<uint64_t>::max(), 125 * kGiB),
          "high_cap: overflow-safe at UINT64_MAX");

    // Pinned host tier for a model larger than RAM (Flash 422B MXFP4_MOE, ~212 GiB routed experts, on .11's
    // 131,756,448 kB host with ~120 GiB available at load): the plan must keep the shared oversized-model reserve
    // (9 % of host RAM) free after pinning. The earlier 88 % cap / 7.85 GiB reserve pinned 110.3 GiB and left
    // < 10 GiB MemAvailable (host memguard SIGKILL, 12-21).
    {
        const size_t host_total = size_t(131756448) * 1024u;
        const size_t host_avail = 120 * kGiB;
        const size_t chunk = 512u << 20;
        const auto p = nemochonk_plan_host_tier(host_avail, host_total, 212 * kGiB, 212 * kGiB, 1, 1, 8 * chunk, chunk,
                                                size_t(2) << 20, /*high_cap=*/true);
        const size_t pct9 = (host_total / 100u) * 9u;
        check(p.elastic_chunks > 0, "host_tier_plan: Flash 422B on 125 GiB gets a pinned tier");
        check(p.reserve_bytes >= pct9, "host_tier_plan: oversized reserve is >= 9% of host RAM");
        check(host_avail >= p.want_bytes + p.reserve_bytes,
              "host_tier_plan: pinned tier leaves the reserve free in MemAvailable");
        check(p.want_bytes <= (host_total / 100u) * 84u, "host_tier_plan: oversized auto cap is 84% of host RAM");
        HostTierEnv cap;
        cap.mode = HostTierEnv::CapGiB;
        cap.cap_bytes = 100 * kGiB;
        const auto pc = nemochonk_plan_host_tier(host_avail, host_total, 212 * kGiB, 212 * kGiB, 1, 1, 8 * chunk, chunk,
                                                 size_t(2) << 20, true, cap);
        check(pc.want_bytes <= 100 * kGiB && pc.want_bytes > 90 * kGiB, "host_tier_plan: TQLLM_HOST_TIER=100 caps at 100 GiB");
    }

    check(nemochonk_heavy_ram_offload(16 * kGiB, 53 * kGiB),
          "heavy_ram_offload: 30% VRAM residency is heavy RAM offload");
    check(nemochonk_heavy_ram_offload(59 * kGiB, 100 * kGiB) &&
          !nemochonk_heavy_ram_offload(60 * kGiB, 100 * kGiB),
          "heavy_ram_offload: exact 60% VRAM boundary");
    check(!nemochonk_heavy_ram_offload(0, 0), "heavy_ram_offload: zero total returns false");

    check(nemochonk_nvme_spill_tier(false, 53 * kGiB, 53 * kGiB, 16 * kGiB, /*host_tier_active=*/true) == 1,
          "spill_tier: full-RAM heavy CPU-lane offload (30% VRAM) uses soft tier 1 MTP gate");
    check(nemochonk_nvme_spill_tier(false, 53 * kGiB, 53 * kGiB, 16 * kGiB, /*host_tier_active=*/false) == 0,
          "spill_tier: inactive host tier stays at tier 0");
    check(nemochonk_nvme_spill_tier(false, 100 * kGiB, 100 * kGiB, 75 * kGiB, /*host_tier_active=*/true) == 0,
          "spill_tier: 75% VRAM residency stays at tier 0");

    // Dense INT8 path planner shared by load_weights() and project().
    check(nemochonk_dense_i8_path(256, 256, 128, true) == NemoChonkDenseI8Path::Direct,
          "dense_i8_path: X3 256x256 align=128 -> Direct");
    check(nemochonk_dense_i8_path(192, 256, 128, true) == NemoChonkDenseI8Path::None,
          "dense_i8_path: X3 non-128 rows -> None");
    check(nemochonk_dense_i8_path(256, 256, 0, true) == NemoChonkDenseI8Path::Direct &&
          nemochonk_dense_i8_path(256, 64, 0, true) == NemoChonkDenseI8Path::None,
          "dense_i8_path: align=0 direct requires 128x128");
    check(nemochonk_dense_i8_path(64, 128, 1, false) == NemoChonkDenseI8Path::Slab,
          "dense_i8_path: IQ4L align=1 -> Slab");
    check(nemochonk_dense_i8_path(64, 128, 16, false) == NemoChonkDenseI8Path::Slab &&
          nemochonk_dense_i8_path(20, 128, 16, false) == NemoChonkDenseI8Path::None,
          "dense_i8_path: DenseTiled align=16 enforces row alignment");
    check(nemochonk_dense_i8_path(64, 128, 0, false) == NemoChonkDenseI8Path::None &&
          nemochonk_dense_i8_path(6, 128, 1, false) == NemoChonkDenseI8Path::None &&
          nemochonk_dense_i8_path(64, 6, 1, false) == NemoChonkDenseI8Path::None &&
          nemochonk_dense_i8_path(0, 128, 1, false) == NemoChonkDenseI8Path::None &&
          nemochonk_dense_i8_path(64, 133148, 1, false) == NemoChonkDenseI8Path::None &&
          nemochonk_dense_i8_path(64, 133144, 1, false) == NemoChonkDenseI8Path::Slab,
          "dense_i8_path: rejects unsupported/unaligned/zero/int32-overflow shapes");
    check(nemochonk_mul_div_u64(100u, 3u, 5u) == 60u &&
          nemochonk_mul_div_u64(std::numeric_limits<uint64_t>::max(), 3u, 5u) > (uint64_t(1) << 62),
          "mul_div_u64: exact and overflow-safe");

    // 10. Bounded 2-slot pinned double-buffer staging cursor: coalesces small uploads,
    //     fences slot rollover, waits before slot reuse, and slices multi-slot payloads.
    {
        NemoChonkStagingCursor cur(1024 * 1024, 256);  // 2 x 1 MiB slots, 256-byte aligned
        check(!cur.any_in_flight(), "staging_cursor: initially idle");

        const auto s1 = cur.next_slice(300);  // slot 0, [0..300)
        check(s1.write_slot == 0 && s1.slot_offset == 0 && s1.take_bytes == 300 &&
              s1.flush_slot == -1 && s1.wait_slot == -1,
              "staging_cursor: first small upload takes slot 0 offset 0 without flush/wait");
        check(cur.any_in_flight(), "staging_cursor: reports in-flight after staging");

        const auto s2 = cur.next_slice(1000);  // coalesced into slot 0 at aligned offset 512
        check(s2.write_slot == 0 && s2.slot_offset == 512 && s2.take_bytes == 1000 &&
              s2.flush_slot == -1 && s2.wait_slot == -1,
              "staging_cursor: second small upload coalesces into slot 0 at 256B alignment");

        // Remaining space in slot 0 is 1048576 - 1536 = 1047040 >= 64 KiB, so a 2.5 MiB payload slices:
        //   slice A: 1047040 B in slot 0
        //   slice B: flushes slot 0, switches to slot 1 (no wait yet), takes 1048576 B
        //   slice C: flushes slot 1, switches to slot 0, WAITS on slot 0's fence event, takes remainder
        size_t rem = 2600000;
        const auto a = cur.next_slice(rem);
        rem -= a.take_bytes;
        check(a.write_slot == 0 && a.slot_offset == 1536 && a.flush_slot == -1 && a.wait_slot == -1 && a.take_bytes == 1047040,
              "staging_cursor: fills remaining tail of slot 0 when >= 64 KiB");

        const auto b = cur.next_slice(rem);
        rem -= b.take_bytes;
        check(b.flush_slot == 0 && b.wait_slot == -1 && b.write_slot == 1 && b.slot_offset == 0 && b.take_bytes == 1048576,
              "staging_cursor: flushes slot 0 and switches to clean slot 1");

        const auto c = cur.next_slice(rem);
        rem -= c.take_bytes;
        check(c.flush_slot == 1 && c.wait_slot == 0 && c.write_slot == 0 && c.slot_offset == 0 && rem == 0,
              "staging_cursor: flushes slot 1 and waits on slot 0 event before reusing slot 0");

        cur.reset();
        check(!cur.any_in_flight(), "staging_cursor: reset clears in-flight state");
    }

    // 11. Device arena slab sub-allocator cursor: batches small (<= 4 MiB) tensors into 256B-aligned slabs,
    //     falls back to direct cudaMalloc on > 4 MiB tensors or tight VRAM headroom.
    {
        NemoChonkSlabCursor slab(32 * kMiB, 256);
        const auto p1 = slab.plan_alloc(500);
        check(!p1.direct && p1.new_slab_bytes == 32 * kMiB && p1.offset == 0,
              "slab_cursor: opens initial 32 MiB slab for small tensor");
        const auto p2 = slab.plan_alloc(1024);
        check(!p2.direct && p2.new_slab_bytes == 0 && p2.offset == 512,
              "slab_cursor: sub-allocates at 256B alignment without new cudaMalloc");
        const auto p_4m = slab.plan_alloc(4 * kMiB);
        check(!p_4m.direct && p_4m.new_slab_bytes == 0 && p_4m.offset == 1536,
              "slab_cursor: 4 MiB tensor fits <= 4 MiB sub-allocation ceiling");
        const auto p_6m = slab.plan_alloc(6 * kMiB);  // > 4 MiB cap
        check(p_6m.direct && p_6m.new_slab_bytes == 0 && p_6m.charged_bytes == 6 * kMiB,
              "slab_cursor: > 4 MiB tensor uses direct allocation without stranding slab space");
        const auto p_big = slab.plan_alloc(20 * kMiB);
        check(p_big.direct && p_big.new_slab_bytes == 0 && p_big.charged_bytes == 20 * kMiB,
              "slab_cursor: 20 MiB tensor uses direct allocation without disturbing open slab");
        const auto p3 = slab.plan_alloc(256);
        check(!p3.direct && p3.new_slab_bytes == 0 && p3.offset == 1536 + 4 * kMiB,
              "slab_cursor: open slab remains usable after direct allocations");
        slab.close_slab();
        const auto p_tight = slab.plan_alloc(2 * kMiB, /*max_headroom=*/12 * kMiB);
        check(p_tight.direct && p_tight.charged_bytes == 2 * kMiB,
              "slab_cursor: tight VRAM cap (< slab_cap) falls back to exact direct allocation");
    }

    // 12. Fair per-layer cold quotas & prefix-invariant multi-turn prefill boundaries.
    {
        const std::vector<int> cold_tot = {100, 100, 100, 100};
        const std::vector<int> cls_of = {0, 0, 0, 0};
        const auto q_full = nemochonk_fair_cold_quotas(cold_tot, cls_of, {500}, 32);
        check(q_full == cold_tot, "fair_cold_quotas: full RAM grants 100% of cold experts to every layer");

        const auto q_part = nemochonk_fair_cold_quotas(cold_tot, cls_of, {140}, 32);
        check(q_part.size() == 4 && q_part[0] == 44 && q_part[1] == 32 && q_part[2] == 32 && q_part[3] == 32,
              "fair_cold_quotas: partial RAM distributes 32-expert steps evenly across all layers");

        // Turn boundaries: Turn 1 boundaries are an exact prefix of Turn 2 boundaries.
        const uint32_t kInst = 3, kInstEnd = 4;
        std::vector<uint32_t> t1(320, 10);
        t1[280] = kInst;     // system prompt boundary >= 256
        t1[319] = kInstEnd;  // end of Turn 1 user prompt -> boundary 320
        std::vector<uint32_t> t2 = t1;
        t2.insert(t2.end(), 25, 11);  // assistant reply
        t2.push_back(kInst);
        t2.insert(t2.end(), 18, 12);  // Turn 2 user question
        t2.push_back(kInstEnd);
        const auto b1 = nemochonk_turn_boundaries(t1, kInst, kInstEnd);
        const auto b2 = nemochonk_turn_boundaries(t2, kInst, kInstEnd);
        check(b1.size() == 2 && b1[0] == 280 && b1[1] == 320,
              "turn_boundaries: Turn 1 captures system [INST] and Turn 1 [/INST]+1");
        check(b2.size() == 3 && b2[0] == 280 && b2[1] == 320 && b2[2] == t2.size(),
              "turn_boundaries: Turn 2 preserves Turn 1 boundaries identically as a prefix");

        // Boundaries inside an image placeholder span are never split.
        const std::vector<ImageSpanKey> img_spans = {{270u, 30u, 0x1234ull}};  // covers [270, 300), enclosing 280
        const auto b_img = nemochonk_turn_boundaries(t1, kInst, kInstEnd, img_spans);
        check(b_img.size() == 1 && b_img[0] == 320,
              "turn_boundaries: excludes split points strictly inside an image token span");

        // [/INST]+1 < sys_target is kept sorted and stays prefix-invariant before/after later [INST] and [/INST].
        std::vector<uint32_t> early(400, 10);
        early[200] = kInstEnd; early[300] = kInst;
        std::vector<uint32_t> early_ext = early;
        early_ext.resize(450, 11); early_ext[350] = kInstEnd;
        check(nemochonk_turn_boundaries({early.begin(), early.begin() + 250}, kInst, kInstEnd) == std::vector<size_t>{201u},
              "turn_boundaries: prefix before sys [INST] keeps early [/INST]+1");
        check(nemochonk_turn_boundaries(early, kInst, kInstEnd) == std::vector<size_t>({201u, 300u}) &&
              nemochonk_turn_boundaries(early_ext, kInst, kInstEnd) == std::vector<size_t>({201u, 300u, 351u}),
              "turn_boundaries: retains [/INST]+1 < sys_target sorted and prefix-invariant across later [/INST]");
        // Strict prefix invariance across >16 short (<128-token) turns (t16 is an exact prefix of t17..t21).
        std::vector<uint32_t> conv(280, 10); conv.push_back(kInst);
        std::vector<size_t> prev_b, expected = {280u};
        bool short_turns_ok = true;
        for (int turn = 1; turn <= 21; ++turn) {
            if (turn > 1) { conv.insert(conv.end(), 10, 11); conv.push_back(kInst); }
            conv.insert(conv.end(), 10, 12); conv.push_back(kInstEnd); expected.push_back(conv.size());
            const auto cur_b = nemochonk_turn_boundaries(conv, kInst, kInstEnd);
            short_turns_ok &= (cur_b == expected) && (prev_b.empty() || std::equal(prev_b.begin(), prev_b.end(), cur_b.begin()));
            prev_b = cur_b;
        }
        check(short_turns_ok, "turn_boundaries: >16 short (<128-token) turns stay strictly prefix-invariant");
    }

    // 13. Full-disjoint L1+L2 HostTier mode when 85% <= HostTier < 100% (e.g. 8/10 GiB TQ_Compact).
    {
        constexpr size_t kGiB = size_t(1) << 30;
        check(nemochonk_host_tier_full_disjoint(30u * kGiB, 32u * kGiB, false),
              "full_disjoint: enabled when attached < total and !true_partial_ram");
        check(!nemochonk_host_tier_full_disjoint(32u * kGiB, 32u * kGiB, false),
              "full_disjoint: disabled when 100% of experts fit in HostTier");
        check(!nemochonk_host_tier_full_disjoint(10u * kGiB, 200u * kGiB, true),
              "full_disjoint: disabled when true_partial_ram (NVMe spill)");

        // Scan-guard policy (98% floor combined coverage threshold + edge cases).
        const size_t kTot = 100u * kGiB;
        check(nemochonk_host_tier_scan_guard(60u * kGiB, kTot, 24u * kGiB, /*true_partial=*/true),
              "scan_guard: ON when true_partial_ram (84% combined)");
        check(nemochonk_host_tier_scan_guard(66u * kGiB, kTot, 24u * kGiB, /*true_partial=*/false),
              "scan_guard: ON at 90% combined coverage (< 98%)");
        check(nemochonk_host_tier_scan_guard(73u * kGiB, kTot, 24u * kGiB, /*true_partial=*/false),
              "scan_guard: ON at 97% combined coverage (< 98%)");
        check(!nemochonk_host_tier_scan_guard(74u * kGiB, kTot, 24u * kGiB, /*true_partial=*/false),
              "scan_guard: OFF at 98% combined coverage");
        check(!nemochonk_host_tier_scan_guard(kTot, kTot, 10u * kGiB, /*true_partial=*/false),
              "scan_guard: OFF when HostTier covers 100%");
        check(!nemochonk_host_tier_scan_guard(0u, kTot, 10u * kGiB, /*true_partial=*/false) &&
              !nemochonk_host_tier_scan_guard(10u * kGiB, 0u, 0u, /*true_partial=*/false),
              "scan_guard: OFF when attached == 0 or total == 0");
        check(!nemochonk_host_tier_scan_guard(50u * kGiB, kTot, std::numeric_limits<size_t>::max(), false),
              "scan_guard: saturates SIZE_MAX vram_bank_bytes safely");
        check(nemochonk_host_tier_scan_guard(97u, 101u, 0u, false) &&
              !nemochonk_host_tier_scan_guard(98u, 101u, 0u, false),
              "scan_guard: non-multiple-of-100 floor threshold (floor(101*98/100) == 98)");
    }

    // 14. Vision-lent bank tiered low-cap seed clamping (#295).
    {
        check(nemochonk_lent_seed_count(40u, 8, 16) == 16u,
              "vision_refill: clamps seed count to planned_slots when tiered cap < 32");
        check(nemochonk_lent_seed_count(40u, 8, 64) == 32u,
              "vision_refill: seeds up to max(n_expert_used, 32) when bank has room");
        check(nemochonk_lent_seed_count(40u, 48, 64) == 40u,
              "vision_refill: never exceeds hot_count when n_expert_used > hot_count");
        check(nemochonk_lent_seed_count(0u, 8, 32) == 0u && nemochonk_lent_seed_count(10u, 8, 0) == 0u,
              "vision_refill: zero hot experts or zero planned slots returns 0");
    }

    // 15. Pure CUDA-free DSA graph bucket/split plan & bounded LRU + bank-invalidation graph tracker (#311 step 1).
    {
        // One split count for every decode / verify width (#377): a row's attention sum must not depend on its block.
        for (int n_head : {16, 32}) {
            for (int n = 1; n <= 8; ++n)
                check(nemochonk_mqa_splits(n, n_head, 256, true) == 16, "mqa_splits: 16 at every verify width");
            check(nemochonk_mqa_splits(9, n_head, 256, true) == 0, "mqa_splits: prompt blocks keep their own kernel");
            check(nemochonk_mqa_splits(1, n_head, 256, false) == 0, "mqa_splits: none without the split buffer");
        }
        check(nemochonk_mqa_splits(1, 8, 256, true) == 0 && nemochonk_mqa_splits(1, 16, 128, true) == 0 &&
                  nemochonk_mqa_splits(0, 16, 256, true) == 0,
              "mqa_splits: only for 16-head groups of 256-wide heads");

        // Dense: one plan, so one graph per width, from the first token to top_k.
        const auto p10 = nemochonk_dsa_graph_plan(10, 1, 2048, 32768, true);
        check(!p10.sparse && p10.seq_stride == 0 && !p10.use_mb, "dsa_graph_plan: dense needs no stride or radix top-k");
        for (int pos : {11, 511, 519, 774, 1023, 1099, 2040})
            for (int n : {1, 2, 4, 8})
                check(nemochonk_dsa_graph_plan(pos, n, 2048, 32768, true) == p10,
                      "dsa_graph_plan: dense plan is the same at every position and width");

        // Sparse transition (top_k = 2048, bucket 4096): constant key across 2048..4095.
        const auto ps1 = nemochonk_dsa_graph_plan(2048, 1, 2048, 32768, true);
        const auto ps2 = nemochonk_dsa_graph_plan(3999, 1, 2048, 32768, true);
        check(ps1.sparse && ps1.seq_stride == 4096 && !ps1.use_mb && ps1 == ps2,
              "dsa_graph_plan: sparse <= 4096 uses single 4096-aligned bucket");

        // Sparse > 4096: enables multi-block radix topk and aligns seq_stride to 4096, clamped at capacity.
        const auto pb1 = nemochonk_dsa_graph_plan(4096, 1, 2048, 32768, true);
        const auto pb2 = nemochonk_dsa_graph_plan(8100, 4, 2048, 32768, true);
        const auto pcap = nemochonk_dsa_graph_plan(4096, 1, 2048, 5000, true);
        check(pb1.sparse && pb1.use_mb && pb1.seq_stride == 8192,
              "dsa_graph_plan: pos=4096,n=1 aligns stride to 8192 with multi-block topk");
        check(pb2 == pb1,
              "dsa_graph_plan: verify n=4 shares 8192 bucket stride");
        check(pcap.seq_stride == 5000 && pcap.use_mb,
              "dsa_graph_plan: clamps stride bucket to capacity");

        // Straddling top_k while pos+n > 4096 (pos + 1 <= top_k < pos + n): keep use_mb=false so -1 padding matches 1b.
        const auto p_straddle = nemochonk_dsa_graph_plan(4094, 4, 4095, 32768, true);
        check(p_straddle.sparse && !p_straddle.use_mb,
              "dsa_graph_plan: block straddling top_k keeps single-block topk");

        // Graph plan: Warmup -> Capture -> Replay, bounded <= kNemoChonkMaxDecodeGraphs (32), bank_gen invalidates all.
        const auto gpol = nemochonk_decode_graph_policy();
        check(gpol.max_slots == kNemoChonkMaxDecodeGraphs && gpol.warmup_hits == 1 &&
                  gpol.retry_clear_on_oom && gpol.disable_on_failure && gpol.min_free_bytes == 0u,
              "graph_plan: policy matches NemoChonk decode graph defaults");
        GraphCachePlan<NemoChonkDecodeGraphKey, std::vector<uint64_t>> tr(gpol);
        std::vector<uint64_t> gens_a = {1u, 1u, 1u};
        NemoChonkDecodeGraphKey k1{};
        k1.n = 1;
        k1.seq_stride = 4096;

        auto d = tr.pick(k1, gens_a);
        check(d.action == GraphAction::Warmup && d.slot == -1,
              "graph_plan: 1st call runs eager warmup");
        tr.record_warmup(k1);
        d = tr.pick(k1, gens_a);
        check(d.action == GraphAction::Capture && d.slot == 0 && tr.live_count() == 0,
              "graph_plan: 2nd call picks slot 0 without marking live before commit");
        tr.commit_capture(d.slot, k1);
        check(tr.live_count() == 1 && tr.stats().captures == 1u,
              "graph_plan: commit_capture marks slot 0 live");
        d = tr.pick(k1, gens_a);
        check(d.action == GraphAction::Replay && d.slot == 0 && tr.live_count() == 1,
              "graph_plan: 3rd call replays slot 0");

        // Fill > kNemoChonkMaxDecodeGraphs (40 distinct keys): live_count never exceeds kNemoChonkMaxDecodeGraphs (32).
        for (int i = 2; i <= 40; ++i) {
            NemoChonkDecodeGraphKey ki{};
            ki.n = i;
            auto dw = tr.pick(ki, gens_a);
            check(dw.action == GraphAction::Warmup, "graph_plan: new key warms up");
            tr.record_warmup(ki);
            auto dc = tr.pick(ki, gens_a);
            check(dc.action == GraphAction::Capture && dc.slot >= 0 &&
                      size_t(dc.slot) < kNemoChonkMaxDecodeGraphs,
                  "graph_plan: capture stays within bounded slot table");
            tr.commit_capture(dc.slot, ki);
            check(tr.live_count() <= kNemoChonkMaxDecodeGraphs,
                  "graph_plan: live_count stays <= kNemoChonkMaxDecodeGraphs");
        }
        check(tr.live_count() == kNemoChonkMaxDecodeGraphs,
              "graph_plan: table reaches exact bounded cap");

        // Pure graph eligibility predicate: all conditions required.
        check(nemochonk_can_graph_step(false, false, 1, 1, 8, false, false, true, true),
              "can_graph_step: plain decode pos=1 resident eligible");
        check(nemochonk_can_graph_step(false, false, 512, 8, 8, false, false, true, true),
              "can_graph_step: verify width 8 resident eligible");
        check(!nemochonk_can_graph_step(true, false, 1, 1, 8, false, false, true, true),
              "can_graph_step: prefill excluded");
        check(!nemochonk_can_graph_step(false, true, 1, 1, 8, false, false, true, true),
              "can_graph_step: capture buffer call excluded");
        check(!nemochonk_can_graph_step(false, false, 0, 1, 8, false, false, true, true),
              "can_graph_step: pos=0 recurrent reset excluded");
        check(!nemochonk_can_graph_step(false, false, 1, 9, 8, false, false, true, true),
              "can_graph_step: n > verify_max excluded");
        check(!nemochonk_can_graph_step(false, false, 1, 1, 8, true, false, true, true),
              "can_graph_step: disabled excluded");
        check(!nemochonk_can_graph_step(false, false, 1, 1, 8, false, true, true, true),
              "can_graph_step: nc_place_trace excluded");
        check(!nemochonk_can_graph_step(false, false, 1, 1, 8, false, false, false, true),
              "can_graph_step: missing pos buffer excluded");
        check(!nemochonk_can_graph_step(false, false, 1, 1, 8, false, false, true, false),
              "can_graph_step: partial-bank / non-resident excluded");

        // Any bank generation change (loan, refill, rollback, shrink) drops ALL live graphs immediately.
        const std::vector<uint64_t> gens_b = {1u, 2u, 1u};
        d = tr.pick(k1, gens_b);
        check(d.action == GraphAction::Warmup && d.invalidated && tr.live_count() == 0 &&
                  tr.stats().invalidations == 1u,
              "graph_plan: bank_gen bump clears all live graphs and increments invalidations");
        tr.record_warmup(k1);
        const uint64_t caps_before = tr.stats().captures;
        d = tr.pick(k1, gens_b);
        check(d.action == GraphAction::Capture && tr.live_count() == 0 && tr.stats().captures == caps_before,
              "graph_plan: uncommitted capture leaves slot empty and capture counter unchanged");
        const auto d_retry = tr.pick(k1, gens_b);
        check(d_retry.action == GraphAction::Capture && d_retry.slot == d.slot && tr.live_count() == 0,
              "graph_plan: uncommitted slot is reused on subsequent capture attempt");
        tr.commit_capture(d_retry.slot, k1);
        check(tr.live_count() == 1 && tr.stats().captures == caps_before + 1u,
              "graph_plan: cleanly re-captures after bank change");
        check(tr.should_retry_oom(), "graph_plan: OOM retry enabled when live slots exist");
        const int retry_slot = tr.clear_for_oom_retry();
        check(retry_slot == 0 && tr.live_count() == 0,
              "graph_plan: clear_for_oom_retry drops live slots for single retry");
        tr.commit_capture(retry_slot, k1);
        check(tr.live_count() == 1, "graph_plan: retry capture commits into slot 0");
        tr.invalidate();
        check(tr.live_count() == 0 && tr.stats().invalidations == 2u,
              "graph_plan: explicit invalidate clears all live graphs");
        tr.invalidate();
        check(tr.stats().invalidations == 2u,
              "graph_plan: explicit invalidate when already empty is a no-op");

        // Permanent disable on unrecovered capture failure also evicts previously committed live slots.
        GraphCachePlan<NemoChonkDecodeGraphKey, std::vector<uint64_t>> tr_fail(gpol);
        (void)tr_fail.pick(k1, gens_a);
        tr_fail.record_warmup(k1);
        const auto dc_ok = tr_fail.pick(k1, gens_a);
        tr_fail.commit_capture(dc_ok.slot, k1);
        check(tr_fail.live_count() == 1, "graph_plan: live slot committed before failure");
        NemoChonkDecodeGraphKey k2 = k1;
        k2.n = 2;
        (void)tr_fail.pick(k2, gens_a);
        tr_fail.record_warmup(k2);
        const auto dc_fail = tr_fail.pick(k2, gens_a);
        check(dc_fail.action == GraphAction::Capture, "graph_plan: ready to capture k2 before failure");
        tr_fail.record_failure(k2);
        check(tr_fail.disabled() && tr_fail.live_count() == 0 &&
                  tr_fail.pick(k1, gens_a).action == GraphAction::Eager,
              "graph_plan: capture failure clears live slots and disables further graph captures");

        // Ranks with 0 local MoE layers use an empty bank_gen epoch vector and distinguish key fields.
        GraphCachePlan<NemoChonkDecodeGraphKey, std::vector<uint64_t>> tr_dense(gpol);
        const std::vector<uint64_t> gens_empty{};
        NemoChonkDecodeGraphKey kd0 = k1, kd1 = k1, kd2 = k1;
        kd1.greedy_in_graph = true;
        kd2.idx_scores_ptr = 0x1000u;
        check(!(kd0 == kd1) && !(kd0 == kd2), "graph_plan: key distinguishes greedy_in_graph and idx_scores_ptr");
        check(tr_dense.pick(kd0, gens_empty).action == GraphAction::Warmup, "graph_plan: empty epoch warmup");
        tr_dense.record_warmup(kd0);
        const auto d_empty = tr_dense.pick(kd0, gens_empty);
        check(d_empty.action == GraphAction::Capture && !d_empty.invalidated, "graph_plan: empty epoch capture");
        tr_dense.commit_capture(d_empty.slot, kd0);
        check(tr_dense.pick(kd0, gens_empty).action == GraphAction::Replay && tr_dense.stats().invalidations == 0u,
              "graph_plan: empty epoch replays without spurious invalidation");

        // Regression test (p5_json -13%): 6 MTP widths across dense / sparse attention (12 active keys) must stay resident
        // without LRU thrashing and zero recaptures when returning to dense.
        GraphCachePlan<NemoChonkDecodeGraphKey, std::vector<uint64_t>> mix(gpol);
        for (bool sp : {false, true}) {
            for (int w = 1; w <= 6; ++w) {
                NemoChonkDecodeGraphKey k{};
                k.n = w;
                k.sample = true;
                k.save_verify = (w > 1);
                k.sparse = sp;
                check(mix.pick(k, gens_a).action == GraphAction::Warmup, "mix_thrash: warmup");
                mix.record_warmup(k);
                const auto dc = mix.pick(k, gens_a);
                check(dc.action == GraphAction::Capture, "mix_thrash: capture");
                mix.commit_capture(dc.slot, k);
            }
        }
        check(mix.stats().captures == 12u, "mix_thrash: 12 initial captures across dense / sparse");
        for (int w = 1; w <= 6; ++w) {
            NemoChonkDecodeGraphKey k{};
            k.n = w;
            k.sample = true;
            k.save_verify = (w > 1);
            check(mix.pick(k, gens_a).action == GraphAction::Replay,
                  "mix_thrash: dense stays resident without eviction after sparse");
        }
        check(mix.stats().captures == 12u, "mix_thrash: zero recaptures after regime switch");
    }

    // 16. Step 1c load-time dense quantization planner (Q8_0 / FP8 / NVFP4 + sensitive role exclusions).
    {
        check(nemochonk_resolve_dense_quant("off", true, true, true) == NemoChonkDenseQuant::Off &&
              nemochonk_resolve_dense_quant("q8_0", true, true, true) == NemoChonkDenseQuant::Q8_0 &&
              nemochonk_resolve_dense_quant("fp8", false, false, false) == NemoChonkDenseQuant::Fp8 &&
              nemochonk_resolve_dense_quant("nvfp4", false, false, false) == NemoChonkDenseQuant::NvFp4,
              "resolve_dense_quant: explicit modes resolve directly");
        check(nemochonk_resolve_dense_quant("auto", false, false, false) == NemoChonkDenseQuant::Q8_0 &&
              nemochonk_resolve_dense_quant("auto", true, true, false) == NemoChonkDenseQuant::Fp8 &&
              nemochonk_resolve_dense_quant("auto", true, true, true) == NemoChonkDenseQuant::NvFp4 &&
              nemochonk_resolve_dense_quant("auto", false, false, true, false) == NemoChonkDenseQuant::Off &&
              nemochonk_resolve_dense_quant("q8_0", false, false, false, false) == NemoChonkDenseQuant::Q8_0,
              "resolve_dense_quant: auto chooses Q8_0/Fp8/NvFp4, falls back to Off without requant, explicit q8_0 stays");
        {
            // 60 GB of weights on GPUs with 40 and 24 GB free. Each GPU alone saw 2 x 40 (fits) or 2 x 24 (tight): two formats.
            constexpr uint64_t GB = 1000000000u;
            const NemoChonkRankMemory big{40 * GB, 1, 1}, small{24 * GB, 1, 1}, old{24 * GB, 0, 0}, no_rq{24 * GB, 0, 0, 0};
            check(nemochonk_resolve_split_dense_quant("auto", {big, big}, 60 * GB) != nemochonk_resolve_split_dense_quant("auto", {small, small}, 60 * GB),
                  "split dense quant: the two GPUs' own views differ");
            check(nemochonk_resolve_split_dense_quant("auto", {big, small}, 60 * GB) == NemoChonkDenseQuant::Fp8 &&
                  nemochonk_resolve_split_dense_quant("auto", {small, big}, 60 * GB) == NemoChonkDenseQuant::Fp8 &&
                  nemochonk_resolve_split_dense_quant("auto", {big, small}, 64 * GB + 1) == NemoChonkDenseQuant::NvFp4,
                  "split dense quant: decided from the memory of all GPUs");
            check(nemochonk_resolve_split_dense_quant("auto", {big, old}, 60 * GB) == NemoChonkDenseQuant::Q8_0 &&
                  nemochonk_resolve_split_dense_quant("auto", {big, old}, 90 * GB) == NemoChonkDenseQuant::Q8_0 &&
                  nemochonk_resolve_split_dense_quant("auto", {big, no_rq}, 60 * GB) == NemoChonkDenseQuant::Off &&
                  nemochonk_resolve_split_dense_quant("q8_0", {big, no_rq}, 60 * GB) == NemoChonkDenseQuant::Q8_0 &&
                  nemochonk_resolve_split_dense_quant("nvfp4", {big, old}, 60 * GB) == NemoChonkDenseQuant::NvFp4,
                  "split dense quant: only formats every GPU has; a format that was asked for stays");
        }
        check(nemochonk_role_is_dense_quant_sensitive(NemoChonkRole::FfnGateInp) &&
              nemochonk_role_is_dense_quant_sensitive(NemoChonkRole::SsmAlpha) &&
              nemochonk_role_is_dense_quant_sensitive(NemoChonkRole::SsmBeta) &&
              nemochonk_role_is_dense_quant_sensitive(NemoChonkRole::IdxAttnK) &&
              nemochonk_role_is_dense_quant_sensitive(NemoChonkRole::IdxProj) &&
              !nemochonk_role_is_dense_quant_sensitive(NemoChonkRole::FfnUp),
              "role_is_dense_quant_sensitive: router/decay/beta/indexer protected");
        check(nemochonk_name_is_dense_quant_sensitive("blk.1.ffn_gate_inp.weight") &&
              nemochonk_name_is_dense_quant_sensitive("model.layers.1.mlp.gate.weight") &&
              nemochonk_name_is_dense_quant_sensitive("blk.0.ssm_alpha.weight") &&
              nemochonk_name_is_dense_quant_sensitive("blk.0.w_decay.weight") &&
              nemochonk_name_is_dense_quant_sensitive("blk.0.ssm_beta.weight") &&
              nemochonk_name_is_dense_quant_sensitive("blk.0.indexer.attn_k.weight") &&
              nemochonk_name_is_dense_quant_sensitive("blk.0.indexer.proj.weight") &&
              !nemochonk_name_is_dense_quant_sensitive("blk.0.ffn_up.weight"),
              "name_is_dense_quant_sensitive: tensor-name exclusion guard");
        check(!nemochonk_should_quantize_dense_mat(GGML_BF16, 128, 256, NemoChonkDenseQuant::NvFp4, true) &&
              !nemochonk_should_quantize_dense_mat(GGML_BF16, 32, 256, NemoChonkDenseQuant::Q8_0, false) &&
              !nemochonk_should_quantize_dense_mat(GGML_BF16, 80, 96, NemoChonkDenseQuant::NvFp4, false) &&
              nemochonk_should_quantize_dense_mat(GGML_BF16, 80, 128, NemoChonkDenseQuant::NvFp4, false) &&
              nemochonk_should_quantize_dense_mat(GGML_F16, 64, 96, NemoChonkDenseQuant::Fp8, false),
              "should_quantize_dense_mat: alignment and sensitive-role guards");
        check(nemochonk_dense_quant_bytes(64, 128, NemoChonkDenseQuant::Q8_0) == 64u * 4u * 34u &&
              nemochonk_dense_quant_bytes(64, 128, NemoChonkDenseQuant::Fp8) == 64u * 132u &&
              nemochonk_dense_quant_bytes(64, 128, NemoChonkDenseQuant::NvFp4) == 64u * (64u + 8u + 4u),
              "dense_quant_bytes: exact byte formulas");

        NemoChonkConfig dcfg;
        dcfg.n_layer = 2; dcfg.hidden = 256; dcfg.vocab = 512;
        dcfg.n_head = 4; dcfg.n_kv_head = 1; dcfg.head_dim = 64;
        dcfg.idx_n_head = 2; dcfg.idx_head_dim = 64; dcfg.idx_top_k = 128;
        dcfg.gdp_n_head = 4; dcfg.gdp_dk = 64; dcfg.gdp_dv = 64; dcfg.gdp_inner = 256; dcfg.gdp_conv_k = 4; dcfg.gdp_r = 2;
        dcfg.hc_mult = 2; dcfg.n_expert = 4; dcfg.n_expert_used = 2; dcfg.n_expert_shared = 1;
        dcfg.moe_latent_dim = 128; dcfg.ff_dense_default = 512; dcfg.ff_exp_default = 256;
        dcfg.layers.resize(2);
        dcfg.layers[0].is_gdp = true; dcfg.layers[0].has_dense_ffn = true; dcfg.layers[0].ff_dense = 512;
        dcfg.layers[1].is_gdp = false; dcfg.layers[1].n_kv_heads = 1; dcfg.layers[1].has_moe = true; dcfg.layers[1].ff_exp = 256;
        GgufFile gd;
        auto put_t = [&](const std::string & nm, uint32_t ty, uint64_t ne0, uint64_t ne1 = 0) {
            GgufTensor t;
            t.type = ty;
            t.ne = ne1 ? std::vector<uint64_t>{ne0, ne1} : std::vector<uint64_t>{ne0};
            t.bytes = (ty == GGML_BF16 ? 2u : 4u) * ne0 * (ne1 ? ne1 : 1u);
            gd.tensors[nm] = std::move(t);
        };
        put_t("output.weight", GGML_BF16, 256, 512);
        put_t("blk.0.attn_q.weight", GGML_BF16, 256, 256);
        put_t("blk.0.ffn_up.weight", GGML_BF16, 256, 512);
        put_t("blk.0.ffn_down.weight", GGML_BF16, 512, 256);
        put_t("blk.0.ssm_alpha.weight", GGML_BF16, 256, 64);
        put_t("blk.1.attn_q.weight", GGML_BF16, 256, 256);
        put_t("blk.1.ffn_gate_inp.weight", GGML_BF16, 256, 64);
        put_t("blk.1.ffn_latent_down.weight", GGML_BF16, 256, 128);
        const auto p_off = nemochonk_plan_vram(gd, dcfg, 4096, false, false, 0, NemoChonkDenseQuant::Off);
        const auto p_q8 = nemochonk_plan_vram(gd, dcfg, 4096, false, false, 0, NemoChonkDenseQuant::Q8_0);
        const auto p_fp8 = nemochonk_plan_vram(gd, dcfg, 4096, false, false, 0, NemoChonkDenseQuant::Fp8);
        const auto p_fp4 = nemochonk_plan_vram(gd, dcfg, 4096, false, false, 0, NemoChonkDenseQuant::NvFp4);
        check(p_fp4.non_expert_bytes < p_fp8.non_expert_bytes &&
              p_fp8.non_expert_bytes < p_q8.non_expert_bytes &&
              p_q8.non_expert_bytes < p_off.non_expert_bytes &&
              p_fp4.head_bytes < p_fp8.head_bytes &&
              p_fp8.head_bytes < p_q8.head_bytes &&
              p_q8.head_bytes < p_off.head_bytes,
              "plan_vram: dense quant reduces non_expert_bytes & head_bytes (NvFp4 < Fp8 < Q8_0 < Off)");

        // Stored GGML_NVFP4G dense weights planned with Off must match BF16 planned with NvFp4
        // (same runtime weight bytes and zero permanent dequant_half reservation).
        GgufFile gd_stored = gd;
        for (const char * nm : {"output.weight", "blk.0.attn_q.weight", "blk.0.ffn_up.weight",
                                "blk.0.ffn_down.weight", "blk.1.attn_q.weight", "blk.1.ffn_latent_down.weight"}) {
            auto & t = gd_stored.tensors.at(nm);
            const uint64_t cols = t.ne[0];
            const uint64_t rows = t.ne[1];
            t.type = GGML_NVFP4G;
            t.bytes = rows * (cols / 128u) * 76u;
        }
        const auto p_stored = nemochonk_plan_vram(gd_stored, dcfg, 4096, false, false, 0, NemoChonkDenseQuant::Off);
        check(p_stored.non_expert_bytes == p_fp4.non_expert_bytes &&
              p_stored.head_bytes == p_fp4.head_bytes &&
              p_stored.scratch_per_rank_bytes == p_fp4.scratch_per_rank_bytes,
              "plan_vram: stored GGML_NVFP4G dense matches NvFp4 bytes and scratch");
        // BF16 planned with Off keeps no dequant buffer, so what is left differs by the smaller weights only.
        constexpr uint64_t kCap = uint64_t(8) << 30;
        const auto b_off = nemochonk_plan_budget(gd, dcfg, 4096, kCap, -1, false);
        const auto b_stored = nemochonk_plan_budget(gd_stored, dcfg, 4096, kCap, -1, false);
        check(b_off.fixed_device_bytes - b_stored.fixed_device_bytes ==
                  (p_off.non_expert_bytes + p_off.head_bytes) - (p_stored.non_expert_bytes + p_stored.head_bytes),
              "plan_budget: stored GGML_NVFP4G keeps no dequant buffer");
    }

    // 16. Background full-bank preload rules & tests (extracted to tests/nemochonk_plan_preload_tests.hpp).
    {
        nemochonk_plan_tests::run_preload_plan_tests(check);

        // Water-fill cap_unbuilt_slots: keeps planned-full unbuilt layers full under lazy KV growth (#362)
        {
            const std::vector<size_t> sb4(4, 1000u);
            const std::vector<double> sp4(4, 0.0);
            // Enough room for all 4 full layers -> untouched
            check(nemochonk_cap_unbuilt_slots(192000u, {48, 48, 48, 48}, sb4, sp4, 4, 48) ==
                      std::vector<int>({48, 48, 48, 48}),
                  "cap_unbuilt_slots: full fit keeps all layers full");
            // Small KV growth (10 slots short): takes only from layer 0, keeping layers 1..3 full
            check(nemochonk_cap_unbuilt_slots(182000u, {48, 48, 48, 48}, sb4, sp4, 4, 48) ==
                      std::vector<int>({38, 48, 48, 48}),
                  "cap_unbuilt_slots: small deficit shrinks only layer 0, preserving 3 full layers");
            // Larger KV growth (50 slots short): drops layer 0 to floor=4 (44) and layer 1 by 6, keeping 2..3 full
            check(nemochonk_cap_unbuilt_slots(142000u, {48, 48, 48, 48}, sb4, sp4, 4, 48) ==
                      std::vector<int>({4, 42, 48, 48}),
                  "cap_unbuilt_slots: multi-layer deficit concentrates on fewest layers");
            // Mixed partial + full: takes from partial layer 0 first before touching full layers 1..3
            check(nemochonk_cap_unbuilt_slots(154000u, {30, 48, 48, 48}, sb4, sp4, 4, 48) ==
                      std::vector<int>({10, 48, 48, 48}),
                  "cap_unbuilt_slots: shrinks partial unbuilt layer before full layers");
            // Built layer 0 (sb=0) ignored; deficit taken from unbuilt layer 1, keeping unbuilt 2..3 full
            check(nemochonk_cap_unbuilt_slots(134000u, {0, 48, 48, 48}, {0u, 1000u, 1000u, 1000u}, sp4, 4, 48) ==
                      std::vector<int>({0, 38, 48, 48}),
                  "cap_unbuilt_slots: ignores already-built layers");
            // No planned-full unbuilt layers: falls back to proportional expert_layer_slots()
            const auto prop = nemochonk_cap_unbuilt_slots(80000u, {30, 30, 30, 30}, sb4, sp4, 4, 48);
            check(prop == std::vector<int>({20, 20, 20, 20}),
                  "cap_unbuilt_slots: partial-only unbuilt layers keep proportional distribution");
            // Extreme pressure below min_slots floor clamps cleanly at min_slots=4 (both full and partial-only)
            check(nemochonk_cap_unbuilt_slots(0u, {48, 48, 48, 48}, sb4, sp4, 4, 48) ==
                      std::vector<int>({4, 4, 4, 4}),
                  "cap_unbuilt_slots: clamps full layers at min_slots floor under extreme pressure");
            check(nemochonk_cap_unbuilt_slots(0u, {30, 30, 30, 30}, sb4, sp4, 4, 48) ==
                      std::vector<int>({4, 4, 4, 4}),
                  "cap_unbuilt_slots: clamps partial-only layers at min_slots floor under extreme pressure");
        }
    }

    // Slots of their own size (#381): experts of 1.0 to 2.5 bpw. The plan counts what SizedSlots gives the bank.
    {
        constexpr int E = 48, K = 4, D = 512, F = 1024;
        const auto tensor = [](int rows, int cols, std::vector<uint8_t> layouts) {
            GgufTensor t;
            t.ne = {uint64_t(cols), uint64_t(rows), uint64_t(layouts.size())};
            for (uint8_t kh : layouts) t.bytes += x3_padded_slot_bytes(rows, cols, uint32_t(kh) * 8);
            t.uniform_slices = false;
            t.slot_bytes = x3_padded_slot_bytes(rows, cols, uint32_t(*std::max_element(layouts.begin(), layouts.end())) * 8);
            t.slice_layouts = std::make_shared<std::vector<uint8_t>>(std::move(layouts));
            return t;
        };
        std::vector<uint8_t> ku(E), kd(E);
        for (int e = 0; e < E; ++e) { ku[size_t(e)] = uint8_t(2 + e % 4); kd[size_t(e)] = uint8_t(2 + (e * 3 + e / 4) % 4); }
        const GgufTensor up = tensor(F, D, ku), down = tensor(D, F, kd);
        NemoChonkConfig cfg;
        cfg.n_expert = E;
        cfg.n_expert_used = K;
        const auto b = nemochonk_layer_bank(up, down, cfg);
        check(b.sized && b.slot == up.slot_bytes + down.slot_bytes, "own-size slots: the widest slot stays the RAM tier's block");
        check(b.at(E) == up.bytes + down.bytes && b.at(E) * 10 < b.slot * E * 8, "own-size slots: a full bank takes what the experts take");
        check(b.at(K) == b.slot * K, "own-size slots: a bank of top-k slots holds any top-k experts");
        bool grows = true;
        for (int n = 1; n < E; ++n) grows &= b.at(n) <= b.slot * size_t(n);
        check(grows, "own-size slots: never more than uniform slots");
        const auto budget = [&](size_t bytes) {
            return expert_layer_slots(bytes, std::vector<LayerBankBytes>{b, b}, {0, 0}, K, E);
        };
        const auto half = budget(b.slot * E);  // half of what both layers took with uniform slots
        check(half.bytes == b.at(half.slots[0]) + b.at(half.slots[1]) && half.bytes <= b.slot * E, "own-size slots: the plan's bytes are the banks' bytes");
        check(half.slots[0] > E / 2 + 4 && half.slots[1] > E / 2 + 4, "own-size slots: the same budget holds more experts");
        check(budget(2 * b.at(E)).slots == std::vector<int>({E, E}), "own-size slots: the experts' own bytes are enough for full banks");
        const auto capped = nemochonk_cap_unbuilt_slots(b.at(E) + b.at(20), {E, E}, std::vector<LayerBankBytes>{b, b}, {0, 0}, K, E);
        check(capped[1] == E && capped[0] >= K && capped[0] < E && b.at(capped[0]) <= b.at(20), "own-size slots: KV growth takes from one layer");

        // one width in the whole projection, or no layouts: slot x stride, as for every other format
        const GgufTensor even = tensor(D, F, std::vector<uint8_t>(E, 3));
        const auto one = nemochonk_layer_bank(up, even, cfg);
        check(one.sized && one.at(E) == up.bytes + even.bytes, "own-size slots: only one projection mixes widths");
        GgufTensor plain;
        plain.ne = {F, D, E};
        plain.bytes = uint64_t(E) * 4096;
        const auto uni = nemochonk_layer_bank(plain, plain, cfg);
        check(!uni.sized && uni.at(7) == 7 * 8192, "own-size slots: a format with one size keeps uniform slots");
        check(nemochonk_vram_in_host_bytes(b.at(E), b.at(E), b.slot * E) == b.slot * E && nemochonk_vram_in_host_bytes(5, 7, 7) == 5,
              "own-size slots: VRAM bytes in the RAM tier's unit");
    }

    // Flash 422B EXL3 1.75bpw on 96 GB (#382): 36 layers of one slot size with 183 of 512 experts missing in VRAM, and the
    // MTP layer, a size of its own, all in VRAM. By missing experts its class gets no block, which must not turn the tier off.
    {
        const std::vector<size_t> sizes = {6916104, 12058624};
        std::vector<size_t> layers(36, sizes[0]);
        layers.push_back(sizes[1]);
        auto min_chunks = [&](const std::vector<size_t> & weights) {
            const auto packed = host_tier_pack_class_blocks(size_t(512) << 20, sizes, weights);
            std::vector<int> per_layer(36, packed[0]);
            per_layer.push_back(packed[1]);
            return host_tier_min_chunks(370, size_t(packed[0] + packed[1]), layers, per_layer, 32);
        };
        const int even = min_chunks({36, 1}), by_missing = min_chunks({36 * 183, 1});
        check(by_missing == std::numeric_limits<int>::max(), "host tier: a size class with nothing missing rounds to zero blocks");
        const int need = nemochonk_tier_min_chunks(even, by_missing);
        check(need > 0 && need <= 85, "host tier: a layer all in VRAM does not turn the tier off (42 GiB of experts missing)");
        check(nemochonk_tier_min_chunks(even, 5) == 5, "host tier: the split by missing experts stands when every class gets blocks");
    }

    // Parked conversations: Flash 422B takes 15 KiB per token, so 60K tokens need about 0.9 GiB.
    {
        constexpr uint64_t G = uint64_t(1) << 30, M = uint64_t(1) << 20;
        check(nemochonk_agree_park_pos({272, 260}, true) == 260 && nemochonk_agree_park_pos({272, 0}, true) == 0, "park: ranks save what fits on all");
        check(nemochonk_agree_park_pos({272, 260}, false) == 0 && nemochonk_agree_park_pos({272, 272}, false) == 272 && nemochonk_agree_park_pos({}, false) == 0,
              "park: ranks resume only at a position all of them hold");
        check(nemochonk_park_budget(0, 60 * G, 128 * G, 7 * G) >= 4 * G, "park: several 60K-token chats fit on a 128 GB machine");
        check(nemochonk_park_budget(0, 100 * G, 512 * G, 0) == 16 * G, "park: at most 16 GiB");
        check(nemochonk_park_budget(0, 3 * G, 16 * G, 6 * G) == 512 * M, "park: 512 MiB stay allowed beside a tight tier");
        check(nemochonk_park_budget(300 * M, 1 * G, 16 * G, 0) <= 300 * M, "park: nothing new below 2 GiB of free RAM");
    }

    // FITQ 2.0 scratch planner: matches fused32 zero-accum dense sizing and split-K expert extra bound.
    {
        GgufFile g;
        NemoChonkConfig cfg;
        cfg.hidden = 1024;
        cfg.moe_latent_dim = 1024;
        cfg.ff_exp_default = 1024;
        cfg.n_expert = 128;
        cfg.n_expert_used = 1;
        cfg.n_layer = 1;
        cfg.layers.resize(1);
        cfg.layers[0].has_moe = true;
        cfg.layers[0].ff_exp = 1024;
        g.tensors["blk.0.attn_q.weight"].type = GGML_FITQ2_FQ5;
        g.tensors["blk.0.attn_q.weight"].ne = {1024, 1024};
        g.tensors["blk.0.ffn_up_exps.weight"].type = GGML_FITQ2_EXPS;
        g.tensors["blk.0.ffn_up_exps.weight"].ne = {1024, 1024, 128};
        // Expert-extra-dominated case (C=256, K=1, H=L=F=1024): runtime split-K reserves 131,072 B extra + 278,528 B act = 409,600 B,
        // plus 278,528 B shared act = 688,128 B total.
        const uint64_t got = nemochonk_fitq2_scratch_bytes(g, cfg, 256);
        check(got == 688128u, "nemochonk_fitq2_scratch_bytes: matches split-K expert extra bound (688,128 B)");
        // Dense-dominated 422B shape (15360x5632, C=512): fused32 needs zero accum at n=512 (act_b(5632, 512) + 16 < 4 MiB).
        GgufFile g2;
        g2.tensors["blk.0.attn_k.weight"].type = GGML_FITQ2_FQ5;
        g2.tensors["blk.0.attn_k.weight"].ne = {5632, 15360};
        NemoChonkConfig cfg2;
        cfg2.hidden = 5632;
        cfg2.n_layer = 1;
        cfg2.layers.resize(1);
        const uint64_t dense_only = nemochonk_fitq2_scratch_bytes(g2, cfg2, 512);
        // ws_512 = act_b(5632, 512) + 16 = 3,063,824; ws_8 = act_b(5632, 8) + 8*15360*2*4 + 16 = 1,030,928; shared = 3,063,808.
        check(dense_only == 3063824u + 3063808u, "nemochonk_fitq2_scratch_bytes: fused32 zero-accum dense sizing");
        // At small C=8 on 15360x5632, ws_8 (splits8 == 2) dominates: act_b(5632, 8)=47,872 + 8*15360*2*4=983,040 + 16 = 1,030,928.
        const uint64_t dense_c8 = nemochonk_fitq2_scratch_bytes(g2, cfg2, 8);
        check(dense_c8 == 1030928u + 47872u, "nemochonk_fitq2_scratch_bytes: 15360x5632 C=8 accounts for splits8=2");
        // Routed down 1536x7168 (cols >= 4096 && rows <= 2048): flat_extra accounts for splits=4 (4 * 16 * K * L * 4).
        GgufFile g3;
        g3.tensors["blk.0.ffn_down_exps.weight"].type = GGML_FITQ2_EXPS;
        g3.tensors["blk.0.ffn_down_exps.weight"].ne = {7168, 1536, 512};
        NemoChonkConfig cfg3;
        cfg3.hidden = 5632;
        cfg3.moe_latent_dim = 1536;
        cfg3.ff_exp_default = 7168;
        cfg3.n_expert = 512;
        cfg3.n_expert_used = 22;
        cfg3.n_layer = 1;
        cfg3.layers.resize(1);
        cfg3.layers[0].has_moe = true;
        cfg3.layers[0].ff_exp = 7168;
        const uint64_t exp_c16 = nemochonk_fitq2_scratch_bytes(g3, cfg3, 16);
        check(exp_c16 == 12799488u, "nemochonk_fitq2_scratch_bytes: exact 422B expert scratch at C=16");
        // Verify direct down-dominated flat_extra rule (rows=1536, cols=7168, a=16*22=352, splits=4).
        check(fitq::v2_expert_flat_extra_bytes(1536, 7168, 352, 1) == 4u * 352u * 1536u * 4u,
              "nemochonk_plan: shared fitq::v2_expert_flat_extra_bytes covers down splits=4");
    }

    // Linux /proc/buddyinfo THP parser, defrag mode parser, THP policy, and HostTier attach reserve helpers.
    {
        // Defrag sysfs mode parser: distinguishes Async, Madvise, and Always (fail-closed on unknown/empty).
        check(nemochonk_parse_thp_defrag("[always] defer defer+madvise madvise never\n") == NemoChonkThpDefrag::Always,
              "thp_defrag: [always] is Always");
        check(nemochonk_parse_thp_defrag("always defer defer+madvise [madvise] never\n") == NemoChonkThpDefrag::Madvise,
              "thp_defrag: [madvise] is Madvise");
        check(nemochonk_parse_thp_defrag("always defer [defer+madvise] madvise never\n") == NemoChonkThpDefrag::Madvise,
              "thp_defrag: [defer+madvise] is Madvise");
        check(nemochonk_parse_thp_defrag("always [defer] defer+madvise madvise never\n") == NemoChonkThpDefrag::Async,
              "thp_defrag: [defer] is Async");
        check(nemochonk_parse_thp_defrag("always defer defer+madvise madvise [never]\n") == NemoChonkThpDefrag::Async,
              "thp_defrag: [never] is Async");
        check(nemochonk_parse_thp_defrag("") == NemoChonkThpDefrag::Always, "thp_defrag: empty fails closed to Always");
        check(nemochonk_parse_thp_defrag("unrecognized") == NemoChonkThpDefrag::Always,
              "thp_defrag: malformed fails closed to Always");
        check(nemochonk_parse_thp_sync_defrag("[always] defer defer+madvise madvise never\n") &&
              nemochonk_parse_thp_sync_defrag("always defer defer+madvise [madvise] never\n") &&
              nemochonk_parse_thp_sync_defrag("always defer [defer+madvise] madvise never\n") &&
              !nemochonk_parse_thp_sync_defrag("always [defer] defer+madvise madvise never\n") &&
              !nemochonk_parse_thp_sync_defrag("always defer defer+madvise madvise [never]\n"),
              "thp_sync_defrag: matches non-Async modes");

        const char * sample =
            "Node 0, zone      DMA      1 1 1 1 1 1 1 1 0 1 2 \r\n"
            "Node 0, zone    DMA32   4159 3799 3112 2063 998 693 547 303 273 10 5 \r\n"
            "Node 0, zone   Normal   100 50 40 30 20 10 5 4 3 100 50 \n"
            "Node 0, zone  Movable   0 0 0 0 0 0 0 0 0 500 500 \n"
            "Node 1, zone   Normal   0 0 0 0 0 0 0 0 0 20 0\n"
            "Node 1, zone  HighMem   0 0 0 0 0 0 0 0 0 0 5";
        const auto b4k = nemochonk_parse_buddyinfo_thp_bytes(sample, 4096u);
        // DMA & Movable excluded; DMA32: 40MiB; N0 Normal: 400MiB; N1 Normal: 40MiB; N1 HighMem: 20MiB -> 500 MiB.
        check(b4k.has_value() && *b4k == (uint64_t(500) << 20),
              "buddyinfo 4KiB: excludes DMA/Movable, sums multi-node DMA32/Normal/HighMem with CRLF/no-EOF-NL");
        // Valid zero-free buddyinfo returns optional(0), distinct from nullopt.
        const auto bzero = nemochonk_parse_buddyinfo_thp_bytes("Node 0, zone Normal 1 2 3 4 5 6 7 8 9 0 0\n", 4096u);
        check(bzero.has_value() && *bzero == 0u, "buddyinfo: valid zero-free Normal returns optional(0)");
        // 64 KiB page kernel with matching 512 MiB PMD THP size (min_order = 13).
        const char * s64 = "Node 0, zone Normal 1 1 1 1 1 1 1 1 1 1 1 1 1 2 1\n";
        const auto b64 = nemochonk_parse_buddyinfo_thp_bytes(s64, 65536u, uint64_t(512) << 20);
        check(b64.has_value() && *b64 == (uint64_t(2048) << 20),
              "buddyinfo 64KiB/512MiB: min_order=13 sums 2*512MiB + 1*1024MiB = 2048MiB");
        // Malformed, substring, truncated, DMA/Movable-only, glued garbage, and invalid page sizes -> nullopt.
        check(!nemochonk_parse_buddyinfo_thp_bytes("", 4096u).has_value(), "buddyinfo: empty -> nullopt");
        check(!nemochonk_parse_buddyinfo_thp_bytes("timezone UTC\n", 4096u).has_value(),
              "buddyinfo: substring 'zone' rejected");
        check(!nemochonk_parse_buddyinfo_thp_bytes("Node 0, zone Normal\n", 4096u).has_value(),
              "buddyinfo: truncated after zone -> nullopt");
        check(!nemochonk_parse_buddyinfo_thp_bytes("Node 0, zone Normal 100 50 40\n", 4096u).has_value(),
              "buddyinfo: truncated before min_order -> nullopt");
        check(!nemochonk_parse_buddyinfo_thp_bytes("Node 0, zone Normal 0 0 0 0 0 0 0 0 0 100x 50\n", 4096u).has_value(),
              "buddyinfo: glued non-digit token rejected");
        check(!nemochonk_parse_buddyinfo_thp_bytes("Node 0, zone DMA 1 1 1 1 1 1 1 1 0 1 2\n", 4096u).has_value(),
              "buddyinfo: DMA-only -> nullopt");
        check(!nemochonk_parse_buddyinfo_thp_bytes("Node 0, zone Movable 1 1 1 1 1 1 1 1 0 10 20\n", 4096u).has_value(),
              "buddyinfo: Movable-only -> nullopt");
        check(!nemochonk_parse_buddyinfo_thp_bytes(sample, 0u).has_value(), "buddyinfo: page_bytes=0 rejected");
        check(!nemochonk_parse_buddyinfo_thp_bytes(sample, 3000u).has_value(), "buddyinfo: non-pow2 page_bytes rejected");
        check(!nemochonk_parse_buddyinfo_thp_bytes(sample, uint64_t(4) << 20).has_value(),
              "buddyinfo: page_bytes > thp_bytes rejected");
        // Saturation on huge count.
        const auto bsat = nemochonk_parse_buddyinfo_thp_bytes(
            "Node 0, zone Normal 0 0 0 0 0 0 0 0 0 999999999999999999999999 1\n", 4096u);
        check(bsat.has_value() && *bsat == std::numeric_limits<uint64_t>::max(),
              "buddyinfo: huge count saturates cleanly");

        constexpr uint64_t kChunk = uint64_t(512) << 20;
        constexpr uint64_t kRes = uint64_t(11) << 30;
        constexpr uint64_t kTot = uint64_t(126) << 30;
        constexpr uint64_t kBuddyReq = kChunk + (uint64_t(2) << 30);
        constexpr uint64_t kAvailReq = kRes + kChunk + (uint64_t(4) << 30);
        // sync_defrag=false positive case & exact boundaries.
        check(nemochonk_should_use_thp(kChunk, kRes, kAvailReq, kTot, false, std::nullopt),
              "should_use_thp: sync_defrag=false passes at exact reserve+chunk+4GiB");
        check(!nemochonk_should_use_thp(kChunk, kRes, kAvailReq - 1u, kTot, false, std::nullopt),
              "should_use_thp: fails 1 byte below reserve+chunk+4GiB");
        // sync_defrag=true: avail >= total/2 still allows THP even when buddyinfo free_thp_bytes == 0
        // (e.g., freshly copied/downloaded model sitting in clean reclaimable page cache).
        check(nemochonk_should_use_thp(kChunk, kRes, uint64_t(115) << 30, kTot, true, uint64_t(0)),
              "should_use_thp: clean-cache host (115/126 GiB avail, free_thp=0) keeps THP");
        check(nemochonk_should_use_thp(kChunk, kRes, kTot / 2u, kTot, true, uint64_t(0)),
              "should_use_thp: exact 50% RAM with free_thp=0 keeps THP");
        // sync_defrag=true below 50% RAM: buddyinfo widens the rule at exact chunk+2GiB.
        check(nemochonk_should_use_thp(kChunk, kRes, uint64_t(45) << 30, kTot, true, kBuddyReq),
              "should_use_thp: buddyinfo passes at exact chunk+2GiB below 50% RAM");
        check(!nemochonk_should_use_thp(kChunk, kRes, uint64_t(45) << 30, kTot, true, kBuddyReq - 1u),
              "should_use_thp: buddyinfo fails 1 byte below chunk+2GiB below 50% RAM");
        // sync_defrag=true without buddyinfo (50% RAM rule).
        check(!nemochonk_should_use_thp(kChunk, kRes, kTot / 2u - 1u, kTot, true, std::nullopt),
              "should_use_thp: without buddyinfo rejects 1 byte below 50% RAM");
        check(nemochonk_should_use_thp(kChunk, kRes, kTot / 2u, kTot, true, std::nullopt),
              "should_use_thp: without buddyinfo passes at exact 50% RAM");
        // Host size, chunk size, non-2MiB PMD THP size, and overflow boundaries.
        check(!nemochonk_should_use_thp(kChunk, kRes, uint64_t(28) << 30, uint64_t(32) << 30, false),
              "should_use_thp: disabled on <= 32 GiB hosts");
        check(nemochonk_should_use_thp(uint64_t(2) << 20, kRes, uint64_t(28) << 30, (uint64_t(32) << 30) + 1u, false),
              "should_use_thp: enabled above 32 GiB at exact 2 MiB chunk");
        check(!nemochonk_should_use_thp((uint64_t(2) << 20) - 1u, kRes, uint64_t(64) << 30, kTot, false),
              "should_use_thp: rejects chunk < 2 MiB");
        check(!nemochonk_should_use_thp(kChunk, kRes, uint64_t(64) << 30, kTot, false, std::nullopt, uint64_t(512) << 20),
              "should_use_thp: rejects non-2MiB kernel hpage_pmd_size");
        check(!nemochonk_should_use_thp(kChunk, std::numeric_limits<uint64_t>::max(), kTot, kTot, false),
              "should_use_thp: overflow-safe on UINT64_MAX reserve");

        // Attach reserve: exact boundaries, multi-downstream, per-rank prompt headroom on 64 GiB 3-4 GPU hosts, saturation.
        constexpr size_t kChunkSz = size_t(512) << 20;
        constexpr size_t kResSz = size_t(11) << 30;
        constexpr size_t kRes64 = size_t(5900) << 20;  // ~5.76 GiB (9% of 64 GiB)
        check(nemochonk_host_tier_attach_reserve(kResSz, kChunkSz, false, 0, 2, 1) == kResSz,
              "attach_reserve: 1-GPU uses exact reserve_bytes");
        check(nemochonk_host_tier_attach_reserve(kResSz, kChunkSz, false, 0, 2, 2) == kResSz,
              "attach_reserve: 2-GPU 128 GiB final rank keeps exact reserve_bytes (11 GiB > 5 GiB floor)");
        check(nemochonk_host_tier_attach_reserve(kResSz, kChunkSz, false, 1, 2, 2) == kResSz + 3u * kChunkSz,
              "attach_reserve: 1 downstream rank reserves (min_viable + 1) * chunk");
        check(nemochonk_host_tier_attach_reserve(kResSz, kChunkSz, false, 3, 2, 4) == kResSz + 9u * kChunkSz,
              "attach_reserve: 3 downstream ranks (4-GPU 128 GiB Rank 0) reserves 3 * (min_viable + 1) * chunk");
        check(nemochonk_host_tier_attach_reserve(kRes64, kChunkSz, false, 0, 2, 3) == (size_t(7680) << 20),
              "attach_reserve: 3-GPU 64 GiB final rank preserves 2.5 GiB/rank (7.5 GiB) prompt headroom");
        check(nemochonk_host_tier_attach_reserve(kRes64, kChunkSz, false, 0, 2, 4) == (size_t(10) << 30),
              "attach_reserve: 4-GPU 64 GiB final rank preserves 2.5 GiB/rank (10 GiB) prompt headroom");
        check(nemochonk_host_tier_attach_reserve(kRes64, kChunkSz, true, 0, 2, 4) == (size_t(10) << 30) + kChunkSz,
              "attach_reserve: 4-GPU 64 GiB post-first-fit keeps 1-chunk hysteresis above 10 GiB floor");
        check(nemochonk_host_tier_attach_reserve(kResSz, kChunkSz, false, 2, 0, 3) == kResSz + 2u * kChunkSz,
              "attach_reserve: min_viable=0 still reserves 1 chunk per downstream rank");
        check(nemochonk_host_tier_attach_reserve(kResSz, 0u, false, 2, 2, 4) == kResSz,
              "attach_reserve: chunk_bytes=0 returns reserve_bytes");
        check(nemochonk_host_tier_attach_reserve(kResSz, kChunkSz, true, 3, 2, 4) == kResSz + kChunkSz,
              "attach_reserve: post-first-fit keeps 1-chunk hysteresis regardless of rem_downstream");
        check(nemochonk_host_tier_attach_reserve(std::numeric_limits<size_t>::max() - 10u, kChunkSz, true, 0, 2, 1) ==
                  std::numeric_limits<size_t>::max(),
              "attach_reserve: saturates cleanly on overflow");
        check(nemochonk_host_tier_attach_reserve(kRes64, kChunkSz, false, 0, 2, std::numeric_limits<size_t>::max()) ==
                  std::numeric_limits<size_t>::max(),
              "attach_reserve: saturates cleanly on huge local_ranks");
    }

    {
        // Small-C (C=8) fused dense mixer (GDP qkvg=7680x5632 -> splits8=4, ws_8=983,040+47,872+16=1,030,928 > unfused 2048x5632).
        GgufFile g4;
        g4.tensors["blk.0.attn_q.weight"].type = GGML_FITQ2_FQ5;
        g4.tensors["blk.0.attn_q.weight"].ne = {5632, 2048};
        NemoChonkConfig cfg4;
        cfg4.hidden = 5632;
        cfg4.n_layer = 1;
        cfg4.layers.resize(1);
        cfg4.layers[0].is_gdp = true;
        cfg4.gdp_n_head = 16;
        cfg4.gdp_dk = 128;
        cfg4.gdp_dv = 64;
        cfg4.gdp_r = 1;
        cfg4.gdp_inner = 1024;
        // gdp_qkvg_r = 2048 + 2048 + 1024 + 1024 = 6144 <= 8192 -> splits8=4 -> accum = 8*6144*4*4 = 786,432 > unfused 8*2048*8*4 = 524,288.
        const uint64_t fused_c8 = nemochonk_fitq2_scratch_bytes(g4, cfg4, 8);
        const uint64_t act8_5632 = 8u * 5632u + 8u * 44u * 4u + 8u * 44u * 4u;  // 47,872 (16B aligned)
        check(fused_c8 == (act8_5632 + 8u * 6144u * 4u * 4u + 16u) + act8_5632,
              "nemochonk_fitq2_scratch_bytes: covers fused gdp_qkvg split-K workspace at C=8");
        // A joined matrix above 8192 rows still runs split 2 (v2_split_k): the plan has to follow the kernels' rule. Both parts
        // of qkvg need less here: q + k = 4096 rows in 4 splits, v + g = 8448 rows in 2.
        cfg4.gdp_inner = 4224;  // 2048 + 2048 + 4224 + 4224 = 12544 rows
        check(nemochonk_fitq2_scratch_bytes(g4, cfg4, 8) == (act8_5632 + 8u * 12544u * 2u * 4u + 16u) + act8_5632,
              "nemochonk_fitq2_scratch_bytes: joined gdp_qkvg above 8192 rows reserves two splits");
    }

    nemochonk_test::run_nemochonk_rate_group_tests(std::filesystem::temp_directory_path());
    // Per-layer MXFP4 multi-part plan & row-slice partitioning (nemochonk_host_tier_part_plan / nemochonk_mxfp4_row_slice).
    {
        const auto p_single = nemochonk_host_tier_part_plan(false, false);
        const auto p_def = nemochonk_host_tier_part_plan(false, true);
        const auto p_mixed = nemochonk_host_tier_part_plan(true, false);
        const auto p_full14 = nemochonk_host_tier_part_plan(true, true);
        check(p_single.up_parts == 1 && p_single.dn_parts == 1 && p_single.n_parts() == 2 && p_single.max_readers == 8,
              "host_tier_part_plan: single-part fallback 1u+1d, 8 readers");
        check(p_def.up_parts == 1 && p_def.dn_parts == 1 && p_def.max_readers == 8,
              "host_tier_part_plan: !any_mp ignores all_14part");
        check(p_mixed.up_parts == 6 && p_mixed.dn_parts == 6 && p_mixed.n_parts() == 12 && p_mixed.max_readers == 12,
              "host_tier_part_plan: mixed/multi-part 6u+6d, 12 readers");
        check(p_full14.up_parts == 8 && p_full14.dn_parts == 6 && p_full14.n_parts() == 14 && p_full14.max_readers == 12,
              "host_tier_part_plan: all-MXFP4 14-part 8u+6d, 12 readers");

        auto verify_cover = [&](int rows, int slices, int gran, const char * label) {
            int cur = 0, nonempty = 0;
            for (int s = 0; s < slices; ++s) {
                int r0 = -1, r1 = -1;
                if (nemochonk_mxfp4_row_slice(rows, s, slices, gran, r0, r1)) {
                    check(r0 == cur && r1 > r0 && (r0 % gran) == 0 && (r1 % gran) == 0, label);
                    cur = r1;
                    ++nonempty;
                } else {
                    check(r0 == 0 && r1 == 0, label);
                }
            }
            check(cur == rows && nonempty == std::min(slices, rows / gran), label);
        };
        verify_cover(7168, 8, 64, "mxfp4_row_slice: 7168 / 8 (gran=64, 14-part up)");
        verify_cover(7168, 6, 64, "mxfp4_row_slice: 7168 / 6 (gran=64, mixed 6u+6d MTP up)");
        verify_cover(1536, 6, 128, "mxfp4_row_slice: 1536 / 6 (gran=128, MTP down)");
        verify_cover(1536, 4, 128, "mxfp4_row_slice: 1536 / 4 (gran=128, 4-part down)");
        verify_cover(896, 6, 128, "mxfp4_row_slice: uneven 896 / 6 (gran=128)");
        verify_cover(256, 6, 128, "mxfp4_row_slice: sparse 256 / 6 (gran=128, 2 non-empty)");
        verify_cover(128, 6, 128, "mxfp4_row_slice: tiny 128 / 6 (gran=128, 5 empty + 1 full)");
        verify_cover(384, 1, 64, "mxfp4_row_slice: single slice 384 / 1 (gran=64)");
        auto check_reject = [&](int rows, int idx, int cnt, int gran, const char * label) {
            int r0 = 7, r1 = 9;
            check(!nemochonk_mxfp4_row_slice(rows, idx, cnt, gran, r0, r1) && r0 == 0 && r1 == 0, label);
        };
        check_reject(7168, -1, 6, 64, "mxfp4_row_slice: rejects slice_idx < 0");
        check_reject(7168, 6, 6, 64, "mxfp4_row_slice: rejects slice_idx >= slice_cnt");
        check_reject(7168, 0, 0, 64, "mxfp4_row_slice: rejects slice_cnt <= 0");
        check_reject(0, 0, 2, 64, "mxfp4_row_slice: rejects rows <= 0");
        check_reject(7168, 0, 2, 0, "mxfp4_row_slice: rejects gran <= 0");
        check_reject(100, 0, 2, 64, "mxfp4_row_slice: rejects unaligned rows");
    }

    {
        // nemochonk_kv_plane_bytes matches NemoChonkKv::init VMM granule rounding (including upward extrapolation).
        constexpr uint64_t kGran = 2ull << 20;
        check(nemochonk_kv_plane_bytes(58368, 12, 512, 512, kGran) == 12ull * 30ull * kGran,
              "kv_plane_bytes: 58368 K+V rounds each plane to 15 x 2 MiB granules");
        check(nemochonk_kv_plane_bytes(58368, 12, 256, 0, kGran) == 12ull * 8ull * kGran,
              "kv_plane_bytes: 58368 IK rounds to 8 x 2 MiB granules");
        check(nemochonk_kv_plane_bytes(16384, 12, 512, 512, kGran) == 12ull * 16384ull * 1024ull,
              "kv_plane_bytes: <= 16384 stays flat");
        check(nemochonk_kv_plane_bytes(58368, 12, 512, 512, 0u) == 12ull * 58368ull * 1024ull,
              "kv_plane_bytes: vmm_gran=0 stays flat");
        check(nemochonk_kv_plane_bytes(17000, 12, 256, 0, 16ull << 20) == 12ull * 17000ull * 256ull,
              "kv_plane_bytes: tot_g == ini_g stays flat (matches NemoChonkKv::init)");
        check(nemochonk_kv_plane_bytes(58368, 12, 0, 512, kGran) == 12ull * 58368ull * 512ull,
              "kv_plane_bytes: key_row_b=0 stays flat (matches NemoChonkKv::init)");
        check(nemochonk_kv_plane_bytes(58368, 0, 512, 512, kGran) == 0u,
              "kv_plane_bytes: n_attn=0 returns 0");
    }

    {
        // Deterministic super-window Pass-B wave interleaving (#574).
        check(nemochonk_plan_super_pass_b_waves(0, 4, 13) ==
                  std::vector<uint8_t>({0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1}),
              "super_pass_b_waves: n_pre=0 spreads 13 RAM waves evenly before 4 NVMe waves");
        check(nemochonk_plan_super_pass_b_waves(2, 6, 8) ==
                  std::vector<uint8_t>({1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1}),
              "super_pass_b_waves: n_pre=2 drains both pre-waves then spreads RAM across 4 remaining NVMe waves");
        check(nemochonk_plan_super_pass_b_waves(1, 4, 7) ==
                  std::vector<uint8_t>({0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1}),
              "super_pass_b_waves: n_pre=1 leads with 1 RAM wave for waves.begin() overlap");
        check(nemochonk_plan_super_pass_b_waves(1, 3, 0) == std::vector<uint8_t>({1, 1, 1}),
              "super_pass_b_waves: n_scr=0 emits only NVMe waves");
        check(nemochonk_plan_super_pass_b_waves(2, 2, 3) == std::vector<uint8_t>({1, 0, 0, 0, 1}),
              "super_pass_b_waves: n_rem=0, n_pre=2 places RAM waves between pre-wave 0 and 1");
        check(nemochonk_plan_super_pass_b_waves(1, 1, 3) == std::vector<uint8_t>({0, 0, 0, 1}),
              "super_pass_b_waves: n_rem=0, n_pre=1 places RAM waves before pre-wave 0");
        check(nemochonk_plan_super_pass_b_waves(5, 2, 1) == std::vector<uint8_t>({1, 0, 1}),
              "super_pass_b_waves: clamps n_pre > n_nvme cleanly");
    }

    {
        // Deterministic deferred async promotion byte budget + max_promotes clamp (#594).
        constexpr size_t slot = 8u << 20;
        check(nemochonk_deferred_async_promote_bytes(false, false, true, slot, 0) == 1u &&
                  nemochonk_deferred_async_promote_bytes(false, false, true, slot, 1) == 1u &&
                  nemochonk_deferred_async_promote_bytes(true, false, true, 0u, 1) == 1u,
              "deferred_async_promote_bytes: single-GPU or zero slot returns 1");
        check(nemochonk_deferred_async_promote_bytes(true, true, true, slot, 0) == slot &&
                  nemochonk_deferred_async_promote_bytes(true, false, true, slot, 0) == 3u * slot &&
                  nemochonk_deferred_async_promote_bytes(true, false, false, slot, 0) == 2u * slot,
              "deferred_async_promote_bytes: multi-GPU peer caps (1/3/2 slots)");
        check(nemochonk_deferred_async_promote_bytes(true, false, true, slot, 1) == slot &&
                  nemochonk_deferred_async_promote_bytes(true, false, true, slot, 2) == 2u * slot &&
                  nemochonk_deferred_async_promote_bytes(true, false, false, slot, 5) == 2u * slot,
              "deferred_async_promote_bytes: max_promotes > 0 clamps peer byte budget");
    }

    {
        // Per-expert outlier class need_chunks & shared-class fast_cold_warm quotas (no double-counting).
        const std::vector<int> per_cls = {1, 28};
        const std::vector<std::vector<int>> lcc = {{2, 62}, {2, 62}, {2, 62}};
        check(nemochonk_tier_need_chunks(per_cls, lcc, {16, 16, 64}, 64) == 4,
              "nemochonk_tier_need_chunks(per_expert): outlier class needs 4 chunks (not 96) and skips full layer");
        check(nemochonk_tier_need_chunks({0, 28}, lcc, {16, 64, 64}, 64) == std::numeric_limits<int>::max(),
              "nemochonk_tier_need_chunks(per_expert): empty class with missing experts returns INT_MAX");
        const auto q = nemochonk_fair_cold_quotas_shared({120, 120, 100}, {{0, 1, 2}, {1, 2}, {3}}, {40, 60, 60, 50}, 32);
        check(q[0] + q[1] == 160 && q[0] == 96 && q[1] == 64 && q[2] == 50,
              "nemochonk_fair_cold_quotas_shared: shared sub-classes counted once, disjoint class kept independent");
    }

    if (fails) {
        std::fprintf(stderr, "nemochonk_plan: %d FAILED\n", fails);
        return 1;
    }
    std::printf("nemochonk_plan: ok\n");
    return 0;
}
