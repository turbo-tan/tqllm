// Pure CPU tests for DeepSeek-V4.1 prompt planning: super-prefill windows, DSpark prompts and INT8 dense prefill.
#include "bank_loans.hpp"
#include "ds41_plan.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {
int failures = 0;

void check(bool ok, const char *what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

void test_super_prefill_plan() {
    const size_t GiB = size_t(1) << 30;
    const size_t MiB = size_t(1) << 20;
    const tqllm::Ds41SuperPrefillShape s{4096, 4, 12, 2048, 2048, true, true};

    // 1. Short prompts <= win_cap do not trigger super-windowing.
    {
        const auto p = tqllm::ds41_plan_super_prefill(s, 4096, 4096, 8 * GiB, 0, 40 * GiB, false);
        check(p.super_cap == 4096 && !p.use_down_b && p.dev_bytes == 0 && p.host_bytes == 0,
              "super prefill plan: total <= win_cap returns win_cap with zero extra allocation");
    }
    // 2. 32K prompt on 1x 3090 + 64 GB (~8 GiB borrowable VRAM) fits exact whole_down_b single sweep.
    {
        const auto p = tqllm::ds41_plan_super_prefill(s, 32768, 4096, 8 * GiB, 0, 40 * GiB, false);
        check(p.super_cap == 32768 && p.use_down_b &&
              p.dev_bytes == tqllm::ds41_super_prefill_dev_bytes(s, 32768, true) &&
              p.host_bytes == tqllm::ds41_super_prefill_host_bytes(s, 32768),
              "super prefill plan: 32K with 8 GiB VRAM picks single-sweep exact down_b");
    }
    // 3. 128K prompt with 8 GiB extra VRAM uses streaming FP32 scatter-add (!use_down_b) when !exact,
    //    and steps down to 64K exact when exact=true.
    {
        const auto p_fast = tqllm::ds41_plan_super_prefill(s, 131072, 4096, 8 * GiB, 0, 40 * GiB, false);
        const auto p_exact = tqllm::ds41_plan_super_prefill(s, 131072, 4096, 8 * GiB, 0, 40 * GiB, true);
        check(p_fast.super_cap == 131072 && !p_fast.use_down_b &&
              p_fast.dev_bytes == tqllm::ds41_super_prefill_dev_bytes(s, 131072, false),
              "super prefill plan: 128K with 8 GiB VRAM picks single-sweep streaming scatter-add");
        check(p_exact.super_cap == 65536 && p_exact.use_down_b,
              "super prefill plan: exact=true caps 128K at largest whole_down_b window (64K)");
    }
    // 4. Tight host RAM caps super_cap cleanly without failing.
    {
        const auto p_host = tqllm::ds41_plan_super_prefill(s, 131072, 4096, 8 * GiB, 0, 4800 * MiB, false);
        const auto p_tiny = tqllm::ds41_plan_super_prefill(s, 32768, 4096, 8 * GiB, 0, 256 * MiB, false);
        check(p_host.super_cap == 65536 && p_host.host_bytes <= 4800 * MiB,
              "super prefill plan: 4800 MiB extra host caps 128K super_cap at 65536");
        check(p_tiny.super_cap == 4096 && p_tiny.dev_bytes == 0 && p_tiny.host_bytes == 0,
              "super prefill plan: insufficient host RAM falls back cleanly to win_cap");
    }
    // 5. BF16 h_host halves residual staging footprint so tighter host RAM unlocks full 128K single-sweep.
    {
        const auto p_bf16 = tqllm::ds41_plan_super_prefill(s, 131072, 4096, 8 * GiB, 0, 6400 * MiB, false, true);
        const auto p_fp32 = tqllm::ds41_plan_super_prefill(s, 131072, 4096, 8 * GiB, 0, 6400 * MiB, false, false);
        check(p_bf16.super_cap == 131072 && p_fp32.super_cap < 131072 &&
                  tqllm::ds41_super_prefill_host_bytes(s, 65536, true) <
                      tqllm::ds41_super_prefill_host_bytes(s, 65536, false),
              "super prefill plan: h_bf16 shrinks host_bytes and unlocks 128K single-sweep");
    }
    // 6. Unified VRAM-state / fallback host-split sizing & multi-rank agreed re-planning (#284).
    {
        check(tqllm::ds41_super_borrowable_bank_bytes({500 * MiB}, 100 * MiB) == 0,
              "super borrowable bytes: single active bank returns 0");
        const std::vector<size_t> ten_banks(10, 1 * GiB);
        check(tqllm::ds41_super_borrowable_bank_bytes(ten_banks, 1 * GiB) == 8 * GiB,
              "super borrowable bytes: keeps 10% (1 of 10 banks) and subtracts temp bank");
        const size_t huge = std::numeric_limits<size_t>::max() / 2u + 1u;
        check(tqllm::ds41_super_borrowable_bank_bytes({huge, huge, huge}, 0) == std::numeric_limits<size_t>::max(),
              "super borrowable bytes: saturates safely without unsigned wrap");

        const auto p_vram = tqllm::ds41_plan_super_prefill(s, 16384, 4096, 4 * GiB, 10 * GiB, 256 * MiB, false, true);
        check(p_vram.super_cap == 16384 && p_vram.h_in_vram && p_vram.topk_in_vram && !p_vram.use_down_b &&
                  p_vram.host_bytes ==
                      tqllm::ds41_super_prefill_host_split(s, 16384, {true, true, true, false}).total_bytes(),
              "super prefill plan: prefers VRAM-resident h+topk when avail_h_vram fits and host RAM is tight");
        const auto p_exact_vram = tqllm::ds41_plan_super_prefill(s, 16384, 4096, 4 * GiB, 10 * GiB, 4 * GiB, true, true);
        check(p_exact_vram.super_cap == 16384 && !p_exact_vram.h_in_vram && p_exact_vram.use_down_b,
              "super prefill plan: exact=true skips BF16 VRAM-resident state");
        const auto p_bad = tqllm::ds41_plan_super_prefill_for_cap({0, 4, 12, 2048, 2048, true, true},
                                                                  16384, 4096, 4 * GiB, 10 * GiB, 4 * GiB, false, true);
        check(p_bad.super_cap == 4096 && !p_bad.h_in_vram,
              "super prefill plan_for_cap: invalid shape falls back to win_cap");

        // Tighter avail_h_vram drops topk_in_vram first before falling back to host state.
        const size_t no_tk_dev = tqllm::ds41_super_prefill_dev_bytes(s, 16384, false) +
                                 tqllm::ds41_super_vram_state_bytes(s, 16384, false);
        const auto p_notk = tqllm::ds41_plan_super_prefill_for_cap(
            s, 16384, 4096, 4 * GiB, no_tk_dev + tqllm::kDs41AllocSlack, 1 * GiB, false, true);
        check(p_notk.super_cap == 16384 && p_notk.h_in_vram && !p_notk.topk_in_vram,
              "super prefill plan_for_cap: drops topk_in_vram when VRAM only fits h+mHC");

        // Host-split fallback consistency: dropping h_bf16 or cand_in_vram updates host_bytes by exact deltas.
        const auto sp_bf16_cand = tqllm::ds41_super_prefill_host_split(s, 16384, {false, true, false, true});
        const auto sp_fp32_cand = tqllm::ds41_super_prefill_host_split(s, 16384, {false, false, false, true});
        const auto sp_fp32_host = tqllm::ds41_super_prefill_host_split(s, 16384, {false, false, false, false});
        const size_t h_delta = tqllm::ds41_align256(size_t(16384) * 4u * 4096u * 2u);
        const size_t cand_delta = tqllm::ds41_align256(size_t(16384) * 2048u);
        check(sp_fp32_cand.total_bytes() - sp_bf16_cand.total_bytes() == h_delta &&
                  sp_fp32_host.total_bytes() - sp_fp32_cand.total_bytes() == cand_delta &&
                  sp_fp32_host.total_bytes() == tqllm::ds41_super_prefill_host_bytes(s, 16384, false),
              "super prefill host_split: accounts exactly for h_bf16 and cand_in_vram fallbacks");
        const auto sp_all_vram = tqllm::ds41_super_prefill_host_split(s, 16384, {true, true, true, true});
        check(sp_all_vram.pageable_bytes == 0 &&
                  sp_all_vram.pinned_bytes == tqllm::ds41_align256(size_t(16384) * 12u * sizeof(int)),
              "super prefill host_split: all-VRAM state leaves zero pageable bytes and only pinned_ids");
    }
}

void test_super_prefill_dspark_and_subwin() {
    const int chunk = tqllm::kDs41PlanChunk;
    const int ring_cap = tqllm::ds41_dspark_ring_cap(3072);
    check(ring_cap == 4096, "dspark ring_cap matches sliding_window + kDs41PrefixSlack");

    // 1. Multi-rank uneven super-window tail agreement (D2):
    // Rank 0 has no local DSpark object (receives cluster_dspark_ring_cap via DraftSync);
    // Rank 1 owns DSpark. Both ranks must choose identical step sizes and super/window paths.
    {
        const int full_total = 25384;
        const int win_cap = 4096;
        const int super_cap = 16384;
        const int rank0_ring_cap = ring_cap;
        const int rank1_ring_cap = ring_cap;
        std::vector<int> r0_steps, r1_steps;
        std::vector<bool> r0_super, r1_super;
        for (int off = 0; off < full_total;) {
            const int n0 = tqllm::ds41_super_prefill_step_tokens(
                off, size_t(full_total - off), win_cap, super_cap, chunk, full_total, rank0_ring_cap, true);
            const int n1 = tqllm::ds41_super_prefill_step_tokens(
                off, size_t(full_total - off), win_cap, super_cap, chunk, full_total, rank1_ring_cap, true);
            r0_steps.push_back(n0);
            r1_steps.push_back(n1);
            r0_super.push_back(n0 > win_cap);
            r1_super.push_back(n1 > win_cap);
            check(!r1_super.back() || tqllm::ds41_super_prefill_dspark_fits_last(
                                          off, n1, win_cap, chunk, full_total, rank1_ring_cap),
                  "dspark super step never violates single-last-subwindow invariant");
            off += n0;
        }
        check(r0_steps == r1_steps, "two split ranks agree on every super/window step size");
        check(r0_super == r1_super, "two split ranks agree on every super vs window dispatch");
        check((r0_steps == std::vector<int>{16384, 4096, 4096, 808}),
              "uneven 9000-tok tail shrinks cleanly to win_cap steps on both ranks");
        check((r0_super == std::vector<bool>{true, false, false, false}),
              "only full first super-window uses super path");
    }

    // Without DSpark (cluster_dspark_ring_cap == 0), the 9000-tok tail stays super on both ranks.
    {
        const int n = tqllm::ds41_super_prefill_step_tokens(
            16384, 9000, 4096, 16384, chunk, 25384, 0, true);
        check(n == 9000, "without DSpark the 9000-tok tail keeps super-windowing");
    }

    // Overlapping tail even when remaining > win_cap and a larger ring_cap spans earlier tokens.
    {
        check(!tqllm::ds41_super_prefill_dspark_fits_last(0, 9000, 4096, chunk, 9000, 5000),
              "dspark_fits_last rejects 9000-tok super-window whose 5000-tok ring exceeds last 4500-tok sub-win");
        check(tqllm::ds41_super_prefill_dspark_fits_last(0, 16384, 4096, chunk, 25384, 4096),
              "dspark_fits_last allows first 16384-tok super-window when tail falls after it");
        check(!tqllm::ds41_super_prefill_dspark_fits_last(0, 16384, 4096, chunk, 18000, 6000),
              "dspark_fits_last rejects first super-window if ring_cap reaches into non-last sub-windows");
    }

    // 2. Negotiated sp.win_cap vs larger cached pf.win_cap (D3):
    {
        const int r0_sub = tqllm::ds41_super_prefill_sub_window(9000, /*cached=*/8192, /*negotiated=*/4096, chunk);
        const int r1_sub = tqllm::ds41_super_prefill_sub_window(9000, /*cached=*/4096, /*negotiated=*/4096, chunk);
        check(r0_sub == r1_sub && r0_sub == 3000,
              "super_prefill_sub_window ignores larger cached pf.win_cap and matches negotiated 4096 -> 3000");
        const int clamped = tqllm::ds41_super_prefill_sub_window(9000, /*cached=*/4096, /*negotiated=*/8192, chunk);
        check(clamped == 3000, "super_prefill_sub_window clamps to cached buffer cap when smaller than negotiated");
    }

    // 3. Balanced multi-pass super-window sizing (eliminates 80%/20% bubbles and frees aux VRAM headroom):
    {
        // 1-pass fit stays untouched.
        check(tqllm::ds41_balanced_super_cap(100000, 14286, 100000) == 100000,
              "balanced_super_cap keeps 1-pass super-window unchanged");
        // 2-pass 158830 (10 sub-wins of 15883) with greedy 8-sub agreed=127064 balances to 5-sub 79415 (50%/50%).
        check(tqllm::ds41_balanced_super_cap(158830, 15883, 127064) == 79415,
              "balanced_super_cap balances 158830 80%/20% (127064) to exact 50%/50% (79415)");
        // 2-pass odd sub-window count (11 sub-wins of 15910 = 175000) balances 8-sub -> 6-sub (95460 + 79540).
        check(tqllm::ds41_balanced_super_cap(175000, 15910, 127280) == 95460,
              "balanced_super_cap balances odd sub-window count 11 into 6+5 without extra sub-windows");
        // 3-pass 300000 (19 sub-wins of 15790) with greedy 9-sub agreed=142110 balances to 7-sub 110530 (7+7+5).
        check(tqllm::ds41_balanced_super_cap(300000, 15790, 142110) == 110530,
              "balanced_super_cap balances 3-pass 19 sub-windows into 7+7+5");
        // Already balanced, `balanced == win_cap` guard, and non-super caps stay unchanged.
        check(tqllm::ds41_balanced_super_cap(40000, 13334, 26668) == 26668 &&
              tqllm::ds41_balanced_super_cap(20000, 10000, 15000) == 15000 &&
              tqllm::ds41_balanced_super_cap(14000, 3500, 4666) == 4666,
              "balanced_super_cap keeps already-balanced and balanced==win_cap cases unchanged");
        check(tqllm::ds41_balanced_super_cap(50000, 16384, 25000) == 25000 &&
              tqllm::ds41_balanced_super_cap(16384, 16384, 16384) == 16384 &&
              tqllm::ds41_balanced_super_cap(100000, 0, 50000) == 50000 &&
              tqllm::ds41_balanced_super_cap(100000, 16384, 8192) == 8192,
              "balanced_super_cap guards non-positive win_cap, agreed <= win_cap, and never exceeds agreed");
        // Invariant sweep: pass count, sub-window count, and idempotency hold for arbitrary multi-pass triples.
        for (int tot : {60000, 140507, 158830, 179044, 300000}) {
            for (int w : {4096, 8192, 15612, 16277}) {
                for (int mult : {3, 5, 7, 8, 9}) {
                    const int agr = mult * w;
                    if (agr >= tot) continue;
                    const int bal = tqllm::ds41_balanced_super_cap(tot, w, agr);
                    const int np_agr = (tot + agr - 1) / agr, np_bal = (tot + bal - 1) / bal;
                    int subs_agr = 0, subs_bal = 0;
                    for (int off = 0; off < tot; off += agr) subs_agr += (std::min(agr, tot - off) + w - 1) / w;
                    for (int off = 0; off < tot; off += bal) subs_bal += (std::min(bal, tot - off) + w - 1) / w;
                    check(bal > w && bal <= agr && np_bal == np_agr && subs_bal <= subs_agr &&
                          tqllm::ds41_balanced_super_cap(tot, w, bal) == bal,
                          "balanced_super_cap preserves pass/sub-window count and is idempotent");
                }
            }
        }
        // Monotonicity & VRAM tier upgrade: shrinking agreed=113939 -> balanced=97662 can upgrade h_in_vram.
        {
            const tqllm::Ds41SuperPrefillShape sh{5120, 4, 6, 2048, 256, true, true};
            const int w = 16277, agr = 113939, bal = tqllm::ds41_balanced_super_cap(179044, w, agr);
            check(bal == 97662, "179044 (11 subs, agreed=7) balances to 97662 (6+5)");
            const size_t h_vram = tqllm::ds41_super_prefill_dev_bytes(sh, bal, false) +
                                  tqllm::ds41_super_vram_state_bytes(sh, bal, true) + tqllm::kDs41AllocSlack;
            const auto p_agr = tqllm::ds41_plan_super_prefill_for_cap(sh, agr, w, h_vram, h_vram, size_t(16) << 30, false, true);
            const auto p_bal = tqllm::ds41_plan_super_prefill_for_cap(sh, bal, w, h_vram, h_vram, size_t(16) << 30, false, true);
            check(p_agr.super_cap == agr && !p_agr.h_in_vram && p_bal.super_cap == bal &&
                  p_bal.h_in_vram && p_bal.topk_in_vram && p_bal.host_bytes < p_agr.host_bytes,
                  "rebind to balanced super_cap upgrades VRAM-resident state when agreed spilled to host");
        }
        // DSpark-aware balancing: allows safe multi-pass & resumed balancing, rejects when win_cap < ring_cap fails last sub-win.
        check(tqllm::ds41_balanced_super_cap_for_dspark(158830, 15883, 127064, chunk, 158830, 4096) == 79415 &&
              tqllm::ds41_balanced_super_cap_for_dspark(158830, 15883, 127064, chunk, 200000, 4096) == 79415,
              "balanced_super_cap_for_dspark balances normal and resumed multi-pass prompts when DSpark fits");
        check(tqllm::ds41_balanced_super_cap_for_dspark(24000, 4000, 20000, chunk, 24000, 4096) == 20000 &&
              tqllm::ds41_balanced_super_cap_for_dspark(24000, 4000, 20000, chunk, 24000, 0) == 12000,
              "balanced_super_cap_for_dspark keeps agreed when balanced tail violates DSpark last sub-window");
    }
}

void test_gb10_unified_memory_and_prefix_rules() {
    constexpr size_t MiB = size_t(1) << 20;
    constexpr size_t GiB = size_t(1) << 30;

    // 1. SWA ring prefix-cache rewind slack for multi-turn stripped-<think> histories:
    check(tqllm::ds41_swa_ring_rows(8192, 512, 64, /*prompt_reuse=*/true) == 512 + 1024 &&
          tqllm::ds41_swa_ring_rows(131072, 512, 64, /*prompt_reuse=*/false) == 512 + 1024,
          "small context or disabled prompt_reuse keeps 1024-token SWA slack");
    check(tqllm::ds41_swa_ring_rows(16384, 512, 64, /*prompt_reuse=*/true) == 512 + 4096 &&
          tqllm::ds41_swa_ring_rows(65536, 512, 64, /*prompt_reuse=*/true) == 512 + 8192 &&
          tqllm::ds41_swa_ring_rows(131072, 512, 64, /*prompt_reuse=*/true) == 512 + 8192,
          ">=16K prompt_reuse scales SWA rewind slack up to 8192 tokens for stripped <think> blocks");
    check(tqllm::ds41_swa_ring_rows(256, 512, 64, /*prompt_reuse=*/true) == 256,
          "swa_ring_rows never exceeds total context capacity");

    // 2. Unified-memory (GB10 integrated) safe free-RAM floor vs discrete PCIe floor:
    check(tqllm::ds41_effective_keep_free(0, /*integrated=*/false, 100 * GiB, 512 * MiB) == tqllm::kDs41MinDecodeReserve,
          "discrete GPU keeps 384 MiB minimum decode reserve");
    check(tqllm::ds41_effective_keep_free(0, /*integrated=*/true, 64 * MiB, 512 * MiB) == tqllm::kDs41MinDecodeReserve,
          "synthetic <=1 GiB fixture on integrated GPU keeps 384 MiB reserve");
    check(tqllm::ds41_effective_keep_free(768 * MiB, /*integrated=*/true, 102 * GiB, 512 * MiB) ==
              12 * GiB + 512 * MiB,
          "GB10 unified memory auto-reserves 12 GiB + Engram cache when -fitt is default 768 MiB");
    check(tqllm::ds41_effective_keep_free(24 * GiB, /*integrated=*/true, 102 * GiB, 512 * MiB) == 24 * GiB,
          "explicit larger -fitt (e.g. 24 GiB) wins over integrated floor");

    // 3. Direct-I/O page-cache bypass decision when no HostExpertTier is active:
    check(!tqllm::ds41_should_bypass_loader_page_cache(true, true, 64 * MiB, 128 * MiB, 121 * GiB),
          "tiny <=1 GiB synthetic fixtures skip direct-I/O page-cache bypass");
    check(tqllm::ds41_should_bypass_loader_page_cache(true, true, 102 * GiB, 223 * GiB, 121 * GiB) &&
          tqllm::ds41_should_bypass_loader_page_cache(true, false, 40 * GiB, 45 * GiB, 121 * GiB),
          "unified-memory GPUs bypass OS page cache on >1 GiB models to prevent double-buffering and swap");
    check(tqllm::ds41_should_bypass_loader_page_cache(false, true, 102 * GiB, 223 * GiB, 125 * GiB) &&
          !tqllm::ds41_should_bypass_loader_page_cache(false, true, 40 * GiB, 45 * GiB, 125 * GiB) &&
          !tqllm::ds41_should_bypass_loader_page_cache(false, false, 102 * GiB, 223 * GiB, 125 * GiB),
          "discrete GPUs without HostTier bypass page cache only when partial banks stream a model exceeding RAM");

    // 4. High-residency SuffixCopy (>= 75% expert slots resident in GPU memory):
    check(tqllm::ds41_is_high_residency_bank(318, 384) &&
          tqllm::ds41_is_high_residency_bank(288, 384) &&
          !tqllm::ds41_is_high_residency_bank(287, 384) &&
          !tqllm::ds41_is_high_residency_bank(46, 384),
          "high-residency threshold activates at >=75% resident slots (e.g. GB10 318/384)");
    check(tqllm::ds41_suffix_draft_budget(2, 1, 6, 6, 0, /*high_residency=*/false) == 0 &&
          tqllm::ds41_suffix_draft_budget(3, 2, 6, 6, 0, /*high_residency=*/false) == 0,
          "low-residency banks still reject 2-3 token matches");
    check(tqllm::ds41_suffix_draft_budget(2, 1, 6, 6, 0, /*high_residency=*/true) == 2 &&
          tqllm::ds41_suffix_draft_budget(2, 3, 6, 6, 0, /*high_residency=*/true) == 4 &&
          tqllm::ds41_suffix_draft_budget(3, 1, 6, 6, 0, /*high_residency=*/true) == 3 &&
          tqllm::ds41_suffix_draft_budget(3, 2, 6, 6, 0, /*high_residency=*/true) == 5 &&
          tqllm::ds41_suffix_draft_budget(2, 2, 0, 6, 0, /*high_residency=*/true) == 0 &&
          tqllm::ds41_suffix_draft_budget(3, 2, 6, 6, 2, /*high_residency=*/true) == 0 &&
          tqllm::ds41_suffix_draft_budget(1, 5, 6, 6, 0, /*high_residency=*/true) == 0,
          "high-residency SuffixCopy drafts unanimous 2-3 token matches and backs off after 2 rejects");

    // 5. Super-prefill eligibility when balanced win_cap < 4096 on non-multiple-of-4096 prompts (10812, 14836, 28197),
    //    as well as tail-absorbed 9031 (win_cap = 4516):
    for (int tok : {10812, 14836, 28197}) {
        const int wcap = tqllm::ds41_balanced_prefill_window(tok, 4096, 64);
        check(wcap < 4096 && tqllm::ds41_super_prefill_eligible(tok, wcap, 4096),
              "balanced non-multiple-of-4096 long prompts remain eligible for super_prefill when pf_window >= 4096");
    }
    {
        const int w9k = tqllm::ds41_balanced_prefill_window(9031, 4096, 64);
        check(w9k == 4516 && tqllm::ds41_super_prefill_eligible(9031, w9k, 4096),
              "tail-absorbed 9031-token prompt (win_cap=4516) is eligible for 1-pass super_prefill");
    }
    check(!tqllm::ds41_super_prefill_eligible(4096, 4096, 4096) &&
          !tqllm::ds41_super_prefill_eligible(270, 128, 128),
          "single-window prompts and small test pf_window (< 4096) stay on standard window path");
}

void test_lent_bank_refill_headroom() {
    using tqllm::can_refill_lent_bank;
    using tqllm::kDs41BorrowSpare;
    constexpr size_t MiB = size_t(1) << 20;
    const size_t slot_b = 13 * MiB;
    const int slots = 66;  // ~858 MiB bank

    // DS41 uses shared can_refill_lent_bank() with kDs41BorrowSpare (256 MiB).
    check(!can_refill_lent_bank(950 * MiB, slot_b, slots, kDs41BorrowSpare),
          "can_refill_lent_bank defers 858 MiB bank when only 950 MiB is free");
    check(can_refill_lent_bank(1250 * MiB, slot_b, slots, kDs41BorrowSpare),
          "can_refill_lent_bank allows 858 MiB bank once 300 MiB of vision buffers are freed");
}

void test_dense_prefill_int8_plan() {
    using namespace tqllm;
    using P = Ds41DenseI8Path;
    check(ds41_dense_i8_auto_worthy(P::Direct, false) && !ds41_dense_i8_auto_worthy(P::Direct, true) &&
          !ds41_dense_i8_auto_worthy(P::Slab, false) && !ds41_dense_i8_auto_worthy(P::Slab, true) &&
          !ds41_dense_i8_auto_worthy(P::None, false),
          "ds41_dense_i8_auto_worthy selects only Direct formats without a native fused GEMM (EXL3)");
    check(ds41_use_prefill_int8(-1, true, true, true) && !ds41_use_prefill_int8(-1, true, true, false) &&
          !ds41_use_prefill_int8(-1, true, false, true) && !ds41_use_prefill_int8(-1, false, true, true) &&
          !ds41_use_prefill_int8(0, true, true, true) && ds41_use_prefill_int8(1, true, false, false) &&
          !ds41_use_prefill_int8(1, false, true, true),
          "ds41_use_prefill_int8 policy matrix (auto+format/on/off/unsupported)");
    check(ds41_dense_i8_path(32768, 1280, true, 128, true) == P::Direct &&
          ds41_dense_i8_path(1024, 4096, true, 128, true) == P::Direct &&
          ds41_dense_i8_path(5120, 8192, true, 0, true) == P::Direct &&
          ds41_dense_i8_path(5120, 8192, true, 16, false) == P::Slab &&
          ds41_dense_i8_path(1024, 4096, true, 1, false) == P::Slab,
          "ds41_dense_i8_path selects Direct (EXL3/IQ4_NL) and Slab (K-quants)");
    check(ds41_dense_i8_path(5120, 8192, false, 128, true) == P::None &&
          ds41_dense_i8_path(130, 128, true, 128, true) == P::None &&
          ds41_dense_i8_path(128, 130, true, 16, false) == P::None &&
          ds41_dense_i8_path(128, 200000, true, 128, true) == P::None &&
          ds41_dense_i8_path(128, 128, true, 0, false) == P::None,
          "ds41_dense_i8_path rejects float, unaligned, overflow-cols, and unsupported formats");
    check(ds41_dense_i8_min_tokens(false) == 64 && ds41_dense_i8_min_tokens(true) == 128,
          "ds41_dense_i8_min_tokens: 64 without fused gemm, 128 with fused gemm");
}

void test_yoco_prefill_plan() {
    using namespace tqllm;
    // 1. DeepSeek-V4.1 40-layer shape: kv_sources = [2, 8, 14, 20], engram = [1, 14], W = 128, swa_save = 162.
    std::vector<int> kv40(40, -1);
    for (int l = 2; l < 8; ++l) kv40[size_t(l)] = 2;
    for (int l = 8; l < 14; ++l) kv40[size_t(l)] = 8;
    for (int l = 14; l < 20; ++l) kv40[size_t(l)] = 14;
    for (int l = 20; l < 40; ++l) kv40[size_t(l)] = 20;
    const std::vector<int> eng40 = {1, 14};

    auto check_cone_invariants = [&](const Ds41YocoPlan &p, int L, int cut, int W, int total,
                                     int swa_save, int dspark_cap, const char *tag) {
        check(p.active() && p.cut_layer == cut, tag);
        check(int(p.in_start.size()) == L && int(p.kv_start.size()) == L && int(p.out_start.size()) == L, tag);
        for (int l = 0; l < cut; ++l) {
            check(p.start_in(l) == 0 && p.start_kv(l) == 0 && p.start_out(l) == 0, tag);
        }
        check(p.start_in(cut) == 0, tag);
        check(p.start_out(L - 1) == total - 1, tag);
        const int64_t tail_kv = std::max<int64_t>({1, W, swa_save, dspark_cap});
        const int exp_last_kv = tail_kv >= total ? 0 : int(total - tail_kv);
        check(p.start_kv(L - 1) == exp_last_kv && p.start_in(L - 1) == exp_last_kv, tag);
        for (int l = cut; l < L; ++l) {
            // Every active query at t >= out_start[l] has its full [t - (W - 1), t] local SWA window covered.
            const int need_kv_for_out = std::max(0, p.start_out(l) - (W - 1));
            check(p.start_in(l) <= p.start_kv(l) && p.start_kv(l) <= need_kv_for_out && p.start_kv(l) <= p.start_out(l),
                  tag);
            if (l > cut) {
                // Exact layer-boundary handoff: layer l consumes exactly layer l-1's active outputs.
                check(p.start_in(l) == p.start_out(l - 1), tag);
                check(p.start_kv(l - 1) <= p.start_kv(l) && p.start_out(l - 1) <= p.start_out(l), tag);
            }
            if (dspark_cap > 0) {
                const int ds_from = std::max(0, total - dspark_cap);
                check(p.start_in(l) <= ds_from, tag);
            }
        }
    };

    // 24K with DSpark (ring_cap=1152) and without DSpark (ring_cap=0).
    {
        const auto p_ds = ds41_plan_yoco_prefill(40, kv40, eng40, 128, 26820, 162, 1152, true);
        check_cone_invariants(p_ds, 40, 20, 128, 26820, 162, 1152, "yoco DS41-40L 26820 w/ DSpark");
        check(p_ds.start_out(39) == 26819 && p_ds.start_in(39) == 26820 - 1152, "yoco 26820 L39 exact bounds");
        check(p_ds.start_out(38) == 26820 - 1152 && p_ds.start_kv(38) == 26820 - 1152 - 127,
              "yoco 26820 L38 exact bounds");
        check(p_ds.start_out(20) == 26820 - (1152 + 18 * 127) && p_ds.start_kv(20) == 26820 - (1152 + 19 * 127),
              "yoco 26820 L20 cut exact bounds");

        const auto p_no = ds41_plan_yoco_prefill(40, kv40, eng40, 128, 26820, 162, 0, true);
        check_cone_invariants(p_no, 40, 20, 128, 26820, 162, 0, "yoco DS41-40L 26820 no DSpark");
        check(p_no.start_in(39) == 26820 - 162 && p_no.start_out(20) == 26820 - (162 + 18 * 127),
              "yoco 26820 no-DSpark uses swa_save_rows=162 tail");
    }

    // Medium (4096) and short (200) prompts: early layers above cut saturate cleanly at 0 while L39 still prunes.
    {
        const auto p_4k = ds41_plan_yoco_prefill(40, kv40, eng40, 128, 4096, 162, 1152, true);
        check_cone_invariants(p_4k, 40, 20, 128, 4096, 162, 1152, "yoco DS41-40L 4096");
        check(p_4k.start_out(20) == 4096 - (1152 + 18 * 127), "yoco 4096 L20 still prunes >650 tokens");

        const auto p_200 = ds41_plan_yoco_prefill(40, kv40, eng40, 128, 200, 162, 1152, true);
        check_cone_invariants(p_200, 40, 20, 128, 200, 162, 1152, "yoco DS41-40L 200 w/ DSpark");
        check(p_200.start_in(39) == 0 && p_200.start_out(39) == 199,
              "yoco 200 saturates kv/in to 0 while pruning L39 output to 1 token");
    }

    // Negative / guard cases: route_trace (enable=false), Engram at or above cut, cut==last, no kv_src, tiny total.
    {
        check(!ds41_plan_yoco_prefill(40, kv40, eng40, 128, 26820, 162, 1152, /*enable=*/false).active(),
              "yoco disabled when enable=false");
        check(!ds41_plan_yoco_prefill(40, kv40, {1, 20}, 128, 26820, 162, 1152, true).active(),
              "yoco disabled when Engram layer == cut_layer");
        check(!ds41_plan_yoco_prefill(40, kv40, {1, 25}, 128, 26820, 162, 1152, true).active(),
              "yoco disabled when Engram layer > cut_layer");
        std::vector<int> kv_last = kv40;
        kv_last[39] = 39;
        check(!ds41_plan_yoco_prefill(40, kv_last, eng40, 128, 26820, 162, 1152, true).active(),
              "yoco disabled when last kv source is final layer");
        check(!ds41_plan_yoco_prefill(40, std::vector<int>(40, -1), eng40, 128, 26820, 162, 1152, true).active(),
              "yoco disabled when model has no kv source");
        check(!ds41_plan_yoco_prefill(40, kv40, eng40, 128, 1, 162, 1152, true).active(),
              "yoco disabled for 1-token prompt");
        check(!ds41_plan_yoco_prefill(1, {0}, {}, 128, 1024, 162, 0, true).active(),
              "yoco disabled for 1-layer model");
        check(!ds41_plan_yoco_prefill(40, kv40, eng40, 0, 1024, 162, 0, true).active(),
              "yoco disabled when sliding_window <= 0");
        check(!ds41_plan_yoco_prefill(40, {0, 0}, eng40, 128, 1024, 162, 0, true).active(),
              "yoco disabled on mismatched kv_src_of size");
        // Out-of-range accessors and min_swa_retained on empty plan return 0 safely.
        const Ds41YocoPlan empty{};
        check(!empty.active() && empty.start_in(-1) == 0 && empty.start_kv(99) == 0 && empty.start_out(0) == 0 &&
              empty.min_swa_retained(0, 100) == 0u,
              "yoco empty/out-of-range accessors return 0");
        // Malformed kv_src_of where a layer above cut references a source > cut must be rejected.
        std::vector<int> kv_bad = kv40;
        kv_bad[30] = 25;
        check(!ds41_plan_yoco_prefill(40, kv_bad, eng40, 128, 26820, 162, 1152, true).active(),
              "yoco disabled when kv_src_of[l] > cut");
    }

    // Boundary & edge cases: cut == 0, full_total == 2, sliding_window == 1, swa_save_rows > full_total,
    // negative optional caps, near-INT_MAX full_total, and min_swa_retained window clipping.
    {
        const auto p_cut0 = ds41_plan_yoco_prefill(3, {0, 0, 0}, {}, 8, 100, 16, 0, true);
        check_cone_invariants(p_cut0, 3, 0, 8, 100, 16, 0, "yoco cut == 0");
        check(p_cut0.start_out(2) == 99 && p_cut0.start_kv(2) == 84 && p_cut0.start_out(1) == 84 &&
              p_cut0.start_kv(1) == 77 && p_cut0.start_out(0) == 77 && p_cut0.start_kv(0) == 70 &&
              p_cut0.start_in(0) == 0,
              "yoco cut == 0 exact offsets");

        const auto p_t2 = ds41_plan_yoco_prefill(40, kv40, eng40, 128, 2, 162, 0, true);
        check_cone_invariants(p_t2, 40, 20, 128, 2, 162, 0, "yoco full_total == 2");
        check(p_t2.start_out(39) == 1 && p_t2.start_kv(39) == 0, "yoco full_total == 2 prunes L39 output only");

        const auto p_w1 = ds41_plan_yoco_prefill(4, {0, 0, 0, 0}, {}, 1, 50, 1, 0, true);
        check_cone_invariants(p_w1, 4, 0, 1, 50, 1, 0, "yoco sliding_window == 1");
        check(p_w1.start_out(3) == 49 && p_w1.start_kv(3) == 49 && p_w1.start_out(0) == 49 &&
              p_w1.start_kv(0) == 49 && p_w1.start_in(0) == 0,
              "yoco sliding_window == 1 exact single-token cone");

        const auto p_big_save = ds41_plan_yoco_prefill(40, kv40, eng40, 128, 100, 500, -16, true);
        check_cone_invariants(p_big_save, 40, 20, 128, 100, 500, -16, "yoco swa_save_rows > full_total & negative cap");
        check(p_big_save.start_kv(39) == 0 && p_big_save.start_out(39) == 99,
              "yoco swa_save_rows > full_total saturates kv_start to 0");

        const auto p_neg = ds41_plan_yoco_prefill(40, kv40, eng40, 128, 1000, -10, -20, true);
        check_cone_invariants(p_neg, 40, 20, 128, 1000, -10, -20, "yoco negative optional caps");
        check(p_neg.start_kv(39) == 1000 - 128, "yoco negative caps fall back to sliding_window");

        const int huge = std::numeric_limits<int>::max() - 5;
        const auto p_huge = ds41_plan_yoco_prefill(40, kv40, eng40, 128, huge, 162, 1152, true);
        check_cone_invariants(p_huge, 40, 20, 128, huge, 162, 1152, "yoco near-INT_MAX full_total");

        // min_swa_retained: kv_last = 84 on p_cut0.
        check(p_cut0.min_swa_retained(0, 0) == 0u &&
              p_cut0.min_swa_retained(0, 50) == 50u &&
              p_cut0.min_swa_retained(50, 50) == 84u &&
              p_cut0.min_swa_retained(84, 16) == 0u &&
              p_cut0.min_swa_retained(90, 10) == 0u,
              "yoco min_swa_retained clips to [wpos, min(wpos+n, kv_last)]");
    }
}

void test_x3_cublas_and_super_admit_plan() {
    using namespace tqllm;
    constexpr int kInf = std::numeric_limits<int>::max();
    constexpr double kInfD = std::numeric_limits<double>::infinity();
    constexpr double kNanD = std::numeric_limits<double>::quiet_NaN();
    check(ds41_expert_cublas_min_tokens(/*mmq_supported=*/false, /*native_expert_gemm=*/true) == kInf &&
          ds41_expert_cublas_min_tokens(/*mmq_supported=*/true, /*native_expert_gemm=*/true) == kInf,
          "ds41_expert_cublas_min_tokens keeps native grouped formats (X3 window) off cuBLAS");
    check(ds41_expert_cublas_min_tokens(/*mmq_supported=*/true, /*native_expert_gemm=*/false) == 512 &&
          ds41_expert_cublas_min_tokens(/*mmq_supported=*/false, /*native_expert_gemm=*/false) == 256,
          "ds41_expert_cublas_min_tokens preserves 512 (MMQ) and 256 (non-MMQ/x3v) thresholds");

    constexpr size_t kSlotB = 13320000u;  // ~13.32 MB EXL3 expert
    // Zero / invalid / non-finite rem_gpu_ms inputs return 0 cleanly.
    check(ds41_plan_super_admit_cap(0, 100.0, 4.0, kSlotB) == 0u &&
          ds41_plan_super_admit_cap(200, 0.0, 4.0, kSlotB) == 0u &&
          ds41_plan_super_admit_cap(200, -5.0, 4.0, kSlotB) == 0u &&
          ds41_plan_super_admit_cap(200, kNanD, 4.0, kSlotB) == 0u &&
          ds41_plan_super_admit_cap(200, kInfD, 4.0, kSlotB) == 0u &&
          ds41_plan_super_admit_cap(200, -kInfD, 4.0, kSlotB) == 0u &&
          ds41_plan_super_admit_cap(200, 1e-300, 4.0, kSlotB) == 0u &&
          ds41_plan_super_admit_cap(200, 100.0, 4.0, 0u) == 0u,
          "ds41_plan_super_admit_cap handles zero, negative, tiny, and non-finite inputs");
    // Huge finite rem_gpu_ms or tiny slot_bytes must clamp cleanly to miss_count with zero size_t UB.
    check(ds41_plan_super_admit_cap(123, 1e30, 4.0, 1u) == 123u &&
          ds41_plan_super_admit_cap(123, 1e308, 32.0, 1u) == 123u &&
          ds41_plan_super_admit_cap(123, 100.0, 4.0, std::numeric_limits<size_t>::max()) == 0u,
          "ds41_plan_super_admit_cap clamps huge budgets and extreme slot_bytes without UB");
    // Exact fit == 1.0 boundary (at 4.0 GB/s, 13.32 MB takes 3.33 ms -> 1 expert needs 3.33 / 0.75 = 4.44 ms).
    check(ds41_plan_super_admit_cap(10, 4.439, 4.0, kSlotB) == 0u &&
          ds41_plan_super_admit_cap(10, 4.441, 4.0, kSlotB) == 1u,
          "ds41_plan_super_admit_cap respects exact 1-expert boundary");
    // M = 2 at end of wi=1 (only ~18 ms shared_exp left) at 4.0 GB/s NVMe: 0.75 * 18 / 3.33 = 4 experts (not 180).
    check(ds41_plan_super_admit_cap(180, 18.0, 4.0, kSlotB) == 4u,
          "ds41_plan_super_admit_cap caps M=2 shared_exp window to 4 experts (no synchronous stall)");
    // M = 6 with 75 ms remaining GPU work at 4.5 GB/s NVMe: 0.75 * 75 / 2.96 = 19 experts.
    check(ds41_plan_super_admit_cap(200, 75.0, 4.5, kSlotB) == 19u,
          "ds41_plan_super_admit_cap budgets M=6 cold window to ~19 experts inside 75% GPU overlap");
    // Slow disk (0.9 GB/s) on 18 ms window: 14.8 ms/exp > 13.5 ms budget -> 0 (skip instead of stalling).
    check(ds41_plan_super_admit_cap(200, 18.0, 0.9, kSlotB) == 0u,
          "ds41_plan_super_admit_cap skips prefetch when slow disk cannot finish even 1 expert in window");
    // disk_gbps fallback (0, negative, NaN, +/-Inf -> 3.5 GB/s) and [0.2, 32.0] clamp boundaries.
    check(ds41_plan_super_admit_cap(5, 100.0, 0.0, kSlotB) == 5u &&
          ds41_plan_super_admit_cap(100, 100.0, kNanD, kSlotB) == 19u &&
          ds41_plan_super_admit_cap(100, 100.0, -2.0, kSlotB) == 19u &&
          ds41_plan_super_admit_cap(100, 100.0, kInfD, kSlotB) == 19u &&
          ds41_plan_super_admit_cap(100, 100.0, -kInfD, kSlotB) == 19u &&
          ds41_plan_super_admit_cap(100, 100.0, 0.05, kSlotB) == 1u &&
          ds41_plan_super_admit_cap(1000, 100.0, 100.0, kSlotB) == 180u,
          "ds41_plan_super_admit_cap handles disk_gbps fallbacks and [0.2, 32.0] clamps");
    // Multi-rank local drive sharing (--split layer): divide machine disk_gbps by local_ranks (>= 1).
    check(ds41_plan_super_admit_cap(180, 18.0, 4.0, kSlotB, /*local_ranks=*/0) == 4u &&
          ds41_plan_super_admit_cap(180, 18.0, 4.0, kSlotB, /*local_ranks=*/-2) == 4u &&
          ds41_plan_super_admit_cap(180, 18.0, 4.0, kSlotB, /*local_ranks=*/2) == 2u &&
          ds41_plan_super_admit_cap(200, 75.0, 4.5, kSlotB, /*local_ranks=*/2) == 9u &&
          ds41_plan_super_admit_cap(100, 100.0, 0.0, kSlotB, /*local_ranks=*/2) == 9u &&
          ds41_plan_super_admit_cap(100, 100.0, 0.2, kSlotB, /*local_ranks=*/1) == 1u &&
          ds41_plan_super_admit_cap(100, 100.0, 0.2, kSlotB, /*local_ranks=*/2) == 0u,
          "ds41_plan_super_admit_cap divides machine disk_gbps by local_ranks when sharing the drive");
}

void test_host_tier_reserve_env() {
    using namespace tqllm;
    constexpr size_t GiB = size_t(1) << 30;
    check(ds41_parse_host_tier_env("auto", nullptr).reserve_bytes == 0 &&
          ds41_parse_host_tier_env("auto", "").reserve_bytes == 0 &&
          ds41_parse_host_tier_env("auto", "  ").reserve_bytes == 0 &&
          ds41_parse_host_tier_env("auto", "AUTO").reserve_bytes == 0 &&
          ds41_parse_host_tier_env("auto", "1").reserve_bytes == 1 * GiB &&
          ds41_parse_host_tier_env("116", " 1.5 ").reserve_bytes == (size_t(1536) << 20) &&
          ds41_parse_host_tier_env("auto", "64").reserve_bytes == 64 * GiB &&
          ds41_parse_host_tier_env("auto", "5000").reserve_bytes == 4096 * GiB,
          "TQLLM_HOST_TIER_RESERVE parser handles auto/empty/whitespace, GiB override, and 4096 GiB clamp");
    for (const char *bad : {"0", "0.5", "0.99", "-1", "off", "nan", "inf", "1e309", "2garbage", "abc"}) {
        bool threw = false;
        try {
            (void) ds41_parse_host_tier_env("off", bad);
        } catch (const std::invalid_argument &e) {
            threw = std::string(e.what()).find("TQLLM_HOST_TIER_RESERVE") != std::string::npos;
        }
        check(threw, "TQLLM_HOST_TIER_RESERVE parser rejects < 1.0, overflow, non-finite, and malformed values even with tier=off");
    }
    auto plan_ov = [&](const char *tier, const char *res) {
        return ds41_plan_host_tier(120 * GiB, 125 * GiB, 166 * GiB, 166 * GiB, 1, 1, 4 * GiB,
                                   ds41_parse_host_tier_env(tier, res), false, 0.0, 0.0, 0, true, true);
    };
    const auto p_auto_res = plan_ov("116", "auto");
    const auto p_low_res = plan_ov("116", "1.0");
    const auto p_hi_res = plan_ov("auto", "32");
    const auto p_over_res = plan_ov("116", "128");
    check(p_low_res.reserve_bytes == 1 * GiB && p_low_res.want_bytes == 116 * GiB &&
              p_low_res.want_bytes > p_auto_res.want_bytes,
          "TQLLM_HOST_TIER_RESERVE=1.0 overrides oversized 9% reserve and unlocks full 116 GiB cap");
    check(p_hi_res.reserve_bytes == 32 * GiB && p_hi_res.want_bytes == 88 * GiB,
          "TQLLM_HOST_TIER_RESERVE=32 raises reserve in auto mode and leaves 32 GiB free");
    check(p_over_res.reserve_bytes == 128 * GiB && p_over_res.elastic_chunks == 0 && p_over_res.want_bytes == 0,
          "TQLLM_HOST_TIER_RESERVE >= host_avail cleanly disables HostTier");
    const auto p_inram_low = ds41_plan_host_tier(96 * GiB, 128 * GiB, 80 * GiB, 80 * GiB, 1, 1, 4 * GiB,
                                                 ds41_parse_host_tier_env("auto", "1.5"), false, 0.0, 0.0, 0, true, false);
    check(p_inram_low.reserve_bytes == (size_t(1536) << 20),
          "TQLLM_HOST_TIER_RESERVE overrides in-RAM 5% reserve too");
}

void test_host_tier_idle_reattach_rules() {
    using tqllm::Ds41HostTierBlock;
    using tqllm::ds41_host_tier_reattach_block;
    check(ds41_host_tier_reattach_block(27, 40, /*added=*/1, /*target_add=*/1, /*first_fit=*/false,
                                        /*ram_stopped=*/false, /*resource_stopped=*/false) == Ds41HostTierBlock::None,
          "paced multi-GPU re-attach (+1/1 chunk, no stop) stays unblocked for next idle slice");
    check(ds41_host_tier_reattach_block(40, 40, 1, 1, false, false, false) == Ds41HostTierBlock::None,
          "reaching cap_chunks leaves re-attach unblocked (attached == target terminates idle_pending)");
    check(ds41_host_tier_reattach_block(26, 40, 0, 0, false, false, false) == Ds41HostTierBlock::Ram,
          "re-attach with target_add == 0 blocks as Ram to prevent idle spin");
    check(ds41_host_tier_reattach_block(11, 20, 1, 2, false, false, false) == Ds41HostTierBlock::Ram,
          "partial paced progress (added < target_add) blocks as Ram");
    check(ds41_host_tier_reattach_block(11, 20, 1, 2, false, /*ram_stopped=*/true, false) == Ds41HostTierBlock::Ram,
          "ram_stopped blocks as Ram");
    check(ds41_host_tier_reattach_block(11, 20, 1, 2, false, false, /*resource_stopped=*/true) == Ds41HostTierBlock::Resource,
          "vram/alloc stop blocks as Resource until memory is released");
    check(ds41_host_tier_reattach_block(40, 60, 40, 40, /*first_fit=*/true, false, false) == Ds41HostTierBlock::Ram,
          "first_fit stopping below cap_chunks blocks as Ram");
    check(ds41_host_tier_reattach_block(40, 60, 40, 60, /*first_fit=*/true, false, /*resource_stopped=*/true) ==
              Ds41HostTierBlock::Resource,
          "first_fit stopped by VRAM/alloc blocks as Resource");
    check(ds41_host_tier_reattach_block(26, 40, -14, 0, false, false, false) == Ds41HostTierBlock::Ram,
          "detach (target_add == 0, added < 0) blocks as Ram");
}
}  // namespace

int main() {
    test_super_prefill_plan();
    test_super_prefill_dspark_and_subwin();
    test_gb10_unified_memory_and_prefix_rules();
    test_lent_bank_refill_headroom();
    test_dense_prefill_int8_plan();
    test_yoco_prefill_plan();
    test_x3_cublas_and_super_admit_plan();
    test_host_tier_reserve_env();
    test_host_tier_idle_reattach_rules();
    if (failures) return 1;
    std::puts("ds41_prefill_plan: ok");
    return 0;
}
