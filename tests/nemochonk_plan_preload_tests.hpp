#pragma once
// Unit tests for NemoChonk background preload rules (#362, #421), extracted from tests/nemochonk_plan.cpp
// to keep both files comfortably below AGENTS.md Rule 20's line-count headroom target.
#include "nemochonk_preload_rules.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace nemochonk_plan_tests {

template <class CheckFn>
inline void run_preload_plan_tests(CheckFn && check) {
    using namespace tqllm;
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    constexpr size_t kKiB = size_t(1) << 10;
    constexpr size_t kMiB = size_t(1) << 20;

    // 1. Background full-bank preload cursor (#362).
    {
        const std::vector<bool> holds = {true, false, true};
        std::vector<std::vector<bool>> res(3, std::vector<bool>(6, false));
        res[0][1] = true;
        res[0][4] = true;
        res[2][0] = true;
        res[2][2] = true;
        res[2][3] = true;
        res[2][5] = true;

        auto holds_fn = [&](int l) { return holds[size_t(l)]; };
        auto res_fn = [&](int l, int e) { return res[size_t(l)][size_t(e)]; };

        NemoChonkPreloadCursor cur;
        check(cur.has_remaining(3, 6, holds_fn, res_fn), "preload cursor: has_remaining true initially");

        std::vector<int> ids;
        int l0 = cur.next_batch(3, 6, 3, holds_fn, res_fn, ids);
        check(l0 == 0 && ids == std::vector<int>({0, 2, 3}),
              "preload cursor: skips resident experts 1 and collects batch of 3");
        for (int e : ids) res[size_t(l0)][size_t(e)] = true;
        check(cur.has_remaining(3, 6, holds_fn, res_fn), "preload cursor: still has expert 5 on layer 0");

        int l1 = cur.next_batch(3, 6, 3, holds_fn, res_fn, ids);
        check(l1 == 0 && ids == std::vector<int>({5}),
              "preload cursor: finishes remaining expert 5 on layer 0 (skipping resident 4)");
        for (int e : ids) res[size_t(l1)][size_t(e)] = true;

        int l2 = cur.next_batch(3, 6, 3, holds_fn, res_fn, ids);
        check(l2 == 2 && ids == std::vector<int>({1, 4}),
              "preload cursor: skips partial layer 1 and loads missing experts on layer 2");
        for (int e : ids) res[size_t(l2)][size_t(e)] = true;

        check(!cur.has_remaining(3, 6, holds_fn, res_fn), "preload cursor: has_remaining false once full");
        check(cur.next_batch(3, 6, 3, holds_fn, res_fn, ids) == -1 && ids.empty(),
              "preload cursor: next_batch returns -1 once complete");

        res[0][2] = false;
        res[0][5] = false;
        cur.reset();
        check(cur.has_remaining(3, 6, holds_fn, res_fn), "preload cursor: reset detects evicted experts");
        int l3 = cur.next_batch(3, 6, 3, holds_fn, res_fn, ids);
        check(l3 == 0 && ids == std::vector<int>({2, 5}),
              "preload cursor: reload after reset skips still-resident experts");
        for (int e : ids) res[size_t(l3)][size_t(e)] = true;
        check(!cur.has_remaining(3, 6, holds_fn, res_fn), "preload cursor: complete again after reload");

        std::vector<bool> dyn_holds = {true, true};
        std::vector<std::vector<bool>> dyn_res(2, std::vector<bool>(4, false));
        auto dh = [&](int l) { return dyn_holds[size_t(l)]; };
        auto dr = [&](int l, int e) { return dyn_res[size_t(l)][size_t(e)]; };
        NemoChonkPreloadCursor c2;
        std::vector<int> b;
        check(c2.next_batch(2, 4, 2, dh, dr, b) == 0 && b == std::vector<int>({0, 1}),
              "preload cursor: first half of layer 0");
        dyn_holds[0] = false;
        check(c2.next_batch(2, 4, 8, dh, dr, b) == 1 && b == std::vector<int>({0, 1, 2, 3}),
              "preload cursor: skips mid-layer shrunk layer 0 and handles batch_size >= n_experts");
        for (int e : b) dyn_res[1][size_t(e)] = true;
        check(!c2.has_remaining(2, 4, dh, dr), "preload cursor: done after full layer 1");
        check(c2.next_batch(0, 4, 2, dh, dr, b) == -1 && c2.next_batch(2, 0, 2, dh, dr, b) == -1 &&
                  c2.next_batch(2, 4, 0, dh, dr, b) == -1,
              "preload cursor: zero layers/experts/batch return -1 safely");
    }

    // 2. Long-prompt catch-up threshold (#362).
    check(!nemochonk_finish_preload_for_prompt(0, 512, 10), "finish_preload: 0 tokens -> false");
    check(!nemochonk_finish_preload_for_prompt(511, 512, 10), "finish_preload: 511 tokens -> false");
    check(nemochonk_finish_preload_for_prompt(512, 512, 10), "finish_preload: 512*10 >= 4*512 -> true");
    check(!nemochonk_finish_preload_for_prompt(512, 512, 2), "finish_preload: 512*2 < 4*512 -> false");
    check(nemochonk_finish_preload_for_prompt(1024, 512, 2), "finish_preload: 1024*2 >= 4*512 -> true");
    check(!nemochonk_finish_preload_for_prompt(1024, 0, 10), "finish_preload: 0 experts -> false");

    // 3. Preload retry hysteresis margin, overflow-safe (#421, #608).
    check(!nemochonk_preload_retry_ready(100u, 100u, 0u), "preload_retry_ready: equal at margin 0 -> false");
    check(!nemochonk_preload_retry_ready(100u, 100u, 64u), "preload_retry_ready: equal at margin 64 -> false");
    check(!nemochonk_preload_retry_ready(101u, 100u, 64u), "preload_retry_ready: small growth below margin -> false");
    check(!nemochonk_preload_retry_ready(163u, 100u, 64u), "preload_retry_ready: margin - 1 -> false");
    check(nemochonk_preload_retry_ready(164u, 100u, 64u), "preload_retry_ready: exact margin -> true");
    check(nemochonk_preload_retry_ready(200u, 100u, 64u), "preload_retry_ready: above margin -> true");
    check(nemochonk_preload_retry_ready(501u, 500u, 0u), "preload_retry_ready: strict growth at margin 0 -> true");
    check(!nemochonk_preload_retry_ready(99u, 100u, 0u), "preload_retry_ready: shrink without underflow -> false");
    check(!nemochonk_preload_retry_ready(kMax - 10u, kMax - 20u, 100u),
          "preload_retry_ready: SIZE_MAX near-top below margin -> false");
    check(nemochonk_preload_retry_ready(kMax, kMax - 100u, 100u),
          "preload_retry_ready: SIZE_MAX exact margin -> true");
    check(!nemochonk_preload_retry_ready(100u, kMax, kMax),
          "preload_retry_ready: SIZE_MAX paused_free_b -> false");
    check(nemochonk_preload_retry_ready(kMax, 0u, kMax),
          "preload_retry_ready: full SIZE_MAX span -> true");

    // 4. Preload idle retry cooldown boundaries (#421, #608).
    check(!nemochonk_preload_cooldown_active(0, false), "preload_cooldown: no prior retry -> false");
    check(!nemochonk_preload_cooldown_active(-1, false), "preload_cooldown: no prior retry negative elapsed -> false");
    check(nemochonk_preload_cooldown_active(-1, true), "preload_cooldown: negative elapsed still cools -> true");
    check(nemochonk_preload_cooldown_active(0, true), "preload_cooldown: 0 ms elapsed -> true");
    check(nemochonk_preload_cooldown_active(kNemoChonkPreloadRetryCooldownMs - 1, true),
          "preload_cooldown: cooldown - 1 ms -> true");
    check(!nemochonk_preload_cooldown_active(kNemoChonkPreloadRetryCooldownMs, true),
          "preload_cooldown: exact cooldown ms expires -> false");
    check(!nemochonk_preload_cooldown_active(kNemoChonkPreloadRetryCooldownMs + 1, true),
          "preload_cooldown: past cooldown ms -> false");
    check(!nemochonk_preload_cooldown_active(0, true, 0), "preload_cooldown: cooldown 0 disables -> false");
    check(!nemochonk_preload_cooldown_active(0, true, -10), "preload_cooldown: negative cooldown disables -> false");
    check(nemochonk_preload_cooldown_active(249, true, 250), "preload_cooldown: custom cooldown active -> true");
    check(!nemochonk_preload_cooldown_active(250, true, 250), "preload_cooldown: custom cooldown expired -> false");

    // 5. Plan-derived preload batch size and HostExpertTier class_active_blocks cap (#421, #608).
    check(nemochonk_preload_batch_for_plan(0u, 0u, 512) == 32, "preload_batch: unset -> 32");
    check(nemochonk_preload_batch_for_plan(0u, 256u * kMiB, 512) == 32, "preload_batch: zero expert_bytes -> 32");
    check(nemochonk_preload_batch_for_plan(8u * kMiB, 0u, 512) == 32, "preload_batch: zero slice_budget_b -> 32");
    check(nemochonk_preload_batch_for_plan(8u * kMiB, 160u * kMiB, 0) == 32, "preload_batch: zero n_expert -> 32");
    check(nemochonk_preload_batch_for_plan(8u * kMiB, 16u * kMiB, 512) == 8, "preload_batch: clamps min 8");
    check(nemochonk_preload_batch_for_plan(8u * kMiB, 1u, 512) == 8, "preload_batch: sub-slot budget clamps min 8");
    check(nemochonk_preload_batch_for_plan(8u * kMiB, 160u * kMiB, 512) == 20, "preload_batch: exact fit 20");
    check(nemochonk_preload_batch_for_plan(8u * kMiB, 256u * kMiB, 512) == 32, "preload_batch: exact fit 32");
    check(nemochonk_preload_batch_for_plan(8u * kMiB, 1024u * kMiB, 512) == 64, "preload_batch: clamps max 64");
    check(nemochonk_preload_batch_for_plan(1u, kMax, 512) == 64, "preload_batch: SIZE_MAX budget clamps max 64");
    check(nemochonk_preload_batch_for_plan(8u * kMiB, 1024u * kMiB, 16) == 16, "preload_batch: caps at n_expert 16");
    check(nemochonk_preload_batch_for_plan(0u, 0u, 4) == 4, "preload_batch: default 32 caps at n_expert 4");
    check(nemochonk_preload_batch_for_plan(8u * kMiB, 16u * kMiB, 4) == 4, "preload_batch: min 8 caps at n_expert 4");

    // HostExpertTier class_active_blocks cap prevents ensure() exhaustion on full banks (#608 blocker).
    check(nemochonk_preload_batch_for_plan(600u * kKiB, 32u * kMiB, 56, 35) == 35,
          "preload_batch: test 3e shape caps 54 -> tier_class_cap 35");
    check(nemochonk_preload_batch_for_plan(8u * kMiB, 1024u * kMiB, 512, 32) == 32,
          "preload_batch: max 64 caps at tier_class_cap 32");
    check(nemochonk_preload_batch_for_plan(8u * kMiB, 16u * kMiB, 512, 4) == 4,
          "preload_batch: tier_class_cap below min 8 still wins");
    check(nemochonk_preload_batch_for_plan(600u * kKiB, 32u * kMiB, 56, 0) == 54,
          "preload_batch: tier_class_cap 0 imposes no cap");
    check(nemochonk_preload_batch_for_plan(600u * kKiB, 32u * kMiB, 56, -1) == 54,
          "preload_batch: negative tier_class_cap ignored");
    check(nemochonk_preload_batch_for_plan(8u * kMiB, 160u * kMiB, 0, 16) == 16,
          "preload_batch: n_expert 0 still respects tier_class_cap");
    check(nemochonk_preload_batch_for_plan(8u * kMiB, 1024u * kMiB, 12, 35) == 12,
          "preload_batch: n_expert smaller than tier_class_cap wins");

    // 6. Deterministic per-step decode preload slice quota while one answer runs (#421 bullet 1).
    check(nemochonk_decode_preload_slices(0u, true, false) == 0,
          "decode_preload_slices: 0 tokens keeps TTFT uncontended");
    check(nemochonk_decode_preload_slices(kNemoChonkDecodePreloadWarmTokens - 1u, true, false) == 0,
          "decode_preload_slices: below warm token threshold returns 0");
    check(nemochonk_decode_preload_slices(kNemoChonkDecodePreloadWarmTokens, true, false) ==
              kNemoChonkDecodePreloadSlicesPerStep,
          "decode_preload_slices: at warm threshold enables slice quota");
    check(nemochonk_decode_preload_slices(400u, true, false) == kNemoChonkDecodePreloadSlicesPerStep,
          "decode_preload_slices: long answer receives fixed slice quota");
    check(nemochonk_decode_preload_slices(400u, false, false) == 0,
          "decode_preload_slices: non-pending preload returns 0");
    check(nemochonk_decode_preload_slices(400u, true, true) == 0,
          "decode_preload_slices: paused preload returns 0");
    check(nemochonk_decode_preload_slices(400u, true, false, 16u, 0) == 0,
          "decode_preload_slices: zero quota disables decode preload");
    check(nemochonk_decode_preload_slices(400u, true, false, 16u, -1) == 0,
          "decode_preload_slices: negative quota returns 0");
    check(nemochonk_decode_preload_slices(10u, true, false, 0u, 2) == 2,
          "decode_preload_slices: custom warm/quota returns custom slice count");

    // Simulated 400-token decode drains a multi-layer cursor during generation while <= 15-token replies keep it pending.
    {
        const std::vector<bool> holds = {true, true};
        std::vector<std::vector<bool>> res(2, std::vector<bool>(48, false));
        auto holds_fn = [&](int l) { return holds[size_t(l)]; };
        auto res_fn = [&](int l, int e) { return res[size_t(l)][size_t(e)]; };

        NemoChonkPreloadCursor short_cur;
        for (size_t tok = 1; tok <= 15; ++tok) {
            const int slices = nemochonk_decode_preload_slices(tok, true, false);
            for (int s = 0; s < slices; ++s) {
                std::vector<int> batch;
                const int mi = short_cur.next_batch(2, 48, 32, holds_fn, res_fn, batch);
                if (mi >= 0) for (int e : batch) res[size_t(mi)][size_t(e)] = true;
            }
        }
        check(short_cur.has_remaining(2, 48, holds_fn, res_fn),
              "decode_preload_slices: <=15-token answer leaves preload pending");

        NemoChonkPreloadCursor long_cur;
        for (size_t tok = 1; tok <= 400 && long_cur.has_remaining(2, 48, holds_fn, res_fn); ++tok) {
            const int slices = nemochonk_decode_preload_slices(tok, true, false);
            for (int s = 0; s < slices; ++s) {
                std::vector<int> batch;
                const int mi = long_cur.next_batch(2, 48, 32, holds_fn, res_fn, batch);
                if (mi >= 0) for (int e : batch) res[size_t(mi)][size_t(e)] = true;
            }
        }
        check(!long_cur.has_remaining(2, 48, holds_fn, res_fn),
              "decode_preload_slices: 400-token answer completes preload during decode");
    }
}

}  // namespace nemochonk_plan_tests
