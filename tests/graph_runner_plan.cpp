// Pure C++20 unit tests for src/core/graph_plan.hpp (no CUDA headers; runs under ctest -L cpu).
// Verifies warmup gating, transactional capture (failed capture never marks a slot live), epoch invalidation
// (dropping live slots, warm-up state, and per-key failures), LRU eviction, VRAM floor, OOM retry, and ==-only keys.
#include "graph_plan.hpp"

#include <cstdint>
#include <cstdio>
#include <exception>
#include <vector>

namespace {

int g_case_failures = 0;

void expect(bool ok, const char * msg) {
    if (!ok) {
        std::fprintf(stderr, "    assertion failed: %s\n", msg);
        ++g_case_failures;
    }
}

template <class Plan, class Key, class Epoch>
int warm_and_capture(Plan & plan, const Key & key, const Epoch & epoch, const char * tag) {
    for (;;) {
        const auto d = plan.pick(key, epoch);
        if (d.action == tqllm::GraphAction::Warmup) {
            plan.record_warmup(key);
            continue;
        }
        expect(d.action == tqllm::GraphAction::Capture && d.slot >= 0, tag);
        plan.commit_capture(d.slot, key);
        return d.slot;
    }
}

void warmup_capture_replay() {
    tqllm::GraphCachePolicy pol{};
    pol.max_slots = 4;
    pol.warmup_hits = 2;
    tqllm::GraphCachePlan<int, uint64_t> plan(pol);

    auto d = plan.pick(7, 1u);
    expect(d.action == tqllm::GraphAction::Warmup && d.slot == -1 && !d.invalidated && !d.evicted,
           "first call returns Warmup");
    plan.record_warmup(7);
    expect(plan.warm_count(7) == 1 && plan.live_count() == 0, "first warmup recorded");

    d = plan.pick(7, 1u);
    expect(d.action == tqllm::GraphAction::Warmup && d.slot == -1, "second call returns Warmup");
    plan.record_warmup(7);
    expect(plan.warm_count(7) == 2 && plan.live_count() == 0, "second warmup recorded");

    d = plan.pick(7, 1u);
    expect(d.action == tqllm::GraphAction::Capture && d.slot == 0 && !d.evicted, "third call returns Capture slot 0");
    expect(!plan.slot_live(0) && plan.live_count() == 0, "pick() never marks slot live before commit_capture()");

    plan.commit_capture(0, 7);
    expect(plan.slot_live(0) && plan.live_count() == 1 && plan.slot_key(0) == 7, "commit_capture marks slot live");

    d = plan.pick(7, 1u);
    expect(d.action == tqllm::GraphAction::Replay && d.slot == 0 && !d.invalidated && !d.evicted,
           "fourth call replays live slot 0");
    expect(plan.stats().warmups == 2 && plan.stats().captures == 1 && plan.stats().replays == 1,
           "stats count warmups, capture, and replay");
}

void failed_capture_never_marks_slot_live() {
    // 1. Multi-slot plan, per-key failure (disable_on_failure = false): fresh slot + evicted victim slot.
    {
        tqllm::GraphCachePolicy pol{};
        pol.max_slots = 2;
        pol.warmup_hits = 0;
        pol.disable_on_failure = false;
        tqllm::GraphCachePlan<int, uint64_t> plan(pol);

        auto d = plan.pick(10, 1u);
        expect(d.action == tqllm::GraphAction::Capture && d.slot == 0, "fresh slot 0 offered for capture");
        plan.record_failure(10);
        expect(!plan.slot_live(0) && plan.live_count() == 0, "failed fresh capture leaves slot 0 not live");
        expect(plan.is_failed(10) && !plan.disabled() && plan.stats().failures == 1,
               "failed key recorded without disabling runner");
        expect(plan.pick(10, 1u).action == tqllm::GraphAction::Eager && plan.stats().failures == 1,
               "previously failed key runs Eager without incrementing failures");

        expect(warm_and_capture(plan, 20, 1u, "key 20 reuses dead slot 0") == 0, "key 20 took slot 0");
        expect(warm_and_capture(plan, 30, 1u, "key 30 captures slot 1") == 1, "key 30 took slot 1");

        // Key 40 evicts victim slot 0, then fails capture -> slot 0 MUST stay not-live (live_count == 1).
        d = plan.pick(40, 1u);
        expect(d.action == tqllm::GraphAction::Capture && d.slot == 0 && d.evicted, "key 40 evicts LRU slot 0");
        expect(!plan.slot_live(0) && plan.live_count() == 1, "evicted victim slot cleared before capture");
        plan.record_failure(40);
        expect(!plan.slot_live(0) && plan.slot_live(1) && plan.live_count() == 1 && plan.is_failed(40) &&
                   plan.stats().failures == 2,
               "failed capture on evicted slot leaves slot 0 not live and preserves slot 1");

        d = plan.pick(50, 1u);
        expect(d.action == tqllm::GraphAction::Capture && d.slot == 0 && !d.evicted, "key 50 reuses empty slot 0");
        plan.commit_capture(0, 50);
        expect(plan.slot_live(0) && plan.slot_live(1) && plan.live_count() == 2, "both slots live again");
    }

    // 2. Multi-slot plan, global disable (disable_on_failure = true).
    {
        tqllm::GraphCachePolicy pol{};
        pol.max_slots = 4;
        pol.warmup_hits = 1;
        pol.disable_on_failure = true;
        tqllm::GraphCachePlan<int, uint64_t> plan(pol);

        warm_and_capture(plan, 1, 1u, "key 1 capture");
        expect(plan.pick(2, 1u).action == tqllm::GraphAction::Warmup, "key 2 warmup");
        plan.record_warmup(2);
        auto d = plan.pick(2, 1u);
        expect(d.action == tqllm::GraphAction::Capture && d.slot == 1, "key 2 capture");
        plan.record_failure(2);

        expect(plan.disabled() && plan.live_count() == 0 && !plan.slot_live(0) && !plan.slot_live(1),
               "disable_on_failure disables plan and clears all live slots");
        expect(plan.warm_count(1) == 0 && plan.warm_count(2) == 0, "disable_on_failure clears warmups");
        expect(plan.pick(1, 1u).action == tqllm::GraphAction::Eager, "disabled plan returns Eager");
    }

    // 3. SingleSlotPlan (PerLayer): fresh capture failure and replacement capture failure.
    {
        tqllm::GraphCachePolicy pol{};
        pol.warmup_hits = 0;
        tqllm::SingleSlotPlan<uint64_t, uint64_t> slot;

        auto d = slot.pick(11u, 1u, pol);
        expect(d.action == tqllm::GraphAction::Capture && !slot.live(), "single slot not live before commit");
        slot.record_failure();
        expect(!slot.live() && slot.failed(), "failed single-slot capture stays not live and marked failed");
        expect(slot.pick(11u, 1u, pol).action == tqllm::GraphAction::Eager, "failed key stays Eager on single slot");

        d = slot.pick(22u, 1u, pol);
        expect(d.action == tqllm::GraphAction::Capture && !d.evicted, "new key 22 attempts capture");
        slot.commit_capture(22u);
        expect(slot.live() && slot.key() == 22u, "key 22 live");

        d = slot.pick(33u, 1u, pol);
        expect(d.action == tqllm::GraphAction::Capture && d.evicted && !slot.live(), "key 33 evicts key 22");
        slot.record_failure();
        expect(!slot.live() && slot.failed(), "failed replacement leaves single slot not live");
    }
}

void epoch_change_drops_live_and_warmup_state() {
    // 1. Scalar epoch on GraphCachePlan with live, partially-warmed, failed keys, and allow_capture = false.
    {
        tqllm::GraphCachePolicy pol{};
        pol.max_slots = 4;
        pol.warmup_hits = 2;
        tqllm::GraphCachePlan<int, uint64_t> plan(pol);

        warm_and_capture(plan, 1, 10u, "key 1 captures at epoch 10");

        expect(plan.pick(2, 10u).action == tqllm::GraphAction::Warmup, "key 2 partial warmup at epoch 10");
        plan.record_warmup(2);
        expect(plan.warm_count(2) == 1, "key 2 has warm_count 1 before epoch change");

        for (int i = 0; i < 2; ++i) {
            expect(plan.pick(3, 10u).action == tqllm::GraphAction::Warmup, "key 3 warmup at epoch 10");
            plan.record_warmup(3);
        }
        expect(plan.pick(3, 10u).action == tqllm::GraphAction::Capture, "key 3 capture attempt at epoch 10");
        plan.record_failure(3);
        expect(plan.is_failed(3), "key 3 failed at epoch 10");

        // Epoch changes 10 -> 11: live slots, warmups (including key 2), and failures all drop.
        expect(plan.would_invalidate(11u) && !plan.would_invalidate(10u), "would_invalidate matches epoch delta");
        auto d = plan.pick(1, 11u);
        expect(d.invalidated && d.action == tqllm::GraphAction::Warmup && d.slot == -1,
               "epoch change invalidates key 1 and requires fresh warmup");
        expect(plan.live_count() == 0 && !plan.slot_live(0), "epoch change drops all live slots");
        expect(plan.warm_count(1) == 0 && plan.warm_count(2) == 0 && !plan.is_failed(3),
               "epoch change drops warm-up counts for all keys and clears per-key failures");

        plan.record_warmup(1);
        expect(plan.pick(1, 11u).action == tqllm::GraphAction::Warmup, "key 1 still needs 2nd warmup at epoch 11");
        plan.record_warmup(1);
        d = plan.pick(1, 11u);
        expect(d.action == tqllm::GraphAction::Capture && d.slot == 0 && !d.invalidated,
               "key 1 captures after fresh warmups at epoch 11");
        plan.commit_capture(0, 1);

        expect(plan.pick(2, 11u).action == tqllm::GraphAction::Warmup, "key 2 warmup 1/2 at epoch 11");
        plan.record_warmup(2);
        expect(plan.pick(2, 11u).action == tqllm::GraphAction::Warmup, "key 2 warmup 2/2 at epoch 11");
        plan.record_warmup(2);
        expect(plan.pick(2, 11u).action == tqllm::GraphAction::Capture, "key 2 captures at epoch 11");
        expect(plan.pick(3, 11u).action == tqllm::GraphAction::Warmup, "key 3 retries warmup at epoch 11");

        // allow_capture = false with epoch change 11 -> 12 still drops live slots and warmups.
        d = plan.pick(1, 12u, /*allow_capture=*/false);
        expect(d.invalidated && d.action == tqllm::GraphAction::Eager && plan.live_count() == 0 &&
                   plan.warm_count(1) == 0 && plan.warm_count(2) == 0,
               "GraphCachePlan allow_capture=false still syncs epoch and drops state");
    }

    // 2. Vector epoch + equality-only Key (no operator<, matching PR 2 NemoChonkDecodeGraphKey).
    {
        struct EqOnlyKey {
            int a = 0;
            int b = 0;
            bool operator==(const EqOnlyKey &) const = default;
        };
        tqllm::GraphCachePolicy pol{};
        pol.max_slots = 2;
        pol.warmup_hits = 1;
        tqllm::GraphCachePlan<EqOnlyKey, std::vector<uint64_t>> plan(pol);
        const std::vector<uint64_t> e1{1, 2, 3};
        const std::vector<uint64_t> e2{1, 9, 3};

        warm_and_capture(plan, EqOnlyKey{1, 2}, e1, "vector epoch eq-only capture");
        expect(plan.pick(EqOnlyKey{1, 2}, e1).action == tqllm::GraphAction::Replay, "vector epoch replay");

        auto d = plan.pick(EqOnlyKey{1, 2}, e2);
        expect(d.invalidated && d.action == tqllm::GraphAction::Warmup && plan.live_count() == 0 &&
                   plan.warm_count(EqOnlyKey{1, 2}) == 0,
               "changing one layer generation in vector epoch drops live slots and warmups");
    }

    // 3. SingleSlotPlan epoch invalidation drops live, warmup, and failure states.
    {
        tqllm::GraphCachePolicy pol{};
        pol.warmup_hits = 2;
        tqllm::SingleSlotPlan<uint64_t, uint64_t> slot;

        expect(slot.pick(5u, 1u, pol).action == tqllm::GraphAction::Warmup, "single slot warmup 1/2");
        slot.record_warmup();
        expect(slot.pick(5u, 1u, pol).action == tqllm::GraphAction::Warmup, "single slot warmup 2/2");
        slot.record_warmup();
        expect(slot.pick(5u, 1u, pol).action == tqllm::GraphAction::Capture, "single slot capture");
        slot.commit_capture(5u);
        expect(slot.pick(5u, 1u, pol).action == tqllm::GraphAction::Replay, "single slot replay");

        auto d = slot.pick(5u, 2u, pol);
        expect(d.invalidated && d.action == tqllm::GraphAction::Warmup && !slot.live() && slot.warm_count() == 0,
               "single slot epoch change drops live and warmup state");
        slot.record_warmup();
        expect(slot.warm_count() == 1, "single slot partial warmup 1/2 at epoch 2");

        d = slot.pick(5u, 3u, pol);
        expect(d.invalidated && d.action == tqllm::GraphAction::Warmup && slot.warm_count() == 0,
               "single slot epoch change drops partial warmup");
        slot.record_warmup();
        expect(slot.pick(5u, 3u, pol).action == tqllm::GraphAction::Warmup, "single slot still needs 2nd warmup");
        slot.record_warmup();
        expect(slot.pick(5u, 3u, pol).action == tqllm::GraphAction::Capture, "single slot capture at epoch 3");
        slot.record_failure();
        expect(slot.failed() && !slot.live(), "single slot failed at epoch 3");

        d = slot.pick(5u, 4u, pol);
        expect(d.invalidated && !slot.failed() && d.action == tqllm::GraphAction::Warmup,
               "single slot epoch change clears failure");

        slot.record_warmup();
        d = slot.pick(5u, 5u, pol, /*allow_capture=*/false);
        expect(d.invalidated && d.action == tqllm::GraphAction::Eager && slot.warm_count() == 0,
               "allow_capture=false still syncs epoch and drops warmup");
    }
}

void lru_eviction_unbounded_and_max_slots_shrink() {
    // Bounded LRU: max_slots = 2.
    {
        tqllm::GraphCachePolicy pol{};
        pol.max_slots = 2;
        pol.warmup_hits = 0;
        tqllm::GraphCachePlan<int, uint64_t> plan(pol);

        warm_and_capture(plan, 1, 0u, "slot 0 = key 1");
        warm_and_capture(plan, 2, 0u, "slot 1 = key 2");

        auto d = plan.pick(1, 0u);
        expect(d.action == tqllm::GraphAction::Replay && d.slot == 0, "replay touches key 1");

        d = plan.pick(3, 0u);
        expect(d.action == tqllm::GraphAction::Capture && d.slot == 1 && d.evicted, "key 3 evicts LRU slot 1 (key 2)");
        plan.commit_capture(1, 3);
        expect(plan.pick(1, 0u).action == tqllm::GraphAction::Replay, "MRU key 1 still live");
        expect(plan.pick(3, 0u).action == tqllm::GraphAction::Replay, "new key 3 live");
        expect(plan.stats().evictions == 1, "one eviction counted");

        // Invalidate and shrink max_slots 2 -> 1: cache must enforce the new 1-slot ceiling and reset has_epoch_.
        plan.invalidate();
        expect(!plan.would_invalidate(99u), "invalidate clears bound epoch so would_invalidate is false");
        pol.max_slots = 1;
        plan.set_policy(pol);
        expect(warm_and_capture(plan, 10, 0u, "shrunk cap key 10") == 0, "key 10 captures slot 0");
        d = plan.pick(20, 0u);
        expect(d.action == tqllm::GraphAction::Capture && d.slot == 0 && d.evicted,
               "reduced max_slots=1 evicts slot 0 instead of reusing old slot 1");
        plan.commit_capture(0, 20);
        expect(plan.live_count() == 1 && plan.slot_key(0) == 20, "live_count obeys reduced max_slots=1");
    }

    // Live shrink via evict_lru_one() without full invalidate().
    {
        tqllm::GraphCachePolicy pol{};
        pol.max_slots = 4;
        pol.warmup_hits = 0;
        tqllm::GraphCachePlan<int, uint64_t> plan(pol);

        expect(plan.evict_lru_one() == -1, "evict_lru_one on empty plan returns -1");
        warm_and_capture(plan, 10, 1u, "live shrink key 10");
        warm_and_capture(plan, 20, 1u, "live shrink key 20");
        warm_and_capture(plan, 30, 1u, "live shrink key 30");
        warm_and_capture(plan, 40, 1u, "live shrink key 40");
        // Touch key 10 so LRU order is 20 (slot 1), 30 (slot 2), 40 (slot 3), 10 (slot 0).
        expect(plan.try_replay(10, 1u) == 0, "try_replay touches key 10 to MRU");

        pol.max_slots = 2;
        plan.set_policy(pol);
        expect(plan.evict_lru_one() == 1, "first evict_lru_one drops LRU slot 1 (key 20)");
        expect(plan.evict_lru_one() == 2, "second evict_lru_one drops LRU slot 2 (key 30)");
        expect(plan.live_count() == 2 && plan.slot_live(0) && plan.slot_live(3) &&
                   !plan.slot_live(1) && !plan.slot_live(2),
               "live shrink preserves MRU slots 0 and 3");

        // Next pick at full reduced cap evicts LRU among remaining live slots (slot 3, key 40).
        auto d = plan.pick(50, 1u);
        expect(d.action == tqllm::GraphAction::Capture && d.slot == 3 && d.evicted,
               "pick after live shrink evicts LRU slot 3 (key 40)");
        plan.commit_capture(3, 50);
        expect(plan.live_count() == 2 && plan.try_replay(10, 1u) == 0 && plan.try_replay(50, 1u) == 3,
               "MRU key 10 and new key 50 both replay after shrink");
    }

    // Unbounded: max_slots = 0.
    {
        tqllm::GraphCachePolicy pol{};
        pol.max_slots = 0;
        pol.warmup_hits = 0;
        tqllm::GraphCachePlan<int, uint64_t> plan(pol);

        for (int k = 0; k < 24; ++k) {
            expect(warm_and_capture(plan, k, 0u, "unbounded grows slots") == k, "unbounded slot index");
        }
        expect(plan.live_count() == 24 && plan.stats().evictions == 0, "all 24 keys live with 0 evictions");
    }
}

void vram_floor_skips_without_failing() {
    constexpr size_t kFloor = size_t(256) << 20;
    tqllm::GraphCachePolicy pol{};
    pol.max_slots = 4;
    pol.warmup_hits = 1;
    pol.min_free_bytes = kFloor;
    tqllm::GraphCachePlan<int, uint64_t> plan(pol);

    int vram_probes = 0;
    size_t mock_free = kFloor;
    auto probe = [&] {
        ++vram_probes;
        return mock_free;
    };

    auto d = plan.pick_with_vram(1, 0u, true, probe);
    expect(d.action == tqllm::GraphAction::Warmup && vram_probes == 0, "warmup does not probe VRAM");
    plan.record_warmup(1);

    d = plan.pick_with_vram(1, 0u, true, probe);
    expect(d.action == tqllm::GraphAction::Eager && vram_probes == 1 && !plan.is_failed(1) && plan.live_count() == 0,
           "free <= min_free_bytes skips capture cleanly without marking failed");

    mock_free = kFloor + 1u;
    d = plan.pick_with_vram(1, 0u, true, probe);
    expect(d.action == tqllm::GraphAction::Capture && d.slot == 0 && vram_probes == 2,
           "capture proceeds once VRAM exceeds floor, preserving warmup");
    plan.commit_capture(0, 1);

    d = plan.pick_with_vram(1, 0u, true, probe);
    expect(d.action == tqllm::GraphAction::Replay && vram_probes == 2, "replay does not probe VRAM");

    tqllm::SingleSlotPlan<uint64_t, uint64_t> slot;
    expect(slot.pick_with_vram(9u, 0u, pol, true, probe).action == tqllm::GraphAction::Warmup, "single slot warmup");
    slot.record_warmup();
    mock_free = kFloor - 1u;
    d = slot.pick_with_vram(9u, 0u, pol, true, probe);
    expect(d.action == tqllm::GraphAction::Eager && !slot.failed() && !slot.live(),
           "single slot skips under VRAM floor without marking failed");
    mock_free = kFloor + 1024u;
    expect(slot.pick_with_vram(9u, 0u, pol, true, probe).action == tqllm::GraphAction::Capture,
           "single slot captures when VRAM recovers");
}

void oom_retry_clears_cache_preserves_warmups() {
    tqllm::GraphCachePolicy pol{};
    pol.max_slots = 3;
    pol.warmup_hits = 1;
    pol.retry_clear_on_oom = true;
    tqllm::GraphCachePlan<int, uint64_t> plan(pol);

    expect(!plan.should_retry_oom(), "no OOM retry when cache is empty");
    warm_and_capture(plan, 1, 0u, "key 1 capture");
    warm_and_capture(plan, 2, 0u, "key 2 capture");

    expect(plan.pick(3, 0u).action == tqllm::GraphAction::Warmup, "warmup key 3");
    plan.record_warmup(3);
    auto d = plan.pick(3, 0u);
    expect(d.action == tqllm::GraphAction::Capture && d.slot == 2, "key 3 capture slot 2");
    expect(plan.should_retry_oom(), "should_retry_oom true while other slots are live");

    const int retry_slot = plan.clear_for_oom_retry();
    expect(retry_slot == 0 && plan.live_count() == 0 && plan.stats().evictions == 2,
           "clear_for_oom_retry drops live slots and returns slot 0");
    expect(plan.warm_count(3) == 1 && !plan.should_retry_oom(),
           "clear_for_oom_retry preserves warmups and disables second retry");

    plan.commit_capture(retry_slot, 3);
    expect(plan.live_count() == 1 && plan.slot_key(0) == 3, "retry commit marks slot 0 live for key 3");
}

void single_slot_key_change_resets_warmup_and_evicts() {
    tqllm::GraphCachePolicy pol{};
    pol.warmup_hits = 1;
    tqllm::SingleSlotPlan<uint64_t, uint64_t> slot;

    expect(slot.pick(100u, 0u, pol).action == tqllm::GraphAction::Warmup, "key 100 warmup");
    slot.record_warmup();
    expect(slot.pick(100u, 0u, pol).action == tqllm::GraphAction::Capture, "key 100 capture");
    slot.commit_capture(100u);
    expect(slot.pick(100u, 0u, pol).action == tqllm::GraphAction::Replay, "key 100 replay");

    auto d = slot.pick(200u, 0u, pol);
    expect(d.action == tqllm::GraphAction::Warmup && d.evicted && !slot.live() && slot.warm_count() == 0,
           "key change evicts old slot and requires warmup for new key");
    slot.record_warmup();
    d = slot.pick(200u, 0u, pol);
    expect(d.action == tqllm::GraphAction::Capture && !d.evicted, "key 200 captures after warmup");
    slot.commit_capture(200u);
    expect(slot.pick(200u, 0u, pol).action == tqllm::GraphAction::Replay && slot.key() == 200u, "key 200 replays");

    slot.invalidate();
    expect(!slot.would_invalidate(99u), "SingleSlotPlan::invalidate clears bound epoch");
}

void try_replay_is_read_only_on_miss_and_updates_lru_on_hit() {
    tqllm::GraphCachePolicy pol{};
    pol.max_slots = 2;
    pol.warmup_hits = 1;
    pol.disable_on_failure = true;
    tqllm::GraphCachePlan<int, uint64_t> plan(pol);

    expect(plan.try_replay(1, 10u) == -1 && !plan.has_epoch() && !plan.would_invalidate(11u),
           "try_replay on fresh plan returns -1 without binding epoch");

    warm_and_capture(plan, 1, 10u, "key 1 captures at epoch 10");
    expect(plan.has_epoch() && plan.epoch() == 10u, "capture binds epoch");
    expect(plan.pick(2, 10u).action == tqllm::GraphAction::Warmup, "key 2 warmup");
    plan.record_warmup(2);

    // Miss on unknown key or mismatched epoch MUST NOT invalidate live slots, warmups, or stats.
    const auto st0 = plan.stats();
    expect(plan.find_live_slot(99, 10u) == -1 && plan.find_live_slot(1, 11u) == -1,
           "find_live_slot misses unknown key and mismatched epoch");
    expect(plan.try_replay(99, 10u) == -1, "try_replay misses unknown key");
    expect(plan.try_replay(1, 11u) == -1, "try_replay misses mismatched epoch");
    expect(plan.live_count() == 1 && plan.warm_count(2) == 1 &&
               plan.stats().replays == st0.replays && plan.stats().invalidations == st0.invalidations,
           "try_replay miss does not mutate live slots, warmups, or stats");

    // find_live_slot is strictly read-only; record_replay records the hit explicitly.
    expect(plan.find_live_slot(1, 10u) == 0 && plan.stats().replays == st0.replays,
           "find_live_slot returns live slot without mutating replay count");
    plan.record_replay(0);
    expect(plan.stats().replays == st0.replays + 1, "record_replay increments replay count");

    // Hit returns live slot and increments replays.
    expect(plan.try_replay(1, 10u) == 0 && plan.stats().replays == st0.replays + 2,
           "try_replay hit returns live slot and increments replay count");

    // Disabled plan never replays; invalidate(false) keeps disabled, invalidate(true) re-enables and clears epoch.
    plan.record_failure(2);
    expect(plan.disabled() && plan.try_replay(1, 10u) == -1, "disabled plan try_replay returns -1");
    plan.invalidate();
    expect(plan.disabled() && !plan.has_epoch(), "invalidate(false) preserves disabled flag and clears epoch");
    plan.invalidate(/*reenable=*/true);
    expect(!plan.disabled() && !plan.has_epoch(), "invalidate(true) re-enables plan");
    expect(warm_and_capture(plan, 3, 20u, "re-enabled plan captures at new epoch") == 0 &&
               plan.has_epoch() && plan.epoch() == 20u,
           "re-enabled plan warms and captures cleanly at new epoch");

    plan.set_disabled(true);
    expect(plan.disabled() && plan.live_count() == 0 && plan.try_replay(3, 20u) == -1,
           "set_disabled(true) disables plan and drops live slots");
    plan.set_disabled(false);
    expect(!plan.disabled(), "set_disabled(false) re-enables plan");
}

}  // namespace

int main() {
    const struct {
        const char * name;
        void (*run)();
    } cases[] = {
        {"warmup_capture_replay", warmup_capture_replay},
        {"failed_capture_never_marks_slot_live", failed_capture_never_marks_slot_live},
        {"epoch_change_drops_live_and_warmup_state", epoch_change_drops_live_and_warmup_state},
        {"lru_eviction_unbounded_and_max_slots_shrink", lru_eviction_unbounded_and_max_slots_shrink},
        {"vram_floor_skips_without_failing", vram_floor_skips_without_failing},
        {"oom_retry_clears_cache_preserves_warmups", oom_retry_clears_cache_preserves_warmups},
        {"single_slot_key_change_resets_warmup_and_evicts", single_slot_key_change_resets_warmup_and_evicts},
        {"try_replay_is_read_only_on_miss_and_updates_lru_on_hit", try_replay_is_read_only_on_miss_and_updates_lru_on_hit},
    };
    int failed = 0;
    for (const auto & c : cases) {
        g_case_failures = 0;
        try {
            c.run();
        } catch (const std::exception & e) {
            std::fprintf(stderr, "    exception: %s\n", e.what());
            ++g_case_failures;
        }
        if (g_case_failures == 0) {
            std::printf("PASS %s\n", c.name);
        } else {
            std::printf("FAIL %s: %d check(s) failed\n", c.name, g_case_failures);
            ++failed;
        }
    }
    if (failed) return 1;
    std::puts("graph_runner_plan: ok");
    return 0;
}
