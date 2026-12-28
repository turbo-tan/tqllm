// W-TinyLFU admission window and widened Main LRU-tail victim sampling tests for HostTierIndex / HostExpertTier.
#include "host_expert_tier.hpp"
#include <atomic>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using tqllm::HostExpertTier;
using tqllm::HostTierIndex;

void require(bool ok, const std::string & why) {
    if (!ok) throw std::runtime_error(why);
}

void wtinylfu_admission_window_and_duels() {
    // Capacity 20 -> 10% window (2 blocks): bursts hit on 2nd use and promote into Main; 1-shot scans stay out of Main.
    HostTierIndex idx(1, 96, 20);
    idx.set_frequency_admission(true);
    require(idx.window_capacity() == 2 && idx.window_size() == 0, "WT1: 10% window capacity for active>=20");
    for (int e = 0; e < 20; ++e) {
        const int b = idx.try_take_admit(0, e, {});
        require(b >= 0 && !idx.in_window(b), "WT1: free warmup blocks admit to Main");
        idx.credit(0, e, e < 2 ? 1 : (e < 4 ? 2 : 6));
    }
    idx.unpin_all();
    idx.complete(idx.mark() + 1);

    const uint64_t ev0 = idx.stats().evictions;
    for (int e : {30, 31}) {
        require(idx.find_cpu(0, e) < 0, "WT1: initial cold miss");
        const int b = idx.try_take_admit(0, e, {}, /*for_cpu=*/true);
        require(b >= 0 && idx.in_window(b), "WT1: cold miss enters window");
        idx.unpin_all();
    }
    require(idx.window_size() == 2 && idx.peek(0, 0) < 0 && idx.peek(0, 1) < 0 && idx.stats().evictions == ev0 + 2,
            "WT1: window carved from coldest Main with exact eviction count");
    require(idx.find_cpu(0, 30) >= 0 && idx.in_window(idx.peek(0, 30)) && idx.frequency(0, 30) == 2,
            "WT1: repeat access hits inside window without storage re-read");

    // 1-shot scan {40..47}: 30 (freq=2) promotes against e=2 (freq=2) -> evicts e=2; 31 (freq=1) loses duel in place.
    const uint64_t ev_pre_scan = idx.stats().evictions;
    for (int e = 40; e < 48; ++e) {
        require(idx.find_cpu(0, e) < 0, "WT1: scan miss");
        const int b = idx.try_take_admit(0, e, {}, /*for_cpu=*/true);
        require(b >= 0 && idx.in_window(b), "WT1: scan absorbed in window");
        idx.unpin_all();
    }
    require(idx.stats().evictions == ev_pre_scan + 8, "WT1: each full-window admission accounts for exactly 1 eviction");
    require(idx.peek(0, 30) >= 0 && !idx.in_window(idx.peek(0, 30)) && idx.peek(0, 2) < 0 && idx.peek(0, 3) >= 0,
            "WT1: burst 30 promoted into Main replacing coldest Main e=2 while preserving e=3");
    require(idx.peek(0, 31) < 0, "WT1: 1-shot 31 evicted from window");
    for (int e = 4; e < 20; ++e) {
        require(idx.peek(0, e) >= 0 && !idx.in_window(idx.peek(0, e)), "WT1: hot Main immune to scan");
    }

    // Warm window block losing to strictly hotter Main (wf=2 < mf=6 after e=3 is warmed): evicted from window in place.
    idx.credit(0, 3, 4);   // e=3 now freq=6
    idx.credit(0, 30, 4);  // e=30 now freq=6
    require(idx.find_cpu(0, 46) >= 0 && idx.frequency(0, 46) == 2 && idx.in_window(idx.peek(0, 46)),
            "WT1: warm window victim 46 to freq=2");
    require(idx.find_cpu(0, 47) >= 0 && idx.in_window(idx.peek(0, 47)), "WT1: refresh 47 so 46 is win_lru");
    require(idx.find_cpu(0, 48) < 0 && idx.try_take_admit(0, 48, {}, /*for_cpu=*/true) >= 0, "WT1: admit 48");
    idx.unpin_all();
    require(idx.peek(0, 46) < 0, "WT1: wf=2 loses duel against mf=6 Main and exits window without Main eviction");
    for (int e = 3; e < 20; ++e) require(idx.peek(0, e) >= 0, "WT1: Main residents untouched when wf < mf");

    // allow_window=false bypasses 1-shot cold miss without touching window.
    require(idx.find_cpu(0, 50) < 0 && idx.try_take_admit(0, 50, {}, /*for_cpu=*/true, /*allow_window=*/false) < 0,
            "WT1: allow_window=false bypasses 1-shot scan without touching window");

    // release() moves window block to Main releasable tail; reclaiming while win_size < wcap refills window.
    require(idx.peek(0, 48) >= 0 && idx.in_window(idx.peek(0, 48)), "WT1: 48 resident in window before release");
    idx.release(0, 48);
    require(idx.window_size() == 1 && !idx.in_window(idx.peek(0, 48)) && idx.releasable() == 1,
            "WT1: release moves window block to Main releasable tail");
    idx.complete(idx.mark() + 1);
    const int b_rec = idx.try_take_admit(0, 51, {}, /*for_cpu=*/true);
    require(b_rec >= 0 && idx.in_window(b_rec) && idx.window_size() == 2 && idx.releasable() == 0,
            "WT1: reclaiming released block while win_size < wcap refills window");
    idx.unpin_all();

    // Reclaiming a released Main block while window is already full admits into Main (does not overflow window).
    idx.release(0, 4);
    idx.complete(idx.mark() + 1);
    const int b_rec_main = idx.try_take_admit(0, 52, {}, /*for_cpu=*/true);
    require(b_rec_main >= 0 && !idx.in_window(b_rec_main) && idx.window_size() == 2 && idx.releasable() == 0,
            "WT1: reclaiming released block when window full admits into Main without overflowing window");
    idx.unpin_all();

    // drop() cleanly unlinks a window block.
    const int b_drop = idx.peek(0, 51);
    require(b_drop >= 0 && idx.in_window(b_drop), "WT1: 51 in window before drop");
    idx.drop(b_drop);
    require(idx.window_size() == 1 && idx.peek(0, 51) < 0, "WT1: drop cleanly unlinks window block");

    // Disabling frequency admission drains remaining window block into Main.
    idx.set_frequency_admission(false);
    require(idx.window_size() == 0 && idx.window_capacity() == 0 && idx.resident() == 19,
            "WT1: disabling frequency admission drains window into Main");

    // Duel edge case: wf == 1 beats mf == 0 (uncredited/aged-to-0 Main victim) and promotes into Main.
    HostTierIndex idx0(1, 64, 20);
    idx0.set_frequency_admission(true);
    for (int e = 0; e < 20; ++e) {
        const int b = idx0.try_take_admit(0, e, {});
        require(b >= 0 && !idx0.in_window(b), "WT1b: warmup");
        if (e >= 3) idx0.credit(0, e, 5);  // e=0,1,2 stay at freq == 0
    }
    idx0.unpin_all();
    idx0.complete(idx0.mark() + 1);
    for (int e : {30, 31}) {
        require(idx0.find_cpu(0, e) < 0 && idx0.try_take_admit(0, e, {}, true) >= 0, "WT1b: fill window");
        idx0.unpin_all();
    }
    require(idx0.peek(0, 0) < 0 && idx0.peek(0, 1) < 0 && idx0.peek(0, 2) >= 0 && idx0.frequency(0, 2) == 0,
            "WT1b: e=2 remains at freq=0 in Main");
    require(idx0.find_cpu(0, 32) < 0 && idx0.try_take_admit(0, 32, {}, true) >= 0, "WT1b: duel wf=1 vs mf=0");
    idx0.unpin_all();
    require(idx0.peek(0, 30) >= 0 && !idx0.in_window(idx0.peek(0, 30)) && idx0.peek(0, 2) < 0,
            "WT1b: wf=1 promotes into Main when Main victim has mf=0");

    // Duel edge case: mv < 0 (all Main pinned) evicts safe window block in place without touching Main.
    for (int b = 0; b < 20; ++b) {
        if (!idx0.in_window(b)) idx0.pin(b);
    }
    require(idx0.find_cpu(0, 33) < 0 && idx0.try_take_admit(0, 33, {}, true) >= 0,
            "WT1b: when all Main pinned (mv<0), safe window block is evicted in place");
    idx0.unpin_all();
    require(idx0.peek(0, 31) < 0 && idx0.peek(0, 33) >= 0 && idx0.in_window(idx0.peek(0, 33)),
            "WT1b: evicted win_lru 31 and kept Main intact");
}

void wtinylfu_retire_and_shrink() {
    // Capacity 30 -> wcap=3: verify proportional shrink (30->20), retiring an in_win block, and full drain (<20).
    HostTierIndex idx(1, 96, 30);
    idx.set_frequency_admission(true);
    require(idx.window_capacity() == 3, "WT2: active=30 gives wcap=3");
    for (int e = 0; e < 30; ++e) {
        require(idx.try_take_admit(0, e, {}) >= 0, "WT2: fill Main");
        idx.credit(0, e, 4);
    }
    idx.unpin_all();
    idx.complete(idx.mark() + 1);
    for (int e : {40, 41, 42}) {
        require(idx.find_cpu(0, e) < 0 && idx.try_take_admit(0, e, {}, true) >= 0, "WT2: fill 3-slot window");
        idx.unpin_all();
    }
    require(idx.window_size() == 3, "WT2: window full at 3");

    // Retire 10 non-window blocks -> active=20, wcap=2; oldest window block (40) drains into Main (stays resident).
    std::vector<int> ret10;
    for (int b = 0; b < 30 && int(ret10.size()) < 10; ++b) {
        if (!idx.in_window(b)) ret10.push_back(b);
    }
    idx.retire(ret10);
    require(idx.active() == 20 && idx.window_capacity() == 2 && idx.window_size() == 2,
            "WT2: retire shrinks window proportionally from 3 to 2");
    require(idx.peek(0, 40) >= 0 && !idx.in_window(idx.peek(0, 40)),
            "WT2: oldest window block 40 drained to Main on proportional retire");
    require(idx.in_window(idx.peek(0, 41)) && idx.in_window(idx.peek(0, 42)),
            "WT2: newer window blocks 41, 42 remain in window");

    // Retire a block currently in_window (41) -> active=19 < kWinMinActive -> wcap=0, remaining 42 drains to Main.
    const int b41 = idx.peek(0, 41);
    require(b41 >= 0 && idx.in_window(b41), "WT2: 41 in window before retire");
    idx.retire({b41});
    require(idx.active() == 19 && idx.window_capacity() == 0 && idx.window_size() == 0,
            "WT2: retiring in-window block below kWinMinActive drains remaining window to 0");
    require(idx.peek(0, 41) < 0 && idx.peek(0, 42) >= 0 && !idx.in_window(idx.peek(0, 42)),
            "WT2: retired window block dropped and remaining window block 42 preserved in Main");
}

void wtinylfu_fence_and_pinned_fallback() {
    HostTierIndex idx(1, 96, 20);
    idx.set_frequency_admission(true);
    for (int e = 0; e < 20; ++e) {
        require(idx.try_take_admit(0, e, {}) >= 0, "WT3: fill Main");
        idx.credit(0, e, e < 5 ? 1 : 6);
    }
    idx.unpin_all();
    idx.complete(idx.mark() + 1);

    // Populate window via GPU path (for_cpu=false) so window blocks carry GPU epoch `used = epoch_`.
    const int bw0 = idx.try_take_admit(0, 30, {}, /*for_cpu=*/false);
    const int bw1 = idx.try_take_admit(0, 31, {}, /*for_cpu=*/false);
    require(bw0 >= 0 && bw1 >= 0 && idx.in_window(bw0) && idx.in_window(bw1), "WT3: GPU-epoch window fill");
    // touch() via find() preserves window membership and advances used epoch.
    require(idx.find(0, 30) == bw0 && idx.in_window(bw0), "WT3: find() touch preserves window membership");
    idx.unpin_all();
    (void)idx.mark();  // prior epoch not completed -> both window blocks are unsafe!

    // 1) for_cpu=false with prior-epoch unsafe window and null fence -> throws std::logic_error.
    bool threw = false;
    try {
        (void)idx.try_take_admit(0, 32, {}, /*for_cpu=*/false);
    } catch (const std::logic_error &) {
        threw = true;
    }
    require(threw, "WT3: for_cpu=false throws when prior-epoch window needs a fence and none given");

    // 2) for_cpu=false with fence -> fences once and admits into window.
    int fences = 0;
    const int bw2 = idx.try_take_admit(0, 32, [&] { ++fences; }, /*for_cpu=*/false);
    require(bw2 >= 0 && idx.in_window(bw2) && fences == 1 && idx.stats().fences == 1,
            "WT3: for_cpu=false fences once to reclaim prior-epoch window block");
    idx.unpin_all();
    idx.complete(idx.mark() + 1);

    // 3) Pin EVERY window block while Main has unpinned cold blocks (e=2,3,4 at freq=1):
    //    - for_cpu=false with null fence on 1-shot miss must NOT throw/fence; falls through to Main and bypasses.
    //    - for_cpu=true on hot candidate (freq=8) falls through to Main and admits into Main without fencing.
    for (int b = 0; b < 20; ++b) {
        if (idx.in_window(b)) idx.pin(b);
    }
    const uint64_t byp0 = idx.stats().bypassed;
    const int r_cold = idx.try_take_admit(0, 33, {}, /*for_cpu=*/false);
    require(r_cold < 0 && idx.stats().fences == 1 && idx.stats().bypassed == byp0 + 1,
            "WT3: fully pinned window falls through to Main without spurious throw/fence and bypasses 1-shot");
    idx.credit(0, 34, 8);
    const int r_hot = idx.try_take_admit(0, 34, {}, /*for_cpu=*/true);
    require(r_hot >= 0 && !idx.in_window(r_hot) && idx.stats().fences == 1,
            "WT3: fully pinned window lets hot candidate fall through to Main without fencing");
    idx.unpin_all();
    idx.complete(idx.mark() + 1);

    // 4) Pin all Main blocks while window has an unpinned safe block:
    //    - allow_window=false with for_cpu=false and null fence must NOT throw/fence (returns -1, refused++).
    //    - take() falls back through take_safe() -> pick_win_victim_safe() and evicts the window block.
    for (int b = 0; b < 20; ++b) {
        if (!idx.in_window(b)) idx.pin(b);
    }
    const uint64_t ref0 = idx.stats().refused;
    const int r_nowin = idx.try_take_admit(0, 35, {}, /*for_cpu=*/false, /*allow_window=*/false);
    require(r_nowin < 0 && idx.stats().fences == 1 && idx.stats().refused == ref0 + 1,
            "WT3: allow_window=false with pinned Main does not fence/throw due to unpinned window block");
    const int b_take = idx.take(0, 36, {});
    require(b_take >= 0 && !idx.in_window(b_take) && idx.window_size() == 1,
            "WT3: take_safe() falls back to pick_win_victim_safe() when all Main blocks are pinned");
    idx.unpin_all();
    idx.complete(idx.mark() + 1);

    // 5) With win_size == 1 < wcap and all Main pinned (while remaining window block is unpinned),
    //    for_cpu=false with null fence must NOT throw/fence.
    for (int b = 0; b < 20; ++b) {
        if (!idx.in_window(b)) idx.pin(b);
    }
    const uint64_t ref1 = idx.stats().refused;
    const int r_half = idx.try_take_admit(0, 37, {}, /*for_cpu=*/false, /*allow_window=*/true);
    require(r_half < 0 && idx.stats().fences == 1 && idx.stats().refused == ref1 + 1,
            "WT3: win_size<wcap with pinned Main does not fence/throw due to unpinned window block");

    // 6) Remaining window block unfenced in prior epoch -> take() finds it via any_unpinned(win_lru_) and fences.
    int w_rem = -1;
    for (int b = 0; b < 20; ++b) if (idx.in_window(b)) w_rem = b;
    require(w_rem >= 0, "WT3: one window block remains");
    idx.touch(w_rem);
    (void)idx.mark();  // prior epoch not completed
    const int b_take_f = idx.take(0, 38, [&] { ++fences; });
    require(b_take_f == w_rem && fences == 2 && idx.window_size() == 0,
            "WT3: take() fences prior-epoch window block via any_unpinned() when all Main pinned");
    idx.unpin_all();
}

void wtinylfu_widened_sample_and_f0_early_exit() {
    // 1) active=240 -> sample_limit=60 > old fixed 48: cold block at LRU index 50 must be found behind 50 hot blocks.
    HostTierIndex idx(1, 300, 240);
    idx.set_frequency_admission(true);
    for (int e = 0; e < 240; ++e) {
        require(idx.try_take_admit(0, e, {}) >= 0, "WT4: fill 240");
        idx.credit(0, e, e == 50 ? 1 : 10);
    }
    idx.unpin_all();
    idx.complete(idx.mark() + 1);
    idx.credit(0, 250, 5);
    const int b = idx.try_take_admit(0, 250, {}, /*for_cpu=*/true, /*allow_window=*/false);
    require(b >= 0 && idx.peek(0, 50) < 0 && idx.peek(0, 0) >= 0,
            "WT4: widened LRU-tail sample (60 > 48) finds cold block at index 50");

    // 2) Multi-layer f==0 early-exit must NOT stop on a layer at/below floor; must pick above-floor f==0 block.
    HostTierIndex ml(2, 64, 24);  // 2 active layers -> floor = max(1, 24/(2*2)) = 6
    ml.set_frequency_admission(true);
    // Insert layer 1 (6 blocks, exactly at floor, freq=0) first at LRU head, then layer 0 (18 blocks, above floor):
    // e=0 on L0 has freq=1, e=1 on L0 has freq=0, rest freq=5.
    for (int e = 0; e < 6; ++e) require(ml.try_take_admit(1, e, {}) >= 0, "WT4: L1 floor fill");
    for (int e = 0; e < 18; ++e) {
        require(ml.try_take_admit(0, e, {}) >= 0, "WT4: L0 fill");
        if (e == 0) ml.credit(0, e, 1);
        else if (e >= 2) ml.credit(0, e, 5);
    }
    ml.unpin_all();
    ml.complete(ml.mark() + 1);
    ml.credit(0, 40, 3);
    const int bm = ml.try_take_admit(0, 40, {}, /*for_cpu=*/true, /*allow_window=*/false);
    require(bm >= 0 && ml.peek(0, 1) < 0 && ml.peek(0, 0) >= 0 && ml.layer_resident(1) == 6,
            "WT4: f==0 early-exit ignores below-floor L1 and picks above-floor L0 freq=0 victim");
}

void wtinylfu_host_expert_tier_cpu_lane_decode() {
    // End-to-end HostExpertTier::begin_cpu_lane_fetch with active=20 (wcap=2) verifying Window freq exemption.
    constexpr size_t kBlk = 4096;
    const std::vector<size_t> sizes{kBlk};
    std::vector<char> mem(20 * kBlk, 0);
    std::atomic<int> loads{0};
    HostExpertTier tier(1, 64, sizes, mem.data(), mem.size(),
                        [&](int, int e, char * dst) {
                            loads.fetch_add(1, std::memory_order_relaxed);
                            std::memset(dst, char((e & 0x7F) + 1), kBlk);
                        },
                        2);
    tier.set_frequency_admission(true);

    // 1) Warm 20 free blocks via decode -> admit to Main -> floored to freq >= 4.
    {
        std::vector<int> init(20);
        for (int e = 0; e < 20; ++e) init[size_t(e)] = e;
        HostExpertTier::CpuLaneFetch f{};
        tier.begin_cpu_lane_fetch(0, init, [] {}, f, /*is_decode=*/true);
        tier.finish_cpu_lane_fetch(f);
        tier.unpin_all();
        tier.complete(tier.mark() + 1);
    }
    for (int e = 0; e < 20; ++e) {
        require(tier.peek(0, e) >= 0 && tier.frequency(0, e) >= 4, "WT5: Main warmup decode blocks floored to 4");
    }

    // 2) Cold decode miss e=30 enters Window: must stay at natural freq==1 (NOT floored to 4!).
    const int loads0 = loads.load();
    {
        HostExpertTier::CpuLaneFetch f{};
        tier.begin_cpu_lane_fetch(0, {30}, [] {}, f, /*is_decode=*/true);
        tier.finish_cpu_lane_fetch(f);
        tier.unpin_all();
    }
    require(tier.peek(0, 30) >= 0 && tier.frequency(0, 30) == 1 && loads.load() == loads0 + 1,
            "WT5: decode cold miss into Window stays at freq=1 (not floored to 4)");

    // 3) Repeat decode access on e=30 hits inside Window (0 storage reads) and stays at natural freq==2 (not 4).
    {
        HostExpertTier::CpuLaneFetch f{};
        tier.begin_cpu_lane_fetch(0, {30}, [] {}, f, /*is_decode=*/true);
        tier.finish_cpu_lane_fetch(f);
        require(f.ptrs[0] != nullptr && f.ptrs[0][0] == char((30 & 0x7F) + 1), "WT5: Window hit bytes valid");
        tier.unpin_all();
    }
    require(tier.frequency(0, 30) == 2 && loads.load() == loads0 + 1,
            "WT5: decode hit inside Window serves from RAM and increments freq 1->2 without flooring to 4");

    // 4) Prefill scan (is_decode=false) on 1-shot cold miss e=50 bypasses to scratch without entering Window.
    {
        HostExpertTier::CpuLaneFetch f{};
        tier.begin_cpu_lane_fetch(0, {50}, [] {}, f, /*is_decode=*/false);
        tier.finish_cpu_lane_fetch(f);
        tier.unpin_all();
    }
    require(tier.peek(0, 50) < 0 && tier.peek(0, 30) >= 0,
            "WT5: prefill is_decode=false bypasses cold miss without disturbing Window");

    // 5) Two more decode hits on e=30 bring it to freq=4, then two new misses (31, 32) push 30 into Main
    //    (winning duel wf=4 >= mf=4); once in Main, e=30 survives subsequent 1-shot scans and stays freq>=4.
    for (int rep = 0; rep < 2; ++rep) {
        HostExpertTier::CpuLaneFetch f{};
        tier.begin_cpu_lane_fetch(0, {30}, [] {}, f, /*is_decode=*/true);
        tier.finish_cpu_lane_fetch(f);
        tier.unpin_all();
    }
    require(tier.frequency(0, 30) == 4, "WT5: 4 decode hits in Window reach freq=4 naturally");
    for (int e : {31, 32, 33, 34}) {
        HostExpertTier::CpuLaneFetch f{};
        tier.begin_cpu_lane_fetch(0, {e}, [] {}, f, /*is_decode=*/true);
        tier.finish_cpu_lane_fetch(f);
        tier.unpin_all();
    }
    require(tier.peek(0, 30) >= 0 && tier.peek(0, 31) < 0 && tier.peek(0, 32) < 0,
            "WT5: burst e=30 promoted to Main and survives 1-shot scans while 1-shots 31,32 exit Window");
}

void wtinylfu_dead_corpse_reclamation() {
    // 1) Direct Main TinyLFU (allow_window=false): a freshly accessed 1-shot miss (cand_f == 1)
    //    reclaims a completely decayed corpse (vic_f == 0), but still bypasses live victims (vic_f >= 1).
    HostTierIndex idx(1, 64, 16);
    idx.set_frequency_admission(true);
    for (int e = 0; e < 16; ++e) {
        require(idx.try_take_admit(0, e, {}) >= 0, "WT6: fill Main");
        if (e >= 2) idx.credit(0, e, 5);  // e=0,1 stay decayed at freq == 0
    }
    idx.unpin_all();
    idx.complete(idx.mark() + 1);
    require(idx.find_cpu(0, 30) < 0 && idx.frequency(0, 30) == 1, "WT6: 1-shot miss increments cand_f to 1");
    const int b0 = idx.try_take_admit(0, 30, {}, /*for_cpu=*/true, /*allow_window=*/false);
    require(b0 >= 0 && idx.peek(0, 30) == b0 && idx.peek(0, 0) < 0,
            "WT6: direct Main fallback lets cand_f=1 reclaim vic_f=0 corpse e=0");
    idx.unpin_all();

    // 2) try_take_demote: a low-frequency demoted expert (hint_freq == 1) reclaims remaining vic_f == 0 corpse e=1,
    //    and once all Main residents are live (vic_f >= 1), both paths bypass cand_f == 1.
    const int bd = idx.try_take_demote(0, 31, {}, /*hint_freq=*/1);
    require(bd >= 0 && idx.peek(0, 31) == bd && idx.peek(0, 1) < 0,
            "WT6: try_take_demote lets cand_f=1 reclaim vic_f=0 corpse e=1");
    idx.unpin_all();
    idx.complete(idx.mark() + 1);
    // Every resident now has freq >= 1 (e=30,31 have freq=1; e=2..15 have freq=5).
    require(idx.find_cpu(0, 32) < 0 && idx.frequency(0, 32) == 1, "WT6: 1-shot miss 32 has cand_f=1");
    require(idx.try_take_admit(0, 32, {}, /*for_cpu=*/true, /*allow_window=*/false) < 0,
            "WT6: direct Main fallback still bypasses cand_f=1 against live vic_f=1");
    require(idx.try_take_demote(0, 33, {}, /*hint_freq=*/1) < 0,
            "WT6: try_take_demote still bypasses cand_f=1 against live vic_f=1");
}

}  // namespace

void run_host_expert_tier_wtinylfu_tests() {
    wtinylfu_admission_window_and_duels();
    wtinylfu_retire_and_shrink();
    wtinylfu_fence_and_pinned_fallback();
    wtinylfu_widened_sample_and_f0_early_exit();
    wtinylfu_host_expert_tier_cpu_lane_decode();
    wtinylfu_dead_corpse_reclamation();
}
