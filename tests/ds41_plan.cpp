// Pure CPU tests for DeepSeek-V4.1 VRAM budget, bank borrowing, and hot-preserving prefill lot planning.
#include "bank_loans.hpp"
#include "ds41_plan.hpp"
#include "ds41_plan_host_tier_tests.hpp"
#include "ds41_swa_points.hpp"
#include "expert_heat_policy.hpp"
#include "layer_split.hpp"
#include "spec_depth_policy.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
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

// #294: rows of recent prompt ends survive a reply longer than the SWA ring.
void test_swa_points() {
    using tqllm::Ds41SwaPoints;
    const uint32_t win = 128;
    Ds41SwaPoints s;
    check(!s.find(500, win), "no save point, nothing to restore");
    s.add(838, 1000);
    check(s.find(1000, win) && s.find(970, win), "a point covers its end and a little before it");
    check(!s.find(964, win) && !s.find(1001, win), "a point does not cover a window it lacks rows for");
    s.truncate(980);
    check(s.find(980, win) && !s.find(981, win), "a rewind clips the rows of dropped tokens");
    s.truncate(838);
    check(s.points().empty(), "a rewind before a point drops it");
    s.add(0, 60);
    check(s.find(60, win) && s.find(20, win), "a prompt shorter than the window is covered from the start");
    s.clear();
    for (uint32_t end = 1000; end <= 40000; end += 1000) {
        s.add(end - 162, end);
        std::set<int> slots;
        uint32_t last = 0;
        bool ascending = true;
        for (const auto & p : s.points()) { slots.insert(p.slot); ascending &= p.end > last; last = p.end; }
        check(int(s.points().size()) <= Ds41SwaPoints::kMax && slots.size() == s.points().size() && ascending &&
                  *slots.rbegin() < Ds41SwaPoints::kMax && last == end, "points stay ordered with one buffer each");
    }
    check(s.points().front().end == 1000 && s.find(40000, win), "a full set keeps the first and the newest turn");
    uint32_t gap = 0;
    for (size_t i = 1; i < s.points().size(); ++i) gap = std::max(gap, s.points()[i].end - s.points()[i - 1].end);
    check(gap <= 16000, "a full set stays spread over the conversation");
}

void test_budget_and_window() {
    using namespace tqllm;
    constexpr size_t MiB = size_t(1) << 20;
    constexpr size_t GiB = size_t(1) << 30;

    // 24 GB GPU after dense weights + KV: ~19 GiB free, 768 MiB keep_free, 9 MiB padding, 1 GiB min_bank.
    const auto d = ds41_choose_expert_budget(19 * GiB, 768 * MiB, 9 * MiB, 1 * GiB, 0);
    check(d.fits, "24 GB rank fits expert budget");
    check(d.reserve == 768 * MiB + 9 * MiB, "decode reserve uses keep_free + padding (no permanent prefill holdback)");
    check(d.budget == 19 * GiB - (768 * MiB + 9 * MiB), "extra VRAM goes into decode expert slots");

    // Small keep_free floors at kDs41MinDecodeReserve (384 MiB).
    const auto d_low = ds41_choose_expert_budget(4 * GiB, 64 * MiB, 4 * MiB, 512 * MiB, 0);
    check(d_low.fits && d_low.reserve == kDs41MinDecodeReserve + 4 * MiB, "decode reserve floors at 384 MiB + padding");

    // Insufficient VRAM fails cleanly.
    const auto d_oom = ds41_choose_expert_budget(1 * GiB, 768 * MiB, 4 * MiB, 512 * MiB, 0);
    check(!d_oom.fits, "budget below min_bank reports !fits");

    // Borrowable bytes across 20 layers of 850 MiB each (temp bank ~240 MiB): lends up to 10 layers.
    const std::vector<size_t> bank_b(20, 850 * MiB);
    const size_t borrowable = ds41_borrowable_bank_bytes(bank_b, 240 * MiB);
    check(borrowable == 10 * 850 * MiB - 240 * MiB, "borrowable bytes allow up to half of banks minus temp bank");

    // Prefill window reaches full 4096 when borrowable headroom covers it.
    Ds41WorkShape shape;
    shape.hidden = 5120;
    shape.hc_mult = 4;
    shape.ff_exp = 2304;
    shape.top_k = 6;
    shape.n_experts = 384;
    shape.head_dim = 512;
    shape.n_heads = 32;
    shape.q_lora_rank = 1536;
    shape.o_groups = 4;
    shape.o_lora_rank = 512;
    shape.indexer_heads = 64;
    shape.indexer_top_k = 2048;
    shape.block_stride = 256;
    shape.max_slots = 128;
    const int win = ds41_choose_prefill_window(borrowable, 4096, 64, [&](int w) {
        return ds41_prefill_work_bytes(shape, w, 64 * MiB, 32 * MiB);
    });
    check(win == 4096, "prefill window reaches 4096 with bank borrowing");

    // Tight headroom picks a smaller multiple of chunk, or 0 below 2*chunk.
    const int tiny = ds41_choose_prefill_window(1 * MiB, 4096, 64, [&](int w) {
        return ds41_prefill_work_bytes(shape, w, 64 * MiB, 32 * MiB);
    });
    check(tiny == 0, "tiny headroom disables layer-major prefill");
}

void test_candidate_stride() {
    using namespace tqllm;
    const auto stride = ds41_prefill_candidate_stride;  // maximum, block size, absolute exclusive end
    check(!stride(0, 8, 129) && !stride(96, 0, 129) && !stride(96, -1, 129) && !stride(96, 2, 0),
          "disabled or empty requests have no candidate mask");
    check(stride(96, 2, 1) == 1 && stride(96, 2, 128) == 64 && stride(96, 2, 129) == 65 &&
          stride(96, 2, 5 + 130) == 68 && stride(96, 2, 191) == 96, "absolute end, including partial blocks");
    // No ratio-1 layers: 191 positions -> 95 compressed rows -> at most 48 blocks.
    check(stride(48, 2, 95) == 48 && stride(48, 2, 129) == 48 && stride(48, 2, 191) == 48,
          "all ratio-2 sources clamp to the engine maximum");
    check(stride(96, 2, SIZE_MAX) == 96 && stride(96, INT32_MAX, 191) == 1,
          "ceiling and clamp do not overflow or narrow early");
    Ds41WorkShape shape;
    shape.block_stride = 51200;
    const auto full = ds41_prefill_work_bytes(shape, 4096, 0, 0);
    shape.block_stride = stride(51200, 8, 7918);
    check(shape.block_stride == 990 && full - ds41_prefill_work_bytes(shape, 4096, 0, 0) == 205660160,
          "only one byte per unused candidate block per window row is saved");
    check(stride(51200, 8, 409600) == 51200, "full context retains the planning stride");
    check(ds41_alloc_candidate_stride(51200, 0) == 0 && ds41_alloc_candidate_stride(51200, 1) == 64 &&
          ds41_alloc_candidate_stride(51200, 64) == 64 && ds41_alloc_candidate_stride(51200, 65) == 128 &&
          ds41_alloc_candidate_stride(51200, 990) == 1024 && ds41_alloc_candidate_stride(51200, 51200) == 51200 &&
          ds41_alloc_candidate_stride(40, 10) == 40,
          "geometric candidate stride allocation avoids per-turn reallocations and clamps to maximum");
    Ds41WorkShape shared_a, shared_b;
    shared_a.hidden = shared_b.hidden = 5120;
    shared_a.top_k = shared_b.top_k = 6;
    shared_a.head_dim = shared_b.head_dim = 512;
    shared_a.n_heads = 64;
    shared_a.o_groups = shared_b.o_groups = 8;
    shared_a.o_lora_rank = 512;
    shared_b.o_lora_rank = 0;
    shared_b.n_heads = 0;
    check(kDs41PlanAttnChunk == 960, "prefill attn chunk fits 2x q/attended inside down_b");
    // At w=4096, 2*960*64*512*4 == 240 MiB == down_b, and o_mid+group_in+group_out (31.9 MiB) alias inside q (120 MiB).
    check(ds41_prefill_work_bytes(shared_a, 4096, 0, 0) == ds41_prefill_work_bytes(shared_b, 4096, 0, 0),
          "q, attended, o_mid, group_in and group_out add zero bytes beyond down_b at w=4096");
}

void test_unbuilt_borrow_selection() {
    using namespace tqllm;
    const std::vector<size_t> planned{100, 100, 100, 100, 100};
    const std::vector<uint8_t> built{1, 1, 0, 0, 0};
    const auto picked = ds41_select_unbuilt_borrow(planned, built, 180);
    check(picked.size() == 2 && picked[0] == 4 && picked[1] == 3,
          "cold-start borrow selects unbuilt layers from highest layer downward");
}

void test_hot_preserving_prefill_lots() {
    using namespace tqllm;
    // 20 experts, bank has 8 slots. Experts 0..7 are currently resident.
    // Prompt tail (asg >= 100) hits experts 0..3 (resident) and 16..19 (missed) heavily.
    // Cold misses are 8..15 (only hit early in prompt).
    const int E = 20, slots_bank = 8, batch_cap = 1024;
    std::vector<std::vector<int>> buckets(static_cast<size_t>(E));
    for (int e = 0; e < 4; ++e) buckets[size_t(e)] = {10, 110, 120, 130};   // hot resident
    for (int e = 4; e < 8; ++e) buckets[size_t(e)] = {12};                  // cold resident
    for (int e = 8; e < 16; ++e) buckets[size_t(e)] = {20, 21};             // cold misses
    for (int e = 16; e < 20; ++e) buckets[size_t(e)] = {105, 115, 125};     // hot misses (prompt tail)

    std::vector<uint8_t> res(size_t(E), 0);
    for (int e = 0; e < 8; ++e) res[size_t(e)] = 1;

    const auto plan = ds41_plan_prefill_lots(buckets, 100, res, slots_bank, batch_cap, /*borrowed=*/false);
    check(!plan.lots.empty(), "non-borrowed plan emits lots");
    check(plan.tail_hot.size() == 8, "tail_hot tracks top slots_bank experts");
    // Every active expert appears exactly once across all lots.
    std::set<int> seen;
    for (const auto &lot : plan.lots) {
        check(int(lot.size()) <= slots_bank, "lot never exceeds bank slots");
        for (int e : lot) check(seen.insert(e).second, "each active expert scheduled exactly once");
    }
    check(int(seen.size()) == E, "all active experts scheduled");
    // First lot is resident experts (zero misses); last lot contains the hot prompt-tail misses (16..19).
    for (int e : plan.lots.front()) check(res[size_t(e)] == 1, "first lot runs resident experts");
    const auto &last = plan.lots.back();
    for (int e = 16; e < 20; ++e)
        check(std::find(last.begin(), last.end(), e) != last.end(), "hot prompt-tail misses land in final lot");
    // Cold-miss lots are capped below slots_bank so hot resident experts (0..3) are never evicted.
    for (size_t i = 1; i + 1 < plan.lots.size(); ++i)
        check(int(plan.lots[i].size()) <= slots_bank - 4, "cold-miss lots leave room for hot resident set");

    // Borrowed layer respects temp_slots cap, records tail_hot, and marks non-tail_hot lots as cold scans.
    const auto bplan = ds41_plan_prefill_lots(buckets, 100, res, slots_bank, batch_cap, /*borrowed=*/true, /*temp_slots=*/4);
    check(!bplan.lots.empty() && bplan.is_cold_lot.size() == bplan.lots.size(), "borrowed plan emits lots and flags");
    for (const auto &lot : bplan.lots) check(int(lot.size()) <= 4, "borrowed lot respects temp_slots");
    check(bplan.tail_hot.size() == 8, "borrowed plan records tail_hot for refill");
    check(bplan.is_cold_lot.front() == 1 && bplan.is_cold_lot.back() == 0,
          "borrowed plan marks cold non-tail_hot lots as cold scans and hot refill lots as warm");
}

// The borrow that owns the hot lists is moved after the ledger is built (spec_prefill_begin assigns it into the
// session): the ledger callbacks must still see the lists the prefill writes later (ASan: no use after scope).
void test_ledger_survives_moved_borrow() {
    using namespace tqllm;
    struct Borrow {
        std::unique_ptr<BankLedger> ledger;
        std::shared_ptr<BorrowedExperts> hot = std::make_shared<BorrowedExperts>();
    };
    std::vector<int> banks{0, 1, 2};
    std::map<int, std::vector<int>> reloaded;
    auto make = [&] {
        Borrow b;
        BankLoanOps h;
        h.lru_layers = [&] { return banks; };
        h.free_bytes = [&] { return size_t(1000) - banks.size() * 100; };
        h.resident = [](int l) { return std::vector<int>{l * 10, l * 10 + 1}; };
        h.release = [&](int l) { banks.erase(std::find(banks.begin(), banks.end(), l)); };
        h.remember = [](int) { return size_t(3); };
        h.refill = [&](int l, const std::vector<int> &experts) {
            reloaded[l] = experts;
            return BankReturn::Loaded;
        };
        b.ledger = std::make_unique<BankLedger>(borrow_ops(b.hot, h, [](int) { return size_t(100); }));
        return b;
    };
    Borrow session;
    session = make();  // move assignment: the temporary dies here
    const auto lent = session.ledger->borrow(150, BorrowMode::Auto, 0, 0);
    check(lent.size() == 2 && lent[0] == 0 && lent[1] == 1, "ledger lends the two least recently used banks");
    session.hot->tail[1] = {7, 11};  // written by the prefill after the move
    session.ledger->buffers_released();
    session.ledger->refill();
    check(reloaded[0] == std::vector<int>({0, 1}), "refill reloads the saved residents of a lent bank");
    check(reloaded[1] == std::vector<int>({7, 11, 10}), "refill puts the prompt-tail experts first, then saved ones");
}

void test_slot_weights() {
    using namespace tqllm;
    check(ds41_slot_weights("1,3,2", 3) == std::vector<double>({1, 3, 2}), "slot weights keep their ratios (no scaling)");
    check(ds41_slot_weights("1,3", 3).empty(), "a weight line for another layer count is ignored");
    check(ds41_slot_weights("", 3).empty(), "no file: no weights");
    check(ds41_slot_weights("1,0,2", 3) == std::vector<double>({1, 1, 2}), "a zero weight counts as one");
    for (const char *bad : {"1,3,", "1,x,2", "1,inf,2", "1,nan,2", "1,-2,2"}) {
        bool named = false;
        try {
            (void)ds41_slot_weights(bad, 3);
        } catch (const std::invalid_argument &e) {
            named = std::string(e.what()).find("slot weight") != std::string::npos;
        }
        check(named, "a malformed or non-finite slot weight is refused with a clear error");
    }
}

void test_tail_hot_across_windows() {
    using namespace tqllm;
    const std::vector<int> first{1, 2, 3, 4};
    check(ds41_update_tail_hot(first, {9, 8}, kDs41PlanTailTokens, 4) == std::vector<int>({9, 8}),
          "a full-tail window replaces the earlier ranking");
    check(ds41_update_tail_hot(first, {9, 2}, 1, 4) == std::vector<int>({9, 2, 1, 3}),
          "a short last window keeps the earlier prompt tail behind its own experts");
    check(ds41_update_tail_hot({}, {5}, 1, 4) == std::vector<int>({5}), "first window starts the ranking");
}
void test_adaptive_heat_policy() {
    using namespace tqllm;
    check(kDs41PeerDripExperts == 12 && kDs41PeerDripExpertsTier == 24,
          "peer drip ceiling distinguishes GGUF repack (12) vs pinned host tier (24)");
    check(ExpertHeatPolicy::scan_slots_for(136) == 18 && ExpertHeatPolicy::probation_slots_for(136) == 6,
          "24 GB+ banks scale scan slots at even ceil(cap/8) (18) and keep 6 probation slots");
    check(ExpertHeatPolicy::scan_slots_for(320) == 40 && ExpertHeatPolicy::probation_slots_for(320) == 6,
          "48/80 GB wide banks scale scan slots proportionally without a 16-slot cap");
    check(ExpertHeatPolicy::scan_slots_for(64) == 8 && ExpertHeatPolicy::probation_slots_for(64) == 4,
          "16 GB banks scale scan and probation windows proportionally");
    check(ExpertHeatPolicy::scan_slots_for(32) == 4 && ExpertHeatPolicy::probation_slots_for(32) == 2,
          "12 GB banks scale scan and probation windows proportionally");
    check(ExpertHeatPolicy::scan_slots_for(8) == 0 && ExpertHeatPolicy::probation_slots_for(8) == 0,
          "tiny banks disable scan/probation windows cleanly");

    // 1. Online ARC-Heat: repeated prefill overlap boosts w_long; topic shift collapses w_long.
    const int E = 40, cap = 20;
    ExpertHeatPolicy pol;
    pol.init(2, E);
    std::vector<int> tail_a(size_t(E), 0), tot_a(size_t(E), 0);
    for (int e = 0; e < 20; ++e) { tail_a[size_t(e)] = 10 + (20 - e); tot_a[size_t(e)] = 20; }
    for (int e = 20; e < E; ++e) { tail_a[size_t(e)] = 0; tot_a[size_t(e)] = 5; }
    const auto p0 = pol.begin_prefill_window(0, tail_a, tot_a, cap, /*apply_credit_now=*/true);
    check(pol.w_long[0] == 0.f && p0[0] > p0[19] && p0[19] > p0[20],
          "cold start stays at pure recency and ranks tail experts highest");
    // Simulate decode hits/misses on experts 0..19 so long_h grows > 0.5.
    std::vector<int> slots(static_cast<size_t>(cap));
    std::iota(slots.begin(), slots.end(), 0);
    std::vector<uint64_t> ages(size_t(cap), 10);
    std::vector<uint8_t> prot;
    bool prob_lru = false;
    for (int step = 0; step < 5; ++step) {
        pol.prepare_decode(0, cap, slots, ages, {}, prot, prob_lru);
        pol.credit_decode(0, {0, 1, 2, 3, 4, 5});
    }
    // Same-domain prefill window -> overlap >= 0.65 boosts w_long.
    (void)pol.begin_prefill_window(0, tail_a, tot_a, cap, /*apply_credit_now=*/true);
    check(pol.w_long[0] >= 0.34f, "same-domain prefill overlap raises w_long");

    // Topic shift (disjoint tail 20..39) -> overlap < 0.65 drops w_long and decays long_h by 0.50.
    const float w_before_shift = pol.w_long[0];
    const float l0_before_shift = pol.long_h[0];
    std::vector<int> tail_b(size_t(E), 0), tot_b(size_t(E), 0);
    for (int e = 20; e < E; ++e) { tail_b[size_t(e)] = 12; tot_b[size_t(e)] = 25; }
    (void)pol.begin_prefill_window(0, tail_b, tot_b, cap, /*apply_credit_now=*/true);
    check(pol.w_long[0] <= w_before_shift * 0.26f && pol.long_h[0] <= l0_before_shift * 0.51f,
          "topic shift rapidly collapses w_long and decays stale long_h");

    // 1b. Short multi-turn prompt on a wide bank (active < cap) must not false-trigger a topic shift.
    {
        ExpertHeatPolicy p_short;
        p_short.init(1, 384);
        p_short.w_long[0] = 0.40f;
        for (int e = 0; e < 24; ++e) p_short.long_h[size_t(e)] = 10.0f - float(e) * 0.1f;
        std::vector<int> tc_s(384, 0), tot_s(384, 0);
        for (int e = 0; e < 12; ++e) { tc_s[size_t(e)] = 3; tot_s[size_t(e)] = 3; }
        (void)p_short.begin_prefill_window(0, tc_s, tot_s, /*cap=*/256, /*apply_credit_now=*/true);
        check(p_short.w_long[0] > 0.40f, "short multi-turn overlap normalizes by k_tail, not cap");
    }

    // 1c. Decode burst threshold scales with top_k (max(2, top_k / 2)).
    {
        ExpertHeatPolicy p_k16, p_k16_burst;
        p_k16.init(1, 64); p_k16_burst.init(1, 64);
        for (int e = 0; e < 32; ++e) { p_k16.long_h[size_t(e)] = 10.f; p_k16_burst.long_h[size_t(e)] = 10.f; }
        std::vector<int> sl(32); std::iota(sl.begin(), sl.end(), 0);
        std::vector<uint64_t> ag(32, 10);
        std::vector<uint8_t> pr; bool ul = false;
        p_k16.prepare_decode(0, 32, sl, ag, {40, 41, 42}, pr, ul, /*top_k=*/16);
        p_k16_burst.prepare_decode(0, 32, sl, ag, {40, 41, 42, 43, 44, 45, 46, 47}, pr, ul, /*top_k=*/16);
        check(p_k16.long_h[0] > 9.95f && p_k16_burst.long_h[0] < 9.90f,
              "burst decay threshold scales with top_k (3 misses != burst at K=16, 8 misses == burst)");
    }

    // 1d. Multi-regime replay (short turns + steady domain + topic shift): ARC-Heat beats pure LRU.
    {
        constexpr int R_E = 128, R_CAP = 32, R_K = 6;
        ExpertHeatPolicy arc;
        arc.init(1, R_E);
        std::vector<int> arc_slots(R_CAP, -1), lru_slots(R_CAP, -1);
        std::vector<uint64_t> arc_ages(R_CAP, 0), lru_ages(R_CAP, 0);
        std::vector<uint8_t> no_drip(R_CAP, 0);
        uint64_t clk = 0;
        int arc_misses = 0, lru_misses = 0;
        auto step_decode = [&](const std::vector<int> &ids) {
            ++clk;
            std::vector<int> am, lm;
            for (int id : ids) {
                if (std::find(arc_slots.begin(), arc_slots.end(), id) == arc_slots.end()) am.push_back(id);
                if (std::find(lru_slots.begin(), lru_slots.end(), id) == lru_slots.end()) lm.push_back(id);
            }
            arc_misses += int(am.size()); lru_misses += int(lm.size());
            std::vector<uint8_t> prot_r; bool use_p = false;
            arc.prepare_decode(0, R_CAP, arc_slots, arc_ages, am, prot_r, use_p, R_K);
            auto in_ids = [&](int x) { return std::find(ids.begin(), ids.end(), x) != ids.end(); };
            for (int id : am) {
                bool sk = false;
                int v = arc.pick_victim(0, arc_slots, arc_ages, no_drip, in_ids, prot_r, use_p, sk);
                arc_slots[size_t(v)] = id; arc_ages[size_t(v)] = clk;
            }
            for (int id : ids)
                for (int j = 0; j < R_CAP; ++j) if (arc_slots[size_t(j)] == id) arc_ages[size_t(j)] = clk;
            arc.credit_decode(0, ids);
            for (int id : lm) {
                int v = -1;
                for (int j = 0; j < R_CAP; ++j) {
                    if (in_ids(lru_slots[size_t(j)])) continue;
                    if (lru_slots[size_t(j)] < 0) { v = j; break; }
                    if (v < 0 || lru_ages[size_t(j)] < lru_ages[size_t(v)]) v = j;
                }
                lru_slots[size_t(v)] = id; lru_ages[size_t(v)] = clk;
            }
            for (int id : ids)
                for (int j = 0; j < R_CAP; ++j) if (lru_slots[size_t(j)] == id) lru_ages[size_t(j)] = clk;
        };
        // Domain A hot core (0..23) + noisy cold scans (24..95), then domain B shift (64..87).
        for (int s = 0; s < 120; ++s) {
            std::vector<int> ids;
            for (int k = 0; k < 4; ++k) ids.push_back((s * 4 + k) % 24);
            ids.push_back(24 + (s * 2) % 72);
            ids.push_back(24 + (s * 2 + 1) % 72);
            step_decode(ids);
        }
        std::vector<int> tc_sh(R_E, 0), tot_sh(R_E, 0);
        for (int e = 64; e < 88; ++e) { tc_sh[size_t(e)] = 8; tot_sh[size_t(e)] = 16; }
        (void)arc.begin_prefill_window(0, tc_sh, tot_sh, R_CAP, true);
        for (int s = 0; s < 80; ++s) {
            std::vector<int> ids;
            for (int k = 0; k < 4; ++k) ids.push_back(64 + (s * 4 + k) % 24);
            ids.push_back((s * 2) % 64);
            ids.push_back((s * 2 + 1) % 64);
            step_decode(ids);
        }
        check(arc_misses < lru_misses, "ARC-Heat beats pure LRU across noisy decode + domain shift replay");
    }

    // 2. Scan protection & blended victim selection: top (cap - prob_k) residents protected on scaled banks,
    //    lowest blended score (LRU tie-break) evicted among probation slots.
    ExpertHeatPolicy p2;
    p2.init(1, 128);
    p2.w_long[0] = 0.5f;
    for (int e = 0; e < 96; ++e) { p2.short_h[size_t(e)] = float(96 - e); p2.long_h[size_t(e)] = float(192 - e); }
    std::vector<int> s2(96);
    std::iota(s2.begin(), s2.end(), 0);
    std::vector<uint64_t> a2(96);
    for (int j = 0; j < 96; ++j) a2[size_t(j)] = uint64_t(200 - j);
    a2[90] = 1;  // older, but higher blended score than 95
    std::vector<uint8_t> drip(96, 0), prot2;
    bool use_lru = false;
    p2.prepare_decode(0, 96, s2, a2, {105}, prot2, use_lru);
    check(!use_lru && prot2[89] == 1 && prot2[90] == 0,
          "decode probation protects top 90 blended residents and ranks bottom 6 by blended score + age tie-break");
    bool skipped = false;
    const int vic = p2.pick_victim(0, s2, a2, drip, [](int) { return false; }, prot2, use_lru, skipped);
    check(vic == 95, "blended probation evicts lowest blended slot (95) rather than warmer older slot (90)");

    // 2b. Smaller 32-slot bank scales probation to 2 slots (30..31), breaking equal blended ties by LRU age.
    ExpertHeatPolicy p_small;
    p_small.init(1, 48);
    p_small.w_long[0] = 0.5f;
    for (int e = 0; e < 32; ++e) { p_small.short_h[size_t(e)] = float(32 - e); p_small.long_h[size_t(e)] = float(64 - e); }
    p_small.short_h[30] = p_small.short_h[31];
    p_small.long_h[30] = p_small.long_h[31];
    std::vector<int> s_sm(32);
    std::iota(s_sm.begin(), s_sm.end(), 0);
    std::vector<uint64_t> a_sm(32, 50);
    a_sm[26] = 1;  // older, but protected (top 30)
    a_sm[30] = 2;  // tied blended score with 31, older -> evicted first
    std::vector<uint8_t> drip_sm(32, 0), prot_sm;
    bool use_lru_sm = false;
    p_small.prepare_decode(0, 32, s_sm, a_sm, {40}, prot_sm, use_lru_sm);
    const int vic_sm = p_small.pick_victim(0, s_sm, a_sm, drip_sm, [](int) { return false; }, prot_sm, use_lru_sm, skipped);
    check(!use_lru_sm && prot_sm[29] == 1 && vic_sm == 30,
          "32-slot bank protects top 30 residents and breaks tied probation scores by LRU age");

    // 3. Snapshot save/restore preserves exact state (used by drip_from_loader).
    const auto snap = p2.save_layer(0);
    p2.short_h[105] = 500.f;  // recency-only miss pushes w_long down
    p2.prepare_decode(0, 96, s2, a2, {105, 106, 107}, prot2, use_lru);
    p2.credit_decode(0, {105, 106, 107});
    check(p2.w_long[0] < snap.w_long, "recency-favored decode burst mutates policy state");
    p2.restore_layer(0, snap);
    check(p2.w_long[0] == snap.w_long && p2.short_h == snap.short_h && p2.long_h == snap.long_h,
          "save_layer/restore_layer restores policy bit-identically");

    // 4. ds41_plan_prefill_lots with projected ARC-Heat scores preserves decode-hot residents & scan caps.
    std::vector<std::vector<int>> pbuck(40);
    for (int e = 0; e < 12; ++e) pbuck[size_t(e)] = {100, 101};       // resident + active
    for (int e = 12; e < 36; ++e) pbuck[size_t(e)] = {1, 2};          // cold misses
    for (int e = 36; e < 38; ++e) pbuck[size_t(e)] = {105, 106, 107}; // hot misses
    std::vector<uint8_t> pres(40, 0);
    for (int e = 0; e < 20; ++e) pres[size_t(e)] = 1;                 // 12..19 are resident, inactive, high long score
    std::vector<float> pscores(40, 0.f);
    for (int e = 0; e < 12; ++e) pscores[size_t(e)] = 50.f - float(e);
    for (int e = 12; e < 20; ++e) pscores[size_t(e)] = 40.f;          // inactive but decode-hot
    for (int e = 36; e < 38; ++e) pscores[size_t(e)] = 60.f;          // hottest misses
    const auto aplan = ds41_plan_prefill_lots(pbuck, 50, pres, 24, 1024, false, 48, &pscores, 4, 4);
    size_t a_cold_cnt = 0;
    for (size_t i = 0; i < aplan.lots.size(); ++i) {
        if (!aplan.is_cold_lot[i]) continue;
        ++a_cold_cnt;
        check(int(aplan.lots[i].size()) <= 6, "projected cold lots respect free non-target slots cap when bank is warm");
    }
    check(a_cold_cnt > 0 && !aplan.is_cold_lot.front() && !aplan.is_cold_lot.back(),
          "projected plan separates resident, cold-scan, and hot-miss lot flags");
    check(std::find(aplan.tail_hot.begin(), aplan.tail_hot.end(), 15) != aplan.tail_hot.end(),
          "projected tail_hot retains high-score inactive decode residents for refill");
    check(aplan.lots.back().size() == 2 && aplan.lots.back()[0] == 36 && aplan.lots.back()[1] == 37,
          "hot projected misses land in the final lot");

    // 4b. Saturated warm bank (all 20 target experts resident) caps cold lots tightly at scan_slots (4).
    std::vector<uint8_t> pres_sat = pres;
    pres_sat[36] = 1; pres_sat[37] = 1;
    const auto splan = ds41_plan_prefill_lots(pbuck, 50, pres_sat, 24, 1024, false, 48, &pscores, 4, 4);
    for (size_t i = 0; i < splan.lots.size(); ++i)
        if (splan.is_cold_lot[i]) check(int(splan.lots[i].size()) <= 4, "saturated warm bank caps cold lots at scan_slots");

    // 5. Cold bank (no residents) uses wide ping-pong lots (half of slots_bank) instead of tiny scan_slots waves.
    std::vector<uint8_t> pres_cold(40, 0);
    const auto cplan = ds41_plan_prefill_lots(pbuck, 50, pres_cold, 24, 1024, false, 48, &pscores, 4, 4);
    size_t c_cold_cnt = 0, c_cold_first = cplan.lots.size();
    for (size_t i = 0; i < cplan.lots.size(); ++i) {
        if (!cplan.is_cold_lot[i]) continue;
        if (c_cold_first == cplan.lots.size()) c_cold_first = i;
        ++c_cold_cnt;
    }
    check(c_cold_cnt == 2 && cplan.lots[c_cold_first].size() == 12,
          "cold bank streams cold misses in ping-pong half-bank lots for DMA/MMQ overlap");

    // 6. Borrowed temp bank >= 16 slots ping-pongs at temp_slots / 2; avoid_slots skips in-use slots first.
    std::vector<std::vector<int>> bbuck(60);
    for (int e = 0; e < 60; ++e) bbuck[size_t(e)] = {1, 2};
    const auto bplan = ds41_plan_prefill_lots(bbuck, 10, std::vector<uint8_t>(60, 0), 128, 4096, true, 48);
    check(bplan.lots.size() == 3 && bplan.lots[0].size() == 24 && bplan.lots[1].size() == 24,
          "borrowed 48-slot temp bank ping-pongs in 24-expert lots");
    std::vector<uint8_t> avoid(96, 0);
    for (int j = 90; j < 95; ++j) avoid[size_t(j)] = 1;  // mark 90..94 in-use; only 95 is free in probation
    const int vic_disjoint = p2.pick_victim(0, s2, a2, drip, [](int) { return false; }, prot2, use_lru, skipped, &avoid);
    check(vic_disjoint == 95, "pick_victim avoids in-use slots before falling back");

    // 7. Condition C2 + floor 256: ds41_prefill_attn_chunk caps intermediate windows without fragmenting short prompts.
    Ds41WorkShape full{};
    full.hidden = 5120; full.hc_mult = 4; full.ff_exp = 2304; full.top_k = 6; full.n_experts = 384;
    full.head_dim = 512; full.n_heads = 64; full.q_lora_rank = 1280; full.o_groups = 8; full.o_lora_rank = 1024;
    full.indexer_heads = 32; full.indexer_top_k = 512; full.block_stride = 256; full.max_slots = 135; full.chunk = 64;
    check(ds41_prefill_attn_chunk(full, 4096) == 960, "w=4096 keeps full attn_chunk=960");
    check(ds41_prefill_attn_chunk(full, 2048) == 448, "w=2048 caps attn_chunk=448 inside down_b");
    check(ds41_prefill_attn_chunk(full, 1024) == 256, "w=1024 keeps 256-token floor to avoid tiny GEMMs");
    check(ds41_prefill_attn_chunk(full, 512) == 256, "w=512 keeps 256-token floor to avoid tiny GEMMs");
    check(ds41_prefill_attn_chunk(full, 128) == 128, "w=128 clamps attn_chunk to w");

    // 7b. Dynamic Split-K decode attention splits scale with SM count and cap Dual-FP16 TC splits at 8.
    check(ds41_tc_attn_eligible(true, 512, 64, 128, 1024, true) && !ds41_tc_attn_eligible(true, 256, 64, 128, 1024, true) &&
          !ds41_tc_attn_eligible(true, 512, 8, 128, 1024, true) && !ds41_tc_attn_eligible(true, 512, 64, 128, 64, true) &&
          !ds41_tc_attn_eligible(false, 512, 64, 128, 1024, true) && !ds41_tc_attn_eligible(true, 512, 64, 128, 1024, false),
          "ds41_tc_attn_eligible matches TC Split-K geometry and ring preconditions");
    check(ds41_attn_splits(64, 82, true) == 8 && ds41_attn_splits(64, 82, false) == 21 &&
          ds41_attn_splits(192, 24, true) == 6 && ds41_attn_splits(64, 24, false) == 8 &&
          ds41_attn_splits(64, 170, true) == 8 && ds41_attn_splits(64, 170, false) == 32 &&
          ds41_attn_splits(512, 24, true) == 4 && ds41_attn_splits(512, 24, false) == 4 &&
          ds41_attn_splits(64, 0, true) == 8 && ds41_attn_splits(64, 0, false) == 16 && ds41_attn_splits(0, 82, true) == 8,
          "Split-K decode attention scales with SMs and clamps to [4, 8] (TC) / [4, 32] (FP32)");

    // 8. Large warm bank interleaves small resident sub-lots with cold scan lots (colder residents first).
    std::vector<std::vector<int>> ibuck(160);
    for (int e = 0; e < 160; ++e) ibuck[size_t(e)] = {10 + e, 20 + e};
    std::vector<uint8_t> ires(160, 0);
    for (int e = 0; e < 80; ++e) ires[size_t(e)] = 1;
    std::vector<float> iscores(160, 1.f);
    for (int e = 0; e < 80; ++e) iscores[size_t(e)] = 100.f + float(e);  // e=0..19 coldest residents, e=60..79 hottest
    iscores[158] = 500.f; iscores[159] = 501.f;                          // hot misses
    std::vector<int> itail, itot;
    ds41_bucket_counts(ibuck, 50, itail, itot);
    const auto iplan = ds41_plan_prefill_lots(ibuck, 50, ires, 100, 4096, false, 48, &iscores, 16, 6, &itail);
    check(iplan.lots.size() == iplan.is_cold_lot.size() && iplan.lots.size() >= 6, "interleaved plan emits flags");
    check(iplan.is_cold_lot[0] == 0 && iplan.is_cold_lot[1] == 1 && iplan.is_cold_lot[2] == 0 && iplan.is_cold_lot[3] == 1,
          "interleaved plan alternates resident and cold scan lots");
    check(std::find(iplan.lots[0].begin(), iplan.lots[0].end(), 0) != iplan.lots[0].end(),
          "interleaved Res_0 runs coldest residents before Cold_0");
    check(iplan.is_cold_lot.back() == 0 &&
          std::find(iplan.lots.back().begin(), iplan.lots.back().end(), 159) != iplan.lots.back().end(),
          "interleaved hot misses still land in final lot");

    // 8b. Wide 300-slot bank with few cold lots does not fragment 200 residents into dozens of tiny sub-lots,
    // and skips interleaving altogether when cold_lots.size() < 2.
    {
        std::vector<std::vector<int>> wbuck(340);
        for (int e = 0; e < 340; ++e) wbuck[size_t(e)] = {10, 20};
        std::vector<uint8_t> wres(340, 0);
        for (int e = 0; e < 294; ++e) wres[size_t(e)] = 1;
        std::vector<float> wscores(340, 1.f);
        for (int e = 0; e < 294; ++e) wscores[size_t(e)] = 100.f + float(e);
        // 46 cold misses on scan_slots=37 (cold_lot_cap=18 -> 3 cold lots): res_lots <= 4 (head + 3 tail).
        const auto wplan = ds41_plan_prefill_lots(wbuck, 50, wres, 300, 4096, false, 48, &wscores, 37, 6);
        int res_lot_cnt = 0;
        for (uint8_t f : wplan.is_cold_lot) if (!f) ++res_lot_cnt;
        check(res_lot_cnt <= 4, "wide 300-slot bank caps resident sub-lots to match cold lots (no fragmentation)");
        // Only 10 cold misses (294..303) -> 1 cold lot -> no interleaving (single resident lot).
        std::vector<std::vector<int>> wbuck1(340);
        for (int e = 0; e < 304; ++e) wbuck1[size_t(e)] = {10, 20};
        const auto wplan1 = ds41_plan_prefill_lots(wbuck1, 50, wres, 300, 4096, false, 48, &wscores, 37, 6);
        check(wplan1.lots.size() == 2 && wplan1.is_cold_lot[0] == 0 && wplan1.is_cold_lot[1] == 1,
              "single cold lot skips resident interleaving cleanly");
        // max_miss_lot caps cold and hot miss lots without splitting resident lots.
        const auto mplan = ds41_plan_prefill_lots(wbuck, 50, wres, 300, 4096, false, 48, &wscores, 37, 6, nullptr, 8);
        for (size_t i = 0; i < mplan.lots.size(); ++i)
            if (mplan.is_cold_lot[i]) check(int(mplan.lots[i].size()) <= 8, "max_miss_lot caps cold miss lot size");
        // 126-slot bank with many cold lots (30+) must keep >=20-expert resident sub-lots (no 3-expert fragmentation).
        std::vector<std::vector<int>> mbuck(384);
        for (int e = 0; e < 384; ++e) mbuck[size_t(e)] = {10, 20};
        std::vector<uint8_t> mres(384, 0);
        for (int e = 0; e < 126; ++e) mres[size_t(e)] = 1;
        std::vector<float> mscores(384, 1.f);
        for (int e = 0; e < 126; ++e) mscores[size_t(e)] = 100.f + float(e);
        const int mscan = ExpertHeatPolicy::scan_slots_for(126);
        check(mscan == 16, "scan_slots_for(126) rounds to even 16 for symmetric ping-pong halves");
        const auto med_plan = ds41_plan_prefill_lots(mbuck, 50, mres, 126, 4096, false, 48, &mscores, mscan, 6);
        int med_res_lots = 0;
        for (uint8_t f : med_plan.is_cold_lot) if (!f) ++med_res_lots;
        check(med_res_lots <= 8, "126-slot bank with 30+ cold lots keeps resident lots >=20 experts (no fragmentation)");
    }

    // 9. Cross-hardware generalization: host tier sizing (elastic 512 MiB chunks, WSL guard, env flag),
    // split slots, prefill window cap, and time-budgeted peer drip.
    constexpr size_t MiB = size_t(1) << 20;
    constexpr size_t GiB = size_t(1) << 30;
    check(ds41_parse_host_tier_env(nullptr).mode == Ds41HostTierEnv::Auto &&
          ds41_parse_host_tier_env("auto").mode == Ds41HostTierEnv::Auto &&
          ds41_parse_host_tier_env("OFF").mode == Ds41HostTierEnv::Off &&
          ds41_parse_host_tier_env("0").mode == Ds41HostTierEnv::Off &&
          ds41_parse_host_tier_env("0.0").mode == Ds41HostTierEnv::Off &&
          ds41_parse_host_tier_env(" 24 ").mode == Ds41HostTierEnv::CapGiB &&
          ds41_parse_host_tier_env("24").cap_bytes == 24 * GiB,
          "TQLLM_HOST_TIER parser handles auto, off/0/0.0, whitespace, and GiB cap");
    for (const char *bad : {"24garbage", "-4", "abc"}) {
        bool threw = false;
        try { (void) ds41_parse_host_tier_env(bad); } catch (const std::invalid_argument &) { threw = true; }
        check(threw, "TQLLM_HOST_TIER parser rejects malformed/negative values");
    }
    // 9a0. Minimum viable chunks prevent alloc/free thrashing when RAM sits below class_ok:
    {
        const std::vector<size_t> mixed_slots = {5 * MiB, 5 * MiB, 7 * MiB};
        const std::vector<int> per_chunk = {30, 30, 4};  // minority class gets 4 blocks/chunk -> needs 8 chunks for 32
        const int min_ch = ds41_host_tier_min_chunks(256, 64, mixed_slots, per_chunk, 32);
        check(min_ch == 8, "ds41_host_tier_min_chunks accounts for minority size class (8 chunks for 32 blocks)");
        check(ds41_host_tier_attach_chunks(0, 12, min_ch, 10 * GiB, 7 * GiB, 512 * MiB) == 0,
              "host tier attach returns 0 instead of thrashing when RAM only covers 6 < 8 min chunks");
        check(ds41_host_tier_attach_chunks(0, 12, min_ch, 12 * GiB, 7 * GiB, 512 * MiB) == 10,
              "host tier attach returns attachable chunks once RAM reaches >= min_viable_chunks");
        check(ds41_host_tier_attach_chunks(0, 4, min_ch, 64 * GiB, 7 * GiB, 512 * MiB) == 0,
              "structurally impossible max_chunks < min_viable_chunks attaches 0 chunks");
        // Post-startup recovery pacing & multi-rank full-detach bootstrap safety (Rule 17):
        check(ds41_host_tier_attach_chunks(10, 20, min_ch, 64 * GiB, 7 * GiB, 512 * MiB, /*first_fit=*/false, 1) == 2,
              "single-GPU drain_idle recovery caps at 2 chunks/call when already attached");
        check(ds41_host_tier_attach_chunks(10, 20, min_ch, 64 * GiB, 7 * GiB, 512 * MiB, /*first_fit=*/false, 2) == 1,
              "multi-GPU drain_idle recovery caps at 1 chunk/call when already attached");
        check(ds41_host_tier_attach_chunks(0, 20, min_ch, 64 * GiB, 7 * GiB, 512 * MiB, /*first_fit=*/false, 1) == min_ch,
              "single-GPU recovery from full detach bootstraps exactly one min_viable batch");
        check(ds41_host_tier_attach_chunks(0, 20, min_ch, 12 * GiB, 7 * GiB, 512 * MiB, /*first_fit=*/false, 2) == 0,
              "multi-GPU recovery from full detach waits when 10 chunks / 2 ranks < 8 min_viable (no rollback race)");
        check(ds41_host_tier_attach_chunks(0, 20, min_ch, 15 * GiB, 7 * GiB, 512 * MiB, /*first_fit=*/false, 2) == min_ch,
              "multi-GPU recovery from full detach bootstraps min_viable once RAM covers all local ranks (16/2 >= 8)");
        check(ds41_host_tier_fit_margin(512 * MiB, 1, 512 * MiB, /*first_fit=*/true) == 1 * GiB + 512 * MiB,
              "first-fit margin reserves (1 + ranks) chunks + lazy host buffers on single rank");
        check(ds41_host_tier_fit_margin(512 * MiB, 2, 512 * MiB, /*first_fit=*/true) == 2 * GiB,
              "first-fit margin scales with local_ranks + lazy host buffers to prevent mid-run detaches/swap");
        check(ds41_host_tier_fit_margin(512 * MiB, 2, 512 * MiB, /*first_fit=*/false) == 2 * GiB,
              "post-first-fit re-attach keeps wide multi-rank hysteresis");
        // Fair multi-GPU startup chunk caps scale proportionally via exact integer water-filling:
        {
            const auto c_fit = ds41_host_tier_fair_startup_caps({88, 112}, {8, 8}, 220);
            check(c_fit == std::vector<int>({88, 112}), "startup caps preserve planned chunks when RAM suffices");
            const auto c_tight = ds41_host_tier_fair_startup_caps({90, 120}, {8, 8}, 200);
            check(c_tight == std::vector<int>({86, 114}) && c_tight[0] + c_tight[1] == 200,
                  "startup caps scale proportionally with largest-remainder instead of starving rank 0");
            const auto c_mv_ok = ds41_host_tier_fair_startup_caps({4, 96}, {4, 8}, 12);
            check(c_mv_ok == std::vector<int>({4, 8}),
                  "startup caps lock rounded-zero viable rank at min_viable when both minimums fit");
            const auto c_mv_impossible = ds41_host_tier_fair_startup_caps({10, 100}, {12, 8}, 100);
            check(c_mv_impossible == std::vector<int>({0, 100}),
                  "startup caps exclude structurally non-viable plan (planned < min_viable) and enforce caps[i] <= planned[i]");
            const auto c_mv_gt_budget = ds41_host_tier_fair_startup_caps({10, 100}, {4, 8}, 6);
            check(c_mv_gt_budget == std::vector<int>({6, 0}),
                  "startup caps exclude rank with min_viable > budget before dropping smaller viable rank");
            const auto c_mv_gt_budget2 = ds41_host_tier_fair_startup_caps({40, 100}, {10, 60}, 50);
            check(c_mv_gt_budget2 == std::vector<int>({40, 0}),
                  "startup caps cap surviving viable rank at planned[i] when bigger rank's min_viable exceeds budget");
            const auto c_zero_mv = ds41_host_tier_fair_startup_caps({10, 50, 50}, {0, 30, 30}, 40);
            check(c_zero_mv == std::vector<int>({7, 33, 0}),
                  "startup caps never drop a zero-minimum rank when trimming positive minimums");
            const auto c_cascade = ds41_host_tier_fair_startup_caps({70, 20, 10}, {1, 5, 5}, 25);
            check(c_cascade == std::vector<int>({15, 5, 5}),
                  "startup caps handle cascading multi-rank minimum locks accurately");
            const auto c_dead = ds41_host_tier_fair_startup_caps({50, 50}, {30, 30}, 40);
            check(c_dead == std::vector<int>({40, 0}),
                  "startup caps disable one rank and redistribute budget when total minimums exceed budget");
            // Coordinated Pass-2 startup cap helper aggregates min(avail), max(reserve), sum(lazy), and 99% slack:
            std::vector<Ds41HostTierBudget> buds(2);
            buds[0] = {104, 16, uint64_t(110 * GiB), uint64_t(5 * GiB), uint64_t(512 * MiB), uint64_t(512 * MiB), 0u};
            buds[1] = {104, 16, uint64_t(109 * GiB), uint64_t(5 * GiB), 0u, uint64_t(512 * MiB), 0u};
            const auto sc = ds41_host_tier_startup_caps(buds);
            // keep = 5G + 3*512M + 512M + 512M = 7.5G; avail_min - keep = 101.5G; 99% = 100.485G -> 200 chunks -> {100, 100}.
            check(sc == std::vector<int>({100, 100}),
                  "ds41_host_tier_startup_caps coordinates post-load RAM fairly across local ranks");
            // Explicit host-wide policy cap (e.g. TQLLM_HOST_TIER=30 GiB) clamps aggregate Pass-2 chunks even when
            // asymmetric local VRAM estimates cause independent plans to sum above the cap (9 + 25 = 34 GiB > 30 GiB):
            {
                const auto cap_env = ds41_parse_host_tier_env("30");
                double rw0 = 0.0, tw0 = 0.0, rw1 = 0.0, tw1 = 0.0;
                ds41_host_tier_deficit_weights(40 * GiB, 120 * GiB, 10 * GiB, 2, rw0, tw0);
                ds41_host_tier_deficit_weights(80 * GiB, 120 * GiB, 30 * GiB, 2, rw1, tw1);
                const auto p0 = ds41_plan_host_tier(120 * GiB, 128 * GiB, 40 * GiB, 120 * GiB, 2, 2, 2 * GiB, cap_env, false, rw0, tw0);
                const auto p1 = ds41_plan_host_tier(120 * GiB, 128 * GiB, 80 * GiB, 120 * GiB, 2, 2, 2 * GiB, cap_env, false, rw1, tw1);
                check(p0.host_cap_bytes == 30 * GiB && p1.host_cap_bytes == 30 * GiB &&
                          p0.elastic_chunks + p1.elastic_chunks > 60,
                      "asymmetric VRAM estimates can produce independent plans exceeding TQLLM_HOST_TIER=30 GiB");
                std::vector<Ds41HostTierBudget> cap_buds(2);
                cap_buds[0] = {p0.elastic_chunks, 4, uint64_t(120 * GiB), p0.reserve_bytes, 0u, p0.chunk_bytes, p0.host_cap_bytes};
                cap_buds[1] = {p1.elastic_chunks, 4, uint64_t(120 * GiB), p1.reserve_bytes, 0u, p1.chunk_bytes, p1.host_cap_bytes};
                const auto cap_sc = ds41_host_tier_startup_caps(cap_buds);
                check(cap_sc[0] + cap_sc[1] == 60 && cap_sc[0] <= p0.elastic_chunks && cap_sc[1] <= p1.elastic_chunks,
                      "ds41_host_tier_startup_caps clamps aggregate Pass-2 chunks to configured TQLLM_HOST_TIER cap");
            }
            // Tight RAM where neither rank reaches min_viable produces explicit 0 caps (not -1):
            buds[0].avail_bytes = buds[1].avail_bytes = uint64_t(8 * GiB);
            check(ds41_host_tier_startup_caps(buds) == std::vector<int>({0, 0}),
                  "ds41_host_tier_startup_caps returns explicit 0 caps when post-load RAM is below minimum");
            // Zero availability on ANY rank (e.g. exhausted cgroup) also returns explicit 0 caps:
            buds[0].avail_bytes = 0; buds[1].avail_bytes = uint64_t(109 * GiB);
            check(ds41_host_tier_startup_caps(buds) == std::vector<int>({0, 0}),
                  "ds41_host_tier_startup_caps honors avail_bytes=0 on rank 0");
            buds[0].avail_bytes = uint64_t(110 * GiB); buds[1].avail_bytes = 0;
            check(ds41_host_tier_startup_caps(buds) == std::vector<int>({0, 0}),
                  "ds41_host_tier_startup_caps honors avail_bytes=0 on rank 1");
            buds[0].avail_bytes = buds[1].avail_bytes = 0;
            check(ds41_host_tier_startup_caps(buds) == std::vector<int>({0, 0}),
                  "ds41_host_tier_startup_caps returns explicit 0 caps when avail_bytes is 0");
            // Short-prefill wave slot limit (Rule 17 CPU planner coverage):
            check(ds41_short_prefill_wave_slots(64, 0, 6, true, 24) == 24 &&
                  ds41_short_prefill_wave_slots(64, 0, 6, false, 24) == 64 &&
                  ds41_short_prefill_wave_slots(64, 16, 6, true, 24) == 16 &&
                  ds41_short_prefill_wave_slots(64, 0, 32, true, 24) == 32,
                  "ds41_short_prefill_wave_slots caps exclusive prefill to max(K, 24) while honoring tier_cap and K floor");
            // Asymmetric rank tiers: rank 0 disabled (with Engram lazy_host_bytes) still deducts its lazy RAM:
            std::vector<Ds41HostTierBudget> asym(2);
            asym[0] = {0, 0, uint64_t(60 * GiB), 0u, uint64_t(512 * MiB), 0u};
            asym[1] = {120, 16, uint64_t(60 * GiB), uint64_t(5 * GiB), 0u, uint64_t(512 * MiB)};
            const auto sc_asym = ds41_host_tier_startup_caps(asym);
            // keep = 5G + 2G + 512M = 7.5G; (60G-7.5G)*99% = 51.975G -> 103 chunks -> {0, 103}.
            check(sc_asym == std::vector<int>({0, 103}),
                  "ds41_host_tier_startup_caps charges disabled rank's lazy_host_bytes against active peer");
            // No rank has a tier (chunk_bytes == 0 everywhere) -> returns {-1, -1} (unconstrained no-op):
            asym[1] = {0, 0, uint64_t(60 * GiB), 0u, 0u, 0u};
            check(ds41_host_tier_startup_caps(asym) == std::vector<int>({-1, -1}),
                  "ds41_host_tier_startup_caps returns -1 when no rank planned a HostTier");
        }
    }
    // 9a. 128 GiB host: reserve=5 GiB, auto 60% cap=76.8 GiB -> usable=76.8 GiB, proportional 60/40 aligned to 512 MiB.
    const auto tp0 = ds41_plan_host_tier(96 * GiB, 128 * GiB, 60 * GiB, 100 * GiB, 2, 2, 2 * GiB);
    const auto tp1 = ds41_plan_host_tier(96 * GiB, 128 * GiB, 40 * GiB, 100 * GiB, 2, 2, 2 * GiB);
    check(tp0.reserve_bytes == 5 * GiB && tp0.want_bytes == 46 * GiB && tp1.want_bytes == 30 * GiB + 512 * MiB &&
          tp0.elastic_chunks == 92 && tp1.elastic_chunks == 61 && tp0.vram_overhead == 46 * 4 * MiB,
          "2-GPU host tier splits usable RAM proportionally into 512 MiB elastic chunks with VRAM overhead");
    // 9a2. Deficit-weighted 2-GPU HostTier share (rank_experts - rank_vram) shifts host RAM fairly
    // toward the heavier rank without starving the lighter rank past 100%:
    const auto tpw0 = ds41_plan_host_tier(96 * GiB, 128 * GiB, 56 * GiB, 114 * GiB, 2, 2, 2 * GiB, {}, false, 45.0, 100.0);
    const auto tpw1 = ds41_plan_host_tier(96 * GiB, 128 * GiB, 58 * GiB, 114 * GiB, 2, 2, 2 * GiB, {}, false, 55.0, 100.0);
    check(tpw1.want_bytes > tpw0.want_bytes && tpw1.want_bytes == 42 * GiB && tpw0.want_bytes == 34 * GiB + 512 * MiB,
          "weighted host-tier share gives heavier-expert rank proportionally more pinned chunks");
    {
        double rw0 = 0.0, tw0 = 0.0, rw1 = 0.0, tw1 = 0.0;
        ds41_host_tier_deficit_weights(67 * GiB, 151 * GiB, 17 * GiB, 2, rw0, tw0);
        ds41_host_tier_deficit_weights(84 * GiB, 151 * GiB, 18 * GiB, 2, rw1, tw1);
        const auto d0 = ds41_plan_host_tier(120 * GiB, 125 * GiB, 67 * GiB, 151 * GiB, 2, 2, 2 * GiB, {}, false, rw0, tw0);
        const auto d1 = ds41_plan_host_tier(120 * GiB, 125 * GiB, 84 * GiB, 151 * GiB, 2, 2, 2 * GiB, {}, false, rw1, tw1);
        check(d0.reserve_bytes == 11 * GiB + 256 * MiB &&
              d0.want_bytes >= 44 * GiB + 512 * MiB && d1.want_bytes <= 64 * GiB && d0.want_bytes < d1.want_bytes,
              "deficit weighting stops over-allocating rank 1 past 100% while keeping >=11.25 GiB memguard-safe reserve");
        check(ds41_host_tier_disjoint_copy_back(46 * GiB, 67 * GiB, 17 * GiB),
              "68.7% HostTier + 25% VRAM (94% combined) uses disjoint copy-back + scan bypass");
        check(!ds41_host_tier_disjoint_copy_back(60 * GiB, 67 * GiB, 17 * GiB),
              "full >=85% standalone HostTier keeps inclusive MRU with zero copy-back");
    }
    // 9b. Separate partial_ram (< 85% combined) from exclusive copy_back (partial_ram && tier < 40%):
    check(ds41_host_tier_partial_ram(31 * GiB, 52 * GiB) && !ds41_host_tier_needs_copy_back(31 * GiB, 52 * GiB),
          "59.6% host tier (without VRAM) is partial_ram but stays inclusive MRU with zero D2H copy_back");
    check(ds41_host_tier_partial_ram(45 * GiB, 90 * GiB, 17 * GiB) &&
              !ds41_host_tier_needs_copy_back(45 * GiB, 90 * GiB, 17 * GiB),
          "partial-RAM 45+17/90 GiB (68.9% < 85%, tier 50% >= 40%) enables partial_ram without D2H copy_back");
    check(!ds41_host_tier_partial_ram(52 * GiB, 52 * GiB) && !ds41_host_tier_needs_copy_back(52 * GiB, 52 * GiB),
          "full-rank 52/52 GiB host tier stays inclusive with zero D2H copy_back");
    // Composed HostTier mode across all 4 regimes (starved copy-back, disjoint copy-back, inclusive scan-guard, full >=95%):
    {
        const auto m_starved = ds41_host_tier_mode(18 * GiB, 56 * GiB, 17 * GiB);
        check(!m_starved.disjoint_cb && m_starved.copy_back && m_starved.true_partial_ram &&
                  m_starved.partial_ram && m_starved.scan_guard && !m_starved.decode_exclusive,
              "18+17/56 GiB (tier 32.1% < 40%) enables copy_back + true_partial_ram + scan_guard");
        const auto m_disjoint_partial = ds41_host_tier_mode(32 * GiB, 56 * GiB, 17 * GiB);
        check(m_disjoint_partial.disjoint_cb && m_disjoint_partial.copy_back && !m_disjoint_partial.true_partial_ram &&
                  m_disjoint_partial.partial_ram && m_disjoint_partial.scan_guard && !m_disjoint_partial.decode_exclusive,
              "32+17/56 GiB (tier 57.1% < 85%, combined 87.5% in [85%, 98%)) keeps scan_guard ON alongside disjoint copy-back");
        const auto m_disjoint_96 = ds41_host_tier_mode(55500 * MiB, 78000 * MiB, 13300 * MiB);
        check(m_disjoint_96.disjoint_cb && m_disjoint_96.copy_back && m_disjoint_96.scan_guard &&
                  !m_disjoint_96.decode_exclusive,
              ".11 TQLLM_HOST_TIER=96 (88.2% combined VRAM+HostTier) keeps scan_guard ON to prevent 84 GB/pass cyclic Belady thrash");
        const auto m_disjoint_full = ds41_host_tier_mode(38 * GiB, 56 * GiB, 17 * GiB);
        check(m_disjoint_full.disjoint_cb && m_disjoint_full.copy_back && !m_disjoint_full.true_partial_ram &&
                  m_disjoint_full.partial_ram && !m_disjoint_full.scan_guard && !m_disjoint_full.decode_exclusive,
              "38+17/56 GiB (tier 67.9% < 85%, combined 98.2% >= 98%) disables scan_guard when disjoint L1+L2 covers rank");
        const auto m_guard = ds41_host_tier_mode(48 * GiB, 56 * GiB, 17 * GiB);
        check(!m_guard.disjoint_cb && !m_guard.copy_back && !m_guard.true_partial_ram &&
                  !m_guard.partial_ram && m_guard.scan_guard && !m_guard.decode_exclusive,
              "48+17/56 GiB (tier 85.7% in [85%, 95%)) selects non-partial inclusive scan_guard with zero D2H copy_back");
        const auto m_full = ds41_host_tier_mode(54 * GiB, 56 * GiB, 17 * GiB);
        check(!m_full.disjoint_cb && !m_full.copy_back && !m_full.true_partial_ram &&
                  !m_full.partial_ram && !m_full.scan_guard && !m_full.decode_exclusive,
              "54+17/56 GiB (tier 96.4% >= 95%) disables all partial-RAM / scan_guard / copy_back flags");
    }
    check(ds41_host_tier_needs_scan_guard(94, 100) && !ds41_host_tier_needs_scan_guard(95, 100) &&
              ds41_host_tier_needs_scan_guard(18, 19) && !ds41_host_tier_needs_scan_guard(19, 19) &&
              !ds41_host_tier_needs_scan_guard(54 * GiB, 56 * GiB) &&
              !ds41_host_tier_needs_scan_guard(0, 56 * GiB),
          "scan_guard uses exact ceil(95%) boundary and disables when tier >= 95% or off");
    check(ds41_host_tier_partial_ram(18 * GiB, 56 * GiB, 17 * GiB) &&
              ds41_host_tier_needs_copy_back(18 * GiB, 56 * GiB, 17 * GiB),
          "RAM-starved 18+17/56 GiB (tier 32.1% < 40%) keeps exclusive copy_back enabled");
    check(!ds41_host_tier_partial_ram(0, 52 * GiB) && !ds41_host_tier_needs_copy_back(0, 52 * GiB),
          "disabled host tier disables partial_ram and copy_back");
    // 9c. WSL2 disables auto mode cleanly; explicit GiB cap overrides WSL guard; off disables everywhere:
    const auto tp_wsl = ds41_plan_host_tier(96 * GiB, 128 * GiB, 40 * GiB, 80 * GiB, 2, 2, 2 * GiB, {}, /*wsl=*/true);
    check(tp_wsl.want_bytes == 0 && tp_wsl.elastic_chunks == 0, "auto host tier disables cleanly under WSL2");
    const auto tp_wsl_cap = ds41_plan_host_tier(96 * GiB, 128 * GiB, 40 * GiB, 80 * GiB, 2, 2, 2 * GiB,
                                                ds41_parse_host_tier_env("24"), /*wsl=*/true);
    check(tp_wsl_cap.want_bytes == 12 * GiB && tp_wsl_cap.elastic_chunks == 24,
          "explicit TQLLM_HOST_TIER=<GiB> overrides WSL guard and caps total host RAM");
    const auto tp_off = ds41_plan_host_tier(96 * GiB, 128 * GiB, 40 * GiB, 80 * GiB, 2, 2, 2 * GiB,
                                            ds41_parse_host_tier_env("off"), /*wsl=*/false);
    check(tp_off.want_bytes == 0, "TQLLM_HOST_TIER=off disables host tier");
    // 9d. 32 GiB host reserves 4 GiB (min reserve) = 20 GiB usable (10 GiB/rank):
    const auto tp_32 = ds41_plan_host_tier(24 * GiB, 32 * GiB, 40 * GiB, 80 * GiB, 2, 2, 2 * GiB);
    check(tp_32.reserve_bytes == 4 * GiB && tp_32.want_bytes == 10 * GiB &&
          ds41_host_tier_needs_copy_back(tp_32.want_bytes, 40 * GiB),
          "32 GiB machine reserves 4 GiB and requires exclusive copy-back tier");
    const auto tp_16 = ds41_plan_host_tier(6 * GiB, 16 * GiB, 40 * GiB, 80 * GiB, 2, 2, 2 * GiB);
    check(tp_16.want_bytes == 0, "16 GiB machine below min_bytes cleanly disables host tier");
    // 9e. 4-GPU single-node and 2-node multi-node share correctly (60% cap = 76.8 GiB usable on 128 GiB):
    const auto tp_4g = ds41_plan_host_tier(96 * GiB, 128 * GiB, 30 * GiB, 100 * GiB, 4, 4, 2 * GiB);
    check(tp_4g.want_bytes == 23 * GiB, "4-GPU single-node splits proportionally by rank_experts / model_experts");
    const auto tp_mn = ds41_plan_host_tier(96 * GiB, 128 * GiB, 30 * GiB, 100 * GiB, 2, 4, 2 * GiB);
    check(tp_mn.want_bytes == 30 * GiB && !ds41_host_tier_needs_copy_back(tp_mn.want_bytes, 30 * GiB),
          "multi-node divides local RAM by local_ranks, caps at rank_experts, and disables copy_back when 100% covered");
    // 9f. Dynamic split slot estimation across 16/24/48/80 GB GPU clusters:
    const uint64_t non_exp = 11 * GiB;
    const uint64_t slot_sum = 250 * (uint64_t(1) << 20);  // 250 MiB across all layers for 1 slot/layer
    check(ds41_estimate_split_slots(27 * GiB, non_exp, slot_sum, 6, 384) == 65, "16 GB cluster estimates ~65 slots");
    check(ds41_estimate_split_slots(42 * GiB, non_exp, slot_sum, 6, 384) == 126, "24 GB cluster estimates ~126 slots");
    check(ds41_estimate_split_slots(150 * GiB, non_exp, slot_sum, 6, 384) == 384, "80 GB cluster clamps at n_experts");
    check(ds41_estimate_split_slots(0, non_exp, slot_sum, 6, 384) == 128, "zero budget falls back to 128 slots");
    // 9f2. Elastic split-slot slack lets prefer_clean_cuts land on zero-relay cut 20 (both 19->20 and 22->20),
    // while keeping full-VRAM clusters exact at n_experts:
    check(ds41_split_elastic_slots(150 * GiB, non_exp, slot_sum, 6, 384) == 384,
          "full-VRAM cluster keeps exact n_experts without elastic slack");
    {
        const uint64_t b0 = 21880ull * MiB, b1 = 22760ull * MiB, head_b = 450ull * MiB, dspark_b = 4180ull * MiB;
        const uint64_t slot_b = 450ull * MiB;  // ~450 MiB/slot across 40 layers (EXL3 2.68bpw scale)
        const uint64_t non_exp_40 = 4500ull * MiB;
        auto run_cut = [&](uint64_t extra_last) {
            const uint64_t b1_net = b1 - head_b - extra_last;
            const uint64_t tot_b = b0 + b1_net;
            const uint64_t sl = ds41_split_elastic_slots(tot_b, non_exp_40, slot_b, 6, 384);
            std::vector<uint64_t> cost(40, (non_exp_40 + sl * slot_b) / 40u);
            cost[1] += 200ull * MiB; cost[14] += 200ull * MiB;  // Engram layers slightly weight lower half
            auto bnd = bounds_by_budget(cost, {b0, b1_net}, {0, 0});
            prefer_clean_cuts(bnd, cost, {b0, b1_net}, {0, 0}, [](uint32_t c) { return c == 1 || c == 2 || c == 20; });
            return bnd[0];
        };
        check(run_cut(0) == 20 && run_cut(dspark_b) == 20,
              "elastic split-slot headroom lets prefer_clean_cuts land on clean cut 20 with and without DSpark");
    }
    // 9f3. Large model (> host_total) raises auto HostTier cap from 60% to memguard-safe 84% with 9% reserve:
    {
        const auto tp_big_free = ds41_plan_host_tier(120 * GiB, 128 * GiB, 84 * GiB, 168 * GiB, 2, 2, 2 * GiB);
        check(tp_big_free.want_bytes == 53 * GiB + 512 * MiB,
              "large model (> host_total) with ample free RAM uses 84% auto cap (53.5 GiB/rank)");
        const auto tp_big_tight = ds41_plan_host_tier(96 * GiB, 128 * GiB, 84 * GiB, 168 * GiB, 2, 2, 2 * GiB);
        check(tp_big_tight.want_bytes == 42 * GiB,
              "large model 84% auto cap still respects host_avail - 9% reserve_bytes");
        const auto tp_full_exceeds =
            ds41_plan_host_tier(120 * GiB, 125 * GiB, 56 * GiB, 112 * GiB, 2, 2, 2 * GiB,
                                {}, false, 0.0, 0.0, 0, true, /*model_exceeds_ram=*/true);
        check(tp_full_exceeds.want_bytes == 52 * GiB + 512 * MiB,
              "full model (> host RAM with dense/Engram even if experts <= RAM) uses 84% auto cap");
        check(ds41_host_tier_should_discard_pages(false, 52 * GiB + 512 * MiB, 56 * GiB, 112 * GiB, 125 * GiB, true),
              "model_exceeds_ram enables discard_pages even when tier covers >= 85% of experts");
        // .11 (128,668 MiB = 125.65 GiB total RAM, 120.3 GiB post-load avail, 280 GB DS41 UD-IQ2_XXS, 2x 512 MiB Engram):
        // default auto mode leaves >= 14.5 GiB unpinned RAM (safely above tq-memguard's 10,240 MiB floor) while
        // pinning >= 103.5 GiB across 2 ranks (~99.5-100% combined VRAM+HostTier residency).
        const size_t total_11 = 128668ull * MiB;
        const size_t avail_11 = 123187ull * MiB;  // ~120.30 GiB post-load before Pass-2 attach
        double w0_11 = 0.0, tw0_11 = 0.0, w1_11 = 0.0, tw1_11 = 0.0;
        ds41_host_tier_deficit_weights(68 * GiB, 135 * GiB, 16 * GiB, 2, w0_11, tw0_11);
        ds41_host_tier_deficit_weights(67 * GiB, 135 * GiB, 15 * GiB, 2, w1_11, tw1_11);
        const auto p0_11 = ds41_plan_host_tier(avail_11, total_11, 68 * GiB, 135 * GiB, 2, 2, 2 * GiB,
                                               {}, false, w0_11, tw0_11, 512 * MiB, true, true);
        const auto p1_11 = ds41_plan_host_tier(avail_11, total_11, 67 * GiB, 135 * GiB, 2, 2, 2 * GiB,
                                               {}, false, w1_11, tw1_11, 512 * MiB, true, true);
        std::vector<Ds41HostTierBudget> b_11 = {
            {p0_11.elastic_chunks, 4, uint64_t(avail_11), p0_11.reserve_bytes, uint64_t(512 * MiB), p0_11.chunk_bytes, p0_11.host_cap_bytes},
            {p1_11.elastic_chunks, 4, uint64_t(avail_11), p1_11.reserve_bytes, uint64_t(512 * MiB), p1_11.chunk_bytes, p1_11.host_cap_bytes},
        };
        const auto sc_11 = ds41_host_tier_startup_caps(b_11);
        const size_t pinned_11 = size_t(sc_11[0] + sc_11[1]) * (512 * MiB);
        check(p0_11.reserve_bytes >= 11 * GiB &&
                  pinned_11 >= 103 * GiB + 512 * MiB && pinned_11 <= 104 * GiB + 512 * MiB &&
                  avail_11 - pinned_11 >= 15 * GiB,
              ".11 default auto HostTier pins ~104 GiB while leaving >= 15 GiB post-load headroom above 10 GiB memguard");
    }
    check(ds41_balanced_prefill_window(8318, 4096, 64, 8192) == 4159 &&
          ds41_balanced_prefill_window(8318, 8192, 64, 8192) == 4159 &&
          ds41_balanced_prefill_window(4096, 4096, 64, 8192) == 4096 &&
          ds41_balanced_prefill_window(12000, 4096, 64, 8192) == 4000 &&
          ds41_balanced_prefill_window(192, 128, 64, 8192) == 128,
          "balanced prefill window absorbs small tails and equalizes multi-window splits");
    // 9g. Prefill window limit: allows up to kDs41PlanPrefillMax (16384) with >=25% banks or partial-RAM + sufficient
    // host tier; multi-GPU --split layer (split_world > 1) caps at 4096 when experts fit in VRAM+RAM:
    auto lin_work = [](int w) -> size_t { return size_t(w) * (256u << 10); };  // 256 KiB/tok -> 4096=1G, 8192=2G, 16384=4G
    check(ds41_prefill_window_limit(409600, 0, 64, lin_work, 384, 120, 8 * GiB, 4 * GiB, 1) == 16384,
          "single-GPU wide (>=25%) banks + sufficient host tier allow 16384-token 1-pass prefill");
    check(ds41_prefill_window_limit(409600, 0, 64, lin_work, 384, 120, 8 * GiB, 4 * GiB, 2) == 4096,
          "multi-GPU layer-split caps prefill window at 4096 when experts fit in VRAM+RAM");
    check(ds41_prefill_window_limit(409600, 0, 64, lin_work, 384, 80, 8 * GiB, 4 * GiB, 2, /*partial_ram=*/true) == 16384,
          "multi-GPU partial-RAM large model allows 16384-token 1-pass prefill to avoid double expert sweeps");
    check(ds41_prefill_window_limit(409600, 0, 64, lin_work, 384, 80, 0, 4 * GiB, 2, /*partial_ram=*/true) == 4096,
          "multi-GPU partial-RAM without host tier keeps 4096 cap");
    check(ds41_prefill_window_limit(409600, 2 * GiB, 64, lin_work, 384, 384, 0, 0, 2) == 4096,
          "multi-GPU layer-split keeps 4096 micro-batches even with free headroom when not partial-RAM");
    check(ds41_prefill_window_limit(409600, 0, 64, lin_work, 384, 120, 0, 4 * GiB, 1) == 4096,
          "without host tier, borrowed prefill caps at 4096 tokens");
    check(ds41_prefill_window_limit(409600, 0, 64, lin_work, 384, 120, 2 * GiB, 4 * GiB, 1) == 4096,
          "host tier smaller than borrowed bytes caps prefill at 4096 tokens");
    check(ds41_prefill_window_limit(409600, 0, 64, lin_work, 384, 64, 8 * GiB, 4 * GiB, 1) == 4096,
          "narrow (<25%) banks cap borrowed prefill at 4096 tokens");
    check(ds41_prefill_window_limit(409600, 4 * GiB, 64, lin_work, 384, 384, 0, 0, 1) == 16384,
          "single-GPU large free headroom allows 16384-token prefill without borrowing");
    // 9h. Time-budgeted peer drip adapts to relay wait and refill bandwidth:
    const size_t slot_b = 8 * MiB;
    check(ds41_peer_drip_budget(0.0, 0.0, slot_b, true) == 6 * slot_b &&
          ds41_peer_drip_budget(0.0, 0.0, slot_b, false) == 3 * slot_b,
          "unmeasured peer drip starts with conservative fallback");
    check(ds41_peer_drip_budget(10000.0, 8000.0, slot_b, true) == 56000000u,
          "10 ms peer wait at 8 GB/s budgets 56 MB (70% of wait window)");
    check(ds41_peer_drip_budget(100.0, 1000.0, slot_b, false) == slot_b,
          "short peer wait floors at one expert slot");
    check(ds41_peer_drip_budget(100000.0, 20000.0, slot_b, true) == size_t(kDs41PeerDripExpertsTier) * slot_b,
          "long peer wait clamps to tier ceiling");
    // 9i. Live sub-lot slicing re-checks residency before each prepare so evictions by sub-lot k cap sub-lot k+1:
    {
        const std::vector<int> lot = {0, 1, 2, 3, 4, 5, 6, 7};
        // Initially {4,5,6,7} are resident, {0,1,2,3} miss; cap = 2 misses/sub-lot.
        std::vector<uint8_t> res = {0, 0, 0, 0, 1, 1, 1, 1};
        size_t cur = 0;
        const auto s0 = ds41_take_live_sublot(lot, cur, 2, [&](int e) { return res[size_t(e)] != 0; });
        check(s0 == (std::vector<int>{0, 1}) && cur == 2, "first live sub-lot stops at 2 misses");
        // Preparing s0={0,1} evicts {4,5} from the bank before s1 is built:
        res[0] = res[1] = 1;
        res[4] = res[5] = 0;
        const auto s1 = ds41_take_live_sublot(lot, cur, 2, [&](int e) { return res[size_t(e)] != 0; });
        check(s1 == (std::vector<int>{2, 3}) && cur == 4, "second live sub-lot stops before newly evicted 4");
        // Preparing s1={2,3} evicts {6,7} as well:
        res[2] = res[3] = 1;
        res[6] = res[7] = 0;
        const auto s2 = ds41_take_live_sublot(lot, cur, 2, [&](int e) { return res[size_t(e)] != 0; });
        const auto s3 = ds41_take_live_sublot(lot, cur, 2, [&](int e) { return res[size_t(e)] != 0; });
        check(s2 == (std::vector<int>{4, 5}) && s3 == (std::vector<int>{6, 7}) && cur == lot.size(),
              "subsequent live sub-lots re-check residency and stay within max_miss_lot=2");
    }
    // 9j. SuffixCopy env parser, adaptive budget, verify Split-K splits, OA dmap, safe verify-token check, and dedup maps:
    check(kDs41DefaultSuffixDraft == 6, "default SuffixCopy max draft is 6");
    check(ds41_suffix_draft_budget(3, 1, 6, 6, 0) == 0 &&
          ds41_suffix_draft_budget(6, 2, 0, 6, 0) == 0 &&
          ds41_suffix_draft_budget(4, 2, 3, 6, 5) == 3 &&
          ds41_suffix_draft_budget(4, 1, 6, 6, 0) == 2 &&
          ds41_suffix_draft_budget(6, 1, 6, 6, 1) == 2 &&
          ds41_suffix_draft_budget(7, 1, 6, 6, 2) == 0 &&
          ds41_suffix_draft_budget(8, 1, 6, 6, 2) == 3 &&
          ds41_suffix_draft_budget(12, 1, 6, 6, 5) == 5 &&
          ds41_suffix_draft_budget(16, 1, 6, 6, 5) == 6 &&
          ds41_suffix_draft_budget(24, 1, 6, 3, 0) == 3,
          "adaptive SuffixCopy draft budget enforces unanimous consensus and backs off on weak streaks");
    check(ds41_verify_attn_splits(64, 82, 1, 32) == 0 && ds41_verify_attn_splits(64, 82, 2, 32) == 8 &&
          ds41_verify_attn_splits(64, 82, 5, 32) == 6 && ds41_verify_attn_splits(64, 82, 8, 32) == 4 &&
          ds41_verify_attn_splits(64, 82, 4, 64) == 8 && ds41_verify_attn_splits(64, 82, 8, 64) == 6 &&
          ds41_verify_attn_splits(64, 0, 4, 64) == 8 && ds41_verify_attn_splits(64, 82, 9, 64) == 0 &&
          ds41_verify_attn_splits(64, 82, 5, 8) == 0,
          "verify Split-K splits cap at 8 while fitting inside attn_split_cap");
    {
        const auto dm = ds41_build_oa_group_dmap(8, 5);
        check(dm.size() == 8u * size_t(kDs41VerifyDedupStride) &&
              dm[0] == 0 && dm[1] == 5 && dm[2] == 0 && dm[6] == 32 &&
              dm[size_t(3) * size_t(kDs41VerifyDedupStride) + 0] == 3 &&
              dm[size_t(3) * size_t(kDs41VerifyDedupStride) + 1] == 5 &&
              dm[size_t(3) * size_t(kDs41VerifyDedupStride) + 2 + 4] == 4 * 8 + 3 &&
              dm[size_t(3) * size_t(kDs41VerifyDedupStride) + 2 + kDs41VerifyDedupCols + 4] == 4 * 8 + 3,
              "ds41_build_oa_group_dmap maps (token, group) -> t * groups + g");
    }
    check(ds41_parse_suffix_draft_env(nullptr) == kDs41DefaultSuffixDraft &&
          ds41_parse_suffix_draft_env("") == kDs41DefaultSuffixDraft &&
          ds41_parse_suffix_draft_env("AUTO") == kDs41DefaultSuffixDraft &&
          ds41_parse_suffix_draft_env("off") == 0 &&
          ds41_parse_suffix_draft_env("0") == 0 &&
          ds41_parse_suffix_draft_env("false") == 0 &&
          ds41_parse_suffix_draft_env("no") == 0 &&
          ds41_parse_suffix_draft_env("1") == 1 &&
          ds41_parse_suffix_draft_env(" 7 ") == 7,
          "TQLLM_DS41_SUFFIX_DRAFT parser handles auto, off/0/false/no, and 1..7");
    for (const char *bad : {"8", "-1", "3x", "abc"}) {
        bool threw = false;
        try { (void) ds41_parse_suffix_draft_env(bad); } catch (const std::invalid_argument &) { threw = true; }
        check(threw, "TQLLM_DS41_SUFFIX_DRAFT parser rejects out-of-range/malformed values");
    }
    check(ds41_parse_dspark_conf_env(nullptr) < 0.0f &&
          ds41_parse_dspark_conf_env("") < 0.0f &&
          ds41_parse_dspark_conf_env("auto") < 0.0f &&
          ds41_parse_dspark_conf_env(" AUTO ") < 0.0f &&
          ds41_parse_dspark_conf_env("off") == 0.0f &&
          ds41_parse_dspark_conf_env("0") == 0.0f &&
          ds41_parse_dspark_conf_env(" 0.65 ") == 0.65f &&
          ds41_parse_dspark_conf_env("1.0") == 1.0f,
          "TQLLM_DS41_DSPARK_CONF parser handles auto, off/0 and [0.0, 1.0]");
    // Single/multi-GPU CPU-offload planner: exact VRAM boundary, host headroom, and overflow safety.
    {
        constexpr uint64_t GiB = uint64_t(1) << 30;
        // 2x3090 partial VRAM + 125 GiB RAM -> offload enabled.
        check(ds41_should_offload_dspark_experts(true, 8 * GiB, 7 * GiB, 220 * GiB, 34 * GiB, 100 * GiB),
              "offloads DSpark experts when target routed experts exceed available VRAM and host RAM has headroom");
        // Full-VRAM GPU where target fits with DSpark GPU-resident -> keep on GPU.
        check(!ds41_should_offload_dspark_experts(true, 8 * GiB, 7 * GiB, 120 * GiB, 160 * GiB, 100 * GiB),
              "keeps DSpark experts on GPU when target model fits in VRAM");
        // Insufficient host RAM (<= 2 * routed + 4 GiB) -> keep on GPU.
        check(!ds41_should_offload_dspark_experts(true, 8 * GiB, 7 * GiB, 220 * GiB, 34 * GiB, 18 * GiB),
              "refuses DSpark CPU offload when host RAM headroom <= 2*routed + 4 GiB");
        // Unsupported format or overflow guard -> keep on GPU.
        check(!ds41_should_offload_dspark_experts(false, 8 * GiB, 7 * GiB, 220 * GiB, 34 * GiB, 100 * GiB) &&
              !ds41_should_offload_dspark_experts(true, 7 * GiB, 7 * GiB, 220 * GiB, 34 * GiB, 100 * GiB) &&
              !ds41_should_offload_dspark_experts(true, std::numeric_limits<uint64_t>::max(),
                                                  std::numeric_limits<uint64_t>::max() - 1,
                                                  220 * GiB, 34 * GiB, std::numeric_limits<uint64_t>::max()),
              "offload planner rejects unsupported formats, invalid sizes, and uint64 overflow");
        // GPU-capable DSpark with target CPU-lane (unified max(10 GiB, 1.5x routed) last-rank VRAM rule):
        // - EXL3 DSpark (3 GiB routed) on 24 GiB GPU (18 GiB left): stays GPU-resident!
        check(!ds41_should_offload_dspark_experts(true, 4 * GiB, 3 * GiB, 220 * GiB, 36 * GiB, 100 * GiB,
                                                  /*gpu_experts_supported=*/true, /*target_cpu_lane=*/true,
                                                  /*last_rank_avail_vram=*/18 * GiB),
              "EXL3 DSpark stays GPU-resident when target has CPU-lane and last rank keeps >= max(10 GiB, 1.5x routed)");
        // - Target lacks CPU-lane (e.g. UD-IQ1_S + EXL3 DSpark): still offload to protect target VRAM & layer split!
        check(ds41_should_offload_dspark_experts(true, 4 * GiB, 3 * GiB, 140 * GiB, 36 * GiB, 100 * GiB,
                                                 /*gpu_experts_supported=*/true, /*target_cpu_lane=*/false,
                                                 /*last_rank_avail_vram=*/18 * GiB),
              "EXL3 DSpark still offloads when target lacks CPU-lane (e.g. UD-IQ1_S)");
        // - Tight VRAM on last rank (< 10 GiB, e.g. 16 GiB GPU): still offload to avoid starving banks!
        check(ds41_should_offload_dspark_experts(true, 4 * GiB, 3 * GiB, 220 * GiB, 20 * GiB, 100 * GiB,
                                                 /*gpu_experts_supported=*/true, /*target_cpu_lane=*/true,
                                                 /*last_rank_avail_vram=*/9 * GiB),
              "EXL3 DSpark offloads when last rank VRAM after DSpark < max(10 GiB, 1.5x routed)");
        // - GGUF MXFP4/BF16 DSpark (~7 GiB routed):
        //   * Target has CPU-lane + last rank retains >= max(10 GiB, 1.5x routed): keep GPU-resident!
        check(!ds41_should_offload_dspark_experts(true, 8 * GiB, 7 * GiB, 220 * GiB, 34 * GiB, 100 * GiB,
                                                  /*gpu_experts_supported=*/true, /*target_cpu_lane=*/true,
                                                  /*last_rank_avail_vram=*/13 * GiB),
              "MXFP4 DSpark stays GPU-resident when target has CPU-lane and last rank keeps >= max(10 GiB, 1.5x routed)");
        //   * Target lacks CPU-lane (e.g. UD-IQ1_S): still offload to protect target VRAM!
        check(ds41_should_offload_dspark_experts(true, 8 * GiB, 7 * GiB, 140 * GiB, 34 * GiB, 100 * GiB,
                                                 /*gpu_experts_supported=*/true, /*target_cpu_lane=*/false,
                                                 /*last_rank_avail_vram=*/13 * GiB),
              "MXFP4 DSpark still offloads when target lacks CPU-lane");
        //   * Tight VRAM on last rank (< max(10 GiB, 1.5x routed), e.g. 16 GiB GPU): still offload!
        check(ds41_should_offload_dspark_experts(true, 8 * GiB, 7 * GiB, 220 * GiB, 20 * GiB, 100 * GiB,
                                                 /*gpu_experts_supported=*/true, /*target_cpu_lane=*/true,
                                                 /*last_rank_avail_vram=*/10 * GiB),
              "MXFP4 DSpark offloads when last rank VRAM after DSpark < max(10 GiB, 1.5x routed)");
        // - CPU-only DSpark format (e.g. GGML NVFP4 type 40: gpu_experts_supported=false):
        //   must offload whenever host RAM allows, even when target has CPU-lane or fits in VRAM!
        check(ds41_should_offload_dspark_experts(true, 4 * GiB, 3 * GiB, 220 * GiB, 36 * GiB, 100 * GiB,
                                                 /*gpu_experts_supported=*/false, /*target_cpu_lane=*/true,
                                                 /*last_rank_avail_vram=*/18 * GiB),
              "CPU-only DSpark format (e.g. GGML NVFP4) offloads even when target has CPU-lane and ample VRAM");
        check(ds41_should_offload_dspark_experts(true, 4 * GiB, 3 * GiB, 20 * GiB, 36 * GiB, 100 * GiB,
                                                 /*gpu_experts_supported=*/false, /*target_cpu_lane=*/false,
                                                 /*last_rank_avail_vram=*/18 * GiB),
              "CPU-only DSpark format offloads even when target fits in VRAM");
        check(!ds41_should_offload_dspark_experts(true, 4 * GiB, 3 * GiB, 220 * GiB, 36 * GiB, 8 * GiB,
                                                  /*gpu_experts_supported=*/false, /*target_cpu_lane=*/true,
                                                  /*last_rank_avail_vram=*/18 * GiB),
              "CPU-only DSpark format still respects host RAM headroom guard");
    }
    for (const char *bad : {"-0.1", "1.01", "0.5x", "nan", "inf", "abc"}) {
        bool threw = false;
        try { (void) ds41_parse_dspark_conf_env(bad); } catch (const std::invalid_argument &) { threw = true; }
        check(threw, "TQLLM_DS41_DSPARK_CONF parser rejects out-of-range/malformed values");
    }
    check(ds41_can_verify_tokens(1, 64, 512) &&
          !ds41_can_verify_tokens(2, 512, 512) &&
          !ds41_can_verify_tokens(5, 516, 512) &&
          ds41_can_verify_tokens(5, 517, 512) &&
          !ds41_can_verify_tokens(0, 1024, 512) &&
          !ds41_can_verify_tokens(kDs41VerifyMax + 1, 1024, 512),
          "ds41_can_verify_tokens enforces SWA ring rollback slack");
    {
        // n=4 tokens, K=3 -> 12 assignments with shared hit slots (2, 7) and shared miss slot (5):
        const std::vector<int> slots = {2, 5, 7, 5, 2, 7, 7, 2, 5, 2, 9, 5};
        const std::vector<uint8_t> missed = {0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1};
        const auto dp = ds41_build_verify_dedup_maps(slots, missed, 4, 3);
        check(dp.hit_groups == 2 && dp.miss_groups == 2 && dp.hit_asgs == 7 && dp.miss_asgs == 5,
              "verify dedup plan separates hit and miss groups with exact assignment counts");
        check(dp.gu_map.size() == size_t(dp.hit_groups + dp.miss_groups) * size_t(kDs41VerifyDedupStride) &&
              dp.dn_map.size() == dp.gu_map.size(),
              "verify dedup maps have matching stride sizing");
        std::vector<int> contig(2u * size_t(12) * size_t(kDs41VerifyDedupStride) + 1u, -77);
        const auto dc = ds41_fill_verify_dedup_maps(slots.data(), missed.data(), 4, 3, contig.data());
        check(dc.hit_groups == dp.hit_groups && dc.miss_groups == dp.miss_groups &&
              dc.hit_asgs == dp.hit_asgs && dc.miss_asgs == dp.miss_asgs && dc.gu_ints == dp.gu_map.size() &&
              std::equal(dp.gu_map.begin(), dp.gu_map.end(), contig.begin()) &&
              std::equal(dp.dn_map.begin(), dp.dn_map.end(), contig.begin() + ptrdiff_t(dc.gu_ints)) &&
              contig[2u * dc.gu_ints] == -77,
              "ds41_fill_verify_dedup_maps matches ds41_build_verify_dedup_maps with sentinel intact");
        // Partial -1 skips, all -1, total=144 > 128 heap fallback, and null/zero/overflow rejection.
        const std::vector<int> p_slots = {-1, 4, -1, 4, 9, -1}, all_skip(6, -1);
        const std::vector<uint8_t> p_missed = {0, 0, 1, 0, 1, 0};
        std::vector<int> p_buf(2u * size_t(6) * size_t(kDs41VerifyDedupStride) + 1u, -55);
        const auto pc = ds41_fill_verify_dedup_maps(p_slots.data(), p_missed.data(), 2, 3, p_buf.data());
        const auto sc = ds41_fill_verify_dedup_maps(all_skip.data(), p_missed.data(), 2, 3, p_buf.data());
        check(pc.hit_groups == 1 && pc.miss_groups == 1 && pc.hit_asgs == 2 && pc.miss_asgs == 1 &&
              pc.gu_ints == 2u * size_t(kDs41VerifyDedupStride) && p_buf[2u * pc.gu_ints] == -55 && sc.gu_ints == 0,
              "ds41_fill_verify_dedup_maps handles partial and all -1 skips cleanly");
        constexpr int hn = 24, hK = 6, htot = hn * hK;
        std::vector<int> h_slots(static_cast<size_t>(htot));
        std::vector<uint8_t> h_missed(static_cast<size_t>(htot));
        for (int a = 0; a < htot; ++a) {
            h_slots[size_t(a)] = (a % 7 == 0) ? -1 : (a % 5);
            h_missed[size_t(a)] = uint8_t((a % 3) == 0);
        }
        std::vector<int> h_buf(2u * size_t(htot) * size_t(kDs41VerifyDedupStride) + 1u, -33);
        const auto hc = ds41_fill_verify_dedup_maps(h_slots.data(), h_missed.data(), hn, hK, h_buf.data());
        const int active_exp = int(std::count_if(h_slots.begin(), h_slots.end(), [](int s) { return s >= 0; }));
        check(hc.hit_asgs + hc.miss_asgs == active_exp && hc.gu_ints > 0 && h_buf[2u * hc.gu_ints] == -33 &&
              ds41_fill_verify_dedup_maps(nullptr, p_missed.data(), 2, 3, p_buf.data()).gu_ints == 0 &&
              ds41_fill_verify_dedup_maps(p_slots.data(), nullptr, 2, 3, p_buf.data()).gu_ints == 0 &&
              ds41_fill_verify_dedup_maps(p_slots.data(), p_missed.data(), 0, 3, p_buf.data()).gu_ints == 0 &&
              ds41_fill_verify_dedup_maps(p_slots.data(), p_missed.data(), std::numeric_limits<int>::max(), 2, p_buf.data()).gu_ints == 0,
              "ds41_fill_verify_dedup_maps handles heap fallback (144>128) and invalid/overflow inputs");
        std::vector<int> seen_asg(12, 0), seen_compact(12, 0);
        for (int g = 0; g < dp.hit_groups + dp.miss_groups; ++g) {
            const size_t base = size_t(g) * size_t(kDs41VerifyDedupStride);
            const int sl = dp.gu_map[base + 0], cnt = dp.gu_map[base + 1];
            check(dp.dn_map[base + 0] == sl && dp.dn_map[base + 1] == cnt && cnt >= 1 && cnt <= kDs41VerifyDedupCols,
                  "gu_map and dn_map share slot and count");
            for (int c = 0; c < cnt; ++c) {
                const int tok = dp.gu_map[base + 2 + size_t(c)];
                const int idx = dp.gu_map[base + 2 + size_t(kDs41VerifyDedupCols) + size_t(c)];
                const int dn_in = dp.dn_map[base + 2 + size_t(c)];
                const int asg = dp.dn_map[base + 2 + size_t(kDs41VerifyDedupCols) + size_t(c)];
                check(idx == dn_in && tok == asg / 3 && slots[size_t(asg)] == sl,
                      "verify dedup mapping preserves token->compact->assignment correspondence");
                if (g < dp.hit_groups) check(idx < dp.hit_asgs && missed[size_t(asg)] == 0, "hit phase stays in [0..hit_asgs)");
                else check(idx >= dp.hit_asgs && missed[size_t(asg)] == 1, "miss phase stays in [hit_asgs..total)");
                ++seen_asg[size_t(asg)];
                ++seen_compact[size_t(idx)];
            }
        }
        check(std::all_of(seen_asg.begin(), seen_asg.end(), [](int v) { return v == 1; }) &&
              std::all_of(seen_compact.begin(), seen_compact.end(), [](int v) { return v == 1; }),
              "every assignment and compact slot appears exactly once");
        // >8 assignments sharing one slot splits into chunks of at most kDs41VerifyDedupCols (8):
        const std::vector<int> dup_slots(10, 3);
        const std::vector<uint8_t> dup_missed(10, 0);
        const auto dp2 = ds41_build_verify_dedup_maps(dup_slots, dup_missed, 5, 2);
        check(dp2.hit_groups == 2 && dp2.miss_groups == 0 && dp2.hit_asgs == 10 &&
              dp2.gu_map[1] == 8 && dp2.gu_map[size_t(kDs41VerifyDedupStride) + 1] == 2,
              "verify dedup chunks >8 duplicate assignments into groups of <=8");

        // A8 verify dedup map builder (identity assignment output + hit/miss slot masks):
        {
            const std::vector<int> a8_slots = {2, 5, -1, 5, 2, 7, 7, -1, 5, 2, 9, 5};
            const std::vector<uint8_t> a8_missed = {0, 1, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1};
            constexpr int a8_n = 4, a8_k = 3, a8_tot = a8_n * a8_k;
            std::vector<int> a8_buf(size_t(a8_tot) * (2u + size_t(kDs41VerifyDedupStride)) + 1u, -99);
            const auto ac = ds41_fill_a8_verify_dedup_maps(a8_slots.data(), a8_missed.data(), a8_n, a8_k, a8_buf.data());
            check(ac.hit_groups == 2 && ac.miss_groups == 2 && ac.hit_asgs == 5 && ac.miss_asgs == 5 &&
                  ac.gu_ints == 4u * size_t(kDs41VerifyDedupStride) &&
                  a8_buf[2u * size_t(a8_tot) + ac.gu_ints] == -99,
                  "ds41_fill_a8_verify_dedup_maps counts hit/miss groups and keeps sentinel intact");
            for (int a = 0; a < a8_tot; ++a) {
                const int want_hit = (a8_slots[size_t(a)] >= 0 && !a8_missed[size_t(a)]) ? a8_slots[size_t(a)] : -1;
                const int want_miss = (a8_slots[size_t(a)] >= 0 && a8_missed[size_t(a)]) ? a8_slots[size_t(a)] : -1;
                check(a8_buf[size_t(a)] == want_hit && a8_buf[size_t(a8_tot) + size_t(a)] == want_miss,
                      "ds41_fill_a8_verify_dedup_maps writes exact hit/miss slot masks");
            }
            std::vector<int> seen(size_t(a8_tot), 0);
            const int *gm = a8_buf.data() + 2 * a8_tot;
            for (int g = 0; g < ac.hit_groups + ac.miss_groups; ++g) {
                const size_t base = size_t(g) * size_t(kDs41VerifyDedupStride);
                const int sl = gm[base + 0], cnt = gm[base + 1];
                check(sl >= 0 && cnt >= 1 && cnt <= kDs41VerifyDedupCols, "A8 dedup group header valid");
                if (cnt < 1 || cnt > kDs41VerifyDedupCols) continue;
                for (int c = 0; c < cnt; ++c) {
                    const int tok = gm[base + 2 + size_t(c)];
                    const int asg = gm[base + 2 + size_t(kDs41VerifyDedupCols) + size_t(c)];
                    check(asg >= 0 && asg < a8_tot && tok == asg / a8_k && a8_slots[size_t(asg)] == sl &&
                          ((g < ac.hit_groups) ? (a8_missed[size_t(asg)] == 0) : (a8_missed[size_t(asg)] == 1)),
                          "A8 dedup entry preserves token, identity assignment index, and phase");
                    if (asg >= 0 && asg < a8_tot) ++seen[size_t(asg)];
                }
            }
            for (int a = 0; a < a8_tot; ++a)
                check(seen[size_t(a)] == (a8_slots[size_t(a)] >= 0 ? 1 : 0),
                      "A8 dedup covers every active assignment once and skips -1");
            // All-misses (hit_groups == 0): hit_slots all -1, miss groups start at offset 0.
            const std::vector<int> miss_slots = {4, -1, 4, 9, 4, 9};
            const std::vector<uint8_t> all_miss(6, 1);
            std::vector<int> mbuf(size_t(6) * (2u + size_t(kDs41VerifyDedupStride)) + 1u, -66);
            const auto ac_miss = ds41_fill_a8_verify_dedup_maps(miss_slots.data(), all_miss.data(), 2, 3, mbuf.data());
            check(ac_miss.hit_groups == 0 && ac_miss.miss_groups == 2 && ac_miss.hit_asgs == 0 && ac_miss.miss_asgs == 5 &&
                  ac_miss.gu_ints == 2u * size_t(kDs41VerifyDedupStride) && mbuf[12u + ac_miss.gu_ints] == -66 &&
                  std::all_of(mbuf.begin(), mbuf.begin() + 6, [](int v) { return v == -1; }) &&
                  std::equal(miss_slots.begin(), miss_slots.end(), mbuf.begin() + 6) &&
                  mbuf[12] == 4 && mbuf[13] == 3 && mbuf[12 + kDs41VerifyDedupStride] == 9 &&
                  mbuf[13 + kDs41VerifyDedupStride] == 2,
                  "ds41_fill_a8_verify_dedup_maps handles all-miss batches with miss groups at offset 0");
            // Large heap-fallback batch (n=64, K=8, total=512 > 128) with sparse -1 slots and mixed phases.
            constexpr int ln = 64, lK = 8, ltot = ln * lK;
            std::vector<int> l_slots(static_cast<size_t>(ltot)), l_seen(static_cast<size_t>(ltot), 0);
            std::vector<uint8_t> l_missed(static_cast<size_t>(ltot));
            int l_active = 0;
            for (int a = 0; a < ltot; ++a) {
                l_slots[size_t(a)] = (a % 11 == 0) ? -1 : (a % 19);
                l_missed[size_t(a)] = uint8_t((a % 5) == 0);
                if (l_slots[size_t(a)] >= 0) ++l_active;
            }
            std::vector<int> lbuf(size_t(ltot) * (2u + size_t(kDs41VerifyDedupStride)) + 1u, -44);
            const auto ac_big = ds41_fill_a8_verify_dedup_maps(l_slots.data(), l_missed.data(), ln, lK, lbuf.data());
            const int *lgm = lbuf.data() + 2 * ltot;
            for (int g = 0; g < ac_big.hit_groups + ac_big.miss_groups; ++g) {
                const size_t base = size_t(g) * size_t(kDs41VerifyDedupStride);
                const int sl = lgm[base + 0], cnt = lgm[base + 1];
                if (cnt < 1 || cnt > kDs41VerifyDedupCols) { check(false, "large A8 dedup group count"); continue; }
                for (int c = 0; c < cnt; ++c) {
                    const int tok = lgm[base + 2 + size_t(c)];
                    const int asg = lgm[base + 2 + size_t(kDs41VerifyDedupCols) + size_t(c)];
                    if (asg >= 0 && asg < ltot && tok == asg / lK && l_slots[size_t(asg)] == sl &&
                        ((g < ac_big.hit_groups) ? (l_missed[size_t(asg)] == 0) : (l_missed[size_t(asg)] == 1)))
                        ++l_seen[size_t(asg)];
                }
            }
            bool l_exact = (ac_big.hit_asgs + ac_big.miss_asgs == l_active && ac_big.hit_groups > 0 &&
                            ac_big.miss_groups > 0 && lbuf[2u * size_t(ltot) + ac_big.gu_ints] == -44);
            for (int a = 0; a < ltot && l_exact; ++a) l_exact = (l_seen[size_t(a)] == (l_slots[size_t(a)] >= 0 ? 1 : 0));
            check(l_exact, "ds41_fill_a8_verify_dedup_maps handles n=64 K=8 (512>128) heap fallback with sparse -1");
            // Null missed treats all non-negative slots as hits; >8 duplicates chunk cleanly; all -1 / invalid -> 0.
            std::vector<int> dup_buf(size_t(10) * (2u + size_t(kDs41VerifyDedupStride)) + 1u, -88);
            const auto ac_null = ds41_fill_a8_verify_dedup_maps(dup_slots.data(), nullptr, 5, 2, dup_buf.data());
            const auto ac_skip = ds41_fill_a8_verify_dedup_maps(all_skip.data(), nullptr, 2, 3, a8_buf.data());
            check(ac_null.hit_groups == 2 && ac_null.miss_groups == 0 && ac_null.hit_asgs == 10 &&
                  dup_buf[2u * 10u + 1u] == 8 && dup_buf[2u * 10u + size_t(kDs41VerifyDedupStride) + 1u] == 2 &&
                  dup_buf[2u * 10u + ac_null.gu_ints] == -88 &&
                  std::all_of(dup_buf.begin(), dup_buf.begin() + 10, [](int v) { return v == 3; }) &&
                  std::all_of(dup_buf.begin() + 10, dup_buf.begin() + 20, [](int v) { return v == -1; }) &&
                  ac_skip.gu_ints == 0 &&
                  ds41_fill_a8_verify_dedup_maps(nullptr, nullptr, 2, 3, a8_buf.data()).gu_ints == 0 &&
                  ds41_fill_a8_verify_dedup_maps(dup_slots.data(), nullptr, 5, 2, nullptr).gu_ints == 0 &&
                  ds41_fill_a8_verify_dedup_maps(dup_slots.data(), nullptr, 0, 2, dup_buf.data()).gu_ints == 0 &&
                  ds41_fill_a8_verify_dedup_maps(dup_slots.data(), nullptr, 5, 0, dup_buf.data()).gu_ints == 0 &&
                  ds41_fill_a8_verify_dedup_maps(dup_slots.data(), nullptr, std::numeric_limits<int>::max(), 2, dup_buf.data()).gu_ints == 0,
                  "ds41_fill_a8_verify_dedup_maps handles null missed, >8 chunking, all -1, and invalid args");
        }
    }
    // 9k. ExpertHeatPolicy symmetric online regret & multi-token verify scaling:
    //     - cold misses outside both short_h and long_h top-cap leave w_long unchanged (zero regret);
    //     - recency-only misses lower w_long by 0.04 / n_tokens; frequency-only hits raise w_long;
    //     - n>1 verify suppresses single-token burst decay on long_h.
    {
        ExpertHeatPolicy p1, p5;
        p1.init(1, 32);
        p5.init(1, 32);
        p1.w_long[0] = p5.w_long[0] = 0.80f;
        for (int e = 0; e < 16; ++e) p1.long_h[size_t(e)] = p5.long_h[size_t(e)] = 10.f;
        for (int e = 0; e < 11; ++e) p1.short_h[size_t(e)] = p5.short_h[size_t(e)] = 5.f;
        // Experts 20..24 are recency-hot (in short_h top-16) but frequency-cold (outside long_h top-16).
        for (int e = 20; e < 25; ++e) p1.short_h[size_t(e)] = p5.short_h[size_t(e)] = 10.f;
        std::vector<int> sl(16);
        std::iota(sl.begin(), sl.end(), 0);
        std::vector<uint64_t> ag(16, 100);
        std::vector<uint8_t> pr1, pr5;
        bool lru1 = false, lru5 = false;
        // First check zero-regret invariance on purely cold misses (26..30 outside both top-16 sets).
        p1.adapt_w_long(0, 16, {26, 27, 28, 29, 30}, 1);
        check(std::fabs(p1.w_long[0] - 0.80f) < 1e-6f, "cold misses outside both top-cap sets leave w_long unchanged");
        const std::vector<int> miss = {20, 21, 22, 23, 24};
        p1.prepare_decode(0, 16, sl, ag, miss, pr1, lru1, 6, 1);
        p5.prepare_decode(0, 16, sl, ag, miss, pr5, lru5, 6, 5);
        check(std::fabs((0.80f - p1.w_long[0]) - 0.20f) < 1e-5f, "n=1 decode drops w_long by 0.04 per recency-only miss");
        check(std::fabs((0.80f - p5.w_long[0]) - 0.04f) < 1e-5f, "n=5 verify scales w_long drop by 1/n_tokens");
        check(p5.long_h[0] > p1.long_h[0] && std::fabs(p5.long_h[0] - 10.f * ExpertHeatPolicy::kLongDecay) < 1e-4f,
              "n>1 verify suppresses single-token burst decay on long_h");
        const float h20_before = p5.short_h[20];
        p5.credit_decode(0, {20}, 0.2f);
        check(std::fabs((p5.short_h[20] - h20_before) - 0.2f) < 1e-6f,
              "credit_decode(weight=1/n) applies fractional credit cleanly");
        // Frequency-only hit (e=12: in long_h top-16, outside short_h top-16) raises w_long.
        const float w_before_freq = p5.w_long[0];
        p5.adapt_w_long(0, 16, {12}, 1);
        check(p5.w_long[0] > w_before_freq + 0.035f, "frequency-only hit raises w_long");
    }
    // 9l. Automatic split last-rank tap bound (clamp_last_bound + prefer_clean_cuts when initial cut > min_tap + 2).
    {
        const std::vector<uint64_t> cost(40, 100);
        const std::vector<uint64_t> budget = {3200, 1000};
        const std::vector<uint64_t> cap = {0, 0};
        auto bounds = bounds_by_budget(cost, budget, cap);
        check(bounds.size() == 1 && bounds[0] > 26, "unconstrained split places cut > min_tap + 2");
        clamp_last_bound(bounds, 24);
        prefer_clean_cuts(bounds, cost, budget, cap, [](uint32_t cut) { return cut <= 24 && (cut % 2 == 0); });
        check(bounds[0] <= 24, "clamp_last_bound enforces hard upper bound <= min_tap even when > min_tap + 2");

        // Multi-rank strict ordering when clamping pulls earlier boundaries down.
        std::vector<uint32_t> b3 = {25, 30};
        clamp_last_bound(b3, 24);
        check(b3[0] == 23 && b3[1] == 24, "clamp_last_bound preserves strict ordering on 3+ ranks");

        bool threw = false;
        std::vector<uint32_t> b_bad = {2};
        try { clamp_last_bound(b_bad, 0); } catch (const std::invalid_argument &) { threw = true; }
        check(threw, "clamp_last_bound rejects impossible min_tap < world - 1");
    }
    // 9m. DsparkSpecPolicy: deterministic slot-0 + cumulative-survival depth selection (partial vs full VRAM),
    // pre-LM-head slot-0 admission, NaN rejection, and explicit marginal override.
    {
        // Partial-VRAM auto: slot 0 >= 0.65, tail cumulative survival >= 0.48.
        DsparkSpecPolicy p_part(/*partial_vram=*/true, -1.0f);
        check(p_part.is_auto() && std::fabs(p_part.slot0_threshold() - 0.65f) < 1e-6f &&
              std::fabs(p_part.active_threshold() - 0.48f) < 1e-6f,
              "partial-VRAM auto policy uses 0.65 slot0 + 0.48 cumulative survival");
        check(!p_part.admit_slot0(0.64f, 4) && p_part.admit_slot0(0.65f, 4) &&
              !p_part.admit_slot0(std::numeric_limits<float>::quiet_NaN(), 4),
              "partial-VRAM admit_slot0 enforces 0.65 and rejects NaN");
        // [0.75, 0.78, 0.75, 0.90]: surv = [0.75, 0.585, 0.439, ...] -> keeps strong slot-1, prunes weak slot-2 tail.
        const float c_tail[4] = {0.75f, 0.78f, 0.75f, 0.90f};
        check(p_part.choose_depth(c_tail, 4) == 2,
              "partial-VRAM cumulative survival keeps strong slot-1 and prunes weak slot-2 tail");
        const float c_high[4] = {0.95f, 0.95f, 0.95f, 0.95f};
        check(p_part.choose_depth(c_high, 4) == 4, "high-confidence chain keeps full depth");

        // HostTier co-exec auto (`partial_vram=true, fast_host_tier=true`): slot 0 >= 0.50, tail cum >= 0.34.
        DsparkSpecPolicy p_ht(/*partial_vram=*/true, -1.0f, /*fast_host_tier=*/true);
        check(p_ht.is_auto() && p_ht.is_fast_host_tier() &&
              std::fabs(p_ht.slot0_threshold() - 0.50f) < 1e-6f &&
              std::fabs(p_ht.active_threshold() - 0.34f) < 1e-6f,
              "host-tier coexec auto policy uses 0.50 slot0 + 0.34 cumulative survival");
        check(!p_ht.admit_slot0(0.49f, 5) && p_ht.admit_slot0(0.50f, 5),
              "host-tier coexec admit_slot0 admits mid-confidence 0.50..0.64 drafts");
        const float c_mid[4] = {0.70f, 0.68f, 0.65f, 0.90f};  // surv = [0.70, 0.476, 0.309, ...]
        check(p_ht.choose_depth(c_mid, 4) == 2,
              "host-tier coexec keeps 2-token streak (0.476 >= 0.34) and prunes noisy tail (0.309 < 0.34)");

        // Full-VRAM auto: slot 0 >= 0.25, tail cumulative survival >= 0.15.
        DsparkSpecPolicy p_full(/*partial_vram=*/false, -1.0f);
        check(p_full.admit_slot0(0.25f, 4) && !p_full.admit_slot0(0.24f, 4),
              "full-VRAM auto policy uses 0.25 slot0 + 0.15 cumulative survival");
        check(p_full.choose_depth(c_tail, 4) == 4, "full-VRAM keeps all 4 slots when survival >= 0.15");

        // Explicit threshold preserves per-slot marginal cutoff (and 0 disables pruning).
        DsparkSpecPolicy p_exp(/*partial_vram=*/true, 0.65f);
        check(!p_exp.is_auto() && !p_exp.admit_slot0(0.64f, 4) && p_exp.admit_slot0(0.65f, 4),
              "explicit threshold enforces exact slot-0 cutoff");
        const float e_confs[4] = {0.70f, 0.66f, 0.60f, 0.90f};
        check(p_exp.choose_depth(e_confs, 4) == 2, "explicit threshold truncates at first slot < thresh");
        DsparkSpecPolicy p_off(/*partial_vram=*/true, 0.0f);
        const float z_confs[4] = {0.01f, 0.01f, 0.01f, 0.01f};
        check(!p_off.needs_confidence() && p_off.admit_slot0(0.01f, 4) && p_off.choose_depth(z_confs, 4) == 4,
              "explicit threshold 0 disables confidence gating and accepts all slots");
        // NaN explicit_conf must fall back to auto instead of disabling thresholds.
        DsparkSpecPolicy p_nan(/*partial_vram=*/true, std::numeric_limits<float>::quiet_NaN());
        check(p_nan.is_auto() && p_nan.needs_confidence() && std::fabs(p_nan.slot0_threshold() - 0.65f) < 1e-6f,
              "NaN explicit_conf safely falls back to hardware-aware auto policy");
    }
    // 9n. Verify dedup maps skip -1 slots cleanly (CPU-lane offloaded assignments).
    {
        // n=2, K=3 -> 6 assignments; a=1,3,5 offloaded to CPU (-1), a=0,4 hit slot 2, a=2 promoted miss slot 5.
        const std::vector<int> slots = {2, -1, 5, -1, 2, -1};
        const std::vector<uint8_t> missed = {0, 0, 1, 0, 0, 0};
        const auto dp = ds41_build_verify_dedup_maps(slots, missed, 2, 3);
        check(dp.hit_groups == 1 && dp.hit_asgs == 2 && dp.miss_groups == 1 && dp.miss_asgs == 1,
              "dedup maps skip -1 slots and group remaining hit/miss assignments");
        check(dp.dn_map[2 + kDs41VerifyDedupCols + 0] == 0 && dp.dn_map[2 + kDs41VerifyDedupCols + 1] == 4,
              "dedup maps preserve original assignment indices for hit group");
        check(dp.dn_map[kDs41VerifyDedupStride + 2 + kDs41VerifyDedupCols + 0] == 2,
              "dedup maps preserve original assignment index for promoted miss group");
    }
    // 9o. Engram row cache planner (TQLLM_DS41_ENGRAM_CACHE_MB).
    {
        check(ds41_plan_engram_cache_bytes(128 * GiB, nullptr) == 512 * MiB &&
              ds41_plan_engram_cache_bytes(32 * GiB, "auto") == 512 * MiB &&
              ds41_plan_engram_cache_bytes(16 * GiB, "") == 128 * MiB &&
              ds41_plan_engram_cache_bytes(8 * GiB, "auto") == 0,
              "auto Engram cache scales with host RAM (512 MiB >=32G, 128 MiB >=16G, 0 <16G)");
        check(ds41_plan_engram_cache_bytes(128 * GiB, "off") == 0 &&
              ds41_plan_engram_cache_bytes(128 * GiB, "0") == 0 &&
              ds41_plan_engram_cache_bytes(128 * GiB, "false") == 0 &&
              ds41_plan_engram_cache_bytes(128 * GiB, " 256 ") == 256 * MiB &&
              ds41_plan_engram_cache_bytes(128 * GiB, "8192") == 4096 * MiB,
              "explicit TQLLM_DS41_ENGRAM_CACHE_MB handles off/0, numeric MiB, and 4096 MiB clamp");
        for (const char *bad : {"-1", "abc", "512x", "nan", "inf"}) {
            bool threw = false;
            try { (void) ds41_plan_engram_cache_bytes(128 * GiB, bad); } catch (const std::invalid_argument &) { threw = true; }
            check(threw, "invalid TQLLM_DS41_ENGRAM_CACHE_MB rejected");
        }
    }
    // 9p. HostTier planner deducts extra_host_reserved (Engram cache / DSpark CPU experts) from per-rank share.
    {
        const auto p_base = ds41_plan_host_tier(110 * GiB, 128 * GiB, 90 * GiB, 180 * GiB, 2, 2, 1 * GiB);
        const auto p_res = ds41_plan_host_tier(110 * GiB, 128 * GiB, 90 * GiB, 180 * GiB, 2, 2, 1 * GiB,
                                               {}, false, 0.0, 0.0, 4 * GiB);
        check(p_base.want_bytes == 49 * GiB && p_res.want_bytes == 45 * GiB,
              "extra_host_reserved deducts rank-local Engram/DSpark RAM cleanly from per-rank HostTier share");
        const auto p_zero = ds41_plan_host_tier(110 * GiB, 128 * GiB, 90 * GiB, 180 * GiB, 2, 2, 1 * GiB,
                                                {}, false, 0.0, 0.0, 60 * GiB);
        check(p_zero.elastic_chunks == 0 && p_zero.want_bytes == 0,
              "extra_host_reserved exceeding per-rank share disables HostTier cleanly");
        check(ds41_host_tier_should_discard_pages(true, 45 * GiB, 90 * GiB, 180 * GiB, 125 * GiB),
              "partial_ram always discards OS page cache");
        check(ds41_host_tier_should_discard_pages(false, 39 * GiB, 56 * GiB, 148 * GiB, 125 * GiB) &&
              ds41_host_tier_should_discard_pages(false, 65 * GiB, 92 * GiB, 148 * GiB, 125 * GiB),
              "full-RAM HostTier discards page cache when model exceeds host RAM");
        check(ds41_host_tier_should_discard_pages(false, 31 * GiB, 44 * GiB, 105 * GiB, 125 * GiB) &&
              ds41_host_tier_should_discard_pages(false, 43 * GiB, 61 * GiB, 105 * GiB, 125 * GiB),
              "full-RAM HostTier discards page cache symmetrically when pinned tier + model exceed host RAM");
        check(!ds41_host_tier_should_discard_pages(false, 31 * GiB, 44 * GiB, 105 * GiB, 256 * GiB),
              "full-RAM HostTier retains OS page cache when pinned tier + model fit comfortably in host RAM");
    }
    // 9q. Incremental warm prefill preservation:
    //     - ExpertHeatPolicy::begin_prefill_window(..., incremental=true) preserves w_long/short_h/long_h
    //       and zeros per-lot credits even on a completely disjoint tool output;
    //     - ds41_plan_prefill_lots(..., preserve_residents=true) routes every non-resident expert through
    //       scan-protected cold lots capped at scan_slots/2 with zero hot_misses.
    {
        constexpr int E = 64, cap = 32, scan_k = 8, prob_k = 4;
        ExpertHeatPolicy pol;
        pol.init(1, E);
        pol.w_long[0] = 0.85f;
        for (int e = 0; e < cap; ++e) {
            pol.short_h[size_t(e)] = 2.0f + 0.1f * float(cap - e);
            pol.long_h[size_t(e)] = 10.0f + 0.2f * float(cap - e);
        }
        std::vector<int> dis_tail(E, 0), dis_tot(E, 0);
        for (int e = cap; e < E; ++e) { dis_tail[size_t(e)] = 12; dis_tot[size_t(e)] = 40; }
        const float w_before = pol.w_long[0];
        const float l0_before = pol.long_h[0], s0_before = pol.short_h[0];
        const auto proj = pol.begin_prefill_window(0, dis_tail, dis_tot, cap, false, /*incremental=*/true);
        check(pol.w_long[0] == w_before && pol.long_h[0] == l0_before && pol.short_h[0] == s0_before,
              "incremental begin_prefill_window preserves w_long, long_h, and short_h on disjoint tool output");
        check(proj[0] > proj[size_t(cap)] && proj[size_t(cap)] == 0.0f,
              "incremental begin_prefill_window returns warm blended scores without inflating cold tool experts");
        pol.credit_prefill_lot(0, {cap, cap + 1, cap + 2});
        check(pol.short_h[size_t(cap)] == 0.0f && pol.long_h[size_t(cap)] == 0.0f,
              "incremental credit_prefill_lot adds zero heat for one-shot tool experts");
        // Cold window credit_prefill_lot consumes per-expert credits once so multi-wave splits never double-credit,
        // and borrowed windows (apply_credit_now=true) leave zero residual pending credits for later short waves:
        {
            ExpertHeatPolicy pol2;
            pol2.init(1, E);
            std::vector<int> tc(E, 0), tot(E, 0);
            tc[5] = 3; tot[5] = 10;
            (void) pol2.begin_prefill_window(0, tc, tot, cap, false, /*incremental=*/false);
            pol2.credit_prefill_lot(0, {5});
            const float s1 = pol2.short_h[5], l1 = pol2.long_h[5];
            check(s1 > 0.0f && l1 > 0.0f, "first credit_prefill_lot applies window tail and long credit");
            pol2.credit_prefill_lot(0, {5});
            check(pol2.short_h[5] == s1 && pol2.long_h[5] == l1,
                  "repeated credit_prefill_lot across split waves adds zero duplicate or stale credit");

            ExpertHeatPolicy pol_b;
            pol_b.init(1, E);
            (void) pol_b.begin_prefill_window(0, tc, tot, cap, /*borrowed=*/true, /*incremental=*/false);
            const float sb = pol_b.short_h[5], lb = pol_b.long_h[5];
            check(sb > 0.0f && lb > 0.0f, "borrowed begin_prefill_window applies credit immediately");
            pol_b.credit_prefill_lot(0, {5});
            check(pol_b.short_h[5] == sb && pol_b.long_h[5] == lb,
                  "borrowed window clears pending credits so a later short-prefill wave never double-credits");
        }

        std::vector<std::vector<int>> buckets(E);
        std::vector<uint8_t> res_mask(E, 0);
        for (int e = 0; e < cap; ++e) {
            res_mask[size_t(e)] = 1;
            if (e < 20) buckets[size_t(e)] = {e, e + 100};
        }
        for (int e = cap; e < E; ++e) buckets[size_t(e)] = {e, e + 200, e + 400};
        const auto pl = ds41_plan_prefill_lots(buckets, 0, res_mask, cap, 256, false, 8, &proj, scan_k, prob_k,
                                               &dis_tail, 0, /*preserve_residents=*/true, /*interleave_res=*/false);
        check(!pl.lots.empty() && pl.lots.size() == pl.is_cold_lot.size(), "incremental plan lots/flags aligned");
        int cold_lots = 0, cold_experts = 0, res_experts = 0;
        for (size_t i = 0; i < pl.lots.size(); ++i) {
            bool any_miss = false, any_res = false;
            for (int e : pl.lots[i]) {
                if (res_mask[size_t(e)]) { any_res = true; ++res_experts; }
                else { any_miss = true; ++cold_experts; }
            }
            if (any_miss) {
                ++cold_lots;
                check(pl.is_cold_lot[i] == 1 && !any_res,
                      "incremental preserve_residents: all non-resident lots are scan-protected cold lots");
                check(int(pl.lots[i].size()) <= std::max(1, scan_k / 2),
                      "incremental preserve_residents: cold lot size ping-pongs in scan_slots/2 halves");
            } else {
                check(pl.is_cold_lot[i] == 0, "incremental preserve_residents: resident lots stay non-cold");
                check(i == 0, "incremental preserve_residents (interleave_res=false): all active residents run first");
            }
        }
        check(res_experts == 20 && cold_experts == E - cap && cold_lots >= 2,
              "incremental preserve_residents covers all active resident and cold experts");

        // With interleave_res=true + in_host_tier, residents interleave with cold lots AND disk misses spread evenly.
        std::vector<uint8_t> in_tier(E, 0);
        for (int e = cap; e < cap + (E - cap) * 3 / 4; ++e) in_tier[size_t(e)] = 1;  // 75% RAM, 25% disk (clustered!)
        const auto pl_bal = ds41_plan_prefill_lots(buckets, 0, res_mask, cap, 256, false, 8, &proj, scan_k, prob_k,
                                                   &dis_tail, 0, /*preserve_residents=*/true, /*interleave_res=*/true,
                                                   /*stream_lot_cap=*/8, &in_tier);
        int max_disk_in_lot = 0, res_wave_cnt = 0;
        for (size_t i = 0; i < pl_bal.lots.size(); ++i) {
            if (!pl_bal.is_cold_lot[i]) {
                ++res_wave_cnt;
                continue;
            }
            int d_cnt = 0;
            for (int e : pl_bal.lots[i]) d_cnt += (in_tier[size_t(e)] == 0);
            max_disk_in_lot = std::max(max_disk_in_lot, d_cnt);
        }
        check(res_wave_cnt >= 2 && max_disk_in_lot <= 2,
              "incremental interleave_res + Bresenham in_host_tier spreads disk misses across cold lots");

        // Cold start (no residents) with stream_lot_cap=8 splits both giant cold lots and giant hot_misses lots.
        std::vector<uint8_t> no_res(E, 0);
        std::vector<std::vector<int>> cold_b(E);
        std::vector<int> cold_t(E, 1), cold_tot(E, 4);
        for (int e = 0; e < E; ++e) cold_b[size_t(e)] = {e, e + E, e + 2 * E, e + 3 * E};
        const auto pl_cold = ds41_plan_prefill_lots(cold_b, 0, no_res, 64, 512, false, 8, nullptr, 8, 8,
                                                    &cold_t, 0, /*preserve_residents=*/false, /*interleave_res=*/true,
                                                    /*stream_lot_cap=*/8);
        int max_cold_sz = 0, max_hot_sz = 0, n_hot_lots = 0;
        for (size_t i = 0; i < pl_cold.lots.size(); ++i) {
            if (pl_cold.is_cold_lot[i]) max_cold_sz = std::max(max_cold_sz, int(pl_cold.lots[i].size()));
            else { max_hot_sz = std::max(max_hot_sz, int(pl_cold.lots[i].size())); ++n_hot_lots; }
        }
        check(max_cold_sz <= 8 && max_hot_sz <= 10 && n_hot_lots >= 3,
              "stream_lot_cap=8 caps both cold scan lots (<=8) and hot-miss fill lots (<=10) on cold start");

        // Disjoint copy-back HostTier (`prob_slots=0, interleave_res=false`) fills 100% of VRAM slots on cold
        // start and executes all active VRAM residents in Lot 0 before any cold scan lot can evict them.
        const int E_dj = 128;
        std::vector<uint8_t> dj_no_res(E_dj, 0);
        std::vector<std::vector<int>> dj_b(E_dj);
        std::vector<int> dj_t(E_dj, 1);
        for (int e = 0; e < E_dj; ++e) dj_b[size_t(e)] = {e, e + E_dj, e + 2 * E_dj, e + 3 * E_dj};
        std::vector<float> dj_proj(E_dj, 1.f);
        for (int e = 0; e < E_dj; ++e) dj_proj[size_t(e)] = float(E_dj - e);
        const auto dj_cold = ds41_plan_prefill_lots(dj_b, 0, dj_no_res, 64, 512, false, 8, &dj_proj, 8, /*prob_slots=*/0,
                                                    &dj_t, 0, /*preserve_residents=*/false, /*interleave_res=*/false,
                                                    /*stream_lot_cap=*/8);
        int dj_hot_total = 0;
        for (size_t i = 0; i < dj_cold.lots.size(); ++i)
            if (!dj_cold.is_cold_lot[i]) dj_hot_total += int(dj_cold.lots[i].size());
        check(dj_hot_total == 64, "disjoint tier cold-start targets all 64/64 VRAM slots (0 duplicate scan leftovers)");

        std::vector<uint8_t> dj_res(E_dj, 0);
        for (int e = 0; e < 64; ++e) dj_res[size_t(e)] = 1;
        // Shift top-8 scores to 64..71 so 8 new hot misses replace 56..63 while 64 active residents all run in Lot 0.
        for (int e = 64; e < 72; ++e) dj_proj[size_t(e)] = float(E_dj + 50 - e);
        const auto dj_warm = ds41_plan_prefill_lots(dj_b, 0, dj_res, 64, 512, false, 8, &dj_proj, 8, /*prob_slots=*/0,
                                                    &dj_t, 0, /*preserve_residents=*/false, /*interleave_res=*/false,
                                                    /*stream_lot_cap=*/8);
        check(!dj_warm.lots.empty() && !dj_warm.is_cold_lot.front() && int(dj_warm.lots.front().size()) == 64,
              "disjoint tier warm prefill executes all 64 VRAM residents upfront in Lot 0 before cold scan lots");
    }
}

void test_coexec_partitioners() {
    using tqllm::ds41_partition_cpu_gpu_misses;
    using tqllm::ds41_select_prefill_cpu_experts;
    constexpr size_t kSlot = 12u << 20;  // 12 MiB EXL3 expert
    // 1) Single 1-token miss stays on CPU (faster than PCIe H2D).
    {
        const auto p = ds41_partition_cpu_gpu_misses({1}, kSlot, 8, 13.0, 0.0, 0.25);
        check(p.gpu_idx.empty() && p.cpu_idx.size() == 1 && p.cpu_idx[0] == 0,
              "coexec: single 1-token miss stays on CPU");
    }
    // 2) Single multi-token miss (nt=5) moves to GPU scratch (beats CPU compute).
    {
        const auto p = ds41_partition_cpu_gpu_misses({5}, kSlot, 8, 13.0, 0.0, 0.25);
        check(p.gpu_idx.size() == 1 && p.gpu_idx[0] == 0 && p.cpu_idx.empty(),
              "coexec: single high-nt miss runs on GPU scratch");
    }
    // 3) 2 single-token misses split 1 GPU + 1 CPU.
    {
        const auto p = ds41_partition_cpu_gpu_misses({1, 1}, kSlot, 8, 13.0, 0.0, 0.25);
        check(p.gpu_idx.size() == 1 && p.cpu_idx.size() == 1,
              "coexec: 2 single-token misses split evenly 1 GPU + 1 CPU");
    }
    // 4) 6 verify misses with mixed token counts: highest-nt experts go to GPU, nt=1 stay on CPU.
    {
        const std::vector<int> counts = {1, 3, 1, 2, 1, 2};
        const auto p = ds41_partition_cpu_gpu_misses(counts, kSlot, 8, 13.0, 0.0, 0.25);
        check(!p.gpu_idx.empty() && !p.cpu_idx.empty() && p.gpu_idx.size() + p.cpu_idx.size() == counts.size(),
              "coexec: mixed verify batch partitions non-trivially");
        check(p.gpu_idx[0] == 1, "coexec: highest-nt expert goes to GPU first");
        for (int gi : p.gpu_idx)
            for (int ci : p.cpu_idx)
                check(counts[size_t(gi)] >= counts[size_t(ci)],
                      "coexec: every GPU expert has token count >= every CPU expert");
    }
    // 5) When GPU miss_stream is already busy with a promotion (1.8ms), 2 light misses stay hidden on CPU.
    {
        const auto p = ds41_partition_cpu_gpu_misses({1, 1}, kSlot, 8, 13.0, 1.80, 0.25);
        check(p.gpu_idx.empty() && p.cpu_idx.size() == 2,
              "coexec: busy GPU promotion keeps light misses hidden on CPU");
    }
    // 6) Prefill CPU offload selector: peels lightest RAM hits without touching VRAM residents or disk misses.
    {
        const int E = 200;
        std::vector<std::vector<int>> buckets(E);
        std::vector<uint8_t> res(E, 0), tier(E, 0);
        for (int e = 0; e < 40; ++e) { res[size_t(e)] = 1; buckets[size_t(e)].assign(15, e); }
        for (int e = 40; e < 170; ++e) {
            tier[size_t(e)] = 1;
            const int cnt = 1 + ((e - 40) % 12);
            buckets[size_t(e)].assign(size_t(cnt), e);
        }
        for (int e = 170; e < 200; ++e) buckets[size_t(e)].assign(4, e);  // disk misses
        const auto picked = ds41_select_prefill_cpu_experts(buckets, res, tier, kSlot, 8, 13.0, 4.2, 24, 2048);
        check(picked.size() >= 30 && picked.size() < 130,
              "prefill cpu select: peels substantial subset of RAM hits to balance GPU makespan");
        for (int e : picked) {
            check(!res[size_t(e)] && tier[size_t(e)], "prefill cpu select: picks ONLY non-resident RAM hits");
            check(int(buckets[size_t(e)].size()) <= 24, "prefill cpu select: respects max_tok_per_expert");
        }
        // Cold start (no HostTier hits): picks nothing.
        std::vector<uint8_t> no_tier(E, 0);
        const auto cold = ds41_select_prefill_cpu_experts(buckets, res, no_tier, kSlot, 8, 13.0, 4.2);
        check(cold.empty(), "prefill cpu select: cold start with zero RAM hits picks nothing");

        // 7) Calibrated fast AVX2 CPU cost model:
        //    - 2 single-token 13.3MB misses with realistic 0.06ms VRAM-hit overlap stay on CPU (0.88ms < 0.99ms PCIe).
        //    - 3 single-token misses split 1 GPU + 2 CPU (0.99ms < 1.32ms).
        //    - Prefill selector peels strictly more RAM hits with calibrated fast CPU than slow fallback.
        const tqllm::HostTierCpuTiming fast_cpu{0.34, 0.10, 4};
        constexpr size_t kSlot13 = 13320000u;
        const auto p2 = ds41_partition_cpu_gpu_misses({1, 1}, kSlot13, 8, 13.4, 0.0, 0.06, 64, &fast_cpu);
        check(p2.gpu_idx.empty() && p2.cpu_idx.size() == 2,
              "calibrated coexec: 2 light 13.3MB misses stay on fast CPU instead of slower PCIe scratch");
        const auto p3 = ds41_partition_cpu_gpu_misses({1, 1, 1}, kSlot13, 8, 13.4, 0.0, 0.06, 64, &fast_cpu);
        check(p3.gpu_idx.size() == 1 && p3.cpu_idx.size() == 2,
              "calibrated coexec: 3 light 13.3MB misses split 1 GPU + 2 CPU for optimal makespan");
        const auto p_nt5 = ds41_partition_cpu_gpu_misses({5}, kSlot13, 8, 13.4, 0.0, 0.06, 64, &fast_cpu);
        check(p_nt5.gpu_idx.size() == 1 && p_nt5.cpu_idx.empty(),
              "calibrated coexec: 5-token expert (2 CPU passes = 1.18ms > 1.05ms PCIe) moves to GPU scratch");
        const auto picked_fast = ds41_select_prefill_cpu_experts(buckets, res, tier, kSlot13, 8, 13.4, 4.0, 16, 4096, &fast_cpu);
        check(picked_fast.size() > picked.size(),
              "calibrated prefill cpu select: fast calibrated CPU peels strictly more RAM hits off PCIe");
        // 8) Coupled host DDR floor: when CPU alone already saturates DDR (e.g. Q4_K 20MB @ 39 GB/s on 39 GB/s DDR4),
        //    nt=1 misses stay on CPU (zero wasted PCIe offload); compute-bound nt=4 misses still offload to GPU scratch,
        //    and high-BW DDR hosts (120 GB/s) still split nt=1 misses across CPU + GPU.
        const tqllm::HostTierCpuTiming ddr_sat_cpu{0.43, 0.08, 8};  // t(1)=0.51ms (~39.2 GB/s for 20MB), t(4)=0.75ms (~26.7 GB/s)
        constexpr size_t kSlot20 = 20000000u;
        const auto p_sat = ds41_partition_cpu_gpu_misses({1, 1, 1, 1}, kSlot20, 8, 13.4, 0.0, 0.06, 64, &ddr_sat_cpu, 39.0);
        check(p_sat.gpu_idx.empty() && p_sat.cpu_idx.size() == 4,
              "coupled DDR floor: DDR-saturated nt=1 misses skip redundant PCIe offload");
        const auto p_comp = ds41_partition_cpu_gpu_misses({4, 4, 4}, kSlot20, 8, 13.4, 0.0, 0.06, 64, &ddr_sat_cpu, 39.0);
        check(!p_comp.gpu_idx.empty() && !p_comp.cpu_idx.empty(),
              "coupled DDR floor: compute-bound nt=4 misses still offload to GPU scratch");
        const auto p_hi_ddr = ds41_partition_cpu_gpu_misses({1, 1, 1, 1}, kSlot20, 8, 13.4, 0.0, 0.06, 64, &ddr_sat_cpu, 120.0);
        check(!p_hi_ddr.gpu_idx.empty() && !p_hi_ddr.cpu_idx.empty(),
              "coupled DDR floor: high-BW DDR host splits nt=1 misses across CPU and GPU");
        // 9) exclude_mask prevents peeling VRAM-bound hot_misses during warm cached==0 prefills.
        std::vector<uint8_t> excl(E, 0);
        for (int e = 40; e < 80; ++e) excl[size_t(e)] = 1;
        const auto picked_excl = ds41_select_prefill_cpu_experts(buckets, res, tier, kSlot13, 8, 13.4, 4.0, 64, 4096,
                                                                 &fast_cpu, &excl);
        check(!picked_excl.empty(), "prefill cpu select: still peels non-excluded RAM hits");
        for (int e : picked_excl)
            check(!excl[size_t(e)], "prefill cpu select: never peels VRAM-bound excluded hot experts");

        // 9b) Forwarding ddr_gbps + max_tok_per_expert <= 0 (calibrated path delegates token limit to CPU timing).
        const auto picked_ddr_hi = ds41_select_prefill_cpu_experts(buckets, res, tier, kSlot13, 8, 13.4, 4.0, 0, 4096,
                                                                   &fast_cpu, nullptr, /*ddr_gbps=*/160.0);
        const auto picked_ddr_lo = ds41_select_prefill_cpu_experts(buckets, res, tier, kSlot13, 8, 13.4, 4.0, 0, 4096,
                                                                   &fast_cpu, nullptr, /*ddr_gbps=*/28.0);
        check(!picked_ddr_hi.empty() && picked_ddr_lo.size() < picked_ddr_hi.size(),
              "prefill cpu select: tight host DDR ceiling peels strictly fewer experts than high-BW DDR");
        {
            std::vector<std::vector<int>> heavy_b(E);
            for (int e = 0; e < 40; ++e) heavy_b[size_t(e)].assign(20, e);
            for (int e = 40; e < 170; ++e) heavy_b[size_t(e)].assign(size_t(18 + ((e - 40) % 6)), e);
            for (int e = 170; e < 200; ++e) heavy_b[size_t(e)].assign(20, e);
            const tqllm::HostTierCpuTiming super_cpu{0.10, 0.01, 4};
            const auto p_cap16 = ds41_select_prefill_cpu_experts(heavy_b, res, tier, kSlot13, 8, 13.4, 4.0, 16, 4096, &super_cpu);
            const auto p_cap0 = ds41_select_prefill_cpu_experts(heavy_b, res, tier, kSlot13, 8, 13.4, 4.0, 0, 4096, &super_cpu);
            const auto p_capneg = ds41_select_prefill_cpu_experts(heavy_b, res, tier, kSlot13, 8, 13.4, 4.0, -1, 4096, &super_cpu);
            check(p_cap16.empty() && !p_cap0.empty() && p_capneg == p_cap0,
                  "prefill cpu select: max_tok_per_expert <= 0 allows >16-token buckets under calibrated timing");
        }

        // 10) ds41_effective_host_tier_bytes & ds41_target_cpu_lane_effective agree with HostTier & untiling policy.
        const uint64_t GB = uint64_t(1) << 30;
        const uint64_t MB = uint64_t(1) << 20;
        const auto env_auto = tqllm::ds41_parse_host_tier_env("auto");
        const auto env_off = tqllm::ds41_parse_host_tier_env("off");
        const auto env_cap16 = tqllm::ds41_parse_host_tier_env("16");
        const auto env_cap05 = tqllm::ds41_parse_host_tier_env("0.5");
        check(tqllm::ds41_effective_host_tier_bytes(110 * GB, 128 * GB, 180 * GB, 180 * GB, 1, 1, 0, env_off, false, true) == 0,
              "effective_host_tier: TQLLM_HOST_TIER=off disables tier");
        check(tqllm::ds41_effective_host_tier_bytes(110 * GB, 128 * GB, 180 * GB, 180 * GB, 1, 1, 0, env_auto, true, true) == 0,
              "effective_host_tier: WSL auto disables tier");
        check(tqllm::ds41_effective_host_tier_bytes(110 * GB, 128 * GB, 180 * GB, 180 * GB, 1, 1, 0, env_auto, false, false) == 0,
              "effective_host_tier: cpu_threads=0 disables tier CPU lane");
        check(tqllm::ds41_effective_host_tier_bytes(110 * GB, 128 * GB, 180 * GB, 180 * GB, 1, 1, 0, env_cap05, false, true, 512 * MB) == 0,
              "effective_host_tier: 512 MiB cap minus 512 MiB Engram reserve predicts no viable tier");
        check(tqllm::ds41_effective_host_tier_bytes(110 * GB, 128 * GB, 180 * GB, 180 * GB, 1, 1, 4 * GB, env_cap05, false, true) == 0,
              "effective_host_tier: cap below min_bytes predicts no viable tier");
        const uint64_t cap16 = tqllm::ds41_effective_host_tier_bytes(110 * GB, 128 * GB, 100 * GB, 100 * GB, 1, 1, 0, env_cap16, false, true);
        check(cap16 == 16 * GB, "effective_host_tier: explicit CapGiB respected");
        const uint64_t auto100 = tqllm::ds41_effective_host_tier_bytes(110 * GB, 128 * GB, 100 * GB, 100 * GB, 1, 1, 0, env_auto, false, true);
        const uint64_t auto180 = tqllm::ds41_effective_host_tier_bytes(110 * GB, 128 * GB, 180 * GB, 180 * GB, 1, 1, 0, env_auto, false, true);
        const uint64_t auto180_full = tqllm::ds41_effective_host_tier_bytes(120 * GB, 128 * GB, 180 * GB, 180 * GB, 1, 1, 0, env_auto, false, true);
        const uint64_t auto180_nodio = tqllm::ds41_effective_host_tier_bytes(120 * GB, 128 * GB, 180 * GB, 180 * GB, 1, 1, 0, env_auto, false, true, 0, /*direct_io_supported=*/false);
        check(auto100 >= 75 * GB && auto100 <= 77 * GB && auto180 == 98 * GB && auto180_full == 107 * GB + 512 * MB &&
              auto180_nodio == 96 * GB,
              "effective_host_tier: auto caps at 60% when model<=RAM, 84% (9% reserve) with direct I/O and 75% without direct I/O when model>RAM");

        check(!tqllm::ds41_target_cpu_lane_effective(true, false, 180 * GB, 30 * GB, 0, false),
              "cpu_lane_effective: disabled host tier disables even untiled CPU lane");
        check(!tqllm::ds41_target_cpu_lane_effective(false, false, 100 * GB, 30 * GB, 64 * GB, false),
              "cpu_lane_effective: unsupported target stays false");
        check(tqllm::ds41_target_cpu_lane_effective(true, false, 100 * GB, 30 * GB, auto100, false),
              "cpu_lane_effective: untiled target (e.g. EXL3) is enabled when host tier is active");
        check(!tqllm::ds41_target_cpu_lane_effective(false, true, 100 * GB, 35 * GB, auto100, false),
              "cpu_lane_effective: tileable full-RAM high-VRAM GGUF stays tiled (CPU-lane off)");
        check(tqllm::ds41_target_cpu_lane_effective(false, true, 100 * GB, 20 * GB, auto100, false),
              "cpu_lane_effective: tileable GGUF with <25% VRAM coverage enables untiled CPU-lane");
        check(tqllm::ds41_target_cpu_lane_effective(false, true, 100 * GB, 35 * GB, auto100, /*model_exceeds_ram=*/true),
              "cpu_lane_effective: tileable full-RAM rank of a >RAM model enables untiled CPU-lane");
        check(tqllm::ds41_target_cpu_lane_effective(false, true, 100 * GB, 35 * GB, cap16, false),
              "cpu_lane_effective: tileable GGUF capped to 16 GiB becomes partial-RAM and enables CPU-lane");
        check(tqllm::ds41_target_cpu_lane_effective(false, true, 180 * GB, 35 * GB, auto180, true),
              "cpu_lane_effective: tileable partial-RAM GGUF (<85% combined RAM+VRAM) enables untiled CPU-lane");

        // 11) ds41_peer_async_promote_budget pacing rules (single-GPU vs multi-GPU peer-wait window).
        const size_t kSlot = 12 * MB;
        check(tqllm::ds41_peer_async_promote_budget(false, 20000.0, 13.4, 0.0, kSlot) == 1,
              "async_promote_budget: single-GPU paces to 1 (admits at most 1 item)");
        check(tqllm::ds41_peer_async_promote_budget(true, 20000.0, 13.4, 0.0, 0) == 1,
              "async_promote_budget: zero slot size returns 1");
        check(tqllm::ds41_peer_async_promote_budget(true, 0.0, 13.4, 0.0, kSlot) == 3 * kSlot,
              "async_promote_budget: unknown relay wait uses 3-slot ceiling");
        check(tqllm::ds41_peer_async_promote_budget(true, 500.0, 13.4, 0.0, kSlot) == kSlot,
              "async_promote_budget: short relay wait clamps to 1-slot floor");
        const size_t mid = tqllm::ds41_peer_async_promote_budget(true, 10000.0, 13.4, 0.0, kSlot);
        check(mid > kSlot && mid < 3 * kSlot,
              "async_promote_budget: medium relay wait scales within [1, 3] slots using measured PCIe BW");
        const size_t drip_fb = tqllm::ds41_peer_async_promote_budget(true, 10000.0, 0.0, 13400.0, kSlot);
        check(drip_fb == mid, "async_promote_budget: falls back to drip_bw_bpus when pcie_h2d_gbps is unset");
        check(tqllm::ds41_peer_async_promote_budget(true, 50000.0, 13.4, 0.0, kSlot) == 4 * kSlot,
              "async_promote_budget: long relay wait scales up to 4-slot peer-wait ceiling");

        // 12) Shared FP32 small-row split-K factor (ds41_f32_mv_splits) matches across mhc_split_cap and main_split_cap
        //     for every GPU SM count (including 36-SM RTX 5060 Ti and <=24-SM GPUs).
        const size_t mhc_cap = 24u * 16u, main_cap = 384u * 16u;
        check(tqllm::ds41_f32_mv_splits(24, 512, 1, 82, mhc_cap) == 0, "f32_mv_splits: cols < 1024 uses unsplit");
        check(tqllm::ds41_f32_mv_splits(24, 1024, 1, 20, mhc_cap) == 0, "f32_mv_splits: rows >= sm_count (20) uses unsplit");
        check(tqllm::ds41_f32_mv_splits(24, 1024, 1, 24, mhc_cap) == 0, "f32_mv_splits: rows == sm_count (24) uses unsplit");
        check(tqllm::ds41_f32_mv_splits(24, 1024, 1, 25, mhc_cap) == 3, "f32_mv_splits: 25 SMs uses 3 splits");
        check(tqllm::ds41_f32_mv_splits(24, 1024, 1, 36, mhc_cap) == 3, "f32_mv_splits: 36 SMs (RTX 5060 Ti) uses 3 splits");
        check(tqllm::ds41_f32_mv_splits(24, 1024, 1, 48, mhc_cap) == 4, "f32_mv_splits: 48 SMs (GB10) uses 4 splits");
        check(tqllm::ds41_f32_mv_splits(24, 1024, 1, 82, mhc_cap) == 7, "f32_mv_splits: 82 SMs (RTX 3090) uses 7 splits");
        check(tqllm::ds41_f32_mv_splits(24, 1024, 1, 170, mhc_cap) == 15, "f32_mv_splits: 170 SMs (RTX 5090) uses 15 splits");
        check(tqllm::ds41_f32_mv_splits(24, 1024, 1, 256, mhc_cap) == 16, "f32_mv_splits: caps at 16 splits");
        for (int sm = 1; sm <= 256; ++sm) {
            const std::string msg = "f32_mv_splits: mhc_split_cap and main_split_cap agree for sm=" + std::to_string(sm);
            check(tqllm::ds41_f32_mv_splits(24, 1024, 1, sm, mhc_cap) ==
                      tqllm::ds41_f32_mv_splits(24, 1024, 1, sm, main_cap),
                  msg.c_str());
        }
        check(tqllm::ds41_f32_mv_splits(0, 1024, 1, 82, mhc_cap) == 0 &&
                  tqllm::ds41_f32_mv_splits(24, 1024, 0, 82, mhc_cap) == 0 &&
                  tqllm::ds41_f32_mv_splits(24, 1024, 1, 0, mhc_cap) == 0,
              "f32_mv_splits: non-positive dims/sm_count return 0");
        check(tqllm::ds41_f32_mv_splits(24, 1024, 2, 82, main_cap) == 4 &&
                  tqllm::ds41_f32_mv_splits(24, 1024, 2, 48, main_cap) == 0,
              "f32_mv_splits: multi-token n=2 scales by n*rows");
        check(tqllm::ds41_f32_mv_splits(24, 1024, 1, 82, 24u * 1u) == 0,
              "f32_mv_splits: insufficient partial_cap (<2*rows) falls back to unsplit");
        check(tqllm::ds41_f32_mv_splits(24, 1024, 1, 82, 24u * 5u) == 5,
              "f32_mv_splits: clamps split count to partial_cap / out_rows");

        // 13) HostExpertTier reader & multi-part O_DIRECT striping policy (ds41_host_tier_part_plan).
        {
            const auto p_nvme = tqllm::ds41_host_tier_part_plan(/*hw_conc=*/32, /*local_ranks=*/2, true, true);
            check(p_nvme.readers == 12 && p_nvme.per_proj_parts == 4 && p_nvme.n_parts == 12,
                  "host_tier_part_plan: O_DIRECT + read_slice_part enables 12 readers and 4x3=12 parts");
            const auto p_8c2g = tqllm::ds41_host_tier_part_plan(/*hw_conc=*/8, /*local_ranks=*/2, true, true);
            check(p_8c2g.readers == 8 && p_8c2g.per_proj_parts == 4 && p_8c2g.n_parts == 12,
                  "host_tier_part_plan: striped O_DIRECT bounds readers by hw_conc rather than hw_conc / local_ranks");
            const auto p_4c = tqllm::ds41_host_tier_part_plan(/*hw_conc=*/4, /*local_ranks=*/2, true, true);
            check(p_4c.readers == 4 && p_4c.per_proj_parts == 4 && p_4c.n_parts == 12,
                  "host_tier_part_plan: 4-thread striped O_DIRECT host still stripes 4 parts per projection");
            const auto p_3c = tqllm::ds41_host_tier_part_plan(/*hw_conc=*/3, /*local_ranks=*/1, true, true);
            check(p_3c.readers == 3 && p_3c.per_proj_parts == 1 && p_3c.n_parts == 3,
                  "host_tier_part_plan: <=3 readers keep 1 part per projection (3 parts total)");
            const auto p_gguf = tqllm::ds41_host_tier_part_plan(/*hw_conc=*/16, /*local_ranks=*/2, true, false);
            check(p_gguf.readers == 8 && p_gguf.per_proj_parts == 1 && p_gguf.n_parts == 3,
                  "host_tier_part_plan: without read_slice_part divides readers by local_ranks and keeps 3 parts");
            const auto p_gguf_cap = tqllm::ds41_host_tier_part_plan(/*hw_conc=*/32, /*local_ranks=*/2, true, false);
            check(p_gguf_cap.readers == 12 && p_gguf_cap.per_proj_parts == 1 && p_gguf_cap.n_parts == 3,
                  "host_tier_part_plan: without read_slice_part clamps hw_conc / local_ranks to 12");
            const auto p_nodirect = tqllm::ds41_host_tier_part_plan(/*hw_conc=*/16, /*local_ranks=*/2, false, true);
            check(p_nodirect.readers == 8 && p_nodirect.per_proj_parts == 1 && p_nodirect.n_parts == 3,
                  "host_tier_part_plan: non-O_DIRECT divides readers by local_ranks and keeps 3 parts");
            const auto p_nodirect_hi = tqllm::ds41_host_tier_part_plan(/*hw_conc=*/32, /*local_ranks=*/2, false, false);
            check(p_nodirect_hi.readers == 12 && p_nodirect_hi.per_proj_parts == 1 && p_nodirect_hi.n_parts == 3,
                  "host_tier_part_plan: non-O_DIRECT clamps hw_conc / local_ranks to 12");
            const auto p_nodirect_lo = tqllm::ds41_host_tier_part_plan(/*hw_conc=*/1, /*local_ranks=*/2, false, false);
            check(p_nodirect_lo.readers == 1 && p_nodirect_lo.per_proj_parts == 1 && p_nodirect_lo.n_parts == 3,
                  "host_tier_part_plan: non-O_DIRECT floors hw_conc / local_ranks == 0 to 1 reader");
            const auto p_zero_off = tqllm::ds41_host_tier_part_plan(/*hw_conc=*/0, /*local_ranks=*/0, false, true);
            check(p_zero_off.readers == 1 && p_zero_off.per_proj_parts == 1 && p_zero_off.n_parts == 3,
                  "host_tier_part_plan: non-positive hw_conc/local_ranks clamp safely to 1 reader (!direct_io)");
            const auto p_zero_on = tqllm::ds41_host_tier_part_plan(/*hw_conc=*/-4, /*local_ranks=*/-2, true, true);
            check(p_zero_on.readers == 1 && p_zero_on.per_proj_parts == 1 && p_zero_on.n_parts == 3,
                  "host_tier_part_plan: non-positive hw_conc/local_ranks clamp safely to 1 reader (direct_io)");
        }

        // 14) Empty-slot synchronous promotion pacing (ds41_plan_empty_sync_cap).
        {
            using tqllm::ds41_plan_empty_sync_cap;
            const size_t slot_b = 12u * 1000u * 1000u;
            std::vector<int> burst;
            for (int e = 0; e < 24; ++e) burst.push_back(e);
            const auto all_ram = [](int) { return true; };
            const auto no_ram = [](int) { return false; };
            const int cap_x4 = ds41_plan_empty_sync_cap(burst, all_ram, true, slot_b, 16, 6.6, 0.0, nullptr, 55.0, true);
            const int cap_x8 = ds41_plan_empty_sync_cap(burst, all_ram, true, slot_b, 16, 13.4, 0.0, nullptr, 55.0, true);
            check(cap_x4 > 0 && cap_x4 < cap_x8 && cap_x8 < 24,
                  "empty_sync_cap: scales with PCIe link speed and caps cold burst below full miss set");
            const int cap_none_ram = ds41_plan_empty_sync_cap(burst, no_ram, true, slot_b, 16, 13.4, 0.0, nullptr, 55.0, false);
            check(cap_none_ram == 0, "empty_sync_cap: zero promotable RAM misses returns 0 even when !allow_zero");
            const int cap_1_x4_zero = ds41_plan_empty_sync_cap({7}, all_ram, true, slot_b, 16, 6.6, 0.0, nullptr, 55.0, true);
            const int cap_1_x4_floor = ds41_plan_empty_sync_cap({7}, all_ram, true, slot_b, 16, 6.6, 0.0, nullptr, 55.0, false);
            check(cap_1_x4_zero == 0 && cap_1_x4_floor == 1,
                  "empty_sync_cap: single miss on x4 defers to async when allow_zero, floors to 1 when !allow_zero");
            // Repeated miss IDs (multi-token reuse) raise GPU promotion preference above single-token misses on x4.
            const int cap_single_pair = ds41_plan_empty_sync_cap({3, 5}, all_ram, true, slot_b, 16, 6.6, 0.0, nullptr, 55.0, true);
            const std::vector<int> dup_ram = {3, 3, 3, 3, 3, 3, 5, 5, 5, 5, 5, 5};
            const int cap_dup = ds41_plan_empty_sync_cap(dup_ram, all_ram, true, slot_b, 16, 6.6, 0.0, nullptr, 55.0, true);
            check(cap_single_pair == 0 && cap_dup == 1,
                  "empty_sync_cap: repeated multi-token miss IDs promote synchronously on x4 where single-token pair stays async");
            // Mixed RAM + disk misses: 3 four-token disk misses credit ~1.74 ms overlap (enough to promote RAM miss 1 on x4;
            // flat 1-token fallback would only credit ~0.93 ms and stay 0), and uncalibrated HostTierCpuTiming matches nullptr.
            const std::vector<int> mixed = {1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4};
            const auto only_1_ram = [](int id) { return id == 1; };
            const tqllm::HostTierCpuTiming invalid_cost{};
            const int cap_mixed_null = ds41_plan_empty_sync_cap(mixed, only_1_ram, true, slot_b, 16, 6.6, 0.0, nullptr, 55.0, true);
            const int cap_mixed_inv = ds41_plan_empty_sync_cap(mixed, only_1_ram, true, slot_b, 16, 6.6, 0.0, &invalid_cost, 55.0, true);
            check(cap_mixed_null == 1 && cap_mixed_inv == cap_mixed_null,
                  "empty_sync_cap: mixed RAM+disk misses credit multi-token disk CPU overlap and ignore invalid cpu_cost");
            // require_empty_ram=false treats every unique miss as promotable regardless of in_ram().
            const int cap_no_req = ds41_plan_empty_sync_cap(burst, no_ram, /*require_empty_ram=*/false, slot_b, 16, 13.4, 0.0, nullptr, 55.0, true);
            check(cap_no_req == cap_x8, "empty_sync_cap: require_empty_ram=false ignores in_ram predicate");
        }

        // 15) Deferred verify async promotion queue/sort/commit (verify(1) and multi-token verify(n)).
        {
            using tqllm::Ds41PendingAsyncPromote;
            using tqllm::ds41_filter_committed_async_promotes;
            using tqllm::ds41_queue_async_promotes;
            using tqllm::ds41_take_ready_async_promotes;
            std::vector<Ds41PendingAsyncPromote> v1_pend;
            // Production verify(1) enqueue: defer_heat=false, verify_recording=true -> must hold until commit.
            ds41_queue_async_promotes(v1_pend, 0, {10}, 0.0f, /*defer_heat=*/false, /*verify_recording=*/true, /*empty_only=*/true);
            ds41_queue_async_promotes(v1_pend, 0, {11}, 250.0f, /*defer_heat=*/false, /*verify_recording=*/false, /*empty_only=*/false);
            // Mid-verify flush must NOT release expert 10 before commit_verify(), while expert 11 is ready.
            auto pre_commit = v1_pend;
            const auto ready_mid = ds41_take_ready_async_promotes(pre_commit);
            check(ready_mid.size() == 1 && ready_mid[0].expert_id == 11 && pre_commit.size() == 1 && pre_commit[0].expert_id == 10,
                  "queue_async_promotes: verify_recording=true holds verify(1) promotion until commit");
            const std::vector<std::vector<int>> empty_routes(1);
            const auto v1_rej = ds41_filter_committed_async_promotes(v1_pend, empty_routes, /*verify_n=*/1, /*k=*/0, 6);
            check(v1_rej.size() == 1 && v1_rej[0].expert_id == 11 && !v1_rej[0].defer_heat,
                  "filter_committed_async: verify(1)->commit(0) drops speculative empty_only and keeps committed item");
            auto v1_acc = ds41_filter_committed_async_promotes(v1_pend, empty_routes, /*verify_n=*/1, /*k=*/1, 6);
            check(v1_acc.size() == 2 && v1_acc[0].expert_id == 10 && !v1_acc[0].defer_heat && v1_acc[0].empty_only,
                  "filter_committed_async: verify(1)->commit(1) accepts speculative empty_only and clears defer_heat");
            // Explicit empty_only priority beats even a >100 full-bank replacement ratio (250.0f).
            const auto sorted = ds41_take_ready_async_promotes(v1_acc);
            check(sorted.size() == 2 && sorted[0].expert_id == 10 && sorted[0].empty_only &&
                      sorted[1].expert_id == 11 && !sorted[1].empty_only,
                  "take_ready_async_promotes: empty_only ranks strictly ahead of replacement gain > 100");

            std::vector<Ds41PendingAsyncPromote> v4_pend;
            ds41_queue_async_promotes(v4_pend, 0, {8, 22}, 0.0f, true, true, true);
            ds41_queue_async_promotes(v4_pend, 0, {35}, 3.0f, true, true, false);
            const std::vector<std::vector<int>> v4_routes = {
                {1, 2, 3, 4, 5, 6,    // tok 0 (accepted)
                 7, 8, 9, 10, 11, 12, // tok 1 (accepted)
                 20, 21, 22, 23, 24, 25,  // tok 2 (rejected)
                 30, 31, 32, 33, 34, 35}  // tok 3 (rejected)
            };
            const auto v4_k2 = ds41_filter_committed_async_promotes(v4_pend, v4_routes, /*verify_n=*/4, /*k=*/2, 6);
            check(v4_k2.size() == 1 && v4_k2[0].expert_id == 8 && !v4_k2[0].defer_heat && v4_k2[0].empty_only,
                  "filter_committed_async: verify(4)->commit(2) keeps only accepted-prefix experts and clears defer_heat");
            const auto v4_k0 = ds41_filter_committed_async_promotes(v4_pend, v4_routes, /*verify_n=*/4, /*k=*/0, 6);
            check(v4_k0.empty(), "filter_committed_async: verify(4)->commit(0) drops all speculative items");
        }

        // 16) ExpertHeatPolicy::decode_long_decay exact burst-decay pre-compensation.
        {
            using tqllm::ExpertHeatPolicy;
            check(ExpertHeatPolicy::decode_long_decay(1, 3, 2) == ExpertHeatPolicy::kLongBurstDecay &&
                      ExpertHeatPolicy::decode_long_decay(1, 6, 2) == ExpertHeatPolicy::kLongDecay &&
                      ExpertHeatPolicy::decode_long_decay(1, 6, 3) == ExpertHeatPolicy::kLongBurstDecay &&
                      ExpertHeatPolicy::decode_long_decay(4, 24, 16) == ExpertHeatPolicy::kLongDecay,
                  "decode_long_decay: matches prepare_decode burst vs normal threshold");
            // Simulate 3 single-token burst steps (top_k=3, missing={4,6} -> n_missing=2 >= burst=2 -> kLongBurstDecay=0.985):
            // resident 3 credited on steps 0,1 (GPU prepare), CPU miss 5 credited via split pre-compensation on steps 0,1,2.
            // Exact compensation gives long_h[5]/long_h[3] = 2.955225 / 1.955225 = 1.5115 > 1.50;
            // uncompensated kLongDecay (0.998) drops long_h[5] to 2.91673 -> ratio 1.4918 < 1.50!
            ExpertHeatPolicy pol_exact, pol_bug;
            pol_exact.init(1, 8);
            pol_bug.init(1, 8);
            const std::vector<int> slot_ids = {0, 1, 2, 3};
            const std::vector<uint64_t> slot_ages = {1, 2, 3, 4};
            const std::vector<int> burst_missing = {4, 6};
            std::vector<uint8_t> prot;
            bool prob_lru = false;
            for (int step = 0; step < 3; ++step) {
                const float dl_ex = ExpertHeatPolicy::decode_long_decay(1, 3, burst_missing.size());
                pol_exact.credit_decode_split(0, {5}, 1.0f / ExpertHeatPolicy::kShortDecay, 1.0f / dl_ex);
                pol_bug.credit_decode_split(0, {5}, 1.0f / ExpertHeatPolicy::kShortDecay, 1.0f / ExpertHeatPolicy::kLongDecay);
                pol_exact.prepare_decode(0, 4, slot_ids, slot_ages, burst_missing, prot, prob_lru, /*top_k=*/3, /*n_tokens=*/1);
                pol_bug.prepare_decode(0, 4, slot_ids, slot_ages, burst_missing, prot, prob_lru, /*top_k=*/3, /*n_tokens=*/1);
                const std::vector<int> gpu_e = (step < 2) ? std::vector<int>{3, 4, 6} : std::vector<int>{0, 4, 6};
                pol_exact.credit_decode(0, gpu_e, 1.0f);
                pol_bug.credit_decode(0, gpu_e, 1.0f);
            }
            const float r_exact = pol_exact.long_h[5] / pol_exact.long_h[3];
            const float r_bug = pol_bug.long_h[5] / pol_bug.long_h[3];
            check(std::fabs(pol_exact.long_h[5] - (0.985f * 0.985f + 0.985f + 1.0f)) < 1e-4f &&
                      r_exact > 1.50f && r_bug < 1.50f,
                  "decode_long_decay: burst-decay pre-compensation keeps exact long_h across 1.50x promotion threshold");
        }
    }
}

void test_determinism_planners() {
    using tqllm::ds41_plan_pipe_waves;
    using tqllm::ds41_plan_super_admit_cap;
    using tqllm::ds41_super_admit_rem_gpu_ms;
    using tqllm::ds41_super_admit_trigger_wi;

    check(ds41_plan_pipe_waves(0, 0).empty(), "pipe_waves: empty");
    check(ds41_plan_pipe_waves(0, 3) == std::vector<uint8_t>({0, 0, 0}), "pipe_waves: ram only");
    check(ds41_plan_pipe_waves(2, 0) == std::vector<uint8_t>({1, 1}), "pipe_waves: nvme only");
    check(ds41_plan_pipe_waves(4, 4) == std::vector<uint8_t>({0, 1, 0, 1, 0, 1, 0, 1}), "pipe_waves: 1:1");
    check(ds41_plan_pipe_waves(4, 2) == std::vector<uint8_t>({0, 1, 0, 1, 1, 1}), "pipe_waves: fewer ram than nvme");
    check(ds41_plan_pipe_waves(4, 13) ==
              std::vector<uint8_t>({0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1}),
          "pipe_waves: spreads extra ram evenly ahead of nvme waves");

    for (size_t n_nvme = 0; n_nvme <= 8; ++n_nvme) {
        for (size_t n_scr = 0; n_scr <= 20; ++n_scr) {
            const auto plan = ds41_plan_pipe_waves(n_nvme, n_scr);
            const auto repeat = ds41_plan_pipe_waves(n_nvme, n_scr);
            size_t cnt_nvme = 0, cnt_scr = 0;
            for (uint8_t v : plan) {
                if (v == 1u) ++cnt_nvme;
                else if (v == 0u) ++cnt_scr;
            }
            check(plan == repeat && plan.size() == n_nvme + n_scr && cnt_nvme == n_nvme && cnt_scr == n_scr,
                  "pipe_waves: exact counts and deterministic repeat");
        }
    }

    const double ms_shared = ds41_super_admit_rem_gpu_ms(8192, 4096, true);
    const double ms_nosh = ds41_super_admit_rem_gpu_ms(8192, 4096, false);
    check(std::fabs(ms_shared - (0.008 * 4096.0 + 0.0007 * 8192.0)) < 1e-12,
          "super_admit_rem_gpu_ms: fixed structural estimate with shared expert");
    check(std::fabs(ms_nosh - (0.008 * 4096.0)) < 1e-12,
          "super_admit_rem_gpu_ms: fixed structural estimate without shared expert");
    check(ds41_super_admit_rem_gpu_ms(100, 200, false) == 0.0 &&
              ds41_super_admit_rem_gpu_ms(0, 0, true) == 0.0 &&
              ds41_super_admit_rem_gpu_ms(-5, -1, true) == 0.0 &&
              ds41_super_admit_rem_gpu_ms(std::numeric_limits<int>::min(), std::numeric_limits<int>::max(), false) ==
                  0.0,
          "super_admit_rem_gpu_ms: clamps non-positive remainders without signed underflow");
    check(ds41_plan_super_admit_cap(200, ms_shared, 3.5, size_t(20) * 1000 * 1000, 1) == 5u,
          "super_admit_rem_gpu_ms: composes cleanly with ds41_plan_super_admit_cap");

    check(ds41_super_admit_trigger_wi(0, 2) == 1 && ds41_super_admit_trigger_wi(0, 6) == 1 &&
              ds41_super_admit_trigger_wi(2, 4) == 3 && ds41_super_admit_trigger_wi(1, 2) == -1 &&
              ds41_super_admit_trigger_wi(-1, 4) == -1 && ds41_super_admit_trigger_wi(0, 1) == -1 &&
              ds41_super_admit_trigger_wi(std::numeric_limits<int>::max(), 4) == -1 &&
              ds41_super_admit_trigger_wi(0, std::numeric_limits<int>::min()) == -1,
          "super_admit_trigger_wi: deterministic sub-window trigger without signed overflow");
}

}  // namespace

int main() {
    test_budget_and_window();
    test_swa_points();
    test_candidate_stride();
    test_unbuilt_borrow_selection();
    test_hot_preserving_prefill_lots();
    test_ledger_survives_moved_borrow();
    test_tail_hot_across_windows();
    test_slot_weights();
    test_adaptive_heat_policy();
    test_coexec_partitioners();
    test_determinism_planners();
    ds41_plan_tests::run_host_tier_tests(check);
    if (failures) return 1;
    std::puts("ds41_plan: ok");
    return 0;
}
