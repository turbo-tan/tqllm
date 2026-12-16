// Pure CPU tests for DeepSeek-V4.1 VRAM budget, bank borrowing, and hot-preserving prefill lot planning.
#include "ds41_plan.hpp"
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

    // Borrowed layer respects temp_slots cap and records tail_hot.
    const auto bplan = ds41_plan_prefill_lots(buckets, 100, res, slots_bank, batch_cap, /*borrowed=*/true, /*temp_slots=*/4);
    check(!bplan.lots.empty(), "borrowed plan emits lots");
    for (const auto &lot : bplan.lots) check(int(lot.size()) <= 4, "borrowed lot respects temp_slots");
    check(bplan.tail_hot.size() == 8, "borrowed plan records tail_hot for refill");
}

void test_merge_refill() {
    using namespace tqllm;
    const auto merged = ds41_merge_refill_experts({10, 11, 12}, {11, 5, 6, 10, 7}, 5);
    const std::vector<int> want{10, 11, 12, 5, 6};
    check(merged == want, "refill merge prioritizes tail_hot then prev_hot without duplicates");
}

// The borrow that owns the hot lists is moved after the ledger is built (spec_prefill_begin assigns it into the
// session): the ledger callbacks must still see the lists the prefill writes later (ASan: no use after scope).
void test_ledger_survives_moved_borrow() {
    using namespace tqllm;
    struct Borrow {
        std::unique_ptr<BankLedger> ledger;
        std::shared_ptr<Ds41BorrowHot> hot = std::make_shared<Ds41BorrowHot>();
    };
    std::vector<int> banks{0, 1, 2};
    std::map<int, std::vector<int>> reloaded;
    auto make = [&] {
        Borrow b;
        Ds41BankHooks h;
        h.lru_layers = [&] { return banks; };
        h.bank_bytes = [](int) { return size_t(100); };
        h.free_bytes = [&] { return size_t(1000) - banks.size() * 100; };
        h.hot_residents = [](int l) { return std::vector<int>{l * 10, l * 10 + 1}; };
        h.release_bank = [&](int l) { banks.erase(std::find(banks.begin(), banks.end(), l)); };
        h.refill_cap = [](int) { return 3; };
        h.reload = [&](int l, const std::vector<int> &experts) {
            reloaded[l] = experts;
            return true;
        };
        b.ledger = std::make_unique<BankLedger>(ds41_ledger_ops(b.hot, std::move(h)));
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

    // 2. Scan protection & decode probation LRU: top (cap - prob_k) residents protected on scaled banks.
    ExpertHeatPolicy p2;
    p2.init(1, 128);
    p2.w_long[0] = 0.5f;
    for (int e = 0; e < 96; ++e) { p2.short_h[size_t(e)] = float(96 - e); p2.long_h[size_t(e)] = float(192 - e); }
    std::vector<int> s2(96);
    std::iota(s2.begin(), s2.end(), 0);
    std::vector<uint64_t> a2(96);
    for (int j = 0; j < 96; ++j) a2[size_t(j)] = uint64_t(200 - j);
    a2[90] = 1;  // make slot 90 the oldest among the bottom 6 probation slots (90..95)
    std::vector<uint8_t> drip(96, 0), prot2;
    bool use_lru = false;
    p2.prepare_decode(0, 96, s2, a2, {105}, prot2, use_lru);
    check(use_lru, "decode probation activates LRU when w_long >= 0.25 and cap >= 96");
    bool skipped = false;
    const int vic = p2.pick_victim(0, s2, a2, drip, [](int) { return false; }, prot2, use_lru, skipped);
    check(vic == 90, "probation LRU evicts oldest probation slot (90) while protecting top 90 blended residents");

    // 2b. Smaller 32-slot bank scales probation to 2 slots (30..31).
    ExpertHeatPolicy p_small;
    p_small.init(1, 48);
    p_small.w_long[0] = 0.5f;
    for (int e = 0; e < 32; ++e) { p_small.short_h[size_t(e)] = float(32 - e); p_small.long_h[size_t(e)] = float(64 - e); }
    std::vector<int> s_sm(32);
    std::iota(s_sm.begin(), s_sm.end(), 0);
    std::vector<uint64_t> a_sm(32, 50);
    a_sm[26] = 1;  // older, but protected (top 30)
    a_sm[30] = 2;  // oldest among bottom 2 probation slots (30..31)
    std::vector<uint8_t> drip_sm(32, 0), prot_sm;
    bool use_lru_sm = false;
    p_small.prepare_decode(0, 32, s_sm, a_sm, {40}, prot_sm, use_lru_sm);
    const int vic_sm = p_small.pick_victim(0, s_sm, a_sm, drip_sm, [](int) { return false; }, prot_sm, use_lru_sm, skipped);
    check(use_lru_sm && vic_sm == 30, "32-slot bank protects top 30 residents and runs probation LRU over bottom 2");

    // 3. Snapshot save/restore preserves exact state (used by drip_from_loader).
    const auto snap = p2.save_layer(0);
    p2.prepare_decode(0, 96, s2, a2, {105, 106, 107}, prot2, use_lru);
    p2.credit_decode(0, {105, 106, 107});
    check(p2.w_long[0] != snap.w_long, "decode burst mutates policy state");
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

    // 7b. Dynamic Split-K decode attention splits scale with SM count and kernel heads/CTA.
    check(ds41_attn_splits(64, 82, true) == 32 && ds41_attn_splits(64, 82, false) == 21,
          "RTX 3090 (82 SMs) selects 32 TC splits and 21 FP32 splits for 64 heads");
    check(ds41_attn_splits(64, 24, true) == 16 && ds41_attn_splits(64, 24, false) == 8,
          "small 24-SM GPU avoids over-splitting decode attention");
    check(ds41_attn_splits(64, 170, true) == 32 && ds41_attn_splits(128, 32, false) == 4,
          "Split-K decode attention clamps cleanly to [4, 32]");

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
    }
    // 9a. 128 GiB host: reserve=12 GiB, auto 60% cap=76.8 GiB -> usable=76.8 GiB, proportional 60/40 aligned to 512 MiB.
    const auto tp0 = ds41_plan_host_tier(96 * GiB, 128 * GiB, 60 * GiB, 100 * GiB, 2, 2, 2 * GiB);
    const auto tp1 = ds41_plan_host_tier(96 * GiB, 128 * GiB, 40 * GiB, 100 * GiB, 2, 2, 2 * GiB);
    check(tp0.reserve_bytes == 12 * GiB && tp0.want_bytes == 46 * GiB && tp1.want_bytes == 30 * GiB + 512 * MiB &&
          tp0.elastic_chunks == 92 && tp1.elastic_chunks == 61 && tp0.vram_overhead == 46 * 4 * MiB,
          "2-GPU host tier splits usable RAM proportionally into 512 MiB elastic chunks with VRAM overhead");
    // 9a2. Mixed-quant PCIe traffic weighting (sum slot_bytes^2) shifts usable host RAM toward heavier-expert rank,
    // while uniform-quant weights collapse identically to byte share:
    const auto tpw0 = ds41_plan_host_tier(96 * GiB, 128 * GiB, 56 * GiB, 114 * GiB, 2, 2, 2 * GiB, {}, false, 45.0, 100.0);
    const auto tpw1 = ds41_plan_host_tier(96 * GiB, 128 * GiB, 58 * GiB, 114 * GiB, 2, 2, 2 * GiB, {}, false, 55.0, 100.0);
    check(tpw1.want_bytes > tpw0.want_bytes && tpw1.want_bytes == 42 * GiB && tpw0.want_bytes == 34 * GiB + 512 * MiB,
          "weighted host-tier share gives heavier-expert rank proportionally more pinned chunks");
    // 9b. Exclusive copy_back is active below 85% combined (VRAM banks + host tier) and disabled at >= 85%:
    check(ds41_host_tier_needs_copy_back(31 * GiB, 52 * GiB),
          "partial 31/52 GiB host tier (without VRAM) enables copy_back");
    check(!ds41_host_tier_needs_copy_back(52 * GiB, 52 * GiB),
          "full-rank 52/52 GiB host tier stays inclusive with zero D2H copy_back");
    check(!ds41_host_tier_needs_copy_back(32 * GiB, 56 * GiB, 17 * GiB),
          "combined 49/56 GiB (87.5% >= 85%) stays inclusive MRU with zero D2H copy_back");
    check(ds41_host_tier_needs_copy_back(18 * GiB, 56 * GiB, 17 * GiB),
          "constrained 35/56 GiB (62.5% < 85%) keeps exclusive copy_back enabled");
    check(!ds41_host_tier_needs_copy_back(0, 52 * GiB),
          "disabled host tier disables copy_back");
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
    // 9d. 32 GiB host reserves 6 GiB (min reserve); 16 GiB disables cleanly if below min:
    const auto tp_32 = ds41_plan_host_tier(24 * GiB, 32 * GiB, 40 * GiB, 80 * GiB, 2, 2, 2 * GiB);
    check(tp_32.reserve_bytes == 6 * GiB && tp_32.want_bytes == 9 * GiB &&
          ds41_host_tier_needs_copy_back(tp_32.want_bytes, 40 * GiB),
          "32 GiB machine reserves 6 GiB and requires exclusive copy-back tier");
    const auto tp_16 = ds41_plan_host_tier(7 * GiB, 16 * GiB, 40 * GiB, 80 * GiB, 2, 2, 2 * GiB);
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
    // 9g. Prefill window limit: single-GPU allows 8192 with >=25% banks + sufficient host tier or free headroom;
    // multi-GPU --split layer (split_world > 1) caps at 4096 to preserve cross-rank pipeline overlap:
    auto lin_work = [](int w) -> size_t { return size_t(w) * (256u << 10); };  // 256 KiB/tok -> 4096=1G, 8192=2G
    check(ds41_prefill_window_limit(409600, 0, 64, lin_work, 384, 120, 4 * GiB, 2 * GiB, 1) == 8192,
          "single-GPU wide (>=25%) banks + sufficient host tier allow 8192-token 1-pass prefill");
    check(ds41_prefill_window_limit(409600, 0, 64, lin_work, 384, 120, 4 * GiB, 2 * GiB, 2) == 4096,
          "multi-GPU layer-split caps prefill window at 4096 to keep cross-rank pipeline overlap");
    check(ds41_prefill_window_limit(409600, 2 * GiB, 64, lin_work, 384, 384, 0, 0, 2) == 4096,
          "multi-GPU layer-split keeps 4096 micro-batches even with free headroom");
    check(ds41_prefill_window_limit(409600, 0, 64, lin_work, 384, 120, 0, 2 * GiB, 1) == 4096,
          "without host tier, borrowed prefill caps at 4096 tokens");
    check(ds41_prefill_window_limit(409600, 0, 64, lin_work, 384, 120, 1 * GiB, 2 * GiB, 1) == 4096,
          "host tier smaller than borrowed bytes caps prefill at 4096 tokens");
    check(ds41_prefill_window_limit(409600, 0, 64, lin_work, 384, 64, 4 * GiB, 2 * GiB, 1) == 4096,
          "narrow (<25%) banks cap borrowed prefill at 4096 tokens");
    check(ds41_prefill_window_limit(409600, 2 * GiB, 64, lin_work, 384, 384, 0, 0, 1) == 8192,
          "single-GPU large free headroom allows 8192-token prefill without borrowing");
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
    check(ds41_verify_attn_splits(64, 82, 1, 32) == 0 &&
          ds41_verify_attn_splits(64, 82, 2, 32) == 16 &&
          ds41_verify_attn_splits(64, 82, 5, 32) == 6 &&
          ds41_verify_attn_splits(64, 82, 8, 32) == 4 &&
          ds41_verify_attn_splits(64, 82, 5, 8) == 0,
          "verify Split-K splits saturate SMs while fitting inside attn_split_cap");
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
    }
    // 9k. ExpertHeatPolicy multi-token verify scaling: scales w_long drop by 1/n_tokens, suppresses burst decay,
    // and scales credit_decode by 1/n_tokens while preserving bit-identical behavior for n_tokens == 1.
    {
        ExpertHeatPolicy p1, p5;
        p1.init(1, 32);
        p5.init(1, 32);
        p1.w_long[0] = p5.w_long[0] = 0.80f;
        for (int e = 0; e < 16; ++e) p1.long_h[size_t(e)] = p5.long_h[size_t(e)] = 10.f;
        std::vector<int> sl(16);
        std::iota(sl.begin(), sl.end(), 0);
        std::vector<uint64_t> ag(16, 100);
        std::vector<uint8_t> pr1, pr5;
        bool lru1 = false, lru5 = false;
        const std::vector<int> miss = {20, 21, 22, 23, 24};
        p1.prepare_decode(0, 16, sl, ag, miss, pr1, lru1, 6, 1);
        p5.prepare_decode(0, 16, sl, ag, miss, pr5, lru5, 6, 5);
        check(std::fabs((0.80f - p1.w_long[0]) - 0.20f) < 1e-5f, "n=1 decode drops w_long by 0.04 per cold miss");
        check(std::fabs((0.80f - p5.w_long[0]) - 0.04f) < 1e-5f, "n=5 verify scales w_long drop by 1/n_tokens");
        check(p5.long_h[0] > p1.long_h[0] && std::fabs(p5.long_h[0] - 10.f * ExpertHeatPolicy::kLongDecay) < 1e-4f,
              "n>1 verify suppresses single-token burst decay on long_h");
        const float h20_before = p5.short_h[20];
        p5.credit_decode(0, {20}, 0.2f);
        check(std::fabs((p5.short_h[20] - h20_before) - 0.2f) < 1e-6f,
              "credit_decode(weight=1/n) applies fractional credit cleanly");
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
}
}  // namespace

int main() {
    test_budget_and_window();
    test_candidate_stride();
    test_unbuilt_borrow_selection();
    test_hot_preserving_prefill_lots();
    test_merge_refill();
    test_ledger_survives_moved_borrow();
    test_tail_hot_across_windows();
    test_slot_weights();
    test_adaptive_heat_policy();
    if (failures) return 1;
    std::puts("ds41_plan: ok");
    return 0;
}
