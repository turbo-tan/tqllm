// --split layer memory fit (src/engine/split_fit.hpp): two ranks with a simple memory model (weights + KV per position,
// out of memory past the card) run the fit's loop as the engine does: the context it keeps is the largest that leaves the
// margin free on both ranks (within one 1024 block of it, or the line estimate), it never keeps a context that does not
// fit, it gives up only when the smallest context (-fitc) does not fit, with a per-rank message, and it stays bounded.
// With -fitl off it keeps the asked context or refuses after that one load, naming what each rank saw.
// A load that gives up the experts in host RAM loses against a shorter context that keeps them (#589).
#include "split_fit.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <tuple>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const std::string & what) { if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what.c_str()); ++failures; } }

struct Card {
    double total, weights, per_tok;  // bytes
    bool fit_lossy = true;
};
// noise: added to the free reading of load number i (page cache on unified memory moving between loads)
std::vector<double> noise;
int n_load = 0;
tqllm::SplitLoad load(const Card & c, uint32_t ctx) {
    const double need = c.weights + double(ctx) * c.per_tok;
    if (need > c.total) return {false, 0, uint64_t(c.total), c.fit_lossy};
    const double nz = size_t(n_load) < noise.size() ? noise[n_load] : 0;
    return {true, uint64_t(std::min(c.total, c.total - need + nz)), uint64_t(c.total), c.fit_lossy};
}
struct Result { tqllm::SplitFitStep last; int loads = 0; std::string error; };
Result run(const std::vector<Card> & cards, uint32_t asked, uint32_t min_ctx, uint64_t margin) {
    tqllm::SplitFit fit(asked, min_ctx, margin);
    Result r;
    n_load = 0;
    uint32_t ctx = asked;
    for (;;) {
        std::vector<tqllm::SplitLoad> seen;
        for (const auto & c : cards) seen.push_back(load(c, ctx));
        ++r.loads;
        ++n_load;
        r.last = fit.next(ctx, seen);
        if (r.last.kind == tqllm::SplitFitStep::fail) { r.error = fit.failure(ctx); return r; }
        if (r.last.kind == tqllm::SplitFitStep::keep) return r;
        ctx = r.last.ctx;
        if (r.loads > 20) return r;
    }
}
// the largest context (1024 multiple) that leaves margin free on every card
uint32_t best(const std::vector<Card> & cards, uint64_t margin) {
    uint32_t b = ~0u;
    for (const auto & c : cards) b = std::min<uint32_t>(b, uint32_t((c.total - c.weights - double(margin)) / c.per_tok) / 1024 * 1024);
    return b;
}
// A MoE model whose expert banks fill the card up to the margin, so the free reading says nothing about the context.
// Contexts up to with_tier keep the experts in host RAM, up to without_tier the load works without them.
struct TierCard {
    uint32_t with_tier, without_tier;
    bool fit_lossy = true;
    bool reports = true;  // false: the load does not say that it dropped the tier (the fit before #589)
};
struct TierResult { tqllm::SplitFitStep last; int loads = 0; bool dropped = false; uint32_t over = 0; };
TierResult run_tier(const std::vector<TierCard> & cards, uint32_t asked, uint32_t min_ctx, uint64_t margin) {
    tqllm::SplitFit fit(asked, min_ctx, margin);
    TierResult r;
    uint32_t ctx = asked;
    while (r.loads < 20) {
        std::vector<tqllm::SplitLoad> seen;
        r.dropped = false;
        for (const auto & c : cards) {
            const bool loaded = ctx <= c.without_tier, drop = loaded && ctx > c.with_tier;
            r.dropped |= drop;
            seen.push_back({loaded, loaded ? margin + (16u << 20) : 0u, uint64_t(16e9), c.fit_lossy, drop && c.reports ? 48ull << 30 : 0u});
        }
        ++r.loads;
        r.last = fit.next(ctx, seen);
        r.over = fit.passed_over();
        if (r.last.kind != tqllm::SplitFitStep::load) return r;
        ctx = r.last.ctx;
    }
    return r;
}
}  // namespace

int main() {
    const uint64_t margin = 768ull << 20;
    // unsloth Q8_0 27B on 2 x 24 GB, one slot: loads at 131,072, out of memory at 196,608 (pod, 11-14)
    const std::vector<Card> q8 = {{24e9, 14.6e9, 60000}, {24e9, 14.4e9, 60000}};
    {
        const auto r = run(q8, 262144, 4096, margin);
        const uint32_t b = best(q8, margin);
        std::printf("Q8_0 2 x 24 GB, asked 262144: keeps %u after %d loads (best %u)\n", r.last.ctx, r.loads, b);
        check(r.last.kind == tqllm::SplitFitStep::keep, "a context fits: keep it");
        check(r.last.ctx >= 131072 && r.last.ctx <= b, "kept context between the measured 131,072 and the largest that fits");
        check(b - r.last.ctx <= 4 * 1024, "within 4 blocks of the largest fitting context");
        check(r.loads <= tqllm::SplitFit::kMaxLoads + 1, "bounded number of loads");
        const auto chk = load(q8[0], r.last.ctx), chk1 = load(q8[1], r.last.ctx);
        check(chk.loaded && chk.free_b >= margin && chk1.loaded && chk1.free_b >= margin, "the kept context fits on both ranks");
    }
    {   // uneven ranks: the fuller card decides
        const std::vector<Card> uneven = {{24e9, 12e9, 60000}, {24e9, 17e9, 60000}};
        const auto r = run(uneven, 196608, 4096, margin);
        const uint32_t b = best(uneven, margin);
        std::printf("uneven ranks, asked 196608: keeps %u after %d loads (best %u)\n", r.last.ctx, r.loads, b);
        check(r.last.kind == tqllm::SplitFitStep::keep && r.last.ctx <= b && b - r.last.ctx <= 4 * 1024, "the smaller rank's limit");
    }
    {   // fits as asked: one load, kept
        const auto r = run(q8, 65536, 4096, margin);
        check(r.last.kind == tqllm::SplitFitStep::keep && r.last.ctx == 65536 && r.loads == 1, "fits as asked: one load");
    }
    {   // a rank short of the margin (loaded) at the asked context: measured, the estimate lands in one more load or two
        const std::vector<Card> tight = {{24e9, 14.6e9, 60000}, {24e9, 14.4e9, 60000}};
        const auto r = run(tight, 150000 / 1024 * 1024, 4096, margin);
        check(r.last.kind == tqllm::SplitFitStep::keep && r.last.ctx <= best(tight, margin), "short of the margin: a smaller context that fits");
    }
    {   // GB10 pair, 27B TQ_L, 11-14: 102.46 GB free per rank after loading at 131,072, KV ~32.8 KB per position per rank
        const double total = 121.7e9, kv = 32.8e3, w = total - 102.46e9 - 131072 * kv;
        const std::vector<Card> gb10 = {{total, w, kv}, {total, w, kv}};
        const uint64_t m2 = uint64_t(102.46e9) + (2048ull << 20);  // the -fitt of the first pair run: limit ~65.5K
        const auto a = run(gb10, 131072, 4096, m2);
        std::printf("GB10, margin free+2 GiB: keeps %u after %d loads (best %u)\n", a.last.ctx, a.loads, best(gb10, m2));
        check(a.last.kind == tqllm::SplitFitStep::keep && a.last.ctx <= best(gb10, m2) && best(gb10, m2) - a.last.ctx <= 4 * 1024,
              "GB10 run 1: the limit sits at the halving, keep it");
        const uint64_t m1 = uint64_t(102.46e9) + (1024ull << 20);  // limit ~98K, between the halving and the asked context
        const auto b = run(gb10, 131072, 4096, m1);
        std::printf("GB10, margin free+1 GiB: keeps %u after %d loads (best %u)\n", b.last.ctx, b.loads, best(gb10, m1));
        check(b.last.kind == tqllm::SplitFitStep::keep && b.last.ctx > 65536 && b.last.ctx <= best(gb10, m1) &&
              best(gb10, m1) - b.last.ctx <= 4 * 1024, "GB10: the estimate lands between the halving and the asked context");
        // page cache shifting between loads (unified memory): one reading off by +-0.5 / 3 GB, the others exact. The fit
        // keeps a context that fits, in bounded loads, and lands near the limit
        for (double nz : {3e9, 0.5e9, -0.5e9}) {
            noise = {0, nz};
            const auto c = run(gb10, 131072, 4096, m1);
            noise.clear();
            std::printf("GB10 + %+.1f GB page-cache noise: keeps %u after %d loads\n", nz / 1e9, c.last.ctx, c.loads);
            check(c.last.kind == tqllm::SplitFitStep::keep && c.last.ctx <= best(gb10, m1) && c.loads <= tqllm::SplitFit::kMaxLoads,
                  "noisy readings: a fitting context, bounded loads");
            check(best(gb10, m1) - c.last.ctx <= 8 * 1024, "noisy readings: within 8 blocks of the limit");
        }
    }
    {   // nothing fits even at -fitc: fail, naming each rank
        const std::vector<Card> big = {{24e9, 23.8e9, 60000}, {24e9, 22e9, 60000}};
        const auto r = run(big, 131072, 4096, margin);
        std::printf("too big: %s\n", r.error.c_str());
        check(r.last.kind == tqllm::SplitFitStep::fail, "nothing fits: give up");
        check(r.error.find("rank 0") != std::string::npos && r.error.find("rank 1") != std::string::npos, "the error names both ranks");
        check(r.error.find("4096") != std::string::npos, "the error names the smallest context tried");
    }
    {   // Only the rank that fits has -fitl off. Its setting must also stop the rank that needed the retry.
        const uint32_t asked = 150000 / 1024 * 1024;
        std::vector<Card> tight = {{24e9, 14.6e9, 60000}, {24e9, 14.0e9, 60000}};
        const auto on = run(tight, asked, 4096, margin);
        check(on.last.kind == tqllm::SplitFitStep::keep && on.last.ctx < asked && on.loads > 1,
              "both ranks at -fitl on: a shorter context is loaded and kept");
        tight[1].fit_lossy = false;
        const auto kept = run(tight, 65536, 4096, margin);
        check(kept.last.kind == tqllm::SplitFitStep::keep && kept.last.ctx == 65536 && kept.loads == 1,
              "-fitl off: the asked context fits, kept after one load");
        const auto off = run(tight, asked, 4096, margin);
        std::printf("rank 1 veto: %s\n", off.error.c_str());
        check(off.last.kind == tqllm::SplitFitStep::fail && off.loads == 1,
              "only rank 1 at -fitl off: refuse the retry after one load");
        check(off.error.find(std::to_string(asked)) != std::string::npos && off.error.find("-fitl off") != std::string::npos &&
              off.error.find("rank 0:") != std::string::npos && off.error.find("(-fitt margin)") != std::string::npos &&
              off.error.find("rank 1: fits") != std::string::npos, "the error names the failed rank and the rank that fits");
        check(off.error.find("(-fitc)") == std::string::npos, "-fitl off: the error does not claim -fitc was reached");
        std::reverse(tight.begin(), tight.end());
        const auto off_first = run(tight, asked, 4096, margin);
        check(off_first.last.kind == tqllm::SplitFitStep::fail && off_first.loads == 1,
              "only rank 0 at -fitl off: refuse the retry after one load");
    }
    {
        const std::vector<Card> big = {{24e9, 23.8e9, 60000}, {24e9, 22e9, 60000, false}};
        const auto oom = run(big, 131072, 4096, margin);
        check(oom.last.kind == tqllm::SplitFitStep::fail && oom.loads == 1 &&
              oom.error.find("out of memory while loading") != std::string::npos,
              "-fitl off: out of memory at the asked context is refused at once, with the rank's reading");
        const auto floor = run(big, 4096, 4096, margin);
        check(floor.last.kind == tqllm::SplitFitStep::fail && floor.loads == 1 &&
              floor.error.find("(-fitc)") != std::string::npos && floor.error.find("drop -fitl off") == std::string::npos,
              "at the minimum context: dropping -fitl off cannot allow a shorter load");
    }
    // MoE experts in host RAM (#589, RTX 5080 16 GB, 422B file): their overhead on the card leaves room for a shorter context
    // than a load that drops them. Such a load succeeds and leaves the margin, so the fit has to be told.
    const std::vector<TierCard> one = {{36000, 52000}};
    {
        const auto r = run_tier(one, 65536, 4096, margin);
        check(r.last.kind == tqllm::SplitFitStep::keep && !r.dropped && r.last.ctx >= 32768 && r.last.ctx <= 36000 && r.loads <= 8,
              "65536 asked, 49152 fits only without the tier, 32768 with it: the tier stays, context " + std::to_string(r.last.ctx));
        check(r.over == 49152, "and the note names the longer one: " + std::to_string(r.over));
        const std::string n = tqllm::kept_tier_note(65536, r.over);
        check(n.find("--context 49152 -fitl off") != std::string::npos, n);

        const auto asked = run_tier(one, 49152, 4096, margin);
        check(asked.last.kind == tqllm::SplitFitStep::keep && !asked.dropped && asked.last.ctx >= 32000 && asked.last.ctx <= 36000,
              "the asked context itself fits only without the tier: a shorter one with it, context " + std::to_string(asked.last.ctx));
        check(tqllm::kept_tier_note(49152, asked.over).find("-fitl off keeps it") != std::string::npos, "the note says how to keep it");

        const auto fits = run_tier(one, 32768, 4096, margin);
        check(fits.last.ctx == 32768 && fits.loads == 1 && !fits.dropped && fits.over == 0 && tqllm::kept_tier_note(32768, 0).empty(),
              "fits as asked with the tier: one load, no note");
    }
    {   // a user's lower bound above every context that keeps the tier, and a card that never keeps it: the result without the rule
        std::vector<TierCard> silent = one;
        silent[0].reports = false;
        const auto want = run_tier(silent, 65536, 40960, margin);
        const auto r = run_tier(one, 65536, 40960, margin);
        check(r.last.kind == tqllm::SplitFitStep::keep && r.dropped && r.last.ctx == want.last.ctx && r.over == 0,
              "-fitc 40960: " + std::to_string(r.last.ctx) + " without the tier, as without the rule " + std::to_string(want.last.ctx));
        const std::vector<TierCard> never = {{0, 52000}};
        const auto low = run_tier(never, 65536, 4096, margin);
        check(low.last.kind == tqllm::SplitFitStep::keep && low.dropped && low.last.ctx >= 49152 && low.last.ctx <= 52000 && low.loads <= 9,
              "the tier never fits: the longest context without it, " + std::to_string(low.last.ctx) + " after " + std::to_string(low.loads) + " loads");
        const auto min = run_tier(never, 4096, 4096, margin);
        check(min.last.kind == tqllm::SplitFitStep::keep && min.dropped && min.loads == 1, "asked = -fitc: kept without the tier");
        const std::vector<TierCard> none = {{0, 1000}};
        const auto fail = run_tier(none, 65536, 4096, margin);
        check(fail.last.kind == tqllm::SplitFitStep::fail, "fits neither way: give up");
    }
    {   // -fitl off: no shorter context is allowed, the asked one is kept without the tier
        std::vector<TierCard> off = one;
        off[0].fit_lossy = false;
        const auto r = run_tier(off, 49152, 4096, margin);
        check(r.last.kind == tqllm::SplitFitStep::keep && r.last.ctx == 49152 && r.dropped && r.loads == 1, "-fitl off: the asked context, one load");
    }
    {   // --split layer: one rank without its tier is enough
        const std::vector<TierCard> two = {{90000, 120000}, {36000, 52000}};
        const auto r = run_tier(two, 65536, 4096, margin);
        check(r.last.kind == tqllm::SplitFitStep::keep && !r.dropped && r.last.ctx >= 32768 && r.last.ctx <= 36000,
              "two ranks, one drops its tier: context " + std::to_string(r.last.ctx));
    }
    {
        const std::string w = tqllm::dropped_tier_warning(48ull << 30, 49152, false);
        const std::string ws = tqllm::dropped_tier_warning(1, 4096, true);
        check(w.find("48.0 GiB") != std::string::npos && w.find("49152") != std::string::npos && w.find("smaller --context") != std::string::npos &&
              ws.find("smaller --context") == std::string::npos && ws.find("lower -fitc") != std::string::npos, "the warning: what, cost, what to do");
    }
    {   // Measured tier_fit_ctx cuts 6-7 binary search loads to 2 loads while preserving passed_over()
        auto run_hinted = [&](uint32_t asked, uint32_t min_ctx, uint32_t tier_max, uint32_t no_tier_max, uint32_t first_ctx = 0) {
            tqllm::SplitFit f(asked, min_ctx, margin);
            uint32_t ctx = (first_ctx >= min_ctx && first_ctx < asked) ? first_ctx : asked;
            int loads = 0;
            tqllm::SplitFitStep step{tqllm::SplitFitStep::fail, 0};
            bool dropped = false;
            for (;;) {
                ++loads;
                const bool ok_tier = ctx <= tier_max;
                const bool ok_any = ctx <= no_tier_max;
                const tqllm::SplitLoad ld{ok_any, ok_any ? margin : 0, margin * 20, true,
                                          (ok_any && !ok_tier) ? (12ull << 30) : 0,
                                          tier_max ? tier_max : 1u, no_tier_max ? no_tier_max : 1u};
                step = f.next(ctx, {ld});
                dropped = ld.dropped_tier > 0;
                if (step.kind != tqllm::SplitFitStep::load) break;
                ctx = step.ctx;
            }
            return std::tuple<tqllm::SplitFitStep, int, bool, uint32_t>{step, loads, dropped, f.passed_over()};
        };
        const auto [s1, l1, d1, p1] = run_hinted(65536, 4096, 57344, 61440);
        check(s1.kind == tqllm::SplitFitStep::keep && s1.ctx == 57344 && !d1 && l1 == 2 && p1 == 61440,
              "65536 OOM jumps straight to 57344 in 2 loads and reports passed_over 61440");
        const auto [s2, l2, d2, p2] = run_hinted(65536, 4096, 53248, 57344);
        check(s2.kind == tqllm::SplitFitStep::keep && s2.ctx == 53248 && !d2 && l2 == 2 && p2 == 57344,
              "auto tier jumps straight to 53248 in 2 loads and reports passed_over 57344");
        const auto [s3, l3, d3, p3] = run_hinted(61440, 4096, 57344, 61440);
        check(s3.kind == tqllm::SplitFitStep::keep && s3.ctx == 57344 && !d3 && l3 == 2 && p3 == 61440,
              "61440 dropped-tier jumps straight to 57344 in 2 loads");
        const auto [s4, l4, d4, p4] = run_hinted(65536, 61440, 57344, 61440);
        check(s4.kind == tqllm::SplitFitStep::keep && s4.ctx == 61440 && d4 && l4 == 2 && p4 == 0,
              "-fitc 61440 jumps directly to 61440 and keeps without tier in 2 loads");
        const auto [s5, l5, d5, p5] = run_hinted(65536, 4096, 57344, 61440, 53248);
        check(s5.kind == tqllm::SplitFitStep::keep && s5.ctx == 57344 && !d5 && l5 == 2 && p5 == 61440,
              "conservative first_ctx 53248 steps up to 57344 in 2 loads");
        const auto [s6, l6, d6, p6] = run_hinted(65536, 4096, 57344, 61440, 57344);
        check(s6.kind == tqllm::SplitFitStep::keep && s6.ctx == 57344 && !d6 && l6 == 1 && p6 == 61440,
              "exact first_ctx 57344 keeps in 1 load");
        const auto [s7, l7, d7, p7] = run_hinted(65536, 4096, 0, 0);
        check(s7.kind == tqllm::SplitFitStep::fail && l7 == 2,
              "impossible budget jumps to min_ctx and fails in 2 loads");
    }
    {   // NemoChonk 422B VMM 2 MiB granule step model (#589): 12 DSA layers, K=512 B/row, V=512 B/row, IK=256 B/row, idx=32*4 B/pos.
        // Between 57344 (847.000 MiB) and 58368 (919.125 MiB) lies a 72.125 MiB cliff; linear kv_bytes_per_pos bounces
        // 65536 -> 58368 -> 54272 -> 55296 -> 56320 -> 57344 (6 loads).
        auto vmm_kv_bytes = [](uint32_t c) -> uint64_t {
            constexpr uint64_t gran = 2ull << 20;
            constexpr uint64_t n_attn = 12, row_k = 512, row_v = 512, row_ik = 256, idx_rows = 32;
            if (c <= 16384u) return n_attn * uint64_t(c) * (row_k + row_v + row_ik) + idx_rows * uint64_t(c) * 4u;
            const uint64_t gk = (uint64_t(c) * row_k + gran - 1u) / gran;
            const uint64_t gv = (uint64_t(c) * row_v + gran - 1u) / gran;
            const uint64_t gik = (uint64_t(c) * row_ik + gran - 1u) / gran;
            return n_attn * (gk + gv + gik) * gran + idx_rows * uint64_t(c) * 4u;
        };
        auto run_vmm = [&](uint32_t asked, uint32_t min_ctx, uint64_t tier_kv_budget, uint64_t no_tier_kv_budget) {
            tqllm::SplitFit f(asked, min_ctx, margin);
            uint32_t ctx = asked;
            int loads = 0;
            tqllm::SplitFitStep step{tqllm::SplitFitStep::fail, 0};
            bool dropped = false;
            std::vector<uint32_t> trace;
            while (loads < 12) {
                ++loads;
                trace.push_back(ctx);
                const uint64_t kv = vmm_kv_bytes(ctx);
                const bool ok_tier = tier_kv_budget >= kv;
                const bool ok_any = no_tier_kv_budget >= kv;
                const uint32_t th = tqllm::fit_ctx_from_kv_cost(ctx, tier_kv_budget, kv, vmm_kv_bytes);
                const uint32_t nh = tqllm::fit_ctx_from_kv_cost(ctx, no_tier_kv_budget, kv, vmm_kv_bytes);
                const tqllm::SplitLoad ld{ok_any, ok_any ? margin : 0, margin * 20, true,
                                          (ok_any && !ok_tier) ? (12ull << 30) : 0, th, nh};
                step = f.next(ctx, {ld});
                dropped = ld.dropped_tier > 0;
                if (step.kind != tqllm::SplitFitStep::load) break;
                ctx = step.ctx;
            }
            return std::tuple<tqllm::SplitFitStep, int, bool, uint32_t, std::vector<uint32_t>>{
                step, loads, dropped, f.passed_over(), std::move(trace)};
        };
        const auto [sv1, lv1, dv1, pv1, tv1] = run_vmm(65536, 4096, 865ull << 20, 930ull << 20);
        std::printf("VMM c1_12g_65k: keeps %u after %d loads (passed_over %u, trace:", sv1.ctx, lv1, pv1);
        for (uint32_t c : tv1) std::printf(" %u", c);
        std::printf(")\n");
        check(sv1.kind == tqllm::SplitFitStep::keep && sv1.ctx == 57344 && !dv1 && lv1 == 2 && pv1 == 61440,
              "VMM c1_12g_65k jumps 65536 -> 57344 in 2 loads (passed_over 61440)");
        for (uint64_t b_mib : {863ull, 870ull}) {
            const auto [sb, lb, db, pb, tb] = run_vmm(65536, 4096, b_mib << 20, 930ull << 20);
            check(sb.kind == tqllm::SplitFitStep::keep && sb.ctx == 57344 && !db && lb == 2 && pb == 61440,
                  "VMM bug-window " + std::to_string(b_mib) + " MiB jumps in 2 loads");
        }
        const auto [sv3, lv3, dv3, pv3, tv3] = run_vmm(65536, 4096, 828ull << 20, 930ull << 20);
        check(sv3.kind == tqllm::SplitFitStep::keep && sv3.ctx == 53248 && !dv3 && lv3 == 2 && pv3 == 61440,
              "VMM c3_auto_65k jumps 65536 -> 53248 in 2 loads (passed_over 61440)");
        const auto [sv4, lv4, dv4, pv4, tv4] = run_vmm(65536, 61440, 865ull << 20, 930ull << 20);
        check(sv4.kind == tqllm::SplitFitStep::keep && sv4.ctx == 61440 && dv4 && lv4 == 2 && pv4 == 0,
              "VMM c4_12g_fitc61k jumps 65536 -> 61440 dropped in 2 loads");
        const auto [sv5, lv5, dv5, pv5, tv5] = run_vmm(61440, 4096, 865ull << 20, 930ull << 20);
        check(sv5.kind == tqllm::SplitFitStep::keep && sv5.ctx == 57344 && !dv5 && lv5 == 2 && pv5 == 61440,
              "VMM c5_12g_61k jumps 61440 -> 57344 in 2 loads (passed_over 61440)");
        const auto [sv6, lv6, dv6, pv6, tv6] = run_vmm(57344, 4096, 865ull << 20, 930ull << 20);
        check(sv6.kind == tqllm::SplitFitStep::keep && sv6.ctx == 57344 && !dv6 && lv6 == 1 && pv6 == 0,
              "VMM exact 57344 keeps in 1 load");
        check(tqllm::fit_ctx_from_kv_cost(65536, 100, 100, [](uint32_t) { return uint64_t(0); }) == 0u,
              "fit_ctx_from_kv_cost zero cost -> unknown");
        check(tqllm::fit_ctx_from_kv_cost(65536, 1, vmm_kv_bytes(65536) + 1u, vmm_kv_bytes) == 1u,
              "fit_ctx_from_kv_cost deficit >= cur_kv -> sentinel 1");
        check(tqllm::fit_ctx_from_kv_cost(58000, 847ull << 20, vmm_kv_bytes(58000), vmm_kv_bytes) == 57344u,
              "fit_ctx_from_kv_cost exact 847 MiB hits 57344");
        check(tqllm::fit_ctx_from_kv_cost(58000, (847ull << 20) - 1u, vmm_kv_bytes(58000), vmm_kv_bytes) == 56320u,
              "fit_ctx_from_kv_cost 847 MiB - 1 B steps down to 56320");
        check(tqllm::fit_ctx_from_kv_cost(16384, 242ull << 20, vmm_kv_bytes(16384), vmm_kv_bytes) == 16384u,
              "fit_ctx_from_kv_cost flat <= 16384 exact");
        check(tqllm::fit_ctx_from_kv_cost(16384, UINT64_MAX, 0, vmm_kv_bytes) == (UINT32_MAX / 1024u * 1024u),
              "fit_ctx_from_kv_cost huge surplus saturates cleanly");
    }
    {   // Bug 1: hinted retries must never drop below unaligned -fitc (min_ctx_)
        tqllm::SplitFit f(6144, 5000, margin);
        const auto s1 = f.next(6144, {{true, margin, margin * 20, true, 12ull << 30, 5120, 6144}});
        check(s1.kind == tqllm::SplitFitStep::load && s1.ctx == 5120, "bug1a: 6144 -> 5120");
        const auto s2 = f.next(5120, {{true, margin, margin * 20, true, 12ull << 30, 5000, 6144}});
        check(s2.kind == tqllm::SplitFitStep::load && s2.ctx == 5000,
              "bug1a: unaligned -fitc 5000 clamps target to 5000, got " + std::to_string(s2.ctx));
        const auto s3 = f.next(5000, {{true, margin, margin * 20, true, 0, 5000, 6144}});
        check(s3.kind == tqllm::SplitFitStep::keep && s3.ctx == 5000, "bug1a: keeps 5000");

        tqllm::SplitFit f2(5120, 5000, margin);
        const auto s4 = f2.next(5120, {{true, margin, margin * 20, true, 12ull << 30, 5120, 5120}});
        check(s4.kind == tqllm::SplitFitStep::load && s4.ctx == 5000,
              "bug1b: contradicted hint at 5120 with -fitc 5000 tries 5000, got " + std::to_string(s4.ctx));
    }
    {   // Bug 2: partial/contradicted hints, kMaxLoads guard on fitting branch, and aligned bad_ clamp
        tqllm::SplitFit f_oom(65536, 4096, margin);
        const auto s_oom = f_oom.next(65536, {
            {false, 0, margin * 20, true, 0, 0, 0},
            {true, margin + 1, margin * 20, true, 0, 98304, 98304},
        });
        check(s_oom.kind == tqllm::SplitFitStep::load && s_oom.ctx == 32768,
              "bug2a: OOM rank with h=0 invalidates peer hint, halves to 32768, got " + std::to_string(s_oom.ctx));

        tqllm::SplitFit f_drop(65536, 4096, margin);
        const auto s_drop = f_drop.next(65536, {
            {true, margin, margin * 20, true, 12ull << 30, 0, 65536},
            {true, margin + 1, margin * 20, true, 0, 98304, 98304},
        });
        check(s_drop.kind == tqllm::SplitFitStep::load && s_drop.ctx == 32768,
              "bug2b: tier-dropping rank with tier_fit_ctx=0 invalidates peer hint, got " + std::to_string(s_drop.ctx));

        tqllm::SplitFit f_con0(65536, 4096, margin);
        const auto s_con0 = f_con0.next(65536, {{false, 0, margin * 20, true, 0, 65536, 65536}});
        check(s_con0.kind == tqllm::SplitFitStep::load && s_con0.ctx == 32768,
              "bug2c: contradicted hint hb>=ctx with ok==0 halves to 32768, got " + std::to_string(s_con0.ctx));

        tqllm::SplitFit f_con_ok(65536, 4096, margin);
        check(f_con_ok.next(65536, {{false, 0, margin * 20, true, 0, 0, 0}}).ctx == 32768, "bug2d setup 1");
        check(f_con_ok.next(32768, {{true, margin, margin * 20, true, 0, 49152, 49152}}).ctx == 49152, "bug2d setup 2");
        const auto s_con_ok = f_con_ok.next(49152, {{false, 0, margin * 20, true, 0, 49152, 49152}});
        check(s_con_ok.kind == tqllm::SplitFitStep::load && s_con_ok.ctx != 48128 && s_con_ok.ctx == 16384,
              "bug2d: contradicted hint with ok>0 falls back to between(), got " + std::to_string(s_con_ok.ctx));

        tqllm::SplitFit f_cap(65536, 4096, margin);
        check(f_cap.next(65536, {{false, 0, margin * 20, true, 0, 61440, 61440}}).ctx == 61440, "bug2e load 1");
        check(f_cap.next(61440, {{false, 0, margin * 20, true, 0, 57344, 57344}}).ctx == 57344, "bug2e load 2");
        check(f_cap.next(57344, {{false, 0, margin * 20, true, 0, 53248, 53248}}).ctx == 53248, "bug2e load 3");
        check(f_cap.next(53248, {{false, 0, margin * 20, true, 0, 49152, 49152}}).ctx == 49152, "bug2e load 4");
        check(f_cap.next(49152, {{false, 0, margin * 20, true, 0, 45056, 45056}}).ctx == 45056, "bug2e load 5");
        check(f_cap.next(45056, {{false, 0, margin * 20, true, 0, 32768, 32768}}).ctx == 32768, "bug2e load 6");
        check(f_cap.next(32768, {{true, margin, margin * 20, true, 0, 0, 0}}).ctx == 16384, "bug2e load 7");
        const auto s_cap = f_cap.next(16384, {{true, margin, margin * 20, true, 0, 40960, 40960}});
        check(s_cap.kind == tqllm::SplitFitStep::load && s_cap.ctx == 32768,
              "bug2e: loads_>=kMaxLoads ignores hint when ctx<ok_ and reloads ok_=32768, got " + std::to_string(s_cap.ctx));

        tqllm::SplitFit f_align(50000, 4096, margin);
        check(f_align.next(50000, {{false, 0, margin * 20, true, 0, 40960, 40960}}).ctx == 40960, "bug2f load 1");
        check(f_align.next(40960, {{true, margin, margin * 20, true, 0, 0, 0}}).ctx == 20480, "bug2f load 2");
        const auto s_align = f_align.next(50000, {{false, 0, margin * 20, true, 0, 49152, 49152}});
        check(s_align.kind == tqllm::SplitFitStep::load && s_align.ctx == 49152,
              "bug2f: unaligned bad_=50000 aligns hinted retry to 49152, got " + std::to_string(s_align.ctx));
    }
    {   // Bug 3: passed_over() clamps below raw failing tier-dropped loads and requires nb > tb
        tqllm::SplitFit f_p1(65536, 4096, margin);
        check(f_p1.next(65536, {{true, margin - 1, margin * 20, true, 12ull << 30, 57344, 65536}}).ctx == 57344, "bug3a load 1");
        check(f_p1.next(57344, {{true, margin, margin * 20, true, 0, 57344, 65536}}).kind == tqllm::SplitFitStep::keep, "bug3a load 2");
        check(f_p1.passed_over() == 64512,
              "bug3a: passed_over clamps below raw-failing dropped-tier 65536 to 64512, got " + std::to_string(f_p1.passed_over()));

        tqllm::SplitFit f_p2(65536, 4096, margin);
        check(f_p2.next(65536, {{true, margin - 1, margin * 20, true, 0, 57344, 57344}}).ctx == 57344, "bug3b load 1");
        check(f_p2.next(57344, {{true, margin, margin * 20, true, 0, 57344, 57344}}).kind == tqllm::SplitFitStep::keep, "bug3b load 2");
        check(f_p2.passed_over() == 0,
              "bug3b: passed_over returns 0 when tb==nb (no host tier), got " + std::to_string(f_p2.passed_over()));
        tqllm::SplitFit f_p2b(65536, 4096, margin);
        check(f_p2b.next(65536, {{true, margin - 1, margin * 20, true, 0, 57344, 57344}}).ctx == 57344, "bug3b2 load 1");
        check(f_p2b.next(57344, {{true, margin, margin * 20, true, 0, 61440, 61440}}).kind == tqllm::SplitFitStep::load, "bug3b2 load 2");
        check(f_p2b.next(61440, {{true, margin - 1, margin * 20, true, 0, 57344, 57344}}).ctx == 57344, "bug3b2 load 3");
        check(f_p2b.passed_over() == 0,
              "bug3b2: passed_over returns 0 when tb==nb=61440 (no host tier), got " + std::to_string(f_p2b.passed_over()));

        tqllm::SplitFit f_p3(65536, 4096, margin);
        check(f_p3.next(65536, {{true, margin - 1, margin * 20, true, 0, 57344, 57344}}).ctx == 57344, "bug3c load 1");
        check(f_p3.next(57344, {{true, margin, margin * 20, true, 0, 0, 61440}}).kind == tqllm::SplitFitStep::load, "bug3c load 2");
        check(f_p3.passed_over() == 0,
              "bug3c: passed_over returns 0 when tier_fit_ctx is unknown, got " + std::to_string(f_p3.passed_over()));
    }
    {   // Bug 4: reloading a previously fitting ok_ that now drops tier must not return {load, ok_}
        tqllm::SplitFit f_r1(65536, 4096, margin);
        check(f_r1.next(65536, {{true, margin, margin * 20, true, 12ull << 30, 32768, 65536}}).ctx == 32768, "bug4a load 1");
        check(f_r1.next(32768, {{true, margin, margin * 20, true, 0, 49152, 65536}}).ctx == 49152, "bug4a load 2");
        check(f_r1.next(49152, {{true, margin, margin * 20, true, 12ull << 30, 32768, 65536}}).ctx == 32768, "bug4a load 3");
        const auto s_r1 = f_r1.next(32768, {{true, margin, margin * 20, true, 12ull << 30, 28672, 65536}});
        check(s_r1.kind == tqllm::SplitFitStep::load && s_r1.ctx == 28672,
              "bug4a: invalidates ok_=32768 and tries 28672, got kind=" + std::to_string(s_r1.kind) + " ctx=" + std::to_string(s_r1.ctx));

        tqllm::SplitFit f_r2(65536, 32768, margin);
        check(f_r2.next(65536, {{true, margin, margin * 20, true, 12ull << 30, 32768, 65536}}).ctx == 32768, "bug4b load 1");
        check(f_r2.next(32768, {{true, margin, margin * 20, true, 0, 49152, 65536}}).ctx == 49152, "bug4b load 2");
        check(f_r2.next(49152, {{true, margin, margin * 20, true, 12ull << 30, 32768, 65536}}).ctx == 32768, "bug4b load 3");
        const auto s_r2 = f_r2.next(32768, {{true, margin, margin * 20, true, 12ull << 30, 0, 65536}});
        check(s_r2.kind == tqllm::SplitFitStep::load && s_r2.ctx != 32768 && s_r2.ctx == 65536,
              "bug4b: reload failure at min_ctx falls back via without_tier(), got kind=" + std::to_string(s_r2.kind) +
                  " ctx=" + std::to_string(s_r2.ctx));

        tqllm::SplitFit f_r3(65536, 4096, margin);
        check(f_r3.next(65536, {{false, 0, margin * 20, true, 0, 32768, 32768}}).ctx == 32768, "bug4c load 1");
        check(f_r3.next(32768, {{true, margin + (200ull << 20), margin * 20, true, 0, 0, 0}}).ctx == 16384, "bug4c load 2");
        check(f_r3.next(16384, {{true, margin + (400ull << 20), margin * 20, true, 0, 0, 0}}).ctx == 49152, "bug4c load 3");
        check(f_r3.next(49152, {{false, 0, margin * 20, true, 0, 32768, 32768}}).ctx == 32768, "bug4c load 4");
        const auto s_r3 = f_r3.next(32768, {{true, margin, margin * 20, true, 12ull << 30, 0, 65536}});
        check(s_r3.kind == tqllm::SplitFitStep::load && s_r3.ctx < 32768,
              "bug4c: reload failure with lower ok_=16384 never returns 32768, got ctx=" + std::to_string(s_r3.ctx));
    }
    {   // Adversarial follow-up #1: contradicted hints (hb >= bad_) in fitting branch and without_tier()
        tqllm::SplitFit f_hb(65536, 4096, margin);
        check(f_hb.next(65536, {{false, 0, margin * 20, true, 0, 32768, 32768}}).ctx == 32768, "rev1a load 1");
        check(f_hb.next(32768, {{true, margin + (100ull << 20), margin * 20, true, 0, 0, 0}}).ctx == 16384, "rev1a load 2");
        check(f_hb.next(16384, {{true, margin + (300ull << 20), margin * 20, true, 0, 0, 0}}).ctx == 40960, "rev1a load 3");
        check(f_hb.next(49152, {{false, 0, margin * 20, true, 0, 0, 0}}).ctx == 40960, "rev1a load 4");
        const auto s_hb = f_hb.next(40960, {{true, margin + (40ull << 20), margin * 20, true, 0, 49152, 49152}});
        check(s_hb.kind == tqllm::SplitFitStep::load && s_hb.ctx == 46080,
              "rev1a: fitting branch ignores contradicted hb>=bad_ and uses between()=46080, got " + std::to_string(s_hb.ctx));

        tqllm::SplitFit f_wt(65536, 4096, margin);
        check(f_wt.next(65536, {{true, margin - 1, margin * 20, true, 12ull << 30, 0, 0}}).ctx == 32768, "rev1b load 1");
        check(f_wt.next(32768, {{true, margin, margin * 20, true, 12ull << 30, 0, 0}}).ctx == 16384, "rev1b load 2");
        check(f_wt.next(16384, {{true, margin, margin * 20, true, 12ull << 30, 0, 0}}).ctx == 8192, "rev1b load 3");
        check(f_wt.next(8192, {{true, margin, margin * 20, true, 12ull << 30, 0, 0}}).ctx == 4096, "rev1b load 4");
        const auto s_wt = f_wt.next(4096, {{true, margin, margin * 20, true, 12ull << 30, 0, 65536}});
        check(s_wt.kind == tqllm::SplitFitStep::load && s_wt.ctx == 49152,
              "rev1b: without_tier ignores contradicted nb>=bad_ and uses between()=49152, got " + std::to_string(s_wt.ctx));
    }
    {   // Adversarial follow-up #2: passed_over() uses the most recent visit to ok_
        tqllm::SplitFit f_po(65536, 4096, margin);
        check(f_po.next(65536, {{false, 0, margin * 20, true, 0, 32768, 32768}}).ctx == 32768, "rev2 load 1");
        check(f_po.next(32768, {{true, margin, margin * 20, true, 0, 49152, 61440}}).ctx == 49152, "rev2 load 2");
        check(f_po.next(49152, {{false, 0, margin * 20, true, 0, 32768, 32768}}).ctx == 32768, "rev2 load 3");
        check(f_po.next(32768, {{true, margin, margin * 20, true, 0, 32768, 32768}}).kind == tqllm::SplitFitStep::keep, "rev2 load 4");
        check(f_po.passed_over() == 0,
              "rev2: passed_over uses most recent ok_ load (tb==nb) instead of stale earlier hint, got " +
                  std::to_string(f_po.passed_over()));
    }
    {   // Adversarial follow-up #3: --exact strict failure message names --exact strict (not -fitl off)
        tqllm::SplitFit f_es(65536, 4096, margin);
        const auto s_es = f_es.next(65536, {{false, 0, margin * 20, false, 0, 0, 0}});
        check(s_es.kind == tqllm::SplitFitStep::fail, "rev3: refused");
        const std::string msg_strict = f_es.failure(65536, true);
        check(msg_strict.find("--exact strict") != std::string::npos && msg_strict.find("-fitl off") == std::string::npos &&
                  msg_strict.find("use --exact on / --exact off") != std::string::npos &&
                  msg_strict.find("too little free memory") != std::string::npos &&
                  msg_strict.find("out of memory") != std::string::npos,
              "rev3: exact_strict failure names --exact strict and low free memory: " + msg_strict);
    }
    std::puts(failures ? "split fit: FAILED" : "split fit: OK");
    return failures ? 1 : 0;
}
