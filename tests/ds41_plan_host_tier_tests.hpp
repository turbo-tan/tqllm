#pragma once
// Pure CPU unit tests for shared HostTier explicit-reserve margins, chunk-trim validation,
// 2 MiB THP page-table VRAM overhead, and heterogeneous per-rank Pass-2 startup caps.
#include "ds41_plan.hpp"
#include "host_expert_tier.hpp"
#include "host_tier_rebalance.hpp"
#include "sized_slots.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace ds41_plan_tests {

template <typename CheckFn>
inline void run_host_tier_tests(CheckFn && check) {
    using namespace tqllm;
    constexpr uint64_t MiB = 1ull << 20;
    constexpr uint64_t GiB = 1ull << 30;
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();

    // 1. Explicit TQLLM_HOST_TIER_RESERVE margins & saturation safety (distinct chunk vs lazy sizes):
    check(ds41_host_tier_fit_margin(512 * MiB, 3, 768 * MiB, /*first_fit=*/true, /*explicit_reserve=*/true) == 768 * MiB,
          "explicit-reserve first-fit margin charges only lazy_host_bytes (no (1+ranks)*chunk inflation)");
    check(ds41_host_tier_fit_margin(512 * MiB, 3, 768 * MiB, /*first_fit=*/false, /*explicit_reserve=*/true) == 512 * MiB,
          "explicit-reserve re-attach margin uses 1-chunk hysteresis");
    check(ds41_host_tier_startup_keep(1 * GiB, 512 * MiB, 3, 768 * MiB, /*explicit_reserve=*/true) == 2 * GiB + 256 * MiB,
          "explicit-reserve startup keep equals reserve + sum_lazy + 1 chunk");
    check(ds41_host_tier_fit_margin(kMaxU64, 3, 512 * MiB, true, false) == kMaxU64 &&
              ds41_host_tier_startup_keep(kMaxU64 - 16u, 512 * MiB, 3, 512 * MiB, true) == kMaxU64,
          "fit_margin and startup_keep saturate without uint64 overflow");

    // 2. 3-GPU explicit-reserve startup caps with heterogeneous trimmed chunks (128 GiB DS4.1 FITQ2 scenario):
    {
        const uint64_t c0 = 488 * MiB, c1 = 504 * MiB, c2 = 496 * MiB;
        std::vector<Ds41HostTierBudget> buds(3);
        buds[0] = {61, 8, 106 * GiB, 1 * GiB, 512 * MiB, c0, 116 * GiB, kDs41HostTierBudgetExplicitReserve};
        buds[1] = {109, 12, 106 * GiB, 1 * GiB, 512 * MiB, c1, 116 * GiB, kDs41HostTierBudgetExplicitReserve};
        buds[2] = {42, 6, 106 * GiB, 1 * GiB, 0u, c2, 116 * GiB, kDs41HostTierBudgetExplicitReserve};
        // keep = 1G + 1G + 504M = 2.49 GiB -> attachable = 103.51 GiB; total planned = 61*488M + 109*504M + 42*496M = 103.06 GiB.
        check(ds41_host_tier_explicit_reserve(buds),
              "ds41_host_tier_explicit_reserve returns true when all active ranks set explicit reserve");
        const auto sc = ds41_host_tier_startup_caps(buds);
        check(sc == std::vector<int>({61, 109, 42}),
              "explicit-reserve heterogeneous startup caps grant 100% of trimmed chunks when total fits");

        // Tight RAM: water-fills whole rank-aligned chunks without wasting bytes on max(chunk_b) division.
        for (auto & b : buds) b.avail_bytes = 90 * GiB;
        const auto tight = ds41_host_tier_startup_caps(buds);
        const uint64_t keep_tight = 1 * GiB + 1 * GiB + c1;
        const uint64_t used_tight = uint64_t(tight[0]) * c0 + uint64_t(tight[1]) * c1 + uint64_t(tight[2]) * c2;
        check(tight[0] >= 8 && tight[0] <= 61 && tight[1] >= 12 && tight[1] <= 109 && tight[2] >= 6 && tight[2] <= 42 &&
                  used_tight <= 90 * GiB - keep_tight && (90 * GiB - keep_tight - used_tight) < c1,
              "heterogeneous startup caps water-fill tightly within attachable bytes and honor min/planned bounds");

        // Explicit TQLLM_HOST_TIER cap clamps heterogeneous aggregate bytes.
        for (auto & b : buds) { b.avail_bytes = 120 * GiB; b.host_cap_bytes = 60 * GiB; }
        const auto capped = ds41_host_tier_startup_caps(buds);
        const uint64_t used_cap = uint64_t(capped[0]) * c0 + uint64_t(capped[1]) * c1 + uint64_t(capped[2]) * c2;
        check(used_cap <= 60 * GiB && (60 * GiB - used_cap) < c1,
              "heterogeneous startup caps honor host_cap_bytes ceiling");

        // Unclamped demand weights under tight cap (attachable_b < max_i(planned[i] * chunk_b)):
        // proportional sharing keeps the 6.5x heavier rank larger, and victim selection drops the smaller rank.
        {
            std::vector<Ds41HostTierBudget> prop(2);
            prop[0] = {200, 6, 120 * GiB, 1 * GiB, 0u, 504 * MiB, 15000 * MiB, kDs41HostTierBudgetExplicitReserve};
            prop[1] = {31, 6, 120 * GiB, 1 * GiB, 0u, 496 * MiB, 15000 * MiB, kDs41HostTierBudgetExplicitReserve};
            const auto sp = ds41_host_tier_startup_caps(prop);
            check(sp == std::vector<int>({21, 8}) &&
                      uint64_t(sp[0]) * (504 * MiB) + uint64_t(sp[1]) * (496 * MiB) <= 15000 * MiB,
                  "heterogeneous water-fill weights use unclamped planned demand so heavier rank keeps larger share");

            std::vector<Ds41HostTierBudget> vic(2);
            vic[0] = {10, 5, 120 * GiB, 1 * GiB, 0u, 512 * MiB, 4608 * MiB, kDs41HostTierBudgetExplicitReserve};
            vic[1] = {100, 5, 120 * GiB, 1 * GiB, 0u, 510 * MiB, 4608 * MiB, kDs41HostTierBudgetExplicitReserve};
            const auto sv = ds41_host_tier_startup_caps(vic);
            check(sv == std::vector<int>({0, 9}),
                  "heterogeneous victim drop preserves larger-demand rank when sum(min_viable) exceeds budget");
        }

        // Mixed explicit/auto flags fail closed to conservative auto-mode keep + 99% slack.
        for (auto & b : buds) { b.avail_bytes = 106 * GiB; b.host_cap_bytes = 116 * GiB; }
        buds[2].flags = 0u;
        check(!ds41_host_tier_explicit_reserve(buds),
              "ds41_host_tier_explicit_reserve fails closed when any active rank uses auto reserve");
        const auto mixed = ds41_host_tier_startup_caps(buds);
        const uint64_t keep_auto = ds41_host_tier_startup_keep(1 * GiB, c1, 3, 1 * GiB, /*explicit_reserve=*/false);
        const uint64_t used_mixed = uint64_t(mixed[0]) * c0 + uint64_t(mixed[1]) * c1 + uint64_t(mixed[2]) * c2;
        check(used_mixed <= ds41_pct_of(106 * GiB - keep_auto, 99u) &&
                  (mixed[0] + mixed[1] + mixed[2] < 61 + 109 + 42),
              "mixed explicit/auto flags fail closed to conservative auto keep");

        // Disabled rank (chunk_bytes == 0) with lazy Engram still deducts its lazy bytes while active ranks stay explicit.
        // Tighten avail_bytes to exact explicit boundary: planned = 100*504M + 40*496M = 70240M;
        // explicit keep = 1024M + 1024M + 504M = 2552M -> 72792M fits under explicit, but NOT under auto (+2016M + 1%).
        const uint64_t exact_avail = 100 * c1 + 40 * c2 + (1 * GiB + 1 * GiB + c1);
        std::vector<Ds41HostTierBudget> asym(3);
        asym[0] = {0, 0, exact_avail, 0u, 512 * MiB, 0u, 0u, 0u};
        asym[1] = {100, 10, exact_avail, 1 * GiB, 512 * MiB, c1, 116 * GiB, kDs41HostTierBudgetExplicitReserve};
        asym[2] = {40, 6, exact_avail, 1 * GiB, 0u, c2, 116 * GiB, kDs41HostTierBudgetExplicitReserve};
        check(ds41_host_tier_explicit_reserve(asym),
              "disabled rank with chunk_bytes==0 does not clear active peers' explicit-reserve flag");
        const auto sc_asym = ds41_host_tier_startup_caps(asym);
        check(sc_asym == std::vector<int>({0, 100, 40}),
              "disabled rank with lazy bytes fits exact explicit boundary without triggering auto margin");
        asym[1].chunk_bytes = asym[2].chunk_bytes = 0u;
        check(!ds41_host_tier_explicit_reserve(asym),
              "ds41_host_tier_explicit_reserve returns false when no rank has an active HostTier");
    }

    // 3. Configurable 2 MiB THP page-table VRAM overhead in ds41_plan_host_tier:
    {
        const auto p4k = ds41_plan_host_tier(
            size_t(120 * GiB), size_t(128 * GiB), size_t(60 * GiB), size_t(100 * GiB), 2, 2, size_t(2 * GiB));
        const auto p2m = ds41_plan_host_tier(
            size_t(120 * GiB), size_t(128 * GiB), size_t(60 * GiB), size_t(100 * GiB), 2, 2, size_t(2 * GiB),
            {}, false, 0.0, 0.0, 0, true, false, size_t(2 * MiB));
        check(p4k.want_bytes == p2m.want_bytes && p4k.vram_overhead == 2u * p2m.vram_overhead &&
                  p2m.vram_overhead == (p2m.want_bytes / size_t(GiB)) * size_t(2 * MiB),
              "ds41_plan_host_tier honors 2 MiB/GiB THP page-table VRAM overhead");
    }

    // 4. Shared host_tier_try_trim_chunks validation (all_capped RAM reduction, uncapped extra chunks, rejection):
    {
        const std::vector<size_t> lb2 = {
            size_t(10 * MiB), size_t(10 * MiB), size_t(10 * MiB), size_t(10 * MiB),
            size_t(12 * MiB), size_t(12 * MiB), size_t(12 * MiB), size_t(12 * MiB),
        };
        const std::vector<int> vslots(8, 184);
        size_t chunk_b = size_t(512 * MiB);
        int elastic = 40;
        size_t want_b = size_t(elastic) * chunk_b;
        const auto pack2 = HostExpertTier::pack_chunk(lb2, chunk_b, 384, vslots, 1.0, elastic);
        auto out_pack = pack2;
        int min_v = 0;
        const bool ok_trim = host_tier_try_trim_chunks(
            chunk_b, elastic, want_b, pack2, &out_pack, &min_v, size_t(12 * MiB), 256u, 32u,
            [&](size_t cb) { return HostExpertTier::pack_chunk(lb2, cb, 384, vslots, 1.0, 40); });
        check(ok_trim && out_pack.all_capped && chunk_b == size_t(440 * MiB) &&
                  elastic == 40 && want_b == size_t(40) * size_t(440 * MiB) && out_pack.per_class == pack2.per_class &&
                  min_v > 0 && min_v <= elastic,
              "host_tier_try_trim_chunks trims dead tail to 2 MiB alignment while preserving every class block");

        size_t u_cb = size_t(512 * MiB);
        int u_el = 30;
        size_t u_wb = size_t(u_el) * u_cb;
        const std::vector<size_t> lb_u(4, size_t(19 * MiB));
        const std::vector<int> vs_u(4, 100);
        const auto pack_u = HostExpertTier::pack_chunk(lb_u, u_cb, 384, vs_u, 1.0, 0);
        const bool ok_u = host_tier_try_trim_chunks(
            u_cb, u_el, u_wb, pack_u, nullptr, nullptr, size_t(19 * MiB), 64u, 32u,
            [&](size_t cb) { return HostExpertTier::pack_chunk(lb_u, cb, 384, vs_u, 1.0, 0); });
        check(ok_u && u_cb == size_t(494 * MiB) && u_el == 31 && u_wb == size_t(31) * size_t(494 * MiB) &&
                  u_wb <= size_t(30) * size_t(512 * MiB),
              "host_tier_try_trim_chunks converts reclaimed tail bytes into extra full chunks within want_bytes");

        size_t rej_cb = size_t(512 * MiB);
        int rej_el = 40;
        size_t rej_wb = size_t(rej_el) * rej_cb;
        const auto rej_pack = HostExpertTier::pack_chunk(lb2, rej_cb, 384, vslots, 1.0, rej_el);
        int rej_min = 99;
        const bool rejected = host_tier_try_trim_chunks(
            rej_cb, rej_el, rej_wb, rej_pack, nullptr, &rej_min, size_t(12 * MiB), 256u, 32u,
            [&](size_t cb) { return HostExpertTier::pack_chunk(lb2, cb, 384, vslots, 1.0, 40); },
            [](const HostTierTrimResult &) { return false; });
        check(!rejected && rej_cb == size_t(512 * MiB) && rej_el == 40 && rej_wb == size_t(40) * size_t(512 * MiB) &&
                  rej_min == 99,
              "host_tier_try_trim_chunks leaves plan untouched when accept predicate rejects");
    }

    // 5. Shared closed-loop cross-rank HostTier rebalance (src/experts/host_tier_rebalance.hpp) for DS4.1:
    {
        check(host_tier_rebalance_max_shift(-1) == 12 && host_tier_rebalance_max_shift(0) == 12 &&
                  host_tier_rebalance_max_shift(1) == 6 && host_tier_rebalance_max_shift(2) == 3 &&
                  host_tier_rebalance_max_shift(3) == 2 && host_tier_rebalance_max_shift(9) == 2,
              "host_tier_rebalance_max_shift decays 12 -> 6 -> 3 -> 2");

        // 5a. 128 GiB DS4.1 FITQ2 (99.1% / 99.8% / 98.4% -> near_full_98=true on all 3 ranks):
        //     full guard freezes all 3 ranks despite skewed cold-start misses.
        std::vector<HostTierRebalanceRank> full3 = {
            {59, 88, 8, 420, 512 * MiB, 1024 * MiB, 384 * MiB},
            {108, 162, 12, 1600, 504 * MiB, 1024 * MiB, 384 * MiB},
            {41, 61, 6, 300, 508 * MiB, 1024 * MiB, 384 * MiB},
        };
        for (auto & r : full3) host_tier_apply_rebalance_full_guard(r, /*holds_all_chunks=*/0, /*near_full_98=*/true);
        check(host_tier_plan_rebalance(full3, 12, 400u, kDs41RebalanceVramPtSpare) == std::vector<int>({0, 0, 0}),
              "ds41 rebalance: full-coverage (>=98%) ranks ignore cold-start miss skew");

        // 5b. Partial-RAM 3-GPU DS4.1 (TQLLM_HOST_TIER=80, heterogeneous trimmed chunks):
        //     shifts chunks from over-provisioned rank to miss-heavy rank while conserving RAM bytes.
        std::vector<HostTierRebalanceRank> part3 = {
            {46, 69, 8, 150, 512 * MiB, 900 * MiB, 384 * MiB},
            {82, 123, 12, 1500, 504 * MiB, 900 * MiB, 384 * MiB},
            {32, 48, 6, 350, 508 * MiB, 900 * MiB, 384 * MiB},
        };
        for (auto & r : part3) host_tier_apply_rebalance_full_guard(r, 0, false);
        const auto d_part = host_tier_plan_rebalance(part3, 12, 400u, kDs41RebalanceVramPtSpare);
        check(d_part[0] < 0 && d_part[1] > 0 && d_part[2] == 0 &&
                  uint64_t(-d_part[0]) * part3[0].chunk_bytes >= uint64_t(d_part[1]) * part3[1].chunk_bytes,
              "ds41 rebalance: partial-RAM heterogeneous 3-GPU shifts from cold donor to miss-heavy receiver");

        // 5c. Asymmetric guard: rank 0 at >=98% is protected from donating while partial rank 2 donates to rank 1.
        std::vector<HostTierRebalanceRank> asym3 = part3;
        asym3[0].decode_misses = 0;
        asym3[2].decode_misses = 100;
        host_tier_apply_rebalance_full_guard(asym3[0], 0, /*near_full_98=*/true);
        const auto d_asym = host_tier_plan_rebalance(asym3, 12, 400u, kDs41RebalanceVramPtSpare);
        check(d_asym[0] == 0 && d_asym[1] > 0 && d_asym[2] < 0,
              "ds41 rebalance: near-full rank stays protected while partial cold peer donates to hot rank");

        // 5d. Non-per-expert exact holds_all_chunks allows donating surplus above holds_all without dropping below it.
        std::vector<HostTierRebalanceRank> surp2 = {
            {54, 75, 8, 50, 512 * MiB, 900 * MiB, 384 * MiB},
            {50, 75, 8, 950, 512 * MiB, 900 * MiB, 384 * MiB},
        };
        host_tier_apply_rebalance_full_guard(surp2[0], /*holds_all_chunks=*/50, /*near_full_98=*/true);
        host_tier_apply_rebalance_full_guard(surp2[1], /*holds_all_chunks=*/0, /*near_full_98=*/false);
        const auto d_surp = host_tier_plan_rebalance(surp2, 12, 400u, kDs41RebalanceVramPtSpare);
        check(d_surp == std::vector<int>({-4, 4}),
              "ds41 rebalance: exact holds_all_chunks donates only surplus chunks above full-coverage floor");

        // 5e. Tight receiver VRAM (<= keep + 64 MiB spare) blocks transfer; +2 MiB permits 1-chunk recovery.
        std::vector<HostTierRebalanceRank> tight_v = part3;
        tight_v[1].vram_free = tight_v[1].vram_keep + kDs41RebalanceVramPtSpare;
        auto tight_folded = tight_v;
        tight_folded[1].vram_keep += kDs41RebalanceVramPtSpare;
        check(host_tier_plan_rebalance(tight_v, 12, 400u, kDs41RebalanceVramPtSpare) == std::vector<int>({0, 0, 0}) &&
                  host_tier_plan_rebalance(tight_folded, 12) == std::vector<int>({0, 0, 0}),
              "ds41 rebalance: blocks transfer at keep + 64 MiB spare floor (explicit spare and folded vram_keep)");
        tight_v[1].vram_free += 2 * MiB;
        check(host_tier_plan_rebalance(tight_v, 12, 400u, kDs41RebalanceVramPtSpare) == std::vector<int>({-1, 1, 0}),
              "ds41 rebalance: one chunk of receiver PT headroom permits boundary recovery");

        // 5e2. Zero-miss guard (min_total_misses == 0 must not divide 0/0 -> NaN) and detached peer zeroing.
        std::vector<HostTierRebalanceRank> zero_m = part3;
        for (auto & r : zero_m) r.decode_misses = 0;
        check(host_tier_plan_rebalance(zero_m, 12, 0u) == std::vector<int>({0, 0, 0}),
              "ds41 rebalance: zero total misses returns no-op even with min_total_misses == 0");
        std::vector<HostTierRebalanceRank> det3 = {
            {0, 0, 0, 0, 0, 900 * MiB, 384 * MiB},
            {50, 75, 8, 100, 512 * MiB, 900 * MiB, 384 * MiB},
            {50, 75, 8, 800, 512 * MiB, 900 * MiB, 384 * MiB},
        };
        const auto d_det = host_tier_plan_rebalance(det3, 12, 400u, kDs41RebalanceVramPtSpare);
        check(d_det[0] == 0 && d_det[1] < 0 && d_det[2] > 0,
              "ds41 rebalance: detached rank with cleared misses does not block active peer rebalancing");

        // 5e3. Inclusive vs disjoint holds_all_chunks using real HostExpertTier::pack_chunk():
        //      14 layers x 384 x 10 MiB (53760 MiB) with 44/384 VRAM slots (6160 MiB) -> disjoint=94 (89.5% -> inclusive!),
        //      so effective holds_all must stay inclusive=106 (not freeze at 94 or drain 100 down to 94).
        //      With 240/384 VRAM slots (33600 MiB) -> disjoint=40 (38.1% < 85% -> copy-back!), effective=40.
        const std::vector<size_t> lb14(14, size_t(10 * MiB));
        const std::vector<int> v44(14, 44), v240(14, 240);
        const auto pk44 = HostExpertTier::pack_chunk(lb14, size_t(512 * MiB), 384, v44, 1.0, 0);
        const int inc44 = host_tier_need_chunks(lb14, pk44.per_layer, v44, 384, /*inclusive=*/true);
        const size_t tot14 = size_t(14) * 384u * size_t(10 * MiB);
        const size_t vram44 = size_t(14) * 44u * size_t(10 * MiB);
        const auto m94 = ds41_host_tier_mode(size_t(94) * size_t(512 * MiB), tot14, vram44);
        const int eff94 = ds41_host_tier_effective_holds_all(pk44.max_needed_chunks, inc44, size_t(512 * MiB),
                                                             tot14, vram44, m94.copy_back);
        check(pk44.max_needed_chunks == 94 && inc44 == 106 && !m94.copy_back && eff94 == 106,
              "ds41 rebalance: inclusive rank (>=85% RAM) uses inclusive holds_all=106 instead of disjoint=94");
        HostTierRebalanceRank r_inc{100, 120, 8, 500, 512 * MiB, 900 * MiB, 384 * MiB};
        host_tier_apply_rebalance_full_guard(r_inc, eff94, /*protect_near_full=*/false);
        check(r_inc.max_chunks == 106 && r_inc.min_viable == 8,
              "ds41 rebalance: inclusive rank at 100/106 can still grow to 106 and is not falsely drained to 94");
        const auto pk240 = HostExpertTier::pack_chunk(lb14, size_t(512 * MiB), 384, v240, 1.0, 0);
        const int inc240 = host_tier_need_chunks(lb14, pk240.per_layer, v240, 384, /*inclusive=*/true);
        const size_t vram240 = size_t(14) * 240u * size_t(10 * MiB);
        const auto m44 = ds41_host_tier_mode(size_t(44) * size_t(512 * MiB), tot14, vram240);
        const int eff44 = ds41_host_tier_effective_holds_all(pk240.max_needed_chunks, inc240, size_t(512 * MiB),
                                                             tot14, vram240, m44.copy_back);
        check(pk240.max_needed_chunks == 40 && m44.copy_back && eff44 == 40,
              "ds41 rebalance: disjoint copy-back rank uses exact disjoint holds_all=40");

        // 5e4. Compact multi-class SizedSlots: proven inclusive holds_all > attached lets a 98.4% rank with a
        //      starved class still receive surplus while protecting its >=98% min_viable floor from donation.
        std::vector<SizedSlots::Size> sz_exp(384);
        for (size_t e = 0; e < 384; ++e) {
            const uint32_t eb = (e < 192) ? uint32_t(4 * MiB) : uint32_t(8 * MiB);
            sz_exp[e] = {eb, eb, eb};  // 12 MiB vs 24 MiB experts
        }
        auto sslot = std::make_shared<SizedSlots>(std::move(sz_exp), 6);
        const std::vector<size_t> lb_mc(4, size_t(24 * MiB));
        const std::vector<std::shared_ptr<const SizedSlots>> lsz(4, sslot);
        const std::vector<int> vmc(4, 160);
        const auto pk_mc = HostExpertTier::pack_chunk(lb_mc, size_t(512 * MiB), 384, vmc, 1.05, 0, lsz);
        const int inc_mc = host_tier_proven_multi_class_need_chunks(pk_mc.per_class, pk_mc.layer_class_counts, vmc, 384);
        check(pk_mc.per_expert && pk_mc.per_class.size() == 2u && inc_mc > 32,
              "ds41 rebalance: real SizedSlots multi-class pack computes proven inclusive holds_all > partial attach");
        HostTierRebalanceRank r_mc{32, 60, 4, 800, 512 * MiB, 900 * MiB, 384 * MiB};
        host_tier_apply_rebalance_full_guard(r_mc, inc_mc, /*protect_near_full=*/true);
        check(r_mc.max_chunks == std::min(60, inc_mc) && r_mc.max_chunks > 32 && r_mc.min_viable == 32,
              "ds41 rebalance: compact multi-class 98.4% rank keeps growth room up to proven floor while protecting donation");

        // 5e5. Donor recovery target preserves unreclaimed chunks on zero or partial receiver attach.
        check(host_tier_rebalance_donor_target(50, 38, 0u, size_t(512 * MiB)) == 50 &&
                  host_tier_rebalance_donor_target(50, 41, uint64_t(5) * 512 * MiB, size_t(512 * MiB)) == 45 &&
                  host_tier_rebalance_donor_target(73, 68, uint64_t(4) * 504 * MiB, size_t(500 * MiB)) == 68,
              "host_tier_rebalance_donor_target deducts only receiver-funded whole chunks (preserves idle recovery)");

        // 5f. Elastic metadata headroom (+50% capped at max(aggregate full, min_full_chunks)) on single-host multi-GPU.
        check(host_tier_elastic_meta_chunks(60, 1, 1, size_t(512 * MiB), 50, lb14, 384) == 60 &&
                  host_tier_elastic_meta_chunks(60, 1, 3, size_t(512 * MiB), 50, lb14, 384) == 60 &&
                  host_tier_elastic_meta_chunks(60, 3, 3, size_t(512 * MiB), 50, lb14, 384) == 90 &&
                  host_tier_elastic_meta_chunks(90, 3, 3, size_t(512 * MiB), 50, lb14, 384) == 108,
              "host_tier_elastic_meta_chunks adds +50% headroom capped at full rank coverage on single-host multi-GPU");
        // Starved multi-class pool: aggregate blocks/chunk implies fewer chunks than inc_mc, so passing
        // min_full_chunks = inc_mc lifts the metadata ceiling up to the +50% cap so rebalance can reach full coverage.
        const int mc_meta_base = host_tier_elastic_meta_chunks(32, 3, 3, size_t(512 * MiB), pk_mc.total_blocks, lb_mc, 384);
        const int mc_meta_lifted =
            host_tier_elastic_meta_chunks(32, 3, 3, size_t(512 * MiB), pk_mc.total_blocks, lb_mc, 384, inc_mc);
        check(mc_meta_lifted == std::min(inc_mc, 48) && mc_meta_lifted >= mc_meta_base && mc_meta_lifted > 32,
              "host_tier_elastic_meta_chunks honors class-aware min_full_chunks ceiling for multi-class pools");
        HostTierRebalanceRank r_mc_meta{32, mc_meta_lifted, 4, 800, 512 * MiB, 900 * MiB, 384 * MiB};
        host_tier_apply_rebalance_full_guard(r_mc_meta, inc_mc, /*protect_near_full=*/true);
        check(r_mc_meta.max_chunks == mc_meta_lifted && r_mc_meta.min_viable == 32,
              "host_tier_elastic_meta_chunks + full guard allow starved multi-class rank to grow up to lifted ceiling");

        // 5g. Causal HostTierDecodeMissWindow separates cold-start fills, stale cross-paired churn, and
        //     prefill reshuffling from true capacity misses while preserving 2-step copy-back pairing.
        {
            HostTierDecodeMissWindow w;
            // Cold-start free fills (0) and released fills without prior drops (+12) never pair retroactively
            // with later pure VRAM<->RAM demote churn (+12).
            w.add(/*d_non_free_loads=*/0u, /*d_streams=*/0u, /*d_capacity_drops=*/0u);
            w.add(/*d_non_free_loads=*/12u, /*d_streams=*/0u, /*d_capacity_drops=*/0u);
            w.add(/*d_non_free_loads=*/0u, /*d_streams=*/0u, /*d_capacity_drops=*/12u);
            check(w.capacity_misses() == 0u && w.pending_drops == 12u,
                  "HostTierDecodeMissWindow never retroactively pairs earlier cold released fills with later churn");

            // Mixed trace: 399 genuine capacity misses + 1 unmatched cold released fill + 1 later churn -> 399.
            HostTierDecodeMissWindow mixed;
            mixed.add(399u, 0u, 399u);
            mixed.add(1u, 0u, 0u);
            mixed.add(0u, 0u, 1u);
            check(mixed.capacity_misses() == 399u && mixed.pending_drops == 1u,
                  "HostTierDecodeMissWindow keeps mixed trace causal (399 genuine + 1 cold + 1 churn == 399)");

            // Pure VRAM<->RAM churn followed by clear_pending() (e.g. before prefill) does not credit later cold loads.
            HostTierDecodeMissWindow churn;
            churn.add(0u, 0u, 250u);
            check(churn.capacity_misses() == 0u && churn.pending_drops == 250u,
                  "HostTierDecodeMissWindow ignores pure VRAM<->RAM churn when non_free_loads == 0");
            churn.clear_pending();
            churn.add(250u, 0u, 0u);
            check(churn.capacity_misses() == 0u && churn.pending_drops == 0u,
                  "HostTierDecodeMissWindow::clear_pending discards leftover churn credit before prefill");

            // 2-step copy-back: step 1 demote/drop (+50), step 2 released-slot loads (+30) + streams (+20) -> 50.
            HostTierDecodeMissWindow cb;
            cb.add(0u, 0u, 50u);
            cb.add(30u, 20u, 0u);
            check(cb.capacity_misses() == 50u && cb.pending_drops == 20u,
                  "HostTierDecodeMissWindow pairs 2-step copy-back drops with subsequent non-free loads + streams");
            cb.decay_half();
            check(cb.matched_misses == 25u && cb.pending_drops == 10u && cb.capacity_misses() == 25u,
                  "HostTierDecodeMissWindow::decay_half halves matched_misses and pending_drops cleanly");
            cb.reset();
            check(cb.capacity_misses() == 0u && cb.matched_misses == 0u && cb.pending_drops == 0u,
                  "HostTierDecodeMissWindow::reset zeroes matched_misses and pending_drops");

            // Overflow saturation.
            const uint64_t umax = std::numeric_limits<uint64_t>::max();
            HostTierDecodeMissWindow sat;
            sat.add(umax - 5u, umax - 3u, umax - 2u);
            sat.add(10u, 10u, 10u);
            check(sat.matched_misses == umax && sat.capacity_misses() == umax,
                  "HostTierDecodeMissWindow saturates matched_misses on uint64 overflow");
            HostTierDecodeMissWindow sat_p;
            sat_p.add(0u, 0u, umax - 2u);
            sat_p.add(0u, 0u, 10u);
            check(sat_p.pending_drops == umax && sat_p.capacity_misses() == 0u,
                  "HostTierDecodeMissWindow saturates pending_drops on uint64 overflow");

            // RAII Guard + snapshot/add_delta on a minimal mock tier.
            struct MockTier {
                struct Stats { uint64_t non_free_loads = 0, stream_reads = 0, demote_drops = 0; } st{};
                struct IdxStats { uint64_t live_evictions = 0; } idx{};
                const Stats & stats() const noexcept { return st; }
                IdxStats index_stats() const noexcept { return idx; }
            } mt;
            HostTierDecodeMissWindow gw;
            {
                HostTierDecodeMissWindow::Guard<MockTier> g(&gw, &mt, /*on=*/false);
                mt.st.non_free_loads += 5;
                mt.idx.live_evictions += 5;
            }
            check(gw.capacity_misses() == 0u, "HostTierDecodeMissWindow::Guard is a no-op when disabled");
            {
                HostTierDecodeMissWindow::Guard<MockTier> g(&gw, &mt, /*on=*/true);
                mt.st.demote_drops += 4;
                mt.idx.live_evictions += 3;
                mt.st.non_free_loads += 6;
                mt.st.stream_reads += 2;
            }
            check(gw.capacity_misses() == 8u && gw.pending_drops == 1u,
                  "HostTierDecodeMissWindow::Guard records causal delta on scope exit");

            // Regression for 3-GPU cold-start skew (D1: R0=85 ev, R1=0 ev, R2=8 ev despite 438 cold loads):
            // capacity_misses stays well below min_total_misses=400, preventing bogus cold-start shifts.
            HostTierDecodeMissWindow r0, r1, r2;
            r0.add(85u, 0u, 85u);
            r1.add(0u, 0u, 0u);
            r2.add(8u, 0u, 8u);
            std::vector<HostTierRebalanceRank> cold3 = {
                {58, 87, 8, r0.capacity_misses(), 512 * MiB, 1024 * MiB, 384 * MiB},
                {86, 129, 12, r1.capacity_misses(), 504 * MiB, 1024 * MiB, 384 * MiB},
                {63, 95, 6, r2.capacity_misses(), 508 * MiB, 1024 * MiB, 384 * MiB},
            };
            check(host_tier_plan_rebalance(cold3, 12, 400u, kDs41RebalanceVramPtSpare) == std::vector<int>({0, 0, 0}),
                  "HostTierDecodeMissWindow prevents cold-start empty-block skew from triggering bogus rebalance");
        }
    }
}

}  // namespace ds41_plan_tests
