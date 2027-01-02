#pragma once
// Pure CPU unit tests for shared HostTier explicit-reserve margins, chunk-trim validation,
// 2 MiB THP page-table VRAM overhead, and heterogeneous per-rank Pass-2 startup caps.
#include "ds41_plan.hpp"
#include "host_expert_tier.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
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
}

}  // namespace ds41_plan_tests
