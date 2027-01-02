#include "fitq_rules.hpp"

#include <cstdio>
#include <limits>

using namespace tqllm::fitq;

int main() {
    if (prefill_tile(1) != 8 || prefill_tile(8) != 8 || prefill_tile(9) != 32 ||
        prefill_tile(64) != 32 || prefill_tile(65) != 32 ||
        i8_chunk_size(16, 65536) != kMaxGridY || i8_chunk_size(16, 65535) != 65535 ||
        i8_chunk_size(16, 128) != 128 || i8_chunk_size(4096, 8192) != 4096 ||
        i8_chunk_size(248320, 128) != 67 || i8_chunk_size(500000, 128) != 64 ||
        split_k(512, 2048, 1) != 1 || split_k(2048, 8192, 8) != 2 ||
        split_k(4096, 2048, 8) != 4 || split_k(4096, 2048, 9) != 1 ||
        split_k(2048, 248320, 1) != 1 ||
        !act_in_registers(5120, 128) || act_in_registers(6144, 128) ||
        act_in_registers(1024, 256) || act_in_registers(144, 16)) {
        std::fputs("FITQ dense dispatch rules differ\n", stderr);
        return 1;
    }
    for (int rows : {128, 2048, 8192, 16384}) {
        for (int cols : {1024, 2048, 4096, 8192}) {
            for (bool plain8 : {false, true}) {
                for (bool rot_out_one : {false, true}) {
                    for (bool shared : {false, true}) {
                        size_t prev = 0;
                        for (int n = 1; n <= 64; ++n) {
                            const size_t exact = exact_mma_workspace_bytes(rows, cols, n, plain8, true, rot_out_one, shared);
                            const size_t bound = dense_mma_workspace_bytes(rows, cols, n, plain8, true, rot_out_one, shared);
                            if (bound < exact || bound < prev) {
                                std::fprintf(stderr, "FITQ workspace non-monotonic at r=%d c=%d n=%d p8=%d ro1=%d sh=%d\n",
                                             rows, cols, n, int(plain8), int(rot_out_one), int(shared));
                                return 1;
                            }
                            prev = bound;
                        }
                    }
                }
            }
        }
    }

    // FITQ 2.0 pure dispatch & workspace rules (dense split-K, fused rot_out=1, routed down splits=4, wide128).
    if (v2_split_k(5632, 262144, 1) != 1 || v2_split_k(5632, 16512, 8) != 1 ||
        v2_split_k(5632, 16384, 8) != 2 || v2_split_k(5632, 15360, 4) != 2 ||
        v2_split_k(5632, 8320, 1) != 2 || v2_split_k(2048, 8320, 1) != 1 ||
        v2_split_k(5632, 8192, 4) != 4 || v2_split_k(5632, 2048, 4) != 8 ||
        v2_split_k(2048, 2048, 4) != 2 || v2_split_k(1024, 2048, 4) != 1 ||
        v2_split_k(5632, 2048, 9) != 1 ||
        v2_decode_splits(1536, 7168, 352, 1) != 4 || v2_decode_splits(1536, 7168, 352, 2) != 4 ||
        v2_decode_splits(2048, 4096, 128, 1) != 4 || v2_decode_splits(2176, 4096, 128, 1) != 1 ||
        v2_decode_splits(7168, 1536, 48, 1) != 1 || v2_decode_splits(512, 1536, 32, 1) != 2 ||
        v2_decode_splits(512, 1536, 33, 1) != 1 || v2_decode_splits(512, 512, 1, 1) != 1 ||
        v2_expert_flat_extra_bytes(1536, 7168, 352, 1) != size_t(4) * 352u * 1536u * sizeof(float) ||
        v2_expert_flat_extra_bytes(1536, 7168, 352, 2) != size_t(8) * 352u * 1536u * sizeof(float) ||
        v2_expert_flat_extra_bytes(7168, 1536, 352, 1) != size_t(352) * 7168u * sizeof(float) ||
        !v2_plan_uses_fused(plan_v2_dense_mma(262144, 5632, 4), 7u) ||
        v2_plan_uses_fused(plan_v2_dense_mma(262144, 5632, 4), 7u | (7u << 8)) ||
        v2_plan_uses_fused(plan_v2_dense_mma(15360, 5632, 4), 7u) ||
        !v2_plan_uses_fused(plan_v2_dense_mma(15360, 5632, 9), 7u | (7u << 8)) ||
        plan_v2_dense_mma(256, 4096, 4, /*plain8=*/true).splits != 1 ||
        plan_v2_dense_mma(256, 4096, 8, /*plain8=*/true).splits != 1 ||
        !v2_plan_uses_fused(plan_v2_dense_mma(256, 4096, 4, /*plain8=*/true), 0u) ||
        !v2_plan_uses_fused(plan_v2_dense_mma(256, 4096, 4, /*plain8=*/true), 7u) ||
        v2_plan_uses_fused(plan_v2_dense_mma(256, 4096, 4, /*plain8=*/true), 7u << 8) ||
        plan_v2_dense_mma(202048, 5632, 64, /*plain8=*/true).tile != 8 ||  // a head that is no multiple of 128 rows
        plan_v2_dense_mma(202048, 5632, 64, /*plain8=*/true).cap != 8 ||
        plan_v2_dense_mma(202112, 5632, 64, /*plain8=*/true).tile != 32 ||
        plan_v2_dense_mma(202112, 5632, 64, /*plain8=*/true).cap != 64 ||
        v2_exact_workspace_bytes(256, 4096, 8, true, 0u, /*plain8=*/true) != 0u ||
        v2_exact_workspace_bytes(256, 4096, 8, true, 7u << 8, /*plain8=*/true) == 0u ||
        v2_exact_workspace_bytes(262144, 5632, 8, true, 7u) != 0u ||
        v2_exact_workspace_bytes(262144, 5632, 8, true, 7u | (7u << 8)) == 0u ||
        v2_use_dense_wide128(63, true) || !v2_use_dense_wide128(64, true) || v2_use_dense_wide128(512, false)) {
        std::fputs("FITQ 2.0 dispatch rules differ\n", stderr);
        return 1;
    }

    // Per-slot wide128/narrow32 split and 3-mode grouped planner rules (including int64 overflow edges).
    {
        auto eq_sp = [](V2GroupedTileSplit a, int64_t w, int64_t n, int64_t wa) {
            return a.wide == w && a.narrow == n && a.wide_active == wa;
        };
        const int64_t i64_max = std::numeric_limits<int64_t>::max();
        if (!eq_sp(v2_split_slot_tiles(-7, false), 0, 0, 0) || !eq_sp(v2_split_slot_tiles(-7, true), 0, 0, 0) ||
            !eq_sp(v2_split_slot_tiles(0, false), 0, 0, 0) || !eq_sp(v2_split_slot_tiles(1, false), 0, 1, 0) ||
            !eq_sp(v2_split_slot_tiles(32, false), 0, 1, 0) || !eq_sp(v2_split_slot_tiles(33, false), 0, 2, 0) ||
            !eq_sp(v2_split_slot_tiles(128, false), 0, 4, 0) || !eq_sp(v2_split_slot_tiles(257, false), 0, 9, 0) ||
            v2_split_slot_tiles(i64_max, false).narrow != (i64_max - 1) / 32 + 1 ||
            !eq_sp(v2_split_slot_tiles(0, true), 0, 0, 0) || !eq_sp(v2_split_slot_tiles(1, true), 0, 1, 0) ||
            !eq_sp(v2_split_slot_tiles(32, true), 0, 1, 0) || !eq_sp(v2_split_slot_tiles(33, true), 0, 2, 0) ||
            !eq_sp(v2_split_slot_tiles(64, true), 0, 2, 0) || !eq_sp(v2_split_slot_tiles(65, true), 1, 0, 65) ||
            !eq_sp(v2_split_slot_tiles(127, true), 1, 0, 127) || !eq_sp(v2_split_slot_tiles(128, true), 1, 0, 128) ||
            !eq_sp(v2_split_slot_tiles(129, true), 1, 1, 128) || !eq_sp(v2_split_slot_tiles(160, true), 1, 1, 128) ||
            !eq_sp(v2_split_slot_tiles(161, true), 1, 2, 128) || !eq_sp(v2_split_slot_tiles(192, true), 1, 2, 128) ||
            !eq_sp(v2_split_slot_tiles(193, true), 2, 0, 193) || !eq_sp(v2_split_slot_tiles(256, true), 2, 0, 256) ||
            !eq_sp(v2_split_slot_tiles(257, true), 2, 1, 256) || !eq_sp(v2_split_slot_tiles(288, true), 2, 1, 256) ||
            !eq_sp(v2_split_slot_tiles(289, true), 2, 2, 256) || !eq_sp(v2_split_slot_tiles(320, true), 2, 2, 256) ||
            !eq_sp(v2_split_slot_tiles(321, true), 3, 0, 321) ||
            v2_split_slot_tiles(i64_max, true).wide != i64_max / 128 + 1) {
            std::fputs("FITQ 2.0 v2_split_slot_tiles boundaries differ\n", stderr);
            return 1;
        }
        for (int64_t c = 0; c <= 512; ++c) {
            const auto sp_w = v2_split_slot_tiles(c, true);
            const auto sp_n = v2_split_slot_tiles(c, false);
            const int64_t rem = c & 127;
            const int64_t exp_n = (rem == 0 || rem > 64) ? 0 : (rem + 31) / 32;
            const int64_t exp_w = (c / 128) + (rem > 64 ? 1 : 0);
            if (sp_w.wide != exp_w || sp_w.narrow != exp_n ||
                sp_w.wide + sp_w.narrow > sp_n.narrow ||
                sp_n.wide != 0 || sp_n.narrow != (c + 31) / 32) {
                std::fprintf(stderr, "FITQ 2.0 tile split invariant failed at c=%lld\n", static_cast<long long>(c));
                return 1;
            }
        }
        auto mk = [](int64_t a, int64_t t32, int64_t t128, int64_t hw, int64_t hwa, int64_t hn) {
            return V2GroupedTileStats{a, t32, t128, hw, hwa, hn};
        };
        auto stats_uniform = [](int slots, int c) {
            V2GroupedTileStats st{};
            for (int s = 0; s < slots; ++s) st.add_slot(c, true);
            return st;
        };
        // 3-mode grouped planner: Narrow32, Wide128 (tails > 64 and well-filled full shapes), and Hybrid (up).
        if (v2_plan_grouped_mode(mk(1000, 40, 10, 8, 900, 8), 56, false) != V2GroupedMode::Narrow32 ||
            v2_plan_grouped_mode(mk(0, 0, 0, 0, 0, 0), 56, true) != V2GroupedMode::Narrow32 ||
            v2_plan_grouped_mode(mk(1000, 40, -1, 8, 900, 8), 56, true) != V2GroupedMode::Narrow32 ||
            v2_plan_grouped_mode(mk(1000, 40, 10, 8, 900, 8), 0, true) != V2GroupedMode::Narrow32 ||
            v2_plan_grouped_mode(mk(120, 10, 10, 0, 0, 10), 56, true) != V2GroupedMode::Narrow32 ||
            // Uniform tails: <= 64 -> Narrow32, > 64 -> Wide128 (both up rb=56 and down rb=12).
            v2_plan_grouped_mode(stats_uniform(40, 33), 56, true) != V2GroupedMode::Narrow32 ||
            v2_plan_grouped_mode(stats_uniform(40, 33), 12, true) != V2GroupedMode::Narrow32 ||
            v2_plan_grouped_mode(stats_uniform(40, 48), 56, true) != V2GroupedMode::Narrow32 ||
            v2_plan_grouped_mode(stats_uniform(40, 64), 56, true) != V2GroupedMode::Narrow32 ||
            v2_plan_grouped_mode(stats_uniform(40, 64), 12, true) != V2GroupedMode::Narrow32 ||
            v2_plan_grouped_mode(stats_uniform(40, 65), 56, true) != V2GroupedMode::Wide128 ||
            v2_plan_grouped_mode(stats_uniform(40, 65), 12, true) != V2GroupedMode::Wide128 ||
            v2_plan_grouped_mode(stats_uniform(40, 80), 56, true) != V2GroupedMode::Wide128 ||
            v2_plan_grouped_mode(stats_uniform(40, 96), 12, true) != V2GroupedMode::Wide128 ||
            // Exact Wide128 boundary (t32 >= 3 * t128 AND active >= 65 * t128).
            v2_plan_grouped_mode(mk(780, 35, 12, 6, 390, 6), 12, true) != V2GroupedMode::Narrow32 ||
            v2_plan_grouped_mode(mk(779, 36, 12, 6, 390, 6), 12, true) != V2GroupedMode::Narrow32 ||
            v2_plan_grouped_mode(mk(780, 36, 12, 6, 390, 6), 12, true) != V2GroupedMode::Wide128 ||
            // Hybrid exact CTA floor (511 vs 512), both min_half = wide and min_half = narrow.
            v2_plan_grouped_mode(mk(800, 28, 20, 10, 650, 10), 56, true) != V2GroupedMode::Hybrid ||
            v2_plan_grouped_mode(mk(1600, 72, 24, 16, 1200, 8), 64, true) != V2GroupedMode::Hybrid ||
            v2_plan_grouped_mode(mk(1600, 72, 24, 16, 1200, 8), 63, true) != V2GroupedMode::Wide128 ||
            v2_plan_grouped_mode(mk(1300, 57, 19, 9, 900, 10), 56, true) != V2GroupedMode::Wide128 ||
            // Wide subset too light (649 < 10 * 65): does not split into Hybrid.
            v2_plan_grouped_mode(mk(749, 25, 20, 10, 649, 10), 56, true) != V2GroupedMode::Narrow32 ||
            // Extreme int64 values must not trigger signed overflow UB.
            v2_plan_grouped_mode(mk(i64_max, i64_max, i64_max / 65, i64_max / 65, i64_max, i64_max / 65), 56, true) != V2GroupedMode::Hybrid ||
            v2_plan_grouped_mode(mk(100, i64_max, i64_max, 0, 0, 1), 12, true) != V2GroupedMode::Narrow32) {
            std::fputs("FITQ 2.0 v2_plan_grouped_mode rules differ\n", stderr);
            return 1;
        }
        // Mixed counts: up (rb=56) keeps Hybrid, down (rb=12) picks Narrow32; full 24x170 down stays Wide128.
        V2GroupedTileStats st_mix1{}, st_mix2{}, st_170{};
        for (int s = 0; s < 16; ++s) st_mix1.add_slot(129 + s * 2, true);
        for (int s = 16; s < 40; ++s) st_mix1.add_slot(4 + (s - 16), true);
        for (int s = 0; s < 20; ++s) st_mix2.add_slot(160, true);
        for (int s = 20; s < 40; ++s) st_mix2.add_slot(16, true);
        for (int s = 0; s < 24; ++s) st_170.add_slot(s < 16 ? 171 : 170, true);
        if (v2_plan_grouped_mode(st_mix1, 56, true) != V2GroupedMode::Hybrid ||
            v2_plan_grouped_mode(st_mix1, 12, true) != V2GroupedMode::Narrow32 ||
            v2_plan_grouped_mode(st_mix2, 56, true) != V2GroupedMode::Hybrid ||
            v2_plan_grouped_mode(st_mix2, 12, true) != V2GroupedMode::Narrow32 ||
            v2_plan_grouped_mode(st_170, 56, true) != V2GroupedMode::Hybrid ||
            v2_plan_grouped_mode(st_170, 12, true) != V2GroupedMode::Wide128) {
            std::fputs("FITQ 2.0 mixed up/down grouped planner rules differ\n", stderr);
            return 1;
        }
    }
    for (int rows : {128, 2048, 8320, 16512}) {
        for (int cols : {512, 2048, 4096, 5632}) {
            for (bool plain8 : {false, true}) {
                for (uint32_t layout : {0u, 7u, 7u << 8, 7u | (7u << 8)}) {
                    if (!plain8 && (layout & 0xffu) == 0u) continue;
                    for (bool shared : {false, true}) {
                        size_t prev = 0;
                        for (int n : {1, 2, 4, 7, 8, 9, 32, 64, 512, 1024}) {
                            const size_t exact = v2_exact_workspace_bytes(rows, cols, n, shared, layout, plain8);
                            const size_t bound = v2_dense_workspace_bytes(rows, cols, n, shared, layout, plain8);
                            if (bound < exact || bound < prev) {
                                std::fprintf(stderr, "FITQ 2.0 workspace non-monotonic at r=%d c=%d n=%d p8=%d lay=%u sh=%d\n",
                                             rows, cols, n, int(plain8), layout, int(shared));
                                return 1;
                            }
                            prev = bound;
                        }
                    }
                }
            }
        }
    }
    for (int rows : {128, 512, 1536, 2048, 2176, 7168}) {
        for (int cols : {512, 1024, 1536, 4096, 7168}) {
            for (int projections : {1, 2}) {
                size_t prev = 0;
                for (int a = 1; a <= 64; ++a) {
                    const size_t exact =
                        size_t(projections) * size_t(v2_decode_splits(rows, cols, a, projections)) *
                        size_t(a) * size_t(rows) * sizeof(float);
                    const size_t bound = v2_expert_flat_extra_bytes(rows, cols, a, projections);
                    if (bound < exact || bound < prev) {
                        std::fprintf(stderr, "FITQ 2.0 expert flat extra non-monotonic at r=%d c=%d p=%d a=%d\n",
                                     rows, cols, projections, a);
                        return 1;
                    }
                    prev = bound;
                }
            }
        }
    }
    const int64_t big_a = int64_t(std::numeric_limits<int>::max()) + 1;
    if (v2_expert_flat_extra_bytes(1536, 7168, big_a, 1) != 0u ||
        v2_expert_flat_extra_bytes(1536, 7168, int64_t(std::numeric_limits<int>::max()) * std::numeric_limits<int>::max(), 2) != 0u) {
        std::fputs("FITQ 2.0 v2_expert_flat_extra_bytes did not reject oversized assignment count\n", stderr);
        return 1;
    }
    // FITQ 2.0 grouped_slices_project_a8 workspace rules: monotonicity over 1..64, clamp past 8, invalid bounds -> 0.
    if (v2_grouped_slices_workspace_bytes(128, 128, 1, 1) != 0u ||
        v2_grouped_slices_workspace_bytes(128, 128, kV2MaxGroupedSlices + 1, 1) != 0u ||
        v2_grouped_slices_workspace_bytes(120, 128, 2, 1) != 0u ||
        v2_grouped_slices_workspace_bytes(128, 120, 2, 1) != 0u ||
        v2_grouped_slices_workspace_bytes(128, 128, 2, 0) != 0u ||
        v2_grouped_slices_workspace_bytes(128, 128, 2, 1, 32u << 8) != 0u) {
        std::fputs("FITQ 2.0 v2_grouped_slices_workspace_bytes failed invalid-argument checks\n", stderr);
        return 1;
    }
    for (int groups : {2, 8, kV2MaxGroupedSlices}) {
        for (int rows : {128, 1024}) {
            for (int cols : {512, 2048, 4096}) {
                for (bool plain8 : {false, true}) {
                    for (uint32_t layout : {7u, 7u | (7u << 8)}) {
                        size_t prev = 0;
                        for (int n : {1, 2, 4, 6, 8, 9, 64, std::numeric_limits<int>::max()}) {
                            const size_t ws = v2_grouped_slices_workspace_bytes(rows, cols, groups, n, layout, plain8);
                            if (ws == 0u || ws < prev) {
                                std::fprintf(stderr, "FITQ 2.0 grouped workspace non-monotonic g=%d r=%d c=%d n=%d\n",
                                             groups, rows, cols, n);
                                return 1;
                            }
                            if (n > 8 && ws != v2_grouped_slices_workspace_bytes(rows, cols, groups, 8, layout, plain8)) {
                                std::fputs("FITQ 2.0 grouped workspace did not clamp past n=8\n", stderr);
                                return 1;
                            }
                            prev = ws;
                        }
                    }
                }
            }
        }
    }
    return 0;
}
