// Memory plan of NemoChonk where the GPU and the CPU share one memory (GB10): the RAM tier, the system's floor and the work
// buffers of long prompts come out of one pool.
#include "nemochonk_plan.hpp"

#include <cstdint>
#include <cstdio>

using namespace tqllm;

static int g_fail = 0;
static void check(bool ok, const char * what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++g_fail; }
}

int main() {
    constexpr size_t kGiB = size_t(1) << 30;
    check(nemochonk_effective_keep_free(1 * kGiB, true, 212 * kGiB) == 16 * kGiB, "keep_free: shared memory leaves 8 GiB for the system and 8 GiB for work");
    check(nemochonk_effective_keep_free(20 * kGiB, true, 212 * kGiB) == 20 * kGiB, "keep_free: a larger asked reserve is kept");
    check(nemochonk_effective_keep_free(1 * kGiB, false, 212 * kGiB) == 1 * kGiB, "keep_free: a card with its own memory is unchanged");
    check(nemochonk_effective_keep_free(0, true, kGiB / 2) == 0, "keep_free: a small model is unchanged");

    {   // GB10: the work buffers of a long prompt come out of one memory, above the system's floor.
        const auto win = [&](uint64_t mem, uint64_t floor) {
            return nemochonk_choose_super_window(127000, 512, 32768, 5632, 3, 1536, 10, mem, mem, 512, 2 * kGiB,
                                                 /*allow_single_chunk=*/false, /*single_chunk_in_vram=*/true, floor);
        };
        const auto need = [](int w) {
            return nemochonk_super_prefill_dev_bytes(w, 1536, 10, 512 * 10, 512, 512) +
                   nemochonk_super_prefill_host_bytes(w, 5632, 3, 10, 512, 2 * kGiB);
        };
        const uint64_t mem = 11 * kGiB, floor = 8 * kGiB;
        const int apart = win(mem, 0), shared = win(mem, floor);
        check(need(apart) + floor > mem, "super_window: counted apart, the buffers go below the system's floor");
        check(shared > 512 && need(shared) + floor <= mem, "super_window: shared memory keeps the system's floor");
        check(win(floor, floor) == 0, "super_window: nothing above the floor, chunked prefill");
        check(win(64 * kGiB, floor) == win(64 * kGiB, 0), "super_window: with room the floor changes nothing");
    }

    // GB10: one memory for GPU and CPU, so the tier takes its bytes from the expert banks' pool.
    check(nemochonk_unified_tier_cap(30 * kGiB, 1 * kGiB) == 15 * kGiB, "unified_tier: auto takes half of the pool");
    check(nemochonk_unified_tier_cap(30 * kGiB, 1 * kGiB, 8 * kGiB) == 8 * kGiB, "unified_tier: an asked size below half is kept");
    check(nemochonk_unified_tier_cap(30 * kGiB, 1 * kGiB, 100 * kGiB) == 15 * kGiB, "unified_tier: an asked size never takes more than half");
    check(nemochonk_unified_tier_cap(10 * kGiB, 7 * kGiB) == 3 * kGiB, "unified_tier: the banks keep their minimum");
    check(nemochonk_unified_tier_cap(5 * kGiB, 7 * kGiB) == 0, "unified_tier: no room for a tier");
    check(nemochonk_unified_tier_cap(0, 0) == 0, "unified_tier: empty pool");

    check(nemochonk_unified_tier_cap(10 * kGiB, 7 * kGiB, 0, kGiB) == 2 * kGiB, "unified_tier: the tier's device buffers stay beside the banks' minimum");
    check(nemochonk_unified_tier_cap(8 * kGiB, 7 * kGiB, 0, 2 * kGiB) == 0, "unified_tier: no room beside its own buffers");
    // The tier's bytes are part of the overhead: a tier that shrinks later gives them back, the page tables stay.
    check(nemochonk_unified_overhead(31 * kGiB, 30 * kGiB, 20 * kGiB) == 21 * kGiB, "unified_overhead: a smaller tier is charged less");
    check(nemochonk_unified_overhead(31 * kGiB, 30 * kGiB, 30 * kGiB) == 31 * kGiB, "unified_overhead: unchanged tier");
    check(nemochonk_unified_overhead(1 * kGiB, 0, 30 * kGiB) == 1 * kGiB, "unified_overhead: a card with its own memory is unchanged");

    {   // Attaching between requests: 14 GiB free is above the tier's own reserve (12) and below the banks' reserve (16).
        const size_t chunk = kGiB / 2, tier_res = 12 * kGiB, keep = kNemoChonkUnifiedReserve;
        check(nemochonk_unified_attach_reserve(tier_res, keep, 0, chunk) == keep - chunk, "attach: the banks' reserve stays free");
        check(nemochonk_unified_attach_reserve(tier_res, keep, 40 * kGiB, chunk) == keep + 40 * kGiB - chunk, "attach: banks not built yet are counted");
        check(nemochonk_unified_attach_reserve(20 * kGiB, keep, 0, chunk) == 20 * kGiB, "attach: a larger reserve is kept");
        check(nemochonk_unified_attach_reserve(0, keep, SIZE_MAX, chunk) == SIZE_MAX - chunk, "attach: no overflow");
        check(nemochonk_unified_attach_reserve(32 * kGiB, keep, 40 * kGiB, chunk, /*explicit_reserve=*/true) ==
                  32 * kGiB + 40 * kGiB - chunk,
              "attach: explicit reserve above keep_free accounts for pending unified allocations");
        check(nemochonk_unified_attach_reserve(8 * kGiB, keep, 40 * kGiB, chunk, /*explicit_reserve=*/true) ==
                  keep + 40 * kGiB - chunk,
              "attach: explicit reserve below keep_free still keeps bank reserve + pending allocations");
        check(nemochonk_unified_attach_reserve(32 * kGiB, keep, SIZE_MAX, chunk, /*explicit_reserve=*/true) ==
                  SIZE_MAX - chunk,
              "attach: explicit reserve saturates cleanly on pending overflow");
    }
    check(nemochonk_shared_room(0, kGiB, 0), "room: a card with its own memory is not limited");
    check(nemochonk_shared_room(9 * kGiB, kGiB, 8 * kGiB), "room: exactly the floor stays");
    check(!nemochonk_shared_room(9 * kGiB, kGiB + 1, 8 * kGiB), "room: one byte below the floor");
    check(!nemochonk_shared_room(7 * kGiB, 0, 8 * kGiB), "room: already below the floor");

    if (!g_fail) std::printf("nemochonk_unified: ok\n");
    return g_fail ? 1 : 0;
}
