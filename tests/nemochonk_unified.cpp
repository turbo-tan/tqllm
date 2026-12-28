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

    if (!g_fail) std::printf("nemochonk_unified: ok\n");
    return g_fail ? 1 : 0;
}
