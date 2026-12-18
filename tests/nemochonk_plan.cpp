// Pure CPU unit tests for NemoChonk planner helpers and calibrated CPU/GPU HostTier co-execution (#265).
#include "host_tier_cpu_exec.hpp"
#include "nemochonk_plan.hpp"

#include <cstdio>
#include <limits>
#include <vector>

namespace {

int fails = 0;

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++fails;
    }
}

}  // namespace

int main() {
    using namespace tqllm;
    constexpr size_t kMiB = size_t(1) << 20;
    constexpr size_t kGiB = size_t(1) << 30;

    // 1. Derived prefill CPU assignment cap (#265.4): scales with chunk * K and floors at small-batch wave.
    check(nemochonk_cpu_pf_max_asg(1024, 10, 16) == 2048u, "cpu_pf_max_asg: 1024*10 -> 2048");
    check(nemochonk_cpu_pf_max_asg(64, 10, 16) == 160u, "cpu_pf_max_asg: short chunk floors at small-batch wave");
    check(nemochonk_cpu_pf_max_asg(1024, 16, 16) == 3276u, "cpu_pf_max_asg: scales up with top-K");
    check(nemochonk_cpu_pf_max_asg(0, 10, 16) == 0u && nemochonk_cpu_pf_max_asg(1024, 0, 16) == 0u,
          "cpu_pf_max_asg: zero chunk or top-K returns 0");

    // 2. Derived transient scratch slots (#265.4): bounded to <= 10% of spare VRAM and steps down cleanly by 2.
    check(nemochonk_transient_scratch_slots(10 * kGiB, 2400000u, 8 * kMiB, 512, 10) == 16,
          "transient_scratch_slots: ample VRAM gives 8+8 ping-pong slots");
    check(nemochonk_transient_scratch_slots(1 * kGiB, 12 * kMiB, 8 * kMiB, 512, 10) == 6,
          "transient_scratch_slots: 1 GiB spare (102.4 MiB cap) with 12 MiB slots steps down to 3+3");
    check(nemochonk_transient_scratch_slots(1 * kGiB, 12000000u, 8 * kMiB, 512, 10) == 8,
          "transient_scratch_slots: 1 GiB spare with 12 MB decimal slots fits 4+4");
    check(nemochonk_transient_scratch_slots(200 * kMiB, 12 * kMiB, 8 * kMiB, 512, 10) == 0,
          "transient_scratch_slots: very tight VRAM disables scratch cleanly instead of starving banks");
    check(nemochonk_transient_scratch_slots(10 * kGiB, 2400000u, 8 * kMiB, 6, 2) == 4,
          "transient_scratch_slots: small K=2 caps at 2+2");
    check(nemochonk_transient_scratch_slots(10 * kGiB, 2400000u, 8 * kMiB, 3, 2) == 2,
          "transient_scratch_slots: odd n_expert=3 rounds down to even 2 slots");
    check(nemochonk_transient_scratch_slots(10 * kGiB, 0u, 8 * kMiB, 512, 10) == 0,
          "transient_scratch_slots: zero slot bytes disables scratch");

    // 3. Calibrated idle drip step budget (#265.4): scales with PCIe bandwidth, always >= max_slot_bytes.
    check(nemochonk_idle_drip_batch_bytes(0u, 13.4, true) == 0u, "idle_drip: zero slot returns 0");
    const size_t drip_slow = nemochonk_idle_drip_batch_bytes(2400000u, 4.0, true);
    const size_t drip_mid = nemochonk_idle_drip_batch_bytes(2400000u, 13.4, true);
    const size_t drip_fast = nemochonk_idle_drip_batch_bytes(2400000u, 55.0, true);
    const size_t drip_disk = nemochonk_idle_drip_batch_bytes(2400000u, 13.4, false);
    check(drip_slow >= 16 * kMiB && drip_slow < drip_mid && drip_mid < drip_fast && drip_fast <= 256 * kMiB,
          "idle_drip: monotonic in PCIe speed within [16 MiB, 256 MiB]");
    check(drip_disk <= drip_mid, "idle_drip: no-host-tier fallback is conservative");
    check(nemochonk_idle_drip_batch_bytes(300 * kMiB, 13.4, true) == 300 * kMiB,
          "idle_drip: oversized expert slot still admits at least one expert");

    // 4. Calibrated shared decode CPU/GPU partition (#265.2) on NemoChonk 2.4 MB experts.
    {
        constexpr size_t kNcSlot = 2400000u;
        const HostTierCpuTiming fast_nc{0.05, 0.012, 8};
        const HostTierCpuTiming slow_nc{0.30, 0.060, 8};
        const auto p1 = host_tier_partition_cpu_gpu_misses({1}, kNcSlot, 8, 13.4, 0.0, 0.05, 64, &fast_nc, 45.0);
        check(p1.gpu_idx.empty() && p1.cpu_idx.size() == 1,
              "decode partition: single 2.4 MB miss stays on fast CPU");
        const auto p_many = host_tier_partition_cpu_gpu_misses(
            {1, 1, 1, 1, 1, 1}, kNcSlot, 8, 13.4, 0.0, 0.05, 64, &slow_nc, 80.0);
        check(!p_many.gpu_idx.empty() && !p_many.cpu_idx.empty(),
              "decode partition: 6 misses split across GPU transient scratch and slow CPU");
        const auto p_heavy = host_tier_partition_cpu_gpu_misses(
            {8, 1, 1, 1}, kNcSlot, 8, 13.4, 0.0, 0.05, 64, &slow_nc, 80.0);
        check(!p_heavy.gpu_idx.empty() && p_heavy.gpu_idx[0] == 0,
              "decode partition: heaviest multi-token expert goes to GPU scratch first");
        const auto p_ddr = host_tier_partition_cpu_gpu_misses(
            {1, 1, 1, 1}, kNcSlot, 8, 13.4, 0.0, 0.05, 64, &fast_nc, 36.0);
        check(p_ddr.gpu_idx.empty() && p_ddr.cpu_idx.size() == 4,
              "decode partition: DDR-saturated fast CPU skips redundant PCIe offload");
    }

    // 5. Calibrated shared prefill CPU offload with unbounded per-expert count (max_tok_per_expert = 0) (#265.2).
    {
        const int E = 200;
        std::vector<std::vector<int>> buckets(E);
        std::vector<uint8_t> res(E, 0), tier(E, 0);
        for (int e = 0; e < 40; ++e) {
            res[size_t(e)] = 1;
            buckets[size_t(e)].assign(20, e);
        }
        for (int e = 40; e < 200; ++e) {
            tier[size_t(e)] = 1;
            const int cnt = 2 + ((e - 40) % 45);  // spans 2..46 (> old hard-coded 32)
            buckets[size_t(e)].assign(size_t(cnt), e);
        }
        const HostTierCpuTiming fast_nc{0.05, 0.012, 8};
        const HostTierCpuTiming slow_nc{0.40, 0.080, 8};
        const auto pick_fast = host_tier_select_prefill_cpu_experts(
            buckets, res, tier, 2400000u, 8, 13.4, 4.0, /*max_tok_per_expert=*/0, /*max_total_asgs=*/2048, &fast_nc);
        const auto pick_slow = host_tier_select_prefill_cpu_experts(
            buckets, res, tier, 2400000u, 8, 13.4, 4.0, /*max_tok_per_expert=*/0, /*max_total_asgs=*/2048, &slow_nc);
        const auto pick_gen5 = host_tier_select_prefill_cpu_experts(
            buckets, res, tier, 2400000u, 8, 55.0, 4.0, /*max_tok_per_expert=*/0, /*max_total_asgs=*/2048, &fast_nc);
        check(!pick_fast.empty() && pick_fast.size() > pick_slow.size(),
              "prefill cpu select: fast calibrated CPU peels strictly more experts than slow CPU");
        check(!pick_gen5.empty(),
              "prefill cpu select: scaled min_gain still peels beneficial experts on PCIe Gen5");
        size_t total_asgs = 0;
        for (int e : pick_fast) {
            check(!res[size_t(e)] && tier[size_t(e)], "prefill cpu select: picks ONLY non-resident RAM hits");
            total_asgs += buckets[size_t(e)].size();
        }
        check(total_asgs <= 2048u, "prefill cpu select: respects derived max_total_asgs");

        // Unbounded mode admits experts > 32 tokens when makespan improves.
        std::vector<std::vector<int>> heavy(E);
        for (int e = 0; e < 40; ++e) heavy[size_t(e)].assign(20, e);
        for (int e = 40; e < 200; ++e) heavy[size_t(e)].assign(40, e);
        const auto pick_heavy = host_tier_select_prefill_cpu_experts(
            heavy, res, tier, 2400000u, 8, 13.4, 4.0, /*max_tok_per_expert=*/0, /*max_total_asgs=*/2048, &fast_nc);
        check(!pick_heavy.empty(), "prefill cpu select: max_tok_per_expert=0 admits >32-token experts when beneficial");
        const auto pick_max_asg = host_tier_select_prefill_cpu_experts(
            heavy, res, tier, 2400000u, 8, 13.4, 4.0, /*max_tok_per_expert=*/0,
            std::numeric_limits<int>::max(), &fast_nc);
        check(pick_max_asg.size() >= pick_heavy.size(),
              "prefill cpu select: INT_MAX max_total_asgs handles addition without signed overflow");
    }

    if (fails) {
        std::fprintf(stderr, "nemochonk_plan: %d FAILED\n", fails);
        return 1;
    }
    std::printf("nemochonk_plan: ok\n");
    return 0;
}
