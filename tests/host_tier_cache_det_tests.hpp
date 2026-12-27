#pragma once
// Deterministic tier-lag and overflow tests extracted from tests/host_tier_cache.cu
// to keep both files comfortably below AGENTS.md Rule 20's line-count limit.
#include "cpu_kquant.hpp"
#include "host_expert_tier.hpp"
#include "packed_experts.hpp"
#include "tq3_expert_cache.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace host_tier_det_tests {

using namespace tqllm;

static inline void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
static inline void require(bool ok, const std::string & why) {
    if (!ok) throw std::runtime_error(why);
}

// Deterministic mode (det_tick once per routed-MoE call): tier copy events count as landed
// only a fixed number of epochs after their record (one per layer by default, i.e. one decode step),
// never when a poll happens to see the DMA done. The same request sequence must then give the same slots
// and the same tier decisions (hits, evictions, fences, copy-backs) whether the host races ahead or sleeps.
struct DetTrace {
    std::vector<int> slots;
    uint64_t hits = 0, misses = 0, evictions = 0, fences = 0, demotes = 0;
    int reads = 0;
};

static inline DetTrace run_det_tier_lag(int host_sleep_us) {
    const int layers = 2, experts = 12, hidden = 2048, ff = 768, slots = 4, tier_blocks = 8, rounds = 60;
    const uint32_t type = 21;  // IQ3_S
    uint64_t qk = 0, qb = 0; require(gguf_block_layout(type, qk, qb), "IQ3_S layout");
    std::mt19937 rng(23);
    std::vector<std::array<std::vector<char>, 3>> raw(size_t(layers) * experts);
    for (auto & r : raw) for (int p = 0; p < 3; ++p) {
        r[size_t(p)].resize(size_t(hidden) * ff / qk * qb);
        for (auto & b : r[size_t(p)]) b = char(rng() & 255);
        for (size_t o = 0; o < r[size_t(p)].size(); o += qb) {
            const auto sc = __float2half_rn(0.01f);
            std::memcpy(r[size_t(p)].data() + o, &sc, 2);
        }
    }
    auto payload = [&](int l, int e) {
        std::array<ExpertPayload, 3> pl;
        for (int p = 0; p < 3; ++p)
            pl[size_t(p)] = {type, {raw[size_t(l * experts + e)][size_t(p)].data(), raw[size_t(l * experts + e)][size_t(p)].size()}};
        return pl;
    };
    std::vector<std::vector<char>> packed(raw.size());
    for (int l = 0; l < layers; ++l) for (int e = 0; e < experts; ++e)
        for (const auto & part : repack_expert(payload(l, e), hidden, ff, false))
            packed[size_t(l * experts + e)].insert(packed[size_t(l * experts + e)].end(), part.begin(), part.end());
    const size_t block = packed[0].size();
    char * mem = nullptr; check(cudaMallocHost(reinterpret_cast<void **>(&mem), size_t(tier_blocks) * block));
    std::atomic<int> reads{0};
    DetTrace out;
    {
        HostExpertTier tier(layers, experts, std::vector<size_t>(size_t(layers), block), mem, size_t(tier_blocks) * block,
                            [&](int l, int e, char * dst) { ++reads; std::memcpy(dst, packed[size_t(l * experts + e)].data(), block); }, 3);
        MixedExpertCache cache(layers, experts, hidden, ff, slots, size_t(256) << 20, payload, nullptr);
        cudaStream_t ms; check(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking));
        cache.set_host_tier(&tier, /*prefetch=*/false);
        cache.set_miss_stream(ms);
        std::mt19937 req(5);
        std::vector<char> got(block);
        for (int r = 0; r < rounds; ++r) for (int l = 0; l < layers; ++l) {
            std::vector<int> ids; for (int k = 0; k < 3; ++k) ids.push_back(int(req() % experts));
            cache.det_tick();
            const auto slot = cache.prepare(l, ids); cache.wait_misses();
            out.slots.insert(out.slots.end(), slot.begin(), slot.end());
            if (host_sleep_us > 0) { check(cudaDeviceSynchronize()); std::this_thread::sleep_for(std::chrono::microseconds(host_sleep_us)); }
            if (r % 8 != 7) continue;
            check(cudaDeviceSynchronize());
            const auto lay = cache.bank_layout(l);
            for (size_t a = 0; a < ids.size(); ++a) {
                size_t off = 0;
                for (int k = 0; k < 6; ++k) if (lay.piece[k]) {
                    check(cudaMemcpy(got.data() + off, lay.dst[k] + size_t(slot[a]) * lay.piece[k], lay.piece[k], cudaMemcpyDeviceToHost));
                    off += lay.piece[k];
                }
                require(off == block && std::memcmp(got.data(), packed[size_t(l * experts + ids[a])].data(), block) == 0,
                        "det round " + std::to_string(r) + " layer " + std::to_string(l) + ": slot bytes differ");
            }
        }
        check(cudaDeviceSynchronize());
        cache.set_miss_stream(nullptr);
        check(cudaStreamDestroy(ms));
        const auto ix = tier.index_stats();
        out.hits = ix.hits; out.misses = ix.misses; out.evictions = ix.evictions; out.fences = ix.fences; out.demotes = tier.stats().demotes;
    }
    out.reads = reads.load();
    check(cudaFreeHost(mem));
    return out;
}

static inline void run_det_tier_lag_pair() {
    const DetTrace fast = run_det_tier_lag(0), slow = run_det_tier_lag(2000);
    std::printf("host_tier_cache: det tier lag: %llu hits, %llu evictions, %llu fences, %llu demoted, %d reads (fast) vs "
                "%llu / %llu / %llu / %llu / %d (host sleeps until copies land)\n",
                (unsigned long long) fast.hits, (unsigned long long) fast.evictions, (unsigned long long) fast.fences,
                (unsigned long long) fast.demotes, fast.reads, (unsigned long long) slow.hits, (unsigned long long) slow.evictions,
                (unsigned long long) slow.fences, (unsigned long long) slow.demotes, slow.reads);
    require(fast.evictions + fast.fences > 0, "det: the small tier reuses blocks (the lag rule is exercised)");
    require(fast.slots == slow.slots, "det: slots depend only on the request sequence, not on DMA timing");
    require(fast.hits == slow.hits && fast.misses == slow.misses && fast.evictions == slow.evictions &&
            fast.fences == slow.fences && fast.demotes == slow.demotes && fast.reads == slow.reads,
            "det: tier decisions depend only on the request sequence, not on DMA timing");
}

static inline void run_det_tier_lag_controls() {
    const int layers = 4, experts = 12, hidden = 2048, ff = 768, slots = 2, tier_blocks = 2;
    const uint32_t type = GGML_IQ3_S;
    uint64_t qk = 0, qb = 0; require(gguf_block_layout(type, qk, qb), "det_lag_controls layout");
    std::mt19937 rng(91);
    const size_t n_exp = size_t(experts);
    std::vector<std::array<std::vector<char>, 3>> raw(n_exp);
    std::vector<std::vector<char>> packed(n_exp);
    for (int e = 0; e < experts; ++e) {
        for (int p = 0; p < 3; ++p) {
            raw[size_t(e)][size_t(p)].resize(size_t(hidden) * ff / qk * qb);
            for (auto & b : raw[size_t(e)][size_t(p)]) b = char(rng() & 255);
            for (size_t o = 0; o < raw[size_t(e)][size_t(p)].size(); o += qb) {
                const auto sc = __float2half_rn(0.01f);
                std::memcpy(raw[size_t(e)][size_t(p)].data() + o, &sc, 2);
            }
        }
        std::array<ExpertPayload, 3> pl;
        for (int p = 0; p < 3; ++p) pl[size_t(p)] = {type, {raw[size_t(e)][size_t(p)].data(), raw[size_t(e)][size_t(p)].size()}};
        for (const auto & part : repack_expert(pl, hidden, ff, false))
            packed[size_t(e)].insert(packed[size_t(e)].end(), part.begin(), part.end());
    }
    const size_t block = packed[0].size();
    auto payload = [&](int, int e) {
        std::array<ExpertPayload, 3> pl;
        for (int p = 0; p < 3; ++p) pl[size_t(p)] = {type, {raw[size_t(e)][size_t(p)].data(), raw[size_t(e)][size_t(p)].size()}};
        return pl;
    };
    auto check_case = [&](uint64_t tier_lag, int ticks, bool expect_fence, const char * label, bool sync_epochs = false) {
        char * mem = nullptr;
        check(cudaMallocHost(reinterpret_cast<void **>(&mem), size_t(tier_blocks) * block));
        {
            HostExpertTier tier(layers, experts, std::vector<size_t>(size_t(layers), block), mem,
                                size_t(tier_blocks) * block,
                                [&](int, int e, char * dst) { std::memcpy(dst, packed[size_t(e)].data(), block); }, 2);
            MixedExpertCache cache(layers, experts, hidden, ff, slots, size_t(256) << 20, payload, nullptr);
            cudaStream_t ms = nullptr;
            check(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking));
            cache.set_host_tier(&tier, /*prefetch=*/false);
            cache.set_miss_stream(ms);
            cache.set_deterministic(true, tier_lag);
            (void) cache.prepare(0, {0, 1});
            cache.wait_misses();
            for (int t = 0; t < ticks; ++t) cache.det_tick();
            if (sync_epochs) cache.sync_host_tier_epochs();
            const uint64_t f0 = tier.index_stats().fences;
            (void) cache.prepare(0, {2});
            cache.wait_misses();
            const uint64_t df = tier.index_stats().fences - f0;
            require(expect_fence ? (df > 0) : (df == 0),
                    std::string("det_lag_controls ") + label + ": unexpected fences=" + std::to_string(df));
            check(cudaDeviceSynchronize());
            cache.set_miss_stream(nullptr);
            check(cudaStreamDestroy(ms));
        }
        check(cudaFreeHost(mem));
    };
    // Overflow guard: rec_epoch + UINT64_MAX must not wrap below det_epoch and prematurely retire tier_evs.
    check_case(std::numeric_limits<uint64_t>::max(), 1, /*expect_fence=*/true, "overflow_uint64_max");
    // Explicit tier_lag=1 retires foreground miss_stream events after 1 det_tick;
    // sync_host_tier_epochs() retires them at 0 ticks without advancing det_epoch.
    check_case(1u, 0, /*expect_fence=*/true, "lag1_after_0_ticks_no_sync");
    check_case(1u, 0, /*expect_fence=*/false, "lag1_after_0_ticks_sync", /*sync_epochs=*/true);
    check_case(1u, 1, /*expect_fence=*/false, "lag1_after_1_tick");
    // Default tier_lag=0 uses std::max(1, layers) == 4: still pinned at ticks 1 and 3, retired at tick 4.
    check_case(0u, 1, /*expect_fence=*/true, "default_after_1_tick");
    check_case(0u, 3, /*expect_fence=*/true, "default_after_3_ticks");
    check_case(0u, 4, /*expect_fence=*/false, "default_after_4_ticks");

    // Discrete GPU: background s.drip promote_async_batch retains full-pass layers lag even with tier_lag=1.
    int dev = 0, coherent = 0;
    check(cudaGetDevice(&dev));
    if (cudaDeviceGetAttribute(&coherent, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) != cudaSuccess) coherent = 0;
    if (!coherent) {
        auto check_drip = [&](int ticks, bool expect_fence, const char * label, bool sync_epochs = false) {
            char * mem = nullptr;
            check(cudaMallocHost(reinterpret_cast<void **>(&mem), size_t(tier_blocks) * block));
            {
                HostExpertTier tier(layers, experts, std::vector<size_t>(size_t(layers), block), mem,
                                    size_t(tier_blocks) * block,
                                    [&](int, int e, char * dst) { std::memcpy(dst, packed[size_t(e)].data(), block); }, 2);
                MixedExpertCache cache(layers, experts, hidden, ff, slots, size_t(256) << 20, payload, nullptr);
                cudaStream_t ms = nullptr;
                check(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking));
                cache.set_host_tier(&tier, /*prefetch=*/false, /*copy_back=*/true);
                cache.set_miss_stream(ms);
                cache.set_deterministic(true, /*tier_lag=*/1u);
                (void) cache.prepare(0, {0, 1});
                cache.wait_misses();
                cache.det_tick();
                // Fetch {2, 3} to evict both prior released residents {0, 1} from the 2-block tier so
                // promote_async_batch performs a real D2H demotion (instead of a zero-copy demote_hit
                // that leaves an untouched pre-drip block safe for prepare(0, {4})).
                {
                    HostExpertTier::CpuLaneFetch f23{};
                    cache.begin_cpu_lane_fetch(0, {2, 3}, f23);
                    cache.finish_cpu_lane_fetch(f23);
                    cache.release_host_tier_pins();
                }
                cache.det_tick();
                {
                    std::vector<const char *> ptrs;
                    std::vector<int> blks;
                    cache.pin_host_tier_ram_hits_ext(0, {2}, ptrs, blks);
                    cache.unpin_host_tier_ext(0, blks);
                }
                require(cache.promote_async_batch({{0, 2, false}}, 0) == 1,
                        std::string("det_lag_controls ") + label + ": promote_async_batch issued 1");
                require(tier.stats().demotes == 1,
                        std::string("det_lag_controls ") + label + ": demoted evicted slot into tier");
                for (int t = 0; t < ticks; ++t) cache.det_tick();
                if (sync_epochs) {
                    cache.sync_host_tier_epochs();
                    require(!cache.can_promote_async(0),
                            std::string("det_lag_controls ") + label + ": can_promote_async blocked before det_tick");
                    cache.det_tick();
                    require(cache.can_promote_async(0),
                            std::string("det_lag_controls ") + label + ": can_promote_async unblocked after det_tick");
                }
                const uint64_t f0 = tier.index_stats().fences;
                (void) cache.prepare(0, {4});
                cache.wait_misses();
                const uint64_t df = tier.index_stats().fences - f0;
                require(expect_fence ? (df > 0) : (df == 0),
                        std::string("det_lag_controls ") + label + ": unexpected fences=" + std::to_string(df));
                require(cache.quiesce_drip_noexcept(), "det_lag_controls: quiesce_drip_noexcept");
                check(cudaDeviceSynchronize());
                cache.set_miss_stream(nullptr);
                check(cudaStreamDestroy(ms));
            }
            check(cudaFreeHost(mem));
        };
        check_drip(1, /*expect_fence=*/true, "drip_lag4_after_1_tick");
        check_drip(3, /*expect_fence=*/true, "drip_lag4_after_3_ticks");
        check_drip(4, /*expect_fence=*/false, "drip_lag4_after_4_ticks");
        // sync_host_tier_epochs() drains the lag=4 drip tier_ev without clearing bank.ready_epoch.
        check_drip(0, /*expect_fence=*/false, "drip_lag4_sync_vs_ready_epoch", /*sync_epochs=*/true);
    }
    std::printf("host_tier_cache: det tier lag controls ok (overflow, lag=1 vs default=4, sync_epochs%s)\n",
                coherent ? ", drip skipped on coherent GPU" : ", drip=4");
}

}  // namespace host_tier_det_tests
