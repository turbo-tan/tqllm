// --split layer refill queue: a bank lent to a prompt comes back with one held expert and queues the rest
// (MixedExpertCache::queue_refill); drip_refill loads them into empty slots only, byte for byte the pack's blocks, the
// next prepare hits them (no misses), a full bank takes none (a held expert is never evicted), and release_bank drops a
// layer's queue. Before (one expert reloaded, the rest left to decode's misses) the queued experts were misses.
#include "tq3_expert_cache.hpp"
#include "device_caps.hpp"
#include "host_expert_tier.hpp"
#include "x3_record.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>

using namespace tqllm;
static void check(cudaError_t rc) { if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc)); }
static void require(bool ok, const char * why) { if (!ok) throw std::runtime_error(why); }

static void run() {
    const int layers = 2, experts = 8, hidden = 2560, ff = 640, slots = 4;
    const uint32_t types[3] = {18, 18, 20};
    std::vector<std::array<std::vector<char>, 3>> raw(size_t(layers) * experts);
    std::mt19937 rng(11);
    for (auto & e : raw) for (int p = 0; p < 3; ++p) {
        uint64_t block, bytes; require(gguf_block_layout(types[p], block, bytes), "missing test layout");
        e[p].resize(uint64_t(hidden) * ff / block * bytes);
        for (auto & byte : e[p]) byte = char(rng() & 255);
        for (size_t b = 0; b < e[p].size(); b += bytes) { const auto scale = __float2half_rn(.001f); std::memcpy(e[p].data() + b, &scale, 2); }
    }
    auto source = [&](int l, int id) {
        std::array<ExpertPayload, 3> payload;
        for (int p = 0; p < 3; ++p) { const auto & d = raw[size_t(l) * experts + id][p]; payload[p] = {types[p], {d.data(), d.size()}}; }
        return payload;
    };
    std::vector<std::vector<char>> packed(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        std::vector<void *> memory;
        Upload upload = [&](const void * data, size_t size) {
            const auto * begin = static_cast<const char *>(data); packed[i].insert(packed[i].end(), begin, begin + size);
            void * ptr = nullptr; check(cudaMalloc(&ptr, size)); memory.push_back(ptr);
            check(cudaMemcpy(ptr, data, size, cudaMemcpyHostToDevice)); return static_cast<const void *>(ptr);
        };
        for (int p = 0; p < 3; ++p) weight_format(types[p])->load(raw[i][p], p == 2 ? hidden : ff, p == 2 ? ff : hidden, upload, nullptr);
        check(cudaDeviceSynchronize()); for (void * ptr : memory) check(cudaFree(ptr));
    }
    size_t total = 0; for (const auto & b : packed) total += b.size();
    char * pinned = nullptr; check(cudaMallocHost(reinterpret_cast<void **>(&pinned), total));
    std::vector<const char *> blocks(packed.size());
    for (size_t i = 0, at = 0; i < packed.size(); at += packed[i].size(), ++i) { blocks[i] = pinned + at; std::memcpy(pinned + at, packed[i].data(), packed[i].size()); }
    {
        MixedExpertCache cache(layers, experts, hidden, ff, slots, size_t(64) << 20, source, nullptr);
        cache.set_prepacked([&](int l, int id) { return blocks[size_t(l) * experts + id]; }, true);
        cache.prepare(0, {0});  // the refill: the bank rebuilt with one held expert
        cache.queue_refill(0, {5, 1, 2, 3});
        require(cache.refill_queued(), "queue empty after queue_refill");
        int issued = 0;
        for (int i = 0; i < 4; ++i) { check(cudaDeviceSynchronize()); issued += cache.drip_refill(size_t(1) << 30); }
        require(issued == 3, "the three empty slots should take three queued experts");
        require(!cache.refill_queued(), "a bank without empty slots should drop its queue");
        require(cache.resident(0, 0) && cache.resident(0, 5) && cache.resident(0, 1) && cache.resident(0, 2) && !cache.resident(0, 3),
                "drip: the held expert stays, the first three queued are resident, the fourth is not");
        const auto misses = cache.stats().misses;
        const std::vector<int> ids{0, 5, 1, 2};
        const auto slot = cache.prepare(0, ids);
        check(cudaDeviceSynchronize());
        require(cache.stats().misses == misses, "the dripped experts should be hits");
        const auto lay = cache.bank_layout(0);
        for (size_t i = 0; i < ids.size(); ++i) {
            size_t off = 0;
            for (int k = 0; k < 6; ++k) {
                if (!lay.piece[k]) continue;
                std::vector<char> got(lay.piece[k]);
                check(cudaMemcpy(got.data(), lay.dst[k] + size_t(slot[i]) * lay.piece[k], got.size(), cudaMemcpyDeviceToHost));
                require(std::memcmp(got.data(), blocks[size_t(ids[i])] + off, got.size()) == 0, "a slot's bytes differ from the pack's block");
                off += lay.piece[k];
            }
        }
        cache.queue_refill(0, {3});
        require(cache.drip_refill(size_t(1) << 30) == 0 && !cache.resident(0, 3) && cache.resident(0, 2), "a full bank must not take a queued expert");
        cache.prepare(1, {4}); cache.queue_refill(1, {6, 7}); cache.release_bank(1);
        require(!cache.refill_queued(), "release_bank should drop the layer's queue");
        cache.queue_refill(1, {6});
        require(cache.drip_refill(size_t(1) << 30) == 0 && !cache.refill_queued(), "a layer without a bank drops its queue");
        // budget: one expert's bytes per call fills one slot per call
        cache.prepare(1, {4}); cache.queue_refill(1, {6, 7, 5});
        check(cudaDeviceSynchronize()); require(cache.drip_refill(1) == 1, "a 1-byte budget issues one expert");
        check(cudaDeviceSynchronize()); require(cache.drip_refill(1) == 1 && cache.resident(1, 6) && cache.resident(1, 7), "the next call issues the next");
        check(cudaDeviceSynchronize()); check(cudaGetLastError());
    }
    {   // the drain before the first token (fn_engine_prefill split_drain_refill): one call issues every queued expert
        MixedExpertCache cache(layers, experts, hidden, ff, slots, size_t(64) << 20, source, nullptr);
        cache.set_prepacked([&](int l, int id) { return blocks[size_t(l) * experts + id]; }, true);
        cache.prepare(0, {0}); cache.prepare(1, {4});
        cache.queue_refill(0, {5, 1, 2}); cache.queue_refill(1, {6, 7, 3});
        check(cudaDeviceSynchronize());
        require(cache.drip_refill(SIZE_MAX / 4) == 6 && !cache.refill_queued(), "the drain must issue every queued expert");
        check(cudaDeviceSynchronize());
        for (int id : {5, 1, 2}) require(cache.resident(0, id), "drained expert missing (layer 0)");
        for (int id : {6, 7, 3}) require(cache.resident(1, id), "drained expert missing (layer 1)");
    }
    {   // async stream-ordering: miss_stream==nullptr (internal own_miss) + drip_refill + prepare on a non-default
        // compute stream AND on cudaStreamPerThread, with NO host cudaDeviceSynchronize() between drip, prepare, and read.
        cudaStream_t compute = nullptr;
        check(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
        MixedExpertCache cache(layers, experts, hidden, ff, slots, size_t(64) << 20, source, compute);
        cache.set_prepacked([&](int l, int id) { return blocks[size_t(l) * experts + id]; }, true);
        std::vector<char> got;
        for (int iter = 0; iter < 16; ++iter) {
            const int l = iter & 1;
            const int base = (iter * 2) % experts;
            const int e0 = base, e1 = (base + 1) % experts, e2 = (base + 2) % experts, e3 = (base + 3) % experts;
            cache.release_bank(l);
            cache.prepare(l, {e0});  // async miss on internal own_miss
            cache.queue_refill(l, {e1, e2, e3});
            cache.drip_refill(SIZE_MAX / 4);  // must wait s.drip on s.miss_done without host sync
            const std::vector<int> ids{e0, e1, e2, e3};
            const auto slot = cache.prepare(l, ids);  // must wait compute and cudaStreamPerThread on drip_done/miss_done
            const auto lay = cache.bank_layout(l);
            const cudaStream_t reader = (iter & 2) ? cudaStreamPerThread : compute;
            for (size_t i = 0; i < ids.size(); ++i) {
                size_t off = 0;
                for (int k = 0; k < 6; ++k) {
                    if (!lay.piece[k]) continue;
                    got.resize(lay.piece[k]);
                    check(cudaMemcpyAsync(got.data(), lay.dst[k] + size_t(slot[i]) * lay.piece[k], got.size(), cudaMemcpyDeviceToHost, reader));
                    check(cudaStreamSynchronize(reader));
                    require(std::memcmp(got.data(), blocks[size_t(l) * experts + ids[i]] + off, got.size()) == 0,
                            "async drip/miss/prepare stream ordering mismatch");
                    off += lay.piece[k];
                }
            }
        }
        check(cudaDeviceSynchronize());
        check(cudaStreamDestroy(compute));
    }
    {   // GGUF loader source (DS41): no pinned pack, the queued experts go through the miss path into empty slots only,
        // in the queue's order, as guesses: an expert the answer routes to outlives them
        MixedExpertCache cache(layers, experts, hidden, ff, slots, size_t(64) << 20, source, nullptr);
        cache.prepare(0, {0});
        cache.queue_refill(0, {5, 1});
        require(cache.drip_refill(size_t(1) << 30) == 0 && !cache.refill_queued() && !cache.resident(0, 5),
                "without set_loader_drip a loader source drops its queue (as before)");
        cache.set_loader_drip(true);
        // expert 3 was used before (a frequency sort would queue it first); the bank comes back holding expert 0 only,
        // routed once before the guesses arrive, and the queue's order must win
        cache.prepare(0, {3}); cache.prepare(0, {3});
        cache.release_bank(0); cache.prepare(0, {0});
        cache.queue_refill(0, {5, 1, 2, 3});
        const auto before = cache.stats();
        require(cache.drip_refill(size_t(1) << 30) == 3 && !cache.refill_queued(), "loader drip fills the three empty slots");
        require(cache.stats().misses == before.misses, "a loader drip is not a decode miss");
        check(cudaDeviceSynchronize());
        require(cache.resident(0, 0) && cache.resident(0, 5) && cache.resident(0, 1) && cache.resident(0, 2) && !cache.resident(0, 3),
                "loader drip: the held expert stays, the first three queued are resident");
        const auto misses = cache.stats().misses;
        cache.prepare(0, {5});
        require(cache.stats().misses == misses, "a dripped expert is a hit");
        cache.prepare(0, {6});
        cache.prepare(0, {7});
        check(cudaDeviceSynchronize());
        require(cache.resident(0, 0), "a routed expert outlives the dripped guesses");
        cache.queue_refill(0, {3});
        require(cache.drip_refill(size_t(1) << 30) == 0 && !cache.resident(0, 3), "a full bank takes no loader drip");
        cache.prepare(1, {4}); cache.queue_refill(1, {6, 7, 5});
        require(cache.drip_refill(1) == 1 && cache.resident(1, 6) && !cache.resident(1, 7), "a 1-byte budget loads one expert");
        check(cudaDeviceSynchronize()); check(cudaGetLastError());
    }
    {   // a bank the loader drip completes is no full bank until its next prepare waits for the copies (a reader of a
        // full bank, like DS41's resident prefill, never reads slots still being written)
        MixedExpertCache cache(layers, experts, hidden, ff, experts, size_t(64) << 20, source, nullptr);
        cache.set_loader_drip(true);
        cache.prepare(0, {0});
        cache.queue_refill(0, {1, 2, 3, 4, 5, 6, 7});
        require(cache.drip_refill(size_t(1) << 30) == 7, "the loader drip completes the bank");
        std::vector<int> slot_of;
        require(!cache.full_bank(0, slot_of), "a bank with loader-drip copies in flight is not exposed as full");
        cache.prepare(0, {0});
        require(cache.full_bank(0, slot_of), "after its next prepare the bank is full");
        check(cudaDeviceSynchronize());
    }
    {   // HostExpertTier: require_empty_in_tier opt-in + ram_only loader drip (single-layer budget & multi-layer drain)
        const size_t block = packed[0].size();
        const int tier_blocks = 8;
        char * tier_mem = nullptr;
        check(cudaMallocHost(reinterpret_cast<void **>(&tier_mem), size_t(tier_blocks) * block));
        cudaStream_t compute = nullptr, ms = nullptr;
        check(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking));
        try {
            HostExpertTier tier(layers, experts, std::vector<size_t>(size_t(layers), block),
                                tier_mem, size_t(tier_blocks) * block,
                                [&](int l, int e, char * dst) {
                                    std::memcpy(dst, packed[size_t(l) * experts + size_t(e)].data(), block);
                                }, 2);
            MixedExpertCache cache(layers, experts, hidden, ff, slots, size_t(64) << 20, source, compute);
            cache.set_host_tier(&tier, /*prefetch=*/false, /*copy_back=*/false, /*scan_bypass=*/false);
            cache.set_adaptive_heat(true);
            cache.set_loader_drip(true);
            cache.set_miss_stream(ms);

            // Seed layer 0 with 2/4 VRAM slots filled ({0, 1}) and only expert 3 in RAM.
            require(!cache.has_empty_slots(0), "host_tier drip: unbuilt bank reports has_empty_slots=false");
            (void) cache.prepare(0, {0, 1});
            cache.wait_misses();
            require(cache.has_empty_slots(0), "host_tier drip: partially filled bank reports has_empty_slots=true");
            {
                HostExpertTier::CpuLaneFetch f_seed{};
                cache.begin_cpu_lane_fetch(0, {3}, f_seed);
                cache.finish_cpu_lane_fetch(f_seed);
                cache.release_host_tier_pins();
            }
            require(tier.peek(0, 2) < 0 && tier.peek(0, 3) >= 0 && tier.peek(0, 4) < 0,
                    "host_tier drip: only expert 3 is RAM-resident before require_empty_in_tier check");
            // Default require_empty_in_tier=false preserves backward-compatible empty-slot fill.
            const auto p_default = cache.plan_cpu_lane_promotions(0, {2, 3, 4}, 1, false, true, 1, /*require_in_tier=*/true);
            require(p_default.size() == 2 && p_default[0] == 2 && p_default[1] == 3,
                    "host_tier drip: default require_empty_in_tier=false fills empty slots with non-RAM misses");
            // require_empty_in_tier=true promotes only RAM-resident experts and skips non-RAM misses.
            const auto p_ram_only = cache.plan_cpu_lane_promotions(
                0, {2, 3, 4}, 1, false, true, 1, /*require_in_tier=*/true, nullptr, nullptr, /*require_empty_in_tier=*/true);
            require(p_ram_only.size() == 1 && p_ram_only[0] == 3,
                    "host_tier drip: require_empty_in_tier=true promotes only RAM-resident expert");
            const auto p_none_ram = cache.plan_cpu_lane_promotions(
                0, {2, 4}, 1, false, true, 1, /*require_in_tier=*/true, nullptr, nullptr, /*require_empty_in_tier=*/true);
            require(p_none_ram.empty(),
                    "host_tier drip: require_empty_in_tier=true with zero RAM hits returns empty");

            // Paced empty-slot promotion: seed experts 2 and 4 into RAM alongside 3, then cap sync empty fills
            // to 1 (prioritizing highest-count miss 4) and verify surplus RAM misses route to async_promote.
            {
                HostExpertTier::CpuLaneFetch f_seed_pace{};
                cache.begin_cpu_lane_fetch(0, {2, 4}, f_seed_pace);
                cache.finish_cpu_lane_fetch(f_seed_pace);
                cache.release_host_tier_pins();
            }
            {
                std::vector<int> async_p;
                float gain = 0.0f;
                bool empty_only = false;
                const auto p_paced = cache.plan_cpu_lane_promotions(
                    0, {2, 4, 3, 4}, 2, false, /*gpu_hit_count=*/2, 1, /*require_in_tier=*/true, &async_p, &gain,
                    /*require_empty_in_tier=*/true, /*max_empty_sync=*/1, &empty_only);
                require(p_paced.size() == 1 && p_paced[0] == 4,
                        "host_tier drip: max_empty_sync=1 promotes highest-reuse miss first");
                require(async_p.size() == 1 && async_p[0] == 2 && empty_only,
                        "host_tier drip: surplus empty-slot RAM miss routes to async_promote with empty_only=true");

                std::vector<int> async_zero;
                float gain_zero = 0.0f;
                bool empty_only_zero = false;
                const auto p_zero = cache.plan_cpu_lane_promotions(
                    0, {2, 4, 3, 4}, 2, false, /*gpu_hit_count=*/2, 1, /*require_in_tier=*/true, &async_zero, &gain_zero,
                    /*require_empty_in_tier=*/true, /*max_empty_sync=*/0, &empty_only_zero);
                require(p_zero.empty() && async_zero.size() == 2 && async_zero[0] == 4 && async_zero[1] == 2 &&
                            empty_only_zero,
                        "host_tier drip: max_empty_sync=0 defers empty-slot fills to async_promote without eviction");
                const auto ev_before_ap = cache.stats().evictions;
                const auto d2h_before_ap = cache.stats().demote_copies;
                const int issued = cache.promote_async_batch({{0, async_zero[0], false, empty_only_zero}}, 0);
                check(cudaDeviceSynchronize());
                require(issued == 1 && cache.resident(0, 4) && cache.stats().evictions == ev_before_ap &&
                            cache.stats().demote_copies == d2h_before_ap,
                        "host_tier drip: async empty-slot promotion fills slot with zero evictions and zero D2H");
                // Inclusive tier (copy_back=false, decode_exclusive=false): async-promoted expert 4 must NOT be
                // marked scan_transient (fill final slot with 2, warm 4, then miss 5 must evict cold 0/1, not 4).
                (void) cache.prepare(0, {0, 1, 2, 4});
                cache.wait_misses();
                require(!cache.has_empty_slots(0), "host_tier drip: full bank reports has_empty_slots=false");
                for (int r = 0; r < 6; ++r) { (void) cache.prepare(0, {1, 2, 4}); cache.wait_misses(); }
                (void) cache.prepare(0, {5});
                cache.wait_misses();
                require(cache.resident(0, 4) && !cache.resident(0, 0),
                        "host_tier drip: inclusive async-promoted slot is not scan_transient and outlives cold resident");
            }
            // Restore layer 0 bank to {0, 1} and keep only expert 3 in RAM for the drip_refill checks below.
            cache.release_bank(0);
            (void) cache.prepare(0, {0, 1});
            cache.wait_misses();
            tier.discard(0, 2);
            tier.discard(0, 4);
            tier.discard(0, 5);

            // All non-RAM queue drops cleanly with zero HostTier loads.
            const uint64_t loads0 = tier.stats().loads;
            cache.queue_refill(0, {2, 4});
            require(cache.drip_refill(size_t(1) << 30, /*ram_only=*/true) == 0 && !cache.refill_queued() &&
                        tier.stats().loads == loads0,
                    "host_tier drip: ram_only on all-non-RAM queue returns 0 and clears queue");

            // Seed expert 6 into RAM, then test tight 1-byte budget skipping non-RAM prefix {2, 4}.
            {
                HostExpertTier::CpuLaneFetch f_seed2{};
                cache.begin_cpu_lane_fetch(0, {6}, f_seed2);
                cache.finish_cpu_lane_fetch(f_seed2);
                cache.release_host_tier_pins();
            }
            const uint64_t loads1 = tier.stats().loads;
            cache.queue_refill(0, {2, 4, 3, 6});
            const int d1 = cache.drip_refill(1, /*ram_only=*/true);
            require(d1 == 1 && cache.refill_queued() && cache.resident(0, 3) && !cache.resident(0, 6) &&
                        !cache.resident(0, 2) && !cache.resident(0, 4) && tier.stats().loads == loads1,
                    "host_tier drip: ram_only skips non-RAM prefix under 1-expert budget with zero loads");
            const int d2 = cache.drip_refill(size_t(1) << 30, /*ram_only=*/true);
            require(d2 == 1 && !cache.refill_queued() && cache.resident(0, 6) && tier.stats().loads == loads1,
                    "host_tier drip: second ram_only call fills final empty slot with remaining RAM expert");
            // Full bank drops ram_only queue with zero loads and zero evictions.
            const auto ev_full = cache.stats().evictions;
            cache.queue_refill(0, {2, 4});
            require(cache.drip_refill(size_t(1) << 30, /*ram_only=*/true) == 0 && !cache.refill_queued() &&
                        cache.stats().evictions == ev_full && tier.stats().loads == loads1,
                    "host_tier drip: ram_only on full bank drops queue cleanly");

            // Multi-layer SIZE_MAX/4 ram_only drain across layers 0 and 1 with split streams and no host sync before read.
            check(cudaDeviceSynchronize());
            cache.release_bank(0);
            cache.release_bank(1);
            (void) cache.prepare(0, {0});
            (void) cache.prepare(1, {4});
            cache.wait_misses();
            {
                HostExpertTier::CpuLaneFetch f_l1{};
                cache.begin_cpu_lane_fetch(1, {5, 7}, f_l1);
                cache.finish_cpu_lane_fetch(f_l1);
                cache.release_host_tier_pins();
            }
            require(tier.peek(0, 3) >= 0 && tier.peek(0, 6) >= 0 && tier.peek(1, 5) >= 0 && tier.peek(1, 7) >= 0,
                    "host_tier drip: multi-layer RAM experts seeded");
            const uint64_t loads2 = tier.stats().loads;
            cache.queue_refill(0, {2, 3, 6});
            cache.queue_refill(1, {1, 5, 7});
            const int dm = cache.drip_refill(SIZE_MAX / 4, /*ram_only=*/true);
            require(dm == 4 && !cache.refill_queued() && tier.stats().loads == loads2,
                    "host_tier drip: multi-layer SIZE_MAX/4 ram_only drains all RAM experts across both layers");
            const uint64_t misses_before = cache.stats().misses;
            std::vector<char> got;
            for (const auto & [l, ids] : std::vector<std::pair<int, std::vector<int>>>{{0, {0, 3, 6}}, {1, {4, 5, 7}}}) {
                const auto sl = cache.prepare(l, ids);
                const auto lay = cache.bank_layout(l);
                for (size_t i = 0; i < ids.size(); ++i) {
                    size_t off = 0;
                    for (int k = 0; k < 6; ++k) {
                        if (!lay.piece[k]) continue;
                        got.resize(lay.piece[k]);
                        check(cudaMemcpyAsync(got.data(), lay.dst[k] + size_t(sl[i]) * lay.piece[k], got.size(),
                                              cudaMemcpyDeviceToHost, compute));
                        check(cudaStreamSynchronize(compute));
                        require(std::memcmp(got.data(), blocks[size_t(l) * experts + size_t(ids[i])] + off, got.size()) == 0,
                                "host_tier drip: multi-layer ram_only drained slot bytes differ");
                        off += lay.piece[k];
                    }
                }
            }
            require(cache.stats().misses == misses_before, "host_tier drip: multi-layer drained experts are hits");
            check(cudaDeviceSynchronize());

            // Demotion-capable (copy_back=true) empty_only guarantees: fills empty slot with 0 evictions & 0 D2H,
            // skips cleanly when full (0 evictions, 0 D2H), and skips full layer 0 in Phase 1 without starving layer 1.
            {
                cache.release_bank(0);
                cache.release_bank(1);
                cache.set_host_tier(&tier, /*prefetch=*/false, /*copy_back=*/true, /*scan_bypass=*/false);
                (void) cache.prepare(0, {0, 1, 2});
                (void) cache.prepare(1, {0, 1, 2});
                cache.wait_misses();
                {
                    HostExpertTier::CpuLaneFetch f_cb{};
                    cache.begin_cpu_lane_fetch(0, {4, 5}, f_cb);
                    cache.finish_cpu_lane_fetch(f_cb);
                    cache.release_host_tier_pins();
                    HostExpertTier::CpuLaneFetch f_cb1{};
                    cache.begin_cpu_lane_fetch(1, {4}, f_cb1);
                    cache.finish_cpu_lane_fetch(f_cb1);
                    cache.release_host_tier_pins();
                }
                const auto ev0 = cache.stats().evictions, d2h0 = cache.stats().demote_copies;
                require(cache.promote_async_batch({{0, 4, false, /*empty_only=*/true}}, 0) == 1,
                        "copy_back empty_only: fills last empty slot on layer 0");
                check(cudaDeviceSynchronize());
                require(cache.resident(0, 4) && !cache.has_empty_slots(0) &&
                            cache.stats().evictions == ev0 && cache.stats().demote_copies == d2h0,
                        "copy_back empty_only: zero evictions and zero D2H when filling empty slot");
                require(cache.promote_async_batch({{0, 5, false, /*empty_only=*/true}}, 0) == 0 &&
                            !cache.resident(0, 5) && cache.stats().evictions == ev0 &&
                            cache.stats().demote_copies == d2h0,
                        "copy_back empty_only: full bank skips cleanly with zero evictions and zero D2H");
                require(cache.promote_async_batch({{0, 5, false, /*empty_only=*/true},
                                                   {1, 4, false, /*empty_only=*/true}}, /*max_bytes=*/1) == 1,
                        "copy_back empty_only: full layer 0 skipped in Phase 1 so layer 1 receives the 1-slot budget");
                check(cudaDeviceSynchronize());
                require(!cache.resident(0, 5) && cache.resident(1, 4) &&
                            cache.stats().evictions == ev0 && cache.stats().demote_copies == d2h0,
                        "copy_back empty_only: layer 1 filled with zero evictions and zero D2H");

                // Overcommitted 2-layer batch: 1 empty slot on layer 0 + 1 empty slot on layer 1,
                // candidates [(0,4), (0,5), (1,4)] with max_bytes=2*block must reserve layer 0's single empty slot
                // in Phase 1 so (0,5) is skipped and (1,4) still gets the 2nd budget slot (zero evictions, zero D2H).
                cache.release_bank(0);
                cache.release_bank(1);
                (void) cache.prepare(0, {0, 1, 2});
                (void) cache.prepare(1, {0, 1, 2});
                cache.wait_misses();
                {
                    HostExpertTier::CpuLaneFetch f_oc0{}, f_oc1{};
                    cache.begin_cpu_lane_fetch(0, {4, 5}, f_oc0);
                    cache.finish_cpu_lane_fetch(f_oc0);
                    cache.release_host_tier_pins();
                    cache.begin_cpu_lane_fetch(1, {4}, f_oc1);
                    cache.finish_cpu_lane_fetch(f_oc1);
                    cache.release_host_tier_pins();
                }
                const auto ev_oc = cache.stats().evictions, d2h_oc = cache.stats().demote_copies;
                const int oc_issued = cache.promote_async_batch(
                    {{0, 4, false, /*empty_only=*/true},
                     {0, 5, false, /*empty_only=*/true},
                     {1, 4, false, /*empty_only=*/true}},
                    2u * block);
                check(cudaDeviceSynchronize());
                require(oc_issued == 2 && cache.resident(0, 4) && !cache.resident(0, 5) && cache.resident(1, 4) &&
                            cache.stats().evictions == ev_oc && cache.stats().demote_copies == d2h_oc,
                        "copy_back empty_only: Phase-1 slot reservation prevents duplicate layer-0 candidates from starving layer 1");
            }
            // HostExpertTier omitting layer 1 (layer_bytes[1] == 0): max_empty_sync >= 0 must not throw std::out_of_range.
            {
                HostExpertTier partial_tier(layers, experts, {block, 0}, tier_mem, size_t(tier_blocks) * block,
                                            [&](int l, int e, char * dst) {
                                                std::memcpy(dst, packed[size_t(l) * experts + size_t(e)].data(), block);
                                            }, 2);
                MixedExpertCache pc(layers, experts, hidden, ff, slots, size_t(64) << 20, source, compute);
                pc.set_adaptive_heat(true);
                pc.set_miss_stream(ms);
                (void) pc.prepare(1, {0});  // build layer 1 bank before attaching a HostTier that omits layer 1
                pc.wait_misses();
                pc.set_host_tier(&partial_tier, /*prefetch=*/false, /*copy_back=*/false, /*scan_bypass=*/false);
                std::vector<int> ap;
                bool eo = false;
                const auto p = pc.plan_cpu_lane_promotions(1, {2, 3, 4}, 1, false, 1, 1,
                                                           /*require_in_tier=*/true, &ap, nullptr,
                                                           /*require_empty_in_tier=*/false, /*max_empty_sync=*/1, &eo);
                require(p.size() == 1 && p[0] == 2 && ap.empty() && !eo,
                        "partial tier: max_empty_sync on layer omitted from HostTier does not throw");
                pc.set_miss_stream(nullptr);
                pc.set_host_tier(nullptr);
            }
            // Paced vs eager single-token accounting parity:
            // 1) Genuinely binding max_empty_sync (2 < 3 empty slots) matches eager prepare() heat/frequency/elapsed.
            // 2) next_use epoch decay at dt=13 (exact 0.9^13+1=1.2542 >= 1.2, elapsed=0 vs buggy (0.9^12+1)*0.9=1.1542 < 1.2, elapsed=1)
            //    matches eager prepare() and promotes on the exact threshold step.
            // 3) Deferred verify accept/reject (commit_verify_heat) credits only accepted misses.
            // 4) Repeated CPU miss IDs credit exact multiplicity.
            {
                MixedExpertCache hc_p(1, experts, hidden, ff, slots, size_t(64) << 20, source, compute);
                MixedExpertCache hc_e(1, experts, hidden, ff, slots, size_t(64) << 20, source, compute);
                for (MixedExpertCache * c : {&hc_p, &hc_e}) {
                    c->set_host_tier(&tier, /*prefetch=*/false, /*copy_back=*/false, /*scan_bypass=*/false);
                    c->set_adaptive_heat(true);
                    c->set_miss_stream(ms);
                    (void) c->prepare(0, {0});  // 1 resident, 3 empty slots
                    c->wait_misses();
                }
                // Step 1: GPU hit {0} + 3 misses {2,3,4} with {4,4} repeated; binding max_empty_sync=2 (< 3 empty slots)
                // picks highest-reuse {4, 2} synchronously while 3 stays on CPU. Compare directly against eager prepare().
                const auto prom = hc_p.plan_cpu_lane_promotions(0, {2, 3, 4, 4}, /*n_tokens=*/1, false,
                                                                /*gpu_hit_count=*/1, 1, false, nullptr, nullptr,
                                                                false, /*max_empty_sync=*/2);
                require(prom.size() == 2 && prom[0] == 4 && prom[1] == 2,
                        "heat parity: binding max_empty_sync=2 (<3 empty slots) picks highest-reuse misses {4,2}");
                (void) hc_p.prepare(0, {0, 4, 4, 2});
                (void) hc_e.prepare(0, {0, 2, 3, 4, 4});
                hc_p.wait_misses(); hc_e.wait_misses();
                const auto st_p1 = hc_p.route_state(0);
                const auto st_e1 = hc_e.route_state(0);
                require(st_p1.history.size() == size_t(experts) && st_e1.history.size() == size_t(experts),
                        "heat parity: route_state history covers all experts");
                for (int id : {0, 2, 3, 4}) {
                    require(st_p1.history[size_t(id)].frequency == st_e1.history[size_t(id)].frequency &&
                                st_p1.history[size_t(id)].elapsed == st_e1.history[size_t(id)].elapsed &&
                                std::fabs(st_p1.history[size_t(id)].heat - st_e1.history[size_t(id)].heat) < 1e-5f,
                            "heat parity: binding max_empty_sync matches eager prepare() heat/frequency/elapsed");
                }

                // Step 2: Exact next_use epoch decay boundary (dt=13: exact 0.9^13+1=1.2542 >= 1.2, elapsed=0 vs
                // buggy (0.9^12+1)*0.9=1.1542 < 1.2, elapsed=1). Warm expert 5 long-term so sc > coldest resident,
                // let short-term heat decay fully, touch 5 at U, wait 12 idle steps, then touch 5 at U+13 on both caches.
                (void) hc_p.prepare(0, {0, 1, 2, 3});
                (void) hc_e.prepare(0, {0, 1, 2, 3});
                hc_p.wait_misses(); hc_e.wait_misses();
                for (int r = 0; r < 6; ++r) {
                    (void) hc_p.plan_cpu_lane_promotions(0, {5}, 1, false, 3, /*max_promote=*/0, false);
                    (void) hc_p.prepare(0, {0, 1, 2});
                    (void) hc_e.prepare(0, {0, 1, 2, 5});
                    hc_p.wait_misses(); hc_e.wait_misses();
                }
                for (int r = 0; r < 60; ++r) {
                    (void) hc_p.prepare(0, {0, 1, 2});
                    (void) hc_e.prepare(0, {0, 1, 2});
                    hc_p.wait_misses(); hc_e.wait_misses();
                }
                // Touch 5 once at epoch U (heat[5] = 1.0, heat_at[5] = U).
                (void) hc_p.plan_cpu_lane_promotions(0, {5}, 1, false, 3, /*max_promote=*/0, false);
                (void) hc_p.prepare(0, {0, 1, 2});
                (void) hc_e.prepare(0, {0, 1, 2, 5});
                hc_p.wait_misses(); hc_e.wait_misses();
                // 12 idle steps -> layer_uses = U + 12.
                for (int r = 0; r < 12; ++r) {
                    (void) hc_p.prepare(0, {0, 1, 2});
                    (void) hc_e.prepare(0, {0, 1, 2});
                    hc_p.wait_misses(); hc_e.wait_misses();
                }
                // Epoch U + 13: touch 5 once; exact next_use (dt=13) gives heat=1.2542, elapsed=0 on both caches.
                (void) hc_p.plan_cpu_lane_promotions(0, {5}, 1, false, 3, /*max_promote=*/0, false);
                (void) hc_p.prepare(0, {0, 1, 2});
                (void) hc_e.prepare(0, {0, 1, 2, 5});
                hc_p.wait_misses(); hc_e.wait_misses();
                const auto h5_p = hc_p.route_state(0).history[5];
                const auto h5_e = hc_e.route_state(0).history[5];
                require(h5_p.frequency == h5_e.frequency && h5_p.elapsed == 0 && h5_e.elapsed == 0 &&
                            std::fabs(h5_p.heat - h5_e.heat) < 1e-5f && h5_p.heat > 1.24f && h5_p.heat < 1.27f,
                        "heat parity: next_use epoch decay matches eager prepare() at dt=13 (1.2542, elapsed=0)");
                // Step U + 14: recent_heat is 1.2542 >= 1.2 -> promotes immediately (old buggy 1.1542 < 1.2 missed it).
                const auto p_yes = hc_p.plan_cpu_lane_promotions(0, {5}, 1, false, 3, /*max_promote=*/1, false);
                require(p_yes.size() == 1 && p_yes[0] == 5,
                        "heat parity: next_use epoch parity promotes at exact dt=13 threshold");

                // Step 3: Deferred verify accept vs reject on CPU lane.
                const uint64_t f6_0 = hc_p.route_state(0).history[6].frequency;
                (void) hc_p.plan_cpu_lane_promotions(0, {6}, 2, /*defer_heat=*/true, 3, 1, false);
                hc_p.commit_verify_heat(0, nullptr, 0, 0);
                require(hc_p.route_state(0).history[6].frequency == f6_0,
                        "heat parity: rejected deferred verify does not credit frequency");
                (void) hc_p.plan_cpu_lane_promotions(0, {6}, 2, /*defer_heat=*/true, 3, 1, false);
                hc_p.commit_verify_heat(0, {0, 6}, 1);
                require(hc_p.route_state(0).history[6].frequency == f6_0 + 1,
                        "heat parity: accepted deferred verify credits exact committed frequency");

                // Step 4: Repeated miss count on CPU lane increments frequency by exact multiplicity (2).
                const uint64_t f7_0 = hc_p.route_state(0).history[7].frequency;
                (void) hc_p.plan_cpu_lane_promotions(0, {7, 7}, 2, false, 3, /*max_promote=*/0, false);
                require(hc_p.route_state(0).history[7].frequency == f7_0 + 2,
                        "heat parity: repeated CPU miss IDs credit exact multiplicity");

                hc_p.set_miss_stream(nullptr); hc_p.set_host_tier(nullptr);
                hc_e.set_miss_stream(nullptr); hc_e.set_host_tier(nullptr);
            }
            cache.set_miss_stream(nullptr);
            cache.set_host_tier(nullptr);
        } catch (...) {
            cudaDeviceSynchronize();
            cudaStreamDestroy(ms);
            cudaStreamDestroy(compute);
            cudaFreeHost(tier_mem);
            throw;
        }
        check(cudaStreamDestroy(ms));
        check(cudaStreamDestroy(compute));
        check(cudaFreeHost(tier_mem));
    }
    // 2D SizedSlots sync+async empty_only regression: when sync prepare takes the smaller empty slot needed
    // by a deferred async empty-slot fill, empty_only=true skips instead of evicting an existing resident.
    if (tqllm::has_mma_m16n8()) {
        constexpr int s_exp = 6, s_cap = 3, s_h = 512, s_f = 1024;
        const std::array<std::pair<uint8_t, uint8_t>, s_exp> widths = {{{4, 4}, {4, 2}, {4, 2}, {2, 3}, {2, 3}, {2, 2}}};
        const size_t up_w = x3_padded_slot_bytes(s_f, s_h, 32), dn_w = x3_padded_slot_bytes(s_h, s_f, 32);
        const size_t s_blk = up_w + dn_w;
        auto up_lay = std::make_shared<std::vector<uint8_t>>();
        auto dn_lay = std::make_shared<std::vector<uint8_t>>();
        std::vector<SizedSlots::Size> s_sizes;
        std::vector<std::array<std::vector<char>, 2>> s_raw(s_exp);
        for (int e = 0; e < s_exp; ++e) {
            const uint8_t ku = widths[size_t(e)].first, kd = widths[size_t(e)].second;
            up_lay->push_back(ku);
            dn_lay->push_back(kd);
            const size_t ub = x3_padded_slot_bytes(s_f, s_h, 8 * ku);
            const size_t db = x3_padded_slot_bytes(s_h, s_f, 8 * kd);
            s_sizes.push_back({0u, uint32_t(ub), uint32_t(db)});
            s_raw[size_t(e)][0].assign(up_w, 0);
            s_raw[size_t(e)][1].assign(dn_w, 0);
            const X3Record ru = x3_record_make(uint32_t(s_f), uint32_t(s_h), uint32_t(8 * ku), X3_CODEC_MUL1);
            const X3Record rd = x3_record_make(uint32_t(s_h), uint32_t(s_f), uint32_t(8 * kd), X3_CODEC_MUL1);
            std::memcpy(s_raw[size_t(e)][0].data(), &ru, sizeof ru);
            std::memcpy(s_raw[size_t(e)][1].data(), &rd, sizeof rd);
        }
        auto s_src = [&](int, int e) -> std::array<ExpertPayload, 3> {
            return {{{0, {nullptr, 0}},
                     {GGML_X3, {s_raw[size_t(e)][0].data(), s_raw[size_t(e)][0].size()}},
                     {GGML_X3, {s_raw[size_t(e)][1].data(), s_raw[size_t(e)][1].size()}}}};
        };
        char * smem = nullptr;
        check(cudaMallocHost(reinterpret_cast<void **>(&smem), size_t(s_exp) * s_blk));
        cudaStream_t sst = nullptr, sms = nullptr;
        check(cudaStreamCreateWithFlags(&sst, cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&sms, cudaStreamNonBlocking));
        try {
            HostExpertTier stier(1, s_exp, {s_blk}, smem, size_t(s_exp) * s_blk,
                                 [&](int, int e, char * dst) {
                                     std::memcpy(dst, s_raw[size_t(e)][0].data(), up_w);
                                     std::memcpy(dst + up_w, s_raw[size_t(e)][1].data(), dn_w);
                                 }, 2);
            MixedExpertCache sc(1, s_exp, s_h, s_f, s_cap, size_t(64) << 20, s_src, sst);
            sc.set_expert_layouts(0, 1, up_lay);
            sc.set_expert_layouts(0, 2, dn_lay);
            sc.set_sized_slots(0, std::make_shared<const SizedSlots>(s_sizes, /*at_once=*/1));
            sc.set_host_tier(&stier, /*prefetch=*/false, /*copy_back=*/true, /*scan_bypass=*/false);
            sc.set_adaptive_heat(true);
            sc.set_miss_stream(sms);
            (void) sc.prepare(0, {0});  // e0=(4,4) takes slot 0; empty slots are slot 1=(4,2) and slot 2=(2,3).
            sc.wait_misses();
            {
                HostExpertTier::CpuLaneFetch fs{};
                sc.begin_cpu_lane_fetch(0, {4, 5}, fs);
                sc.finish_cpu_lane_fetch(fs);
                sc.release_host_tier_pins();
            }
            std::vector<int> async_sz;
            bool eo_sz = false;
            const auto prom_sz = sc.plan_cpu_lane_promotions(0, {5, 4}, 1, false, 1, 1, true, &async_sz, nullptr,
                                                             /*require_empty_in_tier=*/true, /*max_empty_sync=*/1, &eo_sz);
            require(prom_sz.size() == 1 && prom_sz[0] == 5 && async_sz.size() == 1 && async_sz[0] == 4 && eo_sz,
                    "2D sized empty_only: plan splits e5=(2,2) sync and e4=(2,3) async empty_only");
            // Sync prepare places e5=(2,2) into smallest_empty slot 2=(2,3); only slot 1=(4,2) remains empty.
            (void) sc.prepare(0, {0, 5});
            sc.wait_misses();
            const auto ev_sz = sc.stats().evictions, d2h_sz = sc.stats().demote_copies;
            const int issued_sz = sc.promote_async_batch({{0, async_sz[0], false, eo_sz}}, 0);
            check(cudaDeviceSynchronize());
            require(issued_sz == 0 && sc.resident(0, 0) && sc.resident(0, 5) && !sc.resident(0, 4) &&
                        sc.stats().evictions == ev_sz && sc.stats().demote_copies == d2h_sz,
                    "2D sized empty_only: skips e4=(2,3) when only slot (4,2) is empty (zero evictions, zero D2H)");
            sc.set_miss_stream(nullptr);
            sc.set_host_tier(nullptr);
        } catch (...) {
            cudaDeviceSynchronize();
            cudaStreamDestroy(sms);
            cudaStreamDestroy(sst);
            cudaFreeHost(smem);
            throw;
        }
        check(cudaStreamDestroy(sms));
        check(cudaStreamDestroy(sst));
        check(cudaFreeHost(smem));
    }
    // the quota stays size_t: an int cast of the drain's per-layer quota was 0 or negative for some sizes
    require(drip_quota(SIZE_MAX / 4, 1989870, 8) > (size_t(1) << 32) && drip_quota(1, 1989870, 8) == 1 && drip_quota(1, 0, 8) == 0,
            "drip_quota");
    cudaFreeHost(pinned);
    std::printf("expert cache refill drip: PASS\n");
}
int main() { try { run(); return 0; } catch (const std::exception & e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; } }
