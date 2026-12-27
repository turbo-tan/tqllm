// --split layer refill queue: a bank lent to a prompt comes back with one held expert and queues the rest
// (MixedExpertCache::queue_refill); drip_refill loads them into empty slots only, byte for byte the pack's blocks, the
// next prepare hits them (no misses), a full bank takes none (a held expert is never evicted), and release_bank drops a
// layer's queue. Before (one expert reloaded, the rest left to decode's misses) the queued experts were misses.
#include "tq3_expert_cache.hpp"
#include "host_expert_tier.hpp"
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
            (void) cache.prepare(0, {0, 1});
            cache.wait_misses();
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
    // the quota stays size_t: an int cast of the drain's per-layer quota was 0 or negative for some sizes
    require(drip_quota(SIZE_MAX / 4, 1989870, 8) > (size_t(1) << 32) && drip_quota(1, 1989870, 8) == 1 && drip_quota(1, 0, 8) == 0,
            "drip_quota");
    cudaFreeHost(pinned);
    std::printf("expert cache refill drip: PASS\n");
}
int main() { try { run(); return 0; } catch (const std::exception & e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; } }
