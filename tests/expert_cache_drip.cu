// --split layer refill queue: a bank lent to a prompt comes back with one held expert and queues the rest
// (MixedExpertCache::queue_refill); drip_refill loads them into empty slots only, byte for byte the pack's blocks, the
// next prepare hits them (no misses), a full bank takes none (a held expert is never evicted), and release_bank drops a
// layer's queue. Before (one expert reloaded, the rest left to decode's misses) the queued experts were misses.
#include "tq3_expert_cache.hpp"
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
    // the quota stays size_t: an int cast of the drain's per-layer quota was 0 or negative for some sizes
    require(drip_quota(SIZE_MAX / 4, 1989870, 8) > (size_t(1) << 32) && drip_quota(1, 1989870, 8) == 1 && drip_quota(1, 0, 8) == 0,
            "drip_quota");
    cudaFreeHost(pinned);
    std::printf("expert cache refill drip: PASS\n");
}
int main() { try { run(); return 0; } catch (const std::exception & e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; } }
