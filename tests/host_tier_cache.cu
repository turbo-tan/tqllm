// MixedExpertCache over a host RAM tier (experts read from the GGUF on demand): every slot a prepare() hands out holds
// the expert's exact bank bytes, through misses read into the tier, evictions copied back to it (device to host) when the
// tier gave their blocks away, and reloads from it, with a tier small enough that blocks are reused while copies fly.
// Expected: bytes equal on every call; an evicted expert needed again comes from the tier (no second drive read) while it
// fits; a tier with room keeps the experts it sent to the card, so nothing is copied back.
#include "tq3_expert_cache.hpp"
#include "host_expert_tier.hpp"
#include "packed_experts.hpp"
#include "cpu_kquant.hpp"
#include "quant_kernels.cuh"
#include <atomic>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <chrono>
#include <thread>

using namespace tqllm;
static void check(cudaError_t rc) { if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc)); }
static void require(bool ok, const std::string & why) { if (!ok) throw std::runtime_error(why); }

static void run(int tier_blocks, int rounds, bool expect_reuse, bool prefetch = true) {
    const int layers = 2, experts = 12, hidden = 2048, ff = 768, slots = 4;
    const uint32_t type = 21;  // IQ3_S
    uint64_t qk = 0, qb = 0; require(gguf_block_layout(type, qk, qb), "IQ3_S layout");
    std::mt19937 rng(11);
    std::vector<std::array<std::vector<char>, 3>> raw(size_t(layers) * experts);
    for (auto & r : raw) for (int p = 0; p < 3; ++p) {
        r[size_t(p)].resize(size_t(hidden) * ff / qk * qb);
        for (auto & b : r[size_t(p)]) b = char(rng() & 255);
        for (size_t o = 0; o < r[size_t(p)].size(); o += qb) { const auto s = __float2half_rn(0.01f); std::memcpy(r[size_t(p)].data() + o, &s, 2); }
    }
    auto payload = [&](int l, int e) {
        std::array<ExpertPayload, 3> pl;
        for (int p = 0; p < 3; ++p) pl[size_t(p)] = {type, {raw[size_t(l * experts + e)][size_t(p)].data(), raw[size_t(l * experts + e)][size_t(p)].size()}};
        return pl;
    };
    std::vector<std::vector<char>> packed(raw.size());
    for (int l = 0; l < layers; ++l) for (int e = 0; e < experts; ++e) {
        for (const auto & part : repack_expert(payload(l, e), hidden, ff, false)) packed[size_t(l * experts + e)].insert(packed[size_t(l * experts + e)].end(), part.begin(), part.end());
    }
    const size_t block = packed[0].size();
    char * mem = nullptr; check(cudaMallocHost(reinterpret_cast<void **>(&mem), size_t(tier_blocks) * block));
    std::atomic<int> reads{0};
    HostExpertTier tier(layers, experts, std::vector<size_t>(size_t(layers), block), mem, size_t(tier_blocks) * block, [&](int l, int e, char * dst) {
        ++reads; std::memcpy(dst, packed[size_t(l * experts + e)].data(), block); }, 3);
    {
        int samples = 0;
        MixedExpertCache cache(layers, experts, hidden, ff, slots, size_t(256) << 20,
                               [&](int l, int e) { ++samples; return payload(l, e); }, nullptr);
        cudaStream_t ms; check(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking));
        cache.set_host_tier(&tier, prefetch);
        const auto require_unbound_rejected = [&] {
            const auto before = cache.stats();
            bool rejected = false;
            try { cache.prepare(0, {0, 1}); }
            catch (const std::logic_error &) { rejected = true; }
            require(rejected && before.bank_builds == cache.stats().bank_builds && before.misses == cache.stats().misses,
                    "an unbound demand-only tier is rejected before changing the cache");
        };
        if (!prefetch) require_unbound_rejected();
        cache.set_miss_stream(ms);
        require(cache.split(), "the tier switches split mode on");
        std::vector<char> got(block);
        for (int r = 0; r < rounds; ++r) for (int l = 0; l < layers; ++l) {
            std::vector<int> ids; for (int k = 0; k < 3; ++k) ids.push_back(int(rng() % experts));
            if (r % 10 == 9 && l == 0) cache.release_bank(1);  // a prompt borrows a bank: its experts go back to the tier
            const auto slot = cache.prepare(l, ids); cache.wait_misses();
            if (r % 8 != 7) continue;  // seven rounds of calls with copies in flight, then a check
            check(cudaDeviceSynchronize());
            const auto lay = cache.bank_layout(l);
            require(lay.host_tier && !lay.src0 && lay.block == block, "the layout streams from the tier, block size matches");
            for (size_t a = 0; a < ids.size(); ++a) {
                size_t off = 0;
                for (int k = 0; k < 6; ++k) if (lay.piece[k]) {
                    check(cudaMemcpy(got.data() + off, lay.dst[k] + size_t(slot[a]) * lay.piece[k], lay.piece[k], cudaMemcpyDeviceToHost));
                    off += lay.piece[k];
                }
                require(off == block && std::memcmp(got.data(), packed[size_t(l * experts + ids[a])].data(), block) == 0,
                        "round " + std::to_string(r) + " layer " + std::to_string(l) + " expert " + std::to_string(ids[a]) + ": slot bytes differ");
            }
        }
        check(cudaDeviceSynchronize());  // the cache copies on its own stream
        tier.for_each([&](int l, int e, const char * p) {  // every block the tier holds has its expert's bytes
            require(std::memcmp(p, packed[size_t(l * experts + e)].data(), block) == 0, "tier block of layer " + std::to_string(l) + " expert " + std::to_string(e) + " holds other bytes");
        });
        require(size_t(samples) == cache.stats().bank_builds, "the raw source is used only to describe a new bank");
        if (!prefetch) require(cache.stats().zero_copy_items == 0 && cache.stats().miss_copies > 0,
                               "the demand-only tier transfers by DMA");
        cache.set_miss_stream(nullptr);
        if (!prefetch) require_unbound_rejected();
        check(cudaStreamDestroy(ms));
    }
    const auto & st = tier.stats(); const auto ix = tier.index_stats();
    std::printf("host_tier_cache: %d blocks: %d drive reads, %llu demoted, %llu tier hits, %llu fences, %llu evictions\n", tier_blocks, reads.load(),
                (unsigned long long) st.demotes, (unsigned long long) ix.hits, (unsigned long long) ix.fences, (unsigned long long) ix.evictions);
    // released blocks wait for their copies, so "everything" needs room beside them: twice the experts
    // a tier with room for everything keeps what it sent to the card (inclusive): each expert read once, nothing copied back
    if (tier_blocks >= 2 * layers * experts)
        require(reads <= layers * experts && st.demotes == 0, "a tier with room for everything reads each expert once and copies nothing back");
    // a small one gives the blocks of experts on the card away (exclusive under pressure): their evictions come back to it
    // a GPU that reads host memory through its page tables (GB10) copies nothing back to the tier (mixed_expert_cache.cpp
    // host_coherent): only a PCIe card's small tier takes its evicted experts back
    int dev = 0, coherent = 0; check(cudaGetDevice(&dev));
    if (cudaDeviceGetAttribute(&coherent, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) != cudaSuccess) coherent = 0;
    if (expect_reuse) {
        require(ix.evictions + ix.fences > 0, "the small tier reused blocks");
        require(coherent && prefetch ? st.demotes == 0 : st.demotes > 0, "the small tier follows its copy-back policy");
    }
    check(cudaFreeHost(mem));
}

static void run_scan_bypass(bool copy_back, bool scan_bypass = true, bool decode_exclusive = false) {
    const int layers = 1, experts = 16, hidden = 2048, ff = 768, slots = 4, tier_blocks = 6;
    const uint32_t type = 21;  // IQ3_S
    uint64_t qk = 0, qb = 0; require(gguf_block_layout(type, qk, qb), "scan_bypass IQ3_S layout");
    std::mt19937 rng(copy_back ? 31 : 29);
    std::vector<std::array<std::vector<char>, 3>> raw(static_cast<size_t>(experts));
    for (auto & r : raw) for (int p = 0; p < 3; ++p) {
        r[size_t(p)].resize(size_t(hidden) * ff / qk * qb);
        for (auto & b : r[size_t(p)]) b = char(rng() & 255);
        for (size_t o = 0; o < r[size_t(p)].size(); o += qb) { const auto s = __float2half_rn(0.01f); std::memcpy(r[size_t(p)].data() + o, &s, 2); }
    }
    auto payload = [&](int, int e) {
        std::array<ExpertPayload, 3> pl;
        for (int p = 0; p < 3; ++p) pl[size_t(p)] = {type, {raw[size_t(e)][size_t(p)].data(), raw[size_t(e)][size_t(p)].size()}};
        return pl;
    };
    std::vector<std::vector<char>> packed(static_cast<size_t>(experts));
    for (int e = 0; e < experts; ++e)
        for (const auto & part : repack_expert(payload(0, e), hidden, ff, false))
            packed[size_t(e)].insert(packed[size_t(e)].end(), part.begin(), part.end());
    const size_t block = packed[0].size();
    char * mem = nullptr; check(cudaMallocHost(reinterpret_cast<void **>(&mem), size_t(tier_blocks) * block));
    HostExpertTier tier(layers, experts, std::vector<size_t>{block}, mem, size_t(tier_blocks) * block,
                        [&](int, int e, char * dst) { std::memcpy(dst, packed[size_t(e)].data(), block); }, 3);
    // Warm the tier completely with 6 decode-hot experts (0..5); 0 free blocks remain.
    tier.ensure(0, {0, 1, 2, 3, 4, 5}, [] {});
    tier.unpin_all();
    require(tier.room(0) == 0 && tier.index_stats().evictions == 0, "scan_bypass: tier starts full with 0..5");
    {
        MixedExpertCache cache(layers, experts, hidden, ff, slots, size_t(256) << 20, payload, nullptr);
        cudaStream_t ms; check(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking));
        cache.set_host_tier(&tier, /*prefetch=*/false, /*copy_back=*/copy_back, /*scan_bypass=*/scan_bypass,
                            /*decode_exclusive=*/decode_exclusive);
        cache.set_miss_stream(ms);
        // Seed bank with experts 0..3 (all hits in HostExpertTier).
        (void) cache.prepare_prefill_lot(0, {0, 1, 2, 3}, 0, /*protect_scan=*/false);
        cache.wait_misses();
        const auto st_before = tier.stats();
        const auto ix_before = tier.index_stats();

        // Run 4 consecutive cold-scan prefill lots touching cold experts 6..15 plus a tier hit (4, 5).
        const std::vector<std::vector<int>> waves = {{6, 7, 8}, {9, 10, 4}, {11, 12, 13}, {14, 15, 5}};
        std::vector<char> got(block);
        for (const auto & w : waves) {
            const auto phys = cache.prepare_prefill_lot(0, w, 0, /*protect_scan=*/true);
            cache.wait_misses();
            check(cudaDeviceSynchronize());
            const auto lay = cache.bank_layout(0);
            for (size_t a = 0; a < w.size(); ++a) {
                size_t off = 0;
                for (int k = 0; k < 6; ++k) if (lay.piece[k]) {
                    check(cudaMemcpy(got.data() + off, lay.dst[k] + size_t(phys[a]) * lay.piece[k], lay.piece[k], cudaMemcpyDeviceToHost));
                    off += lay.piece[k];
                }
                require(off == block && std::memcmp(got.data(), packed[size_t(w[a])].data(), block) == 0,
                        "scan_bypass: streamed cold expert bytes differ for id=" + std::to_string(w[a]));
            }
        }
        const auto st_after = tier.stats();
        const auto ix_after = tier.index_stats();
        if (scan_bypass) {
            require(ix_after.evictions == ix_before.evictions, "scan_bypass: cold prefill lots must cause 0 HostTier evictions");
            require(st_after.demotes == st_before.demotes, "scan_bypass: cold prefill lots must emit 0 D2H demotes");
            require(st_after.stream_reads == 10, "scan_bypass: 10 cold misses streamed directly via read_into");
            if (decode_exclusive) {
                require(ix_after.released == ix_before.released,
                        "scan_bypass + decode_exclusive: transient scan lots must not release warm HostTier hits");
            }
            for (int e = 0; e < 6; ++e)
                require(tier.peek(0, e) >= 0, "scan_bypass: warm resident " + std::to_string(e) + " preserved in HostTier");
        } else {
            require(st_after.stream_reads == 0 && ix_after.evictions > ix_before.evictions,
                    "scan_bypass=false: normal ensure path populates HostTier instead of streaming");
        }
        cache.set_miss_stream(nullptr);
        check(cudaStreamDestroy(ms));
    }
    // Cold begin_prefill_window on a warm VRAM bank must NOT tag existing VRAM residents as primary HostTier
    // admissions (otherwise phantom primary_rem blocks overflow from reclaiming genuine free HostTier blocks).
    if (scan_bypass && decode_exclusive && !copy_back) {
        char * mem2 = nullptr;
        check(cudaMallocHost(reinterpret_cast<void **>(&mem2), 4u * block));
        HostExpertTier tier2(1, experts, std::vector<size_t>{block}, mem2, 4u * block,
                             [&](int, int e, char * dst) { std::memcpy(dst, packed[size_t(e)].data(), block); }, 2);
        tier2.set_frequency_admission(true);
        {
            MixedExpertCache cache(1, experts, hidden, ff, 4, size_t(256) << 20, payload, nullptr);
            cudaStream_t ms; check(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking));
            cache.set_host_tier(&tier2, /*prefetch=*/false, /*copy_back=*/false, /*scan_bypass=*/true,
                                /*decode_exclusive=*/true);
            cache.set_miss_stream(ms);
            // Warm VRAM bank with experts {4, 5, 6, 7} (streamed directly, NOT in HostTier).
            (void) cache.prepare_prefill_lot(0, {4, 5, 6, 7}, 0, /*protect_scan=*/false);
            cache.wait_misses();
            check(cudaDeviceSynchronize());
            tier2.complete(tier2.mark() + 1);
            require(tier2.resident() == 0, "cold-warm overflow: VRAM residents start absent from HostTier");
            // Cold prompt ranks: {0..3} top-4 (vram_skip), {4..7} next-4 (already VRAM-resident!), {8..11} overflow.
            std::vector<int> tc(size_t(experts), 0), tot(size_t(experts), 0);
            for (int e = 0; e < 4; ++e) { tot[size_t(e)] = 20; tc[size_t(e)] = 5; }
            for (int e = 4; e < 8; ++e) { tot[size_t(e)] = 10; tc[size_t(e)] = 2; }
            for (int e = 8; e < 12; ++e) { tot[size_t(e)] = 2; tc[size_t(e)] = 0; }
            (void) cache.begin_prefill_window(0, tc, tot, /*cap=*/4, /*borrowed=*/false, /*incremental=*/false);
            // Overflow cold lot {8, 9, 10, 11}: because {4..7} were excluded from primary_rem, all 4 admit!
            (void) cache.prepare_prefill_lot(0, {8, 9, 10, 11}, 0, /*protect_scan=*/true);
            cache.wait_misses();
            check(cudaDeviceSynchronize());
            require(tier2.resident() == 4 && tier2.peek(0, 8) >= 0 && tier2.peek(0, 11) >= 0,
                    "cold-warm overflow: existing VRAM residents do not create phantom primary_rem blocking overflow");
            // Borrowed-layer hot lot (`temporary_slots > 0`) under scan_bypass && decode_exclusive must admit
            // tail_hot primaries into HostTier before temporary VRAM is released, instead of admitting 0.
            {
                char * mem_b = nullptr;
                check(cudaMallocHost(reinterpret_cast<void **>(&mem_b), 4u * block));
                HostExpertTier tier_b(1, experts, std::vector<size_t>{block}, mem_b, 4u * block,
                                      [&](int, int e, char * dst) { std::memcpy(dst, packed[size_t(e)].data(), block); }, 2);
                tier_b.set_frequency_admission(true);
                MixedExpertCache cb(1, experts, hidden, ff, 4, size_t(128) << 20, payload, nullptr);
                cudaStream_t msb; check(cudaStreamCreateWithFlags(&msb, cudaStreamNonBlocking));
                cb.set_host_tier(&tier_b, /*prefetch=*/false, /*copy_back=*/false, /*scan_bypass=*/true, /*decode_exclusive=*/true);
                cb.set_adaptive_heat(true);
                cb.set_miss_stream(msb);
                std::vector<int> tc_b(size_t(experts), 0), tot_b(size_t(experts), 0);
                for (int e = 0; e < 8; ++e) { tc_b[size_t(e)] = 8 - e; tot_b[size_t(e)] = 16 - e; }
                (void) cb.begin_prefill_window(0, tc_b, tot_b, /*cap=*/4, /*borrowed=*/true, /*incremental=*/false);
                // Cold lot runs first (protect_scan=true) on {4..7}, then borrowed hot lot (protect_scan=false) on {0..3}.
                (void) cb.prepare_prefill_lot(0, {4, 5, 6, 7}, /*temporary_slots=*/4, /*protect_scan=*/true);
                cb.wait_misses();
                (void) cb.prepare_prefill_lot(0, {0, 1, 2, 3}, /*temporary_slots=*/4, /*protect_scan=*/false);
                cb.wait_misses();
                check(cudaDeviceSynchronize());
                require(tier_b.peek(0, 0) >= 0 && tier_b.peek(0, 1) >= 0 && tier_b.peek(0, 2) >= 0 && tier_b.peek(0, 3) >= 0,
                        "borrowed hot lot admits tail_hot primaries into HostTier under scan_bypass + decode_exclusive");
                cb.set_miss_stream(nullptr);
                check(cudaStreamDestroy(msb));
                check(cudaFreeHost(mem_b));
            }
            // Borrowed layer with tied scores + copy_back=true across 2 layers sharing 8 blocks (share=4):
            // 1) Tied scores (0..7) use ascending IDs matching ds41_plan_prefill_lots: cold lot {4..7} streams while
            //    primary_rem reserves layer 0's 4 blocks for hot lot {0..3}.
            // 2) Temporary bank evictions and release_bank() teardown emit ZERO D2H demotes and never consume
            //    unseen layer 1's 4 reserved blocks.
            {
                char * mem_bc = nullptr;
                check(cudaMallocHost(reinterpret_cast<void **>(&mem_bc), 8u * block));
                HostExpertTier tier_bc(2, experts, std::vector<size_t>{block, block}, mem_bc, 8u * block,
                                       [&](int, int e, char * dst) { std::memcpy(dst, packed[size_t(e)].data(), block); }, 2);
                tier_bc.set_frequency_admission(true);
                MixedExpertCache cbc(2, experts, hidden, ff, 4, size_t(256) << 20, payload, nullptr);
                cudaStream_t msbc; check(cudaStreamCreateWithFlags(&msbc, cudaStreamNonBlocking));
                cbc.set_host_tier(&tier_bc, /*prefetch=*/false, /*copy_back=*/true, /*scan_bypass=*/true, /*decode_exclusive=*/false);
                cbc.set_miss_stream(msbc);
                std::vector<int> tc(experts, 0), tot(experts, 0);
                for (int e = 0; e < 8; ++e) { tc[size_t(e)] = 1; tot[size_t(e)] = 2; }  // exact 8-way tie
                (void) cbc.begin_prefill_window(0, tc, tot, 4, /*borrowed=*/true, /*incremental=*/false);
                const uint64_t dem_bc0 = tier_bc.stats().demotes;
                // Cold lot {4..7} runs first on temp bank (4 slots); must stream without taking layer 0's or layer 1's blocks.
                (void) cbc.prepare_prefill_lot(0, {4, 5, 6, 7}, /*temporary_slots=*/4, /*protect_scan=*/true);
                cbc.wait_misses();
                check(cudaDeviceSynchronize());
                require(tier_bc.layer_resident(0) == 0 && tier_bc.room(1) == 8,
                        "borrowed tied-score cold lot {4..7} yields layer 0 primaries and layer 1 reservation");
                // Hot lot {0..3} runs second on temp bank, displacing {4..7}: admits {0..3}, emits 0 copy-back demotes.
                (void) cbc.prepare_prefill_lot(0, {0, 1, 2, 3}, /*temporary_slots=*/4, /*protect_scan=*/false);
                cbc.wait_misses();
                check(cudaDeviceSynchronize());
                cbc.release_bank(0);  // temporary-bank teardown must also emit 0 copy-back demotes
                require(tier_bc.stats().demotes == dem_bc0 && tier_bc.layer_resident(0) == 4 && tier_bc.room(1) == 4,
                        "borrowed temp bank with copy_back=true emits 0 demotes (including teardown) and preserves unseen layer 1");
                for (int e = 0; e < 4; ++e)
                    require(tier_bc.peek(0, e) >= 0, "borrowed tied-score hot lot {0..3} admitted into HostTier");
                cbc.set_miss_stream(nullptr);
                check(cudaStreamDestroy(msbc));
                check(cudaFreeHost(mem_bc));
            }
            // Borrowed layer with {0,1} prewarmed in HostTier (4 blocks, share=4, tied {0..7}):
            // {0,1} count toward the 4-block primary quota so cold lot {4..7} stays kAdmitOverflow (streams)
            // and never starves borrowed hot experts {2,3} out of the remaining 2 blocks.
            {
                char * mem_bw = nullptr;
                check(cudaMallocHost(reinterpret_cast<void **>(&mem_bw), 4u * block));
                HostExpertTier tier_bw(1, experts, std::vector<size_t>{block}, mem_bw, 4u * block,
                                       [&](int, int e, char * dst) { std::memcpy(dst, packed[size_t(e)].data(), block); }, 2);
                tier_bw.set_frequency_admission(true);
                tier_bw.ensure(0, {0, 1}, [] {});
                tier_bw.unpin_all();
                tier_bw.complete(tier_bw.mark() + 1);
                MixedExpertCache cbw(1, experts, hidden, ff, 4, size_t(256) << 20, payload, nullptr);
                cudaStream_t msbw; check(cudaStreamCreateWithFlags(&msbw, cudaStreamNonBlocking));
                cbw.set_host_tier(&tier_bw, /*prefetch=*/false, /*copy_back=*/false, /*scan_bypass=*/true, /*decode_exclusive=*/true);
                cbw.set_miss_stream(msbw);
                std::vector<int> tc(experts, 0), tot(experts, 0);
                for (int e = 0; e < 8; ++e) { tc[size_t(e)] = 1; tot[size_t(e)] = 2; }
                (void) cbw.begin_prefill_window(0, tc, tot, 4, /*borrowed=*/true, /*incremental=*/false);
                (void) cbw.prepare_prefill_lot(0, {4, 5, 6, 7}, /*temporary_slots=*/4, /*protect_scan=*/true);
                cbw.wait_misses();
                check(cudaDeviceSynchronize());
                require(tier_bw.layer_resident(0) == 2 && tier_bw.peek(0, 4) < 0 && tier_bw.peek(0, 5) < 0,
                        "borrowed prewarmed {0,1} count toward primary share so cold lot {4..7} cannot starve {2,3}");
                (void) cbw.prepare_prefill_lot(0, {0, 1, 2, 3}, /*temporary_slots=*/4, /*protect_scan=*/false);
                cbw.wait_misses();
                check(cudaDeviceSynchronize());
                for (int e = 0; e < 4; ++e)
                    require(tier_bw.peek(0, e) >= 0, "borrowed hot experts {0..3} all resident after prewarmed window");
                cbw.set_miss_stream(nullptr);
                check(cudaStreamDestroy(msbw));
                check(cudaFreeHost(mem_bw));
            }
            // Non-borrowed copy_back=true + scan_bypass=true across 2 layers sharing 8 blocks (share=4):
            // cold lots {4..7} (admitted) + {8..11} (streamed overflow into VRAM) followed by hot lot {0..3}
            // must NOT D2H-demote transient overflow victims {8..11} into unseen layer 1's 4 reserved blocks.
            {
                char * mem_nb = nullptr;
                check(cudaMallocHost(reinterpret_cast<void **>(&mem_nb), 8u * block));
                HostExpertTier tier_nb(2, experts, std::vector<size_t>{block, block}, mem_nb, 8u * block,
                                       [&](int, int e, char * dst) { std::memcpy(dst, packed[size_t(e)].data(), block); }, 2);
                tier_nb.set_frequency_admission(true);
                MixedExpertCache cnb(2, experts, hidden, ff, 4, size_t(256) << 20, payload, nullptr);
                cudaStream_t msnb; check(cudaStreamCreateWithFlags(&msnb, cudaStreamNonBlocking));
                cnb.set_host_tier(&tier_nb, /*prefetch=*/false, /*copy_back=*/true, /*scan_bypass=*/true, /*decode_exclusive=*/false);
                cnb.set_miss_stream(msnb);
                std::vector<int> tc(experts, 0), tot(experts, 0);
                for (int e = 0; e < 12; ++e) { tc[size_t(e)] = 1; tot[size_t(e)] = 2; }
                const auto proj = cnb.begin_prefill_window(0, tc, tot, 4, /*borrowed=*/false, /*incremental=*/false);
                std::vector<uint8_t> skip(size_t(experts), 0);
                for (int e = 0; e < 4; ++e) skip[size_t(e)] = 1;
                cnb.refine_prefill_admit_mask(0, tc, tot, proj, skip, /*borrowed=*/false, /*incremental=*/false);
                const uint64_t dem_nb0 = tier_nb.stats().demotes;
                (void) cnb.prepare_prefill_lot(0, {4, 5, 6, 7}, /*temporary_slots=*/0, /*protect_scan=*/true);
                cnb.wait_misses();
                (void) cnb.prepare_prefill_lot(0, {8, 9, 10, 11}, /*temporary_slots=*/0, /*protect_scan=*/true);
                cnb.wait_misses();
                (void) cnb.prepare_prefill_lot(0, {0, 1, 2, 3}, /*temporary_slots=*/0, /*protect_scan=*/false);
                cnb.wait_misses();
                check(cudaDeviceSynchronize());
                require(tier_nb.stats().demotes == dem_nb0 && tier_nb.layer_resident(0) == 4 && tier_nb.room(1) == 4,
                        "non-borrowed hot prefill under copy_back+scan_guard emits 0 demotes and preserves unseen layer 1");
                cnb.set_miss_stream(nullptr);
                check(cudaStreamDestroy(msnb));
                check(cudaFreeHost(mem_nb));
            }
            // Multi-pass cyclic 88.9% VRAM+HostTier prefill scan regression (#r36-ds41-beat-maya-11):
            // 18 total experts, 8 VRAM slots (6 protected hot {0..5} + 2 scan slots) + 8 HostTier blocks = 16/18 (88.9%).
            // Across 4 full 18-expert prefill passes:
            // - Unguarded copy_back (scan_bypass=false, frequency_admission=false) cycles 12 non-protected experts {6..17}
            //   through 10 LRU slots (2 VRAM scan + 8 HostTier), suffering Belady cyclic thrash (36 reads across passes 2..4).
            // - Guarded disjoint copy_back (copy_back=true, scan_bypass=true, frequency_admission=true) keeps {0..5} in VRAM
            //   and {6..13} in HostTier, streaming ONLY the 4 cold-tail misses {14..17} per pass (12 reads across passes 2..4).
            {
                constexpr int kExp18 = 18;
                auto payload18 = [&](int, int e) { return payload(0, e % experts); };
                auto run_cyclic = [&](bool guard_on) -> uint64_t {
                    char * mem_cy = nullptr;
                    check(cudaMallocHost(reinterpret_cast<void **>(&mem_cy), 8u * block));
                    uint64_t disk_reads = 0;
                    HostExpertTier tier_cy(1, kExp18, std::vector<size_t>{block}, mem_cy, 8u * block,
                                           [&](int, int e, char * dst) {
                                               ++disk_reads;
                                               std::memcpy(dst, packed[size_t(e % experts)].data(), block);
                                           }, 2);
                    tier_cy.set_frequency_admission(guard_on);
                    MixedExpertCache ccy(1, kExp18, hidden, ff, 8, size_t(256) << 20, payload18, nullptr);
                    ccy.set_adaptive_heat(true);
                    cudaStream_t mscy; check(cudaStreamCreateWithFlags(&mscy, cudaStreamNonBlocking));
                    ccy.set_host_tier(&tier_cy, /*prefetch=*/false, /*copy_back=*/true,
                                      /*scan_bypass=*/guard_on, /*decode_exclusive=*/false);
                    ccy.set_miss_stream(mscy);
                    std::vector<int> tc(kExp18, 0), tot(kExp18, 0);
                    for (int e = 0; e < kExp18; ++e) {
                        tc[size_t(e)] = (e < 6) ? (12 - e) : ((e < 14) ? 2 : 0);
                        tot[size_t(e)] = (e < 6) ? (30 - e) : ((e < 14) ? (20 - e) : 1);
                    }
                    uint64_t after_p1 = 0;
                    for (int pass = 0; pass < 4; ++pass) {
                        const auto proj = ccy.begin_prefill_window(0, tc, tot, 8, /*borrowed=*/false, /*incremental=*/false);
                        std::vector<uint8_t> skip(kExp18, 0);
                        for (int e = 0; e < 6; ++e) skip[size_t(e)] = 1;
                        if (guard_on)
                            ccy.refine_prefill_admit_mask(0, tc, tot, proj, skip, /*borrowed=*/false, /*incremental=*/false);
                        if (pass > 0) {
                            (void) ccy.prepare_prefill_lot(0, {0, 1, 2, 3, 4, 5}, 0, /*protect_scan=*/false);
                            ccy.wait_misses();
                        }
                        for (int c0 = 6; c0 < kExp18; c0 += 2) {
                            (void) ccy.prepare_prefill_lot(0, {c0, c0 + 1}, 0, /*protect_scan=*/guard_on);
                            ccy.wait_misses();
                        }
                        if (pass == 0) {
                            (void) ccy.prepare_prefill_lot(0, {0, 1, 2, 3, 4, 5}, 0, /*protect_scan=*/false);
                            ccy.wait_misses();
                        }
                        check(cudaDeviceSynchronize());
                        tier_cy.complete(tier_cy.mark() + 1);
                        if (pass == 0) after_p1 = disk_reads;
                    }
                    const uint64_t steady_reads = disk_reads - after_p1;
                    ccy.set_miss_stream(nullptr);
                    check(cudaStreamDestroy(mscy));
                    check(cudaFreeHost(mem_cy));
                    return steady_reads;
                };
                const uint64_t unguarded_reads = run_cyclic(false);
                const uint64_t guarded_reads = run_cyclic(true);
                if (!(guarded_reads == 12 && unguarded_reads >= 30))
                    throw std::runtime_error("88.9% cyclic scan expected guarded=12, unguarded>=30, got guarded=" +
                                             std::to_string(guarded_reads) + " unguarded=" + std::to_string(unguarded_reads));
            }
            // Disjoint VRAM-exclusive resident conservation under copy_back+scan_guard (#r36-ds41-beat-maya-11):
            // Pass 1 fills all 4 VRAM slots exclusively ({0..3}, scan_transient=0) + 4 HostTier blocks ({4..7}).
            // Pass 2 runs {0..3} in Lot 0, streams {4..7} as cold scan lots (evicting {2,3} from VRAM -> D2H-demoted
            // into HostTier!), and promotes {4,5} as new hot VRAM residents (releasing {4,5} from HostTier).
            // All 8 experts {0..7} must remain resident across VRAM U HostTier with 0 disk re-reads on Pass 3!
            {
                int dev = 0, coherent = 0; check(cudaGetDevice(&dev));
                if (cudaDeviceGetAttribute(&coherent, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) != cudaSuccess) coherent = 0;
                if (!coherent) {
                    char * mem_dj = nullptr;
                    check(cudaMallocHost(reinterpret_cast<void **>(&mem_dj), 4u * block));
                    uint64_t dj_reads = 0;
                    HostExpertTier tier_dj(1, 8, std::vector<size_t>{block}, mem_dj, 4u * block,
                                           [&](int, int e, char * dst) {
                                               ++dj_reads;
                                               std::memcpy(dst, packed[size_t(e % experts)].data(), block);
                                           }, 2);
                    tier_dj.set_frequency_admission(true);
                    MixedExpertCache cdj(1, 8, hidden, ff, 4, size_t(256) << 20, payload, nullptr);
                    cdj.set_adaptive_heat(true);
                    cudaStream_t msdj; check(cudaStreamCreateWithFlags(&msdj, cudaStreamNonBlocking));
                    cdj.set_host_tier(&tier_dj, /*prefetch=*/false, /*copy_back=*/true, /*scan_bypass=*/true, /*decode_exclusive=*/false);
                    cdj.set_miss_stream(msdj);
                    // Pass 1: {4..7} cold scan -> admitted to HostTier; {0..3} hot -> fill all 4 VRAM slots exclusively.
                    std::vector<int> tc1{8, 7, 6, 5, 1, 1, 1, 1}, tot1{16, 15, 14, 13, 4, 4, 4, 4};
                    const auto p1 = cdj.begin_prefill_window(0, tc1, tot1, 4, false, false);
                    std::vector<uint8_t> sk1{1, 1, 1, 1, 0, 0, 0, 0};
                    cdj.refine_prefill_admit_mask(0, tc1, tot1, p1, sk1, false, false);
                    (void) cdj.prepare_prefill_lot(0, {4, 5}, 0, /*protect_scan=*/true); cdj.wait_misses();
                    (void) cdj.prepare_prefill_lot(0, {6, 7}, 0, /*protect_scan=*/true); cdj.wait_misses();
                    (void) cdj.prepare_prefill_lot(0, {0, 1, 2, 3}, 0, /*protect_scan=*/false); cdj.wait_misses();
                    check(cudaDeviceSynchronize());
                    tier_dj.complete(tier_dj.mark() + 1);
                    const uint64_t reads_after_p1 = dj_reads;
                    require(reads_after_p1 == 8, "disjoint conservation: Pass 1 reads each of 8 experts once");
                    // Pass 2: {0,1,4,5} become top-4; Lot 0 runs {0..3}, cold scan {6,7} evicts {2,3} (D2H-demoted!), hot {4,5} promotes.
                    std::vector<int> tc2{9, 8, 1, 1, 7, 6, 1, 1}, tot2{18, 17, 3, 3, 15, 14, 3, 3};
                    const auto p2 = cdj.begin_prefill_window(0, tc2, tot2, 4, false, false);
                    std::vector<uint8_t> sk2{1, 1, 1, 1, 1, 1, 0, 0};
                    cdj.refine_prefill_admit_mask(0, tc2, tot2, p2, sk2, false, false);
                    (void) cdj.prepare_prefill_lot(0, {0, 1, 2, 3}, 0, /*protect_scan=*/false); cdj.wait_misses();
                    (void) cdj.prepare_prefill_lot(0, {6, 7}, 0, /*protect_scan=*/true); cdj.wait_misses();
                    (void) cdj.prepare_prefill_lot(0, {4, 5}, 0, /*protect_scan=*/false); cdj.wait_misses();
                    check(cudaDeviceSynchronize());
                    tier_dj.complete(tier_dj.mark() + 1);
                    // Verify all 8 experts reside in VRAM U HostTier ({0,1,4,5} in VRAM, {2,3,6,7} in HostTier)
                    // so Pass 3 serving {0,1,4,5} from VRAM and {2,3,6,7} from HostTier incurs ZERO disk reads
                    // (old code destroyed {2,3} without D2H demote, leaving covered == 6 and 2 disk misses!).
                    int covered = 0;
                    for (int e = 0; e < 8; ++e)
                        if (cdj.resident(0, e) || tier_dj.peek(0, e) >= 0) ++covered;
                    const uint64_t reads_after_p2 = dj_reads;
                    (void) cdj.prepare_prefill_lot(0, {0, 1, 4, 5}, 0, /*protect_scan=*/false); cdj.wait_misses();
                    HostExpertTier::CpuLaneFetch f_p3{};
                    cdj.begin_cpu_lane_fetch(0, {2, 3, 6, 7}, f_p3);
                    cdj.finish_cpu_lane_fetch(f_p3);
                    const bool all_ram_hits = f_p3.miss_pos.empty() && f_p3.ptrs.size() == 4 &&
                                              f_p3.ptrs[0] && f_p3.ptrs[1] && f_p3.ptrs[2] && f_p3.ptrs[3];
                    cdj.release_host_tier_pins();
                    check(cudaDeviceSynchronize());
                    tier_dj.complete(tier_dj.mark() + 1);
                    require(covered == 8 && all_ram_hits && dj_reads == reads_after_p2,
                            "disjoint conservation: warm VRAM-exclusive residents demote to HostTier with 0 disk re-reads on Pass 3");
                    cdj.set_miss_stream(nullptr);
                    check(cudaStreamDestroy(msdj));
                    check(cudaFreeHost(mem_dj));
                }
            }
            // Non-borrowed refine_prefill_admit_mask removes phantom primary_rem for experts routed to VRAM
            // so overflow cold experts can claim surplus free blocks without blocking behind VRAM targets.
            {
                char * mem_rf = nullptr;
                check(cudaMallocHost(reinterpret_cast<void **>(&mem_rf), 6u * block));
                HostExpertTier tier_rf(1, experts, std::vector<size_t>{block}, mem_rf, 6u * block,
                                       [&](int, int e, char * dst) { std::memcpy(dst, packed[size_t(e)].data(), block); }, 2);
                tier_rf.set_frequency_admission(true);
                MixedExpertCache crf(1, experts, hidden, ff, 4, size_t(256) << 20, payload, nullptr);
                cudaStream_t msrf; check(cudaStreamCreateWithFlags(&msrf, cudaStreamNonBlocking));
                crf.set_host_tier(&tier_rf, /*prefetch=*/false, /*copy_back=*/false, /*scan_bypass=*/true, /*decode_exclusive=*/true);
                crf.set_miss_stream(msrf);
                std::vector<int> tc(experts, 0), tot(experts, 0);
                for (int e = 0; e < 10; ++e) { tc[size_t(e)] = 1; tot[size_t(e)] = 2; }
                const auto proj = crf.begin_prefill_window(0, tc, tot, 4, /*borrowed=*/false, /*incremental=*/false);
                // Suppose planner routed {0,1,2,3,4,5} to non-cold VRAM lots/residents and only {6,7,8,9} to cold scan lots.
                std::vector<uint8_t> skip(size_t(experts), 0);
                for (int e = 0; e < 6; ++e) skip[size_t(e)] = 1;
                crf.refine_prefill_admit_mask(0, tc, tot, proj, skip, /*borrowed=*/false, /*incremental=*/false);
                (void) crf.prepare_prefill_lot(0, {6, 7, 8, 9}, /*temporary_slots=*/0, /*protect_scan=*/true);
                crf.wait_misses();
                check(cudaDeviceSynchronize());
                for (int e = 6; e < 10; ++e)
                    require(tier_rf.peek(0, e) >= 0, "refine_prefill_admit_mask eliminates phantom VRAM primaries so cold lot admits");
                crf.set_miss_stream(nullptr);
                check(cudaStreamDestroy(msrf));
                check(cudaFreeHost(mem_rf));
            }
            // Wide top-K short prefill (`hot_stream_cap = 32 > kMaxHotStream`) streams through staging without
            // falling back to ensure() or evicting warm HostTier residents.
            {
                const int wide_e = 40;
                auto wpayload = [&](int, int e) { return payload(0, e % experts); };
                char * mem_w = nullptr;
                check(cudaMallocHost(reinterpret_cast<void **>(&mem_w), 4u * block));
                HostExpertTier tier_w(1, wide_e, std::vector<size_t>{block}, mem_w, 4u * block,
                                      [&](int, int e, char * dst) { std::memcpy(dst, packed[size_t(e % experts)].data(), block); }, 2);
                tier_w.set_frequency_admission(true);
                tier_w.ensure(0, {0, 1, 2, 3}, [] {});
                tier_w.unpin_all();
                tier_w.complete(tier_w.mark() + 1);
                for (int e = 0; e < 4; ++e) tier_w.credit(0, e, 5);
                MixedExpertCache cw(1, wide_e, hidden, ff, 32, size_t(256) << 20, wpayload, nullptr);
                cudaStream_t msw; check(cudaStreamCreateWithFlags(&msw, cudaStreamNonBlocking));
                cw.set_host_tier(&tier_w, /*prefetch=*/false, /*copy_back=*/false, /*scan_bypass=*/true, /*decode_exclusive=*/true);
                cw.set_miss_stream(msw);
                std::vector<int> w32;
                for (int e = 4; e < 36; ++e) w32.push_back(e);  // 32 uncached misses (> kMaxHotStream=24)
                const uint64_t ev_w0 = tier_w.index_stats().evictions;
                (void) cw.prepare_prefill_lot(0, w32, /*temporary_slots=*/0, /*protect_scan=*/false, /*hot_stream_cap=*/32);
                cw.wait_misses();
                check(cudaDeviceSynchronize());
                require(tier_w.index_stats().evictions == ev_w0 && tier_w.peek(0, 0) >= 0 && tier_w.peek(0, 3) >= 0,
                        "wide top-K short prefill (hot_stream_cap=32) streams without evicting warm HostTier residents");
                cw.set_miss_stream(nullptr);
                check(cudaStreamDestroy(msw));
                check(cudaFreeHost(mem_w));
            }
            cache.set_miss_stream(nullptr);
            check(cudaStreamDestroy(ms));
        }
        check(cudaFreeHost(mem2));
    }
    // Non-partial scan_guard mode (scan_bypass=true, decode_exclusive=false, copy_back=false):
    // prefill hot lots stream without evicting warm non-VRAM HostTier residents and release any
    // VRAM-duplicate HostTier blocks, while decode evictions emit zero D2H demotes.
    if (scan_bypass && !decode_exclusive && !copy_back) {
        char * mem3 = nullptr;
        check(cudaMallocHost(reinterpret_cast<void **>(&mem3), 4u * block));
        HostExpertTier tier3(1, experts, std::vector<size_t>{block}, mem3, 4u * block,
                             [&](int, int e, char * dst) { std::memcpy(dst, packed[size_t(e)].data(), block); }, 2);
        tier3.set_frequency_admission(true);
        tier3.ensure(0, {0, 1, 2, 3}, [] {});
        tier3.unpin_all();
        tier3.complete(tier3.mark() + 1);
        for (int e = 0; e < 4; ++e) tier3.credit(0, e, 4);
        {
            MixedExpertCache cache(1, experts, hidden, ff, 4, size_t(256) << 20, payload, nullptr);
            cudaStream_t ms; check(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking));
            cache.set_host_tier(&tier3, /*prefetch=*/false, /*copy_back=*/false, /*scan_bypass=*/true,
                                /*decode_exclusive=*/false);
            cache.set_miss_stream(ms);
            require(cache.scan_bypass() && !cache.decode_exclusive(), "scan-guard inclusive decode flags");
            // 1) Hot prefill lot with 4 uncached experts streams without evicting {0..3} from HostTier.
            const uint64_t ev0 = tier3.index_stats().evictions;
            (void) cache.prepare_prefill_lot(0, {4, 5, 6, 7}, 0, /*protect_scan=*/false);
            cache.wait_misses();
            check(cudaDeviceSynchronize());
            require(tier3.index_stats().evictions == ev0 && tier3.peek(0, 0) >= 0 && tier3.peek(0, 3) >= 0,
                    "scan_guard inclusive decode: hot prefill lot streams without evicting warm HostTier residents");
            // 2) Hot prefill lot hitting HostTier residents {0, 1} releases their HostTier duplicates for next prefill
            //    on discrete PCIe GPUs (host-coherent GPUs take the direct-copy path without HostTier release).
            int dev = 0, coherent = 0; check(cudaGetDevice(&dev));
            if (cudaDeviceGetAttribute(&coherent, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) != cudaSuccess) coherent = 0;
            const uint64_t rel0 = tier3.index_stats().released;
            (void) cache.prepare_prefill_lot(0, {0, 1, 4, 5}, 0, /*protect_scan=*/false);
            cache.wait_misses();
            check(cudaDeviceSynchronize());
            if (!coherent) {
                require(tier3.index_stats().released >= rel0 + 2,
                        "scan_guard inclusive decode: hot prefill lot releases VRAM-duplicate HostTier blocks");
            }
            // 3) Decode promotion/eviction (prefill_lot=false) emits zero D2H demotes, leaves released unchanged,
            //    and restores evicted VRAM residents ({0, 1}) in HostTier so their sole cached copy is no longer
            //    reclaimable as a released duplicate by a later low-frequency admission.
            const uint64_t dem0 = tier3.stats().demotes;
            const uint64_t rel_dec0 = tier3.index_stats().released;
            (void) cache.prepare(0, {2, 3, 4, 5});  // {4,5} VRAM hits, {2,3} HostTier hits -> evicts {0,1} from VRAM
            cache.wait_misses();
            check(cudaDeviceSynchronize());
            tier3.complete(tier3.mark() + 1);
            require(tier3.stats().demotes == dem0 && tier3.index_stats().released == rel_dec0,
                    "scan_guard inclusive decode: decode emits 0 D2H demotes and 0 HostTier releases");
            // Now {0, 1} are evicted from VRAM and were warm (freq>=4); a 1-shot cold CPU-lane miss must NOT
            // reclaim {0, 1} as stale released duplicates!
            {
                const uint64_t ev_before = tier3.index_stats().evictions;
                HostExpertTier::CpuLaneFetch fc{};
                cache.begin_cpu_lane_fetch(0, {11}, fc);
                cache.finish_cpu_lane_fetch(fc);
                cache.release_host_tier_pins();
                require(tier3.index_stats().evictions == ev_before && tier3.peek(0, 0) >= 0 && tier3.peek(0, 1) >= 0,
                        "scan_guard inclusive decode: VRAM eviction restores released HostTier copy to MRU");
            }
            cache.set_miss_stream(nullptr);
            check(cudaStreamDestroy(ms));
        }
        check(cudaFreeHost(mem3));
    }
    check(cudaFreeHost(mem));
}

static void run_cpu_lane_api() {
    const int layers = 1, experts = 12, hidden = 2048, ff = 768, slots = 4, tier_blocks = 8;
    const uint32_t type = 21;  // IQ3_S
    uint64_t qk = 0, qb = 0; require(gguf_block_layout(type, qk, qb), "cpu_lane IQ3_S layout");
    std::mt19937 rng(73);
    std::vector<std::array<std::vector<char>, 3>> raw(static_cast<size_t>(experts));
    for (auto & r : raw) for (int p = 0; p < 3; ++p) {
        r[size_t(p)].resize(size_t(hidden) * ff / qk * qb);
        for (auto & b : r[size_t(p)]) b = char(rng() & 255);
        for (size_t o = 0; o < r[size_t(p)].size(); o += qb) { const auto s = __float2half_rn(0.01f); std::memcpy(r[size_t(p)].data() + o, &s, 2); }
    }
    auto payload = [&](int, int e) {
        std::array<ExpertPayload, 3> pl;
        for (int p = 0; p < 3; ++p) pl[size_t(p)] = {type, {raw[size_t(e)][size_t(p)].data(), raw[size_t(e)][size_t(p)].size()}};
        return pl;
    };
    std::vector<std::vector<char>> packed(static_cast<size_t>(experts));
    for (int e = 0; e < experts; ++e)
        for (const auto & part : repack_expert(payload(0, e), hidden, ff, false))
            packed[size_t(e)].insert(packed[size_t(e)].end(), part.begin(), part.end());
    const size_t block = packed[0].size();
    char * mem = nullptr; check(cudaMallocHost(reinterpret_cast<void **>(&mem), size_t(tier_blocks) * block));
    HostExpertTier tier(layers, experts, std::vector<size_t>{block}, mem, size_t(tier_blocks) * block,
                        [&](int, int e, char * dst) { std::memcpy(dst, packed[size_t(e)].data(), block); }, 2);
    {
        MixedExpertCache cache(layers, experts, hidden, ff, slots, size_t(256) << 20, payload, nullptr);
        cudaStream_t ms; check(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking));
        cache.set_host_tier(&tier, /*prefetch=*/false, /*copy_back=*/false, /*scan_bypass=*/false);
        cache.set_adaptive_heat(true);
        cache.set_miss_stream(ms);
        // 1) Partially fill bank with 2 of 4 slots: empty slots promote without eviction.
        (void) cache.prepare(0, {0, 1});
        cache.wait_misses();
        const auto p_empty = cache.plan_cpu_lane_promotions(0, {2, 3, 4}, 1, false, true, 1);
        require(p_empty.size() == 2 && p_empty[0] == 2 && p_empty[1] == 3, "cpu_lane: fills empty bank slots first");
        (void) cache.prepare(0, {0, 1, 2, 3});
        cache.wait_misses();
        const auto ev_before = cache.stats().evictions;
        // 2) Full bank: single cold miss does not promote or evict VRAM.
        const auto p_cold = cache.plan_cpu_lane_promotions(0, {5}, 1, false, true, 1);
        require(p_cold.empty(), "cpu_lane: first cold miss stays on CPU without VRAM eviction");
        require(cache.stats().evictions == ev_before, "cpu_lane: zero VRAM evictions for cold miss");
        // 3) begin_cpu_lane_fetch + finish_cpu_lane_fetch pins and returns exact packed expert bytes.
        HostExpertTier::CpuLaneFetch f_hit{};
        cache.begin_cpu_lane_fetch(0, {5, 6}, f_hit);
        cache.finish_cpu_lane_fetch(f_hit);
        require(f_hit.ptrs.size() == 2 && f_hit.ptrs[0] && f_hit.ptrs[1], "cpu_lane: cpu_lane_fetch returns valid pointers");
        require(std::memcmp(f_hit.ptrs[0], packed[5].data(), block) == 0 && std::memcmp(f_hit.ptrs[1], packed[6].data(), block) == 0,
                "cpu_lane: acquired HostExpertTier bytes match exact packed experts");
        cache.release_host_tier_pins();
        // 3b) Overlapping begin_cpu_lane_fetch on an active fetch (same or second handle) throws without unpinning or corrupting it.
        {
            HostExpertTier::CpuLaneFetch active{}, other{};
            cache.begin_cpu_lane_fetch(0, {9, 10}, active);
            bool threw_same = false, threw_other = false, threw_replace = false;
            try { cache.begin_cpu_lane_fetch(0, {5}, active); } catch (const std::logic_error &) { threw_same = true; }
            try { cache.begin_cpu_lane_fetch(0, {5, 6, 7}, other); } catch (const std::logic_error &) { threw_other = true; }
            try { cache.set_host_tier(nullptr, false, false, false, false); } catch (const std::logic_error &) { threw_replace = true; }
            require(threw_same && threw_other && threw_replace && tier.cpu_lane_fetch_active(),
                    "cpu_lane: overlapping fetch and mid-fetch tier replacement throw safely");
            cache.abort_cpu_lane_fetch(other);  // must not disturb active fetch or its pins
            cache.finish_cpu_lane_fetch(active);
            require(active.ptrs.size() == 2 && active.ptrs[0] && active.ptrs[1] &&
                    std::memcmp(active.ptrs[0], packed[9].data(), block) == 0 &&
                    std::memcmp(active.ptrs[1], packed[10].data(), block) == 0,
                    "cpu_lane: active fetch survives rejected overlap with exact bytes");
            cache.release_host_tier_pins();
        }
        // 4) Deferred verify heat: rejected draft does not trigger promotion.
        const auto p_def = cache.plan_cpu_lane_promotions(0, {7}, 4, /*defer_heat=*/true, true, 1);
        require(p_def.empty(), "cpu_lane: deferred verify miss stays on CPU");
        cache.commit_verify_heat(0, nullptr, 0, 0);
        // 5) Repeated committed hits on expert 8 eventually beat coldest resident and trigger 1 promotion.
        bool promoted_hot = false;
        for (int step = 0; step < 30 && !promoted_hot; ++step) {
            (void) cache.prepare(0, {0, 1, 2});  // keep 0,1,2 hot; let slot 3 cool down
            const auto p_try = cache.plan_cpu_lane_promotions(0, {8}, 1, false, true, 1);
            if (!p_try.empty()) {
                require(p_try.size() == 1 && p_try[0] == 8, "cpu_lane: promotes strictly hotter expert");
                promoted_hot = true;
            }
        }
        int dev = 0, coherent = 0; check(cudaGetDevice(&dev));
        if (cudaDeviceGetAttribute(&coherent, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) != cudaSuccess) coherent = 0;
        if (!coherent) require(promoted_hot, "cpu_lane: repeated hot miss eventually promotes into full bank");
        cache.set_miss_stream(nullptr);
        check(cudaStreamDestroy(ms));
    }
    check(cudaFreeHost(mem));
}

static void run_transient_scratch() {
    // 2 layers with DIFFERENT weight types (IQ3_S vs Q4_K -> different piece sizes & strides) sharing one
    // 4-slot (2x2 ping-pong) transient scratch buffer: verify bit-exact GPU matvec parity & zero bank evictions.
    const int layers = 2, experts = 12, slots = 4, hidden = 256, ff = 256;
    const uint32_t types[2] = {GGML_IQ3_S, GGML_Q4_K};
    std::mt19937 rng(99);
    std::vector<std::vector<std::array<std::vector<char>, 3>>> raw(2);
    std::vector<std::vector<std::vector<char>>> packed(2);
    std::vector<size_t> block_b(2, 0);
    for (int l = 0; l < 2; ++l) {
        uint64_t qk = 0, qb = 0; require(gguf_block_layout(types[l], qk, qb), "scratch layout");
        raw[size_t(l)].resize(size_t(experts));
        packed[size_t(l)].resize(size_t(experts));
        for (int e = 0; e < experts; ++e) {
            for (int p = 0; p < 3; ++p) {
                auto & buf = raw[size_t(l)][size_t(e)][size_t(p)];
                buf.resize(size_t(hidden) * ff / qk * qb);
                for (auto & b : buf) b = char(rng() & 255);
                for (size_t o = 0; o < buf.size(); o += qb) {
                    const auto s = __float2half_rn(0.01f);
                    std::memcpy(buf.data() + o, &s, 2);
                }
            }
            std::array<ExpertPayload, 3> pl;
            for (int p = 0; p < 3; ++p)
                pl[size_t(p)] = {types[l], {raw[size_t(l)][size_t(e)][size_t(p)].data(), raw[size_t(l)][size_t(e)][size_t(p)].size()}};
            for (const auto & part : repack_expert(pl, hidden, ff, false))
                packed[size_t(l)][size_t(e)].insert(packed[size_t(l)][size_t(e)].end(), part.begin(), part.end());
        }
        block_b[size_t(l)] = packed[size_t(l)][0].size();
    }
    auto payload = [&](int l, int e) {
        std::array<ExpertPayload, 3> pl;
        for (int p = 0; p < 3; ++p)
            pl[size_t(p)] = {types[l], {raw[size_t(l)][size_t(e)][size_t(p)].data(), raw[size_t(l)][size_t(e)][size_t(p)].size()}};
        return pl;
    };
    const size_t max_blk = std::max(block_b[0], block_b[1]);
    const size_t tier_mem_b = size_t(experts) * (block_b[0] + block_b[1]) + max_blk * 4;
    char * mem = nullptr; check(cudaMallocHost(reinterpret_cast<void **>(&mem), tier_mem_b));
    HostExpertTier tier(layers, experts, block_b, mem, tier_mem_b,
                        [&](int l, int e, char * dst) { std::memcpy(dst, packed[size_t(l)][size_t(e)].data(), block_b[size_t(l)]); }, 2);
    __half * dx = nullptr; __nv_bfloat16 * dy_ref = nullptr; __nv_bfloat16 * dy_scr = nullptr;
    int * dids = nullptr;
    check(cudaMalloc(reinterpret_cast<void **>(&dx), size_t(hidden) * sizeof(__half)));
    check(cudaMalloc(reinterpret_cast<void **>(&dy_ref), size_t(experts) * ff * sizeof(__nv_bfloat16)));
    check(cudaMalloc(reinterpret_cast<void **>(&dy_scr), size_t(experts) * ff * sizeof(__nv_bfloat16)));
    check(cudaMalloc(reinterpret_cast<void **>(&dids), size_t(experts) * sizeof(int)));
    std::vector<__half> hx(static_cast<size_t>(hidden));
    for (int i = 0; i < hidden; ++i) hx[size_t(i)] = __float2half_rn(0.01f * float((i % 19) - 9));
    check(cudaMemcpy(dx, hx.data(), size_t(hidden) * sizeof(__half), cudaMemcpyHostToDevice));
    {
        // Reference full-bank cache to capture ground-truth gate projection for experts 4..11 on both layers.
        MixedExpertCache ref_cache(layers, experts, hidden, ff, experts, size_t(256) << 20, payload, nullptr);
        std::vector<std::vector<uint16_t>> ref_y(2, std::vector<uint16_t>(size_t(experts) * ff));
        for (int l = 0; l < 2; ++l) {
            std::vector<int> all_ids(static_cast<size_t>(experts));
            for (int e = 0; e < experts; ++e) all_ids[size_t(e)] = e;
            const auto sl = ref_cache.prepare(l, all_ids);
            ref_cache.wait_misses();
            check(cudaMemcpy(dids, sl.data(), size_t(experts) * sizeof(int), cudaMemcpyHostToDevice));
            const auto g = ref_cache.gate();
            g.fmt->expert_matvec(g, dx, dy_ref, ff, dids, 1, experts, false, nullptr);
            check(cudaDeviceSynchronize());
            check(cudaMemcpy(ref_y[size_t(l)].data(), dy_ref, size_t(experts) * ff * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        }

        // Bounded 4-slot bank + 4-slot (2x2 ping-pong) transient scratch on split miss_stream.
        MixedExpertCache cache(layers, experts, hidden, ff, slots, size_t(256) << 20, payload, nullptr);
        cudaStream_t ms; check(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking));
        cache.set_host_tier(&tier, /*prefetch=*/false, /*copy_back=*/false, /*scan_bypass=*/true);
        cache.set_miss_stream(ms);
        const size_t scr_b = cache.init_transient_scratch(4, max_blk);
        require(scr_b > 0 && cache.transient_scratch_slots() == 4, "scratch: initialized 4 slots");
        for (int l = 0; l < 2; ++l) {
            (void) cache.prepare(l, {0, 1, 2, 3});
            cache.wait_misses();
        }
        const uint64_t ev_before = cache.stats().evictions;

        // Preload experts 4..11 into HostTier RAM, then execute 4 ping-pong waves on layer 0 + 4 waves on layer 1.
        std::vector<int> cold_ids = {4, 5, 6, 7, 8, 9, 10, 11};
        for (int l = 0; l < 2; ++l) {
            HostExpertTier::CpuLaneFetch f_cold{};
            cache.begin_cpu_lane_fetch(l, cold_ids, f_cold);
            cache.finish_cpu_lane_fetch(f_cold);
            const auto & ptrs = f_cold.ptrs;
            // Null pointer check must throw before mutating transient scratch layout state (L1.2).
            if (l == 0) {
                bool null_threw = false;
                try { (void) cache.stage_transient_scratch(l, {cold_ids[0]}, {nullptr}, 0); }
                catch (const std::invalid_argument &) { null_threw = true; }
                require(null_threw, "scratch: null block pointer rejected before layout mutation");
            }
            for (size_t w = 0; w < 4; ++w) {
                const int grp = int(w & 1u);
                const std::vector<int> we = {cold_ids[2 * w], cold_ids[2 * w + 1]};
                const std::vector<const char *> wp = {ptrs[2 * w], ptrs[2 * w + 1]};
                const auto tb = cache.stage_transient_scratch(l, we, wp, grp);
                cache.wait_transient_scratch(grp);
                const int hslots[2] = {tb.slot_base, tb.slot_base + 1};
                check(cudaMemcpyAsync(dids + 2 * w, hslots, 2 * sizeof(int), cudaMemcpyHostToDevice, nullptr));
                tb.gate.fmt->expert_matvec(tb.gate, dx, dy_scr + (4 + 2 * w) * size_t(ff), ff, dids + 2 * w, 1, 2, false, nullptr);
                cache.release_transient_scratch(grp);
            }
            cache.release_host_tier_pins();
            check(cudaDeviceSynchronize());
            std::vector<uint16_t> got(size_t(experts) * ff);
            check(cudaMemcpy(got.data(), dy_scr, size_t(experts) * ff * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            for (int e = 4; e < experts; ++e) {
                require(std::memcmp(got.data() + size_t(e) * ff, ref_y[size_t(l)].data() + size_t(e) * ff,
                                    size_t(ff) * sizeof(uint16_t)) == 0,
                        "scratch: bit-exact projection for layer " + std::to_string(l) + " expert " + std::to_string(e));
            }
        }
        // Aborted staged wave regression (#265.3): stage group 0 on ext-pinned HostTier blocks, skip compute,
        // wait + release group 0 before unpinning ext blocks, then immediately reuse group 0 for different experts.
        {
            std::vector<const char *> ext_ptrs;
            std::vector<int> ext_blks;
            cache.pin_host_tier_ram_hits_ext(0, {4, 5}, ext_ptrs, ext_blks);
            require(ext_ptrs.size() == 2 && ext_ptrs[0] && ext_ptrs[1] && ext_blks.size() == 2,
                    "scratch abort: pinned {4, 5} from HostTier");
            (void) cache.stage_transient_scratch(0, {4, 5}, ext_ptrs, 0);
            // Simulate fallback (!did_res_first): wait + release staged group 0 before dropping HostTier pins.
            cache.wait_transient_scratch(0);
            cache.release_transient_scratch(0);
            cache.unpin_host_tier_ext(0, ext_blks);

            // Immediately re-stage group 0 with {6, 7} and verify bit-exact GPU matvec output.
            std::vector<const char *> next_ptrs;
            std::vector<int> next_blks;
            cache.pin_host_tier_ram_hits_ext(0, {6, 7}, next_ptrs, next_blks);
            require(next_ptrs.size() == 2 && next_ptrs[0] && next_ptrs[1], "scratch abort: pinned {6, 7}");
            const auto tb = cache.stage_transient_scratch(0, {6, 7}, next_ptrs, 0);
            cache.wait_transient_scratch(0);
            const int hslots[2] = {tb.slot_base, tb.slot_base + 1};
            check(cudaMemcpyAsync(dids, hslots, 2 * sizeof(int), cudaMemcpyHostToDevice, nullptr));
            tb.gate.fmt->expert_matvec(tb.gate, dx, dy_scr, ff, dids, 1, 2, false, nullptr);
            cache.release_transient_scratch(0);
            cache.unpin_host_tier_ext(0, next_blks);
            check(cudaDeviceSynchronize());
            std::vector<uint16_t> got2(size_t(2) * ff);
            check(cudaMemcpy(got2.data(), dy_scr, size_t(2) * ff * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            require(std::memcmp(got2.data(), ref_y[0].data() + size_t(6) * ff, size_t(ff) * sizeof(uint16_t)) == 0 &&
                    std::memcmp(got2.data() + ff, ref_y[0].data() + size_t(7) * ff, size_t(ff) * sizeof(uint16_t)) == 0,
                    "scratch abort: group 0 reuse after aborted wave is bit-exact");
        }
        require(cache.stats().evictions == ev_before, "scratch: zero VRAM bank evictions across 8 ping-pong waves");
        cache.set_miss_stream(nullptr);

        // External borrowed transient scratch (attach -> stage/compute bit-exact -> detach -> caller cudaFree).
        {
            MixedExpertCache ext_cache(layers, experts, hidden, ff, slots, size_t(256) << 20, payload, nullptr);
            ext_cache.set_host_tier(&tier, /*prefetch=*/false, /*copy_back=*/false, /*scan_bypass=*/true);
            ext_cache.set_miss_stream(ms);
            (void) ext_cache.prepare(0, {0, 1, 2, 3});
            ext_cache.wait_misses();
            void * ext_dev = nullptr;
            const size_t ext_bytes = 4u * max_blk + 6u * (size_t(65536) + 256u);
            check(cudaMalloc(&ext_dev, ext_bytes));
            ext_cache.attach_external_transient_scratch(ext_dev, ext_bytes, 4);
            require(ext_cache.transient_scratch_slots() == 4,
                    "ext_scratch: attached 4 borrowed slots");
            std::vector<const char *> ext_ptrs;
            std::vector<int> ext_blks;
            ext_cache.pin_host_tier_ram_hits_ext(0, {4, 5}, ext_ptrs, ext_blks);
            require(ext_ptrs.size() == 2 && ext_ptrs[0] && ext_ptrs[1], "ext_scratch: pinned {4, 5}");
            const auto tb = ext_cache.stage_transient_scratch(0, {4, 5}, ext_ptrs, 0);
            ext_cache.wait_transient_scratch(0);
            const int hslots[2] = {tb.slot_base, tb.slot_base + 1};
            check(cudaMemcpyAsync(dids, hslots, 2 * sizeof(int), cudaMemcpyHostToDevice, nullptr));
            tb.gate.fmt->expert_matvec(tb.gate, dx, dy_scr, ff, dids, 1, 2, false, nullptr);
            ext_cache.release_transient_scratch(0);
            ext_cache.unpin_host_tier_ext(0, ext_blks);
            check(cudaDeviceSynchronize());
            std::vector<uint16_t> got_ext(size_t(2) * ff);
            check(cudaMemcpy(got_ext.data(), dy_scr, size_t(2) * ff * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            require(std::memcmp(got_ext.data(), ref_y[0].data() + size_t(4) * ff, size_t(ff) * sizeof(uint16_t)) == 0 &&
                    std::memcmp(got_ext.data() + ff, ref_y[0].data() + size_t(5) * ff, size_t(ff) * sizeof(uint16_t)) == 0,
                    "ext_scratch: borrowed transient scratch output matches reference bitwise");
            ext_cache.detach_external_transient_scratch();
            require(ext_cache.transient_scratch_slots() == 0, "ext_scratch: detached cleanly");
            ext_cache.set_miss_stream(nullptr);
            check(cudaFree(ext_dev));
        }

        // Probed saved-layout transient scratch (0 VRAM bank, 0 disk reads) + released/borrowed bank fallback:
        // verifies stage_transient_scratch() works on cold probed-only layers and after release_bank().
        {
            MixedExpertCache pcache(layers, experts, hidden, ff, slots, size_t(256) << 20, payload, nullptr);
            pcache.set_host_tier(&tier, /*prefetch=*/false, /*copy_back=*/false, /*scan_bypass=*/true);
            pcache.set_miss_stream(ms);
            const size_t pscr_b = pcache.init_transient_scratch(4, max_blk);
            require(pscr_b > 0 && pcache.transient_scratch_slots() == 4, "probed_scratch: initialized 4 slots");

            // Invalid arguments rejected cleanly.
            for (int bad_l : {-1, layers}) {
                bool threw = false;
                try { (void) pcache.probe_layer_layout(bad_l, {types[0], types[0], types[0]}, {1024, 1024, 1024}); }
                catch (const std::out_of_range &) { threw = true; }
                require(threw, "probed_scratch: out-of-range layer throws std::out_of_range");
            }
            require(!pcache.probe_layer_layout(0, {types[0], types[0], types[0]}, {0, 0, 0}),
                    "probed_scratch: zero raw bytes rejected");

            for (int l = 0; l < 2; ++l) {
                const auto & r0 = raw[size_t(l)][0];
                const std::array<uint32_t, 3> lt = {types[l], types[l], types[l]};
                const std::array<size_t, 3> lb = {r0[0].size(), r0[1].size(), r0[2].size()};
                require(pcache.probe_layer_layout(l, lt, lb),
                        "probed_scratch: probe_layer_layout succeeded for layer " + std::to_string(l));
                require(pcache.has_layout(l) && !pcache.bank_ready(l) && pcache.bank_bytes(l) == 0,
                        "probed_scratch: probed layer has layout with zero VRAM allocated");
            }
            require(pcache.stats().misses == 0 && pcache.stats().hits == 0,
                    "probed_scratch: probe_layer_layout performs zero bank misses/hits");

            auto verify_scratch = [&](int l, int e0, int e1, int grp, const std::string & tag) {
                std::vector<const char *> ptrs;
                std::vector<int> blks;
                pcache.pin_host_tier_ram_hits_ext(l, {e0, e1}, ptrs, blks);
                require(ptrs.size() == 2 && ptrs[0] && ptrs[1], tag + ": pinned experts");
                const auto tb = pcache.stage_transient_scratch(l, {e0, e1}, ptrs, grp);
                pcache.wait_transient_scratch(grp);
                const int hslots[2] = {tb.slot_base, tb.slot_base + 1};
                check(cudaMemcpyAsync(dids, hslots, 2 * sizeof(int), cudaMemcpyHostToDevice, nullptr));
                tb.gate.fmt->expert_matvec(tb.gate, dx, dy_scr, ff, dids, 1, 2, false, nullptr);
                pcache.release_transient_scratch(grp);
                pcache.unpin_host_tier_ext(l, blks);
                check(cudaDeviceSynchronize());
                require(!pcache.bank_ready(l) && pcache.bank_bytes(l) == 0, tag + ": VRAM bank stays unallocated");
                std::vector<uint16_t> got(size_t(2) * ff);
                check(cudaMemcpy(got.data(), dy_scr, size_t(2) * ff * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                require(std::memcmp(got.data(), ref_y[size_t(l)].data() + size_t(e0) * ff, size_t(ff) * sizeof(uint16_t)) == 0 &&
                        std::memcmp(got.data() + ff, ref_y[size_t(l)].data() + size_t(e1) * ff, size_t(ff) * sizeof(uint16_t)) == 0,
                        tag + ": projection is bit-exact");
            };

            // Stage and compute on BOTH cold probed-only layers (still zero VRAM banks built).
            for (int l = 0; l < 2; ++l)
                verify_scratch(l, 4, 5, l & 1, "probed_scratch cold layer " + std::to_string(l));

            // Build layer 0's real VRAM bank after probe_layer_layout(), verify its matvec parity,
            // then release it (simulating a borrowed layer) and verify scratch fallback stays bit-exact.
            const auto prep = pcache.prepare(0, {0, 1, 2, 3});
            pcache.wait_misses();
            check(cudaDeviceSynchronize());
            require(pcache.bank_ready(0) && pcache.bank_bytes(0) > 0, "probed_scratch: built layer 0 bank");
            {
                const int bslots[2] = {prep[0], prep[1]};
                check(cudaMemcpyAsync(dids, bslots, 2 * sizeof(int), cudaMemcpyHostToDevice, nullptr));
                pcache.gate().fmt->expert_matvec(pcache.gate(), dx, dy_scr, ff, dids, 1, 2, false, nullptr);
                check(cudaDeviceSynchronize());
                std::vector<uint16_t> got_real(size_t(2) * ff);
                check(cudaMemcpy(got_real.data(), dy_scr, size_t(2) * ff * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                require(std::memcmp(got_real.data(), ref_y[0].data(), size_t(2) * ff * sizeof(uint16_t)) == 0,
                        "probed_scratch: post-probe prepare() real VRAM bank matvec is bit-exact");
            }
            pcache.release_bank(0);
            require(!pcache.bank_ready(0) && pcache.has_layout(0), "probed_scratch: released bank retains saved layout");
            verify_scratch(0, 6, 7, 0, "probed_scratch released layer 0");
            pcache.set_miss_stream(nullptr);
        }
        check(cudaStreamDestroy(ms));
    }
    check(cudaFree(dids)); check(cudaFree(dy_scr)); check(cudaFree(dy_ref)); check(cudaFree(dx));
    check(cudaFreeHost(mem));
}

static void run_promote_async() {
    int dev = 0, coherent = 0; check(cudaGetDevice(&dev));
    if (cudaDeviceGetAttribute(&coherent, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) != cudaSuccess) coherent = 0;
    if (coherent) return;  // async drip promotion targets discrete PCIe GPUs
    const int layers = 1, experts = 14, slots = 4, hidden = 256, ff = 256;
    uint64_t qk = 0, qb = 0; require(gguf_block_layout(GGML_IQ3_S, qk, qb), "promote_async layout");
    std::mt19937 rng(777);
    std::vector<std::array<std::vector<char>, 3>> raw(static_cast<size_t>(experts));
    std::vector<std::vector<char>> packed(static_cast<size_t>(experts));
    for (int e = 0; e < experts; ++e) {
        for (int p = 0; p < 3; ++p) {
            raw[size_t(e)][size_t(p)].resize(size_t(hidden) * ff / qk * qb);
            for (auto & b : raw[size_t(e)][size_t(p)]) b = char(rng() & 255);
            for (size_t o = 0; o < raw[size_t(e)][size_t(p)].size(); o += qb) {
                const auto s = __float2half_rn(0.01f);
                std::memcpy(raw[size_t(e)][size_t(p)].data() + o, &s, 2);
            }
        }
        std::array<ExpertPayload, 3> pl;
        for (int p = 0; p < 3; ++p)
            pl[size_t(p)] = {GGML_IQ3_S, {raw[size_t(e)][size_t(p)].data(), raw[size_t(e)][size_t(p)].size()}};
        for (const auto & part : repack_expert(pl, hidden, ff, false))
            packed[size_t(e)].insert(packed[size_t(e)].end(), part.begin(), part.end());
    }
    const size_t block = packed[0].size();
    auto payload = [&](int, int e) {
        std::array<ExpertPayload, 3> pl;
        for (int p = 0; p < 3; ++p)
            pl[size_t(p)] = {GGML_IQ3_S, {raw[size_t(e)][size_t(p)].data(), raw[size_t(e)][size_t(p)].size()}};
        return pl;
    };
    // Use elastic chunks (2 chunks of 5 blocks each) so we can verify immediate detach() after promote_async D2H demotion.
    const size_t chunk_b = 5u * block;
    char * c0 = nullptr; char * c1 = nullptr;
    check(cudaMallocHost(reinterpret_cast<void **>(&c0), chunk_b));
    check(cudaMallocHost(reinterpret_cast<void **>(&c1), chunk_b));
    HostExpertTier tier(layers, experts, std::vector<size_t>(1, block), nullptr, 0,
                        [&](int, int e, char * dst) { std::memcpy(dst, packed[size_t(e)].data(), block); },
                        2, chunk_b, 2);
    tier.attach(0, c0);
    tier.attach(1, c1);
    __half * dx = nullptr; __nv_bfloat16 * dy_ref = nullptr; __nv_bfloat16 * dy_got = nullptr;
    int * dids = nullptr;
    check(cudaMalloc(reinterpret_cast<void **>(&dx), size_t(hidden) * sizeof(__half)));
    check(cudaMalloc(reinterpret_cast<void **>(&dy_ref), size_t(ff) * sizeof(__nv_bfloat16)));
    check(cudaMalloc(reinterpret_cast<void **>(&dy_got), size_t(ff) * sizeof(__nv_bfloat16)));
    check(cudaMalloc(reinterpret_cast<void **>(&dids), sizeof(int)));
    std::vector<__half> hx(static_cast<size_t>(hidden));
    for (int i = 0; i < hidden; ++i) hx[size_t(i)] = __float2half_rn(0.01f * float((i % 13) - 6));
    check(cudaMemcpy(dx, hx.data(), size_t(hidden) * sizeof(__half), cudaMemcpyHostToDevice));

    std::vector<uint16_t> ref_out(static_cast<size_t>(ff));
    {
        MixedExpertCache ref(layers, experts, hidden, ff, experts, size_t(128) << 20, payload, nullptr);
        const auto sl = ref.prepare(0, {8}); ref.wait_misses();
        check(cudaMemcpy(dids, sl.data(), sizeof(int), cudaMemcpyHostToDevice));
        const auto g = ref.gate();
        g.fmt->expert_matvec(g, dx, dy_ref, ff, dids, 1, 1, false, nullptr);
        check(cudaDeviceSynchronize());
        check(cudaMemcpy(ref_out.data(), dy_ref, size_t(ff) * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    }
    {
        MixedExpertCache cache(layers, experts, hidden, ff, slots, size_t(128) << 20, payload, nullptr);
        cudaStream_t ms; check(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking));
        cache.set_host_tier(&tier, /*prefetch=*/false, /*copy_back=*/false, /*scan_bypass=*/true, /*decode_exclusive=*/true);
        cache.set_adaptive_heat(true);
        cache.set_miss_stream(ms);
        (void) cache.prepare(0, {0, 1, 2, 3});
        cache.wait_misses();
        // Preload expert 8 into HostTier RAM so require_in_tier allows async promotion.
        {
            HostExpertTier::CpuLaneFetch f8{};
            cache.begin_cpu_lane_fetch(0, {8}, f8);
            cache.finish_cpu_lane_fetch(f8);
            cache.release_host_tier_pins();
        }

        std::vector<int> async_prom;
        bool got_async = false;
        for (int step = 0; step < 30 && !got_async; ++step) {
            (void) cache.prepare(0, {0, 1, 2});  // keep 0,1,2 hot; let 3 cool
            const auto eager = cache.plan_cpu_lane_promotions(0, {8}, 1, false, true, 1, true, &async_prom);
            require(eager.empty(), "promote_async: full bank routes hot candidate to async_prom, not eager");
            if (!async_prom.empty()) got_async = true;
        }
        require(got_async && async_prom.size() == 1 && async_prom[0] == 8,
                "promote_async: selected hot RAM-resident expert 8");
        const auto before_res = cache.resident_experts(0);
        const int issued = cache.promote_async(0, async_prom, false);
        require(issued == 1, "promote_async: issued 1 background promotion");
        require(cache.resident(0, 8), "promote_async: expert 8 now resident in VRAM bank");
        int evicted_id = -1;
        for (int id : before_res) if (!cache.resident(0, id)) { evicted_id = id; break; }
        require(evicted_id >= 0, "promote_async: evicted one cold resident");

        // Immediately fetch evicted_id on CPU lane: must synchronize D2H and return exact demoted bytes.
        HostExpertTier::CpuLaneFetch fetch{};
        cache.begin_cpu_lane_fetch(0, {evicted_id}, fetch);
        cache.finish_cpu_lane_fetch(fetch);
        require(fetch.ptrs.size() == 1 && fetch.ptrs[0] != nullptr, "promote_async: evicted expert demoted to HostTier");
        require(std::memcmp(fetch.ptrs[0], packed[size_t(evicted_id)].data(), block) == 0,
                "promote_async: demoted expert bytes match exact packed reference");
        cache.release_host_tier_pins();

        // Immediately compute with promoted expert 8 on compute stream: prepare() waits on bank->ready.
        const auto sl = cache.prepare(0, {8});
        require(cache.last_missed().size() == 1 && cache.last_missed()[0] == 0,
                "promote_async: expert 8 is a VRAM hit on next prepare");
        check(cudaMemcpy(dids, sl.data(), sizeof(int), cudaMemcpyHostToDevice));
        const auto g = cache.gate();
        g.fmt->expert_matvec(g, dx, dy_got, ff, dids, 1, 1, false, nullptr);
        check(cudaDeviceSynchronize());
        std::vector<uint16_t> got_out(static_cast<size_t>(ff));
        check(cudaMemcpy(got_out.data(), dy_got, size_t(ff) * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        require(std::memcmp(got_out.data(), ref_out.data(), size_t(ff) * sizeof(uint16_t)) == 0,
                "promote_async: promoted expert GPU output matches reference bitwise");
        // Saturate tier_evs (> 128 events), evict VRAM-duplicate copies from the 10-block HostTier so the next
        // promote_async must execute a real D2H demotion, then drain and detach chunk 1 WITHOUT any intervening unpin.
        for (int s = 0; s < 140; ++s) {
            HostExpertTier::CpuLaneFetch f{};
            cache.begin_cpu_lane_fetch(0, {8}, f);
            cache.finish_cpu_lane_fetch(f);
            cache.release_host_tier_pins();
        }
        {
            // Fill the 10-block HostTier with non-VRAM experts {3..7, 9..13} so no VRAM resident remains in HostTier.
            HostExpertTier::CpuLaneFetch ffill{};
            cache.begin_cpu_lane_fetch(0, {3, 4, 5, 6, 7, 9, 10, 11, 12, 13}, ffill);
            cache.finish_cpu_lane_fetch(ffill);
            cache.release_host_tier_pins();
            check(cudaDeviceSynchronize());
            tier.complete(tier.mark() + 1);
        }
        const uint64_t demotes_before = cache.stats().demote_copies;
        const int issued2 = cache.promote_async(0, {9}, false);
        require(issued2 == 1, "promote_async: second promotion succeeds after saturating tier_evs");
        require(cache.stats().demote_copies > demotes_before,
                "promote_async: second promotion exercised a live D2H demotion");
        require(cache.quiesce_drip_noexcept(), "promote_async: quiesce_drip_noexcept succeeds");
        check(cudaDeviceSynchronize());
        tier.complete(tier.mark() + 1);
        char * detached = tier.detach(1);  // throws logic_error if promote_async leaked any ordinary pin
        require(detached == c1, "promote_async: immediate elastic detach succeeds with zero leaked pins");
        tier.attach(1, detached);

        // Sync prepare() D2H demotion on miss_stream followed immediately by begin_cpu_lane_fetch
        // must synchronize miss_done before CPU reads the demoted HostTier block.
        cache.set_host_tier(&tier, /*prefetch=*/false, /*copy_back=*/true, /*scan_bypass=*/false, /*decode_exclusive=*/false);
        const auto res_now = cache.resident_experts(0);
        int victim_cand = res_now.front();
        (void) cache.prepare(0, {4, 5, 6, 7});  // forces D2H demotion of res_now into HostTier on miss_stream
        {
            HostExpertTier::CpuLaneFetch f_dem{};
            cache.begin_cpu_lane_fetch(0, {victim_cand}, f_dem);
            cache.finish_cpu_lane_fetch(f_dem);
            require(f_dem.ptrs.size() == 1 && f_dem.ptrs[0] != nullptr, "demoted block readable immediately");
            require(std::memcmp(f_dem.ptrs[0], packed[size_t(victim_cand)].data(), block) == 0,
                    "miss_stream D2H demotion synchronized before CPU read");
            cache.release_host_tier_pins();
        }
        cache.set_miss_stream(nullptr);
        check(cudaStreamDestroy(ms));
    }
    // Empty bank slots > HostTier class capacity must cap eager promotions to available class blocks.
    {
        char * tiny = nullptr;
        check(cudaMallocHost(reinterpret_cast<void **>(&tiny), 2u * block));
        HostExpertTier tiny_tier(layers, experts, std::vector<size_t>(1, block), tiny, 2u * block,
                                 [&](int, int e, char * dst) { std::memcpy(dst, packed[size_t(e)].data(), block); }, 1);
        MixedExpertCache cache(layers, experts, hidden, ff, 6, size_t(128) << 20, payload, nullptr);
        cudaStream_t ms; check(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking));
        cache.set_host_tier(&tiny_tier, /*prefetch=*/false, /*copy_back=*/true, /*scan_bypass=*/false);
        cache.set_miss_stream(ms);
        (void) cache.prepare(0, {0});  // builds 6-slot bank with 5 empty slots
        cache.wait_misses();
        const auto prom = cache.plan_cpu_lane_promotions(0, {1, 2, 3, 4, 5}, 1, false, true, 1);
        require(prom.size() == 1, "empty-slot eager promotions capped by tiny HostTier capacity");
        cache.set_miss_stream(nullptr);
        check(cudaStreamDestroy(ms));
        check(cudaFreeHost(tiny));
    }
    check(cudaFree(dids)); check(cudaFree(dy_got)); check(cudaFree(dy_ref)); check(cudaFree(dx));
    check(cudaFreeHost(c0));
    check(cudaFreeHost(c1));
}

__global__ void delay_stream_k(unsigned long long cycles) {
    const unsigned long long t0 = clock64();
    while (clock64() - t0 < cycles) {}
}

static void run_promote_async_batch() {
    int dev = 0, coherent = 0; check(cudaGetDevice(&dev));
    if (cudaDeviceGetAttribute(&coherent, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) != cudaSuccess) coherent = 0;
    if (coherent) return;  // async drip promotion targets discrete PCIe GPUs
    const int layers = 3, experts = 12, slots = 4, hidden = 256, ff = 256;
    uint64_t qk = 0, qb = 0; require(gguf_block_layout(GGML_IQ3_S, qk, qb), "promote_async_batch layout");
    std::mt19937 rng(901);
    std::vector<std::array<std::vector<char>, 3>> raw(static_cast<size_t>(layers * experts));
    std::vector<std::vector<char>> packed(static_cast<size_t>(layers * experts));
    for (int l = 0; l < layers; ++l) {
        for (int e = 0; e < experts; ++e) {
            const size_t idx = size_t(l * experts + e);
            for (int p = 0; p < 3; ++p) {
                raw[idx][size_t(p)].resize(size_t(hidden) * ff / qk * qb);
                for (auto & b : raw[idx][size_t(p)]) b = char(rng() & 255);
                for (size_t o = 0; o < raw[idx][size_t(p)].size(); o += qb) {
                    const auto s = __float2half_rn(0.01f);
                    std::memcpy(raw[idx][size_t(p)].data() + o, &s, 2);
                }
            }
            std::array<ExpertPayload, 3> pl;
            for (int p = 0; p < 3; ++p)
                pl[size_t(p)] = {GGML_IQ3_S, {raw[idx][size_t(p)].data(), raw[idx][size_t(p)].size()}};
            for (const auto & part : repack_expert(pl, hidden, ff, false))
                packed[idx].insert(packed[idx].end(), part.begin(), part.end());
        }
    }
    const size_t block = packed[0].size();
    auto payload = [&](int l, int e) {
        const size_t idx = size_t(l * experts + e);
        std::array<ExpertPayload, 3> pl;
        for (int p = 0; p < 3; ++p)
            pl[size_t(p)] = {GGML_IQ3_S, {raw[idx][size_t(p)].data(), raw[idx][size_t(p)].size()}};
        return pl;
    };

    // Elastic 2-chunk shared-class HostTier (6 blocks total across 3 layers -> forces shared-class contention).
    const size_t chunk_b = 3u * block;
    char * c0 = nullptr; char * c1 = nullptr;
    check(cudaMallocHost(reinterpret_cast<void **>(&c0), chunk_b));
    check(cudaMallocHost(reinterpret_cast<void **>(&c1), chunk_b));
    HostExpertTier tier(layers, experts, std::vector<size_t>(size_t(layers), block), nullptr, 0,
                        [&](int l, int e, char * dst) { std::memcpy(dst, packed[size_t(l * experts + e)].data(), block); },
                        2, chunk_b, 2);
    tier.attach(0, c0);
    tier.attach(1, c1);

    __half * dx = nullptr; __nv_bfloat16 * dy_ref = nullptr; __nv_bfloat16 * dy_got = nullptr;
    int * dids = nullptr;
    check(cudaMalloc(reinterpret_cast<void **>(&dx), size_t(hidden) * sizeof(__half)));
    check(cudaMalloc(reinterpret_cast<void **>(&dy_ref), size_t(ff) * sizeof(__nv_bfloat16)));
    check(cudaMalloc(reinterpret_cast<void **>(&dy_got), size_t(ff) * sizeof(__nv_bfloat16)));
    check(cudaMalloc(reinterpret_cast<void **>(&dids), sizeof(int)));
    std::vector<__half> hx(static_cast<size_t>(hidden));
    for (int i = 0; i < hidden; ++i) hx[size_t(i)] = __float2half_rn(0.01f * float((i % 11) - 5));
    check(cudaMemcpy(dx, hx.data(), size_t(hidden) * sizeof(__half), cudaMemcpyHostToDevice));

    // Capture bitwise GPU reference for expert 8 on layers 0, 1, 2.
    std::vector<std::vector<uint16_t>> ref_out(static_cast<size_t>(layers), std::vector<uint16_t>(static_cast<size_t>(ff)));
    {
        MixedExpertCache ref(layers, experts, hidden, ff, experts, size_t(128) << 20, payload, nullptr);
        for (int l = 0; l < layers; ++l) {
            const auto sl = ref.prepare(l, {8}); ref.wait_misses();
            check(cudaMemcpy(dids, sl.data(), sizeof(int), cudaMemcpyHostToDevice));
            const auto g = ref.gate();
            g.fmt->expert_matvec(g, dx, dy_ref, ff, dids, 1, 1, false, nullptr);
            check(cudaDeviceSynchronize());
            check(cudaMemcpy(ref_out[size_t(l)].data(), dy_ref, size_t(ff) * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        }
    }

    {
        MixedExpertCache cache(layers, experts, hidden, ff, slots, size_t(128) << 20, payload, nullptr);
        cudaStream_t ms; check(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking));
        cache.set_host_tier(&tier, /*prefetch=*/false, /*copy_back=*/false, /*scan_bypass=*/true, /*decode_exclusive=*/true);
        cache.set_adaptive_heat(true);
        cache.set_miss_stream(ms);
        for (int l = 0; l < layers; ++l) {
            (void) cache.prepare(l, {0, 1, 2, 3});
            cache.wait_misses();
        }
        check(cudaDeviceSynchronize());
        tier.complete(tier.mark() + 1);
        // Preload expert 8 on all 3 layers into HostTier RAM (3 of 6 shared-class blocks).
        for (int l = 0; l < layers; ++l) {
            HostExpertTier::CpuLaneFetch f{};
            cache.begin_cpu_lane_fetch(l, {8}, f);
            cache.finish_cpu_lane_fetch(f);
            cache.release_host_tier_pins();
            require(tier.peek(l, 8) >= 0, "promote_async_batch: preloaded expert 8 into HostTier");
        }
        check(cudaDeviceSynchronize());
        tier.complete(tier.mark() + 1);

        // Warm expert 8 on all 3 layers until plan_cpu_lane_promotions proposes async promotion with positive gain.
        std::vector<MixedExpertCache::AsyncPromoteItem> batch;
        for (int l = 0; l < layers; ++l) {
            std::vector<int> ap;
            float gain = 0.0f;
            for (int step = 0; step < 30 && ap.empty(); ++step) {
                (void) cache.prepare(l, {0, 1, 2});
                const auto eager = cache.plan_cpu_lane_promotions(l, {8}, 1, false, true, 1, true, &ap, &gain);
                require(eager.empty(), "promote_async_batch: full bank never returns eager promote when async requested");
            }
            require(ap.size() == 1 && ap[0] == 8 && gain >= 1.5f,
                    "promote_async_batch: proposed async promotion with meaningful relative gain");
            batch.push_back({l, ap[0], false});
        }

        // Fill the remaining 3 HostTier blocks with non-VRAM experts so promoting layers 0 & 1 requires live
        // shared-class D2H demotions while both source blocks (0,8) and (1,8) live in the same class.
        for (int l = 0; l < layers; ++l) {
            HostExpertTier::CpuLaneFetch f{};
            cache.begin_cpu_lane_fetch(l, {9}, f);
            cache.finish_cpu_lane_fetch(f);
            cache.release_host_tier_pins();
        }
        check(cudaDeviceSynchronize());
        tier.complete(tier.mark() + 1);

        std::vector<std::vector<int>> before_res(static_cast<size_t>(layers));
        for (int l = 0; l < layers; ++l) before_res[size_t(l)] = cache.resident_experts(l);

        // 1) Byte-budget cap (2 * block): admits layers 0 and 1, skips layer 2.
        const int issued = cache.promote_async_batch(batch, 2u * block);
        require(issued == 2, "promote_async_batch: max_bytes=2*block admits exactly 2 layers");
        require(cache.resident(0, 8) && cache.resident(1, 8) && !cache.resident(2, 8),
                "promote_async_batch: layers 0 & 1 promoted, layer 2 paced out");

        // Verify both promoted layers produce bitwise-exact GPU output (each bank waits on its own bank.ready).
        for (int l = 0; l < 2; ++l) {
            const auto sl = cache.prepare(l, {8});
            require(cache.last_missed().size() == 1 && cache.last_missed()[0] == 0,
                    "promote_async_batch: promoted expert is a VRAM hit");
            check(cudaMemcpy(dids, sl.data(), sizeof(int), cudaMemcpyHostToDevice));
            const auto g = cache.gate();
            g.fmt->expert_matvec(g, dx, dy_got, ff, dids, 1, 1, false, nullptr);
            check(cudaDeviceSynchronize());
            std::vector<uint16_t> got_out(static_cast<size_t>(ff));
            check(cudaMemcpy(got_out.data(), dy_got, size_t(ff) * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            require(std::memcmp(got_out.data(), ref_out[size_t(l)].data(), size_t(ff) * sizeof(uint16_t)) == 0,
                    "promote_async_batch: promoted layer GPU output matches reference bitwise");
        }
        // Verify evicted residents on layers 0 & 1 were actually demoted into HostTier (direct peek_ptr + zero reload).
        require(cache.quiesce_drip_noexcept(), "promote_async_batch: quiesce before verifying demoted bytes");
        const uint64_t loads_before_check = tier.stats().loads;
        for (int l = 0; l < 2; ++l) {
            int ev = -1;
            for (int id : before_res[size_t(l)]) if (!cache.resident(l, id)) { ev = id; break; }
            require(ev >= 0, "promote_async_batch: layer evicted one cold resident");
            const char * dem_ptr = tier.peek_ptr(l, ev);
            require(dem_ptr != nullptr &&
                        std::memcmp(dem_ptr, packed[size_t(l * experts + ev)].data(), block) == 0,
                    "promote_async_batch: evicted resident demoted directly into HostTier with exact bytes");
            HostExpertTier::CpuLaneFetch f{};
            cache.begin_cpu_lane_fetch(l, {ev}, f);
            cache.finish_cpu_lane_fetch(f);
            require(f.ptrs.size() == 1 && f.ptrs[0] == dem_ptr,
                    "promote_async_batch: CPU-lane fetch serves demoted HostTier block directly");
            cache.release_host_tier_pins();
        }
        require(tier.stats().loads == loads_before_check,
                "promote_async_batch: reading demoted residents triggered zero storage reloads");

        // 2) Warm (2, 9) until it genuinely qualifies for promotion, then submit a delayed layer-2 promotion
        //    with max_bytes=1 (always admits >= 1 valid item) so bank 2 is deterministically pending when
        //    plan_cpu_lane_promotions runs (verifying zero downgrade to synchronous eager promotion).
        check(cudaDeviceSynchronize());
        tier.complete(tier.mark() + 1);
        for (int e : {8, 9}) {
            if (tier.peek(2, e) < 0) {
                HostExpertTier::CpuLaneFetch f2{};
                cache.begin_cpu_lane_fetch(2, {e}, f2);
                cache.finish_cpu_lane_fetch(f2);
                cache.release_host_tier_pins();
            }
            require(tier.peek(2, e) >= 0, "promote_async_batch: layer 2 candidate resident in HostTier");
        }
        {
            std::vector<int> ap_warm;
            for (int step = 0; step < 30 && ap_warm.empty(); ++step) {
                (void) cache.prepare(2, {0, 1, 2});
                const auto eager_w = cache.plan_cpu_lane_promotions(2, {9}, 1, false, true, 1, true, &ap_warm);
                require(eager_w.empty(), "promote_async_batch: warming (2, 9) stays async");
            }
            require(ap_warm.size() == 1 && ap_warm[0] == 9,
                    "promote_async_batch: (2, 9) is genuinely eligible for promotion before pending test");
        }
        check(cudaDeviceSynchronize());
        tier.complete(tier.mark() + 1);
        delay_stream_k<<<1, 1>>>(25000000ULL);
        const int issued2 = cache.promote_async_batch({{2, 8, false}, {0, 9, false}}, /*max_bytes=*/1);
        require(issued2 == 1 && cache.resident(2, 8) && !cache.resident(0, 9),
                "promote_async_batch: max_bytes=1 admits exactly 1 valid item");
        require(!cache.can_promote_async(2),
                "promote_async_batch: layer 2 bank.ready is deterministically pending behind compute stream");
        {
            std::vector<int> ap_check;
            const auto eager_check = cache.plan_cpu_lane_promotions(2, {9}, 1, false, true, 1, true, &ap_check);
            require(eager_check.empty() && ap_check.empty(),
                    "promote_async_batch: pending full bank suppresses synchronous eager downgrade for eligible candidate");
        }
        require(cache.quiesce_drip_noexcept(), "promote_async_batch: quiesce after layer 2 promotion");
        require(cache.can_promote_async(2),
                "promote_async_batch: can_promote_async reaps completed bank.ready without prepare()");

        // 3) P0 regression: promote_async_batch followed immediately by prepare() with a miss on the same bank
        //    must order miss_stream behind bank.ready so H2D/D2H on miss_stream never races s.drip.
        check(cudaDeviceSynchronize());
        tier.complete(tier.mark() + 1);
        for (int e : {10, 11}) {
            if (tier.peek(0, e) < 0) {
                HostExpertTier::CpuLaneFetch fe{};
                cache.begin_cpu_lane_fetch(0, {e}, fe);
                cache.finish_cpu_lane_fetch(fe);
                cache.release_host_tier_pins();
            }
        }
        check(cudaDeviceSynchronize());
        tier.complete(tier.mark() + 1);
        delay_stream_k<<<1, 1>>>(15000000ULL);
        require(cache.promote_async_batch({{0, 10, false}}, 0) == 1,
                "promote_async_batch: queue layer 0 expert 10 before immediate prepare miss");
        // Immediately prepare both in-flight promoted expert 10 and missing expert 11 without quiesce_drip.
        const auto sl_race = cache.prepare(0, {10, 11});
        cache.wait_misses();
        require(sl_race.size() == 2 && cache.resident(0, 10) && cache.resident(0, 11),
                "promote_async_batch: immediate prepare with miss keeps both promoted and missed experts");
        for (int idx_e = 0; idx_e < 2; ++idx_e) {
            const int eid = idx_e == 0 ? 10 : 11;
            std::vector<uint16_t> ref_e(static_cast<size_t>(ff));
            {
                MixedExpertCache ref1(layers, experts, hidden, ff, experts, size_t(128) << 20, payload, nullptr);
                const auto rsl = ref1.prepare(0, {eid}); ref1.wait_misses();
                check(cudaMemcpy(dids, rsl.data(), sizeof(int), cudaMemcpyHostToDevice));
                const auto rg = ref1.gate();
                rg.fmt->expert_matvec(rg, dx, dy_ref, ff, dids, 1, 1, false, nullptr);
                check(cudaDeviceSynchronize());
                check(cudaMemcpy(ref_e.data(), dy_ref, size_t(ff) * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            }
            check(cudaMemcpy(dids, &sl_race[size_t(idx_e)], sizeof(int), cudaMemcpyHostToDevice));
            const auto g = cache.gate();
            g.fmt->expert_matvec(g, dx, dy_got, ff, dids, 1, 1, false, nullptr);
            check(cudaDeviceSynchronize());
            std::vector<uint16_t> got_e(static_cast<size_t>(ff));
            check(cudaMemcpy(got_e.data(), dy_got, size_t(ff) * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            require(std::memcmp(got_e.data(), ref_e.data(), size_t(ff) * sizeof(uint16_t)) == 0,
                    "promote_async_batch: miss_stream ordered behind bank.ready produces bitwise-exact output");
        }

        // Verify zero leaked ordinary pins on elastic detach.
        require(cache.quiesce_drip_noexcept(), "promote_async_batch: quiesce before detach");
        check(cudaDeviceSynchronize());
        tier.complete(tier.mark() + 1);
        char * detached = tier.detach(1);
        require(detached == c1, "promote_async_batch: elastic detach succeeds with zero leaked pins");
        tier.attach(1, detached);

        cache.set_miss_stream(nullptr);
        check(cudaStreamDestroy(ms));
    }

    // 4) P1 regression: 1-slot bank containing A protects already-resident A when promote_async(0, {A, B}) is called.
    {
        MixedExpertCache one_slot(layers, experts, hidden, ff, /*slots=*/1, size_t(128) << 20, payload, nullptr);
        cudaStream_t ms; check(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking));
        one_slot.set_host_tier(&tier, /*prefetch=*/false, /*copy_back=*/true, /*scan_bypass=*/false);
        one_slot.set_miss_stream(ms);
        (void) one_slot.prepare(0, {0});
        one_slot.wait_misses();
        check(cudaDeviceSynchronize());
        tier.complete(tier.mark() + 1);
        {
            HostExpertTier::CpuLaneFetch f1{};
            one_slot.begin_cpu_lane_fetch(0, {1}, f1);
            one_slot.finish_cpu_lane_fetch(f1);
            one_slot.release_host_tier_pins();
        }
        check(cudaDeviceSynchronize());
        tier.complete(tier.mark() + 1);
        const int blocked = one_slot.promote_async(0, {0, 1}, false);
        require(blocked == 0 && one_slot.resident(0, 0) && !one_slot.resident(0, 1),
                "promote_async_batch: 1-slot bank protects already-resident requested expert");
        const int swapped = one_slot.promote_async(0, {1}, false);
        require(swapped == 1 && one_slot.resident(0, 1) && !one_slot.resident(0, 0),
                "promote_async_batch: 1-slot bank promotes B when resident A is not requested");
        require(one_slot.quiesce_drip_noexcept(), "promote_async_batch: 1-slot quiesce");
        one_slot.set_miss_stream(nullptr);
        check(cudaStreamDestroy(ms));
    }

    // 5) keep_homeless victim preference: under partial-RAM demotion + adaptive heat, prefer evicting a
    //    RAM-backed VRAM slot (zero D2H / zero HostTier eviction) over a homeless VRAM-only slot of comparable heat,
    //    while still evicting a cold homeless slot when every RAM-backed slot is strictly hotter.
    {
        char * kh_mem = nullptr;
        check(cudaMallocHost(reinterpret_cast<void **>(&kh_mem), 4u * block));
        cudaStream_t ms; check(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking));
        {
            HostExpertTier kh_tier(1, experts, {block}, kh_mem, 4u * block,
                                   [&](int l, int e, char * dst) {
                                       std::memcpy(dst, packed[size_t(l * experts + e)].data(), block);
                                   },
                                   2);
            MixedExpertCache kh(1, experts, hidden, ff, /*slots=*/4, size_t(128) << 20, payload, nullptr);
            kh.set_host_tier(&kh_tier, /*prefetch=*/false, /*copy_back=*/false, /*scan_bypass=*/true, /*decode_exclusive=*/true);
            kh.set_adaptive_heat(true);
            kh.set_miss_stream(ms);
            // Load {0, 1, 2, 3} into VRAM, then drop {0, 2, 3} from kh_tier so only 1 stays RAM-backed
            // and 0 is strictly homeless before seeding promotion candidates {8, 9} into kh_tier.
            (void) kh.prepare(0, {0, 1, 2, 3});
            kh.wait_misses();
            check(cudaDeviceSynchronize());
            kh_tier.complete(kh_tier.mark() + 1);
            for (int e : {0, 2, 3}) kh_tier.discard(0, e);
            for (int e : {1, 8, 9}) {
                HostExpertTier::CpuLaneFetch fk{};
                kh.begin_cpu_lane_fetch(0, {e}, fk);
                kh.finish_cpu_lane_fetch(fk);
                kh.release_host_tier_pins();
            }
            require(kh_tier.peek(0, 0) < 0 && kh_tier.peek(0, 1) >= 0 && kh_tier.peek(0, 8) >= 0 && kh_tier.peek(0, 9) >= 0,
                    "keep_homeless: expert 0 homeless while 1, 8, 9 are RAM-backed");
            // Keep 0 and 1 comparable (10 vs 11 accesses -> ~1.10x <= 1.15x), then access {2, 3} last so
            // 2 & 3 are very hot and neither 0 nor 1 is marked in_use by the latest prepare().
            for (int i = 0; i < 10; ++i) (void) kh.prepare(0, {0, 1});
            (void) kh.prepare(0, {1});
            for (int i = 0; i < 20; ++i) (void) kh.prepare(0, {2, 3});
            check(cudaDeviceSynchronize());
            kh_tier.complete(kh_tier.mark() + 1);
            const uint64_t demotes_before = kh_tier.stats().demotes;
            const uint64_t demote_hits_before = kh_tier.stats().demote_hits;
            require(kh.promote_async_batch({{0, 8, false}}, 0) == 1, "keep_homeless: promoted 8");
            require(kh.quiesce_drip_noexcept(), "keep_homeless: quiesce after promoting 8");
            require(kh.resident(0, 0) && !kh.resident(0, 1) && kh.resident(0, 8),
                    "keep_homeless: evicted RAM-backed 1 instead of homeless 0 at comparable heat");
            require(kh_tier.stats().demotes == demotes_before && kh_tier.stats().demote_hits > demote_hits_before,
                    "keep_homeless: evicting RAM-backed slot avoided D2H demote");

            // Now warm RAM-backed 8 (and 2, 3) far above homeless 0, then clear 8 from in_use via {2, 3} so
            // keep_homeless genuinely evaluates vj <= max_ram_sc and rejects 8 in favor of cold homeless 0.
            for (int i = 0; i < 20; ++i) (void) kh.prepare(0, {2, 3, 8});
            (void) kh.prepare(0, {2, 3});
            check(cudaDeviceSynchronize());
            kh_tier.complete(kh_tier.mark() + 1);
            require(kh.promote_async_batch({{0, 9, false}}, 0) == 1, "keep_homeless: promoted 9");
            require(kh.quiesce_drip_noexcept(), "keep_homeless: quiesce after promoting 9");
            require(!kh.resident(0, 0) && kh.resident(0, 8) && kh.resident(0, 9),
                    "keep_homeless: cold homeless 0 is evicted when all RAM-backed slots are strictly hotter");
            kh.set_miss_stream(nullptr);
        }
        check(cudaStreamDestroy(ms));
        check(cudaFreeHost(kh_mem));
    }

    check(cudaFree(dids)); check(cudaFree(dy_got)); check(cudaFree(dy_ref)); check(cudaFree(dx));
    check(cudaFreeHost(c0));
    check(cudaFreeHost(c1));
}

static void run_mxfp4_down_col_major() {
    // 1) Direct GPU mxfp4_col_to_row / mxfp4_row_to_col bit-exactness against CPU mxfp4_raw_to_col
    //    across small shape (256x160) and Flash-422B down shape (7168x1536).
    std::mt19937 rng(4220);
    for (auto [R, C] : {std::pair<int, int>{256, 160}, std::pair<int, int>{7168, 1536}}) {
        const size_t w_b = size_t(R) * size_t(C / 2);
        const size_t a_b = size_t(R) * size_t(C / 32);
        const int nb = C / 32;
        std::vector<uint8_t> raw(size_t(R) * size_t(nb) * 17u);
        for (uint8_t & b : raw) b = uint8_t(rng() & 255u);
        std::vector<uint8_t> row_w(w_b), row_a(a_b), col_w(w_b), col_a(a_b);
        for (int r = 0; r < R; ++r) {
            for (int b = 0; b < nb; ++b) {
                const uint8_t * blk = raw.data() + (size_t(r) * size_t(nb) + size_t(b)) * 17u;
                row_a[size_t(r) * size_t(nb) + size_t(b)] = blk[0];
                std::memcpy(row_w.data() + (size_t(r) * size_t(nb) + size_t(b)) * 16u, blk + 1, 16u);
            }
        }
        cpu::mxfp4_raw_to_col(raw.data(), R, C, col_w.data(), col_a.data());

        void * d_in_w = nullptr; void * d_in_a = nullptr;
        void * d_out_w = nullptr; void * d_out_a = nullptr;
        void * d_rt_w = nullptr; void * d_rt_a = nullptr;
        check(cudaMalloc(&d_in_w, w_b)); check(cudaMalloc(&d_in_a, a_b));
        check(cudaMalloc(&d_out_w, w_b)); check(cudaMalloc(&d_out_a, a_b));
        check(cudaMalloc(&d_rt_w, w_b)); check(cudaMalloc(&d_rt_a, a_b));
        check(cudaMemcpy(d_in_w, col_w.data(), w_b, cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_in_a, col_a.data(), a_b, cudaMemcpyHostToDevice));
        tqllm_cuda::mxfp4_col_to_row(d_in_w, d_in_a, d_out_w, d_out_a, R, C, nullptr);
        tqllm_cuda::mxfp4_row_to_col(d_out_w, d_out_a, d_rt_w, d_rt_a, R, C, nullptr);
        check(cudaDeviceSynchronize());
        std::vector<uint8_t> got_row_w(w_b), got_row_a(a_b), got_col_w(w_b), got_col_a(a_b);
        check(cudaMemcpy(got_row_w.data(), d_out_w, w_b, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got_row_a.data(), d_out_a, a_b, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got_col_w.data(), d_rt_w, w_b, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got_col_a.data(), d_rt_a, a_b, cudaMemcpyDeviceToHost));
        check(cudaFree(d_rt_a)); check(cudaFree(d_rt_w));
        check(cudaFree(d_out_a)); check(cudaFree(d_out_w));
        check(cudaFree(d_in_a)); check(cudaFree(d_in_w));
        require(got_row_w == row_w && got_row_a == row_a,
                "mxfp4_col_to_row bit-exact vs row-major for " + std::to_string(R) + "x" + std::to_string(C));
        require(got_col_w == col_w && got_col_a == col_a,
                "mxfp4_row_to_col bit-exact roundtrip for " + std::to_string(R) + "x" + std::to_string(C));
    }

    // 2) MixedExpertCache transparent down_col_major across prepare, transient scratch, promote_async_batch, and D2H demote.
    //    MXFP4 expert_matvec kernels require sm_80+ (require_mma); skip step 2 cleanly on pre-Ampere GPUs (e.g. V100 sm_70).
    {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.major < 8) {
            std::printf("host_tier_cache: skipping MXFP4 expert_matvec on sm_%d%d (< sm_80)\n", prop.major, prop.minor);
            return;
        }
    }
    const int layers = 1, experts = 10, slots = 4, hidden = 256, ff = 128;
    const size_t up_raw_b = size_t(ff) * size_t(hidden / 32) * 17u;
    const size_t dn_raw_b = size_t(hidden) * size_t(ff / 32) * 17u;
    const size_t up_w_b = size_t(ff) * size_t(hidden / 2), up_a_b = size_t(ff) * size_t(hidden / 32);
    const size_t dn_w_b = size_t(hidden) * size_t(ff / 2), dn_a_b = size_t(hidden) * size_t(ff / 32);
    const size_t block = up_w_b + up_a_b + dn_w_b + dn_a_b;

    std::vector<std::vector<uint8_t>> raw_up(static_cast<size_t>(experts)), raw_dn(static_cast<size_t>(experts));
    std::vector<std::vector<char>> packed_col(static_cast<size_t>(experts), std::vector<char>(block));
    for (int e = 0; e < experts; ++e) {
        raw_up[size_t(e)].resize(up_raw_b);
        raw_dn[size_t(e)].resize(dn_raw_b);
        for (uint8_t & b : raw_up[size_t(e)]) b = uint8_t(rng() & 255u);
        for (uint8_t & b : raw_dn[size_t(e)]) b = uint8_t(rng() & 255u);
        for (size_t o = 0; o < up_raw_b; o += 17u) raw_up[size_t(e)][o] = uint8_t(124 + (rng() % 5));
        for (size_t o = 0; o < dn_raw_b; o += 17u) raw_dn[size_t(e)][o] = uint8_t(124 + (rng() % 5));
        // Pack HostTier block: up row-major split, down column-major split.
        auto * base = reinterpret_cast<uint8_t *>(packed_col[size_t(e)].data());
        const int nb_up = hidden / 32;
        for (int r = 0; r < ff; ++r) {
            for (int b = 0; b < nb_up; ++b) {
                const uint8_t * blk = raw_up[size_t(e)].data() + (size_t(r) * size_t(nb_up) + size_t(b)) * 17u;
                base[up_w_b + size_t(r) * size_t(nb_up) + size_t(b)] = blk[0];
                std::memcpy(base + (size_t(r) * size_t(nb_up) + size_t(b)) * 16u, blk + 1, 16u);
            }
        }
        cpu::mxfp4_raw_to_col(raw_dn[size_t(e)].data(), hidden, ff,
                              base + up_w_b + up_a_b, base + up_w_b + up_a_b + dn_w_b);
    }
    auto payload = [&](int, int e) {
        std::array<ExpertPayload, 3> pl{};
        pl[0] = {0u, {nullptr, 0}};
        pl[1] = {GGML_MXFP4, {reinterpret_cast<const char *>(raw_up[size_t(e)].data()), raw_up[size_t(e)].size()}};
        pl[2] = {GGML_MXFP4, {reinterpret_cast<const char *>(raw_dn[size_t(e)].data()), raw_dn[size_t(e)].size()}};
        return pl;
    };

    __half * dx = nullptr; __nv_bfloat16 * dy = nullptr; int * dids = nullptr;
    check(cudaMalloc(reinterpret_cast<void **>(&dx), size_t(ff) * sizeof(__half)));
    check(cudaMalloc(reinterpret_cast<void **>(&dy), size_t(experts) * size_t(hidden) * sizeof(__nv_bfloat16)));
    check(cudaMalloc(reinterpret_cast<void **>(&dids), size_t(experts) * sizeof(int)));
    std::vector<__half> hx(static_cast<size_t>(ff));
    for (int i = 0; i < ff; ++i) hx[size_t(i)] = __float2half_rn(0.05f * float((i % 13) - 6));
    check(cudaMemcpy(dx, hx.data(), size_t(ff) * sizeof(__half), cudaMemcpyHostToDevice));

    // Ground truth down matvec from standard row-major full-bank MixedExpertCache (no HostTier).
    std::vector<uint16_t> ref_dn(size_t(experts) * size_t(hidden));
    {
        MixedExpertCache ref(layers, experts, hidden, ff, experts, size_t(128) << 20, payload, nullptr);
        std::vector<int> all_ids(static_cast<size_t>(experts));
        for (int e = 0; e < experts; ++e) all_ids[size_t(e)] = e;
        const auto sl = ref.prepare(0, all_ids);
        ref.wait_misses();
        check(cudaMemcpy(dids, sl.data(), size_t(experts) * sizeof(int), cudaMemcpyHostToDevice));
        const auto dn = ref.down();
        dn.fmt->expert_matvec(dn, dx, dy, hidden, dids, 1, experts, false, nullptr);
        check(cudaDeviceSynchronize());
        check(cudaMemcpy(ref_dn.data(), dy, ref_dn.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    }

    char * mem = nullptr;
    check(cudaMallocHost(reinterpret_cast<void **>(&mem), size_t(experts) * block));
    HostExpertTier tier(layers, experts, std::vector<size_t>{block}, mem, size_t(experts) * block,
                        [&](int, int e, char * dst) { std::memcpy(dst, packed_col[size_t(e)].data(), block); }, 2);
    {
        MixedExpertCache cache(layers, experts, hidden, ff, slots, size_t(128) << 20, payload, nullptr);
        cudaStream_t ms; check(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking));
        cache.set_host_tier(&tier, /*prefetch=*/false, /*copy_back=*/true, /*scan_bypass=*/false);
        cache.set_host_tier_down_col_major(true);
        cache.set_miss_stream(ms);
        require(cache.init_transient_scratch(4, block) > 0, "down_col_major: init transient scratch");

        // A) prepare() from HostTier column-major -> GPU row-major bank (split miss_stream).
        {
            const auto sl = cache.prepare(0, {0, 1, 2, 3});
            cache.wait_misses();
            check(cudaMemcpy(dids, sl.data(), 4 * sizeof(int), cudaMemcpyHostToDevice));
            const auto dn = cache.down();
            dn.fmt->expert_matvec(dn, dx, dy, hidden, dids, 1, 4, false, nullptr);
            check(cudaDeviceSynchronize());
            std::vector<uint16_t> got(4u * size_t(hidden));
            check(cudaMemcpy(got.data(), dy, got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            require(std::memcmp(got.data(), ref_dn.data(), got.size() * sizeof(uint16_t)) == 0,
                    "down_col_major: prepare() GPU down matvec matches row-major reference bitwise");
        }

        // B) stage_transient_scratch() on experts {4,5} (group 0) and {6,7} (group 1).
        {
            HostExpertTier::CpuLaneFetch fc{};
            cache.begin_cpu_lane_fetch(0, {4, 5, 6, 7}, fc);
            cache.finish_cpu_lane_fetch(fc);
            for (int w = 0; w < 2; ++w) {
                const auto tb = cache.stage_transient_scratch(
                    0, {4 + 2 * w, 5 + 2 * w}, {fc.ptrs[size_t(2 * w)], fc.ptrs[size_t(2 * w + 1)]}, w);
                cache.wait_transient_scratch(w);
                const int hslots[2] = {tb.slot_base, tb.slot_base + 1};
                check(cudaMemcpyAsync(dids, hslots, 2 * sizeof(int), cudaMemcpyHostToDevice, nullptr));
                tb.down.fmt->expert_matvec(tb.down, dx, dy, hidden, dids, 1, 2, false, nullptr);
                cache.release_transient_scratch(w);
                check(cudaDeviceSynchronize());
                std::vector<uint16_t> got(2u * size_t(hidden));
                check(cudaMemcpy(got.data(), dy, got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                require(std::memcmp(got.data(), ref_dn.data() + size_t(4 + 2 * w) * size_t(hidden),
                                    got.size() * sizeof(uint16_t)) == 0,
                        "down_col_major: transient scratch GPU down matvec matches reference bitwise");
            }
            cache.release_host_tier_pins();
        }

        // C) Mixed ptr_row_major wave in stage_transient_scratch(): expert 4 col-major (0) + expert 5 row-major (1)
        //    in a single wave must both match the row-major GPU reference bitwise.
        {
            std::vector<char> packed_row5 = packed_col[5];
            auto * dn_base = reinterpret_cast<uint8_t *>(packed_row5.data()) + up_w_b + up_a_b;
            const int nb_dn = ff / 32;
            for (int r = 0; r < hidden; ++r) {
                for (int b = 0; b < nb_dn; ++b) {
                    const uint8_t * blk = raw_dn[5].data() + (size_t(r) * size_t(nb_dn) + size_t(b)) * 17u;
                    dn_base[dn_w_b + size_t(r) * size_t(nb_dn) + size_t(b)] = blk[0];
                    std::memcpy(dn_base + (size_t(r) * size_t(nb_dn) + size_t(b)) * 16u, blk + 1, 16u);
                }
            }
            char * pinned_row5 = nullptr;
            check(cudaMallocHost(reinterpret_cast<void **>(&pinned_row5), block));
            std::memcpy(pinned_row5, packed_row5.data(), block);
            HostExpertTier::CpuLaneFetch f4{};
            cache.begin_cpu_lane_fetch(0, {4}, f4);
            cache.finish_cpu_lane_fetch(f4);
            const uint8_t rm[2] = {0u, 1u};
            const auto tb = cache.stage_transient_scratch(0, {4, 5}, {f4.ptrs[0], pinned_row5}, 0, rm);
            cache.wait_transient_scratch(0);
            const int hslots[2] = {tb.slot_base, tb.slot_base + 1};
            check(cudaMemcpyAsync(dids, hslots, 2 * sizeof(int), cudaMemcpyHostToDevice, nullptr));
            tb.down.fmt->expert_matvec(tb.down, dx, dy, hidden, dids, 1, 2, false, nullptr);
            cache.release_transient_scratch(0);
            check(cudaDeviceSynchronize());
            std::vector<uint16_t> got(2u * size_t(hidden));
            check(cudaMemcpy(got.data(), dy, got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            require(std::memcmp(got.data(), ref_dn.data() + 4u * size_t(hidden),
                                2u * size_t(hidden) * sizeof(uint16_t)) == 0,
                    "down_col_major: mixed ptr_row_major (col+row) wave matches reference bitwise");
            cache.release_host_tier_pins();
            check(cudaFreeHost(pinned_row5));
        }

        cache.set_miss_stream(nullptr);
        check(cudaStreamDestroy(ms));
    }

    // D) Invariant rejection: set_host_tier_down_col_major(true) cannot pair with tier_prefetch=true (either order).
    {
        MixedExpertCache c1(layers, experts, hidden, ff, slots, size_t(128) << 20, payload, nullptr);
        c1.set_host_tier_down_col_major(true);
        bool threw1 = false;
        try { c1.set_host_tier(&tier, /*prefetch=*/true, /*copy_back=*/true, /*scan_bypass=*/false); }
        catch (const std::invalid_argument &) { threw1 = true; }
        require(threw1, "down_col_major: set_host_tier(prefetch=true) rejected when col_major set first");

        MixedExpertCache c2(layers, experts, hidden, ff, slots, size_t(128) << 20, payload, nullptr);
        c2.set_host_tier(&tier, /*prefetch=*/true, /*copy_back=*/true, /*scan_bypass=*/false);
        bool threw2 = false;
        try { c2.set_host_tier_down_col_major(true); }
        catch (const std::invalid_argument &) { threw2 = true; }
        require(threw2, "down_col_major: set_host_tier_down_col_major(true) rejected when prefetch=true set first");
    }

    // E) Strict D2H demote roundtrip + cross-stream s.drip / attach_external_transient_scratch interleaving
    //    using a small 5-block tier so evicted VRAM residents MUST undergo GPU row->col + D2H copy.
    {
        char * small_mem = nullptr;
        check(cudaMallocHost(reinterpret_cast<void **>(&small_mem), 5u * block));
        HostExpertTier small_tier(layers, experts, std::vector<size_t>{block}, small_mem, 5u * block,
                                  [&](int, int e, char * dst) { std::memcpy(dst, packed_col[size_t(e)].data(), block); }, 2);
        MixedExpertCache cache(layers, experts, hidden, ff, slots, size_t(128) << 20, payload, nullptr);
        cudaStream_t ms; check(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking));
        cache.set_host_tier(&small_tier, /*prefetch=*/false, /*copy_back=*/true, /*scan_bypass=*/false);
        cache.set_host_tier_down_col_major(true);
        cache.set_miss_stream(ms);

        (void) cache.prepare(0, {0, 1, 2, 3});
        cache.wait_misses();
        check(cudaDeviceSynchronize());
        small_tier.complete(small_tier.mark() + 1);
        // Overwrite all 5 small_tier blocks with {4, 5, 6, 7, 8} so {0, 1, 2, 3} are ONLY in VRAM.
        {
            HostExpertTier::CpuLaneFetch ffill{};
            cache.begin_cpu_lane_fetch(0, {4, 5, 6, 7, 8}, ffill);
            cache.finish_cpu_lane_fetch(ffill);
            cache.release_host_tier_pins();
            check(cudaDeviceSynchronize());
            small_tier.complete(small_tier.mark() + 1);
        }
        require(small_tier.peek(0, 0) < 0, "down_col_major D2H: expert 0 only in VRAM before demote");

        // 1) Interleave live async promote_async_batch on s.drip with immediate attach_external_transient_scratch +
        //    stage_transient_scratch on s.miss_stream (no quiesce_drip between them): exercises down_trans_ev sync.
        int dev = 0, coherent = 0; check(cudaGetDevice(&dev));
        if (cudaDeviceGetAttribute(&coherent, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) != cudaSuccess) coherent = 0;
        if (!coherent) {
            const auto before_res = cache.resident_experts(0);
            const uint64_t dem_before = cache.stats().demote_copies;
            require(cache.promote_async_batch({{0, 8, false}}, 0) == 1, "down_col_major: promote_async_batch issued 1");
            require(cache.stats().demote_copies > dem_before, "down_col_major: promote_async_batch executed live D2H demote");

            // Immediately attach external transient scratch while s.drip may still be transposing in down_trans_dev.
            // Use {6, 7} (MRU in small_tier; LRU 4 may have just been evicted to receive the D2H-demoted resident).
            void * ext_dev = nullptr;
            const size_t ext_bytes = 4u * block + 6u * (size_t(65536) + 256u);
            check(cudaMalloc(&ext_dev, ext_bytes));
            cache.attach_external_transient_scratch(ext_dev, ext_bytes, 4);
            std::vector<const char *> ext_ptrs;
            std::vector<int> ext_blks;
            cache.pin_host_tier_ram_hits_ext(0, {6, 7}, ext_ptrs, ext_blks);
            require(ext_ptrs.size() == 2 && ext_ptrs[0] && ext_ptrs[1], "down_col_major: pinned {6,7} during live drip");
            const auto tb = cache.stage_transient_scratch(0, {6, 7}, ext_ptrs, 0);
            cache.wait_transient_scratch(0);
            const int hslots[2] = {tb.slot_base, tb.slot_base + 1};
            check(cudaMemcpyAsync(dids, hslots, 2 * sizeof(int), cudaMemcpyHostToDevice, nullptr));
            tb.down.fmt->expert_matvec(tb.down, dx, dy, hidden, dids, 1, 2, false, nullptr);
            cache.release_transient_scratch(0);
            cache.unpin_host_tier_ext(0, ext_blks);
            check(cudaDeviceSynchronize());
            std::vector<uint16_t> got67(2u * size_t(hidden));
            check(cudaMemcpy(got67.data(), dy, got67.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            require(std::memcmp(got67.data(), ref_dn.data() + 6u * size_t(hidden),
                                got67.size() * sizeof(uint16_t)) == 0,
                    "down_col_major: interleaved external transient scratch matches reference bitwise");
            cache.detach_external_transient_scratch();
            check(cudaFree(ext_dev));

            require(cache.quiesce_drip_noexcept(), "down_col_major: quiesce_drip_noexcept");
            int ev = -1;
            for (int id : before_res) if (!cache.resident(0, id)) { ev = id; break; }
            require(ev >= 0, "down_col_major: found evicted resident");
            const char * dem_ptr = small_tier.peek_ptr(0, ev);
            require(dem_ptr != nullptr && std::memcmp(dem_ptr, packed_col[size_t(ev)].data(), block) == 0,
                    "down_col_major: promote_async D2H demoted exact column-major down bytes");
            // Verify promoted expert 8 produces bit-exact GPU down output.
            const auto sl8 = cache.prepare(0, {8});
            check(cudaMemcpy(dids, sl8.data(), sizeof(int), cudaMemcpyHostToDevice));
            const auto dn = cache.down();
            dn.fmt->expert_matvec(dn, dx, dy, hidden, dids, 1, 1, false, nullptr);
            check(cudaDeviceSynchronize());
            std::vector<uint16_t> got8(static_cast<size_t>(hidden));
            check(cudaMemcpy(got8.data(), dy, got8.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            require(std::memcmp(got8.data(), ref_dn.data() + 8u * size_t(hidden), got8.size() * sizeof(uint16_t)) == 0,
                    "down_col_major: promoted expert 8 GPU down matvec matches reference bitwise");
        }

        // 2) prepare() D2H demote on miss_stream writes exact column-major down bytes.
        const auto res_now = cache.resident_experts(0);
        int victim_cand = -1;
        for (int id : res_now) if (small_tier.peek(0, id) < 0) { victim_cand = id; break; }
        if (victim_cand >= 0) {
            (void) cache.prepare(0, {4, 5, 6, 7});
            cache.wait_misses();
            check(cudaDeviceSynchronize());
            const char * p = small_tier.peek_ptr(0, victim_cand);
            require(p != nullptr && std::memcmp(p, packed_col[size_t(victim_cand)].data(), block) == 0,
                    "down_col_major: prepare() D2H demoted exact column-major down bytes");
        }
        // 3) clear() rejects active async tier fetches and safely drains in-flight transient scratch on miss_stream.
        {
            std::vector<char> rstage(block, 0);
            HostExpertTier::ReadIntoJob rjob{};
            cache.begin_host_tier_read_into(0, {0}, rstage.data(), block, /*admit_free=*/false, rjob);
            bool clear_threw = false;
            try { cache.clear(); } catch (const std::logic_error &) { clear_threw = true; }
            require(clear_threw, "down_col_major: clear() refuses active async ReadIntoJob");
            cache.finish_host_tier_read_into(rjob);
            cache.unpin_host_tier_ext(0, rjob.ext_blocks);

            (void) cache.init_transient_scratch(4, block);
            std::vector<const char *> st_ptrs;
            std::vector<int> st_blks;
            cache.pin_host_tier_ram_hits_ext(0, {4, 5}, st_ptrs, st_blks);
            require(st_ptrs.size() == 2 && st_ptrs[0] && st_ptrs[1], "down_col_major clear: pinned {4,5}");
            (void) cache.stage_transient_scratch(0, {4, 5}, st_ptrs, 0);
            // Intentionally skip wait_transient_scratch(): clear() must synchronize miss_stream + down_trans_ev.
            cache.clear();
            cache.unpin_host_tier_ext(0, st_blks);
            // Cache remains usable after clear() and rebuilds banks with bit-exact down output.
            const auto sl_post = cache.prepare(0, {4});
            cache.wait_misses();
            check(cudaMemcpy(dids, sl_post.data(), sizeof(int), cudaMemcpyHostToDevice));
            const auto dn = cache.down();
            dn.fmt->expert_matvec(dn, dx, dy, hidden, dids, 1, 1, false, nullptr);
            check(cudaDeviceSynchronize());
            std::vector<uint16_t> got4(static_cast<size_t>(hidden));
            check(cudaMemcpy(got4.data(), dy, got4.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            require(std::memcmp(got4.data(), ref_dn.data() + 4u * size_t(hidden), got4.size() * sizeof(uint16_t)) == 0,
                    "down_col_major: prepare after clear() matches reference bitwise");
        }
        cache.set_miss_stream(nullptr);
        check(cudaStreamDestroy(ms));
        check(cudaFreeHost(small_mem));
    }

    check(cudaFreeHost(mem));
    check(cudaFree(dids)); check(cudaFree(dy)); check(cudaFree(dx));
}

// Deterministic mode (det_tick once per call, as NemoChonk does per routed-MoE layer): tier copy events count as landed
// only a fixed number of epochs after their record (one per layer, i.e. one decode step), never when a poll happens to
// see the DMA done. The same request sequence must then give the same slots and the same tier decisions (hits,
// evictions, fences, copy-backs) whether the host races ahead of the copies or sleeps until they have all finished.
struct DetTrace { std::vector<int> slots; uint64_t hits = 0, misses = 0, evictions = 0, fences = 0, demotes = 0; int reads = 0; };
static DetTrace run_det_tier_lag(int host_sleep_us) {
    const int layers = 2, experts = 12, hidden = 2048, ff = 768, slots = 4, tier_blocks = 8, rounds = 60;
    const uint32_t type = 21;  // IQ3_S
    uint64_t qk = 0, qb = 0; require(gguf_block_layout(type, qk, qb), "IQ3_S layout");
    std::mt19937 rng(23);
    std::vector<std::array<std::vector<char>, 3>> raw(size_t(layers) * experts);
    for (auto & r : raw) for (int p = 0; p < 3; ++p) {
        r[size_t(p)].resize(size_t(hidden) * ff / qk * qb);
        for (auto & b : r[size_t(p)]) b = char(rng() & 255);
        for (size_t o = 0; o < r[size_t(p)].size(); o += qb) { const auto sc = __float2half_rn(0.01f); std::memcpy(r[size_t(p)].data() + o, &sc, 2); }
    }
    auto payload = [&](int l, int e) {
        std::array<ExpertPayload, 3> pl;
        for (int p = 0; p < 3; ++p) pl[size_t(p)] = {type, {raw[size_t(l * experts + e)][size_t(p)].data(), raw[size_t(l * experts + e)][size_t(p)].size()}};
        return pl;
    };
    std::vector<std::vector<char>> packed(raw.size());
    for (int l = 0; l < layers; ++l) for (int e = 0; e < experts; ++e)
        for (const auto & part : repack_expert(payload(l, e), hidden, ff, false)) packed[size_t(l * experts + e)].insert(packed[size_t(l * experts + e)].end(), part.begin(), part.end());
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
static void run_det_tier_lag_pair() {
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

int main() {
    try { run(48, 40, false); run(8, 60, true); run(8, 60, true, false); run_scan_bypass(false, true); run_scan_bypass(true, true); run_scan_bypass(false, true, true); run_scan_bypass(false, false); run_cpu_lane_api(); run_transient_scratch(); run_promote_async(); run_promote_async_batch(); run_mxfp4_down_col_major(); run_det_tier_lag_pair(); }
    catch (const std::exception & e) { std::fprintf(stderr, "host_tier_cache: FAIL %s\n", e.what()); return 1; }
    std::printf("host_tier_cache: ok\n");
    return 0;
}
