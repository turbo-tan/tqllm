// HostExpertTier size-class coalescing, water-filling deficit caps, and chunk trimming tests (no GPU).
#include "expert_bank_plan.hpp"
#include "host_expert_tier.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using tqllm::HostExpertTier;

static void require(bool ok, const std::string & why) {
    if (!ok) throw std::runtime_error(why);
}

static const std::function<void()> no_fence;

static void test_coalesce_and_class_blocks() {
    // 1) < 5 distinct non-zero classes, max_ratio <= 1.0, negative, or NaN must not coalesce
    //    (protects DS41/Qwen4/MXFP4/EXL3 and 2-class trunk+MTP layouts).
    const std::vector<size_t> four{4096, 4608, 5120, 5632, 0, 4096};
    require(tqllm::host_tier_coalesce_size_classes(four, 1.18, 5) == four,
            "< 5 distinct non-zero classes must not coalesce");
    const std::vector<size_t> six{2048, 3072, 3328, 3584, 5120, 5632, 0};
    require(tqllm::host_tier_coalesce_size_classes(six, 1.0, 5) == six,
            "max_ratio <= 1.0 disables coalescing");
    require(tqllm::host_tier_coalesce_size_classes(six, -1.5, 5) == six,
            "negative max_ratio disables coalescing");
    require(tqllm::host_tier_coalesce_size_classes(six, std::numeric_limits<double>::quiet_NaN(), 5) == six,
            "NaN max_ratio disables coalescing");
    require(tqllm::host_tier_coalesce_size_classes(six, std::numeric_limits<double>::infinity(), 5) == six,
            "Inf max_ratio disables coalescing");

    // Descending: 5632 absorbs 5120 (1.10 <= 1.18); 3584 absorbs 3328 & 3072 (1.167 <= 1.18); 2048 alone.
    const std::vector<size_t> expect{2048, 3584, 3584, 3584, 5632, 5632, 0};
    require(tqllm::host_tier_coalesce_size_classes(six, 1.18, 5) == expect,
            ">= 5 distinct classes coalesce descending within ratio and preserve zeros");

    // 2) Overflow-safe host_tier_class_blocks guards zero, large products, and INT_MAX clamping.
    require(tqllm::host_tier_class_blocks(0, 4, 100) == 0 &&
            tqllm::host_tier_class_blocks(100, 0, 100) == 0 &&
            tqllm::host_tier_class_blocks(100, 4, 0) == 0,
            "host_tier_class_blocks handles zero inputs");
    const size_t huge_sum = (size_t(1) << 62) + 17u;
    const size_t huge_bytes = huge_sum - 1u;
    require(tqllm::host_tier_class_blocks(huge_bytes, 1000, huge_sum) == 999,
            "host_tier_class_blocks avoids (bytes % sum) * layers overflow");
    require(tqllm::host_tier_class_blocks(std::numeric_limits<size_t>::max(), 100, 1) ==
                std::numeric_limits<int>::max(),
            "host_tier_class_blocks clamps to INT_MAX instead of wrapping negative");
    require(tqllm::host_tier_class_blocks(huge_bytes, huge_bytes, huge_sum) ==
                std::numeric_limits<int>::max(),
            "host_tier_class_blocks clamps lo > INT_MAX without underflowing max_i - lo");
}

static void test_pack_class_blocks_proportional_and_caps() {
    // Uncapped multi-class proportionality regressions (must match exact pre-diff floor + remainder).
    {
        const std::vector<size_t> s1{15089116, 10557870, 4825470};
        const std::vector<size_t> c1{28, 9, 27};
        const auto r1 = tqllm::host_tier_pack_class_blocks(size_t(512) * 1024u * 1024u, s1, c1);
        require((r1 == std::vector<int>{23, 7, 24}),
                "uncapped 3-class 512 MiB packing preserves exact proportional floor [23, 7, 24]");

        const std::vector<size_t> s2{5138, 4023, 1049, 4046};
        const std::vector<size_t> c2{37, 6, 6, 47};
        const auto r2 = tqllm::host_tier_pack_class_blocks(255298, s2, c2);
        require((r2 == std::vector<int>{22, 4, 4, 30}),
                "uncapped 4-class packing preserves exact proportional floor [22, 4, 4, 30]");
    }

    // Water-filling single-class cap + byte redistribution into uncapped class.
    {
        const std::vector<size_t> sizes{1000, 4000};
        const std::vector<size_t> weights{1, 10};
        const auto uncapped = tqllm::host_tier_pack_class_blocks(45000, sizes, weights);
        const auto capped = tqllm::host_tier_pack_class_blocks(45000, sizes, weights, {2, 100});
        require(uncapped[0] > 2 && capped[0] == 2 && capped[1] == 10 &&
                size_t(capped[0]) * sizes[0] + size_t(capped[1]) * sizes[1] <= 45000,
                "water-filling cap clamps small class within budget");
        const auto redist = tqllm::host_tier_pack_class_blocks(46000, sizes, weights, {2, 100});
        require(redist[0] == 2 && redist[1] == 11,
                "bytes freed by capped class redistribute to uncapped class");
        const auto all_cap = tqllm::host_tier_pack_class_blocks(100000, sizes, weights, {2, 3});
        require(all_cap[0] == 2 && all_cap[1] == 3, "all-classes-capped returns exact caps");
    }

    // Multi-class simultaneous capping is order-independent.
    {
        const std::vector<size_t> sizes_a{1000, 2000, 4000};
        const std::vector<size_t> weights_a{10, 10, 10};
        const std::vector<int> caps_a{3, 4, 100};
        const auto ra = tqllm::host_tier_pack_class_blocks(50000, sizes_a, weights_a, caps_a);
        const std::vector<size_t> sizes_b{2000, 1000, 4000};
        const std::vector<size_t> weights_b{10, 10, 10};
        const std::vector<int> caps_b{4, 3, 100};
        const auto rb = tqllm::host_tier_pack_class_blocks(50000, sizes_b, weights_b, caps_b);
        require(ra[0] == 3 && ra[1] == 4 && rb[1] == 3 && rb[0] == 4 && ra[2] == rb[2] && ra[2] == 9,
                "simultaneous multi-class capping is order-independent and redistributes remaining bytes");
    }
}

static void test_trim_chunk_plan_and_small_host_caps() {
    // 1) Partial-RAM tail slack trimming converts reclaimed bytes into extra chunks up to max_needed_chunks.
    {
        constexpr size_t kRaw = 512u * 1024u * 1024u;
        constexpr size_t kAlign = 2u * 1024u * 1024u;
        constexpr size_t kPacked = 503u * 1024u * 1024u;  // aligns up to 504 MiB
        constexpr size_t kSlot = 10u * 1024u * 1024u;
        const auto tr = tqllm::host_tier_trim_chunk_plan(
            kRaw, 63, size_t(63) * kRaw, kPacked, kSlot, kAlign, /*all_capped=*/false, /*max_needed_chunks=*/110);
        require(tr.trimmed && tr.chunk_bytes == 504u * 1024u * 1024u && tr.elastic_chunks == 64 &&
                tr.want_bytes == 64u * tr.chunk_bytes,
                "partial-RAM tail trim shrinks chunk to 504 MiB and adds 1 chunk inside want_bytes");
    }

    // 2) All-classes-capped surplus-RAM rank (e.g. EXL3 1.75bpw on 96 GiB): NEVER inflates elastic_chunks!
    {
        constexpr size_t kRaw = 512u * 1024u * 1024u;
        constexpr size_t kAlign = 2u * 1024u * 1024u;
        constexpr size_t kPacked = 289u * 1024u * 1024u;  // aligns up to 290 MiB
        constexpr size_t kSlot = 12u * 1024u * 1024u;
        const auto tr = tqllm::host_tier_trim_chunk_plan(
            kRaw, 157, size_t(157) * kRaw, kPacked, kSlot, kAlign, /*all_capped=*/true, /*max_needed_chunks=*/157);
        require(tr.trimmed && tr.chunk_bytes == 290u * 1024u * 1024u && tr.elastic_chunks == 157 &&
                tr.want_bytes == 157u * tr.chunk_bytes,
                "all-capped chunk trim preserves elastic_chunks and reduces pinned RAM instead of inflating");
    }

    // 3) Single-class tier leaves class_caps disabled (all_capped == false).
    {
        const std::vector<size_t> single{10000, 10000, 10000};
        const std::vector<int> vram{50, 50, 50};
        const auto p = HostExpertTier::pack_chunk(single, 100000, 64, vram, 1.0, 20);
        require(!p.all_capped && p.total_blocks == 10,
                "single-class tier skips inter-class caps and fills full chunk");
    }

    // 4) Tiny-deficit / full-VRAM class on a small (< 32-chunk) host floors effective deficit at 32 so
    //    cap * target_chunks >= 32 (does not break per-class min_blocks == 32).
    {
        const std::vector<size_t> two{4096, 8192};
        const std::vector<int> vram{64, 8};  // layer 0 full in VRAM (def 1 -> cap 2); layer 1 def 56 -> cap 4
        const auto p = HostExpertTier::pack_chunk(two, 32 * 1024, 64, vram, 1.0, /*target_chunks=*/16);
        require(p.per_layer[0] == 2 && p.per_layer[1] == 3 && !p.all_capped,
                "small-host tiny-deficit class stays viable without over-capping");
        // Verify cap allows >= 2 blocks/chunk when target_chunks=16 (ceil(32/16) == 2), and flags all_capped.
        const auto p_big = HostExpertTier::pack_chunk(two, 1024 * 1024, 64, vram, 1.0, /*target_chunks=*/16);
        require(p_big.per_layer[0] == 2 && p_big.per_layer[1] == 4 && p_big.all_capped &&
                size_t(p_big.per_layer[0]) * 16u >= 32u,
                "full-VRAM class caps at ceil(32 / 16) == 2 blocks/chunk on 16-chunk host");
    }
}

static void test_coalesced_tier_end_to_end() {
    // Default args (max_class_ratio = 1.0, target_chunks = 0) keep layer_bytes == block_bytes.
    {
        const std::vector<size_t> lbytes{4096, 4608, 8192, 8704, 2048};
        std::vector<char> mem(64 * 1024, 0);
        HostExpertTier def_tier(5, 32, lbytes, mem.data(), mem.size(),
                                [&](int l, int e, char * dst) { std::memset(dst, char(e), lbytes[size_t(l)]); }, 1);
        for (int l = 0; l < 5; ++l) {
            require(def_tier.layer_bytes(l) == lbytes[size_t(l)] && def_tier.block_bytes(l) == lbytes[size_t(l)],
                    "default args keep block_bytes == layer_bytes");
        }
    }

    // 5 distinct sizes -> coalesces {4096, 4608} -> 4608, {8192, 8704} -> 8704, {2048} -> 2048.
    const std::vector<size_t> lbytes{4096, 4608, 8192, 8704, 2048};
    constexpr int kExperts = 128;
    const std::vector<int> vram2{10, 10, 10, 10, 88};  // layer 4 deficit = 40 -> cap = ceil(40 / 20) = 2
    constexpr int kTargetChunks = 20;
    constexpr size_t kChunkRaw = 64 * 1024;
    const auto pk = HostExpertTier::pack_chunk(lbytes, kChunkRaw, kExperts, vram2, 1.18, kTargetChunks);
    require(pk.per_layer[4] <= 2 && pk.per_layer[0] == pk.per_layer[1] && pk.per_layer[2] == pk.per_layer[3] &&
            pk.per_layer[0] > 0 && pk.per_layer[2] > 0 && pk.packed_bytes > 0 && pk.packed_bytes <= kChunkRaw,
            "coalesced pack_chunk groups pools and enforces cap on small class");
    const auto trim_pk = HostExpertTier::pack_chunk(lbytes, pk.packed_bytes, kExperts, vram2, 1.18, kTargetChunks);
    require(trim_pk.per_layer == pk.per_layer && trim_pk.total_blocks == pk.total_blocks,
            "trimming chunk to packed_bytes preserves exact per-class block counts");

    std::vector<char> c0(pk.packed_bytes, 0), c1(pk.packed_bytes, 0);
    HostExpertTier tier(5, kExperts, lbytes, nullptr, 0,
                        [&](int l, int e, char * dst) {
                            // Write exact layer_bytes[l] (NOT padded block_bytes[l]) to verify staging bounds.
                            std::memset(dst, char((l + 1) * 16 + (e & 15)), lbytes[size_t(l)]);
                        },
                        2, pk.packed_bytes, 2, kExperts, vram2, 1.18, kTargetChunks);
    tier.set_track_unique_reads(true);
    tier.attach(0, c0.data());
    tier.attach(1, c1.data());
    require(tier.layer_bytes(0) == 4096 && tier.block_bytes(0) == 4608,
            "merged smaller layer exposes exact layer_bytes < padded block_bytes");
    require(tier.layer_bytes(1) == 4608 && tier.block_bytes(1) == 4608,
            "pool max layer has layer_bytes == block_bytes");
    require(tier.layer_per_chunk(0) == pk.per_layer[0] && tier.layer_per_chunk(4) == pk.per_layer[4],
            "layer_per_chunk matches pack_chunk");

    // 1) prepare_scan_lot exact staging stride (n * layer_bytes(0) = n * 4096, NOT n * 4608).
    tier.set_frequency_admission(true);
    std::vector<char> exact_stg;
    std::vector<const char *> ptrs;
    int budget = 0;
    std::vector<uint8_t> none_mask(kExperts, 0);
    const bool staged = tier.prepare_scan_lot(
        0, {1, 2, 3}, &none_mask, /*allow_free_without_mask=*/false, budget,
        [&](size_t n) { exact_stg.assign(n * lbytes[0], 0); return exact_stg.data(); }, ptrs);
    tier.unpin_all();
    require(staged && ptrs.size() == 3 &&
            ptrs[0] == exact_stg.data() && ptrs[1] == exact_stg.data() + lbytes[0] &&
            ptrs[2] == exact_stg.data() + 2u * lbytes[0] &&
            ptrs[2][lbytes[0] - 1] == char(16 + 3),
            "prepare_scan_lot uses exact layer_bytes stride for staging");
    require(tier.stats().stream_read_bytes == 3u * lbytes[0],
            "stream_read_bytes accounts exact layer_bytes");
    require(tier.unique_read_stats().req_bytes == 3u * lbytes[0],
            "unique_read_stats accounts exact layer_bytes");

    // 2) Cross-layer sharing within the coalesced {0, 1} pool + exact load_bytes.
    const int pool_cap = tier.class_active_blocks(0);
    require(pool_cap == 2 * pk.per_layer[0] && pool_cap >= 4, "coalesced pool combines both chunks");
    std::vector<int> l0_ids;
    l0_ids.reserve(size_t(pool_cap));
    for (int i = 0; i < pool_cap; ++i) l0_ids.push_back(i);
    tier.ensure(0, l0_ids, no_fence);
    tier.unpin_all();
    tier.complete(tier.mark() + 1);
    require(tier.layer_resident(0) == pool_cap &&
            tier.stats().load_bytes == uint64_t(pool_cap) * uint64_t(lbytes[0]),
            "layer 0 uses full shared coalesced pool and accounts exact load_bytes");

    // 3) CpuLaneFetch on smaller merged layer 0 (bypass miss into scratch).
    HostExpertTier::CpuLaneFetch f{};
    tier.begin_cpu_lane_fetch(0, {0, 60}, no_fence, f, /*is_decode=*/true);
    tier.finish_cpu_lane_fetch(f);
    require(f.ptrs[0] && f.ptrs[1] && f.ptrs[0][lbytes[0] - 1] == char(16) &&
            f.ptrs[1][lbytes[0] - 1] == char(16 + (60 & 15)),
            "begin/finish_cpu_lane_fetch handles merged smaller layer cleanly");
    tier.unpin_all();

    // 4) begin_read_into / finish_read_into & synchronous read_into on smaller merged layer 0:
    //    exact stage_stride == layer_bytes(0) accepted; stage_stride < layer_bytes(0) throws.
    {
        std::vector<char> ri_buf(2u * lbytes[0], 0);
        HostExpertTier::ReadIntoJob job{};
        bool threw = false;
        try {
            tier.begin_read_into(0, {70, 71}, ri_buf.data(), lbytes[0] - 1u, /*admit_free=*/false, job);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        require(threw, "begin_read_into rejects stage_stride < layer_bytes(0)");

        const uint64_t sb_ri = tier.stats().stream_read_bytes;
        tier.begin_read_into(0, {70, 71}, ri_buf.data(), lbytes[0], /*admit_free=*/false, job);
        tier.finish_read_into(job);
        require(job.ptrs[0] == ri_buf.data() && job.ptrs[1] == ri_buf.data() + lbytes[0] &&
                ri_buf[lbytes[0] - 1] == char(16 + (70 & 15)) &&
                ri_buf[2u * lbytes[0] - 1] == char(16 + (71 & 15)) &&
                tier.stats().stream_read_bytes == sb_ri + 2u * lbytes[0],
                "begin/finish_read_into writes exact layer_bytes(0) stride and stream_read_bytes");

        const uint64_t sb_before = tier.stats().stream_read_bytes;
        std::vector<char> ri_sync(lbytes[0], 0);
        tier.read_into(0, {72}, {ri_sync.data()});
        require(ri_sync[lbytes[0] - 1] == char(16 + (72 & 15)) &&
                tier.stats().stream_read_bytes == sb_before + lbytes[0],
                "read_into writes exact layer_bytes(0) stride and updates stream_read_bytes");
    }

    // 5) demote on smaller merged layer 0 accounts exact layer_bytes(0) in demote_bytes.
    {
        tier.set_frequency_admission(false);
        const uint64_t db_before = tier.stats().demote_bytes;
        char * dptr = tier.demote(0, 99, no_fence);
        require(dptr != nullptr && tier.stats().demote_bytes == db_before + lbytes[0],
                "demote on merged smaller layer accounts exact layer_bytes(0)");
        std::memset(dptr, char(0x5A), lbytes[0]);
        tier.unpin_all();
        tier.complete(tier.mark() + 1);
        const char * found = tier.find(0, 99);
        require(found == dptr && found[lbytes[0] - 1] == char(0x5A),
                "demoted expert on merged smaller layer is retrievable via find()");
    }
}

// Qwen4-35B TQX_M: 11 layers of 1.32 MB experts, 29 of 1.45 MB. A tier of 525 blocks split by bytes gave the 11 layers 144
// blocks, fewer than one layer call can miss (256): the server stopped at its warm-up ("tier too small").
static void test_base_floor_per_class() {
    std::vector<size_t> lb(40, 1454080);
    for (int l : {0, 1, 2, 3, 4, 5, 6, 36, 37, 38, 39}) lb[size_t(l)] = 1323008;
    const auto none = [](int, int, char *) {};
    const auto fewest = [&](size_t bytes) {
        std::vector<char> mem(1);  // the split only: no block is touched
        tqllm::HostExpertTier t(40, 256, lb, mem.data(), bytes, none, 1);
        size_t used = 0; for (int l : {0, 7}) used += size_t(t.class_active_blocks(l)) * t.block_bytes(l);
        require(used <= bytes, "the classes' blocks stay inside the memory");
        return std::min(t.class_active_blocks(0), t.class_active_blocks(7));
    };
    require(fewest(512 * size_t(1454080)) >= 256, "the smallest tier holds a whole layer of each size class");
    require(fewest(900 * size_t(1454080)) >= 256, "a tier below the even split holds a whole layer of each size class");
    // three sizes, one of them in a single layer (TQ_XS), and seven (Flash-Next IQ3_S): the least memory is a layer of each
    for (const std::vector<size_t> & sizes : {std::vector<size_t>{1100, 1228, 1356}, {1475, 1675, 1825, 1925, 2125, 2275, 2600}}) {
        std::vector<size_t> many(40, sizes[0]); std::copy(sizes.begin(), sizes.end(), many.end() - long(sizes.size()));
        const size_t least = tqllm::HostExpertTier::least_bytes(many, 256);
        std::vector<char> m(1);
        tqllm::HostExpertTier t(40, 256, many, m.data(), least, none, 1), below(40, 256, many, m.data(), least - 1, none, 1);
        int few = 1 << 30, few_below = 1 << 30;
        for (int l = 0; l < 40; ++l) few = std::min(few, t.class_active_blocks(l)), few_below = std::min(few_below, below.class_active_blocks(l));
        require(few == 256 && few_below < 256, "least_bytes is the smallest memory with a whole layer of every size class");
    }
    std::vector<char> mem(1);
    const size_t big = 5000 * size_t(1454080);
    tqllm::HostExpertTier t(40, 256, lb, mem.data(), big, none, 1);
    const auto even = tqllm::HostExpertTier::class_blocks_for(lb, big);
    require(t.class_active_blocks(0) == even[0] && t.class_active_blocks(7) == even[7], "a large tier keeps its split by bytes");
}

static void test_per_expert_sized_classes() {
    // 2 layers x 24 experts, mixed sizes: 8 large (6144 B), 8 medium (4096 B), 8 small (2048 B) on layer 0;
    // 12 medium (4096 B) + 12 small (2048 B) on layer 1. Widest per layer = 6144 / 4096.
    constexpr int kLayers = 2, kExp = 24;
    std::vector<tqllm::SizedSlots::Size> s0, s1;
    for (int e = 0; e < kExp; ++e) {
        const uint32_t p0 = (e < 8) ? 2048u : ((e < 16) ? 1536u : 512u);
        const uint32_t p1 = (e < 8) ? 2048u : ((e < 16) ? 1536u : 512u);
        const uint32_t p2 = (e < 8) ? 2048u : ((e < 16) ? 1024u : 1024u);
        s0.push_back({p0, p1, p2});  // totals: 6144, 4096, 2048
        const uint32_t q = (e < 12) ? 1536u : 512u;
        const uint32_t q2 = (e < 12) ? 1024u : 1024u;
        s1.push_back({q, q, q2});    // totals: 4096, 2048
    }
    const std::vector<std::shared_ptr<const tqllm::SizedSlots>> layer_sized{
        std::make_shared<const tqllm::SizedSlots>(s0, 2),
        std::make_shared<const tqllm::SizedSlots>(s1, 2),
    };
    const std::vector<size_t> layer_bytes{6144u, 4096u};
    constexpr size_t kChunk = 64u * 1024u;

    const auto pk_uniform = HostExpertTier::pack_chunk(layer_bytes, kChunk);
    const auto pk_sized = HostExpertTier::pack_chunk(layer_bytes, kChunk, 0, {}, 1.0, 0, layer_sized);
    require(pk_sized.per_class.size() == 3 && pk_sized.total_blocks > pk_uniform.total_blocks &&
            pk_sized.per_layer[0] > 0 && pk_sized.per_layer[1] > 0,
            "per-expert sized classes pack strictly more blocks per chunk than widest-slot uniform classes");

    // Coalescing ratio merges close sizes and upward-merges tiny outlier classes.
    {
        std::vector<tqllm::SizedSlots::Size> s_out;
        for (int e = 0; e < 48; ++e) {
            const uint32_t b = (e == 0) ? 10000u : ((e < 24) ? 5000u : 4500u);
            s_out.push_back({b, 0u, 0u});
        }
        const auto ec = tqllm::host_tier_build_expert_classes(
            1, 48, {10000u}, {std::make_shared<const tqllm::SizedSlots>(s_out, 2)}, 1.15);
        require(ec.per_expert && ec.sizes.size() == 1 && ec.sizes[0] == 10000u && ec.expert_counts[0] == 48u,
                "single-expert outlier merges upward cleanly when ratio coalescing is enabled");
    }

    // End-to-end HostExpertTier lifecycle with per-expert classes (3 distinct classes on layer 0, 2 on layer 1).
    auto load_fn = [&](int l, int e, char * dst) {
        const size_t b = tqllm::SizedSlots::total(layer_sized[size_t(l)]->of(e));
        std::memset(dst, char((l + 1) * 32 + e), b);
    };
    std::vector<char> c0(kChunk, 0), c1(kChunk, 0);
    HostExpertTier tier(kLayers, kExp, layer_bytes, nullptr, 0, load_fn, 2, kChunk, 2,
                        kExp, {4, 4}, 1.0, 2, layer_sized);
    tier.set_part_loader(3, [&](int l, int e, int part, char * dst) {
        const auto & sz = layer_sized[size_t(l)]->of(e);
        const size_t off = (part > 0 ? size_t(sz[0]) : 0u) + (part > 1 ? size_t(sz[1]) : 0u);
        std::memset(dst + off, char((l + 1) * 32 + e), sz[size_t(part)]);
    });
    tier.set_track_unique_reads(true);
    tier.attach(0, c0.data());
    tier.attach(1, c1.data());
    require(tier.has_expert_classes() && tier.classes() == 3 &&
            tier.block_bytes(0, 0) == 6144u && tier.block_bytes(0, 10) == 4096u && tier.block_bytes(0, 20) == 2048u &&
            tier.expert_payload_bytes(0, 20) == 2048u && tier.layer_bytes(0) == 6144u,
            "per-expert tier maps each expert to its exact size class");

    // 1) ensure across all 3 size classes in one call + exact load_bytes + held_run stops at class boundary.
    tier.ensure(0, {0, 1, 10, 20}, no_fence);
    tier.unpin_all();
    tier.complete(tier.mark() + 1);
    require(tier.layer_resident(0) == 4 &&
            tier.stats().load_bytes == uint64_t(6144u + 6144u + 4096u + 2048u),
            "ensure across mixed classes charges exact compact load_bytes");
    require(tier.held_run(0, {0, 1, 10}, 0, 3) == 2,
            "held_run does not merge contiguous blocks from different size classes");
    for (int e : {0, 1, 10, 20}) {
        const char * p = tier.peek_ptr(0, e);
        const size_t b = tier.expert_payload_bytes(0, e);
        require(p && p[0] == char(32 + e) && p[b - 1] == char(32 + e),
                "ensured expert bytes match across all 3 classes");
    }

    // 2) pin_ram_hits_ext + unpin_ext_blocks across all 3 classes via tagged handles.
    std::vector<const char *> hit_ptrs;
    std::vector<int> ext_blks;
    tier.pin_ram_hits_ext(0, {0, 10, 20, 21}, hit_ptrs, ext_blks);
    require(hit_ptrs[0] && hit_ptrs[1] && hit_ptrs[2] && !hit_ptrs[3] && ext_blks.size() == 3,
            "pin_ram_hits_ext returns tagged handles across multiple classes");
    tier.unpin_ext_blocks(0, ext_blks);

    // 3) begin/finish_cpu_lane_fetch mixing RAM hits + disk misses across classes.
    HostExpertTier::CpuLaneFetch fetch{};
    tier.begin_cpu_lane_fetch(0, {0, 2, 11, 21}, no_fence, fetch, /*is_decode=*/true);
    tier.finish_cpu_lane_fetch(fetch);
    for (size_t i = 0; i < fetch.ids.size(); ++i) {
        const int e = fetch.ids[i];
        const size_t b = tier.expert_payload_bytes(0, e);
        require(fetch.ptrs[i] && fetch.ptrs[i][b - 1] == char(32 + e),
                "cpu_lane_fetch loads and returns exact compact experts across classes");
    }
    tier.unpin_all();

    // 4) begin/finish_read_into mixing hits + admissions across classes + unpin_ext_blocks.
    HostExpertTier::ReadIntoJob job{};
    std::vector<char> stage(4u * 6144u, 0);
    tier.begin_read_into(0, {10, 3, 12, 22}, stage.data(), 6144u, /*admit_free=*/true, job);
    tier.finish_read_into(job);
    require(job.ext_blocks.size() == 4, "begin/finish_read_into admits and ext-pins across all 3 classes");
    for (size_t i = 0; i < job.ids.size(); ++i) {
        const int e = job.ids[i];
        const size_t b = tier.expert_payload_bytes(0, e);
        require(job.ptrs[i] && job.ptrs[i][b - 1] == char(32 + e),
                "read_into populates exact compact bytes across classes");
    }
    tier.unpin_ext_blocks(0, job.ext_blocks);

    // 5) demote into smallest class + exact demote_bytes + detach/attach roundtrip.
    const uint64_t db0 = tier.stats().demote_bytes;
    char * dp = tier.demote(0, 23, no_fence);
    require(dp && tier.stats().demote_bytes == db0 + 2048u, "demote charges exact compact expert bytes");
    std::memset(dp, char(0x7B), 2048u);
    tier.unpin_all();
    tier.complete(tier.mark() + 1);
    const char * got23 = tier.find(0, 23);
    require(got23 == dp && got23[2047] == char(0x7B), "demoted small-class expert is retrievable");

    char * d1 = tier.detach(1);
    require(d1 == c1.data() && tier.attached_chunks() == 1, "detach works with per-expert classes");
    tier.attach(1, d1);
    require(tier.attached_chunks() == 2, "re-attach works with per-expert classes");

    // 6) Exact per-expert backing bytes, least_bytes / full_base_bytes with layer_sized,
    //    sized_slot_compact_plane, host_tier_elastic_meta_chunks, and outlier-safe class_active_blocks.
    const size_t expect_l0_b = 8u * 6144u + 8u * 4096u + 8u * 2048u;
    const size_t expect_l1_b = 12u * 4096u + 12u * 2048u;
    require(tier.layer_backing_bytes(0) == expect_l0_b && tier.layer_backing_bytes(1) == expect_l1_b,
            "layer_backing_bytes returns exact sum across per-expert classes");
    require(HostExpertTier::least_bytes(layer_bytes, kExp, layer_sized) == (8u * 6144u + 12u * 4096u + 12u * 2048u),
            "least_bytes with layer_sized sums max per-layer class counts");
    const size_t fbb = HostExpertTier::full_base_bytes(
        layer_bytes, kChunk, 3u * kChunk, kChunk, 2, kExp, 1.0, layer_sized);
    require(fbb >= kChunk && fbb <= 3u * kChunk, "full_base_bytes accepts layer_sized");
    size_t po = 0, pb = 0;
    tqllm::sized_slot_compact_plane(layer_sized[0].get(), 10, 2, 999u, 888u, po, pb);
    require(po == 1536u + 1536u && pb == 1024u, "sized_slot_compact_plane computes exact compact offset/bytes");
    tqllm::sized_slot_compact_plane(nullptr, 10, 2, 999u, 888u, po, pb);
    require(po == 999u && pb == 888u, "sized_slot_compact_plane falls back to uniform defaults when null");
    require(tqllm::host_tier_elastic_meta_chunks(40, 2, 2, kChunk, 10, layer_bytes, 1000) == 60 &&
            tqllm::host_tier_elastic_meta_chunks(40, 1, 1, kChunk, 10, layer_bytes, 1000) == 40,
            "host_tier_elastic_meta_chunks adds +50% multi-GPU headroom");

    // 7) SizedSlots::mean_bytes(), LayerBankBytes::mean(), HostExpertTier::effective_coverage(), and layers_viable().
    require(layer_sized[0]->mean_bytes() == expect_l0_b / size_t(kExp) &&
            layer_sized[1]->mean_bytes() == expect_l1_b / size_t(kExp),
            "SizedSlots::mean_bytes returns exact mean payload bytes across all experts");
    {
        const tqllm::LayerBankBytes lbb{6144u, layer_sized[0]};
        require(lbb.mean(kExp) == layer_sized[0]->mean_bytes(),
                "LayerBankBytes::mean delegates to SizedSlots::mean_bytes");
        const size_t exact_total = expect_l0_b + expect_l1_b;
        const auto cov_exact = tier.effective_coverage(exact_total, exact_total / 4u);
        require(cov_exact.total_bytes == exact_total && cov_exact.vram_bytes == exact_total / 4u,
                "effective_coverage preserves raw totals when tier backing equals payload sum");
        // Simulate 10% coalescing slack: raw payload is lower than tier backing, so vram scales proportionally.
        const size_t raw_smaller = (exact_total * 10u) / 11u;
        const size_t raw_vram = raw_smaller / 2u;
        const auto cov_scaled = tier.effective_coverage(raw_smaller, raw_vram);
        require(cov_scaled.total_bytes == exact_total &&
                cov_scaled.vram_bytes >= exact_total / 2u - 2u &&
                cov_scaled.vram_bytes <= exact_total / 2u + 2u,
                "effective_coverage scales VRAM bytes proportionally into tier-backing units");
        // Edge cases: raw_vram >= raw_total clamps safely without double->size_t UB; raw_total == 0 or > backing clamps symmetrically.
        const auto cov_clamp = tier.effective_coverage(raw_smaller, raw_smaller * 2u);
        require(cov_clamp.total_bytes == exact_total && cov_clamp.vram_bytes == exact_total,
                "effective_coverage clamps raw_vram >= raw_total to eff_total_b");
        const auto cov_zero = tier.effective_coverage(0u, 1234u);
        require(cov_zero.total_bytes == exact_total && cov_zero.vram_bytes == 1234u,
                "effective_coverage handles raw_total == 0 without dividing by zero");
        const auto cov_gt = tier.effective_coverage(exact_total * 2u, exact_total * 3u);
        require(cov_gt.total_bytes == exact_total * 2u && cov_gt.vram_bytes == exact_total * 2u,
                "effective_coverage clamps raw_vram symmetrically when raw_total > tier backing");
        const int min_act = std::min(tier.class_active_blocks(0), tier.class_active_blocks(1));
        require(tier.layers_viable(min_act), "layers_viable accepts attached tier at exact active-block threshold");
        require(!tier.layers_viable(min_act + 1), "layers_viable rejects when any active layer falls below min_class_blocks");
        // Tier with an inactive (0-byte) layer must skip layer 0 and only check active layer 1.
        std::vector<char> sparse_buf(kChunk, 0);
        tqllm::HostExpertTier sparse_tier(
            2, kExp, {0u, 4096u}, nullptr, 0, [](int, int, char *) {}, 1, kChunk, 1);
        sparse_tier.attach(0, sparse_buf.data());
        require(sparse_tier.layers_viable(sparse_tier.class_active_blocks(1)) &&
                !sparse_tier.layers_viable(sparse_tier.class_active_blocks(1) + 1),
                "layers_viable skips inactive 0-byte layers and enforces active layers");
    }

    // Saturated small outlier class (cnt=2, active >= 2) must not throttle class_active_blocks(layer),
    // while an unsaturated outlier class (active=1 < cnt=2) must still bound class_active_blocks safely.
    {
        constexpr int kOutE = 64;
        std::vector<tqllm::SizedSlots::Size> so;
        for (int e = 0; e < kOutE; ++e) {
            const uint32_t b = (e < 2) ? 8192u : 2048u;
            so.push_back({0u, b, 0u});
        }
        const std::vector<std::shared_ptr<const tqllm::SizedSlots>> osz{
            std::make_shared<const tqllm::SizedSlots>(so, 2),
        };
        const size_t oc_b = 65536u;  // 1 block of 8192 + 28 blocks of 2048 per chunk
        std::vector<char> m0(oc_b, 0), m1(oc_b, 0);
        HostExpertTier ot(1, kOutE, {8192u}, nullptr, 0,
                          [](int, int, char * dst) { std::memset(dst, 0, 2048u); },
                          1, oc_b, 2, 0, {}, 1.0, 2, osz);
        ot.attach(0, m0.data());
        require(ot.class_active_blocks(0) == 1,
                "unsaturated small outlier class (1/2 experts covered) still bounds class_active_blocks safely");
        ot.attach(1, m1.data());
        require(ot.class_active_blocks(0) == 56,
                "saturated small outlier class (2/2 experts covered) does not throttle class_active_blocks");

        // Outlier class with pop=2 < min_class_blocks=32 must saturate in 2 chunks (not 32) under
        // host_tier_min_chunks_for_classes, and class_caps must cap it at pop=2 (all_capped=true).
        const auto op = HostExpertTier::pack_chunk({8192u}, oc_b, kOutE, {16}, 1.0, 2, osz);
        require(op.per_expert && op.per_class == std::vector<int>({1, 24}) &&
                    op.class_expert_counts == std::vector<size_t>({2u, 62u}) && op.all_capped,
                "pack_chunk exposes per_expert class counts and caps outlier class at its population");
        require(tqllm::host_tier_min_chunks_for_classes(32u, size_t(op.total_blocks), op.per_class,
                                                        op.class_expert_counts, 32u) == 2,
                "host_tier_min_chunks_for_classes caps outlier class demand at pop=2 (2 chunks, not 32)");
        require(tqllm::host_tier_min_chunks_for_classes(32u, 28u, {0, 28}, {2u, 62u}, 32u) ==
                    std::numeric_limits<int>::max(),
                "host_tier_min_chunks_for_classes still rejects zero-block active outlier class");
        require(ot.layer_has_compact_blocks(0) && !ot.layer_has_compact_blocks(1) &&
                    ot.class_per_chunk(0) == 1 && ot.class_per_chunk(1) == 28 &&
                    ot.layer_class_ids(0) == std::vector<int>({0, 1}),
                "HostExpertTier exposes per-layer compact flag, class_per_chunk, and layer_class_ids");
    }
}

int main() {
    try {
        test_base_floor_per_class();
        test_coalesce_and_class_blocks();
        test_pack_class_blocks_proportional_and_caps();
        test_trim_chunk_plan_and_small_host_caps();
        test_coalesced_tier_end_to_end();
        test_per_expert_sized_classes();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "host_expert_tier_coalesce: FAIL %s\n", e.what());
        return 1;
    }
    std::printf("host_expert_tier_coalesce: ok\n");
    return 0;
}
