// Host RAM expert tier (src/experts/host_expert_tier.hpp): block bookkeeping and parallel reads, no GPU.
//   T1 least recently used block goes first; a hit refreshes it
//   T2 a block a copy may still read (touched or released in an epoch that has not completed) is not reused without a fence
//   T3 blocks pinned in one cache call are never taken by it; with every block pinned a take is refused (-1)
//   T4 a released block is reused only after its epoch completes, and is then taken before more recently used blocks
//   T4b a released expert stays held until its block is needed (no copy back on a bank eviction, no second read)
//   T5 ensure() reads each missing expert once, in parallel, and a failed read leaves no block behind
//   T6 demote() takes a block only for an expert not held
//   T10 fit_tier_chunks: detaches from the last chunk until `need` is available, attaches while one more chunk leaves it
//   T9 elastic chunks: detached chunks hold nothing; an attached chunk's blocks live in its memory; detach drops exactly its
//      experts (the base blocks keep theirs) and refuses while one of its blocks is pinned
#include "host_expert_tier.hpp"
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using tqllm::HostTierIndex; using tqllm::HostExpertTier;
static void require(bool ok, const std::string & why) { if (!ok) throw std::runtime_error(why); }
static const std::function<void()> no_fence;

static void lru_order() {
    HostTierIndex t(2, 8, 3);
    for (int e = 0; e < 3; ++e) require(t.take(0, e, no_fence) >= 0, "three free blocks");
    t.unpin_all(); t.complete(t.mark() + 1);  // the fills' copies are done
    require(t.find(0, 0) >= 0, "expert 0 held");  // 0 is now the most recent; 1 the least
    t.complete(t.mark() + 1);
    const int b = t.take(1, 5, no_fence);
    require(b >= 0 && t.peek(0, 1) < 0 && t.peek(0, 0) >= 0 && t.peek(0, 2) >= 0, "T1: the least recently used (expert 1) went");
}

static void unfenced_blocks_wait() {
    HostTierIndex t(1, 8, 2);
    require(t.take(0, 0, no_fence) >= 0 && t.take(0, 1, no_fence) >= 0, "two blocks");
    t.unpin_all(); t.mark();  // both were touched in the closed epoch: a copy may still read them
    int fences = 0;
    const int b = t.take(0, 2, [&] { ++fences; });
    require(b >= 0 && fences == 1 && t.stats().fences == 1, "T2: the reuse waited for one fence");
    t.unpin_all(); const uint64_t m = t.mark();
    t.complete(m + 1);  // everything up to the call before is done
    fences = 0; t.mark();
    t.find(0, 2);  // read in the open epoch again
    const int c = t.take(0, 3, [&] { ++fences; });
    require(c >= 0 && fences == 0 && t.peek(0, 2) >= 0, "T2: the block untouched since the completed epoch went without a fence");
    bool threw = false;
    try { t.unpin_all(); t.mark(); t.find(0, 2); t.find(0, 3); t.mark(); (void) t.take(0, 4, no_fence); } catch (const std::logic_error &) { threw = true; }
    require(threw, "T2: an unsafe reuse with no fence given is an error, not a silent overwrite");
}

// T2 a block released in the open epoch (the cache call still holds its copy on the host, unsubmitted) is never reused in
// that call, fence or not: a fence drains only what was submitted (one that also declared the open epoch done let the next
// call overwrite the block under a copy submitted after the fence: test-host-tier-cache, layer 1's bytes in a layer 0 slot)
static void fence_covers_submitted_only() {
    HostTierIndex t(1, 8, 2);
    require(t.take(0, 0, no_fence) >= 0 && t.take(0, 1, no_fence) >= 0, "two blocks");
    t.unpin_all(); t.mark();
    int fences = 0; const auto fence = [&] { ++fences; };
    require(t.find(0, 1) >= 0, "expert 1 read in this call");
    t.release(0, 0);  // its copy to the card is queued in this call
    require(t.take(0, 3, fence) == -1 && fences == 1, "T2: the block released in this call is not reused in it, even after a fence");
    t.unpin_all(); t.mark();  // next call: the released block's copy was submitted before it
    const int b = t.take(0, 4, fence);
    require(b >= 0 && fences == 2, "T2: the next call reuses it after a fence");
}

static void pins_hold() {
    HostTierIndex t(1, 8, 2);
    require(t.take(0, 0, no_fence) >= 0 && t.take(0, 1, no_fence) >= 0, "two blocks");
    require(t.take(0, 2, [] {}) == -1 && t.stats().refused == 1, "T3: every block pinned: refused");
    t.unpin_all(); t.complete(t.mark() + 1);
    t.pin(t.find(0, 0));  // this call's hit
    const int b = t.take(0, 2, no_fence);
    require(b >= 0 && t.peek(0, 0) >= 0 && t.peek(0, 1) < 0, "T3: the pinned hit stays, the other block is taken");
}

static void released_blocks() {
    HostTierIndex t(1, 8, 2);
    require(t.take(0, 0, no_fence) >= 0 && t.take(0, 1, no_fence) >= 0, "two blocks");
    t.unpin_all(); t.complete(t.mark() + 1);
    t.release(0, 0);  // its bytes are being copied to the card in the open epoch
    require(t.peek(0, 0) >= 0 && t.resident() == 2, "T4: released: still held while nothing needs the block");
    int fences = 0;
    const int b = t.take(0, 5, [&] { ++fences; });
    require(b >= 0 && fences == 0 && t.peek(0, 1) < 0 && t.peek(0, 0) >= 0,
            "T4: the release whose copy is unfinished is skipped, the safe resident block is evicted");
    t.unpin_all(); t.complete(t.mark() + 1);
    const int c = t.take(0, 6, no_fence);
    require(c >= 0 && t.peek(0, 0) < 0 && t.peek(0, 5) >= 0, "T4: a completed release is taken before a more recently used block");
}

// T4b inclusive while there is room: an expert released to the GPU stays in its block, so a later bank eviction of it
// demotes nothing (no device-to-host copy) and a later miss finds it without a drive read
static void released_stays() {
    std::vector<char> mem(4 * 64); int reads = 0;
    HostExpertTier tier(1, 8, std::vector<size_t>{64}, mem.data(), mem.size(), [&](int, int e, char * d) { ++reads; std::memset(d, e, 64); }, 1);
    tier.ensure(0, {3}, no_fence); tier.unpin_all();
    tier.release(0, 3);
    require(tier.demote(0, 3, no_fence) == nullptr && tier.stats().demotes == 0, "T4b: an evicted bank expert the tier still holds is not copied back");
    tier.ensure(0, {3}, no_fence); tier.unpin_all();
    require(reads == 1 && tier.find(0, 3)[63] == 3, "T4b: the released expert is found again without a read");
    // A demoted-in-place expert is no longer in VRAM: it must move back to MRU so a still-released expert is evicted first.
    tier.ensure(0, {0, 1, 2}, no_fence); tier.unpin_all();
    tier.release(0, 3);
    tier.release(0, 0);
    require(tier.demote(0, 3, no_fence) == nullptr, "T4b: demote of held expert returns null");
    tier.complete(tier.mark() + 1);
    tier.ensure(0, {4}, no_fence); tier.unpin_all();
    require(tier.peek(0, 3) >= 0 && tier.peek(0, 0) < 0, "T4b: demoted expert restored to MRU; still-released expert evicted first");
}

static void ensure_reads_once() {
    const int L = 2, E = 64, B = 40; const size_t bytes = 4096;
    std::vector<char> mem(size_t(B) * bytes);
    std::atomic<int> loads{0}; std::atomic<bool> fail{false};
    HostExpertTier tier(L, E, std::vector<size_t>(size_t(L), bytes), mem.data(), mem.size(), [&](int l, int e, char * dst) {
        if (fail && e == 13) throw std::runtime_error("drive error");
        ++loads; std::memset(dst, (l * E + e) & 127, bytes);
    }, 8);
    std::vector<int> ids; for (int e = 0; e < 32; ++e) ids.push_back(e);
    tier.ensure(1, ids, no_fence);
    require(loads == 32, "T5: 32 reads");
    for (int e : ids) { const char * p = tier.find(1, e); require(p && p[0] == char((E + e) & 127) && p[bytes - 1] == p[0], "T5: bytes in place"); }
    tier.ensure(1, ids, no_fence);
    require(loads == 32, "T5: held experts are not read again");
    tier.unpin_all(); tier.complete(tier.mark() + 1);
    fail = true; bool threw = false;
    try { tier.ensure(0, {12, 13, 14}, no_fence); } catch (const std::runtime_error &) { threw = true; }
    require(threw && tier.peek(0, 13) < 0 && tier.peek(0, 12) >= 0, "T5: the failed read holds no block, the others stay");
}

// T7 size classes: layers with different expert sizes get their own blocks, the bytes split by their share
static void size_classes() {
    const std::vector<size_t> sizes{100, 300, 100, 0};
    std::vector<char> mem(10000);
    require(HostExpertTier::blocks_for(sizes, mem.size()) == 40 + 20, "T7: the bytes split 2:3 (layer bytes per class): 40 blocks of 100, 20 of 300");
    HostExpertTier tier(4, 8, sizes, mem.data(), mem.size(), [](int l, int e, char * d) { std::memset(d, l * 8 + e, l == 1 ? 300 : 100); }, 2);
    require(tier.classes() == 2 && tier.block_bytes(1) == 300 && tier.block_bytes(2) == 100, "T7: two classes");
    tier.ensure(1, {0, 1}, no_fence); tier.ensure(2, {5}, no_fence);
    require(tier.find(1, 1)[299] == 9 && tier.find(2, 5)[99] == 21 && tier.find(0, 5) == nullptr, "T7: each layer's bytes in its class");
    bool threw = false; try { tier.find(3, 0); } catch (const std::out_of_range &) { threw = true; }
    require(threw, "T7: a layer the tier does not hold is an error");
}

static void demote_once() {
    std::vector<char> mem(4 * 64);
    HostExpertTier tier(1, 8, std::vector<size_t>{64}, mem.data(), mem.size(), [](int, int, char *) {}, 2);
    tier.ensure(0, {1}, no_fence);
    require(tier.demote(0, 1, no_fence) == nullptr, "T6: a held expert is not demoted twice");
    char * d = tier.demote(0, 2, no_fence);
    require(d && tier.peek(0, 2) >= 0 && tier.stats().demotes == 1, "T6: an evicted expert gets a block");
    tier.discard(0, 2);  // the copy failed: the next demand must use the loader
    tier.unpin_all();
    require(tier.find(0, 2) == nullptr && tier.peek(0, 1) >= 0, "T6: a failed demotion is not a tier hit");
    tier.ensure(0, {2}, no_fence);
    require(tier.find(0, 2) != nullptr && tier.stats().loads == 2, "T6: a discarded demotion is reloaded");
}

static void elastic_chunks() {
    const std::vector<size_t> sizes{100, 300};
    std::vector<char> base(2000), c0(2000), c1(2000);  // bytes split 1:3: 5 blocks of 100 + 5 of 300, in the base and per chunk
    HostExpertTier tier(2, 64, sizes, base.data(), base.size(), [](int l, int e, char * d) { std::memset(d, 1 + l * 64 + e, l ? 300 : 100); }, 2,
                        c0.size(), 2);
    require(tier.chunks() == 2 && tier.blocks() == 10 && tier.attached_chunks() == 0, "T9: the chunks start detached (10 base blocks)");
    tier.attach(0, c0.data());
    require(tier.blocks() == 20 && tier.attached(0) && !tier.attached(1), "T9: chunk 0 adds its 10 blocks");
    std::vector<int> ids; for (int e = 0; e < 10; ++e) ids.push_back(e);
    tier.ensure(0, ids, no_fence); tier.unpin_all();
    int held = 0, in_chunk = 0;
    for (int e = 0; e < 10; ++e) if (const char * p = tier.find(0, e)) {
        ++held; require(p[99] == char(1 + e), "T9: the bytes are the expert's");
        in_chunk += p >= c0.data() && p < c0.data() + c0.size();
    }
    require(held == 10 && in_chunk == 5, "T9: 10 layer-0 experts in 5 base + 5 chunk blocks");
    tier.ensure(0, {0}, no_fence);  // pinned
    bool threw = false; try { (void) tier.detach(0); } catch (const std::logic_error &) { threw = true; }
    require(threw, "T9: a chunk with a pinned block is not detached");
    tier.unpin_all();
    require(tier.detach(0) == c0.data() && tier.blocks() == 10 && tier.attached_chunks() == 0, "T9: detach returns the chunk's memory");
    held = 0; for (int e = 0; e < 10; ++e) held += tier.peek(0, e) >= 0;
    require(held == 5, "T9: the base blocks keep their 5 experts, the chunk's 5 are gone");
    for (int e = 10; e < 30; ++e) { tier.complete(tier.mark() + 1); tier.ensure(0, {e}, no_fence); tier.unpin_all(); }
    held = 0;
    for (int e = 0; e < 30; ++e) if (const char * p = tier.find(0, e)) {
        ++held; require(p >= base.data() && p < base.data() + base.size(), "T9: nothing lands in a detached chunk"); }
    require(held == 5, "T9: layer 0 holds its 5 base blocks");
    tier.attach(1, c1.data()); tier.ensure(1, {3, 4, 5}, no_fence); tier.unpin_all();
    require(tier.find(1, 5)[299] == char(1 + 64 + 5) && tier.blocks() == 20, "T9: chunk 1 in use (layer 1's class too)");
}

static void fit_chunks() {
    const std::vector<size_t> sizes{100};
    std::vector<char> base(1000); std::vector<std::vector<char>> mem;
    HostExpertTier tier(1, 64, sizes, base.data(), base.size(), [](int, int e, char * d) { std::memset(d, e, 100); }, 1, 1000, 3);
    long avail = 3500; int allocs = 0, frees = 0;
    auto available = [&] { return uint64_t(avail); };
    auto alloc = [&](size_t b) -> char * { if (long(b) > avail) return nullptr; avail -= long(b); ++allocs; mem.emplace_back(b); return mem.back().data(); };
    auto release = [&](char *) { avail += 1000; ++frees; };
    require(fit_tier_chunks(tier, 1500, available, alloc, release) == 2 && avail == 1500, "T10: two chunks attached, 1500 left");
    require(fit_tier_chunks(tier, 1500, available, alloc, release) == 2 && allocs == 2 && frees == 0, "T10: a second fit changes nothing");
    require(fit_tier_chunks(tier, 2200, available, alloc, release) == 1 && avail == 2500 && tier.attached(0) && !tier.attached(1),
            "T10: a long prompt's need detaches the last attached chunk");
    require(fit_tier_chunks(tier, 3000, available, alloc, release) == 0 && avail == 3500, "T10: a larger need detaches the rest");
    avail = 100;
    require(fit_tier_chunks(tier, 500, available, alloc, release) == 0, "T10: nothing to detach, nothing attached");
    // 64 experts of 100 bytes, 1,000-byte chunks: a chunk is attached only while the experts without a block fill it
    for (const int held : {53, 54, 55, 60, 64}) {
        std::vector<char> most(size_t(held) * 100);
        HostExpertTier full(1, 64, sizes, most.data(), most.size(), [](int, int e, char * d) { std::memset(d, e, 100); }, 1, 1000, 3);
        avail = 100000; allocs = 0;
        require(full.missing_bytes() == size_t(64 - held) * 100, "T10: the bytes without a block");
        require(fit_tier_chunks(full, 500, available, alloc, release) == (held <= 54 ? 1 : 0) && allocs == (held <= 54 ? 1 : 0),
                "T10: " + std::to_string(held) + " of 64 experts held");
        (void) fit_tier_chunks(full, 1000000, available, alloc, release);
    }
}

// held_run: experts read at the start lie one after the other, in the base and in every chunk, and a run ends with its piece
static void held_runs() {
    const std::vector<size_t> sizes{100};
    std::vector<char> base(1600), c0(1600), c1(1600);
    HostExpertTier tier(1, 64, sizes, base.data(), base.size(), [](int, int e, char * d) { std::memset(d, 1 + e, 100); }, 1, 1600, 2);
    tier.attach(0, c0.data()); tier.attach(1, c1.data());
    require(warm_tier(tier, {1}, 64) == 48, "T10b: 48 of 64 experts read");
    std::vector<int> ids(64); std::iota(ids.begin(), ids.end(), 0);
    size_t at = 0; int runs = 0;
    while (at < ids.size()) {
        const size_t n = tier.held_run(0, ids, at, ids.size());
        if (!n) { require(tier.peek(0, ids[at]) < 0, "T10b: 0 only for an expert that is not held"); ++at; continue; }
        const char * p = tier.find(0, ids[at]);
        for (size_t k = 0; k < n; ++k) require(tier.find(0, ids[at + k]) == p + k * 100, "T10b: the experts of a run lie one after the other");
        at += n; ++runs;
    }
    require(runs == 3, "T10b: one run per piece, not " + std::to_string(runs));
    require(tier.held_run(0, ids, 1, 5) == 4 && tier.held_run(0, {0, 2, 3}, 0, 3) == 1, "T10b: a run ends with the asked experts and at a gap");
}

// T11 warm_tier fills every free block, each layer its class's share, reading each expert once and evicting nothing
static void warm_start() {
    const std::vector<size_t> sizes{100, 100, 300};
    std::vector<char> mem(2000); int reads = 0;
    HostExpertTier tier(3, 64, sizes, mem.data(), mem.size(), [&](int l, int e, char * d) { ++reads; std::memset(d, 1 + l * 64 + e, l == 2 ? 300 : 100); }, 2);
    const int room0 = tier.room(0) + tier.room(2);
    require(warm_tier(tier, {1, 1, 1}, 64, 4) == room0 && reads == room0, "T11: every free block read once");
    require(tier.room(0) == 0 && tier.room(1) == 0 && tier.room(2) == 0 && tier.index_stats().evictions == 0, "T11: full, nothing evicted");
    int l0 = 0, l1 = 0; for (int e = 0; e < 64; ++e) { l0 += tier.peek(0, e) >= 0; l1 += tier.peek(1, e) >= 0; }
    require(l0 > 0 && l1 > 0 && (l0 - l1 <= 4 && l1 - l0 <= 4), "T11: the two layers of one class share it");
    require(tier.find(2, 0) && tier.find(2, 0)[299] == char(1 + 128), "T11: the bytes are the expert's");
    require(warm_tier(tier, {1, 1, 1}, 64, 4) == 0, "T11: a full tier reads nothing");
}

static void demote_and_byte_stats() {
    const std::vector<size_t> sizes{100, 300};
    std::vector<char> mem(1200);
    HostExpertTier tier(2, 16, sizes, mem.data(), mem.size(),
                        [](int l, int e, char * d) { std::memset(d, e, l ? 300 : 100); }, 1);
    require(tier.usable_bytes() > 0 && tier.resident_bytes() == 0, "T12: initial usable/resident bytes");
    tier.ensure(0, {0, 1}, {});
    tier.unpin_all();
    require(tier.stats().loads == 2 && tier.stats().load_bytes == 200 && tier.resident_bytes() == 200,
            "T12: ensure tracks load_bytes and resident_bytes");
    require(tier.demote(0, 0, {}) == nullptr && tier.stats().demote_hits == 1 && tier.stats().demote_bytes == 0,
            "T12: demote on resident increments demote_hits without D2H bytes");
    require(tier.demote(1, 3, {}) != nullptr && tier.stats().demotes == 1 && tier.stats().demote_bytes == 300,
            "T12: demote on missing increments demotes and demote_bytes");
    tier.unpin_all();
    std::vector<char> dst(300);
    tier.read_into(1, {4}, {dst.data()});
    require(tier.stats().stream_reads == 1 && tier.stats().stream_read_bytes == 300,
            "T12: read_into tracks stream_read_bytes");
}

static void persistent_read_pool() {
    const std::vector<size_t> sizes{128};
    std::vector<char> mem(64 * 128);
    std::atomic<int> calls{0};
    std::atomic<bool> fail_seven{false};
    HostExpertTier tier(1, 64, sizes, mem.data(), mem.size(),
                        [&](int, int e, char * d) {
                            calls.fetch_add(1, std::memory_order_relaxed);
                            if (fail_seven.load(std::memory_order_relaxed) && e == 37)
                                throw std::runtime_error("injected read error");
                            std::memset(d, e + 1, 128);
                        },
                        4);
    // Repeated batches reuse the same persistent worker pool.
    for (int wave = 0; wave < 4; ++wave) {
        std::vector<int> ids;
        for (int i = 0; i < 8; ++i) ids.push_back(wave * 8 + i);
        tier.ensure(0, ids, {});
        for (int id : ids) require(tier.find(0, id) && tier.find(0, id)[127] == char(id + 1), "T13: pool ensure bytes");
        tier.unpin_all();
    }
    require(calls.load() == 32 && tier.stats().loads == 32, "T13: 32 unique loads across 4 waves");

    // Injected error inside pool rolls back only the failed block and leaves the pool healthy for later calls.
    fail_seven.store(true);
    bool threw = false;
    try { tier.ensure(0, {32, 37, 33, 34}, {}); } catch (const std::runtime_error &) { threw = true; }
    tier.unpin_all();
    require(threw && tier.peek(0, 37) < 0 && tier.peek(0, 32) >= 0 && tier.peek(0, 34) >= 0,
            "T13: ensure error inside pool rolls back only failed expert");
    threw = false;
    try {
        std::vector<char> s0(128), s1(128), s2(128);
        tier.read_into(0, {36, 37, 38}, {s0.data(), s1.data(), s2.data()});
    } catch (const std::runtime_error &) { threw = true; }
    require(threw, "T13: read_into rethrows worker exception");
    fail_seven.store(false);

    // Pool stays healthy and concurrent read_into while ensure holds pool_dispatch_ finishes cleanly inline.
    std::vector<char> buf_a(8 * 128), buf_b(8 * 128);
    std::vector<char *> pa, pb;
    std::vector<int> ia, ib;
    for (int i = 0; i < 8; ++i) {
        ia.push_back(40 + i); pa.push_back(buf_a.data() + size_t(i) * 128);
        ib.push_back(48 + i); pb.push_back(buf_b.data() + size_t(i) * 128);
    }
    std::thread t1([&] { tier.read_into(0, ia, pa); });
    std::thread t2([&] { tier.read_into(0, ib, pb); });
    t1.join();
    t2.join();
    for (int i = 0; i < 8; ++i) {
        require(pa[size_t(i)][0] == char(41 + i) && pb[size_t(i)][127] == char(49 + i), "T13: concurrent read_into exact");
    }
}

static void part_loader_fanout() {
    const std::vector<size_t> sizes{300};
    std::vector<char> mem(16 * 300);
    std::atomic<int> part_calls{0};
    std::atomic<bool> fail_part{false};
    HostExpertTier tier(1, 16, sizes, mem.data(), mem.size(),
                        [](int, int, char *) { throw std::logic_error("whole loader should not run when part loader is set"); },
                        6);
    tier.set_part_loader(3, [&](int, int e, int p, char * dst) {
        part_calls.fetch_add(1, std::memory_order_relaxed);
        if (fail_part.load(std::memory_order_relaxed) && e == 5 && p == 1)
            throw std::runtime_error("part 1 error");
        std::memset(dst + size_t(p) * 100, char(e * 3 + p + 1), 100);
    });
    tier.ensure(0, {0, 1}, {});
    for (int e : {0, 1}) {
        const char * blk = tier.find(0, e);
        require(blk != nullptr, "T14: part-loaded block present");
        for (int p = 0; p < 3; ++p)
            require(blk[p * 100] == char(e * 3 + p + 1) && blk[p * 100 + 99] == char(e * 3 + p + 1), "T14: part bytes exact");
    }
    tier.unpin_all();
    require(part_calls.load() == 6 && tier.stats().loads == 2, "T14: 2 experts x 3 parts = 6 part calls, 2 loads");

    // Failing one part rolls back the whole expert block cleanly.
    fail_part.store(true);
    bool threw = false;
    try { tier.ensure(0, {4, 5, 6}, {}); } catch (const std::runtime_error &) { threw = true; }
    tier.unpin_all();
    require(threw && tier.peek(0, 5) < 0 && tier.peek(0, 4) >= 0 && tier.peek(0, 6) >= 0,
            "T14: part failure drops only the failed expert");
    fail_part.store(false);

    // read_into also fans out across parts.
    std::vector<char> s0(300), s1(300);
    tier.read_into(0, {7, 8}, {s0.data(), s1.data()});
    for (int p = 0; p < 3; ++p)
        require(s0[size_t(p) * 100] == char(7 * 3 + p + 1) && s1[size_t(p) * 100 + 99] == char(8 * 3 + p + 1),
                "T14: read_into part bytes exact");
}

static void frequency_admission_and_bypass() {
    // 2 layers, 32 experts each, capacity = 6 blocks total (3 per layer).
    HostTierIndex idx(2, 32, 6);
    idx.set_frequency_admission(true);
    // Fill all 6 slots and warm them (freq >= 3 each).
    for (int l = 0; l < 2; ++l) {
        for (int e = 0; e < 3; ++e) {
            const int b = idx.try_take_admit(l, e, {});
            require(b >= 0, "T15: initial fill admits into free block");
            idx.credit(l, e, 3);
        }
    }
    idx.unpin_all();
    idx.complete(idx.mark() + 1);
    require(idx.stats().bypassed == 0 && idx.releasable() == 0, "T15: initial state");

    // 1-shot cold miss (freq 0 -> 1) must be rejected (bypass) without evicting any warm resident.
    require(idx.try_take_admit(0, 10, {}) < 0 && idx.stats().bypassed == 1,
            "T15: 1-shot cold miss bypasses when all residents are warm");
    for (int e = 0; e < 3; ++e) require(idx.find(0, e) >= 0, "T15: warm residents untouched after cold bypass");

    // Releasing one VRAM-resident expert marks it releasable; next cold miss takes THAT exact slot without bypass.
    const int b_rel = idx.find(0, 0);
    require(b_rel >= 0, "T15: resident (0,0) found before release");
    idx.release(0, 0);
    idx.unpin_all();
    idx.complete(idx.mark() + 1);
    require(idx.releasable() == 1, "T15: releasable count increments on release");
    const int b_reused = idx.try_take_admit(0, 11, {});
    require(b_reused == b_rel && idx.releasable() == 0 && idx.stats().bypassed == 1,
            "T15: released block is reclaimed first without bypass");
    idx.credit(0, 11, 3);
    idx.unpin_all();
    idx.complete(idx.mark() + 1);

    // Repeated cold expert (credited 5 times) beats lowest-frequency resident and is admitted.
    idx.credit(0, 12, 5);
    const int b_hot = idx.try_take_admit(0, 12, {});
    require(b_hot >= 0, "T15: hot candidate (freq >= resident) is admitted");

    // Per-layer floor: even if layer 1 has lower frequency than layer 0, layer 0 cannot starve layer 1 below floor.
    HostTierIndex idx2(2, 32, 4);
    idx2.set_frequency_admission(true);
    for (int l = 0; l < 2; ++l) {
        for (int e = 0; e < 2; ++e) {
            const int b = idx2.try_take_admit(l, e, {});
            require(b >= 0, "T15: idx2 initial fill");
            idx2.credit(l, e, l == 0 ? 10 : 2);
        }
    }
    idx2.unpin_all();
    idx2.complete(idx2.mark() + 1);
    // Layer 1 has 2 blocks; floor is max(1, 4/(2*2)) = 1. Take 1 from layer 1 -> layer 1 has 1 left.
    idx2.credit(0, 20, 15);
    const int b1 = idx2.try_take_admit(0, 20, {});
    require(b1 >= 0, "T15: first steal from layer 1 above floor succeeds");
    idx2.unpin_all();
    idx2.complete(idx2.mark() + 1);
    // Next high-freq candidate on layer 0 cannot steal layer 1's last floor block (must evict layer 0's own victim).
    idx2.credit(0, 21, 20);
    const int b2 = idx2.try_take_admit(0, 21, {});
    require(b2 >= 0, "T15: layer 0 evicts own block rather than starving layer 1 below floor");
    int l1_left = 0;
    for (int e = 0; e < 2; ++e) l1_left += (idx2.peek(1, e) >= 0);
    require(l1_left >= 1, "T15: layer 1 retains at least floor blocks");

    // Prior-epoch released VRAM-duplicate block:
    // - GPU path (`for_cpu=false`): fences and reclaims the released block BEFORE evicting a live resident.
    // - CPU lane (`for_cpu=true`): NEVER blocks on a GPU fence; bypasses to scratch if no safe block is cold enough.
    HostTierIndex idx3(1, 16, 2);
    idx3.set_frequency_admission(true);
    const int br0 = idx3.try_take_admit(0, 0, {}, /*for_cpu=*/false);
    const int br1 = idx3.try_take_admit(0, 1, {}, /*for_cpu=*/true);
    require(br0 >= 0 && br1 >= 0, "T15: idx3 fill");
    idx3.credit(0, 1, 5);
    idx3.release(0, 0);  // released in epoch 1 (not yet completed!)
    idx3.unpin_all();
    (void)idx3.mark();   // advance to epoch 2 without completing epoch 1
    int fences = 0;
    const int br_cpu = idx3.try_take_admit(0, 2, [&] { ++fences; }, /*for_cpu=*/true);
    require(br_cpu == -1 && fences == 0 && idx3.peek(0, 1) == br1,
            "T15: CPU-lane try_take_admit never fences on in-flight GPU release and preserves hot resident");
    const int br_gpu = idx3.try_take_admit(0, 2, [&] { ++fences; }, /*for_cpu=*/false);
    require(br_gpu == br0 && fences == 1 && idx3.peek(0, 1) == br1,
            "T15: GPU-path try_take_admit fences to reclaim prior-epoch released block instead of evicting live resident");
}

static void chunk_slack_packing() {
    // 13 layers of 11,104,000 B + 7 layers of 13,316,000 B inside a 512 MiB chunk (536,870,912 B):
    // floor allocation leaves 15.11 MB slack; largest-remainder packing fits +1 extra block without exceeding chunk.
    constexpr size_t kChunk = size_t(512) << 20;
    constexpr size_t kA = 11104000u, kB = 13316000u;
    std::vector<size_t> layers(20, kA);
    for (size_t i = 13; i < 20; ++i) layers[i] = kB;
    const auto per_layer = HostExpertTier::class_blocks_for(layers, kChunk);
    const int bA = per_layer[0], bB = per_layer[13];
    const size_t used = size_t(bA) * kA + size_t(bB) * kB;
    require(used <= kChunk && (kChunk - used) < kA,
            "T18: largest-remainder chunk packing leaves less than 1 smallest block wasted");
    require(HostExpertTier::blocks_for(layers, kChunk) == bA + bB && bA + bB == 45,
            "T18: recovered +1 block per 512 MiB chunk (44 -> 45)");
}

static void async_cpu_lane_fetch() {
    // 1 layer, 32 experts, 4096-byte aligned blocks (capacity = 4 blocks in tier).
    constexpr size_t kBlk = 4096;
    const std::vector<size_t> sizes{kBlk};
    std::vector<char> mem(4 * kBlk);
    std::atomic<int> loads{0};
    std::atomic<bool> fail_15{false};
    HostExpertTier tier(1, 32, sizes, mem.data(), mem.size(),
                        [&](int, int e, char * dst) {
                            loads.fetch_add(1, std::memory_order_relaxed);
                            if (fail_15.load(std::memory_order_relaxed) && e == 15)
                                throw std::runtime_error("injected cpu_lane load failure");
                            std::memset(dst, char(e + 1), kBlk);
                        },
                        4);
    tier.set_frequency_admission(true);

    // Warm 4 experts in tier with freq >= 3 (close initial GPU ensure epoch).
    tier.ensure(0, {0, 1, 2, 3}, {});
    tier.unpin_all();
    tier.complete(tier.mark() + 1);
    for (int e = 0; e < 4; ++e) tier.credit(0, e, 3);
    require(loads.load() == 4, "T16: initial 4 loads");

    // Mix RAM hits {1, 2}, 1-shot cold misses {10, 11}, and duplicate IDs {1, 10}.
    auto noop_fence = [] {};
    HostExpertTier::CpuLaneFetch f;
    tier.begin_cpu_lane_fetch(0, {1, 10, 2, 10, 11, 1}, noop_fence, f);
    // RAM hits must be available IMMEDIATELY before finish_cpu_lane_fetch!
    require(f.ptrs.size() == 6 && f.ptrs[0] != nullptr && f.ptrs[2] != nullptr && f.ptrs[5] != nullptr &&
            f.ptrs[0] == f.ptrs[5] && f.ptrs[0][0] == char(2) && f.ptrs[2][0] == char(3),
            "T16: RAM hits available immediately before finish");
    require(f.ptrs[1] == nullptr && f.ptrs[3] == nullptr && f.ptrs[4] == nullptr,
            "T16: disk misses pending until finish");
    tier.finish_cpu_lane_fetch(f);
    require(f.ptrs[1] != nullptr && f.ptrs[1] == f.ptrs[3] && f.ptrs[4] != nullptr,
            "T16: disk misses populated and deduplicated after finish");
    require(f.ptrs[1][0] == char(11) && f.ptrs[1][kBlk - 1] == char(11) && f.ptrs[4][0] == char(12),
            "T16: bypassed scratch bytes exact");
    require((reinterpret_cast<uintptr_t>(f.ptrs[1]) % 4096u) == 0u &&
            (reinterpret_cast<uintptr_t>(f.ptrs[4]) % 4096u) == 0u,
            "T16: bypassed scratch is 4096-byte aligned for O_DIRECT");
    require(loads.load() == 6 && tier.stats().stream_reads >= 2 && tier.index_stats().bypassed >= 2,
            "T16: deduplicated loads (2 misses) and bypassed cold 1-shots");
    tier.unpin_all();
    // All 4 warm residents must still be in tier!
    for (int e = 0; e < 4; ++e) require(tier.peek(0, e) >= 0, "T16: warm residents preserved after cold bypass");

    // Injected error propagates from finish_cpu_lane_fetch and leaves tier healthy.
    fail_15.store(true);
    HostExpertTier::CpuLaneFetch f_err;
    tier.begin_cpu_lane_fetch(0, {0, 15, 16}, noop_fence, f_err);
    bool threw = false;
    try { tier.finish_cpu_lane_fetch(f_err); } catch (const std::runtime_error &) { threw = true; }
    tier.unpin_all();
    require(threw && !f_err.async_active, "T16: error propagates and clears async_active");
    fail_15.store(false);

    HostExpertTier::CpuLaneFetch f_ok;
    tier.begin_cpu_lane_fetch(0, {0, 15}, noop_fence, f_ok);
    tier.finish_cpu_lane_fetch(f_ok);
    require(f_ok.ptrs[0][0] == char(1) && f_ok.ptrs[1][0] == char(16), "T16: tier healthy after error");
    tier.unpin_all();
}

static void ext_pins_and_touch_dma() {
    constexpr size_t kBlk = 4096;
    const std::vector<size_t> sizes{kBlk};
    std::vector<char> mem(4 * kBlk, 0);
    HostExpertTier tier(1, 16, sizes, mem.data(), mem.size(),
                        [&](int, int e, char * dst) { std::memset(dst, char(10 + e), kBlk); }, 2);
    int fences = 0;
    auto count_fence = [&] { ++fences; };
    tier.ensure(0, {0, 1, 2, 3}, count_fence);
    tier.unpin_all();
    tier.complete(tier.mark() + 1);

    // Pin {0, 1} with external pins; verify unpin_all() does NOT release them and ensure() never evicts them.
    std::vector<const char *> ptrs;
    std::vector<int> ext_blocks;
    tier.pin_ram_hits_ext(0, {0, 1, 9}, ptrs, ext_blocks);
    require(ptrs.size() == 3 && ptrs[0] && ptrs[1] && !ptrs[2] && ext_blocks.size() == 2,
            "T17: pin_ram_hits_ext pins RAM hits and returns null for misses");
    tier.unpin_all();

    // Load 4 new experts in two waves of 2 (only 2 unpinned blocks available -> must evict only {2, 3}, never {0, 1}!).
    tier.ensure(0, {4, 5}, count_fence);
    tier.unpin_all();
    tier.complete(tier.mark() + 1);
    tier.ensure(0, {6, 7}, count_fence);
    tier.unpin_all();
    tier.complete(tier.mark() + 1);
    require(tier.peek(0, 0) >= 0 && tier.peek(0, 1) >= 0, "T17: externally pinned blocks survive ensure + unpin_all");
    require(ptrs[0][0] == char(10) && ptrs[1][0] == char(11), "T17: externally pinned bytes untouched");

    // Touching block 0 for DMA advances its copy epoch so unpinning and replacing requires a fence before reuse.
    tier.touch_for_dma(0, 0);
    const uint64_t dma_ep = tier.mark();
    tier.unpin_ext_blocks(0, ext_blocks);
    // Complete only up to dma_ep (NOT dma_ep + 1): block 0 is still unsafe (used == dma_ep), while 1/6/7 are safe.
    tier.complete(dma_ep);
    const int fences_before = fences;
    tier.ensure(0, {8, 9, 10, 11}, count_fence);
    require(fences > fences_before, "T17: touch_for_dma enforces fence before DMA-touched block is reused");
    tier.unpin_all();
}

static void streaming_cpu_lane_fetch() {
    constexpr size_t kBlk = 4096;
    const std::vector<size_t> sizes{kBlk};
    std::vector<char> mem(8 * kBlk, 0);
    std::atomic<bool> fail_e7{false};
    HostExpertTier tier(1, 32, sizes, mem.data(), mem.size(),
                        [](int, int, char *) { throw std::logic_error("part loader expected"); }, 6);
    tier.set_part_loader(3, [&](int, int e, int p, char * dst) {
        if (fail_e7.load(std::memory_order_relaxed) && e == 7 && p == 1)
            throw std::runtime_error("injected part failure");
        // Stagger expert 6 so expert 5 completes first and triggers incremental streaming delivery.
        if (e == 6) std::this_thread::sleep_for(std::chrono::milliseconds(15));
        const size_t len = (p == 2) ? (kBlk - 2 * 1365) : 1365;
        std::memset(dst + size_t(p) * 1365, char(e * 3 + p + 1), len);
    });
    tier.set_frequency_admission(true);
    tier.ensure(0, {0, 1, 2, 3}, no_fence);
    tier.unpin_all();
    tier.complete(tier.mark() + 1);
    for (int e = 0; e < 4; ++e) tier.credit(0, e, 4);

    // Fetch 1 RAM hit (0), 2 disk misses (5, 6), and duplicate miss (5).
    HostExpertTier::CpuLaneFetch f;
    tier.begin_cpu_lane_fetch(0, {0, 5, 6, 5}, no_fence, f);
    require(f.async_active && f.ptrs[0] != nullptr && f.ptrs[1] == nullptr && f.ptrs[2] == nullptr,
            "T19: RAM hit ready immediately, disk misses streaming asynchronously");
    std::vector<size_t> ready_u, seen_u;
    int waves = 0;
    while (tier.take_ready_cpu_lane_misses(f, ready_u)) {
        ++waves;
        for (size_t u : ready_u) {
            seen_u.push_back(u);
            require(f.ptrs[u] != nullptr, "T19: streamed pointer populated");
            const int e = f.ids[u];
            require(f.ptrs[u][0] == char(e * 3 + 1) && f.ptrs[u][kBlk - 1] == char(e * 3 + 3),
                    "T19: all 3 parts complete before streaming yield");
        }
    }
    require(seen_u.size() == 2 && f.ptrs[3] == f.ptrs[1],
            "T19: both unique misses streamed and duplicate pointer populated");
    tier.finish_cpu_lane_fetch(f);
    tier.unpin_all();
    require(!f.async_active && waves >= 1, "T19: finish completes cleanly after streaming");

    // Injected part error on expert 7: expert 8 still streams cleanly; expert 7 never yields and finish rethrows.
    fail_e7.store(true);
    HostExpertTier::CpuLaneFetch fe;
    tier.begin_cpu_lane_fetch(0, {7, 8}, no_fence, fe);
    std::vector<size_t> ok_u;
    while (tier.take_ready_cpu_lane_misses(fe, ready_u))
        ok_u.insert(ok_u.end(), ready_u.begin(), ready_u.end());
    require(ok_u.size() == 1 && ok_u[0] == 1 && fe.ptrs[0] == nullptr && fe.ptrs[1] != nullptr,
            "T19: failed miss is never yielded while healthy sibling streams");
    bool threw = false;
    try { tier.finish_cpu_lane_fetch(fe); } catch (const std::runtime_error &) { threw = true; }
    tier.unpin_all();
    require(threw && !fe.async_active && tier.peek(0, 7) < 0,
            "T19: finish propagates part error and drops failed block");
    fail_e7.store(false);
}

static void fair_prefill_scan_lot_admission() {
    constexpr size_t kBlk = 4096;
    // 2 layers sharing 8 blocks -> fair share = 4 blocks/layer.
    const std::vector<size_t> sizes{kBlk, kBlk};
    std::vector<char> mem(8 * kBlk, 0);
    HostExpertTier tier(2, 32, sizes, mem.data(), mem.size(),
                        [](int l, int e, char * dst) { std::memset(dst, char(l * 40 + e + 1), kBlk); }, 4);
    tier.set_frequency_admission(true);
    require(tier.layer_blocks_share(0) == 4 && tier.layer_blocks_share(1) == 4,
            "T20: fair per-layer share splits class blocks evenly");

    std::vector<char> staging;
    auto ensure_stg = [&](size_t n) -> char * {
        staging.resize(n * kBlk);
        return staging.data();
    };
    // Layer 0 tries to scan 6 masked experts (0..5): fair share caps free-block admission to 4, streaming 2.
    std::vector<uint8_t> mask0(32, 0);
    for (int e = 0; e < 6; ++e) mask0[size_t(e)] = 1;
    int budget = 0;
    std::vector<const char *> ptrs;
    const bool staged0 = tier.prepare_scan_lot(0, {0, 1, 2, 3, 4, 5}, &mask0, true, budget, ensure_stg, ptrs);
    tier.unpin_all();
    tier.complete(tier.mark() + 1);
    require(staged0 && tier.layer_resident(0) == 4 && tier.room(1) == 4,
            "T20: layer 0 caps free admission at fair share 4, leaving 4 free blocks for layer 1");

    // Layer 1 scans 6 experts with only {2, 3, 4, 5} masked: coldest {0, 1} stream, hot {2..5} fill layer 1's 4 blocks!
    std::vector<uint8_t> mask1(32, 0);
    for (int e = 2; e < 6; ++e) mask1[size_t(e)] = 1;
    const bool staged1 = tier.prepare_scan_lot(1, {0, 1, 2, 3, 4, 5}, &mask1, true, budget, ensure_stg, ptrs);
    tier.unpin_all();
    tier.complete(tier.mark() + 1);
    require(staged1 && tier.layer_resident(1) == 4 && tier.peek(1, 0) < 0 && tier.peek(1, 1) < 0 &&
                tier.peek(1, 2) >= 0 && tier.peek(1, 5) >= 0,
            "T20: layer 1 skips unmasked coldest experts and fills its fair share with masked hot experts");

    // Credit warm residents (freq>=2) on all blocks EXCEPT (0,0) which stays cold (freq==1).
    for (int e = 1; e < 4; ++e) tier.credit(0, e, 3);
    for (int e = 2; e < 6; ++e) tier.credit(1, e, 3);
    // Incremental tail-hot candidate (0,10) and (0,11) with mask=2, freq>=2, budget=2:
    // ONLY cold (0,0) may be evicted; warm residents (freq>=2) MUST survive!
    tier.credit(0, 10, 3);
    tier.credit(0, 11, 3);
    std::vector<uint8_t> inc_mask(32, 0);
    inc_mask[10] = 2;
    inc_mask[11] = 2;
    int inc_budget = 2;
    const bool staged_inc = tier.prepare_scan_lot(0, {10, 11}, &inc_mask, true, inc_budget, ensure_stg, ptrs);
    tier.unpin_all();
    require(staged_inc && tier.peek(0, 10) >= 0 && tier.peek(0, 11) < 0 && inc_budget == 1,
            "T20: mask=2 replaces cold vic_f<=1 victim and skips equal/colder candidate against warm residents");
    for (int e = 1; e < 4; ++e) require(tier.peek(0, e) >= 0, "T20: layer 0 warm resident preserved");
    for (int e = 2; e < 6; ++e) require(tier.peek(1, e) >= 0, "T20: layer 1 warm resident preserved");

    // Strictly hotter candidate (0, 12) with freq=6 > vic_f=4 replaces coldest inactive same-layer victim within budget.
    // Protect (0, 1) as active (mask=3) and leave (1, 2) cold (freq=1 on layer 1) to verify ZERO intra-layer active
    // self-eviction and ZERO cross-layer theft.
    tier.credit(0, 12, 6);
    inc_mask[1] = 3;
    inc_mask[12] = 2;
    tier.complete(tier.mark() + 1);
    const bool staged_hot = tier.prepare_scan_lot(0, {12}, &inc_mask, true, inc_budget, ensure_stg, ptrs);
    tier.unpin_all();
    tier.complete(tier.mark() + 1);
    require(!staged_hot && tier.peek(0, 12) >= 0 && tier.peek(0, 1) >= 0 && inc_budget == 0,
            "T20: mask=2 admits strictly hotter same-layer candidate while protecting mask=3 active resident");
    for (int e = 2; e < 6; ++e) require(tier.peek(1, e) >= 0, "T20: layer 1 blocks never stolen by layer 0 prefill");
}

static void freq_gated_nonblocking_demote() {
    constexpr size_t kBlk = 4096;
    const std::vector<size_t> sizes{kBlk};
    std::vector<char> mem(4 * kBlk, 0);
    HostExpertTier tier(1, 16, sizes, mem.data(), mem.size(),
                        [](int, int e, char * dst) { std::memset(dst, char(10 + e), kBlk); }, 2);
    tier.set_frequency_admission(true);
    int fences = 0;
    auto count_fence = [&] { ++fences; };

    tier.ensure(0, {0, 1, 2, 3}, count_fence);
    tier.unpin_all();
    tier.complete(tier.mark() + 1);
    // Warm all 4 residents to freq >= 4 (0,1,2,3 have freq=1 from ensure; credit +3 => 4).
    for (int e = 0; e < 4; ++e) tier.credit(0, e, 3);

    // Cold VRAM victim (expert 8, hint_freq=0) must NOT evict warm HostTier residents and must NOT fence.
    const uint64_t ev_before = tier.index_stats().evictions;
    char * d_cold = tier.demote(0, 8, count_fence, /*hint_freq=*/0);
    require(d_cold == nullptr && tier.peek(0, 8) < 0 && tier.index_stats().evictions == ev_before && fences == 0,
            "T21: cold VRAM victim demote is bypassed without eviction or fence");

    // Colder VRAM victim (expert 9, hint_freq=3 < vic_f=4) must NOT evict hotter HostTier resident.
    char * d_colder = tier.demote(0, 9, count_fence, /*hint_freq=*/3);
    require(d_colder == nullptr && tier.peek(0, 9) < 0 && tier.index_stats().evictions == ev_before && fences == 0,
            "T21: colder VRAM victim does not evict hotter HostTier resident");

    // Equal-or-warmer VRAM victim (expert 10, hint_freq=6 >= vic_f=4) replaces coldest safe victim with zero fence
    // and preserves its elevated frequency floor in HostTier.
    char * d_hot = tier.demote(0, 10, count_fence, /*hint_freq=*/6);
    require(d_hot != nullptr && tier.peek(0, 10) >= 0 && tier.frequency(0, 10) >= 6 && fences == 0,
            "T21: warmer VRAM victim demotes cleanly without fence and preserves hint_freq");
    tier.unpin_all();
    tier.complete(tier.mark() + 1);

    // Released VRAM-duplicate block is ALWAYS reclaimed by demote even for a cold victim (zero live eviction, zero fence).
    tier.release(0, 10);
    tier.complete(tier.mark() + 1);
    char * d_rel = tier.demote(0, 11, count_fence, /*hint_freq=*/0);
    require(d_rel != nullptr && tier.peek(0, 11) >= 0 && tier.peek(0, 10) < 0 && fences == 0,
            "T21: cold demote reclaims safe released VRAM-duplicate block without fence");
    tier.unpin_all();
}

static void exception_safety_and_abort_cleanup() {
    constexpr size_t kBlk = 4096;
    const std::vector<size_t> sizes{kBlk};
    std::vector<char> mem(4 * kBlk, 0);
    std::atomic<int> loads{0};
    std::atomic<bool> fail_parts{false};
    HostExpertTier tier(1, 16, sizes, mem.data(), mem.size(),
                        [&](int, int e, char * dst) {
                            ++loads;
                            std::memset(dst, char(20 + e), kBlk);
                        },
                        3);
    tier.set_part_loader(
        4,
        [&](int, int e, int part, char * dst) {
            if (fail_parts.load()) throw std::runtime_error("injected part read failure");
            if (part == 0) ++loads;
            std::memset(dst + size_t(part) * (kBlk / 4), char(30 + e + part), kBlk / 4);
        });
    tier.set_frequency_admission(true);

    // 1) prepare_scan_lot staging callback throws AFTER admitting expert 0 -> expert 0 must be rolled back (not ghost-resident).
    std::vector<uint8_t> mask(16, 0);
    mask[0] = 1;  // expert 0 admits, expert 1 needs staging
    int budget = 0;
    std::vector<const char *> ptrs;
    bool threw_stg = false;
    try {
        (void) tier.prepare_scan_lot(
            0, {0, 1}, &mask, true, budget,
            [](size_t) -> char * { throw std::runtime_error("injected staging OOM"); }, ptrs);
    } catch (const std::runtime_error &) { threw_stg = true; }
    require(threw_stg && tier.peek(0, 0) < 0 && tier.resident() == 0,
            "T22: failed staging rolls back admitted scan-lot block cleanly");

    // Retrying with working staging must reload expert 0 from storage.
    std::vector<char> stg;
    const int loads_before = loads.load();
    (void) tier.prepare_scan_lot(
        0, {0, 1}, &mask, true, budget,
        [&](size_t n) { stg.resize(n * kBlk); return stg.data(); }, ptrs);
    tier.unpin_all();
    tier.complete(tier.mark() + 1);
    require(loads.load() > loads_before && tier.peek(0, 0) >= 0 && ptrs[0] != nullptr && ptrs[0][0] == char(30),
            "T22: retry reloads rolled-back expert cleanly");

    // 2) Multiple failing part-loader projections drop incomplete admissions and leave ReadPool reusable.
    fail_parts.store(true);
    bool threw_part = false;
    try { tier.ensure(0, {2, 3}, [] {}); } catch (const std::runtime_error &) { threw_part = true; }
    tier.unpin_all();
    require(threw_part && tier.peek(0, 2) < 0 && tier.peek(0, 3) < 0,
            "T22: failing multi-part ensure drops all incomplete admissions");

    fail_parts.store(false);
    tier.ensure(0, {2, 3}, [] {});
    tier.unpin_all();
    tier.complete(tier.mark() + 1);
    require(tier.peek(0, 2) >= 0 && tier.peek(0, 3) >= 0,
            "T22: ReadPool remains healthy and reusable after multi-part failures");

    // 3) abort_cpu_lane_fetch cleans up an abandoned async fetch and leaves tier reusable.
    HostExpertTier::CpuLaneFetch ab{};
    tier.begin_cpu_lane_fetch(0, {4, 5}, [] {}, ab);
    tier.abort_cpu_lane_fetch(ab);
    tier.unpin_all();
    require(!ab.async_active && !tier.cpu_lane_fetch_active(), "T22: abort_cpu_lane_fetch drains async state cleanly");
    HostExpertTier::CpuLaneFetch ok_f{};
    tier.begin_cpu_lane_fetch(0, {4, 5}, [] {}, ok_f);
    // Overlapping begin on a second handle (requesting more misses to exercise scratch growth guard) must throw
    // without corrupting the active fetch, and aborting the rejected handle must be a no-op on the active fetch.
    HostExpertTier::CpuLaneFetch other{};
    bool threw_other = false;
    try { tier.begin_cpu_lane_fetch(0, {6, 7, 8, 9, 10, 11}, [] {}, other); } catch (const std::logic_error &) { threw_other = true; }
    require(threw_other && tier.cpu_lane_fetch_active(), "T22: overlapping begin_cpu_lane_fetch on second handle rejected");
    tier.abort_cpu_lane_fetch(other);
    require(tier.cpu_lane_fetch_active(), "T22: abort on non-owner handle leaves active fetch intact");
    tier.finish_cpu_lane_fetch(ok_f);
    require(!tier.cpu_lane_fetch_active() && ok_f.ptrs.size() == 2 && ok_f.ptrs[0] && ok_f.ptrs[1] &&
            ok_f.ptrs[0][0] == char(34) && ok_f.ptrs[1][0] == char(35),
            "T22: active fetch returns exact bytes after rejected overlap and abort");
    tier.unpin_all();

    // 4) Single-reader tier (sync pending misses, async_active == false) also enforces tier-level fetch ownership.
    std::vector<char> mem1(2 * kBlk, 0);
    HostExpertTier tier1(1, 8, sizes, mem1.data(), mem1.size(),
                         [&](int, int e, char * dst) { std::memset(dst, char(50 + e), kBlk); }, 1);
    HostExpertTier::CpuLaneFetch s1{}, s2{};
    tier1.begin_cpu_lane_fetch(0, {0, 1}, [] {}, s1);
    require(!s1.async_active && tier1.cpu_lane_fetch_active(), "T22: 1-reader fetch marks tier active while misses pending");
    bool threw_same = false, threw_diff = false;
    try { tier1.begin_cpu_lane_fetch(0, {0}, [] {}, s1); } catch (const std::logic_error &) { threw_same = true; }
    try { tier1.begin_cpu_lane_fetch(0, {2}, [] {}, s2); } catch (const std::logic_error &) { threw_diff = true; }
    require(threw_same && threw_diff && tier1.cpu_lane_fetch_active(),
            "T22: 1-reader overlapping fetch rejected on both same and distinct handles");
    tier1.finish_cpu_lane_fetch(s1);
    require(!tier1.cpu_lane_fetch_active() && s1.ptrs.size() == 2 && s1.ptrs[0] && s1.ptrs[1] &&
            s1.ptrs[0][0] == char(50) && s1.ptrs[1][0] == char(51),
            "T22: 1-reader original fetch completes with exact bytes");
    tier1.unpin_all();

    // 5) Warmed all-RAM-hit fetch also enforces tier-level ownership on same/distinct handles and non-owner abort.
    {
        HostExpertTier::CpuLaneFetch ah{}, ah_other{};
        tier1.begin_cpu_lane_fetch(0, {0, 1}, [] {}, ah);
        require(ah.miss_pos.empty() && tier1.cpu_lane_fetch_active(),
                "T22: all-RAM-hit fetch acquires tier ownership while RAM hits remain pinned");
        bool hit_same = false, hit_diff = false;
        try { tier1.begin_cpu_lane_fetch(0, {0}, [] {}, ah); } catch (const std::logic_error &) { hit_same = true; }
        try { tier1.begin_cpu_lane_fetch(0, {1}, [] {}, ah_other); } catch (const std::logic_error &) { hit_diff = true; }
        require(hit_same && hit_diff && tier1.cpu_lane_fetch_active(),
                "T22: overlapping begin rejected during all-RAM-hit fetch on same and distinct handles");
        tier1.abort_cpu_lane_fetch(ah_other);
        require(tier1.cpu_lane_fetch_active(), "T22: non-owner abort leaves all-RAM-hit fetch active");
        tier1.finish_cpu_lane_fetch(ah);
        require(!tier1.cpu_lane_fetch_active() && ah.ptrs.size() == 2 && ah.ptrs[0][0] == char(50) && ah.ptrs[1][0] == char(51),
                "T22: all-RAM-hit fetch finishes cleanly and releases tier ownership");
        tier1.unpin_all();
    }

    // 6) pin_ram_hits_ext validates all IDs before pinning so an invalid later ID never leaks external pins.
    {
        std::vector<char> c0(2 * kBlk, 0);
        HostExpertTier etier(1, 8, sizes, nullptr, 0,
                             [&](int, int e, char * dst) { std::memset(dst, char(60 + e), kBlk); }, 1,
                             c0.size(), 1);
        etier.attach(0, c0.data());
        etier.ensure(0, {0, 1}, [] {});
        etier.unpin_all();
        etier.complete(etier.mark() + 1);
        std::vector<const char *> ptrs;
        std::vector<int> blks;
        bool threw_oob = false;
        try { etier.pin_ram_hits_ext(0, {0, 99}, ptrs, blks); } catch (const std::out_of_range &) { threw_oob = true; }
        require(threw_oob, "T22: pin_ram_hits_ext rejects out-of-range later ID");
        require(etier.detach(0) == c0.data(), "T22: rejected pin_ram_hits_ext leaks zero external pins");
    }

#if defined(__linux__)
    // 7) Lazy ReadPool workers restore the unpinned affinity mask captured at construction even if first run
    //    occurs while the calling thread is temporarily pinned to a single logical CPU.
    {
        cpu_set_t orig;
        CPU_ZERO(&orig);
        if (pthread_getaffinity_np(pthread_self(), sizeof(orig), &orig) == 0 && CPU_COUNT(&orig) >= 2) {
            int first_cpu = -1;
            for (int c = 0; c < CPU_SETSIZE; ++c) if (CPU_ISSET(c, &orig)) { first_cpu = c; break; }
            std::atomic<int> max_worker_cpus{0};
            std::vector<char> amem(4 * kBlk, 0);
            HostExpertTier atier(1, 8, sizes, amem.data(), amem.size(),
                                 [&](int, int e, char * dst) {
                                     cpu_set_t wmask;
                                     CPU_ZERO(&wmask);
                                     if (pthread_getaffinity_np(pthread_self(), sizeof(wmask), &wmask) == 0) {
                                         int cnt = CPU_COUNT(&wmask);
                                         int prev = max_worker_cpus.load();
                                         while (cnt > prev && !max_worker_cpus.compare_exchange_weak(prev, cnt)) {}
                                     }
                                     std::memset(dst, char(70 + e), kBlk);
                                 }, 3);
            cpu_set_t one;
            CPU_ZERO(&one);
            CPU_SET(first_cpu, &one);
            if (pthread_setaffinity_np(pthread_self(), sizeof(one), &one) == 0) {
                try {
                    HostExpertTier::CpuLaneFetch af{};
                    atier.begin_cpu_lane_fetch(0, {0, 1}, [] {}, af);
                    std::vector<size_t> ready_u;
                    while (atier.take_ready_cpu_lane_misses(af, ready_u)) {}
                    atier.finish_cpu_lane_fetch(af);
                    atier.unpin_all();
                } catch (...) {
                    (void) pthread_setaffinity_np(pthread_self(), sizeof(orig), &orig);
                    throw;
                }
                (void) pthread_setaffinity_np(pthread_self(), sizeof(orig), &orig);
                require(max_worker_cpus.load() >= CPU_COUNT(&orig),
                        "T22: lazy ReadPool workers restore original multi-CPU affinity instead of inheriting 1-CPU caller pin");
            }
        }
    }
#endif
}

static void multiclass_freq_aging_and_find_pinned() {
    // 1) HostTierIndex scales age_period to the class's own layer count (not total rank layers),
    //    clamps frequency to kMaxFreq (15) across credit/ensure_min_freq/try_take_demote,
    //    and advances aging proportionally to credit weight.
    {
        HostTierIndex small_cls(26, 384, 64, /*class_layers=*/2);
        HostTierIndex med_cls(26, 384, 64, /*class_layers=*/10);
        small_cls.set_frequency_admission(true);
        med_cls.set_frequency_admission(true);
        for (int i = 0; i < 10; ++i) {
            small_cls.credit(0, 5, 4);
            med_cls.credit(0, 5, 4);
        }
        require(small_cls.frequency(0, 5) == HostTierIndex::kMaxFreq, "T23: frequency saturates at kMaxFreq (15)");
        small_cls.ensure_min_freq(0, 6, 100);
        require(small_cls.frequency(0, 6) == HostTierIndex::kMaxFreq, "T23: ensure_min_freq clamps to kMaxFreq");
        const int bd = small_cls.try_take_demote(0, 7, {}, /*hint_freq=*/100);
        require(bd >= 0 && small_cls.frequency(0, 7) == HostTierIndex::kMaxFreq,
                "T23: try_take_demote clamps hint_freq to kMaxFreq");
        small_cls.unpin_all();
        // 1600 credits exceed the 2-layer class period (2*384*2 = 1536) once, but stay far below
        // the 10-layer class period (10*384*2 = 7680): small_cls halves (15 -> 7), med_cls stays 15.
        for (int i = 0; i < 800; ++i) {
            small_cls.credit(1, 10, 2);
            med_cls.credit(1, 10, 2);
        }
        require(small_cls.frequency(0, 5) == 7 && med_cls.frequency(0, 5) == HostTierIndex::kMaxFreq,
                "T23: observed halving scales to class_layers instead of total rank layers");
    }

    // 2) Multi-class HostExpertTier: a 2-layer size class inside a 20-layer rank ages cleanly during a
    //    topic shift instead of starving behind total-rank age_period; 1-shot cold misses still bypass,
    //    while 2nd-use new-topic experts admit after stale residents halve.
    constexpr size_t kSmall = 4096, kBig = 8192;
    std::vector<size_t> sizes(20, kBig);
    sizes[0] = kSmall;
    sizes[1] = kSmall;
    // Provide enough memory for 4 small blocks + plenty of big blocks.
    std::vector<char> mem(4 * kSmall + 36 * kBig, 0);
    HostExpertTier tier(20, 64, sizes, mem.data(), mem.size(),
                        [](int l, int e, char * dst) {
                            const size_t sz = (l < 2) ? kSmall : kBig;
                            std::memset(dst, char((l * 17 + e + 1) & 0x7F), sz);
                        }, 2);
    tier.set_frequency_admission(true);
    // Fill all small-class blocks with old-topic experts on layer 0 and saturate their frequency to 15.
    const int small_cap = tier.class_active_blocks(0);
    require(small_cap >= 2 && small_cap <= 16, "T23: small class has expected bounded block count");
    std::vector<int> old_ids;
    for (int e = 0; e < small_cap; ++e) old_ids.push_back(e);
    tier.ensure(0, old_ids, [] {});
    tier.unpin_all();
    tier.complete(tier.mark() + 1);
    for (int e : old_ids) tier.credit(0, e, 20);
    for (int e : old_ids) require(tier.frequency(0, e) == HostTierIndex::kMaxFreq, "T23: old residents saturated at 15");

    // Simulate new-topic traffic across layers 0..1 (age_period = max(1024, 2*64*2) = 1024):
    // 520 weight-2 accesses per round advance freq_ops by 1040 -> 3 rounds halve stale residents (15 -> 7 -> 3 -> 1).
    for (int round = 0; round < 3; ++round) {
        for (int step = 0; step < 520; ++step) {
            const int l = step & 1;
            const int e = 20 + (step % 40);
            tier.credit(l, e, 2);
        }
    }
    for (int e : old_ids)
        require(tier.frequency(0, e) <= 2, "T23: stale small-class residents aged down during topic shift");

    // 1-shot brand-new expert (freq=0 -> find_cpu raises to 1) still bypasses without evicting residents.
    const uint64_t ev_before = tier.index_stats().evictions;
    HostExpertTier::CpuLaneFetch f_cold{};
    tier.begin_cpu_lane_fetch(0, {63}, [] {}, f_cold);
    tier.finish_cpu_lane_fetch(f_cold);
    tier.unpin_all();
    require(tier.peek(0, 63) < 0 && tier.index_stats().evictions == ev_before,
            "T23: 1-shot cold miss still bypasses after aging");

    // A repeated new-topic expert (seen 3 times -> freq >= 3) now beats aged stale residents and admits cleanly.
    tier.credit(0, 62, 2);
    HostExpertTier::CpuLaneFetch f_warm{};
    tier.begin_cpu_lane_fetch(0, {62}, [] {}, f_warm);
    tier.finish_cpu_lane_fetch(f_warm);
    tier.unpin_all();
    require(tier.peek(0, 62) >= 0 && tier.index_stats().evictions == ev_before + 1,
            "T23: repeated new-topic expert admits cleanly against aged stale residents");

    // 3) find_pinned() protects a selected source block from interleaved demote() evictions in the same class,
    //    even in non-freq (full-RAM/copy-back) mode with a fence.
    {
        const std::vector<size_t> one{kSmall, kSmall};
        std::vector<char> pmem(2 * kSmall, 0);
        HostExpertTier ptier(2, 8, one, pmem.data(), pmem.size(),
                             [](int l, int e, char * dst) { std::memset(dst, char(10 + l * 8 + e), kSmall); }, 1);
        ptier.ensure(0, {0}, [] {});
        ptier.ensure(1, {1}, [] {});
        ptier.unpin_all();
        ptier.complete(ptier.mark() + 1);
        const char * p0 = ptier.find_pinned(0, 0);
        const char * p1 = ptier.find_pinned(1, 1);
        require(p0 != nullptr && p1 != nullptr, "T23: find_pinned locates both residents");
        // Complete the epoch WHILE still pinned so epoch safety alone cannot protect the blocks:
        // only find_pinned()'s pins prevent demote() from evicting (0, 0) or (1, 1).
        ptier.complete(ptier.mark() + 1);
        char * d = ptier.demote(0, 7, [] {});
        require(d == nullptr && ptier.peek(0, 0) >= 0 && ptier.peek(1, 1) >= 0,
                "T23: find_pinned prevents demote from evicting selected source blocks even after epoch completion");
        ptier.unpin_all();
        char * d_after = ptier.demote(0, 7, [] {});
        require(d_after != nullptr && ptier.peek(0, 7) >= 0,
                "T23: unpin_all releases find_pinned blocks cleanly");
        ptier.unpin_all();
    }
}

static void unique_storage_read_tracking() {
    constexpr size_t kBlk = 4096;
    std::vector<char> mem(4 * kBlk);
    std::vector<size_t> sizes{kBlk, kBlk};
    HostExpertTier tier(2, 8, sizes, mem.data(), mem.size(),
                        [](int, int e, char * dst) { std::memset(dst, char(10 + e), kBlk); }, 2);
    tier.set_frequency_admission(true);
    tier.set_track_unique_reads(true);
    tier.reset_unique_reads(/*reset_request=*/true);

    // Phase 1: stream expert 5 twice across prepare_scan_lot (0 free after fill) + ensure
    tier.ensure(0, {0, 1}, [] {});
    tier.unpin_all();
    std::vector<char> stg(4 * kBlk);
    std::vector<const char *> ptrs;
    int ev_budget = 0;
    const std::vector<uint8_t> mask(8, 3u);
    tier.prepare_scan_lot(0, {5, 6}, &mask, /*allow_free_without_mask=*/false, ev_budget,
                          [&](size_t n) { stg.resize(n * kBlk); return stg.data(); }, ptrs);
    tier.unpin_all();
    tier.prepare_scan_lot(0, {5}, &mask, /*allow_free_without_mask=*/false, ev_budget,
                          [&](size_t n) { stg.resize(n * kBlk); return stg.data(); }, ptrs);
    tier.unpin_all();
    auto u = tier.unique_read_stats();
    require(u.phase_unique == 4 && u.req_unique == 4, "unique counts (0,0),(0,1),(0,5),(0,6) once despite stream re-read of 5");
    require(tier.stats().loads == 2 && tier.stats().stream_reads == 3, "total storage reads count both stream reads of 5");
    require(u.phase_bytes == 4 * kBlk && u.req_bytes == 4 * kBlk, "unique read bytes match 4 blocks");

    // Phase 2 (decode): reset phase counter only, keep request unique set
    tier.reset_unique_reads(/*reset_request=*/false);
    std::vector<char *> into{stg.data(), stg.data() + kBlk};
    tier.read_into(0, {5, 7}, into);
    u = tier.unique_read_stats();
    require(u.phase_unique == 2 && u.req_unique == 5, "decode sees 2 phase-unique (5,7) and only +1 new req-unique (7)");

    // New request resets both counters
    tier.reset_unique_reads(/*reset_request=*/true);
    u = tier.unique_read_stats();
    require(u.phase_unique == 0 && u.req_unique == 0 && u.req_bytes == 0, "request reset zeroes both unique counters");
}

void deficit_weighted_class_packing() {
    // 10 small-expert layers (9 MiB each) hold 120/384 experts in VRAM (deficit 264/layer);
    // 10 large-expert layers (14 MiB each) hold 75/384 experts in VRAM (deficit 309/layer).
    const size_t MiB = size_t(1) << 20;
    std::vector<size_t> layer_bytes(20);
    std::vector<int> vram_slots(20);
    for (int i = 0; i < 10; ++i) {
        layer_bytes[size_t(i)] = 9 * MiB;
        vram_slots[size_t(i)] = 120;
    }
    for (int i = 10; i < 20; ++i) {
        layer_bytes[size_t(i)] = 14 * MiB;
        vram_slots[size_t(i)] = 75;
    }
    const size_t tier_bytes = size_t(64) * (size_t(512) << 20);  // 32 GiB
    const auto unweighted = tqllm::HostExpertTier::class_blocks_for(layer_bytes, tier_bytes);
    const auto weighted = tqllm::HostExpertTier::class_blocks_for(layer_bytes, tier_bytes, 384, vram_slots);
    const int tot_small_unw = 120 + unweighted[0] / 10;
    const int tot_large_unw = 75 + unweighted[10] / 10;
    const int tot_small_w = 120 + weighted[0] / 10;
    const int tot_large_w = 75 + weighted[10] / 10;
    require(weighted[10] > unweighted[10] && weighted[0] < unweighted[0],
            "deficit weighting shifts HostTier blocks from small high-VRAM layers to large low-VRAM layers");
    require(std::abs(tot_large_w - tot_small_w) < std::abs(tot_large_unw - tot_small_unw),
            "deficit weighting narrows combined VRAM+HostTier expert coverage gap across classes");
}

void async_read_into_and_admit() {
    const int L = 2, E = 16, B = 6;  // share = 3 blocks per layer
    const size_t kBlk = 256;
    std::vector<char> mem(size_t(B) * kBlk);
    std::vector<char> stage(8 * kBlk, 0);
    std::atomic<int> loads{0};
    std::atomic<int> fail_id{-1};
    HostExpertTier tier(L, E, std::vector<size_t>(size_t(L), kBlk), mem.data(), mem.size(),
                        [&](int l, int e, char * dst) {
                            if (e == fail_id.load()) throw std::runtime_error("injected read_into error");
                            ++loads;
                            std::memset(dst, (l * 31 + e + 1) & 127, kBlk);
                        },
                        4);
    tier.set_frequency_admission(true);
    tier.set_track_unique_reads(true);

    // 1) admit_free=true: admits 3 experts up to layer 0 fair share (3), streams 4th into caller stage, handles dup ID.
    //    Verify deferred publication (peek < 0 while in flight), unpin_all immunity, and cross-exclusion with cpu_lane_fetch.
    HostExpertTier::ReadIntoJob job;
    tier.begin_read_into(0, {1, 2, 3, 4, 2}, stage.data(), kBlk, /*admit_free=*/true, job);
    require(tier.read_into_active(), "read_into_active true while job in flight");
    require(tier.peek(0, 1) < 0 && tier.peek(0, 2) < 0 && tier.peek(0, 3) < 0,
            "reserved admit_free blocks stay unpublished until finish_read_into");
    tier.unpin_all();  // must not drop ext_pins on reserved blocks
    {
        HostExpertTier::CpuLaneFetch cf;
        bool overlap_threw = false;
        try { tier.begin_cpu_lane_fetch(0, {1}, nullptr, cf); } catch (const std::logic_error &) { overlap_threw = true; }
        require(overlap_threw, "begin_cpu_lane_fetch rejects overlapping read_into");
    }
    tier.finish_read_into(job);
    require(!tier.read_into_active() && !job.active && !tier.read_into_done(job), "read_into inactive after finish");
    require(job.ptrs.size() == 5 && job.ptrs[1] == job.ptrs[4], "duplicate ID shares pointer");
    require(job.ext_blocks.size() == 3 && tier.layer_resident(0) == 3, "admitted 3 blocks up to fair share");
    for (int i = 0; i < 4; ++i) {
        const char expect = char((i + 2) & 127);
        require(job.ptrs[size_t(i)] && job.ptrs[size_t(i)][0] == expect && job.ptrs[size_t(i)][kBlk - 1] == expect,
                "read_into bytes match for admitted and staged experts");
    }
    require(loads.load() == 4 && tier.stats().loads == 3 && tier.stats().stream_reads == 1,
            "stats split loads (3) vs stream_reads (1)");
    require(tier.unique_read_stats().req_unique == 4, "unique storage read tracking counts 4 unique experts");

    // Verify abort_read_into() on a finished handle is a no-op and does NOT steal ext_pins from live holders.
    tier.abort_read_into(job);
    tier.unpin_ext_blocks(0, job.ext_blocks);  // would throw if abort_read_into had decremented ext_pins!

    // 2) Already-resident hit + streaming miss: hit does NOT re-read disk and returns ext-pinned block.
    tier.begin_read_into(0, {1, 5}, stage.data(), kBlk, /*admit_free=*/true, job);
    tier.finish_read_into(job);
    require(loads.load() == 5 && job.ext_blocks.size() == 1, "resident hit skips disk read and stays ext-pinned");
    require(job.ptrs[0][0] == char(2) && job.ptrs[1][0] == char(6), "hit and streamed miss bytes match");
    tier.unpin_ext_blocks(0, job.ext_blocks);

    // 3) Multi-part loader (set_part_loader(2, ...)) + partial part failure rollback + verify 0 leaked ext_pins.
    std::atomic<int> fail_part_id{-1};
    tier.set_part_loader(2, [&](int l, int e, int part, char * dst) {
        if (e == fail_part_id.load() && part == 1) throw std::runtime_error("injected part 1 error");
        std::memset(dst + size_t(part) * (kBlk / 2), (l * 31 + e + 1 + part * 7) & 127, kBlk / 2);
    });
    fail_part_id.store(9);
    bool threw = false;
    try {
        tier.begin_read_into(1, {8, 9}, stage.data(), kBlk, /*admit_free=*/true, job);
        tier.finish_read_into(job);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    fail_part_id.store(-1);
    require(threw && !tier.read_into_active() && job.ext_blocks.empty(), "error rollback clears active state and ext pins");
    require(tier.peek(1, 9) < 0 && tier.peek(1, 8) >= 0, "failed part-1 admitted block dropped while succeeded block kept");

    // 4) abort_read_into cleans up safely and allows subsequent multi-part reads.
    tier.begin_read_into(1, {10, 11}, stage.data(), kBlk, /*admit_free=*/true, job);
    tier.abort_read_into(job);
    require(!tier.read_into_active() && tier.peek(1, 10) < 0 && tier.peek(1, 11) < 0,
            "abort_read_into drops aborted admitted blocks");
    tier.begin_read_into(1, {10}, stage.data(), kBlk, /*admit_free=*/true, job);
    tier.finish_read_into(job);
    require(job.ptrs[0][0] == char((31 + 10 + 1) & 127) && job.ptrs[0][kBlk - 1] == char((31 + 10 + 8) & 127),
            "subsequent 2-part read_into succeeds after abort");
    tier.unpin_ext_blocks(1, job.ext_blocks);

    // 5) Exercise readers == 1 sync path + finish_cpu_lane_fetch unique_read_stats regression check.
    std::vector<char> mem1(2 * kBlk);
    HostExpertTier tier1(1, 8, {kBlk}, mem1.data(), mem1.size(),
                         [&](int, int e, char * dst) { std::memset(dst, (e + 3) & 127, kBlk); }, 1);
    tier1.set_track_unique_reads(true);
    HostExpertTier::ReadIntoJob job1;
    tier1.begin_read_into(0, {0, 1, 2}, stage.data(), kBlk, /*admit_free=*/false, job1);
    require(!tier1.read_into_done(job1), "sync readers==1 job reports !read_into_done before finish");
    tier1.finish_read_into(job1);
    require(job1.ext_blocks.empty() && job1.ptrs[2][0] == char(5), "admit_free=false streams all misses cleanly");
    HostExpertTier::CpuLaneFetch cf1;
    tier1.begin_cpu_lane_fetch(0, {4, 5}, nullptr, cf1);
    tier1.finish_cpu_lane_fetch(cf1);
    require(tier1.unique_read_stats().req_unique == 5, "cpu_lane_fetch + read_into unique stats count all 5 experts");
    tier1.unpin_all();
}

static void cpu_lane_fetch_two_pass_protects_same_batch_hits() {
    constexpr size_t kBlk = 4096;
    // 2-block tier holding {0, 1} with 0 at LRU and 1 at MRU.
    std::vector<char> mem(2 * kBlk, 0);
    int loads = 0;
    HostExpertTier tier(1, 8, {kBlk}, mem.data(), mem.size(),
                        [&](int, int e, char * dst) { ++loads; std::memset(dst, char(20 + e), kBlk); }, 2);
    tier.ensure(0, {0, 1}, no_fence);
    tier.unpin_all();
    tier.complete(tier.mark() + 1);
    const int loads_before = loads;

    // Fetch {miss 2, hit 0}: 0 is at LRU, so single-pass admission of 2 would evict 0 before reaching index 1!
    // 2-pass begin_cpu_lane_fetch must pin 0 first, evicting 1 instead so 0 remains an immediate RAM hit.
    HostExpertTier::CpuLaneFetch f;
    tier.begin_cpu_lane_fetch(0, {2, 0}, no_fence, f);
    require(f.ptrs[1] != nullptr && f.ptrs[1][0] == char(20), "T22: later RAM hit pinned before earlier miss admits");
    require(f.miss_pos.size() == 1 && f.miss_pos[0] == 0, "T22: only miss 2 scheduled for storage read");
    tier.finish_cpu_lane_fetch(f);
    require(f.ptrs[0] != nullptr && f.ptrs[0][0] == char(22) && loads == loads_before + 1,
            "T22: miss 2 loaded once without self-evicting hit 0");
    require(tier.peek(0, 0) >= 0 && tier.peek(0, 2) >= 0, "T22: both {0, 2} resident after 2-pass fetch");
    tier.unpin_all();

    // Out-of-range ID in same batch throws cleanly without leaking Pass-1 pins.
    bool threw = false;
    HostExpertTier::CpuLaneFetch f_bad;
    try { tier.begin_cpu_lane_fetch(0, {0, 99}, no_fence, f_bad); } catch (const std::out_of_range &) { threw = true; }
    require(threw && !tier.cpu_lane_fetch_active(), "T22: out-of-range ID rejects before mutating pins");

    // Mid-Pass-2 throw (fence throws after Pass 1 pinned hit 0): AdmitGuard must unpin Pass-1 hits cleanly!
    // Block 0 is resident & unfenced (mark > done) -> Pass 2 tries to evict unfenced resident 2 -> throwing fence!
    tier.touch_for_dma(0, 2);
    (void)tier.mark();
    bool threw_fence = false;
    HostExpertTier::CpuLaneFetch f_fence;
    try {
        tier.begin_cpu_lane_fetch(0, {0, 5}, []() { throw std::runtime_error("injected fence failure"); }, f_fence);
    } catch (const std::runtime_error &) {
        threw_fence = true;
    }
    require(threw_fence && !tier.cpu_lane_fetch_active(), "T22: Pass-2 fence failure rolls back cleanly");
    // Ensure blocks are still unpinned and evictable after Pass-2 rollback.
    tier.complete(tier.mark() + 1);
    tier.ensure(0, {3, 4}, no_fence);
    tier.unpin_all();
    require(tier.peek(0, 3) >= 0 && tier.peek(0, 4) >= 0, "T22: no leaked pins after Pass-2 rollback");

    // Duplicate cold miss under frequency_admission must NOT double-count misses or bypass 1-shot gate (freq 0 -> 1, not 2).
    tier.set_frequency_admission(true);
    tier.complete(tier.mark() + 1);
    // Warm resident 3 & 4 to freq >= 2 so 1-shot cold miss 6 (freq == 1) must bypass, not evict!
    for (int r = 0; r < 2; ++r) {
        HostExpertTier::CpuLaneFetch fw;
        tier.begin_cpu_lane_fetch(0, {3, 4}, no_fence, fw);
        tier.finish_cpu_lane_fetch(fw);
        tier.unpin_all();
    }
    const auto st_before = tier.index_stats();
    HostExpertTier::CpuLaneFetch f_dup;
    tier.begin_cpu_lane_fetch(0, {6, 6, 3}, no_fence, f_dup);
    tier.finish_cpu_lane_fetch(f_dup);
    require(f_dup.ptrs[0] && f_dup.ptrs[1] && f_dup.ptrs[0][0] == char(26) && f_dup.ptrs[1][0] == char(26),
            "T22: duplicate cold miss returns valid ptrs");
    require(tier.index_stats().misses == st_before.misses + 1, "T22: duplicate cold miss counted once");
    require(tier.peek(0, 3) >= 0 && tier.peek(0, 4) >= 0 && tier.peek(0, 6) < 0,
            "T22: duplicate cold miss did not inflate freq to bypass 1-shot cold gate");
    tier.unpin_all();
}

static void surplus_free_and_released_reclamation() {
    constexpr size_t kBlk = 4096;
    // 2 layers sharing 8 elastic blocks across 2 chunks (4 blocks/chunk) -> fair share = 4 blocks/layer.
    const std::vector<size_t> sizes{kBlk, kBlk};
    std::vector<char> c0(4 * kBlk, 0), c1(4 * kBlk, 0);
    HostExpertTier tier(2, 32, sizes, nullptr, 0,
                        [](int l, int e, char * dst) { std::memset(dst, char(l * 40 + e + 1), kBlk); },
                        2, 4 * kBlk, 2);
    tier.set_frequency_admission(true);
    std::vector<char> staging;
    auto ensure_stg = [&](size_t n) -> char * {
        staging.resize(n * kBlk);
        return staging.data();
    };
    std::vector<const char *> ptrs;
    auto run_lot = [&](HostExpertTier & t, int layer, const std::vector<int> & ids,
                       const std::vector<uint8_t> & mask, int & bud) {
        const bool staged = t.prepare_scan_lot(layer, ids, &mask, true, bud, ensure_stg, ptrs);
        t.unpin_all();
        t.complete(t.mark() + 1);
        return staged;
    };
    int budget = 0;
    tier.attach(0, c0.data());
    tier.attach(1, c1.data());

    // 1) Sparse layer 0 only needs 2 primary experts (leaving 2 of its 4 fair-share blocks unused).
    std::vector<uint8_t> m0(32, HostExpertTier::kAdmitInactive);
    m0[0] = HostExpertTier::kAdmitFree;
    m0[1] = HostExpertTier::kAdmitFree;
    require(!run_lot(tier, 0, {0, 1}, m0, budget) && tier.layer_resident(0) == 2 && tier.room(1) == 6,
            "T24: sparse layer 0 uses 2 blocks, leaving 6 free blocks for layer 1");

    // 2) Reversed-order multi-lot (coldest overflow arrives in Lot 0 BEFORE primaries in Lot 1, with duplicates):
    //    Layer 1 has 4 primaries (0..3) and 4 overflows (4..7). With 6 free blocks and 4 outstanding primaries,
    //    Lot 0 must admit ONLY 2 surplus overflows (4, 5) and stream (6, 7), reserving 4 blocks for Lot 1 primaries!
    std::vector<uint8_t> m1(32, HostExpertTier::kAdmitInactive);
    for (int e = 0; e < 4; ++e) m1[size_t(e)] = HostExpertTier::kAdmitFree;
    for (int e = 4; e < 8; ++e) m1[size_t(e)] = HostExpertTier::kAdmitOverflow;
    const uint64_t ev0 = tier.index_stats().evictions;
    require(run_lot(tier, 1, {4, 4, 5, 6, 7}, m1, budget) && tier.layer_resident(1) == 2 && tier.room(1) == 4 &&
                tier.peek(1, 4) >= 0 && tier.peek(1, 5) >= 0 && tier.peek(1, 6) < 0 && tier.peek(1, 7) < 0,
            "T24: cold-first overflow Lot 0 only claims surplus above outstanding primaries");
    require(!run_lot(tier, 1, {0, 1, 2, 3}, m1, budget) && tier.layer_resident(1) == 6 && tier.resident() == 8 &&
                tier.room(1) == 0 && tier.index_stats().evictions == ev0,
            "T24: later primary Lot 1 claims all 4 reserved blocks with zero starvation and zero evictions");

    // 3) Overflow never steals released VRAM-duplicate blocks or evicts live residents, even with high freq and budget > 0;
    //    primary kAdmitFree reclaims the released VRAM-duplicate block cleanly.
    tier.release(0, 0);
    tier.complete(tier.mark() + 1);
    tier.credit(1, 7, 10);
    std::vector<uint8_t> m1b(32, HostExpertTier::kAdmitInactive);
    m1b[6] = HostExpertTier::kAdmitOverflow;
    m1b[7] = HostExpertTier::kAdmitOverflow;
    int ov_budget = 2;
    require(run_lot(tier, 1, {6, 7}, m1b, ov_budget) && tier.peek(0, 0) >= 0 && tier.peek(1, 6) < 0 &&
                tier.peek(1, 7) < 0 && ov_budget == 2 && tier.index_stats().evictions == ev0,
            "T24: overflow never steals released VRAM-duplicate blocks or evicts live residents");
    m1b[6] = HostExpertTier::kAdmitFree;
    require(!run_lot(tier, 1, {6}, m1b, ov_budget) && tier.peek(0, 0) < 0 && tier.peek(1, 6) >= 0 &&
                tier.layer_resident(1) == 7,
            "T24: primary kAdmitFree reclaims safe released VRAM-duplicate block cleanly");

    // 4) Full elastic detach/attach resets layer_seen_ / unseen_layers_, and detached prepare_scan_lot must NOT
    //    mark layer 1 seen before attach(), so layer 0 again reserves fair share for unseen layer 1.
    require(tier.detach(0) == c0.data() && tier.detach(1) == c1.data(), "T24: full elastic detach succeeds");
    {
        std::vector<uint8_t> m_pre(32, HostExpertTier::kAdmitInactive);
        m_pre[0] = HostExpertTier::kAdmitFree;
        require(run_lot(tier, 1, {0}, m_pre, budget), "T24: detached tier streams cleanly without marking layer seen");
    }
    tier.attach(0, c0.data());
    tier.attach(1, c1.data());
    std::vector<uint8_t> m0_after(32, HostExpertTier::kAdmitInactive);
    for (int e = 0; e < 4; ++e) m0_after[size_t(e)] = HostExpertTier::kAdmitFree;
    for (int e = 4; e < 7; ++e) m0_after[size_t(e)] = HostExpertTier::kAdmitOverflow;
    require(run_lot(tier, 0, {4, 5, 6}, m0_after, budget) && tier.layer_resident(0) == 0 && tier.room(0) == 8,
            "T24: after full detach/attach (and detached probe on layer 1), unseen layer 1 + own primaries block layer 0 overflow");
    require(!run_lot(tier, 0, {0, 1, 2, 3}, m0_after, budget) && tier.layer_resident(0) == 4 && tier.room(1) == 4,
            "T24: after full detach/attach, layer 0 fills exact fair share 4 leaving 4 free blocks for unseen layer 1");

    // 4b) CPU-lane admission marks layer 0 seen so layer 1's primaries do not unnecessarily reserve blocks for layer 0.
    require(tier.detach(0) == c0.data() && tier.detach(1) == c1.data(), "T24: second full detach succeeds");
    tier.attach(0, c0.data());
    tier.attach(1, c1.data());
    {
        HostExpertTier::CpuLaneFetch f_cpu{};
        tier.begin_cpu_lane_fetch(0, {0, 1, 2, 3}, [] {}, f_cpu);
        tier.finish_cpu_lane_fetch(f_cpu);
        tier.unpin_all();
        tier.complete(tier.mark() + 1);
        require(tier.layer_resident(0) == 4 && tier.room(1) == 4, "T24: CPU-lane fills layer 0's 4 blocks");
        std::vector<uint8_t> m1_cpu(32, HostExpertTier::kAdmitInactive);
        for (int e = 0; e < 4; ++e) m1_cpu[size_t(e)] = HostExpertTier::kAdmitFree;
        require(!run_lot(tier, 1, {0, 1, 2, 3}, m1_cpu, budget) && tier.layer_resident(1) == 4 && tier.room(1) == 0,
                "T24: CPU-lane admission marked layer 0 seen so layer 1 primaries admit into all 4 remaining free blocks");
    }

    // 5) 3-layer revisit regression: sparse layer 0 takes 2, dense layer 1 takes 6 (4 own + 2 surplus, leaving 4
    //    reserved for unseen layer 2). Revisiting sparse layer 0 before layer 2 runs must NOT steal layer 2's 4 blocks!
    {
        const std::vector<size_t> s3{kBlk, kBlk, kBlk};
        std::vector<char> mem3(12 * kBlk, 0);
        HostExpertTier t3(3, 32, s3, mem3.data(), mem3.size(),
                          [](int l, int e, char * dst) { std::memset(dst, char(l * 30 + e + 1), kBlk); }, 2);
        t3.set_frequency_admission(true);
        std::vector<uint8_t> ml0(32, HostExpertTier::kAdmitInactive);
        ml0[0] = ml0[1] = HostExpertTier::kAdmitFree;
        require(!run_lot(t3, 0, {0, 1}, ml0, budget) && t3.layer_resident(0) == 2 && t3.room(2) == 10,
                "T24: 3-layer sparse L0 uses 2 blocks");
        std::vector<uint8_t> ml1(32, HostExpertTier::kAdmitInactive);
        for (int e = 0; e < 4; ++e) ml1[size_t(e)] = HostExpertTier::kAdmitFree;
        ml1[4] = ml1[5] = HostExpertTier::kAdmitOverflow;
        require(!run_lot(t3, 1, {0, 1, 2, 3, 4, 5}, ml1, budget) && t3.layer_resident(1) == 6 && t3.room(2) == 4,
                "T24: 3-layer dense L1 claims 4 + 2 surplus, leaving 4 reserved for unseen L2");
        // Revisit sparse L0 with 2 new primaries while L2 is still unseen -> must stream (0 blocks stolen from L2!).
        ml0[2] = ml0[3] = HostExpertTier::kAdmitFree;
        require(run_lot(t3, 0, {2, 3}, ml0, budget) && t3.layer_resident(0) == 2 && t3.room(2) == 4,
                "T24: revisiting sparse L0 before unseen L2 never steals L2's 4 reserved blocks");
        std::vector<uint8_t> ml2(32, HostExpertTier::kAdmitInactive);
        for (int e = 0; e < 4; ++e) ml2[size_t(e)] = HostExpertTier::kAdmitFree;
        require(!run_lot(t3, 2, {0, 1, 2, 3}, ml2, budget) && t3.layer_resident(2) == 4 && t3.room(2) == 0,
                "T24: unseen L2 receives all 4 reserved blocks intact");
    }
}

// T25: begin_read_into bounded same-layer cold-eviction admission:
// replaces inactive cold same-layer residents within budget without stealing from other layers,
// protects active/warm residents, and rolls back cleanly on abort_read_into.
void async_read_into_cold_evict_admission() {
    constexpr size_t kBlk = 64;
    const std::vector<size_t> sizes{kBlk, kBlk};
    std::vector<char> c0(4 * kBlk, 0), c1(4 * kBlk, 0);
    HostExpertTier tier(2, 16, sizes, nullptr, 0,
                        [](int l, int e, char * dst) { std::memset(dst, char(1 + l * 32 + e), kBlk); },
                        2, 4 * kBlk, 2);
    tier.set_frequency_admission(true);
    tier.attach(0, c0.data());
    tier.attach(1, c1.data());

    // Fill both layers to their exact fair share (4 blocks each; all at freq = 1).
    tier.ensure(0, {0, 1, 2, 3}, [] {});
    tier.unpin_all();
    tier.ensure(1, {0, 1, 2, 3}, [] {});
    tier.unpin_all();
    tier.complete(tier.mark() + 1);
    require(tier.layer_resident(0) == 4 && tier.layer_resident(1) == 4 && tier.room(0) == 0,
            "T25: initial tier full at 4/4 per layer");

    // 1) Protected active experts (0, 1) stay untouched; hot tail candidates (4, 5) evict cold inactive
    //    same-layer residents (2, 3) within budget=2; candidate (6) overflows to caller staging.
    std::vector<uint8_t> mask(16, HostExpertTier::kAdmitInactive);
    mask[0] = HostExpertTier::kAdmitProtected;
    mask[1] = HostExpertTier::kAdmitProtected;
    mask[4] = HostExpertTier::kAdmitHotEvict;
    mask[5] = HostExpertTier::kAdmitHotEvict;
    mask[6] = HostExpertTier::kAdmitHotEvict;
    tier.credit(0, 4, 2);
    tier.credit(0, 5, 2);
    tier.credit(0, 6, 2);
    int budget = 2;
    std::vector<char> stage(4 * kBlk, 0);
    HostExpertTier::ReadIntoJob job{};
    tier.begin_read_into(0, {0, 4, 5, 6}, stage.data(), kBlk, /*admit_free=*/true, job, &budget, &mask);
    tier.finish_read_into(job);
    require(budget == 0 && job.ptrs.size() == 4 && job.ptrs[0] && job.ptrs[1] && job.ptrs[2] && job.ptrs[3],
            "T25: cold-evict admission consumes exact budget and returns all 4 pointers");
    require(job.ptrs[1][0] == char(1 + 4) && job.ptrs[2][0] == char(1 + 5) && job.ptrs[3][0] == char(1 + 6),
            "T25: admitted and staged experts have exact bytes");
    require(tier.peek(0, 0) >= 0 && tier.peek(0, 1) >= 0 &&
            tier.peek(0, 4) >= 0 && tier.peek(0, 5) >= 0 && tier.peek(0, 6) < 0,
            "T25: protected (0,1) preserved, hot (4,5) admitted, over-budget (6) streamed");
    require(tier.layer_resident(0) == 4 && tier.layer_resident(1) == 4,
            "T25: same-layer eviction never steals blocks from layer 1");
    tier.unpin_ext_blocks(0, job.ext_blocks);
    tier.complete(tier.mark() + 1);

    // 2) Exact frequency floor/tie/dominance boundaries & no cross-layer released stealing:
    //    - Release a block on Layer 1 -> Layer 0 (at fair share 4) must NOT steal Layer 1's released block!
    //    - cand_f == 1 vs vic_f == 1 -> no eviction; cand_f == 2 vs vic_f == 2 (tie) -> no eviction;
    //    - cand_f == 4 vs vic_f == 2 -> strictly hotter evicts!
    tier.release(1, 0);
    tier.complete(tier.mark() + 1);
    for (int e : {0, 1, 4, 5}) tier.credit(0, e, 1);  // Layer 0 residents now have freq >= 2 (0,1: 2; 4,5: 3)
    std::vector<uint8_t> mask2(16, HostExpertTier::kAdmitInactive);
    mask2[7] = HostExpertTier::kAdmitHotEvict;
    mask2[9] = HostExpertTier::kAdmitHotEvict;
    mask2[10] = HostExpertTier::kAdmitHotEvict;
    tier.credit(0, 7, 1);   // cand_f == 1 (< 2) -> must NOT evict
    tier.credit(0, 9, 2);   // cand_f == 2 == vic_f(0)=2 -> tie must NOT evict
    tier.credit(0, 10, 4);  // cand_f == 4 > vic_f(0)=2 -> strictly hotter MUST evict!
    int budget2 = 2;
    HostExpertTier::ReadIntoJob job2{};
    tier.begin_read_into(0, {7, 9, 10}, stage.data(), kBlk, /*admit_free=*/true, job2, &budget2, &mask2);
    tier.finish_read_into(job2);
    require(budget2 == 1 && tier.peek(0, 7) < 0 && tier.peek(0, 9) < 0 && tier.peek(0, 10) >= 0 &&
                tier.peek(1, 0) >= 0 && tier.layer_resident(0) == 4 && tier.layer_resident(1) == 4,
            "T25: respects freq floor/tie/dominance and never steals Layer 1's released block");
    tier.unpin_ext_blocks(0, job2.ext_blocks);
    tier.complete(tier.mark() + 1);

    // 3) Unfenced (used >= safe_) and ext-pinned cold residents are skipped; transactional budget rollback on throw.
    tier.release(1, 0);  // clean up L1's earlier release by restoring via ensure below or touching:
    tier.complete(tier.mark() + 1);
    // Pin all Layer 1 residents via ext_pins -> cold-evict on Layer 1 must stream (0 evictions).
    std::vector<const char *> pin_ptrs;
    std::vector<int> pin_blks;
    tier.pin_ram_hits_ext(1, {0, 1, 2, 3}, pin_ptrs, pin_blks);
    std::vector<uint8_t> mask_pin(16, HostExpertTier::kAdmitInactive);
    mask_pin[8] = HostExpertTier::kAdmitHotEvict;
    tier.credit(1, 8, 5);
    int budget_pin = 1;
    HostExpertTier::ReadIntoJob job_pin{};
    tier.begin_read_into(1, {8}, stage.data(), kBlk, /*admit_free=*/true, job_pin, &budget_pin, &mask_pin);
    tier.finish_read_into(job_pin);
    require(budget_pin == 1 && tier.peek(1, 8) < 0 && job_pin.ptrs[0] == stage.data(),
            "T25: ext-pinned cold residents are never evicted");
    tier.unpin_ext_blocks(1, job_pin.ext_blocks);
    tier.unpin_ext_blocks(1, pin_blks);
    tier.complete(tier.mark() + 1);

    // Transactional rollback: null stage_buf throws on a later over-budget expert -> budget unchanged and block returned.
    std::vector<uint8_t> mask_err(16, HostExpertTier::kAdmitInactive);
    mask_err[11] = HostExpertTier::kAdmitHotEvict;
    tier.credit(1, 11, 5);
    int budget_err = 1;
    HostExpertTier::ReadIntoJob job_err{};
    bool threw_null = false;
    try {
        tier.begin_read_into(1, {11, 12}, nullptr, kBlk, /*admit_free=*/true, job_err, &budget_err, &mask_err);
    } catch (const std::invalid_argument &) {
        threw_null = true;
    }
    require(threw_null && budget_err == 1 && !tier.read_into_active() && tier.peek(1, 11) < 0 && tier.room(1) == 1,
            "T25: throw inside begin_read_into leaves cold_evict_budget unchanged and rolls back reserved block");

    // 4) abort_read_into rolls back unpublished cold-evicted reservation without leaking ext_pins.
    std::vector<uint8_t> mask3(16, HostExpertTier::kAdmitInactive);
    mask3[8] = HostExpertTier::kAdmitHotEvict;
    int budget3 = 1;
    HostExpertTier::ReadIntoJob job3{};
    // Refill the freed block on Layer 1 first so cold-evict runs cleanly.
    tier.ensure(1, {13}, [] {});
    tier.unpin_all();
    tier.complete(tier.mark() + 1);
    tier.begin_read_into(1, {8}, stage.data(), kBlk, /*admit_free=*/true, job3, &budget3, &mask3);
    tier.abort_read_into(job3);
    require(tier.safe_free_blocks(1) == 1 && tier.room(1) == 1,
            "T25: safe_free_blocks matches unfenced free block after abort_read_into");
    require(tier.peek(1, 8) < 0 && !tier.read_into_active() && tier.room(1) == 1,
            "T25: abort_read_into returns unpublished cold-evicted block cleanly to free list");
    require(tier.detach(0) == c0.data() && tier.detach(1) == c1.data(),
            "T25: zero leaked ext_pins after cold-evict admission and abort");

    // 5) finish_read_into marks layer seen only when n_admit > 0 (integrates cleanly with prepare_scan_lot unseen reserve).
    tier.attach(0, c0.data());
    tier.attach(1, c1.data());
    HostExpertTier::ReadIntoJob job_seen{};
    tier.begin_read_into(0, {0, 1, 2, 3}, stage.data(), kBlk, /*admit_free=*/true, job_seen);
    tier.finish_read_into(job_seen);
    tier.unpin_ext_blocks(0, job_seen.ext_blocks);
    tier.complete(tier.mark() + 1);
    std::vector<uint8_t> m1_seen(16, HostExpertTier::kAdmitInactive);
    for (int e = 0; e < 4; ++e) m1_seen[size_t(e)] = HostExpertTier::kAdmitFree;
    std::vector<const char *> ps_ptrs;
    int ps_bud = 0;
    const bool ps_staged = tier.prepare_scan_lot(
        1, {0, 1, 2, 3}, &m1_seen, true, ps_bud,
        [&](size_t) { return stage.data(); }, ps_ptrs);
    tier.unpin_all();
    tier.complete(tier.mark() + 1);
    require(!ps_staged && tier.layer_resident(0) == 4 && tier.layer_resident(1) == 4,
            "T25: finish_read_into marked layer 0 seen so layer 1 claims all 4 remaining free blocks");
    require(tier.detach(0) == c0.data() && tier.detach(1) == c1.data(),
            "T25: final detach succeeds with zero leaked pins");
}

static void raw_part_loader_and_row_major_flags() {
    // Verify set_raw_part_loader + ptr_row_major for both inline (readers=1) and ReadPool (readers=4) paths,
    // plus opt-in set_reader_low_priority(true) smoke coverage.
    constexpr size_t kPart = 100;
    constexpr size_t kBlk = 3 * kPart;
    for (int readers : {1, 4}) {
        std::vector<char> mem(3 * kBlk, 0);
        std::atomic<int> col_calls{0}, raw_calls{0};
#if defined(__linux__)
        errno = 0;
        const int caller_nice = getpriority(PRIO_PROCESS, 0);
        const bool have_caller_nice = !(caller_nice == -1 && errno != 0);
        std::atomic<int> seen_worker_nice{-100};
#endif
        HostExpertTier tier(1, 16, {kBlk}, mem.data(), mem.size(),
                            [](int, int, char *) { throw std::logic_error("whole loader unused when part loader set"); },
                            readers);
        tier.set_frequency_admission(true);
        tier.set_reader_low_priority(true);
        tier.set_part_loader(3, [&](int, int e, int p, char * dst) {
            col_calls.fetch_add(1, std::memory_order_relaxed);
#if defined(__linux__)
            errno = 0;
            const int wn = getpriority(PRIO_PROCESS, 0);
            if (!(wn == -1 && errno != 0)) seen_worker_nice.store(wn, std::memory_order_relaxed);
#endif
            std::memset(dst + size_t(p) * kPart, char(0x10 + e * 3 + p), kPart);
        });
        tier.set_raw_part_loader([&](int, int e, int p, char * dst) {
            raw_calls.fetch_add(1, std::memory_order_relaxed);
            std::memset(dst + size_t(p) * kPart, char(0x80 + e * 3 + p), kPart);
        });

        // 1) begin_read_into: 3 free blocks admit {0,1,2} via part_load_ (row_major=0); overflow {3,4,3}
        //    streams into staging via raw_part_load_ (row_major=1) with duplicate ID 3 deduplicated.
        std::vector<char> stage(6 * kBlk, 0);
        HostExpertTier::ReadIntoJob job{};
        tier.begin_read_into(0, {0, 1, 2, 3, 4, 3}, stage.data(), kBlk, /*admit_free=*/true, job);
#if defined(__linux__)
        if (readers > 1) {
            // Let background ReadPool workers complete the batch (without main-thread helping) so we observe
            // their lowered thread priority directly.
            while (!tier.read_into_done(job)) std::this_thread::yield();
        }
#endif
        tier.finish_read_into(job);
#if defined(__linux__)
        if (readers > 1 && have_caller_nice) {
            const int expected_nice = std::min(19, caller_nice + 10);
            require(seen_worker_nice.load() == expected_nice,
                    "T26: ReadPool worker lowered priority relatively to min(19, caller_nice + 10)");
        }
#endif
        require(job.ptrs.size() == 6 && job.ptr_row_major.size() == 6, "T26: read_into vector sizes");
        require(job.ptr_row_major[0] == 0 && job.ptr_row_major[1] == 0 && job.ptr_row_major[2] == 0,
                "T26: admitted read_into experts marked col-major (0)");
        require(job.ptr_row_major[3] == 1 && job.ptr_row_major[4] == 1 && job.ptr_row_major[5] == 1,
                "T26: staged overflow read_into experts marked row-major (1)");
        require(job.ptrs[3] == job.ptrs[5], "T26: duplicate staged ID shares single pointer");
        for (int e : {0, 1, 2}) {
            require(tier.peek(0, e) >= 0, "T26: admitted expert present in HostTier");
            for (int p = 0; p < 3; ++p) {
                require(job.ptrs[size_t(e)][size_t(p) * kPart] == char(0x10 + e * 3 + p),
                        "T26: admitted read_into bytes came from part_load_");
            }
        }
        for (size_t idx : {size_t(3), size_t(4), size_t(5)}) {
            const int e = (idx == 4) ? 4 : 3;
            require(tier.peek(0, e) < 0, "T26: staged expert not admitted");
            for (int p = 0; p < 3; ++p) {
                require(job.ptrs[idx][size_t(p) * kPart] == char(0x80 + e * 3 + p),
                        "T26: staged read_into bytes came from raw_part_load_");
            }
        }
        require(col_calls.load() == 9 && raw_calls.load() == 6,
                "T26: 3 admitted x 3 parts (col) + 2 unique staged x 3 parts (raw)");
        tier.unpin_ext_blocks(0, job.ext_blocks);
        tier.complete(tier.mark() + 1);

        // 2) begin_cpu_lane_fetch: {0} RAM hit (row_major=0), {5} 1-shot cold miss bypassed into scratch
        //    (raw_part_load_, row_major=1), {6} hot miss admitted (part_load_, row_major=0), duplicate {5} (1).
        for (int e : {0, 1, 2}) tier.credit(0, e, 5);
        tier.credit(0, 6, 10);
        col_calls.store(0);
        raw_calls.store(0);
        HostExpertTier::CpuLaneFetch f{};
        tier.begin_cpu_lane_fetch(0, {0, 5, 6, 5}, {}, f);
        tier.finish_cpu_lane_fetch(f);
        require(f.ptrs.size() == 4 && f.ptr_row_major.size() == 4, "T26: cpu_lane_fetch sizes");
        require(f.ptr_row_major[0] == 0 && f.ptr_row_major[1] == 1 &&
                f.ptr_row_major[2] == 0 && f.ptr_row_major[3] == 1,
                "T26: cpu_lane_fetch ptr_row_major flags exact for hit/bypass/admit/dup");
        require(f.ptrs[1] == f.ptrs[3], "T26: duplicate bypassed miss shares scratch pointer");
        require(tier.peek(0, 5) < 0 && tier.peek(0, 6) >= 0, "T26: cold 5 bypassed, hot 6 admitted");
        for (int p = 0; p < 3; ++p) {
            require(f.ptrs[0][size_t(p) * kPart] == char(0x10 + 0 * 3 + p), "T26: hit 0 bytes col-major");
            require(f.ptrs[1][size_t(p) * kPart] == char(0x80 + 5 * 3 + p), "T26: bypassed 5 bytes raw row-major");
            require(f.ptrs[2][size_t(p) * kPart] == char(0x10 + 6 * 3 + p), "T26: admitted 6 bytes col-major");
        }
        require(col_calls.load() == 3 && raw_calls.load() == 3,
                "T26: 1 admitted x 3 parts (col) + 1 unique bypassed x 3 parts (raw)");
        tier.unpin_all();
        tier.complete(tier.mark() + 1);
    }
}

void async_prefill_admit_free() {
    constexpr size_t kBlk = 64;
    // 2 layers, 4 blocks per layer fair share (8 total blocks)
    std::vector<char> mem(8 * kBlk);
    std::atomic<int> loads{0};
    std::atomic<bool> block_abort{false};
    std::mutex mu;
    std::condition_variable cv;
    bool hit_slow = false;
    tqllm::HostExpertTier tier(
        2, 16, {kBlk, kBlk}, mem.data(), mem.size(),
        [&](int layer, int expert, char * dst) {
            if (block_abort.load() && expert == 9) {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    hit_slow = true;
                }
                cv.notify_all();
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            std::memset(dst, char((layer * 32) + expert + 1), kBlk);
            ++loads;
        },
        /*readers=*/3);

    // Normal free-block admission respects per-layer share (4 blocks), ignores duplicates, zero evictions
    require(tier.start_prefill_admit_free(0, {1, 2, 1, 3, 4, 5}), "async free-block admit started");
    require(tier.peek(0, 1) < 0 && tier.layer_resident(0) == 0,
            "pending read reservations are invisible to cache lookups");
    tier.finish_prefill_admit_free();
    require(tier.layer_resident(0) == 4, "layer 0 capped at fair share (4/8 blocks)");
    require(loads.load() == 4, "4 unique blocks loaded");
    require(tier.stats().loads == 4 && tier.index_stats().evictions == 0, "no evictions during free admit");
    require(tier.room(0) == 4 && tier.peek(0, 5) < 0, "excess expert beyond share skipped");
    for (int e : {1, 2, 3, 4}) {
        require(tier.peek(0, e) >= 0, "admitted expert present");
        require(static_cast<unsigned char>(tier.peek_ptr(0, e)[0]) == static_cast<unsigned char>(e + 1),
                "admitted payload bytes intact");
    }

    // Cancelling the wave discards its unpublished reservations.
    block_abort.store(true);
    require(tier.start_prefill_admit_free(1, {9, 10, 11, 12}), "layer 1 free-block admit started");
    {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return hit_slow; });
    }
    tier.abort_prefill_admit_free();
    require(tier.layer_resident(1) == 0 && tier.peek(1, 9) < 0,
            "cancelled prefetch leaves no published or partially read block");
    block_abort.store(false);
    require(tier.start_prefill_admit_free(1, {10, 11, 12, 13, 14}), "refill layer 1 after abort");
    tier.finish_prefill_admit_free();
    require(tier.layer_resident(1) == 4, "layer 1 fills cleanly to share after abort");
}

static void prefill_vs_decode_cpu_lane_freq_isolation() {
    constexpr size_t kBlk = 4096;
    const std::vector<size_t> sizes{kBlk};
    std::vector<char> mem(4 * kBlk, 0);
    HostExpertTier tier(1, 32, sizes, mem.data(), mem.size(),
                        [](int, int e, char * dst) { std::memset(dst, char(e + 1), kBlk); }, 2);
    tier.set_frequency_admission(true);

    // 1) Seed 4 decode working-set experts {0..3} via is_decode=true: admitted blocks get min_freq=4.
    {
        HostExpertTier::CpuLaneFetch fd{};
        tier.begin_cpu_lane_fetch(0, {0, 1, 2, 3}, [] {}, fd, /*is_decode=*/true);
        tier.finish_cpu_lane_fetch(fd);
        tier.unpin_all();
        tier.complete(tier.mark() + 1);
    }
    for (int e = 0; e < 4; ++e) {
        require(tier.peek(0, e) >= 0 && tier.frequency(0, e) >= 4,
                "T25: decode CPU-lane admissions establish min_freq=4 working-set protection");
    }

    // 2) Unrelated prefill CPU-lane scan (`is_decode=false`) across {8..15} (even repeated twice!)
    //    must NOT floor hits or misses to 4 and must NOT evict any `freq >= 4` decode working-set block.
    for (int pass = 0; pass < 2; ++pass) {
        HostExpertTier::CpuLaneFetch fp{};
        tier.begin_cpu_lane_fetch(0, {8, 9, 10, 11, 12, 13, 14, 15}, [] {}, fp, /*is_decode=*/false);
        tier.finish_cpu_lane_fetch(fp);
        tier.unpin_all();
        tier.complete(tier.mark() + 1);
    }
    for (int e = 8; e < 16; ++e) {
        require(tier.frequency(0, e) <= 2 && tier.peek(0, e) < 0,
                "T25: prefill CPU-lane scan (is_decode=false) never floors to 4 or evicts decode working set");
    }
    for (int e = 0; e < 4; ++e) {
        require(tier.peek(0, e) >= 0, "T25: decode working set {0..3} survives unrelated 2-pass prefill scan intact");
    }

    // 3) Also verify prefill hit (`is_decode=false`) on an unfilled/free-admitted block stays at freq <= 2 (not 4).
    std::vector<char> mem2(4 * kBlk, 0);
    HostExpertTier tier2(1, 16, sizes, mem2.data(), mem2.size(),
                         [](int, int e, char * dst) { std::memset(dst, char(e + 1), kBlk); }, 2);
    tier2.set_frequency_admission(true);
    for (int pass = 0; pass < 2; ++pass) {
        HostExpertTier::CpuLaneFetch fp{};
        tier2.begin_cpu_lane_fetch(0, {5}, [] {}, fp, /*is_decode=*/false);
        tier2.finish_cpu_lane_fetch(fp);
        tier2.unpin_all();
        tier2.complete(tier2.mark() + 1);
    }
    require(tier2.peek(0, 5) >= 0 && tier2.frequency(0, 5) == 2,
            "T25: free-block prefill admission + hit (is_decode=false) stays at natural freq=2 without flooring to 4");
}

static void read_into_reclaims_released_at_share() {
    // 1) Pure HostTierIndex layer_live_resident accounting across release / touch / restore_mru / drop / retire / evict.
    {
        HostTierIndex idx(2, 16, 8);
        for (int e = 0; e < 4; ++e) require(idx.take(0, e, no_fence) >= 0, "fill layer 0 share");
        for (int e = 0; e < 4; ++e) require(idx.take(1, e, no_fence) >= 0, "fill layer 1 share");
        idx.unpin_all();
        idx.complete(idx.mark() + 1);
        require(idx.layer_resident(0) == 4 && idx.layer_released(0) == 0 && idx.layer_live_resident(0) == 4,
                "T26: initial live counts match resident");
        idx.release(0, 0);
        idx.release(0, 1);
        require(idx.layer_resident(0) == 4 && idx.layer_released(0) == 2 && idx.layer_live_resident(0) == 2,
                "T26: release decrements layer_live_resident without dropping layer_resident");
        require(idx.find(0, 0) >= 0 && idx.layer_released(0) == 1 && idx.layer_live_resident(0) == 3,
                "T26: find()/touch() clears released flag and restores layer_live_resident");
        idx.unpin_all();
        idx.release(0, 0);
        idx.restore_mru(idx.peek(0, 1));
        require(idx.layer_released(0) == 1 && idx.layer_live_resident(0) == 3,
                "T26: restore_mru restores layer_live_resident");
        idx.release(0, 2);
        idx.drop(idx.peek(0, 2));
        require(idx.layer_resident(0) == 3 && idx.layer_released(0) == 1 && idx.layer_live_resident(0) == 2,
                "T26: drop of released block decrements both resident and released");
        const int b0 = idx.peek(0, 0);
        idx.retire({b0});
        require(idx.layer_resident(0) == 2 && idx.layer_released(0) == 0 && idx.layer_live_resident(0) == 2,
                "T26: retire of released block decrements both resident and released");
    }
    // 1b) Under freq_mode_, take() fences an unfenced prior-epoch released block instead of evicting live residents.
    {
        HostTierIndex idx(1, 16, 4);
        idx.set_frequency_admission(true);
        for (int e = 0; e < 4; ++e) require(idx.take(0, e, no_fence) >= 0, "T26b: fill");
        idx.unpin_all();
        idx.complete(idx.mark() + 1);  // all 4 blocks safe (used < safe_)
        const int b0 = idx.peek(0, 0);
        idx.release(0, 0);
        (void)idx.mark();  // b0.used is now in an unfenced prior epoch (safe_ <= b0.used < epoch_)
        int fenced = 0;
        const int b_new = idx.take(0, 4, [&] { ++fenced; });
        require(fenced == 1 && b_new == b0 && idx.peek(0, 1) >= 0 && idx.peek(0, 2) >= 0 && idx.peek(0, 3) >= 0,
                "T26b: freq_mode take() fences prior-epoch released block before evicting live residents");
    }

    // 2) HostExpertTier::begin_read_into reclaims same-layer released VRAM duplicates even when layer_resident == share.
    constexpr size_t kBlk = 4096;
    const std::vector<size_t> sizes{kBlk, kBlk};
    std::vector<char> mem(8 * kBlk, 0);  // 2 layers -> share = 4 blocks per layer
    HostExpertTier tier(2, 32, sizes, mem.data(), mem.size(),
                        [](int l, int e, char * dst) { std::memset(dst, char(l * 32 + e + 1), kBlk); }, 2);
    tier.set_frequency_admission(true);
    tier.ensure(0, {0, 1, 2, 3}, no_fence);
    tier.ensure(1, {0, 1, 2, 3}, no_fence);
    tier.unpin_all();
    tier.complete(tier.mark() + 1);
    // Simulate 2 layer-0 experts moving to VRAM (marked released in HostTier).
    tier.release(0, 0);
    tier.release(0, 1);
    tier.complete(tier.mark() + 1);
    require(tier.layer_resident(0) == 4 && tier.layer_live_resident(0) == 2,
            "T26: layer 0 has 2 live + 2 released blocks at share=4");

    std::vector<char> stage(4 * kBlk, 0);
    HostExpertTier::ReadIntoJob job{};
    tier.begin_read_into(0, {10, 11, 12}, stage.data(), kBlk, /*admit_free=*/true, job);
    tier.finish_read_into(job);
    tier.unpin_ext_blocks(0, job.ext_blocks);
    require(tier.peek(0, 10) >= 0 && tier.peek(0, 11) >= 0 && tier.peek(0, 12) < 0,
            "T26: begin_read_into reclaims exactly the 2 released duplicates and streams the 3rd miss");
    require(tier.layer_resident(0) == 4 && tier.layer_live_resident(0) == 4 && tier.layer_live_resident(1) == 4,
            "T26: both layers end at 4/4 live blocks with 0 cross-layer stealing");

    // 3a) Multi-turn fair-share isolation: Turn 1 marks every layer seen with 1 block; Turn 2 on Layer 0
    //     must still respect Layers 1..2's remaining fair-share deficits (both begin_read_into & start_prefill_admit_free).
    {
        const std::vector<size_t> s3{kBlk, kBlk, kBlk};
        std::vector<char> m3(12 * kBlk, 0);  // 3 layers -> share = 4
        HostExpertTier t3(3, 32, s3, m3.data(), m3.size(),
                          [](int l, int e, char * dst) { std::memset(dst, char(l * 32 + e + 1), kBlk); }, 2);
        std::vector<char> stg(8 * kBlk, 0);
        HostExpertTier::ReadIntoJob j{};
        for (int l = 0; l < 3; ++l) {
            t3.begin_read_into(l, {0}, stg.data(), kBlk, /*admit_free=*/true, j);
            t3.finish_read_into(j);
            t3.unpin_ext_blocks(l, j.ext_blocks);
        }
        // All 3 layers are now seen with 1/4 live blocks (deficit = 3 each; 9 free blocks remain).
        t3.begin_read_into(0, {1, 2, 3, 4, 5}, stg.data(), kBlk, /*admit_free=*/true, j);
        t3.finish_read_into(j);
        t3.unpin_ext_blocks(0, j.ext_blocks);
        require(t3.layer_live_resident(0) == 4 && t3.peek(0, 3) >= 0 && t3.peek(0, 4) < 0 && t3.safe_free_blocks(1) == 6,
                "T26: Turn-2 begin_read_into respects seen peers' fair-share deficits (leaves 6 free for L1+L2)");
        require(t3.start_prefill_admit_free(1, {1, 2, 3, 4, 5}), "T26: start_prefill_admit_free runs for L1");
        t3.finish_prefill_admit_free();
        require(t3.layer_live_resident(1) == 4 && t3.peek(1, 3) >= 0 && t3.peek(1, 4) < 0 && t3.safe_free_blocks(2) == 3,
                "T26: start_prefill_admit_free respects L2 deficit and leaves 3 free blocks");
        t3.begin_read_into(2, {1, 2, 3}, stg.data(), kBlk, /*admit_free=*/true, j);
        t3.finish_read_into(j);
        t3.unpin_ext_blocks(2, j.ext_blocks);
        require(t3.layer_live_resident(2) == 4 && t3.resident() == 12,
                "T26: L2 receives all remaining reserved blocks and fills tier to 12/12");
    }

    // 3b) Class-remainder surplus + released-first reclamation without draining reserved free blocks.
    {
        const std::vector<size_t> s3{kBlk, kBlk, kBlk};
        std::vector<char> m3(14 * kBlk, 0);  // 3 layers -> share = 4, 2 class-remainder surplus blocks
        HostExpertTier t3(3, 32, s3, m3.data(), m3.size(),
                          [](int l, int e, char * dst) { std::memset(dst, char(l * 32 + e + 1), kBlk); }, 2);
        std::vector<char> stg(8 * kBlk, 0);
        HostExpertTier::ReadIntoJob j{};
        t3.begin_read_into(0, {0, 1}, stg.data(), kBlk, /*admit_free=*/true, j);
        t3.finish_read_into(j);
        t3.unpin_ext_blocks(0, j.ext_blocks);
        // L1 may claim its 4 + 2 class-remainder surplus = 6, reserving 2 for L0 + 4 for L2 = 6 free blocks.
        t3.begin_read_into(1, {0, 1, 2, 3, 4, 5, 6}, stg.data(), kBlk, /*admit_free=*/true, j);
        t3.finish_read_into(j);
        t3.unpin_ext_blocks(1, j.ext_blocks);
        require(t3.layer_live_resident(1) == 6 && t3.peek(1, 5) >= 0 && t3.peek(1, 6) < 0 && t3.safe_free_blocks(2) == 6,
                "T26: dense layer claims class-remainder surplus while preserving L0+L2 fair-share deficits");
        // Release 4 blocks on L1 (dropping live from 6 -> 2 < share=4): reclaiming must reuse 2 of L1's released
        // duplicates up to share=4 (streaming the 3rd) without touching the 6 free blocks reserved for L0 and L2.
        for (int e : {0, 1, 2, 3}) t3.release(1, e);
        t3.complete(t3.mark() + 1);
        t3.begin_read_into(1, {7, 8, 9}, stg.data(), kBlk, /*admit_free=*/true, j);
        t3.finish_read_into(j);
        t3.unpin_ext_blocks(1, j.ext_blocks);
        require(t3.peek(1, 7) >= 0 && t3.peek(1, 8) >= 0 && t3.peek(1, 9) < 0 &&
                    t3.layer_live_resident(1) == 4 && t3.safe_free_blocks(2) == 6,
                "T26: released-first reclamation refills to share=4 and keeps all 6 reserved free blocks untouched");
    }

    // 3c) Under-share stage_buf=nullptr admission never throws or strands under peer decode excess or
    //     unfenced released blocks (NemoChonk Pass-A and start_prefill_admit_free regression guard).
    {
        const std::vector<size_t> s3{kBlk, kBlk, kBlk};
        std::vector<char> m3(30 * kBlk, 0);  // 3 layers -> share = 10
        HostExpertTier t3(3, 32, s3, m3.data(), m3.size(),
                          [](int l, int e, char * dst) { std::memset(dst, char(l * 32 + e + 1), kBlk); }, 2);
        HostExpertTier::ReadIntoJob j{};
        t3.ensure(0, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, no_fence);  // decode excess: 12 > share=10
        t3.ensure(1, {0, 1, 2, 3, 4, 5}, no_fence);
        t3.ensure(2, {0, 1, 2, 3, 4, 5}, no_fence);
        t3.unpin_all();
        t3.complete(t3.mark() + 1);
        t3.begin_read_into(1, {10, 11, 12, 13}, nullptr, 0, /*admit_free=*/true, j);
        t3.finish_read_into(j);
        t3.unpin_ext_blocks(1, j.ext_blocks);
        require(t3.layer_resident(1) == 10 && t3.safe_free_blocks(2) == 2,
                "T26: under-share stage_buf=nullptr succeeds under peer decode excess");

        HostExpertTier t3u(3, 32, s3, m3.data(), m3.size(),
                           [](int l, int e, char * dst) { std::memset(dst, char(l * 32 + e + 1), kBlk); }, 2);
        t3u.ensure(0, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, no_fence);
        t3u.ensure(1, {0, 1, 2, 3, 4, 5, 6, 7}, no_fence);
        t3u.unpin_all();
        for (int e : {0, 1, 2, 3}) t3u.release(0, e);  // unfenced (open epoch)
        t3u.begin_read_into(1, {20, 21}, nullptr, 0, /*admit_free=*/true, j);
        t3u.finish_read_into(j);
        t3u.unpin_ext_blocks(1, j.ext_blocks);
        require(t3u.layer_resident(1) == 10 && t3u.safe_free_blocks(2) == 10,
                "T26: under-share stage_buf=nullptr succeeds with unfenced peer released blocks");
        require(t3u.start_prefill_admit_free(2, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10}),
                "T26: start_prefill_admit_free launches for L2 despite unfenced peer released blocks");
        t3u.finish_prefill_admit_free();
        require(t3u.layer_resident(2) == 10 && t3u.safe_free_blocks(2) == 0,
                "T26: start_prefill_admit_free fills L2 to share=10 without stranding free blocks");
    }
}

void run_host_expert_tier_wtinylfu_tests();

int main() {
    try {
        lru_order(); unfenced_blocks_wait(); fence_covers_submitted_only(); pins_hold(); released_blocks(); released_stays(); ensure_reads_once(); size_classes(); demote_once();
        elastic_chunks(); fit_chunks(); held_runs(); warm_start(); demote_and_byte_stats(); persistent_read_pool(); part_loader_fanout();
        frequency_admission_and_bypass(); chunk_slack_packing(); async_cpu_lane_fetch(); ext_pins_and_touch_dma();
        streaming_cpu_lane_fetch(); fair_prefill_scan_lot_admission(); freq_gated_nonblocking_demote();
        exception_safety_and_abort_cleanup(); multiclass_freq_aging_and_find_pinned();
        unique_storage_read_tracking(); deficit_weighted_class_packing(); async_read_into_and_admit();
        cpu_lane_fetch_two_pass_protects_same_batch_hits(); surplus_free_and_released_reclamation();
        async_read_into_cold_evict_admission(); raw_part_loader_and_row_major_flags();
        async_prefill_admit_free();
        prefill_vs_decode_cpu_lane_freq_isolation();
        read_into_reclaims_released_at_share();
        run_host_expert_tier_wtinylfu_tests();
    } catch (const std::exception & e) { std::fprintf(stderr, "host_expert_tier: FAIL %s\n", e.what()); return 1; }
    std::printf("host_expert_tier: ok\n");
    return 0;
}
