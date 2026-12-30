// Host RAM expert tier: whatever memory it is made with, one layer call can miss every expert of its layer and still find a
// block for each (no GPU, no model file, no expert memory: the loader only notes where it would write).
// The truth here is the tier itself: it is asked for a whole layer, and the addresses it hands out are checked against the
// memory it was given. No expected number comes from the split's own rules. Qwen4-35B TQX_M stopped at its start because a
// tier of 600 blocks held 165 for its 11 smaller layers ("no host tier block for a miss").
#include "host_expert_tier.hpp"
#include "core/device_free.hpp"
#include "models/qwen/qwen4exp/decode_rules.hpp"
#include "models/qwen/qwen4exp/memory_plan.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

using tqllm::HostExpertTier;

namespace {
int fails = 0, tiers = 0;
void check(bool ok, const std::string & what) {
    if (ok) return;
    if (++fails <= 20) std::printf("FAIL %s\n", what.c_str());
}

// address ranges only: nothing below reads or writes them
char * fake_memory(uint64_t at) { return reinterpret_cast<char *>(uintptr_t(at)); }
constexpr uint64_t kBase = uint64_t(1) << 44, kChunks = uint64_t(1) << 45;

struct Shape {
    int experts = 0;
    std::vector<size_t> layer_bytes;  // 0: a layer the tier never holds
    std::string name;
    size_t whole_layers() const {     // one layer of every size, counted here
        size_t sum = 0;
        for (size_t b : std::set<size_t>(layer_bytes.begin(), layer_bytes.end())) sum += b;
        return sum * size_t(experts);
    }
    size_t all() const { size_t sum = 0; for (size_t b : layer_bytes) sum += b * size_t(experts); return sum; }
};

struct Tier {
    const Shape & s;
    size_t bytes, chunk_bytes;
    std::mutex mu;
    std::set<std::pair<int, const char *>> written;  // layer, address of every read of this call
    HostExpertTier t;
    std::mt19937_64 rng{12345};
    std::string what;

    Tier(const Shape & shape, size_t bytes_, size_t chunk = 0, int chunks = 0)
        : s(shape), bytes(bytes_), chunk_bytes(chunk),
          t(int(shape.layer_bytes.size()), shape.experts, shape.layer_bytes, fake_memory(kBase), bytes_,
            [this](int l, int, char * dst) { std::lock_guard<std::mutex> g(mu); written.insert({l, dst}); }, 1, chunk, chunks),
          what(shape.name + ", " + std::to_string(bytes_) + " bytes") { ++tiers; }

    // One call of the bank cache: `in_bank` of the layer's experts are on the card (their blocks are released in this very
    // call and may not be reused in it), every other one is a miss.
    bool layer_call(int layer, int in_bank) {
        t.mark();
        std::vector<int> miss;
        for (int e = 0; e < s.experts; ++e)
            if (int(rng() % uint64_t(s.experts)) < in_bank) t.release(layer, e); else miss.push_back(e);
        written.clear();
        t.ensure(layer, miss, [] {});
        std::vector<const char *> at;
        bool ok = true;
        for (int e : miss) {
            const char * p = t.peek_ptr(layer, e);
            ok &= p != nullptr;
            if (p) at.push_back(p);
        }
        std::sort(at.begin(), at.end());
        const size_t size = s.layer_bytes[size_t(layer)];
        for (size_t i = 1; i < at.size(); ++i) ok &= size_t(at[i] - at[i - 1]) >= size;
        for (const auto & w : written) ok &= inside(w.second, size);
        t.unpin_all();
        return ok;
    }
    bool inside(const char * p, size_t size) const {
        const uint64_t a = uint64_t(reinterpret_cast<uintptr_t>(p));
        if (a >= kBase && a < kChunks) return a + size <= kBase + bytes;
        const uint64_t c = (a - kChunks) / chunk_bytes;  // an elastic chunk: whole inside it, and it is attached
        return a >= kChunks && a + size <= kChunks + (c + 1) * chunk_bytes && int(c) < t.chunks() && t.attached(int(c));
    }
    // every held expert of every layer: no two share a byte
    bool apart() const {
        std::vector<std::pair<uint64_t, uint64_t>> held;
        t.for_each([&](int l, int, const char * p) {
            const uint64_t a = uint64_t(reinterpret_cast<uintptr_t>(p));
            held.push_back({a, a + s.layer_bytes[size_t(l)]});
        });
        std::sort(held.begin(), held.end());
        for (size_t i = 1; i < held.size(); ++i) if (held[i].first < held[i - 1].second) return false;
        return !held.empty();
    }
    void run() {
        for (int in_bank : {0, s.experts / 3})
            for (size_t l = 0; l < s.layer_bytes.size(); ++l)
                if (s.layer_bytes[l] && !layer_call(int(l), in_bank)) {
                    check(false, what + ": layer " + std::to_string(l) + " does not find a block for every expert it can miss");
                    return;
                }
        check(apart(), what + ": two experts share memory");
    }
};

std::vector<Shape> shapes() {
    // expert sizes of real files (Flash-Next IQ3_S has seven), and far apart ones
    const std::vector<std::vector<size_t>> sizes{
        {1323008, 1454080, 1100000, 1228000, 1356000, 1700000, 2000000},
        {2660000, 1475000, 1675000, 1825000, 1925000, 2125000, 2275000},
        {900000, 5400000, 2700000, 1000001, 7000003, 1300009, 640000}};
    std::vector<Shape> out;
    for (size_t v = 0; v < sizes.size(); ++v)
        for (int classes = 1; classes <= 7; ++classes)
            for (int experts : {128, 256, 512})
                for (int odd : {1, 2, 40 / classes}) {  // layers of each size but the first
                    Shape s; s.experts = experts;
                    s.layer_bytes.assign(41, sizes[v][0]);
                    for (int k = 1; k < classes; ++k)
                        for (int i = 0; i < odd; ++i) s.layer_bytes[size_t((k - 1) * odd + i)] = sizes[v][size_t(k)];
                    s.layer_bytes[40] = 0;  // held by another card
                    s.name = "sizes " + std::to_string(v) + ", " + std::to_string(classes) + " classes, " + std::to_string(experts) +
                             " experts, " + std::to_string(odd) + " layers each";
                    out.push_back(std::move(s));
                    if (classes == 1) break;
                }
    return out;
}
}  // namespace

int main() {
    const auto all = shapes();
    for (const auto & s : all) {
        const size_t least = HostExpertTier::least_bytes(s.layer_bytes, s.experts);
        check(least == s.whole_layers(), s.name + ": the least memory is one layer of every size");
        // from the least memory over the sizes where the split by bytes starts to suffice
        for (size_t bytes : {least, least + 1, least + least / 7, least + least / 2, 3 * least})
            Tier(s, bytes).run();
    }
    {   // the memory left for a tier from the least up to every expert, 1 GB apart: more of it never makes a layer fail
        Shape s; s.experts = 256; s.name = "Qwen4-35B TQX_M";
        s.layer_bytes.assign(40, 1454080);
        for (int l : {0, 1, 2, 3, 4, 5, 6, 36, 37, 38, 39}) s.layer_bytes[size_t(l)] = 1323008;
        const size_t least = HostExpertTier::least_bytes(s.layer_bytes, s.experts);
        for (size_t bytes = least; bytes < s.all() + 1000000000; bytes += 1000000000) Tier(s, std::min(bytes, s.all())).run();
        Tier(s, 600 * size_t(1454080)).run();  // the tier of the report
        // one expert less than a whole layer of each size is too little: the test can see a tier that is too small
        Tier small(s, least - 1323008);
        bool ok = true;
        for (int l = 0; l < 40; ++l) ok &= small.layer_call(l, 0);
        check(!ok, "a tier below the least memory is seen as too small");
    }
    {   // elastic chunks come and go with the RAM other programs leave: what was asked to stay available stays so, no block
        // of a chunk that was given back is handed out, and the base memory alone still serves every layer
        std::mt19937_64 rng(7);
        for (size_t i = 0; i < all.size(); i += 9) {
            const auto & s = all[i];
            const size_t chunk = size_t(512) << 20;
            Tier t(s, HostExpertTier::least_bytes(s.layer_bytes, s.experts), chunk, 9);
            uint64_t others = 0, taken = 0;
            const uint64_t ram = uint64_t(12) << 30;
            std::vector<char> used(9, 0);
            const auto available = [&] { return ram - std::min(ram, others + taken); };
            const auto alloc = [&](size_t b) -> char * {
                size_t k = 0; while (used[k]) ++k;  // detached from the last, attached from the first: chunk k's own place
                used[k] = 1; taken += b;
                return fake_memory(kChunks + k * chunk);
            };
            const auto release = [&](char * m) {
                used[size_t((uint64_t(reinterpret_cast<uintptr_t>(m)) - kChunks) / chunk)] = 0; taken -= chunk;
            };
            for (int step = 0; step < 12; ++step) {
                others = rng() % (ram + 1);
                const uint64_t need = rng() % (uint64_t(8) << 30);
                const int most = rng() % 3 ? 9 : int(rng() % 10), n0 = t.t.attached_chunks();
                const uint64_t have = available(), taken0 = taken;
                const bool settled = tqllm::tier_chunks_settled(t.t, need, have, most);
                const int n = tqllm::fit_tier_chunks(t.t, need, available, alloc, release, true, most);
                check(!settled || (n == n0 && taken == taken0), t.what + ": settled, and the fit changed the chunks");
                check(settled || have < need || n != n0, t.what + ": not settled, and the fit changed nothing");
                check(n == t.t.attached_chunks() && uint64_t(n) * chunk == taken, t.what + ": attached chunks are the memory taken");
                check(n == 0 || available() >= need, t.what + ": the RAM a prompt needs is not left available");
                check(n == 9 || n == most || available() < need + chunk || t.t.missing_bytes() < chunk, t.what + ": a chunk that fits was not used");
                const int l = int(rng() % 40);
                check(t.layer_call(l, int(rng() % uint64_t(s.experts))), t.what + ": a layer finds its blocks with chunks coming and going");
            }
            t.run();
        }
    }
    {   // Measured, RTX 5060 Ti, Qwen4-35B TQX_M, first prompt of 15,546 tokens with the default 32,768-token reply: MB available
        // before the elastic chunks, the chunks the old amount attached, and the least MB seen afterwards. Every row of the
        // sequence takes K/V (2,048 bytes) and index keys (512) on the host in 11 attention layers, layer by layer, and each
        // layer's index asks for 2 GiB left over. At 131,072 all three failed: "out of memory: QSA host_raw_ needs 41 MB".
        struct Run { size_t context, before, chunks, least; bool answered; };
        const uint64_t M = uint64_t(1) << 20, G = uint64_t(1) << 30, chunk = tqllm::flashnext::kHostTierChunk, ring = 650 * M;
        const uint64_t kv_row = 11 * 2048, index_row = 11 * 512;
        Shape s; s.experts = 256; s.name = "Qwen4-35B TQX_M, first prompt";
        s.layer_bytes.assign(40, 1454080);
        for (const Run & r : {Run{131072, 7615, 7, 1874, false}, Run{131072, 7245, 6, 1923, false}, Run{131072, 7511, 7, 1971, false},
                              Run{65536, 5728, 3, 2574, true}, Run{65536, 5649, 3, 2291, true}, Run{65536, 5629, 3, 2403, true}}) {
            const std::string what = "context " + std::to_string(r.context) + ", " + std::to_string(r.before) + " MB: ";
            const size_t rows = tqllm::flashnext::cached_sequence_rows(15546, 32768, r.context);
            const uint64_t takes = rows * (kv_row + index_row), mirror = rows * index_row / 11;
            const auto left_after = [&](uint64_t need, int & n) {
                Tier t(s, HostExpertTier::least_bytes(s.layer_bytes, s.experts), chunk, 9);
                uint64_t taken = 0;
                n = tqllm::fit_tier_chunks(t.t, need, [&] { return r.before * M - taken; },
                                           [&](size_t b) { taken += b; return fake_memory(kChunks + taken - b); },
                                           [&](char *) { taken -= chunk; });
                return r.before * M - taken - takes;
            };
            const uint64_t before = tqllm::flashnext::host_tier_keep(false, 0) + ring;
            int n = 0;
            const uint64_t old_left = left_after(before, n);
            check(size_t(n) == r.chunks, what + "the old amount attaches the chunks of the run");
            check(tqllm::host_ram_fits(mirror, old_left + mirror) == r.answered, what + "the old amount fails where the run failed");
            check(!r.answered || (old_left < (r.least + 150) * M && old_left + 150 * M > r.least * M), what + "the count is the measured memory");
            const uint64_t left = left_after(before + tqllm::flashnext::sequence_host_bytes(rows, kv_row, index_row, 0), n);
            check(tqllm::host_ram_fits(mirror, left + mirror) && left >= 3 * G, what + "the last layer's index has 2 GiB left over and 1 GiB to spare");
            std::printf("%s%zu rows, %d chunks (%zu before), %llu MB left (%llu before)\n", what.c_str(), rows, n, r.chunks,
                        static_cast<unsigned long long>(left / M), static_cast<unsigned long long>(old_left / M));
        }
    }
    {   // Measured, RTX 5060 Ti, 32 GB RAM, --np 2: a 91,374-token prompt beside a running reply, five starts in which it was
        // refused. MB available before it, the chunks in RAM, and the attention layers (of 11) whose keys fitted. The count
        // here lets up to 4 more in: other buffers take RAM too. No chunk was given back, because another request ran:
        // "out of memory: QSA host_raw_ needs 47 MB" with 8 GB free on the card.
        using namespace tqllm::flashnext;
        struct Run { size_t before; int chunks, layers; };
        const uint64_t M = uint64_t(1) << 20, chunk = kHostTierChunk, G = uint64_t(1) << 30;
        const uint64_t kv_row = 11 * 2048, index_row = 11 * 512, rows_per_token = 2048 * 5 * 4;
        const size_t prompt = 91374, count = 160, rows = multi_sequence_rows(true, prompt, count, 131072);
        Shape s; s.experts = 256; s.name = "Qwen4-35B, long prompt beside a reply";
        s.layer_bytes.assign(40, 1702912);
        const size_t least = HostExpertTier::least_bytes(s.layer_bytes, s.experts);
        for (const Run & r : {Run{4119, 16, 9}, Run{4218, 16, 7}, Run{3971, 14, 5}, Run{3989, 17, 6}, Run{4056, 13, 8}}) {
            const std::string what = "91K beside a reply, " + std::to_string(r.before) + " MB: ";
            const uint64_t layer = rows * (kv_row + index_row) / 11, mirror = rows * index_row / 11;
            // the attention layers that fit: each asks for 2 GiB left over after its keys
            const auto fitting = [&](uint64_t available) {
                int n = 0;
                while (n < 11 && tqllm::host_ram_fits(mirror, available)) { available -= std::min(available, layer); ++n; }
                return n;
            };
            check(fitting(r.before * M) >= r.layers && fitting(r.before * M) < 11, what + "the count stops before the last layer, as the run did");
            Tier t(s, least, chunk, 17);
            uint64_t taken = 0; int frees = 0, allocs = 0;
            for (int k = 0; k < r.chunks; ++k) { t.t.attach(k, fake_memory(kChunks + size_t(k) * chunk)); taken += chunk; }
            const uint64_t all = r.before * M + taken;
            const RequestHostRam ram = request_host_ram(prompt, count, rows, true, rows_per_token, kv_row, 32768, kv_row, index_row, 0);
            const auto available = [&] { return all - taken; };
            const auto alloc = [&](size_t b) -> char * { ++allocs; taken += b; return fake_memory(kChunks + 17 * chunk); };
            const auto release = [&](char *) { ++frees; taken -= chunk; };
            check(!ram.fits(available()) && ram.fits(all), what + "refused with the chunks in RAM, admitted without them");
            (void) tqllm::fit_tier_chunks(t.t, ram.keep, available, alloc, release, false);
            check(ram.fits(available()) && fitting(available()) == 11, what + "every layer's keys fit once chunks are given back");
            check(frees > 0 && allocs == 0, what + "chunks are given back, none is added");
            // much RAM free: beside a running reply still nothing is added, so its step waits for no fill
            const int kept = t.t.attached_chunks(); taken = 0;
            check(tqllm::fit_tier_chunks(t.t, G, available, alloc, release, false) == kept && allocs == 0, what + "no chunk is added beside a reply");
        }
        // Which layers count: Qwen4-35B has 10 attention layers in the trunk, and the MTP layer when it drafts. Its rows are
        // BF16 (2,048 bytes) when the trunk's are smaller too. With --split layer each rank counts its own.
        {
            const auto one = request_host_rows(10, 2048, true, 2048, 512), off = request_host_rows(10, 2048, false, 2048, 512);
            const auto q8 = request_host_rows(10, 1088, true, 2048, 512);
            const auto rank0 = request_host_rows(4, 2048, false, 2048, 512), rank1 = request_host_rows(6, 2048, true, 2048, 512);
            check(one.kv == kv_row && one.index == index_row, "the MTP layer's rows count when it drafts");
            check(off.kv == 10 * 2048 && off.index == 10 * 512, "and not when it does not");
            check(q8.kv == 10 * 1088 + 2048 && q8.index == index_row, "the MTP layer keeps BF16 rows beside a smaller trunk format");
            check(rank0.kv == 4 * 2048 && rank0.index == 4 * 512 && rank0.kv + rank1.kv == one.kv && rank0.index + rank1.index == one.index,
                  "each rank counts its own layers");
            // just enough for the ten layers of the trunk: the 11th is refused after ten were read
            const auto ram = request_host_ram(prompt, count, rows, true, rows_per_token, kv_row, 32768, one.kv, one.index, 0);
            check(!ram.fits(uint64_t(rows) * 10 * 2560 + tqllm::kHostRamKeep), "a prompt without room for the MTP layer is not admitted");
        }
        // Buffers of finished requests wait in a pool for reuse and are not "available". They go before a prompt is refused,
        // and only then.
        for (const uint64_t pooled : {uint64_t(0), G / 2, 2 * G}) {
            const RequestHostRam ram = request_host_ram(prompt, count, rows, true, rows_per_token, kv_row, 32768, kv_row, index_row, 0);
            const uint64_t need = ram.start + tqllm::kHostRamKeep, chunks = 2 * chunk;
            for (const uint64_t before : {need - chunks - G, need - chunks}) {
                uint64_t have = before; int reclaims = 0;
                const uint64_t most = most_host_ram(ram, chunks, [&] { return have; }, [&] { ++reclaims; have += pooled; });
                const bool fits = before + chunks >= need;
                check(reclaims == (fits ? 0 : 1), "the pool is asked for its buffers only when the prompt does not fit");
                check(ram.fits(most) == (fits || pooled >= G), "a prompt that fits once the pool is empty is not refused");
            }
        }
        // whatever is available and however long the reply: what fits() admits holds every layer, what it refuses does not
        std::mt19937_64 rng(11);
        for (int i = 0; i < 20000; ++i) {
            const size_t n = 1 + rng() % 130000, out = 1 + rng() % 32768, seq = multi_sequence_rows(true, n, out, 262144);
            const uint64_t have = 1 + rng() % (uint64_t(12) << 30);
            const RequestHostRam q = request_host_ram(n, out, seq, true, rows_per_token, kv_row, 32768, kv_row, index_row, 0);
            uint64_t left = have; bool ok = true;
            for (int l = 0; l < 11; ++l) {
                ok = ok && left > uint64_t(seq) * 2560 && tqllm::host_ram_fits(uint64_t(seq) * 512, left - uint64_t(seq) * 2048);
                left -= std::min(left, uint64_t(seq) * 2560);
            }
            check(q.fits(have) == ok, "admitted means every layer fits: " + std::to_string(seq) + " rows, " + std::to_string(have / M) + " MB");
            check(q.keep >= q.start + tqllm::kHostRamKeep, "what the tier leaves available is enough to be admitted");
        }
        const RequestHostRam kept = request_host_ram(prompt, count, rows, false, rows_per_token, kv_row, 32768, kv_row, index_row, 0);
        check(kept.start == 0 && kept.fits(1), "a request that keeps its state takes no RAM at its start");
    }
    {   // a short chat after another: with a tier too, the memory stays as it is unless its chunks have to change
        using tqllm::flashnext::start_keeps_memory;
        std::vector<char> base(5400), more(1000);
        tqllm::HostExpertTier tier(1, 64, {100}, base.data(), base.size(), [](int, int, char *) {}, 1, 1000, 1);
        const auto keeps = [&](uint64_t need, uint64_t available) {
            return start_keeps_memory(false, false, false, [&] { return tqllm::tier_chunks_settled(tier, need, available); });
        };
        check(!keeps(500, 1500), "default settled: a chunk that fits is not yet attached");
        check(keeps(500, 1400), "no RAM for one more chunk: nothing to do");
        check(start_keeps_memory(false, false, false, [&] { return tqllm::tier_chunks_settled(tier, 500, 1500, 99, false); }),
              "request path (attach=false): keeps memory even when an elastic chunk could attach while idle");
        check(!start_keeps_memory(false, false, false, [&] { return tqllm::tier_chunks_settled(tier, 500, 400, 99, false); }),
              "request path (attach=false): detaches when available < need");
        tier.attach(0, more.data());
        check(keeps(500, 1500), "the chunk is there: nothing to do");
        check(!keeps(500, 400), "a request that needs the chunk's RAM gets it back");
        check(!tqllm::tier_chunks_settled(tier, 500, 1500, 0, false), "request path (attach=false): detaches when attached > most");
        int asked = 0; const auto settled = [&] { ++asked; return true; };
        check(!start_keeps_memory(true, false, false, settled) && !start_keeps_memory(false, true, false, settled) &&
              !start_keeps_memory(false, false, true, settled) && asked == 0, "banks, gathers or copies to change: the long way, the tier not asked");
    }
    {   // Partial tier pre-read (>= 50%), incremental warm_tier after elastic attach, and partial GPU bank preload rule.
        using namespace tqllm::flashnext;
        check(warm_host_tier(7313, 10240) && warm_host_tier(8606, 10240) && warm_host_tier(5120, 10240) &&
              !warm_host_tier(5119, 10240) && !warm_host_tier(8441, 24576) && !warm_host_tier(0, 0),
              "warm_host_tier warms partial tiers >= 50% (WSL 2 tight RAM) and skips 34% SATA tiers");
        check(preload_partial_banks(false, false, 0, false) && preload_partial_banks(false, true, 7313, false) &&
              !preload_partial_banks(false, true, 0, false) && !preload_partial_banks(true, false, 0, false) &&
              !preload_partial_banks(false, true, 10240, true),
              "preload_partial_banks enables partial banks for packed and warmed-tier discrete cards only");
        std::vector<char> base(64 * 100), c0(32 * 100), c1(32 * 100);
        int loads = 0;
        HostExpertTier t(1, 128, {100}, base.data(), base.size(), [&](int, int, char *) { ++loads; }, 1, c0.size(), 2);
        const int r1 = tqllm::warm_tier(t, {1}, 128, 32);
        for (int e = 0; e < 32; ++e) t.release(0, e);  // VRAM duplicates stay resident in tier
        t.attach(0, c0.data());
        const int r2 = tqllm::warm_tier(t, {1}, 128, 32);
        t.attach(1, c1.data());
        const int r3 = tqllm::warm_tier(t, {1}, 128, 32);
        check(r1 == 64 && r2 == 32 && r3 == 32 && t.resident() == 128 && loads == 128,
              "incremental warm_tier skips already-resident and released experts, filling only new free blocks");
    }
    {   // Qwen4-35B TQX_M 2-class shape: base floor lift + 25 x 512 MiB chunks wastes 0 blocks and reaches 100% with full_base_bytes.
        std::vector<size_t> lb(40, 1454080);
        for (int l : {0, 1, 2, 3, 4, 5, 6, 36, 37, 38, 39}) lb[size_t(l)] = 1323008;
        const size_t chunk = size_t(512) << 20;
        const size_t exact = 11ull * 256 * 1323008 + 29ull * 256 * 1454080;
        const size_t base_exact = exact - 25 * chunk;
        std::vector<char> owned(40, 1);
        {
            HostExpertTier t(40, 256, lb, fake_memory(kBase), base_exact, [](int, int, char *) {}, 1, chunk, 25, 0, {}, 1.0, 25);
            for (int k = 0; k < 25; ++k) t.attach(k, fake_memory(kChunks + size_t(k) * chunk));
            const int warmed = tqllm::warm_tier(t, owned, 256);
            check(warmed == t.blocks() && warmed == 10228, "Qwen4 2-class remaining-need chunk packing wastes 0 blocks");
        }
        {
            const size_t full_base = HostExpertTier::full_base_bytes(lb, base_exact, base_exact + chunk, chunk, 25, 256);
            check(full_base > base_exact && full_base <= base_exact + (size_t(64) << 20),
                  "full_base_bytes absorbs 2-class chunk slack with < 64 MiB extra base");
            HostExpertTier t(40, 256, lb, fake_memory(kBase), full_base, [](int, int, char *) {}, 1, chunk, 25, 0, {}, 1.0, 25);
            for (int k = 0; k < 25; ++k) t.attach(k, fake_memory(kChunks + size_t(k) * chunk));
            const int warmed = tqllm::warm_tier(t, owned, 256);
            check(warmed == 10240 && t.missing_bytes() == 0, "Qwen4 2-class holds all 10,240 experts with 0 missing_bytes");
        }
        {   // Single-layer minority class already 100% covered in base: per_chunk == 0 must never divide by zero.
            std::vector<size_t> one_small(40, 1454080);
            one_small[0] = 1323008;
            const size_t base_b = HostExpertTier::least_bytes(one_small, 256);
            HostExpertTier t(40, 256, one_small, fake_memory(kBase), base_b, [](int, int, char *) {}, 1, chunk, 4, 0, {}, 1.0, 4);
            check(t.layer_per_chunk(0) == 0 && t.layer_per_chunk(1) > 0, "fully-covered minority class gets 0 chunk blocks");
            t.attach(0, fake_memory(kChunks));
            std::vector<int> all_e(256);
            for (int e = 0; e < 256; ++e) all_e[size_t(e)] = e;
            t.ensure(0, all_e, [] {});
            check(t.held_run(0, all_e, 0, 256) == 256, "per_chunk == 0 class serves held_run cleanly from base");
            t.unpin_all(); t.mark();
            check(t.detach(0) == fake_memory(kChunks), "per_chunk == 0 class detaches cleanly");
        }
    }
    {   // Idle attachment: 1 chunk per slice, hysteresis margin prevents attach/detach ping-pong, and overflow-safe bounds.
        const size_t chunk = size_t(512) << 20;
        const size_t exp_b = size_t(1) << 20;
        HostExpertTier t(8, 256, std::vector<size_t>(8, exp_b), fake_memory(kBase), 256 * exp_b,
                         [](int, int, char *) {}, 1, chunk, 3);
        const uint64_t need = uint64_t(3) << 30;
        uint64_t avail = need + chunk + chunk / 2;  // below need + 2 * chunk hysteresis
        check(!tqllm::tier_can_attach_chunk(t, need, avail, 3, chunk), "hysteresis blocks idle attach without margin");
        avail = need + 2 * chunk;
        check(tqllm::tier_can_attach_chunk(t, need, avail, 3, chunk), "idle attach allowed once need + 2 * chunk is available");
        check(!tqllm::tier_can_attach_chunk(t, std::numeric_limits<uint64_t>::max() - chunk / 2,
                                            std::numeric_limits<uint64_t>::max(), 3, chunk),
              "tier_can_attach_chunk handles uint64_t overflow safely");
        int allocs = 0, frees = 0;
        const auto get_avail = [&] { return avail; };
        const auto alloc = [&](size_t b) -> char * { avail -= b; ++allocs; return fake_memory(kChunks + size_t(allocs) * chunk); };
        const auto rel = [&](char *) { avail += chunk; ++frees; };
        // One idle slice attaches at most 1 chunk even when RAM allows more.
        avail = need + 4 * chunk;
        check(tqllm::fit_tier_chunks(t, need, get_avail, alloc, rel, true, 3, 0, 1, chunk) == 1 && allocs == 1,
              "idle slice attaches at most 1 chunk");
        // Small RAM dip (< margin) on the next request does NOT detach the chunk (no ping-pong).
        avail = need + chunk / 2;
        check(tqllm::tier_chunks_settled(t, need, avail, 3, false), "request settled after small RAM dip");
        check(tqllm::fit_tier_chunks(t, need, get_avail, alloc, rel, false, 3, 0) == 1 && frees == 0,
              "request path does not detach after small dip");
        // Real RAM drop below need detaches cleanly.
        avail = need - chunk / 4;
        check(!tqllm::tier_chunks_settled(t, need, avail, 3, false), "request not settled when available < need");
        check(tqllm::fit_tier_chunks(t, need, get_avail, alloc, rel, false, 3, 0) == 0 && frees == 1,
              "request path detaches when available < need");
    }
    {   // host_tier_full_base_bytes: clamp add > cap without unsigned underflow, and return base_bytes on size_t overflow.
        const size_t max_sz = std::numeric_limits<size_t>::max();
        const size_t b_clamped = tqllm::host_tier_full_base_bytes(1000, 1100, 500, 2, {400, 600}, {1, 1}, 4);
        check(b_clamped >= 1000 && b_clamped <= 1100,
              "host_tier_full_base_bytes clamps add > cap to max_base_bytes without underflow");
        check(tqllm::host_tier_full_base_bytes(100, 200, 100, 2, {1, 2}, {max_sz / 2, 1}, 4) == 100,
              "host_tier_full_base_bytes returns base_bytes on counts[k] * experts overflow");
        check(tqllm::host_tier_full_base_bytes(100, 200, 100, 2, {1, max_sz / 2}, {1, 2}, 2) == 100,
              "host_tier_full_base_bytes returns base_bytes on (total - have) * sizes[k] overflow");
        check(tqllm::host_tier_full_base_bytes(100, 200, 100, 2, {max_sz / 3, max_sz / 3 + 100}, {1, 1}, 2) == 100,
              "host_tier_full_base_bytes returns base_bytes on miss addition overflow");
    }
    {   // Qwen4-35B exact chunk pack: 369 * 1454080 = 536555520 < 512 MiB still fills one chunk; 368 leaves a sub-chunk gap.
        const size_t chunk = size_t(512) << 20;
        const size_t slot = 1454080;
        const int total = 512;
        const int held_fill = total - 369;
        HostExpertTier t_fill(2, 256, {slot, slot}, fake_memory(kBase), size_t(held_fill) * slot,
                              [](int, int, char *) {}, 1, chunk, 1);
        check(t_fill.missing_bytes() < chunk && tqllm::tier_can_attach_chunk(t_fill, 0, uint64_t(4) << 30),
              "tier_can_attach_chunk allows attaching when 369 * 1454080 fills a 512 MiB chunk");
        size_t allocs = 0;
        const int n_fill = tqllm::fit_tier_chunks(
            t_fill, 0, [] { return uint64_t(4) << 30; },
            [&](size_t) { ++allocs; return fake_memory(kChunks); }, [](char *) {});
        check(n_fill == 1 && allocs == 1, "fit_tier_chunks attaches when 369 * 1454080 fills a 512 MiB chunk");
        HostExpertTier t_short(2, 256, {slot, slot}, fake_memory(kBase), size_t(held_fill + 1) * slot,
                               [](int, int, char *) {}, 1, chunk, 1);
        check(!tqllm::tier_can_attach_chunk(t_short, 0, uint64_t(4) << 30),
              "tier_can_attach_chunk skips sub-chunk remainder (368 * 1454080)");
    }
    {   // warm_tier() RAII unpin on throw (no leaked pins blocking detach) and bounded max_reads per idle slice.
        const std::vector<size_t> s1{100};
        std::vector<char> b(1600), c0(1600);
        HostExpertTier tf(1, 64, s1, b.data(), b.size(),
                          [](int, int e, char * d) {
                              if (e == 5) throw std::runtime_error("simulated disk read error");
                              std::memset(d, 1 + e, 100);
                          }, 1, 1600, 1);
        tf.attach(0, c0.data());
        bool threw = false;
        try { (void) tqllm::warm_tier(tf, {1}, 64, 16); } catch (const std::runtime_error &) { threw = true; }
        check(threw, "warm_tier propagates read error");
        check(tf.detach(0) == c0.data(), "detach succeeds after warm_tier throw (no leaked pins)");
        int reads = 0;
        HostExpertTier tb(1, 64, s1, b.data(), b.size(),
                          [&](int, int e, char * d) { ++reads; std::memset(d, 1 + e, 100); }, 1, 1600, 1);
        tb.attach(0, c0.data());
        check(tqllm::warm_tier(tb, {1}, 64, 16, 10) == 10 && reads == 10 && tb.resident() == 10,
              "warm_tier max_reads=10 warms exactly 10 experts");
        check(tqllm::warm_tier(tb, {1}, 64, 16, 10) == 10 && reads == 20 && tb.resident() == 20,
              "warm_tier follow-up bounded call warms next 10 distinct experts");
        check(tqllm::warm_tier(tb, {1}, 64, 16, 0) == 12 && reads == 32 && tb.resident() == 32,
              "warm_tier max_reads=0 finishes remaining free blocks");
        check(tb.chunk_block_count() == 16, "chunk_block_count reports per-chunk block capacity");
    }
    {   // contiguous_ptr_run coalesces adjacent cold ring blocks and stops at gaps or nulls.
        char buf[6 * 64];
        const char * ptrs[6] = {buf, buf + 64, buf + 128, buf + 256, buf + 320, nullptr};
        check(tqllm::contiguous_ptr_run(ptrs, 6, 64) == 3, "contiguous_ptr_run coalesces 3 adjacent blocks");
        check(tqllm::contiguous_ptr_run(ptrs + 3, 3, 64) == 2, "contiguous_ptr_run coalesces second run of 2");
        check(tqllm::contiguous_ptr_run(ptrs + 5, 1, 64) == 0, "contiguous_ptr_run returns 0 on null");
        check(tqllm::contiguous_ptr_run(ptrs, 0, 64) == 0, "contiguous_ptr_run returns 0 on empty");
    }
    {   // PR #665 review invariants: TQFN_PACK_PIN / TQFN_HOST_TIER_MB coupling, budget_bytes cap on full_base_bytes,
        // elastic chunks disabled under explicit or implied cap, and auto long-context KV without f.packed.layers.
        using namespace tqllm::flashnext;
        const uint64_t GiB = uint64_t(1) << 30;
        const size_t chunk = size_t(kHostTierChunk);
        // 14 layers (2 per size class, ~4.85 GiB > 4 GiB) so base + fixed chunks leave multi-class packing slack;
        // without capping budget_bytes, full_base_bytes() grows past 4 GiB.
        const std::vector<size_t> layer_bytes{
            1323008, 1454080, 1100000, 1228000, 1356000, 1700000, 2000000,
            1323008, 1454080, 1100000, 1228000, 1356000, 1700000, 2000000};
        const int experts = 256;
        uint64_t total_expert_bytes = 0;
        for (size_t b : layer_bytes) total_expert_bytes += uint64_t(b) * uint64_t(experts);
        const size_t min_tier = HostExpertTier::least_bytes(layer_bytes, experts);
        const size_t max_blk = *std::max_element(layer_bytes.begin(), layer_bytes.end());
        const size_t least = std::max(size_t(2 * experts) * max_blk, min_tier);
        const uint64_t owned = uint64_t(layer_bytes.size()) * uint64_t(experts);
        const uint64_t mean = total_expert_bytes / owned;
        const uint64_t raw_budget = 40 * GiB;
        const int default_elastic = 12;

        // (a) TQFN_HOST_TIER_MB=4096 caps budget_bytes so full_base_bytes() with want == owned_experts never exceeds 4 GiB.
        const HostTierCap cap4g = resolve_host_tier_cap(true, 4096);
        const HostTierSizing sz4g = plan_host_tier_sizing(
            cap4g, raw_budget, total_expert_bytes, owned, mean, int(owned), min_tier, least, chunk, default_elastic);
        const size_t fixed4g = size_t(sz4g.fixed_chunks) * chunk;
        const size_t max_base4g = sz4g.budget_bytes > fixed4g ? size_t(sz4g.budget_bytes - fixed4g) : sz4g.base_bytes;
        const size_t grown4g = (sz4g.base_bytes && sz4g.fixed_chunks > 0)
            ? HostExpertTier::full_base_bytes(layer_bytes, sz4g.base_bytes, max_base4g, chunk, sz4g.fixed_chunks, experts)
            : sz4g.base_bytes;
        const size_t uncapped4g = (sz4g.base_bytes && sz4g.fixed_chunks > 0)
            ? HostExpertTier::full_base_bytes(layer_bytes, sz4g.base_bytes, size_t(raw_budget - fixed4g), chunk, sz4g.fixed_chunks, experts)
            : sz4g.base_bytes;
        check(cap4g.capped && cap4g.cap_mb == 4096 && cap4g.cap_bytes == 4 * GiB,
              "TQFN_HOST_TIER_MB=4096 sets 4 GiB cap");
        check(sz4g.budget_bytes <= 4 * GiB,
              "TQFN_HOST_TIER_MB=4096 caps budget_bytes at 4 GiB");
        check(sz4g.elastic_chunks == 0,
              "TQFN_HOST_TIER_MB=4096 disables elastic chunks");
        check(uint64_t(fixed4g) + uint64_t(grown4g) <= 4 * GiB,
              "TQFN_HOST_TIER_MB=4096 keeps fixed_chunks + full_base_bytes <= 4 GiB");
        check(uint64_t(fixed4g) + uint64_t(uncapped4g) > 4 * GiB,
              "test fixture confirms uncapped budget_bytes lets full_base_bytes exceed 4 GiB");

        // (a2) Tighter cap (3 GiB) also stays within cap and disables elastic chunks.
        const HostTierCap cap3g = resolve_host_tier_cap(true, 3072);
        const HostTierSizing sz3g = plan_host_tier_sizing(
            cap3g, raw_budget, total_expert_bytes, owned, mean, int(owned), min_tier, least, chunk, default_elastic);
        const size_t fixed3g = size_t(sz3g.fixed_chunks) * chunk;
        const size_t max_base3g = sz3g.budget_bytes > fixed3g ? size_t(sz3g.budget_bytes - fixed3g) : sz3g.base_bytes;
        const size_t grown3g = (sz3g.base_bytes && sz3g.fixed_chunks > 0)
            ? HostExpertTier::full_base_bytes(layer_bytes, sz3g.base_bytes, max_base3g, chunk, sz3g.fixed_chunks, experts)
            : sz3g.base_bytes;
        check(sz3g.budget_bytes == 3 * GiB && sz3g.elastic_chunks == 0 &&
              uint64_t(fixed3g) + uint64_t(grown3g) <= 3 * GiB,
              "TQFN_HOST_TIER_MB=3072 caps budget_bytes, full_base_bytes, and elastic chunks");

        // (b) TQFN_PACK_PIN=0 with TQFN_HOST_TIER_MB unset (-1) -> effective tier cap 0 and chunks == 0.
        const HostTierCap cap_unpinned = resolve_host_tier_cap(false, -1);
        const HostTierSizing sz_unpinned = plan_host_tier_sizing(
            cap_unpinned, raw_budget, total_expert_bytes, owned, mean, int(owned), min_tier, least, chunk, default_elastic);
        check(cap_unpinned.capped && cap_unpinned.cap_mb == 0 && cap_unpinned.cap_bytes == 0,
              "TQFN_PACK_PIN=0 with TQFN_HOST_TIER_MB unset implies cap 0");
        check(sz_unpinned.budget_bytes == 0 && sz_unpinned.base_bytes == 0 &&
              sz_unpinned.fixed_chunks == 0 && sz_unpinned.elastic_chunks == 0,
              "TQFN_PACK_PIN=0 with TQFN_HOST_TIER_MB unset allocates no tier and 0 elastic chunks");

        // (c) TQFN_PACK_PIN=0 + TQFN_HOST_TIER_MB=4096 -> 4 GiB cap and chunks == 0.
        const HostTierCap cap_both = resolve_host_tier_cap(false, 4096);
        const HostTierSizing sz_both = plan_host_tier_sizing(
            cap_both, raw_budget, total_expert_bytes, owned, mean, int(owned), min_tier, least, chunk, default_elastic);
        check(cap_both.capped && cap_both.cap_mb == 4096 && cap_both.cap_bytes == 4 * GiB &&
              sz_both.budget_bytes <= 4 * GiB && sz_both.elastic_chunks == 0,
              "TQFN_PACK_PIN=0 + TQFN_HOST_TIER_MB=4096 uses 4 GiB cap and 0 elastic chunks");

        // (d) Defaults unchanged when TQFN_PACK_PIN=1 and TQFN_HOST_TIER_MB=-1.
        const HostTierCap cap_def = resolve_host_tier_cap(true, -1);
        const HostTierSizing sz_def = plan_host_tier_sizing(
            cap_def, raw_budget, total_expert_bytes, owned, mean, int(owned), min_tier, least, chunk, default_elastic);
        check(!cap_def.capped && cap_def.cap_mb == -1 && sz_def.budget_bytes == raw_budget &&
              sz_def.elastic_chunks == default_elastic && sz_def.base_bytes > 0,
              "TQFN_PACK_PIN=1 and TQFN_HOST_TIER_MB=-1 preserve uncapped budget and elastic chunks");

        // (e) Auto long-context KV rule (> 48K): keep main behavior when no switches and no pack (pack_pin=true, packed=0);
        // only allow the bank-size estimate without packed layers when the user explicitly set TQFN_PACK_PIN=0.
        check(auto_kv_long_eligible(false, false, 1, 65536, true, true, true, true),
              "auto_kv_long_eligible allows > 48K context when packed layers are present");
        check(auto_kv_long_eligible(false, false, 1, 65536, true, false, false, true),
              "auto_kv_long_eligible allows > 48K context with TQFN_PACK_PIN=0 and bank-size estimate");
        check(!auto_kv_long_eligible(false, false, 1, 65536, true, false, true, true),
              "auto_kv_long_eligible stays off with no switches and no pack (matches main)");
        check(!auto_kv_long_eligible(false, false, 1, 65536, true, false, false, false),
              "auto_kv_long_eligible refuses when no bank-size estimate exists");
        check(!auto_kv_long_eligible(false, false, 1, 49152, true, false, false, true),
              "auto_kv_long_eligible refuses at <= 48K context");
        check(!auto_kv_long_eligible(true, false, 1, 65536, true, false, false, true) &&
              !auto_kv_long_eligible(false, true, 1, 65536, true, false, false, true) &&
              !auto_kv_long_eligible(false, false, 2, 65536, true, false, false, true) &&
              !auto_kv_long_eligible(false, false, 1, 65536, false, false, false, true),
              "auto_kv_long_eligible preserves unified, exact_strict, multi-slot, and slots_auto guards");
    }
    std::printf("host tier: %d tiers of %zu file shapes checked, %d failures\n", tiers, all.size(), fails);
    return fails ? 1 : 0;
}
