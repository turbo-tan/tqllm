// Host RAM expert tier: whatever memory it is made with, one layer call can miss every expert of its layer and still find a
// block for each (no GPU, no model file, no expert memory: the loader only notes where it would write).
// The truth here is the tier itself: it is asked for a whole layer, and the addresses it hands out are checked against the
// memory it was given. No expected number comes from the split's own rules. Qwen4-35B TQX_M stopped at its start because a
// tier of 600 blocks held 165 for its 11 smaller layers ("no host tier block for a miss").
#include "host_expert_tier.hpp"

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
                const int n = tqllm::fit_tier_chunks(t.t, need, available, alloc, release);
                check(n == t.t.attached_chunks() && uint64_t(n) * chunk == taken, t.what + ": attached chunks are the memory taken");
                check(n == 0 || available() >= need, t.what + ": the RAM a prompt needs is not left available");
                check(n == 9 || available() < need + chunk, t.what + ": a chunk that fits was not used");
                const int l = int(rng() % 40);
                check(t.layer_call(l, int(rng() % uint64_t(s.experts))), t.what + ": a layer finds its blocks with chunks coming and going");
            }
            t.run();
        }
    }
    std::printf("host tier: %d tiers of %zu file shapes checked, %d failures\n", tiers, all.size(), fails);
    return fails ? 1 : 0;
}
