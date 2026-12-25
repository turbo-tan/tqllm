// Slots of their own size for experts stored at several rates (packed_experts.hpp size_rate_group_slots), planned through
// MixedExpertCache before any bank exists: layer_bank_bytes, auto_expert_slots, expert_layer_slots, fit_prefix. The rates
// are generated. No GPU allocation.
#include "expert_bank_plan.hpp"
#include "gguf.hpp"
#include "packed_experts.hpp"
#include "tq3_expert_cache.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace tqllm;
namespace {

constexpr int kLayers = 6, kExperts = 64, kHidden = 2048, kFf = 512, kTopk = 4, kBlock = 24;
constexpr uint32_t kType[4] = {GGML_FNT2G512, GGML_FNT3G512, GGML_FNT4G512, GGML_FNT5G512};
int fails = 0;
void ok(bool good, const char * what) { std::printf("%s %s\n", good ? "PASS" : "FAIL", what); fails += !good; }

// a stack whose expert e is stored at kType[rate[e]]
GgufTensor stack(int rows, int cols, const std::vector<int> & rate) {
    auto g = std::make_shared<GgufRateGroups>();
    std::array<int, 4> part{}; part.fill(-1);
    for (int k = 3; k >= 0; --k) {
        if (std::find(rate.begin(), rate.end(), k) == rate.end()) continue;
        part[size_t(k)] = int(g->parts.size());
        GgufTensor t; t.type = kType[k]; t.ne = {uint64_t(cols), uint64_t(rows), 0};
        g->parts.push_back(t);
    }
    for (int k : rate) {
        g->group.push_back(uint8_t(part[size_t(k)]));
        g->index.push_back(uint32_t(g->parts[size_t(part[size_t(k)])].ne[2]++));
    }
    GgufTensor t; t.type = g->parts[0].type; t.ne = {uint64_t(cols), uint64_t(rows), uint64_t(kExperts)}; t.rate_groups = g;
    return t;
}

std::vector<LayerBankBytes> plan(MixedExpertCache & cache, int block) {
    std::mt19937 rng(11);
    std::vector<LayerBankBytes> banks;
    for (int l = 0; l < kLayers; ++l) {
        const auto rates = [&] {  // most experts at one rate, some one up, few two up
            std::vector<int> r;
            for (int e = 0; e < kExperts; ++e) { const auto x = rng() % 16; r.push_back(l % 2 + (x == 0 ? 2 : x < 5 ? 1 : 0)); }
            return r;
        };
        const auto gu = rates();
        const GgufTensor g = stack(kFf, kHidden, gu), u = stack(kFf, kHidden, gu), d = stack(kHidden, kFf, rates());
        size_rate_group_slots(cache, l, {&g, &u, &d}, kTopk, block);
        banks.push_back(cache.layer_bank_bytes(l));
    }
    return banks;
}

}  // namespace

int main() {
    const auto source = [](int, int) -> std::array<ExpertPayload, 3> { return {}; };
    MixedExpertCache one(kLayers, kExperts, kHidden, kFf, kTopk, size_t(4) << 30, source, nullptr);
    MixedExpertCache many(kLayers, kExperts, kHidden, kFf, kTopk, size_t(4) << 30, source, nullptr);
    const auto least = plan(one, 0), blocks = plan(many, kBlock);

    bool sized = true; size_t own = 0, widest = 0;
    for (const auto & b : blocks) {
        sized = sized && b.sized && b.slot == SizedSlots::total(b.sized->widest());
        own += b.at(kExperts); widest += b.slot * size_t(kExperts);
    }
    ok(sized, "a layer reports its widest slot before it has a bank");
    ok(own < widest, "every expert at its own size takes fewer bytes than widest slots");

    bool order = true, more = false, fits = true, whole = true;
    for (int sixteenth = 7; sixteenth <= 15; ++sixteenth) {
        const size_t room = widest / 16 * size_t(sixteenth);
        const int even = auto_expert_slots(room, 0, widest / size_t(kExperts), kExperts), low = auto_expert_slots(room, 0, least, kExperts),
                  n = auto_expert_slots(room, 0, blocks, kExperts);
        order = order && even <= n && n <= low; more = more || n > even;
        size_t bytes = 0; for (const auto & b : blocks) bytes += b.at(n);
        fits = fits && bytes <= room && expert_layer_slots(room, blocks, std::vector<double>(kLayers, 1.), kBlock, kExperts).bytes <= room;
        for (int l = 0; l < kLayers; ++l) {
            const auto & s = *blocks[size_t(l)].sized;
            std::vector<int> ids(kExperts); std::iota(ids.begin(), ids.end(), 0);
            std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return SizedSlots::total(s.of(a)) > SizedSlots::total(s.of(b)); });
            const size_t want = size_t(std::min(kBlock, n));
            whole = whole && many.fit_prefix(l, ids, 0, want, n) == want && many.fit_prefix(l, ids, 0, size_t(kExperts), kExperts) == size_t(kExperts);
        }
    }
    ok(order && more, "own sizes never give fewer slots than widest ones, and give more");
    ok(fits, "the planned banks stay inside the room");
    ok(whole, "the widest experts of a verify block fit together, and all experts in a full bank");
    // A wide verify block (copy drafts: 16 rows of top-k) in a partial bank: fits_together says what the arrangement says, any
    // sure_slots() experts always fit, and some block fits by number and not by size, which the decoder then runs in waves.
    bool same = true, sure = true; int by_number_only = 0;
    std::mt19937 rng(7);
    for (int l = 0; l < kLayers; ++l) {
        const auto & s = *blocks[size_t(l)].sized;
        sure = sure && s.sure() == kBlock && one.layer_bank_bytes(l).sized->sure() == kTopk;
        std::vector<int> ids(kExperts); std::iota(ids.begin(), ids.end(), 0);
        for (int i = 0; i < 400; ++i) {
            const int n = kBlock + int(rng() % unsigned(kExperts - kBlock)), take = 1 + int(rng() % unsigned(n));
            std::shuffle(ids.begin(), ids.end(), rng);
            if (i % 2) std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return SizedSlots::total(s.of(a)) > SizedSlots::total(s.of(b)); });
            std::vector<int> set(ids.begin(), ids.begin() + take);
            const auto at = s.place(s.table(n), set);
            const bool fit = std::all_of(at.begin(), at.end(), [](int j) { return j >= 0; });
            set.push_back(set.front());  // routed lists repeat experts
            same = same && many.fits_together(l, set, n) == fit;
            sure = sure && (fit || take > s.sure());
            by_number_only += !fit;
        }
    }
    ok(same, "fits_together agrees with the arrangement");
    ok(sure, "any sure() experts fit together");
    ok(by_number_only > 0, "a wide block can fit by number and not by size");
    std::printf("%s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
