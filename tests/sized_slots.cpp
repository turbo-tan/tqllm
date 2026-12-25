// Expert bank slots of their own size (src/experts/sized_slots.hpp) and the bank plan over them (expert_bank_plan.hpp):
// the size table, which experts fit together, and that the plan counts the bytes the table has. No CUDA.
#include "expert_bank_plan.hpp"
#include "expert_heat_policy.hpp"
#include "sized_slots.hpp"
#include "x3_record.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

namespace {
using namespace tqllm;
using Size = SizedSlots::Size;
int fails = 0;
void ok(bool pass, const char * what) {
    std::printf("%s %s\n", pass ? "PASS" : "FAIL", what);
    if (!pass) ++fails;
}
size_t sum(const std::vector<Size> & t) { size_t b = 0; for (const auto & s : t) b += SizedSlots::total(s); return b; }

constexpr int kE = 64, kK = 5, kF = 1024, kH = 512;
Size x3_size(uint32_t up_words, uint32_t down_words) {
    return {0, uint32_t(x3_padded_slot_bytes(kF, kH, up_words)), uint32_t(x3_padded_slot_bytes(kH, kF, down_words))};
}
// up and down widths drawn independently, so sizes are not one order: (40, 16) and (16, 40) do not hold each other
std::vector<Size> mixed(std::mt19937 & rng, int experts) {
    std::vector<Size> v;
    for (int e = 0; e < experts; ++e) v.push_back(x3_size(16 + 8 * (rng() % 4), 16 + 8 * (rng() % 4)));
    return v;
}
// true when every id has a slot of its own that fits it
bool valid(const SizedSlots & s, const std::vector<Size> & t, const std::vector<int> & ids, const std::vector<int> & at) {
    std::set<int> used;
    for (size_t i = 0; i < ids.size(); ++i)
        if (at[i] < 0 || at[i] >= int(t.size()) || !used.insert(at[i]).second || !SizedSlots::fits(t[size_t(at[i])], s.of(ids[i]))) return false;
    return true;
}
std::vector<int> draw(std::mt19937 & rng, int experts, int n) {
    std::vector<int> v(static_cast<size_t>(experts));
    for (int e = 0; e < experts; ++e) v[size_t(e)] = e;
    std::shuffle(v.begin(), v.end(), rng);
    v.resize(size_t(n));
    return v;
}
}  // namespace

int main() {
    std::mt19937 rng(381);
    const SizedSlots s(mixed(rng, kE), kK);
    size_t exact = 0;
    std::vector<int> all;
    for (int e = 0; e < kE; ++e) { exact += SizedSlots::total(s.of(e)); all.push_back(e); }
    const size_t widest = SizedSlots::total(s.widest());

    {  // the table
        bool same = true, order = true, raised = true, aligned = true, cheaper = true;
        for (int n = 0; n <= kE; ++n) {
            const auto t = s.table(n);
            same = same && int(t.size()) == n && sum(t) == s.bytes(n);
            cheaper = cheaper && s.bytes(n) <= size_t(n) * widest;
            for (size_t j = 0; j < t.size(); ++j) {
                if (j) order = order && SizedSlots::total(t[j - 1]) >= SizedSlots::total(t[j]);
                if (n < kE && j < size_t(kK)) raised = raised && t[j] == s.widest();
                aligned = aligned && t[j][1] % 128 == 0 && t[j][2] % 128 == 0;
            }
        }
        ok(same, "bytes(n) is the sum of table(n) for every n");
        ok(order, "the table runs from the largest slot to the smallest");
        ok(raised, "a partial bank has top-k slots of the widest size of both projections");
        ok(aligned, "sizes keep the 128-byte step of a padded slot");
        ok(cheaper, "never more bytes than slots of the widest size");
        ok(s.bytes(kE) == exact, "a full bank takes exactly what the experts take");
    }
    {  // a partial bank follows the layer's mix: half the slots of a layer that is 3/4 narrow are mostly narrow
        std::vector<Size> v;
        for (int e = 0; e < kE; ++e) v.push_back(e % 4 ? x3_size(16, 16) : x3_size(40, 40));
        const SizedSlots m(v, kK);
        const auto t = m.table(kE / 2);
        ok(std::count(t.begin(), t.end(), x3_size(40, 40)) == kE / 8 && std::count(t.begin(), t.end(), x3_size(16, 16)) == 3 * kE / 8,
           "a partial bank keeps the layer's mix of sizes");
    }
    {  // any top-k experts fit, whatever the bank already holds of them
        bool fit = true;
        for (int round = 0; round < 2000; ++round) {
            const int n = kK + int(rng() % unsigned(kE - kK + 1));
            const auto t = s.table(n);
            const auto ids = draw(rng, kE, kK);
            std::vector<int> at(ids.size(), SizedSlots::kFree);
            // some already sit, in any slot that holds them; they are closed for the rest: nothing may move
            std::vector<uint8_t> closed(size_t(n), 0);
            for (size_t i = 0; i < ids.size(); ++i) {
                const int j = int(rng() % unsigned(n));
                if ((rng() & 1u) && !closed[size_t(j)] && SizedSlots::fits(t[size_t(j)], s.of(ids[i]))) { at[i] = j; closed[size_t(j)] = 1; }
            }
            const auto got = s.place(t, ids, at, closed);
            fit = fit && valid(s, t, ids, got);
            for (size_t i = 0; i < ids.size(); ++i) fit = fit && (at[i] < 0 || got[i] == at[i]);
        }
        ok(fit, "top-k experts always fit beside each other without moving one that is resident");
        const SizedSlots tiny(mixed(rng, 6), 6);
        ok(valid(tiny, tiny.table(6), {5, 4, 3, 2, 1, 0}, tiny.place(tiny.table(6), {5, 4, 3, 2, 1, 0})), "top-k == expert count");
    }
    {  // more than top-k: the full bank holds every set; a partial one says which of them fit
        bool full = true, rank = true, first = true;
        const auto t = s.table(kE);
        for (int round = 0; round < 50; ++round) {
            const auto ids = draw(rng, kE, kE);
            full = full && valid(s, t, ids, s.place(t, ids));
            const int n = kK + int(rng() % unsigned(kE - kK));
            const auto pt = s.table(n);
            const auto at = s.place(pt, ids);
            rank = rank && int(std::count_if(at.begin(), at.end(), [](int j) { return j >= 0; })) == n;
            for (int i = 0; i < kK; ++i) first = first && at[size_t(i)] >= 0;  // the most important ones are never the ones left out
        }
        ok(full, "a full bank holds every expert in any order of arrival");
        ok(rank, "every partial bank can be filled to its last slot");
        ok(first, "the first ids of the list keep their place");
    }
    {  // sizes that do not hold each other
        const std::vector<Size> v{x3_size(40, 16), x3_size(16, 40), x3_size(16, 16), x3_size(16, 16)};
        const SizedSlots m(v, 1);
        const auto t = m.table(3);  // {widest, then two of the mix}
        ok(t[0] == x3_size(40, 40), "the raised slot takes the widest size of each projection, not of one expert");
        ok(valid(m, t, {0}, m.place(t, {0})) && valid(m, t, {1}, m.place(t, {1})), "either wide expert fits alone");
        ok(m.place(t, {2, 0})[1] == 0, "a small expert does not take the slot a wide one needs");
        // 2 sits in the only slot 0 fits: place() moves it when it may, and says so when it may not
        const auto moved = m.place(t, {2, 0}, {0, SizedSlots::kFree});
        ok(moved[1] == 0 && moved[0] > 0, "a resident expert moves out of a slot another one needs");
        ok(m.place(t, {2, 0}, {0, SizedSlots::kFree}, {1, 0, 0})[1] == SizedSlots::kFree, "a closed slot is not taken");
    }
    {  // victims: a slot the expert does not fit is never picked, cold or empty
        ExpertHeatPolicy p;
        p.init(1, 8);
        const std::vector<uint64_t> ages{1, 2, 3, 4};
        const std::vector<uint8_t> none(4, 0), unfit{0, 1, 1, 0};
        const auto needed = [](int) { return false; };
        bool drip = false;
        p.credit_decode(0, {0, 3}, 1.0f);
        p.credit_decode(0, {0}, 1.0f);
        ok(p.pick_victim(0, {0, 1, 2, 3}, ages, none, needed, none, false, drip) == 1, "victim without sizes: the coldest");
        ok(p.pick_victim(0, {0, 1, 2, 3}, ages, none, needed, none, false, drip, nullptr, &unfit) == 3, "victim with sizes: the coldest that fits");
        ok(p.pick_victim(0, {0, 1, -1, 3}, ages, none, needed, none, false, drip, nullptr, &unfit) == 3, "an empty slot that is too small is no victim");
        ok(p.pick_victim(0, {0, 1, 2, 3}, ages, {0, 1, 0, 0}, needed, none, false, drip, nullptr, &unfit) == 3 && !drip,
           "a small slot being written is not worth waiting for");
        ok(p.pick_victim(0, {0, 1, 2, 3}, ages, none, needed, none, false, drip, nullptr, &none) == 1, "nothing unfit: the same victim");
    }
    {  // the plan counts the table's bytes
        const auto sized = std::make_shared<const SizedSlots>(s);
        const std::vector<LayerBankBytes> banks{{widest, sized}, {widest, sized}, {0, nullptr}, {1000, nullptr}};
        const std::vector<double> even(4, 0.0);
        const auto bytes_of = [&](const std::vector<int> & n) { size_t b = 0; for (size_t l = 0; l < n.size(); ++l) b += banks[l].at(n[l]); return b; };
        const size_t all_bytes = 2 * exact + 1000u * size_t(kE);
        const auto full = expert_layer_slots(all_bytes, banks, even, kK, kE);
        ok(full.slots == std::vector<int>({kE, kE, 0, kE}) && full.bytes == all_bytes, "a budget of the experts' own bytes plans full banks");
        const auto less = expert_layer_slots(all_bytes - 1, banks, even, kK, kE);
        ok(less.bytes < all_bytes && less.slots != full.slots, "one byte less does not");
        bool counted = true, floor = true, more = true;
        for (size_t b = 2 * widest * size_t(kK) + 1000u * size_t(kK); b < all_bytes; b += widest / 3) {
            const auto p = expert_layer_slots(b, banks, even, kK, kE);
            counted = counted && p.fits && p.bytes <= b && p.bytes == bytes_of(p.slots);
            floor = floor && p.slots[0] >= kK && p.slots[1] >= kK && p.slots[3] >= kK && p.slots[2] == 0;
            const auto u = expert_layer_slots(b, std::vector<size_t>{widest, widest, 0, 1000}, even, kK, kE);
            more = more && p.slots[0] + p.slots[1] >= u.slots[0] + u.slots[1];
        }
        ok(counted, "the plan's bytes are the tables' bytes, inside the budget");
        ok(floor, "never below top-k slots");
        ok(more, "never fewer slots than widest-size slots give for the same budget");
        ok(!expert_layer_slots(2 * widest * size_t(kK), banks, even, kK, kE).fits, "a budget below the top-k floor does not fit");

        bool freed = true, waterfill = true;
        const std::vector<int> cap{kE, kE, 0, kE}, low{kK, kK, 0, kK};
        for (size_t need : {size_t(1), widest / 2, widest * 3, widest * 40, size_t(1) << 40, SIZE_MAX}) {
            const auto a = shrink_caps(cap, low, banks, need), w = shrink_waterfill_caps(cap, low, banks, need);
            freed = freed && (a == low || all_bytes - bytes_of(a) >= need);
            waterfill = waterfill && (w == low || all_bytes - bytes_of(w) >= need);
        }
        ok(freed, "shrink_caps frees what was asked, or everything down to the floor");
        ok(waterfill, "shrink_waterfill_caps does too");
        const auto one = shrink_waterfill_caps(cap, low, banks, widest);
        ok(one[1] == kE && one[3] == kE && one[0] < kE, "a small need takes its slots from one layer");
        ok(banks[0].most(exact, kK, kE) == kE && banks[0].most(0, kK, kE) == kK && banks[0].at(banks[0].most(exact / 2, kK, kE)) <= exact / 2,
           "most(): the largest bank inside a budget");
        ok(can_refill_lent_bytes(exact + kExpertBankMaxPadding + 7, exact, 7) && !can_refill_lent_bytes(exact + kExpertBankMaxPadding + 6, exact, 7) &&
               !can_refill_lent_bytes(exact, 0, 0), "can_refill_lent_bytes");
    }
    {  // uniform banks: the byte counts and the plan are those of slot * n
        std::vector<Size> v(size_t(kE), x3_size(24, 24));
        const SizedSlots u(v, kK);
        bool same = true;
        for (int n = 0; n <= kE; ++n) same = same && u.bytes(n) == size_t(n) * SizedSlots::total(x3_size(24, 24));
        ok(same, "experts of one size: slot size times slots");
    }
    {  // `block`: any so many experts have an arrangement, with fewer widest slots than one per expert of the block
        std::mt19937 rng(7);
        const uint32_t w[3] = {100, 150, 200}, d[3] = {60, 90, 160};
        bool holds = true, cheaper = true, tight = true, never_less = true;
        for (int round = 0; round < 24; ++round) {
            const int experts = 40, one = 4, block = 12, rare = 2 + int(rng() % 14);  // `rare` experts at the widest sizes
            std::vector<Size> v;
            for (int e = 0; e < experts; ++e) { const uint32_t g = w[e < rare ? 2 : rng() % 2]; v.push_back({g, g, d[e < rare / 2 ? 2 : rng() % 2]}); }
            const SizedSlots t(v, one, block), flat(v, block), least(v, one);
            for (int n = one; n < experts; ++n) {
                const auto tab = t.table(n); const int k = std::min(n, block);
                never_less = never_less && t.bytes(n) >= least.bytes(n) && t.bytes(n) <= flat.bytes(n);
                std::vector<int> ids(static_cast<size_t>(experts)); std::iota(ids.begin(), ids.end(), 0);
                const auto fit = [&](const std::vector<Size> & slots) {  // the widest experts together, then random blocks
                    std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return SizedSlots::total(v[size_t(a)]) > SizedSlots::total(v[size_t(b)]); });
                    for (int q = 0; q < 6; ++q, std::shuffle(ids.begin(), ids.end(), rng)) {
                        const auto at = t.place(slots, std::vector<int>(ids.begin(), ids.begin() + k));
                        if (std::find(at.begin(), at.end(), SizedSlots::kFree) != at.end()) return false;
                    }
                    return true;
                };
                holds = holds && fit(tab);
                if (n > 30) cheaper = cheaper && t.bytes(n) < flat.bytes(n);
            }
            tight = tight && t.bytes(experts) == least.bytes(experts);
        }
        ok(holds, "any block of experts fits together in a bank of every size");
        ok(cheaper, "with fewer widest slots than a block has experts");
        ok(never_less && tight, "never fewer than one token needs; the full bank stays one slot per expert");
    }
    int threw = 0;
    try { SizedSlots bad({}, 1); } catch (const std::invalid_argument &) { ++threw; }
    try { SizedSlots bad({x3_size(16, 16)}, 2); } catch (const std::invalid_argument &) { ++threw; }
    try { (void) s.table(kE + 1); } catch (const std::invalid_argument &) { ++threw; }
    ok(threw == 3, "bad arguments are refused");
    std::printf("%s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
