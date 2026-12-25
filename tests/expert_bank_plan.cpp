// The shared expert-bank arithmetic (src/experts/expert_bank_plan.hpp): a device byte budget -> per-layer slot counts,
// the fitted per-layer caps, and the ledger that borrows bank bytes for a prefill. The slot plan is checked against mock
// routing (a layer whose routing spreads over more experts must get more slots) and against the rule it implements:
// slots follow spread / slot_bytes, inside the budget, never below the model's top-k, never above the expert count.
#include "expert_bank_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

namespace {
using namespace tqllm;
int fails = 0;
void ok(bool pass, const char * what) {
    std::printf("%s %s\n", pass ? "PASS" : "FAIL", what);
    if (!pass) ++fails;
}
constexpr size_t MB = size_t(1) << 20;

// an empty value removes the variable
void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    if (*value) setenv(name, value, 1); else unsetenv(name);
#endif
}

// mock routing: top-k per token over `pool` of the `experts` experts; returns the distinct experts seen over `tokens`
// tokens, which is what an engine measures per layer to size its banks.
int routing_spread(int experts, int topk, int tokens, int pool, unsigned seed) {
    std::mt19937 r(seed);
    std::vector<int> reach(size_t(std::max(experts, 1)));
    for (int i = 0; i < experts; ++i) reach[size_t(i)] = i;
    std::shuffle(reach.begin(), reach.end(), r);
    reach.resize(size_t(std::clamp(pool, topk, experts)));
    std::set<int> seen;
    for (int t = 0; t < tokens; ++t)
        for (int k = 0; k < topk; ++k) seen.insert(reach[size_t(r() % reach.size())]);
    return int(seen.size());
}

// a mock device with one bank per layer, as tests/prefill_plan.cpp models one: the ledger's release / refill / free
// callbacks here are the MixedExpertCache calls an engine would make
struct MockDevice {
    size_t total, other = 0, held = 0;
    std::vector<size_t> bank;
    std::vector<int> lru;
    std::vector<char> present;
    MockDevice(size_t total_, std::vector<size_t> bank_bytes) : total(total_), bank(std::move(bank_bytes)) {
        for (size_t l = 0; l < bank.size(); ++l) { lru.push_back(int(l)); present.push_back(bank[l] ? 1 : 0); }
    }
    size_t free_bytes() const {
        size_t held_banks = 0;
        for (size_t l = 0; l < present.size(); ++l) if (present[l]) held_banks += bank[l];
        return total - other - held_banks - held;
    }
    BankLedger::Ops ops() {
        BankLedger::Ops o;
        o.lru_layers = [this] { std::vector<int> v; for (int l : lru) if (present[size_t(l)]) v.push_back(l); return v; };
        o.bank_bytes = [this](int l) { return bank[size_t(l)]; };
        o.release = [this](int l) { present[size_t(l)] = 0; };
        o.refill = [this](int l) {
            if (free_bytes() < bank[size_t(l)]) throw std::runtime_error("out of memory");
            present[size_t(l)] = 1;
            return true;
        };
        o.free_bytes = [this] { return free_bytes(); };
        return o;
    }
};
}  // namespace

int main() {
    const size_t smallest_piece = 1, aligned_piece = kExpertBankAlignment;
    ok(expert_bank_piece_span(0) == 0 &&
           expert_bank_piece_span(aligned_piece) == aligned_piece + kExpertBankTail &&
           6 * (expert_bank_piece_span(smallest_piece) - smallest_piece) == kExpertBankMaxPadding,
       "DS41 reserve covers the worst six aligned MMQ tails; absent planes require no tail");
    // 1. the byte budget alone: every banked layer starts at the floor (the model's top-k), the rest of the budget goes
    //    out by marginal value per byte, so slots follow the routing spread.
    {
        const std::vector<size_t> bytes = {10 * MB, 10 * MB, 10 * MB};
        const std::vector<double> spread = {40, 10, 20};
        const auto p = expert_layer_slots(1000 * MB, bytes, spread, 8, 288);
        ok(p.fits && p.bytes <= 1000 * MB, "the plan stays inside the budget");
        ok(p.slots[0] > p.slots[2] && p.slots[2] > p.slots[1], "a layer whose routing spreads further gets more slots");
        const double r01 = double(p.slots[0]) / double(p.slots[1]), r12 = double(p.slots[1]) / double(p.slots[2]);
        char what[160];
        std::snprintf(what, sizeof what, "slots follow the spread 40 / 10 / 20: %d / %d / %d (ratios %.2f, %.2f)", p.slots[0], p.slots[1],
                      p.slots[2], r01, r12);
        ok(std::fabs(r01 - 4.0) < 0.5 && std::fabs(r12 - 0.5) < 0.15, what);
        ok(p.slots[0] + p.slots[1] + p.slots[2] == 100, "an equal-cost budget is spent completely");
    }
    // 2. an expensive layer gets fewer slots for the same routing: value per device byte, not per layer
    {
        const std::vector<size_t> bytes = {20 * MB, 5 * MB};
        const std::vector<double> spread = {30, 30};
        const auto p = expert_layer_slots(1000 * MB, bytes, spread, 8, 288);
        char what[160];
        std::snprintf(what, sizeof what, "4x the bytes per slot -> a quarter of the slots: %d / %d", p.slots[0], p.slots[1]);
        ok(p.slots[0] * 4 == p.slots[1], what);
        ok(p.slots[0] * bytes[0] == p.slots[1] * bytes[1], "equal spread -> equal bytes per layer");
        ok(p.bytes == 1000 * MB && p.bytes + std::min(bytes[0], bytes[1]) > 1000 * MB, "the budget is spent to the last affordable slot");
    }
    // 3. floors, ceilings and layers without a bank (a dense FFN)
    {
        const std::vector<size_t> bytes = {10 * MB, 0, 10 * MB};
        const std::vector<double> spread = {100, 0, 1};
        const auto p = expert_layer_slots(180 * MB, bytes, spread, 8, 12);
        ok(p.fits && p.slots[1] == 0, "a layer with no expert bank gets no slot");
        ok(p.slots[2] == 8, "the cold layer stays at the floor (the model's top-k)");
        ok(p.slots[0] > 8 && p.slots[0] <= 12, "the hot layer grows, capped at every expert");
        ok(p.bytes <= 180 * MB && p.bytes + 10 * MB > 180 * MB, "the budget is spent to the last affordable slot");
        const auto tight = expert_layer_slots(100 * MB, bytes, spread, 8, 12);
        ok(!tight.fits && tight.slots[0] == 8 && tight.slots[2] == 0, "a budget below every layer's floor says so and stops");
        bool threw = false;
        try { expert_layer_slots(100 * MB, bytes, spread, 13, 12); } catch (const std::invalid_argument &) { threw = true; }
        ok(threw, "a floor above the expert count is refused");
    }
    // 4. unmeasured routing (no prompt seen yet): every banked layer gets an equal share of the bytes
    {
        const std::vector<size_t> bytes = {8 * MB, 8 * MB, 8 * MB, 8 * MB};
        const std::vector<double> spread(4, 0.0);
        const auto p = expert_layer_slots(400 * MB, bytes, spread, 8, 288);
        const int lo = *std::min_element(p.slots.begin(), p.slots.end()), hi = *std::max_element(p.slots.begin(), p.slots.end());
        ok(hi - lo <= 1, "no measurement: equal shares");
        ok(p.bytes == 400 * MB, "and the whole budget used");
    }
    // 5. mock routing -> measured spread -> slots, at the GLM-5.3-Flash shape (288 experts, top-8, 3 dense layers, the
    //    GSQ quant mix: Q4_K layers cost more per slot than the Q2_K ones). Two layers of the same quant with different
    //    routing pools must come out with different slot counts; the plan must never go below top-k or over the experts.
    {
        const int layers = 12, experts = 288, topk = 8, tokens = 64;
        std::vector<size_t> bytes(size_t(layers), 0);
        std::vector<int> pool(size_t(layers), 0);
        for (int l = 0; l < layers; ++l) {
            if (l < 3) continue;  // dense FFN: no bank
            bytes[size_t(l)] = (l < 6 ? 14.2 : l < 8 ? 10.8 : 8.3) * MB;
            pool[size_t(l)] = 30 + 20 * l;  // later layers spread further
        }
        std::vector<double> spread(size_t(layers), 0.0);
        for (int l = 3; l < layers; ++l) spread[size_t(l)] = double(routing_spread(experts, topk, tokens, pool[size_t(l)], 7u + 13u * unsigned(l)));
        const size_t budget = 12000 * MB;
        const auto p = expert_layer_slots(budget, bytes, spread, topk, experts);
        bool floors = true, ceiling = true, nobank = true;
        for (int l = 0; l < layers; ++l) {
            if (l < 3) nobank = nobank && p.slots[size_t(l)] == 0;
            else floors = floors && p.slots[size_t(l)] >= topk && p.slots[size_t(l)] <= experts;
        }
        ok(nobank && floors && p.bytes <= budget, "every banked layer keeps top-k slots inside the budget");
        std::printf("  spread %d / %d / %d -> slots %d / %d / %d of %d MoE layers\n", int(spread[9]), int(spread[10]),
                    int(spread[11]), p.slots[9], p.slots[10], p.slots[11], int(p.slots.size()) - 3);
        ok(spread[9] < spread[10] && p.slots[9] <= p.slots[10], "the layer with the wider measured spread gets at least as many slots");
        ok(p.slots[9] < p.slots[11], "and clearly fewer than a layer spreading over twice as many experts");
        // the same spread on an expensive and a cheap layer: the cheap one gets the slots
        const std::vector<size_t> two = {14 * MB, 8 * MB};
        const auto q = expert_layer_slots(220 * MB, two, {50, 50}, topk, experts);
        ok(q.slots[1] > q.slots[0], "same spread: the cheaper slots win");
    }
    // 6. the fitted per-layer caps (TQFN_LAYER_SLOTS / "<experts>.slots"): parsed, scaled to the engine's slot count,
    //    clamped to the expert count; the environment wins over the file; neither -> no override.
    {
        const auto caps = parse_layer_slots("176,88,44,22", 64, 256);
        ok(caps.size() == 4 && caps[0] == 137 && caps[1] == 68 && caps[2] == 34 && caps[3] == 17,
           "caps fitted for another slot count are scaled to the same total (330 -> 256, ratios kept)");
        const auto clamped = parse_layer_slots("900,10,10,10", 300, 256);
        ok(clamped[0] == 256 && clamped[1] >= 1, "clamped to the expert count, never to zero");
        ok(parse_layer_slots("", 64, 256).empty(), "an empty list is no override");
        set_env("TQLLM_TEST_LAYER_SLOTS", "5,6,7");
        ok(layer_slots_text("TQLLM_TEST_LAYER_SLOTS", "") == "5,6,7", "the environment is read");
        ok(layer_slots_text("TQLLM_TEST_LAYER_SLOTS_UNSET", "").empty(), "unset environment, no experts file: no override");
        set_env("TQLLM_TEST_LAYER_SLOTS", "");
    }
    // 7. the ledger over per-layer banks of different sizes: it borrows the fewest LRU banks that cover the shortfall,
    //    refuses to refill while the prefill buffers are held, and gives every bank back.
    {
        std::vector<size_t> bank;
        for (int l = 0; l < 12; ++l) bank.push_back(l < 3 ? 0 : size_t(600 + 40 * l) * MB);
        MockDevice dev(24 * size_t(1024) * MB, bank);
        dev.other = 6000 * MB;
        const size_t free_before = dev.free_bytes();
        BankLedger ledger(dev.ops());
        const size_t need = free_before + 1500 * MB;
        const auto got = ledger.borrow(need - free_before, BorrowMode::Auto, 0, need);
        ok(!got.empty() && got[0] == 3, "auto borrows the least recently used banked layer first");
        size_t released = 0;
        for (int l : got) released += bank[size_t(l)];
        ok(released >= need - free_before, "the banks it borrowed cover the shortfall");
        dev.held = need;
        bool logic = false;
        try { ledger.refill(); } catch (const std::logic_error &) { logic = true; }
        ok(logic, "refill while the prefill buffers are held is refused");
        dev.held = 0;
        ledger.buffers_released();
        ok(ledger.refill() == int(got.size()), "every borrowed bank comes back");
        ok(dev.present[3] == 1 && dev.present[11] == 1, "and the layers have their banks again");
        ok(ledger.state() == BankLedger::State::Refilled, "the request is closed");
    }

    {
        std::vector<size_t> bank(6, 500 * MB);
        MockDevice dev(8 * size_t(1024) * MB, bank);
        BankLedger ledger(dev.ops());
        bool early = false;
        try { ledger.adopt(5); } catch (const std::logic_error &) { early = true; }
        ok(early, "adopt before the borrow is refused");
        const size_t need = dev.free_bytes() + 400 * MB;
        dev.present[5] = 0;  // Already lent to vision (or to the kept K/V).
        const auto got = ledger.borrow(0, BorrowMode::Auto, 0, need, {5});
        ledger.adopt(5); ledger.adopt(5);
        ok(got == std::vector<int>{5} && ledger.borrowed_bytes() == 0,
           "Auto accounts for a missing bank without crediting its bytes again");
        ok(ledger.borrowed_layers() == std::vector<int>{5}, "the lent bank stays out of prefill once");
        ledger.buffers_released();
        ok(ledger.refill() == 1 && dev.present[5] == 1, "the lent bank comes back after prefill");
    }
    {
        MockDevice dev(1024 * MB, {100 * MB, 100 * MB});
        auto ops = dev.ops();
        const auto refill = ops.refill;
        ops.refill = [&](int layer) { return layer != 0 && refill(layer); };
        BankLedger ledger(std::move(ops));
        dev.present[0] = dev.present[1] = 0;
        ledger.borrow(0, BorrowMode::Auto, 0, 0, {0, 1});
        ledger.buffers_released();
        ok(ledger.refill() == 1 && !dev.present[0] && dev.present[1], "refill counts only banks that came back");
        BankLedger next(dev.ops());
        ok(next.borrow(0, BorrowMode::Auto, 0, dev.free_bytes(), {0}) == std::vector<int>{0} && next.borrowed_bytes() == 0,
           "the next prefill keeps an unresolved loan without counting the bytes again");
    }
    {   // make_room: a plan still short after the banks the mode allows asks the engine for room (kept conversations' K/V
        // to host) before refusing. Small card, --prefill-borrow 0, --prompt-cache on, a finished 66K conversation in the
        // other slot: a 117K prompt was refused 70 MB short ("3918 MB needed, 3848 MB free after releasing 0 banks").
        MockDevice dev(16000 * MB, std::vector<size_t>(20, 416 * MB));
        dev.other = 16000 * MB - 20 * 416 * MB - 3848 * MB;  // 3848 MB free with every bank present
        const size_t kept_kv = 900 * MB;                     // what the kept conversation's old positions free
        size_t asked = 0; int calls = 0;
        BankLedger::Ops o = dev.ops();
        o.make_room = [&](size_t short_bytes) { ++calls; asked = short_bytes; dev.other -= kept_kv; };
        BankLedger ledger(o);
        const auto got = ledger.borrow(0, BorrowMode::Count, 0, 3918 * MB);
        ok(got.empty() && calls == 1 && asked == 70 * MB, "make_room: asked once for the 70 MB shortfall, no bank borrowed");
        ok(ledger.state() == BankLedger::State::Borrowed, "make_room: the prompt is taken instead of refused");

        MockDevice roomy(16000 * MB, std::vector<size_t>(20, 416 * MB));
        roomy.other = 16000 * MB - 20 * 416 * MB - 4746 * MB;
        int roomy_calls = 0;
        BankLedger::Ops r = roomy.ops();
        r.make_room = [&](size_t) { ++roomy_calls; };
        BankLedger fits(r);
        fits.borrow(0, BorrowMode::Count, 0, 3918 * MB);
        ok(roomy_calls == 0, "make_room: not called when the plan fits");

        MockDevice tight(16000 * MB, std::vector<size_t>(20, 416 * MB));
        tight.other = 16000 * MB - 20 * 416 * MB - 3848 * MB;
        BankLedger::Ops t = tight.ops();
        t.make_room = [&](size_t) {};  // nothing kept: the refusal is unchanged
        BankLedger refuse(t);
        bool threw = false;
        try { refuse.borrow(0, BorrowMode::Count, 0, 3918 * MB); } catch (const std::runtime_error &) { threw = true; }
        ok(threw, "make_room: nothing to move, the prompt is still refused with the plan's message");
    }
    {   // #226: Auto with more to release than every bank holds still reaches make_room before refusing. 20 GB card, one
        // slot: "prefill plan: 847 MB short with every bank released (11272 MB to release, 10424 MB of banks)" was thrown
        // by banks_to_borrow, so the kept K/V never got the chance to move to host memory.
        MockDevice dev(20000 * MB, std::vector<size_t>(8, 1303 * MB));  // 10424 MB of banks
        dev.other = 20000 * MB - 8 * 1303 * MB;                         // nothing free with every bank present
        int calls = 0; size_t asked = 0;
        BankLedger::Ops o = dev.ops();
        o.make_room = [&](size_t short_bytes) { ++calls; asked = short_bytes; dev.other -= 900 * MB; };
        BankLedger ledger(o);
        bool threw = false;
        try { ledger.borrow(11272 * MB, BorrowMode::Auto, 0, 11272 * MB); } catch (const std::runtime_error &) { threw = true; }
        ok(!threw && calls == 1 && asked == 848 * MB && ledger.borrowed_layers().size() == 8,
           "#226: every bank borrowed, make_room asked for the rest, the prompt taken");

        MockDevice dev2(20000 * MB, std::vector<size_t>(8, 1303 * MB));
        dev2.other = 20000 * MB - 8 * 1303 * MB;
        BankLedger::Ops o2 = dev2.ops();
        o2.make_room = [&](size_t) {};  // nothing to move: still refused, after trying
        BankLedger refuse(o2);
        threw = false;
        try { refuse.borrow(11272 * MB, BorrowMode::Auto, 0, 11272 * MB); } catch (const std::runtime_error &) { threw = true; }
        ok(threw, "#226: nothing to move, the prompt is still refused");
    }
    {   // shrink_caps (11-05): slots come back from the largest layers, never below the floor, until enough is free
        const std::vector<int> caps = {150, 120, 160, 100}; const std::vector<int> floor(4, 120); const std::vector<size_t> sb(4, 100);
        const auto a = tqllm::shrink_caps(caps, floor, sb, 2500);
        int freed = 0; for (size_t l = 0; l < 4; ++l) freed += (caps[l] - a[l]) * 100;
        ok(freed >= 2500 && a[1] == 120 && a[3] == 100, "shrink: enough freed, floors and small layers untouched");
        ok(a[0] <= 150 && a[2] < 160 && std::abs(a[0] - a[2]) <= 1, "shrink: the largest layers give first, evenly");
        const auto b = tqllm::shrink_caps(caps, floor, sb, 1000000);
        ok(b[0] == 120 && b[2] == 120, "shrink: stops at the floor when not enough can be freed");
        ok(tqllm::shrink_caps(caps, floor, sb, 0) == caps, "shrink: nothing needed, nothing changed");
    }
    {   // shrink_waterfill_caps: empties partial banks first, leaving remaining full banks untouched
        const std::vector<int> caps = {256, 200, 256, 100}; const std::vector<int> floor(4, 128); const std::vector<size_t> sb(4, 100);
        const auto a = tqllm::shrink_waterfill_caps(caps, floor, sb, 5000);
        ok(a[1] == 150 && a[0] == 256 && a[2] == 256 && a[3] == 100, "waterfill: drains partial bank first without touching full banks");
        const auto b = tqllm::shrink_waterfill_caps(caps, floor, sb, 15000);
        ok(b[1] == 128 && b[0] == 178 && b[2] == 256 && b[3] == 100, "waterfill: drains one full bank before touching the next");
        const auto c = tqllm::shrink_waterfill_caps(caps, floor, sb, 1000000);
        ok(c[0] == 128 && c[1] == 128 && c[2] == 128 && c[3] == 100, "waterfill: stops at floor and leaves below-floor untouched");
    }
    {   // #295: lent-bank refill headroom and hot-list deduplication/preservation across re-lends
        const size_t slot_b = 4 * MB;
        const size_t spare = 256 * MB;
        const size_t exact = 32 * slot_b + tqllm::kExpertBankMaxPadding + spare;
        ok(tqllm::can_refill_lent_bank(exact, slot_b, 32, spare), "can_refill_lent_bank: accepts exact bank + padding + spare");
        ok(!tqllm::can_refill_lent_bank(exact - 1, slot_b, 32, spare), "can_refill_lent_bank: defers 1 byte below headroom");
        ok(tqllm::can_refill_lent_bank(0, 0, 32, spare),
           "can_refill_lent_bank: zero slot_bytes with positive slots passes");
        ok(!tqllm::can_refill_lent_bank(SIZE_MAX, slot_b, 0, spare) &&
           !tqllm::can_refill_lent_bank(SIZE_MAX, 0, 0, spare) &&
           !tqllm::can_refill_lent_bank(SIZE_MAX, slot_b, -1, spare),
           "can_refill_lent_bank: non-positive planned_slots defers even when slot_bytes is zero");
        ok(!tqllm::can_refill_lent_bank(SIZE_MAX, SIZE_MAX / 2, 4, spare),
           "can_refill_lent_bank: rejects slot*bytes overflow cleanly");
        ok(!tqllm::can_refill_lent_bank(SIZE_MAX, slot_b, 32, SIZE_MAX),
           "can_refill_lent_bank: rejects need+spare overflow cleanly");

        const auto m1 = tqllm::merge_lent_experts({5, 2, 5, -1}, {2, 9, 1, 9});
        ok((m1 == std::vector<int>{5, 2, 9, 1}),
           "merge_lent_experts: fresh hot first, preserves unseen previous, deduplicates and drops negatives");
        const auto m2 = tqllm::merge_lent_experts({}, {7, 3});
        ok((m2 == std::vector<int>{7, 3}), "merge_lent_experts: empty fresh preserves previous saved list");
        const auto m3 = tqllm::merge_lent_experts({4, 8}, {});
        ok((m3 == std::vector<int>{4, 8}), "merge_lent_experts: empty previous keeps fresh hot order");
        const auto m4 = tqllm::merge_lent_experts({3, 1, 5, 0}, {0, 2, 4, 3}, 5);
        ok((m4 == std::vector<int>{3, 1, 5, 0, 2}),
           "merge_lent_experts: puts primary experts first, deduplicates, and truncates to cap");
        ok(tqllm::merge_lent_experts({3, 1}, {2, 4}, 0).empty(),
           "merge_lent_experts: cap 0 returns empty list");

        // Adopted released banks report 0 from bank_bytes(l) (matching MixedExpertCache::bank_bytes):
        // even with keep_free == spare, BankLedger's `free < keep_free + bank_bytes(l)` check passes
        // (`300 MiB >= 256 MiB + 0`), so ops.refill itself must guard via can_refill_lent_bank().
        size_t mock_free = 300 * MB;
        int bank_bytes_calls = 0, refill_attempts = 0, built = 0;
        tqllm::BankLedger::Ops ops;
        ops.lru_layers = [] { return std::vector<int>{}; };
        ops.bank_bytes = [&](int) { ++bank_bytes_calls; return size_t(0); };  // absent bank
        ops.release = [](int) {};
        ops.free_bytes = [&] { return mock_free; };
        ops.refill = [&](int) {
            ++refill_attempts;
            if (!tqllm::can_refill_lent_bank(mock_free, slot_b, 32, spare)) return false;
            mock_free -= 32 * slot_b;
            ++built;
            return true;
        };
        tqllm::BankLedger led(std::move(ops));
        (void) led.borrow(0, tqllm::BorrowMode::Auto);
        led.adopt(0);
        led.buffers_released();
        const int done_tight = led.refill(spare);
        ok(done_tight == 0 && bank_bytes_calls == 1 && refill_attempts == 1 && built == 0,
           "BankLedger adopted loan: bank_bytes==0 passes ledger keep_free check and defers via can_refill_lent_bank");
    }
    {   // #410, RTX 3090 with 16 GB free, the last 5 tokens of a 45K prompt: 78 MB banks beside the prefill's buffers
        size_t fr = 2996 * MB; int held = 0;
        for (int l = 0; l < 40; ++l) {
            if (bank_makes_room(fr, 78 * MB, 512 * MB, held > 0)) { fr += 78 * MB; --held; }
            fr -= 78 * MB; ++held;
        }
        ok(fr >= 512 * MB && held > 1, "banks built beside the prefill's buffers leave the keep free");
        ok(bank_makes_room(10 * MB, 78 * MB, 512 * MB, true) && !bank_makes_room(10 * MB, 78 * MB, 512 * MB, false),
           "the only bank is built all the same");
        ok(!bank_makes_room(80 * MB, 78 * MB, 0, true), "no keep: only a failed allocation drops a bank");
    }
    {   // slots=auto over what the banks cost: slots of their own size, and the full bank that costs less than one slot fewer
        const uint32_t w = 4 * uint32_t(MB), h = 2 * uint32_t(MB);
        const auto own = std::make_shared<const tqllm::SizedSlots>(std::vector<tqllm::SizedSlots::Size>{{w, w, w}, {w, w, w}, {h, h, h}, {h, h, h}}, 2);
        const std::vector<tqllm::LayerBankBytes> two(2, {12 * MB, own});
        ok(tqllm::auto_expert_slots(72 * MB, 0, two, 4) == 4, "slots=auto: the full bank costs what its experts cost (36 MB a layer)");
        ok(tqllm::auto_expert_slots(60 * MB, 0, two, 4) == 3, "slots=auto: two widest slots and a narrow one (30 MB a layer)");
        ok(tqllm::auto_expert_slots(59 * MB, 0, two, 4) == 2, "slots=auto: one byte class short");
        const std::vector<tqllm::LayerBankBytes> flat(3, {5 * MB, nullptr});
        for (size_t fr : {0, 14, 15, 44, 45, 61, 4000})
            ok(tqllm::auto_expert_slots(fr * MB, 1 * MB, flat, 16) == tqllm::auto_expert_slots(fr * MB, 1 * MB, 15 * MB, 16), "uniform banks: the same count as by slot bytes");
    }
    std::printf(fails ? "EXPERT_BANK_PLAN FAIL\n" : "EXPERT_BANK_PLAN PASS\n");
    return fails ? 1 : 0;
}
