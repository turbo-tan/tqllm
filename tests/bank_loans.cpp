// Expert banks lent outside a prompt's plan (src/experts/bank_loans.hpp), on a mock card: which banks go, what is
// remembered for them, and that a return under tight memory defers instead of pushing a healthy bank out.
#include "bank_owner.hpp"
#include "../core/device_free.hpp"

#include <cstdio>
#include <stdexcept>

namespace {
using namespace tqllm;
int fails = 0;
void ok(bool pass, const char * what) {
    std::printf("%s %s\n", pass ? "PASS" : "FAIL", what);
    if (!pass) ++fails;
}

constexpr size_t kSlot = size_t(1) << 20;
// a bank takes its slots and the padding can_refill_lent_bank counts for it
constexpr size_t bank_size(int slots) { return size_t(slots) * kSlot + kExpertBankMaxPadding; }

// a card with expert banks, with the calls the loops and load_bank make on MixedExpertCache
struct MockBanks {
    size_t free = 0;
    std::vector<int> lru;                       // built banks, least recently used first
    std::map<int, std::vector<int>> held, queued;
    std::vector<int> rolled_back, prepared;
    int throw_on = -1;

    std::vector<int> banks_lru() const { return lru; }
    bool bank_ready(int l) const { return std::find(lru.begin(), lru.end(), l) != lru.end(); }
    std::vector<int> hot_resident_experts(int l) const { return held.at(l); }
    void release_bank(int l) {
        lru.erase(std::find(lru.begin(), lru.end(), l));
        free += bank_size(4);
        held.erase(l);
    }
    void rollback_refill(int l) noexcept { rolled_back.push_back(l); }
    void prepare_for_compute(int l, const std::vector<int> & ids) {
        if (l == throw_on) throw std::runtime_error("out of memory");
        if (free < bank_size(4)) throw std::logic_error("the mock card is full");
        free -= bank_size(4);
        lru.push_back(l);
        held[l] = ids;
        prepared = ids;
    }
    void queue_refill(int l, const std::vector<int> & ids) { queued[l] = ids; }
};

MockBanks card(size_t free) {
    MockBanks m;
    m.free = free;
    m.lru = {2, 0, 1};
    m.held = {{0, {5, 6}}, {1, {7}}, {2, {1, 2, 3}}};
    return m;
}
BankLoanOps ops_for(MockBanks & m, size_t keep_free = 0) {
    auto ops = bank_loan_ops(m);
    ops.free_bytes = [&m] { return m.free; };
    ops.refill = [&m, keep_free](int l, const std::vector<int> & hot) {
        if (l == 99) return BankReturn::Forget;
        if (!can_refill_lent_bank(m.free, kSlot, 4, keep_free)) return BankReturn::Later;
        load_bank(m, l, hot, 2, 4);
        return BankReturn::Loaded;
    };
    return ops;
}
}  // namespace

int main() {
    {
        MockBanks m = card(0);
        LentBanks lent;
        const auto ops = ops_for(m);
        ok(lend_banks(lent, 0, ops) == 0 && lent.empty(), "enough free: nothing is lent");
        ok(lend_banks(lent, bank_size(4) + 1, ops) == 2, "banks go until the need is covered, not all of them");
        ok(lent.count(2) && lent.count(0) && !lent.count(1), "the least recently used banks go first");
        ok(lent[2] == std::vector<int>({1, 2, 3}) && m.bank_ready(1), "a lent bank's experts are remembered in order");
        const auto back = return_banks(lent, ops);
        ok(back.loaded == 2 && back.failed < 0 && lent.empty(), "both come back once the memory is free again");
        ok(m.held[2] == std::vector<int>({1, 2}) && m.queued[2] == std::vector<int>({3}), "the hottest load at once, the rest are queued");
    }
    {
        MockBanks m = card(0);
        LentBanks lent{{2, {9, 1}}};  // lent before, and rebuilt by misses since
        auto ops = ops_for(m);
        (void) lend_banks(lent, 1, ops);
        ok(lent[2] == std::vector<int>({1, 2, 3, 9}), "lent again: the experts held now come first, then the remembered ones, once each");
        LentBanks few;
        MockBanks n = card(0);
        auto capped = ops_for(n);
        capped.remember = [](int) { return size_t(2); };
        (void) lend_banks(few, 1, capped);
        ok(few[2] == std::vector<int>({1, 2}), "an engine can cap how many it remembers");
        MockBanks all = card(0);
        LentBanks everything;
        ok(lend_banks(everything, size_t(1) << 40, ops_for(all)) == 3 && all.lru.empty(), "more than the banks hold: all of them, no error");
    }
    {
        MockBanks m = card(0);
        LentBanks lent;
        (void) lend_banks(lent, size_t(1) << 40, ops_for(m));
        m.free = bank_size(4) + 10;  // the encode's buffers are still there
        const auto tight = return_banks(lent, ops_for(m, kSlot));
        ok(tight.loaded == 0 && tight.failed < 0 && lent.size() == 3, "no room above what stays free: the return defers every bank");
        const auto one = return_banks(lent, ops_for(m));
        ok(one.loaded == 1 && lent.size() == 2 && m.bank_ready(0), "room for one: one comes back, the others stay lent");
        m.free = size_t(1) << 30;
        ok(return_banks(lent, ops_for(m)).loaded == 2 && lent.empty(), "the next return brings the rest");
    }
    {
        MockBanks m = card(size_t(1) << 30);
        m.lru = {1};
        m.throw_on = 2;
        LentBanks lent{{0, {5}}, {1, {7}}, {2, {1}}, {3, {4}}, {4, {}}, {99, {0}}};
        const auto r = return_banks(lent, ops_for(m));
        ok(r.loaded == 1 && r.failed == 2 && r.error == "out of memory", "a refill that throws ends the return and names the layer");
        ok(m.rolled_back == std::vector<int>({2}), "it is rolled back, once");
        ok(!lent.count(0) && !lent.count(1) && lent.count(2) && lent.count(3), "a bank a miss rebuilt is not lent any more; the failed one and the rest stay lent");
        m.throw_on = -1;
        ok(return_banks(lent, ops_for(m)).loaded == 2 && lent.empty(), "an empty entry and a layer without a bank are forgotten, the others load");
    }
    {
        MockBanks m = card(size_t(1) << 30);
        m.lru.clear();
        load_bank(m, 0, {1, 2, 3, 4, 5}, 8, 3);
        ok(m.prepared == std::vector<int>({1, 2, 3}) && !m.queued.count(0), "never more experts than the bank has slots");
        load_bank(m, 1, {}, 8, 3);
        ok(!m.bank_ready(1), "nothing to load: no bank is built");
    }
    {
        // a prompt borrows banks through the ledger; one was lent before it (a kept conversation's K/V) and joins the borrow
        MockBanks m = card(0);
        LentBanks lent;
        (void) lend_banks(lent, 1, ops_for(m));  // bank 2 goes
        auto hot = std::make_shared<BorrowedExperts>();
        hot->saved = lent;
        BankLedger ledger(borrow_ops(hot, ops_for(m), [](int) { return bank_size(4); }));
        ok(ledger.borrow(1, BorrowMode::Auto) == std::vector<int>({0}), "the prompt borrows the next least recently used bank");
        for (const auto & [l, experts] : lent) ledger.adopt(l);
        hot->tail[0] = {8, 5};
        ledger.buffers_released();
        ok(ledger.refill() == 2 && m.lru == std::vector<int>({1, 0, 2}), "both banks come back after the prompt");
        ok(m.held[0] == std::vector<int>({8, 5}) && m.queued[0] == std::vector<int>({6}), "the prompt tail's experts load before the ones held earlier");
        ok(m.held[2] == std::vector<int>({1, 2}) && m.queued[2] == std::vector<int>({3}), "the adopted bank gets the experts it was lent with");
    }
    {
        // the owner: whatever changes a bank's memory marks the recorded graphs stale, and nothing else does
        MockBanks m = card(0);
        int stale = 0, shrunk = 0, grown = 0;
        uint64_t drops = 0;
        bool held_at_mark = false, fail = false;
        BankOwnerOps ops;
        ops.loan = ops_for(m);
        ops.shrink = [&](size_t, int, bool) { if (fail) throw std::runtime_error("out of memory"); return shrunk; };
        ops.regrow = [&](size_t) { return grown; };
        ops.drops = [&] { return drops; };
        ops.stale = [&] { ++stale; held_at_mark = m.bank_ready(2); };
        BankOwner owner(ops);
        ok(owner.lend(0) == 0 && stale == 0, "nothing lent: the graphs stay");
        ok(owner.lend(1) == 1 && stale == 1 && held_at_mark, "a loan marks the graphs before the bank's memory goes");
        ok(owner.lent().count(2) == 1, "the owner knows what is lent");
        m.free = 0;
        ok(owner.give_back().loaded == 0 && stale == 1 && owner.lent().size() == 1, "a return that has to wait changes nothing");
        m.free = size_t(1) << 30;
        ok(owner.give_back().loaded == 1 && stale == 2 && owner.lent().empty(), "a returned bank has new pointers");
        ok(owner.shrink(1, 4) == 0 && owner.regrow(0) == 0 && stale == 2, "no bank gave or took slots: the graphs stay");
        shrunk = 2;
        ok(owner.shrink(1, 4) == 2 && stale == 3, "banks that gave slots back have new pointers");
        grown = 1;
        ok(owner.regrow(0) == 1 && stale == 4, "so have banks that grew");
        grown = 0;
        ops.regrow = [&](size_t) { ++drops; return 0; };
        BankOwner pushes(ops);
        ok(pushes.regrow(0) == 0 && stale == 5, "a bank pushed out on the way counts too");
        fail = true;
        bool threw = false;
        try { (void) owner.shrink(1, 4); } catch (const std::exception &) { threw = true; }
        ok(threw && stale == 6, "a shrink that fails half way marks them as well");
        owner.add_lent(7, {1});
        ok(owner.take_lent().count(7) == 1 && owner.lent().empty(), "a prompt's borrow takes the loans over");
        const int before = stale;
        MockBanks n = card(0);
        ops.loan = ops_for(n);
        BankOwner lender(ops);
        BankLedger ledger(borrow_ops(std::make_shared<BorrowedExperts>(), lender.loan_ops(), [](int) { return bank_size(4); }));
        ok(ledger.borrow(1, BorrowMode::Auto).size() == 1 && stale == before + 1, "a prompt's borrow marks the graphs through the same release");
    }
    // --vram-budget: what the ceiling leaves beside what the process holds
    ok(room_under(0, 300) == std::numeric_limits<size_t>::max(), "no ceiling: no limit");
    ok(room_under(1000, 300) == 700 && room_under(1000, 1000) == 0 && room_under(1000, 1200) == 0, "a ceiling leaves the rest, and nothing past it");
    std::printf(fails ? "bank loans: %d FAILED\n" : "bank loans: ok\n", fails);
    return fails ? 1 : 0;
}
