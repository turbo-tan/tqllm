#pragma once
// Expert banks lent outside a prompt's own plan: a vision encode, or a kept conversation whose K/V has to grow, needs
// device memory while the banks fill the card. The least recently used banks are released until enough is free, and come
// back afterwards with the experts they held. Every engine with a MixedExpertCache uses these two loops; what differs
// between them (how a bank is sized and loaded, what stays free) is in BankLoanOps. The borrow of a layer-major prefill is
// BankLedger (expert_bank_plan.hpp). CUDA-free: tests/bank_loans.cpp runs it on a mock card.
#include "expert_bank_plan.hpp"

#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace tqllm {

// layer -> the experts its bank held when it was lent, hottest first
using LentBanks = std::map<int, std::vector<int>>;

enum class BankReturn {
    Loaded,  // the bank is back
    Later,   // not enough memory free now: it stays lent, and the next return tries again
    Forget,  // the layer has no bank to rebuild
};

struct BankLoanOps {
    std::function<size_t()> free_bytes;                    // device bytes free now
    std::function<std::vector<int>()> lru_layers;          // layers with a bank, least recently used first
    std::function<bool(int)> ready;                        // the layer's bank is built
    std::function<std::vector<int>(int)> resident;         // its experts, hottest first
    std::function<size_t(int)> remember;                   // optional: most experts to remember for it (default: all)
    std::function<void(int)> release;                      // free the bank
    std::function<BankReturn(int, const std::vector<int> &)> refill;  // rebuild it; may throw (out of memory)
    std::function<void(int)> rollback;                     // optional: undo a refill that threw
};

// The parts every MixedExpertCache answers the same way. A template, so that this header stays free of CUDA.
template <class Cache>
BankLoanOps bank_loan_ops(Cache & bank) {
    BankLoanOps ops;
    ops.lru_layers = [&bank] { return bank.banks_lru(); };
    ops.ready = [&bank](int l) { return bank.bank_ready(l); };
    ops.resident = [&bank](int l) { return bank.hot_resident_experts(l); };
    ops.release = [&bank](int l) { bank.release_bank(l); };
    ops.rollback = [&bank](int l) { bank.rollback_refill(l); };
    return ops;
}

// Releases least recently used banks until `need` bytes are free; returns how many. A layer lent again before it came
// back keeps the experts remembered for it, behind the ones it holds now.
inline int lend_banks(LentBanks & lent, size_t need, const BankLoanOps & ops) {
    int n = 0;
    for (int l : ops.lru_layers()) {
        if (ops.free_bytes() >= need) break;
        if (!ops.ready(l)) continue;
        lent[l] = merge_lent_experts(ops.resident(l), lent[l], ops.remember ? ops.remember(l) : SIZE_MAX);
        ops.release(l);
        ++n;
    }
    return n;
}

struct BanksReturned {
    int loaded = 0;     // banks rebuilt by this call
    int failed = -1;    // the layer whose refill threw; it and the ones after it stay lent
    std::string error;
};

// Rebuilds the lent banks that fit now. A refill that fails ends the call: the memory is short, and forcing the next bank
// in would push a healthy one out.
inline BanksReturned return_banks(LentBanks & lent, const BankLoanOps & ops) {
    BanksReturned out;
    for (auto it = lent.begin(); it != lent.end();) {
        const int l = it->first;
        if (ops.ready(l) || it->second.empty()) {  // a miss rebuilt it meanwhile, or nothing to load
            it = lent.erase(it);
            continue;
        }
        BankReturn r = BankReturn::Later;
        try {
            r = ops.refill(l, it->second);
        } catch (const std::exception & e) {
            out.failed = l;
            out.error = e.what();
        } catch (...) {
            out.failed = l;
            out.error = "unknown error";
        }
        if (out.failed >= 0) {
            if (ops.rollback) ops.rollback(l);
            break;
        }
        if (r == BankReturn::Loaded) ++out.loaded;
        it = r == BankReturn::Later ? std::next(it) : lent.erase(it);
    }
    return out;
}

// What one prompt's borrow (BankLedger) remembers of the banks it takes. Shared by the borrow and the ledger's callbacks, so
// moving the borrow into a prefill session never leaves the callbacks pointing at a dead object.
struct BorrowedExperts {
    LentBanks saved;  // what a bank held when the ledger released it
    LentBanks tail;   // the experts the end of the prompt routed to: the reply starts there
};

// The ledger's callbacks: a release remembers the bank's experts; a refill loads the prompt tail's first, then those.
inline BankLedger::Ops borrow_ops(std::shared_ptr<BorrowedExperts> hot, const BankLoanOps & ops, std::function<size_t(int)> bank_bytes) {
    BankLedger::Ops out;
    out.lru_layers = ops.lru_layers;
    out.bank_bytes = std::move(bank_bytes);
    out.free_bytes = ops.free_bytes;
    out.release = [hot, ops](int l) {
        hot->saved[l] = merge_lent_experts(ops.resident(l), hot->saved[l]);
        ops.release(l);
    };
    out.refill = [hot, ops](int l) {
        const auto of = [l](const LentBanks & m) { const auto it = m.find(l); return it == m.end() ? std::vector<int>() : it->second; };
        const auto experts = merge_lent_experts(of(hot->tail), of(hot->saved), ops.remember ? ops.remember(l) : SIZE_MAX);
        return !experts.empty() && ops.refill(l, experts) == BankReturn::Loaded;
    };
    return out;
}

// Loads the first `now` of a bank's experts at once and queues the rest, up to `slots`, for the idle moments after.
template <class Cache>
void load_bank(Cache & bank, int layer, const std::vector<int> & experts, size_t now, size_t slots) {
    const size_t limit = std::min(experts.size(), slots);
    now = std::min(now, limit);
    if (!now) return;
    const auto at = [&](size_t i) { return experts.begin() + std::ptrdiff_t(i); };
    bank.prepare_for_compute(layer, std::vector<int>(at(0), at(now)));
    if (now < limit) bank.queue_refill(layer, std::vector<int>(at(now), at(limit)));
}

}  // namespace tqllm
