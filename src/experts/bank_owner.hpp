#pragma once
// The one owner of an engine's expert banks where device memory moves: a bank is lent for a while, gives slots back for a
// larger K/V, or grows again when that is gone. Recorded graphs hold the banks' device pointers, so after each of these
// they must not run again. Every place in every engine had to remember that by itself, and one did not (a parked
// conversation resumed beside running ones); here it is part of the operation. CUDA-free: tests/bank_loans.cpp.
#include "bank_loans.hpp"

#include <cstdint>
#include <utility>

namespace tqllm {

struct BankOwnerOps {
    BankLoanOps loan;  // how a bank is released, sized and loaded
    std::function<int(size_t bytes, int floor, bool keep_full)> shrink;  // banks that gave slots back, none below `floor` slots
    std::function<int(size_t bytes, const std::vector<int> & floor, bool keep_full)> shrink_layers;  // optional per-layer floor shrink
    std::function<int(size_t keep_free)> regrow;                         // banks that grew back towards their plan
    std::function<int(size_t keep_free, const std::vector<int> & skip_layers)> regrow_skip;  // optional regrow skipping lent layers
    std::function<uint64_t()> drops;  // banks freed so far, by any call: loading one bank can push another out
    std::function<void()> stale;      // recorded graphs may hold freed pointers: record them again
};

template <class Cache>
BankOwnerOps bank_owner_ops(Cache & bank) {
    BankOwnerOps ops;
    ops.loan = bank_loan_ops(bank);
    ops.shrink = [&bank](size_t bytes, int floor, bool keep_full) { return bank.shrink_to_free(bytes, floor, keep_full); };
    ops.shrink_layers = [&bank](size_t bytes, const std::vector<int> & floor, bool keep_full) {
        return bank.shrink_to_free(bytes, floor, keep_full);
    };
    ops.regrow = [&bank](size_t keep_free) { return bank.regrow(keep_free); };
    ops.regrow_skip = [&bank](size_t keep_free, const std::vector<int> & skip) { return bank.regrow(keep_free, skip); };
    ops.drops = [&bank] { return uint64_t(bank.stats().bank_drops); };
    return ops;
}

class BankOwner {
public:
    explicit BankOwner(BankOwnerOps ops) : ops_(std::move(ops)) {
        // before the release: it may throw half way
        ops_.loan.release = [release = std::move(ops_.loan.release), stale = ops_.stale](int l) { stale(); release(l); };
    }

    // Least recently used banks go until `need` bytes are free; give_back() brings them back with their experts.
    int lend(size_t need) { return lend_banks(lent_, need, ops_.loan); }
    BanksReturned give_back() {
        return changing([&] { return return_banks(lent_, ops_.loan); }, [](const BanksReturned & r) { return r.loaded > 0 || r.failed >= 0; });
    }
    int shrink(size_t bytes, int floor, bool keep_full = false) {
        return changing([&] { return ops_.shrink(bytes, floor, keep_full); }, [](int n) { return n > 0; });
    }
    int shrink(size_t bytes, const std::vector<int> & floor, int fallback_floor, bool keep_full = false) {
        if (ops_.shrink_layers && !floor.empty()) {
            return changing([&] { return ops_.shrink_layers(bytes, floor, keep_full); }, [](int n) { return n > 0; });
        }
        return shrink(bytes, fallback_floor, keep_full);
    }
    int regrow(size_t keep_free, const std::vector<int> & extra_skip = {}) {
        if (ops_.regrow_skip && (!lent_.empty() || !extra_skip.empty())) {
            std::vector<int> skip = extra_skip;
            skip.reserve(skip.size() + lent_.size());
            for (const auto & [l, _] : lent_) skip.push_back(l);
            return changing([&] { return ops_.regrow_skip(keep_free, skip); }, [](int n) { return n > 0; });
        }
        return changing([&] { return ops_.regrow(keep_free); }, [](int n) { return n > 0; });
    }

    const LentBanks & lent() const { return lent_; }
    std::vector<int> lent_layers() const {
        std::vector<int> out;
        out.reserve(lent_.size());
        for (const auto & [l, _] : lent_) out.push_back(l);
        return out;
    }
    void add_lent(int layer, std::vector<int> experts) { lent_[layer] = std::move(experts); }  // released elsewhere, to come back with the others
    LentBanks take_lent() { return std::exchange(lent_, {}); }  // a prompt's borrow takes the loans over
    const BankLoanOps & loan_ops() const { return ops_.loan; }   // for borrow_ops: its releases mark the graphs too

private:
    template <class F, class Changed>
    auto changing(F && f, Changed && changed) -> decltype(f()) {
        const uint64_t before = ops_.drops();
        try {
            auto r = f();
            if (changed(r) || ops_.drops() != before) ops_.stale();
            return r;
        } catch (...) {
            ops_.stale();
            throw;
        }
    }

    BankOwnerOps ops_;
    LentBanks lent_;
};

}  // namespace tqllm
