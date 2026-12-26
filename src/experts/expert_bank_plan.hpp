#pragma once
// Expert banks: turning device bytes into per-layer slot counts, and borrowing bank bytes for a prefill.
//
// Both engines that keep expert banks (Flash-Next, GLM-5.3-Flash) need the same two things: how many experts of each
// layer fit in the device memory that is left, and which banks a layer-major prefill may borrow. This is that arithmetic,
// moved out of src/models/qwen/qwen4exp/prefill_plan.hpp so a model does not include another model. CUDA-free, so
// tests/expert_bank_plan.cpp and tests/prefill_plan.cpp check it on any machine.
#include "sized_slots.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm {

// Cache budgets count packed data. Reserve the physical MMQ overread tails separately, including alignment
// when rebuilding a bank as one allocation with up to six pieces.
inline constexpr size_t kExpertBankTail = size_t(64) << 10;
inline constexpr size_t kExpertBankAlignment = 4096;
inline constexpr size_t kExpertBankMaxPadding = 6 * (kExpertBankTail + kExpertBankAlignment - 1);
inline size_t expert_bank_piece_span(size_t bytes) {
    return bytes ? (bytes + kExpertBankTail + kExpertBankAlignment - 1) / kExpertBankAlignment * kExpertBankAlignment : 0;
}

// Device bytes of one layer's bank as a function of its slot count: `slot` bytes each, or slots of their own size.
struct LayerBankBytes {
    size_t slot = 0;                          // one uniform slot; with `sized` the widest one. 0: the layer has no bank
    std::shared_ptr<const SizedSlots> sized;  // null: uniform
    bool banked() const { return slot != 0; }
    size_t at(int slots) const { return !slot || slots <= 0 ? 0 : sized ? sized->bytes(slots) : slot * size_t(slots); }
    size_t mean(int experts) const { return sized ? std::max<size_t>(1, sized->bytes(experts) / size_t(experts)) : slot; }
    // The next larger bank worth building. Just below every expert the raised slots of a sized bank can cost more than
    // the slots they save; then the step goes straight to the full bank.
    int next(int slots, int experts) const {
        return sized && sized->bytes(experts) <= sized->bytes(slots + 1) ? experts : slots + 1;
    }
    // the most slots in [lo, hi] whose bank takes at most `budget` bytes; lo when none does
    int most(size_t budget, int lo, int hi) const {
        while (hi > lo && at(hi) > budget) --hi;
        return hi;
    }
};
inline std::vector<LayerBankBytes> uniform_bank_bytes(const std::vector<size_t> & slot_bytes) {
    std::vector<LayerBankBytes> out;
    out.reserve(slot_bytes.size());
    for (size_t b : slot_bytes) out.push_back({b, nullptr});
    return out;
}

// The slots of the next bank built from `avail` bytes: `target` when they fit and (water_fill) the banks still missing keep
// `others_half` bytes, else the most slots, not below `floor`, that every missing bank (`open`, this one included) can have.
inline int shared_bank_slots(const LayerBankBytes & own, const std::vector<LayerBankBytes> & open, size_t others_half,
                             size_t avail, int floor, int target, bool water_fill) {
    if (water_fill && avail >= own.at(target) + others_half) return target;
    int fit = target;
    const auto each = [&](int slots) { size_t b = 0; for (const auto & o : open) b += o.at(slots); return b; };
    while (fit > floor && each(fit) > avail) --fit;
    return fit;
}

// How many experts a layer is sure to hold at once in the coming step. Every layer has a bank: its `cap` slots. One is missing:
// it gets between `floor` and `cap`, by the memory free then, and another layer's bank may be dropped for it and come back
// as small. Slots of their own size hold any `together` experts (0: one size).
inline int least_bank_slots(bool every_layer_has_bank, int cap, int floor, int together, int experts) {
    const int n = every_layer_has_bank ? cap : std::min(cap, std::max(floor, 1));
    return together > 0 && n < experts ? std::min(n, together) : n;
}

// True when enough device memory is free to rebuild a lent layer's expert bank without
// triggering MixedExpertCache's OOM-eviction loop against healthy resident banks.
inline bool can_refill_lent_bank(size_t free_bytes, size_t slot_bytes, int planned_slots,
                                 size_t spare_bytes) noexcept {
    if (planned_slots <= 0) return false;
    if (!slot_bytes) return true;
    if (free_bytes < spare_bytes || free_bytes - spare_bytes < kExpertBankMaxPadding) return false;
    return (free_bytes - spare_bytes - kExpertBankMaxPadding) / slot_bytes >= size_t(planned_slots);
}

// The same for a bank of known bytes (0: nothing to build).
inline bool can_refill_lent_bytes(size_t free_bytes, size_t bank_bytes, size_t spare_bytes) noexcept {
    return bank_bytes && free_bytes >= spare_bytes && free_bytes - spare_bytes >= kExpertBankMaxPadding &&
           free_bytes - spare_bytes - kExpertBankMaxPadding >= bank_bytes;
}

// Merge primary hot/tail experts ahead of previously saved experts, deduplicating, dropping negative
// sentinels, and optionally truncating to `cap` so repeated lend/rebuild/refill cycles stay clean.
inline std::vector<int> merge_lent_experts(const std::vector<int> & fresh_hot,
                                           const std::vector<int> & prev_hot,
                                           size_t cap = SIZE_MAX) {
    std::vector<int> out;
    out.reserve(std::min(cap, fresh_hot.size() + prev_hot.size()));
    for (const auto * src : {&fresh_hot, &prev_hot}) {
        for (int e : *src) {
            if (out.size() >= cap) return out;
            if (e >= 0 && std::find(out.begin(), out.end(), e) == out.end()) out.push_back(e);
        }
    }
    return out;
}

// A new bank drops another one first when it would leave less than `keep` free. Without another bank it is built anyway:
// a layer cannot run without its bank. keep 0: only a failed allocation drops a bank.
inline bool bank_makes_room(size_t free_bytes, size_t need_bytes, size_t keep, bool has_other) {
    return has_other && keep > 0 && (free_bytes < need_bytes || free_bytes - need_bytes < keep);
}
// Expert slots per layer from free device memory (slots=auto): what is free with no expert bank, less the room the
// context and decode keep, over the bytes one slot takes in every layer; at least 1 (the fit check then reports), at
// most every expert.
// slots=auto builds the warm-up banks at this provisional size and sizes them after every other buffer is in place
constexpr int kAutoStartSlots = 8;
inline int auto_expert_slots(size_t free_bytes, size_t keep_bytes, size_t slot_bytes_all_layers, int experts) {
    if (!slot_bytes_all_layers) return experts;
    if (free_bytes <= keep_bytes) return 1;
    return int(std::clamp<size_t>((free_bytes - keep_bytes) / slot_bytes_all_layers, 1, size_t(experts)));
}

// The same over what each layer's bank costs at every slot count (slots of their own size included). From every expert down:
// just below that a sized bank can cost more than the full one (LayerBankBytes::next).
inline int auto_expert_slots(size_t free_bytes, size_t keep_bytes, const std::vector<LayerBankBytes> & banks, int experts) {
    if (std::none_of(banks.begin(), banks.end(), [](const LayerBankBytes & b) { return b.banked(); })) return experts;
    if (free_bytes <= keep_bytes) return 1;
    for (int n = experts; n > 1; --n) {
        size_t sum = 0;
        for (const auto & b : banks) sum += b.at(n);
        if (sum <= free_bytes - keep_bytes) return n;
    }
    return 1;
}

// Slots to give back so `need` bytes become free: one slot at a time from the layer with the most slots above its floor
// (ties: the lowest layer), until enough is freed or every layer sits at its floor. Several sequences: a request starting
// with less free memory than its K/V needs shrinks the banks first instead of failing (3090 np 12 x 8K ran out of memory
// with 84 MB free; keeping every request's 8K K/V up front instead cost np 8 19 slots per layer and 10 % decode, 11-05).
inline std::vector<int> shrink_caps(std::vector<int> caps, const std::vector<int> & floor, const std::vector<LayerBankBytes> & bank, size_t need) {
    const int64_t want = int64_t(std::min<size_t>(need, INT64_MAX));
    int64_t freed = 0;  // signed: the first slot off a full sized bank can cost bytes
    while (freed < want) {
        int big = -1;
        for (size_t l = 0; l < caps.size(); ++l)
            if (caps[l] > floor[l] && bank[l].banked() && (big < 0 || caps[l] > caps[size_t(big)])) big = int(l);
        if (big < 0) break;
        const int c = caps[size_t(big)]--;
        freed += int64_t(bank[size_t(big)].at(c)) - int64_t(bank[size_t(big)].at(c - 1));
    }
    return caps;
}
inline std::vector<int> shrink_caps(std::vector<int> caps, const std::vector<int> & floor, const std::vector<size_t> & slot_bytes, size_t need) {
    return shrink_caps(std::move(caps), floor, uniform_bank_bytes(slot_bytes), need);
}

// Single-sequence water-fill shrink: take slots from the fewest banks (partial banks first, then one bank at a time
// down to its floor) so the remaining layers stay full_bank without a full-model rebuild.
inline std::vector<int> shrink_waterfill_caps(std::vector<int> caps, const std::vector<int> & floor, const std::vector<LayerBankBytes> & bank, size_t need) {
    const int64_t want = int64_t(std::min<size_t>(need, INT64_MAX));
    int64_t freed = 0;
    while (freed < want) {
        int pick = -1;
        for (size_t l = 0; l < caps.size(); ++l) {
            if (caps[l] <= floor[l] || !bank[l].banked()) continue;
            if (pick < 0 || caps[l] < caps[size_t(pick)]) pick = int(l);
        }
        if (pick < 0) break;
        const auto & b = bank[size_t(pick)];
        int & c = caps[size_t(pick)];
        const int64_t before = int64_t(b.at(c));
        do --c; while (c > floor[size_t(pick)] && freed + before - int64_t(b.at(c)) < want);
        freed += before - int64_t(b.at(c));
    }
    return caps;
}
inline std::vector<int> shrink_waterfill_caps(std::vector<int> caps, const std::vector<int> & floor, const std::vector<size_t> & slot_bytes, size_t need) {
    return shrink_waterfill_caps(std::move(caps), floor, uniform_bank_bytes(slot_bytes), need);
}

// Per-layer caps written for one model (TQFN_LAYER_SLOTS, or a "<experts>.slots" file next to the packed experts: one line
// of comma-separated counts, fitted on a routing trace of other prompts). Counts fitted for another slot count are scaled
// to keep the same total. Empty result: no override.
inline std::vector<int> parse_layer_slots(const std::string & text, int slots, int experts) {
    std::vector<int> caps;
    if (text.empty()) return caps;
    size_t at = 0;
    while (at <= text.size()) {
        const size_t e = std::min(text.find(',', at), text.size());
        caps.push_back(std::stoi(text.substr(at, e - at)));
        at = e + 1;
    }
    long total = 0;
    for (int c : caps) total += c;
    const long want = long(slots) * long(caps.size());
    if (total != want && total > 0)
        for (int & c : caps) c = std::max(1, std::min(experts, int(std::lround(double(c) * double(want) / double(total)))));
    return caps;
}
// the fitted caps of a model: the environment wins over the file beside its packed experts; empty: neither
inline std::string layer_slots_text(const char * env, const std::string & experts_path) {
    if (const char * v = env ? std::getenv(env) : nullptr; v && *v) return v;
    if (experts_path.empty()) return {};
    std::string line;
    std::ifstream f(experts_path + ".slots");
    return (f && std::getline(f, line)) ? line : std::string();
}

// One layer's expert bank sized from a device byte budget.
struct BankSlotPlan {
    std::vector<int> slots;  // per layer: experts resident in that layer's bank (0: no bank there)
    size_t bytes = 0;        // device bytes the plan takes
    bool fits = true;        // false: the budget does not even hold every layer's floor
};

// Per-layer slots from a byte budget. `slot_bytes[l]` is one slot of layer l in the bank row layout (all three
// projections; 0: that layer has no bank, e.g. a dense FFN). `spread[l]` is how far that layer's routing reaches - the
// experts it touches over the window the plan is for; a layer that spreads over more experts needs more slots, and 0
// means "not measured yet" (treated as equal for every banked layer). Every banked layer starts at `min_slots` (the
// model's top-k: one token's experts must fit) and the rest of the budget goes out one slot at a time to the layer with
// the best marginal value per byte, spread[l] / (slots[l] * slot_bytes[l]): slots end up proportional to
// spread / slot_bytes, so a hot layer gets more slots than a cold one and an expensive layer fewer than a cheap one.
// Stops at the budget, or at `experts` slots in every layer.
inline BankSlotPlan expert_layer_slots(size_t budget_bytes, const std::vector<LayerBankBytes> & bank,
                                       const std::vector<double> & spread, int min_slots, int experts) {
    if (experts <= 0 || min_slots < 0) throw std::invalid_argument("expert_layer_slots: no experts or negative floor");
    if (bank.size() != spread.size()) throw std::invalid_argument("expert_layer_slots: spread per layer expected");
    if (min_slots > experts) throw std::invalid_argument("expert_layer_slots: floor above the expert count");
    BankSlotPlan p;
    p.slots.assign(bank.size(), 0);
    std::vector<char> banked(bank.size(), 0);
    std::vector<size_t> mean(bank.size(), 0);
    for (size_t l = 0; l < bank.size(); ++l) {
        if (!bank[l].banked() || bank[l].slot > budget_bytes) continue;
        banked[l] = 1;
        mean[l] = bank[l].mean(experts);
        if (p.bytes + bank[l].at(min_slots) <= budget_bytes) {
            p.slots[l] = min_slots;
            p.bytes += bank[l].at(min_slots);
        } else
            p.fits = false;
    }
    if (!p.fits) return p;
    for (;;) {
        int best = -1;
        double bv = 0;
        for (size_t l = 0; l < bank.size(); ++l) {
            if (!banked[l] || p.slots[l] >= experts ||
                p.bytes - bank[l].at(p.slots[l]) + bank[l].at(bank[l].next(p.slots[l], experts)) > budget_bytes) continue;
            const double w = spread[l] > 0 ? spread[l] : 1.0;
            const double v = w / (double(p.slots[l]) * double(mean[l]));
            if (best < 0 || v > bv || (v == bv && mean[l] < mean[size_t(best)])) { best = int(l); bv = v; }
        }
        if (best < 0) break;
        int & n = p.slots[size_t(best)];
        const int to = bank[size_t(best)].next(n, experts);
        p.bytes = p.bytes - bank[size_t(best)].at(n) + bank[size_t(best)].at(to);
        n = to;
    }
    return p;
}
inline BankSlotPlan expert_layer_slots(size_t budget_bytes, const std::vector<size_t> & slot_bytes,
                                       const std::vector<double> & spread, int min_slots, int experts) {
    return expert_layer_slots(budget_bytes, uniform_bank_bytes(slot_bytes), spread, min_slots, experts);
}

enum class BorrowMode { Auto, All, Count };

// How many banks a prefill borrows: all of them, a fixed count, or the fewest (least recently used first) that cover
// `release_bytes` of device memory.
inline int banks_to_borrow(size_t release_bytes, const std::vector<size_t> & bank_bytes_lru, BorrowMode mode, int count = 0) {
    const int n = int(bank_bytes_lru.size());
    if (mode == BorrowMode::All) return n;
    if (mode == BorrowMode::Count) return std::clamp(count, 0, n);
    size_t got = 0;
    int k = 0;
    while (got < release_bytes && k < n) got += bank_bytes_lru[size_t(k++)];
    if (got < release_bytes) throw std::runtime_error("prefill plan: " + std::to_string((release_bytes - got) >> 20) + " MB short with every bank released (" + std::to_string(release_bytes >> 20) + " MB to release, " + std::to_string(got >> 20) + " MB of banks)");
    return k;
}

// A plan that does not fit with every bank the mode allows released. `free_bytes`: what was free then, so the caller can
// plan the prompt again for the memory that is there.
struct PlanShort : std::runtime_error {
    PlanShort(const std::string & what, size_t need, size_t free) : std::runtime_error(what), need_bytes(need), free_bytes(free) {}
    size_t need_bytes, free_bytes;
};

// The borrow of one request. The ledger does not touch CUDA: the engine supplies release / refill / free callbacks
// (tests supply a mock). Order enforced: borrow -> trunk -> buffers released -> catch-up -> refill. A refill before
// the buffers are released is the bug of 2026-10-16 (OOM half way through the refill) and throws here.
class BankLedger {
public:
    struct Ops {
        std::function<std::vector<int>()> lru_layers;        // layers with a bank, least recently used first
        std::function<size_t(int)> bank_bytes;               // device bytes of that layer's bank
        std::function<void(int)> release;                    // free the bank
        std::function<bool(int)> refill;                     // true if rebuilt; may throw (out of memory)
        std::function<size_t()> free_bytes;                  // device bytes free now
        // optional, called once when the plan is still short after the banks the mode allows: frees device memory held
        // outside the banks (the engine moves kept conversations' old K/V to host); the plan then reads free_bytes again
        std::function<void(size_t short_bytes)> make_room;
    };
    enum class State { Idle, Borrowed, BuffersReleased, Refilled };

    explicit BankLedger(Ops ops) : ops_(std::move(ops)) {}

    // Missing banks with known layouts stay lent until the refill: their bytes are already included in free memory.
    std::vector<int> borrow(size_t release_bytes, BorrowMode mode, int count = 0, size_t need_bytes = 0,
                            const std::vector<int> & bankless = {}, size_t spare_bytes = 0) {
        if (state_ != State::Idle && state_ != State::Refilled) throw std::logic_error("BankLedger::borrow: previous request not refilled");
        const auto lru = ops_.lru_layers();
        std::vector<size_t> bytes; for (int l : lru) bytes.push_back(ops_.bank_bytes(l));
        // Auto with more to release than every bank holds: borrow them all and let make_room and the check below decide.
        // Throwing here (banks_to_borrow) refused the prompt before the engine could move kept K/V to host (#226).
        size_t all_bytes = 0; for (size_t b : bytes) all_bytes += b;
        const int k = mode == BorrowMode::Auto && release_bytes > all_bytes ? int(lru.size())
                                                                            : banks_to_borrow(release_bytes, bytes, mode, count);
        borrowed_.assign(lru.begin(), lru.begin() + k); borrowed_bytes_ = 0;
        for (int l : borrowed_) { borrowed_bytes_ += ops_.bank_bytes(l); ops_.release(l); }
        // a release frees a little less than the bank's bytes (allocator rounding, pool blocks): when the plan still does
        // not fit, release the next least recently used bank instead of failing a few MB short (GB10: 12789 MB needed,
        // 12785 MB free after 2 banks)
        size_t next = size_t(k);
        // spare_bytes: room above the plan a borrow also leaves (what the plan does not count); never a reason to fail
        while (ops_.free_bytes() < need_bytes + spare_bytes && mode != BorrowMode::Count && next < lru.size()) {
            const int l = lru[next++]; borrowed_.push_back(l); borrowed_bytes_ += ops_.bank_bytes(l); ops_.release(l);
        }
        for (int l : bankless) if (!borrowed(l)) borrowed_.push_back(l);
        // still short (--prefill-borrow 0 or N, or every bank already released): before refusing the prompt, let the
        // engine free what it holds outside the banks. A small card with --prompt-cache on and a finished 66K conversation
        // kept in the other slot refused a 117K prompt 70 MB short ("3918 MB needed, 3848 MB free after releasing 0 banks")
        if (const size_t fr = ops_.free_bytes(); fr < need_bytes && ops_.make_room) ops_.make_room(need_bytes - fr);
        if (const size_t fr = ops_.free_bytes(); fr < need_bytes)
            throw PlanShort("prefill plan: " + std::to_string(need_bytes >> 20) + " MB needed, " + std::to_string(fr >> 20) +
                            " MB free after releasing " + std::to_string(next) + " banks", need_bytes, fr);
        state_ = State::Borrowed;
        return borrowed_;
    }
    // a bank released for this prompt outside the borrow (the kept K/V's growth): refilled with the borrowed ones
    void adopt(int layer) {
        if (state_ != State::Borrowed) throw std::logic_error("BankLedger::adopt: nothing borrowed");
        if (!borrowed(layer)) borrowed_.push_back(layer);
    }
    bool borrowed(int layer) const { return std::find(borrowed_.begin(), borrowed_.end(), layer) != borrowed_.end(); }
    const std::vector<int> & borrowed_layers() const { return borrowed_; }
    size_t borrowed_bytes() const { return borrowed_bytes_; }

    // The engine calls this once the trunk buffers (and the pool's cached blocks) are gone.
    void buffers_released() {
        if (state_ != State::Borrowed) throw std::logic_error("BankLedger::buffers_released: nothing borrowed");
        state_ = State::BuffersReleased;
    }
    // Rebuilds the borrowed banks; returns how many came back this call. With keep_free > 0 it stops before the free
    // memory would drop below keep_free (an overlapped refill beside the MTP catch-up) and leaves the rest for the next
    // call; without it, a refill that runs out of memory stops and the rest refill on their first use in decode.
    int refill(size_t keep_free = 0) {
        if (state_ == State::Idle || borrowed_.empty()) { state_ = State::Refilled; return 0; }
        if (state_ != State::BuffersReleased) throw std::logic_error("BankLedger::refill: prefill buffers still held");
        int done = 0; size_t i = 0;
        for (; i < borrowed_.size(); ++i) {
            const int l = borrowed_[i];
            if (keep_free && ops_.free_bytes() < keep_free + ops_.bank_bytes(l)) break;
            try { if (ops_.refill(l)) ++done; } catch (const std::exception &) { i = borrowed_.size(); break; }
        }
        refilled_ += done;
        if (keep_free && i < borrowed_.size()) { borrowed_.erase(borrowed_.begin(), borrowed_.begin() + long(i)); return done; }
        borrowed_.clear(); borrowed_bytes_ = 0; state_ = State::Refilled;
        return done;
    }
    size_t borrowed_total() const { return borrowed_.size() + refilled_; }  // released this request (refilled or not yet)
    State state() const { return state_; }

private:
    Ops ops_; std::vector<int> borrowed_; size_t borrowed_bytes_ = 0, refilled_ = 0; State state_ = State::Idle;
};

}  // namespace tqllm
