#pragma once
// Expert bank slots of their own size, for a layer whose experts differ in stored width (an EXL3 pack mixes 1.0 to
// 2.5 bpw). A bank whose slots all have the widest expert's size wastes the difference in every slot.
//
// SizedSlots is the one place that decides the sizes: the planner counts a bank's bytes with bytes(), the cache builds the
// bank from table(), and both walk the same rule. CUDA-free (tests/sized_slots.cpp).
//
// The rule for a bank of n slots over E experts, `at_once` = the experts one token can need (the model's top-k):
//   n == E  one slot per expert, of its size: the bank costs what the experts cost.
//   n <  E  the layer's own mix: the experts sorted by size, every E/n-th one names a slot's size, rounded up. The
//           `at_once` largest slots are raised to the widest size of every projection; others grow, each by as
//           little as helps, until any `block` experts fit together.
// Two properties follow:
//   - any `at_once` experts fit together, wherever the others of them already sit: of the `at_once` widest slots at most
//     at_once - 1 are taken, and the widest slot takes any expert. So one token's step can always run.
//   - n distinct experts that fill the bank exist (the ones that named the sizes).
//   - any `block` experts (a verify block: at_once per token) fit in some arrangement of the bank, which place() finds.
// More experts at a time (a prompt lot, a wide verify block) may not fit together: ask place() or together() first and split.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace tqllm {

class SizedSlots {
public:
    using Size = std::array<uint32_t, 3>;  // bytes per projection (gate, up, down); 0: the model has no such matrix
    static constexpr int kFree = -1;

    SizedSlots(std::vector<Size> experts, int at_once, int block = 0) : size_(std::move(experts)), at_once_(at_once) {
        if (size_.empty() || at_once <= 0 || at_once > int(size_.size()))
            throw std::invalid_argument("sized slots: no experts, or more needed at once than there are");
        for (const Size & s : size_)
            for (size_t p = 0; p < 3; ++p) widest_[p] = std::max(widest_[p], s[p]);
        by_size_.resize(size_.size());
        std::iota(by_size_.begin(), by_size_.end(), 0);
        std::stable_sort(by_size_.begin(), by_size_.end(), [&](int a, int b) { return total(of(a)) > total(of(b)); });
        for (const Size & x : size_) {
            const auto it = std::find(kinds_.begin(), kinds_.end(), x);
            kind_of_.push_back(int(it - kinds_.begin()));
            if (it == kinds_.end()) { kinds_.push_back(x); per_kind_.push_back(1); }
            else ++per_kind_[size_t(kind_of_.back())];
        }
        block_ = block > at_once && kinds_.size() <= kMaxKinds ? block : 0;
        if (block > at_once && !block_) at_once_ = std::min(block, int(size_.size()));  // too many sizes: that many widest slots
        bytes_.assign(size_.size() + 1, 0);
        for (int n = 1; n <= experts_count(); ++n)
            for (const Size & x : table(n)) bytes_[size_t(n)] += total(x);
    }
    int experts_count() const { return int(size_.size()); }
    int at_once() const { return at_once_; }
    // any this many experts fit together in a bank of at least as many slots
    int sure() const { return std::max(at_once_, block_); }
    const Size & of(int expert) const { return size_.at(size_t(expert)); }
    const Size & widest() const { return widest_; }
    static size_t total(const Size & s) { return size_t(s[0]) + s[1] + s[2]; }
    static bool fits(const Size & slot, const Size & expert) {
        return expert[0] <= slot[0] && expert[1] <= slot[1] && expert[2] <= slot[2];
    }
    // bytes of a bank of n slots: the sum over table(n)
    size_t bytes(int n) const { return bytes_.at(size_t(n)); }
    // mean stored payload bytes per expert across all experts in this layer
    size_t mean_bytes() const noexcept {
        return size_.empty() ? 0u : std::max<size_t>(1u, bytes_.back() / size_.size());
    }
    // the slots of a bank of n, largest first
    std::vector<Size> table(int n) const {
        if (n < 0 || n > experts_count()) throw std::invalid_argument("sized slots: slot count out of range");
        std::vector<Size> out;
        out.reserve(size_t(n));
        for (int j = 0; j < n; ++j)
            out.push_back(n < experts_count() && j < at_once_ ? widest_ : of(by_size_[size_t(int64_t(j) * experts_count() / n)]));
        if (n > at_once_ && n < experts_count() && block_) make_room(out, std::min(n, block_));
        return out;
    }

    // For together(): of a bank of n slots, how many take at least one size of each set of sizes. Empty: too many sizes.
    std::vector<int> room(int n) const {
        if (kinds_.size() > kMaxKinds) return {};
        std::vector<int> out(size_t(1) << kinds_.size(), 0);
        for (const Size & slot : table(n)) {
            const uint32_t t = takes(slot);
            for (uint32_t set = 1; set < out.size(); ++set) out[set] += (t & set) != 0;
        }
        return out;
    }
    // Whether some arrangement of the bank of room(n) holds all of `ids` (an id twice counts once): as place() finds one, by
    // Hall's condition, at the cost of one pass over the sets of sizes. Asked for every layer of a wide verify block.
    bool together(const std::vector<int> & room, const std::vector<int> & ids) const {
        std::array<int, size_t(1) << kMaxKinds> need{};
        std::vector<uint8_t> seen(size_.size(), 0);
        for (int id : ids) if (!seen.at(size_t(id))) { seen[size_t(id)] = 1; ++need[size_t(1) << kind_of_[size_t(id)]]; }
        for (size_t set = 1; set < room.size(); ++set) {
            if (const size_t rest = set & (set - 1)) need[set] = need[rest] + need[set ^ rest];
            if (need[set] > room[set]) return false;
        }
        return true;
    }

    // A slot for each of `ids` (distinct), kFree where none is left. `at`: where an id sits already (kFree: nowhere); empty:
    // none sits. `closed` (per slot, may be empty): slots that must not be used. An id takes the smallest free slot it fits;
    // when there is none, earlier ids move to make room. So an id stays without a slot only if no arrangement holds it
    // together with every earlier id, and `ids` ordered by importance keeps the most important ones.
    std::vector<int> place(const std::vector<Size> & table, const std::vector<int> & ids, std::vector<int> at = {},
                           const std::vector<uint8_t> & closed = {}) const {
        const int n = int(table.size());
        at.resize(ids.size(), kFree);
        std::vector<int> held(size_t(n), kFree);  // slot -> index in ids
        for (size_t i = 0; i < ids.size(); ++i)
            if (at[i] >= 0) held.at(size_t(at[i])) = int(i);
        std::vector<uint8_t> seen;
        int left = 0;  // open slots nobody holds: at 0 no further id finds one
        for (int j = 0; j < n; ++j) left += held[size_t(j)] == kFree && (closed.empty() || !closed[size_t(j)]);
        const auto open = [&](int j, int i) {
            return (closed.empty() || !closed[size_t(j)]) && fits(table[size_t(j)], of(ids[size_t(i)]));
        };
        const auto settle = [&](auto && self, int i) -> bool {
            for (int j = n - 1; j >= 0; --j)  // smallest first
                if (held[size_t(j)] == kFree && open(j, i)) { held[size_t(j)] = i; at[size_t(i)] = j; return true; }
            for (int j = n - 1; j >= 0; --j) {
                if (seen[size_t(j)] || !open(j, i)) continue;
                seen[size_t(j)] = 1;
                if (!self(self, held[size_t(j)])) continue;
                held[size_t(j)] = i; at[size_t(i)] = j;
                return true;
            }
            return false;
        };
        for (size_t i = 0; i < ids.size() && left; ++i) {
            if (at[i] >= 0) continue;
            seen.assign(size_t(n), 0);
            if (settle(settle, int(i))) --left;
        }
        return at;
    }

private:
    static constexpr size_t kMaxKinds = 10;
    uint32_t takes(const Size & slot) const {  // the sizes a slot takes, one bit each (at most kMaxKinds sizes)
        uint32_t out = 0;
        for (size_t k = 0; k < kinds_.size(); ++k) out |= uint32_t(fits(slot, kinds_[k])) << k;
        return out;
    }
    // Grows slots until any `block` experts find slots together (Hall's condition): the experts of every set of sizes need
    // as many slots as they are, up to `block`, among the slots that take at least one of those sizes. A set that is short
    // gets the slot that grows by the fewest bytes to take one of its sizes.
    void make_room(std::vector<Size> & slots, int block) const {
        const size_t kinds = kinds_.size();
        std::vector<uint32_t> held;  // per slot: the sizes it takes
        for (const Size & slot : slots) held.push_back(takes(slot));
        for (uint32_t set = 1; set < uint32_t(1) << kinds; ++set) {
            int need = 0, have = 0;
            for (size_t k = 0; k < kinds; ++k) if (set >> k & 1) need += per_kind_[k];
            for (uint32_t t : held) have += (t & set) != 0;
            for (need = std::min(need, block); have < need; ++have) {
                size_t best = 0, cost = SIZE_MAX; Size grown{};
                for (size_t j = 0; j < slots.size(); ++j) {
                    if (held[j] & set) continue;
                    for (size_t k = 0; k < kinds; ++k) {
                        if (!(set >> k & 1)) continue;
                        Size x = slots[j]; for (size_t p = 0; p < 3; ++p) x[p] = std::max(x[p], kinds_[k][p]);
                        if (const size_t more = total(x) - total(slots[j]); more < cost) { best = j; cost = more; grown = x; }
                    }
                }
                slots[best] = grown; held[best] = takes(grown);
            }
        }
        std::stable_sort(slots.begin(), slots.end(), [](const Size & a, const Size & b) { return total(a) > total(b); });
    }
    std::vector<Size> size_;
    int at_once_;
    Size widest_{};
    std::vector<int> by_size_;   // experts, largest first
    std::vector<Size> kinds_;    // the distinct sizes
    std::vector<int> per_kind_;  // experts of each
    std::vector<int> kind_of_;   // each expert's
    int block_ = 0;              // experts that fit together in some arrangement; 0: at_once_
    std::vector<size_t> bytes_;  // per slot count
};

// Byte offset and payload size of projection `p` (0=gate, 1=up, 2=down) inside a compact HostExpertTier
// block (or uniform default offset/stride when `sz == nullptr`).
inline void sized_slot_compact_plane(const SizedSlots * sz, int expert, int p,
                                     size_t default_off, size_t default_bytes,
                                     size_t & out_off, size_t & out_bytes) noexcept {
    if (sz) {
        const auto & es = sz->of(expert);
        out_off = (p > 0 ? size_t(es[0]) : 0u) + (p > 1 ? size_t(es[1]) : 0u);
        out_bytes = size_t(es[size_t(p)]);
    } else {
        out_off = default_off;
        out_bytes = default_bytes;
    }
}

}  // namespace tqllm
