#pragma once

// Online dual-timescale scan-resistant expert cache victim policy (ARC-Heat).
// Pure CPU logic (no CUDA headers) used by MixedExpertCache when adaptive heat is enabled:
// - Short-timescale recency (decay 0.90) + long-timescale frequency (decay 0.998; burst 0.985).
// - Online self-tuning blend weight w_long in [0, 0.95]: rises when frequent experts miss or
//   repeated prefill tails overlap the long working set, drops immediately on topic shift.
// - Scan-resistant prefill protection keeps top (cap - scan_k) blended residents intact while
//   streaming cold prefill lots through scan_k slots.
// - Decode probation keeps top (cap - prob_k) blended residents intact and applies LRU among
//   the probation slots once w_long >= 0.25.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace tqllm {

struct ExpertHeatPolicy {
    static constexpr float kShortDecay = 0.90f;
    static constexpr float kLongDecay = 0.998f;
    static constexpr float kLongBurstDecay = 0.985f;
    static constexpr float kPfLongDecay = 0.95f;
    static constexpr float kPfShiftDecay = 0.50f;
    static constexpr float kPfOverlapThresh = 0.65f;
    static constexpr float kProbLruThresh = 0.25f;
    static constexpr int kProbationSlots = 6;

    // Scale scan and probation windows proportionally to bank capacity (rounded to even so ping-pong
    // half-lots stay symmetric; no upper cap on scan_slots so wide 48/80 GB banks avoid tiny lots).
    static constexpr int scan_slots_for(int cap) noexcept {
        if (cap <= 8) return 0;
        const int s = ((cap / 8) + 1) & ~1;
        return s < 4 ? 4 : s;
    }
    static constexpr int probation_slots_for(int cap) noexcept {
        if (cap <= 8) return 0;
        const int p = cap / 16;
        return p < 2 ? 2 : (p > kProbationSlots ? kProbationSlots : p);
    }

    struct LayerSnapshot {
        std::vector<float> short_h;
        std::vector<float> long_h;
        float w_long = 0.f;
    };

    int layers = 0;
    int experts = 0;
    std::vector<float> short_h;
    std::vector<float> long_h;
    std::vector<float> w_long;
    std::vector<int> pf_tail_cnt;

    void init(int n_layers, int n_experts) {
        if (n_layers <= 0 || n_experts <= 0)
            throw std::invalid_argument("expert heat policy: invalid dimensions");
        layers = n_layers;
        experts = n_experts;
        const size_t n = size_t(layers) * size_t(experts);
        short_h.assign(n, 0.f);
        long_h.assign(n, 0.f);
        w_long.assign(size_t(layers), 0.f);
        pf_tail_cnt.assign(n, 0);
    }

    void reset() {
        std::fill(short_h.begin(), short_h.end(), 0.f);
        std::fill(long_h.begin(), long_h.end(), 0.f);
        std::fill(w_long.begin(), w_long.end(), 0.f);
        std::fill(pf_tail_cnt.begin(), pf_tail_cnt.end(), 0);
    }

    LayerSnapshot save_layer(int layer) const {
        check_layer(layer);
        const size_t base = size_t(layer) * size_t(experts);
        LayerSnapshot s;
        s.short_h.assign(short_h.begin() + ptrdiff_t(base), short_h.begin() + ptrdiff_t(base + size_t(experts)));
        s.long_h.assign(long_h.begin() + ptrdiff_t(base), long_h.begin() + ptrdiff_t(base + size_t(experts)));
        s.w_long = w_long[size_t(layer)];
        return s;
    }

    void restore_layer(int layer, const LayerSnapshot & snap) {
        check_layer(layer);
        if (int(snap.short_h.size()) != experts || int(snap.long_h.size()) != experts)
            throw std::invalid_argument("expert heat policy: snapshot size mismatch");
        const size_t base = size_t(layer) * size_t(experts);
        std::copy(snap.short_h.begin(), snap.short_h.end(), short_h.begin() + ptrdiff_t(base));
        std::copy(snap.long_h.begin(), snap.long_h.end(), long_h.begin() + ptrdiff_t(base));
        w_long[size_t(layer)] = snap.w_long;
    }

    float blended(int layer, int expert) const {
        const float w = w_long[size_t(layer)];
        const size_t k = size_t(layer) * size_t(experts) + size_t(expert);
        return (1.f - w) * short_h[k] + w * long_h[k];
    }

    void decay_layer(int layer, float ds, float dl) {
        const size_t base = size_t(layer) * size_t(experts);
        for (int e = 0; e < experts; ++e) {
            short_h[base + size_t(e)] *= ds;
            long_h[base + size_t(e)] *= dl;
        }
    }

    // Begin one grouped layer-major prefill window: updates w_long from overlap between prompt tail
    // and current long working set, decays the layer once for the window, records per-expert tail
    // credits, and returns projected post-window blended scores for all experts.
    // When apply_credit_now is true (borrowed temporary-bank layers), credits active experts once
    // immediately so temporary-bank lots skip per-lot heat updates.
    std::vector<float> begin_prefill_window(int layer, const std::vector<int> & tail_counts,
                                            const std::vector<int> & total_counts, int cap,
                                            bool apply_credit_now) {
        check_layer(layer);
        if (int(tail_counts.size()) != experts || int(total_counts.size()) != experts || cap <= 0)
            throw std::invalid_argument("expert heat policy: invalid prefill window inputs");
        const size_t base = size_t(layer) * size_t(experts);
        std::vector<int> active;
        active.reserve(size_t(experts));
        bool has_long = false;
        for (int e = 0; e < experts; ++e) {
            if (total_counts[size_t(e)] > 0) active.push_back(e);
            if (long_h[base + size_t(e)] > 0.5f) has_long = true;
        }
        if (has_long && !active.empty()) {
            const size_t k_tail = std::min(active.size(), size_t(cap));
            auto tail_cmp = [&](int a, int b) {
                if (tail_counts[size_t(a)] != tail_counts[size_t(b)])
                    return tail_counts[size_t(a)] > tail_counts[size_t(b)];
                if (total_counts[size_t(a)] != total_counts[size_t(b)])
                    return total_counts[size_t(a)] > total_counts[size_t(b)];
                return a < b;
            };
            std::partial_sort(active.begin(), active.begin() + ptrdiff_t(k_tail), active.end(), tail_cmp);

            const size_t k_long = std::min(size_t(experts), size_t(cap));
            std::vector<int> long_top(static_cast<size_t>(experts));
            std::iota(long_top.begin(), long_top.end(), 0);
            auto long_cmp = [&](int a, int b) {
                const float la = long_h[base + size_t(a)], lb = long_h[base + size_t(b)];
                if (la != lb) return la > lb;
                return a < b;
            };
            std::partial_sort(long_top.begin(), long_top.begin() + ptrdiff_t(k_long), long_top.end(), long_cmp);

            std::vector<uint8_t> in_long(size_t(experts), 0);
            for (size_t i = 0; i < k_long; ++i) in_long[size_t(long_top[i])] = 1;
            int ov_cnt = 0;
            for (size_t i = 0; i < k_tail; ++i) ov_cnt += in_long[size_t(active[i])];
            const float ov = float(ov_cnt) / float(std::max<size_t>(1, k_tail));
            if (ov >= kPfOverlapThresh) {
                w_long[size_t(layer)] = std::min(0.92f, w_long[size_t(layer)] + 0.35f);
                decay_layer(layer, kShortDecay, kPfLongDecay);
            } else {
                w_long[size_t(layer)] = std::max(0.0f, w_long[size_t(layer)] * 0.25f);
                decay_layer(layer, kShortDecay, kPfShiftDecay);
            }
        } else {
            decay_layer(layer, kShortDecay, kPfLongDecay);
        }

        const float w = w_long[size_t(layer)];
        std::vector<float> proj(size_t(experts), 0.f);
        for (int e = 0; e < experts; ++e) {
            const size_t k = base + size_t(e);
            const int tc = total_counts[size_t(e)] > 0 ? std::max(0, tail_counts[size_t(e)]) : 0;
            pf_tail_cnt[k] = tc;
            const float s_p = short_h[k] + float(tc);
            const float l_p = long_h[k] + 0.05f * float(tc);
            proj[size_t(e)] = (1.f - w) * s_p + w * l_p;
            if (apply_credit_now && total_counts[size_t(e)] > 0) {
                short_h[k] = s_p;
                long_h[k] = l_p;
            }
        }
        return proj;
    }

    void mark_top_slots(int layer, const std::vector<int> & slot_ids, const std::vector<uint64_t> & slot_ages,
                        int keep_slots, std::vector<uint8_t> & protected_slots) const {
        protected_slots.assign(slot_ids.size(), 0);
        if (keep_slots <= 0) return;
        struct Occ {
            float score;
            uint64_t age;
            int slot;
        };
        std::vector<Occ> occ;
        occ.reserve(slot_ids.size());
        for (int j = 0; j < int(slot_ids.size()); ++j) {
            const int e = slot_ids[size_t(j)];
            if (e >= 0) occ.push_back({blended(layer, e), slot_ages[size_t(j)], j});
        }
        const size_t keep = std::min(size_t(keep_slots), occ.size());
        auto cmp = [](const Occ & a, const Occ & b) {
            if (a.score != b.score) return a.score > b.score;
            if (a.age != b.age) return a.age > b.age;
            return a.slot < b.slot;
        };
        if (keep < occ.size()) std::partial_sort(occ.begin(), occ.begin() + ptrdiff_t(keep), occ.end(), cmp);
        for (size_t i = 0; i < keep; ++i) protected_slots[size_t(occ[i].slot)] = 1;
    }

    void adapt_w_long(int layer, int cap, const std::vector<int> & missing, int n_tokens = 1) {
        if (missing.empty()) return;
        const size_t base = size_t(layer) * size_t(experts);
        const int nt = std::max(1, n_tokens);
        std::vector<float> vals(long_h.begin() + ptrdiff_t(base),
                                long_h.begin() + ptrdiff_t(base + size_t(experts)));
        const size_t kth = size_t(std::min(std::max(1, cap) - 1, experts - 1));
        std::nth_element(vals.begin(), vals.begin() + ptrdiff_t(kth), vals.end(), std::greater<float>());
        const float thr = std::max(1.5f, vals[kth]);
        const float inv_nt = 1.0f / float(nt);
        for (int e : missing) {
            if (e < 0 || e >= experts) continue;
            if (long_h[base + size_t(e)] > thr)
                w_long[size_t(layer)] = std::min(0.95f, w_long[size_t(layer)] + 0.05f * inv_nt);
            else
                w_long[size_t(layer)] = std::max(0.0f, w_long[size_t(layer)] - 0.04f * inv_nt);
        }
    }

    // Read-only protection setup for deferred speculative verify: protects warm decode residents without
    // mutating w_long or heat until commit_verify_heat() confirms the accepted prefix.
    void prepare_verify_deferred(int layer, int cap, const std::vector<int> & slot_ids,
                                 const std::vector<uint64_t> & slot_ages,
                                 std::vector<uint8_t> & protected_slots, bool & use_prob_lru) const {
        use_prob_lru = false;
        const int eff_prob = probation_slots_for(cap);
        if (eff_prob > 0 && w_long[size_t(layer)] >= kProbLruThresh) {
            mark_top_slots(layer, slot_ids, slot_ages, cap - eff_prob, protected_slots);
            use_prob_lru = true;
        } else {
            protected_slots.assign(slot_ids.size(), 0);
        }
    }

    void prepare_decode(int layer, int cap, const std::vector<int> & slot_ids,
                        const std::vector<uint64_t> & slot_ages, const std::vector<int> & missing,
                        std::vector<uint8_t> & protected_slots, bool & use_prob_lru, int top_k = 6,
                        int n_tokens = 1, bool do_decay = true) {
        use_prob_lru = false;
        const int nt = std::max(1, n_tokens);
        if (!missing.empty()) {
            adapt_w_long(layer, cap, missing, nt);
            const size_t burst = size_t(std::max(2, top_k / 2));
            const float long_dec = (nt == 1 && missing.size() >= burst) ? kLongBurstDecay : kLongDecay;
            if (do_decay) decay_layer(layer, kShortDecay, long_dec);
            const int eff_prob = probation_slots_for(cap);
            if (eff_prob > 0) {
                mark_top_slots(layer, slot_ids, slot_ages, cap - eff_prob, protected_slots);
                use_prob_lru = w_long[size_t(layer)] >= kProbLruThresh;
            } else {
                protected_slots.assign(slot_ids.size(), 0);
            }
        } else {
            protected_slots.clear();
            if (do_decay) decay_layer(layer, kShortDecay, kLongDecay);
        }
    }

    void credit_decode(int layer, const std::vector<int> & needed, float weight = 1.f) {
        const size_t base = size_t(layer) * size_t(experts);
        for (int e : needed) {
            short_h[base + size_t(e)] += weight;
            long_h[base + size_t(e)] += weight;
        }
    }

    void credit_prefill_lot(int layer, const std::vector<int> & needed) {
        const size_t base = size_t(layer) * size_t(experts);
        for (int e : needed) {
            const float tc = float(pf_tail_cnt[base + size_t(e)]);
            short_h[base + size_t(e)] += tc;
            long_h[base + size_t(e)] += 0.05f * tc;
        }
    }

    template <class IsNeeded>
    int pick_victim(int layer, const std::vector<int> & slot_ids, const std::vector<uint64_t> & slot_ages,
                    const std::vector<uint8_t> & dripping, IsNeeded && is_needed,
                    const std::vector<uint8_t> & protected_slots, bool use_prob_lru,
                    bool & skipped_drip, const std::vector<uint8_t> * avoid_slots = nullptr) const {
        const int cap = int(slot_ids.size());
        const int n_pass = avoid_slots ? 3 : 2;
        for (int pass = 0; pass < n_pass; ++pass) {
            const bool skip_avoid = avoid_slots && pass == 0;
            const bool skip_prot = avoid_slots ? (pass < 2) : (pass == 0);
            int target = -1;
            float vt = 0.f;
            for (int j = 0; j < cap; ++j) {
                const int old = slot_ids[size_t(j)];
                if (is_needed(old)) continue;
                if (j < int(dripping.size()) && dripping[size_t(j)]) {
                    skipped_drip = true;
                    continue;
                }
                const bool avoid = skip_avoid && j < int(avoid_slots->size()) && (*avoid_slots)[size_t(j)] != 0;
                if (avoid) continue;
                if (old < 0) return j;
                const bool prot = j < int(protected_slots.size()) && protected_slots[size_t(j)] != 0;
                if (skip_prot && prot) continue;
                if (skip_prot && use_prob_lru) {
                    if (target < 0 || slot_ages[size_t(j)] < slot_ages[size_t(target)]) target = j;
                } else {
                    const float vj = blended(layer, old);
                    if (target < 0 || vj < vt ||
                        (vj == vt && slot_ages[size_t(j)] < slot_ages[size_t(target)])) {
                        target = j;
                        vt = vj;
                    }
                }
            }
            if (target >= 0) return target;
        }
        return -1;
    }

private:
    void check_layer(int layer) const {
        if (layer < 0 || layer >= layers)
            throw std::invalid_argument("expert heat policy: layer out of range");
    }
};

}  // namespace tqllm
