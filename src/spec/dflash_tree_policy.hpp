#pragma once
// Per-step verify-size planner for DFlash2 speculative trees (host only, CUDA-free).
//
// Calibrated DFlash2 lattice logits (softmax at kDflashTreeCalInvTemp = 0.65) match empirical conditional
// acceptance rates across prose, code, math, and reasoning. Given the drafted tree's cumulative path
// probabilities (sorted best-first) and optional tile-crossing greedy chain probabilities, Dflash2TreePolicy
// picks the verify size n from a compact bucket set {4, 6, 8, 12, 16} (keeping CUDA graph captures bounded)
// that maximizes expected accepted tokens per measured millisecond on the current device and context length.
// Both greedy and sampled (draw_keyed) target outputs are mathematically invariant to the chosen draft tree.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <vector>

namespace tqllm {

inline constexpr float kDflashTreeCalInvTemp = 0.65f;
inline constexpr int kDflashTreeMinTileRem = 4;
inline constexpr std::array<int, 5> kDflashTreeBuckets = {4, 6, 8, 12, 16};

struct Dflash2TreeDecision {
    int n = 1;
    // true: read nodes [0..n) from the drafted tree arrays; false: read from the tile-crossing chain array.
    bool use_tree = true;
};

class Dflash2TreePolicy {
public:
    static constexpr int kMaxN = 16;

    static bool prefix_is_chain(const int * par, const int * dep, int n) {
        if (!par || !dep || n <= 1) return true;
        for (int i = 1; i < n; ++i) {
            if (par[i] != i - 1 || dep[i] != i) return false;
        }
        return true;
    }

    void begin(int context = 0) {
        bool any_served = false;
        Served snap{};
        snap.context = req_.context;
        for (int i = 1; i <= kMaxN; ++i) {
            if (req_.time[i].n > 0.0) {
                snap.ms[i] = req_.time[i].mean();
                any_served = true;
            }
        }
        if (any_served) {
            if (served_.size() >= kMaxServed) served_.erase(served_.begin());
            served_.push_back(snap);
        }
        req_ = {};
        req_.context = context;
        prior_ = {};
        const long max_d = std::max(4096L, std::abs(long(context)) / 2L);
        for (int i = 1; i <= kMaxN; ++i) {
            long best_d = -1;
            for (const auto & s : served_) {
                if (!(s.ms[i] > 0.0)) continue;
                const long d = std::abs(long(s.context) - long(context));
                if (d > max_d) continue;
                if (best_d < 0 || d <= best_d) {
                    best_d = d;
                    prior_[i] = Mean{1.0, s.ms[i]};
                }
            }
        }
    }

    bool has_time(int n) const {
        return n >= 1 && n <= kMaxN && (req_.time[n].n + prior_[n].n) > 0.0;
    }

    double estimate_ms(int n) const {
        n = std::clamp(n, 1, kMaxN);
        double t = mean_time(n);
        if (t <= 0.0) {
            auto anchor = [&](int hi, int lo) -> double {
                for (int k = hi; k >= lo; --k) {
                    if (const double mk = mean_time(k); mk > 0.0) {
                        return mk * (1.0 + 0.015 * double(hi - k));
                    }
                }
                return 0.0;
            };
            double t8 = anchor(8, 2);
            double t16 = anchor(16, 9);
            double t4 = mean_time(4);
            if (t8 <= 0.0 && t16 > 0.0) t8 = t16 * 0.80;
            if (t16 <= 0.0 && t8 > 0.0) t16 = t8 * 1.25;
            if (t8 <= 0.0) {
                t8 = 28.0;
                t16 = 35.0;
            }
            if (t4 <= 0.0) t4 = t8 * 0.95;
            if (n <= 8) {
                t = std::max(0.5 * t8, t4 + (t8 - t4) * double(n - 4) / 4.0);
            } else {
                const double t9 = t8 + (t16 - t8) * 0.40;
                t = std::max(t8, t9 + (t16 - t9) * double(n - 9) / 7.0);
            }
        }
        return std::max(0.1, t);
    }

    static int draft_budget_for(int max_drafts, bool explicit_cap = false) {
        max_drafts = std::clamp(max_drafts, 0, kMaxN - 1);
        if (max_drafts <= 0 || explicit_cap) return max_drafts;
        const int max_n = max_drafts + 1;
        return (max_n < kDflashTreeBuckets[0]) ? max_drafts : (largest_bucket_le(max_n) - 1);
    }

    // Choose verify size n and candidate source (tree vs tile-crossing chain) for the current step.
    Dflash2TreeDecision choose(const float * tree_prob, int tree_n,
                               const float * chain_prob, int chain_n,
                               int tile_rem, int max_n, bool explicit_cap = false) const {
        max_n = std::clamp(max_n, 1, kMaxN);
        const int max_tree_n = std::min({tree_n, tile_rem, max_n});
        const int max_chain_n = (chain_prob && chain_n >= 2) ? std::min(chain_n, max_n) : 0;

        if (max_tree_n < 2 && max_chain_n < 2) return {1, false};

        // Cold-start probe: when both wide (> 8) and narrow (<= 8) regimes are available,
        // measure one wide and one narrow bucket once to learn the device's NCOL=8 cliff.
        if (max_tree_n >= 2) {
            const int hi_probe = explicit_cap ? max_n : largest_bucket_le(max_n);
            const int lo_probe = largest_bucket_le(std::min(8, max_n));
            if (hi_probe > 8 && hi_probe > lo_probe) {
                if (hi_probe <= max_tree_n && !has_time(hi_probe)) return {hi_probe, true};
                if (lo_probe >= 2 && lo_probe <= max_tree_n && !has_time(lo_probe)) return {lo_probe, true};
            }
        }

        Dflash2TreeDecision best{1, false};
        double best_rate = -1.0;
        auto consider = [&](int cn, const double * exp_acc, bool is_tree_src) {
            const double rate = exp_acc[cn] / estimate_ms(cn);
            if (rate > best_rate) {
                best_rate = rate;
                best = {cn, is_tree_src};
            }
        };
        auto eval_candidates = [&](const float * prob, int limit_n, bool is_tree_src, bool allow_cap) {
            double exp_acc[kMaxN + 1]{};
            expected_accepted(prob, limit_n, exp_acc);
            bool tried_any = false;
            for (int cn : kDflashTreeBuckets) {
                if (cn <= limit_n) {
                    consider(cn, exp_acc, is_tree_src);
                    tried_any = true;
                }
            }
            if (!tried_any || allow_cap) {
                consider(limit_n, exp_acc, is_tree_src);
            }
        };

        if (max_tree_n >= 2) {
            eval_candidates(tree_prob, max_tree_n, true, explicit_cap && max_tree_n == max_n);
        }

        // Compare tile-crossing chains when the BN=32 attention tile truncates the tree below max_n.
        if (max_chain_n >= 2 && (max_tree_n < 2 || tile_rem < max_n)) {
            eval_candidates(chain_prob, max_chain_n, false, explicit_cap && max_chain_n == max_n);
        }
        return best;
    }

    // Adaptive draft budget (n_head) for the next tree step. After a streak of low-tail chosen_n < kMaxN
    // selections (n <= 12) on a device where both n=8 and n=16 timings are known and draft_b=7 meets the
    // latency-gain guard (narrow_gain_ok()), trims drafting from 15 to 7 (saving head_topk and lattice work
    // on unseen prose) while re-opening the full budget on the next step whenever the 8th node's probability
    // recovers, narrow_gain_ok() fails, or every kNarrowProbeSteps steps.
    int preferred_draft_budget(int max_drafts, bool explicit_cap = false) const {
        const int full_b = draft_budget_for(max_drafts, explicit_cap);
        if (explicit_cap || full_b < kMaxN - 1) return full_b;
        if (req_.narrow_hold && has_time(8) && has_time(16) && narrow_gain_ok()) return 7;
        return full_b;
    }

    // Call only on steady-state tree steps (after dec.n >= 2, verify graph replay, and record_narrow() when
    // trimmed; before record()).
    void note_draft_result(int draft_b, const float * tree_prob, int tree_n, int chosen_n,
                           int max_drafts, bool explicit_cap = false, bool eligible_wide = true) {
        if (explicit_cap || draft_budget_for(max_drafts, false) < kMaxN - 1) return;
        if (!(has_time(8) && has_time(16))) return;
        if (!tree_prob || tree_n < 8) return;
        const float tail_p = tree_prob[7];
        if (!std::isfinite(tail_p)) return;
        if (draft_b <= 7) {
            const bool recovered = (tail_p >= kNarrowTailThresh);
            if (recovered || !narrow_gain_ok() || ++req_.narrow_streak >= kNarrowProbeSteps) {
                if (recovered && req_.narrow_hold && req_.wide_ema < 0.5) req_.wide_ema = 0.5;
                req_.narrow_hold = false;
                req_.narrow_streak = 0;
                req_.low_wide_streak = 0;
            }
        } else if (chosen_n < kMaxN && tail_p < kNarrowTailThresh) {
            if (!narrow_gain_ok()) {
                req_.narrow_hold = false;
                req_.narrow_streak = 0;
                req_.low_wide_streak = 0;
            } else if (eligible_wide && ++req_.low_wide_streak >= kNarrowEnterSteps) {
                req_.narrow_hold = true;
                req_.narrow_streak = 0;
                req_.low_wide_streak = 0;
            }
        } else {
            req_.low_wide_streak = 0;
            req_.narrow_hold = false;
        }
    }

    // Fallback chain draft width (want = n - 1) when tile_rem < kDflashTreeMinTileRem skips tree construction.
    int preferred_chain_width(int max_want, bool explicit_cap = false) const {
        max_want = std::clamp(max_want, 0, kMaxN - 1);
        if (max_want <= 0) return 0;
        const int max_n = max_want + 1;
        const int cap_n = (explicit_cap || max_n < kDflashTreeBuckets[0]) ? max_n : largest_bucket_le(max_n);
        if (cap_n <= 8) return cap_n - 1;
        if (req_.narrow_hold && has_time(8) && has_time(16) && narrow_gain_ok()) return 7;
        if (req_.wide_obs >= 2 && req_.wide_ema < 0.35) return 7;
        return cap_n - 1;
    }

    // Record one steady-state trimmed (draft_b <= 7) verify step without touching req_.time[n].
    void record_narrow(int n, double ms) {
        if (n != 8 || !(ms > 0.0) || !std::isfinite(ms)) return;
        const double cur = req_.narrow_time8.mean();
        if (cur > 0.0 && ms > 2.5 * cur) ms = 2.5 * cur;
        req_.narrow_time8.add_decay(ms, 0.92);
    }

    // Record one steady-state verify step. Pass ms <= 0.0 when a CUDA graph warmup/capture occurred.
    void record(int n, double ms, bool eligible_wide) {
        if (n < 2 || n > kMaxN) return;
        if (eligible_wide && has_time(8) && has_time(16)) {
            const double w = (n > 8) ? 1.0 : 0.0;
            req_.wide_ema = (req_.wide_obs == 0) ? w : (0.85 * req_.wide_ema + 0.15 * w);
            ++req_.wide_obs;
        }
        if (!(ms > 0.0) || !std::isfinite(ms)) return;

        // Bound single-step spikes against this request's own established mean (never lock out against a stale prior).
        const double req_cur = req_.time[n].mean();
        if (req_cur > 0.0 && ms > 2.5 * req_cur) ms = 2.5 * req_cur;
        req_.time[n].add_decay(ms, 0.92);
    }

private:
    static constexpr size_t kMaxServed = 32;
    static constexpr float kNarrowTailThresh = 0.14f;
    static constexpr double kNarrowGainRatio = 0.94;
    static constexpr int kNarrowEnterSteps = 3;
    static constexpr int kNarrowProbeSteps = 24;

    struct Mean {
        double n = 0.0, sum = 0.0;
        void add_decay(double v, double decay) { n = n * decay + 1.0; sum = sum * decay + v; }
        double mean() const { return n > 0.0 ? sum / n : 0.0; }
        Mean operator+(const Mean & o) const { return {n + o.n, sum + o.sum}; }
    };

    static void expected_accepted(const float * prob, int n, double * out) {
        out[1] = 1.0;
        for (int i = 1; i < n; ++i) {
            const float p = (prob && std::isfinite(prob[i])) ? std::clamp(prob[i], 0.0f, 1.0f) : 0.0f;
            out[i + 1] = out[i] + double(p);
        }
    }

    static int largest_bucket_le(int cap) {
        int pick = 0;
        for (int b : kDflashTreeBuckets) {
            if (b <= cap) pick = b;
        }
        return pick > 0 ? pick : cap;
    }

    double mean_time(int n) const {
        if (n < 1 || n > kMaxN) return 0.0;
        return (req_.time[n] + prior_[n]).mean();
    }

    bool narrow_gain_ok() const {
        if (!(req_.narrow_time8.n > 0.0)) return true;
        // Require >=6% latency saving for draft_b=7 (n=8) vs draft_b=15 (n=12) to offset skipped nodes 8..11
        // on low-tail prose (RTX 3090: ~0.83-0.91; flat GPUs like GB10: ~0.96-0.98). Uses measured mean_time(12)
        // when available, else estimate_ms(12) interpolated between n=8 and n=16.
        return req_.narrow_time8.mean() < kNarrowGainRatio * estimate_ms(12);
    }

    struct Req {
        int context = 0;
        std::array<Mean, kMaxN + 1> time{};
        Mean narrow_time8{};
        double wide_ema = 0.5;
        int wide_obs = 0;
        bool narrow_hold = false;
        int narrow_streak = 0;
        int low_wide_streak = 0;
    };
    struct Served {
        int context = 0;
        std::array<double, kMaxN + 1> ms{};
    };

    Req req_{};
    std::array<Mean, kMaxN + 1> prior_{};
    std::vector<Served> served_;
};

}  // namespace tqllm
