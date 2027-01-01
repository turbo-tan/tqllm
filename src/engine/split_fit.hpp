#pragma once
// The memory fit of --split layer (one process per GPU, each holding a range of layers). Both ranks load at the same
// context, exchange the memory readings and -fitl settings, and run SplitFit::next on the same records: keep the load,
// load at another context, or give up. A load fits if it leaves at least `margin` free on every rank. If any rank sets
// -fitl off, a failed load at the requested context stops the fit. Otherwise, the context to try next is:
//   - nothing fitted yet: half the context (aligned, not below -fitc);
//   - a fitting context below a failing one: free memory falls linearly with the context, so two readings per rank give
//     its bytes per position and the context that leaves the margin; the smaller over the ranks is loaded next. The two
//     readings come from two fitting loads (one more at half the fitting context when only one exists: the failing load
//     ran out of memory and read nothing) or from a fitting load and a failing one that loaded short of the margin;
//     with two measured failing loads, also the line through them, and the smaller estimate above the fitting context;
//     when the estimate fails too, the midpoint, while more than kBisectSpan contexts apart. On unified memory (GB10) a
//     free reading includes page cache the OS reclaims, which moves between loads: a slope at or below kMinPerPos bytes
//     per position is noise, not KV, and counts as no estimate;
//   - the last fitting context again when a later try failed (the engine was dropped).
// A load that had to give up the MoE experts in host RAM (SplitLoad::dropped_tier) counts as "does not fit" while a shorter
// context, down to -fitc, may keep them: decode from the drive is several times slower than from RAM (#589). When not even
// -fitc keeps them, the same readings are judged again without this rule. -fitl off allows no shorter context: load taken.
// Pure host logic (tests/split_fit.cpp); the loads, the memory readings and the socket are the caller's.
#include "fit_context.hpp"
#include "../core/split_fit_hint.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace tqllm {

struct SplitLoad {         // one rank's result of one load attempt
    bool loaded = false;   // false: out of memory while loading
    uint64_t free_b = 0;   // free device bytes after the load (0 when not loaded)
    uint64_t total_b = 0;  // device memory
    bool fit_lossy = true; // this rank permits a shorter context
    uint64_t dropped_tier = 0;  // host RAM for MoE experts the load gave up to fit (EngineMemory::dropped_tier)
    uint32_t tier_fit_ctx = 0;     // SplitFitHint::tier_fit_ctx (0 = unknown)
    uint32_t no_tier_fit_ctx = 0;  // SplitFitHint::no_tier_fit_ctx (0 = unknown)
};

struct SplitFitStep {
    enum Kind { keep, load, fail } kind = keep;
    uint32_t ctx = 0;      // load: the context to load at; keep: the context of the engine just loaded
};

class SplitFit {
public:
    static constexpr uint32_t kAlign = 1024;
    static constexpr int kMaxLoads = 8;
    SplitFit(uint32_t asked, uint32_t min_ctx, uint64_t margin) : asked_(asked), min_ctx_(std::max<uint32_t>(min_ctx, 1)), margin_(margin) {}

    bool fits(const std::vector<SplitLoad> & ranks) const {
        return std::all_of(ranks.begin(), ranks.end(), [&](const SplitLoad & r) { return r.loaded && r.free_b >= margin_; });
    }

    // after the load at `ctx` on every rank: what both ranks do next
    SplitFitStep next(uint32_t ctx, const std::vector<SplitLoad> & seen) {
        ++loads_;
        seen_.push_back({ctx, seen});
        if (std::any_of(seen.begin(), seen.end(), [](const SplitLoad & r) { return !r.fit_lossy; })) take_dropped_ = true;
        const std::vector<SplitLoad> ranks = judged(seen);
        const bool want_tier = !take_dropped_;
        uint32_t hb = 0;
        const bool has_hb = hint_bound(seen, want_tier, hb);
        if (fits(ranks)) {
            oks_.push_back({ctx, ranks});
            if (ctx >= ok_) { ok_ = ctx; ok_free_ = ranks; }
            if (ctx == ok_ && (ctx >= asked_ || loads_ >= kMaxLoads)) return {SplitFitStep::keep, ctx};
            if (has_hb && loads_ < kMaxLoads && (!bad_ || hb < bad_)) {
                if (hb <= ok_) return ctx == ok_ ? SplitFitStep{SplitFitStep::keep, ctx} : SplitFitStep{SplitFitStep::load, ok_};
                const uint32_t target = std::min(asked_, hb / kAlign * kAlign);
                if (target > ok_ && !already_tried(target)) return {SplitFitStep::load, target};
                if (ctx == ok_) return {SplitFitStep::keep, ctx};
            }
            if (ctx == ok_ && !bad_) return {SplitFitStep::keep, ctx};
            const uint32_t up = loads_ < kMaxLoads ? between() : ok_;
            if (up && up != ok_) return {SplitFitStep::load, up};  // an estimate above ok_, or the measuring probe below it
            return ctx == ok_ ? SplitFitStep{SplitFitStep::keep, ctx} : SplitFitStep{SplitFitStep::load, ok_};
        }
        last_fail_ = seen;
        if (ctx == asked_ && ctx > min_ctx_ &&
            std::any_of(ranks.begin(), ranks.end(), [](const SplitLoad & r) { return !r.fit_lossy; })) {
            refused_ = true;
            return {SplitFitStep::fail, ctx};
        }
        if (!bad_ || ctx < bad_) { bad_ = ctx; bad_free_ = ranks; }
        if (ok_ && ctx <= ok_) {
            oks_.erase(std::remove_if(oks_.begin(), oks_.end(), [&](const Ok & o) { return o.ctx >= ctx; }), oks_.end());
            ok_ = 0;
            ok_free_.clear();
            tried_est_ = 0;
            for (const auto & o : oks_) if (o.ctx >= ok_) { ok_ = o.ctx; ok_free_ = o.ranks; }
        }
        if (std::all_of(ranks.begin(), ranks.end(), [](const SplitLoad & r) { return r.loaded; })) fails_.push_back({ctx, ranks});
        if (ok_) {  // a fitting context is known: try between (or measure below it), or go back to it
            if (has_hb && loads_ < kMaxLoads && hb < ctx && hb < bad_) {
                if (hb <= ok_) return {SplitFitStep::load, ok_};
                const uint32_t target = std::min((bad_ - 1) / kAlign * kAlign, hb / kAlign * kAlign);
                if (target > ok_ && !already_tried(target)) return {SplitFitStep::load, target};
            }
            const uint32_t up = loads_ < kMaxLoads ? between() : ok_;
            return {SplitFitStep::load, up ? up : ok_};
        }
        if (ctx <= min_ctx_) return without_tier(ctx);
        if (has_hb && loads_ < kMaxLoads && hb < ctx) {
            if (hb < min_ctx_) {
                if (!already_tried(min_ctx_)) return {SplitFitStep::load, min_ctx_};
            } else {
                const uint32_t max_below = ctx > kAlign ? std::max(min_ctx_, (ctx - 1) / kAlign * kAlign) : min_ctx_;
                const uint32_t target = std::max(min_ctx_, std::min(max_below, hb / kAlign * kAlign));
                if (target < ctx && !already_tried(target)) return {SplitFitStep::load, target};
            }
        }
        const uint32_t half = std::max(min_ctx_, ctx / 2 / kAlign * kAlign);
        return {SplitFitStep::load, half >= ctx ? min_ctx_ : half};
    }

    // the error when nothing fits even at -fitc, or (-fitl off / --exact strict) the asked context does not fit: what each rank saw
    std::string failure(uint32_t ctx, bool exact_strict = false) const {
        const char * reason = exact_strict ? "--exact strict" : "-fitl off";
        const char * fix = exact_strict ? "use --exact on / --exact off" : "drop -fitl off";
        std::string s = refused_ ? "--split layer: the model does not fit at the asked context " + std::to_string(ctx) +
                                       " per slot, and " + reason + " refuses a shorter one"
                                 : "--split layer: the model does not fit on these GPUs even at context " + std::to_string(ctx) + " (-fitc)";
        for (size_t r = 0; r < last_fail_.size(); ++r) {
            const auto & x = last_fail_[r];
            char buf[200];
            if (!x.loaded) {
                if (x.total_b > 0)
                    std::snprintf(buf, sizeof buf,
                                  "; rank %zu: card has too little free memory (out of memory while loading, %.2f GB free of %.2f GB)",
                                  r, double(x.free_b) / 1e9, double(x.total_b) / 1e9);
                else
                    std::snprintf(buf, sizeof buf,
                                  "; rank %zu: card has too little free memory (out of memory while loading its layers)",
                                  r);
            } else if (x.free_b < margin_)
                std::snprintf(buf, sizeof buf, "; rank %zu: %.2f GB free after loading, needs %.2f GB (-fitt margin)", r,
                              double(x.free_b) / 1e9, double(margin_) / 1e9);
            else
                std::snprintf(buf, sizeof buf, "; rank %zu: fits (%.2f GB free)", r, double(x.free_b) / 1e9);
            s += buf;
        }
        if (refused_) return s + ". Ask for a smaller --context, use --split-at to move layers to the card with room, fewer slots (--np), or " + fix;
        return s + ". Use --split-at to move layers to the card with room, fewer slots (--np), or a smaller model file";
    }
    uint32_t ok() const { return ok_; }
    // the longest context that fitted only without the experts in host RAM and was passed over for ok(); 0: none
    uint32_t passed_over() const {
        uint32_t c = 0;
        if (!take_dropped_) {
            for (const auto & o : seen_) if (o.ctx > ok_ && dropped(o.ranks) && fits(o.ranks)) c = std::max(c, o.ctx);
            if (!c && ok_ && ok_ < asked_) {
                uint32_t nb = 0, tb = 0;
                for (auto it = seen_.rbegin(); it != seen_.rend(); ++it) {
                    if (it->ctx != ok_) continue;
                    if (hint_bound(it->ranks, false, nb) && hint_bound(it->ranks, true, tb) && nb > tb && nb >= ok_ + kAlign) {
                        uint32_t est = std::min(asked_, nb / kAlign * kAlign);
                        for (const auto & f : seen_) {
                            if (f.ctx > ok_ && !fits(f.ranks) && f.ctx <= est)
                                est = f.ctx > kAlign ? (f.ctx - 1) / kAlign * kAlign : 0;
                        }
                        if (est > ok_) c = std::max(c, est);
                    }
                    break;
                }
            }
        }
        return c;
    }

private:
    static constexpr uint32_t kBisectSpan = 4 * kAlign;
    static constexpr double kMinPerPos = 1024;  // bytes per position per rank; real KV is several KB
    struct Ok { uint32_t ctx; std::vector<SplitLoad> ranks; };
    bool already_tried(uint32_t ctx) const {
        return std::any_of(seen_.begin(), seen_.end(), [&](const Ok & o) { return o.ctx == ctx; });
    }
    bool hint_bound(const std::vector<SplitLoad> & ranks, bool with_tier, uint32_t & out) const {
        bool any = false;
        uint32_t mn = UINT32_MAX;
        for (const auto & r : ranks) {
            const uint32_t h = with_tier ? r.tier_fit_ctx : r.no_tier_fit_ctx;
            if (!h) {
                if (!r.loaded || r.free_b < margin_ || (with_tier && r.dropped_tier > 0)) return false;
                continue;
            }
            any = true;
            mn = std::min(mn, h == 1u ? 0u : h);
        }
        if (any) out = mn;
        return any;
    }
    static bool dropped(const std::vector<SplitLoad> & ranks) {
        return std::any_of(ranks.begin(), ranks.end(), [](const SplitLoad & r) { return r.dropped_tier > 0; });
    }
    // A load without the tier counts as failed, and as not measured: its free memory is no reading of the same layout.
    std::vector<SplitLoad> judged(std::vector<SplitLoad> ranks) const {
        if (!take_dropped_ && dropped(ranks))
            for (auto & r : ranks) { r.loaded = false; r.free_b = 0; }
        return ranks;
    }
    // Nothing fits down to -fitc. If a load fitted without the tier, go on from all readings so far with those allowed.
    SplitFitStep without_tier(uint32_t ctx) {
        if (take_dropped_ || std::none_of(seen_.begin(), seen_.end(), [&](const Ok & o) { return dropped(o.ranks) && fits(o.ranks); }))
            return {SplitFitStep::fail, ctx};
        take_dropped_ = true;
        oks_.clear(); fails_.clear();
        ok_ = bad_ = tried_est_ = 0;
        probed_ = false;
        for (const auto & o : seen_) {
            if (fits(o.ranks)) {
                oks_.push_back(o);
                if (o.ctx >= ok_) { ok_ = o.ctx; ok_free_ = o.ranks; }
                continue;
            }
            if (!bad_ || o.ctx < bad_) { bad_ = o.ctx; bad_free_ = o.ranks; }
            if (std::all_of(o.ranks.begin(), o.ranks.end(), [](const SplitLoad & r) { return r.loaded; })) fails_.push_back(o);
        }
        uint32_t to = loads_ < kMaxLoads ? between() : ok_;
        if (loads_ < kMaxLoads && !seen_.empty()) {
            uint32_t nb = 0;
            if (hint_bound(seen_.back().ranks, false, nb)) {
                if (nb <= ok_) to = ok_;
                else if (!bad_ || nb < bad_) {
                    const uint32_t target = std::min(asked_, nb / kAlign * kAlign);
                    if (target > ok_ && !already_tried(target)) to = target;
                }
            }
        }
        return {to == ctx ? SplitFitStep::keep : SplitFitStep::load, to};
    }
    // a context between the largest fitting one and the smallest failing one, or ok_ when none is worth a load
    uint32_t between() const {
        if (!bad_ || bad_ <= ok_) return ok_;
        auto limit = [&](uint32_t lo, const std::vector<SplitLoad> & at_lo, uint32_t hi, const std::vector<SplitLoad> & at_hi, bool up) {
            // per rank: bytes per position from the two readings, then the context that leaves the margin
            uint64_t c = ~0ull;
            for (size_t r = 0; r < at_lo.size() && r < at_hi.size(); ++r) {
                if (!at_lo[r].loaded || !at_hi[r].loaded || at_lo[r].free_b <= at_hi[r].free_b) return uint64_t(0);
                const double per_tok = double(at_lo[r].free_b - at_hi[r].free_b) / double(hi - lo);
                if (per_tok <= kMinPerPos) return uint64_t(0);
                const auto & base = up ? at_hi[r] : at_lo[r];
                const double x = double(up ? hi : lo) + (double(base.free_b) - double(margin_)) / per_tok;  // below the margin: back down
                if (x <= 0) return uint64_t(0);
                c = std::min<uint64_t>(c, uint64_t(x));
            }
            return c == ~0ull ? uint64_t(0) : c / kAlign * kAlign;
        };
        uint64_t est = 0;
        const bool bad_measured = std::all_of(bad_free_.begin(), bad_free_.end(), [](const SplitLoad & r) { return r.loaded; });
        if (bad_measured) {
            est = limit(ok_, ok_free_, bad_, bad_free_, false);
            // the two smallest measured failing loads: readings taken after ok_'s, so a page-cache shift since then does
            // not repeat the same overshoot; the smaller of the two estimates above ok_ is loaded
            const Ok * b2 = nullptr;
            for (const auto & f : fails_) if (f.ctx > bad_ && (!b2 || f.ctx < b2->ctx)) b2 = &f;
            if (b2) {
                const uint64_t e2 = limit(bad_, bad_free_, b2->ctx, b2->ranks, false);
                if (e2 > ok_ && (est <= ok_ || e2 < est)) est = e2;
            }
        }
        else {
            const Ok * lower = nullptr;  // the largest fitting load below ok_
            for (const auto & o : oks_) if (o.ctx < ok_ && (!lower || o.ctx > lower->ctx)) lower = &o;
            if (!lower) {  // one more reading: half the fitting context (it fits; it only measures)
                const uint32_t probe = std::max(min_ctx_, ok_ / 2 / kAlign * kAlign);
                if (probe < ok_ && !probed_) { probed_ = true; return probe; }
            } else est = limit(lower->ctx, lower->ranks, ok_, ok_free_, true);
        }
        if (est >= bad_) est = uint64_t(bad_ - 1) / kAlign * kAlign;
        if (est > ok_ && uint32_t(est) != tried_est_) { tried_est_ = uint32_t(est); return uint32_t(est); }
        if (est && est <= ok_) return ok_;  // two readings put the limit at ok_ (within one block): no further load
        if (bad_ - ok_ <= kBisectSpan) return ok_;
        const uint32_t mid = (ok_ + (bad_ - ok_) / 2) / kAlign * kAlign;
        return mid > ok_ ? mid : ok_;
    }
    std::vector<Ok> seen_;         // every load as reported
    bool take_dropped_ = false;    // loads without the tier are allowed
    std::vector<Ok> oks_, fails_;  // fails_: the failing loads every rank finished (measured)
    mutable bool probed_ = false;
    bool refused_ = false;  // -fitl off refused the asked context
    uint32_t asked_, min_ctx_;
    uint64_t margin_;
    uint32_t ok_ = 0, bad_ = 0;
    mutable uint32_t tried_est_ = 0;
    int loads_ = 0;
    std::vector<SplitLoad> ok_free_, bad_free_, last_fail_;
};

// The end of the fit's line when the context was shortened to keep the experts in host RAM (over: SplitFit::passed_over).
inline std::string kept_tier_note(uint32_t asked, uint32_t over) {
    if (!over) return "";
    return ", so that the experts stay in RAM; " + std::to_string(over) + " fits only without them, several times slower (" +
           (over == asked ? "-fitl off keeps it" : "--context " + std::to_string(over) + " -fitl off") + ", experts read from the drive)";
}
// The one warning when a kept load runs without the experts in host RAM. shortest: --fit tried down to -fitc.
inline std::string dropped_tier_warning(uint64_t dropped, uint32_t ctx, bool shortest) {
    char gib[32];
    std::snprintf(gib, sizeof gib, "%.1f GiB", double(dropped) / double(1ull << 30));
    return "WARN no experts in RAM: at context " + std::to_string(ctx) + " the card has no room for the overhead of the planned " + gib +
           ". Experts outside VRAM are read from the drive, replies can be several times slower. " +
           (shortest ? "No context down to -fitc kept them: lower -fitc, free memory on the card, or set a smaller TQLLM_HOST_TIER"
                     : "Use a smaller --context, free memory on the card, or set a smaller TQLLM_HOST_TIER");
}

}  // namespace tqllm
