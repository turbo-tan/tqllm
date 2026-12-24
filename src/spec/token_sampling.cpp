// Exact whole-vocabulary host sampling (sample_reference and its bit-identical fast paths).
#include "token_sampling.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <type_traits>
#include <vector>

namespace tqllm {
namespace {

constexpr int kHeapMaxK = 512;

struct RankedLogit {
    float v;
    uint32_t id;
};

inline float sanitize_nan(float v) {
    return std::isnan(v) ? -std::numeric_limits<float>::infinity() : v;
}

inline bool logit_better(const RankedLogit & a, const RankedLogit & b) {
    return a.v > b.v || (a.v == b.v && a.id < b.id);
}

inline uint32_t gumbel_argmax_ranked(const RankedLogit * cand, size_t n, double T, uint64_t key) {
    double best = -std::numeric_limits<double>::infinity();
    uint32_t bi = cand[0].id;
    for (size_t i = 0; i < n; ++i) {
        const double v = double(cand[i].v) + T * gumbel(key, cand[i].id);
        if (v > best || (v == best && cand[i].id < bi)) best = v, bi = cand[i].id;
    }
    return bi;
}

// Stack-allocated sparse table of the <= kPresenceLastN penalized token IDs (avoids copying the full logits vector
// and avoids allocating penalty_counts() on every sampled token).
struct PenalizedSet {
    std::array<RankedLogit, kPresenceLastN> entries{};
    uint64_t bloom = 0;
    int count = 0;
    bool any_up = false;

    void init(const float * logits, int rows, const SamplingParams & s, const std::vector<uint32_t> & recent) {
        count = 0;
        bloom = 0;
        any_up = false;
        if (!s.penalized() || rows <= 0 || recent.empty()) return;

        std::array<uint32_t, kPresenceLastN> ids{};
        std::array<int, kPresenceLastN> cnts{};
        int n_ids = 0;
        const size_t r0 = recent.size() > size_t(kPresenceLastN) ? recent.size() - kPresenceLastN : 0;
        const uint32_t urows = uint32_t(rows);
        for (size_t i = r0; i < recent.size(); ++i) {
            const uint32_t id = recent[i];
            if (id >= urows) continue;
            int found = -1;
            for (int j = 0; j < n_ids; ++j) {
                if (ids[size_t(j)] == id) { found = j; break; }
            }
            if (found >= 0) ++cnts[size_t(found)];
            else { ids[size_t(n_ids)] = id; cnts[size_t(n_ids)] = 1; ++n_ids; }
        }
        for (int j = 0; j < n_ids; ++j) {
            const uint32_t id = ids[size_t(j)];
            const float raw = logits[id];
            const float pv = sanitize_nan(penalized_logit(raw, cnts[size_t(j)], s));
            entries[size_t(count++)] = {pv, id};
            bloom |= uint64_t(1) << (id & 63u);
            if (!(pv <= raw)) any_up = true;
        }
    }

    float lookup(uint32_t id, float raw) const {
        if ((bloom >> (id & 63u)) & 1u) {
            for (int j = 0; j < count; ++j)
                if (entries[size_t(j)].id == id) return entries[size_t(j)].v;
        }
        return raw;
    }
};

// Order-preserving descending uint32_t key for non-NaN IEEE-754 binary32 values (-0.0f canonicalized to +0.0f).
inline uint32_t float_desc_key(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if (u == 0x80000000u) u = 0u;  // bitwise canonicalization immune to -fno-signed-zeros
    const uint32_t asc = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    return ~asc;
}

// Exact single-pass min-heap top-k selection for small k (1 <= k <= kHeapMaxK, k < rows).
// Scanning ids 0..rows-1 in ascending order ensures every newly inspected id > every id in the heap, so strict
// value comparison `v > h[0].v` preserves exact lower-id tie-breaking. Stack buffers avoid per-row heap allocs.
uint32_t sample_topk_heap(const float * logits, int rows, int k, const SamplingParams & s,
                          const PenalizedSet & pen, double T, uint64_t key) {
    std::array<RankedLogit, kHeapMaxK> h{};
    for (int i = 0; i < k; ++i) {
        const float raw = logits[i];
        const float v = pen.count ? pen.lookup(uint32_t(i), raw) : raw;
        h[size_t(i)] = {sanitize_nan(v), uint32_t(i)};
    }
    auto sift_down = [&](int idx) {
        while (true) {
            const int l = idx * 2 + 1;
            if (l >= k) break;
            int worst = l;
            if (l + 1 < k && logit_better(h[size_t(worst)], h[size_t(l + 1)])) worst = l + 1;
            if (!logit_better(h[size_t(idx)], h[size_t(worst)])) break;
            std::swap(h[size_t(idx)], h[size_t(worst)]);
            idx = worst;
        }
    };
    for (int i = k / 2 - 1; i >= 0; --i) sift_down(i);

    auto scan = [&](auto has_pen) {
        for (int i = k; i < rows; ++i) {
            const float raw = logits[i];
            if (!(raw > h[0].v)) continue;
            float v = raw;
            if constexpr (decltype(has_pen)::value) {
                v = pen.lookup(uint32_t(i), raw);
                if (!(v > h[0].v)) continue;
            }
            h[0] = {v, uint32_t(i)};
            sift_down(0);
        }
    };
    if (pen.count) scan(std::true_type{});
    else scan(std::false_type{});

    // Upward penalties (e.g. repeat < 1) can lift <= kPresenceLastN rows whose raw logit <= h[0].v.
    if (pen.any_up) {
        for (int j = 0; j < pen.count; ++j) {
            const auto & e = pen.entries[size_t(j)];
            if (e.id < uint32_t(k) || !logit_better(e, h[0])) continue;
            const bool seen = std::any_of(h.begin(), h.begin() + k,
                                          [&](const RankedLogit & x) { return x.id == e.id; });
            if (!seen) { h[0] = e; sift_down(0); }
        }
    }

    std::sort(h.begin(), h.begin() + k, logit_better);
    if (!(T > 0.0)) return h[0].id;
    const double ref = double(h[0].v);
    std::array<double, kHeapMaxK> w{};
    double Z = 0.0;
    for (int i = 0; i < k; ++i) Z += w[size_t(i)] = std::exp((double(h[size_t(i)].v) - ref) / T);
    int n = k;
    double cum = 0.0;
    for (int i = 0; i < k; ++i) {
        cum += w[size_t(i)];
        if (cum >= double(s.top_p) * Z) { n = i + 1; break; }
    }
    return gumbel_argmax_ranked(h.data(), size_t(n), T, key);
}

// Vocabulary scans in blocks of independent lanes: compilers turn these into vector code without relaxed float rules.
constexpr int kScanBlock = 64;

float max_logit(const float * v, int n) {
    constexpr int kLanes = 16;
    float m[kLanes];
    std::fill(m, m + kLanes, -std::numeric_limits<float>::infinity());
    int i = 0;
    for (; i + kLanes <= n; i += kLanes)
        for (int j = 0; j < kLanes; ++j) m[j] = v[i + j] > m[j] ? v[i + j] : m[j];
    for (; i < n; ++i) m[0] = v[i] > m[0] ? v[i] : m[0];
    return *std::max_element(m, m + kLanes);
}

bool any_above(const float * v, float cut) {
    int any = 0;
    for (int j = 0; j < kScanBlock; ++j) any |= v[j] > cut;
    return any != 0;
}

// Exact 2-pass 3-zone bounded nucleus filter for large vocabularies with top_k == 0 (or >= rows) and 0 < top_p < 1:
//   Zone A (v > ref - 9*T):  collected in full (up to kMaxHi) and sorted descending (exact prefix of ord).
//   Zone B (ref - 20*T < v <= ref - 9*T): bucketed into 44 width-0.25 bins for rigorous tail-mass bounds.
//   Zone C (v <= ref - 20*T): skipped in Pass 2; bounded by n_far * exp((mid_cut - ref) / T).
// Decides only when the certified [Z_lo, Z_ub] IEEE-754 interval pins the exact same nucleus cutoff `n`, guaranteeing
// bit-identical output to a full descending sort; returns false otherwise so the caller falls back cleanly.
bool sample_nucleus_bounded_impl(const float * logits, int rows, const SamplingParams & s,
                                 const PenalizedSet & pen, double T, uint64_t key, uint32_t & out_tok,
                                 int * pass_used) {
    // Pass 1: find exact maximum penalized logit `ref_f` (pure max scan auto-vectorizes cleanly).
    const float raw_max = max_logit(logits, rows);
    float ref_f = raw_max;
    if (pen.count > 0) {
        bool max_pen = false;
        float pen_max = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < pen.count; ++j) {
            const auto & e = pen.entries[size_t(j)];
            if (e.v > pen_max) pen_max = e.v;
            if (logits[e.id] == raw_max) max_pen = true;
        }
        if (!max_pen || pen_max >= raw_max) {
            if (pen_max > ref_f) ref_f = pen_max;
        } else {
            ref_f = pen_max;
            for (int i = 0; i < rows; ++i) {
                const float raw = logits[i];
                if (raw > ref_f) {
                    const float v = pen.lookup(uint32_t(i), raw);
                    if (v > ref_f) ref_f = v;
                }
            }
        }
    }
    if (!std::isfinite(ref_f)) return false;

    constexpr int kMidBins = 44;
    constexpr double kHiD = 9.0;
    constexpr double kMidD = 20.0;
    constexpr double kMidStep = (kMidD - kHiD) / double(kMidBins);  // 0.25
    constexpr int kMaxHi = 4096;
    const double ref = double(ref_f);
    const double scale_d = (1.0 / T) / kMidStep;
    const double hi_d = ref - kHiD * T;
    const double mid_d = ref - kMidD * T;
    const double fmax = double(std::numeric_limits<float>::max());
    // Validate double bounds BEFORE narrowing to float (prevents C++ float-cast-overflow UB).
    if (!std::isfinite(scale_d) || scale_d < 1e-20 || scale_d > 1e20 ||
        !std::isfinite(hi_d) || !std::isfinite(mid_d) ||
        std::fabs(hi_d) > fmax || std::fabs(mid_d) > fmax) {
        return false;
    }
    const float hi_cut = float(hi_d);
    const float mid_cut = float(mid_d);
    const float mid_scale = float(scale_d);
    if (!std::isfinite(hi_cut - mid_cut) || !(mid_cut < hi_cut && hi_cut < ref_f)) return false;

    // Pass 2: collect Zone A into `hi` and histogram Zone B into `mid_hist`; skip Zone C.
    std::array<int, kMidBins> mid_hist{};
    std::vector<RankedLogit> hi;
    hi.reserve(128);
    int n_mid = 0;
    auto classify = [&](float v, uint32_t id) -> bool {
        if (v > hi_cut) {
            if (int(hi.size()) >= kMaxHi) return false;
            hi.push_back({v, id});
        } else {
            ++n_mid;
            const float d = (hi_cut - v) * mid_scale;
            const int b = !(d >= 0.0f) ? 0 : (d >= float(kMidBins - 1) ? (kMidBins - 1) : int(d));
            ++mid_hist[size_t(b)];
        }
        return true;
    };
    auto scan = [&](auto has_pen) -> bool {
        for (int i = 0; i < rows; ++i) {
            if (i % kScanBlock == 0) {  // almost every block has no candidate
                while (i + kScanBlock <= rows && !any_above(logits + i, mid_cut)) i += kScanBlock;
                if (i >= rows) break;
            }
            const float raw = logits[i];
            if (!(raw > mid_cut)) continue;
            float v = raw;
            if constexpr (decltype(has_pen)::value) {
                v = pen.lookup(uint32_t(i), raw);
                if (!(v > mid_cut)) continue;
            }
            if (!classify(v, uint32_t(i))) return false;
        }
        return true;
    };
    if (!(pen.count ? scan(std::true_type{}) : scan(std::false_type{}))) return false;
    if (pen.any_up) {
        for (int j = 0; j < pen.count; ++j) {
            const auto & e = pen.entries[size_t(j)];
            if (!(logits[e.id] > mid_cut) && e.v > mid_cut && !classify(e.v, e.id)) return false;
        }
    }
    if (hi.empty()) return false;

    std::sort(hi.begin(), hi.end(), logit_better);
    const int nh = int(hi.size());
    std::vector<double> w(static_cast<size_t>(nh));
    double Z_hi = 0.0;
    for (int i = 0; i < nh; ++i) Z_hi += w[size_t(i)] = std::exp((double(hi[size_t(i)].v) - ref) / T);

    const int n_far = rows - nh - n_mid;
    const int n_tail = rows - nh;
    const double far_ub_w = std::exp((double(mid_cut) - ref) / T);
    const double hi_ub_w = std::exp((double(hi_cut) - ref) / T);
    const double base_d = (ref - double(hi_cut)) / T;
    double tail_lo = 0.0;
    double tail_hi = double(n_far) * far_ub_w;
    if (n_mid > 0) {
        // 1e-3 normalized-distance slack absorbs float32 bin rounding (<= 2e-6) with >400x safety margin.
        for (int b = 0; b < kMidBins; ++b) {
            const int c = mid_hist[size_t(b)];
            if (!c) continue;
            const double ub_w = (b == 0) ? hi_ub_w : std::exp(-std::max(0.0, base_d + double(b) * kMidStep - 1e-3));
            const double lb_w = (b + 1 < kMidBins) ? std::exp(-(base_d + double(b + 1) * kMidStep + 1e-3)) : far_ub_w;
            tail_hi += double(c) * ub_w;
            tail_lo += double(c) * lb_w;
        }
    }

    const double eps = std::numeric_limits<double>::epsilon();
    const double tp = double(s.top_p);
    const double r_margin = 1.0 + double(n_tail + 4) * eps;
    auto try_cut = [&](double Z_lo, double Z_ub) -> int {
        auto first_reach = [&](double Z) -> int {
            const double target = tp * Z;
            double cum = 0.0;
            for (int i = 0; i < nh; ++i) {
                cum += w[size_t(i)];
                if (cum >= target) return i + 1;
            }
            return 0;
        };
        const int n_lo = first_reach(Z_lo);
        const int n_hi = first_reach(Z_ub);
        return (n_lo > 0 && n_lo == n_hi) ? n_lo : 0;
    };

    int used = 1;
    int n_exact = try_cut(std::max(Z_hi, (Z_hi + tail_lo) / r_margin), (Z_hi + tail_hi) * r_margin);
    // If Zone A already covers top_p but the histogram interval straddled a token boundary, refine Zone B's
    // exact mass in one scan (still skipping Zone C and without sorting the tail).
    if (n_exact == 0 && n_mid > 0 && Z_hi >= tp * (Z_hi + tail_hi) * r_margin) {
        double Z_mid_ex = 0.0;
        auto scan_mid = [&](auto has_pen) {
            for (int i = 0; i < rows; ++i) {
                const float raw = logits[i];
                if (!(raw > mid_cut)) continue;
                float v = raw;
                if constexpr (decltype(has_pen)::value) {
                    v = pen.lookup(uint32_t(i), raw);
                    if (!(v > mid_cut)) continue;
                }
                if (!(v > hi_cut)) Z_mid_ex += std::exp((double(v) - ref) / T);
            }
        };
        if (pen.count) scan_mid(std::true_type{});
        else scan_mid(std::false_type{});
        if (pen.any_up) {
            for (int j = 0; j < pen.count; ++j) {
                const auto & e = pen.entries[size_t(j)];
                if (!(logits[e.id] > mid_cut) && e.v > mid_cut && !(e.v > hi_cut))
                    Z_mid_ex += std::exp((double(e.v) - ref) / T);
            }
        }
        const double h_err = 1.0 + (2.0 * double(rows) + 8.0) * eps;
        n_exact = try_cut(std::max(Z_hi, (Z_hi + Z_mid_ex) / h_err),
                          (Z_hi + Z_mid_ex + double(n_far) * far_ub_w) * h_err);
        used = 2;
    }
    if (n_exact <= 0) return false;
    if (pass_used) *pass_used = used;
    out_tok = gumbel_argmax_ranked(hi.data(), size_t(n_exact), T, key);
    return true;
}

}  // namespace

namespace sampling_detail {

void radix_sort_desc(const float * pl, int rows, uint32_t * ord) {
    struct RadixItem {
        uint32_t key;
        uint32_t id;
    };
    std::vector<RadixItem> a(static_cast<size_t>(rows));
    std::vector<RadixItem> b(static_cast<size_t>(rows));
    std::array<uint32_t, 2048> c0{}, c1{};
    std::array<uint32_t, 1024> c2{};
    for (int i = 0; i < rows; ++i) {
        const uint32_t dk = float_desc_key(pl[i]);
        a[size_t(i)] = {dk, uint32_t(i)};
        ++c0[dk & 2047u];
        ++c1[(dk >> 11) & 2047u];
        ++c2[dk >> 22];
    }
    uint32_t s0 = 0, s1 = 0, s2 = 0;
    for (int i = 0; i < 2048; ++i) { const uint32_t t = c0[size_t(i)]; c0[size_t(i)] = s0; s0 += t; }
    for (int i = 0; i < 2048; ++i) { const uint32_t t = c1[size_t(i)]; c1[size_t(i)] = s1; s1 += t; }
    for (int i = 0; i < 1024; ++i) { const uint32_t t = c2[size_t(i)]; c2[size_t(i)] = s2; s2 += t; }
    for (int i = 0; i < rows; ++i) b[c0[a[size_t(i)].key & 2047u]++] = a[size_t(i)];
    for (int i = 0; i < rows; ++i) a[c1[(b[size_t(i)].key >> 11) & 2047u]++] = b[size_t(i)];
    for (int i = 0; i < rows; ++i) ord[c2[a[size_t(i)].key >> 22]++] = a[size_t(i)].id;
}

bool sample_nucleus_bounded(const float * logits, int rows, const SamplingParams & s,
                            const std::vector<uint32_t> & recent, uint64_t key, uint32_t & out_tok,
                            int * pass_used) {
    const double T = double(s.temperature);
    if (rows < 256 || rows >= (1 << 24) || !(T > 0.0) || !std::isfinite(T) || !(s.top_p > 0.0f && s.top_p < 1.0f))
        return false;
    PenalizedSet pen;
    pen.init(logits, rows, s, recent);
    return sample_nucleus_bounded_impl(logits, rows, s, pen, T, key, out_tok, pass_used);
}

}  // namespace sampling_detail

uint32_t sample_reference(const float * logits, int rows, const SamplingParams & s, const std::vector<uint32_t> & recent,
                          uint64_t key) {
    if (rows <= 0) return 0u;
    const double T = double(s.temperature);
    PenalizedSet pen;
    pen.init(logits, rows, s, recent);

    if (full_vocab_draw(s, rows)) {
        double best = -std::numeric_limits<double>::infinity();
        uint32_t bi = 0u;
        auto scan = [&](auto has_pen) {
            for (int i = 0; i < rows; ++i) {
                const float raw = logits[i];
                const float pv = decltype(has_pen)::value ? pen.lookup(uint32_t(i), raw) : raw;
                const double v = double(pv) + T * gumbel(key, uint32_t(i));
                if (v > best || (v == best && uint32_t(i) < bi)) best = v, bi = uint32_t(i);
            }
        };
        if (pen.count) scan(std::true_type{});
        else scan(std::false_type{});
        return bi;
    }

    const int k = s.top_k > 0 ? std::min(s.top_k, rows) : rows;
    if (k < rows && k <= kHeapMaxK) {
        return sample_topk_heap(logits, rows, k, s, pen, T, key);
    }
    if (k == rows && rows >= 256 && rows < (1 << 24) &&
        T > 0.0 && std::isfinite(T) && s.top_p > 0.0f && s.top_p < 1.0f) {
        uint32_t tok = 0u;
        if (sample_nucleus_bounded_impl(logits, rows, s, pen, T, key, tok, nullptr)) return tok;
    }

    // Exact fallback (handles flat / high-entropy tails, large top_k, and extreme parameters).
    // Sanitize any unmasked NaNs to -inf so ordering is always a strict weak order (zero UB).
    std::vector<float> pl(static_cast<size_t>(rows));
    for (int i = 0; i < rows; ++i) pl[size_t(i)] = sanitize_nan(logits[i]);
    for (int j = 0; j < pen.count; ++j) pl[pen.entries[size_t(j)].id] = pen.entries[size_t(j)].v;

    std::vector<uint32_t> ord(static_cast<size_t>(rows));
    constexpr bool kIeeeFloat = (sizeof(float) == sizeof(uint32_t) && std::numeric_limits<float>::is_iec559);
    if (kIeeeFloat && k == rows && rows >= 512) {
        sampling_detail::radix_sort_desc(pl.data(), rows, ord.data());
    } else {
        std::iota(ord.begin(), ord.end(), 0u);
        auto cmp = [&](uint32_t a, uint32_t b) { return pl[a] > pl[b] || (pl[a] == pl[b] && a < b); };
        if (k < rows) std::nth_element(ord.begin(), ord.begin() + k, ord.end(), cmp);
        std::sort(ord.begin(), ord.begin() + k, cmp);
    }
    if (!(T > 0.0)) return ord[0];
    const double ref = pl[ord[0]];
    std::vector<double> w(static_cast<size_t>(k));
    double Z = 0.0;
    for (int i = 0; i < k; ++i) Z += w[size_t(i)] = std::exp((double(pl[ord[size_t(i)]]) - ref) / T);
    int n = k;
    double cum = 0.0;
    for (int i = 0; i < k; ++i) {
        cum += w[size_t(i)];
        if (cum >= double(s.top_p) * Z) { n = i + 1; break; }
    }
    double best = -std::numeric_limits<double>::infinity();
    uint32_t bi = ord[0];
    for (int i = 0; i < n; ++i) {
        const uint32_t id = ord[size_t(i)];
        const double v = double(pl[id]) + T * gumbel(key, id);
        if (v > best || (v == best && id < bi)) best = v, bi = id;
    }
    return bi;
}

}  // namespace tqllm
