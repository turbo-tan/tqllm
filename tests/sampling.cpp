// src/spec/token_sampling.hpp: exact sampling (sample_bounded on screened bounds == sample_reference on all logits), and
// the top-16 helpers against the engines' previous private copies (Qwen35Engine::dist / draw / accept, 10-31): the same
// distributions, the same tokens and the same RNG draws for random top-16 logits, every parameter combination.
#include "spec/token_sampling.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace {
struct OldDist { uint32_t id[16]; double p[16]; int n = 0; };
OldDist old_dist(const float * slg, const uint32_t * id, const tqllm::SamplingParams & samp, const std::vector<uint32_t> & recent) {
    OldDist d;
    int ord[16];
    for (int i = 0; i < 16; ++i) ord[i] = i;
    float lg[16];
    std::copy_n(slg, 16, lg);
    if (samp.presence > 0.f) {
        const size_t r0 = recent.size() > size_t(64) ? recent.size() - 64 : 0;
        for (int i = 0; i < 16; ++i)
            if (std::find(recent.begin() + long(r0), recent.end(), id[i]) != recent.end()) lg[i] -= samp.presence;
    }
    std::sort(ord, ord + 16, [&](int a, int b) { return lg[a] > lg[b]; });
    const int k = samp.top_k > 0 ? std::min(samp.top_k, 16) : 16;
    double sum = 0;
    for (int i = 0; i < k; ++i) {
        d.id[i] = id[ord[i]];
        d.p[i] = std::exp(double(lg[ord[i]] - lg[ord[0]]) / samp.temperature);
        sum += d.p[i];
    }
    double cum = 0;
    d.n = k;
    for (int i = 0; i < k; ++i) {
        cum += d.p[i] / sum;
        if (cum >= samp.top_p) { d.n = i + 1; break; }
    }
    double s2 = 0;
    for (int i = 0; i < d.n; ++i) s2 += d.p[i];
    for (int i = 0; i < d.n; ++i) d.p[i] /= s2;
    return d;
}
uint32_t old_draw(const OldDist & d, std::mt19937_64 & rng, uint32_t exclude = UINT32_MAX) {
    double total = 0;
    for (int i = 0; i < d.n; ++i) total += d.id[i] == exclude ? 0 : d.p[i];
    double u = std::uniform_real_distribution<double>(0, total)(rng);
    for (int i = 0; i < d.n; ++i) {
        if (d.id[i] == exclude) continue;
        if ((u -= d.p[i]) <= 0) return d.id[i];
    }
    for (int i = d.n - 1; i >= 0; --i) if (d.id[i] != exclude) return d.id[i];
    return d.id[0];
}

// Exact sampling: a noisy first pass a = l + e (|e_r| <= b_r) screened like HeadSampler (top-16 by a, then the rows with the
// largest a + b), against sample_reference on the exact logits. sample_bounded must either abstain or give the reference's
// token; with every row known it must always decide.
int exact_sampling_cases(int & cases) {
    int fails = 0;
    std::mt19937 gen(11);
    const int V = 3000;
    const float temps[] = {0.3f, 0.7f, 1.f}, top_ps[] = {1.f, 0.95f, 0.8f, 0.3f};
    const int top_ks[] = {0, 1, 7, 40};
    int decided_first = 0, total = 0;
    for (float t : temps) for (float tp : top_ps) for (int tk : top_ks) for (int pen = 0; pen < 2; ++pen) for (int rep = 0; rep < 12; ++rep) {
        tqllm::SamplingParams s{t, tp, pen ? 0.7f : 0.f, tk};
        if (pen && rep % 2) s.repeat = 1.3f;
        std::normal_distribution<float> nd(0.f, rep % 3 == 0 ? 1.f : 4.f);  // flat and peaked positions
        std::vector<float> l(V), a(V), b(V);
        for (int r = 0; r < V; ++r) {
            l[size_t(r)] = nd(gen);
            b[size_t(r)] = 0.05f + 0.3f * float(gen() % 1000) / 1000.f;
            a[size_t(r)] = l[size_t(r)] + b[size_t(r)] * (2.f * float(gen() % 1001) / 1000.f - 1.f);
        }
        std::vector<uint32_t> recent;
        for (int i = 0; i < 70; ++i) recent.push_back(uint32_t(gen() % 60));  // ids near the top after the boost below
        for (int r = 0; r < 60; ++r) l[size_t(r)] += 3.f, a[size_t(r)] += 3.f;
        const auto pc = tqllm::penalty_counts(s, recent);
        for (int step = 0; step < 3; ++step) {
            const uint64_t key = tqllm::gumbel_key(gen(), uint32_t(step));
            const uint32_t want = tqllm::sample_reference(l.data(), V, s, recent, key);
            const bool full = tqllm::full_vocab_draw(s, V);
            // screened rounds: K rows by U = a + b (round 1: top-16 by a), plus every penalised id
            bool done = false;
            for (int K : {16, 64, 1024, V}) {
                std::vector<uint32_t> ord(V);
                std::iota(ord.begin(), ord.end(), 0u);
                std::vector<double> key_v(V);
                for (int r = 0; r < V; ++r) key_v[size_t(r)] = K == 16 ? a[size_t(r)] : a[size_t(r)] + b[size_t(r)];
                if (full)  // Gumbel screen: rows whose upper score reaches the best lower score
                    for (int r = 0; r < V; ++r) key_v[size_t(r)] = a[size_t(r)] + b[size_t(r)] + t * tqllm::gumbel(key, uint32_t(r));
                std::sort(ord.begin(), ord.end(), [&](uint32_t x, uint32_t y) { return key_v[x] > key_v[y]; });
                std::vector<char> in(V, 0);
                tqllm::ExactRows e;
                e.rows = V;
                int take = std::min(K, V);
                if (full) {
                    double maxl = -1e30;
                    for (int r = 0; r < V; ++r)
                        if (!tqllm::penalty_count(pc, uint32_t(r)))
                            maxl = std::max(maxl, a[size_t(r)] - b[size_t(r)] + t * tqllm::gumbel(key, uint32_t(r)));
                    take = 0;
                    while (take < V && key_v[ord[size_t(take)]] >= maxl) ++take;
                    e.gumbel_closed = true;
                }
                for (int i = 0; i < take; ++i) in[ord[size_t(i)]] = 1;
                for (const auto & p : pc) in[p.first] = 1;
                float ref = -1e30f;
                for (int r = 0; r < V; ++r) if (in[size_t(r)]) e.id.push_back(uint32_t(r)), e.lg.push_back(l[size_t(r)]), ref = std::max(ref, l[size_t(r)]);
                e.z_ref = ref;
                for (int r = 0; r < V; ++r) {
                    if (in[size_t(r)]) continue;
                    e.m_out = std::max(e.m_out, a[size_t(r)] + b[size_t(r)]);
                    e.z_hi += std::exp((double(a[size_t(r)] + b[size_t(r)]) - ref) / t);
                    e.z_lo += std::exp((double(a[size_t(r)] - b[size_t(r)]) - ref) / t);
                }
                uint32_t tok = 0;
                if (tqllm::sample_bounded(e, s, pc, key, tok)) {
                    ++cases;
                    if (tok != want) { ++fails; std::printf("EXACT FAIL: T %.2f top_p %.2f top_k %d pen %d K %d: %u vs %u\n", t, tp, tk, pen, K, tok, want); }
                    decided_first += K == 16;
                    done = true;
                    break;
                }
                if (K == V) break;
            }
            ++total;
            if (!done) { ++fails; std::printf("EXACT FAIL: undecided with every row known (T %.2f top_p %.2f top_k %d)\n", t, tp, tk); }
        }
    }
    std::printf("exact sampling: %d positions, %d decided by the first round\n", total, decided_first);
    // Exhaustive oracle check for fast sample_reference() across all paths:
    // full-vocab draw, small-top_k min-heap, 3-zone bounded nucleus (+ Zone-B refinement), and radix/sort fallback.
    {
        auto brute_sample = [](const float * logits, int rows, const tqllm::SamplingParams & s,
                               const std::vector<uint32_t> & recent, uint64_t key) -> uint32_t {
            std::vector<float> pl(logits, logits + rows);
            for (const auto & [id, cnt] : tqllm::penalty_counts(s, recent))
                if (id < uint32_t(rows)) pl[id] = tqllm::penalized_logit(pl[id], cnt, s);
            std::vector<uint32_t> ord(static_cast<size_t>(rows));
            std::iota(ord.begin(), ord.end(), 0u);
            const double T = s.temperature;
            if (tqllm::full_vocab_draw(s, rows))
                return tqllm::sampling_detail::gumbel_argmax(ord.data(), pl.data(), ord.size(), T, key);
            auto cmp = [&](uint32_t a, uint32_t b) { return pl[a] > pl[b] || (pl[a] == pl[b] && a < b); };
            const int k = s.top_k > 0 ? std::min(s.top_k, rows) : rows;
            std::sort(ord.begin(), ord.end(), cmp);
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
            std::vector<float> plo(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) plo[size_t(i)] = pl[ord[size_t(i)]];
            return tqllm::sampling_detail::gumbel_argmax(ord.data(), plo.data(), size_t(n), T, key);
        };

        // 1) Direct radix_sort_desc check on special IEEE-754 floats (-0/+0, subnormals, +-inf, ties).
        {
            const float inf = std::numeric_limits<float>::infinity();
            const float sub = std::numeric_limits<float>::denorm_min();
            std::vector<float> vals(600, -1.0f);
            for (int i = 0; i < 600; ++i) vals[size_t(i)] = float((i * 19) % 23 - 11) * 0.25f;
            vals[3] = -0.0f; vals[7] = +0.0f; vals[11] = -0.0f; vals[17] = +0.0f;
            vals[19] = sub; vals[23] = -sub; vals[29] = inf; vals[31] = -inf; vals[37] = inf; vals[41] = -inf;
            std::vector<uint32_t> r_ord(vals.size()), s_ord(vals.size());
            tqllm::sampling_detail::radix_sort_desc(vals.data(), int(vals.size()), r_ord.data());
            std::iota(s_ord.begin(), s_ord.end(), 0u);
            std::sort(s_ord.begin(), s_ord.end(), [&](uint32_t a, uint32_t b) {
                return vals[a] > vals[b] || (vals[a] == vals[b] && a < b);
            });
            ++cases;
            if (r_ord != s_ord) { ++fails; std::printf("RADIX SORT FAIL: order mismatch on special floats\n"); }
        }

        // 2) Matrix of adversarial distributions x temperatures x top_p x top_k x penalty modes (incl. repeat < 1).
        std::mt19937 fgen(2025);
        std::normal_distribution<float> fnd(0.0f, 3.0f);
        const float inf = std::numeric_limits<float>::infinity();
        int dist_fails = 0;
        for (int dist = 0; dist < 10; ++dist) {
            const int VV = (dist == 9) ? 128 : 2048;
            std::vector<float> l(static_cast<size_t>(VV));
            if (dist == 0) {
                for (int i = 0; i < VV; ++i) l[size_t(i)] = fnd(fgen);
                l[7] = 22.0f; l[9] = 21.2f; l[100] = 20.5f;  // peaked LLM-like
            } else if (dist == 1) {
                for (int i = 0; i < VV; ++i) l[size_t(i)] = fnd(fgen);
                l[7] = 14.5f; l[9] = 14.0f; l[100] = 13.5f;  // medium entropy (Zone B active)
            } else if (dist == 2) {
                for (int i = 0; i < VV; ++i) l[size_t(i)] = fnd(fgen) * 0.2f;  // ultra flat (high entropy)
            } else if (dist == 3) {
                std::fill(l.begin(), l.end(), -10.0f);
                for (int i = 0; i < 64; ++i) l[size_t((i * 37) % VV)] = 5.0f;
                for (int i = 0; i < 64; ++i) l[size_t((i * 53 + 7) % VV)] = 2.0f;  // exact ties
            } else if (dist == 4) {
                std::fill(l.begin(), l.end(), -inf);
                l[100] = 3.0f; l[200] = 2.0f; l[300] = 2.0f;  // mostly -inf
            } else if (dist == 5) {
                for (int i = 0; i < VV; ++i) l[size_t(i)] = (i & 1) ? -0.0f : +0.0f;  // signed zeros
            } else if (dist == 6) {
                for (int i = 0; i < VV; ++i) l[size_t(i)] = (i < 5) ? 50.0f : -50.0f;  // extreme gap
            } else if (dist == 7) {
                for (int i = 0; i < VV; ++i) l[size_t(i)] = -float(i) * 0.005f;  // smooth ramp
            } else if (dist == 8) {
                std::fill(l.begin(), l.end(), -25.0f);
                l[7] = 10.0f;
                // Bimodal spike + 400 elements in Zone B (d = 10.5) + deep Zone C tail.
                for (int i = 10; i < 410; ++i) l[size_t(i)] = -0.5f;
                l[9] = 10.0f - 1.5f;
            } else {
                for (int i = 0; i < VV; ++i) l[size_t(i)] = fnd(fgen);  // small vocab (< 256)
                l[7] = 15.0f;
            }
            const std::vector<uint32_t> rec = {0, 1, 7, 9, 7, 100, 200, 300};
            for (float T : {0.01f, 0.7f, 1.0f, 3.0f}) {
                for (float tp : {0.01f, 0.5f, 0.95f, 0.999f, 1.0f}) {
                    for (int tk : {0, 1, 5, 40, 256, 600}) {
                        for (int pen : {0, 1, 2}) {
                            tqllm::SamplingParams s{T, tp, 0.0f, tk};
                            if (pen == 1) { s.presence = 0.7f; s.repeat = 1.4f; s.frequency = 0.25f; }
                            if (pen == 2) { s.repeat = 0.6f; }  // pushes positive logits UP (any_up path)
                            const uint64_t key = tqllm::gumbel_key(uint64_t(cases + 1), uint32_t(dist));
                            const uint32_t got = tqllm::sample_reference(l.data(), VV, s, rec, key);
                            const uint32_t want = brute_sample(l.data(), VV, s, rec, key);
                            ++cases;
                            if (got != want) {
                                ++fails;
                                if (++dist_fails <= 8)
                                    std::printf("FAST REF FAIL: dist=%d T=%.2f tp=%.3f tk=%d pen=%d got=%u want=%u\n",
                                                dist, T, tp, tk, pen, got, want);
                            }
                        }
                    }
                }
            }
        }

        // 3) Extreme temperatures / top_p / logit magnitudes, all-(-inf), boundary sizes, NaN safety, and path probes.
        {
            const float nan = std::numeric_limits<float>::quiet_NaN();
            // rows <= 0 and rows == 1 safety
            {
                const float one = 1.5f;
                const tqllm::SamplingParams s{0.7f, 0.95f, 0.0f, 0};
                ++cases;
                if (tqllm::sample_reference(&one, 0, s, {}, 1ull) != 0u) { ++fails; std::printf("ROWS0 FAIL\n"); }
                ++cases;
                if (tqllm::sample_reference(&one, -3, s, {}, 1ull) != 0u) { ++fails; std::printf("ROWSNEG FAIL\n"); }
                ++cases;
                if (tqllm::sample_reference(&one, 1, s, {}, 1ull) != 0u) { ++fails; std::printf("ROWS1 FAIL\n"); }
            }
            // All-(-inf) logits across all paths (must not trigger UB and must match brute oracle).
            {
                std::vector<float> all_ninf(512, -inf);
                for (float tp : {0.5f, 0.95f, 1.0f}) {
                    for (int tk : {0, 1, 16, 512}) {
                        tqllm::SamplingParams s{0.7f, tp, 0.0f, tk};
                        const uint64_t key = tqllm::gumbel_key(555ull, uint32_t(cases));
                        const uint32_t got = tqllm::sample_reference(all_ninf.data(), int(all_ninf.size()), s, {}, key);
                        const uint32_t want = brute_sample(all_ninf.data(), int(all_ninf.size()), s, {}, key);
                        ++cases;
                        if (got != want) { ++fails; std::printf("ALL_NINF FAIL: tp=%g tk=%d\n", tp, tk); }
                    }
                }
            }
            // Extreme logit magnitudes, extreme T (incl. 1e-40f & 1e38f for float-cast-overflow UBSan), and +-2^27 ULP boundary.
            std::vector<float> ext(512, -1e30f);
            ext[10] = 1e30f; ext[20] = 1e30f;
            for (float T : {1e-40f, 1e-7f, 1.0f, 1e30f, 1e38f}) {
                for (float tp : {0.0f, 0.5f, 0.95f, 1.0f, 1.2f}) {
                    for (int tk : {-5, 0, 1, 16}) {
                        tqllm::SamplingParams s{T, tp, 0.0f, tk};
                        const uint64_t key = tqllm::gumbel_key(777ull, uint32_t(cases));
                        const uint32_t got = tqllm::sample_reference(ext.data(), int(ext.size()), s, {}, key);
                        const uint32_t want = brute_sample(ext.data(), int(ext.size()), s, {}, key);
                        ++cases;
                        if (got != want) { ++fails; std::printf("EXTREME FAIL: T=%g tp=%g tk=%d\n", T, tp, tk); }
                    }
                }
            }
            for (float big_ref : {134217728.0f, -134217728.0f}) {
                std::vector<float> ulp_v(512, big_ref - 64.0f);
                ulp_v[5] = big_ref; ulp_v[17] = big_ref - 8.0f; ulp_v[29] = big_ref - 16.0f;
                tqllm::SamplingParams s{1.0f, 0.95f, 0.0f, 0};
                const uint64_t key = tqllm::gumbel_key(778ull, uint32_t(cases));
                const uint32_t got = tqllm::sample_reference(ulp_v.data(), int(ulp_v.size()), s, {}, key);
                const uint32_t want = brute_sample(ulp_v.data(), int(ulp_v.size()), s, {}, key);
                ++cases;
                if (got != want) { ++fails; std::printf("ULP_REF FAIL: ref=%g\n", big_ref); }
            }
            // Boundary sizes (rows 255/256/511/512, top_k 512/513/rows), out-of-range recent, 64 distinct recent IDs,
            // and upward penalty lifting #2 above raw max (max_pen == false && pen_max > ref_f).
            for (int rsz : {255, 256, 511, 512, 600}) {
                std::vector<float> bv(static_cast<size_t>(rsz));
                for (int i = 0; i < rsz; ++i) bv[size_t(i)] = fnd(fgen);
                bv[3] = 18.0f; bv[7] = 16.0f;
                std::vector<uint32_t> oob_rec = {uint32_t(rsz + 10), uint32_t(rsz + 99)};
                std::vector<uint32_t> full64_rec;
                for (int i = 0; i < 80; ++i) full64_rec.push_back(uint32_t((i * 3) % rsz));
                std::vector<uint32_t> lift_rec = {7};
                for (int tk : {0, 512, 513, rsz}) {
                    for (int mode = 0; mode < 3; ++mode) {
                        tqllm::SamplingParams s{0.8f, 0.95f, mode == 2 ? 0.0f : 0.5f, tk};
                        if (mode == 2) s.repeat = 0.5f;  // lifts bv[7] from 16 -> 32 (> raw max 18)!
                        const auto & rec = (mode == 0) ? oob_rec : (mode == 1 ? full64_rec : lift_rec);
                        const uint64_t key = tqllm::gumbel_key(888ull, uint32_t(cases));
                        const uint32_t got = tqllm::sample_reference(bv.data(), rsz, s, rec, key);
                        const uint32_t want = brute_sample(bv.data(), rsz, s, rec, key);
                        ++cases;
                        if (got != want) { ++fails; std::printf("BOUNDARY FAIL: rsz=%d tk=%d mode=%d\n", rsz, tk, mode); }
                    }
                }
            }
            // Deterministic Zone-B exact-mass refinement trigger (Pass 2 abstains, Zone-B refinement decides pass_used == 2).
            {
                std::vector<float> zb(2048, -25.0f);
                zb[0] = 10.0f; zb[1] = 8.5f;
                for (int i = 10; i < 410; ++i) zb[size_t(i)] = -0.5f;  // 400 rows in Zone B (d = 10.5)
                // Z_hi = 1 + exp(-1.5) = 1.22313, Z_mid_exact = 400*exp(-10.5) = 0.01101 -> w[0]/Z_exact = 0.81028.
                // Histogram bounds on Zone B give Z_lo ~ 1.2317 (w[0]/Z_lo = 0.8118) vs Z_ub ~ 1.2342 (w[0]/Z_ub = 0.8102).
                // At top_p = 0.81103: Pass 2 sees n_lo=1 != n_hi=2, while Zone-B refinement pins n_exact == 2!
                tqllm::SamplingParams s{1.0f, 0.81103f, 0.0f, 0};
                const uint64_t key = tqllm::gumbel_key(9001ull, 1u);
                uint32_t ztok = 0;
                int pass_used = 0;
                const bool hit = tqllm::sampling_detail::sample_nucleus_bounded(
                    zb.data(), int(zb.size()), s, {}, key, ztok, &pass_used);
                const uint32_t want = brute_sample(zb.data(), int(zb.size()), s, {}, key);
                const uint32_t got = tqllm::sample_reference(zb.data(), int(zb.size()), s, {}, key);
                ++cases;
                if (!hit || pass_used != 2 || ztok != want || got != want) {
                    ++fails;
                    std::printf("ZONE_B REFINE FAIL: hit=%d pass=%d ztok=%u got=%u want=%u\n",
                                int(hit), pass_used, ztok, got, want);
                }
            }
            // kMaxHi (4096) overflow bailout -> must fall back cleanly to radix_sort_desc and match brute oracle.
            {
                const int OV = 5000;
                std::vector<float> flat5k(static_cast<size_t>(OV));
                for (int i = 0; i < OV; ++i) flat5k[size_t(i)] = fnd(fgen) * 0.1f;
                const std::vector<uint32_t> rec5k = {0, 1, 7, 100, 4999};
                for (int pen : {0, 1, 2}) {
                    tqllm::SamplingParams s{1.0f, 0.95f, pen == 1 ? 0.4f : 0.0f, 0};
                    if (pen == 1) s.repeat = 1.2f;
                    if (pen == 2) s.repeat = 0.6f;
                    const uint64_t key = tqllm::gumbel_key(9002ull, uint32_t(pen));
                    uint32_t btok = 0;
                    const bool hit = tqllm::sampling_detail::sample_nucleus_bounded(
                        flat5k.data(), OV, s, rec5k, key, btok, nullptr);
                    const uint32_t got = tqllm::sample_reference(flat5k.data(), OV, s, rec5k, key);
                    const uint32_t want = brute_sample(flat5k.data(), OV, s, rec5k, key);
                    ++cases;
                    if (hit || got != want) {
                        ++fails;
                        std::printf("OVERFLOW BAILOUT FAIL: pen=%d hit=%d got=%u want=%u\n", pen, int(hit), got, want);
                    }
                }
            }
            // Unmasked NaN logits and +inf penalty must never cause UB or draw a NaN slot.
            {
                std::vector<float> nan_v(600, -5.0f);
                nan_v[0] = nan; nan_v[1] = nan; nan_v[5] = 4.0f; nan_v[17] = 3.5f; nan_v[300] = nan;
                for (int tk : {0, 8, 550}) {
                    for (float tp : {0.9f, 1.0f}) {
                        tqllm::SamplingParams s{0.8f, tp, 0.0f, tk};
                        const uint32_t t = tqllm::sample_reference(nan_v.data(), int(nan_v.size()), s, {}, 1234ull);
                        ++cases;
                        if (t == 0u || t == 1u || t == 300u || t >= uint32_t(nan_v.size())) {
                            ++fails; std::printf("NAN SAFETY FAIL: tk=%d tp=%g t=%u\n", tk, tp, t);
                        }
                    }
                }
                std::vector<float> zero_pen(512, -4.0f);
                zero_pen[2] = 0.0f; zero_pen[9] = 3.0f;
                tqllm::SamplingParams inf_rep{0.8f, 0.9f, 0.0f, 8};
                inf_rep.repeat = inf;  // 0.0f * (+inf) -> NaN sanitized to -inf
                const uint32_t t = tqllm::sample_reference(zero_pen.data(), int(zero_pen.size()), inf_rep, {2}, 4321ull);
                ++cases;
                if (t == 2u || t >= uint32_t(zero_pen.size())) { ++fails; std::printf("INF PENALTY NAN FAIL: t=%u\n", t); }
            }
            // Verify fast path actually engages (pass_used == 1) on a realistic 129,280-vocab LLM logit row and matches brute oracle.
            const int LV = 129280;
            std::vector<float> big(static_cast<size_t>(LV));
            for (int i = 0; i < LV; ++i) big[size_t(i)] = fnd(fgen);
            big[1234] = 22.0f; big[5678] = 21.1f; big[9999] = 20.5f; big[42] = 19.8f;
            const std::vector<uint32_t> rec_big = {1234, 5678, 42, 42};
            for (int pen : {0, 1}) {
                for (int tk : {0, 40}) {
                    tqllm::SamplingParams s{0.7f, 0.95f, pen ? 0.25f : 0.0f, tk};
                    if (pen) { s.repeat = 1.15f; s.frequency = 0.2f; }
                    const uint64_t key = tqllm::gumbel_key(99999ull, uint32_t(pen * 10 + tk));
                    const uint32_t got = tqllm::sample_reference(big.data(), LV, s, rec_big, key);
                    const uint32_t want = brute_sample(big.data(), LV, s, rec_big, key);
                    ++cases;
                    if (got != want) { ++fails; std::printf("LLM129K FAIL: pen=%d tk=%d got=%u want=%u\n", pen, tk, got, want); }
                    if (tk == 0) {
                        uint32_t fast_tok = 0;
                        int pass_used = 0;
                        const bool hit = tqllm::sampling_detail::sample_nucleus_bounded(
                            big.data(), LV, s, rec_big, key, fast_tok, &pass_used);
                        ++cases;
                        if (!hit || pass_used != 1 || fast_tok != want) {
                            ++fails;
                            std::printf("LLM129K BOUNDED PATH FAIL: pen=%d hit=%d pass=%d tok=%u want=%u\n",
                                        pen, int(hit), pass_used, fast_tok, want);
                        }
                    }
                }
            }
        }
    }
    return fails;
}
}  // namespace

int main() {
    std::mt19937 gen(7);
    std::normal_distribution<float> nd(0.f, 3.f);
    int fails = 0, cases = 0;
    const float temps[] = {0.3f, 0.7f, 1.f, 1.5f}, top_ps[] = {1.f, 0.95f, 0.5f, 0.05f}, presences[] = {0.f, 0.5f, 2.f};
    const int top_ks[] = {0, 1, 5, 16, 40};
    for (float t : temps) for (float tp : top_ps) for (float pr : presences) for (int tk : top_ks) for (int rep = 0; rep < 8; ++rep) {
        const tqllm::SamplingParams s{t, tp, pr, tk};
        const int n = int(gen() % 6), cols = n + 1;
        std::vector<float> lg(size_t(cols) * 16); std::vector<uint32_t> id(size_t(cols) * 16), draft(static_cast<size_t>(n)), recent0(static_cast<size_t>(gen() % 90));
        for (auto & v : lg) v = nd(gen);
        for (int c = 0; c < cols; ++c) for (int i = 0; i < 16; ++i) id[size_t(c) * 16 + i] = uint32_t(c * 100 + (i * 7 + rep) % 16);
        for (int j = 0; j < n; ++j) draft[size_t(j)] = id[size_t(j) * 16 + gen() % 16];  // a candidate of its column
        for (auto & r : recent0) r = uint32_t(gen() % 300);  // ids overlap the candidates (c * 100 + 0..15)
        // distributions
        for (int c = 0; c < cols; ++c) {
            const auto a = tqllm::top_dist(&lg[size_t(c) * 16], &id[size_t(c) * 16], s, recent0);
            const auto b = old_dist(&lg[size_t(c) * 16], &id[size_t(c) * 16], s, recent0);
            ++cases;
            if (a.n != b.n || std::memcmp(a.id, b.id, sizeof(uint32_t) * size_t(a.n)) || std::memcmp(a.p, b.p, sizeof(double) * size_t(a.n))) ++fails;  // entries past n are unset
        }
        // acceptance: new helper vs the old loop, same seed
        const uint64_t seed = gen();
        std::mt19937_64 r1(seed), r2(seed);
        std::vector<uint32_t> rec1 = recent0, rec2 = recent0, res1(static_cast<size_t>(cols)), res2(static_cast<size_t>(cols));
        const int j1 = tqllm::accept_drafts(draft.data(), n, [&](int i, const std::vector<uint32_t> & r) { return tqllm::top_dist(&lg[size_t(i) * 16], &id[size_t(i) * 16], s, r); },
                                            r1, res1.data(), rec1, pr > 0.f);
        int j2 = 0;
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        for (; j2 < n; ++j2) {
            const OldDist d = old_dist(&lg[size_t(j2) * 16], &id[size_t(j2) * 16], s, rec2);
            double q = 0;
            for (int i = 0; i < d.n; ++i) if (d.id[i] == draft[size_t(j2)]) q = d.p[i];
            if (uni(r2) >= q) { res2[size_t(j2)] = old_draw(d, r2, draft[size_t(j2)]); break; }
            if (pr > 0.f) rec2.push_back(draft[size_t(j2)]);
        }
        if (j2 == n) res2[size_t(j2)] = old_draw(old_dist(&lg[size_t(j2) * 16], &id[size_t(j2) * 16], s, rec2), r2);
        ++cases;
        if (j1 != j2 || res1[size_t(j1)] != res2[size_t(j2)] || rec1 != rec2 || r1() != r2()) ++fails;
    }
    // repeat / frequency penalties (LM Studio / llama.cpp semantics) on a hand-made position: token 1 (logit +4) and token 2
    // (logit -1) are in the window, token 1 twice; token 0 (+3) is not
    {
        float lg16[16]; uint32_t ids[16];
        for (int i = 0; i < 16; ++i) { lg16[i] = -8.f - float(i); ids[i] = uint32_t(i); }
        lg16[0] = 3.f; lg16[1] = 4.f; lg16[2] = -1.f;
        const std::vector<uint32_t> recent{1, 2, 1, 9};
        auto logp = [&](const tqllm::SamplingParams & s, uint32_t id) {
            const auto d = tqllm::top_dist(lg16, ids, s, recent);
            for (int i = 0; i < d.n; ++i) if (d.id[i] == id) return std::log(d.p[i]);
            return -1e9;
        };
        auto expect = [&](bool ok, const char * what) { ++cases; if (!ok) { ++fails; std::printf("SAMPLING FAIL: %s\n", what); } };
        const tqllm::SamplingParams base{1.f, 1.f, 0.f, 0};
        tqllm::SamplingParams rep = base; rep.repeat = 2.f;  // token 1: 4 / 2 = 2 (below token 0's 3); token 2: -1 x 2 = -2
        tqllm::SamplingParams frq = base; frq.frequency = 1.f;  // token 1: 4 - 2 = 2; token 2: -1 - 1 = -2
        expect(logp(base, 1) > logp(base, 0), "no penalty: token 1 leads");
        expect(std::fabs((logp(rep, 0) - logp(rep, 1)) - 1.0) < 1e-6, "repeat 2: a positive logit is halved (3 vs 2)");
        expect(std::fabs((logp(rep, 0) - logp(rep, 2)) - 5.0) < 1e-6, "repeat 2: a negative logit is doubled (3 vs -2)");
        expect(std::fabs((logp(frq, 0) - logp(frq, 1)) - 1.0) < 1e-6, "frequency 1: minus the count (4 - 2)");
        expect(std::fabs((logp(frq, 0) - logp(frq, 2)) - 5.0) < 1e-6, "frequency 1: count 1 (-1 - 1)");
        tqllm::SamplingParams off = base; off.repeat = 1.f; off.frequency = 0.f;
        expect(!off.penalized() && rep.penalized() && frq.penalized(), "penalized() flags only active penalties");

        const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> mixed{1.f, nan, -inf, 2.f, inf};
        expect(tqllm::mask_nonfinite_logits(mixed.data(), int(mixed.size())), "a row with finite logits is drawable");
        expect(mixed[1] == -inf && mixed[4] == -inf && mixed[0] == 1.f && mixed[3] == 2.f,
               "NaN and +inf become -inf, finite logits stay");
        tqllm::SamplingParams nucleus = base; nucleus.top_p = .9f;
        for (uint64_t key = 0; key < 64; ++key) {
            const uint32_t t = tqllm::sample_reference(mixed.data(), 5, nucleus, {}, key);
            expect(t == 0 || t == 3, "a masked logit is never drawn");
        }
        std::vector<float> dead{-inf, nan, inf};
        expect(!tqllm::mask_nonfinite_logits(dead.data(), int(dead.size())), "a row without a finite logit is refused");

        // draw_keyed determinism + empirical frequency match over 100k keys
        tqllm::TopDist kd;
        kd.n = 4;
        kd.id[0] = 17u; kd.p[0] = 0.45;
        kd.id[1] = 42u; kd.p[1] = 0.30;
        kd.id[2] = 99u; kd.p[2] = 0.18;
        kd.id[3] = 7u;  kd.p[3] = 0.07;
        for (uint32_t pos = 0; pos < 64u; ++pos) {
            const uint64_t k = tqllm::gumbel_key(123456789ull, pos);
            expect(tqllm::draw_keyed(kd, k) == tqllm::draw_keyed(kd, k), "draw_keyed same key deterministic");
        }
        uint64_t cnt[4] = {};
        constexpr int kDraws = 100000;
        for (int s_i = 0; s_i < kDraws; ++s_i) {
            const uint32_t tok = tqllm::draw_keyed(kd, tqllm::gumbel_key(987654321ull, uint32_t(s_i)));
            int hit = -1;
            for (int j = 0; j < kd.n; ++j) if (kd.id[j] == tok) { hit = j; break; }
            expect(hit >= 0, "draw_keyed returned valid candidate id");
            if (hit >= 0) ++cnt[hit];
        }
        for (int j = 0; j < kd.n; ++j) {
            const double freq = double(cnt[j]) / double(kDraws);
            expect(std::fabs(freq - kd.p[j]) < 0.01, "draw_keyed empirical frequency within 1%");
        }
    }
    fails += exact_sampling_cases(cases);
    std::printf("SAMPLING %s (%d cases, %d mismatches)\n", fails ? "FAIL" : "PASS", cases, fails);
    return fails ? 1 : 0;
}
