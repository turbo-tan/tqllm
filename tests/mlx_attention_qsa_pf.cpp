// QSA prefill kernels (attention_qsa_pf.hpp), no model, random inputs:
// (1) the device scores equal the reference's MLX-op scores (matmul + relu + head sum + scale) bit for bit;
// (2) the device selection bitmaps equal the reference selection (argpartition top 512 of the visible complete blocks)
//     bit for bit: random keys, keys with many exactly-zero scores (ties at the cut, the lower block wins) and duplicated
//     keys around the cut, row counts that are not a multiple of 16;
// (3) the union attention against the reference masked SDPA (FP16) and an FP32 softmax over the same keys: max |diff|
//     vs FP32 below 4e-3 (FP16 queries / keys / values / probabilities on the matrix unit; the reference SDPA's own
//     distance is printed beside it); two runs equal bit for bit.
// QSA_PF_BENCH=1: prefill chunk timings (2048 rows) at 8K / 32K / 64K keys, kernels vs the reference path.
#include <mlx/mlx.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "attention_exact.hpp"
#include "attention_qsa_pf.hpp"

namespace mx = mlx::core;
using namespace tqllm::mlx_backend;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    failures += !ok;
    std::printf("%s ATTENTION_QSA_PF %s\n", ok ? "PASS" : "FAIL", what);
}
// bitmap [n, W] -> bool [n, nb]
mx::array unpack(const mx::array& bm, int nb) {
    const int n = bm.shape(0), W = bm.shape(1);
    auto bits = mx::bitwise_and(mx::right_shift(mx::reshape(bm, {n, W, 1}),
                                                mx::reshape(mx::arange(32, mx::uint32), {1, 1, 32})),
                                mx::array(1u, mx::uint32));
    return mx::slice(mx::reshape(mx::astype(bits, mx::bool_), {n, W * 32}), {0, 0}, {n, nb});
}
// key mask [m, need]: picked blocks, or the own partial block up to the row
mx::array key_mask(const mx::array& picked, int start, int m, int need) {
    const int nb = need / kQsaBlock;
    auto km = mx::reshape(mx::broadcast_to(mx::reshape(picked, {m, nb, 1}), {m, nb, kQsaBlock}), {m, nb * kQsaBlock});
    if (need > nb * kQsaBlock) km = mx::pad(km, {{0, 0}, {0, need - nb * kQsaBlock}});
    auto pos = mx::reshape(mx::arange(start, start + m, mx::int32), {m, 1});
    auto ncomp = mx::floor_divide(mx::add(pos, mx::array(1, mx::int32)), mx::array(kQsaBlock, mx::int32));
    auto kpos = mx::reshape(mx::arange(need, mx::int32), {1, need});
    auto own = mx::logical_and(mx::greater_equal(kpos, mx::multiply(ncomp, mx::array(kQsaBlock, mx::int32))),
                               mx::less_equal(kpos, pos));
    return mx::logical_or(km, own);
}
double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

int main() {
    if (!matrix_unit_available()) {std::printf("ATTENTION_QSA_PF_SKIP (needs the matrix unit)\n"); return 0;}
    mx::random::seed(11);
    char buf[256];
    // (1) + (2) scores and selection
    struct SelCase {const char* name; int start, m, nb_cap; int kind;};  // kind 0 random, 1 zero-score ties, 2 duplicates
    for (const SelCase& c : {SelCase{"random 6000+256", 6000, 256, 1600, 0}, SelCase{"random 24000+512", 24000, 512, 6200, 0},
                             SelCase{"zero-score ties 4000+256", 4000, 256, 1100, 1}, SelCase{"duplicate keys 5000+256", 5000, 256, 1400, 2},
                             SelCase{"random 2101+100 rows", 2001, 100, 600, 0}}) {
        const int need = c.start + c.m, nb = need / kQsaBlock;
        auto qi = mx::random::normal({c.m, kQsaHeads, kQsaDim});
        auto blocks = mx::astype(mx::random::normal({c.nb_cap, kQsaDim}), mx::float16);
        if (c.kind == 1) {
            // only every 4th block has a non-zero key: rows past 2048 keys see fewer than 512 positive scores, the rest
            // tie at exactly 0
            auto keep = mx::reshape(mx::equal(mx::remainder(mx::arange(c.nb_cap, mx::int32), mx::array(4, mx::int32)), mx::array(0, mx::int32)), {c.nb_cap, 1});
            blocks = mx::where(keep, blocks, mx::zeros({1, kQsaDim}, mx::float16));
        } else if (c.kind == 2) {
            // blocks repeat with period 7: every score appears many times, so the cut falls inside a run of equal scores
            auto idx = mx::remainder(mx::arange(c.nb_cap, mx::int32), mx::array(7, mx::int32));
            blocks = mx::take(blocks, idx, 0);
        }
        mx::eval(qi, blocks);
        const int mp = (c.m + 7) / 8 * 8;
        auto qp = mp > c.m ? mx::pad(qi, {{0, mp - c.m}, {0, 0}, {0, 0}}) : qi;
        auto dev = mx::slice(qsa_pf_scores(qp, blocks, nb), {0, 0}, {c.m, nb});
        auto ref = qsa_pf_scores_ref(qi, blocks, nb);
        auto diff = mx::not_equal(mx::view(dev, mx::uint32), mx::view(ref, mx::uint32));
        const int nd = mx::sum(mx::astype(diff, mx::int32)).item<int32_t>();
        const float md = mx::max(mx::abs(mx::subtract(dev, ref))).item<float>();
        std::snprintf(buf, sizeof buf, "scores %s: %d of %d differ in bits (max |diff| %.3g)", c.name, nd, c.m * nb, md);
        check(nd == 0, buf);
        const int W = nb / 32 + 1;
        const QsaRows qr{qi, blocks};
        auto bm = qsa_pf_bitmaps(qr, c.start, c.m, nb, W);
        auto got = mx::slice(unpack(bm, nb), {0, 0}, {c.m, nb});
        auto want = qsa_pf_select_ref(qi, blocks, c.start, nb);
        const int bad_rows = mx::sum(mx::astype(mx::any(mx::not_equal(got, want), 1), mx::int32)).item<int32_t>();
        const int cnt_lo = mx::min(mx::sum(mx::astype(got, mx::int32), 1)).item<int32_t>();
        const int cnt_hi = mx::max(mx::sum(mx::astype(got, mx::int32), 1)).item<int32_t>();
        // padded rows past m pick nothing
        const int pad_bits = bm.shape(0) > c.m ? mx::sum(mx::astype(mx::slice(unpack(bm, nb), {c.m, 0}, {bm.shape(0), nb}), mx::int32)).item<int32_t>() : 0;
        std::snprintf(buf, sizeof buf, "selection %s: %d of %d rows differ from the reference (picked %d .. %d, padding bits %d)",
                      c.name, bad_rows, c.m, cnt_lo, cnt_hi, pad_bits);
        check(bad_rows == 0 && pad_bits == 0, buf);
        if (c.kind != 0) {
            // the lower block wins a tie at the cut: per row, no unpicked block below a picked one with the same score
            auto sc = qsa_pf_scores_ref(qi, blocks, nb);
            auto pos = mx::reshape(mx::arange(c.start, c.start + c.m, mx::int32), {c.m, 1});
            auto vis = mx::less(mx::reshape(mx::arange(nb, mx::int32), {1, nb}),
                                mx::floor_divide(mx::add(pos, mx::array(1, mx::int32)), mx::array(kQsaBlock, mx::int32)));
            auto thr = mx::min(mx::where(got, sc, mx::array(INFINITY)), 1, true);           // lowest picked score
            auto last_tie = mx::max(mx::where(mx::logical_and(got, mx::equal(sc, thr)),
                                              mx::reshape(mx::arange(nb, mx::int32), {1, nb}), mx::array(-1, mx::int32)), 1, true);
            auto skipped = mx::logical_and(mx::logical_and(vis, mx::logical_not(got)),
                                           mx::logical_and(mx::equal(sc, thr),
                                                           mx::less(mx::reshape(mx::arange(nb, mx::int32), {1, nb}), last_tie)));
            const int nsk = mx::sum(mx::astype(skipped, mx::int32)).item<int32_t>();
            const int ties = mx::sum(mx::astype(mx::logical_and(vis, mx::equal(sc, thr)), mx::int32)).item<int32_t>();
            std::snprintf(buf, sizeof buf, "ties %s: %d visible blocks score at a row's cut, %d skipped below a picked one",
                          c.name, ties, nsk);
            check(nsk == 0 && ties > 2 * c.m, buf);
        }
    }
    // (3) attention
    const int heads = 16, kvh = 2, dim = 256;
    const float scale = 1.0f / 16.0f;
    struct AttCase {int start, m;};
    for (const AttCase& c : {AttCase{6000, 256}, AttCase{2001, 100}, AttCase{30001, 40}}) {
        const int need = c.start + c.m, nb = need / kQsaBlock, cap = (need + 255) / 256 * 256 + 256;
        auto k = mx::astype(mx::random::normal({1, kvh, cap, dim}), mx::bfloat16);
        auto v = mx::astype(mx::random::normal({1, kvh, cap, dim}), mx::bfloat16);
        // stale rows past `need` (large values, FP16 inf: must stay masked and out of the products)
        k = mx::slice_update(k, mx::full({1, kvh, cap - need, dim}, 1.0e6f, mx::bfloat16), {0, 0, need, 0}, {1, kvh, cap, dim});
        v = mx::slice_update(v, mx::full({1, kvh, cap - need, dim}, 1.0e6f, mx::bfloat16), {0, 0, need, 0}, {1, kvh, cap, dim});
        auto q = mx::astype(mx::astype(mx::random::normal({1, heads, c.m, dim}), mx::bfloat16), mx::float32);
        const QsaRows qr{mx::random::normal({c.m, kQsaHeads, kQsaDim}), mx::astype(mx::random::normal({cap / kQsaBlock, kQsaDim}), mx::float16)};
        mx::eval(k, v, q, qr.q, qr.blocks);
        auto a = prefill_attention_qsa_kernels(q, k, v, scale, need, qr, c.start);
        auto b = prefill_attention_qsa_kernels(q, k, v, scale, need, qr, c.start);
        auto r = prefill_attention_qsa_ref(q, k, v, scale, need, qr, c.start);
        // FP32 reference over the same keys
        auto mask = key_mask(qsa_pf_select_ref(qr.q, qr.blocks, c.start, nb), c.start, c.m, need);
        auto kf = mx::astype(mx::slice(k, {0, 0, 0, 0}, {1, kvh, need, dim}), mx::float32);
        auto vf = mx::astype(mx::slice(v, {0, 0, 0, 0}, {1, kvh, need, dim}), mx::float32);
        auto qg = mx::reshape(mx::astype(mx::astype(q, mx::float16), mx::float32), {kvh, heads / kvh * c.m, dim});
        auto s = mx::multiply(mx::matmul(qg, mx::transpose(mx::reshape(kf, {kvh, need, dim}), {0, 2, 1})), mx::array(scale));
        s = mx::reshape(s, {kvh, heads / kvh, c.m, need});
        s = mx::where(mx::reshape(mask, {1, 1, c.m, need}), s, mx::array(-INFINITY));
        auto p = mx::softmax(s, -1, true);
        auto f = mx::reshape(mx::matmul(mx::reshape(p, {kvh, heads / kvh * c.m, need}), mx::reshape(vf, {kvh, need, dim})),
                             {1, heads, c.m, dim});
        const float ea = mx::max(mx::abs(mx::subtract(a, f))).item<float>();
        const float er = mx::max(mx::abs(mx::subtract(mx::astype(r, mx::float32), f))).item<float>();
        const float ear = mx::max(mx::abs(mx::subtract(a, mx::astype(r, mx::float32)))).item<float>();
        const bool same = mx::array_equal(a, b).item<bool>();
        const bool finite = mx::all(mx::isfinite(a)).item<bool>();
        std::snprintf(buf, sizeof buf, "attention start %d rows %d: max |kernels - fp32| %.2e (reference SDPA %.2e, kernels vs SDPA %.2e), run 1 == run 2 %d, finite %d",
                      c.start, c.m, ea, er, ear, int(same), int(finite));
        check(ea < 4e-3f && same && finite, buf);
    }
    if (const char* e = std::getenv("QSA_PF_BENCH"); e && *e == '1') {
        for (int need : {8192, 32768, 65536}) {
            const int m = 2048, start = need - m, cap = need + 256, nb = need / kQsaBlock, W = nb / 32 + 1;
            auto k = mx::astype(mx::random::normal({1, kvh, cap, dim}), mx::bfloat16);
            auto v = mx::astype(mx::random::normal({1, kvh, cap, dim}), mx::bfloat16);
            auto q = mx::random::normal({1, heads, m, dim});
            const QsaRows qr{mx::random::normal({m, kQsaHeads, kQsaDim}), mx::astype(mx::random::normal({cap / kQsaBlock, kQsaDim}), mx::float16)};
            mx::eval(k, v, q, qr.q, qr.blocks);
            auto time = [&](auto fn) {
                mx::eval(fn());
                double best = 1e30;
                for (int i = 0; i < 3; ++i) {const double t0 = now_ms(); mx::eval(fn()); best = std::min(best, now_ms() - t0);}
                return best;
            };
            const double t_sel = time([&] { return qsa_pf_bitmaps(qr, start, m, nb, W); });
            const double t_sc = time([&] { return qsa_pf_scores(qr.q, qr.blocks, nb); });
            const double t_scr = time([&] { return qsa_pf_scores_ref(qr.q, qr.blocks, nb); });
            const double t_mm = time([&] { return mx::matmul(mx::reshape(qr.q, {m * 4, 128}), mx::random::normal({128, nb})); });
            auto bm = qsa_pf_bitmaps(qr, start, m, nb, W);
            mx::eval(bm);
            const double t_un = time([&] { return qsa_pf_union(bm, start, m)[0]; });
            auto un = qsa_pf_union(bm, start, m);
            const int umax = mx::max(un[1]).item<int32_t>();
            const double umean = mx::mean(mx::astype(un[1], mx::float32)).item<float>();
            auto q16 = mx::contiguous(mx::astype(q, mx::float16));
            mx::eval(q16, un[0], un[1]);
            const double t_att = time([&] { return qsa_pf_attend(q16, k, v, bm, un[0], un[1], scale, need, start, m); });
            double t_pr[4] = {0, 0, 0, 0};
            for (int pr = 1; pr < 4; ++pr)
                t_pr[pr] = time([&] { return qsa_pf_attend(q16, k, v, bm, un[0], un[1], scale, need, start, m, pr); });
            std::printf("QSA_PF_PROBE keys %d: attention %.2f ms; no PV %.2f, no score exchange %.2f (probe 1 unused %.2f)\n",
                        need, t_att, t_pr[2], t_pr[3], t_pr[1]);
            const double t_all = time([&] { return prefill_attention_qsa_kernels(q, k, v, scale, need, qr, start); });
            const double t_ref = time([&] { return prefill_attention_qsa_ref(q, k, v, scale, need, qr, start); });
            const double t_dense = time([&] {
                return mx::fast::scaled_dot_product_attention(mx::astype(q, mx::float16),
                    mx::astype(mx::slice(k, {0, 0, 0, 0}, {1, kvh, need, dim}), mx::float16),
                    mx::astype(mx::slice(v, {0, 0, 0, 0}, {1, kvh, need, dim}), mx::float16), scale, "causal");
            });
            std::printf("QSA_PF_BENCH keys %d rows %d: select %.2f ms (scores %.2f; MLX-op scores %.2f, of which FP32 matmul %.2f), union %.2f ms (blocks per tile mean %.0f max %d of %d), "
                        "attention %.2f ms, all %.2f ms; reference path %.2f ms; dense causal SDPA %.2f ms\n",
                        need, m, t_sel, t_sc, t_scr, t_mm, t_un, umean, umax, nb, t_att, t_all, t_ref, t_dense);
        }
    }
    std::printf("ATTENTION_QSA_PF %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
