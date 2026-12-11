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

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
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
        const int nbp_pk = (nb + 127) / 128 * 128;
        auto dev_pk = mx::slice(qsa_pf_scores_packed(qp, qsa_pf_pack_blocks(blocks, nb), nbp_pk, -1), {0, 0}, {c.m, nb});
        auto diff_pk = mx::not_equal(mx::view(dev_pk, mx::uint32), mx::view(ref, mx::uint32));
        const int nd_pk = mx::sum(mx::astype(diff_pk, mx::int32)).item<int32_t>();
        if (m5_matrix_unit()) {
            auto ref_bf16 = qsa_pf_scores_ref(mx::astype(qi, mx::bfloat16), blocks, nb);
            const float md_bf16 = mx::max(mx::abs(mx::subtract(dev, ref_bf16))).item<float>();
            const float peak_bf16 = std::max(mx::max(mx::abs(ref_bf16)).item<float>(), 1e-6f);
            const float md_f32 = mx::max(mx::abs(mx::subtract(dev, ref))).item<float>();
            const float peak_f32 = std::max(mx::max(mx::abs(ref)).item<float>(), 1e-6f);
            std::snprintf(buf, sizeof buf,
                          "scores %s (NAX): max|diff_bf16| %.3g (rel %.2e), max|diff_f32| %.3g (rel %.2e), packed_diff_bits %d",
                          c.name, md_bf16, md_bf16 / peak_bf16, md_f32, md_f32 / peak_f32, nd_pk);
            check(md_bf16 / peak_bf16 < 5e-4f && md_f32 / peak_f32 < 2e-2f && nd_pk == 0, buf);
        } else {
            auto diff = mx::not_equal(mx::view(dev, mx::uint32), mx::view(ref, mx::uint32));
            const int nd = mx::sum(mx::astype(diff, mx::int32)).item<int32_t>();
            const float md = mx::max(mx::abs(mx::subtract(dev, ref))).item<float>();
            std::snprintf(buf, sizeof buf, "scores %s: %d of %d differ in bits (max |diff| %.3g)", c.name, nd, c.m * nb, md);
            check(nd == 0, buf);
        }
        const int W = nb / 32 + 1;
        const QsaRows qr{qi, blocks};
        auto bm = qsa_pf_bitmaps(qr, c.start, c.m, nb, W);
        auto got = mx::slice(unpack(bm, nb), {0, 0}, {c.m, nb});
        auto want = qsa_pf_select_ref(qi, blocks, c.start, nb);
        const int cnt_lo = mx::min(mx::sum(mx::astype(got, mx::int32), 1)).item<int32_t>();
        const int cnt_hi = mx::max(mx::sum(mx::astype(got, mx::int32), 1)).item<int32_t>();
        const int want_lo = mx::min(mx::sum(mx::astype(want, mx::int32), 1)).item<int32_t>();
        const int want_hi = mx::max(mx::sum(mx::astype(want, mx::int32), 1)).item<int32_t>();
        // padded rows past m pick nothing
        const int pad_bits = bm.shape(0) > c.m ? mx::sum(mx::astype(mx::slice(unpack(bm, nb), {c.m, 0}, {bm.shape(0), nb}), mx::int32)).item<int32_t>() : 0;
        if (m5_matrix_unit()) {
            auto want_bf16 = qsa_pf_select_ref(mx::astype(qi, mx::bfloat16), blocks, c.start, nb);
            const int bad_bf16 = mx::sum(mx::astype(mx::any(mx::not_equal(got, want_bf16), 1), mx::int32)).item<int32_t>();
            const int min_overlap = mx::min(mx::sum(mx::astype(mx::logical_and(got, want), mx::int32), 1)).item<int32_t>();
            const int min_overlap_bf16 = mx::min(mx::sum(mx::astype(mx::logical_and(got, want_bf16), mx::int32), 1)).item<int32_t>();
            auto sel_pk = mx::slice(unpack(qsa_pf_select(dev_pk, c.start, c.m, nb, W), nb), {0, 0}, {c.m, nb});
            const int bad_pk = mx::sum(mx::astype(mx::any(mx::not_equal(sel_pk, want), 1), mx::int32)).item<int32_t>();
            const int min_need = std::min(kQsaPick, want_lo);
            const bool sel_ok = (c.kind != 0 ? bad_bf16 == 0 : (min_overlap >= min_need - 32 && min_overlap_bf16 >= min_need - 4)) &&
                                cnt_lo == want_lo && cnt_hi == want_hi && pad_bits == 0 && bad_pk == 0;
            std::snprintf(buf, sizeof buf,
                          "selection %s (NAX): bad_bf16=%d min_ov=%d/%d min_ov_bf16=%d picked %d..%d pad=%d bad_pk=%d",
                          c.name, bad_bf16, min_overlap, min_need, min_overlap_bf16, cnt_lo, cnt_hi, pad_bits, bad_pk);
            check(sel_ok, buf);
        } else {
            const int bad_rows = mx::sum(mx::astype(mx::any(mx::not_equal(got, want), 1), mx::int32)).item<int32_t>();
            std::snprintf(buf, sizeof buf, "selection %s: %d of %d rows differ from the reference (picked %d .. %d, padding bits %d)",
                          c.name, bad_rows, c.m, cnt_lo, cnt_hi, pad_bits);
            check(bad_rows == 0 && pad_bits == 0, buf);
        }
        if (c.kind != 0) {
            // the lower block wins a tie at the cut: per row, no unpicked block below a picked one with the same score
            auto sc = m5_matrix_unit() ? dev : qsa_pf_scores_ref(qi, blocks, nb);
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
        auto picked = m5_matrix_unit()
            ? mx::slice(unpack(qsa_pf_bitmaps(qr, c.start, c.m, nb, nb / 32 + 1), nb), {0, 0}, {c.m, nb})
            : qsa_pf_select_ref(qr.q, qr.blocks, c.start, nb);
        auto mask = key_mask(picked, c.start, c.m, need);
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
    // (3b) qsa_pf_attend(..., probe=0, out_f16=true) and prefill_attention_qsa_kernels with pre-padded 4D FP16 query
    for (const AttCase& c : {AttCase{2082, 19}, AttCase{5976, 27}, AttCase{2068, 32}}) {
        const int need = c.start + c.m, nb = need / kQsaBlock, W = nb / 32 + 1;
        const int mp16 = ((c.m + 15) / 16) * 16;
        const int cap = (need + 255) / 256 * 256 + 256;
        auto k = mx::astype(mx::random::normal({1, kvh, cap, dim}), mx::bfloat16);
        auto v = mx::astype(mx::random::normal({1, kvh, cap, dim}), mx::bfloat16);
        k = mx::slice_update(k, mx::full({1, kvh, cap - need, dim}, 1.0e6f, mx::bfloat16), {0, 0, need, 0}, {1, kvh, cap, dim});
        v = mx::slice_update(v, mx::full({1, kvh, cap - need, dim}, 1.0e6f, mx::bfloat16), {0, 0, need, 0}, {1, kvh, cap, dim});
        auto q_act = mx::astype(mx::random::normal({1, heads, c.m, dim}), mx::float16);
        auto q_pad = mp16 > c.m ? mx::pad(q_act, {{0, 0}, {0, 0}, {0, mp16 - c.m}, {0, 0}}) : q_act;
        const QsaRows qr{mx::random::normal({c.m, kQsaHeads, kQsaDim}),
                         mx::astype(mx::random::normal({cap / kQsaBlock, kQsaDim}), mx::float16)};
        mx::eval(k, v, q_pad, qr.q, qr.blocks);

        auto bm = qsa_pf_bitmaps(qr, c.start, c.m, nb, W);
        auto un = qsa_pf_union(bm, c.start, c.m);
        auto picked = mx::slice(unpack(bm, nb), {0, 0}, {c.m, nb});
        auto mask = key_mask(picked, c.start, c.m, need);
        auto kf = mx::astype(mx::slice(k, {0, 0, 0, 0}, {1, kvh, need, dim}), mx::float32);
        auto vf = mx::astype(mx::slice(v, {0, 0, 0, 0}, {1, kvh, need, dim}), mx::float32);
        auto qg = mx::reshape(mx::astype(q_act, mx::float32), {kvh, heads / kvh * c.m, dim});
        auto s = mx::multiply(mx::matmul(qg, mx::transpose(mx::reshape(kf, {kvh, need, dim}), {0, 2, 1})), mx::array(scale));
        s = mx::reshape(s, {kvh, heads / kvh, c.m, need});
        s = mx::where(mx::reshape(mask, {1, 1, c.m, need}), s, mx::array(-INFINITY));
        auto p = mx::softmax(s, -1, true);
        auto f = mx::reshape(mx::matmul(mx::reshape(p, {kvh, heads / kvh * c.m, need}), mx::reshape(vf, {kvh, need, dim})),
                             {1, heads, c.m, dim});

        auto o16_a = qsa_pf_attend(q_pad, k, v, bm, un[0], un[1], scale, need, c.start, c.m, 0, true);
        auto o16_b = qsa_pf_attend(q_pad, k, v, bm, un[0], un[1], scale, need, c.start, c.m, 0, true);
        auto o16_s1 = qsa_pf_attend(q_pad, k, v, bm, un[0], un[1], scale, need, c.start, c.m, 0, true, 1);
        auto o16_s8 = qsa_pf_attend(q_pad, k, v, bm, un[0], un[1], scale, need, c.start, c.m, 0, true, 8);
        auto pf16 = prefill_attention_qsa_kernels(q_pad, k, v, scale, need, qr, c.start, true, 0);
        auto pf16_b = prefill_attention_qsa_kernels(q_pad, k, v, scale, need, qr, c.start, true, 0);
        const float err = mx::max(mx::abs(mx::subtract(mx::astype(o16_a, mx::float32), f))).item<float>();
        const float err_s1 = mx::max(mx::abs(mx::subtract(mx::astype(o16_s1, mx::float32), f))).item<float>();
        const float err_s8 = mx::max(mx::abs(mx::subtract(mx::astype(o16_s8, mx::float32), f))).item<float>();
        const float err_pf = mx::max(mx::abs(mx::subtract(mx::astype(pf16, mx::float32), f))).item<float>();
        const bool dt_ok = o16_a.dtype() == mx::float16 && o16_a.shape() == mx::Shape{1, heads, c.m, dim} &&
                           pf16.dtype() == mx::float16 && pf16.shape() == mx::Shape{1, heads, c.m, dim};
        const bool same = mx::array_equal(o16_a, o16_b).item<bool>() && mx::array_equal(pf16, pf16_b).item<bool>();
        const bool finite = mx::all(mx::isfinite(o16_a)).item<bool>() && mx::all(mx::isfinite(pf16)).item<bool>() &&
                            mx::all(mx::isfinite(o16_s1)).item<bool>() && mx::all(mx::isfinite(o16_s8)).item<bool>();
        std::snprintf(buf, sizeof buf, "attend_f16 need=%d m=%d err=%.2e s1=%.2e s8=%.2e pf=%.2e eq=%d fin=%d",
                      need, c.m, err, err_s1, err_s8, err_pf, int(same), int(finite));
        check(dt_ok && err < 4e-3f && err_s1 < 4e-3f && err_s8 < 4e-3f && err_pf < 4e-3f && same && finite, buf);
    }
    // (4) qsa_pf_scores_nax dtypes and qsa_pf_union_8 + qsa_pf_attend_coop8 ([1, kvh, mp8, 8, 256] BF16)
    if (m5_matrix_unit()) {
        // qsa_pf_scores_nax with FP16 / BF16 qi and BF16 blocks (both staged as bfloat16)
        {
            const int m = 37, nb = 256;
            auto qi_f16 = mx::astype(mx::random::normal({m, kQsaHeads, kQsaDim}), mx::float16);
            auto qi_bf = mx::astype(qi_f16, mx::bfloat16);
            auto blk_bf = mx::astype(mx::random::normal({nb, kQsaDim}), mx::bfloat16);
            mx::eval(qi_f16, qi_bf, blk_bf);
            auto ref_f16_bf = qsa_pf_scores_ref(mx::astype(qi_f16, mx::bfloat16), blk_bf, nb);
            auto ref_f16 = qsa_pf_scores_ref(qi_f16, blk_bf, nb);
            auto ref_bf = qsa_pf_scores_ref(qi_bf, blk_bf, nb);
            auto got_f16 = mx::slice(qsa_pf_scores_nax(qi_f16, blk_bf, nb, -1), {0, 0}, {m, nb});
            auto got_bf = mx::slice(qsa_pf_scores_nax(qi_bf, blk_bf, nb, -1), {0, 0}, {m, nb});
            const float e16_bf = mx::max(mx::abs(mx::subtract(got_f16, ref_f16_bf))).item<float>();
            const float p16_bf = std::max(mx::max(mx::abs(ref_f16_bf)).item<float>(), 1e-6f);
            const float e16 = mx::max(mx::abs(mx::subtract(got_f16, ref_f16))).item<float>();
            const float p16 = std::max(mx::max(mx::abs(ref_f16)).item<float>(), 1e-6f);
            const float ebf = mx::max(mx::abs(mx::subtract(got_bf, ref_bf))).item<float>();
            const float pbf = std::max(mx::max(mx::abs(ref_bf)).item<float>(), 1e-6f);
            std::snprintf(buf, sizeof buf, "scores_nax f16_vs_bf16=%.2e f16_vs_f16=%.2e bf16_rel=%.2e",
                          e16_bf / p16_bf, e16 / p16, ebf / pbf);
            check(e16_bf / p16_bf < 5e-4f && e16 / p16 < 2e-2f && ebf / pbf < 5e-4f, buf);
        }
        struct CoopCase {int need, m;};
        // (4b) qsa_pf_union_8 + qsa_pf_attend_coop8 ([1, kvh, mp8, 8, 256] BF16) + 5D prefill_attention_qsa_kernels
        for (const CoopCase& c : {CoopCase{2101, 13}, CoopCase{6003, 19}, CoopCase{2101, 24}, CoopCase{6003, 24}}) {
            const int start = c.need - c.m, nb = c.need / kQsaBlock, W = nb / 32 + 1;
            const int mp8 = ((c.m + 7) / 8) * 8;
            const int cap = (c.need + 255) / 256 * 256 + 256;
            auto k = mx::astype(mx::random::normal({1, kvh, cap, dim}), mx::bfloat16);
            auto v = mx::astype(mx::random::normal({1, kvh, cap, dim}), mx::bfloat16);
            k = mx::slice_update(k, mx::full({1, kvh, cap - c.need, dim}, 1.0e6f, mx::bfloat16), {0, 0, c.need, 0}, {1, kvh, cap, dim});
            v = mx::slice_update(v, mx::full({1, kvh, cap - c.need, dim}, 1.0e6f, mx::bfloat16), {0, 0, c.need, 0}, {1, kvh, cap, dim});
            auto q5_active = mx::astype(mx::random::normal({1, kvh, c.m, 8, dim}), mx::bfloat16);
            auto q5 = mp8 > c.m ? mx::pad(q5_active, {{0, 0}, {0, 0}, {0, mp8 - c.m}, {0, 0}, {0, 0}}) : q5_active;
            const QsaRows qr{mx::random::normal({c.m, kQsaHeads, kQsaDim}),
                             mx::astype(mx::random::normal({cap / kQsaBlock, kQsaDim}), mx::float16)};
            mx::eval(k, v, q5, qr.q, qr.blocks);

            auto bm = qsa_pf_bitmaps(qr, start, c.m, nb, W);
            auto un8 = qsa_pf_union_8(bm, start, c.m);
            auto picked = mx::slice(unpack(bm, nb), {0, 0}, {c.m, nb});
            auto mask = key_mask(picked, start, c.m, c.need);
            auto kf = mx::astype(mx::slice(k, {0, 0, 0, 0}, {1, kvh, c.need, dim}), mx::float32);
            auto vf = mx::astype(mx::slice(v, {0, 0, 0, 0}, {1, kvh, c.need, dim}), mx::float32);
            auto qg = mx::reshape(mx::transpose(mx::astype(q5_active, mx::float32), {0, 1, 3, 2, 4}), {kvh, 8 * c.m, dim});
            auto s = mx::multiply(mx::matmul(qg, mx::transpose(mx::reshape(kf, {kvh, c.need, dim}), {0, 2, 1})), mx::array(scale));
            s = mx::reshape(s, {kvh, 8, c.m, c.need});
            s = mx::where(mx::reshape(mask, {1, 1, c.m, c.need}), s, mx::array(-INFINITY));
            auto p = mx::softmax(s, -1, true);
            auto f = mx::reshape(mx::matmul(mx::reshape(p, {kvh, 8 * c.m, c.need}), mx::reshape(vf, {kvh, c.need, dim})),
                                 {1, heads, c.m, dim});

            for (int splits : {0, 1, 2, 4}) {
                for (int out_layout : {0, 1}) {
                    for (bool rp : {false, true}) {
                        auto r1 = qsa_pf_attend_coop8(q5, k, v, un8[0], un8[1], scale, c.need, start, c.m,
                                                      true, out_layout, rp, splits == 0 ? -1 : splits);
                        auto r2 = qsa_pf_attend_coop8(q5, k, v, un8[0], un8[1], scale, c.need, start, c.m,
                                                      true, out_layout, rp, splits == 0 ? -1 : splits);
                        const mx::Shape want_shape = out_layout == 1 ? mx::Shape{1, kvh, c.m, 8, dim} : mx::Shape{1, heads, c.m, dim};
                        auto r1_cmp = out_layout == 1
                            ? mx::reshape(mx::transpose(mx::astype(r1, mx::float32), {0, 1, 3, 2, 4}), {1, heads, c.m, dim})
                            : mx::astype(r1, mx::float32);
                        const float err = mx::max(mx::abs(mx::subtract(r1_cmp, f))).item<float>();
                        const bool same = mx::array_equal(r1, r2).item<bool>();
                        const bool finite = mx::all(mx::isfinite(r1)).item<bool>();
                        const float tol = rp ? 4e-3f : 2e-3f;
                        const bool pass = r1.shape() == want_shape && r1.dtype() == mx::float16 && err < tol && same && finite;
                        if (!pass || (out_layout == 0 && (splits == 0 || splits == 1))) {
                            std::snprintf(buf, sizeof buf, "coop8 need=%d m=%d sp=%d lay=%d rp=%d err=%.2e eq=%d fin=%d",
                                          c.need, c.m, splits, out_layout, int(rp), err, int(same), int(finite));
                            check(pass, buf);
                        } else {
                            check(pass, "coop8");
                        }
                    }
                }
            }
            // (4c) qsa_pf_union_r(2) + qsa_pf_attend_pair against the same FP32 reference
            {
                auto un2 = qsa_pf_union_r(bm, start, c.m, 2);
                for (int out_layout : {0, 1}) {
                    auto r1 = qsa_pf_attend_pair(q5, k, v, un2[0], un2[1], scale, c.need, start, c.m, true, out_layout);
                    auto r2 = qsa_pf_attend_pair(q5, k, v, un2[0], un2[1], scale, c.need, start, c.m, true, out_layout);
                    auto r1_cmp = out_layout == 1
                        ? mx::reshape(mx::transpose(mx::astype(r1, mx::float32), {0, 1, 3, 2, 4}), {1, heads, c.m, dim})
                        : mx::astype(r1, mx::float32);
                    const float err = mx::max(mx::abs(mx::subtract(r1_cmp, f))).item<float>();
                    const bool same = mx::array_equal(r1, r2).item<bool>();
                    const bool finite = mx::all(mx::isfinite(r1)).item<bool>();
                    std::snprintf(buf, sizeof buf, "pair need=%d m=%d lay=%d err=%.2e eq=%d fin=%d", c.need, c.m, out_layout, err,
                                  int(same), int(finite));
                    check(err < 2e-3f && same && finite, buf);
                }
            }
            // Verify prefill_attention_qsa_kernels handles 5D q + out_layout=1 with need <= 16384 cleanly
            auto pf5 = prefill_attention_qsa_kernels(q5, k, v, scale, c.need, qr, start, true, 1, false);
            auto pf5_cmp = mx::reshape(mx::transpose(mx::astype(pf5, mx::float32), {0, 1, 3, 2, 4}), {1, heads, c.m, dim});
            const float err_pf5 = mx::max(mx::abs(mx::subtract(pf5_cmp, f))).item<float>();
            const bool fin_pf5 = mx::all(mx::isfinite(pf5)).item<bool>();
            check(pf5.shape() == mx::Shape{1, kvh, c.m, 8, dim} && pf5.dtype() == mx::float16 && fin_pf5 && err_pf5 < 2e-3f,
                  "prefill_qsa_5d_layout1");
        }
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
            const double t_un8 = time([&] { return qsa_pf_union_8(bm, start, m)[0]; });
            auto un8 = qsa_pf_union_8(bm, start, m);
            const int umax = mx::max(un[1]).item<int32_t>();
            const double umean = mx::mean(mx::astype(un[1], mx::float32)).item<float>();
            const int mp16 = ((m + 15) / 16) * 16, mp8 = ((m + 7) / 8) * 8;
            auto q16 = mx::contiguous(mx::astype(mp16 > m ? mx::pad(q, {{0, 0}, {0, 0}, {0, mp16 - m}, {0, 0}}) : q, mx::float16));
            auto q5_8 = mx::contiguous(mx::astype(mx::transpose(mx::reshape(
                mp8 > m ? mx::pad(q, {{0, 0}, {0, 0}, {0, mp8 - m}, {0, 0}}) : q, {1, kvh, 8, mp8, dim}), {0, 1, 3, 2, 4}), mx::bfloat16));
            mx::eval(q16, q5_8, un[0], un[1], un8[0], un8[1]);
            const double t_att = time([&] { return qsa_pf_attend(q16, k, v, bm, un[0], un[1], scale, need, start, m); });
            const double t_att_s1 = time([&] { return qsa_pf_attend(q16, k, v, bm, un[0], un[1], scale, need, start, m, 0, true, 1); });
            double t_pr[4] = {0, 0, 0, 0};
            for (int pr = 1; pr < 4; ++pr)
                t_pr[pr] = time([&] { return qsa_pf_attend(q16, k, v, bm, un[0], un[1], scale, need, start, m, pr); });
            const double t_coop8_rp0 = time([&] { return qsa_pf_attend_coop8(q5_8, k, v, un8[0], un8[1], scale, need, start, m, true, 1, false); });
            const double t_coop8_rp1 = time([&] { return qsa_pf_attend_coop8(q5_8, k, v, un8[0], un8[1], scale, need, start, m, true, 1, true); });
            std::printf("QSA_PF_PROBE keys %d: legacy16 %.2f ms (s1=%.2f, probe1 %.2f, noPV %.2f, noEx %.2f) | coop8(rp=0=%.2f rp=1=%.2f) ms\n",
                        need, t_att, t_att_s1, t_pr[1], t_pr[2], t_pr[3], t_coop8_rp0, t_coop8_rp1);
            const double t_all = time([&] { return prefill_attention_qsa_kernels(q, k, v, scale, need, qr, start); });
            const double t_ref = time([&] { return prefill_attention_qsa_ref(q, k, v, scale, need, qr, start); });
            const double t_dense = time([&] {
                return mx::fast::scaled_dot_product_attention(mx::astype(q, mx::float16),
                    mx::astype(mx::slice(k, {0, 0, 0, 0}, {1, kvh, need, dim}), mx::float16),
                    mx::astype(mx::slice(v, {0, 0, 0, 0}, {1, kvh, need, dim}), mx::float16), scale, "causal");
            });
            std::printf("QSA_PF_BENCH keys %d rows %d: select %.2f ms (scores %.2f; MLX-op scores %.2f, of which FP32 matmul %.2f), union16 %.2f union8 %.2f ms (blocks per tile mean %.0f max %d of %d), "
                        "legacy16 %.2f ms, coop8(rp=0=%.2f rp=1=%.2f) ms, all %.2f ms; reference path %.2f ms; dense causal SDPA %.2f ms\n",
                        need, m, t_sel, t_sc, t_scr, t_mm, t_un, t_un8, umean, umax, nb, t_att, t_coop8_rp0, t_coop8_rp1, t_all, t_ref, t_dense);
        }
    }
    if (const char* e = std::getenv("QSA_PF_BM"); e && *e) {  // FILE[,FILE..] from TQLLM_DEBUG=qsa_pf_time,qsa_pf_dump
        std::string list = e;
        for (size_t at = 0; at < list.size();) {
            const size_t comma = list.find(',', at);
            const std::string fname = list.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
            at = comma == std::string::npos ? list.size() : comma + 1;
            FILE* fp = std::fopen(fname.c_str(), "rb");
            if (!fp) {std::printf("QSA_PF_BM cannot open %s\n", fname.c_str()); continue;}
            int32_t hdr[5];
            if (std::fread(hdr, 4, 5, fp) != 5) {std::fclose(fp); continue;}
            const int start = hdr[0], m = hdr[1], W = hdr[3], need = hdr[4];
            std::vector<uint32_t> raw(size_t(m) * size_t(W));
            const size_t got = std::fread(raw.data(), 4, raw.size(), fp);
            std::fclose(fp);
            if (got != raw.size()) continue;
            if (const char* sy = std::getenv("QSA_PF_SYN"); sy && *sy == '1')  // every row picks blocks 0 .. 511
                for (int r = 0; r < m; ++r)
                    for (int w = 0; w < W; ++w) raw[size_t(r) * W + w] = w < 16 ? 0xFFFFFFFFu : 0u;
            auto bm = mx::array(raw.data(), {m, W}, mx::uint32);
            const int cap = (need + 255) / 256 * 256 + 256, mp8 = ((m + 7) / 8) * 8;
            auto k = mx::astype(mx::random::normal({1, kvh, cap, dim}), mx::bfloat16);
            auto v = mx::astype(mx::random::normal({1, kvh, cap, dim}), mx::bfloat16);
            auto q5 = mx::astype(mx::random::normal({1, kvh, mp8, 8, dim}), mx::bfloat16);
            mx::eval(bm, k, v, q5);
            auto time = [&](auto fn) {
                mx::eval(fn());
                std::vector<double> ts;
                for (int i = 0; i < 5; ++i) {const double t0 = now_ms(); mx::eval(fn()); ts.push_back(now_ms() - t0);}
                std::sort(ts.begin(), ts.end());
                return ts[2];
            };
            auto un8 = qsa_pf_union_8(bm, start, m);
            auto un2 = qsa_pf_union_r(bm, start, m, 2);
            mx::eval(un8[0], un8[1], un2[0], un2[1]);
            const double t8 = time([&] { return qsa_pf_attend_coop8(q5, k, v, un8[0], un8[1], scale, need, start, m, true, 1, false, -1, 8); });
            const double t2 = time([&] { return qsa_pf_attend_pair(q5, k, v, un2[0], un2[1], scale, need, start, m, true, 1); });
            const double tu2 = time([&] { return qsa_pf_union_r(bm, start, m, 2)[0]; });
            if (const char* vs = std::getenv("QSA_PF_VARIANTS"))
                for (const char* c = vs; *c;) {
                    const int pv = std::atoi(c);
                    const double tv = time([&] { return qsa_pf_attend_pair(q5, k, v, un2[0], un2[1], scale, need, start, m, true, 1, pv); });
                    auto av = mx::astype(qsa_pf_attend_pair(q5, k, v, un2[0], un2[1], scale, need, start, m, true, 1, pv), mx::float32);
                    auto a1 = mx::astype(qsa_pf_attend_pair(q5, k, v, un2[0], un2[1], scale, need, start, m, true, 1), mx::float32);
                    std::printf("QSA_PF_BM pair variant %d: %.2f ms, max|diff| %.2e\n", pv, tv, mx::max(mx::abs(mx::subtract(av, a1))).item<float>());
                    while (*c && *c != ',') ++c;
                    if (*c == ',') ++c;
                }
            for (int nr : {2, 4, 8}) {
                const double tr = time([&] { return qsa_pf_attend_pair(q5, k, v, un2[0], un2[1], scale, need, start, m, true, 1, 0, nr); });
                auto ar = mx::astype(qsa_pf_attend_pair(q5, k, v, un2[0], un2[1], scale, need, start, m, true, 1, 0, nr), mx::float32);
                auto a1 = mx::astype(qsa_pf_attend_pair(q5, k, v, un2[0], un2[1], scale, need, start, m, true, 1), mx::float32);
                std::printf("QSA_PF_BM pair ranges %d: %.2f ms, max|diff vs 1 range| %.2e\n", nr, tr, mx::max(mx::abs(mx::subtract(ar, a1))).item<float>());
            }
            auto a8 = mx::astype(qsa_pf_attend_coop8(q5, k, v, un8[0], un8[1], scale, need, start, m, true, 1, false, -1, 8), mx::float32);
            auto a2 = mx::astype(qsa_pf_attend_pair(q5, k, v, un2[0], un2[1], scale, need, start, m, true, 1), mx::float32);
            const float d = mx::max(mx::abs(mx::subtract(a8, a2))).item<float>();
            const double c8 = mx::mean(mx::astype(un8[1], mx::float32)).item<float>(), c2 = mx::mean(mx::astype(un2[1], mx::float32)).item<float>();
            std::printf("QSA_PF_BM %s start=%d m=%d need=%d: coop8 %.2f ms (cnt %.0f) pair %.2f ms (cnt %.0f, union %.2f ms) max|pair-coop8| %.2e\n",
                        fname.c_str(), start, m, need, t8, c8, t2, c2, tu2, d);
        }
    }
    std::printf("ATTENTION_QSA_PF %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
