#include "fitq2_test_util.hpp"
#include "fitq_codec.hpp"
#include "fitq_v2.hpp"
#include "quant_kernels.cuh"

#include <cmath>
#include <iterator>
#include <utility>

namespace {

using namespace fitq2_test;

constexpr int kDS = tqllm_cuda::kDedupStride;
constexpr int kDC = tqllm_cuda::kDedupCols;
constexpr uint8_t kIntCentreCodes[] = {
    kFitqCodeFq0p75, kFitqCodeFq1p25, kFitqCodeFq1p5, kFitqCodeFq1p75,
    kFitqCodeFq3, kFitqCodeFq3p5, kFitqCodeFq6,
};

template<class UploadFn>
Mat make_padded_bank(const WeightFormat * efmt, UploadFn && up,
                     const std::vector<std::vector<char>> & raws, int rows, int cols) {
    size_t max_sb = 0;
    const auto bank_h = pack_padded_v2_bank(raws, max_sb);
    return Mat{up(bank_h.data(), bank_h.size()), GGML_FITQ2_EXPS, rows * int(raws.size()), cols,
               nullptr, efmt, nullptr, uint32_t(max_sb)};
}

std::vector<int> make_dmap_from_slots(const std::vector<int> & slots, int S, int topk, bool add_empty_tail = false) {
    std::vector<int> dmap(size_t(S + (add_empty_tail ? 1 : 0)) * kDS, 0);
    for (int e = 0; e < S; ++e) {
        int * ent = dmap.data() + size_t(e) * kDS;
        ent[0] = e;
        int cnt = 0;
        for (size_t i = 0; i < slots.size(); ++i) {
            if (slots[i] == e) {
                ent[2 + cnt] = int(i) / topk;
                ent[2 + kDC + cnt] = int(i);
                ++cnt;
            }
        }
        ent[1] = cnt;
    }
    if (add_empty_tail) dmap[size_t(S) * kDS] = -1;
    return dmap;
}

void check_row_parity(const float * got, const float * ref, int rows, float abs_tol, const char * msg) {
    for (int r = 0; r < rows; ++r) {
        const float tol = std::max(abs_tol, 1e-5f * std::fabs(ref[r]));
        check(std::fabs(got[r] - ref[r]) <= tol, msg);
    }
}

void test_decode_pipeline_edges_and_mixed_banks() {
    std::printf("-- test_decode_pipeline_edges_and_mixed_banks --\n");
    OwnedPool pool;
    auto up = pool.uploader();
    uint32_t seed = 7100u;

    // 1. Short-K & uneven-tail dense decode across all 15 packed codes + plain8 (rot_in=1 & rot_in=128):
    //    exercises b_start >= b1 skip, cross-block prefetch, uneven split boundaries, and n=1 vs n=8 bitwise invariance.
    std::vector<uint8_t> dcodes(std::begin(kAllV2PackedCodes), std::end(kAllV2PackedCodes));
    dcodes.push_back(kFitqCodePlain8);
    for (uint8_t code : dcodes) {
        const auto * fmt = weight_format(fitq::fitq2_dense_gguf_type(code));
        const bool plain8 = (code == kFitqCodePlain8);
        const bool orig_code = (code == kFitqCodeFq3p5 || code == kFitqCodeFq5 || code == kFitqCodeFq6);
        for (int cols : {128, 256, 384, 640, 2176}) {
            if (code != kFitqCodeFq3p5 && !plain8 && cols > 384) continue;
            if (plain8 && cols == 640) continue;
            for (bool rot_in : (plain8 ? std::vector<bool>{false, true} : std::vector<bool>{true})) {
                for (bool rot_out : {false, true}) {
                    const int rows = 128;
                    const auto raw = make_v2_payload(code, rows, cols, rot_out, false, seed++, nullptr, rot_in);
                    const Mat m = fmt->load(raw, rows, cols, up, nullptr);
                    const auto x = make_inputs(cols, 8, seed++);
                    DevBuf<float> dx(x.size()), dy8(size_t(8) * rows), dy1(rows);
                    dx.put(x);
                    fmt->project_a8(m, dx.p, dy8.p, A8OutMode::F32, 8, nullptr);
                    ck(cudaDeviceSynchronize());
                    const auto y8 = dy8.get(size_t(8) * rows);
                    std::vector<float> ref(rows);
                    for (int t = 0; t < 8; ++t) {
                        fitq2_a8_block128_matvec(raw, x.data() + size_t(t) * cols, ref.data(), rows, cols);
                        for (int r = 0; r < rows; ++r) {
                            const float tol = orig_code ? 5e-4f : std::max(5e-4f, 1e-5f * std::fabs(ref[r]));
                            check(std::fabs(y8[size_t(t) * rows + r] - ref[r]) <= tol,
                                  "short-K/uneven dense parity failed");
                        }
                        if (t == 0 || t == 7) {
                            fmt->project_a8(m, dx.p + size_t(t) * cols, dy1.p, A8OutMode::F32, 1, nullptr);
                            ck(cudaDeviceSynchronize());
                            const auto y1 = dy1.get(rows);
                            check(std::memcmp(y1.data(), y8.data() + size_t(t) * rows, size_t(rows) * sizeof(float)) == 0,
                                  "short-K/uneven dense n=1 vs n=8 bitwise invariance failed");
                        }
                    }
                }
            }
        }
    }

    // 2. Short-K & uneven-tail uniform FQ3P5 routed expert banks (cols=128, 256, 384, 1408) across flat & dedup.
    const auto * efmt = weight_format(GGML_FITQ2_EXPS);

    for (int cols : {128, 256, 384, 1408}) {
        const int rows = 128, S = 3, tokens = (cols == 1408 ? 8 : 3), topk = (cols == 1408 ? 1 : 2), a = tokens * topk;
        std::vector<std::vector<char>> raws(S);
        for (int e = 0; e < S; ++e) raws[e] = make_v2_payload(kFitqCodeFq3p5, rows, cols, e != 1, true, seed++);
        const Mat bank = make_padded_bank(efmt, up, raws, rows, cols);
        // cols==1408 (nb=11, splits=2, uneven [0,5)/[5,11)) also exercises full kDedupCols=8 on slot 0.
        const std::vector<int> slots = (cols == 1408)
            ? std::vector<int>{0, 0, 0, 0, 0, 0, 0, 0}
            : std::vector<int>{0, 1, 1, 2, 2, 0};
        const auto dmap = make_dmap_from_slots(slots, S, topk);
        const auto x = make_inputs(cols, tokens, seed++);
        DevBuf<int> d_sl(slots.size()), d_dm(dmap.size());
        d_sl.put(slots); d_dm.put(dmap);
        DevBuf<float> dx(x.size()), dy_fl(size_t(a) * rows), dy_dd(size_t(a) * rows);
        dx.put(x);
        A8ExpertRoutes r_fl{d_sl.p, nullptr, nullptr, tokens, topk};
        A8ExpertRoutes r_dd{d_sl.p, nullptr, nullptr, tokens, topk, 0, 0, d_dm.p, S};
        efmt->expert_gateup_a8(bank, {}, rows, dx.p, r_fl, {dy_fl.p}, {}, false, nullptr);
        efmt->expert_gateup_a8(bank, {}, rows, dx.p, r_dd, {dy_dd.p}, {}, false, nullptr);
        ck(cudaDeviceSynchronize());
        const auto fl = dy_fl.get(size_t(a) * rows), dd = dy_dd.get(size_t(a) * rows);
        std::vector<float> ref(rows);
        for (int i = 0; i < a; ++i) {
            fitq2_a8_block128_matvec(raws[slots[i]], x.data() + size_t(i / topk) * cols, ref.data(), rows, cols);
            for (int r = 0; r < rows; ++r) {
                check(std::fabs(fl[size_t(i) * rows + r] - ref[r]) <= 1e-3f, "short-K/uneven FQ3P5 flat parity");
                check(std::fabs(dd[size_t(i) * rows + r] - ref[r]) <= 1e-3f, "short-K/uneven FQ3P5 dedup parity");
            }
        }
    }

    // 3. Full 15-code heterogeneous mixed bank (fq0p5..fq6 padded to fq6 slot stride) + paired asymmetric gate/up:
    //    maps 2 distinct tokens to every slot (cols=2 per dedup group) so V2RuntimeTileDecoder exercises
    //    multi-column dedup (tok_e + tok_o) across all 15 codes in flat, dedup splits=1, and uneven splits=2.
    for (int cols : {256, 1408}) {
        constexpr int S = int(std::size(kAllV2PackedCodes));
        const int rows = 128, tokens = 10, topk = 3, a = tokens * topk;
        std::vector<std::vector<char>> raws(S), g3_raws(S);
        for (int e = 0; e < S; ++e) {
            raws[e] = make_v2_payload(kAllV2PackedCodes[e], rows, cols, (e & 1) == 0, true, seed++);
            g3_raws[e] = make_v2_payload(kFitqCodeFq3p5, rows, cols, true, true, seed++);
        }
        const Mat mixed_bank = make_padded_bank(efmt, up, raws, rows, cols);
        const Mat g3_bank = make_padded_bank(efmt, up, g3_raws, rows, cols);
        std::vector<int> slots(a);
        for (int i = 0; i < a; ++i) slots[i] = i % S;
        const auto dmap = make_dmap_from_slots(slots, S, topk);
        const auto x = make_inputs(cols, tokens, seed++);
        DevBuf<int> d_sl(slots.size()), d_dm(dmap.size());
        d_sl.put(slots); d_dm.put(dmap);
        DevBuf<float> dx(x.size()), dg_fl(size_t(a) * rows), du_fl(size_t(a) * rows), dg_dd(size_t(a) * rows), du_dd(size_t(a) * rows);
        dx.put(x);
        A8ExpertRoutes r_fl{d_sl.p, nullptr, nullptr, tokens, topk};
        A8ExpertRoutes r_dd{d_sl.p, nullptr, nullptr, tokens, topk, 0, 0, d_dm.p, S};
        for (bool rev : {false, true}) {
            const Mat & b0 = rev ? mixed_bank : g3_bank;
            const Mat & b1 = rev ? g3_bank : mixed_bank;
            const auto & r0 = rev ? raws : g3_raws;
            const auto & r1 = rev ? g3_raws : raws;
            efmt->expert_gateup_a8(b0, b1, rows, dx.p, r_fl, {dg_fl.p}, {du_fl.p}, false, nullptr);
            efmt->expert_gateup_a8(b0, b1, rows, dx.p, r_dd, {dg_dd.p}, {du_dd.p}, false, nullptr);
            ck(cudaDeviceSynchronize());
            const auto gf = dg_fl.get(size_t(a) * rows), uf = du_fl.get(size_t(a) * rows);
            const auto gd = dg_dd.get(size_t(a) * rows), ud = du_dd.get(size_t(a) * rows);
            std::vector<float> ref_g(rows), ref_u(rows);
            for (int i = 0; i < a; ++i) {
                const float * xt = x.data() + size_t(i / topk) * cols;
                const uint8_t cg = rev ? kAllV2PackedCodes[slots[i]] : kFitqCodeFq3p5;
                const uint8_t cu = rev ? kFitqCodeFq3p5 : kAllV2PackedCodes[slots[i]];
                const bool orig_g = (cg == kFitqCodeFq3p5 || cg == kFitqCodeFq5 || cg == kFitqCodeFq6);
                const bool orig_u = (cu == kFitqCodeFq3p5 || cu == kFitqCodeFq5 || cu == kFitqCodeFq6);
                fitq2_a8_block128_matvec(r0[slots[i]], xt, ref_g.data(), rows, cols);
                fitq2_a8_block128_matvec(r1[slots[i]], xt, ref_u.data(), rows, cols);
                for (int r = 0; r < rows; ++r) {
                    const float tg = orig_g ? 1e-3f : std::max(1e-3f, 1e-5f * std::fabs(ref_g[r]));
                    const float tu = orig_u ? 1e-3f : std::max(1e-3f, 1e-5f * std::fabs(ref_u[r]));
                    check(std::fabs(gf[size_t(i) * rows + r] - ref_g[r]) <= tg, "paired asym gate flat parity");
                    check(std::fabs(uf[size_t(i) * rows + r] - ref_u[r]) <= tu, "paired asym up flat parity");
                    check(std::fabs(gd[size_t(i) * rows + r] - ref_g[r]) <= tg, "paired asym gate dedup parity");
                    check(std::fabs(ud[size_t(i) * rows + r] - ref_u[r]) <= tu, "paired asym up dedup parity");
                }
            }
        }
    }
}

void test_zero_centre_poisoned_qsum_and_all_codes() {
    std::printf("-- test_zero_centre_poisoned_qsum_and_all_codes --\n");
    // Verify zero-centre folding matches exact integer-centre codes across all 15 packed codes + plain8.
    int zero_cnt = 0;
    for (uint8_t code : kAllV2PackedCodes) {
        const float c = fitq_code_centre(code);
        const bool is_int_centre = (c == std::floor(c));
        const bool in_expected =
            std::find(std::begin(kIntCentreCodes), std::end(kIntCentreCodes), code) != std::end(kIntCentreCodes);
        check(is_int_centre == in_expected, "expected integer-centre list matches code table");
        check((fitq_v2_gpu_centre_shift(code) == 0.0f) == is_int_centre, "fitq_v2_gpu_centre_shift table mismatch");
        if (is_int_centre) ++zero_cnt;
    }
    check(zero_cnt == int(std::size(kIntCentreCodes)) && fitq_v2_gpu_centre_shift(kFitqCodePlain8) == 0.0f,
          "7 integer-centre packed codes + plain8");

    OwnedPool pool;
    auto up = pool.uploader();
    uint32_t seed = 7500u;

    // 1. Dense paths: poison act.sum with 0x3f3f3f3f for all 8 zero-centre codes (confirming numerical
    //    independence from act.sum across decode n=1/8, prefill32 n=32, and wide128 n=64).
    std::vector<uint8_t> zcodes(std::begin(kIntCentreCodes), std::end(kIntCentreCodes));
    zcodes.push_back(kFitqCodePlain8);
    for (uint8_t code : zcodes) {
        const auto * fmt = weight_format(fitq::fitq2_dense_gguf_type(code));
        const int rows = 256, cols = 256, max_n = 64;
        const auto raw = make_v2_payload(code, rows, cols, /*rot_out=*/true, false, seed++, nullptr,
                                         /*rot_in=*/code != kFitqCodePlain8);
        const Mat m = fmt->load(raw, rows, cols, up, nullptr);
        const auto x = make_inputs(cols, max_n, seed++);
        DevBuf<float> dx(x.size()), dy(size_t(max_n) * rows);
        dx.put(x);
        DevBuf<char> dact(fmt->a8_act_bytes(cols, max_n));
        const A8Act sh = fmt->a8_act_view(dact.p, cols, max_n);
        fmt->act_a8(m, dx.p, max_n, cols, sh, nullptr);
        ck(cudaMemset(sh.sum, 0x3f, size_t(max_n) * size_t(cols / 128) * sizeof(int)));
        std::vector<float> ref(rows);
        for (int n : {1, 8, 32, 64}) {
            fmt->project_a8(m, nullptr, dy.p, A8OutMode::F32, n, nullptr, nullptr, &sh);
            ck(cudaDeviceSynchronize());
            const auto got = dy.get(size_t(n) * rows);
            for (int t : {0, n - 1}) {
                fitq2_a8_block128_matvec(raw, x.data() + size_t(t) * cols, ref.data(), rows, cols);
                check_row_parity(got.data() + size_t(t) * rows, ref.data(), rows, 1e-3f,
                                 "zero-centre poisoned-qsum dense parity failed");
            }
        }
    }

    // 2. Routed experts with poisoned act.sum on shared A8 across all 7 integer-centre codes:
    //    exercises flat splits=4, dedup splits=4 (cols=4096), dedup splits=1 (cols=256), grouped narrow32 & wide128.
    const auto * efmt = weight_format(GGML_FITQ2_EXPS);
    constexpr int S = int(std::size(kIntCentreCodes));
    const int rows = 256, cols = 4096, tokens = 4, topk = S, a = tokens * topk;
    std::vector<uint8_t> shared_signs(size_t(cols / 8), 0xA5u);
    std::vector<std::vector<char>> raws(S);
    for (int e = 0; e < S; ++e) raws[e] = make_v2_payload(kIntCentreCodes[e], rows, cols, true, true, seed++, &shared_signs);
    const Mat bank = make_padded_bank(efmt, up, raws, rows, cols);
    const Mat desc = efmt->load_a8_input(raws[0], cols, up, nullptr);
    const auto x = make_inputs(cols, tokens, seed++);
    DevBuf<float> dx(x.size()), dy_fl(size_t(a) * rows), dy_dd(size_t(a) * rows);
    dx.put(x);
    DevBuf<char> dact(efmt->a8_act_bytes(cols, tokens));
    const A8Act sh = efmt->a8_act_view(dact.p, cols, tokens);
    efmt->act_a8(desc, dx.p, tokens, cols, sh, nullptr);
    ck(cudaMemset(sh.sum, 0x3f, size_t(tokens) * size_t(cols / 128) * sizeof(int)));

    std::vector<int> slots(a);
    for (int t = 0; t < tokens; ++t)
        for (int k = 0; k < topk; ++k) slots[size_t(t) * topk + k] = k;
    const auto dmap = make_dmap_from_slots(slots, S, topk);
    DevBuf<int> d_sl(slots.size()), d_dm(dmap.size());
    d_sl.put(slots); d_dm.put(dmap);
    A8ExpertRoutes r_fl{d_sl.p, nullptr, nullptr, tokens, topk};
    A8ExpertRoutes r_dd{d_sl.p, nullptr, nullptr, tokens, topk, 0, 0, d_dm.p, S};
    check(v2_decode_splits(rows, cols, a, 1) == 4, "poisoned expert bank hits splits=4");
    efmt->expert_gateup_a8(bank, {}, rows, nullptr, r_fl, {dy_fl.p}, {}, false, nullptr, nullptr, sh);
    efmt->expert_gateup_a8(bank, {}, rows, nullptr, r_dd, {dy_dd.p}, {}, false, nullptr, nullptr, sh);
    ck(cudaDeviceSynchronize());
    const auto fl = dy_fl.get(size_t(a) * rows), dd = dy_dd.get(size_t(a) * rows);
    check(std::memcmp(fl.data(), dd.data(), fl.size() * sizeof(float)) == 0,
          "poisoned qsum flat vs dedup splits=4 bitwise mismatch");
    std::vector<float> ref(rows);
    for (int i = 0; i < a; ++i) {
        fitq2_a8_block128_matvec(raws[slots[i]], x.data() + size_t(i / topk) * cols, ref.data(), rows, cols);
        check_row_parity(dd.data() + size_t(i) * rows, ref.data(), rows, 2e-3f, "poisoned qsum dedup splits=4 parity");
    }

    // Dedup splits=1 + grouped narrow32 + grouped wide128 with poisoned act.sum on shared A8 (cols=256, 70 tokens/slot).
    {
        const int g_cols = 256, g_tok = 70, g_S = 2, g_a = g_tok * g_S;
        std::vector<uint8_t> gs(size_t(g_cols / 8), 0x5Au);
        std::vector<std::vector<char>> g_raws = {
            make_v2_payload(kFitqCodeFq3p5, rows, g_cols, true, true, seed++, &gs),
            make_v2_payload(kFitqCodeFq6, rows, g_cols, true, true, seed++, &gs),
        };
        const Mat g_bank = make_padded_bank(efmt, up, g_raws, rows, g_cols);
        const Mat g_desc = efmt->load_a8_input(g_raws[0], g_cols, up, nullptr);
        const auto gx = make_inputs(g_cols, g_tok, seed++);
        DevBuf<float> dgx(gx.size()), dgy_n(size_t(g_a) * rows), dgy_w(size_t(g_a) * rows);
        dgx.put(gx);
        DevBuf<char> dgact(efmt->a8_act_bytes(g_cols, g_tok));
        const A8Act gsh = efmt->a8_act_view(dgact.p, g_cols, g_tok);
        efmt->act_a8(g_desc, dgx.p, g_tok, g_cols, gsh, nullptr);
        ck(cudaMemset(gsh.sum, 0x3f, size_t(g_tok) * size_t(g_cols / 128) * sizeof(int)));

        // Also exercise fitq2_expert_dedup_fused_k (splits=1) with poisoned act.sum on the first 4 tokens.
        const int s1_tok = 4, s1_a = s1_tok * g_S;
        std::vector<int> s1_sl = {0, 1, 0, 1, 0, 1, 0, 1};
        const auto s1_dm = make_dmap_from_slots(s1_sl, g_S, g_S);
        DevBuf<int> d_s1_sl(s1_sl.size()), d_s1_dm(s1_dm.size());
        d_s1_sl.put(s1_sl); d_s1_dm.put(s1_dm);
        DevBuf<float> dgy_s1(size_t(s1_a) * rows);
        A8ExpertRoutes r_s1{d_s1_sl.p, nullptr, nullptr, s1_tok, g_S, 0, 0, d_s1_dm.p, g_S};
        check(v2_decode_splits(rows, g_cols, s1_a, 1) == 1, "cols=256 hits splits=1 fused dedup");
        efmt->expert_gateup_a8(g_bank, {}, rows, nullptr, r_s1, {dgy_s1.p}, {}, false, nullptr, nullptr, gsh);

        std::vector<int> hcnt = {g_tok, g_tok};
        std::vector<int> grp(size_t(g_S) * g_tok);
        for (int s = 0; s < g_S; ++s)
            for (int t = 0; t < g_tok; ++t) grp[size_t(s) * g_tok + t] = t * g_S + s;
        DevBuf<int> dcnt(g_S), dgrp(grp.size());
        dcnt.put(hcnt); dgrp.put(grp);
        A8ExpertRoutes rn{nullptr, dcnt.p, dgrp.p, g_tok, g_S, g_S, g_tok};
        A8ExpertRoutes rw = rn;
        rw.host_counts = hcnt.data();
        efmt->expert_gateup_a8(g_bank, {}, rows, nullptr, rn, {dgy_n.p}, {}, false, nullptr, nullptr, gsh);
        efmt->expert_gateup_a8(g_bank, {}, rows, nullptr, rw, {dgy_w.p}, {}, false, nullptr, nullptr, gsh);
        ck(cudaDeviceSynchronize());
        const auto ys1 = dgy_s1.get(size_t(s1_a) * rows);
        const auto yn = dgy_n.get(size_t(g_a) * rows), yw = dgy_w.get(size_t(g_a) * rows);
        for (int i : {0, 1, 7}) {
            fitq2_a8_block128_matvec(g_raws[i % g_S], gx.data() + size_t(i / g_S) * g_cols, ref.data(), rows, g_cols);
            check_row_parity(ys1.data() + size_t(i) * rows, ref.data(), rows, 1e-3f, "poisoned qsum dedup splits=1 parity");
        }
        for (int i : {0, 1, 67, 138, 139}) {
            fitq2_a8_block128_matvec(g_raws[i % g_S], gx.data() + size_t(i / g_S) * g_cols, ref.data(), rows, g_cols);
            check_row_parity(yn.data() + size_t(i) * rows, ref.data(), rows, 1e-3f, "poisoned qsum grouped narrow32 parity");
            check_row_parity(yw.data() + size_t(i) * rows, ref.data(), rows, 1e-3f, "poisoned qsum grouped wide128 parity");
        }
    }
}

void test_uneven_splitk4_128row_dedup_mixed_bank() {
    std::printf("-- test_uneven_splitk4_128row_dedup_mixed_bank --\n");
    // Exercise 128-row flat & dedup with uneven splits=4 (cols=4224 -> nb=33 -> [0,8),[8,16),[16,24),[24,33)),
    // mixed 15-code bank, uneven dedup assignment counts (1..8 assignments/group), F32 + BF16 outputs,
    // and variable-offset sized-slot banks (meta != nullptr, slot_layouts != nullptr, trailing slot=-1).
    OwnedPool pool;
    auto up = pool.uploader();
    const auto * efmt = weight_format(GGML_FITQ2_EXPS);
    constexpr int S = int(std::size(kAllV2PackedCodes));
    const int rows = 256, cols = 4224, tokens = 8, topk = 4, a = tokens * topk;
    check(v2_decode_splits(rows, cols, a, 1) == 4, "4224 cols x 256 rows triggers splits=4");
    uint32_t seed = 7700u;
    std::vector<std::vector<char>> raws(S);
    for (int e = 0; e < S; ++e) raws[e] = make_v2_payload(kAllV2PackedCodes[e], rows, cols, (e & 1) == 0, true, seed++);
    const Mat bank = make_padded_bank(efmt, up, raws, rows, cols);

    // Assign slots so group assignment counts hit 8, 5, 3, 2, 1 across distinct codes (zero-centre & half-centre).
    std::vector<int> slots(a, 0);
    const int group_sizes[] = {8, 5, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3};  // sum = 32
    int pos = 0;
    for (int e = 0; e < S; ++e) {
        for (int c = 0; c < group_sizes[e]; ++c) slots[size_t(pos++)] = e;
    }
    check(pos == a, "group sizes sum == a");
    const auto dmap = make_dmap_from_slots(slots, S, topk, /*add_empty_tail=*/true);
    const auto x_f = make_inputs(cols, a, seed++);
    std::vector<__half> x_h(x_f.size());
    for (size_t i = 0; i < x_f.size(); ++i) x_h[i] = __float2half_rn(x_f[i]);
    DevBuf<int> d_sl(slots.size()), d_dm(dmap.size());
    d_sl.put(slots); d_dm.put(dmap);
    DevBuf<__half> dx(x_h.size());
    dx.put(x_h);
    DevBuf<float> dy_fl(size_t(a) * rows), dy_dd(size_t(a) * rows);
    DevBuf<__nv_bfloat16> dy_bf16(size_t(a) * rows);
    A8ExpertRoutes r_fl{d_sl.p, nullptr, nullptr, tokens, topk};
    A8ExpertRoutes r_dd{d_sl.p, nullptr, nullptr, tokens, topk, 0, 0, d_dm.p, S + 1};
    efmt->expert_down_a8(bank, rows, dx.p, r_fl, {dy_fl.p}, false, nullptr);
    efmt->expert_down_a8(bank, rows, dx.p, r_dd, {dy_dd.p}, false, nullptr);
    efmt->expert_down_a8(bank, rows, dx.p, r_dd, {dy_bf16.p}, true, nullptr);
    ck(cudaDeviceSynchronize());

    const auto fl = dy_fl.get(size_t(a) * rows), dd = dy_dd.get(size_t(a) * rows);
    const auto dd_bf = bf16_to_f32(dy_bf16.get(size_t(a) * rows));
    check(std::memcmp(fl.data(), dd.data(), fl.size() * sizeof(float)) == 0,
          "uneven splits=4 mixed flat vs 128-row dedup bitwise mismatch");
    std::vector<float> ref(rows), xr(cols);
    for (int i = 0; i < a; ++i) {
        for (int c = 0; c < cols; ++c) xr[c] = __half2float(x_h[size_t(i) * cols + c]);
        fitq2_a8_block128_matvec(raws[slots[size_t(i)]], xr.data(), ref.data(), rows, cols);
        check_row_parity(dd.data() + size_t(i) * rows, ref.data(), rows, 2e-3f,
                         "uneven splits=4 mixed 128-row dedup F32 parity");
        for (int r = 0; r < rows; ++r) {
            const size_t o = size_t(i) * rows + r;
            check(dd_bf[o] == round_bf16(dd[o]), "uneven splits=4 mixed dedup BF16 exact round");
        }
    }

    // Variable-offset sized-slot bank (meta != nullptr, unpadded slot sizes, slot_layouts != nullptr).
    std::vector<uint64_t> host_off(S);
    std::vector<uint8_t> host_lay(S);
    size_t total_b = 0, max_sb = 0;
    for (int e = 0; e < S; ++e) {
        host_off[size_t(e)] = uint64_t(total_b);
        host_lay[size_t(e)] = kAllV2PackedCodes[e];
        total_b += raws[size_t(e)].size();
        max_sb = std::max(max_sb, raws[size_t(e)].size());
    }
    std::vector<char> tight_h(total_b, 0);
    for (int e = 0; e < S; ++e)
        std::memcpy(tight_h.data() + host_off[size_t(e)], raws[size_t(e)].data(), raws[size_t(e)].size());
    DevBuf<uint64_t> d_off(host_off.size());
    d_off.put(host_off);
    Mat sized_bank{up(tight_h.data(), tight_h.size()), GGML_FITQ2_EXPS, rows * S, cols,
                   nullptr, efmt, d_off.p, uint32_t(max_sb), host_lay.data(), host_off.data()};
    DevBuf<float> dy_sz_fl(size_t(a) * rows), dy_sz_dd(size_t(a) * rows);
    efmt->expert_down_a8(sized_bank, rows, dx.p, r_fl, {dy_sz_fl.p}, false, nullptr);
    efmt->expert_down_a8(sized_bank, rows, dx.p, r_dd, {dy_sz_dd.p}, false, nullptr);
    ck(cudaDeviceSynchronize());
    const auto sz_fl = dy_sz_fl.get(size_t(a) * rows), sz_dd = dy_sz_dd.get(size_t(a) * rows);
    check(std::memcmp(sz_fl.data(), dd.data(), dd.size() * sizeof(float)) == 0,
          "sized-slot splits=4 flat vs padded bitwise mismatch");
    check(std::memcmp(sz_dd.data(), dd.data(), dd.size() * sizeof(float)) == 0,
          "sized-slot splits=4 dedup vs padded bitwise mismatch");
}

void test_flat_vs_dedup_bitwise_cancellation() {
    std::printf("-- test_flat_vs_dedup_bitwise_cancellation --\n");
    // Cancellation-sensitive bitwise invariance between single-token flat decode and multi-token dedup
    // verification across both splits=1 (dot_decode+epilogue vs dedup_fused) and splits=4 (NemoChonk Flash
    // down shape 1536x7168). Any BStep/reduction-order divergence trips bit-exact FP32 & BF16 checks.
    OwnedPool pool;
    auto up = pool.uploader();
    const auto * efmt = weight_format(GGML_FITQ2_EXPS);

    // 1. NemoChonk Flash down shape (1536x7168, splits=4, rot_out=false, FQ3P5) with explicit block cancellation.
    {
        const int rows = 1536, cols = 7168, tokens = 4, topk = 1;
        check(v2_decode_splits(rows, cols, 1, 1) == 4 && v2_decode_splits(rows, cols, tokens, 1) == 4,
              "1536x7168 hits splits=4 for both n=1 flat and n=4 dedup");
        std::vector<std::vector<char>> raws = {
            make_v2_payload(kFitqCodeFq3p5, rows, cols, /*rot_out=*/false, true, 7800u),
        };
        // Zero weight streams & unit scales with alternating block signs on blocks 2, 16, 17, 20 to maximize
        // FP32 cancellation sensitivity at the BF16 tie boundary.
        const Mat bank = make_padded_bank(efmt, up, raws, rows, cols);
        std::vector<__half> x_h(size_t(tokens) * cols, __float2half_rn(0.0f));
        for (int t = 0; t < tokens; ++t) {
            for (int b = 0; b < cols / 128; ++b) {
                float val = 0.0f;
                if (b == 2) val = 113.0f / 256.0f;
                else if (b == 16) val = 1.0f;
                else if (b == 17) val = -1.0f;
                else if (b == 20) val = 126.0f / 256.0f;
                else if (t > 0) val = ((b & 1) ? 0.25f : -0.25f) * float(t);
                for (int i = 0; i < 128; ++i) x_h[size_t(t) * cols + size_t(b) * 128 + i] = __float2half_rn(val);
            }
        }
        std::vector<int> sl1 = {0}, sl4 = {0, 0, 0, 0};
        const auto dm4 = make_dmap_from_slots(sl4, 1, topk);
        DevBuf<int> d_sl1(1), d_sl4(4), d_dm4(dm4.size());
        d_sl1.put(sl1); d_sl4.put(sl4); d_dm4.put(dm4);
        DevBuf<__half> dx(x_h.size());
        dx.put(x_h);
        DevBuf<float> df1(rows), df4(size_t(tokens) * rows);
        DevBuf<__nv_bfloat16> db1(rows), db4(size_t(tokens) * rows);
        A8ExpertRoutes r1{d_sl1.p, nullptr, nullptr, 1, 1};
        A8ExpertRoutes r4{d_sl4.p, nullptr, nullptr, tokens, 1, 0, 0, d_dm4.p, 1};
        efmt->expert_down_a8(bank, rows, dx.p, r1, {df1.p}, false, nullptr);
        efmt->expert_down_a8(bank, rows, dx.p, r4, {df4.p}, false, nullptr);
        efmt->expert_down_a8(bank, rows, dx.p, r1, {db1.p}, true, nullptr);
        efmt->expert_down_a8(bank, rows, dx.p, r4, {db4.p}, true, nullptr);
        ck(cudaDeviceSynchronize());
        const auto f1 = df1.get(rows), f4 = df4.get(size_t(tokens) * rows);
        const auto b1 = db1.get(rows), b4 = db4.get(size_t(tokens) * rows);
        check(std::memcmp(f1.data(), f4.data(), size_t(rows) * sizeof(float)) == 0,
              "1536x7168 splits=4 n=1 flat vs n=4 dedup F32 bitwise mismatch");
        check(std::memcmp(b1.data(), b4.data(), size_t(rows) * sizeof(__nv_bfloat16)) == 0,
              "1536x7168 splits=4 n=1 flat vs n=4 dedup BF16 bitwise mismatch");
    }

    // 2. splits=1 (256x768, nb=6, rot_out=true): n=1 flat (dot_decode+epilogue) vs n=4 dedup_fused.
    {
        const int rows = 256, cols = 768, tokens = 4, topk = 1;
        check(v2_decode_splits(rows, cols, 1, 1) == 1 && v2_decode_splits(rows, cols, tokens, 1) == 1,
              "256x768 hits splits=1 for both n=1 flat and n=4 dedup");
        std::vector<std::vector<char>> raws = {
            make_v2_payload(kFitqCodeFq3p5, rows, cols, /*rot_out=*/true, true, 7801u),
        };
        const Mat bank = make_padded_bank(efmt, up, raws, rows, cols);
        std::vector<float> x_f(size_t(tokens) * cols, 0.0f);
        for (int t = 0; t < tokens; ++t) {
            for (int b = 0; b < cols / 128; ++b) {
                const float val = (b % 2 == 0) ? (1.0f + 0.01f * float(b + t)) : (-1.0f + 0.003f * float(b));
                for (int i = 0; i < 128; ++i) x_f[size_t(t) * cols + size_t(b) * 128 + i] = val;
            }
        }
        std::vector<int> sl1 = {0}, sl4 = {0, 0, 0, 0};
        const auto dm4 = make_dmap_from_slots(sl4, 1, topk);
        DevBuf<int> d_sl1(1), d_sl4(4), d_dm4(dm4.size());
        d_sl1.put(sl1); d_sl4.put(sl4); d_dm4.put(dm4);
        DevBuf<float> dx(x_f.size()), df1(rows), df4(size_t(tokens) * rows);
        dx.put(x_f);
        DevBuf<__nv_bfloat16> db1(rows), db4(size_t(tokens) * rows);
        A8ExpertRoutes r1{d_sl1.p, nullptr, nullptr, 1, 1};
        A8ExpertRoutes r4{d_sl4.p, nullptr, nullptr, tokens, 1, 0, 0, d_dm4.p, 1};
        efmt->expert_gateup_a8(bank, {}, rows, dx.p, r1, {df1.p}, {}, false, nullptr);
        efmt->expert_gateup_a8(bank, {}, rows, dx.p, r4, {df4.p}, {}, false, nullptr);
        efmt->expert_gateup_a8(bank, {}, rows, dx.p, r1, {db1.p}, {}, true, nullptr);
        efmt->expert_gateup_a8(bank, {}, rows, dx.p, r4, {db4.p}, {}, true, nullptr);
        ck(cudaDeviceSynchronize());
        const auto f1 = df1.get(rows), f4 = df4.get(size_t(tokens) * rows);
        const auto b1 = db1.get(rows), b4 = db4.get(size_t(tokens) * rows);
        check(std::memcmp(f1.data(), f4.data(), size_t(rows) * sizeof(float)) == 0,
              "256x768 splits=1 n=1 flat vs n=4 dedup_fused F32 bitwise mismatch");
        check(std::memcmp(b1.data(), b4.data(), size_t(rows) * sizeof(__nv_bfloat16)) == 0,
              "256x768 splits=1 n=1 flat vs n=4 dedup_fused BF16 bitwise mismatch");
    }
}

} // namespace

int main() {
    if (!tqllm::has_mma_m16n8() && !tqllm::device_caps().dp4a) {
        std::printf("SKIP: FITQ2 decode edges require sm_61+\n");
        return 77;
    }
    test_decode_pipeline_edges_and_mixed_banks();
    test_zero_centre_poisoned_qsum_and_all_codes();
    test_uneven_splitk4_128row_dedup_mixed_bank();
    test_flat_vs_dedup_bitwise_cancellation();
    std::printf("\nPASS: FITQ 2.0 decode pipeline edges and mixed banks\n");
    return 0;
}
