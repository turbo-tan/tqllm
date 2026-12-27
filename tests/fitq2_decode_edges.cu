#include "fitq2_test_util.hpp"
#include "fitq_codec.hpp"
#include "fitq_v2.hpp"
#include "quant_kernels.cuh"

#include <iterator>
#include <utility>

namespace {

using namespace fitq2_test;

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
    constexpr int kDS = tqllm_cuda::kDedupStride, kDC = tqllm_cuda::kDedupCols;
    auto make_bank = [&](const std::vector<std::vector<char>> & raws, int rows, int cols) {
        size_t max_sb = 0;
        const auto bank_h = pack_padded_v2_bank(raws, max_sb);
        return Mat{up(bank_h.data(), bank_h.size()), GGML_FITQ2_EXPS, rows * int(raws.size()), cols,
                   nullptr, efmt, nullptr, uint32_t(max_sb)};
    };
    auto make_dmap = [&](const std::vector<int> & slots, int S, int topk) {
        std::vector<int> dmap(size_t(S) * kDS, 0);
        for (int e = 0; e < S; ++e) {
            int * ent = dmap.data() + size_t(e) * kDS;
            ent[0] = e;
            int cnt = 0;
            for (size_t i = 0; i < slots.size(); ++i) {
                if (slots[i] == e) { ent[2 + cnt] = int(i) / topk; ent[2 + kDC + cnt] = int(i); ++cnt; }
            }
            ent[1] = cnt;
        }
        return dmap;
    };

    for (int cols : {128, 256, 384, 1408}) {
        const int rows = 128, S = 3, tokens = (cols == 1408 ? 8 : 3), topk = (cols == 1408 ? 1 : 2), a = tokens * topk;
        std::vector<std::vector<char>> raws(S);
        for (int e = 0; e < S; ++e) raws[e] = make_v2_payload(kFitqCodeFq3p5, rows, cols, e != 1, true, seed++);
        const Mat bank = make_bank(raws, rows, cols);
        // cols==1408 (nb=11, splits=2, uneven [0,5)/[5,11)) also exercises full kDedupCols=8 on slot 0.
        const std::vector<int> slots = (cols == 1408)
            ? std::vector<int>{0, 0, 0, 0, 0, 0, 0, 0}
            : std::vector<int>{0, 1, 1, 2, 2, 0};
        const auto dmap = make_dmap(slots, S, topk);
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
        const Mat mixed_bank = make_bank(raws, rows, cols);
        const Mat g3_bank = make_bank(g3_raws, rows, cols);
        std::vector<int> slots(a);
        for (int i = 0; i < a; ++i) slots[i] = i % S;
        const auto dmap = make_dmap(slots, S, topk);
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

} // namespace

int main() {
    if (!tqllm::has_mma_m16n8() && !tqllm::device_caps().dp4a) {
        std::printf("SKIP: FITQ2 decode edges require sm_61+\n");
        return 77;
    }
    test_decode_pipeline_edges_and_mixed_banks();
    std::printf("\nPASS: FITQ 2.0 decode pipeline edges and mixed banks\n");
    return 0;
}
