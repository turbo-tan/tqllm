#include "common.cuh"
#include "fitq2_test_util.hpp"

#include <array>
#include <utility>

namespace fitq2_test {

namespace {

struct ScopedSmemOptinOverride {
    size_t prev;
    explicit ScopedSmemOptinOverride(size_t bytes) : prev(tqllm_dev::smem_optin_override()) {
        tqllm_dev::smem_optin_override() = bytes;
    }
    ~ScopedSmemOptinOverride() { tqllm_dev::smem_optin_override() = prev; }
};

void run_dense_ref32(const WeightFormat * fmt, const Mat & m, const A8Act & sh,
                     int d_rows, int d_cols, int n, A8OutMode mode, void * dst) {
    const size_t elem_b = a8_out_elem_bytes(mode);
    auto * out = static_cast<char *>(dst);
    for (int off = 0; off < n;) {
        const int nw = (n - off <= 63) ? (n - off) : 32;
        const A8Act sub = fmt->a8_act_slice(sh, d_cols, off);
        fmt->project_a8(m, nullptr, out + size_t(off) * size_t(d_rows) * elem_b, mode, nw, nullptr, nullptr, &sub);
        off += nw;
    }
}

} // namespace

void test_wide128_dense_and_grouped_parity() {
    std::printf("-- test_wide128_dense_and_grouped_parity --\n");
    OwnedPool pool;
    auto up = pool.uploader();

    // 1. Dense 128-col fused kernel (tokens >= 64): starts with COLD CUDA graph capture (before any eager
    //    wide128 launch on this device) to prove v2_set_dyn_smem_once is capture-safe, then checks nb==1
    //    (cols=128) and odd nb==3 (cols=384) across all 15 packed codes + all 4 plain8 (rot_in, rot_out)
    //    combos, plus d_cols=1024, all 4 A8OutModes (aligned & +1 elem unaligned), odd tails, and non-16B act.q.
    const struct { GgmlType type; uint8_t code; bool rot_in; bool rot_out; } d_cases[] = {
        {GGML_FITQ2_FQ0P5,  kFitqCodeFq0p5,  true,  true},
        {GGML_FITQ2_FQ0P75, kFitqCodeFq0p75, true,  false},
        {GGML_FITQ2_FQ1,    kFitqCodeFq1,    true,  true},
        {GGML_FITQ2_FQ1P25, kFitqCodeFq1p25, true,  false},
        {GGML_FITQ2_FQ1P5,  kFitqCodeFq1p5,  true,  true},
        {GGML_FITQ2_FQ1P75, kFitqCodeFq1p75, true,  true},
        {GGML_FITQ2_FQ2,    kFitqCodeFq2,    true,  false},
        {GGML_FITQ2_FQ2P5,  kFitqCodeFq2p5,  true,  true},
        {GGML_FITQ2_FQ3,    kFitqCodeFq3,    true,  true},
        {GGML_FITQ2_FQ3P5,  kFitqCodeFq3p5,  true,  true},
        {GGML_FITQ2_FQ4,    kFitqCodeFq4,    true,  false},
        {GGML_FITQ2_FQ4P5,  kFitqCodeFq4p5,  true,  true},
        {GGML_FITQ2_FQ5,    kFitqCodeFq5,    true,  false},
        {GGML_FITQ2_FQ5P5,  kFitqCodeFq5p5,  true,  true},
        {GGML_FITQ2_FQ6,    kFitqCodeFq6,    true,  true},
        {GGML_FITQ2_PLAIN8, kFitqCodePlain8, false, false},
        {GGML_FITQ2_PLAIN8, kFitqCodePlain8, false, true},
        {GGML_FITQ2_PLAIN8, kFitqCodePlain8, true,  false},
        {GGML_FITQ2_PLAIN8, kFitqCodePlain8, true,  true},
    };
    const int d_rows = 256, d_cols = 1024;
    for (const auto & dc : d_cases) {
        const auto * fmt = weight_format(dc.type);
        const bool full_sweep = (dc.code == kFitqCodeFq3p5 || dc.code == kFitqCodeFq5 || dc.code == kFitqCodeFq6 ||
                                 (dc.code == kFitqCodePlain8 && dc.rot_in == dc.rot_out));
        // Cold-start CUDA graph capture on nb==1 (cols=128) BEFORE any eager wide128 launch for this Code.
        {
            const int c1 = 128, n1 = 129;
            const auto raw1 = make_v2_payload(dc.code, d_rows, c1, dc.rot_out, false, 2900u + dc.code + (dc.rot_in ? 0u : 50u), nullptr, dc.rot_in);
            const Mat m1 = fmt->load(raw1, d_rows, c1, up, nullptr);
            const auto x1 = make_inputs(c1, n1, 2950u + dc.code);
            DevBuf<float> dx1(x1.size()), dy_gr(size_t(n1) * d_rows), dy_ref(size_t(n1) * d_rows);
            dx1.put(x1);
            DevBuf<char> dws(std::max<size_t>(16u, fmt->a8_workspace_bytes(m1, n1)));
            run_in_cuda_graph([&](cudaStream_t gs) {
                fmt->project_a8(m1, dx1.p, dy_gr.p, A8OutMode::F32, n1, gs, dws.p, nullptr);
            });
            DevBuf<char> dact1(fmt->a8_act_bytes(c1, n1));
            const A8Act sh1 = fmt->a8_act_view(dact1.p, c1, n1);
            fmt->act_a8(m1, dx1.p, n1, c1, sh1, nullptr);
            run_dense_ref32(fmt, m1, sh1, d_rows, c1, n1, A8OutMode::F32, dy_ref.p);
            ck(cudaDeviceSynchronize());
            check_bitwise_eq<float>(dy_gr.get(), dy_ref.get(), "cold-capture wide128 dense nb=1 mismatch");
        }
        // Odd nb==3 (cols=384) check so final K-block executes from pipeline stage cur==0.
        {
            const int c3 = 384, n3 = 65;
            const auto raw3 = make_v2_payload(dc.code, d_rows, c3, dc.rot_out, false, 2960u + dc.code + (dc.rot_in ? 0u : 50u), nullptr, dc.rot_in);
            const Mat m3 = fmt->load(raw3, d_rows, c3, up, nullptr);
            const auto x3 = make_inputs(c3, n3, 2970u + dc.code);
            DevBuf<float> dx3(x3.size()), dy_w(size_t(n3) * d_rows), dy_r(size_t(n3) * d_rows);
            dx3.put(x3);
            DevBuf<char> dact3(fmt->a8_act_bytes(c3, n3));
            const A8Act sh3 = fmt->a8_act_view(dact3.p, c3, n3);
            fmt->act_a8(m3, dx3.p, n3, c3, sh3, nullptr);
            run_dense_ref32(fmt, m3, sh3, d_rows, c3, n3, A8OutMode::F32, dy_r.p);
            fmt->project_a8(m3, nullptr, dy_w.p, A8OutMode::F32, n3, nullptr, nullptr, &sh3);
            ck(cudaDeviceSynchronize());
            check_bitwise_eq<float>(dy_w.get(), dy_r.get(), "wide128 dense odd nb=3 mismatch");
        }
        if (!full_sweep) continue;

        const auto raw = make_v2_payload(dc.code, d_rows, d_cols, dc.rot_out, false, 3000u + dc.code + (dc.rot_in ? 0u : 50u), nullptr, dc.rot_in);
        const Mat m = fmt->load(raw, d_rows, d_cols, up, nullptr);
        for (int n : {64, 65, 97, 127, 128, 129, 193}) {
            const auto x = make_inputs(d_cols, n, 3100u + uint32_t(dc.code * 32 + n));
            DevBuf<float> dx(x.size()), dy_wide(size_t(n) * d_rows), dy_ref(size_t(n) * d_rows);
            dx.put(x);
            DevBuf<char> dact(fmt->a8_act_bytes(d_cols, n));
            const A8Act sh = fmt->a8_act_view(dact.p, d_cols, n);
            fmt->act_a8(m, dx.p, n, d_cols, sh, nullptr);

            run_dense_ref32(fmt, m, sh, d_rows, d_cols, n, A8OutMode::F32, dy_ref.p);
            fmt->project_a8(m, nullptr, dy_wide.p, A8OutMode::F32, n, nullptr, nullptr, &sh);
            ck(cudaDeviceSynchronize());
            const auto got_r = dy_ref.get();
            check_bitwise_eq<float>(dy_wide.get(), got_r, "wide128 dense F32 bitwise mismatch vs 32-col");

            if (n == 129) {
                const size_t elems = size_t(n) * d_rows;
                DevBuf<float> dy_bf_w(elems), dy_bf_r(elems), dy_f32_un(elems + 1), dy_bf_un(elems + 1);
                DevBuf<__half> dy_h_w(elems), dy_h_r(elems), dy_h_un(elems + 1);
                DevBuf<__nv_bfloat16> dy_b_w(elems), dy_b_r(elems), dy_b_un(elems + 1);
                run_dense_ref32(fmt, m, sh, d_rows, d_cols, n, A8OutMode::BF16AsF32, dy_bf_r.p);
                run_dense_ref32(fmt, m, sh, d_rows, d_cols, n, A8OutMode::F16FromBf16, dy_h_r.p);
                run_dense_ref32(fmt, m, sh, d_rows, d_cols, n, A8OutMode::BF16, dy_b_r.p);

                fmt->project_a8(m, nullptr, dy_bf_w.p, A8OutMode::BF16AsF32, n, nullptr, nullptr, &sh);
                fmt->project_a8(m, nullptr, dy_h_w.p, A8OutMode::F16FromBf16, n, nullptr, nullptr, &sh);
                fmt->project_a8(m, nullptr, dy_b_w.p, A8OutMode::BF16, n, nullptr, nullptr, &sh);

                // +1 element offset forces scalar store_out fallback in v2_store_dense_out4 for every mode.
                fmt->project_a8(m, nullptr, dy_f32_un.p + 1, A8OutMode::F32, n, nullptr, nullptr, &sh);
                fmt->project_a8(m, nullptr, dy_bf_un.p + 1, A8OutMode::BF16AsF32, n, nullptr, nullptr, &sh);
                fmt->project_a8(m, nullptr, dy_h_un.p + 1, A8OutMode::F16FromBf16, n, nullptr, nullptr, &sh);
                fmt->project_a8(m, nullptr, dy_b_un.p + 1, A8OutMode::BF16, n, nullptr, nullptr, &sh);

                // Misaligned act.q (+4 B -> 4B-aligned, non-16B-aligned) exercises the non-cp.async scalar branch.
                DevBuf<char> dact_u(fmt->a8_act_bytes(d_cols, n) + 16);
                const A8Act sh_u = fmt->a8_act_view(dact_u.p + 4, d_cols, n);
                fmt->act_a8(m, dx.p, n, d_cols, sh_u, nullptr);
                DevBuf<float> dy_u(elems);
                fmt->project_a8(m, nullptr, dy_u.p, A8OutMode::F32, n, nullptr, nullptr, &sh_u);

                ck(cudaDeviceSynchronize());
                const auto bfr = dy_bf_r.get(), f32_un = dy_f32_un.get(), bf_un = dy_bf_un.get();
                const auto hr = dy_h_r.get(), h_un = dy_h_un.get();
                const auto br = dy_b_r.get(), b_un = dy_b_un.get();
                check_bitwise_eq<float>(dy_bf_w.get(), bfr, "wide128 dense BF16AsF32 mismatch");
                check_bitwise_eq<__half>(dy_h_w.get(), hr, "wide128 dense F16FromBf16 mismatch");
                check_bitwise_eq<__nv_bfloat16>(dy_b_w.get(), br, "wide128 dense BF16 mismatch");
                check_bitwise_eq<float>(dy_u.get(), got_r, "wide128 dense non-16B act.q fallback mismatch");
                check_bitwise_eq<float>(std::span<const float>(f32_un).subspan(1), got_r, "wide128 dense unaligned F32 mismatch");
                check_bitwise_eq<float>(std::span<const float>(bf_un).subspan(1), bfr, "wide128 dense unaligned BF16AsF32 mismatch");
                check_bitwise_eq<__half>(std::span<const __half>(h_un).subspan(1), hr, "wide128 dense unaligned F16FromBf16 mismatch");
                check_bitwise_eq<__nv_bfloat16>(std::span<const __nv_bfloat16>(b_un).subspan(1), br, "wide128 dense unaligned BF16 mismatch");
            }
        }
    }

    // 2. Grouped 128-col expert prefill: begins with COLD CUDA graph capture on code=3 before any eager
    //    grouped wide128 launch, then checks all 3 codes, rot_out=false/true, negative & >list_stride clamped
    //    counts, odd tail (127), shared_row_map (W > a_batch), shared topk=2, non-16B shared.q (+4 B),
    //    unshared paired (g, u), bf16=false (F32), and expert_down_a8.
    const auto * efmt = weight_format(GGML_FITQ2_EXPS);
    const int hidden = 512, ff = 256, slots = 11, list_stride = 256;
    const int raw_counts[slots] = {-3, 0, 1, 47, 64, 65, 127, 128, 129, 255, list_stride + 50};
    const int eff_counts[slots] = { 0, 0, 1, 47, 64, 65, 127, 128, 129, 255, list_stride};
    const int a_batch = 0 + 0 + 1 + 47 + 64 + 65 + 127 + 128 + 129 + 255 + 256;  // 1072 across 12 tiles128 (t32=37 >= 3*12)
    const int W = a_batch + 36;
    {
        V2GroupedTileStats st_wide{};
        for (int s = 0; s < slots; ++s) st_wide.add_slot(eff_counts[s], true);
        check(v2_plan_grouped_mode(st_wide, ff / 128, true) == V2GroupedMode::Wide128 &&
              v2_plan_grouped_mode(st_wide, hidden / 128, true) == V2GroupedMode::Wide128,
              "wide128 test fixture must select V2GroupedMode::Wide128");
    }
    // Mixed 15-code banks (code == 0 sentinel) exercise V2RuntimeTileDecoder across all 15 codes (across g/u/d).
    constexpr size_t kNumCodes = std::size(kAllV2PackedCodes);
    for (uint8_t code : {kFitqCodeFq3p5, kFitqCodeFq5, kFitqCodeFq6, uint8_t(0)}) {
        const bool rot_out = (code != kFitqCodeFq5);
        std::vector<uint8_t> signs(size_t(hidden / 8), uint8_t(0x69u ^ code));
        std::vector<std::vector<char>> grs(slots), urs(slots), drs(slots);
        for (int s = 0; s < slots; ++s) {
            const uint8_t cg = code ? code : kAllV2PackedCodes[size_t(s) % kNumCodes];
            const uint8_t cu = code ? code : kAllV2PackedCodes[size_t(s + 5) % kNumCodes];
            const uint8_t cd = code ? code : kAllV2PackedCodes[size_t(s + 10) % kNumCodes];
            grs[s] = make_v2_payload(cg, ff, hidden, rot_out, true, 3200u + uint32_t(code * 32 + s * 3), &signs);
            urs[s] = make_v2_payload(cu, ff, hidden, !rot_out, true, 3200u + uint32_t(code * 32 + s * 3 + 1), &signs);
            drs[s] = make_v2_payload(cd, hidden, ff, rot_out, true, 3200u + uint32_t(code * 32 + s * 3 + 2));
        }
        size_t sb_g = 0, sb_u = 0, sb_d = 0;
        const auto g0_raw = grs[0];
        const auto g_cat = pack_padded_v2_bank(grs, sb_g);
        const auto u_cat = pack_padded_v2_bank(urs, sb_u);
        const auto d_cat = pack_padded_v2_bank(drs, sb_d);
        const Mat gb{up(g_cat.data(), g_cat.size()), GGML_FITQ2_EXPS, ff * slots, hidden, nullptr, efmt, nullptr, uint32_t(sb_g)};
        const Mat ub{up(u_cat.data(), u_cat.size()), GGML_FITQ2_EXPS, ff * slots, hidden, nullptr, efmt, nullptr, uint32_t(sb_u)};
        const Mat db{up(d_cat.data(), d_cat.size()), GGML_FITQ2_EXPS, hidden * slots, ff, nullptr, efmt, nullptr, uint32_t(sb_d)};
        const Mat sd = efmt->load_a8_input(g0_raw, hidden, up, nullptr);

        const auto x_w = make_inputs(hidden, W, 3300u + code);
        DevBuf<float> d_xw(x_w.size());
        d_xw.put(x_w);
        DevBuf<char> d_sh(efmt->a8_act_bytes(hidden, W));
        const A8Act sh_w = efmt->a8_act_view(d_sh.p, hidden, W);
        efmt->act_a8(sd, d_xw.p, W, hidden, sh_w, nullptr);

        std::vector<int> counts(raw_counts, raw_counts + slots);
        std::vector<int> assigns(size_t(slots) * list_stride, 0), rmap(size_t(a_batch), 0);
        int pos_a = 0;
        for (int s = 0; s < slots; ++s) {
            for (int i = 0; i < eff_counts[s]; ++i) {
                assigns[size_t(s) * list_stride + i] = pos_a;
                rmap[pos_a] = (W - 1) - pos_a;
                ++pos_a;
            }
        }
        DevBuf<int> d_cnt(slots), d_asg(assigns.size()), d_rmap(a_batch);
        d_cnt.put(counts); d_asg.put(assigns); d_rmap.put(rmap);

        A8ExpertRoutes r_wide{nullptr, d_cnt.p, d_asg.p, a_batch, 1, slots, list_stride, nullptr, 0, counts.data(), d_rmap.p};
        A8ExpertRoutes r_32 = r_wide;
        r_32.host_counts = nullptr;
        const size_t ex_wide = efmt->expert_a8_extra_bytes(ff, hidden, r_wide, true);
        const size_t ex_32 = efmt->expert_a8_extra_bytes(ff, hidden, r_32, true);
        check(ex_wide > 0 && ex_wide <= ex_32, "wide128 extra_bytes <= 32-col extra_bytes");
        check(efmt->expert_a8_extra_bytes(ff + 64, hidden, r_wide, true) == 0u,
              "expert_a8_extra_bytes returns 0 when rows not multiple of 128");
        DevBuf<char> d_ex_w(ex_wide), d_ex_32(ex_32);

        const auto x_dn_f = make_inputs(ff, a_batch, 3400u + code);
        std::vector<__half> x_dn_h(x_dn_f.size());
        for (size_t i = 0; i < x_dn_f.size(); ++i) x_dn_h[i] = __float2half_rn(x_dn_f[i]);
        DevBuf<__half> d_xdn(x_dn_h.size());
        d_xdn.put(x_dn_h);
        A8ExpertRoutes rd_wide{nullptr, d_cnt.p, d_asg.p, a_batch, 1, slots, list_stride, nullptr, 0, counts.data(), nullptr};
        A8ExpertRoutes rd_32 = rd_wide;
        rd_32.host_counts = nullptr;
        DevBuf<char> d_ws_dn(efmt->a8_act_bytes(ff, a_batch));
        DevBuf<char> d_exd_w(efmt->expert_a8_extra_bytes(hidden, ff, rd_wide, false));
        DevBuf<char> d_exd_32(efmt->expert_a8_extra_bytes(hidden, ff, rd_32, false));

        // On code == 3, run CUDA graph capture FIRST (cold fitq2_expert_prefill128_k opt-in inside capture!).
        DevBuf<__nv_bfloat16> du_gr(size_t(a_batch) * ff), dd_gr(size_t(a_batch) * hidden);
        if (code == 3) {
            run_in_cuda_graph([&](cudaStream_t gs) {
                efmt->expert_gateup_a8({}, ub, ff, nullptr, r_wide, {}, {du_gr.p}, true, gs, nullptr, sh_w, d_ex_w.p);
                efmt->expert_down_a8(db, hidden, d_xdn.p, rd_wide, {dd_gr.p}, true, gs, d_ws_dn.p, d_exd_w.p);
            });
        }

        DevBuf<__nv_bfloat16> dg_w(size_t(a_batch) * ff), du_w(size_t(a_batch) * ff);
        DevBuf<__nv_bfloat16> dg_32(size_t(a_batch) * ff), du_32(size_t(a_batch) * ff);
        DevBuf<__nv_bfloat16> dd_w(size_t(a_batch) * hidden), dd_32(size_t(a_batch) * hidden);
        efmt->expert_gateup_a8(gb, ub, ff, nullptr, r_wide, {dg_w.p}, {du_w.p}, true, nullptr, nullptr, sh_w, d_ex_w.p);
        efmt->expert_gateup_a8(gb, ub, ff, nullptr, r_32, {dg_32.p}, {du_32.p}, true, nullptr, nullptr, sh_w, d_ex_32.p);
        efmt->expert_down_a8(db, hidden, d_xdn.p, rd_wide, {dd_w.p}, true, nullptr, d_ws_dn.p, d_exd_w.p);
        efmt->expert_down_a8(db, hidden, d_xdn.p, rd_32, {dd_32.p}, true, nullptr, d_ws_dn.p, d_exd_32.p);
        ck(cudaDeviceSynchronize());

        const auto g32 = dg_32.get(), u32 = du_32.get(), d32 = dd_32.get();
        check_bitwise_eq<__nv_bfloat16>(dg_w.get(), g32, "wide128 grouped gate bitwise mismatch vs 32-col");
        check_bitwise_eq<__nv_bfloat16>(du_w.get(), u32, "wide128 grouped up bitwise mismatch vs 32-col");
        check_bitwise_eq<__nv_bfloat16>(dd_w.get(), d32, "wide128 grouped down bitwise mismatch vs 32-col");

        if (code == 3) {
            check_bitwise_eq<__nv_bfloat16>(du_gr.get(), u32, "cold-capture wide128 grouped up bitwise mismatch");
            check_bitwise_eq<__nv_bfloat16>(dd_gr.get(), d32, "cold-capture wide128 grouped down bitwise mismatch");

            // (a) F32 output (bf16=false) + non-16B shared.q (+4 B offset).
            DevBuf<float> dgf_w(size_t(a_batch) * ff), duf_w(size_t(a_batch) * ff);
            DevBuf<float> dgf_32(size_t(a_batch) * ff), duf_32(size_t(a_batch) * ff);
            DevBuf<char> d_sh_u(efmt->a8_act_bytes(hidden, W) + 16);
            const A8Act sh_u = efmt->a8_act_view(d_sh_u.p + 4, hidden, W);
            efmt->act_a8(sd, d_xw.p, W, hidden, sh_u, nullptr);
            efmt->expert_gateup_a8(gb, ub, ff, nullptr, r_wide, {dgf_w.p}, {duf_w.p}, false, nullptr, nullptr, sh_u, d_ex_w.p);
            efmt->expert_gateup_a8(gb, ub, ff, nullptr, r_32, {dgf_32.p}, {duf_32.p}, false, nullptr, nullptr, sh_w, d_ex_32.p);

            // (b) Shared topk=2 (shared_row_map == nullptr) AND unshared paired (g, u) per_assignment=false.
            const int tok2 = a_batch / 2;
            A8ExpertRoutes r_tk2{nullptr, d_cnt.p, d_asg.p, tok2, 2, slots, list_stride, nullptr, 0, counts.data(), nullptr};
            A8ExpertRoutes r_tk2_32 = r_tk2;
            r_tk2_32.host_counts = nullptr;
            DevBuf<__nv_bfloat16> dg_tk_w(size_t(a_batch) * ff), du_tk_w(size_t(a_batch) * ff);
            DevBuf<__nv_bfloat16> dg_tk_32(size_t(a_batch) * ff), du_tk_32(size_t(a_batch) * ff);
            DevBuf<char> d_ex_tk_w(efmt->expert_a8_extra_bytes(ff, hidden, r_tk2, true));
            DevBuf<char> d_ex_tk_32(efmt->expert_a8_extra_bytes(ff, hidden, r_tk2_32, true));
            efmt->expert_gateup_a8(gb, ub, ff, nullptr, r_tk2, {dg_tk_w.p}, {du_tk_w.p}, true, nullptr, nullptr, sh_w, d_ex_tk_w.p);
            efmt->expert_gateup_a8(gb, ub, ff, nullptr, r_tk2_32, {dg_tk_32.p}, {du_tk_32.p}, true, nullptr, nullptr, sh_w, d_ex_tk_32.p);

            DevBuf<__nv_bfloat16> dg_un_w(size_t(a_batch) * ff), du_un_w(size_t(a_batch) * ff);
            DevBuf<__nv_bfloat16> dg_un_32(size_t(a_batch) * ff), du_un_32(size_t(a_batch) * ff);
            DevBuf<char> d_ws_un(2u * efmt->a8_act_bytes(hidden, a_batch));
            DevBuf<char> d_ex_un_w(efmt->expert_a8_extra_bytes(ff, hidden, r_tk2, true));
            DevBuf<char> d_ex_un_32(efmt->expert_a8_extra_bytes(ff, hidden, r_tk2_32, true));
            efmt->expert_gateup_a8(gb, ub, ff, d_xw.p, r_tk2, {dg_un_w.p}, {du_un_w.p}, true, nullptr, d_ws_un.p, {}, d_ex_un_w.p);
            efmt->expert_gateup_a8(gb, ub, ff, d_xw.p, r_tk2_32, {dg_un_32.p}, {du_un_32.p}, true, nullptr, d_ws_un.p, {}, d_ex_un_32.p);

            ck(cudaDeviceSynchronize());
            check_bitwise_eq<float>(dgf_w.get(), dgf_32.get(), "wide128 grouped F32 + non-16B shared.q gate mismatch");
            check_bitwise_eq<float>(duf_w.get(), duf_32.get(), "wide128 grouped F32 + non-16B shared.q up mismatch");
            check_bitwise_eq<__nv_bfloat16>(dg_tk_w.get(), dg_tk_32.get(), "wide128 grouped topk=2 shared gate mismatch");
            check_bitwise_eq<__nv_bfloat16>(du_tk_w.get(), du_tk_32.get(), "wide128 grouped topk=2 shared up mismatch");
            check_bitwise_eq<__nv_bfloat16>(dg_un_w.get(), dg_un_32.get(), "wide128 grouped unshared paired gate mismatch");
            check_bitwise_eq<__nv_bfloat16>(du_un_w.get(), du_un_32.get(), "wide128 grouped unshared paired up mismatch");
        }
    }
}

void test_hybrid_grouped_and_smem_fallback() {
    std::printf("-- test_hybrid_grouped_and_smem_fallback --\n");
    OwnedPool pool;
    auto up = pool.uploader();
    const auto * efmt = weight_format(GGML_FITQ2_EXPS);
    const bool native_wide_exp =
#if defined(TQLLM_SM70_EMULATE)
        false;
#else
        tqllm::has_mma_m16n8() && tqllm_dev::smem_optin() >= 68608u;
#endif

    // 1. Genuine V2GroupedMode::Hybrid (rows=7168 -> 56 row blocks, 25 slots [not %4] hitting narrow-only
    //    1..32 and 33..64 (1 or 2 narrow tiles), wide-only (65, 128, 193), split wide+1n {129, 145, 160, 257, 260}
    //    and wide+2n {161, 192}, negative clamp, empty, >list_stride clamp):
    //    exact bitwise parity vs 32-col across all 3 codes, paired (g, u) BF16 & F32, unshared down,
    //    fused clamped_relu_sqr, CUDA graph capture, and 48 KiB / 66 KiB SMEM override fallback.
    const int rows_hyb = 7168, cols_hyb = 128, slots_hyb = 25, stride_hyb = 260;
    const int raw_c[slots_hyb] = {
        -4, 0, 0, stride_hyb + 25,           // negative, empty, empty, >stride clamp (-> 260 = 2w + 1n)
        1, 5, 16, 31, 32, 3, 17, 29, 32, 8,  // 10 narrow-only (<= 32 -> 1n)
        129, 145, 160, 257,                  // 4 split wide+1n (> 128 with rem in 1..32)
        33, 64, 65, 128, 161, 192, 193       // 2 narrow-2n (33, 64), 2 wide+2n (161, 192), 3 wide-only (65, 128, 193)
    };
    std::vector<int> counts_h(raw_c, raw_c + slots_hyb);
    V2GroupedTileStats st_hyb{};
    for (int s = 0; s < slots_hyb; ++s) {
        st_hyb.add_slot(std::min<int64_t>(std::max(0, counts_h[size_t(s)]), stride_hyb), true);
    }
    check(v2_plan_grouped_mode(st_hyb, rows_hyb / 128, true) == V2GroupedMode::Hybrid,
          "hybrid test fixture must select V2GroupedMode::Hybrid");
    const int a_hyb = int(st_hyb.exact_active);
    const int w_hyb = a_hyb + 37;
    std::vector<int> asg_h(size_t(slots_hyb) * stride_hyb, 0), rmap_h(size_t(a_hyb), 0);
    int pos = 0;
    for (int s = 0; s < slots_hyb; ++s) {
        const int c = std::min(std::max(0, counts_h[size_t(s)]), stride_hyb);
        for (int i = 0; i < c; ++i) {
            asg_h[size_t(s) * stride_hyb + i] = pos;
            rmap_h[size_t(pos)] = (w_hyb - 1) - pos;
            ++pos;
        }
    }
    DevBuf<int> d_cnt_h(slots_hyb), d_asg_h(asg_h.size()), d_rmap_h(a_hyb);
    d_cnt_h.put(counts_h); d_asg_h.put(asg_h); d_rmap_h.put(rmap_h);

    for (uint8_t code : {uint8_t(3), uint8_t(5), uint8_t(kFitqCodeFq6)}) {
        const bool rot_out = (code != 5);
        std::vector<uint8_t> signs(size_t(cols_hyb / 8), uint8_t(0x55u ^ code));
        std::vector<char> s0_raw, bank_g_h, bank_u_h;
        size_t sb = 0;
        for (int s = 0; s < slots_hyb; ++s) {
            const auto sg = make_v2_payload(code, rows_hyb, cols_hyb, rot_out, true, 7100u + uint32_t(code * 64 + s * 2), &signs);
            const auto su = make_v2_payload(code, rows_hyb, cols_hyb, rot_out, true, 7100u + uint32_t(code * 64 + s * 2 + 1), &signs);
            if (s == 0) s0_raw = sg;
            sb = sg.size();
            bank_g_h.insert(bank_g_h.end(), sg.begin(), sg.end());
            bank_u_h.insert(bank_u_h.end(), su.begin(), su.end());
        }
        const Mat bank_g{up(bank_g_h.data(), bank_g_h.size()), GGML_FITQ2_EXPS, rows_hyb * slots_hyb, cols_hyb,
                         nullptr, efmt, nullptr, uint32_t(sb)};
        const Mat bank_u{up(bank_u_h.data(), bank_u_h.size()), GGML_FITQ2_EXPS, rows_hyb * slots_hyb, cols_hyb,
                         nullptr, efmt, nullptr, uint32_t(sb)};
        const Mat sdesc = efmt->load_a8_input(s0_raw, cols_hyb, up, nullptr);
        const auto x_f = make_inputs(cols_hyb, w_hyb, 7300u + code);
        DevBuf<float> d_x(x_f.size());
        d_x.put(x_f);
        DevBuf<char> d_sh(efmt->a8_act_bytes(cols_hyb, w_hyb));
        const A8Act sh = efmt->a8_act_view(d_sh.p, cols_hyb, w_hyb);
        efmt->act_a8(sdesc, d_x.p, w_hyb, cols_hyb, sh, nullptr);

        A8ExpertRoutes r_hyb{nullptr, d_cnt_h.p, d_asg_h.p, a_hyb, 1, slots_hyb, stride_hyb,
                             nullptr, 0, counts_h.data(), d_rmap_h.p};
        A8ExpertRoutes r_32 = r_hyb;
        r_32.host_counts = nullptr;
        const size_t ex_h = efmt->expert_a8_extra_bytes(rows_hyb, cols_hyb, r_hyb, true);
        const size_t ex_32 = efmt->expert_a8_extra_bytes(rows_hyb, cols_hyb, r_32, true);
        check(ex_h > 0 && ex_h <= ex_32, "hybrid extra_bytes <= 32-col extra_bytes");
        DevBuf<char> d_ex_h(ex_h), d_ex_32(ex_32);
        // Paired (g, u) in Hybrid mode across all 3 codes (exercises blockIdx.z == 0 and 1 + nb == 1).
        DevBuf<__nv_bfloat16> dg_h(size_t(a_hyb) * rows_hyb), du_h(size_t(a_hyb) * rows_hyb);
        DevBuf<__nv_bfloat16> dg_32(size_t(a_hyb) * rows_hyb), du_32(size_t(a_hyb) * rows_hyb);
        efmt->expert_gateup_a8(bank_g, bank_u, rows_hyb, nullptr, r_hyb, {dg_h.p}, {du_h.p}, true, nullptr, nullptr, sh, d_ex_h.p);
        efmt->expert_gateup_a8(bank_g, bank_u, rows_hyb, nullptr, r_32, {dg_32.p}, {du_32.p}, true, nullptr, nullptr, sh, d_ex_32.p);
        ck(cudaDeviceSynchronize());
        const auto g32 = dg_32.get(), u32 = du_32.get();
        check_bitwise_eq<__nv_bfloat16>(dg_h.get(), g32, "hybrid grouped paired gate bitwise mismatch vs 32-col");
        check_bitwise_eq<__nv_bfloat16>(du_h.get(), u32, "hybrid grouped paired up bitwise mismatch vs 32-col");

        if (code == 3) {
            // F32 output (bf16=false), unshared expert_down_a8, fused clamped_relu_sqr, and Hybrid CUDA graph capture.
            DevBuf<float> df32_h(size_t(a_hyb) * rows_hyb), df32_32(size_t(a_hyb) * rows_hyb);
            efmt->expert_gateup_a8({}, bank_u, rows_hyb, nullptr, r_hyb, {}, {df32_h.p}, false, nullptr, nullptr, sh, d_ex_h.p);
            efmt->expert_gateup_a8({}, bank_u, rows_hyb, nullptr, r_32, {}, {df32_32.p}, false, nullptr, nullptr, sh, d_ex_32.p);

            const auto x_dn_f = make_inputs(cols_hyb, a_hyb, 7400u);
            std::vector<__half> x_dn_h(x_dn_f.size());
            std::vector<__nv_bfloat16> x_dn_b(x_dn_f.size());
            for (size_t i = 0; i < x_dn_f.size(); ++i) {
                x_dn_h[i] = __float2half_rn(x_dn_f[i]);
                x_dn_b[i] = __float2bfloat16(x_dn_f[i]);
            }
            DevBuf<__half> d_xh(x_dn_h.size());
            DevBuf<__nv_bfloat16> d_xb(x_dn_b.size());
            d_xh.put(x_dn_h); d_xb.put(x_dn_b);
            A8ExpertRoutes rd_h{nullptr, d_cnt_h.p, d_asg_h.p, a_hyb, 1, slots_hyb, stride_hyb,
                                nullptr, 0, counts_h.data(), nullptr};
            A8ExpertRoutes rd_32 = rd_h;
            rd_32.host_counts = nullptr;
            DevBuf<char> d_ws(efmt->a8_act_bytes(cols_hyb, a_hyb));
            DevBuf<__nv_bfloat16> dd_h(size_t(a_hyb) * rows_hyb), dd_32(size_t(a_hyb) * rows_hyb);
            DevBuf<__nv_bfloat16> df_h(size_t(a_hyb) * rows_hyb), df_32(size_t(a_hyb) * rows_hyb);
            efmt->expert_down_a8(bank_u, rows_hyb, d_xh.p, rd_h, {dd_h.p}, true, nullptr, d_ws.p, d_ex_h.p);
            efmt->expert_down_a8(bank_u, rows_hyb, d_xh.p, rd_32, {dd_32.p}, true, nullptr, d_ws.p, d_ex_32.p);
            check(efmt->expert_down_a8_bf16_clamped_relu_sqr(bank_u, rows_hyb, d_xb.p, 7.0f, rd_h, {df_h.p}, true, nullptr, d_ws.p, d_ex_h.p),
                  "hybrid fused clamped_relu_sqr returns true");
            check(efmt->expert_down_a8_bf16_clamped_relu_sqr(bank_u, rows_hyb, d_xb.p, 7.0f, rd_32, {df_32.p}, true, nullptr, d_ws.p, d_ex_32.p),
                  "32-col fused clamped_relu_sqr returns true");

            DevBuf<__nv_bfloat16> dy_gr(size_t(a_hyb) * rows_hyb);
            run_in_cuda_graph([&](cudaStream_t gs) {
                efmt->expert_gateup_a8({}, bank_u, rows_hyb, nullptr, r_hyb, {}, {dy_gr.p}, true, gs, nullptr, sh, d_ex_h.p);
            });

            check_bitwise_eq<float>(df32_h.get(), df32_32.get(), "hybrid grouped F32 bitwise mismatch vs 32-col");
            check_bitwise_eq<__nv_bfloat16>(dd_h.get(), dd_32.get(), "hybrid unshared expert_down_a8 bitwise mismatch vs 32-col");
            check_bitwise_eq<__nv_bfloat16>(df_h.get(), df_32.get(), "hybrid fused clamped_relu_sqr bitwise mismatch vs 32-col");
            check_bitwise_eq<__nv_bfloat16>(dy_gr.get(), u32, "hybrid CUDA graph capture/replay bitwise mismatch vs 32-col");

            // 2. Small-SMEM fallback test (48 KiB and 66 KiB overrides, eager + CUDA graph capture):
            //    66 KiB is below grouped wide128's 67.0 KiB requirement (forcing grouped to Narrow32) while
            //    48 KiB forces both dense (66.0 KiB) and grouped (67.0 KiB) to 32-col; dense is tested below.
            for (size_t cap_b : {size_t(48u * 1024u), size_t(66u * 1024u)}) {
                ScopedSmemOptinOverride cap(cap_b);
                const size_t ex_fb = efmt->expert_a8_extra_bytes(rows_hyb, cols_hyb, r_hyb, false);
                check(native_wide_exp ? (ex_fb > ex_h) : (ex_fb == ex_h),
                      "SMEM override grouped tile budget matches Narrow32 fallback");
                check(ex_fb <= ex_32, "SMEM override extra_bytes <= uncounted 32-col upper bound");
                DevBuf<char> d_ex_fb(ex_fb);
                DevBuf<__nv_bfloat16> dy_fb_e(size_t(a_hyb) * rows_hyb), dy_fb_g(size_t(a_hyb) * rows_hyb);
                efmt->expert_gateup_a8({}, bank_u, rows_hyb, nullptr, r_hyb, {}, {dy_fb_e.p}, true, nullptr, nullptr, sh, d_ex_fb.p);
                ck(cudaDeviceSynchronize());
                run_in_cuda_graph([&](cudaStream_t gs) {
                    efmt->expert_gateup_a8({}, bank_u, rows_hyb, nullptr, r_hyb, {}, {dy_fb_g.p}, true, gs, nullptr, sh, d_ex_fb.p);
                });
                check_bitwise_eq<__nv_bfloat16>(dy_fb_e.get(), u32, "SMEM override grouped eager fallback bitwise mismatch");
                check_bitwise_eq<__nv_bfloat16>(dy_fb_g.get(), u32, "SMEM override grouped graph fallback bitwise mismatch");
            }
        }
    }

    // 2b. Dense 48 KiB (32-col fallback) and 66 KiB (still fits 66.0 KiB dense wide128) SMEM override checks
    //     (eager + CUDA graph capture) across fq3p5, fq5, fq6 (n = 129).
    const std::array<std::pair<GgmlType, uint8_t>, 3> dense_fb_cases = {{
        {GGML_FITQ2_FQ3P5, uint8_t(3)}, {GGML_FITQ2_FQ5, uint8_t(5)}, {GGML_FITQ2_FQ6, kFitqCodeFq6},
    }};
    for (const auto & [gguf_type, code] : dense_fb_cases) {
        const auto * fmt = weight_format(gguf_type);
        const int r = 256, c = 512, n = 129;
        const auto raw = make_v2_payload(code, r, c, true, false, 7600u + code);
        const Mat m = fmt->load(raw, r, c, up, nullptr);
        const auto x = make_inputs(c, n, 7700u + code);
        DevBuf<float> dx(x.size()), dy_w(size_t(n) * r), dy_fb_e(size_t(n) * r), dy_fb_g(size_t(n) * r);
        dx.put(x);
        DevBuf<char> dact(fmt->a8_act_bytes(c, n));
        const A8Act sh = fmt->a8_act_view(dact.p, c, n);
        fmt->act_a8(m, dx.p, n, c, sh, nullptr);
        fmt->project_a8(m, nullptr, dy_w.p, A8OutMode::F32, n, nullptr, nullptr, &sh);
        for (size_t cap_b : {size_t(48u * 1024u), size_t(66u * 1024u)}) {
            ScopedSmemOptinOverride cap(cap_b);
            fmt->project_a8(m, nullptr, dy_fb_e.p, A8OutMode::F32, n, nullptr, nullptr, &sh);
            ck(cudaDeviceSynchronize());
            run_in_cuda_graph([&](cudaStream_t gs) {
                fmt->project_a8(m, nullptr, dy_fb_g.p, A8OutMode::F32, n, gs, nullptr, &sh);
            });
            check_bitwise_eq<float>(dy_w.get(), dy_fb_e.get(), "SMEM override dense eager fallback bitwise mismatch");
            check_bitwise_eq<float>(dy_w.get(), dy_fb_g.get(), "SMEM override dense graph fallback bitwise mismatch");
        }
    }

    // 3. Exact rem==64 vs rem==65 tail boundary (and mixed low-row-block -> Narrow32) with Wide128 bitwise parity.
    {
        const int r = 256, c = 256, n_slots = 12, stride = 70;
        const int cnts_64[n_slots] = {64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64};
        const int cnts_mix[n_slots] = {65, 65, 65, 65, 65, 65, 1, 1, 1, 1, 1, 1};
        const int cnts[n_slots] = {65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65};
        V2GroupedTileStats st_64{}, st_mix{}, st_tr{};
        for (int s = 0; s < n_slots; ++s) {
            st_64.add_slot(cnts_64[s], true);
            st_mix.add_slot(cnts_mix[s], true);
            st_tr.add_slot(cnts[s], true);
        }
        check(v2_plan_grouped_mode(st_64, r / 128, true) == V2GroupedMode::Narrow32 &&
              v2_plan_grouped_mode(st_mix, r / 128, true) == V2GroupedMode::Narrow32 &&
              v2_plan_grouped_mode(st_tr, r / 128, true) == V2GroupedMode::Wide128,
              "rem==64 and mixed low-row-block stay Narrow32; rem==65 selects Wide128");
        const int a_tot_r = int(st_tr.exact_active);
        std::vector<int> ch(cnts, cnts + n_slots), ah(size_t(n_slots) * stride, 0);
        int p = 0;
        for (int s = 0; s < n_slots; ++s)
            for (int i = 0; i < cnts[s]; ++i) ah[size_t(s) * stride + i] = p++;
        std::vector<uint8_t> signs(size_t(c / 8), 0x3Au);
        const auto s0 = make_v2_payload(5, r, c, true, true, 7800u, &signs);
        std::vector<char> bh(size_t(n_slots) * s0.size());
        for (int s = 0; s < n_slots; ++s) std::memcpy(bh.data() + size_t(s) * s0.size(), s0.data(), s0.size());
        const Mat bk{up(bh.data(), bh.size()), GGML_FITQ2_EXPS, r * n_slots, c, nullptr, efmt, nullptr, uint32_t(s0.size())};
        const Mat sd = efmt->load_a8_input(s0, c, up, nullptr);
        const auto xf = make_inputs(c, a_tot_r, 7801u);
        DevBuf<float> dx(xf.size());
        dx.put(xf);
        DevBuf<char> dsh(efmt->a8_act_bytes(c, a_tot_r));
        const A8Act sh = efmt->a8_act_view(dsh.p, c, a_tot_r);
        efmt->act_a8(sd, dx.p, a_tot_r, c, sh, nullptr);
        DevBuf<int> dc(n_slots), da(ah.size());
        dc.put(ch); da.put(ah);
        A8ExpertRoutes rw{nullptr, dc.p, da.p, a_tot_r, 1, n_slots, stride, nullptr, 0, ch.data(), nullptr};
        A8ExpertRoutes r32 = rw;
        r32.host_counts = nullptr;
        DevBuf<char> exw(efmt->expert_a8_extra_bytes(r, c, rw, false)), ex32(efmt->expert_a8_extra_bytes(r, c, r32, false));
        DevBuf<__nv_bfloat16> yw(size_t(a_tot_r) * r), y32(size_t(a_tot_r) * r);
        efmt->expert_gateup_a8({}, bk, r, nullptr, rw, {}, {yw.p}, true, nullptr, nullptr, sh, exw.p);
        efmt->expert_gateup_a8({}, bk, r, nullptr, r32, {}, {y32.p}, true, nullptr, nullptr, sh, ex32.p);
        ck(cudaDeviceSynchronize());
        check_bitwise_eq<__nv_bfloat16>(yw.get(), y32.get(), "tile-ratio Wide128 bitwise mismatch vs 32-col");
    }
}

} // namespace fitq2_test
