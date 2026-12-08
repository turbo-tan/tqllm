#include "nvfp4_mma_experts.cuh"
#include "weight_format.hpp"
#include "quant_kernels.cuh"
#include "gguf.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

void ck(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

template <class T> struct Dev {
    T * p = nullptr;
    size_t n = 0;
    explicit Dev(size_t count) : n(count) { ck(cudaMalloc(&p, std::max<size_t>(1, count) * sizeof(T))); }
    explicit Dev(const std::vector<T> & v) : Dev(v.size()) {
        if (!v.empty()) ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~Dev() { cudaFree(p); }
    void zero() { ck(cudaMemset(p, 0, std::max<size_t>(1, n) * sizeof(T))); }
    std::vector<T> get(size_t count) const {
        std::vector<T> out(count);
        if (count) ck(cudaMemcpy(out.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
};

// Build valid GGML_NVFP4G bytes (per 128 weights: 4B global scale, 8B UE4M3 group scales, 64B E2M1 nibbles).
std::vector<char> make_random_nvfp4g(std::mt19937 & rng, int experts, int rows, int cols) {
    const int blocks_per_row = cols / 128;
    std::vector<char> raw(size_t(experts) * rows * blocks_per_row * 76);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> sc_dist(0x18, 0x2c);  // realistic small positive UE4M3 scales (~0.06..0.37)
    std::uniform_real_distribution<float> g_dist(0.05f, 0.25f);
    for (int e = 0; e < experts; ++e) {
        for (int r = 0; r < rows; ++r) {
            const float g = g_dist(rng);
            for (int b = 0; b < blocks_per_row; ++b) {
                uint8_t * blk = reinterpret_cast<uint8_t *>(raw.data()) + ((size_t(e) * rows + r) * blocks_per_row + b) * 76;
                std::memcpy(blk, &g, 4);
                for (int s = 0; s < 8; ++s) blk[4 + s] = uint8_t(sc_dist(rng));
                for (int q = 0; q < 64; ++q) blk[12 + q] = uint8_t(byte_dist(rng));
            }
        }
    }
    return raw;
}

void run_test(bool tiled) {
    if (!tqllm_cuda::nvfp4_mma_available()) {
        std::printf("nvfp4_mma_experts (tiled=%d): SKIP (no sm_120/121 FP4 MMA)\n", int(tiled));
        return;
    }
    tqllm_cuda::set_tiled_experts(tiled);
    const auto * fmt = tqllm::weight_format(tqllm::GGML_NVFP4G);
    if (!fmt) throw std::runtime_error("GGML_NVFP4G format missing");

    std::mt19937 rng(tiled ? 777 : 778);
    const int E = 12, W = 12, n = 130, topk = 4, A = n * topk;
    const int H = 256, FF = 128;

    auto raw_g = make_random_nvfp4g(rng, E, FF, H);
    auto raw_u = make_random_nvfp4g(rng, E, FF, H);
    auto raw_d = make_random_nvfp4g(rng, E, H, FF);

    std::vector<std::unique_ptr<Dev<char>>> owned;
    tqllm::Upload up = [&](const void * h, size_t nb) {
        owned.push_back(std::make_unique<Dev<char>>(nb));
        ck(cudaMemcpy(owned.back()->p, h, nb, cudaMemcpyHostToDevice));
        return static_cast<const void *>(owned.back()->p);
    };
    tqllm::Mat mg = fmt->load(raw_g, E * FF, H, up, nullptr);
    tqllm::Mat mu = fmt->load(raw_u, E * FF, H, up, nullptr);
    tqllm::Mat md = fmt->load(raw_d, E * H, FF, up, nullptr);
    if (tiled) {
        tqllm_cuda::tile_expert_rows_device(const_cast<char *>(static_cast<const char *>(mg.p)), E, FF, H, 16, nullptr);
        tqllm_cuda::tile_expert_rows_device(const_cast<char *>(static_cast<const char *>(mu.p)), E, FF, H, 16, nullptr);
        tqllm_cuda::tile_expert_rows_device(const_cast<char *>(static_cast<const char *>(md.p)), E, H, FF, 16, nullptr);
    }

    // Build routing with empty slots, partial tiles (<64), and multi-tile (>64) slots.
    std::vector<int> counts(W, 0);
    std::vector<int> assign_slot(A);
    std::uniform_int_distribution<int> edist(0, W - 3);  // leave last 2 experts empty
    for (int a = 0; a < A; ++a) {
        int sl = edist(rng);
        assign_slot[a] = sl;
        ++counts[sl];
    }
    const int cap = std::max(1, *std::max_element(counts.begin(), counts.end()));
    std::vector<int> groups(size_t(W) * cap, 0), fill(W, 0);
    for (int a = 0; a < A; ++a) {
        const int sl = assign_slot[a];
        groups[size_t(sl) * cap + fill[sl]++] = a;
    }

    std::vector<__half> xh(size_t(n) * H);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto & v : xh) v = __float2half_rn(nd(rng));

    Dev<__half> d_x(xh);
    Dev<int> d_counts(counts), d_groups(groups);

    // Reference: existing k_expert_gemm (FP16 activation) + SwiGLU.
    Dev<__nv_bfloat16> ref_eg(size_t(A) * FF), ref_eu(size_t(A) * FF), ref_ed(size_t(A) * H);
    Dev<__half> ref_ax(size_t(A) * FF);
    ref_eg.zero(); ref_eu.zero(); ref_ed.zero();
    mg.fmt->expert_gemm(mg, d_x.p, ref_eg.p, FF, d_counts.p, d_groups.p, cap, W, topk, false, nullptr);
    mu.fmt->expert_gemm(mu, d_x.p, ref_eu.p, FF, d_counts.p, d_groups.p, cap, W, topk, false, nullptr);
    const auto h_eg = ref_eg.get(size_t(A) * FF), h_eu = ref_eu.get(size_t(A) * FF);
    std::vector<__half> h_ax(size_t(A) * FF);
    for (size_t i = 0; i < h_ax.size(); ++i) {
        const float g = __bfloat162float(h_eg[i]), u = __bfloat162float(h_eu[i]);
        h_ax[i] = __float2half_rn((g / (1.0f + std::exp(-g))) * u);
    }
    ck(cudaMemcpy(ref_ax.p, h_ax.data(), h_ax.size() * sizeof(__half), cudaMemcpyHostToDevice));
    md.fmt->expert_gemm(md, ref_ax.p, ref_ed.p, H, d_counts.p, d_groups.p, cap, W, topk, true, nullptr);
    const auto ref_out = ref_ed.get(size_t(A) * H);

    // Test: native SM121 W4A4 grouped path.
    Dev<uint8_t> xcodes(size_t(n) * H / 2), xscales(size_t(n) * H / 16);
    Dev<float> xrow(n);
    Dev<uint8_t> acodes(size_t(A) * FF / 2), ascales(size_t(A) * FF / 16);
    Dev<__nv_bfloat16> test_ed(size_t(A) * H);
    test_ed.zero();
    const int max_tiles = (A + 127) / 128 + W;
    Dev<int> tile_slot(max_tiles), tile_j0(max_tiles), tile_total(1);

    tqllm_cuda::nvfp4_quantize_act_h(d_x.p, n, H, xcodes.p, xscales.p, xrow.p, nullptr);
    tqllm_cuda::nvfp4_build_slot_tiles(d_counts.p, W, 128, tile_slot.p, tile_j0.p, tile_total.p, nullptr);
    tqllm_cuda::nvfp4_grouped_gateup_q(static_cast<const uint8_t *>(mg.p), mg.aux,
                                       static_cast<const uint8_t *>(mu.p), mu.aux,
                                       FF, H, tiled, xcodes.p, xscales.p, xrow.p, topk,
                                       d_counts.p, d_groups.p, cap, W,
                                       tile_slot.p, tile_j0.p, max_tiles, tile_total.p,
                                       acodes.p, ascales.p, nullptr);
    tqllm_cuda::nvfp4_grouped_down(static_cast<const uint8_t *>(md.p), md.aux,
                                   H, FF, tiled, acodes.p, ascales.p, nullptr,
                                   d_counts.p, d_groups.p, cap, W,
                                   tile_slot.p, tile_j0.p, max_tiles, tile_total.p,
                                   test_ed.p, nullptr);
    ck(cudaDeviceSynchronize());
    const auto got_out = test_ed.get(size_t(A) * H);

    double se = 0.0, ss = 0.0;
    for (size_t i = 0; i < got_out.size(); ++i) {
        const double r = __bfloat162float(ref_out[i]);
        const double g = __bfloat162float(got_out[i]);
        if (!std::isfinite(r) || !std::isfinite(g)) throw std::runtime_error("non-finite output in nvfp4_mma_experts");
        se += (r - g) * (r - g);
        ss += r * r;
    }
    const double rel_rms = std::sqrt(se / std::max(ss, 1e-12));
    std::printf("nvfp4_mma_experts (tiled=%d): rel_rms=%.4f (ss=%.2f) ref0=%.4f got0=%.4f\n",
                int(tiled), rel_rms, ss, double(__bfloat162float(ref_out[0])), double(__bfloat162float(got_out[0])));
    std::fflush(stdout);
    // W4A4 quantizes activations twice (input + SwiGLU); ~10-16% rel RMS is expected vs W4A16.
    if (!std::isfinite(rel_rms) || ss < 0.01 || rel_rms > 0.22) throw std::runtime_error("nvfp4_mma_experts relative RMS too large");
    // Verify compacted FP16-activation NVFP4 grouped GEMM parity vs u4h_gemm_k reference.
    Dev<__nv_bfloat16> fp16_ed(size_t(A) * H), ref2_ed(size_t(A) * H);
    fp16_ed.zero(); ref2_ed.zero();
    tqllm_cuda::nvfp4_fp16_grouped(static_cast<const uint8_t *>(md.p), md.aux, H, FF, tiled,
                                   ref_ax.p, fp16_ed.p, d_counts.p, d_groups.p, cap, W, topk, true, nullptr);
    tqllm_cuda::k_expert_gemm(16, static_cast<const uint8_t *>(md.p), md.aux, ref_ax.p, ref2_ed.p,
                              H, FF, d_counts.p, d_groups.p, cap, W, topk, true, nullptr);
    ck(cudaDeviceSynchronize());
    const auto fp16_got = fp16_ed.get(size_t(A) * H), fp16_ref = ref2_ed.get(size_t(A) * H);
    double fse = 0.0, fss = 0.0;
    for (size_t i = 0; i < fp16_got.size(); ++i) {
        const double r = __bfloat162float(fp16_ref[i]), g = __bfloat162float(fp16_got[i]);
        fse += (r - g) * (r - g); fss += r * r;
    }
    const double fp16_rms = std::sqrt(fse / std::max(fss, 1e-12));
    std::printf("nvfp4_fp16_grouped (tiled=%d): rel_rms=%.6f\n", int(tiled), fp16_rms);
    if (!std::isfinite(fp16_rms) || fp16_rms > 0.01) throw std::runtime_error("nvfp4_fp16_grouped parity mismatch");
    if (tiled) {
        const int bn_A = 16384 * 8, bn_W = 256, bn_n = 16384;
        const int bH = 2048, bFF = 512;
        std::vector<int> bc(bn_W, bn_A / bn_W), bg(size_t(bn_W) * (bn_A / bn_W));
        for (int s = 0; s < bn_W; ++s) for (int i = 0; i < bn_A / bn_W; ++i) bg[size_t(s) * (bn_A / bn_W) + i] = i * bn_W + s;
        Dev<int> dbc(bc), dbg(bg), dts((bn_A + 127) / 128 + bn_W), dtj((bn_A + 127) / 128 + bn_W), dtt(1);
        Dev<uint8_t> dwg(size_t(bn_W) * bFF * bH / 2), dawg(size_t(bn_W) * bFF * ((bH >> 4) + 4));
        Dev<uint8_t> dwu(size_t(bn_W) * bFF * bH / 2), dawu(size_t(bn_W) * bFF * ((bH >> 4) + 4));
        Dev<uint8_t> dwd(size_t(bn_W) * bH * bFF / 2), dawd(size_t(bn_W) * bH * ((bFF >> 4) + 4));
        cudaMemset(dwg.p, 0x21, dwg.n); cudaMemset(dawg.p, 0x38, dawg.n);
        cudaMemset(dwu.p, 0x21, dwu.n); cudaMemset(dawu.p, 0x38, dawu.n);
        cudaMemset(dwd.p, 0x21, dwd.n); cudaMemset(dawd.p, 0x38, dawd.n);
        Dev<uint8_t> dxc(size_t(bn_n) * bH / 2), dxs(size_t(bn_n) * bH / 16), dac(size_t(bn_A) * bFF / 2), das(size_t(bn_A) * bFF / 16);
        Dev<float> dxr(bn_n); Dev<__nv_bfloat16> ded(size_t(bn_A) * bH);
        const int mt = (bn_A + 127) / 128 + bn_W;
        tqllm_cuda::nvfp4_build_slot_tiles(dbc.p, bn_W, 128, dts.p, dtj.p, dtt.p, nullptr);
        cudaEvent_t e0, e1; ck(cudaEventCreate(&e0)); ck(cudaEventCreate(&e1));
        tqllm_cuda::nvfp4_grouped_gateup_q(dwg.p, dawg.p, dwu.p, dawu.p, bFF, bH, true, dxc.p, dxs.p, dxr.p, 8,
                                           dbc.p, dbg.p, bn_A / bn_W, bn_W, dts.p, dtj.p, mt, dtt.p, dac.p, das.p, nullptr, 128);
        ck(cudaEventRecord(e0));
        for (int r = 0; r < 5; ++r)
            tqllm_cuda::nvfp4_grouped_gateup_q(dwg.p, dawg.p, dwu.p, dawu.p, bFF, bH, true, dxc.p, dxs.p, dxr.p, 8,
                                               dbc.p, dbg.p, bn_A / bn_W, bn_W, dts.p, dtj.p, mt, dtt.p, dac.p, das.p, nullptr, 128);
        ck(cudaEventRecord(e1)); ck(cudaEventSynchronize(e1));
        float ms = 0; ck(cudaEventElapsedTime(&ms, e0, e1));
        std::printf("bench gu bn=128 (BK=128, MT=2): %.3f ms\n", ms / 5.f);
        tqllm_cuda::nvfp4_grouped_down(dwd.p, dawd.p, bH, bFF, true, dac.p, das.p, nullptr,
                                       dbc.p, dbg.p, bn_A / bn_W, bn_W, dts.p, dtj.p, mt, dtt.p, ded.p, nullptr, 128);
        ck(cudaEventRecord(e0));
        for (int r = 0; r < 5; ++r)
            tqllm_cuda::nvfp4_grouped_down(dwd.p, dawd.p, bH, bFF, true, dac.p, das.p, nullptr,
                                           dbc.p, dbg.p, bn_A / bn_W, bn_W, dts.p, dtj.p, mt, dtt.p, ded.p, nullptr, 128);
        ck(cudaEventRecord(e1)); ck(cudaEventSynchronize(e1));
        ck(cudaEventElapsedTime(&ms, e0, e1));
        std::printf("bench down bn=128 (BK=128, MT=2): %.3f ms\n", ms / 5.f);
        const int mt64 = (bn_A + 63) / 64 + bn_W;
        Dev<int> dts64(mt64), dtj64(mt64);
        tqllm_cuda::nvfp4_build_slot_tiles(dbc.p, bn_W, 64, dts64.p, dtj64.p, dtt.p, nullptr);
        tqllm_cuda::nvfp4_grouped_gateup_q(dwg.p, dawg.p, dwu.p, dawu.p, bFF, bH, true, dxc.p, dxs.p, dxr.p, 8,
                                           dbc.p, dbg.p, bn_A / bn_W, bn_W, dts64.p, dtj64.p, mt64, dtt.p, dac.p, das.p, nullptr, 64);
        ck(cudaEventRecord(e0));
        for (int r = 0; r < 5; ++r)
            tqllm_cuda::nvfp4_grouped_gateup_q(dwg.p, dawg.p, dwu.p, dawu.p, bFF, bH, true, dxc.p, dxs.p, dxr.p, 8,
                                               dbc.p, dbg.p, bn_A / bn_W, bn_W, dts64.p, dtj64.p, mt64, dtt.p, dac.p, das.p, nullptr, 64);
        ck(cudaEventRecord(e1)); ck(cudaEventSynchronize(e1));
        ck(cudaEventElapsedTime(&ms, e0, e1));
        std::printf("bench gu bn=64 (BK=128, MT=1): %.3f ms\n", ms / 5.f);
        tqllm_cuda::nvfp4_grouped_down(dwd.p, dawd.p, bH, bFF, true, dac.p, das.p, nullptr,
                                       dbc.p, dbg.p, bn_A / bn_W, bn_W, dts64.p, dtj64.p, mt64, dtt.p, ded.p, nullptr, 64);
        ck(cudaEventRecord(e0));
        for (int r = 0; r < 5; ++r)
            tqllm_cuda::nvfp4_grouped_down(dwd.p, dawd.p, bH, bFF, true, dac.p, das.p, nullptr,
                                           dbc.p, dbg.p, bn_A / bn_W, bn_W, dts64.p, dtj64.p, mt64, dtt.p, ded.p, nullptr, 64);
        ck(cudaEventRecord(e1)); ck(cudaEventSynchronize(e1));
        ck(cudaEventElapsedTime(&ms, e0, e1));
        std::printf("bench down bn=64 (BK=128, MT=1): %.3f ms\n", ms / 5.f);

        // Verify parity for bn=8 and bn=16 on decode-sized batches and compare vs u4h dedup.
        for (int bnt : {8, 16}) {
            const int mt_s = std::min(A, (A + bnt - 1) / bnt + W);
            Dev<int> ts_s(mt_s), tj_s(mt_s);
            test_ed.zero();
            tqllm_cuda::nvfp4_build_slot_tiles(d_counts.p, W, bnt, ts_s.p, tj_s.p, tile_total.p, nullptr);
            tqllm_cuda::nvfp4_grouped_gateup_q(static_cast<const uint8_t *>(mg.p), mg.aux,
                                               static_cast<const uint8_t *>(mu.p), mu.aux,
                                               FF, H, tiled, xcodes.p, xscales.p, xrow.p, topk,
                                               d_counts.p, d_groups.p, cap, W,
                                               ts_s.p, tj_s.p, mt_s, tile_total.p,
                                               acodes.p, ascales.p, nullptr, bnt);
            tqllm_cuda::nvfp4_grouped_down(static_cast<const uint8_t *>(md.p), md.aux,
                                           H, FF, tiled, acodes.p, ascales.p, nullptr,
                                           d_counts.p, d_groups.p, cap, W,
                                           ts_s.p, tj_s.p, mt_s, tile_total.p,
                                           test_ed.p, nullptr, bnt);
            ck(cudaDeviceSynchronize());
            const auto g_s = test_ed.get(size_t(A) * H);
            double se_s = 0.0, ss_s = 0.0;
            for (size_t i = 0; i < g_s.size(); ++i) {
                const double r = __bfloat162float(ref_out[i]), g = __bfloat162float(g_s[i]);
                if (!std::isfinite(g)) throw std::runtime_error("non-finite output in small-bn nvfp4_mma_experts");
                se_s += (r - g) * (r - g); ss_s += r * r;
            }
            const double rms_s = std::sqrt(se_s / std::max(ss_s, 1e-12));
            std::printf("nvfp4_mma_experts bn=%d (tiled=%d): rel_rms=%.4f\n", bnt, int(tiled), rms_s);
            if (!std::isfinite(rms_s) || rms_s > 0.22) throw std::runtime_error("small-bn rel_rms too large");
        }

        // Microbench decode verify (n=5, n=8, topk=8, W=256, H=2048, FF=512).
        for (int vn : {5, 8}) {
            const int vA = vn * 8;
            std::vector<int> vc(bn_W, 0), vg(size_t(bn_W) * vn, -1);
            std::vector<int> dm_gu(size_t(vA) * tqllm_cuda::kDedupStride, -1), dm_dn(size_t(vA) * tqllm_cuda::kDedupStride, -1);
            int n_act = 0;
            for (int a = 0; a < vA; ++a) {
                const int e = (a * 37 + 11) % bn_W;
                if (vc[e] == 0) ++n_act;
                vg[size_t(e) * vn + vc[e]++] = a;
            }
            int gg = 0;
            for (int e = 0; e < bn_W; ++e) {
                if (vc[e] == 0) continue;
                int * pgu = dm_gu.data() + gg * tqllm_cuda::kDedupStride;
                int * pdn = dm_dn.data() + gg * tqllm_cuda::kDedupStride;
                pgu[0] = e; pgu[1] = vc[e];
                pdn[0] = e; pdn[1] = vc[e];
                for (int c = 0; c < vc[e]; ++c) {
                    const int a = vg[size_t(e) * vn + c];
                    pgu[2 + c] = a / 8; pgu[2 + tqllm_cuda::kDedupCols + c] = a;
                    pdn[2 + c] = a;     pdn[2 + tqllm_cuda::kDedupCols + c] = a;
                }
                ++gg;
            }
            Dev<int> dvc(vc), dvg(vg), dgu(dm_gu), ddn(dm_dn);
            Dev<__half> dx_h(size_t(vn) * bH), dax_h(size_t(vA) * bFF);
            cudaMemset(dx_h.p, 0, size_t(vn) * bH * sizeof(__half));
            tqllm_cuda::k_expert_matvec_dedup2_swiglu(16, dwg.p, dawg.p, dwu.p, dawu.p, dx_h.p, dax_h.p, bFF, bH, dgu.p, gg, nullptr);
            tqllm_cuda::k_expert_matvec_dedup(16, dwd.p, dawd.p, dax_h.p, ded.p, bH, bFF, ddn.p, gg, nullptr);
            ck(cudaEventRecord(e0));
            for (int r = 0; r < 20; ++r) {
                tqllm_cuda::k_expert_matvec_dedup2_swiglu(16, dwg.p, dawg.p, dwu.p, dawu.p, dx_h.p, dax_h.p, bFF, bH, dgu.p, gg, nullptr);
                tqllm_cuda::k_expert_matvec_dedup(16, dwd.p, dawd.p, dax_h.p, ded.p, bH, bFF, ddn.p, gg, nullptr);
            }
            ck(cudaEventRecord(e1)); ck(cudaEventSynchronize(e1));
            ck(cudaEventElapsedTime(&ms, e0, e1));
            std::printf("bench n=%d (A=%d, active=%d) dedup2+down: %.1f us\n", vn, vA, n_act, ms * 1000.f / 20.f);

            for (int bnt : {32, 16, 8}) {
                const int mt_v = std::min(vA, (vA + bnt - 1) / bnt + bn_W);
                Dev<int> dts_v(mt_v), dtj_v(mt_v);
                auto run_v = [&]() {
                    tqllm_cuda::nvfp4_build_slot_tiles(dvc.p, bn_W, bnt, dts_v.p, dtj_v.p, dtt.p, nullptr);
                    tqllm_cuda::nvfp4_quantize_act_h(dx_h.p, vn, bH, dxc.p, dxs.p, dxr.p, nullptr);
                    tqllm_cuda::nvfp4_grouped_gateup_q(dwg.p, dawg.p, dwu.p, dawu.p, bFF, bH, true, dxc.p, dxs.p, dxr.p, 8,
                                                       dvc.p, dvg.p, vn, bn_W, dts_v.p, dtj_v.p, mt_v, dtt.p, dac.p, das.p, nullptr, bnt);
                    tqllm_cuda::nvfp4_grouped_down(dwd.p, dawd.p, bH, bFF, true, dac.p, das.p, nullptr,
                                                   dvc.p, dvg.p, vn, bn_W, dts_v.p, dtj_v.p, mt_v, dtt.p, ded.p, nullptr, bnt);
                };
                run_v();
                ck(cudaEventRecord(e0));
                for (int r = 0; r < 20; ++r) run_v();
                ck(cudaEventRecord(e1)); ck(cudaEventSynchronize(e1));
                ck(cudaEventElapsedTime(&ms, e0, e1));
                std::printf("bench n=%d (A=%d, active=%d) nvfp4 bn=%d: %.1f us\n", vn, vA, n_act, bnt, ms * 1000.f / 20.f);
            }
        }
        ck(cudaEventDestroy(e0)); ck(cudaEventDestroy(e1));
    }
}

}  // namespace

int main() {
    run_test(false);
    run_test(true);
    std::printf("test-nvfp4-mma-experts: PASS\n");
    return 0;
}
