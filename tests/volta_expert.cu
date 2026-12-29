// Volta grouped MoE expert kernels (volta_expert.hpp) and the dense IQ matvec (volta_gemv.hpp, IQ formats) against a CPU
// reference: the host GGUF dequant of the same blocks times the FP16 activations, FP64 sums. Through the formats' own
// loaders and entry points (on Volta the routed path is the Volta kernel): per-assignment matvec, the paired gate / up
// launch, the dedup maps (verify block) and the prefill GEMM, Qwen3.6-35B-A3B and Flash-Next expert formats. On Volta the
// dedup, paired and GEMM outputs must equal the per-assignment matvec bit for bit. On sm_80+ the routed results are the
// sm_80 kernels'; built with TQLLM_VOLTA_BODIES the Volta kernels also run there and are compared with them.
#include "common.cuh"
#include "device_caps.hpp"
#include "formats/weight/dequant.hpp"
#include "formats/weight/fnt.cuh"
#include "formats/weight/quant_kernels.cuh"
#include "formats/weight/volta_expert.hpp"
#include "formats/weight/volta_gemv.hpp"
#include "formats/weight/weight_format.hpp"
#include "moe_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
std::mt19937 rng(4242);
int failures = 0;
std::vector<void *> allocs;
void * dmalloc(size_t n) { void * p = nullptr; cudaMalloc(&p, n); allocs.push_back(p); return p; }
const void * upload(const void * h, size_t n) { void * p = dmalloc(n); cudaMemcpy(p, h, n, cudaMemcpyHostToDevice); return p; }
template <class T> T * dev(const std::vector<T> & v) { return static_cast<T *>(const_cast<void *>(upload(v.data(), v.size() * sizeof(T)))); }
uint16_t hbits(float f) { const __half h = __float2half(f); uint16_t b; std::memcpy(&b, &h, 2); return b; }
std::vector<float> down_bf(const __nv_bfloat16 * d, size_t n) {
    std::vector<__nv_bfloat16> h(n);
    cudaMemcpy(h.data(), d, n * 2, cudaMemcpyDeviceToHost);
    std::vector<float> f(n);
    for (size_t i = 0; i < n; ++i) f[i] = __bfloat162float(h[i]);
    return f;
}

struct Fmt { uint32_t type; const char * name; int bytes, bw, d_off; };
// block bytes, weights per block, offset of the FP16 d that must be finite
const Fmt kFmts[] = {{12, "Q4_K", 144, 256, 0}, {13, "Q5_K", 176, 256, 0}, {14, "Q6_K", 210, 256, 208}, {8, "Q8_0", 34, 32, 0},
                     {6, "Q5_0", 22, 32, 0}, {7, "Q5_1", 24, 32, 0},
                     {23, "IQ4_XS", 136, 256, 0}, {20, "IQ4_NL", 18, 32, 0}, {18, "IQ3_XXS", 98, 256, 0},
                     {21, "IQ3_S", 110, 256, 0}, {22, "IQ2_S", 82, 256, 0},
                     {334, "FNT4/512", 130, 512, 0}, {335, "FNT5/512", 162, 512, 0},
                     {336, "FNT6/512", 194, 512, 0}, {337, "FNT7/512", 226, 512, 0},
                     {331, "FNT5/640", 202, 640, 0}, {339, "FNT5X/640", 202, 640, 0},
                     {306, "TQT-experts", 66, 128, 0}};

std::vector<char> raw_blocks(const Fmt & f, int64_t nblk) {
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> sc(0.002f, 0.02f);
    std::vector<char> r(size_t(nblk) * f.bytes);
    for (auto & b : r) b = char(byte(rng));
    for (int64_t b = 0; b < nblk; ++b) {
        char * p = r.data() + b * f.bytes;
        auto set = [&](int off, float v) { const uint16_t h = hbits(v); std::memcpy(p + off, &h, 2); };
        set(f.d_off, f.type == 14 ? sc(rng) / 8 : f.type == 8 || f.type == 20 || f.type == 6 || f.type == 7 ? sc(rng) / 8 : sc(rng) / 4);
        if (f.type == 12 || f.type == 13 || f.type == 7) set(2, sc(rng));
        if (f.type == 14)
            for (int j = 192; j < 208; ++j) p[j] = char(1 + byte(rng) % 32);
    }
    return r;
}

double rel_rms(const std::vector<float> & got, const std::vector<double> & want) {
    double se = 0, sr = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) return 1e9;
        se += (got[i] - want[i]) * (got[i] - want[i]), sr += want[i] * want[i];
    }
    return std::sqrt(se / std::max(sr, 1e-30));
}
void check(bool ok, const std::string & what, double v) {
    std::printf("%-62s %10.3g  %s\n", what.c_str(), v, ok ? "OK" : "FAIL");
    if (!ok) ++failures;
}

void test_format(const Fmt & f) {
    const int E = 6, rows = 48, k = f.bw == 640 ? 640 : 512, n = 7, topk = 3, A = n * topk;
    const int bpr = k / f.bw;
    const tqllm::WeightFormat * wf = tqllm::expert_weight_format(f.type);
    const auto rawg = raw_blocks(f, int64_t(E) * rows * bpr), rawu = raw_blocks(f, int64_t(E) * rows * bpr);
    auto up = [](const void * h, size_t s) { return upload(h, s); };
    const tqllm::Mat g = wf->load(rawg, E * rows, k, up, nullptr), u = wf->load(rawu, E * rows, k, up, nullptr);
    const tqllm::WeightFormat * rf = g.fmt;  // the loader's runtime format (K4, K5, Iq4n, ...)
    const int u4h = rf->u4h_id();
    if (!tqllm::has_mma_m16n8() && u4h >= 0 && !tqllm_cuda::volta::ex_supported(u4h)) {
        std::printf("%s: no Volta expert kernel (u4h %d)\n", f.name, u4h);
        ++failures;
        return;
    }
    std::vector<float> Wg(size_t(E) * rows * k), Wu(Wg.size());
    tqllm::dequantize_host(f.type, rawg.data(), Wg.data(), int64_t(Wg.size()));
    tqllm::dequantize_host(f.type, rawu.data(), Wu.data(), int64_t(Wu.size()));
    if (f.type == 306) {  // TQT dequantize_host is in Tq4Rot128; TqtExperts runs in Basis::Plain
        static const uint32_t kS1[4] = {0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u};
        auto unrot = [&](float * v) {
            for (int h = 1; h < 128; h *= 2)
                for (int i = 0; i < 128; ++i)
                    if (!(i & h)) { const float a = v[i], c = v[i + h]; v[i] = a + c; v[i + h] = a - c; }
            for (int i = 0; i < 128; ++i)
                v[i] = v[i] * 0.08838834764831845f * ((kS1[i >> 5] >> (i & 31)) & 1u ? -1.f : 1.f);
        };
        for (size_t off = 0; off < Wg.size(); off += 128) unrot(Wg.data() + off), unrot(Wu.data() + off);
    }
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<__half> x(size_t(A) * k);
    for (auto & v : x) v = __float2half(nd(rng));
    std::vector<int> ids(A);
    for (int t = 0; t < n; ++t)
        for (int s = 0; s < topk; ++s) ids[size_t(t) * topk + s] = (t * 2 + s * (t % 3 + 1)) % E;
    const __half * dx = dev(x);
    const int * di = dev(ids);
    auto * y1 = static_cast<__nv_bfloat16 *>(dmalloc(size_t(A) * rows * 2)), * y2 = static_cast<__nv_bfloat16 *>(dmalloc(size_t(A) * rows * 2));
    auto * yg = static_cast<__nv_bfloat16 *>(dmalloc(size_t(A) * rows * 2)), * yu = static_cast<__nv_bfloat16 *>(dmalloc(size_t(A) * rows * 2));
    auto ref = [&](const std::vector<float> & W, bool per_expert) {
        std::vector<double> r(size_t(A) * rows);
        for (int a = 0; a < A; ++a) {
            const __half * xc = x.data() + size_t(per_expert ? a : a / topk) * k;
            for (int row = 0; row < rows; ++row) {
                const float * w = W.data() + (size_t(ids[a]) * rows + row) * k;
                double s = 0;
                for (int e = 0; e < k; ++e) s += double(w[e]) * __half2float(xc[e]);
                r[size_t(a) * rows + row] = s;
            }
        }
        return r;
    };
    const auto rg = ref(Wg, false), rgp = ref(Wg, true), ru = ref(Wu, false);
    const double tol = 6e-3;  // FP16 weights, BF16 output
    const std::string nm = std::string(f.name) + " (u4h " + std::to_string(u4h) + ")";
    cudaStream_t s = nullptr;

    rf->expert_matvec(g, dx, y1, rows, di, n, topk, false, s);
    const auto m1 = down_bf(y1, size_t(A) * rows);
    check(rel_rms(m1, rg) < tol, nm + " expert matvec vs CPU (rel RMS)", rel_rms(m1, rg));
    rf->expert_matvec(g, dx, y2, rows, di, n, topk, true, s);
    const auto m2 = down_bf(y2, size_t(A) * rows);
    check(rel_rms(m2, rgp) < tol, nm + " expert matvec, input per assignment", rel_rms(m2, rgp));

    if (u4h >= 0 || rf->has_expert_dedup()) {
        rf->expert_matvec2(g, u, dx, yg, yu, rows, di, n, topk, s);
        const auto pg = down_bf(yg, size_t(A) * rows), pu = down_bf(yu, size_t(A) * rows);
        check(rel_rms(pu, ru) < tol, nm + " paired gate / up (up) vs CPU", rel_rms(pu, ru));
        if (!tqllm::has_mma_m16n8()) check(pg == m1, nm + " paired gate == matvec, bits", 0);

        // dedup maps: one group per distinct expert, its assignments as columns (<= kDedupCols), the input token per column
        std::vector<int> dm;
        std::map<int, std::vector<int>> by;
        for (int a = 0; a < A; ++a) by[ids[a]].push_back(a);
        int ng = 0;
        for (auto & [e, as] : by)
            for (size_t c0 = 0; c0 < as.size(); c0 += tqllm_cuda::kDedupCols) {
                std::vector<int> grp(tqllm_cuda::kDedupStride, 0);
                const int nc = int(std::min<size_t>(tqllm_cuda::kDedupCols, as.size() - c0));
                grp[0] = e, grp[1] = nc;
                for (int c = 0; c < nc; ++c) grp[2 + c] = as[c0 + c] / topk, grp[2 + tqllm_cuda::kDedupCols + c] = as[c0 + c];
                dm.insert(dm.end(), grp.begin(), grp.end());
                ++ng;
            }
        const int * dd = dev(dm);
        cudaMemset(yg, 0, size_t(A) * rows * 2), cudaMemset(yu, 0, size_t(A) * rows * 2);
        rf->expert_matvec_dedup2(g, u, dx, yg, yu, rows, dd, ng, s);
        const auto dg = down_bf(yg, size_t(A) * rows);
        check(rel_rms(dg, rg) < tol, nm + " dedup gate / up (" + std::to_string(ng) + " groups) vs CPU", rel_rms(dg, rg));
        if (!tqllm::has_mma_m16n8()) check(dg == m1, nm + " dedup == matvec, bits", 0);
    }

    // prefill GEMM: 70 tokens x topk over the experts
    const int np = 70, Ap = np * topk;
    std::vector<int> pid(Ap);
    for (int a = 0; a < Ap; ++a) pid[size_t(a)] = int((a * 7 + a / topk) % E);
    std::vector<__half> xp(size_t(np) * k);
    for (auto & v : xp) v = __float2half(nd(rng));
    const int * dpid = dev(pid);
    const __half * dxp = dev(xp);
    int * counts = static_cast<int *>(dmalloc(E * 4)), * groups = static_cast<int *>(dmalloc(size_t(E) * np * 4));
    tqllm_cuda::moe_group(dpid, counts, groups, E, np, topk, s);
    auto * yp = static_cast<__nv_bfloat16 *>(dmalloc(size_t(Ap) * rows * 2)), * ym = static_cast<__nv_bfloat16 *>(dmalloc(size_t(Ap) * rows * 2));
    if (rf->expert_gemm(g, dxp, yp, rows, counts, groups, np, E, topk, false, s)) {
        const auto pgm = down_bf(yp, size_t(Ap) * rows);
        std::vector<double> want(size_t(Ap) * rows);
        for (int a = 0; a < Ap; ++a)
            for (int row = 0; row < rows; ++row) {
                const float * w = Wg.data() + (size_t(pid[a]) * rows + row) * k;
                double sacc = 0;
                for (int e = 0; e < k; ++e) sacc += double(w[e]) * __half2float(xp[size_t(a / topk) * k + e]);
                want[size_t(a) * rows + row] = sacc;
            }
        check(rel_rms(pgm, want) < tol, nm + " expert GEMM (70 tokens) vs CPU", rel_rms(pgm, want));
        if (!tqllm::has_mma_m16n8()) {
            rf->expert_matvec(g, dxp, ym, rows, dpid, np, topk, false, s);
            const auto pm = down_bf(ym, size_t(Ap) * rows);
            if (rf->u4h_id() >= 0) {
                check(pgm == pm, nm + " GEMM == matvec, bits", 0);
            } else {
                std::vector<double> mv_d(pm.size());
                for (size_t i = 0; i < pm.size(); ++i) mv_d[i] = __bfloat162float(pm[i]);
                check(rel_rms(pgm, mv_d) < tol, nm + " GEMM vs matvec (rel RMS)", rel_rms(pgm, mv_d));
            }
        }
    } else {
        check(tqllm::has_mma_m16n8(), nm + " expert GEMM available", 0);
    }

    // dense matvec of one expert (the format's own entry point; item 2 for the IQ formats)
    tqllm::Mat one = g;
    one.rows = rows;
    auto * yd = static_cast<__nv_bfloat16 *>(dmalloc(size_t(3) * rows * 2));
    rf->matvec(one, dx, yd, 3, s);
    std::vector<double> wd(size_t(3) * rows);
    for (int c = 0; c < 3; ++c)
        for (int row = 0; row < rows; ++row) {
            double sacc = 0;
            for (int e = 0; e < k; ++e) sacc += double(Wg[size_t(row) * k + e]) * __half2float(x[size_t(c) * k + e]);
            wd[size_t(c) * rows + row] = sacc;
        }
    const auto md = down_bf(yd, size_t(3) * rows);
    check(rel_rms(md, wd) < 2e-2, nm + " dense matvec (3 columns) vs CPU", rel_rms(md, wd));

#ifdef TQLLM_VOLTA_BODIES
    if (tqllm::has_mma_m16n8() && tqllm_cuda::volta::ex_supported(u4h)) {  // Volta kernels vs the sm_80 ones on this GPU
        tqllm_cuda::volta::ex_matvec(u4h, static_cast<const uint8_t *>(g.p), g.aux, nullptr, nullptr, dx, y2, nullptr, rows, k, di, A, topk,
                                     false, false, s);
        const auto vm = down_bf(y2, size_t(A) * rows);
        std::vector<double> m1d(m1.begin(), m1.end());
        check(rel_rms(vm, m1d) < tol, nm + " Volta matvec vs sm_80 matvec", rel_rms(vm, m1d));
        check(rel_rms(vm, rg) < tol, nm + " Volta matvec vs CPU", rel_rms(vm, rg));
        tqllm_cuda::volta::ex_gemm(u4h, static_cast<const uint8_t *>(g.p), g.aux, dxp, ym, rows, k, counts, groups, np, E, topk, false, s);
        const auto vg = down_bf(ym, size_t(Ap) * rows);
        tqllm_cuda::volta::ex_matvec(u4h, static_cast<const uint8_t *>(g.p), g.aux, nullptr, nullptr, dxp, yp, nullptr, rows, k, dpid, Ap,
                                     topk, false, false, s);
        check(vg == down_bf(yp, size_t(Ap) * rows), nm + " Volta GEMM == Volta matvec, bits", 0);
    }
#endif
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("%s: CUDA error %s\n", f.name, cudaGetErrorString(cudaGetLastError()));
        ++failures;
    }
}

void test_volta_tc_prefill() {
    if (tqllm::has_mma_m16n8()) return;
    struct Trip { Fmt g, u, d; const char * label; };
    const Fmt kQ4K{12, "Q4_K", 144, 256, 0}, kQ5K{13, "Q5_K", 176, 256, 0}, kQ6K{14, "Q6_K", 210, 256, 208};
    const Fmt kQ8{8, "Q8_0", 34, 32, 0}, kIq4x{23, "IQ4_XS", 136, 256, 0}, kIq4n{20, "IQ4_NL", 18, 32, 0};
    const Fmt kIq3x{18, "IQ3_XXS", 98, 256, 0}, kIq3s{21, "IQ3_S", 110, 256, 0}, kIq2s{22, "IQ2_S", 82, 256, 0};
    const Trip trips[] = {
        {kIq4x, kIq4x, kQ4K, "UD-IQ4_XS (IQ4_XS+Q4_K)"},
        {kQ8, kQ8, kQ8, "UD-Q8_K_XL (Q8_0)"},
        {kQ5K, kQ5K, kQ5K, "Q5_K"},
        {kIq3s, kIq3x, kIq2s, "IQ3_S+IQ3_XXS+IQ2_S"},
        {kQ6K, kQ4K, kIq4n, "Q6_K+Q4_K+IQ4_NL"},
    };
    const int E = 6, ff = 256, h = 512, np = 70, topk = 3, A = np * topk;
    std::normal_distribution<float> nd(0.f, 0.125f);
    std::vector<__half> x(size_t(np) * h);
    for (auto & v : x) v = __float2half(nd(rng));
    std::vector<int> pid(A);
    for (int a = 0; a < A; ++a) pid[size_t(a)] = int((a * 5 + a / topk) % E);
    const __half * dx = dev(x);
    const int * dpid = dev(pid);
    int * d_cnts = static_cast<int *>(dmalloc(E * 4)), * d_grps = static_cast<int *>(dmalloc(size_t(E) * np * 4));
    tqllm_cuda::moe_group(dpid, d_cnts, d_grps, E, np, topk, nullptr);
    std::vector<int> h_cnts(E);
    cudaMemcpy(h_cnts.data(), d_cnts, E * 4, cudaMemcpyDeviceToHost);
    auto * ed = static_cast<__nv_bfloat16 *>(dmalloc(size_t(A) * h * 2));
    cublasHandle_t handle = nullptr;
    cublasCreate(&handle);
    auto up = [](const void * p, size_t s) { return upload(p, s); };
    for (const auto & tr : trips) {
        const auto rg_raw = raw_blocks(tr.g, int64_t(E) * ff * (h / tr.g.bw));
        const auto ru_raw = raw_blocks(tr.u, int64_t(E) * ff * (h / tr.u.bw));
        const auto rd_raw = raw_blocks(tr.d, int64_t(E) * h * (ff / tr.d.bw));
        const tqllm::Mat mg = tqllm::expert_weight_format(tr.g.type)->load(rg_raw, E * ff, h, up, nullptr);
        const tqllm::Mat mu = tqllm::expert_weight_format(tr.u.type)->load(ru_raw, E * ff, h, up, nullptr);
        const tqllm::Mat md = tqllm::expert_weight_format(tr.d.type)->load(rd_raw, E * h, ff, up, nullptr);
        std::vector<float> Wg(size_t(E) * ff * h), Wu(Wg.size()), Wd(size_t(E) * h * ff);
        tqllm::dequantize_host(tr.g.type, rg_raw.data(), Wg.data(), int64_t(Wg.size()));
        tqllm::dequantize_host(tr.u.type, ru_raw.data(), Wu.data(), int64_t(Wu.size()));
        tqllm::dequantize_host(tr.d.type, rd_raw.data(), Wd.data(), int64_t(Wd.size()));
        std::vector<double> want(size_t(A) * h, 0.0);
        for (int a = 0; a < A; ++a) {
            const int e = pid[size_t(a)], tok = a / topk;
            std::vector<double> mid(ff);
            for (int r = 0; r < ff; ++r) {
                double sg = 0, su = 0;
                for (int c = 0; c < h; ++c) {
                    const double xv = __half2float(x[size_t(tok) * h + c]);
                    sg += double(Wg[(size_t(e) * ff + r) * h + c]) * xv;
                    su += double(Wu[(size_t(e) * ff + r) * h + c]) * xv;
                }
                mid[size_t(r)] = (sg / (1.0 + std::exp(-sg))) * su;
            }
            for (int r = 0; r < h; ++r) {
                double sd = 0;
                for (int c = 0; c < ff; ++c) sd += double(Wd[(size_t(e) * h + r) * ff + c]) * mid[size_t(c)];
                want[size_t(a) * h + r] = sd;
            }
        }
        cudaMemset(ed, 0, size_t(A) * h * 2);
        const bool ok = tqllm_cuda::volta::ex_volta_prefill_pass(handle,
            mg.fmt->u4h_id(), static_cast<const uint8_t *>(mg.p), mg.aux,
            mu.fmt->u4h_id(), static_cast<const uint8_t *>(mu.p), mu.aux,
            md.fmt->u4h_id(), static_cast<const uint8_t *>(md.p), md.aux,
            dx, ed, ff, h, topk, h_cnts.data(), d_grps, np, E, nullptr);
        check(ok, std::string("TC prefill pass ran: ") + tr.label, ok ? 0.0 : 1.0);
        const auto got = down_bf(ed, size_t(A) * h);
        const double err = rel_rms(got, want);
        check(err < 6e-3, std::string("TC prefill pass vs CPU (rel RMS): ") + tr.label, err);
    }
    cublasDestroy(handle);
}

// An expert's output must not depend on the experts that share its pass (--exact on: the banks' contents decide which
// experts a prefill pass holds, so the old bucketed pass changed the text with the request history). Each expert alone in
// a pass gives the same bits as all experts together, at the model's shapes (Qwen4-35B-A3B: h 2048, ff 512).
void test_volta_tc_prefill_invariant() {
    if (tqllm::has_mma_m16n8()) return;
    const Fmt kQ4K{12, "Q4_K", 144, 256, 0}, kIq4x{23, "IQ4_XS", 136, 256, 0};
    const int E = 8, ff = 512, h = 2048, topk = 2;
    const int want_cnt[E] = {300, 150, 75, 70, 40, 36, 20, 9};  // 70 / 36 share a bucket with 75 / 40 in the old pass
    std::vector<int> pid;
    for (int e = 0; e < E; ++e) for (int i = 0; i < want_cnt[e]; ++i) pid.push_back(e);
    if (pid.size() % topk) pid.push_back(0);
    std::shuffle(pid.begin(), pid.end(), rng);
    const int A = int(pid.size()), np = A / topk;
    std::normal_distribution<float> nd(0.f, 0.125f);
    std::vector<__half> x(size_t(np) * h);
    for (auto & v : x) v = __float2half(nd(rng));
    const __half * dx = dev(x);
    const int * dpid = dev(pid);
    int * d_cnts = static_cast<int *>(dmalloc(E * 4)), * d_grps = static_cast<int *>(dmalloc(size_t(E) * np * 4));
    tqllm_cuda::moe_group(dpid, d_cnts, d_grps, E, np, topk, nullptr);
    std::vector<int> cnt(E);
    cudaMemcpy(cnt.data(), d_cnts, E * 4, cudaMemcpyDeviceToHost);
    auto up = [](const void * p, size_t s) { return upload(p, s); };
    const auto rg = raw_blocks(kIq4x, int64_t(E) * ff * (h / kIq4x.bw)), ru = raw_blocks(kIq4x, int64_t(E) * ff * (h / kIq4x.bw));
    const auto rd = raw_blocks(kQ4K, int64_t(E) * h * (ff / kQ4K.bw));
    const tqllm::Mat mg = tqllm::expert_weight_format(kIq4x.type)->load(rg, E * ff, h, up, nullptr);
    const tqllm::Mat mu = tqllm::expert_weight_format(kIq4x.type)->load(ru, E * ff, h, up, nullptr);
    const tqllm::Mat md = tqllm::expert_weight_format(kQ4K.type)->load(rd, E * h, ff, up, nullptr);
    auto * ed = static_cast<__nv_bfloat16 *>(dmalloc(size_t(A) * h * 2));
    cublasHandle_t handle = nullptr;
    cublasCreate(&handle);
    auto pass = [&](const std::vector<int> & counts) {
        cudaMemset(ed, 0, size_t(A) * h * 2);
        const bool ok = tqllm_cuda::volta::ex_volta_prefill_pass(handle,
            mg.fmt->u4h_id(), static_cast<const uint8_t *>(mg.p), mg.aux, mu.fmt->u4h_id(), static_cast<const uint8_t *>(mu.p), mu.aux,
            md.fmt->u4h_id(), static_cast<const uint8_t *>(md.p), md.aux, dx, ed, ff, h, topk, counts.data(), d_grps, np, E, nullptr);
        std::vector<uint16_t> out(size_t(A) * h);
        cudaMemcpy(out.data(), ed, out.size() * 2, cudaMemcpyDeviceToHost);
        return std::make_pair(ok, out);
    };
    const auto all = pass(cnt);
    check(all.first, "TC prefill pass ran (all experts)", all.first ? 0.0 : 1.0);
    for (int e = 0; e < E; ++e) {
        std::vector<int> one(E, 0); one[size_t(e)] = cnt[size_t(e)];
        const auto solo = pass(one);
        size_t diff = 0;
        for (int a = 0; a < A; ++a)
            if (pid[size_t(a)] == e && std::memcmp(&solo.second[size_t(a) * h], &all.second[size_t(a) * h], size_t(h) * 2)) ++diff;
        check(solo.first && diff == 0, "TC prefill pass: expert " + std::to_string(e) + " (" + std::to_string(cnt[size_t(e)]) +
              " tokens) alone == beside the others, bitwise", solo.first ? double(diff) : 1.0);
    }
    cublasDestroy(handle);
}

// Same pass-partition invariance for fnt_volta_prefill_pass (TQT): each expert's output must match bitwise whether run
// alongside other experts or alone, including cold counts (< 24 tokens) and small capacities (cap < 16).
void test_fnt_volta_prefill_invariant() {
    if (tqllm::has_mma_m16n8()) return;
    const Fmt kTqt{306, "TQT-experts", 66, 128, 0};
    const tqllm_cuda::Trellis tr{8, 128, false};
    const int E = 8, ff = 512, h = 2048, topk = 2;
    const int want_cnt[E] = {300, 150, 75, 70, 40, 36, 20, 9};
    std::vector<int> pid;
    for (int e = 0; e < E; ++e) for (int i = 0; i < want_cnt[e]; ++i) pid.push_back(e);
    if (pid.size() % topk) pid.push_back(0);
    std::shuffle(pid.begin(), pid.end(), rng);
    const int A = int(pid.size()), np = A / topk;
    std::normal_distribution<float> nd(0.f, 0.125f);
    std::vector<__half> x(size_t(np) * h);
    for (auto & v : x) v = __float2half(nd(rng));
    const __half * dx = dev(x);
    auto * dx_rot = static_cast<__half *>(dmalloc(size_t(np) * h * 2));
    tqllm_cuda::fnt_rot128_rows(dx, dx_rot, np, h, nullptr);
    const int * dpid = dev(pid);
    int * d_cnts = static_cast<int *>(dmalloc(E * 4)), * d_grps = static_cast<int *>(dmalloc(size_t(E) * np * 4));
    tqllm_cuda::moe_group(dpid, d_cnts, d_grps, E, np, topk, nullptr);
    std::vector<int> cnt(E);
    cudaMemcpy(cnt.data(), d_cnts, E * 4, cudaMemcpyDeviceToHost);
    auto up = [](const void * p, size_t s) { return upload(p, s); };
    const auto rg = raw_blocks(kTqt, int64_t(E) * ff * (h / kTqt.bw)), ru = raw_blocks(kTqt, int64_t(E) * ff * (h / kTqt.bw));
    const auto rd = raw_blocks(kTqt, int64_t(E) * h * (ff / kTqt.bw));
    const tqllm::Mat mg = tqllm::expert_weight_format(kTqt.type)->load(rg, E * ff, h, up, nullptr);
    const tqllm::Mat mu = tqllm::expert_weight_format(kTqt.type)->load(ru, E * ff, h, up, nullptr);
    const tqllm::Mat md = tqllm::expert_weight_format(kTqt.type)->load(rd, E * h, ff, up, nullptr);
    auto * ed = static_cast<__nv_bfloat16 *>(dmalloc(size_t(A) * h * 2));
    cublasHandle_t handle = nullptr;
    cublasCreate(&handle);
    auto pass = [&](const std::vector<int> & counts) {
        cudaMemset(ed, 0, size_t(A) * h * 2);
        const bool ok = tqllm_cuda::fnt_volta_prefill_pass(handle,
            tr, mg.p, static_cast<const __half *>(mg.aux),
            tr, mu.p, static_cast<const __half *>(mu.aux),
            tr, md.p, static_cast<const __half *>(md.aux),
            dx_rot, ed, ff, h, topk, counts.data(), d_grps, np, E, nullptr);
        std::vector<uint16_t> out(size_t(A) * h);
        cudaMemcpy(out.data(), ed, out.size() * 2, cudaMemcpyDeviceToHost);
        return std::make_pair(ok, out);
    };
    const auto all = pass(cnt);
    check(all.first, "FNT Volta prefill pass ran (all experts)", all.first ? 0.0 : 1.0);
    for (int e = 0; e < E; ++e) {
        std::vector<int> one(E, 0); one[size_t(e)] = cnt[size_t(e)];
        const auto solo = pass(one);
        size_t diff = 0;
        for (int a = 0; a < A; ++a)
            if (pid[size_t(a)] == e && std::memcmp(&solo.second[size_t(a) * h], &all.second[size_t(a) * h], size_t(h) * 2)) ++diff;
        check(solo.first && diff == 0, "FNT Volta prefill pass: expert " + std::to_string(e) + " (" + std::to_string(cnt[size_t(e)]) +
              " tokens) alone == beside the others, bitwise", solo.first ? double(diff) : 1.0);
    }
    const int small_cap = 8;
    std::vector<int> spid = {0, 1, 0, 1, 0, 0, 0, 1, 0, 0};  // 5 tokens x topk 2 = 10 assignments
    const int sA = int(spid.size()), snp = sA / topk;
    const int * d_spid = dev(spid);
    int * d_scnts = static_cast<int *>(dmalloc(2 * 4)), * d_sgrps = static_cast<int *>(dmalloc(size_t(2) * small_cap * 4));
    tqllm_cuda::moe_group(d_spid, d_scnts, d_sgrps, 2, small_cap, topk, nullptr);
    std::vector<int> scnt(2);
    cudaMemcpy(scnt.data(), d_scnts, 2 * 4, cudaMemcpyDeviceToHost);
    auto * sx_rot = static_cast<__half *>(dmalloc(size_t(snp) * h * 2));
    cudaMemcpy(sx_rot, dx_rot, size_t(snp) * h * 2, cudaMemcpyDeviceToDevice);
    auto * sed = static_cast<__nv_bfloat16 *>(dmalloc(size_t(sA) * h * 2));
    cudaMemset(sed, 0, size_t(sA) * h * 2);
    const bool sok = tqllm_cuda::fnt_volta_prefill_pass(handle,
        tr, mg.p, static_cast<const __half *>(mg.aux),
        tr, mu.p, static_cast<const __half *>(mu.aux),
        tr, md.p, static_cast<const __half *>(md.aux),
        sx_rot, sed, ff, h, topk, scnt.data(), d_sgrps, small_cap, 2, nullptr);
    check(sok, "FNT Volta prefill pass handles cap < 16 cleanly", sok ? 0.0 : 1.0);
    cublasDestroy(handle);
}
// Dense TQT matvec on Volta at the edge of the 48 KB of shared memory: the kernel keeps the inputs of up to 8 columns there
// beside its own small arrays, so 8 x 3072 FP16 values (49,152 bytes) did not launch and the next check reported it
// ("common f32_to_half: invalid argument", TQX files on a V100). Every column must equal the same column alone.
void test_fnt_matvec_smem_edge() {
    const Fmt kTqt{306, "TQT", 66, 128, 0};
    const tqllm_cuda::Trellis tr{8, 128, false};
    const int rows = 48;
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int cols : {2048, 2944, 3072, 3200}) {
        const auto raw = raw_blocks(kTqt, int64_t(rows) * (cols / kTqt.bw));
        const tqllm::Mat m = tqllm::expert_weight_format(kTqt.type)->load(raw, rows, cols, [](const void * p, size_t s) { return upload(p, s); }, nullptr);
        const int most = 17;
        std::vector<__half> x(size_t(most) * cols);
        for (auto & v : x) v = __float2half(nd(rng));
        const __half * dx = dev(x);
        auto * y = static_cast<float *>(dmalloc(size_t(most) * rows * sizeof(float)));
        auto run = [&](const __half * in, int n, cudaError_t & e) {
            cudaMemset(y, 0xff, size_t(n) * rows * sizeof(float));  // NaN: a launch that did not run shows
            (void)cudaGetLastError();
            tqllm_cuda::fnt_matvec_f32(tr, m.p, static_cast<const __half *>(m.aux), in, y, rows, cols, n, nullptr);
            e = cudaGetLastError();
            std::vector<float> out(size_t(n) * rows);
            cudaMemcpy(out.data(), y, out.size() * sizeof(float), cudaMemcpyDeviceToHost);
            return out;
        };
        std::vector<float> alone;
        cudaError_t e = cudaSuccess;
        for (int c = 0; c < most; ++c) {
            const auto one = run(dx + size_t(c) * cols, 1, e);
            alone.insert(alone.end(), one.begin(), one.end());
        }
        for (int n : {7, 8, 9, 16, 17}) {
            const auto all = run(dx, n, e);
            const std::string nm = "TQT dense matvec, " + std::to_string(cols) + " columns, " + std::to_string(n) + " tokens";
            check(e == cudaSuccess, nm + " launches", double(e));
            check(std::memcmp(all.data(), alone.data(), all.size() * sizeof(float)) == 0, nm + " == one token at a time, bits", 0);
        }
    }
}

// set_dyn_smem counts the kernel's own arrays: 64 bytes here, at both edges of what a launch may take
__global__ void own_arrays_k(int * out, int n) {
    extern __shared__ int dyn[];
    __shared__ int own[16];
    if (threadIdx.x < 16) own[threadIdx.x] = threadIdx.x;
    for (int i = threadIdx.x; i < n; i += blockDim.x) dyn[i] = i;
    __syncthreads();
    if (threadIdx.x == 0) *out = own[15] + dyn[n - 1];
}
void test_own_smem() {
    auto * out = static_cast<int *>(dmalloc(sizeof(int)));
    check(tqllm_dev::own_smem(own_arrays_k) == 64, "own arrays: 64 bytes", double(tqllm_dev::own_smem(own_arrays_k)));
    const size_t base = 48 * 1024, most = tqllm_dev::smem_optin();
    for (size_t bytes : {base - 68, base - 64, base - 60, base, base + 4, most - 64, most - 60, most, most + 4}) {
        const std::string nm = "own arrays beside " + std::to_string(bytes) + " bytes";
        bool named = false;
        (void)cudaGetLastError();
        try { tqllm_dev::set_dyn_smem(own_arrays_k, bytes, "own_arrays_k"); } catch (const std::runtime_error &) { named = true; }
        check(named == (bytes + 64 > most), nm + ": refused before the launch only above the limit", double(named));
        if (named) continue;
        const int n = int(bytes / sizeof(int));
        own_arrays_k<<<1, 256, bytes>>>(out, n);
        const cudaError_t e = cudaGetLastError();
        int got = 0;
        cudaMemcpy(&got, out, sizeof got, cudaMemcpyDeviceToHost);
        check(e == cudaSuccess && got == 15 + n - 1, nm + ": launches", double(e));
    }
}
}  // namespace

int main() {
    int dev = 0, major = 0, minor = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    std::printf("sm_%d%d: %s\n", major, minor, tqllm::has_mma_m16n8() ? "routed = sm_80 kernels" : "routed = Volta kernels");
    for (const auto & f : kFmts) test_format(f);
    test_volta_tc_prefill();
    test_volta_tc_prefill_invariant();
    test_fnt_volta_prefill_invariant();
    test_fnt_matvec_smem_edge();
    test_own_smem();
    // the expert prefill offers MMQ only where its kernels have device code (sm_80+); a V100 that took it got layers whose
    // expert output was never written (Qwen4-35B-A3B UD-IQ4_XS: garbage text from layer 0 on)
    for (int fmt : {1, 4, 5, 6, 13, 14})
        if (tqllm_cuda::mmq_supports(fmt, 2048) != tqllm::has_mma_m16n8()) {
            std::printf("FAIL mmq_supports(%d) = %d on sm_%d%d\n", fmt, int(tqllm_cuda::mmq_supports(fmt, 2048)), major, minor); ++failures;
        }
    for (void * p : allocs) cudaFree(p);
    std::printf(failures ? "volta expert: FAILED (%d)\n" : "volta expert: OK\n", failures);
    return failures ? 1 : 0;
}
