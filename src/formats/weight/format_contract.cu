#include "format_contract.hpp"
#include "dequant.hpp"
#include "fitq_mat.hpp"
#include "gguf.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace tqllm {
namespace {
constexpr int kRows = 64, kCols = 1024;

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
int ulps(__half a, __half b) {
    uint16_t x, y; std::memcpy(&x, &a, 2); std::memcpy(&y, &b, 2);
    auto ord = [](uint16_t v) { return (v & 0x8000) ? -int(v & 0x7fff) : int(v); };
    return std::abs(ord(x) - ord(y));
}
// device copies of a loaded matrix, freed with the scope
struct Loaded {
    std::vector<void *> keep;
    Mat m;
    Loaded(const WeightFormat & loader, const std::vector<char> & raw) {
        Upload up = [&](const void * h, size_t n) {
            void * p; check(cudaMalloc(&p, n)); check(cudaMemcpy(p, h, n, cudaMemcpyHostToDevice)); keep.push_back(p); return (const void *) p;
        };
        m = loader.load(raw, kRows, kCols, up, nullptr);
    }
    ~Loaded() { for (void * p : keep) cudaFree(p); }
};
std::vector<char> random_blocks(uint32_t type, int pass, std::mt19937 & rng) {
    if (type >= GGML_FITQ_T2 && type <= GGML_FITQ_PLAIN8) {
        const uint8_t code = uint8_t(type - GGML_FITQ_T2);
        const bool plain8 = code == kFitqCodePlain8;
        FitqMat hdr{};
        hdr.code = code;
        hdr.rot_in_log2 = pass ? 9 : 7;   // 128 in pass A (warp FWHT), 512 in pass B (smem FWHT)
        hdr.rot_out_log2 = 6;             // 64 (divides kRows = 64)
        hdr.flags = 3;
        hdr.rows = kRows;
        hdr.cols = kCols;
        hdr.sign_bytes = (kCols + 31) / 32 * 4;
        hdr.row_scale_bytes = kRows * 2;
        hdr.out_sign_bytes = (kRows + 31) / 32 * 4;
        hdr.stream_bytes = uint32_t(gguf_tensor_bytes(type, {uint64_t(kCols), uint64_t(kRows)}, "w"));
        hdr.slot_bytes = 0;
        hdr.unit = plain8 ? 1.f : 0.125f;
        hdr.centre = fitq_code_centre(code);
        const size_t total = size_t(fitq_stream_offset(hdr, false) + hdr.stream_bytes);
        std::vector<char> raw(total);
        std::memcpy(raw.data(), &hdr, sizeof hdr);
        std::uniform_int_distribution<int> b(0, pass ? 255 : 0x3B);
        for (size_t i = sizeof hdr; i < total; ++i) raw[i] = char(b(rng));
        const size_t scale_off = sizeof hdr + hdr.sign_bytes;
        if (!pass) {
            std::uniform_real_distribution<float> sc(0.004f, 0.02f);
            std::uniform_int_distribution<int> sg(0, 1);
            for (int r = 0; r < kRows; ++r) {
                const uint16_t h = float_to_half((sg(rng) ? -1.f : 1.f) * sc(rng));
                std::memcpy(raw.data() + scale_off + size_t(r) * 2, &h, 2);
            }
        } else {
            // Full-range finite FP16 row scales (avoid NaN/Inf polluting an entire rotated output block,
            // and keep plain8 unit=1.0 within the contract's amax <= 1024 comparison window).
            std::uniform_int_distribution<int> exp_dist(0, plain8 ? 17 : 21), mant_dist(0, 1023), sg(0, 1);
            for (int r = 0; r < kRows; ++r) {
                uint16_t h = uint16_t((sg(rng) << 15) | (exp_dist(rng) << 10) | mant_dist(rng));
                if ((h & 0x7fffu) == 0) h |= 1u;  // FITQ section 11.1 forbids zero row scales
                std::memcpy(raw.data() + scale_off + size_t(r) * 2, &h, 2);
            }
        }
        return raw;
    }
    std::vector<char> raw(gguf_tensor_bytes(type, {uint64_t(kCols), uint64_t(kRows)}, "w"));
    std::uniform_int_distribution<int> b(0, pass ? 255 : 0x3B);
    for (auto & c : raw) c = char(b(rng));
    return raw;
}
}  // namespace

// Known gaps (currently empty: all IQ2 / IQ1 / IQ3_XXS formats match the CPU reference via u4h_pow2_sm).
bool contract_known_gap(uint32_t) { return false; }
bool contract_repacked(uint32_t t) { return t == 12 || t == 13 || t == 16 || t == 17 || t == 18 || t == 19 || t == 22 || t == 29 || t == 46; }

ContractReport contract_pass(uint32_t type, const WeightFormat & loader, const WeightFormat * runtime, int pass, std::mt19937 & rng) {
    ContractReport r;
    const std::vector<char> raw = random_blocks(type, pass, rng);
    std::vector<float> ref(size_t(kRows) * kCols);
    try {
        dequantize_host_rows(type, raw.data(), raw.size(), ref.data(), kRows, kCols);
    } catch (const std::exception & e) {
        r.error = std::string("no CPU reference (") + e.what() + ")";
        return r;
    }
    Loaded ld(loader, raw);
    const Mat & m = ld.m;
    const WeightFormat & fmt = runtime ? *runtime : *m.fmt;
    __half * dh; check(cudaMalloc(&dh, ref.size() * 2));
    fmt.dequant_h(m, dh, nullptr);
    check(cudaDeviceSynchronize());
    if (type == 0)  // F32 matrices are stored as BF16
        for (auto & v : ref) { uint32_t u; std::memcpy(&u, &v, 4); u = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000u; std::memcpy(&v, &u, 4); }
    if (loader.basis() == Basis::Tq3Rot32)
        for (size_t b = 0; b + 32 <= ref.size(); b += 32) tq3_rotate_block(&ref[b]);
    std::vector<__half> got(ref.size());
    check(cudaMemcpy(got.data(), dh, got.size() * 2, cudaMemcpyDeviceToHost));
    cudaFree(dh);
    const size_t group = contract_repacked(type) ? 256 : 32;
    const float tol = type == 46 ? 1.f / 128.f : contract_repacked(type) ? 1.f / 256.f : 1.f / 1024.f;  // TQ3_4S: 8-bit codebook
    // Tight per-format FP16 subnormal step underflow floor on repacked IQ2/IQ3_XXS/IQ1 formats.
    const float min_amax = (type == GGML_IQ3_XXS || type == GGML_IQ2_XXS || type == GGML_IQ2_XS || type == GGML_IQ2_S)
                               ? 6e-4f
                           : (type == GGML_IQ1_S || type == GGML_IQ1_M) ? 1e-4f
                                                                        : 0.f;
    for (size_t b = 0; b + group <= ref.size(); b += group) {
        float amax = 0.f; bool finite = true;
        for (size_t i = b; i < b + group; ++i) { finite &= std::isfinite(ref[i]); amax = std::max(amax, std::fabs(ref[i])); }
        if (!finite || amax > 1024.f || (amax > 0.f && amax < min_amax)) continue;  // FP16 overflow or subnormal step underflow
        for (size_t i = b; i < b + group; ++i) {
            const int u = ulps(got[i], __float2half(ref[i]));
            const float diff = std::fabs(__half2float(got[i]) - ref[i]);
            ++r.compared; r.worst_ulp = std::max(r.worst_ulp, u); r.bad += u > 1 && diff > amax * tol;
            if (amax > 0) r.worst_rel = std::max(r.worst_rel, diff / amax);
        }
    }
    if (!pass && r.compared < ref.size() / 2) {
        r.error = "pass A compared too few values (" + std::to_string(r.compared) + " / " + std::to_string(ref.size()) + ")";
        return r;
    }
    // matvec (one column) against a double dot over the reference weights, only where every weight is in FP16 range
    std::vector<__half> x(kCols);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto & v : x) v = __float2half(nd(rng));
    __half * dx; __nv_bfloat16 * dy;
    check(cudaMalloc(&dx, kCols * 2)); check(cudaMalloc(&dy, kRows * 2));
    check(cudaMemcpy(dx, x.data(), kCols * 2, cudaMemcpyHostToDevice));
    fmt.matvec(m, dx, dy, 1, nullptr);
    std::vector<__nv_bfloat16> y(kRows);
    check(cudaMemcpy(y.data(), dy, kRows * 2, cudaMemcpyDeviceToHost));
    cudaFree(dx); cudaFree(dy);
    double se = 0, sr = 0;
    for (int row = 0; row < kRows; ++row) {
        double dot = 0; bool ok = true;
        for (int k = 0; k < kCols; ++k) {
            const float w = ref[size_t(row) * kCols + k];
            if (!std::isfinite(w) || std::fabs(w) > 65504.f) { ok = false; break; }
            dot += double(w) * double(__half2float(x[k]));
        }
        if (!ok || !std::isfinite(dot) || std::fabs(dot) > 1e30) continue;
        const double e = double(__bfloat162float(y[row])) - dot;
        se += e * e; sr += dot * dot; ++r.rows_used;
    }
    r.matvec_rel = r.rows_used && sr > 0 ? std::sqrt(se / sr) : 0.0;
    // Grouped T=1 FP32 matvec hook parity: when supported by a format, grouped output must match per-slice matvec_f32 bit-for-bit.
    if (pass == 0) {
        constexpr int kGroups = 4, kGroupRows = kRows / kGroups;
        __half * dgx = nullptr; float * dgy = nullptr; float * dgr = nullptr; int * dgid = nullptr;
        check(cudaMalloc(&dgx, size_t(kGroups) * kCols * sizeof(__half)));
        check(cudaMalloc(&dgy, size_t(kRows) * sizeof(float)));
        check(cudaMalloc(&dgr, size_t(kRows) * sizeof(float)));
        check(cudaMalloc(&dgid, size_t(kGroups) * sizeof(int)));
        if (fmt.grouped_matvec_f32_supported(m, kGroups, kGroupRows, dgx, dgy, dgid)) {
            std::vector<__half> gx(size_t(kGroups) * kCols);
            for (auto & v : gx) v = __float2half(nd(rng));
            const int gids[kGroups] = {0, 1, 2, 3};
            check(cudaMemcpy(dgx, gx.data(), gx.size() * sizeof(__half), cudaMemcpyHostToDevice));
            check(cudaMemcpy(dgid, gids, sizeof(gids), cudaMemcpyHostToDevice));
            if (!fmt.grouped_matvec_f32(m, dgx, dgy, kGroups, kGroupRows, dgid, nullptr)) {
                r.error = "grouped_matvec_f32 returned false after grouped_matvec_f32_supported returned true";
            } else {
                const size_t rb = fmt.row_bytes(kCols), ab = fmt.aux_row_bytes(kCols);
                for (int g = 0; g < kGroups; ++g) {
                    Mat sl = m; sl.rows = kGroupRows;
                    sl.p = static_cast<const char *>(m.p) + size_t(g) * size_t(kGroupRows) * rb;
                    if (ab) sl.aux = static_cast<const char *>(m.aux) + size_t(g) * size_t(kGroupRows) * ab;
                    fmt.matvec_f32(sl, dgx + size_t(g) * kCols, dgr + size_t(g) * kGroupRows, 1, nullptr);
                }
                std::vector<uint32_t> gy(kRows), gr(kRows);
                check(cudaMemcpy(gy.data(), dgy, size_t(kRows) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                check(cudaMemcpy(gr.data(), dgr, size_t(kRows) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                for (int i = 0; i < kRows; ++i)
                    if (gy[size_t(i)] != gr[size_t(i)]) { r.error = "grouped_matvec_f32 differs from per-slice matvec_f32"; break; }
            }
            if (r.error.empty()) {
                constexpr int kN = 5;
                constexpr int kDedupStride = 2 + 2 * 8;
                __half * dmx = nullptr; float * dmy = nullptr; int * ddm = nullptr;
                check(cudaMalloc(&dmx, size_t(kN) * kGroups * kCols * sizeof(__half)));
                check(cudaMalloc(&dmy, size_t(kN) * kRows * sizeof(float)));
                check(cudaMalloc(&ddm, size_t(kGroups) * kDedupStride * sizeof(int)));
                std::vector<__half> mx(size_t(kN) * kGroups * kCols);
                for (auto & v : mx) v = __float2half(nd(rng));
                std::vector<int> dm(size_t(kGroups) * kDedupStride, 0);
                for (int g = 0; g < kGroups; ++g) {
                    dm[size_t(g) * kDedupStride + 0] = g;
                    dm[size_t(g) * kDedupStride + 1] = kN;
                    for (int t = 0; t < kN; ++t) {
                        dm[size_t(g) * kDedupStride + 2 + t] = t * kGroups + g;
                        dm[size_t(g) * kDedupStride + 2 + 8 + t] = t * kGroups + g;
                    }
                }
                check(cudaMemcpy(dmx, mx.data(), mx.size() * sizeof(__half), cudaMemcpyHostToDevice));
                check(cudaMemcpy(ddm, dm.data(), dm.size() * sizeof(int), cudaMemcpyHostToDevice));
                if (!fmt.grouped_matvec_f32_dedup(m, dmx, dmy, kGroups, kGroupRows, ddm, nullptr)) {
                    r.error = "grouped_matvec_f32_dedup returned false after grouped_matvec_f32_supported returned true";
                } else {
                    const size_t rb = fmt.row_bytes(kCols), ab = fmt.aux_row_bytes(kCols);
                    std::vector<__half> g_in(size_t(kN) * kCols);
                    __half * dg_in = nullptr; float * dg_out = nullptr;
                    check(cudaMalloc(&dg_in, g_in.size() * sizeof(__half)));
                    check(cudaMalloc(&dg_out, size_t(kN) * kGroupRows * sizeof(float)));
                    std::vector<uint32_t> my(size_t(kN) * kRows), mr(size_t(kN) * kRows), sl_out(size_t(kN) * kGroupRows);
                    check(cudaMemcpy(my.data(), dmy, my.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                    for (int g = 0; g < kGroups; ++g) {
                        for (int t = 0; t < kN; ++t)
                            std::copy_n(mx.data() + size_t(t * kGroups + g) * kCols, kCols, g_in.data() + size_t(t) * kCols);
                        check(cudaMemcpy(dg_in, g_in.data(), g_in.size() * sizeof(__half), cudaMemcpyHostToDevice));
                        Mat sl = m; sl.rows = kGroupRows;
                        sl.p = static_cast<const char *>(m.p) + size_t(g) * size_t(kGroupRows) * rb;
                        if (ab) sl.aux = static_cast<const char *>(m.aux) + size_t(g) * size_t(kGroupRows) * ab;
                        fmt.matvec_f32(sl, dg_in, dg_out, kN, nullptr);
                        check(cudaMemcpy(sl_out.data(), dg_out, sl_out.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                        for (int t = 0; t < kN; ++t)
                            std::copy_n(sl_out.data() + size_t(t) * kGroupRows, kGroupRows,
                                        mr.data() + size_t(t * kGroups + g) * kGroupRows);
                    }
                    cudaFree(dg_in); cudaFree(dg_out);
                    for (size_t i = 0; i < my.size(); ++i)
                        if (my[i] != mr[i]) { r.error = "grouped_matvec_f32_dedup differs from per-slice matvec_f32"; break; }
                }
                cudaFree(dmx); cudaFree(dmy); cudaFree(ddm);
            }
        }
        // Paired T=1 FP32 matvec hook parity: when supported, pair_matvec_f32 must match two matvec_f32 calls bit-for-bit.
        if (r.error.empty() && fmt.row_bytes(kCols) > 0) {
            constexpr int kHalf = kRows / 2;
            const size_t rb = fmt.row_bytes(kCols), ab = fmt.aux_row_bytes(kCols);
            Mat ma = m, mb = m;
            ma.rows = kHalf;
            mb.rows = kHalf;
            mb.p = static_cast<const char *>(m.p) + size_t(kHalf) * rb;
            if (ab) mb.aux = static_cast<const char *>(m.aux) + size_t(kHalf) * ab;
            std::vector<__half> px(kCols);
            for (auto & v : px) v = __float2half(nd(rng));
            check(cudaMemcpy(dgx, px.data(), size_t(kCols) * sizeof(__half), cudaMemcpyHostToDevice));
            if (fmt.pair_matvec_f32(ma, mb, dgx, dgy, dgy + kHalf, 1, nullptr)) {
                fmt.matvec_f32(ma, dgx, dgr, 1, nullptr);
                fmt.matvec_f32(mb, dgx, dgr + kHalf, 1, nullptr);
                std::vector<uint32_t> py(kRows), pr(kRows);
                check(cudaMemcpy(py.data(), dgy, size_t(kRows) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                check(cudaMemcpy(pr.data(), dgr, size_t(kRows) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                for (int i = 0; i < kRows; ++i)
                    if (py[size_t(i)] != pr[size_t(i)]) { r.error = "pair_matvec_f32 differs from matvec_f32"; break; }
            }
        }
        // Paired grouped expert matvec hook parity: when supported, expert_matvec2 must match two expert_matvec calls bit-for-bit.
        if (r.error.empty() && fmt.has_expert_matvec() && fmt.has_expert_matvec2() && fmt.row_bytes(kCols) > 0) {
            constexpr int kHalf = kRows / 2, kExpRows = kRows / 4, kTopk = 2;
            const size_t rb = fmt.row_bytes(kCols), ab = fmt.aux_row_bytes(kCols);
            Mat ea = m, eb = m;
            ea.rows = kHalf;
            eb.rows = kHalf;
            eb.p = static_cast<const char *>(m.p) + size_t(kHalf) * rb;
            if (ab) eb.aux = static_cast<const char *>(m.aux) + size_t(kHalf) * ab;
            std::vector<__half> ex(kCols);
            for (auto & v : ex) v = __float2half(nd(rng));
            const int eids[kTopk] = {1, 0};
            __nv_bfloat16 * deya = nullptr; __nv_bfloat16 * deyb = nullptr;
            __nv_bfloat16 * dera = nullptr; __nv_bfloat16 * derb = nullptr;
            check(cudaMalloc(&deya, size_t(kTopk * kExpRows) * sizeof(__nv_bfloat16)));
            check(cudaMalloc(&deyb, size_t(kTopk * kExpRows) * sizeof(__nv_bfloat16)));
            check(cudaMalloc(&dera, size_t(kTopk * kExpRows) * sizeof(__nv_bfloat16)));
            check(cudaMalloc(&derb, size_t(kTopk * kExpRows) * sizeof(__nv_bfloat16)));
            check(cudaMemcpy(dgx, ex.data(), size_t(kCols) * sizeof(__half), cudaMemcpyHostToDevice));
            check(cudaMemcpy(dgid, eids, sizeof(eids), cudaMemcpyHostToDevice));
            fmt.expert_matvec2(ea, eb, dgx, deya, deyb, kExpRows, dgid, 1, kTopk, nullptr);
            fmt.expert_matvec(ea, dgx, dera, kExpRows, dgid, 1, kTopk, false, nullptr);
            fmt.expert_matvec(eb, dgx, derb, kExpRows, dgid, 1, kTopk, false, nullptr);
            std::vector<uint16_t> ya(kTopk * kExpRows), yb(kTopk * kExpRows), ra(kTopk * kExpRows), rb_v(kTopk * kExpRows);
            check(cudaMemcpy(ya.data(), deya, ya.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(yb.data(), deyb, yb.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(ra.data(), dera, ra.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(rb_v.data(), derb, rb_v.size() * 2, cudaMemcpyDeviceToHost));
            cudaFree(deya); cudaFree(deyb); cudaFree(dera); cudaFree(derb);
            for (size_t i = 0; i < ya.size(); ++i)
                if (ya[i] != ra[i] || yb[i] != rb_v[i]) { r.error = "expert_matvec2 differs from expert_matvec"; break; }
        }
        cudaFree(dgx); cudaFree(dgy); cudaFree(dgr); cudaFree(dgid);
        if (!r.error.empty()) return r;
    }
    r.gap = r.bad && contract_known_gap(type);
    r.ok = (r.bad == 0 || r.gap) && (pass || r.matvec_rel <= 2e-2);
    return r;
}

size_t contract_identical(uint32_t type, const WeightFormat & loader, const WeightFormat & a, const WeightFormat & b, bool matvec,
                          std::mt19937 & rng) {
    size_t diff = 0;
    for (int pass = 0; pass < 2; ++pass) {
        Loaded ld(loader, random_blocks(type, pass, rng));
        const size_t n = size_t(kRows) * kCols;
        __half * da; __half * db; check(cudaMalloc(&da, n * 2)); check(cudaMalloc(&db, n * 2));
        a.dequant_h(ld.m, da, nullptr); b.dequant_h(ld.m, db, nullptr);
        std::vector<uint16_t> ha(n), hb(n);
        check(cudaMemcpy(ha.data(), da, n * 2, cudaMemcpyDeviceToHost)); check(cudaMemcpy(hb.data(), db, n * 2, cudaMemcpyDeviceToHost));
        cudaFree(da); cudaFree(db);
        for (size_t i = 0; i < n; ++i) diff += ha[i] != hb[i];
        if (!matvec) continue;
        const int cols = std::min(a.max_matvec_cols(), b.max_matvec_cols());
        std::vector<__half> x(size_t(cols) * kCols);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto & v : x) v = __float2half(nd(rng));
        __half * dx; __nv_bfloat16 * ya; __nv_bfloat16 * yb;
        check(cudaMalloc(&dx, x.size() * 2)); check(cudaMalloc(&ya, size_t(cols) * kRows * 2)); check(cudaMalloc(&yb, size_t(cols) * kRows * 2));
        check(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
        a.matvec(ld.m, dx, ya, cols, nullptr); b.matvec(ld.m, dx, yb, cols, nullptr);
        std::vector<uint16_t> va(size_t(cols) * kRows), vb(va.size());
        check(cudaMemcpy(va.data(), ya, va.size() * 2, cudaMemcpyDeviceToHost)); check(cudaMemcpy(vb.data(), yb, vb.size() * 2, cudaMemcpyDeviceToHost));
        cudaFree(dx); cudaFree(ya); cudaFree(yb);
        for (size_t i = 0; i < va.size(); ++i) diff += va[i] != vb[i];
    }
    return diff;
}

}  // namespace tqllm
