// TQ3_4S / Q6_K kernels vs a CPU reference that follows llama.cpp-tq3's dequantize_row_tq3_4s / dequantize_row_q6_K.
#include "quant_kernels.cuh"
#include "device_caps.hpp"
#include "matvec_rules.hpp"
#include "qwen35_kernels.cuh"
#include "dequant.hpp"
#include "fp8_gemm.cuh"
#include "formats/weight/nvfp4_mma_experts.cuh"
#include "gguf.hpp"
#include "weight_format.hpp"
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cuda_fp16.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using bf16 = __nv_bfloat16;
int failures = 0;

const float CB[8] = {-1.996684f, -1.291398f, -0.740341f, -0.247508f, 0.230106f, 0.725222f, 1.277503f, 1.988943f};
const float SG[32] = {+1, -1, +1, -1, +1, +1, -1, +1, -1, -1, +1, -1, +1, +1, -1, +1,
                      -1, -1, +1, -1, +1, -1, -1, +1, -1, +1, +1, -1, +1, -1, -1, +1};

float e3m5(uint8_t b) { return b ? std::ldexp(1.f + (b & 31) / 32.f, (b >> 5) - 9) : 0.f; }

void deq_tq3(const uint8_t * blk, float * out) {  // one 32-weight block
    float rot[32];
    for (int g = 0; g < 4; ++g) {
        const uint8_t * qp = blk + 4 + g * 3;
        const uint8_t idx[8] = {uint8_t(qp[0] & 7), uint8_t((qp[0] >> 3) & 7), uint8_t(((qp[0] >> 6) | (qp[1] << 2)) & 7),
                                uint8_t((qp[1] >> 1) & 7), uint8_t((qp[1] >> 4) & 7),
                                uint8_t(((qp[1] >> 7) | (qp[2] << 1)) & 7), uint8_t((qp[2] >> 2) & 7),
                                uint8_t((qp[2] >> 5) & 7)};
        for (int j = 0; j < 8; ++j) rot[g * 8 + j] = CB[idx[j]] * e3m5(blk[g]);
    }
    for (int step = 1; step < 32; step <<= 1)
        for (int i = 0; i < 32; i += step << 1)
            for (int j = i; j < i + step; ++j) {
                const float a = rot[j], b = rot[j + step];
                rot[j] = a + b;
                rot[j + step] = a - b;
            }
    for (int i = 0; i < 32; ++i) out[i] = rot[i] / std::sqrt(32.f) * SG[i];
}

void deq_q6k(const uint8_t * blk, float * y) {
    const uint8_t *ql = blk, *qh = blk + 128;
    const int8_t * sc = reinterpret_cast<const int8_t *>(blk + 192);
    __half hd;
    std::memcpy(&hd, blk + 208, 2);
    const float d = __half2float(hd);
    for (int n = 0; n < 2; ++n, y += 128, ql += 64, qh += 32, sc += 8)
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            y[l] = d * sc[is] * (((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
            y[l + 32] = d * sc[is + 2] * (((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
            y[l + 64] = d * sc[is + 4] * (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
            y[l + 96] = d * sc[is + 6] * (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
        }
}

template <class T> T * dev(const std::vector<T> & h) {
    T * p = nullptr;
    cudaMalloc(&p, h.size() * sizeof(T));
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T> std::vector<T> host(const T * p, size_t n) {
    std::vector<T> h(n);
    cudaDeviceSynchronize();
    cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

void check(const char * name, const std::vector<float> & got, const std::vector<double> & ref, double tol_rel) {
    double se = 0, sr = 0, mx = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double e = got[i] - ref[i];
        se += e * e;
        sr += ref[i] * ref[i];
        mx = std::fmax(mx, std::fabs(e));
    }
    const double rel = std::sqrt(se / (sr + 1e-30));
    const bool ok = rel <= tol_rel;
    std::printf("%-16s rel_rms %.3e  max_abs %.3e  %s\n", name, rel, mx, ok ? "OK" : "FAIL");
    failures += !ok;
}

} // namespace

int main() {
    tqllm::skip_test_without_mma("quant");
    std::mt19937 g(99);
    std::uniform_int_distribution<int> byte(0, 255), sexp(3, 6), smant(0, 31);
    std::normal_distribution<float> nd;
    const int rows = std::getenv("TQ_ROWS") ? std::atoi(std::getenv("TQ_ROWS")) : 300;
    const int k = std::getenv("TQ_K") ? std::atoi(std::getenv("TQ_K")) : 3104;  // 97 blocks: 3 full tiles + partial
    const int nblk = k / 32;
    std::vector<uint8_t> w(size_t(rows) * nblk * 16);
    for (size_t b = 0; b < size_t(rows) * nblk; ++b) {
        for (int s = 0; s < 4; ++s) w[b * 16 + s] = uint8_t((sexp(g) << 5) | smant(g));
        for (int q = 4; q < 16; ++q) w[b * 16 + q] = uint8_t(byte(g));
    }
    std::vector<float> wd(size_t(rows) * k);
    for (size_t b = 0; b < size_t(rows) * nblk; ++b) deq_tq3(&w[b * 16], &wd[b * 32]);
    auto * dw = dev(w);

    for (int ncols : {1, 3, 8}) {
        std::vector<bf16> x(size_t(ncols) * k);
        for (auto & v : x) v = __float2bfloat16_rn(nd(g));
        std::vector<double> ref(size_t(ncols) * rows);
        for (int n = 0; n < ncols; ++n)
            for (int r = 0; r < rows; ++r) {
                double acc = 0;
                for (int i = 0; i < k; ++i) acc += double(wd[size_t(r) * k + i]) * __bfloat162float(x[size_t(n) * k + i]);
                ref[size_t(n) * rows + r] = acc;
            }
        auto * dx = dev(x);
        float * dxr = nullptr;
        bf16 * dy = nullptr;
        cudaMalloc(&dxr, x.size() * 4);
        cudaMalloc(&dy, ref.size() * 2);
        tqllm_cuda::tq3_rotate(dx, dxr, k, ncols, nullptr);
        tqllm_cuda::tq3_matvec(dw, dxr, dy, rows, k, ncols, nullptr);
        const auto yb = host(dy, ref.size());
        std::vector<float> y(yb.size());
        for (size_t i = 0; i < y.size(); ++i) y[i] = __bfloat162float(yb[i]);
        char name[32];
        std::snprintf(name, sizeof(name), "tq3_matvec_n%d", ncols);
        check(name, y, ref, 5e-3);  // BF16 output rounding dominates
    }
    { // int8 fast path: repack in place, then compare against the CPU reference (int8 activation error ~0.6%)
        std::vector<bf16> x(k);
        for (auto & v : x) v = __float2bfloat16_rn(nd(g));
        std::vector<double> ref(rows);
        for (int r = 0; r < rows; ++r) {
            double acc = 0;
            for (int i = 0; i < k; ++i) acc += double(wd[size_t(r) * k + i]) * __bfloat162float(x[i]);
            ref[r] = acc;
        }
        auto * dw8 = dev(w);
        tqllm_cuda::tq3_repack(dw8, int64_t(rows) * nblk, nullptr);
        auto * dx = dev(x);
        int8_t * dq = nullptr;
        float * ds = nullptr;
        bf16 * dy = nullptr;
        cudaMalloc(&dq, k);
        cudaMalloc(&ds, nblk * 4);
        cudaMalloc(&dy, rows * 2);
        tqllm_cuda::tq3_rotate_i8(dx, dq, ds, k, nullptr);
        tqllm_cuda::tq3_matvec_i8(dw8, dq, ds, dy, rows, k, nullptr);
        const auto yb = host(dy, rows);
        std::vector<float> y(rows);
        for (int i = 0; i < rows; ++i) y[i] = __bfloat162float(yb[i]);
        check("tq3_matvec_i8", y, ref, 1.5e-2);
    }
    for (int ncols : {1, 5, 8, 12, 64, 100}) { // FP16 tensor-core verify path (<= 12) / prefill GEMM (> 12)
        std::vector<bf16> x(size_t(ncols) * k);
        for (auto & v : x) v = __float2bfloat16_rn(nd(g));
        std::vector<double> ref(size_t(ncols) * rows);
        for (int n = 0; n < ncols; ++n)
            for (int r = 0; r < rows; ++r) {
                double acc = 0;
                for (int i = 0; i < k; ++i) acc += double(wd[size_t(r) * k + i]) * __bfloat162float(x[size_t(n) * k + i]);
                ref[size_t(n) * rows + r] = acc;
            }
        auto * dw8 = dev(w);
        tqllm_cuda::tq3_repack(dw8, int64_t(rows) * nblk, nullptr);
        auto * dx = dev(x);
        __half * dh = nullptr;
        bf16 * dy = nullptr;
        cudaMalloc(&dh, x.size() * 2);
        cudaMalloc(&dy, ref.size() * 2);
        tqllm_cuda::tq3_rotate_h(dx, dh, k, ncols, nullptr);
        if (ncols <= 12) tqllm_cuda::tq3_matvec_h(dw8, dh, dy, rows, k, ncols, nullptr);
        else tqllm_cuda::tq3_gemm_h(dw8, dh, dy, rows, k, ncols, nullptr);
        const auto yb = host(dy, ref.size());
        std::vector<float> y(yb.size());
        for (size_t i = 0; i < y.size(); ++i) y[i] = __bfloat162float(yb[i]);
        char name[32];
        std::snprintf(name, sizeof(name), "tq3_matvec_h_n%d", ncols);
        check(name, y, ref, 1e-2);  // int8 codebook + fp16 activation rounding
    }
    { // batched-verify width (13..32 columns): every column bit-identical to a narrow (<= 8 column) call
        const int wrows = 1024, wk = 2048, wnb = wk / 32;
        std::vector<uint8_t> ww(size_t(wrows) * wnb * 16);
        for (auto & v : ww) v = uint8_t(byte(g));
        for (size_t b = 0; b < size_t(wrows) * wnb; ++b) ww[b * 16] = uint8_t(1 + byte(g) % 200);
        auto * dww = dev(ww);
        tqllm_cuda::tq3_repack(dww, int64_t(wrows) * wnb, nullptr);
        bool same = true;
        for (int ncols : {13, 16, 20, 24, 29, 32}) {
            std::vector<bf16> x(size_t(ncols) * wk);
            for (auto & v : x) v = __float2bfloat16_rn(nd(g));
            auto * dx = dev(x);
            __half * dh = nullptr;
            bf16 *dyw = nullptr, *dyn = nullptr;
            cudaMalloc(&dh, x.size() * 2);
            cudaMalloc(&dyw, size_t(ncols) * wrows * 2);
            cudaMalloc(&dyn, size_t(ncols) * wrows * 2);
            tqllm_cuda::tq3_rotate_h(dx, dh, wk, ncols, nullptr);
            tqllm_cuda::tq3_matvec_h(dww, dh, dyw, wrows, wk, ncols, nullptr);
            for (int c0 = 0; c0 < ncols; c0 += 8)
                tqllm_cuda::tq3_matvec_h(dww, dh + size_t(c0) * wk, dyn + size_t(c0) * wrows, wrows, wk,
                                         std::min(8, ncols - c0), nullptr);
            const auto a = host(dyw, size_t(ncols) * wrows), b = host(dyn, size_t(ncols) * wrows);
            same &= std::memcmp(a.data(), b.data(), a.size() * 2) == 0;
            cudaFree(dh);
            cudaFree(dyw);
            cudaFree(dyn);
        }
        {  // narrow variants (default / row-tiled / prefetching) are bit-identical per column
            const int nk = 13056;  // >= the long-K threshold
            std::vector<uint8_t> w2(size_t(256) * (nk / 32) * 16);
            for (auto & v : w2) v = uint8_t(byte(g));
            for (size_t b = 0; b < size_t(256) * (nk / 32); ++b) w2[b * 16] = uint8_t(1 + byte(g) % 200);
            auto * dw2 = dev(w2);
            tqllm_cuda::tq3_repack(dw2, int64_t(256) * (nk / 32), nullptr);
            std::vector<bf16> x(size_t(8) * nk);
            for (auto & v : x) v = __float2bfloat16_rn(nd(g));
            auto * dx = dev(x);
            __half * dh = nullptr;
            bf16 * dy = nullptr;
            cudaMalloc(&dh, x.size() * 2);
            cudaMalloc(&dy, size_t(8) * 256 * 2);
            tqllm_cuda::tq3_rotate_h(dx, dh, nk, 8, nullptr);
            std::vector<std::vector<bf16>> outs;
            for (const char * cfg : {"0", "1", "2", "4"}) {
                tqllm_cuda::tq3_matvec_h_variant(dw2, dh, dy, 256, nk, 8, std::atoi(cfg), nullptr);
                outs.push_back(host(dy, size_t(8) * 256));
            }
            for (size_t i = 1; i < outs.size(); ++i) same &= std::memcmp(outs[0].data(), outs[i].data(), outs[0].size() * 2) == 0;
        }
        {  // u4h row tiling (MT 1 / 2 / 4) is bit-identical per column
            const int ur = 1000, uk = 2048;
            std::vector<uint8_t> uw(size_t(ur) * uk / 2);
            for (auto & v : uw) v = uint8_t(byte(g));
            std::vector<__half2> usm(size_t(ur) * uk / 32);
            for (auto & v : usm) v = __floats2half2_rn(0.01f * (1 + byte(g) % 7), -0.05f);
            std::vector<__half> ux(size_t(16) * uk);
            for (auto & v : ux) v = __float2half_rn(nd(g));
            auto *duw = dev(uw);
            auto *dsm = dev(usm);
            auto *dux = dev(ux);
            bf16 * duy = nullptr;
            cudaMalloc(&duy, size_t(16) * ur * 2);
            std::vector<std::vector<bf16>> outs;
            for (int mt : {1, 2, 4})
                for (int nc : {8, 5, 16, 12}) {
                    tqllm_cuda::u4h_matvec_mt(duw, dsm, dux, duy, ur, uk, nc, mt, nullptr);
                    outs.push_back(host(duy, size_t(nc) * ur));
                }
            for (size_t i = 4; i < outs.size(); ++i)
                same &= std::memcmp(outs[i % 4].data(), outs[i].data(), outs[i].size() * 2) == 0;
            same &= std::memcmp(outs[0].data(), outs[2].data(), outs[0].size() * 2) == 0;  // 16 columns: same first 8
        }
        std::printf("%-24s %s\n", "tq3_matvec_h_wide_exact", same ? "PASS" : "FAIL");
        if (!same) ++failures;
    }
    {  // TQ4 matvec variants (row tiles 1 / 2 / 4, prefetch) are bit-identical per column
        const int tr = 1000, tk = 5120;
        std::vector<uint8_t> w(size_t(tr) * tk / 2);
        for (auto & v : w) v = uint8_t(byte(g));
        std::vector<__half> sc(size_t(tr) * tk / 128);
        for (auto & v : sc) v = __float2half_rn(0.001f * (1 + byte(g) % 50));
        auto * dw = dev(w);
        auto * ds = dev(sc);
        bool same = true;
        for (const int nc : {8, 5, 16}) {
            std::vector<__half> x(size_t(nc) * tk);
            for (auto & v : x) v = __float2half_rn(nd(g));
            auto * dx = dev(x);
            bf16 * dy = nullptr;
            cudaMalloc(&dy, size_t(nc) * tr * 2);
            std::vector<bf16> ref;
            for (int v = 0; v < 10; ++v) {
                tqllm_cuda::tq4_matvec_variant(dw, ds, dx, dy, tr, tk, nc, v, nullptr);
                const auto out = host(dy, size_t(nc) * tr);
                if (v == 0) ref = out;
                else same &= std::memcmp(ref.data(), out.data(), out.size() * 2) == 0;
            }
            cudaFree(dx), cudaFree(dy);
        }
        // width independence: a column's result at 10 / 12 / 16 columns equals its result from an 8-column (or 2-column) call
        {
            std::vector<__half> x(size_t(16) * tk);
            for (auto & v : x) v = __float2half_rn(nd(g));
            auto * dx = dev(x);
            bf16 * dy = nullptr;
            cudaMalloc(&dy, size_t(16) * tr * 2);
            tqllm_cuda::tq4_matvec_variant(dw, ds, dx, dy, tr, tk, 8, 0, nullptr);
            const auto lo = host(dy, size_t(8) * tr);
            tqllm_cuda::tq4_matvec_variant(dw, ds, dx + size_t(8) * tk, dy, tr, tk, 8, 0, nullptr);
            const auto hi = host(dy, size_t(8) * tr);
            for (const int nc : {10, 12, 16}) {
                tqllm_cuda::tq4_matvec_variant(dw, ds, dx, dy, tr, tk, nc, 0, nullptr);
                const auto wide = host(dy, size_t(nc) * tr);
                same &= std::memcmp(wide.data(), lo.data(), size_t(8) * tr * 2) == 0;
                same &= std::memcmp(wide.data() + size_t(8) * tr, hi.data(), size_t(nc - 8) * tr * 2) == 0;
            }
            cudaFree(dx), cudaFree(dy);
        }
        // new TQ4 verify kernel (variants 20 / 21 = without / with weight prefetch): bit-identical to each other and width
        // independent at 1..16 columns; close to the previous MT 2 kernel (variant 2 here: different MMA grouping)
        {
            std::vector<__half> x(size_t(16) * tk);
            for (auto & v : x) v = __float2half_rn(nd(g));
            auto * dx = dev(x);
            bf16 *dy = nullptr, *dz = nullptr;
            cudaMalloc(&dy, size_t(16) * tr * 2), cudaMalloc(&dz, size_t(16) * tr * 2);
            std::vector<bf16> one(size_t(16) * tr);
            for (int c = 0; c < 16; ++c) {
                tqllm_cuda::tq4_matvec_variant(dw, ds, dx + size_t(c) * tk, dy, tr, tk, 1, 20, nullptr);
                const auto col = host(dy, size_t(tr));
                std::memcpy(one.data() + size_t(c) * tr, col.data(), size_t(tr) * 2);
            }
            double vs_old = 0;
            bool same4 = true;
            for (int nc = 1; nc <= 16; ++nc) {
                tqllm_cuda::tq4_matvec_variant(dw, ds, dx, dy, tr, tk, nc, 20, nullptr);
                tqllm_cuda::tq4_matvec_variant(dw, ds, dx, dz, tr, tk, nc, 21, nullptr);
                const auto a = host(dy, size_t(nc) * tr), b = host(dz, size_t(nc) * tr);
                same4 &= std::memcmp(a.data(), b.data(), a.size() * 2) == 0;
                tqllm_cuda::tq4_matvec_variant(dw, ds, dx, dz, tr, tk, nc, 22, nullptr);
                same4 &= std::memcmp(host(dz, size_t(nc) * tr).data(), a.data(), a.size() * 2) == 0;
                same4 &= std::memcmp(a.data(), one.data(), a.size() * 2) == 0;
                tqllm_cuda::tq4_matvec_variant(dw, ds, dx, dz, tr, tk, nc, 2, nullptr);
                const auto o = host(dz, size_t(nc) * tr);
                for (size_t i = 0; i < o.size(); ++i) {
                    const double r = __bfloat162float(o[i]), q = __bfloat162float(a[i]);
                    vs_old = std::max(vs_old, std::fabs(r - q) / (std::fabs(r) + 1e-2));
                }
            }
            cudaFree(dx), cudaFree(dy), cudaFree(dz);
            const bool ok4 = same4 && vs_old < 2e-2;
            std::printf("%-24s %s (prefetch / width bit-identical %s, vs previous kernel worst rel %.2e)\n", "tq4_verify_kernel",
                        ok4 ? "PASS" : "FAIL", same4 ? "yes" : "NO", vs_old);
            if (!ok4) ++failures;
        }
        if (std::getenv("TQ_BENCH_TQ4")) {  // wide-column matvec timing at FFN shapes, variant 0 and 1 (prefetch)
            for (auto [br, bk] : {std::pair{17408, 5120}, std::pair{5120, 17408}}) {
                std::vector<uint8_t> bw(size_t(br) * bk / 2);
                for (auto & v : bw) v = uint8_t(byte(g));
                std::vector<__half> bs(size_t(br) * bk / 128, __float2half_rn(0.001f));
                auto * dbw = dev(bw);
                auto * dbs = dev(bs);
                std::vector<__half> bx(size_t(16) * bk, __float2half_rn(0.01f));
                auto * dbx = dev(bx);
                bf16 * dby = nullptr;
                cudaMalloc(&dby, size_t(16) * br * 2);
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0), cudaEventCreate(&e1);
                for (const int nc : {8, 10, 12, 16})
                    for (const int v : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}) {
                        if (nc > 8 && v > 1) continue;
                        for (int i = 0; i < 10; ++i) tqllm_cuda::tq4_matvec_variant(dbw, dbs, dbx, dby, br, bk, nc, v, nullptr);
                        cudaEventRecord(e0);
                        for (int i = 0; i < 50; ++i) tqllm_cuda::tq4_matvec_variant(dbw, dbs, dbx, dby, br, bk, nc, v, nullptr);
                        cudaEventRecord(e1), cudaEventSynchronize(e1);
                        float ms = 0;
                        cudaEventElapsedTime(&ms, e0, e1);
                        std::printf("bench tq4 %5d x %5d nc=%2d v=%d: %7.1f us\n", br, bk, nc, v, ms * 1000.f / 50.f);
                    }
                cudaFree(dbw), cudaFree(dbs), cudaFree(dbx), cudaFree(dby);
            }
        }
        cudaFree(dw), cudaFree(ds);
        std::printf("%-24s %s\n", "tq4_matvec_variants", same ? "PASS" : "FAIL");
        if (!same) ++failures;
    }
    {  // matvec rule table: the measured picks per (format bits, compute capability, shape), host-only lookups
        using tqllm_cuda::mvr::Kern;
        using tqllm_cuda::mvr::lookup;
        struct Case { int bits, cc, rows, k, nc; Kern kern; int pf; int mt = 1; };
        const Case cases[] = {
            {3, 86, 34816, 5120, 8, Kern::Split16, 0, 2},  // TQ3 gate/up, 3090, 8 columns: two row tiles
            {3, 86, 34816, 5120, 1, Kern::Split16, 0},     // TQ3 gate/up, 3090, 1 column: one row tile
            {3, 86, 34816, 5120, 7, Kern::Split16, 0, 2},  // TQ3 gate/up, 3090, 7 columns: two row tiles
            {3, 89, 34816, 5120, 8, Kern::Split16, 0},     // TQ3 gate/up, RTX 4090 (cc 8.9), 8 columns: one row tile
            {3, 89, 34816, 5120, 16, Kern::Split16, 0},    // TQ3 gate/up, RTX 4090, 16 columns: one row tile
            {3, 86, 34816, 5120, 6, Kern::Split16, 0},     // TQ3 gate/up, 3090, 6 columns: one row tile
            {3, 86, 34816, 5120, 16, Kern::Split16, 0, 2}, // TQ3 gate/up, 3090, 16 columns: two row tiles
            {3, 86, 34816, 5120, 12, Kern::Split16, 0, 2}, // TQ3 gate/up, 3090, 12 columns: two row tiles
            {3, 86, 16384, 5120, 16, Kern::Split16, 0, 2}, // TQ3 GDN mixer, 3090, 16 columns: two row tiles
            {3, 86, 14336, 5120, 16, Kern::Split16, 0},    // TQ3 attention mixer, 3090, 16 columns: one row tile
            {3, 120, 34816, 5120, 16, Kern::Split16, 0},   // TQ3 gate/up, 5060 Ti / 5090, 16 columns: one row tile
            {4, 86, 34816, 5120, 16, Kern::Split16, 0},    // TQ4 gate/up, 3090, 16 columns: one row tile
            {3, 86, 16384, 5120, 8, Kern::Split16, 0},     // TQ3 GDN mixer, 3090: one row tile
            {3, 86, 5120, 17408, 8, Kern::Split16, 1},   // TQ3 down, 3090
            {3, 120, 34816, 5120, 8, Kern::Split16, 0},  // TQ3 gate/up, 5060 Ti
            {3, 120, 5120, 17408, 8, Kern::Legacy, 0},   // TQ3 down, 5060 Ti
            {3, 121, 5120, 17408, 8, Kern::Legacy, 0},   // TQ3 down, GB10 (Blackwell rule)
            {3, 121, 34816, 5120, 8, Kern::Legacy, 0},   // TQ3 gate/up, GB10: legacy on every TQ3 shape
            {3, 121, 16384, 5120, 8, Kern::Legacy, 0},   // TQ3 short k, GB10
            {3, 121, 5120, 6144, 8, Kern::Legacy, 0},    // TQ3 o-proj / GDN out, GB10
            {4, 86, 34816, 5120, 8, Kern::Split16, 0},   // TQ4 gate/up
            {4, 86, 5120, 6144, 8, Kern::Legacy, 0},     // TQ4 o-proj / GDN out (few rows)
            {4, 86, 5120, 17408, 8, Kern::Legacy, 0},    // TQ4 down
            {14, 86, 34816, 5120, 8, Kern::Split16, 0},  // IQ4N gate/up
            {14, 86, 5120, 17408, 8, Kern::Split16, 0},  // IQ4N down
            {21, 86, 34816, 5120, 8, Kern::Split16, 0},  // IQ3 gate/up
            {21, 86, 5120, 17408, 8, Kern::Legacy, 0},   // IQ3 down: u4h kernel
            {3, 86, 34816, 5120, 24, Kern::Legacy, 0},   // > 16 columns: batched path
            {5, 86, 34816, 5120, 8, Kern::Legacy, 0},    // unknown format: no rule
        };
        bool ok = true;
        for (const auto & c : cases) {
            const auto p = lookup(c.bits, c.cc, c.rows, c.k, c.nc);
            const bool hit = p.kern == c.kern && (p.kern == Kern::Legacy || (p.pf == c.pf && p.mt == c.mt));
            if (!hit) std::printf("   rule miss: bits %d cc %d %d x %d nc %d\n", c.bits, c.cc, c.rows, c.k, c.nc);
            ok &= hit;
        }
        std::printf("%-24s %s\n", "matvec_rules", ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    }
    {  // TQ3 (nibble-sliced 3-bit planes A0 / A1 / C per 32 weights, levels +-{14,45,79,127}) dequant + matvec vs FP64 CPU
        const int tr = 300, tk = 5120, nb = tk / 32;
        std::vector<uint32_t> w(size_t(tr) * nb * 3);
        std::vector<uint8_t> codes(size_t(tr) * tk);
        for (auto & c : codes) c = uint8_t(byte(g) % 8);
        for (int r = 0; r < tr; ++r)
            for (int b = 0; b < nb; ++b) {
                uint32_t a[2] = {0, 0}, cs = 0;  // nibble-sliced planes (src/formats/weight/tq4.cu)
                for (int i = 0; i < 32; ++i) {
                    const uint32_t c = codes[size_t(r) * tk + b * 32 + i];
                    a[i / 16] |= (c & 3u) << (4 * (i % 8) + 2 * ((i / 8) % 2));
                    cs |= ((c >> 2) & 1u) << (4 * (i % 8) + i / 8);
                }
                uint32_t * o = &w[size_t(r) * nb * 3 + b];  // device layout: planes [A0 x nb][A1 x nb][C x nb]
                o[0] = a[0], o[nb] = a[1], o[2 * nb] = cs;
            }
        std::vector<__half> sc(size_t(tr) * tk / 128);
        for (auto & v : sc) v = __float2half_rn(0.001f * (1 + byte(g) % 50));
        static const int lv[8] = {14, 45, 79, 127, -14, -45, -79, -127};
        auto * dw = dev(w);
        auto * ds = dev(sc);
        __half * dq = nullptr;
        cudaMalloc(&dq, size_t(tr) * tk * 2);
        tqllm_cuda::tq4b3_dequant_h(reinterpret_cast<const uint8_t *>(dw), ds, dq, tr, tk, nullptr);
        const auto deq = host(dq, size_t(tr) * tk);
        bool ok = true;
        for (size_t i = 0; i < deq.size() && ok; ++i)
            ok = __half2float(deq[i]) == __half2float(__float2half_rn(float(lv[codes[i]]) * __half2float(sc[i / 128])));
        double worst = 0;
        for (const int nc : {1, 5, 8, 16, 32}) {
            std::vector<__half> x(size_t(nc) * tk);
            for (auto & v : x) v = __float2half_rn(nd(g));
            auto * dx = dev(x);
            float * dy = nullptr;
            cudaMalloc(&dy, size_t(nc) * tr * 4);
            tqllm_cuda::tq4b3_matvec(reinterpret_cast<const uint8_t *>(dw), ds, dx, dy, tr, tk, nc, nullptr);
            const auto y = host(dy, size_t(nc) * tr);
            for (int c = 0; c < nc; ++c)
                for (int r = 0; r < tr; ++r) {
                    double ref = 0, mag = 0;
                    for (int j = 0; j < tk; ++j) {
                        const double wv = __half2float(deq[size_t(r) * tk + j]), xv = __half2float(x[size_t(c) * tk + j]);
                        ref += wv * xv, mag += std::fabs(wv * xv);
                    }
                    worst = std::max(worst, std::fabs(double(y[size_t(c) * tr + r]) - ref) / (mag + 1e-9));
                }
            cudaFree(dx), cudaFree(dy);
        }
        ok = ok && worst < 2e-3;
        std::printf("%-24s %s (dequant exact, matvec worst rel %.2e)\n", "tq3_matvec_vs_cpu", ok ? "PASS" : "FAIL", worst);
        if (!ok) ++failures;
        // TQ3 verify kernel (tq3b_matvec_h_k): (a) the weight prefetch (variant 21) gives the same bits as no prefetch
        // (variant 20) at 1..16 columns; (b) width independence: a column's result does not depend on how many columns
        // are in the call (tree verify relies on it); (c) the default dispatch (auto prefetch) equals one of them;
        // (d) close to the previous block-per-lane kernel (variant 1; different MMA grouping, so not bit-equal).
        {
            using bf16 = __nv_bfloat16;
            bool same = true;
            double vs_old = 0;
            std::vector<__half> x(size_t(16) * tk);
            for (auto & v : x) v = __float2half_rn(nd(g));
            auto * dx = dev(x);
            bf16 *dy = nullptr, *dz = nullptr;
            cudaMalloc(&dy, size_t(16) * tr * 2), cudaMalloc(&dz, size_t(16) * tr * 2);
            const auto * w8 = reinterpret_cast<const uint8_t *>(dw);
            std::vector<bf16> one(size_t(16) * tr);  // every column computed alone (1-column calls)
            for (int c = 0; c < 16; ++c) {
                tqllm_cuda::tq4b3_matvec_variant(w8, ds, dx + size_t(c) * tk, dy, tr, tk, 1, 20, nullptr);
                const auto col = host(dy, size_t(tr));
                std::memcpy(one.data() + size_t(c) * tr, col.data(), size_t(tr) * 2);
            }
            for (int nc = 1; nc <= 16; ++nc) {
                tqllm_cuda::tq4b3_matvec_variant(w8, ds, dx, dy, tr, tk, nc, 20, nullptr);
                tqllm_cuda::tq4b3_matvec_variant(w8, ds, dx, dz, tr, tk, nc, 21, nullptr);
                const auto a = host(dy, size_t(nc) * tr), b = host(dz, size_t(nc) * tr);
                same &= std::memcmp(a.data(), b.data(), a.size() * 2) == 0;              // (a)
                tqllm_cuda::tq4b3_matvec_variant(w8, ds, dx, dz, tr, tk, nc, 22, nullptr);
                same &= std::memcmp(host(dz, size_t(nc) * tr).data(), a.data(), a.size() * 2) == 0;  // (a) two-step mode
                same &= std::memcmp(a.data(), one.data(), a.size() * 2) == 0;            // (b)
                tqllm_cuda::tq4b3_matvec_bf16_ld(w8, ds, dx, dz, tr, tk, nc, tr, nullptr);
                same &= std::memcmp(host(dz, size_t(nc) * tr).data(), a.data(), a.size() * 2) == 0;  // (c)
                tqllm_cuda::tq4b3_matvec_variant(w8, ds, dx, dz, tr, tk, nc, 1, nullptr);
                const auto o = host(dz, size_t(nc) * tr);
                for (size_t i = 0; i < o.size(); ++i) {
                    const double r = __bfloat162float(o[i]), q = __bfloat162float(a[i]);
                    vs_old = std::max(vs_old, std::fabs(r - q) / (std::fabs(r) + 1e-2));
                }
            }
            const bool close = vs_old < 2e-2;  // bf16 outputs: a few ulps of the output
            cudaFree(dx), cudaFree(dy), cudaFree(dz);
            std::printf("%-24s %s (prefetch / width / dispatch bit-identical %s, vs previous kernel worst rel %.2e)\n",
                        "tq3_verify_kernel", same && close ? "PASS" : "FAIL", same ? "yes" : "NO", vs_old);
            if (!(same && close)) ++failures;
        }
        cudaFree(dw), cudaFree(ds), cudaFree(dq);
    }
    {  // NVFP4 (modelopt) matvec vs FP64 CPU: E2M1 codes, E4M3 scale per 16, FP32 global scale
        const int nr = 300, nk = 2560;
        std::vector<uint8_t> w(size_t(nr) * nk / 2), sc(size_t(nr) * nk / 16);
        for (auto & v : w) v = uint8_t(byte(g));
        std::vector<float> scf(sc.size());
        for (size_t i = 0; i < sc.size(); ++i) {
            const __nv_fp8_e4m3 f(0.002f * (1 + byte(g) % 200));
            sc[i] = f.__x;
            scf[i] = float(f);
        }
        const float gs = 0.37f;
        static const float lv[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
        bool ok = true;
        double worst = 0;
        for (const int nc : {1, 3, 8}) {
            std::vector<bf16> x(size_t(nc) * nk);
            for (auto & v : x) v = __float2bfloat16_rn(nd(g));
            auto * dw = dev(w);
            auto * ds = dev(sc);
            auto * dx = dev(x);
            float * dy = nullptr;
            cudaMalloc(&dy, size_t(nc) * nr * 4);
            tqllm_cuda::nvfp4_matvec(dw, ds, gs, dx, dy, nr, nk, nc, nullptr);
            const auto y = host(dy, size_t(nc) * nr);
            for (int c = 0; c < nc; ++c)
                for (int r = 0; r < nr; ++r) {
                    double ref = 0;
                    for (int i = 0; i < nk; ++i) {
                        const uint8_t b = w[size_t(r) * nk / 2 + i / 2];
                        const int code = (i & 1) ? b >> 4 : b & 15;
                        ref += double(lv[code]) * scf[size_t(r) * nk / 16 + i / 16] * __bfloat162float(x[size_t(c) * nk + i]);
                    }
                    ref *= gs;
                    const double e = std::fabs(y[size_t(c) * nr + r] - ref) / std::fmax(1.0, std::fabs(ref));
                    worst = std::fmax(worst, e);
                }
            ok &= worst < 1e-4;
            cudaFree(dw), cudaFree(ds), cudaFree(dx), cudaFree(dy);
        }
        std::printf("%-24s max_rel %.2e  %s\n", "nvfp4_matvec", worst, ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    }
    { // embedding row
        bf16 * dy = nullptr;
        cudaMalloc(&dy, k * 2);
        tqllm_cuda::tq3_row(dw, 123, dy, k, nullptr);
        const auto yb = host(dy, k);
        std::vector<float> y(k);
        std::vector<double> ref(k);
        for (int i = 0; i < k; ++i) {
            y[i] = __bfloat162float(yb[i]);
            ref[i] = wd[size_t(123) * k + i];
        }
        check("tq3_row", y, ref, 5e-3);
    }
    { // Q6_K
        const int qrows = 257, qk = 1024, qnb = qk / 256;
        std::vector<uint8_t> q(size_t(qrows) * qnb * 210);
        for (size_t b = 0; b < size_t(qrows) * qnb; ++b) {
            uint8_t * blk = &q[b * 210];
            for (int i = 0; i < 192; ++i) blk[i] = uint8_t(byte(g));
            for (int i = 0; i < 16; ++i) blk[192 + i] = uint8_t(int8_t(byte(g) % 64 - 32));
            const __half hd = __float2half(0.001f * (1 + b % 7));
            std::memcpy(blk + 208, &hd, 2);
        }
        std::vector<float> qd(size_t(qrows) * qk);
        for (size_t b = 0; b < size_t(qrows) * qnb; ++b) deq_q6k(&q[b * 210], &qd[b * 256]);
        auto * dq = dev(q);
        for (int ncols : {1, 5, 12}) {
            std::vector<float> x(size_t(ncols) * qk);
            for (auto & v : x) v = nd(g);
            std::vector<double> ref(size_t(ncols) * qrows);
            for (int n = 0; n < ncols; ++n)
                for (int r = 0; r < qrows; ++r) {
                    double acc = 0;
                    for (int i = 0; i < qk; ++i) acc += double(qd[size_t(r) * qk + i]) * x[size_t(n) * qk + i];
                    ref[size_t(n) * qrows + r] = acc;
                }
            auto * dx = dev(x);
            float * dy = nullptr;
            cudaMalloc(&dy, ref.size() * 4);
            tqllm_cuda::q6k_matvec(dq, dx, dy, qrows, qk, ncols, nullptr);
            char name[32];
            std::snprintf(name, sizeof(name), "q6k_matvec_n%d", ncols);
            check(name, host(dy, ref.size()), ref, 1e-5);
        }
        { // int8 + fp16-scale LM head (tensor cores) vs the CPU reference, 1 and 8 columns
            int8_t * w8 = nullptr;
            __half * sc = nullptr;
            cudaMalloc(&w8, size_t(qrows) * qk);
            cudaMalloc(&sc, size_t(qrows) * qk / 16 * 2);
            tqllm_cuda::q6k_to_i8(dq, w8, sc, qrows, qk, nullptr);
            for (int ncols : {1, 8, 12}) {
                std::vector<bf16> x(size_t(ncols) * qk);
                for (auto & v : x) v = __float2bfloat16_rn(nd(g));
                std::vector<double> ref(size_t(ncols) * qrows);
                for (int n = 0; n < ncols; ++n)
                    for (int r = 0; r < qrows; ++r) {
                        double acc = 0;
                        for (int i = 0; i < qk; ++i) acc += double(qd[size_t(r) * qk + i]) * __bfloat162float(x[size_t(n) * qk + i]);
                        ref[size_t(n) * qrows + r] = acc;
                    }
                auto * dx = dev(x);
                __half * dh = nullptr;
                float * dy = nullptr;
                cudaMalloc(&dh, x.size() * 2);
                cudaMalloc(&dy, ref.size() * 4);
                tqllm_cuda::bf16_to_h(dx, dh, int(x.size()), nullptr);
                tqllm_cuda::i8h_matvec(w8, sc, dh, dy, qrows, qk, ncols, nullptr);
                char name[32];
                std::snprintf(name, sizeof(name), "i8h_lmhead_n%d", ncols);
                check(name, host(dy, ref.size()), ref, 2e-3);
            }
        }
        { // Q8_0 LM head (tied Q8_0 embeddings, Qwen3.5-4B Q8_0): the int8 copy is exact, and i8h_matvec matches the CPU
          // reference (the multi-token path refused a Q8_0 head: HTTP 500 on every request)
            const int rows8 = 96, k8 = 512;
            std::vector<uint8_t> q8(size_t(rows8) * k8 / 32 * 34);
            std::vector<double> d8(size_t(rows8) * k8);
            std::uniform_int_distribution<int> qi(-128, 127);
            for (size_t b = 0; b < q8.size() / 34; ++b) {
                const __half dh = __float2half_rn(0.001f + 0.01f * std::fabs(nd(g)));
                std::memcpy(&q8[b * 34], &dh, 2);
                for (int t = 0; t < 32; ++t) {
                    const int8_t v = int8_t(qi(g));
                    std::memcpy(&q8[b * 34 + 2 + t], &v, 1);
                    d8[b * 32 + t] = double(__half2float(dh)) * v;
                }
            }
            auto * dq8 = dev(q8);
            int8_t * w8 = nullptr;
            __half * sc = nullptr;
            cudaMalloc(&w8, size_t(rows8) * k8);
            cudaMalloc(&sc, size_t(rows8) * k8 / 16 * 2);
            tqllm_cuda::q8_0_to_i8(dq8, w8, sc, rows8, k8, nullptr);
            const auto hw = host(w8, size_t(rows8) * k8);
            const auto hs = host(sc, size_t(rows8) * k8 / 16);
            int bad = 0;
            for (size_t i = 0; i < hw.size(); ++i)
                if (double(__half2float(hs[i / 16])) * hw[i] != d8[i]) ++bad;
            std::printf("%s q8_0_to_i8 exact (%d of %zu values differ)\n", bad ? "FAIL" : "PASS", bad, hw.size());
            if (bad) ++failures;
            for (int ncols : {1, 8}) {
                std::vector<bf16> x(size_t(ncols) * k8);
                for (auto & v : x) v = __float2bfloat16_rn(nd(g));
                std::vector<double> ref(size_t(ncols) * rows8);
                for (int n = 0; n < ncols; ++n)
                    for (int r = 0; r < rows8; ++r) {
                        double acc = 0;
                        for (int i = 0; i < k8; ++i) acc += d8[size_t(r) * k8 + i] * __bfloat162float(x[size_t(n) * k8 + i]);
                        ref[size_t(n) * rows8 + r] = acc;
                    }
                auto * dx = dev(x);
                __half * dh = nullptr;
                float * dy = nullptr;
                cudaMalloc(&dh, x.size() * 2);
                cudaMalloc(&dy, ref.size() * 4);
                tqllm_cuda::bf16_to_h(dx, dh, int(x.size()), nullptr);
                tqllm_cuda::i8h_matvec(w8, sc, dh, dy, rows8, k8, ncols, nullptr);
                char name[32];
                std::snprintf(name, sizeof(name), "i8h_q8_0_head_n%d", ncols);
                check(name, host(dy, ref.size()), ref, 2e-3);
            }
        }
        bf16 * dr = nullptr;  // embedding row
        cudaMalloc(&dr, qk * 2);
        tqllm_cuda::q6k_row(dq, 77, dr, qk, nullptr);
        const auto rb = host(dr, qk);
        std::vector<float> rv(qk);
        std::vector<double> rr(qk);
        for (int i = 0; i < qk; ++i) {
            rv[i] = __bfloat162float(rb[i]);
            rr[i] = qd[size_t(77) * qk + i];
        }
        check("q6k_row", rv, rr, 5e-3);
    }
    {  // Q4_K loader (GGUF 12 -> U4H) vs the host Q4_K dequantiser
        const int qr = 48, qc = 512;
        std::vector<char> raw(size_t(qr) * qc / 256 * 144);
        for (size_t b = 0; b < raw.size() / 144; ++b) {
            char * blk = raw.data() + b * 144;
            const __half d = __float2half(0.001f * (1 + byte(g) % 50)), mn = __float2half(0.002f * (1 + byte(g) % 50));
            std::memcpy(blk, &d, 2);
            std::memcpy(blk + 2, &mn, 2);
            for (int i = 4; i < 144; ++i) blk[i] = char(byte(g));
        }
        std::vector<float> ref(size_t(qr) * qc);
        tqllm::dequantize_host(12, raw.data(), ref.data(), int64_t(ref.size()));
        std::vector<void *> keep;
        const tqllm::Upload up = [&](const void * h, size_t n) {
            void * p = nullptr;
            cudaMalloc(&p, n);
            cudaMemcpy(p, h, n, cudaMemcpyHostToDevice);
            keep.push_back(p);
            return static_cast<const void *>(p);
        };
        const auto * wf = tqllm::weight_format(12);
        const auto m = wf->load(raw, qr, qc, up, nullptr);
        __half * out = nullptr;
        cudaMalloc(&out, ref.size() * 2);
        m.fmt->dequant_h(m, out, nullptr);
        const auto hv = host(out, ref.size());
        std::vector<float> got(ref.size());
        std::vector<double> rd(ref.begin(), ref.end());
        for (size_t i = 0; i < got.size(); ++i) got[i] = __half2float(hv[i]);
        check("q4k_loader_k4", got, rd, 2e-3);
        for (int nc : {1, 3, 8, 12}) {  // matvec through the loaded format vs the host dequant
            std::vector<__half> x(size_t(nc) * qc);
            for (auto & v : x) v = __float2half(nd(g));
            std::vector<double> ref2(size_t(nc) * qr);
            for (int n = 0; n < nc; ++n)
                for (int r = 0; r < qr; ++r) {
                    double acc = 0;
                    for (int i = 0; i < qc; ++i) acc += double(ref[size_t(r) * qc + i]) * __half2float(x[size_t(n) * qc + i]);
                    ref2[size_t(n) * qr + r] = acc;
                }
            auto * dx = dev(x);
            bf16 * dy = nullptr;
            cudaMalloc(&dy, ref2.size() * 2);
            m.fmt->matvec(m, dx, dy, nc, nullptr);
            const auto yb = host(dy, ref2.size());
            std::vector<float> yv(yb.size());
            for (size_t i = 0; i < yv.size(); ++i) yv[i] = __bfloat162float(yb[i]);
            char nm[40];
            std::snprintf(nm, sizeof(nm), "q4k_%s_matvec_n%d", m.fmt->name(), nc);
            check(nm, yv, ref2, 5e-3);
            cudaFree(dx);
            cudaFree(dy);
        }
        cudaFree(out);
        for (auto * p : keep) cudaFree(p);
    }
    {  // Q5_K loader (GGUF 13 -> K5) vs the host Q5_K dequantiser: exact dequant, matvec n = 1..12
        const int qr = 48, qc = 768;
        std::vector<char> raw(size_t(qr) * qc / 256 * 176);
        for (size_t b = 0; b < raw.size() / 176; ++b) {
            char * blk = raw.data() + b * 176;
            const __half d = __float2half(0.001f * (1 + byte(g) % 50)), mn = __float2half(0.002f * (1 + byte(g) % 50));
            std::memcpy(blk, &d, 2);
            std::memcpy(blk + 2, &mn, 2);
            for (int i = 4; i < 176; ++i) blk[i] = char(byte(g));
        }
        std::vector<float> ref(size_t(qr) * qc);
        tqllm::dequantize_host(13, raw.data(), ref.data(), int64_t(ref.size()));
        std::vector<void *> keep;
        const tqllm::Upload up = [&](const void * h, size_t n) {
            void * p = nullptr;
            cudaMalloc(&p, n);
            cudaMemcpy(p, h, n, cudaMemcpyHostToDevice);
            keep.push_back(p);
            return static_cast<const void *>(p);
        };
        const auto * wf = tqllm::weight_format(13);
        const auto m = wf->load(raw, qr, qc, up, nullptr);
        __half * out = nullptr;
        cudaMalloc(&out, ref.size() * 2);
        m.fmt->dequant_h(m, out, nullptr);
        const auto hv = host(out, ref.size());
        std::vector<float> got(ref.size());
        std::vector<double> rd(ref.begin(), ref.end());
        for (size_t i = 0; i < got.size(); ++i) got[i] = __half2float(hv[i]);
        check("q5k_loader_k5", got, rd, 2e-3);
        for (int nc : {1, 3, 8, 12}) {  // matvec through the loaded format vs the host dequant
            std::vector<__half> x(size_t(nc) * qc);
            for (auto & v : x) v = __float2half(nd(g));
            std::vector<double> ref2(size_t(nc) * qr);
            for (int n = 0; n < nc; ++n)
                for (int r = 0; r < qr; ++r) {
                    double acc = 0;
                    for (int i = 0; i < qc; ++i) acc += double(ref[size_t(r) * qc + i]) * __half2float(x[size_t(n) * qc + i]);
                    ref2[size_t(n) * qr + r] = acc;
                }
            auto * dx = dev(x);
            bf16 * dy = nullptr;
            cudaMalloc(&dy, ref2.size() * 2);
            m.fmt->matvec(m, dx, dy, nc, nullptr);
            const auto yb = host(dy, ref2.size());
            std::vector<float> yv(yb.size());
            for (size_t i = 0; i < yv.size(); ++i) yv[i] = __bfloat162float(yb[i]);
            char nm[40];
            std::snprintf(nm, sizeof(nm), "q5k_%s_matvec_n%d", m.fmt->name(), nc);
            check(nm, yv, ref2, 5e-3);
            cudaFree(dx);
            cudaFree(dy);
        }
        cudaFree(out);
        for (auto * p : keep) cudaFree(p);
    }
    {  // Q3_K loader (GGUF 11 -> K3): dequant and matvec vs the host Q3_K dequantiser
        const int qr = 40, qc = 768;
        std::vector<char> raw(size_t(qr) * qc / 256 * 110);
        for (size_t b = 0; b < raw.size() / 110; ++b) {
            char * blk = raw.data() + b * 110;
            for (int i = 0; i < 108; ++i) blk[i] = char(byte(g));
            const __half d = __float2half(0.0005f * (1 + byte(g) % 40));
            std::memcpy(blk + 108, &d, 2);
        }
        std::vector<float> ref(size_t(qr) * qc);
        tqllm::dequantize_host(11, raw.data(), ref.data(), int64_t(ref.size()));
        std::vector<void *> keep;
        const tqllm::Upload up = [&](const void * h, size_t n) {
            void * p = nullptr;
            cudaMalloc(&p, n);
            cudaMemcpy(p, h, n, cudaMemcpyHostToDevice);
            keep.push_back(p);
            return static_cast<const void *>(p);
        };
        const auto m = tqllm::weight_format(11)->load(raw, qr, qc, up, nullptr);
        __half * out = nullptr;
        cudaMalloc(&out, ref.size() * 2);
        m.fmt->dequant_h(m, out, nullptr);
        const auto hv = host(out, ref.size());
        std::vector<float> got(ref.size());
        std::vector<double> rd(ref.begin(), ref.end());
        for (size_t i = 0; i < got.size(); ++i) got[i] = __half2float(hv[i]);
        check("q3k_loader_k3", got, rd, 2e-3);
        for (int nc : {1, 3, 8, 12}) {
            std::vector<__half> x(size_t(nc) * qc);
            for (auto & v : x) v = __float2half(nd(g));
            std::vector<double> ref2(size_t(nc) * qr);
            for (int n = 0; n < nc; ++n)
                for (int r = 0; r < qr; ++r) {
                    double acc = 0;
                    for (int i = 0; i < qc; ++i) acc += double(ref[size_t(r) * qc + i]) * __half2float(x[size_t(n) * qc + i]);
                    ref2[size_t(n) * qr + r] = acc;
                }
            auto * dx = dev(x);
            bf16 * dy = nullptr;
            cudaMalloc(&dy, ref2.size() * 2);
            m.fmt->matvec(m, dx, dy, nc, nullptr);
            const auto yb = host(dy, ref2.size());
            std::vector<float> yv(yb.size());
            for (size_t i = 0; i < yv.size(); ++i) yv[i] = __bfloat162float(yb[i]);
            char nm[40];
            std::snprintf(nm, sizeof(nm), "q3k_K3_matvec_n%d", nc);
            check(nm, yv, ref2, 5e-3);
            cudaFree(dx);
            cudaFree(dy);
        }
        cudaFree(out);
        for (auto * p : keep) cudaFree(p);
    }
    // UD types (IQ4_NL, ...): loader dequant and matvec (1..16 columns) vs the host dequantiser of the GGUF type
    auto ud_case = [&](const char * nm, uint32_t type, int be, int bb, int qr, int qc, auto fill) {
        std::vector<char> raw(size_t(qr) * qc / be * bb);
        for (size_t b = 0; b < raw.size() / bb; ++b) fill(reinterpret_cast<uint8_t *>(raw.data() + b * bb));
        std::vector<float> ref(size_t(qr) * qc);
        tqllm::dequantize_host(type, raw.data(), ref.data(), int64_t(ref.size()));
        std::vector<void *> keep;
        const tqllm::Upload up = [&](const void * h, size_t n) {
            void * p = nullptr;
            cudaMalloc(&p, n);
            cudaMemcpy(p, h, n, cudaMemcpyHostToDevice);
            keep.push_back(p);
            return static_cast<const void *>(p);
        };
        const auto m = tqllm::weight_format(type)->load(raw, qr, qc, up, nullptr);
        __half * out = nullptr;
        cudaMalloc(&out, ref.size() * 2);
        m.fmt->dequant_h(m, out, nullptr);
        const auto hv = host(out, ref.size());
        std::vector<float> got(ref.size());
        std::vector<double> rd(ref.begin(), ref.end());
        for (size_t i = 0; i < got.size(); ++i) got[i] = __half2float(hv[i]);
        char cn[48];
        std::snprintf(cn, sizeof(cn), "%s_dequant", nm);
        check(cn, got, rd, 2e-3);
        for (int nc : {1, 3, 8, 12, 16}) {
            std::vector<__half> x(size_t(nc) * qc);
            for (auto & v : x) v = __float2half(nd(g));
            std::vector<double> ref2(size_t(nc) * qr);
            for (int n = 0; n < nc; ++n)
                for (int r = 0; r < qr; ++r) {
                    double acc = 0;
                    for (int i = 0; i < qc; ++i) acc += double(ref[size_t(r) * qc + i]) * __half2float(x[size_t(n) * qc + i]);
                    ref2[size_t(n) * qr + r] = acc;
                }
            auto * dx = dev(x);
            bf16 * dy = nullptr;
            cudaMalloc(&dy, ref2.size() * 2);
            m.fmt->matvec(m, dx, dy, nc, nullptr);
            const auto yb = host(dy, ref2.size());
            std::vector<float> yv(yb.size());
            for (size_t i = 0; i < yv.size(); ++i) yv[i] = __bfloat162float(yb[i]);
            std::snprintf(cn, sizeof(cn), "%s_matvec_n%d", nm, nc);
            check(cn, yv, ref2, 5e-3);
            cudaFree(dx);
            cudaFree(dy);
        }
        for (int nc : {40, 200}) {  // fused prefill GEMM (formats with fused_gemm_cols())
            if (m.fmt->fused_gemm_cols() < nc) continue;
            std::vector<__half> x(size_t(nc) * qc);
            for (auto & v : x) v = __float2half(nd(g));
            std::vector<double> ref2(size_t(nc) * qr);
            for (int n = 0; n < nc; ++n)
                for (int r = 0; r < qr; ++r) {
                    double acc = 0;
                    for (int i = 0; i < qc; ++i) acc += double(ref[size_t(r) * qc + i]) * __half2float(x[size_t(n) * qc + i]);
                    ref2[size_t(n) * qr + r] = acc;
                }
            auto * dx = dev(x);
            bf16 * dy = nullptr;
            cudaMalloc(&dy, ref2.size() * 2);
            m.fmt->gemm(m, dx, dy, nc, nullptr);
            const auto yb = host(dy, ref2.size());
            std::vector<float> yv(yb.size());
            for (size_t i = 0; i < yv.size(); ++i) yv[i] = __bfloat162float(yb[i]);
            std::snprintf(cn, sizeof(cn), "%s_gemm_n%d", nm, nc);
            check(cn, yv, ref2, 5e-3);
            cudaFree(dx);
            cudaFree(dy);
        }
        cudaFree(out);
        for (auto * p : keep) cudaFree(p);
    };
    ud_case("iq4nl_IQ4L", 20, 32, 18, 40, 768, [&](uint8_t * blk) {
        const __half d = __float2half(0.002f * (1 + byte(g) % 40) * (byte(g) % 2 ? 1 : -1));
        std::memcpy(blk, &d, 2);
        for (int i = 2; i < 18; ++i) blk[i] = uint8_t(byte(g));
    });
    ud_case("q5k_K5", 13, 256, 176, 40, 768, [&](uint8_t * blk) {
        const __half d = __float2half(0.0004f * (1 + byte(g) % 40)), dm = __float2half(0.0006f * (1 + byte(g) % 40));
        std::memcpy(blk, &d, 2);
        std::memcpy(blk + 2, &dm, 2);
        for (int i = 4; i < 176; ++i) blk[i] = uint8_t(byte(g));
    });
    ud_case("q6k_K6", 14, 256, 210, 40, 768, [&](uint8_t * blk) {
        for (int i = 0; i < 208; ++i) blk[i] = uint8_t(byte(g));
        const __half d = __float2half(0.0002f * (1 + byte(g) % 40));
        std::memcpy(blk + 208, &d, 2);
    });
    auto ud_fill = [&](int bb, int doff) {
        return [&, bb, doff](uint8_t * blk) {
            for (int i = 0; i < bb; ++i) blk[i] = uint8_t(byte(g));
            const __half d = __float2half(0.0004f * (1 + byte(g) % 40));
            if (doff == 48) {
                uint16_t hu = 0, sc[4];
                std::memcpy(&hu, &d, 2);
                std::memcpy(sc, blk + 48, 8);
                for (int j = 0; j < 4; ++j) sc[j] = uint16_t((sc[j] & 0x0FFFu) | (((hu >> (4 * j)) & 0xFu) << 12));
                std::memcpy(blk + 48, sc, 8);
                return;
            }
            std::memcpy(blk + doff, &d, 2);
            if (doff == 80) std::memcpy(blk + 82, &d, 2);  // Q2_K dmin
        };
    };
    ud_case("iq2xxs_IQ2X", 16, 256, 66, 40, 768, ud_fill(66, 0));
    ud_case("iq2xs_IQ2W", 17, 256, 74, 40, 768, ud_fill(74, 0));
    ud_case("iq2s_IQ2S", 22, 256, 82, 40, 768, ud_fill(82, 0));
    ud_case("iq1s_IQ1S", 19, 256, 50, 40, 768, ud_fill(50, 0));
    ud_case("iq1m_IQ1M", 29, 256, 56, 40, 768, ud_fill(56, 48));
    ud_case("q2k_K2", 10, 256, 84, 40, 768, ud_fill(84, 80));
    ud_case("iq4xs_IQ4N", 23, 256, 136, 40, 768, ud_fill(136, 0));
    ud_case("q80_I8H", 8, 32, 34, 40, 768, ud_fill(34, 0));
    {  // IQ4_XS loader (GGUF 23 -> IQ4): dequant and matvec vs the host IQ4_XS dequantiser
        const int qr = 40, qc = 768;
        std::vector<char> raw(size_t(qr) * qc / 256 * 136);
        for (size_t b = 0; b < raw.size() / 136; ++b) {
            char * blk = raw.data() + b * 136;
            for (int i = 2; i < 136; ++i) blk[i] = char(byte(g));
            const __half d = __float2half(0.0005f * (1 + byte(g) % 40));
            std::memcpy(blk, &d, 2);
        }
        std::vector<float> ref(size_t(qr) * qc);
        tqllm::dequantize_host(23, raw.data(), ref.data(), int64_t(ref.size()));
        std::vector<void *> keep;
        const tqllm::Upload up = [&](const void * h, size_t n) {
            void * p = nullptr;
            cudaMalloc(&p, n);
            cudaMemcpy(p, h, n, cudaMemcpyHostToDevice);
            keep.push_back(p);
            return static_cast<const void *>(p);
        };
        const auto m = tqllm::weight_format(23)->load(raw, qr, qc, up, nullptr);
        __half * out = nullptr;
        cudaMalloc(&out, ref.size() * 2);
        m.fmt->dequant_h(m, out, nullptr);
        const auto hv = host(out, ref.size());
        std::vector<float> got(ref.size());
        std::vector<double> rd(ref.begin(), ref.end());
        for (size_t i = 0; i < got.size(); ++i) got[i] = __half2float(hv[i]);
        check("iq4xs_loader_iq4", got, rd, 2e-3);
        for (int nc : {1, 3, 8, 12}) {
            std::vector<__half> x(size_t(nc) * qc);
            for (auto & v : x) v = __float2half(nd(g));
            std::vector<double> ref2(size_t(nc) * qr);
            for (int n = 0; n < nc; ++n)
                for (int r = 0; r < qr; ++r) {
                    double acc = 0;
                    for (int i = 0; i < qc; ++i) acc += double(ref[size_t(r) * qc + i]) * __half2float(x[size_t(n) * qc + i]);
                    ref2[size_t(n) * qr + r] = acc;
                }
            auto * dx = dev(x);
            bf16 * dy = nullptr;
            cudaMalloc(&dy, ref2.size() * 2);
            m.fmt->matvec(m, dx, dy, nc, nullptr);
            const auto yb = host(dy, ref2.size());
            std::vector<float> yv(yb.size());
            for (size_t i = 0; i < yv.size(); ++i) yv[i] = __bfloat162float(yb[i]);
            char nm[40];
            std::snprintf(nm, sizeof(nm), "iq4xs_IQ4_matvec_n%d", nc);
            check(nm, yv, ref2, 5e-3);
            cudaFree(dx);
            cudaFree(dy);
        }
        cudaFree(out);
        for (auto * p : keep) cudaFree(p);
    }
    {  // IQ3_S loader (GGUF 21 -> IQ3): dequant and matvec vs the host IQ3_S dequantiser
        const int qr = 40, qc = 768;
        std::vector<char> raw(size_t(qr) * qc / 256 * 110);
        for (size_t b = 0; b < raw.size() / 110; ++b) {
            char * blk = raw.data() + b * 110;
            for (int i = 2; i < 110; ++i) blk[i] = char(byte(g));
            const __half d = __float2half(0.0005f * (1 + byte(g) % 40));
            std::memcpy(blk, &d, 2);
        }
        std::vector<float> ref(size_t(qr) * qc);
        tqllm::dequantize_host(21, raw.data(), ref.data(), int64_t(ref.size()));
        std::vector<void *> keep;
        const tqllm::Upload up = [&](const void * h, size_t n) {
            void * p = nullptr;
            cudaMalloc(&p, n);
            cudaMemcpy(p, h, n, cudaMemcpyHostToDevice);
            keep.push_back(p);
            return static_cast<const void *>(p);
        };
        const auto m = tqllm::weight_format(21)->load(raw, qr, qc, up, nullptr);
        __half * out = nullptr;
        cudaMalloc(&out, ref.size() * 2);
        m.fmt->dequant_h(m, out, nullptr);
        const auto hv = host(out, ref.size());
        std::vector<float> got(ref.size());
        std::vector<double> rd(ref.begin(), ref.end());
        for (size_t i = 0; i < got.size(); ++i) got[i] = __half2float(hv[i]);
        check("iq3s_loader_iq3", got, rd, 2e-3);
        for (int nc : {1, 3, 8, 12}) {
            std::vector<__half> x(size_t(nc) * qc);
            for (auto & v : x) v = __float2half(nd(g));
            std::vector<double> ref2(size_t(nc) * qr);
            for (int n = 0; n < nc; ++n)
                for (int r = 0; r < qr; ++r) {
                    double acc = 0;
                    for (int i = 0; i < qc; ++i) acc += double(ref[size_t(r) * qc + i]) * __half2float(x[size_t(n) * qc + i]);
                    ref2[size_t(n) * qr + r] = acc;
                }
            auto * dx = dev(x);
            bf16 * dy = nullptr;
            cudaMalloc(&dy, ref2.size() * 2);
            m.fmt->matvec(m, dx, dy, nc, nullptr);
            const auto yb = host(dy, ref2.size());
            std::vector<float> yv(yb.size());
            for (size_t i = 0; i < yv.size(); ++i) yv[i] = __bfloat162float(yb[i]);
            char nm[40];
            std::snprintf(nm, sizeof(nm), "iq3s_IQ3_matvec_n%d", nc);
            check(nm, yv, ref2, 5e-3);
            cudaFree(dx);
            cudaFree(dy);
        }
        cudaFree(out);
        for (auto * p : keep) cudaFree(p);
    }
    {  // IQ3_XXS loader (GGUF 18 -> IQ3X): dequant and matvec vs the host IQ3_XXS dequantiser
        const int qr = 40, qc = 768;
        std::vector<char> raw(size_t(qr) * qc / 256 * 98);
        for (size_t b = 0; b < raw.size() / 98; ++b) {
            char * blk = raw.data() + b * 98;
            for (int i = 2; i < 98; ++i) blk[i] = char(byte(g));
            const __half d = __float2half(0.0005f * (1 + byte(g) % 40));
            std::memcpy(blk, &d, 2);
        }
        std::vector<float> ref(size_t(qr) * qc);
        tqllm::dequantize_host(18, raw.data(), ref.data(), int64_t(ref.size()));
        std::vector<void *> keep;
        const tqllm::Upload up = [&](const void * h, size_t n) {
            void * p = nullptr;
            cudaMalloc(&p, n);
            cudaMemcpy(p, h, n, cudaMemcpyHostToDevice);
            keep.push_back(p);
            return static_cast<const void *>(p);
        };
        const auto m = tqllm::weight_format(18)->load(raw, qr, qc, up, nullptr);
        __half * out = nullptr;
        cudaMalloc(&out, ref.size() * 2);
        m.fmt->dequant_h(m, out, nullptr);
        const auto hv = host(out, ref.size());
        std::vector<float> got(ref.size());
        std::vector<double> rd(ref.begin(), ref.end());
        for (size_t i = 0; i < got.size(); ++i) got[i] = __half2float(hv[i]);
        check("iq3xxs_loader_iq3x", got, rd, 2e-3);
        for (int nc : {1, 3, 8, 12}) {
            std::vector<__half> x(size_t(nc) * qc);
            for (auto & v : x) v = __float2half(nd(g));
            std::vector<double> ref2(size_t(nc) * qr);
            for (int n = 0; n < nc; ++n)
                for (int r = 0; r < qr; ++r) {
                    double acc = 0;
                    for (int i = 0; i < qc; ++i) acc += double(ref[size_t(r) * qc + i]) * __half2float(x[size_t(n) * qc + i]);
                    ref2[size_t(n) * qr + r] = acc;
                }
            auto * dx = dev(x);
            bf16 * dy = nullptr;
            cudaMalloc(&dy, ref2.size() * 2);
            m.fmt->matvec(m, dx, dy, nc, nullptr);
            const auto yb = host(dy, ref2.size());
            std::vector<float> yv(yb.size());
            for (size_t i = 0; i < yv.size(); ++i) yv[i] = __bfloat162float(yb[i]);
            char nm[40];
            std::snprintf(nm, sizeof(nm), "iq3xxs_IQ3X_matvec_n%d", nc);
            check(nm, yv, ref2, 5e-3);
            cudaFree(dx);
            cudaFree(dy);
        }
        cudaFree(out);
        for (auto * p : keep) cudaFree(p);
    }
    extern void run_nc_exp_mt_tests(int & failures);
    run_nc_exp_mt_tests(failures);
    {  // Q6_K loader (GGUF 14 -> I8H) + I8H prefill dequant vs the host Q6_K dequantiser
        const int qr = 40, qc = 768;
        std::vector<char> raw(size_t(qr) * qc / 256 * 210);
        for (size_t b = 0; b < raw.size() / 210; ++b) {
            char * blk = raw.data() + b * 210;
            for (int i = 0; i < 192; ++i) blk[i] = char(byte(g));
            for (int i = 192; i < 208; ++i) blk[i] = char(byte(g) % 128 - 64);
            const __half d = __float2half(0.0005f * (1 + byte(g) % 40));
            std::memcpy(blk + 208, &d, 2);
        }
        std::vector<float> ref(size_t(qr) * qc);
        tqllm::dequantize_host(14, raw.data(), ref.data(), int64_t(ref.size()));
        std::vector<void *> keep;
        const tqllm::Upload up = [&](const void * h, size_t n) {
            void * p = nullptr;
            cudaMalloc(&p, n);
            cudaMemcpy(p, h, n, cudaMemcpyHostToDevice);
            keep.push_back(p);
            return static_cast<const void *>(p);
        };
        const auto m = tqllm::weight_format(14)->load(raw, qr, qc, up, nullptr);
        __half * out = nullptr;
        cudaMalloc(&out, ref.size() * 2);
        m.fmt->dequant_h(m, out, nullptr);
        const auto hv = host(out, ref.size());
        std::vector<float> got(ref.size());
        std::vector<double> rd(ref.begin(), ref.end());
        for (size_t i = 0; i < got.size(); ++i) got[i] = __half2float(hv[i]);
        check("q6k_loader_k6", got, rd, 2e-3);
        cudaFree(out);
        for (auto * p : keep) cudaFree(p);
    }
    {  // strided output (matvec_ld) of every Plain loader format + composite fused groups: bitwise vs plain matvec
        const int qc = 768;
        std::vector<void *> keep;
        const tqllm::Upload up = [&](const void * h, size_t n) {
            void * p = nullptr;
            cudaMalloc(&p, n);
            cudaMemcpy(p, h, n, cudaMemcpyHostToDevice);
            keep.push_back(p);
            return static_cast<const void *>(p);
        };
        auto make = [&](uint32_t ty, int r) {  // random blocks with sane FP16 scales
            const int bs = ty == 12 ? 144 : ty == 13 ? 176 : ty == 20 ? 18 : ty == 11 ? 110 : ty == 23 ? 136 : ty == 21 ? 110 : ty == 18 ? 98 : 210;
            const int be = ty == 20 ? 32 : 256;
            const int doff = ty == 11 ? 108 : ty == 14 ? 208 : 0;
            std::vector<char> raw(size_t(r) * qc / be * bs);
            for (size_t b = 0; b < raw.size() / bs; ++b) {
                char * blk = raw.data() + b * bs;
                for (int i = 0; i < bs; ++i) blk[i] = char(byte(g));
                if (ty == 14)
                    for (int i = 192; i < 208; ++i) blk[i] = char(byte(g) % 128 - 64);
                const __half d = __float2half(0.0005f * (1 + byte(g) % 40));
                std::memcpy(blk + doff, &d, 2);
                if (ty == 12 || ty == 13) std::memcpy(blk + 2, &d, 2);  // dmin
            }
            return tqllm::weight_format(ty)->load(raw, r, qc, up, nullptr);
        };
        auto bits = [](const bf16 * p, size_t n) {
            const auto h = host(p, n);
            std::vector<uint16_t> b(n);
            std::memcpy(b.data(), h.data(), n * 2);
            return b;
        };
        int bad = 0;
        for (uint32_t ty : {12u, 13u, 11u, 23u, 20u, 21u, 18u, 14u}) {
            const int qr = 40, ld = qr + 24;
            const auto m = make(ty, qr);
            if (!m.fmt->has_matvec_ld()) { std::printf("FAIL ld_%u: no matvec_ld\n", ty); ++bad; continue; }
            for (int nc : {1, 3, 8, 12, 32}) {
                if (nc > m.fmt->max_batch_cols()) continue;
                std::vector<__half> x(size_t(nc) * qc);
                for (auto & v : x) v = __float2half(nd(g));
                auto * dx = dev(x);
                bf16 *y0 = nullptr, *y1 = nullptr;
                cudaMalloc(&y0, size_t(nc) * qr * 2);
                cudaMalloc(&y1, size_t(nc) * ld * 2);
                cudaMemset(y1, 0x7F, size_t(nc) * ld * 2);
                m.fmt->matvec(m, dx, y0, nc, nullptr);
                m.fmt->matvec_ld(m, dx, y1, nc, ld, nullptr);
                const auto a = bits(y0, size_t(nc) * qr), b = bits(y1, size_t(nc) * ld);
                int e = 0;
                for (int n = 0; n < nc; ++n)
                    for (int r = 0; r < ld; ++r)
                        e += r < qr ? b[size_t(n) * ld + r] != a[size_t(n) * qr + r] : b[size_t(n) * ld + r] != 0x7F7F;
                if (e) { std::printf("FAIL ld_%s_n%d: %d mismatches\n", m.fmt->name(), nc, e); ++bad; }
                cudaFree(dx);
                cudaFree(y0);
                cudaFree(y1);
            }
        }
        {  // composite K4 (Q4_K) + IQ3 (IQ3_S) + K6 (Q6_K): matvec / dequant equal to the parts', in row order
            const std::vector<tqllm::Mat> parts = {make(12, 48), make(21, 32), make(14, 16)};
            auto c = tqllm::composite_format(parts);
            const auto cm = tqllm::composite_mat(*c);
            const int R = cm.rows;
            if (R != 96 || c->max_batch_cols() != 32 || std::string(c->name()) != "K4+IQ3+K6") {
                std::printf("FAIL composite shape: rows %d batch %d name %s\n", R, c->max_batch_cols(), c->name());
                ++bad;
            }
            for (int nc : {1, 3, 8}) {
                std::vector<__half> x(size_t(nc) * qc);
                for (auto & v : x) v = __float2half(nd(g));
                auto * dx = dev(x);
                bf16 *yc = nullptr, *yp = nullptr;
                cudaMalloc(&yc, size_t(nc) * R * 2);
                cudaMalloc(&yp, size_t(nc) * 48 * 2);
                c->matvec(cm, dx, yc, nc, nullptr);
                const auto bc = bits(yc, size_t(nc) * R);
                int e = 0, r0 = 0;
                for (const auto & p : parts) {
                    p.fmt->matvec(p, dx, yp, nc, nullptr);
                    const auto bp = bits(yp, size_t(nc) * p.rows);
                    for (int n = 0; n < nc; ++n)
                        for (int r = 0; r < p.rows; ++r) e += bc[size_t(n) * R + r0 + r] != bp[size_t(n) * p.rows + r];
                    r0 += p.rows;
                }
                if (e) { std::printf("FAIL composite_matvec_n%d: %d mismatches\n", nc, e); ++bad; }
                cudaFree(dx);
                cudaFree(yc);
                cudaFree(yp);
            }
            __half *dc = nullptr, *dp = nullptr;
            cudaMalloc(&dc, size_t(R) * qc * 2);
            cudaMalloc(&dp, size_t(48) * qc * 2);
            c->dequant_h(cm, dc, nullptr);
            const auto hc = host(dc, size_t(R) * qc);
            int e = 0, r0 = 0;
            for (const auto & p : parts) {
                p.fmt->dequant_h(p, dp, nullptr);
                const auto hp = host(dp, size_t(p.rows) * qc);
                e += std::memcmp(hc.data() + size_t(r0) * qc, hp.data(), size_t(p.rows) * qc * 2) != 0;
                r0 += p.rows;
            }
            if (e) { std::printf("FAIL composite_dequant: %d parts differ\n", e); ++bad; }
            cudaFree(dc);
            cudaFree(dp);
            const std::vector<tqllm::Mat> mixed_cols = {make(12, 16), tqllm::Mat{parts[1].p, 1006, 16, 512, parts[1].aux, parts[1].fmt}};
            if (tqllm::composite_format(mixed_cols)) { std::printf("FAIL composite accepted mismatched cols\n"); ++bad; }
        }
        std::printf("%s matvec_ld / composite (%d failures)\n", bad ? "FAIL" : "ok  ", bad);
        if (bad) failures += bad;
        for (auto * p : keep) cudaFree(p);
    }
    {  // Q3_K embedding rows (exact vs host) and Q5_K head -> int8 (within half an int8 step of the host Q5_K values)
        const int qc = 1024, nr = 12;
        int bad = 0;
        std::vector<char> q3(size_t(nr) * qc / 256 * 110), q5(size_t(nr) * qc / 256 * 176);
        for (size_t b = 0; b < q3.size() / 110; ++b) {
            for (int i = 0; i < 110; ++i) q3[b * 110 + i] = char(byte(g));
            const __half d = __float2half(0.0005f * (1 + byte(g) % 40));
            std::memcpy(q3.data() + b * 110 + 108, &d, 2);
        }
        for (size_t b = 0; b < q5.size() / 176; ++b) {
            for (int i = 0; i < 176; ++i) q5[b * 176 + i] = char(byte(g));
            const __half d = __float2half(0.0005f * (1 + byte(g) % 40)), dm = __float2half(0.0003f * (1 + byte(g) % 40));
            std::memcpy(q5.data() + b * 176, &d, 2);
            std::memcpy(q5.data() + b * 176 + 2, &dm, 2);
        }
        std::vector<float> r3(size_t(nr) * qc), r5(size_t(nr) * qc);
        tqllm::dequantize_host(11, q3.data(), r3.data(), int64_t(r3.size()));
        tqllm::dequantize_host(13, q5.data(), r5.data(), int64_t(r5.size()));
        const std::vector<uint32_t> toks = {7, 0, 11, 3};
        auto * d3 = dev(q3);
        auto * dt = dev(toks);
        bf16 * ye = nullptr;
        cudaMalloc(&ye, toks.size() * qc * 2);
        tqllm_cuda::embed_multi_q3k(d3, dt, int(toks.size()), ye, qc, nullptr);
        const auto he = host(ye, toks.size() * qc);
        for (size_t n = 0; n < toks.size(); ++n)
            for (int i = 0; i < qc; ++i) {
                const float want = __bfloat162float(__float2bfloat16_rn(r3[size_t(toks[n]) * qc + i]));
                if (__bfloat162float(he[n * qc + i]) != want) ++bad;
            }
        auto * d5 = dev(q5);
        int8_t * w8 = nullptr;
        __half * s8 = nullptr;
        cudaMalloc(&w8, r5.size());
        cudaMalloc(&s8, r5.size() / 16 * 2);
        tqllm_cuda::q5k_to_i8(d5, w8, s8, nr, qc, nullptr);
        const auto hw = host(w8, r5.size());
        const auto hs = host(s8, r5.size() / 16);
        double worst = 0;
        for (size_t i = 0; i < r5.size(); ++i) {
            const float st = __half2float(hs[i / 16]);
            const double err = std::fabs(double(hw[i]) * st - r5[i]);
            worst = std::max(worst, err / std::max(1e-12, double(st)));
        }
        if (worst > 0.51) ++bad;
        std::printf("%s q3k_embed / q5k_to_i8 (%d failures, worst %.3f int8 steps)\n", bad ? "FAIL" : "ok  ", bad, worst);
        failures += bad;
        cudaFree(d3);
        cudaFree(dt);
        cudaFree(ye);
        cudaFree(d5);
        cudaFree(w8);
        cudaFree(s8);
    }
    {  // IQ3_S embedding rows: GPU iq3s_row / embed_multi_iq3s vs the host iq3s reference, bitwise in bf16
        const int qc = 1024, nr = 12;
        int bad = 0;
        std::vector<char> q3s(size_t(nr) * qc / 256 * 110);
        for (size_t b = 0; b < q3s.size() / 110; ++b) {
            for (int i = 0; i < 110; ++i) q3s[b * 110 + i] = char(byte(g));
            const __half d = __float2half(0.0005f * (1 + byte(g) % 40));
            std::memcpy(q3s.data() + b * 110, &d, 2);
        }
        std::vector<float> r3s(size_t(nr) * qc);
        tqllm::dequantize_host(21, q3s.data(), r3s.data(), int64_t(r3s.size()));
        auto * d3s = dev(q3s);
        // single-row path (decode step)
        bf16 * yr = nullptr;
        cudaMalloc(&yr, qc * 2);
        tqllm_cuda::iq3s_row(d3s, 7, yr, qc, nullptr);
        const auto hr = host(yr, qc);
        for (int i = 0; i < qc; ++i)
            if (__bfloat162float(hr[i]) != __bfloat162float(__float2bfloat16_rn(r3s[size_t(7) * qc + i]))) ++bad;
        // multi-token path (prefill), ids on the device (graph-capturable shape)
        const std::vector<uint32_t> toks = {7, 0, 11, 3};
        auto * dt = dev(toks);
        bf16 * ye = nullptr;
        cudaMalloc(&ye, toks.size() * qc * 2);
        tqllm_cuda::embed_multi_iq3s(d3s, dt, int(toks.size()), ye, qc, nullptr);
        const auto he = host(ye, toks.size() * qc);
        for (size_t n = 0; n < toks.size(); ++n)
            for (int i = 0; i < qc; ++i) {
                const float want = __bfloat162float(__float2bfloat16_rn(r3s[size_t(toks[n]) * qc + i]));
                if (__bfloat162float(he[n * qc + i]) != want) ++bad;
            }
        std::printf("%s iq3s_embed (single-row + multi-token, %d failures)\n", bad ? "FAIL" : "ok  ", bad);
        failures += bad;
        cudaFree(d3s);
        cudaFree(dt);
        cudaFree(yr);
        cudaFree(ye);
    }
    {  // IQ4_XS embedding rows (llama.cpp IQ4_XS GGUFs keep token_embd in IQ4_XS): GPU iq4xs_row / embed_multi_iq4xs
       // vs the host iq4xs reference, bitwise in bf16
        const int qc = 1024, nr = 12;
        int bad = 0;
        std::vector<char> q4x(size_t(nr) * qc / 256 * 136);
        for (size_t b = 0; b < q4x.size() / 136; ++b) {
            for (int i = 2; i < 136; ++i) q4x[b * 136 + i] = char(byte(g));  // scales_h, scales_l, qs: every bit pattern
            const __half d = __float2half(0.0005f * (1 + byte(g) % 40));
            std::memcpy(q4x.data() + b * 136, &d, 2);
        }
        std::vector<float> r4x(size_t(nr) * qc);
        tqllm::dequantize_host(23, q4x.data(), r4x.data(), int64_t(r4x.size()));
        auto * d4x = dev(q4x);
        bf16 * yr = nullptr;
        cudaMalloc(&yr, qc * 2);
        tqllm_cuda::iq4xs_row(d4x, 9, yr, qc, nullptr);
        const auto hr = host(yr, qc);
        for (int i = 0; i < qc; ++i)
            if (__bfloat162float(hr[i]) != __bfloat162float(__float2bfloat16_rn(r4x[size_t(9) * qc + i]))) ++bad;
        const std::vector<uint32_t> toks = {9, 0, 11, 4, 9};
        auto * dt = dev(toks);
        bf16 * ye = nullptr;
        cudaMalloc(&ye, toks.size() * qc * 2);
        tqllm_cuda::embed_multi_iq4xs(d4x, dt, int(toks.size()), ye, qc, nullptr);
        const auto he = host(ye, toks.size() * qc);
        for (size_t n = 0; n < toks.size(); ++n)
            for (int i = 0; i < qc; ++i) {
                const float want = __bfloat162float(__float2bfloat16_rn(r4x[size_t(toks[n]) * qc + i]));
                if (__bfloat162float(he[n * qc + i]) != want) ++bad;
            }
        std::printf("%s iq4xs_embed (single-row + multi-token, %d failures)\n", bad ? "FAIL" : "ok  ", bad);
        failures += bad;
        cudaFree(d4x);
        cudaFree(dt);
        cudaFree(yr);
        cudaFree(ye);
    }
    {  // interleaved M-RoPE: t = h = w = p bitwise equal to the 1-D rotation; image positions vs a host reference
        const int n = 5, heads = 3, dim = 256, rot = 64, ts = heads * dim;
        const int3 sec = {11, 11, 10};
        std::vector<bf16> x(size_t(n) * ts);
        for (auto & v : x) v = __float2bfloat16_rn(nd(g));
        const int p0 = 4321;
        std::vector<int> pos = {p0, p0 + 1}, tab(size_t(n) * 4), tab2(size_t(n) * 4);
        for (int i = 0; i < n; ++i) {
            tab[4 * i] = -1;
            tab[4 * i + 1] = tab[4 * i + 2] = tab[4 * i + 3] = p0 + i;
            tab2[4 * i] = -1, tab2[4 * i + 1] = 100, tab2[4 * i + 2] = 100 + i, tab2[4 * i + 3] = 107 + 2 * i;
        }
        auto *a = dev(x), *b = dev(x), *c = dev(x);
        auto *dp = dev(pos), *dt = dev(tab), *dt2 = dev(tab2);
        tqllm_cuda::rope_partial_multi(a, ts, n, heads, dim, rot, dp, 1e7f, nullptr);
        tqllm_cuda::rope_partial_multi(b, ts, n, heads, dim, rot, dp, 1e7f, nullptr, nullptr, dt, sec);
        tqllm_cuda::rope_partial_multi(c, ts, n, heads, dim, rot, dp, 1e7f, nullptr, nullptr, dt2, sec);
        const auto ha = host(a, x.size()), hb = host(b, x.size()), hc = host(c, x.size());
        int bad = std::memcmp(ha.data(), hb.data(), x.size() * 2) != 0;
        double worst = 0;
        for (int i = 0; i < n; ++i)
            for (int h = 0; h < heads; ++h)
                for (int j = 0; j < rot / 2; ++j) {
                    const int comp = (j % 3 == 1 && j < 33) ? 2 : (j % 3 == 2 && j < 30) ? 3 : 1;
                    const double ang = double(tab2[4 * i + comp]) / std::pow(1e7, 2.0 * j / rot);
                    const size_t o = size_t(i) * ts + size_t(h) * dim;
                    const double x0 = __bfloat162float(x[o + j]), x1 = __bfloat162float(x[o + j + rot / 2]);
                    worst = std::max(worst, std::fabs(__bfloat162float(hc[o + j]) - (x0 * std::cos(ang) - x1 * std::sin(ang))));
                    worst = std::max(worst, std::fabs(__bfloat162float(hc[o + j + rot / 2]) - (x0 * std::sin(ang) + x1 * std::cos(ang))));
                }
        if (worst > 0.05) ++bad;
        std::printf("%s mrope (text == 1-D bitwise, image worst %.3g)\n", bad ? "FAIL" : "ok  ", worst);
        failures += bad;
        for (void * p : {(void *) a, (void *) b, (void *) c, (void *) dp, (void *) dt, (void *) dt2}) cudaFree(p);
    }
    if (tqllm::has_mma_m16n8()) {  // fp_matvec_bf16: m16n8k16 BF16 tensor-core matvec + column invariance
        int bad = 0;
        double worst = 0;
        for (auto [qr, qc] : {std::pair{1280, 5120}, std::pair{37, 96}}) {
            std::vector<bf16> w(size_t(qr) * qc), x(16 * size_t(qc));
            for (auto & v : w) v = __float2bfloat16(nd(g) * 0.25f);
            for (auto & v : x) v = __float2bfloat16(nd(g) * 0.25f);
            auto * dw = dev(w), * dx = dev(x);
            float * dyf = nullptr, * dy1 = nullptr;
            bf16 * dyb = nullptr, * dyb1 = nullptr;
            cudaMalloc(&dyf, 16 * size_t(qr) * sizeof(float));
            cudaMalloc(&dy1, size_t(qr) * sizeof(float));
            cudaMalloc(&dyb, 16 * size_t(qr) * sizeof(bf16));
            cudaMalloc(&dyb1, size_t(qr) * sizeof(bf16));
            tqllm_cuda::fp_matvec_bf16(dw, dx, dyf, true, qr, qc, 16, nullptr);
            tqllm_cuda::fp_matvec_bf16(dw, dx, dyb, false, qr, qc, 16, nullptr);
            const auto hf = host(dyf, 16 * size_t(qr));
            const auto hb = host(dyb, 16 * size_t(qr));
            for (int c = 0; c < 16; ++c) {
                tqllm_cuda::fp_matvec_bf16(dw, dx + size_t(c) * qc, dy1, true, qr, qc, 1, nullptr);
                tqllm_cuda::fp_matvec_bf16(dw, dx + size_t(c) * qc, dyb1, false, qr, qc, 1, nullptr);
                const auto s1 = host(dy1, qr);
                const auto sb1 = host(dyb1, qr);
                if (std::memcmp(s1.data(), hf.data() + size_t(c) * qr, size_t(qr) * sizeof(float)) != 0 ||
                    std::memcmp(sb1.data(), hb.data() + size_t(c) * qr, size_t(qr) * sizeof(bf16)) != 0) ++bad;
                for (int r = 0; r < qr; ++r) {
                    double acc = 0;
                    for (int i = 0; i < qc; ++i)
                        acc += double(__bfloat162float(w[size_t(r) * qc + i])) * double(__bfloat162float(x[size_t(c) * qc + i]));
                    worst = std::max(worst, std::fabs(double(hf[size_t(c) * qr + r]) - acc));
                }
            }
            for (void * p : {(void *) dw, (void *) dx, (void *) dyf, (void *) dy1, (void *) dyb, (void *) dyb1}) cudaFree(p);
        }
        if (worst > 2e-3) ++bad;
        std::printf("%s fp_matvec_bf16 (col-invariant, worst %.3g)\n", bad ? "FAIL" : "ok  ", worst);
        failures += bad;
    }
    if (tqllm::has_mma_m16n8()) {  // fq4_gemm_h (GGML_FQ4 325): native group-256 prefill GEMM vs matvec + column invariance
        int bad = 0;
        double worst = 0;
        const int qr = 144, qc = 768;
        std::vector<char> raw(size_t(qr) * (qc / 256) * 132);
        for (size_t b = 0; b < raw.size() / 132; ++b) {
            char * blk = raw.data() + b * 132;
            const __half sc = __float2half(0.01f * float(1 + (byte(g) % 20)));
            const __half zo = __float2half(-7.0f + 0.25f * float(byte(g) % 8));
            std::memcpy(blk, &sc, 2);
            std::memcpy(blk + 2, &zo, 2);
            for (int i = 4; i < 132; ++i) blk[i] = char(byte(g));
        }
        std::vector<void *> keep;
        const tqllm::Upload up = [&](const void * h, size_t n) {
            void * p = nullptr;
            cudaMalloc(&p, n);
            cudaMemcpy(p, h, n, cudaMemcpyHostToDevice);
            keep.push_back(p);
            return static_cast<const void *>(p);
        };
        const auto m = tqllm::weight_format(325)->load(raw, qr, qc, up, nullptr);
        std::vector<__half> x(182 * size_t(qc));
        for (auto & v : x) v = __float2half(nd(g) * 0.5f);
        auto * dx = dev(x);
        bf16 * dy182 = nullptr, * dy25 = nullptr, * dymv = nullptr;
        cudaMalloc(&dy182, 182 * size_t(qr) * sizeof(bf16));
        cudaMalloc(&dy25, 25 * size_t(qr) * sizeof(bf16));
        cudaMalloc(&dymv, size_t(qr) * sizeof(bf16));
        m.fmt->gemm(m, dx, dy182, 182, nullptr);
        m.fmt->gemm(m, dx, dy25, 25, nullptr);
        const auto h182 = host(dy182, 182 * size_t(qr));
        const auto h25 = host(dy25, 25 * size_t(qr));
        if (std::memcmp(h25.data(), h182.data(), 25 * size_t(qr) * sizeof(bf16)) != 0) ++bad;
        for (int c : {0, 7, 16, 24, 63, 129, 181}) {
            m.fmt->matvec(m, dx + size_t(c) * qc, dymv, 1, nullptr);
            const auto hmv = host(dymv, qr);
            for (int r = 0; r < qr; ++r)
                worst = std::max(worst, std::fabs(double(__bfloat162float(h182[size_t(c) * qr + r])) -
                                                  double(__bfloat162float(hmv[r]))));
        }
        if (worst > 2e-2) ++bad;
        std::printf("%s fq4_gemm_h (col-invariant NG4==NG8, vs matvec worst %.3g)\n", bad ? "FAIL" : "ok  ", worst);
        failures += bad;
        for (void * p : {(void *) dx, (void *) dy182, (void *) dy25, (void *) dymv}) cudaFree(p);
        for (void * p : keep) cudaFree(p);
    }
    if (std::getenv("TQ_BENCH")) {  // micro-benchmark: n = 8 matvec, K4 vs IQ4 vs K3 (random blocks), two FFN shapes
        for (auto [rows, cols] : {std::pair{17408, 5120}, std::pair{5120, 17408}}) {
            for (auto [ty, bb] : {std::pair{46u, 128}, std::pair{300u, 132}, std::pair{12u, 144}, std::pair{23u, 136}, std::pair{11u, 110}, std::pair{21u, 110}, std::pair{18u, 98}}) {
                std::vector<char> raw(size_t(rows) * cols / 256 * bb);
                for (auto & c : raw) c = char(byte(g));
                for (size_t b = 0; b < raw.size() / bb; ++b) {
                    const __half d = __float2half(0.001f);
                    std::memcpy(raw.data() + b * bb + (ty == 11 ? 108 : 0), &d, 2);
                }
                const tqllm::Upload up = [](const void * h, size_t n) { void * p = nullptr; cudaMalloc(&p, n); cudaMemcpy(p, h, n, cudaMemcpyHostToDevice); return static_cast<const void *>(p); };
                const auto m = tqllm::weight_format(ty)->load(raw, rows, cols, up, nullptr);
                std::vector<__half> x(size_t(8) * cols, __float2half(0.01f));
                auto * dx = dev(x);
                bf16 * dy = nullptr;
                cudaMalloc(&dy, size_t(8) * rows * 2);
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0); cudaEventCreate(&e1);
                for (int i = 0; i < 20; ++i) m.fmt->matvec(m, dx, dy, 8, nullptr);
                cudaEventRecord(e0);
                for (int i = 0; i < 200; ++i) m.fmt->matvec(m, dx, dy, 8, nullptr);
                cudaEventRecord(e1); cudaEventSynchronize(e1);
                float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
                std::printf("bench %-4s %5d x %5d n=8: %7.1f us\n", m.fmt->name(), rows, cols, ms * 1000.f / 200.f);
            }
        }
    }
    {  // IQ4N: IQ4_XS on the 16-row split-K kernel vs the CPU IQ4_XS dequant; every width and prefetch mode bit-identical
        const int ir = 300, ik = 4096;
        const int64_t nsb = int64_t(ir) * ik / 256;
        std::uniform_int_distribution<int> u8(0, 255);
        std::vector<char> raw(size_t(nsb) * 136);
        for (int64_t b = 0; b < nsb; ++b) {
            auto * blk = reinterpret_cast<uint8_t *>(raw.data()) + b * 136;
            for (int i = 2; i < 136; ++i) blk[i] = uint8_t(u8(g));
            const __half d = __float2half(0.0005f + 0.0001f * float(b % 7));
            std::memcpy(blk, &d, 2);
        }
        std::vector<float> wd(size_t(ir) * ik);
        tqllm::dequantize_host(23, raw.data(), wd.data(), int64_t(wd.size()));
        const tqllm::Upload up = [](const void * h, size_t n) { void * p = nullptr; cudaMalloc(&p, n); cudaMemcpy(p, h, n, cudaMemcpyHostToDevice); return static_cast<const void *>(p); };
        const auto m = tqllm::weight_format(23)->load(raw, ir, ik, up, nullptr);
        const bool is_new = std::string(m.fmt->name()) == "IQ4N";
        std::vector<__half> x(size_t(16) * ik);
        for (auto & v : x) v = __float2half(0.5f * nd(g));
        std::vector<double> ref(size_t(16) * ir);
        for (int n = 0; n < 16; ++n)
            for (int r = 0; r < ir; ++r) {
                double acc = 0;
                for (int i = 0; i < ik; ++i) acc += double(wd[size_t(r) * ik + i]) * __half2float(x[size_t(n) * ik + i]);
                ref[size_t(n) * ir + r] = acc;
            }
        auto * dx = dev(x);
        bf16 * dy = nullptr;
        cudaMalloc(&dy, size_t(16) * ir * 2);
        m.fmt->matvec(m, dx, dy, 16, nullptr);
        const auto full = host(dy, size_t(16) * ir);
        std::vector<float> y(full.size());
        for (size_t i = 0; i < y.size(); ++i) y[i] = __bfloat162float(full[i]);
        check("iq4n_matvec_vs_cpu", y, ref, 5e-3);
        bool same = true;
        for (int nc = 1; nc <= 16; ++nc) {  // a column's result must not depend on the batch width
            m.fmt->matvec(m, dx, dy, nc, nullptr);
            const auto part = host(dy, size_t(nc) * ir);
            same &= std::memcmp(part.data(), full.data(), part.size() * sizeof(bf16)) == 0;
        }
        if (is_new)
            for (int pf : {0, 1, 2}) {
                tqllm_cuda::iq4n_matvec_bf16(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), dx, dy, ir,
                                             ik, 16, pf, nullptr);
                const auto o = host(dy, size_t(16) * ir);
                same &= std::memcmp(o.data(), full.data(), o.size() * sizeof(bf16)) == 0;
            }
        __half * dh = nullptr;
        cudaMalloc(&dh, size_t(ir) * ik * 2);
        m.fmt->dequant_h(m, dh, nullptr);
        const auto hd = host(dh, size_t(ir) * ik);
        double worst = 0;
        for (size_t i = 0; i < hd.size(); ++i)
            worst = std::max(worst, std::fabs(double(__half2float(hd[i])) - wd[i]) / (std::fabs(wd[i]) + 1e-3));
        const bool deq_ok = worst < 2e-3;
        if (!same || !deq_ok) ++failures;
        std::printf("%-24s %s (format %s, widths / prefetch bit-identical %s, dequant worst rel %.2e)\n", "iq4n_kernel",
                    same && deq_ok ? "PASS" : "FAIL", m.fmt->name(), same ? "yes" : "NO", worst);
        cudaFree(dx), cudaFree(dy), cudaFree(dh);
    }
    {  // IQ3 (IQ3_S) on the 16-row split-K kernel vs the CPU IQ3_S dequant; widths, prefetch modes and the old kernel
        const int ir = 300, ik = 4096;
        const int64_t nsb = int64_t(ir) * ik / 256;
        std::uniform_int_distribution<int> u8(0, 255);
        std::vector<char> raw(size_t(nsb) * 110);
        for (int64_t b = 0; b < nsb; ++b) {
            auto * blk = reinterpret_cast<uint8_t *>(raw.data()) + b * 110;
            for (int i = 2; i < 110; ++i) blk[i] = uint8_t(u8(g));
            const __half d = __float2half(0.0005f + 0.0001f * float(b % 7));
            std::memcpy(blk, &d, 2);
        }
        std::vector<float> wd(size_t(ir) * ik);
        tqllm::dequantize_host(21, raw.data(), wd.data(), int64_t(wd.size()));
        const tqllm::Upload up = [](const void * h, size_t n) { void * p = nullptr; cudaMalloc(&p, n); cudaMemcpy(p, h, n, cudaMemcpyHostToDevice); return static_cast<const void *>(p); };
        const auto m = tqllm::weight_format(21)->load(raw, ir, ik, up, nullptr);
        const bool is_new = true;
        std::vector<__half> x(size_t(16) * ik);
        for (auto & v : x) v = __float2half(0.5f * nd(g));
        std::vector<double> ref(size_t(16) * ir);
        for (int n = 0; n < 16; ++n)
            for (int r = 0; r < ir; ++r) {
                double acc = 0;
                for (int i = 0; i < ik; ++i) acc += double(wd[size_t(r) * ik + i]) * __half2float(x[size_t(n) * ik + i]);
                ref[size_t(n) * ir + r] = acc;
            }
        auto * dx = dev(x);
        bf16 * dy = nullptr;
        cudaMalloc(&dy, size_t(16) * ir * 2);
        m.fmt->matvec(m, dx, dy, 16, nullptr);
        const auto full = host(dy, size_t(16) * ir);
        std::vector<float> y(full.size());
        for (size_t i = 0; i < y.size(); ++i) y[i] = __bfloat162float(full[i]);
        check("iq3_split_vs_cpu", y, ref, 5e-3);
        bool same = true;
        for (int nc = 1; nc <= 16; ++nc) {  // a column's result must not depend on the batch width
            m.fmt->matvec(m, dx, dy, nc, nullptr);
            const auto part = host(dy, size_t(nc) * ir);
            same &= std::memcmp(part.data(), full.data(), part.size() * sizeof(bf16)) == 0;
        }
        if (is_new)
            for (int pf : {0, 1, 2}) {
                tqllm_cuda::iq3_matvec_split_bf16(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), dx, dy, ir,
                                             ik, 16, pf, nullptr);
                const auto o = host(dy, size_t(16) * ir);
                same &= std::memcmp(o.data(), full.data(), o.size() * sizeof(bf16)) == 0;
            }
        {  // the previous (u4h) kernel computes the same products in a different order: close, not identical
            tqllm_cuda::iq3_matvec_bf16(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), dx, dy, ir, ik, 16,
                                        nullptr);
            const auto o = host(dy, size_t(16) * ir);
            std::vector<float> yo(o.size());
            for (size_t i = 0; i < yo.size(); ++i) yo[i] = __bfloat162float(o[i]);
            check("iq3_old_vs_cpu", yo, ref, 5e-3);
        }
        __half * dh = nullptr;
        cudaMalloc(&dh, size_t(ir) * ik * 2);
        m.fmt->dequant_h(m, dh, nullptr);
        const auto hd = host(dh, size_t(ir) * ik);
        double worst = 0;
        for (size_t i = 0; i < hd.size(); ++i)
            worst = std::max(worst, std::fabs(double(__half2float(hd[i])) - wd[i]) / (std::fabs(wd[i]) + 1e-3));
        const bool deq_ok = worst < 2e-3;
        if (!same || !deq_ok) ++failures;
        std::printf("%-24s %s (format %s, widths / prefetch bit-identical %s, dequant worst rel %.2e)\n", "iq3_split_kernel",
                    same && deq_ok ? "PASS" : "FAIL", m.fmt->name(), same ? "yes" : "NO", worst);
        cudaFree(dx), cudaFree(dy), cudaFree(dh);
    }
    {
        const int rows = 128, cols = 256, nmax = 32;
        std::vector<__half> hw(size_t(rows) * cols), hx(size_t(nmax) * cols);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c)
                hw[size_t(r) * cols + c] = __float2half(0.35f * std::sin(0.017f * float(r * cols + c)) +
                                                        0.15f * std::cos(0.053f * float(c)));
        for (int n = 0; n < nmax; ++n)
            for (int c = 0; c < cols; ++c)
                hx[size_t(n) * cols + c] = __float2half(0.25f * std::cos(0.023f * float(n * cols + c)));
        __half * dw, * dq_untiled, * dq_tiled, * dx;
        uint8_t * d_codes, * d_aux;
        float * dy, * dy2;
        cudaMalloc(&dw, hw.size() * sizeof(__half));
        cudaMalloc(&dq_untiled, hw.size() * sizeof(__half));
        cudaMalloc(&dq_tiled, hw.size() * sizeof(__half));
        cudaMalloc(&dx, hx.size() * sizeof(__half));
        cudaMalloc(&d_codes, size_t(rows) * (cols / 2));
        cudaMalloc(&d_aux, size_t(rows) * (cols / 16 + 4));
        cudaMalloc(&dy, size_t(nmax) * rows * sizeof(float));
        cudaMalloc(&dy2, size_t(nmax) * rows * sizeof(float));
        cudaMemcpy(dw, hw.data(), hw.size() * sizeof(__half), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, hx.data(), hx.size() * sizeof(__half), cudaMemcpyHostToDevice);
        tqllm_cuda::nvf4_quantize_h(dw, rows, cols, d_codes, d_aux, nullptr);
        tqllm_cuda::nvf4_dequant_h(d_codes, d_aux, dq_untiled, 0, rows, cols, nullptr, false);
        tqllm::Mat m{d_codes, 1018, rows, cols, d_aux, tqllm::weight_format(1018)};
        const bool tiled_ok = tqllm::tile_dense(m, nullptr);
        m.fmt->dequant_h(m, dq_tiled, nullptr);
        cudaDeviceSynchronize();
        std::vector<__half> hu(hw.size()), ht(hw.size());
        cudaMemcpy(hu.data(), dq_untiled, hu.size() * sizeof(__half), cudaMemcpyDeviceToHost);
        cudaMemcpy(ht.data(), dq_tiled, ht.size() * sizeof(__half), cudaMemcpyDeviceToHost);
        double sq_w = 0.0, sq_e = 0.0;
        float worst_tile_deq = 0.0f;
        for (size_t i = 0; i < hw.size(); ++i) {
            const float fw = __half2float(hw[i]), fu = __half2float(hu[i]), ft = __half2float(ht[i]);
            sq_w += fw * fw;
            sq_e += (fw - fu) * (fw - fu);
            worst_tile_deq = std::max(worst_tile_deq, std::fabs(fu - ft));
        }
        const double deq_rel = std::sqrt(sq_e / std::max(1e-12, sq_w));
        double worst_mv = 0.0, worst_gemm = 0.0, worst_pair = 0.0;
        auto check_cols = [&](int nc, double & worst_out, bool use_gemm) {
            if (use_gemm) m.fmt->gemm_f32(m, dx, dy, nc, nullptr);
            else m.fmt->matvec_f32(m, dx, dy, nc, nullptr);
            cudaDeviceSynchronize();
            std::vector<float> got(size_t(nc) * rows);
            cudaMemcpy(got.data(), dy, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
            for (int c = 0; c < nc; ++c) {
                for (int r = 0; r < rows; ++r) {
                    double ref = 0.0;
                    for (int k = 0; k < cols; ++k) ref += double(__half2float(ht[size_t(r) * cols + k])) * double(__half2float(hx[size_t(c) * cols + k]));
                    worst_out = std::max(worst_out, std::fabs(ref - double(got[size_t(c) * rows + r])));
                }
            }
        };
        check_cols(1, worst_mv, false);
        check_cols(4, worst_mv, false);
        check_cols(8, worst_mv, false);
        check_cols(16, worst_gemm, true);
        check_cols(32, worst_gemm, true);
        bool dt_pair = false;
        const int pid = m.fmt->pair_matvec_id(dt_pair);
        const bool pair_ok = tqllm_cuda::u4h_pair_matvec_f32(pid, dt_pair, static_cast<const uint8_t *>(m.p), m.aux, rows, dy,
                                                             static_cast<const uint8_t *>(m.p), m.aux, rows, dy2, dx, cols, 4, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> gp1(size_t(4) * rows), gp2(size_t(4) * rows);
        cudaMemcpy(gp1.data(), dy, gp1.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(gp2.data(), dy2, gp2.size() * sizeof(float), cudaMemcpyDeviceToHost);
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < rows; ++r) {
                double ref = 0.0;
                for (int k = 0; k < cols; ++k) ref += double(__half2float(ht[size_t(r) * cols + k])) * double(__half2float(hx[size_t(c) * cols + k]));
                worst_pair = std::max(worst_pair, std::fabs(ref - double(gp1[size_t(c) * rows + r])));
                worst_pair = std::max(worst_pair, std::fabs(ref - double(gp2[size_t(c) * rows + r])));
            }
        const bool ok_nvf4 = tiled_ok && pair_ok && deq_rel < 0.10 && worst_tile_deq == 0.0f &&
                             worst_mv < 0.05 && worst_gemm < 0.05 && worst_pair < 0.05;
        if (!ok_nvf4) ++failures;
        std::printf("%-24s %s (tiled=%d pair=%d rel_rms=%.4f tile_deq=%.1e mv=%.4f gemm=%.4f pair=%.4f)\n",
                    "nvf4t_repack", ok_nvf4 ? "PASS" : "FAIL", int(tiled_ok), int(pair_ok),
                    deq_rel, worst_tile_deq, worst_mv, worst_gemm, worst_pair);
        cudaFree(dw); cudaFree(dq_untiled); cudaFree(dq_tiled); cudaFree(dx);
        cudaFree(d_codes); cudaFree(d_aux); cudaFree(dy); cudaFree(dy2);
    }
    {   // load_dense_requant (Q8E / MXFP8 / NVF4) + unified MXFP8 SPLIT_K/unaligned + Blackwell FP8/NVFP4 prefill
        auto dev_alloc_fn = [](size_t b) -> void * { void * p = nullptr; cudaMalloc(&p, b); return p; };
        auto rel_err = [](const std::vector<float> & got, const std::vector<float> & ref) {
            double e2 = 0.0, r2 = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                const double d = double(got[i]) - double(ref[i]);
                e2 += d * d; r2 += double(ref[i]) * double(ref[i]);
            }
            return std::sqrt(e2 / std::max(r2, 1e-12));
        };
        std::mt19937 rng(777);
        for (int fmt : {0, 1, 2}) {
            const int rows = (fmt == 2) ? 80 : 64, cols = (fmt == 1) ? 96 : 256, nc = 32;
            const bool bf16 = (fmt != 1);
            std::vector<uint16_t> hw(size_t(rows) * cols);
            std::vector<float> hwf(size_t(rows) * cols), hxf(size_t(nc) * cols);
            std::vector<__half> hx(size_t(nc) * cols);
            for (size_t i = 0; i < hwf.size(); ++i) {
                const float v = 0.01f * float(int(rng() % 201) - 100);
                if (bf16) { __nv_bfloat16 b = __float2bfloat16(v); std::memcpy(&hw[i], &b, 2); hwf[i] = __bfloat162float(b); }
                else { __half h = __float2half(v); std::memcpy(&hw[i], &h, 2); hwf[i] = __half2float(h); }
            }
            for (size_t i = 0; i < hxf.size(); ++i) { hx[i] = __float2half(0.05f * float(int(rng() % 41) - 20)); hxf[i] = __half2float(hx[i]); }
            std::vector<float> ref(size_t(nc) * rows, 0.f);
            for (int c = 0; c < nc; ++c)
                for (int r = 0; r < rows; ++r) {
                    double s = 0.0;
                    for (int k = 0; k < cols; ++k) s += double(hwf[size_t(r) * cols + k]) * double(hxf[size_t(c) * cols + k]);
                    ref[size_t(c) * rows + r] = float(s);
                }
            tqllm::Mat m = tqllm::load_dense_requant(hw.data(), bf16 ? tqllm::GGML_BF16 : tqllm::GGML_F16, rows, cols, fmt, dev_alloc_fn, nullptr);
            __half * dx = nullptr; float * dy = nullptr;
            cudaMalloc(&dx, hx.size() * 2); cudaMalloc(&dy, ref.size() * 4);
            cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
            const int mv_c = std::min(nc, 4);
            m.fmt->matvec_f32(m, dx, dy, mv_c, nullptr);
            cudaDeviceSynchronize();
            std::vector<float> got(size_t(mv_c) * rows);
            cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost);
            const double re = rel_err(got, std::vector<float>(ref.begin(), ref.begin() + ptrdiff_t(got.size())));
            const double tol = fmt == 0 ? 0.02 : (fmt == 1 ? 0.04 : 0.16);
            bool ok = re < tol;
            if (fmt == 1 && tqllm_cuda::Fp8Gemm::mxfp8_supported()) {
                tqllm_cuda::Fp8Gemm fg; fg.init(size_t(rows) * cols, size_t(nc) * cols, rows, nc, 0);
                fg.quant_x(dx, cols, nc, cols, nullptr);
                fg.gemm_mxfp8_packed_f32(static_cast<const uint8_t *>(m.p), rows, cols, nc, dy, rows, nullptr);
                cudaDeviceSynchronize();
                std::vector<float> gp(ref.size()); cudaMemcpy(gp.data(), dy, gp.size() * 4, cudaMemcpyDeviceToHost);
                ok = ok && rel_err(gp, ref) < 0.05;
            }
            if (fmt == 2 && tqllm_cuda::nvfp4_mma_available()) {
                uint8_t * xc = nullptr, * xs = nullptr; float * xr = nullptr;
                cudaMalloc(&xc, size_t(nc) * (cols / 2)); cudaMalloc(&xs, size_t(nc) * (cols / 16)); cudaMalloc(&xr, size_t(nc) * 4);
                tqllm_cuda::nvfp4_quantize_act_h(dx, nc, cols, xc, xs, xr, nullptr);
                tqllm_cuda::nvfp4_dense_mma_f32(static_cast<const uint8_t *>(m.p), m.aux, rows, cols, false, xc, xs, xr, nc, dy, nullptr);
                cudaDeviceSynchronize();
                std::vector<float> gp(ref.size()); cudaMemcpy(gp.data(), dy, gp.size() * 4, cudaMemcpyDeviceToHost);
                ok = ok && rel_err(gp, ref) < 0.25;
                if (tqllm::tile_dense(m, nullptr)) {
                    tqllm_cuda::nvfp4_dense_mma_f32(static_cast<const uint8_t *>(m.p), m.aux, rows, cols, true, xc, xs, xr, nc, dy, nullptr);
                    cudaDeviceSynchronize();
                    std::vector<float> gt(ref.size()); cudaMemcpy(gt.data(), dy, gt.size() * 4, cudaMemcpyDeviceToHost);
                    for (size_t i = 0; i < gt.size(); ++i) if (std::fabs(gt[i] - gp[i]) > 1e-4f) ok = false;
                }
                cudaFree(xc); cudaFree(xs); cudaFree(xr);
            }
            if (!ok) ++failures;
            std::printf("dense_requant_fmt%d      %s (rel_rms=%.4f)\n", fmt, ok ? "PASS" : "FAIL", re);
            cudaFree(dx); cudaFree(dy); cudaFree(const_cast<void *>(m.p)); cudaFree(const_cast<void *>(m.aux));
        }
    }
    const auto err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::printf("CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    std::printf("%s\n", failures ? "QUANT TESTS FAILED" : "all quant tests passed");
    if (!failures) {
        {   // Check i8h_mma_split_k4 and i8h_mma_swiglu against non-MMA references
            const int lr = 256, st = 4, rows = lr + st, cols = 8192, nc = 8;
            std::vector<int8_t> hw(size_t(rows) * cols); std::vector<__half> hsc(size_t(rows) * (cols / 16)), hx(size_t(nc) * cols);
            std::mt19937 g(99);
            for (size_t i = 0; i < hw.size(); ++i) hw[i] = int8_t((g() % 11) - 5);
            for (size_t i = 0; i < hsc.size(); ++i) hsc[i] = __float2half(0.01f * float((g() % 7) + 1));
            for (size_t i = 0; i < hx.size(); ++i) hx[i] = __float2half(0.05f * float(int(g() % 9) - 4));
            int8_t * dw; __half * dsc, * dx, * dl0, * dl1; float * di0, * di1;
            cudaMalloc(&dw, hw.size()); cudaMalloc(&dsc, hsc.size() * 2); cudaMalloc(&dx, hx.size() * 2);
            cudaMalloc(&dl0, size_t(nc) * lr * 2); cudaMalloc(&dl1, size_t(nc) * lr * 2);
            cudaMalloc(&di0, size_t(nc) * st * 4); cudaMalloc(&di1, size_t(nc) * st * 4);
            cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(dsc, hsc.data(), hsc.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
            tqllm_cuda::i8h_matvec_fast_split(dw, dsc, dx, dl0, di0, lr, st, cols, nc, nullptr);
            tqllm_cuda::i8h_mma_split_k4(dw, dsc, dx, dl1, di1, lr, st, cols, nc, nullptr);
            auto a0 = host(dl0, size_t(nc) * lr), a1 = host(dl1, size_t(nc) * lr);
            auto b0 = host(di0, size_t(nc) * st), b1 = host(di1, size_t(nc) * st);
            float max_l = 0.f, max_i = 0.f;
            for (size_t i = 0; i < a0.size(); ++i) max_l = std::max(max_l, std::fabs(__half2float(a0[i]) - __half2float(a1[i])));
            for (size_t i = 0; i < b0.size(); ++i) max_i = std::max(max_i, std::fabs(b0[i] - b1[i]));
            for (int c = 0; c < nc; ++c) {
                tqllm_cuda::i8h_matvec_fast_split(dw, dsc, dx + size_t(c) * cols, dl0, di0, lr, st, cols, 1, nullptr);
                auto l1 = host(dl0, lr); auto i1 = host(di0, st);
                if (std::memcmp(l1.data(), a0.data() + size_t(c) * lr, size_t(lr) * sizeof(__half)) != 0 ||
                    std::memcmp(i1.data(), b0.data() + size_t(c) * st, size_t(st) * sizeof(float)) != 0) ++failures;
                tqllm_cuda::i8h_mma_split_k4(dw, dsc, dx + size_t(c) * cols, dl1, di1, lr, st, cols, 1, nullptr);
                auto m1 = host(dl1, lr); auto mi1 = host(di1, st);
                if (std::memcmp(m1.data(), a1.data() + size_t(c) * lr, size_t(lr) * sizeof(__half)) != 0 ||
                    std::memcmp(mi1.data(), b1.data() + size_t(c) * st, size_t(st) * sizeof(float)) != 0) ++failures;
            }
            if (max_l > 5e-3f || max_i > 5e-3f) ++failures;
            std::printf("i8h_mma_split_k4 check: max_l=%.2e max_i=%.2e %s\n", max_l, max_i, (max_l <= 5e-3f && max_i <= 5e-3f) ? "OK" : "FAIL");
            cudaFree(dw); cudaFree(dsc); cudaFree(dx); cudaFree(dl0); cudaFree(dl1); cudaFree(di0); cudaFree(di1);
        }
        {
            const int rows = 512, cols = 2048, nc = 8;
            std::vector<int8_t> hwg(size_t(rows) * cols), hwu(size_t(rows) * cols);
            std::vector<__half> hsg(size_t(rows) * (cols / 16)), hsu(size_t(rows) * (cols / 16)), hx(size_t(nc) * cols);
            std::mt19937 g(101);
            for (size_t i = 0; i < hwg.size(); ++i) { hwg[i] = int8_t((g() % 9) - 4); hwu[i] = int8_t((g() % 9) - 4); }
            for (size_t i = 0; i < hsg.size(); ++i) { hsg[i] = __float2half(0.01f * float((g() % 7) + 1)); hsu[i] = __float2half(0.01f * float((g() % 7) + 1)); }
            for (size_t i = 0; i < hx.size(); ++i) hx[i] = __float2half(0.05f * float(int(g() % 9) - 4));
            int8_t * dwg, * dwu; __half * dsg, * dsu, * dx, * dh0, * dh1; float * dy0, * dy1;
            cudaMalloc(&dwg, hwg.size()); cudaMalloc(&dwu, hwu.size());
            cudaMalloc(&dsg, hsg.size() * 2); cudaMalloc(&dsu, hsu.size() * 2); cudaMalloc(&dx, hx.size() * 2);
            cudaMalloc(&dy0, size_t(nc) * rows * 4); cudaMalloc(&dy1, size_t(nc) * rows * 4);
            cudaMalloc(&dh0, size_t(nc) * rows * 2); cudaMalloc(&dh1, size_t(nc) * rows * 2);
            cudaMemcpy(dwg, hwg.data(), hwg.size(), cudaMemcpyHostToDevice); cudaMemcpy(dwu, hwu.data(), hwu.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(dsg, hsg.data(), hsg.size() * 2, cudaMemcpyHostToDevice); cudaMemcpy(dsu, hsu.data(), hsu.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
            tqllm_cuda::i8h_gate_up_swiglu(dwg, dsg, dwu, dsu, dx, dy0, dh0, rows, cols, nc, nullptr);
            tqllm_cuda::i8h_mma_swiglu(dwg, dsg, dwu, dsu, dx, dy1, dh1, rows, cols, nc, nullptr);
            auto y0 = host(dy0, size_t(nc) * rows), y1 = host(dy1, size_t(nc) * rows);
            auto h0 = host(dh0, size_t(nc) * rows), h1 = host(dh1, size_t(nc) * rows);
            float max_y = 0.f;
            for (size_t i = 0; i < y0.size(); ++i) max_y = std::max(max_y, std::fabs(y0[i] - y1[i]));
            for (int c = 0; c < nc; ++c) {
                tqllm_cuda::i8h_gate_up_swiglu(dwg, dsg, dwu, dsu, dx + size_t(c) * cols, dy0, dh0, rows, cols, 1, nullptr);
                auto s0 = host(dy0, rows); auto sh0 = host(dh0, rows);
                if (std::memcmp(s0.data(), y0.data() + size_t(c) * rows, size_t(rows) * sizeof(float)) != 0 ||
                    std::memcmp(sh0.data(), h0.data() + size_t(c) * rows, size_t(rows) * sizeof(__half)) != 0) ++failures;
                tqllm_cuda::i8h_mma_swiglu(dwg, dsg, dwu, dsu, dx + size_t(c) * cols, dy1, dh1, rows, cols, 1, nullptr);
                auto s1 = host(dy1, rows); auto sh1 = host(dh1, rows);
                if (std::memcmp(s1.data(), y1.data() + size_t(c) * rows, size_t(rows) * sizeof(float)) != 0 ||
                    std::memcmp(sh1.data(), h1.data() + size_t(c) * rows, size_t(rows) * sizeof(__half)) != 0) ++failures;
            }
            if (max_y > 5e-3f) ++failures;
            std::printf("i8h_mma_swiglu check: max_y=%.2e %s\n", max_y, max_y <= 5e-3f ? "OK" : "FAIL");
            cudaFree(dwg); cudaFree(dwu); cudaFree(dsg); cudaFree(dsu); cudaFree(dx); cudaFree(dy0); cudaFree(dy1); cudaFree(dh0); cudaFree(dh1);
        }
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        auto bench = [&](const char * name, int iters, auto fn) {
            for (int i = 0; i < 10; ++i) fn(i);
            cudaEventRecord(a);
            for (int i = 0; i < iters; ++i) fn(i);
            cudaEventRecord(b); cudaEventSynchronize(b);
            float ms = 0; cudaEventElapsedTime(&ms, a, b);
            std::printf("BENCH %-24s %.2f us\n", name, 1e3 * ms / iters);
        };
        {
            const int lr = 256, st = 4, rows = lr + st, cols = 8192, nc = 8, copies = 40;
            int8_t * dw; __half * dsc, * dx, * dlow; float * dinj;
            cudaMalloc(&dw, size_t(copies) * rows * cols); cudaMalloc(&dsc, size_t(copies) * rows * (cols / 16) * 2);
            cudaMalloc(&dx, size_t(nc) * cols * 2); cudaMalloc(&dlow, size_t(nc) * lr * 2); cudaMalloc(&dinj, size_t(nc) * st * 4);
            cudaMemset(dw, 1, size_t(copies) * rows * cols); cudaMemset(dsc, 1, size_t(copies) * rows * (cols / 16) * 2);
            cudaMemset(dx, 0, size_t(nc) * cols * 2);
            bench("i8h_mma_split_k4", 400, [&](int i) {
                const int c = i % copies;
                tqllm_cuda::i8h_mma_split_k4(dw + size_t(c) * rows * cols, dsc + size_t(c) * rows * (cols / 16), dx, dlow, dinj, lr, st, cols, nc, nullptr);
            });
            bench("i8h_matvec_fast_split", 400, [&](int i) {
                const int c = i % copies;
                tqllm_cuda::i8h_matvec_fast_split(dw + size_t(c) * rows * cols, dsc + size_t(c) * rows * (cols / 16), dx, dlow, dinj, lr, st, cols, nc, nullptr);
            });
            cudaFree(dw); cudaFree(dsc); cudaFree(dx); cudaFree(dlow); cudaFree(dinj);
        }
        {
            const int rows = 512, cols = 2048, nc = 8, copies = 40;
            int8_t * dwg, * dwu; __half * dsg, * dsu, * dx, * dyh; float * dy;
            cudaMalloc(&dwg, size_t(copies) * rows * cols); cudaMalloc(&dwu, size_t(copies) * rows * cols);
            cudaMalloc(&dsg, size_t(copies) * rows * (cols / 16) * 2); cudaMalloc(&dsu, size_t(copies) * rows * (cols / 16) * 2);
            cudaMalloc(&dx, size_t(nc) * cols * 2); cudaMalloc(&dy, size_t(nc) * rows * 4); cudaMalloc(&dyh, size_t(nc) * rows * 2);
            cudaMemset(dwg, 1, size_t(copies) * rows * cols); cudaMemset(dwu, 1, size_t(copies) * rows * cols);
            cudaMemset(dsg, 1, size_t(copies) * rows * (cols / 16) * 2); cudaMemset(dsu, 1, size_t(copies) * rows * (cols / 16) * 2);
            cudaMemset(dx, 0, size_t(nc) * cols * 2);
            bench("i8h_mma_swiglu", 400, [&](int i) {
                const int c = i % copies;
                tqllm_cuda::i8h_mma_swiglu(dwg + size_t(c) * rows * cols, dsg + size_t(c) * rows * (cols / 16),
                                           dwu + size_t(c) * rows * cols, dsu + size_t(c) * rows * (cols / 16), dx, dy, dyh, rows, cols, nc, nullptr);
            });
            bench("i8h_gate_up_swiglu", 400, [&](int i) {
                const int c = i % copies;
                tqllm_cuda::i8h_gate_up_swiglu(dwg + size_t(c) * rows * cols, dsg + size_t(c) * rows * (cols / 16),
                                               dwu + size_t(c) * rows * cols, dsu + size_t(c) * rows * (cols / 16), dx, dy, dyh, rows, cols, nc, nullptr);
            });
            cudaFree(dwg); cudaFree(dwu); cudaFree(dsg); cudaFree(dsu); cudaFree(dx); cudaFree(dy); cudaFree(dyh);
        }
        {
            const int V = 248320, H = 2048, nc = 8;
            uint8_t * dw4, * dw3, * dkr; __half2 * dsm; __half * dx; float * dv; uint32_t * di; void * dscr;
            cudaMalloc(&dw4, size_t(V) * (H / 2)); cudaMalloc(&dsm, size_t(V) * (H / 32) * 4);
            cudaMalloc(&dw3, size_t(V / 256) * (H / 256) * 256 * 96); cudaMalloc(&dkr, size_t(V / 256) * (H / 256) * 256 * 20);
            cudaMemset(dw4, 1, size_t(V) * (H / 2)); cudaMemset(dsm, 1, size_t(V) * (H / 32) * 4);
            cudaMemset(dw3, 1, size_t(V / 256) * (H / 256) * 256 * 96); cudaMemset(dkr, 1, size_t(V / 256) * (H / 256) * 256 * 20);
            cudaMalloc(&dx, size_t(nc) * H * 2); cudaMalloc(&dv, size_t(nc) * 16 * 4); cudaMalloc(&di, size_t(nc) * 16 * 4);
            cudaMalloc(&dscr, tqllm_cuda::u4h_topk16_scratch_bytes(nc));
            cudaMemset(dx, 0, size_t(nc) * H * 2);
            bench("u4h_topk16_tiled", 100, [&](int) { tqllm_cuda::u4h_topk16(dw4, dsm, dx, V, H, nc, dv, di, dscr, nullptr, true); });
            bench("k3_topk16_tiled", 100, [&](int) { tqllm_cuda::k3_topk16(dw3, dkr, dx, V, H, nc, dv, di, dscr, nullptr, true); });
            cudaFree(dw4); cudaFree(dsm); cudaFree(dw3); cudaFree(dkr); cudaFree(dx); cudaFree(dv); cudaFree(di); cudaFree(dscr);
        }
        cudaEventDestroy(a); cudaEventDestroy(b);
    }
    return failures ? 1 : 0;
}
