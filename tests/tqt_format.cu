// TQT weight format (src/formats/weight/tqt.cpp / tqt.cu, docs/reference/formats.md) through the WeightFormat registry:
// 1. GGUF: type 306 + tqllm.tqt.code = "tqt-c2-v1" reads as GGML_TQT; another tag is refused; 306 without the tag is
//    refused.
// 2. dequant_h == the CPU reference (dequantize_host_rows) within 1 FP16 ulp, ragged row counts included.
// 3. matvec (1..16 columns) against a double dot over the CPU reference; every kernel variant (row tiles, prefetch,
//    persistent grid) and every column count give identical bits per column; matvec_f32 == matvec (BF16-rounded);
//    matvec_ld writes the same values into a wider row layout and leaves the gap alone.
// 4. dequant vs matvec: the FP16 dequant times x (double) agrees with the matvec (the prefill GEMM and the decode kernel
//    compute the same product).
// 5. dequant_i8 == dequant_h + int8_quant_rows (operand and row scales, bitwise); dequant_rows_h == a slice of dequant_h.
#include "dequant.hpp"
#include "device_caps.hpp"
#include "fnt.cuh"
#include "gguf.hpp"
#include "int8_gemm.cuh"
#include "quant_kernels.cuh"
#include "weight_format.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <fstream>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace tqllm_cuda {
void tqt3_matvec_variant(const uint8_t * w, const __half * sc, const __half * xh, float * y, int rows, int k, int ncols,
                           int variant, cudaStream_t s);
}  // namespace tqllm_cuda

namespace {
__global__ void ref_swiglu_bf16_h_k(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __half * o, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = __bfloat162float(g[i]);
    o[i] = __float2half_rn(__fmul_rn(__fdiv_rn(a, __fadd_rn(1.f, expf(-a))), __bfloat162float(u[i])));
}
int failures = 0;
void check(bool ok, const std::string & what, double v = 0) {
    std::printf("%-78s %.4g %s\n", what.c_str(), v, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}
std::vector<void *> allocs;
template <class T> T * dev(const std::vector<T> & h) {
    void * p = nullptr;
    cudaMalloc(&p, h.size() * sizeof(T));
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    allocs.push_back(p);
    return static_cast<T *>(p);
}
template <class T> T * dalloc(size_t n) {
    void * p = nullptr;
    cudaMalloc(&p, n * sizeof(T));
    allocs.push_back(p);
    return static_cast<T *>(p);
}
template <class T> std::vector<T> host(const T * d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
// random TQT / TQT3 file blocks: FP16 scale (some blocks 20x larger), random stream bytes
std::vector<char> make_blocks_kb(int kb, int rows, int k, std::mt19937 & rng) {
    const size_t gb = 2u + size_t(kb) * 8u;
    std::vector<char> raw(size_t(rows) * k / 128 * gb);
    std::uniform_real_distribution<float> du(0.0002f, 0.0012f);
    for (size_t b = 0; b < raw.size() / gb; ++b) {
        const uint16_t h = __half_as_ushort(__float2half(du(rng) * (b % 37 == 5 ? 20.f : 1.f)));
        std::memcpy(&raw[b * gb], &h, 2);
        for (size_t i = 2; i < gb; ++i) raw[b * gb + i] = char(rng());
    }
    return raw;
}
std::vector<char> make_blocks(int rows, int k, std::mt19937 & rng) {
    return make_blocks_kb(8, rows, k, rng);
}
int ulps(__half a, __half b) {
    const uint16_t x = __half_as_ushort(a), y = __half_as_ushort(b);
    auto ord = [](uint16_t v) { return (v & 0x8000) ? -int(v & 0x7fff) : int(v); };
    return std::abs(ord(x) - ord(y));
}

// minimal GGUF v3 with one string key and one 128 x 2 tensor of type `type`
std::string write_gguf(const std::string & path, const char * key, const char * val, uint32_t type, const std::vector<char> & data) {
    std::ofstream o(path, std::ios::binary);
    auto u32 = [&](uint32_t v) { o.write(reinterpret_cast<const char *>(&v), 4); };
    auto u64 = [&](uint64_t v) { o.write(reinterpret_cast<const char *>(&v), 8); };
    auto str = [&](const std::string & s) { u64(s.size()); o.write(s.data(), std::streamsize(s.size())); };
    u32(0x46554747u); u32(3); u64(1); u64(key ? 1 : 0);
    if (key) { str(key); u32(8); str(val); }
    str("w"); u32(2); u64(128); u64(2); u32(type); u64(0);
    while (o.tellp() % 32) o.put(0);
    o.write(data.data(), std::streamsize(data.size()));
    return path;
}

// The expert view of a dense matrix (Qwen4 MoE's projections): all rows of x in one launch give the bits of one launch per row, and
// those agree with the CPU decoder. Its weights are in TQ4's rotated basis, so the reference is weights * (H D x / sqrt(128)), the
// rotation done here in double precision from its definition.
void expert_view_rows(uint32_t ty, int kb, const char * label, int R, int K, std::mt19937 & rng, const tqllm::Upload & up) {
    const std::string tag = std::string(label) + " [" + std::to_string(R) + " x " + std::to_string(K) + "] ";
    const auto * ef = tqllm::expert_weight_format(ty);
    check(ef && ef->has_matvec_f32_rot() == tqllm::has_mma_m16n8(), tag + "expert view: one weight read for several rows of x");
    if (!ef || !ef->has_matvec_f32_rot()) return;
    const int NC = 16;
    const auto raw = make_blocks_kb(kb, R, K, rng);
    std::vector<float> ref(size_t(R) * K);
    tqllm::dequantize_host_rows(ty, raw.data(), ref.data(), R, K);
    const tqllm::Mat m = ef->load(raw, R, K, up, nullptr);
    std::vector<__half> x(size_t(NC) * K);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto & v : x) v = __float2half(nd(rng));
    static const uint32_t signs[4] = {0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u};
    std::vector<double> xr(x.size());
    for (size_t b = 0; b < x.size(); b += 128)
        for (int i = 0; i < 128; ++i) {
            double d = 0;
            for (int c = 0; c < 128; ++c) {
                const bool neg = ((signs[c >> 5] >> (c & 31)) & 1u) != (unsigned(__builtin_popcount(unsigned(i & c))) & 1u);
                d += (neg ? -1. : 1.) * __half2float(x[b + size_t(c)]);
            }
            xr[b + size_t(i)] = d / std::sqrt(128.);
        }
    auto * dx = dev(x);
    auto * dr = dalloc<__half>(x.size());
    auto * y = dalloc<float>(size_t(NC) * R);
    ef->rot128_rows(dx, dr, NC, K, nullptr);
    std::vector<float> want;
    double se = 0, sr = 0;
    for (int n = 0; n < NC; ++n) {
        ef->matvec_f32(m, dx + size_t(n) * K, y, 1, nullptr);
        const auto one = host(y, size_t(R));
        want.insert(want.end(), one.begin(), one.end());
        for (int r = 0; r < R; ++r) {
            double d = 0;
            for (int c = 0; c < K; ++c) d += double(ref[size_t(r) * K + c]) * xr[size_t(n) * K + c];
            se += (one[r] - d) * (one[r] - d), sr += d * d;
        }
    }
    // the kernels round the rotated input to FP16: FP16 precision, not FP32
    check(std::sqrt(se / sr) < 2e-3, tag + "expert view matvec_f32 vs double dot over the CPU reference (rel-rms)", std::sqrt(se / sr));
    size_t wrong = 0;
    for (const int nc : {1, 2, 3, 5, 7, 8, 9, 16}) {
        cudaMemset(y, 0x7F, size_t(NC) * R * 4);
        ef->matvec_f32_rot(m, dr, y, nc, nullptr);
        const auto got = host(y, size_t(NC) * R);
        const auto * bits = reinterpret_cast<const unsigned char *>(got.data());
        wrong += std::memcmp(got.data(), want.data(), size_t(nc) * R * 4) != 0;
        wrong += !std::all_of(bits + size_t(nc) * R * 4, bits + got.size() * 4, [](unsigned char b) { return b == 0x7F; });
    }
    check(wrong == 0, tag + "matvec_f32_rot == matvec_f32 per row of x, rows beyond n untouched (differing runs)", double(wrong));
}

// --bench: matvec timing at the Qwen3.8-27B decode shapes, every TQT variant vs the TQ4 matvec (engine rule), same
// bytes. Median over 40 samples of 10 back-to-back launches (event tick ~1 us). Needs the GPU to itself (GPU lock).
int bench() {
    struct S { int rows, k; const char * what; };
    const S shapes[] = {{34816, 5120, "ffn gate+up"}, {5120, 17408, "ffn down"}, {16384, 5120, "gdn qkv+z"},
                        {14336, 5120, "attn q+k+v"}, {5120, 6144, "gdn out / attn o"}};
    size_t maxe = 0;
    for (const S & s : shapes) maxe = std::max(maxe, size_t(s.rows) * s.k);
    std::mt19937 rng(3);
    std::vector<uint8_t> w(maxe / 2);
    for (auto & b : w) b = uint8_t(rng());
    std::vector<__half> sc(maxe / 128), x(size_t(16) * 17408);
    std::uniform_real_distribution<float> du(0.0002f, 0.0012f);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto & v : sc) v = __float2half(du(rng));
    for (auto & v : x) v = __float2half(nd(rng));
    auto * dw = dev(w); auto * ds = dev(sc); auto * dx = dev(x);
    auto * dy = dalloc<float>(size_t(16) * 34816);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    auto time_us = [&](auto && f) {
        for (int i = 0; i < 20; ++i) f();
        std::vector<float> v;
        for (int it = 0; it < 40; ++it) {
            cudaEventRecord(e0);
            for (int r = 0; r < 10; ++r) f();
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms = 0; cudaEventElapsedTime(&ms, e0, e1); v.push_back(ms * 100.f);
        }
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    for (const S & s : shapes)
        for (const int nc : {1, 2, 4, 8, 16}) {
            const float t4 = time_us([&] { tqllm_cuda::tq4_matvec(dw, ds, dx, dy, s.rows, s.k, nc, nullptr); });
            std::printf("%-17s %5d x %5d nc %2d | TQ4 %6.1f us (%4.0f GB/s) | TQT", s.what, s.rows, s.k, nc, t4,
                        double(s.rows) * s.k * 66 / 128 / t4 / 1e3);
            for (int v = 0; v <= 8; ++v) {
                const float t = time_us([&] { tqllm_cuda::tqt_matvec_variant(dw, ds, dx, dy, s.rows, s.k, nc, v, nullptr); });
                std::printf(" v%d %6.1f", v, t);
            }
            std::printf("\n");
            std::fflush(stdout);
        }
    for (void * p : allocs) cudaFree(p);
    return 0;
}

// --bench-experts: TQT routed-expert prefill grouped GEMM (unrotated vs pre-rotated) and decode matvec on Qwen4-35B-A3B shapes.
int bench_experts() {
    const tqllm::WeightFormat * fmt = tqllm::expert_weight_format(tqllm::GGML_TQT);
    if (!fmt) { std::fprintf(stderr, "TQT expert format missing\n"); return 1; }
    tqllm::Upload up = [](const void * h, size_t n) {
        void * p = nullptr;
        cudaMalloc(&p, n);
        cudaMemcpy(p, h, n, cudaMemcpyHostToDevice);
        allocs.push_back(p);
        return static_cast<const void *>(p);
    };
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    auto time_us = [&](auto && f) {
        for (int i = 0; i < 10; ++i) f();
        std::vector<float> v;
        for (int it = 0; it < 25; ++it) {
            cudaEventRecord(e0);
            for (int r = 0; r < 5; ++r) f();
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms = 0; cudaEventElapsedTime(&ms, e0, e1); v.push_back(ms * 200.f);
        }
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    std::mt19937 rng(11);
    struct S { int rows, cols; bool pe; int experts, topk; const char * what; };
    const S shapes[] = {
        {512, 2048, false, 64, 8, "q4 gate/up E64"},
        {1024, 2048, false, 64, 8, "q4 gu1024 E64"},
        {2048, 512, true, 64, 8, "q4 down E64"},
        {512, 2048, false, 16, 4, "q4 gate/up E16"},
        {2048, 512, true, 16, 4, "q4 down E16"},
    };
    for (const S & s : shapes) {
        const auto raw = make_blocks(s.experts * s.rows, s.cols, rng);
        const tqllm::Mat m = fmt->load(raw, s.experts * s.rows, s.cols, up, nullptr);
        const auto raw2 = make_blocks(s.experts * s.rows, s.cols, rng);
        const tqllm::Mat m2 = fmt->load(raw2, s.experts * s.rows, s.cols, up, nullptr);
        const int max_n = 256, max_a = max_n * s.topk;
        std::vector<__half> x(size_t(s.pe ? max_a : max_n) * s.cols);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto & v : x) v = __float2half_rn(nd(rng));
        auto * dx = dev(x);
        auto * dxr = dalloc<__half>(x.size());
        auto * dy = dalloc<__nv_bfloat16>(size_t(max_a) * s.rows);
        auto * dy2 = dalloc<__nv_bfloat16>(size_t(max_a) * s.rows);
        auto * dax = dalloc<__half>(size_t(max_a) * s.rows);
        for (const int ntok : {16, 64, 128, 256}) {
            const int A = ntok * s.topk, nin = s.pe ? A : ntok;
            std::vector<int> ids(A), counts(s.experts, 0);
            for (int t = 0; t < ntok; ++t)
                for (int k = 0; k < s.topk; ++k) {
                    const int e = int((t * 7 + k * 5 + (rng() % 3)) % s.experts);
                    ids[t * s.topk + k] = e;
                    ++counts[e];
                }
            int cap = 1;
            for (int c : counts) cap = std::max(cap, c);
            std::vector<int> groups(size_t(s.experts) * cap, 0), fill(s.experts, 0);
            for (int a = 0; a < A; ++a) groups[size_t(ids[a]) * cap + fill[ids[a]]++] = a;
            auto * dc = dev(counts); auto * dg = dev(groups);
            const float t_unrot = time_us([&] {
                fmt->expert_gemm(m, dx, dy, s.rows, dc, dg, cap, s.experts, s.topk, s.pe, nullptr);
            });
            const double flops = 2.0 * double(A) * double(s.rows) * double(s.cols);
            const double wbytes = double(s.experts) * double(s.rows) * double(s.cols) * 66.0 / 128.0;
            if (fmt->has_expert_gemm_rot()) {
                const float t_rot_only = time_us([&] { fmt->rot128_rows(dx, dxr, nin, s.cols, nullptr); });
                const float t_gemm_rot = time_us([&] {
                    fmt->expert_gemm_rot(m, dxr, dy, s.rows, dc, dg, cap, s.experts, s.topk, s.pe, nullptr);
                });
                const float t_both = time_us([&] {
                    fmt->rot128_rows(dx, dxr, nin, s.cols, nullptr);
                    fmt->expert_gemm_rot(m, dxr, dy, s.rows, dc, dg, cap, s.experts, s.topk, s.pe, nullptr);
                });
                std::printf("%-16s N%4d K%4d tok%3d | unrot %7.1f us (%5.2f TF) | rot %5.1f + gemm_rot %7.1f = %7.1f us (%5.2f TF, %.2fx)\n",
                            s.what, s.rows, s.cols, ntok, t_unrot, flops / t_unrot / 1e6, t_rot_only, t_gemm_rot, t_both,
                            flops / t_both / 1e6, t_unrot / t_both);
                if (!s.pe && tqllm::has_mma_m16n8()) {
                    const float t_2sep = time_us([&] {
                        fmt->expert_gemm_rot(m, dxr, dy, s.rows, dc, dg, cap, s.experts, s.topk, false, nullptr);
                        fmt->expert_gemm_rot(m2, dxr, dy2, s.rows, dc, dg, cap, s.experts, s.topk, false, nullptr);
                        const int64_t nel = int64_t(A) * s.rows;
                        ref_swiglu_bf16_h_k<<<unsigned((nel + 255) / 256), 256>>>(dy, dy2, dax, nel);
                    });
                    const float t_fused = time_us([&] {
                        fmt->expert_gemm_gateup_rot(m, m2, dxr, dax, s.rows, dc, dg, cap, s.experts, s.topk, nullptr);
                    });
                    std::printf("  gate+up+swiglu N%4d K%4d tok%3d | 2x_rot+swi %7.1f us (%5.2f TF) | fused %7.1f us (%5.2f TF, %.2fx)\n",
                                s.rows, s.cols, ntok, t_2sep, (2.0 * flops) / t_2sep / 1e6, t_fused, (2.0 * flops) / t_fused / 1e6,
                                t_2sep / t_fused);
                }
            } else {
                std::printf("%-16s N%4d K%4d tok%3d | unrot %7.1f us (%5.2f TF, %.0f GB/s)\n",
                            s.what, s.rows, s.cols, ntok, t_unrot, flops / t_unrot / 1e6, wbytes / t_unrot / 1e3);
            }
            std::fflush(stdout);
        }
        // Decode matvec / dedup timing for E64 shapes (unrotated vs rot128 / fused swiglu_rot128 + pre-rotated)
        if (s.experts == 64 && s.rows != 1024 && fmt->has_expert_matvec_rot()) {
            auto * dg_in = dalloc<__nv_bfloat16>(size_t(max_a) * s.cols);
            auto * du_in = dalloc<__nv_bfloat16>(size_t(max_a) * s.cols);
            cudaMemset(dg_in, 0x3f, size_t(max_a) * s.cols * 2);
            cudaMemset(du_in, 0x3f, size_t(max_a) * s.cols * 2);
            for (const int ntok : {1, 4, 6, 8, 16}) {
                const int A = ntok * s.topk, nin = s.pe ? A : ntok;
                std::vector<int> ids(A);
                for (int t = 0; t < ntok; ++t)
                    for (int k = 0; k < s.topk; ++k) ids[t * s.topk + k] = int((t * 3 + k * 5) % s.experts);
                auto * di = dev(ids);
                constexpr int DS = tqllm_cuda::kDedupStride, DC = tqllm_cuda::kDedupCols;
                std::vector<int> dmap;
                for (int e = 0; e < s.experts; ++e) {
                    std::vector<int> as;
                    for (int a = 0; a < A; ++a) if (ids[a] == e) as.push_back(a);
                    for (size_t i = 0; i < as.size(); i += DC) {
                        std::vector<int> g(DS, 0);
                        g[0] = e; g[1] = int(std::min<size_t>(DC, as.size() - i));
                        for (int c = 0; c < g[1]; ++c) { g[2 + c] = s.pe ? as[i + c] : as[i + c] / s.topk; g[2 + DC + c] = as[i + c]; }
                        dmap.insert(dmap.end(), g.begin(), g.end());
                    }
                }
                auto * dm = dev(dmap);
                const int ng = int(dmap.size() / DS);
                if (!s.pe) {
                    const float t_mv = time_us([&] { fmt->expert_matvec(m, dx, dy, s.rows, di, ntok, s.topk, false, nullptr); });
                    const float t_mv_r = time_us([&] {
                        fmt->rot128_rows(dx, dxr, nin, s.cols, nullptr);
                        fmt->expert_matvec_rot(m, dxr, dy, s.rows, di, ntok, s.topk, false, nullptr);
                    });
                    const float t_mv2 = time_us([&] { fmt->expert_matvec2(m, m2, dx, dy, dy2, s.rows, di, ntok, s.topk, nullptr); });
                    const float t_mv2_r = time_us([&] {
                        fmt->rot128_rows(dx, dxr, nin, s.cols, nullptr);
                        fmt->expert_matvec2_rot(m, m2, dxr, dy, dy2, s.rows, di, ntok, s.topk, nullptr);
                    });
                    const float t_dd = time_us([&] { fmt->expert_matvec_dedup(m, dx, dy, s.rows, dm, ng, nullptr); });
                    const float t_dd_r = time_us([&] {
                        fmt->rot128_rows(dx, dxr, nin, s.cols, nullptr);
                        fmt->expert_matvec_dedup_rot(m, dxr, dy, s.rows, dm, ng, nullptr);
                    });
                    std::printf("  decode %-14s tok%2d | mv %5.1f->%5.1f (%.2fx) mv2 %5.1f->%5.1f (%.2fx) | dd %5.1f->%5.1f (%.2fx) us\n",
                                s.what, ntok, t_mv, t_mv_r, t_mv / t_mv_r,
                                t_mv2, t_mv2_r, t_mv2 / t_mv2_r,
                                t_dd, t_dd_r, t_dd / t_dd_r);
                } else {
                    const int64_t nel = int64_t(A) * s.cols;
                    const float t_mv = time_us([&] {
                        ref_swiglu_bf16_h_k<<<unsigned((nel + 255) / 256), 256>>>(dg_in, du_in, dxr, nel);
                        fmt->expert_matvec(m, dxr, dy, s.rows, di, ntok, s.topk, true, nullptr);
                    });
                    const float t_mv_r = time_us([&] {
                        fmt->swiglu_bf16_h_rot128(dg_in, du_in, dxr, A, s.cols, nullptr);
                        fmt->expert_matvec_rot(m, dxr, dy, s.rows, di, ntok, s.topk, true, nullptr);
                    });
                    const float t_dd = time_us([&] {
                        ref_swiglu_bf16_h_k<<<unsigned((nel + 255) / 256), 256>>>(dg_in, du_in, dxr, nel);
                        fmt->expert_matvec_dedup(m, dxr, dy, s.rows, dm, ng, nullptr);
                    });
                    const float t_dd_r = time_us([&] {
                        fmt->swiglu_bf16_h_rot128(dg_in, du_in, dxr, A, s.cols, nullptr);
                        fmt->expert_matvec_dedup_rot(m, dxr, dy, s.rows, dm, ng, nullptr);
                    });
                    std::printf("  decode %-14s tok%2d | swi+mv %5.1f->%5.1f (%.2fx) | swi+dd %5.1f->%5.1f (%.2fx) us\n",
                                s.what, ntok, t_mv, t_mv_r, t_mv / t_mv_r,
                                t_dd, t_dd_r, t_dd / t_dd_r);
                }
                std::fflush(stdout);
            }
        }
    }
    // FNT-512 (Qwen4-35B-A3B-TQ_XS) gate+up+SwiGLU prefill benchmark
    if (const tqllm::WeightFormat * f512 = tqllm::expert_weight_format(tqllm::GGML_FNT4G512); f512 && tqllm::has_mma_m16n8()) {
        const int E = 64, N = 512, K = 2048, topk = 8, kb = 4, G = 512, nb = G / 128;
        const size_t gb = 2 + size_t(nb) * 8 * kb, ng_b = size_t(E) * N * (K / G);
        auto mk_fnt = [&] {
            std::vector<char> raw(ng_b * gb);
            std::uniform_real_distribution<float> du(0.0002f, 0.0012f);
            for (size_t g = 0; g < ng_b; ++g) {
                const uint16_t h = __half_as_ushort(__float2half(du(rng)));
                std::memcpy(&raw[g * gb], &h, 2);
                for (size_t j = 2; j < gb; ++j) raw[g * gb + j] = char(rng());
            }
            return f512->load(raw, E * N, K, up, nullptr);
        };
        const tqllm::Mat fg = mk_fnt(), fu = mk_fnt();
        const int max_n = 256, max_a = max_n * topk;
        std::vector<__half> x(size_t(max_n) * K);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto & v : x) v = __float2half_rn(nd(rng));
        auto * dxr = dev(x);
        auto * dy = dalloc<__nv_bfloat16>(size_t(max_a) * N);
        auto * dy2 = dalloc<__nv_bfloat16>(size_t(max_a) * N);
        auto * dax = dalloc<__half>(size_t(max_a) * N);
        for (const int ntok : {16, 64, 128, 256}) {
            const int A = ntok * topk;
            std::vector<int> ids(A), counts(E, 0);
            for (int t = 0; t < ntok; ++t)
                for (int k = 0; k < topk; ++k) { const int e = int((t * 7 + k * 5 + (rng() % 3)) % E); ids[t * topk + k] = e; ++counts[e]; }
            int cap = 1; for (int c : counts) cap = std::max(cap, c);
            std::vector<int> groups(size_t(E) * cap, 0), fill(E, 0);
            for (int a = 0; a < A; ++a) groups[size_t(ids[a]) * cap + fill[ids[a]]++] = a;
            auto * dc = dev(counts); auto * dg = dev(groups);
            const double flops2 = 4.0 * double(A) * double(N) * double(K);
            const float t_2sep = time_us([&] {
                f512->expert_gemm_rot(fg, dxr, dy, N, dc, dg, cap, E, topk, false, nullptr);
                f512->expert_gemm_rot(fu, dxr, dy2, N, dc, dg, cap, E, topk, false, nullptr);
                const int64_t nel = int64_t(A) * N;
                ref_swiglu_bf16_h_k<<<unsigned((nel + 255) / 256), 256>>>(dy, dy2, dax, nel);
            });
            const float t_fused = time_us([&] {
                f512->expert_gemm_gateup_rot(fg, fu, dxr, dax, N, dc, dg, cap, E, topk, nullptr);
            });
            std::printf("FNT4/512 gu E64  N%4d K%4d tok%3d | 2x_rot+swi %7.1f us (%5.2f TF) | fused %7.1f us (%5.2f TF, %.2fx)\n",
                        N, K, ntok, t_2sep, flops2 / t_2sep / 1e6, t_fused, flops2 / t_fused / 1e6, t_2sep / t_fused);
            std::fflush(stdout);
        }
    }
    for (void * p : allocs) cudaFree(p);
    return 0;
}
}  // namespace

int main(int argc, char ** argv) {
    if (argc > 1 && std::string(argv[1]) == "--bench") return bench();
    if (argc > 1 && std::string(argv[1]) == "--bench-experts") return bench_experts();
    std::mt19937 rng(7);
    // 1. GGUF type mapping (TQT 306 and TQT3 308)
    {
        const std::string dir = std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp";
        std::vector<char> data(2 * 66, 0);
        const auto a = tqllm::gguf_open(write_gguf(dir + "/tqt_a.gguf", "tqllm.tqt.code", "tqt-c2-v1", 306, data));
        check(a.tensors.at("w").type == tqllm::GGML_TQT && a.tensors.at("w").bytes == 132, "gguf: 306 + tqt-c2-v1 -> TQT, 132 bytes");
        bool refused = false;
        try { tqllm::gguf_open(write_gguf(dir + "/tqt_b.gguf", "tqllm.tqt.code", "tqt-c3-v1", 306, data)); } catch (const std::exception &) { refused = true; }
        check(refused, "gguf: another code tag is refused");
        refused = false;
        try { tqllm::gguf_open(write_gguf(dir + "/tqt_c.gguf", nullptr, nullptr, 306, data)); } catch (const std::exception &) { refused = true; }
        check(refused, "gguf: 306 without the code tag is refused");
        std::remove((dir + "/tqt_a.gguf").c_str()); std::remove((dir + "/tqt_b.gguf").c_str()); std::remove((dir + "/tqt_c.gguf").c_str());

        std::vector<char> data3(2 * 50, 0);
        const auto a3 = tqllm::gguf_open(write_gguf(dir + "/tqt3_a.gguf", "tqllm.tqt3.code", "tqt3-c1-v1", 308, data3));
        check(a3.tensors.at("w").type == tqllm::GGML_TQT3 && a3.tensors.at("w").bytes == 100, "gguf: 308 + tqt3-c1-v1 -> TQT3, 100 bytes");
        refused = false;
        try { tqllm::gguf_open(write_gguf(dir + "/tqt3_b.gguf", "tqllm.tqt3.code", "tqt3-c2-v1", 308, data3)); } catch (const std::exception &) { refused = true; }
        check(refused, "gguf: 308 with another code tag is refused");
        refused = false;
        try { tqllm::gguf_open(write_gguf(dir + "/tqt3_c.gguf", nullptr, nullptr, 308, data3)); } catch (const std::exception &) { refused = true; }
        check(refused, "gguf: 308 without the code tag is refused");
        std::remove((dir + "/tqt3_a.gguf").c_str()); std::remove((dir + "/tqt3_b.gguf").c_str()); std::remove((dir + "/tqt3_c.gguf").c_str());
    }
    tqllm::Upload up = [](const void * h, size_t n) {
        void * p = nullptr;
        cudaMalloc(&p, n);
        cudaMemcpy(p, h, n, cudaMemcpyHostToDevice);
        allocs.push_back(p);
        return static_cast<const void *>(p);
    };
    for (const auto & [R, K] : {std::pair{1000, 5120}, {77, 640}, {520, 17408}, {8192, 2048}, {256, 8192}}) {
        expert_view_rows(tqllm::GGML_TQT, 8, "TQT", R, K, rng, up);
        expert_view_rows(tqllm::GGML_TQT3, 6, "TQT3", R, K, rng, up);
        expert_view_rows(tqllm::GGML_TQT2, 4, "TQT2", R, K, rng, up);
    }
    struct DenseSpec { uint32_t ty; int kb; const char * label; };
    for (const DenseSpec ds : {DenseSpec{tqllm::GGML_TQT, 8, "TQT"}, DenseSpec{tqllm::GGML_TQT3, 6, "TQT3"}}) {
        const tqllm::WeightFormat * fmt = tqllm::weight_format(ds.ty);
        check(fmt && fmt->basis() == tqllm::Basis::Tq4Rot128 && fmt->max_matvec_cols() == 16 &&
                  fmt->expert_format() && fmt->expert_format()->basis() == tqllm::Basis::Plain &&
                  fmt->expert_format() == tqllm::expert_weight_format(ds.ty),
              std::string("registry: ") + ds.label + " dense TQ4 basis, 16 cols, Plain expert_format()");
        if (!fmt) return 1;
        struct Shape { int rows, k; };
        for (const Shape sh : {Shape{1000, 5120}, Shape{77, 640}, Shape{520, 17408}}) {
            const int R = sh.rows, K = sh.k;
            const std::string tag = std::string(ds.label) + " [" + std::to_string(R) + " x " + std::to_string(K) + "] ";
            check(fmt->row_bytes(K) == size_t(K / 128) * size_t(ds.kb) * 8u &&
                      fmt->aux_row_bytes(K) == size_t(K / 128) * 2u,
                  tag + "row_bytes / aux_row_bytes");
            const auto raw = make_blocks_kb(ds.kb, R, K, rng);
            std::vector<float> ref(size_t(R) * K);
            tqllm::dequantize_host_rows(ds.ty, raw.data(), ref.data(), R, K);
            const tqllm::Mat m = fmt->load(raw, R, K, up, nullptr);
            // 2. dequant_h vs CPU reference
            auto * dh = dalloc<__half>(size_t(R) * K);
            fmt->dequant_h(m, dh, nullptr);
            const auto h = host(dh, size_t(R) * K);
            int worst = 0;
            for (size_t i = 0; i < h.size(); ++i) worst = std::max(worst, ulps(h[i], __float2half(ref[i])));
            check(worst <= 1, tag + "dequant_h == CPU reference (worst FP16 ulp)", worst);
            // 3. matvec vs double dot; variants and widths identical
            const int NC = 16;
            std::vector<__half> x(size_t(NC) * K);
            std::normal_distribution<float> nd(0.f, 1.f);
            for (auto & v : x) v = __float2half(nd(rng));
            auto * dx = dev(x);
            auto * y0 = dalloc<float>(size_t(NC) * R);
            auto * y1 = dalloc<float>(size_t(NC) * R);
            fmt->matvec_f32(m, dx, y0, NC, nullptr);
            const auto base = host(y0, size_t(NC) * R);
            double se = 0, sr = 0;
            for (int n = 0; n < NC; ++n)
                for (int r = 0; r < R; ++r) {
                    double d = 0;
                    for (int c = 0; c < K; ++c) d += double(ref[size_t(r) * K + c]) * __half2float(x[size_t(n) * K + c]);
                    const double e = base[size_t(n) * R + r] - d;
                    se += e * e, sr += d * d;
                }
            check(std::sqrt(se / sr) < 1e-5, tag + "matvec_f32 (16 columns) vs double dot over the CPU reference (rel-rms)", std::sqrt(se / sr));
            size_t diff = 0;
            for (int v = 0; v <= 8; ++v)
                for (const int nc : {1, 3, 8, 9, 16}) {
                    if (ds.kb == 8) {
                        tqllm_cuda::tqt_matvec_variant(static_cast<const uint8_t *>(m.p), static_cast<const __half *>(m.aux), dx, y1, R, K, nc, v, nullptr);
                    } else {
                        tqllm_cuda::tqt3_matvec_variant(static_cast<const uint8_t *>(m.p), static_cast<const __half *>(m.aux), dx, y1, R, K, nc, v, nullptr);
                    }
                    const auto got = host(y1, size_t(nc) * R);
                    diff += std::memcmp(got.data(), base.data(), got.size() * 4) != 0;
                }
            check(diff == 0, tag + "every variant / column count: identical bits per column (differing runs)", double(diff));
            if (tqllm::device_caps().cc == 70) {
                for (const int nc : {1, 3, 4, 8, 9, 16}) {
                    const auto * weights = static_cast<const uint8_t *>(m.p);
                    const auto * scales = static_cast<const __half *>(m.aux);
                    if (ds.kb == 8) {
                        tqllm_cuda::tqt_matvec_variant(weights, scales, dx, y1, R, K, nc, 10, nullptr);
                    } else {
                        tqllm_cuda::tqt3_matvec_variant(weights, scales, dx, y1, R, K, nc, 10, nullptr);
                    }
                    const auto got = host(y1, size_t(nc) * R);
                    double err = 0, ref2 = 0;
                    for (size_t j = 0; j < got.size(); ++j) {
                        const double delta = double(got[j]) - base[j];
                        err += delta * delta;
                        ref2 += double(base[j]) * base[j];
                    }
                    const double rel_rms = std::sqrt(err / ref2);
                    check(rel_rms < 1e-5, tag + "Volta MMA vs SIMT, columns=" + std::to_string(nc), rel_rms);
                }
            }
            // matvec (BF16) == BF16(matvec_f32); matvec_ld into a wider layout, gap untouched
            auto * yb = dalloc<__nv_bfloat16>(size_t(NC) * (R + 8));
            cudaMemset(yb, 0x7F, size_t(NC) * (R + 8) * 2);
            fmt->matvec_ld(m, dx, yb, NC, R + 8, nullptr);
            const auto gb = host(yb, size_t(NC) * (R + 8));
            size_t bad = 0;
            for (int n = 0; n < NC; ++n) {
                for (int r = 0; r < R; ++r) bad += __bfloat16_as_ushort(gb[size_t(n) * (R + 8) + r]) != __bfloat16_as_ushort(__float2bfloat16_rn(base[size_t(n) * R + r]));
                for (int r = R; r < R + 8; ++r) bad += __bfloat16_as_ushort(gb[size_t(n) * (R + 8) + r]) != 0x7F7F;
            }
            fmt->matvec(m, dx, yb, 5, nullptr);
            const auto g5 = host(yb, size_t(5) * R);
            for (int n = 0; n < 5; ++n)
                for (int r = 0; r < R; ++r) bad += __bfloat16_as_ushort(g5[size_t(n) * R + r]) != __bfloat16_as_ushort(__float2bfloat16_rn(base[size_t(n) * R + r]));
            check(bad == 0, tag + "matvec / matvec_ld (BF16) == BF16(matvec_f32), ld gap untouched", double(bad));
            // 4. dequant (FP16 weights) x activations vs matvec
            se = sr = 0;
            for (int n = 0; n < NC; n += 5)
                for (int r = 0; r < R; ++r) {
                    double d = 0;
                    for (int c = 0; c < K; ++c) d += double(__half2float(h[size_t(r) * K + c])) * __half2float(x[size_t(n) * K + c]);
                    const double e = base[size_t(n) * R + r] - d;
                    se += e * e, sr += d * d;
                }
            check(std::sqrt(se / sr) < 1e-3, tag + "dequant_h product vs matvec (rel-rms)", std::sqrt(se / sr));
            // native prefill GEMM (FP16 accumulation per 128-block) vs the double product of the dequant_h weights
            {
                const int NG = 70;
                std::vector<__half> xg(size_t(NG) * K);
                for (auto & v : xg) v = __float2half(nd(rng));
                auto * dxg = dev(xg);
                auto * yg = dalloc<__nv_bfloat16>(size_t(NG) * R);
                const bool ran = fmt->gemm(m, dxg, yg, NG, nullptr);
                const auto gy = host(yg, size_t(NG) * R);
                double ge = 0, gr = 0;
                for (int n = 0; n < NG; n += 3)
                    for (int r = 0; r < R; ++r) {
                        double d = 0;
                        for (int c = 0; c < K; ++c) d += double(__half2float(h[size_t(r) * K + c])) * __half2float(xg[size_t(n) * K + c]);
                        const double e = __bfloat162float(gy[size_t(n) * R + r]) - d;
                        ge += e * e, gr += d * d;
                    }
                check(ran && std::sqrt(ge / gr) < 5e-3, tag + "gemm (70 columns) vs double product of dequant_h (rel-rms)", std::sqrt(ge / gr));
            }
            // 5. dequant_i8 == dequant_h + int8_quant_rows; dequant_rows_h == slice
            if (tqllm_cuda::Int8Gemm::supported()) {
                auto * qa = dalloc<int8_t>(size_t(R) * K);
                auto * qb = dalloc<int8_t>(size_t(R) * K);
                auto * sa = dalloc<float>(R);
                auto * sb = dalloc<float>(R);
                tqllm_cuda::int8_quant_rows(dh, R, K, K, qa, sa, nullptr);
                check(fmt->has_dequant_i8() && fmt->dequant_i8(m, qb, sb, nullptr), tag + "dequant_i8 available");
                const auto A = host(qa, size_t(R) * K), B = host(qb, size_t(R) * K);
                const auto SA = host(sa, R), SB = host(sb, R);
                check(A == B && std::memcmp(SA.data(), SB.data(), R * 4) == 0, tag + "dequant_i8 == dequant_h + int8_quant_rows (operand, row scales)");
            }
            const int r0 = R / 3, nr = R / 2;
            auto * ds = dalloc<__half>(size_t(nr) * K);
            fmt->dequant_rows_h(m, ds, r0, nr, nullptr);
            const auto hs = host(ds, size_t(nr) * K);
            check(std::memcmp(hs.data(), h.data() + size_t(r0) * K, hs.size() * 2) == 0, tag + "dequant_rows_h == rows of dequant_h");
        }
    }
    // 6. TQT routed-expert pre-rotated vs unrotated grouped GEMM + in-place / out-of-place rot128_rows
    //    (Qwen4-35B-A3B shapes: K=2048 N=512, K=2048 N=1024, K=512 N=2048, plus K=640 tail; ntok=1..256)
    {
        const tqllm::WeightFormat * efmt = tqllm::expert_weight_format(tqllm::GGML_TQT);
        check(efmt && efmt->has_expert_gemm_rot(), "TQT-experts: has_expert_gemm_rot() enabled");
        if (efmt && efmt->has_expert_gemm_rot()) {
            struct ExShape { int rows, cols; bool pe; std::vector<int> ntoks; };
            const ExShape ex_shapes[] = {
                {512, 2048, false, {1, 7, 16, 33, 60, 64, 128, 256}},
                {1024, 2048, false, {1, 16, 60, 64, 128, 256}},
                {70, 2048, false, {1, 16, 60, 64, 128}},
                {2048, 512, true, {1, 7, 16, 33, 64, 128, 256}},
                {64, 640, false, {1, 17, 65}},
            };
            const int experts = 4, topk = 2;
            std::normal_distribution<float> nd(0.f, 1.f);
            for (const auto & es : ex_shapes) {
                const auto raw = make_blocks(experts * es.rows, es.cols, rng);
                const tqllm::Mat em = efmt->load(raw, experts * es.rows, es.cols, up, nullptr);
                const auto raw_u = make_blocks(experts * es.rows, es.cols, rng);
                const tqllm::Mat em_u = efmt->load(raw_u, experts * es.rows, es.cols, up, nullptr);
                size_t rot_mismatches = 0, inplace_mismatches = 0, gateup_mismatches = 0;
                double worst_rel = 0.0;
                for (const int ntok : es.ntoks) {
                    const int A = ntok * topk, nin = es.pe ? A : ntok;
                    std::vector<int> ids(A), counts(experts, 0);
                    for (int a = 0; a < A; ++a) {
                        const int e = (a % topk == 0) ? 0 : int(1 + rng() % (experts - 1));
                        ids[a] = e;
                        ++counts[e];
                    }
                    int cap = 1;
                    for (int c : counts) cap = std::max(cap, c);
                    std::vector<int> groups(size_t(experts) * cap, 0), fill(experts, 0);
                    for (int a = 0; a < A; ++a) groups[size_t(ids[a]) * cap + fill[ids[a]]++] = a;
                    std::vector<__half> x(size_t(nin) * es.cols);
                    for (auto & v : x) v = __float2half_rn(nd(rng));
                    auto * dx = dev(x);
                    auto * dx_ip = dev(x);
                    auto * dxr = dalloc<__half>(x.size());
                    auto * dc = dev(counts);
                    auto * dg = dev(groups);
                    auto * y_unrot = dalloc<__nv_bfloat16>(size_t(A) * es.rows);
                    auto * y_rot = dalloc<__nv_bfloat16>(size_t(A) * es.rows);
                    const bool ok_u = efmt->expert_gemm(em, dx, y_unrot, es.rows, dc, dg, cap, experts, topk, es.pe, nullptr);
                    efmt->rot128_rows(dx, dxr, nin, es.cols, nullptr);
                    efmt->rot128_rows(dx_ip, dx_ip, nin, es.cols, nullptr);
                    const bool ok_r = efmt->expert_gemm_rot(em, dxr, y_rot, es.rows, dc, dg, cap, experts, topk, es.pe, nullptr);
                    const auto hr = host(dxr, x.size()), hip = host(dx_ip, x.size());
                    inplace_mismatches += (std::memcmp(hr.data(), hip.data(), x.size() * 2) != 0);
                    const auto yu = host(y_unrot, size_t(A) * es.rows), yr = host(y_rot, size_t(A) * es.rows);
                    if (!ok_u || !ok_r) { ++rot_mismatches; continue; }
                    if (tqllm::has_mma_m16n8()) {
                        rot_mismatches += (std::memcmp(yu.data(), yr.data(), yu.size() * 2) != 0);
                    } else {
                        double num = 0., den = 0.;
                        for (size_t i = 0; i < yu.size(); ++i) {
                            const double a = __bfloat162float(yr[i]), b = __bfloat162float(yu[i]);
                            num += (a - b) * (a - b); den += b * b;
                        }
                        const double rel = std::sqrt(num / std::max(den, 1e-18));
                        worst_rel = std::max(worst_rel, rel);
                        rot_mismatches += (rel >= 5e-3);
                    }
                    if (!es.pe && tqllm::has_mma_m16n8()) {
                        auto * yu_rot = dalloc<__nv_bfloat16>(size_t(A) * es.rows);
                        auto * ax_ref = dalloc<__half>(size_t(A) * es.rows);
                        auto * ax_fused = dalloc<__half>(size_t(A) * es.rows);
                        const bool ok_ur = efmt->expert_gemm_rot(em_u, dxr, yu_rot, es.rows, dc, dg, cap, experts, topk, false, nullptr);
                        const int64_t nel = int64_t(A) * es.rows;
                        ref_swiglu_bf16_h_k<<<unsigned((nel + 255) / 256), 256>>>(y_rot, yu_rot, ax_ref, nel);
                        const bool ok_gu = efmt->expert_gemm_gateup_rot(em, em_u, dxr, ax_fused, es.rows, dc, dg, cap, experts, topk, nullptr);
                        const auto h_ref = host(ax_ref, size_t(nel)), h_fus = host(ax_fused, size_t(nel));
                        if (!ok_ur || !ok_gu || std::memcmp(h_ref.data(), h_fus.data(), size_t(nel) * 2) != 0) ++gateup_mismatches;
                    }
                }
                const std::string etag = "TQT-experts [N=" + std::to_string(es.rows) + " K=" + std::to_string(es.cols) +
                                         (es.pe ? " pe=1" : " pe=0") + "] ";
                check(inplace_mismatches == 0, etag + "rot128_rows in-place == out-of-place", double(inplace_mismatches));
                check(rot_mismatches == 0, etag + "expert_gemm_rot == expert_gemm (ntok 1..256)",
                      tqllm::has_mma_m16n8() ? double(rot_mismatches) : worst_rel);
                if (!es.pe && tqllm::has_mma_m16n8())
                    check(gateup_mismatches == 0, etag + "expert_gemm_gateup_rot == 2x gemm_rot + BF16 SwiGLU (bit-exact)", double(gateup_mismatches));
            }
        }
    }
    // TQT3 (308, KB=6, 50 B/128) and TQT2 (307, KB=4, 34 B/128) routed expert formats (e.g. DSpark TQT).
    {
        struct SubSpec { uint32_t ty; int kb; const char * name; };
        const SubSpec subs[] = {{tqllm::GGML_TQT3, 6, "TQT3"}, {tqllm::GGML_TQT2, 4, "TQT2"}};
        std::normal_distribution<float> nd(0.f, 1.f);
        for (const auto & sp : subs) {
            const auto * efmt = tqllm::expert_weight_format(sp.ty);
            check(efmt && efmt->has_expert_matvec() && efmt->has_expert_matvec2() && efmt->has_expert_dedup(),
                  std::string(sp.name) + ": expert_weight_format registered with matvec2+dedup", efmt ? 0.0 : 1.0);
            if (!efmt) continue;
            const int rows = 128, cols = 512, experts = 4, topk = 2, ntok = 3;
            const size_t sb = size_t(sp.kb) * 8u, gb = 2u + sb;
            const size_t ng = size_t(experts) * size_t(rows) * size_t(cols / 128);
            auto make_sub = [&] {
                std::vector<char> raw(ng * gb);
                for (size_t g = 0; g < ng; ++g) {
                    const __half sc = __float2half_rn(0.05f + 0.02f * float(g % 7));
                    std::memcpy(raw.data() + g * gb, &sc, 2);
                    for (size_t b = 0; b < sb; ++b) raw[g * gb + 2 + b] = char(rng() & 0xFFu);
                }
                return raw;
            };
            const auto raw_a = make_sub(), raw_b = make_sub();
            const tqllm::Mat ma = efmt->load(raw_a, experts * rows, cols, up, nullptr);
            const tqllm::Mat mb = efmt->load(raw_b, experts * rows, cols, up, nullptr);
            std::vector<__half> x(size_t(ntok) * size_t(cols));
            for (auto & v : x) v = __float2half_rn(nd(rng));
            std::vector<int> ids = {0, 2, 1, 2, 0, 3};
            auto * dx = dev(x);
            auto * dids = dev(ids);
            auto * ya = dalloc<__nv_bfloat16>(size_t(ntok * topk) * size_t(rows));
            auto * yb = dalloc<__nv_bfloat16>(size_t(ntok * topk) * size_t(rows));
            auto * ya2 = dalloc<__nv_bfloat16>(size_t(ntok * topk) * size_t(rows));
            auto * yb2 = dalloc<__nv_bfloat16>(size_t(ntok * topk) * size_t(rows));
            efmt->expert_matvec(ma, dx, ya, rows, dids, ntok, topk, false, nullptr);
            efmt->expert_matvec(mb, dx, yb, rows, dids, ntok, topk, false, nullptr);
            efmt->expert_matvec2(ma, mb, dx, ya2, yb2, rows, dids, ntok, topk, nullptr);
            const auto ha = host(ya, size_t(ntok * topk) * size_t(rows));
            const auto hb = host(yb, size_t(ntok * topk) * size_t(rows));
            const auto ha2 = host(ya2, size_t(ntok * topk) * size_t(rows));
            const auto hb2 = host(yb2, size_t(ntok * topk) * size_t(rows));
            const bool pair_ok = std::memcmp(ha.data(), ha2.data(), ha.size() * 2) == 0 &&
                                 std::memcmp(hb.data(), hb2.data(), hb.size() * 2) == 0;
            check(pair_ok, std::string(sp.name) + ": expert_matvec2 == 2x expert_matvec (bit-exact)", pair_ok ? 0.0 : 1.0);
            // Verify against CPU dequantize_host + rot128 reference on expert 0, token 0.
            std::vector<float> w_rot(size_t(rows) * size_t(cols));
            tqllm::dequantize_host(sp.ty, raw_a.data(), w_rot.data(), int64_t(rows) * cols);
            auto * dxr = dalloc<__half>(size_t(cols));
            efmt->rot128_rows(dx, dxr, 1, cols, nullptr);
            const auto hxr = host(dxr, size_t(cols));
            double num = 0.0, den = 0.0;
            for (int r = 0; r < rows; ++r) {
                double ref = 0.0;
                for (int c = 0; c < cols; ++c) ref += double(w_rot[size_t(r) * size_t(cols) + size_t(c)]) * double(__half2float(hxr[size_t(c)]));
                const double got = double(__bfloat162float(ha[size_t(r)]));
                num += (got - ref) * (got - ref);
                den += ref * ref;
            }
            const double rel = std::sqrt(num / std::max(den, 1e-18));
            check(rel < 5e-3, std::string(sp.name) + ": expert_matvec matches CPU dequantize_host + rot128", rel);
        }
    }
    const cudaError_t e = cudaDeviceSynchronize();
    check(e == cudaSuccess, std::string("CUDA: ") + cudaGetErrorString(e));
    for (void * p : allocs) cudaFree(p);
    std::printf("TQT_FORMAT %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
