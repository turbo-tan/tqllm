// Volta (sm < 80) decode matvec (volta_gemv.hpp) against a CPU reference, through the formats' own loaders and launchers:
// Q4_K, Q5_K, Q6_K, Q8_0 (-> I8H), TQ4, TQ3, U4H and K3 (made from I8H). The reference is the weights (host GGUF dequant,
// or the format's FP16 dequant_h for the layouts without one) times the FP16 activations, within the FP16 rounding of the
// weights the kernel forms. Columns of a several-column launch must equal one-column launches bit for bit.
// On a GPU with the m16n8 tensor-core shapes these kernels are never dispatched: skipped (77).
// `test-volta-gemv bench`: weight bandwidth of the decode shapes of Qwen3.5-9B / Qwen3.8-27B.
// Builds on the tree before the Volta kernels too (no volta_gemv.hpp there): it then runs the formats' MMA kernels, which trap
// on Volta - the failing-first run of this test.
#if __has_include("formats/weight/volta_gemv.hpp")
#define VOLTA_API 1
#include "device_caps.hpp"
#include "formats/weight/volta_gemv.hpp"
#include "prefill_path.hpp"
#else
#define VOLTA_API 0
#endif
#include "formats/weight/dequant.hpp"
#include "formats/weight/quant_kernels.cuh"
#include "formats/weight/weight_format.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
std::mt19937 rng(1234);
std::vector<void *> allocs;
void * dmalloc(size_t n) { void * p = nullptr; if (cudaMalloc(&p, n) != cudaSuccess) { std::puts("FAIL: cudaMalloc"); std::exit(1); } allocs.push_back(p); return p; }
const void * upload(const void * h, size_t n) { void * p = dmalloc(n); cudaMemcpy(p, h, n, cudaMemcpyHostToDevice); return p; }
uint16_t hbits(float f) { const __half h = __float2half(f); uint16_t b; std::memcpy(&b, &h, 2); return b; }
float hval(uint16_t b) { __half h; std::memcpy(&h, &b, 2); return __half2float(h); }

struct Check {
    std::string name;
    bool ok = true;
    double worst = 0;  // largest error / allowed
};

// y [n][ld] (float or bf16 bits) vs W [rows][k] x [n][k]; tol relative to sum |w x|
template <class T>
void compare(Check & ck, const std::vector<float> & W, const std::vector<__half> & x, const std::vector<T> & y, int rows, int k, int n,
             int ld, double tol, const std::vector<uint32_t> * rid) {
    std::vector<double> xd(static_cast<size_t>(k));
    for (int c = 0; c < n; ++c) {
        for (int e = 0; e < k; ++e) xd[e] = __half2float(x[size_t(c) * k + e]);
        for (int r = 0; r < rows; ++r) {
            const float * w = W.data() + size_t(rid ? (*rid)[r] : r) * k;
            double ref = 0, mag = 0, refp = 0, magp = 0;
            for (int e = 0; e < k; ++e) {
                ref += double(w[e]) * xd[e], mag += std::fabs(double(w[e]) * xd[e]);
                const double xe = __half2float(x[size_t(c) * k + e]);
                refp += double(w[e]) * xe, magp += std::fabs(double(w[e]) * xe);
            }
            double got;
            if constexpr (std::is_same_v<T, float>) got = y[size_t(c) * ld + r];
            else got = __bfloat162float(y[size_t(c) * ld + r]);
            const double out_round = std::is_same_v<T, float> ? 0.0 : std::fabs(ref) / 128.0;
            const double allow = tol * mag + out_round + 1e-6, allowp = 2e-3 * magp + out_round + 1e-6;
            const double e1 = std::fabs(got - ref) / allow, e2 = std::fabs(got - refp) / allowp;
            ck.worst = std::max(ck.worst, std::max(e1, e2));
            if ((e1 > 1 || e2 > 1 || !std::isfinite(got)) && ck.ok) {
                std::printf("FAIL %s: row %d col %d got %.7g ref %.7g / %.7g, sum|wx| %.4g\n", ck.name.c_str(), r, c, got, ref,
                            refp, mag);
                ck.ok = false;
            }
        }
    }
}

std::vector<__half> make_x(int n, int k) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<__half> x(size_t(n) * k);
    for (auto & v : x) v = __float2half(nd(rng));
    for (int c = 0; c < n; ++c) {  // per column: one zero block, one tiny block (pre-scaled path), one outlier
        for (int i = 0; i < 32; ++i) x[size_t(c) * k + 32 + i] = __float2half(0.f);
        for (int i = 0; i < 32; ++i) x[size_t(c) * k + 64 + i] = __float2half(nd(rng) * 1e-4f);
        x[size_t(c) * k + 100 + c] = __float2half(40.f);
    }
    return x;
}

std::vector<uint8_t> raw_blocks(uint32_t type, int64_t nblk) {
    if (type == 30 || type == 1) {  // dense: one element per block
        std::normal_distribution<float> nd(0.f, 0.05f);
        std::vector<uint8_t> r(size_t(nblk) * 2);
        for (int64_t i = 0; i < nblk; ++i) {
            const float v = nd(rng);
            uint16_t b;
            if (type == 1) b = hbits(v);
            else { uint32_t u; std::memcpy(&u, &v, 4); b = uint16_t(u >> 16); }
            std::memcpy(&r[size_t(i) * 2], &b, 2);
        }
        return r;
    }
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> sc(0.002f, 0.02f);
    const int bs = type == 12 ? 144 : type == 13 ? 176 : type == 14 ? 210 : type == 8 ? 34 : type == 300 ? 66 : 50;
    std::vector<uint8_t> r(size_t(nblk) * bs);
    for (auto & b : r) b = uint8_t(byte(rng));
    for (int64_t b = 0; b < nblk; ++b) {
        uint8_t * p = r.data() + b * bs;
        auto set = [&](int off, float v) { const uint16_t h = hbits(v); std::memcpy(p + off, &h, 2); };
        if (type == 12 || type == 13) set(0, sc(rng)), set(2, sc(rng));
        else if (type == 14) set(208, sc(rng) / 8);
        else if (type == 8) set(0, sc(rng) / 8);
        else set(0, sc(rng) / 16);  // TQ4 / TQ3 scale per 128
    }
    return r;
}

std::vector<float> to_float(const __half * d, size_t n) {
    std::vector<__half> h(n);
    cudaMemcpy(h.data(), d, n * 2, cudaMemcpyDeviceToHost);
    std::vector<float> f(n);
    for (size_t i = 0; i < n; ++i) f[i] = __half2float(h[i]);
    return f;
}

// all column counts through `run(n, y_float, y_bf16, ldy)`; bit identity of each column vs a 1-column launch
template <class Run>
void sweep(Check & ck, const std::vector<float> & W, const std::vector<__half> & x, const __half * dx, int rows, int k, double tol, Run && run,
           const std::vector<uint32_t> * rid = nullptr) {
    const int nmax = 11, ld = rows + 5;
    float * yf = static_cast<float *>(dmalloc(size_t(nmax) * ld * 4));
    __nv_bfloat16 * yb = static_cast<__nv_bfloat16 *>(dmalloc(size_t(nmax) * ld * 2));
    std::vector<float> one(size_t(nmax) * rows);
    for (int c = 0; c < nmax; ++c) {
        run(dx + size_t(c) * k, 1, yf, yb, 0);
        cudaMemcpy(&one[size_t(c) * rows], yf, size_t(rows) * 4, cudaMemcpyDeviceToHost);
    }
    for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 11}) {
        for (int ldy : {0, ld}) {
            cudaMemset(yf, 0xff, size_t(nmax) * ld * 4);
            cudaMemset(yb, 0xff, size_t(nmax) * ld * 2);
            run(dx, n, yf, yb, ldy);
            if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("FAIL %s: CUDA error %s\n", ck.name.c_str(), cudaGetErrorString(cudaGetLastError())); ck.ok = false; return; }
            const int l = ldy ? ldy : rows;
            std::vector<float> hf(size_t(n) * l);
            std::vector<__nv_bfloat16> hb(size_t(n) * l);
            cudaMemcpy(hf.data(), yf, hf.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hb.data(), yb, hb.size() * 2, cudaMemcpyDeviceToHost);
            for (int c = 0; c < n; ++c)
                if (std::memcmp(&hf[size_t(c) * l], &one[size_t(c) * rows], size_t(rows) * 4) && ck.ok) {
                    std::printf("FAIL %s: column %d of a %d-column launch differs from its one-column launch\n", ck.name.c_str(), c, n);
                    ck.ok = false;
                }
            if (n == 11 || n == 3) {  // the full reference is slow on the host: two widths
                compare(ck, W, x, hf, rows, k, n, l, tol, rid);
                compare(ck, W, x, hb, rows, k, n, l, tol, rid);
            }
        }
    }
}

// a GGUF type through weight_format(type)->load and the format's matvec / matvec_f32 / matvec_ld
void test_format(uint32_t type, const char * name, int rows, int k, bool host_ref) {
    Check ck{std::string(name) + " " + std::to_string(rows) + "x" + std::to_string(k)};
    const int bw = type == 300 || type == 301 ? 128 : type == 8 ? 32 : type == 30 || type == 1 ? 1 : 256;
    const auto rawu = raw_blocks(type, int64_t(rows) * k / bw);
    const std::vector<char> raw(rawu.begin(), rawu.end());
    const tqllm::WeightFormat * f = tqllm::weight_format(type);
    const tqllm::Mat m = f->load(raw, rows, k, [](const void * h, size_t n) { return upload(h, n); }, nullptr);
    std::vector<float> W(size_t(rows) * k);
    if (host_ref) tqllm::dequantize_host(type, raw.data(), W.data(), int64_t(rows) * k);
    else {
        __half * d = static_cast<__half *>(dmalloc(size_t(rows) * k * 2));
        m.fmt->dequant_h(m, d, nullptr);
        W = to_float(d, size_t(rows) * k);
    }
    const auto x = make_x(11, k);
    const __half * dx = static_cast<const __half *>(upload(x.data(), x.size() * 2));
    // FP16 weights (as the sm_80 kernels round them) times FP16 activations, FP32 sums
    sweep(ck, W, x, dx, rows, k, 2e-3, [&](const __half * xx, int n, float * yf, __nv_bfloat16 * yb, int ldy) {
        if (ldy) m.fmt->matvec_ld(m, xx, yb, n, ldy, nullptr);
        else m.fmt->matvec(m, xx, yb, n, nullptr);
#if VOLTA_API
        if (ldy) {  // float output with a stride: only through the SIMT entry points
            if (type == 30 || type == 1) tqllm_cuda::fp_matvec(type == 30, m.p, xx, yf, true, rows, k, n, nullptr, ldy);
            else if (type == 300 || type == 301) tqllm_cuda::volta::tq_gemv(type == 300 ? 4 : 3, static_cast<const uint8_t *>(m.p), static_cast<const __half *>(m.aux), xx, yf, rows, k, n, nullptr, ldy);
            else tqllm_cuda::volta::kq_gemv(m.fmt->u4h_id(), static_cast<const uint8_t *>(m.p), m.aux, xx, yf, rows, k, n, nullptr, ldy);
            return;
        }
#endif
        m.fmt->matvec_f32(m, xx, yf, n, nullptr);
    });
    std::printf("%s %s (worst error / allowed %.3f)\n", ck.ok ? "ok  " : "FAIL", ck.name.c_str(), ck.worst);
    if (!ck.ok) std::exit(1);
}

// U4H and K3 (the screened LM head's first pass) built from an I8H matrix on the device; plain and row-subset (rid) launches
void test_head_formats(int rows, int k) {
    const auto rawu = raw_blocks(8, int64_t(rows) * k / 32);
    const std::vector<char> raw(rawu.begin(), rawu.end());
    const tqllm::Mat m8 = tqllm::weight_format(8)->load(raw, rows, k, [](const void * h, size_t n) { return upload(h, n); }, nullptr);
    const auto * w8 = static_cast<const int8_t *>(m8.p);
    const auto * s8 = static_cast<const __half *>(m8.aux);
    const int64_t n = int64_t(rows) * k;
    auto * w4 = static_cast<uint8_t *>(dmalloc(size_t(n) / 2));
    auto * sm = static_cast<__half2 *>(dmalloc(size_t(n) / 32 * 4));
    auto * w3 = static_cast<uint8_t *>(dmalloc(size_t(n) / 32 * 12));
    auto * kr = static_cast<uint8_t *>(dmalloc(size_t(n) / 256 * 20));
    tqllm_cuda::u4h_from_i8h(w8, s8, w4, sm, n, nullptr);
    tqllm_cuda::k3_from_i8h(w8, s8, w3, kr, n, nullptr);
    __half * d = static_cast<__half *>(dmalloc(size_t(n) * 2));
    const auto x = make_x(11, k);
    const __half * dx = static_cast<const __half *>(upload(x.data(), x.size() * 2));
    std::vector<uint32_t> rid(size_t(rows) / 2);
    for (size_t i = 0; i < rid.size(); ++i) rid[i] = uint32_t((i * 7919) % size_t(rows));
    const auto * drid = static_cast<const uint32_t *>(upload(rid.data(), rid.size() * 4));
    for (int fmt : {0, 2}) {
        if (fmt == 0) tqllm_cuda::u4h_dequant_h(w4, sm, d, rows, k, nullptr);
        else tqllm_cuda::k3_dequant_h(w3, kr, d, rows, k, nullptr);
        const auto W = to_float(d, size_t(n));
        const uint8_t * w = fmt == 0 ? w4 : w3;
        const void * aux = fmt == 0 ? static_cast<const void *>(sm) : kr;
        for (bool sub : {false, true}) {
            Check ck{std::string(fmt == 0 ? "U4H" : "K3") + (sub ? " rows-subset " : " ") + std::to_string(rows) + "x" + std::to_string(k)};
            const int r = sub ? int(rid.size()) : rows;
            sweep(ck, W, x, dx, r, k, 2e-3, [&](const __half * xx, int nc, float * yf, __nv_bfloat16 * yb, int ldy) {
                if (sub && fmt == 0) tqllm_cuda::u4h_matvec_ids(w, sm, drid, xx, yf, r, k, nc, nullptr);
                else if (sub) tqllm_cuda::k3_matvec_ids(w, kr, drid, xx, yf, r, k, nc, nullptr);
                else if (fmt == 0) tqllm_cuda::u4h_matvec(w, sm, xx, yf, r, k, nc, nullptr);
                else tqllm_cuda::k3_matvec(w, kr, xx, yf, r, k, nc, nullptr);
#if VOLTA_API
                if (ldy) tqllm_cuda::volta::kq_gemv(fmt, w, aux, xx, yf, r, k, nc, nullptr, ldy, sub ? drid : nullptr);
                tqllm_cuda::volta::kq_gemv(fmt, w, aux, xx, yb, r, k, nc, nullptr, ldy, sub ? drid : nullptr);
#else
                (void)aux, (void)yb;
#endif
            }, sub ? &rid : nullptr);
            std::printf("%s %s (worst error / allowed %.3f)\n", ck.ok ? "ok  " : "FAIL", ck.name.c_str(), ck.worst);
            if (!ck.ok) std::exit(1);
        }
    }
}

void bench() {
    struct B { uint32_t type; const char * what; int rows, k; };
    const B bs[] = {{12, "9B ffn_gate Q4_K", 12288, 4096}, {14, "9B ffn_down Q6_K", 4096, 12288}, {12, "9B attn_k Q4_K", 1024, 4096},
                    {13, "9B attn_qkv Q5_K", 8192, 4096},  {8, "head I8H (Q8_0)", 248320, 4096},  {300, "27B ffn_up TQ4", 17408, 5120},
                    {301, "27B ffn_up TQ3", 17408, 5120},  {301, "27B ffn_down TQ3", 5120, 17408}, {300, "27B attn_k TQ4", 1024, 5120},
                    {8, "27B head I8H", 248320, 5120}, {30, "BF16 dense", 12288, 4096}};
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (const auto & b : bs) {
        const int bw = b.type == 300 || b.type == 301 ? 128 : b.type == 8 ? 32 : b.type == 30 ? 1 : 256;
        const auto rawu = raw_blocks(b.type, int64_t(b.rows) * b.k / bw);
        const std::vector<char> raw(rawu.begin(), rawu.end());
        size_t bytes = 0;
        const tqllm::Mat m = tqllm::weight_format(b.type)->load(raw, b.rows, b.k, [&](const void * h, size_t n) { bytes += n; return upload(h, n); }, nullptr);
        const auto x = make_x(8, b.k);
        const __half * dx = static_cast<const __half *>(upload(x.data(), x.size() * 2));
        float * y = static_cast<float *>(dmalloc(size_t(8) * b.rows * 4));
        for (int n : {1, 2, 4, 8}) {
            for (int i = 0; i < 3; ++i) m.fmt->matvec_f32(m, dx, y, n, nullptr);
            const int reps = 20;
            cudaEventRecord(e0);
            for (int i = 0; i < reps; ++i) m.fmt->matvec_f32(m, dx, y, n, nullptr);
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
            std::printf("%-20s %6d x %5d  %d col  %7.1f us  %6.1f GB/s\n", b.what, b.rows, b.k, n, 1000.f * ms / reps, double(bytes) * reps / (ms * 1e6));
        }
        for (void * p : allocs) cudaFree(p);
        allocs.clear();
    }
}
#if VOLTA_API
// 24 rows: an --np block; above 16 the kernels returned without writing their output
void test_volta_i8h_fused_parity(int nc) {
    const int k = 512, lr = 256, st = 4, rows = 512;
    const auto rg = raw_blocks(8, int64_t(rows) * k / 32);
    const auto ru = raw_blocks(8, int64_t(rows) * k / 32);
    const std::vector<char> cg(rg.begin(), rg.end()), cu(ru.begin(), ru.end());
    const tqllm::WeightFormat * f = tqllm::weight_format(8);
    const tqllm::Mat mg = f->load(cg, rows, k, [](const void * h, size_t n) { return upload(h, n); }, nullptr);
    const tqllm::Mat mu = f->load(cu, rows, k, [](const void * h, size_t n) { return upload(h, n); }, nullptr);
    const auto x = make_x(nc, k);
    const __half * dx = static_cast<const __half *>(upload(x.data(), x.size() * 2));
    float * dy = static_cast<float *>(dmalloc(size_t(nc) * rows * 4));
    __half * dyh = static_cast<__half *>(dmalloc(size_t(nc) * rows * 2));
    __half * dlow = static_cast<__half *>(dmalloc(size_t(nc) * lr * 2));
    float * dinj = static_cast<float *>(dmalloc(size_t(nc) * st * 4));
    std::vector<float> y1(size_t(nc) * rows), yn(size_t(nc) * rows), i1(size_t(nc) * st), in(size_t(nc) * st);
    std::vector<__half> h1(size_t(nc) * rows), hn(size_t(nc) * rows), l1(size_t(nc) * lr), ln(size_t(nc) * lr);
    for (int c = 0; c < nc; ++c) {
        tqllm_cuda::volta::kq_i8h_swiglu(static_cast<const int8_t *>(mg.p), static_cast<const __half *>(mg.aux),
                                         static_cast<const int8_t *>(mu.p), static_cast<const __half *>(mu.aux),
                                         dx + size_t(c) * k, dy, dyh, rows, k, 1, nullptr);
        cudaMemcpy(&y1[size_t(c) * rows], dy, size_t(rows) * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(&h1[size_t(c) * rows], dyh, size_t(rows) * 2, cudaMemcpyDeviceToHost);
        tqllm_cuda::volta::kq_i8h_split(static_cast<const int8_t *>(mg.p), static_cast<const __half *>(mg.aux),
                                        dx + size_t(c) * k, dlow, dinj, lr, st, k, 1, nullptr);
        cudaMemcpy(&l1[size_t(c) * lr], dlow, size_t(lr) * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(&i1[size_t(c) * st], dinj, size_t(st) * 4, cudaMemcpyDeviceToHost);
    }
    tqllm_cuda::volta::kq_i8h_swiglu(static_cast<const int8_t *>(mg.p), static_cast<const __half *>(mg.aux),
                                     static_cast<const int8_t *>(mu.p), static_cast<const __half *>(mu.aux),
                                     dx, dy, dyh, rows, k, nc, nullptr);
    cudaMemcpy(yn.data(), dy, yn.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hn.data(), dyh, hn.size() * 2, cudaMemcpyDeviceToHost);
    tqllm_cuda::volta::kq_i8h_split(static_cast<const int8_t *>(mg.p), static_cast<const __half *>(mg.aux),
                                    dx, dlow, dinj, lr, st, k, nc, nullptr);
    cudaMemcpy(ln.data(), dlow, ln.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(in.data(), dinj, in.size() * 4, cudaMemcpyDeviceToHost);
    if (std::memcmp(y1.data(), yn.data(), y1.size() * 4) || std::memcmp(h1.data(), hn.data(), h1.size() * 2) ||
        std::memcmp(l1.data(), ln.data(), l1.size() * 2) || std::memcmp(i1.data(), in.data(), i1.size() * 4)) {
        std::puts("FAIL: volta kq_i8h 1-row vs batch parity");
        std::exit(1);
    }
    std::printf("ok   volta kq_i8h 1-row == %d-row parity\n", nc);
}
#endif
}  // namespace

int main(int argc, char ** argv) {
#if VOLTA_API
    {  // host routing rules (no GPU needed)
        using tqllm::device_caps_of;
        bool ok = !device_caps_of(70).mma_m16n8 && device_caps_of(70).dp4a && !device_caps_of(70).ldmatrix && !device_caps_of(75).mma_m16n8 &&
                  device_caps_of(75).ldmatrix && device_caps_of(80).mma_m16n8 && device_caps_of(86).mma_m16n8 && device_caps_of(120).mma_m16n8;
        // a format without a usable native GEMM never takes PrefillPath::native, calibrated or not
        tqllm::PrefillFormat f{8, 32, false};
        for (int n : {9, 64, 127, 128, 512, 2048}) {
            ok = ok && tqllm::prefill_path(n, f, true, false) != tqllm::PrefillPath::native && tqllm::prefill_path(n, f, false, false) != tqllm::PrefillPath::native;
            f.cross = 600, f.cross_native = true;
            ok = ok && tqllm::prefill_path(n, f, true, false) != tqllm::PrefillPath::native;
            f.cross = -1, f.cross_native = false;
        }
        ok = ok && tqllm::prefill_path(2048, f, true, false) == tqllm::PrefillPath::dequant;
        if (!ok) { std::puts("FAIL: device_caps_of / prefill_path routing"); return 1; }
    }
    if (tqllm::has_mma_m16n8()) {
        std::puts("volta gemv: SKIP (this GPU runs the m16n8 tensor-core kernels; the SIMT path is for sm < 80)");
        return 77;
    }
#endif
    if (argc > 1 && std::string(argv[1]) == "bench") { bench(); return 0; }
    test_format(12, "Q4_K", 300, 4096, true);
    test_format(12, "Q4_K", 2600, 1024, true);
    test_format(13, "Q5_K", 300, 2048, true);
    test_format(14, "Q6_K", 300, 2048, true);
    test_format(14, "Q6_K", 2600, 512, true);
    test_format(8, "Q8_0", 300, 2048, true);
    test_format(8, "Q8_0", 300, 2080, true);  // k not a multiple of 16 x 32: quad pairs with fewer blocks
    test_format(8, "Q8_0", 2048, 512, true);  // rows >= 1024: exercises Volta mma_k 1-col == nc-col
    test_format(300, "TQ4", 300, 2048, false);
    test_format(300, "TQ4", 2600, 512, false);
    test_format(301, "TQ3", 300, 2048, false);
    test_format(301, "TQ3", 2600, 512, false);
    test_format(30, "BF16", 300, 2048, true);
    test_format(1, "F16", 300, 1024, true);
    test_head_formats(600, 1024);
#if VOLTA_API
    for (const int nc : {6, 24}) test_volta_i8h_fused_parity(nc);
#endif
    if (cudaGetLastError() != cudaSuccess) { std::puts("FAIL: CUDA error"); return 1; }
    std::puts("volta gemv: PASS");
    return 0;
}
