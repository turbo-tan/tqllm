// Quantised hyper-connection mixers in decode blocks, 1 to 64 rows at hidden sizes 2048 (Qwen4-35B) and 2560, byte for byte:
// - down and inject of two tensors in one launch, and up + mix in one launch, give the bits of the separate launches;
// - rows merged in the file give each row the same bits at every width;
// - a row range of the merged matrix (the prefill's down / inject) gives the bits of that tensor loaded on its own.
// TIME lines: separate -> joined launches.
#include "device_caps.hpp"
#include "gguf.hpp"
#include "models/qwen/qwen4exp/qwen4exp_kernels.cuh"
#include "quant_kernels.cuh"
#include "vision/vision_kernels.cuh"
#include "volta_gemv.hpp"
#include "weight_format.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tqllm;
namespace {
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template <class T> struct Dev {
    T * p = nullptr; size_t n;
    explicit Dev(size_t n_) : n(n_) { ck(cudaMalloc(&p, n * sizeof(T))); ck(cudaMemset(p, 0x7B, n * sizeof(T))); }
    explicit Dev(const std::vector<T> & v) : Dev(v.size()) { ck(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev &) = delete;
    std::vector<T> get() const { std::vector<T> v(n); ck(cudaDeviceSynchronize()); ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
};
constexpr int S = 4, LR = 256;
int H = 2048, W = H * S;  // main also sets 2560
int fails = 0;
template <class T> void same(const Dev<T> & a, const Dev<T> & b, const std::string & what) {
    const auto x = a.get(), y = b.get(); size_t bad = 0;
    for (size_t i = 0; i < x.size(); ++i) bad += std::memcmp(&x[i], &y[i], sizeof(T)) != 0;
    if (x.size() != y.size() || bad) { ++fails; std::printf("FAIL %s: %zu of %zu values differ\n", what.c_str(), bad, x.size()); }
}
struct Matrix {
    std::vector<std::unique_ptr<Dev<char>>> mem; Mat m;
    Matrix(uint32_t type, const char * raw, size_t bytes, int rows, int cols, bool tile) {
        Upload up = [&](const void * d, size_t n) { const char * c = static_cast<const char *>(d); mem.push_back(std::make_unique<Dev<char>>(std::vector<char>(c, c + n))); return static_cast<const void *>(mem.back()->p); };
        m = weight_format(type)->load(std::vector<char>(raw, raw + bytes), rows, cols, up, nullptr);
        if (tile) tile_dense(m);
    }
};
std::vector<char> weights(uint32_t type, int rows, int cols, std::mt19937 & rng) {
    const size_t block = type == GGML_Q8_0 ? 34 : 210, at = type == GGML_Q8_0 ? 0 : 208;
    std::vector<char> b(size_t(rows) * size_t(cols / (type == GGML_Q8_0 ? 32 : 256)) * block);
    for (char & c : b) c = char(rng());
    for (size_t i = 0; i < b.size(); i += block) { const __half d = __float2half((type == GGML_Q8_0 ? 2e-4f : 6e-6f) * float(1 + rng() % 9)); std::memcpy(b.data() + i + at, &d, 2); }
    return b;
}
const std::vector<int> kWidths{1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 24, 32, 64};
double time_us(const std::function<void()> & f) {
    f(); ck(cudaDeviceSynchronize()); double best = 1e30;
    for (int r = 0; r < 5; ++r) {
        const auto t0 = std::chrono::steady_clock::now(); for (int i = 0; i < 100; ++i) f(); ck(cudaDeviceSynchronize());
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 100);
    }
    return best;
}
void project(const Mat & m, const __half * x, float * y, int n) {  // as Checkpoint::project below 65 rows
    if (n == 1 && m.cols <= 8192 && m.fmt->name() == std::string("I8H") && has_mma_m16n8() && device_caps().cc < 120)
        tqllm_cuda::i8h_fast_matvec_1col_f32(static_cast<const int8_t *>(m.p), static_cast<const __half *>(m.aux), x, y, m.rows, m.cols, nullptr);
    else for (int b = 0; b < n; b += m.fmt->max_exact_cols())
        m.fmt->matvec_f32(m, x + size_t(b) * m.cols, y + size_t(b) * m.rows, std::min(n - b, m.fmt->max_exact_cols()), nullptr);
}
const uint8_t * u8(const void * p) { return static_cast<const uint8_t *>(p); }
// Two tensors in the file (Q6_K or Q8_0): the joined launches of mix_device against the separate ones, both from the
// normalized rows on.
void stacked(uint32_t type, const char * name, std::mt19937 & rng, const std::vector<float> & rows) {
    const auto raw = weights(type, LR + S, W, rng), rawu = weights(type, W, LR, rng); const size_t row = raw.size() / size_t(LR + S);
    const bool k6 = type == GGML_Q6_K;
    const Matrix down(type, raw.data(), row * LR, LR, W, k6), inj(type, raw.data() + row * LR, row * S, S, W, false),
        whole(type, raw.data(), raw.size(), LR + S, W, false), up(type, rawu.data(), rawu.size(), W, LR, k6);
    auto pad = raw; pad.resize(row * 272, 0); const Matrix tiled(type, pad.data(), pad.size(), 272, W, true);
    const Mat rd = whole.m.fmt->row_range(whole.m, 0, LR), ri = whole.m.fmt->row_range(whole.m, LR, S);
    {   // the prefill's FP16 copies
        Dev<__half> a(size_t(LR) * W), b(a.n), c(size_t(S) * W), d(c.n);
        down.m.fmt->dequant_h(down.m, a.p, nullptr); rd.fmt->dequant_h(rd, b.p, nullptr); same(a, b, std::string(name) + " down rows, FP16 copy");
        inj.m.fmt->dequant_h(inj.m, c.p, nullptr); ri.fmt->dequant_h(ri, d.p, nullptr); same(c, d, std::string(name) + " inject rows, FP16 copy");
    }
    for (const int n : kWidths) {
        const std::string tag = std::string(name) + " n " + std::to_string(n) + ": ";
        const Dev<float> x(std::vector<float>(rows.begin(), rows.begin() + int64_t(n) * W));
        Dev<__half> xa(x.n), xb(x.n), la(size_t(n) * LR), lb(la.n), ma(size_t(n) * H), mb(ma.n); Dev<__nv_bfloat16> bf(la.n);
        Dev<float> yd(la.n), ya(size_t(n) * S), yb(ya.n), both(size_t(n) * (LR + S)), padded(size_t(n) * 272), ga(x.n), gb(x.n), a(ma.n), b(ma.n);
        const auto old_down = [&] {
            tqllm_cuda::vis_f32_to_h(x.p, xa.p, int64_t(x.n), nullptr); project(down.m, xa.p, yd.p, n);
            tqllm_cuda::hc_low_silu_bf16(yd.p, bf.p, int(yd.n), S, nullptr);
            tqllm_cuda::vis_f32_to_h(x.p, xa.p, int64_t(x.n), nullptr); project(inj.m, xa.p, ya.p, n);
        };
        const auto old_up = [&] {
            tqllm_cuda::vis_f32_to_h(yd.p, la.p, int64_t(yd.n), nullptr); project(up.m, la.p, ga.p, n);
            tqllm_cuda::hc_mix(x.p, ga.p, a.p, H, S, n, nullptr); tqllm_cuda::vis_f32_to_h(a.p, ma.p, int64_t(a.n), nullptr);
        };
        const auto new_down = [&](const Mat & m, Dev<float> & y) {
            tqllm_cuda::vis_f32_to_h(x.p, xb.p, int64_t(x.n), nullptr); project(m, xb.p, y.p, n);
            tqllm_cuda::hc_low_split_h(y.p, m.rows, LR, S, lb.p, yb.p, n, nullptr);
        };
        const auto new_up = [&] {
            if (!k6 && has_mma_m16n8())
                tqllm_cuda::i8h_mma_hc_up_mix(static_cast<const int8_t *>(up.m.p), static_cast<const __half *>(up.m.aux), lb.p, x.p, nullptr, nullptr, b.p, mb.p, H, n, nullptr);
            else if (k6 && has_mma_m16n8())
                tqllm_cuda::k6_mma_hc_up_mix(u8(up.m.p), u8(up.m.aux), up.m.fmt->name() == std::string("K6T"), lb.p, x.p, b.p, mb.p, H, n, nullptr);
            else {
                project(up.m, lb.p, gb.p, n); tqllm_cuda::hc_mix(x.p, gb.p, b.p, H, S, n, nullptr, mb.p);
            }
        };
        old_down(); old_up();
        // Checkpoint::joins_exact leaves this one case on the separate launches
        const bool joins = n > 1 || type != GGML_Q8_0 || !has_mma_m16n8() || device_caps().cc >= 120;
        if (joins) {
            if (tiled.m.fmt->u4h_id() == 7 && has_mma_m16n8()) { new_down(tiled.m, padded); same(la, lb, tag + "padded and tiled, low rank"); same(ya, yb, tag + "padded and tiled, inject"); }
            new_down(whole.m, both); same(la, lb, tag + "one launch, low rank"); same(ya, yb, tag + "one launch, inject");
            new_up(); same(a, b, tag + "mixed"); same(ma, mb, tag + "mixed, FP16");
            if (!k6 && has_mma_m16n8()) {  // Q8_0 up beside down rows merged in the file: with the norm's row scales, against up + hc_mix_rs
                std::mt19937 g{unsigned(n)}; std::uniform_real_distribution<float> u(0.5f, 1.5f);
                std::vector<float> vr(size_t(n) * S), vg(static_cast<size_t>(W)); for (float & v : vr) v = u(g); for (float & v : vg) v = u(g);
                const Dev<float> rs(vr), gamma(vg);
                tqllm_cuda::hc_mix_rs(x.p, rs.p, gamma.p, ga.p, a.p, H, S, n, nullptr, ma.p);
                tqllm_cuda::i8h_mma_hc_up_mix(static_cast<const int8_t *>(up.m.p), static_cast<const __half *>(up.m.aux), lb.p, x.p, rs.p, gamma.p, b.p, mb.p, H, n, nullptr);
                same(a, b, tag + "mixed with row scales"); same(ma, mb, tag + "mixed with row scales, FP16");
            }
        }
        Dev<float> zd(yd.n), zi(ya.n), sd(yd.n), si(ya.n);
        project(down.m, xa.p, sd.p, n); project(inj.m, xa.p, si.p, n); project(rd, xa.p, zd.p, n); project(ri, xa.p, zi.p, n);
        same(sd, zd, tag + "down rows of the merged matrix"); same(si, zi, tag + "inject rows of the merged matrix");
        if (joins && (n == 2 || n == 5 || n == 8)) {
            std::printf("TIME %s n %d us: down + inject %.2f -> %.2f", name, n, time_us(old_down), time_us([&] { new_down(whole.m, both); }));
            if (k6) std::printf(" (tiled %.2f)", time_us([&] { new_down(tiled.m, padded); }));
            std::printf(", up + mix %.2f -> %.2f", time_us(old_up), time_us(new_up));
            if (k6 && has_mma_m16n8()) {  // what the second sum costs
                const Dev<float> one(std::vector<float>(size_t(n) * S, 1.f)), gamma(std::vector<float>(size_t(W), 1.f));
                std::printf(" (one sum %.2f)", time_us([&] { tqllm_cuda::k6_mma_hc_up_mix_rs(u8(up.m.p), u8(up.m.aux), up.m.fmt->name() == std::string("K6T"), lb.p, x.p, one.p, gamma.p, b.p, mb.p, H, n, nullptr); }));
            }
            std::printf("\n");
        }
    }
}
// Merged in the file (UD-IQ4_XS: Q8_0 rows, Q6_K up): norm, split and up + mix of mix_device_qdi with --exact on give every row the
// same bits at every width.
void merged(std::mt19937 & rng, const std::vector<float> & rows) {
    const auto raw = weights(GGML_Q8_0, LR + S, W, rng), rawu = weights(GGML_Q6_K, W, LR, rng);
    const Matrix whole(GGML_Q8_0, raw.data(), raw.size(), LR + S, W, false), up(GGML_Q6_K, rawu.data(), rawu.size(), W, LR, true);
    std::normal_distribution<float> nd; std::vector<float> hg(static_cast<size_t>(W)); for (float & v : hg) v = 1.f + 0.2f * nd(rng);
    const Dev<float> x(std::vector<float>(rows.begin(), rows.begin() + int64_t(64) * W)), gamma(hg);
    const auto run = [&](int first, int n, float * mixed, __half * mixed_h, float * inject) {
        Dev<__half> xh(size_t(n) * W), low(size_t(n) * LR); Dev<float> rs(size_t(n) * S), logits(size_t(n) * W);
        const float * xs = x.p + size_t(first) * W;
        const auto * w = static_cast<const int8_t *>(whole.m.p); const auto * sc = static_cast<const __half *>(whole.m.aux);
        tqllm_cuda::hc_norm_rs_h(xs, gamma.p, rs.p, xh.p, H, S, n, 1e-6f, nullptr);
        if (has_mma_m16n8()) {
            tqllm_cuda::i8h_matvec_fast_split(w, sc, xh.p, low.p, inject, LR, S, W, n, nullptr);
            tqllm_cuda::k6_mma_hc_up_mix_rs(u8(up.m.p), u8(up.m.aux), up.m.fmt->name() == std::string("K6T"), low.p, xs, rs.p, gamma.p, mixed, mixed_h, H, n, nullptr);
        } else {
            tqllm_cuda::volta::kq_i8h_split(w, sc, xh.p, low.p, inject, LR, S, W, n, nullptr);
            if (!tqllm_cuda::volta::kq_k6_hc_up_mix_rs(u8(up.m.p), up.m.aux, low.p, xs, rs.p, gamma.p, mixed, mixed_h, H, n, nullptr)) throw std::runtime_error("no sm_70 up + mix");
        }
        ck(cudaDeviceSynchronize());
    };
    Dev<float> a(size_t(64) * H), ia(size_t(64) * S); Dev<__half> ah(a.n);
    for (int c = 0; c < 64; ++c) run(c, 1, a.p + size_t(c) * H, ah.p + size_t(c) * H, ia.p + size_t(c) * S);
    const auto va = a.get(), vi = ia.get(); const auto vh = ah.get();
    for (const int n : kWidths) {
        Dev<float> b(size_t(n) * H), ib(size_t(n) * S); Dev<__half> bh(b.n); run(0, n, b.p, bh.p, ib.p);
        const std::string tag = "merged in the file, " + std::to_string(n) + " rows against one at a time: ";
        same(Dev<float>(std::vector<float>(va.begin(), va.begin() + long(b.n))), b, tag + "mixed");
        same(Dev<__half>(std::vector<__half>(vh.begin(), vh.begin() + long(b.n))), bh, tag + "mixed, FP16");
        same(Dev<float>(std::vector<float>(vi.begin(), vi.begin() + long(ib.n))), ib, tag + "inject");
    }
}
}  // namespace

// The norm's FP16 image is the conversion of its rows, with and without the BF16 one, alone and behind the combine.
static void norm_image(const std::vector<float> & rows) {
    for (const int n : kWidths) {
        const size_t N = size_t(n) * W; const std::string tag = std::to_string(n) + " rows: ";
        const Dev<float> x(std::vector<float>(rows.begin(), rows.begin() + long(N))), gamma(std::vector<float>(rows.begin() + 99, rows.begin() + 99 + W)),
            block(std::vector<float>(rows.begin() + 7, rows.begin() + 7 + n * H)), inject(std::vector<float>(rows.begin() + 3, rows.begin() + 3 + n * S));
        Dev<float> a(N), b(N), ca(N), cb(N); Dev<__nv_bfloat16> bf(N); Dev<__half> want(N), got(N);
        tqllm_cuda::hc_norm_bf16(x.p, gamma.p, a.p, bf.p, H, S, n, 1e-6f, nullptr); tqllm_cuda::vis_f32_to_h(a.p, want.p, int64_t(N), nullptr);
        tqllm_cuda::hc_norm_bf16(x.p, gamma.p, b.p, nullptr, H, S, n, 1e-6f, nullptr, got.p); same(a, b, tag + "norm"); same(want, got, tag + "norm, FP16");
        tqllm_cuda::hc_combine_norm_bf16(x.p, block.p, inject.p, gamma.p, ca.p, a.p, bf.p, H, S, n, 1e-6f, nullptr); tqllm_cuda::vis_f32_to_h(a.p, want.p, int64_t(N), nullptr);
        tqllm_cuda::hc_combine_norm_bf16(x.p, block.p, inject.p, gamma.p, cb.p, b.p, nullptr, H, S, n, 1e-6f, nullptr, got.p);
        same(ca, cb, tag + "combine"); same(a, b, tag + "combine + norm"); same(want, got, tag + "combine + norm, FP16");
    }
}

int main() {
    std::mt19937 rng(39); std::normal_distribution<float> nd;
    std::printf("mixer_rows on sm_%d\n", device_caps().cc);
    for (const int hidden : {2048, 2560}) {
        H = hidden; W = H * S; std::printf("hidden size %d\n", H);
        std::vector<float> x(size_t(64) * W); for (auto & v : x) v = nd(rng);
        stacked(GGML_Q6_K, "Q6_K", rng, x); stacked(GGML_Q8_0, "Q8_0", rng, x); merged(rng, x); norm_image(x);
    }
    std::printf("MIXER_ROWS %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
