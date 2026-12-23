// The shared QSA component (src/formats/kv/qsa_select.cuh, kv_qsa.cuh) at shapes other than Qwen4's, against a CPU
// reference in FP64: block ratio 4 and 8 (budget 2,048 positions: 512 and 256 blocks), 4 indexer heads x 128 with RoPE on
// 64 of them, through every select entry an engine calls (one query, a prefill batch, a decode block at a device position);
// then attention over the selected positions with 16 query heads per K/V head of dim 128 (Muse) and Qwen4's 12 x 256.
// Includes no model header: an engine needs nothing else.
#include "kv_qsa.cuh"
#include "qsa_rules.hpp"
#include "qsa_select.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

static void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template <class T> struct Device {
    T * p = nullptr;
    explicit Device(const std::vector<T> & v) { ck(cudaMalloc(&p, v.size() * sizeof(T))); ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    Device(const Device &) = delete;
    ~Device() { cudaFree(p); }
};
template <class T> static std::vector<T> host(const T * p, size_t n) {
    std::vector<T> v(n);
    ck(cudaDeviceSynchronize()); ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

static constexpr int kHeads = 4, kDim = 128, kRotary = 64, kBudget = 2048;
static constexpr float kEps = 1e-5f;

// RMS norm, per-dim weight, RoPE on the first kRotary dims (pairs d, d + kRotary / 2)
static std::vector<double> norm_rope(const double * x, const std::vector<float> & w, int position, double theta) {
    double ss = 0.;
    for (int d = 0; d < kDim; ++d) ss += x[d] * x[d];
    const double inv = 1. / std::sqrt(ss / kDim + kEps);
    std::vector<double> v(kDim), out(kDim);
    for (int d = 0; d < kDim; ++d) out[d] = v[d] = x[d] * inv * w[d];
    constexpr int half = kRotary / 2;
    for (int j = 0; j < half; ++j) {
        const double a = position / std::pow(theta, 2. * j / kRotary);
        out[j] = v[j] * std::cos(a) - v[j + half] * std::sin(a);
        out[j + half] = v[j + half] * std::cos(a) + v[j] * std::sin(a);
    }
    return out;
}

struct Case {
    int ratio, cells;
    double theta;
    std::vector<float> keys, queries, kw, qw;  // [cells][dim], [cells][heads][dim], [dim], [dim]
    std::vector<std::vector<double>> blocks;
};
static Case make_case(int ratio, int cells, double theta) {
    Case c{ratio, cells, theta, {}, {}, {}, {}, {}};
    std::mt19937 rng(17 + ratio);
    std::normal_distribution<float> g;
    c.keys.resize(size_t(cells) * kDim); c.queries.resize(size_t(cells) * kHeads * kDim); c.kw.resize(kDim); c.qw.resize(kDim);
    for (auto & v : c.keys) v = g(rng);
    for (auto & v : c.queries) v = g(rng);
    for (int d = 0; d < kDim; ++d) { c.kw[d] = 1.f + float(d % 11) / 20.f; c.qw[d] = 1.f + float(d % 7) / 10.f; }
    for (int b = 0; b < cells / ratio; ++b) {
        std::vector<double> mean(kDim, 0.);
        for (int r = 0; r < ratio; ++r) for (int d = 0; d < kDim; ++d) mean[d] += c.keys[(size_t(b) * ratio + r) * kDim + d] / double(ratio);
        c.blocks.push_back(norm_rope(mean.data(), c.kw, b * ratio, theta));
    }
    return c;
}
static std::vector<double> scores_at(const Case & c, int position) {
    std::vector<double> s((position + 1) / c.ratio, 0.);
    for (int h = 0; h < kHeads; ++h) {
        std::vector<double> x(kDim);
        for (int d = 0; d < kDim; ++d) x[d] = c.queries[(size_t(position) * kHeads + h) * kDim + d];
        const auto q = norm_rope(x.data(), c.qw, position, c.theta);
        for (size_t b = 0; b < s.size(); ++b) {
            double dot = 0.;
            for (int d = 0; d < kDim; ++d) dot += q[d] * c.blocks[b][d];
            s[b] += std::max(dot, 0.);
        }
    }
    return s;
}
// "" when positions / valid [width] are the query's incomplete block plus whole best-scoring blocks. The device scores are
// FP32 or split BF16, so blocks within `tol` of the cut may go either way.
static std::string wrong(const Case & c, int position, const int32_t * pos, const uint8_t * valid, int width) {
    const double tol = 0.02;
    const auto s = scores_at(c, position);
    const int tail = (position + 1) % c.ratio, want = std::min(position + 1, width);
    std::set<int> got;
    for (int i = 0; i < width; ++i) if (valid[i]) {
        if (pos[i] < 0 || pos[i] > position) return "a position after the query";
        if (!got.insert(pos[i]).second) return "a position twice";
    }
    if (int(got.size()) != want) return std::to_string(got.size()) + " positions, expected " + std::to_string(want);
    for (int p = position - tail + 1; p <= position; ++p) if (!got.count(p)) return "the incomplete block is missing";
    std::vector<int> taken(s.size(), 0);
    for (int p : got) if (p <= position - tail) ++taken[p / c.ratio];
    double low_full = INFINITY, high_left = -INFINITY; int partial = 0;
    for (size_t b = 0; b < s.size(); ++b) {
        if (taken[b]) low_full = std::min(low_full, s[b]); else high_left = std::max(high_left, s[b]);
        partial += taken[b] && taken[b] < c.ratio;
    }
    if (partial > 1) return "more than one cut block";
    if (high_left > low_full + tol) return "a block left out scores " + std::to_string(high_left) + ", one taken " + std::to_string(low_full);
    return "";
}

static void check_select(int ratio) {
    const int cells = 9001;
    const Case c = make_case(ratio, cells, 1e7);
    Device<float> keys(c.keys), queries(c.queries), kw(c.kw), qw(c.qw);
    auto indexer = [&](const float * weight) {
        auto ix = std::make_unique<tqllm_cuda::QsaIndexer>(cells + 64, ratio, kBudget, kHeads, kDim, kRotary, 1e7f, kEps);
        for (int at = 0; at < cells;) {  // a prefill chunk, decode-sized blocks, the rest
            const int n = std::min(cells - at, at == 0 ? 4099 : at < 4200 ? 3 : 1500);
            ix->append(keys.p + size_t(at) * kDim, n, weight, nullptr); at += n;
        }
        return ix;
    };
    const auto ix = indexer(kw.p);
    const int width = kBudget + ratio - 1;
    int rows = 0;
    auto expect = [&](const tqllm_cuda::QsaDeviceSelection & s, int first, int tokens, const char * what) {
        const auto pos = host(s.positions, size_t(tokens) * s.width); const auto valid = host(s.valid, size_t(tokens) * s.width);
        for (int t = 0; t < tokens; ++t, ++rows) {
            const std::string e = s.width != width ? "width " + std::to_string(s.width)
                                                   : wrong(c, first + t, pos.data() + size_t(t) * width, valid.data() + size_t(t) * width, width);
            if (!e.empty()) throw std::runtime_error(std::string(what) + ", ratio " + std::to_string(ratio) + ", query " + std::to_string(first + t) + ": " + e);
        }
    };
    auto q_at = [&](int p) { return queries.p + size_t(p) * kHeads * kDim; };
    tqllm_cuda::QsaBatchScratch scratch(128, cells + 64, ratio, kBudget);
    for (int p : {5, 2047, 2050, 8191, cells - 1}) expect(ix->select(q_at(p), qw.p, p, nullptr), p, 1, "select");
    for (int first : {0, 2040, cells - 100}) expect(ix->select_batch(q_at(first), qw.p, first, 100, scratch, nullptr), first, 100, "select_batch (prefill)");
    expect(ix->select_batch(q_at(cells - 3), qw.p, cells - 3, 3, scratch, nullptr), cells - 3, 3, "select_batch (block)");
    for (int first : {2100, cells - 3}) {
        Device<int> dpos(std::vector<int>{first});
        expect(ix->select_batch_dpos(q_at(first), qw.p, dpos.p, first, 3, scratch, nullptr), first, 3, "select_batch_dpos");
    }
    // the reference notices a wrong op: keys normed with another weight select other blocks
    std::vector<float> other(kDim);
    for (int d = 0; d < kDim; ++d) other[d] = d % 2 ? 0.2f : 2.f;
    Device<float> ow(other);
    const auto off = indexer(ow.p);
    const auto s = off->select(q_at(cells - 1), qw.p, cells - 1, nullptr);
    const auto pos = host(s.positions, s.width); const auto valid = host(s.valid, s.width);
    if (wrong(c, cells - 1, pos.data(), valid.data(), s.width).empty()) throw std::runtime_error("the CPU reference accepts a wrong selection");
    std::printf("PASS select ratio %d: %d queries\n", ratio, rows);
}

static void check_attend(int heads, int kv_heads, int dim, int width) {
    const int cells = 5000, tokens = 3, first_cells = cells - tokens + 1;  // query t sees cells below first_cells + t
    std::mt19937 rng(heads + width);
    std::normal_distribution<float> g;
    std::vector<__nv_bfloat16> k(size_t(cells) * kv_heads * dim), v(k.size());
    std::vector<float> q(size_t(tokens) * heads * dim);
    for (auto & x : k) x = __float2bfloat16(g(rng));
    for (auto & x : v) x = __float2bfloat16(g(rng));
    for (auto & x : q) x = 0.3f * g(rng);
    std::vector<int32_t> pos(size_t(tokens) * width); std::vector<uint8_t> valid(pos.size());
    for (int t = 0; t < tokens; ++t) {
        std::vector<int32_t> all(first_cells + t);
        for (size_t i = 0; i < all.size(); ++i) all[i] = int32_t(i);
        std::shuffle(all.begin(), all.end(), rng);
        for (int i = 0; i < width; ++i) { pos[size_t(t) * width + i] = all[i]; valid[size_t(t) * width + i] = i % 17 != 5; }
    }
    Device<__nv_bfloat16> dk(k), dv(v); Device<float> dq(q), out(q); Device<int32_t> dp(pos); Device<uint8_t> dm(valid);
    tqllm_cuda::qsa_attention_direct(dq.p, dk.p, dv.p, {dp.p, dm.p, width}, out.p, tokens, first_cells, heads, kv_heads, dim, nullptr);
    const auto got = host(out.p, q.size());
    double worst = 0.;
    for (int t = 0; t < tokens; ++t) for (int h = 0; h < heads; ++h) {
        const int kh = h / (heads / kv_heads); const float * qh = q.data() + (size_t(t) * heads + h) * dim;
        std::vector<double> s(width, 0.), o(dim, 0.);
        double top = -INFINITY, sum = 0.;
        auto row = [&](const std::vector<__nv_bfloat16> & m, int i) { return m.data() + (size_t(pos[size_t(t) * width + i]) * kv_heads + kh) * dim; };
        for (int i = 0; i < width; ++i) if (valid[size_t(t) * width + i]) {
            const auto * kr = row(k, i);
            for (int d = 0; d < dim; ++d) s[i] += double(qh[d]) * __bfloat162float(kr[d]);
            s[i] /= std::sqrt(double(dim)); top = std::max(top, s[i]);
        }
        for (int i = 0; i < width; ++i) if (valid[size_t(t) * width + i]) {
            const double p = std::exp(s[i] - top); const auto * vr = row(v, i); sum += p;
            for (int d = 0; d < dim; ++d) o[d] += p * __bfloat162float(vr[d]);
        }
        for (int d = 0; d < dim; ++d) worst = std::max(worst, std::fabs(o[d] / sum - got[(size_t(t) * heads + h) * dim + d]));
    }
    if (!(worst < 1e-4)) throw std::runtime_error("selected attention " + std::to_string(heads) + " / " + std::to_string(kv_heads) + " x " + std::to_string(dim) + ": off by " + std::to_string(worst));
    std::printf("PASS attend %d / %d heads x %d, width %d: max error %.1e\n", heads, kv_heads, dim, width, worst);
}

int main() {
    try {
        check_select(4);
        check_select(8);
        for (int width : {2051, 2055}) { check_attend(32, 2, 128, width); check_attend(24, 2, 256, width); }
        std::puts("QSA_SHAPES PASS");
        return 0;
    } catch (const std::exception & e) { std::fprintf(stderr, "QSA_SHAPES FAIL: %s\n", e.what()); return 1; }
}
