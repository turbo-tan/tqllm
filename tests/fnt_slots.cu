// Expert slots of several rates in one bank (fnt_slots.hpp, fnt_slots.cu, fnt_slots_gemm.cu): every kernel gives, for each
// expert, the bits of that expert's own fixed-rate kernel, with slots of one size and with slots of their own size; the
// fixed-rate result is checked against the host decoder.
#include "dequant.hpp"
#include "device_caps.hpp"
#include "fnt_slots.hpp"
#include "gguf.hpp"
#include "quant_kernels.cuh"
#include "weight_format.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

using namespace tqllm;
namespace {
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template <class T> struct Dev {
    T * p = nullptr; size_t n;
    explicit Dev(size_t n_, int fill = 0) : n(n_) { ck(cudaMalloc(&p, n * sizeof(T))); ck(cudaMemset(p, fill, n * sizeof(T))); }
    explicit Dev(const std::vector<T> & v) : Dev(v.size()) { ck(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev &) = delete;
    std::vector<T> get() const { std::vector<T> v(n); ck(cudaDeviceSynchronize()); ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
};
using bf16 = __nv_bfloat16;
const uint32_t kType[9] = {0, 0, GGML_FNT2G512, GGML_FNT3G512, GGML_FNT4G512, GGML_FNT5G512, GGML_FNT6G512, GGML_FNT7G512, GGML_FNT8G512};
uint32_t type_of(int k, int group) { return group == 768 ? GGML_FNT2G768 + uint32_t(k - 2) : kType[k]; }
int fails = 0, top_768 = kFntSlotMaxK;
uint64_t bits = 1469598103934665603ull;  // FNV-1a of every kernel output: two builds that print the same value gave the same bits
template <class T> void same(const std::vector<T> & a, const std::vector<T> & b, const std::string & what) {
    const auto * c = reinterpret_cast<const unsigned char *>(a.data());
    for (size_t i = 0; i < a.size() * sizeof(T); ++i) bits = (bits ^ c[i]) * 1099511628211ull;
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) bad += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
    if (a.size() != b.size() || bad) { ++fails; std::printf("FAIL %s: %zu of %zu values differ\n", what.c_str(), bad, a.size()); }
}

struct Side {  // one projection: a bank of slots and the same experts as fixed-rate matrices
    int rows, cols, group, experts; std::vector<int> k; std::vector<std::vector<char>> raw;
    std::vector<std::unique_ptr<Dev<char>>> mem; std::vector<Mat> fixed; Mat bank;
    std::unique_ptr<Dev<char>> slots; std::unique_ptr<Dev<uint64_t>> at;
    Side(int rows_, int cols_, const std::vector<int> & rate, bool own_size, unsigned seed, int group_ = 512) : rows(rows_), cols(cols_), group(group_), experts(int(rate.size())), k(rate) {
        std::mt19937 rng(seed);
        size_t widest = 0; for (int r : k) widest = std::max(widest, fnt_slot_bytes(rows, cols, r, group));
        std::vector<char> host; std::vector<uint64_t> off;
        for (int e = 0; e < experts; ++e) {
            const size_t gb = 2 + size_t(k[size_t(e)]) * size_t(group / 16);
            std::vector<char> b(size_t(rows) * size_t(cols / group) * gb);
            for (char & c : b) c = char(rng());
            for (size_t g = 0; g < b.size(); g += gb) { const uint16_t s = float_to_half(0.004f * float(1 + rng() % 7) * (rng() & 1 ? 1.f : -1.f)); std::memcpy(b.data() + g, &s, 2); }
            const uint32_t type = type_of(k[size_t(e)], group);
            Upload up = [&](const void * d, size_t n) { mem.push_back(std::make_unique<Dev<char>>(std::vector<char>(static_cast<const char *>(d), static_cast<const char *>(d) + n))); return mem.back()->p; };
            fixed.push_back(weight_format(type)->load(b, rows, cols, up, nullptr));
            const size_t size = own_size ? fnt_slot_bytes(rows, cols, k[size_t(e)], group) : widest;
            const auto s = fnt_slot(b.data(), b.size(), type, rows, cols, size);
            off.push_back(host.size());
            host.insert(host.end(), s.begin(), s.end());
            if (own_size) host.resize(host.size() + 16 * (rng() % 3), char(0x5A));  // offsets that no stride explains
            raw.push_back(std::move(b));
        }
        slots = std::make_unique<Dev<char>>(host);
        const auto * f = weight_format(fnt_slots_type(type_of(2, group)));
        bank = {slots->p, fnt_slots_type(type_of(2, group)), experts * rows, cols, nullptr, f, nullptr, uint32_t(widest)};
        if (own_size) { at = std::make_unique<Dev<uint64_t>>(off); bank.meta = at->p; }
    }
};

// gu_group: weights per scale of gate and up (768: NemoChonk's up matrices, rates 2 .. top_768)
void run(int ff, int hidden, int experts, int n, int topk, bool own_size, unsigned seed, int gu_group = 512) {
    std::mt19937 rng(seed);
    std::vector<int> gu(static_cast<size_t>(experts)), dn(static_cast<size_t>(experts));
    for (int e = 0; e < experts; ++e) { const int m = (gu_group == 768 ? top_768 : kFntSlotMaxK) - 1; gu[size_t(e)] = 2 + (e < m ? e : int(rng() % unsigned(m))); dn[size_t(e)] = 8 - (e < 7 ? e : int(rng() % 7)); }
    Side g(ff, hidden, gu, own_size, seed + 1, gu_group), u(ff, hidden, gu, own_size, seed + 2, gu_group), d(hidden, ff, dn, own_size, seed + 3);
    const auto * f = d.bank.fmt, * fgu = g.bank.fmt;
    const std::string tag = "ff " + std::to_string(ff) + " n " + std::to_string(n) + (own_size ? " own-size" : " one-size");
    const int A = n * topk;
    std::vector<int> ids(static_cast<size_t>(A));
    for (int t = 0; t < n; ++t) { std::vector<int> all(static_cast<size_t>(experts)); for (int e = 0; e < experts; ++e) all[size_t(e)] = e; std::shuffle(all.begin(), all.end(), rng);
        for (int j = 0; j < topk; ++j) ids[size_t(t * topk + j)] = all[size_t(j)]; }
    ids[size_t(rng() % unsigned(A))] = -1;
    // dedup map and grouped lists of the same assignments
    std::vector<int> map, counts(size_t(experts), 0), groups(size_t(experts) * size_t(n), 0);
    std::vector<int> open(size_t(experts), -1);
    for (int a = 0; a < A; ++a) {
        const int e = ids[size_t(a)]; if (e < 0) continue;
        groups[size_t(e) * size_t(n) + size_t(counts[size_t(e)]++)] = a;
        int & o = open[size_t(e)];
        if (o < 0 || map[size_t(o) * tqllm_cuda::kDedupStride + 1] == tqllm_cuda::kDedupCols) { o = int(map.size()) / tqllm_cuda::kDedupStride; map.resize(map.size() + tqllm_cuda::kDedupStride, 0); map[size_t(o) * tqllm_cuda::kDedupStride] = e; }
        int * m = map.data() + size_t(o) * tqllm_cuda::kDedupStride; const int c = m[1]++;
        m[2 + c] = a; m[2 + tqllm_cuda::kDedupCols + c] = a;
    }
    const int ngroups = int(map.size()) / tqllm_cuda::kDedupStride;
    auto map_gu = map; for (int q = 0; q < ngroups; ++q) for (int c = 0; c < map[size_t(q) * tqllm_cuda::kDedupStride + 1]; ++c) map_gu[size_t(q) * tqllm_cuda::kDedupStride + 2 + size_t(c)] /= topk;
    Dev<int> dids(ids), dmap(map), dmap_gu(map_gu), dcnt(counts), dgrp(groups);
    std::normal_distribution<float> nd;
    const auto input = [&](int count, int cols) { std::vector<__half> x(size_t(count) * size_t(cols)); for (auto & v : x) v = __float2half(nd(rng)); return x; };
    const auto hx = input(n, hidden), ha = input(A, ff);
    Dev<__half> x(hx), a(ha), xr(hx.size()), ar(ha.size());
    f->rot128_rows(x.p, xr.p, n, hidden, nullptr); f->rot128_rows(a.p, ar.p, A, ff, nullptr);
    // the fixed-rate results per assignment; an assignment without an expert keeps the fill
    constexpr int kFill = 0x7B;
    const auto want = [&](const Side & s, const Dev<__half> & in, int div) {
        Dev<bf16> y(size_t(A) * size_t(s.rows), kFill);
        for (int i = 0; i < A; ++i) if (ids[size_t(i)] >= 0) s.fixed[size_t(ids[size_t(i)])].fmt->matvec(s.fixed[size_t(ids[size_t(i)])], in.p + size_t(i / div) * size_t(s.cols), y.p + size_t(i) * size_t(s.rows), 1, nullptr);
        return y.get();
    };
    const auto wg = want(g, x, topk), wu = want(u, x, topk), wd = want(d, a, 1);
    for (const bool down : {true, false}) {   // the host decoder's weights times the input
        const Side & s = down ? d : u;
        const auto & in = down ? ha : hx; const auto & got = down ? wd : wu;
        const int e = ids[0] >= 0 ? 0 : 1, id = ids[size_t(e)], row = down ? e : e / topk;
        std::vector<float> w(size_t(hidden) * size_t(ff));
        dequantize_host(type_of(s.k[size_t(id)], s.group), s.raw[size_t(id)].data(), w.data(), int64_t(w.size()));
        double err = 0, norm = 0;
        for (int r = 0; r < s.rows; ++r) { double y = 0; for (int c = 0; c < s.cols; ++c) y += double(w[size_t(r) * size_t(s.cols) + size_t(c)]) * __half2float(in[size_t(row) * size_t(s.cols) + size_t(c)]);
            const double v = __bfloat162float(got[size_t(e) * size_t(s.rows) + size_t(r)]); err += (v - y) * (v - y); norm += y * y; }
        if (!(std::sqrt(err / norm) < 5e-3)) { ++fails; std::printf("FAIL %s: host decoder (%s), relative error %g\n", tag.c_str(), down ? "down" : "up", std::sqrt(err / norm)); }
    }
    // prefill: each expert's own fixed-rate launch (below sm_80 its last bits differ from the matvec's)
    const auto want_gemm = [&](const Side & s, const Dev<__half> & in, bool rot, bool per_expert) {
        Dev<bf16> y(size_t(A) * size_t(s.rows), kFill);
        for (int e = 0; e < experts; ++e) {
            const Mat & m = s.fixed[size_t(e)]; const int * c = dcnt.p + e, * l = dgrp.p + size_t(e) * size_t(n);
            if (rot) m.fmt->expert_gemm_rot(m, in.p, y.p, s.rows, c, l, n, 1, topk, per_expert, nullptr);
            else m.fmt->expert_gemm(m, in.p, y.p, s.rows, c, l, n, 1, topk, per_expert, nullptr);
        }
        return y.get();
    };
    const auto wdg = want_gemm(d, a, false, true), wdr = want_gemm(d, ar, true, true), wgr = want_gemm(g, xr, true, false), wur = want_gemm(u, xr, true, false);
    if (has_mma_m16n8()) { same(wdg, wd, tag + " fixed gemm"); same(wdr, wd, tag + " fixed gemm_rot"); same(wgr, wg, tag + " fixed gate"); same(wur, wu, tag + " fixed up"); }
    using One = std::function<void(bf16 *)>; using Two = std::function<void(bf16 *, bf16 *)>;
    const auto one = [&](const char * name, const One & fn) { Dev<bf16> y(wd.size(), kFill); fn(y.p); same(y.get(), std::string(name) == "gemm" ? wdg : std::string(name) == "gemm_rot" ? wdr : wd, tag + " down " + name); };
    const auto two = [&](const char * name, const Two & fn) { Dev<bf16> yg(wg.size(), kFill), yu(wu.size(), kFill); fn(yg.p, yu.p); const bool gm = std::string(name) == "gemm_rot"; same(yg.get(), gm ? wgr : wg, tag + " gate " + name); same(yu.get(), gm ? wur : wu, tag + " up " + name); };
    one("matvec", [&](bf16 * y) { f->expert_matvec(d.bank, a.p, y, hidden, dids.p, n, topk, true, nullptr); });
    const bool rot = f->has_expert_matvec_rot();
    if (rot) one("matvec_rot", [&](bf16 * y) { f->expert_matvec_rot(d.bank, ar.p, y, hidden, dids.p, n, topk, true, nullptr); });
    one("dedup", [&](bf16 * y) { f->expert_matvec_dedup(d.bank, a.p, y, hidden, dmap.p, ngroups, nullptr); });
    if (rot) one("dedup_rot", [&](bf16 * y) { f->expert_matvec_dedup_rot(d.bank, ar.p, y, hidden, dmap.p, ngroups, nullptr); });
    one("gemm", [&](bf16 * y) { f->expert_gemm(d.bank, a.p, y, hidden, dcnt.p, dgrp.p, n, experts, topk, true, nullptr); });
    one("gemm_rot", [&](bf16 * y) { f->expert_gemm_rot(d.bank, ar.p, y, hidden, dcnt.p, dgrp.p, n, experts, topk, true, nullptr); });
    two("matvec", [&](bf16 * p, bf16 * q) { fgu->expert_matvec(g.bank, x.p, p, ff, dids.p, n, topk, false, nullptr); fgu->expert_matvec(u.bank, x.p, q, ff, dids.p, n, topk, false, nullptr); });
    two("matvec2", [&](bf16 * p, bf16 * q) { fgu->expert_matvec2(g.bank, u.bank, x.p, p, q, ff, dids.p, n, topk, nullptr); });
    if (rot) two("matvec2_rot", [&](bf16 * p, bf16 * q) { fgu->expert_matvec2_rot(g.bank, u.bank, xr.p, p, q, ff, dids.p, n, topk, nullptr); });
    two("dedup2", [&](bf16 * p, bf16 * q) { fgu->expert_matvec_dedup2(g.bank, u.bank, x.p, p, q, ff, dmap_gu.p, ngroups, nullptr); });
    if (rot) two("dedup2_rot", [&](bf16 * p, bf16 * q) { fgu->expert_matvec_dedup2_rot(g.bank, u.bank, xr.p, p, q, ff, dmap_gu.p, ngroups, nullptr); });
    two("gemm_rot", [&](bf16 * p, bf16 * q) { fgu->expert_gemm_rot(g.bank, xr.p, p, ff, dcnt.p, dgrp.p, n, experts, topk, false, nullptr); fgu->expert_gemm_rot(u.bank, xr.p, q, ff, dcnt.p, dgrp.p, n, experts, topk, false, nullptr); });
    if (fgu->has_expert_matvec2_swiglu()) {  // sm_70: gate + up + SwiGLU of a decode step
        Dev<__half> y(size_t(A) * size_t(ff), kFill), w(size_t(A) * size_t(ff), kFill);
        fgu->expert_matvec2_swiglu(g.bank, u.bank, x.p, y.p, ff, dids.p, n, topk, nullptr);
        for (int e = 0; e < experts; ++e) {
            std::vector<int> own(ids); for (int & i : own) i = i == e ? 0 : -1;
            Dev<int> down(own);
            g.fixed[size_t(e)].fmt->expert_matvec2_swiglu(g.fixed[size_t(e)], u.fixed[size_t(e)], x.p, w.p, ff, down.p, n, topk, nullptr);
        }
        same(y.get(), w.get(), tag + " gate_up matvec");
    }
    if (rot) {   // gate + up + SwiGLU in one launch, against the fixed-rate launch of each expert
        Dev<__half> y(size_t(A) * size_t(ff), kFill), w(size_t(A) * size_t(ff), kFill);
        if (!fgu->expert_gemm_gateup_rot(g.bank, u.bank, xr.p, y.p, ff, dcnt.p, dgrp.p, n, experts, topk, nullptr)) { ++fails; std::printf("FAIL no gate + up launch\n"); }
        for (int e = 0; e < experts; ++e) g.fixed[size_t(e)].fmt->expert_gemm_gateup_rot(g.fixed[size_t(e)], u.fixed[size_t(e)], xr.p, w.p, ff, dcnt.p + e, dgrp.p + size_t(e) * size_t(n), n, 1, topk, nullptr);
        same(y.get(), w.get(), tag + " gate_up gemm");
    }
    {   // a slot that is not one: NaN, not numbers
        const uint32_t bad = 9; const int e = ids[0] >= 0 ? ids[0] : ids[1];
        const size_t off = own_size ? size_t(d.at->get()[size_t(e)]) : size_t(e) * d.bank.layout;
        ck(cudaMemcpy(d.slots->p + off + 4, &bad, 4, cudaMemcpyHostToDevice));
        for (int way = 0; way < 2; ++way) {
            Dev<bf16> y(wd.size(), kFill);
            if (way) f->expert_gemm_rot(d.bank, ar.p, y.p, hidden, dcnt.p, dgrp.p, n, experts, topk, true, nullptr);
            else f->expert_matvec(d.bank, a.p, y.p, hidden, dids.p, n, topk, true, nullptr);
            const auto got = y.get(); size_t wrong = 0;
            for (int i = 0; i < A; ++i) for (int r = 0; r < hidden; ++r) {
                const size_t q = size_t(i) * size_t(hidden) + size_t(r);
                wrong += ids[size_t(i)] == e ? !std::isnan(__bfloat162float(got[q])) : std::memcmp(&got[q], &(way ? wdr : wd)[q], 2) != 0;
            }
            if (wrong) { ++fails; std::printf("FAIL %s: a damaged slot, way %d: %zu values\n", tag.c_str(), way, wrong); }
        }
    }
}
}  // namespace

// usage: test-fnt-slots [highest k of the 768-weight groups, 2 .. 8 = 8]; 5 repeats the run of the older rates, same bits
int main(int argc, char ** argv) {
    if (argc > 1) {
        char * end = nullptr;
        const long k = std::strtol(argv[1], &end, 10);
        if (argc > 2 || end == argv[1] || *end || k < 2 || k > kFntSlotMaxK) { std::fprintf(stderr, "usage: test-fnt-slots [highest k of the 768-weight groups, 2 .. %d]\n", int(kFntSlotMaxK)); return 2; }
        top_768 = int(k);
    }
    for (const bool own : {false, true}) {
        run(512, 2048, 12, 1, 8, own, 11);
        run(512, 2048, 12, 5, 8, own, 12);
        run(512, 2048, 9, 40, 4, own, 13);  // more than 32 tokens for an expert
        run(1024, 1536, 8, 3, 4, own, 14);
        run(4096, 768, 8, 1, 4, own, 15, 768);
        run(512, 768, 8, 5, 4, own, 16, 768);
        run(512, 1536, top_768 > 5 ? 7 : 6, 40, 4, own, 17, 768);
    }
    for (int n = 1; n <= 16; ++n) run(512, 2048, 9, n, 4, true, unsigned(20 + n));  // every block size a verify step can have
    std::printf("FNT_SLOTS %s (%d failures), bits %016llx\n", fails ? "FAIL" : "PASS", fails, static_cast<unsigned long long>(bits));
    return fails ? 1 : 0;
}
