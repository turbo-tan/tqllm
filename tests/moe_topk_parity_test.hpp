#pragma once
// Shared bitwise parity checks for warp top-k paths (topk_warp_k, topk_warp_slots_k, topk_warp2_k,
// topk_dedup_k) against the reference block topk_k + moe_tail_skip + moe_dedup_maps implementations.

#include "experts/moe_kernels.cuh"
#include "formats/weight/quant_kernels.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace moe_topk_parity_test {

inline void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

template <class T>
struct Buf {
    T * p = nullptr;
    size_t n = 0;
    explicit Buf(size_t count) : n(count) {
        if (n) ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
    }
    ~Buf() { if (p) cudaFree(p); }
    Buf(const Buf &) = delete;
    Buf & operator=(const Buf &) = delete;
    void upload(const std::vector<T> & v) const {
        ck(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }
    void poison(int byte = 0x5a) const {
        if (n) ck(cudaMemset(p, byte, n * sizeof(T)), "poison");
    }
    std::vector<T> download() const {
        std::vector<T> out(n);
        if (n) ck(cudaMemcpy(out.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return out;
    }
};

template <class T>
inline bool same_bits(const std::vector<T> & a, const std::vector<T> & b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

inline bool same_dedup_map(const std::vector<int> & x, const std::vector<int> & y, int groups) {
    constexpr int DS = tqllm_cuda::kDedupStride, DC = tqllm_cuda::kDedupCols;
    for (int g = 0; g < groups; ++g) {
        const int * a = x.data() + size_t(g) * DS;
        const int * b = y.data() + size_t(g) * DS;
        if (a[0] != b[0]) return false;
        if (a[0] < 0) continue;
        if (a[1] != b[1] || a[1] < 1 || a[1] > DC) return false;
        for (int c = 0; c < a[1]; ++c) {
            if (a[2 + c] != b[2 + c] || a[2 + DC + c] != b[2 + DC + c]) return false;
        }
    }
    return true;
}

inline bool run_moe_topk_warp_parity_tests(const char * tag) {
    bool ok = true;

    // 1) Bitwise parity of warp top-k variants (topk_warp_k<1/2/4>, topk_slots_256_k, topk_warp_slots_k<2/4>,
    //    topk_warp2_k<2/4>) against block topk_k across k < 32, k == 32, k > 32, scale == 0, tail_r, renorm, ties,
    //    and non-finite logits.
    struct WarpCase { int e, k, tail; float scale; bool renorm; };
    static constexpr WarpCase kWarpCases[] = {
        {256,  8,  0, 1.3f, false},
        {256, 32,  0, 0.0f, false},
        {256, 40,  0, 1.3f, false},
        {512,  8,  6, 1.3f, true},
        {512,  8,  6, 0.0f, false},
        {512, 32, 20, 1.3f, true},
        {512, 40, 20, 1.3f, false},
        {1024, 8,  6, 1.3f, true},
    };
    for (const WarpCase & wc : kWarpCases) {
        const int n = 4, stride = wc.e + 1, A = n * wc.k;
        std::mt19937 rng(301u + unsigned(wc.e) + unsigned(wc.k) * 7u + (wc.renorm ? 1u : 0u));
        std::normal_distribution<float> nd(0.f, 2.f);
        std::vector<float> l1(size_t(n) * size_t(stride)), l2(size_t(n) * size_t(stride));
        for (auto & v : l1) v = nd(rng);
        for (auto & v : l2) v = nd(rng);
        // Token 0: explicit tie (lower index must win).
        l1[3] = 4.0f;
        l1[35] = 4.0f;
        // Token 2: non-finite mix (-Inf, NaN, finite); Token 3: all routed logits -Inf (floor clamp).
        const float ninf = -std::numeric_limits<float>::infinity();
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        for (int j = 0; j < wc.e; ++j) {
            if ((j % 7) == 0) l1[size_t(2) * size_t(stride) + size_t(j)] = ninf;
            else if ((j % 11) == 0) l1[size_t(2) * size_t(stride) + size_t(j)] = qnan;
            l1[size_t(3) * size_t(stride) + size_t(j)] = ninf;
        }
        std::vector<int> so(static_cast<size_t>(wc.e));
        std::iota(so.begin(), so.end(), 0);
        std::shuffle(so.begin(), so.end(), rng);

        Buf<float> dl1{l1.size()}, dl2{l2.size()};
        Buf<float> dw0{size_t(A)}, dw1{size_t(A)}, dw2{size_t(A)};
        Buf<float> dsw0{size_t(n)}, dsw1{size_t(n)}, dsw2{size_t(n)};
        Buf<int> dso{size_t(wc.e)}, di0{size_t(A)}, di1{size_t(A)}, di2{size_t(A)}, dsl{size_t(A)};
        dl1.upload(l1); dl2.upload(l2); dso.upload(so);

        // Reference routing 0 via block topk_k
        tqllm_cuda::moe_topk_variant(dl1.p, di0.p, dw0.p, dsw0.p, wc.e, wc.k, n, wc.scale, false, nullptr);
        ck(cudaDeviceSynchronize(), "topk ref0 sync");
        const auto id0_r = di0.download();
        const auto w0_r = dw0.download(), sw0_r = dsw0.download();

        // Candidate A: moe_topk_variant(warp=true)
        di1.poison(); dw1.poison(); dsw1.poison();
        tqllm_cuda::moe_topk_variant(dl1.p, di1.p, dw1.p, dsw1.p, wc.e, wc.k, n, wc.scale, true, nullptr);
        ck(cudaDeviceSynchronize(), "topk_warp sync");
        if (di1.download() != id0_r || !same_bits(dw1.download(), w0_r) || !same_bits(dsw1.download(), sw0_r)) {
            std::printf("FAIL [%s] topk_warp_k parity e=%d k=%d scale=%.1f\n", tag, wc.e, wc.k, wc.scale);
            ok = false;
        }

        // Candidate B: moe_topk_slots == block topk_k + moe_tail_skip + slot_of
        tqllm_cuda::moe_tail_skip(di0.p, dw0.p, n, wc.k, wc.tail, wc.renorm, nullptr);
        di2.poison(); dsl.poison(); dw2.poison(); dsw2.poison();
        tqllm_cuda::moe_topk_slots(dl1.p, dso.p, di2.p, dsl.p, dw2.p, dsw2.p,
                                   wc.e, wc.k, n, wc.scale, wc.tail, wc.renorm, nullptr);
        ck(cudaDeviceSynchronize(), "topk_slots sync");
        const auto id_t_r = di0.download(), id_g = di2.download(), sl_g = dsl.download();
        const auto w_t_r = dw0.download(), w_g = dw2.download(), sw_g = dsw2.download();
        bool sl_ok = (id_g == id_t_r) && same_bits(w_g, w_t_r) && same_bits(sw_g, sw0_r);
        for (int i = 0; sl_ok && i < A; ++i) {
            sl_ok = (id_g[size_t(i)] >= 0 && id_g[size_t(i)] < wc.e && sl_g[size_t(i)] == so[size_t(id_g[size_t(i)])]);
        }
        if (!sl_ok) {
            std::printf("FAIL [%s] topk_slots parity e=%d k=%d tail=%d renorm=%d\n",
                        tag, wc.e, wc.k, wc.tail, wc.renorm ? 1 : 0);
            ok = false;
        }

        // Candidate C: moe_topk2 == two block topk_k launches (all 6 outputs poisoned before launch)
        tqllm_cuda::moe_topk_variant(dl2.p, di1.p, dw1.p, dsw1.p, wc.e, wc.k, n, wc.scale, false, nullptr);
        ck(cudaDeviceSynchronize(), "topk ref1 sync");
        const auto id1_r = di1.download();
        const auto w1_r = dw1.download(), sw1_r = dsw1.download();
        di0.poison(); dw0.poison(); dsw0.poison();
        di1.poison(); dw1.poison(); dsw1.poison();
        tqllm_cuda::moe_topk2(dl1.p, di0.p, dw0.p, dsw0.p, dl2.p, di1.p, dw1.p, dsw1.p,
                              wc.e, wc.k, n, wc.scale, nullptr);
        ck(cudaDeviceSynchronize(), "topk2 sync");
        if (di0.download() != id0_r || !same_bits(dw0.download(), w0_r) || !same_bits(dsw0.download(), sw0_r) ||
            di1.download() != id1_r || !same_bits(dw1.download(), w1_r) || !same_bits(dsw1.download(), sw1_r)) {
            std::printf("FAIL [%s] topk_warp2_k parity e=%d k=%d scale=%.1f\n", tag, wc.e, wc.k, wc.scale);
            ok = false;
        }
    }

    // 2) Bitwise parity of fused moe_topk_dedup across MODE=0/1/2, K_FIX=8/0, k<=32, k==32, k>32, tail_r, scale==0.
    struct DedupCase { int k, n, tail; float scale; bool renorm; };
    static constexpr DedupCase kDedupCases[] = {
        { 8,  1, 0, 1.0f, false},
        { 8,  8, 6, 1.0f, true},
        { 8, 16, 6, 0.0f, false},
        { 6,  4, 5, 1.0f, true},
        {32,  2, 0, 1.0f, false},
        {40,  2, 0, 1.0f, false},
    };
    constexpr int DS = tqllm_cuda::kDedupStride;
    for (const DedupCase & dc : kDedupCases) {
        const int e = 256, A = dc.n * dc.k;
        std::mt19937 rng(701u + unsigned(dc.k) * 19u + unsigned(dc.n));
        std::normal_distribution<float> nd(0.f, 2.f);
        std::vector<float> logits(size_t(dc.n) * size_t(e + 1));
        for (auto & v : logits) v = nd(rng);
        std::vector<int> so(static_cast<size_t>(e));
        std::iota(so.begin(), so.end(), 0);
        std::shuffle(so.begin(), so.end(), rng);

        Buf<float> dl{logits.size()}, dw0{size_t(A)}, dw1{size_t(A)}, dsw0{size_t(dc.n)}, dsw1{size_t(dc.n)};
        Buf<int> dso{size_t(e)}, di0{size_t(A)}, di1{size_t(A)}, dsl0{size_t(A)}, dsl1{size_t(A)};
        Buf<int> dgu0{size_t(A) * DS}, dgu1{size_t(A) * DS}, ddn0{size_t(A) * DS}, ddn1{size_t(A) * DS};
        dl.upload(logits); dso.upload(so);

        tqllm_cuda::moe_topk(dl.p, di0.p, dw0.p, dsw0.p, e, dc.k, dc.n, dc.scale, nullptr);
        tqllm_cuda::moe_tail_skip(di0.p, dw0.p, dc.n, dc.k, dc.tail, dc.renorm, nullptr);
        tqllm_cuda::moe_dedup_maps(di0.p, dso.p, A, dc.k, dsl0.p, dgu0.p, ddn0.p, A, nullptr);

        di1.poison(); dw1.poison(); dsw1.poison(); dsl1.poison(); dgu1.poison(); ddn1.poison();
        const bool ran = tqllm_cuda::moe_topk_dedup(
            dl.p, di1.p, dw1.p, dsw1.p, e, dc.k, dc.n, dc.scale,
            dso.p, dsl1.p, dgu1.p, ddn1.p, A, nullptr, dc.tail, dc.renorm);
        ck(cudaDeviceSynchronize(), "topk_dedup sync");
        const bool same = ran &&
            di0.download() == di1.download() &&
            same_bits(dw0.download(), dw1.download()) &&
            same_bits(dsw0.download(), dsw1.download()) &&
            dsl0.download() == dsl1.download() &&
            same_dedup_map(dgu0.download(), dgu1.download(), A) &&
            same_dedup_map(ddn0.download(), ddn1.download(), A);
        if (!same) {
            std::printf("FAIL [%s] moe_topk_dedup parity k=%d n=%d tail=%d%s\n",
                        tag, dc.k, dc.n, dc.tail, ran ? "" : " (not launched)");
            ok = false;
        }
    }
    return ok;
}

}  // namespace moe_topk_parity_test
