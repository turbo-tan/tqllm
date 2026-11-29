// Inkling-2-Mini --np batched decode kernels (conv_kv_finish_rows, conv_static_rows, inkling2_attention_decode_rows): row i
// of a batched call, one token of its own sequence, must equal bitwise that sequence's one-token call (outputs, K / V cache
// rows, conv states), and a sequence outside the batch must not change (state isolation).
#include "inkling2_attention.cuh"
#include "inkling2_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <random>
#include <vector>

namespace K = tqllm_cuda::inkling2;
using bf16 = __nv_bfloat16;

namespace {
bool ok = true;
void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "CUDA %s: %s\n", what, cudaGetErrorString(e)); std::exit(e == cudaErrorNoDevice || e == cudaErrorInsufficientDriver ? 77 : 1); }
}
std::mt19937 rng(11);
std::vector<bf16> rand_bf(size_t n, float sd) {
    std::normal_distribution<float> d(0.0f, sd);
    std::vector<bf16> v(n);
    for (auto & x : v) x = __float2bfloat16(d(rng));
    return v;
}
std::vector<float> rand_f(size_t n, float sd) {
    std::normal_distribution<float> d(0.0f, sd);
    std::vector<float> v(n);
    for (auto & x : v) x = __bfloat162float(__float2bfloat16(d(rng)));
    return v;
}
template <class T> T * up(const std::vector<T> & v) {
    T * p = nullptr;
    ck(cudaMalloc(&p, v.size() * sizeof(T)), "malloc");
    ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return p;
}
template <class T> std::vector<T> down(const T * p, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return h;
}
template <class T> bool same(const T * a, const T * b, size_t n) {
    const auto x = down(a, n), y = down(b, n);
    return std::memcmp(x.data(), y.data(), n * sizeof(T)) == 0;
}
void report(const char * what, bool pass) {
    std::printf("%-64s %s\n", what, pass ? "ok" : "FAIL");
    ok = ok && pass;
}

// one sequence's state for one visit, twice (A: batched kernels on the page pool, B: single-token kernels on a contiguous
// cache); pages: the sequence's page table (shuffled pool pages)
struct Seq { bf16 * kc; bf16 * vc; float * conv[2][4]; std::vector<int> pages; int * dpages; };

void test_rows(bool full, bool dyn) {
    const int G = 8, H = 24, HD = 128, DR = 16, C = G * HD, D = 2304, ext = 1024, window = full ? 0 : 1024;
    const int ring = full ? 0 : window + 16, ctx = 3008, rows_c = ring ? ring : ctx, np_ = rows_c / K::kPageRows;
    const int S = 4, n = 3;                    // sequence 3 never runs: its state must stay as it was
    const int rseq[n] = {2, 0, 1}, rpos[n] = {2500, 17, 1200};
    const size_t cache = size_t(rows_c) * C;
    std::vector<Seq> q(S);
    std::vector<void *> tab;
    std::vector<int> perm(size_t(S) * np_);
    for (size_t i = 0; i < perm.size(); ++i) perm[i] = int(i);
    std::shuffle(perm.begin(), perm.end(), rng);
    const size_t prow = size_t(C);  // pool row elements
    std::vector<bf16> hk(perm.size() * K::kPageRows * prow), hv(hk.size());
    for (int j = 0; j < S; ++j) {
        const auto kc = rand_bf(cache, 1.0f), vc = rand_bf(cache, 1.0f);
        q[j].kc = up(kc); q[j].vc = up(vc);
        q[j].pages.assign(perm.begin() + j * np_, perm.begin() + (j + 1) * np_);
        q[j].dpages = up(q[j].pages);
        for (int r = 0; r < rows_c; ++r) {  // the pool holds the same rows at the paged places
            const size_t pr = size_t(q[j].pages[r / K::kPageRows]) * K::kPageRows + r % K::kPageRows;
            std::copy(kc.begin() + size_t(r) * prow, kc.begin() + size_t(r + 1) * prow, hk.begin() + pr * prow);
            std::copy(vc.begin() + size_t(r) * prow, vc.begin() + size_t(r + 1) * prow, hv.begin() + pr * prow);
        }
        for (int c = 0; c < 4; ++c) {
            const auto st = rand_f(size_t(c < 2 ? C : D) * 3, 1.0f);
            for (int w = 0; w < 2; ++w) q[j].conv[w][c] = up(st);
        }
        tab.insert(tab.end(), {q[j].dpages, nullptr, q[j].conv[0][0], q[j].conv[0][1], q[j].conv[0][2], q[j].conv[0][3]});
    }
    bf16 * kpool = up(hk), * vpool = up(hv);
    void ** dtab = up(tab);
    int * drseq = up(std::vector<int>(rseq, rseq + n)), * drpos = up(std::vector<int>(rpos, rpos + n));
    const K::Rows R{dtab, drseq, drpos, 1, 0, ring, kpool, vpool};
    // the pool rows of sequence j == its contiguous cache, row for row
    auto pool_same = [&](int j) {
        const auto pk = down(kpool, hk.size()), pv = down(vpool, hv.size());
        const auto ck_ = down(q[j].kc, cache), cv_ = down(q[j].vc, cache);
        for (int r = 0; r < rows_c; ++r) {
            const size_t pr = size_t(q[j].pages[r / K::kPageRows]) * K::kPageRows + r % K::kPageRows;
            if (std::memcmp(pk.data() + pr * prow, ck_.data() + size_t(r) * prow, prow * 2) ||
                std::memcmp(pv.data() + pr * prow, cv_.data() + size_t(r) * prow, prow * 2))
                return false;
        }
        return true;
    };
    // inputs of the n rows
    bf16 * kraw = up(rand_bf(size_t(n) * C, 1.0f)), * vraw = up(rand_bf(size_t(n) * C, 1.0f));
    bf16 * kdyn = up(rand_bf(size_t(n) * G * 4, 0.3f)), * vdyn = up(rand_bf(size_t(n) * G * 4, 0.3f));
    float * wk = up(rand_f(size_t(C) * 4, 0.3f)), * wv = up(rand_f(size_t(C) * 4, 0.3f));
    bf16 * kt[2], * vt[2];
    for (int w = 0; w < 2; ++w) { ck(cudaMalloc(&kt[w], size_t(n) * C * 2), "kt"); ck(cudaMalloc(&vt[w], size_t(n) * C * 2), "vt"); }
    int * dpos = nullptr;
    ck(cudaMalloc(&dpos, 4), "pos");
    auto conv_args = [&](int w, int i, float * sk, float * sv, bf16 * kc, bf16 * vc, const int * pp) {
        K::ConvKvA cv{};
        const size_t o = size_t(i) * C, od = size_t(i) * G * 4;
        cv.kv = K::KvFinishA{kt[w] + o, vt[w] + o, kc, vc, G, 22.6f, 1e-6f, pp, ring};
        const bf16 * raw[2] = {kraw + o, vraw + o}, * dy[2] = {kdyn + od, vdyn + od};
        const float * ww[2] = {wk, wv};
        bf16 * y[2] = {kt[w] + o, vt[w] + o};
        float * st[2] = {sk, sv};
        for (int c = 0; c < 2; ++c) {
            cv.dyn[c] = dyn;
            cv.s[c] = K::ConvStaticA{raw[c], ww[c], st[c], nullptr, y[c], 1, C, nullptr, 0, nullptr};
            cv.d[c] = K::ConvDynamicA{raw[c], ww[c], dy[c], st[c], y[c], 1, C, nullptr};
        }
        return cv;
    };
    // batched: row 0's pointers (rows_k offsets each row itself)
    K::conv_kv_finish_rows(conv_args(0, 0, nullptr, nullptr, nullptr, nullptr, nullptr), R, n, 0);
    for (int i = 0; i < n; ++i) {
        Seq & z = q[rseq[i]];
        ck(cudaMemcpy(dpos, &rpos[i], 4, cudaMemcpyHostToDevice), "pos");
        K::conv_kv_finish(conv_args(1, i, z.conv[1][0], z.conv[1][1], z.kc, z.vc, dpos), 1, 0);
        ck(cudaDeviceSynchronize(), "conv kv");
    }
    bool b = same(kt[0], kt[1], size_t(n) * C) && same(vt[0], vt[1], size_t(n) * C);
    for (int j = 0; j < S; ++j)
        b = b && pool_same(j) && same(q[j].conv[0][0], q[j].conv[1][0], size_t(C) * 3) &&
            same(q[j].conv[0][1], q[j].conv[1][1], size_t(C) * 3);
    char what[128];
    std::snprintf(what, sizeof what, "conv_kv_finish_rows == per-sequence steps (%s, %s conv)", full ? "full" : "sliding", dyn ? "dynamic" : "static");
    report(what, b);

    // attention over the caches just written (each row at its own position)
    {
        bf16 * qv = up(rand_bf(size_t(n) * H * HD, 1.0f)), * rs = up(rand_bf(size_t(n) * H * DR, 1.0f)), * sink = up(rand_bf(size_t(n) * H, 1.0f));
        bf16 * gate = up(rand_bf(size_t(n) * H * HD, 1.0f)), * qs = up(rand_bf(size_t(H) * HD, 0.5f)), * rsc = up(rand_bf(size_t(H) * DR, 0.5f));
        bf16 * rp = up(rand_bf(size_t(DR) * ext, 0.5f)), * out[2];
        const int splits = full ? 64 : 16;
        float * part = nullptr;
        ck(cudaMalloc(&part, size_t(tqllm_cuda::inkling2_attention_decode_floats(H, n, splits)) * 4), "part");
        for (int w = 0; w < 2; ++w) ck(cudaMalloc(&out[w], size_t(n) * H * HD * 2), "out");
        tqllm_cuda::Inkling2AttnArgs at;
        at.q = qv; at.rs = rs; at.sink = sink; at.gate = gate; at.q_scale = qs; at.rel_scale = rsc; at.rel_proj = rp;
        at.out = out[0]; at.part = part; at.nq = n; at.heads = H; at.kvheads = G; at.window = window; at.rel_extent = ext; at.ring = ring;
        at.log_scale = full; at.splits = splits;
        tqllm_cuda::inkling2_attention_decode_rows(at, R, 0);
        for (int i = 0; i < n; ++i) {
            tqllm_cuda::Inkling2AttnArgs a1 = at;
            a1.q = qv + size_t(i) * H * HD; a1.rs = rs + size_t(i) * H * DR; a1.sink = sink + size_t(i) * H; a1.gate = gate + size_t(i) * H * HD;
            a1.out = out[1] + size_t(i) * H * HD; a1.nq = 1; a1.kc = q[rseq[i]].kc; a1.vc = q[rseq[i]].vc;
            ck(cudaMemcpy(dpos, &rpos[i], 4, cudaMemcpyHostToDevice), "pos");
            a1.dpos = dpos;
            tqllm_cuda::inkling2_attention_decode(a1, 0);
            ck(cudaDeviceSynchronize(), "attention");
        }
        std::snprintf(what, sizeof what, "attention_decode_rows == per-sequence queries (%s)", full ? "full" : "sliding");
        report(what, same(out[0], out[1], size_t(n) * H * HD));
        for (void * p : {(void *) qv, (void *) rs, (void *) sink, (void *) gate, (void *) qs, (void *) rsc, (void *) rp, (void *) part, (void *) out[0], (void *) out[1]})
            cudaFree(p);
    }
    // conv_static of the attention-out / ffn streams, with the residual add (and the round of the ffn one)
    for (int which = 2; which < 4; ++which) {
        bf16 * x = up(rand_bf(size_t(n) * D, 1.0f));
        float * w = up(rand_f(size_t(D) * 4, 0.3f)), * add = up(rand_f(size_t(n) * D, 1.0f)), * y[2];
        for (int k = 0; k < 2; ++k) ck(cudaMalloc(&y[k], size_t(n) * D * 4), "y");
        K::conv_static_rows(x, w, R, which, y[0], nullptr, n, D, add, which == 3, 0);
        for (int i = 0; i < n; ++i)
            K::conv_static(x + size_t(i) * D, w, q[rseq[i]].conv[1][which], y[1] + size_t(i) * D, nullptr, 1, D, 0, add + size_t(i) * D, which == 3);
        ck(cudaDeviceSynchronize(), "conv static");
        bool c = same(y[0], y[1], size_t(n) * D);
        for (int j = 0; j < S; ++j) c = c && same(q[j].conv[0][which], q[j].conv[1][which], size_t(D) * 3);
        std::snprintf(what, sizeof what, "conv_static_rows == per-sequence steps (stream %d, %s)", which, full ? "full" : "sliding");
        report(what, c);
        cudaFree(x); cudaFree(w); cudaFree(add); cudaFree(y[0]); cudaFree(y[1]);
    }
    for (auto & z : q) {
        cudaFree(z.kc); cudaFree(z.vc); cudaFree(z.dpages);
        for (int w = 0; w < 2; ++w) for (int c = 0; c < 4; ++c) cudaFree(z.conv[w][c]);
    }
    cudaFree(kpool); cudaFree(vpool);
    for (void * p : {(void *) dtab, (void *) drseq, (void *) drpos, (void *) kraw, (void *) vraw, (void *) kdyn, (void *) vdyn, (void *) wk, (void *) wv,
                     (void *) kt[0], (void *) kt[1], (void *) vt[0], (void *) vt[1], (void *) dpos})
        cudaFree(p);
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { std::printf("no CUDA device: skipped\n"); return 77; }
    test_rows(true, true);
    test_rows(true, false);
    test_rows(false, false);
    std::printf(ok ? "inkling2-rows: PASS\n" : "inkling2-rows: FAIL\n");
    return ok ? 0 : 1;
}
