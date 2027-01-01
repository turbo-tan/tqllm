// moe_dedup_maps (device-built slot and dedup maps for a layer whose bank holds every expert) must equal the host build
// of the split path: same groups in the same order, same slot, columns, inputs and outputs; the groups after them slot -1.
// moe_topk_dedup (one launch) must equal moe_topk + moe_dedup_maps (+ moe_tail_skip between them), and decline n > 32.
#include "experts/moe_kernels.cuh"
#include "formats/weight/quant_kernels.cuh"
#include "models/qwen/qwen4exp/decode_rules.hpp"
#include "moe_topk_parity_test.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>
static void check(cudaError_t x) { if (x != cudaSuccess) throw std::runtime_error(cudaGetErrorString(x)); }
int main() {
    constexpr int DS = tqllm_cuda::kDedupStride, DC = tqllm_cuda::kDedupCols;
    const int experts = 512; bool ok = true; int cases = 0;
    for (int topk : {8, 10}) for (int n = 1; n <= 64; n = n < 8 ? n + 1 : n * 2) for (int skew = 0; skew < 3; ++skew) {
        std::mt19937 rng(topk * 1000 + n * 10 + skew); const int A = n * topk;
        std::vector<int> slot_of(experts); std::iota(slot_of.begin(), slot_of.end(), 0); std::shuffle(slot_of.begin(), slot_of.end(), rng);
        // skew 0: any expert; 1: 24 experts (many groups of more than kDedupCols); 2: 3 experts
        const int pool = skew == 0 ? experts : skew == 1 ? 24 : 3;
        std::vector<int> ids(A);
        for (int t = 0; t < n; ++t) {  // distinct experts within a token, as top-k gives
            std::vector<int> e(experts); std::iota(e.begin(), e.end(), 0); std::shuffle(e.begin(), e.begin() + pool, rng);
            for (int q = 0; q < topk; ++q) ids[t * topk + q] = e[size_t(q % pool)];
        }
        std::vector<int> want_gu(size_t(A) * DS, -1), want_dn(want_gu.size(), -1); int G = 0;
        for (int part = 0; part < 2; ++part) {
            int * out = (part ? want_dn : want_gu).data(); std::vector<int> open_at(size_t(experts) + 1, -1); int g = 0;
            for (int a = 0; a < A; ++a) {
                const int slot = slot_of[ids[a]]; int & at = open_at[size_t(slot)];
                if (at < 0 || out[at * DS + 1] == DC) { at = g++; out[at * DS] = slot; out[at * DS + 1] = 0; }
                int * e = out + at * DS; const int col = e[1]++;
                e[2 + col] = part ? a : a / topk; e[2 + DC + col] = a;
            }
            G = g;
        }
        int * d_ids, * d_so, * d_slots, * d_gu, * d_dn;
        check(cudaMalloc(&d_ids, A * 4)); check(cudaMalloc(&d_so, experts * 4)); check(cudaMalloc(&d_slots, A * 4));
        check(cudaMalloc(&d_gu, size_t(A) * DS * 4)); check(cudaMalloc(&d_dn, size_t(A) * DS * 4));
        check(cudaMemcpy(d_ids, ids.data(), A * 4, cudaMemcpyHostToDevice)); check(cudaMemcpy(d_so, slot_of.data(), experts * 4, cudaMemcpyHostToDevice));
        tqllm_cuda::moe_dedup_maps(d_ids, d_so, A, topk, d_slots, d_gu, d_dn, A, nullptr);
        std::vector<int> slots(A), gu(size_t(A) * DS), dn(gu.size());
        check(cudaMemcpy(slots.data(), d_slots, A * 4, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(gu.data(), d_gu, gu.size() * 4, cudaMemcpyDeviceToHost)); check(cudaMemcpy(dn.data(), d_dn, dn.size() * 4, cudaMemcpyDeviceToHost));
        bool same = true;
        for (int a = 0; a < A; ++a) same &= slots[a] == slot_of[ids[a]];
        for (int g = 0; g < A; ++g) for (int part = 0; part < 2; ++part) {
            const int * w = (part ? want_dn : want_gu).data() + g * DS, * got = (part ? dn : gu).data() + g * DS;
            if (g >= G) { same &= got[0] == -1; continue; }
            same &= got[0] == w[0] && got[1] == w[1];
            for (int c = 0; c < w[1]; ++c) same &= got[2 + c] == w[2 + c] && got[2 + DC + c] == w[2 + DC + c];
        }
        // the same maps from the routed ids alone, each token's last assignment taken as the extra (shared) expert:
        // the ids as moe_extend_ids widens them are ids[] with that last column set to `extra`
        if (topk >= 2) {
            const int extra = experts - 1;
            std::vector<int> routed(size_t(n) * (topk - 1)), wide(ids);
            for (int t = 0; t < n; ++t) {
                for (int q = 0; q < topk - 1; ++q) routed[size_t(t) * (topk - 1) + q] = ids[t * topk + q];
                wide[t * topk + topk - 1] = extra;
            }
            int * d_r, * d_w, * d_gu2, * d_dn2;
            check(cudaMalloc(&d_r, routed.size() * 4)); check(cudaMalloc(&d_w, A * 4));
            check(cudaMalloc(&d_gu2, size_t(A) * DS * 4)); check(cudaMalloc(&d_dn2, size_t(A) * DS * 4));
            check(cudaMemcpy(d_r, routed.data(), routed.size() * 4, cudaMemcpyHostToDevice));
            check(cudaMemcpy(d_w, wide.data(), A * 4, cudaMemcpyHostToDevice));
            tqllm_cuda::moe_dedup_maps(d_w, d_so, A, topk, nullptr, d_gu, d_dn, A, nullptr);
            tqllm_cuda::moe_dedup_maps(d_r, d_so, A, topk, nullptr, d_gu2, d_dn2, A, nullptr, extra);
            std::vector<int> a1(size_t(A) * DS), a2(a1.size()), b1(a1.size()), b2(a1.size());
            check(cudaMemcpy(a1.data(), d_gu, a1.size() * 4, cudaMemcpyDeviceToHost)); check(cudaMemcpy(a2.data(), d_gu2, a2.size() * 4, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(b1.data(), d_dn, b1.size() * 4, cudaMemcpyDeviceToHost)); check(cudaMemcpy(b2.data(), d_dn2, b2.size() * 4, cudaMemcpyDeviceToHost));
            if (a1 != a2 || b1 != b2) { std::printf("FAIL extra expert: topk %d n %d skew %d\n", topk, n, skew); ok = false; }
            cudaFree(d_r); cudaFree(d_w); cudaFree(d_gu2); cudaFree(d_dn2);
        }
        // --exact off tail skip on the device-map path (moe_tail_skip) = the split path's host rule (tail_skip_targets, then
        // moe_skip_weights): a layer must give the same output whether or not its bank holds every expert (up to 11-29 the
        // device-map path skipped nothing)
        for (int r : {0, 3, tqllm::flashnext::kTailSkipRank}) {
            std::vector<float> w(A); for (auto & x : w) x = float(rng() % 1000 + 1) / 1000.f;
            const std::vector<int> routed(ids.begin(), ids.end());
            const auto to = tqllm::flashnext::tail_skip_targets(routed, topk, r);
            std::vector<int> want_ids(ids), mask(A, 0); std::vector<float> want_w(w);
            for (int a = 0; a < A; ++a) if (to[a] >= 0) { want_ids[a] = to[a]; mask[a] = 1; }
            int * d_m; float * d_w, * d_hw;
            check(cudaMalloc(&d_m, A * 4)); check(cudaMalloc(&d_w, A * 4)); check(cudaMalloc(&d_hw, A * 4));
            check(cudaMemcpy(d_m, mask.data(), A * 4, cudaMemcpyHostToDevice)); check(cudaMemcpy(d_hw, w.data(), A * 4, cudaMemcpyHostToDevice));
            if (r > 0) tqllm_cuda::moe_skip_weights(d_hw, d_m, n, topk, tqllm::flashnext::kTailSkipRenorm, nullptr);
            check(cudaMemcpy(want_w.data(), d_hw, A * 4, cudaMemcpyDeviceToHost));
            bool skip_same = true;
            for (int rep = 0; rep < 2; ++rep) {  // the same input twice: the same output
                check(cudaMemcpy(d_ids, ids.data(), A * 4, cudaMemcpyHostToDevice)); check(cudaMemcpy(d_w, w.data(), A * 4, cudaMemcpyHostToDevice));
                tqllm_cuda::moe_tail_skip(d_ids, d_w, n, topk, r, tqllm::flashnext::kTailSkipRenorm, nullptr);
                std::vector<int> got_ids(A); std::vector<float> got_w(A);
                check(cudaMemcpy(got_ids.data(), d_ids, A * 4, cudaMemcpyDeviceToHost)); check(cudaMemcpy(got_w.data(), d_w, A * 4, cudaMemcpyDeviceToHost));
                skip_same &= got_ids == want_ids && std::memcmp(got_w.data(), want_w.data(), size_t(A) * 4) == 0;
            }
            if (!skip_same) { std::printf("FAIL tail skip on the device: topk %d n %d skew %d R %d\n", topk, n, skew, r); ok = false; }
            cudaFree(d_m); cudaFree(d_w); cudaFree(d_hw);
        }
        if (!same) { std::printf("FAIL topk %d n %d skew %d (groups %d)\n", topk, n, skew, G); ok = false; }
        ++cases;
        cudaFree(d_ids); cudaFree(d_so); cudaFree(d_slots); cudaFree(d_gu); cudaFree(d_dn);
    }
    // moe_topk_dedup (top-k and the maps in one launch, 256 experts) = moe_topk then moe_dedup_maps: the same ids, weights,
    // slots and maps (every group header; for a used group its column count and those columns), bit for bit. 32 n threads
    // in one block: n > 32 must decline (the caller then runs the two launches).
    for (int tail : {0, 6, 7}) for (int n : {1, 2, 3, 6, 8, 16, 32, 33, 64}) {
        const int e = 256, k = 8, A = n * k; std::mt19937 rng(77 + n); std::normal_distribution<float> nd(0.f, 2.f);
        std::vector<float> logits(size_t(n) * (e + 1)); for (auto & v : logits) v = nd(rng);
        std::vector<int> slot_of(e); std::iota(slot_of.begin(), slot_of.end(), 0); std::shuffle(slot_of.begin(), slot_of.end(), rng);
        float * d_l, * d_w[2], * d_sw[2]; int * d_so, * d_id[2], * d_sl[2], * d_gu[2], * d_dn[2];
        check(cudaMalloc(&d_l, logits.size() * 4)); check(cudaMalloc(&d_so, e * 4));
        check(cudaMemcpy(d_l, logits.data(), logits.size() * 4, cudaMemcpyHostToDevice)); check(cudaMemcpy(d_so, slot_of.data(), e * 4, cudaMemcpyHostToDevice));
        for (int i = 0; i < 2; ++i) {
            check(cudaMalloc(&d_w[i], A * 4)); check(cudaMalloc(&d_sw[i], n * 4)); check(cudaMalloc(&d_id[i], A * 4)); check(cudaMalloc(&d_sl[i], A * 4));
            check(cudaMalloc(&d_gu[i], size_t(A) * DS * 4)); check(cudaMalloc(&d_dn[i], size_t(A) * DS * 4));
        }
        tqllm_cuda::moe_topk(d_l, d_id[0], d_w[0], d_sw[0], e, k, n, 1.f, nullptr);
        tqllm_cuda::moe_tail_skip(d_id[0], d_w[0], n, k, tail, true, nullptr);
        tqllm_cuda::moe_dedup_maps(d_id[0], d_so, A, k, d_sl[0], d_gu[0], d_dn[0], A, nullptr);
        const bool ran = tqllm_cuda::moe_topk_dedup(d_l, d_id[1], d_w[1], d_sw[1], e, k, n, 1.f, d_so, d_sl[1], d_gu[1], d_dn[1], A, nullptr, tail, true);
        check(cudaDeviceSynchronize());
        auto get = [&](const void * p, size_t count) { std::vector<int> v(count); check(cudaMemcpy(v.data(), p, count * 4, cudaMemcpyDeviceToHost)); return v; };
        auto same_map = [&](const std::vector<int> & x, const std::vector<int> & y) {
            for (int g = 0; g < A; ++g) {
                const int * a = x.data() + size_t(g) * DS, * b = y.data() + size_t(g) * DS;
                if (a[0] != b[0]) return false;
                if (a[0] < 0) continue;
                if (a[1] != b[1] || a[1] < 1 || a[1] > DC) return false;
                for (int col = 0; col < a[1]; ++col) if (a[2 + col] != b[2 + col] || a[2 + DC + col] != b[2 + DC + col]) return false;
            }
            return true;
        };
        if (32 * n > 1024) {
            if (ran) { std::printf("FAIL top-k + maps in one launch: n %d ran past 1024 threads\n", n); ok = false; }
        } else {
            const bool same = ran && get(d_id[0], A) == get(d_id[1], A) && get(d_w[0], A) == get(d_w[1], A) && get(d_sw[0], n) == get(d_sw[1], n) &&
                              get(d_sl[0], A) == get(d_sl[1], A) && same_map(get(d_gu[0], size_t(A) * DS), get(d_gu[1], size_t(A) * DS)) &&
                              same_map(get(d_dn[0], size_t(A) * DS), get(d_dn[1], size_t(A) * DS));
            if (!same) { std::printf("FAIL top-k + maps in one launch: tail %d n %d%s\n", tail, n, ran ? "" : " (not launched)"); ok = false; }
        }
        ++cases;
        cudaFree(d_l); cudaFree(d_so);
        for (int i = 0; i < 2; ++i) { cudaFree(d_w[i]); cudaFree(d_sw[i]); cudaFree(d_id[i]); cudaFree(d_sl[i]); cudaFree(d_gu[i]); cudaFree(d_dn[i]); }
    }
    if (!moe_topk_parity_test::run_moe_topk_warp_parity_tests("dedup-maps")) ok = false;
    ++cases;
    // moe_dedup_stats runtime smoke check (exercises cudaMemcpyFromSymbol + nullptr guard).
    {
        tqllm_cuda::moe_dedup_stats(nullptr);
        unsigned long long stats[3] = {123ull, 456ull, 789ull};
        tqllm_cuda::moe_dedup_stats(stats);
        if (cudaGetLastError() != cudaSuccess) { std::puts("FAIL moe_dedup_stats CUDA error"); ok = false; }
    }
    std::printf("%s: %d cases\n", ok ? "dedup maps OK" : "dedup maps FAILED", cases);
    return ok ? 0 : 1;
}
