// ds41_indexer_select against a CPU sort of the same scores: key ids, their order and the count must be equal, on random and
// adversarial rows (ties, signed scores, masks that keep nothing or too little, fewer keys than top_k, block borders).
#include "ds41_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
}  // namespace

void test_indexer_select() {
    // small ties+mask (top_k=32) & production scale (top_k=512, fast 2-pass + fallback).
    // The contract the shared QSA top-k does not have (see ds41_indexer_select): head weights are signed, so scores are
    // too; masked keys score -inf and are still taken, lowest index first, when fewer than top_k keys are left.
    enum class Weights { positive, mixed, negative };
    enum class Mask { pattern, none_kept, one_block };
    auto check_indexer_select = [](int top_k, int T, int pos0, int max_blocks_in, bool use_mask, int tie_end,
                                   uint32_t seed, Weights weights = Weights::positive, Mask mask = Mask::pattern) {
        constexpr int idx_h = 32, idx_d = 128, cand_blk = 8, ratio = 1;
        const int max_valid = (pos0 + T) / ratio;
        const int stride_blk = (max_valid + cand_blk - 1) / cand_blk;
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        std::vector<float> h_iq(size_t(T) * idx_h * idx_d), h_iw(size_t(T) * idx_h), h_ik(size_t(max_valid) * idx_d);
        for (float &v : h_iq) v = dist(rng);
        for (float &v : h_iw) {
            v = dist(rng);
            if (weights != Weights::mixed) v = std::fabs(v) + 0.1f;
            if (weights == Weights::negative) v = -v;
        }
        for (float &v : h_ik) v = dist(rng);
        const int tie_beg = (tie_end > 2000) ? 0 : 100;
        for (int k = tie_beg; k < tie_end; ++k)
            std::copy_n(h_ik.data() + size_t(tie_beg) * idx_d, idx_d, h_ik.data() + size_t(k) * idx_d);
        std::vector<uint8_t> h_mask(size_t(T) * stride_blk, 0);
        for (int t = 0; t < T; ++t)
            for (int b = 0; b < stride_blk; ++b)
                h_mask[size_t(t) * stride_blk + b] = uint8_t(mask == Mask::none_kept   ? 0
                                                             : mask == Mask::one_block ? (b == 2)
                                                             : top_k == 32             ? ((b % 4) == 0)
                                                                                       : ((b % 3) != 0));

        float *d_iq = nullptr, *d_iw = nullptr, *d_ik = nullptr, *d_sc = nullptr, *d_bm = nullptr;
        uint8_t *d_m = nullptr;
        int *d_ids = nullptr, *d_cnt = nullptr;
        check(cudaMalloc(&d_iq, h_iq.size() * sizeof(float)));
        check(cudaMalloc(&d_iw, h_iw.size() * sizeof(float)));
        check(cudaMalloc(&d_ik, h_ik.size() * sizeof(float)));
        check(cudaMalloc(&d_sc, size_t(T) * max_valid * sizeof(float)));
        check(cudaMalloc(&d_bm, size_t(T) * stride_blk * sizeof(float)));
        check(cudaMalloc(&d_ids, size_t(T) * top_k * sizeof(int)));
        check(cudaMalloc(&d_cnt, size_t(T) * sizeof(int)));
        if (use_mask) {
            check(cudaMalloc(&d_m, h_mask.size()));
            check(cudaMemcpy(d_m, h_mask.data(), h_mask.size(), cudaMemcpyHostToDevice));
        }
        check(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * sizeof(float), cudaMemcpyHostToDevice));

        tqllm_cuda::ds41_indexer_select(d_iq, d_iw, d_ik, d_m, d_m, d_ids, d_cnt, d_sc, d_bm,
                                        idx_h, idx_d, top_k, cand_blk, max_blocks_in, false, use_mask, ratio,
                                        pos0, max_valid, stride_blk, T, nullptr, stride_blk, false, false);
        check(cudaDeviceSynchronize());
        std::vector<float> sc(size_t(T) * max_valid);
        std::vector<int> got_ids(size_t(T) * top_k), got_cnt(T);
        check(cudaMemcpy(sc.data(), d_sc, sc.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got_ids.data(), d_ids, got_ids.size() * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got_cnt.data(), d_cnt, got_cnt.size() * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaFree(d_iq)); check(cudaFree(d_iw)); check(cudaFree(d_ik)); check(cudaFree(d_sc));
        check(cudaFree(d_bm)); if (d_m) check(cudaFree(d_m)); check(cudaFree(d_ids)); check(cudaFree(d_cnt));

        for (int t = 0; t < T; ++t) {
            const int vlen = (pos0 + t + 1) / ratio;
            const int take = std::min(top_k, vlen);
            if (got_cnt[t] != take) throw std::runtime_error("indexer_select count mismatch");
            std::vector<int> idx(static_cast<size_t>(vlen));
            std::iota(idx.begin(), idx.end(), 0);
            const float *row = sc.data() + size_t(t) * max_valid;
            if (max_valid > top_k) {  // else no scores are computed: every key is taken
                bool negative = false;
                for (int k = 0; k < vlen; ++k) {
                    const bool kept = !use_mask || h_mask[size_t(t) * stride_blk + k / cand_blk];
                    if (kept ? !std::isfinite(row[k]) : row[k] != -INFINITY)
                        throw std::runtime_error("indexer_select score does not follow the candidate mask");
                    negative |= kept && row[k] < 0.0f;
                }
                if (weights == Weights::negative && mask != Mask::none_kept && !negative)
                    throw std::runtime_error("indexer_select test has no negative score");
                std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return row[a] > row[b]; });
            }
            idx.resize(size_t(take));
            std::sort(idx.begin(), idx.end());
            for (int i = 0; i < take; ++i)
                if (got_ids[size_t(t) * top_k + i] != idx[size_t(i)])
                    throw std::runtime_error("indexer_select selected IDs differ from CPU sort");
        }
    };
    check_indexer_select(32, 5, 1020, 16, true, 260, 54321u);
    check_indexer_select(512, 4, 4096, 256, true, 300, 77777u);
    check_indexer_select(512, 4, 4096, 256, false, 3000, 88888u);
    for (Weights w : {Weights::mixed, Weights::negative})
        for (bool masked : {false, true}) {
            check_indexer_select(32, 5, 1020, 16, masked, 260, 101u, w);
            check_indexer_select(512, 4, 4096, 256, masked, 300, 102u, w);
            check_indexer_select(2048, 3, 4096, 256, masked, 300, 103u, w);  // above the 1,024 of the fast path
        }
    for (int top_k : {32, 512}) {
        check_indexer_select(top_k, 4, 1022, 16, true, 0, 104u, Weights::mixed, Mask::none_kept);
        check_indexer_select(top_k, 4, 4096, 16, true, 0, 105u, Weights::mixed, Mask::none_kept);
        check_indexer_select(top_k, 4, 1022, 16, true, 0, 106u, Weights::mixed, Mask::one_block);
        check_indexer_select(top_k, 4, 4096, 16, true, 0, 107u, Weights::mixed, Mask::one_block);
        check_indexer_select(top_k, 3, top_k - 2, 16, false, 0, 108u, Weights::mixed);  // top_k - 1, top_k, top_k + 1 keys
        check_indexer_select(top_k, 3, top_k - 2, 16, true, 0, 109u, Weights::mixed);
        check_indexer_select(top_k, 2, top_k - 2, 16, false, 0, 110u, Weights::mixed);  // never more keys than top_k
        check_indexer_select(top_k, 2, 4096, 16, false, 4098, 111u, Weights::negative);  // every score tied
    }
    for (int border : {256, 1024, 2048}) check_indexer_select(32, 4, border - 2, 16, false, 0, 112u, Weights::mixed);
}
