// ds41_indexer_select against a CPU sort of the same scores: key ids, their order and the count must be equal, on random and
// adversarial rows (ties, signed scores, masks that keep nothing or too little, fewer keys than top_k, block borders).
#include "ds41_kernels.cuh"
#include "ds41_fp4_kv.cuh"
#include "device_caps.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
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

    // Pre-dequantized FP16 TC indexer paths (unmasked XOR-swizzled 2-CTAs/SM, is_cand_src cand_blk_out top-k reuse,
    // and masked compacted skip_masked_writes=false/true with +1e30f poisoned scratch + fallback masking).
    if (!tqllm::has_mma_m16n8()) return;

    enum class TcMask { none, sparse_clustered, none_kept, one_block, overflow_2200 };
    auto check_tc_f16 = [](int top_k, int T, int pos0, int ratio, int cand_top_k, bool is_cand_src,
                           TcMask mask_kind, bool skip_masked, bool all_tied, uint32_t seed,
                           bool odd_stride = false, int blk_stride_override = -1) {
        constexpr int idx_h = 32, idx_d = 128, cand_blk = 8;
        const int max_valid = (pos0 + T) / ratio;
        const int stride = odd_stride ? (max_valid | 1) : ((max_valid + 7) & ~7);
        const int nb_max = (max_valid + cand_blk - 1) / cand_blk;
        const int blk_stride = blk_stride_override >= 0 ? blk_stride_override : ((nb_max + 7) & ~7);
        const bool use_mask = (mask_kind != TcMask::none);
        const size_t ik_rb = tqllm_cuda::ds41_fp4_row_bytes(idx_d, 32);

        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        std::vector<float> h_iq(size_t(T) * idx_h * idx_d), h_iw(size_t(T) * idx_h), h_ik(size_t(max_valid) * idx_d);
        if (all_tied && is_cand_src) {
            // Strictly positive iq/iw so k0=+0.5 gives >0 tied scores, 2*k0 gives strict winners on top_k-1 distinct
            // blocks, and -k0 on the newest block nb_max-1 gives 0.0f while bmax[nb_max-1]=INF steals 1 candidate slot.
            std::uniform_real_distribution<float> pos_dist(0.25f, 1.0f);
            for (float &v : h_iq) v = pos_dist(rng);
            for (float &v : h_iw) v = pos_dist(rng);
            std::fill(h_ik.begin(), h_ik.end(), 0.5f);
            for (int b = 0; b < std::min(top_k - 1, nb_max - 1); ++b) {
                const size_t row = size_t(b) * cand_blk;
                std::fill_n(h_ik.data() + row * idx_d, idx_d, 1.0f);
            }
            if (nb_max > 0) {
                const int last_start = (nb_max - 1) * cand_blk;
                for (int r = last_start; r < max_valid; ++r)
                    std::fill_n(h_ik.data() + size_t(r) * idx_d, idx_d, -0.5f);
            }
        } else {
            for (float &v : h_iq) v = dist(rng);
            for (float &v : h_iw) v = dist(rng);  // mixed signed weights
            if (all_tied) {
                std::vector<float> k0(idx_d);
                for (float &v : k0) v = dist(rng);
                for (int r = 0; r < max_valid; ++r) std::copy_n(k0.data(), idx_d, h_ik.data() + size_t(r) * idx_d);
            } else {
                for (float &v : h_ik) v = dist(rng);
            }
        }

        const size_t mask_bytes = std::max<size_t>(1u, size_t(T) * size_t(blk_stride));
        std::vector<uint8_t> h_mask(mask_bytes, 0);
        if (use_mask && blk_stride > 0) {
            const int lim_b = std::min(nb_max, blk_stride);
            for (int t = 0; t < T; ++t) {
                uint8_t *row = h_mask.data() + size_t(t) * size_t(blk_stride);
                if (mask_kind == TcMask::none_kept) {
                    // all 0
                } else if (mask_kind == TcMask::one_block) {
                    if (lim_b > 2) row[2] = 1;
                } else if (mask_kind == TcMask::overflow_2200) {
                    // Keep > 2048 blocks so k_idx_topk overflows active_blks[2048] and exercises mask_unwritten fallback.
                    for (int b = 0; b < lim_b; ++b) row[b] = uint8_t((b % 8) != 0);
                } else {
                    // Clustered active blocks leaving empty 128-block CTA chunks to exercise lazy iq_s loading.
                    for (int b = 0; b < std::min(16, lim_b); ++b) row[b] = 1;
                    const int c1 = std::min(lim_b - 1, 300 + (t % 3));
                    for (int b = c1; b < std::min(lim_b, c1 + 48); ++b) row[b] = 1;
                    for (int b = std::max(0, lim_b - 24); b < lim_b; ++b) row[b] = 1;
                }
            }
        }

        float *d_iq = nullptr, *d_iw = nullptr, *d_ik = nullptr;
        float *d_sc0 = nullptr, *d_sc1 = nullptr, *d_bm0 = nullptr, *d_bm1 = nullptr;
        uint8_t *d_ik4 = nullptr, *d_m0 = nullptr, *d_m1 = nullptr;
        __half *d_ik16 = nullptr;
        int *d_id0 = nullptr, *d_id1 = nullptr, *d_c0 = nullptr, *d_c1 = nullptr;
        check(cudaMalloc(&d_iq, h_iq.size() * sizeof(float)));
        check(cudaMalloc(&d_iw, h_iw.size() * sizeof(float)));
        check(cudaMalloc(&d_ik, h_ik.size() * sizeof(float)));
        check(cudaMalloc(&d_ik4, size_t(max_valid) * ik_rb));
        check(cudaMalloc(&d_ik16, size_t(max_valid) * idx_d * sizeof(__half)));
        check(cudaMalloc(&d_sc0, size_t(T) * stride * sizeof(float)));
        check(cudaMalloc(&d_sc1, size_t(T) * stride * sizeof(float)));
        check(cudaMalloc(&d_bm0, std::max<size_t>(1u, size_t(T) * size_t(blk_stride)) * sizeof(float)));
        check(cudaMalloc(&d_bm1, std::max<size_t>(1u, size_t(T) * size_t(blk_stride)) * sizeof(float)));
        check(cudaMalloc(&d_m0, h_mask.size()));
        check(cudaMalloc(&d_m1, h_mask.size()));
        check(cudaMalloc(&d_id0, size_t(T) * top_k * sizeof(int)));
        check(cudaMalloc(&d_id1, size_t(T) * top_k * sizeof(int)));
        check(cudaMalloc(&d_c0, size_t(T) * sizeof(int)));
        check(cudaMalloc(&d_c1, size_t(T) * sizeof(int)));

        // Poison d_sc1 with huge +1e30f canary: if skip_masked ever leaked an unwritten slot into top-k or
        // touched padding past valid_len, it would immediately corrupt results.
        constexpr float kPoison = 1e30f;
        std::vector<float> h_poison(size_t(T) * stride, kPoison);
        check(cudaMemcpy(d_sc0, h_poison.data(), h_poison.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_sc1, h_poison.data(), h_poison.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_m0, h_mask.data(), h_mask.size(), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_m1, h_mask.data(), h_mask.size(), cudaMemcpyHostToDevice));

        tqllm_cuda::ds41_fp4_round(d_iq, T * idx_h, idx_d, 32, false, nullptr);
        tqllm_cuda::ds41_ckv_write_fp4(nullptr, d_ik, nullptr, d_ik4, 0, idx_d, 0, max_valid, nullptr);
        if (!tqllm_cuda::ds41_dequant_ik_fp4_to_f16(d_ik4, d_ik16, max_valid, idx_d, nullptr))
            throw std::runtime_error("ds41_dequant_ik_fp4_to_f16 unexpectedly returned false");

        // Reference: direct FP4 TC kernel (ik_f16=nullptr, skip_masked=false).
        tqllm_cuda::ds41_indexer_select(d_iq, d_iw, d_ik4, use_mask ? d_m0 : nullptr, is_cand_src ? d_m0 : nullptr,
                                        d_id0, d_c0, d_sc0, d_bm0, idx_h, idx_d, top_k, cand_blk, cand_top_k,
                                        is_cand_src, use_mask, ratio, pos0, stride, blk_stride, T, nullptr,
                                        blk_stride, true, true, nullptr, 0, nullptr, false);
        // Under test: pre-dequantized ik_f16 TC path (+ optional skip_masked_writes).
        tqllm_cuda::ds41_indexer_select(d_iq, d_iw, d_ik4, use_mask ? d_m1 : nullptr, is_cand_src ? d_m1 : nullptr,
                                        d_id1, d_c1, d_sc1, d_bm1, idx_h, idx_d, top_k, cand_blk, cand_top_k,
                                        is_cand_src, use_mask, ratio, pos0, stride, blk_stride, T, nullptr,
                                        blk_stride, true, true, nullptr, 0, d_ik16, skip_masked);
        check(cudaDeviceSynchronize());

        std::vector<float> sc0(size_t(T) * stride), sc1(size_t(T) * stride);
        std::vector<int> id0(size_t(T) * top_k), id1(size_t(T) * top_k), c0(T), c1(T);
        std::vector<uint8_t> m0(h_mask.size()), m1(h_mask.size());
        check(cudaMemcpy(sc0.data(), d_sc0, sc0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(sc1.data(), d_sc1, sc1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(id0.data(), d_id0, id0.size() * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(id1.data(), d_id1, id1.size() * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(c0.data(), d_c0, c0.size() * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(c1.data(), d_c1, c1.size() * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(m0.data(), d_m0, m0.size(), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(m1.data(), d_m1, m1.size(), cudaMemcpyDeviceToHost));
        check(cudaFree(d_iq)); check(cudaFree(d_iw)); check(cudaFree(d_ik)); check(cudaFree(d_ik4));
        check(cudaFree(d_ik16)); check(cudaFree(d_sc0)); check(cudaFree(d_sc1)); check(cudaFree(d_bm0));
        check(cudaFree(d_bm1)); check(cudaFree(d_m0)); check(cudaFree(d_m1)); check(cudaFree(d_id0));
        check(cudaFree(d_id1)); check(cudaFree(d_c0)); check(cudaFree(d_c1));

        if (c0 != c1 || id0 != id1)
            throw std::runtime_error("tc_f16 topk mismatch (T=" + std::to_string(T) + " pos0=" + std::to_string(pos0) +
                                     " skip=" + std::to_string(int(skip_masked)) + ")");
        if (is_cand_src && m0 != m1)
            throw std::runtime_error("tc_f16 cand_blk_out mismatch");
        const bool expect_skip = skip_masked && use_mask && !is_cand_src && blk_stride > 0 && T >= 4;
        for (int t = 0; t < T; ++t) {
            const int vlen = (pos0 + t + 1) / ratio;
            const float *r0 = sc0.data() + size_t(t) * stride;
            const float *r1 = sc1.data() + size_t(t) * stride;
            for (int k = 0; k < stride; ++k) {
                if (k >= vlen) {
                    if (r1[k] != kPoison) throw std::runtime_error("tc_f16 overwrote score row padding");
                } else {
                    const int blk = k / cand_blk;
                    const bool kept = !use_mask || (blk < blk_stride && h_mask[size_t(t) * size_t(blk_stride) + blk]);
                    if (!kept && expect_skip) {
                        if (r1[k] != kPoison) throw std::runtime_error("tc_f16 skip_masked unexpectedly wrote masked slot");
                    } else if (std::memcmp(r0 + k, r1 + k, sizeof(float)) != 0) {
                        throw std::runtime_error("tc_f16 score bits differ from direct FP4 TC kernel");
                    }
                }
            }
            // Independent CPU oracle check against sc0 (verifies cand_blk_out reuse and skip_masked fallback).
            const int take = std::min(top_k, vlen);
            if (c1[t] != take) throw std::runtime_error("tc_f16 count mismatch");
            std::vector<int> idx(static_cast<size_t>(vlen));
            std::iota(idx.begin(), idx.end(), 0);
            if (max_valid > top_k)
                std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return r0[a] > r0[b]; });
            idx.resize(size_t(take));
            std::sort(idx.begin(), idx.end());
            for (int i = 0; i < take; ++i)
                if (id1[size_t(t) * top_k + i] != idx[size_t(i)])
                    throw std::runtime_error("tc_f16 selected IDs differ from CPU stable_sort oracle");
        }
    };

    // Unmasked + is_cand_src (both small and > 16384 keys exercising cand_blk_out reuse in k_idx_topk):
    check_tc_f16(512, 5, 2000, 1, 64, false, TcMask::none, false, false, 201u, /*odd_stride=*/true);
    check_tc_f16(512, 17, 6000, 2, 128, false, TcMask::none, false, false, 202u);
    check_tc_f16(512, 9, 19991, 1, 2048, true, TcMask::none, false, false, 203u);   // > 2048 blocks: reuses cand_blk_out
    check_tc_f16(512, 5, 19995, 1, 513, true, TcMask::none, false, true, 204u);     // tight cand_top_k == top_k + 1 + 511 distinct winners
    check_tc_f16(512, 5, 19995, 1, 512, true, TcMask::none, false, true, 205u);     // cand_top_k == top_k: must NOT reuse
    check_tc_f16(512, 5, 19995, 1, 2049, true, TcMask::none, false, false, 213u);   // > 2048 active_blks cap: must NOT reuse
    // Mixed valid_len == 0 inside a 4-token CTA (t=0 has vlen=0, t=1..3 have vlen=1..2):
    check_tc_f16(1, 4, 0, 2, 8, false, TcMask::none, false, false, 214u);
    check_tc_f16(1, 4, 0, 2, 8, false, TcMask::sparse_clustered, true, false, 215u);
    // Multi-window wb += 128 (blocks_per_cta == 256) & groups_per_cta > 4 (T=64, nb_max=4200):
    check_tc_f16(512, 64, 33536, 1, 2048, false, TcMask::none, false, false, 216u);
    for (bool skip : {false, true}) {
        check_tc_f16(512, 64, 33536, 1, 2048, false, TcMask::sparse_clustered, skip, false, 217u);
        check_tc_f16(512, 9, 4991, 1, 2048, false, TcMask::sparse_clustered, skip, false, 206u);
        check_tc_f16(512, 5, 4995, 2, 2048, false, TcMask::sparse_clustered, skip, false, 207u, /*odd_stride=*/true);
        check_tc_f16(512, 4, 2044, 1, 2048, false, TcMask::none_kept, skip, false, 208u);
        check_tc_f16(512, 4, 2044, 1, 2048, false, TcMask::one_block, skip, false, 209u);
        // valid_len > 2048 -> bin_cnt > kMaxBinCand (use_fast2 == false) -> radix_topk_threshold with mask_unwritten:
        check_tc_f16(512, 4, 4096, 1, 2048, false, TcMask::none_kept, skip, false, 218u);
        check_tc_f16(512, 4, 4096, 1, 2048, false, TcMask::one_block, skip, false, 219u);
        check_tc_f16(512, 5, 19995, 1, 2048, false, TcMask::overflow_2200, skip, false, 210u);
        check_tc_f16(1200, 4, 4092, 1, 2048, false, TcMask::sparse_clustered, skip, false, 211u);  // > kMaxFastTopK=1024
        check_tc_f16(1200, 4, 2044, 1, 2048, false, TcMask::one_block, skip, false, 212u);         // > 1024 + fallback
    }
    // Edge contracts: T < 4 fallback, max_blocks_stride < nb_max, and max_blocks_stride == 0 with skip_masked=true:
    check_tc_f16(512, 3, 2044, 1, 2048, false, TcMask::sparse_clustered, true, false, 220u);
    check_tc_f16(512, 4, 2044, 1, 2048, false, TcMask::sparse_clustered, true, false, 221u, false, /*blk_stride=*/4);
    check_tc_f16(512, 4, 2044, 1, 2048, false, TcMask::sparse_clustered, true, false, 222u, false, /*blk_stride=*/0);
}
