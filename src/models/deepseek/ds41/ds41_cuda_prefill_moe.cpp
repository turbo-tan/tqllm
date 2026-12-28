#include "ds41_cuda_impl.hpp"
#include "ds41_cuda_prefill_internal.hpp"

#include "ds41_kernels.cuh"
#include "expert_heat_policy.hpp"
#include "moe_common.cuh"
#include "quant_kernels.cuh"
#include "tp_comm.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm {
using namespace tqllm_cuda;

namespace {

// 16 experts/wave = 192 ReadPool jobs (16 jobs/thread on 12 readers) for 4-way striped EXL3 projections
// (48 jobs for 3-part GGUF), balancing NVMe queue depth against ~426 MiB double-buffered pinned host staging per rank.
constexpr int kDs41PfNvmeWaveCap = 16;

struct ExtPinGuard {
    MixedExpertCache *cache = nullptr;
    int layer = -1;
    std::vector<int> ext_blocks;
    size_t unpinned = 0;
    std::vector<int> tmp;

    ~ExtPinGuard() {
        try { unpin_now(); } catch (...) {}
    }
    void unpin_up_to(size_t pos) {
        const size_t hi = std::min(pos, ext_blocks.size());
        if (!cache || hi <= unpinned) return;
        tmp.assign(ext_blocks.begin() + ptrdiff_t(unpinned), ext_blocks.begin() + ptrdiff_t(hi));
        cache->unpin_host_tier_ext(layer, tmp);
        unpinned = hi;
    }
    void unpin_now() {
        unpin_up_to(ext_blocks.size());
        ext_blocks.clear();
        unpinned = 0;
    }
};

struct ReadIntoGuard {
    MixedExpertCache *cache = nullptr;
    HostExpertTier::ReadIntoJob job;

    ~ReadIntoGuard() noexcept {
        if (cache && job.active) cache->abort_host_tier_read_into(job);
    }
};

struct DeferredMissGuard {
    MixedExpertCache *cache = nullptr;

    ~DeferredMissGuard() noexcept {
        if (cache) {
            try { cache->wait_misses(); } catch (...) {}
        }
    }
    void disarm() noexcept { cache = nullptr; }
};

struct SlotPlanGuard {
    MixedExpertCache *cache = nullptr;
    int layer = -1;

    ~SlotPlanGuard() noexcept {
        if (cache && !cache->bank_ready(layer)) cache->unplan_slots(layer);
    }
};

struct PrefillCpuLane {
    ExtPinGuard pins;
    HostTierCpuExec *exec = nullptr;
    std::vector<HostTierCpuAssignment> asgs;
    int total_out = 0;
    uint64_t done_exp = 0;

    ~PrefillCpuLane() {
        if (exec && exec->async_active()) {
            try { exec->wait_async(); } catch (...) {}
        }
    }

    // Pins RAM-resident hits among `candidates`, packs `pf.cpu_asg` + `asgs`, and records either
    // `on_cpu_mask[e] = 1` for pinned experts or pushes unpinned misses into `fallback_ids`.
    void pin_and_pack(Ds41Cuda &e, int local_layer, const std::vector<int> &candidates,
                      const std::vector<std::vector<int>> &buckets, Ds41PrefillWork &pf,
                      std::vector<uint8_t> *on_cpu_mask, std::vector<int> *fallback_ids) {
        if (candidates.empty()) return;
        const int H = e.cfg.hidden, K = e.cfg.n_experts_used;
        std::vector<const char *> ptrs;
        e.bank->pin_host_tier_ram_hits_ext(local_layer, candidates, ptrs, pins.ext_blocks);
        pins.cache = e.bank.get();
        pins.layer = local_layer;

        size_t est_asgs = 0;
        for (size_t i = 0; i < candidates.size(); ++i)
            if (ptrs[i]) est_asgs += buckets[size_t(candidates[i])].size();
        if (est_asgs == 0) {
            if (fallback_ids)
                fallback_ids->insert(fallback_ids->end(), candidates.begin(), candidates.end());
            return;
        }
        pf.ensure_cpu_out(est_asgs, H);
        asgs.reserve(est_asgs);
        for (size_t i = 0; i < candidates.size(); ++i) {
            const int exp_id = candidates[i];
            const char *blk = ptrs[i];
            if (!blk) {
                if (fallback_ids) fallback_ids->push_back(exp_id);
                continue;
            }
            if (on_cpu_mask) (*on_cpu_mask)[size_t(exp_id)] = 1u;
            ++done_exp;
            for (int a_glob : buckets[size_t(exp_id)]) {
                pf.cpu_asg.data()[total_out] = a_glob;
                asgs.push_back({a_glob / K, total_out, exp_id, blk});
                ++total_out;
            }
        }
    }

    void start(Ds41Cuda &e, int local_layer, int n_tokens, int pf_cpu_th, Ds41PrefillWork &pf,
               bool &xh_d2h_pending) {
        if (!asgs.empty()) {
            if (xh_d2h_pending) {
                pf.cpu_xh.copied.wait("deepseek41: reading activations for the CPU lane");
                xh_d2h_pending = false;
            }
            exec = e.cpu_exec.get();
            e.cpu_exec->start_async_f16(e.layer_cpu_desc[size_t(local_layer)],
                                        reinterpret_cast<const uint16_t *>(pf.cpu_xh.host.data()), n_tokens,
                                        std::move(asgs), pf.cpu_out.host.data(), pf_cpu_th);
        } else if (xh_d2h_pending) {
            pf.cpu_xh.copied.before(e.s(), "deepseek41: unused activations for the CPU lane");
            xh_d2h_pending = false;
        }
    }

    void finish_and_scatter(Ds41Cuda &e, Ds41PrefillWork &pf, __nv_bfloat16 *down_b_dst, float *y_dst,
                            const float *weights_dst) {
        if (total_out <= 0) return;
        const int H = e.cfg.hidden, K = e.cfg.n_experts_used;
        const double cpu_ms = e.cpu_exec->wait_async();
        exec = nullptr;
        pins.unpin_now();
        const size_t dev_cap = size_t(std::min(e.chunk, HostTierCpuExec::kMaxTokens)) * size_t(K);
        for (int off = 0; off < total_out; off += int(dev_cap)) {
            const int cnt = std::min<int>(int(dev_cap), total_out - off);
            ds41_check(cudaMemcpyAsync(e.cpu_out_dev_b, pf.cpu_out.host.data() + size_t(off) * size_t(H),
                                       size_t(cnt) * size_t(H) * sizeof(uint16_t),
                                       cudaMemcpyHostToDevice, e.s()),
                       "uploading concurrent CPU prefill expert outputs");
            ds41_check(cudaMemcpyAsync(e.cpu_asg_dev_ids, pf.cpu_asg.data() + off,
                                       size_t(cnt) * sizeof(int),
                                       cudaMemcpyHostToDevice, e.s()),
                       "uploading concurrent CPU prefill assignment IDs");
            if (down_b_dst)
                ds41_scatter_rows_bf16(e.cpu_out_dev_b, e.cpu_asg_dev_ids, down_b_dst, cnt, H, e.s());
            else
                ds41_weighted_scatter_add_bf16_f32(e.cpu_out_dev_b, e.cpu_asg_dev_ids, weights_dst, y_dst, cnt, H,
                                                   K, e.s());
        }
        pf.cpu_out.copied.record(e.s(), "deepseek41: CPU prefill outputs");
        if (e.prof.on) {
            e.prof.chunk.cpu_experts += done_exp;
            e.prof.chunk.cpu_asgs += uint64_t(total_out);
            e.prof.chunk.cpu_ms += cpu_ms;
        }
    }
};

std::vector<int> pick_hot_cands(const std::vector<int> &pool, size_t max_n, bool require_hot,
                                const std::vector<std::vector<int>> &buckets,
                                const std::vector<int> &tail_cnt, const std::vector<float> &proj, int E) {
    std::vector<int> cands;
    cands.reserve(pool.size());
    for (int exp_id : pool) {
        const int tc = size_t(exp_id) < tail_cnt.size() ? tail_cnt[size_t(exp_id)] : 0;
        if (require_hot && tc <= 0 && buckets[size_t(exp_id)].size() < 4u) continue;
        cands.push_back(exp_id);
    }
    const bool use_proj = proj.size() == size_t(E);
    const size_t n_pick = std::min(cands.size(), max_n);
    if (n_pick > 0) {
        std::partial_sort(cands.begin(), cands.begin() + ptrdiff_t(n_pick), cands.end(),
                          [&](int a, int b) {
                              if (use_proj && proj[size_t(a)] != proj[size_t(b)])
                                  return proj[size_t(a)] > proj[size_t(b)];
                              const int ta = size_t(a) < tail_cnt.size() ? tail_cnt[size_t(a)] : 0;
                              const int tb = size_t(b) < tail_cnt.size() ? tail_cnt[size_t(b)] : 0;
                              if (ta != tb) return ta > tb;
                              if (buckets[size_t(a)].size() != buckets[size_t(b)].size())
                                  return buckets[size_t(a)].size() > buckets[size_t(b)].size();
                              return a < b;
                          });
        cands.resize(n_pick);
    }
    return cands;
}

template <class WaitFn>
void exec_prefill_loaded_lot(Ds41Cuda &e, int local_layer, float limit, const __half *src_xh,
                             __nv_bfloat16 *down_b_dst, float *y_dst, const float *weights_dst,
                             Ds41PrefillWork &pf, const std::vector<std::vector<int>> &buckets,
                             size_t &slice_seq, const Mat &g, const Mat &u, const Mat &dm,
                             const std::vector<int> &lot, const std::vector<int> &phys, int cur_slots_bank,
                             WaitFn &&wait_before_first, bool transient_scratch = false,
                             bool meta_on_compute = false, const A8Act *shared_a8 = nullptr) {
    if (lot.empty()) return;
    const int H = e.cfg.hidden, F = e.cfg.ff_exp, K = e.cfg.n_experts_used;
    const bool is_a8 = g.fmt && u.fmt && dm.fmt &&
                       g.fmt->has_expert_a8() && u.fmt->has_expert_a8() && dm.fmt->has_expert_a8();
    const bool use_shared_a8 = is_a8 && shared_a8 && shared_a8->q != nullptr;
    const bool allow_cublas = !is_a8 && e.dequant_half != nullptr && tqllm::has_mma_m16n8();
    const auto lay = allow_cublas ? e.bank->bank_layout(local_layer) : MixedExpertCache::BankLayout{};
    auto cublas_min_toks = [&](const Mat &m, int piece_idx, int rows, int cols) -> int {
        if (!allow_cublas || H < 1024 || F < 1024 || !m.fmt || m.fmt->has_expert_a8() ||
            m.fmt->basis() != Basis::Plain ||
            m.slot_layouts != nullptr || lay.piece[2 * piece_idx] == 0)
            return INT_MAX;
        // Keep MXFP4 down on its native grouped kernel when streamed through transient scratch.
        if (transient_scratch && piece_idx == 2 && m.type == GGML_MXFP4) return INT_MAX;
        const int fid = m.fmt->gemm_f32_id();
        if (e.tiled_experts && tiled_block_bytes(fid) > 0) return INT_MAX;
        if (size_t(rows) * size_t(cols) > e.dequant_half_elems) return INT_MAX;
        const bool native_gemm = m.fmt->has_native_expert_gemm(m, rows);
        return ds41_expert_cublas_min_tokens(mmq_supports(fid, cols), native_gemm);
    };
    const int gu_min = std::max(cublas_min_toks(g, 0, F, H), cublas_min_toks(u, 1, F, H));
    const int dn_min = cublas_min_toks(dm, 2, H, F);
    const size_t fh_aligned = (size_t(F) * size_t(H) + 127u) & ~size_t(127u);
    const bool can_pre_dq_all = gu_min < INT_MAX && dn_min < INT_MAX && fh_aligned <= e.dequant_half_elems / 3u;

    bool first_slice = true;
    auto run_lot_slice = [&](const GatheredSlice &slice) {
        const int cap = slice.cap, a_batch = slice.rows;
        const auto &slot_spans = slice.spans;
        // When a single heavy expert spans multiple `pf.batch_cap` slices and all 3 projections fit in
        // `e.dequant_half`, dequantize (g, u, dm) once on its first slice (`begin == 0`) and reuse them.
        const size_t solo_total =
            (slot_spans.size() == 1) ? buckets[size_t(slot_spans[0].expert)].size() : 0u;
        const bool use_pre_dq = can_pre_dq_all && solo_total > size_t(pf.batch_cap) &&
                                solo_total >= size_t(std::max(gu_min, dn_min));
        std::vector<uint8_t> is_gu_fast(slot_spans.size(), 0), is_dn_fast(slot_spans.size(), 0);
        bool has_gu_fast = false, has_gu_rem = false, has_dn_fast = false, has_dn_rem = false;
        for (size_t i = 0; i < slot_spans.size(); ++i) {
            const int c = slot_spans[i].count();
            if (use_pre_dq || c >= gu_min) { is_gu_fast[i] = 1; has_gu_fast = true; }
            else has_gu_rem = true;
            if (use_pre_dq || c >= dn_min) { is_dn_fast[i] = 1; has_dn_fast = true; }
            else has_dn_rem = true;
        }

        const bool need_grouped = has_gu_rem || has_dn_rem;
        const int buf = int(slice_seq++ & 1u);
        int *h_counts_gu = nullptr, *h_counts_dn = nullptr;
        int *h_groups = nullptr, *h_tok = nullptr, *h_asg = nullptr;
        const size_t group_ints = need_grouped ? size_t(cur_slots_bank) * size_t(cap) : 0u;
        if (need_grouped) {
            const size_t need_ints = size_t(cur_slots_bank) + GatheredLists::ints(cur_slots_bank, slice);
            int *meta = pf.meta[buf].take(need_ints, "deepseek41: prefill metadata");
            pf.ensure_groups(buf, group_ints);
            const GatheredLists h(meta + cur_slots_bank, cur_slots_bank, slice, buckets, K);
            h_counts_gu = meta;
            h_counts_dn = h.counts;  // without the experts that go through cuBLAS
            h_groups = h.groups;
            h_tok = h.token;
            h_asg = h.assignment;
            std::memcpy(h_counts_gu, h.counts, size_t(cur_slots_bank) * sizeof(int));
            for (size_t i = 0; i < slot_spans.size(); ++i) {
                if (is_gu_fast[i]) h_counts_gu[slot_spans[i].slot] = 0;
                if (is_dn_fast[i]) h_counts_dn[slot_spans[i].slot] = 0;
            }
        } else {
            int *meta = pf.meta[buf].take(2u * size_t(a_batch), "deepseek41: prefill metadata");
            h_tok = meta;
            h_asg = meta + a_batch;
            for (const auto &sp : slot_spans) {
                const int *from = buckets[size_t(sp.expert)].data() + sp.begin;
                const int cnt = sp.count();
                for (int j = 0; j < cnt; ++j) {
                    h_tok[sp.at + j] = from[j] / K;
                    h_asg[sp.at + j] = from[j];
                }
            }
        }

        // On transient scratch waves (and resident chunks interleaved inside StagedWaves), bank_miss_stream
        // carries Wave N+1's H2D copy; upload tiny slice metadata on e.s() so GPU compute does not serialize
        // behind Wave N+1's weight copy.
        cudaStream_t m_s = (!transient_scratch && !meta_on_compute && e.bank_miss_stream) ? e.bank_miss_stream : e.s();
        if (need_grouped) {
            const int *init_counts = has_gu_rem ? h_counts_gu : h_counts_dn;
            ds41_check(cudaMemcpyAsync(pf.d_counts[buf], init_counts, size_t(cur_slots_bank) * sizeof(int),
                                       cudaMemcpyHostToDevice, m_s), "uploading expert counts");
            ds41_check(cudaMemcpyAsync(pf.d_groups[buf], h_groups, group_ints * sizeof(int),
                                       cudaMemcpyHostToDevice, m_s), "uploading expert groups");
        }
        ds41_check(cudaMemcpyAsync(pf.d_tok_of[buf], h_tok, size_t(a_batch) * sizeof(int),
                                  cudaMemcpyHostToDevice, m_s), "uploading expert token map");
        ds41_check(cudaMemcpyAsync(pf.d_asg_of[buf], h_asg, size_t(a_batch) * sizeof(int),
                                  cudaMemcpyHostToDevice, m_s), "uploading expert assignment map");
        if (m_s != e.s()) {
            pf.meta_done[buf].record(m_s, "deepseek41: prefill metadata upload");
            pf.meta_done[buf].before(e.s(), "deepseek41: prefill metadata upload");
        }
        if (first_slice) {
            wait_before_first();
            first_slice = false;
        }
        if (!use_shared_a8) ds41_gather_rows_h(src_xh, pf.d_tok_of[buf], pf.batch_xh, a_batch, H, e.s());
        e.lap(Ds41Prof::load);

        if (is_a8) {
            A8ExpertRoutes r_gu{nullptr, pf.d_counts[buf], pf.d_groups[buf], a_batch, 1, cur_slots_bank, cap,
                                nullptr, 0, h_counts_gu, use_shared_a8 ? pf.d_tok_of[buf] : nullptr};
            const size_t gu_ex_b = g.fmt->expert_a8_extra_bytes(F, H, r_gu, use_shared_a8);
            void *gu_ex_ws = Ds41Cuda::a8_ws_or_null(pf.a8_pf_extra_ws, pf.a8_pf_extra_ws_bytes, gu_ex_b, e.s());
            if (use_shared_a8) {
                g.fmt->expert_gateup_a8(g, u, F, nullptr, r_gu, {pf.batch_gate_b}, {pf.batch_up_b},
                                        /*bf16=*/true, e.s(), nullptr, *shared_a8, gu_ex_ws);
            } else {
                const size_t gu_act_b = g.fmt->a8_act_bytes(H, a_batch);
                void *gu_act_ws = Ds41Cuda::a8_ws_or_null(pf.a8_pf_act_ws, pf.a8_pf_act_ws_bytes, gu_act_b, e.s());
                g.fmt->expert_down_a8(g, F, pf.batch_xh, r_gu, {pf.batch_gate_b}, /*bf16=*/true, e.s(),
                                      gu_act_ws, gu_ex_ws);
                u.fmt->expert_down_a8(u, F, pf.batch_xh, r_gu, {pf.batch_up_b}, /*bf16=*/true, e.s(),
                                      gu_act_ws, gu_ex_ws);
            }
            moe_common::swiglu_clamp_bf16(pf.batch_gate_b, pf.batch_up_b, pf.batch_act, a_batch * F, limit, e.s());
            A8ExpertRoutes r_dn{nullptr, pf.d_counts[buf], pf.d_groups[buf], a_batch, 1, cur_slots_bank, cap,
                                nullptr, 0, h_counts_dn, nullptr};
            const size_t dn_act_b = dm.fmt->a8_act_bytes(F, a_batch);
            const size_t dn_ex_b = dm.fmt->expert_a8_extra_bytes(H, F, r_dn, false);
            dm.fmt->expert_down_a8(dm, H, pf.batch_act, r_dn, {pf.batch_down_b}, /*bf16=*/true, e.s(),
                                   Ds41Cuda::a8_ws_or_null(pf.a8_pf_act_ws, pf.a8_pf_act_ws_bytes, dn_act_b, e.s()),
                                   Ds41Cuda::a8_ws_or_null(pf.a8_pf_extra_ws, pf.a8_pf_extra_ws_bytes, dn_ex_b, e.s()));
            if (down_b_dst)
                ds41_scatter_rows_bf16(pf.batch_down_b, pf.d_asg_of[buf], down_b_dst, a_batch, H, e.s());
            else
                ds41_weighted_scatter_add_bf16_f32(pf.batch_down_b, pf.d_asg_of[buf], weights_dst, y_dst,
                                                   a_batch, H, K, e.s());
            pf.meta[buf].copied.record(e.s(), "deepseek41: prefill metadata");
            e.lap(Ds41Prof::expert);
            return;
        }

        auto dequant_slot = [&](const Mat &m, int piece_idx, int rows, int cols, int z, __half *dst) {
            Mat slot_m = m;
            slot_m.rows = rows;
            slot_m.cols = cols;
            slot_m.p = static_cast<const uint8_t *>(m.p) + size_t(z) * lay.piece[2 * piece_idx];
            slot_m.aux = lay.piece[2 * piece_idx + 1]
                             ? static_cast<const uint8_t *>(m.aux) + size_t(z) * lay.piece[2 * piece_idx + 1]
                             : nullptr;
            m.fmt->dequant_h(slot_m, dst, e.s());
        };
        if (use_pre_dq && slot_spans[0].begin == 0) {
            const int z = slot_spans[0].slot;
            e.dequant_owner = nullptr;
            dequant_slot(g, 0, F, H, z, e.dequant_half);
            dequant_slot(u, 1, F, H, z, e.dequant_half + fh_aligned);
            dequant_slot(dm, 2, H, F, z, e.dequant_half + 2u * fh_aligned);
        }
        auto run_cublas_slot = [&](const Mat &m, int piece_idx, int rows, int cols, int z,
                                   const __half *x_in, __half *y_out, int cnt) {
            const __half *w_dq = e.dequant_half;
            if (use_pre_dq) {
                w_dq += size_t(piece_idx) * fh_aligned;
            } else {
                e.dequant_owner = nullptr;
                dequant_slot(m, piece_idx, rows, cols, z, e.dequant_half);
            }
            const float one = 1.f, zero = 0.f;
            const cublasStatus_t st = cublasGemmEx(
                e.blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, rows, cnt, cols, &one,
                w_dq, CUDA_R_16F, cols, x_in, CUDA_R_16F, cols, &zero,
                y_out, CUDA_R_16F, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("deepseek41: expert cuBLAS GEMM failed with status " + std::to_string(st));
        };
        auto run_proj = [&](const Mat &m, int rows, int cols, const __half *xin,
                            __nv_bfloat16 *yout, void *yq, int &q_mode, const int *host_counts,
                            const __nv_bfloat16 *fuse_gate = nullptr, __half *fuse_act = nullptr,
                            float fuse_clamp = 0.f) -> bool {
            const int fid = m.fmt->gemm_f32_id();
            if (yq && mmq_supports(fid, cols)) {
                const int mode = mmq_act_layout(fid);
                if (q_mode != mode) {
                    mmq_quantize_act(xin, a_batch, cols, yq, e.s(), mode);
                    q_mode = mode;
                }
                if (!mmq_expert_gemm(fid, static_cast<const uint8_t *>(m.p), m.aux,
                                     e.tiled_experts && tiled_block_bytes(fid) > 0, rows, cols,
                                     pf.d_counts[buf], host_counts, pf.d_groups[buf], cap, cur_slots_bank, 1, yq,
                                     a_batch, yout, pf.d_tiles, pf.tiles_cap, e.s(), fuse_gate, fuse_act, 0,
                                     fuse_clamp)) {
                    throw std::runtime_error(std::string("deepseek41: MMQ expert GEMM refused ") + m.fmt->name());
                }
                return fuse_act != nullptr;
            }
            if (!m.fmt->expert_gemm_with_host_counts(m, xin, yout, rows, pf.d_counts[buf], host_counts,
                                                     pf.d_groups[buf], cap, cur_slots_bank, 1, true, e.s()))
                throw std::runtime_error(std::string("deepseek41: no grouped expert GEMM for ") + m.fmt->name());
            return false;
        };

        if (has_gu_fast) {
            __half *batch_gate_h = reinterpret_cast<__half *>(pf.batch_gate_b);
            __half *batch_up_h = reinterpret_cast<__half *>(pf.batch_up_b);
            for (size_t i = 0; i < slot_spans.size(); ++i) {
                if (!is_gu_fast[i]) continue;
                const auto &sp = slot_spans[i];
                const __half *x_sl = pf.batch_xh + size_t(sp.at) * H;
                __half *g_sl = batch_gate_h + size_t(sp.at) * F;
                __half *u_sl = batch_up_h + size_t(sp.at) * F;
                run_cublas_slot(g, 0, F, H, sp.slot, x_sl, g_sl, sp.count());
                run_cublas_slot(u, 1, F, H, sp.slot, x_sl, u_sl, sp.count());
            }
            for (size_t i = 0; i < slot_spans.size(); ) {
                if (!is_gu_fast[i]) { ++i; continue; }
                const int off = slot_spans[i].at;
                int rows_run = 0;
                while (i < slot_spans.size() && is_gu_fast[i]) rows_run += slot_spans[i++].count();
                moe_common::swiglu_clamp_f16(batch_gate_h + size_t(off) * F, batch_up_h + size_t(off) * F,
                                             pf.batch_act + size_t(off) * F, rows_run * F, limit, e.s());
            }
        }
        if (has_gu_rem) {
            int qx_mode = -1;
            run_proj(g, F, H, pf.batch_xh, pf.batch_gate_b, pf.mq_x, qx_mode, h_counts_gu);
            if (!run_proj(u, F, H, pf.batch_xh, pf.batch_up_b, pf.mq_x, qx_mode, h_counts_gu,
                          pf.batch_gate_b, pf.batch_act, limit)) {
                if (!has_gu_fast) {
                    moe_common::swiglu_clamp_bf16(pf.batch_gate_b, pf.batch_up_b, pf.batch_act, a_batch * F, limit, e.s());
                } else {
                    for (size_t i = 0; i < slot_spans.size(); ) {
                        if (is_gu_fast[i]) { ++i; continue; }
                        const int off = slot_spans[i].at;
                        int rows_run = 0;
                        while (i < slot_spans.size() && !is_gu_fast[i]) rows_run += slot_spans[i++].count();
                        moe_common::swiglu_clamp_bf16(pf.batch_gate_b + size_t(off) * F,
                                                      pf.batch_up_b + size_t(off) * F,
                                                      pf.batch_act + size_t(off) * F,
                                                      rows_run * F, limit, e.s());
                    }
                }
            }
        }

        if (has_dn_fast) {
            __half *batch_down_h = reinterpret_cast<__half *>(pf.batch_down_b);
            for (size_t i = 0; i < slot_spans.size(); ++i) {
                if (!is_dn_fast[i]) continue;
                const auto &sp = slot_spans[i];
                __half *d_sl = batch_down_h + size_t(sp.at) * H;
                run_cublas_slot(dm, 2, H, F, sp.slot, pf.batch_act + size_t(sp.at) * F, d_sl, sp.count());
                if (down_b_dst)
                    ds41_scatter_rows_f16_to_bf16(d_sl, pf.d_asg_of[buf] + sp.at, down_b_dst, sp.count(), H, e.s());
                else
                    ds41_weighted_scatter_add_f16_f32_unique(d_sl, pf.d_asg_of[buf] + sp.at, weights_dst,
                                                             y_dst, sp.count(), H, K, e.s());
            }
        }
        if (has_dn_rem) {
            if (has_gu_rem && is_gu_fast != is_dn_fast) {
                ds41_check(cudaMemcpyAsync(pf.d_counts[buf], h_counts_dn, size_t(cur_slots_bank) * sizeof(int),
                                           cudaMemcpyHostToDevice, e.s()), "updating down remainder counts");
            }
            int qa_mode = -1;
            run_proj(dm, H, F, pf.batch_act, pf.batch_down_b, pf.mq_a, qa_mode, h_counts_dn);
            if (!has_dn_fast) {
                if (down_b_dst)
                    ds41_scatter_rows_bf16(pf.batch_down_b, pf.d_asg_of[buf], down_b_dst, a_batch, H, e.s());
                else
                    ds41_weighted_scatter_add_bf16_f32(pf.batch_down_b, pf.d_asg_of[buf], weights_dst, y_dst,
                                                       a_batch, H, K, e.s());
            } else {
                for (size_t i = 0; i < slot_spans.size(); ) {
                    if (is_dn_fast[i]) { ++i; continue; }
                    const int off = slot_spans[i].at;
                    int rows_run = 0;
                    while (i < slot_spans.size() && !is_dn_fast[i]) rows_run += slot_spans[i++].count();
                    if (down_b_dst)
                        ds41_scatter_rows_bf16(pf.batch_down_b + size_t(off) * H, pf.d_asg_of[buf] + off, down_b_dst,
                                               rows_run, H, e.s());
                    else
                        ds41_weighted_scatter_add_bf16_f32(pf.batch_down_b + size_t(off) * H, pf.d_asg_of[buf] + off,
                                                           weights_dst, y_dst, rows_run, H, K, e.s());
                }
            }
        }
        pf.meta[buf].copied.record(e.s(), "deepseek41: prefill metadata");
        e.lap(Ds41Prof::expert);
    };
    for_each_slice(lot, phys, buckets, pf.batch_cap, pf.batch_cap, run_lot_slice);
}

void run_prefill_moe_nvme_pipe(Ds41Cuda &e, int local_layer, int n_tokens, float limit,
                               const __half *src_xh, __nv_bfloat16 *down_b_dst, float *y_dst,
                               const float *weights_dst, Ds41PrefillWork &pf, Ds41PrefillBorrow &borrow,
                               Ds41CancelGate &gate, bool &xh_d2h_pending,
                               const std::vector<std::vector<int>> &buckets, const std::vector<int> &tail_cnt,
                               const std::vector<float> &proj, const std::vector<uint8_t> &res_mask,
                               const std::vector<int> &cpu_cold_ids, int pf_cpu_th,
                               bool layer_borrowed, bool ready, bool short_followup,
                               int planned_slots, int max_miss_lot, int scr_slots,
                               const A8Act *shared_a8) {
    const int K = e.cfg.n_experts_used, E = e.cfg.n_experts;
    const int scr_half = scr_slots / 2;
    const auto *ht = e.bank->host_tier();
    size_t slice_seq = 0;

    if (layer_borrowed) {
        std::vector<int> active;
        active.reserve(size_t(E));
        for (int exp_id = 0; exp_id < E; ++exp_id)
            if (!buckets[size_t(exp_id)].empty()) active.push_back(exp_id);
        const auto window_hot = pick_hot_cands(active, size_t(planned_slots), /*require_hot=*/false,
                                               buckets, tail_cnt, proj, E);
        auto &tail = borrow.hot->tail[local_layer];
        tail = ds41_update_tail_hot(tail, window_hot, n_tokens, planned_slots);
    }

    // 1) Pin CPU-lane RAM experts upfront; any unpinned experts fall back into GPU cold_uniq.
    PrefillCpuLane cpu_lane;
    std::vector<uint8_t> on_cpu_mask(size_t(E), 0u);
    cpu_lane.pin_and_pack(e, local_layer, cpu_cold_ids, buckets, pf, &on_cpu_mask, nullptr);

    std::vector<int> res_uniq, cold_uniq;
    res_uniq.reserve(size_t(E));
    cold_uniq.reserve(size_t(E));
    for (int exp_id = 0; exp_id < E; ++exp_id) {
        if (buckets[size_t(exp_id)].empty() || on_cpu_mask[size_t(exp_id)]) continue;
        if (ready && res_mask[size_t(exp_id)]) res_uniq.push_back(exp_id);
        else cold_uniq.push_back(exp_id);
    }
    std::sort(res_uniq.begin(), res_uniq.end(),
              [&](int a, int b) { return buckets[size_t(a)].size() > buckets[size_t(b)].size(); });
    std::sort(cold_uniq.begin(), cold_uniq.end(),
              [&](int a, int b) { return buckets[size_t(a)].size() > buckets[size_t(b)].size(); });

    // 2) Cold first-turn VRAM fill: load up to `actual_cap` hottest experts into VRAM in balanced
    //    <=20-expert chunks without executing GPU compute inside the seed loop; chunk 0 runs right
    //    after `launch_nvme_wave(0)`, remaining chunks fill NVMe wait bubbles inside `StagedWaves`,
    //    and any leftover chunks drain after `StagedWaves`.
    //    When HostTier holds free/released blocks (normal cold start), `hot_stream_cap = 1` keeps `s.staging`
    //    unallocated; on a 100%-live warm HostTier (e.g. bank rebuild after drop), stream 8-expert chunks
    //    through staging so seeding never evicts warm live HostTier residents of other layers.
    bool layer_ready = ready || layer_borrowed;
    struct SeedChunk { std::vector<int> ids, slots; };
    std::vector<SeedChunk> deferred_seed;
    Ds41Cuda::Ds41EngramPrefetcher::PauseGuard seed_engram_pause;
    DeferredMissGuard deferred_miss;
    if (!layer_borrowed && !layer_ready && !cold_uniq.empty() && planned_slots > 0) {
        gate.check();
        const int actual_cap = e.bank->plan_slots(local_layer);
        SlotPlanGuard slot_plan{e.bank.get(), local_layer};
        auto vram_lot = actual_cap > 0
                            ? e.bank->fit_subset(local_layer,
                                                 pick_hot_cands(cold_uniq, size_t(actual_cap), /*require_hot=*/false,
                                                                buckets, tail_cnt, proj, E))
                            : std::vector<int>{};
        if (!vram_lot.empty()) {
            bool seed_has_disk_miss = !ht;
            if (ht) {
                for (int exp_id : vram_lot) {
                    if (ht->peek(local_layer, exp_id) < 0) {
                        seed_has_disk_miss = true;
                        break;
                    }
                }
            }
            if (seed_has_disk_miss) seed_engram_pause.pause(e.engram_prefetch.get());
            std::vector<uint8_t> in_vram_lot(size_t(E), 0u);
            for (int exp_id : vram_lot) in_vram_lot[size_t(exp_id)] = 1u;
            cold_uniq.erase(std::remove_if(cold_uniq.begin(), cold_uniq.end(),
                                           [&](int exp_id) { return in_vram_lot[size_t(exp_id)] != 0u; }),
                            cold_uniq.end());
            std::sort(vram_lot.begin(), vram_lot.end());
            const bool tier_all_live =
                ht && ht->free_or_released(local_layer) < int(std::min<size_t>(vram_lot.size(), 20u));
            const size_t max_chunk = tier_all_live ? 8u : 20u;
            const size_t seed_cap = max_miss_lot > 0 ? std::min<size_t>(size_t(max_miss_lot), max_chunk) : max_chunk;
            const size_t hot_cap = tier_all_live ? max_chunk : 1u;
            const size_t n_seed = (vram_lot.size() + seed_cap - 1u) / seed_cap;
            const size_t q = vram_lot.size() / n_seed;
            const size_t r = vram_lot.size() % n_seed;
            deferred_seed.reserve(n_seed);
            size_t off = 0;
            for (size_t ci = 0; ci < n_seed; ++ci) {
                if (ci > 0) gate.check();
                const size_t cnt = q + (ci < r ? 1u : 0u);
                std::vector<int> sub(vram_lot.begin() + ptrdiff_t(off),
                                     vram_lot.begin() + ptrdiff_t(off + cnt));
                off += cnt;
                auto sub_slots = e.bank->prepare_prefill_lot(local_layer, sub, 0, /*protect_scan=*/false, hot_cap);
                deferred_miss.cache = e.bank.get();
                deferred_seed.push_back({std::move(sub), std::move(sub_slots)});
            }
            if (deferred_seed.empty()) seed_engram_pause.resume();
        }
        layer_ready = e.bank->bank_ready(local_layer);
    }
    const int cur_bank_slots = (!layer_borrowed && layer_ready) ? e.bank->slots(local_layer) : planned_slots;

    // 3) Partition remaining non-VRAM cold experts into ext-pinned RAM hits (scr_cold) and NVMe misses (nvme_cold).
    ExtPinGuard ram_pin_guard;
    std::vector<int> scr_cold_ids, nvme_cold_ids;
    std::vector<const char *> scr_cold_ptrs;
    if (!cold_uniq.empty()) {
        // Keep at least max(K, 8) unpinned blocks in the size class for concurrent NVMe admissions and decode.
        const int active_blocks = e.host_tier->class_active_blocks(local_layer);
        const int rem_pin = std::max(0, active_blocks - std::max(K, 8) - int(cpu_lane.pins.ext_blocks.size()));
        const size_t n_try = std::min(cold_uniq.size(), size_t(rem_pin));
        if (n_try > 0) {
            std::vector<int> try_ids(cold_uniq.begin(), cold_uniq.begin() + ptrdiff_t(n_try));
            std::vector<const char *> try_ptrs;
            ram_pin_guard.cache = e.bank.get();
            ram_pin_guard.layer = local_layer;
            e.bank->pin_host_tier_ram_hits_ext(local_layer, try_ids, try_ptrs, ram_pin_guard.ext_blocks);
            scr_cold_ids.reserve(n_try);
            scr_cold_ptrs.reserve(n_try);
            nvme_cold_ids.reserve(cold_uniq.size());
            for (size_t i = 0; i < n_try; ++i) {
                if (i < try_ptrs.size() && try_ptrs[i]) {
                    scr_cold_ids.push_back(try_ids[i]);
                    scr_cold_ptrs.push_back(try_ptrs[i]);
                } else {
                    nvme_cold_ids.push_back(try_ids[i]);
                }
            }
            for (size_t i = n_try; i < cold_uniq.size(); ++i) nvme_cold_ids.push_back(cold_uniq[i]);
            if (!scr_cold_ids.empty()) ram_pin_guard.tmp.reserve(size_t(scr_half));
        } else {
            nvme_cold_ids = std::move(cold_uniq);
        }
    }

    // Sort NVMe misses by ascending ID for sequential shard offsets; when the layer has >=16 free/reclaimable
    // HostTier slots (at least one full NVMe wave), read the hottest `free_share` experts first into RAM.
    if (ht) {
        const int free_share = std::max(0, ht->layer_blocks_share(local_layer) - ht->layer_live_resident(local_layer));
        if (free_share >= kDs41PfNvmeWaveCap && nvme_cold_ids.size() > size_t(free_share)) {
            auto hot_part = pick_hot_cands(nvme_cold_ids, size_t(free_share), /*require_hot=*/false,
                                           buckets, tail_cnt, proj, E);
            std::vector<uint8_t> in_hot_part(size_t(E), 0u);
            for (int id : hot_part) in_hot_part[size_t(id)] = 1u;
            std::vector<int> cold_part;
            cold_part.reserve(nvme_cold_ids.size() - hot_part.size());
            for (int id : nvme_cold_ids)
                if (!in_hot_part[size_t(id)]) cold_part.push_back(id);
            std::sort(hot_part.begin(), hot_part.end());
            std::sort(cold_part.begin(), cold_part.end());
            nvme_cold_ids.clear();
            nvme_cold_ids.reserve(hot_part.size() + cold_part.size());
            nvme_cold_ids.insert(nvme_cold_ids.end(), hot_part.begin(), hot_part.end());
            nvme_cold_ids.insert(nvme_cold_ids.end(), cold_part.begin(), cold_part.end());
        } else {
            std::sort(nvme_cold_ids.begin(), nvme_cold_ids.end());
        }
    } else {
        std::sort(nvme_cold_ids.begin(), nvme_cold_ids.end());
    }

    // 4) HostTier admission mask: protect active experts (plus prior-window tail/saved residents on borrowed
    //    layers) while pending in scr_cold, and adapt cold RAM slots on topic shifts / borrowed-layer refill.
    //    As each scr_cold wave stages to GPU scratch, non-tail completed RAM blocks are unpinned and unprotected
    //    so concurrent NVMe waves can admit hotter prompt/tail experts into HostTier RAM with zero extra reads.
    std::vector<uint8_t> keep_ram;
    std::vector<uint8_t> admit_mask;
    int cold_evict_budget = 0;
    if (ht && ht->frequency_admission() && !nvme_cold_ids.empty()) {
        admit_mask.assign(size_t(E), HostExpertTier::kAdmitInactive);
        for (int exp_id = 0; exp_id < E; ++exp_id)
            if (!buckets[size_t(exp_id)].empty()) admit_mask[size_t(exp_id)] = HostExpertTier::kAdmitProtected;
        if (layer_borrowed && borrow.hot) {
            keep_ram.assign(size_t(E), 0u);
            auto mark_keep = [&](const std::map<int, std::vector<int>> &m) {
                const auto it = m.find(local_layer);
                if (it == m.end()) return;
                for (int exp_id : it->second) {
                    if (exp_id >= 0 && size_t(exp_id) < size_t(E)) {
                        keep_ram[size_t(exp_id)] = 1u;
                        admit_mask[size_t(exp_id)] = HostExpertTier::kAdmitProtected;
                    }
                }
            };
            mark_keep(borrow.hot->tail);
            mark_keep(borrow.hot->saved);
        }
        const int layer_share = std::max(1, ht->layer_blocks_share(local_layer));
        const size_t base_ev = std::clamp<size_t>(size_t(layer_share / 4), 8u, 48u);
        const bool borrow_refill = layer_borrowed && !short_followup;
        const size_t max_ev = short_followup
                                  ? (n_tokens >= 1024 ? 8u : 4u)
                                  : (borrow_refill ? std::max(base_ev, size_t(std::max(0, planned_slots))) : base_ev);
        const size_t ev_cap = borrow_refill ? max_ev : (max_ev * 2u);
        const auto ev_ids = pick_hot_cands(nvme_cold_ids, ev_cap, /*require_hot=*/!borrow_refill,
                                           buckets, tail_cnt, proj, E);
        for (int exp_id : ev_ids) {
            admit_mask[size_t(exp_id)] = HostExpertTier::kAdmitHotEvict;
            if (borrow_refill) e.host_tier->credit(local_layer, exp_id, 4);
        }
        cold_evict_budget = int(std::min(max_ev, ev_ids.size()));
    }

    // 5) 3-stage pipeline: async NVMe (pf_nvme_ring) || PCIe transient scratch (StagedWaves) || GPU || CPU lane.
    // Guard declaration order ensures unwind drops waves -> unpins ready_nvme -> aborts ReadPool -> unpins RAM -> waits CPU.
    const size_t nvme_batch = size_t(e.pf_nvme_ring.wave_cap);
    const size_t prime_n = (scr_cold_ids.empty() && res_uniq.empty() && deferred_seed.empty()) ? size_t(scr_half) : 0u;
    // Reserve a smaller final wave (~half-wave, 1..2 scratch halves) so post-NVMe GPU tail stays bounded.
    const size_t tail_n = (nvme_batch > size_t(scr_half))
                              ? std::clamp<size_t>(nvme_batch / 2u, size_t(scr_half), size_t(scr_half) * 2u)
                              : 0u;
    const auto nvme_waves = plan_balanced_nvme_waves(nvme_cold_ids.size(), nvme_batch, prime_n, tail_n);
    Ds41Cuda::Ds41EngramPrefetcher::PauseGuard nvme_engram_pause;
    ReadIntoGuard read_guard{e.bank.get(), {}};
    struct ReadyNvmeBuf {
        int slot = -1;
        std::vector<int> ids;
        std::vector<const char *> ptrs;
        std::vector<uint8_t> row_major;
        ExtPinGuard pin_guard;
        size_t next_off = 0;
        bool active() const noexcept { return next_off < ids.size(); }
        void clear() {
            pin_guard.unpin_now();
            slot = -1;
            ids.clear();
            ptrs.clear();
            row_major.clear();
            next_off = 0;
        }
    } ready_nvme;

    cudaStream_t h2d_stream = e.bank_miss_stream ? e.bank_miss_stream : e.s();
    auto launch_nvme_wave = [&](size_t nwi) {
        const auto &ws = nvme_waves[nwi];
        auto &rb = e.pf_nvme_ring.buf[size_t(ws.slot)];
        rb.copied.wait("deepseek41: waiting for prior NVMe staging H2D");
        std::vector<int> we(nvme_cold_ids.begin() + ptrdiff_t(ws.begin),
                            nvme_cold_ids.begin() + ptrdiff_t(ws.begin + ws.count));
        nvme_engram_pause.pause(e.engram_prefetch.get());
        e.bank->begin_host_tier_read_into(local_layer, we, rb.host.data(), e.pf_nvme_ring.slot_stride,
                                          /*admit_free=*/true, read_guard.job,
                                          &cold_evict_budget, &admit_mask);
        if (!read_guard.job.async_active) nvme_engram_pause.resume();
    };

    bool seed_tier_retired = deferred_seed.empty();
    if (!nvme_waves.empty()) {
        // Reclaim deferred_seed's released HostTier duplicates before Wave 0 when Wave 0 cannot fit
        // within currently free share (including single-wave cold layers); keep Wave 0 overlap otherwise.
        if (!seed_tier_retired && ht &&
            ht->layer_blocks_share(local_layer) - ht->layer_resident(local_layer) < int(nvme_waves[0].count)) {
            e.bank->sync_host_tier_epochs();
            seed_tier_retired = true;
        }
        launch_nvme_wave(0);
    }
    size_t seed_ci = 0;
    auto run_one_seed_chunk = [&](bool meta_on_comp) {
        const auto &sc = deferred_seed[seed_ci++];
        exec_prefill_loaded_lot(
            e, local_layer, limit, src_xh, down_b_dst, y_dst, weights_dst, pf, buckets, slice_seq,
            e.bank->gate(), e.bank->up(), e.bank->down(), sc.ids, sc.slots, cur_bank_slots,
            [&]() {
                if (deferred_miss.cache) {
                    deferred_miss.disarm();
                    e.bank->wait_misses();
                    seed_engram_pause.resume();
                }
            },
            /*transient_scratch=*/false, /*meta_on_compute=*/meta_on_comp, shared_a8);
    };
    if (!deferred_seed.empty()) {
        run_one_seed_chunk(/*meta_on_comp=*/false);
        seed_engram_pause.resume();
        (void)cudaStreamQuery(e.s());
    }
    if (!res_uniq.empty()) {
        gate.check();
        const auto res_slots = e.bank->prepare_prefill_lot(local_layer, res_uniq, 0, /*protect_scan=*/false);
        exec_prefill_loaded_lot(e, local_layer, limit, src_xh, down_b_dst, y_dst, weights_dst, pf,
                                buckets, slice_seq, e.bank->gate(), e.bank->up(), e.bank->down(),
                                res_uniq, res_slots, cur_bank_slots, [&]() { e.bank->wait_misses(); },
                                /*transient_scratch=*/false, /*meta_on_compute=*/false, shared_a8);
        (void)cudaStreamQuery(e.s());
    }
    cpu_lane.start(e, local_layer, n_tokens, pf_cpu_th, pf, xh_d2h_pending);

    // At most one ReadIntoJob flies at a time, always for wave `nvme_wi`.
    const size_t n_scr_waves = scr_half > 0 ? (scr_cold_ids.size() + size_t(scr_half) - 1u) / size_t(scr_half) : 0u;
    const std::vector<uint8_t> wave_plan = ds41_plan_pipe_waves(nvme_waves.size(), n_scr_waves);
    size_t scr_at = 0, nvme_wi = 0, plan_i = 0;
    auto maybe_launch_next_nvme = [&]() {
        if (read_guard.job.active || nvme_wi >= nvme_waves.size()) return;
        if (ready_nvme.active() && ready_nvme.slot == nvme_waves[nvme_wi].slot) return;
        launch_nvme_wave(nvme_wi);
    };
    auto stage_ready = [&]() -> bool {
        if (ready_nvme.active()) return true;
        if (plan_i >= wave_plan.size()) return true;
        return wave_plan[plan_i] == 0u;
    };

    using PipeWave = ExpertWave<MixedExpertCache>;
    auto drain_ready_nvme_slice = [&](int grp) -> PipeWave {
        PipeWave out;
        const size_t cnt = std::min(size_t(scr_half), ready_nvme.ids.size() - ready_nvme.next_off);
        out.ids.assign(ready_nvme.ids.begin() + ptrdiff_t(ready_nvme.next_off),
                       ready_nvme.ids.begin() + ptrdiff_t(ready_nvme.next_off + cnt));
        std::vector<const char *> wp(ready_nvme.ptrs.begin() + ptrdiff_t(ready_nvme.next_off),
                                     ready_nvme.ptrs.begin() + ptrdiff_t(ready_nvme.next_off + cnt));
        const uint8_t *rm_p = (ready_nvme.row_major.size() >= ready_nvme.next_off + cnt)
                                  ? (ready_nvme.row_major.data() + ready_nvme.next_off)
                                  : nullptr;
        out.batch = e.bank->stage_transient_scratch(local_layer, out.ids, wp, grp, rm_p);
        out.place();
        // Record after every slice so mid-wave cancellation or exceptions never overwrite an in-flight H2D copy.
        e.pf_nvme_ring.buf[size_t(ready_nvme.slot)].copied.record(h2d_stream, "deepseek41: NVMe staging H2D");
        ready_nvme.next_off += cnt;
        if (ready_nvme.next_off >= ready_nvme.ids.size()) ready_nvme.clear();
        return out;
    };

    uint64_t pipe_waves = uint64_t(deferred_seed.size()) + (res_uniq.empty() ? 0u : 1u) +
                          (cpu_lane.total_out > 0 ? 1u : 0u);
    StagedWaves<MixedExpertCache, PipeWave> waves(*e.bank, [&](int grp) -> std::optional<PipeWave> {
        if (ready_nvme.active()) return drain_ready_nvme_slice(grp);
        maybe_launch_next_nvme();
        if (plan_i >= wave_plan.size()) return std::nullopt;
        const bool take_nvme = (wave_plan[plan_i++] != 0u);
        if (take_nvme) {
            const auto &ws = nvme_waves[nvme_wi++];
            if (!read_guard.job.async_active && !read_guard.job.miss_pos.empty()) {
                nvme_engram_pause.pause(e.engram_prefetch.get());
            }
            e.bank->finish_host_tier_read_into(read_guard.job);
            ready_nvme.slot = ws.slot;
            ready_nvme.next_off = 0;
            ready_nvme.pin_guard.cache = e.bank.get();
            ready_nvme.pin_guard.layer = local_layer;
            ready_nvme.pin_guard.ext_blocks = std::move(read_guard.job.ext_blocks);
            ready_nvme.ids.assign(nvme_cold_ids.begin() + ptrdiff_t(ws.begin),
                                  nvme_cold_ids.begin() + ptrdiff_t(ws.begin + ws.count));
            ready_nvme.ptrs = std::move(read_guard.job.ptrs);
            ready_nvme.row_major = std::move(read_guard.job.ptr_row_major);
            // Retire deferred_seed's H2D tier epochs once after wave 0's NVMe read (keeping wave 0
            // overlapped with seed H2D) and before wave 1+ reserves blocks, so released VRAM duplicates
            // are reclaimed deterministically within the same layer without advancing det_epoch
            // (drains s.tier_evs in FIFO order; s.drip_flying / drip_epoch / bank.ready_epoch stay unchanged).
            if (!seed_tier_retired) {
                if (nvme_wi < nvme_waves.size()) e.bank->sync_host_tier_epochs();
                seed_tier_retired = true;
            }
            maybe_launch_next_nvme();
            if (!read_guard.job.async_active) nvme_engram_pause.resume();
            return drain_ready_nvme_slice(grp);
        }
        const size_t prev_scr_at = scr_at;
        PipeWave w;
        if (!stage_expert_wave(*e.bank, local_layer, scr_cold_ids, scr_cold_ptrs, scr_half, grp, scr_at, w))
            return std::nullopt;
        // stage_transient_scratch() already called touch_for_dma() + tier_epoch() on these RAM blocks,
        // so release their ext_pins and clear protection on colder non-tail experts immediately so
        // concurrent NVMe waves can admit hotter prompt experts into HostTier RAM once DMA lands.
        ram_pin_guard.unpin_up_to(scr_at);
        if (cold_evict_budget > 0) {
            for (size_t i = prev_scr_at; i < scr_at; ++i) {
                const int exp_id = scr_cold_ids[i];
                const bool keep = layer_borrowed ? (!keep_ram.empty() && keep_ram[size_t(exp_id)] != 0u)
                                                 : (tail_cnt[size_t(exp_id)] > 0);
                if (!keep) admit_mask[size_t(exp_id)] = HostExpertTier::kAdmitInactive;
            }
        }
        return w;
    });

    waves.run(
        [&](const PipeWave &w, int grp) {
            ++pipe_waves;
            exec_prefill_loaded_lot(e, local_layer, limit, src_xh, down_b_dst, y_dst, weights_dst, pf,
                                    buckets, slice_seq, w.batch.gate, w.batch.up, w.batch.down, w.ids, w.slots,
                                    scr_slots, [&]() { e.bank->wait_transient_scratch(grp); },
                                    /*transient_scratch=*/true, /*meta_on_compute=*/false, shared_a8);
        },
        [&]() {
            gate.check();
            // No non-blocking stage left (NVMe still in flight): run one deferred cold-seed VRAM chunk
            // on GPU while ReadPool reads.
            if (seed_ci < deferred_seed.size() && !stage_ready()) {
                run_one_seed_chunk(/*meta_on_comp=*/true);
                (void)cudaStreamQuery(e.s());
            }
        },
        stage_ready);

    while (seed_ci < deferred_seed.size()) {
        gate.check();
        run_one_seed_chunk(/*meta_on_comp=*/false);
    }

    if (e.prof.on) {
        uint64_t uniq = 0;
        for (int exp_id = 0; exp_id < E; ++exp_id) uniq += !buckets[size_t(exp_id)].empty();
        e.prof.chunk.unique += uniq;
        e.prof.chunk.waves += pipe_waves;
        e.prof.chunk.requested += uniq;
    }

    cpu_lane.finish_and_scatter(e, pf, down_b_dst, y_dst, weights_dst);
    ram_pin_guard.unpin_now();
}

void run_prefill_moe_legacy_lots(Ds41Cuda &e, int l, int local_layer, int wpos, int n_tokens, float limit,
                                 const int *routed_ids, const __half *src_xh, __nv_bfloat16 *down_b_dst,
                                 float *y_dst, const float *weights_dst, Ds41PrefillWork &pf,
                                 Ds41PrefillBorrow &borrow, Ds41CancelGate &gate, bool &xh_d2h_pending,
                                 const std::vector<std::vector<int>> &buckets, const std::vector<int> &tail_cnt,
                                 const std::vector<int> &total_cnt, const std::vector<float> &proj,
                                 const std::vector<uint8_t> &res_mask, const std::vector<uint8_t> &in_tier_mask,
                                 const std::vector<int> &cpu_cold_ids, int pf_cpu_th,
                                 bool layer_borrowed, bool incremental_warm,
                                 int planned_slots, int tail_start, int max_miss_lot,
                                 const A8Act *shared_a8) {
    const int K = e.cfg.n_experts_used, E = e.cfg.n_experts;
    const size_t total_asg = size_t(n_tokens) * K;
    const auto *ht = e.bank->host_tier();
    const int temp_slots = layer_borrowed ? e.bank->temporary_bank_slots(local_layer, e.temp_bank_slots()) : 0;
    const int slots_bank = layer_borrowed ? temp_slots : e.bank->slots(local_layer);
    const int stream_lot_cap = (ht && ht->frequency_admission()) ? 8 : 0;
    size_t slice_seq = 0;

    auto miss_lot_for_pins = [&](int pinned_cnt) -> int {
        if (pinned_cnt <= 0 || !e.host_tier_enabled_in_bank || !e.host_tier) return max_miss_lot;
        const int avail_blks = std::max(0, e.host_tier->class_active_blocks(local_layer) - pinned_cnt);
        const int eff_cap = std::max(1, avail_blks / (e.host_tier_copy_back ? 2 : 1));
        return max_miss_lot > 0 ? std::min(max_miss_lot, eff_cap) : eff_cap;
    };
    int active_miss_lot = miss_lot_for_pins(int(cpu_cold_ids.size()));

    std::vector<std::vector<int>> gpu_buckets;
    if (!cpu_cold_ids.empty()) {
        gpu_buckets = buckets;
        for (int exp_id : cpu_cold_ids) gpu_buckets[size_t(exp_id)].clear();
    }
    const auto &plan_buckets = cpu_cold_ids.empty() ? buckets : gpu_buckets;

    // Under disjoint copy-back HostTier (`disjoint_tier`), target all `planned_slots` for exclusive VRAM
    // residency (`eff_prob_slots = 0`) so cold-start and warm passes never leave 25% of VRAM holding
    // HostTier duplicates, and run all VRAM-resident `res_ids` upfront in Lot 0 (`interleave_res = false`)
    // before cold scan lots recycle scan slots (overlapping Lot 0 GPU MMQ with async CPU-lane execution).
    const bool disjoint_tier = ht != nullptr && e.host_tier_copy_back;
    const int eff_prob_slots = disjoint_tier ? 0 : ExpertHeatPolicy::probation_slots_for(planned_slots);
    const auto planned = ds41_plan_prefill_lots(
        plan_buckets, tail_start, res_mask, planned_slots, pf.batch_cap, layer_borrowed, temp_slots,
        proj.empty() ? nullptr : &proj, ExpertHeatPolicy::scan_slots_for(planned_slots),
        eff_prob_slots, &tail_cnt, active_miss_lot,
        incremental_warm, /*interleave_res=*/!disjoint_tier, stream_lot_cap,
        in_tier_mask.empty() ? nullptr : &in_tier_mask);
    if (ht && ht->frequency_admission() && !layer_borrowed) {
        // Align HostTier primary admission slots with the actual non-VRAM cold lots so experts routed to VRAM
        // (`res_mask` or non-cold lots) never hold phantom `primary_rem` reservations.
        std::vector<uint8_t> vram_skip = res_mask;
        for (size_t li = 0; li < planned.lots.size(); ++li) {
            if (li < planned.is_cold_lot.size() && planned.is_cold_lot[li]) continue;
            for (int exp_id : planned.lots[li])
                if (exp_id >= 0 && size_t(exp_id) < vram_skip.size()) vram_skip[size_t(exp_id)] = 1;
        }
        e.bank->refine_prefill_admit_mask(local_layer, tail_cnt, total_cnt, proj, vram_skip,
                                          /*borrowed=*/false, incremental_warm);
    }
    if (layer_borrowed) {
        auto &tail = borrow.hot->tail[local_layer];
        tail = ds41_update_tail_hot(tail, planned.tail_hot, n_tokens, planned_slots);
    }
    struct TempBank {
        MixedExpertCache *bank;
        int layer;
        ~TempBank() {
            if (!bank) return;
            try { bank->release_bank(layer); } catch (const std::exception &ex) {
                std::fprintf(stderr, "deepseek41: releasing temporary bank of layer %d: %s\n", layer, ex.what());
            }
        }
    } temp_bank{layer_borrowed ? e.bank.get() : nullptr, local_layer};

    if (e.prof.on) {
        uint64_t uniq = 0;
        for (int exp_id = 0; exp_id < E; ++exp_id) uniq += !buckets[size_t(exp_id)].empty();
        e.prof.chunk.unique += uniq;
        e.prof.chunk.waves += planned.lots.size() + (cpu_cold_ids.empty() ? 0u : 1u);
        for (const auto &lot : planned.lots) e.prof.chunk.requested += lot.size();
        e.prof.chunk.requested += cpu_cold_ids.size();
    }

    const auto before = e.route_trace.prefill ? e.cache_stats() : ExpertCacheStats{};
    auto run_gpu_lot = [&](const std::vector<int> &planned_lot, bool protect_scan) {
        const int lot_cap_slots = layer_borrowed ? temp_slots : 0;
        size_t lot_cursor = 0;
        while (lot_cursor < planned_lot.size()) {
            gate.check();
            const size_t fit_n = std::max<size_t>(
                1u, e.bank->fit_prefix(local_layer, planned_lot, lot_cursor, planned_lot.size() - lot_cursor, lot_cap_slots));
            std::vector<int> live_sub;
            const bool whole_lot = lot_cursor == 0 && fit_n == planned_lot.size() &&
                (active_miss_lot <= 0 || int(planned_lot.size()) <= active_miss_lot);
            const std::vector<int> &lot = whole_lot
                ? ((lot_cursor = planned_lot.size()), planned_lot)
                : (live_sub = ds41_take_live_sublot(planned_lot, lot_cursor, active_miss_lot,
                                                    [&](int exp_id) { return e.bank->resident(local_layer, exp_id); },
                                                    lot_cursor + fit_n));
            bool lot_has_disk_miss = false;
            if (e.engram_prefetch) {
                for (int exp_id : lot) {
                    if (!e.bank->resident(local_layer, exp_id) &&
                        (!ht || ht->peek(local_layer, exp_id) < 0)) {
                        lot_has_disk_miss = true;
                        break;
                    }
                }
            }
            Ds41Cuda::Ds41EngramPrefetcher::PauseGuard lot_engram_pause(lot_has_disk_miss ? e.engram_prefetch.get() : nullptr);
            const auto phys = e.bank->prepare_prefill_lot(local_layer, lot, layer_borrowed ? temp_slots : 0, protect_scan);
            exec_prefill_loaded_lot(e, local_layer, limit, src_xh, down_b_dst, y_dst, weights_dst, pf,
                                    buckets, slice_seq, e.bank->gate(), e.bank->up(), e.bank->down(),
                                    lot, phys, slots_bank, [&]() {
                                        e.bank->wait_misses();
                                        lot_engram_pause.resume();
                                    }, /*transient_scratch=*/false, /*meta_on_compute=*/false, shared_a8);
            lot_engram_pause.resume();
        }
    };

    size_t start_li = 0;
    if (!cpu_cold_ids.empty() && !planned.lots.empty() &&
        (planned.is_cold_lot.empty() || planned.is_cold_lot[0] == 0)) {
        run_gpu_lot(planned.lots[0], false);
        (void)cudaStreamQuery(e.s());
        start_li = 1;
    }

    PrefillCpuLane cpu_lane;
    std::vector<int> cpu_fallback_ids;
    if (!cpu_cold_ids.empty()) {
        cpu_lane.pin_and_pack(e, local_layer, cpu_cold_ids, buckets, pf, nullptr, &cpu_fallback_ids);
        active_miss_lot = miss_lot_for_pins(int(cpu_lane.pins.ext_blocks.size()));
    }
    cpu_lane.start(e, local_layer, n_tokens, pf_cpu_th, pf, xh_d2h_pending);

    for (size_t li = start_li; li < planned.lots.size(); ++li) {
        const bool protect_scan = li < planned.is_cold_lot.size() && planned.is_cold_lot[li] != 0;
        run_gpu_lot(planned.lots[li], protect_scan);
    }
    if (!cpu_fallback_ids.empty()) {
        const int raw_fb = layer_borrowed ? temp_slots : std::max(1, ExpertHeatPolicy::scan_slots_for(planned_slots));
        const size_t fb_cap = size_t(std::max(1, std::min(slots_bank, raw_fb)));
        for (size_t off = 0; off < cpu_fallback_ids.size(); off += fb_cap) {
            const size_t end = std::min(cpu_fallback_ids.size(), off + fb_cap);
            std::vector<int> fb_lot(cpu_fallback_ids.begin() + ptrdiff_t(off),
                                    cpu_fallback_ids.begin() + ptrdiff_t(end));
            run_gpu_lot(fb_lot, /*protect_scan=*/true);
        }
    }

    cpu_lane.finish_and_scatter(e, pf, down_b_dst, y_dst, weights_dst);
    if (layer_borrowed) {
        temp_bank.bank = nullptr;
        e.bank->release_bank(local_layer);
    }
    if (e.route_trace.prefill) {
        std::vector<int> trace_ids(routed_ids, routed_ids + total_asg);
        e.trace_prefill_layer(l, wpos, n_tokens, trace_ids, before);
    }
}

}  // namespace

bool ds41_want_prefill_cpu_lane(const Ds41Cuda &e, int local_layer, int n_tokens, bool allow_cpu_lane,
                                bool layer_borrowed) {
    // run_prefill_routed_moe_lots() excludes the final 8 prompt tokens (`final_asg_start = max(0, n_tokens - 8) * K`)
    // from ds41_select_prefill_cpu_experts(), so n_tokens <= 8 never schedules CPU experts; gating here skips the
    // dead pf.xh D2H copy (for both YOCO pruned tail layers and normal short follow-ups).
    if (!allow_cpu_lane || n_tokens <= 8 || n_tokens > kDs41PlanPrefillMax || !e.cpu_lane_active(local_layer) ||
        e.route_trace.on || !e.bank || !e.cpu_out_dev_b || !e.cpu_asg_dev_ids)
        return false;
    const bool ready_for_cpu = layer_borrowed ? e.bank->has_layout(local_layer) : e.bank->bank_ready(local_layer);
    const auto *ht = e.bank->host_tier();
    return ready_for_cpu && ht && ht->has_layer(local_layer) && ht->layer_live_resident(local_layer) > 0;
}

uint64_t Ds41Cuda::pf_nvme_ring_plan_bytes() const noexcept {
    if (!bank || !max_layer_slot_bytes || !any_partial_experts) return 0u;
    const int scr_half = bank->transient_scratch_slots() / 2;
    if (scr_half <= 0) return 0u;
    const size_t aligned = Ds41NvmeRing::align_page(max_layer_slot_bytes);
    const size_t w = size_t(std::max(scr_half, kDs41PfNvmeWaveCap));
    if (aligned == 0 || aligned > SIZE_MAX / 2u || w > SIZE_MAX / (2u * aligned)) return 0u;
    return uint64_t(w * 2u * aligned);
}

bool Ds41Cuda::ensure_pf_nvme_ring(int scr_half, size_t extra_host_reserve) noexcept {
    if (scr_half <= 0 || max_layer_slot_bytes == 0) return false;
    if (pf_nvme_ring.holds(scr_half, max_layer_slot_bytes)) return true;
    const size_t aligned = Ds41NvmeRing::align_page(max_layer_slot_bytes);
    if (aligned == 0 || aligned > SIZE_MAX / 2u) return false;
    const size_t two_slot = 2u * aligned;
    const int target = std::max(scr_half, kDs41PfNvmeWaveCap);
    const int mid = std::max(scr_half, target / 2);
    const size_t base_res = (extra_host_reserve <= SIZE_MAX - host_tier_plan.reserve_bytes)
                                ? (host_tier_plan.reserve_bytes + extra_host_reserve)
                                : SIZE_MAX;
    const size_t avail = host_available_ram_bytes();
    const size_t peers = size_t(std::max(0, (tp ? tp->local_ranks() : 1) - 1));
    auto try_wave = [&](int w) noexcept -> bool {
        size_t peer_extra = 0u;
        if (peers > 0) {
            if (size_t(w) > SIZE_MAX / two_slot) return false;
            const size_t ring_b = size_t(w) * two_slot;
            peer_extra = (ring_b > SIZE_MAX / peers) ? SIZE_MAX : (peers * ring_b);
        }
        const size_t eff_res = (peer_extra <= SIZE_MAX - base_res) ? (base_res + peer_extra) : SIZE_MAX;
        return pf_nvme_ring.try_ensure(w, aligned, eff_res, avail);
    };
    return try_wave(target) || (mid != target && try_wave(mid)) || (scr_half != mid && try_wave(scr_half));
}

void run_prefill_routed_moe_lots(Ds41Cuda &e, int l, int local_layer, int wpos, int n_tokens, uint32_t cached,
                                 bool allow_cpu_lane, const int *routed_ids, const __half *src_xh,
                                 __nv_bfloat16 *down_b_dst, float *y_dst, const float *weights_dst,
                                 Ds41PrefillWork &pf, Ds41PrefillBorrow &borrow, Ds41CancelGate &gate,
                                 bool &xh_d2h_pending, const A8Act *shared_a8) {
    const int H = e.cfg.hidden, K = e.cfg.n_experts_used, E = e.cfg.n_experts;
    const float limit = e.cfg.swiglu_clamp_exp[l];
    const size_t total_asg = size_t(n_tokens) * K;
    const bool layer_borrowed = size_t(local_layer) < borrow.is_borrowed.size() && borrow.is_borrowed[size_t(local_layer)];
    const bool want_cpu_pf_xh = ds41_want_prefill_cpu_lane(e, local_layer, n_tokens, allow_cpu_lane, layer_borrowed);

    ds41_check(cudaEventSynchronize(e.route_ev.get()), "waiting for layer-major routed experts");
    if (e.bank) e.bank->det_tick();
    e.lap(Ds41Prof::route);

    const int tail_start = route_tail_start(n_tokens, K);
    pf.work.build(routed_ids, total_asg, E, tail_start, "deepseek41: prompt");
    const auto &buckets = pf.work.of;
    const auto &tail_cnt = pf.work.tail, &total_cnt = pf.work.total;

    const int planned_slots =
        (!e.bank->bank_ready(local_layer) && size_t(local_layer) < e.layer_planned_slots.size() &&
         e.layer_planned_slots[size_t(local_layer)] > 0)
            ? e.layer_planned_slots[size_t(local_layer)]
            : e.bank->slots(local_layer);
    const bool ready = !layer_borrowed && e.bank->bank_ready(local_layer);
    std::vector<uint8_t> res_mask(size_t(E), 0);
    if (ready) {
        for (int exp_id = 0; exp_id < E; ++exp_id)
            if (e.bank->resident(local_layer, exp_id)) res_mask[size_t(exp_id)] = 1;
    }
    // Preserve prior-turn VRAM residents on short incremental turns (`<= 1024` tokens or shorter than
    // cached prefix); on legacy non-incremental turns, adapt VRAM to the new prompt's hot tail.
    const bool short_followup =
        (cached > 0) && (n_tokens <= 1024 || (n_tokens > 0 && uint32_t(n_tokens) < cached));
    const bool incremental_warm = short_followup && ready && !layer_borrowed;
    const auto proj = e.bank->begin_prefill_window(local_layer, tail_cnt, total_cnt, planned_slots,
                                                   layer_borrowed, incremental_warm);
    const int max_miss_lot = e.host_tier_layer_max_miss(local_layer);
    const auto *ht = e.bank->host_tier();

    const bool can_scratch = layer_borrowed ? e.bank->has_layout(local_layer)
                                            : (ready || planned_slots > 0 || e.bank->has_layout(local_layer));
    const int scr_slots = (can_scratch && !e.route_trace.on && e.host_tier_enabled_in_bank && e.host_tier &&
                           ht && ht->has_layer(local_layer))
                              ? e.bank->transient_scratch_slots()
                              : 0;
    const int scr_half = scr_slots / 2;
    const size_t layer_slot_b = size_t(local_layer) < e.layer_slot_bytes.size()
                                    ? e.layer_slot_bytes[size_t(local_layer)]
                                    : 0u;
    const bool pipe_eligible = scr_half > 0 && layer_slot_b > 0 && (layer_borrowed || planned_slots < E);
    if (pipe_eligible && !e.super_pf_work) (void)e.ensure_pf_nvme_ring(scr_half);
    const bool use_nvme_pipe = pipe_eligible && e.pf_nvme_ring.holds(scr_half, layer_slot_b);

    std::vector<uint8_t> in_tier_mask;
    if (ht && (want_cpu_pf_xh || (!use_nvme_pipe && ht->frequency_admission()))) {
        in_tier_mask.assign(size_t(E), 0);
        for (int exp_id = 0; exp_id < E; ++exp_id)
            if (!buckets[size_t(exp_id)].empty() && !res_mask[size_t(exp_id)] &&
                ht->peek(local_layer, exp_id) >= 0)
                in_tier_mask[size_t(exp_id)] = 1;
    }

    const int base_cpu_th = e.cpu_exec ? e.cpu_exec->threads() : 0;
    int pf_cpu_th = base_cpu_th;
    std::vector<int> cpu_cold_ids;
    if (want_cpu_pf_xh && !in_tier_mask.empty()) {
        const size_t slot_b = e.mean_layer_slot_bytes(size_t(local_layer));
        const double pcie_gbps = e.pcie_h2d_gbps > 0.0 ? e.pcie_h2d_gbps : 13.0;
        size_t est_disk_exp = 0;
        for (int exp_id = 0; exp_id < E; ++exp_id)
            if (!buckets[size_t(exp_id)].empty() && !res_mask[size_t(exp_id)] && !in_tier_mask[size_t(exp_id)])
                ++est_disk_exp;
        const bool heavy_nvme = est_disk_exp >= 12u;
        // Reserve 2 physical cores for ReadPool when NVMe is active so the CPU lane does not starve NVMe I/O.
        pf_cpu_th = (heavy_nvme && base_cpu_th >= 4) ? std::max(2, base_cpu_th - 2) : base_cpu_th;
        HostTierCpuTiming adj_cost{};
        const HostTierCpuTiming *cpu_cost = nullptr;
        if (size_t(local_layer) < e.layer_cpu_cost.size() && e.layer_cpu_cost[size_t(local_layer)].valid()) {
            adj_cost = e.layer_cpu_cost[size_t(local_layer)];
            // Empirical DDR/PCIe contention scaling (1.42 with concurrent NVMe+PCIe, 1.25 with PCIe only).
            const double cont_scale = heavy_nvme ? ((double(base_cpu_th) / double(pf_cpu_th)) * 1.42) : 1.25;
            adj_cost.pass_ms *= cont_scale;
            adj_cost.tok_ms *= cont_scale;
            cpu_cost = &adj_cost;
        }
        std::vector<uint8_t> vram_target_mask(size_t(E), 0);
        // Only exclude planned VRAM targets when this turn will actually populate VRAM (legacy non-incremental
        // or cold unbuilt non-borrowed layers); warm and borrowed 3-stage turns keep VRAM unchanged so RAM hits
        // stay eligible for CPU offload.
        if (!incremental_warm && planned_slots > 0 && !(use_nvme_pipe && (ready || layer_borrowed))) {
            std::vector<int> act;
            act.reserve(size_t(E));
            for (int exp_id = 0; exp_id < E; ++exp_id)
                if (!buckets[size_t(exp_id)].empty()) act.push_back(exp_id);
            const auto keep_ids = pick_hot_cands(act, size_t(planned_slots), /*require_hot=*/false,
                                                 buckets, tail_cnt, proj, E);
            for (int exp_id : keep_ids) vram_target_mask[size_t(exp_id)] = 1;
        }
        // Keep experts routed by the final 8 prompt tokens on GPU MMQ (`Q8_1`) rather than CPU FP32
        // so first-token logits stay consistent across cold and warm HostTier states.
        const int final_asg_start = std::max(0, n_tokens - 8) * K;
        for (size_t a = size_t(final_asg_start); a < total_asg; ++a)
            vram_target_mask[size_t(routed_ids[a])] = 1;
        const int pf_cpu_max_asgs = n_tokens >= 1024 ? 8192 : 4096;
        cpu_cold_ids = ds41_select_prefill_cpu_experts(
            buckets, res_mask, in_tier_mask, slot_b, pf_cpu_th, pcie_gbps,
            e.disk_gbps, /*max_tok_per_expert=*/HostTierCpuExec::kMaxTokens, pf_cpu_max_asgs, cpu_cost,
            &vram_target_mask, e.host_ddr_gbps);
        if (!cpu_cold_ids.empty() && e.host_tier_enabled_in_bank && e.host_tier) {
            const int cls_active = e.host_tier->class_active_blocks(local_layer);
            const int min_gpu_blocks = std::max(K * (e.host_tier_copy_back ? 2 : 1), cls_active / 4);
            const int max_ext_pins = std::max(0, cls_active - min_gpu_blocks);
            if (int(cpu_cold_ids.size()) > max_ext_pins) cpu_cold_ids.resize(size_t(max_ext_pins));
        }
    }

    if (use_nvme_pipe) {
        run_prefill_moe_nvme_pipe(e, local_layer, n_tokens, limit, src_xh, down_b_dst, y_dst, weights_dst, pf,
                                  borrow, gate, xh_d2h_pending, buckets, tail_cnt, proj, res_mask, cpu_cold_ids,
                                  pf_cpu_th, layer_borrowed, ready, short_followup, planned_slots, max_miss_lot,
                                  scr_slots, shared_a8);
    } else {
        run_prefill_moe_legacy_lots(e, l, local_layer, wpos, n_tokens, limit, routed_ids, src_xh, down_b_dst, y_dst,
                                    weights_dst, pf, borrow, gate, xh_d2h_pending, buckets, tail_cnt, total_cnt, proj,
                                    res_mask, in_tier_mask, cpu_cold_ids, pf_cpu_th, layer_borrowed, incremental_warm,
                                    planned_slots, tail_start, max_miss_lot, shared_a8);
    }

    if (down_b_dst)
        moe_common::moe_sum(down_b_dst, weights_dst, e.cfg.n_expert_shared ? y_dst : nullptr, y_dst, K, H, e.s(),
                            n_tokens);
}

}  // namespace tqllm
