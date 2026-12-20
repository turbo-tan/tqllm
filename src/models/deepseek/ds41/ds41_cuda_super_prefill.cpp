#include "ds41_cuda_prefill_internal.hpp"
#include "ds41_dspark.hpp"

#include "device_free_cuda.hpp"
#include "ds41_kernels.cuh"
#include "moe_common.cuh"
#include "prefill_observer_cuda.hpp"
#include "tp_comm.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <type_traits>

namespace tqllm {
using namespace tqllm_cuda;

namespace {
// Persistent single-worker runner so host staging memcpy + stream DMA overlap the compute stream
// without per-stripe std::thread spawn overhead.
class SuperPipeWorker {
public:
    explicit SuperPipeWorker(int dev_id) : th_([this, dev_id] { run(dev_id); }) {}
    SuperPipeWorker(const SuperPipeWorker &) = delete;
    SuperPipeWorker &operator=(const SuperPipeWorker &) = delete;
    ~SuperPipeWorker() {
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [this] { return !busy_; });
            stop_ = true;
        }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
    }

    template <class Fn>
    void start(Fn &&fn) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this] { return !busy_; });
        if (err_) {
            std::exception_ptr ep = err_;
            err_ = nullptr;
            std::rethrow_exception(ep);
        }
        job_ = std::forward<Fn>(fn);
        busy_ = true;
        lk.unlock();
        cv_.notify_all();
    }

    void wait() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this] { return !busy_; });
        if (err_) {
            std::exception_ptr ep = err_;
            err_ = nullptr;
            std::rethrow_exception(ep);
        }
    }

private:
    void run(int dev_id) {
        (void)cudaSetDevice(dev_id);
        for (;;) {
            std::function<void()> fn;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this] { return busy_ || stop_; });
                if (!busy_ && stop_) break;
                fn = std::move(job_);
            }
            std::exception_ptr ep;
            try {
                if (fn) fn();
            } catch (...) {
                ep = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                job_ = nullptr;
                err_ = ep;
                busy_ = false;
            }
            cv_.notify_all();
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::function<void()> job_;
    std::exception_ptr err_;
    bool busy_ = false;
    bool stop_ = false;
    std::thread th_;
};
}  // namespace

int Ds41Cuda::prepare_super_prefill(int total, int win_cap, int cand_stride, Ds41PrefillBorrow &borrow,
                                    bool keep_dspark_last_win, int max_end_pos) {
    super_pf_work.reset();
    const int engram_w = engram.is_open() ? cfg.engram_cols * cfg.engram_head_dim : 0;
    const size_t base_scratch = size_t(win_cap) * size_t(std::max(cfg.hidden, engram_w)) * sizeof(float) * 2;
    auto align256 = [](size_t b) { return (b + 255u) & ~size_t(255u); };

    if (total <= win_cap || win_cap < kDs41PlanPrefillBaseMax || !bank) {
        fit_host_tier_for_request(base_scratch);
        borrow = acquire_prefill_work(win_cap, cand_stride);
        (void)ensure_prefill_work(win_cap, cand_stride);
        return win_cap;
    }

    bool need_topk = tp && (incoming.topk || outgoing.topk);
    bool need_cand = tp && (incoming.candidates || outgoing.candidates);
    for (int l = lo; l < hi; ++l) {
        if (!cfg.is_topk_source(l) && cfg.topk_src_of[size_t(l)] >= 0) need_topk = true;
        if (cfg.is_topk_source(l) && cfg.candidate_source_layer >= 0 && l > cfg.candidate_source_layer)
            need_cand = true;
    }
    const Ds41SuperPrefillShape shape{cfg.hidden, cfg.hc_mult, cfg.n_experts_used, cfg.indexer_top_k,
                                      cand_stride, need_topk, need_cand};

    if (pf_work && !prefill_work_fits(win_cap, cand_stride)) pf_work.reset();
    const int alloc_cand = ds41_alloc_candidate_stride(block_stride, cand_stride);
    const size_t base_work = prefill_work_fits(win_cap, cand_stride) ? 0 : work_bytes_for(win_cap, alloc_cand);
    std::vector<size_t> planned_bytes(local.size(), 0);
    size_t unbuilt_bytes = 0, max_temp_bank = 0;
    for (size_t l = 0; l < local.size(); ++l) {
        if (!layer_slot_bytes[l] || !layer_planned_slots[l]) continue;
        planned_bytes[l] = layer_slot_bytes[l] * size_t(layer_planned_slots[l]) + kExpertBankMaxPadding;
        if (!bank->bank_ready(int(l))) unbuilt_bytes += planned_bytes[l];
        const int temp_slots = std::min(layer_planned_slots[l], temp_bank_slots());
        max_temp_bank = std::max(max_temp_bank, layer_slot_bytes[l] * size_t(temp_slots) + kExpertBankMaxPadding);
    }
    const size_t free_now = device_free_bytes();
    const size_t effective_free = free_now > unbuilt_bytes ? free_now - unbuilt_bytes : 0;
    const size_t usable_vram = effective_free + ds41_borrowable_bank_bytes(planned_bytes, max_temp_bank);
    const size_t base_vram_need = base_work + max_temp_bank + kDs41BorrowSpare;
    const size_t avail_extra_vram = usable_vram > base_vram_need ? usable_vram - base_vram_need : 0;
    auto super_borrowable_bytes = [](const std::vector<size_t> &bank_bytes, size_t temp_bank_bytes) -> size_t {
        std::vector<size_t> active;
        active.reserve(bank_bytes.size());
        for (size_t b : bank_bytes)
            if (b > 0) active.push_back(b);
        if (active.size() < 2) return 0;
        std::sort(active.begin(), active.end(), std::greater<size_t>());
        const size_t keep = std::max<size_t>(1, active.size() / 10);
        const size_t max_lend = active.size() > keep ? (active.size() - keep) : 0;
        size_t sum = 0;
        for (size_t i = 0; i < max_lend; ++i) sum += active[i];
        return sum > temp_bank_bytes ? sum - temp_bank_bytes : 0;
    };
    const size_t usable_h_vram = effective_free + super_borrowable_bytes(planned_bytes, max_temp_bank);
    const size_t avail_h_vram = usable_h_vram > base_vram_need ? usable_h_vram - base_vram_need : 0;

    const size_t cur_avail_ram = host_available_ram_bytes();
    const size_t local_ranks = size_t(std::max(1, tp ? tp->local_ranks() : 1));
    const size_t detachable =
        (host_tier && host_tier_fitted_once && host_tier->attached_chunks() > host_tier_min_viable_chunks)
            ? size_t(host_tier->attached_chunks() - host_tier_min_viable_chunks) * host_tier->chunk_bytes()
            : 0;
    const size_t lazy_engram = (!host_tier_fitted_once && engram.is_open()) ? engram.cache_bytes() : 0;
    const size_t pending_tier_b = (!host_tier_fitted_once && host_tier) ? (host_tier_plan.want_bytes * local_ranks) : 0;
    const size_t host_reserve =
        (host_tier ? host_tier_plan.reserve_bytes : kDs41MinDecodeReserve) + base_scratch + lazy_engram +
        kDs41HostTierChunk + (size_t(4) << 30);
    const size_t effective_avail = cur_avail_ram > pending_tier_b ? (cur_avail_ram - pending_tier_b) : 0;
    const size_t unpinned_extra = effective_avail > host_reserve ? (effective_avail - host_reserve) : 0;
    const size_t avail_extra_host = unpinned_extra / local_ranks + detachable;

    int super_total = total;
    if (tp && tp->world() > 1) {
        const size_t tier_b = host_tier_enabled_in_bank && host_tier
            ? size_t(host_tier->attached_chunks()) * host_tier->chunk_bytes()
            : host_tier_plan.want_bytes;
        const bool true_partial =
            !host_tier ||
            ds41_host_tier_partial_ram(tier_b, host_tier_total_experts_b,
                                       host_tier_copy_back ? host_tier_vram_bank_b : 0u);
        if (!true_partial) super_total = total / tp->world();
    }

    auto super_vram_state_bytes = [&](int cap, bool include_topk) -> size_t {
        if (cap <= 0) return 0;
        const size_t ct = size_t(cap), cH = size_t(cfg.hidden), chc = size_t(cfg.hc_mult);
        size_t b = align256(ct * chc * cH * sizeof(__nv_bfloat16)) +
                   align256(ct * chc * sizeof(float)) +
                   align256(ct * chc * sizeof(float)) +
                   align256(ct * chc * chc * sizeof(float));
        if (include_topk && shape.need_topk) {
            b += align256(ct * sizeof(int)) +
                 align256(ct * size_t(std::max(0, cfg.indexer_top_k)) * sizeof(int));
        }
        return b;
    };
    auto super_host_bytes_vram_state = [&](int cap, bool topk_in_vram) -> size_t {
        if (cap <= 0) return 0;
        const size_t ct = size_t(cap), cK = size_t(std::max(0, cfg.n_experts_used));
        size_t b = align256(ct * cK * sizeof(int));
        if (!topk_in_vram && shape.need_topk) {
            b += align256(ct * sizeof(int)) +
                 align256(ct * size_t(std::max(0, cfg.indexer_top_k)) * sizeof(int));
        }
        if (shape.need_cand && cand_stride > 0) {
            b += align256(ct * size_t(cand_stride));
        }
        return b;
    };
    auto try_plan_vram_state = [&](int cap, bool &out_topk_in_vram, size_t &out_dev_bytes,
                                   size_t &out_host_bytes) -> bool {
        if (cap <= win_cap) return false;
        const size_t dev_stream = ds41_super_prefill_dev_bytes(shape, cap, /*use_down_b=*/false);
        auto fits = [&](bool inc_tk) -> bool {
            const size_t dev_b = dev_stream + super_vram_state_bytes(cap, inc_tk);
            const size_t host_b = super_host_bytes_vram_state(cap, inc_tk);
            if (host_b > avail_extra_host) return false;
            if (dev_b <= avail_h_vram && avail_h_vram - dev_b >= kDs41AllocSlack) {
                out_topk_in_vram = inc_tk;
                out_dev_bytes = dev_b;
                out_host_bytes = host_b;
                return true;
            }
            return false;
        };
        if (shape.need_topk && fits(true)) return true;
        return fits(false);
    };

    const bool use_h_bf16 = true;
    Ds41SuperPrefillPlan plan =
        ds41_choose_super_prefill_plan(shape, super_total, win_cap, avail_extra_vram, avail_extra_host,
                                       /*exact=*/false, use_h_bf16);
    bool plan_h_in_vram = false;
    bool plan_topk_in_vram = false;
    {
        const int max_mult = (super_total + win_cap - 1) / win_cap;
        for (int mult = max_mult; mult >= 2; --mult) {
            const int s_try = int(std::min<int64_t>(super_total, int64_t(mult) * int64_t(win_cap)));
            if (s_try < plan.super_cap) break;
            bool tk_vram = false;
            size_t v_dev = 0, v_host = 0;
            if (try_plan_vram_state(s_try, tk_vram, v_dev, v_host)) {
                plan.super_cap = s_try;
                plan.use_down_b = false;
                plan.dev_bytes = v_dev;
                plan.host_bytes = v_host;
                plan_h_in_vram = true;
                plan_topk_in_vram = tk_vram;
                break;
            }
        }
    }
    if (keep_dspark_last_win &&
        !ds41_super_prefill_dspark_fits_last(0, plan.super_cap, win_cap, chunk, total, cluster_dspark_ring_cap)) {
        plan = {win_cap, false, 0, 0};
        plan_h_in_vram = false;
        plan_topk_in_vram = false;
    }

    if (tp && tp->world() > 1) {
        const int32_t mine_cap = int32_t(plan.super_cap);
        std::vector<int32_t> all_caps(size_t(tp->world()));
        tp->ctl_all_gather(&mine_cap, all_caps.data(), sizeof mine_cap);
        const int agreed = int(*std::min_element(all_caps.begin(), all_caps.end()));
        if (agreed <= win_cap) {
            plan = {win_cap, false, 0, 0};
            plan_h_in_vram = false;
            plan_topk_in_vram = false;
        } else if (agreed != plan.super_cap) {
            bool tk_vram = false;
            size_t v_dev = 0, v_host = 0;
            if (try_plan_vram_state(agreed, tk_vram, v_dev, v_host)) {
                plan.super_cap = agreed;
                plan.use_down_b = false;
                plan.dev_bytes = v_dev;
                plan.host_bytes = v_host;
                plan_h_in_vram = true;
                plan_topk_in_vram = tk_vram;
            } else {
                plan_h_in_vram = false;
                plan_topk_in_vram = false;
                plan.super_cap = agreed;
                plan.host_bytes = ds41_super_prefill_host_bytes(shape, agreed, use_h_bf16);
                const size_t dev_exact = ds41_super_prefill_dev_bytes(shape, agreed, true);
                plan.use_down_b = dev_exact <= avail_extra_vram && avail_extra_vram - dev_exact >= kDs41AllocSlack;
                plan.dev_bytes = ds41_super_prefill_dev_bytes(shape, agreed, plan.use_down_b);
            }
        }
    }

    const size_t pipe_dev_ask =
        (!plan_h_in_vram && plan.super_cap > win_cap && use_h_bf16)
            ? 2u * align256(size_t(win_cap) * size_t(cfg.hc_mult) * size_t(cfg.hidden) * sizeof(__nv_bfloat16))
            : 0u;
    const bool fit_pipe_dev =
        pipe_dev_ask > 0 && avail_extra_vram >= plan.dev_bytes + pipe_dev_ask + kDs41AllocSlack;

    int max_ckv_rows = 0;
    if (plan.super_cap > win_cap && compact_ckv && cfg.head_dim == 512) {
        const int end_pos = max_end_pos > 0 ? max_end_pos : total;
        for (int l = lo; l < hi; ++l) {
            if (cfg.kv_src_of[size_t(l)] >= 0 && cfg.compress_ratios[size_t(l)] > 0) {
                const int rows = std::min<int>(max_compressed, end_pos / cfg.compress_ratios[size_t(l)]);
                max_ckv_rows = std::max(max_ckv_rows, rows);
            }
        }
    }
    const size_t ckv_f16_bytes =
        max_ckv_rows > 0 ? align256(size_t(max_ckv_rows) * size_t(cfg.head_dim) * sizeof(__half)) : 0u;
    const int cand_bits_stride = (plan.super_cap > win_cap && shape.need_cand && cand_stride > 0)
                                     ? ((cand_stride + 7) / 8)
                                     : 0;
    const size_t cand_vram_bytes = cand_bits_stride > 0
                                       ? align256(size_t(plan.super_cap) * size_t(cand_bits_stride))
                                       : 0u;
    auto align128 = [](size_t v) { return (v + 127u) & ~size_t(127u); };
    size_t max_layer_dq_halfs = 0;
    if (plan.super_cap > win_cap) {
        for (int l = lo; l < hi; ++l) {
            const auto &lw = local[size_t(l - lo)];
            size_t dq_h = 0;
            if (lw.ob.mat.fmt) dq_h += align128(size_t(lw.ob.mat.rows) * size_t(lw.ob.mat.cols));
            if (cfg.o_groups == 1) {
                if (lw.oa.mat.fmt) dq_h += align128(size_t(lw.oa.mat.rows) * size_t(lw.oa.mat.cols));
            } else if (!lw.oa.groups.empty()) {
                const int gw = cfg.n_heads * cfg.head_dim / cfg.o_groups, gr = cfg.o_lora_rank;
                bool unif = int(lw.oa.groups.size()) == cfg.o_groups;
                for (int g = 0; unif && g < cfg.o_groups; ++g) {
                    const Mat &gm = lw.oa.groups[size_t(g)];
                    if (!gm.fmt || gm.rows != gr || gm.cols != gw) unif = false;
                }
                if (unif) dq_h += align128(size_t(cfg.o_groups) * size_t(gr) * size_t(gw));
            }
            if (lw.qb.mat.fmt) dq_h += align128(size_t(lw.qb.mat.rows) * size_t(lw.qb.mat.cols));
            if (lw.qa.mat.fmt) dq_h += align128(size_t(lw.qa.mat.rows) * size_t(lw.qa.mat.cols));
            if (lw.kv.mat.fmt) dq_h += align128(size_t(lw.kv.mat.rows) * size_t(lw.kv.mat.cols));
            max_layer_dq_halfs = std::max(max_layer_dq_halfs, dq_h);
        }
    }
    const size_t layer_dq_bytes = max_layer_dq_halfs > 0 ? align256(max_layer_dq_halfs * sizeof(__half)) : 0u;
    const size_t head_avail = plan_h_in_vram ? avail_h_vram : avail_extra_vram;
    size_t extra_vram_ask = plan.dev_bytes + (fit_pipe_dev ? pipe_dev_ask : 0u);
    const bool fit_ckv_f16 =
        ckv_f16_bytes > 0 && head_avail >= extra_vram_ask + ckv_f16_bytes + kDs41AllocSlack;
    if (fit_ckv_f16) extra_vram_ask += ckv_f16_bytes;
    const bool fit_cand_vram =
        cand_vram_bytes > 0 && head_avail >= extra_vram_ask + cand_vram_bytes + kDs41AllocSlack;
    if (fit_cand_vram) {
        extra_vram_ask += cand_vram_bytes;
        const size_t cand_host_b = align256(size_t(plan.super_cap) * size_t(cand_stride));
        if (plan.host_bytes >= cand_host_b) plan.host_bytes -= cand_host_b;
    }
    const bool fit_layer_dq =
        layer_dq_bytes > 0 && head_avail >= extra_vram_ask + layer_dq_bytes + kDs41AllocSlack;
    if (fit_layer_dq) extra_vram_ask += layer_dq_bytes;

    fit_host_tier_for_request(base_scratch + (plan.super_cap > win_cap ? (local_ranks * plan.host_bytes) : 0));
    borrow = acquire_prefill_work(win_cap, cand_stride, plan.super_cap > win_cap ? extra_vram_ask : 0u);
    (void)ensure_prefill_work(win_cap, cand_stride);

    if (plan.super_cap > win_cap) {
        auto sp = std::make_unique<Ds41SuperPrefillWork>();
        sp->super_cap = plan.super_cap;
        sp->win_cap = win_cap;
        sp->cand_stride = cand_stride;
        sp->use_down_b = plan.use_down_b;
        sp->h_in_vram = plan_h_in_vram;
        sp->topk_in_vram = plan_topk_in_vram;
        const size_t t = size_t(plan.super_cap), H = size_t(cfg.hidden), hc = size_t(cfg.hc_mult);
        const size_t K = size_t(cfg.n_experts_used);

        auto try_dev = [&]<class T>(T *&ptr, size_t count) -> bool {
            if (!count) { ptr = nullptr; return true; }
            void *p = nullptr;
            if (cudaMalloc(&p, align256(count * sizeof(T))) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            sp->dev_owned.emplace_back(p);
            ptr = static_cast<T *>(p);
            return true;
        };

        bool alloc_ok = try_dev(sp->whole_xh, t * H) &&
                        try_dev(sp->whole_y, t * H) &&
                        try_dev(sp->whole_weights, t * K) &&
                        (!sp->use_down_b || try_dev(sp->whole_down_b, t * K * H));
        if (alloc_ok && sp->h_in_vram) {
            alloc_ok = try_dev(sp->dev_h_bf16, t * hc * H) &&
                       try_dev(sp->dev_pre, t * hc) &&
                       try_dev(sp->dev_post, t * hc) &&
                       try_dev(sp->dev_comb, t * hc * hc) &&
                       (!sp->topk_in_vram ||
                        (try_dev(sp->dev_tk_counts, t) &&
                         try_dev(sp->dev_tk_ids, t * size_t(std::max(0, cfg.indexer_top_k)))));
            if (alloc_ok) {
                sp->h_bf16 = true;
                sp->pipe_ready = false;
            }
        } else if (alloc_ok && use_h_bf16) {
            const size_t dev_mark = sp->dev_owned.size();
            const size_t pipe_elems = size_t(win_cap) * hc * H;
            const int stripe_toks = std::min(win_cap, 512);
            const size_t slot_b = align256(size_t(stripe_toks) * hc * H * sizeof(__nv_bfloat16));
            cudaStream_t hs = nullptr, ds = nullptr;
            cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr;
            cudaEvent_t he0 = nullptr, he1 = nullptr, de0 = nullptr, de1 = nullptr;
            void *hp0 = nullptr, *hp1 = nullptr, *dp0 = nullptr, *dp1 = nullptr;
            if (fit_pipe_dev && try_dev(sp->dev_h_in, pipe_elems) && try_dev(sp->dev_h_out, pipe_elems) &&
                cudaStreamCreateWithFlags(&hs, cudaStreamNonBlocking) == cudaSuccess &&
                cudaStreamCreateWithFlags(&ds, cudaStreamNonBlocking) == cudaSuccess &&
                cudaEventCreateWithFlags(&ev0, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&ev1, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&ev2, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&he0, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&he1, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&de0, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&de1, cudaEventDisableTiming) == cudaSuccess &&
                cudaMallocHost(&hp0, slot_b) == cudaSuccess &&
                cudaMallocHost(&hp1, slot_b) == cudaSuccess &&
                cudaMallocHost(&dp0, slot_b) == cudaSuccess &&
                cudaMallocHost(&dp1, slot_b) == cudaSuccess) {
                sp->h_bf16 = true;
                sp->pipe_ready = true;
                sp->pipe_stripe_toks = stripe_toks;
                sp->pipe_slot_bytes = slot_b;
                sp->h2d_stream.reset(hs);
                sp->d2h_stream.reset(ds);
                sp->pipe_ev_in_done.reset(ev0);
                sp->pipe_ev_in_free.reset(ev1);
                sp->pipe_ev_out_ready.reset(ev2);
                sp->h2d_ev_s[0].reset(he0);
                sp->h2d_ev_s[1].reset(he1);
                sp->d2h_ev_s[0].reset(de0);
                sp->d2h_ev_s[1].reset(de1);
                sp->h2d_pin_slab[0].reset(hp0);
                sp->h2d_pin_slab[1].reset(hp1);
                sp->d2h_pin_slab[0].reset(dp0);
                sp->d2h_pin_slab[1].reset(dp1);
                sp->h2d_pin[0] = static_cast<uint8_t *>(hp0);
                sp->h2d_pin[1] = static_cast<uint8_t *>(hp1);
                sp->d2h_pin[0] = static_cast<uint8_t *>(dp0);
                sp->d2h_pin[1] = static_cast<uint8_t *>(dp1);
            } else {
                if (hp0) (void)cudaFreeHost(hp0);
                if (hp1) (void)cudaFreeHost(hp1);
                if (dp0) (void)cudaFreeHost(dp0);
                if (dp1) (void)cudaFreeHost(dp1);
                if (ev0) (void)cudaEventDestroy(ev0);
                if (ev1) (void)cudaEventDestroy(ev1);
                if (ev2) (void)cudaEventDestroy(ev2);
                if (he0) (void)cudaEventDestroy(he0);
                if (he1) (void)cudaEventDestroy(he1);
                if (de0) (void)cudaEventDestroy(de0);
                if (de1) (void)cudaEventDestroy(de1);
                if (hs) (void)cudaStreamDestroy(hs);
                if (ds) (void)cudaStreamDestroy(ds);
                (void)cudaGetLastError();
                sp->dev_owned.resize(dev_mark);
                sp->dev_h_in = nullptr;
                sp->dev_h_out = nullptr;
                plan.host_bytes = ds41_super_prefill_host_bytes(shape, sp->super_cap, false);
                if (plan.host_bytes > avail_extra_host) alloc_ok = false;
            }
        }
        if (alloc_ok && shape.need_topk && !sp->topk_in_vram && cfg.indexer_top_k > 0) {
            const size_t tk_elems = std::min(size_t(win_cap) * size_t(cfg.indexer_top_k),
                                             (16u * 1024u * 1024u) / sizeof(int));
            const size_t tk_bytes = align256(tk_elems * sizeof(int));
            cudaEvent_t te0 = nullptr, te1 = nullptr;
            void *tp0 = nullptr, *tp1 = nullptr;
            if (cudaEventCreateWithFlags(&te0, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&te1, cudaEventDisableTiming) == cudaSuccess &&
                cudaMallocHost(&tp0, tk_bytes) == cudaSuccess &&
                cudaMallocHost(&tp1, tk_bytes) == cudaSuccess) {
                sp->tk_pin_elems = tk_elems;
                sp->tk_pin_ev[0].reset(te0);
                sp->tk_pin_ev[1].reset(te1);
                sp->tk_pin_slab[0].reset(tp0);
                sp->tk_pin_slab[1].reset(tp1);
                sp->tk_pin[0] = static_cast<int *>(tp0);
                sp->tk_pin[1] = static_cast<int *>(tp1);
            } else {
                if (tp0) (void)cudaFreeHost(tp0);
                if (tp1) (void)cudaFreeHost(tp1);
                if (te0) (void)cudaEventDestroy(te0);
                if (te1) (void)cudaEventDestroy(te1);
                (void)cudaGetLastError();
            }
        }
        if (alloc_ok && fit_cand_vram) {
            if (try_dev(sp->dev_cand_bits, size_t(plan.super_cap) * size_t(cand_bits_stride))) {
                sp->cand_in_vram = true;
                sp->cand_bits_stride = cand_bits_stride;
            } else {
                sp->cand_in_vram = false;
                sp->cand_bits_stride = 0;
                sp->dev_cand_bits = nullptr;
            }
        }
        if (alloc_ok) {
            const bool host_mhc = !sp->h_in_vram;
            const bool host_h = !sp->h_in_vram;
            const bool host_tk = shape.need_topk && !sp->topk_in_vram;
            const bool host_cand = shape.need_cand && cand_stride > 0 && !sp->cand_in_vram;
            const size_t pinned_bytes =
                align256(t * K * sizeof(int)) +
                (host_mhc ? (align256(t * hc * sizeof(float)) +
                             align256(t * hc * sizeof(float)) +
                             align256(t * hc * hc * sizeof(float))) : 0u) +
                (host_tk ? align256(t * sizeof(int)) : 0u);
            const size_t pageable_bytes = std::max<size_t>(
                256u,
                (host_h ? align256(t * hc * H * (sp->h_bf16 ? sizeof(__nv_bfloat16) : sizeof(float))) : 0u) +
                    (host_tk ? align256(t * size_t(cfg.indexer_top_k) * sizeof(int)) : 0u) +
                    (host_cand ? align256(t * size_t(cand_stride)) : 0u));
            void *ids_p = nullptr;
            void *hp = std::malloc(pageable_bytes);
            if (!hp || cudaMallocHost(&ids_p, pinned_bytes) != cudaSuccess) {
                if (hp) std::free(hp);
                if (ids_p) (void)cudaFreeHost(ids_p);
                (void)cudaGetLastError();
                alloc_ok = false;
            } else {
                sp->host_slab.reset(static_cast<uint8_t *>(hp));
                sp->pinned_ids_slab.reset(ids_p);
                auto *cur_pin = static_cast<uint8_t *>(ids_p);
                auto take_pin = [&](auto *&ptr, size_t count) {
                    using Elem = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
                    ptr = reinterpret_cast<Elem *>(cur_pin);
                    cur_pin += align256(count * sizeof(Elem));
                };
                take_pin(sp->pinned_ids, t * K);
                if (host_mhc) {
                    take_pin(sp->pre_host, t * hc);
                    take_pin(sp->post_host, t * hc);
                    take_pin(sp->comb_host, t * hc * hc);
                }
                if (host_tk) take_pin(sp->tk_counts_host, t);

                auto *cur = static_cast<uint8_t *>(hp);
                auto take = [&](auto *&ptr, size_t count) {
                    using Elem = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
                    ptr = reinterpret_cast<Elem *>(cur);
                    cur += align256(count * sizeof(Elem));
                };
                if (host_h) {
                    if (sp->h_bf16) take(sp->h_bf16_host, t * hc * H);
                    else take(sp->h_host, t * hc * H);
                }
                if (host_tk) take(sp->tk_ids_host, t * size_t(cfg.indexer_top_k));
                if (host_cand) take(sp->cand_host, t * size_t(cand_stride));
            }
        }
        if (alloc_ok) {
            const size_t max_row_elems =
                sp->h_in_vram ? (size_t(win_cap) * size_t(std::max(cfg.hidden, engram_w)))
                              : (size_t(win_cap) * size_t(engram_w));
            if (max_row_elems > 0 && max_row_elems * sizeof(float) <= (size_t(104) << 20)) {
                void *rp = nullptr;
                cudaEvent_t re0 = nullptr, re1 = nullptr;
                if (cudaEventCreateWithFlags(&re0, cudaEventDisableTiming) == cudaSuccess &&
                    cudaEventCreateWithFlags(&re1, cudaEventDisableTiming) == cudaSuccess &&
                    cudaMallocHost(&rp, align256(max_row_elems * sizeof(float))) == cudaSuccess) {
                    sp->row_pin_alt_slab.reset(rp);
                    sp->row_pin_alt = static_cast<float *>(rp);
                    sp->row_pin_alt_elems = max_row_elems;
                    sp->row_ev[0].reset(re0);
                    sp->row_ev[1].reset(re1);
                } else {
                    if (rp) (void)cudaFreeHost(rp);
                    if (re0) (void)cudaEventDestroy(re0);
                    if (re1) (void)cudaEventDestroy(re1);
                    (void)cudaGetLastError();
                }
            }
        }
        if (tp && tp->world() > 1) {
            const int32_t mine_ok = alloc_ok ? 1 : 0;
            std::vector<int32_t> all_ok(size_t(tp->world()));
            tp->ctl_all_gather(&mine_ok, all_ok.data(), sizeof mine_ok);
            for (int32_t v : all_ok)
                if (!v) alloc_ok = false;
        }
        if (alloc_ok && fit_ckv_f16) {
            if (try_dev(sp->ckv_f16, size_t(max_ckv_rows) * size_t(cfg.head_dim))) {
                sp->ckv_f16_cap_rows = max_ckv_rows;
            } else {
                sp->ckv_f16 = nullptr;
                sp->ckv_f16_cap_rows = 0;
            }
        }
        if (alloc_ok && fit_layer_dq) {
            if (try_dev(sp->layer_dq, max_layer_dq_halfs)) {
                sp->layer_dq_halfs = max_layer_dq_halfs;
            } else {
                sp->layer_dq = nullptr;
                sp->layer_dq_halfs = 0;
            }
        }
        if (alloc_ok) {
            if (prof.on || (std::getenv("TQLLM_DEBUG") && std::getenv("TQLLM_DEBUG")[0] != '\0')) {
                const double ckv_f16_mb = double(size_t(sp->ckv_f16_cap_rows) * size_t(cfg.head_dim) * sizeof(__half)) /
                                          (1024.0 * 1024.0);
                const double cand_vram_mb =
                    sp->cand_in_vram ? (double(size_t(sp->super_cap) * size_t(sp->cand_bits_stride)) / (1024.0 * 1024.0))
                                     : 0.0;
                const double layer_dq_mb = double(sp->layer_dq_halfs * sizeof(__half)) / (1024.0 * 1024.0);
                std::fprintf(stderr,
                             "deepseek41: super_prefill super_cap=%d win_cap=%d h_bf16=%d h_in_vram=%d topk_in_vram=%d "
                             "cand_vram=%d pipe_ready=%d row_async=%d use_down_b=%d ckv_f16_mb=%.1f cand_vram_mb=%.1f "
                             "layer_dq_mb=%.1f host_mb=%.1f dev_mb=%.1f\n",
                             sp->super_cap, win_cap, sp->h_bf16 ? 1 : 0, sp->h_in_vram ? 1 : 0,
                             sp->topk_in_vram ? 1 : 0, sp->cand_in_vram ? 1 : 0, sp->pipe_ready ? 1 : 0,
                             sp->row_pin_alt ? 1 : 0, sp->use_down_b ? 1 : 0, ckv_f16_mb, cand_vram_mb, layer_dq_mb,
                             double(plan.host_bytes) / (1024.0 * 1024.0), double(plan.dev_bytes) / (1024.0 * 1024.0));
            }
            super_pf_work = std::move(sp);
            return plan.super_cap;
        }
    }
    return win_cap;
}

uint32_t Ds41Cuda::prefill_layer_major_super(const uint32_t *ids, int wpos, int total, bool do_sample,
                                              uint32_t cached, uint32_t full_total, Ds41PrefillWork &pf,
                                              Ds41SuperPrefillWork &sp, Ds41PrefillBorrow &borrow) {
    const int H = cfg.hidden, hc = cfg.hc_mult, K = cfg.n_experts_used, E = cfg.n_experts;
    const int D = cfg.head_dim, heads = cfg.n_heads;
    const int sub_win = ds41_super_prefill_sub_window(total, pf.win_cap, sp.win_cap, chunk);
    std::vector<std::pair<int, int>> subs;
    for (int off = 0; off < total; off += sub_win) subs.emplace_back(off, std::min(sub_win, total - off));
    const int M = int(subs.size());
    const int last_woff = subs.back().first;

    const int dspark_total_end = std::max(int(full_total), wpos + total);
    const int dspark_keep_from = dspark ? std::max(0, dspark_total_end - dspark->ring_cap()) : dspark_total_end;
    const int dspark_keep_start = std::max(wpos, dspark_keep_from);
    const int dspark_keep_n = dspark ? std::max(0, (wpos + total) - dspark_keep_start) : 0;
    const bool dspark_in_last = dspark_keep_n > 0 && dspark_keep_start >= wpos + last_woff;
    if (dspark_keep_n > 0 && !dspark_in_last)
        throw std::runtime_error("deepseek41: super-window DSpark tail spans multiple sub-windows");

    uint32_t next_out = 0;
    Ds41CancelGate gate{tp.get(), true};
    try {
        std::vector<uint8_t> img_mask;
        const bool has_img = pf_session.active && build_window_image_mask(pf_session.images, wpos, total, img_mask);
        if (prof.on) prof.begin_chunk(cache_stats(), bank ? bank->host_tier() : nullptr);
        Ds41SuperSubProf sub_prof{};
        auto sub_tick = [&](double &acc, Ds41Prof::Clock::time_point &t0) {
            if (!prof.on) return;
            synchronize();
            const auto now = Ds41Prof::Clock::now();
            acc += Ds41Prof::ms_between(t0, now);
            t0 = now;
        };
        valid = false;
        if (wpos == 0) history.clear();

        // Advance Engram hashes chronologically once across the entire super-window.
        const std::vector<int64_t> hashes = advance_engram_hashes(ids, total, has_img ? img_mask.data() : nullptr);
        std::vector<int64_t> emb_rows;
        if (lo == 0) {
            emb_rows.resize(size_t(total));
            for (int t = 0; t < total; ++t) {
                emb_rows[size_t(t)] = (has_img && img_mask[size_t(t)]) ? -1 : int64_t(ids[t]);
            }
        }

        bool pending_ffn_post = false;
        const size_t h_stride = size_t(hc) * size_t(H);
        const size_t comb_stride = size_t(hc) * size_t(hc);
        const size_t cand_row_bytes = sp.cand_stride > 0 ? size_t(sp.cand_stride) : 0;
        const size_t engram_w_cfg = engram.is_open() ? size_t(cfg.engram_cols) * size_t(cfg.engram_head_dim) : 0;
        int max_sub_nw = 0;
        for (const auto &sub : subs) max_sub_nw = std::max(max_sub_nw, sub.second);
        const size_t need_row_elems = std::max(lo == 0 ? size_t(max_sub_nw) * size_t(H) : size_t(0),
                                               engram_w_cfg > 0 ? size_t(max_sub_nw) * engram_w_cfg : size_t(0));
        float *row_buf[2] = {nullptr, sp.row_pin_alt};
        size_t row_cap_elems = 0;
        if (sp.row_pin_alt && sp.row_ev[0] && sp.row_ev[1] && sp.row_pin_alt_elems > 0 && need_row_elems > 0) {
            row_buf[0] = ensure_pinned_rows(need_row_elems);
            row_cap_elems = std::min(need_row_elems, sp.row_pin_alt_elems);
        }
        enum class RowPrefKind { None, Embed, Engram };
        RowPrefKind row_pref_kind = RowPrefKind::None;
        int row_pref_layer = -1;
        int row_pref_wi = -1;
        int row_pref_slot = 0;
        bool row_ev_used[2] = {false, false};

        bool h2d_slot_used[2] = {false, false};
        int h2d_slot_cur = 0;
        bool d2h_slot_used[2] = {false, false};
        int d2h_slot_cur = 0;
        bool tk_used[2] = {false, false};
        int tk_cur = 0;
        bool in_free_pending = false;
        int d2h_active_wi = -1;
        bool h2d_pending = false;
        int dev_id = 0;
        ds41_check(cudaGetDevice(&dev_id), "querying CUDA device");
        SuperPipeWorker h2d_worker(dev_id), d2h_worker(dev_id), row_worker(dev_id);
        std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, Ds41PipeEventFree> wi0_route_ev;
        {
            cudaEvent_t ev = nullptr;
            ds41_check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "creating wi0 route event");
            wi0_route_ev.reset(ev);
        }
        struct PrefillAdmitGuard {
            HostExpertTier *ht = nullptr;
            ~PrefillAdmitGuard() {
                if (ht) ht->finish_prefill_admit_free(/*abort_unclaimed=*/true);
            }
        } admit_guard{host_tier_enabled_in_bank ? host_tier.get() : nullptr};

        auto wait_row_pref = [&]() {
            if (row_pref_kind != RowPrefKind::None) {
                row_worker.wait();
                row_pref_kind = RowPrefKind::None;
                row_pref_layer = -1;
                row_pref_wi = -1;
            }
        };

        auto kick_embed_pref = [&](int wi_idx, int slot) {
            if (!row_buf[0] || !row_buf[1] || lo != 0 || wi_idx < 0 || wi_idx >= M) return;
            const int target_woff = subs[size_t(wi_idx)].first;
            const int target_nw = subs[size_t(wi_idx)].second;
            if (size_t(target_nw) * size_t(H) > row_cap_elems) return;
            wait_row_pref();
            const bool wait_ev = row_ev_used[slot];
            row_ev_used[slot] = false;
            row_pref_kind = RowPrefKind::Embed;
            row_pref_layer = 0;
            row_pref_wi = wi_idx;
            row_pref_slot = slot;
            row_worker.start([&, target_woff, target_nw, slot, wait_ev] {
                if (wait_ev) ds41_check(cudaEventSynchronize(sp.row_ev[slot].get()), "waiting for embed row slot");
                embedding.gather_f32(emb_rows.data() + size_t(target_woff), size_t(target_nw), row_buf[slot],
                                     reference_quant);
            });
        };

        auto kick_engram_pref = [&](int target_l, int wi_idx, int slot) {
            if (!row_buf[0] || !row_buf[1] || !engram.is_open() || hashes.empty()) return;
            if (target_l < lo || target_l >= hi || wi_idx < 0 || wi_idx >= M) return;
            if (!local[size_t(target_l - lo)].engram_gate) return;
            const int target_woff = subs[size_t(wi_idx)].first;
            const int target_nw = subs[size_t(wi_idx)].second;
            const int target_attn_chunk = std::min(target_nw, pf.attn_chunk);
            const size_t target_eff_q = size_t(std::min(target_nw, target_attn_chunk)) * size_t(heads) * size_t(D);
            const size_t target_eng_elems = size_t(target_nw) * engram_w_cfg;
            if (target_eng_elems > row_cap_elems || target_eng_elems > target_eff_q ||
                size_t(hc + 1) * size_t(H) > target_eff_q) {
                return;
            }
            const int eidx = cfg.engram_index(target_l);
            const int cols = cfg.engram_cols;
            const int64_t *layer_hashes =
                hashes.data() + (size_t(eidx) * size_t(total) + size_t(target_woff)) * size_t(cols);
            wait_row_pref();
            const bool wait_ev = row_ev_used[slot];
            row_ev_used[slot] = false;
            row_pref_kind = RowPrefKind::Engram;
            row_pref_layer = target_l;
            row_pref_wi = wi_idx;
            row_pref_slot = slot;
            row_worker.start([&, layer_hashes, target_nw, cols, slot, wait_ev] {
                if (wait_ev) ds41_check(cudaEventSynchronize(sp.row_ev[slot].get()), "waiting for engram row slot");
                engram.gather_f32(layer_hashes, size_t(target_nw) * size_t(cols), row_buf[slot], reference_quant);
            });
        };

        auto upload_topk_ids = [&](const int *src, int nw, const char *what) {
            const size_t total_elems = size_t(nw) * size_t(cfg.indexer_top_k);
            if (!sp.tk_pin[0] || !sp.tk_pin[1] || !sp.tk_pin_elems || total_elems == 0) {
                ds41_check(cudaMemcpyAsync(pf.topk_ids, src, total_elems * sizeof(int), cudaMemcpyHostToDevice, s()),
                           what);
                return;
            }
            for (size_t off = 0; off < total_elems; off += sp.tk_pin_elems) {
                const size_t chunk_elems = std::min(sp.tk_pin_elems, total_elems - off);
                const int b = tk_cur & 1;
                if (tk_used[b]) ds41_check(cudaEventSynchronize(sp.tk_pin_ev[b].get()), "waiting for pinned topk slot");
                std::memcpy(sp.tk_pin[b], src + off, chunk_elems * sizeof(int));
                ds41_check(cudaMemcpyAsync(pf.topk_ids + off, sp.tk_pin[b], chunk_elems * sizeof(int),
                                           cudaMemcpyHostToDevice, s()), what);
                ds41_check(cudaEventRecord(sp.tk_pin_ev[b].get(), s()), "recording pinned topk slot event");
                tk_used[b] = true;
                ++tk_cur;
            }
        };

        auto run_h2d_job = [&](int wi_idx, bool wait_in_free) {
            cudaStream_t hs = sp.h2d_stream.get();
            if (wait_in_free) {
                ds41_check(cudaStreamWaitEvent(hs, sp.pipe_ev_in_free.get(), 0),
                           "ordering super-window H2D after device staging read");
            }
            const int wo = subs[size_t(wi_idx)].first;
            const int n_tok = subs[size_t(wi_idx)].second;
            const int st_toks = sp.pipe_stripe_toks;
            for (int st = 0; st < n_tok; st += st_toks) {
                const int ns = std::min(st_toks, n_tok - st);
                const size_t sb = size_t(ns) * h_stride * sizeof(__nv_bfloat16);
                const int sidx = h2d_slot_cur & 1;
                if (h2d_slot_used[sidx])
                    ds41_check(cudaEventSynchronize(sp.h2d_ev_s[sidx].get()),
                               "waiting for pinned H2D staging slot");
                std::memcpy(sp.h2d_pin[sidx], sp.h_bf16_host + (size_t(wo) + size_t(st)) * h_stride, sb);
                ds41_check(cudaMemcpyAsync(sp.dev_h_in + size_t(st) * h_stride, sp.h2d_pin[sidx], sb,
                                           cudaMemcpyHostToDevice, hs),
                           "uploading BF16 super-window hidden state stripe");
                ds41_check(cudaEventRecord(sp.h2d_ev_s[sidx].get(), hs), "recording H2D stripe event");
                h2d_slot_used[sidx] = true;
                ++h2d_slot_cur;
            }
            ds41_check(cudaEventRecord(sp.pipe_ev_in_done.get(), hs), "recording super-window BF16 H2D completion");
        };

        auto run_d2h_job = [&](int wi_idx) {
            cudaStream_t ds = sp.d2h_stream.get();
            ds41_check(cudaStreamWaitEvent(ds, sp.pipe_ev_out_ready.get(), 0),
                       "ordering super-window D2H after BF16 convert");
            const int wo = subs[size_t(wi_idx)].first;
            const int n_tok = subs[size_t(wi_idx)].second;
            const int st_toks = sp.pipe_stripe_toks;
            int pending_st = -1;
            int pending_ns = 0;
            int pending_slot = 0;
            for (int st = 0; st < n_tok; st += st_toks) {
                const int ns = std::min(st_toks, n_tok - st);
                const size_t sb = size_t(ns) * h_stride * sizeof(__nv_bfloat16);
                const int sidx = d2h_slot_cur & 1;
                if (d2h_slot_used[sidx])
                    ds41_check(cudaEventSynchronize(sp.d2h_ev_s[sidx].get()),
                               "waiting for pinned D2H staging slot");
                ds41_check(cudaMemcpyAsync(sp.d2h_pin[sidx], sp.dev_h_out + size_t(st) * h_stride, sb,
                                           cudaMemcpyDeviceToHost, ds),
                           "downloading BF16 super-window hidden state stripe");
                ds41_check(cudaEventRecord(sp.d2h_ev_s[sidx].get(), ds), "recording D2H stripe event");
                d2h_slot_used[sidx] = true;
                ++d2h_slot_cur;
                if (pending_st >= 0) {
                    ds41_check(cudaEventSynchronize(sp.d2h_ev_s[pending_slot].get()),
                               "draining D2H stripe to pinned buffer");
                    d2h_slot_used[pending_slot] = false;
                    std::memcpy(sp.h_bf16_host + (size_t(wo) + size_t(pending_st)) * h_stride,
                                sp.d2h_pin[pending_slot], size_t(pending_ns) * h_stride * sizeof(__nv_bfloat16));
                }
                pending_st = st;
                pending_ns = ns;
                pending_slot = sidx;
            }
            if (pending_st >= 0) {
                ds41_check(cudaEventSynchronize(sp.d2h_ev_s[pending_slot].get()),
                           "draining final D2H stripe to pinned buffer");
                d2h_slot_used[pending_slot] = false;
                std::memcpy(sp.h_bf16_host + (size_t(wo) + size_t(pending_st)) * h_stride,
                            sp.d2h_pin[pending_slot], size_t(pending_ns) * h_stride * sizeof(__nv_bfloat16));
            }
        };

        auto kick_h2d = [&](int wi_idx) {
            if (d2h_active_wi == wi_idx) {
                d2h_worker.wait();
                d2h_active_wi = -1;
            }
            const bool wait_free = in_free_pending;
            in_free_pending = false;
            h2d_worker.start([&, wi_idx, wait_free] { run_h2d_job(wi_idx, wait_free); });
            h2d_pending = true;
        };

        auto kick_d2h = [&](int wi_idx) {
            d2h_active_wi = wi_idx;
            d2h_worker.start([&, wi_idx] { run_d2h_job(wi_idx); });
        };

        Ds41CkvF16Cache ckv_f16_cache{sp.ckv_f16, sp.ckv_f16_cap_rows, -1, 0};

        for (int l = lo; l < hi; ++l) {
            gate.check();
            const auto &w = local[l - lo];
            const int local_layer = l - lo;
            const bool layer_banked = !w.float_experts[0].p;
            const bool need_full_h_d2h = (l + 1 < hi) || (hi < cfg.n_layer);
            const bool want_admit_pref =
                layer_banked && host_tier_enabled_in_bank && host_tier && host_tier->has_layer(local_layer) &&
                M >= 2 && host_tier->layer_resident(local_layer) < host_tier->layer_blocks_share(local_layer);
            bool wi0_route_recorded = false;
            bool admit_kicked = false;

            if (sp.pipe_ready && l > lo && !h2d_pending) kick_h2d(0);
            if (l == lo && lo == 0 && M > 0 && row_buf[0] && row_buf[1] &&
                size_t(subs[0].second) * size_t(H) <= row_cap_elems) {
                kick_embed_pref(0, 0);
            }

            std::vector<const __half *> layer_oa_dq;
            Ds41AttnLayerCache attn_layer_cache{};
            if (sp.layer_dq && M >= 2) {
                Ds41Prof::Clock::time_point t_dq = prof.on ? Ds41Prof::Clock::now() : Ds41Prof::Clock::time_point{};
                size_t dq_off = 0;
                auto alloc_layer_dq = [&](size_t elems) -> __half * {
                    const size_t aligned = (elems + 127u) & ~size_t(127u);
                    if (dq_off + aligned <= sp.layer_dq_halfs) {
                        __half *out = sp.layer_dq + dq_off;
                        dq_off += aligned;
                        return out;
                    }
                    return nullptr;
                };
                if (w.ob.mat.fmt) {
                    if (__half *p = alloc_layer_dq(size_t(w.ob.mat.rows) * size_t(w.ob.mat.cols))) {
                        w.ob.mat.fmt->dequant_h(w.ob.mat, p, s());
                        attn_layer_cache.ob_dq = p;
                    }
                }
                if (cfg.o_groups == 1) {
                    if (w.oa.mat.fmt) {
                        if (__half *p = alloc_layer_dq(size_t(w.oa.mat.rows) * size_t(w.oa.mat.cols))) {
                            w.oa.mat.fmt->dequant_h(w.oa.mat, p, s());
                            layer_oa_dq.push_back(p);
                            attn_layer_cache.oa_dq = layer_oa_dq.data();
                        }
                    }
                } else if (!w.oa.groups.empty()) {
                    const int gw = cfg.n_heads * D / cfg.o_groups, gr = cfg.o_lora_rank;
                    bool unif = int(w.oa.groups.size()) == cfg.o_groups;
                    for (int g = 0; unif && g < cfg.o_groups; ++g) {
                        const Mat &gm = w.oa.groups[size_t(g)];
                        if (!gm.fmt || gm.rows != gr || gm.cols != gw) unif = false;
                    }
                    const size_t g_elems = size_t(gr) * size_t(gw);
                    __half *contig = unif ? alloc_layer_dq(size_t(cfg.o_groups) * g_elems) : nullptr;
                    if (contig) {
                        layer_oa_dq.assign(size_t(cfg.o_groups), nullptr);
                        for (int g = 0; g < cfg.o_groups; ++g) {
                            __half *p = contig + size_t(g) * g_elems;
                            w.oa.groups[size_t(g)].fmt->dequant_h(w.oa.groups[size_t(g)], p, s());
                            layer_oa_dq[size_t(g)] = p;
                        }
                        attn_layer_cache.oa_dq = layer_oa_dq.data();
                        attn_layer_cache.oa_dq_contiguous = true;
                    }
                }
                if (w.qb.mat.fmt) {
                    if (__half *p = alloc_layer_dq(size_t(w.qb.mat.rows) * size_t(w.qb.mat.cols))) {
                        w.qb.mat.fmt->dequant_h(w.qb.mat, p, s());
                        attn_layer_cache.qb_dq = p;
                    }
                }
                if (w.qa.mat.fmt) {
                    if (__half *p = alloc_layer_dq(size_t(w.qa.mat.rows) * size_t(w.qa.mat.cols))) {
                        w.qa.mat.fmt->dequant_h(w.qa.mat, p, s());
                        attn_layer_cache.qa_dq = p;
                    }
                }
                if (w.kv.mat.fmt) {
                    if (__half *p = alloc_layer_dq(size_t(w.kv.mat.rows) * size_t(w.kv.mat.cols))) {
                        w.kv.mat.fmt->dequant_h(w.kv.mat, p, s());
                        attn_layer_cache.kv_dq = p;
                    }
                }
                sub_tick(sub_prof.attn_dq_ms, t_dq);
            }

            for (int wi = 0; wi < M; ++wi) {
                gate.check();
                const int woff = subs[size_t(wi)].first;
                const int nw = subs[size_t(wi)].second;
                const int sub_wpos = wpos + woff;
                const int sub_attn_chunk = std::min(nw, pf.attn_chunk);
                const size_t big_in_elems =
                    (size_t(nw) * size_t(K) >= size_t(kDs41BatchAssign)) ? size_t(pf.batch_cap) * H : 0;
                Ds41Prof::Clock::time_point t_wi = prof.on ? Ds41Prof::Clock::now() : Ds41Prof::Clock::time_point{};

                if (l == lo) {
                    if (lo == 0) {
                        const size_t emb_elems = size_t(nw) * H;
                        if (row_pref_kind == RowPrefKind::Embed && row_pref_wi == wi) {
                            const int b = row_pref_slot;
                            wait_row_pref();
                            ds41_check(cudaMemcpyAsync(pf.y, row_buf[b], emb_elems * sizeof(float),
                                                       cudaMemcpyHostToDevice, s()),
                                       "uploading super-window embeddings");
                            ds41_check(cudaEventRecord(sp.row_ev[b].get(), s()), "recording super-window row slot event");
                            row_ev_used[b] = true;
                            if (b == 0) {
                                ds41_check(cudaEventRecord(rows_done.get(), s()), "recording super-window embedding upload");
                            }
                            if (wi + 1 < M) {
                                kick_embed_pref(wi + 1, 1 - b);
                            } else if (l + 1 < hi && local[size_t(l + 1 - lo)].engram_gate) {
                                kick_engram_pref(l + 1, 0, 1 - b);
                            }
                        } else {
                            wait_row_pref();
                            float *emb_buf = ensure_pinned_rows(emb_elems);
                            embedding.gather_f32(emb_rows.data() + size_t(woff), size_t(nw), emb_buf, reference_quant);
                            ds41_check(cudaMemcpyAsync(pf.y, emb_buf, emb_elems * sizeof(float),
                                                       cudaMemcpyHostToDevice, s()),
                                       "uploading super-window embeddings");
                            ds41_check(cudaEventRecord(rows_done.get(), s()), "recording super-window embedding upload");
                        }
                        if (has_img) inject_window_image_embeddings(pf_session.images, sub_wpos, nw, pf.y);
                        ds41_broadcast_embed(pf.y, pf.h, hc, H, nw, s());
                        ds41_init_pre(pf.pre, hc, nw, s());
                        lap(Ds41Prof::embed);
                    } else {
                        if (wi == 0) gate.follow();
                        relay_buffers(incoming, false, sub_wpos, nw, pf.h, pf.pre, pf.topk_counts, pf.topk_ids,
                                      pf.cand, pf.cand_stride);
                        synchronize_blocking("waiting for incoming super-window peer relay");
                        lap(Ds41Prof::relay_wait);
                        if (incoming.topk) {
                            if (sp.topk_in_vram && sp.dev_tk_counts && sp.dev_tk_ids) {
                                ds41_check(cudaMemcpyAsync(sp.dev_tk_counts + size_t(woff), pf.topk_counts,
                                                           size_t(nw) * sizeof(int), cudaMemcpyDeviceToDevice, s()),
                                           "saving incoming super-window topk counts in VRAM");
                                ds41_check(cudaMemcpyAsync(sp.dev_tk_ids + size_t(woff) * size_t(cfg.indexer_top_k),
                                                           pf.topk_ids,
                                                           size_t(nw) * size_t(cfg.indexer_top_k) * sizeof(int),
                                                           cudaMemcpyDeviceToDevice, s()),
                                           "saving incoming super-window topk ids in VRAM");
                            } else if (sp.tk_counts_host && sp.tk_ids_host) {
                                ds41_check(cudaMemcpyAsync(sp.tk_counts_host + size_t(woff), pf.topk_counts,
                                                           size_t(nw) * sizeof(int), cudaMemcpyDeviceToHost, s()),
                                           "saving incoming super-window topk counts");
                                ds41_check(cudaMemcpyAsync(sp.tk_ids_host + size_t(woff) * size_t(cfg.indexer_top_k),
                                                           pf.topk_ids,
                                                           size_t(nw) * size_t(cfg.indexer_top_k) * sizeof(int),
                                                           cudaMemcpyDeviceToHost, s()),
                                           "saving incoming super-window topk ids");
                            }
                        }
                        if (incoming.candidates && cand_row_bytes > 0) {
                            if (sp.cand_in_vram && sp.dev_cand_bits) {
                                ds41_pack_cand_bits(pf.cand, sp.dev_cand_bits + size_t(woff) * size_t(sp.cand_bits_stride),
                                                    nw, int(cand_row_bytes), sp.cand_bits_stride, s());
                            } else if (sp.cand_host) {
                                ds41_check(cudaMemcpyAsync(sp.cand_host + size_t(woff) * cand_row_bytes, pf.cand,
                                                           size_t(nw) * cand_row_bytes, cudaMemcpyDeviceToHost, s()),
                                           "saving incoming super-window candidates");
                            }
                        }
                    }
                } else {
                    if (sp.h_in_vram) {
                        if (pending_ffn_post) {
                            ds41_hc_post_from_bf16(sp.whole_y + size_t(woff) * H,
                                                   sp.dev_h_bf16 + size_t(woff) * h_stride,
                                                   sp.dev_post + size_t(woff) * size_t(hc),
                                                   sp.dev_comb + size_t(woff) * comb_stride,
                                                   pf.h, hc, H, nw, s());
                        } else {
                            ds41_bf16_to_f32(sp.dev_h_bf16 + size_t(woff) * h_stride, pf.h,
                                             size_t(nw) * h_stride, s());
                        }
                        ds41_check(cudaMemcpyAsync(pf.pre, sp.dev_pre + size_t(woff) * size_t(hc),
                                                   size_t(nw) * size_t(hc) * sizeof(float),
                                                   cudaMemcpyDeviceToDevice, s()),
                                   "loading VRAM super-window pre scales");
                    } else {
                        if (sp.pipe_ready) {
                            if (h2d_pending) {
                                h2d_worker.wait();
                                h2d_pending = false;
                            }
                            ds41_check(cudaStreamWaitEvent(s(), sp.pipe_ev_in_done.get(), 0),
                                       "waiting for pipelined BF16 super-window H2D");
                            ds41_bf16_to_f32(sp.dev_h_in, pf.h, size_t(nw) * h_stride, s());
                            ds41_check(cudaEventRecord(sp.pipe_ev_in_free.get(), s()),
                                       "recording super-window BF16 H2D device buffer free");
                            in_free_pending = true;
                            if (wi + 1 < M) kick_h2d(wi + 1);
                        } else {
                            ds41_check(cudaMemcpyAsync(pf.h, sp.h_host + size_t(woff) * h_stride,
                                                       size_t(nw) * h_stride * sizeof(float),
                                                       cudaMemcpyHostToDevice, s()),
                                       "uploading super-window hidden state");
                        }
                        ds41_check(cudaMemcpyAsync(pf.pre, sp.pre_host + size_t(woff) * size_t(hc),
                                                   size_t(nw) * size_t(hc) * sizeof(float),
                                                   cudaMemcpyHostToDevice, s()),
                                   "uploading super-window pre scales");
                        if (pending_ffn_post) {
                            ds41_check(cudaMemcpyAsync(pf.post, sp.post_host + size_t(woff) * size_t(hc),
                                                       size_t(nw) * size_t(hc) * sizeof(float),
                                                       cudaMemcpyHostToDevice, s()),
                                       "uploading super-window post scales");
                            ds41_check(cudaMemcpyAsync(pf.comb, sp.comb_host + size_t(woff) * comb_stride,
                                                       size_t(nw) * comb_stride * sizeof(float),
                                                       cudaMemcpyHostToDevice, s()),
                                       "uploading super-window mHC comb");
                            hc_post_window(sp.whole_y + size_t(woff) * H, pf.h, pf.post, pf.comb, nw);
                        }
                    }
                    if (!cfg.is_topk_source(l) && cfg.topk_src_of[l] >= 0) {
                        if (!(sp.topk_in_vram && sp.dev_tk_counts && sp.dev_tk_ids) &&
                            sp.tk_counts_host && sp.tk_ids_host) {
                            ds41_check(cudaMemcpyAsync(pf.topk_counts, sp.tk_counts_host + size_t(woff),
                                                       size_t(nw) * sizeof(int), cudaMemcpyHostToDevice, s()),
                                       "uploading super-window topk counts");
                            upload_topk_ids(sp.tk_ids_host + size_t(woff) * size_t(cfg.indexer_top_k), nw,
                                            "uploading super-window topk ids");
                        }
                    }
                    if (cfg.is_topk_source(l) && cfg.candidate_source_layer >= 0 &&
                        l > cfg.candidate_source_layer && cand_row_bytes > 0) {
                        if (sp.cand_in_vram && sp.dev_cand_bits) {
                            ds41_unpack_cand_bits(sp.dev_cand_bits + size_t(woff) * size_t(sp.cand_bits_stride), pf.cand,
                                                  nw, sp.cand_bits_stride, int(cand_row_bytes), s());
                        } else if (sp.cand_host) {
                            ds41_check(cudaMemcpyAsync(pf.cand, sp.cand_host + size_t(woff) * cand_row_bytes,
                                                       size_t(nw) * cand_row_bytes, cudaMemcpyHostToDevice, s()),
                                       "uploading super-window candidates");
                        }
                    }
                    sub_tick(sub_prof.super_h2d_ms, t_wi);
                }

                if (wi + 1 == M && dspark_in_last)
                    dspark->capture_tap(l, pf.h, nullptr, dspark_keep_start - sub_wpos, dspark_keep_n);

                {
                    ScopedInputHalf big_in(input_half, input_half_elems, pf.batch_xh, big_in_elems);
                    if (w.engram_gate) {
                        const int cols = cfg.engram_cols;
                        const size_t engram_w = size_t(cols) * size_t(cfg.engram_head_dim);
                        const int eidx = cfg.engram_index(l);
                        // hashes has shape [n_engram_layers, total, cols]
                        const int64_t *layer_hashes =
                            hashes.data() + (size_t(eidx) * size_t(total) + size_t(woff)) * size_t(cols);
                        uint8_t *d_engram_skip = nullptr;
                        if (has_img && engram.is_open()) {
                            d_engram_skip = ensure_engram_skip(size_t(nw));
                            ds41_check(cudaMemcpyAsync(d_engram_skip, img_mask.data() + size_t(woff), size_t(nw),
                                                       cudaMemcpyHostToDevice, s()),
                                       "uploading super-window Engram image skip mask");
                        }
                        const bool pre_dq = dequant_once(w.engram.mat);
                        const size_t eff_q = size_t(std::min(nw, sub_attn_chunk)) * heads * D;
                        if (size_t(nw) * engram_w <= eff_q && size_t(hc + 1) * H <= eff_q) {
                            const size_t eng_elems = size_t(nw) * engram_w;
                            if (row_pref_kind == RowPrefKind::Engram && row_pref_layer == l && row_pref_wi == wi) {
                                const int b = row_pref_slot;
                                wait_row_pref();
                                ds41_check(cudaMemcpyAsync(pf.q, row_buf[b], eng_elems * sizeof(float),
                                                           cudaMemcpyHostToDevice, s()),
                                           "uploading super-window Engram rows");
                                ds41_check(cudaEventRecord(sp.row_ev[b].get(), s()),
                                           "recording super-window Engram slot event");
                                row_ev_used[b] = true;
                                if (b == 0) {
                                    ds41_check(cudaEventRecord(rows_done.get(), s()),
                                               "recording super-window Engram upload");
                                }
                                if (wi + 1 < M) kick_engram_pref(l, wi + 1, 1 - b);
                            } else if (row_buf[0] && row_buf[1] && eng_elems <= row_cap_elems) {
                                wait_row_pref();
                                if (row_ev_used[0]) {
                                    ds41_check(cudaEventSynchronize(sp.row_ev[0].get()),
                                               "waiting for super-window Engram slot");
                                    row_ev_used[0] = false;
                                }
                                engram.gather_f32(layer_hashes, size_t(nw) * size_t(cols), row_buf[0], reference_quant);
                                ds41_check(cudaMemcpyAsync(pf.q, row_buf[0], eng_elems * sizeof(float),
                                                           cudaMemcpyHostToDevice, s()),
                                           "uploading super-window Engram rows");
                                ds41_check(cudaEventRecord(sp.row_ev[0].get(), s()),
                                           "recording super-window Engram slot event");
                                row_ev_used[0] = true;
                                ds41_check(cudaEventRecord(rows_done.get(), s()), "recording super-window Engram upload");
                                if (wi + 1 < M) kick_engram_pref(l, wi + 1, 1);
                            } else {
                                wait_row_pref();
                                float *eng_buf = ensure_pinned_rows(eng_elems);
                                engram.gather_f32(layer_hashes, size_t(nw) * size_t(cols), eng_buf, reference_quant);
                                ds41_check(cudaMemcpyAsync(pf.q, eng_buf, eng_elems * sizeof(float),
                                                           cudaMemcpyHostToDevice, s()),
                                           "uploading super-window Engram rows");
                                ds41_check(cudaEventRecord(rows_done.get(), s()), "recording super-window Engram upload");
                            }
                            const int eng_step = int(std::min<size_t>(size_t(nw), eff_q / (size_t(hc + 1) * H)));
                            for (int d = 0; d < nw; d += eng_step) {
                                const int nd = std::min(eng_step, nw - d);
                                project_with_dequant(w.engram.mat, pf.q + size_t(d) * engram_w, pf.attended, nd, pre_dq);
                                ds41_engram_apply(pf.h + size_t(d) * h_stride, pf.attended, w.engram_gate, hc, H,
                                                  cfg.rms_eps, nd, s(), d_engram_skip ? d_engram_skip + d : nullptr);
                            }
                        } else {
                            wait_row_pref();
                            for (int d = 0; d < nw; d += chunk) {
                                const int nd = std::min(chunk, nw - d), count = nd * cols;
                                const size_t elems = size_t(count) * size_t(cfg.engram_head_dim);
                                float *eng_buf = ensure_pinned_rows(elems);
                                engram.gather_f32(layer_hashes + size_t(d) * size_t(cols), count, eng_buf, reference_quant);
                                ds41_check(cudaMemcpyAsync(engram_input, eng_buf, elems * sizeof(float),
                                                           cudaMemcpyHostToDevice, s()),
                                           "uploading super-window Engram rows");
                                ds41_check(cudaEventRecord(rows_done.get(), s()), "recording super-window Engram upload");
                                project_with_dequant(w.engram.mat, engram_input, engram_output, nd, pre_dq);
                                ds41_engram_apply(pf.h + size_t(d) * h_stride, engram_output, w.engram_gate, hc, H,
                                                  cfg.rms_eps, nd, s(), d_engram_skip ? d_engram_skip + d : nullptr);
                            }
                        }
                        lap(Ds41Prof::embed);
                        sub_tick(sub_prof.engram_ms, t_wi);
                    } else if (prof.on) {
                        t_wi = Ds41Prof::Clock::now();
                    }
                    if (sp.topk_in_vram && sp.dev_tk_counts && sp.dev_tk_ids && cfg.kv_src_of[size_t(l)] >= 0) {
                        attn_layer_cache.topk_counts = sp.dev_tk_counts + size_t(woff);
                        attn_layer_cache.topk_ids = sp.dev_tk_ids + size_t(woff) * size_t(cfg.indexer_top_k);
                    }
                    run_prefill_attn_sublayer(*this, w, l, local_layer, sub_wpos, nw, sub_attn_chunk, pf,
                                              prof.on ? &sub_prof : nullptr,
                                              ckv_f16_cache.buf ? &ckv_f16_cache : nullptr,
                                              &attn_layer_cache);
                    if (prof.on) t_wi = Ds41Prof::Clock::now();
                }

                if (cfg.is_topk_source(l)) {
                    if (!(sp.topk_in_vram && sp.dev_tk_counts && sp.dev_tk_ids) &&
                        sp.tk_counts_host && sp.tk_ids_host) {
                        ds41_check(cudaMemcpyAsync(sp.tk_counts_host + size_t(woff), pf.topk_counts,
                                                   size_t(nw) * sizeof(int), cudaMemcpyDeviceToHost, s()),
                                   "saving super-window topk counts");
                        ds41_check(cudaMemcpyAsync(sp.tk_ids_host + size_t(woff) * size_t(cfg.indexer_top_k), pf.topk_ids,
                                                   size_t(nw) * size_t(cfg.indexer_top_k) * sizeof(int),
                                                   cudaMemcpyDeviceToHost, s()),
                                   "saving super-window topk ids");
                    }
                }
                if (l == cfg.candidate_source_layer && cand_row_bytes > 0) {
                    if (sp.cand_in_vram && sp.dev_cand_bits) {
                        ds41_pack_cand_bits(pf.cand, sp.dev_cand_bits + size_t(woff) * size_t(sp.cand_bits_stride), nw,
                                            int(cand_row_bytes), sp.cand_bits_stride, s());
                    } else if (sp.cand_host) {
                        ds41_check(cudaMemcpyAsync(sp.cand_host + size_t(woff) * cand_row_bytes, pf.cand,
                                                   size_t(nw) * cand_row_bytes, cudaMemcpyDeviceToHost, s()),
                                   "saving super-window candidates");
                    }
                }

                if (!layer_banked) {
                    run_prefill_float_moe_sublayer(*this, w, l, sub_wpos, nw, pf);
                    if (need_full_h_d2h) {
                        if (sp.h_in_vram) {
                            ds41_f32_to_bf16(pf.h, sp.dev_h_bf16 + size_t(woff) * h_stride,
                                             size_t(nw) * h_stride, s());
                            ds41_check(cudaMemcpyAsync(sp.dev_pre + size_t(woff) * size_t(hc), pf.pre,
                                                       size_t(nw) * size_t(hc) * sizeof(float),
                                                       cudaMemcpyDeviceToDevice, s()),
                                       "saving super-window pre scales in VRAM");
                        } else {
                            if (sp.pipe_ready) {
                                if (d2h_active_wi >= 0) {
                                    d2h_worker.wait();
                                    d2h_active_wi = -1;
                                }
                                ds41_f32_to_bf16(pf.h, sp.dev_h_out, size_t(nw) * h_stride, s());
                                ds41_check(cudaEventRecord(sp.pipe_ev_out_ready.get(), s()),
                                           "recording dense super-window BF16 D2H ready");
                                kick_d2h(wi);
                                if (wi + 1 == M && l + 1 < hi) kick_h2d(0);
                            } else {
                                ds41_check(cudaMemcpyAsync(sp.h_host + size_t(woff) * h_stride, pf.h,
                                                           size_t(nw) * h_stride * sizeof(float),
                                                           cudaMemcpyDeviceToHost, s()),
                                           "saving super-window hidden state");
                            }
                            ds41_check(cudaMemcpyAsync(sp.pre_host + size_t(woff) * size_t(hc), pf.pre,
                                                       size_t(nw) * size_t(hc) * sizeof(float),
                                                       cudaMemcpyDeviceToHost, s()),
                                       "saving super-window pre scales");
                        }
                    } else if (do_sample && wi + 1 == M) {
                        if (sp.h_in_vram) {
                            ds41_f32_to_bf16(pf.h + size_t(nw - 1) * h_stride,
                                             sp.dev_h_bf16 + size_t(total - 1) * h_stride, h_stride, s());
                            ds41_check(cudaMemcpyAsync(sp.dev_pre + size_t(total - 1) * size_t(hc),
                                                       pf.pre + size_t(nw - 1) * size_t(hc),
                                                       size_t(hc) * sizeof(float), cudaMemcpyDeviceToDevice, s()),
                                       "saving final token pre scales in VRAM");
                        } else {
                            if (sp.h_bf16) {
                                if (sp.pipe_ready && d2h_active_wi >= 0) {
                                    d2h_worker.wait();
                                    d2h_active_wi = -1;
                                }
                                ds41_f32_to_bf16(pf.h + size_t(nw - 1) * h_stride, sp.dev_h_out, h_stride, s());
                                ds41_check(cudaMemcpyAsync(sp.h_bf16_host + size_t(total - 1) * h_stride, sp.dev_h_out,
                                                           h_stride * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, s()),
                                           "saving final token BF16 hidden state");
                            } else {
                                ds41_check(cudaMemcpyAsync(sp.h_host + size_t(total - 1) * h_stride,
                                                           pf.h + size_t(nw - 1) * h_stride, h_stride * sizeof(float),
                                                           cudaMemcpyDeviceToHost, s()),
                                           "saving final token hidden state");
                            }
                            ds41_check(cudaMemcpyAsync(sp.pre_host + size_t(total - 1) * size_t(hc),
                                                       pf.pre + size_t(nw - 1) * size_t(hc), size_t(hc) * sizeof(float),
                                                       cudaMemcpyDeviceToHost, s()),
                                       "saving final token pre scales");
                        }
                    }
                } else {
                    __half *ffn_xh = sp.whole_xh + size_t(woff) * size_t(H);
                    prepare_into(w.ffn, pf.h, pf.pre, pf.y, pf.mix, pf.post, pf.comb, nw, false, ffn_xh, pf.h_ss);
                    project_with_half_in(w.router.mat, pf.y, ffn_xh, pf.route_scores, nw);
                    moe_common::route_sqrt_softplus(pf.route_scores, w.router_bias, pf.ids,
                                                    sp.whole_weights + size_t(woff) * size_t(K), E, K,
                                                    cfg.expert_weights_norm, cfg.expert_weights_scale, s(), nw);
                    ds41_check(cudaMemcpyAsync(sp.pinned_ids + size_t(woff) * size_t(K), pf.ids,
                                               size_t(nw) * size_t(K) * sizeof(int), cudaMemcpyDeviceToHost, s()),
                               "reading super-window routed experts");
                    if (wi == 0 && want_admit_pref) {
                        ds41_check(cudaEventRecord(wi0_route_ev.get(), s()), "recording wi0 routed experts event");
                        wi0_route_recorded = true;
                    }
                    if (wi + 1 == M)
                        ds41_check(cudaEventRecord(route_ev.get(), s()), "recording super-window router event");
                    if (need_full_h_d2h) {
                        if (sp.h_in_vram) {
                            ds41_f32_to_bf16(pf.h, sp.dev_h_bf16 + size_t(woff) * h_stride,
                                             size_t(nw) * h_stride, s());
                            ds41_check(cudaMemcpyAsync(sp.dev_pre + size_t(woff) * size_t(hc), pf.pre,
                                                       size_t(nw) * size_t(hc) * sizeof(float),
                                                       cudaMemcpyDeviceToDevice, s()),
                                       "saving super-window pre scales in VRAM");
                            ds41_check(cudaMemcpyAsync(sp.dev_post + size_t(woff) * size_t(hc), pf.post,
                                                       size_t(nw) * size_t(hc) * sizeof(float),
                                                       cudaMemcpyDeviceToDevice, s()),
                                       "saving super-window post scales in VRAM");
                            ds41_check(cudaMemcpyAsync(sp.dev_comb + size_t(woff) * comb_stride, pf.comb,
                                                       size_t(nw) * comb_stride * sizeof(float),
                                                       cudaMemcpyDeviceToDevice, s()),
                                       "saving super-window mHC comb in VRAM");
                        } else {
                            if (sp.pipe_ready) {
                                if (d2h_active_wi >= 0) {
                                    d2h_worker.wait();
                                    d2h_active_wi = -1;
                                }
                                ds41_f32_to_bf16(pf.h, sp.dev_h_out, size_t(nw) * h_stride, s());
                                ds41_check(cudaEventRecord(sp.pipe_ev_out_ready.get(), s()),
                                           "recording banked super-window BF16 D2H ready");
                                kick_d2h(wi);
                                if (wi + 1 == M && l + 1 < hi) kick_h2d(0);
                            } else {
                                ds41_check(cudaMemcpyAsync(sp.h_host + size_t(woff) * h_stride, pf.h,
                                                           size_t(nw) * h_stride * sizeof(float),
                                                           cudaMemcpyDeviceToHost, s()),
                                           "saving super-window hidden state");
                            }
                            ds41_check(cudaMemcpyAsync(sp.pre_host + size_t(woff) * size_t(hc), pf.pre,
                                                       size_t(nw) * size_t(hc) * sizeof(float),
                                                       cudaMemcpyDeviceToHost, s()),
                                       "saving super-window pre scales");
                            ds41_check(cudaMemcpyAsync(sp.post_host + size_t(woff) * size_t(hc), pf.post,
                                                       size_t(nw) * size_t(hc) * sizeof(float),
                                                       cudaMemcpyDeviceToHost, s()),
                                       "saving super-window post scales");
                            ds41_check(cudaMemcpyAsync(sp.comb_host + size_t(woff) * comb_stride, pf.comb,
                                                       size_t(nw) * comb_stride * sizeof(float),
                                                       cudaMemcpyDeviceToHost, s()),
                                       "saving super-window mHC comb");
                        }
                    } else if (do_sample && wi + 1 == M) {
                        if (sp.h_in_vram) {
                            ds41_f32_to_bf16(pf.h + size_t(nw - 1) * h_stride,
                                             sp.dev_h_bf16 + size_t(total - 1) * h_stride, h_stride, s());
                            ds41_check(cudaMemcpyAsync(sp.dev_pre + size_t(total - 1) * size_t(hc),
                                                       pf.pre + size_t(nw - 1) * size_t(hc),
                                                       size_t(hc) * sizeof(float), cudaMemcpyDeviceToDevice, s()),
                                       "saving final token pre scales in VRAM");
                            ds41_check(cudaMemcpyAsync(sp.dev_post + size_t(total - 1) * size_t(hc),
                                                       pf.post + size_t(nw - 1) * size_t(hc),
                                                       size_t(hc) * sizeof(float), cudaMemcpyDeviceToDevice, s()),
                                       "saving final token post scales in VRAM");
                            ds41_check(cudaMemcpyAsync(sp.dev_comb + size_t(total - 1) * comb_stride,
                                                       pf.comb + size_t(nw - 1) * comb_stride,
                                                       comb_stride * sizeof(float), cudaMemcpyDeviceToDevice, s()),
                                       "saving final token mHC comb in VRAM");
                        } else {
                            if (sp.h_bf16) {
                                if (sp.pipe_ready && d2h_active_wi >= 0) {
                                    d2h_worker.wait();
                                    d2h_active_wi = -1;
                                }
                                ds41_f32_to_bf16(pf.h + size_t(nw - 1) * h_stride, sp.dev_h_out, h_stride, s());
                                ds41_check(cudaMemcpyAsync(sp.h_bf16_host + size_t(total - 1) * h_stride, sp.dev_h_out,
                                                           h_stride * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, s()),
                                           "saving final token BF16 hidden state");
                            } else {
                                ds41_check(cudaMemcpyAsync(sp.h_host + size_t(total - 1) * h_stride,
                                                           pf.h + size_t(nw - 1) * h_stride, h_stride * sizeof(float),
                                                           cudaMemcpyDeviceToHost, s()),
                                           "saving final token hidden state");
                            }
                            ds41_check(cudaMemcpyAsync(sp.pre_host + size_t(total - 1) * size_t(hc),
                                                       pf.pre + size_t(nw - 1) * size_t(hc), size_t(hc) * sizeof(float),
                                                       cudaMemcpyDeviceToHost, s()),
                                       "saving final token pre scales");
                            ds41_check(cudaMemcpyAsync(sp.post_host + size_t(total - 1) * size_t(hc),
                                                       pf.post + size_t(nw - 1) * size_t(hc), size_t(hc) * sizeof(float),
                                                       cudaMemcpyDeviceToHost, s()),
                                       "saving final token post scales");
                            ds41_check(cudaMemcpyAsync(sp.comb_host + size_t(total - 1) * comb_stride,
                                                       pf.comb + size_t(nw - 1) * comb_stride, comb_stride * sizeof(float),
                                                       cudaMemcpyDeviceToHost, s()),
                                       "saving final token mHC comb");
                        }
                    }
                    sub_tick(sub_prof.super_d2h_ms, t_wi);
                }
                if (wi0_route_recorded && !admit_kicked &&
                    (wi >= 2 || (wi == 1 && cudaEventQuery(wi0_route_ev.get()) == cudaSuccess))) {
                    if (wi >= 2) {
                        ds41_check(cudaEventSynchronize(wi0_route_ev.get()), "waiting for wi0 routed experts");
                    }
                    std::vector<int> counts(size_t(E), 0);
                    const size_t n0_asg = size_t(subs[0].second) * size_t(K);
                    for (size_t a = 0; a < n0_asg; ++a) {
                        const int eid = sp.pinned_ids[a];
                        if (eid >= 0 && eid < E) ++counts[size_t(eid)];
                    }
                    std::vector<std::pair<int, int>> miss;
                    miss.reserve(size_t(E));
                    for (int eid = 0; eid < E; ++eid) {
                        if (counts[size_t(eid)] > 0 && !bank->resident(local_layer, eid) &&
                            host_tier->peek(local_layer, eid) < 0) {
                            miss.emplace_back(counts[size_t(eid)], eid);
                        }
                    }
                    if (!miss.empty()) {
                        std::sort(miss.begin(), miss.end(), [](const auto &a, const auto &b) {
                            return a.first != b.first ? (a.first > b.first) : (a.second < b.second);
                        });
                        std::vector<int> miss_ids;
                        miss_ids.reserve(miss.size());
                        for (const auto &p : miss) miss_ids.push_back(p.second);
                        admit_kicked = host_tier->start_prefill_admit_free(local_layer, miss_ids);
                    } else {
                        admit_kicked = true;  // nothing missing in wi0; skip re-checking on remaining wi
                    }
                }
            }

            if (layer_banked) {
                Ds41Prof::Clock::time_point t_sh = prof.on ? Ds41Prof::Clock::now() : Ds41Prof::Clock::time_point{};
                if (cfg.n_expert_shared) {
                    run_prefill_shared_expert_whole(*this, w, l, total, sp.whole_xh, sp.whole_y, pf);
                } else if (!sp.use_down_b) {
                    ds41_check(cudaMemsetAsync(sp.whole_y, 0, size_t(total) * H * sizeof(float), s()),
                               "clearing super-window MoE accumulator");
                }
                sub_tick(sub_prof.shared_exp_ms, t_sh);
            }
            if (admit_kicked) host_tier->finish_prefill_admit_free(/*abort_unclaimed=*/false);
            if (layer_banked) {
                if (row_pref_kind == RowPrefKind::None && l + 1 < hi && local[size_t(l + 1 - lo)].engram_gate) {
                    const int slot = (row_ev_used[0] && !row_ev_used[1]) ? 1 : 0;
                    kick_engram_pref(l + 1, 0, slot);
                }
                Ds41Prof::Clock::time_point t_moe = prof.on ? Ds41Prof::Clock::now() : Ds41Prof::Clock::time_point{};
                bool unused_xh_pending = false;
                run_prefill_routed_moe_lots(*this, l, local_layer, wpos, total, cached,
                                            /*allow_cpu_lane=*/false, sp.pinned_ids, sp.whole_xh,
                                            sp.use_down_b ? sp.whole_down_b : nullptr, sp.whole_y, sp.whole_weights,
                                            pf, borrow, gate, unused_xh_pending);
                sub_tick(sub_prof.routed_moe_ms, t_moe);
                pending_ffn_post = true;
            } else {
                if (row_pref_kind == RowPrefKind::None && l + 1 < hi && local[size_t(l + 1 - lo)].engram_gate) {
                    const int slot = (row_ev_used[0] && !row_ev_used[1]) ? 1 : 0;
                    kick_engram_pref(l + 1, 0, slot);
                }
                pending_ffn_post = false;
            }
            lap(Ds41Prof::expert);
            if ((!tp || tp->rank() == 0) && prefill_observer) {
                const uint32_t layer_done =
                    uint32_t(wpos) + uint32_t(uint64_t(total) * uint64_t(l - lo + 1) / uint64_t(cfg.n_layer));
                prefill_completed(s(), layer_done, full_total, cached);
            }
        }

        wait_row_pref();
        if (d2h_active_wi >= 0) {
            d2h_worker.wait();
            d2h_active_wi = -1;
        }
        if (h2d_pending) {
            h2d_worker.wait();
            h2d_pending = false;
        }

        gate.commit();
        if (pf.cpu_out_pending) {
            ds41_check(cudaEventSynchronize(pf.cpu_out_ev), "draining CPU prefill output upload");
            pf.cpu_out_pending = false;
        }
        if (cpu_exec) cpu_exec->park();

        if (hi < cfg.n_layer) {
            for (int wi = 0; wi < M; ++wi) {
                const int woff = subs[size_t(wi)].first;
                const int nw = subs[size_t(wi)].second;
                const int sub_wpos = wpos + woff;
                if (sp.h_in_vram) {
                    if (pending_ffn_post) {
                        ds41_hc_post_from_bf16(sp.whole_y + size_t(woff) * H,
                                               sp.dev_h_bf16 + size_t(woff) * h_stride,
                                               sp.dev_post + size_t(woff) * size_t(hc),
                                               sp.dev_comb + size_t(woff) * comb_stride,
                                               pf.h, hc, H, nw, s());
                    } else {
                        ds41_bf16_to_f32(sp.dev_h_bf16 + size_t(woff) * h_stride, pf.h, size_t(nw) * h_stride, s());
                    }
                    ds41_check(cudaMemcpyAsync(pf.pre, sp.dev_pre + size_t(woff) * size_t(hc),
                                               size_t(nw) * size_t(hc) * sizeof(float), cudaMemcpyDeviceToDevice, s()),
                               "loading outgoing VRAM super-window pre scales");
                } else {
                    if (sp.h_bf16) {
                        ds41_check(cudaMemcpyAsync(sp.dev_h_in, sp.h_bf16_host + size_t(woff) * h_stride,
                                                   size_t(nw) * h_stride * sizeof(__nv_bfloat16),
                                                   cudaMemcpyHostToDevice, s()),
                                   "uploading outgoing BF16 super-window hidden state");
                        ds41_bf16_to_f32(sp.dev_h_in, pf.h, size_t(nw) * h_stride, s());
                    } else {
                        ds41_check(cudaMemcpyAsync(pf.h, sp.h_host + size_t(woff) * h_stride,
                                                   size_t(nw) * h_stride * sizeof(float), cudaMemcpyHostToDevice, s()),
                                   "uploading outgoing super-window hidden state");
                    }
                    ds41_check(cudaMemcpyAsync(pf.pre, sp.pre_host + size_t(woff) * size_t(hc),
                                               size_t(nw) * size_t(hc) * sizeof(float), cudaMemcpyHostToDevice, s()),
                               "uploading outgoing super-window pre scales");
                    if (pending_ffn_post) {
                        ds41_check(cudaMemcpyAsync(pf.post, sp.post_host + size_t(woff) * size_t(hc),
                                                   size_t(nw) * size_t(hc) * sizeof(float), cudaMemcpyHostToDevice, s()),
                                   "uploading outgoing super-window post scales");
                        ds41_check(cudaMemcpyAsync(pf.comb, sp.comb_host + size_t(woff) * comb_stride,
                                                   size_t(nw) * comb_stride * sizeof(float), cudaMemcpyHostToDevice, s()),
                                   "uploading outgoing super-window mHC comb");
                        hc_post_window(sp.whole_y + size_t(woff) * H, pf.h, pf.post, pf.comb, nw);
                    }
                }
                if (outgoing.topk) {
                    if (sp.topk_in_vram && sp.dev_tk_counts && sp.dev_tk_ids) {
                        ds41_check(cudaMemcpyAsync(pf.topk_counts, sp.dev_tk_counts + size_t(woff),
                                                   size_t(nw) * sizeof(int), cudaMemcpyDeviceToDevice, s()),
                                   "loading outgoing VRAM super-window topk counts");
                        ds41_check(cudaMemcpyAsync(pf.topk_ids,
                                                   sp.dev_tk_ids + size_t(woff) * size_t(cfg.indexer_top_k),
                                                   size_t(nw) * size_t(cfg.indexer_top_k) * sizeof(int),
                                                   cudaMemcpyDeviceToDevice, s()),
                                   "loading outgoing VRAM super-window topk ids");
                    } else if (sp.tk_counts_host && sp.tk_ids_host) {
                        ds41_check(cudaMemcpyAsync(pf.topk_counts, sp.tk_counts_host + size_t(woff),
                                                   size_t(nw) * sizeof(int), cudaMemcpyHostToDevice, s()),
                                   "uploading outgoing super-window topk counts");
                        upload_topk_ids(sp.tk_ids_host + size_t(woff) * size_t(cfg.indexer_top_k), nw,
                                        "uploading outgoing super-window topk ids");
                    }
                }
                if (outgoing.candidates && cand_row_bytes > 0) {
                    if (sp.cand_in_vram && sp.dev_cand_bits) {
                        ds41_unpack_cand_bits(sp.dev_cand_bits + size_t(woff) * size_t(sp.cand_bits_stride), pf.cand,
                                              nw, sp.cand_bits_stride, int(cand_row_bytes), s());
                    } else if (sp.cand_host) {
                        ds41_check(cudaMemcpyAsync(pf.cand, sp.cand_host + size_t(woff) * cand_row_bytes,
                                                   size_t(nw) * cand_row_bytes, cudaMemcpyHostToDevice, s()),
                                   "uploading outgoing super-window candidates");
                    }
                }
                relay_buffers(outgoing, true, sub_wpos, nw, pf.h, pf.pre, pf.topk_counts, pf.topk_ids,
                              pf.cand, pf.cand_stride);
                if (wi + 1 < M) synchronize_blocking("waiting for super-window peer relay sub-step");
            }
            lap(Ds41Prof::relay_send);
            if (do_sample && bank && (borrow.release_work_after || bank->refill_queued())) {
                synchronize_blocking("waiting for prefill peer relay send");
                release_prefill_borrow(borrow, /*allow_refill=*/true);
                if (const size_t drip_b = current_peer_drip_budget(); drip_b > 0) drip_refill_quietly(drip_b);
            }
        }

        if (hi == cfg.n_layer && do_sample) {
            if (sp.h_in_vram) {
                if (pending_ffn_post) {
                    ds41_hc_post_from_bf16(sp.whole_y + size_t(total - 1) * size_t(H),
                                           sp.dev_h_bf16 + size_t(total - 1) * h_stride,
                                           sp.dev_post + size_t(total - 1) * size_t(hc),
                                           sp.dev_comb + size_t(total - 1) * comb_stride,
                                           pf.h, hc, H, 1, s());
                } else {
                    ds41_bf16_to_f32(sp.dev_h_bf16 + size_t(total - 1) * h_stride, pf.h, h_stride, s());
                }
                ds41_check(cudaMemcpyAsync(pf.pre, sp.dev_pre + size_t(total - 1) * size_t(hc),
                                           size_t(hc) * sizeof(float), cudaMemcpyDeviceToDevice, s()),
                           "loading final super-window token pre scales from VRAM");
            } else {
                if (sp.h_bf16) {
                    ds41_check(cudaMemcpyAsync(sp.dev_h_in, sp.h_bf16_host + size_t(total - 1) * h_stride,
                                               h_stride * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, s()),
                               "uploading final super-window token BF16 hidden state");
                    ds41_bf16_to_f32(sp.dev_h_in, pf.h, h_stride, s());
                } else {
                    ds41_check(cudaMemcpyAsync(pf.h, sp.h_host + size_t(total - 1) * h_stride, h_stride * sizeof(float),
                                               cudaMemcpyHostToDevice, s()),
                               "uploading final super-window token hidden state");
                }
                ds41_check(cudaMemcpyAsync(pf.pre, sp.pre_host + size_t(total - 1) * size_t(hc),
                                           size_t(hc) * sizeof(float), cudaMemcpyHostToDevice, s()),
                           "uploading final super-window token pre scales");
                if (pending_ffn_post) {
                    ds41_check(cudaMemcpyAsync(pf.post, sp.post_host + size_t(total - 1) * size_t(hc),
                                               size_t(hc) * sizeof(float), cudaMemcpyHostToDevice, s()),
                               "uploading final super-window token post scales");
                    ds41_check(cudaMemcpyAsync(pf.comb, sp.comb_host + size_t(total - 1) * comb_stride,
                                               comb_stride * sizeof(float), cudaMemcpyHostToDevice, s()),
                               "uploading final super-window token mHC comb");
                    hc_post_window(sp.whole_y + size_t(total - 1) * size_t(H), pf.h, pf.post, pf.comb, 1);
                }
            }
            ds41_hc_pre(pf.h, pf.pre, x, hc, H, 1, s());
            const bool head_half = head.mat.fmt && 1 <= head.mat.fmt->max_matvec_cols() &&
                                   size_t(H) <= input_half_elems;
            common::rmsnorm(x, final_norm, x, head_half ? input_half : nullptr, H, cfg.rms_eps, s());
            if (head_half) project_half(head.mat, x, input_half, scores);
            else project(head.mat, x, scores, 1);
        }
        if (do_sample) next_out = pick_next_token(uint32_t(wpos + total), /*need_logits_on_rank0=*/true, /*client=*/true);
        if (dspark_in_last) {
            Ds41DsparkIngestScratch isc{};
            isc.blas = blas.get();
            isc.w_buf = reinterpret_cast<__half *>(pf.down_b);
            isc.w_halfs = pf.down_b ? size_t(pf.win_cap) * size_t(K) * size_t(H) : 0;
            isc.x_buf = reinterpret_cast<__half *>(pf.batch_slab);
            isc.x_halfs = pf.batch_slab_halfs;
            isc.y_buf = pf.y;
            isc.y_floats = size_t(pf.win_cap) * size_t(H);
            isc.scales_buf = pf.weights;
            isc.scales_floats = size_t(pf.win_cap) * size_t(K);
            dspark->ingest_context(dspark_keep_start, dspark_keep_n, &isc);
        }
        if (!tp || (tp->rank() == 0 && do_sample))
            prefill_completed(s(), uint32_t(wpos + total), full_total, cached);
        if (tp && (hi < cfg.n_layer || dspark_in_last))
            synchronize_blocking("waiting for prefill peer completion");
        else
            synchronize();
        lap(Ds41Prof::head);
        if (tp && !tp->alive()) throw std::runtime_error("deepseek41: layer split lost a rank");
        position = uint32_t(wpos + total);
        record_cached(ids, uint32_t(wpos), total);
        valid = true;
        if (prof.on) {
            prof.end_chunk(tp ? tp->rank() : 0, 0, wpos, total, cache_stats(), bank ? bank->host_tier() : nullptr);
            std::fprintf(stderr,
                         "ds41_super_prof tokens %d M %d | super_h2d %.1f engram %.1f attn_pre %.1f attn_dq %.1f "
                         "attn_qb %.1f attn_mqa %.1f attn_out %.1f shared_exp %.1f super_d2h %.1f routed_moe %.1f\n",
                         total, M, sub_prof.super_h2d_ms, sub_prof.engram_ms, sub_prof.attn_pre_ms,
                         sub_prof.attn_dq_ms, sub_prof.attn_qb_ms, sub_prof.attn_mqa_ms, sub_prof.attn_out_ms,
                         sub_prof.shared_exp_ms, sub_prof.super_d2h_ms, sub_prof.routed_moe_ms);
        }
    } catch (const PrefillCancelled &) {
        if (sp.h2d_stream) (void)cudaStreamSynchronize(sp.h2d_stream.get());
        if (sp.d2h_stream) (void)cudaStreamSynchronize(sp.d2h_stream.get());
        finish_prefill_cancel(gate.broadcast);
        throw;
    } catch (...) {
        valid = false;
        first_logits_ready = false;
        clear_session_state();
        if (tp) tp->shutdown();
        if (sp.h2d_stream) (void)cudaStreamSynchronize(sp.h2d_stream.get());
        if (sp.d2h_stream) (void)cudaStreamSynchronize(sp.d2h_stream.get());
        const bool drained = drain_streams();
        if (pf_work) pf_work->cpu_out_pending = false;
        super_pf_work.reset();
        if (!drained || tp) unusable = true;
        throw;
    }
    return next_out;
}

}  // namespace tqllm
