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
#include <optional>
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

using PipeStream = std::unique_ptr<std::remove_pointer_t<cudaStream_t>, Ds41PipeStreamFree>;
bool make_stream(PipeStream &out) {
    cudaStream_t st = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) return false;
    out.reset(st);
    return true;
}

bool uniform_quant_oa(const Ds41Layer &lw, const Ds41Config &cfg) {
    if (int(lw.oa.groups.size()) != cfg.o_groups) return false;
    const int gw = cfg.n_heads * cfg.head_dim / cfg.o_groups, gr = cfg.o_lora_rank;
    for (int g = 0; g < cfg.o_groups; ++g) {
        const Mat &gm = lw.oa.groups[size_t(g)];
        if (!gm.fmt || gm.rows != gr || gm.cols != gw) return false;
    }
    return true;
}
}  // namespace

int Ds41Cuda::prepare_super_prefill(int total, int win_cap, int cand_stride, Ds41PrefillBorrow &borrow,
                                    bool keep_dspark_last_win, int max_end_pos) {
    super_pf_work.reset();
    const int engram_w = engram.is_open() ? cfg.engram_cols * cfg.engram_head_dim : 0;
    const size_t base_scratch = size_t(win_cap) * size_t(std::max(cfg.hidden, engram_w)) * sizeof(float) * 2;

    if (!ds41_super_prefill_eligible(total, win_cap, pf_window) || !bank) {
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
    const size_t usable_h_vram = effective_free + ds41_super_borrowable_bank_bytes(planned_bytes, max_temp_bank);
    const size_t avail_h_vram = usable_h_vram > base_vram_need ? usable_h_vram - base_vram_need : 0;

    const size_t cur_avail_ram = host_available_ram_bytes();
    const size_t local_ranks = size_t(std::max(1, tp ? tp->local_ranks() : 1));
    const size_t detachable =
        (host_tier && host_tier_fitted_once && host_tier->attached_chunks() > host_tier_min_viable_chunks)
            ? size_t(host_tier->attached_chunks() - host_tier_min_viable_chunks) * host_tier->chunk_bytes()
            : 0;
    const size_t lazy_engram = (!host_tier_fitted_once && engram.is_open()) ? engram.cache_bytes() : 0;
    const size_t lazy_nvme_ring =
        (pf_nvme_ring.wave_cap == 0) ? (size_t(pf_nvme_ring_plan_bytes()) * local_ranks) : 0u;
    const size_t pending_tier_b = (!host_tier_fitted_once && host_tier) ? (host_tier_plan.want_bytes * local_ranks) : 0;
    const size_t host_reserve =
        (host_tier ? host_tier_plan.reserve_bytes : kDs41MinDecodeReserve) + base_scratch + lazy_engram +
        lazy_nvme_ring + kDs41HostTierChunk + (size_t(4) << 30);
    const size_t effective_avail = cur_avail_ram > pending_tier_b ? (cur_avail_ram - pending_tier_b) : 0;
    const size_t unpinned_extra = effective_avail > host_reserve ? (effective_avail - host_reserve) : 0;
    const size_t base_free_host = unpinned_extra / local_ranks;
    const size_t avail_extra_host = base_free_host + detachable;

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

    Ds41SuperPrefillPlan plan =
        ds41_plan_super_prefill(shape, super_total, win_cap, avail_extra_vram, avail_h_vram, avail_extra_host,
                                /*exact=*/false, /*h_bf16=*/true);
    if (keep_dspark_last_win &&
        !ds41_super_prefill_dspark_fits_last(0, plan.super_cap, win_cap, chunk, total, cluster_dspark_ring_cap)) {
        plan = {win_cap, false, 0, 0, false, false};
    }

    auto rebind_plan = [&](int cap) {
        plan = ds41_plan_super_prefill_for_cap(shape, cap, win_cap, avail_extra_vram, avail_h_vram,
                                               avail_extra_host, /*exact=*/false, /*h_bf16=*/true);
    };

    if (tp && tp->world() > 1) {
        const int32_t mine_cap = int32_t(plan.super_cap);
        std::vector<int32_t> all_caps(size_t(tp->world()));
        tp->ctl_all_gather(&mine_cap, all_caps.data(), sizeof mine_cap);
        const int agreed = agreed_prefill_window(all_caps, win_cap);
        if (agreed != plan.super_cap) rebind_plan(agreed);
    }

    if (plan.super_cap > win_cap && plan.super_cap < total) {
        const int balanced = ds41_balanced_super_cap_for_dspark(total, win_cap, plan.super_cap, chunk, max_end_pos,
                                                                cluster_dspark_ring_cap);
        if (balanced < plan.super_cap) rebind_plan(balanced);
    }

    const size_t pipe_dev_ask =
        (!plan.h_in_vram && plan.super_cap > win_cap)
            ? 2u * ds41_align256(size_t(win_cap) * size_t(cfg.hc_mult) * size_t(cfg.hidden) * sizeof(__nv_bfloat16))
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
        max_ckv_rows > 0 ? ds41_align256(size_t(max_ckv_rows) * size_t(cfg.head_dim) * sizeof(__half)) : 0u;
    const int cand_bits_stride = (plan.super_cap > win_cap && shape.need_cand && cand_stride > 0)
                                     ? ((cand_stride + 7) / 8)
                                     : 0;
    const size_t cand_vram_bytes = cand_bits_stride > 0
                                       ? ds41_align256(size_t(plan.super_cap) * size_t(cand_bits_stride))
                                       : 0u;
    size_t max_layer_dq_bytes = 0;
    auto mat_layer_dq_bytes = [&](const Mat &m) -> size_t {
        if (!m.fmt) return 0u;
        if (dense_i8_eligible(m)) {
            return ds41_align256(size_t(m.rows) * size_t(m.cols)) +
                   ds41_align256(size_t(m.rows) * sizeof(float));
        }
        return ds41_align256(size_t(m.rows) * size_t(m.cols) * sizeof(__half));
    };
    if (plan.super_cap > win_cap) {
        for (int l = lo; l < hi; ++l) {
            const auto &lw = local[size_t(l - lo)];
            size_t dq_b = 0;
            dq_b += mat_layer_dq_bytes(lw.ob.mat);
            if (cfg.o_groups == 1) {
                dq_b += mat_layer_dq_bytes(lw.oa.mat);
            } else if (oa_grouped_i8_eligible(lw)) {
                const int gw = cfg.n_heads * cfg.head_dim / cfg.o_groups, gr = cfg.o_lora_rank;
                dq_b += ds41_align256(size_t(cfg.o_groups) * size_t(gr) * size_t(gw)) +
                        ds41_align256(size_t(cfg.o_groups) * size_t(gr) * sizeof(float));
            } else if (uniform_quant_oa(lw, cfg)) {
                const int gw = cfg.n_heads * cfg.head_dim / cfg.o_groups, gr = cfg.o_lora_rank;
                dq_b += ds41_align256(size_t(cfg.o_groups) * size_t(gr) * size_t(gw) * sizeof(__half));
            }
            dq_b += mat_layer_dq_bytes(lw.qb.mat);
            dq_b += mat_layer_dq_bytes(lw.qa.mat);
            dq_b += mat_layer_dq_bytes(lw.kv.mat);
            max_layer_dq_bytes = std::max(max_layer_dq_bytes, dq_b);
        }
    }
    const size_t layer_dq_bytes = max_layer_dq_bytes;
    const size_t head_avail = plan.h_in_vram ? avail_h_vram : avail_extra_vram;
    size_t extra_vram_ask = plan.dev_bytes + (fit_pipe_dev ? pipe_dev_ask : 0u);
    const bool fit_ckv_f16 =
        ckv_f16_bytes > 0 && head_avail >= extra_vram_ask + ckv_f16_bytes + kDs41AllocSlack;
    if (fit_ckv_f16) extra_vram_ask += ckv_f16_bytes;
    const bool fit_layer_dq =
        layer_dq_bytes > 0 && head_avail >= extra_vram_ask + layer_dq_bytes + kDs41AllocSlack;
    if (fit_layer_dq) extra_vram_ask += layer_dq_bytes;
    const bool fit_cand_vram =
        cand_vram_bytes > 0 && head_avail >= extra_vram_ask + cand_vram_bytes + kDs41AllocSlack;
    if (fit_cand_vram) extra_vram_ask += cand_vram_bytes;

    if (plan.super_cap > win_cap) {
        const Ds41SuperStateLayout planned_lay{plan.h_in_vram, plan.h_in_vram || fit_pipe_dev,
                                               plan.topk_in_vram, fit_cand_vram};
        plan.host_bytes = ds41_super_prefill_host_split(shape, plan.super_cap, planned_lay).total_bytes();
    }
    const bool super_host_fits = plan.super_cap > win_cap && plan.host_bytes <= avail_extra_host;
    // Track host RAM actually available after the collective HostTier fit below (excludes undetached chunks).
    const size_t fitted_host_budget = std::max(base_free_host, super_host_fits ? plan.host_bytes : size_t(0));

    const size_t super_host_need = super_host_fits ? (local_ranks * plan.host_bytes) : 0u;
    fit_host_tier_for_request(base_scratch + super_host_need);
    borrow = acquire_prefill_work(win_cap, cand_stride, super_host_fits ? extra_vram_ask : 0u, super_host_need);
    (void)ensure_prefill_work(win_cap, cand_stride);

    if (plan.super_cap > win_cap) {
        auto sp = std::make_unique<Ds41SuperPrefillWork>();
        sp->super_cap = plan.super_cap;
        sp->win_cap = win_cap;
        sp->cand_stride = cand_stride;
        sp->use_down_b = plan.use_down_b;
        sp->h_in_vram = plan.h_in_vram;
        sp->topk_in_vram = plan.topk_in_vram;
        const size_t t = size_t(plan.super_cap), H = size_t(cfg.hidden), hc = size_t(cfg.hc_mult);
        const size_t K = size_t(cfg.n_experts_used);

        auto try_dev = [&]<class T>(T *&ptr, size_t count) -> bool {
            if (!count) { ptr = nullptr; return true; }
            void *p = nullptr;
            if (cudaMalloc(&p, ds41_align256(count * sizeof(T))) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            sp->dev_owned.emplace_back(p);
            ptr = static_cast<T *>(p);
            return true;
        };

        bool alloc_ok = super_host_fits &&
                        try_dev(sp->whole_xh, t * H) &&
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
        } else if (alloc_ok) {
            const size_t dev_mark = sp->dev_owned.size();
            const size_t pipe_elems = size_t(win_cap) * hc * H;
            const int stripe_toks = std::min(win_cap, 512);
            const size_t slot_b = ds41_align256(size_t(stripe_toks) * hc * H * sizeof(__nv_bfloat16));
            if (fit_pipe_dev && try_dev(sp->dev_h_in, pipe_elems) && try_dev(sp->dev_h_out, pipe_elems) &&
                make_stream(sp->h2d_stream) && make_stream(sp->d2h_stream) &&
                sp->h_up.try_init(slot_b) && sp->h_down.try_init(slot_b)) {
                sp->h_bf16 = true;
                sp->pipe_ready = true;
            } else {
                (void)cudaGetLastError();
                sp->dev_owned.resize(dev_mark);
                sp->dev_h_in = nullptr;
                sp->dev_h_out = nullptr;
                sp->h_up.reset();  // the pinned memory goes back before the ids slab below asks for its own
                sp->h_down.reset();
                sp->h2d_stream.reset();
                sp->d2h_stream.reset();
            }
        }
        if (alloc_ok && shape.need_topk && !sp->topk_in_vram && cfg.indexer_top_k > 0) {
            const size_t tk_elems = std::min(size_t(win_cap) * size_t(cfg.indexer_top_k),
                                             (16u * 1024u * 1024u) / sizeof(int));
            (void)sp->topk_up.try_init(ds41_align256(tk_elems * sizeof(int)));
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
            if (try_dev(sp->layer_dq, layer_dq_bytes)) {
                sp->layer_dq_bytes = layer_dq_bytes;
            } else {
                sp->layer_dq = nullptr;
                sp->layer_dq_bytes = 0;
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
            const Ds41SuperStateLayout final_lay{sp->h_in_vram, sp->h_bf16, sp->topk_in_vram, sp->cand_in_vram};
            const Ds41SuperHostSplit host_split = ds41_super_prefill_host_split(shape, sp->super_cap, final_lay);
            plan.host_bytes = host_split.total_bytes();
            if (plan.host_bytes > fitted_host_budget) {
                alloc_ok = false;
            } else {
                const bool host_h = !final_lay.h_in_vram;
                const bool host_tk = shape.need_topk && !final_lay.topk_in_vram;
                const bool host_cand = shape.need_cand && cand_stride > 0 && !final_lay.cand_in_vram;
                const size_t pageable_bytes = std::max<size_t>(256u, host_split.pageable_bytes);
                std::unique_ptr<uint8_t[], Ds41SuperPrefillWork::PageableFree> hp(
                    static_cast<uint8_t *>(std::malloc(pageable_bytes)));
                if (!hp || !sp->pinned_ids_slab.try_reserve(host_split.pinned_bytes)) {
                    alloc_ok = false;
                } else {
                    auto *cur_pin = sp->pinned_ids_slab.data();
                    auto *cur = hp.get();
                    sp->host_slab = std::move(hp);
                    auto take_pin = [&](auto *&ptr, size_t count) {
                        using Elem = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
                        ptr = reinterpret_cast<Elem *>(cur_pin);
                        cur_pin += ds41_align256(count * sizeof(Elem));
                    };
                    take_pin(sp->pinned_ids, t * K);
                    if (host_h) {
                        take_pin(sp->pre_host, t * hc);
                        take_pin(sp->post_host, t * hc);
                        take_pin(sp->comb_host, t * hc * hc);
                    }
                    if (host_tk) take_pin(sp->tk_counts_host, t);

                    auto take = [&](auto *&ptr, size_t count) {
                        using Elem = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
                        ptr = reinterpret_cast<Elem *>(cur);
                        cur += ds41_align256(count * sizeof(Elem));
                    };
                    if (host_h) {
                        if (sp->h_bf16) take(sp->h_bf16_host, t * hc * H);
                        else take(sp->h_host, t * hc * H);
                    }
                    if (host_tk) take(sp->tk_ids_host, t * size_t(std::max(0, cfg.indexer_top_k)));
                    if (host_cand) take(sp->cand_host, t * size_t(cand_stride));
                }
            }
        }
        if (alloc_ok) {
            const size_t max_row_elems =
                sp->h_in_vram ? (size_t(win_cap) * size_t(std::max(cfg.hidden, engram_w)))
                              : (size_t(win_cap) * size_t(engram_w));
            if (max_row_elems > 0 && max_row_elems * sizeof(float) <= (size_t(104) << 20)) {
                (void)sp->row_alt.host.try_reserve(max_row_elems);
            }
        }
        if (tp && tp->world() > 1) {
            const int32_t mine_ok = alloc_ok ? 1 : 0;
            std::vector<int32_t> all_ok(size_t(tp->world()));
            tp->ctl_all_gather(&mine_ok, all_ok.data(), sizeof mine_ok);
            for (int32_t v : all_ok)
                if (!v) alloc_ok = false;
        }
        if (alloc_ok) {
            if (prof.on) {
                const double ckv_f16_mb = double(size_t(sp->ckv_f16_cap_rows) * size_t(cfg.head_dim) * sizeof(__half)) /
                                          (1024.0 * 1024.0);
                const double cand_vram_mb =
                    sp->cand_in_vram ? (double(size_t(sp->super_cap) * size_t(sp->cand_bits_stride)) / (1024.0 * 1024.0))
                                     : 0.0;
                const double layer_dq_mb = double(sp->layer_dq_bytes) / (1024.0 * 1024.0);
                std::fprintf(stderr,
                             "deepseek41: super_prefill super_cap=%d win_cap=%d h_bf16=%d h_in_vram=%d topk_in_vram=%d "
                             "cand_vram=%d pipe_ready=%d row_async=%d use_down_b=%d ckv_f16_mb=%.1f cand_vram_mb=%.1f "
                             "layer_dq_mb=%.1f host_mb=%.1f dev_mb=%.1f\n",
                             sp->super_cap, win_cap, sp->h_bf16 ? 1 : 0, sp->h_in_vram ? 1 : 0,
                             sp->topk_in_vram ? 1 : 0, sp->cand_in_vram ? 1 : 0, sp->pipe_ready ? 1 : 0,
                             sp->row_alt.host ? 1 : 0, sp->use_down_b ? 1 : 0, ckv_f16_mb, cand_vram_mb, layer_dq_mb,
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
    const Ds41YocoPlan yoco = plan_yoco(dspark_total_end);

    uint32_t next_out = 0;
    Ds41CancelGate gate{tp.get(), true};
    auto drain_super_streams = [&]() noexcept {
        // release_prefill_borrow can destroy the workspace before an exception reaches here.
        if (const auto *live = super_pf_work.get()) {
            if (live->h2d_stream && cudaStreamSynchronize(live->h2d_stream.get()) != cudaSuccess) unusable = true;
            if (live->d2h_stream && cudaStreamSynchronize(live->d2h_stream.get()) != cudaSuccess) unusable = true;
        }
    };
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
        // Destroyed BEFORE `hashes` so any background Engram cache prefetch drains before `hashes` goes out of scope.
        Ds41EngramPrefetcher::DrainGuard super_engram_drain{engram_prefetch.get()};

        std::vector<int> pf_engram_layers;
        const bool can_cache_pf_engram = engram_prefetch && engram.is_open() &&
                                         engram.cache_capacity_rows() > 0 && !hashes.empty() && cfg.engram_cols > 0;
        if (can_cache_pf_engram) {
            for (int l = lo; l < hi; ++l)
                if (local[size_t(l - lo)].engram_gate && cfg.engram_index(l) >= 0) pf_engram_layers.push_back(l);
        }
        size_t next_pf_eng = 0;
        int prefetched_cache_eidx = -1;
        auto maybe_prefetch_engram_cache = [&](int cur_layer) {
            if (!can_cache_pf_engram || prefetched_cache_eidx >= 0) return;
            while (next_pf_eng < pf_engram_layers.size() && pf_engram_layers[next_pf_eng] <= cur_layer) ++next_pf_eng;
            if (next_pf_eng >= pf_engram_layers.size()) return;
            const int target_l = pf_engram_layers[next_pf_eng];
            const int eidx = cfg.engram_index(target_l);
            const size_t layer_rows = size_t(total) * size_t(cfg.engram_cols);
            const int64_t *layer_hashes = hashes.data() + size_t(eidx) * layer_rows;
            engram_prefetch->start({{eidx, layer_hashes, layer_rows, nullptr}}, false);
            prefetched_cache_eidx = eidx;
            ++next_pf_eng;
        };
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
        float *row_buf[2] = {nullptr, sp.row_alt.host.data()};
        size_t row_cap_elems = 0;
        if (sp.row_alt.host && need_row_elems > 0) {
            row_buf[0] = row_stage.take(need_row_elems, "deepseek41: prefill row upload");
            row_cap_elems = std::min(need_row_elems, sp.row_alt.host.size());
        }
        auto row_slot = [&](int slot) -> StagedBlock<float> & { return slot == 0 ? row_stage : sp.row_alt; };
        enum class RowPrefKind { None, Embed, Engram };
        RowPrefKind row_pref_kind = RowPrefKind::None;
        int row_pref_layer = -1;
        int row_pref_wi = -1;
        int row_pref_slot = 0;
        auto record_row_upload = [&](int slot) { row_slot(slot).copied.record(s(), "deepseek41: prefill row upload"); };

        bool in_free_pending = false;
        int d2h_beg = 0, d2h_end = 0;
        bool h2d_pending = false;
        int dev_id = 0;
        ds41_check(cudaGetDevice(&dev_id), "querying CUDA device");
        CopyFence wi0_routed;
        struct SpanEma {
            std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, EventFree> t0, t1;
            bool start_ok = false;
            bool recorded = false;
            int pending_tokens = 0;
            double ema_ms_per_tok = 0.0;
            void init() {
                if (t0 && t1) return;
                cudaEvent_t e0 = nullptr, e1 = nullptr;
                if (cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess) {
                    t0.reset(e0);
                    t1.reset(e1);
                } else {
                    if (e0) (void)cudaEventDestroy(e0);
                    if (e1) (void)cudaEventDestroy(e1);
                    (void)cudaGetLastError();
                }
            }
            void begin(cudaStream_t st, int n_tok) noexcept {
                start_ok = false;
                pending_tokens = std::max(1, n_tok);
                if (!t0 || !t1) return;
                if (cudaEventRecord(t0.get(), st) == cudaSuccess) start_ok = true;
                else (void)cudaGetLastError();
            }
            void end(cudaStream_t st) noexcept {
                recorded = false;
                if (!start_ok || !t0 || !t1) return;
                start_ok = false;
                if (cudaEventRecord(t1.get(), st) == cudaSuccess) recorded = true;
                else (void)cudaGetLastError();
            }
            double sample(bool query_first) noexcept {
                if (!recorded || !t0 || !t1) return 0.0;
                if (query_first) {
                    const cudaError_t q = cudaEventQuery(t1.get());
                    if (q == cudaErrorNotReady) return 0.0;
                    if (q != cudaSuccess) {
                        (void)cudaGetLastError();
                        recorded = false;
                        return 0.0;
                    }
                }
                recorded = false;
                float ms = 0.f;
                if (cudaEventElapsedTime(&ms, t0.get(), t1.get()) == cudaSuccess && std::isfinite(ms) && ms > 0.f) {
                    const double per_tok = double(ms) / double(std::max(1, pending_tokens));
                    ema_ms_per_tok = (ema_ms_per_tok > 0.0) ? (0.5 * ema_ms_per_tok + 0.5 * per_tok) : per_tok;
                    return double(ms);
                }
                (void)cudaGetLastError();
                return 0.0;
            }
        };
        SpanEma sub0_span, sh_span;
        if (host_tier_enabled_in_bank && host_tier && M >= 2) {
            sub0_span.init();
            if (cfg.n_expert_shared) sh_span.init();
        }
        struct PrefillAdmitGuard {
            HostExpertTier *ht = nullptr;
            ~PrefillAdmitGuard() {
                if (ht) ht->abort_prefill_admit_free();
            }
        };

        auto active_sub_slice = [&](int layer, int wi_idx) -> std::pair<int, int> {
            const int l_in_off = std::clamp(yoco.start_in(layer) - wpos, 0, total);
            const int sub_beg = subs[size_t(wi_idx)].first;
            const int sub_end = sub_beg + subs[size_t(wi_idx)].second;
            if (sub_end <= l_in_off) return {sub_end, 0};
            const int wo = std::max(sub_beg, l_in_off);
            return {wo, sub_end - wo};
        };
        auto first_active_wi = [&](int layer) -> int {
            for (int wi_idx = 0; wi_idx < M; ++wi_idx) {
                if (active_sub_slice(layer, wi_idx).second > 0) return wi_idx;
            }
            return M;
        };

        auto upload_topk_ids = [&](const int *src, int nw, const char *what) {
            const size_t total_elems = size_t(nw) * size_t(cfg.indexer_top_k);
            if (!sp.topk_up || total_elems == 0) {
                ds41_check(cudaMemcpyAsync(pf.topk_ids, src, total_elems * sizeof(int), cudaMemcpyHostToDevice, s()),
                           what);
                return;
            }
            // StripedCopy::upload copies from pageable `sp.tk_ids_host` on the CPU; fence prior async D2H on HMM GPUs.
            sp.topk_d2h.wait("deepseek41: super-window topk ids D2H");
            sp.topk_up.upload(pf.topk_ids, src, total_elems * sizeof(int), s(), what);
        };

        auto run_h2d_job = [&](int wo, int n_tok, bool wait_in_free) {
            cudaStream_t hs = sp.h2d_stream.get();
            const char *what = "deepseek41: super-window hidden states to the card";
            if (wait_in_free) sp.in_free.before(hs, what);
            sp.h_up.upload(sp.dev_h_in, sp.h_bf16_host + size_t(wo) * h_stride,
                           size_t(n_tok) * h_stride * sizeof(__nv_bfloat16), hs, what);
            sp.in_done.record(hs, what);
        };

        auto run_d2h_job = [&](int wo, int n_tok) {
            cudaStream_t ds = sp.d2h_stream.get();
            const char *what = "deepseek41: super-window hidden states to the host";
            sp.out_ready.before(ds, what);
            sp.h_down.download(sp.h_bf16_host + size_t(wo) * h_stride, sp.dev_h_out,
                               size_t(n_tok) * h_stride * sizeof(__nv_bfloat16), ds, what);
        };

        // Join the workers before destroying the closures and state their jobs reference.
        std::optional<SuperPipeWorker> h2d_worker;
        std::optional<SuperPipeWorker> d2h_worker;
        std::optional<SuperPipeWorker> row_worker;

        auto wait_d2h = [&]() {
            if (d2h_end > d2h_beg) {
                d2h_worker->wait();
                d2h_beg = 0;
                d2h_end = 0;
            }
        };

        auto wait_row_pref = [&]() {
            if (row_pref_kind != RowPrefKind::None) {
                row_worker->wait();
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
            row_pref_kind = RowPrefKind::Embed;
            row_pref_layer = 0;
            row_pref_wi = wi_idx;
            row_pref_slot = slot;
            if (!row_worker) row_worker.emplace(dev_id);
            row_worker->start([&, target_woff, target_nw, slot] {
                row_slot(slot).copied.wait("deepseek41: prefill row upload");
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
            if (prefetched_cache_eidx == eidx) return;
            const int cols = cfg.engram_cols;
            const int64_t *layer_hashes =
                hashes.data() + (size_t(eidx) * size_t(total) + size_t(target_woff)) * size_t(cols);
            wait_row_pref();
            row_pref_kind = RowPrefKind::Engram;
            row_pref_layer = target_l;
            row_pref_wi = wi_idx;
            row_pref_slot = slot;
            if (!row_worker) row_worker.emplace(dev_id);
            row_worker->start([&, layer_hashes, target_nw, cols, slot] {
                row_slot(slot).copied.wait("deepseek41: prefill row upload");
                engram.gather_f32(layer_hashes, size_t(target_nw) * size_t(cols), row_buf[slot], reference_quant);
            });
        };

        auto kick_h2d = [&](int wo, int n_tok) {
            if (n_tok <= 0) return;
            if (d2h_end > d2h_beg && d2h_end > wo && (wo + n_tok) > d2h_beg) wait_d2h();
            const bool wait_free = in_free_pending;
            in_free_pending = false;
            if (!h2d_worker) h2d_worker.emplace(dev_id);
            h2d_worker->start([&, wo, n_tok, wait_free] { run_h2d_job(wo, n_tok, wait_free); });
            h2d_pending = true;
        };

        auto kick_d2h = [&](int wo, int n_tok) {
            d2h_beg = wo;
            d2h_end = wo + n_tok;
            if (!d2h_worker) d2h_worker.emplace(dev_id);
            d2h_worker->start([&, wo, n_tok] { run_d2h_job(wo, n_tok); });
        };

        const bool vram_tk = sp.topk_in_vram && sp.dev_tk_counts && sp.dev_tk_ids;
        auto tk_counts_dev = [&](int woff) { return vram_tk ? (sp.dev_tk_counts + size_t(woff)) : pf.topk_counts; };
        auto tk_ids_dev = [&](int woff) {
            return vram_tk ? (sp.dev_tk_ids + size_t(woff) * size_t(cfg.indexer_top_k)) : pf.topk_ids;
        };

        auto save_topk = [&](int woff, int nw) {
            if (vram_tk || !sp.tk_counts_host || !sp.tk_ids_host) return;
            ds41_check(cudaMemcpyAsync(sp.tk_counts_host + size_t(woff), pf.topk_counts,
                                       size_t(nw) * sizeof(int), cudaMemcpyDeviceToHost, s()),
                       "saving super-window topk counts");
            ds41_check(cudaMemcpyAsync(sp.tk_ids_host + size_t(woff) * size_t(cfg.indexer_top_k), pf.topk_ids,
                                       size_t(nw) * size_t(cfg.indexer_top_k) * sizeof(int),
                                       cudaMemcpyDeviceToHost, s()),
                       "saving super-window topk ids");
            if (sp.topk_up) sp.topk_d2h.record(s(), "deepseek41: super-window topk ids D2H");
        };

        auto load_topk = [&](int woff, int nw) {
            if (vram_tk || !sp.tk_counts_host || !sp.tk_ids_host) return;
            ds41_check(cudaMemcpyAsync(pf.topk_counts, sp.tk_counts_host + size_t(woff),
                                       size_t(nw) * sizeof(int), cudaMemcpyHostToDevice, s()),
                       "uploading super-window topk counts");
            upload_topk_ids(sp.tk_ids_host + size_t(woff) * size_t(cfg.indexer_top_k), nw,
                            "uploading super-window topk ids");
        };

        auto save_cand = [&](int woff, int nw) {
            if (!cand_row_bytes) return;
            if (sp.cand_in_vram && sp.dev_cand_bits) {
                ds41_pack_cand_bits(pf.cand, sp.dev_cand_bits + size_t(woff) * size_t(sp.cand_bits_stride), nw,
                                    int(cand_row_bytes), sp.cand_bits_stride, s());
            } else if (sp.cand_host) {
                ds41_check(cudaMemcpyAsync(sp.cand_host + size_t(woff) * cand_row_bytes, pf.cand,
                                           size_t(nw) * cand_row_bytes, cudaMemcpyDeviceToHost, s()),
                           "saving super-window candidates");
            }
        };

        auto load_cand = [&](int woff, int nw) {
            if (!cand_row_bytes) return;
            if (sp.cand_in_vram && sp.dev_cand_bits) {
                ds41_unpack_cand_bits(sp.dev_cand_bits + size_t(woff) * size_t(sp.cand_bits_stride), pf.cand,
                                      nw, sp.cand_bits_stride, int(cand_row_bytes), s());
            } else if (sp.cand_host) {
                ds41_check(cudaMemcpyAsync(pf.cand, sp.cand_host + size_t(woff) * cand_row_bytes,
                                           size_t(nw) * cand_row_bytes, cudaMemcpyHostToDevice, s()),
                           "uploading super-window candidates");
            }
        };

        auto load_state = [&](int woff, int nw, bool use_pipe, int wi, int layer = -1) {
            if (sp.h_in_vram) {
                if (pending_ffn_post) {
                    ds41_hc_post_from_bf16(sp.whole_y + size_t(woff) * size_t(H),
                                           sp.dev_h_bf16 + size_t(woff) * h_stride,
                                           sp.dev_post + size_t(woff) * size_t(hc),
                                           sp.dev_comb + size_t(woff) * comb_stride,
                                           pf.h, hc, H, nw, s());
                } else {
                    ds41_bf16_to_f32(sp.dev_h_bf16 + size_t(woff) * h_stride, pf.h, size_t(nw) * h_stride, s());
                }
                ds41_check(cudaMemcpyAsync(pf.pre, sp.dev_pre + size_t(woff) * size_t(hc),
                                           size_t(nw) * size_t(hc) * sizeof(float), cudaMemcpyDeviceToDevice, s()),
                           "loading VRAM super-window pre scales");
                return;
            }
            if (use_pipe) {
                if (h2d_pending) {
                    h2d_worker->wait();
                    h2d_pending = false;
                }
                sp.in_done.before(s(), "deepseek41: super-window hidden states to the card");
                ds41_bf16_to_f32(sp.dev_h_in, pf.h, size_t(nw) * h_stride, s());
                sp.in_free.record(s(), "deepseek41: super-window hidden states to the card");
                in_free_pending = true;
                if (wi + 1 < M && layer >= 0) {
                    const auto [next_wo, next_nw] = active_sub_slice(layer, wi + 1);
                    kick_h2d(next_wo, next_nw);
                }
            } else if (sp.h_bf16) {
                ds41_check(cudaMemcpyAsync(sp.dev_h_in, sp.h_bf16_host + size_t(woff) * h_stride,
                                           size_t(nw) * h_stride * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, s()),
                           "uploading BF16 super-window hidden state");
                ds41_bf16_to_f32(sp.dev_h_in, pf.h, size_t(nw) * h_stride, s());
            } else {
                ds41_check(cudaMemcpyAsync(pf.h, sp.h_host + size_t(woff) * h_stride,
                                           size_t(nw) * h_stride * sizeof(float), cudaMemcpyHostToDevice, s()),
                           "uploading super-window hidden state");
            }
            ds41_check(cudaMemcpyAsync(pf.pre, sp.pre_host + size_t(woff) * size_t(hc),
                                       size_t(nw) * size_t(hc) * sizeof(float), cudaMemcpyHostToDevice, s()),
                       "uploading super-window pre scales");
            if (pending_ffn_post) {
                ds41_check(cudaMemcpyAsync(pf.post, sp.post_host + size_t(woff) * size_t(hc),
                                           size_t(nw) * size_t(hc) * sizeof(float), cudaMemcpyHostToDevice, s()),
                           "uploading super-window post scales");
                ds41_check(cudaMemcpyAsync(pf.comb, sp.comb_host + size_t(woff) * comb_stride,
                                           size_t(nw) * comb_stride * sizeof(float), cudaMemcpyHostToDevice, s()),
                           "uploading super-window mHC comb");
                hc_post_window(sp.whole_y + size_t(woff) * size_t(H), pf.h, pf.post, pf.comb, nw);
            }
        };

        auto save_state = [&](int dst_off, int src_off, int nw, bool save_mhc, bool use_pipe, int wi, int l) {
            const float *src_h = pf.h + size_t(src_off) * h_stride;
            const float *src_pre = pf.pre + size_t(src_off) * size_t(hc);
            const float *src_post = pf.post + size_t(src_off) * size_t(hc);
            const float *src_comb = pf.comb + size_t(src_off) * comb_stride;
            if (sp.h_in_vram) {
                ds41_f32_to_bf16(src_h, sp.dev_h_bf16 + size_t(dst_off) * h_stride, size_t(nw) * h_stride, s());
                ds41_check(cudaMemcpyAsync(sp.dev_pre + size_t(dst_off) * size_t(hc), src_pre,
                                           size_t(nw) * size_t(hc) * sizeof(float), cudaMemcpyDeviceToDevice, s()),
                           "saving super-window pre scales in VRAM");
                if (save_mhc) {
                    ds41_check(cudaMemcpyAsync(sp.dev_post + size_t(dst_off) * size_t(hc), src_post,
                                               size_t(nw) * size_t(hc) * sizeof(float), cudaMemcpyDeviceToDevice, s()),
                               "saving super-window post scales in VRAM");
                    ds41_check(cudaMemcpyAsync(sp.dev_comb + size_t(dst_off) * comb_stride, src_comb,
                                               size_t(nw) * comb_stride * sizeof(float), cudaMemcpyDeviceToDevice, s()),
                               "saving super-window mHC comb in VRAM");
                }
                return;
            }
            if (use_pipe) {
                wait_d2h();
                ds41_f32_to_bf16(src_h, sp.dev_h_out, size_t(nw) * h_stride, s());
                sp.out_ready.record(s(), "deepseek41: super-window hidden states to the host");
                kick_d2h(dst_off, nw);
                if (wi + 1 == M && l + 1 < hi) {
                    const int nwi = first_active_wi(l + 1);
                    if (nwi < M) {
                        const auto [next_wo, next_nw] = active_sub_slice(l + 1, nwi);
                        kick_h2d(next_wo, next_nw);
                    }
                }
            } else if (sp.h_bf16) {
                wait_d2h();
                ds41_f32_to_bf16(src_h, sp.dev_h_out, size_t(nw) * h_stride, s());
                ds41_check(cudaMemcpyAsync(sp.h_bf16_host + size_t(dst_off) * h_stride, sp.dev_h_out,
                                           size_t(nw) * h_stride * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, s()),
                           "saving BF16 super-window hidden state");
            } else {
                ds41_check(cudaMemcpyAsync(sp.h_host + size_t(dst_off) * h_stride, src_h,
                                           size_t(nw) * h_stride * sizeof(float), cudaMemcpyDeviceToHost, s()),
                           "saving super-window hidden state");
            }
            ds41_check(cudaMemcpyAsync(sp.pre_host + size_t(dst_off) * size_t(hc), src_pre,
                                       size_t(nw) * size_t(hc) * sizeof(float), cudaMemcpyDeviceToHost, s()),
                       "saving super-window pre scales");
            if (save_mhc) {
                ds41_check(cudaMemcpyAsync(sp.post_host + size_t(dst_off) * size_t(hc), src_post,
                                           size_t(nw) * size_t(hc) * sizeof(float), cudaMemcpyDeviceToHost, s()),
                           "saving super-window post scales");
                ds41_check(cudaMemcpyAsync(sp.comb_host + size_t(dst_off) * comb_stride, src_comb,
                                           size_t(nw) * comb_stride * sizeof(float), cudaMemcpyDeviceToHost, s()),
                           "saving super-window mHC comb");
            }
        };

        Ds41CkvF16Cache ckv_f16_cache{sp.ckv_f16, sp.ckv_f16_cap_rows, -1, 0};
        auto finish_layer = [&](int l) {
            lap(Ds41Prof::expert);
            if ((!tp || tp->rank() == 0) && prefill_observer) {
                const uint32_t layer_done =
                    uint32_t(wpos) + uint32_t(uint64_t(total) * uint64_t(l - lo + 1) / uint64_t(cfg.n_layer));
                prefill_completed(s(), layer_done, full_total, cached);
            }
        };

        bool followed_peer = false;
        if (lo > 0) {
            const int in_relay_off = std::clamp(yoco.start_in(lo) - wpos, 0, total);
            if (in_relay_off > 0) {
                gate.follow();
                followed_peer = true;
                relay_ckv_only(incoming, false, wpos, in_relay_off);
                synchronize_blocking("waiting for incoming super-window compressed KV relay");
                lap(Ds41Prof::relay_wait);
            }
        }

        if (can_cache_pf_engram) maybe_prefetch_engram_cache(lo - 1);

        for (int l = lo; l < hi; ++l) {
            gate.check();
            const auto &w = local[l - lo];
            const int local_layer = l - lo;
            const int l_kv_off = std::clamp(yoco.start_kv(l) - wpos, 0, total);
            const int l_out_off = std::clamp(yoco.start_out(l) - wpos, 0, total);
            const int first_wi = first_active_wi(l);
            if (first_wi >= M) {
                pending_ffn_post = false;
                finish_layer(l);
                continue;
            }
            const bool layer_banked = !w.float_experts[0].p;
            const bool need_full_h_d2h = (l + 1 < hi) || (hi < cfg.n_layer);
            const int n_moe = total - l_out_off;
            int n_full_subs = 0, n_kv_subs = 0, first_moe_wi = -1, first_moe_woff = 0, first_moe_nw = 0;
            for (int wi = first_wi; wi < M; ++wi) {
                const int sub_beg = subs[size_t(wi)].first;
                const int sub_end = sub_beg + subs[size_t(wi)].second;
                if (sub_end > l_kv_off) ++n_kv_subs;
                if (sub_end > l_out_off) {
                    if (first_moe_wi < 0) {
                        first_moe_wi = wi;
                        first_moe_woff = std::max(sub_beg, l_out_off);
                        first_moe_nw = sub_end - first_moe_woff;
                    }
                    ++n_full_subs;
                }
            }
            const bool want_admit_pref =
                layer_banked && host_tier_enabled_in_bank && host_tier && host_tier->has_layer(local_layer) &&
                n_full_subs >= 2 && host_tier->safe_free_blocks(local_layer) > 0 &&
                host_tier->layer_resident(local_layer) < host_tier->layer_blocks_share(local_layer);
            const bool record_sub0_span =
                want_admit_pref && first_moe_wi >= 0 && first_moe_nw * 2 >= subs[size_t(first_moe_wi)].second;
            bool admit_pending = want_admit_pref;
            bool admit_kicked = false;
            // Declared before admit_guard so exception/cancel unwinds abort ReadPool before resuming Engram prefetch.
            Ds41EngramPrefetcher::PauseGuard admit_engram_pause;
            PrefillAdmitGuard admit_guard{host_tier_enabled_in_bank ? host_tier.get() : nullptr};
            (void)sh_span.sample(/*query_first=*/true);
            auto try_kick_admit = [&](int rem_tokens, bool block_wait) {
                if (!admit_pending) return;
                const bool was_done = wi0_routed.done("deepseek41: first sub-window's routed experts");
                if (!was_done) {
                    if (!block_wait) return;
                    wi0_routed.wait("deepseek41: first sub-window's routed experts");
                }
                admit_pending = false;
                // Re-poll prior layer's shared-expert span now that the first active sub-window completed.
                (void)sh_span.sample(/*query_first=*/true);
                const double fresh_sub0 = sub0_span.sample(/*query_first=*/false);
                // Prefer the current layer's full-width sub-window rate over cross-layer EMA (SWA vs indexer layers).
                const double sub_ms_per_tok = (fresh_sub0 > 0.0)
                                                  ? (fresh_sub0 / double(std::max(1, first_moe_nw)))
                                                  : ((sub0_span.ema_ms_per_tok > 0.0) ? sub0_span.ema_ms_per_tok : 0.008);
                const double sh_ms = cfg.n_expert_shared
                                         ? (((sh_span.ema_ms_per_tok > 0.0) ? sh_span.ema_ms_per_tok : 0.0007) *
                                            double(n_moe))
                                         : 0.0;
                // If we blocked until first_moe_wi finished, all remaining active MoE tokens are still ahead on `s()`.
                const int rem_gpu_tokens = was_done ? rem_tokens : (n_moe - first_moe_nw);
                const double rem_gpu_ms = sub_ms_per_tok * double(std::max(0, rem_gpu_tokens)) + sh_ms;
                std::vector<int> counts(size_t(E), 0);
                const int *first_ids = sp.pinned_ids + size_t(first_moe_woff) * size_t(K);
                const size_t n0_asg = size_t(first_moe_nw) * size_t(K);
                for (size_t a = 0; a < n0_asg; ++a) {
                    const int eid = first_ids[a];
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
                const int local_ranks = std::max(1, tp ? tp->local_ranks() : 1);
                const size_t cap = ds41_plan_super_admit_cap(miss.size(), rem_gpu_ms, disk_gbps,
                                                             host_tier->layer_bytes(local_layer), local_ranks);
                if (cap == 0u) return;
                std::partial_sort(miss.begin(), miss.begin() + ptrdiff_t(cap), miss.end(),
                                  [](const auto &a, const auto &b) {
                                      return a.first != b.first ? (a.first > b.first) : (a.second < b.second);
                                  });
                std::vector<int> miss_ids;
                miss_ids.reserve(cap);
                for (size_t i = 0; i < cap; ++i) miss_ids.push_back(miss[i].second);
                admit_engram_pause.pause(engram_prefetch.get());
                admit_kicked = host_tier->start_prefill_admit_free(local_layer, miss_ids);
                if (!admit_kicked) admit_engram_pause.resume();
            };

            if (sp.pipe_ready && l > lo && !h2d_pending) {
                const auto [wo0, nw0] = active_sub_slice(l, first_wi);
                kick_h2d(wo0, nw0);
            }
            if (l == lo && lo == 0 && M > 0 && row_buf[0] && row_buf[1] &&
                size_t(subs[0].second) * size_t(H) <= row_cap_elems) {
                kick_embed_pref(0, 0);
            }

            std::vector<const __half *> layer_oa_dq;
            Ds41AttnLayerCache attn_layer_cache{};
            const bool cache_kv_dq = n_kv_subs >= 2 || (n_full_subs == 1 && l_kv_off < l_out_off && l_out_off < total);
            if (sp.layer_dq && (n_full_subs >= 2 || cache_kv_dq)) {
                Ds41Prof::Clock::time_point t_dq = prof.on ? Ds41Prof::Clock::now() : Ds41Prof::Clock::time_point{};
                Ds41SlabBump layer_slab{sp.layer_dq, sp.layer_dq_bytes, 0};
                auto dequant_cached = [&](const Mat &m, const __half *&dst_h, Ds41I8Mat &dst_i8) {
                    if (!m.fmt) return;
                    if (dense_i8_eligible(m)) {
                        dst_i8 = layer_slab.try_dequant_i8(*this, m);
                        if (dst_i8) return;
                    }
                    if (__half *p = layer_slab.alloc_half(size_t(m.rows) * size_t(m.cols))) {
                        m.fmt->dequant_h(m, p, s());
                        dst_h = p;
                    }
                };
                if (n_full_subs >= 2) {
                    dequant_cached(w.ob.mat, attn_layer_cache.ob_dq, attn_layer_cache.ob_i8);
                    if (cfg.o_groups == 1) {
                        const __half *p = nullptr;
                        dequant_cached(w.oa.mat, p, attn_layer_cache.oa_i8);
                        if (p) {
                            layer_oa_dq.push_back(p);
                            attn_layer_cache.oa_dq = layer_oa_dq.data();
                        }
                    } else if (uniform_quant_oa(w, cfg)) {
                        if (oa_grouped_i8_eligible(w)) {
                            attn_layer_cache.oa_i8 = layer_slab.try_dequant_oa_grouped_i8(*this, w);
                        }
                        if (!attn_layer_cache.oa_i8) {
                            const int gw = cfg.n_heads * D / cfg.o_groups, gr = cfg.o_lora_rank;
                            const size_t g_elems = size_t(gr) * size_t(gw);
                            if (__half *contig = layer_slab.alloc_half(size_t(cfg.o_groups) * g_elems)) {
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
                    }
                    dequant_cached(w.qb.mat, attn_layer_cache.qb_dq, attn_layer_cache.qb_i8);
                    dequant_cached(w.qa.mat, attn_layer_cache.qa_dq, attn_layer_cache.qa_i8);
                }
                if (cache_kv_dq) {
                    dequant_cached(w.kv.mat, attn_layer_cache.kv_dq, attn_layer_cache.kv_i8);
                }
                sub_tick(sub_prof.attn_dq_ms, t_dq);
            }

            for (int wi = first_wi; wi < M; ++wi) {
                gate.check();
                const auto [in_woff, in_nw] = active_sub_slice(l, wi);
                const int sub_end = in_woff + in_nw;
                const int out_woff = std::max(in_woff, std::min(sub_end, l_out_off));
                const int out_nw = sub_end - out_woff;
                const int pre_n = out_woff - in_woff;
                const int in_wpos = wpos + in_woff;
                Ds41Prof::Clock::time_point t_wi = prof.on ? Ds41Prof::Clock::now() : Ds41Prof::Clock::time_point{};

                if (l == lo) {
                    if (lo == 0) {
                        const size_t emb_elems = size_t(in_nw) * H;
                        if (row_pref_kind == RowPrefKind::Embed && row_pref_wi == wi) {
                            const int b = row_pref_slot;
                            wait_row_pref();
                            ds41_check(cudaMemcpyAsync(pf.y, row_buf[b], emb_elems * sizeof(float),
                                                       cudaMemcpyHostToDevice, s()),
                                       "uploading super-window embeddings");
                            record_row_upload(b);
                            if (wi + 1 < M) {
                                kick_embed_pref(wi + 1, 1 - b);
                            } else if (l + 1 < hi && local[size_t(l + 1 - lo)].engram_gate) {
                                kick_engram_pref(l + 1, 0, 1 - b);
                            }
                        } else {
                            wait_row_pref();
                            float *emb_buf = row_stage.take(emb_elems, "deepseek41: prefill row upload");
                            embedding.gather_f32(emb_rows.data() + size_t(in_woff), size_t(in_nw), emb_buf, reference_quant);
                            ds41_check(cudaMemcpyAsync(pf.y, emb_buf, emb_elems * sizeof(float),
                                                       cudaMemcpyHostToDevice, s()),
                                       "uploading super-window embeddings");
                            record_row_upload(0);
                        }
                        if (has_img) inject_window_image_embeddings(pf_session.images, in_wpos, in_nw, pf.y);
                        ds41_broadcast_embed(pf.y, pf.h, hc, H, in_nw, s());
                        ds41_init_pre(pf.pre, hc, in_nw, s());
                        lap(Ds41Prof::embed);
                    } else {
                        if (!followed_peer) {
                            gate.follow();
                            followed_peer = true;
                        }
                        relay_buffers(incoming, false, in_wpos, in_nw, pf.h, pf.pre, tk_counts_dev(in_woff),
                                      tk_ids_dev(in_woff), pf.cand, pf.cand_stride);
                        synchronize_blocking("waiting for incoming super-window peer relay");
                        lap(Ds41Prof::relay_wait);
                        if (incoming.topk) save_topk(in_woff, in_nw);
                        if (incoming.candidates) save_cand(in_woff, in_nw);
                    }
                } else {
                    load_state(in_woff, in_nw, sp.pipe_ready, wi, l);
                    sub_tick(sub_prof.super_h2d_ms, t_wi);
                }

                if (wi + 1 == M && dspark_in_last)
                    dspark->capture_tap(l, pf.h, nullptr, dspark_keep_start - in_wpos, dspark_keep_n);

                if (pre_n > 0) {
                    const size_t pre_big_in =
                        (size_t(pre_n) * size_t(K) >= size_t(kDs41BatchAssign)) ? size_t(pf.batch_cap) * H : 0;
                    const int kv_woff = std::max(in_woff, std::min(out_woff, l_kv_off));
                    ScopedInputHalf big_in(input_half, input_half_elems, pf.batch_xh, pre_big_in);
                    run_prefill_attn_kv_only(*this, w, l, local_layer, in_wpos, pre_n,
                                             std::min(pre_n, pf.attn_chunk), pf, kv_woff - in_woff,
                                             l == yoco.cut_layer, prof.on ? &sub_prof : nullptr,
                                             &attn_layer_cache);
                }

                if (out_nw <= 0) continue;
                const int out_wpos = wpos + out_woff;
                const int out_attn_chunk = std::min(out_nw, pf.attn_chunk);
                const size_t big_in_elems =
                    (size_t(out_nw) * size_t(K) >= size_t(kDs41BatchAssign)) ? size_t(pf.batch_cap) * H : 0;
                if (l > lo) {
                    if (!cfg.is_topk_source(l) && cfg.topk_src_of[l] >= 0) load_topk(out_woff, out_nw);
                    if (cfg.is_topk_source(l) && cfg.candidate_source_layer >= 0 && l > cfg.candidate_source_layer)
                        load_cand(out_woff, out_nw);
                }
                ScopedPfView out_view(pf, pre_n, hc, H, cfg.indexer_top_k, /*shift_idx=*/(l == lo));
                {
                    ScopedInputHalf big_in(input_half, input_half_elems, pf.batch_xh, big_in_elems);
                    if (w.engram_gate) {
                        if (l_out_off != 0) throw std::logic_error("deepseek41: YOCO pruned an Engram layer");
                        const int cols = cfg.engram_cols;
                        const size_t engram_w = size_t(cols) * size_t(cfg.engram_head_dim);
                        const int eidx = cfg.engram_index(l);
                        // hashes has shape [n_engram_layers, total, cols]
                        const int64_t *layer_hashes =
                            hashes.data() + (size_t(eidx) * size_t(total) + size_t(out_woff)) * size_t(cols);
                        uint8_t *d_engram_skip = nullptr;
                        if (has_img && engram.is_open()) {
                            d_engram_skip = ensure_engram_skip(size_t(out_nw));
                            ds41_check(cudaMemcpyAsync(d_engram_skip, img_mask.data() + size_t(out_woff), size_t(out_nw),
                                                       cudaMemcpyHostToDevice, s()),
                                       "uploading super-window Engram image skip mask");
                        }
                        const bool pre_dq = dequant_once(w.engram.mat);
                        const size_t eff_q = size_t(std::min(out_nw, out_attn_chunk)) * heads * D;
                        if (wi == 0 && prefetched_cache_eidx == eidx) {
                            engram_prefetch->wait(eidx);
                            prefetched_cache_eidx = -1;
                        }
                        if (size_t(out_nw) * engram_w <= eff_q && size_t(hc + 1) * H <= eff_q) {
                            const size_t eng_elems = size_t(out_nw) * engram_w;
                            if (row_pref_kind == RowPrefKind::Engram && row_pref_layer == l && row_pref_wi == wi) {
                                const int b = row_pref_slot;
                                wait_row_pref();
                                ds41_check(cudaMemcpyAsync(pf.q, row_buf[b], eng_elems * sizeof(float),
                                                           cudaMemcpyHostToDevice, s()),
                                           "uploading super-window Engram rows");
                                record_row_upload(b);
                                if (wi + 1 < M) kick_engram_pref(l, wi + 1, 1 - b);
                            } else if (row_buf[0] && row_buf[1] && eng_elems <= row_cap_elems) {
                                wait_row_pref();
                                row_stage.copied.wait("deepseek41: prefill row upload");
                                engram.gather_f32(layer_hashes, size_t(out_nw) * size_t(cols), row_buf[0], reference_quant);
                                ds41_check(cudaMemcpyAsync(pf.q, row_buf[0], eng_elems * sizeof(float),
                                                           cudaMemcpyHostToDevice, s()),
                                           "uploading super-window Engram rows");
                                record_row_upload(0);
                                if (wi + 1 < M) kick_engram_pref(l, wi + 1, 1);
                            } else {
                                wait_row_pref();
                                float *eng_buf = row_stage.take(eng_elems, "deepseek41: prefill row upload");
                                engram.gather_f32(layer_hashes, size_t(out_nw) * size_t(cols), eng_buf, reference_quant);
                                ds41_check(cudaMemcpyAsync(pf.q, eng_buf, eng_elems * sizeof(float),
                                                           cudaMemcpyHostToDevice, s()),
                                           "uploading super-window Engram rows");
                                record_row_upload(0);
                            }
                            const int eng_step = int(std::min<size_t>(size_t(out_nw), eff_q / (size_t(hc + 1) * H)));
                            for (int d = 0; d < out_nw; d += eng_step) {
                                const int nd = std::min(eng_step, out_nw - d);
                                project_with_dequant(w.engram.mat, pf.q + size_t(d) * engram_w, pf.attended, nd, pre_dq);
                                ds41_engram_apply(pf.h + size_t(d) * h_stride, pf.attended, w.engram_gate, hc, H,
                                                  cfg.rms_eps, nd, s(), d_engram_skip ? d_engram_skip + d : nullptr);
                            }
                        } else {
                            wait_row_pref();
                            for (int d = 0; d < out_nw; d += chunk) {
                                const int nd = std::min(chunk, out_nw - d), count = nd * cols;
                                const size_t elems = size_t(count) * size_t(cfg.engram_head_dim);
                                float *eng_buf = row_stage.take(elems, "deepseek41: prefill row upload");
                                engram.gather_f32(layer_hashes + size_t(d) * size_t(cols), count, eng_buf, reference_quant);
                                ds41_check(cudaMemcpyAsync(engram_input, eng_buf, elems * sizeof(float),
                                                           cudaMemcpyHostToDevice, s()),
                                           "uploading super-window Engram rows");
                                record_row_upload(0);
                                project_with_dequant(w.engram.mat, engram_input, engram_output, nd, pre_dq);
                                ds41_engram_apply(pf.h + size_t(d) * h_stride, engram_output, w.engram_gate, hc, H,
                                                  cfg.rms_eps, nd, s(), d_engram_skip ? d_engram_skip + d : nullptr);
                            }
                        }
                        lap(Ds41Prof::embed);
                        sub_tick(sub_prof.engram_ms, t_wi);
                        if (wi + 1 == M) maybe_prefetch_engram_cache(l);
                    } else if (prof.on) {
                        t_wi = Ds41Prof::Clock::now();
                    }
                    if (vram_tk && cfg.kv_src_of[size_t(l)] >= 0) {
                        attn_layer_cache.topk_counts = sp.dev_tk_counts + size_t(out_woff);
                        attn_layer_cache.topk_ids = sp.dev_tk_ids + size_t(out_woff) * size_t(cfg.indexer_top_k);
                    }
                    if (first_moe_wi >= 0 && wi > first_moe_wi)
                        try_kick_admit(/*rem_tokens=*/total - out_woff, /*block_wait=*/false);
                    if (wi == first_moe_wi && record_sub0_span) sub0_span.begin(s(), first_moe_nw);
                    run_prefill_attn_sublayer(*this, w, l, local_layer, out_wpos, out_nw, out_attn_chunk, pf,
                                              prof.on ? &sub_prof : nullptr,
                                              ckv_f16_cache.buf ? &ckv_f16_cache : nullptr,
                                              &attn_layer_cache);
                    if (prof.on) t_wi = Ds41Prof::Clock::now();
                }

                if (cfg.is_topk_source(l)) save_topk(out_woff, out_nw);
                if (l == cfg.candidate_source_layer) save_cand(out_woff, out_nw);

                if (!layer_banked) {
                    run_prefill_float_moe_sublayer(*this, w, l, out_wpos, out_nw, pf);
                } else {
                    __half *ffn_xh = sp.whole_xh + size_t(out_woff) * size_t(H);
                    prepare_into(w.ffn, pf.h, pf.pre, pf.y, pf.mix, pf.post, pf.comb, out_nw, false, ffn_xh, pf.h_ss);
                    project_with_half_in(w.router.mat, pf.y, ffn_xh, pf.route_scores, out_nw);
                    moe_common::route_sqrt_softplus(pf.route_scores, w.router_bias, pf.ids,
                                                    sp.whole_weights + size_t(out_woff) * size_t(K), E, K,
                                                    cfg.expert_weights_norm, cfg.expert_weights_scale, s(), out_nw);
                    ds41_check(cudaMemcpyAsync(sp.pinned_ids + size_t(out_woff) * size_t(K), pf.ids,
                                               size_t(out_nw) * size_t(K) * sizeof(int), cudaMemcpyDeviceToHost, s()),
                               "reading super-window routed experts");
                    if (wi == first_moe_wi && want_admit_pref) {
                        if (record_sub0_span) sub0_span.end(s());
                        wi0_routed.record(s(), "deepseek41: first sub-window's routed experts");
                    }
                    if (wi + 1 == M)
                        ds41_check(cudaEventRecord(route_ev.get(), s()), "recording super-window router event");
                }
                if (need_full_h_d2h) save_state(out_woff, 0, out_nw, layer_banked, sp.pipe_ready, wi, l);
                else if (do_sample && wi + 1 == M) save_state(total - 1, out_nw - 1, 1, layer_banked, false, wi, l);
                if (layer_banked) sub_tick(sub_prof.super_d2h_ms, t_wi);
                if (first_moe_wi >= 0 && wi > first_moe_wi)
                    try_kick_admit(/*rem_tokens=*/total - (out_woff + out_nw),
                                   /*block_wait=*/wi >= first_moe_wi + 2 || wi + 1 == M);
            }

            if (layer_banked && n_moe > 0) {
                Ds41Prof::Clock::time_point t_sh = prof.on ? Ds41Prof::Clock::now() : Ds41Prof::Clock::time_point{};
                if (cfg.n_expert_shared) {
                    const bool record_sh_span = (n_full_subs >= 2 && n_moe >= 256);
                    if (record_sh_span) sh_span.begin(s(), n_moe);
                    run_prefill_shared_expert_whole(*this, w, l, n_moe, sp.whole_xh + size_t(l_out_off) * size_t(H),
                                                    sp.whole_y + size_t(l_out_off) * size_t(H), pf);
                    if (record_sh_span) sh_span.end(s());
                } else if (!sp.use_down_b) {
                    ds41_check(cudaMemsetAsync(sp.whole_y + size_t(l_out_off) * size_t(H), 0,
                                               size_t(n_moe) * size_t(H) * sizeof(float), s()),
                               "clearing super-window MoE accumulator");
                }
                sub_tick(sub_prof.shared_exp_ms, t_sh);
            }
            if (admit_kicked) {
                host_tier->finish_prefill_admit_free();
                admit_engram_pause.resume();
            }
            if (row_pref_kind == RowPrefKind::None && l + 1 < hi && local[size_t(l + 1 - lo)].engram_gate) {
                const int next_eidx = cfg.engram_index(l + 1);
                if (prefetched_cache_eidx == next_eidx && engram_prefetch && engram_prefetch->is_done(next_eidx)) {
                    engram_prefetch->wait(next_eidx);
                    prefetched_cache_eidx = -1;
                }
                const int slot = (row_stage.copied.busy() && !sp.row_alt.copied.busy()) ? 1 : 0;
                kick_engram_pref(l + 1, 0, slot);
            }
            if (layer_banked && n_moe > 0) {
                Ds41Prof::Clock::time_point t_moe = prof.on ? Ds41Prof::Clock::now() : Ds41Prof::Clock::time_point{};
                bool unused_xh_pending = false;
                run_prefill_routed_moe_lots(*this, l, local_layer, wpos + l_out_off, n_moe, cached,
                                            /*allow_cpu_lane=*/false,
                                            sp.pinned_ids + size_t(l_out_off) * size_t(K),
                                            sp.whole_xh + size_t(l_out_off) * size_t(H),
                                            sp.use_down_b ? (sp.whole_down_b + size_t(l_out_off) * size_t(K) * size_t(H))
                                                          : nullptr,
                                            sp.whole_y + size_t(l_out_off) * size_t(H),
                                            sp.whole_weights + size_t(l_out_off) * size_t(K),
                                            pf, borrow, gate, unused_xh_pending);
                sub_tick(sub_prof.routed_moe_ms, t_moe);
                pending_ffn_post = true;
            } else {
                pending_ffn_post = false;
            }
            finish_layer(l);
        }

        wait_row_pref();
        wait_d2h();
        if (h2d_pending) {
            h2d_worker->wait();
            sp.in_done.before(s(), "deepseek41: super-window hidden states to the card");
            h2d_pending = false;
        }

        gate.commit();
        pf.cpu_out.copied.wait("deepseek41: CPU prefill outputs");
        if (cpu_exec) cpu_exec->park();

        if (hi < cfg.n_layer) {
            const int out_relay_off = std::clamp(yoco.start_in(hi) - wpos, 0, total);
            if (out_relay_off > 0) relay_ckv_only(outgoing, true, wpos, out_relay_off);
            for (int wi = first_active_wi(hi); wi < M; ++wi) {
                const auto [r_woff, r_nw] = active_sub_slice(hi, wi);
                const int sub_wpos = wpos + r_woff;
                load_state(r_woff, r_nw, /*use_pipe=*/false, wi);
                if (outgoing.topk) load_topk(r_woff, r_nw);
                if (outgoing.candidates) load_cand(r_woff, r_nw);
                relay_buffers(outgoing, true, sub_wpos, r_nw, pf.h, pf.pre, tk_counts_dev(r_woff),
                              tk_ids_dev(r_woff), pf.cand, pf.cand_stride);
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
            load_state(total - 1, 1, /*use_pipe=*/false, M - 1);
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
        record_cached(ids, uint32_t(wpos), total, yoco.min_swa_retained(wpos, total));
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
        drain_super_streams();
        finish_prefill_cancel(gate.broadcast);
        throw;
    } catch (...) {
        valid = false;
        first_logits_ready = false;
        clear_session_state();
        if (tp) tp->shutdown();
        drain_super_streams();
        const bool drained = drain_streams();
        super_pf_work.reset();
        if (!drained || tp) unusable = true;
        throw;
    }
    return next_out;
}

}  // namespace tqllm
