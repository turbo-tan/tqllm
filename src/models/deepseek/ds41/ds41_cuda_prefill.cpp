#include "ds41_cuda_impl.hpp"
#include "ds41_dspark.hpp"

#include "common_kernels.cuh"
#include "device_free_cuda.hpp"
#include "ds41_kernels.cuh"
#include "expert_heat_policy.hpp"
#include "moe_common.cuh"
#include "prefill_observer_cuda.hpp"
#include "quant_kernels.cuh"
#include "tp_comm.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace tqllm {
using namespace tqllm_cuda;

namespace {
void swiglu_clamp_rows(const float *g, const float *u, float *out, int rows, int width, float limit, cudaStream_t s) {
    if (rows <= 0 || width <= 0) return;
    const int step = std::max(1, std::numeric_limits<int>::max() / width);
    for (int d = 0; d < rows; d += step) {
        const int nd = std::min(step, rows - d);
        ds41_swiglu_clamp_f32_to_f32(g + size_t(d) * width, u + size_t(d) * width, out + size_t(d) * width,
                                     nd * width, limit, s);
    }
}
void swiglu_clamp_rows_half(const float *g, const float *u, __half *out, int rows, int width, float limit, cudaStream_t s) {
    if (rows <= 0 || width <= 0) return;
    const int step = std::max(1, std::numeric_limits<int>::max() / width);
    for (int d = 0; d < rows; d += step) {
        const int nd = std::min(step, rows - d);
        ds41_swiglu_clamp_f32_to_half(g + size_t(d) * width, u + size_t(d) * width, out + size_t(d) * width,
                                      nd * width, limit, s);
    }
}
}  // namespace

Ds41PrefillWork &Ds41Cuda::ensure_prefill_work(int win_cap, int cand_stride) {
    if (prefill_work_fits(win_cap, cand_stride)) {
        pf_work->cand_stride = cand_stride;
        return *pf_work;
    }
    pf_work.reset();
    const int H = cfg.hidden, hc = cfg.hc_mult, F = cfg.ff_exp, K = cfg.n_experts_used, E = cfg.n_experts;
    const int D = cfg.head_dim;
    const int max_slots = bank->slots();
    const Ds41PrefillLayout layout = ds41_prefill_layout(work_shape(), win_cap);
    auto w = std::make_unique<Ds41PrefillWork>();
    w->stream = s();
    w->miss_stream = bank_miss_stream;
    w->win_cap = win_cap;
    w->cand_stride = cand_stride;
    w->batch_cap = layout.batch_cap;
    w->tiles_cap = layout.tiles_cap;
    w->attn_chunk = layout.attn_chunk;
    w->h = w->alloc(size_t(win_cap) * hc * H);
    w->pre = w->alloc(size_t(win_cap) * hc);
    w->post = w->alloc(size_t(win_cap) * hc);
    w->comb = w->alloc(size_t(win_cap) * hc * hc);
    w->mix = w->alloc(size_t(win_cap) * hc * (2 + hc));
    w->y = w->alloc(size_t(win_cap) * H);
    w->qr = w->alloc(size_t(win_cap) * cfg.q_lora_rank);
    w->kv = w->alloc(size_t(win_cap) * D);
    w->route_scores = w->alloc(size_t(win_cap) * E);
    w->iw = w->alloc(size_t(win_cap) * cfg.indexer_heads);
    // q+attended (attention + shared expert) and down_b (routed expert scatter/sum) have disjoint same-stream lifetimes.
    uint8_t *shared_buf = w->alloc<uint8_t>(layout.shared_bytes);
    w->q = layout.q_bytes ? reinterpret_cast<float *>(shared_buf) : nullptr;
    w->attended = layout.q_bytes ? reinterpret_cast<float *>(shared_buf + layout.q_pitch) : nullptr;
    if (layout.alias_q) {
        // o_mid, group_in and group_out are only live inside attention_output_at after sparse_attn finishes reading q.
        w->o_mid = layout.o_mid_elems ? reinterpret_cast<float *>(shared_buf) : nullptr;
        w->group_in = layout.gin_elems ? reinterpret_cast<float *>(shared_buf + layout.o_mid_pitch) : nullptr;
        w->group_out = layout.gout_elems ? reinterpret_cast<float *>(shared_buf + layout.o_mid_pitch + layout.gin_pitch) : nullptr;
    } else {
        w->o_mid = w->alloc(layout.o_mid_elems);
        w->group_in = layout.gin_elems ? w->alloc(layout.gin_elems) : nullptr;
        w->group_out = layout.gout_elems ? w->alloc(layout.gout_elems) : nullptr;
    }
    w->xh_halfs = size_t(win_cap) * H;
    w->xh = w->alloc<__half>(w->xh_halfs);
    w->down_b = layout.down_bytes ? reinterpret_cast<__nv_bfloat16 *>(shared_buf) : nullptr;
    w->ids = w->alloc<int>(size_t(win_cap) * K);
    w->weights = w->alloc(size_t(win_cap) * K);
    w->topk_ids = w->alloc<int>(size_t(win_cap) * cfg.indexer_top_k);
    w->topk_counts = w->alloc<int>(size_t(win_cap));
    const int alloc_cand = ds41_alloc_candidate_stride(block_stride, cand_stride);
    w->cand_bytes = alloc_cand ? size_t(win_cap) * size_t(alloc_cand) : 0;
    w->cand = w->cand_bytes ? w->alloc<uint8_t>(w->cand_bytes) : nullptr;
    w->batch_xh = w->alloc<__half>(size_t(w->batch_cap) * H);
    const size_t slab_bytes = layout.bg_b + layout.bu_b + layout.ba_b + layout.bd_b;
    w->batch_slab = w->alloc<uint8_t>(slab_bytes);
    w->batch_slab_halfs = slab_bytes / sizeof(__half);
    w->batch_gate_b = reinterpret_cast<__nv_bfloat16 *>(w->batch_slab);
    w->batch_up_b = reinterpret_cast<__nv_bfloat16 *>(w->batch_slab + layout.bg_b);
    w->batch_act = reinterpret_cast<__half *>(w->batch_slab + layout.bg_b + layout.bu_b);
    w->batch_down_b = reinterpret_cast<__nv_bfloat16 *>(w->batch_slab + layout.bg_b + layout.bu_b + layout.ba_b);
    for (int b = 0; b < 2; ++b) {
        w->d_counts[b] = w->alloc<int>(size_t(max_slots));
        w->d_tok_of[b] = w->alloc<int>(size_t(w->batch_cap));
        w->d_asg_of[b] = w->alloc<int>(size_t(w->batch_cap));
    }
    w->d_tiles = w->alloc<int2>(size_t(w->tiles_cap));
    if (H % 128 == 0) {
        const size_t mb = mmq_act_bytes(w->batch_cap, H);
        w->mq_x = w->alloc<uint8_t>(mb);
        w->mq_x_halfs = mb / sizeof(__half);
    }
    if (F % 128 == 0) {
        const size_t mb = mmq_act_bytes(w->batch_cap, F);
        w->mq_a = w->alloc<uint8_t>(mb);
        w->mq_a_halfs = mb / sizeof(__half);
    }
    for (int b = 0; b < 2; ++b) {
        ds41_check(cudaEventCreateWithFlags(&w->meta_ev[b], cudaEventDisableTiming), "creating prefill metadata event");
        ds41_check(cudaEventCreateWithFlags(&w->meta_done[b], cudaEventDisableTiming), "creating prefill metadata done event");
    }
    ds41_check(cudaMallocHost(reinterpret_cast<void **>(&w->pinned_all_ids), size_t(win_cap) * K * sizeof(int)),
               "allocating pinned layer-major routed IDs");
    w->buckets.resize(static_cast<size_t>(E));
    pf_work = std::move(w);
    return *pf_work;
}

Ds41PrefillBorrow Ds41Cuda::acquire_prefill_work(int win_cap, int cand_stride) {
    Ds41PrefillBorrow out;
    out.is_borrowed.assign(local.size(), 0);
    if (!bank) return out;
    for (int l = 0; l < int(local.size()); ++l) bank->queue_refill(l, {});  // a new prompt supersedes the last refill

    if (pf_work && !prefill_work_fits(win_cap, cand_stride)) pf_work.reset();
    const int alloc_cand = ds41_alloc_candidate_stride(block_stride, cand_stride);
    const size_t need_work = prefill_work_fits(win_cap, cand_stride) ? 0 : work_bytes_for(win_cap, alloc_cand);
    std::vector<size_t> planned_bytes(local.size(), 0);
    std::vector<uint8_t> built(local.size(), 0);
    size_t unbuilt_bytes = 0, max_temp_bank = 0;
    for (size_t l = 0; l < local.size(); ++l) {
        if (!layer_slot_bytes[l] || !layer_planned_slots[l]) continue;
        planned_bytes[l] = layer_slot_bytes[l] * size_t(layer_planned_slots[l]) + kExpertBankMaxPadding;
        built[l] = bank->bank_ready(int(l)) ? 1 : 0;
        if (!built[l]) unbuilt_bytes += planned_bytes[l];
        const int temp_slots = std::min(layer_planned_slots[l], temp_bank_slots());
        max_temp_bank = std::max(max_temp_bank, layer_slot_bytes[l] * size_t(temp_slots) + kExpertBankMaxPadding);
    }
    const size_t free_now = device_free_bytes();
    const size_t effective_free = free_now > unbuilt_bytes ? free_now - unbuilt_bytes : 0;
    if (!force_borrow && effective_free >= need_work + kDs41BorrowSpare) return out;

    // Need temporary room for pf_work + one temporary bank while keeping VRAM safe.
    const size_t need_with_temp = need_work + max_temp_bank + kDs41BorrowSpare;
    const size_t deficit = force_borrow ? SIZE_MAX
                                        : (need_with_temp > effective_free ? need_with_temp - effective_free : 0);

    // On cold start, keep enough unbuilt layers on temporary banks instead of building full banks under pf_work.
    out.unbuilt_borrowed = ds41_select_unbuilt_borrow(planned_bytes, built, deficit);
    size_t covered = 0;
    for (int l : out.unbuilt_borrowed) {
        out.is_borrowed[size_t(l)] = 1;
        covered += planned_bytes[size_t(l)];
    }

    const size_t rem_release = deficit > covered ? deficit - covered : 0;
    if (force_borrow || rem_release > 0 || free_now < need_work + max_temp_bank + kDs41BorrowSpare) {
        const size_t raw_deficit = (need_work + max_temp_bank + kDs41BorrowSpare > free_now)
                                       ? (need_work + max_temp_bank + kDs41BorrowSpare - free_now) : 0;
        const size_t ask_release = std::max(rem_release, raw_deficit);
        Ds41BankHooks hooks;
        hooks.lru_layers = [this] { return bank->banks_lru(); };
        hooks.bank_bytes = [this](int l) { return bank->bank_bytes(l); };
        hooks.free_bytes = [] { return device_free_bytes(); };
        hooks.hot_residents = [this](int l) { return bank->hot_resident_experts(l); };
        hooks.release_bank = [this](int l) { bank->release_bank(l); };
        hooks.refill_cap = [this](int l) {
            return (size_t(l) < layer_planned_slots.size() && layer_planned_slots[size_t(l)] > 0)
                       ? layer_planned_slots[size_t(l)] : bank->slots(l);
        };
        hooks.reload = [this](int l, const std::vector<int> &merged) {
            seed_refill(l, merged);
            return bank->bank_ready(l);
        };
        out.ledger = std::make_unique<BankLedger>(ds41_ledger_ops(out.hot, std::move(hooks)));
        const auto lru = bank->banks_lru();
        size_t lru_bytes = 0;
        for (int l : lru) lru_bytes += bank->bank_bytes(l);
        if (lru_bytes > 0) {
            const size_t clamped_release = std::min(ask_release, lru_bytes);
            const auto lent = out.ledger->borrow(clamped_release, force_borrow ? BorrowMode::All : BorrowMode::Auto, 0,
                                                 need_work + max_temp_bank, {}, kDs41BorrowSpare);
            for (int l : lent) out.is_borrowed[size_t(l)] = 1;
        }
    }
    out.release_work_after = !out.unbuilt_borrowed.empty() ||
                             (out.ledger && !out.ledger->borrowed_layers().empty());
    return out;
}

void Ds41Cuda::release_prefill_borrow(Ds41PrefillBorrow &borrow, bool allow_refill) {
    // the prefill may dip below the fit target for its buffers; the decode after it keeps the target free
    const bool tight = pf_work && device_free_bytes() < decode_keep_free;
    if (borrow.release_work_after || tight) {
        pf_work.reset();
        if (borrow.ledger && borrow.ledger->state() == BankLedger::State::Borrowed)
            borrow.ledger->buffers_released();
    }
    if (!allow_refill || !bank) {
        borrow = Ds41PrefillBorrow{};
        return;
    }
    if (borrow.ledger && borrow.ledger->state() == BankLedger::State::BuffersReleased) {
        borrow.ledger->refill();
    }
    // Rebuild unbuilt borrowed layers with immediate hot seed + background queue for remaining slots.
    for (int l : borrow.unbuilt_borrowed) {
        if (bank->bank_ready(l)) continue;
        const auto tit = borrow.hot->tail.find(l);
        if (tit == borrow.hot->tail.end() || tit->second.empty()) continue;
        try {
            seed_refill(l, tit->second);
        } catch (const std::exception &) {
            break;  // falls back to lazy rebuild on first decode step
        }
    }
    borrow = Ds41PrefillBorrow{};
}

// A prefill that cannot get its memory fails on this rank only: the peers are already past the lockstep call and would
// wait on the relay, so the split link goes down instead (as a failure inside a window does).
void Ds41Cuda::fail_prefill_setup(Ds41PrefillBorrow &borrow) {
    if (tp) {
        unusable = true;
        tp->shutdown();  // first: the cleanup below may fail too
    }
    valid = false;
    first_logits_ready = false;
    cached_tokens.clear();
    cached_images.clear();
    pending_images.clear();
    pending_async_promotes.clear();
    release_prefill_borrow(borrow, /*allow_refill=*/false);
}

// Refill of lent banks while this rank waits: a failure (out of memory, an unreadable shard) drops the rest of the queue
// and leaves those experts to their misses; it never fails the token or the split.
int Ds41Cuda::drip_refill_quietly(size_t budget) {
    if (!bank) return 0;
    if (drip_timing_pending && drip_t0 && drip_t1) {
        const cudaError_t q = cudaEventQuery(drip_t1.get());
        if (q == cudaSuccess) {
            float ms = 0.f;
            if (cudaEventElapsedTime(&ms, drip_t0.get(), drip_t1.get()) == cudaSuccess && ms > 0.01f && drip_pending_bytes > 0) {
                const double rate = double(drip_pending_bytes) / (double(ms) * 1000.0);
                drip_bw_bpus = drip_bw_bpus > 0.0 ? (0.75 * drip_bw_bpus + 0.25 * rate) : rate;
            }
            drip_timing_pending = false;
            drip_pending_bytes = 0;
        } else if (q != cudaErrorNotReady) {
            (void)cudaGetLastError();
            drip_timing_pending = false;
            drip_pending_bytes = 0;
        }
    }
    if (!bank->refill_queued() || !budget) return 0;
    try {
        const uint64_t bytes_before = bank->stats().pf_copy_bytes;
        bool started_gpu_timer = false;
        if (host_tier_enabled_in_bank && bank_miss_stream && !drip_timing_pending) {
            if (!drip_t0) {
                cudaEvent_t ev = nullptr;
                if (cudaEventCreate(&ev) == cudaSuccess) drip_t0.reset(ev);
                else (void)cudaGetLastError();
            }
            if (!drip_t1) {
                cudaEvent_t ev = nullptr;
                if (cudaEventCreate(&ev) == cudaSuccess) drip_t1.reset(ev);
                else (void)cudaGetLastError();
            }
            if (drip_t0 && drip_t1) {
                if (cudaEventRecord(drip_t0.get(), bank_miss_stream) == cudaSuccess) started_gpu_timer = true;
                else (void)cudaGetLastError();
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        const int n = bank->drip_refill(budget);
        const uint64_t moved = bank->stats().pf_copy_bytes - bytes_before;
        if (n > 0 && moved > 0) {
            if (started_gpu_timer) {
                if (cudaEventRecord(drip_t1.get(), bank_miss_stream) == cudaSuccess) {
                    drip_pending_bytes = moved;
                    drip_timing_pending = true;
                } else {
                    (void)cudaGetLastError();
                }
            } else if (!host_tier_enabled_in_bank) {
                const double dt_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                if (dt_us > 10.0) {
                    const double rate = double(moved) / dt_us;
                    drip_bw_bpus = drip_bw_bpus > 0.0 ? (0.75 * drip_bw_bpus + 0.25 * rate) : rate;
                }
            }
        }
        return n;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "deepseek41: bank refill stopped: %s\n", e.what());
        for (int l = 0; l < int(local.size()); ++l) bank->queue_refill(l, {});
        return 0;
    }
}

void Ds41Cuda::seed_refill(int l, const std::vector<int> &experts) {
    const size_t seed_n = std::min<size_t>(experts.size(), size_t(kDs41RefillSeedSlots));
    bank->prepare_for_compute(l, std::vector<int>(experts.begin(), experts.begin() + long(seed_n)));
    if (seed_n < experts.size()) bank->queue_refill(l, std::vector<int>(experts.begin() + long(seed_n), experts.end()));
}

uint32_t Ds41Cuda::prefill_layer_major_window(const uint32_t *ids, int wpos, int n, int widx, bool do_sample,
                                              uint32_t cached, uint32_t full_total, Ds41PrefillWork &pf,
                                              Ds41PrefillBorrow &borrow) {
    const int H = cfg.hidden, hc = cfg.hc_mult, F = cfg.ff_exp, K = cfg.n_experts_used, E = cfg.n_experts;
    const int D = cfg.head_dim, heads = cfg.n_heads;
    const int attn_chunk = std::min(n, pf.attn_chunk);
    const int dspark_total_end = std::max(int(full_total), wpos + n);
    const int dspark_keep_from = dspark ? std::max(0, dspark_total_end - dspark->ring_cap()) : dspark_total_end;
    const int dspark_keep_start = std::max(wpos, dspark_keep_from);
    const int dspark_keep_n = dspark ? std::max(0, (wpos + n) - dspark_keep_start) : 0;
    const int dspark_keep_off = dspark_keep_start - wpos;
    auto &buckets = pf.buckets;
    uint32_t next_out = 0;
    Ds41CancelGate gate{tp.get(), true};
    try {
        std::vector<uint8_t> img_mask;
        const bool has_img = pf_session.active && build_window_image_mask(pf_session.images, wpos, n, img_mask);
        if (prof.on) prof.begin_chunk(cache_stats(), bank ? bank->host_tier() : nullptr);
        pending_async_promotes.clear();
        valid = false;
        if (wpos == 0) history.clear();
        if (lo == 0) {
            gate.check();
            std::vector<int64_t> rows(static_cast<size_t>(n));
            for (int t = 0; t < n; ++t) rows[size_t(t)] = (has_img && img_mask[size_t(t)]) ? -1 : int64_t(ids[t]);
            const size_t emb_elems = size_t(n) * H;
            float *emb_buf = ensure_pinned_rows(emb_elems);
            embedding.gather_f32(rows.data(), size_t(n), emb_buf, reference_quant);
            ds41_check(cudaMemcpyAsync(pf.y, emb_buf, emb_elems * sizeof(float),
                                      cudaMemcpyHostToDevice, s()), "uploading layer-major embeddings");
            ds41_check(cudaEventRecord(rows_done.get(), s()), "recording layer-major embedding upload");
            if (has_img) inject_window_image_embeddings(pf_session.images, wpos, n, pf.y);
            ds41_broadcast_embed(pf.y, pf.h, hc, H, n, s());
            ds41_init_pre(pf.pre, hc, n, s());
            lap(Ds41Prof::embed);
        } else {
            gate.follow();
            relay_buffers(incoming, false, wpos, n, pf.h, pf.pre, pf.topk_counts, pf.topk_ids, pf.cand, pf.cand_stride);
            synchronize_blocking("waiting for incoming prefill peer relay");
            lap(Ds41Prof::relay_wait);
        }

        const std::vector<int64_t> hashes = advance_engram_hashes(ids, n, has_img ? img_mask.data() : nullptr);
        // Destroyed BEFORE `hashes` so any background prefill Engram gather drains before `hashes` goes out of scope.
        struct PrefillEngramDrainGuard {
            Ds41EngramPrefetcher *pf = nullptr;
            ~PrefillEngramDrainGuard() {
                if (pf) pf->drain();
            }
        } pf_engram_drain{engram_prefetch.get()};

        const int eng_cols = cfg.engram_cols;
        const size_t eng_w = size_t(eng_cols) * size_t(cfg.engram_head_dim);
        const size_t eng_eff_q = size_t(std::min(n, attn_chunk)) * heads * D;
        const bool can_async_pf_engram = engram_prefetch && engram.is_open() && !hashes.empty() &&
                                         eng_w > 0 && size_t(n) * eng_w <= eng_eff_q && size_t(hc + 1) * H <= eng_eff_q;
        std::vector<int> pf_engram_layers;
        if (can_async_pf_engram) {
            for (int l = lo; l < hi; ++l)
                if (local[size_t(l - lo)].engram_gate && cfg.engram_index(l) >= 0) pf_engram_layers.push_back(l);
        }
        size_t next_pf_eng = 0;
        int prefetched_eidx = -1;
        float *prefetched_eng_buf = nullptr;
        auto maybe_prefetch_engram = [&](int cur_layer) {
            if (!can_async_pf_engram || prefetched_eidx >= 0) return;
            while (next_pf_eng < pf_engram_layers.size() && pf_engram_layers[next_pf_eng] <= cur_layer) ++next_pf_eng;
            if (next_pf_eng >= pf_engram_layers.size()) return;
            const int target_l = pf_engram_layers[next_pf_eng];
            // Launch 1..2 layers ahead so Engram NVMe reads overlap preceding layer GPU+CPU work while
            // ensuring the prior rows_done upload has long since completed.
            if (target_l > cur_layer + 2) return;
            const int eidx = cfg.engram_index(target_l);
            const size_t eng_elems = size_t(n) * eng_w;
            float *buf = ensure_pinned_rows(eng_elems);
            const int64_t *layer_hashes = hashes.data() + size_t(eidx) * size_t(n) * size_t(eng_cols);
            engram_prefetch->start({{eidx, layer_hashes, size_t(n) * size_t(eng_cols), buf}}, reference_quant);
            prefetched_eidx = eidx;
            prefetched_eng_buf = buf;
            ++next_pf_eng;
        };

        uint8_t *d_engram_skip = nullptr;
        if (has_img && engram.is_open()) {
            d_engram_skip = ensure_engram_skip(size_t(n));
            ds41_check(cudaMemcpyAsync(d_engram_skip, img_mask.data(), size_t(n),
                                      cudaMemcpyHostToDevice, s()), "uploading layer-major Engram image skip mask");
        }

        struct ScopedInputHalf {
            __half *&ptr;
            size_t &elems;
            __half *saved_ptr;
            size_t saved_elems;
            ScopedInputHalf(__half *&p, size_t &e, __half *alt, size_t alt_e)
                : ptr(p), elems(e), saved_ptr(p), saved_elems(e) {
                if (alt && alt_e > e) { ptr = alt; elems = alt_e; }
            }
            ~ScopedInputHalf() { ptr = saved_ptr; elems = saved_elems; }
        };

        for (int l = lo; l < hi; ++l) {
            gate.check();
            const auto &w = local[l - lo];
            const int local_layer = l - lo;
            // DSpark taps the uniform stream mean ENTERING each target layer (before layer l runs).
            if (dspark_keep_n > 0) dspark->capture_tap(l, pf.h, nullptr, dspark_keep_off, dspark_keep_n);
            // Activate only when n * K >= kDs41BatchAssign so GEMM batching depends solely on n, never on retained pf_work size.
            const size_t big_in_elems = (size_t(n) * size_t(K) >= size_t(kDs41BatchAssign)) ? size_t(pf.batch_cap) * H : 0;
            {
            // Reuse pf.batch_xh (dead outside the routed expert lot loop) so dense prefill GEMMs run in one full batch.
            ScopedInputHalf big_in(input_half, input_half_elems, pf.batch_xh, big_in_elems);
            if (w.engram_gate) {
                const int cols = cfg.engram_cols;
                const size_t engram_w = size_t(cols) * size_t(cfg.engram_head_dim);
                const int eidx = cfg.engram_index(l);
                const int64_t *layer_hashes = hashes.data() + size_t(eidx) * size_t(n) * cols;
                const bool pre_dq = dequant_once(w.engram.mat);
                const size_t eff_q = size_t(std::min(n, attn_chunk)) * heads * D;
                if (size_t(n) * engram_w <= eff_q && size_t(hc + 1) * H <= eff_q) {
                    const size_t eng_elems = size_t(n) * engram_w;
                    float *eng_buf = nullptr;
                    if (prefetched_eidx == eidx && prefetched_eng_buf) {
                        engram_prefetch->wait(eidx);
                        eng_buf = prefetched_eng_buf;
                        prefetched_eidx = -1;
                        prefetched_eng_buf = nullptr;
                    } else {
                        eng_buf = ensure_pinned_rows(eng_elems);
                        engram.gather_f32(layer_hashes, size_t(n) * cols, eng_buf, reference_quant);
                    }
                    ds41_check(cudaMemcpyAsync(pf.q, eng_buf, eng_elems * sizeof(float),
                                              cudaMemcpyHostToDevice, s()), "uploading layer-major Engram rows");
                    ds41_check(cudaEventRecord(rows_done.get(), s()), "recording layer-major Engram upload");
                    const int eng_step = int(std::min<size_t>(size_t(n), eff_q / (size_t(hc + 1) * H)));
                    for (int d = 0; d < n; d += eng_step) {
                        const int nd = std::min(eng_step, n - d);
                        project_with_dequant(w.engram.mat, pf.q + size_t(d) * engram_w, pf.attended, nd, pre_dq);
                        ds41_engram_apply(pf.h + size_t(d) * hc * H, pf.attended, w.engram_gate, hc, H, cfg.rms_eps, nd, s(),
                                          d_engram_skip ? d_engram_skip + d : nullptr);
                    }
                } else {
                    for (int d = 0; d < n; d += chunk) {
                        const int nd = std::min(chunk, n - d), count = nd * cols;
                        const size_t elems = size_t(count) * size_t(cfg.engram_head_dim);
                        float *eng_buf = ensure_pinned_rows(elems);
                        engram.gather_f32(layer_hashes + size_t(d) * cols, count, eng_buf, reference_quant);
                        ds41_check(cudaMemcpyAsync(engram_input, eng_buf, elems * sizeof(float),
                                                  cudaMemcpyHostToDevice, s()), "uploading layer-major Engram rows");
                        ds41_check(cudaEventRecord(rows_done.get(), s()), "recording layer-major Engram upload");
                        project_with_dequant(w.engram.mat, engram_input, engram_output, nd, pre_dq);
                        ds41_engram_apply(pf.h + size_t(d) * hc * H, engram_output, w.engram_gate, hc, H, cfg.rms_eps, nd, s(),
                                          d_engram_skip ? d_engram_skip + d : nullptr);
                    }
                }
                lap(Ds41Prof::embed);
            }
            // Prefetch upcoming Engram layer while this layer's GPU/CPU attention + MoE run.
            maybe_prefetch_engram(l);

            // Attention sublayer Pass 1: full-window mHC prepare, qa, kv, compress, and indexer.
            // pf.xh is dead until Pass 2 dq_arenas, so dual rmsnorm writes FP16 pf.y once for qa/kv/compressor/iw.
            const int ratio = cfg.compress_ratios[l], source = cfg.kv_src_of[l], rd = cfg.rope_dim;
            const float *freq = ratio ? compressed_freq : window_freq;
            prepare_into(w.attn, pf.h, pf.pre, pf.y, pf.mix, pf.post, pf.comb, n, false, pf.xh);
            project_with_half_in(w.qa.mat, pf.y, pf.xh, pf.qr, n);
            common::rmsnorm(pf.qr, w.qa_norm, pf.qr, nullptr, cfg.q_lora_rank, cfg.rms_eps, s(), n);
            project_with_half_in(w.kv.mat, pf.y, pf.xh, pf.kv, n);
            common::rmsnorm(pf.kv, w.kv_norm, pf.kv, nullptr, D, cfg.rms_eps, s(), n);
            ds41_rope_tail(pf.kv, 1, D, rd, freq, wpos, 1, false, n, s());
            if (reference_quant) ds41_fp8_round(pf.kv, n, D, s());

            if (cfg.is_kv_source(l)) {
                const int ik_dim = cfg.indexer_head_dim;
                const size_t eff_q = size_t(std::min(n, attn_chunk)) * heads * D;
                const bool fit_comp = size_t(n) * size_t(2 * D) <= eff_q &&
                                      size_t(n) * size_t(std::max(D, ik_dim)) <= eff_q;
                if (fit_comp) {
                    compress_into(w, l, freq, wpos, n, pf.y, pf.q, pf.attended, pf.q + size_t(n) * D, pf.attended, pf.xh);
                } else {
                    for (int d = 0; d < n; d += chunk) {
                        const int nd = std::min(chunk, n - d);
                        compress_into(w, l, freq, wpos + d, nd, pf.y + size_t(d) * H,
                                      comp_values, comp_gates, latent, ik, pf.xh + size_t(d) * H);
                    }
                }
            }

            if (cfg.is_topk_source(l))
                index_select_window(w, l, freq, wpos, n, pf.y, pf.qr, pf.iw, pf.topk_ids, pf.topk_counts, pf.cand, pf.cand_stride, pf.xh);

            // Attention sublayer Pass 2: qb, SWA+sparse attention, oa, ob in super-chunks of pf.attn_chunk.
            // Pre-dequantize qb (into dequant_half) and ob / oa.groups (into dead FFN scratch) once per layer
            // instead of repeating 5x across attn_chunk iterations (zero extra VRAM).
            const bool multi_attn = n > attn_chunk;
            const bool multi_oa = multi_attn || (cfg.o_groups > 1 && n > 1 && size_t(n) * size_t(heads) * size_t(D) > input_half_elems);
            struct DqArena {
                __half *ptr;
                size_t cap;
                size_t off;
            } dq_arenas[4] = {
                {reinterpret_cast<__half *>(pf.batch_slab), pf.batch_slab_halfs, 0},
                {pf.xh, pf.xh_halfs, 0},
                {reinterpret_cast<__half *>(pf.mq_x), pf.mq_x_halfs, 0},
                {reinterpret_cast<__half *>(pf.mq_a), pf.mq_a_halfs, 0},
            };
            auto alloc_dq = [&](size_t elems) -> __half * {
                const size_t aligned = (elems + 127u) & ~size_t(127u);
                for (auto &ar : dq_arenas) {
                    if (ar.ptr && ar.off + aligned <= ar.cap) {
                        __half *out = ar.ptr + ar.off;
                        ar.off += aligned;
                        return out;
                    }
                }
                return nullptr;
            };
            __half *ob_dq = nullptr;
            if (multi_attn && w.ob.mat.fmt) {
                ob_dq = alloc_dq(size_t(w.ob.mat.rows) * size_t(w.ob.mat.cols));
                if (ob_dq) w.ob.mat.fmt->dequant_h(w.ob.mat, ob_dq, s());
            }
            std::vector<const __half *> oa_dq;
            bool oa_dq_contiguous = false;
            if (multi_oa) {
                if (cfg.o_groups == 1) {
                    if (w.oa.mat.fmt) {
                        if (__half *p = alloc_dq(size_t(w.oa.mat.rows) * size_t(w.oa.mat.cols))) {
                            w.oa.mat.fmt->dequant_h(w.oa.mat, p, s());
                            oa_dq.push_back(p);
                        }
                    }
                } else {
                    oa_dq.assign(size_t(cfg.o_groups), nullptr);
                    const int g_width = heads * D / cfg.o_groups, g_rank = cfg.o_lora_rank;
                    bool all_uniform_quant = true;
                    for (int g = 0; g < cfg.o_groups; ++g) {
                        const Mat &gm = w.oa.groups[g];
                        if (!gm.fmt || gm.rows != g_rank || gm.cols != g_width) { all_uniform_quant = false; break; }
                    }
                    const size_t group_elems = size_t(g_rank) * size_t(g_width);
                    __half *contig = all_uniform_quant ? alloc_dq(size_t(cfg.o_groups) * group_elems) : nullptr;
                    if (contig) {
                        for (int g = 0; g < cfg.o_groups; ++g) {
                            __half *p = contig + size_t(g) * group_elems;
                            w.oa.groups[g].fmt->dequant_h(w.oa.groups[g], p, s());
                            oa_dq[size_t(g)] = p;
                        }
                        oa_dq_contiguous = true;
                    } else {
                        for (int g = 0; g < cfg.o_groups; ++g) {
                            const Mat &gm = w.oa.groups[g];
                            if (!gm.fmt) continue;
                            if (__half *p = alloc_dq(size_t(gm.rows) * size_t(gm.cols))) {
                                gm.fmt->dequant_h(gm, p, s());
                                oa_dq[size_t(g)] = p;
                            }
                        }
                    }
                }
            }
            const bool pre_qb = multi_attn && w.qb.mat.fmt && dequant_once(w.qb.mat);
            void *ring = swa.row_raw(local_layer, true, 0);
            const void *comp = source < 0 ? nullptr : compressed[source].row_raw(0, true, 0);
            for (int d = 0; d < n; d += attn_chunk) {
                const int ns = std::min(attn_chunk, n - d);
                if (pre_qb && dequant_owner == w.qb.mat.p)
                    project_with_dequant(w.qb.mat, pf.qr + size_t(d) * cfg.q_lora_rank, pf.q, ns, true);
                else
                    project(w.qb.mat, pf.qr + size_t(d) * cfg.q_lora_rank, pf.q, ns);
                ds41_rope_tail(pf.q, heads, D, rd, freq, wpos + d, 1, false, ns, s());
                const int swa_step = (ring_rows >= int(capacity))
                                         ? ns
                                         : std::max(1, std::min(ns, ring_rows - cfg.sliding_window + 1));
                for (int sub = 0; sub < ns; sub += swa_step) {
                    const int nsub = std::min(swa_step, ns - sub);
                    ds41_swa_write_ring(pf.kv + size_t(d + sub) * D, ring, D, ring_rows, wpos + d + sub, nsub, s(), compact_ckv);
                    ds41_sparse_attn(pf.q + size_t(sub) * heads * D, w.sinks, ring, comp,
                                     pf.topk_ids + size_t(d + sub) * cfg.indexer_top_k, pf.topk_counts + d + sub,
                                     pf.attended + size_t(sub) * heads * D, heads, D, cfg.sliding_window,
                                     ring_rows, wpos + d + sub, cfg.indexer_top_k,
                                     1.f / std::sqrt(float(D)), source >= 0, nsub, s(), nullptr, 0,
                                     compact_ckv, compact_ckv);
                }
                attention_output_at(w, freq, wpos + d, ns, pf.attended, pf.o_mid, pf.group_in, pf.group_out,
                                    pf.y + size_t(d) * H, oa_dq.empty() ? nullptr : oa_dq.data(), ob_dq,
                                    oa_dq_contiguous);
            }
            hc_post_window(pf.y, pf.h, pf.post, pf.comb, n);
            lap(Ds41Prof::attn);
            }

            // FFN sublayer: mHC prepare, router, shared expert, and routed experts.
            const float limit = cfg.swiglu_clamp_exp[l];
            if (w.float_experts[0].p) {
                const auto &m = w.float_experts;
                for (int d = 0; d < n; d += chunk) {
                    const int nd = std::min(chunk, n - d);
                    prepare_at(w.ffn, pf.h + size_t(d) * hc * H, pf.pre + size_t(d) * hc,
                               pf.post + size_t(d) * hc, pf.comb + size_t(d) * hc * hc, nd);
                    project(w.router.mat, x, route_scores, nd);
                    moe_common::route_sqrt_softplus(route_scores, w.router_bias, expert_ids, route_weights, E, K,
                                                    cfg.expert_weights_norm, cfg.expert_weights_scale, s(), nd);
                    const float *shared_output = nullptr;
                    if (cfg.n_expert_shared) {
                        project(w.shared_gate.mat, x, gate_f, nd);
                        project(w.shared_up.mat, x, up_f, nd);
                        ds41_swiglu_clamp_f32_to_f32(gate_f, up_f, act_f, nd * F * cfg.n_expert_shared,
                                                     cfg.swiglu_clamp_shexp[l], s());
                        project(w.shared_down.mat, act_f, shared, nd);
                        shared_output = shared;
                    }
                    moe_common::expert_matvec_f32(static_cast<const float *>(m[0].p), x, gate_f, F, H, expert_ids, nd, K, false, s());
                    moe_common::expert_matvec_f32(static_cast<const float *>(m[1].p), x, up_f, F, H, expert_ids, nd, K, false, s());
                    ds41_swiglu_clamp_f32_to_f32(gate_f, up_f, act_f, nd * K * F, limit, s());
                    moe_common::expert_matvec_f32(static_cast<const float *>(m[2].p), act_f, down_f, H, F, expert_ids, nd, K, true, s());
                    moe_common::moe_sum(down_f, route_weights, shared_output, pf.y + size_t(d) * H, K, H, s(), nd);
                    if (route_trace.prefill) trace_unbanked_layer(l, wpos + d, nd, expert_ids, true);
                }
                lap(Ds41Prof::expert);
            } else {
                // Full-window FFN prepare, router, pinned routed-ID D2H overlapped with shared expert GEMMs.
                const size_t total_asg = size_t(n) * K;
                const bool layer_borrowed = size_t(local_layer) < borrow.is_borrowed.size() && borrow.is_borrowed[size_t(local_layer)];
                const bool want_cpu_pf_xh = n <= kDs41PlanPrefillMax && !layer_borrowed &&
                                            cpu_lane_active(local_layer) && !route_trace.on &&
                                            bank && bank->bank_ready(local_layer) && bank->host_tier() != nullptr &&
                                            bank->host_tier()->has_layer(local_layer) &&
                                            bank->host_tier()->layer_resident(local_layer) > 0 &&
                                            cpu_out_dev_b && cpu_asg_dev_ids;
                bool xh_d2h_pending = false;
                {
                ScopedInputHalf big_in(input_half, input_half_elems, pf.batch_xh, big_in_elems);
                prepare_into(w.ffn, pf.h, pf.pre, pf.y, pf.mix, pf.post, pf.comb, n, false, pf.xh);
                project_with_half_in(w.router.mat, pf.y, pf.xh, pf.route_scores, n);
                moe_common::route_sqrt_softplus(pf.route_scores, w.router_bias, pf.ids, pf.weights, E, K,
                                                cfg.expert_weights_norm, cfg.expert_weights_scale, s(), n);
                ds41_check(cudaMemcpyAsync(pf.pinned_all_ids, pf.ids, total_asg * sizeof(int),
                                          cudaMemcpyDeviceToHost, s()), "reading layer-major routed experts");
                ds41_check(cudaEventRecord(route_ev.get(), s()), "recording prefill router event");
                if (want_cpu_pf_xh) {
                    cudaStream_t d2h_s = bank_miss_stream ? bank_miss_stream : s();
                    if (d2h_s != s()) {
                        ds41_check(cudaStreamWaitEvent(d2h_s, route_ev.get(), 0),
                                   "ordering layer-major CPU activation D2H");
                    }
                    ds41_check(cudaMemcpyAsync(pf.ensure_cpu_xh(size_t(n) * size_t(H)), pf.xh,
                                               size_t(n) * size_t(H) * sizeof(__half),
                                               cudaMemcpyDeviceToHost, d2h_s),
                               "reading layer-major activations for CPU lane");
                    if (!pf.xh_done_ev)
                        ds41_check(cudaEventCreateWithFlags(&pf.xh_done_ev, cudaEventDisableTiming),
                                   "creating layer-major CPU activation D2H event");
                    ds41_check(cudaEventRecord(pf.xh_done_ev, d2h_s), "recording layer-major CPU activation D2H event");
                    xh_d2h_pending = true;
                }
                if (cfg.n_expert_shared) {
                    const int sh_w = F * cfg.n_expert_shared;
                    const size_t eff_q = size_t(std::min(n, attn_chunk)) * heads * D;
                    const int sh_step = int(eff_q / size_t(sh_w));
                    const bool use_q = sh_step >= 1;
                    const int step = use_q ? sh_step : chunk;
                    float *g_buf = use_q ? pf.q : gate_f;
                    float *u_buf = use_q ? pf.attended : up_f;
                    float *a_buf = use_q ? pf.q : act_f;
                    for (int d = 0; d < n; d += step) {
                        const int nd = std::min(step, n - d);
                        project_with_half_in(w.shared_gate.mat, pf.y + size_t(d) * H, pf.xh + size_t(d) * H, g_buf, nd);
                        project_with_half_in(w.shared_up.mat, pf.y + size_t(d) * H, pf.xh + size_t(d) * H, u_buf, nd);
                        if (w.shared_down.mat.fmt && size_t(nd) * size_t(sh_w) <= input_half_elems) {
                            swiglu_clamp_rows_half(g_buf, u_buf, input_half, nd, sh_w, cfg.swiglu_clamp_shexp[l], s());
                            project_with_half_in(w.shared_down.mat, nullptr, input_half, pf.y + size_t(d) * H, nd);
                        } else {
                            swiglu_clamp_rows(g_buf, u_buf, a_buf, nd, sh_w, cfg.swiglu_clamp_shexp[l], s());
                            project(w.shared_down.mat, a_buf, pf.y + size_t(d) * H, nd);
                        }
                    }
                }
                }

                // v3 full-bank fast path: 100% GPU resident routing + MMQ device tiles (zero D2H sync, zero CPU bucketing).
                bool used_gpu_resident = false;
                std::vector<int> full_slot_of;
                if (!layer_borrowed && !route_trace.prefill && !prof.on && has_mma_m16n8() &&
                    int(total_asg) <= pf.batch_cap && bank->full_bank(local_layer, full_slot_of)) {
                    const Mat gm = bank->bank_mat(local_layer, 0);
                    const Mat um = bank->bank_mat(local_layer, 1);
                    const Mat dm = bank->bank_mat(local_layer, 2);
                    const int gfid = gm.fmt ? gm.fmt->gemm_f32_id() : -1;
                    const int ufid = um.fmt ? um.fmt->gemm_f32_id() : -1;
                    const int dfid = dm.fmt ? dm.fmt->gemm_f32_id() : -1;
                    const bool all_mmq = pf.mq_x && pf.mq_a &&
                                         mmq_supports(gfid, H) && mmq_supports(ufid, H) && mmq_supports(dfid, F) &&
                                         mmq_act_layout(gfid) == mmq_act_layout(ufid);
                    const int tb_min = mmq_device_tiles_bound(int(total_asg), E, 8);
                    if (all_mmq && tb_min <= pf.tiles_cap) {
                        const uint64_t sig = bank->bank_gen(local_layer);
                        auto &ent = res_slot_cache[size_t(local_layer)];
                        if (!ent.dev || ent.count != E) {
                            void *p = nullptr;
                            ds41_check(cudaMalloc(&p, size_t(E) * sizeof(int)), "allocating full-bank slot map");
                            ent.dev.reset(p);
                            ent.count = E;
                            ent.sig = 0;
                            ent.host_slots.clear();
                        }
                        if (ent.sig != sig) {
                            ent.sig = sig;
                            if (ent.host_slots != full_slot_of) {
                                ent.host_slots = full_slot_of;
                                ds41_check(cudaMemcpyAsync(ent.dev.get(), ent.host_slots.data(), size_t(E) * sizeof(int),
                                                          cudaMemcpyHostToDevice, s()), "uploading full-bank slot map");
                            }
                        }
                        const size_t group_ints = size_t(E) * size_t(n);
                        pf.ensure_groups(0, group_ints);
                        mmq_build_resident_pass(pf.ids, int(total_asg), static_cast<const int *>(ent.dev.get()), E, n,
                                                pf.d_counts[0], pf.d_groups[0], s());
                        mmq_quantize_act(pf.xh, n, H, pf.mq_x, s(), mmq_act_layout(gfid));
                        const bool ok_g = mmq_expert_gemm(gfid, static_cast<const uint8_t *>(gm.p), gm.aux, tiled_experts && tiled_block_bytes(gfid) > 0, F, H,
                                                          pf.d_counts[0], nullptr, pf.d_groups[0], n, E, K, pf.mq_x, n,
                                                          pf.batch_gate_b, pf.d_tiles, pf.tiles_cap, s(), nullptr, nullptr, int(total_asg));
                        const bool ok_u = ok_g && mmq_expert_gemm(ufid, static_cast<const uint8_t *>(um.p), um.aux, tiled_experts && tiled_block_bytes(ufid) > 0, F, H,
                                                                  pf.d_counts[0], nullptr, pf.d_groups[0], n, E, K, pf.mq_x, n,
                                                                  pf.batch_up_b, pf.d_tiles, pf.tiles_cap, s(), pf.batch_gate_b, pf.batch_act, int(total_asg), limit);
                        if (!ok_u)
                            throw std::runtime_error("deepseek41: full-bank MMQ gate/up GEMM failed");
                        mmq_quantize_act(pf.batch_act, int(total_asg), F, pf.mq_a, s(), mmq_act_layout(dfid));
                        if (!mmq_expert_gemm(dfid, static_cast<const uint8_t *>(dm.p), dm.aux, tiled_experts && tiled_block_bytes(dfid) > 0, H, F,
                                             pf.d_counts[0], nullptr, pf.d_groups[0], n, E, 1, pf.mq_a, int(total_asg),
                                             pf.down_b, pf.d_tiles, pf.tiles_cap, s(), nullptr, nullptr, int(total_asg)))
                            throw std::runtime_error("deepseek41: full-bank MMQ down GEMM failed");
                        used_gpu_resident = true;
                    }
                }

                if (!used_gpu_resident) {
                    // Wait only for routed IDs D2H (already recorded before shared expert GEMMs) and bucket on CPU
                    // while the GPU executes the shared expert.
                    ds41_check(cudaEventSynchronize(route_ev.get()), "waiting for layer-major routed experts");
                    lap(Ds41Prof::route);

                    for (auto &b : buckets) b.clear();
                    for (size_t a = 0; a < total_asg; ++a) {
                        const int id = pf.pinned_all_ids[a];
                        if (id < 0 || id >= E)
                            throw std::runtime_error("deepseek41: routed expert ID out of range: " + std::to_string(id));
                        buckets[size_t(id)].push_back(int(a));
                    }

                    // a built bank plans with its real capacity; an unbuilt one with the slots it will get
                    const int planned_slots =
                        (!bank->bank_ready(local_layer) && size_t(local_layer) < layer_planned_slots.size() &&
                         layer_planned_slots[size_t(local_layer)] > 0)
                            ? layer_planned_slots[size_t(local_layer)] : bank->slots(local_layer);
                    const int temp_slots = layer_borrowed
                                               ? bank->temporary_bank_slots(local_layer, temp_bank_slots())
                                               : 0;
                    const int slots_bank = layer_borrowed ? temp_slots : bank->slots(local_layer);
                    const bool ready = !layer_borrowed && bank->bank_ready(local_layer);
                    std::vector<uint8_t> res_mask(size_t(E), 0);
                    if (ready) {
                        for (int e = 0; e < E; ++e)
                            if (bank->resident(local_layer, e)) res_mask[size_t(e)] = 1;
                    }
                    const int tail_start = std::max(0, n - kDs41PlanTailTokens) * K;
                    std::vector<int> tail_cnt, total_cnt;
                    ds41_bucket_counts(buckets, tail_start, tail_cnt, total_cnt);
                    // On prefix-cached continuations (cached > 0) with a warm VRAM bank, stream appended
                    // misses through scan_k protected slots + scan_bypass so agentic tool outputs never
                    // evict the decode working set from VRAM/HostTier or collapse ARC-Heat w_long.
                    const bool incremental_warm = (cached > 0) && ready && !layer_borrowed;
                    const auto proj = bank->begin_prefill_window(local_layer, tail_cnt, total_cnt, planned_slots,
                                                                 layer_borrowed, incremental_warm);
                    const int max_miss_lot = host_tier_layer_max_miss(local_layer);
                    std::vector<uint8_t> in_tier_mask;
                    const int stream_lot_cap = (host_tier_enabled_in_bank && host_tier_partial_ram) ? 8 : 0;
                    if (bank->host_tier() && (stream_lot_cap > 0 || want_cpu_pf_xh)) {
                        in_tier_mask.assign(size_t(E), 0);
                        const auto *ht = bank->host_tier();
                        for (int e = 0; e < E; ++e)
                            if (!buckets[size_t(e)].empty() && !res_mask[size_t(e)] &&
                                ht->peek(local_layer, e) >= 0)
                                in_tier_mask[size_t(e)] = 1;
                    }
                    // On warm-HostTier prefills (n <= kDs41PlanPrefillMax), dynamically peel lightest cold RAM-resident
                    // experts to the concurrent CPU lane so CPU math overlaps GPU PCIe DMA + NVMe reads + MMQ compute.
                    // When `!incremental_warm`, exclude VRAM-bound `hot_misses` so VRAM still lands with the exact top set.
                    std::vector<int> cpu_cold_ids;
                    std::vector<std::vector<int>> gpu_buckets;
                    if (want_cpu_pf_xh && !in_tier_mask.empty()) {
                        const size_t slot_b = size_t(local_layer) < layer_slot_bytes.size()
                                                  ? layer_slot_bytes[size_t(local_layer)] : 0;
                        const double pcie_gbps = pcie_h2d_gbps > 0.0 ? pcie_h2d_gbps : 13.0;
                        double nvme_gbps = 4.0;
                        if (const auto *ht = bank->host_tier()) {
                            const auto st = ht->stats();
                            const uint64_t disk_b = st.load_bytes + st.stream_read_bytes;
                            if (disk_b >= (uint64_t(256) << 20) && st.load_ms > 1.0)
                                nvme_gbps = std::clamp(double(disk_b) / (st.load_ms * 1.0e6), 1.0, 16.0);
                        }
                        const HostTierCpuTiming *cpu_cost =
                            (size_t(local_layer) < layer_cpu_cost.size() && layer_cpu_cost[size_t(local_layer)].valid())
                                ? &layer_cpu_cost[size_t(local_layer)]
                                : nullptr;
                        std::vector<uint8_t> vram_target_mask;
                        if (!incremental_warm && planned_slots > 0) {
                            std::vector<int> act;
                            act.reserve(size_t(E));
                            for (int e = 0; e < E; ++e)
                                if (!buckets[size_t(e)].empty()) act.push_back(e);
                            const bool use_proj = proj.size() == size_t(E);
                            std::sort(act.begin(), act.end(), [&](int a, int b) {
                                if (use_proj && proj[size_t(a)] != proj[size_t(b)])
                                    return proj[size_t(a)] > proj[size_t(b)];
                                const int ta = size_t(a) < tail_cnt.size() ? tail_cnt[size_t(a)] : 0;
                                const int tb = size_t(b) < tail_cnt.size() ? tail_cnt[size_t(b)] : 0;
                                if (ta != tb) return ta > tb;
                                if (buckets[size_t(a)].size() != buckets[size_t(b)].size())
                                    return buckets[size_t(a)].size() > buckets[size_t(b)].size();
                                return a < b;
                            });
                            vram_target_mask.assign(size_t(E), 0);
                            const size_t keep = std::min(act.size(), size_t(planned_slots));
                            for (size_t i = 0; i < keep; ++i) vram_target_mask[size_t(act[i])] = 1;
                        }
                        cpu_cold_ids = ds41_select_prefill_cpu_experts(
                            buckets, res_mask, in_tier_mask, slot_b, cpu_exec->threads(), pcie_gbps,
                            nvme_gbps, /*max_tok_per_expert=*/16,
                            /*max_total_asgs=*/4096, cpu_cost,
                            vram_target_mask.empty() ? nullptr : &vram_target_mask);
                        // Leave enough unpinned HostTier blocks in this size class so interleaved GPU lots
                        // (which call HostExpertTier::ensure()) can never exhaust unpinned blocks.
                        if (!cpu_cold_ids.empty() && host_tier_enabled_in_bank && host_tier) {
                            const int cls_active = host_tier->class_active_blocks(local_layer);
                            const int min_gpu_blocks = std::max(K * (host_tier_copy_back ? 2 : 1), cls_active / 4);
                            const int max_ext_pins = std::max(0, cls_active - min_gpu_blocks);
                            if (int(cpu_cold_ids.size()) > max_ext_pins) cpu_cold_ids.resize(size_t(max_ext_pins));
                        }
                        if (!cpu_cold_ids.empty()) {
                            gpu_buckets = buckets;
                            for (int e : cpu_cold_ids) gpu_buckets[size_t(e)].clear();
                        }
                    }
                    auto miss_lot_for_pins = [&](int pinned_cnt) -> int {
                        if (pinned_cnt <= 0 || !host_tier_enabled_in_bank || !host_tier) return max_miss_lot;
                        const int avail_blks = std::max(0, host_tier->class_active_blocks(local_layer) - pinned_cnt);
                        const int eff_cap = std::max(1, avail_blks / (host_tier_copy_back ? 2 : 1));
                        return max_miss_lot > 0 ? std::min(max_miss_lot, eff_cap) : eff_cap;
                    };
                    int active_miss_lot = miss_lot_for_pins(int(cpu_cold_ids.size()));
                    const auto &plan_buckets = cpu_cold_ids.empty() ? buckets : gpu_buckets;
                    const auto planned = ds41_plan_prefill_lots(
                        plan_buckets, tail_start, res_mask, planned_slots, pf.batch_cap, layer_borrowed, temp_slots,
                        proj.empty() ? nullptr : &proj, ExpertHeatPolicy::scan_slots_for(planned_slots),
                        ExpertHeatPolicy::probation_slots_for(planned_slots), &tail_cnt, active_miss_lot,
                        incremental_warm, /*interleave_res=*/true, stream_lot_cap,
                        in_tier_mask.empty() ? nullptr : &in_tier_mask);
                    if (layer_borrowed) {
                        auto &tail = borrow.hot->tail[local_layer];
                        tail = ds41_update_tail_hot(tail, planned.tail_hot, n, planned_slots);
                    }
                    // A borrowed layer computes on a temporary bank: drop it however the lots end (a cancel between
                    // lots must not leave the layer on the temporary capacity).
                    struct TempBank {
                        MixedExpertCache *bank;
                        int layer;
                        ~TempBank() {
                            if (!bank) return;
                            try { bank->release_bank(layer); } catch (const std::exception &e) {
                                std::fprintf(stderr, "deepseek41: releasing temporary bank of layer %d: %s\n", layer, e.what());
                            }
                        }
                    } temp_bank{layer_borrowed ? bank.get() : nullptr, local_layer};

                    if (prof.on) {
                        uint64_t uniq = 0;
                        for (int e = 0; e < E; ++e) uniq += !buckets[size_t(e)].empty();
                        prof.chunk.unique += uniq;
                        prof.chunk.waves += planned.lots.size() + (cpu_cold_ids.empty() ? 0u : 1u);
                        for (const auto &lot : planned.lots) prof.chunk.requested += lot.size();
                        prof.chunk.requested += cpu_cold_ids.size();
                    }

                    const auto before = route_trace.prefill ? cache_stats() : ExpertCacheStats{};
                    size_t slice_seq = 0;
                    auto run_gpu_lot = [&](const std::vector<int> &planned_lot, bool protect_scan) {
                        // Guard against interleaved cold lots (or prior sub-lots) evicting later-scheduled resident experts
                        // beyond host-tier capacity: build each sub-lot right before prepare() using live residency.
                        size_t lot_cursor = 0;
                        while (lot_cursor < planned_lot.size()) {
                        gate.check();
                        std::vector<int> live_sub;
                        const bool whole_lot = lot_cursor == 0 &&
                            (active_miss_lot <= 0 || int(planned_lot.size()) <= active_miss_lot);
                        const std::vector<int> &lot = whole_lot
                            ? ((lot_cursor = planned_lot.size()), planned_lot)
                            : (live_sub = ds41_take_live_sublot(planned_lot, lot_cursor, active_miss_lot,
                                                                [&](int e) { return bank->resident(local_layer, e); }));
                        const auto phys = bank->prepare_prefill_lot(local_layer, lot, layer_borrowed ? temp_slots : 0, protect_scan);

                        auto run_lot_slice = [&](size_t slice_off, size_t slice_lim, bool first_slice) {
                            int cap = 1, a_batch = 0;
                            for (int e : lot) {
                                const size_t sz = buckets[size_t(e)].size();
                                const int c = int(slice_lim == SIZE_MAX ? sz : std::min(slice_lim, sz - slice_off));
                                if (c > cap) cap = c;
                                a_batch += c;
                            }
                            const size_t group_ints = size_t(slots_bank) * size_t(cap);
                            const int buf = int(slice_seq++ & 1u);
                            const size_t need_ints = size_t(slots_bank) + group_ints + size_t(a_batch) * 2;
                            int *meta = pf.ensure_meta(buf, need_ints);
                            pf.ensure_groups(buf, group_ints);
                            int *h_counts = meta;
                            int *h_groups = h_counts + slots_bank;
                            int *h_tok_of = h_groups + group_ints;
                            int *h_asg_of = h_tok_of + a_batch;

                            std::memset(h_counts, 0, size_t(slots_bank) * sizeof(int));
                            int a_local = 0;
                            for (size_t i = 0; i < lot.size(); ++i) {
                                const int e = lot[i], z = phys[i];
                                const auto &asgs = buckets[size_t(e)];
                                const size_t begin_j = slice_lim == SIZE_MAX ? 0 : slice_off;
                                const size_t end_j = slice_lim == SIZE_MAX ? asgs.size() : std::min(asgs.size(), slice_off + slice_lim);
                                h_counts[z] = int(end_j - begin_j);
                                int *g_row = h_groups + size_t(z) * size_t(cap);
                                for (size_t j = begin_j; j < end_j; ++j) {
                                    const int a_glob = asgs[j];
                                    g_row[j - begin_j] = a_local;
                                    h_tok_of[a_local] = a_glob / K;
                                    h_asg_of[a_local] = a_glob;
                                    ++a_local;
                                }
                            }

                            // Upload lot metadata on miss_stream right after expert DMA so s() has zero H2D copies
                            // in the lot loop and never stalls behind the next lot's high-priority expert DMA.
                            cudaStream_t m_s = bank_miss_stream ? bank_miss_stream : s();
                            ds41_check(cudaMemcpyAsync(pf.d_counts[buf], h_counts, size_t(slots_bank) * sizeof(int),
                                                      cudaMemcpyHostToDevice, m_s), "uploading expert counts");
                            ds41_check(cudaMemcpyAsync(pf.d_groups[buf], h_groups, group_ints * sizeof(int),
                                                      cudaMemcpyHostToDevice, m_s), "uploading expert groups");
                            ds41_check(cudaMemcpyAsync(pf.d_tok_of[buf], h_tok_of, size_t(a_batch) * sizeof(int),
                                                      cudaMemcpyHostToDevice, m_s), "uploading expert token map");
                            ds41_check(cudaMemcpyAsync(pf.d_asg_of[buf], h_asg_of, size_t(a_batch) * sizeof(int),
                                                      cudaMemcpyHostToDevice, m_s), "uploading expert assignment map");
                            if (m_s != s()) {
                                ds41_check(cudaEventRecord(pf.meta_done[buf], m_s), "recording prefill metadata done event");
                                ds41_check(cudaStreamWaitEvent(s(), pf.meta_done[buf], 0), "waiting for prefill metadata upload");
                            }
                            if (first_slice) bank->wait_misses();
                            ds41_gather_rows_h(pf.xh, pf.d_tok_of[buf], pf.batch_xh, a_batch, H, s());
                            lap(Ds41Prof::load);

                            const auto g = bank->gate(), u = bank->up(), dm = bank->down();
                            auto run_proj = [&](const Mat &m, int rows, int cols, const __half *xin,
                                                __nv_bfloat16 *yout, void *yq, int &q_mode,
                                                const __nv_bfloat16 *fuse_gate = nullptr, __half *fuse_act = nullptr,
                                                float fuse_clamp = 0.f) -> bool {
                                const int fid = m.fmt->gemm_f32_id();
                                if (yq && mmq_supports(fid, cols)) {
                                    const int mode = mmq_act_layout(fid);
                                    if (q_mode != mode) {
                                        mmq_quantize_act(xin, a_batch, cols, yq, s(), mode);
                                        q_mode = mode;
                                    }
                                    if (!mmq_expert_gemm(fid, static_cast<const uint8_t *>(m.p), m.aux, tiled_experts && tiled_block_bytes(fid) > 0, rows, cols,
                                                         pf.d_counts[buf], h_counts, pf.d_groups[buf], cap, slots_bank, 1, yq, a_batch,
                                                         yout, pf.d_tiles, pf.tiles_cap, s(), fuse_gate, fuse_act, 0, fuse_clamp)) {
                                        throw std::runtime_error(std::string("deepseek41: MMQ expert GEMM refused ") + m.fmt->name());
                                    }
                                    return fuse_act != nullptr;
                                }
                                if (!m.fmt->expert_gemm_with_host_counts(m, xin, yout, rows, pf.d_counts[buf], h_counts, pf.d_groups[buf], cap, slots_bank, 1, true, s()))
                                    throw std::runtime_error(std::string("deepseek41: no grouped expert GEMM for ") + m.fmt->name());
                                return false;
                            };
                            int qx_mode = -1, qa_mode = -1;
                            run_proj(g, F, H, pf.batch_xh, pf.batch_gate_b, pf.mq_x, qx_mode);
                            if (!run_proj(u, F, H, pf.batch_xh, pf.batch_up_b, pf.mq_x, qx_mode, pf.batch_gate_b, pf.batch_act, limit))
                                moe_common::swiglu_clamp_bf16(pf.batch_gate_b, pf.batch_up_b, pf.batch_act, a_batch * F, limit, s());
                            run_proj(dm, H, F, pf.batch_act, pf.batch_down_b, pf.mq_a, qa_mode);
                            ds41_scatter_rows_bf16(pf.batch_down_b, pf.d_asg_of[buf], pf.down_b, a_batch, H, s());
                            ds41_check(cudaEventRecord(pf.meta_ev[buf], s()), "recording prefill metadata event");
                            lap(Ds41Prof::expert);
                        };
                        if (lot.size() == 1 && int(buckets[size_t(lot[0])].size()) > pf.batch_cap) {
                            const size_t sz = buckets[size_t(lot[0])].size();
                            for (size_t off = 0; off < sz; off += size_t(pf.batch_cap))
                                run_lot_slice(off, size_t(pf.batch_cap), off == 0);
                        } else {
                            run_lot_slice(0, SIZE_MAX, true);
                        }
                        }
                    };

                    // 1) Launch resident VRAM lot 0 FIRST (zero miss_stream use) so GPU compute overlaps with
                    //    pf.xh D2H completion and FP16->FP32 conversion before async CPU execution starts.
                    size_t start_li = 0;
                    if (!cpu_cold_ids.empty() && !planned.lots.empty() &&
                        (planned.is_cold_lot.empty() || planned.is_cold_lot[0] == 0)) {
                        run_gpu_lot(planned.lots[0], false);
                        (void) cudaStreamQuery(s());
                        start_li = 1;
                    }

                    // 2) Pin selected RAM-hit cold experts with external pins (immune to unpin_all() across
                    //    interleaved GPU lots) and launch CPU execution asynchronously on HostTierCpuExec's
                    //    persistent runner thread so CPU math runs IN PARALLEL with ALL remaining GPU lots!
                    struct AsyncCpuPrefillGuard {
                        HostTierCpuExec *exec = nullptr;
                        MixedExpertCache *cache = nullptr;
                        int layer = -1;
                        std::vector<int> ext_blocks;
                        ~AsyncCpuPrefillGuard() {
                            if (exec && exec->async_active()) {
                                try { exec->wait_async(); } catch (...) {}
                            }
                            if (cache && !ext_blocks.empty()) {
                                try { cache->unpin_host_tier_ext(layer, ext_blocks); } catch (...) {}
                            }
                        }
                    } async_cpu_guard;

                    std::vector<int> cpu_fallback_ids;
                    int total_cpu_out = 0;
                    uint64_t cpu_done_exp = 0;
                    if (!cpu_cold_ids.empty()) {
                        std::vector<const char *> cpu_ptrs;
                        bank->pin_host_tier_ram_hits_ext(local_layer, cpu_cold_ids, cpu_ptrs, async_cpu_guard.ext_blocks);
                        async_cpu_guard.cache = bank.get();
                        async_cpu_guard.layer = local_layer;
                        active_miss_lot = miss_lot_for_pins(int(async_cpu_guard.ext_blocks.size()));

                        size_t est_asgs = 0;
                        for (size_t i = 0; i < cpu_cold_ids.size(); ++i)
                            if (cpu_ptrs[i]) est_asgs += buckets[size_t(cpu_cold_ids[i])].size();
                        if (est_asgs > 0) {
                            if (pf.cpu_out_pending && pf.cpu_out_ev) {
                                ds41_check(cudaEventSynchronize(pf.cpu_out_ev),
                                           "waiting for prior layer CPU prefill output upload");
                                pf.cpu_out_pending = false;
                            }
                            pf.ensure_cpu_out(est_asgs, H);
                            std::vector<HostTierCpuAssignment> cpu_asgs;
                            cpu_asgs.reserve(est_asgs);
                            for (size_t i = 0; i < cpu_cold_ids.size(); ++i) {
                                const int e = cpu_cold_ids[i];
                                const char *blk = cpu_ptrs[i];
                                if (!blk) {
                                    cpu_fallback_ids.push_back(e);
                                    continue;
                                }
                                ++cpu_done_exp;
                                for (int a_glob : buckets[size_t(e)]) {
                                    pf.h_cpu_asg[total_cpu_out] = a_glob;
                                    cpu_asgs.push_back({a_glob / K, total_cpu_out, e, blk});
                                    ++total_cpu_out;
                                }
                            }
                            if (xh_d2h_pending) {
                                ds41_check(cudaEventSynchronize(pf.xh_done_ev),
                                           "waiting for layer-major CPU activation D2H");
                                xh_d2h_pending = false;
                            }
                            async_cpu_guard.exec = cpu_exec.get();
                            cpu_exec->start_async_f16(layer_cpu_desc[size_t(local_layer)],
                                                      reinterpret_cast<const uint16_t *>(pf.h_cpu_xh), n,
                                                      std::move(cpu_asgs), pf.h_cpu_out);
                        } else {
                            for (int e : cpu_cold_ids) cpu_fallback_ids.push_back(e);
                        }
                    }
                    if (xh_d2h_pending) {
                        ds41_check(cudaStreamWaitEvent(s(), pf.xh_done_ev, 0),
                                   "ordering unused layer-major CPU activation D2H");
                        xh_d2h_pending = false;
                    }

                    // 3) Run remaining GPU lots on the main thread IN PARALLEL with async CPU execution!
                    for (size_t li = start_li; li < planned.lots.size(); ++li) {
                        const bool protect_scan = li < planned.is_cold_lot.size() && planned.is_cold_lot[li] != 0;
                        run_gpu_lot(planned.lots[li], protect_scan);
                    }
                    if (!cpu_fallback_ids.empty()) {
                        const size_t fb_cap = size_t(std::max(1, ExpertHeatPolicy::scan_slots_for(planned_slots)));
                        for (size_t off = 0; off < cpu_fallback_ids.size(); off += fb_cap) {
                            const size_t end = std::min(cpu_fallback_ids.size(), off + fb_cap);
                            std::vector<int> fb_lot(cpu_fallback_ids.begin() + ptrdiff_t(off),
                                                    cpu_fallback_ids.begin() + ptrdiff_t(end));
                            run_gpu_lot(fb_lot, /*protect_scan=*/true);
                        }
                    }

                    // 4) Join async CPU lane, release external pins, and scatter CPU outputs into pf.down_b.
                    if (total_cpu_out > 0) {
                        const double cpu_ms = cpu_exec->wait_async();
                        bank->unpin_host_tier_ext(local_layer, async_cpu_guard.ext_blocks);
                        async_cpu_guard.ext_blocks.clear();
                        async_cpu_guard.exec = nullptr;
                        async_cpu_guard.cache = nullptr;
                        const size_t dev_cap = size_t(std::min(chunk, HostTierCpuExec::kMaxTokens)) * size_t(K);
                        for (int off = 0; off < total_cpu_out; off += int(dev_cap)) {
                            const int cnt = std::min<int>(int(dev_cap), total_cpu_out - off);
                            ds41_check(cudaMemcpyAsync(cpu_out_dev_b, pf.h_cpu_out + size_t(off) * size_t(H),
                                                       size_t(cnt) * size_t(H) * sizeof(uint16_t),
                                                       cudaMemcpyHostToDevice, s()),
                                       "uploading concurrent CPU prefill expert outputs");
                            ds41_check(cudaMemcpyAsync(cpu_asg_dev_ids, pf.h_cpu_asg + off,
                                                       size_t(cnt) * sizeof(int),
                                                       cudaMemcpyHostToDevice, s()),
                                       "uploading concurrent CPU prefill assignment IDs");
                            ds41_scatter_rows_bf16(cpu_out_dev_b, cpu_asg_dev_ids, pf.down_b, cnt, H, s());
                        }
                        if (!pf.cpu_out_ev)
                            ds41_check(cudaEventCreateWithFlags(&pf.cpu_out_ev, cudaEventDisableTiming),
                                       "creating CPU prefill output event");
                        ds41_check(cudaEventRecord(pf.cpu_out_ev, s()), "recording CPU prefill output event");
                        pf.cpu_out_pending = true;
                        if (prof.on) {
                            prof.chunk.cpu_experts += cpu_done_exp;
                            prof.chunk.cpu_asgs += uint64_t(total_cpu_out);
                            prof.chunk.cpu_ms += cpu_ms;
                        }
                    }
                    if (layer_borrowed) {
                        temp_bank.bank = nullptr;
                        bank->release_bank(local_layer);
                    }
                    if (route_trace.prefill) {
                        std::vector<int> trace_ids(pf.pinned_all_ids, pf.pinned_all_ids + total_asg);
                        trace_prefill_layer(l, wpos, n, trace_ids, before);
                    }
                } else if (xh_d2h_pending) {
                    ds41_check(cudaStreamWaitEvent(s(), pf.xh_done_ev, 0),
                               "ordering unused layer-major CPU activation D2H");
                    xh_d2h_pending = false;
                }
                // Deterministic reduction in fixed k = 0..K-1 order (bit-identical across bank sizes/residency).
                moe_common::moe_sum(pf.down_b, pf.weights, cfg.n_expert_shared ? pf.y : nullptr, pf.y, K, H, s(), n);
            }

            // Apply FFN mHC residual post across sub-chunks.
            hc_post_window(pf.y, pf.h, pf.post, pf.comb, n);
            lap(Ds41Prof::expert);
            if ((!tp || tp->rank() == 0) && prefill_observer) {
                const uint32_t layer_done = uint32_t(wpos) + uint32_t(uint64_t(n) * uint64_t(l - lo + 1) / uint64_t(cfg.n_layer));
                prefill_completed(s(), layer_done, full_total, cached);
            }
        }

        gate.commit();
        if (pf.cpu_out_pending) {
            ds41_check(cudaEventSynchronize(pf.cpu_out_ev), "draining CPU prefill output upload");
            pf.cpu_out_pending = false;
        }
        if (cpu_exec) cpu_exec->park();
        if (hi < cfg.n_layer) {
            relay_buffers(outgoing, true, wpos, n, pf.h, pf.pre, pf.topk_counts, pf.topk_ids, pf.cand, pf.cand_stride);
            lap(Ds41Prof::relay_send);
            if (do_sample && bank && (borrow.release_work_after || bank->refill_queued())) {
                // Final window sent to the next rank: once send completes, release pf_work and seed
                // this rank's borrowed banks while downstream ranks compute the remaining layers.
                // Cap the extra refill to current_peer_drip_budget() so rank 0 never stalls pick_next_token.
                synchronize_blocking("waiting for prefill peer relay send");
                release_prefill_borrow(borrow, /*allow_refill=*/true);
                if (const size_t drip_b = current_peer_drip_budget(); drip_b > 0) drip_refill_quietly(drip_b);
            }
        }

        if (hi == cfg.n_layer && do_sample) {
            ds41_hc_pre(pf.h + size_t(n - 1) * hc * H, pf.pre + size_t(n - 1) * hc, x, hc, H, 1, s());
            const bool head_half = head.mat.fmt && 1 <= head.mat.fmt->max_matvec_cols() &&
                                   size_t(H) <= input_half_elems;
            common::rmsnorm(x, final_norm, x, head_half ? input_half : nullptr, H, cfg.rms_eps, s());
            if (head_half) project_half(head.mat, x, input_half, scores);
            else project(head.mat, x, scores, 1);
        }
        // only spec_prefill_step samples here (prefill_state never asks for a token): the client's sampling
        if (do_sample) next_out = pick_next_token(uint32_t(wpos + n), /*need_logits_on_rank0=*/true, /*client=*/true);
        // Ingest retained prefill taps after pick_next_token so TTFT / Rank-0 broadcast is never delayed.
        if (dspark_keep_n > 0) {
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
        // On single-GPU or after rank 0 received the final sampled logits from the last rank,
        // every rank has completed up to wpos + n; on intermediate split windows keep layer-level progress.
        if (!tp || (tp->rank() == 0 && do_sample))
            prefill_completed(s(), uint32_t(wpos + n), full_total, cached);
        if (tp && (hi < cfg.n_layer || dspark_keep_n > 0)) synchronize_blocking("waiting for prefill peer completion");
        else synchronize();
        lap(Ds41Prof::head);
        if (tp && !tp->alive()) throw std::runtime_error("deepseek41: layer split lost a rank");
        position = uint32_t(wpos + n);
        record_cached(ids, uint32_t(wpos), n);
        valid = true;
        if (prof.on) prof.end_chunk(tp ? tp->rank() : 0, widx, wpos, n, cache_stats(), bank ? bank->host_tier() : nullptr);
    } catch (const PrefillCancelled &) {
        finish_prefill_cancel(gate.broadcast);
        throw;
    } catch (...) {
        valid = false;
        first_logits_ready = false;
        cached_tokens.clear();
        cached_images.clear();
        pending_images.clear();
        pending_async_promotes.clear();
        if (tp) tp->shutdown();
        const bool drained = drain_streams();
        if (pf_work) pf_work->cpu_out_pending = false;
        if (!drained || tp) unusable = true;
        throw;
    }
    return next_out;
}

void Ds41Cuda::prefill_layer_major(const uint32_t *ids, int pos, int total) {
    const int win_cap = std::min(total, pf_window);
    const int cand_stride = request_cand_stride(size_t(pos) + size_t(total));
    const uint32_t full_total = uint32_t(pos) + uint32_t(total);
    Ds41PrefillBorrow borrow;
    Ds41PrefillWork *work = nullptr;
    try {
        borrow = acquire_prefill_work(win_cap, cand_stride);
        work = &ensure_prefill_work(win_cap, cand_stride);
    } catch (...) {
        fail_prefill_setup(borrow);
        throw;
    }
    try {
        Ds41PrefillWork &pf = *work;
        for (int off = 0, widx = 0; off < total; off += win_cap, ++widx) {
            const int n = std::min(win_cap, total - off);
            (void)prefill_layer_major_window(ids + off, pos + off, n, widx, false, 0, full_total, pf, borrow);
        }
        release_prefill_borrow(borrow, /*allow_refill=*/true);
        shrink_host_rows();
    } catch (...) {
        release_prefill_borrow(borrow, /*allow_refill=*/false);
        shrink_host_rows();
        throw;
    }
}

}  // namespace tqllm
