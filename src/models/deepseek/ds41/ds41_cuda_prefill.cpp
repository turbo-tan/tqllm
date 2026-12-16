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
    if (tp) tp->shutdown();  // first: the cleanup below may fail too
    valid = false;
    cached_tokens.clear();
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
        if (prof.on) prof.begin_chunk(cache_stats());
        valid = false;
        if (wpos == 0) history.clear();
        if (lo == 0) {
            gate.check();
            std::vector<int64_t> rows(static_cast<size_t>(n));
            for (int t = 0; t < n; ++t) rows[size_t(t)] = int64_t(ids[t]);
            const size_t emb_elems = size_t(n) * H;
            float *emb_buf = ensure_pinned_rows(emb_elems);
            embedding.gather_f32(rows.data(), size_t(n), emb_buf, reference_quant);
            ds41_check(cudaMemcpyAsync(pf.y, emb_buf, emb_elems * sizeof(float),
                                      cudaMemcpyHostToDevice, s()), "uploading layer-major embeddings");
            ds41_check(cudaEventRecord(rows_done.get(), s()), "recording layer-major embedding upload");
            ds41_broadcast_embed(pf.y, pf.h, hc, H, n, s());
            ds41_init_pre(pf.pre, hc, n, s());
            lap(Ds41Prof::embed);
        } else {
            gate.follow();
            relay_buffers(incoming, false, wpos, n, pf.h, pf.pre, pf.topk_counts, pf.topk_ids, pf.cand, pf.cand_stride);
            lap(Ds41Prof::relay_wait);
        }

        const std::vector<int64_t> hashes = advance_engram_hashes(ids, n);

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
            // Activate only when n * K >= kDs41BatchAssign so GEMM batching depends solely on n, never on retained pf_work size.
            const size_t big_in_elems = (size_t(n) * size_t(K) >= size_t(kDs41BatchAssign)) ? size_t(pf.batch_cap) * H : 0;
            {
            // Reuse pf.batch_xh (dead outside the routed expert lot loop) so dense prefill GEMMs run in one full batch.
            ScopedInputHalf big_in(input_half, input_half_elems, pf.batch_xh, big_in_elems);
            if (w.engram_gate) {
                const int cols = cfg.engram_cols;
                const size_t engram_w = size_t(cols) * size_t(cfg.engram_head_dim);
                const int64_t *layer_hashes = hashes.data() + size_t(cfg.engram_index(l)) * size_t(n) * cols;
                const bool pre_dq = dequant_once(w.engram.mat);
                const size_t eff_q = size_t(std::min(n, attn_chunk)) * heads * D;
                if (size_t(n) * engram_w <= eff_q && size_t(hc + 1) * H <= eff_q) {
                    const size_t eng_elems = size_t(n) * engram_w;
                    float *eng_buf = ensure_pinned_rows(eng_elems);
                    engram.gather_f32(layer_hashes, size_t(n) * cols, eng_buf, reference_quant);
                    ds41_check(cudaMemcpyAsync(pf.q, eng_buf, eng_elems * sizeof(float),
                                              cudaMemcpyHostToDevice, s()), "uploading layer-major Engram rows");
                    ds41_check(cudaEventRecord(rows_done.get(), s()), "recording layer-major Engram upload");
                    const int eng_step = int(std::min<size_t>(size_t(n), eff_q / (size_t(hc + 1) * H)));
                    for (int d = 0; d < n; d += eng_step) {
                        const int nd = std::min(eng_step, n - d);
                        project_with_dequant(w.engram.mat, pf.q + size_t(d) * engram_w, pf.attended, nd, pre_dq);
                        ds41_engram_apply(pf.h + size_t(d) * hc * H, pf.attended, w.engram_gate, hc, H, cfg.rms_eps, nd, s());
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
                        ds41_engram_apply(pf.h + size_t(d) * hc * H, engram_output, w.engram_gate, hc, H, cfg.rms_eps, nd, s());
                    }
                }
                lap(Ds41Prof::embed);
            }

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
                {
                ScopedInputHalf big_in(input_half, input_half_elems, pf.batch_xh, big_in_elems);
                prepare_into(w.ffn, pf.h, pf.pre, pf.y, pf.mix, pf.post, pf.comb, n, false, pf.xh);
                project_with_half_in(w.router.mat, pf.y, pf.xh, pf.route_scores, n);
                moe_common::route_sqrt_softplus(pf.route_scores, w.router_bias, pf.ids, pf.weights, E, K,
                                                cfg.expert_weights_norm, cfg.expert_weights_scale, s(), n);
                ds41_check(cudaMemcpyAsync(pf.pinned_all_ids, pf.ids, total_asg * sizeof(int),
                                          cudaMemcpyDeviceToHost, s()), "reading layer-major routed experts");
                ds41_check(cudaEventRecord(route_ev.get(), s()), "recording prefill router event");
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

                const bool layer_borrowed = size_t(local_layer) < borrow.is_borrowed.size() && borrow.is_borrowed[size_t(local_layer)];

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
                                         mmq_needs_ds4(gfid) == mmq_needs_ds4(ufid);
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
                        mmq_quantize_act(pf.xh, n, H, pf.mq_x, s(), mmq_needs_ds4(gfid));
                        const bool ok_g = mmq_expert_gemm(gfid, static_cast<const uint8_t *>(gm.p), gm.aux, tiled_experts && tiled_block_bytes(gfid) > 0, F, H,
                                                          pf.d_counts[0], nullptr, pf.d_groups[0], n, E, K, pf.mq_x, n,
                                                          pf.batch_gate_b, pf.d_tiles, pf.tiles_cap, s(), nullptr, nullptr, int(total_asg));
                        const bool ok_u = ok_g && mmq_expert_gemm(ufid, static_cast<const uint8_t *>(um.p), um.aux, tiled_experts && tiled_block_bytes(ufid) > 0, F, H,
                                                                  pf.d_counts[0], nullptr, pf.d_groups[0], n, E, K, pf.mq_x, n,
                                                                  pf.batch_up_b, pf.d_tiles, pf.tiles_cap, s(), pf.batch_gate_b, pf.batch_act, int(total_asg), limit);
                        if (!ok_u)
                            throw std::runtime_error("deepseek41: full-bank MMQ gate/up GEMM failed");
                        mmq_quantize_act(pf.batch_act, int(total_asg), F, pf.mq_a, s(), mmq_needs_ds4(dfid));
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
                    const auto proj = bank->begin_prefill_window(local_layer, tail_cnt, total_cnt, planned_slots, layer_borrowed);
                    const int max_miss_lot = host_tier_layer_max_miss(local_layer);
                    const auto planned = ds41_plan_prefill_lots(
                        buckets, tail_start, res_mask, planned_slots, pf.batch_cap, layer_borrowed, temp_slots,
                        proj.empty() ? nullptr : &proj, ExpertHeatPolicy::scan_slots_for(planned_slots),
                        ExpertHeatPolicy::probation_slots_for(planned_slots), &tail_cnt, max_miss_lot);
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
                        prof.chunk.waves += planned.lots.size();
                        for (const auto &lot : planned.lots) prof.chunk.requested += lot.size();
                    }

                    const auto before = route_trace.prefill ? cache_stats() : ExpertCacheStats{};
                    size_t slice_seq = 0;
                    for (size_t li = 0; li < planned.lots.size(); ++li) {
                        const auto &planned_lot = planned.lots[li];
                        const bool protect_scan = !layer_borrowed && li < planned.is_cold_lot.size() && planned.is_cold_lot[li] != 0;
                        // Guard against interleaved cold lots (or prior sub-lots) evicting later-scheduled resident experts
                        // beyond host-tier capacity: build each sub-lot right before prepare() using live residency.
                        size_t lot_cursor = 0;
                        while (lot_cursor < planned_lot.size()) {
                        gate.check();
                        std::vector<int> live_sub;
                        const bool whole_lot = lot_cursor == 0 &&
                            (max_miss_lot <= 0 || int(planned_lot.size()) <= max_miss_lot);
                        const std::vector<int> &lot = whole_lot
                            ? ((lot_cursor = planned_lot.size()), planned_lot)
                            : (live_sub = ds41_take_live_sublot(planned_lot, lot_cursor, max_miss_lot,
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
                                    const int mode = mmq_needs_ds4(fid) ? 1 : 0;
                                    if (q_mode != mode) {
                                        mmq_quantize_act(xin, a_batch, cols, yq, s(), mode != 0);
                                        q_mode = mode;
                                    }
                                    if (!mmq_expert_gemm(fid, static_cast<const uint8_t *>(m.p), m.aux, tiled_experts && tiled_block_bytes(fid) > 0, rows, cols,
                                                         pf.d_counts[buf], h_counts, pf.d_groups[buf], cap, slots_bank, 1, yq, a_batch,
                                                         yout, pf.d_tiles, pf.tiles_cap, s(), fuse_gate, fuse_act, 0, fuse_clamp)) {
                                        throw std::runtime_error(std::string("deepseek41: MMQ expert GEMM refused ") + m.fmt->name());
                                    }
                                    return fuse_act != nullptr;
                                }
                                if (!m.fmt->expert_gemm(m, xin, yout, rows, pf.d_counts[buf], pf.d_groups[buf], cap, slots_bank, 1, true, s()))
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
                    }
                    if (layer_borrowed) {
                        temp_bank.bank = nullptr;
                        bank->release_bank(local_layer);
                    }
                    if (route_trace.prefill) {
                        std::vector<int> trace_ids(pf.pinned_all_ids, pf.pinned_all_ids + total_asg);
                        trace_prefill_layer(l, wpos, n, trace_ids, before);
                    }
                }
                // Deterministic reduction in fixed k = 0..K-1 order (bit-identical across bank sizes/residency).
                moe_common::moe_sum(pf.down_b, pf.weights, cfg.n_expert_shared ? pf.y : nullptr, pf.y, K, H, s(), n);
            }

            // Apply FFN mHC residual post across sub-chunks.
            hc_post_window(pf.y, pf.h, pf.post, pf.comb, n);
            if (dspark_keep_n > 0) dspark->capture_tap(l, pf.h, pf.pre, dspark_keep_off, dspark_keep_n);
            lap(Ds41Prof::expert);
            if ((!tp || tp->rank() == 0) && prefill_observer) {
                const uint32_t layer_done = uint32_t(wpos) + uint32_t(uint64_t(n) * uint64_t(l - lo + 1) / uint64_t(cfg.n_layer));
                prefill_completed(s(), layer_done, full_total, cached);
            }
        }

        gate.commit();
        if (hi < cfg.n_layer) {
            relay_buffers(outgoing, true, wpos, n, pf.h, pf.pre, pf.topk_counts, pf.topk_ids, pf.cand, pf.cand_stride);
            lap(Ds41Prof::relay_send);
            if (do_sample && bank && (borrow.release_work_after || bank->refill_queued())) {
                // Final window sent to the next rank: once send completes, release pf_work and seed
                // this rank's borrowed banks while downstream ranks compute the remaining layers.
                // Cap the extra refill to current_peer_drip_budget() so rank 0 never stalls pick_next_token.
                synchronize();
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
        synchronize();
        lap(Ds41Prof::head);
        if (tp && !tp->alive()) throw std::runtime_error("deepseek41: layer split lost a rank");
        position = uint32_t(wpos + n);
        record_cached(ids, uint32_t(wpos), n);
        valid = true;
        if (prof.on) prof.end_chunk(tp ? tp->rank() : 0, widx, wpos, n, cache_stats());
    } catch (const PrefillCancelled &) {
        finish_prefill_cancel(gate.broadcast);
        throw;
    } catch (...) {
        valid = false;
        cached_tokens.clear();
        if (tp) tp->shutdown();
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
