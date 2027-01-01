#include "nemochonk_cuda_impl.hpp"

#include "debug.hpp"
#include "device_free_cuda.hpp"
#include "prefill_observer.hpp"
#include "tp_comm.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <utility>

namespace tqllm {
namespace {

using Clock = std::chrono::steady_clock;

uint64_t elapsed_us(Clock::time_point a, Clock::time_point b) {
    return uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
}

}  // namespace

void NemoChonkCuda::require_usable() const {
    if (unusable)
        throw std::runtime_error("nemochonk: engine unusable after stream drain or split shutdown failure");
}

void NemoChonkCuda::validate(const uint32_t * ids, uint32_t pos, size_t n) const {
    require_usable();
    if (pos > capacity || n > capacity - pos)
        throw std::invalid_argument("nemochonk: tokens exceed context capacity");
    if (pos && (!valid || pos != position))
        throw std::invalid_argument("nemochonk: forward requires consecutive positions or restart at pos 0");
    if (n && std::any_of(ids, ids + n, [&](uint32_t id) { return id >= vocab(); }))
        throw std::invalid_argument("nemochonk: token ID outside vocabulary");
}

void NemoChonkCuda::synchronize() {
    nemochonk_check(cudaGetLastError(), "launching CUDA kernels");
    nemochonk_check(cudaStreamSynchronize(s()), "synchronizing CUDA stream");
    cpu_out_up.settle();
    mtp_embed_up.settle();
    graph_pos_up.settle();
    gdp_rollback_pending = false;
    check_expert_slots();
}

std::vector<Model::RankDevice> NemoChonkCuda::rank_devices() const {
    return tp ? tp->ranks() : std::vector<Model::RankDevice>{};
}

void NemoChonkCuda::set_sampling(float temperature, float top_p, int top_k, uint64_t seed, float presence) {
    samp.temperature = temperature > 0.0f ? temperature : 0.0f;
    samp.top_p = (top_p > 0.0f && top_p <= 1.0f) ? top_p : 1.0f;
    samp.top_k = top_k > 0 ? top_k : 0;
    samp.seed = seed;
    samp.presence = presence > 0.0f ? presence : 0.0f;
}

void NemoChonkCuda::set_penalties(float repeat, float frequency) {
    samp.repeat = repeat > 0.0f ? repeat : 1.0f;
    samp.frequency = frequency > 0.0f ? frequency : 0.0f;
}

void NemoChonkCuda::set_continuation(int phase) {
    if (phase == 2) {
        if (continuation_phase != 2) {
            const size_t r0 = generated.size() > size_t(kPresenceLastN) ? generated.size() - size_t(kPresenceLastN) : 0;
            cont_recent.assign(generated.begin() + ptrdiff_t(r0), generated.end());
        }
        continuation_phase = 2;
    } else {
        continuation_phase = phase;
        cont_recent.clear();
    }
}

bool NemoChonkCuda::idle_pending() const {
    return !unusable.load(std::memory_order_acquire) &&
           cluster_preload_pending.load(std::memory_order_acquire);
}

void NemoChonkCuda::drain_idle() {
    if (unusable) return;
    try {
        const NemoChonkScopedDevice dev_guard(owner_dev);
        if (!mm_img_host.empty() && active_images.empty() && pending_images.empty()) {
            mm_img_host.clear();
            mm_img_host.shrink_to_fit();
        }
        // Try returning any deferred loans once per idle wake; clear lent_retry_pending beforehand so
        // BankReturn::Later (VRAM still tight, zero progress) does not cause an unbounded idle spin loop.
        lent_retry_pending = false;
        return_device_memory();
        bool dripped_any = false;
        if (bank && bank->refill_queued()) {
            const auto start = Clock::now();
            const size_t step_budget = nemochonk_idle_drip_batch_bytes(
                max_moe_slot_bytes, pcie_h2d_gbps, host_tier_enabled_in_bank);
            const cudaStream_t copies = bank_miss_stream ? bank_miss_stream : s();
            try {
                while (step_budget > 0 && bank->drip_refill(step_budget) > 0) {
                    // drip_from_loader() enqueues async H2D copies on bank_miss_stream (or s() when unsplit);
                    // drain the copy stream per ~10 ms step so the 250 ms budget bounds actual transfer time
                    // instead of queuing an unbounded DMA backlog ahead of the next request.
                    nemochonk_check(cudaStreamSynchronize(copies), "draining idle expert refill copies");
                    dripped_any = true;
                    if (elapsed_us(start, Clock::now()) >= uint64_t(kNemoChonkIdleDrainMs) * 1000u) break;
                }
            } catch (const std::exception & e) {
                const bool is_oom = dynamic_cast<const std::bad_alloc *>(&e) != nullptr ||
                                    std::strstr(e.what(), "out of memory") != nullptr;
                const cudaError_t cerr = cudaGetLastError();
                const bool cuda_ok = (cerr == cudaSuccess || cerr == cudaErrorMemoryAllocation);
                if (!is_oom || !cuda_ok || unusable || (tp && !tp->alive()) || !drain_streams()) throw;
                for (int l = 0; l < n_local_moe; ++l) {
                    try { bank->queue_refill(l, {}); } catch (...) {}
                }
            }
            if (dripped_any) {
                // drip_from_loader() keeps bank->pending/inflight set until the next prepare(); since `copies`
                // already synchronized above, settle full-capacity banks with a 0-miss prepare() so full_bank()
                // and decode graphs activate immediately. Any error here propagates to the outer handler.
                for (int mi = 0; mi < n_local_moe; ++mi) {
                    if (!bank->bank_ready(mi) || bank->slots(mi) < cfg.n_expert) continue;
                    for (int e = 0; e < cfg.n_expert; ++e) {
                        if (bank->resident(mi, e)) {
                            (void) bank->prepare(mi, {e});
                            break;
                        }
                    }
                }
            }
        }
        if (!tp) fit_host_tier();
        if (!dripped_any && preload_paused) {
            maybe_retry_paused_preload_local(/*enforce_cooldown=*/true);
        }
        if (!dripped_any && local_preload_pending) {
            preload_full_banks_step_local(/*throw_on_error=*/false);
        }
        const bool any_more = tp_any_flag(has_actionable_idle_work(), /*throw_on_lost=*/false);
        cluster_preload_pending.store(any_more, std::memory_order_release);
    } catch (...) {
        if (tp) fail();
        throw;
    }
}

void NemoChonkCuda::set_prompt_images(const std::vector<PromptImage> & images) {
    require_usable();
    const NemoChonkScopedDevice dev_guard(owner_dev);
    pending_images.clear();
    if (images.empty()) {
        if (active_images.empty() && !mm_img_host.empty()) {
            mm_img_host.clear();
            mm_img_host.shrink_to_fit();
        }
        return;
    }
    try {
        std::vector<PromptImage> sorted = images;
        std::sort(sorted.begin(), sorted.end(), [](const PromptImage & a, const PromptImage & b) {
            return a.at < b.at;
        });

        // Symmetric validation across all ranks BEFORE any NCCL exchange.
        uint64_t prev_end = 0;
        size_t total_rows = 0;
        for (const auto & im : sorted) {
            if (im.nx <= 0 || im.ny <= 0)
                throw std::invalid_argument("nemochonk: invalid prompt image dimensions");
            const uint64_t count = uint64_t(im.nx) * uint64_t(im.ny);
            if (count == 0 || count > uint64_t(capacity) || uint64_t(im.at) > uint64_t(capacity) - count)
                throw std::invalid_argument("nemochonk: prompt image exceeds context capacity");
            if (uint64_t(im.at) < prev_end)
                throw std::invalid_argument("nemochonk: overlapping prompt images");
            prev_end = uint64_t(im.at) + count;
            total_rows += size_t(count);
        }

        const bool need_nccl_mtp = tp && mtp_enabled && tp->world() > 1;
        const bool need_buf = (lo == 0) || (hi == cfg.n_layer && mtp.loaded);
        if (lo == 0) {
            for (const auto & im : sorted) {
                if (!im.emb) {
                    // On multi-GPU --mtp, peer ranks already passed validation and will wait on NCCL recv.
                    if (need_nccl_mtp) {
                        unusable = true;
                        tp->shutdown();
                    }
                    throw std::invalid_argument("nemochonk: missing prompt image embeddings on rank 0");
                }
            }
        }

        const int H = cfg.hidden;
        if (need_buf) {
            mm_img_host.resize(total_rows * size_t(H));
        }

        std::vector<NemoChonkPendingImage> pending;
        pending.reserve(sorted.size());
        size_t row0 = 0;
        for (const auto & im : sorted) {
            const uint32_t count = uint32_t(uint64_t(im.nx) * uint64_t(im.ny));
            if (lo == 0) {
                nemochonk_check(cudaMemcpyAsync(mm_img_host.data() + row0 * size_t(H), im.emb,
                                                size_t(count) * size_t(H) * sizeof(float),
                                                cudaMemcpyDeviceToHost, s()),
                                "copying prompt image embeddings to host");
            }
            pending.push_back({im.at, count, int32_t(im.nx), int32_t(im.ny), row0, im.key});
            row0 += size_t(count);
        }
        if (lo == 0) synchronize();

        if (need_nccl_mtp) {
            const int last = tp->world() - 1;
            if (tp->rank() == 0 || tp->rank() == last) {
                for (size_t off = 0; off < total_rows; off += size_t(chunk)) {
                    const size_t rows = std::min(size_t(chunk), total_rows - off);
                    const size_t bytes = rows * size_t(H) * sizeof(float);
                    float * host_ptr = mm_img_host.data() + off * size_t(H);
                    if (tp->rank() == 0) {
                        nemochonk_check(cudaMemcpyAsync(x_buf, host_ptr, bytes, cudaMemcpyHostToDevice, s()),
                                        "staging prompt image slice for NCCL");
                    }
                    tp->group_begin();
                    if (tp->rank() == 0) tp->send(x_buf, bytes, last, s());
                    if (tp->rank() == last) tp->recv(x_buf, bytes, 0, s());
                    tp->group_end();
                    if (tp->rank() == last) {
                        nemochonk_check(cudaMemcpyAsync(host_ptr, x_buf, bytes, cudaMemcpyDeviceToHost, s()),
                                        "receiving prompt image slice from NCCL");
                    }
                    synchronize();
                }
            }
            if (!tp->alive()) throw std::runtime_error("nemochonk: layer split lost a peer rank during image transfer");
        }
        pending_images = std::move(pending);
    } catch (const std::invalid_argument &) {
        throw;
    } catch (...) {
        pending_images.clear();
        if (active_images.empty() && !mm_img_host.empty()) {
            mm_img_host.clear();
            mm_img_host.shrink_to_fit();
        }
        if (tp) {
            unusable = true;
            tp->shutdown();
        }
        if (!drain_streams()) unusable = true;
        throw;
    }
}

int NemoChonkCuda::lend_device_memory(size_t bytes) {
    if (!bytes || unusable || !bank) return 0;
    const NemoChonkScopedDevice dev_guard(owner_dev);
    synchronize();
    size_t free_b = device_free_bytes();
    if (free_b < bytes) {
        trim_cuda_mempool();
        free_b = device_free_bytes();
    }
    if (free_b >= bytes) return 0;
    const int lent = banks().lend(bytes);
    require_usable();
    if (lent > 0) {
        lent_retry_pending = true;
        cluster_preload_pending.store(true, std::memory_order_release);
    }
    return lent;
}

BankOwner & NemoChonkCuda::banks() {
    if (!bank_owner) {
        auto ops = bank_owner_ops(*bank);
        ops.loan.free_bytes = [] { return device_free_bytes(); };
        ops.loan.refill = [this](int l, const std::vector<int> & hot) {
            const int cap = bank->plan_slots(l);
            if (!can_refill_lent_bytes(device_free_bytes(), moe_bank_bytes(l, cap), std::max(bank_keep_free, kNemoChonkMinDecodeReserve))) {
                bank->unplan_slots(l);
                return BankReturn::Later;
            }
            const std::vector<int> seat = bank->fit_subset(l, hot);
            load_bank(*bank, l, seat, nemochonk_lent_seed_count(seat.size(), cfg.n_expert_used, cap), size_t(cap));
            return BankReturn::Loaded;
        };
        ops.stale = [this] {
            std::fill(moe_full_gen.begin(), moe_full_gen.end(), 0u);
            clear_bank_decode_graphs();
            if (preload_initialized) {
                refresh_preload_state_local(/*reset_cursor=*/true);
            }
            if (has_actionable_idle_work()) {
                cluster_preload_pending.store(true, std::memory_order_release);
            }
        };
        bank_owner = std::make_unique<BankOwner>(std::move(ops));
    }
    return *bank_owner;
}

void NemoChonkCuda::return_device_memory() noexcept {
    if (!bank_owner || bank_owner->lent().empty()) return;
    if (unusable) {
        (void)bank_owner->take_lent();
        lent_retry_pending = false;
        return;
    }
    const NemoChonkScopedDevice dev_guard(owner_dev);
    (void)cudaDeviceSynchronize();
    trim_cuda_mempool();
    const size_t before_lent = bank_owner->lent().size();
    const auto ret = bank_owner->give_back();
    if (bank_owner->lent().empty()) lent_retry_pending = false;
    if (preload_initialized && ret.loaded == 0 && bank_owner->lent().size() < before_lent) {
        refresh_preload_state_local(/*reset_cursor=*/true);
    }
    if (has_actionable_idle_work()) {
        cluster_preload_pending.store(true, std::memory_order_release);
    }
}

bool NemoChonkCuda::first_logits(std::vector<float> & out) const {
    if (!first_logits_ready || !scores) return false;
    const NemoChonkScopedDevice dev_guard(owner_dev);
    out.resize(size_t(cfg.vocab));
    if (cudaMemcpy(out.data(), scores, out.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return mask_nonfinite_logits(out.data(), int(out.size()));
}

uint32_t NemoChonkCuda::step(uint32_t id, uint32_t pos, bool sample, float * capture) {
    validate(&id, pos, 1);
    if (pos == 0) clear_pending_verify();
    else if (verify_pending.active)
        throw std::logic_error("nemochonk: step() called with an uncommitted verify()");
    pc_drop_all();
    if (host_tier && !host_tier_fitted_once) fit_host_tier();
    try {
        if (pos == 0) shrink_kv_and_regrow(1);
    } catch (...) {
        fail();
        throw;
    }
    first_logits_ready = false;
    return forward(&id, int(pos), 1, sample, capture, /*is_prefill=*/false, /*need_logits_on_rank0=*/true,
                   /*client=*/false);
}

void NemoChonkCuda::verify(const uint32_t * tokens, int n, uint32_t pos, uint32_t * next) {
    if (!tokens || !next || n < 1 || n > kNemoChonkVerifyMax)
        throw std::invalid_argument("nemochonk: verify requires 1.." + std::to_string(kNemoChonkVerifyMax) + " tokens");
    validate(tokens, pos, size_t(n));
    if (pos == 0) clear_pending_verify();
    else if (verify_pending.active)
        throw std::logic_error("nemochonk: verify() called before committing prior verify()");
    pc_drop_all();
    if (host_tier && !host_tier_fitted_once) fit_host_tier();
    try {
        if (pos == 0) shrink_kv_and_regrow(n);
    } catch (...) {
        fail();
        throw;
    }
    first_logits_ready = false;
    forward_verify(tokens, int(pos), n, next, /*client=*/false);
}

void NemoChonkCuda::commit(int k) {
    commit_verify(k);
    if (gdp_rollback_pending) {
        try {
            synchronize();
        } catch (...) {
            fail();
            throw;
        }
    }
}

bool NemoChonkCuda::prefill_state(const std::vector<uint32_t> & ids, uint32_t pos) {
    auto staged_images = std::move(pending_images);
    pending_images.clear();
    active_images.clear();
    validate(ids.data(), pos, ids.size());
    if (pos == 0) clear_pending_verify();
    else if (verify_pending.active)
        throw std::logic_error("nemochonk: prefill_state() called with an uncommitted verify()");
    for (const auto & im : staged_images) {
        if (uint64_t(im.at) < uint64_t(pos) || uint64_t(im.at) + uint64_t(im.count) > uint64_t(pos) + uint64_t(ids.size()))
            throw std::invalid_argument("nemochonk: prompt image spans outside prefill_state range");
    }
    pc_drop_all();
    if (host_tier && !host_tier_fitted_once) fit_host_tier();
    first_logits_ready = false;
    active_images = std::move(staged_images);
    try {
        if (pos == 0) shrink_kv_and_regrow(int(ids.size()));
        ensure_kv_mapped(int(pos + ids.size()));
        finish_preload_for_prompt(ids.size());
        if (pos == 0 && preload_initialized &&
            !nemochonk_finish_preload_for_prompt(ids.size(), cfg.n_expert, cfg.n_expert_used)) {
            cluster_preload_pending.store(tp_any_flag(has_actionable_idle_work(), /*throw_on_lost=*/true),
                                          std::memory_order_release);
        }
        const bool allow_super = prompt_wants_super_window(int(ids.size()));
        for (PrefillCursor cur(pos, pos + ids.size()); !cur.done();) {
            if (!tp && prefill_cancelled()) {
                active_images.clear();
                mm_img_host.clear();
                mm_img_host.shrink_to_fit();
                valid = false;
                throw PrefillCancelled();
            }
            const uint32_t * slice = ids.data() + (cur.at - pos);
            std::vector<int> super_passes;
            const int super_w = allow_super ? choose_super_window(int(cur.left()), &super_passes) : 0;
            const int n = super_w > 0 ? super_w : cur.next(chunk);
            if (super_w > 0) {
                (void)prefill_super_window(slice, int(cur.at), n, /*do_sample=*/false,
                                           /*need_logits_on_rank0=*/false, /*client=*/false, /*ingest_mtp=*/false,
                                           uint32_t(cur.end), pos, 0, 0, &super_passes);
            } else {
                (void)forward(slice, int(cur.at), n, /*sample=*/false, nullptr, /*is_prefill=*/true,
                              /*need_logits_on_rank0=*/false, /*client=*/false);
            }
            cur.take(n);
            if (!tp || tp->rank() == 0) report_prefill(prefill_observer, cur);
        }
        active_images.clear();
        if (!mm_img_host.empty()) {
            mm_img_host.clear();
            mm_img_host.shrink_to_fit();
        }
        return true;
    } catch (const PrefillCancelled &) {
        valid = false;
        active_images.clear();
        if (!mm_img_host.empty()) {
            mm_img_host.clear();
            mm_img_host.shrink_to_fit();
        }
        throw;
    } catch (...) {
        active_images.clear();
        if (!mm_img_host.empty()) {
            mm_img_host.clear();
            mm_img_host.shrink_to_fit();
        }
        fail();
        throw;
    }
}

void NemoChonkCuda::pc_drop_all() noexcept {
    pc_seq.clear();
    pc_imgs.clear();
    pc_live = false;
    mtp_live_ok = false;
    mtp_pending_count = 0;
    pc_snap.pos = 0;
    pc_snap.mtp_valid = false;
    pc_sys.pos = 0;
    pc_sys.mtp_valid = false;
    pc_anchor.pos = 0;
    pc_anchor.mtp_valid = false;
}

void NemoChonkCuda::ensure_prefix_snap_buf(PrefixSnap & snap) {
    if (!gdp_states.empty()) {
        const size_t conv_elems = size_t(cfg.gdp_conv_channels()) * size_t(cfg.gdp_conv_k - 1);
        const size_t s_elems = size_t(cfg.gdp_n_head) * size_t(cfg.gdp_dk) * size_t(cfg.gdp_dv);
        const size_t total = gdp_states.size() * (conv_elems + s_elems);
        if (snap.gdp_elems < total) {
            void * p = nullptr;
            if (cudaMallocHost(&p, total * sizeof(float)) == cudaSuccess) {
                snap.gdp_pinned.reset(p);
                snap.gdp_fallback.clear();
            } else {
                (void)cudaGetLastError();
                snap.gdp_pinned.reset();
                snap.gdp_fallback.resize(total);
            }
            snap.gdp_elems = total;
        }
    }
    if (mtp.loaded && !snap.mtp_h_ptr()) {
        const size_t h_elems = size_t(cfg.hidden);
        void * p = nullptr;
        if (cudaMallocHost(&p, h_elems * sizeof(float)) == cudaSuccess) {
            snap.mtp_h_pinned.reset(p);
            snap.mtp_h_fallback.clear();
        } else {
            (void)cudaGetLastError();
            snap.mtp_h_pinned.reset();
            snap.mtp_h_fallback.resize(h_elems);
        }
    }
}

void NemoChonkCuda::save_prefix_snap(PrefixSnap & snap, uint32_t at_pos) {
    ensure_prefix_snap_buf(snap);
    if (!gdp_states.empty()) {
        const size_t conv_elems = size_t(cfg.gdp_conv_channels()) * size_t(cfg.gdp_conv_k - 1);
        const size_t s_elems = size_t(cfg.gdp_n_head) * size_t(cfg.gdp_dk) * size_t(cfg.gdp_dv);
        const size_t conv_b = conv_elems * sizeof(float);
        const size_t s_b = s_elems * sizeof(float);
        float * dst = snap.gdp_ptr();
        for (const auto & gs : gdp_states) {
            nemochonk_check(cudaMemcpyAsync(dst, gs.conv, conv_b, cudaMemcpyDeviceToHost, s()),
                            "saving GDP conv prefix snapshot");
            dst += conv_elems;
            nemochonk_check(cudaMemcpyAsync(dst, gs.s, s_b, cudaMemcpyDeviceToHost, s()),
                            "saving GDP state prefix snapshot");
            dst += s_elems;
        }
    }
    const bool mtp_ok = mtp_enabled && spec_draft_limit > 0;
    if (mtp.loaded && mtp_ok) {
        nemochonk_check(cudaMemcpyAsync(snap.mtp_h_ptr(), mtp.h_prev_last, size_t(cfg.hidden) * sizeof(float),
                                        cudaMemcpyDeviceToHost, s()),
                        "saving MTP prefix snapshot");
    }
    snap.pos = at_pos;
    snap.mtp_valid = mtp_ok;
}

void NemoChonkCuda::restore_prefix_snap(const PrefixSnap & snap) {
    if (!gdp_states.empty()) {
        const size_t conv_elems = size_t(cfg.gdp_conv_channels()) * size_t(cfg.gdp_conv_k - 1);
        const size_t s_elems = size_t(cfg.gdp_n_head) * size_t(cfg.gdp_dk) * size_t(cfg.gdp_dv);
        const size_t conv_b = conv_elems * sizeof(float);
        const size_t s_b = s_elems * sizeof(float);
        const float * src = snap.gdp_ptr();
        for (auto & gs : gdp_states) {
            nemochonk_check(cudaMemcpyAsync(gs.conv, src, conv_b, cudaMemcpyHostToDevice, s()),
                            "restoring GDP conv prefix snapshot");
            src += conv_elems;
            nemochonk_check(cudaMemcpyAsync(gs.s, src, s_b, cudaMemcpyHostToDevice, s()),
                            "restoring GDP state prefix snapshot");
            src += s_elems;
        }
    }
    if (mtp.loaded && spec_draft_limit > 0) {
        nemochonk_check(cudaMemcpyAsync(mtp.h_prev_last, snap.mtp_h_ptr(), size_t(cfg.hidden) * sizeof(float),
                                        cudaMemcpyHostToDevice, s()),
                        "restoring MTP prefix snapshot");
        mtp.kv_pos = int(snap.pos) - 1;
        mtp.has_prev_h = true;
        mtp.pending_toks.clear();
    }
}

uint32_t NemoChonkCuda::compute_prefix_reuse(const std::vector<uint32_t> & prompt,
                                             const std::vector<ImageSpanKey> & cur_imgs,
                                             bool need_mtp) const {
    if (!prompt_cache_on || unusable || verify_pending.active || pf_session.active) return 0;
    if (prompt.size() <= 1 || prompt.size() > size_t(capacity) || pc_seq.empty()) return 0;
    const bool live_ok = pc_live && valid && pc_seq.size() == size_t(position) && (!need_mtp || mtp_live_ok);
    const uint32_t snap_p = (!need_mtp || pc_snap.mtp_valid) ? pc_snap.pos : 0u;
    const uint32_t sys_p = (!need_mtp || pc_sys.mtp_valid) ? pc_sys.pos : 0u;
    const uint32_t anchor_p = (!need_mtp || pc_anchor.mtp_valid) ? pc_anchor.pos : 0u;
    return pc_shared_prefix(pc_seq, pc_imgs, live_ok, snap_p, sys_p, anchor_p, prompt, cur_imgs);
}

uint32_t NemoChonkCuda::compute_park_reuse(const std::vector<uint32_t> & prompt,
                                           const std::vector<ImageSpanKey> & cur_imgs,
                                           bool need_mtp,
                                           int * best_idx) const {
    if (best_idx) *best_idx = -1;
    if (!prompt_cache_on || unusable || verify_pending.active || pf_session.active) return 0;
    if (prompt.size() <= 1 || prompt.size() > size_t(capacity) || pc_park.empty()) return 0;
    uint32_t best_r = 0;
    uint64_t best_tick = 0;
    int best_k = -1;
    for (size_t k = 0; k < pc_park.size(); ++k) {
        const auto & e = pc_park[k];
        uint32_t r = 0;
        for (const auto & pt : e.points)
            if (!need_mtp || pt.mtp_valid) r = std::max(r, pc_shared_prefix(e.seq, e.imgs, false, pt.pos, prompt, cur_imgs));
        if (r > best_r || (r > 0 && r == best_r && e.lru_tick > best_tick)) {
            best_r = r;
            best_tick = e.lru_tick;
            best_k = int(k);
        }
    }
    if (best_idx) *best_idx = best_k;
    return best_r;
}

// --split layer: every rank holds its own layers' part of a kept conversation. A position counts only when all ranks name
// the same one (0: none); the ranks' free RAM can differ, so what they kept can too.
uint32_t NemoChonkCuda::agree_park_pos(uint32_t mine, bool smallest) const {
    if (!tp) return mine;
    std::vector<uint32_t> all(size_t(tp->world()));
    tp->ctl_all_gather(&mine, all.data(), sizeof mine);
    if (!tp->alive()) throw std::runtime_error("nemochonk: layer split lost a peer rank");
    return nemochonk_agree_park_pos(all, smallest);
}

// Copies the conversation in the K/V to host RAM before a prompt that keeps only its first `keep_below` tokens overwrites it.
// With --split layer every rank calls this for every prompt: it exchanges positions even when this rank has nothing to keep.
void NemoChonkCuda::save_to_park(uint32_t keep_below) {
    if (!prompt_cache_on || unusable) return;
    const bool need_mtp = mtp_enabled && spec_draft_limit > 0;
    std::vector<const PrefixSnap *> snaps;  // ascending, one per position
    for (const PrefixSnap * sn : {&pc_sys, &pc_anchor, &pc_snap}) {
        if (sn->pos < (sn == &pc_sys ? 256u : 64u) || size_t(sn->pos) > pc_seq.size() || (need_mtp && !sn->mtp_valid)) continue;
        if (std::none_of(snaps.begin(), snaps.end(), [&](const PrefixSnap * o) { return o->pos == sn->pos; })) snaps.push_back(sn);
    }
    std::sort(snaps.begin(), snaps.end(), [](const PrefixSnap * a, const PrefixSnap * b) { return a->pos < b->pos; });
    if (!tp && (snaps.empty() || snaps.back()->pos <= keep_below)) return;

    const size_t hd = size_t(cfg.head_dim), id = size_t(cfg.idx_head_dim);
    const size_t mtp_elems = mtp.loaded ? size_t(cfg.hidden) : 0u;
    // an async copy into the snapshots' pinned memory may still run
    synchronize();
    auto point_of = [&](const PrefixSnap & sn) {
        ParkedConv::Point pt;
        pt.pos = sn.pos;
        pt.mtp_valid = sn.mtp_valid;
        if (!gdp_states.empty() && sn.gdp_ptr()) pt.gdp.assign(sn.gdp_ptr(), sn.gdp_ptr() + sn.gdp_elems);
        if (sn.mtp_valid && mtp_elems && sn.mtp_h_ptr()) pt.mtp_h.assign(sn.mtp_h_ptr(), sn.mtp_h_ptr() + mtp_elems);
        return pt;
    };
    auto held = [&] { size_t b = 0; for (const auto & e : pc_park) b += e.host_bytes(); return b; };
    auto budget = [&] {
        const size_t tier_floor = host_tier_enabled_in_bank ? host_tier_reserve_b + host_tier->chunk_bytes() : 0u;
        const size_t sharers = tp ? size_t(std::max(1, tp->local_ranks())) : 1u;  // ranks of this machine share its RAM
        return size_t(nemochonk_park_budget(held() * sharers, host_available_ram_bytes(), host_ram_bytes(), tier_floor)) / sharers;
    };
    // the longest state that fits; a shorter one (the system prompt) is still worth keeping
    size_t need = 0;
    while (!snaps.empty()) {
        const size_t pos = snaps.back()->pos;
        need = pos * sizeof(uint32_t) + attn_caches.size() * pos * (2u * hd + id) * sizeof(uint16_t);
        for (const PrefixSnap * sn : snaps) need += (gdp_states.empty() ? 0u : sn->gdp_elems * sizeof(float)) + mtp_elems * sizeof(float);
        if (need <= budget()) break;
        snaps.pop_back();
    }
    const uint32_t pos = agree_park_pos(snaps.empty() ? 0u : snaps.back()->pos, /*smallest=*/true);
    while (!snaps.empty() && snaps.back()->pos > pos) snaps.pop_back();
    if (snaps.empty() || snaps.back()->pos != pos || pos <= keep_below) return;
    const auto clipped_imgs = clip_image_spans(pc_imgs, pos);

    ParkedConv entry;
    for (size_t k = 0; k < pc_park.size();) {
        auto & e = pc_park[k];
        const uint32_t n = uint32_t(std::min(e.seq.size(), size_t(pos)));
        if (!std::equal(e.seq.begin(), e.seq.begin() + n, pc_seq.begin()) || image_prefix_limit(e.imgs, clipped_imgs, n) != n) { ++k; continue; }
        if (e.seq.size() >= size_t(pos) && (!need_mtp || e.points.back().mtp_valid)) {  // held already, maybe without these points
            for (const PrefixSnap * sn : snaps) {
                const auto at = std::lower_bound(e.points.begin(), e.points.end(), sn->pos, [](const ParkedConv::Point & p, uint32_t v) { return p.pos < v; });
                if (at != e.points.end() && at->pos == sn->pos) { if (!at->mtp_valid) *at = point_of(*sn); }
                else e.points.insert(at, point_of(*sn));
            }
            e.lru_tick = ++pc_park_clock;
            return;
        }
        // an earlier turn of this conversation: its system prompt point moves over, the rest is replaced
        if (e.points.front().pos < snaps.front()->pos && (!need_mtp || e.points.front().mtp_valid)) entry.points.assign(1, std::move(e.points.front()));
        pc_park.erase(pc_park.begin() + ptrdiff_t(k));
    }
    constexpr size_t kMaxParkEntries = 8;
    while (!pc_park.empty() && (pc_park.size() >= kMaxParkEntries || held() + need > budget())) {
        pc_park.erase(std::min_element(pc_park.begin(), pc_park.end(),
                                       [](const ParkedConv & a, const ParkedConv & b) { return a.lru_tick < b.lru_tick; }));
    }

    entry.seq.assign(pc_seq.begin(), pc_seq.begin() + ptrdiff_t(pos));
    entry.imgs = clipped_imgs;
    entry.lru_tick = ++pc_park_clock;
    for (const PrefixSnap * sn : snaps) entry.points.push_back(point_of(*sn));
    if (!attn_caches.empty()) {
        entry.dsa_kv.resize(attn_caches.size() * size_t(pos) * (2u * hd + id));
        uint16_t * dst = entry.dsa_kv.data();
        const size_t k_b = size_t(pos) * hd * sizeof(uint16_t);
        const size_t ik_b = size_t(pos) * id * sizeof(uint16_t);
        for (const auto & ac : attn_caches) {
            nemochonk_check(cudaMemcpyAsync(dst, ac.k, k_b, cudaMemcpyDeviceToHost, s()), "parking DSA K prefix");
            dst += size_t(pos) * hd;
            nemochonk_check(cudaMemcpyAsync(dst, ac.v, k_b, cudaMemcpyDeviceToHost, s()), "parking DSA V prefix");
            dst += size_t(pos) * hd;
            nemochonk_check(cudaMemcpyAsync(dst, ac.ik, ik_b, cudaMemcpyDeviceToHost, s()), "parking DSA IK prefix");
            dst += size_t(pos) * id;
        }
        synchronize();
    }
    pc_park.push_back(std::move(entry));
}

void NemoChonkCuda::restore_from_park(int park_idx, uint32_t pos) {
    if (park_idx < 0 || size_t(park_idx) >= pc_park.size()) return;
    auto & entry = pc_park[size_t(park_idx)];
    const auto pt = std::find_if(entry.points.begin(), entry.points.end(), [&](const ParkedConv::Point & p) { return p.pos == pos; });
    if (pt == entry.points.end()) throw std::logic_error("nemochonk: parked conversation has no state at this position");
    ensure_kv_mapped(int(pos));  // a short prompt in between gave the rows above its own back
    entry.lru_tick = ++pc_park_clock;

    if (!gdp_states.empty() && !pt->gdp.empty()) {
        const size_t conv_elems = size_t(cfg.gdp_conv_channels()) * size_t(cfg.gdp_conv_k - 1);
        const size_t s_elems = size_t(cfg.gdp_n_head) * size_t(cfg.gdp_dk) * size_t(cfg.gdp_dv);
        const float * src = pt->gdp.data();
        for (auto & gs : gdp_states) {
            nemochonk_check(cudaMemcpyAsync(gs.conv, src, conv_elems * sizeof(float), cudaMemcpyHostToDevice, s()),
                            "restoring parked GDP conv");
            src += conv_elems;
            nemochonk_check(cudaMemcpyAsync(gs.s, src, s_elems * sizeof(float), cudaMemcpyHostToDevice, s()),
                            "restoring parked GDP state");
            src += s_elems;
        }
    }
    if (!attn_caches.empty() && !entry.dsa_kv.empty()) {
        const size_t hd = size_t(cfg.head_dim);
        const size_t id = size_t(cfg.idx_head_dim);
        const size_t rows = entry.seq.size();  // the entry can be longer than what is restored
        const uint16_t * src = entry.dsa_kv.data();
        const size_t k_b = size_t(pos) * hd * sizeof(uint16_t);
        const size_t ik_b = size_t(pos) * id * sizeof(uint16_t);
        for (auto & ac : attn_caches) {
            nemochonk_check(cudaMemcpyAsync(ac.k, src, k_b, cudaMemcpyHostToDevice, s()), "restoring parked DSA K");
            src += rows * hd;
            nemochonk_check(cudaMemcpyAsync(ac.v, src, k_b, cudaMemcpyHostToDevice, s()), "restoring parked DSA V");
            src += rows * hd;
            nemochonk_check(cudaMemcpyAsync(ac.ik, src, ik_b, cudaMemcpyHostToDevice, s()), "restoring parked DSA IK");
            src += rows * id;
        }
    }
    bool mtp_restored = false;
    if (mtp.loaded && pt->mtp_valid && !pt->mtp_h.empty()) {
        nemochonk_check(cudaMemcpyAsync(mtp.h_prev_last, pt->mtp_h.data(), size_t(cfg.hidden) * sizeof(float),
                                        cudaMemcpyHostToDevice, s()),
                        "restoring parked MTP state");
        mtp.kv_pos = int(pos) - 1;
        mtp.has_prev_h = true;
        mtp.pending_toks.clear();
        mtp_restored = true;
    }
    pc_seq.assign(entry.seq.begin(), entry.seq.begin() + ptrdiff_t(pos));
    pc_imgs = clip_image_spans(entry.imgs, pos);
    save_prefix_snap(pc_snap, pos);
    pc_snap.mtp_valid = mtp_restored;
    pc_anchor.pos = 0;
    pc_anchor.mtp_valid = false;
    pc_sys.pos = 0;
    pc_sys.mtp_valid = false;
}

uint32_t NemoChonkCuda::prefix_reuse(int slot, const std::vector<uint32_t> & prompt) const {
    if (slot != 0) return 0u;
    return std::max(compute_prefix_reuse(prompt, {}, mtp_enabled),
                    compute_park_reuse(prompt, {}, mtp_enabled));
}

uint32_t NemoChonkCuda::prefix_reuse(int slot, const std::vector<uint32_t> & prompt,
                                     const std::vector<PromptImage> & images) const {
    if (slot != 0) return 0u;
    const auto keys = make_image_span_keys(images);
    return std::max(compute_prefix_reuse(prompt, keys, mtp_enabled),
                    compute_park_reuse(prompt, keys, mtp_enabled));
}

void NemoChonkCuda::spec_abort(int) {
    pf_session = PrefillSession{};
    pending_images.clear();
    active_images.clear();
    mm_img_host.clear();
    mm_img_host.shrink_to_fit();
    pc_drop_all();
    clear_pending_verify();
    generated.clear();
    cont_recent.clear();
    continuation_phase = 0;
    copy_idx.reset();
    mtp.kv_pos = 0;
    mtp.has_prev_h = false;
    mtp.pending_toks.clear();
    pending_async_promotes.clear();
    spec_count = {};
    spec_reject_streak = 0;
    first_logits_ready = false;
    valid = false;
}

void NemoChonkCuda::spec_prefill_begin(const std::vector<uint32_t> & ids, uint32_t limit, int drafts) {
    auto staged_images = std::move(pending_images);
    pending_images.clear();
    active_images.clear();
    if (ids.empty()) throw std::invalid_argument("nemochonk: empty prompt");
    validate(ids.data(), 0, ids.size());
    for (const auto & im : staged_images) {
        if (uint64_t(im.at) + uint64_t(im.count) > uint64_t(ids.size())) {
            throw std::invalid_argument("nemochonk: prompt image spans past end of prompt");
        }
    }
    try {
        if (host_tier && !host_tier_fitted_once) fit_host_tier();
        rebalance_host_tier_across_ranks();
        clear_pending_verify();
        active_images = std::move(staged_images);
        std::vector<ImageSpanKey> cur_imgs;
        cur_imgs.reserve(active_images.size());
        for (const auto & im : active_images) {
            cur_imgs.push_back({im.at, im.count, im.nx, im.ny, im.key});
        }
        spec_count = {};
        spec_reject_streak = 0;
        // MTP (when enabled) or SuffixCopy speculative drafting when drafts >= 0.
        // Default MTP adapts 1..7 on VRAM-heavy full-RAM (tier 0) or 0..6 with cumulative-prob gating (tiers 1..3).
        // When MTP is absent, auto SuffixCopy is disabled under partial VRAM MoE residency (`any_partial_moe`).
        spec_draft_explicit = (drafts > 0);
        const int def_draft = mtp_enabled ? (kNemoChonkVerifyMax - 1) : (any_partial_moe ? 0 : 4);
        spec_draft_limit = (drafts < 0) ? 0
                         : (drafts == 0) ? def_draft
                         : std::min(drafts, kNemoChonkVerifyMax - 1);
        mtp_cur_depth = (mtp_enabled && !spec_draft_explicit)
                            ? std::min(2, spec_draft_limit)
                            : spec_draft_limit;
        const bool need_mtp = mtp_enabled && spec_draft_limit > 0;

        uint32_t resume = compute_prefix_reuse(ids, cur_imgs, need_mtp);
        int park_idx = -1;
        const uint32_t park_resume = agree_park_pos(compute_park_reuse(ids, cur_imgs, need_mtp, &park_idx));

        // Before overwriting in-place GPU KV past `min(resume, park_resume)` (or from 0 on a user switch),
        // park the active conversation and its restore points in host RAM.
        if (prompt_cache_on) save_to_park((park_resume > resume) ? 0u : resume);

        bool restored = false;
        if (park_resume > resume) {
            // Re-resolve after save_to_park(): it can have dropped the entry to make room. Then the device's own state serves.
            const uint32_t r2 = agree_park_pos(compute_park_reuse(ids, cur_imgs, need_mtp, &park_idx));
            if (r2 > resume) {
                restore_from_park(park_idx, r2);
                resume = r2;
                restored = true;
            }
        }
        if (!restored && resume > 0) {
            if (pc_live && valid && resume == uint32_t(pc_seq.size()) && (!need_mtp || mtp_live_ok)) {
                if (need_mtp && mtp.loaded) mtp_catchup_for_live_resume(resume);
            } else if (resume == pc_snap.pos && (!need_mtp || pc_snap.mtp_valid)) {
                restore_prefix_snap(pc_snap);
            } else if (resume == pc_anchor.pos && (!need_mtp || pc_anchor.mtp_valid)) {
                restore_prefix_snap(pc_anchor);
            } else if (resume == pc_sys.pos && (!need_mtp || pc_sys.mtp_valid)) {
                restore_prefix_snap(pc_sys);
            } else {
                resume = 0;
            }
        }
        reused_ = resume;
        if (pc_snap.pos > resume) {
            pc_snap.pos = 0;
            pc_snap.mtp_valid = false;
        }
        if (pc_anchor.pos > resume) {
            pc_anchor.pos = 0;
            pc_anchor.mtp_valid = false;
        }
        if (pc_sys.pos > resume) {
            pc_sys.pos = 0;
            pc_sys.mtp_valid = false;
        }
        if (resume == 0) {
            pc_seq.clear();
            pc_imgs.clear();
            mtp.kv_pos = 0;
            mtp.has_prev_h = false;
            mtp.pending_toks.clear();
            position = 0;
        } else {
            pc_seq.resize(resume);
            pc_imgs = clip_image_spans(pc_imgs, resume);
            position = resume;
            valid = true;
            if (!need_mtp) {
                mtp.kv_pos = 0;
                mtp.has_prev_h = false;
                mtp.pending_toks.clear();
            }
            if (!tp || tp->rank() == 0) {
                std::fprintf(stderr, "nemochonk: prompt cache: %u of %zu prompt tokens reused\n", resume, ids.size());
            }
        }
        // Safe for resume > 0 too: snapshots above `resume` were invalidated above and `ids.size() > resume`,
        // so reclaiming unused >16K KV granules never touches [0, resume) and regrows banks on shared-system prompts.
        shrink_kv_and_regrow(int(ids.size()));
        pc_live = false;
        mtp_live_ok = false;
        mtp_pending_count = 0;

        std::vector<size_t> boundaries = nemochonk_turn_boundaries(ids, tok_inst, tok_inst_end, cur_imgs);
        auto inside_image = [&](size_t p) {
            for (const auto & im : cur_imgs) {
                if (uint64_t(im.at) < uint64_t(p) && uint64_t(p) < uint64_t(im.at) + uint64_t(im.count)) return true;
            }
            return false;
        };
        size_t sys_target = 0;
        if (prompt_cache_on && tok_inst != ~0u) {
            for (size_t i = 1; i < ids.size(); ++i) {
                if (ids[i] == tok_inst) {
                    if (i >= 256u && i > size_t(resume) && !inside_image(i)) sys_target = i;
                    break;
                }
            }
        }
        size_t anchor_target = 0;
        if (prompt_cache_on && tok_inst_end != ~0u) {
            for (size_t i = ids.size(); i-- > 0;) {
                if (ids[i] == tok_inst_end) {
                    const size_t a = i + 1;
                    if (a > 0 && a < ids.size()) {
                        if (a <= size_t(resume)) {
                            if (a == size_t(pc_snap.pos) && a != size_t(pc_anchor.pos) && a != size_t(pc_sys.pos)) {
                                std::swap(pc_snap, pc_anchor);
                                pc_snap.pos = 0;
                                pc_snap.mtp_valid = false;
                            }
                        } else if (a > sys_target && !inside_image(a)) {
                            anchor_target = a;
                        }
                    }
                    break;
                }
            }
        }

        copy_idx.reset();
        if (copy_index_on()) {
            const size_t tail = mtp_enabled ? std::min<size_t>(ids.size(), size_t(65536)) : ids.size();
            copy_idx.append(ids.data() + (ids.size() - tail), tail);
        }

        generated.clear();
        first_logits_ready = false;
        generation_limit = uint32_t(std::min<size_t>(size_t(limit), size_t(capacity) - ids.size() + 1u));
        ensure_kv_mapped(int(ids.size()));
        finish_preload_for_prompt(ids.size() - size_t(resume));
        // Classify cluster offload tier AFTER shrink_kv_and_regrow() + ensure_kv_mapped() so live VRAM bank
        // residency reflects the exact post-KV-resize capacities used during prefill and decode, and carry any
        // rank's actionable idle work (e.g. rank > 0 regrow on a short prompt) in the same collective.
        {
            const uint64_t vram_b = current_vram_bank_bytes();
            const uint64_t ht_att_b = (host_tier && host_tier_enabled_in_bank)
                                          ? uint64_t(host_tier->attached_chunks()) * uint64_t(host_tier->chunk_bytes())
                                          : 0u;
            struct PromptMeta {
                int32_t spill = 0;
                int32_t idle = 0;
            } local_meta{
                nemochonk_nvme_spill_tier(
                    host_tier_scan_bypass, vram_b + ht_att_b,
                    uint64_t(host_tier_total_experts_b), vram_b, /*host_tier_active=*/ht_att_b > 0),
                has_actionable_idle_work() ? 1 : 0,
            };
            bool any_idle = local_meta.idle != 0;
            if (tp) {
                std::vector<PromptMeta> all_meta(size_t(tp->world()));
                tp->ctl_all_gather(&local_meta, all_meta.data(), sizeof(local_meta));
                if (!tp->alive()) throw std::runtime_error("nemochonk: layer split lost a peer rank");
                local_meta.spill = 0;
                any_idle = false;
                for (const auto & m : all_meta) {
                    local_meta.spill = std::max(local_meta.spill, m.spill);
                    if (m.idle != 0) any_idle = true;
                }
            }
            cluster_nvme_spill_tier = int(local_meta.spill);
            cluster_preload_pending.store(any_idle, std::memory_order_release);
        }
        pf_session = PrefillSession{};
        pf_session.active = true;
        pf_session.prompt = ids;
        pf_session.img_keys = std::move(cur_imgs);
        pf_session.boundaries = std::move(boundaries);
        pf_session.cur = PrefillCursor(resume, ids.size());
        pf_session.sys_target = sys_target;
        pf_session.anchor_target = anchor_target;
        pf_session.allow_super = prompt_wants_super_window(int(ids.size() - size_t(resume)));
        pf_session.start = Clock::now();
    } catch (const PrefillCancelled &) {
        spec_abort(0);
        throw;
    } catch (...) {
        fail();
        throw;
    }
}

bool NemoChonkCuda::spec_prefill_step() {
    if (!pf_session.active) return false;
    require_usable();
    if (!tp && prefill_cancelled()) {
        spec_abort(0);
        throw PrefillCancelled();
    }
    try {
        PrefillCursor & cur = pf_session.cur;
        const size_t total = cur.end;
        const int pos = int(cur.at);
        std::vector<int> super_passes;
        const int super_w = pf_session.allow_super ? choose_super_window(int(cur.left()), &super_passes) : 0;
        // a super-window keeps the states at the two targets on its way; chunked prefills stop at prefix-invariant turn boundaries
        const int n = super_w > 0 ? super_w : cur.next(chunk, pf_session.boundaries);
        const bool is_last = cur.last(n);

        const uint32_t tok = (super_w > 0)
            ? prefill_super_window(pf_session.prompt.data() + cur.at, pos, n,
                                   /*do_sample=*/is_last, /*need_logits_on_rank0=*/is_last, /*client=*/true,
                                   /*ingest_mtp=*/mtp.loaded && spec_draft_limit > 0,
                                   uint32_t(total), uint32_t(cur.begin),
                                   pf_session.sys_target, pf_session.anchor_target, &super_passes)
            : forward(pf_session.prompt.data() + cur.at, pos, n,
                      /*sample=*/is_last, nullptr, /*is_prefill=*/true,
                      /*need_logits_on_rank0=*/is_last, /*client=*/true,
                      /*ingest_mtp=*/mtp.loaded && spec_draft_limit > 0);
        cur.take(n);
        if (cur.at == pf_session.sys_target) save_prefix_snap(pc_sys, uint32_t(cur.at));
        if (cur.at == pf_session.anchor_target) save_prefix_snap(pc_anchor, uint32_t(cur.at));
        if (!tp || tp->rank() == 0) report_prefill(prefill_observer, cur);
        if (!is_last) return true;

        if (prompt_cache_on) {
            save_prefix_snap(pc_snap, uint32_t(total));
            pc_seq = pf_session.prompt;
            pc_imgs = pf_session.img_keys;
            pc_live = true;
        }

        pending_token = tok;
        first_logits_ready = (scores != nullptr);
        if (mtp_enabled && spec_draft_limit > 0) {
            if (mtp.loaded) {
                nemochonk_check(cudaMemcpyAsync(mtp.h_in, mtp.h_prev_last, size_t(cfg.hidden) * sizeof(float),
                                                cudaMemcpyDeviceToDevice, s()), "staging initial MTP h_in");
                mtp.pending_toks = {pending_token};
            }
            mtp_pending_count = 1;
            mtp_live_ok = true;
        }
        if (generation_limit > 0 && (ignore_eos || pending_token != eos())) {
            generated.push_back(pending_token);
            if (copy_index_on()) copy_idx.append(pending_token);
        }
        prefill_done = Clock::now();
        prefill_us = elapsed_us(pf_session.start, prefill_done);
        pf_session = PrefillSession{};
        if (!active_images.empty()) {
            active_images.clear();
            if (!mm_img_host.empty()) {
                mm_img_host.clear();
                mm_img_host.shrink_to_fit();
            }
        }
        if (first_token_hook) first_token_hook();
        return false;
    } catch (const PrefillCancelled &) {
        spec_abort(0);
        throw;
    } catch (...) {
        fail();
        throw;
    }
}

void NemoChonkCuda::spec_begin(const std::vector<uint32_t> & ids, uint32_t limit, int drafts) {
    spec_prefill_begin(ids, limit, drafts);
    while (spec_prefill_step()) {}
}

// One decode step for the shared runner (spec_runner.hpp): MTP or copy drafts, the verify block, the exact GDP rollback.
struct NemoChonkCuda::StepOps {
    NemoChonkCuda & e;
    std::array<uint32_t, kNemoChonkVerifyMax> next{};  // the model's token after each verify row
    bool used_copy_fallback = false;

    bool ends(uint32_t t) const { return !e.ignore_eos && t == e.eos(); }
    void begin() {}
    int depth() const {
        if (!e.mtp_enabled || e.spec_draft_explicit) return e.spec_draft_limit;
        return e.uses_cum_prob_mtp_gate() ? nemochonk_mtp_max_depth(e.spec_draft_limit, true) : e.mtp_cur_depth;
    }
    bool draft(int budget, spec::SpecBlock<> & b) {
        std::vector<uint32_t> d;
        used_copy_fallback = false;
        if (e.mtp_enabled) {
            bool mtp_stopped_eos = false;
            e.mtp_draft_tokens(budget, d, /*client=*/true, &mtp_stopped_eos);
            if (e.copy_index_on() && d.empty() && !mtp_stopped_eos && e.samp.temperature <= 0.0f && e.spec_reject_streak < 2) {
                d = e.copy_idx.propose(budget);
                if (!d.empty()) {
                    if (e.cluster_nvme_spill_tier > 0) {
                        if (e.copy_idx.last_consensus() >= 2) {
                            d.resize(size_t(std::min<int>(e.copy_idx.last_consensus(), int(d.size()))));
                        } else {
                            d.clear();
                        }
                    }
                    if (!e.ignore_eos) {
                        for (size_t i = 0; i < d.size(); ++i) {
                            if (d[i] == e.eos()) { d.resize(i); break; }
                        }
                    }
                    used_copy_fallback = !d.empty();
                    if (used_copy_fallback && e.mtp.loaded) e.mtp.last_draft_probs.clear();
                }
            }
        } else if (e.spec_reject_streak < 3) {
            d = e.copy_idx.propose(budget);
        }
        b.append(d.begin(), d.end());
        return !d.empty();
    }
    uint32_t plain(uint32_t anchor) {
        const uint32_t tok = e.forward(&anchor, int(e.position), 1, /*sample=*/true, nullptr, /*is_prefill=*/false,
                                       /*need_logits_on_rank0=*/false, /*client=*/true);
        if (e.pc_live) e.pc_seq.push_back(anchor);
        if (e.mtp_enabled && e.spec_draft_limit > 0) {
            if (e.mtp_pending_count < kNemoChonkVerifyMax) {
                if (e.mtp.loaded) {
                    const size_t cur_p = e.mtp.pending_toks.size();
                    nemochonk_check(cudaMemcpyAsync(e.mtp.h_in + cur_p * size_t(e.cfg.hidden), e.mtp.h_prev_last,
                                                    size_t(e.cfg.hidden) * sizeof(float),
                                                    cudaMemcpyDeviceToDevice, e.s()), "staging single-step MTP h_in");
                    e.mtp.pending_toks.push_back(tok);
                }
                ++e.mtp_pending_count;
            } else {
                if (e.mtp.loaded) e.mtp.pending_toks.clear();
                e.mtp_pending_count = 0;
                e.mtp_live_ok = false;
            }
        }
        if (e.spec_reject_streak > 0) --e.spec_reject_streak;
        return tok;
    }
    void verify(spec::SpecBlock<> & b) {
        e.forward_verify(b.tok.data(), int(e.position), b.rows(), next.data(), /*client=*/true);
    }
    uint32_t target(const spec::SpecBlock<> &, int row, int) const { return next[size_t(row)]; }
    void commit(const spec::SpecBlock<> & b, const spec::SpecWalk<> & w) {
        const int accepted = w.accepted(), drafted = b.drafts();
        e.commit_verify(w.rows());
        if (e.pc_live) e.pc_seq.insert(e.pc_seq.end(), b.tok.begin(), b.tok.begin() + w.rows());
        if (e.mtp_enabled && e.spec_draft_limit > 0) {
            if (e.mtp.loaded) e.mtp_record_verify_commit(next.data(), accepted);
            e.mtp_pending_count = w.rows();
        }
        if (e.mtp_enabled && e.mtp.loaded && debug_on("profile")) {
            for (size_t i = 0; i < size_t(drafted) && i < e.mtp.last_draft_probs.size(); ++i) {
                const float p = e.mtp.last_draft_probs[i];
                const size_t bi = p < 0.55f ? 0u : (p < 0.65f ? 1u : (p < 0.75f ? 2u : (p < 0.85f ? 3u : (p < 0.95f ? 4u : 5u))));
                const size_t di = std::min<size_t>(i, 5u);
                ++e.dec_prof.mtp_bin_draft[bi];
                ++e.dec_prof.mtp_d_draft[di];
                if (int(i) < accepted) {
                    ++e.dec_prof.mtp_bin_acc[bi];
                    ++e.dec_prof.mtp_d_acc[di];
                }
            }
        }
        e.spec_reject_streak = (accepted == 0) ? (e.spec_reject_streak + 1) : 0;
        if (e.mtp_enabled && !used_copy_fallback && !e.spec_draft_explicit && !e.uses_cum_prob_mtp_gate() &&
            e.spec_draft_limit >= 2) {
            const int max_d = nemochonk_mtp_max_depth(e.spec_draft_limit, false);
            int & depth = e.mtp_cur_depth;
            if (accepted == drafted && drafted == depth) depth = std::min(max_d, depth + 1);
            else if (accepted == 0 && e.spec_reject_streak >= 2) depth = std::max(1, depth - 1);
            else if (accepted + 2 <= drafted) depth = std::max(2, depth - 1);
        }
    }
    void emitted(const uint32_t * t, size_t n) {
        if (e.copy_index_on() && n > 0) e.copy_idx.append(t, n);
    }
};

bool NemoChonkCuda::spec_advance() {
    require_usable();
    if (!valid) throw std::logic_error("nemochonk: spec_advance() called in invalid state");
    first_logits_ready = false;
    try {
        uint32_t pos = position;  // forward and commit_verify move the engine's own
        const bool more = spec_runner.advance({generated, pending_token, pos, generation_limit, capacity}, spec_count, StepOps{*this});
        if (more && local_preload_pending) preload_during_decode_step();
        return more;
    } catch (...) {
        fail();
        throw;
    }
}

void NemoChonkCuda::log_host_tier_profile() const {
    if (!debug_on("profile")) return;
    const auto gs = decode_graph_stats();
    if (gs.captures > 0 || gs.replays > 0 || gs.invalidations > 0) {
        std::fprintf(stderr,
                     "nemochonk[decode_graph]: blocks %d..%d captures=%llu replays=%llu invalidations=%llu live=%zu\n",
                     lo, hi - 1,
                     static_cast<unsigned long long>(gs.captures),
                     static_cast<unsigned long long>(gs.replays),
                     static_cast<unsigned long long>(gs.invalidations),
                     gs.live_execs);
    }
    const auto lgs = layer_graph_stats();
    if (lgs.captures > 0 || lgs.replays > 0 || lgs.invalidations > 0) {
        std::fprintf(stderr,
                     "nemochonk[layer_graph]: blocks %d..%d captures=%llu replays=%llu invalidations=%llu live=%zu\n",
                     lo, hi - 1,
                     static_cast<unsigned long long>(lgs.captures),
                     static_cast<unsigned long long>(lgs.replays),
                     static_cast<unsigned long long>(lgs.invalidations),
                     lgs.live_execs);
    }
    if (!host_tier || !host_tier_enabled_in_bank) return;
    const auto ix = host_tier->index_stats();
    const auto st = host_tier->stats();
    const double total_lookups = double(ix.hits + ix.misses);
    const double hit_pct = total_lookups > 0.0 ? (100.0 * double(ix.hits) / total_lookups) : 0.0;
    const double io_gib = double(st.load_bytes + st.stream_read_bytes) / double(size_t(1) << 30);
    const int attached = host_tier->attached_chunks();
    const int target = (host_tier_target_chunks > 0) ? std::max(attached, host_tier_target_chunks) : host_tier->chunks();
    std::fprintf(stderr,
                 "nemochonk[profile]: blocks %d..%d host_tier=%d/%d chunks (%.2f GiB) "
                 "hits=%llu misses=%llu (%.1f%%) evict=%llu bypass=%llu fences=%llu dec_disk=%llu io=%.2f GiB\n",
                 lo, hi - 1, attached, target,
                 double(host_tier->usable_bytes()) / double(size_t(1) << 30),
                 static_cast<unsigned long long>(ix.hits),
                 static_cast<unsigned long long>(ix.misses), hit_pct,
                 static_cast<unsigned long long>(ix.evictions),
                 static_cast<unsigned long long>(ix.bypassed),
                 static_cast<unsigned long long>(ix.fences),
                 static_cast<unsigned long long>(decode_disk_misses_total), io_gib);
    if (dec_prof.ram_exps > 0 || dec_prof.disk_exps > 0) {
        std::fprintf(stderr,
                     "nemochonk[dec_prof]: blocks %d..%d vram_sub=%.0fms cpu_ram=%.0fms disk_wait=%.0fms disk_exec=%.0fms "
                     "route_w=%.0fms mtp=%.0fms relay=%.0fms | "
                     "exps vram=%llu ram=%llu disk=%llu scr=%llu | nt[1..4+]=%llu/%llu/%llu/%llu\n",
                     lo, hi - 1, dec_prof.vram_submit_ms, dec_prof.cpu_ram_ms, dec_prof.disk_wait_ms, dec_prof.disk_exec_ms,
                     dec_prof.route_wait_ms, dec_prof.mtp_ms, dec_prof.relay_ms,
                     static_cast<unsigned long long>(dec_prof.vram_exps),
                     static_cast<unsigned long long>(dec_prof.ram_exps),
                     static_cast<unsigned long long>(dec_prof.disk_exps),
                     static_cast<unsigned long long>(dec_prof.gpu_scr_exps),
                     static_cast<unsigned long long>(dec_prof.nt_hist[1]),
                     static_cast<unsigned long long>(dec_prof.nt_hist[2]),
                     static_cast<unsigned long long>(dec_prof.nt_hist[3]),
                     static_cast<unsigned long long>(dec_prof.nt_hist[4]));
        const double nd_per = dec_prof.ram_nodisk_exps ? (dec_prof.cpu_ram_nodisk_ms / double(dec_prof.ram_nodisk_exps)) : 0.0;
        const double wd_per = dec_prof.ram_withdisk_exps ? (dec_prof.cpu_ram_withdisk_ms / double(dec_prof.ram_withdisk_exps)) : 0.0;
        const double act_pct = dec_prof.cpu_stage.sp_tot_cols
            ? (100.0 * double(dec_prof.cpu_stage.sp_act_cols) / double(dec_prof.cpu_stage.sp_tot_cols))
            : 0.0;
        std::fprintf(stderr,
                     "nemochonk[cpu_xray]: blocks %d..%d nodisk=%.0fms(%llu, %.3fms) withdisk=%.0fms(%llu, %.3fms) "
                     "x_sync=%.0fms | s1_up=%.0fms s2_act=%.0fms s3_dn=%.0fms active_cols=%.1f%%\n",
                     lo, hi - 1, dec_prof.cpu_ram_nodisk_ms,
                     static_cast<unsigned long long>(dec_prof.ram_nodisk_exps), nd_per,
                     dec_prof.cpu_ram_withdisk_ms,
                     static_cast<unsigned long long>(dec_prof.ram_withdisk_exps), wd_per,
                     dec_prof.cpu_x_sync_ms, dec_prof.cpu_stage.s1_up_ms, dec_prof.cpu_stage.s2_act_ms,
                     dec_prof.cpu_stage.s3_dn_ms, act_pct);
        if (!dec_prof.disk_by_mi.empty()) {
            std::fprintf(stderr, "nemochonk[dec_disk_mi]: blocks %d..%d:", lo, hi - 1);
            for (size_t mi = 0; mi < dec_prof.disk_by_mi.size(); ++mi) {
                std::fprintf(stderr, " m%zu=%llu", mi, static_cast<unsigned long long>(dec_prof.disk_by_mi[mi]));
            }
            std::fprintf(stderr, "\n");
        }
        if (mtp.loaded && dec_prof.mtp_d_draft[0] > 0) {
            std::fprintf(stderr, "nemochonk[mtp_cal]: bins[<55,55-65,65-75,75-85,85-95,95+]=");
            for (size_t i = 0; i < 6; ++i) {
                std::fprintf(stderr, "%s%llu/%llu", i ? " " : "",
                             static_cast<unsigned long long>(dec_prof.mtp_bin_acc[i]),
                             static_cast<unsigned long long>(dec_prof.mtp_bin_draft[i]));
            }
            std::fprintf(stderr, " | d[0..5]=");
            for (size_t i = 0; i < 6; ++i) {
                std::fprintf(stderr, "%s%llu/%llu", i ? " " : "",
                             static_cast<unsigned long long>(dec_prof.mtp_d_acc[i]),
                             static_cast<unsigned long long>(dec_prof.mtp_d_draft[i]));
            }
            std::fprintf(stderr, "\n");
        }
    }
}

std::vector<uint32_t> NemoChonkCuda::spec_finish(uint64_t * stats) {
    if (gdp_rollback_pending && !unusable) {
        try {
            synchronize();
        } catch (...) {
            fail();
            throw;
        }
    }
    if (stats) {
        stats[0] = spec_count.steps;
        stats[1] = spec_count.drafted;
        stats[2] = spec_count.accepted;
        stats[3] = elapsed_us(prefill_done, Clock::now());
        stats[4] = prefill_us;
    }
    log_host_tier_profile();
    maybe_retry_paused_preload();
    return generated;
}

void NemoChonkCuda::reset_recurrent_state() {
    const size_t conv_bytes = size_t(cfg.gdp_conv_channels()) * size_t(cfg.gdp_conv_k - 1) * sizeof(float);
    const size_t s_bytes = size_t(cfg.gdp_n_head) * size_t(cfg.gdp_dk) * size_t(cfg.gdp_dv) * sizeof(float);
    for (auto & gs : gdp_states) {
        nemochonk_check(cudaMemsetAsync(gs.conv, 0, conv_bytes, s()), "clearing GDP conv state");
        nemochonk_check(cudaMemsetAsync(gs.s, 0, s_bytes, s()), "clearing GDP recurrent state");
    }
}

void NemoChonkCuda::ensure_verify_snapshots() {
    if (gdp_states.empty() || verify_snapshots_ready) return;
    const size_t conv_elems = size_t(cfg.gdp_conv_channels()) * size_t(cfg.gdp_conv_k - 1);
    const size_t s_elems = size_t(cfg.gdp_n_head) * size_t(cfg.gdp_dk) * size_t(cfg.gdp_dv);
    const size_t V = size_t(kNemoChonkVerifyMax);
    const size_t qd = size_t(cfg.gdp_n_head) * size_t(cfg.gdp_dk);
    const size_t kd = size_t(cfg.gdp_r) * qd;
    const size_t vd = size_t(cfg.gdp_r) * size_t(cfg.gdp_inner);

    const size_t snap_total_b = gdp_states.size() * gdp_verify_snapshot_bytes_per_layer(cfg);
    require_vram_room(snap_total_b, "NemoChonk's GDP verify snapshots");
    // Transactional allocation: on any OOM, staging frees cleanly and verify_snapshots_ready stays false.
    std::vector<NemoChonkAlloc> staged;
    staged.reserve(gdp_states.size() * 7u);
    auto tmp_alloc = [&](size_t count) -> float * {
        void * ptr = nullptr;
        nemochonk_check(cudaMalloc(&ptr, count * sizeof(float)), "allocating GDP verify snapshot");
        staged.emplace_back(ptr);
        return static_cast<float *>(ptr);
    };
    struct SnapPtrs { float *sc, *ss, *vq, *vk, *vv, *va, *vb; };
    std::vector<SnapPtrs> ptrs;
    ptrs.reserve(gdp_states.size());
    for (size_t i = 0; i < gdp_states.size(); ++i) {
        ptrs.push_back({
            tmp_alloc(conv_elems), tmp_alloc(s_elems),
            tmp_alloc(V * qd), tmp_alloc(V * kd), tmp_alloc(V * vd),
            tmp_alloc(V * size_t(cfg.gdp_n_head)),
            tmp_alloc(V * size_t(cfg.gdp_r) * size_t(cfg.gdp_n_head)),
        });
    }
    for (size_t i = 0; i < gdp_states.size(); ++i) {
        auto & gs = gdp_states[i];
        gs.snap_conv = ptrs[i].sc; gs.snap_s = ptrs[i].ss; gs.ver_q_raw = ptrs[i].vq;
        gs.ver_k_raw = ptrs[i].vk; gs.ver_v_raw = ptrs[i].vv; gs.ver_alpha = ptrs[i].va; gs.ver_beta = ptrs[i].vb;
    }
    for (auto & a : staged) memory.push_back(std::move(a));
    verify_snapshots_ready = true;
}

void NemoChonkCuda::ensure_indexer_scores(int n, int seq_len) {
    const size_t need = size_t(n) * size_t(seq_len);
    if (need <= dsa_idx_scores_cap) return;
    clear_dsa_decode_graphs();
    require_usable();
    const bool lazy_kv = dsa_kv.lazy() || dsa_ik_kv.lazy();
    const size_t alloc_n = nemochonk_indexer_scores_elems(n, seq_len, capacity, chunk, kNemoChonkIdxChunk, lazy_kv);
    if (dsa_idx_scores_mem) {
        synchronize();
        dsa_idx_scores_mem.reset(); dsa_idx_scores = nullptr; dsa_idx_scores_cap = 0;
    }
    const size_t need_b = alloc_n * sizeof(float);
    // a K/V mapped in full at load has its reserve already: then only the scores themselves need room
    const size_t keep = lazy_kv ? nemochonk_indexer_shrink_keep(bank_keep_free, kNemoChonkMinDecodeReserve) : 0;
    if (bank && device_free_bytes() < need_b + keep) {
        synchronize();
        trim_cuda_mempool();
        const size_t fr = device_free_bytes();
        if (fr < need_b + keep) {
            (void)banks().shrink((need_b + keep) - fr, moe_floor_slots,
                                 std::max(cfg.n_expert_used, kv_bank_floor_slots), /*keep_full=*/true);
            const size_t fr2 = device_free_bytes();
            if (fr2 < need_b + keep) {
                (void)banks().shrink((need_b + keep) - fr2, std::max(cfg.n_expert_used, kv_bank_floor_slots), /*keep_full=*/true);
            }
        }
    }
    require_vram_room(need_b, "NemoChonk's DSA indexer scores");
    void * ptr = nullptr;
    nemochonk_check(cudaMalloc(&ptr, need_b), "allocating DSA indexer scores");
    dsa_idx_scores_mem.reset(ptr);
    dsa_idx_scores = static_cast<float *>(ptr);
    dsa_idx_scores_cap = alloc_n;
}

std::unique_ptr<Engine> make_nemochonk_engine(const GgufFile & g, NemoChonkConfig cfg, uint32_t context,
                                              LayerRange range, std::shared_ptr<TpComm> comm,
                                              size_t expert_budget, size_t keep_free,
                                              size_t * planned_experts, size_t host_avail,
                                              bool enable_mtp, bool prompt_cache,
                                              int prefill_int8,
                                              NemoChonkDenseQuant dense_quant,
                                              SplitFitHint * fit_hint,
                                              int chunk_override, int super_max_override,
                                              std::optional<size_t> host_tier_rank_budget) {
    return std::make_unique<NemoChonkCuda>(g, std::move(cfg), context, range, std::move(comm),
                                           expert_budget, keep_free, planned_experts, host_avail,
                                           enable_mtp, prompt_cache, prefill_int8, dense_quant, fit_hint,
                                           chunk_override, super_max_override, host_tier_rank_budget);
}

void nemochonk_calibrate_cpu_lane(Engine & engine) {
    if (auto * nc = dynamic_cast<NemoChonkCuda *>(&engine)) nc->calibrate_cpu_lane_once();
}

void nemochonk_fit_host_tier(Engine & engine) {
    if (auto * nc = dynamic_cast<NemoChonkCuda *>(&engine)) {
        nc->fit_host_tier();
    }
}

void nemochonk_init_background_preload(Engine & engine) {
    if (auto * nc = dynamic_cast<NemoChonkCuda *>(&engine)) nc->init_background_preload(/*sync_tp=*/true);
}

void nemochonk_preload_banks(Engine & engine) {
    if (auto * nc = dynamic_cast<NemoChonkCuda *>(&engine)) nc->preload_full_banks();
}

int nemochonk_bank_capacity(const Engine & engine, int layer) {
    if (const auto * nc = dynamic_cast<const NemoChonkCuda *>(&engine)) return nc->bank_capacity_for_layer(layer);
    return 0;
}

bool nemochonk_bank_full(const Engine & engine, int layer) {
    if (const auto * nc = dynamic_cast<const NemoChonkCuda *>(&engine)) return nc->bank_full_for_layer(layer);
    return false;
}

NemoChonkGraphStats nemochonk_decode_graph_stats(const Engine & engine) {
    if (const auto * nc = dynamic_cast<const NemoChonkCuda *>(&engine)) return nc->decode_graph_stats();
    return {};
}

}  // namespace tqllm
