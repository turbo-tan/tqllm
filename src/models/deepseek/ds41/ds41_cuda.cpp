#include "ds41_cuda_impl.hpp"
#include "ds41_dspark.hpp"

#include "common_kernels.cuh"
#include "device_caps.hpp"
#include "device_free_cuda.hpp"
#include "ds41_kernels.cuh"
#include "moe_common.cuh"
#include "prefill_observer.hpp"
#include "quant_kernels.cuh"
#include "stacked_experts.hpp"
#include "tp_comm.hpp"

#include <algorithm>
#include <limits>
#include <numeric>

namespace tqllm {
static_assert(kDs41VerifyDedupCols == tqllm_cuda::kDedupCols &&
              kDs41VerifyDedupStride == tqllm_cuda::kDedupStride,
              "DS41 verify dedup constants must match CUDA kDedupCols/kDedupStride");
namespace {

using Clock = std::chrono::steady_clock;
uint64_t elapsed_us(Clock::time_point start, Clock::time_point end) {
    return uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());
}

}  // namespace

void Ds41Cuda::synchronize() {
    ds41_check(cudaGetLastError(), "launching CUDA kernels");
    ds41_check(cudaStreamSynchronize(s()), "synchronizing CUDA stream");
    pos_ev_pending = false;
}

std::vector<Model::RankDevice> Ds41Cuda::rank_devices() const {
    return tp ? tp->ranks() : std::vector<Model::RankDevice>{};
}

void Ds41Cuda::synchronize_blocking(const char *what) {
    ds41_check(cudaGetLastError(), "launching CUDA kernels");
    if (peer_wait_ev) {
        ds41_check(cudaEventRecord(peer_wait_ev.get(), s()), what);
        ds41_check(cudaEventSynchronize(peer_wait_ev.get()), what);
    } else {
        ds41_check(cudaStreamSynchronize(s()), what);
    }
    pos_ev_pending = false;
}

void Ds41Cuda::lap(Ds41Prof::Phase phase) {
    if (!prof.on) return;
    synchronize();
    prof.lap(phase);
}

void Ds41Cuda::set_sampling(float temperature, float top_p, int top_k, uint64_t seed, float presence) {
    samp.temperature = temperature > 0.f ? temperature : 0.f;
    samp.top_p = (top_p > 0.f && top_p <= 1.f) ? top_p : 1.f;
    samp.top_k = top_k > 0 ? top_k : 0;
    samp.seed = seed;
    samp.presence = presence > 0.f ? presence : 0.f;
}

void Ds41Cuda::set_penalties(float repeat, float frequency) {
    samp.repeat = repeat > 0.f ? repeat : 1.f;
    samp.frequency = frequency > 0.f ? frequency : 0.f;
}

uint32_t Ds41Cuda::prefill_chunk(const uint32_t *ids, int index, int pos, int n, bool sample, bool need_logits_on_rank0,
                                 bool client) {
    if (!prof.on) return forward(ids, pos, n, sample, nullptr, true, need_logits_on_rank0, client);
    prof.begin_chunk(cache_stats(), bank ? bank->host_tier() : nullptr);
    const uint32_t next = forward(ids, pos, n, sample, nullptr, true, need_logits_on_rank0, client);
    prof.end_chunk(tp ? tp->rank() : 0, index, pos, n, cache_stats(), bank ? bank->host_tier() : nullptr);
    return next;
}

void Ds41Cuda::validate(const uint32_t *ids, uint32_t pos, size_t n) const {
    require_usable();
    if (pos > capacity || n > capacity - pos)
        throw std::invalid_argument("deepseek41: tokens exceed context capacity");
    if (pos && (!valid || pos != position))
        throw std::invalid_argument("deepseek41: forward requires consecutive positions or a restart at position zero");
    if (n && std::any_of(ids, ids + n, [&](uint32_t id) { return id >= vocab(); }))
        throw std::invalid_argument("deepseek41: token ID outside vocabulary");
}

uint32_t Ds41Cuda::step(uint32_t id, uint32_t pos, bool sample, float *capture) {
    validate(&id, pos, 1);
    verify_pending = VerifyPending{};
    if (host_tier && !host_tier_fitted_once) {
        try {
            fit_host_tier_for_request(0);
        } catch (...) {
            fail_split_idle();
            Ds41PrefillBorrow empty{};
            fail_prefill_setup(empty);
            throw;
        }
    }
    first_logits_ready = false;
    if (!prof.on) return forward(&id, int(pos), 1, sample, capture, false, true);
    prof.begin_chunk(cache_stats(), bank ? bank->host_tier() : nullptr);
    const uint32_t next = forward(&id, int(pos), 1, sample, capture, false, true);
    prof.end_chunk(tp ? tp->rank() : 0, -1, int(pos), 1, cache_stats(), bank ? bank->host_tier() : nullptr);
    return next;
}

void Ds41Cuda::verify(const uint32_t *tokens, int n, uint32_t pos, uint32_t *next) {
    if (!tokens || !next || n < 1 || n > kDs41VerifyMax)
        throw std::invalid_argument("deepseek41: verify requires 1.." + std::to_string(kDs41VerifyMax) + " tokens");
    if (!ds41_can_verify_tokens(n, ring_rows, cfg.sliding_window))
        throw std::invalid_argument("deepseek41: context too small for safe multi-token verify rollback");
    validate(tokens, pos, size_t(n));
    if (host_tier && !host_tier_fitted_once) {
        try {
            fit_host_tier_for_request(0);
        } catch (...) {
            fail_split_idle();
            Ds41PrefillBorrow empty{};
            fail_prefill_setup(empty);
            throw;
        }
    }
    first_logits_ready = false;
    if (!prof.on) {
        forward_verify(tokens, int(pos), n, next, /*client=*/false);
        return;
    }
    prof.begin_chunk(cache_stats(), bank ? bank->host_tier() : nullptr);
    forward_verify(tokens, int(pos), n, next, /*client=*/false);
    prof.end_chunk(tp ? tp->rank() : 0, -1, int(pos), n, cache_stats(), bank ? bank->host_tier() : nullptr);
}

void Ds41Cuda::commit(int k) {
    commit_verify(k);
}

bool Ds41Cuda::prefill_state(const std::vector<uint32_t> &ids, uint32_t pos) {
    validate(ids.data(), pos, ids.size());
    verify_pending = VerifyPending{};
    try {
        if (!use_layer_major(ids.size())) {
            const int engram_w = engram.is_open() ? cfg.engram_cols * cfg.engram_head_dim : 0;
            fit_host_tier_for_request(size_t(chunk) * size_t(std::max(cfg.hidden, engram_w)) * sizeof(float) * 2);
        }
    } catch (...) {
        fail_split_idle();
        Ds41PrefillBorrow empty{};
        fail_prefill_setup(empty);
        throw;
    }
    first_logits_ready = false;
    try {
        prof.begin_request();
        tier_log.begin_request(ids.size(), cache_stats(), bank ? bank->host_tier() : nullptr);
        if (use_layer_major(ids.size())) {
            prefill_layer_major(ids.data(), int(pos), int(ids.size()));
        } else {
            for (PrefillCursor cur(pos, pos + ids.size()); !cur.done();) {
                const int n = cur.next(chunk);
                prefill_chunk(ids.data() + (cur.at - pos), cur.passes, int(cur.at), n, false, false);
                cur.take(n);
                if (!tp || tp->rank() == 0) report_prefill(prefill_observer, cur);
            }
        }
        if (prof.on) prof.end_request(tp ? tp->rank() : 0);
        tier_log.end_prefill(tp ? tp->rank() : 0, cache_stats(), bank ? bank->host_tier() : nullptr);
        if (route_trace.on) {
            route_trace.flush();
            route_trace.seed_pending = route_trace.on;
        }
    } catch (const PrefillCancelled &) {
        throw;
    } catch (...) {
        fail_split_idle();
        throw;
    }
    finish_request_idle();
    return true;
}

void Ds41Cuda::record_cached(const uint32_t *ids, uint32_t pos, int n, uint32_t min_swa_retained) {
    swa_points.truncate(pos);
    if (pos == 0) {
        swa_retained_from = 0;
        cached_tokens.assign(ids, ids + n);
        cached_images.clear();
    } else {
        cached_tokens.resize(pos);
        cached_tokens.insert(cached_tokens.end(), ids, ids + n);
        cached_images = clip_image_spans(cached_images, pos);
    }
    if (pf_session.active && !pf_session.image_keys.empty()) {
        cached_images = clip_image_spans(pf_session.image_keys, position);
    }
    if (position > uint32_t(ring_rows))
        swa_retained_from = std::max(swa_retained_from, position - uint32_t(ring_rows));
    swa_retained_from = std::max(swa_retained_from, min_swa_retained);
}

uint32_t Ds41Cuda::compute_resume(const std::vector<uint32_t> &ids,
                                  const std::vector<ImageSpanKey> &cur_imgs) const {
    if (!prompt_reuse || !valid || cached_tokens.empty() || cached_tokens.size() != position || ids.size() < 2) return 0;
    const size_t limit = std::min(cached_tokens.size(), ids.size() - 1);
    size_t match = 0;
    while (match < limit && cached_tokens[match] == ids[match]) ++match;
    match = image_prefix_limit(cached_images, cur_imgs, uint32_t(match));
    const uint32_t align = compress_align();
    // Round down to `align`, and never land mid-image (an image span may have odd token count).
    auto settle = [&](uint32_t pos) {
        uint32_t resume = pos / align * align;
        for (bool adjusted = true; adjusted && resume > 0;) {
            adjusted = false;
            for (const auto *imgs : {&cur_imgs, &cached_images}) {
                for (const auto &im : *imgs) {
                    if (im.at < resume && resume < im.at + im.count) {
                        resume = im.at / align * align;
                        adjusted = true;
                        break;
                    }
                }
                if (adjusted) break;
            }
        }
        return resume;
    };
    const uint32_t resume = settle(uint32_t(match));
    if (!resume) return 0;
    // Rewinding the logical position does not restore overwritten SWA rows: those come from a save point, the one at
    // this position or the nearest earlier one.
    const uint32_t win = uint32_t(cfg.sliding_window);
    if (Ds41SwaPoints::oldest_needed(resume, win) >= swa_retained_from) return resume;
    const auto &points = swa_points.points();
    for (auto p = points.rbegin(); p != points.rend(); ++p) {
        const uint32_t at = settle(std::min(resume, p->end));
        if (at && swa_points.find(at, win)) return at;
    }
    return 0;
}

uint32_t Ds41Cuda::compress_align() const {
    uint32_t align = 1;
    for (int r : cfg.compress_ratios)
        if (r > 1) align = std::lcm(align, uint32_t(r));
    return align;
}

// Rows [from, end) of every local layer between the device ring and a host point (at most one ring wrap). The host
// layers sit at a fixed pitch, so a point clipped by a rewind still finds each layer.
void Ds41Cuda::copy_swa_rows(char *point, uint32_t from, uint32_t end, bool to_host) {
    const size_t pitch = size_t(Ds41SwaPoints::rows(cfg.sliding_window, compress_align())) * swa_row_bytes;
    for (int l = 0; l < hi - lo; ++l) {
        char *host = point + size_t(l) * pitch;
        for (uint32_t at = from; at < end;) {
            const uint32_t slot = at % uint32_t(ring_rows);
            const uint32_t n = std::min(end - at, uint32_t(ring_rows) - slot);
            void *dev = static_cast<char *>(swa.row_raw(l, true, 0)) + size_t(slot) * swa_row_bytes;
            const size_t bytes = size_t(n) * swa_row_bytes;
            ds41_check(to_host ? cudaMemcpyAsync(host, dev, bytes, cudaMemcpyDeviceToHost, s())
                               : cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, s()), "copying SWA save point");
            host += bytes;
            at += n;
        }
    }
    ds41_check(cudaStreamSynchronize(s()), "waiting for the SWA save point");
}

void Ds41Cuda::save_swa_point(uint32_t end) {
    if (swa_point_rows.empty()) return;
    const uint32_t rows = uint32_t(Ds41SwaPoints::rows(cfg.sliding_window, compress_align()));
    const uint32_t from = std::max(swa_retained_from, end > rows ? end - rows : 0u);
    if (from >= end) return;
    copy_swa_rows(swa_point_rows[size_t(swa_points.add(from, end))].data(), from, end, /*to_host=*/true);
}

void Ds41Cuda::restore_swa_point(uint32_t resume) {
    const uint32_t win = uint32_t(cfg.sliding_window);
    if (Ds41SwaPoints::oldest_needed(resume, win) >= swa_retained_from) return;
    const auto *p = swa_points.find(resume, win);
    if (!p) throw std::logic_error("deepseek41: no save point for the reused prefix");
    copy_swa_rows(swa_point_rows[size_t(p->slot)].data(), p->from, p->end, /*to_host=*/false);
    swa_retained_from = p->from;
}

void Ds41Cuda::set_prompt_images(const std::vector<PromptImage> &ims) {
    require_usable();
    pending_images.clear();
    if (ims.empty()) {
        release_mm_img_host();
        return;
    }
    if (pf_session.active)
        throw std::logic_error("deepseek41: cannot set prompt images during active prefill");
    try {
        std::vector<PromptImage> sorted = ims;
        std::sort(sorted.begin(), sorted.end(), [](const PromptImage &a, const PromptImage &b) { return a.at < b.at; });
        size_t total_rows = 0;
        uint64_t prev_end = 0;
        for (const auto &im : sorted) {
            if (im.nx <= 0 || im.ny <= 0)
                throw std::invalid_argument("deepseek41: invalid prompt image grid");
            const uint64_t count = uint64_t(im.nx) * uint64_t(im.ny);
            if (count > capacity || im.at > capacity - count)
                throw std::invalid_argument("deepseek41: prompt image span exceeds context capacity");
            if (im.at < prev_end)
                throw std::invalid_argument("deepseek41: overlapping prompt images");
            if (lo == 0 && !im.emb)
                throw std::invalid_argument("deepseek41: missing prompt image embeddings on rank 0");
            prev_end = uint64_t(im.at) + count;
            total_rows += size_t(count);
        }
        const int H = cfg.hidden;
        if (lo == 0) {
            const size_t max_rows = H > 0
                ? std::min(mm_img_host.max_size() / size_t(H),
                           std::numeric_limits<size_t>::max() / (size_t(H) * sizeof(float)))
                : 0u;
            if (total_rows > max_rows)
                throw std::runtime_error("deepseek41: prompt image embedding buffer size overflow");
            std::vector<float>().swap(mm_img_host);
            const size_t mm_bytes = total_rows * size_t(H) * sizeof(float);
            if (mm_bytes > (host_tier ? host_tier->chunk_bytes() : kDs41HostTierChunk)) fit_host_tier(mm_bytes, /*allow_reattach=*/false);
            mm_img_host.resize(total_rows * size_t(H));
        }
        std::vector<Ds41PendingImage> pending;
        pending.reserve(sorted.size());
        size_t row0 = 0;
        for (const auto &im : sorted) {
            const uint32_t count = uint32_t(uint64_t(im.nx) * uint64_t(im.ny));
            if (lo == 0) {
                ds41_check(cudaMemcpyAsync(mm_img_host.data() + row0 * size_t(H), im.emb,
                                          size_t(count) * size_t(H) * sizeof(float), cudaMemcpyDeviceToHost, s()),
                           "copying prompt image embeddings to host");
            }
            pending.push_back({im.at, count, im.nx, im.ny, row0, im.key});
            row0 += size_t(count);
        }
        if (lo == 0) synchronize();
        pending_images = std::move(pending);
    } catch (const std::invalid_argument &) {
        release_mm_img_host();
        throw;
    } catch (...) {
        pending_images.clear();
        // Drain before releasing host storage so an in-flight D2H copy never writes freed memory.
        // Only rank 0 may keep the split link up (Lockstep clears follower pending images on rank-0 throw);
        // a follower-only failure (e.g. bad_alloc) must tear down tp so ranks never diverge silently.
        const bool drained = drain_streams();
        if (!drained || (tp && tp->rank() != 0)) {
            unusable = true;
            if (tp) tp->shutdown();
        } else {
            (void)cudaGetLastError();
        }
        if (drained) release_mm_img_host();
        throw;
    }
}

int Ds41Cuda::lend_device_memory(size_t bytes) {
    if (!bytes || unusable) return 0;
    pending_async_promotes.clear();
    synchronize();
    if (device_free_bytes() >= bytes) return 0;
    if (pf_work && !pf_session.active) {
        pf_work.reset();
        notify_memory_released(/*freed_resource=*/true);
    }
    if (device_free_bytes() >= bytes || !bank) return 0;
    const int lent = banks().lend(bytes);
    if (lent > 0) {
        lent_retry_pending = true;
        cluster_idle_pending.store(true, std::memory_order_release);
    }
    return lent;
}

BankOwner &Ds41Cuda::banks() {
    if (!bank_owner) {
        auto ops = bank_owner_ops(*bank);
        ops.loan.free_bytes = [] { return device_free_bytes(); };
        ops.loan.remember = [this](int l) { return size_t(std::max(0, bank->slots(l))); };
        ops.loan.refill = [this](int l, const std::vector<int> &hot) {
            const int ps = (l >= 0 && size_t(l) < layer_planned_slots.size() && layer_planned_slots[size_t(l)] > 0)
                               ? layer_planned_slots[size_t(l)]
                               : ((l >= 0 && l < bank->layers()) ? bank->slots(l) : 0);
            if (ps <= 0) return BankReturn::Forget;
            const size_t bb = l >= 0 ? planned_bank_bytes_for(size_t(l), ps) : 0u;
            if (bb ? !can_refill_lent_bytes(device_free_bytes(), bb, kDs41BorrowSpare)
                   : !can_refill_lent_bank(device_free_bytes(), 0u, ps, kDs41BorrowSpare))
                return BankReturn::Later;
            seed_refill(l, hot);
            return BankReturn::Loaded;
        };
        ops.stale = [this] { clear_moe_decode_graphs(); };
        bank_owner = std::make_unique<BankOwner>(std::move(ops));
    }
    return *bank_owner;
}

void Ds41Cuda::return_device_memory() noexcept {
    if (!bank_owner || bank_owner->lent().empty()) return;
    if (unusable) {
        (void)bank_owner->take_lent();
        lent_retry_pending = false;
        return;
    }
    (void)cudaDeviceSynchronize();
    (void)bank_owner->give_back();
    if (bank_owner->lent().empty()) lent_retry_pending = false;
    if (has_actionable_idle_work()) {
        cluster_idle_pending.store(true, std::memory_order_release);
    } else if (!tp) {
        cluster_idle_pending.store(false, std::memory_order_release);
    }
}

uint8_t *Ds41Cuda::ensure_engram_skip(size_t n) {
    if (!n) return nullptr;
    if (n > engram_skip_cap) {
        engram_skip.reset();
        engram_skip_cap = 0;
        void *p = nullptr;
        ds41_check(cudaMalloc(&p, n * sizeof(uint8_t)), "allocating Engram image skip mask");
        engram_skip.reset(p);
        engram_skip_cap = n;
    }
    return static_cast<uint8_t *>(engram_skip.get());
}

bool Ds41Cuda::build_window_image_mask(const std::vector<Ds41PendingImage> &imgs, int wpos, int n,
                                       std::vector<uint8_t> &mask) const {
    if (imgs.empty() || n <= 0) return false;
    const uint64_t w0 = uint64_t(wpos), w1 = w0 + uint64_t(n);
    bool any = false;
    for (const auto &im : imgs) {
        if (uint64_t(im.at) < w1 && uint64_t(im.at) + im.count > w0) {
            any = true;
            break;
        }
    }
    if (!any) return false;
    mask.assign(size_t(n), 0u);
    for (const auto &im : imgs) {
        const uint64_t a = std::max<uint64_t>(w0, im.at);
        const uint64_t b = std::min<uint64_t>(w1, uint64_t(im.at) + im.count);
        if (a < b) std::fill(mask.begin() + ptrdiff_t(a - w0), mask.begin() + ptrdiff_t(b - w0), uint8_t(1));
    }
    return true;
}

void Ds41Cuda::inject_window_image_embeddings(const std::vector<Ds41PendingImage> &imgs, int wpos, int n,
                                              float *dst_rows) {
    if (lo != 0 || imgs.empty() || n <= 0) return;
    const int H = cfg.hidden;
    const size_t host_rows_avail = H > 0 ? mm_img_host.size() / size_t(H) : 0u;
    const uint64_t w0 = uint64_t(wpos), w1 = w0 + uint64_t(n);
    const float *src_base = mm_img_host.data();
    for (const auto &im : imgs) {
        const uint64_t a = std::max<uint64_t>(w0, im.at);
        const uint64_t b = std::min<uint64_t>(w1, uint64_t(im.at) + im.count);
        if (a >= b) continue;
        const size_t cnt = size_t(b - a);
        const size_t src_row = im.row0 + size_t(a - im.at);
        const size_t dst_row = size_t(a - w0);
        if (H <= 0 || src_row > host_rows_avail || cnt > host_rows_avail - src_row)
            throw std::logic_error("deepseek41: prompt image host buffer out of range");
        ds41_check(cudaMemcpyAsync(dst_rows + dst_row * size_t(H), src_base + src_row * size_t(H),
                                  cnt * size_t(H) * sizeof(float), cudaMemcpyHostToDevice, s()),
                   "injecting prompt image embeddings");
    }
}

void Ds41Cuda::spec_abort(int) {
    try {
        if (pf_session.active) {
            release_prefill_borrow(pf_session.borrow, /*allow_refill=*/false);
            pf_session = Ds41PrefillSession{};
        }
        shrink_host_rows();
        if (route_trace.on) {
            route_trace.flush();
            route_trace.seed_pending = route_trace.on;
        }
        generated.clear();
        clear_session_state();
        if (bank_owner) (void)bank_owner->take_lent();
        lent_retry_pending = false;
        if (ngram_draft) ngram_spec.begin({}, false);
        else copy_idx.reset();
        if (dspark) dspark->reset();
        verify_pending = VerifyPending{};
        spec_count = {};
        spec_reject_streak = 0;
        first_logits_ready = false;
        valid = false;
    } catch (...) {
        fail_split_idle();
        throw;
    }
    finish_request_idle();
}

void Ds41Cuda::spec_prefill_begin(const std::vector<uint32_t> &ids, uint32_t limit, int drafts) {
    auto active_images = std::move(pending_images);
    pending_images.clear();
    struct EarlyRelease {
        Ds41Cuda *self;
        bool armed = true;
        ~EarlyRelease() noexcept { if (armed) self->release_mm_img_host(); }
    } early_release{this};
    if (ids.empty()) throw std::invalid_argument("deepseek41: empty prompt");
    validate(ids.data(), 0, ids.size());
    for (const auto &im : active_images) {
        if (uint64_t(im.at) + uint64_t(im.count) > ids.size())
            throw std::invalid_argument("deepseek41: prompt image span exceeds prompt length");
    }
    // From here a failure (including rank-local host/image/n-gram/device allocation) can hit one rank only:
    // fail_split_idle() + fail_prefill_setup() tear down the split link and reset session state.
    try {
        if (bank_owner) (void)bank_owner->take_lent();
        lent_retry_pending = false;
        verify_pending = VerifyPending{};
        spec_count = {};
        spec_reject_streak = 0;
        const int default_limit = std::max(default_suffix_draft, dspark_max_slots);
        spec_draft_limit = drafts < 0 ? 0
                         : drafts == 0 ? default_limit
                         : std::min(drafts, kDs41VerifyMax - 1);
        spec_suffix_limit = drafts < 0 ? 0
                          : drafts > 0 ? spec_draft_limit
                          : default_suffix_draft;
        if (ngram_draft) ngram_spec.begin(ids, spec_suffix_limit > 0);
        else copy_idx.reset();
        if (pf_session.active) {
            release_prefill_borrow(pf_session.borrow, /*allow_refill=*/false);
            pf_session = Ds41PrefillSession{};
        }
        if (active_images.empty()) release_mm_img_host();
        route_trace.seed_pending = route_trace.on;
        generated.clear();
        first_logits_ready = false;
        generation_limit = uint32_t(std::min<size_t>(limit, capacity - ids.size() + 1));
        rebalance_host_tier_across_ranks();
        prof.begin_request();
        tier_log.begin_request(ids.size(), cache_stats(), bank ? bank->host_tier() : nullptr);
        std::vector<ImageSpanKey> active_keys;
        active_keys.reserve(active_images.size());
        for (const auto &im : active_images)
            active_keys.push_back({im.at, im.count, int32_t(im.nx), int32_t(im.ny), im.key});
        if (!ngram_draft && spec_suffix_limit > 0) copy_idx.append(ids.data(), ids.size());
        const uint32_t resume = compute_resume(ids, active_keys);
        if (resume) {
            restore_swa_point(resume);
            // Rewind logical cursor and Engram n-gram history to exact state right before `resume`.
            position = resume;
            cached_tokens.resize(resume);
            cached_images = clip_image_spans(cached_images, resume);
            history.clear();
            if (engram.is_open() && cfg.engram_ngram_size > 1) {
                const uint32_t keep = uint32_t(cfg.engram_ngram_size - 1);
                const uint32_t from = resume > keep ? resume - keep : 0;
                history.reserve(resume - from);
                for (uint32_t t = from; t < resume; ++t) {
                    bool is_img = false;
                    for (const auto &im : active_images) {
                        if (t >= im.at && t < im.at + im.count) { is_img = true; break; }
                    }
                    history.push_back(is_img ? -1 : int32_t(ids[t]));
                }
            }
        }
        if (dspark) {
            if (resume > 0) dspark->rewind(int(resume));
            else dspark->reset();
        }
        const size_t fresh = ids.size() - resume;
        if (resume && (!tp || tp->rank() == 0)) report_prefill(prefill_observer, PrefillCursor(resume, ids.size()));
        pf_session = Ds41PrefillSession{};
        pf_session.active = true;
        pf_session.prompt = ids;
        pf_session.images = std::move(active_images);
        pf_session.image_keys = std::move(active_keys);
        pf_session.cur = PrefillCursor(resume, ids.size());
        pf_session.layer_major = use_layer_major(fresh);
        pf_session.win_cap = pf_session.layer_major
            ? ds41_balanced_prefill_window(int(fresh), pf_window, chunk, kDs41PlanPrefillMax)
            : chunk;
        pf_session.cand_stride = pf_session.layer_major ? request_cand_stride(ids.size()) : block_stride;
        pf_session.start = Clock::now();
        if (pf_session.layer_major) {
            pf_session.super_cap = prepare_super_prefill(int(fresh), pf_session.win_cap, pf_session.cand_stride,
                                                         pf_session.borrow, /*keep_dspark_last_win=*/true,
                                                         int(ids.size()));
        } else {
            const int engram_w = engram.is_open() ? cfg.engram_cols * cfg.engram_head_dim : 0;
            fit_host_tier_for_request(size_t(pf_session.win_cap) * size_t(std::max(cfg.hidden, engram_w)) *
                                      sizeof(float) * 2);
        }
        early_release.armed = false;
    } catch (...) {
        fail_split_idle();
        pf_session.clear_fields();
        fail_prefill_setup(pf_session.borrow);
        throw;
    }
}

bool Ds41Cuda::spec_prefill_step() { return prefill_step(/*defer_hook_error=*/false); }

bool Ds41Cuda::prefill_step(bool defer_hook_error) {
    if (!pf_session.active) return false;
    require_usable();
    PrefillCursor &cur = pf_session.cur;
    const uint32_t resume = uint32_t(cur.begin), full_total = uint32_t(cur.end);
    const int wpos = int(cur.at);
    const int n = ds41_super_prefill_step_tokens(wpos, cur.left(), pf_session.win_cap, pf_session.super_cap,
                                                 chunk, int(full_total), cluster_dspark_ring_cap,
                                                 pf_session.layer_major);
    const bool is_last = cur.last(n);
    const uint32_t *slice = pf_session.prompt.data() + cur.at;

    try {
        if (pf_session.layer_major) {
            Ds41PrefillWork &pf = ensure_prefill_work(pf_session.win_cap, pf_session.cand_stride);
            const uint32_t tok = (super_pf_work && n > pf_session.win_cap && n <= super_pf_work->super_cap)
                ? prefill_layer_major_super(slice, wpos, n, is_last, resume, full_total, pf, *super_pf_work,
                                            pf_session.borrow)
                : prefill_layer_major_window(slice, wpos, n, cur.passes, is_last, resume, full_total, pf,
                                             pf_session.borrow);
            if (is_last) pending_token = tok;
        } else {
            pending_token = prefill_chunk(slice, cur.passes, wpos, n, is_last, is_last, /*client=*/true);
        }
    } catch (...) {
        release_prefill_borrow(pf_session.borrow, /*allow_refill=*/false);
        pf_session = Ds41PrefillSession{};
        release_mm_img_host();
        throw;
    }

    cur.take(n);
    if (!pf_session.layer_major && (!tp || tp->rank() == 0)) report_prefill(prefill_observer, cur);  // windows report per layer
    if (!is_last) return true;

    first_logits_ready = scores != nullptr;
    if (generation_limit && (ignore_eos || pending_token != eos())) {
        generated.push_back(pending_token);
        if (spec_suffix_limit > 0) {
            if (ngram_draft) ngram_spec.observe_token(pending_token);
            else copy_idx.append(pending_token);
        }
    }
    Ds41PrefillSession done = std::move(pf_session);
    pf_session = Ds41PrefillSession{};
    release_mm_img_host();
    // the first token goes out before the bank refill: the time to first token is the prefill's
    std::exception_ptr hook_error;
    if (first_token_hook) {
        try { first_token_hook(); } catch (...) { hook_error = std::current_exception(); }
    }
    if (done.layer_major) {
        release_prefill_borrow(done.borrow, /*allow_refill=*/true);
        if (host_tier_ram_only_refill()) drip_refill_quietly(SIZE_MAX / 4);
        shrink_host_rows();
    }
    prefill_done = Clock::now();
    prefill_us = elapsed_us(done.start, prefill_done);
    if (prof.on) prof.end_request(tp ? tp->rank() : 0);
    tier_log.end_prefill(tp ? tp->rank() : 0, cache_stats(), bank ? bank->host_tier() : nullptr);
    save_swa_point(full_total);  // after the first token went out, before decode overwrites the ring
    if (hook_error && defer_hook_error) deferred_hook_error = hook_error;
    else if (hook_error) std::rethrow_exception(hook_error);
    return false;
}

void Ds41Cuda::spec_begin(const std::vector<uint32_t> &ids, uint32_t limit, int drafts) {
    spec_prefill_begin(ids, limit, drafts);
    while (spec_prefill_step()) {}
}

// One decode step for the shared runner (spec_runner.hpp): n-gram / copy drafts, then DSpark; the verify block; the rollback
// of the compressor, the engram history and the routes. Every rank of a layer split takes the drafts of one rank.
struct Ds41Cuda::StepOps {
    Ds41Cuda &e;
    std::array<uint32_t, kDs41VerifyMax> next{};  // the model's token after each verify row
    int drafted = 0, accepted = 0;                // of this step
    bool used_dspark = false, attempted_dspark = false, any = false;
    std::vector<float> dspark_confs = {};
    double dspark_draft_ms = 0.0;
    Clock::time_point t_begin{}, t_verify{};

    bool probe() const { return e.dspark_probe_log && e.dspark; }
    bool ranks() const { return e.tp && e.tp->world() > 1; }
    bool ends(uint32_t t) const { return !e.ignore_eos && t == e.eos(); }
    void begin() { if (e.ngram_draft) t_begin = Clock::now(); }
    int depth() const { return e.spec_draft_limit; }

    // every rank continues with the draft of rank `from`
    void agree(std::vector<uint32_t> &draft, int from, bool mine_counts, int cap) const {
        std::array<int32_t, kDs41VerifyMax + 1> mine{};
        if (mine_counts) {
            const int cnt = std::min<int>(int(draft.size()), kDs41VerifyMax - 1);
            mine[0] = cnt;
            for (int i = 0; i < cnt; ++i) mine[size_t(1 + i)] = int32_t(draft[size_t(i)]);
        }
        std::vector<std::array<int32_t, kDs41VerifyMax + 1>> all(size_t(e.tp->world()));
        e.tp->ctl_all_gather(mine.data(), all.data(), sizeof mine);
        const auto &src = all[size_t(from)];
        const int cnt = std::clamp(int(src[0]), 0, cap);
        draft.resize(size_t(cnt));
        for (int i = 0; i < cnt; ++i) draft[size_t(i)] = uint32_t(src[size_t(1 + i)]);
    }
    bool draft(int budget, spec::SpecBlock<> &b) {
        while (budget > 0 && !ds41_can_verify_tokens(1 + budget, e.ring_rows, e.cfg.sliding_window)) --budget;
        if (budget <= 0) return false;
        return draft_copy(budget, b) || draft_dspark(budget, b);
    }
    bool draft_copy(int budget, spec::SpecBlock<> &b) {
        const int cap = std::min(budget, e.spec_suffix_limit);
        if (cap <= 0) return false;
        std::vector<uint32_t> draft;
        if (e.ngram_draft) {
            const bool first = !e.tp || e.tp->rank() == 0;
            if (first) draft = e.ngram_spec.propose(cap);
            if (ranks()) agree(draft, 0, first, cap);
        } else {
            draft = e.copy_idx.propose(cap);
            const int match = e.copy_idx.last_match(), count = e.copy_idx.last_match_count();
            if (draft.empty() || (e.has_dspark() && match < 12 && !(count >= 2 && match >= 8))) return false;
            const int most = ds41_suffix_draft_budget(match, count, e.copy_idx.last_consensus(), cap, e.spec_reject_streak,
                                                      !e.has_dspark() && e.high_residency_experts);
            if (int(draft.size()) > most) draft.resize(size_t(std::max(0, most)));
        }
        b.append(draft.begin(), draft.end());
        return !draft.empty();
    }
    bool draft_dspark(int budget, spec::SpecBlock<> &b) {
        if (!e.has_dspark()) return false;
        std::vector<uint32_t> draft;
        const int cap = std::min(budget, e.dspark_max_slots);
        const auto t_peer0 = (!e.dspark && ranks()) ? Clock::now() : Clock::time_point{};
        // Peer ranks (e.g. Rank 0) overlap tightly budgeted background bank refill with Rank 1's DSpark draft.
        if (!e.dspark && e.hi < e.cfg.n_layer && e.bank && e.bank->refill_queued() &&
            e.last_dspark_draft_us > 150.0 && e.max_layer_slot_bytes > 0) {
            const double bw = e.drip_bw_bpus > 0.0 ? e.drip_bw_bpus : 12000.0;
            const size_t est = size_t(std::max(0.0, 0.50 * e.last_dspark_draft_us * bw));
            const size_t cap_b = std::min(est, size_t(2) * e.max_layer_slot_bytes);
            if (cap_b >= e.max_layer_slot_bytes) e.drip_refill_quietly(cap_b);
        }
        try {
            if (e.dspark) {
                attempted_dspark = true;
                const auto t_d0 = e.dspark_probe_log ? Clock::now() : Clock::time_point{};
                draft = e.dspark->draft(b.tok[0], int(e.position), cap, e.head.mat, e.dspark_probe_log ? &dspark_confs : nullptr, &e.samp);
                if (e.dspark_probe_log) dspark_draft_ms = double(elapsed_us(t_d0, Clock::now())) * 1e-3;
            }
            if (ranks()) {
                agree(draft, e.tp->world() - 1, bool(e.dspark), cap);
                if (!e.dspark) {
                    const double dt_us = double(elapsed_us(t_peer0, Clock::now()));
                    double &last = e.last_dspark_draft_us;
                    if (dt_us > 50.0) last = last > 0.0 ? (0.75 * last + 0.25 * dt_us) : dt_us;
                }
            }
        } catch (...) {
            e.valid = false;
            e.first_logits_ready = false;
            if (e.tp) e.tp->shutdown();
            const bool drained = e.drain_streams();
            if (!drained || e.tp) e.unusable = true;
            throw;
        }
        used_dspark = !draft.empty();
        b.append(draft.begin(), draft.end());
        return used_dspark;
    }
    template <class Forward> void profiled(int n, Forward &&forward) {
        const int pos = int(e.position);
        if (e.prof.on) e.prof.begin_chunk(e.cache_stats(), e.bank ? e.bank->host_tier() : nullptr);
        forward(pos);
        if (e.prof.on)
            e.prof.end_chunk(e.tp ? e.tp->rank() : 0, -1, pos, n, e.cache_stats(), e.bank ? e.bank->host_tier() : nullptr);
    }
    void print_confs() const {
        if (!dspark_confs.empty()) {
            std::fprintf(stderr, " conf=");
            for (size_t i = 0; i < dspark_confs.size(); ++i) std::fprintf(stderr, "%s%.3f", i ? "," : "", dspark_confs[i]);
        }
        std::fprintf(stderr, "\n");
    }
    uint32_t plain(uint32_t anchor) {
        const uint32_t pos = e.position;
        e.validate(&anchor, pos, 1);
        e.first_logits_ready = false;
        const auto t0 = probe() ? Clock::now() : Clock::time_point{};
        uint32_t tok = 0;
        profiled(1, [&](int p) {
            tok = e.forward(&anchor, p, 1, true, nullptr, false, /*need_logits_on_rank0=*/false, /*client=*/true);
        });
        if (attempted_dspark && probe()) {
            std::fprintf(stderr, "ds41_dspark_probe pos=%u acc=0/0 draft_ms=%.2f plain_ms=%.1f match=-",
                         pos, dspark_draft_ms, double(elapsed_us(t0, Clock::now())) * 1e-3);
            print_confs();
        }
        return tok;
    }
    void verify(spec::SpecBlock<> &b) {
        e.validate(b.tok.data(), e.position, size_t(b.rows()));
        e.first_logits_ready = false;
        if (probe()) t_verify = Clock::now();
        profiled(b.rows(), [&](int p) { e.forward_verify(b.tok.data(), p, b.rows(), next.data(), /*client=*/true); });
    }
    uint32_t target(const spec::SpecBlock<> &, int row, int) const { return next[size_t(row)]; }
    void commit(const spec::SpecBlock<> &b, const spec::SpecWalk<> &w) {
        drafted = b.drafts();
        accepted = w.accepted();
        e.commit_verify(w.rows());
        if (used_dspark && probe()) {
            std::fprintf(stderr, "ds41_dspark_probe pos=%u acc=%d/%d draft_ms=%.2f ver_ms=%.1f match=",
                         e.position - uint32_t(w.rows()), accepted, drafted, dspark_draft_ms,
                         double(elapsed_us(t_verify, Clock::now())) * 1e-3);
            for (int i = 0; i < drafted; ++i)
                std::fprintf(stderr, "%c", next[size_t(i)] == b.tok[size_t(i) + 1] ? '1' : '0');
            print_confs();
        }
        if (!used_dspark) e.spec_reject_streak = accepted > 0 ? 0 : e.spec_reject_streak + 1;
    }
    void emitted(const uint32_t *t, size_t n) {
        any = n > 0;
        if (e.spec_suffix_limit <= 0) return;
        if (!e.ngram_draft) { e.copy_idx.append(t, n); return; }
        if (e.tp && e.tp->rank() != 0) return;
        e.ngram_spec.observe_committed(t, n);
        if (drafted > 0 ? !used_dspark : any)
            e.ngram_spec.record_step(drafted > 0, drafted, accepted, double(elapsed_us(t_begin, Clock::now())) * 1e-6);
    }
};

bool Ds41Cuda::spec_advance() {
    try {
        StepOps ops{*this};
        uint32_t pos = position;  // forward and commit_verify move the engine's own
        const bool more = spec_runner.advance({generated, pending_token, pos, generation_limit, capacity}, spec_count, ops);
        return more || ops.any;  // a step that added tokens always says true: the caller looks at them before the answer ends
    } catch (...) {
        fail_split_idle();
        throw;
    }
}

std::vector<uint32_t> Ds41Cuda::spec_finish(uint64_t *stats) {
    try {
        if (stats) {
            stats[0] = spec_count.steps;
            stats[1] = spec_count.drafted;
            stats[2] = spec_count.accepted;
            stats[3] = elapsed_us(prefill_done, Clock::now());
            stats[4] = prefill_us;
        }
        if (route_trace.on) route_trace.flush();
        tier_log.end_request(tp ? tp->rank() : 0, spec_count.steps, generated.size(), cache_stats(),
                             bank ? bank->host_tier() : nullptr);
    } catch (...) {
        fail_split_idle();
        throw;
    }
    finish_request_idle();
    return std::move(generated);
}

// One lockstep call runs the whole generation on every rank: a first-token hook error (rank 0 only) is raised after
// it, so rank 0 does not stop while the others go on decoding and wait for its activations.
std::vector<uint32_t> Ds41Cuda::generate_spec(const std::vector<uint32_t> &ids, uint32_t limit, int drafts, uint64_t *stats) {
    deferred_hook_error = nullptr;
    try {
        spec_prefill_begin(ids, limit, drafts);
        while (prefill_step(/*defer_hook_error=*/true)) {}
        while (spec_advance()) {}
    } catch (const PrefillCancelled &) {
        try { spec_abort(0); } catch (...) {}
        throw;
    } catch (const std::invalid_argument &) {
        throw;
    } catch (...) {
        fail_split_idle();
        throw;
    }
    auto out = spec_finish(stats);
    if (auto e = std::exchange(deferred_hook_error, nullptr)) std::rethrow_exception(e);
    return out;
}

bool Ds41Cuda::first_logits(std::vector<float> &out) const {
    if (!first_logits_ready) return false;
    out.resize(cfg.vocab);
    ds41_check(cudaMemcpy(out.data(), scores, size_t(cfg.vocab) * sizeof(float), cudaMemcpyDeviceToHost), "reading logits");
    return true;
}

void Ds41Cuda::run_verify_dedup_phase(const Mat &g, const Mat &u, const Mat &d, const __half *xh,
                                      const int *d_gu, const int *d_dn, int grp_off, int grp_cnt,
                                      int asg_off, int asg_cnt, float limit, __nv_bfloat16 *out_down_b) {
    using namespace tqllm_cuda;
    if (grp_cnt <= 0) return;
    const int F = cfg.ff_exp, H = cfg.hidden;
    const int *gu_p = d_gu + size_t(grp_off) * size_t(kDs41VerifyDedupStride);
    const int *dn_p = d_dn + size_t(grp_off) * size_t(kDs41VerifyDedupStride);
    if (g.fmt == u.fmt) {
        g.fmt->expert_matvec_dedup2(g, u, xh, gate_b, up_b, F, gu_p, grp_cnt, s());
    } else {
        g.fmt->expert_matvec_dedup(g, xh, gate_b, F, gu_p, grp_cnt, s());
        u.fmt->expert_matvec_dedup(u, xh, up_b, F, gu_p, grp_cnt, s());
    }
    if (asg_cnt > 0) {
        moe_common::swiglu_clamp_bf16(gate_b + size_t(asg_off) * F, up_b + size_t(asg_off) * F,
                                      expert_act + size_t(asg_off) * F, asg_cnt * F, limit, s());
    }
    d.fmt->expert_matvec_dedup(d, expert_act, out_down_b ? out_down_b : down_b, H, dn_p, grp_cnt, s());
}

bool Ds41Cuda::run_moe_cpu_lane(int local_layer, int layer, int n, const __half *xh,
                                const std::vector<int> &req_ids, float limit,
                                const float *shared_output, bool defer_heat, bool do_hc_post,
                                bool cpu_x_staged, bool is_prefill_chunk) {
    using namespace tqllm_cuda;
    if (!cpu_x_staged || !cpu_x_ev || !cpu_lane_active(local_layer) || !pinned_cpu_x || route_trace.on || !bank ||
        !bank->bank_ready(local_layer))
        return false;
    const int H = cfg.hidden, K = cfg.n_experts_used, hc = cfg.hc_mult;
    const int total_asg = n * K;
    const int max_n = is_prefill_chunk ? std::min(chunk, HostTierCpuExec::kMaxTokens) : kDs41VerifyMax;
    if (n <= 0 || n > max_n || n > HostTierCpuExec::kMaxTokens ||
        total_asg > HostTierCpuExec::kMaxAssign || int(req_ids.size()) != total_asg)
        return false;
    const int bank_cap = bank->slots(local_layer);
    if (n > 1 && !is_prefill_chunk) {
        const int tier_cap = host_tier_layer_max_miss(local_layer);
        if (tier_cap > 0 && tier_cap < std::min(bank_cap, total_asg)) return false;
    }

    auto & sc = cpu_lane_scratch;
    auto & miss_asg_ids = sc.miss_asg_ids; miss_asg_ids.clear();
    auto & hit_uniq = sc.hit_uniq; hit_uniq.clear();
    for (int a = 0; a < total_asg; ++a) {
        const int id = req_ids[size_t(a)];
        if (bank->resident(local_layer, id)) {
            if (std::find(hit_uniq.begin(), hit_uniq.end(), id) == hit_uniq.end()) hit_uniq.push_back(id);
        } else {
            miss_asg_ids.push_back(id);
        }
    }
    if (miss_asg_ids.empty()) return false;  // 100% VRAM hit -> let caller take fast/graphed GPU path.

    if (!cpu_lane_calibrated) calibrate_cpu_lane_once();
    const size_t slot_b = mean_layer_slot_bytes(size_t(local_layer));
    const double pcie_gbps = pcie_h2d_gbps > 0.0 ? pcie_h2d_gbps : 13.0;
    const HostTierCpuTiming *cpu_cost =
        (size_t(local_layer) < layer_cpu_cost.size() && layer_cpu_cost[size_t(local_layer)].valid())
            ? &layer_cpu_cost[size_t(local_layer)]
            : nullptr;
    // Realistic GPU VRAM-hit compute overlap (~12 us/expert at n=1), avoiding over-assigning light misses to PCIe.
    const double overlap_credit = !hit_uniq.empty()
        ? std::min(0.20, 0.012 * double(hit_uniq.size()) * (1.0 + 0.15 * double(std::max(0, n - 1))))
        : 0.0;

    // On small incremental prefill chunks (n <= 64), fill empty slots only (max_promote=0) so hot VRAM
    // residents are never evicted or D2H-demoted across interactive follow-up turns.
    const int max_promote = (!is_prefill_chunk && int(hit_uniq.size()) < bank_cap) ? 1 : 0;
    const bool require_empty_ram = host_tier_ram_only_refill();
    const int max_empty_sync =
        (slot_b > 0 && bank->host_tier() && bank->host_tier()->has_layer(local_layer) &&
         bank->has_empty_slots(local_layer))
        ? ds41_plan_empty_sync_cap(
              miss_asg_ids, [&](int id) { return bank->host_tier()->peek(local_layer, id) >= 0; },
              require_empty_ram, slot_b, cpu_exec->threads(), pcie_gbps, overlap_credit,
              cpu_cost, host_ddr_gbps, /*allow_zero=*/max_promote > 0 && bank_miss_stream != nullptr)
        : -1;
    auto & async_promote = sc.async_promote;
    async_promote.clear();
    float async_promote_gain = 0.0f;
    bool async_promote_empty_only = false;
    auto promote = bank->plan_cpu_lane_promotions(
        local_layer, miss_asg_ids, n, defer_heat, /*gpu_hit_count=*/int(hit_uniq.size()), max_promote,
        /*require_in_tier=*/bank->host_tier() != nullptr, &async_promote, &async_promote_gain,
        require_empty_ram, max_empty_sync, &async_promote_empty_only);
    if (!promote.empty()) {
        std::vector<int> cand = hit_uniq;
        cand.insert(cand.end(), promote.begin(), promote.end());
        if (!bank->fits_together(local_layer, cand)) promote.clear();
    }
    auto is_promoted = [&](int id) {
        return std::find(promote.begin(), promote.end(), id) != promote.end();
    };

    auto & gpu_asg_idx = sc.gpu_asg_idx; gpu_asg_idx.clear();
    auto & gpu_req_ids = sc.gpu_req_ids; gpu_req_ids.clear();
    auto & cpu_asg_idx = sc.cpu_asg_idx; cpu_asg_idx.clear();
    auto & cpu_uniq_ids = sc.cpu_uniq_ids; cpu_uniq_ids.clear();
    for (int a = 0; a < total_asg; ++a) {
        const int id = req_ids[size_t(a)];
        if (bank->resident(local_layer, id) || is_promoted(id)) {
            gpu_asg_idx.push_back(a);
            gpu_req_ids.push_back(id);
        } else {
            cpu_asg_idx.push_back(a);
            if (std::find(cpu_uniq_ids.begin(), cpu_uniq_ids.end(), id) == cpu_uniq_ids.end())
                cpu_uniq_ids.push_back(id);
        }
    }
    // If all misses were absorbed by promotions (e.g. empty bank slots), let caller run the standard GPU path.
    if (cpu_asg_idx.empty()) return false;

    if (prof.on && n > 1) {
        auto uniq = req_ids;
        std::sort(uniq.begin(), uniq.end());
        const uint64_t nu = uint64_t(std::unique(uniq.begin(), uniq.end()) - uniq.begin());
        prof.chunk.unique += nu;
        prof.chunk.waves += 1;
        prof.chunk.requested += nu;
    }

    // 1) Launch GPU VRAM hits + any async promotion DMA FIRST so they overlap with CPU execution.
    const A8Act pre_sa = (!is_prefill_chunk && cfg.n_expert_shared) ? pre_shared_moe_a8(local_layer, n) : A8Act{};
    const A8Act *pre_psa = pre_sa.q ? &pre_sa : nullptr;
    bool has_gpu_prom = false;
    bool can_dedup = false;
    Ds41VerifyDedupCounts a8_dp{};
    auto & dedup_slices = sc.dedup_slices;
    dedup_slices.clear();
    int n_gpu_hit_1 = 0, n_gpu_prom_1 = 0;
    Mat g{}, u{}, d{};
    if (!gpu_req_ids.empty()) {
        const auto gpu_slots = (n > 1 || defer_heat)
            ? bank->prepare_verify(local_layer, gpu_req_ids, n, defer_heat)
            : bank->prepare(local_layer, gpu_req_ids);
        const auto &gpu_missed = bank->last_missed();
        g = bank->gate();
        u = bank->up();
        d = bank->down();
        if (n == 1) {
            int *slot_buf = pinned_slots + size_t(local_layer) * K;
            int *asg_buf = pinned_asg + size_t(local_layer) * K;
            int n_gh = 0, n_gp = 0;
            for (size_t i = 0; i < gpu_slots.size(); ++i) {
                if (gpu_missed[i]) ++n_gp;
                else ++n_gh;
            }
            int hi_i = 0, pi_i = n_gh;
            for (size_t i = 0; i < gpu_slots.size(); ++i) {
                const int dst = gpu_missed[i] ? pi_i++ : hi_i++;
                slot_buf[dst] = gpu_slots[i];
                asg_buf[dst] = gpu_asg_idx[i];
            }
            n_gpu_hit_1 = n_gh;
            n_gpu_prom_1 = n_gp;
            has_gpu_prom = (n_gp > 0);
            const int n_gpu = n_gh + n_gp;
            ds41_check(cudaMemcpyAsync(expert_ids, slot_buf, size_t(n_gpu) * sizeof(int),
                                      cudaMemcpyHostToDevice, s()), "uploading CPU-lane GPU slot IDs");
            ds41_check(cudaMemcpyAsync(decode_asg_ids, asg_buf, size_t(n_gpu) * sizeof(int),
                                      cudaMemcpyHostToDevice, s()), "uploading CPU-lane GPU asg IDs");
            if (n_gh > 0) {
                project_experts(local_layer, g, u, d, x, xh, expert_ids, 1, n_gh, limit, decode_tmp_b, pre_psa);
                ds41_scatter_rows_bf16(decode_tmp_b, decode_asg_ids, down_b, n_gh, H, s());
            }
        } else {
            auto & full_slots = sc.full_slots;
            auto & full_missed = sc.full_missed;
            full_slots.assign(size_t(total_asg), -1);
            full_missed.assign(size_t(total_asg), 0);
            bool any_gh = false, any_gp = false;
            for (size_t i = 0; i < gpu_slots.size(); ++i) {
                const int a = gpu_asg_idx[i];
                full_slots[size_t(a)] = gpu_slots[i];
                full_missed[size_t(a)] = gpu_missed[i];
                any_gh |= (gpu_missed[i] == 0);
                any_gp |= (gpu_missed[i] != 0);
            }
            has_gpu_prom = any_gp;
            can_dedup = g.fmt && u.fmt && d.fmt &&
                        g.fmt->has_expert_dedup() && u.fmt->has_expert_dedup() && d.fmt->has_expert_dedup();
            if (can_dedup) {
                const size_t slice_stride = 2u * size_t(kDs41VerifyMax) * size_t(K) * size_t(kDs41VerifyDedupStride);
                for (int t0 = 0, si = 0; t0 < n; t0 += kDs41VerifyMax, ++si) {
                    const int sn = std::min(kDs41VerifyMax, n - t0);
                    const size_t a0 = size_t(t0) * size_t(K);
                    CpuLaneScratch::DedupSlice sl{};
                    sl.t0 = t0;
                    sl.dmap_base = size_t(si) * slice_stride;
                    sl.dp = ds41_fill_verify_dedup_maps(full_slots.data() + a0, full_missed.data() + a0, sn, K,
                                                        pinned_dmap + sl.dmap_base);
                    if (sl.dp.gu_ints > 0) {
                        ds41_check(cudaMemcpyAsync(verify_dmap + sl.dmap_base, pinned_dmap + sl.dmap_base,
                                                  2u * sl.dp.gu_ints * sizeof(int),
                                                  cudaMemcpyHostToDevice, s()), "uploading CPU-lane verify dedup maps");
                    }
                    if (sl.dp.hit_groups > 0) {
                        run_verify_dedup_phase(g, u, d, xh + size_t(t0) * size_t(H),
                                               verify_dmap + sl.dmap_base, verify_dmap + sl.dmap_base + sl.dp.gu_ints,
                                               0, sl.dp.hit_groups, 0, sl.dp.hit_asgs, limit,
                                               down_b + a0 * size_t(H));
                    }
                    dedup_slices.push_back(sl);
                }
            } else if (has_a8_experts(g, u, d)) {
                a8_dp = upload_a8_verify_dedup(full_slots.data(), full_missed.data(), n);
                project_a8_verify_phase(local_layer, g, u, d, n, limit, pre_psa, a8_dp, false);
            } else {
                for (int a = 0; a < total_asg; ++a) {
                    const bool is_gpu = full_slots[size_t(a)] >= 0;
                    pinned_dmap[a] = (is_gpu && !full_missed[size_t(a)]) ? full_slots[size_t(a)] : -1;
                    pinned_dmap[total_asg + a] = (is_gpu && full_missed[size_t(a)]) ? full_slots[size_t(a)] : -1;
                }
                ds41_check(cudaMemcpyAsync(verify_dmap, pinned_dmap, 2 * size_t(total_asg) * sizeof(int),
                                          cudaMemcpyHostToDevice, s()), "uploading CPU-lane verify slot IDs");
                if (any_gh) {
                    project_experts(local_layer, g, u, d, x, xh, verify_dmap, n, K, limit, down_b, pre_psa);
                }
            }
        }
        // Queue any promoted GPU misses on s() right after VRAM hits (async GPU-side event wait) so
        // s() and miss_stream stay strictly FIFO when transient GPU scratch waves are queued next.
        if (has_gpu_prom) {
            bank->wait_misses();
            if (n == 1) {
                project_experts(local_layer, g, u, d, x, xh, expert_ids + n_gpu_hit_1, 1, n_gpu_prom_1, limit, decode_tmp_b, pre_psa);
                ds41_scatter_rows_bf16(decode_tmp_b, decode_asg_ids + n_gpu_hit_1, down_b, n_gpu_prom_1, H, s());
            } else if (can_dedup) {
                for (const auto &sl : dedup_slices) {
                    if (sl.dp.miss_groups > 0) {
                        run_verify_dedup_phase(g, u, d, xh + size_t(sl.t0) * size_t(H),
                                               verify_dmap + sl.dmap_base, verify_dmap + sl.dmap_base + sl.dp.gu_ints,
                                               sl.dp.hit_groups, sl.dp.miss_groups, sl.dp.hit_asgs, sl.dp.miss_asgs,
                                               limit, down_b + size_t(sl.t0) * size_t(K) * size_t(H));
                    }
                }
            } else if (a8_dp.gu_ints > 0) {
                project_a8_verify_phase(local_layer, g, u, d, n, limit, pre_psa, a8_dp, true);
            } else {
                project_experts(local_layer, g, u, d, x, xh, verify_dmap + total_asg, n, K, limit, down_b, pre_psa);
            }
        }
        // Flush queued GPU hit kernels before CPU threads saturate host cores.
        (void) cudaStreamQuery(s());
    }

    // 2) Co-execute cold misses across GPU transient scratch (PCIe H2D + Tensor Core, zero VRAM bank eviction)
    //    AND the CPU lane (DDR4 + SIMD) in parallel while ReadPool loads any disk misses asynchronously:
    //    - Pin RAM-resident hits immediately and kick off async NVMe reads for disk misses.
    //    - Partition RAM hits by makespan (highest-token-count experts -> GPU scratch, light misses -> CPU).
    //    - Queue all GPU scratch ping-pong waves asynchronously, then run CPU math in parallel.
    //    - Wait for NVMe reads, co-execute admitted disk misses, and run bypassed misses on CPU.
    const auto t_cpu0 = prof.on ? Clock::now() : Clock::time_point{};
    HostExpertTier::CpuLaneFetch fetch{};
    struct CpuFetchGuard {
        MixedExpertCache *c = nullptr;
        HostExpertTier::CpuLaneFetch &f;
        ~CpuFetchGuard() { if (c) c->abort_cpu_lane_fetch(f); }
    } fetch_guard{bank.get(), fetch};
    bank->begin_cpu_lane_fetch(local_layer, cpu_uniq_ids, fetch, /*is_decode=*/!is_prefill_chunk);

    const size_t n_uniq = cpu_uniq_ids.size();
    auto & asgs_of_u = sc.asgs_of_u;
    if (asgs_of_u.size() < n_uniq) asgs_of_u.resize(n_uniq);
    for (size_t u = 0; u < n_uniq; ++u) asgs_of_u[u].clear();
    for (int a : cpu_asg_idx) {
        const int id = req_ids[size_t(a)];
        const auto it = std::find(cpu_uniq_ids.begin(), cpu_uniq_ids.end(), id);
        if (it != cpu_uniq_ids.end()) asgs_of_u[size_t(it - cpu_uniq_ids.begin())].push_back(a);
    }

    const int scr_slots = (pinned_scr_ids && dev_scr_ids && bank->host_tier()) ? bank->transient_scratch_slots() : 0;
    const int scr_half = scr_slots / 2;
    const size_t max_cpu_asg_dev = size_t(std::min(chunk, HostTierCpuExec::kMaxTokens)) * size_t(K);
    size_t scr_ids_cur = 0;
    int scr_wave_seq = 0;
    uint64_t n_gpu_scr_exp = 0;

    auto alloc_scr_ids = [&](size_t need) -> size_t {
        if (need > kDs41ScrIdsCap)
            throw std::logic_error("deepseek41: transient scratch index batch exceeds kDs41ScrIdsCap");
        if (scr_ids_cur + need > kDs41ScrIdsCap) {
            synchronize();
            scr_ids_cur = 0;
        }
        const size_t off = scr_ids_cur;
        scr_ids_cur += need;
        return off;
    };

    auto launch_gpu_scratch_waves = [&](const std::vector<size_t> &scr_u) {
        if (scr_u.empty() || scr_half <= 0) return;
        const int wave_cap = std::min<int>(scr_half, std::max(1, int(max_cpu_asg_dev)));
        for (size_t wi = 0; wi < scr_u.size(); wi += size_t(wave_cap)) {
            const int cw = std::min<int>(wave_cap, int(scr_u.size() - wi));
            const int grp = (scr_wave_seq++) & 1;
            std::vector<int> we;
            std::vector<const char *> wp;
            we.reserve(size_t(cw));
            wp.reserve(size_t(cw));
            bool single_asg_each = (n == 1);
            for (int j = 0; j < cw; ++j) {
                const size_t u = scr_u[wi + size_t(j)];
                we.push_back(cpu_uniq_ids[u]);
                wp.push_back(fetch.ptrs[u]);
                if (asgs_of_u[u].size() != 1) single_asg_each = false;
            }
            const auto tb = bank->stage_transient_scratch(local_layer, we, wp, grp);
            bank->wait_transient_scratch(grp);
            const bool scr_dedup = tb.gate.fmt && tb.up.fmt && tb.down.fmt &&
                                   tb.gate.fmt->has_expert_dedup() &&
                                   tb.up.fmt->has_expert_dedup() &&
                                   tb.down.fmt->has_expert_dedup();
            const bool scr_a8 = tb.gate.fmt && tb.up.fmt && tb.down.fmt &&
                                tb.gate.fmt->has_expert_a8() &&
                                tb.up.fmt->has_expert_a8() &&
                                tb.down.fmt->has_expert_a8();
            if (single_asg_each && cw <= K) {
                const size_t off = alloc_scr_ids(size_t(2 * cw));
                int *h_sl = pinned_scr_ids + off;
                int *h_as = h_sl + cw;
                for (int j = 0; j < cw; ++j) {
                    h_sl[j] = tb.slot_base + j;
                    h_as[j] = asgs_of_u[scr_u[wi + size_t(j)]][0];
                }
                ds41_check(cudaMemcpyAsync(dev_scr_ids + off, h_sl, size_t(2 * cw) * sizeof(int),
                                          cudaMemcpyHostToDevice, s()), "uploading transient scratch slot IDs");
                project_experts(local_layer, tb.gate, tb.up, tb.down, x, xh, dev_scr_ids + off, 1, cw, limit, decode_tmp_b, pre_psa);
                ds41_scatter_rows_bf16(decode_tmp_b, dev_scr_ids + off + cw, down_b, cw, H, s());
            } else if (scr_a8) {
                int grp_cnt = 0;
                for (int j = 0; j < cw; ++j) {
                    const int m = int(asgs_of_u[scr_u[wi + size_t(j)]].size());
                    grp_cnt += (m + kDs41VerifyDedupCols - 1) / kDs41VerifyDedupCols;
                }
                if (grp_cnt > 0) {
                    const size_t map_ints = size_t(grp_cnt) * size_t(kDs41VerifyDedupStride);
                    const size_t need_ints = size_t(total_asg) + map_ints;
                    const size_t off = alloc_scr_ids(need_ints);
                    int *h_slots = pinned_scr_ids + off;
                    int *h_gu = h_slots + total_asg;
                    std::fill_n(h_slots, size_t(total_asg), -1);
                    std::fill_n(h_gu, map_ints, 0);
                    int gi = 0;
                    for (int j = 0; j < cw; ++j) {
                        const int slot = tb.slot_base + j;
                        const auto &asgs = asgs_of_u[scr_u[wi + size_t(j)]];
                        for (size_t ao = 0; ao < asgs.size(); ao += size_t(kDs41VerifyDedupCols)) {
                            const int cnt = int(std::min<size_t>(size_t(kDs41VerifyDedupCols), asgs.size() - ao));
                            int *gu = h_gu + size_t(gi) * size_t(kDs41VerifyDedupStride);
                            gu[0] = slot;
                            gu[1] = cnt;
                            for (int c = 0; c < cnt; ++c) {
                                const int a = asgs[ao + size_t(c)];
                                h_slots[a] = slot;
                                gu[2 + c] = a / K;
                                gu[2 + kDs41VerifyDedupCols + c] = a;
                            }
                            ++gi;
                        }
                    }
                    ds41_check(cudaMemcpyAsync(dev_scr_ids + off, h_slots, need_ints * sizeof(int),
                                              cudaMemcpyHostToDevice, s()),
                               "uploading transient scratch A8 dedup maps");
                    const int *d_slots = dev_scr_ids + off;
                    const int *d_gu = d_slots + total_asg;
                    const A8ExpertRoutes routes{d_slots, nullptr, nullptr, n, K, 0, 0, d_gu, grp_cnt};
                    project_experts_a8(local_layer, tb.gate, tb.up, tb.down, x, routes, total_asg, limit, down_b, pre_psa);
                }
            } else if (scr_dedup) {
                // Build deduplicated group maps across all tokens in the wave so each scratch expert is read once
                // and down writes directly into down_b[a] with zero gather/scatter kernel launches.
                int grp_cnt = 0;
                int wave_asgs = 0;
                for (int j = 0; j < cw; ++j) {
                    const int m = int(asgs_of_u[scr_u[wi + size_t(j)]].size());
                    grp_cnt += (m + kDs41VerifyDedupCols - 1) / kDs41VerifyDedupCols;
                    wave_asgs += m;
                }
                if (grp_cnt > 0 && wave_asgs > 0) {
                    const size_t map_ints = size_t(grp_cnt) * size_t(kDs41VerifyDedupStride);
                    const size_t off = alloc_scr_ids(2u * map_ints);
                    int *h_gu = pinned_scr_ids + off;
                    int *h_dn = h_gu + map_ints;
                    std::fill_n(h_gu, 2u * map_ints, 0);
                    int gi = 0, compact = 0;
                    for (int j = 0; j < cw; ++j) {
                        const int slot = tb.slot_base + j;
                        const auto &asgs = asgs_of_u[scr_u[wi + size_t(j)]];
                        for (size_t ao = 0; ao < asgs.size(); ao += size_t(kDs41VerifyDedupCols)) {
                            const int cnt = int(std::min<size_t>(size_t(kDs41VerifyDedupCols), asgs.size() - ao));
                            int *gu = h_gu + size_t(gi) * size_t(kDs41VerifyDedupStride);
                            int *dn = h_dn + size_t(gi) * size_t(kDs41VerifyDedupStride);
                            gu[0] = slot;
                            gu[1] = cnt;
                            dn[0] = slot;
                            dn[1] = cnt;
                            for (int c = 0; c < cnt; ++c) {
                                const int a = asgs[ao + size_t(c)];
                                const int idx = compact++;
                                gu[2 + c] = a / K;
                                gu[2 + kDs41VerifyDedupCols + c] = idx;
                                dn[2 + c] = idx;
                                dn[2 + kDs41VerifyDedupCols + c] = a;
                            }
                            ++gi;
                        }
                    }
                    ds41_check(cudaMemcpyAsync(dev_scr_ids + off, h_gu, 2u * map_ints * sizeof(int),
                                              cudaMemcpyHostToDevice, s()),
                               "uploading transient scratch dedup maps");
                    const int *d_gu = dev_scr_ids + off;
                    const int *d_dn = d_gu + map_ints;
                    run_verify_dedup_phase(tb.gate, tb.up, tb.down, xh, d_gu, d_dn,
                                           0, grp_cnt, 0, wave_asgs, limit, down_b);
                }
            } else {
                // Compact the wave's distinct tokens into [mt][cw] so X3 dedup reads each scratch expert once.
                std::vector<int> toks;
                for (int j = 0; j < cw; ++j) {
                    for (int a : asgs_of_u[scr_u[wi + size_t(j)]]) toks.push_back(a / K);
                }
                std::sort(toks.begin(), toks.end());
                toks.erase(std::unique(toks.begin(), toks.end()), toks.end());
                const int max_mt = std::min<int>({
                    16,
                    int(input_half_elems / size_t(H)),
                    std::max(1, int(max_cpu_asg_dev / size_t(cw))),
                });
                for (size_t t0 = 0; t0 < toks.size(); t0 += size_t(max_mt)) {
                    const int mt = std::min<int>(max_mt, int(toks.size() - t0));
                    const size_t need = size_t(mt) + size_t(2 * mt * cw);
                    const size_t off = alloc_scr_ids(need);
                    int *h_tok = pinned_scr_ids + off;
                    int *h_sl = h_tok + mt;
                    int *h_as = h_sl + mt * cw;
                    std::fill_n(h_sl, mt * cw, -1);
                    std::fill_n(h_as, mt * cw, -1);
                    for (int ti = 0; ti < mt; ++ti) h_tok[ti] = toks[t0 + size_t(ti)];
                    for (int j = 0; j < cw; ++j) {
                        for (int a : asgs_of_u[scr_u[wi + size_t(j)]]) {
                            const int tok = a / K;
                            const auto tit = std::lower_bound(h_tok, h_tok + mt, tok);
                            if (tit != h_tok + mt && *tit == tok) {
                                const int ti = int(tit - h_tok);
                                h_sl[ti * cw + j] = tb.slot_base + j;
                                h_as[ti * cw + j] = a;
                            }
                        }
                    }
                    ds41_check(cudaMemcpyAsync(dev_scr_ids + off, h_tok, need * sizeof(int),
                                              cudaMemcpyHostToDevice, s()), "uploading transient scratch batch maps");
                    const int *d_tok = dev_scr_ids + off;
                    const int *d_sl = d_tok + mt;
                    const int *d_as = d_sl + mt * cw;
                    ds41_gather_rows_h(xh, d_tok, input_half, mt, H, s());
                    project_experts(local_layer, tb.gate, tb.up, tb.down, nullptr, input_half, d_sl, mt, cw, limit, cpu_out_dev_b);
                    ds41_scatter_rows_bf16(cpu_out_dev_b, d_as, down_b, mt * cw, H, s());
                }
            }
            bank->release_transient_scratch(grp);
            n_gpu_scr_exp += uint64_t(cw);
        }
        (void) cudaStreamQuery(s());
        if (bank_miss_stream) (void) cudaStreamQuery(bank_miss_stream);
    };

    auto & ram_u = sc.ram_u; ram_u.clear();
    auto & disk_u = sc.disk_u; disk_u.clear();
    for (size_t u = 0; u < n_uniq; ++u) {
        if (u < fetch.ptrs.size() && fetch.ptrs[u]) ram_u.push_back(u);
        else disk_u.push_back(u);
    }

    auto & ram_asgs = sc.ram_asgs; ram_asgs.clear();
    auto & miss_asgs = sc.miss_asgs; miss_asgs.clear();
    int n_cpu_out = 0;
    if (!ram_u.empty()) {
        auto & gpu_scr_u = sc.gpu_scr_u; gpu_scr_u.clear();
        auto & cpu_ram_u = sc.cpu_ram_u; cpu_ram_u.clear();
        if (scr_half > 0 && slot_b > 0) {
            auto & counts = sc.counts;
            counts.resize(ram_u.size());
            for (size_t i = 0; i < ram_u.size(); ++i) counts[i] = int(asgs_of_u[ram_u[i]].size());
            const double gpu_busy = has_gpu_prom
                ? (double(std::max<size_t>(1u, promote.size())) * double(slot_b) / (pcie_gbps * 1.0e6))
                : 0.0;
            const auto part = ds41_partition_cpu_gpu_misses(counts, slot_b, cpu_exec->threads(),
                                                            pcie_gbps, gpu_busy, overlap_credit, 64, cpu_cost,
                                                            host_ddr_gbps);
            gpu_scr_u.reserve(part.gpu_idx.size());
            cpu_ram_u.reserve(part.cpu_idx.size());
            for (int idx : part.gpu_idx) gpu_scr_u.push_back(ram_u[size_t(idx)]);
            for (int idx : part.cpu_idx) cpu_ram_u.push_back(ram_u[size_t(idx)]);
        } else {
            cpu_ram_u = ram_u;
        }
        launch_gpu_scratch_waves(gpu_scr_u);
        for (size_t u : cpu_ram_u) {
            const int id = cpu_uniq_ids[u];
            const char *blk = fetch.ptrs[u];
            for (int a : asgs_of_u[u]) {
                pinned_cpu_asg[n_cpu_out] = a;
                ram_asgs.push_back({a / K, n_cpu_out, id, blk});
                ++n_cpu_out;
            }
        }
    }

    bool x_converted = false;
    auto ensure_x_f32 = [&] {
        if (x_converted) return;
        ds41_check(cudaEventSynchronize(cpu_x_ev.get()), "waiting for CPU-lane expert input");
        cpu_x_f32.resize(size_t(n) * size_t(H));
        HostTierCpuExec::f16_to_f32(reinterpret_cast<const uint16_t *>(pinned_cpu_x),
                                    cpu_x_f32.data(), size_t(n) * size_t(H));
        x_converted = true;
    };
    if (!ram_asgs.empty()) {
        ensure_x_f32();
        cpu_exec->run(layer_cpu_desc[size_t(local_layer)], cpu_x_f32.data(), n,
                      ram_asgs.data(), int(ram_asgs.size()), pinned_cpu_out);
    }

    const auto *ht = bank->host_tier();
    auto execute_disk_batch = [&](const std::vector<size_t> &batch_u) {
        if (batch_u.empty()) return;
        std::vector<size_t> disk_pinned_u, disk_cpu_only_u;
        disk_pinned_u.reserve(batch_u.size());
        disk_cpu_only_u.reserve(batch_u.size());
        for (size_t u : batch_u) {
            const int id = cpu_uniq_ids[u];
            const char *blk = fetch.ptrs[u];
            // Only HostTier-admitted (pinned) blocks may be DMA'd to GPU scratch; bypassed scratch blocks run on CPU.
            if (scr_half > 0 && slot_b > 0 && ht && ht->peek_ptr(local_layer, id) == blk)
                disk_pinned_u.push_back(u);
            else
                disk_cpu_only_u.push_back(u);
        }
        if (!disk_pinned_u.empty()) {
            std::vector<int> counts(disk_pinned_u.size());
            for (size_t i = 0; i < disk_pinned_u.size(); ++i) counts[i] = int(asgs_of_u[disk_pinned_u[i]].size());
            double cpu_pre_ms = 0.0;
            for (size_t u : disk_cpu_only_u) {
                cpu_pre_ms += host_tier_estimate_cpu_ms(int(asgs_of_u[u].size()), slot_b, cpu_exec->threads(), cpu_cost);
            }
            const auto part = ds41_partition_cpu_gpu_misses(counts, slot_b, cpu_exec->threads(),
                                                            pcie_gbps, 0.0, cpu_pre_ms, 64, cpu_cost,
                                                            host_ddr_gbps);
            std::vector<size_t> disk_gpu_u;
            disk_gpu_u.reserve(part.gpu_idx.size());
            for (int idx : part.gpu_idx) disk_gpu_u.push_back(disk_pinned_u[size_t(idx)]);
            for (int idx : part.cpu_idx) disk_cpu_only_u.push_back(disk_pinned_u[size_t(idx)]);
            launch_gpu_scratch_waves(disk_gpu_u);
        }
        miss_asgs.clear();
        for (size_t u : disk_cpu_only_u) {
            const int id = cpu_uniq_ids[u];
            const char *blk = fetch.ptrs[u];
            for (int a : asgs_of_u[u]) {
                pinned_cpu_asg[n_cpu_out] = a;
                miss_asgs.push_back({a / K, n_cpu_out, id, blk});
                ++n_cpu_out;
            }
        }
        if (!miss_asgs.empty()) {
            ensure_x_f32();
            cpu_exec->run(layer_cpu_desc[size_t(local_layer)], cpu_x_f32.data(), n,
                          miss_asgs.data(), int(miss_asgs.size()), pinned_cpu_out);
        }
    };

    // Stream completed NVMe disk misses one arrival batch at a time so CPU/GPU execution of expert i
    // overlaps with ReadPool reading experts i+1..k in the background.
    auto & disk_handled = sc.disk_handled;
    disk_handled.assign(n_uniq, 0);
    if (fetch.async_active && fetch.miss_pos.size() > 1) {
        auto & ready_u = sc.ready_u; ready_u.clear();
        auto & batch_u = sc.batch_u;
        while (bank->take_ready_cpu_lane_misses(fetch, ready_u)) {
            batch_u.clear();
            for (size_t u : ready_u) {
                if (u < n_uniq && !disk_handled[u] && u < fetch.ptrs.size() && fetch.ptrs[u]) {
                    disk_handled[u] = 1;
                    batch_u.push_back(u);
                }
            }
            if (!batch_u.empty()) execute_disk_batch(batch_u);
        }
    }

    bank->finish_cpu_lane_fetch(fetch);

    auto & rem_disk_u = sc.rem_disk_u; rem_disk_u.clear();
    for (size_t u : disk_u) {
        if (disk_handled[u]) continue;
        const char *blk = (u < fetch.ptrs.size()) ? fetch.ptrs[u] : nullptr;
        if (!blk)
            throw std::logic_error("deepseek41: CPU-lane fetch completed with null expert block");
        rem_disk_u.push_back(u);
    }
    execute_disk_batch(rem_disk_u);
    bank->release_host_tier_pins();
    fetch_guard.c = nullptr;
    if (prof.on) {
        const uint64_t non_fb = uint64_t(cpu_uniq_ids.size());
        prof.chunk.cpu_experts += non_fb > n_gpu_scr_exp ? (non_fb - n_gpu_scr_exp) : 0;
        prof.chunk.cpu_asgs += uint64_t(n_cpu_out);
        prof.chunk.cpu_ms += Ds41Prof::ms_between(t_cpu0, Clock::now());
    }

    // 3) Upload CPU results, scatter into down_b, and sum.
    lap(Ds41Prof::load);

    if (n_cpu_out > 0) {
        ds41_check(cudaMemcpyAsync(cpu_out_dev_b, pinned_cpu_out, size_t(n_cpu_out) * size_t(H) * sizeof(uint16_t),
                                  cudaMemcpyHostToDevice, s()), "uploading CPU-lane expert outputs");
        ds41_check(cudaMemcpyAsync(cpu_asg_dev_ids, pinned_cpu_asg, size_t(n_cpu_out) * sizeof(int),
                                  cudaMemcpyHostToDevice, s()), "uploading CPU-lane assignment IDs");
        ds41_scatter_rows_bf16(cpu_out_dev_b, cpu_asg_dev_ids, down_b, n_cpu_out, H, s());
    }
    moe_common::moe_sum(down_b, route_weights, shared_output, y, K, H, s(), n);
    if (do_hc_post) ds41_hc_post(y, h, post, comb, h, hc, H, n, s());
    if (!async_promote.empty()) {
        // Defer background D2H+H2D promotion to the peer-wait / step boundary (holding verify() items until commit).
        ds41_queue_async_promotes(pending_async_promotes, local_layer, async_promote, async_promote_gain,
                                  defer_heat, verify_recording, async_promote_empty_only);
    }
    lap(Ds41Prof::expert);
    (void) layer;
    return true;
}

void Ds41Cuda::flush_deferred_async_promotes() {
    if (pending_async_promotes.empty()) return;
    if (!bank || unusable) { pending_async_promotes.clear(); return; }
    const auto ready = ds41_take_ready_async_promotes(pending_async_promotes);
    if (ready.empty()) return;

    std::vector<MixedExpertCache::AsyncPromoteItem> batch;
    batch.reserve(ready.size());
    for (const auto &c : ready) batch.push_back({c.local_layer, c.expert_id, c.defer_heat, c.empty_only});

    const bool multi_gpu = tp && tp->world() > 1;
    const size_t max_bytes = ds41_peer_async_promote_budget(
        multi_gpu, last_relay_wait_us, pcie_h2d_gbps, drip_bw_bpus, max_layer_slot_bytes);
    const DecodeDiskMissGuard miss_guard(this, true);
    (void) bank->promote_async_batch(batch, max_bytes);
}

void Ds41Cuda::run_verify_moe(const Ds41Layer &w, int layer, int pos, int n, const __half *x_h) {
    using namespace tqllm_cuda;
    const int H = cfg.hidden;
    const float *shared_output = nullptr;

    const __half *xh = x_h;
    if (!xh) {
        common::f32_to_half(x, expert_input, n * H, s());
        xh = expert_input;
    }
    const int local_layer = layer - lo;
    const bool copy_cpu_x = can_stage_cpu_x(local_layer, n);
    stage_moe_route_d2h(xh, n, copy_cpu_x);

    if (cfg.n_expert_shared) {
        verify_shared_expert(w, layer, n, xh);
        shared_output = shared;
    }
    ds41_check(cudaEventSynchronize(route_ev.get()), "waiting for verify routed experts");
    lap(Ds41Prof::route);
    run_verify_moe_routed(w, layer, pos, n, xh, shared_output, /*do_hc_post=*/false, copy_cpu_x);
}

void Ds41Cuda::run_verify_moe_routed(const Ds41Layer &w, int layer, int pos, int n, const __half *xh,
                                     const float *shared_output, bool do_hc_post, bool cpu_x_staged) {
    using namespace tqllm_cuda;
    const int H = cfg.hidden, hc = cfg.hc_mult, K = cfg.n_experts_used;
    const int total_asg = n * K;
    const float limit = cfg.swiglu_clamp_exp[layer];
    const int local_layer = layer - lo;
    (void) w;

    if (bank) bank->det_tick();
    const std::vector<int> req_ids(pinned_experts, pinned_experts + total_asg);
    const bool defer_heat = (n > 1) && local_layer >= 0 && size_t(local_layer) < verify_pending.layer_routes.size();
    if (defer_heat) verify_pending.layer_routes[size_t(local_layer)] = req_ids;

    if (run_moe_cpu_lane(local_layer, layer, n, xh, req_ids, limit, shared_output, defer_heat, do_hc_post,
                         cpu_x_staged)) {
        return;
    }

    auto uniq = req_ids;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    const int n_unique = int(uniq.size());
    const int tier_cap = host_tier_layer_max_miss(local_layer);
    const int wave_slots = tier_cap > 0 ? std::min(bank->slots(local_layer), tier_cap) : bank->slots(local_layer);

    if (n_unique <= wave_slots && bank->fits_together(local_layer, uniq)) {
        if (prof.on) {
            prof.chunk.unique += uint64_t(n_unique);
            prof.chunk.waves += 1;
            prof.chunk.requested += uint64_t(n_unique);
        }
        const auto slots = route_trace.on
            ? prepare_traced_experts(layer, pos, req_ids, false, n, defer_heat)
            : bank->prepare_verify(local_layer, req_ids, n, defer_heat);
        const auto g = bank->gate(), u = bank->up(), d = bank->down();
        const bool can_dedup = g.fmt && u.fmt && d.fmt &&
                               g.fmt->has_expert_dedup() && u.fmt->has_expert_dedup() && d.fmt->has_expert_dedup();
        if (can_dedup) {
            const auto &missed = bank->last_missed();
            const Ds41VerifyDedupCounts dp = (int(slots.size()) == total_asg && int(missed.size()) == total_asg)
                ? ds41_fill_verify_dedup_maps(slots.data(), missed.data(), n, K, pinned_dmap)
                : Ds41VerifyDedupCounts{};
            if (dp.hit_asgs + dp.miss_asgs != total_asg)
                throw std::logic_error("deepseek41: verify dedup plan does not cover every assignment");
            ds41_check(cudaMemcpyAsync(verify_dmap, pinned_dmap, 2u * dp.gu_ints * sizeof(int),
                                      cudaMemcpyHostToDevice, s()), "uploading verify dedup maps");
            const int *d_gu = verify_dmap;
            const int *d_dn = verify_dmap + dp.gu_ints;
            auto run_phase = [&](int grp_off, int grp_cnt, int asg_off, int asg_cnt) {
                run_verify_dedup_phase(g, u, d, xh, d_gu, d_dn, grp_off, grp_cnt, asg_off, asg_cnt, limit);
            };
            if (dp.hit_groups > 0 && dp.miss_groups > 0) {
                run_phase(0, dp.hit_groups, 0, dp.hit_asgs);
                bank->wait_misses();
                lap(Ds41Prof::load);
                run_phase(dp.hit_groups, dp.miss_groups, dp.hit_asgs, dp.miss_asgs);
            } else {
                if (dp.miss_groups > 0) bank->wait_misses();
                lap(Ds41Prof::load);
                run_phase(0, dp.hit_groups + dp.miss_groups, 0, dp.hit_asgs + dp.miss_asgs);
            }
        } else if (has_a8_experts(g, u, d)) {
            run_verify_a8_dedup(local_layer, g, u, d, slots, n, limit);
        } else {
            const auto &missed = bank->last_missed();
            bool any_hit = false, any_miss = false;
            if (missed.size() == slots.size()) {
                for (uint8_t m : missed) {
                    any_hit |= (m == 0);
                    any_miss |= (m != 0);
                }
            }
            const A8Act ver_sa = cfg.n_expert_shared ? pre_shared_moe_a8(local_layer, n) : A8Act{};
            const A8Act *ver_psa = ver_sa.q ? &ver_sa : nullptr;
            if (any_hit && any_miss) {
                // Overlap hit expert compute with async PCIe DMA of missing experts. Every banked WeightFormat
                // skips id == -1 without touching other rows, so the two passes are bit-identical to one pass.
                for (int a = 0; a < total_asg; ++a) {
                    pinned_dmap[a] = missed[size_t(a)] ? -1 : slots[size_t(a)];
                    pinned_dmap[total_asg + a] = missed[size_t(a)] ? slots[size_t(a)] : -1;
                }
                ds41_check(cudaMemcpyAsync(verify_dmap, pinned_dmap, 2 * size_t(total_asg) * sizeof(int),
                                          cudaMemcpyHostToDevice, s()), "uploading verify split expert slot IDs");
                project_experts(local_layer, g, u, d, x, xh, verify_dmap, n, K, limit, down_b, ver_psa);
                bank->wait_misses();
                lap(Ds41Prof::load);
                project_experts(local_layer, g, u, d, x, xh, verify_dmap + total_asg, n, K, limit, down_b, ver_psa);
            } else {
                std::copy(slots.begin(), slots.end(), pinned_experts);
                ds41_check(cudaMemcpyAsync(expert_ids, pinned_experts, slots.size() * sizeof(int),
                                          cudaMemcpyHostToDevice, s()), "uploading verify expert slot IDs");
                if (any_miss || missed.size() != slots.size()) bank->wait_misses();
                lap(Ds41Prof::load);
                project_experts(local_layer, g, u, d, x, xh, expert_ids, n, K, limit, down_b, ver_psa);
            }
        }
        moe_common::moe_sum(down_b, route_weights, shared_output, y, K, H, s(), n);
        if (do_hc_post) ds41_hc_post(y, h, post, comb, h, hc, H, n, s());
        lap(Ds41Prof::expert);
        return;
    }

    // Multi-wave fallback when bank/tier capacity is smaller than the verify batch's unique experts.
    host_experts = req_ids;
    const auto waves = stacked_expert_waves(host_experts, K, wave_slots);
    if (prof.on) {
        prof.chunk.unique += uint64_t(n_unique);
        prof.chunk.waves += waves.size();
        for (const auto &wave : waves) prof.chunk.requested += wave.ids.size();
    }
    for (const auto &wave : waves) {
        int cur = wave.first;
        const int wave_end = wave.first + wave.tokens;
        while (cur < wave_end) {
            int count = wave_end - cur;
            while (count > 1) {
                const std::vector<int> chk(host_experts.begin() + cur * K, host_experts.begin() + (cur + count) * K);
                if (bank->fits_together(local_layer, chk)) break;
                --count;
            }
            const int first = cur;
            cur += count;
            const auto begin = host_experts.begin() + first * K;
            const std::vector<int> wave_req(begin, begin + count * K);
            const auto slots = route_trace.on
                ? prepare_traced_experts(layer, pos + first, wave_req, false, count, defer_heat)
                : bank->prepare_verify(local_layer, wave_req, count, defer_heat);
            std::copy(slots.begin(), slots.end(), pinned_experts + first * K);
            int *wave_ids = expert_ids + first * K;
            ds41_check(cudaMemcpyAsync(wave_ids, pinned_experts + first * K, slots.size() * sizeof(int),
                                      cudaMemcpyHostToDevice, s()), "uploading verify wave slot IDs");
            bank->wait_misses();
            lap(Ds41Prof::load);
            const auto g = bank->gate(), u = bank->up(), d = bank->down();
            const A8Act wave_sa = cfg.n_expert_shared ? pre_shared_moe_a8(local_layer, n) : A8Act{};
            const A8Act wave_sub = wave_sa.q ? moe_a8_in_desc[size_t(local_layer)].fmt->a8_act_slice(wave_sa, H, first) : A8Act{};
            project_experts(local_layer, g, u, d, x + size_t(first) * H, xh + size_t(first) * H, wave_ids, count, K, limit, down_b,
                            wave_sub.q ? &wave_sub : nullptr);
            moe_common::moe_sum(down_b, route_weights + first * K,
                                shared_output ? shared_output + size_t(first) * H : nullptr,
                                y + size_t(first) * H, K, H, s(), count);
            lap(Ds41Prof::expert);
        }
    }
    if (do_hc_post) ds41_hc_post(y, h, post, comb, h, hc, H, n, s());
}

void Ds41Cuda::forward_verify(const uint32_t *ids, int pos, int n, uint32_t *next_out, bool client) {
    using namespace tqllm_cuda;
    require_usable();
    const int H = cfg.hidden, hc = cfg.hc_mult;
    valid = false;
    struct RecordingGuard {
        bool &flag;
        explicit RecordingGuard(bool &f) : flag(f) { flag = true; }
        ~RecordingGuard() { flag = false; }
    } rec_guard{verify_recording};
    auto fail = [&]() noexcept {
        valid = false;
        verify_pending = VerifyPending{};
        clear_session_state();
        first_logits_ready = false;
        if (tp) tp->shutdown();
        const bool drained = drain_streams();
        unusable = !drained || tp;
    };
    try {
        verify_pending = VerifyPending{};
        verify_pending.pos = uint32_t(pos);
        verify_pending.n = n;
        verify_pending.tokens.assign(ids, ids + n);
        verify_pending.history_before = (pos == 0) ? std::vector<int32_t>{} : history;
        verify_pending.layer_routes.assign(size_t(hi - lo), {});
        if (pos == 0) history.clear();
        if (lo == 0) {
            drop_unresolved_async_promotes();
            int64_t rows[kDs41VerifyMax];
            for (int t = 0; t < n; ++t) rows[t] = int64_t(ids[t]);
            embedding.gather_f32(rows, size_t(n), pinned_embed, reference_quant);
            ds41_check(cudaMemcpyAsync(x, pinned_embed, size_t(n) * size_t(H) * sizeof(float),
                                      cudaMemcpyHostToDevice, s()), "uploading verify embeddings");
            ds41_broadcast_embed(x, h, hc, H, n, s());
            ds41_init_pre(pre, hc, n, s());
            lap(Ds41Prof::embed);
        } else {
            const auto t_wait0 = Clock::now();
            run_peer_wait_work();
            relay(incoming, false, pos, n);
            // Block (0% CPU) until upstream peer relay completes so idle local ranks never spin-steal
            // a physical CPU core from the active rank's HostTierCpuExec worker pool.
            synchronize_blocking("waiting for incoming verify peer relay");
            const double dt_us = std::chrono::duration<double, std::micro>(Clock::now() - t_wait0).count();
            if (dt_us > 10.0) last_relay_wait_us = last_relay_wait_us > 0.0 ? (0.75 * last_relay_wait_us + 0.25 * dt_us) : dt_us;
            lap(Ds41Prof::relay_wait);
        }
        const std::vector<int64_t> hashes = advance_engram_hashes(ids, n);
        const bool async_engram = pinned_engram && engram_prefetch && engram.is_open() && !hashes.empty();
        Ds41EngramPrefetcher::DrainGuard engram_drain{async_engram ? engram_prefetch.get() : nullptr};
        if (async_engram) {
            const int cols = cfg.engram_cols, count = n * cols;
            const size_t engram_w = size_t(cols) * size_t(cfg.engram_head_dim);
            std::vector<Ds41EngramPrefetcher::Task> tasks;
            for (int l = lo; l < hi; ++l) {
                if (!local[size_t(l - lo)].engram_gate) continue;
                const int eidx = cfg.engram_index(l);
                if (eidx < 0) continue;
                float *ebuf = pinned_engram + size_t(eidx) * engram_pin_toks() * engram_w;
                tasks.push_back({eidx, hashes.data() + size_t(eidx) * size_t(count), size_t(count), ebuf});
            }
            if (!tasks.empty()) engram_prefetch->start(std::move(tasks), reference_quant);
        }
        if (n >= 2 && !decode_graphs_disabled() && d_pos && pinned_pos) {
            if (pos_ev_pending) {
                ds41_check(cudaEventSynchronize(pos_ev.get()), "waiting for verify position upload");
                pos_ev_pending = false;
            }
            *pinned_pos = pos;
            ds41_check(cudaMemcpyAsync(d_pos, pinned_pos, sizeof(int), cudaMemcpyHostToDevice, s()),
                       "uploading verify position");
            ds41_check(cudaEventRecord(pos_ev.get(), s()), "recording verify position upload");
            pos_ev_pending = true;
        }
        {
        const HostTierCpuExec::ScopedCallerPin caller_pin(cpu_exec.get());
        const DecodeDiskMissGuard miss_guard(this, true);
        for (int l = lo; l < hi; ++l) {
            const auto &w = local[l - lo];
            // DSpark taps the uniform stream mean ENTERING each target layer (before layer l runs).
            if (dspark) dspark->capture_tap(l, h, nullptr, 0, n);
            if (w.engram_gate) {
                const int cols = cfg.engram_cols, count = n * cols;
                const int eidx = cfg.engram_index(l);
                const size_t engram_w = size_t(cols) * size_t(cfg.engram_head_dim);
                float *ebuf = pinned_engram + size_t(eidx) * engram_pin_toks() * engram_w;
                if (async_engram) engram_prefetch->wait(eidx);
                else engram.gather_f32(hashes.data() + size_t(eidx) * count, size_t(count), ebuf, reference_quant);
                ds41_check(cudaMemcpyAsync(engram_input, ebuf, size_t(n) * engram_w * sizeof(float),
                                          cudaMemcpyHostToDevice, s()), "uploading verify Engram rows");
                project(w.engram.mat, engram_input, engram_output, n);
                ds41_engram_apply(h, engram_output, w.engram_gate, hc, H, cfg.rms_eps, n, s());
                lap(Ds41Prof::embed);
            }
            if (can_graph_verify_layer(w, l, pos, n)) {
                forward_verify_layer_graphed(w, l, pos, n);
            } else {
                const bool attn_ov = mhc_stream && w.attn.raw_f32();
                prepare_into(w.attn, h, pre, x, mix, post, comb, n, attn_ov, expert_input);
                attention(w, l, pos, n, expert_input);
                if (attn_ov) ds41_check(cudaStreamWaitEvent(s(), mhc_done.get(), 0), "waiting for verify mHC mixes");
                ds41_hc_post(y, h, post, comb, h, hc, H, n, s());
                lap(Ds41Prof::attn);
                const bool ffn_ov = mhc_stream && w.ffn.raw_f32();
                prepare_into(w.ffn, h, pre, x, mix, post, comb, n, ffn_ov, expert_input);
                moe(w, l, pos, n, /*is_prefill=*/false, expert_input);
                if (ffn_ov) ds41_check(cudaStreamWaitEvent(s(), mhc_done.get(), 0), "waiting for verify mHC mixes");
                ds41_hc_post(y, h, post, comb, h, hc, H, n, s());
                lap(Ds41Prof::expert);
            }
        }
        }
        if (cpu_exec) cpu_exec->park();
        auto t_post_relay = Clock::time_point{};
        if (hi < cfg.n_layer) {
            relay(outgoing, true, pos, n);
            lap(Ds41Prof::relay_send);
            t_post_relay = Clock::now();
            run_peer_wait_work();
        }
        const bool use_sampling = client && samp.temperature > 0.f;
        const bool use_gpu_gumbel = use_sampling && full_vocab_draw(samp, cfg.vocab);
        const bool dev_sampled = !use_sampling || use_gpu_gumbel;
        if (hi == cfg.n_layer) {
            ds41_hc_pre(h, pre, x, hc, H, n, s());
            const bool head_a8 = head.mat.fmt && head.mat.fmt->has_a8();
            const int head_step = (!head_a8 && head.mat.fmt && head.mat.fmt->max_matvec_cols() > 0)
                                      ? head.mat.fmt->max_matvec_cols()
                                      : n;
            const bool head_half = !head_a8 && head.mat.fmt && head_step >= 1 && size_t(n) * size_t(H) <= input_half_elems;
            common::rmsnorm(x, final_norm, x, head_half ? input_half : nullptr, H, cfg.rms_eps, s(), n);
            for (int d = 0; d < n; d += head_step) {
                const int nd = std::min(head_step, n - d);
                float *dst = scores + size_t(d) * size_t(cfg.vocab);
                if (head_half) head.mat.fmt->matvec_f32(head.mat, input_half + size_t(d) * H, dst, nd, s());
                else project(head.mat, x + size_t(d) * H, dst, nd);
            }
            if (!use_sampling) {
                common::argmax_rows(scores, cfg.vocab, n, next_token, s());
            } else if (use_gpu_gumbel) {
                if (!gumbel_sampler) gumbel_sampler = std::make_unique<GumbelGpuSampler>();
                uint32_t positions[kDs41VerifyMax];
                for (int t = 0; t < n; ++t) positions[t] = uint32_t(pos + t + 1);
                gumbel_sampler->sample_rows(scores, cfg.vocab, n, samp, positions, generated, ids, next_token, s());
            } else {
                host_logits.resize(size_t(n) * size_t(cfg.vocab));
                ds41_check(cudaMemcpyAsync(host_logits.data(), scores, size_t(n) * size_t(cfg.vocab) * sizeof(float),
                                          cudaMemcpyDeviceToHost, s()), "reading verify logits for sampling");
                synchronize();
                std::vector<uint32_t> recent = generated;
                recent.reserve(generated.size() + size_t(n));
                for (int t = 0; t < n; ++t) {
                    if (t > 0) recent.push_back(ids[t]);
                    float *row = host_logits.data() + size_t(t) * size_t(cfg.vocab);
                    if (!mask_nonfinite_logits(row, cfg.vocab))
                        throw std::runtime_error("deepseek41: no finite logit to sample at position " +
                                                 std::to_string(uint32_t(pos + t + 1)));
                    const uint32_t tok = sample_reference(row, cfg.vocab, samp, recent,
                                                          gumbel_key(samp.seed, uint32_t(pos + t + 1)));
                    next_tokens_host[t] = int(tok);
                }
                if (tp) {
                    ds41_check(cudaMemcpyAsync(next_token, next_tokens_host, size_t(n) * sizeof(int),
                                              cudaMemcpyHostToDevice, s()), "uploading sampled verify tokens");
                }
            }
        }
        if (tp) {
            tp->broadcast(next_token, size_t(n) * sizeof(int), tp->world() - 1, s());
            ds41_check(cudaMemcpyAsync(next_tokens_host, next_token, size_t(n) * sizeof(int),
                                      cudaMemcpyDeviceToHost, s()), "reading broadcast verify tokens");
        } else if (dev_sampled) {
            ds41_check(cudaMemcpyAsync(next_tokens_host, next_token, size_t(n) * sizeof(int),
                                      cudaMemcpyDeviceToHost, s()), "reading verify tokens");
        }
        if (tp && hi < cfg.n_layer) synchronize_blocking("waiting for peer verify token broadcast");
        else if (tp || dev_sampled) synchronize();
        if (use_gpu_gumbel) {
            for (int t = 0; t < n; ++t) {
                if (next_tokens_host[t] < 0)
                    throw std::runtime_error("deepseek41: no finite logit to sample at position " +
                                             std::to_string(uint32_t(pos + t + 1)));
            }
        }
        if (hi < cfg.n_layer) {
            const double dt_us = std::chrono::duration<double, std::micro>(Clock::now() - t_post_relay).count();
            if (dt_us > 10.0) last_relay_wait_us = last_relay_wait_us > 0.0 ? (0.75 * last_relay_wait_us + 0.25 * dt_us) : dt_us;
        }
        if (tp && !tp->alive()) throw std::runtime_error("deepseek41: layer split lost a rank");
        for (int t = 0; t < n; ++t) next_out[t] = uint32_t(next_tokens_host[t]);
        position = uint32_t(pos + n);
        record_cached(ids, uint32_t(pos), n);
        valid = true;
        verify_pending.active = true;
        lap(Ds41Prof::head);
    } catch (...) {
        fail();
        throw;
    }
}

void Ds41Cuda::commit_verify(int k) {
    require_usable();
    if (!verify_pending.active)
        throw std::logic_error("deepseek41: commit() called without an active verify()");
    if (k < 0 || k > verify_pending.n)
        throw std::invalid_argument("deepseek41: commit(" + std::to_string(k) + ") outside 0.." +
                                    std::to_string(verify_pending.n));
    try {
        if (k < verify_pending.n) {
            const uint32_t new_pos = verify_pending.pos + uint32_t(k);
            if ((new_pos & 1u) != 0u) {
                const int D = cfg.head_dim;
                const size_t bytes = size_t(D) * sizeof(float);
                for (int l = lo; l < hi; ++l) {
                    if (!verify_pending_v[l] || !verify_pending_g[l]) continue;
                    const float *src_v = (k == 0) ? verify_pending_snap_v[l]
                                                  : (verify_pending_v[l] + size_t(k - 1) * D);
                    const float *src_g = (k == 0) ? verify_pending_snap_g[l]
                                                  : (verify_pending_g[l] + size_t(k - 1) * D);
                    ds41_check(cudaMemcpyAsync(pending_values[l], src_v, bytes, cudaMemcpyDeviceToDevice, s()),
                               "restoring pending compressor values after verify commit");
                    ds41_check(cudaMemcpyAsync(pending_gates[l], src_g, bytes, cudaMemcpyDeviceToDevice, s()),
                               "restoring pending compressor gates after verify commit");
                }
            }
            history = verify_pending.history_before;
            if (engram.is_open() && cfg.engram_ngram_size > 1) {
                const int keep = cfg.engram_ngram_size - 1;
                for (int i = 0; i < k; ++i) {
                    if (int(history.size()) == keep) history.erase(history.begin());
                    history.push_back(int32_t(verify_pending.tokens[size_t(i)]));
                }
            }
            position = new_pos;
            cached_tokens.resize(position);
            cached_images = clip_image_spans(cached_images, position);
        }
        if (bank && !verify_pending.layer_routes.empty()) {
            const size_t committed_asgs = size_t(k) * size_t(cfg.n_experts_used);
            for (int ll = 0; ll < int(verify_pending.layer_routes.size()); ++ll) {
                const auto & routes = verify_pending.layer_routes[size_t(ll)];
                if (routes.empty()) continue;
                if (k == 0) bank->commit_verify_heat(ll, nullptr, 0, 0);
                else if (routes.size() >= committed_asgs)
                    bank->commit_verify_heat(ll, routes.data(), committed_asgs, k);
            }
        }
        if (!pending_async_promotes.empty()) {
            pending_async_promotes = ds41_filter_committed_async_promotes(
                pending_async_promotes, verify_pending.layer_routes, verify_pending.n, k, cfg.n_experts_used);
        }
        if (dspark) {
            if (k > 0) dspark->ingest_context(int(verify_pending.pos), k);
            else dspark->rewind(int(position));
        }
        if (lo == 0 && hi == cfg.n_layer) flush_deferred_async_promotes();
        verify_pending = VerifyPending{};
    } catch (...) {
        valid = false;
        verify_pending = VerifyPending{};
        clear_session_state();
        first_logits_ready = false;
        if (tp) tp->shutdown();
        const bool drained = drain_streams();
        unusable = !drained || tp;
        throw;
    }
}

}  // namespace tqllm
