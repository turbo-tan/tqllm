// Flash-Next request prefill: memory plan, expert bank borrow and refill, chunked prompt, MTP catch-up.
#include "core/prompt_change.hpp"
#include "debug.hpp"
#include "fn_engine.hpp"
#include <cmath>
#include <exception>
#include <limits>
#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>
#include <optional>
#include "decode_rules.hpp"
#include "prefill_observer_cuda.hpp"
#include "prefill_windows.hpp"
#include "volta_expert.hpp"

namespace tqllm::flashnext {

void trim_default_mempool() {
    ck(tqllm::trim_device_pool());
}

void FlashNextEngine::refill_borrowed(bool before_catchup, bool try_lent) {
    auto & led = S().ledger_;
    const size_t mtp_pending = before_catchup ? 0 : pending_mtp_reserve(f_.mtp_cache.get(), f_.cp->config.layers, f_.mtp_bank_bytes);
    if (led && tqllm::flashnext::should_defer_refill(before_catchup, mtp_pending, S().refill_wait_free_, tqllm::device_free_bytes())) return;
    if (!before_catchup && try_lent && banks_lent()) return_device_memory();  // safe, clamped, non-throwing refill for deferred vision/KV loans
    if (!led) return;
    S().refill_wait_free_ = 0;
    using pclk = std::chrono::steady_clock; const auto r0 = pclk::now();
    const size_t all = led->borrowed_total();
    if (led->state() == tqllm::BankLedger::State::Borrowed) led->buffers_released();
    // a lent layer whose bank was built during the prompt (its decode-path tail: the prompt cache's snapshot kTail before
    // the end) got it from the little memory free mid-prefill; the refill would only load experts into that small bank
    // (RTX 3090, 32K with --prompt-cache on: 11.6 GB of banks and 3.6 GB left free, 83 % hit vs 91 % without). It goes, so
    // the refill rebuilds it at its share of what is free now.
    // TQLLM_DEBUG=profile_req: the refill's phases (rebuild releases, pool trim, the refill itself, the final sync)
    static const bool phases = tqllm::debug_cstr("profile_req") != nullptr;
    auto lap = [&, t = r0](const char * what) mutable { if (phases) { const auto n = pclk::now();
        std::fprintf(stderr, "tqllm: refill %s %.0f ms\n", what, std::chrono::duration<double, std::milli>(n - t).count()); t = n; } };
    int rebuilt = 0;
    if (tqllm::flashnext::should_run_refill_rebuilds(before_catchup, mtp_pending))
        for (int l : refill_rebuilds(led->borrowed_layers(), [this](int l) { return f_.cache->bank_ready(l); })) {
            if (S().model_) {
                auto & fallback = S().model_->pf_refill;
                if (!fallback.count(l)) fallback.emplace(l, f_.cache->hot_resident_experts(l));
            }
            f_.cache->release_bank(l);
            ++rebuilt;
        }
    lap(rebuilt ? "rebuild releases" : "no rebuilds");
    // small cards: stop while the warm-up's keep (512 MB) is still free; a refill to the last megabyte left the first
    // decode step's bank upload 88 MiB (12 GB, 16K prompt in 2 x 10240): the rest come back as ordinary misses. With slot
    // tiers each refilled bank is sized to what is free (MixedExpertCache choose_cap keeps 256 MB).
    trim_default_mempool();
    lap("pool trim");
    const size_t sc_keep = tqllm::flashnext::bank_tier_keep_bytes(true, slots_.size() == 1 && f_.slots >= f_.cp->config.experts && !f_.drafter);
    const size_t keep_free = tqllm::prefill_add_sat(
        tqllm::refill_keep_free_bytes(f_.cp->run.small_card, sc_keep, before_catchup ? S().plan_catchup_bytes_ : 0),
        mtp_pending);
    if (all > 0 && !f_.drafter && !f_.cp->run.small_card && slots_.size() == 1 && f_.slots >= f_.cp->config.experts &&
        f_.cp->verify_head_bytes() > 0 && all < size_t(f_.cp->config.layers)) {
        const size_t held_layers = size_t(f_.cp->config.layers) - all;
        const size_t avg_bank = f_.cache->stats().device_bytes / std::max<size_t>(1, held_layers);
        const size_t need_full = tqllm::flashnext::bank_tier_keep_bytes(false, true) + all * avg_bank;
        const size_t fr = tqllm::device_free_bytes();
        const size_t vh = f_.cp->verify_head_bytes();
        if (fr < need_full && fr + vh >= need_full) {
            const size_t rel = f_.cp->release_verify_head();
            std::fprintf(stderr, "tqllm: released k3 verify head (%.0f MB) so borrowed banks refill full\n", rel / 1048576.0);
        }
    }
    if (all > 0 && f_.slots >= f_.cp->config.experts && f_.cp->gpu_embd_bytes() > 0) {
        const size_t need_full = tqllm::prefill_add_sat(keep_free, led->borrowed_bytes());
        if (tqllm::device_free_bytes() < need_full) {
            (void) release_gpu_embd_if_loaded("refilling borrowed expert banks full");
        }
    }
    if (S().borrowed_ && S().model_) S().borrowed_->tail = S().model_->pf_refill;
    const int done = led->refill(keep_free); cudaGetLastError();
    lap("banks");
    ck(cudaDeviceSynchronize());
    lap("sync");
    if (all) std::fprintf(stderr, "tqllm: refilled %d of %zu borrowed expert banks in %.0f ms\n", done, all, std::chrono::duration<double, std::milli>(pclk::now() - r0).count());
    // a multi-chunk prompt's catch-up rebuilt the MTP bank in the prefill's tight memory with part of the experts; the MTP
    // step graph needs all of them (fn_mtp.cpp), so with room left after the trunk's refill it is rebuilt whole (3090, 105K:
    // every draft and catch-up ran eager)
    if (auto * mc = f_.mtp_cache.get(); mc && f_.mtp_bank_bytes &&
        (all || !mc->bank_ready(f_.cp->config.layers) || mc->slots() < mc->experts())) {
        const int L = f_.cp->config.layers; std::vector<int> slot_of;
        const size_t need = (mc->bank_ready(L) && mc->slots() >= mc->experts()) ? (size_t(256) << 20) : (f_.mtp_bank_bytes + (size_t(256) << 20));
        if (tqllm::flashnext::rebuild_mtp_bank(mc->bank_ready(L), mc->full_bank(L, slot_of), mc->slots(), mc->experts(),
                                               tqllm::device_free_bytes(), need)) {
            mc->clear(); ++f_.cp->rt.bank_epoch;  // graphs holding the old bank's pointers are re-captured
            std::vector<int> ids(size_t(mc->experts()));
            for (size_t e = 0; e < ids.size(); ++e) ids[e] = int(e);
            (void) mc->prepare(L, ids); mc->wait_misses(); ck(cudaDeviceSynchronize());
            std::fprintf(stderr, "tqllm: MTP bank rebuilt with all %d experts after the prompt\n", mc->experts());
        }
    }
    if (all && done > 0) { S().refilled_ = true; ++f_.cp->rt.bank_epoch; }
    const bool mtp_still_pending = pending_mtp_reserve(f_.mtp_cache.get(), f_.cp->config.layers, f_.mtp_bank_bytes) > 0;
    if (tqllm::flashnext::keep_refill_ledger(before_catchup, !led->borrowed_layers().empty(), mtp_still_pending)) {
        if (!before_catchup && mtp_still_pending && done == 0) S().refill_wait_free_ = std::max<size_t>(1, tqllm::device_free_bytes());
        return;
    }
    if (S().model_) { S().model_->pf_refill.clear(); S().model_->pf_refill_tail.clear(); }
    S().borrowed_.reset();
    S().plan_catchup_bytes_ = 0;
    S().refill_wait_free_ = 0;
    led.reset();
}

void FlashNextEngine::arena_resize(size_t bytes) {
    if (f_.arena.base) {
        if (f_.arena.size == bytes) return;
        if (bytes < f_.arena.size && keep_prefill_buffers(f_.cp->run.unified_memory, tqllm::device_free_bytes())) return;  // GB10: the prefill size stays
        if (bytes < f_.arena.size && f_.arena.size <= (size_t(512) << 20) && !f_.cp->run.small_card && tqllm::device_free_bytes() >= (size_t(1) << 30)) return;
        ck(cudaDeviceSynchronize()); ck(cudaFree(f_.arena.base)); f_.arena.base = nullptr;
        f_.arena.size = f_.arena.used = 0;
    }
    ck(cudaMalloc(&f_.arena.base, bytes)); f_.arena.size = bytes; f_.arena.used = 0;
}

void FlashNextEngine::take_kept(SlotState & s, int which, int layer) {
    auto & m = *s.model_; const size_t L = m.rec.size();
    auto & st = which ? s.block_state_ : s.grid_state_; auto & cv = which ? s.block_conv_ : s.grid_conv_; auto & pl = which ? s.block_ple_ : s.grid_ple_;
    st.resize(L); cv.resize(L); pl.resize(L);
    auto copy = [](std::unique_ptr<Device<float>> & dst, const std::unique_ptr<Device<float>> & src) {
        if (!src) { dst.reset(); return; }
        if (!dst || dst->count != src->count) { PersistentAlloc keep; dst.reset(); dst = std::make_unique<Device<float>>(src->count); }
        ck(cudaMemcpyAsync(dst->p, src->p, src->count * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
    };
    for (size_t l = layer < 0 ? 0 : size_t(layer); l < (layer < 0 ? L : std::min(L, size_t(layer) + 1)); ++l) {
        copy(st[l], m.rec[l].state); copy(cv[l], m.rec[l].history); copy(pl[l], m.ple_past[l]);
    }
}

void FlashNextEngine::take_snapshot(SlotState & s) {
    auto & m = *s.model_; const size_t L = m.rec.size();
    if (s.stash_) {  // prefill_ahead: the restored snapshot stays as alt_ (fresh buffers below)
        s.alt_state_.swap(s.snap_state_); s.alt_conv_.swap(s.snap_conv_); s.alt_ple_.swap(s.snap_ple_);
        s.snap_state_.clear(); s.snap_conv_.clear(); s.snap_ple_.clear(); s.stash_ = false;
    }
    s.snap_state_.resize(L); s.snap_conv_.resize(L); s.snap_ple_.resize(L);
    auto copy = [](std::unique_ptr<Device<float>> & dst, const std::unique_ptr<Device<float>> & src) {
        if (!src) { dst.reset(); return; }
        if (!dst || dst->count != src->count) { PersistentAlloc keep; dst.reset(); dst = std::make_unique<Device<float>>(src->count); }
        ck(cudaMemcpyAsync(dst->p, src->p, src->count * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
    };
    for (size_t l = 0; l < L; ++l) { copy(s.snap_state_[l], m.rec[l].state); copy(s.snap_conv_[l], m.rec[l].history); copy(s.snap_ple_[l], m.ple_past[l]); }
}

bool FlashNextEngine::grow_kept(DecodeModel & m, size_t rows, bool lend, size_t mtp_rows) {
    const int old = m.kv_capacity, cap = std::max(old, int((rows + 1023) / 1024 * 1024)), mtp_old = kv_cap(m.mtp_att, old);
    const bool mtp_alloc = bool(m.mtp_att.k) || bool(m.mtp_att.v) || bool(m.mtp_att.qsa);
    const int mtp_req = mtp_rows > 0 ? std::min(cap, int((mtp_rows + 1023) / 1024 * 1024)) : cap;
    const int mtp_cap = mtp_alloc ? std::max(mtp_old, mtp_req) : mtp_req;
    const bool grow_trunk = cap > old, grow_mtp = mtp_cap > mtp_old;
    if (!grow_trunk && !grow_mtp) { if (!mtp_alloc) m.mtp_att.cap = mtp_cap; return true; }
    auto & cp = *f_.cp; const auto & c = cp.config;
    using clk = std::chrono::steady_clock; const auto t0 = clk::now();
    const auto & kvf = kv_fmt(&cp);
    const size_t k_row = kvf.key_bytes(1, cp.attention_kvheads, cp.attention_dim), v_row = kvf.value_bytes(1, cp.attention_kvheads, cp.attention_dim);
    bool vmm = !grow_trunk && m.mtp_att.k && m.mtp_att.k->vmm;
    if (grow_trunk) for (const auto & a : m.att) vmm = vmm || (a.k && a.k->vmm);
    // the BF16 copy of the first rows grows with a buffer that was shorter than it needs (grow_dense_kv)
    const int dense_from = std::max(2048, cp.run.qsa_from);  // as in attention_core
    const size_t dense_row = size_t(cp.attention_kvheads) * size_t(cp.attention_dim);
    size_t dense = 0;
    if (grow_trunk) for (const auto & a : m.att) if (a.dense_k) dense += size_t(std::max(0, tqllm::flashnext::dense_kv_caps(cap, dense_from).alloc_rows - a.dense_alloc_cap)) * dense_row * 2 * sizeof(__nv_bfloat16);
    // room: the larger state, plus one layer's new buffers while its old ones still live (a plain K/V buffer is copied);
    // what is short comes from the banks, as for a new sequence beside running ones (never below the verify floor)
    {
        auto one = f_.mem_shape; one.attention_layers = 1;
        const size_t grow = grow_trunk ? tqllm::flashnext::sequence_kv_bytes(f_.mem_shape, cap) - tqllm::flashnext::sequence_kv_bytes(f_.mem_shape, old)
                                       : tqllm::flashnext::sequence_kv_bytes(one, mtp_cap) - tqllm::flashnext::sequence_kv_bytes(one, mtp_old);
        const int lcap = grow_trunk ? cap : mtp_cap;
        const size_t layer = vmm ? size_t(lcap) / 4 * size_t(one.index_dim) * 4 * 2 : tqllm::flashnext::sequence_kv_bytes(one, lcap);
        const size_t need = grow + dense + layer + (size_t(256) << 20);
        ck(cudaDeviceSynchronize());
        trim_default_mempool();
        size_t fr = tqllm::device_free_bytes();
        if (fr < need && f_.cp->gpu_embd_bytes() > 0) {
            (void) release_gpu_embd_if_loaded("kept K/V growth");
            fr = tqllm::device_free_bytes();
        }
        if (fr < need && lend) {
            (void) banks().lend(need);
            std::fprintf(stderr, "tqllm: prompt cache: the kept K/V needs %zu MB more: %zu expert banks lent to the prompt\n", (need - fr) >> 20, banks().lent().size());
        } else if (fr < need) {
            const int floor = std::max(int(slots_.size()) * c.topk, tqllm::flashnext::verify_slot_min(f_.drafts, c.topk));
            const int n = banks().shrink(need - fr, floor, slots_.size() == 1);
            std::fprintf(stderr, "tqllm: prompt cache: the kept K/V needs %zu MB more: %d expert banks gave slots back\n", (need - fr) >> 20, n);
        }
    }
    static const bool req_log = tqllm::debug_cstr("profile_req") != nullptr;
    auto lap = [&, t = t0](const char * what) mutable { if (req_log) { ck(cudaDeviceSynchronize()); const auto n = clk::now();
        std::fprintf(stderr, "tqllm: grow_kept %s %.0f ms\n", what, std::chrono::duration<double, std::milli>(n - t).count()); t = n; } };
    lap("room");
    try {
        ck(cudaDeviceSynchronize());  // the QSA host mirrors' queued copies have landed
        const size_t kv_keep = size_t(fn_kv_host_keep(cp));
        auto grow = [&](AttentionState & a, size_t k_row, size_t v_row, int tcap) {
            const size_t dev_rows = kv_init_device_rows(cp, size_t(tcap), kv_keep);
            if (a.k && !a.k->grow(size_t(tcap) * k_row, size_t(a.len) * k_row, dev_rows * k_row)) return false;
            if (a.v && !a.v->grow(size_t(tcap) * v_row, size_t(a.len) * v_row, dev_rows * v_row)) return false;
            if (a.qsa) {  // the indexer keys in a larger indexer: the same cells, blocks and ring tail (import_cells)
                PersistentAlloc keep;
                auto q = std::make_unique<tqllm_cuda::QsaIndexer>(tcap, 4, 2048, 4, 128, std::min(cp.rotary, 128), cp.theta, float(cp.epsilon));
                q->keys().import_from(a.qsa->keys(), a.qsa->size(), nullptr);
                ck(cudaStreamSynchronize(nullptr)); a.qsa = std::move(q);
            }
            grow_dense_kv(a, tcap, dense_from, dense_row);
            a.cap = tcap;
            return true;
        };
        if (grow_trunk) for (auto & a : m.att) if (!grow(a, k_row, v_row, cap)) return false;
        const auto & mkf = attn_kv_fmt(cp, c.layers);  // the MTP block's rows stay BF16
        if (grow_mtp && !grow(m.mtp_att, mkf.key_bytes(1, cp.attention_kvheads, cp.attention_dim), mkf.value_bytes(1, cp.attention_kvheads, cp.attention_dim), mtp_cap)) return false;
        if (!grow_mtp && !mtp_alloc) m.mtp_att.cap = mtp_cap;
        lap("K/V + indexers");
    } catch (const std::exception & e) {
        std::fprintf(stderr, "tqllm: prompt cache: growing the kept K/V failed (%s)\n", e.what());
        cudaDeviceSynchronize(); cudaGetLastError();
        return false;
    }
    if (grow_trunk) { m.kv_capacity = cap; m.history.reserve(size_t(cap)); m.full_graphs.clear(); m.clear_accept_graphs(); }
    if (grow_mtp) { m.mtp_graphs.clear(); ++cp.rt.kv_epoch; }
    std::fprintf(stderr, "tqllm: prompt cache: kept K/V grown from %d to %d rows (MTP %d -> %d) in %.0f ms\n", old, cap, mtp_old, mtp_cap,
                 std::chrono::duration<double, std::milli>(clk::now() - t0).count());
    return true;
}

void FlashNextEngine::restore_snapshot(SlotState & s, int p) {
    auto & m = *s.model_;
    m.set_spec(false);
    auto back = [](std::unique_ptr<Device<float>> & dst, const std::unique_ptr<Device<float>> & src) {
        require(bool(dst) == bool(src) && (!src || dst->count == src->count), "prompt cache: snapshot does not match the sequence state");
        if (src) ck(cudaMemcpyAsync(dst->p, src->p, src->count * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
    };
    for (size_t l = 0; l < m.rec.size(); ++l) { back(m.rec[l].state, s.snap_state_[l]); back(m.rec[l].history, s.snap_conv_[l]); back(m.ple_past[l], s.snap_ple_[l]); }
    for (auto & a : m.att) if (a.k) a.len = p;  // QSA keys past len are cut at the next append
    if (m.mtp_att.k) m.mtp_att.len = p;          // MTP pairs (token i + 1, residual i) for i < p
    m.history.rollback(size_t(p));
    if (m.loop_on()) {
        if (m.think_tracker.stack_state.size() >= size_t(p)) {
            m.think_tracker.rollback(size_t(p));
        } else {
            m.think_tracker.reset();
            const auto & htoks = m.history.tokens();
            if (!htoks.empty()) {
                std::vector<uint8_t> d(htoks.size(), 1);
                m.think_tracker.eval(htoks.data(), int(htoks.size()), d.data(), true, true);
            }
        }
    }
    m.position = p;
}

void FlashNextEngine::pc_verify(const std::vector<int> & ids, int p) {
    auto & checkpoint = *f_.cp; ck(cudaDeviceSynchronize());
    auto ref = std::make_unique<DecodeModel>(checkpoint, *f_.fixtures, *f_.cache, size_t(S().model_->kv_capacity));  // one slot: the kept sequence's size, not the slot context
    ref->mtp_experts = f_.mtp_cache.get();
    for (int b = 0; b < p; b += 64) { if (g_arena) g_arena->used = 0; (void) ref->step(std::vector<int>(ids.begin() + b, ids.begin() + std::min(p, b + 64))); }
    ck(cudaDeviceSynchronize());
    auto & m = *S().model_;
    auto host = [](const float * d, size_t n) { std::vector<float> h(n); ck(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost)); return h; };
    auto host16 = [](const __nv_bfloat16 * d, size_t n) { std::vector<__nv_bfloat16> b(n); ck(cudaMemcpy(b.data(), d, n * 2, cudaMemcpyDeviceToHost));
                                                          std::vector<float> h(n); for (size_t i = 0; i < n; ++i) h[i] = __bfloat162float(b[i]); return h; };
    auto rel = [](const std::vector<float> & a, const std::vector<float> & b) { double d = 0, r = 0;
        for (size_t i = 0; i < a.size(); ++i) { d += double(a[i] - b[i]) * (a[i] - b[i]); r += double(b[i]) * b[i]; } return std::sqrt(d / std::max(r, 1e-30)); };
    double worst = 0; std::string where = "-";
    auto note = [&](const std::string & what, double e) { if (e > 2e-2) std::fprintf(stderr, "PCV %s rel %.3g\n", what.c_str(), e); if (e > worst) { worst = e; where = what; } };
    const size_t row = size_t(checkpoint.attention_kvheads) * checkpoint.attention_dim;
    for (size_t l = 0; l < m.rec.size(); ++l) {
        const std::string L = "layer " + std::to_string(l);
        auto & a = m.rec[l]; auto & b = ref->rec[l];
        if (a.state && b.state) note(L + " gdn state", rel(host(a.state->p, a.state->count), host(b.state->p, b.state->count)));
        if (a.history && b.history) note(L + " gdn conv", rel(host(a.history->p, a.history->count), host(b.history->p, b.history->count)));
        if (bool(a.state) != bool(b.state)) note(L + " gdn state presence", 1);
        if (m.ple_past[l] && ref->ple_past[l]) note(L + " ple past", rel(host(m.ple_past[l]->p, m.ple_past[l]->count), host(ref->ple_past[l]->p, ref->ple_past[l]->count)));
        if (l < m.att.size() && m.att[l].k && ref->att[l].k) {
            note(L + " k", rel(host16(m.att[l].k->p, size_t(p) * row), host16(ref->att[l].k->p, size_t(p) * row)));
            note(L + " v", rel(host16(m.att[l].v->p, size_t(p) * row), host16(ref->att[l].v->p, size_t(p) * row)));
            if (m.att[l].len != ref->att[l].len) note(L + " len " + std::to_string(m.att[l].len) + " vs " + std::to_string(ref->att[l].len), 1);
            if (m.att[l].qsa && ref->att[l].qsa && m.att[l].qsa->size() < ref->att[l].qsa->size()) note(L + " qsa size", 1);
        }
    }
    if (m.position != ref->position || m.history.size() != ref->history.size())
        note("position " + std::to_string(m.position) + " / " + std::to_string(ref->position) + ", history " + std::to_string(m.history.size()) + " / " + std::to_string(ref->history.size()), 1);
    std::fprintf(stderr, "PCV restored state at %d vs a fresh prefill: worst rel %.3g (%s)\n", p, worst, where.c_str());
    ref.reset(); bind();
}

void FlashNextEngine::set_prompt_images(const std::vector<PromptImage> & images) {
    S().img_pending_ = {};
    if (images.empty()) return;
    if (const char * error = vision_mode_error()) throw std::runtime_error(error);
    const auto & cp = *f_.cp;
    auto * split = cp.run.split.get();
    const bool input_rank = !split || split->rank() == 0;
    const bool share_rows = split && f_.drafts > 0;
    const size_t width = size_t(cp.config.hidden);
    SlotState::PendingImages pend;
    uint64_t transfer_bytes = 0;
    std::exception_ptr error;
    try {
        if (const char * message = vision_model_error()) throw std::runtime_error(message);
        const uint64_t limit = std::min<uint64_t>(slot_context(), std::numeric_limits<int>::max());
        uint64_t end = 0;
        size_t rows = 0;
        pend.spans.reserve(images.size());
        for (const auto & im : images) {
            require(im.nx > 0 && im.ny > 0 && (!input_rank || im.emb), "image embeddings missing");
            const uint64_t count = uint64_t(im.nx) * uint64_t(im.ny);
            require(im.at >= end && im.at + count <= limit, "image placeholders out of order or beyond the slot context");
            end = im.at + count;
            rows += size_t(count);
            pend.spans.push_back({im.at, uint32_t(count), im.nx, im.ny, im.key});
        }
        if (input_rank || share_rows) pend.emb.resize(rows * width);
        if (input_rank) {
            float * dst = pend.emb.data();
            for (size_t i = 0; i < images.size(); ++i) {
                const size_t n = size_t(pend.spans[i].count) * width;
                ck(cudaMemcpy(dst, images[i].emb, n * sizeof(float), cudaMemcpyDeviceToHost));
                dst += n;
            }
        }
        if (share_rows) transfer_bytes = pend.emb.size() * sizeof(float);
    } catch (...) {
        error = std::current_exception();
    }
    bool agreed_failure = false;
    agree_split_prefill_phase(split, error, agreed_failure, transfer_bytes);
    if (share_rows) {  // MTP pairs the trunk residuals with the next token's embedding on rank 1.
        try {
            if (input_rank) split->ctl_send(pend.emb.data(), transfer_bytes);
            else split->ctl_recv(pend.emb.data(), transfer_bytes);
        } catch (...) {
            split->shutdown();
            throw;
        }
    }
    S().img_pending_ = std::move(pend);
}

// Qwen3-VL positions (the reference: llama.cpp mtmd / Qwen4's processor): an image of nx x ny merged patches at RoPE position
// p takes (t, h, w) = (p, p + row, p + column) and advances the next token's position by max(nx, ny), so text after it sits
// at K/V position - rdelta. Every RoPE of this sequence (attention q / k, the QSA indexer's queries and pooled block keys at
// their first member, the MTP layer) reads the table built here (fn_set_rope_override).
void FlashNextEngine::attach_images(DecodeModel & m, SlotState::PendingImages & images, const std::vector<uint32_t> & prompt) {
    const auto & cp = *f_.cp; const int P = int(prompt.size());
    int end = 0;
    const std::vector<int> mpos = tqllm::flashnext::image_rope_positions(P, images.spans, &end);
    m.img_rows.clear();
    size_t rows = 0;
    for (const auto & im : images.spans) {
        for (uint32_t r = 0; r < im.count; ++r)
            require(!cp.config.ple.image || int(prompt[im.at + r]) == cp.config.ple.image, "image embeddings do not match the prompt's image placeholders");
        m.img_rows.push_back({int(im.at), int(im.count), rows});
        rows += im.count;
    }
    m.img_emb = std::move(images.emb);
    // the positions the shared tables cover for this sequence (DecodeModel's constructor)
    m.rope_mm_positions = tqllm::flashnext::mrope_table_positions(m.kv_capacity);
    PersistentAlloc keep;
    m.rope_mm = std::make_unique<Device<float2>>(size_t(m.rope_mm_positions) * size_t(cp.rotary / 2));
    m.full_graphs.clear();
    m.mtp_graphs.clear();
    {
        Device<int> dm(mpos.size()); dm.put(mpos);
        tqllm_cuda::fn_rope_table_mrope(m.rope_mm->p, m.rope_mm_positions, dm.p, P, P - end, cp.rotary, cp.theta, cp.msec[1], cp.msec[2], nullptr);
        ck(cudaStreamSynchronize(nullptr));
    }
    std::fprintf(stderr, "tqllm: image prompt: %zu image(s), %zu of %d prompt tokens, RoPE positions end at %d\n", images.spans.size(), rows, P, end);
}

bool FlashNextEngine::restore_mtp_bank() {
    auto * mc = f_.mtp_cache.get();
    if (!mc || !f_.mtp_bank_bytes) return false;
    const size_t spare = tqllm::flashnext::lent_refill_keep_bytes(
        f_.cp->run.small_card, slots_.size(), f_.slots, f_.cp->config.experts, bool(f_.drafter));
    return restore_mtp_bank_checked(*f_.cp, *mc, f_.cp->config.layers, f_.mtp_bank_bytes, spare);
}

bool FlashNextEngine::abort_prefill(tqllm::TpComm * agreed_split) {
    const auto lk = ep_lock();
    try {
        if (agreed_split) {
            if (const auto error = tqllm::clear_stale_cuda_error(); error != cudaSuccess) {
                agreed_split->shutdown();
                throw std::runtime_error(std::string("CUDA context lost (") + cudaGetErrorString(error) + "); restart tqserve");
            }
        } else {
            (void) cudaDeviceSynchronize(); (void) cudaGetLastError();
        }
        if (auto & m = S().model_) {
            // a host prep started for a chunk that never ran: its PLE history append comes off again (and the next read does
            // not take it for its own first chunk)
            if (m->prep_next_.valid()) { try { const size_t h0 = m->prep_next_.get().hist0; m->history.rollback(h0); } catch (...) {} }
            m->release_prefill(); m->pf_borrowed.clear(); m->prompt_emb.clear(); m->keep_embeddings = false;
        }
        arena_resize(f_.arena_decode);
        trim_default_mempool();
        // a multi-chunk prompt cleared the MTP bank for its room and only its catch-up rebuilds it: rebuilt here before the
        // refill takes the free memory, else every later request failed at "expert bank upload of 500 MiB for layer 40"
        restore_mtp_bank();
        refill_borrowed();
    } catch (const std::exception & e) {
        f_.cp->rt.trim_below = SIZE_MAX;
        std::fprintf(stderr, "tqllm: cleanup after a failed prefill: %s\n", e.what());
        return false;
    }
    f_.cp->rt.trim_below = SIZE_MAX;
    return true;
}

// A prefill that throws once admitted gives back what it took (abort_prefill: the borrowed banks, the prefill arena and
// buffers): without it the request's 500 left the banks lent and the next long prompt failed for memory (Qwen4-35B-A3B,
// 114K again after a failed one: out of memory in qwen4exp_qsa.cu). A request refused at admission (several sequences)
// took nothing and must not reset what the running requests share, so it is not cleaned up.
void FlashNextEngine::spec_begin(const std::vector<uint32_t> & prompt, uint32_t count, int drafts) {
    refused_ = false;
    S().req_drafts_ = drafts;
    const bool had_mk = S().mk_guard_.active();
    if (!had_mk) { S().mk_no_spec_ = false; S().mk_mtp_floor_ = 0; }
    auto * two_rank_single_slot = split_prefill_setup_peer(f_.cp->run.split.get(), slots_.size());
    bool agreed_failure = false;
    in_hand_ = 0;
    // One card, no other request running: a prompt whose plan does not fit (another program took GPU memory since the start,
    // the other slots keep state, #542) is cleaned up and planned once more on what is free, in smaller chunks.
    const auto runs = [&](const SlotState & sl) { return &sl != &S() && !sl.done_ && sl.model_; };
    const bool again = tqllm::plan_again_in_hand(int(std::count_if(slots_.begin(), slots_.end(), runs)), bool(f_.cp->run.split), bool(ep_helper()));
    const auto images = again ? S().img_pending_ : decltype(S().img_pending_){};
    const auto constraint = S().con_next_;
    try {
        try { spec_begin_impl(prompt, count, two_rank_single_slot, agreed_failure); }
        catch (const tqllm::PlanShort & e) {
            // Never fall back to a cold suffix-only retry when an MHSP page was injected:
            // spec_abort() would discard the hydrated prefix state and silently prefill only the suffix.
            if (had_mk) {
                throw std::runtime_error(tqllm::plan_short_message(e.need_bytes, e.free_bytes, slots_.size() == 1 ? f_.plan_budget + f_.mtp_bank_bytes : 0));
            }
            if (!again || refused_ || !abort_prefill(nullptr)) throw;
            spec_abort(cur_);  // cold: the prompt is read from its start
            std::fprintf(stderr, "tqllm: %s: planned again on what is free\n", e.what());
            S().img_pending_ = images; S().con_next_ = constraint; S().req_drafts_ = drafts; in_hand_ = e.free_bytes;
            try { spec_begin_impl(prompt, count, two_rank_single_slot, agreed_failure); }
            catch (const tqllm::PlanShort & s) {
                throw std::runtime_error(tqllm::plan_short_message(s.need_bytes, s.free_bytes, slots_.size() == 1 ? f_.plan_budget + f_.mtp_bank_bytes : 0));
            }
        }
    } catch (...) {
        // Outside an agreed failure the peer may already be waiting on another operation.
        if (two_rank_single_slot && !agreed_failure) two_rank_single_slot->shutdown();
        const bool cleaned = refused_ || abort_prefill(agreed_failure ? two_rank_single_slot : nullptr);
        if (two_rank_single_slot && agreed_failure) {
            if (cleaned) spec_abort(cur_);
            else two_rank_single_slot->shutdown();
        }
        refused_ = false;
        throw;
    }
}

void FlashNextEngine::spec_begin_impl(const std::vector<uint32_t> & prompt, uint32_t count, tqllm::TpComm * two_rank_single_slot, bool & agreed_failure) {
    struct Fp8PlanGuard { FnRuntime & rt; ~Fp8PlanGuard() { rt.fp8_planned = false; rt.fp8_plan = {}; } };
    const Fp8PlanGuard fp8_plan_guard{f_.cp->rt};
    if (auto * e = ep_helper()) e->request_begin();  // before the lock: rank 0's forwards already sent finish first
    const auto lk = ep_lock(); S().serving_ = true; S().last_used_ = ++use_clock_;
    auto images = std::exchange(S().img_pending_, {});
    const auto & cur_imgs = images.spans;
    auto * split = f_.cp->run.split.get();
    auto prepare = [&](const auto & phase) {
        prepare_split_prefill_phase(two_rank_single_slot, agreed_failure, phase);
    };
    auto & checkpoint = *f_.cp; const auto & c = checkpoint.config; const int mk_pos = prepare_mk_begin(!cur_imgs.empty()); const bool mk_active = mk_pos > 0; const size_t full_prompt_len = prompt.size() + size_t(mk_pos);
    // a thinking budget's phase 2 continues phase 1's own state (continuation_reuse), chat or not, cache on or off: it is
    // read as the last reply's state (live), and the slot's kept states (snapshot, grid) stay as phase 1 left them
    const int held = (!mk_active && cur_imgs.empty() && S().model_) ? tqllm::flashnext::continuation_reuse(continuation_, S().held_, S().held_seq_, prompt) : 0;
    if (continuation_ == 2) {
        size_t d = 0; while (d < S().held_seq_.size() && d < prompt.size() && int64_t(S().held_seq_[d]) == int64_t(prompt[d])) ++d;
        if (held) std::fprintf(stderr, "tqllm: thinking budget: the answer continues the thinking's state (%d of %zu prompt tokens held)\n", held, prompt.size());
        else std::fprintf(stderr, "tqllm: thinking budget: the answer reads its prompt again (held %d of %zu tokens, the prompt matches %zu)\n",
                          S().held_, S().held_seq_.size(), d);
    }
    S().held_seq_.clear(); S().held_ = 0;
    if (continuation_ == 1 && !mk_active && cur_imgs.empty()) S().held_seq_.assign(prompt.begin(), prompt.end());  // spec_finish adds the output
    const int held_snap = held ? S().snap_ : 0;  // phase 1's kept snapshot (prompt cache on), kept through phase 2
    // a chat prompt (turn chunks) resumes only at a kept message start, never from the last reply's own state (live_)
    const bool chat_prompt = !mk_active && turns() && turn_prompt(prompt, f_.cp->run.im_start);
    bool chat = !held && chat_prompt;
    // TQFN_KV_GROW_REPLY: the reply's rows past the first kReplyRows are mapped while it is written (grow_reply)
    const size_t reserve = tqllm::flashnext::reply_reserve_rows(count, tqllm::flashnext::kv_grow_reply_on() && cur_imgs.empty());
    const bool kv_host = kv_host_enabled(f_.cp.get());
    const size_t kv_keep = size_t(fn_kv_host_keep(*f_.cp)); const int kv_cards = tqllm::flashnext::kv_world(bool(f_.cp->run.split), f_.cp->run.small_card, f_.cp->run.ranges.size());
    const int mtp_drafts = mk_active ? (S().mk_no_spec_ ? 0 : S().req_drafts_) : f_.drafts;
    const bool need_mtp = tqllm::mhsp_prefill_uses_mtp(
        mk_active, f_.mtp_cache != nullptr, mtp_drafts, f_.cp->run.self_spec,
        bool(f_.cp->run.split), slots_.size());
    auto host_ram = [&](size_t rows, bool new_state) {  // this request's, on `rows` rows of state
        const uint64_t ring_left = 2 * (f_.tier_ring_half - std::min<uint64_t>(f_.tier_ring_half, DecodeModel::stage().ring_half_bytes()));
        const bool host_pages = kv_host && tqllm::flashnext::kv_vmm_pages(
            tqllm::has_mma_m16n8(), std::max(rows, size_t(f_.kv_capacity_full)), kv_keep, 1, f_.cp->run.parallel && caching());
        const uint64_t bf16 = 4 * uint64_t(f_.cp->attention_kvheads) * uint64_t(f_.cp->attention_dim);
        const auto row = tqllm::flashnext::request_host_rows(f_.cp->count_attention_slots(true), f_.mem_shape.kv_pos_bytes ? f_.mem_shape.kv_pos_bytes : bf16,
            need_mtp && f_.cp->run.head_here(), bf16, uint64_t(f_.cp->config.index_dim) * sizeof(float));
        return tqllm::flashnext::request_host_ram(prompt.size(), count, rows, new_state, f_.tier_rows_per_token, f_.tier_kv_per_token,
            kv_host ? kv_keep : 0, host_pages ? row.kv : 0, row.index, ring_left);
    };
    // the tier notes a refused buffer under this request, also before fit_tier or without it (a resumed conversation)
    if (f_.tier) f_.tier_need = host_ram(std::min(size_t(slot_context()), prompt.size() + reserve + 16), true).keep;
    int P0 = 0;  // prompt positions [0, P0) come from this slot's last request
    bool verify_prefix = false;
    prepare([&] {
        require(!prompt.empty() && full_prompt_len + count + 16 <= slot_context(), "prompt plus max_tokens exceeds the slot context"); if (mk_active) { P0 = mk_pos; return; }
        if (sharing() && !held) park_swap(prompt, cur_imgs, count);  // phase 2: the slot holds its own state
        P0 = held ? held : !caching() ? 0 : chat ? (S().model_ ? reusable_prefix(S().seq_, S().imgs_, S().snap_, prompt, cur_imgs) : 0) : reuse(S(), prompt, cur_imgs);
        // the state before an idle prefill (prefill_ahead), or at the last block or grid boundary
        if (chat && S().model_ && !P0 && (P0 = reusable_prefix(S().alt_seq_, S().alt_imgs_, S().alt_snap_, prompt, cur_imgs))) S().swap_alt();
        if (chat && S().model_ && !P0 && (P0 = reusable_prefix(S().block_seq_, S().block_imgs_, S().block_snap_, prompt, cur_imgs))) { S().swap_block(); S().drop_block(); }
        if (chat && S().model_ && !P0 && (P0 = reusable_prefix(S().grid_seq_, S().grid_imgs_, S().grid_snap_, prompt, cur_imgs))) { S().swap_grid(); S().drop_grid(); }
        if (!S().stash_) S().drop_alt();
        if (P0 && S().model_) {  // quantized K/V: a prefix below the indexer budget needs its BF16 rows (kept_prefix_lacks_dense)
            const int dense_until = std::max(2048, f_.cp->run.qsa_from) + 64;
            const auto & kvf = attn_kv_fmt(*f_.cp, 0);
            const bool quant = tqllm::flashnext::fn_require_kv_kinds(kvf).quant;
            bool has_dense = true;
            for (int sl = 0; sl < S().model_->state_slots(); ++sl) {
                const auto & a = S().model_->att[size_t(sl)];
                if (a.k && (!a.dense_k || !a.dense_v || a.dense_read_cap < P0)) has_dense = false;
            }
            if (tqllm::flashnext::kept_prefix_lacks_dense(P0, dense_until, quant, has_dense)) {
                std::fprintf(stderr, "tqllm: prompt cache: the kept %d tokens have no BF16 attention rows (quantized K/V): the prompt is read again\n", P0);
                P0 = 0;
            }
        }
        verify_prefix = P0 && tqllm::debug_on("pc_verify");
    });
    if (two_rank_single_slot) {
        const SplitKeptPrefix mine{P0, (held && P0 == held) || (!chat && P0 && P0 == S().live_), P0 ? S().snap_rows_ : 0,
                                   caching() ? (chat ? 2 : 1) : 0, verify_prefix};
        SplitKeptPrefix ranks[2];
        two_rank_single_slot->ctl_all_gather(&mine, ranks, sizeof mine);
        if (ranks[0].cache_mode != ranks[1].cache_mode) {
            agreed_failure = true;
            throw std::runtime_error("--split layer: ranks disagree on prompt cache configuration");
        }
        if (!split_kept_matches(ranks[0], ranks[1])) {
            std::fprintf(stderr, "tqllm: prompt cache: layer ranks disagree on the kept state; the prompt is read afresh\n");
            P0 = 0;
            S().model_.reset();
            S().snap_state_.clear(); S().snap_conv_.clear(); S().snap_ple_.clear();
        }
        verify_prefix = ranks[0].verify || ranks[1].verify;
    }
    // a kept sequence has the capacity of the request that built it (cached_sequence_rows / multi_sequence_rows): a request
    // it does not hold grows it (kept_sequence_rows); only when the memory cannot hold that is the prompt read afresh
    const bool grow_prefix = P0 && !kept_sequence_fits(full_prompt_len, reserve, size_t(S().model_->kv_capacity));
    if (P0 && (two_rank_single_slot || grow_prefix)) {
        int ok = 1;
        prepare([&] {
            if (!grow_prefix) return;
            const size_t rows = kept_sequence_rows(full_prompt_len, reserve, size_t(S().model_->kv_capacity), size_t(slot_context()));
            // one sequence and a long new part: its plan borrows banks, so the growth takes whole banks lent to it
            const bool lend = split && f_.cp->run.head_only && full_prompt_len >= size_t(P0) + 4096;
            const size_t mtp_rows = mk_active && rows ? size_t(tqllm::mhsp_mtp_capacity_rows(true, prompt.size(), reserve, mtp_drafts, int((rows + 1023) / 1024 * 1024))) : 0u;
            ok = rows && grow_kept(*S().model_, rows, lend, mtp_rows);
        });
        if (two_rank_single_slot) {
            int ranks[2] = {};
            two_rank_single_slot->ctl_all_gather(&ok, ranks, sizeof ok);
            ok = ranks[0] && ranks[1];
        } else if (split) DecodeModel::split_min(*split, &ok);
        if (!ok) { if (mk_active) throw std::runtime_error("mongrel_kv_invalid: insufficient VRAM to grow hydrated MHSP KV capacity"); std::fprintf(stderr, "tqllm: prompt cache: the kept K/V cannot grow to this request: the prompt is read afresh\n"); P0 = 0; }
    }
    reused_ = mk_active ? 0 : P0;
    size_t seq_rows = (f_.cp->run.kv_unified && slots_.size() > 1)
                          ? (P0 ? size_t(S().model_->kv_capacity)
                                : std::min<size_t>(size_t(slot_context()), ((full_prompt_len + reserve + 64) + 511) / 512 * 512))
                          : slots_.size() > 1 ? tqllm::flashnext::multi_sequence_rows(caching(), full_prompt_len, reserve, size_t(slot_context()))
                          : P0 ? size_t(S().model_->kv_capacity)
                          : caching() ? cached_sequence_rows(full_prompt_len, reserve, size_t(slot_context())) : full_prompt_len + reserve + 16;
    if (!P0 && slots_.size() == 1 && !caching() && f_.kv_capacity_full && f_.kv_capacity_full <= 32768 && !f_.cp->run.small_card)
        seq_rows = std::max(seq_rows, std::min<size_t>(size_t(f_.kv_capacity_full), 16384));
    const bool cont = held && P0 == held;  // phase 2 continues phase 1 (else it fell back to a cold read)
    if (held && !cont) chat = chat_prompt;
    const bool live = mk_active || cont || (!chat && P0 && P0 == S().live_);  // the last reply's own state: no restore
    // the kept states this request cannot read go before the plan reads the free memory (#241: a new conversation left the
    // last one's snapshot on the device, uncounted, and a 119K prompt on a 16 GB card was refused 37-71 MB short)
    {   const auto drop = tqllm::flashnext::kept_states_unread(P0, S().grid_snap_, S().block_snap_);
        const size_t kept = drop.snapshot ? SlotState::kept_bytes(S().snap_state_) + SlotState::kept_bytes(S().snap_conv_) + SlotState::kept_bytes(S().snap_ple_) : 0;
        if (kept && tqllm::debug_on("mem"))
            std::fprintf(stderr, "LEDGER kept snapshot dropped: %.0f MB (a new conversation does not read it)\n", kept / 1048576.0);
        if (drop.snapshot) S().drop_snapshot();
        if (drop.grid) S().drop_grid();  // the K/V below the grid state is read again
        if (drop.block) S().drop_block();
    }
    S().snap_ = S().live_ = 0;  // set again once this prefill has completed
    auto regrow_keep = [&](size_t rows_for_state) {
        const size_t base = f_.cp->run.small_card
            ? tqllm::flashnext::bank_tier_keep_bytes(true, slots_.size() == 1 && f_.slots >= f_.cp->config.experts && !f_.drafter)
            : (size_t(768) << 20);
        const size_t state_rows = kv_host ? std::min(rows_for_state, 2 * kv_keep) : rows_for_state;
        return regrow_keep_bytes(base, f_.state_full, f_.state_tokens, state_rows);
    };
    auto regrow_skip = [&] {
        return banks_ ? banks_->lent_layers() : std::vector<int>{};
    };
    // dropping the kept state gives its own memory back: counted as free here
    const bool oversized_reuse = f_.cache && S().model_ && size_t(S().model_->kv_capacity) > seq_rows &&
                                 f_.cache->needs_regrow(regrow_keep(seq_rows), regrow_skip(), S().model_->kv_device_bytes());
    const bool reuse_model = !P0 && S().model_ && seq_rows <= size_t(S().model_->kv_capacity) &&
                             size_t(S().model_->kv_capacity) <= std::max<size_t>(seq_rows, slots_.size() > 1 ? size_t(4096) : size_t(16384)) &&
                             !S().model_->any_host_kv() && (slots_.size() == 1 || f_.cp->run.kv_unified) && !oversized_reuse;
    if (reuse_model) seq_rows = size_t(S().model_->kv_capacity);
    if (!P0) { if (!reuse_model) S().model_.reset(); if (caching()) S().conv_ = ++conv_clock_; }  // a new conversation in this slot
    S().prompt_res_.reset();
    // banks a long prompt left below their slot target grow back once its state is gone, unless this request's own state
    // needs the room (regrowing then would throw the banks' experts away and rebuild them at the same smaller size)
    // with TQFN_KV_HOST the K/V older than the kept window lives in host memory after the prompt, so only the window's
    // state keeps device room (a long prefill borrows banks for the rest and gives them back)
    // what the last request's decode left that this request's plan does not count: the host K/V gathers (device row caches
    // a long prompt's kv_to_host made, ~0.9 GB after 128K; kv_to_host makes them again before a refill, and a prefill or
    // decode step that reads host K/V makes one on demand), the rows they shared (a prefill slice regrows them) and the
    // FP8 activation rows the last request's long steps grew. The plan's room is fixed at start-up with none of them.
    // gathers = false (a resumed conversation): its prefill reads the kept host K/V through them, and the plan counts the
    // gathers only when none exist; the FP8 rows and the pool's cached blocks still go
    auto release_decode_buffers = [&](bool gathers) {
        ck(cudaDeviceSynchronize());
        const bool keep_pf = tqllm::flashnext::keep_prefill_buffers(f_.cp->run.unified_memory, tqllm::device_free_bytes());
        if (const size_t fr = f_.cp->release_fp8_if_needed(keep_pf)) {
            ++f_.cp->rt.kv_epoch;
            if (tqllm::debug_on("mem")) std::fprintf(stderr, "tqllm: FP8 buffers released: %.0f MB\n", fr / 1048576.0);
        }
        ck(tqllm::trim_device_pool());
        if (!gathers) return;
        if (release_host_gathers()) {  // clears epochs + frees shared rows (#241); kept graphs hold freed addresses
            ++f_.cp->rt.bank_epoch; ++f_.cp->rt.kv_epoch;
            if (tqllm::debug_on("mem")) std::fprintf(stderr, "tqllm: host K/V gather rows released\n");
        }
    };
    // the expert tier in RAM makes room for this request's host buffers; false: they do not fit even so. The device is synced
    // here: no copy reads a chunk that goes. Requests only detach chunks; elastic chunks attach while idle.
    auto fit_host_ram = [&](bool alone) {
        if (!f_.tier || !f_.tier->chunks()) return true;
        const auto ram = host_ram(seq_rows, !reuse_model);
        ck(cudaDeviceSynchronize());
        // a prompt that does not fit even with every chunk given back leaves the running requests' experts where they are
        const uint64_t most = alone ? 0 : tqllm::flashnext::most_host_ram(ram, uint64_t(f_.tier->attached_chunks(f_.tier_fixed)) * f_.tier->chunk_bytes(),
            [&] { return f_.host_available(); }, [] { tqllm::reclaim_host_caches(); });
        const uint64_t available = alone || ram.fits(most) ? f_.fit_tier(ram.keep, false) : most;
        if (alone || ram.fits(available)) return true;
        std::fprintf(stderr, "tqllm: this request takes %.0f MB of host RAM at its start and %.0f MB must stay free; %.0f MB are available beside the running requests\n",
                     ram.start / 1048576.0, tqllm::kHostRamKeep / 1048576.0, available / 1048576.0);
        return false;
    };
    auto regrow_banks = [&] {
        const bool need_head = !f_.drafter && f_.cp->run.head_here() && !f_.cp->run.small_card &&
                               f_.slots >= f_.cp->config.experts && f_.cp->verify_head_bytes() == 0 &&
                               !(f_.cp->run.split && slots_.size() > 1);  // there the ranks agreed on the copy at load
        const bool need_embd = gpu_embd_released_ && f_.slots >= f_.cp->config.experts && f_.cp->gpu_embd_bytes() == 0;
        const bool any_gather = std::any_of(host_gathers().begin(), host_gathers().end(), [](const auto & g) { return bool(g); });
        // a short prompt on the kept buffers (under the 256 tokens that count as a long prompt below) needs none of this memory;
        // its decode would make the same gathers again and, with them, capture every graph again (#441)
        const bool keep_buffers = reuse_model && prompt.size() < 256;
        const size_t rk = regrow_keep(seq_rows);
        const std::vector<int> skip = regrow_skip();
        const bool banks_need_regrow = f_.cache->needs_regrow(rk, skip, SIZE_MAX);
        // asked before release_decode_buffers: what that gives back (pool blocks, FP8 rows, gathers) is not known yet, so only
        // the plan and the budget decide here, and regrow checks the memory afterwards
        if (tqllm::flashnext::start_keeps_memory(banks_need_regrow, any_gather && !keep_buffers, need_head || need_embd,
                                                 [&] { return f_.tier_settled(host_ram(seq_rows, !reuse_model).keep); })) return;
        // what the last request's state left goes first, so regrow reads the device's real free memory
        release_decode_buffers(!keep_buffers);
        (void) fit_host_ram(true);  // a long prompt's host buffers take the elastic chunks' RAM; decode gives it back
        if ((banks_need_regrow || need_embd) && mk_gpu_cache_bytes() > 0u && tqllm::device_free_bytes() < rk)
            (void) reclaim_mk_gpu_cache(rk - tqllm::device_free_bytes());
        ck(tqllm::trim_device_pool());
        const auto g0 = std::chrono::steady_clock::now();
        const int grown = banks().regrow(rk);
        if (need_embd && !f_.cache->needs_regrow(rk, skip)) {
            f_.cp->prepare_gpu_embd(rk);
            if (f_.cp->gpu_embd_bytes() > 0) {
                gpu_embd_released_ = false;
                ++f_.cp->rt.bank_epoch;
                if (f_.drafter) f_.drafter->invalidate_graphs();
            }
        }
        if (need_head && !f_.cache->needs_regrow(rk, skip) && tqllm::device_free_bytes() > (size_t(1024) << 20)) {
            f_.cp->prepare_verify_head(rk);
            if (f_.cp->verify_head_bytes() > 0) ++f_.cp->rt.bank_epoch;
        }
        if (grown && tqllm::debug_on("mem"))
            std::fprintf(stderr, "tqllm: %d expert banks grew back to their target in %.0f ms\n", grown,
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g0).count());
    };
    if (slots_.size() > 1) {
        // several sequences: the request's K/V (prompt + max_tokens) and what the running requests will still grow into
        // must fit beside the reserve; if not, the largest banks give slots back now, between steps (never below np x
        // topk, the batching floor), instead of a running request failing for memory later (3090 np 12 x 8K, 11-05)
        // a new sequence allocates seq_rows (with the prompt cache more than prompt + max_tokens; 3090 np 4 11-18: counting
        // only prompt + max_tokens admitted requests whose K/V then failed to map, HTTP 500)
        const size_t own = S().model_ ? std::min(prompt.size() + count + 16, size_t(slot_context())) : seq_rows;
        const size_t own_have = (S().model_ && !S().model_->any_host_kv())
            ? (S().model_->any_vmm_kv() ? size_t(std::max(0, S().model_->position)) : size_t(S().model_->kv_capacity))
            : 0;
        size_t grow = 0;
        for (const auto & sl : slots_) {
            if (&sl == &S() || sl.done_ || !sl.model_) continue;
            const size_t total = sl.plen_ + size_t(sl.generate_) + 16, at = size_t(std::max(0, sl.model_->position));
            if (total > at) grow += tqllm::flashnext::sequence_kv_bytes(f_.mem_shape, int(total)) - tqllm::flashnext::sequence_kv_bytes(f_.mem_shape, int(at));
        }
        if (f_.cp->run.kv_unified) {
            size_t live_rows = 0; int running_others = 0;
            for (const auto & sl : slots_)
                if (&sl != &S() && !sl.done_ && sl.model_) {
                    ++running_others;
                    live_rows += size_t(sl.model_->position) + size_t(std::max(0, sl.generate_ - int(sl.out_.size()))) + 16;
                }
            if (tqllm::flashnext::unified_kv_budget_exceeded(running_others, live_rows, own, size_t(slot_context()))) {
                refused_ = true;
                throw std::runtime_error("out of memory: shared KV budget busy beside running requests; waiting for one to finish");
            }
        }
        // a slot that starts a new sequence allocates its PLE histories / GDN state on the first forward (11-09)
        const bool has_model = bool(S().model_);
        { ck(cudaDeviceSynchronize()); ck(tqllm::trim_device_pool()); }
        size_t fr = tqllm::device_free_bytes();
        // finished conversations kept by the prompt cache still hold their K/V on the device: short of memory, those pages go
        // to host memory (or idle cached slots park/release, oldest first) before expert banks give slots back
        auto short_now = [&](size_t free_b) {
            return tqllm::flashnext::request_shrink_bytes(f_.mem_shape, f_.mem_run, own, free_b > grow ? free_b - grow : 0, f_.seq_fixed, has_model, own_have);
        };
        const bool reclaim_before_shrink = tqllm::flashnext::reclaim_idle_before_bank_shrink(f_.cp->run.small_card, f_.slots, c.experts);
        if (const size_t mk_need = short_now(fr); mk_need > 0u && mk_gpu_cache_bytes() > 0u) {
            (void) reclaim_mk_gpu_cache(mk_need); fr = tqllm::device_free_bytes();
        }
        if (short_now(fr)) {
            size_t moved = 0;
            for (auto & sl : slots_)
                if (&sl != &S() && sl.done_ && sl.model_) moved += sl.model_->kv_to_host(tqllm::flashnext::kKeptKvKeepRows);
            if (moved) {
                ++f_.cp->rt.kv_epoch;
                { ck(cudaDeviceSynchronize()); ck(tqllm::trim_device_pool()); }
                fr = tqllm::device_free_bytes();
                std::fprintf(stderr, "tqllm: a request needs more K/V: %.0f MB of kept conversations' old positions moved to host memory\n", moved / 1048576.0);
            }
            if (!f_.cp->run.split && reclaim_before_shrink && short_now(fr) > 0)
                fr = reclaim_idle_cached_slots(fr, short_now);
        }
        bool alone = !P0;  // no other sequence runs: regrow_banks follows and its rule decides what stays free
        for (const auto & sl : slots_) alone = alone && (&sl == &S() || sl.done_ || !sl.model_);
        bool others = false;
        for (const auto & sl : slots_) others = others || (&sl != &S() && !sl.done_ && sl.model_);
        auto do_shrink = [&](size_t want) {
            const int n = banks().shrink(want, int(slots_.size()) * c.topk);
            std::fprintf(stderr, "tqllm: a request needs %zu MB more for its K/V: %d expert banks gave slots back\n", want >> 20, n);
            return n;
        };
        auto read_free = [&] {
            ck(cudaDeviceSynchronize());
            ck(tqllm::trim_device_pool());
            return tqllm::device_free_bytes();
        };
        bool fits = true;
        if (alone) {
            size_t give = short_now(fr);
            if (give) {
                // the same amount as regrow keeps, counted after the last decode's buffers went: with the larger one the banks gave
                // ~1 GB back and grew it again in the same request, 0.5 s before each short prompt (3090, np 4)
                release_decode_buffers(true);
                fr = tqllm::device_free_bytes();
                const size_t rem_rows = has_model ? (own > own_have ? own - own_have : 0) : seq_rows;
                const size_t keep = regrow_keep(rem_rows), copies = caching() ? tqllm::flashnext::kKeptStateCopies * f_.seq_fixed : 0;
                const auto want = [&] { return tqllm::flashnext::lone_request_shrink_bytes(fr, keep, copies, reclaim_before_shrink && !kv_host, short_now); };
                give = want();
                if (give && f_.cp->gpu_embd_bytes() > 0) {  // the word table goes before any expert slot
                    (void) release_gpu_embd_if_loaded("request K/V room before shrinking expert banks");
                    fr = read_free();
                    give = want();
                }
            }
            if (give) (void) do_shrink(give);
        } else {
            if (short_now(fr) > 0 && f_.cp->gpu_embd_bytes() > 0) {
                (void) release_gpu_embd_if_loaded("request K/V room before shrinking expert banks");
                fr = read_free();
            }
            const size_t pad = tqllm::flashnext::request_shrink_pad_bytes(c.layers);
            const bool shrunk_ok = tqllm::flashnext::shrink_banks_to_fit(fr, others, pad, short_now, do_shrink, read_free);
            fits = !others || shrunk_ok;
        }
        // Small/partial-bank cards shrink banks down to their floor first; if banks hit floor and still fall short,
        // park/release idle cached slots next before rejecting at admission.
        if (!f_.cp->run.split && !reclaim_before_shrink) {
            fr = read_free();
            if (short_now(fr) > 0) {
                fr = reclaim_idle_cached_slots(fr, short_now);
                fits = !others || short_now(fr) == 0;
            }
        }
        // still short after the banks gave what they could (small cards: 12 / 16 GB, np 4, 11-08: the step then failed for
        // memory and every running request answered HTTP 500): refuse it now, before any of its state exists, so the server
        // queues it until a running request finishes ("out of memory" -> tqserve's admission requeue, admission.hpp)
        // --split layer: each rank checks its own card's memory; admitted on one and refused on another, the ranks ran
        // different sets of requests ("the ranks diverged", np 8, 11-30): admitted only where every rank has room
        const bool ram_fits = !fits || !others || P0 || fit_host_ram(false);
        std::vector<int> per_rank{fits && ram_fits ? 1 : 0};
        if (f_.cp->run.split) { int ok = per_rank[0]; DecodeModel::split_min(*f_.cp->run.split, &ok); per_rank.push_back(ok); }
        if (!tqllm::flashnext::split_admit(per_rank)) {
            refused_ = true;  // nothing taken yet: spec_begin does not clean up
            throw std::runtime_error(ram_fits ? "out of memory: this request's K/V does not fit beside the running requests; it waits for one to finish"
                                              : "out of memory: not enough host RAM for this prompt beside the running requests; it waits for one to finish");
        }
    }
    std::vector<int> ids, starts; bool noted_change = false;
    prepare([&] {
        if (slots_.size() == 1 && f_.kv_capacity_full) {  // one sequence: size attention state (and free oversized QSA scratch) before regrow
            const int need = reuse_model ? S().model_->kv_capacity : int(std::min<size_t>(size_t(f_.kv_capacity_full), (seq_rows + 1023) / 1024 * 1024));
            if (need != f_.cp->rt.kv_capacity) { if (f_.cp->rt.qsa_batch) { ck(cudaDeviceSynchronize()); f_.cp->rt.qsa_batch.reset(); } f_.cp->rt.kv_capacity = need; }
        }
        const bool other_active = std::any_of(slots_.begin(), slots_.end(), [&](const auto & sl) {
            return &sl != &S() && !sl.done_ && sl.model_;
        });
        if (!P0 && (slots_.size() == 1 || (!other_active && f_.cache && (f_.cache->needs_regrow(regrow_keep(seq_rows), regrow_skip(), SIZE_MAX) || gpu_embd_released_)))) regrow_banks();
        else if (!P0 && !other_active) (void) fit_host_ram(true);  // the banks are as they should be, the tier may not be
        // a resumed conversation keeps its banks and gathers as they are; what its last decode grew goes, so the plan
        // reads the free memory it will have (#241 round 3)
        else if (tqllm::flashnext::start_releases_decode_buffers(P0, slots_.size())) {
            const size_t before = tqllm::device_free_bytes();
            release_decode_buffers(false);
            if (tqllm::debug_on("mem"))
                std::fprintf(stderr, "LEDGER resumed request start: last decode's buffers released, %+.0f MB free\n",
                             (double(tqllm::device_free_bytes()) - double(before)) / 1048576.0);
        }
        // only once admitted: a refused request must not reset what running requests share
        f_.cp->rt.trim_below = SIZE_MAX;
        const bool any_hkv = std::any_of(slots_.begin(), slots_.end(), [](const auto & sl) { return sl.model_ && sl.model_->any_host_kv(); });
        const bool has_gather = std::any_of(host_gathers().begin(), host_gathers().end(), [](const auto & g) { return bool(g); });
        if (P0 || any_hkv || has_gather) ++f_.cp->rt.kv_epoch;
        if (g_arena) g_arena->used = 0;
        // Hand the pool's cached blocks back to plain cudaMalloc users (banks, staging and attention).
        if (const cudaError_t e = tqllm::clear_stale_cuda_error(); e != cudaSuccess)
            throw std::runtime_error(std::string("CUDA context lost by an earlier request (") + cudaGetErrorString(e) + "); restart tqserve");
        if (prompt.size() >= 256 || !reuse_model) ck(tqllm::trim_device_pool());
        // GB10: decode and the slots' states may have grown since the previous request kept these buffers.
        if (f_.cp->run.unified_memory && !keep_prefill_buffers(true, tqllm::device_free_bytes())) {
            auto & st = DecodeModel::stage();
            if (f_.cp->rt.dhc.base || f_.cp->fp8_device_bytes() > 0 || st.half[0] || st.half[1] || f_.arena.size > f_.arena_decode) {
                ck(cudaDeviceSynchronize()); f_.cp->rt.dhc.release(); if (f_.cp->release_fp8_all() > 0) ++f_.cp->rt.kv_epoch;
                for (auto & hp : st.half) if (hp) { ck(cudaFree(hp)); hp = nullptr; } st.half_bytes = 0; st.K = 0; st.wave[0] = st.wave[1] = {};
                f_.cp->rt.qsa_batch.reset(); tqllm_cuda::fn_gdn_release_workspaces();
                arena_resize(f_.arena_decode);
                trim_default_mempool();
                ck(tqllm::trim_device_pool());
            }
        }
        if (tqllm::debug_on("mem")) { std::fprintf(stderr, "LEDGER request of %zu prompt tokens\n", prompt.size()); ledger("request start"); }
        if (live) S().model_->set_spec(false);
        else if (P0) restore_snapshot(S(), P0);  // snap_ is already cleared
        else if (reuse_model) S().model_->reset_for_request();
        else {
            if (slots_.size() == 1 && f_.cp->gpu_embd_bytes() > 0 && tqllm::device_free_bytes() < regrow_keep(seq_rows)) {
                if (mk_gpu_cache_bytes() > 0u) {
                    (void) reclaim_mk_gpu_cache(regrow_keep(seq_rows) - tqllm::device_free_bytes());
                }
                if (tqllm::device_free_bytes() < regrow_keep(seq_rows)) {
                    (void) release_gpu_embd_if_loaded("sequence K/V room");
                }
            }
            S().model_ = std::make_unique<DecodeModel>(checkpoint, *f_.fixtures, *f_.cache, seq_rows);
        }
        S().model_->mtp_experts = f_.mtp_cache.get();
        if (mk_active) bound_mk_mtp_cap(prompt.size(), reserve, mtp_drafts);
        bind();
        if (!cur_imgs.empty()) attach_images(*S().model_, images, prompt);
        else {
            const bool had_rope = bool(S().model_->rope_mm);
            S().model_->img_rows.clear(); S().model_->img_emb.clear(); S().model_->rope_mm.reset(); S().model_->rope_mm_positions = 0;
            if (had_rope) { S().model_->full_graphs.clear(); S().model_->mtp_graphs.clear(); }
        }
        assign_mk_ids(prompt, ids);
        if (chat) starts = turn_starts(ids, f_.cp->run.im_start);
        if (P0 && !mk_active) std::fprintf(stderr, "tqllm: prompt cache: %d of %zu prompt tokens reused\n", P0, prompt.size());
        if (caching() && !mk_active) {
            const bool exact_turn = chat && !f_.cp->run.turn_fast;
            noted_change = tqllm::note_prompt_change(S().seq_, prompt, size_t(P0), tqllm::debug_on("reuse"),
                tqllm::turn_fast_hint(exact_turn, exact_turn ? turn_unread_splits(starts, P0) : 0, prompt.size() - size_t(P0)));
        }
    });
    const DecodeModel::RopeScope rope_scope(S().model_.get());  // an image prompt's M-RoPE positions for the prefill below
    // This diagnostic runs trunk forwards on both ranks; its exceptions cannot take a setup vote.
    if (P0 && verify_prefix) pc_verify(ids, P0);
    // TQLLM_DEBUG=profile_req:N: cudaProfilerStart at the N-th request's prefill, stop after it (nsys --capture-range=cudaProfilerApi)
    static const int prof_req = tqllm::debug_cstr("profile_req") ? std::atoi(tqllm::debug_cstr("profile_req")) : 0; static int req_no = 0;
    // TQLLM_DEBUG=profile_decode:1: the capture covers that request's decode instead of its prefill
    static const bool prof_decode = tqllm::debug_cstr("profile_decode") && std::atoi(tqllm::debug_cstr("profile_decode")) != 0;
    const bool profiling = prof_req > 0 && ++req_no == prof_req && !prof_decode;
    f_.cp->rt.profile_decode_req = prof_req > 0 && req_no == prof_req && prof_decode;
    static const bool req_log = tqllm::debug_cstr("profile_req") != nullptr;  // TQLLM_DEBUG=profile_req: host timeline of the request
    const auto stamp = [&](const char * what) { if (req_log) std::fprintf(stderr, "tqllm: req +%.3f s %s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - S().t_begin_).count(), what); };
    // Trunk prefill first, then the MTP catch-up, so their working sets do not add up: a prompt longer than one chunk
    // keeps its residuals in pinned host memory, drops the MTP bank before the trunk and the layer-major buffers
    // after it. The catch-up runs the same batches in the same order as when it followed each chunk.
    const int P = int(ids.size()), T = P - P0; const int W = S().model_->width;
    // turn chunks (chat prompts with the prompt cache, decode_rules.hpp): chunks restart at every message start from
    // kTurnMin, a chunk of kTurnShort tokens or more runs layer-major and a shorter one as kTurnStep-row decode steps, every
    // piece writes its MTP keys / values itself, and the state is kept at the last message start, so a prompt's reply is
    // the same cold and resumed. A chat prompt with no message start past kTurnMin is read as before and keeps nothing.
    int snap = 0;
    bool snap_at_start = false, turn = false, turn_lm = false, planned = false;
    int keep_snap = cont ? held_snap : P0;  // no new snapshot: the restored one still holds P0 (phase 2: phase 1's)
    int grid = 0;  // turn: the chunk grid inside a message (a constant of the server, set with the plan)
    int gsnap = 0;  // turn: the second state to keep, at the kept message's last grid boundary (0: none)
    int bsnap = 0;  // turn: the third, at its last selection-block boundary inside a chunk (0: none)
    const bool turn_fast = f_.cp->run.turn_fast;  // --turn-chunks fast (decode_rules.hpp turn_fast_piece_end)
    auto chunk_end = [&](int b, int ch) {
        if (turn && turn_fast) return turn_fast_piece_end(P0, b, P, ch, snap);
        if (turn) return turn_piece_end(starts, b, P, turn_piece_chunk(starts, P0, P, grid, ch));
        const int e = std::min(P, b + ch); return snap > b && snap < e ? snap : e; };
    int outer = 0, outer_group = 0;  // leading chunks run layer-outer (step_outer) in groups: experts read from the GGUF on demand
    std::vector<std::pair<int, int>> spans;
    // the prefill chunk for this request: the engine's chunk, halved while the plan cannot fit even with every bank
    // released (a 128K prompt at 104 slots does not fit 16K chunks on a 24 GB card)
    // Small cards: the chunk starts at the whole prompt (every chunk streams every expert once, and at 12 GB the link is
    // the bottleneck: 5 x 5,120 streams 327 GB in the 15 s a 3090 takes to compute 25K tokens) and the plan below shrinks
    // it until it fits, with the LM heads parked. 24 GB keeps the engine chunk: there the streams already hide under the
    // kernels (nsys 10-19: 25K in 2 x 16K 90.7 % busy, in one chunk 86.3 % and 0.8 s slower). A prompt shorter than the
    // engine chunk gets its own length: the same experts stream either way, but the activation and staging buffers of a
    // 16K chunk cost 6.5 GB there, and giving up banks for them only adds the refill (11-11: 1.2K prompt 2.38 -> 2.16 s).
    constexpr int kMaxChunk = tqllm::flashnext::kPrefillChunkMax;
    // Non-split DFlash2 captures only the trailing ring window, but preserves the pre-ring chunk cap on small cards.
    const int chunk_cap = tqllm::flashnext::dfl_prefill_chunk_cap(
        bool(f_.dfl_feat), f_.cp->run.small_card, f_.chunk, int(f_.dfl_feat_rows),
        !f_.cp->run.split && f_.drafter && f_.drafter->ring() > 0, kMaxChunk);
    int chunk = 0, block = 0; size_t arena_req = f_.arena_prefill; size_t heads_parked = 0;  // the arena a chunk needs: the start-up size, or less once the chunk has halved
    bool parking_heads = false;
    struct UnparkGuard {
        Checkpoint & cp;
        size_t & n;
        const bool & parking;
        tqllm::TpComm * peers;
        bool & agreed_failure;
        tqllm::Dflash2Drafter * drafter;
        ~UnparkGuard() {
            if (!n && !parking) return;
            // Unparking can wait on CUDA; signal the peer before waiting on an unmatched device operation.
            if (peers && !agreed_failure && std::uncaught_exceptions()) peers->shutdown();
            try { cp.unpark_heads(); if (drafter) drafter->invalidate_graphs(); }
            catch (...) {
                if (peers) { agreed_failure = false; peers->shutdown(); }
                std::fprintf(stderr, "tqllm: could not restore parked heads after prefill\n");
            }
            n = 0;
        }
    } unpark_guard{checkpoint, heads_parked, parking_heads, two_rank_single_slot, agreed_failure, f_.drafter.get()};
    std::unique_ptr<Device<float>> last_row;  // heads parked: the last chunk's head row, picked once they are back
    size_t bounded_need = 0;
    auto finalize_schedule = [&](bool planned) {
        // Both ranks exchange their proposals, including a rank that skipped planning. Text and image turns share
        // cached state, so they also use the same rule for choosing the explicit turn grid.
        if (two_rank_single_slot) {
            const SplitPrefillSchedule mine{chunk, block, grid, int(planned), int(checkpoint.run.tune.chunk_set)};
            SplitPrefillSchedule ranks[2] = {};
            two_rank_single_slot->ctl_all_gather(&mine, ranks, sizeof mine);
            try {
                const auto shape = agree_split_prefill_schedule(ranks[0], ranks[1], turn);
                chunk = shape.chunk; block = shape.block; grid = shape.grid;
            } catch (...) {
                agreed_failure = true;
                throw;
            }
        } else if (split && planned) {
            int shape[] = {chunk, block, grid};
            DecodeModel::split_agree(*split, shape, 3);
            chunk = shape[0]; block = shape[1]; grid = shape[2];
            if (!valid_split_prefill_schedule(chunk, block, grid, turn))
                throw std::runtime_error("--split layer: invalid prefill schedule");
        }
    };
    tqllm::PrefillShape sh;
    tqllm::PrefillTuning tu;
    tqllm::PlanRoom base_room;
    int attn = 0, plan_cap = 0, plan_T = T;
    const size_t gather_rb = f_.mem_shape.kv_pos_bytes ? f_.mem_shape.kv_pos_bytes : size_t(2) * size_t(checkpoint.attention_kvheads) * size_t(checkpoint.attention_dim) * 2;
    bool plan_grid = false;  // tune_for sizes the turn grid's plan, a constant of the server (plan_counts_gathers)
    size_t banks_total = 0;
    const size_t mtp_bank = f_.mtp_bank_bytes;  // the MTP bank, snapshotted at start (a multi-chunk prompt drops it)
    auto free_now = [] { return tqllm::device_free_bytes(); };
    auto room_for = [&](size_t mtp, size_t heads) {
        if (in_hand_) return tqllm::room_in_hand(sh, in_hand_, mtp_bank, mtp);
        const size_t reusable = f_.cache->device_staging_bytes() + 2 * DecodeModel::stage().half_bytes + f_.cp->rt.dhc.cap +
                                f_.cp->fp8_device_bytes() + (f_.arena.size > f_.arena_decode ? f_.arena.size - f_.arena_decode : 0) +
                                (S().model_ ? S().model_->kv_device_bytes() : 0) + mk_gpu_cache_bytes();
        return tqllm::plan_room(f_.plan_budget, free_now(), banks_total, reusable, mtp, heads,
                                f_.cp->run.exact && slots_.size() == 1);
    };
    const bool volta_sc = f_.cp->run.small_card && !tqllm::has_mma_m16n8();
    const int sparse_from_plan = std::max(2048, f_.cp->run.qsa_from);
    const bool volta_default_ws = volta_sc && !f_.cp->run.tune.reserve_set;  // the kernels' scratch sized by rule, not --prefill-reserve-mb
    const size_t sc_ws_bytes = volta_default_ws
        ? (size_t(P0 + T > sparse_from_plan ? 1024 : 512) << 20)
        : (f_.cp->run.small_card || !tqllm::has_mma_m16n8())
            ? (size_t(1024 + std::max(0L, f_.cp->run.tune.reserve_mb)) << 20)
            : (size_t(std::max(0L, f_.cp->run.tune.reserve_mb)) << 20);
    auto qsa_score_elem = [&](bool uses_qsa, int n_toks, int ch) {
        const bool kv_host_stays = S().model_ && S().model_->any_host_kv() && !(turn ? turn_lm : kv_back_for_prompt(n_toks, ch));
        return tqllm::flashnext::tune_score_elem_bytes(tqllm::has_mma_m16n8(), tqllm::flashnext::qsa_score_elem_bytes(
            uses_qsa, tqllm_cuda::qsa_tc_ok(checkpoint.attention_heads, checkpoint.attention_kvheads, checkpoint.attention_dim), kv_host_stays));
    };
    auto tune_for = [&](int chunk, int block) {
        tqllm::PrefillTuning t = tu;
        const int arena_chunk = (volta_sc && !turn && plan_T > 0 && plan_T <= chunk)
            ? std::min(chunk, std::max(256, (plan_T + 255) / 256 * 256))
            : chunk;
        t.chunk = arena_chunk; t.sub = std::min(f_.cp->run.tune.sub, block);
        t.policy.may_cut = chat || caching();
        const bool uses_qsa = P0 + plan_T > sparse_from_plan;
        const size_t kv_dev_rows = kv_host ? tqllm::flashnext::kv_plan_buffer_rows(kv_keep, kv_cards, chunk) : 0;
        const size_t gather_bytes = planned_host_gather_bytes(checkpoint, kv_host, uses_qsa, plan_cap, kv_keep, plan_grid, gather_rb);
        t.context_bytes = tqllm::prefill_add_sat(tqllm::prefill_context_bytes(plan_cap, block, attn, checkpoint.attention_kvheads, checkpoint.attention_dim,
                                                                              c.index_dim, 4, 2048, f_.mem_shape.kv_pos_bytes, uses_qsa, kv_dev_rows), gather_bytes);
        // the QSA score scratch holds one block of queries when the prompt enters QSA; shorter prompts never allocate it
        const int score_q = uses_qsa ? std::min(block, plan_T) : 0;
        t.arena_bytes = tqllm::prefill_arena_req(f_.arena_prefill, arena_chunk, score_q, checkpoint.attention_heads, size_t(64) << 20, uses_qsa, qsa_score_elem(uses_qsa, plan_T, chunk));
        return t;
    };
    prepare([&] {
        if (profiling) ck(cudaProfilerStart());
        S().t_begin_ = std::chrono::steady_clock::now(); S().prefill_us_ = S().decode_us_ = 0;
        S().ctx_ = ids; S().ctx_index_.reset(); S().plen_ = ids.size(); S().copied_ = 0; S().copy_rate_ = 1.f; S().allow_wide_copy_ = true;
        S().out_.clear(); S().out_view_.clear(); S().pen_upto_ = 0; S().loop_breaks_ = 0; S().loop_breaks_reported_ = false; S().con_from_ = std::move(S().con_next_); S().con_next_.reset(); S().con_.reset(); S().con_upto_ = 0; S().con_error_.clear(); std::fill(S().pen_seen_.begin(), S().pen_seen_.end(), uint8_t(0)); S().generate_ = int(count); S().steps_ = S().toks_ = S().offered_ = 0; S().taken_ = {}; S().refilled_ = false; S().refill_wait_free_ = 0; S().pick_ = {}; S().live_drafts_ = {}; S().dcut_ = {}; if (f_.cp->run.unified_memory || f_.slots >= c.experts) S().dcut_.seed_unified();
        turn = !mk_active && chat && (!starts.empty() || P0 > 0);
        if (!cont) S().chat_ = chat;  // phase 2: phase 1's prompt kind decides what a next turn resumes from
        snap = (mk_active || cont) ? 0 : chat ? turn_kept_at(starts, P0) : caching() ? snapshot_at(P, P0, kTail) : 0;
        if (turn && turn_fast && P0 > 0 && T <= kTurnFastStep && snap > P0 && P - snap <= 8) snap = 0;
        turn_lm = turn && (turn_fast ? turn_fast_has_long(P0, P, snap) : turn_has_long(starts, P0, P));
        snap_at_start = !mk_active && live && !snap && !cont;
        if (snap_at_start) take_snapshot(S());  // a short next message: the same prompt again restores here
        f_.cp->rt.kv_plan_rows = 0;  // the decode share until this request's plan says more (reserve_banks)
        stamp("model ready");
        // Short turns plan their own rows. Other split prompts may size chunks for the two-rank pipeline.
        const int sc_max_chunk = tqllm::flashnext::small_card_max_chunk(f_.slots >= c.experts, f_.chunk, kMaxChunk);
        const int chunk0 = turn && T < 2048 ? turn_min_chunk(T)
                         : std::min(tqllm::flashnext::small_card_prompt_chunk(T, f_.cp->run.small_card, f_.cp->run.tune.chunk_set, f_.chunk, sc_max_chunk), chunk_cap);
        const int chunk_split = split && checkpoint.run.head_only && !checkpoint.run.tune.chunk_set && !turn ? split_prefill_chunk(T, chunk0) : chunk0;
        // the floor never sits above the start (--prefill-chunk 1024 failed every chat prompt of 2048+ new tokens)
        const int min_chunk = prefill_min_chunk(chunk_split, T, turn);
        chunk = chunk_split;
        planned = (turn ? turn_lm : T >= 256) && chunk >= 256;
        if (!planned) return;
        sh.hidden = c.hidden; sh.hc = c.hc; sh.expert_ff = c.expert_ff; sh.topk = c.topk; sh.experts = c.experts; sh.layers = c.layers;
        sh.wide_bf16 = S().model_->prefill_wide_bf16(std::min(checkpoint.run.tune.sub, chunk));
        f_.cp->rt.prefill_stage = tqllm::flashnext::small_card_stage(f_.cp->run.small_card, f_.cp->run.tune.stage_set,
                                                                  f_.cp->run.tune.stage, T, f_.chunk);
        const int stage_for_shape = std::max(1, f_.cp->rt.prefill_stage > 0 ? f_.cp->rt.prefill_stage : f_.cp->run.tune.stage);
        // the staging halves are sized for the largest expert block of any layer (prefill_layer): mixed-format files have
        // bigger blocks in some layers (the first layer's block undercounted staging by 170 MB at 245K); slots of their own
        // size are counted for each plan's number of experts (PrefillShape::stage_half_bytes)
        for (int l = 0; l < c.layers; ++l) {
            const auto * ef = tqllm::expert_weight_format(checkpoint.expert_type(l, 0));
            sh.fitq_input_f32 = sh.fitq_input_f32 || (ef && ef->has_expert_a8());
            if (!f_.cache->has_layout(l)) continue;
            const auto lay = f_.cache->bank_layout(l); size_t blk = 0;
            for (int i = 0; i < 6; ++i) blk += lay.piece[i];
            const auto cost = f_.cache->layer_bank_bytes(l);
            const bool own_size = cost.sized && !lay.piece[1] && !lay.piece[3] && !lay.piece[5];
            if (own_size) sh.own_sizes.push_back(cost.sized);
            const size_t per_exp = own_size ? tqllm::compact_stage_need(*cost.sized, c.experts) / size_t(c.experts)  // the mean
                : std::max(blk, size_t(lay.block)) + 6 * 256 / size_t(stage_for_shape);
            sh.expert_block_bytes = std::max(sh.expert_block_bytes, per_exp);
        }
        tu.sub = f_.cp->run.tune.sub; tu.stage = f_.cp->rt.prefill_stage;
        tu.dense_cache_bytes = dense_half_pool_bytes(f_.cp->run.tune); tu.mtp_bank_bytes = f_.mtp_cache ? f_.mtp_cache->peak_device_bytes() : 0;
        tu.workspace_bytes = sc_ws_bytes;  // --prefill-reserve-mb: headroom for the kernels' own scratch
        // above 128K keep a small margin beyond the plan's own terms (allocator granularity, kernel scratch)
        if (T > 131072) tu.workspace_bytes += size_t(448) << 20;
        // the attention layers whose K/V this device holds: --split layer gives each rank its own layers' state (and the MTP
        // layer's to the rank that drafts); counting every layer of the model planned twice the K/V of a 198K conversation
        // per card on 2 x V100 (ctx 3501 MB at 254K rows, ~1.8 GB real) and refused its follow-up turns
        {   int owned = 0;
            for (int sl = 0; sl < S().model_->state_slots(); ++sl) {
                const int phys = S().model_->phys_layer(sl);
                if (checkpoint.has_tensor("blk." + std::to_string(phys) + ".indexer.k_proj.weight") &&
                    (!f_.cp->run.split || f_.cp->run.lr.owns(uint32_t(phys)))) ++owned;
            }
            attn = tqllm::flashnext::plan_attention_layers(checkpoint.count_attention_slots(), owned, bool(f_.cp->run.split), need_mtp);
        }
        const int seq_cap = S().model_ && S().model_->kv_capacity ? S().model_->kv_capacity : f_.cp->rt.kv_capacity;
        plan_cap = seq_cap;
        // the plan counts the QSA selection scratch in context_bytes: release the old one so the free memory it reads is right
        if (f_.cp->rt.qsa_batch) { ck(cudaDeviceSynchronize()); f_.cp->rt.qsa_batch.reset(); ck(tqllm::trim_device_pool()); }
        for (int l : f_.cache->banks_lru()) banks_total += f_.cache->bank_bytes(l);
        const int block0 = std::clamp(f_.cp->run.tune.sub, 512, 2048);
        // the plan's room is fixed for the process (plan_room: the free + bank bytes measured at start, pool trimmed,
        // 256 MB steps), so a prompt length always plans the same chunk and block: with the free memory of the moment the
        // same 25.3K prompt took one chunk of 25600 or two of 21504 (+-1 s of TTFT, 11-12), and the tokens follow the
        // chunk boundary. The pool's cached blocks are handed back first so the borrow works on the device's real free memory.
        { ck(cudaDeviceSynchronize()); ck(tqllm::trim_device_pool()); }
        base_room = room_for(0, 0);
        if (f_.plan_budget && !base_room.from_budget && !in_hand_)  // should not happen: the banks can always give the budget back
            std::fprintf(stderr, "tqllm: prefill plan: %.0f MB free + %.0f MB of banks + %.0f MB staging is below the %.0f MB fixed plan room; this request plans with what is there, its chunk may differ\n",
                         free_now() / 1048576.0, banks_total / 1048576.0, f_.cache->device_staging_bytes() / 1048576.0, f_.plan_budget / 1048576.0);
        const auto fp8_cfg = f_.cp->fp8_prefill_config(T, f_.cp->run.tune.sub, false, need_mtp && f_.mtp_cache);
        tqllm::PrefillChoice choice = in_hand_
            ? tqllm::prefill_choice_in_hand(sh, tune_for, T, base_room.room, mtp_bank, chunk_split, block0, min_chunk)
            : tqllm::flashnext::prefill_choice_with_fp8(sh, tune_for, fp8_cfg, T, base_room.room, mtp_bank,
                f_.cp->run.small_card ? checkpoint.heads_bytes() : 0, chunk_split, block0, min_chunk, f_.cp->run.tune.chunk_set);
        // the LM heads (needed only for the first token) in pinned host memory, when their room makes the whole prompt one
        // chunk (a >32K prompt): the pick then hangs on a host copy, so the trunk reads it back after its buffers are gone.
        // A one-chunk prompt picks in place, so parking there buys nothing and is not done (11-12: it was parked and
        // unparked again for 1.1 s to plan the same two chunks).
        if (choice.park_heads && T > choice.chunk) {
            parking_heads = true;
            heads_parked = checkpoint.park_heads();
            parking_heads = false;
        }
        if (heads_parked) {
            ck(cudaDeviceSynchronize()); ck(tqllm::trim_device_pool());
        } else if (choice.park_heads) {
            choice = tqllm::flashnext::prefill_choice_with_fp8(sh, tune_for, fp8_cfg, T, base_room.room, mtp_bank, 0, chunk_split, block0, min_chunk, f_.cp->run.tune.chunk_set);
        }
        chunk = choice.chunk; block = choice.block;
        if (turn && turn_fast) grid = chunk;  // plain chunks: the block was planned with this chunk, not with the grid's
        else if (turn) {
            // the grid and the selection block of every turn prompt are the ones a full-context prompt plans on the fixed
            // plan room: a constant of the server, so a turn's chunks and block do not depend on the prompt's length and
            // a conversation's earlier turns were read as a cold read of its latest prompt reads them
            const size_t fixed_room = f_.plan_budget ? f_.plan_budget : base_room.room;
            const int whole_T = int(slot_context()) - 16;
            const int grid0 = std::min(tqllm::flashnext::small_card_prompt_chunk(whole_T, f_.cp->run.small_card, f_.cp->run.tune.chunk_set, f_.chunk, sc_max_chunk), chunk_cap);
            tqllm::PrefillShape sh_whole = sh; sh_whole.wide_bf16 = S().model_->prefill_wide_bf16(std::min(checkpoint.run.tune.sub, grid0));
            const tqllm::PrefillTuning tu_now = tu;
            const size_t whole_ws = (f_.cp->run.small_card && !tqllm::has_mma_m16n8() && !f_.cp->run.tune.reserve_set)
                ? (size_t(1024) << 20)
                : (f_.cp->run.small_card || !tqllm::has_mma_m16n8())
                    ? (size_t(1024 + std::max(0L, f_.cp->run.tune.reserve_mb)) << 20)
                    : (size_t(std::max(0L, f_.cp->run.tune.reserve_mb)) << 20);
            tu.stage = tqllm::flashnext::small_card_stage(f_.cp->run.small_card, f_.cp->run.tune.stage_set, f_.cp->run.tune.stage, whole_T, f_.chunk);
            tu.workspace_bytes = whole_ws; if (whole_T > 131072) tu.workspace_bytes += size_t(448) << 20;
            if (mtp_bank) tu.mtp_bank_bytes = mtp_bank;  // the start-up snapshot, not the bank's peak of the moment
            plan_cap = int(slot_context()); plan_T = whole_T; plan_grid = true;
            const auto whole = tqllm::flashnext::prefill_choice_with_fp8(sh_whole, tune_for,
                f_.cp->fp8_prefill_config(whole_T, tu.sub, false, need_mtp && f_.mtp_cache),
                whole_T, fixed_room, mtp_bank, 0, grid0, block0, std::min(2048, grid0),
                f_.cp->run.tune.chunk_set, !f_.cp->run.tune.chunk_set, tqllm::flashnext::turn_grid_step_block_max(f_.cp->run.small_card, int(slots_.size())));
            plan_cap = seq_cap; plan_T = T; plan_grid = false; tu = tu_now;
            grid = whole.chunk; block = in_hand_ ? std::min(whole.block, choice.block) : whole.block;
            if (block > choice.block) {  // the chunk was fitted with a smaller block: it has to fit what is there with this one too
                const int fits = tqllm::chunk_for_block(sh, tune_for, T, std::max(base_room.room, base_room.have) + heads_parked, mtp_bank, chunk, block, min_chunk);
                if (fits) chunk = fits; else block = choice.block;
            }
            // --split layer, one sequence: the split pipeline's own constant grid (kSplitTurnGrid)
            if (f_.cp->run.split && f_.cp->run.head_only && !f_.cp->run.tune.chunk_set) grid = kSplitTurnGrid;  // the same on every rank
        }
    });
    finalize_schedule(planned);
    f_.last_plan_diag_ = {planned, base_room.from_budget, base_room.room, base_room.have, chunk, block, 0u, 0u, 0u, 0, 0, 0, 0, 0u};
    // The schedule exchange rejects mixed planned/unplanned proposals before the planned-only collectives.
    if (planned) {
        prepare([&] {
            if (!turn || turn_fast) return;  // fast: plain chunks, no message grid and no grid / block states
            // the plan's chunk below the grid only matters for a message longer than that chunk
            bool cut = false;
            for (int b = P0, e; b < P && !cut; b = e) { e = turn_chunk_end(starts, b, P, grid); cut = e - b > chunk; }
            static int told_grid = 0, told_block = 0;  // printed when it is first set (or would ever change) and when a message is cut
            if (grid != told_grid || block != told_block || cut || tqllm::debug_on("fn_prefill_log"))
                std::fprintf(stderr, "tqllm: turn chunks: grid %d, selection block %d (this prompt: %d of %d tokens, %zu message starts, chunk %d)%s\n", grid, block, T, P, starts.size(), chunk,
                             cut ? ": a message is longer than the plan's chunk, this read can differ from a cold one" : "");
            told_grid = grid; told_block = block;
            if (!cut && !S().stash_) gsnap = turn_grid_keep(starts, P0, snap ? snap : P, grid);
            // --split layer, one sequence (where the block grid was measured exact): the state at the message's last block
            // boundary too. A read resumed there reads the cold read's grid chunks from it: the first one is short, so the
            // last rank waits less for the first (2x 3090, 64K after 32K: chunks counted from 30720 instead read 8192 + 1137
            // rows before the next message start, and took 0.9 s longer).
            if (f_.cp->run.split && f_.cp->run.head_only && !f_.cp->run.tune.chunk_set && !cut && !S().stash_)
                bsnap = turn_block_kept_at(starts, P0, snap ? snap : P, grid, block);
            chunk = std::min(chunk, grid);
        });
        if (f_.cp->run.split) DecodeModel::split_min(*f_.cp->run.split, &gsnap);  // every rank keeps the grid state, or none
        if (f_.cp->run.split) DecodeModel::split_min(*f_.cp->run.split, &bsnap);
    }
    std::optional<size_t> kv_to_dev_keep;  // from the bank plan; unplanned prompts keep the tuned workspace reserve free
    auto reserve_banks = [&] {
        if (!planned) return;
        // Start gathering the first chunk while the banks, KV and arena are set up.
        auto * m = S().model_.get();
        int rows = prompt_step_rows(turn, live, P0 ? S().snap_rows_ : 0, T, chunk);
        f_.cp->rt.dhc.one_pass_max = 0;
        f_.cp->rt.dhc.req = 0;
        tu = tune_for(chunk, block); arena_req = tu.arena_bytes;
        bool all_res = !f_.cp->run.split && f_.cp->run.tune.borrow == tqllm::BorrowMode::Auto;
        for (int l = 0; l < c.layers && all_res; ++l) all_res = f_.cache->bank_ready(l) && f_.cache->slots(l) >= c.experts;
        const bool mtp_res = !need_mtp || !f_.mtp_cache || f_.mtp_cache->bank_ready(c.layers);
        const bool mtp_all_res = !need_mtp || !f_.mtp_cache || (f_.mtp_cache->bank_ready(c.layers) && f_.mtp_cache->slots(c.layers) >= c.experts);
        bool volta_direct = tqllm::volta_direct_prefill_ok(tqllm::has_mma_m16n8(), tqllm::prefill_int8_mode(), c.expert_ff, c.hidden);
        for (int l = 0; l < c.layers && volta_direct; ++l) {
            if (!f_.cache->has_layout(l)) continue;
            const Mat m0 = f_.cache->bank_mat(l, 0);
            if (m0.fmt && !tqllm_cuda::mmq_supports(m0.fmt->u4h_id(), m0.cols) && m0.fmt->has_expert_gemm_rot()) { volta_direct = false; break; }
            for (int q = 0; q < 3; ++q) {
                const Mat mm = f_.cache->bank_mat(l, q);
                const int id = mm.fmt ? mm.fmt->u4h_id() : -1;
                const int cols = q == 2 ? c.expert_ff : c.hidden;
                const bool ok = id >= 0 && cols % 32 == 0 && (id == 0 || id == 14 || id == 15 || id == 18 || (tqllm_cuda::volta::ex_supported(id) && cols % 256 == 0));
                if (!ok) { volta_direct = false; break; }
            }
        }
        tu.policy.expert_io = volta_direct ? tqllm::PrefillExpertIo::DirectOut : tqllm::PrefillExpertIo::FullIntermediates;
        // staging is dropped only when no bank will be lent whatever the fit (a fixed --prefill-borrow N > 0, or a small
        // card's multi-chunk prompt under auto (borrow_all below), lends banks whose layers then stage) and the MTP bank,
        // which the catch-up reads, is whole too
        const auto & tb = f_.cp->run.tune;
        tu.policy.all_experts_resident =
            tqllm::flashnext::plan_lends_no_bank(tb.borrow == tqllm::BorrowMode::Auto, tb.borrow == tqllm::BorrowMode::Count, tb.borrow_count,
                                                 f_.cp->run.small_card, T > chunk) &&
            mtp_all_res &&
            tqllm::flashnext::own_layers_resident(
                c.layers, [&](int l) { return !f_.cp->run.split || f_.cp->run.lr.owns(uint32_t(l)); },
                [&](int l) { return f_.cache->bank_ready(l) && f_.cache->slots(l) >= c.experts; });
        tqllm::PrefillPlan plan;
        bool clear_mtp_for_resident = false, plan_sized_context = false, picked_no_borrow = false;
        size_t written_host_kv = 0;
        constexpr size_t kNoBorrowHeadroom = size_t(480) << 20;
        const size_t mtp_live_all = f_.mtp_cache ? f_.mtp_cache->stats().device_bytes : mtp_bank;
        {   // a multi-chunk prompt clears the MTP bank before its trunk, so its room comes back to the plan
            const size_t mtp_room = T > chunk ? (mtp_bank ? mtp_bank : (f_.mtp_cache ? f_.mtp_cache->stats().device_bytes : 0)) : 0;
            const auto r_now = room_for(mtp_room, heads_parked);
            const size_t live_free = free_now() + mk_gpu_cache_bytes() + mtp_room + heads_parked;
            const size_t plan_free = r_now.have < r_now.room ? live_free : (std::max(r_now.room, banks_total) - banks_total);
            plan = tqllm::prefill_plan(sh, tu, T, plan_free);
            f_.last_plan_diag_.raw_plan_need = plan.need;
            if (volta_default_ws) {  // the ledger admits on the sized plan's workspace; release and catch-up peak stay tu's
                tqllm::PrefillTuning tg = tu;
                tg.workspace_bytes = tqllm::flashnext::admit_workspace(
                    tu.workspace_bytes, sc_ws_bytes, tqllm::flashnext::select_prefill_reserve_bytes(false, 0, P0 + T > sparse_from_plan, false));
                plan.need = std::min(plan.need, tqllm::prefill_plan(sh, tg, T, plan_free).need);
            }
            const bool move_kv_back = turn ? turn_lm : kv_back_for_prompt(T, chunk);
            if (move_kv_back && S().model_) {
                auto add_written = [&](const AttentionState & a) {
                    if (!a.k || !a.k->vmm) return;
                    const size_t cap = size_t(kv_cap(a, S().model_->kv_capacity));
                    for (const KvBuf * b : {a.k.get(), a.v.get()})
                        written_host_kv += tqllm::flashnext::kv_written_host_bytes(
                            b->on_host, b->page, b->bytes, cap, size_t(std::max(0, a.len)));
                };
                for (int sl = 0; sl < S().model_->state_slots(); ++sl) add_written(S().model_->att[size_t(sl)]);
                if (need_mtp) add_written(S().model_->mtp_att);
            }
            if (!f_.cp->run.split && f_.cp->run.tune.borrow == tqllm::BorrowMode::Auto && (T <= chunk || all_res)) {
                int piece = 0; bool seen_short = false, has_interior_short_turn = false;
                for (int b = P0, e; b < P; b = e) {
                    e = chunk_end(b, rows);
                    piece = std::max(piece, e - b);
                    if (turn && e - b < kTurnShort) seen_short = true;
                    else if (turn && seen_short && e - b >= kTurnShort) has_interior_short_turn = true;
                }
                const int n = T <= chunk ? std::clamp(piece, 1, T) : std::min(T, chunk);
                const int sub = std::max(16, std::min(f_.cp->run.tune.sub, block));
                const size_t fr = tqllm::prefill_add_sat(free_now(), mk_gpu_cache_bytes());
                const int one_pass_max = tqllm::flashnext::prefill_one_pass_max(sub, all_res, fr);
                const bool qsa_active = P0 + T > sparse_from_plan;
                int unalloc_kv = 0, unalloc_idx = 0, unalloc_mtp_kv = 0, unalloc_mtp_idx = 0;
                size_t host_kv_back = 0, host_kv_all = 0, host_kv_fresh = 0;
                auto check_att = [&](const AttentionState & a, bool has_idx, int & u_kv, int & u_idx, size_t end_pos) {
                    if (!a.k) { ++u_kv; if (has_idx) ++u_idx; return; }
                    if (has_idx && !a.qsa) ++u_idx;
                    // Count written host pages (when move_kv_back) plus unwritten host pages in [a.len, end_pos) to promote (#267).
                    if (a.k->vmm) {
                        const size_t cap = size_t(kv_cap(a, S().model_->kv_capacity));
                        for (const KvBuf * b : {a.k.get(), a.v.get()})
                            host_kv_back += tqllm::flashnext::kv_prefill_host_promote_bytes(
                                b->on_host, b->page, b->bytes, cap, size_t(std::max(0, a.len)),
                                end_pos, b->device_bytes(), b->device_share, move_kv_back);
                        // kv_to_device brings written pages back past the share, as far as the memory it keeps free allows
                        if (move_kv_back)
                            for (const KvBuf * b : {a.k.get(), a.v.get()}) {
                                const auto kb = tqllm::flashnext::kv_back(b->on_host, b->page, b->bytes, cap, size_t(std::max(0, a.len)),
                                                                          end_pos, b->device_bytes(), b->device_share);
                                host_kv_all += kb.all(); host_kv_fresh += kb.fresh;
                            }
                    }
                };
                for (int sl = 0; sl < S().model_->state_slots(); ++sl)
                    if (checkpoint.has_tensor("blk." + std::to_string(S().model_->phys_layer(sl)) + ".indexer.k_proj.weight"))
                        check_att(S().model_->att[size_t(sl)], true, unalloc_kv, unalloc_idx, size_t(P));
                if (need_mtp) check_att(S().model_->mtp_att, checkpoint.has_tensor("blk." + std::to_string(c.layers) + ".indexer.k_proj.weight"), unalloc_mtp_kv, unalloc_mtp_idx, size_t(mk_active ? T : P));
                const int unalloc_trunk_attn = std::max(unalloc_kv, unalloc_idx), unalloc_mtp = std::max(unalloc_mtp_kv, unalloc_mtp_idx), mtp_plan_cap = kv_cap(S().model_->mtp_att, plan_cap);
                const bool exact_sized_ctx = (unalloc_trunk_attn == 0) && (!unalloc_mtp || (!S().model_->mtp_att.k && !S().model_->mtp_att.qsa));
                tqllm::PrefillTuning tn = tu;
                tn.chunk = T <= chunk ? std::max(256, chunk) : chunk;
                tn.sub = sub;
                if (!all_res && T <= chunk && f_.cp->run.small_card && !f_.cp->run.tune.stage_set && n <= 2560)
                    tn.stage = std::min(tu.stage, 32);
                const size_t sized_dense = tqllm::flashnext::dense_pool_size(tu.dense_cache_bytes, f_.cp->rt.dhc.seen);
                tn.dense_cache_bytes = sized_dense;
                const int score_q = qsa_active ? std::min(block, n) : 0;
                const size_t score_elem = tqllm::flashnext::qsa_score_elem_bytes(
                    qsa_active, tqllm_cuda::qsa_tc_ok(checkpoint.attention_heads, checkpoint.attention_kvheads, checkpoint.attention_dim),
                    S().model_->any_host_kv() && !move_kv_back);
                const size_t areq = tqllm::prefill_arena_req(f_.arena_prefill, std::max(256, n), score_q, checkpoint.attention_heads,
                                                             size_t(64) << 20, qsa_active, score_elem ? score_elem : 4);
                tn.arena_bytes = score_elem == 0 ? tqllm::prefill_arena_req(f_.arena_prefill, std::max(256, n), 0, checkpoint.attention_heads,
                                                                            size_t(64) << 20, false) : areq;
                const size_t kv_dev_rows = kv_host ? tqllm::flashnext::kv_plan_buffer_rows(kv_keep, kv_cards, chunk) : 0;
                const size_t gather_bytes = planned_host_gather_bytes(checkpoint, kv_host, qsa_active, plan_cap, kv_keep, false, gather_rb);
                const size_t trunk_ctx_b = tqllm::prefill_context_bytes(plan_cap, block, unalloc_trunk_attn, checkpoint.attention_kvheads, checkpoint.attention_dim, c.index_dim, 4, 2048, f_.mem_shape.kv_pos_bytes, qsa_active, kv_dev_rows);
                const size_t mtp_ctx_b = unalloc_mtp ? tqllm::prefill_context_bytes(mtp_plan_cap, block, unalloc_mtp, checkpoint.attention_kvheads, checkpoint.attention_dim, c.index_dim, 4, 2048, f_.mem_shape.kv_pos_bytes, false, kv_dev_rows) : 0;
                const size_t ctx_b = tqllm::prefill_add_sat(tqllm::prefill_add_sat(trunk_ctx_b, mtp_ctx_b), host_kv_back);
                tn.context_bytes = tqllm::prefill_add_sat(ctx_b, gather_bytes);
                tn.workspace_bytes = tqllm::flashnext::select_prefill_reserve_bytes(
                    f_.cp->run.tune.reserve_set, f_.cp->run.tune.reserve_mb, qsa_active, tqllm::has_mma_m16n8());
                tn.policy.expert_io = volta_direct ? tqllm::PrefillExpertIo::DirectOut : tqllm::PrefillExpertIo::FullIntermediates;
                tn.policy.piece_tokens = T <= chunk ? n : 0;
                tn.policy.one_pass_max = one_pass_max;
                tn.policy.all_experts_resident = all_res;
                tn.policy.mtp_bank_resident = mtp_res && T <= chunk;
                tn.policy.kv_inline_single_chunk = need_mtp && mtp_res && T <= chunk && chunk >= kLayerMajorChunkMin;
                tn.policy.arena_now = f_.arena.size;
                tn.policy.staging_now = (DecodeModel::stage().K == tn.stage) ? 2 * DecodeModel::stage().half_bytes : 0;
                auto p_sized = tqllm::prefill_plan(sh, tn, T, fr);
                // The plan counts all of it when the banks can make the room, else what they can: a page it does not count stays
                // on the host for this prompt. Counted up to the share only, the K/V back took the memory the prefill's own
                // buffers needed ("host K/V back 572 MB" counted, 1936 MB moved: out of memory at 122K on 16 GB)
                if (const size_t counted = tqllm::flashnext::kv_back_counted(host_kv_back, move_kv_back ? host_kv_all : host_kv_back, p_sized.need, fr + banks_total);
                    counted > host_kv_back) {
                    tn.context_bytes = tqllm::prefill_add_sat(tn.context_bytes, counted - host_kv_back); host_kv_back = counted;
                    p_sized = tqllm::prefill_plan(sh, tn, T, fr);
                }
                if (tqllm::debug_on("mem"))
                    std::fprintf(stderr, "LEDGER plan context: %.0f MB (%d trunk + %d MTP(%d) attention layers to allocate, host K/V back %.0f MB, gathers %.0f MB)\n",
                                 tn.context_bytes / 1048576.0, unalloc_trunk_attn, unalloc_mtp, mtp_plan_cap, host_kv_back / 1048576.0, gather_bytes / 1048576.0);
                // An interior <256-token turn piece followed by a >=256-token piece runs while layer-major buffers are kept;
                // trailing <256-token tails (such as <|im_start|>assistant\n) release prefill buffers before stepping below.
                // Keep <=16K prompts resident (down to kLayerMajorChunkMin) when a smaller chunk fits without borrowing
                // trunk banks, leaving 480 MB safety headroom for dynamic KV/dense-pool/prefill allocations so tight
                // cards cannot OOM. Under --exact off, >16K prompts may also stay resident at >=4096 chunks instead of borrowing
                // banks; --exact on, --turn-chunks exact and kept chat states keep the chunk borders.
                const int no_borrow_min = tqllm::resident_no_borrow_min_chunk(
                    T, f_.cp->run.exact, turn && !turn_fast, turn && (gsnap || bsnap), tqllm::flashnext::kLayerMajorChunkMin);
                if (all_res && !f_.cp->run.tune.chunk_set && no_borrow_min > 0 && p_sized.release > 0) {
                    const size_t fixed_free = std::max(base_room.room, banks_total) - banks_total;
                    const size_t fixed_mtp = mtp_bank;
                    auto make_tn = [&](int c_try, bool keep_mtp) {
                        const int n_try = std::min(T, c_try);
                        const int sub_try = std::min(sub, c_try);
                        const int sq_try = qsa_active ? std::min(block, n_try) : 0;
                        tqllm::PrefillTuning tn_try = tn;
                        tn_try.chunk = c_try;
                        tn_try.sub = sub_try;
                        tn_try.arena_bytes = score_elem == 0
                            ? tqllm::prefill_arena_req(f_.arena_prefill, std::max(256, n_try), 0, checkpoint.attention_heads, size_t(64) << 20, false)
                            : tqllm::prefill_arena_req(f_.arena_prefill, std::max(256, n_try), sq_try, checkpoint.attention_heads, size_t(64) << 20, qsa_active, score_elem);
                        tn_try.policy.piece_tokens = 0;
                        tn_try.policy.one_pass_max = tqllm::flashnext::prefill_one_pass_max(sub_try, true, fixed_free);
                        tn_try.policy.mtp_bank_resident = keep_mtp && mtp_all_res;
                        tn_try.policy.kv_inline_single_chunk = false;
                        return tn_try;
                    };
                    const size_t room_p1 = fixed_free > kNoBorrowHeadroom ? fixed_free - kNoBorrowHeadroom : 0;
                    auto picked = room_p1 > 0 ? tqllm::pick_resident_no_borrow_chunk(sh, T, room_p1, chunk, no_borrow_min, [&](int c_try) { return make_tn(c_try, true); }) : tqllm::ResidentNoBorrowChoice{};
                    bool drop_mtp = false;
                    if (picked.chunk == 0 && fixed_mtp > 0) {
                        const size_t room_p2 = fixed_free + fixed_mtp > kNoBorrowHeadroom ? fixed_free + fixed_mtp - kNoBorrowHeadroom : 0;
                        if (room_p2 > 0) {
                            picked = tqllm::pick_resident_no_borrow_chunk(sh, T, room_p2, chunk, no_borrow_min, [&](int c_try) { return make_tn(c_try, false); });
                            if (picked.chunk > 0 && picked.chunk < T) drop_mtp = true;
                            else picked = {};
                        }
                    }
                    if (picked.chunk > 0) {
                        const auto tn_try = make_tn(picked.chunk, !drop_mtp);
                        const size_t mtp_live = f_.mtp_cache ? f_.mtp_cache->stats().device_bytes : mtp_bank;
                        const size_t live_avail = fr + (drop_mtp ? mtp_live : 0);
                        const auto p_live = tqllm::prefill_plan(sh, tn_try, T, live_avail > kNoBorrowHeadroom ? live_avail - kNoBorrowHeadroom : 0);
                        if (tqllm::should_commit_resident_no_borrow(f_.cp->run.exact, p_live)) {
                            picked_no_borrow = true;
                            plan_sized_context = exact_sized_ctx;
                            f_.last_plan_diag_.sized_context_bytes = tn_try.context_bytes;
                            clear_mtp_for_resident = drop_mtp;
                            chunk = picked.chunk;
                            f_.last_plan_diag_.chunk = chunk;
                            rows = prompt_step_rows(turn, live, P0 ? S().snap_rows_ : 0, T, chunk);
                            plan = tqllm::prefill_plan(sh, tn_try, T, live_avail);
                            arena_req = std::max(tn_try.arena_bytes, tqllm::prefill_arena_bytes(std::max(256, std::min(T, chunk))));
                            f_.cp->rt.dhc.one_pass_max = tn_try.policy.one_pass_max; f_.cp->rt.dhc.req = sized_dense;
                            f_.cp->rt.prefill_stage = tn_try.stage; bounded_need = plan.need;
                        }
                    }
                }
                if (!picked_no_borrow && (T <= chunk ? (!has_interior_short_turn || p_sized.release == 0) : (all_res && p_sized.release == 0))) {
                    plan = p_sized; plan_sized_context = exact_sized_ctx; f_.last_plan_diag_.sized_context_bytes = tn.context_bytes;
                    written_host_kv = tqllm::flashnext::kv_back_written(written_host_kv, host_kv_back, host_kv_all, host_kv_fresh);
                    arena_req = std::max(tn.arena_bytes, tqllm::prefill_arena_bytes(std::max(256, n)));
                    f_.cp->rt.dhc.one_pass_max = one_pass_max; f_.cp->rt.dhc.req = sized_dense; f_.cp->rt.prefill_stage = tn.stage;
                    if (all_res && p_sized.release == 0) bounded_need = p_sized.need;
                }
            }
            if (tqllm::debug_on("mem") || tqllm::debug_on("fn_prefill_log"))
                std::fprintf(stderr, "tqllm: prefill plan: %d tokens -> chunk %d, block %d%s: needs %.0f MB (room %.0f MB%s + mtp %.0f, banks %.0f MB, %.0f MB free)\n",
                             T, chunk, block, heads_parked ? ", heads parked" : "", plan.need / 1048576.0, base_room.room / 1048576.0,
                             base_room.from_budget ? "" : " measured", mtp_room / 1048576.0, banks_total / 1048576.0, free_now() / 1048576.0);
            if (tqllm::debug_on("mem"))
                std::fprintf(stderr, "LEDGER plan need: trunk peak %.0f MB, catch-up peak %.0f MB, sequence K/V on the device %.0f MB\n",
                             plan.trunk_peak / 1048576.0, plan.catchup_peak / 1048576.0,
                             (S().model_ ? S().model_->kv_device_bytes() : 0) / 1048576.0);
        }
        // experts read from the GGUF on demand: layer-outer when the device holds a layer's experts and chunk rows
        const bool has_pinned_pack = f_.cache->has_layout(0) && f_.cache->bank_layout(0).src0 != nullptr;
        const bool outer_ram = !f_.cache->host_tier() && !all_res && has_pinned_pack && f_.cp->run.small_card && !gsnap && !bsnap;
        if (!(checkpoint.loop_adapter && checkpoint.loop_adapter->active()) && (f_.cache->host_tier() || outer_ram) && !f_.dfl_feat && !f_.cp->run.split && slots_.size() == 1 && T > chunk) {
            const int rows = prompt_step_rows(turn, live, P0 ? S().snap_rows_ : 0, T, chunk);
            for (int b = P0, e = 0; b < P; b = e) { e = chunk_end(b, rows); spans.push_back({b, e}); }
            const int outer_lim = tqllm::flashnext::layer_outer_limit(snap, gsnap, P0);
            if (const int n = tqllm::flashnext::layer_outer_chunks(spans, outer_lim)) {
                // largest group of chunks whose rows fit beside the plan (whole layer staged if it fits, else stage groups)
                const size_t mtp_room = mtp_bank ? mtp_bank : (f_.mtp_cache ? f_.mtp_cache->stats().device_bytes : 0);
                const size_t room = room_for(mtp_room, heads_parked).room, free_b = std::max(room, banks_total) - banks_total;
                const size_t per_token = size_t(W) * (sh.wide_bf16 ? 2 : 4) + (checkpoint.run.owns_ple(c) ? size_t(c.hidden) * 4 : 0);
                const int max_span = tqllm::flashnext::layer_outer_max_span(spans);
                const bool uses_qsa = P0 + T > sparse_from_plan;
                tqllm::PrefillTuning t2 = tqllm::layer_outer_tuning(sh, tu, tu.stage, max_span, block, f_.arena_prefill, checkpoint.attention_heads, uses_qsa, qsa_score_elem(uses_qsa, T, chunk));
                tqllm::PrefillPlan p2; int g = 0, k2 = 0;
                for (const int k : {c.experts, tu.stage}) {
                    if (outer_ram && k != c.experts) break;
                    t2.stage = k;
                    p2 = tqllm::prefill_plan(sh, t2, T, free_b);
                    g = tqllm::largest_prefill_window(n, 1, [&](int k_chunks) {
                        const size_t g_bytes = tqllm::prefill_mul_sat(size_t(tqllm::flashnext::layer_outer_group_tokens(spans, n, k_chunks)), per_token);
                        return tqllm::prefill_add_sat(p2.need, g_bytes) <= room ? std::optional(k_chunks) : std::nullopt;
                    }).value_or(1);
                    if (g >= 2) { k2 = k; break; }
                }
                if (g >= 2) {
                    outer = n; outer_group = g; plan = p2; f_.cp->rt.prefill_stage = k2;
                    tqllm::apply_layer_outer_group(plan, tqllm::prefill_mul_sat(size_t(tqllm::flashnext::layer_outer_group_tokens(spans, n, g)), per_token), free_b);
                    plan.host_copies = plan.host_copies / size_t(std::max(1, plan.chunks)) * tqllm::flashnext::layer_outer_stream_passes(spans, outer, outer_group);
                    if (max_span > 0 && max_span < chunk) arena_req = plan.chunk.arena;
                }
                std::fprintf(stderr, "tqllm: prefill: %d chunks layer-outer%s (groups of %d, %d experts staged at once: plan %.0f MB + %.0f MB of rows per chunk, room %.0f MB)\n",
                             outer, outer ? "" : " does not fit, chunk by chunk", g, k2, p2.need / 1048576.0,
                             double(spans[0].second - spans[0].first) * per_token / 1048576.0, room / 1048576.0);
            }
        }
        if (planned && f_.cp->run.small_card && !all_res) {
            const size_t mtp_b = T > chunk && f_.mtp_cache ? f_.mtp_cache->stats().device_bytes : 0;
            const size_t fr = tqllm::prefill_add_sat(tqllm::prefill_add_sat(free_now(), mk_gpu_cache_bytes()), mtp_b);
            tqllm::count_short_chunk_scratch(plan, arena_req, sh, int(plan.chunk.tokens), fr, fr + banks_total - banks_total / 64);
        }
        size_t idx_resident = 0;
        const size_t idx_dev_rows = kv_host ? tqllm::flashnext::kv_plan_buffer_rows(kv_keep, kv_cards, chunk) : 0;
        if (S().model_) for (size_t l = 0; l <= S().model_->att.size(); ++l) {
            const auto & a = l < S().model_->att.size() ? S().model_->att[l] : S().model_->mtp_att;
            if (a.qsa) idx_resident += tqllm::prefill_index_bytes(l < S().model_->att.size() ? plan_cap : kv_cap(a, plan_cap), c.index_dim, 4, f_.mem_shape.kv_pos_bytes, idx_dev_rows);
        }
        const size_t kv_resident = tqllm::flashnext::ledger_resident_credit(
            plan_sized_context, S().model_ ? S().model_->kv_device_bytes() : 0, idx_resident, plan.need, std::max(plan.trunk_peak, plan.catchup_peak));
        if (tqllm::debug_on("mem")) std::fprintf(stderr, "LEDGER plan credit: %.0f MB of the need already allocated (K/V %.0f MB, indexer keys %.0f MB)\n",
                         kv_resident / 1048576.0, (S().model_ ? S().model_->kv_device_bytes() : 0) / 1048576.0, idx_resident / 1048576.0);
        tqllm::PrefillPlan ledger_plan = plan; ledger_plan.need -= kv_resident;
        const bool borrow_all = tqllm::flashnext::small_card_borrows_all_banks(
            f_.cp->run.small_card, all_res, T, chunk, f_.cp->run.tune.borrow == tqllm::BorrowMode::Auto);
        const bool mtp_clears_base = tqllm::flashnext::fp8_mtp_clears_before_admit(
            T > chunk, borrow_all, clear_mtp_for_resident, plan.release, bool(f_.mtp_cache));
        // Reclaim cached MongrelKV slabs only against the final sized ledger need (not the raw pre-sizing plan).
        reclaim_mk_gpu_cache_for_plan(ledger_plan.need, picked_no_borrow ? kNoBorrowHeadroom : 0u,
                                      mtp_clears_base ? mtp_live_all : 0u);
        const int fp8_tok = outer > 0 ? tqllm::flashnext::layer_outer_max_span(spans) : std::min(T, chunk);
        const bool stay_res = (picked_no_borrow || (!f_.cp->run.split && tb.borrow == tqllm::BorrowMode::Auto && (T <= chunk || all_res))) && plan.release == 0;
        const size_t raw_stg = (plan.chunk.staging == 0 && sh.expert_block_bytes > 0) ? 2 * sh.stage_half_bytes(std::max(1, tu.stage)) : 0;
        const size_t stg_borrow = raw_stg > tu.policy.staging_now ? raw_stg - tu.policy.staging_now : 0;
        tqllm::flashnext::Fp8AdmitInput ain{picked_no_borrow, stay_res, borrow_all, tb.borrow == tqllm::BorrowMode::Count, tb.borrow_count,
            f_.cp->run.small_card, all_res, free_now(), mtp_clears_base ? mtp_live_all : 0, banks_total, kNoBorrowHeadroom,
            stg_borrow, tu.policy.kv_inline_single_chunk, {}, f_.cp->fp8_prefill_config(fp8_tok, std::min(tb.sub, block), false, need_mtp && f_.mtp_cache)};
        if (!ain.picked_no_borrow && !ain.stay_resident && !ain.borrow_all && ain.borrow_count_mode)
            for (int l : f_.cache->banks_lru()) ain.bank_bytes_lru.push_back(f_.cache->bank_bytes(l));
        size_t fp8_headroom = 0;
        const auto fp8_plan = tqllm::flashnext::admit_fp8_prefill(ain, plan, ledger_plan, &fp8_headroom);
        f_.cp->rt.fp8_planned = true; f_.cp->rt.fp8_plan = fp8_plan;
        const auto fp8_act = tqllm::flashnext::fp8_pre_borrow_action(
            fp8_plan.mode, f_.cp->has_fp8(), f_.cp->has_fp8_tmp(),
            tqllm::flashnext::keep_prefill_buffers(f_.cp->run.unified_memory, free_now()),
            f_.cp->fp8_resident_bytes(), fp8_plan.res_budget);
        if (fp8_act == tqllm::flashnext::Fp8PreBorrowAction::ReleasePrefill) {
            ck(cudaDeviceSynchronize()); if (f_.cp->release_fp8_prefill() > 0) ++f_.cp->rt.kv_epoch; ck(tqllm::trim_device_pool());
        } else if (fp8_plan.mode != tqllm::flashnext::Fp8PrefillMode::Off && f_.cp->evict_fp8_res_to_plan()) {
            ck(tqllm::trim_device_pool());
        }
        const bool mtp_will_clear = tqllm::flashnext::fp8_settle_mtp_clear(
            T > chunk, borrow_all, clear_mtp_for_resident, bool(f_.mtp_cache), mtp_live_all, ain.free_now, plan, ledger_plan).mtp_will_clear;
        if (ledger_plan.release > 0u && mk_gpu_cache_bytes() > 0u) {
            reclaim_mk_gpu_cache_for_plan(ledger_plan.need, 0u, mtp_will_clear ? mtp_live_all : 0u);
            const size_t free_after_mk = tqllm::prefill_add_sat(free_now(), mtp_will_clear ? mtp_live_all : 0u);
            ledger_plan.release = ledger_plan.need > free_after_mk ? ledger_plan.need - free_after_mk : 0u;
        }
        f_.last_plan_diag_.ledger_plan_need = ledger_plan.need;
        if (tqllm::debug_on("mem")) std::fprintf(stderr, "LEDGER plan fp8: mode=%d headroom=%.0f MB add=%.0f MB peak=%.0f MB\n",
            int(fp8_plan.mode), fp8_headroom / 1048576.0, fp8_plan.add_bytes / 1048576.0, fp8_plan.peak_bytes / 1048576.0);
        f_.cp->rt.qsa_block = block;
        f_.cp->rt.sub_req = (!f_.cp->run.small_card && !f_.cp->run.tune.sub_set && all_res && free_now() >= (size_t(32) << 30))
            ? std::min(chunk, 4096) : block;
        if (!(m->gpu_prefill_prep_active() && cur_imgs.empty()))
            m->prepare_next(std::vector<int>(ids.begin() + P0, ids.begin() + chunk_end(P0, rows)));
        if (mtp_will_clear) {
            f_.mtp_cache->clear(); ++f_.cp->rt.bank_epoch;  // kept MTP graphs hold the old bank's pointers
        }
        // A lent bank comes back with the prompt tail's hot experts first, followed by its earlier decode-warmed set.
        S().borrowed_ = std::make_shared<tqllm::BorrowedExperts>();
        S().borrowed_->saved = banks().lent();
        auto loan = banks().loan_ops();
        loan.free_bytes = free_now;
        loan.refill = [this](int l, const std::vector<int> & top) {
            size_t tail_count = 0;
            if (S().model_)
                if (const auto it = S().model_->pf_refill_tail.find(l); it != S().model_->pf_refill_tail.end()) tail_count = it->second;
            static const bool phases = tqllm::debug_cstr("profile_req") != nullptr;
            return refill_layer_bank(l, top, tail_count, bool(f_.cp->run.split), true, phases) ? tqllm::BankReturn::Loaded : tqllm::BankReturn::Later;
        };
        auto ops = tqllm::borrow_ops(S().borrowed_, loan, [this](int l) { return f_.cache->bank_bytes(l); });
        // Reclaim MongrelKV GPU cache, GPU embeddings, kept-slot KV, FP8, and host gathers before refusing a short plan.
        ops.make_room = [this](size_t short_bytes) { make_prefill_room(short_bytes); };
        S().ledger_ = std::make_unique<tqllm::BankLedger>(std::move(ops)); S().refill_wait_free_ = 0;
        std::vector<int> bankless; for (int l = 0; l < c.layers; ++l) if (!f_.cache->bank_ready(l) && f_.cache->has_layout(l)) bankless.push_back(l);
        auto & ledger = *S().ledger_;
        const int borrow_epoch0 = f_.cp->rt.bank_epoch;
        tqllm::borrow_banks(ledger, ledger_plan, borrow_all ? tqllm::BorrowMode::All : f_.cp->run.tune.borrow, f_.cp->run.tune.borrow_count, bankless,
                            tqllm::borrow_spare_bytes(ledger_plan, f_.cp->run.small_card && !all_res));
        const size_t fp8_before_shrink = f_.cp->fp8_prefill_device_bytes();
        if (f_.cp->shrink_fp8_to_plan()) {
            ck(tqllm::trim_device_pool());
            ledger_plan.need = tqllm::prefill_add_sat(
                ledger_plan.need,
                tqllm::flashnext::fp8_shrink_need_delta(f_.cp->rt.fp8_plan.peak_bytes, fp8_before_shrink, f_.cp->fp8_prefill_device_bytes()));
        }
        kv_to_dev_keep = tqllm::flashnext::kv_to_device_keep_free(ledger_plan.need, written_host_kv, tu.workspace_bytes);
        S().plan_catchup_bytes_ = plan.catchup_peak;
        f_.cp->rt.trim_below = ledger.borrowed_bytes() + (f_.mtp_cache ? f_.mtp_cache->peak_device_bytes() : 0) + (size_t(512) << 20);
        for (const auto & [l, k] : banks().take_lent()) ledger.adopt(l);
        const auto & borrowed = ledger.borrowed_layers();
        S().model_->pf_borrowed.assign(size_t(c.layers), 0);
        if (!borrowed.empty() && f_.cp->rt.bank_epoch == borrow_epoch0) ++f_.cp->rt.bank_epoch;
        for (int l : borrowed) S().model_->pf_borrowed[size_t(l)] = 1;
        if (all_res && mtp_all_res && borrowed.empty()) f_.cp->rt.prefill_stage = -1;
        if (bounded_need && borrowed.empty())
            std::fprintf(stderr, "tqllm: prefill of %d tokens, every expert resident: needs %.0f MB, %.0f MB free, no bank lent\n",
                         T, bounded_need / 1048576.0, free_now() / 1048576.0);
        else if (!borrowed.empty() || tqllm::debug_on("mem")) {
            int nchunks = plan.chunks; size_t stream_bytes = plan.host_copies;
            if (turn && !turn_fast) {
                nchunks = 0; int lm_chunks = 0;
                const int pc = turn_piece_chunk(starts, P0, P, grid, chunk);
                for (int b = P0, e; b < P; b = e) { e = turn_chunk_end(starts, b, P, pc); ++nchunks; if (e - b >= kTurnShort) ++lm_chunks; }
                if (!outer) stream_bytes = plan.host_copies / size_t(std::max(1, plan.chunks)) * size_t(lm_chunks);
            }
            const bool hint_fast = !noted_change && tqllm::turn_fast_hint_worth_noting(turn && !turn_fast, turn_unread_splits(starts, P0), size_t(T));
            std::fprintf(stderr, "tqllm: prefill of %d tokens in %d chunks of %d%s: needs %.0f MB (chunk %.0f, catch-up %.0f), released %zu expert banks (%.0f MB), %.0f MB free, %.1f %s%s\n",
                         T, nchunks, chunk, heads_parked ? " (heads parked)" : "", plan.need / 1048576.0, plan.trunk_peak / 1048576.0, plan.catchup_peak / 1048576.0, borrowed.size(),
                         ledger.borrowed_bytes() / 1048576.0, free_now() / 1048576.0, stream_bytes / 1e9, tqllm::prefill_expert_stream_label(), hint_fast ? " (exact turn chunks; --turn-chunks fast reads in plain chunks)" : "");
        }
    };
    bool host_res = false, kv_inline = false;
    int step_rows = 0;
    using pclk = std::chrono::steady_clock; double trunk_ms = 0, mtp_ms = 0; pclk::time_point p0;
    auto lap = [&](double & acc, pclk::time_point & t) { if (!kPrefillLog) return; ck(cudaDeviceSynchronize()); const auto u = pclk::now();
                                                         acc += std::chrono::duration<double, std::milli>(u - t).count(); t = u; };
    auto mem_note = [&](const char * at) {
        if (tqllm::debug_on("mem")) ledger(at);
        if (kPrefillLog) { ck(cudaDeviceSynchronize());
            std::fprintf(stderr, "tqllm: prefill +%.2f s %s\n", std::chrono::duration<double>(pclk::now() - p0).count(), at); }
    };
    auto & run = checkpoint.run; const bool head = run.head_here();
    const bool mtp_lm = f_.mtp_cache != nullptr;
    int kept[2] = {gsnap, bsnap}, taken[2] = {0, 0};
    auto prepare_cuts = [&](DecodeModel & dm, int b, int e) {
        dm.state_cuts.clear(); dm.cut_calls = 0; dm.cut_fired[0] = dm.cut_fired[1] = 0;
        for (int w = 0; w < 2; ++w) if (kept[w] > b && kept[w] < e) dm.state_cuts.push_back({kept[w] - b, w});
        if (!dm.state_cuts.empty()) dm.on_state_cut = [this](int l, int w) { take_kept(S(), w, l); };
    };
    std::vector<int> first_tokens;
    std::optional<DecodeModel::HostPrep> first_prep;
    auto setup = [&] {
        reserve_banks();
        host_res = T > chunk;
        // The head writes MTP K/V while each trunk chunk's residuals are still on the device.
        kv_inline = need_mtp && head && mtp_lm && chunk >= kLayerMajorChunkMin;
        step_rows = prompt_step_rows(turn, live, P0 ? S().snap_rows_ : 0, T, chunk);
        f_.cp->rt.qsa_ms = 0; p0 = pclk::now();
        mem_note("banks borrowed"); stamp("plan + banks borrowed");
        if (two_rank_single_slot && heads_parked && !host_res) { checkpoint.unpark_heads(); heads_parked = 0; }
        if (const size_t back = (turn ? turn_lm : kv_back_for_prompt(T, chunk))
                                    ? S().model_->kv_to_device(kv_to_dev_keep.value_or(tu.workspace_bytes))
                                    : 0)
            std::fprintf(stderr, "tqllm: attention KV: %.0f MB back on the device for this prompt\n", back / 1048576.0);
        if (host_res) {
            if (S().ledger_ && !S().ledger_->borrowed_layers().empty() && f_.mtp_cache) {
                f_.mtp_cache->clear(); ++f_.cp->rt.bank_epoch;
            }
            if (need_mtp && tqllm::flashnext::prefill_residuals_on_host(head, chunk) && f_.res_host_cap < size_t(T) * W) {
                if (f_.res_host) ck(cudaFreeHost(f_.res_host));
                f_.res_host = nullptr; f_.res_host_cap = 0;
                ck(tqllm::pin_host(reinterpret_cast<void **>(&f_.res_host), size_t(T) * W * sizeof(float)));
                f_.res_host_cap = size_t(T) * W;
            }
        }
        mem_note("residual host buffer ready"); stamp("KV + residual host buffer ready");
        if ((turn ? turn_lm : T >= 256) && chunk >= 256) arena_resize(arena_req);  // layer-major prefill; decode shrinks it again
        g_arena_overflow.reset();
        stamp("KV + arena ready");
        mem_note("prefill arena ready");
        S().model_->keep_embeddings = kv_inline && T <= tqllm::flashnext::kKeptEmbeddingsMax && (host_res || T >= kLayerMajorChunkMin) && (!checkpoint.gpu_embd() || !cur_imgs.empty());
        S().model_->prompt_emb.clear();  // indexed relative to P0
        if (S().model_->keep_embeddings) S().model_->prompt_emb.alloc(size_t(T) * size_t(c.hidden), P0);
        f_.last_plan_diag_.prompt_emb_floats = S().model_->prompt_emb.size();
        if (two_rank_single_slot) {
            auto * m = S().model_.get();
            const int e = chunk_end(P0, step_rows);
            first_tokens.assign(ids.begin() + P0, ids.begin() + e);
            first_prep.emplace(m->take_prep(first_tokens));
            if (e < P) m->prepare_next(std::vector<int>(ids.begin() + e, ids.begin() + chunk_end(e, step_rows)));
            prepare_cuts(*m, P0, e);
        }
    };
    // the two-rank one-sequence path votes in prepare(); any other layer split votes here, before the first forward (#203)
    if (split && !two_rank_single_slot)
        tqllm::flashnext::agree_split_setup([split](int & ok) { DecodeModel::split_min(*split, &ok); }, setup);
    else prepare(setup);
    // tokens per MTP catch-up batch (each needs topk unique MTP slots)
    // a cache holding every expert takes any width (the whole chunk: grouped GEMM path); else unique experts <= slots
    const int cw = !f_.mtp_cache ? 1
        : (f_.mtp_cache->slots() >= checkpoint.config.experts
           ? chunk
           : std::max(1, std::min(16,
                                  f_.mtp_cache->slots() / checkpoint.config.topk)));
    // the catch-up runs the MTP layer layer-major in 1024-position pieces
    auto catch_up = [&](int b, int e, const float * res) {  // res: residual rows b..e-1 on the device
        if (mtp_lm && chunk >= 256 && e - b >= 256) {  // layer-major MTP straight from the chunk's rows
            const int piece = tqllm::flashnext::mtp_piece_tokens(e - b);
            for (int q = b; q < e; q += piece) {
                const int qe = std::min(e, q + piece); std::vector<int> toks;
                for (int i = q; i < qe; ++i) toks.push_back(i + 1 < P ? ids[i + 1] : S().out_[0]);
                if (g_arena) g_arena->used = 0;
                S().d1_ = S().model_->mtp_prefill(toks, res + size_t(q - b) * W);
            }
            return;
        }
        for (int q = b; q < e; q += cw) {
            std::vector<int> toks;
            for (int i = q; i < std::min(e, q + cw); ++i) toks.push_back(i + 1 < P ? ids[i + 1] : S().out_[0]);
            if (g_arena) g_arena->used = 0;  // the catch-up only reads persistent residual rows
            S().d1_ = S().model_->mtp_batch(toks, res + size_t(q - b) * W, q + 1);
        }
    };
    const bool dfl = tqllm::mhsp_prefill_uses_dflash(mk_active, tqllm::flashnext::request_uses_dflash(f_.drafter && f_.dfl_feat, bool(f_.mtp_cache), S().temp_));
    // hold the first streamed token until post-prompt KV moves and bank refills finish so decode does not stall at token 1
    const bool hold_first = host_res || (!run.split && S().ledger_ && S().ledger_->borrowed_total() > 0);
    const bool late_first = split_first_token_late(run.head_only, host_res);
    auto first_token = [&](const float * row) {
        if (const char * dp = tqllm::debug_cstr("resdump"); dp && *dp && head) {  // debug: the first token's logits beside the residual dump (fn_step.cpp)
            const auto lg = checkpoint.head_logits_device(row, 1);
            if (FILE * f = std::fopen((std::string(dp) + ".logits").c_str(), "wb")) { std::fwrite(lg.data(), 4, lg.size(), f); std::fclose(f); }
        }
        std::vector<int> t = head ? pick(row, 1, nullptr, 0) : std::vector<int>(1);  // output index 0
        if (late_first) { if (head) S().out_.push_back(t[0]); return; }  // sent after every rank's refill, below
        if (run.head_only) {
            int buf[64] = {t[0]};
            DecodeModel::split_from_last(*run.split, buf, 64);
            t[0] = buf[0];
        }
        S().out_.push_back(t[0]);
        if (first_token_hook_ && !hold_first) first_token_hook_();
    };
    if (dfl) { S().model_->cap_layers = &f_.drafter->target_layers(); S().model_->cap_out = f_.dfl_feat->p; S().model_->cap_stride = f_.drafter->features(); S().model_->cap_skip = 0; S().model_->cap_next_attn_mix = f_.drafter->next_attn_mix(); }
    else if (f_.drafter) { S().model_->cap_layers = nullptr; S().model_->cap_out = nullptr; S().model_->cap_skip = 0; S().model_->cap_next_attn_mix = false; }  // an MTP request: no capture
    std::unique_ptr<Device<float>> last_res;  // kv_inline: the prompt's last residual row, for its MTP layer after the trunk
    // a multi-chunk prompt's forwards (its 64-row snapshot tail too) take the split's pipelined send (pipelined_forward)
    struct PromptChunks { DecodeModel & m; PromptChunks(DecodeModel & d, bool on) : m(d) { m.prompt_chunks = on; } ~PromptChunks() { m.prompt_chunks = false; } }
        prompt_chunks{*S().model_, run.split && run.head_only && host_res};
    // after a chunk's trunk: the first token, the MTP layer's K/V, the host residual copy, the snapshot
    // the kept states this read takes (0: none); their old positions go now (the buffers stay for reuse), so a read that
    // stops part way leaves none of them half-written behind a valid position
    if (kept[0]) { S().grid_seq_.clear(); S().grid_snap_ = 0; }
    if (kept[1]) { S().block_seq_.clear(); S().block_snap_ = 0; }
    // resumed exactly at the kept grid boundary (turn_grid_keep): the restored state, before any row is read, is that one
    if (kept[0] && kept[0] == P0) { take_kept(S(), 0, -1); taken[0] = 1; }
    auto after_chunk = [&](int b, int e, const Device<float> * rows, pclk::time_point tl) {
        if (e == P && (heads_parked || kv_inline)) {  // picked after the trunk buffers go and the heads are back, or after the K/V catch-up below
            PersistentAlloc keep; last_row = std::make_unique<Device<float>>(size_t(c.hidden));
            ck(cudaMemcpyAsync(last_row->p, rows->p + size_t(e - b - 1) * c.hidden, size_t(c.hidden) * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
        } else if (e == P) first_token(rows->p + size_t(e - b - 1) * checkpoint.config.hidden);
        if (kv_inline) {
            // the MTP layer's keys / values for this chunk's rows, from the trunk's rows still on the device (no host round
            // trip); the next tokens' embeddings from the trunk's prep. At a chunk boundary the next token's row has not
            // been copied to prompt_emb yet. Gather a text token or use the already available visual row there.
            // The prompt's last position (next token = the first output) runs the whole MTP layer after the trunk.
            const auto & pemb = S().model_->prompt_emb; const size_t hd = size_t(c.hidden);
            const int ke = std::min(e, P - 1), split = e < P ? e - 1 : ke;
            const float * res = S().model_->res_keep->p;
            auto toks = [&](int x, int y) { return std::vector<int>(ids.begin() + x + 1, ids.begin() + y + 1); };
            if (g_arena) g_arena->used = 0;
            if (split > b) {
                const float * emb = (pemb.pos0 == P0 && pemb.size() == size_t(T) * hd && b >= P0)
                    ? pemb.data() + size_t(b + 1 - P0) * hd : nullptr;
                S().model_->mtp_kv_prefill(toks(b, split), res, b + 1, emb);
            }
            if (ke > split) {
                if (g_arena) g_arena->used = 0;
                const auto & dm = *S().model_;
                const float * emb = image_embedding_at(dm.img_rows, dm.img_emb, hd, e);
                S().model_->mtp_kv_prefill(toks(split, ke), res + size_t(split - b) * W, e, emb);
            }
            if (e == P) {
                PersistentAlloc keep; last_res = std::make_unique<Device<float>>(size_t(W));
                ck(cudaMemcpyAsync(last_res->p, res + size_t(P - 1 - b) * W, size_t(W) * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
                if (!heads_parked) { first_token(last_row->p); last_row.reset(); }
            }
            lap(mtp_ms, tl);
        }
        stamp("first token picked");
        if (host_res && need_mtp && head && !kv_inline && f_.mtp_cache) ck(cudaMemcpyAsync(f_.res_host + size_t(b - P0) * W, S().model_->res_keep->p, size_t(e - b) * W * sizeof(float), cudaMemcpyDeviceToHost, nullptr));
        if (host_res) mem_note("chunk done");
        else if (need_mtp && head && !kv_inline && f_.mtp_cache) { catch_up(b, e, S().model_->res_keep->p); lap(mtp_ms, tl); }
        for (int w = 0; w < 2; ++w) if (kept[w] && e == kept[w]) { take_kept(S(), w, -1); taken[w] = 1; }
        if (e == snap) take_snapshot(S());
        tqllm::prefill_completed(nullptr, uint32_t(e), uint32_t(P), uint32_t(P0));  // P0: the prompt cache's reused tokens (monitor)
    };
    int b0 = P0;
    for (int g0 = 0; g0 < outer; g0 += outer_group) {
        std::vector<std::vector<int>> toks; const int g1 = std::min(outer, g0 + outer_group);
        for (int i = g0; i < g1; ++i) toks.emplace_back(ids.begin() + spans[size_t(i)].first, ids.begin() + spans[size_t(i)].second);
        auto tl = pclk::now();
        S().model_->step_outer(toks, [&](size_t i, const Device<float> & rows) {
            const auto & sp = spans[size_t(g0) + i]; lap(trunk_ms, tl); after_chunk(sp.first, sp.second, &rows, tl); });
        b0 = spans[size_t(g1) - 1].second;
    }
    bool stepped = false;  // turn: a short chunk ran as decode steps since the last layer-major chunk
    bool tail_refilled = false;
    bool kv_moved = false;  // kv_make_room moved pages of this prompt; local: a prompt that ends with an error leaves nothing for the next one
    bool kv_planned = false;  // the K/V rows this prompt keeps on the device are set (#241)
    int largest_piece = 0;
    if (host_res && kv_host) for (int b = b0, e; b < P; b = e) { e = chunk_end(b, step_rows); largest_piece = std::max(largest_piece, e - b); }
    for (int b = b0, e = 0; b < P; b = e) {
        e = chunk_end(b, step_rows);
        // decode steps build the banks of lent layers from the memory the plan had counted for its layer-major chunks
        // (3090, a cold 15K chat read: the next chunk out of memory, 27 MiB free): they go again before the next one, as
        // the refill releases a bank built mid-prompt (refill_rebuilds)
        if (turn && e - b >= kTurnShort && stepped && S().ledger_) {
            for (int l : S().ledger_->borrowed_layers()) if (f_.cache->bank_ready(l)) f_.cache->release_bank(l);
            ck(cudaDeviceSynchronize()); ck(tqllm::trim_device_pool());
        }
        // trailing short turn piece (e.g. <|im_start|>assistant\n after a layer-major user turn): release layer-major
        // prefill scratch, move old KV to host, and refill lent banks BEFORE decode-stepping the tail so it runs on the
        // refilled banks instead of building temporary small banks only to tear them down right after
        if (turn && e - b < kTurnShort && !host_res && b > b0 && !tail_refilled) {
            bool later_lm = false;
            for (int b2 = e, e2; b2 < P && !later_lm; b2 = e2) { e2 = chunk_end(b2, step_rows); later_lm = e2 - b2 >= kTurnShort; }
            if (!later_lm) {
                S().model_->release_prefill(); arena_resize(f_.arena_decode);
                if (b >= 256) move_kv_to_host_and_regrow(false);
                if (S().model_) S().model_->sync_refill_counts(*f_.cache);
                const bool pending_catchup = host_res && !kv_inline && need_mtp && head && f_.mtp_cache;
                refill_borrowed(pending_catchup);
                tail_refilled = !pending_catchup;
            }
        }
        // decode-step chunk: the MTP bank comes back before it builds the lent banks (restore_mtp_before_step_chunk);
        // require an actually lent trunk bank so Pass-2 resident no-borrow prompts (release == 0, MTP dropped for 4K/8K
        // headroom) do not prematurely upload MTP while persistent prefill buffers are still live.
        if (tqllm::flashnext::restore_mtp_before_step_chunk(e - b,
                tqllm::ledger_has_lent_banks(S().ledger_.get()), true) && restore_mtp_bank())
            std::fprintf(stderr, "tqllm: MTP bank restored before the %d-token decode-step piece\n", e - b);
        stepped = turn && e - b < kTurnShort ? true : e - b >= kTurnShort ? false : stepped;
        auto tl = pclk::now();
        // a short piece while the banks are lent builds them beside the prefill's buffers: they leave the refill's keep free,
        // the step's own buffers come after them (#410: 25 MB were left on a 3090, and the next buffer did not fit)
        struct BuildKeep {
            tqllm::MixedExpertCache * c;
            ~BuildKeep() { if (c) c->set_build_keep(0); }
        } build_keep{e - b < kTurnShort && S().ledger_ && S().ledger_->state() == tqllm::BankLedger::State::Borrowed ? f_.cache.get() : nullptr};
        if (build_keep.c)
            build_keep.c->set_build_keep(tqllm::prefill_add_sat(
                tqllm::flashnext::bank_tier_keep_bytes(
                    f_.cp->run.small_card, slots_.size() == 1 && f_.slots >= f_.cp->config.experts && !f_.drafter),
                pending_mtp_reserve(f_.mtp_cache.get(), f_.cp->config.layers, f_.mtp_bank_bytes)));
        auto & dm = *S().model_;  // a kept state inside this chunk is taken while its layers run (prefill_layer)
        struct DflCapReset {
            DecodeModel & m; __nv_bfloat16 * restore_out;
            ~DflCapReset() { m.cap_skip = 0; m.cap_out = restore_out; }
        } dfl_cap_reset{dm, dfl ? f_.dfl_feat->p : nullptr};
        if (dfl) {
            const auto sl = tqllm::flashnext::dfl_capture_slice(b, e, P, !run.split ? f_.drafter->ring() : 0, int(f_.dfl_feat_rows));
            dm.cap_out = sl.active ? f_.dfl_feat->p : nullptr; dm.cap_skip = sl.skip;
        }
        std::unique_ptr<Device<float>> rows;
        if (first_prep) {
            rows = dm.step(first_tokens, nullptr, &*first_prep);
            first_prep.reset();
        } else {
            const std::vector<int> next(ids.begin() + e, ids.begin() + (e < P ? chunk_end(e, step_rows) : P));
            prepare_cuts(dm, b, e);
            rows = dm.step(std::vector<int>(ids.begin() + b, ids.begin() + e), &next);
        }
        for (const auto & [off, w] : dm.state_cuts) taken[w] = dm.cut_calls > 0 && dm.cut_fired[w] == dm.cut_calls;
        dm.state_cuts.clear(); dm.on_state_cut = nullptr;
        const bool inj_dfl = dfl && head && dm.cap_out;
        if (inj_dfl && e < P) {
            f_.drafter->select_sequence(cur_);
            f_.drafter->inject(f_.dfl_feat->p, (e - b) - dm.cap_skip, uint32_t(b + dm.cap_skip));
        }
        lap(trunk_ms, tl);
        if (req_log) std::fprintf(stderr, "tqllm: req chunk [%d, %d)\n", b, e);
        stamp("step returned");
        after_chunk(b, e, rows.get(), tl);
        if (inj_dfl && e == P) {
            f_.drafter->select_sequence(cur_);
            f_.drafter->inject(f_.dfl_feat->p, (e - b) - dm.cap_skip, uint32_t(b + dm.cap_skip));
        }
        // #241: the K/V rows this prompt keeps on the device, set once its largest chunk has run (kv_plan_due; as a
        // rule the first): every chunk buffer is at
        // its peak (the pool keeps its high-water blocks) and the K/V buffers hold the decode share, so the free memory
        // beyond the kernels' own scratch (the sized plan's workspace, select_prefill_reserve_bytes: the chunk choice's
        // 2 GB admission term left 1.5 GB of it unused here) is the room more rows can take, up to the whole request. The plan's chunk terms (and so the chunk, the block and the text) are left as chosen; the plan counts
        // about 2.5 GB more than a 119K prompt's chunk allocates on a 16 GB card, which kept 54K of its rows on the host.
        const size_t kv_headroom = tqllm::flashnext::select_prefill_reserve_bytes(
            f_.cp->run.tune.reserve_set, f_.cp->run.tune.reserve_mb, P0 + T > sparse_from_plan, tqllm::has_mma_m16n8());
        if (host_res && kv_host && !kv_planned && e < P && slots_.size() == 1 && tqllm::kv_plan_due(e - b, largest_piece)) {
            kv_planned = true;
            size_t round_bytes = 0;
            const auto held = S().model_->kv_held(round_bytes);
            const size_t cap = size_t(std::max(0, S().model_->kv_capacity)), fr = free_now();
            const size_t share = std::min(cap, kv_init_device_rows(*f_.cp, cap, kv_keep));
            const size_t want = std::min(cap, size_t(P) + size_t(count));
            const size_t spare = fr > kv_headroom ? fr - kv_headroom : 0;
            f_.cp->rt.kv_plan_rows = tqllm::flashnext::kv_plan_device_rows(want, share, spare, held, round_bytes);
            S().model_->apply_kv_plan_rows();
            if (tqllm::debug_on("mem") || tqllm::debug_on("fn_prefill_log"))
                std::fprintf(stderr, "tqllm: K/V plan: %zu of %zu request rows on the device (share %zu; %.0f MB held, %.0f MB free, %.0f MB kernel headroom)\n",
                             kv_init_device_rows(*f_.cp, cap, kv_keep), want, share, S().model_->kv_device_bytes() / 1048576.0, fr / 1048576.0, kv_headroom / 1048576.0);
        }
        // Old K/V goes to host memory only once the next chunk's rows pass the share the plan gave this request (kv_plan_rows),
        // and then only the pages that chunk needs (#538): a request the device holds keeps every row there and reads none
        // over PCIe (#241, 54.9 -> 44 s at 119K on a 16 GB card). Without a measured share (several sequences): the plan's rows.
        const int next_end = e < P ? chunk_end(e, step_rows) : P;
        if (host_res && kv_host && size_t(e) > 2 * kv_keep && e < P &&
            size_t(next_end) > kv_init_device_rows(*f_.cp, size_t(S().model_->kv_capacity), kv_keep)) {
            const bool had_any_host = std::any_of(S().model_->att.begin(), S().model_->att.end(),
                [](const auto & a) { return a.k && a.k->vmm && (a.k->any_host() || a.v->any_host()); });
            const size_t share = kv_init_device_rows(*f_.cp, size_t(S().model_->kv_capacity), kv_keep);
            const size_t most = f_.cp->rt.kv_plan_rows ? share : tqllm::flashnext::kv_plan_buffer_rows(kv_keep, kv_cards, chunk);
            const bool moved = tqllm::flashnext::kv_chunk_moves(size_t(e), size_t(next_end), share, kv_keep, kv_cards) &&
                               S().model_->kv_make_room(size_t(next_end), most, free_now(), kv_headroom) > 0;
            kv_moved = kv_moved || moved;
            if (moved && !had_any_host) ++f_.cp->rt.kv_epoch;
            S().model_->ensure_kv_tail_on_device(std::min(S().model_->kv_capacity, next_end));
        }
    }
    S().model_->prompt_chunks = false;
    if (dfl) { S().model_->cap_out = f_.dfl_feat->p; S().model_->cap_skip = 0; }
    if (run.split) DecodeModel::split_release_staging();
    if (host_res) {
        mem_note("after trunk prefill");
        // the trunk buffers go first: the MTP bank (650 MB) needs their room (keeping them OOMed the bank upload at 140 slots)
        S().model_->release_prefill(); S().model_->pf_borrowed.clear();
        if (heads_parked) { checkpoint.unpark_heads(); if (f_.drafter) f_.drafter->invalidate_graphs(); heads_parked = 0; first_token(last_row->p); last_row.reset(); }
        mem_note("prefill buffers released");
        if (tqllm::debug_cstr("profile_req")) std::fprintf(stderr, "tqllm: req +%.3f s buffers released\n", std::chrono::duration<double>(pclk::now() - p0).count());
        auto tl = pclk::now();
        if (kv_inline) {
            if (g_arena) g_arena->used = 0;
            draft_noise(1); S().d1_ = S().model_->mtp_batch({S().out_[0]}, last_res->p); last_res.reset();
            S().model_->release_prefill();
            S().model_->prompt_emb.clear(); S().model_->keep_embeddings = false;
        } else if (need_mtp && head && f_.mtp_cache) {
            // Stage a whole number of catch-up batches from each chunk boundary.
            const int rb = cw * std::max(1, 256 / cw);
            std::unique_ptr<Device<float>> res;
            { PersistentAlloc keep; res = std::make_unique<Device<float>>(size_t(rb) * W); }
            for (int b = P0; b < P; b += chunk)
                for (int q = b, e = std::min(P, b + chunk); q < e; q += rb) {
                    const int qe = std::min(e, q + rb);
                    ck(cudaMemcpyAsync(res->p, f_.res_host + size_t(q - P0) * W, size_t(qe - q) * W * sizeof(float), cudaMemcpyHostToDevice, nullptr));
                    catch_up(q, qe, res->p);
                }
        }
        lap(mtp_ms, tl);
        mem_note("after MTP catch-up");
        if (tqllm::debug_cstr("profile_req")) std::fprintf(stderr, "tqllm: req +%.3f s after MTP catch-up\n", std::chrono::duration<double>(pclk::now() - p0).count());
    }
    g_arena_overflow.last_prompt = g_arena_overflow.high.load();
    if (tqllm::debug_on("mem")) std::fprintf(stderr, "LEDGER scratch past the arena: %.0f MB\n", g_arena_overflow.last_prompt.load() / 1048576.0);
    if (kPrefillLog) std::fprintf(stderr, "tqllm: prefill %d tokens %.1f s: trunk %.1f s (QSA %.1f s), MTP catch-up %.1f s\n", P,
        std::chrono::duration<double>(pclk::now() - p0).count(), trunk_ms / 1000, f_.cp->rt.qsa_ms / 1000, mtp_ms / 1000);
    if (!host_res && kv_inline) {  // a turn prompt in one chunk: the whole MTP layer for its last position
        if (g_arena) g_arena->used = 0;
        draft_noise(1); S().d1_ = S().model_->mtp_batch({S().out_[0]}, last_res->p); last_res.reset();
    }
    if (mk_active && need_mtp) {
        require(tqllm::mhsp_mtp_offset_invariant_ok(
                    S().mk_guard_.injected_prefix_end(), S().model_->position, S().model_->mtp_att.len, T),
                "mongrel_kv_invalid: MHSP suffix MTP offset invariant violated after prefill");
        S().mk_mtp_floor_ = S().model_->mtp_att.len;
    }
    if (!tail_refilled && !host_res && (turn ? turn_lm : T >= 256) && chunk >= 256) S().model_->release_prefill();
    else if (tail_refilled && f_.cp->fp8_device_bytes() > 0) {
        ck(cudaDeviceSynchronize());
        if (f_.cp->release_fp8_if_needed(tqllm::flashnext::keep_prefill_buffers(f_.cp->run.unified_memory, free_now())) > 0) ++f_.cp->rt.kv_epoch;
    }
    S().model_->prompt_emb.clear(); S().model_->keep_embeddings = false;
    record_mtp_diag();
    const bool arena_grew = f_.arena.size > f_.arena_decode;
    arena_resize(f_.arena_decode);
    if (host_res || arena_grew || P >= 256) trim_default_mempool();
    f_.arena.high = 0;  // decode high-water from here (LEDGER decode of: arena high)
    // the prompt's K/V share ends with its prefill: decode keeps the decode share (its unwritten pages go back now, the
    // written ones with kv_to_host below), so the bank refill gets the memory the prefill's K/V held
    if (f_.cp->rt.kv_plan_rows) { f_.cp->rt.kv_plan_rows = 0; if (S().model_) S().model_->apply_kv_plan_rows(); }
    if (P >= 256 && !tail_refilled) {  // long prompt: the old K/V rows to host memory, the refill below takes the freed device memory
        move_kv_to_host_and_regrow(kv_moved);
        // the reply's rows within the decode share stay on the device before the refill takes the freed memory; rows past
        // this request's own (prompt + reply + a verify block) are never written by it (#241 round 3)
        if (kv_host && S().model_)
            S().model_->ensure_kv_tail_on_device(tqllm::flashnext::request_rows_end(P, count, f_.drafts, S().model_->kv_capacity));
    }
    // a long prompt's prefill slices grew the shared gather rows: back to the decode size before the refill takes the memory
    if (const size_t fr = shrink_shared_host_gather(*f_.cp, tqllm::flashnext::qsa_gather_rows(tqllm::flashnext::kQsaGatherDecodeQueries)))
        if (tqllm::debug_on("mem")) std::fprintf(stderr, "tqllm: host K/V gather rows back to the decode size: %.0f MB freed\n", fr / 1048576.0);
    if (const size_t fr = f_.cp->shrink_fp8_x()) {  // and the FP8 activation rows the prompt's projections grew
        ++f_.cp->rt.kv_epoch;
        if (tqllm::debug_on("mem")) std::fprintf(stderr, "tqllm: FP8 activation rows back to the start size: %.0f MB freed\n", fr / 1048576.0);
    }
    if (S().model_) S().model_->make_host_kv_gathers(kv_moved);  // decode's host K/V gathers, before the refill below takes the memory
    stamp("before the bank refill"); if (tqllm::debug_on("mem")) ledger("before the bank refill");
    if (S().model_) S().model_->sync_refill_counts(*f_.cache);
    refill_borrowed(); f_.cp->rt.trim_below = SIZE_MAX;
    stamp("banks refilled");
    if (turn && turn_fast && P >= 2048 && tqllm::flashnext::qsa_scratch_rows(17, f_.cp->rt.kv_capacity, tqllm::device_free_bytes()) > 17)
        (void) shared_qsa_scratch(*f_.cp, tqllm::flashnext::kTurnFastStep, 4, 2048);  // the next turn's, built now
    // a rank done before the last one: every queued expert now, on the drip stream, before it waits for the others below
    if (split_drain_refill(run.head_only, host_res, head)) { f_.cache->drip_refill(SIZE_MAX / 4); stamp("refill queue issued"); }
    // a kept state counts only when every layer took it, on every rank (agreed here: a rank that finished its layers
    // first does its post-prompt work before waiting for the others)
    for (int w = 0; w < 2; ++w) if (kept[w]) {
        int ok = taken[w];
        if (run.split) DecodeModel::split_min(*run.split, &ok);
        if (!ok) { if (w) S().drop_block(); else S().drop_grid(); kept[w] = 0; }
    }
    gsnap = kept[0]; bsnap = kept[1];
    if (late_first) {
        int buf[64] = {head ? S().out_[0] : 0};
        DecodeModel::split_from_last(*run.split, buf, 64);
        if (!head) S().out_.push_back(buf[0]);
        stamp("first token sent");
    }
    if (tqllm::debug_on("mem")) ledger("banks refilled");
    S().model_->set_spec(true);
    ck(cudaDeviceSynchronize()); S().t_decode_ = std::chrono::steady_clock::now();
    if (hold_first && first_token_hook_ && !S().out_.empty()) first_token_hook_();
    if (tqllm::debug_on("mem")) { S().stats_at_decode_ = f_.cache->stats(); if (f_.mtp_cache) S().mtp_stats_at_decode_ = f_.mtp_cache->stats(); }
    S().prefill_us_ = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(S().t_decode_ - S().t_begin_).count());
    if (profiling) ck(cudaProfilerStop());
    if (f_.cold_cache) S().cold_at_decode_ = f_.cold_cache->stats();
    if (f_.cold_store) S().cold_store_at_decode_ = f_.cold_store->stats();
    if (f_.cold_fetch_queue) S().cold_fetch_at_decode_ = f_.cold_fetch_queue->stats();
    if (f_.cp->rt.profile_decode_req) ck(cudaProfilerStart());
    if (g_arena && tqllm::debug_cstr("arena")) std::fprintf(stderr, "tqllm: prefill %d tokens, arena high %.0f MB of %.0f\n", P, g_arena->high / 1048576.0, g_arena->size / 1048576.0);
    S().done_ = int(S().out_.size()) >= S().generate_ || is_eos(S().out_.back());
    S().last_step_misses_ = 0;
    if (caching() && !mk_active) { S().seq_ = ids; S().imgs_ = cur_imgs; S().snap_ = snap ? snap : keep_snap; if (snap || snap_at_start) S().snap_rows_ = step_rows; }
    if (caching() && !mk_active && gsnap) { S().grid_seq_ = ids; S().grid_imgs_ = cur_imgs; S().grid_snap_ = gsnap; }
    if (caching() && !mk_active && bsnap) { S().block_seq_ = ids; S().block_imgs_ = cur_imgs; S().block_snap_ = bsnap; }
    // Both ranks must finish prefill before either can start the next lockstep operation.
    agree_split_prefill_phase(two_rank_single_slot, nullptr, agreed_failure);
}

void FlashNextEngine::move_kv_to_host_and_regrow(bool make_gathers) {
    using kclk = std::chrono::steady_clock; const auto k0 = kclk::now();
    const bool had_any_host = std::any_of(S().model_->att.begin(), S().model_->att.end(),
        [](const auto & a) { return a.k && a.k->vmm && (a.k->any_host() || a.v->any_host()); });
    if (const size_t freed = S().model_->kv_to_host(SIZE_MAX, !had_any_host)) {
        if (!had_any_host) ++f_.cp->rt.kv_epoch;
        std::fprintf(stderr, "tqllm: attention KV: %.0f MB of old positions moved to host memory in %.0f ms\n", freed / 1048576.0,
                     std::chrono::duration<double, std::milli>(kclk::now() - k0).count());
        if (make_gathers) S().model_->make_host_kv_gathers(true);
        const size_t rk = f_.cp->run.small_card
            ? tqllm::flashnext::bank_tier_keep_bytes(true, slots_.size() == 1 && f_.slots >= f_.cp->config.experts && !f_.drafter)
            : (size_t(768) << 20);
        const std::vector<int> skip = S().ledger_ ? S().ledger_->borrowed_layers() : std::vector<int>{};
        if (slots_.size() == 1) (void) banks().regrow(rk, skip);
    }
}

}  // namespace tqllm::flashnext
