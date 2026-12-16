#include "ds41_cuda_impl.hpp"
#include "ds41_dspark.hpp"

#include "common_kernels.cuh"
#include "device_caps.hpp"
#include "ds41_kernels.cuh"
#include "graph_capture.hpp"
#include "moe_common.cuh"
#include "prefill_observer.hpp"
#include "quant_kernels.cuh"
#include "stacked_experts.hpp"
#include "tp_comm.hpp"

#include <algorithm>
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

// Between requests: refill the lent banks for at most kDs41IdleDrainMs (the server holds the generation lock meanwhile,
// so a request arriving now waits at most that long); what is left drips in during the next decode.
void Ds41Cuda::drain_idle() {
    if (unusable) return;
    const auto start = Clock::now();
    const size_t budget = current_peer_drip_budget();
    while (budget > 0 && drip_refill_quietly(budget) > 0 &&
           elapsed_us(start, Clock::now()) < uint64_t(kDs41IdleDrainMs) * 1000) {}
    fit_host_tier(0);
}

uint32_t Ds41Cuda::prefill_chunk(const uint32_t *ids, int index, int pos, int n, bool sample, bool need_logits_on_rank0,
                                 bool client) {
    if (!prof.on) return forward(ids, pos, n, sample, nullptr, true, need_logits_on_rank0, client);
    prof.begin_chunk(cache_stats());
    const uint32_t next = forward(ids, pos, n, sample, nullptr, true, need_logits_on_rank0, client);
    prof.end_chunk(tp ? tp->rank() : 0, index, pos, n, cache_stats());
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
            Ds41PrefillBorrow empty{};
            fail_prefill_setup(empty);
            throw;
        }
    }
    first_logits_ready = false;
    if (!prof.on) return forward(&id, int(pos), 1, sample, capture, false, true);
    prof.begin_chunk(cache_stats());
    const uint32_t next = forward(&id, int(pos), 1, sample, capture, false, true);
    prof.end_chunk(tp ? tp->rank() : 0, -1, int(pos), 1, cache_stats());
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
    prof.begin_chunk(cache_stats());
    forward_verify(tokens, int(pos), n, next, /*client=*/false);
    prof.end_chunk(tp ? tp->rank() : 0, -1, int(pos), n, cache_stats());
}

void Ds41Cuda::commit(int k) {
    commit_verify(k);
}

bool Ds41Cuda::prefill_state(const std::vector<uint32_t> &ids, uint32_t pos) {
    validate(ids.data(), pos, ids.size());
    verify_pending = VerifyPending{};
    try {
        const int engram_w = engram.is_open() ? cfg.engram_cols * cfg.engram_head_dim : 0;
        const size_t win = use_layer_major(ids.size()) ? std::min<size_t>(ids.size(), size_t(pf_window)) : size_t(chunk);
        fit_host_tier_for_request(win * size_t(std::max(cfg.hidden, engram_w)) * sizeof(float) * 2);
    } catch (...) {
        Ds41PrefillBorrow empty{};
        fail_prefill_setup(empty);
        throw;
    }
    first_logits_ready = false;
    prof.begin_request();
    if (use_layer_major(ids.size())) {
        prefill_layer_major(ids.data(), int(pos), int(ids.size()));
    } else {
        for (size_t i = 0; i < ids.size(); i += chunk) {
            const int n = int(std::min<size_t>(chunk, ids.size() - i));
            prefill_chunk(ids.data() + i, int(i / chunk), int(pos + i), n, false, false);
            if ((!tp || tp->rank() == 0) && prefill_observer) {
                try { prefill_observer(uint32_t(i + n), uint32_t(ids.size()), 0); } catch (...) {}
            }
        }
    }
    if (prof.on) prof.end_request(tp ? tp->rank() : 0);
    if (route_trace.on) {
        route_trace.flush();
        route_trace.seed_pending = route_trace.on;
    }
    return true;
}

void Ds41Cuda::record_cached(const uint32_t *ids, uint32_t pos, int n) {
    if (pos == 0) {
        swa_retained_from = 0;
        cached_tokens.assign(ids, ids + n);
    } else {
        cached_tokens.resize(pos);
        cached_tokens.insert(cached_tokens.end(), ids, ids + n);
    }
    if (position > uint32_t(ring_rows))
        swa_retained_from = std::max(swa_retained_from, position - uint32_t(ring_rows));
}

uint32_t Ds41Cuda::compute_resume(const std::vector<uint32_t> &ids) const {
    if (!prompt_reuse || !valid || cached_tokens.empty() || cached_tokens.size() != position || ids.size() < 2) return 0;
    const size_t limit = std::min(cached_tokens.size(), ids.size() - 1);
    size_t match = 0;
    while (match < limit && cached_tokens[match] == ids[match]) ++match;
    uint32_t align = 1;
    for (int r : cfg.compress_ratios)
        if (r > 1) align = std::lcm(align, uint32_t(r));
    const uint32_t resume = uint32_t(match / align) * align;
    if (!resume) return 0;
    // Rewinding the logical position does not restore overwritten SWA rows.
    const uint32_t win = uint32_t(cfg.sliding_window);
    const uint32_t oldest_need = resume >= win ? resume - win + 1 : 0;
    if (oldest_need < swa_retained_from) return 0;
    return resume;
}

void Ds41Cuda::spec_abort(int) {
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
    cached_tokens.clear();
    copy_idx.reset();
    if (dspark) dspark->reset();
    verify_pending = VerifyPending{};
    spec_steps = spec_drafted = spec_accepted = 0;
    spec_reject_streak = 0;
    first_logits_ready = false;
    valid = false;
}

void Ds41Cuda::spec_prefill_begin(const std::vector<uint32_t> &ids, uint32_t limit, int drafts) {
    if (ids.empty()) throw std::invalid_argument("deepseek41: empty prompt");
    validate(ids.data(), 0, ids.size());
    verify_pending = VerifyPending{};
    spec_steps = spec_drafted = spec_accepted = 0;
    spec_reject_streak = 0;
    const int default_limit = std::max(default_suffix_draft, dspark_max_slots);
    spec_draft_limit = drafts < 0 ? 0
                     : drafts == 0 ? default_limit
                     : std::min(drafts, kDs41VerifyMax - 1);
    spec_suffix_limit = drafts < 0 ? 0
                      : drafts > 0 ? spec_draft_limit
                      : default_suffix_draft;
    copy_idx.reset();
    if (spec_suffix_limit > 0) copy_idx.append(ids.data(), ids.size());
    if (pf_session.active) {
        release_prefill_borrow(pf_session.borrow, /*allow_refill=*/false);
        pf_session = Ds41PrefillSession{};
    }
    route_trace.seed_pending = route_trace.on;
    const uint32_t resume = compute_resume(ids);
    if (resume) {
        // Rewind logical cursor and Engram n-gram history to exact state right before `resume`.
        position = resume;
        cached_tokens.resize(resume);
        history.clear();
        if (engram.is_open() && cfg.engram_ngram_size > 1) {
            const uint32_t keep = uint32_t(cfg.engram_ngram_size - 1);
            const uint32_t from = resume > keep ? resume - keep : 0;
            history.reserve(resume - from);
            for (uint32_t t = from; t < resume; ++t) history.push_back(int32_t(ids[t]));
        }
    }
    if (dspark) {
        if (resume > 0) dspark->rewind(int(resume));
        else dspark->reset();
    }
    const size_t fresh = ids.size() - resume;
    generated.clear();
    first_logits_ready = false;
    generation_limit = uint32_t(std::min<size_t>(limit, capacity - ids.size() + 1));
    prof.begin_request();
    if (resume && (!tp || tp->rank() == 0) && prefill_observer) {
        try { prefill_observer(resume, uint32_t(ids.size()), resume); } catch (...) {}
    }

    // from here a failure can hit one rank only (host or device memory): the split link goes down (fail_prefill_setup)
    try {
        pf_session = Ds41PrefillSession{};
        pf_session.active = true;
        pf_session.prompt = ids;
        pf_session.resume = resume;
        pf_session.fresh = fresh;
        pf_session.offset = 0;
        pf_session.layer_major = use_layer_major(fresh);
        pf_session.win_cap = pf_session.layer_major ? int(std::min<size_t>(fresh, size_t(pf_window))) : chunk;
        pf_session.cand_stride = pf_session.layer_major ? request_cand_stride(ids.size()) : block_stride;
        pf_session.widx = 0;
        pf_session.start = Clock::now();
        {
            const int engram_w = engram.is_open() ? cfg.engram_cols * cfg.engram_head_dim : 0;
            fit_host_tier_for_request(size_t(pf_session.win_cap) * size_t(std::max(cfg.hidden, engram_w)) * sizeof(float) * 2);
        }
        if (pf_session.layer_major) {
            pf_session.borrow = acquire_prefill_work(pf_session.win_cap, pf_session.cand_stride);
            (void)ensure_prefill_work(pf_session.win_cap, pf_session.cand_stride);
        }
    } catch (...) {
        fail_prefill_setup(pf_session.borrow);
        pf_session = Ds41PrefillSession{};
        throw;
    }
}

bool Ds41Cuda::spec_prefill_step() { return prefill_step(/*defer_hook_error=*/false); }

bool Ds41Cuda::prefill_step(bool defer_hook_error) {
    if (!pf_session.active) return false;
    require_usable();
    const size_t total = pf_session.fresh;
    const uint32_t resume = pf_session.resume;
    const uint32_t full_total = uint32_t(pf_session.prompt.size());
    const int n = int(std::min<size_t>(size_t(pf_session.win_cap), total - pf_session.offset));
    const int wpos = int(resume + pf_session.offset);
    const bool is_last = pf_session.offset + size_t(n) == total;
    const uint32_t *slice = pf_session.prompt.data() + resume + pf_session.offset;

    try {
        if (pf_session.layer_major) {
            Ds41PrefillWork &pf = ensure_prefill_work(pf_session.win_cap, pf_session.cand_stride);
            const uint32_t tok = prefill_layer_major_window(
                slice, wpos, n, pf_session.widx, is_last, resume, full_total, pf, pf_session.borrow);
            if (is_last) pending_token = tok;
        } else {
            pending_token = prefill_chunk(slice, pf_session.widx, wpos, n, is_last, is_last, /*client=*/true);
            if ((!tp || tp->rank() == 0) && prefill_observer) {
                try { prefill_observer(resume + uint32_t(pf_session.offset + size_t(n)), full_total, resume); } catch (...) {}
            }
        }
    } catch (...) {
        release_prefill_borrow(pf_session.borrow, /*allow_refill=*/false);
        pf_session = Ds41PrefillSession{};
        throw;
    }

    pf_session.offset += size_t(n);
    ++pf_session.widx;
    if (!is_last) return true;

    first_logits_ready = scores != nullptr;
    if (generation_limit && (ignore_eos || pending_token != eos())) {
        generated.push_back(pending_token);
        if (spec_suffix_limit > 0) copy_idx.append(pending_token);
    }
    Ds41PrefillSession done = std::move(pf_session);
    pf_session = Ds41PrefillSession{};
    // the first token goes out before the bank refill: the time to first token is the prefill's
    std::exception_ptr hook_error;
    if (first_token_hook) {
        try { first_token_hook(); } catch (...) { hook_error = std::current_exception(); }
    }
    if (done.layer_major) {
        release_prefill_borrow(done.borrow, /*allow_refill=*/true);
        shrink_host_rows();
    }
    prefill_done = Clock::now();
    prefill_us = elapsed_us(done.start, prefill_done);
    if (prof.on) prof.end_request(tp ? tp->rank() : 0);
    if (hook_error && defer_hook_error) deferred_hook_error = hook_error;
    else if (hook_error) std::rethrow_exception(hook_error);
    return false;
}

void Ds41Cuda::spec_begin(const std::vector<uint32_t> &ids, uint32_t limit, int drafts) {
    spec_prefill_begin(ids, limit, drafts);
    while (spec_prefill_step()) {}
}

bool Ds41Cuda::spec_advance() {
    if (generated.empty() || generated.size() >= generation_limit || position >= capacity) return false;
    if (!ignore_eos && pending_token == eos()) return false;
    const size_t rem_gen = size_t(generation_limit) - generated.size();
    const size_t rem_ctx = size_t(capacity - position);
    int max_draft = 0;
    if (spec_draft_limit > 0 && rem_gen > 1 && rem_ctx > 1) {
        max_draft = int(std::min<size_t>({size_t(spec_draft_limit), rem_gen - 1, rem_ctx - 1}));
        while (max_draft > 0 && !ds41_can_verify_tokens(1 + max_draft, ring_rows, cfg.sliding_window))
            --max_draft;
    }
    std::vector<uint32_t> draft;
    std::vector<float> dspark_confs;
    double dspark_draft_ms = 0.0;
    bool used_dspark = false;
    bool attempted_dspark = false;
    const int suffix_cap = std::min(max_draft, spec_suffix_limit);
    if (suffix_cap > 0) {
        draft = copy_idx.propose(suffix_cap);
        if (!draft.empty()) {
            const int budget = ds41_suffix_draft_budget(copy_idx.last_match(), copy_idx.last_match_count(),
                                                        copy_idx.last_consensus(), suffix_cap, spec_reject_streak);
            if (budget <= 0) draft.clear();
            else if (int(draft.size()) > budget) draft.resize(size_t(budget));
        }
    }
    auto print_dspark_confs = [&] {
        if (!dspark_confs.empty()) {
            std::fprintf(stderr, " conf=");
            for (size_t i = 0; i < dspark_confs.size(); ++i)
                std::fprintf(stderr, "%s%.3f", i ? "," : "", dspark_confs[i]);
        }
        std::fprintf(stderr, "\n");
    };
    if (draft.empty() && has_dspark() && max_draft > 0) {
        const int dspark_cap = std::min(max_draft, dspark_max_slots);
        const auto t_peer0 = (!dspark && tp && tp->world() > 1) ? Clock::now() : Clock::time_point{};
        // Peer ranks (e.g. Rank 0) overlap tightly budgeted background bank refill with Rank 1's DSpark draft.
        if (!dspark && hi < cfg.n_layer && bank && bank->refill_queued() &&
            last_dspark_draft_us > 150.0 && max_layer_slot_bytes > 0) {
            const double bw = drip_bw_bpus > 0.0 ? drip_bw_bpus : 12000.0;
            const size_t est = size_t(std::max(0.0, 0.50 * last_dspark_draft_us * bw));
            const size_t cap_b = std::min(est, size_t(2) * max_layer_slot_bytes);
            if (cap_b >= max_layer_slot_bytes) drip_refill_quietly(cap_b);
        }
        if (dspark) {
            attempted_dspark = true;
            try {
                const auto t_d0 = dspark_probe_log ? Clock::now() : Clock::time_point{};
                draft = dspark->draft(pending_token, int(position), dspark_cap, head.mat,
                                      dspark_probe_log ? &dspark_confs : nullptr);
                if (dspark_probe_log) dspark_draft_ms = double(elapsed_us(t_d0, Clock::now())) * 1e-3;
            } catch (...) {
                if (tp) tp->shutdown();
                throw;
            }
        }
        if (tp && tp->world() > 1) {
            std::array<int32_t, kDs41VerifyMax + 1> mine{};
            if (dspark) {
                const int cnt = std::min<int>(int(draft.size()), kDs41VerifyMax - 1);
                mine[0] = cnt;
                for (int i = 0; i < cnt; ++i) mine[size_t(1 + i)] = int32_t(draft[size_t(i)]);
            }
            std::vector<std::array<int32_t, kDs41VerifyMax + 1>> all(size_t(tp->world()));
            tp->ctl_all_gather(mine.data(), all.data(), sizeof mine);
            const auto &src = all[size_t(tp->world() - 1)];
            const int cnt = std::clamp(int(src[0]), 0, dspark_cap);
            draft.resize(size_t(cnt));
            for (int i = 0; i < cnt; ++i) draft[size_t(i)] = uint32_t(src[size_t(1 + i)]);
            if (!dspark) {
                const double dt_us = double(elapsed_us(t_peer0, Clock::now()));
                if (dt_us > 50.0)
                    last_dspark_draft_us = last_dspark_draft_us > 0.0 ? (0.75 * last_dspark_draft_us + 0.25 * dt_us) : dt_us;
            }
        }
        used_dspark = !draft.empty();
    }
    if (!draft.empty()) {
        const int d = int(draft.size());
        const int n = 1 + d;
        uint32_t batch[kDs41VerifyMax];
        uint32_t next_out[kDs41VerifyMax];
        batch[0] = pending_token;
        for (int i = 0; i < d; ++i) batch[1 + i] = draft[size_t(i)];
        validate(batch, position, size_t(n));
        first_logits_ready = false;
        const uint32_t start_pos = position;
        const auto t_ver0 = (dspark_probe_log && dspark) ? Clock::now() : Clock::time_point{};
        if (!prof.on) {
            forward_verify(batch, int(start_pos), n, next_out, /*client=*/true);
        } else {
            prof.begin_chunk(cache_stats());
            forward_verify(batch, int(start_pos), n, next_out, /*client=*/true);
            prof.end_chunk(tp ? tp->rank() : 0, -1, int(start_pos), n, cache_stats());
        }
        int accepted = 0;
        while (accepted < d && next_out[accepted] == draft[size_t(accepted)]) {
            if (!ignore_eos && draft[size_t(accepted)] == eos()) break;
            ++accepted;
        }
        commit_verify(1 + accepted);
        if (used_dspark && dspark_probe_log && dspark) {
            const double verify_ms = double(elapsed_us(t_ver0, Clock::now())) * 1e-3;
            std::fprintf(stderr, "ds41_dspark_probe pos=%u acc=%d/%d draft_ms=%.2f ver_ms=%.1f match=",
                         start_pos, accepted, d, dspark_draft_ms, verify_ms);
            for (int i = 0; i < d; ++i)
                std::fprintf(stderr, "%c", next_out[i] == draft[size_t(i)] ? '1' : '0');
            print_dspark_confs();
        }
        ++spec_steps;
        spec_drafted += uint64_t(d);
        spec_accepted += uint64_t(accepted);
        if (!used_dspark) {
            if (accepted > 0) spec_reject_streak = 0;
            else ++spec_reject_streak;
        }
        for (int i = 0; i < accepted; ++i) {
            generated.push_back(draft[size_t(i)]);
            if (spec_suffix_limit > 0) copy_idx.append(draft[size_t(i)]);
        }
        const uint32_t bonus = next_out[accepted];
        pending_token = bonus;
        if (!ignore_eos && bonus == eos()) return accepted > 0;
        generated.push_back(bonus);
        if (spec_suffix_limit > 0) copy_idx.append(bonus);
        return true;
    }
    const uint32_t plain_pos = position;
    validate(&pending_token, position, 1);
    first_logits_ready = false;
    ++spec_steps;
    const auto t_pl0 = (dspark_probe_log && dspark) ? Clock::now() : Clock::time_point{};
    if (!prof.on) {
        pending_token = forward(&pending_token, int(position), 1, true, nullptr, false, /*need_logits_on_rank0=*/false,
                                /*client=*/true);
    } else {
        prof.begin_chunk(cache_stats());
        pending_token = forward(&pending_token, int(position), 1, true, nullptr, false, /*need_logits_on_rank0=*/false,
                                /*client=*/true);
        prof.end_chunk(tp ? tp->rank() : 0, -1, int(position) - 1, 1, cache_stats());
    }
    if (attempted_dspark && dspark_probe_log && dspark) {
        const double plain_ms = double(elapsed_us(t_pl0, Clock::now())) * 1e-3;
        std::fprintf(stderr, "ds41_dspark_probe pos=%u acc=0/0 draft_ms=%.2f plain_ms=%.1f match=-",
                     plain_pos, dspark_draft_ms, plain_ms);
        print_dspark_confs();
    }
    if (!ignore_eos && pending_token == eos()) return false;
    generated.push_back(pending_token);
    if (spec_suffix_limit > 0) copy_idx.append(pending_token);
    return true;
}

std::vector<uint32_t> Ds41Cuda::spec_finish(uint64_t *stats) {
    if (stats) {
        stats[0] = spec_steps;
        stats[1] = spec_drafted;
        stats[2] = spec_accepted;
        stats[3] = elapsed_us(prefill_done, Clock::now());
        stats[4] = prefill_us;
    }
    if (route_trace.on) route_trace.flush();
    return std::move(generated);
}

// One lockstep call runs the whole generation on every rank: a first-token hook error (rank 0 only) is raised after
// it, so rank 0 does not stop while the others go on decoding and wait for its activations.
std::vector<uint32_t> Ds41Cuda::generate_spec(const std::vector<uint32_t> &ids, uint32_t limit, int drafts, uint64_t *stats) {
    deferred_hook_error = nullptr;
    spec_prefill_begin(ids, limit, drafts);
    while (prefill_step(/*defer_hook_error=*/true)) {}
    while (spec_advance()) {}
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

bool Ds41Cuda::can_graph_decode_layer(const Ds41Layer &w, int layer, int pos) const {
    if (disable_decode_graphs || !compact_ckv || !reference_quant || w.float_experts[0].p ||
        prof.on || route_trace.on || !has_mma_m16n8() || !bank || !d_pos || !pinned_pos)
        return false;
    if (!attn_split_buf || attn_splits < 2 || attn_splits > 32 || cfg.head_dim != 512 || cfg.n_heads < 16 ||
        cfg.sliding_window <= 0 || ring_rows < cfg.sliding_window || ring_rows > INT_MAX / 2)
        return false;
    const int source = cfg.kv_src_of[layer];
    const void *ring = swa.row_raw(layer - lo, true, 0);
    const void *comp = source < 0 ? nullptr : compressed[source].row_raw(0, true, 0);
    if ((reinterpret_cast<uintptr_t>(ring) & 15) != 0 || (comp && (reinterpret_cast<uintptr_t>(comp) & 15) != 0))
        return false;
    const int max_rows = std::min(pos + 1, cfg.sliding_window) + (source >= 0 ? cfg.indexer_top_k : 0);
    if (max_rows < 128) return false;
    if (cfg.is_topk_source(layer)) {
        if (cfg.indexer_heads != 32 || cfg.indexer_head_dim != 128 || cfg.candidate_block_size != 8)
            return false;
        const int mv = (pos + 1) / cfg.compress_ratios[layer];
        const bool cand_src = (layer == cfg.candidate_source_layer);
        if (mv <= 0 || (!cand_src && mv <= cfg.indexer_top_k)) return false;
    }
    auto mv_ok = [](const Mat &m) { return !m.fmt || 1 <= m.fmt->max_matvec_cols(); };
    if (!mv_ok(w.qa.mat) || !mv_ok(w.qb.mat) || !mv_ok(w.kv.mat) || !mv_ok(w.ob.mat) || !mv_ok(w.router.mat))
        return false;
    if (cfg.o_groups == 1 && !mv_ok(w.oa.mat)) return false;
    if (cfg.o_groups > 1) {
        const bool grouped_ok = o_group_ids && w.oa.mat.fmt &&
                                w.oa.mat.cols == cfg.n_heads * cfg.head_dim / cfg.o_groups &&
                                size_t(cfg.n_heads) * size_t(cfg.head_dim) <= input_half_elems &&
                                w.oa.mat.fmt->grouped_matvec_f32_supported(w.oa.mat, cfg.o_groups, cfg.o_lora_rank,
                                                                           input_half, o_mid, o_group_ids);
        if (!grouped_ok) {
            for (int g = 0; g < cfg.o_groups; ++g)
                if (!mv_ok(w.oa.groups[size_t(g)])) return false;
        }
    }
    if (cfg.is_kv_source(layer)) {
        if (!mv_ok(w.compressor.mat) || !mv_ok(w.ik.mat)) return false;
        if (cfg.compress_ratios[layer] == 2 && !mv_ok(w.compressor_gate.mat)) return false;
    }
    if (cfg.is_topk_source(layer) && (!mv_ok(w.iw.mat) || !mv_ok(w.iq.mat))) return false;
    if (cfg.n_expert_shared &&
        (!mv_ok(w.shared_gate.mat) || !mv_ok(w.shared_up.mat) || !mv_ok(w.shared_down.mat)))
        return false;
    return true;
}

void Ds41Cuda::forward_decode_layer_graphed(const Ds41Layer &w, int layer, int pos) {
    using namespace tqllm_cuda;
    const int local_layer = layer - lo;
    const int H = cfg.hidden, hc = cfg.hc_mult, K = cfg.n_experts_used;
    const float limit = cfg.swiglu_clamp_exp[layer];
    const int parity = (cfg.is_kv_source(layer) && cfg.compress_ratios[layer] == 2) ? (pos & 1) : 0;
    constexpr int kIdxGraphBucket = 4096;
    int idx_cap = 0;
    if (cfg.is_topk_source(layer)) {
        const int mv = (pos + 1) / cfg.compress_ratios[layer];
        idx_cap = std::min(max_compressed, ((mv + kIdxGraphBucket - 1) / kIdxGraphBucket) * kIdxGraphBucket);
    }
    const uint64_t pre_key = (uint64_t(idx_cap) << 1) | 1ull;
    auto &dg = decode_graphs[size_t(local_layer)];

    auto drain_or_fail = [&](const char *where) {
        if (!drain_streams()) {
            unusable = true;
            if (tp) tp->shutdown();
            throw std::runtime_error(std::string("deepseek41: CUDA stream drain failed ") + where);
        }
    };

    auto run_or_capture = [&](GraphExec &slot, bool need_capture, const auto &on_captured,
                              const auto &body, const auto &eager_fallback, bool drain_before_capture = false) {
        if (disable_decode_graphs) {
            eager_fallback();
            return;
        }
        if (need_capture) {
            if (drain_before_capture) drain_or_fail("before decode graph capture");
            try {
                cudaGraph_t raw = capture_graph(s(), body);
                slot.reset(instantiate_graph(raw));
                on_captured();
            } catch (const std::exception &e) {
                if (mhc_stream) {
                    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
                    if (cudaStreamIsCapturing(mhc_stream.get(), &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) {
                        cudaGraph_t orphan = nullptr;
                        (void)cudaStreamEndCapture(mhc_stream.get(), &orphan);
                        if (orphan) (void)cudaGraphDestroy(orphan);
                    }
                }
                (void)cudaGetLastError();
                std::fprintf(stderr, "deepseek41: decode CUDA graph disabled after capture error: %s\n", e.what());
                disable_decode_graphs = true;
                drain_or_fail("during decode graph fallback");
                clear_decode_graphs();
                eager_fallback();
                return;
            }
        }
        ds41_check(cudaGraphLaunch(slot.get(), s()), "launching decode CUDA graph");
    };

    auto run_pre = [&](const int *pos_ptr, int cap_override, bool allow_inject) {
        const bool attn_ov = w.attn.raw_f32();
        prepare_into(w.attn, h, pre, x, mix, post, comb, 1, attn_ov, expert_input);
        if (allow_inject && fail_next_graph_capture) {
            fail_next_graph_capture = false;
            throw std::runtime_error("injected decode graph capture failure");
        }
        attention(w, layer, pos, 1, expert_input, pos_ptr, cap_override);
        if (attn_ov) ds41_check(cudaStreamWaitEvent(s(), mhc_done.get(), 0), "waiting for mHC mixes");
        ds41_hc_post(y, h, post, comb, h, hc, H, 1, s());
        const bool ffn_ov = w.ffn.raw_f32();
        prepare_into(w.ffn, h, pre, x, mix, post, comb, 1, ffn_ov, expert_input);
        project_half(w.router.mat, x, expert_input, route_scores);
        moe_common::route_sqrt_softplus(route_scores, w.router_bias, expert_ids, route_weights,
                                        cfg.n_experts, K, cfg.expert_weights_norm,
                                        cfg.expert_weights_scale, s(), 1);
        ds41_check(cudaMemcpyAsync(pinned_experts, expert_ids, size_t(K) * sizeof(int),
                                  cudaMemcpyDeviceToHost, s()), "reading routed experts");
        if (ffn_ov) ds41_check(cudaStreamWaitEvent(s(), mhc_done.get(), 0), "waiting for mHC mixes");
    };
    auto pre_body = [&] { run_pre(d_pos, idx_cap, /*allow_inject=*/true); };
    auto pre_eager = [&] { run_pre(nullptr, 0, /*allow_inject=*/false); };
    run_or_capture(dg.pre[parity], !dg.pre[parity] || dg.pre_key[parity] != pre_key,
                   [&] { dg.pre_key[parity] = pre_key; }, pre_body, pre_eager, /*drain_before_capture=*/true);
    ds41_check(cudaEventRecord(route_ev.get(), s()), "recording router event");

    const float *shared_output = nullptr;
    if (cfg.n_expert_shared) {
        auto shared_body = [&] { decode_shared_expert(w, layer, expert_input); };
        run_or_capture(dg.shared, !dg.shared, [] {}, shared_body, shared_body);
        shared_output = shared;
    }

    ds41_check(cudaEventSynchronize(route_ev.get()), "waiting for routed experts");
    const std::vector<int> req_ids(pinned_experts, pinned_experts + K);
    const auto slots = bank->prepare(local_layer, req_ids);
    int *slot_buf = pinned_slots + size_t(local_layer) * K;
    int *asg_buf = pinned_asg + size_t(local_layer) * K;
    int n_hit = 0, n_miss = 0;
    partition_decode_slots(slots, bank->last_missed(), slot_buf, asg_buf, n_hit, n_miss);
    const auto g = bank->gate(), u = bank->up(), d = bank->down();
    if (n_hit > 0 && n_miss > 0) {
        ds41_check(cudaMemcpyAsync(expert_ids, slot_buf, size_t(K) * sizeof(int),
                                  cudaMemcpyHostToDevice, s()), "uploading split expert slot IDs");
        ds41_check(cudaMemcpyAsync(decode_asg_ids, asg_buf, size_t(K) * sizeof(int),
                                  cudaMemcpyHostToDevice, s()), "uploading split expert assignment IDs");
        auto run_split = [&](int offset, int count) {
            project_decode_experts(g, u, d, expert_input, expert_ids + offset, count, limit, decode_tmp_b);
            ds41_scatter_rows_bf16(decode_tmp_b, decode_asg_ids + offset, down_b, count, H, s());
        };
        run_split(0, n_hit);
        bank->wait_misses();
        run_split(n_hit, n_miss);
        moe_common::moe_sum(down_b, route_weights, shared_output, y, K, H, s(), 1);
        ds41_hc_post(y, h, post, comb, h, hc, H, 1, s());
    } else {
        if (n_miss > 0) bank->wait_misses();
        const uint64_t sig = bank->bank_gen(local_layer);
        const void *ptrs[6] = {g.p, g.aux, u.p, u.aux, d.p, d.aux};
        const bool need_moe = !dg.moe_hit || dg.moe_sig != sig || !std::equal(ptrs, ptrs + 6, dg.moe_ptrs);
        auto moe_body = [&] {
            ds41_check(cudaMemcpyAsync(expert_ids, slot_buf, size_t(K) * sizeof(int),
                                      cudaMemcpyHostToDevice, s()), "uploading expert slot IDs");
            project_decode_experts(g, u, d, expert_input, expert_ids, K, limit, down_b);
            moe_common::moe_sum(down_b, route_weights, shared_output, y, K, H, s(), 1);
            ds41_hc_post(y, h, post, comb, h, hc, H, 1, s());
        };
        run_or_capture(dg.moe_hit, need_moe, [&] { dg.moe_sig = sig; std::copy_n(ptrs, 6, dg.moe_ptrs); }, moe_body, moe_body);
    }
}

void Ds41Cuda::run_verify_moe(const Ds41Layer &w, int layer, int pos, int n, const __half *x_h) {
    using namespace tqllm_cuda;
    const int H = cfg.hidden, F = cfg.ff_exp, K = cfg.n_experts_used;
    const int total_asg = n * K;
    const float limit = cfg.swiglu_clamp_exp[layer];
    const float *shared_output = nullptr;

    ds41_check(cudaMemcpyAsync(pinned_experts, expert_ids, size_t(total_asg) * sizeof(int),
                              cudaMemcpyDeviceToHost, s()), "reading verify routed experts");
    ds41_check(cudaEventRecord(route_ev.get(), s()), "recording verify router event");

    const __half *xh = x_h;
    if (!xh) {
        common::f32_to_half(x, expert_input, n * H, s());
        xh = expert_input;
    }
    if (cfg.n_expert_shared) {
        project_with_half_in(w.shared_gate.mat, x, xh, gate_f, n);
        project_with_half_in(w.shared_up.mat, x, xh, up_f, n);
        const int sh_w = F * cfg.n_expert_shared;
        if (w.shared_down.mat.fmt && n <= w.shared_down.mat.fmt->max_matvec_cols() &&
            size_t(n) * size_t(sh_w) <= input_half_elems) {
            ds41_swiglu_clamp_f32_to_half(gate_f, up_f, input_half, n * sh_w, cfg.swiglu_clamp_shexp[layer], s());
            project_with_half_in(w.shared_down.mat, nullptr, input_half, shared, n);
        } else {
            ds41_swiglu_clamp_f32_to_f32(gate_f, up_f, act_f, n * sh_w, cfg.swiglu_clamp_shexp[layer], s());
            project(w.shared_down.mat, act_f, shared, n);
        }
        shared_output = shared;
    }
    ds41_check(cudaEventSynchronize(route_ev.get()), "waiting for verify routed experts");
    lap(Ds41Prof::route);

    const int local_layer = layer - lo;
    const std::vector<int> req_ids(pinned_experts, pinned_experts + total_asg);
    auto uniq = req_ids;
    std::sort(uniq.begin(), uniq.end());
    const int n_unique = int(std::unique(uniq.begin(), uniq.end()) - uniq.begin());
    const int tier_cap = host_tier_layer_max_miss(local_layer);
    const int wave_slots = tier_cap > 0 ? std::min(bank->slots(local_layer), tier_cap) : bank->slots(local_layer);
    const bool defer_heat = (n > 1) && local_layer >= 0 && size_t(local_layer) < verify_pending.layer_routes.size();
    if (defer_heat) verify_pending.layer_routes[size_t(local_layer)] = req_ids;

    if (n_unique <= wave_slots) {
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
            const auto dp = ds41_build_verify_dedup_maps(slots, bank->last_missed(), n, K);
            if (dp.hit_asgs + dp.miss_asgs != total_asg)
                throw std::logic_error("deepseek41: verify dedup plan does not cover every assignment");
            const size_t gu_ints = dp.gu_map.size();
            const size_t dn_ints = dp.dn_map.size();
            std::copy(dp.gu_map.begin(), dp.gu_map.end(), pinned_dmap);
            std::copy(dp.dn_map.begin(), dp.dn_map.end(), pinned_dmap + gu_ints);
            ds41_check(cudaMemcpyAsync(verify_dmap, pinned_dmap, (gu_ints + dn_ints) * sizeof(int),
                                      cudaMemcpyHostToDevice, s()), "uploading verify dedup maps");
            const int *d_gu = verify_dmap;
            const int *d_dn = verify_dmap + gu_ints;
            const bool pair_dedup = (g.fmt == u.fmt);
            auto run_phase = [&](int grp_off, int grp_cnt, int asg_off, int asg_cnt) {
                if (grp_cnt <= 0) return;
                const int *gu_p = d_gu + size_t(grp_off) * size_t(kDs41VerifyDedupStride);
                const int *dn_p = d_dn + size_t(grp_off) * size_t(kDs41VerifyDedupStride);
                if (pair_dedup) {
                    g.fmt->expert_matvec_dedup2(g, u, xh, gate_b, up_b, F, gu_p, grp_cnt, s());
                } else {
                    g.fmt->expert_matvec_dedup(g, xh, gate_b, F, gu_p, grp_cnt, s());
                    u.fmt->expert_matvec_dedup(u, xh, up_b, F, gu_p, grp_cnt, s());
                }
                if (asg_cnt > 0) {
                    moe_common::swiglu_clamp_bf16(gate_b + size_t(asg_off) * F, up_b + size_t(asg_off) * F,
                                                  expert_act + size_t(asg_off) * F, asg_cnt * F, limit, s());
                }
                d.fmt->expert_matvec_dedup(d, expert_act, down_b, H, dn_p, grp_cnt, s());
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
            moe_common::moe_sum(down_b, route_weights, shared_output, y, K, H, s(), n);
            lap(Ds41Prof::expert);
            return;
        }
        std::copy(slots.begin(), slots.end(), pinned_experts);
        ds41_check(cudaMemcpyAsync(expert_ids, pinned_experts, slots.size() * sizeof(int),
                                  cudaMemcpyHostToDevice, s()), "uploading verify expert slot IDs");
        bank->wait_misses();
        lap(Ds41Prof::load);
        g.fmt->expert_matvec(g, xh, gate_b, F, expert_ids, n, K, false, s());
        u.fmt->expert_matvec(u, xh, up_b, F, expert_ids, n, K, false, s());
        moe_common::swiglu_clamp_bf16(gate_b, up_b, expert_act, total_asg * F, limit, s());
        d.fmt->expert_matvec(d, expert_act, down_b, H, expert_ids, n, K, true, s());
        moe_common::moe_sum(down_b, route_weights, shared_output, y, K, H, s(), n);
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
        const int first = wave.first, count = wave.tokens;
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
        g.fmt->expert_matvec(g, xh + size_t(first) * H, gate_b, F, wave_ids, count, K, false, s());
        u.fmt->expert_matvec(u, xh + size_t(first) * H, up_b, F, wave_ids, count, K, false, s());
        if (count * K * F > 0) moe_common::swiglu_clamp_bf16(gate_b, up_b, expert_act, count * K * F, limit, s());
        d.fmt->expert_matvec(d, expert_act, down_b, H, wave_ids, count, K, true, s());
        moe_common::moe_sum(down_b, route_weights + first * K,
                            shared_output ? shared_output + size_t(first) * H : nullptr,
                            y + size_t(first) * H, K, H, s(), count);
        lap(Ds41Prof::expert);
    }
}

void Ds41Cuda::forward_verify(const uint32_t *ids, int pos, int n, uint32_t *next_out, bool client) {
    using namespace tqllm_cuda;
    require_usable();
    const int H = cfg.hidden, hc = cfg.hc_mult;
    valid = false;
    verify_pending = VerifyPending{};
    verify_pending.pos = uint32_t(pos);
    verify_pending.n = n;
    verify_pending.tokens.assign(ids, ids + n);
    verify_pending.history_before = (pos == 0) ? std::vector<int32_t>{} : history;
    verify_pending.layer_routes.assign(size_t(hi - lo), {});
    struct RecordingGuard {
        bool &flag;
        explicit RecordingGuard(bool &f) : flag(f) { flag = true; }
        ~RecordingGuard() { flag = false; }
    } rec_guard{verify_recording};
    auto fail = [&]() noexcept {
        valid = false;
        verify_pending = VerifyPending{};
        cached_tokens.clear();
        first_logits_ready = false;
        if (tp) tp->shutdown();
        const bool drained = drain_streams();
        unusable = !drained || tp;
    };
    try {
        if (pos == 0) history.clear();
        if (lo == 0) {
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
            drip_refill_quietly(current_peer_drip_budget());
            relay(incoming, false, pos, n);
            const double dt_us = std::chrono::duration<double, std::micro>(Clock::now() - t_wait0).count();
            if (dt_us > 10.0) last_relay_wait_us = last_relay_wait_us > 0.0 ? (0.75 * last_relay_wait_us + 0.25 * dt_us) : dt_us;
            lap(Ds41Prof::relay_wait);
        }
        const std::vector<int64_t> hashes = advance_engram_hashes(ids, n);
        for (int l = lo; l < hi; ++l) {
            const auto &w = local[l - lo];
            if (w.engram_gate) {
                const int cols = cfg.engram_cols, count = n * cols;
                const int eidx = cfg.engram_index(l);
                const size_t engram_w = size_t(cols) * size_t(cfg.engram_head_dim);
                float *ebuf = pinned_engram + size_t(eidx) * size_t(kDs41VerifyMax) * engram_w;
                engram.gather_f32(hashes.data() + size_t(eidx) * count, size_t(count), ebuf, reference_quant);
                ds41_check(cudaMemcpyAsync(engram_input, ebuf, size_t(n) * engram_w * sizeof(float),
                                          cudaMemcpyHostToDevice, s()), "uploading verify Engram rows");
                project(w.engram.mat, engram_input, engram_output, n);
                ds41_engram_apply(h, engram_output, w.engram_gate, hc, H, cfg.rms_eps, n, s());
                lap(Ds41Prof::embed);
            }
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
            if (dspark) dspark->capture_tap(l, h, pre, 0, n);
            lap(Ds41Prof::expert);
        }
        auto t_post_relay = Clock::time_point{};
        if (hi < cfg.n_layer) {
            relay(outgoing, true, pos, n);
            lap(Ds41Prof::relay_send);
            t_post_relay = Clock::now();
            drip_refill_quietly(current_peer_drip_budget());
        }
        const bool use_sampling = client && samp.temperature > 0.f;
        if (hi == cfg.n_layer) {
            ds41_hc_pre(h, pre, x, hc, H, n, s());
            const int head_step = (head.mat.fmt && head.mat.fmt->max_matvec_cols() > 0)
                                      ? head.mat.fmt->max_matvec_cols()
                                      : n;
            const bool head_half = head.mat.fmt && head_step >= 1 && size_t(n) * size_t(H) <= input_half_elems;
            common::rmsnorm(x, final_norm, x, head_half ? input_half : nullptr, H, cfg.rms_eps, s(), n);
            for (int d = 0; d < n; d += head_step) {
                const int nd = std::min(head_step, n - d);
                float *dst = scores + size_t(d) * size_t(cfg.vocab);
                if (head_half) head.mat.fmt->matvec_f32(head.mat, input_half + size_t(d) * H, dst, nd, s());
                else project(head.mat, x + size_t(d) * H, dst, nd);
            }
            if (!use_sampling) {
                common::argmax_rows(scores, cfg.vocab, n, next_token, s());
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
        } else if (!use_sampling) {
            ds41_check(cudaMemcpyAsync(next_tokens_host, next_token, size_t(n) * sizeof(int),
                                      cudaMemcpyDeviceToHost, s()), "reading greedy verify tokens");
        }
        if (tp || !use_sampling) synchronize();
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
        if (dspark) {
            if (k > 0) dspark->ingest_context(int(verify_pending.pos), k);
            else dspark->rewind(int(position));
        }
        verify_pending = VerifyPending{};
    } catch (...) {
        valid = false;
        verify_pending = VerifyPending{};
        cached_tokens.clear();
        first_logits_ready = false;
        if (tp) tp->shutdown();
        const bool drained = drain_streams();
        unusable = !drained || tp;
        throw;
    }
}

}  // namespace tqllm
