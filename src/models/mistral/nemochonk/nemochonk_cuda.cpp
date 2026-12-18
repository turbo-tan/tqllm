#include "nemochonk_cuda_impl.hpp"

#include "prefill_observer.hpp"
#include "tp_comm.hpp"

#include <algorithm>
#include <stdexcept>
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

void NemoChonkCuda::drain_idle() {
    if (unusable || tp) return;  // multi-GPU ranks coordinate host-tier attachment during setup
    fit_host_tier();
}

bool NemoChonkCuda::first_logits(std::vector<float> & out) const {
    if (!first_logits_ready || !scores) return false;
    out.resize(size_t(cfg.vocab));
    if (cudaMemcpy(out.data(), scores, out.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        return false;
    return mask_nonfinite_logits(out.data(), int(out.size()));
}

uint32_t NemoChonkCuda::step(uint32_t id, uint32_t pos, bool sample, float * capture) {
    validate(&id, pos, 1);
    if (pos == 0) clear_pending_verify();
    else if (verify_pending.active)
        throw std::logic_error("nemochonk: step() called with an uncommitted verify()");
    if (host_tier && !host_tier_fitted_once) fit_host_tier();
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
    if (host_tier && !host_tier_fitted_once) fit_host_tier();
    first_logits_ready = false;
    forward_verify(tokens, int(pos), n, next, /*client=*/false);
}

void NemoChonkCuda::commit(int k) {
    commit_verify(k);
}

bool NemoChonkCuda::prefill_state(const std::vector<uint32_t> & ids, uint32_t pos) {
    validate(ids.data(), pos, ids.size());
    if (pos == 0) clear_pending_verify();
    else if (verify_pending.active)
        throw std::logic_error("nemochonk: prefill_state() called with an uncommitted verify()");
    if (host_tier && !host_tier_fitted_once) fit_host_tier();
    first_logits_ready = false;
    for (size_t i = 0; i < ids.size(); i += size_t(chunk)) {
        if (!tp && prefill_cancelled()) {
            valid = false;
            throw PrefillCancelled();
        }
        const int n = int(std::min<size_t>(size_t(chunk), ids.size() - i));
        (void)forward(ids.data() + i, int(pos + i), n, /*sample=*/false, nullptr, /*is_prefill=*/true,
                      /*need_logits_on_rank0=*/false, /*client=*/false);
        if ((!tp || tp->rank() == 0) && prefill_observer) {
            try { prefill_observer(uint32_t(i + size_t(n)), uint32_t(ids.size()), 0); } catch (...) {}
        }
    }
    return true;
}

void NemoChonkCuda::spec_abort(int) {
    pf_session = PrefillSession{};
    clear_pending_verify();
    generated.clear();
    cont_recent.clear();
    continuation_phase = 0;
    copy_idx.reset();
    mtp.kv_pos = 0;
    mtp.has_prev_h = false;
    mtp.pending_toks.clear();
    spec_steps = spec_drafted = spec_accepted = 0;
    spec_reject_streak = 0;
    first_logits_ready = false;
    valid = false;
}

void NemoChonkCuda::spec_prefill_begin(const std::vector<uint32_t> & ids, uint32_t limit, int drafts) {
    if (ids.empty()) throw std::invalid_argument("nemochonk: empty prompt");
    validate(ids.data(), 0, ids.size());
    try {
        if (host_tier && !host_tier_fitted_once) fit_host_tier();
        clear_pending_verify();
        spec_steps = spec_drafted = spec_accepted = 0;
        spec_reject_streak = 0;
        // MTP (when --mtp enabled) or SuffixCopy speculative drafting when drafts >= 0.
        // Default MTP depth is 2 (optimal on NemoChonk's 262k BF16 LM head; override with --draft-max N).
        const int def_draft = mtp_enabled ? std::min(2, std::max(1, cfg.mtp_depth)) : 4;
        spec_draft_limit = (drafts < 0) ? 0
                         : (drafts == 0) ? def_draft
                         : std::min(drafts, kNemoChonkVerifyMax - 1);
        copy_idx.reset();
        mtp.kv_pos = 0;
        mtp.has_prev_h = false;
        mtp.pending_toks.clear();
        if (!mtp_enabled && spec_draft_limit > 0) copy_idx.append(ids.data(), ids.size());

        generated.clear();
        first_logits_ready = false;
        generation_limit = uint32_t(std::min<size_t>(size_t(limit), size_t(capacity) - ids.size() + 1u));
        pf_session = PrefillSession{};
        pf_session.active = true;
        pf_session.prompt = ids;
        pf_session.offset = 0;
        pf_session.start = Clock::now();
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
        const size_t total = pf_session.prompt.size();
        const int n = int(std::min<size_t>(size_t(chunk), total - pf_session.offset));
        const int pos = int(pf_session.offset);
        const bool is_last = (pf_session.offset + size_t(n) == total);

        const uint32_t tok = forward(pf_session.prompt.data() + pf_session.offset, pos, n,
                                     /*sample=*/is_last, nullptr, /*is_prefill=*/true,
                                     /*need_logits_on_rank0=*/is_last, /*client=*/true,
                                     /*ingest_mtp=*/mtp.loaded && spec_draft_limit > 0);
        pf_session.offset += size_t(n);
        if ((!tp || tp->rank() == 0) && prefill_observer) {
            try { prefill_observer(uint32_t(pf_session.offset), uint32_t(total), 0); } catch (...) {}
        }
        if (!is_last) return true;

        pending_token = tok;
        first_logits_ready = (scores != nullptr);
        if (mtp.loaded && spec_draft_limit > 0) {
            nemochonk_check(cudaMemcpyAsync(mtp.h_in, mtp.h_prev_last, size_t(cfg.hidden) * sizeof(float),
                                            cudaMemcpyDeviceToDevice, s()), "staging initial MTP h_in");
            mtp.pending_toks = {pending_token};
        }
        if (generation_limit > 0 && (ignore_eos || pending_token != eos())) {
            generated.push_back(pending_token);
            if (!mtp_enabled && spec_draft_limit > 0) copy_idx.append(pending_token);
        }
        prefill_done = Clock::now();
        prefill_us = elapsed_us(pf_session.start, prefill_done);
        pf_session = PrefillSession{};
        if (first_token_hook) first_token_hook();
        return false;
    } catch (...) {
        fail();
        throw;
    }
}

void NemoChonkCuda::spec_begin(const std::vector<uint32_t> & ids, uint32_t limit, int drafts) {
    spec_prefill_begin(ids, limit, drafts);
    while (spec_prefill_step()) {}
}

bool NemoChonkCuda::spec_advance() {
    require_usable();
    if (!valid) throw std::logic_error("nemochonk: spec_advance() called in invalid state");
    first_logits_ready = false;
    if (generated.empty() || generated.size() >= generation_limit || position >= capacity) return false;
    if (!ignore_eos && pending_token == eos()) return false;

    try {
        const size_t rem_gen = size_t(generation_limit) - generated.size();
        const size_t rem_ctx = size_t(capacity - position);
        const int max_draft = (spec_draft_limit > 0 && rem_gen > 1 && rem_ctx > 1)
                                  ? int(std::min<size_t>({size_t(spec_draft_limit), rem_gen - 1, rem_ctx - 1}))
                                  : 0;

        std::vector<uint32_t> draft;
        if (max_draft > 0) {
            if (mtp_enabled) {
                mtp_draft_tokens(max_draft, draft, /*client=*/true);
            } else if (spec_reject_streak < 3) {
                draft = copy_idx.propose(max_draft);
                if (int(draft.size()) > max_draft) draft.resize(size_t(max_draft));
            }
        }

        if (draft.empty()) {
            const uint32_t next = forward(&pending_token, int(position), 1, /*sample=*/true, nullptr,
                                          /*is_prefill=*/false, /*need_logits_on_rank0=*/false, /*client=*/true);
            ++spec_steps;
            pending_token = next;
            if (mtp.loaded && spec_draft_limit > 0) {
                const size_t cur_p = mtp.pending_toks.size();
                if (cur_p < size_t(kNemoChonkVerifyMax)) {
                    nemochonk_check(cudaMemcpyAsync(mtp.h_in + cur_p * size_t(cfg.hidden), mtp.h_prev_last,
                                                    size_t(cfg.hidden) * sizeof(float),
                                                    cudaMemcpyDeviceToDevice, s()), "staging single-step MTP h_in");
                    mtp.pending_toks.push_back(next);
                } else {
                    mtp.pending_toks.clear();
                }
            }
            if (!ignore_eos && next == eos()) return false;
            generated.push_back(next);
            if (!mtp_enabled && spec_draft_limit > 0) copy_idx.append(next);
            if (spec_reject_streak > 0) --spec_reject_streak;
            return generated.size() < generation_limit && position < capacity;
        }

        // Multi-token MTP / SuffixCopy verify + exact GDP rollback on partial acceptance
        std::vector<uint32_t> block;
        block.reserve(1 + draft.size());
        block.push_back(pending_token);
        block.insert(block.end(), draft.begin(), draft.end());

        std::vector<uint32_t> next_ids(block.size());
        forward_verify(block.data(), int(position), int(block.size()), next_ids.data(), /*client=*/true);

        int accepted = 0;
        for (size_t i = 0; i < draft.size(); ++i) {
            if (!ignore_eos && next_ids[i] == eos()) break;
            if (next_ids[i] == draft[i]) ++accepted;
            else break;
        }
        const int commit_k = 1 + accepted;
        commit_verify(commit_k);
        if (mtp.loaded) mtp_record_verify_commit(next_ids.data(), accepted);

        ++spec_steps;
        spec_drafted += uint64_t(draft.size());
        spec_accepted += uint64_t(accepted);
        spec_reject_streak = (accepted == 0) ? (spec_reject_streak + 1) : 0;

        bool hit_eos = false;
        for (int i = 0; i < commit_k && generated.size() < generation_limit; ++i) {
            const uint32_t tok = next_ids[size_t(i)];
            pending_token = tok;
            if (!ignore_eos && tok == eos()) {
                hit_eos = true;
                break;
            }
            generated.push_back(tok);
            if (!mtp_enabled && spec_draft_limit > 0) copy_idx.append(tok);
        }
        return !hit_eos && generated.size() < generation_limit && position < capacity;
    } catch (...) {
        fail();
        throw;
    }
}

std::vector<uint32_t> NemoChonkCuda::spec_finish(uint64_t * stats) {
    if (stats) {
        stats[0] = spec_steps;
        stats[1] = spec_drafted;
        stats[2] = spec_accepted;
        stats[3] = elapsed_us(prefill_done, Clock::now());
        stats[4] = prefill_us;
    }
    return generated;
}

std::vector<uint32_t> NemoChonkCuda::generate_spec(const std::vector<uint32_t> & ids, uint32_t limit,
                                                   int drafts, uint64_t * stats) {
    spec_begin(ids, limit, drafts);
    while (spec_advance()) {}
    return spec_finish(stats);
}

std::unique_ptr<Engine> make_nemochonk_engine(const GgufFile & g, NemoChonkConfig cfg, uint32_t context,
                                              LayerRange range, std::shared_ptr<TpComm> comm,
                                              size_t expert_budget, size_t keep_free,
                                              size_t * planned_experts, size_t host_avail,
                                              bool enable_mtp) {
    return std::make_unique<NemoChonkCuda>(g, std::move(cfg), context, range, std::move(comm),
                                           expert_budget, keep_free, planned_experts, host_avail, enable_mtp);
}

void nemochonk_fit_host_tier(Engine & engine) {
    if (auto * nc = dynamic_cast<NemoChonkCuda *>(&engine)) nc->fit_host_tier();
}

int nemochonk_bank_capacity(const Engine & engine, int layer) {
    if (const auto * nc = dynamic_cast<const NemoChonkCuda *>(&engine)) return nc->bank_capacity_for_layer(layer);
    return 0;
}

}  // namespace tqllm
