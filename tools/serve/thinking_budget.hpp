#pragma once
// Generic thinking-budget resolution and lossless token-ID Phase-2 continuation helpers
// shared across all model families served by tqserve (Qwen, DeepSeek, MiniMax, Inkling, Mistral, Muse-1.5).
#include "muse_channels.hpp"
#include "request_grammar.hpp"
#include "tqllm/tokenizer.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace tqserve {

template <class ReqT, class CloseThinkFn>
inline void resolve_thinking_budget_impl(ReqT & parsed, int32_t server_budget, const std::string & server_message,
                                         uint32_t answer_reserve, bool may_think,
                                         const std::string & think_open, const std::string & think_close,
                                         CloseThinkFn close_open, bool muse_channels = false) {
    if (!parsed.budget_set) parsed.thinking_budget = server_budget;
    if (!parsed.message_set) parsed.budget_message = server_message;
    if (parsed.thinking_budget > 0 && answer_reserve > 0) {  // keep room for the answer after the thinking budget
        const uint64_t want = static_cast<uint64_t>(parsed.thinking_budget) + answer_reserve;
        if (parsed.max_tokens < want) parsed.max_tokens = static_cast<uint32_t>(std::min<uint64_t>(want, 0xFFFFFFFFull));
    } else if (may_think && !parsed.budget_set && parsed.thinking_budget < 0 && answer_reserve > 0 &&
               !think_close.empty() && parsed.max_tokens > 256) {
        const uint32_t qtr = std::max<uint32_t>(256u, parsed.max_tokens / 4u);
        // Tool calls above 2048 max_tokens (e.g. write_file at 3072/4096) need up to half the budget for arguments;
        // non-tool requests, <= 2048 limits, and muse_channels keep the qtr / 512 reserve caps.
        const uint32_t cap = muse_channels
            ? std::min<uint32_t>(512u, qtr)
            : (parsed.tools && parsed.max_tokens > 2048u ? parsed.max_tokens / 2u : qtr);
        const uint32_t reserve = std::min<uint32_t>(answer_reserve, cap);
        const uint32_t budget = std::min<uint32_t>(parsed.max_tokens - reserve,
                                                   static_cast<uint32_t>(std::numeric_limits<int32_t>::max()));
        parsed.thinking_budget = static_cast<int32_t>(budget);
        parsed.auto_budget = muse_channels;
    }
    if (parsed.thinking_budget == 0 && may_think) {  // budget 0: end thinking immediately (llama.cpp): force message + end tag
        if (close_open(parsed.prompt_text).empty()) parsed.prompt_text += think_open;
        if (!parsed.budget_message.empty()) {
            const size_t msg_begin = parsed.prompt_text.size();
            parsed.prompt_text += parsed.budget_message;
            parsed.literal_ranges.emplace_back(msg_begin, parsed.prompt_text.size());
        }
        parsed.prompt_text += think_close;
        parsed.thinking = false;
        parsed.mistral_may_think = false;
    }
}

// Encode the forced-close token sequence appended after Phase 1 when thinking remained open at the budget cap.
// `budget_message` is encoded with Specials::none so it can never inject control tokens; `think_close` with Specials::all.
inline std::vector<uint32_t> encode_budget_force_close(const tqllm::Tokenizer & tokenizer,
                                                       const std::string & budget_message,
                                                       const std::string & think_close) {
    std::vector<uint32_t> out;
    if (!budget_message.empty()) {
        const auto msg_ids = tokenizer.encode(budget_message, tqllm::Tokenizer::Specials::none);
        out.insert(out.end(), msg_ids.begin(), msg_ids.end());
    }
    if (!think_close.empty()) {
        const auto close_ids = tokenizer.encode(think_close, tqllm::Tokenizer::Specials::all);
        out.insert(out.end(), close_ids.begin(), close_ids.end());
    }
    return out;
}

template <class ReqT>
inline ReqT make_budget_phase1(const ReqT & parsed, const std::vector<uint32_t> & base_ids, bool muse_channels = false) {
    auto phase1 = parsed;
    phase1.prompt_ids = base_ids;
    phase1.max_tokens = muse_channels ? parsed.max_tokens : static_cast<uint32_t>(parsed.thinking_budget);
    phase1.continuation = 1;
    return phase1;
}

// Muse-1.5 in-stream thinking-budget guard: lets Phase 1 decode seamlessly through `max_tokens` when `to=self`
// already closed before `thinking_budget`, never disarms or cuts mid-header (`PendingHeader`), and cuts Phase 1
// at a spec-invariant line break (`M=1` == `M=16`) only when `OpenBody` remains open past `thinking_budget`.
struct ThinkingBudgetGuard {
    uint32_t budget = 0;
    uint32_t max_budget = 0;
    uint32_t hard_cap = 0;
    uint32_t next_k = 0;
    uint32_t cut_at = 0;
    bool armed = false;
    bool tripped = false;

    ThinkingBudgetGuard() = default;

    template <class ReqT>
    explicit ThinkingBudgetGuard(const ReqT & req, bool muse_channels = false) {
        if (muse_channels && req.continuation == 1 && req.thinking_budget > 0 &&
            static_cast<uint32_t>(req.thinking_budget) < req.max_tokens) {
            budget = static_cast<uint32_t>(req.thinking_budget);
            const uint32_t grace = (req.auto_budget && req.max_tokens > budget + 128u)
                ? std::min<uint32_t>(64u, req.max_tokens - budget - 128u)
                : 0u;
            max_budget = budget + grace;
            hard_cap = std::max<uint32_t>(budget, std::min<uint32_t>(req.max_tokens - 1u, max_budget + 16u));
            next_k = budget;
            armed = true;
        }
    }

    template <class StateFn, class NewlineFn>
    bool check(const std::vector<uint32_t> & ids, StateFn && state_fn, NewlineFn && has_nl) {
        if (!armed || tripped || ids.size() < size_t(next_k)) return false;
        const uint32_t hi = static_cast<uint32_t>(std::min<size_t>(ids.size(), size_t(hard_cap)));
        while (next_k <= hi) {
            const MuseThinkState st = state_fn(ids.data(), size_t(next_k));
            if (st == MuseThinkState::Closed) {
                armed = false;
                return false;
            }
            if (st == MuseThinkState::OpenBody) {
                if (next_k >= max_budget || has_nl(ids[size_t(next_k - 1u)])) {
                    armed = false;
                    tripped = true;
                    cut_at = next_k;
                    return true;
                }
            } else if (next_k >= hard_cap) {
                armed = false;
                return false;
            }
            ++next_k;
        }
        return false;
    }
};

// The reply itself opens a thinking message when its first non-empty token (within first 3) is `think_open` (1 token).
inline bool opens_thinking_tag(const tqllm::Tokenizer & tokenizer, const std::string & open_text,
                               const uint32_t * ids, size_t n) {
    if (open_text.empty() || n == 0) return false;
    const auto open = tokenizer.encode(open_text);
    if (open.size() != 1) return false;
    for (size_t i = 0; i < n && i < 3; ++i) {
        if (ids[i] == open[0]) return true;
        if (!tokenizer.decode({ids[i]}).empty()) return false;
    }
    return false;
}

template <class ReqT, class OptT>
inline bool check_thinking_budget(ThinkingBudgetGuard & guard, const tqllm::Tokenizer & tokenizer,
                                  const ReqT & req, const OptT & so, const std::vector<uint32_t> & ids) {
    if (!guard.armed || !so.muse_channels) return false;
    const bool header_open = muse_prompt_left_header_open(tokenizer, req);
    return guard.check(
        ids,
        [&](const uint32_t * p, size_t n) { return muse_thinking_state(tokenizer, header_open, p, n); },
        [&](uint32_t id) { return tokenizer.decode({id}).find('\n') != std::string::npos; });
}

// A reply that ended before max_tokens with no EOS token in it: the engine stopped at end-of-sequence (or a stop rule),
// not at the length limit. A trailing run of `limit` identical ids is the repeat guard's cut, which stays "length".
inline bool stopped_without_eos(const std::vector<uint32_t> & gen, uint32_t max_tokens, bool ignore_eos, uint32_t limit) {
    if (ignore_eos || gen.size() >= max_tokens) return false;
    if (limit && gen.size() >= limit) {
        uint32_t run = 1;
        for (size_t i = gen.size() - 1; i > 0 && gen[i - 1] == gen.back(); --i) ++run;
        if (run >= limit) return false;
    }
    return true;
}

// Check whether Phase 2 prompt (base + Phase 1 raw tokens + forced-close tokens) leaves room for at least 1 token
// under prepare()'s 64-token safety reserve, so Phase 2 never turns a valid Phase 1 into an HTTP 400.
inline bool budget_phase2_fits(size_t base_tokens, size_t phase1_raw_tokens, size_t forced_tokens,
                               uint32_t context, uint32_t reserve = 64u) {
    return base_tokens <= size_t(context) &&
           phase1_raw_tokens <= size_t(context) - base_tokens &&
           forced_tokens <= size_t(context) - base_tokens - phase1_raw_tokens &&
           base_tokens + phase1_raw_tokens + forced_tokens + size_t(reserve) < size_t(context);
}

template <class ReqT>
inline ReqT make_budget_phase2(const ReqT & parsed, const std::vector<uint32_t> & base_ids,
                               const std::vector<uint32_t> & raw_phase1_ids,
                               const std::vector<uint32_t> & forced_ids,
                               uint32_t first_completion_tokens) {
    auto phase2 = parsed;
    phase2.prompt_ids = base_ids;
    phase2.prompt_ids.insert(phase2.prompt_ids.end(), raw_phase1_ids.begin(), raw_phase1_ids.end());
    phase2.prompt_ids.insert(phase2.prompt_ids.end(), forced_ids.begin(), forced_ids.end());
    phase2.thinking = false;
    phase2.mistral_may_think = false;
    phase2.tools = false;  // combine_budget_phases() runs full tool extraction once over all_raw
    phase2.continuation = 2;
    phase2.grammar.constraint = constraint_after(parsed.grammar.constraint, {&raw_phase1_ids, &forced_ids});  // a grammar goes on where phase 1 left it
    phase2.top_logprobs = -1;
    phase2.logprob_ids.clear();
    phase2.readouts.clear();
    phase2.max_tokens = parsed.max_tokens - std::min(parsed.max_tokens, first_completion_tokens);
    return phase2;
}

template <class TokT, class ReqT, class ResultT, class FinishFn>
inline ResultT combine_budget_phases(const TokT & tokenizer, const ReqT & parsed,
                                     const ResultT & first, const ResultT & more,
                                     const std::vector<uint32_t> & forced_ids, FinishFn finish_fn) {
    std::vector<uint32_t> all_raw = first.raw_token_ids;
    all_raw.insert(all_raw.end(), forced_ids.begin(), forced_ids.end());
    all_raw.insert(all_raw.end(), more.raw_token_ids.begin(), more.raw_token_ids.end());
    auto fin_req = parsed;
    fin_req.return_token_ids = false;
    fin_req.continuation = 0;
    fin_req.max_tokens = (more.finish_reason == "length")
        ? uint32_t(all_raw.size())
        : std::max(parsed.max_tokens, uint32_t(all_raw.size()) + 1u);
    ResultT combined;
    finish_fn(tokenizer, fin_req, all_raw, combined);
    combined.first = first.first;
    combined.readouts = first.readouts;
    combined.readout_lp = first.readout_lp;
    if (parsed.return_token_ids) {
        combined.token_ids = first.token_ids;
        combined.token_ids.insert(combined.token_ids.end(), more.token_ids.begin(), more.token_ids.end());
    }
    combined.prompt_tokens = first.prompt_tokens;
    combined.cached_tokens = first.cached_tokens;
    combined.completion_tokens = first.completion_tokens + more.completion_tokens;
    if (more.cached_tokens >= first.prompt_tokens && first.prompt_tokens > 0) {
        combined.prefill_ms = first.prefill_ms;
        combined.decode_ms = first.decode_ms + more.prefill_ms + more.decode_ms;
    } else {
        combined.prefill_ms = first.prefill_ms + more.prefill_ms;
        combined.decode_ms = first.decode_ms + more.decode_ms;
    }
    combined.queue_ms = (first.queue_ms >= 0.0 && more.queue_ms >= 0.0) ? (first.queue_ms + more.queue_ms) : -1.0;
    combined.load_ms = (first.load_ms >= 0.0 && more.load_ms >= 0.0) ? (first.load_ms + more.load_ms) : -1.0;
    combined.draft_n = first.draft_n + more.draft_n;
    combined.draft_accepted = first.draft_accepted + more.draft_accepted;
    return combined;
}

}  // namespace tqserve
