#pragma once
// Generic thinking-budget resolution and lossless token-ID Phase-2 continuation helpers
// shared across all model families served by tqserve (Qwen, DeepSeek, MiniMax, Inkling, Mistral).
#include "tqllm/tokenizer.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace tqserve {

template <class ReqT, class CloseThinkFn>
inline void resolve_thinking_budget_impl(ReqT & parsed, int32_t server_budget, const std::string & server_message,
                                         uint32_t answer_reserve, bool may_think,
                                         const std::string & think_open, const std::string & think_close,
                                         CloseThinkFn close_open) {
    if (!parsed.budget_set) parsed.thinking_budget = server_budget;
    if (!parsed.message_set) parsed.budget_message = server_message;
    if (parsed.thinking_budget > 0 && answer_reserve > 0) {  // keep room for the answer after the thinking budget
        const uint64_t want = static_cast<uint64_t>(parsed.thinking_budget) + answer_reserve;
        if (parsed.max_tokens < want) parsed.max_tokens = static_cast<uint32_t>(std::min<uint64_t>(want, 0xFFFFFFFFull));
    } else if (may_think && !parsed.budget_set && parsed.thinking_budget < 0 && answer_reserve > 0 &&
               parsed.max_tokens > 256) {
        const uint32_t reserve = std::min<uint32_t>(answer_reserve, std::max<uint32_t>(256u, parsed.max_tokens / 4u));
        parsed.thinking_budget = static_cast<int32_t>(parsed.max_tokens - reserve);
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
inline ReqT make_budget_phase1(const ReqT & parsed, const std::vector<uint32_t> & base_ids) {
    auto phase1 = parsed;
    phase1.prompt_ids = base_ids;
    phase1.max_tokens = static_cast<uint32_t>(parsed.thinking_budget);
    phase1.continuation = 1;
    return phase1;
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
    phase2.top_logprobs = -1;
    phase2.logprob_ids.clear();
    phase2.readouts.clear();
    phase2.max_tokens = parsed.max_tokens - std::min(parsed.max_tokens, first_completion_tokens);
    return phase2;
}

template <class ReqT, class ResultT, class FinishFn>
inline ResultT combine_budget_phases(const tqllm::Tokenizer & tokenizer, const ReqT & parsed,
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
    combined.prefill_ms = first.prefill_ms + more.prefill_ms;
    combined.decode_ms = first.decode_ms + more.decode_ms;
    combined.draft_n = first.draft_n + more.draft_n;
    combined.draft_accepted = first.draft_accepted + more.draft_accepted;
    return combined;
}

}  // namespace tqserve
