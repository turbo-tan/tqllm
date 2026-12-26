#pragma once
// Muse-Glimmer-1.5 multi-channel output parsing and thinking-budget state helpers:
//   <|start|>assistant to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...<|eot|>
#include "atem_tools.hpp"
#include "tqllm/tokenizer.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace tqserve {

enum class MuseThinkState {
    Closed,
    OpenBody,
    PendingHeader,
};

inline std::string muse_trim(const std::string & x) {
    const auto a = x.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    return x.substr(a, x.find_last_not_of(" \t\r\n") - a + 1);
}

inline size_t muse_find_earliest_stop(const std::string & text, const std::vector<std::string> & stops) {
    size_t earliest = std::string::npos;
    for (const auto & st : stops) {
        if (st.empty()) continue;
        const size_t pos = text.find(st);
        if (pos != std::string::npos && (earliest == std::string::npos || pos < earliest)) earliest = pos;
    }
    return earliest;
}

template <class ReqT>
inline bool muse_prompt_left_header_open(const tqllm::Tokenizer & tokenizer, const ReqT & req) {
    static constexpr std::string_view kMsgTok = "<|message|>", kOpenHdr = "<|start|>assistant";
    if (!req.prompt_ids.empty()) {
        if (!req.chat) {
            const auto open_ids = tokenizer.encode(std::string(kOpenHdr), tqllm::Tokenizer::Specials::all);
            return !open_ids.empty() && req.prompt_ids.size() >= open_ids.size() &&
                   std::equal(open_ids.begin(), open_ids.end(),
                              req.prompt_ids.end() - std::ptrdiff_t(open_ids.size()));
        }
        const uint32_t msg_id = tokenizer.special_id("<|message|>");
        return msg_id == ~0u || req.prompt_ids.back() != msg_id;
    }
    if (!req.chat) {
        return std::string_view(req.prompt_text).ends_with(kOpenHdr);
    }
    if (!req.prompt_text.empty()) {
        return !std::string_view(req.prompt_text).ends_with(kMsgTok);
    }
    return req.thinking || req.tools;
}

template <class OptT, class ReqT>
inline std::string muse_effective_think_close(const OptT & so, const ReqT & req) {
    if (so.muse_channels && req.tools && !so.think_close.empty()) {
        return "<|eom|><|start|>assistant";
    }
    return so.think_close;
}

template <class OptT, class ReqT>
inline std::string muse_effective_budget_message(const OptT & so, const ReqT & req, bool server_message_set) {
    if (so.muse_channels && req.tools && !req.message_set && !server_message_set) {
        return "\nBudget reached; proceed directly to the tool call or final response.";
    }
    return req.budget_message;
}

template <class OptT, class ReqT>
inline std::string muse_effective_budget_message(const OptT & so, const ReqT & req, bool server_message_set,
                                                 const std::string & server_message) {
    if (so.muse_channels && req.tools && !req.message_set && !server_message_set) {
        return "\nBudget reached; proceed directly to the tool call or final response.";
    }
    return req.message_set ? req.budget_message : server_message;
}

inline MuseThinkState muse_thinking_state(const tqllm::Tokenizer & tokenizer, bool prompt_header_open,
                                          const uint32_t * ids, size_t n) {
    if (n == 0) return prompt_header_open ? MuseThinkState::PendingHeader : MuseThinkState::Closed;
    const uint32_t start_id = tokenizer.special_id("<|start|>");
    const uint32_t msg_id = tokenizer.special_id("<|message|>");
    const uint32_t eom_id = tokenizer.special_id("<|eom|>");
    MuseThinkState state = prompt_header_open ? MuseThinkState::PendingHeader : MuseThinkState::Closed;
    size_t i = 0;
    while (i < n) {
        while (i < n && (ids[i] == start_id || ids[i] == eom_id)) {
            if (state == MuseThinkState::OpenBody) {
                state = MuseThinkState::PendingHeader;
            }
            ++i;
        }
        if (i >= n) break;
        const size_t seg_beg = i;
        while (i < n && ids[i] != start_id && ids[i] != eom_id) ++i;
        const size_t seg_end = i;
        const bool closed = (seg_end < n);
        size_t msg_pos = seg_end;
        if (msg_id != ~0u) {
            for (size_t j = seg_beg; j < seg_end; ++j) {
                if (ids[j] == msg_id) { msg_pos = j; break; }
            }
        }
        if (msg_pos < seg_end) {
            const std::string header = tokenizer.decode({ids + seg_beg, ids + msg_pos});
            const bool is_thought = (header.find("to=self") != std::string::npos ||
                                     header.find("to=commentary") != std::string::npos);
            if (is_thought) {
                state = closed ? MuseThinkState::PendingHeader : MuseThinkState::OpenBody;
            } else {
                state = MuseThinkState::Closed;
            }
        } else if (!closed) {
            if (seg_beg == 0 && !prompt_header_open) {
                state = MuseThinkState::Closed;
            } else if (state != MuseThinkState::Closed) {
                const std::string partial_hdr = tokenizer.decode({ids + seg_beg, ids + seg_end});
                state = (partial_hdr.find("to=user") != std::string::npos)
                    ? MuseThinkState::Closed
                    : MuseThinkState::PendingHeader;
            }
        }
    }
    return state;
}

template <class ReqT, class ResT>
inline void split_muse_channels_impl(const tqllm::Tokenizer & tokenizer, const ReqT & req,
                                     const std::vector<uint32_t> & output, ResT & result) {
    const uint32_t start_id = tokenizer.special_id("<|start|>");
    const uint32_t msg_id = tokenizer.special_id("<|message|>");
    const uint32_t eom_id = tokenizer.special_id("<|eom|>");
    const bool header_open = muse_prompt_left_header_open(tokenizer, req);
    result.reasoning.clear();
    result.text.clear();
    result.think_opened = false;
    result.think_closed = false;

    size_t i = 0;
    while (i < output.size()) {
        while (i < output.size() && (output[i] == start_id || output[i] == eom_id)) ++i;
        if (i >= output.size()) break;
        const size_t seg_beg = i;
        while (i < output.size() && output[i] != start_id && output[i] != eom_id) ++i;
        const size_t seg_end = i;
        const bool closed = (seg_end < output.size());

        size_t msg_pos = seg_end;
        if (msg_id != ~0u) {
            for (size_t j = seg_beg; j < seg_end; ++j) {
                if (output[j] == msg_id) { msg_pos = j; break; }
            }
        }
        if (msg_pos < seg_end) {
            const std::string header = tokenizer.decode({output.begin() + ptrdiff_t(seg_beg), output.begin() + ptrdiff_t(msg_pos)});
            const std::string body = tokenizer.decode({output.begin() + ptrdiff_t(msg_pos + 1), output.begin() + ptrdiff_t(seg_end)});
            if (header.find("to=self") != std::string::npos || header.find("to=commentary") != std::string::npos) {
                result.think_opened = true;
                result.think_closed = closed;
                const std::string t = muse_trim(body);
                if (!t.empty()) {
                    if (!result.reasoning.empty()) result.reasoning.push_back('\n');
                    result.reasoning += t;
                }
            } else {
                if (result.think_opened) result.think_closed = true;
                result.text += body;
            }
        } else if (seg_beg == 0 && !header_open) {
            // Direct to=user body only when prompt already closed the header with " to=user<|message|>" (think_off).
            result.text += tokenizer.decode({output.begin() + ptrdiff_t(seg_beg), output.begin() + ptrdiff_t(seg_end)});
        }
    }
    if (const size_t p = muse_find_earliest_stop(result.text, req.stop); p != std::string::npos) {
        result.text.resize(p);
        result.finish_reason = "stop";
        result.at_stop_text = true;
    }
    result.text = muse_trim(result.text);
}

inline bool muse_init_in_header(bool chat, std::string_view prompt, bool thinking, bool tools, bool think_off_without_tools) {
    static constexpr std::string_view kMsgTok = "<|message|>", kOpenHdr = "<|start|>assistant";
    return chat ? (!prompt.empty() ? !prompt.ends_with(kMsgTok) : (thinking || (tools && think_off_without_tools)))
                : prompt.ends_with(kOpenHdr);
}

}  // namespace tqserve
