#pragma once
// Muse-Glimmer-1.5 multi-channel output parsing:
//   <|start|>assistant to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...<|eot|>
#include "atem_tools.hpp"
#include "tqllm/tokenizer.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tqserve {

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

template <class ReqT, class ResT>
inline void split_muse_channels_impl(const tqllm::Tokenizer & tokenizer, const ReqT & req,
                                     const std::vector<uint32_t> & output, ResT & result) {
    const uint32_t start_id = tokenizer.special_id("<|start|>");
    const uint32_t msg_id = tokenizer.special_id("<|message|>");
    const uint32_t eom_id = tokenizer.special_id("<|eom|>");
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
                if (closed) result.think_closed = true;
                const std::string t = muse_trim(body);
                if (!t.empty()) {
                    if (!result.reasoning.empty()) result.reasoning.push_back('\n');
                    result.reasoning += t;
                }
            } else {
                result.text += body;
            }
        } else {
            // No <|message|> in segment (e.g., prompt already ended with " to=user<|message|>" via think_off).
            result.text += tokenizer.decode({output.begin() + ptrdiff_t(seg_beg), output.begin() + ptrdiff_t(seg_end)});
        }
    }
    if (const size_t p = muse_find_earliest_stop(result.text, req.stop); p != std::string::npos) {
        result.text.resize(p);
        result.finish_reason = "stop";
    }
    result.text = muse_trim(result.text);
}

inline bool muse_init_in_header(bool chat, std::string_view prompt, bool thinking, bool tools, bool think_off_without_tools) {
    static constexpr std::string_view kMsgTok = "<|message|>", kOpenHdr = "<|start|>assistant";
    return chat ? (!prompt.empty() ? !prompt.ends_with(kMsgTok) : (thinking || (tools && think_off_without_tools)))
                : prompt.ends_with(kOpenHdr);
}

}  // namespace tqserve
