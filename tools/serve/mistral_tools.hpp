#pragma once
// Mistral Tekken v15 (NemoChonk) special-token tool-call extraction and effort normalization.
#include "tqllm/tokenizer.hpp"
#include "json_out.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace tqserve {

inline std::string mistral_trim(const std::string & s) {
    const auto a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return {};
    return s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
}

inline size_t mistral_find_earliest_stop(const std::string & text, const std::vector<std::string> & stops) {
    size_t best = std::string::npos;
    for (const auto & stop : stops) {
        if (stop.empty()) continue;
        const size_t p = text.find(stop);
        if (p != std::string::npos && p < best) best = p;
    }
    return best;
}

// Normalize and validate Mistral NemoChonk effort (only low, high, max). Returns error message or empty string.
inline std::string normalize_mistral_effort(std::string & effort, bool thinking, bool effort_named) {
    if (!thinking && !effort_named) effort = "low";
    if (effort == "medium") effort = "high";
    else if (effort == "off" || effort == "none" || effort == "minimal") effort = "low";
    else if (effort == "xhigh") effort = "max";
    if (effort != "low" && effort != "high" && effort != "max") return "reasoning_effort must be low, high or max";
    return {};
}

struct MistralToolParse {
    bool has_marker = false;
    bool stop_hit = false;
    bool truncated = false;
    std::string prose;
    std::vector<std::pair<std::string, std::string>> calls;
};

// Parse Mistral [TOOL_CALLS]<name>[ARGS]<json> tool calls from `output` (past any `think_close` token when `has_thinking`).
// `ended`: the model ended the reply itself. A call is then finished, as is one with another call behind it; a finished call
// always reaches the client, arguments that are not a JSON object as written: the client reports the error and the model
// can correct itself. A call cut by the token limit (`!finished && !stop_hit`) does not run (`truncated = true`) and keeps
// its raw cut segment in `prose`; a call cut by a client stop string strips the cut segment (`stop_hit = true`).
// Always sets `has_marker = true` whenever [TOOL_CALLS] appears in the answer span so callers never fall back to
// XML/Qwen tool parsers.
inline MistralToolParse parse_mistral_tool_calls(const tqllm::Tokenizer & tokenizer, const std::vector<uint32_t> & output,
                                                 bool has_thinking, const std::string & think_close,
                                                 const std::vector<std::string> & stops, bool ended) {
    MistralToolParse out;
    const uint32_t tc_id = tokenizer.special_id("[TOOL_CALLS]");
    const uint32_t args_id = tokenizer.special_id("[ARGS]");
    if (tc_id == ~0u || args_id == ~0u || output.empty()) return out;

    auto ans_begin = output.begin();
    if (has_thinking) {
        const auto te = tokenizer.encode(think_close);
        const auto at = te.size() == 1 ? std::find(output.begin(), output.end(), te[0]) : output.end();
        if (at == output.end()) return out;
        ans_begin = at + 1;
    }
    const auto first_tc = std::find(ans_begin, output.end(), tc_id);
    if (first_tc == output.end()) return out;
    out.has_marker = true;

    std::string prose = tokenizer.decode({ans_begin, first_tc});
    if (const size_t stop_prose = mistral_find_earliest_stop(prose, stops); stop_prose != std::string::npos) {
        prose.resize(stop_prose);
        out.prose = mistral_trim(prose);
        out.stop_hit = true;
        return out;
    }

    auto append_cut = [&](const std::string & raw) {
        const std::string cut_text = mistral_trim(raw);
        if (cut_text.empty()) return;
        prose = mistral_trim(prose);
        if (!prose.empty()) prose += '\n';
        prose += cut_text;
    };

    auto cur = first_tc;
    while (cur != output.end()) {
        auto seg_begin = cur + 1;
        auto next_tc = std::find(seg_begin, output.end(), tc_id);
        auto args_pos = std::find(seg_begin, next_tc, args_id);
        const bool finished = ended || next_tc != output.end();

        if (args_pos == next_tc) {  // no [ARGS]: not a call, its text stays in the answer
            const std::string seg_text = tokenizer.decode({seg_begin, next_tc});
            if (mistral_find_earliest_stop(seg_text, stops) != std::string::npos) out.stop_hit = true;
            else if (!finished) {
                out.truncated = true;
                append_cut(seg_text);
            } else {
                prose += seg_text;
                cur = next_tc;
                continue;
            }
            break;
        }
        const std::string name_raw = tokenizer.decode({seg_begin, args_pos});
        if (mistral_find_earliest_stop(name_raw, stops) != std::string::npos) {
            out.stop_hit = true;
            break;
        }
        std::string name = mistral_trim(name_raw);
        if (name.empty()) {  // a call of nothing: text as well
            const std::string seg_text = tokenizer.decode({args_pos + 1, next_tc});
            if (mistral_find_earliest_stop(seg_text, stops) != std::string::npos) out.stop_hit = true;
            else if (!finished) {
                out.truncated = true;
                append_cut(seg_text);
            } else {
                prose += seg_text;
                cur = next_tc;
                continue;
            }
            break;
        }

        std::string args_raw = tokenizer.decode({args_pos + 1, next_tc});
        const size_t stop_in_args = mistral_find_earliest_stop(args_raw, stops);
        const bool stop_in_seg = (stop_in_args != std::string::npos);
        if (stop_in_seg) {
            args_raw.resize(stop_in_args);
            out.stop_hit = true;
        }
        std::string args = mistral_trim(args_raw);
        if (args.empty() || args.front() != '{' || !valid_json_text(args)) {
            if (stop_in_seg) break;
            if (!finished) {
                out.truncated = true;
                append_cut(name_raw + args_raw);
                break;
            }
            if (args.empty()) args = "{}";
        }
        out.calls.emplace_back(std::move(name), std::move(args));
        if (stop_in_seg) break;
        cur = next_tc;
    }
    out.prose = mistral_trim(prose);
    return out;
}

template <class ResultT>
inline bool apply_mistral_tool_calls(const tqllm::Tokenizer & tokenizer, const std::vector<uint32_t> & output,
                                     const std::string & think_close, const std::vector<std::string> & stops,
                                     const std::string & pre_stop_finish, bool defer_tool_finish, ResultT & result, bool ended) {
    const auto mt = parse_mistral_tool_calls(tokenizer, output, result.think_opened, think_close, stops, ended);
    if (!mt.has_marker) return false;
    result.text = mt.prose;
    for (const auto & [n, a] : mt.calls) result.tool_calls.push_back({n, a});
    if (mt.stop_hit) result.finish_reason = "stop";
    else if (!defer_tool_finish && !mt.calls.empty() && !mt.truncated) result.finish_reason = "tool_calls";
    else result.finish_reason = pre_stop_finish;
    return true;
}

// Truncate `prefix` at the first answer-span `[TOOL_CALLS]` token for StreamWriter::update_reference().
inline void strip_mistral_tool_prefix(std::vector<uint32_t> & prefix, int64_t tool_calls_id,
                                      int64_t think_id, bool thinking_opened) {
    if (tool_calls_id < 0) return;
    auto scan_from = prefix.begin();
    if (thinking_opened && think_id >= 0) {
        const auto te = std::find(prefix.begin(), prefix.end(), uint32_t(think_id));
        scan_from = (te == prefix.end()) ? prefix.end() : (te + 1);
    }
    if (const auto tc = std::find(scan_from, prefix.end(), uint32_t(tool_calls_id)); tc != prefix.end())
        prefix.erase(tc, prefix.end());
}

}  // namespace tqserve
