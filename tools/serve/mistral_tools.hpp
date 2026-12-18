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
// Always sets `has_marker = true` whenever [TOOL_CALLS] appears in the answer span so callers never fall back to
// XML/Qwen tool parsers or leak stripped tool syntax into prose.
inline MistralToolParse parse_mistral_tool_calls(const tqllm::Tokenizer & tokenizer, const std::vector<uint32_t> & output,
                                                 bool has_thinking, const std::string & think_close,
                                                 const std::vector<std::string> & stops) {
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
    const std::string full_ans = tokenizer.decode({ans_begin, output.end()});
    const size_t stop_at = mistral_find_earliest_stop(full_ans, stops);
    if (stop_at != std::string::npos && stop_at <= prose.size()) {
        prose.resize(stop_at);
        out.prose = mistral_trim(prose);
        out.stop_hit = true;
        return out;
    }

    size_t offset = prose.size();
    auto cur = first_tc;
    while (cur != output.end()) {
        auto seg_begin = cur + 1;
        auto next_tc = std::find(seg_begin, output.end(), tc_id);
        auto args_pos = std::find(seg_begin, next_tc, args_id);
        const std::string seg_text = tokenizer.decode({seg_begin, next_tc});
        const bool stop_in_seg = (stop_at != std::string::npos && stop_at < offset + seg_text.size());

        if (args_pos == next_tc) {
            if (stop_in_seg) out.stop_hit = true;
            else out.truncated = true;
            break;
        }
        std::string name_raw = tokenizer.decode({seg_begin, args_pos});
        if (stop_in_seg && stop_at <= offset + name_raw.size()) {
            out.stop_hit = true;
            break;
        }
        std::string name = mistral_trim(name_raw);
        if (name.empty()) {
            out.truncated = true;
            break;
        }

        std::string args_raw = tokenizer.decode({args_pos + 1, next_tc});
        if (stop_in_seg) {
            const size_t rel = stop_at - (offset + name_raw.size());
            if (rel < args_raw.size()) args_raw.resize(rel);
            out.stop_hit = true;
        }
        std::string args = mistral_trim(args_raw);
        if (args.empty() || !valid_json_text(args)) {
            if (!stop_in_seg) out.truncated = true;
            break;
        }
        try {
            const auto parsed = tqllm::Parser(args, tqllm::Parser::Numbers::Defer).parse();
            if (parsed.kind != tqllm::Json::Object) {
                if (!stop_in_seg) out.truncated = true;
                break;
            }
        } catch (const std::exception &) {
            if (!stop_in_seg) out.truncated = true;
            break;
        }
        out.calls.emplace_back(std::move(name), std::move(args));
        if (stop_in_seg) break;
        offset += seg_text.size();
        cur = next_tc;
    }
    out.prose = mistral_trim(prose);
    return out;
}

template <class ResultT>
inline bool apply_mistral_tool_calls(const tqllm::Tokenizer & tokenizer, const std::vector<uint32_t> & output,
                                     const std::string & think_close, const std::vector<std::string> & stops,
                                     ResultT & result) {
    const auto mt = parse_mistral_tool_calls(tokenizer, output, result.think_opened, think_close, stops);
    if (!mt.has_marker) return false;
    result.saw_tool_calls = true;
    result.text = mt.prose;
    for (const auto & [n, a] : mt.calls) result.tool_calls.push_back({n, a});
    if (mt.stop_hit) result.finish_reason = "stop";
    else if (!mt.calls.empty() && !mt.truncated) result.finish_reason = "tool_calls";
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
