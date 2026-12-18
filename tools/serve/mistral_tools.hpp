#pragma once
// Mistral Tekken v15 (NemoChonk) special-token tool-call extraction:
// [TOOL_CALLS]<name>[ARGS]<json> tokens are control tokens stripped by Tokenizer::decode(),
// so they must be parsed directly from output token IDs while respecting stop boundaries and JSON validity.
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
inline std::string normalize_mistral_effort(std::string & effort, bool thinking_named, bool thinking, bool effort_named) {
    if (thinking_named && !thinking && !effort_named) effort = "low";
    if (effort == "medium") effort = "high";
    else if (effort == "off" || effort == "none" || effort == "minimal") effort = "low";
    else if (effort == "xhigh") effort = "max";
    if (effort != "low" && effort != "high" && effort != "max") return "reasoning_effort must be low, high or max";
    return {};
}

struct MistralToolParse {
    bool handled = false;
    bool stop_hit = false;
    std::string prose;
    std::vector<std::pair<std::string, std::string>> calls;
};

// Parse Mistral [TOOL_CALLS]<name>[ARGS]<json> tool calls from `output` (past any `think_close` token when `has_thinking`).
// Sets `handled = true` when either a stop string truncated prose before [TOOL_CALLS] (`stop_hit = true`, empty `calls`)
// or >= 1 valid JSON-object tool call was parsed.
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

    std::string prose = tokenizer.decode({ans_begin, first_tc});
    if (const size_t sp = mistral_find_earliest_stop(prose, stops); sp != std::string::npos) {
        prose.resize(sp);
        out.prose = mistral_trim(prose);
        out.stop_hit = true;
        out.handled = true;
        return out;
    }

    auto cur = first_tc;
    while (cur != output.end()) {
        auto seg_begin = cur + 1;
        auto next_tc = std::find(seg_begin, output.end(), tc_id);
        auto args_pos = std::find(seg_begin, next_tc, args_id);
        if (args_pos == next_tc) break;  // truncated before [ARGS]

        std::string name_raw = tokenizer.decode({seg_begin, args_pos});
        if (mistral_find_earliest_stop(name_raw, stops) != std::string::npos) break;
        std::string name = mistral_trim(name_raw);
        if (name.empty()) break;

        std::string args_raw = tokenizer.decode({args_pos + 1, next_tc});
        bool stopped_in_args = false;
        if (const size_t sp = mistral_find_earliest_stop(args_raw, stops); sp != std::string::npos) {
            args_raw.resize(sp);
            stopped_in_args = true;
        }
        std::string args = mistral_trim(args_raw);
        if (args.empty()) break;  // incomplete/truncated JSON arguments
        try {
            const auto parsed = tqllm::parse_json(args);
            if (parsed.kind != tqllm::Json::Object) break;
        } catch (const std::exception &) {
            break;  // malformed or truncated JSON
        }
        out.calls.emplace_back(std::move(name), std::move(args));
        if (stopped_in_args) break;
        cur = next_tc;
    }
    if (out.calls.empty()) return out;
    out.prose = mistral_trim(prose);
    out.handled = true;
    return out;
}

}  // namespace tqserve
