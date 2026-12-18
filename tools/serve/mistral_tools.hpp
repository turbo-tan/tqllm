#pragma once
// Mistral Tekken v15 (NemoChonk) special-token tool-call extraction:
// [TOOL_CALLS]<name>[ARGS]<json> tokens are control tokens stripped by Tokenizer::decode(),
// so they must be parsed directly from output token IDs.
#include "tqllm/tokenizer.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace tqserve {

template <typename TrimFn, typename OpensThinkFn, typename ToolCallT, typename ReqT, typename ResultT>
inline bool extract_mistral_tool_calls_impl(const tqllm::Tokenizer & tokenizer, const ReqT & req,
                                            const std::vector<uint32_t> & output, ResultT & result,
                                            const std::string & think_close, TrimFn trim_fn,
                                            OpensThinkFn opens_think_fn) {
    const uint32_t tc_id = tokenizer.special_id("[TOOL_CALLS]");
    const uint32_t args_id = tokenizer.special_id("[ARGS]");
    if (tc_id == ~0u || args_id == ~0u) return false;

    auto ans_begin = output.begin();
    if (req.thinking || opens_think_fn(tokenizer, output)) {
        const auto think_end = tokenizer.encode(think_close);
        const auto at = think_end.size() == 1 ? std::find(output.begin(), output.end(), think_end[0]) : output.end();
        if (at == output.end()) return false;
        ans_begin = at + 1;
    }
    const auto first_tc = std::find(ans_begin, output.end(), tc_id);
    if (first_tc == output.end()) return false;

    std::string prose = tokenizer.decode({ans_begin, first_tc});
    for (const auto & stop : req.stop)
        if (const auto p = stop.empty() ? std::string::npos : prose.find(stop); p != std::string::npos) prose.resize(p);
    result.text = trim_fn(prose);

    auto cur = first_tc;
    while (cur != output.end()) {
        auto seg_begin = cur + 1;
        auto next_tc = std::find(seg_begin, output.end(), tc_id);
        auto args_pos = std::find(seg_begin, next_tc, args_id);
        ToolCallT call;
        call.name = trim_fn(tokenizer.decode({seg_begin, args_pos}));
        std::string raw_args = (args_pos != next_tc) ? trim_fn(tokenizer.decode({args_pos + 1, next_tc})) : std::string();
        call.arguments = raw_args.empty() ? "{}" : raw_args;
        if (!call.name.empty()) result.tool_calls.push_back(std::move(call));
        cur = next_tc;
    }
    if (!result.tool_calls.empty()) {
        result.finish_reason = "tool_calls";
        return true;
    }
    return false;
}

}  // namespace tqserve
