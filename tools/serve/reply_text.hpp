#pragma once
// Reply-text helpers of the chat path that need no session state (moved out of session.hpp, which has a 2,000-line cap):
// whether a client returns the reasoning, and where orphan tool-call closing tags start at the end of prose.
#include <third_party/nlohmann/json.hpp>

#include <algorithm>
#include <exception>
#include <string>
#include <string_view>

namespace tqserve {

// whether the client returns reasoning: an assistant message of its request carries some
inline bool returns_reasoning(const std::string & body) {
    try {
        const auto root = tqllm::parse_json(body);
        const auto * messages = root.get("messages");
        if (!messages || messages->kind != tqllm::Json::Array) return false;
        for (const auto & m : messages->arr) {
            const auto * role = m.kind == tqllm::Json::Object ? m.get("role") : nullptr;
            if (!role || role->kind != tqllm::Json::String || role->str != "assistant") continue;
            for (const char * key : {"reasoning_content", "thinking"})
                if (const auto * r = m.get(key); r && r->kind == tqllm::Json::String && !r->str.empty()) return true;
        }
    } catch (const std::exception &) {}
    return false;
}

// Closing tags of the tool-call syntax at the end of plain prose, with no call before them: the model echoes them
// after a long tool-using conversation ("... done.\n</parameter>"). They are never answer text: where the trailing run
// of such tags (and whitespace) starts, or t.size() when the text does not end with one. `partial`: a tail that may still
// grow into one of them counts too (streaming holds it back until the next token decides).
inline size_t orphan_tool_tail(std::string_view t, bool partial = false) {
    static constexpr std::string_view closers[] = {
        "</" "parameter>", "</" "function>", "</" "tool_call>",
        "</atem:parameter>", "</atem:invoke>", "</atem:function_calls>",
        "</ parameter>", "</ invoke>", "</ calls>",
        "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>",
        "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke>",
        "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>"
    };
    auto ws = [](char c) { return c == ' ' || c == '\n' || c == '\t' || c == '\r'; };
    size_t end = t.size();
    if (partial) {
        size_t hold = 0;
        for (const auto & m : closers)
            for (size_t k = std::min(end, m.size() - 1); k > hold; --k)
                if (t.compare(end - k, k, m.substr(0, k)) == 0) { hold = k; break; }
        end -= hold;
    }
    bool any = false;
    for (bool cut = true; cut;) {
        cut = false;
        size_t e = end;
        while (e > 0 && ws(t[e - 1])) --e;
        for (const auto & m : closers)
            if (e >= m.size() && t.compare(e - m.size(), m.size(), m) == 0) { end = e - m.size(); cut = any = true; break; }
    }
    if (any) while (end > 0 && ws(t[end - 1])) --end;
    return end;
}

}  // namespace tqserve
