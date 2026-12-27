#pragma once
// Inkling-2 tool calls: the text of a reply -> its calls (session.hpp has a 2,000-line cap).
#include "atem_tools.hpp"
#include "json_out.hpp"

#include <exception>
#include <string>

namespace tqserve {

// Inkling-2: each call is <|message_model|>NAME<|content_invoke_tool_json|>{"name":NAME,"args":{...}}<|end_message|>; the
// detokenizer drops the special tokens, so the text holds NAME{"name":"NAME","args":{...}} per call
inline size_t json_object_end(const std::string & t, size_t open) {  // index after the '}' matching t[open], or npos
    int depth = 0;
    bool str = false;
    for (size_t i = open; i < t.size(); ++i) {
        const char c = t[i];
        if (str) { if (c == '\\') ++i; else if (c == '"') str = false; continue; }
        if (c == '"') str = true;
        else if (c == '{') ++depth;
        else if (c == '}' && --depth == 0) return i + 1;
    }
    return std::string::npos;
}
// Where a call without an end starts: at the bare name in front of its JSON (`at`); npos without one. `value`: behind the
// "name" key; the name in there may be cut as well.
inline size_t inkling_open_call(const std::string & t, size_t at, size_t value) {
    const size_t before = t.find_last_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.:/", at == 0 ? 0 : at - 1);
    const size_t word = at == 0 ? 0 : before == std::string::npos ? 0 : before + 1;
    value = t.find_first_not_of(" \t\r\n", value);
    if (word == at || (value != std::string::npos && t[value] != '"')) return std::string::npos;
    if (value == std::string::npos) return word;
    const size_t end = t.find('"', ++value);
    const std::string name = t.substr(value, end == std::string::npos ? end : end - value);
    if (end == std::string::npos) {
        const size_t start = t.substr(word, at - word).find(name);
        return start == std::string::npos ? start : word + start;
    }
    return !name.empty() && at - word >= name.size() && t.compare(at - name.size(), name.size(), name) == 0 ? at - name.size() : std::string::npos;
}
template <class ResT>
inline void extract_inkling_tool_calls(ResT & r) {
    // a reply that starts with a call (no thinking message, e.g. right after a tool result) ends its first message at
    // <|end_message|> like a thinking block would: the split then put the call in reasoning; move it back
    if (r.text.find("{\"name\":") == std::string::npos && r.reasoning.find("{\"name\":") != std::string::npos) {
        r.text = r.reasoning + r.text;
        r.reasoning.clear();
    }
    static const std::string key = "{\"name\":";
    size_t first = std::string::npos, at = 0;
    std::string left;
    bool open = false;
    while ((at = r.text.find(key, at)) != std::string::npos) {
        const size_t end = json_object_end(r.text, at);
        if (end == std::string::npos) {  // half a call; without its name in front it is JSON of the answer
            const size_t start = inkling_open_call(r.text, at, at + key.size());
            if (first == std::string::npos && start == std::string::npos) break;
            if (first == std::string::npos) first = start;
            left += r.text.substr(start == std::string::npos ? at : start);
            open = true;
            break;
        }
        const auto unreadable = [&] {  // in front of the first call it is part of the prose already
            if (first != std::string::npos) left += r.text.substr(at, end - at);
            at = end;
        };
        tqllm::Json j;
        try { j = tqllm::parse_json(r.text.substr(at, end - at)); }
        catch (const std::exception &) { unreadable(); continue; }
        const auto * name = j.get("name");
        const auto * args = j.get("args");
        if (!name || name->kind != tqllm::Json::String || !args || args->kind != tqllm::Json::Object) { unreadable(); continue; }
        size_t start = at;
        if (start >= name->str.size() && r.text.compare(start - name->str.size(), name->str.size(), name->str) == 0) start -= name->str.size();
        if (first == std::string::npos) first = start;
        typename decltype(r.tool_calls)::value_type call;
        call.name = name->str;
        call.arguments = r.text.substr(at, end - at);
        const auto ap = call.arguments.find("\"args\":");
        call.arguments = call.arguments.substr(ap + 7, call.arguments.size() - ap - 8);
        r.tool_calls.push_back(std::move(call));
        at = end;
    }
    if (!r.tool_calls.empty() || open) end_tool_calls(r, first, left, open);
}

}  // namespace tqserve
