#pragma once
// Muse-Glimmer-1.5 ATEM XML tool-call parser (moved out of session.hpp, which has a 2,000-line cap):
//   <atem:function_calls>
//   <atem:invoke name="fn">
//   <atem:parameter name="arg">value</atem:parameter>
//   </atem:invoke>
//   </atem:function_calls>
// Parameter bodies are NOT trimmed (per Muse's chat template: spaces for string values are preserved).
// Non-string parameters (unless listed in string_params) are coerced via JSON parsing.
#include <third_party/nlohmann/json.hpp>

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <string_view>

namespace tqserve {

inline std::string atem_trim(std::string_view x) {
    const auto a = x.find_first_not_of(" \t\r\n");
    if (a == std::string_view::npos) return "";
    return std::string(x.substr(a, x.find_last_not_of(" \t\r\n") - a + 1));
}

inline bool atem_is_ws(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

inline std::string atem_unescape_attr(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '&') {
            const std::string_view tail = s.substr(i);
            if (tail.starts_with("&amp;")) { out.push_back('&'); i += 4; continue; }
            if (tail.starts_with("&quot;")) { out.push_back('"'); i += 5; continue; }
            if (tail.starts_with("&#39;")) { out.push_back('\''); i += 4; continue; }
            if (tail.starts_with("&apos;")) { out.push_back('\''); i += 5; continue; }
            if (tail.starts_with("&lt;")) { out.push_back('<'); i += 3; continue; }
            if (tail.starts_with("&gt;")) { out.push_back('>'); i += 3; continue; }
        }
        out.push_back(s[i]);
    }
    return out;
}

inline bool atem_parse_name_attr(std::string_view open_tag, std::string & name_out) {
    size_t search = 0;
    while (search < open_tag.size()) {
        const size_t p = open_tag.find("name=", search);
        if (p == std::string_view::npos) return false;
        if (p > 0 && !atem_is_ws(open_tag[p - 1])) {
            search = p + 5;
            continue;
        }
        size_t v = p + 5;
        while (v < open_tag.size() && atem_is_ws(open_tag[v])) ++v;
        if (v >= open_tag.size()) return false;
        const char q = open_tag[v];
        if (q == '"' || q == '\'') {
            const size_t end = open_tag.find(q, v + 1);
            if (end == std::string_view::npos) return false;
            name_out = atem_unescape_attr(open_tag.substr(v + 1, end - v - 1));
            return !name_out.empty();
        }
        const size_t end = open_tag.find_first_of(" \t\r\n>/", v);
        name_out = atem_unescape_attr(open_tag.substr(v, end == std::string_view::npos ? std::string_view::npos : end - v));
        return !name_out.empty();
    }
    return false;
}

template <class JsonStrFn>
inline void append_xml_tool_param_value(
    std::string & args,
    const std::string & call_name,
    const std::string & key,
    const std::string & value,
    const std::map<std::string, std::set<std::string>> * string_params,
    JsonStrFn && jstr_fn
) {
    bool as_json = false;
    bool text_param = false;
    if (string_params) {
        if (const auto it = string_params->find(call_name); it != string_params->end()) {
            text_param = it->second.count(key) > 0;
        }
    }
    if (!text_param) {
        const std::string trimmed = atem_trim(value);
        if (trimmed == "True") {
            args += "true";
            as_json = true;
        } else if (trimmed == "False") {
            args += "false";
            as_json = true;
        } else {
            try {
                const auto j = tqllm::parse_json(value);
                as_json = (j.kind != tqllm::Json::String);
                if (as_json) args += dump(j);
            } catch (const std::exception &) {}
        }
    }
    if (!as_json) jstr_fn(args, value);
}

template <class ResT, class CallT, class JsonStrFn>
inline bool extract_atem_tool_calls_impl(
    ResT & r,
    const std::map<std::string, std::set<std::string>> * string_params,
    JsonStrFn && jstr_fn
) {
    static constexpr std::string_view kCallsOpen = "<atem:function_calls>";
    static constexpr std::string_view kInvOpen = "<atem:invoke ";
    static constexpr std::string_view kInvClose = "</atem:invoke>";
    static constexpr std::string_view kParOpen = "<atem:parameter ";
    static constexpr std::string_view kParClose = "</atem:parameter>";

    const size_t first_calls = r.text.find(kCallsOpen);
    const size_t first_inv = r.text.find(kInvOpen);
    if (first_calls == std::string::npos && first_inv == std::string::npos) return false;

    const size_t cut = std::min(first_calls, first_inv);
    size_t at = first_inv;
    while (at != std::string::npos) {
        at = r.text.find(kInvOpen, at);
        if (at == std::string::npos) break;
        const size_t tag_beg = at + kInvOpen.size();
        const size_t tag_end = r.text.find('>', tag_beg);
        if (tag_end == std::string::npos) break;
        const bool inv_self = (tag_end > tag_beg && r.text[tag_end - 1] == '/');
        const size_t open_len = (inv_self ? tag_end - 1 : tag_end) - tag_beg;
        const std::string_view open_tag(r.text.data() + tag_beg, open_len);
        CallT call;
        if (!atem_parse_name_attr(open_tag, call.name)) {
            at = tag_end + 1;
            continue;
        }
        if (inv_self) {
            call.arguments = "{}";
            r.tool_calls.push_back(std::move(call));
            at = tag_end + 1;
            continue;
        }

        std::string args = "{";
        size_t pos = tag_end + 1;
        bool inv_complete = false;
        while (pos < r.text.size()) {
            const size_t par_at = r.text.find(kParOpen, pos);
            const size_t inv_end = r.text.find(kInvClose, pos);
            if (par_at != std::string::npos && (inv_end == std::string::npos || par_at < inv_end)) {
                const size_t pbeg = par_at + kParOpen.size();
                const size_t pe = r.text.find('>', pbeg);
                if (pe == std::string::npos) break;
                const bool par_self = (pe > pbeg && r.text[pe - 1] == '/');
                const size_t popen_len = (par_self ? pe - 1 : pe) - pbeg;
                std::string key;
                if (!atem_parse_name_attr(std::string_view(r.text.data() + pbeg, popen_len), key)) {
                    pos = pe + 1;
                    continue;
                }
                std::string value;
                if (par_self) {
                    pos = pe + 1;
                } else {
                    const size_t val_beg = pe + 1;
                    const size_t val_end = r.text.find(kParClose, val_beg);
                    if (val_end == std::string::npos) break;
                    value.assign(r.text.data() + val_beg, val_end - val_beg);
                    pos = val_end + kParClose.size();
                }
                if (args.size() > 1) args += ", ";
                jstr_fn(args, key);
                args += ": ";
                append_xml_tool_param_value(args, call.name, key, value, string_params, jstr_fn);
            } else if (inv_end != std::string::npos) {
                call.arguments = args + "}";
                r.tool_calls.push_back(std::move(call));
                at = inv_end + kInvClose.size();
                inv_complete = true;
                break;
            } else {
                break;
            }
        }
        if (!inv_complete) break;
    }
    // Always strip the <atem:...> prefix so truncated XML on max_tokens never leaks into content.
    r.text = atem_trim(std::string_view(r.text).substr(0, cut));
    if (!r.tool_calls.empty()) r.finish_reason = "tool_calls";
    return true;
}

}  // namespace tqserve
