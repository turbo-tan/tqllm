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

inline bool xml_param_listed(
    const std::map<std::string, std::set<std::string>> * params,
    const std::string & call_name,
    const std::string & key
) {
    if (!params) return false;
    const auto it = params->find(call_name);
    return it != params->end() && it->second.count(key) > 0;
}

struct ParamSchemaTypes {
    bool allows_string = false;
    bool allows_bool = false;
    bool has_type_info = false;
};

inline std::string decode_json_pointer_token(std::string_view tok) {
    std::string out;
    out.reserve(tok.size());
    for (size_t i = 0; i < tok.size(); ++i) {
        if (tok[i] == '~' && i + 1 < tok.size()) {
            if (tok[i + 1] == '1') { out.push_back('/'); ++i; continue; }
            if (tok[i + 1] == '0') { out.push_back('~'); ++i; continue; }
        }
        out.push_back(tok[i]);
    }
    return out;
}

inline const tqllm::Json * resolve_local_schema_ref(
    const std::string & ref, const tqllm::Json * defs, const tqllm::Json * definitions
) {
    auto lookup = [](const tqllm::Json * bag, std::string_view key_sv) -> const tqllm::Json * {
        if (!bag || bag->kind != tqllm::Json::Object) return nullptr;
        return bag->get(decode_json_pointer_token(key_sv));
    };
    if (ref.rfind("#/$defs/", 0) == 0) return lookup(defs, std::string_view(ref).substr(8));
    if (ref.rfind("#/definitions/", 0) == 0) return lookup(definitions, std::string_view(ref).substr(14));
    return nullptr;
}

inline ParamSchemaTypes inspect_tool_param_schema(
    const tqllm::Json & sch, const tqllm::Json * defs, const tqllm::Json * definitions,
    std::set<std::string> & visiting, int depth = 0
) {
    ParamSchemaTypes res;
    if (sch.kind != tqllm::Json::Object || depth >= 16) return res;
    if (const auto * ref = sch.get("$ref"); ref && ref->kind == tqllm::Json::String) {
        res.has_type_info = true;
        if (!visiting.count(ref->str)) {
            if (const auto * target = resolve_local_schema_ref(ref->str, defs, definitions)) {
                visiting.insert(ref->str);
                const auto sub = inspect_tool_param_schema(*target, defs, definitions, visiting, depth + 1);
                visiting.erase(ref->str);
                res.allows_string |= sub.allows_string;
                res.allows_bool |= sub.allows_bool;
            }
        }
    }
    if (const auto * ty = sch.get("type")) {
        res.has_type_info = true;
        auto check_type = [&](const std::string & t) {
            if (t == "string") res.allows_string = true;
            else if (t == "boolean") res.allows_bool = true;
        };
        if (ty->kind == tqllm::Json::String) check_type(ty->str);
        else if (ty->kind == tqllm::Json::Array)
            for (const auto & x : ty->arr) if (x.kind == tqllm::Json::String) check_type(x.str);
    }
    if (const auto * en = sch.get("enum"); en && en->kind == tqllm::Json::Array) {
        res.has_type_info = true;
        for (const auto & x : en->arr) {
            if (x.kind == tqllm::Json::String) res.allows_string = true;
            else if (x.kind == tqllm::Json::Bool) res.allows_bool = true;
        }
    }
    if (const auto * c = sch.get("const")) {
        res.has_type_info = true;
        if (c->kind == tqllm::Json::String) res.allows_string = true;
        else if (c->kind == tqllm::Json::Bool) res.allows_bool = true;
    }
    for (const char * k : {"anyOf", "oneOf", "allOf"}) {
        if (const auto * arr = sch.get(k); arr && arr->kind == tqllm::Json::Array) {
            res.has_type_info = true;
            for (const auto & branch : arr->arr) {
                const auto sub = inspect_tool_param_schema(branch, defs, definitions, visiting, depth + 1);
                res.allows_string |= sub.allows_string;
                res.allows_bool |= sub.allows_bool;
            }
        }
    }
    return res;
}

inline std::map<std::string, std::set<std::string>> tool_no_py_bool_params(const tqllm::Json & tools) {
    std::map<std::string, std::set<std::string>> out;
    if (tools.kind != tqllm::Json::Array) return out;
    for (const auto & t : tools.arr) {
        const auto * fn = t.kind == tqllm::Json::Object ? t.get("function") : nullptr;
        const auto * name = fn && fn->kind == tqllm::Json::Object ? fn->get("name") : nullptr;
        const auto * params = fn && fn->kind == tqllm::Json::Object ? fn->get("parameters") : nullptr;
        const auto * props = params && params->kind == tqllm::Json::Object ? params->get("properties") : nullptr;
        if (!name || name->kind != tqllm::Json::String || !props || props->kind != tqllm::Json::Object) continue;
        const auto * defs = params->get("$defs");
        const auto * definitions = params->get("definitions");
        for (const auto & [key, sch] : props->obj) {
            std::set<std::string> visiting;
            const auto info = inspect_tool_param_schema(sch, defs, definitions, visiting);
            const bool allow_py_bool = !info.allows_string && (info.allows_bool || !info.has_type_info);
            if (!allow_py_bool) out[name->str].insert(key);
        }
    }
    return out;
}

template <class JsonStrFn>
inline void append_xml_tool_param_value(
    std::string & args,
    const std::string & call_name,
    const std::string & key,
    const std::string & value,
    const std::map<std::string, std::set<std::string>> * string_params,
    JsonStrFn && jstr_fn,
    const std::map<std::string, std::set<std::string>> * no_py_bool_params = nullptr
) {
    bool as_json = false;
    const bool text_param = xml_param_listed(string_params, call_name, key);
    const bool no_py_bool = text_param || xml_param_listed(no_py_bool_params, call_name, key);
    if (!text_param) {
        const std::string trimmed = atem_trim(value);
        if (!no_py_bool && trimmed == "True") {
            args += "true";
            as_json = true;
        } else if (!no_py_bool && trimmed == "False") {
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

// The one end of every text format's parser. `left`: what looked like a call and could not be read as one; `open`: the last
// call has no end. A reply the model ended keeps `left` in its answer, so nothing disappears without a word. A reply cut by
// the client's own stop text strips `left` and keeps "stop". A reply cut by the token limit or engine never emits a
// half-written call in `tool_calls`, preserves `left` in `text`, and keeps "length".
template <class ResT>
inline void end_tool_calls(ResT & r, size_t prose_end, const std::string & left, bool open) {
    const bool cut = r.finish_reason == "length" || r.at_stop_text, keep = !r.at_stop_text && !left.empty();
    if (r.tool_calls.empty() && keep) return;
    std::string text = atem_trim(std::string_view(r.text).substr(0, prose_end));
    if (keep) text += (text.empty() ? "" : "\n") + atem_trim(left);
    r.text = std::move(text);
    if (!r.tool_calls.empty() && !(cut && open)) r.finish_reason = "tool_calls";
}

inline size_t atem_cut_opener(std::string_view t, size_t from) {
    static constexpr std::string_view kCallsOpen = "<atem:function_calls>";
    static constexpr std::string_view kCallsClose = "</atem:function_calls>";
    static constexpr std::string_view kInvOpen = "<atem:invoke ";
    for (size_t p = t.find('<', from); p != std::string_view::npos; p = t.find('<', p + 1)) {
        const std::string_view tail = t.substr(p);
        if (tail.starts_with(kCallsOpen)) {
            const size_t rest = tail.find_first_not_of(" \t\r\n", kCallsOpen.size());
            if (rest != std::string_view::npos && tail.substr(rest).starts_with(kCallsClose)) {
                p += rest + kCallsClose.size() - 1;
                continue;
            }
            return p;
        }
        if (tail.starts_with("<atem:invoke") || kCallsOpen.starts_with(tail) || kInvOpen.starts_with(tail))
            return p;
    }
    return std::string_view::npos;
}

template <class ResT, class CallT, class JsonStrFn>
inline bool extract_atem_tool_calls_impl(
    ResT & r,
    const std::map<std::string, std::set<std::string>> * string_params,
    JsonStrFn && jstr_fn,
    const std::map<std::string, std::set<std::string>> * no_py_bool_params = nullptr
) {
    static constexpr std::string_view kCallsOpen = "<atem:function_calls>";
    static constexpr std::string_view kInvOpen = "<atem:invoke ";
    static constexpr std::string_view kInvClose = "</atem:invoke>";
    static constexpr std::string_view kParOpen = "<atem:parameter ";
    static constexpr std::string_view kParClose = "</atem:parameter>";

    const size_t first_calls = r.text.find(kCallsOpen);
    const size_t first_inv = r.text.find(kInvOpen);
    if (first_calls == std::string::npos && first_inv == std::string::npos) return false;

    const size_t prose_end = std::min(first_calls, first_inv);
    const bool cut = r.finish_reason == "length" || r.at_stop_text;
    std::string left;
    bool open = false;
    size_t at = first_inv;
    if (at == std::string::npos) {
        left = atem_trim(std::string_view(r.text).substr(first_calls + kCallsOpen.size()));
        open = left.empty();
        if (left == "</atem:function_calls>") left.clear();
        else if (open && cut) left = r.text.substr(first_calls);
    }
    while (at != std::string::npos) {
        const size_t next_inv = r.text.find(kInvOpen, at);
        if (next_inv == std::string::npos) break;
        at = next_inv;
        const size_t tag_beg = at + kInvOpen.size();
        const size_t tag_end = r.text.find('>', tag_beg);
        if (tag_end == std::string::npos) {
            left += r.text.substr(at);
            open = true;
            break;
        }
        const bool inv_self = (tag_end > tag_beg && r.text[tag_end - 1] == '/');
        const size_t open_len = (inv_self ? tag_end - 1 : tag_end) - tag_beg;
        const std::string_view open_tag(r.text.data() + tag_beg, open_len);
        CallT call;
        if (!atem_parse_name_attr(open_tag, call.name)) {
            const size_t next = r.text.find(kInvOpen, tag_end + 1);
            left += r.text.substr(at, next == std::string::npos ? next : next - at);
            at = next;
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
        for (;;) {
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
                append_xml_tool_param_value(args, call.name, key, value, string_params, jstr_fn, no_py_bool_params);
            } else if (inv_end != std::string::npos) {
                call.arguments = args + "}";
                r.tool_calls.push_back(std::move(call));
                at = inv_end + kInvClose.size();
                inv_complete = true;
                break;
            } else {
                // Every parameter is closed and the model ended the reply: only the closing tag is missing. Anything else
                // behind the last parameter is the start of a further one.
                const std::string tail = atem_trim(std::string_view(r.text).substr(pos));
                if (!cut && (tail.empty() || tail == "</atem:function_calls>")) {
                    call.arguments = args + "}";
                    r.tool_calls.push_back(std::move(call));
                    at = std::string::npos;
                    inv_complete = true;
                }
                break;
            }
        }
        if (!inv_complete) {
            left += r.text.substr(at);
            open = true;
            break;
        }
    }
    if (cut && !open && !r.tool_calls.empty() && at != std::string::npos) {
        if (const size_t p = atem_cut_opener(r.text, at); p != std::string::npos) {
            left += r.text.substr(p);
            open = true;
        }
    }
    end_tool_calls(r, prose_end, left, open);
    return true;
}

}  // namespace tqserve
