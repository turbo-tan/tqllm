#pragma once
// JSON text writers shared by the server's response builders (no CUDA, no engine).
#include <third_party/nlohmann/json.hpp>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <string>
#include <string_view>

namespace tqserve {

// an id no other answer of this server has: the time and a counter
inline std::string new_id(const char * prefix) {
    static std::atomic<unsigned long long> n{0};
    char b[64];
    std::snprintf(b, sizeof b, "%s_%llx%06llx", prefix, static_cast<unsigned long long>(std::time(nullptr)), ++n);
    return b;
}

inline bool take_json_utf8(std::string_view value, size_t & i) {
    const size_t start = i;
    const auto c = static_cast<unsigned char>(value[i++]);
    const size_t extra = c < 0xC2 ? 0 : c < 0xE0 ? 1 : c < 0xF0 ? 2 : c < 0xF5 ? 3 : 0;
    while (i < value.size() && i < start + 1 + extra) {
        const auto next = static_cast<unsigned char>(value[i]);
        if (next < 0x80 || next > 0xBF) break;
        if (i == start + 1 &&
            ((c == 0xE0 && next < 0xA0) || (c == 0xED && next > 0x9F) ||
             (c == 0xF0 && next < 0x90) || (c == 0xF4 && next > 0x8F))) break;
        ++i;
    }
    return extra && i == start + 1 + extra;
}

inline bool valid_json_text(std::string_view text) {
    auto digit = [](char c) { return c >= '0' && c <= '9'; };
    auto digits = [&](size_t & at) {
        const size_t start = at;
        while (at < text.size() && digit(text[at])) ++at;
        return at > start;
    };
    // Validate number lexemes before substituting null so the metadata parser can check structure without rounding or overflow.
    std::string syntax;
    syntax.reserve(text.size());
    bool quoted = false;
    for (size_t at = 0; at < text.size();) {
        const char c = text[at];
        if (quoted) {
            if (static_cast<unsigned char>(c) >= 0x80) {
                const size_t start = at;
                if (!take_json_utf8(text, at)) return false;
                syntax += text.substr(start, at - start);
                continue;
            }
            syntax += text[at++];
            if (c == '\\' && at < text.size()) syntax += text[at++];
            else if (c == '"') quoted = false;
        } else if (digit(c) || c == '-') {
            if (c == '-') ++at;
            if (at < text.size() && text[at] == '0') ++at;
            else if (!digits(at)) return false;
            if (at < text.size() && text[at] == '.') {
                ++at;
                if (!digits(at)) return false;
            }
            if (at < text.size() && (text[at] == 'e' || text[at] == 'E')) {
                ++at;
                if (at < text.size() && (text[at] == '+' || text[at] == '-')) ++at;
                if (!digits(at)) return false;
            }
            if (at < text.size() && std::string_view(" \t\r\n,]}").find(text[at]) == std::string_view::npos) return false;
            syntax += "null";
        } else {
            if (std::string_view("\" \t\r\n{}[],:truefalsn").find(c) == std::string_view::npos) return false;
            quoted = c == '"';
            syntax += text[at++];
        }
    }
    try { (void)tqllm::parse_json(syntax); }
    catch (const std::runtime_error &) { return false; }
    catch (const std::invalid_argument &) { return false; }
    return true;
}

inline void keep_number_text(tqllm::Json & v, const std::string & source) {
    if (v.kind == tqllm::Json::Number) v.str = source.substr(v.src_begin, v.src_end - v.src_begin);
    for (auto & item : v.arr) keep_number_text(item, source);
    for (auto & entry : v.obj) keep_number_text(entry.second, source);
}

inline tqllm::Json parse_prompt_arguments(const std::string & text) {
    if (!valid_json_text(text)) return tqllm::parse_json(text);  // preserve legacy handling of malformed arguments
    auto parsed = tqllm::Parser(text, tqllm::Parser::Numbers::Defer).parse();
    keep_number_text(parsed, text);
    return parsed;
}

inline void jstr(std::string & out, const std::string & value) {
    out.push_back('"');
    for (size_t i = 0; i < value.size();) {
        const auto c = static_cast<unsigned char>(value[i]);
        if (c >= 0x80) {
            // Token decoding can produce invalid or incomplete UTF-8. Keep the JSON valid
            // and consume only the valid prefix of a malformed sequence.
            const size_t start = i;
            if (take_json_utf8(value, i)) out.append(value, start, i - start);
            else out += "\\ufffd";
            continue;
        }
        ++i;
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char b[7];
                    std::snprintf(b, sizeof(b), "\\u%04x", c);
                    out += b;
                } else out.push_back(static_cast<char>(c));
        }
    }
    out.push_back('"');
}

// Compact JSON with Python json.dumps separators (", " and ": "), as the chat template's tojson renders tools.
inline void dump(std::string & out, const tqllm::Json & v) {
    switch (v.kind) {
        case tqllm::Json::Null: out += "null"; break;
        case tqllm::Json::Bool: out += v.num != 0 ? "true" : "false"; break;
        case tqllm::Json::Number: {
            if (!v.str.empty()) { out += v.str; break; }  // a validated literal from historical tool arguments
            char b[32];
            if (v.num == std::floor(v.num) && std::fabs(v.num) < 1e15) std::snprintf(b, sizeof(b), "%.0f", v.num);
            else std::snprintf(b, sizeof(b), "%.17g", v.num);
            out += b;
            break;
        }
        case tqllm::Json::String: jstr(out, v.str); break;
        case tqllm::Json::Raw: out += v.str; break;
        case tqllm::Json::Array:
            out.push_back('[');
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out += ", ";
                dump(out, v.arr[i]);
            }
            out.push_back(']');
            break;
        case tqllm::Json::Object:
            out.push_back('{');
            for (size_t i = 0; i < v.obj.size(); ++i) {
                if (i) out += ", ";
                jstr(out, v.obj[i].first);
                out += ": ";
                dump(out, v.obj[i].second);
            }
            out.push_back('}');
            break;
    }
}

inline std::string dump(const tqllm::Json & v) {
    std::string out;
    dump(out, v);
    return out;
}

} // namespace tqserve
