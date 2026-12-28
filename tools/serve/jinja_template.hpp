#pragma once
// Chat template rendering with llama.cpp's Jinja engine (vendored in third_party/jinja, MIT, (c) the ggml authors).
// The native Qwen renderer in session.hpp stays the default; this path renders any template from the GGUF or a file,
// like llama.cpp --jinja, and is the reference the native renderer is tested against.
#include "nlohmann/json.hpp"

#include <algorithm>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tqserve {

struct TemplateEffortInfo {
    bool has_effort = false;
    bool verbatim = false;
    bool has_max = false;
    bool has_high = false;
    bool has_medium = false;
    std::string default_effort = "xhigh";
};

namespace detail {

inline bool is_ident_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

inline bool is_ws(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

inline size_t skip_ws(std::string_view s, size_t i) {
    while (i < s.size() && is_ws(s[i])) ++i;
    return i;
}

inline bool contains_ident(std::string_view s, std::string_view ident) {
    for (size_t pos = 0; (pos = s.find(ident, pos)) != std::string_view::npos; pos += ident.size()) {
        const bool left_ok = pos == 0 || !is_ident_char(s[pos - 1]);
        const bool right_ok = pos + ident.size() == s.size() || !is_ident_char(s[pos + ident.size()]);
        if (left_ok && right_ok) return true;
    }
    return false;
}

inline bool has_quoted_literal(std::string_view s, std::string_view lit) {
    for (char q : {'\'', '"'}) {
        for (size_t pos = 0; (pos = s.find(lit, pos)) != std::string_view::npos; pos += lit.size()) {
            if (pos > 0 && s[pos - 1] == q && pos + lit.size() < s.size() && s[pos + lit.size()] == q) return true;
        }
    }
    return false;
}

inline bool has_filter_default(std::string_view s, std::string_view val) {
    static constexpr std::string_view kDef = "default";
    for (size_t pos = 0; (pos = s.find(kDef, pos)) != std::string_view::npos; pos += kDef.size()) {
        if (pos > 0 && is_ident_char(s[pos - 1])) continue;
        size_t i = pos + kDef.size();
        if (i < s.size() && is_ident_char(s[i])) continue;
        i = skip_ws(s, i);
        if (i >= s.size() || s[i] != '(') continue;
        i = skip_ws(s, i + 1);
        if (i >= s.size() || (s[i] != '\'' && s[i] != '"')) continue;
        const char q = s[i++];
        if (i + val.size() >= s.size() || s.substr(i, val.size()) != val) continue;
        i += val.size();
        if (s[i++] != q) continue;
        i = skip_ws(s, i);
        if (i < s.size() && (s[i] == ',' || s[i] == ')')) return true;
    }
    return false;
}

inline bool has_else_literal(std::string_view s, std::string_view val) {
    static constexpr std::string_view kElse = "else";
    for (size_t pos = 0; (pos = s.find(kElse, pos)) != std::string_view::npos; pos += kElse.size()) {
        if (pos > 0 && is_ident_char(s[pos - 1])) continue;
        size_t i = pos + kElse.size();
        if (i >= s.size() || is_ident_char(s[i]) || !is_ws(s[i])) continue;
        i = skip_ws(s, i);
        if (i >= s.size() || (s[i] != '\'' && s[i] != '"')) continue;
        const char q = s[i++];
        if (i + val.size() >= s.size() || s.substr(i, val.size()) != val) continue;
        if (s[i + val.size()] == q) return true;
    }
    return false;
}

inline std::vector<std::string_view> extract_jinja_tags(std::string_view src) {
    std::vector<std::string_view> tags;
    for (size_t i = 0; i + 1 < src.size();) {
        if (src[i] == '{' && (src[i + 1] == '%' || src[i + 1] == '{' || src[i + 1] == '#')) {
            const char kind = src[i + 1];
            const char close0 = kind == '{' ? '}' : kind;
            if (kind == '#') {
                const size_t end = src.find("#}", i + 2);
                i = end == std::string_view::npos ? src.size() : end + 2;
                continue;
            }
            size_t j = i + 2;
            char quote = 0;
            while (j + 1 < src.size()) {
                const char c = src[j];
                if (quote) {
                    if (c == '\\' && j + 1 < src.size()) { j += 2; continue; }
                    if (c == quote) quote = 0;
                    ++j;
                } else if (c == '\'' || c == '"') {
                    quote = c;
                    ++j;
                } else if (c == close0 && src[j + 1] == '}') {
                    break;
                } else {
                    ++j;
                }
            }
            if (j + 1 < src.size()) {
                tags.push_back(src.substr(i + 2, j - (i + 2)));
                i = j + 2;
            } else {
                tags.push_back(src.substr(i + 2));
                break;
            }
        } else {
            ++i;
        }
    }
    if (tags.empty() && !src.empty()) tags.push_back(src);
    return tags;
}

inline std::string_view assigned_set_ident(std::string_view tag) {
    size_t i = skip_ws(tag, 0);
    if (i < tag.size() && (tag[i] == '-' || tag[i] == '+')) i = skip_ws(tag, i + 1);
    if (tag.substr(i, 3) != "set" || i + 3 >= tag.size() || !is_ws(tag[i + 3])) return {};
    i = skip_ws(tag, i + 3);
    const size_t beg = i;
    while (i < tag.size() && is_ident_char(tag[i])) ++i;
    if (i == beg) return {};
    const size_t eq = skip_ws(tag, i);
    if (eq >= tag.size() || tag[eq] != '=') return {};
    return tag.substr(beg, i - beg);
}

}  // namespace detail

inline TemplateEffortInfo detect_template_effort(std::string_view src) {
    TemplateEffortInfo info;
    const auto tags = detail::extract_jinja_tags(src);
    for (const auto tag : tags) {
        if (detail::contains_ident(tag, "reasoning_effort")) {
            info.has_effort = true;
            break;
        }
    }
    if (!info.has_effort) return info;

    std::vector<std::string_view> effort_vars = {"reasoning_effort", "effort_map", "reasoning_effort_map"};
    std::vector<std::string_view> effort_tags;
    for (const auto tag : tags) {
        bool related = false;
        for (const auto v : effort_vars) {
            if (detail::contains_ident(tag, v)) { related = true; break; }
        }
        if (!related) continue;
        effort_tags.push_back(tag);
        if (const auto lhs = detail::assigned_set_ident(tag); !lhs.empty()) {
            if (std::find(effort_vars.begin(), effort_vars.end(), lhs) == effort_vars.end()) {
                effort_vars.push_back(lhs);
            }
        }
    }

    bool mentions_xhigh = false;
    bool has_low = false;
    bool has_max_lit = false;
    bool has_effort_map_max = false;
    bool has_else_max_raw = false;
    bool has_default_max_raw = false;
    bool has_else_high = false;
    bool has_default_high = false;
    bool has_else_xhigh = false;
    bool has_default_xhigh = false;

    for (const auto tag : effort_tags) {
        if (detail::has_quoted_literal(tag, "xhigh")) mentions_xhigh = true;
        if (detail::has_quoted_literal(tag, "high")) info.has_high = true;
        if (detail::has_quoted_literal(tag, "medium")) info.has_medium = true;
        if (detail::has_quoted_literal(tag, "low")) has_low = true;
        if (detail::has_quoted_literal(tag, "max")) {
            has_max_lit = true;
            if (detail::contains_ident(tag, "effort_map") || detail::contains_ident(tag, "reasoning_effort_map")) {
                has_effort_map_max = true;
            }
        }
        if (detail::has_else_literal(tag, "max")) has_else_max_raw = true;
        if (detail::has_filter_default(tag, "max")) has_default_max_raw = true;
        if (detail::has_else_literal(tag, "high")) has_else_high = true;
        if (detail::has_filter_default(tag, "high")) has_default_high = true;
        if (detail::has_else_literal(tag, "xhigh")) has_else_xhigh = true;
        if (detail::has_filter_default(tag, "xhigh")) has_default_xhigh = true;
    }

    // Detect explicit effort-level "max" declarations (DS41-1214 effort_map or GLM-5.3 `else 'max'`)
    // without falsely matching unrelated `"max"` strings in xhigh-based templates (e.g. Qwen).
    const bool has_else_max = !mentions_xhigh && has_else_max_raw;
    const bool has_default_max = !mentions_xhigh && has_default_max_raw;
    const bool has_list_max = !mentions_xhigh && has_low && info.has_high && has_max_lit;
    info.has_max = has_effort_map_max || has_else_max || has_default_max || has_list_max;

    const bool defaults_to_xhigh = has_else_xhigh || has_default_xhigh;
    const bool defaults_to_high = has_else_high || has_default_high;
    const bool defaults_to_max = has_else_max || has_default_max;

    if (!mentions_xhigh || has_effort_map_max) {
        info.verbatim = true;
        info.default_effort = defaults_to_max ? "max" : defaults_to_xhigh ? "xhigh" : "high";
    } else if (!defaults_to_xhigh && (defaults_to_high || info.has_high)) {
        info.default_effort = "high";
    }
    return info;
}

// True when the chat template reads current_date and falls back to the clock (Muse Glimmer 1.5 does: it writes
// "Current date: <today>" into the system prompt unless the request or --chat-template-kwargs gives current_date).
// A template that only prints a given current_date, and never calls strftime_now, does not change with the day.
// tqserve says so once at the start, because the same question can then get another answer on another day (#518).
inline bool template_uses_current_date(std::string_view src) {
    return src.find("current_date") != std::string_view::npos && src.find("strftime_now") != std::string_view::npos;
}

// Rendered chat prompt plus sorted non-overlapping byte ranges [begin, end) originating from
// untrusted input strings (system/developer/user/tool messages and tools) where special-token
// spellings must remain literal text rather than atomic control tokens.
struct RenderedPrompt {
    std::string text;
    std::vector<std::pair<size_t, size_t>> literal_ranges;
    RenderedPrompt() = default;
    RenderedPrompt(std::string t, std::vector<std::pair<size_t, size_t>> r = {})
        : text(std::move(t)), literal_ranges(std::move(r)) {}
    RenderedPrompt(const char * t) : text(t ? t : "") {}
};

class JinjaTemplate {
public:
    explicit JinjaTemplate(const std::string & source);  // parses; throws std::runtime_error on a syntax error
    // messages / tools: JSON arrays (tools may be null); kwargs: extra template variables (chat_template_kwargs, e.g.
    // enable_thinking, reasoning_effort, preserve_thinking). mark_input marks non-assistant input strings so special
    // tokens in them stay literal in render_parts().
    RenderedPrompt render_parts(const tqllm::Json & messages, const tqllm::Json * tools, bool add_generation_prompt,
                                const tqllm::Json * kwargs, const std::string & bos_token = "",
                                const std::string & eos_token = "", bool mark_input = true) const;
    std::string render(const tqllm::Json & messages, const tqllm::Json * tools, bool add_generation_prompt,
                       const tqllm::Json * kwargs, const std::string & bos_token = "", const std::string & eos_token = "",
                       bool mark_input = false) const;

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

// The renderer tqserve --jinja serves chat with: bos_token / eos_token are the model's own BOS / EOS text, as HF
// apply_chat_template passes them. The chat path adds no BOS of its own (session.hpp prepare), so a template that opens
// with {{ bos_token }} (Gemma 4, Llama 3) rendered with "" sends the prompt without BOS; Gemma 4 then drifts (tqGem-E4B
// blind_ood: MOC flags on dealer tables, invented NEWS rows) while the same prompt with BOS matches HF token for token.
std::function<std::string(const tqllm::Json & messages, const tqllm::Json * tools, const tqllm::Json & kwargs)>
chat_renderer(std::shared_ptr<const JinjaTemplate> tpl, std::string bos_token, std::string eos_token);
// the same with the request's own text marked (render_parts mark_input): tqserve's chat path, so control-token spellings a
// client writes stay literal while the template's BOS / EOS and its own specials stay special
std::function<RenderedPrompt(const tqllm::Json &, const tqllm::Json *, const tqllm::Json &)>
chat_parts_renderer(std::shared_ptr<const JinjaTemplate> tpl, std::string bos_token, std::string eos_token);

}  // namespace tqserve
