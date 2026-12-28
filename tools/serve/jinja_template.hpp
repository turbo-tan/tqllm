#pragma once
// Chat template rendering with llama.cpp's Jinja engine (vendored in third_party/jinja, MIT, (c) the ggml authors).
// The native Qwen renderer in session.hpp stays the default; this path renders any template from the GGUF or a file,
// like llama.cpp --jinja, and is the reference the native renderer is tested against.
#include "nlohmann/json.hpp"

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

inline TemplateEffortInfo detect_template_effort(std::string_view src) {
    TemplateEffortInfo info;
    info.has_effort = src.find("reasoning_effort") != std::string_view::npos;
    if (!info.has_effort) return info;
    const bool mentions_xhigh = src.find("xhigh") != std::string_view::npos;
    info.has_high = src.find("'high'") != std::string_view::npos || src.find("\"high\"") != std::string_view::npos;
    info.has_medium = src.find("'medium'") != std::string_view::npos || src.find("\"medium\"") != std::string_view::npos;
    // Detect explicit effort-level "max" declarations (DS41-1214 effort_map or GLM-5.3 `else 'max'`)
    // without falsely matching unrelated `"max"` strings in xhigh-based templates (e.g. Qwen).
    const bool has_effort_map_max = src.find("effort_map") != std::string_view::npos &&
                                    (src.find("\"max\"") != std::string_view::npos || src.find("'max'") != std::string_view::npos);
    const bool has_else_max = !mentions_xhigh &&
                              (src.find("else 'max'") != std::string_view::npos || src.find("else \"max\"") != std::string_view::npos);
    const bool has_list_max = !mentions_xhigh &&
                              (src.find("'low'") != std::string_view::npos || src.find("\"low\"") != std::string_view::npos) &&
                              info.has_high &&
                              (src.find("'max'") != std::string_view::npos || src.find("\"max\"") != std::string_view::npos);
    info.has_max = has_effort_map_max || has_else_max || has_list_max;
    const bool has_else_high = src.find("else 'high'") != std::string_view::npos || src.find("else \"high\"") != std::string_view::npos;
    const bool mentions_else_xhigh = src.find("else 'xhigh'") != std::string_view::npos || src.find("else \"xhigh\"") != std::string_view::npos;
    const bool mentions_default_xhigh = src.find("default('xhigh'") != std::string_view::npos || src.find("default(\"xhigh\"") != std::string_view::npos;
    if (!mentions_xhigh || has_effort_map_max) {
        info.verbatim = true;
        info.default_effort = has_else_max ? "max" : "high";
    } else if (has_else_high || (info.has_high && !mentions_else_xhigh && !mentions_default_xhigh)) {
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
