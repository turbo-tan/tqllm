#pragma once
// Chat template rendering with llama.cpp's Jinja engine (vendored in third_party/jinja, MIT, (c) the ggml authors).
// The native Qwen renderer in session.hpp stays the default; this path renders any template from the GGUF or a file,
// like llama.cpp --jinja, and is the reference the native renderer is tested against.
#include "nlohmann/json.hpp"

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
    std::string default_effort = "xhigh";
};

inline TemplateEffortInfo detect_template_effort(std::string_view src) {
    TemplateEffortInfo info;
    info.has_effort = src.find("reasoning_effort") != std::string_view::npos;
    if (!info.has_effort) return info;
    const bool mentions_xhigh = src.find("xhigh") != std::string_view::npos;
    // Detect explicit effort-level "max" declarations (DS41-1214 effort_map or GLM-5.3 `else 'max'`)
    // without falsely matching unrelated `"max"` strings in xhigh-based templates (e.g. Qwen).
    const bool has_effort_map_max = src.find("effort_map") != std::string_view::npos &&
                                    (src.find("\"max\"") != std::string_view::npos || src.find("'max'") != std::string_view::npos);
    const bool has_else_max = !mentions_xhigh &&
                              (src.find("else 'max'") != std::string_view::npos || src.find("else \"max\"") != std::string_view::npos);
    info.has_max = has_effort_map_max || has_else_max;
    if (!mentions_xhigh || has_effort_map_max) {
        info.verbatim = true;
        info.default_effort = has_else_max ? "max" : "high";
    }
    return info;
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

}  // namespace tqserve
