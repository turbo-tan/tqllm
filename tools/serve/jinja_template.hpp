#pragma once
// Chat template rendering with llama.cpp's Jinja engine (vendored in third_party/jinja, MIT, (c) the ggml authors).
// The native Qwen renderer in session.hpp stays the default; this path renders any template from the GGUF or a file,
// like llama.cpp --jinja, and is the reference the native renderer is tested against.
#include "nlohmann/json.hpp"

#include <functional>
#include <memory>
#include <string>

namespace tqserve {

class JinjaTemplate {
public:
    explicit JinjaTemplate(const std::string & source);  // parses; throws std::runtime_error on a syntax error
    // messages / tools: JSON arrays (tools may be null); kwargs: extra template variables (chat_template_kwargs, e.g.
    // enable_thinking, reasoning_effort, preserve_thinking). mark_input marks user strings so special tokens in them are not parsed.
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

}  // namespace tqserve
