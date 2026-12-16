#pragma once
// The chat template as tqserve renders it for one model: bos_token / eos_token are that model's BOS / EOS text, as HF
// apply_chat_template passes them. tqserve and tqtop both build their renderer here, so the debugging tool scores the
// prompt the server sends. The chat path adds no BOS of its own (session.hpp prepare): a template that opens with
// {{ bos_token }} (Gemma 4, Mistral, Llama 4) gets its BOS only from this text.
#include "jinja_template.hpp"
#include "tqllm/tokenizer.hpp"

#include <memory>
#include <string>

namespace tqserve {

inline std::function<std::string(const tqllm::Json &, const tqllm::Json *, const tqllm::Json &)>
model_chat_renderer(const std::string & template_source, const tqllm::Tokenizer & tokenizer) {
    return chat_renderer(std::make_shared<const JinjaTemplate>(template_source), tokenizer.piece(tokenizer.bos_id()),
                         tokenizer.piece(tokenizer.eos_id()));
}

// tqserve's chat path: the model's BOS / EOS text and the request's own text marked literal (render_parts mark_input)
inline std::function<RenderedPrompt(const tqllm::Json &, const tqllm::Json *, const tqllm::Json &)>
model_chat_parts_renderer(const std::string & template_source, const tqllm::Tokenizer & tokenizer) {
    return chat_parts_renderer(std::make_shared<const JinjaTemplate>(template_source), tokenizer.piece(tokenizer.bos_id()),
                               tokenizer.piece(tokenizer.eos_id()));
}

}  // namespace tqserve
