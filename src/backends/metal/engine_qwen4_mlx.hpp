#pragma once
#include "../../engine/engine.hpp"

namespace tqllm {
std::unique_ptr<Engine> make_mlx_qwen4_engine(const std::string& model, const std::string& tokenizer,
                                              uint32_t context, int slots, const EngineOptions& options);
}
