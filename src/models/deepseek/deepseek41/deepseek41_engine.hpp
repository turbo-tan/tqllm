#pragma once
// DeepSeek-V4.1-Flash-1214 CUDA inference engine.
#include "engine.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace tqllm {

std::unique_ptr<Engine> make_deepseek41_engine(
    const std::string & path,
    const std::string & tokenizer,
    uint32_t context,
    int slots = 1,
    const EngineOptions & options = {});

}  // namespace tqllm
