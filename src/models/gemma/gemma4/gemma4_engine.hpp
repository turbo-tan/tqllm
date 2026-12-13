#pragma once
// Gemma 4 CUDA engine (dense E2B, E4B, 12B, 31B): GGUF loader, hybrid SWA/global KV-sharing, PLE, proportional RoPE.
#include "engine.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace tqllm {

// Returns true when `path` is a GGUF file whose general.architecture is "gemma4".
bool is_gemma4_gguf(const std::string & path);

// Builds a CUDA Gemma 4 dense engine (E2B / E4B / 12B / 31B).
std::unique_ptr<Engine> make_gemma4_engine(
    const std::string & path,
    const std::string & tokenizer,
    uint32_t context,
    int slots = 1,
    const EngineOptions & options = {}
);

}  // namespace tqllm
