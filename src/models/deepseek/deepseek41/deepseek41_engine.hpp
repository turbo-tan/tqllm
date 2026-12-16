#pragma once
// DeepSeek-V4.1-Flash-1214 CUDA inference engine.
#include "engine.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tqllm {

class TpComm;

std::unique_ptr<Engine> make_deepseek41_engine(
    const std::string & path,
    const std::string & tokenizer,
    uint32_t context,
    int slots = 1,
    const EngineOptions & options = {});

std::unique_ptr<Engine> make_deepseek41_split_engine(
    const std::string & path,
    const std::string & tokenizer,
    uint32_t context,
    int slots,
    std::shared_ptr<TpComm> tp,
    const std::vector<uint32_t> & split_at = {});

}  // namespace tqllm
