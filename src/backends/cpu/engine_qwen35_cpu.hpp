#pragma once
// Native pure-CPU Qwen3.5 / Qwen3.5-MoE engine for tqLLM (src/backends/cpu).
// Zero llama.cpp / ggml dependency. Combines tqVrm (Bitloom) 64-byte pre-bound workspaces & split-chain SIMD
// with tqLLM's AVX2 INT8 kq_matvec/kq_matmul, multi-slot batched spec_step GEMM, exact GatedDeltaNet + KV
// prefix snapshot ring (plus cross-slot share_kept prompt park), sparse/exact tqSense readouts, and zero-RAM
// prompt+output N-gram suffix self-speculation.

#include "engine.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace tqllm {

bool cpu_qwen35_supported(const std::filesystem::path & path, std::string * why = nullptr);

std::unique_ptr<Engine> make_cpu_qwen35_engine(
    const std::string & weights,
    const std::string & tokenizer,
    uint32_t context,
    int n_slots,
    const EngineOptions & options
);

}  // namespace tqllm
