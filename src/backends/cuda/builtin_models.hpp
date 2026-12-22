#pragma once
// Per-model registrations of a CUDA build (builtin_<model>.cpp), called in match order by builtin_cuda.cpp.
namespace tqllm {
void register_nemochonk();
void register_ds41();
void register_qwen35();
}  // namespace tqllm
