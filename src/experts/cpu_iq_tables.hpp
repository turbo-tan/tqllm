#pragma once
// Internal read-only GGUF IQ grid tables shared between cpu_iq.cpp (FP32) and cpu_iq_q8.cpp (Q8_K).
#include <cstdint>

namespace tqllm { namespace cpu { namespace iq_detail {

extern const uint64_t kIq2XxsGrid[256];
extern const uint64_t kIq2XsGrid[512];
extern const uint64_t kIq2SGrid[1024];
extern const uint32_t kIq3XxsGrid[256];
extern const uint32_t kIq3SGrid[512];
extern const uint64_t kIq1SGrid[2048];
extern const uint8_t  kSignsIq2Xs[128];

}}}  // namespace tqllm::cpu::iq_detail
