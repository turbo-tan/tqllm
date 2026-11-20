#pragma once
// The architectures a Hugging Face folder can be opened as (hf_folder.hpp). A new architecture: one row in hf_arch.cpp
// plus its map function in arch_<name>.cpp, written with HfFolder's builders.
#include "hf_folder.hpp"

namespace tqllm {

struct HfArch {
    const char * hf;    // config.json architectures[0]
    const char * arch;  // the engine's general.architecture
    void (*map)(const HfFolder & h, GgufFile & f);
};

const HfArch * hf_arch(const std::string & hf_name);

// arch_minimax_m3.cpp, arch_minimax_m3_dspark.cpp
void hf_map_minimax_m3(const HfFolder & h, GgufFile & f);
void hf_map_minimax_m3_dspark(const HfFolder & h, GgufFile & f);
void hf_map_qwen4_exp(const HfFolder & h, GgufFile & f);  // arch_qwen4_exp.cpp
uint64_t hf_ple_row_width(const HfFolder & h, const std::string & table);  // arch_qwen4_exp.cpp: MLX 4-bit PLE tables only
void hf_map_qwen35(const HfFolder & h, GgufFile & f);     // arch_qwen35.cpp
void hf_map_inkling2_loop(const HfFolder & h, GgufFile & f);  // arch_inkling2_loop.cpp

}  // namespace tqllm
