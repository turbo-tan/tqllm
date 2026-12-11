#pragma once
// The architectures a Hugging Face folder can be opened as (hf_folder.hpp). A new architecture: one row in hf_arch.cpp
// plus its map function in arch_<name>.cpp, written with HfFolder's builders.
#include "hf_folder.hpp"
#include "fitq_mat.hpp"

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
std::vector<bool> qwen4_exp_metadata(const HfFolder & h, GgufFile & f, const std::vector<double> & ple_layers);
void fitq_map_qwen4_exp(const fitq::File & source, const HfFolder & h, GgufFile & f);
void hf_map_qwen35(const HfFolder & h, GgufFile & f);     // arch_qwen35.cpp
void hf_map_inkling2_loop(const HfFolder & h, GgufFile & f);  // arch_inkling2_loop.cpp
void hf_map_nanbeige(const HfFolder & h, GgufFile & f);       // arch_nanbeige.cpp

}  // namespace tqllm
