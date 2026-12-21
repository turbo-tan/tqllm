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
// Sidecars listed in FITQ meta.source_files are always SHA-256 verified; unlisted ones fall back to regular files in dir.
bool hf_has_sidecar(const std::filesystem::path & dir, const fitq::File * fitq, const char * name);
std::string hf_read_sidecar(const std::filesystem::path & dir, const fitq::File * fitq, const char * name);

// arch_minimax_m3.cpp, arch_minimax_m3_dspark.cpp
void hf_map_minimax_m3(const HfFolder & h, GgufFile & f);
void hf_map_minimax_m3_dspark(const HfFolder & h, GgufFile & f);
void hf_map_ds41(const HfFolder & h, GgufFile & f);
void hf_map_ds41_dspark(const HfFolder & h, GgufFile & f);
void hf_map_qwen4_exp(const HfFolder & h, GgufFile & f);  // arch_qwen4_exp.cpp
std::vector<bool> qwen4_exp_metadata(const HfFolder & h, GgufFile & f, const std::vector<double> & ple_layers);
void fitq_map_qwen4_exp(const fitq::File & source, const HfFolder & h, GgufFile & f);
void hf_map_qwen35(const HfFolder & h, GgufFile & f);     // arch_qwen35.cpp
void hf_map_inkling2_loop(const HfFolder & h, GgufFile & f);  // arch_inkling2_loop.cpp
void hf_map_nanbeige(const HfFolder & h, GgufFile & f);       // arch_nanbeige.cpp
void hf_map_nemochonk(const HfFolder & h, GgufFile & f);      // arch_nemochonk.cpp
void hf_map_muse_glimmer(const HfFolder & h, GgufFile & f);   // arch_muse_glimmer.cpp
void hf_map_dflash2(const HfFolder & h, GgufFile & f);        // arch_dflash2.cpp
// zero-based HF target_layer_ids -> one-based dflash.target_layers (arch_dflash2.cpp)
std::vector<double> dflash2_target_layers_from_hf(const std::vector<double> & hf_ids);
// one-based dflash.target_layers of a DFlash2 GGUF, with the known off-by-one Muse files corrected (arch_dflash2.cpp)
std::vector<double> dflash2_target_layers_from_gguf(const std::vector<double> & stored, int hidden);

}  // namespace tqllm
