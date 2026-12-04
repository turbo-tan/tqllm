#pragma once
#include "hf_folder.hpp"
#include <filesystem>
#include <fstream>
#include <string>

namespace tqllm {
// --tokenizer when given; otherwise a GGUF model carries its own tokenizer; "" = none found (the tool reports usage)
inline std::string tokenizer_for(const std::string & model, const std::string & tokenizer) {
    if (!tokenizer.empty()) return tokenizer;
    const std::string ext = ".gguf";
    if (model.size() > ext.size() && model.compare(model.size() - ext.size(), ext.size(), ext) == 0) return model;
    if (hf_folder(model)) return model;  // tokenizer.json of the folder
    const std::string tqfn = ".tqfn";
    if (model.size() > tqfn.size() && model.compare(model.size() - tqfn.size(), tqfn.size(), tqfn) == 0) {
        std::ifstream in(model);  // a Flash-Next manifest: its first gguf= shard carries the tokenizer
        for (std::string line; std::getline(in, line);) {
            if (line.rfind("gguf=", 0) != 0) continue;
            const std::filesystem::path p = line.substr(5);
            return p.is_absolute() ? p.string() : (std::filesystem::path(model).parent_path() / p).string();
        }
    }
    return "";
}
}  // namespace tqllm
