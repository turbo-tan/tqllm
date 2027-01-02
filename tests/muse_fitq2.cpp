// A Muse Glimmer 1.5 folder in the FITQ 2.0 layout is read as a text model. Published low-thinking Muse files use this layout
// (2027-01-02); before, the loader looked for model.embed_tokens.weight and refused the folder.
#include "gguf.hpp"
#include "hf_folder.hpp"
#include "muse_fitq2_folder.hpp"

#include <cmath>
#include <cstdio>

#include <unistd.h>

using namespace tqllm;

static int failures = 0;
static void req(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

int main() {
    namespace fs = std::filesystem;
    using muse_fitq2_folder::H, muse_fitq2_folder::V;
    const fs::path dir = fs::temp_directory_path() / ("tqllm_muse_fitq2_" + std::to_string(::getpid()));
    fs::remove_all(dir);
    fs::create_directories(dir);
    muse_fitq2_folder::write(dir);

    try {
        req(hf_folder_arch(dir.string()) == "muse-glimmer", "the folder is a Muse Glimmer folder");
        const GgufFile f = gguf_open(dir.string());
        const auto & T = f.tensors;
        const auto & emb = T.at("token_embd.weight");
        req(emb.ne == std::vector<uint64_t>{H, V} && bool(emb.gather), "token table read by row from the int8row table");
        std::vector<float> row(H);
        emb.gather({3}, row.data());
        bool finite = true, any = false;
        for (float v : row) finite = finite && std::isfinite(v), any = any || v != 0.0f;
        req(finite && any, "a gathered token row holds finite, non-zero values");
        req(T.at("output.weight").type == GGML_FITQ2_PLAIN8 && T.at("output.weight").ne == std::vector<uint64_t>{H, V},
            "the head is the plain8 matrix, not the tied token table");
        req(T.at("blk.0.ffn_down.weight").type == GGML_FITQ2_FQ4, "layer 0 down_proj stays packed fq4");
        req(T.at("blk.1.ffn_down.weight").type == GGML_BF16, "layer 1 down_proj stays BF16");
        req(T.at("output_norm.weight").ne == std::vector<uint64_t>{H}, "final norm read");
        for (const auto & [name, t] : T) req(name.find("vision") == std::string::npos, "no vision tensor in the text model");
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        ++failures;
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
    if (failures) return 1;
    std::puts("muse-fitq2: ok");
    return 0;
}
