// #225: tqserve --model <RCO shard>.gguf (Flash-Next GSQ-RCO, type-42 Q2_0 experts, no .tqfn manifest).
// Before the Flash-Next loader opens the file in its GsqRco dialect, tqserve asks a few questions of it:
// the architecture (engine match) and whether it is a pplx embedding model. Each of those needs only the header;
// a full Native-dialect open rejects type 42 ("unsupported GGUF tensor type 42"), which stopped the direct load.
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "gguf.hpp"
#include "pplx_embed.hpp"

static void write_rco_gguf(const std::filesystem::path & path) {
    std::vector<char> buf;
    auto push_bytes = [&](const void * p, size_t n) { const auto * c = static_cast<const char *>(p); buf.insert(buf.end(), c, c + n); };
    auto push_u32 = [&](uint32_t v) { push_bytes(&v, 4); };
    auto push_u64 = [&](uint64_t v) { push_bytes(&v, 8); };
    auto push_str = [&](const std::string & s) { push_u64(s.size()); push_bytes(s.data(), s.size()); };
    push_bytes("GGUF", 4);
    push_u32(3);
    push_u64(1);  // one tensor
    push_u64(1);  // one key
    push_str("general.architecture");
    push_u32(8);  // string
    push_str("qwen4exp");
    push_str("blk.1.ffn_down_exps.weight");
    push_u32(2);
    push_u64(64);
    push_u64(2);
    push_u32(42);  // GGML Q2_0 as written by the RCO converter: 64 values in 18 bytes
    push_u64(0);
    while (buf.size() % 32) buf.push_back(0);
    buf.resize(buf.size() + 2 * 18, 0);
    std::filesystem::create_directories(path.parent_path());
    std::ofstream(path, std::ios::binary).write(buf.data(), std::streamsize(buf.size()));
}

int main() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("tqllm_rco_direct_" + std::to_string(::getpid()));
    const fs::path model = dir / "Qwen3.8-Flash-Next-GSQ-RCO.gguf";
    write_rco_gguf(model);
    int failures = 0;
    try {
        if (tqllm::gguf_architecture(model.string()) != "qwen4exp") { printf("FAIL architecture\n"); ++failures; }
    } catch (const std::exception & e) { printf("FAIL gguf_architecture threw: %s\n", e.what()); ++failures; }
    try {
        if (tqllm::PplxEmbedder::is_embedding_gguf(model.string())) { printf("FAIL taken for an embedding model\n"); ++failures; }
    } catch (const std::exception & e) { printf("FAIL is_embedding_gguf threw: %s\n", e.what()); ++failures; }
    fs::remove_all(dir);
    printf(failures ? "rco_direct_model: %d failure(s)\n" : "rco_direct_model: OK\n", failures);
    return failures ? 1 : 0;
}
