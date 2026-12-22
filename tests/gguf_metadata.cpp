// #225: header-only GGUF readers (tokenizer, architecture probe) open a file whose tensors are a type this build only
// reads under another dialect (RCO's type 42); the full Native open still rejects it.
#include "gguf.hpp"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

using namespace tqllm;
template<class T> static void put(std::vector<char> & b, T v) {
    const auto p = reinterpret_cast<const char *>(&v); b.insert(b.end(), p, p + sizeof(v));
}
static void text(std::vector<char> & b, const std::string & s) { put<uint64_t>(b, s.size()); b.insert(b.end(), s.begin(), s.end()); }

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char * what) { if (!ok) { std::printf("FAIL %s\n", what); ++failures; } };
    // one type-42 tensor; `name` adds general.name
    auto build = [](const std::string & name) {
        std::vector<char> h = {'G', 'G', 'U', 'F'};
        put<uint32_t>(h, 3); put<uint64_t>(h, 1); put<uint64_t>(h, name.empty() ? 2 : 3);
        text(h, "general.architecture"); put<uint32_t>(h, 8); text(h, "qwen4exp");
        text(h, "tokenizer.ggml.model"); put<uint32_t>(h, 8); text(h, "gpt2");
        if (!name.empty()) { text(h, "general.name"); put<uint32_t>(h, 8); text(h, name); }
        text(h, "blk.1.ffn_down_exps.weight"); put<uint32_t>(h, 1); put<uint64_t>(h, 64);
        put<uint32_t>(h, 42); put<uint64_t>(h, 0);
        h.resize((h.size() + 31) / 32 * 32);
        h.resize(h.size() + 18, 0);  // one 64-element Q2_0 block
        return h;
    };
    const auto h = build("");
    const auto path = std::filesystem::temp_directory_path() / ("tqllm-meta-" + std::to_string(getpid()) + ".gguf");
    { std::ofstream out(path, std::ios::binary); out.write(h.data(), std::streamsize(h.size())); }
    bool native_threw = false;
    try { (void)gguf_open(path.string()); } catch (const std::exception &) { native_threw = true; }
    check(native_threw, "Native open still rejects tensor type 42");
    const GgufFile m = gguf_open(path.string(), GgufDialect::Metadata);
    check(m.has("tokenizer.ggml.model") && m.str("tokenizer.ggml.model") == "gpt2", "Metadata open reads the key/values");
    check(m.tensors.empty(), "Metadata open reads no tensor table");
    check(gguf_architecture(path.string()) == "qwen4exp", "gguf_architecture opens a type-42 GGUF");
    const GgufFile rco = gguf_open(path.string(), GgufDialect::GsqRco);
    check(rco.tensors.size() == 1, "GsqRco open still maps type 42");
    std::filesystem::remove(path);
    // #322: a file that names itself GSQ-RCO opens in the Native dialect (tqserve, every engine loader) with type 42 as GSQ Q2_0
    {
        const auto g = build("Muse Glimmer 1.5 30B GSQ-RCO");
        { std::ofstream out(path, std::ios::binary); out.write(g.data(), std::streamsize(g.size())); }
        bool ok = false;
        try {
            const GgufFile n = gguf_open(path.string());
            ok = n.tensors.size() == 1 && n.tensors.begin()->second.type == GGML_GSQ_Q2_0;
        } catch (const std::exception &) {}
        check(ok, "Native open maps type 42 to GSQ Q2_0 when general.name says GSQ-RCO");
        std::filesystem::remove(path);
    }
    // #322: drafters written with every tensor padded to 4 dims are still matrices; a real 3-D tensor is not
    {
        GgufTensor t;
        t.ne = {33280, 6656, 1, 1}; check(gguf_is_matrix(t), "4-D tensor padded with 1s is a matrix");
        t.ne = {64, 32}; check(gguf_is_matrix(t), "2-D tensor is a matrix");
        t.ne = {64, 32, 2}; check(!gguf_is_matrix(t), "3-D tensor is not a matrix");
        t.ne = {64}; check(!gguf_is_matrix(t), "1-D tensor is not a matrix");
    }
    std::printf("gguf metadata: %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
