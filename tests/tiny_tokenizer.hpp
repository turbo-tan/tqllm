#pragma once
// A GPT-2 style tokenizer for tests/grammar.cpp: one token per byte, a few JSON words, the special tokens of a chat model.
#include "tqllm/tokenizer.hpp"
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <random>

struct TinyTokenizer {
    tqllm::Tokenizer tok;
    int tokens = 0;
    TinyTokenizer() { reload(false); }
    void reload(bool reversed) {  // reversed: the same bytes under other ids
        std::string b; uint64_t n = 0;
        auto u32 = [](std::string & s, uint32_t v) { s.append(reinterpret_cast<const char *>(&v), 4); };
        auto u64 = [](std::string & s, uint64_t v) { s.append(reinterpret_cast<const char *>(&v), 8); };
        auto str = [&](std::string & s, const std::string & x) { u64(s, x.size()); s += x; };
        auto kv = [&](const char * k, const std::string & v) { str(b, k); u32(b, 8); str(b, v); ++n; };
        std::vector<std::string> toks; std::vector<int32_t> types;
        int extra = 0;
        for (int c = 0; c < 256; ++c) {  // GPT-2's byte alphabet
            const bool plain = (c >= 33 && c <= 126) || (c >= 161 && c <= 172) || c >= 174;
            const int cp = plain ? c : 256 + extra++;
            std::string s;
            if (cp < 128) s += char(cp); else { s += char(0xC0 | (cp >> 6)); s += char(0x80 | (cp & 63)); }
            toks.push_back(s); types.push_back(1);
        }
        if (reversed) std::reverse(toks.begin(), toks.end());
        for (const char * s : {"{\"", "\":", "\"}", "label", "true", "false", "stop", "noise", "12"}) { toks.push_back(s); types.push_back(1); }
        for (const char * s : {"<|im_end|>", "</think>", "<tool_call>"}) { toks.push_back(s); types.push_back(3); }
        tokens = int(toks.size());
        kv("general.architecture", "qwen35"); kv("tokenizer.ggml.model", "gpt2"); kv("tokenizer.ggml.pre", "qwen35");
        str(b, "tokenizer.ggml.tokens"); u32(b, 9); u32(b, 8); u64(b, toks.size()); for (auto & t : toks) str(b, t); ++n;
        str(b, "tokenizer.ggml.token_type"); u32(b, 9); u32(b, 5); u64(b, types.size()); for (auto t : types) u32(b, uint32_t(t)); ++n;
        str(b, "tokenizer.ggml.merges"); u32(b, 9); u32(b, 8); u64(b, 0); ++n;
        str(b, "tokenizer.ggml.eos_token_id"); u32(b, 4); u32(b, uint32_t(toks.size() - 3)); ++n;
        std::string h = "GGUF"; u32(h, 3); u64(h, 0); u64(h, n);
        const auto path = std::filesystem::temp_directory_path() / ("tq-grammar-" + std::to_string(std::random_device{}()) + ".gguf");
        std::ofstream(path, std::ios::binary) << h << b;
        try { tok.load(path.string()); } catch (...) { std::filesystem::remove(path); throw; }
        std::filesystem::remove(path);
    }
};
