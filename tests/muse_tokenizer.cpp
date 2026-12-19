// Tests Muse-Glimmer-1.5 HF tokenizer loading (arch_muse_glimmer.cpp + hf_folder.cpp + Tokenizer):
// llama4 o200k pre-tokenization, special IDs (200000..200092), eot/eom EOG detection,
// add_bos_token: null handling (with and without TemplateProcessing BOS), and encode/decode round-trip.
#include "tqllm/tokenizer.hpp"
#include "gguf.hpp"
#include "hf_folder.hpp"
#include "platform/os_file.hpp"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

void write_minimal_muse_config(const fs::path & dir, uint64_t vocab_size) {
    // Use a tiny hidden size (8) and vocab=200100? Keep payload tiny with a separate small-vocab check or 2-byte zero tensors.
    // Wait: embed_tokens is [vocab_size, 8] BF16 -> 200100 * 8 * 2 = 3.2 MB (fast in /tmp).
    const uint64_t H = 8, QD = 16, KD = 8, FF = 16;
    {
        std::ofstream cfg(dir / "config.json");
        cfg << R"({"architectures":["MuseGlimmerForConditionalGeneration"],"text_config":{)"
            << R"("num_hidden_layers":1,"vocab_size":)" << vocab_size
            << R"(,"max_position_embeddings":4096,"hidden_size":)" << H << R"(,"intermediate_size":)" << FF << R"(,)"
            << R"("num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,)"
            << R"("rms_norm_eps":1e-5,"post_norm_eps":1e-8,"sliding_window":2048,)"
            << R"("layer_types":["sliding_attention"],"layer_rope_theta":{"sliding_attention":500000.0},)"
            << R"("qk_scale_factor":3.87,"output_multiplier":0.19611613513818404,"final_logit_softcapping":20.0}})";
    }
    struct Entry { std::string name; std::vector<uint64_t> shape; uint64_t bytes; };
    std::vector<Entry> es;
    auto add = [&](const std::string & n, std::vector<uint64_t> sh) {
        uint64_t elems = 1;
        for (auto d : sh) elems *= d;
        es.push_back({n, std::move(sh), elems * 2u});
    };
    const std::string P = "model.language_model.";
    const std::string s = P + "layers.0.";
    add(P + "embed_tokens.weight", {vocab_size, H});
    add(P + "norm.weight", {H});
    add("lm_head.weight", {vocab_size, H});
    add(s + "input_layernorm.weight", {H});
    add(s + "post_attention_layernorm.weight", {H});
    add(s + "pre_feedforward_layernorm.weight", {H});
    add(s + "post_feedforward_layernorm.weight", {H});
    add(s + "self_attn.q_proj.weight", {QD, H});
    add(s + "self_attn.k_proj.weight", {KD, H});
    add(s + "self_attn.v_proj.weight", {KD, H});
    add(s + "self_attn.gate_proj.weight", {QD, H});
    add(s + "self_attn.o_proj.weight", {H, QD});
    add(s + "mlp.gate_proj.weight", {FF, H});
    add(s + "mlp.up_proj.weight", {FF, H});
    add(s + "mlp.down_proj.weight", {H, FF});

    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < es.size(); ++i) {
        if (i) hdr += ",";
        const uint64_t end = off + es[i].bytes;
        hdr += "\"" + es[i].name + "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t j = 0; j < es[i].shape.size(); ++j) {
            if (j) hdr += ",";
            hdr += std::to_string(es[i].shape[j]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
        off = end;
    }
    hdr += "}";
    while ((hdr.size() % 8u) != 0u) hdr.push_back(' ');
    const uint64_t hlen = hdr.size();
    std::ofstream st(dir / "model.safetensors", std::ios::binary);
    st.write(reinterpret_cast<const char *>(&hlen), sizeof(hlen));
    st.write(hdr.data(), std::streamsize(hdr.size()));
    std::vector<char> zeros(65536, 0);
    for (uint64_t rem = off; rem > 0;) {
        const size_t chunk = size_t(std::min<uint64_t>(rem, zeros.size()));
        st.write(zeros.data(), std::streamsize(chunk));
        rem -= chunk;
    }
}

void write_tokenizer_files(const fs::path & dir, const std::string & post_processor_json, const std::string & add_bos_json,
                           bool include_eom_in_cfg = false) {
    {
        std::ofstream tj(dir / "tokenizer.json");
        // Byte-level GPT-2 pieces for ASCII test characters plus merged words ("Hello", "'m", "123", "456", "7", " world").
        // Use \u0120 (U+0120 = UTF-8 0xC4 0xA0) for GPT-2 space prefix in pure ASCII JSON.
        tj << R"({
            "version": "1.0",
            "added_tokens": [
                {"id": 200000, "content": "<|begin_of_text|>", "special": true},
                {"id": 200001, "content": "<|end_of_text|>", "special": true},
                {"id": 200007, "content": "<|eom|>", "special": true},
                {"id": 200008, "content": "<|eot|>", "special": true},
                {"id": 200018, "content": "<|finetune_right_pad|>", "special": true},
                {"id": 200080, "content": "<|image_start|>", "special": true},
                {"id": 200081, "content": "<|image_end|>", "special": true},
                {"id": 200092, "content": "<|patch|>", "special": true}
            ],
            "post_processor": )" << post_processor_json << R"(,
            "model": {
                "type": "BPE",
                "vocab": {
                    "\u0120": 0, "H": 1, "e": 2, "l": 3, "o": 4, "w": 5, "r": 6, "d": 7,
                    ",": 8, "!": 9, "I": 10, "'": 11, "m": 12, " ": 13,
                    "0": 14, "1": 15, "2": 16, "3": 17, "4": 18, "5": 19, "6": 20, "7": 21,
                    "He": 22, "ll": 23, "llo": 24, "Hello": 25,
                    "\u0120w": 26, "\u0120wo": 27, "\u0120wor": 28, "\u0120worl": 29, "\u0120world": 30,
                    "'m": 31, "12": 32, "123": 33, "45": 34, "456": 35
                },
                "merges": [
                    "H e", "l l", "ll o", "He llo",
                    "\u0120 w", "\u0120w o", "\u0120wo r", "\u0120wor l", "\u0120worl d",
                    "' m", "1 2", "12 3", "4 5", "45 6"
                ]
            }
        })";
    }
    {
        std::ofstream tc(dir / "tokenizer_config.json");
        tc << R"({
            "add_bos_token": )" << add_bos_json << R"(,
            "bos_token": "<|begin_of_text|>",
            "eos_token": "<|end_of_text|>",
            "pad_token": "<|finetune_right_pad|>")"
           << (include_eom_in_cfg ? ",\n            \"eom_token\": \"<|eom|>\"" : "") << R"(
        })";
    }
}

}  // namespace

int main() {
    const fs::path base = fs::temp_directory_path() / ("tqllm_muse_tok_" + std::to_string(tqllm::os::process_id()));
    fs::remove_all(base);
    struct Cleanup {
        fs::path p;
        ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); }
    } cleanup{base};

    const uint64_t V = 200100;

    // 1. add_bos_token: null with post_processor: null -> add_bos() == false, EOG checks, round-trip.
    {
        const fs::path d1 = base / "no_bos";
        fs::create_directories(d1);
        write_minimal_muse_config(d1, V);
        write_tokenizer_files(d1, "null", "null");

        const tqllm::GgufFile g = tqllm::gguf_open(d1.string());
        assert(g.str("tokenizer.ggml.pre") == "llama4");
        assert(uint32_t(g.num("tokenizer.ggml.bos_token_id")) == 200000u);
        assert(uint32_t(g.num("tokenizer.ggml.eos_token_id")) == 200001u);
        assert(uint32_t(g.num("tokenizer.ggml.padding_token_id")) == 200018u);
        assert(!g.has("tokenizer.ggml.eom_token_id"));
        assert(uint32_t(g.num("tokenizer.ggml.eot_token_id")) == 200008u);
        assert(g.num("tokenizer.ggml.add_bos_token") == 0.0);

        tqllm::Tokenizer tok;
        tok.load(d1.string());
        assert(tok.bos_id() == 200000u);
        assert(tok.eos_id() == 200001u);
        assert(!tok.add_bos());
        assert(tok.is_eog(200001u));
        assert(!tok.is_eog(200007u));
        assert(tok.is_eog(200008u));
        assert(!tok.is_eog(200000u));
        assert(!tok.is_eog(200080u));
        assert(!tok.is_eog(200092u));

        assert(tok.special_id("<|image_start|>") == 200080u);
        assert(tok.special_id("<|image_end|>") == 200081u);
        assert(tok.special_id("<|patch|>") == 200092u);

        // o200k digit grouping (\p{N}{1,3}) and contraction ('m).
        const auto d_ids = tok.encode("1234567");
        assert((d_ids == std::vector<uint32_t>{33u, 35u, 21u}));
        assert(tok.decode(d_ids) == "1234567");

        const std::string text = "Hello, world! I'm 1234567";
        const auto ids = tok.encode(text);
        assert(tok.decode(ids) == text);

        // Special tokens matched atomically around text.
        const auto mm_ids = tok.encode("<|begin_of_text|>Hello<|image_start|><|patch|><|image_end|><|eot|>");
        assert((mm_ids == std::vector<uint32_t>{200000u, 25u, 200080u, 200092u, 200081u, 200008u}));
        assert(tok.decode(mm_ids) == "Hello");
    }

    // 2. add_bos_token: null with TemplateProcessing BOS -> add_bos() == true.
    {
        const fs::path d2 = base / "with_bos_pp";
        fs::create_directories(d2);
        write_minimal_muse_config(d2, V);
        const std::string pp = R"({
            "type": "Sequence",
            "processors": [
                {"type": "ByteLevel", "trim_offsets": false},
                {
                    "type": "TemplateProcessing",
                    "single": [
                        {"SpecialToken": {"id": "<|begin_of_text|>", "type_id": 0}},
                        {"Sequence": {"id": "A", "type_id": 0}}
                    ]
                }
            ]
        })";
        write_tokenizer_files(d2, pp, "null");
        tqllm::Tokenizer tok;
        tok.load(d2.string());
        assert(tok.add_bos());
    }

    // 3. Even if tokenizer_config.json explicitly sets "eom_token": "<|eom|>",
    //    arch_muse_glimmer must erase tokenizer.ggml.eom_token_id so <|eom|> is not EOG.
    {
        const fs::path d3 = base / "eom_in_cfg";
        fs::create_directories(d3);
        write_minimal_muse_config(d3, V);
        write_tokenizer_files(d3, "null", "null", true);
        const tqllm::GgufFile g = tqllm::gguf_open(d3.string());
        assert(!g.has("tokenizer.ggml.eom_token_id"));
        assert(uint32_t(g.num("tokenizer.ggml.eot_token_id")) == 200008u);
        tqllm::Tokenizer tok;
        tok.load(d3.string());
        assert(tok.is_eog(200001u));
        assert(tok.is_eog(200008u));
        assert(!tok.is_eog(200007u));
    }

    std::printf("test-muse-tokenizer: ALL PASS\n");
    return 0;
}
