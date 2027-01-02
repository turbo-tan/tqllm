#pragma once
// A small Muse Glimmer 1.5 folder in the FITQ 2.0 layout (fitq_manifest.json): the text model under model.language_model.,
// the token table stored int8row (.weight.q + .weight.scales), the head plain8 with input signs, layer matrices packed
// or BF16, and a vision tower that the text model does not read. Used by muse_fitq2.cpp (loader) and muse_fitq2_gpu.cu (engine).
#include "fitq_mat.hpp"
#include "hf_test_util.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace muse_fitq2_folder {

using namespace tqllm;
using tqllm_test::SafetensorEntry;

// 192 rows in the head: a real vocabulary (202,048) is no multiple of 128.
constexpr uint64_t L = 2, H = 128, NH = 2, HD = 128, FF = 256, V = 192, QD = NH * HD, KD = HD;

inline SafetensorEntry u32_rand(const std::vector<uint64_t> & shape, uint32_t seed) {
    uint64_t n = 1;
    for (uint64_t d : shape) n *= d;
    std::vector<char> b(size_t(n * 4u));
    for (uint64_t i = 0; i < n; ++i) {
        seed = seed * 1664525u + 1013904223u;
        std::memcpy(b.data() + i * 4u, &seed, 4u);
    }
    return {"U32", shape, std::move(b)};
}

inline SafetensorEntry u8_rand(uint64_t rows, uint64_t cols, uint32_t seed) {
    std::vector<char> b(size_t(rows * cols));
    for (auto & c : b) {
        seed = seed * 1664525u + 1013904223u;
        c = char(uint8_t(seed >> 24));
    }
    return {"U8", {rows, cols}, std::move(b)};
}

inline SafetensorEntry positive(const char * dtype, uint64_t rows, float lo, float span, uint32_t seed) {
    const bool f16 = std::strcmp(dtype, "F16") == 0;
    std::vector<char> b(size_t(rows * (f16 ? 2u : 4u)));
    for (uint64_t i = 0; i < rows; ++i) {
        seed = seed * 1664525u + 1013904223u;
        const float v = lo + span * float(seed & 0xffffu) / 65535.0f;
        if (f16) {
            const uint16_t h = tqllm_test::f32_to_f16_bits(v);
            std::memcpy(b.data() + i * 2u, &h, 2u);
        } else {
            std::memcpy(b.data() + i * 4u, &v, 4u);
        }
    }
    return {dtype, {rows}, std::move(b)};
}

inline void write_config(const std::filesystem::path & dir) {
    std::ofstream(dir / "config.json") << R"({
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "text_config": {
            "num_hidden_layers": 2, "vocab_size": 192, "max_position_embeddings": 4096, "hidden_size": 128,
            "intermediate_size": 256, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 128,
            "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "sliding_window": 2048,
            "layer_types": ["sliding_attention", "full_attention"],
            "layer_rope_theta": {"sliding_attention": 500000.0, "full_attention": 0},
            "qk_scale_factor": 3.87, "output_multiplier": 0.2, "final_logit_softcapping": 20.0
        }
    })";
    std::ofstream(dir / "tokenizer.json") << R"({"version":"1.0","added_tokens":[{"id":190,"content":"<|eom|>","special":true},{"id":191,"content":"<|eot|>","special":true}],"post_processor":null,"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}})";
    std::ofstream(dir / "tokenizer_config.json") << R"({"add_bos_token":null,"bos_token":"a","eos_token":"b"})";
}

// The tensors of the folder by name; `man` gets the entries of the manifest.
inline std::map<std::string, SafetensorEntry> tensors(std::string & man) {
    std::map<std::string, SafetensorEntry> ts;
    auto entry = [&](const std::string & key, const std::string & body) {
        man += (man.empty() ? "\"" : ",\"") + key + "\":" + body;
    };
    auto bf16 = [&](const std::string & name, std::vector<uint64_t> shape, uint32_t seed, float scale, float bias = 0.0f) {
        uint64_t n = 1;
        for (uint64_t d : shape) n *= d;
        ts[name] = {"BF16", shape, tqllm_test::bf16_rand_bytes(size_t(n), seed, scale, bias)};
    };

    const std::string P = "model.language_model.";
    // The token table: int8row, the names of the published files.
    ts[P + "embed_tokens.weight.q"] = u8_rand(V, H, 11);
    ts[P + "embed_tokens.weight.scales"] = positive("F16", V, 0.002f, 0.003f, 12);
    entry(P + "embed_tokens.weight", R"({"kind":"int8row","shape":[192,128],"parts":{"u8":")" + P +
          R"(embed_tokens.weight.q","scale":")" + P + R"(embed_tokens.weight.scales"}})");
    // The head: plain8 with input signs (rot_in 128).
    ts["HEAD.in.lm_head.signs"] = u32_rand({H / 32u}, 13);
    entry("HEAD.in.lm_head", R"({"kind":"signs","block":128,"n":128,"parts":{"bits":"HEAD.in.lm_head.signs"}})");
    ts["lm_head.weight.q"] = u8_rand(V, H, 14);
    ts["lm_head.weight.s_row"] = positive("F32", V, 0.001f, 0.002f, 15);
    entry("lm_head.weight", R"({"kind":"plain8","shape":[192,128],"rot_in":128,"rot_out":1,"sign_in":"HEAD.in.lm_head",)"
                            R"("parts":{"u8":"lm_head.weight.q","s_row":"lm_head.weight.s_row"}})");
    bf16(P + "norm.weight", {H}, 16, 0.05f, 1.0f);
    // Layer 0 down_proj packed fq4 (input signs over FF), every other matrix BF16.
    ts["L0.in.mlp.down_proj.signs"] = u32_rand({FF / 32u}, 17);
    entry("L0.in.mlp.down_proj", R"({"kind":"signs","block":128,"n":256,"parts":{"bits":"L0.in.mlp.down_proj.signs"}})");
    {
        const std::string m = P + "layers.0.mlp.down_proj.weight";
        const uint32_t tb = fitq_tile_bytes(kFitqCodeFq4);
        ts[m + ".streams"] = u32_rand({FF / 16u, H / 16u, uint64_t(tb / 4u)}, 18);
        ts[m + ".s_row"] = positive("F32", H, 0.008f, 0.012f, 19);
        entry(m, R"({"kind":"packed","code":"fq4","shape":[128,256],"rot_in":128,"rot_out":1,"unit":0.12,)"
                 R"("sign_in":"L0.in.mlp.down_proj","parts":{"streams":")" + m + R"(.streams","s_row":")" + m + R"(.s_row"}})");
    }
    for (uint64_t l = 0; l < L; ++l) {
        const std::string s = P + "layers." + std::to_string(l) + ".";
        const uint32_t b = 100u + uint32_t(l) * 20u;
        for (const char * n : {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                               "post_feedforward_layernorm"})
            bf16(s + n + ".weight", {H}, b, 0.05f);
        bf16(s + "self_attn.q_proj.weight", {QD, H}, b + 1, 0.1f);
        bf16(s + "self_attn.k_proj.weight", {KD, H}, b + 2, 0.1f);
        bf16(s + "self_attn.v_proj.weight", {KD, H}, b + 3, 0.1f);
        bf16(s + "self_attn.gate_proj.weight", {QD, H}, b + 4, 0.1f);
        bf16(s + "self_attn.o_proj.weight", {H, QD}, b + 5, 0.1f);
        bf16(s + "mlp.gate_proj.weight", {FF, H}, b + 6, 0.1f);
        bf16(s + "mlp.up_proj.weight", {FF, H}, b + 7, 0.1f);
        if (l) bf16(s + "mlp.down_proj.weight", {H, FF}, b + 8, 0.1f);
    }
    // A vision tower stored as is: not part of the text model.
    bf16("model.vision_tower.patch_embedder.patch_embedding.weight", {64, 48}, 90, 0.1f);
    return ts;
}

inline void write(const std::filesystem::path & dir) {
    write_config(dir);
    std::string man;
    tqllm_test::write_safetensors(dir / "model.safetensors", tensors(man));
    std::ofstream(dir / "fitq_manifest.json") << R"({"format":"FITQ","version":2,"tile_order":"input_major",)"
                                                 R"("meta":{"names":{"embedding":"model.language_model.embed_tokens.weight","experts":"mlp.experts",)"
                                                 R"("head":"lm_head.weight","layers":"model.language_model.layers."},"partial":null},"tensors":{)" << man << "}}";
}

}  // namespace muse_fitq2_folder
