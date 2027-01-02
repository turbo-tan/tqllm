// A Muse Glimmer 1.5 folder in the FITQ 2.0 layout (fitq_manifest.json): the text model under model.language_model.,
// the token table stored int8row (.weight.q + .weight.scales), the head plain8 with input signs, layer matrices packed
// or BF16, and a vision tower that the text model does not read. Published low-thinking Muse files use this layout
// (2027-01-02); before, the loader looked for model.embed_tokens.weight and refused the folder.
#include "fitq_mat.hpp"
#include "gguf.hpp"
#include "hf_folder.hpp"
#include "hf_test_util.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include <unistd.h>

using namespace tqllm;
using tqllm_test::SafetensorEntry;

static int failures = 0;
static void req(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

static SafetensorEntry u32_rand(const std::vector<uint64_t> & shape, uint32_t seed) {
    uint64_t n = 1;
    for (uint64_t d : shape) n *= d;
    std::vector<char> b(size_t(n * 4u));
    for (uint64_t i = 0; i < n; ++i) {
        seed = seed * 1664525u + 1013904223u;
        std::memcpy(b.data() + i * 4u, &seed, 4u);
    }
    return {"U32", shape, std::move(b)};
}

static SafetensorEntry u8_rand(uint64_t rows, uint64_t cols, uint32_t seed) {
    std::vector<char> b(size_t(rows * cols));
    for (auto & c : b) {
        seed = seed * 1664525u + 1013904223u;
        c = char(uint8_t(seed >> 24));
    }
    return {"U8", {rows, cols}, std::move(b)};
}

static SafetensorEntry positive(const char * dtype, uint64_t rows, float lo, float span, uint32_t seed) {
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

int main() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("tqllm_muse_fitq2_" + std::to_string(::getpid()));
    fs::remove_all(dir);
    fs::create_directories(dir);

    const uint64_t L = 2, H = 128, NH = 2, HD = 64, FF = 256, V = 192, QD = NH * HD, KD = HD;
    std::ofstream(dir / "config.json") << R"({
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "text_config": {
            "num_hidden_layers": 2, "vocab_size": 192, "max_position_embeddings": 4096, "hidden_size": 128,
            "intermediate_size": 256, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64,
            "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "sliding_window": 2048,
            "layer_types": ["sliding_attention", "full_attention"],
            "layer_rope_theta": {"sliding_attention": 500000.0, "full_attention": 0},
            "qk_scale_factor": 3.87, "output_multiplier": 0.2, "final_logit_softcapping": 20.0
        }
    })";

    std::map<std::string, SafetensorEntry> ts;
    std::string man;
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
    // The head: plain8 with input signs (rot_in 128). 192 rows: a real vocabulary (202,048) is no multiple of 128.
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
    tqllm_test::write_safetensors(dir / "model.safetensors", ts);
    std::ofstream(dir / "fitq_manifest.json") << R"({"format":"FITQ","version":2,"tile_order":"input_major",)"
                                                 R"("meta":{"names":{"embedding":"model.language_model.embed_tokens.weight","experts":"mlp.experts",)"
                                                 R"("head":"lm_head.weight","layers":"model.language_model.layers."},"partial":null},"tensors":{)" << man << "}}";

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
