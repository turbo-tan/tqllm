// Nanbeige4 (src/models/nanbeige/nanbeige4/nanbeige_config.hpp, src/core/hf/arch_nanbeige.cpp): a tiny HF folder with the
// 3B's tensor names opens as arch `nanbeige` and passes the schema; each way a file can be wrong is rejected.
#include "gguf.hpp"
#include "hf_folder.hpp"
#include "nanbeige_config.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <unistd.h>
#include <vector>

using namespace tqllm;
namespace fs = std::filesystem;

namespace {
int fail = 0;
void check(bool c, const std::string & what) { std::printf("%s %s\n", c ? "PASS" : "FAIL", what.c_str()); fail += !c; }

constexpr int L = 2, H = 8, HEADS = 4, KV = 2, HD = 4, FF = 16, V = 32;
using Shapes = std::map<std::string, std::vector<uint64_t>>;

Shapes model_shapes() {
    Shapes s;
    s["model.embed_tokens.weight"] = {V, H};
    s["lm_head.weight"] = {V, H};
    s["model.norm.weight"] = {H};
    for (int l = 0; l < L; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        s[p + "input_layernorm.weight"] = {H};
        s[p + "post_attention_layernorm.weight"] = {H};
        s[p + "self_attn.q_proj.weight"] = {HEADS * HD, H};
        s[p + "self_attn.k_proj.weight"] = {KV * HD, H};
        s[p + "self_attn.v_proj.weight"] = {KV * HD, H};
        s[p + "self_attn.o_proj.weight"] = {H, HEADS * HD};
        s[p + "mlp.gate_proj.weight"] = {FF, H};
        s[p + "mlp.up_proj.weight"] = {FF, H};
        s[p + "mlp.down_proj.weight"] = {H, FF};
    }
    return s;
}

void write_folder(const fs::path & dir, const Shapes & shapes, const std::string & extra_cfg) {
    fs::create_directories(dir);
    std::ofstream(dir / "config.json")
        << "{\"architectures\":[\"NanbeigeForCausalLM\"],\"num_hidden_layers\":2,\"hidden_size\":8,\"intermediate_size\":16,"
           "\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":4,\"vocab_size\":32,\"max_position_embeddings\":4096,"
           "\"rope_theta\":120000000,\"rms_norm_eps\":1e-05,\"num_loops\":2" << extra_cfg << "}";
    std::string h = "{";
    uint64_t off = 0;
    for (const auto & [n, shape] : shapes) {
        uint64_t count = 1;
        for (uint64_t d : shape) count *= d;
        if (h.size() > 1) h += ",";
        h += "\"" + n + "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t i = 0; i < shape.size(); ++i) h += (i ? "," : "") + std::to_string(shape[i]);
        h += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + count * 2) + "]}";
        off += count * 2;
    }
    h += "}";
    while (h.size() % 8) h += " ";
    std::ofstream o(dir / "model.safetensors", std::ios::binary);
    const uint64_t n = h.size();
    o.write(reinterpret_cast<const char *>(&n), 8);
    o.write(h.data(), std::streamsize(h.size()));
    const std::vector<char> zeros(size_t(off), 0);
    o.write(zeros.data(), std::streamsize(zeros.size()));
}

bool accepted(const GgufFile & f) {
    try { check_nanbeige_schema(f, nanbeige_config(f)); return true; } catch (const std::exception &) { return false; }
}
}  // namespace

int main() {
    const fs::path root = fs::temp_directory_path() / ("nanbeige_schema_" + std::to_string(::getpid()));
    write_folder(root / "ok", model_shapes(), "");
    GgufFile f = hf_open((root / "ok").string());
    check(f.str("general.architecture") == "nanbeige", "folder opens as arch nanbeige");
    const NanbeigeConfig c = nanbeige_config(f);
    check(c.layers == 2 && c.hidden == 8 && c.heads == 4 && c.kv_heads == 2 && c.head_dim == 4 && c.ff == 16 && c.vocab == 32, "config dimensions");
    check(c.loops == 2 && c.norm_each_loop && c.rope_base > 1e8f && c.context == 4096, "loop count, per-pass norm, rope base, context");
    check(accepted(f), "valid schema");
    check(f.tensors.at("blk.1.attn_q.weight").ne == std::vector<uint64_t>({8, 16}), "q is [hidden in][heads * head_dim out]");

    write_folder(root / "skip", model_shapes(), ",\"skip_loop_final_norm\":true");
    check(!nanbeige_config(hf_open((root / "skip").string())).norm_each_loop, "skip_loop_final_norm: one norm after the last pass");
    Shapes one = model_shapes();
    write_folder(root / "noloop", one, "");
    {
        std::ofstream(root / "noloop" / "config.json")
            << "{\"architectures\":[\"NanbeigeForCausalLM\"],\"num_hidden_layers\":2,\"hidden_size\":8,\"intermediate_size\":16,\"num_attention_heads\":4,"
               "\"num_key_value_heads\":2,\"head_dim\":4,\"vocab_size\":32,\"max_position_embeddings\":4096,\"rope_theta\":10000,\"rms_norm_eps\":1e-05}";
    }
    check(nanbeige_config(hf_open((root / "noloop").string())).loops == 1, "no num_loops: one pass");
    {
        std::ifstream in(root / "noloop" / "config.json");
        std::string cfg((std::istreambuf_iterator<char>(in)), {});
        cfg.insert(cfg.size() - 1, ",\"num_loops\":null");
        in.close();
        std::ofstream(root / "noloop" / "config.json") << cfg;
    }
    check(nanbeige_config(hf_open((root / "noloop").string())).loops == 1, "num_loops null: one pass");

    GgufFile g = f;
    g.tensors.erase("blk.1.ffn_down.weight");
    check(!accepted(g), "missing last tensor rejected");
    g = f; g.tensors["blk.0.attn_k.weight"].ne = {16, 8};
    check(!accepted(g), "transposed k rejected");
    g = f; g.tensors["extra.weight"].ne = {1};
    check(!accepted(g), "tensor the model does not use rejected");
    g = f; g.kv["nanbeige.attention.head_count_kv"].num = 3;
    check(!accepted(g), "head_count not a multiple of head_count_kv rejected");
    g = f; g.kv["nanbeige.attention.key_length"].num = 5;
    check(!accepted(g), "odd head dimension rejected");
    g = f; g.kv["general.architecture"].str = "llama";
    check(!accepted(g), "other architecture rejected");
    g = f; g.tensors["output.weight"].ne = {8, 31};
    check(!accepted(g), "wrong vocabulary rejected");
    g = f; g.kv["nanbeige.loop.num_passes"].num = 0;
    check(!accepted(g), "zero passes rejected");

    fs::remove_all(root);
    return fail ? 1 : 0;
}
