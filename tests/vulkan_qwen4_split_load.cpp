// The Vulkan qwen4exp engine on a file that stores the split shared-input pairs (hc_*_down + hc_*_inject, attn_qkv +
// attn_gate, ssm_beta + ssm_alpha; tqLLM's v2 Qwen4-35B-A3B files) and an IQ4_NL n-gram (PLE) table: a tiny synthetic
// model written twice, once merged with an F32 table and once split with the IQ4_NL table those F32 rows decode from. Both
// must load and give the same logits bit for bit over a few greedy steps (the stacked rows are the merged tensor's bytes).
// Exit 77 (skipped) without a Vulkan GPU.
#include "backends/vulkan/engine_vulkan.hpp"
#include "dequant.hpp"
#include "gguf.hpp"
#include "vk_device.hpp"
#include "tqllm/options.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace tqllm;

namespace {
template <class T> void put(std::string & s, T v) { s.append(reinterpret_cast<const char *>(&v), sizeof(T)); }
void str(std::string & s, const std::string & v) { put<uint64_t>(s, v.size()); s += v; }
struct Kv { std::string key; int kind; double num; std::string text; std::vector<uint32_t> arr; };  // kind: 4 u32, 6 f32, 8 str, 9 u32 array
struct Ten { std::string name; uint32_t type; std::vector<uint64_t> ne; std::string bytes; };

void write(const std::string & path, const std::vector<Kv> & kvs, const std::vector<Ten> & ts) {
    std::string h = "GGUF"; put<uint32_t>(h, 3); put<uint64_t>(h, ts.size()); put<uint64_t>(h, kvs.size());
    for (const auto & kv : kvs) {
        str(h, kv.key); put<uint32_t>(h, uint32_t(kv.kind));
        if (kv.kind == 4) put<uint32_t>(h, uint32_t(kv.num));
        else if (kv.kind == 6) put<float>(h, float(kv.num));
        else if (kv.kind == 8) str(h, kv.text);
        else { put<uint32_t>(h, 4); put<uint64_t>(h, kv.arr.size()); for (auto v : kv.arr) put<uint32_t>(h, v); }
    }
    uint64_t off = 0;
    for (const auto & t : ts) {
        str(h, t.name); put<uint32_t>(h, uint32_t(t.ne.size())); for (auto d : t.ne) put<uint64_t>(h, d);
        put<uint32_t>(h, t.type); put<uint64_t>(h, off);
        off += (t.bytes.size() + 31) / 32 * 32;
    }
    while (h.size() % 32) h += '\0';
    for (const auto & t : ts) { h += t.bytes; while (h.size() % 32) h += '\0'; }
    std::ofstream(path, std::ios::binary) << h;
}

std::mt19937 rng(42);
float uni(float a) { return std::uniform_real_distribution<float>(-a, a)(rng); }
std::string f32(const std::vector<float> & v) { return std::string(reinterpret_cast<const char *>(v.data()), v.size() * 4); }
std::vector<float> rnd(size_t n, float a, float base = 0) { std::vector<float> v(n); for (auto & x : v) x = base + uni(a); return v; }
std::string bf16(size_t n, float a) {
    std::string s;
    for (size_t i = 0; i < n; ++i) { float x = uni(a); uint32_t u; std::memcpy(&u, &x, 4); put<uint16_t>(s, uint16_t(u >> 16)); }
    return s;
}
std::string q8(size_t n) {  // Q8_0: FP16 scale + 32 int8 per block
    std::string s;
    for (size_t b = 0; b < n / 32; ++b) {
        put<uint16_t>(s, 0x2000);  // 2^-7
        for (int i = 0; i < 32; ++i) s += char(int(uni(100.f)));
    }
    return s;
}
std::string iq4nl(size_t n) {  // IQ4_NL: FP16 scale + 16 bytes of two 4-bit table indices per 32
    std::string s;
    for (size_t b = 0; b < n / 32; ++b) {
        put<uint16_t>(s, 0x1C00);  // 2^-8
        for (int i = 0; i < 16; ++i) s += char(rng() & 255);
    }
    return s;
}
std::string rows(const std::string & bytes, size_t row_bytes, size_t r0, size_t n) { return bytes.substr(r0 * row_bytes, n * row_bytes); }

// a one-layer recurrent qwen4exp: H 256, 2 hyper-connection streams (low rank 256), 8 experts top 2 of 256, one GDN
// head pair of 128, the PLE branch on layer 0 (2 heads of 128 over a 30-row n-gram table)
constexpr uint32_t H = 256, HC = 2 * H, LOW = 256, E = 8, FF = 256, V = 256, W = 2 * 128 + 128, PD = 128, NT = 30;

std::vector<Ten> model(bool split, bool iq4_table, const std::string & table_iq4) {
    std::vector<Ten> t;
    rng.seed(7);  // identical weights in both files
    auto mat = [&](const std::string & name, uint32_t type, uint64_t cols, uint64_t r, std::string bytes) { t.push_back({name, type, {cols, r}, std::move(bytes)}); };
    auto vec = [&](const std::string & name, std::vector<uint64_t> ne, std::vector<float> v) { t.push_back({name, GGML_F32, std::move(ne), f32(v)}); };
    mat("token_embd.weight", GGML_F32, H, V, f32(rnd(size_t(H) * V, 1.f)));
    mat("output.weight", GGML_F32, H, V, f32(rnd(size_t(H) * V, 0.1f)));
    vec("output_hc_norm.weight", {HC}, rnd(HC, 0.1f, 1.f));
    mat("output_hc_down.weight", GGML_BF16, HC, LOW, bf16(size_t(HC) * LOW, 0.05f));
    mat("output_hc_up.weight", GGML_BF16, LOW, HC, bf16(size_t(LOW) * HC, 0.05f));
    const std::string p = "blk.0.";
    for (const char * k : {"attn", "ffn"}) {
        const std::string hk = p + "hc_" + k;
        vec(hk + "_norm.weight", {HC}, rnd(HC, 0.1f, 1.f));
        const std::string di = bf16(size_t(HC) * (LOW + 2), 0.05f);  // down rows then the 2 inject rows
        if (split) {
            mat(hk + "_down.weight", GGML_BF16, HC, LOW, rows(di, HC * 2, 0, LOW));
            mat(hk + "_inject.weight", GGML_BF16, HC, 2, rows(di, HC * 2, LOW, 2));
        } else mat(hk + "_down_inject.weight", GGML_BF16, HC, LOW + 2, di);
        mat(hk + "_up.weight", GGML_BF16, LOW, HC, bf16(size_t(LOW) * HC, 0.05f));
    }
    const std::string qg = q8(size_t(H) * (W + 128));  // qkv rows then the 128 gate rows (Q8_0: 272 B per row of 256)
    if (split) {
        mat(p + "attn_qkv.weight", GGML_Q8_0, H, W, rows(qg, 272, 0, W));
        mat(p + "attn_gate.weight", GGML_Q8_0, H, 128, rows(qg, 272, W, 128));
    } else mat(p + "attn_qkv_gate.weight", GGML_Q8_0, H, W + 128, qg);
    const std::string ba = bf16(size_t(H) * 2, 0.05f);
    if (split) {
        mat(p + "ssm_beta.weight", GGML_BF16, H, 1, rows(ba, H * 2, 0, 1));
        mat(p + "ssm_alpha.weight", GGML_BF16, H, 1, rows(ba, H * 2, 1, 1));
    } else mat(p + "ssm_beta_alpha.weight", GGML_BF16, H, 2, ba);
    mat(p + "ssm_out.weight", GGML_Q8_0, 128, H, q8(size_t(128) * H));
    t.push_back({p + "ssm_conv1d.weight", GGML_F32, {4, W}, f32(rnd(size_t(4) * W, 0.3f))});
    vec(p + "ssm_a", {1}, {-1.f});
    vec(p + "ssm_dt.bias", {1}, {0.5f});
    vec(p + "ssm_norm.weight", {128}, rnd(128, 0.1f, 1.f));
    mat(p + "ffn_gate_inp.weight", GGML_F32, H, E, f32(rnd(size_t(H) * E, 0.2f)));
    vec(p + "ffn_gate_inp_shexp.weight", {H}, rnd(H, 0.1f));
    mat(p + "ffn_gate_shexp.weight", GGML_Q8_0, H, FF, q8(size_t(H) * FF));
    mat(p + "ffn_up_shexp.weight", GGML_Q8_0, H, FF, q8(size_t(H) * FF));
    mat(p + "ffn_down_shexp.weight", GGML_Q8_0, FF, H, q8(size_t(FF) * H));
    for (const char * k : {"gate", "up", "down"})
        t.push_back({p + "ffn_" + k + "_exps.weight", GGML_Q8_0, {H, FF, E}, q8(size_t(H) * FF * E)});
    mat(p + "ple_key.weight", GGML_BF16, 2 * PD, HC, bf16(size_t(2) * PD * HC, 0.05f));
    mat(p + "ple_value.weight", GGML_BF16, 2 * PD, H, bf16(size_t(2) * PD * H, 0.05f));
    for (const char * k : {"ple_norm_key", "ple_norm_query", "ple_norm_conv"}) vec(p + k + ".weight", {HC}, rnd(HC, 0.1f, 1.f));
    t.push_back({p + "ple_conv1d.weight", GGML_F32, {4, HC}, f32(rnd(size_t(4) * HC, 0.3f))});
    if (iq4_table) mat("per_layer_token_embd.weight", GGML_IQ4_NL, PD, NT, table_iq4);
    else {
        std::vector<float> table(size_t(PD) * NT);
        dequantize_host(GGML_IQ4_NL, table_iq4.data(), table.data(), int64_t(table.size()));
        mat("per_layer_token_embd.weight", GGML_F32, PD, NT, f32(table));
    }
    return t;
}

std::vector<Kv> metadata() {
    std::vector<Kv> kv = {{"general.architecture", 8, 0, "qwen4exp", {}}, {"tokenizer.ggml.eos_token_id", 4, 1, "", {}}};
    for (const auto & [k, v] : std::vector<std::pair<std::string, uint32_t>>{
             {"block_count", 1}, {"embedding_length", H}, {"expert_count", E}, {"expert_used_count", 2},
             {"expert_feed_forward_length", FF}, {"expert_shared_feed_forward_length", FF}, {"hyper_connection.count", 2},
             {"hyper_connection.low_rank", LOW}, {"attention.head_count", 2}, {"attention.head_count_kv", 1},
             {"attention.key_length", 128}, {"attention.value_length", 128}, {"rope.dimension_count", 64},
             {"ssm.group_count", 1}, {"ssm.time_step_rank", 1}, {"ssm.state_size", 128}, {"ssm.inner_size", 128},
             {"ssm.conv_kernel", 4}, {"ple.conv_kernel", 4}, {"embedding_length_per_layer_input", PD}, {"ple.ngram_size", 2},
             {"ple.heads_per_ngram", 2}, {"ple.eos_token_id", 1}, {"ple.image_token_id", 2}})
        kv.push_back({"qwen4exp." + k, 4, double(v), "", {}});
    kv.push_back({"qwen4exp.attention.layer_norm_rms_epsilon", 6, 1e-6, "", {}});
    kv.push_back({"qwen4exp.rope.freq_base", 6, 1e7, "", {}});
    kv.push_back({"qwen4exp.attention.recurrent_layers", 9, 0, "", {1}});
    kv.push_back({"qwen4exp.ple.layers", 9, 0, "", {0}});
    kv.push_back({"qwen4exp.ple.layer_multipliers", 9, 0, "", {7919, 104729}});
    kv.push_back({"qwen4exp.ple.head_offsets", 9, 0, "", {0, 13}});
    kv.push_back({"qwen4exp.ple.head_vocab_sizes", 9, 0, "", {13, 17}});
    return kv;
}

// greedy tokens and every step's logits over a short prompt
std::vector<std::vector<float>> run(const std::string & path, std::vector<uint32_t> & out) {
    auto e = make_vulkan_qwen4_engine(path, "", 64, 1, EngineOptions{});
    std::vector<std::vector<float>> logits;
    const std::vector<uint32_t> prompt = {5, 17, 200, 3};
    uint32_t tok = 0;
    for (uint32_t pos = 0; pos < 8; ++pos) {
        const uint32_t in = pos < prompt.size() ? prompt[pos] : tok;
        tok = e->step(in, pos, true, nullptr);
        out.push_back(tok);
        logits.push_back(vulkan_qwen4_last_logits(*e));
    }
    return logits;
}
}  // namespace

int main() {
    try { vk::Device probe; } catch (const std::exception & e) { std::cout << "SKIP: " << e.what() << '\n'; return 77; }
    const auto dir = std::filesystem::temp_directory_path() / "tqllm_vk_qwen4_split";
    std::filesystem::create_directories(dir);
    const std::string merged = (dir / "merged.gguf").string(), split = (dir / "split.gguf").string();
    rng.seed(99);
    const std::string table = iq4nl(size_t(PD) * NT);
    write(merged, metadata(), model(false, false, table));
    write(split, metadata(), model(true, true, table));
    int failures = 0;
    try {
        std::vector<uint32_t> ta, tb;
        const auto a = run(merged, ta);
        const auto b = run(split, tb);  // old code: "qwen4exp: missing tensor blk.0.hc_attn_down_inject.weight"
        bool finite = true, varied = false;
        for (const auto & l : a)
            for (float x : l) { finite = finite && std::isfinite(x); varied = varied || x != l[0]; }
        if (!finite || !varied) { std::cout << "FAIL merged-layout logits are not finite / all equal\n"; ++failures; }
        if (ta != tb) { std::cout << "FAIL greedy tokens differ between the merged and the split file\n"; ++failures; }
        for (size_t s = 0; s < a.size() && s < b.size(); ++s)
            if (a[s] != b[s]) { std::cout << "FAIL step " << s << ": logits differ between the merged and the split file\n"; ++failures; break; }
    } catch (const std::exception & e) {
        std::cout << "FAIL " << e.what() << '\n';
        ++failures;
    }
    std::filesystem::remove_all(dir);
    std::cout << (failures ? "vulkan_qwen4_split_load: FAILED\n" : "vulkan_qwen4_split_load: ok\n");
    return failures ? 1 : 0;
}
