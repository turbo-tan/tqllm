// Engine::prompt_reused() of the CPU Qwen3.5 engine: the tokens a request really resumed, not what prefix_reuse() said
// before it. A readout at an early position makes the engine read again from there. A model of two tiny layers, no GPU.
#include "engine_qwen35_cpu.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {
constexpr uint32_t kHidden = 32, kFfn = 32, kVocab = 32, kHeads = 2, kDim = 16;
constexpr uint32_t kF32 = 0, kBf16 = 30;

template <class T> void put(std::string & s, T v) { s.append(reinterpret_cast<const char *>(&v), sizeof v); }
void put_str(std::string & s, const std::string & x) { put<uint64_t>(s, x.size()); s += x; }

struct Model {
    std::string kv, dir, data;
    uint64_t keys = 0, tensors = 0;
    uint32_t seed = 1;
    void u32(const std::string & k, uint32_t v) { put_str(kv, k); put<uint32_t>(kv, 4); put(kv, v); ++keys; }
    void f32(const std::string & k, float v) { put_str(kv, k); put<uint32_t>(kv, 6); put(kv, v); ++keys; }
    void text(const std::string & k, const std::string & v) { put_str(kv, k); put<uint32_t>(kv, 8); put_str(kv, v); ++keys; }
    void tensor(const std::string & name, const std::vector<uint64_t> & ne, uint32_t type) {
        data.resize((data.size() + 31) / 32 * 32);
        put_str(dir, name); put(dir, uint32_t(ne.size()));
        size_t n = 1;
        for (uint64_t d : ne) { put(dir, d); n *= d; }
        put(dir, type); put<uint64_t>(dir, data.size()); ++tensors;
        for (size_t i = 0; i < n; ++i) {
            seed = seed * 1664525u + 1013904223u;
            const float v = ne.size() == 1 ? 1.0f : (float(seed >> 16 & 1023) - 511.5f) / 4096.0f;
            uint32_t bits;
            std::memcpy(&bits, &v, sizeof bits);
            if (type == kF32) put(data, v); else put(data, uint16_t(bits >> 16));
        }
    }
    void mat(const std::string & name, uint64_t cols, uint64_t rows) { tensor(name, {cols, rows}, kBf16); }
    void vec(const std::string & name, uint64_t n) { tensor(name, {n}, kF32); }
    void write(const std::filesystem::path & p) const {
        std::string head = "GGUF";
        put<uint32_t>(head, 3); put(head, tensors); put(head, keys);
        head += kv + dir;
        head.resize((head.size() + 31) / 32 * 32);
        std::ofstream(p, std::ios::binary) << head << data;
    }
};

Model tiny() {
    Model m;
    const std::string a = "qwen35.";
    m.text("general.architecture", "qwen35");
    m.u32(a + "block_count", 2); m.u32(a + "embedding_length", kHidden); m.u32(a + "feed_forward_length", kFfn);
    m.u32(a + "attention.head_count", kHeads); m.u32(a + "attention.head_count_kv", kHeads); m.u32(a + "attention.key_length", kDim);
    m.u32(a + "rope.dimension_count", kDim); m.u32(a + "ssm.group_count", 2); m.u32(a + "ssm.time_step_rank", 2);
    m.u32(a + "ssm.state_size", kDim); m.u32(a + "ssm.inner_size", 2 * kDim); m.u32(a + "ssm.conv_kernel", 4);
    m.u32(a + "full_attention_interval", 2); m.f32(a + "attention.layer_norm_rms_epsilon", 1e-6f); m.f32(a + "rope.freq_base", 10000.f);
    m.u32("tokenizer.ggml.eos_token_id", kVocab - 1);
    m.mat("token_embd.weight", kHidden, kVocab); m.vec("output_norm.weight", kHidden);
    for (const std::string b : {"blk.0.", "blk.1."}) {
        m.vec(b + "attn_norm.weight", kHidden); m.vec(b + "post_attention_norm.weight", kHidden);
        m.mat(b + "ffn_gate.weight", kHidden, kFfn); m.mat(b + "ffn_up.weight", kHidden, kFfn); m.mat(b + "ffn_down.weight", kFfn, kHidden);
    }
    constexpr uint32_t width = 2 * 2 * kDim + 2 * kDim;  // queries and keys, then values
    m.mat("blk.0.attn_qkv.weight", kHidden, width); m.mat("blk.0.attn_gate.weight", kHidden, 2 * kDim);
    m.mat("blk.0.ssm_alpha.weight", kHidden, 2); m.mat("blk.0.ssm_beta.weight", kHidden, 2); m.mat("blk.0.ssm_out.weight", 2 * kDim, kHidden);
    m.vec("blk.0.ssm_conv1d.weight", 4 * width); m.vec("blk.0.ssm_a", 2); m.vec("blk.0.ssm_dt.bias", 2); m.vec("blk.0.ssm_norm.weight", kDim);
    m.mat("blk.1.attn_q.weight", kHidden, 2 * kHeads * kDim); m.mat("blk.1.attn_k.weight", kHidden, kHeads * kDim);
    m.mat("blk.1.attn_v.weight", kHidden, kHeads * kDim); m.mat("blk.1.attn_output.weight", kHeads * kDim, kHidden);
    m.vec("blk.1.attn_q_norm.weight", kDim); m.vec("blk.1.attn_k_norm.weight", kDim);
    return m;
}
}  // namespace

int main() {
    const auto path = std::filesystem::temp_directory_path() / ("tqllm_cpu_reuse_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".gguf");
    tiny().write(path);
    int fails = 0;
    auto check = [&](bool ok, int slots, const char * what, long long got) {
        if (!ok) { std::printf("FAIL: %d slot(s): %s (%lld)\n", slots, what, got); ++fails; }
    };
    for (const int slots : {1, 2}) {
        auto e = tqllm::make_cpu_qwen35_engine(path.string(), "", 256, slots, {});
        std::vector<uint32_t> prompt(100);
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = uint32_t(i * 7 + i / 5) % (kVocab - 1);
        auto run = [&] { e->spec_begin(prompt, 1, 0); e->spec_finish(nullptr); return (long long) e->prompt_reused(); };
        check(run() == 0, slots, "a first prompt reuses nothing", e->prompt_reused());
        const uint32_t kept = e->prefix_reuse(0, prompt);
        check(kept > 40, slots, "the prompt is kept", kept);
        check(run() == kept, slots, "the same prompt again reuses what was forecast", e->prompt_reused());
        e->readouts()->set_readouts({40}, {{1, 2}});
        check(e->prefix_reuse(0, prompt) > 40, slots, "the forecast does not know the readout", e->prefix_reuse(0, prompt));
        const long long early = run();
        check(early >= 0 && early <= 40, slots, "a readout at 40 is read again, so at most 40 tokens are reused", early);
    }
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    std::printf(fails ? "cpu_prompt_reuse: FAIL (%d)\n" : "cpu_prompt_reuse: ok\n", fails);
    return fails ? 1 : 0;
}
