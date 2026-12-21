// Muse-Glimmer-1.5 Vulkan engine parity test against the pure CPU FP32 reference (MuseCpu):
// - TQT3 (type 308, KB=6), TQT (type 306, KB=8), mixed TQT + TQT3, and Q8_0 + fused QKV + interleaved RoPE
// - 4 layers (3 SWA RoPE with n_swa=4 + 1 global NoPE), 12 decode steps crossing SWA window + batched prefill_state()
// - Forced Device-Local VRAM -> Host-Visible GTT spill bit-exactness check
// Exit 77 (skipped) without a Vulkan GPU.
#include "backends/vulkan/engine_vulkan.hpp"
#include "dequant.hpp"
#include "gguf.hpp"
#include "muse_cpu.hpp"
#include "tqllm/options.hpp"
#include "vk_device.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace tqllm;

namespace {

uint16_t f32_to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = int32_t((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (exp <= 0) return uint16_t(sign);
    if (exp >= 31) return uint16_t(sign | 0x7c00u);
    return uint16_t(sign | (uint32_t(exp) << 10) | ((mant + 0x1000u) >> 13));
}

struct GgufBuilder {
    struct Kv {
        std::string key;
        uint32_t type = 0;
        std::vector<char> payload;
    };
    struct Tensor {
        std::string name;
        std::vector<uint64_t> ne;
        uint32_t type = 0;
        std::vector<char> bytes;
    };
    std::vector<Kv> kvs;
    std::vector<Tensor> tensors;

    template <typename T>
    static void append_pod(std::vector<char> & buf, const T & v) {
        const char * p = reinterpret_cast<const char *>(&v);
        buf.insert(buf.end(), p, p + sizeof(T));
    }
    static void append_str(std::vector<char> & buf, const std::string & s) {
        append_pod<uint64_t>(buf, uint64_t(s.size()));
        buf.insert(buf.end(), s.begin(), s.end());
    }
    void kv_u32(const std::string & k, uint32_t v) { Kv x{k, 4u, {}}; append_pod(x.payload, v); kvs.push_back(std::move(x)); }
    void kv_f32(const std::string & k, float v) { Kv x{k, 6u, {}}; append_pod(x.payload, v); kvs.push_back(std::move(x)); }
    void kv_str(const std::string & k, const std::string & v) { Kv x{k, 8u, {}}; append_str(x.payload, v); kvs.push_back(std::move(x)); }
    void kv_u32s(const std::string & k, const std::vector<uint32_t> & v) {
        Kv x{k, 9u, {}};
        append_pod<uint32_t>(x.payload, 4u);
        append_pod<uint64_t>(x.payload, uint64_t(v.size()));
        for (uint32_t e : v) append_pod(x.payload, e);
        kvs.push_back(std::move(x));
    }
    void kv_i32s(const std::string & k, const std::vector<int32_t> & v) {
        Kv x{k, 9u, {}};
        append_pod<uint32_t>(x.payload, 5u);
        append_pod<uint64_t>(x.payload, uint64_t(v.size()));
        for (int32_t e : v) append_pod(x.payload, e);
        kvs.push_back(std::move(x));
    }
    void kv_strs(const std::string & k, const std::vector<std::string> & v) {
        Kv x{k, 9u, {}};
        append_pod<uint32_t>(x.payload, 8u);
        append_pod<uint64_t>(x.payload, uint64_t(v.size()));
        for (const auto & s : v) append_str(x.payload, s);
        kvs.push_back(std::move(x));
    }
    void add_tensor(const std::string & name, std::vector<uint64_t> ne, uint32_t ty, std::vector<char> bytes) {
        tensors.push_back({name, std::move(ne), ty, std::move(bytes)});
    }
    void write(const std::filesystem::path & path) const {
        std::vector<char> out;
        out.insert(out.end(), {'G', 'G', 'U', 'F'});
        append_pod<uint32_t>(out, 3u);
        append_pod<uint64_t>(out, uint64_t(tensors.size()));
        append_pod<uint64_t>(out, uint64_t(kvs.size()));
        for (const auto & kv : kvs) {
            append_str(out, kv.key);
            append_pod<uint32_t>(out, kv.type);
            out.insert(out.end(), kv.payload.begin(), kv.payload.end());
        }
        uint64_t off = 0;
        for (const auto & t : tensors) {
            append_str(out, t.name);
            append_pod<uint32_t>(out, uint32_t(t.ne.size()));
            for (uint64_t d : t.ne) append_pod<uint64_t>(out, d);
            append_pod<uint32_t>(out, t.type);
            append_pod<uint64_t>(out, off);
            off = (off + t.bytes.size() + 31u) & ~uint64_t(31u);
        }
        while (out.size() % 32u) out.push_back(0);
        for (const auto & t : tensors) {
            out.insert(out.end(), t.bytes.begin(), t.bytes.end());
            while (out.size() % 32u) out.push_back(0);
        }
        std::ofstream os(path, std::ios::binary);
        os.write(out.data(), std::streamsize(out.size()));
    }
};

std::vector<float> det_values(size_t n, uint32_t seed, float scale) {
    std::vector<float> out(n);
    uint32_t x = seed * 2654435761u + 17u;
    for (size_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        const float u = float(int32_t(x & 0xffffu) - 32768) / 32768.0f;
        out[i] = u * scale;
    }
    return out;
}

std::vector<char> encode_f32(const std::vector<float> & v) {
    std::vector<char> out(v.size() * 4u);
    std::memcpy(out.data(), v.data(), out.size());
    return out;
}

std::vector<char> encode_q8_0(const std::vector<float> & v) {
    assert(v.size() % 32u == 0u);
    const size_t nb = v.size() / 32u;
    std::vector<char> out(nb * 34u);
    for (size_t b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (size_t i = 0; i < 32u; ++i) amax = std::max(amax, std::fabs(v[b * 32u + i]));
        const float d = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        const uint16_t dh = f32_to_f16(d);
        float df = 0.0f;
        dequantize_host(GGML_F16, &dh, &df, 1);
        std::memcpy(out.data() + b * 34u, &dh, 2u);
        for (size_t i = 0; i < 32u; ++i) {
            const int q = df > 0.0f ? std::clamp(int(std::nearbyint(v[b * 32u + i] / df)), -127, 127) : 0;
            out[b * 34u + 2u + i] = char(int8_t(q));
        }
    }
    return out;
}

std::vector<char> encode_tqt_kb_det(int kb, size_t n_elems, uint32_t seed, float scale_base) {
    assert(n_elems % 128u == 0u);
    const size_t sb = size_t(kb) * 8u;
    const size_t gb = 2u + sb;
    const size_t nb = n_elems / 128u;
    std::vector<char> out(nb * gb);
    uint32_t x = seed * 2654435761u + 41u;
    auto next_u32 = [&]() {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        return x;
    };
    for (size_t b = 0; b < nb; ++b) {
        const float sc = scale_base * (0.5f + float(next_u32() % 100u) / 100.0f);
        const uint16_t h = f32_to_f16(sc);
        std::memcpy(out.data() + b * gb, &h, 2u);
        for (size_t j = 0; j < sb; ++j) {
            out[b * gb + 2u + j] = char(next_u32() & 0xffu);
        }
    }
    return out;
}

void unrot128_rows(std::vector<float> & w, int rows, int cols) {
    static constexpr uint32_t kS1[4] = {0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u};
    static constexpr float kInvSqrt128 = 0.08838834764831845f;
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < cols / 128; ++b) {
            float * u = w.data() + size_t(r) * size_t(cols) + size_t(b) * 128u;
            for (int h = 1; h < 128; h *= 2) {
                for (int i = 0; i < 128; ++i) {
                    if (!(i & h)) {
                        const float a = u[i], c = u[i + h];
                        u[i] = a + c;
                        u[i + h] = a - c;
                    }
                }
            }
            for (int i = 0; i < 128; ++i) {
                const float q = u[i] * kInvSqrt128;
                u[i] = ((kS1[i >> 5] >> (i & 31)) & 1u) ? -q : q;
            }
        }
    }
}

std::vector<char> tqt_to_plain_f32(uint32_t ty, const std::vector<char> & raw, int rows, int cols) {
    std::vector<float> w(size_t(rows) * size_t(cols));
    dequantize_host(ty, raw.data(), w.data(), int64_t(w.size()));
    unrot128_rows(w, rows, cols);
    return encode_f32(w);
}

int run_case(const std::string & label, const std::filesystem::path & dir, uint32_t attn_type, uint32_t ffn_type,
             uint32_t head_type, bool fused_qkv = false, bool interleaved = false, bool check_spill = false) {
    constexpr uint32_t L = 4, H = 128, FF = 256, NH = 2, NKV = 1, HD = 128, V = 128;
    constexpr uint32_t QD = NH * HD, KD = NKV * HD;
    constexpr uint32_t n_swa = 4, ctx_len = 32;

    const auto q_path = dir / ("muse_vk_" + label + ".gguf");
    const auto r_path = dir / ("muse_vk_" + label + "_ref.gguf");

    auto init_meta = [&](GgufBuilder & g, bool include_codes) {
        g.kv_str("general.architecture", "muse-glimmer");
        g.kv_u32("muse-glimmer.block_count", L);
        g.kv_u32("muse-glimmer.vocab_size", V);
        g.kv_u32("muse-glimmer.context_length", 1024);
        g.kv_u32("muse-glimmer.embedding_length", H);
        g.kv_u32("muse-glimmer.feed_forward_length", FF);
        g.kv_u32("muse-glimmer.attention.head_count", NH);
        g.kv_u32("muse-glimmer.attention.head_count_kv", NKV);
        g.kv_u32("muse-glimmer.attention.key_length", HD);
        g.kv_u32("muse-glimmer.attention.value_length", HD);
        g.kv_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f);
        g.kv_f32("muse-glimmer.post_norm_eps", 1e-8f);
        g.kv_u32("muse-glimmer.attention.sliding_window", n_swa);
        g.kv_u32s("muse-glimmer.attention.sliding_window_pattern", {1u, 1u, 1u, 0u});
        g.kv_f32("muse-glimmer.rope.freq_base", 0.0f);
        g.kv_f32("muse-glimmer.rope.freq_base_swa", 500000.0f);
        g.kv_u32("muse-glimmer.rope.interleaved", interleaved ? 1u : 0u);
        g.kv_f32("muse-glimmer.logit_scale", 0.19611613513818404f);
        g.kv_f32("muse-glimmer.final_logit_softcapping", 20.0f);
        if (include_codes) {
            if (attn_type == GGML_TQT || ffn_type == GGML_TQT || head_type == GGML_TQT) {
                g.kv_str("tqllm.tqt.code", "tqt-c2-v1");
            }
            if (attn_type == GGML_TQT3 || ffn_type == GGML_TQT3 || head_type == GGML_TQT3) {
                g.kv_str("tqllm.tqt3.code", "tqt3-c1-v1");
            }
        }
        g.kv_str("tokenizer.ggml.model", "gpt2");
        g.kv_str("tokenizer.ggml.pre", "qwen35");
        std::vector<std::string> toks;
        std::vector<int32_t> tok_types;
        for (uint32_t i = 0; i < V; ++i) {
            toks.push_back(i + 1 == V ? "<|eot|>" : ("t" + std::to_string(i)));
            tok_types.push_back(i + 1 == V ? 3 : 1);
        }
        g.kv_strs("tokenizer.ggml.tokens", toks);
        g.kv_i32s("tokenizer.ggml.token_type", tok_types);
        g.kv_strs("tokenizer.ggml.merges", {});
        g.kv_u32("tokenizer.ggml.eos_token_id", V - 1u);
    };

    GgufBuilder gq, gr;
    init_meta(gq, true);
    init_meta(gr, false);

    auto add_both_mat = [&](const std::string & nm, int rows, int cols, uint32_t ty, uint32_t seed, float sc) {
        if (ty == GGML_TQT || ty == GGML_TQT3) {
            const int kb = (ty == GGML_TQT) ? 8 : 6;
            const auto qraw = encode_tqt_kb_det(kb, size_t(rows) * size_t(cols), seed, sc);
            const auto rraw = tqt_to_plain_f32(ty, qraw, rows, cols);
            gq.add_tensor(nm, {uint64_t(cols), uint64_t(rows)}, ty, qraw);
            gr.add_tensor(nm, {uint64_t(cols), uint64_t(rows)}, GGML_F32, rraw);
        } else {
            assert(ty == GGML_Q8_0);
            const auto qraw = encode_q8_0(det_values(size_t(rows) * size_t(cols), seed, sc));
            gq.add_tensor(nm, {uint64_t(cols), uint64_t(rows)}, ty, qraw);
            gr.add_tensor(nm, {uint64_t(cols), uint64_t(rows)}, ty, qraw);
        }
    };
    auto add_same = [&](const std::string & nm, std::vector<uint64_t> ne, uint32_t ty, const std::vector<char> & bytes) {
        gq.add_tensor(nm, ne, ty, bytes);
        gr.add_tensor(nm, std::move(ne), ty, bytes);
    };

    add_same("token_embd.weight", {H, V}, GGML_Q8_0, encode_q8_0(det_values(H * V, 1, 0.35f)));
    add_same("output_norm.weight", {H}, GGML_F32, encode_f32(std::vector<float>(H, 1.0f)));
    add_both_mat("output.weight", int(V), int(H), head_type, 2, 0.15f);

    for (uint32_t l = 0; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const uint32_t b = 200u + l * 20u;
        add_same(p + "attn_norm.weight", {H}, GGML_F32, encode_f32(std::vector<float>(H, 1.05f)));
        add_same(p + "attn_post_norm.weight", {H}, GGML_F32, encode_f32(std::vector<float>(H, 0.95f)));
        add_same(p + "attn_q_norm.weight", {HD}, GGML_F32, encode_f32(std::vector<float>(HD, 3.87f)));
        add_same(p + "attn_k_norm.weight", {HD}, GGML_F32, encode_f32(std::vector<float>(HD, 1.0f)));
        add_same(p + "ffn_norm.weight", {H}, GGML_F32, encode_f32(std::vector<float>(H, 1.0f)));
        add_same(p + "ffn_post_norm.weight", {H}, GGML_F32, encode_f32(std::vector<float>(H, 0.9f)));

        if (fused_qkv) {
            add_both_mat(p + "attn_qkv.weight", int(QD + 2u * KD), int(H), attn_type, b + 1, 0.015f);
        } else {
            add_both_mat(p + "attn_q.weight", int(QD), int(H), attn_type, b + 1, 0.015f);
            add_both_mat(p + "attn_k.weight", int(KD), int(H), attn_type, b + 2, 0.015f);
            add_both_mat(p + "attn_v.weight", int(KD), int(H), attn_type, b + 3, 0.015f);
        }
        add_both_mat(p + "attn_gate.weight", int(QD), int(H), attn_type, b + 4, 0.020f);
        add_both_mat(p + "attn_output.weight", int(H), int(QD), attn_type, b + 5, 0.010f);
        add_both_mat(p + "ffn_gate.weight", int(FF), int(H), ffn_type, b + 6, 0.015f);
        add_both_mat(p + "ffn_up.weight", int(FF), int(H), ffn_type, b + 7, 0.015f);
        add_both_mat(p + "ffn_down.weight", int(H), int(FF), ffn_type, b + 8, 0.015f);
    }
    gq.write(q_path);
    gr.write(r_path);

    if (!vulkan_muse_supported(q_path)) {
        std::printf("FAIL [%s] vulkan_muse_supported returned false\n", label.c_str());
        return 1;
    }

    const GgufFile rf = gguf_open(r_path.string());
    MuseCpu cpu(rf);
    auto vk_eng = make_vulkan_muse_engine(q_path.string(), "", ctx_len, 1, EngineOptions{});

    int fails = 0;
    float worst_step = 0.0f, worst_prefill = 0.0f;
    const float tol = 1.0e-2f;
    const std::vector<uint32_t> seq12 = {1u, 7u, 13u, 29u, 4u, 19u, 42u, 3u, 15u, 27u, 8u, 55u};
    std::vector<std::vector<float>> cpu_lg(seq12.size());
    std::vector<std::vector<float>> vk_step_lg(seq12.size());
    std::vector<uint32_t> cpu_tok(seq12.size());

    auto tok_mismatch = [&](uint32_t gtok, uint32_t ctok, const std::vector<float> & clg, float rmax) {
        if (gtok == ctok) return false;
        const float margin = clg[ctok] - clg[gtok];
        return margin > 2.0f * rmax + 1e-4f;
    };

    // 1) Token-by-token step() across SWA window
    for (size_t pos = 0; pos < seq12.size(); ++pos) {
        cpu_lg[pos] = cpu.step(seq12[pos]);
        cpu_tok[pos] = uint32_t(std::max_element(cpu_lg[pos].begin(), cpu_lg[pos].end()) - cpu_lg[pos].begin());
        const uint32_t gtok = vk_eng->step(seq12[pos], uint32_t(pos), true, nullptr);
        vk_step_lg[pos] = vulkan_muse_last_logits(*vk_eng);
        float rmax = 0.0f;
        for (size_t v = 0; v < V; ++v) {
            rmax = std::max(rmax, std::fabs(vk_step_lg[pos][v] - cpu_lg[pos][v]));
        }
        worst_step = std::max(worst_step, rmax);
        if (rmax > tol || tok_mismatch(gtok, cpu_tok[pos], cpu_lg[pos], rmax)) {
            std::printf("FAIL [%s step] pos=%zu diff=%.6f vk_tok=%u cpu_tok=%u\n",
                        label.c_str(), pos, rmax, gtok, cpu_tok[pos]);
            ++fails;
        }
    }

    // 2) Batched prefill_state() (9 tokens, crossing SWA window) + 3 decode step() calls
    const std::vector<uint32_t> pref9(seq12.begin(), seq12.begin() + 9);
    vk_eng->prefill_state(pref9, 0u);
    for (size_t pos = 9; pos < seq12.size(); ++pos) {
        const uint32_t gtok = vk_eng->step(seq12[pos], uint32_t(pos), true, nullptr);
        const auto lg = vulkan_muse_last_logits(*vk_eng);
        float rmax = 0.0f;
        for (size_t v = 0; v < V; ++v) {
            rmax = std::max(rmax, std::fabs(lg[v] - cpu_lg[pos][v]));
        }
        worst_prefill = std::max(worst_prefill, rmax);
        if (rmax > tol || tok_mismatch(gtok, cpu_tok[pos], cpu_lg[pos], rmax)) {
            std::printf("FAIL [%s prefill] pos=%zu diff=%.6f vk_tok=%u cpu_tok=%u\n",
                        label.c_str(), pos, rmax, gtok, cpu_tok[pos]);
            ++fails;
        }
    }

    // 3) Forced Device-Local VRAM -> Host-Visible GTT spill parity (must match all-VRAM bit-for-bit)
    float worst_spill = 0.0f;
    if (check_spill) {
        // Pass vram_budget_bytes = 1 so every weight matrix spills to GTT regardless of scratch buffer size.
        auto spill_eng = make_vulkan_muse_engine_with_vram_budget(q_path.string(), ctx_len, 1u);
        for (size_t pos = 0; pos < seq12.size(); ++pos) {
            const uint32_t stok = spill_eng->step(seq12[pos], uint32_t(pos), true, nullptr);
            const auto slg = vulkan_muse_last_logits(*spill_eng);
            float smax = 0.0f;
            for (size_t v = 0; v < V; ++v) {
                smax = std::max(smax, std::fabs(slg[v] - vk_step_lg[pos][v]));
            }
            worst_spill = std::max(worst_spill, smax);
            if (smax > 1e-6f || stok != cpu_tok[pos]) {
                std::printf("FAIL [%s spill] pos=%zu diff=%.8f spill_tok=%u\n",
                            label.c_str(), pos, smax, stok);
                ++fails;
            }
        }
    }

    std::error_code ec;
    std::filesystem::remove(q_path, ec);
    std::filesystem::remove(r_path, ec);

    std::printf("case %-22s step_diff=%.6f prefill_diff=%.6f spill_diff=%.6f -> %s\n",
                label.c_str(), worst_step, worst_prefill, worst_spill, fails ? "FAIL" : "PASS");
    return fails;
}

}  // namespace

int main() {
    try {
        vk::Device probe;
    } catch (const std::exception & e) {
        std::printf("muse_vulkan: skipped (%s)\n", e.what());
        return 77;
    }

    const auto dir = std::filesystem::temp_directory_path();
    int fails = 0;
    fails += run_case("muse15_tqt3_all", dir, GGML_TQT3, GGML_TQT3, GGML_TQT3, false, false, true);
    fails += run_case("muse15_tqt4_all", dir, GGML_TQT, GGML_TQT, GGML_TQT, false, false, false);
    fails += run_case("muse15_tqt_mix", dir, GGML_TQT, GGML_TQT3, GGML_TQT, false, false, false);
    fails += run_case("muse15_q8_fused_qkv", dir, GGML_Q8_0, GGML_Q8_0, GGML_Q8_0, true, true, false);
    std::printf("muse_vulkan: %s\n", fails ? "FAILED" : "ALL PASS");
    return fails ? 1 : 0;
}
