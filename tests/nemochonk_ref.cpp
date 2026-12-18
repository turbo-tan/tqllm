// CPU reference, 3-format equivalence (llama.cpp GGUF == Maya-L GGUF == native HF safetensors),
// VRAM/split planner, and (when NEMOCHONK_TEST_CUDA is defined) full CUDA engine parity + GDP verify/commit rollback.
#include "dequant.hpp"
#include "expert_bank_plan.hpp"
#include "gguf.hpp"
#include "hf_folder.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_cpu_ref.hpp"
#include "nemochonk_plan.hpp"
#include "os_file.hpp"

#ifdef NEMOCHONK_TEST_CUDA
#include "device_caps.hpp"
#include "engine.hpp"
#include "nemochonk_cuda.hpp"
#include "tqllm/model.hpp"
#include <cuda_runtime.h>
#include <future>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            std::abort();                                                                       \
        }                                                                                       \
    } while (0)

using namespace tqllm;

namespace {

// Deterministic pseudo-random float generator in [-scale, +scale]
struct Rng {
    uint64_t state = 0x9e3779b97f4a7c15ull;
    uint32_t next_u32() {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        return uint32_t((state * 2685821657736338717ull) >> 32);
    }
    float uniform(float scale) {
        return (float(next_u32()) / float(0xffffffffu) * 2.0f - 1.0f) * scale;
    }
    std::vector<float> vec(size_t n, float scale = 0.25f) {
        std::vector<float> v(n);
        for (float & x : v) x = uniform(scale);
        return v;
    }
};

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::vector<char> to_bf16_bytes(const std::vector<float> & v) {
    std::vector<char> out(v.size() * 2);
    for (size_t i = 0; i < v.size(); ++i) {
        const uint16_t b = f32_to_bf16(v[i]);
        std::memcpy(out.data() + 2 * i, &b, 2);
    }
    return out;
}

std::vector<char> to_f32_bytes(const std::vector<float> & v) {
    std::vector<char> out(v.size() * 4);
    std::memcpy(out.data(), v.data(), out.size());
    return out;
}

// Quantize a float matrix [rows, cols] (cols % 32 == 0) into BOTH:
//   - ggml split-half MXFP4 bytes (1B E8M0 scale + 16B split-half nibbles per 32)
//   - Mistral HF interleaved MXFP4 U8 weight [rows, cols/2] + U8 E8M0 weight_scale [rows, cols/32]
// Guarantees BIT-EXACT identical dequantized weights across GGUF and HF!
struct Mxfp4Pair {
    std::vector<char> ggml_bytes;
    std::vector<uint8_t> hf_packed;
    std::vector<uint8_t> hf_scales;
};

uint8_t quant_e2m1(float x) {
    static constexpr float kGrid[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const uint8_t sign = (x < 0.0f) ? 8u : 0u;
    const float ax = std::fabs(x);
    int best = 0;
    float best_d = std::fabs(ax - kGrid[0]);
    for (int i = 1; i < 8; ++i) {
        const float d = std::fabs(ax - kGrid[i]);
        if (d < best_d) { best = i; best_d = d; }
    }
    return uint8_t(sign | uint8_t(best));
}

Mxfp4Pair quantize_mxfp4_both(const std::vector<float> & w, int rows, int cols) {
    CHECK(cols % 32 == 0);
    const int nb = cols / 32;
    Mxfp4Pair out;
    out.ggml_bytes.resize(size_t(rows) * size_t(nb) * 17u);
    out.hf_packed.resize(size_t(rows) * size_t(cols / 2));
    out.hf_scales.resize(size_t(rows) * size_t(nb));

    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const float * src = w.data() + size_t(r) * size_t(cols) + size_t(b) * 32u;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[i]));
            int exp = 0;
            if (amax > 0.0f) {
                (void)std::frexp(amax / 6.0f, &exp);
            }
            const int e8m0 = std::clamp(exp + 127, 1, 254);
            // ggml MXFP4 dequant uses scale = 2^(e8m0 - 127) (exact half-ulps via kvalues_mxfp4 * 0.5)
            const float scale = std::ldexp(1.0f, e8m0 - 127);
            const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

            uint8_t q[32];
            for (int i = 0; i < 32; ++i) q[i] = quant_e2m1(src[i] * inv);

            // 1) ggml split-half: low nibble = j (0..15), high nibble = j + 16
            char * dst_g = out.ggml_bytes.data() + (size_t(r) * size_t(nb) + size_t(b)) * 17u;
            dst_g[0] = char(uint8_t(e8m0));
            for (int j = 0; j < 16; ++j) {
                dst_g[1 + j] = char(uint8_t((q[j] & 0x0fu) | ((q[j + 16] & 0x0fu) << 4)));
            }

            // 2) HF Mistral interleaved: low nibble = 2*j, high nibble = 2*j + 1
            out.hf_scales[size_t(r) * size_t(nb) + size_t(b)] = uint8_t(e8m0);
            uint8_t * dst_h = out.hf_packed.data() + size_t(r) * size_t(cols / 2) + size_t(b) * 16u;
            for (int j = 0; j < 16; ++j) {
                dst_h[j] = uint8_t((q[2 * j] & 0x0fu) | ((q[2 * j + 1] & 0x0fu) << 4));
            }
        }
    }
    return out;
}

// Minimal GGUF v3 writer supporting F32, BF16, and MXFP4 tensors + metadata arrays
struct GgufWriter {
    struct Entry {
        std::string name;
        uint32_t type;
        std::vector<uint64_t> ne;
        std::vector<char> bytes;
    };
    std::vector<char> kv_buf;
    uint64_t n_kv = 0;
    std::vector<Entry> tensors;

    template <typename T>
    static void append(std::vector<char> & dst, T v) {
        const size_t at = dst.size();
        dst.resize(at + sizeof(T));
        std::memcpy(dst.data() + at, &v, sizeof(T));
    }
    static void append_str(std::vector<char> & dst, const std::string & s) {
        append<uint64_t>(dst, s.size());
        dst.insert(dst.end(), s.begin(), s.end());
    }
    void kv_str(const std::string & k, const std::string & v) {
        ++n_kv; append_str(kv_buf, k); append<uint32_t>(kv_buf, 8); append_str(kv_buf, v);
    }
    void kv_u32(const std::string & k, uint32_t v) {
        ++n_kv; append_str(kv_buf, k); append<uint32_t>(kv_buf, 4); append<uint32_t>(kv_buf, v);
    }
    void kv_f32(const std::string & k, float v) {
        ++n_kv; append_str(kv_buf, k); append<uint32_t>(kv_buf, 6); append<float>(kv_buf, v);
    }
    void kv_bool(const std::string & k, bool v) {
        ++n_kv; append_str(kv_buf, k); append<uint32_t>(kv_buf, 7); append<uint8_t>(kv_buf, v ? 1 : 0);
    }
    void kv_u32_arr(const std::string & k, const std::vector<uint32_t> & arr) {
        ++n_kv; append_str(kv_buf, k); append<uint32_t>(kv_buf, 9); append<uint32_t>(kv_buf, 4);
        append<uint64_t>(kv_buf, arr.size());
        for (uint32_t v : arr) append<uint32_t>(kv_buf, v);
    }
    void add_tensor(const std::string & name, uint32_t type, std::vector<uint64_t> ne, std::vector<char> bytes) {
        tensors.push_back({name, type, std::move(ne), std::move(bytes)});
    }
    void write(const std::filesystem::path & path) const {
        constexpr uint64_t kAlign = 32;
        std::vector<char> hdr;
        append<uint32_t>(hdr, 0x46554747u);
        append<uint32_t>(hdr, 3u);
        append<uint64_t>(hdr, tensors.size());
        append<uint64_t>(hdr, n_kv);
        hdr.insert(hdr.end(), kv_buf.begin(), kv_buf.end());

        uint64_t off = 0;
        for (const auto & t : tensors) {
            append_str(hdr, t.name);
            append<uint32_t>(hdr, uint32_t(t.ne.size()));
            for (uint64_t d : t.ne) append<uint64_t>(hdr, d);
            append<uint32_t>(hdr, t.type);
            append<uint64_t>(hdr, off);
            off = ((off + t.bytes.size() + kAlign - 1) / kAlign) * kAlign;
        }
        while (hdr.size() % kAlign != 0) hdr.push_back(0);

        std::ofstream out(path, std::ios::binary);
        CHECK(out.good());
        out.write(hdr.data(), std::streamsize(hdr.size()));
        for (const auto & t : tensors) {
            out.write(t.bytes.data(), std::streamsize(t.bytes.size()));
            const size_t pad = (kAlign - (t.bytes.size() % kAlign)) % kAlign;
            for (size_t i = 0; i < pad; ++i) out.put(0);
        }
        CHECK(out.good());
    }
};

// Minimal single-file Safetensors writer
struct SafeWriter {
    struct Entry {
        std::string name;
        std::string dtype;
        std::vector<uint64_t> shape;  // PyTorch order [rows, cols]
        std::vector<char> bytes;
    };
    std::vector<Entry> items;

    void add(const std::string & name, const std::string & dtype, std::vector<uint64_t> shape, std::vector<char> bytes) {
        items.push_back({name, dtype, std::move(shape), std::move(bytes)});
    }
    void write(const std::filesystem::path & path) const {
        std::string json = "{";
        uint64_t off = 0;
        for (size_t i = 0; i < items.size(); ++i) {
            const auto & e = items[i];
            if (i) json += ",";
            json += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
            for (size_t j = 0; j < e.shape.size(); ++j) {
                if (j) json += ",";
                json += std::to_string(e.shape[j]);
            }
            json += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + e.bytes.size()) + "]}";
            off += e.bytes.size();
        }
        json += "}";
        while (json.size() % 8 != 0) json.push_back(' ');
        const uint64_t hlen = json.size();
        std::ofstream out(path, std::ios::binary);
        CHECK(out.good());
        out.write(reinterpret_cast<const char *>(&hlen), 8);
        out.write(json.data(), std::streamsize(json.size()));
        for (const auto & e : items) out.write(e.bytes.data(), std::streamsize(e.bytes.size()));
        CHECK(out.good());
    }
};

// Tiny NemoChonk dimensions exercising ALL 4 block types: "M-M*EM" (6 Megatron entries -> 4 blocks)
// All matrix widths are multiples of 32 so MXFP4 GPU banks + BF16 dense kernels run natively!
struct TinyDims {
    static constexpr int vocab = 64;
    static constexpr int hidden = 64;
    static constexpr int hc_mult = 3;
    static constexpr float hc_max_forget = 0.1f;
    static constexpr int n_head = 4;
    static constexpr int n_kv_head = 1;
    static constexpr int head_dim = 32;
    static constexpr int idx_n_head = 2;
    static constexpr int idx_head_dim = 16;
    static constexpr int idx_top_k = 4;  // T = 7 > 4 -> exercises BOTH dense (pos<4) & sparse (pos>=4)!
    static constexpr int gdp_h = 4;
    static constexpr int gdp_dk = 16;
    static constexpr int gdp_dv = 8;
    static constexpr int gdp_inner = gdp_h * gdp_dv;  // 32
    static constexpr int gdp_r = 3;
    static constexpr int gdp_conv_k = 4;
    static constexpr int ff_dense = 64;
    static constexpr int n_expert = 6;
    static constexpr int n_expert_used = 2;
    static constexpr int latent = 64;
    static constexpr int ff_exp = 64;
    static constexpr float routed_scale = 3.16f;
    static constexpr float relu_clamp = 16.0f;
    static constexpr float rms_eps = 1e-5f;
    static constexpr float idx_eps = 1e-6f;
};

std::vector<float> reorder_hh_f32(const std::vector<float> & raw, int cols, int H, int R, int block) {
    const auto b = nemochonk_reorder_householder_bytes(to_f32_bytes(raw), size_t(cols) * 4u, H, R, block);
    std::vector<float> out(raw.size());
    std::memcpy(out.data(), b.data(), b.size());
    return out;
}

float fn_sig(float x) { return 1.0f / (1.0f + std::exp(-x)); }

struct TripleFixtures {
    std::filesystem::path gguf_llama;
    std::filesystem::path gguf_maya;
    std::filesystem::path hf_dir;
};

TripleFixtures build_triple_fixtures(const std::filesystem::path & root, bool with_mtp = false) {
    std::filesystem::create_directories(root);
    const auto hf_dir = root / "hf_nemochonk";
    std::filesystem::create_directories(hf_dir);

    GgufWriter gl, gm;
    SafeWriter sf;
    Rng rng;

    // Metadata for LlamaCpp GGUF
    gl.kv_str("general.architecture", "nemochonk");
    gl.kv_u32("nemochonk.block_count", 4);
    gl.kv_u32("nemochonk.context_length", 128);
    gl.kv_u32("nemochonk.embedding_length", TinyDims::hidden);
    gl.kv_u32("nemochonk.vocab_size", TinyDims::vocab);
    gl.kv_u32("nemochonk.attention.head_count", TinyDims::n_head);
    gl.kv_u32_arr("nemochonk.attention.head_count_kv", {0, 0, TinyDims::n_kv_head, 0});
    gl.kv_u32("nemochonk.attention.key_length", TinyDims::head_dim);
    gl.kv_u32("nemochonk.attention.value_length", TinyDims::head_dim);
    gl.kv_f32("nemochonk.attention.layer_norm_rms_epsilon", TinyDims::rms_eps);
    gl.kv_f32("nemochonk.attention.layer_norm_epsilon", TinyDims::idx_eps);
    gl.kv_u32("nemochonk.attention.indexer.head_count", TinyDims::idx_n_head);
    gl.kv_u32("nemochonk.attention.indexer.key_length", TinyDims::idx_head_dim);
    gl.kv_u32("nemochonk.attention.indexer.top_k", TinyDims::idx_top_k);
    gl.kv_u32("nemochonk.ssm.conv_kernel", TinyDims::gdp_conv_k);
    gl.kv_u32("nemochonk.ssm.group_count", TinyDims::gdp_h);
    gl.kv_u32("nemochonk.ssm.state_size", TinyDims::gdp_dk);
    gl.kv_u32("nemochonk.ssm.time_step_rank", TinyDims::gdp_h);
    gl.kv_u32("nemochonk.ssm.inner_size", TinyDims::gdp_inner);
    gl.kv_u32("nemochonk.hyper_connection.count", TinyDims::hc_mult);
    gl.kv_u32_arr("nemochonk.feed_forward_length", {TinyDims::ff_dense, 0, 0, 0});
    gl.kv_u32_arr("nemochonk.expert_feed_forward_length", {0, 0, TinyDims::ff_exp, 0});
    gl.kv_u32("nemochonk.expert_count", TinyDims::n_expert);
    gl.kv_u32("nemochonk.expert_used_count", TinyDims::n_expert_used);
    gl.kv_u32("nemochonk.expert_shared_count", 1);
    gl.kv_u32("nemochonk.moe_latent_size", TinyDims::latent);
    gl.kv_f32("nemochonk.expert_weights_scale", TinyDims::routed_scale);
    gl.kv_bool("nemochonk.expert_weights_norm", true);
    gl.kv_str("nemochonk.router_bias_space", "score");
    gl.kv_f32("nemochonk.squared_relu_tanh_clamp_scale", TinyDims::relu_clamp);
    gl.kv_u32("tokenizer.ggml.eos_token_id", 2);

    // Metadata for Maya-L GGUF
    gm.kv_str("general.architecture", "nemochonk");
    gm.kv_str("nemochonk.hybrid_layer_pattern", "M-M*EM");
    gm.kv_u32("nemochonk.context_length", 128);
    gm.kv_u32("nemochonk.embedding_length", TinyDims::hidden);
    gm.kv_u32("nemochonk.vocab_size", TinyDims::vocab);
    gm.kv_u32("nemochonk.attention.head_count", TinyDims::n_head);
    gm.kv_u32("nemochonk.attention.head_count_kv", TinyDims::n_kv_head);
    gm.kv_u32("nemochonk.attention.key_length", TinyDims::head_dim);
    gm.kv_f32("nemochonk.attention.layer_norm_rms_epsilon", TinyDims::rms_eps);
    gm.kv_f32("nemochonk.attention.layer_norm_epsilon", TinyDims::idx_eps);
    gm.kv_u32("nemochonk.attention.indexer.head_count", TinyDims::idx_n_head);
    gm.kv_u32("nemochonk.attention.indexer.key_length", TinyDims::idx_head_dim);
    gm.kv_u32("nemochonk.attention.indexer.top_k", TinyDims::idx_top_k);
    gm.kv_u32("nemochonk.ssm.conv_kernel", TinyDims::gdp_conv_k);
    gm.kv_u32("nemochonk.ssm.group_count", TinyDims::gdp_h);
    gm.kv_u32("nemochonk.ssm.state_size", TinyDims::gdp_dk);
    gm.kv_u32("nemochonk.ssm.inner_size", TinyDims::gdp_inner);
    gm.kv_u32("nemochonk.hyper_connection.count", TinyDims::hc_mult);
    gm.kv_f32("nemochonk.params.residual.wide_residual.retention.max_forget", TinyDims::hc_max_forget);
    gm.kv_u32("nemochonk.feed_forward_length", TinyDims::ff_dense);
    gm.kv_u32("nemochonk.expert_feed_forward_length", TinyDims::ff_exp);
    gm.kv_u32("nemochonk.expert_count", TinyDims::n_expert);
    gm.kv_u32("nemochonk.expert_used_count", TinyDims::n_expert_used);
    gm.kv_u32("nemochonk.expert_shared_count", 1);
    gm.kv_u32("nemochonk.moe_latent_size", TinyDims::latent);
    gm.kv_f32("nemochonk.expert_weights_scale", TinyDims::routed_scale);
    gm.kv_str("nemochonk.params.moe.renorm_strategy", "NORMALIZED_SIGMOID");
    gm.kv_str("nemochonk.router_bias_space", "score");
    gm.kv_f32("nemochonk.squared_relu_tanh_clamp_scale", TinyDims::relu_clamp);
    gm.kv_u32("tokenizer.ggml.eos_token_id", 2);

    // Helper: round float values to BF16 grid so LlamaCpp, Maya, and HF BF16 tensors are BIT-FOR-BIT IDENTICAL!
    auto bf16_grid = [](std::vector<float> v) {
        for (float & x : v) x = bf16_to_f32(f32_to_bf16(x));
        return v;
    };
    auto add_mat_all = [&](const std::string & nl, const std::string & nm, int rows, int cols, float scale = 0.15f) {
        const auto w = bf16_grid(rng.vec(size_t(rows) * size_t(cols), scale));
        const auto raw = to_bf16_bytes(w);
        gl.add_tensor(nl, GGML_BF16, {uint64_t(cols), uint64_t(rows)}, raw);
        gm.add_tensor(nm, GGML_BF16, {uint64_t(cols), uint64_t(rows)}, raw);
        sf.add(nm, "BF16", {uint64_t(rows), uint64_t(cols)}, raw);
        return w;
    };
    auto add_vec_all = [&](const std::string & nl, const std::string & nm, int n, float bias = 1.0f, float scale = 0.1f) {
        auto v = rng.vec(size_t(n), scale);
        for (float & x : v) x += bias;
        const auto raw = to_f32_bytes(v);
        gl.add_tensor(nl, GGML_F32, {uint64_t(n)}, raw);
        gm.add_tensor(nm, GGML_F32, {uint64_t(n)}, raw);
        sf.add(nm, "F32", {uint64_t(n)}, raw);
        return v;
    };
    auto add_hc_read = [&](const std::string & nl, const std::string & nm) {
        const auto raw_logits = rng.vec(TinyDims::hc_mult, 0.5f);
        std::vector<float> sig(TinyDims::hc_mult);
        for (int s = 0; s < TinyDims::hc_mult; ++s) sig[size_t(s)] = fn_sig(raw_logits[size_t(s)]);
        gl.add_tensor(nl, GGML_F32, {TinyDims::hc_mult}, to_f32_bytes(sig));
        gm.add_tensor(nm, GGML_F32, {TinyDims::hc_mult}, to_f32_bytes(raw_logits));
        sf.add(nm, "F32", {TinyDims::hc_mult}, to_f32_bytes(raw_logits));
    };
    auto add_hc_write = [&](const std::string & nl, const std::string & nm) {
        const auto raw_logits = rng.vec(TinyDims::hc_mult, 0.5f);
        std::vector<float> two_sig(TinyDims::hc_mult);
        for (int s = 0; s < TinyDims::hc_mult; ++s) two_sig[size_t(s)] = 2.0f * fn_sig(raw_logits[size_t(s)]);
        gl.add_tensor(nl, GGML_F32, {TinyDims::hc_mult}, to_f32_bytes(two_sig));
        gm.add_tensor(nm, GGML_F32, {TinyDims::hc_mult}, to_f32_bytes(raw_logits));
        sf.add(nm, "F32", {TinyDims::hc_mult}, to_f32_bytes(raw_logits));
    };
    auto add_hc_mix = [&](const std::string & nl, const std::string & nm) {
        const auto raw_ret = rng.vec(TinyDims::hc_mult, 0.5f);
        std::vector<float> mat(size_t(TinyDims::hc_mult * TinyDims::hc_mult), 0.0f);
        for (int s = 0; s < TinyDims::hc_mult; ++s) {
            mat[size_t(s * TinyDims::hc_mult + s)] = 1.0f - TinyDims::hc_max_forget * fn_sig(-raw_ret[size_t(s)]);
        }
        gl.add_tensor(nl, GGML_F32, {TinyDims::hc_mult, TinyDims::hc_mult}, to_f32_bytes(mat));
        gm.add_tensor(nm, GGML_F32, {TinyDims::hc_mult}, to_f32_bytes(raw_ret));
        sf.add(nm, "F32", {TinyDims::hc_mult}, to_f32_bytes(raw_ret));
    };

    // Global tensors
    add_mat_all("token_embd.weight", "tok_embeddings.weight", TinyDims::vocab, TinyDims::hidden, 0.3f);
    add_mat_all("output.weight", "output.weight", TinyDims::vocab, TinyDims::hidden, 0.2f);
    add_vec_all("output_norm.weight", "norm.weight", TinyDims::hidden, 1.0f, 0.05f);
    add_hc_read("hc_head_read.weight", "wide_residual_readout.read_logit");

    // 4 blocks for pattern "M-M*EM":
    // blk 0: M- (megatron mixer=0, dense=1)
    // blk 1: M  (megatron mixer=2)
    // blk 2: *E (megatron mixer=3)
    // blk 3: M  (megatron mixer=5)
    struct BlkSpec { bool gdp; bool dense; bool moe; int m_idx; int d_idx; };
    const BlkSpec specs[4] = {
        {true, true, false, 0, 1},
        {true, false, false, 2, -1},
        {false, false, true, 3, -1},
        {true, false, false, 5, -1},
    };

    for (int b = 0; b < 4; ++b) {
        const auto & sp = specs[b];
        const std::string pl = "blk." + std::to_string(b) + ".";
        const std::string pm = "layers." + std::to_string(sp.m_idx) + ".";
        add_vec_all(pl + "attn_norm.weight", pm + "attention_norm.weight", TinyDims::hidden, 1.0f, 0.05f);
        add_hc_read(pl + "hc_attn_read.weight", pm + "attention_connection.reader.read_logit");
        add_hc_write(pl + "hc_attn_write.weight", pm + "attention_connection.writer.write_logit");
        add_hc_mix(pl + "hc_attn_mix.weight", pm + "attention_connection.writer.discount.retention_logit");

        if (sp.gdp) {
            const int H = TinyDims::gdp_h, dk = TinyDims::gdp_dk, dv = TinyDims::gdp_dv, R = TinyDims::gdp_r;
            const int D = TinyDims::hidden, ck = TinyDims::gdp_conv_k;
            add_mat_all(pl + "attn_q.weight", pm + "attention.wq.weight", H * dk, D);

            // wk, wv, w_beta: Mistral/Maya in (H, R, block) order; LlamaCpp in (R, H, block) order
            auto add_hh_mat = [&](const std::string & nl, const std::string & nm, int block) {
                const int rows = H * R * block;
                const auto w_maya = bf16_grid(rng.vec(size_t(rows) * size_t(D), 0.15f));
                const auto w_llama = reorder_hh_f32(w_maya, D, H, R, block);
                gl.add_tensor(nl, GGML_BF16, {uint64_t(D), uint64_t(rows)}, to_bf16_bytes(w_llama));
                gm.add_tensor(nm, GGML_BF16, {uint64_t(D), uint64_t(rows)}, to_bf16_bytes(w_maya));
                sf.add(nm, "BF16", {uint64_t(rows), uint64_t(D)}, to_bf16_bytes(w_maya));
            };
            add_hh_mat(pl + "attn_k.weight", pm + "attention.wk.weight", dk);
            add_hh_mat(pl + "attn_v.weight", pm + "attention.wv.weight", dv);
            add_mat_all(pl + "attn_output.weight", pm + "attention.wo.weight", D, H * dv);
            add_mat_all(pl + "attn_gate.weight", pm + "attention.wo_gate.weight", H * dv, D);
            add_mat_all(pl + "ssm_alpha.weight", pm + "attention.w_decay.weight", H, D);
            add_hh_mat(pl + "ssm_beta.weight", pm + "attention.w_beta.weight", 1);

            const auto a_log = rng.vec(H, 0.5f);
            std::vector<float> ssm_a(H);
            for (int h = 0; h < H; ++h) ssm_a[size_t(h)] = -std::exp(a_log[size_t(h)]);
            gl.add_tensor(pl + "ssm_a.weight", GGML_F32, {uint64_t(H)}, to_f32_bytes(ssm_a));
            gm.add_tensor(pm + "attention.decay.A_log", GGML_F32, {uint64_t(H)}, to_f32_bytes(a_log));
            sf.add(pm + "attention.decay.A_log", "F32", {uint64_t(H)}, to_f32_bytes(a_log));

            add_vec_all(pl + "ssm_dt.bias", pm + "attention.decay.dt_bias", H, 0.0f, 0.2f);
            add_vec_all(pl + "ssm_norm.weight", pm + "attention.o_norm.weight", H * dv, 1.0f, 0.05f);

            // Separate q/k/v conv1d in Maya (3D {4, 1, C}!) and HF ([C, 1, 4]), merged in LlamaCpp
            const auto qc = rng.vec(size_t(H * dk * ck), 0.2f);
            const auto kc = rng.vec(size_t(H * R * dk * ck), 0.2f);
            const auto vc = rng.vec(size_t(H * R * dv * ck), 0.2f);
            gm.add_tensor(pm + "attention.q_conv1d.weight", GGML_F32, {uint64_t(ck), 1, uint64_t(H * dk)}, to_f32_bytes(qc));
            gm.add_tensor(pm + "attention.k_conv1d.weight", GGML_F32, {uint64_t(ck), 1, uint64_t(H * R * dk)}, to_f32_bytes(kc));
            gm.add_tensor(pm + "attention.v_conv1d.weight", GGML_F32, {uint64_t(ck), 1, uint64_t(H * R * dv)}, to_f32_bytes(vc));
            sf.add(pm + "attention.q_conv1d.weight", "F32", {uint64_t(H * dk), 1, uint64_t(ck)}, to_f32_bytes(qc));
            sf.add(pm + "attention.k_conv1d.weight", "F32", {uint64_t(H * R * dk), 1, uint64_t(ck)}, to_f32_bytes(kc));
            sf.add(pm + "attention.v_conv1d.weight", "F32", {uint64_t(H * R * dv), 1, uint64_t(ck)}, to_f32_bytes(vc));

            const auto kc_r = reorder_hh_f32(kc, ck, H, R, dk);
            const auto vc_r = reorder_hh_f32(vc, ck, H, R, dv);
            std::vector<float> merged;
            merged.insert(merged.end(), qc.begin(), qc.end());
            merged.insert(merged.end(), kc_r.begin(), kc_r.end());
            merged.insert(merged.end(), vc_r.begin(), vc_r.end());
            const uint64_t ch = uint64_t(H * (dk + R * (dk + dv)));
            gl.add_tensor(pl + "ssm_conv1d.weight", GGML_F32, {uint64_t(ck), ch}, to_f32_bytes(merged));
        } else {
            const int D = TinyDims::hidden, nh = TinyDims::n_head, hd = TinyDims::head_dim;
            const int ih = TinyDims::idx_n_head, id = TinyDims::idx_head_dim;
            add_mat_all(pl + "attn_q.weight", pm + "attention.wq.weight", nh * hd, D);
            add_mat_all(pl + "attn_k.weight", pm + "attention.wk.weight", hd, D);
            add_mat_all(pl + "attn_v.weight", pm + "attention.wv.weight", hd, D);
            add_mat_all(pl + "attn_output.weight", pm + "attention.wo.weight", D, nh * hd);
            add_vec_all(pl + "indexer.q_norm.weight", pm + "attention.indexer.q_input_norm.weight", D, 1.0f, 0.05f);
            add_vec_all(pl + "indexer.q_norm.bias", pm + "attention.indexer.q_input_norm.bias", D, 0.0f, 0.05f);
            add_vec_all(pl + "indexer.k_norm.weight", pm + "attention.indexer.k_norm.weight", id, 1.0f, 0.05f);
            add_vec_all(pl + "indexer.k_norm.bias", pm + "attention.indexer.k_norm.bias", id, 0.0f, 0.05f);
            add_mat_all(pl + "indexer.attn_q_b.weight", pm + "attention.indexer.wq_b.weight", ih * id, D);
            add_mat_all(pl + "indexer.attn_k.weight", pm + "attention.indexer.wk.weight", id, D);
            add_mat_all(pl + "indexer.proj.weight", pm + "attention.indexer.weights_proj.weight", ih, D);
        }

        if (sp.dense) {
            const std::string pf = "layers." + std::to_string(sp.d_idx) + ".";
            add_vec_all(pl + "ffn_norm.weight", pf + "ffn_norm.weight", TinyDims::hidden, 1.0f, 0.05f);
            add_hc_read(pl + "hc_ffn_read.weight", pf + "ffn_connection.reader.read_logit");
            add_hc_write(pl + "hc_ffn_write.weight", pf + "ffn_connection.writer.write_logit");
            add_hc_mix(pl + "hc_ffn_mix.weight", pf + "ffn_connection.writer.discount.retention_logit");
            add_mat_all(pl + "ffn_up.weight", pf + "ffn.ffn.w1.weight", TinyDims::ff_dense, TinyDims::hidden);
            add_mat_all(pl + "ffn_down.weight", pf + "ffn.ffn.w2.weight", TinyDims::hidden, TinyDims::ff_dense);
        } else if (sp.moe) {
            add_vec_all(pl + "ffn_norm.weight", pm + "ffn_norm.weight", TinyDims::hidden, 1.0f, 0.05f);
            add_hc_read(pl + "hc_ffn_read.weight", pm + "ffn_connection.reader.read_logit");
            add_hc_write(pl + "hc_ffn_write.weight", pm + "ffn_connection.writer.write_logit");
            add_hc_mix(pl + "hc_ffn_mix.weight", pm + "ffn_connection.writer.discount.retention_logit");
            add_hc_read(pl + "hc_moe_read.weight", pm + "shortcut_moe_reader.read_logit");
            add_vec_all(pl + "ffn_pre_exp_norm.weight", pm + "shortcut_moe_pre_norm.weight", TinyDims::hidden, 1.0f, 0.05f);
            add_mat_all(pl + "ffn_gate_inp.weight", pm + "gate.weight", TinyDims::n_expert, TinyDims::hidden);
            add_vec_all(pl + "exp_probs_b.bias", pm + "router_biases", TinyDims::n_expert, 0.0f, 0.05f);
            add_mat_all(pl + "ffn_latent_down.weight", pm + "routed_expert_down_proj.weight", TinyDims::latent, TinyDims::hidden);
            add_mat_all(pl + "ffn_latent_up.weight", pm + "routed_expert_up_proj.weight", TinyDims::hidden, TinyDims::latent);
            add_vec_all(pl + "ffn_routed_norm.weight", pm + "routed_expert_norm.weight", TinyDims::latent, 1.0f, 0.05f);
            add_mat_all(pl + "ffn_up_shexp.weight", pm + "shared_experts.w1.weight", TinyDims::ff_exp, TinyDims::hidden);
            add_mat_all(pl + "ffn_down_shexp.weight", pm + "shared_experts.w2.weight", TinyDims::hidden, TinyDims::ff_exp);

            // Routed 2-matrix MXFP4 experts (split-half in GGUF, interleaved + weight_scale in HF!)
            std::vector<char> up_ggml_all, dn_ggml_all;
            for (int e = 0; e < TinyDims::n_expert; ++e) {
                const auto w1 = rng.vec(size_t(TinyDims::ff_exp) * size_t(TinyDims::latent), 0.2f);
                const auto w2 = rng.vec(size_t(TinyDims::latent) * size_t(TinyDims::ff_exp), 0.2f);
                const auto q1 = quantize_mxfp4_both(w1, TinyDims::ff_exp, TinyDims::latent);
                const auto q2 = quantize_mxfp4_both(w2, TinyDims::latent, TinyDims::ff_exp);
                up_ggml_all.insert(up_ggml_all.end(), q1.ggml_bytes.begin(), q1.ggml_bytes.end());
                dn_ggml_all.insert(dn_ggml_all.end(), q2.ggml_bytes.begin(), q2.ggml_bytes.end());

                const std::string ep = pm + "experts." + std::to_string(e) + ".";
                sf.add(ep + "w1.weight", "U8", {TinyDims::ff_exp, TinyDims::latent / 2},
                       std::vector<char>(q1.hf_packed.begin(), q1.hf_packed.end()));
                sf.add(ep + "w1.weight_scale", "U8", {TinyDims::ff_exp, TinyDims::latent / 32},
                       std::vector<char>(q1.hf_scales.begin(), q1.hf_scales.end()));
                sf.add(ep + "w2.weight", "U8", {TinyDims::latent, TinyDims::ff_exp / 2},
                       std::vector<char>(q2.hf_packed.begin(), q2.hf_packed.end()));
                sf.add(ep + "w2.weight_scale", "U8", {TinyDims::latent, TinyDims::ff_exp / 32},
                       std::vector<char>(q2.hf_scales.begin(), q2.hf_scales.end()));
            }
            gl.add_tensor(pl + "ffn_up_exps.weight", GGML_MXFP4, {TinyDims::latent, TinyDims::ff_exp, TinyDims::n_expert}, up_ggml_all);
            gl.add_tensor(pl + "ffn_down_exps.weight", GGML_MXFP4, {TinyDims::ff_exp, TinyDims::latent, TinyDims::n_expert}, dn_ggml_all);
            gm.add_tensor(pm + "experts.w1.weight", GGML_MXFP4, {TinyDims::latent, TinyDims::ff_exp, TinyDims::n_expert}, up_ggml_all);
            gm.add_tensor(pm + "experts.w2.weight", GGML_MXFP4, {TinyDims::ff_exp, TinyDims::latent, TinyDims::n_expert}, dn_ggml_all);
        }
    }

    if (with_mtp) {
        const int D = TinyDims::hidden, nh = TinyDims::n_head, hd = TinyDims::head_dim;
        const int ih = TinyDims::idx_n_head, id = TinyDims::idx_head_dim;
        gl.kv_u32("nemochonk.mtp.layer_count", 1);
        gl.kv_u32("nemochonk.mtp.depth", 3);
        gm.kv_u32("nemochonk.params.mtp.depth", 3);

        add_vec_all("mtp.enorm.weight", "mtp_norm_e.weight", D, 1.0f, 0.05f);
        add_vec_all("mtp.hnorm.weight", "mtp_norm_h.weight", D, 1.0f, 0.05f);
        add_mat_all("mtp.eh_proj.weight", "mtp_linear.weight", D, 2 * D);
        add_vec_all("mtp.final_norm.weight", "mtp_norm.weight", D, 1.0f, 0.05f);

        const std::string pl = "mtp.0.";
        const std::string pm = "mtp_layers.0.";
        add_vec_all(pl + "attn_norm.weight", pm + "attention_norm.weight", D, 1.0f, 0.05f);
        add_mat_all(pl + "attn_q.weight", pm + "attention.wq.weight", nh * hd, D);
        add_mat_all(pl + "attn_k.weight", pm + "attention.wk.weight", hd, D);
        add_mat_all(pl + "attn_v.weight", pm + "attention.wv.weight", hd, D);
        add_mat_all(pl + "attn_output.weight", pm + "attention.wo.weight", D, nh * hd);
        add_vec_all(pl + "indexer.q_norm.weight", pm + "attention.indexer.q_input_norm.weight", D, 1.0f, 0.05f);
        add_vec_all(pl + "indexer.q_norm.bias", pm + "attention.indexer.q_input_norm.bias", D, 0.0f, 0.05f);
        add_vec_all(pl + "indexer.k_norm.weight", pm + "attention.indexer.k_norm.weight", id, 1.0f, 0.05f);
        add_vec_all(pl + "indexer.k_norm.bias", pm + "attention.indexer.k_norm.bias", id, 0.0f, 0.05f);
        add_mat_all(pl + "indexer.attn_q_b.weight", pm + "attention.indexer.wq_b.weight", ih * id, D);
        add_mat_all(pl + "indexer.attn_k.weight", pm + "attention.indexer.wk.weight", id, D);
        add_mat_all(pl + "indexer.proj.weight", pm + "attention.indexer.weights_proj.weight", ih, D);

        add_vec_all(pl + "ffn_norm.weight", pm + "ffn_norm.weight", D, 1.0f, 0.05f);
        add_vec_all(pl + "ffn_pre_exp_norm.weight", pm + "shortcut_moe_pre_norm.weight", D, 1.0f, 0.05f);
        add_mat_all(pl + "ffn_gate_inp.weight", pm + "gate.weight", TinyDims::n_expert, D);
        add_vec_all(pl + "exp_probs_b.bias", pm + "router_biases", TinyDims::n_expert, 0.0f, 0.05f);
        add_mat_all(pl + "ffn_latent_down.weight", pm + "routed_expert_down_proj.weight", TinyDims::latent, D);
        add_mat_all(pl + "ffn_latent_up.weight", pm + "routed_expert_up_proj.weight", D, TinyDims::latent);
        add_vec_all(pl + "ffn_routed_norm.weight", pm + "routed_expert_norm.weight", TinyDims::latent, 1.0f, 0.05f);
        add_mat_all(pl + "ffn_up_shexp.weight", pm + "shared_experts.w1.weight", TinyDims::ff_exp, D);
        add_mat_all(pl + "ffn_down_shexp.weight", pm + "shared_experts.w2.weight", D, TinyDims::ff_exp);

        std::vector<char> up_ggml_all, dn_ggml_all;
        for (int e = 0; e < TinyDims::n_expert; ++e) {
            const auto w1 = rng.vec(size_t(TinyDims::ff_exp) * size_t(TinyDims::latent), 0.2f);
            const auto w2 = rng.vec(size_t(TinyDims::latent) * size_t(TinyDims::ff_exp), 0.2f);
            const auto q1 = quantize_mxfp4_both(w1, TinyDims::ff_exp, TinyDims::latent);
            const auto q2 = quantize_mxfp4_both(w2, TinyDims::latent, TinyDims::ff_exp);
            up_ggml_all.insert(up_ggml_all.end(), q1.ggml_bytes.begin(), q1.ggml_bytes.end());
            dn_ggml_all.insert(dn_ggml_all.end(), q2.ggml_bytes.begin(), q2.ggml_bytes.end());

            const std::string ep = pm + "experts." + std::to_string(e) + ".";
            sf.add(ep + "w1.weight", "U8", {TinyDims::ff_exp, TinyDims::latent / 2},
                   std::vector<char>(q1.hf_packed.begin(), q1.hf_packed.end()));
            sf.add(ep + "w1.weight_scale", "U8", {TinyDims::ff_exp, TinyDims::latent / 32},
                   std::vector<char>(q1.hf_scales.begin(), q1.hf_scales.end()));
            sf.add(ep + "w2.weight", "U8", {TinyDims::latent, TinyDims::ff_exp / 2},
                   std::vector<char>(q2.hf_packed.begin(), q2.hf_packed.end()));
            sf.add(ep + "w2.weight_scale", "U8", {TinyDims::latent, TinyDims::ff_exp / 32},
                   std::vector<char>(q2.hf_scales.begin(), q2.hf_scales.end()));
        }
        gl.add_tensor(pl + "ffn_up_exps.weight", GGML_MXFP4, {TinyDims::latent, TinyDims::ff_exp, TinyDims::n_expert}, up_ggml_all);
        gl.add_tensor(pl + "ffn_down_exps.weight", GGML_MXFP4, {TinyDims::ff_exp, TinyDims::latent, TinyDims::n_expert}, dn_ggml_all);
        gm.add_tensor(pm + "experts.w1.weight", GGML_MXFP4, {TinyDims::latent, TinyDims::ff_exp, TinyDims::n_expert}, up_ggml_all);
        gm.add_tensor(pm + "experts.w2.weight", GGML_MXFP4, {TinyDims::ff_exp, TinyDims::latent, TinyDims::n_expert}, dn_ggml_all);
    }

    const auto p_llama = root / "tiny_llama.gguf";
    const auto p_maya = root / "tiny_maya.gguf";
    gl.write(p_llama);
    gm.write(p_maya);
    sf.write(hf_dir / "consolidated.safetensors");

    // Write Mistral params.json
    {
        std::ofstream pf(hf_dir / "params.json");
        CHECK(pf.good());
        pf << R"({
            "dim": 64,
            "n_layers": 6,
            "head_dim": 32,
            "hidden_dim": 64,
            "n_heads": 4,
            "n_kv_heads": 1,
            "norm_eps": 1e-5,
            "vocab_size": 64,
            "max_position_embeddings": 128,
            "rope_theta": 10000.0,
            "hybrid_layer_pattern": "M-M*EM",
            "squared_relu_tanh_clamp_scale": 16.0,
            "dsa": {"n_heads": 2, "head_dim": 16, "topk": 4, "norm_eps": 1e-6},
            "moe": {
                "num_experts": 6, "num_experts_per_tok": 2, "num_shared_experts": 1,
                "expert_hidden_dim": 64, "expert_latent_dim": 64, "routed_scale": 3.16,
                "renorm_strategy": "NORMALIZED_SIGMOID", "router_bias_space": "score"
            },
            "gdp": {
                "n_qk_heads": 4, "n_v_heads": 4, "qk_head_dim": 16, "v_head_dim": 8,
                "conv_kernel_size": 4, "num_householder": 3, "decay": {"lower_bound": null}
            },
            "residual": {
                "wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}
            })";
        if (with_mtp) {
            pf << R"(,
            "mtp": {"n_layers": 1, "depth": 3}
        })";
        } else {
            pf << R"(
        })";
        }
    }
    return {p_llama, p_maya, hf_dir};
}

double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
    }
    return m;
}

double cosine_sim(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

void test_plan_math(const GgufFile & g, const NemoChonkConfig & cfg) {
    const auto plan = nemochonk_plan_vram(g, cfg, 64);
    CHECK(plan.non_expert_bytes > 0);
    CHECK(plan.routed_expert_bytes > 0);
    CHECK(plan.max_expert_slot_bytes > 0);
    CHECK(plan.kv_total_bytes > 0);
    CHECK(plan.gdp_state_bytes > 0);
    const auto costs = nemochonk_split_costs(plan, uint64_t(4) << 30);
    CHECK(costs.size() == size_t(cfg.n_layer));
    for (uint64_t c : costs) CHECK(c > 0);
    // 2x3090 realistic slot budgeting math check via production expert_layer_slots():
    // 14 MoE layers/GPU, 512 experts, 3.45 MB/slot, 16 GiB expert VRAM -> ~355 slots/layer.
    const std::vector<size_t> slot_bytes(14, size_t(3450000));
    const std::vector<double> spread(14, 0.0);
    const auto eplan = expert_layer_slots(size_t(16) << 30, slot_bytes, spread, 10, 512);
    CHECK(eplan.slots.size() == 14u);
    CHECK(eplan.slots[0] >= 340 && eplan.slots[0] <= 370);
}

void test_config_bounds_rejection(const GgufFile & base) {
    auto expect_throw = [](const GgufFile & bad) {
        bool threw = false;
        try { (void)nemochonk_parse_config(bad); } catch (const std::exception &) { threw = true; }
        CHECK(threw);
    };
    {
        GgufFile bad = base;
        bad.kv["nemochonk.attention.key_length"].num = 640;  // > 512 kernel register limit
        expect_throw(bad);
    }
    {
        GgufFile bad = base;
        bad.kv["nemochonk.expert_used_count"].num = 65;  // > 64 kernel smem limit
        expect_throw(bad);
    }
    {
        GgufFile bad = base;
        bad.kv["nemochonk.expert_feed_forward_length"].arr = {0.0, 0.0, 128.0, 256.0};  // heterogeneous ff_exp
        expect_throw(bad);
    }
    {
        GgufFile bad = base;
        bad.kv["nemochonk.feed_forward_length"].arr = {128.0, 0.0, 128.0, 0.0};  // dense + MoE on layer 2
        expect_throw(bad);
    }
    {
        GgufFile bad = base;
        bad.kv["nemochonk.attention.head_count_kv"].arr = {0.0, 2.0, 0.0, 1.0};  // non-MQA (>1 KV head)
        expect_throw(bad);
    }
    {
        GgufFile bad = base;
        bad.kv["nemochonk.ssm.state_size"].num = 8192;  // exceeds generic GDP 48 KiB smem limit
        bad.kv["nemochonk.ssm.inner_size"].num = 16384;
        expect_throw(bad);
    }
    {
        // 4D routed expert stack must be rejected by exact_rank validation.
        GgufFile bad = base;
        bad.tensors["blk.2.ffn_up_exps.weight"].ne.push_back(1);
        bool threw = false;
        try {
            const NemoChonkConfig cfg = nemochonk_parse_config(bad);
            nemochonk_validate_schema(bad, cfg);
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw);
    }
    {
        // Non-block-aligned quantized tensor row (Q8_0 requires ne[0] % 32 == 0) must be rejected.
        GgufFile bad = base;
        bad.tensors["blk.0.attn_q.weight"].type = GGML_Q8_0;
        bad.tensors["blk.0.attn_q.weight"].ne[0] = 30;
        bool threw = false;
        try {
            const NemoChonkConfig cfg = nemochonk_parse_config(bad);
            nemochonk_validate_schema(bad, cfg);
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw);
    }

    // Exact GDP shared-memory boundary: dk = dv = 4096 -> (dk + 2*dv + 4) * 4 = 49168 > 49152 must be rejected.
    {
        GgufFile bad = base;
        bad.kv["nemochonk.ssm.state_size"].num = 4096;
        bad.kv["nemochonk.ssm.inner_size"].num = 4096 * double(TinyDims::gdp_h);
        bool threw = false;
        try {
            const NemoChonkConfig cfg = nemochonk_parse_config(bad);
            nemochonk_validate_schema(bad, cfg);
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw);
    }
}

void test_truncated_hf_tensors_rejected(const std::filesystem::path & hf_src, const std::filesystem::path & root_dir) {
    auto test_one = [&](const char * tag, const char * needle) {
        const auto bad_dir = root_dir / (std::string("hf_trunc_") + tag);
        std::filesystem::remove_all(bad_dir);
        std::filesystem::copy(hf_src, bad_dir, std::filesystem::copy_options::recursive);
        const auto sf_path = bad_dir / "consolidated.safetensors";
        std::ifstream in(sf_path, std::ios::binary);
        CHECK(in.good());
        uint64_t hlen = 0;
        in.read(reinterpret_cast<char *>(&hlen), 8);
        CHECK(in.good() && hlen > 0);
        std::string hdr(static_cast<size_t>(hlen), '\0');
        in.read(hdr.data(), std::streamsize(hlen));
        std::vector<char> body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        in.close();
        const size_t key_pos = hdr.find(needle);
        CHECK(key_pos != std::string::npos);
        const size_t off_pos = hdr.find("\"data_offsets\":[", key_pos);
        CHECK(off_pos != std::string::npos);
        const size_t comma = hdr.find(',', off_pos);
        const size_t rbr = hdr.find(']', comma);
        CHECK(comma != std::string::npos && rbr != std::string::npos);
        const uint64_t end_off = std::stoull(hdr.substr(comma + 1, rbr - comma - 1));
        CHECK(end_off > 1);
        hdr.replace(comma + 1, rbr - comma - 1, std::to_string(end_off - 1));
        const uint64_t new_hlen = uint64_t(hdr.size());
        std::ofstream out(sf_path, std::ios::binary | std::ios::trunc);
        CHECK(out.good());
        out.write(reinterpret_cast<const char *>(&new_hlen), 8);
        out.write(hdr.data(), std::streamsize(hdr.size()));
        out.write(body.data(), std::streamsize(body.size()));
        out.close();

        bool threw = false;
        try {
            const GgufFile g = gguf_open(bad_dir.string());
            const NemoChonkConfig cfg = nemochonk_parse_config(g);
            nemochonk_validate_schema(g, cfg);
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw);
    };
    test_one("mxfp4", "experts.0.w1.weight\"");
    test_one("dense", "layers.0.attention.wq.weight\"");
    test_one("norm", "\"norm.weight\"");
    test_one("embed", "\"tok_embeddings.weight\"");

    // Tekken.json omitting default_num_special_tokens on vocab=64 (< 1000) must throw (not wrap uint64_t).
    {
        const auto bad_dir = root_dir / "hf_bad_tekken";
        std::filesystem::remove_all(bad_dir);
        std::filesystem::copy(hf_src, bad_dir, std::filesystem::copy_options::recursive);
        std::ofstream tj(bad_dir / "tekken.json", std::ios::trunc);
        tj << R"({"config":{"pattern":"[a-z]+"},"special_tokens":[],"vocab":[{"rank":0,"token_bytes":"YQ=="}]})";
        tj.close();
        bool threw = false;
        try {
            (void)gguf_open(bad_dir.string());
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw);
    }

    // Zero-dimension HF tensor [0, hidden] must throw (not divide by zero in hf_tensor_values).
    {
        const auto bad_dir = root_dir / "hf_zero_dim";
        std::filesystem::remove_all(bad_dir);
        std::filesystem::copy(hf_src, bad_dir, std::filesystem::copy_options::recursive);
        const auto sf_path = bad_dir / "consolidated.safetensors";
        std::ifstream in(sf_path, std::ios::binary);
        uint64_t hlen = 0;
        in.read(reinterpret_cast<char *>(&hlen), 8);
        std::string hdr(static_cast<size_t>(hlen), '\0');
        in.read(hdr.data(), std::streamsize(hlen));
        std::vector<char> body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        in.close();
        const size_t kp = hdr.find("layers.0.attention.wk.weight\"");
        CHECK(kp != std::string::npos);
        const size_t sp = hdr.find("\"shape\":[", kp);
        const size_t sr = hdr.find(']', sp);
        const size_t op = hdr.find("\"data_offsets\":[", kp);
        const size_t or_ = hdr.find(']', op);
        CHECK(sp != std::string::npos && sr != std::string::npos && op != std::string::npos && or_ != std::string::npos);
        // Replace data_offsets first (after shape) so sp/sr stay valid
        hdr.replace(op + 16, or_ - (op + 16), "0,0");
        hdr.replace(sp + 9, sr - (sp + 9), "0,64");
        const uint64_t nh = uint64_t(hdr.size());
        std::ofstream out(sf_path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char *>(&nh), 8);
        out.write(hdr.data(), std::streamsize(hdr.size()));
        out.write(body.data(), std::streamsize(body.size()));
        out.close();
        bool threw = false;
        try {
            const GgufFile g = gguf_open(bad_dir.string());
            const auto & t = g.tensors.at("blk.0.attn_k.weight");
            (void)g.read(t);
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw);
    }

    // Oversized MXFP8 weight payload with valid scale length must throw (no OOB scale read).
    {
        const auto bad_dir = root_dir / "hf_bad_mxfp8";
        std::filesystem::remove_all(bad_dir);
        std::filesystem::copy(hf_src, bad_dir, std::filesystem::copy_options::recursive);
        const auto sf_path = bad_dir / "consolidated.safetensors";
        std::ifstream in(sf_path, std::ios::binary);
        uint64_t hlen = 0;
        in.read(reinterpret_cast<char *>(&hlen), 8);
        std::string hdr(static_cast<size_t>(hlen), '\0');
        in.read(hdr.data(), std::streamsize(hlen));
        std::vector<char> body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        in.close();
        const size_t kp = hdr.find("\"layers.0.attention.wq.weight\"");
        CHECK(kp != std::string::npos);
        const size_t close_obj = hdr.find('}', kp);
        CHECK(close_obj != std::string::npos);
        const size_t base_off = body.size();
        body.resize(base_off + 4097 + 128, 0);
        const std::string repl =
            "\"layers.0.attention.wq.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[64,64],\"data_offsets\":[" +
            std::to_string(base_off) + "," + std::to_string(base_off + 4097) + "]},"
            "\"layers.0.attention.wq.weight_scale_inv\":{\"dtype\":\"U8\",\"shape\":[64,2],\"data_offsets\":[" +
            std::to_string(base_off + 4097) + "," + std::to_string(base_off + 4097 + 128) + "]}";
        hdr.replace(kp, close_obj - kp + 1, repl);
        const uint64_t nh = uint64_t(hdr.size());
        std::ofstream out(sf_path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char *>(&nh), 8);
        out.write(hdr.data(), std::streamsize(hdr.size()));
        out.write(body.data(), std::streamsize(body.size()));
        out.close();
        bool threw = false;
        try {
            const GgufFile g = gguf_open(bad_dir.string());
            (void)g.read(g.tensors.at("blk.0.attn_q.weight"));
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw);
    }

    // Path traversal in consolidated.safetensors.index.json must throw.
    {
        const auto bad_dir = root_dir / "hf_path_traversal";
        std::filesystem::remove_all(bad_dir);
        std::filesystem::copy(hf_src, bad_dir, std::filesystem::copy_options::recursive);
        std::ofstream idx(bad_dir / "consolidated.safetensors.index.json", std::ios::trunc);
        idx << R"({"weight_map":{"tok_embeddings.weight":"../escape.safetensors"}})";
        idx.close();
        bool threw = false;
        try { (void)gguf_open(bad_dir.string()); } catch (const std::exception &) { threw = true; }
        CHECK(threw);
    }

    // Malformed config.json beside valid params.json must match between hf_folder_arch() and gguf_open().
    {
        const auto fb_dir = root_dir / "hf_bad_cfg_fallback";
        std::filesystem::remove_all(fb_dir);
        std::filesystem::copy(hf_src, fb_dir, std::filesystem::copy_options::recursive);
        std::ofstream bad_cfg(fb_dir / "config.json", std::ios::trunc);
        bad_cfg << "{not valid json";
        bad_cfg.close();
        CHECK(hf_folder_arch(fb_dir.string()) == "nemochonk");
        const GgufFile g_fb = gguf_open(fb_dir.string());
        CHECK(g_fb.str("general.architecture") == "nemochonk");
    }

    // MXFP8 with invalid scale dtype (BF16) must throw.
    {
        const auto bad_dir = root_dir / "hf_bad_mxfp8_scale_dtype";
        std::filesystem::remove_all(bad_dir);
        std::filesystem::copy(hf_src, bad_dir, std::filesystem::copy_options::recursive);
        const auto sf_path = bad_dir / "consolidated.safetensors";
        std::ifstream in(sf_path, std::ios::binary);
        uint64_t hlen = 0;
        in.read(reinterpret_cast<char *>(&hlen), 8);
        std::string hdr(static_cast<size_t>(hlen), '\0');
        in.read(hdr.data(), std::streamsize(hlen));
        std::vector<char> body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        in.close();
        const size_t kp = hdr.find("\"layers.0.attention.wq.weight\"");
        const size_t close_obj = hdr.find('}', kp);
        CHECK(kp != std::string::npos && close_obj != std::string::npos);
        const size_t base_off = body.size();
        body.resize(base_off + 4096 + 256, 0);
        const std::string repl =
            "\"layers.0.attention.wq.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[64,64],\"data_offsets\":[" +
            std::to_string(base_off) + "," + std::to_string(base_off + 4096) + "]},"
            "\"layers.0.attention.wq.weight_scale_inv\":{\"dtype\":\"BF16\",\"shape\":[64,2],\"data_offsets\":[" +
            std::to_string(base_off + 4096) + "," + std::to_string(base_off + 4096 + 256) + "]}";
        hdr.replace(kp, close_obj - kp + 1, repl);
        const uint64_t nh = uint64_t(hdr.size());
        std::ofstream out(sf_path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char *>(&nh), 8);
        out.write(hdr.data(), std::streamsize(hdr.size()));
        out.write(body.data(), std::streamsize(body.size()));
        out.close();
        bool threw = false;
        try { (void)gguf_open(bad_dir.string()); } catch (const std::exception &) { threw = true; }
        CHECK(threw);
    }

    // Tekken.json duplicate special token rank must throw.
    {
        const auto bad_dir = root_dir / "hf_dup_tekken";
        std::filesystem::remove_all(bad_dir);
        std::filesystem::copy(hf_src, bad_dir, std::filesystem::copy_options::recursive);
        std::ofstream tj(bad_dir / "tekken.json", std::ios::trunc);
        tj << R"({"config":{"default_num_special_tokens":4,"pattern":"[a-z]+"},"special_tokens":[{"rank":1,"token_str":"<s>","is_control":true},{"rank":1,"token_str":"</s>","is_control":true}],"vocab":[]})";
        tj.close();
        bool threw = false;
        try { (void)gguf_open(bad_dir.string()); } catch (const std::exception &) { threw = true; }
        CHECK(threw);
    }
}

void test_narrow_mxfp8_parity(const GgufFile & base, const std::vector<int32_t> & ids) {
    // 64-col GGML_MXFP8 has row stride 66 bytes (not 4-byte aligned for odd rows):
    // verifies both host dequantize_host_rows() (token_embd + CPU ref) and CUDA BF16 conversion fallback.
    auto make_mxfp8_mat = [](int rows, int cols, uint8_t seed) {
        const size_t row_b = size_t(cols) + size_t(cols / 32);
        std::vector<char> raw(size_t(rows) * row_b, 0);
        for (int r = 0; r < rows; ++r) {
            char * dst = raw.data() + size_t(r) * row_b;
            for (int c = 0; c < cols; ++c) {
                const uint8_t v = uint8_t(((r * 7 + c * 3 + seed) % 7) + 1);
                dst[c] = char((v & 1u ? 0x38u : 0xB8u) | (v & 7u));
            }
            for (int b = 0; b < cols / 32; ++b) dst[cols + b] = char(125);  // 2^-2 scale
        }
        return raw;
    };
    GgufFile g8 = base;
    for (const char * tname : {"token_embd.weight", "blk.0.attn_q.weight"}) {
        auto & t = g8.tensors.at(tname);
        const int cols = int(t.ne[0]), rows = int(t.ne[1]);
        CHECK(cols == 64 && rows > 1);
        auto raw = make_mxfp8_mat(rows, cols, tname[0] == 't' ? 1 : 5);
        t.type = GGML_MXFP8;
        t.bytes = uint64_t(raw.size());
        t.offset = 0;
        t.file.clear();
        t.gather = nullptr;
        t.make = [raw = std::move(raw)]() { return raw; };
    }
    const NemoChonkConfig cfg8 = nemochonk_parse_config(g8);
    nemochonk_validate_schema(g8, cfg8);
    NemoChonkCpuRef ref8(g8, cfg8);
    const auto cpu_logits = ref8.forward_sequence(ids);
    CHECK(cpu_logits.size() == ids.size() * size_t(cfg8.vocab));
    for (float v : cpu_logits) CHECK(std::isfinite(v));
#ifdef NEMOCHONK_TEST_CUDA
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0) {
        auto eng8 = make_nemochonk_engine(g8, cfg8, 64, {0, uint32_t(cfg8.n_layer)}, {},
                                          size_t(8) << 20, size_t(64) << 20);
        const size_t V = size_t(cfg8.vocab);
        std::vector<float> gpu_logits(ids.size() * V);
        for (size_t t = 0; t < ids.size(); ++t) {
            (void)eng8->step(uint32_t(ids[t]), uint32_t(t), /*sample=*/true, nullptr);
            CHECK(cudaMemcpy(gpu_logits.data() + t * V, eng8->logits(), V * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        }
        const double diff = max_abs_diff(cpu_logits, gpu_logits);
        std::fprintf(stderr, "nemochonk-parity [narrow-mxfp8-64col] max_abs=%.6f\n", diff);
        CHECK(diff < 2e-2);
    }
#endif
}

void test_zero_shared_experts(const GgufFile & base, const std::vector<int32_t> & ids) {
    GgufFile g0 = base;
    g0.kv["nemochonk.expert_shared_count"].num = 0;
    for (auto it = g0.tensors.begin(); it != g0.tensors.end(); ) {
        if (it->first.find("_shexp.") != std::string::npos) it = g0.tensors.erase(it);
        else ++it;
    }
    const NemoChonkConfig cfg0 = nemochonk_parse_config(g0);
    CHECK(cfg0.n_expert_shared == 0);
    nemochonk_validate_schema(g0, cfg0);
    NemoChonkCpuRef ref0(g0, cfg0);
    const auto logits0 = ref0.forward_sequence(ids);
    CHECK(logits0.size() == ids.size() * size_t(cfg0.vocab));
    for (float v : logits0) CHECK(std::isfinite(v));
}

#ifdef NEMOCHONK_TEST_CUDA
void test_cuda_parity_for(const std::string & label, const std::filesystem::path & path,
                          const std::vector<int32_t> & ids, const std::vector<float> & ref_logits) {
    const GgufFile g = gguf_open(path.string());
    const NemoChonkConfig cfg = nemochonk_parse_config(g);
    nemochonk_validate_schema(g, cfg);
    auto eng = make_nemochonk_engine(g, cfg, 64, {0, uint32_t(cfg.n_layer)}, {}, /*expert_budget=*/size_t(8) << 20,
                                     /*keep_free=*/size_t(64) << 20);

    // 1. Incremental single-token step() vs CPU reference (both logit tolerance AND exact argmax token match)
    const size_t V = size_t(cfg.vocab);
    std::vector<float> gpu_step_logits(ids.size() * V);
    for (size_t t = 0; t < ids.size(); ++t) {
        const uint32_t gpu_tok = eng->step(uint32_t(ids[t]), uint32_t(t), /*sample=*/true, nullptr);
        const auto ref_row = ref_logits.begin() + ptrdiff_t(t * V);
        const uint32_t cpu_tok = uint32_t(std::max_element(ref_row, ref_row + ptrdiff_t(V)) - ref_row);
        CHECK(gpu_tok == cpu_tok);
        CHECK(cudaMemcpy(gpu_step_logits.data() + t * V, eng->logits(), V * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    }
    const double diff_step = max_abs_diff(ref_logits, gpu_step_logits);
    const double cos_step = cosine_sim(ref_logits, gpu_step_logits);
    std::fprintf(stderr, "nemochonk-parity [%s] step: max_abs=%.6f cos=%.7f\n", label.c_str(), diff_step, cos_step);
    CHECK(diff_step < 2e-2);
    CHECK(cos_step > 0.9999);

    // 2. Chunked prefill_state() + final step() == incremental step()
    std::vector<uint32_t> u_ids(ids.begin(), ids.end());
    const std::vector<uint32_t> prefix(u_ids.begin(), u_ids.end() - 1);
    CHECK(eng->prefill_state(prefix, 0));
    (void)eng->step(u_ids.back(), uint32_t(prefix.size()), /*sample=*/true, nullptr);
    std::vector<float> pf_last(V);
    CHECK(cudaMemcpy(pf_last.data(), eng->logits(), V * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    const std::vector<float> step_last(gpu_step_logits.end() - ptrdiff_t(V), gpu_step_logits.end());
    const double diff_pf = max_abs_diff(step_last, pf_last);
    std::fprintf(stderr, "nemochonk-parity [%s] prefill vs step: max_abs=%.6f\n", label.c_str(), diff_pf);
    CHECK(diff_pf < 1e-2);

    // 2b. Longer chunked prefill (12 tokens > kNemoChonkVerifyMax = 8) exercises grouped mxfp4_expert_gemm!
    {
        const std::vector<uint32_t> long_ids = {3, 17, 5, 42, 9, 31, 12, 4, 22, 8, 19, 11};
        std::vector<float> step12_last(V);
        for (size_t t = 0; t < long_ids.size(); ++t) {
            (void)eng->step(long_ids[t], uint32_t(t), /*sample=*/(t + 1 == long_ids.size()), nullptr);
        }
        CHECK(cudaMemcpy(step12_last.data(), eng->logits(), V * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);

        const std::vector<uint32_t> pfx11(long_ids.begin(), long_ids.end() - 1);
        CHECK(eng->prefill_state(pfx11, 0));
        (void)eng->step(long_ids.back(), uint32_t(pfx11.size()), /*sample=*/true, nullptr);
        std::vector<float> pf12_last(V);
        CHECK(cudaMemcpy(pf12_last.data(), eng->logits(), V * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        const double diff_pf12 = max_abs_diff(step12_last, pf12_last);
        std::fprintf(stderr, "nemochonk-parity [%s] 12-tok prefill GEMM vs step: max_abs=%.6f\n", label.c_str(), diff_pf12);
        CHECK(diff_pf12 < 2e-2);
    }

    // 3. Verify(4) + Commit(2) GDP rollback exactness:
    //    Run 2 steps (pos 0, 1), then verify 4 tokens (pos 2, 3, 4, 5), commit only k=2 (pos 2, 3),
    //    then step(ids[4], pos=4) -> MUST match single-token step at pos 4!
    (void)eng->step(u_ids[0], 0, false, nullptr);
    (void)eng->step(u_ids[1], 1, false, nullptr);
    const uint32_t ver_toks[4] = {u_ids[2], u_ids[3], u_ids[4], u_ids[5]};
    uint32_t ver_next[4] = {};
    eng->verify(ver_toks, 4, 2, ver_next);
    eng->commit(2);  // rollback pos 4 & 5, replay GDP state cleanly to end of pos 3!
    (void)eng->step(u_ids[4], 4, /*sample=*/true, nullptr);
    std::vector<float> post_rb(V);
    CHECK(cudaMemcpy(post_rb.data(), eng->logits(), V * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    const std::vector<float> expected_pos4(gpu_step_logits.begin() + ptrdiff_t(4 * V),
                                           gpu_step_logits.begin() + ptrdiff_t(5 * V));
    const double diff_rb = max_abs_diff(expected_pos4, post_rb);
    std::fprintf(stderr, "nemochonk-parity [%s] verify+commit(2) GDP rollback: max_abs=%.6f\n", label.c_str(), diff_rb);
    CHECK(diff_rb < 1e-3);
    eng.reset();

    // 4. Partial-VRAM MixedExpertCache eviction test (force slots = 3 < 6 experts) -> MUST match full bank!
    {
        const auto plan = nemochonk_plan_vram(g, cfg, 64);
        const size_t tight_budget = plan.max_expert_slot_bytes * 3u;
        auto eng_evict = make_nemochonk_engine(g, cfg, 64, {0, uint32_t(cfg.n_layer)}, {},
                                               /*expert_budget=*/tight_budget, /*keep_free=*/size_t(64) << 20);
        const int cap = nemochonk_bank_capacity(*eng_evict, 2);
        CHECK(cap >= cfg.n_expert_used && cap < cfg.n_expert);
        std::vector<float> evict_logits(ids.size() * V);
        for (size_t t = 0; t < ids.size(); ++t) {
            (void)eng_evict->step(uint32_t(ids[t]), uint32_t(t), /*sample=*/true, nullptr);
            CHECK(cudaMemcpy(evict_logits.data() + t * V, eng_evict->logits(), V * sizeof(float),
                             cudaMemcpyDeviceToHost) == cudaSuccess);
        }
        const double diff_evict = max_abs_diff(gpu_step_logits, evict_logits);
        std::fprintf(stderr, "nemochonk-parity [%s] partial-bank (%d/%d slots) eviction: max_abs=%.6f\n",
                     label.c_str(), cap, cfg.n_expert, diff_evict);
        CHECK(diff_evict < 1e-5);
    }

    // 5. End-to-end tqllm::Model dispatch + spec_begin/first_logits/spec_advance/spec_finish (all 3 formats!)
    {
        std::vector<float> fl_1gpu;
        std::vector<uint32_t> gen_1gpu;
        {
            EngineOptions opt;
            opt.fit = false;
            opt.fit_target_mb = 64;
            Model model(path.string(), "", 64, 1, opt);
            model.set_ignore_eos(true);
            model.spec_begin(u_ids, 6, 0);
            CHECK(model.first_logits(fl_1gpu) && fl_1gpu.size() == V);
            const double diff_fl = max_abs_diff(step_last, fl_1gpu);
            CHECK(diff_fl < 1e-4);
            while (model.spec_advance()) {}
            uint64_t st_1gpu[5] = {};
            gen_1gpu = model.spec_finish(st_1gpu);
            CHECK(gen_1gpu.size() == 6);

            // 5b. Seeded penalized speculative verify parity (drafts=4 vs drafts=-1) on BOTH GPU Gumbel and CPU sampler paths:
            //     Construct a 259-token prompt containing [9, 31, 12, t] for every t in 0..vocab-1 followed by [9, 31, 12],
            //     mathematically guaranteeing SuffixCopy proposes 4 drafts (st[1] > 0) on the very first spec_advance()!
            {
                Model model_spec(path.string(), "", 320, 1, opt);
                model_spec.set_ignore_eos(true);
                std::vector<uint32_t> primed;
                primed.reserve(size_t(cfg.vocab) * 4u + 3u);
                for (uint32_t tok = 0; tok < uint32_t(cfg.vocab); ++tok) {
                    primed.push_back(9);
                    primed.push_back(31);
                    primed.push_back(12);
                    primed.push_back(tok);
                }
                primed.push_back(9);
                primed.push_back(31);
                primed.push_back(12);

                auto check_spec_parity = [&](float top_p, int top_k) {
                    model_spec.set_sampling(0.8f, top_p, top_k, 12345ull, 0.5f);
                    model_spec.set_penalties(1.25f, 0.4f);
                    model_spec.spec_begin(primed, 8, -1);
                    while (model_spec.spec_advance()) {}
                    const auto gen_no_draft = model_spec.spec_finish(nullptr);

                    model_spec.set_sampling(0.8f, top_p, top_k, 12345ull, 0.5f);
                    model_spec.set_penalties(1.25f, 0.4f);
                    model_spec.spec_begin(primed, 8, 4);
                    while (model_spec.spec_advance()) {}
                    uint64_t st_draft[5] = {};
                    const auto gen_with_draft = model_spec.spec_finish(st_draft);
                    CHECK(st_draft[1] > 0);  // SuffixCopy MUST have proposed drafts and exercised forward_verify()!
                    CHECK(gen_no_draft == gen_with_draft);
                };
                check_spec_parity(1.0f, 0);    // GPU GumbelGpuSampler::sample_rows with penalties
                check_spec_parity(0.95f, 16);  // CPU sample_reference with penalties
            }
        }

        // 6. 2-GPU --split layer parity over real NCCL / TpComm when 2+ GPUs are present!
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev >= 2) {
            const int port = 25500 + int(os::process_id() % 3000) + (label == "maya-gguf" ? 1 : label == "native-hf" ? 2 : 0);
            auto open_split = [&](int rank) {
                EngineOptions sopt;
                sopt.split_layers = true;
                sopt.tp_world = 2;
                sopt.tp_rank = rank;
                sopt.tp_peer = "127.0.0.1";
                sopt.tp_port = port;
                sopt.fit = false;
                sopt.fit_target_mb = 64;
                CHECK(cudaSetDevice(rank) == cudaSuccess);
                return std::make_unique<Model>(path.string(), "", 64, 1, sopt);
            };
            auto peer = std::async(std::launch::async, [&] {
                auto m1 = open_split(1);
                m1->follow();
            });
            {
                auto m0 = open_split(0);
                m0->set_ignore_eos(true);
                m0->spec_begin(u_ids, 6, 0);
                std::vector<float> fl_2gpu;
                CHECK(m0->first_logits(fl_2gpu) && fl_2gpu.size() == V);
                const double diff_2gpu = max_abs_diff(fl_1gpu, fl_2gpu);
                while (m0->spec_advance()) {}
                const auto gen_2gpu = m0->spec_finish(nullptr);
                std::fprintf(stderr, "nemochonk-parity [%s] 2-GPU --split layer: logits max_abs=%.6f tokens=%s\n",
                             label.c_str(), diff_2gpu, (gen_2gpu == gen_1gpu) ? "EXACT" : "MISMATCH");
                CHECK(diff_2gpu < 1e-4);
                CHECK(gen_2gpu == gen_1gpu);
            }
            peer.get();

            // 6b. Rank-0 first_token_hook exception during 2-GPU generate_spec must tear down peer cleanly (no deadlock).
            if (label == "llama.cpp-gguf") {
                const int port2 = port + 100;
                auto open_split2 = [&](int rank) {
                    EngineOptions sopt;
                    sopt.split_layers = true;
                    sopt.tp_world = 2;
                    sopt.tp_rank = rank;
                    sopt.tp_peer = "127.0.0.1";
                    sopt.tp_port = port2;
                    sopt.fit = false;
                    sopt.fit_target_mb = 64;
                    CHECK(cudaSetDevice(rank) == cudaSuccess);
                    return std::make_unique<Model>(path.string(), "", 64, 1, sopt);
                };
                auto peer2 = std::async(std::launch::async, [&] {
                    try {
                        auto m1 = open_split2(1);
                        m1->follow();
                    } catch (const std::exception &) {}
                });
                {
                    auto m0 = open_split2(0);
                    m0->set_ignore_eos(true);
                    m0->set_first_token_hook([] { throw std::runtime_error("injected rank0 hook error"); });
                    bool threw = false;
                    try {
                        (void)m0->generate_spec(u_ids, 4, 0, nullptr);
                    } catch (const std::exception &) {
                        threw = true;
                    }
                    CHECK(threw);
                    CHECK(!m0->available());
                }
                peer2.get();
            }
            CHECK(cudaSetDevice(0) == cudaSuccess);
        }
    }
}
#endif

#ifdef NEMOCHONK_TEST_CUDA
void test_cuda_mtp_parity(const std::string & label, const std::filesystem::path & path,
                          const std::vector<int32_t> & ids) {
    const GgufFile g = gguf_open(path.string());
    const NemoChonkConfig cfg = nemochonk_parse_config(g);
    CHECK(cfg.has_mtp);
    CHECK(cfg.mtp_depth == 3);
    nemochonk_validate_schema(g, cfg);
    const auto plan_no_mtp = nemochonk_plan_vram(g, cfg, 64, false);
    const auto plan_mtp = nemochonk_plan_vram(g, cfg, 64, true);
    CHECK(plan_mtp.non_expert_bytes > plan_no_mtp.non_expert_bytes);
    CHECK(plan_mtp.routed_expert_bytes > plan_no_mtp.routed_expert_bytes);

    std::vector<uint32_t> u_ids(ids.begin(), ids.end());
    EngineOptions opt_base;
    opt_base.fit = false;
    opt_base.fit_target_mb = 64;
    EngineOptions opt_mtp = opt_base;
    opt_mtp.native_mtp = true;

    std::vector<uint32_t> gen_ref;
    {
        Model m_ref(path.string(), "", 64, 1, opt_base);
        m_ref.set_ignore_eos(true);
        gen_ref = m_ref.generate_spec(u_ids, 10, -1, nullptr);
        CHECK(gen_ref.size() == 10);
    }

    // 1-GPU --mtp greedy parity (default depth 2 and explicit depth 3)
    {
        Model m_mtp(path.string(), "", 64, 1, opt_mtp);
        m_mtp.set_ignore_eos(true);
        uint64_t st0[5] = {};
        const auto gen_d0 = m_mtp.generate_spec(u_ids, 10, 0, st0);
        CHECK(st0[1] > 0);  // MTP must draft tokens
        CHECK(gen_d0 == gen_ref);

        uint64_t st3[5] = {};
        const auto gen_d3 = m_mtp.generate_spec(u_ids, 10, 3, st3);
        CHECK(st3[1] > 0);
        CHECK(gen_d3 == gen_ref);

        // Sampled parity (GPU Gumbel + CPU sampler with penalties)
        Model m_ref(path.string(), "", 64, 1, opt_base);
        m_ref.set_ignore_eos(true);
        for (auto [top_p, top_k] : {std::pair{1.0f, 0}, std::pair{0.95f, 16}}) {
            m_ref.set_sampling(0.75f, top_p, top_k, 7777ull, 0.3f);
            m_ref.set_penalties(1.15f, 0.25f);
            const auto s_ref = m_ref.generate_spec(u_ids, 10, -1, nullptr);

            m_mtp.set_sampling(0.75f, top_p, top_k, 7777ull, 0.3f);
            m_mtp.set_penalties(1.15f, 0.25f);
            uint64_t st_s[5] = {};
            const auto s_mtp = m_mtp.generate_spec(u_ids, 10, 2, st_s);
            CHECK(st_s[1] > 0);
            CHECK(s_mtp == s_ref);
        }

        // Edge cases: 1-token prompt, spec_abort + clean second turn, drafts=-1, limit=1, and ignore_eos=false
        m_ref.set_sampling(0.0f, 1.0f, 0, 0, 0.0f);
        m_ref.set_penalties(1.0f, 0.0f);
        m_mtp.set_sampling(0.0f, 1.0f, 0, 0, 0.0f);
        m_mtp.set_penalties(1.0f, 0.0f);

        const std::vector<uint32_t> one_tok = {3};
        const auto ref_1 = m_ref.generate_spec(one_tok, 6, -1, nullptr);
        CHECK(m_mtp.generate_spec(one_tok, 6, 2, nullptr) == ref_1);

        // spec_abort mid-generation followed by a clean second turn
        m_mtp.spec_begin(u_ids, 10, 2);
        CHECK(m_mtp.spec_advance());
        m_mtp.spec_abort(0);
        CHECK(m_mtp.generate_spec(u_ids, 10, 2, nullptr) == gen_ref);

        // drafts = -1 (no MTP prefill/drafting) and limit = 1 (rem_gen == 1)
        CHECK(m_mtp.generate_spec(u_ids, 6, -1, nullptr) == m_ref.generate_spec(u_ids, 6, -1, nullptr));
        CHECK(m_mtp.generate_spec(u_ids, 1, 2, nullptr) == m_ref.generate_spec(u_ids, 1, -1, nullptr));

        // ignore_eos = false parity
        m_ref.set_ignore_eos(false);
        m_mtp.set_ignore_eos(false);
        CHECK(m_mtp.generate_spec(u_ids, 10, 2, nullptr) == m_ref.generate_spec(u_ids, 10, -1, nullptr));
        m_ref.set_ignore_eos(true);
        m_mtp.set_ignore_eos(true);
    }

    // Multi-chunk prefill (> kNemoChonkChunk = 256) with --mtp on llama.cpp-gguf
    if (label == "llama.cpp-gguf") {
        std::vector<uint32_t> long_prompt(270);
        for (size_t i = 0; i < long_prompt.size(); ++i) long_prompt[i] = uint32_t(3 + (i % 50));
        Model m_ref_l(path.string(), "", 300, 1, opt_base);
        Model m_mtp_l(path.string(), "", 300, 1, opt_mtp);
        m_ref_l.set_ignore_eos(true);
        m_mtp_l.set_ignore_eos(true);
        const auto ref_l = m_ref_l.generate_spec(long_prompt, 8, -1, nullptr);
        uint64_t st_l[5] = {};
        const auto mtp_l = m_mtp_l.generate_spec(long_prompt, 8, 2, st_l);
        CHECK(st_l[1] > 0);
        CHECK(mtp_l == ref_l);
    }

    // 2-GPU --split layer --mtp parity over real NCCL
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev >= 2) {
        const int port = 26000 + int(os::process_id() % 3000) + (label == "maya-gguf" ? 1 : label == "native-hf" ? 2 : 0);
        auto open_split = [&](int rank) {
            EngineOptions sopt;
            sopt.split_layers = true;
            sopt.native_mtp = true;
            sopt.tp_world = 2;
            sopt.tp_rank = rank;
            sopt.tp_peer = "127.0.0.1";
            sopt.tp_port = port;
            sopt.fit = false;
            sopt.fit_target_mb = 64;
            CHECK(cudaSetDevice(rank) == cudaSuccess);
            return std::make_unique<Model>(path.string(), "", 64, 1, sopt);
        };
        auto peer = std::async(std::launch::async, [&] {
            auto m1 = open_split(1);
            m1->follow();
        });
        {
            auto m0 = open_split(0);
            m0->set_ignore_eos(true);
            uint64_t st2[5] = {};
            const auto gen_2gpu = m0->generate_spec(u_ids, 10, 2, st2);
            CHECK(st2[1] > 0);
            CHECK(gen_2gpu == gen_ref);
            std::fprintf(stderr, "nemochonk-parity [%s] 1-GPU & 2-GPU --mtp: EXACT (drafted=%llu accepted=%llu)\n",
                         label.c_str(), (unsigned long long)st2[1], (unsigned long long)st2[2]);
        }
        peer.get();
        CHECK(cudaSetDevice(0) == cudaSuccess);
    }
}

void test_cuda_prompt_images_parity(const std::filesystem::path & path) {
    const GgufFile g = gguf_open(path.string());
    const NemoChonkConfig cfg = nemochonk_parse_config(g);
    const size_t H = size_t(cfg.hidden);
    const size_t V = size_t(cfg.vocab);
    const uint32_t img_at = 2;
    const int img_n = 4;  // 4 image rows starting at pos 2
    const std::vector<uint32_t> prompt = {3, 17, 10, 10, 10, 10, 9, 31, 12};

    std::vector<float> h_img(size_t(img_n) * H);
    for (size_t i = 0; i < h_img.size(); ++i) {
        h_img[i] = 0.75f * std::sin(float(i) * 0.13f + 0.4f);
    }
    float * d_img = nullptr;
    CHECK(cudaSetDevice(0) == cudaSuccess);
    CHECK(cudaMalloc(&d_img, h_img.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMemcpy(d_img, h_img.data(), h_img.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    EngineOptions opt;
    opt.fit = false;
    opt.fit_target_mb = 64;
    opt.native_mtp = true;

    std::vector<float> fl_text, fl_img_1gpu;
    std::vector<uint32_t> gen_img_1gpu;
    {
        Model m(path.string(), "", 64, 1, opt);
        m.set_ignore_eos(true);
        m.spec_begin(prompt, 5, 2);
        CHECK(m.first_logits(fl_text) && fl_text.size() == V);

        // Validation: overlapping images must throw std::invalid_argument AND clear any prior pending_images.
        m.set_prompt_images({{img_at, img_n, 1, d_img, 42ull}});
        bool bad_threw = false;
        try {
            m.set_prompt_images({{2, 4, 1, d_img, 1}, {4, 2, 1, d_img, 2}});
        } catch (const std::invalid_argument &) {
            bad_threw = true;
        }
        CHECK(bad_threw);
        // Subsequent text-only prefill must match fl_text (no stale pending_images left armed).
        m.spec_begin(prompt, 5, 2);
        std::vector<float> fl_after_err;
        CHECK(m.first_logits(fl_after_err) && fl_after_err.size() == V);
        CHECK(max_abs_diff(fl_text, fl_after_err) < 1e-5);

        // Failed spec_begin with out-of-range image must also clear pending_images.
        m.set_prompt_images({{img_at, img_n, 1, d_img, 42ull}});
        bool empty_threw = false;
        try {
            m.spec_begin({}, 5, 2);
        } catch (const std::invalid_argument &) {
            empty_threw = true;
        }
        CHECK(empty_threw);
        m.spec_begin(prompt, 5, 2);
        CHECK(m.first_logits(fl_after_err) && max_abs_diff(fl_text, fl_after_err) < 1e-5);

        // Exercise lend_device_memory / return_device_memory / drain_idle round-trip.
        (void)m.lend_device_memory(size_t(1) << 20);
        m.return_device_memory();
        m.drain_idle();

        m.set_prompt_images({{img_at, img_n, 1, d_img, 42ull}});
        m.spec_begin(prompt, 5, 2);
        CHECK(m.first_logits(fl_img_1gpu) && fl_img_1gpu.size() == V);
        CHECK(max_abs_diff(fl_text, fl_img_1gpu) > 1e-2);  // image embeddings MUST alter logits
        while (m.spec_advance()) {}
        gen_img_1gpu = m.spec_finish(nullptr);
        CHECK(gen_img_1gpu.size() == 5);
    }

    // 2-GPU --split layer --mtp with prompt images (rank 0 relays mm_img to rank 1 via NCCL for MTP prefill!).
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev >= 2) {
        const int port = 27800 + int(os::process_id() % 2000);
        auto open_split = [&](int rank) {
            EngineOptions sopt;
            sopt.split_layers = true;
            sopt.tp_world = 2;
            sopt.tp_rank = rank;
            sopt.tp_peer = "127.0.0.1";
            sopt.tp_port = port;
            sopt.fit = false;
            sopt.fit_target_mb = 64;
            sopt.native_mtp = true;
            CHECK(cudaSetDevice(rank) == cudaSuccess);
            return std::make_unique<Model>(path.string(), "", 64, 1, sopt);
        };
        auto peer = std::async(std::launch::async, [&] {
            auto m1 = open_split(1);
            m1->follow();
        });
        {
            auto m0 = open_split(0);
            m0->set_ignore_eos(true);
            m0->set_prompt_images({{img_at, img_n, 1, d_img, 42ull}});
            m0->spec_begin(prompt, 5, 2);
            std::vector<float> fl_2gpu;
            CHECK(m0->first_logits(fl_2gpu) && fl_2gpu.size() == V);
            const double diff = max_abs_diff(fl_img_1gpu, fl_2gpu);
            while (m0->spec_advance()) {}
            const auto gen_2gpu = m0->spec_finish(nullptr);
            std::fprintf(stderr, "nemochonk-vision: 2-GPU --split layer --mtp prompt images max_abs=%.6f tokens=%s\n",
                         diff, (gen_2gpu == gen_img_1gpu) ? "EXACT" : "MISMATCH");
            CHECK(diff < 1e-4);
            CHECK(gen_2gpu == gen_img_1gpu);
        }
        peer.get();
        CHECK(cudaSetDevice(0) == cudaSuccess);
    }
    cudaFree(d_img);
}

void test_cuda_prefix_reuse_parity(const std::filesystem::path & hf_mtp_dir, const std::filesystem::path & work_dir) {
    // Copy the MTP HF fixture and add a minimal tekken.json with [INST]=3 and [/INST]=4 so sys/anchor snapshots activate.
    const auto dir = work_dir / "hf_prefix_reuse";
    std::filesystem::remove_all(dir);
    std::filesystem::copy(hf_mtp_dir, dir, std::filesystem::copy_options::recursive);
    {
        std::ofstream tj(dir / "tekken.json", std::ios::trunc);
        tj << R"({"config":{"default_num_special_tokens":16,"pattern":"[a-z]+"},"special_tokens":[)"
           << R"({"rank":0,"token_str":"<unk>","is_control":true},)"
           << R"({"rank":1,"token_str":"<s>","is_control":true},)"
           << R"({"rank":2,"token_str":"</s>","is_control":true},)"
           << R"({"rank":3,"token_str":"[INST]","is_control":true},)"
           << R"({"rank":4,"token_str":"[/INST]","is_control":true},)"
           << R"({"rank":10,"token_str":"[IMG]","is_control":true}],)"
           << R"("vocab":[)";
        for (int r = 0; r < 48; ++r) {
            if (r > 0) tj << ',';
            tj << R"({"rank":)" << r << R"(,"token_bytes":"YQ=="})";
        }
        tj << "]}";
    }

    const GgufFile g = gguf_open(dir.string());
    const NemoChonkConfig cfg = nemochonk_parse_config(g);
    const size_t H = size_t(cfg.hidden);
    const size_t V = size_t(cfg.vocab);
    const uint32_t kCtx = 360;

    // Build a realistic 4-turn Mistral-5 conversation:
    //   sys prefix: 260 tokens (pos 0..259, >= 256 so pc_sys triggers at pos 260 = [INST])
    //   Turn 1: sys + [INST](3) + user1(10t) + [/INST](4)  -> len 272 (pc_sys=260, pc_snap=272)
    std::vector<uint32_t> sys_prefix(260);
    sys_prefix[0] = 1;  // <s>
    for (size_t i = 1; i < sys_prefix.size(); ++i) sys_prefix[i] = uint32_t(16 + (i % 40));

    std::vector<uint32_t> p1 = sys_prefix;
    p1.push_back(3);  // [INST] at pos 260
    for (int i = 0; i < 10; ++i) p1.push_back(uint32_t(20 + i));
    p1.push_back(4);  // [/INST] at pos 271 -> anchor_pos = 272
    const uint32_t kSysPos = 260;
    const uint32_t kP1Len = uint32_t(p1.size());  // 272

    // Turn 2a (live reuse): p1 + reply1_committed + tool_results(8t)
    // Turn 2b (snap/anchor reuse - thinking stripped after [/INST]): p1 + alt_assistant(12t)
    std::vector<uint32_t> p_alt = p1;
    for (int i = 0; i < 12; ++i) p_alt.push_back(uint32_t(35 + (i % 15)));

    // Turn 3 (sys reuse - brand new conversation sharing the 260-token system+tools prefix):
    std::vector<uint32_t> p_new_conv = sys_prefix;
    p_new_conv.push_back(3);  // [INST]
    for (int i = 0; i < 9; ++i) p_new_conv.push_back(uint32_t(45 + i));
    p_new_conv.push_back(4);  // [/INST]

    // Compute exact cold references for p_alt and p_new_conv on a fresh engine.
    auto run_cold = [&](const std::vector<uint32_t> & prompt, int gen_n, std::vector<float> & fl,
                        const std::vector<Model::PromptImage> & imgs = {}) {
        EngineOptions opt;
        opt.fit = false;
        opt.fit_target_mb = 64;
        Model mc(dir.string(), "", kCtx, 1, opt);
        mc.set_ignore_eos(true);
        if (!imgs.empty()) mc.set_prompt_images(imgs);
        mc.spec_begin(prompt, uint32_t(gen_n), -1);
        CHECK(mc.first_logits(fl) && fl.size() == V);
        while (mc.spec_advance()) {}
        return mc.spec_finish(nullptr);
    };

    std::vector<float> fl_alt_ref, fl_new_ref;
    const auto gen_alt_ref = run_cold(p_alt, 6, fl_alt_ref);
    const auto gen_new_ref = run_cold(p_new_conv, 6, fl_new_ref);

    auto run_sequence = [&](bool use_mtp, bool use_2gpu) {
        auto run_body = [&](Model & m) {
            m.set_ignore_eos(true);
            const int drafts = use_mtp ? 2 : 4;

            // Turn 1: cold prefill + 6-token decode (populates pc_sys=260, pc_snap=272, pc_live > 272)
            CHECK(m.prefix_reuse(0, p1) == 0u);
            m.spec_begin(p1, 6, drafts);
            while (m.spec_advance()) {}
            const auto rep1 = m.spec_finish(nullptr);
            CHECK(rep1.size() == 6u);

            // Turn 2: extend with full Turn 1 generated reply + tool suffix -> MUST hit pc_live (> kP1Len)!
            // Note: last generated token may still be pending (not yet run through trunk), so pc_live is in
            // [kP1Len + 1, kP1Len + rep1.size() - 1] (at least kP1Len + 1 committed decode tokens).
            std::vector<uint32_t> p2 = p1;
            p2.insert(p2.end(), rep1.begin(), rep1.end());
            for (int i = 0; i < 6; ++i) p2.push_back(uint32_t(25 + i));
            const uint32_t r2 = m.prefix_reuse(0, p2);
            CHECK(r2 > kP1Len && r2 < p2.size());

            std::vector<float> fl_p2_ref;
            const auto gen_p2_ref = run_cold(p2, 6, fl_p2_ref);

            m.spec_begin(p2, 6, drafts);
            std::vector<float> fl_p2_cached;
            CHECK(m.first_logits(fl_p2_cached) && fl_p2_cached.size() == V);
            const double diff_live = max_abs_diff(fl_p2_ref, fl_p2_cached);
            const double cos_live = cosine_sim(fl_p2_ref, fl_p2_cached);
            while (m.spec_advance()) {}
            const auto gen_p2_cached = m.spec_finish(nullptr);
            if (!(diff_live < 0.05 && cos_live > 0.9999)) {
                std::fprintf(stderr, "live mismatch: diff=%.6f cos=%.7f\n", diff_live, cos_live);
            }
            CHECK(diff_live < 0.05 && cos_live > 0.9999);
            CHECK(gen_p2_cached == gen_p2_ref);

            // Turn 3: thinking stripped after [/INST] -> pc_snap moved to pc_anchor=272 during Turn 2!
            // Must reuse exact kP1Len=272 via pc_anchor!
            const uint32_t r3 = m.prefix_reuse(0, p_alt);
            CHECK(r3 == kP1Len);
            m.spec_begin(p_alt, 6, drafts);
            std::vector<float> fl_alt_cached;
            CHECK(m.first_logits(fl_alt_cached) && fl_alt_cached.size() == V);
            const double diff_anchor = max_abs_diff(fl_alt_ref, fl_alt_cached);
            const double cos_anchor = cosine_sim(fl_alt_ref, fl_alt_cached);
            while (m.spec_advance()) {}
            const auto gen_alt_cached = m.spec_finish(nullptr);
            if (!(diff_anchor < 0.05 && cos_anchor > 0.9999)) {
                std::fprintf(stderr, "anchor mismatch: diff=%.6f cos=%.7f\n", diff_anchor, cos_anchor);
            }
            CHECK(diff_anchor < 0.05 && cos_anchor > 0.9999);
            CHECK(gen_alt_cached == gen_alt_ref);

            // Turn 4: brand-new conversation sharing only the 260-token system+tools prefix -> MUST hit pc_sys=260!
            const uint32_t r4 = m.prefix_reuse(0, p_new_conv);
            CHECK(r4 == kSysPos);
            m.spec_begin(p_new_conv, 6, drafts);
            std::vector<float> fl_new_cached;
            CHECK(m.first_logits(fl_new_cached) && fl_new_cached.size() == V);
            const double diff_sys = max_abs_diff(fl_new_ref, fl_new_cached);
            const double cos_sys = cosine_sim(fl_new_ref, fl_new_cached);
            while (m.spec_advance()) {}
            const auto gen_new_cached = m.spec_finish(nullptr);
            if (!(diff_sys < 0.05 && cos_sys > 0.9999)) {
                std::fprintf(stderr, "sys mismatch: diff=%.6f cos=%.7f\n", diff_sys, cos_sys);
            }
            CHECK(diff_sys < 0.05 && cos_sys > 0.9999);
            CHECK(gen_new_cached == gen_new_ref);

            // Turn 5: retry p_new_conv + 1 suffix token immediately -> MUST hit pc_snap=p_new_conv.size()!
            std::vector<uint32_t> p5 = p_new_conv;
            p5.push_back(59);
            const uint32_t r5 = m.prefix_reuse(0, p5);
            CHECK(r5 == uint32_t(p_new_conv.size()));
            std::vector<float> fl_p5_ref, fl_p5_cached;
            const auto gen_p5_ref = run_cold(p5, 5, fl_p5_ref);
            m.spec_begin(p5, 5, drafts);
            CHECK(m.first_logits(fl_p5_cached));
            const double diff_snap = max_abs_diff(fl_p5_ref, fl_p5_cached);
            const double cos_snap = cosine_sim(fl_p5_ref, fl_p5_cached);
            while (m.spec_advance()) {}
            const auto gen_p5_cached = m.spec_finish(nullptr);
            if (!(diff_snap < 0.05 && cos_snap > 0.9999)) {
                std::fprintf(stderr, "snap mismatch: diff=%.6f cos=%.7f\n", diff_snap, cos_snap);
            }
            CHECK(diff_snap < 0.05 && cos_snap > 0.9999);
            CHECK(gen_p5_cached == gen_p5_ref);

            // spec_abort must drop all prefix state
            m.spec_abort(0);
            CHECK(m.prefix_reuse(0, p5) == 0u);

            // Under --mtp: a Turn with drafts=-1 must not allow a subsequent --mtp Turn to reuse stale MTP state.
            if (use_mtp) {
                m.spec_begin(p1, 4, -1);
                while (m.spec_advance()) {}
                CHECK(m.prefix_reuse(0, p_alt) == 0u);
                m.spec_begin(p_alt, 6, 2);
                std::vector<float> fl_after_nomtp;
                CHECK(m.first_logits(fl_after_nomtp));
                CHECK(max_abs_diff(fl_alt_ref, fl_after_nomtp) < 1e-4);
                while (m.spec_advance()) {}
                CHECK(m.spec_finish(nullptr) == gen_alt_ref);
            }

            std::fprintf(stderr, "nemochonk-prefix-reuse [%s, %s]: live=%.6f anchor=%.6f sys=%.6f snap=%.6f EXACT\n",
                         use_2gpu ? "2-GPU" : "1-GPU", use_mtp ? "mtp" : "no-mtp",
                         diff_live, diff_anchor, diff_sys, diff_snap);
        };

        if (!use_2gpu) {
            EngineOptions opt;
            opt.fit = false;
            opt.fit_target_mb = 64;
            opt.native_mtp = use_mtp;
            Model m(dir.string(), "", kCtx, 1, opt);
            run_body(m);
        } else {
            const int port = 28200 + int(os::process_id() % 1500) + (use_mtp ? 1 : 0);
            auto open_split = [&](int rank) {
                EngineOptions sopt;
                sopt.split_layers = true;
                sopt.tp_world = 2;
                sopt.tp_rank = rank;
                sopt.tp_peer = "127.0.0.1";
                sopt.tp_port = port;
                sopt.fit = false;
                sopt.fit_target_mb = 64;
                sopt.native_mtp = use_mtp;
                CHECK(cudaSetDevice(rank) == cudaSuccess);
                return std::make_unique<Model>(dir.string(), "", kCtx, 1, sopt);
            };
            auto peer = std::async(std::launch::async, [&] {
                auto m1 = open_split(1);
                m1->follow();
            });
            {
                auto m0 = open_split(0);
                run_body(*m0);
            }
            peer.get();
            CHECK(cudaSetDevice(0) == cudaSuccess);
        }
    };

    run_sequence(/*use_mtp=*/false, /*use_2gpu=*/false);
    run_sequence(/*use_mtp=*/true, /*use_2gpu=*/false);

    // Multimodal image-span key reuse + invalidation on key mismatch (with --mtp)
    {
        const uint32_t img_at = 2;
        const int img_n = 4;
        const std::vector<uint32_t> pi1 = {3, 17, 10, 10, 10, 10, 9, 31, 4};
        std::vector<uint32_t> pi2 = pi1;
        pi2.push_back(22);
        pi2.push_back(23);

        std::vector<float> h1(size_t(img_n) * H), h2(size_t(img_n) * H);
        for (size_t i = 0; i < h1.size(); ++i) {
            h1[i] = 0.6f * std::sin(float(i) * 0.17f + 0.3f);
            h2[i] = -0.7f * std::cos(float(i) * 0.11f + 0.9f);
        }
        float * d1 = nullptr;
        float * d2 = nullptr;
        CHECK(cudaSetDevice(0) == cudaSuccess);
        CHECK(cudaMalloc(&d1, h1.size() * sizeof(float)) == cudaSuccess);
        CHECK(cudaMalloc(&d2, h2.size() * sizeof(float)) == cudaSuccess);
        CHECK(cudaMemcpy(d1, h1.data(), h1.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d2, h2.data(), h2.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

        const std::vector<Model::PromptImage> im1 = {{img_at, img_n, 1, d1, 111ull}};
        const std::vector<Model::PromptImage> im2 = {{img_at, img_n, 1, d2, 222ull}};
        std::vector<float> fl_im1_ref, fl_im2_ref;
        const auto gen_im1_ref = run_cold(pi2, 5, fl_im1_ref, im1);
        const auto gen_im2_ref = run_cold(pi2, 5, fl_im2_ref, im2);

        EngineOptions opt;
        opt.fit = false;
        opt.fit_target_mb = 64;
        opt.native_mtp = true;
        Model m(dir.string(), "", 64, 1, opt);
        m.set_ignore_eos(true);
        m.set_prompt_images(im1);
        m.spec_begin(pi1, 4, 2);
        while (m.spec_advance()) {}

        // Same image key -> MUST reuse pi1.size() and match cold im1!
        CHECK(m.prefix_reuse(0, pi2, im1) == uint32_t(pi1.size()));
        // Different image key at same span -> MUST return 0!
        CHECK(m.prefix_reuse(0, pi2, im2) == 0u);

        m.set_prompt_images(im1);
        m.spec_begin(pi2, 5, 2);
        std::vector<float> fl_im1_c;
        CHECK(m.first_logits(fl_im1_c));
        const double d_im1 = max_abs_diff(fl_im1_ref, fl_im1_c);
        CHECK(d_im1 < 0.05 && cosine_sim(fl_im1_ref, fl_im1_c) > 0.9999);
        while (m.spec_advance()) {}
        CHECK(m.spec_finish(nullptr) == gen_im1_ref);

        // Now switch to different image key -> cold prefill matching im2!
        CHECK(m.prefix_reuse(0, pi2, im2) == 0u);
        m.set_prompt_images(im2);
        m.spec_begin(pi2, 5, 2);
        std::vector<float> fl_im2_c;
        CHECK(m.first_logits(fl_im2_c) && max_abs_diff(fl_im2_ref, fl_im2_c) < 1e-4);
        while (m.spec_advance()) {}
        CHECK(m.spec_finish(nullptr) == gen_im2_ref);

        cudaFree(d1);
        cudaFree(d2);
    }

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev >= 2) {
        run_sequence(/*use_mtp=*/true, /*use_2gpu=*/true);
    }
}
#endif

}  // namespace

int main() {
#ifdef NEMOCHONK_TEST_CUDA
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) return 77;
    tqllm::skip_test_without_mma("nemochonk-cuda-parity");
#endif
    const auto dir = std::filesystem::temp_directory_path() /
                     ("tqllm_test_nemochonk_ref_" + std::to_string(os::process_id()));
    std::filesystem::remove_all(dir);
    const auto fx = build_triple_fixtures(dir);

    const std::vector<int32_t> ids = {3, 17, 5, 42, 9, 31, 12};  // T = 7 > idx_top_k = 4

    // 1. Canonical LlamaCpp GGUF
    const GgufFile g_llama = gguf_open(fx.gguf_llama.string());
    const NemoChonkConfig cfg_llama = nemochonk_parse_config(g_llama);
    nemochonk_validate_schema(g_llama, cfg_llama);
    CHECK(cfg_llama.dialect == NemoChonkDialect::LlamaCpp);
    test_plan_math(g_llama, cfg_llama);
    test_config_bounds_rejection(g_llama);
    test_truncated_hf_tensors_rejected(fx.hf_dir, dir);
    test_zero_shared_experts(g_llama, ids);
    test_narrow_mxfp8_parity(g_llama, ids);

    NemoChonkCpuRef ref_llama(g_llama, cfg_llama);
    const auto logits_seq = ref_llama.forward_sequence(ids);
    std::vector<float> logits_inc;
    for (int32_t id : ids) {
        auto row = ref_llama.step(id);
        logits_inc.insert(logits_inc.end(), row.begin(), row.end());
    }
    const double diff_inc = max_abs_diff(logits_seq, logits_inc);
    std::fprintf(stderr, "nemochonk-ref: seq vs inc max_abs=%.7f\n", diff_inc);
    CHECK(diff_inc < 1e-5);

    // 2. Maya-L GGUF (raw logits, 3D q/k/v conv1d, Mistral (H,R) order) -> MUST match LlamaCpp!
    const GgufFile g_maya = gguf_open(fx.gguf_maya.string());
    const NemoChonkConfig cfg_maya = nemochonk_parse_config(g_maya);
    nemochonk_validate_schema(g_maya, cfg_maya);
    CHECK(cfg_maya.dialect == NemoChonkDialect::Maya);
    NemoChonkCpuRef ref_maya(g_maya, cfg_maya);
    const auto logits_maya = ref_maya.forward_sequence(ids);
    const double diff_maya = max_abs_diff(logits_seq, logits_maya);
    std::fprintf(stderr, "nemochonk-ref: llama.cpp vs maya max_abs=%.7f\n", diff_maya);
    CHECK(diff_maya < 1e-5);

    // 3. Native HF consolidated folder (params.json + safetensors + interleaved MXFP4 repacked lazily!) -> MUST match!
    const GgufFile g_hf = gguf_open(fx.hf_dir.string());
    const NemoChonkConfig cfg_hf = nemochonk_parse_config(g_hf);
    nemochonk_validate_schema(g_hf, cfg_hf);
    CHECK(cfg_hf.dialect == NemoChonkDialect::LlamaCpp);
    NemoChonkCpuRef ref_hf(g_hf, cfg_hf);
    const auto logits_hf = ref_hf.forward_sequence(ids);
    const double diff_hf = max_abs_diff(logits_seq, logits_hf);
    std::fprintf(stderr, "nemochonk-ref: llama.cpp vs native-HF max_abs=%.7f\n", diff_hf);
    CHECK(diff_hf < 1e-5);

    // 4. Native MTP config + schema + VRAM plan across all 3 formats (LlamaCpp, Maya, Native HF)
    const auto fx_mtp = build_triple_fixtures(dir / "mtp", /*with_mtp=*/true);
    for (const auto & p : {fx_mtp.gguf_llama, fx_mtp.gguf_maya, fx_mtp.hf_dir}) {
        const GgufFile gm_mtp = gguf_open(p.string());
        const NemoChonkConfig cm_mtp = nemochonk_parse_config(gm_mtp);
        CHECK(cm_mtp.has_mtp);
        CHECK(cm_mtp.mtp_depth == 3);
        nemochonk_validate_schema(gm_mtp, cm_mtp);
        const auto p0 = nemochonk_plan_vram(gm_mtp, cm_mtp, 64, false);
        const auto p1 = nemochonk_plan_vram(gm_mtp, cm_mtp, 64, true);
        CHECK(p1.non_expert_bytes > p0.non_expert_bytes);
        CHECK(p1.routed_expert_bytes > p0.routed_expert_bytes);
    }

#ifdef NEMOCHONK_TEST_CUDA
    // Non-MTP checkpoint must reject --mtp cleanly.
    {
        EngineOptions bad_mtp;
        bad_mtp.fit = false;
        bad_mtp.fit_target_mb = 64;
        bad_mtp.native_mtp = true;
        bool threw = false;
        try {
            Model m_bad(fx.gguf_llama.string(), "", 64, 1, bad_mtp);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        CHECK(threw);
    }
    test_cuda_parity_for("llama.cpp-gguf", fx.gguf_llama, ids, logits_seq);
    test_cuda_parity_for("maya-gguf", fx.gguf_maya, ids, logits_seq);
    test_cuda_parity_for("native-hf", fx.hf_dir, ids, logits_seq);
    test_cuda_mtp_parity("llama.cpp-gguf", fx_mtp.gguf_llama, ids);
    test_cuda_mtp_parity("maya-gguf", fx_mtp.gguf_maya, ids);
    test_cuda_mtp_parity("native-hf", fx_mtp.hf_dir, ids);
    test_cuda_prompt_images_parity(fx_mtp.hf_dir);
    test_cuda_prefix_reuse_parity(fx_mtp.hf_dir, dir);
#endif

    std::filesystem::remove_all(dir);
    std::printf("nemochonk-ref%s: PASS\n",
#ifdef NEMOCHONK_TEST_CUDA
                "-cuda-parity"
#else
                ""
#endif
    );
    return 0;
}
