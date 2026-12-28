#pragma once
// Shared synthetic fixture writers & helpers for tests/nemochonk_ref.cpp and tests/nemochonk_ref_flash.cpp.
#include "gguf.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            std::abort();                                                                       \
        }                                                                                       \
    } while (0)

namespace nemochonk_test {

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

inline uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline std::vector<char> to_bf16_bytes(const std::vector<float> & v) {
    std::vector<char> out(v.size() * 2);
    for (size_t i = 0; i < v.size(); ++i) {
        const uint16_t b = f32_to_bf16(v[i]);
        std::memcpy(out.data() + 2 * i, &b, 2);
    }
    return out;
}

inline std::vector<char> to_f32_bytes(const std::vector<float> & v) {
    std::vector<char> out(v.size() * 4);
    std::memcpy(out.data(), v.data(), out.size());
    return out;
}

inline uint16_t f32_to_f16_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = int((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) return uint16_t(sign);
    if (exp >= 31) return uint16_t(sign | 0x7c00u);
    return uint16_t(sign | ((uint32_t(exp) << 10) + ((mant + 0x1000u) >> 13)));
}

inline std::vector<char> to_f16_bytes(const std::vector<float> & v) {
    std::vector<char> out(v.size() * 2u);
    for (size_t i = 0; i < v.size(); ++i) {
        const uint16_t h = f32_to_f16_bits(v[i]);
        std::memcpy(out.data() + 2u * i, &h, 2u);
    }
    return out;
}

// Quantize a float matrix [rows, cols] (cols % 32 == 0) into GGML_Q8_0 (FP16 scale + 32 int8 per 32 weights).
inline std::vector<char> to_q8_0_bytes(const std::vector<float> & v, int rows, int cols) {
    CHECK(cols % 32 == 0);
    const int nb = cols / 32;
    std::vector<char> out(size_t(rows) * size_t(nb) * 34u, 0);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const float * src = v.data() + size_t(r * cols + b * 32);
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[i]));
            const float d = amax / 127.0f;
            const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            char * dst = out.data() + (size_t(r) * size_t(nb) + size_t(b)) * 34u;
            const uint16_t dh = f32_to_f16_bits(d);
            std::memcpy(dst, &dh, 2);
            for (int i = 0; i < 32; ++i) {
                const int q = std::clamp(int(std::lround(src[i] * inv)), -127, 127);
                dst[2 + i] = static_cast<char>(static_cast<int8_t>(q));
            }
        }
    }
    return out;
}

// Quantize a float matrix [rows, cols] (cols % 32 == 0) into BOTH:
//   - ggml split-half MXFP4 bytes (1B E8M0 scale + 16B split-half nibbles per 32)
//   - Mistral HF interleaved MXFP4 U8 weight [rows, cols/2] + U8 E8M0 weight_scale [rows, cols/32]
struct Mxfp4Pair {
    std::vector<char> ggml_bytes;
    std::vector<uint8_t> hf_packed;
    std::vector<uint8_t> hf_scales;
};

inline uint8_t quant_e2m1(float x) {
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

inline Mxfp4Pair quantize_mxfp4_both(const std::vector<float> & w, int rows, int cols) {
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
            if (amax > 0.0f) (void)std::frexp(amax / 6.0f, &exp);
            const int e8m0 = std::clamp(exp + 127, 1, 254);
            const float scale = std::ldexp(1.0f, e8m0 - 127);
            const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

            uint8_t q[32];
            for (int i = 0; i < 32; ++i) q[i] = quant_e2m1(src[i] * inv);

            char * dst_g = out.ggml_bytes.data() + (size_t(r) * size_t(nb) + size_t(b)) * 17u;
            dst_g[0] = char(uint8_t(e8m0));
            for (int j = 0; j < 16; ++j) {
                dst_g[1 + j] = char(uint8_t((q[j] & 0x0fu) | ((q[j + 16] & 0x0fu) << 4)));
            }
            out.hf_scales[size_t(r) * size_t(nb) + size_t(b)] = uint8_t(e8m0);
            uint8_t * dst_h = out.hf_packed.data() + size_t(r) * size_t(cols / 2) + size_t(b) * 16u;
            for (int j = 0; j < 16; ++j) {
                dst_h[j] = uint8_t((q[2 * j] & 0x0fu) | ((q[2 * j + 1] & 0x0fu) << 4));
            }
        }
    }
    return out;
}

// GGML_NVFP4G file blocks (per 128 weights: the row's global, 8 group scales, 64 bytes of codes) from the runtime layout:
// w = codes, aux = a row's group scales, then its global.
inline std::vector<char> nvfp4g_blocks(const std::vector<uint8_t> & w, const std::vector<uint8_t> & aux, int rows, int cols) {
    const size_t nb = size_t(cols) / 128, wr = size_t(cols) / 2, ar = size_t(cols) / 16 + 4;
    CHECK(cols % 128 == 0 && w.size() == size_t(rows) * wr && aux.size() == size_t(rows) * ar);
    std::vector<char> out(size_t(rows) * nb * 76u);
    for (size_t r = 0; r < size_t(rows); ++r) {
        for (size_t b = 0; b < nb; ++b) {
            char * blk = out.data() + (r * nb + b) * 76u;
            std::memcpy(blk, aux.data() + (r + 1) * ar - 4, 4);
            std::memcpy(blk + 4, aux.data() + r * ar + b * 8, 8);
            std::memcpy(blk + 12, w.data() + r * wr + b * 64, 64);
        }
    }
    return out;
}

// Minimal GGUF v3 writer supporting F32, BF16, Q8_0, and MXFP4 tensors + metadata arrays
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
    void kv_str_arr(const std::string & k, const std::vector<std::string> & arr) {
        ++n_kv; append_str(kv_buf, k); append<uint32_t>(kv_buf, 9); append<uint32_t>(kv_buf, 8);
        append<uint64_t>(kv_buf, arr.size());
        for (const auto & s : arr) append_str(kv_buf, s);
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
    static constexpr int idx_top_k = 4;
    static constexpr int gdp_h = 4;
    static constexpr int gdp_dk = 16;
    static constexpr int gdp_dv = 8;
    static constexpr int gdp_inner = gdp_h * gdp_dv;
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

inline double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
    }
    return m;
}

// Hash of a result's bytes, printed so two builds can be compared bit for bit.
inline uint64_t fnv1a(const void * data, size_t bytes) {
    uint64_t h = 1469598103934665603ull;
    const auto * b = static_cast<const unsigned char *>(data);
    for (size_t i = 0; i < bytes; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

inline double cosine_sim(const std::vector<float> & a, const std::vector<float> & b) {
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

// Shared EXL3 HF + MXFP4 MTP fixture builder used by nemochonk_ref_flash.cpp and nemochonk_ref_preload.cpp.
struct Exl3HfBuilder {
    int D = 256, V = 128, S = 3;
    int hd = 128, ih = 2, id = 64, topk = 8;
    int gh = 2, gdk = 128, gdv = 64, gr = 3, ck = 4;
    int K = 2, max_pos = 256;
    bool mixed = false;
    // Row order of the GDP wk / wv: Mistral's (head, householder), or already (householder, head) (the convolutions and
    // w_beta always keep Mistral's). Unrelated: scales that match the convolutions in neither order.
    enum class GdpRows { HeadFirst, HouseholderFirst, Unrelated };
    GdpRows gdp_rows = GdpRows::HeadFirst;
    Rng rng;

    void write_config(const std::filesystem::path & dst, const char * pattern,
                      int fd, int l_dim, int fe, int n_e, int n_h) const {
        std::ofstream out(dst / "config.json");
        CHECK(out.good());
        out << "{\n"
            << "  \"architectures\": [\"MistralLarge5ForCausalLM\"],\n"
            << "  \"hidden_size\": " << D << ",\n"
            << "  \"vocab_size\": " << V << ",\n"
            << "  \"rms_norm_eps\": 1e-05,\n"
            << "  \"max_position_embeddings\": " << max_pos << ",\n"
            << "  \"hybrid_layer_pattern\": \"" << pattern << "\",\n"
            << "  \"intermediate_size\": " << fd << ",\n"
            << "  \"activation_tanh_clamp_scale\": 16.0,\n"
            << "  \"num_attention_heads\": " << n_h << ",\n"
            << "  \"num_key_value_heads\": 1,\n"
            << "  \"head_dim\": " << hd << ",\n"
            << "  \"index_topk\": " << topk << ",\n"
            << "  \"index_n_heads\": " << ih << ",\n"
            << "  \"index_head_dim\": " << id << ",\n"
            << "  \"indexer_norm_eps\": 1e-06,\n"
            << "  \"linear_num_key_heads\": " << gh << ",\n"
            << "  \"linear_num_value_heads\": " << gh << ",\n"
            << "  \"linear_key_head_dim\": " << gdk << ",\n"
            << "  \"linear_value_head_dim\": " << gdv << ",\n"
            << "  \"linear_conv_kernel_dim\": " << ck << ",\n"
            << "  \"linear_num_householder\": " << gr << ",\n"
            << "  \"linear_decay_lower_bound\": -20.0,\n"
            << "  \"n_routed_experts\": " << n_e << ",\n"
            << "  \"num_experts_per_tok\": " << K << ",\n"
            << "  \"moe_intermediate_size\": " << fe << ",\n"
            << "  \"moe_latent_size\": " << l_dim << ",\n"
            << "  \"n_shared_experts\": 1,\n"
            << "  \"routed_scaling_factor\": 3.16,\n"
            << "  \"router_bias_space\": \"logit\",\n"
            << "  \"num_residual_streams\": " << S << ",\n"
            << "  \"wide_residual_max_forget\": 0.1\n"
            << "}\n";
        CHECK(out.good());
    }

    void add_bf16(SafeWriter & w, const std::string & name, std::vector<uint64_t> shape,
                  float scale = 0.2f, float bias = 0.0f) {
        uint64_t ne = 1;
        for (uint64_t d : shape) ne *= d;
        auto v = rng.vec(size_t(ne), scale);
        for (float & x : v) x += bias;
        w.add(name, "BF16", std::move(shape), to_bf16_bytes(v));
    }

    void add_f16(SafeWriter & w, const std::string & name, std::vector<uint64_t> shape, float scale = 0.15f) {
        uint64_t ne = 1;
        for (uint64_t d : shape) ne *= d;
        w.add(name, "F16", std::move(shape), to_f16_bytes(rng.vec(size_t(ne), scale)));
    }

    void add_f32(SafeWriter & w, const std::string & name, std::vector<uint64_t> shape,
                 float scale = 0.1f, float bias = 0.0f) {
        uint64_t ne = 1;
        for (uint64_t d : shape) ne *= d;
        auto v = rng.vec(size_t(ne), scale);
        for (float & x : v) x += bias;
        w.add(name, "F32", std::move(shape), to_f32_bytes(v));
    }

    // Returns the row scales (svh).
    std::vector<float> add_x3(SafeWriter & w, const std::string & mod, int rows, int cols, int kh, float sc_mag = 0.06f) {
        CHECK((rows % 128) == 0 && (cols % 128) == 0);
        const uint64_t words = uint64_t(8 * kh);
        const size_t n_u16 = size_t(cols / 16) * size_t(rows / 16) * size_t(words);
        std::vector<char> tr(n_u16 * 2u);
        for (size_t i = 0; i < n_u16; ++i) {
            const uint16_t v = uint16_t(rng.next_u32() >> 16);
            std::memcpy(tr.data() + 2u * i, &v, 2u);
        }
        std::vector<float> su(static_cast<size_t>(cols)), sv(static_cast<size_t>(rows));
        for (float & x : su) x = sc_mag + std::fabs(rng.uniform(sc_mag * 0.5f));
        for (float & x : sv) x = sc_mag + std::fabs(rng.uniform(sc_mag * 0.5f));
        w.add(mod + ".trellis", "I16", {uint64_t(cols / 16), uint64_t(rows / 16), words}, std::move(tr));
        w.add(mod + ".suh", "F16", {uint64_t(cols)}, to_f16_bytes(su));
        w.add(mod + ".svh", "F16", {uint64_t(rows)}, to_f16_bytes(sv));
        w.add(mod + ".mul1", "I32", {}, std::vector<char>{'\x2d', '\xd1', '\xdc', '\x83'});
        return sv;
    }

    // A GDP convolution [H * R * d, ck] in Mistral's order. As in real checkpoints, the size of a row follows the size of
    // the same channel of the projection, whose EXL3 row scales are `svh` in the order gdp_rows.
    void add_gdp_conv(SafeWriter & w, const std::string & name, const std::vector<float> & svh, int d) {
        auto v = rng.vec(svh.size() * size_t(ck), 0.2f);
        for (int h = 0; h < gh && gdp_rows != GdpRows::Unrelated; ++h) {
            for (int r = 0; r < gr; ++r) {
                for (int i = 0; i < d; ++i) {
                    const size_t row = size_t((h * gr + r) * d + i);
                    const size_t src = gdp_rows == GdpRows::HouseholderFirst ? size_t((r * gh + h) * d + i) : row;
                    float ss = 1e-12f;
                    for (int k = 0; k < ck; ++k) ss += v[row * size_t(ck) + size_t(k)] * v[row * size_t(ck) + size_t(k)];
                    const float f = 3.0f * svh[src] / std::sqrt(ss);
                    for (int k = 0; k < ck; ++k) v[row * size_t(ck) + size_t(k)] *= f;
                }
            }
        }
        w.add(name, "F32", {uint64_t(svh.size()), uint64_t(ck)}, to_f32_bytes(v));
    }

    void add_hc(SafeWriter & w, const std::string & p) {
        add_f32(w, p + ".reader.read_logit", {uint64_t(S)}, 0.1f, 0.0f);
        add_f32(w, p + ".writer.write_logit", {uint64_t(S)}, 0.1f, 0.0f);
        add_f32(w, p + ".writer.discount.retention_logit", {uint64_t(S)}, 0.1f, 2.0f);
    }

    void add_globals(SafeWriter & w) {
        add_bf16(w, "tok_embeddings.weight", {uint64_t(V), uint64_t(D)}, 0.25f);
        add_bf16(w, "norm.weight", {uint64_t(D)}, 0.05f, 1.0f);
        add_x3(w, "output", V, D, /*kh=*/12, 0.08f);
        add_f32(w, "wide_residual_readout.read_logit", {uint64_t(S)}, 0.1f, 0.0f);
    }

    void add_gdp(SafeWriter & w, int ml) {
        const std::string sm = "layers." + std::to_string(ml) + ".";
        add_bf16(w, sm + "attention_norm.weight", {uint64_t(D)}, 0.05f, 1.0f);
        add_hc(w, sm + "attention_connection");
        add_x3(w, sm + "attention.wq", gh * gdk, D, /*kh=*/10);
        const auto k_svh = add_x3(w, sm + "attention.wk", gh * gr * gdk, D, /*kh=*/10);
        const auto v_svh = add_x3(w, sm + "attention.wv", gh * gr * gdv, D, /*kh=*/10);
        add_x3(w, sm + "attention.wo_gate", gh * gdv, D, /*kh=*/10);
        add_x3(w, sm + "attention.wo", D, gh * gdv, /*kh=*/10);
        add_f16(w, sm + "attention.w_decay.weight", {uint64_t(gh), uint64_t(D)});
        add_f16(w, sm + "attention.w_beta.weight", {uint64_t(gh * gr), uint64_t(D)});
        add_f32(w, sm + "attention.decay.A_log", {uint64_t(gh)}, 0.2f, 0.3f);
        add_f32(w, sm + "attention.decay.dt_bias", {uint64_t(gh)}, 0.3f, 0.5f);
        add_bf16(w, sm + "attention.o_norm.weight", {uint64_t(gh * gdv)}, 0.05f, 1.0f);
        add_f32(w, sm + "attention.q_conv1d.weight", {uint64_t(gh * gdk), uint64_t(ck)}, 0.2f);
        add_gdp_conv(w, sm + "attention.k_conv1d.weight", k_svh, gdk);
        add_gdp_conv(w, sm + "attention.v_conv1d.weight", v_svh, gdv);
    }

    void add_dsa_moe(SafeWriter & w, int ml, int n_h, int l_dim, int fe, int n_e, int exp_kh = 6) {
        const std::string sm = "layers." + std::to_string(ml) + ".";
        add_bf16(w, sm + "attention_norm.weight", {uint64_t(D)}, 0.05f, 1.0f);
        add_hc(w, sm + "attention_connection");
        add_x3(w, sm + "attention.wq", n_h * hd, D, /*kh=*/10);
        add_x3(w, sm + "attention.wk", hd, D, /*kh=*/10);
        add_x3(w, sm + "attention.wv", hd, D, /*kh=*/10);
        add_x3(w, sm + "attention.wo", D, n_h * hd, /*kh=*/10);
        add_bf16(w, sm + "attention.indexer.q_input_norm.weight", {uint64_t(D)}, 0.05f, 1.0f);
        add_bf16(w, sm + "attention.indexer.q_input_norm.bias", {uint64_t(D)}, 0.05f);
        add_bf16(w, sm + "attention.indexer.k_norm.weight", {uint64_t(id)}, 0.05f, 1.0f);
        add_bf16(w, sm + "attention.indexer.k_norm.bias", {uint64_t(id)}, 0.05f);
        add_x3(w, sm + "attention.indexer.wq_b", ih * id, D, /*kh=*/12);
        add_f16(w, sm + "attention.indexer.wk.weight", {uint64_t(id), uint64_t(D)});
        add_f16(w, sm + "attention.indexer.weights_proj.weight", {uint64_t(ih), uint64_t(D)});

        add_bf16(w, sm + "ffn_norm.weight", {uint64_t(D)}, 0.05f, 1.0f);
        add_hc(w, sm + "ffn_connection");
        add_f32(w, sm + "shortcut_moe_reader.read_logit", {uint64_t(S)}, 0.1f, 0.0f);
        add_bf16(w, sm + "shortcut_moe_pre_norm.weight", {uint64_t(D)}, 0.05f, 1.0f);
        add_f16(w, sm + "gate.weight", {uint64_t(n_e), uint64_t(D)});
        add_f32(w, sm + "router_biases", {uint64_t(n_e)}, 0.5f);
        add_x3(w, sm + "routed_expert_down_proj", l_dim, D, /*kh=*/10);
        add_x3(w, sm + "routed_expert_up_proj", D, l_dim, /*kh=*/10);
        add_bf16(w, sm + "routed_expert_norm.weight", {uint64_t(l_dim)}, 0.05f, 1.0f);
        add_x3(w, sm + "shared_experts.w1", fe, D, /*kh=*/10);
        add_x3(w, sm + "shared_experts.w2", D, fe, /*kh=*/10);
        for (int e = 0; e < n_e; ++e) {
            const std::string ep = sm + "experts." + std::to_string(e) + ".";
            add_x3(w, ep + "w1", fe, l_dim, /*kh=*/mixed ? 2 + e % 4 : exp_kh, 0.07f);
            add_x3(w, ep + "w2", l_dim, fe, /*kh=*/mixed ? 2 + (e * 3 + e / 4 + 1) % 4 : exp_kh, 0.07f);
        }
    }

    void write_mtp_sidecar(const std::filesystem::path & path, int blk_idx, int hidden_dim, int n_h,
                           int l_dim, int fe, int n_e,
                           bool omit_final_norm = false, bool mxfp4_latent_down = false) {
        GgufWriter mg;
        mg.kv_str("general.architecture", "nemochonk");
        mg.kv_u32("nemochonk.block_count", uint32_t(blk_idx + 1));
        mg.kv_u32("nemochonk.nextn_predict_layers", 1);
        mg.kv_u32("nemochonk.embedding_length", uint32_t(hidden_dim));
        mg.kv_u32("nemochonk.vocab_size", uint32_t(V));
        mg.kv_u32("nemochonk.attention.head_count", uint32_t(n_h));
        mg.kv_u32("nemochonk.attention.key_length", uint32_t(hd));
        mg.kv_u32("nemochonk.attention.value_length", uint32_t(hd));
        mg.kv_u32("nemochonk.attention.indexer.head_count", uint32_t(ih));
        mg.kv_u32("nemochonk.attention.indexer.key_length", uint32_t(id));
        mg.kv_u32("nemochonk.attention.indexer.top_k", uint32_t(topk));
        mg.kv_u32("nemochonk.expert_count", uint32_t(n_e));
        mg.kv_u32("nemochonk.expert_used_count", uint32_t(K));
        mg.kv_u32("nemochonk.expert_shared_count", 1);
        mg.kv_u32("nemochonk.moe_latent_size", uint32_t(l_dim));
        auto m_bf16 = [&](const std::string & name, int rows, int cols, float sc = 0.15f, float bias = 0.0f) {
            auto v = rng.vec(size_t(rows) * size_t(cols), sc);
            for (float & x : v) x += bias;
            if (cols == 1) mg.add_tensor(name, tqllm::GGML_BF16, {uint64_t(rows)}, to_bf16_bytes(v));
            else mg.add_tensor(name, tqllm::GGML_BF16, {uint64_t(cols), uint64_t(rows)}, to_bf16_bytes(v));
        };
        const std::string p = "blk." + std::to_string(blk_idx) + ".";
        m_bf16(p + "nextn.enorm.weight", hidden_dim, 1, 0.05f, 1.0f);
        m_bf16(p + "nextn.hnorm.weight", hidden_dim, 1, 0.05f, 1.0f);
        m_bf16(p + "nextn.eh_proj.weight", hidden_dim, 2 * hidden_dim, 0.1f);
        if (!omit_final_norm) m_bf16(p + "nextn.shared_head_norm.weight", hidden_dim, 1, 0.05f, 1.0f);
        m_bf16(p + "attn_norm.weight", hidden_dim, 1, 0.05f, 1.0f);
        m_bf16(p + "attn_q.weight", n_h * hd, hidden_dim);
        m_bf16(p + "attn_k.weight", hd, hidden_dim);
        m_bf16(p + "attn_v.weight", hd, hidden_dim);
        m_bf16(p + "attn_output.weight", hidden_dim, n_h * hd);
        m_bf16(p + "indexer.q_norm.weight", hidden_dim, 1, 0.05f, 1.0f);
        m_bf16(p + "indexer.q_norm.bias", hidden_dim, 1, 0.05f);
        m_bf16(p + "indexer.k_norm.weight", id, 1, 0.05f, 1.0f);
        m_bf16(p + "indexer.k_norm.bias", id, 1, 0.05f);
        m_bf16(p + "indexer.attn_q_b.weight", ih * id, hidden_dim);
        m_bf16(p + "indexer.attn_k.weight", id, hidden_dim);
        m_bf16(p + "indexer.proj.weight", ih, hidden_dim);
        m_bf16(p + "ffn_norm.weight", hidden_dim, 1, 0.05f, 1.0f);
        m_bf16(p + "ffn_gate_inp.weight", n_e, hidden_dim);
        mg.add_tensor(p + "exp_probs_b.bias", tqllm::GGML_F32, {uint64_t(n_e)}, to_f32_bytes(rng.vec(n_e, 0.4f)));
        if (mxfp4_latent_down) {
            const auto q = quantize_mxfp4_both(rng.vec(size_t(l_dim) * size_t(hidden_dim), 0.15f), l_dim, hidden_dim);
            mg.add_tensor(p + "ffn_latent_down.weight", tqllm::GGML_MXFP4, {uint64_t(hidden_dim), uint64_t(l_dim)}, q.ggml_bytes);
        } else {
            m_bf16(p + "ffn_latent_down.weight", l_dim, hidden_dim);
        }
        m_bf16(p + "ffn_latent_up.weight", hidden_dim, l_dim);
        m_bf16(p + "ffn_routed_norm.weight", l_dim, 1, 0.05f, 1.0f);
        m_bf16(p + "ffn_up_shexp.weight", fe, hidden_dim);
        m_bf16(p + "ffn_down_shexp.weight", hidden_dim, fe);
        std::vector<char> up_all, dn_all;
        for (int e = 0; e < n_e; ++e) {
            const auto q1 = quantize_mxfp4_both(rng.vec(size_t(fe) * size_t(l_dim), 0.15f), fe, l_dim);
            const auto q2 = quantize_mxfp4_both(rng.vec(size_t(l_dim) * size_t(fe), 0.15f), l_dim, fe);
            up_all.insert(up_all.end(), q1.ggml_bytes.begin(), q1.ggml_bytes.end());
            dn_all.insert(dn_all.end(), q2.ggml_bytes.begin(), q2.ggml_bytes.end());
        }
        mg.add_tensor(p + "ffn_up_exps.weight", tqllm::GGML_MXFP4, {uint64_t(l_dim), uint64_t(fe), uint64_t(n_e)}, up_all);
        mg.add_tensor(p + "ffn_down_exps.weight", tqllm::GGML_MXFP4, {uint64_t(fe), uint64_t(l_dim), uint64_t(n_e)}, dn_all);
        mg.write(path);
    }
};

void run_nemochonk_flash_ref_tests(const std::filesystem::path & dir, const std::vector<int32_t> & ids);
#ifdef NEMOCHONK_TEST_CUDA
void run_nemochonk_nvfp4g_parity_test(const std::filesystem::path & dir);
void run_nemochonk_trellis_expert_tests(const std::filesystem::path & dir);
void run_nemochonk_preload_tests(const std::filesystem::path & dir, const std::filesystem::path & mxfp4_hf_dir);
#endif

}  // namespace nemochonk_test
