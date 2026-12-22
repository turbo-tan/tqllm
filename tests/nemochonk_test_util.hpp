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

inline uint8_t f32_to_e4m3_nonneg_bits(float x) {
    if (!(x > 0.0f)) return 0u;
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    int e = int((u >> 23) & 0xffu) - 127;
    const uint32_t sig = u & 0x7fffffu;
    if (e < -10) return 0u;
    if (e < -6) {
        const uint32_t full = 0x800000u | sig;
        const int sh = 14 - e;  // 21..24
        uint32_t q = full >> sh;
        const uint32_t rem = full & ((1u << sh) - 1u);
        const uint32_t half = 1u << (sh - 1);
        if (rem > half || (rem == half && (q & 1u))) ++q;
        return (q >= 8u) ? 0x08u : uint8_t(q);
    }
    uint32_t q = (u >> 20) & 0x7u;
    const uint32_t rem = u & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (q & 1u))) {
        ++q;
        if (q == 8u) {
            q = 0u;
            ++e;
        }
    }
    const int eb = e + 7;
    if (eb >= 15) {
        const uint8_t sc = uint8_t((15u << 3) | q);
        return (sc & 0x7fu) > 0x7eu ? 0x7eu : sc;
    }
    return uint8_t((eb << 3) | q);
}

inline float e4m3_nonneg_to_f32(uint8_t sc) {
    const uint8_t v = sc & 0x7fu;
    if (v == 0u) return 0.0f;
    const int eb = int((v >> 3) & 0xfu);
    const int m = int(v & 0x7u);
    return (eb == 0) ? std::ldexp(float(m), -9) : std::ldexp(float(8 + m), eb - 10);
}

// Quantize BF16 row-major weights [rows, cols] (cols % 128 == 0) into GGML_NVFP4G (323) using
// the exact rounding/scale rule of load_dense_requant(..., dst_fmt=2), with per-row global F32 scale.
inline std::vector<char> to_nvfp4g_bytes_from_bf16(const std::vector<char> & bf16_bytes, int rows, int cols) {
    CHECK(cols > 0 && (cols % 128) == 0 && rows > 0);
    CHECK(bf16_bytes.size() == size_t(rows) * size_t(cols) * 2u);
    const int nb128 = cols / 128;
    std::vector<char> out(size_t(rows) * size_t(nb128) * 76u, 0);
    std::vector<float> row_f(static_cast<size_t>(cols), 0.0f);
    for (int r = 0; r < rows; ++r) {
        float row_amax = 0.0f;
        for (int c = 0; c < cols; ++c) {
            uint16_t b = 0;
            std::memcpy(&b, bf16_bytes.data() + (size_t(r) * size_t(cols) + size_t(c)) * 2u, 2);
            const float v = bf16_to_f32(b);
            row_f[size_t(c)] = v;
            row_amax = std::max(row_amax, std::fabs(v));
        }
        const float g_s = (row_amax > 0.0f) ? (row_amax / (6.0f * 256.0f)) : 1.0f;
        const float inv_gl = 1.0f / g_s;
        for (int b = 0; b < nb128; ++b) {
            uint8_t * blk = reinterpret_cast<uint8_t *>(out.data()) + (size_t(r) * size_t(nb128) + size_t(b)) * 76u;
            std::memcpy(blk, &g_s, 4);
            for (int sg = 0; sg < 8; ++sg) {
                const int g = b * 8 + sg;
                const float * grp = row_f.data() + size_t(g) * 16u;
                float gm = 0.0f;
                for (int i = 0; i < 16; ++i) gm = std::max(gm, std::fabs(grp[i]));
                const float sf = (gm > 0.0f) ? ((gm * inv_gl) / 6.0f) : 0.0f;
                const uint8_t sc = f32_to_e4m3_nonneg_bits(sf);
                blk[4 + sg] = sc;
                const float step = e4m3_nonneg_to_f32(sc) * g_s;
                const float inv = (step > 0.0f) ? (1.0f / step) : 0.0f;
                auto quant_nib = [](float v) -> uint8_t {
                    const uint8_t sgn = (v < 0.0f) ? 8u : 0u;
                    const float a = std::fabs(v);
                    const uint8_t mag = a >= 5.0f ? 7u : a >= 3.5f ? 6u : a >= 2.5f ? 5u
                                      : a >= 1.75f ? 4u : a >= 1.25f ? 3u : a >= 0.75f ? 2u
                                      : a >= 0.25f ? 1u : 0u;
                    return uint8_t(sgn | mag);
                };
                for (int u = 0; u < 8; ++u) {
                    const uint8_t lo = quant_nib(grp[2 * u] * inv);
                    const uint8_t hi = quant_nib(grp[2 * u + 1] * inv);
                    blk[12 + sg * 8 + u] = uint8_t(lo | (hi << 4));
                }
            }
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

void run_nemochonk_flash_ref_tests(const std::filesystem::path & dir, const std::vector<int32_t> & ids);
#ifdef NEMOCHONK_TEST_CUDA
void run_nemochonk_nvfp4g_parity_test(const std::filesystem::path & dir);
#endif

}  // namespace nemochonk_test
