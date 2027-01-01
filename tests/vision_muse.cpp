// Synthetic Muse-Glimmer-1.5 ViT (window+full attention, axial 2D RoPE +1, bilinear grid_sample
// pos_embed with xy swap, GELU-erf MLP, 2x2 pixel_shuffle, bias-free adapter, projection, weightless
// RMSNorm) GPU vs independent CPU FP32 oracle parity test, plus chunked MuseEngine multimodal
// injection test across rows_ chunk boundaries.
#include "gguf.hpp"
#include "vision.hpp"
#if TQLLM_WITH_CUDA
#include "muse_engine.hpp"
#endif
#include "platform/os_file.hpp"
#include "tools/serve/session.hpp"
#include "tools/serve/vision_expand.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace tqllm;
namespace fs = std::filesystem;

constexpr int kD = 32;
constexpr int kFF = 64;
constexpr int kLayers = 4;  // 0,1,2 window_attention, 3 full_attention
constexpr int kHeads = 2;
constexpr int kPatch = 2;
constexpr int kTemporal = 2;
constexpr int kMerge = 2;
constexpr int kPosH = 4;
constexpr int kPosW = 4;
constexpr int kProjHid = 48;
constexpr int kProj = 128;  // matches MuseEngine H=128 (head_dim=128)
constexpr float kEps = 1e-5f;
constexpr float kRopeTheta = 10000.f;

uint32_t g_rng = 0x51A7BEEFu;
float next_w(float scale = 0.25f) {
    g_rng = g_rng * 1664525u + 1013904223u;
    const int v = int((g_rng >> 16) & 0x7FFFu) - 16384;
    return float(v) * (scale / 16384.f);
}

uint16_t f32_to_bf16_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) return uint16_t((u >> 16) | ((u & 0xFFFFu) ? 0x40u : 0u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

float bf16_round(float v) {
    const uint32_t u = uint32_t(f32_to_bf16_bits(v)) << 16;
    float out;
    std::memcpy(&out, &u, 4);
    return out;
}

template <class T>
void put(std::string & out, T value) {
    out.append(reinterpret_cast<const char *>(&value), sizeof(value));
}

void put_str(std::string & out, const std::string & s) {
    put<uint64_t>(out, s.size());
    out += s;
}

struct SynthVisionWeights {
    std::vector<float> patch_emb;   // [kD, kTemporal * 3 * kPatch * kPatch]
    std::vector<float> pos_emb;     // [kPosH * kPosW, kD]
    std::vector<float> ln_pre_w, ln_pre_b;
    struct Layer {
        std::vector<float> norm1_w, norm1_b;
        std::vector<float> qw, qb, kw, kb, vw, vb, ow, ob;
        std::vector<float> norm2_w, norm2_b;
        std::vector<float> fc1_w, fc1_b, fc2_w, fc2_b;
    };
    std::vector<Layer> layers;
    std::vector<float> ln_post_w, ln_post_b;
    std::vector<float> fc1, fc2, proj;
};

SynthVisionWeights make_vision_weights() {
    g_rng = 0x51A7BEEFu;
    SynthVisionWeights sw;
    auto gen_bf16 = [](size_t n, float scale = 0.25f) {
        std::vector<float> v(n);
        for (float & x : v) x = bf16_round(next_w(scale));
        return v;
    };
    auto gen_norm_w = [](size_t n) {
        std::vector<float> v(n);
        for (float & x : v) x = bf16_round(0.85f + 0.3f * (next_w(1.0f) + 0.5f));
        return v;
    };
    const size_t kk = size_t(kTemporal) * 3u * size_t(kPatch) * size_t(kPatch);
    sw.patch_emb = gen_bf16(size_t(kD) * kk, 0.25f);
    sw.pos_emb = gen_bf16(size_t(kPosH) * size_t(kPosW) * size_t(kD), 0.2f);
    sw.ln_pre_w = gen_norm_w(kD);
    sw.ln_pre_b = gen_bf16(kD, 0.1f);
    sw.layers.resize(kLayers);
    for (auto & L : sw.layers) {
        L.norm1_w = gen_norm_w(kD);
        L.norm1_b = gen_bf16(kD, 0.1f);
        L.qw = gen_bf16(size_t(kD) * size_t(kD), 0.2f);
        L.qb = gen_bf16(kD, 0.05f);
        L.kw = gen_bf16(size_t(kD) * size_t(kD), 0.2f);
        L.kb = gen_bf16(kD, 0.05f);
        L.vw = gen_bf16(size_t(kD) * size_t(kD), 0.2f);
        L.vb = gen_bf16(kD, 0.05f);
        L.ow = gen_bf16(size_t(kD) * size_t(kD), 0.2f);
        L.ob = gen_bf16(kD, 0.05f);
        L.norm2_w = gen_norm_w(kD);
        L.norm2_b = gen_bf16(kD, 0.1f);
        L.fc1_w = gen_bf16(size_t(kFF) * size_t(kD), 0.2f);
        L.fc1_b = gen_bf16(kFF, 0.05f);
        L.fc2_w = gen_bf16(size_t(kD) * size_t(kFF), 0.2f);
        L.fc2_b = gen_bf16(kD, 0.05f);
    }
    sw.ln_post_w = gen_norm_w(kD);
    sw.ln_post_b = gen_bf16(kD, 0.1f);
    sw.fc1 = gen_bf16(size_t(kProjHid) * size_t(kD * kMerge * kMerge), 0.2f);
    sw.fc2 = gen_bf16(size_t(kProjHid) * size_t(kProjHid), 0.2f);
    sw.proj = gen_bf16(size_t(kProj) * size_t(kProjHid), 0.2f);
    return sw;
}

void write_hf_vision_folder(const fs::path & dir, const SynthVisionWeights & sw) {
    fs::create_directories(dir);
    {
        std::ofstream out(dir / "config.json");
        out << "{\n"
            << "  \"model_type\": \"muse_glimmer\",\n"
            << "  \"architectures\": [\"MuseGlimmerForConditionalGeneration\"],\n"
            << "  \"out_hidden_size\": " << (kD * kMerge * kMerge) << ",\n"
            << "  \"projector_hidden_size\": " << kProjHid << ",\n"
            << "  \"projector_hidden_act\": \"gelu\",\n"
            << "  \"text_config\": {\n"
            << "    \"hidden_size\": " << kProj << ",\n"
            << "    \"rms_norm_eps\": " << kEps << "\n"
            << "  },\n"
            << "  \"vision_config\": {\n"
            << "    \"hidden_size\": " << kD << ",\n"
            << "    \"intermediate_size\": " << kFF << ",\n"
            << "    \"num_hidden_layers\": " << kLayers << ",\n"
            << "    \"num_attention_heads\": " << kHeads << ",\n"
            << "    \"patch_size\": " << kPatch << ",\n"
            << "    \"patch_temporal\": " << kTemporal << ",\n"
            << "    \"merge_size\": " << kMerge << ",\n"
            << "    \"pos_emb_height\": " << kPosH << ",\n"
            << "    \"pos_emb_width\": " << kPosW << ",\n"
            << "    \"layer_norm_eps\": " << kEps << ",\n"
            << "    \"hidden_act\": \"gelu\",\n"
            << "    \"rope_parameters\": {\"rope_theta\": " << kRopeTheta << ", \"rope_type\": \"default\"},\n"
            << "    \"layer_types\": [\"window_attention\", \"window_attention\", \"window_attention\", \"full_attention\"]\n"
            << "  }\n"
            << "}\n";
    }
    {
        std::ofstream pp(dir / "preprocessor_config.json");
        pp << "{\n"
           << "  \"image_processor\": {\n"
           << "    \"max_image_tokens\": 4096,\n"
           << "    \"image_mean\": [0.5, 0.5, 0.5],\n"
           << "    \"image_std\": [0.5, 0.5, 0.5]\n"
           << "  }\n"
           << "}\n";
    }
    struct Entry {
        std::string name;
        std::vector<uint64_t> shape;
        std::vector<uint16_t> bf16;
    };
    std::vector<Entry> entries;
    auto add = [&](const std::string & name, std::vector<uint64_t> shape, const std::vector<float> & vals) {
        std::vector<uint16_t> b(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) b[i] = f32_to_bf16_bits(vals[i]);
        entries.push_back({name, std::move(shape), std::move(b)});
    };
    const uint64_t kk = uint64_t(kTemporal) * 3u * uint64_t(kPatch) * uint64_t(kPatch);
    add("model.vision_tower.patch_embedder.patch_embedding.weight", {kD, kk}, sw.patch_emb);
    add("model.vision_tower.patch_embedder.position_embedding_table.weight", {kPosH * kPosW, kD}, sw.pos_emb);
    add("model.vision_tower.ln_pre.weight", {kD}, sw.ln_pre_w);
    add("model.vision_tower.ln_pre.bias", {kD}, sw.ln_pre_b);
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "model.vision_tower.layers." + std::to_string(l) + ".";
        const auto & L = sw.layers[size_t(l)];
        add(p + "norm1.weight", {kD}, L.norm1_w);
        add(p + "norm1.bias", {kD}, L.norm1_b);
        add(p + "attn.q_proj.weight", {kD, kD}, L.qw);
        add(p + "attn.q_proj.bias", {kD}, L.qb);
        add(p + "attn.k_proj.weight", {kD, kD}, L.kw);
        add(p + "attn.k_proj.bias", {kD}, L.kb);
        add(p + "attn.v_proj.weight", {kD, kD}, L.vw);
        add(p + "attn.v_proj.bias", {kD}, L.vb);
        add(p + "attn.proj.weight", {kD, kD}, L.ow);
        add(p + "attn.proj.bias", {kD}, L.ob);
        add(p + "norm2.weight", {kD}, L.norm2_w);
        add(p + "norm2.bias", {kD}, L.norm2_b);
        add(p + "mlp.fc1.weight", {kFF, kD}, L.fc1_w);
        add(p + "mlp.fc1.bias", {kFF}, L.fc1_b);
        add(p + "mlp.fc2.weight", {kD, kFF}, L.fc2_w);
        add(p + "mlp.fc2.bias", {kD}, L.fc2_b);
    }
    add("model.vision_tower.ln_post.weight", {kD}, sw.ln_post_w);
    add("model.vision_tower.ln_post.bias", {kD}, sw.ln_post_b);
    add("model.vision_adapter.fc1.weight", {kProjHid, kD * kMerge * kMerge}, sw.fc1);
    add("model.vision_adapter.fc2.weight", {kProjHid, kProjHid}, sw.fc2);
    add("model.vision_projection.weight", {kProj, kProjHid}, sw.proj);

    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        if (i) hdr += ",";
        const auto & e = entries[i];
        const uint64_t nbytes = uint64_t(e.bf16.size()) * 2u;
        hdr += "\"" + e.name + "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t d = 0; d < e.shape.size(); ++d) {
            if (d) hdr += ",";
            hdr += std::to_string(e.shape[d]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + nbytes) + "]}";
        off += nbytes;
    }
    hdr += "}";
    while (hdr.size() % 8 != 0) hdr.push_back(' ');

    std::ofstream sf(dir / "model.safetensors", std::ios::binary);
    const uint64_t hlen = hdr.size();
    sf.write(reinterpret_cast<const char *>(&hlen), 8);
    sf.write(hdr.data(), std::streamsize(hdr.size()));
    for (const auto & e : entries) {
        sf.write(reinterpret_cast<const char *>(e.bf16.data()), std::streamsize(e.bf16.size() * 2u));
    }
}

void write_gguf_vision_mmproj(const fs::path & path, const SynthVisionWeights & sw) {
    std::string meta, tinfo, data;
    uint64_t n_kv = 0, n_t = 0;

    auto kv_str = [&](const char * k, const char * v) {
        put_str(meta, k); put<uint32_t>(meta, 8); put_str(meta, v); ++n_kv;
    };
    auto kv_u32 = [&](const char * k, uint32_t v) {
        put_str(meta, k); put<uint32_t>(meta, 4); put(meta, v); ++n_kv;
    };
    auto kv_f32 = [&](const char * k, float v) {
        put_str(meta, k); put<uint32_t>(meta, 6); put(meta, v); ++n_kv;
    };
    auto kv_f32_arr = [&](const char * k, const std::vector<float> & arr) {
        put_str(meta, k); put<uint32_t>(meta, 9); put<uint32_t>(meta, 6);
        put<uint64_t>(meta, arr.size());
        for (float v : arr) put(meta, v);
        ++n_kv;
    };

    kv_str("general.architecture", "clip");
    kv_str("clip.projector_type", "muse_glimmer");
    kv_u32("clip.vision.embedding_length", kD);
    kv_u32("clip.vision.feed_forward_length", kFF);
    kv_u32("clip.vision.block_count", kLayers);
    kv_u32("clip.vision.attention.head_count", kHeads);
    kv_u32("clip.vision.patch_size", kPatch);
    kv_u32("clip.vision.patch_temporal", kTemporal);
    kv_u32("clip.vision.spatial_merge_size", kMerge);
    kv_u32("clip.vision.pos_emb_height", kPosH);
    kv_u32("clip.vision.pos_emb_width", kPosW);
    kv_u32("clip.vision.projection_dim", kProj);
    kv_u32("clip.vision.projector_hidden_size", kProjHid);
    kv_f32("clip.vision.attention.layer_norm_epsilon", kEps);
    kv_f32("clip.vision.text_rms_norm_epsilon", kEps);
    kv_f32("clip.vision.rope_theta", kRopeTheta);
    kv_u32("clip.vision.max_image_tokens", 4096);
    kv_f32_arr("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
    kv_f32_arr("clip.vision.image_std", {0.5f, 0.5f, 0.5f});

    auto add_bf16 = [&](const std::string & name, const std::vector<uint64_t> & dims, const std::vector<float> & vals) {
        put_str(tinfo, name);
        put<uint32_t>(tinfo, uint32_t(dims.size()));
        for (uint64_t d : dims) put<uint64_t>(tinfo, d);
        put<uint32_t>(tinfo, 30);  // GGML_BF16
        while (data.size() % 32 != 0) data.push_back(0);
        put<uint64_t>(tinfo, data.size());
        for (float v : vals) put<uint16_t>(data, f32_to_bf16_bits(v));
        ++n_t;
    };

    const uint64_t kk = uint64_t(kTemporal) * 3u * uint64_t(kPatch) * uint64_t(kPatch);
    add_bf16("v.patch_embd.weight", {kk, kD}, sw.patch_emb);
    add_bf16("v.position_embd.weight", {kD, kPosH * kPosW}, sw.pos_emb);
    add_bf16("v.pre_ln.weight", {kD}, sw.ln_pre_w);
    add_bf16("v.pre_ln.bias", {kD}, sw.ln_pre_b);
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        const auto & L = sw.layers[size_t(l)];
        add_bf16(p + "ln1.weight", {kD}, L.norm1_w);
        add_bf16(p + "ln1.bias", {kD}, L.norm1_b);
        add_bf16(p + "attn_q.weight", {kD, kD}, L.qw);
        add_bf16(p + "attn_q.bias", {kD}, L.qb);
        add_bf16(p + "attn_k.weight", {kD, kD}, L.kw);
        add_bf16(p + "attn_k.bias", {kD}, L.kb);
        add_bf16(p + "attn_v.weight", {kD, kD}, L.vw);
        add_bf16(p + "attn_v.bias", {kD}, L.vb);
        add_bf16(p + "attn_out.weight", {kD, kD}, L.ow);
        add_bf16(p + "attn_out.bias", {kD}, L.ob);
        add_bf16(p + "ln2.weight", {kD}, L.norm2_w);
        add_bf16(p + "ln2.bias", {kD}, L.norm2_b);
        add_bf16(p + "ffn_up.weight", {kD, kFF}, L.fc1_w);
        add_bf16(p + "ffn_up.bias", {kFF}, L.fc1_b);
        add_bf16(p + "ffn_down.weight", {kFF, kD}, L.fc2_w);
        add_bf16(p + "ffn_down.bias", {kD}, L.fc2_b);
    }
    add_bf16("v.post_ln.weight", {kD}, sw.ln_post_w);
    add_bf16("v.post_ln.bias", {kD}, sw.ln_post_b);
    add_bf16("mm.fc1.weight", {kD * kMerge * kMerge, kProjHid}, sw.fc1);
    add_bf16("mm.fc2.weight", {kProjHid, kProjHid}, sw.fc2);
    add_bf16("mm.proj.weight", {kProjHid, kProj}, sw.proj);

    std::string out;
    out.append("GGUF", 4);
    put<uint32_t>(out, 3);
    put<uint64_t>(out, n_t);
    put<uint64_t>(out, n_kv);
    out += meta;
    out += tinfo;
    while (out.size() % 32 != 0) out.push_back(0);
    out += data;
    std::ofstream f(path, std::ios::binary);
    f.write(out.data(), std::streamsize(out.size()));
}

// Independent CPU FP32 oracle for Muse-Glimmer-1.5 vision.
std::vector<float> cpu_muse_vision_ref(const SynthVisionWeights & sw, const VisionImage & im,
                                       int & out_nx, int & out_ny) {
    const int pw = im.w / kPatch, ph = im.h / kPatch;
    const int N = pw * ph;
    const int pp = 3 * kPatch * kPatch;
    const int kk = kTemporal * pp;
    const int hd = kD / kHeads;

    // 1. Patch embedding + pos_embed (bilinear grid_sample align_corners=False, padding="zeros", grid_thw[:,[0,2,1]])
    std::vector<float> x(size_t(N) * kD, 0.f);
    auto axis_taps = [](int idx, int size, int side, int tap[2], float w[2]) {
        const float src = (float(idx) + 0.5f) * float(side) / float(size) - 0.5f;
        const int fl = int(std::floor(src));
        for (int k = 0; k < 2; ++k) {
            const int raw = fl + k;
            tap[k] = std::clamp(raw, 0, side - 1);
            float wt = std::max(0.f, 1.f - std::fabs(src - float(raw)));
            if (raw < 0 || raw >= side) wt = 0.f;
            w[k] = wt;
        }
    };
    for (int py = 0; py < ph; ++py) {
        for (int px = 0; px < pw; ++px) {
            const int t = py * pw + px;
            std::vector<float> col(kk);
            for (int c = 0; c < 3; ++c)
                for (int dy = 0; dy < kPatch; ++dy)
                    for (int dx = 0; dx < kPatch; ++dx) {
                        const float val = im.chw[(size_t(c) * im.h + size_t(py * kPatch + dy)) * im.w +
                                                 size_t(px * kPatch + dx)];
                        for (int tp = 0; tp < kTemporal; ++tp)
                            col[(tp * 3 + c) * kPatch * kPatch + dy * kPatch + dx] = val;
                    }
            int ht[2], wt[2];
            float hw[2], ww[2];
            axis_taps(t / ph, pw, kPosH, ht, hw);
            axis_taps(t % ph, ph, kPosW, wt, ww);
            for (int d = 0; d < kD; ++d) {
                double s = 0.0;
                for (int k = 0; k < kk; ++k) s += double(col[size_t(k)]) * double(sw.patch_emb[size_t(d) * kk + size_t(k)]);
                double pe = 0.0;
                for (int i = 0; i < 2; ++i)
                    for (int j = 0; j < 2; ++j)
                        pe += double(hw[i] * ww[j]) *
                              double(sw.pos_emb[(size_t(ht[i]) * kPosW + size_t(wt[j])) * kD + size_t(d)]);
                x[size_t(t) * kD + size_t(d)] = float(s + pe);
            }
        }
    }

    auto layernorm = [](const std::vector<float> & in, const std::vector<float> & w, const std::vector<float> & b,
                        int rows, int dim) {
        std::vector<float> out(size_t(rows) * size_t(dim));
        for (int r = 0; r < rows; ++r) {
            double mean = 0.0;
            for (int d = 0; d < dim; ++d) mean += in[size_t(r) * dim + size_t(d)];
            mean /= double(dim);
            double var = 0.0;
            for (int d = 0; d < dim; ++d) {
                const double diff = in[size_t(r) * dim + size_t(d)] - mean;
                var += diff * diff;
            }
            const double inv = 1.0 / std::sqrt(var / double(dim) + double(kEps));
            for (int d = 0; d < dim; ++d) {
                out[size_t(r) * dim + size_t(d)] =
                    float((double(in[size_t(r) * dim + size_t(d)]) - mean) * inv * double(w[size_t(d)]) + double(b[size_t(d)]));
            }
        }
        return out;
    };

    auto linear = [](const std::vector<float> & in, const std::vector<float> & w, const std::vector<float> * b,
                     int rows, int in_d, int out_d) {
        std::vector<float> out(size_t(rows) * size_t(out_d));
        for (int r = 0; r < rows; ++r) {
            for (int o = 0; o < out_d; ++o) {
                double s = b ? double((*b)[size_t(o)]) : 0.0;
                for (int i = 0; i < in_d; ++i)
                    s += double(in[size_t(r) * in_d + size_t(i)]) * double(w[size_t(o) * in_d + size_t(i)]);
                out[size_t(r) * out_d + size_t(o)] = float(s);
            }
        }
        return out;
    };

    x = layernorm(x, sw.ln_pre_w, sw.ln_pre_b, N, kD);

    // 2. Windowing + axial 2D RoPE (flip(-1)+1)
    std::vector<int> win_idx;
    std::vector<int> cu_win = {0};
    for (int wy = 0; wy < (ph + kPosH - 1) / kPosH; ++wy) {
        for (int wx = 0; wx < (pw + kPosW - 1) / kPosW; ++wx) {
            for (int py = wy * kPosH; py < std::min(ph, (wy + 1) * kPosH); ++py)
                for (int px = wx * kPosW; px < std::min(pw, (wx + 1) * kPosW); ++px)
                    win_idx.push_back(py * pw + px);
            cu_win.push_back(int(win_idx.size()));
        }
    }
    const std::vector<int> cu_full = {0, N};
    std::vector<float> xw(size_t(N) * kD);
    for (int i = 0; i < N; ++i)
        std::copy_n(x.data() + size_t(win_idx[size_t(i)]) * kD, kD, xw.data() + size_t(i) * kD);

    auto apply_axial_rope = [&](std::vector<float> & v) {
        const int half = hd / 2, quarter = hd / 4;
        for (int i = 0; i < N; ++i) {
            const int orig = win_idx[size_t(i)];
            const int py = orig / pw, px = orig % pw;
            const double p0 = double(px + 1), p1 = double(py + 1);
            for (int h = 0; h < kHeads; ++h) {
                float * row = v.data() + size_t(i) * kD + size_t(h * hd);
                for (int j = 0; j < half; ++j) {
                    const double p = (j < quarter) ? p0 : p1;
                    const int e = (j < quarter) ? j : (j - quarter);
                    const double ang = p * std::pow(double(kRopeTheta), -2.0 * double(e) / double(half));
                    const double c = std::cos(ang), s = std::sin(ang);
                    const double a = row[j], b = row[j + half];
                    row[j] = float(a * c - b * s);
                    row[j + half] = float(a * s + b * c);
                }
            }
        }
    };

    for (int l = 0; l < kLayers; ++l) {
        const auto & L = sw.layers[size_t(l)];
        const bool is_full = ((l + 1) % 4 == 0) || (l == kLayers - 1);
        const auto & segs = is_full ? cu_full : cu_win;
        auto xn = layernorm(xw, L.norm1_w, L.norm1_b, N, kD);
        auto q = linear(xn, L.qw, &L.qb, N, kD, kD);
        auto k = linear(xn, L.kw, &L.kb, N, kD, kD);
        auto v = linear(xn, L.vw, &L.vb, N, kD, kD);
        apply_axial_rope(q);
        apply_axial_rope(k);

        std::vector<float> attn(size_t(N) * kD, 0.f);
        const double sc = 1.0 / std::sqrt(double(hd));
        for (size_t s = 0; s + 1 < segs.size(); ++s) {
            const int beg = segs[s], end = segs[s + 1];
            for (int h = 0; h < kHeads; ++h) {
                for (int i = beg; i < end; ++i) {
                    std::vector<double> scores(size_t(end - beg));
                    double mx = -1e30;
                    for (int j = beg; j < end; ++j) {
                        double dot = 0.0;
                        for (int d = 0; d < hd; ++d)
                            dot += double(q[size_t(i) * kD + size_t(h * hd + d)]) *
                                   double(k[size_t(j) * kD + size_t(h * hd + d)]);
                        scores[size_t(j - beg)] = dot * sc;
                        mx = std::max(mx, scores[size_t(j - beg)]);
                    }
                    double sum = 0.0;
                    for (double & sv : scores) { sv = std::exp(sv - mx); sum += sv; }
                    for (int d = 0; d < hd; ++d) {
                        double acc = 0.0;
                        for (int j = beg; j < end; ++j)
                            acc += (scores[size_t(j - beg)] / sum) * double(v[size_t(j) * kD + size_t(h * hd + d)]);
                        attn[size_t(i) * kD + size_t(h * hd + d)] = float(acc);
                    }
                }
            }
        }
        auto ao = linear(attn, L.ow, &L.ob, N, kD, kD);
        for (size_t i = 0; i < xw.size(); ++i) xw[i] += ao[i];

        auto fn = layernorm(xw, L.norm2_w, L.norm2_b, N, kD);
        auto h1 = linear(fn, L.fc1_w, &L.fc1_b, N, kD, kFF);
        for (float & vv : h1) vv = float(0.5 * double(vv) * (1.0 + std::erf(double(vv) * 0.7071067811865475244)));
        auto h2 = linear(h1, L.fc2_w, &L.fc2_b, N, kFF, kD);
        for (size_t i = 0; i < xw.size(); ++i) xw[i] += h2[i];
    }

    // 3. Unwindow -> ln_post -> pixel_shuffle -> adapter -> projection -> perception_emb_norm
    for (int i = 0; i < N; ++i)
        std::copy_n(xw.data() + size_t(i) * kD, kD, x.data() + size_t(win_idx[size_t(i)]) * kD);
    x = layernorm(x, sw.ln_post_w, sw.ln_post_b, N, kD);

    out_nx = pw / kMerge;
    out_ny = ph / kMerge;
    const int n_out = out_nx * out_ny;
    const int m2 = kMerge * kMerge;
    std::vector<float> shuffled(size_t(n_out) * size_t(kD * m2));
    for (int gy = 0; gy < out_ny; ++gy) {
        for (int gx = 0; gx < out_nx; ++gx) {
            const int m = gy * out_nx + gx;
            for (int c = 0; c < kD; ++c)
                for (int dy = 0; dy < kMerge; ++dy)
                    for (int dx = 0; dx < kMerge; ++dx) {
                        const int src_row = (gy * kMerge + dy) * pw + (gx * kMerge + dx);
                        shuffled[size_t(m) * size_t(kD * m2) + size_t(c * m2 + dy * kMerge + dx)] =
                            x[size_t(src_row) * kD + size_t(c)];
                    }
        }
    }
    auto a1 = linear(shuffled, sw.fc1, nullptr, n_out, kD * m2, kProjHid);
    for (float & vv : a1) vv = float(0.5 * double(vv) * (1.0 + std::erf(double(vv) * 0.7071067811865475244)));
    auto a2 = linear(a1, sw.fc2, nullptr, n_out, kProjHid, kProjHid);
    for (float & vv : a2) vv = float(0.5 * double(vv) * (1.0 + std::erf(double(vv) * 0.7071067811865475244)));
    auto pr = linear(a2, sw.proj, nullptr, n_out, kProjHid, kProj);

    for (int r = 0; r < n_out; ++r) {
        double ss = 0.0;
        for (int d = 0; d < kProj; ++d) {
            const double vv = pr[size_t(r) * kProj + size_t(d)];
            ss += vv * vv;
        }
        const double inv = 1.0 / std::sqrt(ss / double(kProj) + double(kEps));
        for (int d = 0; d < kProj; ++d) pr[size_t(r) * kProj + size_t(d)] = float(double(pr[size_t(r) * kProj + size_t(d)]) * inv);
    }
    return pr;
}

#if TQLLM_WITH_CUDA
std::vector<char> encode_bf16_vec(const std::vector<float> & vals) {
    std::vector<char> out(vals.size() * 2u);
    auto * dst = reinterpret_cast<uint16_t *>(out.data());
    for (size_t i = 0; i < vals.size(); ++i) dst[i] = f32_to_bf16_bits(vals[i]);
    return out;
}

std::vector<char> encode_f32_vec(const std::vector<float> & vals) {
    std::vector<char> out(vals.size() * sizeof(float));
    std::memcpy(out.data(), vals.data(), out.size());
    return out;
}

std::vector<float> det_vals(size_t n, uint32_t seed, float scale) {
    std::vector<float> out(n);
    uint32_t x = seed * 2654435761u + 17u;
    for (size_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        out[i] = (float(x & 0xffffu) / 32768.0f - 1.0f) * scale;
    }
    return out;
}
#endif

struct GgufMemBuilder {
    struct TensorEntry {
        std::string name;
        std::vector<uint64_t> ne;
        uint32_t type = GGML_BF16;
        std::vector<char> bytes;
    };
    std::string kv_buf;
    uint64_t n_kv = 0;
    std::vector<TensorEntry> tensors;

    void kv_str(const std::string & k, const std::string & v) {
        put_str(kv_buf, k); put<uint32_t>(kv_buf, 8u); put_str(kv_buf, v); ++n_kv;
    }
    void kv_u32(const std::string & k, uint32_t v) {
        put_str(kv_buf, k); put<uint32_t>(kv_buf, 4u); put<uint32_t>(kv_buf, v); ++n_kv;
    }
    void kv_f32(const std::string & k, float v) {
        put_str(kv_buf, k); put<uint32_t>(kv_buf, 6u); put<float>(kv_buf, v); ++n_kv;
    }
    void kv_u32s(const std::string & k, const std::vector<uint32_t> & v) {
        put_str(kv_buf, k); put<uint32_t>(kv_buf, 9u); put<uint32_t>(kv_buf, 4u);
        put<uint64_t>(kv_buf, v.size());
        for (uint32_t x : v) put<uint32_t>(kv_buf, x);
        ++n_kv;
    }
    void kv_i32s(const std::string & k, const std::vector<int32_t> & v) {
        put_str(kv_buf, k); put<uint32_t>(kv_buf, 9u); put<uint32_t>(kv_buf, 5u);
        put<uint64_t>(kv_buf, v.size());
        for (int32_t x : v) put<int32_t>(kv_buf, x);
        ++n_kv;
    }
    void kv_strs(const std::string & k, const std::vector<std::string> & v) {
        put_str(kv_buf, k); put<uint32_t>(kv_buf, 9u); put<uint32_t>(kv_buf, 8u);
        put<uint64_t>(kv_buf, v.size());
        for (const auto & s : v) put_str(kv_buf, s);
        ++n_kv;
    }
    void add_tensor(const std::string & name, std::vector<uint64_t> ne, uint32_t type, std::vector<char> bytes) {
        tensors.push_back({name, std::move(ne), type, std::move(bytes)});
    }
    void write_to(const fs::path & path) const {
        std::string ti;
        std::vector<uint64_t> offsets;
        uint64_t cur = 0;
        for (const auto & t : tensors) {
            cur = (cur + 31u) & ~31ULL;
            offsets.push_back(cur);
            cur += t.bytes.size();
        }
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto & t = tensors[i];
            put_str(ti, t.name);
            put<uint32_t>(ti, uint32_t(t.ne.size()));
            for (uint64_t d : t.ne) put<uint64_t>(ti, d);
            put<uint32_t>(ti, t.type);
            put<uint64_t>(ti, offsets[i]);
        }
        std::string hdr;
        hdr.append("GGUF", 4);
        put<uint32_t>(hdr, 3u);
        put<uint64_t>(hdr, tensors.size());
        put<uint64_t>(hdr, n_kv);
        hdr += kv_buf;
        hdr += ti;
        const size_t pad0 = ((hdr.size() + 31u) & ~31u) - hdr.size();
        hdr.append(pad0, '\0');

        std::ofstream f(path, std::ios::binary);
        f.write(hdr.data(), std::streamsize(hdr.size()));
        uint64_t written = 0;
        for (size_t i = 0; i < tensors.size(); ++i) {
            const uint64_t pad = offsets[i] - written;
            if (pad > 0) {
                std::vector<char> z(size_t(pad), '\0');
                f.write(z.data(), std::streamsize(pad));
                written += pad;
            }
            f.write(tensors[i].bytes.data(), std::streamsize(tensors[i].bytes.size()));
            written += tensors[i].bytes.size();
        }
    }
};

int fails = 0;
void check(bool cond, const char * msg) {
    std::printf("%s %s\n", cond ? "PASS" : "FAIL", msg);
    if (!cond) ++fails;
}

#if TQLLM_WITH_CUDA
void test_chunked_muse_engine_injection(const fs::path & base, const std::vector<float> & vis_emb,
                                        int nx, int ny, cudaStream_t st) {
    // Build a synthetic Muse-Glimmer GGUF with H=128, NH=1, NKV=1, HD=128, FF=256, L=2, context=1536.
    // Rows 100..100+nt-1 of token_embd are normalized to unit RMS so rms_scaleless(row) == row!
    // Comparing:
    //   (A) text-only run on tokens [100..100+nt-1] spanning chunk boundary rows_ (=1024), vs
    //   (B) multimodal run with placeholder token 5 at [1018..1018+nt) + set_prompt_images(vis_emb)
    // verifies exact chunked-prefill image span slicing and FP32->BF16 injection!
    constexpr uint32_t kH = 128, kFFm = 256, kLm = 2, kNH = 1, kNKV = 1, kHD = 128, kV = 256;
    constexpr uint32_t kCtx = 1536;
    const int nt = nx * ny;

    std::vector<float> emb = det_vals(size_t(kV) * kH, 11u, 0.25f);
    for (int r = 0; r < nt; ++r) {
        const uint32_t tok_id = uint32_t(100 + r);
        for (uint32_t d = 0; d < kH; ++d) {
            emb[size_t(tok_id) * kH + d] = bf16_round(vis_emb[size_t(r) * kProj + d]);
        }
    }

    GgufMemBuilder b;
    b.kv_str("general.architecture", "muse-glimmer");
    b.kv_u32("muse-glimmer.vocab_size", kV);
    b.kv_u32("muse-glimmer.context_length", kCtx);
    b.kv_u32("muse-glimmer.embedding_length", kH);
    b.kv_u32("muse-glimmer.feed_forward_length", kFFm);
    b.kv_u32("muse-glimmer.block_count", kLm);
    b.kv_u32("muse-glimmer.attention.head_count", kNH);
    b.kv_u32("muse-glimmer.attention.head_count_kv", kNKV);
    b.kv_u32("muse-glimmer.attention.key_length", kHD);
    b.kv_u32("muse-glimmer.attention.value_length", kHD);
    b.kv_u32("muse-glimmer.rope.dimension_count", kHD);
    b.kv_f32("muse-glimmer.rope.freq_base", 500000.0f);
    b.kv_f32("muse-glimmer.rope.freq_base_swa", 500000.0f);
    b.kv_u32("muse-glimmer.rope.interleaved", 0u);
    b.kv_f32("muse-glimmer.attention.layer_norm_rms_epsilon", kEps);
    b.kv_f32("muse-glimmer.post_norm_eps", 1e-8f);
    b.kv_u32("muse-glimmer.attention.sliding_window", 2048u);
    b.kv_u32s("muse-glimmer.attention.sliding_window_pattern", {1u, 0u});
    b.kv_f32("muse-glimmer.logit_scale", 0.5f);
    b.kv_f32("muse-glimmer.final_logit_softcapping", 20.0f);

    std::vector<std::string> toks(kV);
    std::vector<int32_t> ttypes(kV, 1);
    for (uint32_t i = 0; i < kV; ++i) toks[i] = "t" + std::to_string(i);
    b.kv_str("tokenizer.ggml.model", "gpt2");
    b.kv_str("tokenizer.ggml.pre", "llama4");
    b.kv_strs("tokenizer.ggml.tokens", toks);
    b.kv_i32s("tokenizer.ggml.token_type", ttypes);
    b.kv_strs("tokenizer.ggml.merges", {});
    b.kv_u32("tokenizer.ggml.bos_token_id", 1u);
    b.kv_u32("tokenizer.ggml.eos_token_id", 2u);

    b.add_tensor("token_embd.weight", {kH, kV}, GGML_BF16, encode_bf16_vec(emb));
    b.add_tensor("output_norm.weight", {kH}, GGML_F32, encode_f32_vec(std::vector<float>(kH, 1.0f)));
    b.add_tensor("output.weight", {kH, kV}, GGML_BF16, encode_bf16_vec(det_vals(size_t(kV) * kH, 22u, 0.2f)));

    for (uint32_t l = 0; l < kLm; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        b.add_tensor(p + "attn_norm.weight", {kH}, GGML_F32, encode_f32_vec(std::vector<float>(kH, 1.0f)));
        b.add_tensor(p + "attn_post_norm.weight", {kH}, GGML_F32, encode_f32_vec(std::vector<float>(kH, 1.0f)));
        b.add_tensor(p + "ffn_norm.weight", {kH}, GGML_F32, encode_f32_vec(std::vector<float>(kH, 1.0f)));
        b.add_tensor(p + "ffn_post_norm.weight", {kH}, GGML_F32, encode_f32_vec(std::vector<float>(kH, 1.0f)));
        b.add_tensor(p + "attn_q_norm.weight", {kHD}, GGML_F32, encode_f32_vec(std::vector<float>(kHD, 3.87f)));
        b.add_tensor(p + "attn_k_norm.weight", {kHD}, GGML_F32, encode_f32_vec(std::vector<float>(kHD, 1.0f)));
        b.add_tensor(p + "attn_q.weight", {kH, kH}, GGML_BF16, encode_bf16_vec(det_vals(kH * kH, 100u + l, 0.1f)));
        b.add_tensor(p + "attn_k.weight", {kH, kH}, GGML_BF16, encode_bf16_vec(det_vals(kH * kH, 200u + l, 0.1f)));
        b.add_tensor(p + "attn_v.weight", {kH, kH}, GGML_BF16, encode_bf16_vec(det_vals(kH * kH, 300u + l, 0.1f)));
        b.add_tensor(p + "attn_gate.weight", {kH, kH}, GGML_BF16, encode_bf16_vec(det_vals(kH * kH, 400u + l, 0.1f)));
        b.add_tensor(p + "attn_output.weight", {kH, kH}, GGML_BF16, encode_bf16_vec(det_vals(kH * kH, 500u + l, 0.1f)));
        b.add_tensor(p + "ffn_gate.weight", {kH, kFFm}, GGML_BF16, encode_bf16_vec(det_vals(kH * kFFm, 600u + l, 0.1f)));
        b.add_tensor(p + "ffn_up.weight", {kH, kFFm}, GGML_BF16, encode_bf16_vec(det_vals(kH * kFFm, 700u + l, 0.1f)));
        b.add_tensor(p + "ffn_down.weight", {kFFm, kH}, GGML_BF16, encode_bf16_vec(det_vals(kFFm * kH, 800u + l, 0.1f)));
    }

    const fs::path gguf_path = base / "muse_mm_test.gguf";
    b.write_to(gguf_path);
    const GgufFile gf = gguf_open(gguf_path.string());
    auto eng = make_muse_engine_gguf(gf, gguf_path.string(), kCtx, "", "", false, {}, {}, false, 1, /*embed_host=*/0);
    check(eng->memory_report().placed_embed == 0u &&
          eng->memory_report().placeable_embed == size_t(kV) * size_t(kH) * 2u,
          "vision MuseEngine --embed-host off keeps embeddings in VRAM");

    // Upload vis_emb to device
    float * d_vis = nullptr;
    if (cudaMalloc(&d_vis, vis_emb.size() * sizeof(float)) != cudaSuccess) throw std::runtime_error("cudaMalloc failed");
    cudaMemcpyAsync(d_vis, vis_emb.data(), vis_emb.size() * sizeof(float), cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);

    // Validation checks on set_prompt_images
    bool threw_overlap = false;
    try {
        eng->set_prompt_images({{10u, nx, ny, d_vis, 1u},
                                {15u, nx, ny, d_vis, 2u}});
    } catch (const std::invalid_argument &) {
        threw_overlap = true;
    }
    check(threw_overlap, "MuseEngine::set_prompt_images rejects overlapping spans");

    bool threw_oob = false;
    try {
        eng->set_prompt_images({{kCtx - 2u, nx, ny, d_vis, 3u}});
    } catch (const std::invalid_argument &) {
        threw_oob = true;
    }
    check(threw_oob, "MuseEngine::set_prompt_images rejects out-of-context span");

    // Prompt of length 1060 (> 1024 rows_ chunk) with image placed at [1018, 1018 + nt) straddling 1024!
    constexpr uint32_t kImgAt = 1018;
    constexpr uint32_t kPromptLen = 1060;
    std::vector<uint32_t> text_prompt(kPromptLen);
    std::vector<uint32_t> mm_prompt(kPromptLen);
    for (uint32_t i = 0; i < kPromptLen; ++i) {
        const uint32_t t = 10u + (i % 50u);
        text_prompt[i] = t;
        mm_prompt[i] = t;
    }
    for (int r = 0; r < nt; ++r) {
        text_prompt[kImgAt + uint32_t(r)] = uint32_t(100 + r);  // exact unit-RMS embedding row
        mm_prompt[kImgAt + uint32_t(r)] = 5u;                   // placeholder token ID
    }

    auto read_logits = [&]() {
        std::vector<float> out(kV);
        cudaMemcpyAsync(out.data(), eng->logits(), kV * sizeof(float), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        return out;
    };

    // Reference A: text-only with embedded image rows
    eng->set_prompt_images({});
    eng->spec_begin(text_prompt, 1, 0);
    const std::vector<float> ref_logits = read_logits();
    (void)eng->spec_finish(nullptr);

    // Control C: placeholder token 5 without set_prompt_images (must differ!)
    eng->spec_begin(mm_prompt, 1, 0);
    const std::vector<float> no_img_logits = read_logits();
    (void)eng->spec_finish(nullptr);

    // Test B: multimodal run with set_prompt_images straddling chunk boundary 1024
    const std::vector<Engine::PromptImage> spans = {{kImgAt, nx, ny, d_vis, 42u}};
    check(eng->prefix_reuse(0, mm_prompt, spans) == 0u, "prefix_reuse returns 0 when images non-empty");
    check(!eng->share_kept(mm_prompt, spans), "share_kept returns false when images non-empty");

    eng->set_prompt_images(spans);
    eng->spec_begin(mm_prompt, 1, 0);
    const std::vector<float> mm_logits = read_logits();
    (void)eng->spec_finish(nullptr);

    double max_mm_diff = 0.0, max_ctrl_diff = 0.0;
    for (uint32_t i = 0; i < kV; ++i) {
        max_mm_diff = std::max(max_mm_diff, std::abs(double(ref_logits[i]) - double(mm_logits[i])));
        max_ctrl_diff = std::max(max_ctrl_diff, std::abs(double(ref_logits[i]) - double(no_img_logits[i])));
    }
    std::printf("muse chunked injection (span %u..%u across 1024): mm_diff=%.6f ctrl_diff=%.6f\n",
                kImgAt, kImgAt + uint32_t(nt), max_mm_diff, max_ctrl_diff);
    check(max_mm_diff < 2e-2, "chunked MuseEngine image injection matches embedded-row reference");
    check(max_ctrl_diff > 1e-3, "placeholder without image injection differs from image run");

    // Host-RAM token embedding parity on the vision path (#358): bit-exact logits & greedy decode across chunk boundary.
    {
        auto eng_host = make_muse_engine_gguf(gf, gguf_path.string(), kCtx, "", "", false, {}, {}, false, 1, /*embed_host=*/1);
        check(eng_host->memory_report().placed_embed == size_t(kV) * size_t(kH) * 2u &&
              eng_host->memory_report().placeable_embed == 0u,
              "vision MuseEngine --embed-host on reports host embedding bytes");
        eng->set_ignore_eos(true);
        eng_host->set_ignore_eos(true);
        eng->set_prompt_images(spans);
        eng_host->set_prompt_images(spans);
        eng->spec_begin(mm_prompt, 8, 0);
        eng_host->spec_begin(mm_prompt, 8, 0);
        const std::vector<float> mm_lg_gpu = read_logits();
        std::vector<float> mm_lg_host(kV);
        cudaMemcpyAsync(mm_lg_host.data(), eng_host->logits(), kV * sizeof(float), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        while (eng->spec_advance()) {}
        while (eng_host->spec_advance()) {}
        const auto mm_out_gpu = eng->spec_finish(nullptr);
        const auto mm_out_host = eng_host->spec_finish(nullptr);
        double max_host_diff = 0.0;
        bool finite_ok = true;
        for (uint32_t i = 0; i < kV; ++i) {
            if (!std::isfinite(mm_lg_gpu[i]) || !std::isfinite(mm_lg_host[i])) finite_ok = false;
            max_host_diff = std::max(max_host_diff, std::abs(double(mm_lg_gpu[i]) - double(mm_lg_host[i])));
        }
        std::printf("muse chunked vision --embed-host on vs GPU: max_diff=%.9f tokens_eq=%d\n",
                    max_host_diff, int(mm_out_gpu == mm_out_host));
        check(finite_ok && max_host_diff == 0.0 && mm_out_gpu == mm_out_host,
              "chunked MuseEngine vision prefill + decode is bit-exact with --embed-host on");
    }

    cudaFree(d_vis);
}
#endif

std::string make_bmp_data_uri(int w, int h) {
    const int row_stride = (w * 3 + 3) & ~3;
    const uint32_t pix_bytes = uint32_t(row_stride) * uint32_t(h);
    const uint32_t file_bytes = 54u + pix_bytes;
    std::vector<uint8_t> bmp(file_bytes, 0);
    bmp[0] = 'B'; bmp[1] = 'M';
    auto wr32 = [&](size_t off, uint32_t v) { std::memcpy(bmp.data() + off, &v, 4); };
    auto wr16 = [&](size_t off, uint16_t v) { std::memcpy(bmp.data() + off, &v, 2); };
    wr32(2, file_bytes);
    wr32(10, 54);
    wr32(14, 40);
    wr32(18, uint32_t(w));
    wr32(22, uint32_t(h));
    wr16(26, 1);
    wr16(28, 24);
    wr32(34, pix_bytes);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const size_t o = 54u + size_t(y) * size_t(row_stride) + size_t(x) * 3u;
            bmp[o + 0] = uint8_t((x * 13) & 255);
            bmp[o + 1] = uint8_t((y * 29) & 255);
            bmp[o + 2] = uint8_t(((x + y) * 17) & 255);
        }
    static const char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string uri = "data:image/bmp;base64,";
    for (size_t i = 0; i < bmp.size(); i += 3) {
        const uint32_t a = bmp[i];
        const uint32_t b = (i + 1 < bmp.size()) ? bmp[i + 1] : 0u;
        const uint32_t c = (i + 2 < bmp.size()) ? bmp[i + 2] : 0u;
        const uint32_t t = (a << 16) | (b << 8) | c;
        uri.push_back(kB64[(t >> 18) & 63u]);
        uri.push_back(kB64[(t >> 12) & 63u]);
        uri.push_back((i + 1 < bmp.size()) ? kB64[(t >> 6) & 63u] : '=');
        uri.push_back((i + 2 < bmp.size()) ? kB64[t & 63u] : '=');
    }
    return uri;
}

void test_muse_vision_expand(const std::string & model_dir, cudaStream_t st) {
    tqserve::Vision vis;
    vis.stream = st;
    vis.enc = VisionEncoder::load(model_dir, st);
    vis.start_id = 200080u;
    vis.end_id = 200081u;
    vis.pad_id = 200092u;
    auto * saved = tqserve::vision();
    tqserve::vision() = &vis;

    const std::string uri = make_bmp_data_uri(20, 12);
    // 1. Jinja path: single <|patch|> -> <|image_start|> + 15*<|patch|> + <|image_end|>
    {
        std::vector<uint32_t> prompt = {10u, 200092u, 20u};
        tqserve::PreparedImages imgs;
        const std::string err = tqserve::expand_image_urls({uri}, prompt, imgs);
        check(err.empty(), "expand_image_urls succeeds for Muse <|patch|>");
        check(imgs.spans.size() == 1 && imgs.spans[0].nx == 5 && imgs.spans[0].ny == 3 &&
              imgs.spans[0].at == 2u,
              "expand_image_urls aligns span after inserted <|image_start|>");
        check(prompt.size() == 19u && prompt[0] == 10u && prompt[1] == 200080u &&
              prompt[17] == 200081u && prompt[18] == 20u,
              "expand_image_urls wraps <|patch|> with <|image_start|> and <|image_end|>");
        bool all_patches = true;
        for (size_t i = 2; i < 17; ++i) all_patches = all_patches && (prompt[i] == 200092u);
        check(all_patches, "expand_image_urls inserts nx*ny <|patch|> tokens");
    }
    // 2. Pre-wrapped path: <|image_start|><|patch|><|image_end|> does not double-wrap
    {
        std::vector<uint32_t> prompt = {10u, 200080u, 200092u, 200081u, 20u};
        tqserve::PreparedImages imgs;
        const std::string err = tqserve::expand_image_urls({uri}, prompt, imgs);
        check(err.empty() && imgs.spans.size() == 1 && imgs.spans[0].at == 2u && prompt.size() == 19u &&
              prompt[1] == 200080u && prompt[17] == 200081u,
              "expand_image_urls preserves existing <|image_start|>/<|image_end|> without double wrapping");
    }
    tqserve::vision() = saved;
}

void test_muse_channels_parsing(const fs::path & base) {
    // Build a tiny Muse tokenizer GGUF with channel special tokens and test finish() + StreamWriter.
    constexpr uint32_t kStart = 10, kMsg = 11, kEom = 12, kEot = 13, kPatch = 14;
    constexpr uint32_t kToEq = 15, kSelf = 16, kUser = 17, kAssistant = 18;
    constexpr uint32_t kThink1 = 19, kThink2 = 20, kAns1 = 21, kAns2 = 22;
    constexpr uint32_t kV = 32;

    std::vector<std::string> toks(kV);
    std::vector<int32_t> ttypes(kV, 1);
    for (uint32_t i = 0; i < kV; ++i) toks[i] = "tok" + std::to_string(i);
    toks[kStart] = "<|start|>";       ttypes[kStart] = 3;
    toks[kMsg] = "<|message|>";       ttypes[kMsg] = 3;
    toks[kEom] = "<|eom|>";           ttypes[kEom] = 3;
    toks[kEot] = "<|eot|>";           ttypes[kEot] = 3;
    toks[kPatch] = "<|patch|>";       ttypes[kPatch] = 3;
    toks[kToEq] = "\xC4\xA0to=";
    toks[kSelf] = "self";
    toks[kUser] = "user";
    toks[kAssistant] = "assistant";
    toks[kThink1] = "Red";
    toks[kThink2] = "\xC4\xA0stripes.";
    toks[kAns1] = "It\xC4\xA0is";
    toks[kAns2] = "\xC4\xA0rainbow.";

    GgufMemBuilder b;
    b.kv_str("general.architecture", "muse-glimmer");
    b.kv_str("tokenizer.ggml.model", "gpt2");
    b.kv_str("tokenizer.ggml.pre", "llama4");
    b.kv_strs("tokenizer.ggml.tokens", toks);
    b.kv_i32s("tokenizer.ggml.token_type", ttypes);
    b.kv_strs("tokenizer.ggml.merges", {});
    b.kv_u32("tokenizer.ggml.bos_token_id", 1u);
    b.kv_u32("tokenizer.ggml.eos_token_id", 2u);
    b.kv_u32("tokenizer.ggml.eot_token_id", kEot);
    const fs::path tok_path = base / "muse_channels_tok.gguf";
    b.write_to(tok_path);

    Tokenizer tok;
    tok.load(tok_path.string());
    check(!tok.is_eog(kEom) && tok.is_eog(kEot), "muse_channels: <|eom|> is not EOG, <|eot|> is EOG");

    auto & so = tqserve::serve_options();
    const bool saved_mc = so.muse_channels;
    const std::string saved_open = so.think_open;
    const std::string saved_close = so.think_close;
    const std::string saved_to = so.think_off;
    so.muse_channels = true;
    so.think_open.clear();
    so.think_close.clear();
    so.think_off = " to=user<|message|>";

    // 1. Non-streaming finish(): to=self -> <|eom|> -> <|start|>assistant to=user<|message|> -> answer -> <|eot|>
    const std::vector<uint32_t> gen_thinking = {
        kToEq, kSelf, kMsg, kThink1, kThink2, kEom,
        kStart, kAssistant, kToEq, kUser, kMsg, kAns1, kAns2, kEot
    };
    {
        tqserve::ChatRequest req;
        req.thinking = true;
        req.max_tokens = 64;
        tqserve::DecodeResult res;
        tqserve::finish(tok, req, gen_thinking, res);
        check(res.think_opened && res.think_closed, "muse_channels finish(): think_opened and think_closed set");
        check(res.reasoning == "Red stripes.", "muse_channels finish(): reasoning extracted from to=self");
        check(res.text == "It is rainbow.", "muse_channels finish(): text extracted from to=user");
        check(res.finish_reason == "stop", "muse_channels finish(): stopped on <|eot|>");
    }

    // 2. Streaming StreamWriter: incremental update() matches non-streaming finish() with no header leakage
    {
        tqserve::ChatRequest req;
        req.thinking = true;
        req.max_tokens = 64;
        std::vector<std::string> chunks;
        tqserve::StreamWriter sw(tok, req, "muse", [&](const std::string & s) {
            chunks.push_back(s);
            return true;
        });
        std::vector<uint32_t> pref;
        for (uint32_t id : gen_thinking) {
            pref.push_back(id);
            check(sw.update(pref), "muse_channels StreamWriter::update succeeds");
        }
        tqserve::DecodeResult fin;
        tqserve::finish(tok, req, gen_thinking, fin);
        check(sw.close(fin), "muse_channels StreamWriter::close succeeds");

        std::string streamed_r, streamed_c;
        for (const auto & ch : chunks) {
            if (ch.rfind("data: {", 0) != 0) continue;
            const auto j = parse_json(ch.substr(6));
            const auto * cs = j.get("choices");
            if (!cs || cs->arr.empty()) continue;
            const auto * d = cs->arr[0].get("delta");
            if (!d) continue;
            if (const auto * rc = d->get("reasoning_content"); rc && rc->kind == Json::String) streamed_r += rc->str;
            if (const auto * ct = d->get("content"); ct && ct->kind == Json::String) streamed_c += ct->str;
        }
        check(streamed_r == "Red stripes.", "muse_channels StreamWriter: streamed reasoning_content exact");
        check(streamed_c == "It is rainbow.", "muse_channels StreamWriter: streamed content exact without header leak");
    }

    // 3. Direct to=user (think_off): no <|message|> in generated tokens -> direct text
    {
        tqserve::ChatRequest req;
        req.thinking = false;
        req.max_tokens = 64;
        tqserve::DecodeResult res;
        tqserve::finish(tok, req, {kAns1, kAns2, kEot}, res);
        check(!res.think_opened && res.reasoning.empty() && res.text == "It is rainbow.",
              "muse_channels think_off: direct to=user output goes to text");
    }

    so.muse_channels = saved_mc;
    so.think_open = saved_open;
    so.think_close = saved_close;
    so.think_off = saved_to;
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("SKIP vision-muse (no CUDA device)\n");
        return 77;
    }

    const fs::path base = fs::temp_directory_path() / ("tqllm_vis_muse_" + std::to_string(os::process_id()));
    fs::remove_all(base);
    fs::create_directories(base);

    const SynthVisionWeights sw = make_vision_weights();
    const fs::path hf_dir = base / "hf";
    const fs::path gguf_path = base / "mmproj.gguf";
    write_hf_vision_folder(hf_dir, sw);
    write_gguf_vision_mmproj(gguf_path, sw);

    check(has_muse_embedded_vision(hf_dir.string()), "has_muse_embedded_vision detects HF folder");
    check(!has_muse_embedded_vision(gguf_path.string()), "has_muse_embedded_vision ignores GGUF file");

    cudaStream_t st = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) return 1;

    // Non-square 20x12 image -> pw=10, ph=6 (larger than 4x4 window -> 6 windows), nx=5, ny=3 -> 15 tokens.
    const int W = 20, H = 12;
    std::vector<uint8_t> rgb(size_t(W) * size_t(H) * 3u);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t i = (size_t(y) * size_t(W) + size_t(x)) * 3u;
            rgb[i + 0] = uint8_t((x * 19 + y * 11) & 255);
            rgb[i + 1] = uint8_t((x * 7 + y * 23 + 40) & 255);
            rgb[i + 2] = uint8_t((x * 13 + y * 17 + 90) & 255);
        }
    }

#if TQLLM_WITH_CUDA
    std::vector<float> last_emb;
    int last_nx = 0, last_ny = 0;
#endif

    auto verify_loader = [&](const char * label, const std::string & path) {
        auto enc = VisionEncoder::load(path, st);
        check(enc->embd() == kProj, "encoder embd == text hidden size");
        check(enc->align() == kPatch * kMerge, "encoder align == patch * merge");
        check(std::string(enc->pad_token()) == "<|patch|>", "pad_token is <|patch|>");
        check(enc->image_start_token() && std::string(enc->image_start_token()) == "<|image_start|>",
              "image_start_token is <|image_start|>");
        check(enc->image_end_token() && std::string(enc->image_end_token()) == "<|image_end|>",
              "image_end_token is <|image_end|>");

        const VisionImage im = enc->preprocess(rgb.data(), W, H);
        check(im.w == W && im.h == H, "preprocess preserves aligned 20x12 grid");

        int ref_nx = 0, ref_ny = 0;
        const std::vector<float> ref = cpu_muse_vision_ref(sw, im, ref_nx, ref_ny);
        check(ref_nx == 5 && ref_ny == 3, "expected 5x3 output grid");

        int make_room_calls = 0;
        size_t make_room_need = 0;
        int nx = 0, ny = 0;
        const float * d_out = enc->encode(im, nx, ny, [&](size_t need, size_t) {
            ++make_room_calls;
            make_room_need = need;
        });
        check(make_room_calls == 1 && make_room_need == enc->encode_bytes(im), "make_room invoked with encode_bytes()");
        check(nx == ref_nx && ny == ref_ny, "encode returns 5x3 grid");

        std::vector<float> got(size_t(nx) * size_t(ny) * size_t(kProj));
        check(cudaMemcpyAsync(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
              cudaStreamSynchronize(st) == cudaSuccess,
              "D2H copy of Muse vision embeddings succeeded");

        double max_abs = 0.0;
        double dot = 0.0, n_ref = 0.0, n_got = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            max_abs = std::max(max_abs, std::abs(double(ref[i]) - double(got[i])));
            dot += double(ref[i]) * double(got[i]);
            n_ref += double(ref[i]) * double(ref[i]);
            n_got += double(got[i]) * double(got[i]);
        }
        const double cos_sim = dot / (std::sqrt(n_ref) * std::sqrt(n_got));
        std::printf("vision-muse [%s]: max_abs=%.6f cos_sim=%.8f\n", label, max_abs, cos_sim);
        check(max_abs < 3e-2 && cos_sim > 0.9999, "GPU Muse vision embeddings match CPU FP32 oracle");

        // Verify smart_resize + set_token_limits on unaligned 47x29 image
        enc->set_token_limits(1, 6);
        std::vector<uint8_t> big_rgb(47u * 29u * 3u, 128);
        const VisionImage capped = enc->preprocess(big_rgb.data(), 47, 29);
        const int tok_cnt = (capped.w / enc->align()) * (capped.h / enc->align());
        check(capped.w % enc->align() == 0 && capped.h % enc->align() == 0 && tok_cnt >= 1 && tok_cnt <= 6,
              "smart_resize aligns unaligned dimensions and respects max_image_tokens");

#if TQLLM_WITH_CUDA
        last_emb = std::move(got);
        last_nx = nx;
        last_ny = ny;
#endif
    };

    verify_loader("native-hf", hf_dir.string());
    verify_loader("clip-gguf", gguf_path.string());

    {   // 66 x 64 = 4224 patches: the MLP runs in two row blocks (4096 + 128)
        const int bw = 66 * kPatch, bh = 64 * kPatch;
        std::vector<uint8_t> big(size_t(bw) * size_t(bh) * 3u);
        for (size_t i = 0; i < big.size(); ++i) big[i] = uint8_t((i * 37u + i / size_t(bw * 3) * 11u) & 255u);
        auto enc = VisionEncoder::load(gguf_path.string(), st);
        const VisionImage im = enc->preprocess(big.data(), bw, bh);
        check(im.w == bw && im.h == bh, "preprocess keeps the 66 x 64 patch grid");
        int ref_nx = 0, ref_ny = 0, nx = 0, ny = 0;
        const std::vector<float> ref = cpu_muse_vision_ref(sw, im, ref_nx, ref_ny);
        const float * d_out = enc->encode(im, nx, ny);
        check(nx == ref_nx && ny == ref_ny && ref.size() == size_t(nx) * size_t(ny) * size_t(kProj), "33 x 32 output grid");
        std::vector<float> got(ref.size());
        check(cudaMemcpyAsync(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
              cudaStreamSynchronize(st) == cudaSuccess, "copy of the large image's embeddings");
        double max_abs = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) max_abs = std::max(max_abs, std::abs(double(ref[i]) - double(got[i])));
        std::printf("vision-muse [4224 patches]: max_abs=%.6f\n", max_abs);
        check(max_abs < 3e-2, "an image in two MLP row blocks matches the CPU FP32 oracle");
        // past one MLP block a patch may add no FF-wide rows and no second copy of the input: 5683 bytes before, 5267 now
        VisionImage twice = im;
        twice.h *= 2;
        const size_t per_patch = (enc->encode_bytes(twice) - enc->encode_bytes(im)) / size_t(66 * 64);
        std::printf("vision-muse: %zu bytes per patch\n", per_patch);
        check(per_patch < 5500u, "large images: the MLP and input buffers do not grow with the image");
    }

#if TQLLM_WITH_CUDA
    test_chunked_muse_engine_injection(base, last_emb, last_nx, last_ny, st);
#endif
    test_muse_vision_expand(hf_dir.string(), st);
    test_muse_channels_parsing(base);

    cudaStreamDestroy(st);
    fs::remove_all(base);
    if (fails) std::printf("vision-muse: %d FAILED\n", fails);
    return fails ? 1 : 0;
}
