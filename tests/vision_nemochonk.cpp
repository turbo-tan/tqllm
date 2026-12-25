// Synthetic NemoChonk (Pixtral ViT + 2x2 PatchMerger + GELU-tanh adapter + [IMG_BREAK]/[IMG_END])
// GPU vs independent CPU FP32 oracle parity test, exercising BOTH native HF folder and clip GGUF loaders,
// zero-idle-VRAM streaming, make_room invocation, and invalid-input rejection.
#include "device_caps.hpp"
#include "vision.hpp"
#include "vision_kernels.cuh"
#include "vision_plan.hpp"
#include "os_file.hpp"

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
constexpr int kLayers = 2;
constexpr int kHeads = 2;
constexpr int kPatch = 2;
constexpr int kProj = 24;
constexpr int kMerge = 2;
constexpr int kVocab = 20;
constexpr int kImgTok = 10;
constexpr int kBreakTok = 12;
constexpr int kEndTok = 13;
constexpr float kEps = 1e-5f;
constexpr float kRopeTheta = 10000.f;

uint32_t g_rng = 0xC404C159u;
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

struct SynthWeights {
    std::vector<float> patch_conv;  // [D, 3, P, P]
    std::vector<float> ln_pre;      // [D]
    struct Layer {
        std::vector<float> attn_norm, ffn_norm;
        std::vector<float> wq, wk, wv, wo;
        std::vector<float> w1, w3, w2;
    };
    std::vector<Layer> layers;
    std::vector<float> pre_mm_norm;   // [D]
    std::vector<float> merger_w;      // [D, 4*D]
    std::vector<float> adapter_in;    // [Proj, D]
    std::vector<float> adapter_out;   // [Proj, Proj]
    std::vector<float> tok_embd;      // [Vocab, Proj]
    std::vector<float> img_break;     // [Proj]
    std::vector<float> img_end;       // [Proj]
};

SynthWeights make_weights() {
    g_rng = 0xC404C159u;
    SynthWeights sw;
    auto gen_bf16 = [](size_t n, float scale = 0.25f) {
        std::vector<float> v(n);
        for (float & x : v) x = bf16_round(next_w(scale));
        return v;
    };
    auto gen_norm = [](size_t n) {
        std::vector<float> v(n);
        for (float & x : v) x = bf16_round(0.85f + 0.3f * (next_w(1.0f) + 0.5f));
        return v;
    };
    sw.patch_conv = gen_bf16(size_t(kD) * 3u * size_t(kPatch) * size_t(kPatch), 0.3f);
    sw.ln_pre = gen_norm(kD);
    sw.layers.resize(kLayers);
    for (auto & L : sw.layers) {
        L.attn_norm = gen_norm(kD);
        L.ffn_norm = gen_norm(kD);
        L.wq = gen_bf16(size_t(kD) * size_t(kD), 0.25f);
        L.wk = gen_bf16(size_t(kD) * size_t(kD), 0.25f);
        L.wv = gen_bf16(size_t(kD) * size_t(kD), 0.25f);
        L.wo = gen_bf16(size_t(kD) * size_t(kD), 0.25f);
        L.w1 = gen_bf16(size_t(kFF) * size_t(kD), 0.25f);
        L.w3 = gen_bf16(size_t(kFF) * size_t(kD), 0.25f);
        L.w2 = gen_bf16(size_t(kD) * size_t(kFF), 0.25f);
    }
    sw.pre_mm_norm = gen_norm(kD);
    sw.merger_w = gen_bf16(size_t(kD) * size_t(kD) * size_t(kMerge * kMerge), 0.2f);
    sw.adapter_in = gen_bf16(size_t(kProj) * size_t(kD), 0.25f);
    sw.adapter_out = gen_bf16(size_t(kProj) * size_t(kProj), 0.25f);
    sw.tok_embd = gen_bf16(size_t(kVocab) * size_t(kProj), 0.4f);
    sw.img_break.assign(sw.tok_embd.begin() + ptrdiff_t(kBreakTok * kProj),
                        sw.tok_embd.begin() + ptrdiff_t((kBreakTok + 1) * kProj));
    sw.img_end.assign(sw.tok_embd.begin() + ptrdiff_t(kEndTok * kProj),
                      sw.tok_embd.begin() + ptrdiff_t((kEndTok + 1) * kProj));
    return sw;
}

void write_hf_folder(const fs::path & dir, const SynthWeights & sw) {
    fs::create_directories(dir);
    // params.json matching Mistral 5 / NemoChonk layout
    {
        std::ofstream out(dir / "params.json");
        out << "{\n"
            << "  \"dim\": " << kProj << ",\n"
            << "  \"vocab_size\": " << kVocab << ",\n"
            << "  \"vision_encoder\": {\n"
            << "    \"hidden_size\": " << kD << ",\n"
            << "    \"num_channels\": 3,\n"
            << "    \"image_size\": 64,\n"
            << "    \"patch_size\": " << kPatch << ",\n"
            << "    \"rope_theta\": " << kRopeTheta << ",\n"
            << "    \"intermediate_size\": " << kFF << ",\n"
            << "    \"num_hidden_layers\": " << kLayers << ",\n"
            << "    \"num_attention_heads\": " << kHeads << ",\n"
            << "    \"spatial_merge_size\": " << kMerge << ",\n"
            << "    \"add_pre_mm_projector_layer_norm\": true,\n"
            << "    \"mm_projector_id\": \"patch_merger\",\n"
            << "    \"max_image_size\": 64,\n"
            << "    \"image_token_id\": " << kImgTok << ",\n"
            << "    \"image_break_token_id\": " << kBreakTok << ",\n"
            << "    \"image_end_token_id\": " << kEndTok << "\n"
            << "  }\n"
            << "}\n";
    }
    // consolidated.safetensors (all BF16)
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
    add("tok_embeddings.weight", {kVocab, kProj}, sw.tok_embd);
    add("vision_encoder.patch_conv.weight", {kD, 3, kPatch, kPatch}, sw.patch_conv);
    add("vision_encoder.ln_pre.weight", {kD}, sw.ln_pre);
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        const auto & L = sw.layers[size_t(l)];
        add(p + "attention_norm.weight", {kD}, L.attn_norm);
        add(p + "ffn_norm.weight", {kD}, L.ffn_norm);
        add(p + "attention.wq.weight", {kD, kD}, L.wq);
        add(p + "attention.wk.weight", {kD, kD}, L.wk);
        add(p + "attention.wv.weight", {kD, kD}, L.wv);
        add(p + "attention.wo.weight", {kD, kD}, L.wo);
        add(p + "feed_forward.w1.weight", {kFF, kD}, L.w1);
        add(p + "feed_forward.w3.weight", {kFF, kD}, L.w3);
        add(p + "feed_forward.w2.weight", {kD, kFF}, L.w2);
    }
    add("pre_mm_projector_norm.weight", {kD}, sw.pre_mm_norm);
    add("patch_merger.merging_layer.weight", {kD, kD * kMerge * kMerge}, sw.merger_w);
    add("vision_language_adapter.w_in.weight", {kProj, kD}, sw.adapter_in);
    add("vision_language_adapter.w_out.weight", {kProj, kProj}, sw.adapter_out);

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

    std::ofstream sf(dir / "consolidated.safetensors", std::ios::binary);
    const uint64_t hlen = hdr.size();
    sf.write(reinterpret_cast<const char *>(&hlen), 8);
    sf.write(hdr.data(), std::streamsize(hdr.size()));
    for (const auto & e : entries) {
        sf.write(reinterpret_cast<const char *>(e.bf16.data()), std::streamsize(e.bf16.size() * 2u));
    }
}

void write_gguf_mmproj(const fs::path & path, const SynthWeights & sw,
                       const std::vector<float> & std_arr = {0.26862954f, 0.26130258f, 0.27577711f},
                       float eps_val = kEps, bool pixtral_compat = false, bool inject_bias = false) {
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
    kv_str("clip.projector_type", pixtral_compat ? "pixtral" : "nemochonk_pixtral");
    kv_u32("clip.vision.embedding_length", kD);
    kv_u32("clip.vision.feed_forward_length", kFF);
    kv_u32("clip.vision.block_count", kLayers);
    kv_u32("clip.vision.attention.head_count", kHeads);
    kv_u32("clip.vision.patch_size", kPatch);
    kv_u32("clip.vision.projection_dim", kProj);
    kv_u32("clip.vision.spatial_merge_size", kMerge);
    kv_u32("clip.vision.image_size", 64);
    kv_f32("clip.vision.attention.layer_norm_epsilon", eps_val);
    kv_f32(pixtral_compat ? "clip.rope.freq_base" : "clip.vision.rope_theta", kRopeTheta);
    kv_f32_arr("clip.vision.image_mean", {0.48145466f, 0.4578275f, 0.40821073f});
    kv_f32_arr("clip.vision.image_std", std_arr);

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

    add_bf16("v.patch_embd.weight", {kPatch, kPatch, 3, kD}, sw.patch_conv);
    add_bf16("v.pre_ln.weight", {kD}, sw.ln_pre);
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        const auto & L = sw.layers[size_t(l)];
        add_bf16(p + "ln1.weight", {kD}, L.attn_norm);
        add_bf16(p + "ln2.weight", {kD}, L.ffn_norm);
        add_bf16(p + "attn_q.weight", {kD, kD}, L.wq);
        add_bf16(p + "attn_k.weight", {kD, kD}, L.wk);
        add_bf16(p + "attn_v.weight", {kD, kD}, L.wv);
        add_bf16(p + "attn_out.weight", {kD, kD}, L.wo);
        add_bf16(p + "ffn_gate.weight", {kD, kFF}, L.w1);
        add_bf16(p + "ffn_up.weight", {kD, kFF}, L.w3);
        add_bf16(p + "ffn_down.weight", {kFF, kD}, L.w2);
    }
    add_bf16(pixtral_compat ? "mm.input_norm.weight" : "v.post_ln.weight", {kD}, sw.pre_mm_norm);
    add_bf16("mm.patch_merger.weight", {kD * kMerge * kMerge, kD}, sw.merger_w);
    add_bf16(pixtral_compat ? "mm.1.weight" : "mm.w_in.weight", {kD, kProj}, sw.adapter_in);
    if (pixtral_compat) {
        add_bf16("mm.2.weight", {kProj, kProj, 1}, sw.adapter_out);  // exercises trailing singleton dim
        add_bf16("v.token_embd.img_break", {kProj}, sw.img_break);   // no img_end -> image_end_token() == "[IMG_END]"
    } else {
        add_bf16("mm.w_out.weight", {kProj, kProj}, sw.adapter_out);
        add_bf16("v.token_embd.img_break", {kProj}, sw.img_break);
        add_bf16("v.token_embd.img_end", {kProj}, sw.img_end);
    }
    if (inject_bias) {
        add_bf16("mm.1.bias", {kProj}, std::vector<float>(kProj, 0.01f));
    }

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

// Independent CPU FP32 reference oracle for Pixtral ViT + 2x2 PatchMerger + GELU-tanh + [IMG_BREAK]/[IMG_END].
std::vector<float> cpu_ref(const SynthWeights & sw, const VisionImage & im, int & out_rows) {
    const int pw = im.w / kPatch, ph = im.h / kPatch;
    const int N = pw * ph;
    const int kk = 3 * kPatch * kPatch;
    const int hd = kD / kHeads;

    // 1. Patch conv (unfolded CHW patch dot product, no bias)
    std::vector<float> x(size_t(N) * kD, 0.f);
    for (int py = 0; py < ph; ++py) {
        for (int px = 0; px < pw; ++px) {
            const int n = py * pw + px;
            std::vector<float> col(kk);
            int idx = 0;
            for (int c = 0; c < 3; ++c)
                for (int dy = 0; dy < kPatch; ++dy)
                    for (int dx = 0; dx < kPatch; ++dx)
                        col[size_t(idx++)] = im.chw[(size_t(c) * im.h + size_t(py * kPatch + dy)) * im.w + size_t(px * kPatch + dx)];
            for (int d = 0; d < kD; ++d) {
                double s = 0.0;
                for (int k = 0; k < kk; ++k) s += double(col[size_t(k)]) * double(sw.patch_conv[size_t(d) * kk + size_t(k)]);
                x[size_t(n) * kD + size_t(d)] = float(s);
            }
        }
    }

    auto rmsnorm = [](const std::vector<float> & in, const std::vector<float> & w, int rows, int dim) {
        std::vector<float> out(size_t(rows) * size_t(dim));
        for (int r = 0; r < rows; ++r) {
            double ss = 0.0;
            for (int d = 0; d < dim; ++d) {
                const double v = in[size_t(r) * dim + size_t(d)];
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / double(dim) + double(kEps));
            for (int d = 0; d < dim; ++d)
                out[size_t(r) * dim + size_t(d)] = float(double(in[size_t(r) * dim + size_t(d)]) * inv * double(w[size_t(d)]));
        }
        return out;
    };

    auto linear = [](const std::vector<float> & in, const std::vector<float> & w, int rows, int in_d, int out_d) {
        std::vector<float> out(size_t(rows) * size_t(out_d));
        for (int r = 0; r < rows; ++r) {
            for (int o = 0; o < out_d; ++o) {
                double s = 0.0;
                for (int i = 0; i < in_d; ++i)
                    s += double(in[size_t(r) * in_d + size_t(i)]) * double(w[size_t(o) * in_d + size_t(i)]);
                out[size_t(r) * out_d + size_t(o)] = float(s);
            }
        }
        return out;
    };

    // 2. ln_pre (RMSNorm)
    x = rmsnorm(x, sw.ln_pre, N, kD);

    // 3. Pixtral 2D interleaved RoPE: adjacent complex pairs (2j, 2j+1)
    auto apply_pixtral_rope = [&](std::vector<float> & v) {
        const int half = hd / 2;
        const int quarter = hd / 4;
        for (int py = 0; py < ph; ++py) {
            for (int px = 0; px < pw; ++px) {
                const int n = py * pw + px;
                for (int h = 0; h < kHeads; ++h) {
                    float * row = v.data() + size_t(n) * kD + size_t(h * hd);
                    for (int j = 0; j < half; ++j) {
                        const bool is_w = (j >= quarter);
                        const int e = is_w ? (j - quarter) : j;
                        const int fidx = 2 * e + (is_w ? 1 : 0);
                        const double inv_f = std::pow(double(kRopeTheta), -2.0 * double(fidx) / double(hd));
                        const double ang = double(is_w ? px : py) * inv_f;
                        const double c = std::cos(ang), s = std::sin(ang);
                        const double a = row[2 * j], b = row[2 * j + 1];
                        row[2 * j] = float(a * c - b * s);
                        row[2 * j + 1] = float(a * s + b * c);
                    }
                }
            }
        }
    };

    // 4. ViT layers
    for (int l = 0; l < kLayers; ++l) {
        const auto & L = sw.layers[size_t(l)];
        auto xn = rmsnorm(x, L.attn_norm, N, kD);
        auto q = linear(xn, L.wq, N, kD, kD);
        auto k = linear(xn, L.wk, N, kD, kD);
        auto v = linear(xn, L.wv, N, kD, kD);
        apply_pixtral_rope(q);
        apply_pixtral_rope(k);

        std::vector<float> attn(size_t(N) * kD, 0.f);
        const double sc = 1.0 / std::sqrt(double(hd));
        for (int h = 0; h < kHeads; ++h) {
            for (int i = 0; i < N; ++i) {
                std::vector<double> scores(N);
                double mx = -1e30;
                for (int j = 0; j < N; ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < hd; ++d)
                        dot += double(q[size_t(i) * kD + size_t(h * hd + d)]) *
                               double(k[size_t(j) * kD + size_t(h * hd + d)]);
                    scores[size_t(j)] = dot * sc;
                    mx = std::max(mx, scores[size_t(j)]);
                }
                double sum = 0.0;
                for (double & s : scores) { s = std::exp(s - mx); sum += s; }
                for (int d = 0; d < hd; ++d) {
                    double acc = 0.0;
                    for (int j = 0; j < N; ++j)
                        acc += (scores[size_t(j)] / sum) * double(v[size_t(j) * kD + size_t(h * hd + d)]);
                    attn[size_t(i) * kD + size_t(h * hd + d)] = float(acc);
                }
            }
        }
        auto ao = linear(attn, L.wo, N, kD, kD);
        for (size_t i = 0; i < x.size(); ++i) x[i] += ao[i];

        auto fn = rmsnorm(x, L.ffn_norm, N, kD);
        auto g = linear(fn, L.w1, N, kD, kFF);
        auto u = linear(fn, L.w3, N, kD, kFF);
        std::vector<float> act(size_t(N) * kFF);
        for (size_t i = 0; i < act.size(); ++i) {
            const double gv = g[i];
            act[i] = float((gv / (1.0 + std::exp(-gv))) * double(u[i]));
        }
        auto fo = linear(act, L.w2, N, kFF, kD);
        for (size_t i = 0; i < x.size(); ++i) x[i] += fo[i];
    }

    // 5. pre_mm_projector_norm
    x = rmsnorm(x, sw.pre_mm_norm, N, kD);

    // 6. Channel-major 2x2 unfold -> PatchMerger -> GELU-tanh adapter
    const int nx = pw / kMerge, ny = ph / kMerge;
    const int M = nx * ny;
    const int m2 = kMerge * kMerge;
    std::vector<float> unfolded(size_t(M) * size_t(kD * m2));
    for (int gy = 0; gy < ny; ++gy) {
        for (int gx = 0; gx < nx; ++gx) {
            const int m = gy * nx + gx;
            for (int c = 0; c < kD; ++c) {
                for (int dy = 0; dy < kMerge; ++dy) {
                    for (int dx = 0; dx < kMerge; ++dx) {
                        const int src_row = (gy * kMerge + dy) * pw + (gx * kMerge + dx);
                        unfolded[size_t(m) * size_t(kD * m2) + size_t(c * m2 + dy * kMerge + dx)] =
                            x[size_t(src_row) * kD + size_t(c)];
                    }
                }
            }
        }
    }
    auto merged = linear(unfolded, sw.merger_w, M, kD * m2, kD);
    auto h1 = linear(merged, sw.adapter_in, M, kD, kProj);
    for (float & v : h1) {
        const double xd = v;
        v = float(0.5 * xd * (1.0 + std::tanh(0.7978845608028654 * (xd + 0.044715 * xd * xd * xd))));
    }
    auto grid = linear(h1, sw.adapter_out, M, kProj, kProj);

    // 7. Reading-order [IMG_BREAK] / [IMG_END] assembly
    out_rows = ny * (nx + 1);
    std::vector<float> out(size_t(out_rows) * kProj);
    for (int r = 0; r < ny; ++r) {
        for (int c = 0; c < nx; ++c) {
            const int src = r * nx + c;
            const int dst = r * (nx + 1) + c;
            std::copy_n(grid.data() + size_t(src) * kProj, kProj, out.data() + size_t(dst) * kProj);
        }
        const int sent_dst = r * (nx + 1) + nx;
        const auto & sent = (r + 1 == ny) ? sw.img_end : sw.img_break;
        std::copy_n(sent.data(), kProj, out.data() + size_t(sent_dst) * kProj);
    }
    return out;
}

int fails = 0;
void check(bool cond, const char * msg) {
    std::printf("%s %s\n", cond ? "PASS" : "FAIL", msg);
    if (!cond) ++fails;
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("SKIP vision-nemochonk (no CUDA device)\n");
        return 77;
    }

    const fs::path base = fs::temp_directory_path() / ("tqllm_vis_nc_" + std::to_string(os::process_id()));
    fs::remove_all(base);
    fs::create_directories(base);

    const SynthWeights sw = make_weights();
    const fs::path hf_dir = base / "hf";
    const fs::path hf_cfg_dir = base / "hf_config_only";
    const fs::path gguf_path = base / "mmproj.gguf";
    const fs::path pixtral_gguf = base / "mmproj_pixtral.gguf";
    const fs::path bias_gguf = base / "mmproj_bias.gguf";
    const fs::path bad_gguf = base / "bad_std.gguf";
    write_hf_folder(hf_dir, sw);
    // Config-only HF folder (mistral_large5 config.json + tekken.json + safetensors, no params.json - FITQ 2.0 layout).
    // Use non-default sentinel ranks (14, 15) in tekken.json so read_tekken_sentinel_ids() is verified directly!
    {
        SynthWeights sw_cfg = sw;
        for (int d = 0; d < kProj; ++d) {
            sw_cfg.tok_embd[14u * kProj + size_t(d)] = sw.img_break[size_t(d)];
            sw_cfg.tok_embd[15u * kProj + size_t(d)] = sw.img_end[size_t(d)];
            sw_cfg.tok_embd[size_t(kBreakTok) * kProj + size_t(d)] = 99.0f;  // poison defaults 12/13
            sw_cfg.tok_embd[size_t(kEndTok) * kProj + size_t(d)] = -99.0f;
        }
        write_hf_folder(hf_cfg_dir, sw_cfg);
    }
    fs::remove(hf_cfg_dir / "params.json");
    {
        std::ofstream out(hf_cfg_dir / "config.json");
        out << "{\n"
            << "  \"architectures\": [\"MistralLarge5ForCausalLM\"],\n"
            << "  \"hidden_size\": " << kProj << ",\n"
            << "  \"rms_norm_eps\": " << kEps << ",\n"
            << "  \"vision_config\": {\"num_attention_heads\": " << kHeads << ", \"max_image_size\": 64}\n"
            << "}\n";
    }
    {
        std::ofstream out(hf_cfg_dir / "tekken.json");
        out << "{\"special_tokens\":["
            << "{\"rank\":" << kImgTok << ",\"token_str\":\"[IMG]\"},"
            << "{\"rank\":14,\"token_str\":\"[IMG_BREAK]\"},"
            << "{\"rank\":15,\"token_str\":\"[IMG_END]\"}"
            << "]}\n";
    }

    // Unrelated VLM config.json with vision_config must NOT match has_nemochonk_embedded_vision.
    const fs::path other_vlm_dir = base / "other_vlm";
    write_hf_folder(other_vlm_dir, sw);
    fs::remove(other_vlm_dir / "params.json");
    {
        std::ofstream out(other_vlm_dir / "config.json");
        out << "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"num_attention_heads\":2}}\n";
    }
    check(!has_nemochonk_embedded_vision(other_vlm_dir.string()),
          "has_nemochonk_embedded_vision rejects unrelated VLM config.json");

    // Malformed tekken.json and uninferable n_head (no vision_config when kD=32 not % 128) must fail closed.
    const fs::path bad_tk_dir = base / "bad_tekken";
    fs::copy(hf_cfg_dir, bad_tk_dir, fs::copy_options::recursive);
    {
        std::ofstream out(bad_tk_dir / "tekken.json");
        out << "{\"special_tokens\":[{\"rank\":\"oops\",\"token_str\":\"[IMG_BREAK]\"}]}\n";
    }
    const fs::path bad_head_dir = base / "bad_head";
    fs::copy(hf_cfg_dir, bad_head_dir, fs::copy_options::recursive);
    {
        std::ofstream out(bad_head_dir / "config.json");
        out << "{\"model_type\":\"mistral_large5\",\"hidden_size\":" << kProj << "}\n";
    }
    write_gguf_mmproj(gguf_path, sw);
    write_gguf_mmproj(pixtral_gguf, sw, {0.26862954f, 0.26130258f, 0.27577711f}, kEps, /*pixtral_compat=*/true);
    write_gguf_mmproj(bias_gguf, sw, {0.26862954f, 0.26130258f, 0.27577711f}, kEps, /*pixtral_compat=*/true, /*inject_bias=*/true);
    write_gguf_mmproj(bad_gguf, sw, {0.5f, 0.0f, 0.5f});

    check(has_nemochonk_embedded_vision(hf_dir.string()), "has_nemochonk_embedded_vision detects HF folder");
    check(has_nemochonk_embedded_vision(hf_cfg_dir.string()), "has_nemochonk_embedded_vision detects config.json HF folder");
    check(!has_nemochonk_embedded_vision(gguf_path.string()), "has_nemochonk_embedded_vision ignores GGUF file");

    cudaStream_t st = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) return 1;

    // Synthetic non-square RGB image: 12x8 (patch=2, merge=2, align=4 -> 6x4 patches, 3x2 merged, 2*(3+1) = 8 output rows)
    const int W = 12, H = 8;
    std::vector<uint8_t> rgb(size_t(W) * size_t(H) * 3u);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t i = (size_t(y) * size_t(W) + size_t(x)) * 3u;
            rgb[i + 0] = uint8_t((x * 21 + y * 13) & 255);
            rgb[i + 1] = uint8_t((x * 7 + y * 29 + 50) & 255);
            rgb[i + 2] = uint8_t((x * 17 + y * 11 + 120) & 255);
        }
    }

    auto verify_loader = [&](const char * label, const std::string & path, bool external_end) {
        auto enc = VisionEncoder::load(path, st);
        check(enc->embd() == kProj, "encoder embd == projection_dim");
        check(enc->align() == kPatch * kMerge, "encoder align == patch * merge");
        check(std::string(enc->pad_token()) == "[IMG]", "pad_token is [IMG]");
        if (external_end) {
            check(enc->image_end_token() && std::string(enc->image_end_token()) == "[IMG_END]", "pixtral compat image_end_token is [IMG_END]");
        } else {
            check(enc->image_end_token() == nullptr, "embedded-sentinel encoder has null image_end_token");
        }

        const VisionImage im = enc->preprocess(rgb.data(), W, H);
        check(im.w == W && im.h == H, "preprocess preserves aligned 12x8 grid");

        int ref_rows = 0;
        const std::vector<float> ref = cpu_ref(sw, im, ref_rows);
        check(ref_rows == 8, "expected 8 output rows: 2 rows * (3 cols + 1 sentinel)");
        const int want_rows = external_end ? (ref_rows - 1) : ref_rows;

        int make_room_calls = 0;
        size_t make_room_need = 0;
        int nx = 0, ny = 0;
        const float * d_out = enc->encode(im, nx, ny, [&](size_t need, size_t) {
            ++make_room_calls;
            make_room_need = need;
        });
        check(make_room_calls == 1 && make_room_need == enc->encode_bytes(im), "make_room invoked with encode_bytes()");
        check(nx == want_rows && ny == 1, "encode returns expected flattened sentinel row count");

        std::vector<float> got(size_t(nx) * size_t(kProj));
        check(cudaMemcpyAsync(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
              cudaStreamSynchronize(st) == cudaSuccess,
              "D2H copy of vision embeddings succeeded");

        double max_abs = 0.0, max_sent = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            max_abs = std::max(max_abs, std::abs(double(ref[i]) - double(got[i])));
        }
        // Check exact [IMG_BREAK] at row 3 (and [IMG_END] at row 7 when embedded)
        for (int d = 0; d < kProj; ++d) {
            max_sent = std::max(max_sent, std::abs(double(got[3u * kProj + size_t(d)]) - double(sw.img_break[size_t(d)])));
            if (!external_end) {
                max_sent = std::max(max_sent, std::abs(double(got[7u * kProj + size_t(d)]) - double(sw.img_end[size_t(d)])));
            }
        }
        std::printf("vision-nemochonk [%s]: max_abs=%.6f sentinel_err=%.7f\n", label, max_abs, max_sent);
        check(max_abs < 2e-2, "GPU vision embeddings match CPU FP32 reference within BF16/FP16 tolerance");
        check(max_sent < 1e-6, "sentinel rows match tok_embeddings exactly");

        // Verify token limits clamping
        enc->set_token_limits(2, 6);
        const VisionImage small = enc->preprocess(rgb.data(), W, H);
        check(nemochonk_image_token_count(small.h, small.w, kPatch, kMerge) <= 6, "set_token_limits caps image tokens");
    };

    verify_loader("native-hf", hf_dir.string(), false);
    verify_loader("config-only-hf", hf_cfg_dir.string(), false);
    verify_loader("clip-gguf", gguf_path.string(), false);
    verify_loader("pixtral-mmproj-gguf", pixtral_gguf.string(), true);

    // Single-row (ny == 1, 12x4 -> nx_grid=3, ny_grid=1) with external [IMG_END]: n_out == 3 (no IMG_BREAK, no IMG_END).
    {
        auto enc = VisionEncoder::load(pixtral_gguf.string(), st);
        const int W1 = 12, H1 = 4;
        std::vector<uint8_t> rgb1(size_t(W1) * size_t(H1) * 3u, 100);
        const VisionImage im1 = enc->preprocess(rgb1.data(), W1, H1);
        int nx1 = 0, ny1 = 0, ref1_rows = 0;
        const auto ref1 = cpu_ref(sw, im1, ref1_rows);
        const float * d1 = enc->encode(im1, nx1, ny1, {});
        check(ref1_rows == 4 && nx1 == 3 && ny1 == 1, "ny==1 pixtral compat emits 3 rows (no IMG_BREAK/IMG_END)");
        std::vector<float> got1(size_t(nx1) * size_t(kProj));
        check(cudaMemcpyAsync(got1.data(), d1, got1.size() * sizeof(float), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
              cudaStreamSynchronize(st) == cudaSuccess, "D2H copy of ny==1 embeddings succeeded");
        double dmax1 = 0.0;
        for (size_t i = 0; i < got1.size(); ++i) dmax1 = std::max(dmax1, std::abs(double(ref1[i]) - double(got1[i])));
        check(dmax1 < 2e-2, "ny==1 pixtral compat matches CPU reference");
    }

    // Pixtral GGUF with unsupported bias tensor must fail closed.
    bool rejected_bias = false;
    try {
        (void)VisionEncoder::load(bias_gguf.string(), st);
    } catch (const std::runtime_error &) {
        rejected_bias = true;
    }
    check(rejected_bias, "rejects pixtral GGUF containing unsupported .bias tensor");

    // Invalid image_std == 0 must be rejected at load time.
    bool rejected_bad_std = false;
    try {
        (void)VisionEncoder::load(bad_gguf.string(), st);
    } catch (const std::runtime_error &) {
        rejected_bad_std = true;
    }
    check(rejected_bad_std, "rejects clip GGUF with image_std == 0");

    bool rejected_bad_tk = false;
    try { (void)VisionEncoder::load(bad_tk_dir.string(), st); } catch (const std::runtime_error &) { rejected_bad_tk = true; }
    check(rejected_bad_tk, "rejects malformed tekken.json rank");

    bool rejected_bad_head = false;
    try { (void)VisionEncoder::load(bad_head_dir.string(), st); } catch (const std::runtime_error &) { rejected_bad_head = true; }
    check(rejected_bad_head, "rejects uninferable num_attention_heads when n_embd % 128 != 0");

    // 3-layer D=256, FF=512, heads=2 (hd=128, 1.31 MiB/layer, 512 KiB merger): exercises parallel_io=true
    // (4-thread zero-copy O_DIRECT + copy_st striped streaming + slot reuse across 3 layers + 4-way merger split +
    // end-to-end BF16 MMA FlashAttention-2) and persistent loader reuse across 2 encode() calls.
    {
        constexpr int Dp = 256, FFp = 512, Lp = 3, Hp = 2, Pp = 64, Wp = 12, Hp_img = 8;
        const fs::path par_dir = base / "hf_parallel";
        fs::create_directories(par_dir);
        {
            std::ofstream out(par_dir / "params.json");
            out << "{\n"
                << "  \"dim\": " << Pp << ", \"vocab_size\": " << kVocab << ",\n"
                << "  \"vision_encoder\": {\n"
                << "    \"hidden_size\": " << Dp << ", \"num_channels\": 3, \"image_size\": 64,\n"
                << "    \"patch_size\": " << kPatch << ", \"rope_theta\": " << kRopeTheta << ",\n"
                << "    \"intermediate_size\": " << FFp << ", \"num_hidden_layers\": " << Lp << ",\n"
                << "    \"num_attention_heads\": " << Hp << ", \"spatial_merge_size\": " << kMerge << ",\n"
                << "    \"add_pre_mm_projector_layer_norm\": true, \"mm_projector_id\": \"patch_merger\",\n"
                << "    \"max_image_size\": 64, \"image_token_id\": " << kImgTok << ",\n"
                << "    \"image_break_token_id\": " << kBreakTok << ", \"image_end_token_id\": " << kEndTok << "\n"
                << "  }\n}\n";
        }
        auto gen_b = [](size_t n, float sc) {
            std::vector<float> v(n);
            for (float & x : v) x = bf16_round(next_w(sc));
            return v;
        };
        auto gen_n = [](size_t n) {
            std::vector<float> v(n);
            for (float & x : v) x = bf16_round(0.9f + 0.2f * next_w(1.0f));
            return v;
        };
        SynthWeights swp;
        swp.patch_conv = gen_b(size_t(Dp) * 3u * kPatch * kPatch, 0.2f);
        swp.ln_pre = gen_n(Dp);
        swp.layers.resize(Lp);
        for (auto & L : swp.layers) {
            L.attn_norm = gen_n(Dp); L.ffn_norm = gen_n(Dp);
            L.wq = gen_b(size_t(Dp) * Dp, 0.08f); L.wk = gen_b(size_t(Dp) * Dp, 0.08f);
            L.wv = gen_b(size_t(Dp) * Dp, 0.08f); L.wo = gen_b(size_t(Dp) * Dp, 0.08f);
            L.w1 = gen_b(size_t(FFp) * Dp, 0.08f); L.w3 = gen_b(size_t(FFp) * Dp, 0.08f);
            L.w2 = gen_b(size_t(Dp) * FFp, 0.08f);
        }
        swp.pre_mm_norm = gen_n(Dp);
        swp.merger_w = gen_b(size_t(Dp) * Dp * kMerge * kMerge, 0.08f);
        swp.adapter_in = gen_b(size_t(Pp) * Dp, 0.1f);
        swp.adapter_out = gen_b(size_t(Pp) * Pp, 0.1f);
        swp.tok_embd = gen_b(size_t(kVocab) * Pp, 0.3f);
        swp.img_break.assign(swp.tok_embd.begin() + ptrdiff_t(kBreakTok * Pp),
                             swp.tok_embd.begin() + ptrdiff_t((kBreakTok + 1) * Pp));
        swp.img_end.assign(swp.tok_embd.begin() + ptrdiff_t(kEndTok * Pp),
                           swp.tok_embd.begin() + ptrdiff_t((kEndTok + 1) * Pp));

        struct StEntry { std::string name; std::vector<uint64_t> shape; std::vector<uint16_t> bf16; };
        std::vector<StEntry> ent;
        auto add_e = [&](const std::string & nm, std::vector<uint64_t> sh, const std::vector<float> & vals) {
            std::vector<uint16_t> b(vals.size());
            for (size_t i = 0; i < vals.size(); ++i) b[i] = f32_to_bf16_bits(vals[i]);
            ent.push_back({nm, std::move(sh), std::move(b)});
        };
        add_e("tok_embeddings.weight", {kVocab, Pp}, swp.tok_embd);
        add_e("vision_encoder.patch_conv.weight", {Dp, 3, kPatch, kPatch}, swp.patch_conv);
        add_e("vision_encoder.ln_pre.weight", {Dp}, swp.ln_pre);
        for (int l = 0; l < Lp; ++l) {
            const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
            const auto & L = swp.layers[size_t(l)];
            add_e(p + "attention_norm.weight", {Dp}, L.attn_norm);
            add_e(p + "ffn_norm.weight", {Dp}, L.ffn_norm);
            add_e(p + "attention.wq.weight", {Dp, Dp}, L.wq);
            add_e(p + "attention.wk.weight", {Dp, Dp}, L.wk);
            add_e(p + "attention.wv.weight", {Dp, Dp}, L.wv);
            add_e(p + "attention.wo.weight", {Dp, Dp}, L.wo);
            add_e(p + "feed_forward.w1.weight", {FFp, Dp}, L.w1);
            add_e(p + "feed_forward.w3.weight", {FFp, Dp}, L.w3);
            add_e(p + "feed_forward.w2.weight", {Dp, FFp}, L.w2);
        }
        add_e("pre_mm_projector_norm.weight", {Dp}, swp.pre_mm_norm);
        add_e("patch_merger.merging_layer.weight", {Dp, Dp * kMerge * kMerge}, swp.merger_w);
        add_e("vision_language_adapter.w_in.weight", {Pp, Dp}, swp.adapter_in);
        add_e("vision_language_adapter.w_out.weight", {Pp, Pp}, swp.adapter_out);
        std::string hdr = "{";
        uint64_t off = 0;
        for (size_t i = 0; i < ent.size(); ++i) {
            if (i) hdr += ",";
            const uint64_t nb = uint64_t(ent[i].bf16.size()) * 2u;
            hdr += "\"" + ent[i].name + "\":{\"dtype\":\"BF16\",\"shape\":[";
            for (size_t d = 0; d < ent[i].shape.size(); ++d) { if (d) hdr += ","; hdr += std::to_string(ent[i].shape[d]); }
            hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + nb) + "]}";
            off += nb;
        }
        hdr += "}";
        while (hdr.size() % 8 != 0) hdr.push_back(' ');
        {
            std::ofstream sf(par_dir / "consolidated.safetensors", std::ios::binary);
            const uint64_t hlen = hdr.size();
            sf.write(reinterpret_cast<const char *>(&hlen), 8);
            sf.write(hdr.data(), std::streamsize(hdr.size()));
            for (const auto & e : ent) sf.write(reinterpret_cast<const char *>(e.bf16.data()), std::streamsize(e.bf16.size() * 2u));
        }

        auto enc = VisionEncoder::load(par_dir.string(), st);
        const VisionImage imp = enc->preprocess(rgb.data(), Wp, Hp_img);
        int nx_p = 0, ny_p = 0;
        const float * d_p1 = enc->encode(imp, nx_p, ny_p, {});
        check(nx_p == 8 && ny_p == 1, "parallel 3-layer hd=128 encode returns expected 8 rows");
        std::vector<float> g1(size_t(nx_p) * Pp), g2(size_t(nx_p) * Pp);
        check(cudaMemcpyAsync(g1.data(), d_p1, g1.size() * 4u, cudaMemcpyDeviceToHost, st) == cudaSuccess &&
              cudaStreamSynchronize(st) == cudaSuccess, "parallel 3-layer D2H pass 1 succeeded");
        // Second encode() verifies persistent 4-thread loader + pinned ring reuse produces bit-identical output.
        const float * d_p2 = enc->encode(imp, nx_p, ny_p, {});
        check(cudaMemcpyAsync(g2.data(), d_p2, g2.size() * 4u, cudaMemcpyDeviceToHost, st) == cudaSuccess &&
              cudaStreamSynchronize(st) == cudaSuccess, "parallel 3-layer D2H pass 2 succeeded");
        check(g1 == g2, "parallel 3-layer persistent loader repeat encode is bit-identical");

        // Independent FP32 oracle for 3-layer D=256 hd=128
        const int pw = imp.w / kPatch, ph = imp.h / kPatch, Np = pw * ph, kk = 3 * kPatch * kPatch, hdp = Dp / Hp;
        std::vector<float> x(size_t(Np) * Dp, 0.f);
        for (int py = 0; py < ph; ++py)
            for (int px = 0; px < pw; ++px) {
                const int n = py * pw + px;
                std::vector<float> col(size_t(kk), 0.f);
                int idx = 0;
                for (int c = 0; c < 3; ++c)
                    for (int dy = 0; dy < kPatch; ++dy)
                        for (int dx = 0; dx < kPatch; ++dx)
                            col[size_t(idx++)] = imp.chw[(size_t(c) * imp.h + size_t(py * kPatch + dy)) * imp.w + size_t(px * kPatch + dx)];
                for (int d = 0; d < Dp; ++d) {
                    double s = 0.0;
                    for (int k = 0; k < kk; ++k) s += double(col[size_t(k)]) * double(swp.patch_conv[size_t(d) * kk + size_t(k)]);
                    x[size_t(n) * Dp + size_t(d)] = float(s);
                }
            }
        auto rms_p = [&](const std::vector<float> & in, const std::vector<float> & w, int rows, int dim) {
            std::vector<float> out(size_t(rows) * dim);
            for (int r = 0; r < rows; ++r) {
                double ss = 0.0;
                for (int d = 0; d < dim; ++d) ss += double(in[size_t(r) * dim + size_t(d)]) * double(in[size_t(r) * dim + size_t(d)]);
                const double inv = 1.0 / std::sqrt(ss / double(dim) + double(kEps));
                for (int d = 0; d < dim; ++d) out[size_t(r) * dim + size_t(d)] = float(double(in[size_t(r) * dim + size_t(d)]) * inv * double(w[size_t(d)]));
            }
            return out;
        };
        auto lin_p = [&](const std::vector<float> & in, const std::vector<float> & w, int rows, int in_d, int out_d) {
            std::vector<float> out(size_t(rows) * out_d);
            for (int r = 0; r < rows; ++r)
                for (int o = 0; o < out_d; ++o) {
                    double s = 0.0;
                    for (int i = 0; i < in_d; ++i) s += double(in[size_t(r) * in_d + size_t(i)]) * double(w[size_t(o) * in_d + size_t(i)]);
                    out[size_t(r) * out_d + size_t(o)] = float(s);
                }
            return out;
        };
        x = rms_p(x, swp.ln_pre, Np, Dp);
        auto rope_p = [&](std::vector<float> & v) {
            const int half = hdp / 2, quarter = hdp / 4;
            for (int py = 0; py < ph; ++py)
                for (int px = 0; px < pw; ++px) {
                    const int n = py * pw + px;
                    for (int h = 0; h < Hp; ++h) {
                        float * row = v.data() + size_t(n) * Dp + size_t(h * hdp);
                        for (int j = 0; j < half; ++j) {
                            const bool is_w = (j >= quarter);
                            const int e = is_w ? (j - quarter) : j;
                            const int fidx = 2 * e + (is_w ? 1 : 0);
                            const double ang = double(is_w ? px : py) * std::pow(double(kRopeTheta), -2.0 * double(fidx) / double(hdp));
                            const double c = std::cos(ang), s = std::sin(ang);
                            const double a = row[2 * j], b = row[2 * j + 1];
                            row[2 * j] = float(a * c - b * s);
                            row[2 * j + 1] = float(a * s + b * c);
                        }
                    }
                }
        };
        for (int l = 0; l < Lp; ++l) {
            const auto & L = swp.layers[size_t(l)];
            auto xn = rms_p(x, L.attn_norm, Np, Dp);
            auto q = lin_p(xn, L.wq, Np, Dp, Dp);
            auto k = lin_p(xn, L.wk, Np, Dp, Dp);
            auto v = lin_p(xn, L.wv, Np, Dp, Dp);
            rope_p(q); rope_p(k);
            std::vector<float> att(size_t(Np) * Dp, 0.f);
            const double sc = 1.0 / std::sqrt(double(hdp));
            for (int h = 0; h < Hp; ++h)
                for (int i = 0; i < Np; ++i) {
                    std::vector<double> scores(size_t(Np), 0.0);
                    double mx = -1e30;
                    for (int j = 0; j < Np; ++j) {
                        double dot = 0.0;
                        for (int d = 0; d < hdp; ++d) dot += double(q[size_t(i) * Dp + size_t(h * hdp + d)]) * double(k[size_t(j) * Dp + size_t(h * hdp + d)]);
                        scores[size_t(j)] = dot * sc; mx = std::max(mx, scores[size_t(j)]);
                    }
                    double sum = 0.0;
                    for (double & s : scores) { s = std::exp(s - mx); sum += s; }
                    for (int d = 0; d < hdp; ++d) {
                        double acc = 0.0;
                        for (int j = 0; j < Np; ++j) acc += (scores[size_t(j)] / sum) * double(v[size_t(j) * Dp + size_t(h * hdp + d)]);
                        att[size_t(i) * Dp + size_t(h * hdp + d)] = float(acc);
                    }
                }
            auto ao = lin_p(att, L.wo, Np, Dp, Dp);
            for (size_t i = 0; i < x.size(); ++i) x[i] += ao[i];
            auto fn = rms_p(x, L.ffn_norm, Np, Dp);
            auto g = lin_p(fn, L.w1, Np, Dp, FFp), u = lin_p(fn, L.w3, Np, Dp, FFp);
            std::vector<float> act(size_t(Np) * FFp);
            for (size_t i = 0; i < act.size(); ++i) act[i] = float((double(g[i]) / (1.0 + std::exp(-double(g[i])))) * double(u[i]));
            auto fo = lin_p(act, L.w2, Np, FFp, Dp);
            for (size_t i = 0; i < x.size(); ++i) x[i] += fo[i];
        }
        x = rms_p(x, swp.pre_mm_norm, Np, Dp);
        const int nx_g = pw / kMerge, ny_g = ph / kMerge, Mg = nx_g * ny_g, m2 = kMerge * kMerge;
        std::vector<float> unf(size_t(Mg) * size_t(Dp * m2));
        for (int gy = 0; gy < ny_g; ++gy)
            for (int gx = 0; gx < nx_g; ++gx) {
                const int m = gy * nx_g + gx;
                for (int c = 0; c < Dp; ++c)
                    for (int dy = 0; dy < kMerge; ++dy)
                        for (int dx = 0; dx < kMerge; ++dx)
                            unf[size_t(m) * size_t(Dp * m2) + size_t(c * m2 + dy * kMerge + dx)] =
                                x[size_t((gy * kMerge + dy) * pw + (gx * kMerge + dx)) * Dp + size_t(c)];
            }
        auto mg = lin_p(unf, swp.merger_w, Mg, Dp * m2, Dp);
        auto h1 = lin_p(mg, swp.adapter_in, Mg, Dp, Pp);
        for (float & v : h1) { const double xd = v; v = float(0.5 * xd * (1.0 + std::tanh(0.7978845608028654 * (xd + 0.044715 * xd * xd * xd)))); }
        auto gr = lin_p(h1, swp.adapter_out, Mg, Pp, Pp);
        double ma_p = 0.0;
        for (int r = 0; r < ny_g; ++r) {
            for (int c = 0; c < nx_g; ++c)
                for (int d = 0; d < Pp; ++d) {
                    const float got = g1[size_t(r * (nx_g + 1) + c) * Pp + size_t(d)];
                    if (!std::isfinite(got)) { ma_p = INFINITY; break; }
                    ma_p = std::max(ma_p, std::abs(double(gr[size_t(r * nx_g + c) * Pp + size_t(d)]) - double(got)));
                }
        }
        std::printf("vision-nemochonk [parallel-3L-hd128]: max_abs=%.6f\n", ma_p);
        check(std::isfinite(ma_p) && ma_p < 2e-2, "parallel 3-layer O_DIRECT hd=128 matches CPU FP32 oracle");
    }

    // Multi-chunk FFN tail test (N = 2052 > kNemoChonkVisionFfnChunk = 2048 -> chunks 2048 + 4) + n_layer == 1.
    {
        const fs::path ffn_dir = base / "hf_ffn_chunk";
        write_hf_folder(ffn_dir, sw);
        {
            std::ofstream out(ffn_dir / "params.json");
            out << "{\n"
                << "  \"dim\": " << kProj << ", \"vocab_size\": " << kVocab << ",\n"
                << "  \"vision_encoder\": {\n"
                << "    \"hidden_size\": " << kD << ", \"num_channels\": 3, \"image_size\": 256,\n"
                << "    \"patch_size\": " << kPatch << ", \"rope_theta\": " << kRopeTheta << ",\n"
                << "    \"intermediate_size\": " << kFF << ", \"num_hidden_layers\": 1,\n"
                << "    \"num_attention_heads\": " << kHeads << ", \"spatial_merge_size\": " << kMerge << ",\n"
                << "    \"add_pre_mm_projector_layer_norm\": true, \"mm_projector_id\": \"patch_merger\",\n"
                << "    \"max_image_size\": 256, \"image_token_id\": " << kImgTok << ",\n"
                << "    \"image_break_token_id\": " << kBreakTok << ", \"image_end_token_id\": " << kEndTok << "\n"
                << "  }\n}\n";
        }
        auto enc = VisionEncoder::load(ffn_dir.string(), st);
        const int Wt = 108, Ht = 76;  // pw=54, ph=38 -> N=2052 (> 2048 FFN chunk); nx=27, ny=19 -> 532 rows
        std::vector<uint8_t> rgbt(size_t(Wt) * Ht * 3u);
        for (size_t i = 0; i < rgbt.size(); ++i) rgbt[i] = uint8_t((i * 37u + 13u) & 255u);
        const VisionImage imt = enc->preprocess(rgbt.data(), Wt, Ht);
        check(imt.w == Wt && imt.h == Ht, "FFN-chunk preprocess preserves 108x76 (N=2052 > 2048)");
        int nxt = 0, nyt = 0;
        const float * d_t = enc->encode(imt, nxt, nyt, {});
        check(nxt == 19 * 28 && nyt == 1, "FFN-chunk encode emits 19*(27+1)=532 rows");
        std::vector<float> got_t(size_t(nxt) * kProj);
        check(cudaMemcpyAsync(got_t.data(), d_t, got_t.size() * 4u, cudaMemcpyDeviceToHost, st) == cudaSuccess &&
              cudaStreamSynchronize(st) == cudaSuccess, "FFN-chunk D2H succeeded");
        bool all_fin = true;
        for (float v : got_t) if (!std::isfinite(v)) { all_fin = false; break; }
        check(all_fin, "FFN-chunk N=2052 outputs are all finite");
        double tail_sent_err = 0.0;
        for (int d = 0; d < kProj; ++d)
            tail_sent_err = std::max(tail_sent_err, std::abs(double(got_t[size_t(nxt - 1) * kProj + size_t(d)]) - double(sw.img_end[size_t(d)])));
        check(tail_sent_err < 1e-6, "FFN-chunk N=2052 trailing [IMG_END] sentinel exact");
        double tail_norm = 0.0, diff_adj = 0.0;
        const size_t r_last = size_t(18 * 28 + 26), r_prev = size_t(18 * 28 + 25);
        for (int d = 0; d < kProj; ++d) {
            const double a = got_t[r_last * kProj + size_t(d)], b = got_t[r_prev * kProj + size_t(d)];
            tail_norm += a * a;
            diff_adj = std::max(diff_adj, std::abs(a - b));
        }
        check(tail_norm > 1e-3 && diff_adj > 1e-3, "FFN-chunk N=2052 tail chunk (patches 2048..2051) computed distinctly");
        std::printf("vision-nemochonk [ffn-chunk-N2052-1L]: tail_norm=%.4f diff_adj=%.4f OK\n", std::sqrt(tail_norm), diff_adj);
    }

    // Direct FlashAttention-2 (hd=128 BF16 MMA on sm_80+ & generic fallback) parity vs CPU FP32 oracle:
    // covers N=1, exact tile boundaries (32, 64, 65), non-aligned (77, 195), heads=1, high dynamic range
    // (cross-tile alpha << 1 rescaling), hd > 256 two-pass fallback, and unaligned pointer fallback.
    {
        auto test_fa = [&](int N, int heads, int hd, bool bf16, float weight_scale = 0.5f, bool unaligned = false) {
            const int D = heads * hd;
            const int ld = 3 * D;
            const float scale = 1.0f / std::sqrt(float(hd));
            std::vector<float> qkv_f32(size_t(N) * size_t(ld));
            std::vector<uint16_t> qkv_16(qkv_f32.size());
            for (size_t i = 0; i < qkv_f32.size(); ++i) {
                const float v = next_w(weight_scale);
                if (bf16) {
                    qkv_16[i] = f32_to_bf16_bits(v);
                    qkv_f32[i] = bf16_round(v);
                } else {
                    const __half hv = __float2half_rn(v);
                    std::memcpy(&qkv_16[i], &hv, 2);
                    qkv_f32[i] = __half2float(hv);
                }
            }
            std::vector<float> ref_o(size_t(N) * size_t(D), 0.0f);
            for (int h = 0; h < heads; ++h) {
                for (int q = 0; q < N; ++q) {
                    const float * qp = qkv_f32.data() + size_t(q) * size_t(ld) + size_t(h * hd);
                    std::vector<float> sc(static_cast<size_t>(N), 0.0f);
                    float mx = -1e30f;
                    for (int k = 0; k < N; ++k) {
                        const float * kp = qkv_f32.data() + size_t(k) * size_t(ld) + size_t((heads + h) * hd);
                        float dot = 0.0f;
                        for (int d = 0; d < hd; ++d) dot += qp[d] * kp[d];
                        sc[size_t(k)] = dot * scale;
                        mx = std::max(mx, sc[size_t(k)]);
                    }
                    float z = 0.0f;
                    for (int k = 0; k < N; ++k) { sc[size_t(k)] = std::exp(sc[size_t(k)] - mx); z += sc[size_t(k)]; }
                    float * op = ref_o.data() + size_t(q) * size_t(D) + size_t(h * hd);
                    for (int k = 0; k < N; ++k) {
                        const float p = sc[size_t(k)] / z;
                        const float * vp = qkv_f32.data() + size_t(k) * size_t(ld) + size_t((2 * heads + h) * hd);
                        for (int d = 0; d < hd; ++d) op[d] += p * vp[d];
                    }
                }
            }
            const size_t shift_b = unaligned ? 2u : 0u;
            void * d_qkv = nullptr, * d_o = nullptr;
            const bool alloc_ok =
                cudaMalloc(&d_qkv, qkv_16.size() * 2u + shift_b) == cudaSuccess &&
                cudaMalloc(&d_o, ref_o.size() * 2u + shift_b) == cudaSuccess;
            check(alloc_ok, "FlashAttention test alloc succeeded");
            if (!alloc_ok) { cudaFree(d_qkv); cudaFree(d_o); return; }
            void * qkv_ptr = static_cast<char *>(d_qkv) + shift_b;
            void * o_ptr = static_cast<char *>(d_o) + shift_b;
            const bool h2d_ok = cudaMemcpyAsync(qkv_ptr, qkv_16.data(), qkv_16.size() * 2u,
                                                cudaMemcpyHostToDevice, st) == cudaSuccess;
            check(h2d_ok, "FlashAttention H2D succeeded");
            if (!h2d_ok) { cudaFree(d_qkv); cudaFree(d_o); return; }
            tqllm_cuda::vis_flash_attn_16(qkv_ptr, o_ptr, N, heads, hd, scale, bf16, st);
            std::vector<uint16_t> got_16(ref_o.size());
            const bool d2h_ok =
                cudaMemcpyAsync(got_16.data(), o_ptr, got_16.size() * 2u, cudaMemcpyDeviceToHost, st) == cudaSuccess &&
                cudaStreamSynchronize(st) == cudaSuccess;
            cudaFree(d_qkv);
            cudaFree(d_o);
            check(d2h_ok, "FlashAttention D2H succeeded");
            if (!d2h_ok) return;
            double ma = 0.0;
            for (size_t i = 0; i < ref_o.size(); ++i) {
                float gv = 0.0f;
                if (bf16) {
                    const uint32_t u = uint32_t(got_16[i]) << 16;
                    std::memcpy(&gv, &u, 4);
                } else {
                    __half hv;
                    std::memcpy(&hv, &got_16[i], 2);
                    gv = __half2float(hv);
                }
                if (!std::isfinite(gv) || !std::isfinite(ref_o[i])) { ma = INFINITY; break; }
                ma = std::max(ma, std::abs(double(ref_o[i]) - double(gv)));
            }
            const double tol = (weight_scale > 1.0f) ? 3e-2 : 1e-2;
            std::printf("vision-flash-attn [N=%d H=%d hd=%d %s%s]: max_abs=%.6f\n",
                        N, heads, hd, bf16 ? "bf16" : "fp16", unaligned ? " unaligned" : "", ma);
            check(std::isfinite(ma) && ma < tol, "FlashAttention-2 matches CPU FP32 oracle");
        };
        if (has_mma_m16n8()) {
            test_fa(1, 1, 128, true);
            test_fa(32, 2, 128, true);
            test_fa(64, 2, 128, true);
            test_fa(65, 2, 128, true);
            test_fa(77, 4, 128, true);
            test_fa(195, 4, 128, true);
            test_fa(96, 2, 128, true, 3.0f);           // high dynamic range (forces cross-tile alpha << 1 rescaling)
            test_fa(33, 2, 128, true, 0.5f, true);     // unaligned base pointer -> safe generic fallback
        } else {
            std::printf("vision-flash-attn: sm_80+ BF16 MMA cases skipped; testing generic BF16 fallback\n");
            test_fa(33, 2, 128, true);
        }
        test_fa(77, 2, 128, false);
        test_fa(45, 2, 64, has_mma_m16n8());
        test_fa(17, 1, 320, has_mma_m16n8());          // hd > 256 two-pass generic fallback
    }

    cudaStreamDestroy(st);
    fs::remove_all(base);
    if (fails) std::printf("vision-nemochonk: %d FAILED\n", fails);
    return fails ? 1 : 0;
}
