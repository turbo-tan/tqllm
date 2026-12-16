// Synthetic DeepSeek-V4.1 vision encoder (deepseek41v) GPU vs independent CPU FP32 reference test.
// Verifies preprocessing (gray-127 pad, token limits), BF16 weight loading, 32-bit/16-bit MMA ViT
// (RMSNorm, 2D-RoPE, non-causal attention, SwiGLU), zero-padded 3x3 unfold, GELU_ERF aligner,
// [start] + (row + newline)*ny + [end] sentinel assembly, and make_room invocation.
#include "vision.hpp"
#include "vision_plan.hpp"
#include "platform/os_file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace tqllm;

constexpr int kD = 32;
constexpr int kFF = 64;
constexpr int kLayers = 2;
constexpr int kHeads = 2;
constexpr int kPatch = 2;
constexpr int kProj = 24;
constexpr int kMerge = 3;
constexpr float kEps = 1e-6f;
constexpr float kRopeTheta = 10000.f;

uint32_t g_rng = 0x51A7F321u;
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
    std::vector<float> patch_w, patch_b;
    struct Layer {
        std::vector<float> ln1, ln2;
        std::vector<float> qkv_w, qkv_b, o_w, o_b;
        std::vector<float> gate_w, up_w, down_w;
    };
    std::vector<Layer> layers;
    std::vector<float> post_ln;
    std::vector<float> mm1_w, mm1_b, mm2_w, mm2_b;
    std::vector<float> img_start, img_nl, img_end;
};

SynthWeights write_ds41_mmproj(const std::filesystem::path & path,
                               const std::vector<float> & std_arr = {0.5f, 0.5f, 0.5f},
                               float eps_val = kEps) {
    SynthWeights sw;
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
    kv_str("clip.projector_type", "deepseek41v");
    kv_u32("clip.vision.embedding_length", kD);
    kv_u32("clip.vision.feed_forward_length", kFF);
    kv_u32("clip.vision.block_count", kLayers);
    kv_u32("clip.vision.attention.head_count", kHeads);
    kv_u32("clip.vision.patch_size", kPatch);
    kv_u32("clip.vision.projection_dim", kProj);
    kv_u32("clip.vision.projector.scale_factor", kMerge);
    kv_u32("clip.vision.image_min_pixels", 64);
    kv_f32("clip.vision.attention.layer_norm_epsilon", eps_val);
    kv_f32_arr("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
    kv_f32_arr("clip.vision.image_std", std_arr);

    auto add_f32 = [&](const std::string & name, const std::vector<uint64_t> & dims, const std::vector<float> & vals) {
        put_str(tinfo, name);
        put<uint32_t>(tinfo, uint32_t(dims.size()));
        for (uint64_t d : dims) put(tinfo, d);
        put<uint32_t>(tinfo, 0);  // GGML_F32
        data.resize((data.size() + 31) / 32 * 32);
        put<uint64_t>(tinfo, data.size());
        for (float v : vals) put(data, v);
        ++n_t;
    };
    auto add_bf16 = [&](const std::string & name, uint64_t in, uint64_t out, std::vector<float> & vals) {
        put_str(tinfo, name);
        put<uint32_t>(tinfo, 2);
        put(tinfo, in);
        put(tinfo, out);
        put<uint32_t>(tinfo, 30);  // GGML_BF16
        data.resize((data.size() + 31) / 32 * 32);
        put<uint64_t>(tinfo, data.size());
        for (float & v : vals) {
            const uint16_t b = f32_to_bf16_bits(v);
            v = bf16_round(v);
            put(data, b);
        }
        ++n_t;
    };
    auto gen = [&](size_t n, float scale) {
        std::vector<float> v(n);
        for (float & x : v) x = next_w(scale);
        return v;
    };
    auto gen_norm = [&](size_t n) {
        std::vector<float> v(n);
        for (float & x : v) x = 1.0f + next_w(0.15f);
        return v;
    };

    const size_t kk = size_t(3) * kPatch * kPatch;
    sw.patch_w = gen(size_t(kD) * kk, 0.25f);
    sw.patch_b = gen(kD, 0.1f);
    add_f32("v.patch_embd.weight", {uint64_t(kPatch), uint64_t(kPatch), 3, uint64_t(kD)}, sw.patch_w);
    add_f32("v.patch_embd.bias", {uint64_t(kD)}, sw.patch_b);

    sw.layers.resize(kLayers);
    for (int l = 0; l < kLayers; ++l) {
        auto & L = sw.layers[size_t(l)];
        const std::string p = "v.blk." + std::to_string(l) + ".";
        L.ln1 = gen_norm(kD);
        L.ln2 = gen_norm(kD);
        L.qkv_w = gen(size_t(3 * kD) * kD, 0.2f);
        L.qkv_b = gen(3 * kD, 0.05f);
        L.o_w = gen(size_t(kD) * kD, 0.2f);
        L.o_b = gen(kD, 0.05f);
        L.gate_w = gen(size_t(kFF) * kD, 0.2f);
        L.up_w = gen(size_t(kFF) * kD, 0.2f);
        L.down_w = gen(size_t(kD) * kFF, 0.2f);
        add_f32(p + "ln1.weight", {uint64_t(kD)}, L.ln1);
        add_f32(p + "ln2.weight", {uint64_t(kD)}, L.ln2);
        add_bf16(p + "attn_qkv.weight", kD, 3 * kD, L.qkv_w);
        add_f32(p + "attn_qkv.bias", {uint64_t(3 * kD)}, L.qkv_b);
        add_bf16(p + "attn_out.weight", kD, kD, L.o_w);
        add_f32(p + "attn_out.bias", {uint64_t(kD)}, L.o_b);
        add_bf16(p + "ffn_gate.weight", kD, kFF, L.gate_w);
        add_bf16(p + "ffn_up.weight", kD, kFF, L.up_w);
        add_bf16(p + "ffn_down.weight", kFF, kD, L.down_w);
    }

    sw.post_ln = gen_norm(kD);
    add_f32("v.post_ln.weight", {uint64_t(kD)}, sw.post_ln);

    const int mm_in = kD * kMerge * kMerge;
    sw.mm1_w = gen(size_t(kProj) * size_t(mm_in), 0.15f);
    sw.mm1_b = gen(kProj, 0.05f);
    sw.mm2_w = gen(size_t(kProj) * size_t(kProj), 0.2f);
    sw.mm2_b = gen(kProj, 0.05f);
    add_bf16("mm.1.weight", uint64_t(mm_in), uint64_t(kProj), sw.mm1_w);
    add_f32("mm.1.bias", {uint64_t(kProj)}, sw.mm1_b);
    add_bf16("mm.2.weight", uint64_t(kProj), uint64_t(kProj), sw.mm2_w);
    add_f32("mm.2.bias", {uint64_t(kProj)}, sw.mm2_b);

    sw.img_start = gen(kProj, 0.3f);
    sw.img_nl = gen(kProj, 0.3f);
    sw.img_end = gen(kProj, 0.3f);
    add_f32("v.token_embd.img_start", {uint64_t(kProj)}, sw.img_start);
    add_f32("v.image_newline", {uint64_t(kProj)}, sw.img_nl);
    add_f32("v.token_embd.img_end", {uint64_t(kProj)}, sw.img_end);

    std::string hdr = "GGUF";
    put<uint32_t>(hdr, 3);
    put<uint64_t>(hdr, n_t);
    put<uint64_t>(hdr, n_kv);
    hdr += meta + tinfo;
    hdr.resize((hdr.size() + 31) / 32 * 32);
    std::ofstream out(path, std::ios::binary);
    out << hdr << data;
    if (!out) throw std::runtime_error("vision_ds41: failed to write fixture");
    return sw;
}

std::vector<float> cpu_ref_forward(const SynthWeights & sw, const VisionImage & im) {
    const int pw = im.w / kPatch, ph = im.h / kPatch, N = pw * ph;
    const size_t kk = size_t(3) * kPatch * kPatch;

    auto linear = [](const std::vector<float> & x, int n, int in, const std::vector<float> & w,
                     const std::vector<float> * b, int out) {
        std::vector<float> y(size_t(n) * size_t(out), 0.f);
        for (int i = 0; i < n; ++i) {
            for (int o = 0; o < out; ++o) {
                double acc = b ? double((*b)[size_t(o)]) : 0.0;
                for (int k = 0; k < in; ++k)
                    acc += double(x[size_t(i) * size_t(in) + size_t(k)]) * double(w[size_t(o) * size_t(in) + size_t(k)]);
                y[size_t(i) * size_t(out) + size_t(o)] = float(acc);
            }
        }
        return y;
    };
    auto rmsnorm = [](const std::vector<float> & x, int n, int d, const std::vector<float> & w) {
        std::vector<float> y(x.size());
        for (int i = 0; i < n; ++i) {
            double s = 0.0;
            for (int j = 0; j < d; ++j) {
                const double v = x[size_t(i) * size_t(d) + size_t(j)];
                s += v * v;
            }
            const double inv = 1.0 / std::sqrt(s / double(d) + double(kEps));
            for (int j = 0; j < d; ++j)
                y[size_t(i) * size_t(d) + size_t(j)] = float(double(x[size_t(i) * size_t(d) + size_t(j)]) * inv * double(w[size_t(j)]));
        }
        return y;
    };

    // 1. Patch im2col (row-major over ph x pw) + linear
    std::vector<float> cols(size_t(N) * kk);
    for (int py = 0; py < ph; ++py) {
        for (int px = 0; px < pw; ++px) {
            float * dst = cols.data() + size_t(py * pw + px) * kk;
            for (int c = 0; c < 3; ++c)
                for (int dy = 0; dy < kPatch; ++dy)
                    for (int dx = 0; dx < kPatch; ++dx)
                        dst[(c * kPatch + dy) * kPatch + dx] =
                            im.chw[(size_t(c) * size_t(im.h) + size_t(py * kPatch + dy)) * size_t(im.w) + size_t(px * kPatch + dx)];
        }
    }
    std::vector<float> x = linear(cols, N, int(kk), sw.patch_w, &sw.patch_b, kD);

    // 2. ViT blocks
    const int hd = kD / kHeads, half = hd / 2, quarter = hd / 4;
    for (int l = 0; l < kLayers; ++l) {
        const auto & L = sw.layers[size_t(l)];
        auto t = rmsnorm(x, N, kD, L.ln1);
        auto qkv = linear(t, N, kD, L.qkv_w, &L.qkv_b, 3 * kD);

        // 2D RoPE on Q and K (pos = (py, px))
        for (int r = 0; r < N; ++r) {
            const float py = float(r / pw), px = float(r % pw);
            float * row = qkv.data() + size_t(r) * size_t(3 * kD);
            for (int m = 0; m < 2; ++m) {
                for (int h = 0; h < kHeads; ++h) {
                    float * v = row + size_t(m * kD + h * hd);
                    for (int j = 0; j < half; ++j) {
                        const float p = j < quarter ? py : px;
                        const int e = j < quarter ? j : j - quarter;
                        const float theta = p * std::pow(kRopeTheta, -2.f * float(e) / float(half));
                        const float c = std::cos(theta), s = std::sin(theta);
                        const float x0 = v[j], x1 = v[j + half];
                        v[j] = x0 * c - x1 * s;
                        v[j + half] = x0 * s + x1 * c;
                    }
                }
            }
        }

        // Full non-causal attention
        const float scale = 1.f / std::sqrt(float(hd));
        std::vector<float> att(size_t(N) * size_t(kD), 0.f);
        for (int h = 0; h < kHeads; ++h) {
            for (int i = 0; i < N; ++i) {
                std::vector<float> sc(static_cast<size_t>(N));
                float mx = -1e30f;
                for (int j = 0; j < N; ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < hd; ++d)
                        dot += double(qkv[size_t(i) * size_t(3 * kD) + size_t(h * hd + d)]) *
                               double(qkv[size_t(j) * size_t(3 * kD) + size_t(kD + h * hd + d)]);
                    sc[size_t(j)] = float(dot * double(scale));
                    mx = std::max(mx, sc[size_t(j)]);
                }
                double sum = 0.0;
                for (int j = 0; j < N; ++j) {
                    sc[size_t(j)] = std::exp(sc[size_t(j)] - mx);
                    sum += sc[size_t(j)];
                }
                for (int d = 0; d < hd; ++d) {
                    double acc = 0.0;
                    for (int j = 0; j < N; ++j)
                        acc += (double(sc[size_t(j)]) / sum) *
                               double(qkv[size_t(j) * size_t(3 * kD) + size_t(2 * kD + h * hd + d)]);
                    att[size_t(i) * size_t(kD) + size_t(h * hd + d)] = float(acc);
                }
            }
        }
        auto o = linear(att, N, kD, L.o_w, &L.o_b, kD);
        for (size_t i = 0; i < x.size(); ++i) x[i] += o[i];

        auto t2 = rmsnorm(x, N, kD, L.ln2);
        auto g = linear(t2, N, kD, L.gate_w, nullptr, kFF);
        auto u = linear(t2, N, kD, L.up_w, nullptr, kFF);
        std::vector<float> act(g.size());
        for (size_t i = 0; i < g.size(); ++i) act[i] = (g[i] / (1.f + std::exp(-g[i]))) * u[i];
        auto dn = linear(act, N, kFF, L.down_w, nullptr, kD);
        for (size_t i = 0; i < x.size(); ++i) x[i] += dn[i];
    }

    // 3. Post RMSNorm + 3x3 zero-padded unfold [c][dy][dx]
    x = rmsnorm(x, N, kD, sw.post_ln);
    const int nx = (pw + kMerge - 1) / kMerge;
    const int ny = (ph + kMerge - 1) / kMerge;
    const int M = nx * ny;
    const int mm_in = kD * kMerge * kMerge;
    std::vector<float> merged(size_t(M) * size_t(mm_in), 0.f);
    for (int ty = 0; ty < ny; ++ty) {
        for (int tx = 0; tx < nx; ++tx) {
            float * dst = merged.data() + size_t(ty * nx + tx) * size_t(mm_in);
            for (int c = 0; c < kD; ++c) {
                for (int dy = 0; dy < kMerge; ++dy) {
                    const int py = ty * kMerge + dy;
                    for (int dx = 0; dx < kMerge; ++dx) {
                        const int px = tx * kMerge + dx;
                        const float v = (py < ph && px < pw) ? x[size_t(py * pw + px) * size_t(kD) + size_t(c)] : 0.f;
                        dst[(c * kMerge + dy) * kMerge + dx] = v;
                    }
                }
            }
        }
    }

    // 4. Aligner (mm.1 + GELU_ERF + mm.2)
    auto mid = linear(merged, M, mm_in, sw.mm1_w, &sw.mm1_b, kProj);
    for (float & v : mid) v = 0.5f * v * (1.f + std::erff(v * 0.7071067811865475244f));
    auto grid = linear(mid, M, kProj, sw.mm2_w, &sw.mm2_b, kProj);

    // 5. Assemble [start] + (row + newline)*ny + [end]
    const int n_out = ds41_image_token_count(im.h, im.w, kPatch, kMerge);
    std::vector<float> out(size_t(n_out) * size_t(kProj));
    int pos = 0;
    auto push_row = [&](const float * src) {
        std::copy_n(src, kProj, out.data() + size_t(pos++) * size_t(kProj));
    };
    push_row(sw.img_start.data());
    for (int r = 0; r < ny; ++r) {
        for (int c = 0; c < nx; ++c) push_row(grid.data() + size_t(r * nx + c) * size_t(kProj));
        push_row(sw.img_nl.data());
    }
    push_row(sw.img_end.data());
    return out;
}

void require(bool cond, const std::string & msg) {
    if (!cond) throw std::runtime_error("vision_ds41 FAIL: " + msg);
}

}  // namespace

int main() try {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::puts("vision_ds41: no CUDA device, skipping");
        return 77;
    }

    const auto path = std::filesystem::temp_directory_path() /
                      ("tqllm-vision-ds41-" + std::to_string(os::process_id()) + ".gguf");
    const SynthWeights sw = write_ds41_mmproj(path);

    cudaStream_t st = nullptr;
    if (cudaStreamCreate(&st) != cudaSuccess) throw std::runtime_error("cudaStreamCreate failed");
    try {
        auto enc = VisionEncoder::load(path.string(), st);
        require(enc->embd() == kProj, "embd() matches projection_dim");
        require(enc->align() == kPatch, "align() == patch");
        require(std::string(enc->pad_token()) == "<\xEF\xBD\x9C" "deepseek_image\xEF\xBD\x9C>",
                "pad_token() matches DeepSeek-V4.1 image sentinel");
        const int def_min = enc->min_tokens(), def_max = enc->max_tokens();
        enc->set_token_limits(-1, -1);
        require(enc->min_tokens() == def_min && enc->max_tokens() == def_max,
                "set_token_limits(-1, -1) preserves defaults");

        // 1) Non-multiple-of-3 patch grid: 10x8 RGB -> pw=5, ph=4, nx=2, ny=2, n_out=8.
        std::vector<uint8_t> rgb(10 * 8 * 3);
        for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = uint8_t((i * 37 + 19) & 255u);
        const VisionImage im = enc->preprocess(rgb.data(), 10, 8);
        require(im.w == 10 && im.h == 8 && im.chw.size() == size_t(3 * 10 * 8),
                "preprocess 10x8 keeps exact non-multiple-of-3 patch size (pw=5, ph=4)");

        // 2) Aspect-padded image: 9x8 -> padded to 10x8 with gray (127) border on at least one edge.
        std::vector<uint8_t> rgb_pad(9 * 8 * 3, 255u);
        const VisionImage im_pad = enc->preprocess(rgb_pad.data(), 9, 8);
        require(im_pad.w == 10 && im_pad.h == 8, "preprocess 9x8 pads width to multiple of patch=2");
        const float expected_gray = bf16_round((127.f / 255.f - 0.5f) / 0.5f);
        const float right_edge = im_pad.chw[size_t(0) * 10 + 9];
        require(std::fabs(right_edge - expected_gray) < 1e-6f,
                "preprocess fills right padding border with gray-127");

        // 3) GPU encode vs independent CPU FP32 reference + make_room check.
        const size_t expected_need = enc->encode_bytes(im);
        size_t seen_need = 0, seen_extra = 999;
        int room_calls = 0;
        int nx = 0, ny = 0;
        const float * d_out = enc->encode(im, nx, ny, [&](size_t need, size_t extra) {
            ++room_calls;
            seen_need = need;
            seen_extra = extra;
        });
        require(room_calls == 1 && seen_need == expected_need && seen_extra == 0,
                "make_room called once with encode_bytes(im) and extra=0");
        require(nx == 8 && ny == 1, "encode() returns flattened n_out=8, ny=1");

        std::vector<float> got(size_t(nx * ny) * size_t(kProj));
        if (cudaMemcpyAsync(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess)
            throw std::runtime_error("CUDA copy/sync failed");

        const std::vector<float> ref = cpu_ref_forward(sw, im);
        require(got.size() == ref.size(), "output size matches CPU reference");
        double sq_err = 0.0, sq_ref = 0.0;
        float max_abs = 0.f;
        for (size_t i = 0; i < ref.size(); ++i) {
            require(std::isfinite(got[i]), "GPU output is finite");
            const float d = std::fabs(got[i] - ref[i]);
            max_abs = std::max(max_abs, d);
            sq_err += double(d) * double(d);
            sq_ref += double(ref[i]) * double(ref[i]);
        }
        const double rel_rms = std::sqrt(sq_err / std::max(sq_ref, 1e-12));
        std::printf("vision_ds41: max_abs=%.6f rel_rms=%.6f (tokens=%d x %d)\n", max_abs, rel_rms, nx, kProj);
        require(max_abs < 2e-2f && rel_rms < 5e-3, "GPU DeepSeek41V output matches CPU FP32 reference");

        // Verify sentinel rows (row 0 = img_start, row 3 & 6 = image_newline, row 7 = img_end) are exact.
        auto check_sentinel = [&](int row, const std::vector<float> & expected, const char * label) {
            for (int c = 0; c < kProj; ++c) {
                require(got[size_t(row) * size_t(kProj) + size_t(c)] == expected[size_t(c)], label);
            }
        };
        check_sentinel(0, sw.img_start, "row 0 matches img_start verbatim");
        check_sentinel(3, sw.img_nl, "row 3 matches image_newline verbatim");
        check_sentinel(6, sw.img_nl, "row 6 matches image_newline verbatim");
        check_sentinel(7, sw.img_end, "row 7 matches img_end verbatim");

        // Malformed normalization array length and non-finite epsilon must be rejected rather than silently defaulted.
        auto expect_reject = [&](const std::vector<float> & bad_std, float bad_eps, const char * label) {
            const auto bad_path = path.parent_path() / (path.filename().string() + ".bad");
            write_ds41_mmproj(bad_path, bad_std, bad_eps);
            bool threw = false;
            try { (void) VisionEncoder::load(bad_path.string(), st); } catch (const std::exception &) { threw = true; }
            std::filesystem::remove(bad_path);
            require(threw, label);
        };
        expect_reject({0.5f, 0.5f}, kEps, "rejects 2-element clip.vision.image_std");
        expect_reject({0.5f, 0.5f, 0.5f}, std::numeric_limits<float>::quiet_NaN(), "rejects NaN layer_norm_epsilon");
    } catch (...) {
        cudaStreamDestroy(st);
        std::filesystem::remove(path);
        throw;
    }
    cudaStreamDestroy(st);
    std::filesystem::remove(path);
    std::puts("vision_ds41: PASS");
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
