// DeepSeek-V4.1 vision encoder (clip.projector_type == "deepseek41v").
// Native-resolution RMSNorm + 2D-RoPE + SwiGLU ViT, zero-padded 3x3 spatial unfold ([c][dy][dx]),
// 2-layer exact-GELU_ERF aligner MLP, and reading-order sentinel assembly:
//   [img_start] + (row r: grid[r * nx .. +nx], [image_newline])_{r=0..ny-1} + [img_end].
// Uses native BF16 tensor-core GEMMs on Ampere+ (sm_80+) and FP16 fallback on Volta (AGENTS.md rule 13).
#include "vision_internal.hpp"

#include "dequant.hpp"
#include "device_caps.hpp"
#include "vision_kernels.cuh"
#include "vision_plan.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm {
namespace {

void ck(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("vision: ") + cudaGetErrorString(e));
}
void cb(cublasStatus_t s) {
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("vision: cuBLAS error " + std::to_string(int(s)));
}

struct DeviceOutOfMemory : std::runtime_error {
    size_t requested = 0;
    size_t free_at_fail = 0;
    DeviceOutOfMemory(const std::string & msg, size_t req, size_t free_b)
        : std::runtime_error(msg), requested(req), free_at_fail(free_b) {}
};

struct Dev {
    void * p = nullptr;
    size_t n = 0;
    Dev() = default;
    explicit Dev(size_t bytes) : n(bytes) {
        if (!bytes) return;
        const auto error = cudaMalloc(&p, bytes);
        if (error == cudaErrorMemoryAllocation) {
            size_t free_b = 0, total_b = 0;
            const auto info = cudaMemGetInfo(&free_b, &total_b);
            throw DeviceOutOfMemory(std::string("vision: ") + cudaGetErrorString(error) + " allocating " +
                                    std::to_string(bytes) + " bytes" +
                                    (info == cudaSuccess ? " (" + std::to_string(free_b) + " bytes free)" : ""),
                                    bytes, info == cudaSuccess ? free_b : 0u);
        }
        ck(error);
    }
    Dev(Dev && o) noexcept : p(o.p), n(o.n) { o.p = nullptr, o.n = 0; }
    Dev & operator=(Dev && o) noexcept {
        std::swap(p, o.p);
        std::swap(n, o.n);
        return *this;
    }
    Dev(const Dev &) = delete;
    ~Dev() {
        if (p) cudaFree(p);
    }
    template <class T> T * as() const { return static_cast<T *>(p); }
};

struct CublasHandle {
    cublasHandle_t h = nullptr;
    CublasHandle() = default;
    ~CublasHandle() noexcept { if (h) cublasDestroy(h); }
    CublasHandle(const CublasHandle &) = delete;
    CublasHandle & operator=(const CublasHandle &) = delete;
    operator cublasHandle_t() const noexcept { return h; }
};

uint16_t f32_to_bf16_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) return uint16_t((u >> 16) | ((u & 0xFFFFu) ? 0x40u : 0u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

float round_to_bf16_f32(float v) {
    const uint32_t u = uint32_t(f32_to_bf16_bits(v)) << 16;
    float out;
    std::memcpy(&out, &u, 4);
    return out;
}

uint16_t f32_to_f16_bits(float f) {
    const __half h = __float2half_rn(f);
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}

float f16_bits_to_f32(uint16_t b) {
    __half_raw r;
    r.x = b;
    return __half2float(__half(r));
}

std::vector<float> host_f32(const GgufFile & f, const std::string & name, size_t expect) {
    const auto it = f.tensors.find(name);
    if (it == f.tensors.end()) throw std::runtime_error("mmproj: missing tensor " + name);
    const GgufTensor & t = it->second;
    uint64_t elems = 1;
    for (uint64_t d : t.ne) {
        if (d == 0 || elems > std::numeric_limits<uint64_t>::max() / d)
            throw std::runtime_error("mmproj: tensor " + name + " invalid shape");
        elems *= d;
    }
    if (elems != uint64_t(expect))
        throw std::runtime_error("mmproj: tensor " + name + " element count mismatch (got " +
                                 std::to_string(elems) + ", expected " + std::to_string(expect) + ")");
    const uint64_t expect_bytes = gguf_tensor_bytes(t.type, t.ne, name);
    if (t.bytes != expect_bytes)
        throw std::runtime_error("mmproj: tensor " + name + " byte size mismatch");
    const auto raw = f.read(t);
    if (raw.size() != size_t(expect_bytes))
        throw std::runtime_error("mmproj: tensor " + name + " short read");
    std::vector<float> out(expect);
    if (t.type == GGML_F32) {
        std::memcpy(out.data(), raw.data(), raw.size());
    } else if (t.type == GGML_F16) {
        for (size_t i = 0; i < expect; ++i) {
            uint16_t b;
            std::memcpy(&b, raw.data() + 2 * i, 2);
            out[i] = f16_bits_to_f32(b);
        }
    } else {
        try {
            dequantize_host(t.type, raw.data(), out.data(), int64_t(expect));
        } catch (const std::exception & e) {
            throw std::runtime_error("mmproj: tensor " + name + " (type " + std::to_string(t.type) + "): " + e.what());
        }
    }
    return out;
}

}  // namespace

// Separable Pillow bicubic resampling (a = -0.5, 22-bit fixed-point weights, downscale antialiasing).
std::vector<uint8_t> vis_resize_pil_bicubic(const uint8_t * rgb, int in_w, int in_h, int out_w, int out_h) {
    if (out_w <= 0 || out_h <= 0 || out_w > 65536 || out_h > 65536)
        throw std::runtime_error("vision: invalid resize target");
    if (in_w == out_w && in_h == out_h)
        return std::vector<uint8_t>(rgb, rgb + size_t(in_w) * size_t(in_h) * 3);

    constexpr int kPrecBits = 22;
    auto bicubic = [](double x) -> double {
        if (x < 0.0) x = -x;
        constexpr double a = -0.5;
        if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
        if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
        return 0.0;
    };
    auto clip8 = [](int v) -> uint8_t {
        if (v < 0) return 0;
        if (v > 255) return 255;
        return uint8_t(v);
    };
    auto precompute = [&](int in_sz, int out_sz, std::vector<int> & bounds, std::vector<int32_t> & weights) -> int {
        const double scale = double(in_sz) / double(out_sz);
        const double filterscale = scale < 1.0 ? 1.0 : scale;
        const double support = 2.0 * filterscale;
        const int ksize = int(std::ceil(support)) * 2 + 1;
        std::vector<double> pw(size_t(out_sz) * size_t(ksize), 0.0);
        bounds.resize(size_t(out_sz) * 2);
        const double ss = 1.0 / filterscale;
        for (int xx = 0; xx < out_sz; ++xx) {
            const double center = (double(xx) + 0.5) * scale;
            int xmin = int(center - support + 0.5);
            if (xmin < 0) xmin = 0;
            int xmax = int(center + support + 0.5);
            if (xmax > in_sz) xmax = in_sz;
            xmax -= xmin;
            double ww = 0.0;
            for (int x = 0; x < xmax; ++x) {
                const double w = bicubic((double(x + xmin) - center + 0.5) * ss);
                pw[size_t(xx) * size_t(ksize) + size_t(x)] = w;
                ww += w;
            }
            if (ww != 0.0) {
                for (int x = 0; x < xmax; ++x) pw[size_t(xx) * size_t(ksize) + size_t(x)] /= ww;
            }
            bounds[size_t(xx) * 2 + 0] = xmin;
            bounds[size_t(xx) * 2 + 1] = xmax;
        }
        weights.resize(size_t(out_sz) * size_t(ksize));
        const double fxp_scale = std::ldexp(1.0, kPrecBits);
        for (size_t i = 0; i < pw.size(); ++i) {
            const double rounded = pw[i] * fxp_scale + (pw[i] < 0.0 ? -0.5 : 0.5);
            weights[i] = int32_t(rounded);
        }
        return ksize;
    };

    const uint8_t * cur = rgb;
    std::vector<uint8_t> tmp;
    if (out_w != in_w) {
        std::vector<int> bounds;
        std::vector<int32_t> weights;
        const int ksize = precompute(in_w, out_w, bounds, weights);
        tmp.resize(size_t(in_h) * size_t(out_w) * 3);
        for (int yy = 0; yy < in_h; ++yy) {
            const uint8_t * srow = cur + size_t(yy) * size_t(in_w) * 3;
            uint8_t * drow = tmp.data() + size_t(yy) * size_t(out_w) * 3;
            for (int xx = 0; xx < out_w; ++xx) {
                const int xmin = bounds[size_t(xx) * 2 + 0];
                const int xcnt = bounds[size_t(xx) * 2 + 1];
                const int32_t * kw = weights.data() + size_t(xx) * size_t(ksize);
                const uint8_t * p = srow + size_t(xmin) * 3;
                int32_t s0 = 1 << (kPrecBits - 1);
                int32_t s1 = s0;
                int32_t s2 = s0;
                for (int x = 0; x < xcnt; ++x) {
                    const int32_t w = kw[x];
                    s0 += p[0] * w;
                    s1 += p[1] * w;
                    s2 += p[2] * w;
                    p += 3;
                }
                drow[xx * 3 + 0] = clip8(s0 >> kPrecBits);
                drow[xx * 3 + 1] = clip8(s1 >> kPrecBits);
                drow[xx * 3 + 2] = clip8(s2 >> kPrecBits);
            }
        }
        cur = tmp.data();
    }
    if (out_h == in_h) return tmp;

    std::vector<int> bounds;
    std::vector<int32_t> weights;
    const int ksize = precompute(in_h, out_h, bounds, weights);
    const size_t row_elems = size_t(out_w) * 3;
    std::vector<uint8_t> out(row_elems * size_t(out_h));
    std::vector<int32_t> acc(row_elems);
    for (int yy = 0; yy < out_h; ++yy) {
        const int ymin = bounds[size_t(yy) * 2 + 0];
        const int ycnt = bounds[size_t(yy) * 2 + 1];
        const int32_t * kw = weights.data() + size_t(yy) * size_t(ksize);
        std::fill(acc.begin(), acc.end(), int32_t(1 << (kPrecBits - 1)));
        for (int y = 0; y < ycnt; ++y) {
            const uint8_t * srow = cur + size_t(ymin + y) * row_elems;
            const int32_t w = kw[y];
            for (size_t i = 0; i < row_elems; ++i) acc[i] += srow[i] * w;
        }
        uint8_t * drow = out.data() + size_t(yy) * row_elems;
        for (size_t i = 0; i < row_elems; ++i) drow[i] = clip8(acc[i] >> kPrecBits);
    }
    return out;
}

namespace {

struct Ds41Lin {
    Dev w, b;  // w: [out][in] BF16 (sm_80+) or FP16 (Volta); b: optional FP32 [out]
    int in = 0, out = 0;
};

struct Ds41VitBlock {
    Dev ln1w, ln2w;
    Ds41Lin qkv, o, gate, up, down;
};

class DeepSeek41V final : public VisionEncoder {
public:
    DeepSeek41V(const GgufFile & f, cudaStream_t s) : st(s), use_bf16(has_mma_m16n8()) {
        if (f.kv.count("clip.projector_type") == 0 || f.kv.at("clip.projector_type").str != "deepseek41v")
            throw std::runtime_error("mmproj: expected projector_type deepseek41v");
        auto check_i64 = [](double v, int64_t lo, int64_t hi) -> int64_t {
            if (!std::isfinite(v) || std::trunc(v) != v || v < double(lo) || v > double(hi))
                throw std::runtime_error("mmproj: unexpected DeepSeek-V4.1 vision shape");
            return int64_t(v);
        };
        auto req_int = [&](const char * k, int lo, int hi) -> int {
            return int(check_i64(f.num(k), lo, hi));
        };
        n_embd = req_int("clip.vision.embedding_length", 1, 65536);
        n_ff = req_int("clip.vision.feed_forward_length", 1, 262144);
        n_layer = req_int("clip.vision.block_count", 1, 256);
        n_head = req_int("clip.vision.attention.head_count", 1, 256);
        patch = req_int("clip.vision.patch_size", 1, 256);
        proj = req_int("clip.vision.projection_dim", 1, 65536);
        merge = int(check_i64(f.num("clip.vision.projector.scale_factor",
                                    f.num("clip.vision.spatial_merge_size", 3.0)), 1, 16));
        const double eps_d = f.num("clip.vision.attention.layer_norm_epsilon", 1e-6);
        const double rope_d = f.num("clip.vision.rope_theta", 10000.0);
        eps = float(eps_d);
        rope_theta = float(rope_d);
        min_px = check_i64(f.num("clip.vision.image_min_pixels", 295936.0), 0, int64_t(65536) * int64_t(65536));
        max_tok = 1024;
        if (!std::isfinite(eps_d) || !std::isfinite(eps) || eps <= 0.0f ||
            !std::isfinite(rope_d) || !std::isfinite(rope_theta) || rope_theta <= 0.0f ||
            (n_embd % n_head) != 0 || ((n_embd / n_head) % 4) != 0 ||
            int64_t(n_embd) * int64_t(merge) * int64_t(merge) > INT_MAX)
            throw std::runtime_error("mmproj: unexpected DeepSeek-V4.1 vision shape");
        const auto it_mean = f.kv.find("clip.vision.image_mean");
        if (it_mean != f.kv.end() && it_mean->second.arr.size() != 3)
            throw std::runtime_error("mmproj: invalid DeepSeek-V4.1 image_mean array length");
        const auto it_std = f.kv.find("clip.vision.image_std");
        if (it_std != f.kv.end() && it_std->second.arr.size() != 3)
            throw std::runtime_error("mmproj: invalid DeepSeek-V4.1 image_std array length");
        for (int c = 0; c < 3; ++c) {
            if (it_mean != f.kv.end()) mean[c] = float(it_mean->second.arr[size_t(c)]);
            if (it_std != f.kv.end()) stdv[c] = float(it_std->second.arr[size_t(c)]);
            if (!std::isfinite(mean[c]) || !std::isfinite(stdv[c]) || stdv[c] <= 0.0f)
                throw std::runtime_error("mmproj: invalid DeepSeek-V4.1 image normalization stats");
        }
        constexpr int64_t kMaxVisionTok = 65536;
        const int64_t cell_area = int64_t(patch) * int64_t(patch) * int64_t(merge) * int64_t(merge);
        const int64_t min_tok64 = std::max<int64_t>(1, (min_px + cell_area - 1) / cell_area);
        if (min_tok64 > kMaxVisionTok)
            throw std::runtime_error("mmproj: DeepSeek-V4.1 image_min_pixels exceeds token limit");
        min_tok = int(min_tok64);

        cb(cublasCreate(&blas.h));
        cb(cublasSetStream(blas, st));

        const size_t kk = size_t(3) * size_t(patch) * size_t(patch);
        patch_w = up_f32(host_f32(f, "v.patch_embd.weight", kk * size_t(n_embd)));
        if (f.tensors.count("v.patch_embd.bias"))
            patch_b = up_f32(host_f32(f, "v.patch_embd.bias", size_t(n_embd)));

        blk.resize(size_t(n_layer));
        for (int l = 0; l < n_layer; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            auto & B = blk[size_t(l)];
            B.ln1w = up_f32(host_f32(f, p + "ln1.weight", size_t(n_embd)));
            B.ln2w = up_f32(host_f32(f, p + "ln2.weight", size_t(n_embd)));
            B.qkv = load_lin(f, p + "attn_qkv", n_embd, 3 * n_embd);
            B.o = load_lin(f, p + "attn_out", n_embd, n_embd);
            B.gate = load_lin(f, p + "ffn_gate", n_embd, n_ff);
            B.up = load_lin(f, p + "ffn_up", n_embd, n_ff);
            B.down = load_lin(f, p + "ffn_down", n_ff, n_embd);
        }

        post_w = up_f32(host_f32(f, "v.post_ln.weight", size_t(n_embd)));
        const int unfold_w = n_embd * merge * merge;
        mm1 = load_lin(f, "mm.1", unfold_w, proj);
        mm2 = load_lin(f, "mm.2", proj, proj);

        tok_start = up_f32(host_f32(f, "v.token_embd.img_start", size_t(proj)));
        tok_newline = up_f32(host_f32(f, "v.image_newline", size_t(proj)));
        tok_end = up_f32(host_f32(f, "v.token_embd.img_end", size_t(proj)));
    }

    ~DeepSeek41V() override = default;

    int embd() const override { return proj; }
    int align() const override { return patch; }
    const char * pad_token() const override { return "<\xEF\xBD\x9C" "deepseek_image\xEF\xBD\x9C>"; }
    int min_tokens() const override { return min_tok; }
    int max_tokens() const override { return max_tok; }

    void set_token_limits(int mn, int mx) override {
        constexpr int kMaxVisionTok = 65536;
        if (mn > kMaxVisionTok || mx > kMaxVisionTok)
            throw std::invalid_argument("vision: token limit exceeds DeepSeek-V4.1 maximum (" +
                                        std::to_string(kMaxVisionTok) + ")");
        const int64_t cell_area = int64_t(patch) * int64_t(patch) * int64_t(merge) * int64_t(merge);
        int new_min_tok = min_tok;
        int64_t new_min_px = min_px;
        int new_max_tok = max_tok;
        if (mn > 0) {
            new_min_tok = mn;
            new_min_px = int64_t(mn) * cell_area;
        }
        if (mx > 0) {
            new_max_tok = std::max(mx, 16);
        }
        const int64_t max_px = int64_t(new_max_tok) * cell_area;
        if (new_min_px > max_px) {
            new_min_px = max_px;
            new_min_tok = int(std::max<int64_t>(1, (new_min_px + cell_area - 1) / cell_area));
        }
        min_tok = new_min_tok;
        min_px = new_min_px;
        max_tok = new_max_tok;
    }

    VisionImage preprocess(const uint8_t * rgb, int w, int h) const override {
        if (!rgb || w <= 0 || h <= 0) throw std::runtime_error("vision: empty image");
        int best_w = 0, best_h = 0;
        ds41_plan_image_grid(w, h, patch, merge, max_tok, min_px, best_w, best_h);
        if (best_w <= 0 || best_h <= 0 || (best_w % patch) != 0 || (best_h % patch) != 0)
            throw std::runtime_error("vision: invalid DeepSeek-V4.1 target grid");

        // PIL ImageOps.pad(color=127): aspect-preserving bicubic contain + centered paste on gray (127, 127, 127).
        int new_w = best_w, new_h = best_h;
        const double im_ratio = double(w) / double(h);
        const double dest_ratio = double(best_w) / double(best_h);
        if (im_ratio != dest_ratio) {
            if (im_ratio > dest_ratio)
                new_h = std::clamp(ds41_round_half_even(double(h) / double(w) * double(best_w)), 1, best_h);
            else
                new_w = std::clamp(ds41_round_half_even(double(w) / double(h) * double(best_h)), 1, best_w);
        }
        std::vector<uint8_t> resized = vis_resize_pil_bicubic(rgb, w, h, new_w, new_h);
        std::vector<uint8_t> canvas;
        const uint8_t * final_rgb = resized.data();
        if (new_w != best_w || new_h != best_h) {
            canvas.assign(size_t(best_w) * size_t(best_h) * 3, uint8_t(127));
            const int off_x = std::clamp(ds41_round_half_even(double(best_w - new_w) * 0.5), 0, best_w - new_w);
            const int off_y = std::clamp(ds41_round_half_even(double(best_h - new_h) * 0.5), 0, best_h - new_h);
            for (int y = 0; y < new_h; ++y) {
                std::memcpy(canvas.data() + (size_t(y + off_y) * size_t(best_w) + size_t(off_x)) * 3,
                            resized.data() + size_t(y) * size_t(new_w) * 3, size_t(new_w) * 3);
            }
            final_rgb = canvas.data();
        }

        VisionImage im;
        im.w = best_w;
        im.h = best_h;
        const size_t pixels = size_t(best_w) * size_t(best_h);
        im.chw.resize(3u * pixels);
        for (int c = 0; c < 3; ++c) {
            const float m = mean[c], inv_s = 1.0f / stdv[c];
            float * dst = im.chw.data() + size_t(c) * pixels;
            for (size_t i = 0; i < pixels; ++i)
                dst[i] = round_to_bf16_f32((float(final_rgb[i * 3 + size_t(c)]) / 255.0f - m) * inv_s);
        }
        return im;
    }

    size_t encode_bytes(const VisionImage & im) const override {
        return ds41_vision_encode_need(shape(), im.w / patch, im.h / patch);
    }

    const float * encode(const VisionImage & im, int & nx, int & ny, const MakeRoom & make_room) override {
        try {
            return encode_impl(im, nx, ny, make_room);
        } catch (...) {
            (void) cudaStreamSynchronize(st);
            (void) cudaGetLastError();
            release_scratch();
            d_out = Dev();
            throw;
        }
    }

private:
    const float * encode_impl(const VisionImage & im, int & nx, int & ny, const MakeRoom & make_room) {
        if (im.w <= 0 || im.h <= 0 || im.w > 65536 || im.h > 65536 || (im.w % patch) != 0 || (im.h % patch) != 0 ||
            im.chw.size() != size_t(3) * size_t(im.w) * size_t(im.h))
            throw std::runtime_error("vision: image not patch-aligned");
        const int pw = im.w / patch, ph = im.h / patch;
        const int64_t N64 = int64_t(pw) * int64_t(ph);
        if (N64 <= 0 || N64 > (int64_t(1) << 24))
            throw std::runtime_error("vision: patch count exceeds DeepSeek-V4.1 limit");
        const int N = int(N64);
        const int kk = 3 * patch * patch;
        const int D = n_embd, hd = D / n_head;
        const int nx_grid = (pw + merge - 1) / merge;
        const int ny_grid = (ph + merge - 1) / merge;
        const int n_grid = nx_grid * ny_grid;
        const int n_out = ny_grid * (nx_grid + 1) + 2;

        // Plain row-major patch extraction: t = py * pw + px, pos = (py, px).
        std::vector<float> cols(size_t(N) * size_t(kk));
        std::vector<int> pos(size_t(2) * size_t(N));
        for (int py = 0; py < ph; ++py) {
            for (int px = 0; px < pw; ++px) {
                const int t = py * pw + px;
                float * col = cols.data() + size_t(t) * size_t(kk);
                for (int c = 0; c < 3; ++c)
                    for (int ky = 0; ky < patch; ++ky)
                        for (int kx = 0; kx < patch; ++kx)
                            col[(c * patch + ky) * patch + kx] =
                                im.chw[(size_t(c) * size_t(im.h) + size_t(py * patch + ky)) * size_t(im.w) +
                                       size_t(px * patch + kx)];
                pos[size_t(2 * t)] = py;
                pos[size_t(2 * t + 1)] = px;
            }
        }

        const size_t need = encode_bytes(im);
        if (make_room) make_room(need, 0);
        try {
            allocate_scratch(pw, ph);
        } catch (const DeviceOutOfMemory & error) {
            if (!make_room) throw;
            const size_t retry_headroom = vision_retry_headroom(need, error.requested, error.free_at_fail);
            std::fprintf(stderr, "tqllm: %s; retrying with %zu MiB more headroom\n", error.what(), retry_headroom >> 20);
            (void) cudaGetLastError();
            release_scratch();
            d_out = Dev();
            make_room(need, retry_headroom);
            allocate_scratch(pw, ph);
        }

        ck(cudaMemcpyAsync(d_cols.p, cols.data(), cols.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        ck(cudaMemcpyAsync(d_pos.p, pos.data(), pos.size() * sizeof(int), cudaMemcpyHostToDevice, st));

        auto * X = d_x.as<float>();
        {
            const float one = 1.f, zero = 0.f;
            cb(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, D, N, kk, &one, patch_w.as<float>(), kk,
                           d_cols.as<float>(), kk, &zero, X, D));
            if (patch_b.p) tqllm_cuda::vis_bias(X, patch_b.as<float>(), N, D, false, st);
        }

        auto * T = d_t.as<float>();
        auto * QKV = d_qkv.as<float>();
        auto * A = d_a.as<float>();
        auto * G = d_g.as<float>();
        auto * U = d_u.as<float>();
        const float scale = 1.f / std::sqrt(float(hd));

        for (const auto & B : blk) {
            tqllm_cuda::vis_rms_norm(X, B.ln1w.as<float>(), T, N, D, eps, st);
            linear(B.qkv, T, QKV, N, false);
            tqllm_cuda::vis_rope(QKV, d_pos.as<int>(), N, n_head, hd, 3 * D, rope_theta, st);
            attention(QKV, A, N, hd, scale);
            linear(B.o, A, T, N, false);
            tqllm_cuda::vis_add(X, T, int64_t(N) * D, st);

            tqllm_cuda::vis_rms_norm(X, B.ln2w.as<float>(), T, N, D, eps, st);
            linear(B.gate, T, G, N, false);
            linear(B.up, T, U, N, false);
            tqllm_cuda::vis_swiglu(G, U, G, int64_t(N) * n_ff, st);
            linear(B.down, G, T, N, false);
            tqllm_cuda::vis_add(X, T, int64_t(N) * D, st);
        }

        tqllm_cuda::vis_rms_norm(X, post_w.as<float>(), T, N, D, eps, st);
        tqllm_cuda::vis_unfold_merge(T, G, ph, pw, D, merge, st);
        linear(mm1, G, U, n_grid, /*gelu_erf=*/true);
        linear(mm2, U, G, n_grid, /*gelu_erf=*/false);
        tqllm_cuda::vis_assemble_ds41(G, tok_start.as<float>(), tok_newline.as<float>(), tok_end.as<float>(),
                                      d_out.as<float>(), nx_grid, ny_grid, proj, st);
        ck(cudaGetLastError());
        ck(cudaStreamSynchronize(st));
        release_scratch();

        // DS41 uses 1D RoPE (no M-RoPE), so returning (nx = n_out, ny = 1) keeps nx * ny == n_out cleanly.
        nx = n_out;
        ny = 1;
        return d_out.as<float>();
    }

    Dev up_f32(const std::vector<float> & v) {
        Dev d(v.size() * sizeof(float));
        ck(cudaMemcpy(d.p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
        return d;
    }

    Ds41Lin load_lin(const GgufFile & f, const std::string & p, int in, int out) {
        Ds41Lin L;
        L.in = in;
        L.out = out;
        const std::string wn = p + ".weight";
        const auto it = f.tensors.find(wn);
        if (it == f.tensors.end()) throw std::runtime_error("mmproj: missing tensor " + wn);
        const size_t expect = size_t(in) * size_t(out);
        if (use_bf16 && it->second.type == GGML_BF16) {
            const auto raw = f.read(it->second);
            if (raw.size() != expect * 2) throw std::runtime_error("mmproj: unexpected byte size for " + wn);
            L.w = Dev(raw.size());
            ck(cudaMemcpy(L.w.p, raw.data(), raw.size(), cudaMemcpyHostToDevice));
        } else {
            const auto w = host_f32(f, wn, expect);
            std::vector<uint16_t> packed(expect);
            if (use_bf16) {
                for (size_t i = 0; i < expect; ++i) packed[i] = f32_to_bf16_bits(w[i]);
            } else {
                for (size_t i = 0; i < expect; ++i) packed[i] = f32_to_f16_bits(w[i]);
            }
            L.w = Dev(packed.size() * 2);
            ck(cudaMemcpy(L.w.p, packed.data(), packed.size() * 2, cudaMemcpyHostToDevice));
        }
        const std::string bn = p + ".bias";
        if (f.tensors.count(bn)) L.b = up_f32(host_f32(f, bn, size_t(out)));
        return L;
    }

    Ds41VisionShape shape() const { return {n_embd, n_ff, patch, proj, merge, QB}; }

    void allocate_scratch(int pw, int ph) {
        const Ds41VisionBuffers b = ds41_vision_buffers(shape(), pw, ph);
        d_cols = Dev(b.cols);
        d_pos = Dev(b.pos);
        d_x = Dev(b.x);
        d_t = Dev(b.t);
        d_qkv = Dev(b.qkv);
        d_a = Dev(b.a);
        d_g = Dev(b.g);
        d_u = Dev(b.u);
        d_h = Dev(b.h);
        d_s = Dev(b.s);
        d_out = Dev(b.out);
    }

    void release_scratch() {
        d_cols = Dev();
        d_pos = Dev();
        d_x = Dev();
        d_t = Dev();
        d_qkv = Dev();
        d_a = Dev();
        d_g = Dev();
        d_u = Dev();
        d_h = Dev();
        d_s = Dev();
    }

    void linear(const Ds41Lin & L, const float * x, float * y, int n, bool gelu_erf) {
        const float one = 1.f, zero = 0.f;
        if (use_bf16) {
            tqllm_cuda::vis_f32_to_bf16(x, d_h.as<__nv_bfloat16>(), int64_t(n) * L.in, st);
            cb(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, L.out, n, L.in, &one, L.w.p, CUDA_R_16BF, L.in,
                            d_h.p, CUDA_R_16BF, L.in, &zero, y, CUDA_R_32F, L.out, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT));
        } else {
            tqllm_cuda::vis_f32_to_h(x, d_h.as<__half>(), int64_t(n) * L.in, st);
            cb(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, L.out, n, L.in, &one, L.w.p, CUDA_R_16F, L.in,
                            d_h.p, CUDA_R_16F, L.in, &zero, y, CUDA_R_32F, L.out, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT));
        }
        if (gelu_erf) {
            tqllm_cuda::vis_bias_gelu_erf(y, L.b.as<float>(), n, L.out, st);
        } else if (L.b.p) {
            tqllm_cuda::vis_bias(y, L.b.as<float>(), n, L.out, false, st);
        }
    }

    void attention(const float * qkv, float * out, int N, int hd, float scale) {
        const int D = n_embd, ld = 3 * D;
        const float one = 1.f, zero = 0.f;
        float * S = d_s.as<float>();
        for (int h = 0; h < n_head; ++h) {
            for (int q0 = 0; q0 < N; q0 += QB) {
                const int qb = std::min(QB, N - q0);
                const float * Q = qkv + size_t(q0) * size_t(ld) + h * hd;
                const float * K = qkv + D + h * hd;
                const float * V = qkv + 2 * D + h * hd;
                cb(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, qb, hd, &scale, K, ld, Q, ld, &zero, S, N));
                tqllm_cuda::vis_softmax_rows(S, qb, N, st);
                cb(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, hd, qb, N, &one, V, ld, S, N, &zero,
                               out + size_t(q0) * size_t(D) + h * hd, D));
            }
        }
    }

    cudaStream_t st = nullptr;
    CublasHandle blas;
    bool use_bf16 = false;
    int n_embd = 0, n_ff = 0, n_layer = 0, n_head = 0, patch = 14, proj = 5120, merge = 3;
    int min_tok = 168, max_tok = 1024;
    int64_t min_px = 295936;
    float eps = 1e-6f, rope_theta = 10000.0f;
    float mean[3] = {0.5f, 0.5f, 0.5f}, stdv[3] = {0.5f, 0.5f, 0.5f};
    Dev patch_w, patch_b, post_w, tok_start, tok_newline, tok_end;
    std::vector<Ds41VitBlock> blk;
    Ds41Lin mm1, mm2;
    Dev d_cols, d_pos, d_x, d_t, d_qkv, d_a, d_g, d_u, d_h, d_s, d_out;
    static constexpr int QB = 1024;
};

}  // namespace

std::unique_ptr<VisionEncoder> make_deepseek41_vision(const GgufFile & f, cudaStream_t stream) {
    return std::make_unique<DeepSeek41V>(f, stream);
}

}  // namespace tqllm
