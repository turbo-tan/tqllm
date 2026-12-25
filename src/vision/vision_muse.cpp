// Muse-Glimmer-1.5 vision encoder:
// 50-layer ViT (LayerNorm 1e-5, 3:1 window:full attention, axial 2D RoPE with +1 offset,
// bilinear grid_sample pos_embed with xy swap, GELU-erf MLP with bias) + 2x2 pixel_shuffle +
// bias-free GELU adapter (6144->4096->4096) + projection (4096->6656) + weightless RMSNorm.
//
// Zero-idle-VRAM streaming design: all 50 ViT BF16 layers (~3.5 GiB) remain in disk/OS page cache
// and stream one layer at a time (~71 MiB) through a single transient GPU buffer freed when encode() returns.
#include "vision_internal.hpp"

#include "dequant.hpp"
#include "device_caps.hpp"
#include "nlohmann/json.hpp"
#include "os_file.hpp"
#include "safetensors.hpp"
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
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm {
namespace {

namespace fs = std::filesystem;

void ck(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("vision: ") + cudaGetErrorString(e));
}
void cb(cublasStatus_t s) {
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("vision: cuBLAS error " + std::to_string(int(s)));
}

struct DeviceOutOfMemory : std::runtime_error { using std::runtime_error::runtime_error; };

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
                                    (info == cudaSuccess ? " (" + std::to_string(free_b) + " bytes free)" : ""));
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

float bf16_bits_to_f32(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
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

std::string slurp_file(const fs::path & p) {
    constexpr uint64_t kMaxJsonBytes = uint64_t(64) << 20;
    std::error_code ec;
    const auto sz = fs::file_size(p, ec);
    if (!ec && sz > kMaxJsonBytes) throw std::runtime_error("vision: config file too large: " + p.string());
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("vision: cannot read " + p.string());
    std::ostringstream ss;
    ss << in.rdbuf();
    if (in.bad()) throw std::runtime_error("vision: failed reading " + p.string());
    return ss.str();
}

uint32_t st_dtype_to_ggml(const std::string & dt, const std::string & name) {
    if (dt == "BF16") return GGML_BF16;
    if (dt == "F16") return GGML_F16;
    if (dt == "F32") return GGML_F32;
    throw std::runtime_error("vision: unsupported dtype '" + dt + "' for " + name);
}

struct TensorSlice {
    std::string name;
    std::string file;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    uint32_t type = GGML_BF16;
    size_t elems = 0;
    std::vector<char> inline_raw;
};

struct MuseLayerRefs {
    TensorSlice norm1_w, norm1_b;
    TensorSlice q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b;
    TensorSlice norm2_w, norm2_b;
    TensorSlice fc1_w, fc1_b, fc2_w, fc2_b;
};

int64_t check_i64(double v, int64_t lo, int64_t hi, const char * label) {
    if (!std::isfinite(v) || std::trunc(v) != v || v < double(lo) || v > double(hi))
        throw std::runtime_error(std::string("vision: invalid Muse ") + label);
    return int64_t(v);
}

int json_int(const Json & o, const char * k, int def_v, int lo, int hi) {
    const Json * v = o.get(k);
    if (!v || v->kind == Json::Null) return def_v;
    if (v->kind != Json::Number) throw std::runtime_error(std::string("vision: expected integer for ") + k);
    return int(check_i64(v->num, lo, hi, k));
}

float json_f32(const Json & o, const char * k, float def_v) {
    const Json * v = o.get(k);
    if (!v || v->kind == Json::Null) return def_v;
    if (v->kind != Json::Number || !std::isfinite(v->num))
        throw std::runtime_error(std::string("vision: expected finite number for ") + k);
    return float(v->num);
}

std::string json_str(const Json & o, const char * k, const std::string & def_v) {
    const Json * v = o.get(k);
    if (!v || v->kind == Json::Null) return def_v;
    if (v->kind != Json::String) throw std::runtime_error(std::string("vision: expected string for ") + k);
    return v->str;
}

// Separable Pillow Lanczos-3 resampling (22-bit fixed-point weights, downscale antialiasing).
std::vector<uint8_t> resize_pil_lanczos(const uint8_t * rgb, int in_w, int in_h, int out_w, int out_h) {
    if (out_w <= 0 || out_h <= 0 || out_w > 65536 || out_h > 65536)
        throw std::runtime_error("vision: invalid resize target");
    if (in_w == out_w && in_h == out_h)
        return std::vector<uint8_t>(rgb, rgb + size_t(in_w) * size_t(in_h) * 3);

    constexpr int kPrecBits = 22;
    constexpr double kPi = 3.14159265358979323846;
    auto sinc_filter = [&](double x) -> double {
        if (x == 0.0) return 1.0;
        const double pix = kPi * x;
        return std::sin(pix) / pix;
    };
    auto lanczos3 = [&](double x) -> double {
        if (x < 0.0) x = -x;
        if (x < 3.0) return sinc_filter(x) * sinc_filter(x / 3.0);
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
        const double support = 3.0 * filterscale;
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
                const double w = lanczos3((double(x + xmin) - center + 0.5) * ss);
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

// Match MuseGlimmerImageProcessor.smart_resize(height, width, patch_size * merge_size, max_tokens).
void muse_smart_resize(int height, int width, int unit, int max_tokens, int & out_h, int & out_w) {
    if (height <= 0 || width <= 0 || unit <= 0 || max_tokens < 1)
        throw std::runtime_error("vision: invalid Muse image dimensions");
    double ideal_h = double(height) / double(unit);
    double ideal_w = double(width) / double(unit);
    const double ratio = ideal_h > 0.0 ? (ideal_w / ideal_h) : 1.0;
    if (ideal_h * ideal_w > double(max_tokens)) {
        ideal_h = std::sqrt(double(max_tokens) / ratio);
        ideal_w = ideal_h * ratio;
    }
    const int fh = int(std::floor(ideal_h)), ch = int(std::ceil(ideal_h));
    const int fw = int(std::floor(ideal_w)), cw = int(std::ceil(ideal_w));
    const double target_ar = double(height) / double(width);

    int best_h = 0, best_w = 0;
    double best_err = std::numeric_limits<double>::infinity();
    for (int ph : {fh, ch}) {
        for (int pw : {fw, cw}) {
            if (ph < 1 || pw < 1 || int64_t(ph) * int64_t(pw) > int64_t(max_tokens)) continue;
            const double err = std::fabs(double(ph) / double(pw) - target_ar);
            if (err < best_err) {
                best_err = err;
                best_h = ph;
                best_w = pw;
            }
        }
    }
    if (best_h == 0 || best_w == 0) {
        best_h = std::max(1, ds41_round_half_even(ideal_h));
        best_w = std::max(1, ds41_round_half_even(ideal_w));
        while (int64_t(best_h) * int64_t(best_w) > int64_t(max_tokens) && (best_h > 1 || best_w > 1)) {
            if (best_h >= best_w && best_h > 1) --best_h;
            else if (best_w > 1) --best_w;
            else break;
        }
    }
    out_h = best_h * unit;
    out_w = best_w * unit;
}

class MuseVision final : public VisionEncoder {
public:
    explicit MuseVision(cudaStream_t s) : st(s), use_bf16(has_mma_m16n8()) {
        cb(cublasCreate(&blas.h));
        cb(cublasSetStream(blas, st));
    }

    ~MuseVision() override = default;

    void load_hf(const std::string & dir_str) {
        const fs::path dir(dir_str);
        const Json root = parse_json(slurp_file(dir / "config.json"));
        if (root.kind != Json::Object) throw std::runtime_error("vision: invalid config.json");
        const Json * vc = root.get("vision_config");
        if (!vc || vc->kind != Json::Object)
            throw std::runtime_error("vision: config.json has no vision_config object");
        const Json * tc = root.get("text_config");

        n_embd = json_int(*vc, "hidden_size", 1536, 1, 65536);
        n_ff = json_int(*vc, "intermediate_size", 8960, 1, 262144);
        n_layer = json_int(*vc, "num_hidden_layers", 50, 1, 256);
        n_head = json_int(*vc, "num_attention_heads", 16, 1, 256);
        patch = json_int(*vc, "patch_size", 14, 1, 256);
        patch_temporal = json_int(*vc, "patch_temporal", 2, 1, 16);
        merge = json_int(*vc, "merge_size", 2, 1, 16);
        pos_h = json_int(*vc, "pos_emb_height", 32, 1, 512);
        pos_w = json_int(*vc, "pos_emb_width", 32, 1, 512);
        eps = json_f32(*vc, "layer_norm_eps", 1e-5f);
        if (const Json * rp = vc->get("rope_parameters"); rp && rp->kind == Json::Object) {
            rope_theta = json_f32(*rp, "rope_theta", 10000.0f);
        } else {
            rope_theta = json_f32(*vc, "rope_theta", 10000.0f);
        }

        if (tc && tc->kind == Json::Object) {
            proj = json_int(*tc, "hidden_size", 6656, 1, 65536);
            text_eps = json_f32(*tc, "rms_norm_eps", 1e-5f);
        } else {
            proj = json_int(root, "hidden_size", 6656, 1, 65536);
            text_eps = json_f32(root, "rms_norm_eps", 1e-5f);
        }
        proj_hidden = json_int(root, "projector_hidden_size", 4096, 1, 65536);
        const int out_h = json_int(root, "out_hidden_size", n_embd * merge * merge, 1, 65536);
        if (out_h != n_embd * merge * merge)
            throw std::runtime_error("vision: Muse out_hidden_size mismatch");
        const std::string hidden_act = json_str(*vc, "hidden_act", "gelu");
        const std::string proj_act = json_str(root, "projector_hidden_act", "gelu");
        vit_gelu_tanh = (hidden_act == "gelu_pytorch_tanh" || hidden_act == "gelu_new");
        proj_gelu_tanh = (proj_act == "gelu_pytorch_tanh" || proj_act == "gelu_new");
        if ((!vit_gelu_tanh && hidden_act != "gelu") || (!proj_gelu_tanh && proj_act != "gelu"))
            throw std::runtime_error("vision: unsupported Muse activation");

        layer_full.assign(size_t(n_layer), false);
        if (const Json * lt = vc->get("layer_types"); lt && lt->kind == Json::Array) {
            if (lt->arr.size() != size_t(n_layer))
                throw std::runtime_error("vision: Muse layer_types length mismatch");
            for (int l = 0; l < n_layer; ++l) {
                if (lt->arr[size_t(l)].kind != Json::String)
                    throw std::runtime_error("vision: Muse layer_types entry must be string");
                const std::string & s = lt->arr[size_t(l)].str;
                if (s == "full_attention") layer_full[size_t(l)] = true;
                else if (s == "window_attention") layer_full[size_t(l)] = false;
                else throw std::runtime_error("vision: unknown Muse layer_type '" + s + "'");
            }
        } else {
            for (int l = 0; l < n_layer; ++l)
                layer_full[size_t(l)] = ((l + 1) % 4 == 0) || (l == n_layer - 1);
        }

        const fs::path pp_path = dir / "preprocessor_config.json";
        std::error_code ec;
        if (fs::is_regular_file(pp_path, ec)) {
            const Json pp = parse_json(slurp_file(pp_path));
            if (pp.kind == Json::Object) {
                const Json * ip = pp.get("image_processor");
                const Json & cfg = (ip && ip->kind == Json::Object) ? *ip : pp;
                max_tok = json_int(cfg, "max_image_tokens", max_tok, 1, 65536);
                read_stats_arr(cfg.get("image_mean"), mean, false);
                read_stats_arr(cfg.get("image_std"), stdv, true);
            }
        }
        validate_hyperparams();

        const auto index = safetensors_index(dir);
        const std::string P = index.count("model.vision_tower.patch_embedder.patch_embedding.weight")
            ? "model."
            : "";
        auto req_st = [&](const std::string & name, std::initializer_list<uint64_t> shape) -> TensorSlice {
            const auto it = index.find(name);
            if (it == index.end()) throw std::runtime_error("vision: missing safetensor " + name);
            const SafeTensor & t = it->second;
            if (t.shape.size() != shape.size())
                throw std::runtime_error("vision: rank mismatch for " + name);
            size_t elems = 1;
            size_t si = 0;
            for (uint64_t expect_d : shape) {
                if (t.shape[si++] != expect_d)
                    throw std::runtime_error("vision: shape mismatch for " + name);
                elems *= size_t(expect_d);
            }
            const uint32_t ggml_t = st_dtype_to_ggml(t.dtype, name);
            const size_t expect_b = elems * (ggml_t == GGML_F32 ? 4u : 2u);
            if (t.bytes != uint64_t(expect_b))
                throw std::runtime_error("vision: byte size mismatch for " + name);
            return TensorSlice{name, t.file, t.begin, t.bytes, ggml_t, elems, {}};
        };

        const uint64_t kk = uint64_t(patch_temporal) * 3u * uint64_t(patch) * uint64_t(patch);
        patch_emb_ref = req_st(P + "vision_tower.patch_embedder.patch_embedding.weight", {uint64_t(n_embd), kk});
        pos_emb_ref = req_st(P + "vision_tower.patch_embedder.position_embedding_table.weight",
                             {uint64_t(pos_h) * uint64_t(pos_w), uint64_t(n_embd)});
        ln_pre_w_ref = req_st(P + "vision_tower.ln_pre.weight", {uint64_t(n_embd)});
        ln_pre_b_ref = req_st(P + "vision_tower.ln_pre.bias", {uint64_t(n_embd)});

        layers.resize(size_t(n_layer));
        for (int l = 0; l < n_layer; ++l) {
            const std::string p = P + "vision_tower.layers." + std::to_string(l) + ".";
            auto & L = layers[size_t(l)];
            L.norm1_w = req_st(p + "norm1.weight", {uint64_t(n_embd)});
            L.norm1_b = req_st(p + "norm1.bias", {uint64_t(n_embd)});
            L.q_w = req_st(p + "attn.q_proj.weight", {uint64_t(n_embd), uint64_t(n_embd)});
            L.q_b = req_st(p + "attn.q_proj.bias", {uint64_t(n_embd)});
            L.k_w = req_st(p + "attn.k_proj.weight", {uint64_t(n_embd), uint64_t(n_embd)});
            L.k_b = req_st(p + "attn.k_proj.bias", {uint64_t(n_embd)});
            L.v_w = req_st(p + "attn.v_proj.weight", {uint64_t(n_embd), uint64_t(n_embd)});
            L.v_b = req_st(p + "attn.v_proj.bias", {uint64_t(n_embd)});
            L.o_w = req_st(p + "attn.proj.weight", {uint64_t(n_embd), uint64_t(n_embd)});
            L.o_b = req_st(p + "attn.proj.bias", {uint64_t(n_embd)});
            L.norm2_w = req_st(p + "norm2.weight", {uint64_t(n_embd)});
            L.norm2_b = req_st(p + "norm2.bias", {uint64_t(n_embd)});
            L.fc1_w = req_st(p + "mlp.fc1.weight", {uint64_t(n_ff), uint64_t(n_embd)});
            L.fc1_b = req_st(p + "mlp.fc1.bias", {uint64_t(n_ff)});
            L.fc2_w = req_st(p + "mlp.fc2.weight", {uint64_t(n_embd), uint64_t(n_ff)});
            L.fc2_b = req_st(p + "mlp.fc2.bias", {uint64_t(n_embd)});
        }

        ln_post_w_ref = req_st(P + "vision_tower.ln_post.weight", {uint64_t(n_embd)});
        ln_post_b_ref = req_st(P + "vision_tower.ln_post.bias", {uint64_t(n_embd)});
        const uint64_t m2d = uint64_t(n_embd) * uint64_t(merge) * uint64_t(merge);
        fc1_ref = req_st(P + "vision_adapter.fc1.weight", {uint64_t(proj_hidden), m2d});
        fc2_ref = req_st(P + "vision_adapter.fc2.weight", {uint64_t(proj_hidden), uint64_t(proj_hidden)});
        proj_ref = req_st(P + "vision_projection.weight", {uint64_t(proj), uint64_t(proj_hidden)});
    }

    void load_gguf(const GgufFile & f) {
        if (f.kv.count("clip.projector_type") == 0 || f.kv.at("clip.projector_type").str != "muse_glimmer")
            throw std::runtime_error("mmproj: expected projector_type muse_glimmer");
        auto req_i = [&](const char * k, int lo, int hi) -> int {
            return int(check_i64(f.num(k), lo, hi, k));
        };
        n_embd = req_i("clip.vision.embedding_length", 1, 65536);
        n_ff = req_i("clip.vision.feed_forward_length", 1, 262144);
        n_layer = req_i("clip.vision.block_count", 1, 256);
        n_head = req_i("clip.vision.attention.head_count", 1, 256);
        patch = req_i("clip.vision.patch_size", 1, 256);
        patch_temporal = int(check_i64(f.num("clip.vision.patch_temporal", 2.0), 1, 16, "patch_temporal"));
        merge = int(check_i64(f.num("clip.vision.spatial_merge_size", 2.0), 1, 16, "spatial_merge_size"));
        pos_h = int(check_i64(f.num("clip.vision.pos_emb_height", 32.0), 1, 512, "pos_emb_height"));
        pos_w = int(check_i64(f.num("clip.vision.pos_emb_width", double(pos_h)), 1, 512, "pos_emb_width"));
        proj = req_i("clip.vision.projection_dim", 1, 65536);
        proj_hidden = int(check_i64(f.num("clip.vision.projector_hidden_size", 4096.0), 1, 65536, "projector_hidden_size"));
        eps = float(f.num("clip.vision.attention.layer_norm_epsilon", 1e-5));
        text_eps = float(f.num("clip.vision.text_rms_norm_epsilon", double(eps)));
        rope_theta = float(f.num("clip.vision.rope_theta", 10000.0));
        max_tok = int(check_i64(f.num("clip.vision.max_image_tokens", 4096.0), 1, 65536, "max_image_tokens"));

        if (const auto it = f.kv.find("clip.vision.image_mean"); it != f.kv.end()) {
            if (it->second.arr.size() != 3) throw std::runtime_error("mmproj: image_mean must have 3 values");
            for (int c = 0; c < 3; ++c) {
                mean[c] = float(it->second.arr[size_t(c)]);
                if (!std::isfinite(mean[c])) throw std::runtime_error("mmproj: non-finite image_mean");
            }
        }
        if (const auto it = f.kv.find("clip.vision.image_std"); it != f.kv.end()) {
            if (it->second.arr.size() != 3) throw std::runtime_error("mmproj: image_std must have 3 values");
            for (int c = 0; c < 3; ++c) {
                stdv[c] = float(it->second.arr[size_t(c)]);
                if (!std::isfinite(stdv[c]) || stdv[c] <= 0.0f)
                    throw std::runtime_error("mmproj: invalid image_std");
            }
        }

        layer_full.assign(size_t(n_layer), false);
        if (const auto it = f.kv.find("clip.vision.layer_types"); it != f.kv.end()) {
            if (!it->second.strs.empty()) {
                if (it->second.strs.size() != size_t(n_layer))
                    throw std::runtime_error("mmproj: layer_types length mismatch");
                for (int l = 0; l < n_layer; ++l)
                    layer_full[size_t(l)] = (it->second.strs[size_t(l)] == "full_attention");
            } else if (!it->second.arr.empty()) {
                if (it->second.arr.size() != size_t(n_layer))
                    throw std::runtime_error("mmproj: layer_types length mismatch");
                for (int l = 0; l < n_layer; ++l)
                    layer_full[size_t(l)] = (it->second.arr[size_t(l)] != 0.0);
            }
        } else {
            for (int l = 0; l < n_layer; ++l)
                layer_full[size_t(l)] = ((l + 1) % 4 == 0) || (l == n_layer - 1);
        }

        validate_hyperparams();

        auto req_g = [&](const std::string & name, std::initializer_list<uint64_t> expect_ne) -> TensorSlice {
            const auto it = f.tensors.find(name);
            if (it == f.tensors.end()) throw std::runtime_error("mmproj: missing tensor " + name);
            const GgufTensor & t = it->second;
            if (t.ne.size() != expect_ne.size())
                throw std::runtime_error("mmproj: rank mismatch for " + name);
            uint64_t elems = 1;
            size_t di = 0;
            for (uint64_t d : expect_ne) {
                if (t.ne[di++] != d || d == 0 || elems > std::numeric_limits<uint64_t>::max() / d)
                    throw std::runtime_error("mmproj: shape mismatch for " + name);
                elems *= d;
            }
            if (t.type == GGML_X3 || t.type == GGML_MXFP8 || t.type == GGML_TQ3 || t.type == GGML_TQ4)
                throw std::runtime_error("mmproj: unsupported tensor type " + std::to_string(t.type) + " for " + name);
            const uint64_t expect_b = gguf_tensor_bytes(t.type, t.ne, name);
            if (t.bytes != expect_b)
                throw std::runtime_error("mmproj: byte size mismatch for " + name);
            TensorSlice sl;
            sl.name = name;
            sl.type = t.type;
            sl.elems = size_t(elems);
            sl.bytes = t.bytes;
            if (!t.make && t.parts.empty()) {
                sl.file = t.file.empty() ? f.path : t.file;
                sl.offset = t.offset;
            } else {
                sl.inline_raw = f.read(t);
            }
            return sl;
        };

        const uint64_t kk = uint64_t(patch_temporal) * 3u * uint64_t(patch) * uint64_t(patch);
        patch_emb_ref = req_g("v.patch_embd.weight", {kk, uint64_t(n_embd)});
        pos_emb_ref = req_g("v.position_embd.weight", {uint64_t(n_embd), uint64_t(pos_h) * uint64_t(pos_w)});
        ln_pre_w_ref = req_g("v.pre_ln.weight", {uint64_t(n_embd)});
        ln_pre_b_ref = req_g("v.pre_ln.bias", {uint64_t(n_embd)});

        layers.resize(size_t(n_layer));
        for (int l = 0; l < n_layer; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            auto & L = layers[size_t(l)];
            L.norm1_w = req_g(p + "ln1.weight", {uint64_t(n_embd)});
            L.norm1_b = req_g(p + "ln1.bias", {uint64_t(n_embd)});
            L.q_w = req_g(p + "attn_q.weight", {uint64_t(n_embd), uint64_t(n_embd)});
            L.q_b = req_g(p + "attn_q.bias", {uint64_t(n_embd)});
            L.k_w = req_g(p + "attn_k.weight", {uint64_t(n_embd), uint64_t(n_embd)});
            L.k_b = req_g(p + "attn_k.bias", {uint64_t(n_embd)});
            L.v_w = req_g(p + "attn_v.weight", {uint64_t(n_embd), uint64_t(n_embd)});
            L.v_b = req_g(p + "attn_v.bias", {uint64_t(n_embd)});
            L.o_w = req_g(p + "attn_out.weight", {uint64_t(n_embd), uint64_t(n_embd)});
            L.o_b = req_g(p + "attn_out.bias", {uint64_t(n_embd)});
            L.norm2_w = req_g(p + "ln2.weight", {uint64_t(n_embd)});
            L.norm2_b = req_g(p + "ln2.bias", {uint64_t(n_embd)});
            L.fc1_w = req_g(p + "ffn_up.weight", {uint64_t(n_embd), uint64_t(n_ff)});
            L.fc1_b = req_g(p + "ffn_up.bias", {uint64_t(n_ff)});
            L.fc2_w = req_g(p + "ffn_down.weight", {uint64_t(n_ff), uint64_t(n_embd)});
            L.fc2_b = req_g(p + "ffn_down.bias", {uint64_t(n_embd)});
        }

        ln_post_w_ref = req_g("v.post_ln.weight", {uint64_t(n_embd)});
        ln_post_b_ref = req_g("v.post_ln.bias", {uint64_t(n_embd)});
        const uint64_t m2d = uint64_t(n_embd) * uint64_t(merge) * uint64_t(merge);
        fc1_ref = req_g("mm.fc1.weight", {m2d, uint64_t(proj_hidden)});
        fc2_ref = req_g("mm.fc2.weight", {uint64_t(proj_hidden), uint64_t(proj_hidden)});
        proj_ref = req_g("mm.proj.weight", {uint64_t(proj_hidden), uint64_t(proj)});
    }

    int embd() const override { return proj; }
    int align() const override { return patch * merge; }
    const char * pad_token() const override { return "<|patch|>"; }
    const char * image_start_token() const override { return "<|image_start|>"; }
    const char * image_end_token() const override { return "<|image_end|>"; }
    int min_tokens() const override { return min_tok; }
    int max_tokens() const override { return max_tok; }

    void set_token_limits(int mn, int mx) override {
        constexpr int kMaxVisionTok = 65536;
        if (mn > kMaxVisionTok || mx > kMaxVisionTok)
            throw std::invalid_argument("vision: token limit exceeds Muse maximum");
        if (mn > 0) min_tok = mn;
        if (mx > 0) max_tok = mx;
        if (min_tok > max_tok) min_tok = max_tok;
    }

    VisionImage preprocess(const uint8_t * rgb, int w, int h) const override {
        if (!rgb || w <= 0 || h <= 0) throw std::runtime_error("vision: empty image");
        int th = 0, tw = 0;
        muse_smart_resize(h, w, align(), max_tok, th, tw);
        std::vector<uint8_t> resized = resize_pil_lanczos(rgb, w, h, tw, th);

        VisionImage im;
        im.w = tw;
        im.h = th;
        const size_t pixels = size_t(tw) * size_t(th);
        im.chw.resize(3u * pixels);
        for (int c = 0; c < 3; ++c) {
            const float m = mean[c], inv_s = 1.0f / stdv[c];
            float * dst = im.chw.data() + size_t(c) * pixels;
            for (size_t i = 0; i < pixels; ++i) {
                dst[i] = (float(resized[i * 3u + size_t(c)]) / 255.0f - m) * inv_s;
            }
        }
        return im;
    }

    size_t largest_encode_bytes() const override {  // the buffers follow the patch count, not the shape
        const Buffers b = calc_buffers(merge * max_tok, merge);
        return b.total() + 2 * b.out + kVisionMarginBytes;
    }
    size_t encode_bytes(const VisionImage & im) const override {
        if (im.w <= 0 || im.h <= 0) return kVisionMarginBytes;
        const int pw = im.w / patch, ph = im.h / patch;
        const Buffers b = calc_buffers(pw, ph);
        return b.total() + 2 * b.out + kVisionMarginBytes;
    }

    const float * encode(const VisionImage & im, int & nx, int & ny, const MakeRoom & make_room) override {
        try {
            return encode_impl(im, nx, ny, make_room);
        } catch (...) {
            (void)cudaStreamSynchronize(st);
            (void)cudaGetLastError();
            release_scratch();
            d_out = Dev();
            throw;
        }
    }

private:
    struct Buffers {
        // work: the input patches, then a layer's QKV and attention output, then its MLP rows; never two of them at once
        size_t layer_w, small_w, pos, idx, x, t, work, h, s, out;
        size_t total() const { return layer_w + small_w + pos + idx + x + t + work + h + s + out; }
    };

    Buffers calc_buffers(int pw, int ph) const {
        if (pw <= 0 || ph <= 0 || (pw % merge) != 0 || (ph % merge) != 0)
            return Buffers{};
        const size_t N = size_t(pw) * size_t(ph);
        const size_t D = size_t(n_embd), FF = size_t(n_ff), P = size_t(proj), PH = size_t(proj_hidden);
        const size_t kk = size_t(patch_temporal) * 3u * size_t(patch) * size_t(patch);
        const size_t m2 = size_t(merge) * size_t(merge);
        const size_t nx = size_t(pw / merge), ny = size_t(ph / merge);
        const size_t n_out = nx * ny;

        Buffers b;
        const size_t vit_layer_b = (4u * D * D + 2u * D * FF) * 2u;
        const size_t proj_stage_b = std::max({D * m2 * PH, PH * PH, P * PH}) * 2u;
        b.layer_w = std::max(vit_layer_b, proj_stage_b);
        // patch_w (D*kk) + ln_pre (2*D) + ln_post (2*D) + per-layer norms/biases (11*D + FF)
        b.small_w = (D * kk + 15u * D + FF) * 4u;
        b.pos = N * 2u * 4u;
        b.idx = 2u * N * 4u;  // window_index + reverse_indices
        b.x = N * D * 4u;
        b.t = std::max({N * D, n_out * D * m2, n_out * PH}) * 4u;
        const size_t mlp = std::min(N, size_t(kMlpRows));
        b.work = std::max({N * kk, N * 4u * D, mlp * FF, n_out * PH, n_out * P}) * 4u;
        b.h = std::max({N * D, mlp * FF, n_out * D * m2, n_out * PH}) * 2u;
        b.s = size_t(QB) * N * 4u;
        b.out = n_out * P * 4u;
        return b;
    }

    static void read_stats_arr(const Json * arr, float dst[3], bool positive) {
        if (!arr || arr->kind == Json::Null) return;
        if (arr->kind != Json::Array || arr->arr.size() != 3)
            throw std::runtime_error("vision: image_mean/image_std must have 3 values");
        for (int c = 0; c < 3; ++c) {
            const Json & x = arr->arr[size_t(c)];
            if (x.kind != Json::Number || !std::isfinite(x.num) || (positive && x.num <= 0.0))
                throw std::runtime_error("vision: invalid image normalization stat");
            dst[c] = float(x.num);
        }
    }

    void validate_hyperparams() const {
        if (!std::isfinite(eps) || eps <= 0.0f || !std::isfinite(text_eps) || text_eps <= 0.0f ||
            !std::isfinite(rope_theta) || rope_theta <= 0.0f ||
            (n_embd % n_head) != 0 || ((n_embd / n_head) % 4) != 0 ||
            int64_t(n_embd) * int64_t(merge) * int64_t(merge) > INT_MAX)
            throw std::runtime_error("vision: unsupported Muse vision hyperparameters");
    }

    os::ReadFile & open_file(const std::string & path) {
        auto & ptr = open_files[path];
        if (!ptr) {
            auto rf = std::make_unique<os::ReadFile>(path);
            if (!rf->ok()) throw std::runtime_error("vision: cannot open " + path);
            ptr = std::move(rf);
        }
        return *ptr;
    }

    void read_raw_into(const TensorSlice & sl, char * dst) {
        if (!sl.inline_raw.empty()) {
            if (sl.inline_raw.size() != size_t(sl.bytes))
                throw std::runtime_error("vision: inline payload size mismatch for " + sl.name);
            std::memcpy(dst, sl.inline_raw.data(), size_t(sl.bytes));
            return;
        }
        auto & rf = open_file(sl.file);
        size_t done = 0;
        const size_t want = size_t(sl.bytes);
        while (done < want) {
            const int64_t got = rf.read_at(dst + done, want - done, sl.offset + uint64_t(done));
            if (got <= 0) throw std::runtime_error("vision: short read for " + sl.name);
            done += size_t(got);
        }
    }

    std::vector<float> read_f32(const TensorSlice & sl) {
        std::vector<char> raw(size_t(sl.bytes));
        read_raw_into(sl, raw.data());
        std::vector<float> out(sl.elems);
        if (sl.type == GGML_F32 && raw.size() == sl.elems * 4u) {
            std::memcpy(out.data(), raw.data(), raw.size());
        } else if (sl.type == GGML_BF16 && raw.size() == sl.elems * 2u) {
            for (size_t i = 0; i < sl.elems; ++i) {
                uint16_t b = 0;
                std::memcpy(&b, raw.data() + 2u * i, 2);
                out[i] = bf16_bits_to_f32(b);
            }
        } else if (sl.type == GGML_F16 && raw.size() == sl.elems * 2u) {
            for (size_t i = 0; i < sl.elems; ++i) {
                uint16_t b = 0;
                std::memcpy(&b, raw.data() + 2u * i, 2);
                out[i] = f16_bits_to_f32(b);
            }
        } else {
            dequantize_host(sl.type, raw.data(), out.data(), int64_t(sl.elems));
        }
        return out;
    }

    void read_mat16_into(const TensorSlice & sl, uint16_t * dst) {
        if (use_bf16 && sl.type == GGML_BF16 && sl.bytes == uint64_t(sl.elems) * 2u) {
            read_raw_into(sl, reinterpret_cast<char *>(dst));
            return;
        }
        if (!use_bf16 && sl.type == GGML_F16 && sl.bytes == uint64_t(sl.elems) * 2u) {
            read_raw_into(sl, reinterpret_cast<char *>(dst));
            return;
        }
        const auto f = read_f32(sl);
        if (use_bf16) {
            for (size_t i = 0; i < sl.elems; ++i) dst[i] = f32_to_bf16_bits(f[i]);
        } else {
            for (size_t i = 0; i < sl.elems; ++i) dst[i] = f32_to_f16_bits(f[i]);
        }
    }

    void allocate_scratch(int pw, int ph) {
        const Buffers b = calc_buffers(pw, ph);
        d_layer_w = Dev(b.layer_w);
        d_small_w = Dev(b.small_w);
        d_pos = Dev(b.pos);
        d_idx = Dev(b.idx);
        d_x = Dev(b.x);
        d_t = Dev(b.t);
        d_work = Dev(b.work);
        d_h = Dev(b.h);
        d_s = Dev(b.s);
        d_out = Dev(b.out);
    }

    void release_scratch() {
        d_layer_w = Dev();
        d_small_w = Dev();
        d_pos = Dev();
        d_idx = Dev();
        d_x = Dev();
        d_t = Dev();
        d_work = Dev();
        d_h = Dev();
        d_s = Dev();
    }

    void linear_ptr(const void * w_dev, const float * b_dev, int in, int out,
                    const float * x, float * y, int n, bool apply_gelu, bool gelu_tanh) {
        const float one = 1.f, zero = 0.f;
        if (use_bf16) {
            tqllm_cuda::vis_f32_to_bf16(x, d_h.as<__nv_bfloat16>(), int64_t(n) * in, st);
            cb(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &one, w_dev, CUDA_R_16BF, in,
                            d_h.p, CUDA_R_16BF, in, &zero, y, CUDA_R_32F, out, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT));
        } else {
            tqllm_cuda::vis_f32_to_h(x, d_h.as<__half>(), int64_t(n) * in, st);
            cb(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &one, w_dev, CUDA_R_16F, in,
                            d_h.p, CUDA_R_16F, in, &zero, y, CUDA_R_32F, out, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT));
        }
        if (apply_gelu) {
            if (gelu_tanh) tqllm_cuda::vis_bias(y, b_dev, n, out, true, st);
            else tqllm_cuda::vis_bias_gelu_erf(y, b_dev, n, out, st);
        } else if (b_dev != nullptr) {
            tqllm_cuda::vis_bias(y, b_dev, n, out, false, st);
        }
    }

    void attention_segments(const float * qkv, float * out, const std::vector<int> & cu_seqlens,
                            int hd, float scale) {
        const int D = n_embd, ld = 3 * D;
        const float one = 1.f, zero = 0.f;
        float * S = d_s.as<float>();
        for (size_t seg = 0; seg + 1 < cu_seqlens.size(); ++seg) {
            const int beg = cu_seqlens[seg];
            const int L = cu_seqlens[seg + 1] - beg;
            if (L <= 0) continue;
            for (int h = 0; h < n_head; ++h) {
                for (int q0 = 0; q0 < L; q0 += QB) {
                    const int qb = std::min(QB, L - q0);
                    const float * Q = qkv + size_t(beg + q0) * size_t(ld) + h * hd;
                    const float * K = qkv + size_t(beg) * size_t(ld) + D + h * hd;
                    const float * V = qkv + size_t(beg) * size_t(ld) + 2 * D + h * hd;
                    cb(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, L, qb, hd, &scale, K, ld, Q, ld, &zero, S, L));
                    tqllm_cuda::vis_softmax_rows(S, qb, L, st);
                    cb(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, hd, qb, L, &one, V, ld, S, L, &zero,
                                   out + size_t(beg + q0) * size_t(D) + h * hd, D));
                }
            }
        }
    }

    // Matches MuseGlimmerVisionPatchEmbedder (transformers 5.27.0):
    // get_vision_interpolation_indices_and_weights(grid_thw[:, [0, 2, 1]],
    //     num_grid_per_side=pos_h, mode="bilinear", align_corners=False, padding="zeros").
    void compute_pos_embeds(int ph, int pw, std::vector<float> & pos_e) {
        const auto pos_tab = read_f32(pos_emb_ref);
        const int D = n_embd, N = ph * pw;
        pos_e.assign(size_t(N) * size_t(D), 0.0f);
        auto axis_taps = [](int idx, int size, int side, int tap[2], float w[2]) {
            const float src = (float(idx) + 0.5f) * float(side) / float(size) - 0.5f;
            const int fl = int(std::floor(src));
            for (int k = 0; k < 2; ++k) {
                const int raw = fl + k;
                tap[k] = std::clamp(raw, 0, side - 1);
                const float dist = std::fabs(src - float(raw));
                float wt = std::max(0.0f, 1.0f - dist);
                if (raw < 0 || raw >= side) wt = 0.0f;
                w[k] = wt;
            }
        };
        for (int t = 0; t < N; ++t) {
            const int row = t / ph;
            const int col = t % ph;
            int ht[2], wt[2];
            float hw[2], ww[2];
            axis_taps(row, pw, pos_h, ht, hw);
            axis_taps(col, ph, pos_w, wt, ww);
            float * dst = pos_e.data() + size_t(t) * size_t(D);
            for (int i = 0; i < 2; ++i) {
                for (int j = 0; j < 2; ++j) {
                    const float coef = hw[i] * ww[j];
                    if (coef == 0.0f) continue;
                    const float * src = pos_tab.data() + (size_t(ht[i]) * size_t(pos_w) + size_t(wt[j])) * size_t(D);
                    for (int d = 0; d < D; ++d) dst[d] += coef * src[d];
                }
            }
        }
    }

    const float * encode_impl(const VisionImage & im, int & nx, int & ny, const MakeRoom & make_room) {
        const int a = align();
        if (im.w <= 0 || im.h <= 0 || im.w > 65536 || im.h > 65536 ||
            (im.w % a) != 0 || (im.h % a) != 0 ||
            im.chw.size() != size_t(3) * size_t(im.w) * size_t(im.h))
            throw std::runtime_error("vision: Muse image not patch*merge-aligned");

        const int pw = im.w / patch, ph = im.h / patch;
        const int64_t N64 = int64_t(pw) * int64_t(ph);
        if (N64 <= 0 || N64 > (int64_t(1) << 22))
            throw std::runtime_error("vision: Muse patch count out of range");
        const int N = int(N64);
        const int pp = 3 * patch * patch;
        const int kk = patch_temporal * pp;
        const int D = n_embd, FF = n_ff, P = proj, PH = proj_hidden, hd = D / n_head;
        const int nx_grid = pw / merge, ny_grid = ph / merge;
        const int n_out = nx_grid * ny_grid;
        const int m2 = merge * merge;

        // 1. Patchify in raster (py, px) order; flattened patch dim is [temporal][c][ky][kx].
        std::vector<float> cols(size_t(N) * size_t(kk));
        for (int py = 0; py < ph; ++py) {
            for (int px = 0; px < pw; ++px) {
                const int t = py * pw + px;
                float * col0 = cols.data() + size_t(t) * size_t(kk);
                for (int c = 0; c < 3; ++c)
                    for (int ky = 0; ky < patch; ++ky)
                        for (int kx = 0; kx < patch; ++kx)
                            col0[(c * patch + ky) * patch + kx] =
                                im.chw[(size_t(c) * size_t(im.h) + size_t(py * patch + ky)) * size_t(im.w) +
                                       size_t(px * patch + kx)];
                for (int tp = 1; tp < patch_temporal; ++tp) {
                    std::memcpy(col0 + size_t(tp) * size_t(pp), col0, size_t(pp) * sizeof(float));
                }
            }
        }

        // 2. Interpolated position embeddings + windowing + flipped (+1) axial 2D RoPE coords.
        std::vector<float> pos_e;
        compute_pos_embeds(ph, pw, pos_e);

        std::vector<int> win_idx;
        win_idx.reserve(size_t(N));
        std::vector<int> cu_win = {0};
        const int win_h = pos_h, win_w = pos_w;
        for (int wy = 0; wy < (ph + win_h - 1) / win_h; ++wy) {
            const int y0 = wy * win_h, y1 = std::min(ph, y0 + win_h);
            for (int wx = 0; wx < (pw + win_w - 1) / win_w; ++wx) {
                const int x0 = wx * win_w, x1 = std::min(pw, x0 + win_w);
                for (int py = y0; py < y1; ++py) {
                    for (int px = x0; px < x1; ++px) {
                        win_idx.push_back(py * pw + px);
                    }
                }
                cu_win.push_back(int(win_idx.size()));
            }
        }
        const std::vector<int> cu_full = {0, N};
        std::vector<int> rev_idx(static_cast<size_t>(N));
        std::vector<int> pos(static_cast<size_t>(2) * static_cast<size_t>(N));
        for (int i = 0; i < N; ++i) {
            const int orig = win_idx[size_t(i)];
            rev_idx[size_t(orig)] = i;
            const int py = orig / pw;
            const int px = orig % pw;
            pos[size_t(2 * i)] = px + 1;
            pos[size_t(2 * i + 1)] = py + 1;
        }

        const size_t need = encode_bytes(im);
        if (make_room) make_room(need, 0);
        try {
            allocate_scratch(pw, ph);
        } catch (const DeviceOutOfMemory & error) {
            if (!make_room) throw;
            constexpr size_t retry_headroom = size_t(512) << 20;
            std::fprintf(stderr, "tqllm: %s; retrying with %zu MiB more headroom\n", error.what(), retry_headroom >> 20);
            (void)cudaGetLastError();
            release_scratch();
            d_out = Dev();
            make_room(need, retry_headroom);
            allocate_scratch(pw, ph);
        }

        // Partition d_small_w: [patch_w: D*kk] [ln_pre_w: D] [ln_pre_b: D] [ln_post_w: D] [ln_post_b: D]
        //                      [norm1_w: D] [norm1_b: D] [b_qkv: 3D] [b_o: D] [norm2_w: D] [norm2_b: D] [b_fc1: FF] [b_fc2: D]
        float * d_patch_w = d_small_w.as<float>();
        float * d_ln_pre_w = d_patch_w + size_t(D) * size_t(kk);
        float * d_ln_pre_b = d_ln_pre_w + size_t(D);
        float * d_ln_post_w = d_ln_pre_b + size_t(D);
        float * d_ln_post_b = d_ln_post_w + size_t(D);
        float * d_layer_nb = d_ln_post_b + size_t(D);
        const size_t layer_nb_elems = 9u * size_t(D) + size_t(FF);

        float * d_norm1_w = d_layer_nb;
        float * d_norm1_b = d_norm1_w + size_t(D);
        float * d_b_qkv = d_norm1_b + size_t(D);
        float * d_b_o = d_b_qkv + 3u * size_t(D);
        float * d_norm2_w = d_b_o + size_t(D);
        float * d_norm2_b = d_norm2_w + size_t(D);
        float * d_b_fc1 = d_norm2_b + size_t(D);
        float * d_b_fc2 = d_b_fc1 + size_t(FF);

        int * d_win_idx = d_idx.as<int>();
        int * d_rev_idx = d_win_idx + size_t(N);

        {
            const auto pw_f = read_f32(patch_emb_ref);
            const auto lpre_w = read_f32(ln_pre_w_ref);
            const auto lpre_b = read_f32(ln_pre_b_ref);
            const auto lpost_w = read_f32(ln_post_w_ref);
            const auto lpost_b = read_f32(ln_post_b_ref);
            ck(cudaMemcpyAsync(d_patch_w, pw_f.data(), pw_f.size() * sizeof(float), cudaMemcpyHostToDevice, st));
            ck(cudaMemcpyAsync(d_ln_pre_w, lpre_w.data(), lpre_w.size() * sizeof(float), cudaMemcpyHostToDevice, st));
            ck(cudaMemcpyAsync(d_ln_pre_b, lpre_b.data(), lpre_b.size() * sizeof(float), cudaMemcpyHostToDevice, st));
            ck(cudaMemcpyAsync(d_ln_post_w, lpost_w.data(), lpost_w.size() * sizeof(float), cudaMemcpyHostToDevice, st));
            ck(cudaMemcpyAsync(d_ln_post_b, lpost_b.data(), lpost_b.size() * sizeof(float), cudaMemcpyHostToDevice, st));
            ck(cudaMemcpyAsync(d_work.p, cols.data(), cols.size() * sizeof(float), cudaMemcpyHostToDevice, st));
            ck(cudaMemcpyAsync(d_t.p, pos_e.data(), pos_e.size() * sizeof(float), cudaMemcpyHostToDevice, st));
            ck(cudaMemcpyAsync(d_pos.p, pos.data(), pos.size() * sizeof(int), cudaMemcpyHostToDevice, st));
            ck(cudaMemcpyAsync(d_win_idx, win_idx.data(), win_idx.size() * sizeof(int), cudaMemcpyHostToDevice, st));
            ck(cudaMemcpyAsync(d_rev_idx, rev_idx.data(), rev_idx.size() * sizeof(int), cudaMemcpyHostToDevice, st));
            ck(cudaStreamSynchronize(st));
        }

        auto * X = d_x.as<float>();
        auto * T = d_t.as<float>();
        auto * QKV = d_work.as<float>();
        auto * A = QKV + size_t(N) * 3u * size_t(D);
        auto * F = d_work.as<float>();

        // 3. Patch embedding + pos_embed -> ln_pre -> window_index reorder.
        {
            const float one = 1.f, zero = 0.f;
            cb(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, D, N, kk, &one, d_patch_w, kk,
                           d_work.as<float>(), kk, &zero, X, D));
            tqllm_cuda::vis_add(X, T, int64_t(N) * D, st);
            tqllm_cuda::vis_layer_norm(X, d_ln_pre_w, d_ln_pre_b, T, N, D, eps, st);
            tqllm_cuda::vis_gather_rows(T, d_win_idx, X, N, D, st);
        }

        // 4. Stream ViT layers 0..n_layer-1 through single transient GPU buffer d_layer_w.
        const size_t dd = size_t(D) * size_t(D);
        const size_t df = size_t(D) * size_t(FF);
        const size_t layer_elems = 4u * dd + 2u * df;
        std::vector<uint16_t> h_layer(layer_elems);
        std::vector<float> h_nb(layer_nb_elems);

        auto * d_w_base = d_layer_w.as<uint16_t>();
        const void * d_w_qkv = d_w_base;
        const void * d_w_o = d_w_base + 3u * dd;
        const void * d_w_fc1 = d_w_base + 4u * dd;
        const void * d_w_fc2 = d_w_base + 4u * dd + df;
        const float scale = 1.f / std::sqrt(float(hd));

        for (int l = 0; l < n_layer; ++l) {
            const auto & L = layers[size_t(l)];
            read_mat16_into(L.q_w, h_layer.data());
            read_mat16_into(L.k_w, h_layer.data() + dd);
            read_mat16_into(L.v_w, h_layer.data() + 2u * dd);
            read_mat16_into(L.o_w, h_layer.data() + 3u * dd);
            read_mat16_into(L.fc1_w, h_layer.data() + 4u * dd);
            read_mat16_into(L.fc2_w, h_layer.data() + 4u * dd + df);

            auto copy_nb = [&](const TensorSlice & sl, size_t off) {
                const auto v = read_f32(sl);
                std::memcpy(h_nb.data() + off, v.data(), v.size() * sizeof(float));
            };
            copy_nb(L.norm1_w, 0);
            copy_nb(L.norm1_b, size_t(D));
            copy_nb(L.q_b, 2u * size_t(D));
            copy_nb(L.k_b, 3u * size_t(D));
            copy_nb(L.v_b, 4u * size_t(D));
            copy_nb(L.o_b, 5u * size_t(D));
            copy_nb(L.norm2_w, 6u * size_t(D));
            copy_nb(L.norm2_b, 7u * size_t(D));
            copy_nb(L.fc1_b, 8u * size_t(D));
            copy_nb(L.fc2_b, 8u * size_t(D) + size_t(FF));

            if (l > 0) ck(cudaStreamSynchronize(st));
            ck(cudaMemcpyAsync(d_w_base, h_layer.data(), layer_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
            ck(cudaMemcpyAsync(d_layer_nb, h_nb.data(), layer_nb_elems * sizeof(float), cudaMemcpyHostToDevice, st));

            tqllm_cuda::vis_layer_norm(X, d_norm1_w, d_norm1_b, T, N, D, eps, st);
            linear_ptr(d_w_qkv, d_b_qkv, D, 3 * D, T, QKV, N, false, false);
            tqllm_cuda::vis_rope(QKV, d_pos.as<int>(), N, n_head, hd, 3 * D, rope_theta, st);
            attention_segments(QKV, A, layer_full[size_t(l)] ? cu_full : cu_win, hd, scale);
            linear_ptr(d_w_o, d_b_o, D, D, A, T, N, false, false);
            tqllm_cuda::vis_add(X, T, int64_t(N) * D, st);

            tqllm_cuda::vis_layer_norm(X, d_norm2_w, d_norm2_b, T, N, D, eps, st);
            for (int r0 = 0; r0 < N; r0 += kMlpRows) {
                const int nr = std::min(kMlpRows, N - r0);
                float * rows = T + size_t(r0) * size_t(D);
                linear_ptr(d_w_fc1, d_b_fc1, D, FF, rows, F, nr, true, vit_gelu_tanh);
                linear_ptr(d_w_fc2, d_b_fc2, FF, D, F, rows, nr, false, false);
            }
            tqllm_cuda::vis_add(X, T, int64_t(N) * D, st);
        }

        // 5. Unwindow -> ln_post -> pixel_shuffle (2x2 merge) -> adapter -> projection -> perception_emb_norm.
        tqllm_cuda::vis_gather_rows(X, d_rev_idx, T, N, D, st);
        tqllm_cuda::vis_layer_norm(T, d_ln_post_w, d_ln_post_b, X, N, D, eps, st);
        tqllm_cuda::vis_unfold_merge(X, T, ph, pw, D, merge, st);

        auto run_proj_mat = [&](const TensorSlice & sl, int in, int out, const float * src, float * dst, bool gelu) {
            if (h_layer.size() < sl.elems) h_layer.resize(sl.elems);
            read_mat16_into(sl, h_layer.data());
            ck(cudaStreamSynchronize(st));
            ck(cudaMemcpyAsync(d_w_base, h_layer.data(), sl.elems * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
            linear_ptr(d_w_base, nullptr, in, out, src, dst, n_out, gelu, proj_gelu_tanh);
        };

        run_proj_mat(fc1_ref, D * m2, PH, T, F, /*gelu=*/true);
        run_proj_mat(fc2_ref, PH, PH, F, T, /*gelu=*/true);
        run_proj_mat(proj_ref, PH, P, T, F, /*gelu=*/false);
        tqllm_cuda::vis_rms_norm(F, nullptr, d_out.as<float>(), n_out, P, text_eps, st);

        ck(cudaGetLastError());
        ck(cudaStreamSynchronize(st));
        release_scratch();

        nx = nx_grid;
        ny = ny_grid;
        return d_out.as<float>();
    }

    cudaStream_t st = nullptr;
    CublasHandle blas;
    bool use_bf16 = false;
    int n_embd = 1536, n_ff = 8960, n_layer = 50, n_head = 16;
    int patch = 14, patch_temporal = 2, merge = 2, pos_h = 32, pos_w = 32;
    int proj = 6656, proj_hidden = 4096;
    int min_tok = 1, max_tok = 4096;
    float eps = 1e-5f, text_eps = 1e-5f, rope_theta = 10000.0f;
    bool vit_gelu_tanh = false, proj_gelu_tanh = false;
    float mean[3] = {0.5f, 0.5f, 0.5f};
    float stdv[3] = {0.5f, 0.5f, 0.5f};
    std::vector<bool> layer_full;

    TensorSlice patch_emb_ref, pos_emb_ref, ln_pre_w_ref, ln_pre_b_ref, ln_post_w_ref, ln_post_b_ref;
    TensorSlice fc1_ref, fc2_ref, proj_ref;
    std::vector<MuseLayerRefs> layers;
    std::map<std::string, std::unique_ptr<os::ReadFile>> open_files;

    Dev d_layer_w, d_small_w, d_pos, d_idx, d_x, d_t, d_work, d_h, d_s, d_out;
    static constexpr int QB = 1024;
    static constexpr int kMlpRows = 4096;  // the MLP runs in row blocks, so its FF-wide buffers stay small on large images
};

}  // namespace

bool has_muse_embedded_vision(const std::string & path) {
    try {
        const fs::path dir(path);
        std::error_code ec;
        if (!fs::is_directory(dir, ec)) return false;
        const fs::path cfg_path = dir / "config.json";
        if (!fs::is_regular_file(cfg_path, ec)) return false;
        const Json root = parse_json(slurp_file(cfg_path));
        if (root.kind != Json::Object) return false;
        const Json * vc = root.get("vision_config");
        if (!vc || vc->kind != Json::Object) return false;
        const Json * mt = root.get("model_type");
        bool is_muse = (mt && mt->kind == Json::String && mt->str == "muse_glimmer");
        if (!is_muse) {
            if (const Json * ar = root.get("architectures"); ar && ar->kind == Json::Array) {
                for (const auto & a : ar->arr) {
                    if (a.kind == Json::String && a.str == "MuseGlimmerForConditionalGeneration") {
                        is_muse = true;
                        break;
                    }
                }
            }
        }
        if (!is_muse) return false;
        const auto idx = safetensors_index(dir);
        auto is_float_st = [&](const std::string & k) {
            const auto it = idx.find(k);
            if (it == idx.end()) return false;
            const std::string & dt = it->second.dtype;
            return dt == "BF16" || dt == "F16" || dt == "F32";
        };
        const bool has_prefixed =
            is_float_st("model.vision_tower.patch_embedder.patch_embedding.weight") &&
            is_float_st("model.vision_tower.layers.0.attn.q_proj.weight") &&
            is_float_st("model.vision_projection.weight");
        const bool has_unprefixed =
            is_float_st("vision_tower.patch_embedder.patch_embedding.weight") &&
            is_float_st("vision_tower.layers.0.attn.q_proj.weight") &&
            is_float_st("vision_projection.weight");
        return has_prefixed || has_unprefixed;
    } catch (...) {
        return false;
    }
}

std::unique_ptr<VisionEncoder> make_muse_vision_hf(const std::string & dir, cudaStream_t stream) {
    auto enc = std::make_unique<MuseVision>(stream);
    enc->load_hf(dir);
    return enc;
}

std::unique_ptr<VisionEncoder> make_muse_vision_gguf(const GgufFile & f, cudaStream_t stream) {
    auto enc = std::make_unique<MuseVision>(stream);
    enc->load_gguf(f);
    return enc;
}

}  // namespace tqllm
