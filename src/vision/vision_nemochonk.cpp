// NemoChonk (Mistral 5 / Pixtral) vision encoder:
// Native-resolution RMSNorm + Pixtral interleaved 2D-RoPE + SwiGLU ViT (30 layers, D=2048, FF=6144, H=16),
// pre_mm_projector_norm (RMSNorm) + 2x2 channel-major PatchMerger + 2-layer bias-free GELU-tanh adapter,
// and reading-order sentinel assembly:
//   (row r: grid[r * nx .. +nx], [IMG_BREAK])_{r=0..ny-2} + (grid[(ny-1)*nx .. +nx], [IMG_END]).
//
// Zero-idle-VRAM streaming design: all 30 ViT BF16 layers (~3.05 GiB) remain in disk/OS page cache
// and stream one layer at a time (~104 MiB) through a single transient GPU buffer freed when encode() returns.
// Uses native BF16 tensor-core GEMMs on Ampere+ (sm_80+) and FP16 fallback on Volta (AGENTS.md rule 13).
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
    std::vector<char> inline_raw;  // optional synthetic/in-memory GGUF payload
};

struct LayerRefs {
    TensorSlice attn_norm, ffn_norm;
    TensorSlice wq, wk, wv, wo;
    TensorSlice w1, w3, w2;
};

int64_t check_i64(double v, int64_t lo, int64_t hi, const char * label) {
    if (!std::isfinite(v) || std::trunc(v) != v || v < double(lo) || v > double(hi))
        throw std::runtime_error(std::string("vision: invalid NemoChonk ") + label);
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

bool json_bool(const Json & o, const char * k, bool def_v) {
    const Json * v = o.get(k);
    if (!v || v->kind == Json::Null) return def_v;
    if (v->kind != Json::Bool) throw std::runtime_error(std::string("vision: expected bool for ") + k);
    return v->num != 0;
}

const Json * find_vision_obj(const Json & root, bool from_params, bool strict = true) {
    const Json * ve = root.get("vision_encoder");
    if (ve && ve->kind != Json::Null) {
        if (ve->kind != Json::Object) {
            if (strict) throw std::runtime_error("vision: expected object for vision_encoder");
            return nullptr;
        }
        return ve;
    }
    if (from_params) return nullptr;
    const Json * vc = root.get("vision_config");
    if (vc && vc->kind != Json::Null) {
        if (vc->kind != Json::Object) {
            if (strict) throw std::runtime_error("vision: expected object for vision_config");
            return nullptr;
        }
        return vc;
    }
    return nullptr;
}

bool is_nemochonk_config_json(const Json & root) {
    if (root.kind != Json::Object) return false;
    if (const Json * ve = root.get("vision_encoder"); ve && ve->kind == Json::Object) return true;
    if (const Json * mt = root.get("model_type"); mt && mt->kind == Json::String) {
        if (mt->str == "mistral_large5" || mt->str == "nemochonk") return true;
    }
    if (const Json * arch = root.get("architectures"); arch && arch->kind == Json::Array) {
        for (const Json & a : arch->arr) {
            if (a.kind != Json::String) continue;
            if (a.str == "MistralLarge5ForCausalLM" || a.str == "MistralLarge5ForConditionalGeneration" ||
                a.str == "NemoChonkMistral") {
                return true;
            }
        }
    }
    return false;
}

bool is_float_st_dtype(const std::string & dt) { return dt == "BF16" || dt == "F16" || dt == "F32"; }

void read_tekken_sentinel_ids(const fs::path & dir, int & break_id, int & end_id) {
    std::error_code ec;
    const fs::path tk_path = dir / "tekken.json";
    if (!fs::is_regular_file(tk_path, ec)) return;
    const Json tk = parse_json(slurp_file(tk_path));
    if (tk.kind != Json::Object) throw std::runtime_error("vision: invalid tekken.json");
    const Json * st = tk.get("special_tokens");
    if (!st || st->kind == Json::Null) return;
    if (st->kind != Json::Array) throw std::runtime_error("vision: tekken.json special_tokens must be an array");
    for (const Json & item : st->arr) {
        if (item.kind != Json::Object) continue;
        const Json * s = item.get("token_str");
        if (!s || s->kind != Json::String) continue;
        if (s->str != "[IMG_BREAK]" && s->str != "[IMG_END]") continue;
        const Json * r = item.get("rank");
        if (!r || r->kind != Json::Number)
            throw std::runtime_error("vision: invalid rank for " + s->str + " in tekken.json");
        const int id = int(check_i64(r->num, 0, (1 << 24) - 1,
                                     s->str == "[IMG_BREAK]" ? "image_break_token_id" : "image_end_token_id"));
        if (s->str == "[IMG_BREAK]") break_id = id;
        else end_id = id;
    }
}

class NemoChonkVision final : public VisionEncoder {
public:
    NemoChonkVision(cudaStream_t s) : st(s), use_bf16(has_mma_m16n8()) {
        cb(cublasCreate(&blas.h));
        cb(cublasSetStream(blas, st));
    }

    ~NemoChonkVision() override = default;

    void load_hf(const std::string & dir_str) {
        const fs::path dir(dir_str);
        const auto index = safetensors_index(dir);
        std::error_code ec;
        const bool has_params = fs::is_regular_file(dir / "params.json", ec);
        const bool has_config = !has_params && fs::is_regular_file(dir / "config.json", ec);
        if (!has_params && !has_config)
            throw std::runtime_error("vision: missing params.json and config.json in " + dir_str);

        const Json root = parse_json(slurp_file(dir / (has_params ? "params.json" : "config.json")));
        if (root.kind != Json::Object)
            throw std::runtime_error(has_params ? "vision: invalid params.json" : "vision: invalid config.json");
        if (!has_params && !is_nemochonk_config_json(root))
            throw std::runtime_error("vision: config.json is not a NemoChonk/Mistral-5 model");
        const Json * ve = find_vision_obj(root, has_params, /*strict=*/true);
        if (has_params && !ve)
            throw std::runtime_error("vision: params.json has no vision_encoder object");

        int def_proj = 3072, def_embd = 2048, def_ff = 6144, def_layers = 30, def_patch = 14, def_merge = 2;
        bool def_pre_mm = true;
        int break_id = 12, end_id = 13;
        if (!has_params) {
            auto find_st = [&](const std::string & name, size_t rank) -> const SafeTensor & {
                const auto it = index.find(name);
                if (it == index.end() || it->second.shape.size() != rank)
                    throw std::runtime_error("vision: missing or malformed safetensor " + name);
                return it->second;
            };
            const SafeTensor & pc = find_st("vision_encoder.patch_conv.weight", 4);
            if (pc.shape[1] != 3u || pc.shape[2] == 0 || pc.shape[2] != pc.shape[3])
                throw std::runtime_error("vision: invalid patch_conv shape");
            def_embd = int(check_i64(double(pc.shape[0]), 1, 65536, "hidden_size"));
            def_patch = int(check_i64(double(pc.shape[2]), 1, 256, "patch_size"));
            const SafeTensor & w1_0 = find_st("vision_encoder.transformer.layers.0.feed_forward.w1.weight", 2);
            def_ff = int(check_i64(double(w1_0.shape[0]), 1, 262144, "intermediate_size"));
            def_layers = 0;
            while (index.count("vision_encoder.transformer.layers." + std::to_string(def_layers) +
                               ".attention.wq.weight") > 0) {
                ++def_layers;
            }
            if (def_layers <= 0 || def_layers > 256)
                throw std::runtime_error("vision: could not determine vision layer count from safetensors");
            const SafeTensor & mg = find_st("patch_merger.merging_layer.weight", 2);
            if (mg.shape[0] != uint64_t(def_embd) || mg.shape[1] == 0 || (mg.shape[1] % uint64_t(def_embd)) != 0)
                throw std::runtime_error("vision: invalid patch_merger shape");
            const uint64_t m2 = mg.shape[1] / uint64_t(def_embd);
            def_merge = int(std::lround(std::sqrt(double(m2))));
            if (def_merge < 1 || def_merge > 16 || uint64_t(def_merge) * uint64_t(def_merge) != m2)
                throw std::runtime_error("vision: invalid spatial_merge_size in patch_merger");
            const SafeTensor & ad_in = find_st("vision_language_adapter.w_in.weight", 2);
            def_proj = int(check_i64(double(ad_in.shape[0]), 1, 65536, "projection_dim"));
            def_pre_mm = index.count("pre_mm_projector_norm.weight") > 0;
            read_tekken_sentinel_ids(dir, break_id, end_id);
        }

        const Json empty_ve{};
        const Json & vo = ve ? *ve : empty_ve;
        proj = has_params ? json_int(root, "dim", def_proj, 1, 65536)
                          : json_int(root, "hidden_size", json_int(root, "dim", def_proj, 1, 65536), 1, 65536);
        eps = has_params ? json_f32(root, "norm_eps", 1e-5f)
                         : json_f32(root, "rms_norm_eps", json_f32(root, "norm_eps", 1e-5f));
        n_embd = json_int(vo, "hidden_size", def_embd, 1, 65536);
        n_ff = json_int(vo, "intermediate_size", def_ff, 1, 262144);
        n_layer = json_int(vo, "num_hidden_layers", def_layers, 1, 256);
        patch = json_int(vo, "patch_size", def_patch, 1, 256);
        merge = json_int(vo, "spatial_merge_size", def_merge, 1, 16);
        const int def_heads = has_params
            ? 16
            : (((n_embd % 128) == 0 && n_embd >= 128 && (n_embd / 128) <= 256) ? (n_embd / 128) : 0);
        n_head = json_int(vo, "num_attention_heads", def_heads, 1, 256);
        if (n_head <= 0 || n_head > 256)
            throw std::runtime_error("vision: cannot infer num_attention_heads without vision_config");
        const int min_img = patch * merge;
        max_image_size = json_int(vo, "max_image_size",
                                  json_int(vo, "image_size", std::max(1540, min_img), min_img, 16384),
                                  min_img, 16384);
        rope_theta = json_f32(vo, "rope_theta", 10000.0f);
        add_pre_mm_norm = json_bool(vo, "add_pre_mm_projector_layer_norm", def_pre_mm);
        if (json_bool(vo, "adapter_bias", false))
            throw std::runtime_error("vision: NemoChonk adapter_bias=true is not supported");
        gelu_tanh = json_bool(vo, "projector_gelu_tanh_approximate", true);
        if (!has_params) {
            break_id = json_int(root, "image_break_token_id", break_id, 0, (1 << 24) - 1);
            end_id = json_int(root, "image_end_token_id", end_id, 0, (1 << 24) - 1);
        }
        break_id = json_int(vo, "image_break_token_id", break_id, 0, (1 << 24) - 1);
        end_id = json_int(vo, "image_end_token_id", end_id, 0, (1 << 24) - 1);
        validate_hyperparams();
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

        patch_conv_ref = req_st("vision_encoder.patch_conv.weight",
                                {uint64_t(n_embd), 3u, uint64_t(patch), uint64_t(patch)});
        ln_pre_ref = req_st("vision_encoder.ln_pre.weight", {uint64_t(n_embd)});

        layers.resize(size_t(n_layer));
        for (int l = 0; l < n_layer; ++l) {
            const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
            auto & L = layers[size_t(l)];
            L.attn_norm = req_st(p + "attention_norm.weight", {uint64_t(n_embd)});
            L.ffn_norm = req_st(p + "ffn_norm.weight", {uint64_t(n_embd)});
            L.wq = req_st(p + "attention.wq.weight", {uint64_t(n_embd), uint64_t(n_embd)});
            L.wk = req_st(p + "attention.wk.weight", {uint64_t(n_embd), uint64_t(n_embd)});
            L.wv = req_st(p + "attention.wv.weight", {uint64_t(n_embd), uint64_t(n_embd)});
            L.wo = req_st(p + "attention.wo.weight", {uint64_t(n_embd), uint64_t(n_embd)});
            L.w1 = req_st(p + "feed_forward.w1.weight", {uint64_t(n_ff), uint64_t(n_embd)});
            L.w3 = req_st(p + "feed_forward.w3.weight", {uint64_t(n_ff), uint64_t(n_embd)});
            L.w2 = req_st(p + "feed_forward.w2.weight", {uint64_t(n_embd), uint64_t(n_ff)});
        }

        if (add_pre_mm_norm) {
            pre_mm_norm_ref = req_st("pre_mm_projector_norm.weight", {uint64_t(n_embd)});
        }
        const uint64_t m2d = uint64_t(n_embd) * uint64_t(merge) * uint64_t(merge);
        merger_ref = req_st("patch_merger.merging_layer.weight", {uint64_t(n_embd), m2d});
        adapter_in_ref = req_st("vision_language_adapter.w_in.weight", {uint64_t(proj), uint64_t(n_embd)});
        adapter_out_ref = req_st("vision_language_adapter.w_out.weight", {uint64_t(proj), uint64_t(proj)});

        // Extract [IMG_BREAK] and [IMG_END] static rows from tok_embeddings.weight (only 2 rows read!)
        const auto it_emb = index.find("tok_embeddings.weight");
        if (it_emb == index.end() || it_emb->second.shape.size() != 2 ||
            it_emb->second.shape[1] != uint64_t(proj))
            throw std::runtime_error("vision: missing or malformed tok_embeddings.weight");
        const SafeTensor & emb = it_emb->second;
        const uint32_t emb_t = st_dtype_to_ggml(emb.dtype, "tok_embeddings.weight");
        const uint64_t vocab = emb.shape[0];
        if (uint64_t(break_id) >= vocab || uint64_t(end_id) >= vocab)
            throw std::runtime_error("vision: image sentinel token ID out of vocab range");
        const uint64_t row_b = uint64_t(proj) * (emb_t == GGML_F32 ? 4u : 2u);
        if (vocab == 0 || vocab > std::numeric_limits<uint64_t>::max() / row_b ||
            emb.bytes != vocab * row_b)
            throw std::runtime_error("vision: tok_embeddings.weight byte size mismatch");
        auto read_emb_row = [&](int id) -> std::vector<float> {
            const uint64_t row_off = uint64_t(id) * row_b;
            TensorSlice row_sl{"tok_embeddings.row", emb.file, emb.begin + row_off,
                               row_b, emb_t, size_t(proj), {}};
            return read_f32(row_sl);
        };
        img_break_f32 = read_emb_row(break_id);
        img_end_f32 = read_emb_row(end_id);

        init_default_limits();
    }

    void load_gguf(const GgufFile & f) {
        const auto pt_it = f.kv.find("clip.projector_type");
        if (pt_it == f.kv.end() || (pt_it->second.str != "nemochonk_pixtral" && pt_it->second.str != "pixtral"))
            throw std::runtime_error("mmproj: expected projector_type nemochonk_pixtral or pixtral");
        auto req_i = [&](const char * k, int lo, int hi) -> int {
            return int(check_i64(f.num(k), lo, hi, k));
        };
        n_embd = req_i("clip.vision.embedding_length", 1, 65536);
        n_ff = req_i("clip.vision.feed_forward_length", 1, 262144);
        n_layer = req_i("clip.vision.block_count", 1, 256);
        n_head = req_i("clip.vision.attention.head_count", 1, 256);
        patch = req_i("clip.vision.patch_size", 1, 256);
        proj = req_i("clip.vision.projection_dim", 1, 65536);
        merge = int(check_i64(f.num("clip.vision.spatial_merge_size", 2.0), 1, 16, "spatial_merge_size"));
        max_image_size = int(check_i64(f.num("clip.vision.image_size", 1540.0), patch * merge, 16384, "image_size"));
        eps = float(f.num("clip.vision.attention.layer_norm_epsilon", 1e-5));
        rope_theta = float(f.has("clip.vision.rope_theta") ? f.num("clip.vision.rope_theta", 10000.0)
                                                           : f.num("clip.rope.freq_base", 10000.0));
        const std::string pre_mm_name = f.tensors.count("v.post_ln.weight") > 0
                                            ? "v.post_ln.weight"
                                            : (f.tensors.count("mm.input_norm.weight") > 0 ? "mm.input_norm.weight" : "");
        add_pre_mm_norm = !pre_mm_name.empty();
        gelu_tanh = (f.num("clip.vision.projector_gelu_tanh", 1.0) != 0.0);
        validate_hyperparams();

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

        auto req_g = [&](const std::string & name, std::initializer_list<uint64_t> expect_ne) -> TensorSlice {
            const auto it = f.tensors.find(name);
            if (it == f.tensors.end()) throw std::runtime_error("mmproj: missing tensor " + name);
            const GgufTensor & t = it->second;
            std::vector<uint64_t> norm_ne = t.ne;
            while (norm_ne.size() > expect_ne.size() && norm_ne.back() == 1) norm_ne.pop_back();
            if (norm_ne.size() != expect_ne.size())
                throw std::runtime_error("mmproj: rank mismatch for " + name);
            uint64_t elems = 1;
            size_t di = 0;
            for (uint64_t d : expect_ne) {
                if (norm_ne[di++] != d || d == 0 || elems > std::numeric_limits<uint64_t>::max() / d)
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

        // Fail closed if any unsupported bias tensor is present (NemoChonk Pixtral ViT, PatchMerger, and adapter are bias-free).
        for (const auto & kv : f.tensors) {
            const std::string & nm = kv.first;
            if (nm.size() >= 5 && nm.compare(nm.size() - 5, 5, ".bias") == 0) {
                throw std::runtime_error("mmproj: unsupported bias tensor '" + nm + "' in bias-free NemoChonk Pixtral vision encoder");
            }
        }

        patch_conv_ref = req_g("v.patch_embd.weight",
                               {uint64_t(patch), uint64_t(patch), 3u, uint64_t(n_embd)});
        ln_pre_ref = req_g("v.pre_ln.weight", {uint64_t(n_embd)});

        layers.resize(size_t(n_layer));
        for (int l = 0; l < n_layer; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            auto & L = layers[size_t(l)];
            L.attn_norm = req_g(p + "ln1.weight", {uint64_t(n_embd)});
            L.ffn_norm = req_g(p + "ln2.weight", {uint64_t(n_embd)});
            L.wq = req_g(p + "attn_q.weight", {uint64_t(n_embd), uint64_t(n_embd)});
            L.wk = req_g(p + "attn_k.weight", {uint64_t(n_embd), uint64_t(n_embd)});
            L.wv = req_g(p + "attn_v.weight", {uint64_t(n_embd), uint64_t(n_embd)});
            L.wo = req_g(p + "attn_out.weight", {uint64_t(n_embd), uint64_t(n_embd)});
            L.w1 = req_g(p + "ffn_gate.weight", {uint64_t(n_embd), uint64_t(n_ff)});
            L.w3 = req_g(p + "ffn_up.weight", {uint64_t(n_embd), uint64_t(n_ff)});
            L.w2 = req_g(p + "ffn_down.weight", {uint64_t(n_ff), uint64_t(n_embd)});
        }

        if (add_pre_mm_norm) pre_mm_norm_ref = req_g(pre_mm_name, {uint64_t(n_embd)});
        const uint64_t m2d = uint64_t(n_embd) * uint64_t(merge) * uint64_t(merge);
        merger_ref = req_g("mm.patch_merger.weight", {m2d, uint64_t(n_embd)});
        const std::string ad_in = f.tensors.count("mm.w_in.weight") > 0 ? "mm.w_in.weight" : "mm.1.weight";
        const std::string ad_out = f.tensors.count("mm.w_out.weight") > 0 ? "mm.w_out.weight" : "mm.2.weight";
        adapter_in_ref = req_g(ad_in, {uint64_t(n_embd), uint64_t(proj)});
        adapter_out_ref = req_g(ad_out, {uint64_t(proj), uint64_t(proj)});

        img_break_f32 = read_f32(req_g("v.token_embd.img_break", {uint64_t(proj)}));
        if (f.tensors.count("v.token_embd.img_end") > 0) {
            img_end_f32 = read_f32(req_g("v.token_embd.img_end", {uint64_t(proj)}));
        } else {
            img_end_f32.clear();
        }
        init_default_limits();
    }

    int embd() const override { return proj; }
    int align() const override { return patch * merge; }
    const char * pad_token() const override { return "[IMG]"; }
    const char * image_end_token() const override { return img_end_f32.empty() ? "[IMG_END]" : nullptr; }
    int min_tokens() const override { return min_tok; }
    int max_tokens() const override { return max_tok; }

    void set_token_limits(int mn, int mx) override {
        constexpr int kMaxVisionTok = 65536;
        if (mn > kMaxVisionTok || mx > kMaxVisionTok)
            throw std::invalid_argument("vision: token limit exceeds NemoChonk maximum");
        if (mn > 0) min_tok = mn;
        if (mx > 0) max_tok = std::max(mx, 2);
        if (min_tok > max_tok) min_tok = max_tok;
    }

    VisionImage preprocess(const uint8_t * rgb, int w, int h) const override {
        if (!rgb || w <= 0 || h <= 0) throw std::runtime_error("vision: empty image");
        int tw = 0, th = 0;
        nemochonk_plan_image_grid(w, h, patch, merge, max_image_size, max_tok, tw, th);
        const int a = align();
        if (tw <= 0 || th <= 0 || (tw % a) != 0 || (th % a) != 0)
            throw std::runtime_error("vision: invalid NemoChonk target grid");

        std::vector<uint8_t> resized = vis_resize_pil_bicubic(rgb, w, h, tw, th);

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

    size_t encode_bytes(const VisionImage & im) const override {
        return nemochonk_vision_encode_need(shape(), im.w / patch, im.h / patch);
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
    void validate_hyperparams() const {
        if (!std::isfinite(eps) || eps <= 0.0f || !std::isfinite(rope_theta) || rope_theta <= 0.0f ||
            (n_embd % n_head) != 0 || ((n_embd / n_head) % 4) != 0 ||
            int64_t(n_embd) * int64_t(merge) * int64_t(merge) > INT_MAX)
            throw std::runtime_error("vision: unsupported NemoChonk vision hyperparameters");
    }

    void init_default_limits() {
        const int a = align();
        const int side = std::max(1, max_image_size / a);
        min_tok = 2;
        max_tok = side * (side + 1);  // 55 * 56 = 3080 for 1540px
    }

    NemoChonkVisionShape shape() const { return {n_embd, n_ff, patch, proj, merge, QB}; }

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

    // Read a matrix directly into 16-bit BF16 (sm_80+) or FP16 (Volta) destination buffer.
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
        const NemoChonkVisionBuffers b = nemochonk_vision_buffers(shape(), pw, ph);
        d_layer_w = Dev(b.layer_w);
        d_small_w = Dev(b.small_w);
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
        d_layer_w = Dev();
        d_small_w = Dev();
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

    void linear_ptr(const void * w_dev, int in, int out, const float * x, float * y, int n, bool apply_gelu) {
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
            if (gelu_tanh) tqllm_cuda::vis_bias(y, nullptr, n, out, true, st);
            else tqllm_cuda::vis_bias_gelu_erf(y, nullptr, n, out, st);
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

    const float * encode_impl(const VisionImage & im, int & nx, int & ny, const MakeRoom & make_room) {
        const int a = align();
        if (im.w <= 0 || im.h <= 0 || im.w > 65536 || im.h > 65536 ||
            (im.w % a) != 0 || (im.h % a) != 0 ||
            im.chw.size() != size_t(3) * size_t(im.w) * size_t(im.h))
            throw std::runtime_error("vision: NemoChonk image not patch*merge-aligned");
        const int pw = im.w / patch, ph = im.h / patch;
        const int64_t N64 = int64_t(pw) * int64_t(ph);
        if (N64 <= 0 || N64 > (int64_t(1) << 22))
            throw std::runtime_error("vision: patch count exceeds NemoChonk limit");
        const int N = int(N64);
        const int kk = 3 * patch * patch;
        const int D = n_embd, FF = n_ff, P = proj, hd = D / n_head;
        const int nx_grid = pw / merge, ny_grid = ph / merge;
        const int n_grid = nx_grid * ny_grid;
        const bool has_end = !img_end_f32.empty();
        const int n_out = ny_grid * (nx_grid + 1) - (has_end ? 0 : 1);
        const int m2 = merge * merge;

        // Extract patches in row-major order: t = py * pw + px, pos = (py, px), layout [c][ky][kx]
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
            (void)cudaGetLastError();
            release_scratch();
            d_out = Dev();
            make_room(need, retry_headroom);
            allocate_scratch(pw, ph);
        }

        // Partition d_small_w: [patch_conv: D*kk] [ln_pre: D] [pre_mm_norm: D] [attn_norm: D] [ffn_norm: D] [break: P] [end: P]
        float * d_patch_w = d_small_w.as<float>();
        float * d_ln_pre = d_patch_w + size_t(D) * size_t(kk);
        float * d_pre_mm = d_ln_pre + size_t(D);
        float * d_attn_n = d_pre_mm + size_t(D);
        float * d_ffn_n = d_attn_n + size_t(D);
        float * d_break = d_ffn_n + size_t(D);
        float * d_end = d_break + size_t(P);

        {
            const auto pw_f = read_f32(patch_conv_ref);
            const auto lnp_f = read_f32(ln_pre_ref);
            ck(cudaMemcpyAsync(d_patch_w, pw_f.data(), pw_f.size() * sizeof(float), cudaMemcpyHostToDevice, st));
            ck(cudaMemcpyAsync(d_ln_pre, lnp_f.data(), lnp_f.size() * sizeof(float), cudaMemcpyHostToDevice, st));
            if (add_pre_mm_norm) {
                const auto pmn_f = read_f32(pre_mm_norm_ref);
                ck(cudaMemcpyAsync(d_pre_mm, pmn_f.data(), pmn_f.size() * sizeof(float), cudaMemcpyHostToDevice, st));
            }
            ck(cudaMemcpyAsync(d_break, img_break_f32.data(), size_t(P) * sizeof(float), cudaMemcpyHostToDevice, st));
            if (has_end) {
                ck(cudaMemcpyAsync(d_end, img_end_f32.data(), size_t(P) * sizeof(float), cudaMemcpyHostToDevice, st));
            }
            ck(cudaMemcpyAsync(d_cols.p, cols.data(), cols.size() * sizeof(float), cudaMemcpyHostToDevice, st));
            ck(cudaMemcpyAsync(d_pos.p, pos.data(), pos.size() * sizeof(int), cudaMemcpyHostToDevice, st));
            // Wait before pw_f / lnp_f / pmn_f locals go out of scope!
            ck(cudaStreamSynchronize(st));
        }

        auto * X = d_x.as<float>();
        auto * T = d_t.as<float>();
        auto * QKV = d_qkv.as<float>();
        auto * A = d_a.as<float>();
        auto * G = d_g.as<float>();
        auto * U = d_u.as<float>();

        // 1. Patch conv -> T, then ln_pre (RMSNorm) -> X
        {
            const float one = 1.f, zero = 0.f;
            cb(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, D, N, kk, &one, d_patch_w, kk,
                           d_cols.as<float>(), kk, &zero, T, D));
            tqllm_cuda::vis_rms_norm(T, d_ln_pre, X, N, D, eps, st);
        }

        // 2. Stream ViT layers 0..n_layer-1 through reusable single-layer GPU staging buffer d_layer_w
        const size_t dd = size_t(D) * size_t(D);
        const size_t df = size_t(D) * size_t(FF);
        const size_t layer_elems = 4u * dd + 3u * df;
        std::vector<uint16_t> h_layer(layer_elems);
        std::vector<float> h_norms(2u * size_t(D));

        auto * d_w_base = d_layer_w.as<uint16_t>();
        const void * d_w_qkv = d_w_base;
        const void * d_w_o = d_w_base + 3u * dd;
        const void * d_w_w1 = d_w_base + 4u * dd;
        const void * d_w_w3 = d_w_base + 4u * dd + df;
        const void * d_w_w2 = d_w_base + 4u * dd + 2u * df;
        const float scale = 1.f / std::sqrt(float(hd));

        for (int l = 0; l < n_layer; ++l) {
            const auto & L = layers[size_t(l)];
            // Read layer l weights from page cache on CPU while previous layer finishes on GPU
            read_mat16_into(L.wq, h_layer.data());
            read_mat16_into(L.wk, h_layer.data() + dd);
            read_mat16_into(L.wv, h_layer.data() + 2u * dd);
            read_mat16_into(L.wo, h_layer.data() + 3u * dd);
            read_mat16_into(L.w1, h_layer.data() + 4u * dd);
            read_mat16_into(L.w3, h_layer.data() + 4u * dd + df);
            read_mat16_into(L.w2, h_layer.data() + 4u * dd + 2u * df);
            const auto an = read_f32(L.attn_norm);
            const auto fn = read_f32(L.ffn_norm);
            std::memcpy(h_norms.data(), an.data(), size_t(D) * sizeof(float));
            std::memcpy(h_norms.data() + D, fn.data(), size_t(D) * sizeof(float));

            // Synchronize before overwriting d_layer_w / d_attn_n / d_ffn_n
            if (l > 0) ck(cudaStreamSynchronize(st));
            ck(cudaMemcpyAsync(d_w_base, h_layer.data(), layer_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
            ck(cudaMemcpyAsync(d_attn_n, h_norms.data(), 2u * size_t(D) * sizeof(float), cudaMemcpyHostToDevice, st));

            tqllm_cuda::vis_rms_norm(X, d_attn_n, T, N, D, eps, st);
            linear_ptr(d_w_qkv, D, 3 * D, T, QKV, N, false);
            tqllm_cuda::vis_rope_pixtral(QKV, d_pos.as<int>(), N, n_head, hd, 3 * D, rope_theta, st);
            attention(QKV, A, N, hd, scale);
            linear_ptr(d_w_o, D, D, A, T, N, false);
            tqllm_cuda::vis_add(X, T, int64_t(N) * D, st);

            tqllm_cuda::vis_rms_norm(X, d_ffn_n, T, N, D, eps, st);
            linear_ptr(d_w_w1, D, FF, T, G, N, false);
            linear_ptr(d_w_w3, D, FF, T, U, N, false);
            tqllm_cuda::vis_swiglu(G, U, G, int64_t(N) * FF, st);
            linear_ptr(d_w_w2, FF, D, G, T, N, false);
            tqllm_cuda::vis_add(X, T, int64_t(N) * D, st);
        }

        // 3. pre_mm_projector_norm -> 2x2 unfold -> PatchMerger -> Adapter (w_in + GELU-tanh -> w_out) -> Sentinels
        if (add_pre_mm_norm) {
            tqllm_cuda::vis_rms_norm(X, d_pre_mm, T, N, D, eps, st);
            tqllm_cuda::vis_unfold_merge(T, G, ph, pw, D, merge, st);
        } else {
            tqllm_cuda::vis_unfold_merge(X, G, ph, pw, D, merge, st);
        }

        auto run_proj_mat = [&](const TensorSlice & sl, int in, int out, const float * src, float * dst, bool gelu) {
            if (h_layer.size() < sl.elems) h_layer.resize(sl.elems);
            read_mat16_into(sl, h_layer.data());
            ck(cudaStreamSynchronize(st));
            ck(cudaMemcpyAsync(d_w_base, h_layer.data(), sl.elems * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
            linear_ptr(d_w_base, in, out, src, dst, n_grid, gelu);
        };

        run_proj_mat(merger_ref, D * m2, D, G, U, /*gelu=*/false);
        run_proj_mat(adapter_in_ref, D, P, U, G, /*gelu=*/true);
        run_proj_mat(adapter_out_ref, P, P, G, U, /*gelu=*/false);

        tqllm_cuda::vis_assemble_pixtral(U, d_break, has_end ? d_end : nullptr, d_out.as<float>(), nx_grid, ny_grid, P, st);
        ck(cudaGetLastError());
        ck(cudaStreamSynchronize(st));
        release_scratch();

        nx = n_out;
        ny = 1;
        return d_out.as<float>();
    }

    cudaStream_t st = nullptr;
    CublasHandle blas;
    bool use_bf16 = false;
    int n_embd = 2048, n_ff = 6144, n_layer = 30, n_head = 16, patch = 14, proj = 3072, merge = 2;
    int max_image_size = 1540;
    int min_tok = 2, max_tok = 3080;
    float eps = 1e-5f, rope_theta = 10000.0f;
    bool add_pre_mm_norm = true;
    bool gelu_tanh = true;
    float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    float stdv[3] = {0.26862954f, 0.26130258f, 0.27577711f};

    TensorSlice patch_conv_ref, ln_pre_ref, pre_mm_norm_ref, merger_ref, adapter_in_ref, adapter_out_ref;
    std::vector<LayerRefs> layers;
    std::vector<float> img_break_f32, img_end_f32;
    std::map<std::string, std::unique_ptr<os::ReadFile>> open_files;

    // Transient per-encode device buffers (0 bytes held between requests except d_out)
    Dev d_layer_w, d_small_w, d_cols, d_pos, d_x, d_t, d_qkv, d_a, d_g, d_u, d_h, d_s, d_out;
    static constexpr int QB = 1024;
};

}  // namespace

bool has_nemochonk_embedded_vision(const std::string & path) {
    try {
        const fs::path dir(path);
        std::error_code ec;
        if (!fs::is_directory(dir, ec)) return false;
        const bool has_params = fs::is_regular_file(dir / "params.json", ec);
        const bool has_config = !has_params && fs::is_regular_file(dir / "config.json", ec);
        if (!has_params && !has_config) return false;
        const Json root = parse_json(slurp_file(dir / (has_params ? "params.json" : "config.json")));
        if (root.kind != Json::Object) return false;
        if (has_params) {
            if (!find_vision_obj(root, /*from_params=*/true, /*strict=*/false)) return false;
        } else {
            if (!is_nemochonk_config_json(root)) return false;
        }
        const auto idx = safetensors_index(dir);
        auto has_float = [&](const char * name) {
            const auto it = idx.find(name);
            return it != idx.end() && is_float_st_dtype(it->second.dtype);
        };
        if (!has_float("vision_encoder.patch_conv.weight") || !has_float("patch_merger.merging_layer.weight"))
            return false;
        if (!has_params) {
            return has_float("vision_language_adapter.w_in.weight") &&
                   has_float("vision_language_adapter.w_out.weight") &&
                   has_float("tok_embeddings.weight");
        }
        return true;
    } catch (...) {
        return false;
    }
}

std::unique_ptr<VisionEncoder> make_nemochonk_vision_hf(const std::string & dir, cudaStream_t stream) {
    auto enc = std::make_unique<NemoChonkVision>(stream);
    enc->load_hf(dir);
    return enc;
}

std::unique_ptr<VisionEncoder> make_nemochonk_vision_gguf(const GgufFile & f, cudaStream_t stream) {
    auto enc = std::make_unique<NemoChonkVision>(stream);
    enc->load_gguf(f);
    return enc;
}

}  // namespace tqllm
