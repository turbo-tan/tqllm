#pragma once
// Optional 1-loop LoRA draft adapter loader and side-path GEMM helper for Inkling-2-Mini self-speculation.
#include "gguf.hpp"
#include "inkling2_experts.hpp"
#include "nlohmann/json.hpp"
#include "safetensors.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm::inkling2_selfspec {

using bf16 = __nv_bfloat16;
using Dev = tqllm::inkling2_experts::Dev;

struct SelfLora {
    Dev A, B;
    int r = 0, in = 0, out = 0;
    float scale = 1.f;
};

struct LayerSelfLora {
    SelfLora q, k, v, rel, o;
};

inline float bf16_to_f32(uint16_t v) {
    uint32_t u = uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float half_to_f32(uint16_t h) {
    const uint32_t s = uint32_t(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
    float v;
    if (e == 0) v = std::ldexp(float(m), -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp(float(m | 1024u), int(e) - 25);
    uint32_t u;
    std::memcpy(&u, &v, 4);
    u |= s;
    std::memcpy(&v, &u, 4);
    return v;
}

struct ProjShape {
    int rows = 0, cols = 0;
};

struct LayerProjShapes {
    ProjShape q, k, v, rel, o;
};

inline tqllm::Json read_json_file(const std::filesystem::path & f) {
    std::ifstream in(f, std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return tqllm::Parser(text).parse();
}
// a number of a drafter's or an adapter's JSON config that must be there; json_whole: a size or count from `least` up to INT_MAX
inline double json_num(const tqllm::Json & j, const char * k) {
    const auto * v = j.get(k);
    if (!v || v->kind != tqllm::Json::Number || !std::isfinite(v->num)) throw std::runtime_error(std::string("inkling2: config: no number under ") + k);
    return v->num;
}
inline int json_whole(const tqllm::Json & j, const char * k, int least = 1) {
    const double v = json_num(j, k);
    if (!(v >= least && v <= std::numeric_limits<int>::max()) || v != std::floor(v))
        throw std::runtime_error(std::string("inkling2: config: ") + k + " must be a whole number of at least " + std::to_string(least));
    return int(v);
}

inline void apply_self_lora(cublasHandle_t blas, const SelfLora & lr, const bf16 * x, bf16 * y, int n, void * tmp_p);
inline int load_self_lora_adapter(const std::string & adapter_dir, const std::vector<LayerProjShapes> & shapes,
                                  std::vector<LayerSelfLora> & out_loras, Dev & out_tmp);

inline void apply_layer_qkv_lora(cublasHandle_t blas, const std::vector<LayerSelfLora> & loras, int l,
                                 const bf16 * pxq, const bf16 * pxk, const bf16 * pxv,
                                 bf16 * q, bf16 * rs, bf16 * kraw, bf16 * vraw, int n, void * tmp_p) {
    if (size_t(l) >= loras.size()) return;
    const auto & lr = loras[size_t(l)];
    apply_self_lora(blas, lr.q, pxq, q, n, tmp_p);
    apply_self_lora(blas, lr.rel, pxq, rs, n, tmp_p);
    apply_self_lora(blas, lr.k, pxk, kraw, n, tmp_p);
    apply_self_lora(blas, lr.v, pxv, vraw, n, tmp_p);
}

inline size_t dflash_or_mtp_bytes(const std::string & dir) {
    namespace fs = std::filesystem;
    if (dir.empty()) return 0;
    const fs::path df = fs::path(dir) / "model.safetensors", mtp = fs::path(dir) / "mtp.safetensors";
    std::error_code ec;
    const size_t w = fs::exists(df, ec) ? size_t(fs::file_size(df, ec)) : fs::exists(mtp, ec) ? size_t(fs::file_size(mtp, ec)) : 0;
    return w * 3 / 2 + (size_t(384) << 20);
}

inline bool is_dflash2_dir(const std::string & dir) {
    const auto cfg = std::filesystem::path(dir) / "config.json";
    if (!std::filesystem::exists(cfg) || !std::filesystem::exists(std::filesystem::path(dir) / "model.safetensors")) return false;
    try {
        const auto j = read_json_file(cfg);
        const auto * a = j.get("architectures");
        return a && !a->arr.empty() && a->arr[0].str == "DFlash2DraftModel";
    } catch (const std::exception &) { return false; }
}

// config.json of a DFlash2 drafter folder, checked against the target's hidden size, K/V heads and block
struct Dflash2Config { int layers = 0, heads = 0, ffn = 0, window = 0, group = 0, mask = 0; float eps = 1e-6f, theta = 1e4f; };
inline Dflash2Config read_dflash2_config(const std::string & dir, int hidden, int kv_heads, int block) {
    const auto cfg = read_json_file(std::filesystem::path(dir) / "config.json");
    const auto * dcp = cfg.get("dflash_config");
    if (!dcp) throw std::runtime_error("inkling2 DFlash2: no dflash_config in " + dir);
    const auto & dc = *dcp;
    Dflash2Config c;
    const int head_dim = json_whole(cfg, "head_dim");
    c.layers = json_whole(cfg, "num_hidden_layers"); c.heads = json_whole(cfg, "num_attention_heads"); c.ffn = json_whole(cfg, "intermediate_size");
    if (cfg.get("rms_norm_eps")) c.eps = float(json_num(cfg, "rms_norm_eps"));
    c.window = json_whole(cfg, "sliding_window");
    if (const auto * rp = cfg.get("rope_parameters")) if (rp->get("rope_theta")) c.theta = float(json_num(*rp, "rope_theta"));
    c.group = json_whole(dc, "conv_group_size"); c.mask = json_whole(dc, "mask_token_id", 0);
    std::vector<double> taps;
    if (const auto * t = dc.get("target_layer_ids")) for (const auto & v : t->arr) taps.push_back(v.num);
    const auto * mode = dc.get("selector_softcap_mode");
    if (json_whole(cfg, "hidden_size") != hidden || head_dim != 128 || json_whole(cfg, "num_key_value_heads") != kv_heads || c.heads % kv_heads ||
        taps != std::vector<double>{5, 23, 41, 48} || json_whole(dc, "block_size") != block || json_whole(dc, "conv_kernel_size") != 2 ||
        json_whole(dc, "selector_top_k") != 16 || json_whole(dc, "selector_rank") != 256 || hidden % c.group || !mode || mode->str != "after_correction" ||
        c.window > 1 << 24)
        throw std::runtime_error("inkling2: unsupported DFlash2 drafter configuration in " + dir);
    if (c.layers > kMostLayers) throw std::runtime_error("inkling2 DFlash2: num_hidden_layers is out of range");
    check_int_product("inkling2 DFlash2: num_attention_heads x head_dim", {int64_t(c.heads) + 2 * int64_t(kv_heads), head_dim});
    check_int_product("inkling2 DFlash2: 2 x intermediate_size", {2, c.ffn});
    return c;
}

template <typename LayerVec>
inline int load_self_lora_from_layers(const std::string & adapter_dir, const LayerVec & Ls,
                                      std::vector<LayerSelfLora> & out_loras, Dev & out_tmp) {
    std::vector<LayerProjShapes> shapes(Ls.size());
    for (size_t l = 0; l < Ls.size(); ++l) {
        const auto & Y = Ls[l];
        shapes[l] = {{Y.wq.rows, Y.wq.cols}, {Y.wk.rows, Y.wk.cols}, {Y.wv.rows, Y.wv.cols}, {Y.wr.rows, Y.wr.cols}, {Y.wo.rows, Y.wo.cols}};
    }
    return load_self_lora_adapter(adapter_dir, shapes, out_loras, out_tmp);
}

inline size_t self_spec_adapter_bytes(const std::string & adapter_dir) {
    namespace fs = std::filesystem;
    if (adapter_dir.empty()) return size_t(32) << 20;
    const fs::path p(adapter_dir);
    const fs::path st_path = fs::is_directory(p) ? (p / "adapter_model.safetensors") : p;
    std::error_code ec;
    const size_t w = fs::exists(st_path, ec) ? size_t(fs::file_size(st_path, ec)) : 0;
    return w + (size_t(64) << 20);
}

template <typename SlotVec>
inline void copy_base_conv(SlotVec & slots, int L, int G, int HD, int D, bool to_snap, cudaStream_t s) {
    const int C[4] = {G * HD, G * HD, D, D};
    for (int sl = 0; sl < L; ++sl) {
        for (int c = 0; c < 4; ++c) {
            void * dst = to_snap ? slots[size_t(sl)].snap[c].p : slots[size_t(sl)].conv[c].p;
            const void * src = to_snap ? slots[size_t(sl)].conv[c].p : slots[size_t(sl)].snap[c].p;
            if (cudaMemcpyAsync(dst, src, size_t(C[c]) * 12, cudaMemcpyDeviceToDevice, s) != cudaSuccess)
                throw std::runtime_error("inkling2: conv copy failed");
        }
    }
}

struct SelfSpecState {
    bool on = false, draft_active = false;
    std::vector<LayerSelfLora> loras;
    Dev tmp;
    cudaGraphExec_t draft_graph = nullptr;
    void clear_graph() {
        if (draft_graph) {
            cudaGraphExecDestroy(draft_graph);
            draft_graph = nullptr;
        }
    }
    ~SelfSpecState() { clear_graph(); }
};

template <typename SlotVec>
inline void ensure_verify_buffers(SlotVec & slots, int len, int G, int HD, int D) {
    if (len) throw std::runtime_error("inkling2 spec: enable before the first forward");
    const int C[4] = {G * HD, G * HD, D, D};
    for (auto & S : slots) {
        if (S.hist[0].p) continue;
        for (int c = 0; c < 4; ++c) {
            S.hist[c] = Dev(size_t(8) * C[c] * 2);
            S.snap[c] = Dev(size_t(C[c]) * 12);
        }
    }
}

template <typename SlotVec, typename StepFn, typename CapFn>
inline void run_self_draft(SlotVec & slots, int L, int G, int HD, int D, int context, int & len,
                           int * h_len, int * h_tok, const int * h_next, bool & greedy_step, SelfSpecState & ss,
                           bool can_graph, cudaStream_t s,
                           int anchor, std::vector<int> & out_tokens, int steps, StepFn && step_p1, CapFn && cap_fn) {
    const int max_steps = std::min(7, context - len - 1);
    steps = std::max(0, std::min(steps, max_steps));
    out_tokens.clear();
    if (steps <= 0) return;
    const int base_len = len;
    copy_base_conv(slots, L, G, HD, D, true, s);
    greedy_step = true;
    ss.draft_active = true;
    try {
        out_tokens.reserve(size_t(steps));
        for (int i = 0; i < steps; ++i) {
            *h_len = len;
            *h_tok = i == 0 ? anchor : out_tokens.back();
            if (can_graph) {
                if (!ss.draft_graph) ss.draft_graph = cap_fn();
                if (cudaGraphLaunch(ss.draft_graph, s) != cudaSuccess)
                    throw std::runtime_error("inkling2: self_draft graph launch failed");
            } else {
                step_p1();
            }
            if (cudaStreamSynchronize(s) != cudaSuccess) throw std::runtime_error("inkling2: self_draft sync failed");
            out_tokens.push_back(*h_next);
            len += 1;
        }
    } catch (...) {
        ss.draft_active = false;
        greedy_step = false;
        copy_base_conv(slots, L, G, HD, D, false, s);
        len = base_len;
        *h_len = base_len;
        throw;
    }
    ss.draft_active = false;
    greedy_step = false;
    copy_base_conv(slots, L, G, HD, D, false, s);
    len = base_len;
    *h_len = base_len;
}

inline void apply_self_lora(cublasHandle_t blas, const SelfLora & lr, const bf16 * x, bf16 * y, int n, void * tmp_p) {
    if (!lr.r) return;
    const float one = 1.0f, zero = 0.0f;
    auto cb = [](cublasStatus_t e, const char * what) {
        if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("inkling2: cuBLAS ") + what + " " + std::to_string(int(e)));
    };
    cb(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, lr.r, n, lr.in, &one, lr.A.p, CUDA_R_16BF, lr.in,
                    x, CUDA_R_16BF, lr.in, &zero, tmp_p, CUDA_R_16BF, lr.r, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "self_lora_a");
    cb(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, lr.out, n, lr.r, &lr.scale, lr.B.p, CUDA_R_16BF, lr.r,
                    tmp_p, CUDA_R_16BF, lr.r, &one, y, CUDA_R_16BF, lr.out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "self_lora_b");
}

inline int load_self_lora_adapter(const std::string & adapter_dir, const std::vector<LayerProjShapes> & shapes,
                                  std::vector<LayerSelfLora> & out_loras, Dev & out_tmp) {
    namespace fs = std::filesystem;
    out_loras.clear();
    out_tmp = Dev();
    if (adapter_dir.empty()) return 0;

    const fs::path p(adapter_dir);
    const fs::path st_path = fs::is_directory(p) ? (p / "adapter_model.safetensors") : p;
    const fs::path cfg_path = st_path.parent_path() / "adapter_config.json";
    if (!fs::exists(st_path)) throw std::runtime_error("inkling2 self-spec: missing adapter file " + st_path.string());

    float lora_alpha = 0.f;
    int cfg_r = 0;
    if (fs::exists(cfg_path)) {
        std::ifstream in(cfg_path, std::ios::binary);
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const auto j = tqllm::Parser(text).parse();
        if (j.get("r")) cfg_r = json_whole(j, "r");
        if (j.get("lora_alpha")) lora_alpha = float(json_num(j, "lora_alpha"));
    }

    const auto idx = tqllm::safetensors_index_file(st_path);
    auto to_bf16 = [&](const tqllm::SafeTensor & st) {
        const auto raw = tqllm::safetensors_read(st);
        size_t n = 1;
        for (uint64_t d : st.shape) n *= size_t(d);
        std::vector<bf16> out_b(n);
        if (st.dtype == "BF16") {
            std::memcpy(out_b.data(), raw.data(), n * 2);
        } else if (st.dtype == "F32") {
            const float * f = reinterpret_cast<const float *>(raw.data());
            for (size_t i = 0; i < n; ++i) out_b[i] = __float2bfloat16_rn(f[i]);
        } else if (st.dtype == "F16") {
            const uint16_t * h = reinterpret_cast<const uint16_t *>(raw.data());
            for (size_t i = 0; i < n; ++i) out_b[i] = __float2bfloat16_rn(half_to_f32(h[i]));
        } else {
            throw std::runtime_error("inkling2 self-spec: unsupported lora dtype " + st.dtype);
        }
        Dev d(out_b.size() * 2);
        if (cudaMemcpy(d.p, out_b.data(), out_b.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess)
            throw std::runtime_error("inkling2 self-spec: upload failed");
        return d;
    };

    auto find_pair = [&](int layer, const char * proj) -> std::pair<const tqllm::SafeTensor *, const tqllm::SafeTensor *> {
        const std::string pat = "layers." + std::to_string(layer) + ".self_attn." + proj + ".";
        const tqllm::SafeTensor * ta = nullptr, * tb = nullptr;
        for (const auto & [k, st] : idx) {
            if (k.find(pat) == std::string::npos) continue;
            if (k.find("lora_A") != std::string::npos) ta = &st;
            else if (k.find("lora_B") != std::string::npos) tb = &st;
        }
        return {ta, tb};
    };

    const int L = int(shapes.size());
    out_loras.resize(size_t(L));
    int max_r = 0, loaded_pairs = 0;
    for (int l = 0; l < L; ++l) {
        const auto & sh = shapes[size_t(l)];
        auto load_one = [&](const char * proj, ProjShape base, SelfLora & dst) {
            auto [ta, tb] = find_pair(l, proj);
            if (!ta || !tb) return;
            if (ta->shape.size() != 2 || tb->shape.size() != 2)
                throw std::runtime_error("inkling2 self-spec: expected 2D LoRA tensors");
            const int r = int(ta->shape[0]), in = int(ta->shape[1]), out_d = int(tb->shape[0]);
            if (int(tb->shape[1]) != r || in != base.cols || out_d != base.rows)
                throw std::runtime_error("inkling2 self-spec: LoRA shape mismatch on layer " + std::to_string(l) + " " + proj);
            dst.r = r; dst.in = in; dst.out = out_d;
            dst.scale = (lora_alpha > 0.f ? lora_alpha : float(cfg_r > 0 ? cfg_r : r)) / float(r);
            dst.A = to_bf16(*ta);
            dst.B = to_bf16(*tb);
            max_r = std::max(max_r, r);
            ++loaded_pairs;
        };
        load_one("q_proj", sh.q, out_loras[size_t(l)].q);
        load_one("k_proj", sh.k, out_loras[size_t(l)].k);
        load_one("v_proj", sh.v, out_loras[size_t(l)].v);
        load_one("relative_position_bias", sh.rel, out_loras[size_t(l)].rel);
        load_one("o_proj", sh.o, out_loras[size_t(l)].o);
    }
    if (loaded_pairs == 0) throw std::runtime_error("inkling2 self-spec: no LoRA weights found in " + st_path.string());
    out_tmp = Dev(size_t(max_r) * 2);
    std::fprintf(stderr, "inkling2: loaded 1-loop self-spec adapter (%d pairs, max rank %d) from %s\n",
                 loaded_pairs, max_r, st_path.c_str());
    return loaded_pairs;
}

}  // namespace tqllm::inkling2_selfspec
