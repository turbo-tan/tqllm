#include "muse15_mlx.hpp"
#include "muse15_metal_kernels.hpp"
#include "attention_decode.hpp"
#include "contig_rc.hpp"
#include "debug.hpp"
#include "hf/hf_folder.hpp"
#include "matrix_unit.hpp"
#include "qmv_rows.hpp"
#include "safetensors.hpp"
#include <mlx/mlx.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tqllm::mlx_backend {
namespace mx = mlx::core;

namespace {

const Json* find_cfg(const HfFolder& h, const char* key) {
    if (const Json* v = h.config().get(key)) return v;
    return h.root().get(key);
}

double req_cfg_num(const HfFolder& h, const char* key) {
    const Json* v = find_cfg(h, key);
    if (!v || v->kind != Json::Number || !std::isfinite(v->num)) {
        throw std::runtime_error(std::string("muse15 MLX: missing/invalid config key ") + key);
    }
    return v->num;
}

double opt_cfg_num(const HfFolder& h, const char* key, double fallback) {
    const Json* v = find_cfg(h, key);
    if (!v || v->kind == Json::Null) return fallback;
    if (v->kind != Json::Number || !std::isfinite(v->num)) {
        throw std::runtime_error(std::string("muse15 MLX: invalid number for config key ") + key);
    }
    return v->num;
}

bool extract_theta(const Json* v, double& out) {
    if (!v) return false;
    if (v->kind == Json::Number && std::isfinite(v->num)) {
        out = v->num;
        return true;
    }
    if (v->kind == Json::Object) {
        const Json* rt = v->get("rope_theta");
        if (rt && rt->kind == Json::Number && std::isfinite(rt->num)) {
            out = rt->num;
            return true;
        }
    }
    return false;
}

// Linear projection backed by MLX affine Q4/Q8 (M5 BF16 NAX + qmv_rows) or BF16/F32 weight.
struct MuseProj {
    mx::array w{0.0f};
    std::optional<mx::array> scales, biases;
    int group = 64;
    int bits = 0;
    std::string mode = "affine";
    std::optional<mx::array> w_tail;
    int split_row = 0;

    mx::array apply(const mx::array& x) const {
        if (scales) {
            auto xs = muse15_bf16(x);
            return muse15_bf16(quantized_matmul_rows(xs, w, *scales, biases, group, bits, mode));
        }
        auto xw = x.dtype() == w.dtype() ? x : mx::astype(x, w.dtype());
        if (w_tail) {
            auto y0 = mx::matmul(xw, mx::swapaxes(w, -1, -2));
            auto y1 = mx::matmul(xw, mx::swapaxes(*w_tail, -1, -2));
            return muse15_bf16(mx::concatenate({y0, y1}, -1));
        }
        return muse15_bf16(mx::matmul(xw, mx::swapaxes(w, -1, -2)));
    }

    mx::array gather_rows(const mx::array& ids) const {
        auto i32 = mx::astype(ids, mx::int32);
        if (w_tail && !scales) {
            auto mask = mx::greater_equal(i32, mx::array(split_row, mx::int32));
            auto ia = mx::minimum(i32, mx::array(split_row - 1, mx::int32));
            auto ib = mx::maximum(mx::subtract(i32, mx::array(split_row, mx::int32)), mx::array(0, mx::int32));
            auto ra = mx::take(w, ia, 0);
            auto rb = mx::take(*w_tail, ib, 0);
            return muse15_bf16(mx::where(mx::expand_dims(mask, -1), rb, ra));
        }
        auto wr = mx::take(w, i32, 0);
        if (!scales) return muse15_bf16(wr);
        auto sr = mx::take(*scales, i32, 0);
        std::optional<mx::array> br;
        if (biases) br = mx::take(*biases, i32, 0);
        return muse15_bf16(mx::dequantize(wr, sr, br, group, bits, mode));
    }
};

struct MuseLayer {
    bool is_swa = true;
    mx::array attn_norm{0.0f}, attn_post_norm{0.0f};
    mx::array ffn_norm{0.0f}, ffn_post_norm{0.0f};
    mx::array q_norm{0.0f}, k_norm{0.0f};
    MuseProj q, k, v, gate, o;
    MuseProj ffn_gate, ffn_up, ffn_down;

    // Contiguous KV cache: [1, n_head_kv, cap, head_dim] BF16.
    // For SWA layers, cap = sliding_window + kScratchTail (ring buffer with scratch tail for verify/rollback).
    // For global full-attention layers, cap = max_ctx_alloc.
    std::optional<mx::array> k_cache, v_cache;
    int cache_cap = 0;
};

constexpr int kSwaScratchTail = 64;

Muse15Config parse_muse15_config(const HfFolder& f) {
    Muse15Config cfg;
    cfg.n_layer = int(req_cfg_num(f, "num_hidden_layers"));
    cfg.hidden_size = int(req_cfg_num(f, "hidden_size"));
    cfg.intermediate_size = int(req_cfg_num(f, "intermediate_size"));
    cfg.n_head = int(req_cfg_num(f, "num_attention_heads"));
    cfg.n_head_kv = int(req_cfg_num(f, "num_key_value_heads"));
    cfg.head_dim = int(opt_cfg_num(f, "head_dim", double(cfg.hidden_size / cfg.n_head)));
    cfg.vocab_size = int(req_cfg_num(f, "vocab_size"));
    cfg.max_ctx = int(opt_cfg_num(f, "max_position_embeddings", 131072.0));
    cfg.rms_norm_eps = float(req_cfg_num(f, "rms_norm_eps"));
    cfg.post_norm_eps = float(opt_cfg_num(f, "post_norm_eps", 1e-8));
    cfg.sliding_window = int(opt_cfg_num(f, "sliding_window", 2048.0));
    cfg.qk_scale_factor = float(opt_cfg_num(f, "qk_scale_factor", 3.87));
    cfg.output_multiplier = float(opt_cfg_num(f, "output_multiplier", opt_cfg_num(f, "logit_scale", 1.0)));
    cfg.final_logit_softcapping = float(opt_cfg_num(f, "final_logit_softcapping", 0.0));

    cfg.is_swa.assign(size_t(cfg.n_layer), false);
    if (const Json* lt = find_cfg(f, "layer_types"); lt && lt->kind == Json::Array) {
        if (int(lt->arr.size()) != cfg.n_layer) {
            throw std::runtime_error("muse15 MLX: layer_types length mismatch");
        }
        for (int i = 0; i < cfg.n_layer; ++i) {
            const std::string& s = lt->arr[size_t(i)].str;
            if (s == "sliding_attention" || s == "sliding_window") {
                cfg.is_swa[size_t(i)] = true;
            } else if (s == "full_attention") {
                cfg.is_swa[size_t(i)] = false;
            } else {
                throw std::runtime_error("muse15 MLX: unknown layer_types value: " + s);
            }
        }
    } else {
        // Default 3 sliding : 1 full schedule matching Muse-Glimmer-1.5-30B.
        for (int i = 0; i < cfg.n_layer; ++i) {
            cfg.is_swa[size_t(i)] = (i % 4) < 3;
        }
    }

    double swa_theta = 500000.0;
    double global_theta = 0.0;
    bool have_swa = false, have_global = false;
    if (const Json* lrt = find_cfg(f, "layer_rope_theta")) {
        if (lrt->kind == Json::Object) {
            have_swa = extract_theta(lrt->get("sliding_attention"), swa_theta);
            have_global = extract_theta(lrt->get("full_attention"), global_theta);
        } else if (lrt->kind == Json::Array && int(lrt->arr.size()) == cfg.n_layer) {
            for (int i = 0; i < cfg.n_layer; ++i) {
                double val = 0.0;
                if (!extract_theta(&lrt->arr[size_t(i)], val)) continue;
                if (cfg.is_swa[size_t(i)] && !have_swa) {
                    swa_theta = val;
                    have_swa = true;
                } else if (!cfg.is_swa[size_t(i)] && !have_global) {
                    global_theta = val;
                    have_global = true;
                }
            }
        } else {
            have_swa = extract_theta(lrt, swa_theta);
            have_global = extract_theta(lrt, global_theta);
        }
    }
    if (!have_swa) {
        if (const Json* rp = find_cfg(f, "rope_parameters"); rp && rp->kind == Json::Object) {
            have_swa = extract_theta(rp->get("sliding_attention"), swa_theta);
            if (!have_swa) have_swa = extract_theta(rp, swa_theta);
            if (!have_global) have_global = extract_theta(rp->get("full_attention"), global_theta);
        }
    }
    if (!have_swa) swa_theta = opt_cfg_num(f, "rope_theta", 500000.0);
    if (!have_global) global_theta = 0.0;
    cfg.rope_theta_swa = float(swa_theta);
    cfg.rope_theta_global = float(global_theta);
    return cfg;
}

}  // namespace

struct MuseGlimmer15::Impl {
    Muse15Config cfg;
    int ctx = 8192;
    int pos = 0;
    MuseProj embed;
    mx::array final_norm{0.0f};
    MuseProj lm_head;
    std::vector<MuseLayer> layers;

    Impl(const std::string& folder, int context, bool exact, int dense_bits)
        : ctx(context) {
        HfFolder f(folder);
        if (f.architecture() != "MuseGlimmerForConditionalGeneration") {
            throw std::runtime_error("muse15 MLX: not a MuseGlimmerForConditionalGeneration folder: " + folder);
        }
        cfg = parse_muse15_config(f);
        if (ctx <= 0) ctx = std::min(cfg.max_ctx, 8192);
        if (ctx > cfg.max_ctx) ctx = cfg.max_ctx;

        const bool want_bf16 = tqllm::debug_on("muse_bf16");
        const bool want_q8 = !want_bf16 && (tqllm::debug_on("muse_q8") || (!exact && dense_bits == 8));
        const bool use_q4 = !want_bf16 && !want_q8;
        const bool use_q8 = want_q8;
        bool any_prequant = false;
        const Json* qroot = f.root().get("quantization") ? f.root().get("quantization") : f.config().get("quantization");
        const std::string P = f.has("model.language_model.embed_tokens.weight") ? "model.language_model." : "model.";

        auto view_bytes = [&](const uint8_t* ptr, size_t nbytes, const std::string& dtype, const mx::Shape& shape, const std::string& name) {
            if (nbytes > size_t(std::numeric_limits<int>::max())) {
                throw std::runtime_error("muse15 MLX: tensor chunk exceeds 2 GB for " + name);
            }
            mx::array raw(ptr, {int(nbytes)}, mx::uint8);
            mx::array val = raw;
            if (dtype == "BF16") {
                val = mx::reshape(mx::view(raw, mx::bfloat16), shape);
            } else if (dtype == "F16") {
                val = muse15_bf16(mx::reshape(mx::view(raw, mx::float16), shape));
            } else if (dtype == "F32") {
                val = mx::reshape(mx::view(raw, mx::float32), shape);
            } else if (dtype == "U32") {
                val = mx::reshape(mx::view(raw, mx::uint32), shape);
            } else if (dtype == "U8") {
                val = mx::reshape(raw, shape);
            } else {
                throw std::runtime_error("muse15 MLX: unsupported safetensors dtype " + dtype + " for " + name);
            }
            mx::eval(val);
            return val;
        };

        auto read_tensor = [&](const std::string& name) {
            const auto& st = f.at(name);
            mx::Shape shape;
            for (auto d : st.shape) shape.push_back(int(d));
            const auto bytes = safetensors_read(st);
            return view_bytes(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(), st.dtype, shape, name);
        };

        auto load_norm = [&](const std::string& name, bool plus_one) {
            auto w = muse15_f32(read_tensor(name));
            if (plus_one) w = mx::add(w, mx::array(1.0f, mx::float32));
            w = contig_rc(w);
            mx::eval(w);
            return w;
        };

        auto make_const_vec = [&](int n, float val) {
            auto v = mx::full({n}, val, mx::float32);
            mx::eval(v);
            return v;
        };

        auto load_proj = [&](const std::string& name, bool force_q8 = false, bool for_embed = false) -> MuseProj {
            const auto& wst = f.at(name);
            if (wst.dtype == "U32" && name.size() > 7 && name.compare(name.size() - 7, 7, ".weight") == 0) {
                const std::string stem = name.substr(0, name.size() - 7);
                if (f.has(stem + ".scales")) {
                    any_prequant = true;
                    const bool has_bi = f.has(stem + ".biases");
                    int grp = 64, qbits = 0;
                    std::string qmode = has_bi ? "affine" : "mxfp4";
                    auto apply_q = [&](const Json* obj) {
                        if (!obj || obj->kind != Json::Object) return;
                        if (const auto* g = obj->get("group_size")) grp = int(g->num);
                        if (const auto* b = obj->get("bits")) qbits = int(b->num);
                        if (const auto* m = obj->get("mode")) qmode = m->str;
                    };
                    apply_q(qroot);
                    if (qroot) {
                        apply_q(qroot->get(stem.c_str()));
                        if (stem.rfind("model.language_model.", 0) == 0) {
                            apply_q(qroot->get(stem.substr(21).c_str()));
                        } else if (stem.rfind("model.", 0) == 0) {
                            apply_q(qroot->get(stem.substr(6).c_str()));
                        }
                    }
                    auto wq = contig_rc(read_tensor(name));
                    auto sc_raw = read_tensor(stem + ".scales");
                    auto sc = contig_rc(qmode == "mxfp4" ? sc_raw : muse15_bf16(sc_raw));
                    std::optional<mx::array> bi;
                    if (has_bi) bi = contig_rc(muse15_bf16(read_tensor(stem + ".biases")));
                    const int n_groups = sc.shape(1);
                    const int total_bits = wq.shape(1) * 32;
                    const int cols = n_groups * grp;
                    if (qbits <= 0) qbits = total_bits / cols;
                    mx::eval({wq, sc});
                    if (bi) mx::eval(*bi);
                    return MuseProj{std::move(wq), std::move(sc), std::move(bi), grp, qbits, qmode};
                }
            }
            if (wst.bytes > uint64_t(std::numeric_limits<int>::max()) && wst.shape.size() == 2) {
                // > 2 GB 2-D matrix (e.g. 202048 x 6656 BF16 embed_tokens.weight = 2.69 GB): split row-wise into two < 2 GB halves
                const int rows = int(wst.shape[0]), cols = int(wst.shape[1]);
                const int half = rows / 2;
                const auto bytes = safetensors_read(wst);
                const size_t row_bytes = bytes.size() / size_t(rows);
                const auto* base = reinterpret_cast<const uint8_t*>(bytes.data());
                auto w0 = contig_rc(muse15_bf16(view_bytes(base, size_t(half) * row_bytes, wst.dtype, {half, cols}, name)));
                auto w1 = contig_rc(muse15_bf16(view_bytes(base + size_t(half) * row_bytes, size_t(rows - half) * row_bytes,
                                                           wst.dtype, {rows - half, cols}, name)));
                if (!for_embed && !want_bf16 && cols % 64 == 0) {
                    const int qbits = (!force_q8 && use_q4) ? 4 : 8;
                    auto q0 = mx::quantize(w0, 64, qbits, "affine");
                    auto q1 = mx::quantize(w1, 64, qbits, "affine");
                    auto qw = contig_rc(mx::concatenate({q0[0], q1[0]}, 0));
                    auto qs = contig_rc(mx::concatenate({q0[1], q1[1]}, 0));
                    auto qb = contig_rc(mx::concatenate({q0[2], q1[2]}, 0));
                    mx::eval({qw, qs, qb});
                    return MuseProj{std::move(qw), std::move(qs), std::move(qb), 64, qbits, "affine"};
                }
                mx::eval({w0, w1});
                MuseProj mp;
                mp.w = std::move(w0);
                mp.w_tail = std::move(w1);
                mp.split_row = half;
                return mp;
            }
            auto w = contig_rc(muse15_bf16(read_tensor(name)));
            const int cols = w.shape(1);
            if (!for_embed && !want_bf16 && cols % 64 == 0) {
                if (!force_q8 && use_q4) {
                    auto q = mx::quantize(w, 64, 4, "affine");
                    mx::eval(q);
                    return MuseProj{std::move(q[0]), std::move(q[1]), std::move(q[2]), 64, 4, "affine"};
                }
                if (force_q8 || use_q8) {
                    auto q = mx::quantize(w, 64, 8, "affine");
                    mx::eval(q);
                    return MuseProj{std::move(q[0]), std::move(q[1]), std::move(q[2]), 64, 8, "affine"};
                }
            }
            mx::eval(w);
            return MuseProj{std::move(w), std::nullopt, std::nullopt, 0, 0, ""};
        };

        embed = load_proj(P + "embed_tokens.weight", false, true);

        // Final norm.weight is NOT centered (offset = 0.0f even in raw HF).
        final_norm = load_norm(P + "norm.weight", false);

        // Untied lm_head: keep in Q8_0 g64 when quantizing BF16 on the fly (or pre-quantized layout on disk).
        const std::string lm_name = f.has("lm_head.weight") ? "lm_head.weight" : (P + "embed_tokens.weight");
        lm_head = load_proj(lm_name, !want_bf16);

        const mx::array q_norm_synth = make_const_vec(cfg.head_dim, cfg.qk_scale_factor);
        const mx::array k_norm_synth = make_const_vec(cfg.head_dim, 1.0f);

        layers.reserve(size_t(cfg.n_layer));
        for (int l = 0; l < cfg.n_layer; ++l) {
            const std::string s = P + "layers." + std::to_string(l) + ".";
            MuseLayer L;
            L.is_swa = cfg.is_swa[size_t(l)];
            // Four per-layer norms are CenteredRMSNorm: pre-fold +1.0f once in F32.
            L.attn_norm = load_norm(s + "input_layernorm.weight", true);
            L.attn_post_norm = load_norm(s + "post_attention_layernorm.weight", true);
            L.ffn_norm = load_norm(s + "pre_feedforward_layernorm.weight", true);
            L.ffn_post_norm = load_norm(s + "post_feedforward_layernorm.weight", true);

            // Single-absorption invariant: qk_scale_factor absorbed ONCE into q_norm when absent from HF.
            L.q_norm = f.has(s + "self_attn.q_norm.weight")
                ? load_norm(s + "self_attn.q_norm.weight", false)
                : q_norm_synth;
            L.k_norm = f.has(s + "self_attn.k_norm.weight")
                ? load_norm(s + "self_attn.k_norm.weight", false)
                : k_norm_synth;

            L.q = load_proj(s + "self_attn.q_proj.weight");
            L.k = load_proj(s + "self_attn.k_proj.weight");
            L.v = load_proj(s + "self_attn.v_proj.weight");
            L.gate = load_proj(s + "self_attn.gate_proj.weight");
            L.o = load_proj(s + "self_attn.o_proj.weight");
            L.ffn_gate = load_proj(s + "mlp.gate_proj.weight");
            L.ffn_up = load_proj(s + "mlp.up_proj.weight");
            L.ffn_down = load_proj(s + "mlp.down_proj.weight");
            layers.push_back(std::move(L));
        }

        const char* mode = any_prequant ? (m5_matrix_unit() ? "q4-mlx-nax-bf16" : "q4-affine")
                         : (want_bf16 ? "bf16" : (use_q4 ? "q4-affine" : (use_q8 ? "q8-affine" : "bf16")));
        std::fprintf(stderr, "muse15 MLX: loaded %s (%dL, H=%d, I=%d, %dq/%dkv, HD=%d, V=%d, swa=%d, %s)\n",
                     folder.c_str(), cfg.n_layer, cfg.hidden_size, cfg.intermediate_size,
                     cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.vocab_size, cfg.sliding_window, mode);
    }

    void ensure_cache(MuseLayer& L, int needed_len) {
        const int G = cfg.n_head_kv, HD = cfg.head_dim;
        if (L.is_swa) {
            const int cap = std::min(ctx, cfg.sliding_window) + kSwaScratchTail;
            if (!L.k_cache || L.cache_cap < cap) {
                L.k_cache = mx::zeros({1, G, cap, HD}, mx::bfloat16);
                L.v_cache = mx::zeros({1, G, cap, HD}, mx::bfloat16);
                L.cache_cap = cap;
            }
            return;
        }
        if (!L.k_cache || L.cache_cap < needed_len) {
            const int new_cap = std::max(needed_len, std::max(1024, L.cache_cap * 2));
            const int cap = std::min(new_cap, ctx + kSwaScratchTail);
            auto nk = mx::zeros({1, G, cap, HD}, mx::bfloat16);
            auto nv = mx::zeros({1, G, cap, HD}, mx::bfloat16);
            if (L.k_cache && pos > 0) {
                const int keep = std::min(pos, cap);
                nk = mx::slice_update(nk, mx::slice(*L.k_cache, {0, 0, 0, 0}, {1, G, keep, HD}),
                                      {0, 0, 0, 0}, {1, G, keep, HD});
                nv = mx::slice_update(nv, mx::slice(*L.v_cache, {0, 0, 0, 0}, {1, G, keep, HD}),
                                      {0, 0, 0, 0}, {1, G, keep, HD});
            }
            L.k_cache = std::move(nk);
            L.v_cache = std::move(nv);
            L.cache_cap = cap;
        }
    }

    mx::array attn_layer(MuseLayer& L, const mx::array& h, int n, int pos0, bool verify_rows) {
        const int NH = cfg.n_head, NKV = cfg.n_head_kv, HD = cfg.head_dim;
        const int QD = NH * HD;
        // attn_scale is strictly 1 / sqrt(head_dim); qk_scale_factor is already absorbed into q_norm.
        const float attn_scale = 1.0f / std::sqrt(float(HD));

        auto q_raw = L.q.apply(h);
        auto k_raw = L.k.apply(h);
        auto v_raw = L.v.apply(h);
        auto gate = L.gate.apply(h);

        auto q = muse15_qk_norm_rope(q_raw, L.q_norm, NH, HD, pos0, cfg.rms_norm_eps, cfg.rope_theta_swa, L.is_swa);
        auto k = muse15_qk_norm_rope(k_raw, L.k_norm, NKV, HD, pos0, cfg.rms_norm_eps, cfg.rope_theta_swa, L.is_swa);
        auto v = mx::transpose(mx::reshape(muse15_bf16(v_raw), {1, n, NKV, HD}), {0, 2, 1, 3});

        const int total_end = pos0 + n;
        ensure_cache(L, total_end);

        mx::array ks{0.0f}, vs{0.0f};
        int k_len = 0;
        if (L.is_swa) {
            // Contiguous ring buffer for SWA layers: position p lives in slot p % win.
            const int win = L.cache_cap;
            auto ring_put = [&](int from, int count, int slot) {
                L.k_cache = mx::slice_update(*L.k_cache, mx::slice(k, {0, 0, from, 0}, {1, NKV, from + count, HD}),
                                             {0, 0, slot, 0}, {1, NKV, slot + count, HD});
                L.v_cache = mx::slice_update(*L.v_cache, mx::slice(v, {0, 0, from, 0}, {1, NKV, from + count, HD}),
                                             {0, 0, slot, 0}, {1, NKV, slot + count, HD});
            };
            auto ring_append = [&] {
                const int skip = std::max(0, n - win);  // a chunk longer than the ring leaves only its last `win` rows
                const int slot = (pos0 + skip) % win;
                const int n1 = std::min(n - skip, win - slot);
                ring_put(skip, n1, slot);
                if (skip + n1 < n) ring_put(skip + n1, n - skip - n1, 0);
            };
            const int swa = cfg.sliding_window;
            // Rows [start_pos, start_pos + len) in position order; they must all still be in the ring (len <= win).
            auto slice_ring = [&](int start_pos, int len) -> std::pair<mx::array, mx::array> {
                const int rs = start_pos % win;
                if (rs + len <= win) {
                    return {
                        mx::slice(*L.k_cache, {0, 0, rs, 0}, {1, NKV, rs + len, HD}),
                        mx::slice(*L.v_cache, {0, 0, rs, 0}, {1, NKV, rs + len, HD}),
                    };
                }
                const int p1 = win - rs, p2 = len - p1;
                return {
                    mx::concatenate({mx::slice(*L.k_cache, {0, 0, rs, 0}, {1, NKV, win, HD}),
                                     mx::slice(*L.k_cache, {0, 0, 0, 0}, {1, NKV, p2, HD})}, 2),
                    mx::concatenate({mx::slice(*L.v_cache, {0, 0, rs, 0}, {1, NKV, win, HD}),
                                     mx::slice(*L.v_cache, {0, 0, 0, 0}, {1, NKV, p2, HD})}, 2),
                };
            };
            // Single-row decode and DFlash2 verify rows: batch-invariant decode_attention_bf16 within first window,
            // and exact per-row window past SWA boundary so n=1 and n<=16 verify match bit for bit.
            // Appending first is safe here: up to kSwaScratchTail rows overwrite nothing the first row still sees.
            if (n == 1 || (verify_rows && n <= 16)) {
                ring_append();
                if (total_end <= swa) {
                    auto att = muse15_bf16(decode_attention_bf16(muse15_f32(q), *L.k_cache, *L.v_cache, attn_scale, total_end));
                    att = mx::reshape(mx::transpose(mx::squeeze(att, 0), {1, 0, 2}), {n, QD});
                    return L.o.apply(muse15_sigmoid_gate(att, gate));
                }
                std::vector<mx::array> row_atts;
                row_atts.reserve(size_t(n));
                for (int t = 0; t < n; ++t) {
                    const int end_t = pos0 + t + 1;
                    const int start_t = std::max(0, end_t - swa);
                    const int len_t = end_t - start_t;
                    auto [kt, vt] = slice_ring(start_t, len_t);
                    auto qt = (n == 1) ? q : mx::slice(q, {0, 0, t, 0}, {1, NH, t + 1, HD});
                    row_atts.push_back(muse15_bf16(decode_attention_bf16(muse15_f32(qt), contig_rc(kt), contig_rc(vt), attn_scale, len_t)));
                }
                auto att = (n == 1) ? row_atts[0] : mx::concatenate(row_atts, 2);
                att = mx::reshape(mx::transpose(mx::squeeze(att, 0), {1, 0, 2}), {n, QD});
                return L.o.apply(muse15_sigmoid_gate(att, gate));
            }
            // Prefill chunk: the first row sees the swa - 1 positions before it, and appending more than kSwaScratchTail + 1
            // rows overwrites some of them. So read those positions, attend over them + the chunk's own rows, then append.
            const int prior = std::min(pos0, swa - 1);
            const int kv_start = pos0 - prior;
            k_len = prior + n;
            ks = k;
            vs = v;
            if (prior > 0) {
                auto [kp, vp] = slice_ring(kv_start, prior);
                ks = mx::concatenate({kp, k}, 2);
                vs = mx::concatenate({vp, v}, 2);
            }
            ring_append();
            auto q_pos = mx::reshape(mx::arange(pos0, total_end, mx::int32), {1, 1, n, 1});
            auto k_pos = mx::reshape(mx::arange(kv_start, total_end, mx::int32), {1, 1, 1, k_len});
            auto diff = mx::subtract(q_pos, k_pos);
            auto mask = mx::logical_and(mx::greater_equal(diff, mx::array(0, mx::int32)),
                                        mx::less(diff, mx::array(swa, mx::int32)));
            auto att = mx::fast::scaled_dot_product_attention(q, ks, vs, attn_scale, "array", mask);
            att = mx::reshape(mx::transpose(mx::squeeze(att, 0), {1, 0, 2}), {n, QD});
            return L.o.apply(muse15_sigmoid_gate(att, gate));
        }

        // Global full-attention layer (NoPE): contiguous append slice [0, total_end).
        L.k_cache = mx::slice_update(*L.k_cache, k, {0, 0, pos0, 0}, {1, NKV, total_end, HD});
        L.v_cache = mx::slice_update(*L.v_cache, v, {0, 0, pos0, 0}, {1, NKV, total_end, HD});
        if (n == 1 || (verify_rows && n <= 16)) {
            auto att = muse15_bf16(decode_attention_bf16(muse15_f32(q), *L.k_cache, *L.v_cache, attn_scale, total_end));
            att = mx::reshape(mx::transpose(mx::squeeze(att, 0), {1, 0, 2}), {n, QD});
            return L.o.apply(muse15_sigmoid_gate(att, gate));
        }
        ks = mx::slice(*L.k_cache, {0, 0, 0, 0}, {1, NKV, total_end, HD});
        vs = mx::slice(*L.v_cache, {0, 0, 0, 0}, {1, NKV, total_end, HD});

        mx::array att = mx::fast::scaled_dot_product_attention(
            q, ks, vs, attn_scale, "array",
            mx::reshape(
                mx::greater_equal(
                    mx::reshape(mx::arange(pos0, total_end, mx::int32), {n, 1}),
                    mx::reshape(mx::arange(0, total_end, mx::int32), {1, total_end})),
                {1, 1, n, total_end}));
        att = mx::reshape(mx::transpose(mx::squeeze(att, 0), {1, 0, 2}), {n, QD});
        return L.o.apply(muse15_sigmoid_gate(att, gate));
    }
};

MuseGlimmer15::MuseGlimmer15(const std::string& folder, int context, bool exact, int dense_bits)
    : impl_(std::make_unique<Impl>(folder, context, exact, dense_bits)) {}

MuseGlimmer15::~MuseGlimmer15() = default;

bool MuseGlimmer15::is_muse15_folder(const std::string& path) {
    namespace fs = std::filesystem;
    if (!fs::is_directory(path) || !fs::exists(fs::path(path) / "config.json")) return false;
    try {
        return HfFolder(path).architecture() == "MuseGlimmerForConditionalGeneration";
    } catch (const std::exception&) {
        return false;
    }
}

const Muse15Config& MuseGlimmer15::config() const { return impl_->cfg; }
int MuseGlimmer15::layer_count() const { return impl_->cfg.n_layer; }
int MuseGlimmer15::hidden_size() const { return impl_->cfg.hidden_size; }
int MuseGlimmer15::vocabulary() const { return impl_->cfg.vocab_size; }
int MuseGlimmer15::context() const { return impl_->ctx; }
int MuseGlimmer15::position() const { return impl_->pos; }

void MuseGlimmer15::reset() {
    impl_->pos = 0;
    for (auto& L : impl_->layers) {
        L.k_cache.reset();
        L.v_cache.reset();
        L.cache_cap = 0;
    }
}

void MuseGlimmer15::truncate_kv(int new_len) {
    if (new_len < 0 || new_len > impl_->pos) {
        throw std::invalid_argument("muse15 MLX: invalid truncate_kv target");
    }
    impl_->pos = new_len;
}

mx::array MuseGlimmer15::embed_tokens(const uint32_t* ids, int n) const {
    auto id_arr = mx::array(ids, {n}, mx::uint32);
    return impl_->embed.gather_rows(id_arr);
}

mx::array MuseGlimmer15::embed_device(const mx::array& ids) const {
    return impl_->embed.gather_rows(ids);
}

mx::array MuseGlimmer15::lm_head_matmul(const mx::array& hidden) const {
    return impl_->lm_head.apply(hidden);
}

std::pair<mx::array, std::optional<mx::array>>
MuseGlimmer15::forward(const std::vector<uint32_t>& tokens,
                       bool all_logits,
                       const std::vector<int>& capture_layers) {
    auto& i = *impl_;
    const int n = int(tokens.size());
    if (n <= 0) throw std::invalid_argument("muse15 MLX: empty forward tokens");
    if (i.pos + n > i.ctx) throw std::runtime_error("muse15 MLX: context length exceeded");

    const int pos0 = i.pos;
    auto x = embed_tokens(tokens.data(), n);
    // Muse-Glimmer-1.5 applies scaleless RMSNorm directly to token embeddings (embed_norm).
    x = muse15_scaleless_rms_norm(x, i.cfg.rms_norm_eps);

    std::vector<mx::array> captured;
    captured.reserve(capture_layers.size());
    auto maybe_capture = [&](int layer_idx) {
        for (int cl : capture_layers) {
            if (cl == layer_idx) {
                captured.push_back(x);
            }
        }
    };

    std::vector<mx::array> live;
    for (int l = 0; l < i.cfg.n_layer; ++l) {
        maybe_capture(l);
        auto& L = i.layers[size_t(l)];

        // Pre-attention centered norm -> attention + sigmoid gate + o_proj -> post-attention norm (1e-8) -> residual.
        auto h = muse15_rms_norm(x, L.attn_norm, i.cfg.rms_norm_eps);
        auto attn_out = i.attn_layer(L, h, n, pos0, all_logits);
        auto attn_post = muse15_rms_norm(attn_out, L.attn_post_norm, i.cfg.post_norm_eps);
        x = muse15_add_bf16(x, attn_post);

        // Pre-FFN centered norm -> SwiGLU -> down_proj -> post-FFN norm (1e-8) -> residual.
        h = muse15_rms_norm(x, L.ffn_norm, i.cfg.rms_norm_eps);
        auto fg = L.ffn_gate.apply(h);
        auto fu = L.ffn_up.apply(h);
        auto ffn_out = L.ffn_down.apply(muse15_swiglu(fg, fu));
        auto ffn_post = muse15_rms_norm(ffn_out, L.ffn_post_norm, i.cfg.post_norm_eps);
        x = muse15_add_bf16(x, ffn_post);

        if (L.k_cache) live.push_back(*L.k_cache);
        if (L.v_cache) live.push_back(*L.v_cache);
    }

    auto h_head = all_logits ? x : mx::slice(x, {n - 1, 0}, {n, i.cfg.hidden_size});
    h_head = muse15_rms_norm(h_head, i.final_norm, i.cfg.rms_norm_eps);
    auto raw_logits = i.lm_head.apply(h_head);
    auto logits = muse15_logit_scale_softcap(raw_logits, i.cfg.output_multiplier, i.cfg.final_logit_softcapping);

    std::optional<mx::array> cap_out;
    if (!captured.empty()) {
        cap_out = mx::concatenate(captured, 1);
        live.push_back(*cap_out);
    }
    live.push_back(logits);
    mx::eval(live);
    i.pos = pos0 + n;
    return {logits, cap_out};
}

void MuseGlimmer15::warm_up() {
    reset();
    std::vector<uint32_t> tok = {1u};
    auto [lg, _] = forward(tok, false);
    mx::eval(lg);
    reset();
    mx::synchronize();
}

}  // namespace tqllm::mlx_backend
