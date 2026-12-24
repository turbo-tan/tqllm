#include "qwen4_dflash2.hpp"
#include "contig_rc.hpp"
#include "dflash_block_mask.hpp"
#include "qwen4.hpp"
#include "debug.hpp"
#include "dflash_mlx.hpp"
#include "hf_folder.hpp"
#include "matrix_unit.hpp"
#include "nax_affine.hpp"
#include "safetensors.hpp"
#include <mlx/backend/metal/device.h>
#include <mlx/mlx.h>
#include <mlx/primitives.h>
#include <mlx/stream.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace tqllm::mlx_backend {
namespace mx = mlx::core;

#include "qwen4_dflash2_metal.hpp"

namespace {

mx::array bf16(const mx::array& x) {
    return x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16);
}

mx::array f32(const mx::array& x) {
    return x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
}

struct DfProj {
    mx::array w{0.0f};
    std::optional<mx::array> scales, biases;
    std::optional<NaxAffine> nax;

    mx::array apply(const mx::array& x) const {
        if (nax) return nax_affine_matmul(*nax, x, true, false);
        if (scales) {
            return mx::quantized_matmul(mx::astype(x, scales->dtype()), w, *scales, biases, true, 64, 8, "affine");
        }
        return mx::matmul(mx::astype(x, w.dtype()), mx::swapaxes(w, -1, -2));
    }
};

struct DfLayer {
    mx::array in_norm, post_norm, q_norm, k_norm, attn_base, mlp_base;
    DfProj qkv, kv, o, attn_kernel, mlp_kernel, gate_up, down;
    std::optional<mx::array> k, v;
};

}  // namespace

struct Qwen4DFlash2::Impl {
    Qwen4& target;
    int D = 0, V = 0, H = 0, G = 0, HD = 0, I = 0, L = 0;
    int block = 8, group = 16, rank = 256, window = 2048;
    uint32_t mask_id = 0;
    bool causal = false;  // a block row sees the block only up to itself (config is_causal)
    float eps = 1e-6f, theta = 1e7f;
    std::vector<int> raw_layers, tap_layers;
    std::vector<DfLayer> layers;
    mx::array fc_norm, norm, mask_row, predecessor, successor, zero_id1, zero_un1;
    DfProj fc, selector;
    std::shared_ptr<Q4DfMetalState> metal_st;
    bool metal_ok = false;

    // Host sliding-window ring state (slots 0..block-1 = draft scratch, block..block+window-1 = ring)
    int end = 0, head = 0, filled = 0;
    // Device-pipelined ring state while DraftAhead is active
    std::optional<mx::array> head_dev, filled_dev;
    int fill_settled = 0;
    std::vector<int> unsettled;  // row bounds of the queued injects whose kept count the host has not read yet
    int fill_bound() const { return std::min(window, std::accumulate(unsettled.begin(), unsettled.end(), fill_settled)); }

    Impl(const std::string& folder, Qwen4& tgt)
        : target(tgt),
          V(tgt.vocabulary()),
          fc_norm(mx::array(0.0f)),
          norm(mx::array(0.0f)),
          mask_row(mx::array(0.0f)),
          predecessor(mx::array(0.0f)),
          successor(mx::array(0.0f)),
          zero_id1(mx::zeros({1, 16}, mx::uint32)),
          zero_un1(mx::zeros({1, 16}, mx::float32)) {
        HfFolder f(folder);
        if (f.architecture() != "DFlash2DraftModel")
            throw std::runtime_error("qwen4 MLX DFlash2: not a DFlash2DraftModel folder: " + folder);
        const auto* dc = f.section("dflash_config");
        if (!dc) throw std::runtime_error("qwen4 MLX DFlash2: missing dflash_config");
        auto dn = [&](const char* key) {
            const auto* v = dc->get(key);
            if (!v) throw std::runtime_error(std::string("qwen4 MLX DFlash2: missing dflash_config.") + key);
            return v->num;
        };

        D = int(f.num("hidden_size"));
        H = int(f.num("num_attention_heads"));
        G = int(f.num("num_key_value_heads"));
        HD = int(f.num("head_dim"));
        I = int(f.num("intermediate_size"));
        L = int(f.num("num_hidden_layers"));
        eps = float(f.num("rms_norm_eps"));
        window = int(f.num("sliding_window"));
        causal = dflash_block_causal(f.config());
        block = int(dn("block_size"));
        group = int(dn("conv_group_size"));
        rank = int(dn("selector_rank"));
        mask_id = uint32_t(dn("mask_token_id"));
        if (const auto* rp = f.section("rope_parameters")) {
            if (const auto* th = rp->get("rope_theta")) theta = float(th->num);
        } else if (const auto* rs = f.section("rope_scaling")) {
            if (const auto* th = rs->get("rope_theta")) theta = float(th->num);
        }

        if (D != target.hidden_size() || HD != 128 || int(dn("selector_top_k")) != 16 ||
            int(dn("conv_kernel_size")) != 2 || block != 8 || rank != 256 || group != 16 ||
            window <= 0 || L <= 0 || D % group != 0)
            throw std::runtime_error("qwen4 MLX DFlash2: unsupported drafter dimensions");

        const auto* t = dc->get("target_layer_ids");
        if (!t || t->arr.empty()) throw std::runtime_error("qwen4 MLX DFlash2: missing target_layer_ids");
        int tap_offset = 1;  // target_layer_ids[i] output == next layer's (i+1) attn_mix input
        if (const auto* ov = tqllm::debug_value("dflash_tap_offset")) tap_offset = std::atoi(ov->c_str());
        for (const auto& v : t->arr) {
            const int id = int(v.num);
            raw_layers.push_back(id);
            const int cap = id + tap_offset;
            if (cap < 0 || cap >= target.layer_count())
                throw std::runtime_error("qwen4 MLX DFlash2: capture layer out of range");
            tap_layers.push_back(cap);
        }

        auto get = [&](const std::string& name) {
            const auto& st = f.at(name);
            if (st.dtype != "BF16") throw std::runtime_error("qwen4 MLX DFlash2: " + name + " is not BF16");
            mx::Shape shape;
            for (auto d : st.shape) shape.push_back(int(d));
            const auto bytes = safetensors_read(st);
            mx::array raw(reinterpret_cast<const uint8_t*>(bytes.data()), {int(bytes.size())}, mx::uint8);
            auto value = mx::reshape(mx::view(raw, mx::bfloat16), shape);
            mx::eval(value);
            return value;
        };
        auto vec = [&](const std::string& name, mx::Shape shape = {}) {
            auto v = f32(get(name));
            if (!shape.empty()) v = mx::reshape(v, shape);
            v = tqllm::mlx_backend::contig_rc(v);
            mx::eval(v);
            return v;
        };
        const bool use_q4 = !tqllm::debug_on("df_q8");
        auto proj = [&](const std::vector<std::string>& names, bool quantize_proj, bool allow_q4 = true) {
            std::vector<mx::array> parts;
            parts.reserve(names.size());
            for (const auto& n : names) parts.push_back(get(n));
            auto w = parts.size() == 1 ? parts[0] : mx::concatenate(parts, 0);
            w = tqllm::mlx_backend::contig_rc(w);
            if (quantize_proj && w.shape(1) % 64 == 0) {
                if (allow_q4 && use_q4 && m5_matrix_unit() && w.shape(0) % 128 == 0) {
                    auto q = mx::quantize(w, 64, 4, "affine");
                    auto nx = nax_affine_from_quantized(q[0], q[1], q[2], 64);
                    mx::eval({nx.words, nx.scales, nx.biases});
                    return DfProj{mx::array(0.0f), std::nullopt, std::nullopt, std::move(nx)};
                }
                auto q = mx::quantize(w, 64, 8, "affine");
                mx::eval(q);
                return DfProj{std::move(q[0]), std::move(q[1]), std::move(q[2]), std::nullopt};
            }
            mx::eval(w);
            return DfProj{std::move(w), std::nullopt, std::nullopt, std::nullopt};
        };

        for (int l = 0; l < L; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            layers.push_back(DfLayer{
                vec(p + "input_layernorm.weight"),
                vec(p + "post_attention_layernorm.weight"),
                vec(p + "self_attn.q_norm.weight"),
                vec(p + "self_attn.k_norm.weight"),
                vec(p + "attention_conv.base_kernel", {4 * D}),
                vec(p + "mlp_conv.base_kernel", {4 * D}),
                proj({p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"}, true),
                proj({p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"}, true),
                proj({p + "self_attn.o_proj.weight"}, true),
                proj({p + "attention_conv.kernel_projection.weight"}, false),
                proj({p + "mlp_conv.kernel_projection.weight"}, false),
                proj({p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"}, true),
                proj({p + "mlp.down_proj.weight"}, true),
                std::nullopt,
                std::nullopt,
            });
        }
        fc = proj({"fc.weight"}, true);
        fc_norm = vec("hidden_norm.weight");
        norm = vec("norm.weight");
        selector = proj({"candidate_selector.hidden_projection.weight"}, true, false);
        predecessor = get("candidate_selector.predecessor_codebook");
        successor = get("candidate_selector.successor_codebook");
        if (predecessor.shape(1) != rank || predecessor.shape(0) < V || successor.shape() != predecessor.shape())
            throw std::runtime_error("qwen4 MLX DFlash2: selector codebook shape mismatch");

        const uint32_t mid[1] = {mask_id};
        mask_row = tqllm::mlx_backend::contig_rc(bf16(target.embed_tokens(mid)));
        mx::eval({mask_row, zero_id1, zero_un1});

        auto ok_nax = [](const DfProj& p) {
            return p.nax && !p.nax->q6 && !p.nax->tq4 && !p.nax->mxfp4 && p.nax->bits == 4 &&
                   p.nax->group == 64 && p.nax->rows % 32 == 0 && p.nax->columns % 64 == 0;
        };
        metal_ok = m5_matrix_unit() && ok_nax(fc) && D == 2048 && HD == 128 && block == 8 && group == 16;
        for (const auto& Y : layers) {
            metal_ok = metal_ok && ok_nax(Y.kv) && ok_nax(Y.qkv) && ok_nax(Y.o) &&
                       ok_nax(Y.gate_up) && ok_nax(Y.down) &&
                       !Y.attn_kernel.scales && !Y.attn_kernel.nax && Y.attn_kernel.w.dtype() == mx::bfloat16 &&
                       !Y.mlp_kernel.scales && !Y.mlp_kernel.nax && Y.mlp_kernel.w.dtype() == mx::bfloat16;
        }
        if (metal_ok) {
            metal_st = std::make_shared<Q4DfMetalState>();
            metal_st->init(D, H, G, I, block, group);
        }

        std::fprintf(stderr, "qwen4 MLX: DFlash2 loaded from %s (%d layers, tap_offset=%d, %s, %s block%s)\n",
                     folder.c_str(), L, tap_offset, use_q4 && m5_matrix_unit() ? "q4-nax" : "q8",
                     causal ? "causal" : "open", metal_ok ? ", metal-fused" : "");
    }

    mx::array rms(const mx::array& x, const mx::array& w) const {
        return mx::fast::rms_norm(f32(x), w, eps);
    }

    void alloc_cache(DfLayer& c) const {
        if (!c.k) {
            // Slots [0, block) = draft scratch; [block, block + window) = ring; block + window = sink.
            const int cap = block + window + 1;
            c.k = mx::zeros({1, G, cap, HD}, mx::bfloat16);
            c.v = mx::zeros({1, G, cap, HD}, mx::bfloat16);
            mx::eval({*c.k, *c.v});
        }
    }

    void to_device() {
        if (head_dev) return;
        head_dev = mx::array(head, mx::int32);
        filled_dev = mx::array(filled, mx::int32);
        fill_settled = filled;
        unsettled.clear();
    }

    Q4DfArgs make_df_args(int m, int bound) const {
        Q4DfArgs a{};
        a.M = m; a.D = D; a.H = H; a.G = G; a.HD = HD; a.I = I;
        a.BLOCK = block; a.WINDOW = window; a.CAP = block + window + 1;
        a.GROUP = group; a.CAUSAL = int(causal); a.BOUND = bound;
        a.eps = eps; a.theta = theta; a.attn_scale = 1.0f / std::sqrt(float(HD));
        return a;
    }

    std::vector<Q4DfLayerRefs> layer_refs() const {
        std::vector<Q4DfLayerRefs> r;
        r.reserve(layers.size());
        for (const auto& Y : layers) {
            r.push_back(Q4DfLayerRefs{
                &*Y.kv.nax, &*Y.qkv.nax, &*Y.o.nax, &*Y.gate_up.nax, &*Y.down.nax,
                &Y.in_norm, &Y.post_norm, &Y.q_norm, &Y.k_norm,
                &Y.attn_base, &Y.mlp_base, &Y.attn_kernel.w, &Y.mlp_kernel.w});
        }
        return r;
    }

    struct BackboneOut {
        mx::array hid{0.0f};
        std::optional<mx::array> ids_tail, unary_tail;
    };

    BackboneOut run_backbone_device(const mx::array& anchor, const mx::array& pos, int bound,
                                    const std::optional<mx::array>& filled_slots, int fuse_dmax = 0) {
        const int n = block, qn = H * HD;
        if (metal_ok) {
            auto x0 = tqllm::mlx_backend::contig_rc(bf16(target.embed_device(mx::reshape(anchor, {1}))));
            auto pos1 = tqllm::mlx_backend::contig_rc(mx::reshape(mx::astype(pos, mx::int32), {1}));
            auto fl_src = filled_slots ? *filled_slots : (filled_dev ? *filled_dev : mx::array(bound, mx::int32));
            auto fl1 = tqllm::mlx_backend::contig_rc(mx::reshape(mx::astype(fl_src, mx::int32), {1}));
            std::vector<mx::array> inputs;
            inputs.reserve(3 + 2 * layers.size());
            inputs.push_back(std::move(x0));
            inputs.push_back(std::move(pos1));
            inputs.push_back(std::move(fl1));
            for (auto& Y : layers) {
                alloc_cache(Y);
                inputs.push_back(*Y.k);
                inputs.push_back(*Y.v);
            }
            const NaxAffine* hn = target.draft_lm_head_nax();
            const int hv = target.has_draft_vocab() ? target.draft_vocab_size() : V;
            const bool fuse_head = fuse_dmax >= 1 && fuse_dmax <= 7 && hn && !hn->q6 && !hn->tq4 && hn->bits == 4 &&
                                   hn->columns == D && hv >= 16 && hv <= hn->rows && hn->group % 16 == 0 &&
                                   hn->columns % hn->group == 0;
            std::vector<mx::Shape> oshapes{{n, D}};
            std::vector<mx::Dtype> odtypes{mx::bfloat16};
            if (fuse_head) {
                const int groups = (((hv + 31) / 32) + 3) / 4;
                metal_st->ensure_head_scratch(groups);
                oshapes.push_back({fuse_dmax, 16}); odtypes.push_back(mx::uint32);
                oshapes.push_back({fuse_dmax, 16}); odtypes.push_back(mx::float32);
            }
            auto stream = mx::default_stream(mx::Device::gpu);
            auto prim = std::make_shared<Q4DfBackbonePrimitive>(
                stream, metal_st, make_df_args(n, bound), &mask_row, &norm, layer_refs(),
                fuse_head ? hn : nullptr, fuse_head ? hv : 0, fuse_head ? fuse_dmax : 0);
            auto outs = mx::array::make_arrays(std::move(oshapes), std::move(odtypes), std::move(prim), std::move(inputs));
            if (fuse_head) return {std::move(outs[0]), std::move(outs[1]), std::move(outs[2])};
            return {std::move(outs[0]), std::nullopt, std::nullopt};
        }
        const auto mask = dflash_block_mask(n, bound, causal, filled_slots);
        auto x0 = bf16(target.embed_device(mx::reshape(anchor, {1})));
        auto x = bf16(mx::concatenate({x0, mx::broadcast_to(mask_row, {n - 1, D})}, 0));
        const int span = n + bound;
        const float scale = 1.0f / std::sqrt(float(HD));
        for (auto& Y : layers) {
            alloc_cache(Y);
            auto normed = bf16(rms(x, Y.in_norm));
            auto kernel = Y.attn_kernel.apply(normed);
            auto input = dflash_conv(normed, kernel, Y.attn_base, group, 0);
            auto qkv = Y.qkv.apply(input);
            auto [q, k, v] = dflash_qkv_heads(qkv, Y.q_norm, Y.k_norm, H, G, pos, eps, theta);
            auto ks = bound > 0
                ? mx::slice(mx::slice_update(*Y.k, k, {0, 0, 0, 0}, {1, G, n, HD}), {0, 0, 0, 0}, {1, G, span, HD})
                : k;
            auto vs = bound > 0
                ? mx::slice(mx::slice_update(*Y.v, v, {0, 0, 0, 0}, {1, G, n, HD}), {0, 0, 0, 0}, {1, G, span, HD})
                : v;
            auto att = mask ? mx::fast::scaled_dot_product_attention(q, ks, vs, scale, "array", *mask)
                            : mx::fast::scaled_dot_product_attention(q, ks, vs, scale);
            att = mx::reshape(mx::transpose(mx::squeeze(att, 0), {1, 0, 2}), {n, qn});
            x = dflash_conv(Y.o.apply(att), kernel, Y.attn_base, group, 1, x);
            normed = bf16(rms(x, Y.post_norm));
            kernel = Y.mlp_kernel.apply(normed);
            input = dflash_conv(normed, kernel, Y.mlp_base, group, 0);
            auto act = dflash_swiglu(Y.gate_up.apply(input), I);
            x = dflash_conv(Y.down.apply(act), kernel, Y.mlp_base, group, 1, x);
        }
        return {bf16(rms(x, norm)), std::nullopt, std::nullopt};
    }

    mx::array select_from_hidden(const BackboneOut& bo, const mx::array& anchor, int count) const {
        auto hid_tail = mx::slice(bo.hid, {1, 0}, {block, D});
        const bool has_dv = target.has_draft_vocab();
        const auto* dv = target.draft_vocab_ids();
        mx::array ids_tail(0.0f), unary_tail(0.0f);
        if (bo.ids_tail && bo.unary_tail) {
            ids_tail = *bo.ids_tail;
            unary_tail = *bo.unary_tail;
        } else {
            auto logits_tail = has_dv ? target.draft_lm_head_matmul(hid_tail) : target.lm_head_matmul(hid_tail);
            auto top = dflash_top16(logits_tail, has_dv ? target.draft_vocab_size() : V);
            ids_tail = std::move(top.first);
            unary_tail = std::move(top.second);
        }
        if (dv) ids_tail = mx::take(*dv, ids_tail, 0);
        auto ids = mx::concatenate({zero_id1, ids_tail}, 0);
        auto unary = mx::concatenate({zero_un1, unary_tail}, 0);
        auto gate = f32(selector.apply(bo.hid));
        auto succ = f32(mx::take(successor, ids, 0));
        auto anchor_id = mx::reshape(mx::astype(anchor, mx::uint32), {});
        return dflash_select(ids, unary, gate, succ, predecessor, anchor_id, count);
    }

    std::array<mx::array, 3> select_tree_from_hidden(const BackboneOut& bo, const mx::array& anchor,
                                                     int nodes, int children, float tau) const {
        const int d_max = std::min(block - 1, std::min(7, std::max(1, nodes - 1)));
        auto hid_tail = mx::slice(bo.hid, {1, 0}, {1 + d_max, D});
        const bool has_dv = target.has_draft_vocab();
        const auto* dv = target.draft_vocab_ids();
        mx::array ids_tail(0.0f), unary_tail(0.0f);
        if (bo.ids_tail && bo.unary_tail) {
            ids_tail = *bo.ids_tail;
            unary_tail = *bo.unary_tail;
        } else {
            auto logits_tail = has_dv ? target.draft_lm_head_matmul(hid_tail) : target.lm_head_matmul(hid_tail);
            auto top = dflash_top16(logits_tail, has_dv ? target.draft_vocab_size() : V);
            ids_tail = std::move(top.first);
            unary_tail = std::move(top.second);
        }
        if (dv) ids_tail = mx::take(*dv, ids_tail, 0);
        auto gate_tail = selector.apply(hid_tail);
        auto anchor_id = mx::reshape(mx::astype(anchor, mx::uint32), {});
        mx::array path_lp(0.0f);
        auto tr = dflash_select_tree_fast(ids_tail, unary_tail, gate_tail, successor, predecessor,
                                          anchor_id, nodes, children, tau, 1.0f, &path_lp);
        return {tr[0], tr[1], path_lp};
    }
};

Qwen4DFlash2::Qwen4DFlash2(const std::string& folder, Qwen4& target)
    : impl_(std::make_unique<Impl>(folder, target)) {}
Qwen4DFlash2::~Qwen4DFlash2() = default;

bool Qwen4DFlash2::is_drafter_folder(const std::string& path) {
    namespace fs = std::filesystem;
    if (!fs::is_directory(path) || !fs::exists(fs::path(path) / "config.json") ||
        !fs::exists(fs::path(path) / "model.safetensors"))
        return false;
    try {
        return HfFolder(path).architecture() == "DFlash2DraftModel";
    } catch (const std::exception&) {
        return false;
    }
}

const std::vector<int>& Qwen4DFlash2::feature_layers() const { return impl_->tap_layers; }
int Qwen4DFlash2::block_size() const { return impl_->block; }
int Qwen4DFlash2::window() const { return impl_->window; }
uint32_t Qwen4DFlash2::mask_token_id() const { return impl_->mask_id; }

void Qwen4DFlash2::reset() {
    impl_->end = impl_->head = impl_->filled = 0;
    impl_->head_dev.reset();
    impl_->filled_dev.reset();
    impl_->fill_settled = 0;
    impl_->unsettled.clear();
    for (auto& Y : impl_->layers) {
        Y.k.reset();
        Y.v.reset();
    }
}

void Qwen4DFlash2::skip(int count, int position) {
    auto& i = *impl_;
    if (i.head_dev) throw std::logic_error("qwen4 MLX DFlash2: skip after device inject");
    if (position != i.end || count < 0) throw std::invalid_argument("qwen4 MLX DFlash2: invalid skip");
    // the ring slot of a position is position % window, so equal prompts leave equal rings however their chunks were
    // injected; skipped rows leave a gap, and what lies before it is no longer the newest rows
    i.end += count;
    i.head = i.end % i.window;
    if (count > 0) i.filled = 0;
}

Qwen4DFlash2::Kept Qwen4DFlash2::keep() const {
    const auto& i = *impl_;
    if (i.head_dev) throw std::logic_error("qwen4 MLX DFlash2: keep during device decode");
    Kept kept{i.end, i.filled, {}};
    for (const auto& Y : i.layers)
        if (Y.k) { kept.rows.push_back(q4df_deep_copy_ring(*Y.k)); kept.rows.push_back(q4df_deep_copy_ring(*Y.v)); }
    if (!kept.rows.empty()) mx::eval(kept.rows);
    return kept;
}

void Qwen4DFlash2::restore(const Kept& kept) {
    auto& i = *impl_;
    reset();
    i.end = kept.end;
    i.filled = kept.filled;
    i.head = i.end % i.window;
    std::vector<mx::array> live;
    for (size_t l = 0; l < i.layers.size() && 2 * l + 1 < kept.rows.size(); ++l) {
        i.layers[l].k = q4df_deep_copy_ring(kept.rows[2 * l]);
        i.layers[l].v = q4df_deep_copy_ring(kept.rows[2 * l + 1]);
        live.push_back(*i.layers[l].k);
        live.push_back(*i.layers[l].v);
    }
    if (!live.empty()) mx::eval(live);
}

void Qwen4DFlash2::inject(const mx::array& features, int position) {
    auto& i = *impl_;
    if (i.head_dev) throw std::logic_error("qwen4 MLX DFlash2: host inject after device inject");
    const int n = features.shape(0), feat_w = int(i.tap_layers.size()) * i.D;
    if (position != i.end || features.ndim() != 2 || features.shape(1) != feat_w || n < 1)
        throw std::invalid_argument("qwen4 MLX DFlash2: invalid feature inject");

    mx::array sub = features;
    int pos0 = position;
    int m = n;
    if (m > i.window) {
        const int drop = m - i.window;
        sub = mx::slice(features, {drop, 0}, {m, feat_w});
        pos0 += drop;
        m = i.window;
    }
    i.head = pos0 % i.window;
    auto encoded = bf16(i.rms(i.fc.apply(bf16(sub)), i.fc_norm));
    std::vector<mx::array> live;
    for (auto& Y : i.layers) {
        i.alloc_cache(Y);
        auto kv = Y.kv.apply(encoded);
        auto [k, v] = dflash_kv_heads(kv, Y.k_norm, i.G, pos0, i.eps, i.theta);
        const int n1 = std::min(m, i.window - i.head);
        Y.k = mx::slice_update(*Y.k, mx::slice(k, {0, 0, 0, 0}, {1, i.G, n1, i.HD}),
                               {0, 0, i.block + i.head, 0}, {1, i.G, i.block + i.head + n1, i.HD});
        Y.v = mx::slice_update(*Y.v, mx::slice(v, {0, 0, 0, 0}, {1, i.G, n1, i.HD}),
                               {0, 0, i.block + i.head, 0}, {1, i.G, i.block + i.head + n1, i.HD});
        if (n1 < m) {
            const int n2 = m - n1;
            Y.k = mx::slice_update(*Y.k, mx::slice(k, {0, 0, n1, 0}, {1, i.G, m, i.HD}),
                                   {0, 0, i.block, 0}, {1, i.G, i.block + n2, i.HD});
            Y.v = mx::slice_update(*Y.v, mx::slice(v, {0, 0, n1, 0}, {1, i.G, m, i.HD}),
                                   {0, 0, i.block, 0}, {1, i.G, i.block + n2, i.HD});
        }
        live.push_back(*Y.k);
        live.push_back(*Y.v);
    }
    mx::eval(live);
    i.head = (i.head + m) % i.window;
    i.filled = std::min(i.window, i.filled + m);
    i.end = position + n;
}

mx::array Qwen4DFlash2::draft(uint32_t anchor, int position, int count) {
    auto& i = *impl_;
    if (i.head_dev) throw std::logic_error("qwen4 MLX DFlash2: host draft after device inject");
    if (position != i.end || count < 1 || count >= i.block || anchor >= uint32_t(i.V))
        throw std::invalid_argument("qwen4 MLX DFlash2: invalid host draft");
    auto anchor_arr = mx::array(anchor, mx::uint32);
    auto pos_arr = mx::array(position, mx::int32);
    auto bo = i.run_backbone_device(anchor_arr, pos_arr, i.filled, std::nullopt, i.block - 1);
    return i.select_from_hidden(bo, anchor_arr, count);
}

void Qwen4DFlash2::inject_device(const mx::array& features, const mx::array& count, const mx::array& position) {
    auto& i = *impl_;
    const int rows = features.shape(0), feat_w = int(i.tap_layers.size()) * i.D;
    if (features.ndim() != 2 || features.shape(1) != feat_w || rows < 1 || rows > i.window ||
        count.ndim() != 0 || count.dtype() != mx::int32 ||
        position.ndim() != 0 || position.dtype() != mx::int32)
        throw std::invalid_argument("qwen4 MLX DFlash2: invalid device inject");
    i.to_device();
    if (i.metal_ok && rows <= 16) {
        std::vector<mx::array> inputs;
        inputs.reserve(5 + 2 * i.layers.size());
        inputs.push_back(tqllm::mlx_backend::contig_rc(bf16(features)));
        inputs.push_back(tqllm::mlx_backend::contig_rc(mx::reshape(mx::astype(count, mx::int32), {1})));
        inputs.push_back(tqllm::mlx_backend::contig_rc(mx::reshape(mx::astype(position, mx::int32), {1})));
        inputs.push_back(tqllm::mlx_backend::contig_rc(mx::reshape(mx::astype(*i.head_dev, mx::int32), {1})));
        inputs.push_back(tqllm::mlx_backend::contig_rc(mx::reshape(mx::astype(*i.filled_dev, mx::int32), {1})));
        for (auto& Y : i.layers) {
            i.alloc_cache(Y);
            inputs.push_back(*Y.k);
            inputs.push_back(*Y.v);
        }
        auto stream = mx::default_stream(mx::Device::gpu);
        auto prim = std::make_shared<Q4DfInjectPrimitive>(
            stream, i.metal_st, i.make_df_args(rows, i.fill_bound()), &*i.fc.nax, &i.fc_norm, i.layer_refs());
        auto outs = mx::array::make_arrays({{}, {}}, {mx::int32, mx::int32}, std::move(prim), std::move(inputs));
        i.head_dev = std::move(outs[0]);
        i.filled_dev = std::move(outs[1]);
        i.unsettled.push_back(rows);
        return;
    }
    auto encoded = bf16(i.rms(i.fc.apply(bf16(features)), i.fc_norm));
    auto live = mx::minimum(mx::maximum(count, mx::array(0, mx::int32)), mx::array(rows, mx::int32));
    auto j = mx::arange(rows, mx::int32);
    auto slot = mx::where(
        mx::less(j, live),
        mx::add(mx::array(i.block, mx::int32),
                mx::remainder(mx::add(*i.head_dev, j), mx::array(i.window, mx::int32))),
        mx::array(i.block + i.window, mx::int32));
    auto index = mx::broadcast_to(mx::reshape(slot, {1, 1, rows, 1}), {1, i.G, rows, i.HD});
    for (auto& Y : i.layers) {
        i.alloc_cache(Y);
        auto kv = Y.kv.apply(encoded);
        auto [k, v] = dflash_kv_heads(kv, Y.k_norm, i.G, position, i.eps, i.theta);
        Y.k = mx::put_along_axis(*Y.k, index, k, 2);
        Y.v = mx::put_along_axis(*Y.v, index, v, 2);
    }
    i.head_dev = mx::remainder(mx::add(*i.head_dev, live), mx::array(i.window, mx::int32));
    i.filled_dev = mx::minimum(mx::add(*i.filled_dev, live), mx::array(i.window, mx::int32));
    i.unsettled.push_back(rows);
}

void Qwen4DFlash2::settle_device_inject(int rows) {
    auto& i = *impl_;
    if (i.unsettled.empty()) throw std::logic_error("qwen4 MLX DFlash2: settle without unsettled inject");
    i.unsettled.erase(i.unsettled.begin());
    i.fill_settled = std::min(i.window, i.fill_settled + rows);
}

void Qwen4DFlash2::settle_to_host(int position) {
    auto& i = *impl_;
    if (i.head_dev) {
        if (!i.unsettled.empty()) throw std::logic_error("qwen4 MLX DFlash2: unsettled inject on settle_to_host");
        mx::eval({*i.head_dev, *i.filled_dev});
        i.head = i.head_dev->item<int32_t>();
        i.filled = i.filled_dev->item<int32_t>();
        i.head_dev.reset();
        i.filled_dev.reset();
        i.fill_settled = 0;
    }
    i.end = position;
}

mx::array Qwen4DFlash2::draft_device_at(const mx::array& anchor, const mx::array& position, int count) {
    auto& i = *impl_;
    if (count < 1 || count >= i.block || anchor.ndim() != 0 || anchor.dtype() != mx::uint32 ||
        position.ndim() != 0 || position.dtype() != mx::int32)
        throw std::invalid_argument("qwen4 MLX DFlash2: invalid device draft request");
    i.to_device();
    const int bound = i.fill_bound();
    const auto filled = bound > i.fill_settled ? i.filled_dev : std::nullopt;  // slots a queued inject may leave empty
    auto bo = i.run_backbone_device(anchor, position, bound, filled, i.block - 1);
    return i.select_from_hidden(bo, anchor, count);
}

std::array<mx::array, 3> Qwen4DFlash2::draft_tree_device_at(const mx::array& anchor, const mx::array& position,
                                                             int nodes, int children, float tau) {
    auto& i = *impl_;
    if (nodes < 2 || nodes > 16 || children < 1 || children > 16 || anchor.ndim() != 0 ||
        anchor.dtype() != mx::uint32 || position.ndim() != 0 || position.dtype() != mx::int32)
        throw std::invalid_argument("qwen4 MLX DFlash2: invalid device tree draft request");
    i.to_device();
    const int bound = i.fill_bound();
    const auto filled = bound > i.fill_settled ? i.filled_dev : std::nullopt;  // slots a queued inject may leave empty
    const int d_max = std::min(i.block - 1, std::min(7, std::max(1, nodes - 1)));
    auto bo = i.run_backbone_device(anchor, position, bound, filled, d_max);
    return i.select_tree_from_hidden(bo, anchor, nodes, children, tau);
}

void Qwen4DFlash2::warm_up() {
    auto& i = *impl_;
    reset();
    auto fake = mx::zeros({i.block, int(i.tap_layers.size()) * i.D}, mx::bfloat16);
    inject(mx::slice(fake, {0, 0}, {1, fake.shape(1)}), 0);
    auto d = draft(1, 1, i.block - 1);
    mx::eval(d);
    auto anchor = mx::array(1u, mx::uint32);
    auto pos = mx::array(1, mx::int32);
    auto cnt = mx::array(2, mx::int32);
    inject_device(fake, cnt, pos);
    auto dd = draft_device_at(anchor, mx::array(3, mx::int32), i.block - 1);
    mx::eval(dd);
    auto tree = draft_tree_device_at(anchor, mx::array(3, mx::int32), 16, 3, 1.12f);  // default tree shape
    mx::eval({tree[0], tree[1], tree[2]});
    settle_device_inject(i.block);
    settle_to_host(3);
    reset();
    mx::synchronize();
}

Q4TreeWalkOut q4_tree_walk_gather(const mx::array& choices,
                                  const mx::array& features,
                                  const mx::array& position,
                                  const std::vector<uint32_t>& ids,
                                  const std::vector<int32_t>& parents,
                                  int out_rows) {
    return q4_tree_walk_gather_impl(choices, features, position, ids, parents, out_rows);
}

}  // namespace tqllm::mlx_backend
