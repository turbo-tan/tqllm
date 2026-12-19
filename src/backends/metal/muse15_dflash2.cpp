#include "muse15_dflash2.hpp"
#include "muse15_mlx.hpp"
#include "contig_rc.hpp"
#include "debug.hpp"
#include "dflash_mlx.hpp"
#include "hf/hf_folder.hpp"
#include "matrix_unit.hpp"
#include "qmv_rows.hpp"
#include "safetensors.hpp"
#include <mlx/mlx.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm::mlx_backend {
namespace mx = mlx::core;

namespace {

mx::array bf16(const mx::array& x) {
    return x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16);
}

mx::array f32(const mx::array& x) {
    return x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
}

// BF16 backbone projection (4-bit or 8-bit MLX affine g64 in BF16, matching target's BF16 dynamic range).
struct DfProj {
    mx::array w{0.0f};
    std::optional<mx::array> scales, biases;
    int bits = 8;

    mx::array apply(const mx::array& x) const {
        if (scales) {
            return bf16(quantized_matmul_rows(bf16(x), w, *scales, biases, 64, bits, "affine"));
        }
        return bf16(mx::matmul(mx::astype(x, w.dtype()), mx::swapaxes(w, -1, -2)));
    }
};

struct DfLayer {
    mx::array in_norm{0.0f}, post_norm{0.0f}, q_norm{0.0f}, k_norm{0.0f};
    mx::array attn_base{0.0f}, mlp_base{0.0f};
    DfProj qkv, kv, o, attn_kernel, mlp_kernel, gate_up, down;
    std::optional<mx::array> k, v;
};

}  // namespace

struct Muse15DFlash2::Impl {
    MuseGlimmer15& target;
    int D = 0, V = 0, H = 0, G = 0, HD = 0, I = 0, L = 0;
    int block = 16, group = 16, rank = 256, window = 2048;
    uint32_t mask_id = 201818;
    float eps = 1e-5f, theta = 500000.0f;
    std::vector<int> raw_layers, tap_layers;
    std::vector<DfLayer> layers;
    mx::array fc_norm{0.0f}, norm{0.0f}, mask_row{0.0f};
    mx::array predecessor{0.0f}, successor{0.0f};
    mx::array zero_id1{0.0f}, zero_un1{0.0f};
    DfProj fc, selector;

    // Contiguous scratch-ring KV state:
    // slots [0, block) = draft scratch; [block, block + window) = ring; block + window = sink.
    int end = 0, head = 0, filled = 0;

    Impl(const std::string& folder, MuseGlimmer15& tgt)
        : target(tgt),
          V(tgt.vocabulary()),
          zero_id1(mx::zeros({1, 16}, mx::uint32)),
          zero_un1(mx::zeros({1, 16}, mx::float32)) {
        HfFolder f(folder);
        if (f.architecture() != "DFlash2DraftModel") {
            throw std::runtime_error("muse15 MLX DFlash2: not a DFlash2DraftModel folder: " + folder);
        }
        const auto* dc = f.section("dflash_config");
        if (!dc) throw std::runtime_error("muse15 MLX DFlash2: missing dflash_config");
        auto dn = [&](const char* key) {
            const auto* v = dc->get(key);
            if (!v) throw std::runtime_error(std::string("muse15 MLX DFlash2: missing dflash_config.") + key);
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
        block = int(dn("block_size"));
        group = int(dn("conv_group_size"));
        rank = int(dn("selector_rank"));
        mask_id = uint32_t(dn("mask_token_id"));
        if (const auto* rp = f.section("rope_parameters")) {
            if (const auto* th = rp->get("rope_theta")) theta = float(th->num);
        } else if (const auto* rs = f.section("rope_scaling")) {
            if (const auto* th = rs->get("rope_theta")) theta = float(th->num);
        }

        // Generalized beyond block == 8 to support Muse-Glimmer-1.5-30B-assistant (block == 16).
        if (D != target.hidden_size() || HD != 128 || int(dn("selector_top_k")) != 16 ||
            int(dn("conv_kernel_size")) != 2 || (block != 8 && block != 16) ||
            rank != 256 || group != 16 || window <= 0 || L <= 0 || D % group != 0) {
            throw std::runtime_error("muse15 MLX DFlash2: unsupported drafter dimensions (expected block 8 or 16)");
        }

        const auto* t = dc->get("target_layer_ids");
        if (!t || t->arr.empty()) throw std::runtime_error("muse15 MLX DFlash2: missing target_layer_ids");
        int tap_offset = 1;  // target_layer_ids[i] output == next layer's (i+1) input residual
        if (const auto* ov = tqllm::debug_value("dflash_tap_offset")) tap_offset = std::atoi(ov->c_str());
        for (const auto& v : t->arr) {
            const int id = int(v.num);
            raw_layers.push_back(id);
            const int cap = id + tap_offset;
            if (cap < 0 || cap >= target.layer_count()) {
                throw std::runtime_error("muse15 MLX DFlash2: capture layer out of range");
            }
            tap_layers.push_back(cap);
        }

        auto get = [&](const std::string& name) {
            const auto& st = f.at(name);
            if (st.dtype != "BF16") throw std::runtime_error("muse15 MLX DFlash2: " + name + " is not BF16");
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
            v = contig_rc(v);
            mx::eval(v);
            return v;
        };
        const bool use_q4 = !tqllm::debug_on("df_q8");
        auto proj = [&](const std::vector<std::string>& names, bool quantize_proj, bool allow_q4 = true) {
            std::vector<mx::array> parts;
            parts.reserve(names.size());
            for (const auto& n : names) parts.push_back(get(n));
            auto w = parts.size() == 1 ? parts[0] : mx::concatenate(parts, 0);
            w = contig_rc(w);
            if (quantize_proj && w.shape(1) % 64 == 0) {
                const int qb = (allow_q4 && use_q4) ? 4 : 8;
                auto q = mx::quantize(w, 64, qb, "affine");
                mx::eval(q);
                return DfProj{std::move(q[0]), std::move(q[1]), std::move(q[2]), qb};
            }
            mx::eval(w);
            return DfProj{std::move(w), std::nullopt, std::nullopt, 0};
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
        // Q8_0 g64 selector (matches feat/mac-beat-splash-35).
        selector = proj({"candidate_selector.hidden_projection.weight"}, true, false);
        predecessor = get("candidate_selector.predecessor_codebook");
        successor = get("candidate_selector.successor_codebook");
        if (predecessor.shape(1) != rank || predecessor.shape(0) < V || successor.shape() != predecessor.shape()) {
            throw std::runtime_error("muse15 MLX DFlash2: selector codebook shape mismatch");
        }

        const uint32_t mid[1] = {mask_id};
        mask_row = bf16(target.embed_tokens(mid, 1));
        mx::eval({mask_row, zero_id1, zero_un1});

        std::fprintf(stderr, "muse15 MLX: DFlash2 loaded from %s (%dL, block=%d, window=%d, mask=%u, tap_offset=%d, %s)\n",
                     folder.c_str(), L, block, window, mask_id, tap_offset,
                     use_q4 ? (m5_matrix_unit() ? "q4-mlx-nax-bf16" : "q4-affine") : "q8-affine");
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
        }
    }

    mx::array run_backbone(const mx::array& anchor, const mx::array& pos, int bound) {
        const int n = block, qn = H * HD;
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
            auto att = mx::fast::scaled_dot_product_attention(q, ks, vs, scale);
            att = mx::reshape(mx::transpose(mx::squeeze(att, 0), {1, 0, 2}), {n, qn});
            x = dflash_conv(Y.o.apply(att), kernel, Y.attn_base, group, 1, x);
            normed = bf16(rms(x, Y.post_norm));
            kernel = Y.mlp_kernel.apply(normed);
            input = dflash_conv(normed, kernel, Y.mlp_base, group, 0);
            auto act = dflash_swiglu(Y.gate_up.apply(input), I);
            x = dflash_conv(Y.down.apply(act), kernel, Y.mlp_base, group, 1, x);
        }
        return bf16(rms(x, norm));
    }

    mx::array select_from_hidden(const mx::array& hid, const mx::array& anchor, int count) const {
        auto hid_tail = mx::slice(hid, {1, 0}, {block, D});
        auto logits_tail = target.lm_head_matmul(hid_tail);
        auto [ids_tail, unary_tail] = dflash_top16(logits_tail, V);
        auto ids = mx::concatenate({zero_id1, ids_tail}, 0);
        auto unary = mx::concatenate({zero_un1, unary_tail}, 0);
        auto gate = f32(selector.apply(hid));
        auto succ = f32(mx::take(successor, ids, 0));
        auto anchor_id = mx::reshape(mx::astype(anchor, mx::uint32), {});
        return dflash_select(ids, unary, gate, succ, predecessor, anchor_id, count);
    }
};

Muse15DFlash2::Muse15DFlash2(const std::string& folder, MuseGlimmer15& target)
    : impl_(std::make_unique<Impl>(folder, target)) {}

Muse15DFlash2::~Muse15DFlash2() = default;

bool Muse15DFlash2::is_drafter_folder(const std::string& path) {
    namespace fs = std::filesystem;
    if (!fs::is_directory(path) || !fs::exists(fs::path(path) / "config.json") ||
        !fs::exists(fs::path(path) / "model.safetensors")) {
        return false;
    }
    try {
        return HfFolder(path).architecture() == "DFlash2DraftModel";
    } catch (const std::exception&) {
        return false;
    }
}

const std::vector<int>& Muse15DFlash2::feature_layers() const { return impl_->tap_layers; }
int Muse15DFlash2::block_size() const { return impl_->block; }
int Muse15DFlash2::window() const { return impl_->window; }
uint32_t Muse15DFlash2::mask_token_id() const { return impl_->mask_id; }

void Muse15DFlash2::reset() {
    impl_->end = impl_->head = impl_->filled = 0;
    for (auto& Y : impl_->layers) {
        Y.k.reset();
        Y.v.reset();
    }
}

void Muse15DFlash2::skip(int count, int position) {
    auto& i = *impl_;
    if (position != i.end || count < 0) throw std::invalid_argument("muse15 MLX DFlash2: invalid skip");
    i.end += count;
}

void Muse15DFlash2::inject(const mx::array& features, int position) {
    auto& i = *impl_;
    const int n = features.shape(0), feat_w = int(i.tap_layers.size()) * i.D;
    if (position != i.end || features.ndim() != 2 || features.shape(1) != feat_w || n < 1) {
        throw std::invalid_argument("muse15 MLX DFlash2: invalid feature inject");
    }

    mx::array sub = features;
    int pos0 = position;
    int m = n;
    if (m > i.window) {
        const int drop = m - i.window;
        sub = mx::slice(features, {drop, 0}, {m, feat_w});
        pos0 += drop;
        m = i.window;
    }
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

mx::array Muse15DFlash2::draft(uint32_t anchor, int position, int count) {
    auto& i = *impl_;
    if (position != i.end || count < 1 || count >= i.block || anchor >= uint32_t(i.V)) {
        throw std::invalid_argument("muse15 MLX DFlash2: invalid draft request");
    }
    auto anchor_arr = mx::array(anchor, mx::uint32);
    auto pos_arr = mx::array(position, mx::int32);
    auto hid = i.run_backbone(anchor_arr, pos_arr, i.filled);
    return i.select_from_hidden(hid, anchor_arr, count);
}

void Muse15DFlash2::warm_up() {
    auto& i = *impl_;
    reset();
    auto fake = mx::zeros({i.block, int(i.tap_layers.size()) * i.D}, mx::bfloat16);
    inject(mx::slice(fake, {0, 0}, {1, fake.shape(1)}), 0);
    auto d = draft(1, 1, i.block - 1);
    mx::eval(d);
    reset();
    mx::synchronize();
}

}  // namespace tqllm::mlx_backend
