#pragma once

#include <mlx/mlx.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "nax_affine.hpp"
#include "qwen4_moe_kernels.hpp"
#include "qwen4_ops.hpp"

namespace tqllm::mlx_backend {

struct Q4DecodeMatRef {
    bool is_nax = false;
    int rows = 0;
    int cols = 0;
    int bits = 0;
    int group = 32;
    bool mxfp4 = true;
    bool tq4 = false;
    bool half_scale = false;  // true when all MXFP4 scales are 0 or in [2^-13, 2^13] (exact normal FP16)
    bool u8_scales = false;   // true when scales are stored as 1-byte E8M0 uint8 instead of 2-byte BF16 uint16
    int split = 1;
    int wmode = 0;  // for bits==0: 0 F32, 1 F16, 2 BF16
    // NAX arrays (when is_nax == true) or plain MLX arrays
    mlx::core::array words{0.0f};
    mlx::core::array scales{0.0f};
    mlx::core::array biases{0.0f};
};

struct Q4DecodeExpertRef {
    int E = 0;
    int rows = 0;
    int cols = 0;
    int group = 32;
    bool mxfp4 = true;
    bool half_scale = false;  // true when all E8M0 scales are 0 or in [114, 140] (exact normal FP16)
    int split = 1;
    mlx::core::array words{0.0f};
    mlx::core::array scales{0.0f};
    mlx::core::array biases{0.0f};
};

struct Q4DecodeLayerSpec {
    bool full_attn = false;
    mlx::core::array hc_attn_norm{0.0f};
    mlx::core::array hc_ffn_norm{0.0f};
    Q4DecodeMatRef hc_attn_di;
    Q4DecodeMatRef hc_attn_up;
    Q4DecodeMatRef hc_ffn_di;
    Q4DecodeMatRef hc_ffn_up;
    Q4DecodeMatRef hc_attn_di_nax;
    Q4DecodeMatRef hc_attn_up_nax;
    Q4DecodeMatRef hc_ffn_di_nax;
    Q4DecodeMatRef hc_ffn_up_nax;

    // Attention
    Q4DecodeMatRef attn_qkv;
    Q4DecodeMatRef attn_o;
    mlx::core::array attn_q_norm{0.0f};
    mlx::core::array attn_k_norm{0.0f};
    bool has_qsa = false;
    mlx::core::array qsa_w{0.0f};           // [640, hidden] FP16
    mlx::core::array qsa_q_norm{0.0f};      // [128] FP32
    mlx::core::array qsa_block_norm{0.0f};  // [128] FP32

    // GDN
    Q4DecodeMatRef gdn_qkvz;
    Q4DecodeMatRef gdn_out;
    mlx::core::array gdn_ab_fp32{0.0f};
    mlx::core::array gdn_conv1d{0.0f};
    mlx::core::array gdn_a_neg{0.0f};
    mlx::core::array gdn_dt_bias{0.0f};
    mlx::core::array gdn_norm{0.0f};

    // MoE
    Q4DecodeMatRef router_sh;
    Q4DecodeMatRef shared_gu;
    Q4DecodeMatRef shared_down;
    Q4DecodeExpertRef exps_gate;
    Q4DecodeExpertRef exps_up;
    Q4DecodeExpertRef exps_down;
};

struct Q4DecodeModelSpec {
    int layers = 0;
    int hidden = 0;
    int hc = 4;
    int hc_low = 256;
    int heads = 0;
    int kvheads = 0;
    int hd = 256;
    int rot = 64;
    float theta = 10000000.0f;
    float eps = 1e-6f;
    int kh = 0;
    int vh = 0;
    int dk = 128;
    int dv = 128;
    int conv = 4;
    int experts = 256;
    int topk = 8;
    int ff_exp = 512;
    int ff_sh = 512;
    int vocab = 0;

    std::vector<Q4DecodeLayerSpec> layer_specs;
    mlx::core::array out_hc_norm{0.0f};
    Q4DecodeMatRef out_hc_down;
    Q4DecodeMatRef out_hc_up;
    // the output mix as the MLX path runs it (qwen4_linear down, silu, nax_affine_hc_up_mix) when both have NAX copies
    Q4DecodeMatRef out_hc_down_nax;
    Q4DecodeMatRef out_hc_up_nax;
    Q4DecodeMatRef lm_head;
    std::vector<int> dflash_layers;
};

struct PendingGdnReplay;

struct Q4DecodeStateSlot {
    // K/V caches updated in-place at [kv_len_before .. kv_len_before + n).
    // Must be pre-allocated BF16 buffers with cap % 64 == 0 and finite tail values.
    std::vector<mlx::core::array*> k_cache;
    std::vector<mlx::core::array*> v_cache;
    std::vector<mlx::core::array*> qsa_index;
    std::vector<mlx::core::array*> qsa_blocks;
    std::vector<int> qsa_made;
    std::vector<int> qsa_want;
    std::vector<uint8_t> qsa_sparse;
    std::vector<const mlx::core::array*> gdn_conv;
    std::vector<const mlx::core::array*> gdn_state;
    std::vector<const PendingGdnReplay*> gdn_pending;
    int qsa_from = 0;
    bool exact_attention = false;  // Qwen4::exact(): attention as decode_attention_exact
    bool kv_int8 = false;          // packed 272-byte/row INT8 KV (256 int8 + 8 per-32-dim half scales)
    bool reuse_norm = false;       // q4d_dump only: the slice starts from the previous slice's norm buffer
    bool head_outside = false;     // the last slice returns the residual; the caller runs the output head (MLX path's)
};

class Qwen4MetalDecodeRunner {
public:
    explicit Qwen4MetalDecodeRunner(Q4DecodeModelSpec spec);
    ~Qwen4MetalDecodeRunner();

    Qwen4MetalDecodeRunner(const Qwen4MetalDecodeRunner&) = delete;
    Qwen4MetalDecodeRunner& operator=(const Qwen4MetalDecodeRunner&) = delete;

    const Q4DecodeModelSpec& spec() const { return spec_; }

    // Ensures scratch buffers are allocated on GPU.
    void prepare_state_buffers(const Q4DecodeStateSlot& slot, int max_n = 16);

    // Enqueues 1..16 token full forward pass as a single MLX Primitive on GPU stream.
    // Returns logits [1, n_out, vocab] F32 if spec.lm_head.is_nax, or h_out [n_out, hidden] F16
    // when has_logits == false, plus genuine MLX output arrays for updated GDN conv/state
    // and optional verify tapes / dflash features.
    struct ForwardOut {
        mlx::core::array logits{0.0f};
        bool has_logits = true;
        std::optional<mlx::core::array> dflash_feats;
        std::vector<mlx::core::array> gdn_convs;
        std::vector<mlx::core::array> gdn_states;
        std::vector<mlx::core::array> tape_conv_rows;
        std::vector<mlx::core::array> tape_keys;
        std::vector<mlx::core::array> tape_decay;
        std::vector<mlx::core::array> tape_deltas;
    };

    ForwardOut forward(
        const mlx::core::array& residual,
        Q4DecodeStateSlot& slot,
        int kv_len_before,
        const mlx::core::array* tree_parents,
        const mlx::core::array* tree_depth,
        const mlx::core::array* tree_visible,
        bool all_logits,
        bool capture_dflash,
        bool capture_prefix,
        int start_layer = 0,
        int end_layer = -1,
        const mlx::core::array* df_in = nullptr);

    // TQLLM_DEBUG=q4d_dump: after a synchronised one-layer slice, appends that layer's post-attention residual
    // [m, hc, H], FFN input [m, H] (F32) and MoE output [m, H] from the scratch buffers to out.
    void debug_read_scratch(int m, std::vector<float>& out) const;

private:
    friend class Q4DecodePrimitive;
    struct Impl;
    Q4DecodeModelSpec spec_;
    std::shared_ptr<Impl> impl_;
};

// Native FP16 scale safety check for MXFP4 weights:
// Q4D_MXFP4 values are in {0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6}. For an exact power-of-two scale
// s = 2^(e - 127) with 114 <= e <= 140 (2^-13 .. 2^13), every nonzero product satisfies
// 2^-14 <= |v * s| <= 49152 < 65504 (exact normal FP16, zero subnormals, zero overflow, zero rounding error).
// Scale 0 maps to 0.0h in both paths. Out-of-range scales stay on the float-scale path (Q4G/Q4F_MXFP4 == 1).
inline mlx::core::array q4d_mxfp4_half_safe_expr(const mlx::core::array& scales) {
    namespace mx = mlx::core;
    if (scales.size() == 0) return mx::array(false);
    if (scales.dtype() == mx::uint8) {
        return mx::all(mx::logical_or(
            mx::equal(scales, mx::array(uint8_t(0), mx::uint8)),
            mx::logical_and(mx::greater_equal(scales, mx::array(uint8_t(114), mx::uint8)),
                            mx::less_equal(scales, mx::array(uint8_t(140), mx::uint8)))));
    }
    if (scales.dtype() == mx::bfloat16 || scales.dtype() == mx::uint16) {
        auto u = scales.dtype() == mx::uint16 ? scales : mx::view(scales, mx::uint16);
        auto pow2 = mx::equal(mx::bitwise_and(u, mx::array(uint16_t(0x007Fu), mx::uint16)),
                              mx::array(uint16_t(0), mx::uint16));
        auto in_rng = mx::logical_and(mx::greater_equal(u, mx::array(uint16_t(0x3900u), mx::uint16)),
                                      mx::less_equal(u, mx::array(uint16_t(0x4600u), mx::uint16)));
        return mx::all(mx::logical_or(mx::equal(u, mx::array(uint16_t(0), mx::uint16)),
                                      mx::logical_and(pow2, in_rng)));
    }
    return mx::array(false);
}

inline bool q4d_mxfp4_half_safe(const mlx::core::array& scales) {
    auto ok = q4d_mxfp4_half_safe_expr(scales);
    mlx::core::eval(ok);
    return ok.item<bool>();
}

inline mlx::core::array q4d_mxfp4_u8_safe_expr(const mlx::core::array& scales) {
    namespace mx = mlx::core;
    if (scales.dtype() != mx::uint16) return mx::array(false);
    return mx::all(mx::equal(mx::bitwise_and(scales, mx::array(uint16_t(0x807Fu), mx::uint16)),
                             mx::array(uint16_t(0), mx::uint16)));
}

inline std::pair<int, int> q4d_mark_half_safe_scales(Q4DecodeModelSpec& spec) {
    std::vector<bool*> targets;
    std::vector<mlx::core::array> checks;
    std::vector<Q4DecodeMatRef*> u8_mats;
    std::vector<mlx::core::array> u8_checks;
    auto add_mat = [&](Q4DecodeMatRef& m, bool allow_u8 = true, bool allow_any_split = false) {
        m.half_scale = false;
        m.u8_scales = false;
        if (m.is_nax && m.mxfp4 && m.scales.size() > 1) {
            targets.push_back(&m.half_scale);
            checks.push_back(q4d_mxfp4_half_safe_expr(m.scales));
            if (allow_u8 && m.scales.dtype() == mlx::core::uint16 && m.rows % 32 == 0 && m.group > 0 &&
                (allow_any_split || (m.split > 0 && m.cols % (m.split * m.group) == 0))) {
                u8_mats.push_back(&m);
                u8_checks.push_back(q4d_mxfp4_u8_safe_expr(m.scales));
            }
        }
    };
    auto add_exp = [&](Q4DecodeExpertRef& e) {
        e.half_scale = false;
        if (e.mxfp4 && e.scales.size() > 1) {
            targets.push_back(&e.half_scale);
            checks.push_back(q4d_mxfp4_half_safe_expr(e.scales));
        }
    };
    add_mat(spec.lm_head);
    add_mat(spec.out_hc_down_nax);
    add_mat(spec.out_hc_up_nax, false);
    for (auto& d : spec.layer_specs) {
        add_mat(d.hc_attn_di_nax, true, true);
        add_mat(d.hc_attn_up_nax, true, true);
        add_mat(d.hc_ffn_di_nax, true, true);
        add_mat(d.hc_ffn_up_nax, true, true);
        add_mat(d.shared_gu);
        add_mat(d.shared_down);
        add_exp(d.exps_gate);
        add_exp(d.exps_up);
        add_exp(d.exps_down);
        if (d.full_attn) {
            add_mat(d.attn_qkv);
            add_mat(d.attn_o);
        } else {
            add_mat(d.gdn_qkvz);
            add_mat(d.gdn_out);
        }
    }
    std::vector<mlx::core::array> all_checks;
    all_checks.reserve(checks.size() + u8_checks.size());
    for (auto& c : checks) all_checks.push_back(c);
    for (auto& c : u8_checks) all_checks.push_back(c);
    if (!all_checks.empty()) mlx::core::eval(all_checks);
    int passed = 0;
    for (size_t i = 0; i < targets.size(); ++i) {
        const bool ok = checks[i].item<bool>();
        *targets[i] = ok;
        passed += int(ok);
    }
    std::vector<mlx::core::array> u8_evals;
    for (size_t i = 0; i < u8_mats.size(); ++i) {
        if (u8_checks[i].item<bool>()) {
            auto& m = *u8_mats[i];
            m.scales = mlx::core::astype(mlx::core::right_shift(m.scales, mlx::core::array(uint16_t(7), mlx::core::uint16)), mlx::core::uint8);
            m.u8_scales = true;
            u8_evals.push_back(m.scales);
        }
    }
    if (!u8_evals.empty()) mlx::core::eval(u8_evals);
    return {passed, int(targets.size())};
}

// Helpers to build Q4DecodeMatRef / Q4DecodeExpertRef safely from existing types.
inline Q4DecodeMatRef q4d_mat_from(const Qwen4Matrix& m, bool prefer_nax = true) {
    Q4DecodeMatRef r;
    if (prefer_nax && m.nax && !m.nax->q6 && m.nax->bits == 4) {
        r.is_nax = true;
        r.rows = m.nax->rows;
        r.cols = m.nax->columns;
        r.bits = 4;
        r.group = m.nax->group;
        r.mxfp4 = m.nax->mxfp4;
        r.tq4 = m.nax->tq4;
        int split = nax_affine_splits(*m.nax);
        const int blocks = m.nax->rows / 32, gpr = m.nax->columns / m.nax->group;
        if (m.nax->split <= 0) {  // as nax_affine_col: up to 16-way for <= 64 blocks
            if (blocks <= 64) {
                while (split < 16 && blocks * split < 256 && gpr % (split * 2) == 0) split *= 2;
            } else {
                while (split < 8 && blocks * split < 1024 && gpr % (split * 2) == 0) split *= 2;
            }
        }
        r.split = split;
        r.words = m.nax->words;
        r.scales = m.nax->scales;
        r.biases = m.nax->biases;
        return r;
    }
    r.is_nax = false;
    r.bits = m.bits;
    r.group = std::max(1, m.group);
    r.mxfp4 = (m.mode == "mxfp4");
    r.words = m.weight;
    r.rows = m.weight.shape(0);
    if (m.bits == 4) {
        r.cols = m.weight.shape(1) * 8;
        r.scales = *m.scales;
        r.biases = r.mxfp4 ? *m.scales : (m.biases ? *m.biases : *m.scales);
    } else if (m.bits == 8) {
        r.cols = m.weight.shape(1) * 4;
        r.scales = *m.scales;
        r.biases = *m.biases;
    } else {
        r.cols = m.weight.shape(1);
        r.wmode = m.weight.dtype() == mlx::core::float16 ? 1 : (m.weight.dtype() == mlx::core::bfloat16 ? 2 : 0);
    }
    return r;
}

struct LayerWeights;
struct Cache;
struct PrefixTape;

struct Q4DecodeBridgeConfig {
    int layers = 0, hidden = 0, hc = 0, hc_low = 0;
    int heads = 0, kvheads = 0, hd = 0, rot = 0;
    float theta = 0.0f, eps = 0.0f;
    int kh = 0, vh = 0, dk = 0, dv = 0, conv = 0;
    int experts = 0, topk = 0, ff_exp = 0, ff_sh = 0, vocab = 0;
    const mlx::core::array* out_hc_norm = nullptr;
    const Qwen4Matrix* out_hc_down = nullptr;
    const Qwen4Matrix* out_hc_up = nullptr;
    const Qwen4Matrix* lm_head = nullptr;
    const std::vector<int>* dflash_layers = nullptr;
    const std::vector<LayerWeights>* lw = nullptr;
    bool exact = false;    // Qwen4::exact() at this call
    bool kv_int8 = false;  // KvTier::Int8 packed 272-byte/row KV cache
};

std::unique_ptr<Qwen4MetalDecodeRunner> make_q4d_runner_if_supported(const Q4DecodeBridgeConfig& cfg);

struct Q4DecodeStepOut {
    mlx::core::array logits{0.0f};
    std::optional<mlx::core::array> dflash_feats;
};

bool q4d_qsa_decode_needed(
    const std::vector<LayerWeights>& lw,
    const std::vector<Cache>& caches,
    const std::vector<std::optional<mlx::core::array>>& kv_keys,
    int qsa_min,
    int kv_reserve,
    int n);

Q4DecodeStepOut q4d_run_forward_step(
    Qwen4MetalDecodeRunner& runner,
    const mlx::core::array& residual,
    const Qwen4Matrix& lm_head,
    const std::vector<LayerWeights>& lw,
    std::vector<Cache>& caches,
    std::vector<PrefixTape>& tapes,
    std::vector<std::optional<mlx::core::array>>& kv_keys,
    std::vector<std::optional<mlx::core::array>>& kv_values,
    std::vector<std::optional<mlx::core::array>>& kv_index,
    std::vector<std::optional<mlx::core::array>>& kv_blocks,
    std::vector<int>& qsa_keyed,
    int qsa_min,
    int kv_reserve,
    int context,
    int pos,
    const mlx::core::array* tree_parents,
    const mlx::core::array* tree_depth,
    const mlx::core::array* tree_visible,
    bool all_logits,
    bool capture_dflash,
    bool capture_prefix,
    int ple_layer = -1,
    const std::function<mlx::core::array(const mlx::core::array&)>& run_ple_fn = {},
    bool exact = false,
    const std::function<mlx::core::array(const mlx::core::array&)>& head_fn = {});

std::optional<Q4DecodeStepOut> q4d_try_ensure_and_run(
    std::unique_ptr<Qwen4MetalDecodeRunner>& runner,
    bool& checked,
    const Q4DecodeBridgeConfig& cfg,
    const mlx::core::array& residual,
    std::vector<Cache>& caches,
    std::vector<PrefixTape>& tapes,
    std::vector<std::optional<mlx::core::array>>& kv_keys,
    std::vector<std::optional<mlx::core::array>>& kv_values,
    std::vector<std::optional<mlx::core::array>>& kv_index,
    std::vector<std::optional<mlx::core::array>>& kv_blocks,
    std::vector<int>& qsa_keyed,
    int qsa_min,
    int kv_reserve,
    int context,
    int pos,
    const mlx::core::array* tree_parents,
    const mlx::core::array* tree_depth,
    const mlx::core::array* tree_visible,
    bool all_logits,
    bool capture_dflash,
    bool capture_prefix,
    int ple_layer = -1,
    const std::function<mlx::core::array(const mlx::core::array&)>& run_ple_fn = {},
    const std::function<mlx::core::array(const mlx::core::array&)>& head_fn = {});  // exact: the MLX output head

bool q4d_accept_step(
    const std::vector<LayerWeights>& lw,
    const std::vector<Cache>& before_caches,
    const std::vector<PrefixTape>& tapes,
    std::vector<Cache>& caches,
    std::vector<std::optional<mlx::core::array>>& kv_keys,
    std::vector<std::optional<mlx::core::array>>& kv_values,
    std::vector<std::optional<mlx::core::array>>& kv_index,
    const std::vector<int32_t>& rows,
    int start,
    int conv_hist,
    int kh,
    int vh,
    int ple_layer,
    int ple_hist,
    bool compact_kv,
    bool skip_gdn = false,
    bool update_kv_len = true);

bool q4d_try_defer_gdn_accept(
    const std::vector<LayerWeights>& lw,
    const std::vector<Cache>& before_caches,
    const std::vector<PrefixTape>& tapes,
    std::vector<Cache>& caches,
    std::vector<std::optional<mlx::core::array>>& kv_keys,
    std::vector<std::optional<mlx::core::array>>& kv_values,
    std::vector<std::optional<mlx::core::array>>& kv_index,
    const std::vector<int32_t>& rows,
    int start,
    int conv_hist,
    int kh,
    int vh,
    int ple_layer,
    int ple_hist,
    bool compact_kv);

void q4d_materialize_pending_gdn(
    const std::vector<LayerWeights>& lw,
    std::vector<Cache>& caches,
    std::vector<std::optional<mlx::core::array>>& kv_keys,
    std::vector<std::optional<mlx::core::array>>& kv_values,
    std::vector<std::optional<mlx::core::array>>& kv_index,
    int conv_hist,
    int kh,
    int vh);

void q4d_accept_mlx_fallback(
    const std::vector<LayerWeights>& lw,
    const std::vector<Cache>& before_caches,
    const std::vector<PrefixTape>& tapes,
    std::vector<Cache>& caches,
    std::vector<std::optional<mlx::core::array>>& kv_keys,
    std::vector<std::optional<mlx::core::array>>& kv_values,
    std::vector<std::optional<mlx::core::array>>& kv_index,
    const std::vector<int32_t>& rows,
    int start,
    int batch_count,
    int conv_hist,
    int ple_layer,
    int ple_hist,
    bool compact_kv);

}  // namespace tqllm::mlx_backend
