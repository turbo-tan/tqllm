#pragma once
// Pure CUDA-free VRAM / host-RAM budget planner and multi-GPU layer split planner for NemoChonk.
#include "nemochonk_unified_rules.hpp"
#include "cpu_iq.hpp"
#include "cpu_kquant.hpp"
#include "device_caps_rules.hpp"
#include "expert_bank_plan.hpp"
#include "fitq_rules.hpp"
#include "fnt_slots.hpp"
#include "graph_plan.hpp"
#include "host_expert_tier_plan.hpp"
#include "host_pinned_chunk.hpp"
#include "image_cache_key.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_dense_quant_rules.hpp"
#include "nemochonk_prefill_rules.hpp"
#include "nemochonk_preload_rules.hpp"
#include "prefill_windows.hpp"
#include "sized_slots_gguf.hpp"
#include "x3_record.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string_view>
#include <vector>

namespace tqllm {

inline constexpr int kNemoChonkChunk = 1024;
inline constexpr int kNemoChonkLargeChunk = 512;  // caps per-rank activation scratch on wide models (Flash H=5632)
inline constexpr int kNemoChonkLazyKvInitRows = 16384;  // initial VMM-mapped KV rows when capacity > 16K
inline constexpr int kNemoChonkLazyKvStepRows = 16384;  // VMM KV growth quantum above initial rows
inline constexpr int kNemoChonkPrefillWindow = 4352;  // 1-pass layer-major prefill window (sub-tiled by kNemoChonkChunk)
inline constexpr int kNemoChonkIdleDrainMs = 250;  // drain_idle refill time budget between requests (matches DS41)
inline constexpr size_t kNemoChonkHostTierChunk = size_t(512) << 20;  // 512 MiB elastic HostExpertTier chunks
inline constexpr uint64_t kNemoChonkHostEmbdVramThreshold = uint64_t(10) << 30;  // <= 10 GiB VRAM -> token_embd on host
inline constexpr uint64_t kNemoChonkLowVramContextThreshold = uint64_t(8) << 30; // <= 8 GiB VRAM -> right-size default context
inline constexpr uint64_t kNemoChonkCudaCtxFloorBytes = uint64_t(416) << 20;     // CUDA primary ctx + cuBLAS handle + fatbins
inline constexpr uint64_t kNemoChonkLowVramKeepFreeBytes = uint64_t(320) << 20;  // keeps <= 7,872 MiB process VRAM under 8,192 MiB cap

inline constexpr int nemochonk_default_chunk(int hidden) noexcept {
    return (hidden > 4096) ? kNemoChonkLargeChunk : kNemoChonkChunk;
}

// Per-KV-cache bytes across `n_attn` layers at context `c`, matching NemoChonkKv::init's VMM granule rounding
// (even when extrapolating upward from a `capacity <= kNemoChonkLazyKvInitRows` load where `vmm_mem` is null).
inline uint64_t nemochonk_kv_plane_bytes(uint32_t c, uint64_t n_attn, uint64_t key_row_b, uint64_t val_row_b,
                                         uint64_t vmm_gran) noexcept {
    if (n_attn == 0 || c == 0) return 0u;
    if (vmm_gran > 0 && c > uint32_t(kNemoChonkLazyKvInitRows) && key_row_b > 0) {
        auto grans = [vmm_gran](uint64_t rows, uint64_t row_b) -> uint64_t {
            return row_b ? (rows * row_b + vmm_gran - 1u) / vmm_gran : 0u;
        };
        const uint64_t tot_g0 = grans(c, key_row_b);
        const uint64_t ini_g0 = std::min(tot_g0, grans(uint64_t(kNemoChonkLazyKvInitRows), key_row_b));
        const uint64_t tot_g1 = grans(c, val_row_b);
        const uint64_t ini_g1 = std::min(tot_g1, grans(uint64_t(kNemoChonkLazyKvInitRows), val_row_b));
        if (tot_g0 > ini_g0 || tot_g1 > ini_g1) return n_attn * (tot_g0 + tot_g1) * vmm_gran;
    }
    return n_attn * uint64_t(c) * (key_row_b + val_row_b);
}

struct NemoChonkVramPlan {
    bool embed_on_host = true;           // token_embd.weight kept in mapped/pinned host RAM (0 GPU VRAM)
    uint64_t non_expert_bytes = 0;       // dense weights + norms + KV + indexer K + GDP states (excluding tok_embd if host)
    uint64_t tok_embd_bytes = 0;         // token_embd.weight
    uint64_t head_bytes = 0;             // output.weight (last rank only)
    uint64_t scratch_per_rank_bytes = 0; // activation scratch + dequant_half per rank
    uint64_t routed_expert_bytes = 0;    // VRAM of full banks of all trunk (+ optional MTP) MoE layers
    uint64_t host_expert_bytes = 0;      // the same experts in the RAM tier, whose blocks all have the widest expert's size
    uint64_t mtp_expert_bytes = 0;       // MTP routed expert bytes (weighted 1.6x or 3.75x under NVMe spill to match setup_experts)
    uint64_t max_expert_slot_bytes = 0;  // single expert (up + down) bank bytes
    uint64_t kv_total_bytes = 0;         // BF16 K + BF16 V + BF16 indexer K across all attention layers
    uint64_t gdp_state_bytes = 0;        // FP32 recurrent S [H, D_k, D_v] + conv1d history across all GDP layers
    std::vector<uint64_t> layer_non_expert_bytes;
    std::vector<uint64_t> layer_expert_bytes;
    std::vector<size_t> moe_slot_bytes;  // bank-packed single-expert (up + down) byte stride per MoE layer, the widest one's
    std::vector<LayerBankBytes> moe_bank;  // per MoE layer: bank bytes at any slot count
};

// The bank sizes of a layer whose experts differ in stored width (padded slots): null when both projections are uniform.
// up_slot / down_slot: the slot of a projection that is uniform in this layer. The planner and setup_experts both call this.
inline std::shared_ptr<const SizedSlots> nemochonk_sized_slots(const GgufTensor & up, const GgufTensor & down, uint64_t up_slot,
                                                              uint64_t down_slot, int n_expert, int n_expert_used) {
    return build_gguf_sized_slots({nullptr, &up, &down}, {0u, up_slot, down_slot}, n_expert, n_expert_used);
}

// Bank bytes in the RAM tier's unit. The tier's sums count every expert at the widest size, so what VRAM holds has to be
// scaled the same way before the two are added or compared.
inline uint64_t nemochonk_vram_in_host_bytes(uint64_t vram_bytes, uint64_t vram_total, uint64_t host_total) noexcept {
    if (vram_total == host_total || !vram_total) return vram_bytes;
    return uint64_t(double(vram_bytes) * (double(host_total) / double(vram_total)));
}

// Device VRAM footprint of a loaded non-expert matrix/vector (accounts for Q8_0 -> I8H 36/34 expansion and F32 norms).
inline uint64_t nemochonk_device_tensor_bytes(const GgufFile & g, const std::string & name, bool force_f32_vec = false) {
    const auto it = g.tensors.find(name);
    if (it == g.tensors.end()) return 0u;
    const auto & t = it->second;
    uint64_t elems = 1u;
    for (uint64_t d : t.ne) elems *= d;
    if (force_f32_vec) return elems * sizeof(float);
    if (t.type == GGML_Q8_0 && (elems % 32u) == 0u) {
        return (elems / 32u) * 36u;  // I8H: 32 int8 + 2 FP16 scales per 32 weights
    }
    if (t.type == GGML_Q4_K && (elems % 256u) == 0u) return (elems / 256u) * 144u;
    if (t.type == GGML_Q5_K && (elems % 256u) == 0u) return (elems / 256u) * 176u;
    if (t.type == GGML_Q6_K && (elems % 256u) == 0u) return (elems / 256u) * 212u;  // K6: 192 B W + 20 B aux
    if (cpu::iq_bank_supported(t.type) && !t.ne.empty() &&
        (t.ne[0] % uint64_t(cpu::iq_bank_col_align(t.type))) == 0u) {
        const int cols = int(t.ne[0]);
        const uint64_t rows = elems / uint64_t(cols);
        const int64_t rb = cpu::iq_bank_row_bytes(t.type, cols);
        const int64_t ab = cpu::iq_bank_aux_row_bytes(t.type, cols);
        if (rb > 0 && ab >= 0) return rows * uint64_t(rb + ab);
    }
    return t.bytes;
}

// Bank-packed single-expert byte stride (W + aux) for one 3D routed expert projection [cols, rows, n_expert].
inline uint64_t nemochonk_bank_proj_slot_bytes(const GgufTensor & t, int n_expert) {
    if (n_expert <= 0 || t.ne.size() < 2) return 0u;
    const int cols = int(t.ne[0]);
    const uint64_t rows = t.ne[1];
    if (t.type == GGML_MXFP4 && (cols % 32) == 0) return rows * uint64_t(cols / 32) * 17u;
    if (t.type == GGML_Q8_0 && (cols % 32) == 0) return rows * uint64_t(cols / 32) * 34u;
    if (t.type == GGML_Q4_K && (cols % 256) == 0) return rows * uint64_t(cols / 256) * 144u;
    if (t.type == GGML_Q5_K && (cols % 256) == 0) return rows * uint64_t(cols / 256) * 176u;
    if (t.type == GGML_Q6_K && (cols % 256) == 0) return rows * uint64_t(cols / 256) * 212u;
    if (cpu::iq_bank_supported(t.type) && (cols % cpu::iq_bank_col_align(t.type)) == 0) {
        const int64_t rb = cpu::iq_bank_row_bytes(t.type, cols);
        const int64_t ab = cpu::iq_bank_aux_row_bytes(t.type, cols);
        if (rb > 0 && ab >= 0) return rows * uint64_t(rb + ab);
    }
    return t.slot_bytes ? t.slot_bytes : t.bytes / uint64_t(n_expert);
}

inline LayerBankBytes nemochonk_layer_bank(const GgufTensor & up, const GgufTensor & down, const NemoChonkConfig & cfg) {
    const uint64_t u = nemochonk_bank_proj_slot_bytes(up, cfg.n_expert), d = nemochonk_bank_proj_slot_bytes(down, cfg.n_expert);
    return {size_t(u + d), nemochonk_sized_slots(up, down, u, d, cfg.n_expert, cfg.n_expert_used)};
}

inline uint64_t nemochonk_tensor_bytes_safe(const GgufFile & g, const std::string & name) {
    const auto it = g.tensors.find(name);
    return it == g.tensors.end() ? 0u : it->second.bytes;
}

// Runtime GPU bytes of a dense matrix:
inline uint64_t nemochonk_fp8_scratch_bytes(uint64_t max_fp8_w_b, uint64_t max_fp8_rows, uint64_t C,
                                            uint64_t max_in_cols, bool staged_cu_ws) noexcept {
    if (max_fp8_w_b == 0u) return 0u;
    const uint64_t fp8_x_b = C * max_in_cols + (C * max_in_cols) / 32u;
    if (!staged_cu_ws) return fp8_x_b;
    // Matches CUDA Blackwell Fp8Gemm::init() (w8 + x8 + sw/sx + mx_sw/mx_sx + 64 MiB cuBLASLt workspace).
    return max_fp8_w_b + max_fp8_w_b / 32u + fp8_x_b +
           8u * (max_fp8_rows + C) + 524288u + (uint64_t(64) << 20);
}

// Per-tensor VRAM bytes for one dense NemoChonk tensor (repacked size, matching nemochonk_cuda.cpp).
// - Q8_0 loads as compact Q8E (34 B/32) when cols % 64 == 0, else expands 34->36 B/32 as I8H.
// - IQ4_NL loads as native IQ4L (18 B/32) when cols % iq4nl_col_align(mma) == 0, else expands 18->36 B/32 via Q8_0/I8H.
//   `mma`: the card has the m16n8 tensor-core kernels; false counts the larger size.
// - Q6_K repacks 210 B/256 into 192 B codes + 20 B padded aux = 212 B/256 (K6 / K6T).
inline uint64_t nemochonk_dense_vram_bytes(const GgufFile & g, const std::string & name,
                                           uint64_t * max_dequant_half_bytes = nullptr,
                                           bool * any_bf16 = nullptr,
                                           uint64_t * max_i8_w_bytes = nullptr,
                                           bool * need_i8_slab = nullptr,
                                           bool force_f32_vec = false,
                                           NemoChonkDenseQuant dense_quant = NemoChonkDenseQuant::Off,
                                           bool is_router = false, bool mma = false,
                                           bool mxfp8_native = false,
                                           uint64_t * max_fp8_w_bytes = nullptr,
                                           uint64_t * max_fp8_rows = nullptr) {
    const auto it = g.tensors.find(name);
    if (it == g.tensors.end()) return 0u;
    const auto & t = it->second;
    if (force_f32_vec) {
        uint64_t elems = 1u;
        for (uint64_t d : t.ne) elems *= d;
        return elems * sizeof(float);
    }
    uint32_t eff_type = t.type;
    uint64_t b = t.bytes;
    if (t.ne.size() >= 2 && t.ne[0] > 0) {
        uint64_t elems = 1u;
        for (uint64_t d : t.ne) elems *= d;
        const int cols = int(t.ne[0]);
        const int rows = int(elems / uint64_t(cols));
        if (nemochonk_should_quantize_dense_mat(t.type, rows, cols, dense_quant, is_router)) {
            b = nemochonk_dense_quant_bytes(rows, cols, dense_quant);
            eff_type = (dense_quant == NemoChonkDenseQuant::Q8_0) ? GGML_Q8_0
                     : (dense_quant == NemoChonkDenseQuant::Fp8)  ? GGML_MXFP8
                                                                  : 1018u;
        }
    }
    if (eff_type == GGML_Q8_0 && (t.ne.empty() || (t.ne[0] % 64u) != 0u)) {
        b = (b / 34u) * 36u + (b % 34u);
    } else if (eff_type == GGML_IQ4_NL && (t.ne.empty() || (t.ne[0] % uint64_t(iq4nl_col_align(mma))) != 0u)) {
        b = (b / 18u) * 36u + (b % 18u);
    } else if (eff_type == GGML_Q6_K) {
        b = (b / 210u) * 212u + (b % 210u);
    } else if (cpu::iq_bank_supported(eff_type) && !t.ne.empty() && t.ne[0] > 0u &&
               (t.ne[0] % uint64_t(cpu::iq_bank_col_align(eff_type))) == 0u) {
        uint64_t elems = 1u;
        for (uint64_t d : t.ne) elems *= d;
        const int cols = int(t.ne[0]);
        const uint64_t rows = elems / uint64_t(cols);
        const int64_t rb = cpu::iq_bank_row_bytes(eff_type, cols);
        const int64_t ab = cpu::iq_bank_aux_row_bytes(eff_type, cols);
        if (rb > 0 && ab >= 0) b = rows * uint64_t(rb + ab);
    }
    if (any_bf16 && eff_type == GGML_BF16 && t.ne.size() >= 2) *any_bf16 = true;
    const bool is_float = (eff_type == GGML_F32 || eff_type == GGML_BF16 || eff_type == GGML_F16);
    if (!is_float && !gguf_is_fitq2(eff_type) && t.ne.size() >= 2 && t.ne[0] > 0) {
        uint64_t elems = 1;
        for (uint64_t d : t.ne) elems *= d;
        const uint64_t cols = t.ne[0];
        const uint64_t rows = elems / cols;
        const bool native_mxfp8 = mxfp8_native && eff_type == GGML_MXFP8 && (rows % 16u) == 0u && (cols % 32u) == 0u;
        if (native_mxfp8) {
            if (max_fp8_w_bytes) *max_fp8_w_bytes = std::max(*max_fp8_w_bytes, elems);
            if (max_fp8_rows) *max_fp8_rows = std::max(*max_fp8_rows, rows);
            return b;
        }
        const bool direct_i8 = (eff_type == GGML_X3 || eff_type == GGML_IQ4_XS);
        if (max_i8_w_bytes) {
            *max_i8_w_bytes = std::max(*max_i8_w_bytes, elems);
            if (need_i8_slab && !direct_i8) *need_i8_slab = true;
        }
        // Permanent dequant_half is omitted when dense projections have native fused GEMM
        // (Q8_0/IQ4_NL/Q6_K/NVF4 on mma cards with cols % 64 == 0) or run via INT8/slab prefill
        // (MXFP8 & EXL3 use slabbed dequant_rows_h / direct dequant_i8).
        const bool has_fused_gemm = nemochonk_dense_has_fused_gemm(eff_type, cols, mma);
        const bool needs_perm_dq =
            !has_fused_gemm &&
            !(max_i8_w_bytes && (eff_type == GGML_X3 || eff_type == GGML_MXFP8));
        if (max_dequant_half_bytes && needs_perm_dq) {
            *max_dequant_half_bytes = std::max(*max_dequant_half_bytes, elems * 2u);
        }
    }
    return b;
}

inline uint64_t nemochonk_fitq2_scratch_bytes(const GgufFile & g, const NemoChonkConfig & cfg, uint64_t C) {
    bool any_dense = false, any_exp = false;
    auto clamp_i = [](uint64_t v) noexcept -> int {
        return int(std::min<uint64_t>(v, uint64_t(std::numeric_limits<int>::max())));
    };
    const std::string out_name = nemochonk_tensor_name(cfg, -1, NemoChonkRole::Output);
    const std::string emb_name = nemochonk_tensor_name(cfg, -1, NemoChonkRole::TokenEmbd);
    uint64_t dense_ws = 0;
    // Conservative rot_out=128 (7<<8) upper bound: GGUF header does not expose per-tensor rot_out.
    auto note_dense_ws = [&](uint64_t r, uint64_t c, uint64_t lim) {
        dense_ws = std::max(dense_ws, uint64_t(fitq::v2_dense_workspace_bytes(clamp_i(r), clamp_i(c), clamp_i(lim),
                                                                              false, 7u << 8)));
    };
    for (const auto & kv : g.tensors) {
        const auto & t = kv.second;
        if (!gguf_is_fitq2(t.type)) continue;
        if (t.type == GGML_FITQ2_EXPS) {
            any_exp = true;
        } else if (kv.first != emb_name && t.ne.size() == 2 && t.ne[0] > 0 && t.ne[1] > 0) {
            any_dense = true;
            const uint64_t lim = (kv.first == out_name) ? 8u : C;
            note_dense_ws(t.ne[1], t.ne[0], lim);
        }
    }
    if (!any_dense && !any_exp) return 0u;
    const uint64_t H = uint64_t(cfg.hidden);
    const uint64_t L = uint64_t(cfg.moe_latent_dim);
    const uint64_t K = uint64_t(std::max(1, cfg.n_expert_used));
    const uint64_t E = uint64_t(std::max(1, cfg.n_expert));
    if (any_dense && H > 0 && (H % 128u) == 0) {
        auto note_fused = [&](uint64_t r) {
            if (r > 0u && (r % 128u) == 0u) note_dense_ws(r, H, C);
        };
        if (cfg.n_gdp_layers() > 0) {
            const uint64_t qd = uint64_t(cfg.gdp_n_head) * uint64_t(cfg.gdp_dk);
            const uint64_t kd = uint64_t(cfg.gdp_r) * qd;
            const uint64_t vd = uint64_t(cfg.gdp_r) * uint64_t(cfg.gdp_inner);
            const uint64_t gd = uint64_t(cfg.gdp_inner);
            note_fused(qd + kd + vd + gd);
            note_fused(qd + kd);
            note_fused(vd + gd);
        }
        if (cfg.n_attn_layers() > 0 || cfg.has_mtp) {
            note_fused(uint64_t(cfg.n_head) * uint64_t(cfg.head_dim) + 2u * uint64_t(cfg.head_dim));
        }
        if (cfg.n_moe_layers() > 0 || cfg.has_mtp) {
            note_fused(E + L);
        }
    }
    const uint64_t F_exp = uint64_t(std::max(1, cfg.max_ff_exp()));
    // Matches finalize_a8_workspaces (max of flat small-batch split-K and grouped bounds) + shared a8_shared_act_buf.
    auto flat_extra = [&](uint64_t rows, uint64_t cols) -> uint64_t {
        return uint64_t(fitq::v2_expert_flat_extra_bytes(clamp_i(rows), clamp_i(cols), int64_t(16) * int64_t(K), 1));
    };
    uint64_t exp_extra = 0u;
    if (any_exp) {
        const uint64_t max_a = std::min(C * K, E * C);
        const uint64_t mt = (max_a + 31u) / 32u + E;
        exp_extra = (max_a > 0u && mt > 0u)
                        ? (uint64_t(fitq::kV2GroupedCountsBytes) + mt * 16u + max_a * 8u)
                        : 0u;
        exp_extra = std::max({exp_extra, flat_extra(F_exp, L), flat_extra(L, F_exp)});
        for (int l = 0; l < cfg.n_layer && size_t(l) < cfg.layers.size(); ++l) {
            if (!cfg.layers[size_t(l)].has_moe) continue;
            const int fl_raw = cfg.layers[size_t(l)].ff_exp > 0 ? cfg.layers[size_t(l)].ff_exp : cfg.ff_exp_default;
            const uint64_t f_l = uint64_t(std::max(1, fl_raw));
            exp_extra = std::max({exp_extra, flat_extra(f_l, L), flat_extra(L, f_l)});
        }
        if (cfg.has_mtp) {
            const uint64_t f_m = uint64_t(std::max(1, cfg.mtp_ff()));
            exp_extra = std::max({exp_extra, flat_extra(f_m, L), flat_extra(L, f_m)});
        }
    }
    const uint64_t exp_act = any_exp ? uint64_t(fitq::fitq2_act_buf_bytes(clamp_i(std::max(L, F_exp)), clamp_i(C * K))) : 0u;
    const uint64_t shared_b = std::max(
        any_dense ? uint64_t(fitq::fitq2_act_buf_bytes(clamp_i(H), clamp_i(C))) : 0u,
        any_exp ? uint64_t(fitq::fitq2_act_buf_bytes(clamp_i(L), clamp_i(C))) : 0u);
    return std::max(dense_ws, uint64_t(fitq::fitq_align16(size_t(exp_extra))) + exp_act) + shared_b;
}

inline NemoChonkVramPlan nemochonk_plan_vram(const GgufFile & g, const NemoChonkConfig & cfg, uint32_t context,
                                             bool with_mtp = false, bool use_prefill_int8 = false,
                                             uint64_t vram_budget_bytes = 0,
                                             NemoChonkDenseQuant dense_quant = NemoChonkDenseQuant::Off,
                                             int chunk_override = 0, bool mma = false,
                                             bool mxfp8_native = false) {
    NemoChonkVramPlan plan;
    plan.embed_on_host = (vram_budget_bytes == 0 || vram_budget_bytes <= kNemoChonkHostEmbdVramThreshold || true);
    plan.layer_non_expert_bytes.assign(size_t(cfg.n_layer), 0);
    plan.layer_expert_bytes.assign(size_t(cfg.n_layer), 0);
    plan.tok_embd_bytes = nemochonk_tensor_bytes_safe(g, nemochonk_tensor_name(cfg, -1, NemoChonkRole::TokenEmbd));
    bool any_bf16_dense = false;
    plan.head_bytes = nemochonk_dense_vram_bytes(g, nemochonk_tensor_name(cfg, -1, NemoChonkRole::Output),
                                                 nullptr, &any_bf16_dense, nullptr, nullptr, false, dense_quant, false, mma);
    uint64_t max_dq_b = 0;
    uint64_t max_i8_w_b = 0;
    uint64_t max_fp8_w_b = 0;
    uint64_t max_fp8_rows = 0;
    bool need_i8_slab = false;
    uint64_t * i8_w_ptr = use_prefill_int8 ? &max_i8_w_b : nullptr;
    bool * i8_slab_ptr = use_prefill_int8 ? &need_i8_slab : nullptr;

    const uint64_t kv_per_attn = uint64_t(context) *
                                 (uint64_t(cfg.n_kv_head) * uint64_t(cfg.head_dim) * 4u +  // K (BF16) + V (BF16)
                                  uint64_t(cfg.idx_head_dim) * 2u);                        // indexer K (BF16)
    const uint64_t state_per_gdp = uint64_t(cfg.gdp_n_head) * uint64_t(cfg.gdp_dk) * uint64_t(cfg.gdp_dv) * 4u +
                                   uint64_t(cfg.gdp_conv_k - 1) * uint64_t(cfg.gdp_conv_channels()) * 4u;

    for (int i = 0; i < cfg.n_layer; ++i) {
        const auto & lc = cfg.layers[size_t(i)];
        uint64_t dense = 0;
        auto add_m = [&](NemoChonkRole r) {
            dense += nemochonk_dense_vram_bytes(g, nemochonk_tensor_name(cfg, i, r),
                                                &max_dq_b, &any_bf16_dense, i8_w_ptr, i8_slab_ptr, false,
                                                dense_quant, nemochonk_role_is_dense_quant_sensitive(r), mma,
                                                mxfp8_native, &max_fp8_w_b, &max_fp8_rows);
        };
        auto add_v = [&](NemoChonkRole r) {
            dense += nemochonk_dense_vram_bytes(g, nemochonk_tensor_name(cfg, i, r),
                                                nullptr, nullptr, nullptr, nullptr, true);
        };
        add_v(NemoChonkRole::AttnNorm);
        add_v(NemoChonkRole::HcAttnRead);
        add_v(NemoChonkRole::HcAttnWrite);
        add_v(NemoChonkRole::HcAttnMix);
        add_m(NemoChonkRole::AttnQ);
        add_m(NemoChonkRole::AttnK);
        add_m(NemoChonkRole::AttnV);
        add_m(NemoChonkRole::AttnOut);
        if (lc.is_gdp) {
            add_m(NemoChonkRole::AttnGate);
            add_m(NemoChonkRole::SsmAlpha);
            add_m(NemoChonkRole::SsmBeta);
            add_v(NemoChonkRole::SsmA);
            add_v(NemoChonkRole::SsmDtBias);
            if (cfg.dialect == NemoChonkDialect::Maya) {
                add_v(NemoChonkRole::MayaQConv1d);
                add_v(NemoChonkRole::MayaKConv1d);
                add_v(NemoChonkRole::MayaVConv1d);
            } else {
                add_v(NemoChonkRole::SsmConv1d);
            }
            add_v(NemoChonkRole::SsmNorm);
            dense += state_per_gdp;
            plan.gdp_state_bytes += state_per_gdp;
        } else {
            add_v(NemoChonkRole::IdxQNormW);
            add_v(NemoChonkRole::IdxQNormB);
            add_v(NemoChonkRole::IdxKNormW);
            add_v(NemoChonkRole::IdxKNormB);
            add_m(NemoChonkRole::IdxAttnQB);
            add_m(NemoChonkRole::IdxAttnK);
            add_m(NemoChonkRole::IdxProj);
            dense += kv_per_attn;
            plan.kv_total_bytes += kv_per_attn;
        }
        if (lc.has_dense_ffn || lc.has_moe) {
            add_v(NemoChonkRole::FfnNorm);
            add_v(NemoChonkRole::HcFfnRead);
            add_v(NemoChonkRole::HcFfnWrite);
            add_v(NemoChonkRole::HcFfnMix);
        }
        if (lc.has_dense_ffn) {
            add_m(NemoChonkRole::FfnUp);
            add_m(NemoChonkRole::FfnDown);
        } else if (lc.has_moe) {
            add_v(NemoChonkRole::HcMoeRead);
            add_v(NemoChonkRole::FfnPreExpNorm);
            add_m(NemoChonkRole::FfnGateInp);
            add_v(NemoChonkRole::ExpProbsBias);
            add_m(NemoChonkRole::FfnLatentDown);
            add_m(NemoChonkRole::FfnLatentUp);
            add_v(NemoChonkRole::FfnRoutedNorm);
            if (cfg.n_expert_shared > 0) {
                add_m(NemoChonkRole::FfnUpShexp);
                add_m(NemoChonkRole::FfnDownShexp);
            }
            const auto itu = g.tensors.find(nemochonk_tensor_name(cfg, i, NemoChonkRole::FfnUpExps));
            const auto itd = g.tensors.find(nemochonk_tensor_name(cfg, i, NemoChonkRole::FfnDownExps));
            uint64_t slot_b = 0;
            LayerBankBytes bank_b;
            if (itu != g.tensors.end() && itd != g.tensors.end() && cfg.n_expert > 0) {
                bank_b = nemochonk_layer_bank(itu->second, itd->second, cfg);
                slot_b = bank_b.slot;
            }
            const uint64_t exp_b = bank_b.at(cfg.n_expert);
            plan.host_expert_bytes += slot_b * uint64_t(std::max(0, cfg.n_expert));
            plan.moe_bank.push_back(bank_b);
            plan.layer_expert_bytes[size_t(i)] = exp_b;
            plan.routed_expert_bytes += exp_b;
            plan.moe_slot_bytes.push_back(size_t(slot_b));
            plan.max_expert_slot_bytes = std::max(plan.max_expert_slot_bytes, slot_b);
        }
        plan.layer_non_expert_bytes[size_t(i)] = dense;
        plan.non_expert_bytes += dense;
    }
    const uint64_t C = std::min<uint64_t>(
        context, uint64_t(nemochonk_resolve_chunk(chunk_override, nemochonk_default_chunk(cfg.hidden), cfg.n_expert_used)));
    if (with_mtp && cfg.has_mtp && cfg.n_layer > 0) {
        const size_t last = size_t(cfg.n_layer - 1);
        uint64_t mtp_dense = kv_per_attn;
        auto add_mm = [&](NemoChonkRole r) {
            mtp_dense += nemochonk_dense_vram_bytes(g, nemochonk_mtp_tensor_name(cfg, r),
                                                    &max_dq_b, &any_bf16_dense, i8_w_ptr, i8_slab_ptr, false,
                                                    dense_quant, nemochonk_role_is_dense_quant_sensitive(r), mma,
                                                    mxfp8_native, &max_fp8_w_b, &max_fp8_rows);
        };
        auto add_mv = [&](NemoChonkRole r) {
            mtp_dense += nemochonk_dense_vram_bytes(g, nemochonk_mtp_tensor_name(cfg, r),
                                                    nullptr, nullptr, nullptr, nullptr, true);
        };
        add_mv(NemoChonkRole::MtpEnorm);
        add_mv(NemoChonkRole::MtpHnorm);
        add_mm(NemoChonkRole::MtpEhProj);
        add_mv(NemoChonkRole::MtpFinalNorm);
        add_mv(NemoChonkRole::AttnNorm);
        add_mm(NemoChonkRole::AttnQ);
        add_mm(NemoChonkRole::AttnK);
        add_mm(NemoChonkRole::AttnV);
        add_mm(NemoChonkRole::AttnOut);
        add_mv(NemoChonkRole::IdxQNormW);
        add_mv(NemoChonkRole::IdxQNormB);
        add_mv(NemoChonkRole::IdxKNormW);
        add_mv(NemoChonkRole::IdxKNormB);
        add_mm(NemoChonkRole::IdxAttnQB);
        add_mm(NemoChonkRole::IdxAttnK);
        add_mm(NemoChonkRole::IdxProj);
        add_mv(NemoChonkRole::FfnNorm);
        add_mv(NemoChonkRole::FfnPreExpNorm);
        add_mm(NemoChonkRole::FfnGateInp);
        add_mv(NemoChonkRole::ExpProbsBias);
        add_mm(NemoChonkRole::FfnLatentDown);
        add_mm(NemoChonkRole::FfnLatentUp);
        add_mv(NemoChonkRole::FfnRoutedNorm);
        if (cfg.n_expert_shared > 0) {
            add_mm(NemoChonkRole::FfnUpShexp);
            add_mm(NemoChonkRole::FfnDownShexp);
        }
        // MTP activation scratch (5 * chunk * H + 10 * H floats)
        const uint64_t mtp_scratch = (5u * C + 10u) * uint64_t(cfg.hidden) * 4u;
        mtp_dense += mtp_scratch;
        const auto itu = g.tensors.find(nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnUpExps));
        const auto itd = g.tensors.find(nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnDownExps));
        uint64_t slot_b = 0;
        LayerBankBytes bank_b;
        if (itu != g.tensors.end() && itd != g.tensors.end() && cfg.n_expert > 0) {
            bank_b = nemochonk_layer_bank(itu->second, itd->second, cfg);
            slot_b = bank_b.slot;
        }
        const uint64_t exp_b = bank_b.at(cfg.n_expert);
        plan.host_expert_bytes += slot_b * uint64_t(std::max(0, cfg.n_expert));
        plan.moe_bank.push_back(bank_b);
        plan.layer_non_expert_bytes[last] += mtp_dense;
        plan.non_expert_bytes += mtp_dense;
        plan.kv_total_bytes += kv_per_attn;
        plan.layer_expert_bytes[last] += exp_b;
        plan.mtp_expert_bytes = exp_b;
        plan.routed_expert_bytes += exp_b;
        plan.moe_slot_bytes.push_back(size_t(slot_b));
        plan.max_expert_slot_bytes = std::max(plan.max_expert_slot_bytes, slot_b);
    }
    // Per-rank activation scratch + dequant_half + transient scratch estimate (used for split fixed overhead).
    const uint64_t H = uint64_t(cfg.hidden);
    const uint64_t L = uint64_t(cfg.moe_latent_dim);
    const uint64_t K = uint64_t(std::max(1, cfg.n_expert_used));
    const uint64_t F_exp_max = uint64_t(std::max(1, cfg.max_ff_exp()));
    const uint64_t F_max = uint64_t(cfg.max_ff());
    const uint64_t qd_gdp = uint64_t(cfg.gdp_n_head) * uint64_t(cfg.gdp_dk);
    const uint64_t gdp_fused_w = qd_gdp + uint64_t(cfg.gdp_r) * (qd_gdp + uint64_t(cfg.gdp_inner)) +
                                 uint64_t(cfg.gdp_inner) + uint64_t(cfg.gdp_n_head) * uint64_t(1 + cfg.gdp_r);
    const uint64_t gdp_scr = C * (2u * (qd_gdp + uint64_t(cfg.gdp_r) * (qd_gdp + uint64_t(cfg.gdp_inner))) +
                                  2u * uint64_t(cfg.gdp_inner) + uint64_t(cfg.gdp_n_head) * uint64_t(1 + cfg.gdp_r)) * 4u;
    const uint64_t dsa_scr = C * (2u * uint64_t(cfg.n_head) * uint64_t(cfg.head_dim) +
                                  2u * uint64_t(cfg.head_dim) + H +
                                  uint64_t(cfg.idx_n_head + 2) * uint64_t(cfg.idx_head_dim)) * 4u;
    const uint64_t idx_scr = std::min<uint64_t>(C, 32u) * uint64_t(context) * 4u;
    const uint64_t layer_union = std::max({C * F_max * 4u, C * gdp_fused_w * 4u,
                                           C * K * F_exp_max * 2u});
    const uint64_t max_in_cols = std::max(2u * H, F_max);
    const uint64_t in_conv_b = C * max_in_cols * (any_bf16_dense ? 4u : 2u);
    const uint64_t core_scr = C * (8u * H + 2u * L + uint64_t(cfg.n_expert) + K) * 4u +
                              C * K * L * 2u + in_conv_b;
    uint64_t i8_scr = 0;
    if (use_prefill_int8 && max_i8_w_b > 0) {
        const uint64_t slab_b = need_i8_slab
                                    ? std::min(max_i8_w_b, std::max<uint64_t>(uint64_t(4) << 20, 128u * max_in_cols)) * 2u
                                    : 0u;
        i8_scr = max_i8_w_b + C * max_in_cols + (uint64_t(32) << 20) + slab_b;
    }
    // `mma` distinguishes CUDA cuBLASLt (unpacks packed weights into w8/mx_sw + 64 MiB workspace) from
    // non-MMA native MXFP8 backends that read packed weights directly and only allocate activation scratch.
    const uint64_t fp8_scr = mxfp8_native
        ? nemochonk_fp8_scratch_bytes(max_fp8_w_b, max_fp8_rows, C, max_in_cols, mma)
        : 0u;
    const uint64_t fitq2_scr = nemochonk_fitq2_scratch_bytes(g, cfg, C);
    plan.scratch_per_rank_bytes =
        core_scr + std::max(gdp_scr, dsa_scr) + idx_scr + layer_union + max_dq_b + i8_scr + fp8_scr + fitq2_scr;
    return plan;
}

// Pure planner helpers for DSA indexer score sizing & OOM-shrink guard (Rule 17 unit-tested on CPU).
inline size_t nemochonk_indexer_scores_elems(int n, int seq_len, uint32_t capacity, int chunk, int idx_chunk,
                                             bool lazy_kv) noexcept {
    if (n <= 0 || seq_len <= 0 || capacity == 0) return 0u;
    const size_t need = size_t(n) * size_t(seq_len);
    const size_t max_idx_rows = size_t(std::max(1, std::min(chunk, idx_chunk)));
    const size_t rows = (n == 1) ? 1u : std::max(size_t(n), max_idx_rows);
    const uint64_t target_seq = (lazy_kv && seq_len <= kNemoChonkLazyKvInitRows)
                                    ? std::min<uint64_t>(capacity, uint64_t(kNemoChonkLazyKvInitRows))
                                    : std::min<uint64_t>(capacity, uint64_t(seq_len) * 2u);
    return std::max(need, rows * size_t(target_seq));
}

inline size_t nemochonk_indexer_shrink_keep(size_t bank_keep_free, size_t min_decode_reserve) noexcept {
    // Cap at 64 MiB (matching super-window transient borrow pad) so transient prefill buffers never trigger
    // false permanent expert-bank shrinks while genuine VRAM pressure still shrinks cleanly before OOM.
    return std::min(std::max(bank_keep_free, min_decode_reserve), size_t(64) << 20);
}

// Shrink built MoE banks until `target_free` bytes are available: preserve per-layer full-context floors
// (`moe_floor_slots`) first, then fall back to the uniform lazy-KV floor if still short.
template <class FreeBytesFn, class ShrinkFn>
inline void nemochonk_shrink_banks_to_free(size_t target_free, const std::vector<int> & moe_floor_slots,
                                           int uniform_floor, FreeBytesFn && free_bytes, ShrinkFn && shrink) {
    const size_t fr = free_bytes();
    if (fr >= target_free) return;
    shrink(target_free - fr, moe_floor_slots, uniform_floor, true);
    const size_t fr2 = free_bytes();
    if (fr2 < target_free) shrink(target_free - fr2, uniform_floor, true);
}

inline constexpr uint64_t nemochonk_mul_div_u64(uint64_t x, uint64_t num, uint64_t den) noexcept {
    return (x / den) * num + ((x % den) * num) / den;
}

// Whether the model cannot coexist cleanly in OS page cache alongside a 60%-capped HostExpertTier
// (lifting the auto HostTier cap from 60% to 84% with O_DIRECT / 75% without, while keeping reserve_bytes free).
inline constexpr bool nemochonk_host_tier_high_cap(uint64_t model_experts_bytes, uint64_t model_total_bytes,
                                                   uint64_t host_total_ram) noexcept {
    if (host_total_ram == 0) return false;
    return model_total_bytes > host_total_ram || model_experts_bytes > nemochonk_mul_div_u64(host_total_ram, 3u, 5u);
}

// The host tier's smallest useful chunk count. Blocks go to the slot size classes by the experts missing in VRAM; a class
// whose layers are all in VRAM (an MTP layer of its own size, #382) can round to zero blocks per chunk, which reads as
// "never viable" and switched the whole tier off. The by-bytes split (`even`) gives every class blocks, so it stands then.
inline int nemochonk_tier_min_chunks(int even, int by_missing) {
    return by_missing == std::numeric_limits<int>::max() ? even : by_missing;
}

// The ranks of a layer split each name a position of a kept conversation. To save: the smallest one, all ranks have room for
// it. To resume: only a position every rank holds, else 0 (the prompt is read again).
inline uint32_t nemochonk_agree_park_pos(const std::vector<uint32_t> & all, bool smallest) {
    if (all.empty()) return 0;
    const auto [lo, hi] = std::minmax_element(all.begin(), all.end());
    return smallest || *lo == *hi ? *lo : 0;
}

// Host RAM for parked conversations (prompt cache): what they hold plus half of what is free above `floor`, at most
// min(RAM / 4, 16 GiB). `tier_floor` is the free RAM below which the pinned expert tier gives chunks back (0: no tier).
// 512 MiB stay allowed while 2 GiB remain free. A fixed 512 MiB was the cap: Flash 422B takes 15 KiB per token, so no
// conversation above about 34K tokens was ever kept and every turn after a switch read its whole prompt again.
inline uint64_t nemochonk_park_budget(uint64_t held, uint64_t free_bytes, uint64_t host_ram, uint64_t tier_floor) {
    constexpr uint64_t kGiB = uint64_t(1) << 30;
    const uint64_t floor = std::max(2 * kGiB, tier_floor);
    const uint64_t extra = free_bytes > floor ? (free_bytes - floor) / 2 : 0;
    const uint64_t cap = std::max(kGiB / 2, std::min(host_ram / 4, 16 * kGiB));
    const uint64_t base = free_bytes > 2 * kGiB ? std::min(kGiB / 2, held + (free_bytes - 2 * kGiB)) : 0;
    return std::min(cap, std::max(held + extra, base));
}

// Pinned host expert-tier plan for NemoChonk: the shared plan_host_tier() policy with its defaults, as DeepSeek-V4.1
// uses it. For models larger than RAM (high_cap) the reserve is computed from host RAM (9 %) and the auto cap is 84 %,
// so MemAvailable after load stays above OS / memguard floors; the earlier 88 % cap with a 7.85 GiB reserve pinned
// 110 GiB on a 125 GiB host and left < 10 GiB (Flash 422B MXFP4_MOE on .11, killed by the host memguard, 12-21).
inline std::pair<size_t, size_t> nemochonk_host_tier_reserve_bounds(size_t host_total, bool high_cap) noexcept {
    const size_t max_reserve = high_cap ? (size_t(8) << 30) : (size_t(5) << 30);
    const size_t min_reserve = high_cap ? std::clamp(host_total / 16u, size_t(4) << 30, max_reserve) : (size_t(4) << 30);
    return {min_reserve, max_reserve};
}

inline HostTierPlan nemochonk_plan_host_tier(size_t host_avail, size_t host_total, size_t rank_experts_bytes,
                                             size_t model_experts_bytes, int local_ranks, int world_ranks,
                                             size_t min_bytes, size_t chunk_bytes, size_t pt_bytes_per_gib,
                                             bool high_cap, HostTierEnv env = {}, bool wsl = false,
                                             double rank_tier_weight = 0.0, double total_tier_weight = 0.0,
                                             bool direct_io_supported = true,
                                             std::optional<size_t> rank_budget_override = std::nullopt) {
    const auto [min_reserve, max_reserve] = nemochonk_host_tier_reserve_bounds(host_total, high_cap);
    return plan_host_tier(host_avail, host_total, rank_experts_bytes, model_experts_bytes, local_ranks, world_ranks,
                          min_bytes, chunk_bytes, min_reserve, max_reserve, pt_bytes_per_gib, env, wsl,
                          rank_tier_weight, total_tier_weight, 0, direct_io_supported, high_cap,
                          84u, true, rank_budget_override);
}

// Shared Linux THP defrag/buddyinfo policy aliases (canonical definitions in host_pinned_chunk.hpp).
using NemoChonkThpDefrag = HostThpDefrag;

inline constexpr NemoChonkThpDefrag nemochonk_parse_thp_defrag(std::string_view text) noexcept {
    return host_parse_thp_defrag(text);
}

inline constexpr bool nemochonk_parse_thp_sync_defrag(std::string_view text) noexcept {
    return host_parse_thp_sync_defrag(text);
}

inline std::optional<uint64_t> nemochonk_parse_buddyinfo_thp_bytes(
    std::string_view text, uint64_t page_bytes = 4096u,
    uint64_t thp_bytes = kHostThpPageBytes) noexcept {
    return host_parse_buddyinfo_thp_bytes(text, page_bytes, thp_bytes);
}

inline constexpr bool nemochonk_should_use_thp(uint64_t chunk_bytes, uint64_t reserve_bytes,
                                               uint64_t host_avail_bytes, uint64_t host_total_bytes,
                                               bool sync_defrag,
                                               std::optional<uint64_t> free_thp_bytes = std::nullopt,
                                               uint64_t thp_bytes = kHostThpPageBytes) noexcept {
    return host_should_use_thp_chunk(chunk_bytes, reserve_bytes, host_avail_bytes, host_total_bytes,
                                     sync_defrag, free_thp_bytes, thp_bytes);
}

// Split-time estimate of usable HostTier bytes for NemoChonk multi-GPU spill classification,
// honoring TQLLM_HOST_TIER and TQLLM_HOST_TIER_RESERVE before layer bounds are chosen.
inline size_t nemochonk_est_host_tier_bytes(size_t host_avail, double cap_frac, HostTierEnv env = {}) noexcept {
    if (env.mode == HostTierEnv::Off || !host_avail) return 0u;
    const size_t after_res = env.reserve_bytes > 0
                                 ? (host_avail > env.reserve_bytes ? (host_avail - env.reserve_bytes) : 0u)
                                 : host_avail;
    if (env.mode == HostTierEnv::CapGiB) return std::min(after_res, env.cap_bytes);
    return std::min(after_res, size_t(double(host_avail) * cap_frac));
}

// Available-RAM reserve floor used when attaching elastic HostTier chunks:
// - Multi-rank hosts (`local_ranks > 1`) enforce at least 2.5 GiB per local rank in auto reserve mode so
//   post-startup prompt buffers (`avail_host = host_avail / local_ranks`) keep super-window headroom on
//   3-4 GPU 64 GiB hosts without raising the floor on 2-GPU 128 GiB hosts where `reserve_bytes` already
//   exceeds 5 GiB. When `explicit_reserve` is true (`TQLLM_HOST_TIER_RESERVE`), the requested `reserve_bytes`
//   is used directly without the 2.5 GiB/rank floor while downstream-rank headroom and hysteresis stay intact.
// - Post-startup (drain_idle): 1-chunk hysteresis above the floor to prevent oscillation.
// - First fit on upstream multi-GPU ranks (`rem_downstream > 0`): leaves each downstream local rank its
//   minimum viable chunk floor plus 1 chunk of headroom.
// - First fit on single-GPU or the final local rank (`rem_downstream == 0`): exact floor
//   (attach loop itself still checks `avail >= floor + chunk_bytes`).
inline constexpr size_t nemochonk_host_tier_attach_reserve(
    size_t reserve_bytes, size_t chunk_bytes, bool fitted_once,
    size_t rem_downstream, int min_viable_chunks, size_t local_ranks = 1u,
    bool explicit_reserve = false) noexcept {
    if (chunk_bytes == 0u) return reserve_bytes;
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    constexpr size_t kPromptHeadroomPerRank = size_t(2560) << 20;  // 2.5 GiB per local rank
    size_t floor_bytes = reserve_bytes;
    if (!explicit_reserve && local_ranks > 1u) {
        const size_t rank_floor = (local_ranks > kMax / kPromptHeadroomPerRank)
                                      ? kMax
                                      : (local_ranks * kPromptHeadroomPerRank);
        if (rank_floor > floor_bytes) floor_bytes = rank_floor;
    }
    size_t extra_chunks = 0u;
    if (fitted_once) {
        extra_chunks = 1u;
    } else if (rem_downstream > 0u) {
        const size_t per_down = size_t(min_viable_chunks > 0 ? min_viable_chunks : 0) + 1u;
        if (per_down > kMax / rem_downstream) return kMax;
        extra_chunks = rem_downstream * per_down;
    }
    if (extra_chunks == 0u) return floor_bytes;
    if (extra_chunks > (kMax - floor_bytes) / chunk_bytes) return kMax;
    return floor_bytes + extra_chunks * chunk_bytes;
}

// Whether VRAM covers < 60% of a rank's routed experts (heavy HostTier RAM offload):
// - Keeps layer-outer super-window prefill active (avoiding M-fold PCIe/CPU expert re-transfers).
// - Uses Tier-1 cumulative MTP probability gating even at 0% NVMe spill (avoiding wasted CPU-lane drafts).
inline constexpr bool nemochonk_heavy_ram_offload(uint64_t vram_bytes, uint64_t total_expert_bytes) noexcept {
    if (total_expert_bytes == 0) return false;
    return vram_bytes < nemochonk_mul_div_u64(total_expert_bytes, 3u, 5u);
}

// Classify rank decode-offload regime for adaptive MTP drafting (strictly ordered for cross-rank std::max):
//   0 = VRAM-heavy residency (no scan bypass AND >= 60% of experts resident in VRAM, or no HostTier)
//   1 = full-RAM heavy CPU-lane offload (no scan bypass AND < 60% VRAM coverage, 0% NVMe spill)
//   2 = light partial-RAM NVMe spill (scan bypass AND >= 75% VRAM+RAM coverage)
//   3 = deep NVMe spill (scan bypass AND < 75% VRAM+RAM coverage, frequent NVMe misses)
inline constexpr int nemochonk_nvme_spill_tier(bool scan_bypass, uint64_t covered_bytes,
                                               uint64_t total_expert_bytes,
                                               uint64_t vram_bytes = 0,
                                               bool host_tier_active = false) noexcept {
    if (!scan_bypass) {
        if (host_tier_active && nemochonk_heavy_ram_offload(vram_bytes, total_expert_bytes)) return 1;
        return 0;
    }
    if (total_expert_bytes > 0 && covered_bytes >= nemochonk_mul_div_u64(total_expert_bytes, 3u, 4u))
        return 2;
    return 3;
}

inline constexpr float nemochonk_mtp_draft_tau_tier(int d, int spill_tier) noexcept {
    // Rows:
    //   0 = VRAM-heavy (step prob)
    //   1 = full-RAM heavy CPU-lane (cum prob: softer d=0 captures sunk catch-up; higher d>=1 covers rollout+trunk)
    //   2 = light partial-RAM NVMe spill (>=75% cov, cum prob)
    //   3 = deep NVMe spill (<75% cov, cum prob)
    constexpr float kTau[4][5] = {
        {0.00f, 0.35f, 0.50f, 0.65f, 0.65f},
        {0.40f, 0.58f, 0.64f, 0.68f, 0.70f},
        {0.55f, 0.60f, 0.64f, 0.68f, 0.71f},
        {0.62f, 0.66f, 0.68f, 0.70f, 0.72f},
    };
    const int tier = (spill_tier <= 0) ? 0 : (spill_tier >= 3 ? 3 : spill_tier);
    const int idx = (d <= 0) ? 0 : (d >= 4 ? 4 : d);
    return kTau[tier][idx];
}

inline constexpr float nemochonk_mtp_draft_tau(int d, bool nvme_spill) noexcept {
    return nemochonk_mtp_draft_tau_tier(d, nvme_spill ? 3 : 0);
}

inline constexpr bool nemochonk_mtp_should_continue_tier(int d, float cum_prob, float step_prob,
                                                         bool adaptive_tau, int spill_tier) noexcept {
    if (!adaptive_tau) return true;
    const float tau = nemochonk_mtp_draft_tau_tier(d, spill_tier);
    return (spill_tier > 0) ? (cum_prob >= tau) : (step_prob >= tau);
}

// Post-rollout keep gate for d >= 1 after run_mtp_layer + lm_head already ran:
//   - Tier 0 / non-adaptive: always keep.
//   - Tier 1 (full-RAM CPU-lane): MTP rollout cost is sunk, so keep if cum_prob beats trunk-only d=0 break-even.
//   - Tier 2/3 (NVMe spill): keep only if cum_prob meets the depth tau (avoids expensive NVMe trunk misses).
inline constexpr bool nemochonk_mtp_keep_after_rollout_tier(int d, float cum_prob,
                                                            bool adaptive_tau, int spill_tier) noexcept {
    if (!adaptive_tau || spill_tier <= 0) return true;
    return cum_prob >= nemochonk_mtp_draft_tau_tier(spill_tier == 1 ? 0 : d, spill_tier);
}

inline constexpr bool nemochonk_mtp_should_continue(int d, float cum_prob, float step_prob,
                                                    bool adaptive_tau, bool nvme_spill) noexcept {
    return nemochonk_mtp_should_continue_tier(d, cum_prob, step_prob, adaptive_tau, nvme_spill ? 3 : 0);
}

inline constexpr int nemochonk_mtp_max_depth(int limit, bool nvme_spill) noexcept {
    return nvme_spill ? std::min(limit, 6) : limit;
}

inline constexpr double nemochonk_mtp_vram_spread(bool expect_nvme_spill, bool fitq2_experts = true) noexcept {
    return expect_nvme_spill ? (fitq2_experts ? 3.75 : 3.4) : 1.6;
}

// Per-layer split weights for `--split layer`: balances dense + KV + proportional expert share across ranks.
inline std::vector<uint64_t> nemochonk_split_costs(const NemoChonkVramPlan & plan, uint64_t total_free_budget = 0,
                                                   double mtp_spread = 1.6) {
    const size_t n_layer = plan.layer_non_expert_bytes.size();
    const uint64_t fixed = plan.non_expert_bytes;
    double exp_frac = 1.0;
    if (total_free_budget > fixed && plan.routed_expert_bytes > 0) {
        exp_frac = std::clamp(double(total_free_budget - fixed) / double(plan.routed_expert_bytes), 0.15, 1.0);
    } else if (total_free_budget > 0 && total_free_budget <= fixed) {
        exp_frac = 0.15;
    }
    std::vector<uint64_t> costs(n_layer, 1u);
    for (size_t i = 0; i < n_layer; ++i) {
        double exp_share = double(plan.layer_expert_bytes[i]) * exp_frac;
        if (i + 1 == n_layer && plan.mtp_expert_bytes > 0) {
            const double trunk_b = double(plan.layer_expert_bytes[i] - plan.mtp_expert_bytes);
            exp_share = trunk_b * exp_frac + double(plan.mtp_expert_bytes) * std::min(1.0, exp_frac * mtp_spread);
        }
        const uint64_t c = plan.layer_non_expert_bytes[i] + uint64_t(exp_share);
        costs[i] = std::max<uint64_t>(c, 1u);
    }
    return costs;
}

inline constexpr int kNemoChonkCpuSmallMax = 16;  // decode/verify + small incremental prefill CPU-lane threshold
inline constexpr int kNemoChonkSuperMaxPartialRam = 32768;
inline constexpr int kNemoChonkSuperMinSingleChunk = 64;  // full-RAM heavy-offload single-chunk threshold
inline constexpr int kNemoChonkSuperMinSingleChunkNvme = kNemoChonkCpuSmallMax + 1;  // NVMe-spill single-chunk threshold

// Shortest prompt a single-chunk super-window takes. The window streams cold experts past the RAM tier, so the answer
// reads them from disk again: only FITQ 2.0 experts start below 64 tokens.
inline constexpr int nemochonk_super_min_single_chunk(bool fitq2_experts, bool nvme_spill) noexcept {
    return fitq2_experts && nvme_spill ? kNemoChonkSuperMinSingleChunkNvme : kNemoChonkSuperMinSingleChunk;
}

// Transient GPU VRAM required for a layer-outer super-window of `tokens` tokens with sub-batch `batch_cap`:
// whole_lat_h [tokens, L] FP16 + whole_lat_acc [tokens, L] FP32 + whole_weights [tokens, K] FP32 +
// d_batch_xh [batch_cap, L] FP16 + quad-buffered metadata (counts[E], groups[E * chunk], gather/scatter[2 * batch_cap]).
inline uint64_t nemochonk_super_prefill_dev_bytes(int tokens, int latent_dim, int top_k, int batch_cap,
                                                  int n_expert = 512, int chunk = 512) {
    if (tokens <= 0 || latent_dim <= 0 || top_k <= 0 || batch_cap <= 0) return 0;
    const uint64_t t = uint64_t(tokens), L = uint64_t(latent_dim), K = uint64_t(top_k), B = uint64_t(batch_cap);
    const uint64_t E = uint64_t(std::max(0, n_expert));
    const uint64_t C = uint64_t(std::max(0, chunk));
    const uint64_t meta_b = 4u * (E + E * C + 2u * B) * 4u;
    return t * (L * 6u + K * 4u) + B * L * 2u + meta_b + (uint64_t(4) << 20);
}

// Transient host RAM required for a layer-outer super-window of `tokens` tokens:
// - Standard mode (`!in_vram_streams`): h_host [tokens, hc_mult, hidden] FP32 + pinned_ids [tokens, K] int
//   + 4-slot pinned staging ring + optional NVMe ring.
// - In-VRAM single-chunk mode (`in_vram_streams`): pinned_ids [tokens, K] int + metadata slack + optional NVMe ring
//   (all `W <= chunk` tokens stay resident in GPU `streams_buf` with zero stream D2H/H2D bounce).
inline uint64_t nemochonk_super_prefill_host_bytes(int tokens, int hidden, int hc_mult, int top_k, int chunk = 512,
                                                   uint64_t nvme_stage_bytes = 0, bool in_vram_streams = false) {
    if (tokens <= 0 || hidden <= 0 || hc_mult <= 0 || top_k <= 0) return 0;
    const uint64_t t = uint64_t(tokens);
    const uint64_t base = in_vram_streams
        ? (t * uint64_t(top_k) * 4u + (uint64_t(16) << 20))
        : (t * (uint64_t(hc_mult) * uint64_t(hidden) * 4u + uint64_t(top_k) * 4u) +
           4u * uint64_t(std::max(1, chunk)) * uint64_t(hc_mult) * uint64_t(hidden) * 4u +
           (uint64_t(16) << 20));
    return (nvme_stage_bytes > std::numeric_limits<uint64_t>::max() - base)
               ? std::numeric_limits<uint64_t>::max()
               : (base + nvme_stage_bytes);
}

// Pick the largest layer-outer super-window in [chunk + 1 .. min(total, max_win)] that fits within
// free VRAM (leaving >= 256 MiB spare) and available host RAM (leaving >= 512 MiB/rank spare).
// When `allow_single_chunk` is true (NVMe-spill models), also allows single-chunk windows in
// [kNemoChonkSuperMinSingleChunk .. chunk] so incremental prefills reuse the 3-stage async NVMe pipeline
// while staying resident in GPU `streams_buf` (`single_chunk_in_vram = true`).
// For 2-chunk prompts (chunk < total < 2 * chunk), only the full `total` window avoids a second pass.
// `shared_floor` > 0: GPU and CPU share one memory (GB10), so both parts must fit in it together, above that floor.
// Returns 0 if chunked prefill should be used instead.
inline int nemochonk_choose_super_window(int total, int chunk, int max_win,
                                         int hidden, int hc_mult, int latent_dim, int top_k,
                                         uint64_t free_vram, uint64_t avail_host_ram,
                                         int n_expert = 512, uint64_t nvme_stage_bytes = 0,
                                         bool allow_single_chunk = false,
                                         bool single_chunk_in_vram = true, uint64_t shared_floor = 0) {
    if (chunk <= 0 || total <= 0 || max_win <= 0) return 0;
    constexpr uint64_t kVramSpare = uint64_t(256) << 20;
    constexpr uint64_t kHostSpare = uint64_t(512) << 20;
    if (free_vram <= kVramSpare || avail_host_ram <= kHostSpare) return 0;
    const uint64_t v_lim = free_vram - kVramSpare;
    const uint64_t h_lim = avail_host_ram - kHostSpare;
    const uint64_t one_pool = std::min(free_vram, avail_host_ram);
    const uint64_t both_lim = one_pool > shared_floor ? one_pool - shared_floor : 0;
    const auto room = [&](uint64_t dev, uint64_t host) {
        return dev <= v_lim && host <= h_lim && (!shared_floor || (dev <= both_lim && host <= both_lim - dev));
    };
    if (total <= chunk) {
        if (!allow_single_chunk || total < kNemoChonkSuperMinSingleChunkNvme || total > max_win) return 0;
        const int batch_cap = total * std::max(1, top_k);
        const uint64_t dev_need = nemochonk_super_prefill_dev_bytes(total, latent_dim, top_k, batch_cap, n_expert, total);
        const uint64_t host_need = nemochonk_super_prefill_host_bytes(
            total, hidden, hc_mult, top_k, total, nvme_stage_bytes, single_chunk_in_vram);
        return room(dev_need, host_need) ? total : 0;
    }
    if (max_win <= chunk) return 0;
    const int capped = std::min(total, max_win);
    const int batch_cap = chunk * std::max(1, top_k);
    auto fits = [&](int w) {
        return room(nemochonk_super_prefill_dev_bytes(w, latent_dim, top_k, batch_cap, n_expert, chunk),
                    nemochonk_super_prefill_host_bytes(w, hidden, hc_mult, top_k, chunk, nvme_stage_bytes));
    };
    const auto w = largest_prefill_window(capped, chunk, [&](int n) { return fits(n) ? std::optional(n) : std::nullopt; });
    return w ? *w : 0;
}

inline constexpr int kNemoChonkSuperPipelineMinTokens = 16384;
inline constexpr int kNemoChonkSuperPipelineMaxPasses = 6;

// Break-even token count where splitting a warm multi-GPU super-window into 2 pipelined passes beats 1 serial pass,
// scaled by the cluster's minimum VRAM+HostTier expert coverage percentage:
// - 100% (full RAM, 0% NVMe spill): PCIe-only fixed sweep cost breaks even at 8K tokens.
// - 70..99% (high-coverage partial-RAM): light NVMe spill breaks even at 10K tokens (2 passes 10K..30K, 3 passes 31K+).
// - 50..69% (moderate/tight partial-RAM): conservative 16K break-even.
// - <50% (deep NVMe spill): 0 (disable optional pipeline splitting).
inline constexpr int nemochonk_super_pipeline_min_tokens(int min_cov_pct) noexcept {
    if (min_cov_pct >= 100) return 8192;
    if (min_cov_pct >= 70) return 10240;
    if (min_cov_pct >= 50) return kNemoChonkSuperPipelineMinTokens;
    return 0;
}

// Plan balanced super-window pass widths covering `total` tokens, each <= `agreed_cap`:
// - Single-chunk (`total <= chunk`): `{total}`.
// - Unavoidable multi-pass (`total > agreed_cap`): at least `ceil(n_sub / max_sub)` chunk-aligned balanced passes
//   executed inside one super-window allocation (eliminates lopsided tails and inter-pass barriers on 2+ GPUs).
// - Warm multi-GPU (`world_ranks >= 2 && all_warm && pipeline_min_tokens > 0`): picks the pipeline-optimal pass count
//   P* minimizing `((P + R - 1) / P) * total + (P - 1) * (pipeline_min_tokens / 2)`, advancing from P to P + 1 while
//   `2 * (world_ranks - 1) * total >= P * (P + 1) * pipeline_min_tokens` (capped at `kNemoChonkSuperPipelineMaxPasses`
//   and preserving healthy per-pass widths).
inline std::vector<int> nemochonk_plan_super_passes(int total, int chunk, int agreed_cap,
                                                    int world_ranks, bool all_warm,
                                                    int pipeline_min_tokens = kNemoChonkSuperPipelineMinTokens) {
    if (total <= 0 || chunk <= 0 || agreed_cap <= 0) return {};
    if (total <= chunk) return (agreed_cap >= total) ? std::vector<int>{total} : std::vector<int>{};
    if (agreed_cap <= chunk) return {};
    const int n_sub = 1 + (total - 1) / chunk;
    const int max_sub = std::max(1, agreed_cap / chunk);
    int n_passes = (total > agreed_cap) ? std::max(2, 1 + (n_sub - 1) / max_sub) : 1;
    if (world_ranks >= 2 && all_warm && pipeline_min_tokens > 0) {
        constexpr int kMinPassTok = 2048;
        const int min_pass_tok = std::max(chunk, std::min(kMinPassTok, pipeline_min_tokens / 2));
        const int max_opt = std::min({kNemoChonkSuperPipelineMaxPasses, n_sub, std::max(1, total / min_pass_tok)});
        const int64_t lhs = 2 * int64_t(world_ranks - 1) * int64_t(total);
        for (int p = 1; p < max_opt && lhs >= int64_t(p) * (p + 1) * int64_t(pipeline_min_tokens); ++p) {
            n_passes = std::max(n_passes, p + 1);
        }
    }
    if (n_passes == 1) return {total};
    std::vector<int> passes;
    passes.reserve(size_t(n_passes));
    int rem_tok = total;
    int rem_sub = n_sub;
    for (int p = 0; p < n_passes; ++p) {
        const int left_p = n_passes - p;
        if (left_p == 1) {
            passes.push_back(rem_tok);
            break;
        }
        int take_sub = std::clamp(1 + (rem_sub - 1) / left_p, 1, max_sub);
        int take_tok = take_sub * chunk;
        if (left_p == 2 && rem_tok - take_tok < chunk && take_sub > 1 &&
            int64_t(rem_tok - (take_sub - 1) * chunk) <= int64_t(agreed_cap)) {
            --take_sub;
            take_tok = take_sub * chunk;
        }
        take_tok = std::min(take_tok, rem_tok - (left_p - 1));
        passes.push_back(take_tok);
        rem_tok -= take_tok;
        rem_sub = 1 + (rem_tok - 1) / chunk;
    }
    return passes;
}

// Deterministic Pass-B wave schedule interleaving RAM scratch waves (`0`) and NVMe waves (`1`)
// without polling ReadPool completion (`read_into_done()`). Keeps the FP32 accumulation order and
// HostTier admission sequence invariant to drive latency while hiding every non-pre NVMe wave behind
// evenly distributed RAM scratch waves.
// - `n_pre` (0..2) Pass-A pre-waves occupy the front of `nvme_waves`; `n_rem = n_nvme - n_pre` read in Pass B.
// - When `n_rem > 0`, drain `n_pre` pre-waves first to free their staging slots (starting with 1 RAM wave
//   when `n_pre == 1 && n_scr > 0` so `waves.begin()` overlaps `run_res_lot()` while pre-wave 0 finishes),
//   then spread remaining RAM waves evenly across the `n_rem` gaps immediately before each remaining NVMe wave.
// - When `n_rem == 0`, place RAM waves between pre-wave 0 and 1 (if `n_pre == 2`) or before pre-wave 0
//   (if `n_pre == 1`) so any in-flight Pass-A pre-wave overlaps RAM waves deterministically.
inline std::vector<uint8_t> nemochonk_plan_super_pass_b_waves(size_t n_pre, size_t n_nvme, size_t n_scr) {
    if (n_pre > n_nvme) n_pre = n_nvme;
    const size_t n_rem = n_nvme - n_pre;
    std::vector<uint8_t> plan(n_nvme + n_scr, 0u);
    if (n_rem == 0) {
        if (n_pre == 2) {
            plan[0] = 1u;
            plan[n_scr + 1u] = 1u;
        } else {
            for (size_t i = 0; i < n_pre; ++i) plan[n_scr + i] = 1u;
        }
        return plan;
    }
    size_t pos = 0;
    size_t scr_rem = n_scr;
    if (n_pre == 1 && scr_rem > 0) {
        ++pos;
        --scr_rem;
    }
    for (size_t i = 0; i < n_pre; ++i) plan[pos++] = 1u;
    const size_t q = scr_rem / n_rem;
    const size_t r = scr_rem % n_rem;
    for (size_t g = 0; g < n_rem; ++g) {
        pos += q + (g < r ? 1u : 0u);
        plan[pos++] = 1u;
    }
    return plan;
}

// Deterministic byte budget for deferred async VRAM promotions (`flush_deferred_async_promotes`).
// On single-GPU (or zero slot size), returns 1 so `promote_async_batch` admits at most one valid
// candidate. On multi-GPU, caps promotions to the deterministic peer cap and caller's `max_promotes`.
inline size_t nemochonk_deferred_async_promote_bytes(bool multi_gpu, bool fitq2_scan_bypass_only,
                                                     bool partial_ram, size_t max_slot_bytes,
                                                     int max_promotes = 0) noexcept {
    if (!multi_gpu || max_slot_bytes == 0u) return size_t(1);
    size_t cap = fitq2_scan_bypass_only ? 1u : (partial_ram ? 3u : 2u);
    if (max_promotes > 0) cap = std::min(cap, size_t(max_promotes));
    return cap * max_slot_bytes;
}

// Per-rank snapshot for closed-loop cross-rank HostExpertTier RAM rebalancing on multi-GPU `--split layer`.
struct NemoChonkRebalanceRank {
    int32_t attached = 0;
    int32_t max_chunks = 0;
    int32_t min_viable = 0;
    uint64_t decode_misses = 0;
    uint64_t chunk_bytes = 0;
    uint64_t vram_free = 0;
    uint64_t vram_keep = 0;
};

// Decaying per-step chunk shift cap (12 -> 6 -> 3 -> 2) so successive multi-rank HostExpertTier
// rebalance steps converge smoothly instead of oscillating +/-12 chunks (~6 GiB) between ranks.
inline constexpr int nemochonk_rebalance_max_shift(int step) noexcept {
    const int s = (step <= 0) ? 0 : (step >= 3 ? 3 : step);
    return std::max(2, 12 >> s);
}

// Plan a single damped cross-rank HostExpertTier chunk transfer (zero net RAM growth) from the most
// over-provisioned rank (ram_share > miss_share) to the most miss-heavy rank (miss_share > ram_share).
// Under Zipf/power-law miss curves M_i ~ C_i * R_i^(-alpha), minimizing sum_i M_i has equilibrium
// M_i / R_i = const (miss_share == ram_share); step gain 0.35 keeps Jacobian |1 - 0.35*(1 + alpha)| < 1
// even across steep cache knees (alpha up to 4.5).
// Returns per-rank chunk deltas (negative = donor detaches, positive = receiver attaches; all zeros = no-op).
inline std::vector<int> nemochonk_plan_host_tier_rebalance(const std::vector<NemoChonkRebalanceRank> & ranks,
                                                           int max_shift_chunks = 12,
                                                           uint64_t min_total_misses = 400) {
    std::vector<int> out(ranks.size(), 0);
    if (ranks.size() < 2u || max_shift_chunks < 2) return out;

    uint64_t total_misses = 0;
    uint64_t total_ram = 0;
    for (const auto & r : ranks) {
        if (r.attached < 0 || r.max_chunks < r.attached) return out;
        if (r.attached > 0 && r.chunk_bytes == 0) return out;
        if (r.decode_misses > std::numeric_limits<uint64_t>::max() - total_misses) return out;
        total_misses += r.decode_misses;
        if (r.chunk_bytes > 0 && uint64_t(r.attached) > std::numeric_limits<uint64_t>::max() / r.chunk_bytes) return out;
        const uint64_t rb = uint64_t(r.attached) * r.chunk_bytes;
        if (rb > std::numeric_limits<uint64_t>::max() - total_ram) return out;
        total_ram += rb;
    }
    if (total_misses < min_total_misses || total_ram == 0) return out;

    constexpr uint64_t kVramPtSpare = uint64_t(64) << 20;
    auto vram_pt_cap = [&](const NemoChonkRebalanceRank & r) -> int {
        if (r.chunk_bytes == 0) return 0;
        if (r.vram_keep > std::numeric_limits<uint64_t>::max() - kVramPtSpare) return 0;
        const uint64_t floor_b = r.vram_keep + kVramPtSpare;
        if (r.vram_free <= floor_b) return 0;
        // ~4 MiB CUDA host-mapping page-table VRAM per GiB of pinned host tier (min 1 MiB/chunk).
        const uint64_t pt_per_chunk = std::max<uint64_t>(uint64_t(1) << 20, r.chunk_bytes / 256u + ((r.chunk_bytes % 256u) != 0u ? 1u : 0u));
        const uint64_t cap = (r.vram_free - floor_b) / pt_per_chunk;
        return int(std::min<uint64_t>(cap, uint64_t(std::numeric_limits<int>::max())));
    };
    auto donor_floor = [](const NemoChonkRebalanceRank & r) -> int {
        return std::max(std::max(1, int(r.min_viable)), int(r.attached / 3));
    };

    auto plan_with_min = [&](int min_ch) -> std::vector<int> {
        std::vector<int> res(ranks.size(), 0);
        std::vector<std::pair<double, int>> hot_order;
        for (size_t i = 0; i < ranks.size(); ++i) {
            const auto & r = ranks[i];
            const double gap = double(r.decode_misses) / double(total_misses) -
                               double(uint64_t(r.attached) * r.chunk_bytes) / double(total_ram);
            if (r.chunk_bytes > 0 && (r.max_chunks - r.attached) >= min_ch && vram_pt_cap(r) >= min_ch && gap >= 0.08 - 1e-9) {
                hot_order.push_back({gap, int(i)});
            }
        }
        std::stable_sort(hot_order.begin(), hot_order.end(),
                         [](const auto & a, const auto & b) { return a.first > b.first; });
        for (const auto & [hot_gap, hot] : hot_order) {
            const auto & rh = ranks[size_t(hot)];
            const int recv_cap = std::min({max_shift_chunks, int(rh.max_chunks - rh.attached), vram_pt_cap(rh)});
            int cold = -1;
            double cold_surplus = 0.0;
            uint64_t cold_max_recv = 0;
            for (size_t i = 0; i < ranks.size(); ++i) {
                if (int(i) == hot) continue;
                const auto & r = ranks[i];
                const double surplus = double(uint64_t(r.attached) * r.chunk_bytes) / double(total_ram) -
                                       double(r.decode_misses) / double(total_misses);
                const int slack = std::min(max_shift_chunks, int(r.attached) - donor_floor(r));
                if (r.chunk_bytes == 0 || slack < 1) continue;
                const uint64_t max_recv_by_d = (uint64_t(slack) * r.chunk_bytes) / rh.chunk_bytes;
                if (max_recv_by_d < uint64_t(min_ch)) continue;
                // In the 1-chunk fallback pass, only accept boundary-eligible pairs (receiver room == 1 or
                // donor supplies == 1) so normal >= 2 multi-chunk damping is preserved away from boundaries.
                if (min_ch == 1 && recv_cap != 1 && max_recv_by_d != 1u) continue;
                if (surplus > cold_surplus) {
                    cold_surplus = surplus;
                    cold = int(i);
                    cold_max_recv = max_recv_by_d;
                }
            }
            if (cold < 0 || cold_surplus < 0.06 - 1e-9) continue;

            const auto & rc = ranks[size_t(cold)];
            const double raw_recv = std::floor(
                (0.35 * std::min(hot_gap, cold_surplus) * double(total_ram)) / double(rh.chunk_bytes) + 1e-9);
            if (raw_recv < double(min_ch)) continue;
            int d_recv = (raw_recv >= double(recv_cap)) ? recv_cap : int(raw_recv);
            if (uint64_t(d_recv) > cold_max_recv) d_recv = int(cold_max_recv);
            if (d_recv < min_ch) continue;

            const uint64_t recv_bytes = uint64_t(d_recv) * rh.chunk_bytes;
            res[size_t(cold)] = -int(recv_bytes / rc.chunk_bytes + ((recv_bytes % rc.chunk_bytes) != 0u ? 1u : 0u));
            res[size_t(hot)] = d_recv;
            return res;
        }
        return res;
    };
    out = plan_with_min(2);
    if (std::all_of(out.begin(), out.end(), [](int d) { return d == 0; })) out = plan_with_min(1);
    return out;
}

// Maximum concurrent CPU-lane assignments staged per prefill chunk, derived from chunk * K
// (at least one full small-batch CPU wave `min(chunk, cpu_small_max) * K`, and ~20% of a full prefill chunk).
inline size_t nemochonk_cpu_pf_max_asg(int chunk, int n_expert_used, int cpu_small_max) {
    if (chunk <= 0 || n_expert_used <= 0) return 0;
    const size_t small_asg = size_t(std::min(chunk, std::max(1, cpu_small_max))) * size_t(n_expert_used);
    const size_t chunk_asg = size_t(chunk) * size_t(n_expert_used);
    return std::max(small_asg, chunk_asg / 5u);
}

// Double-buffered (2 * half) transient GPU scratch slots sized from top-K and spare VRAM after mandatory
// expert banks: caps scratch at <= 10% of spare VRAM so transient scratch never starves the bank on tight GPUs,
// stepping down by 2 (down to 0 if even 2 slots do not fit).
inline int nemochonk_transient_scratch_slots(size_t spare_vram, size_t max_slot_bytes,
                                             size_t padding_bytes, int n_expert, int n_expert_used) {
    if (max_slot_bytes == 0 || n_expert < 2 || n_expert_used <= 0) return 0;
    const size_t cap = spare_vram / 10u;
    if (cap <= padding_bytes) return 0;
    const int max_half = std::min(n_expert / 2, std::clamp(n_expert_used * 2, 2, 20));
    for (int half = max_half; half >= 1; --half) {
        const size_t slots = size_t(half) * 2u;
        if (slots <= (cap - padding_bytes) / max_slot_bytes) return int(slots);
    }
    return 0;
}

// Byte budget per drain_idle() drip step (~10 ms of calibrated PCIe H2D, or conservative 2 GB/s fallback
// when refilling directly from storage/page-cache without a host tier), always >= one full expert slot.
inline size_t nemochonk_idle_drip_batch_bytes(size_t max_slot_bytes, double pcie_gbps,
                                              bool has_host_tier = true) {
    if (max_slot_bytes == 0) return 0;
    const double eff_gbps = has_host_tier
        ? std::clamp(pcie_gbps > 0.0 ? pcie_gbps : 12.0, 4.0, 128.0)
        : 2.0;
    const size_t target = size_t(eff_gbps * 10.0e6);  // GB/s * 10 ms = bytes
    const size_t clamped = std::clamp(target, size_t(16) << 20, size_t(256) << 20);
    return std::max(max_slot_bytes, clamped);
}

// Dense INT8 prefill policy (--prefill-int8 on|off):
//   0  -> force OFF (100% FP16 dequant_h prefill)
//   1  -> force ON when hardware supports Int8Gemm (sm_80+)
//  -1  -> default ON on GPUs where Int8Gemm::default_on() is true (RTX 30/40/50)
inline bool nemochonk_use_prefill_int8(int prefill_int8, bool i8_supported, bool i8_default_on) noexcept {
    if (!i8_supported) return false;
    if (prefill_int8 == 0) return false;
    if (prefill_int8 == 1) return true;
    return i8_default_on;
}

enum class NemoChonkDenseI8Path { None, Direct, Slab };

// Format/shape eligibility shared between load_weights() scratch planning and project() dispatch:
//   Direct -> format implements straight-to-INT8 dequant_i8() (e.g. EXL3, IQ4N)
//   Slab   -> format implements aligned dequant_rows_h() for L2-warm slab -> int8_quant_rows (e.g. IQ4L, K6T, Q8ET)
inline constexpr NemoChonkDenseI8Path nemochonk_dense_i8_path(
    int rows, int cols, int dq_align, bool has_direct_i8) noexcept {
    constexpr int kMaxI8Cols = std::numeric_limits<int32_t>::max() / (127 * 127);
    if (rows <= 0 || cols <= 0 || cols > kMaxI8Cols || (rows % 4) != 0 || (cols % 4) != 0)
        return NemoChonkDenseI8Path::None;
    if (has_direct_i8) {
        const bool ok = dq_align > 0 ? ((rows % dq_align) == 0) : ((rows % 128) == 0 && (cols % 128) == 0);
        return ok ? NemoChonkDenseI8Path::Direct : NemoChonkDenseI8Path::None;
    }
    return (dq_align > 0 && (rows % dq_align) == 0) ? NemoChonkDenseI8Path::Slab : NemoChonkDenseI8Path::None;
}

// Default speculative draft depth:
// - Explicit `requested_drafts < 0` disables drafting; `requested_drafts > 0` clamps to `verify_max - 1`.
// - When `requested_drafts == 0` (auto), native MTP uses adaptive depth up to 4, whereas unguided SuffixCopy
//   is disabled under partial VRAM MoE residency (`any_partial_moe`) so B=5 draft misses do not thrash cold RAM/PCIe.
inline int nemochonk_default_spec_drafts(bool mtp_enabled, bool any_partial_moe,
                                         int requested_drafts, int verify_max) {
    const int cap = std::max(0, verify_max - 1);
    if (requested_drafts < 0 || cap == 0) return 0;
    if (requested_drafts > 0) return std::min(requested_drafts, cap);
    if (mtp_enabled) return std::min(4, cap);
    return any_partial_moe ? 0 : std::min(4, cap);
}

// Right-sized pinned HostExpertTier byte target for partial-VRAM MoE ranks:
// - Subtracts hot GPU VRAM bank capacity (`vram_bank_bytes`) plus size-class packing + swap slack
//   (`cold_def / 24 + 1 chunk`) so 100% of disjoint cold experts fit in pinned RAM with zero NVMe disk reads
//   while never duplicating experts already pre-warmed in GPU VRAM.
inline size_t nemochonk_cold_host_tier_target_bytes(size_t total_experts_bytes, size_t vram_bank_bytes,
                                                    size_t chunk_bytes) {
    if (total_experts_bytes == 0) return 0;
    if (vram_bank_bytes == 0) return total_experts_bytes;
    const size_t cold_def = total_experts_bytes > vram_bank_bytes ? (total_experts_bytes - vram_bank_bytes) : 0u;
    const size_t slack = cold_def / 24u + chunk_bytes;
    return (cold_def <= total_experts_bytes - std::min(total_experts_bytes, slack))
               ? (cold_def + slack)
               : total_experts_bytes;
}

// Chunks of the RAM tier that hold every expert without a VRAM slot, each expert size in its own blocks. `block_bytes`: one
// expert of each layer in the tier, `per_chunk`: the blocks of the layer's size in one chunk. INT_MAX: a size has no block.
inline int nemochonk_tier_need_chunks(const std::vector<size_t> & block_bytes, const std::vector<int> & per_chunk,
                                      const std::vector<int> & vram_slots, int n_expert) {
    size_t need = 0;
    for (size_t l = 0; l < block_bytes.size(); ++l) {
        size_t missing = 0;  // over all layers of this size
        for (size_t k = 0; k < block_bytes.size(); ++k)
            if (block_bytes[k] && block_bytes[k] == block_bytes[l]) missing += size_t(std::max(0, n_expert - vram_slots[k]));
        if (!missing) continue;
        if (per_chunk[l] <= 0) return std::numeric_limits<int>::max();
        need = std::max(need, (missing + size_t(per_chunk[l]) - 1) / size_t(per_chunk[l]));
    }
    return int(std::min(need, size_t(std::numeric_limits<int>::max())));
}

// Per-expert size-class overload: estimates missing experts in each class `k` from `layer_class_counts[l][k]`
// scaled by each layer's VRAM deficit `max(0, n_expert - vram_slots[l])`, avoiding division of all-code missing
// totals by the smallest sub-class rate.
inline int nemochonk_tier_need_chunks(const std::vector<int> & per_class,
                                      const std::vector<std::vector<int>> & layer_class_counts,
                                      const std::vector<int> & vram_slots, int n_expert) {
    if (n_expert <= 0) return 0;
    const size_t nc = per_class.size();
    std::vector<size_t> missing_cls(nc, 0u);
    const size_t nl = std::min(layer_class_counts.size(), vram_slots.size());
    for (size_t l = 0; l < nl; ++l) {
        const int miss_l = std::max(0, n_expert - std::clamp(vram_slots[l], 0, n_expert));
        if (miss_l == 0) continue;
        const auto & row = layer_class_counts[l];
        for (size_t k = 0; k < nc && k < row.size(); ++k) {
            if (row[k] <= 0) continue;
            const uint64_t m = (uint64_t(row[k]) * uint64_t(miss_l) + uint64_t(n_expert) - 1u) / uint64_t(n_expert);
            missing_cls[k] += size_t(m);
        }
    }
    size_t need = 0;
    for (size_t k = 0; k < nc; ++k) {
        if (!missing_cls[k]) continue;
        if (per_class[k] <= 0) return std::numeric_limits<int>::max();
        need = std::max(need, (missing_cls[k] + size_t(per_class[k]) - 1u) / size_t(per_class[k]));
    }
    return int(std::min(need, size_t(std::numeric_limits<int>::max())));
}

// The RAM tier of a GPU for a file whose experts need more than 60 % of the RAM (#382). It was planned for all of the
// experts, so those in VRAM were pinned again. It is cut to the chunks the missing experts need plus one, and at least the
// tier's minimum. `splits`: ways to split a chunk between the expert sizes, first the one in use; the one that needs the
// fewest chunks is taken. When the missing experts do not fit in `chunks`, nothing changes.
struct NemoChonkTierSplit {
    int need = std::numeric_limits<int>::max();  // chunks that hold every missing expert
    int min_chunks = 0;                          // smallest useful tier with this split
};
struct NemoChonkTierCut {
    int chunks = 0;
    bool holds_all = false;  // every missing expert has a block
    size_t split = 0;
};
inline NemoChonkTierCut nemochonk_cut_tier(int chunks, const std::vector<NemoChonkTierSplit> & splits) {
    NemoChonkTierCut out{chunks, false, 0};
    int fewest = std::numeric_limits<int>::max();
    for (size_t k = 0; k < splits.size(); ++k) {
        const auto & s = splits[k];
        if (s.need > chunks || s.min_chunks > chunks) continue;
        const int want = std::max(s.need + 1, s.min_chunks);
        if (want < fewest) { fewest = want; out = {std::min(chunks, want), true, k}; }
    }
    return out;
}

// The start line that says how much RAM is pinned, for what, and which setting changes it.
inline std::string nemochonk_ram_line(size_t pinned_bytes, size_t missing_bytes) {
    const auto gib = [](size_t b) {
        char t[32];
        std::snprintf(t, sizeof t, "%.1f GiB", double(b) / double(size_t(1) << 30));
        return std::string(t);
    };
    if (!missing_bytes) return "RAM: nothing pinned for experts, all of them are in VRAM";
    if (!pinned_bytes) return "RAM: nothing pinned for experts, the " + gib(missing_bytes) + " not in VRAM are read from the file";
    return "RAM: up to " + gib(pinned_bytes) + " pinned for the " + gib(missing_bytes) +
           " of experts not in VRAM at full context (TQLLM_HOST_TIER=N caps it at N GiB, =off pins none)";
}

// Static routing-frequency expert ranking for startup hot-VRAM pre-warming and cold-HostTier pre-population:
// evaluates the upper (1 - K/E) Gaussian order-statistic score of `route_sigmoid_topk` under unit-RMS activations.
inline std::vector<int> nemochonk_static_expert_order(const float * router_bias, const float * router_row_l2,
                                                      int n_expert, int n_expert_used = 10,
                                                      bool router_bias_on_logits = false) {
    if (n_expert <= 0) return {};
    std::vector<int> order(static_cast<size_t>(n_expert));
    std::iota(order.begin(), order.end(), 0);
    if (!router_bias && !router_row_l2) return order;
    // Upper-tail quantile z for top-K / E (e.g. K=10, E=512 -> p=0.9805 -> z ~ 2.064).
    const double frac = (n_expert_used > 0 && n_expert_used < n_expert)
                            ? (double(n_expert_used) / double(n_expert))
                            : 0.02;
    const float z_tail = float(std::sqrt(std::max(0.25, -2.0 * std::log(std::clamp(frac, 1e-4, 0.5)))) * 0.74);
    std::vector<float> scores(size_t(n_expert), 0.0f);
    for (int e = 0; e < n_expert; ++e) {
        const float b = router_bias ? router_bias[e] : 0.0f;
        const float sig = router_row_l2 ? std::max(0.0f, router_row_l2[e]) : 0.0f;
        if (router_bias_on_logits) {
            scores[size_t(e)] = z_tail * sig + b;
        } else {
            const float u = z_tail * sig;
            scores[size_t(e)] = (1.0f / (1.0f + std::exp(-u))) + b;
        }
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return scores[size_t(a)] > scores[size_t(b)];
    });
    return order;
}

struct NemoChonkBudgetPlan {
    bool fits = false;
    bool embed_on_host = true;
    uint32_t chosen_context = 0;
    uint64_t vram_cap_bytes = 0;
    uint64_t keep_free_bytes = 0;
    uint64_t tok_embd_bytes = 0;
    uint64_t fixed_device_bytes = 0;
    uint64_t min_bank_bytes = 0;
    uint64_t bank_budget_bytes = 0;
    uint64_t bank_planned_bytes = 0;
    uint64_t total_planned_vram = 0;
    int min_slots_per_layer = 0;
    int max_slots_per_layer = 0;
};

inline uint64_t nemochonk_keep_free_for_cap(uint64_t vram_cap_bytes, long fit_target_mb) {
    constexpr uint64_t kFloor = uint64_t(384) << 20;
    if (fit_target_mb >= 0) return std::max(kFloor, uint64_t(fit_target_mb) << 20);
    if (vram_cap_bytes > 0 && vram_cap_bytes <= kNemoChonkHostEmbdVramThreshold) {
        return kNemoChonkLowVramKeepFreeBytes;
    }
    return uint64_t(768) << 20;
}

inline NemoChonkBudgetPlan nemochonk_plan_budget(const GgufFile & g, const NemoChonkConfig & cfg,
                                                 uint32_t requested_ctx, uint64_t vram_cap_bytes,
                                                 long fit_target_mb = -1, bool with_mtp = true,
                                                 bool allow_ctx_shrink = true, uint32_t min_ctx = 4096,
                                                 NemoChonkDenseQuant dense_quant = NemoChonkDenseQuant::Off,
                                                 int chunk_override = 0, bool mma = false,
                                                 bool mxfp8_native = false) {
    NemoChonkBudgetPlan out;
    out.vram_cap_bytes = vram_cap_bytes;
    out.keep_free_bytes = nemochonk_keep_free_for_cap(vram_cap_bytes, fit_target_mb);
    out.embed_on_host = (vram_cap_bytes == 0 || vram_cap_bytes <= kNemoChonkHostEmbdVramThreshold || true);
    if (requested_ctx == 0) requested_ctx = 4096;
    min_ctx = std::min(requested_ctx, std::max<uint32_t>(min_ctx, 256u));

    const bool use_mtp = with_mtp && cfg.has_mtp;
    uint32_t start_ctx = requested_ctx;
    if (allow_ctx_shrink && vram_cap_bytes > 0 && vram_cap_bytes <= kNemoChonkLowVramContextThreshold) {
        start_ctx = std::max(min_ctx, std::min<uint32_t>(requested_ctx, 32768u));
    }

    std::vector<uint32_t> candidates;
    candidates.push_back(start_ctx);
    if (allow_ctx_shrink) {
        for (uint32_t c : {32768u, 16384u, 8192u, 4096u, min_ctx}) {
            if (c < candidates.back() && c >= min_ctx) candidates.push_back(c);
        }
        if (candidates.back() > min_ctx) candidates.push_back(min_ctx);
    }

    bool any_quant_dense = false;
    uint64_t max_dq_elems = 0;
    uint64_t max_fp8_w_b = 0;
    uint64_t max_fp8_rows = 0;
    for (const auto & kv : g.tensors) {
        const auto & t = kv.second;
        if (kv.first == nemochonk_tensor_name(cfg, -1, NemoChonkRole::TokenEmbd) ||
            kv.first == nemochonk_tensor_name(cfg, -1, NemoChonkRole::Output) ||
            t.ne.size() != 2) {
            continue;
        }
        if (gguf_is_fitq2(t.type)) continue;  // native A8 kernels, no dequant_half (as in nemochonk_dense_vram_bytes)
        const uint64_t cols = t.ne[0], rows = t.ne[1];
        const uint64_t elems = cols * rows;
        uint32_t eff_type = t.type;
        if ((t.type == GGML_BF16 || t.type == GGML_F16) && cols > 0 &&
            nemochonk_should_quantize_dense_mat(t.type, int(rows), int(cols), dense_quant,
                                                nemochonk_name_is_dense_quant_sensitive(kv.first))) {
            eff_type = (dense_quant == NemoChonkDenseQuant::Q8_0) ? GGML_Q8_0
                     : (dense_quant == NemoChonkDenseQuant::Fp8)  ? GGML_MXFP8
                                                                  : 1018u;
        }
        if (eff_type == GGML_BF16 || eff_type == GGML_F16 || eff_type == GGML_F32) continue;
        if (mxfp8_native && eff_type == GGML_MXFP8 && (rows % 16u) == 0u && (cols % 32u) == 0u) {
            max_fp8_w_b = std::max(max_fp8_w_b, elems);
            max_fp8_rows = std::max(max_fp8_rows, rows);
            continue;
        }
        if (nemochonk_dense_has_fused_gemm(eff_type, cols, mma)) continue;
        any_quant_dense = true;
        max_dq_elems = std::max(max_dq_elems, elems);
    }
    if (any_quant_dense && cfg.n_gdp_layers() > 0 && dense_quant == NemoChonkDenseQuant::Off) {
        const uint64_t gdp_fused_rows = uint64_t(cfg.gdp_n_head) * uint64_t(cfg.gdp_dk) * uint64_t(1 + cfg.gdp_r) +
                                        uint64_t(cfg.gdp_inner) * uint64_t(1 + cfg.gdp_r) +
                                        uint64_t(cfg.gdp_n_head) * uint64_t(1 + cfg.gdp_r);
        max_dq_elems = std::max(max_dq_elems, gdp_fused_rows * uint64_t(cfg.hidden));
    }

    auto eval_at = [&](uint32_t ctx) -> NemoChonkBudgetPlan {
        NemoChonkBudgetPlan p = out;
        p.chosen_context = ctx;
        const NemoChonkVramPlan vp = nemochonk_plan_vram(g, cfg, ctx, use_mtp, /*use_prefill_int8=*/false, vram_cap_bytes,
                                                         dense_quant, chunk_override, mma, mxfp8_native);
        p.embed_on_host = vp.embed_on_host;
        p.tok_embd_bytes = vp.tok_embd_bytes;

        const uint64_t C = std::min<uint64_t>(
            ctx, uint64_t(nemochonk_resolve_chunk(chunk_override, nemochonk_default_chunk(cfg.hidden), cfg.n_expert_used)));
        const uint64_t W = C;
        const uint64_t H = uint64_t(cfg.hidden);
        const uint64_t L = uint64_t(cfg.moe_latent_dim);
        const uint64_t K = uint64_t(cfg.n_expert_used);
        const uint64_t E = uint64_t(cfg.n_expert);
        const uint64_t F_exp_max = uint64_t(std::max(1, cfg.max_ff_exp()));
        const uint64_t F_max = uint64_t(cfg.max_ff());
        const uint64_t max_in_cols = std::max(2u * H, F_max);

        uint64_t scratch = (W * uint64_t(cfg.hc_mult) + 2u * C) * H * 4u + 8u * uint64_t(cfg.vocab) * 4u;
        scratch += C * std::max({F_max, uint64_t(cfg.n_head * cfg.head_dim), 2u * H}) * 4u;  // input_half + input_bf16
        scratch += std::max(C * F_max * 4u, C * K * F_exp_max * 2u);  // layer_scratch
        if (any_quant_dense) scratch += max_dq_elems * 2u;
        if (mxfp8_native && max_fp8_w_b > 0u) {
            scratch += nemochonk_fp8_scratch_bytes(max_fp8_w_b, max_fp8_rows, C, max_in_cols, mma);
        }
        scratch += nemochonk_fitq2_scratch_bytes(g, cfg, C);

        uint64_t gdp_mixer_b = 0;
        const int n_gdp = cfg.n_gdp_layers();
        if (n_gdp > 0) {
            const uint64_t qd = uint64_t(cfg.gdp_n_head) * uint64_t(cfg.gdp_dk);
            const uint64_t kd = uint64_t(cfg.gdp_r) * qd;
            const uint64_t vd = uint64_t(cfg.gdp_r) * uint64_t(cfg.gdp_inner);
            gdp_mixer_b = C * (2u * (qd + kd + vd) + 2u * uint64_t(cfg.gdp_inner) +
                               uint64_t(cfg.gdp_n_head) * uint64_t(1 + cfg.gdp_r)) * 4u;
            const uint64_t snap_per_gdp =
                (uint64_t(cfg.gdp_conv_channels()) * uint64_t(cfg.gdp_conv_k - 1) +
                 uint64_t(cfg.gdp_n_head) * uint64_t(cfg.gdp_dk) * uint64_t(cfg.gdp_dv) +
                 8u * (qd + kd + vd + uint64_t(cfg.gdp_n_head) * uint64_t(1 + cfg.gdp_r))) * 4u;
            scratch += uint64_t(n_gdp) * snap_per_gdp;
        }
        uint64_t dsa_mixer_b = 0;
        const int n_attn = cfg.n_attn_layers() + (use_mtp ? 1 : 0);
        if (n_attn > 0) {
            const uint64_t qd = uint64_t(cfg.n_head) * uint64_t(cfg.head_dim);
            const uint64_t hd = uint64_t(cfg.head_dim);
            const uint64_t id = uint64_t(cfg.idx_head_dim);
            const uint64_t ih = uint64_t(cfg.idx_n_head);
            dsa_mixer_b = C * (2u * qd + 2u * hd + H + 2u * id + ih * (id + 1u) + uint64_t(cfg.idx_top_k)) * 4u;
            if (ctx > 16384u) scratch += 32u * 65536u * 4u;
            if (ctx > uint32_t(cfg.idx_top_k)) scratch += std::min<uint64_t>(C, 32u) * uint64_t(ctx) * 4u;
        }
        // GDP and DSA layers execute sequentially on stream s() and share one unioned mixer scratch region.
        scratch += std::max(gdp_mixer_b, dsa_mixer_b);
        if (!vp.moe_slot_bytes.empty()) {
            // routed_out_buf aliases shortcut_buf; W-sized (= C) runtime MoE buffers hold
            // route_weights, expert_ids/decode_asg_ids/full_dev_slots, expert_lat_h, and expert_down_b.
            scratch += C * (2u * H + 2u * L + E) * 4u + E * C * 4u +
                       W * 4u * K * 4u + W * L * 2u + W * K * L * 2u;
            scratch += uint64_t(vp.moe_slot_bytes.size()) * uint64_t(kExpertBankMaxPadding) + (uint64_t(16) << 20);
            const uint64_t cpu_asg = nemochonk_cpu_pf_max_asg(int(W), cfg.n_expert_used, 16);
            scratch += cpu_asg * (L * 2u + 4u);
            // CUDA pinned host-tier page-table mapping (~4 MiB per GiB of host-cached routed experts).
            scratch += ((vp.host_expert_bytes + ((uint64_t(1) << 30) - 1u)) >> 30) * (uint64_t(4) << 20);
        }

        const uint64_t global_norms =
            nemochonk_device_tensor_bytes(g, nemochonk_tensor_name(cfg, -1, NemoChonkRole::OutputNorm), true) +
            nemochonk_device_tensor_bytes(g, nemochonk_tensor_name(cfg, -1, NemoChonkRole::HcHeadRead), true);
        p.fixed_device_bytes = kNemoChonkCudaCtxFloorBytes + vp.non_expert_bytes + vp.head_bytes +
                               global_norms + (p.embed_on_host ? 0u : vp.tok_embd_bytes) + scratch;

        for (const auto & b : vp.moe_bank) p.min_bank_bytes += b.at(std::max(1, cfg.n_expert_used));

        const uint64_t usable = (vram_cap_bytes == 0)
                                    ? (p.fixed_device_bytes + vp.routed_expert_bytes)
                                    : (vram_cap_bytes > p.keep_free_bytes ? (vram_cap_bytes - p.keep_free_bytes) : 0u);
        if (vp.moe_slot_bytes.empty()) {
            p.fits = (p.fixed_device_bytes <= usable);
            p.total_planned_vram = p.fixed_device_bytes;
            return p;
        }
        if (usable < p.fixed_device_bytes + p.min_bank_bytes) {
            p.total_planned_vram = p.fixed_device_bytes + p.min_bank_bytes;
            return p;
        }
        p.bank_budget_bytes = std::min(usable - p.fixed_device_bytes, vp.routed_expert_bytes);
        std::vector<double> spread(vp.moe_slot_bytes.size(), use_mtp ? 1.0 : 0.0);
        if (use_mtp && !spread.empty()) spread.back() = 1.6;
        const auto slots_plan = expert_layer_slots(
            size_t(p.bank_budget_bytes), vp.moe_bank, spread, cfg.n_expert_used, cfg.n_expert);
        p.bank_planned_bytes = uint64_t(slots_plan.bytes);
        p.min_slots_per_layer = *std::min_element(slots_plan.slots.begin(), slots_plan.slots.end());
        p.max_slots_per_layer = *std::max_element(slots_plan.slots.begin(), slots_plan.slots.end());
        p.total_planned_vram = p.fixed_device_bytes + p.bank_planned_bytes;
        p.fits = (p.min_slots_per_layer >= cfg.n_expert_used) &&
                 (vram_cap_bytes == 0 || p.total_planned_vram + p.keep_free_bytes <= vram_cap_bytes);
        return p;
    };

    NemoChonkBudgetPlan best_fit{};
    for (uint32_t cand : candidates) {
        const NemoChonkBudgetPlan cur = eval_at(cand);
        if (!cur.fits) {
            if (!best_fit.fits) best_fit = cur;
            continue;
        }
        // On <= 8 GiB VRAM budgets, prefer at least 1.25x min_bank headroom before keeping a larger context.
        if (vram_cap_bytes > 0 && vram_cap_bytes <= kNemoChonkLowVramContextThreshold &&
            cand > 16384u && cur.bank_budget_bytes < cur.min_bank_bytes + cur.min_bank_bytes / 4u) {
            best_fit = cur;
            continue;
        }
        return cur;
    }
    return best_fit;
}

// Bounded 2-slot pinned host double-buffer staging cursor for async H2D weight uploads.
// Coalesces multiple small tensors into the active slot (256-byte aligned), records an event when rolling
// over to the sibling slot, and waits on a slot's fence event only before reusing that slot.
struct NemoChonkStagingStep {
    int flush_slot = -1;     // >= 0: record fence event on this slot before switching away
    int wait_slot = -1;      // >= 0: wait for this slot's fence event before memcpy into it
    int write_slot = 0;      // 0 or 1: active destination pinned slot
    size_t slot_offset = 0;  // aligned byte offset within write_slot
    size_t take_bytes = 0;   // bytes to stage in this step (> 0)
};

struct NemoChonkStagingCursor {
    size_t slot_cap = size_t(64) << 20;
    size_t align = 256;
    int cur_slot = 0;
    size_t cur_offset = 0;
    std::array<bool, 2> has_unflushed{false, false};
    std::array<bool, 2> event_pending{false, false};

    explicit NemoChonkStagingCursor(size_t cap = size_t(64) << 20, size_t alignment = 256)
        : slot_cap(std::max<size_t>(cap, std::max<size_t>(alignment, 1u))),
          align(std::max<size_t>(alignment, 1u)) {}

    size_t align_up(size_t v) const noexcept {
        const size_t rem = v % align;
        return rem == 0 ? v : (v <= std::numeric_limits<size_t>::max() - (align - rem) ? v + (align - rem) : v);
    }

    NemoChonkStagingStep next_slice(size_t rem_bytes) noexcept {
        NemoChonkStagingStep step{};
        if (rem_bytes == 0 || slot_cap == 0) return step;
        size_t off = align_up(cur_offset);
        const size_t min_tail = std::min<size_t>(rem_bytes, std::max<size_t>(align, 65536u));
        if (off >= slot_cap || (off > 0 && (slot_cap - off) < min_tail)) {
            if (has_unflushed[size_t(cur_slot)]) {
                step.flush_slot = cur_slot;
                has_unflushed[size_t(cur_slot)] = false;
                event_pending[size_t(cur_slot)] = true;
            }
            cur_slot ^= 1;
            off = 0;
        }
        if (event_pending[size_t(cur_slot)]) {
            step.wait_slot = cur_slot;
            event_pending[size_t(cur_slot)] = false;
        }
        const size_t take = std::min<size_t>(rem_bytes, slot_cap - off);
        step.write_slot = cur_slot;
        step.slot_offset = off;
        step.take_bytes = take;
        cur_offset = off + take;
        has_unflushed[size_t(cur_slot)] = true;
        return step;
    }

    bool any_in_flight() const noexcept {
        return has_unflushed[0] || has_unflushed[1] || event_pending[0] || event_pending[1];
    }

    void reset() noexcept {
        cur_slot = 0;
        cur_offset = 0;
        has_unflushed = {false, false};
        event_pending = {false, false};
    }
};

// Device arena slab sub-allocator cursor: batches small/medium weight and scratch allocations into
// 256-byte-aligned slabs while falling back to direct cudaMalloc for large tensors or tight VRAM caps.
struct NemoChonkSlabStep {
    bool direct = false;
    size_t new_slab_bytes = 0;
    size_t offset = 0;
    size_t charged_bytes = 0;
};

struct NemoChonkSlabCursor {
    size_t slab_cap = size_t(256) << 20;
    size_t align = 256;
    size_t cur_cap = 0;
    size_t cur_offset = 0;

    explicit NemoChonkSlabCursor(size_t cap = size_t(256) << 20, size_t alignment = 256)
        : slab_cap(std::max<size_t>(cap, std::max<size_t>(alignment, 1u))),
          align(std::max<size_t>(alignment, 1u)) {}

    size_t align_up(size_t v) const noexcept {
        const size_t rem = v % align;
        return rem == 0 ? v : (v <= std::numeric_limits<size_t>::max() - (align - rem) ? v + (align - rem) : v);
    }

    size_t max_sub_bytes() const noexcept {
        return std::min<size_t>(slab_cap / 8u, size_t(4) << 20);
    }

    NemoChonkSlabStep plan_alloc(size_t bytes, size_t max_headroom = std::numeric_limits<size_t>::max()) noexcept {
        NemoChonkSlabStep step{};
        if (bytes == 0) return step;
        const size_t aligned = align_up(bytes);
        if (aligned > max_sub_bytes()) {
            step.direct = true;
            step.charged_bytes = bytes;
            return step;
        }
        if (cur_cap > 0 && cur_offset <= cur_cap && aligned <= cur_cap - cur_offset) {
            step.offset = cur_offset;
            cur_offset += aligned;
            return step;
        }
        if (max_headroom < slab_cap) {
            step.direct = true;
            step.charged_bytes = bytes;
            return step;
        }
        cur_cap = slab_cap;
        step.new_slab_bytes = slab_cap;
        step.charged_bytes = slab_cap;
        step.offset = 0;
        cur_offset = aligned;
        return step;
    }

    void close_slab() noexcept {
        cur_cap = 0;
        cur_offset = 0;
    }
};

// Pre-computes fair round-robin per-layer cold expert counts across size classes so startup pre-warming
// can stream GGUF tensors strictly sequentially layer-by-layer while preserving identical partial-RAM quotas.
inline std::vector<int> nemochonk_fair_cold_quotas(const std::vector<int> & layer_cold_totals,
                                                   const std::vector<int> & layer_class_of,
                                                   const std::vector<int> & class_rooms,
                                                   int step = 32) {
    const size_t n = layer_cold_totals.size();
    std::vector<int> quotas(n, 0);
    if (n == 0 || layer_class_of.size() != n || step <= 0) return quotas;
    std::vector<int> rem_room = class_rooms;
    int max_cold = 0;
    for (int c : layer_cold_totals) max_cold = std::max(max_cold, c);
    for (int off = 0; off < max_cold; off += step) {
        bool any = false;
        for (size_t mi = 0; mi < n; ++mi) {
            const int cls = layer_class_of[mi];
            if (cls < 0 || size_t(cls) >= rem_room.size()) continue;
            const int cold_tot = layer_cold_totals[mi];
            if (off >= cold_tot || rem_room[size_t(cls)] <= 0) continue;
            const int take = std::min({step, cold_tot - off, rem_room[size_t(cls)]});
            if (take <= 0) continue;
            quotas[mi] += take;
            rem_room[size_t(cls)] -= take;
            any = true;
        }
        if (!any) break;
    }
    return quotas;
}

// Fair cold-expert warming quotas when layers draw from overlapping per-expert size classes:
// groups layers into connected components of shared classes and counts each distinct class's room once.
inline std::vector<int> nemochonk_fair_cold_quotas_shared(const std::vector<int> & layer_cold_totals,
                                                          const std::vector<std::vector<int>> & layer_class_ids,
                                                          const std::vector<int> & class_rooms,
                                                          int step = 32) {
    const size_t n = layer_cold_totals.size();
    const size_t nc = class_rooms.size();
    if (n == 0 || layer_class_ids.size() != n || nc == 0 || step <= 0) return std::vector<int>(n, 0);
    std::vector<int> parent(nc);
    std::iota(parent.begin(), parent.end(), 0);
    auto find_root = [&](int x) {
        while (parent[size_t(x)] != x) x = parent[size_t(x)] = parent[size_t(parent[size_t(x)])];
        return x;
    };
    auto unite = [&](int a, int b) {
        a = find_root(a); b = find_root(b);
        if (a != b) parent[size_t(b)] = a;
    };
    std::vector<uint8_t> cls_used(nc, 0u);
    for (size_t mi = 0; mi < n; ++mi) {
        if (layer_cold_totals[mi] <= 0) continue;
        int first = -1;
        for (int ci : layer_class_ids[mi]) {
            if (ci < 0 || size_t(ci) >= nc) continue;
            cls_used[size_t(ci)] = 1u;
            if (first < 0) first = ci;
            else unite(first, ci);
        }
    }
    std::vector<int> root_to_comp(nc, -1);
    std::vector<int64_t> comp_rooms64;
    for (size_t ci = 0; ci < nc; ++ci) {
        if (!cls_used[ci]) continue;
        const int r = find_root(int(ci));
        if (root_to_comp[size_t(r)] < 0) {
            root_to_comp[size_t(r)] = int(comp_rooms64.size());
            comp_rooms64.push_back(0);
        }
        comp_rooms64[size_t(root_to_comp[size_t(r)])] += std::max(0, class_rooms[ci]);
    }
    std::vector<int> comp_rooms(comp_rooms64.size(), 0);
    for (size_t i = 0; i < comp_rooms64.size(); ++i)
        comp_rooms[i] = int(std::min<int64_t>(comp_rooms64[i], int64_t(std::numeric_limits<int>::max())));
    std::vector<int> layer_comp(n, -1);
    for (size_t mi = 0; mi < n; ++mi) {
        if (layer_cold_totals[mi] <= 0) continue;
        for (int ci : layer_class_ids[mi]) {
            if (ci >= 0 && size_t(ci) < nc && cls_used[size_t(ci)]) {
                layer_comp[mi] = root_to_comp[size_t(find_root(ci))];
                break;
            }
        }
    }
    return nemochonk_fair_cold_quotas(layer_cold_totals, layer_comp, comp_rooms, step);
}

// Prefix-invariant prefill split boundaries for multi-turn prompt caching:
// includes the initial system boundary (first [INST] >= 256) and turn-end positions (right after [/INST]),
// excluding positions inside image spans. Splitting prefill at these prefix-determined positions makes
// cached multi-turn resumption bit-exact with a cold full-prompt replay.
inline std::vector<size_t> nemochonk_turn_boundaries(const std::vector<uint32_t> & ids,
                                                     uint32_t tok_inst,
                                                     uint32_t tok_inst_end,
                                                     const std::vector<ImageSpanKey> & imgs = {}) {
    std::vector<size_t> out;
    if (ids.empty()) return out;
    auto inside_img = [&](size_t p) {
        for (const auto & im : imgs) {
            if (uint64_t(im.at) < uint64_t(p) && uint64_t(p) < uint64_t(im.at) + uint64_t(im.count)) return true;
        }
        return false;
    };
    if (tok_inst != ~0u) {
        for (size_t i = 1; i < ids.size(); ++i) {
            if (ids[i] == tok_inst) {
                if (i >= 256u && !inside_img(i)) out.push_back(i);
                break;
            }
        }
    }
    if (tok_inst_end != ~0u) {
        const size_t sys_b = out.empty() ? 0u : out.back();
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] == tok_inst_end) {
                const size_t a = i + 1;
                if (a > 0 && a <= ids.size() && a != sys_b && !inside_img(a)) out.push_back(a);
            }
        }
        std::sort(out.begin(), out.end());
    }
    return out;
}

// When HostTier covers < 100% of routed experts yet VRAM + HostTier combined reach >= 85% (`!true_partial_ram`,
// e.g. 8 GiB / 10 GiB TQ_Compact where 85% <= HostTier < 100%), L1 VRAM and L2 HostTier must stay disjoint
// (`copy_back = true`, `decode_exclusive = true`) so evicted VRAM experts return to HostTier without dropping.
inline bool nemochonk_host_tier_full_disjoint(size_t attached_bytes,
                                             size_t total_experts_bytes,
                                             bool true_partial_ram) noexcept {
    return attached_bytes > 0u && total_experts_bytes > 0u &&
           attached_bytes < total_experts_bytes && !true_partial_ram;
}

// Whether scan_bypass + frequency_admission must stay active to prevent Belady cyclic LRU thrashing
// during prefill sweeps: stays ON whenever `true_partial_ram` (<85% combined) OR combined VRAM + HostTier
// covers < 98% (floor) of the rank's routed experts.
inline bool nemochonk_host_tier_scan_guard(size_t attached_bytes, size_t total_experts_bytes,
                                           size_t vram_bank_bytes, bool true_partial_ram) noexcept {
    if (true_partial_ram) return true;
    if (!attached_bytes || !total_experts_bytes || attached_bytes >= total_experts_bytes) return false;
    const size_t covered = vram_bank_bytes <= total_experts_bytes - attached_bytes
                               ? (attached_bytes + vram_bank_bytes)
                               : total_experts_bytes;
    const size_t thresh98 = (total_experts_bytes / 100u) * 98u + ((total_experts_bytes % 100u) * 98u) / 100u;
    return covered < thresh98;
}

// Synchronous seed expert count when refilling a lent bank, clamped to `planned_slots` so tiered low-cap
// layers never pass more experts to prepare_for_compute() than the bank can hold.
inline size_t nemochonk_lent_seed_count(size_t hot_count, int n_expert_used, int planned_slots) noexcept {
    if (!hot_count || planned_slots <= 0) return 0u;
    return std::min({hot_count, size_t(std::max(n_expert_used, 32)), size_t(planned_slots)});
}

// Pure DSA graph bucketing for decode/verify CUDA graphs (#311 step 1):
// keeps captured graphs exact with eager dsa_indexer_topk while bounding graph count. The attention sum needs no entry:
// its split count is the same at every position (nemochonk_mqa_splits).
struct NemoChonkDsaGraphPlan {
    bool sparse = false;
    bool use_mb = false;
    int seq_stride = 0;
    bool operator==(const NemoChonkDsaGraphPlan &) const = default;
};

inline NemoChonkDsaGraphPlan nemochonk_dsa_graph_plan(int pos, int n, int top_k, uint32_t capacity,
                                                      bool has_topk_scratch) noexcept {
    NemoChonkDsaGraphPlan p{};
    if (n <= 0) return p;
    const int seq_len = pos + n;
    p.sparse = (top_k > 0 && seq_len > top_k);

    if (p.sparse) {
        constexpr int kBucket = 4096;
        const int cap = std::max(seq_len, int(capacity));
        const int aligned = ((seq_len + kBucket - 1) / kBucket) * kBucket;
        p.seq_stride = std::min(cap, aligned);
        // Only enable multi-block radix top-k when every token in the block skips the <= top_k dense prefix.
        p.use_mb = has_topk_scratch && (pos + 1 > top_k) && (seq_len > 4096);
    }
    return p;
}

inline constexpr size_t kNemoChonkMaxDecodeGraphs = 32;

inline constexpr GraphCachePolicy nemochonk_decode_graph_policy() noexcept {
    GraphCachePolicy p{};
    p.max_slots = kNemoChonkMaxDecodeGraphs;
    p.warmup_hits = 1;
    p.retry_clear_on_oom = true;
    p.disable_on_failure = true;
    return p;
}

// Pure eligibility rule for NemoChonk CUDA decode/verify graphs (#311 step 1).
inline bool nemochonk_can_graph_step(bool is_prefill, bool has_capture, int pos, int n, int verify_max,
                                     bool disabled, bool trace_on, bool has_pos_buf,
                                     bool all_moe_resident) noexcept {
    return !is_prefill && !has_capture && pos > 0 && n >= 1 && n <= verify_max &&
           !disabled && !trace_on && has_pos_buf && all_moe_resident;
}

struct NemoChonkDecodeGraphKey {
    int n = 0;
    bool save_verify = false;
    bool sample = false;
    bool greedy_in_graph = false;
    bool want_mtp_h = false;
    bool sparse = false;
    bool use_mb = false;
    int seq_stride = 0;
    uintptr_t idx_scores_ptr = 0;
    bool operator==(const NemoChonkDecodeGraphKey &) const = default;
};

// Cap unbuilt MoE layer slot counts to fit inside `avail_bytes` after lazy KV growth.
// When any unbuilt layer is planned full (`cur_caps[l] >= experts`), keep as many planned-full layers full
// as possible by taking the deficit from as few layers as possible (already-partial layers first, then one
// full layer at a time down to `min_slots`, matching shrink(..., keep_full=true)) instead of spreading the
// deficit across every layer and stopping background preloading (#362). When no unbuilt layer is planned full,
// fall back to proportional expert_layer_slots().
inline std::vector<int> nemochonk_cap_unbuilt_slots(size_t avail_bytes,
                                                    const std::vector<int> & cur_caps,
                                                    const std::vector<LayerBankBytes> & unbuilt,
                                                    const std::vector<double> & spread,
                                                    int min_slots, int experts) {
    const size_t n = unbuilt.size();
    if (cur_caps.size() != n || spread.size() != n)
        throw std::invalid_argument("nemochonk_cap_unbuilt_slots: mismatched layer vectors");
    if (n == 0 || experts <= 0) return {};

    bool any_unbuilt = false;
    bool any_full_unbuilt = false;
    size_t planned_bytes = 0;
    std::vector<int> caps(n, 0);
    for (size_t l = 0; l < n; ++l) {
        if (!unbuilt[l].banked()) continue;
        any_unbuilt = true;
        caps[l] = std::clamp(cur_caps[l], 0, experts);
        if (caps[l] >= experts) any_full_unbuilt = true;
        planned_bytes += unbuilt[l].at(caps[l]);
    }
    if (!any_unbuilt || planned_bytes <= avail_bytes) return caps;

    const int floor_k = std::clamp(min_slots, 1, experts);
    if (!any_full_unbuilt) {
        auto out = expert_layer_slots(avail_bytes, unbuilt, spread, min_slots, experts).slots;
        for (size_t l = 0; l < n; ++l) {
            if (unbuilt[l].banked()) out[l] = std::max(out[l], std::min(caps[l], floor_k));
        }
        return out;
    }

    std::vector<int> floor(n, 0);
    for (size_t l = 0; l < n; ++l) {
        if (unbuilt[l].banked()) floor[l] = std::min(caps[l], floor_k);
    }
    return shrink_waterfill_caps(std::move(caps), floor, unbuilt, planned_bytes - avail_bytes);
}
inline std::vector<int> nemochonk_cap_unbuilt_slots(size_t avail_bytes, const std::vector<int> & cur_caps,
                                                    const std::vector<size_t> & unbuilt_slot_bytes,
                                                    const std::vector<double> & spread, int min_slots, int experts) {
    return nemochonk_cap_unbuilt_slots(avail_bytes, cur_caps, uniform_bank_bytes(unbuilt_slot_bytes), spread, min_slots, experts);
}

struct NemoChonkHostTierPartPlan {
    int up_parts = 1;
    int dn_parts = 1;
    int max_readers = 8;
    constexpr int n_parts() const noexcept { return up_parts + dn_parts; }
};

// Select HostExpertTier ReadPool part striping and reader cap:
// - All-MXFP4 col-major ranks with large shapes: 8u+6d = 14 parts, 12 readers.
// - Any multi-part rank (FITQ2/EXL3 6u+6d or per-layer MXFP4 row slices): 6u+6d = 12 parts, 12 readers.
// - Single-part fallback (no O_DIRECT or non-splittable format): 1u+1d = 2 parts, 8 readers.
inline constexpr NemoChonkHostTierPartPlan nemochonk_host_tier_part_plan(bool any_mp, bool all_14part) noexcept {
    if (any_mp && all_14part) return {8, 6, 12};
    if (any_mp) return {6, 6, 12};
    return {1, 1, 8};
}

// Partition `rows` (multiple of `gran`) into `slice_cnt` disjoint gran-aligned row slices [r0, r1).
// Returns false if the slice is empty or arguments are invalid (caller treats false as no-op).
inline constexpr bool nemochonk_mxfp4_row_slice(int rows, int slice_idx, int slice_cnt, int gran,
                                                int & r0, int & r1) noexcept {
    r0 = 0;
    r1 = 0;
    if (rows <= 0 || gran <= 0 || (rows % gran) != 0 || slice_cnt <= 0 ||
        slice_idx < 0 || slice_idx >= slice_cnt) {
        return false;
    }
    const int64_t blocks = int64_t(rows / gran);
    const int64_t b0 = (blocks * int64_t(slice_idx)) / int64_t(slice_cnt);
    const int64_t b1 = (blocks * int64_t(slice_idx + 1)) / int64_t(slice_cnt);
    if (b1 <= b0) return false;
    r0 = int(b0 * int64_t(gran));
    r1 = int(b1 * int64_t(gran));
    return true;
}

}  // namespace tqllm
