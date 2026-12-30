#pragma once
// Unit tests for NemoChonk load-time dense quantization rules and VRAM/scratch planning, extracted from
// tests/nemochonk_plan.cpp to keep both files comfortably below AGENTS.md Rule 20's line-count headroom target.
#include "nemochonk_plan.hpp"

#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

namespace nemochonk_plan_tests {

template <class CheckFn>
inline void run_dense_quant_plan_tests(CheckFn && check) {
    using namespace tqllm;
    static_assert(sizeof(NemoChonkRankMemory) == 24 && std::is_trivially_copyable_v<NemoChonkRankMemory>);

    check(nemochonk_resolve_dense_quant("off", true, true, true) == NemoChonkDenseQuant::Off &&
          nemochonk_resolve_dense_quant("q8_0", true, true, true) == NemoChonkDenseQuant::Q8_0 &&
          nemochonk_resolve_dense_quant("fp8", false, false, false) == NemoChonkDenseQuant::Fp8 &&
          nemochonk_resolve_dense_quant("nvfp4", false, false, false) == NemoChonkDenseQuant::NvFp4,
          "resolve_dense_quant: explicit modes resolve directly");
    check(nemochonk_resolve_dense_quant("auto", false, false, false) == NemoChonkDenseQuant::Q8_0 &&
          nemochonk_resolve_dense_quant("auto", true, true, false) == NemoChonkDenseQuant::Fp8 &&
          nemochonk_resolve_dense_quant("auto", true, true, true) == NemoChonkDenseQuant::NvFp4 &&
          nemochonk_resolve_dense_quant("auto", false, false, true, false) == NemoChonkDenseQuant::Off &&
          nemochonk_resolve_dense_quant("q8_0", false, false, false, false) == NemoChonkDenseQuant::Q8_0,
          "resolve_dense_quant: auto chooses Q8_0/Fp8/NvFp4, falls back to Off without requant, explicit q8_0 stays");
    {
        // 60 GB of weights on GPUs with 40 and 24 GB free. Each GPU alone saw 2 x 40 (fits) or 2 x 24 (tight): two formats.
        constexpr uint64_t GB = 1000000000u;
        const NemoChonkRankMemory big{40 * GB, 1, 1, 1, 1, 1, 1}, small{24 * GB, 1, 1, 1, 1, 1, 1},
            old{24 * GB, 0, 0, 1, 1, 1, 1}, no_rq{24 * GB, 0, 0, 0, 0, 0, 0},
            q8_nomma{30 * GB, 0, 0, 1, 0, 0, 0}, fp8_nomma{30 * GB, 1, 0, 1, 0, 1, 0},
            fp8_soft{30 * GB, 0, 0, 1, 0, 1, 0}, fp8_bad{30 * GB, 1, 0, 1, 0, 0, 0},
            nvf4_nomma{30 * GB, 1, 0, 1, 0, 1, 1}, nvf4_bad{30 * GB, 1, 1, 1, 0, 1, 0};
        check(NemoChonkRankMemory{}.can_fp8 == 1u && NemoChonkRankMemory{}.can_nvfp4 == 1u,
              "NemoChonkRankMemory: can_fp8 and can_nvfp4 default to 1 like can_requant/has_mma");
        check(nemochonk_resolve_split_dense_quant("auto", {big, big}, 60 * GB) !=
                  nemochonk_resolve_split_dense_quant("auto", {small, small}, 60 * GB),
              "split dense quant: the two GPUs' own views differ");
        check(nemochonk_resolve_split_dense_quant("auto", {big, small}, 60 * GB) == NemoChonkDenseQuant::Fp8 &&
              nemochonk_resolve_split_dense_quant("auto", {small, big}, 60 * GB) == NemoChonkDenseQuant::Fp8 &&
              nemochonk_resolve_split_dense_quant("auto", {big, small}, 64 * GB + 1) == NemoChonkDenseQuant::NvFp4,
              "split dense quant: decided from the memory of all GPUs");
        check(nemochonk_resolve_split_dense_quant("auto", {big, old}, 60 * GB) == NemoChonkDenseQuant::Q8_0 &&
              nemochonk_resolve_split_dense_quant("auto", {big, old}, 90 * GB) == NemoChonkDenseQuant::Q8_0 &&
              nemochonk_resolve_split_dense_quant("auto", {big, no_rq}, 60 * GB) == NemoChonkDenseQuant::Off &&
              nemochonk_resolve_split_dense_quant("q8_0", {big, no_rq}, 60 * GB) == NemoChonkDenseQuant::Q8_0 &&
              nemochonk_resolve_split_dense_quant("nvfp4", {big, old}, 60 * GB) == NemoChonkDenseQuant::NvFp4,
              "split dense quant: only formats every GPU has; a format that was asked for stays");
        check(!nemochonk_split_mma({big, q8_nomma}) &&
              !nemochonk_split_mma({q8_nomma, q8_nomma}) &&
              nemochonk_resolve_split_dense_quant("auto", {big, q8_nomma}, 60 * GB) == NemoChonkDenseQuant::Q8_0 &&
              nemochonk_resolve_split_dense_quant("auto", {q8_nomma, q8_nomma}, 90 * GB) == NemoChonkDenseQuant::Q8_0 &&
              nemochonk_resolve_split_dense_quant("auto", {q8_nomma, no_rq}, 60 * GB) == NemoChonkDenseQuant::Off,
              "split dense quant: non-MMA Q8E ranks keep Q8_0 auto while disabling split mma");
        check(nemochonk_dense_quant_supported(NemoChonkDenseQuant::Off, false, false, false) &&
              nemochonk_dense_quant_supported(NemoChonkDenseQuant::Q8_0, true, false, false) &&
              !nemochonk_dense_quant_supported(NemoChonkDenseQuant::Q8_0, false, false, false) &&
              !nemochonk_dense_quant_supported(NemoChonkDenseQuant::Fp8, true, false, false) &&
              !nemochonk_dense_quant_supported(NemoChonkDenseQuant::NvFp4, true, false, false) &&
              nemochonk_dense_quant_supported(NemoChonkDenseQuant::Fp8, true, true, false) &&
              nemochonk_dense_quant_supported(NemoChonkDenseQuant::NvFp4, true, true, true) &&
              !nemochonk_dense_quant_supported(static_cast<NemoChonkDenseQuant>(99), true, true, true),
              "dense_quant_supported: Q8_0/Fp8/NvFp4 capabilities and fail-closed unknown enum");
        check(nemochonk_split_dense_quant_supported(NemoChonkDenseQuant::Off, {}) &&
              nemochonk_split_dense_quant_supported(NemoChonkDenseQuant::Q8_0, {big, q8_nomma}) &&
              !nemochonk_split_dense_quant_supported(NemoChonkDenseQuant::Q8_0, {big, no_rq}) &&
              !nemochonk_split_dense_quant_supported(NemoChonkDenseQuant::Fp8, {big, q8_nomma}) &&
              !nemochonk_split_dense_quant_supported(NemoChonkDenseQuant::NvFp4, {big, q8_nomma}) &&
              nemochonk_split_dense_quant_supported(NemoChonkDenseQuant::Fp8, {big, old}) &&
              nemochonk_split_dense_quant_supported(NemoChonkDenseQuant::Fp8, {fp8_nomma, fp8_nomma}) &&
              nemochonk_split_dense_quant_supported(NemoChonkDenseQuant::Fp8, {old, fp8_nomma}) &&
              nemochonk_split_dense_quant_supported(NemoChonkDenseQuant::Fp8, {fp8_soft, fp8_nomma}) &&
              !nemochonk_split_dense_quant_supported(NemoChonkDenseQuant::Fp8, {big, fp8_bad}) &&
              !nemochonk_split_dense_quant_supported(NemoChonkDenseQuant::NvFp4, {fp8_nomma, fp8_nomma}) &&
              !nemochonk_split_dense_quant_supported(NemoChonkDenseQuant::NvFp4, {big, nvf4_bad}) &&
              nemochonk_split_dense_quant_supported(NemoChonkDenseQuant::NvFp4, {nvf4_nomma, nvf4_nomma}) &&
              nemochonk_split_dense_quant_supported(NemoChonkDenseQuant::NvFp4, {big, nvf4_nomma}) &&
              nemochonk_split_dense_quant_supported(NemoChonkDenseQuant::NvFp4, {big, old}),
              "split_dense_quant_supported: hybrid rank capabilities fail closed identically on every rank");
        check(nemochonk_resolve_split_dense_quant("auto", {fp8_nomma, fp8_nomma}, 90 * GB) == NemoChonkDenseQuant::Fp8 &&
              nemochonk_resolve_split_dense_quant("auto", {nvf4_nomma, nvf4_nomma}, 90 * GB) == NemoChonkDenseQuant::Fp8 &&
              nemochonk_resolve_split_dense_quant("auto", {big, nvf4_bad}, 90 * GB) == NemoChonkDenseQuant::Fp8 &&
              nemochonk_resolve_split_dense_quant("auto", {old, fp8_nomma}, 90 * GB) == NemoChonkDenseQuant::Q8_0 &&
              nemochonk_resolve_split_dense_quant("auto", {fp8_soft, fp8_nomma}, 90 * GB) == NemoChonkDenseQuant::Q8_0 &&
              nemochonk_resolve_split_dense_quant("auto", {big, fp8_bad}, 90 * GB) == NemoChonkDenseQuant::Q8_0 &&
              nemochonk_resolve_split_dense_quant("auto", {big, fp8_nomma}, 90 * GB) == NemoChonkDenseQuant::Fp8,
              "split dense quant: non-MMA native MXFP8 ranks resolve auto to Fp8 when all ranks are MXFP8-native");
    }
    check(nemochonk_role_is_dense_quant_sensitive(NemoChonkRole::FfnGateInp) &&
          nemochonk_role_is_dense_quant_sensitive(NemoChonkRole::SsmAlpha) &&
          nemochonk_role_is_dense_quant_sensitive(NemoChonkRole::SsmBeta) &&
          nemochonk_role_is_dense_quant_sensitive(NemoChonkRole::IdxAttnK) &&
          nemochonk_role_is_dense_quant_sensitive(NemoChonkRole::IdxProj) &&
          !nemochonk_role_is_dense_quant_sensitive(NemoChonkRole::FfnUp),
          "role_is_dense_quant_sensitive: router/decay/beta/indexer protected");
    check(nemochonk_name_is_dense_quant_sensitive("blk.1.ffn_gate_inp.weight") &&
          nemochonk_name_is_dense_quant_sensitive("model.layers.1.mlp.gate.weight") &&
          nemochonk_name_is_dense_quant_sensitive("blk.0.ssm_alpha.weight") &&
          nemochonk_name_is_dense_quant_sensitive("blk.0.w_decay.weight") &&
          nemochonk_name_is_dense_quant_sensitive("blk.0.ssm_beta.weight") &&
          nemochonk_name_is_dense_quant_sensitive("blk.0.indexer.attn_k.weight") &&
          nemochonk_name_is_dense_quant_sensitive("blk.0.indexer.proj.weight") &&
          !nemochonk_name_is_dense_quant_sensitive("blk.0.ffn_up.weight"),
          "name_is_dense_quant_sensitive: tensor-name exclusion guard");
    check(!nemochonk_should_quantize_dense_mat(GGML_BF16, 128, 256, NemoChonkDenseQuant::NvFp4, true) &&
          !nemochonk_should_quantize_dense_mat(GGML_BF16, 32, 256, NemoChonkDenseQuant::Q8_0, false) &&
          !nemochonk_should_quantize_dense_mat(GGML_BF16, 80, 96, NemoChonkDenseQuant::NvFp4, false) &&
          nemochonk_should_quantize_dense_mat(GGML_BF16, 80, 128, NemoChonkDenseQuant::NvFp4, false) &&
          nemochonk_should_quantize_dense_mat(GGML_F16, 64, 96, NemoChonkDenseQuant::Fp8, false),
          "should_quantize_dense_mat: alignment and sensitive-role guards");
    check(nemochonk_dense_quant_bytes(64, 128, NemoChonkDenseQuant::Q8_0) == 64u * 4u * 34u &&
          nemochonk_dense_quant_bytes(64, 128, NemoChonkDenseQuant::Fp8) == 64u * 132u &&
          nemochonk_dense_quant_bytes(64, 128, NemoChonkDenseQuant::NvFp4) == 64u * (64u + 8u + 4u),
          "dense_quant_bytes: exact byte formulas");

    NemoChonkConfig dcfg;
    dcfg.n_layer = 2; dcfg.hidden = 256; dcfg.vocab = 512;
    dcfg.n_head = 4; dcfg.n_kv_head = 1; dcfg.head_dim = 64;
    dcfg.idx_n_head = 2; dcfg.idx_head_dim = 64; dcfg.idx_top_k = 128;
    dcfg.gdp_n_head = 4; dcfg.gdp_dk = 64; dcfg.gdp_dv = 64; dcfg.gdp_inner = 256; dcfg.gdp_conv_k = 4; dcfg.gdp_r = 2;
    dcfg.hc_mult = 2; dcfg.n_expert = 4; dcfg.n_expert_used = 2; dcfg.n_expert_shared = 1;
    dcfg.moe_latent_dim = 128; dcfg.ff_dense_default = 512; dcfg.ff_exp_default = 256;
    dcfg.layers.resize(2);
    dcfg.layers[0].is_gdp = true; dcfg.layers[0].has_dense_ffn = true; dcfg.layers[0].ff_dense = 512;
    dcfg.layers[1].is_gdp = false; dcfg.layers[1].n_kv_heads = 1; dcfg.layers[1].has_moe = true; dcfg.layers[1].ff_exp = 256;
    GgufFile gd;
    auto put_t = [&](const std::string & nm, uint32_t ty, uint64_t ne0, uint64_t ne1 = 0) {
        GgufTensor t;
        t.type = ty;
        t.ne = ne1 ? std::vector<uint64_t>{ne0, ne1} : std::vector<uint64_t>{ne0};
        t.bytes = (ty == GGML_BF16 ? 2u : 4u) * ne0 * (ne1 ? ne1 : 1u);
        gd.tensors[nm] = std::move(t);
    };
    put_t("output.weight", GGML_BF16, 256, 1024);  // intentionally larger than ffn_up to verify head is excluded from dequant_half
    put_t("blk.0.attn_q.weight", GGML_BF16, 256, 256);
    put_t("blk.0.ffn_up.weight", GGML_BF16, 256, 512);
    put_t("blk.0.ffn_down.weight", GGML_BF16, 512, 256);
    put_t("blk.0.ssm_alpha.weight", GGML_BF16, 256, 64);
    put_t("blk.1.attn_q.weight", GGML_BF16, 256, 256);
    put_t("blk.1.ffn_gate_inp.weight", GGML_BF16, 256, 64);
    put_t("blk.1.ffn_latent_down.weight", GGML_BF16, 256, 128);
    const auto p_off = nemochonk_plan_vram(gd, dcfg, 4096, false, false, 0, NemoChonkDenseQuant::Off, 0, /*mma=*/true);
    const auto p_q8_mma = nemochonk_plan_vram(gd, dcfg, 4096, false, false, 0, NemoChonkDenseQuant::Q8_0, 0, /*mma=*/true);
    const auto p_q8_nomma = nemochonk_plan_vram(gd, dcfg, 4096, false, false, 0, NemoChonkDenseQuant::Q8_0, 0, /*mma=*/false);
    const auto p_fp8 = nemochonk_plan_vram(gd, dcfg, 4096, false, false, 0, NemoChonkDenseQuant::Fp8, 0, /*mma=*/true);
    const auto p_fp4 = nemochonk_plan_vram(gd, dcfg, 4096, false, false, 0, NemoChonkDenseQuant::NvFp4, 0, /*mma=*/true);
    check(p_fp4.non_expert_bytes < p_fp8.non_expert_bytes &&
          p_fp8.non_expert_bytes < p_q8_mma.non_expert_bytes &&
          p_q8_mma.non_expert_bytes < p_off.non_expert_bytes &&
          p_fp4.head_bytes < p_fp8.head_bytes &&
          p_fp8.head_bytes < p_q8_mma.head_bytes &&
          p_q8_mma.head_bytes < p_off.head_bytes,
          "plan_vram: dense quant reduces non_expert_bytes & head_bytes (NvFp4 < Fp8 < Q8_0 < Off)");

    // Non-MMA Q8_0 requantization (no fused native GEMM, no INT8 prefill) reserves permanent FP16 dequant_half
    // sized to the largest non-head projection (blk.0.ffn_up = 512x256, excluding 1024x256 output.weight).
    const uint64_t expected_q8_dq = 512u * 256u * 2u;
    check(p_q8_mma.scratch_per_rank_bytes == p_off.scratch_per_rank_bytes &&
          p_q8_nomma.scratch_per_rank_bytes - p_q8_mma.scratch_per_rank_bytes == expected_q8_dq,
          "plan_vram: requantized Q8_0 budgets permanent dequant_half on non-MMA cards and omits it on MMA cards");

    // Native MXFP8 on non-MMA cards omits permanent dequant_half and reserves only the activation FP8 scratch,
    // while Blackwell (mma + mxfp8_native) adds exact cuBLASLt unpack/scale/workspace scratch and non-native
    // non-MMA FP8 (no INT8 prefill) reserves permanent dequant_half.
    const auto p_fp8_nomma = nemochonk_plan_vram(gd, dcfg, 4096, false, false, 0, NemoChonkDenseQuant::Fp8, 0, /*mma=*/false, /*mxfp8_native=*/false);
    const auto p_fp8_nat_nomma = nemochonk_plan_vram(gd, dcfg, 4096, false, false, 0, NemoChonkDenseQuant::Fp8, 0, /*mma=*/false, /*mxfp8_native=*/true);
    const auto p_fp8_nat_mma = nemochonk_plan_vram(gd, dcfg, 4096, false, false, 0, NemoChonkDenseQuant::Fp8, 0, /*mma=*/true, /*mxfp8_native=*/true);
    const uint64_t exp_fp8_x = 1024u * 512u + (1024u * 512u) / 32u;
    const uint64_t exp_fp8_mma_extra = 512u * 256u + (512u * 256u) / 32u + 8u * (512u + 1024u) + 524288u + (uint64_t(64) << 20);
    check(p_fp8_nomma.scratch_per_rank_bytes - p_off.scratch_per_rank_bytes == expected_q8_dq &&
          p_fp8_nat_nomma.scratch_per_rank_bytes - p_off.scratch_per_rank_bytes == exp_fp8_x &&
          p_fp8_nat_mma.scratch_per_rank_bytes - p_fp8_nat_nomma.scratch_per_rank_bytes == exp_fp8_mma_extra,
          "plan_vram: MXFP8 scratch omits dequant_half when mxfp8_native and matches exact CUDA/HIP scratch formulas");

    // Stored GGML_MXFP8 dense weights behave identically across Blackwell, Ampere (i8 on/off), RDNA4, and RDNA3,
    // and rows % 16 != 0 falls back to permanent dequant_half even when mxfp8_native is true.
    GgufFile gd_mx = gd;
    for (const char * nm : {"output.weight", "blk.0.attn_q.weight", "blk.0.ffn_up.weight",
                            "blk.0.ffn_down.weight", "blk.1.attn_q.weight", "blk.1.ffn_latent_down.weight"}) {
        auto & t = gd_mx.tensors.at(nm);
        t.type = GGML_MXFP8;
        t.bytes = t.ne[1] * (t.ne[0] + t.ne[0] / 32u);
    }
    const auto p_mx_st_rdna4 = nemochonk_plan_vram(gd_mx, dcfg, 4096, false, false, 0, NemoChonkDenseQuant::Off, 0, /*mma=*/false, /*mxfp8_native=*/true);
    const auto p_mx_st_rdna3 = nemochonk_plan_vram(gd_mx, dcfg, 4096, false, false, 0, NemoChonkDenseQuant::Off, 0, /*mma=*/false, /*mxfp8_native=*/false);
    const auto p_mx_st_bw = nemochonk_plan_vram(gd_mx, dcfg, 4096, false, false, 0, NemoChonkDenseQuant::Off, 0, /*mma=*/true, /*mxfp8_native=*/true);
    const auto p_mx_st_amp_i8 = nemochonk_plan_vram(gd_mx, dcfg, 4096, false, true, 0, NemoChonkDenseQuant::Off, 0, /*mma=*/true, /*mxfp8_native=*/false);
    const auto p_mx_st_amp_no = nemochonk_plan_vram(gd_mx, dcfg, 4096, false, false, 0, NemoChonkDenseQuant::Off, 0, /*mma=*/true, /*mxfp8_native=*/false);
    check(p_mx_st_rdna4.non_expert_bytes == p_fp8_nat_nomma.non_expert_bytes &&
          p_mx_st_rdna4.scratch_per_rank_bytes == p_fp8_nat_nomma.scratch_per_rank_bytes &&
          p_mx_st_rdna3.scratch_per_rank_bytes == p_fp8_nomma.scratch_per_rank_bytes &&
          p_mx_st_bw.scratch_per_rank_bytes == p_fp8_nat_mma.scratch_per_rank_bytes &&
          p_mx_st_amp_no.scratch_per_rank_bytes - p_off.scratch_per_rank_bytes == expected_q8_dq &&
          p_mx_st_amp_i8.scratch_per_rank_bytes > p_off.scratch_per_rank_bytes + (uint64_t(32) << 20),
          "plan_vram: stored GGML_MXFP8 matches requantized Fp8 across RDNA4/RDNA3/Blackwell/Ampere");
    {
        GgufFile gd_mx_odd = gd_mx;
        auto & t = gd_mx_odd.tensors.at("blk.0.attn_q.weight");
        t.ne = {256u, 200u};  // rows % 16 != 0 -> not eligible for native FP8 WMMA/MMA
        t.bytes = 200u * (256u + 8u);
        uint64_t dq_b = 0, fp8_b = 0, fp8_r = 0;
        (void) nemochonk_dense_vram_bytes(gd_mx_odd, "blk.0.attn_q.weight", &dq_b, nullptr, nullptr, nullptr,
                                          false, NemoChonkDenseQuant::Off, false, /*mma=*/false, /*mxfp8_native=*/true,
                                          &fp8_b, &fp8_r);
        check(dq_b == 200u * 256u * 2u && fp8_b == 0u && fp8_r == 0u,
              "dense_vram_bytes: GGML_MXFP8 with rows % 16 != 0 falls back to permanent dequant_half");
    }

    // Stored GGML_Q8_0 dense weights behave identically: dequant_half reserved when !mma (or cols % 64 != 0).
    GgufFile gd_q8 = gd;
    for (const char * nm : {"output.weight", "blk.0.attn_q.weight", "blk.0.ffn_up.weight",
                            "blk.0.ffn_down.weight", "blk.1.attn_q.weight", "blk.1.ffn_latent_down.weight"}) {
        auto & t = gd_q8.tensors.at(nm);
        t.type = GGML_Q8_0;
        t.bytes = t.ne[1] * (t.ne[0] / 32u) * 34u;
    }
    const auto p_q8_st_mma = nemochonk_plan_vram(gd_q8, dcfg, 4096, false, false, 0, NemoChonkDenseQuant::Off, 0, /*mma=*/true);
    const auto p_q8_st_nomma = nemochonk_plan_vram(gd_q8, dcfg, 4096, false, false, 0, NemoChonkDenseQuant::Off, 0, /*mma=*/false);
    check(p_q8_st_mma.non_expert_bytes == p_q8_mma.non_expert_bytes &&
          p_q8_st_mma.scratch_per_rank_bytes == p_q8_mma.scratch_per_rank_bytes &&
          p_q8_st_nomma.scratch_per_rank_bytes == p_q8_nomma.scratch_per_rank_bytes,
          "plan_vram: stored GGML_Q8_0 matches requantized Q8_0 bytes and scratch on MMA & non-MMA cards");
    {
        GgufFile gd_q8_narrow = gd_q8;
        auto & t = gd_q8_narrow.tensors.at("blk.0.attn_q.weight");
        t.ne = {96u, 256u};
        t.bytes = 256u * 3u * 34u;
        uint64_t dq_mma = 0;
        (void) nemochonk_dense_vram_bytes(gd_q8_narrow, "blk.0.attn_q.weight", &dq_mma, nullptr, nullptr, nullptr,
                                          false, NemoChonkDenseQuant::Off, false, /*mma=*/true);
        check(dq_mma == 256u * 96u * 2u, "dense_vram_bytes: Q8_0 with cols % 64 != 0 reserves dequant_half even on MMA");
    }

    // Stored GGML_NVFP4G dense weights planned with Off must match BF16 planned with NvFp4
    // (same runtime weight bytes and zero permanent dequant_half reservation on MMA cards).
    GgufFile gd_stored = gd;
    for (const char * nm : {"output.weight", "blk.0.attn_q.weight", "blk.0.ffn_up.weight",
                            "blk.0.ffn_down.weight", "blk.1.attn_q.weight", "blk.1.ffn_latent_down.weight"}) {
        auto & t = gd_stored.tensors.at(nm);
        const uint64_t cols = t.ne[0];
        const uint64_t rows = t.ne[1];
        t.type = GGML_NVFP4G;
        t.bytes = rows * (cols / 128u) * 76u;
    }
    const auto p_stored = nemochonk_plan_vram(gd_stored, dcfg, 4096, false, false, 0, NemoChonkDenseQuant::Off, 0, /*mma=*/true);
    const auto p_stored_nomma = nemochonk_plan_vram(gd_stored, dcfg, 4096, false, false, 0, NemoChonkDenseQuant::Off, 0, /*mma=*/false);
    const auto p_fp4_nomma = nemochonk_plan_vram(gd, dcfg, 4096, false, false, 0, NemoChonkDenseQuant::NvFp4, 0, /*mma=*/false);
    check(p_stored.non_expert_bytes == p_fp4.non_expert_bytes &&
          p_stored.head_bytes == p_fp4.head_bytes &&
          p_stored.scratch_per_rank_bytes == p_fp4.scratch_per_rank_bytes &&
          p_stored_nomma.scratch_per_rank_bytes == p_fp4_nomma.scratch_per_rank_bytes &&
          p_fp4_nomma.scratch_per_rank_bytes - p_fp4.scratch_per_rank_bytes == expected_q8_dq,
          "plan_vram: stored GGML_NVFP4G matches NvFp4 bytes and scratch on MMA (no dequant_half) and non-MMA (dequant_half)");
    // BF16 planned with Off keeps no dequant buffer; on MMA cards stored GGML_NVFP4G keeps no dequant buffer either,
    // while non-MMA cards budget permanent dequant_half (sized to gdp_fused for stored Off when GDP layers exist,
    // and to the largest non-head projection for load-time NvFp4 where sensitive alpha/beta stay BF16).
    constexpr uint64_t kCap = uint64_t(8) << 30;
    const uint64_t expected_gdp_dq =
        (uint64_t(dcfg.gdp_n_head) * uint64_t(dcfg.gdp_dk) * uint64_t(1 + dcfg.gdp_r) +
         uint64_t(dcfg.gdp_inner) * uint64_t(1 + dcfg.gdp_r) +
         uint64_t(dcfg.gdp_n_head) * uint64_t(1 + dcfg.gdp_r)) *
        uint64_t(dcfg.hidden) * 2u;
    const auto b_off = nemochonk_plan_budget(gd, dcfg, 4096, kCap, -1, false, true, 4096, NemoChonkDenseQuant::Off, 0, /*mma=*/true);
    const auto b_stored_mma = nemochonk_plan_budget(gd_stored, dcfg, 4096, kCap, -1, false, true, 4096, NemoChonkDenseQuant::Off, 0, /*mma=*/true);
    const auto b_stored_nomma = nemochonk_plan_budget(gd_stored, dcfg, 4096, kCap, -1, false, true, 4096, NemoChonkDenseQuant::Off, 0, /*mma=*/false);
    const auto b_fp4_nomma = nemochonk_plan_budget(gd, dcfg, 4096, kCap, -1, false, true, 4096, NemoChonkDenseQuant::NvFp4, 0, /*mma=*/false);
    check(b_off.fixed_device_bytes - b_stored_mma.fixed_device_bytes ==
              (p_off.non_expert_bytes + p_off.head_bytes) - (p_stored.non_expert_bytes + p_stored.head_bytes) &&
          b_fp4_nomma.fixed_device_bytes - b_stored_mma.fixed_device_bytes == expected_q8_dq &&
          b_stored_nomma.fixed_device_bytes - b_stored_mma.fixed_device_bytes == expected_gdp_dq,
          "plan_budget: stored GGML_NVFP4G and requantized NvFp4 omit dequant_half on MMA and reserve it on non-MMA");

    // Budget planner threads mxfp8_native cleanly for both stored GGML_MXFP8 (Off) and BF16 (--dense-quant fp8).
    const auto b_mx_rdna4 = nemochonk_plan_budget(gd_mx, dcfg, 4096, kCap, -1, false, true, 4096,
                                                  NemoChonkDenseQuant::Off, 0, /*mma=*/false, /*mxfp8_native=*/true);
    const auto b_fp8_rdna4 = nemochonk_plan_budget(gd, dcfg, 4096, kCap, -1, false, true, 4096,
                                                   NemoChonkDenseQuant::Fp8, 0, /*mma=*/false, /*mxfp8_native=*/true);
    const auto b_fp8_rdna3 = nemochonk_plan_budget(gd, dcfg, 4096, kCap, -1, false, true, 4096,
                                                   NemoChonkDenseQuant::Fp8, 0, /*mma=*/false, /*mxfp8_native=*/false);
    const auto b_fp8_bw = nemochonk_plan_budget(gd, dcfg, 4096, kCap, -1, false, true, 4096,
                                                NemoChonkDenseQuant::Fp8, 0, /*mma=*/true, /*mxfp8_native=*/true);
    check(b_mx_rdna4.fixed_device_bytes == b_fp8_rdna4.fixed_device_bytes &&
          b_fp8_rdna4.fixed_device_bytes - b_fp8_rdna3.fixed_device_bytes == exp_fp8_x - expected_q8_dq &&
          b_fp8_bw.fixed_device_bytes - b_fp8_rdna4.fixed_device_bytes == exp_fp8_mma_extra,
          "plan_budget: native MXFP8 (stored & requantized) excludes dequant_half and budgets FP8 scratch");
    // Context-selection boundary: choosing a tight cap where RDNA4 fits 32K while staged-ws Blackwell
    // (+64 MiB cuBLASLt workspace) must shrink context to fit.
    {
        NemoChonkConfig bcfg = dcfg;
        bcfg.layers[1].has_moe = false;
        bcfg.layers[1].has_dense_ffn = true;
        bcfg.layers[1].ff_dense = 512;
        bcfg.n_kv_head = 16;
        bcfg.head_dim = 256;  // ~32 MiB KV per 16K context so 32K vs 4K spans Blackwell's 64 MiB workspace
        const auto b_r4_32k = nemochonk_plan_budget(gd, bcfg, 32768, kCap, -1, false, false, 4096,
                                                    NemoChonkDenseQuant::Fp8, 0, /*mma=*/false, /*mxfp8_native=*/true);
        const uint64_t tight_cap = b_r4_32k.fixed_device_bytes + b_r4_32k.keep_free_bytes + (uint64_t(4) << 20);
        const auto b_r4_tight = nemochonk_plan_budget(gd, bcfg, 32768, tight_cap, -1, false, true, 4096,
                                                      NemoChonkDenseQuant::Fp8, 0, /*mma=*/false, /*mxfp8_native=*/true);
        const auto b_bw_tight = nemochonk_plan_budget(gd, bcfg, 32768, tight_cap, -1, false, true, 4096,
                                                      NemoChonkDenseQuant::Fp8, 0, /*mma=*/true, /*mxfp8_native=*/true);
        check(b_r4_tight.fits && b_r4_tight.chosen_context == 32768u &&
              b_bw_tight.fits && b_bw_tight.chosen_context < 32768u,
              "plan_budget: native FP8 scratch boundary preserves RDNA4 32K context while shrinking staged-ws Blackwell");
    }
}

}  // namespace nemochonk_plan_tests
