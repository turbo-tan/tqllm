#pragma once
// NemoChonk (Mistral 5 Nano 95B-A7B & Flash 422B-A24B) architecture configuration,
// dual-dialect GGUF tensor resolver (llama.cpp PR #35028 / HF canonical AND Maya-L),
// schema validation, and shared load-time normalization helpers (no CUDA headers).
#include "gguf.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace tqllm {

enum class NemoChonkDialect : uint8_t {
    LlamaCpp = 0,  // Canonical 40-block GGUF (llama.cpp PR #35028 & native HF arch_nemochonk.cpp)
    Maya = 1,      // Maya-L lossless repack (raw Megatron layers.0..71.*, raw logits/A_log, separate q/k/v conv1d)
};

enum class NemoChonkRole : uint8_t {
    // Global tensors
    TokenEmbd,
    Output,
    OutputNorm,
    HcHeadRead,
    // Per-block common
    AttnNorm,
    HcAttnRead,
    HcAttnWrite,
    HcAttnMix,
    // Mixer: GDP or DSA-MQA
    AttnQ,
    AttnK,
    AttnV,
    AttnOut,
    // GDP specific
    AttnGate,
    SsmAlpha,
    SsmBeta,
    SsmA,
    SsmDtBias,
    SsmNorm,
    SsmConv1d,  // LlamaCpp merged conv1d; Maya uses separate Q/K/V conv1d below
    MayaQConv1d,
    MayaKConv1d,
    MayaVConv1d,
    // DSA Lightning Indexer specific
    IdxQNormW,
    IdxQNormB,
    IdxKNormW,
    IdxKNormB,
    IdxAttnQB,
    IdxAttnK,
    IdxProj,
    // FFN common
    FfnNorm,
    HcFfnRead,
    HcFfnWrite,
    HcFfnMix,
    // Dense FFN
    FfnUp,
    FfnDown,
    // Latent Shortcut MoE
    HcMoeRead,
    FfnPreExpNorm,
    FfnGateInp,
    ExpProbsBias,
    FfnLatentDown,
    FfnLatentUp,
    FfnRoutedNorm,
    FfnUpExps,
    FfnDownExps,
    FfnUpShexp,
    FfnDownShexp,
    // Native MTP (Multi-Token Prediction) head
    MtpEnorm,
    MtpHnorm,
    MtpEhProj,
    MtpFinalNorm,
};

struct NemoChonkLayerCfg {
    bool is_gdp = false;       // true: GDP ('M'), false: DSA NoPE MQA ('*')
    bool has_dense_ffn = false;  // '-'
    bool has_moe = false;        // 'E'
    int n_kv_heads = 0;        // 0 for GDP, 1 for DSA-MQA
    int ff_dense = 0;          // 12288 on dense FFN layers, else 0
    int ff_exp = 0;            // 4096 on MoE layers, else 0
    int megatron_mixer = 0;    // Maya dialect: layers.<idx> for mixer (and MoE when has_moe)
    int megatron_dense = -1;   // Maya dialect: layers.<idx> for dense FFN
};

struct NemoChonkConfig {
    NemoChonkDialect dialect = NemoChonkDialect::LlamaCpp;

    int n_layer = 0;          // paired trunk blocks (40 for Nano 95B)
    int n_layer_nextn = 0;    // 0 or 1 (optional embedded MTP)
    bool has_mtp = false;     // true when MTP tensors (mtp.*, blk.<n_layer>.nextn.*, or mtp_layers.0.*) are present
    bool mtp_blk_layout = false;  // LlamaCpp dialect: true for blk.<n_layer>.nextn.* / blk.<n_layer>.*, false for mtp.*
    int mtp_depth = 0;        // default MTP rollout depth (3 for NemoChonk Nano)
    int hidden = 0;           // 3072
    int vocab = 0;            // 262144

    // Attention (NoPE Sparse MQA)
    int n_head = 0;           // 16
    int n_kv_head = 1;        // 1
    int head_dim = 256;       // 256
    float rms_eps = 1e-5f;
    float idx_norm_eps = 1e-6f;

    // DSA Lightning Indexer
    int idx_n_head = 4;
    int idx_head_dim = 128;
    int idx_top_k = 2048;

    // Gated DeltaProduct (GDP)
    int gdp_n_head = 24;      // ssm.group_count == ssm.time_step_rank
    int gdp_dk = 128;         // ssm.state_size
    int gdp_dv = 64;          // ssm.inner_size / gdp_n_head
    int gdp_inner = 1536;     // ssm.inner_size
    int gdp_conv_k = 4;       // ssm.conv_kernel
    int gdp_r = 3;            // num_householder
    float gdp_decay_min = 0.0f;  // < 0 clamps decay g to [gdp_decay_min, 0]
    bool gdp_v_hr_order = false;     // true when attn_v + v_conv1d stay in Mistral (H, R, dv) order (e.g. EXL3 dv=64)
    bool gdp_beta_hr_order = false;  // true when ssm_beta stays in Mistral (H, R) order (e.g. EXL3 w_beta)

    // Wide Residual (Hyper-Connections)
    int hc_mult = 3;
    float hc_max_forget = 0.1f;

    // Latent Shortcut MoE
    int n_expert = 512;
    int n_expert_used = 10;
    int n_expert_shared = 1;
    int moe_latent_dim = 768;
    int ff_dense_default = 12288;
    int ff_exp_default = 4096;
    int ff_shared = 0;           // shared expert hidden dim (0 -> ff_exp_default)
    int mtp_ff_exp = 0;          // MTP routed & shared expert hidden dim (0 -> shared_ff())
    float routed_scale = 3.16f;
    bool expert_weights_norm = true;  // NORMALIZED_SIGMOID
    bool router_bias_on_logits = false;  // false: bias in score (sigmoid) space; true: logit space
    float relu_clamp = 16.0f;         // (relu_clamp * tanh(relu(x) / relu_clamp))^2

    std::vector<NemoChonkLayerCfg> layers;

    int shared_ff() const noexcept { return ff_shared > 0 ? ff_shared : ff_exp_default; }
    int mtp_ff() const noexcept { return mtp_ff_exp > 0 ? mtp_ff_exp : shared_ff(); }
    int max_ff_exp() const noexcept {
        int m = std::max(ff_exp_default, has_mtp ? mtp_ff() : 0);
        for (const auto & lc : layers) m = std::max(m, lc.ff_exp);
        return m;
    }
    int max_ff() const noexcept { return std::max({1, ff_dense_default, max_ff_exp(), shared_ff()}); }

    int n_gdp_layers() const;
    int n_attn_layers() const;
    int n_moe_layers() const;
    int n_dense_layers() const;
    int gdp_conv_channels() const {
        const uint64_t per_h = uint64_t(gdp_dk) + uint64_t(gdp_r) * (uint64_t(gdp_dk) + uint64_t(gdp_dv));
        return int(uint64_t(gdp_n_head) * per_h);
    }
};

bool nemochonk_is_arch(const std::string & arch);
bool is_nemochonk_gguf(const std::string & path);

NemoChonkConfig nemochonk_parse_config(const GgufFile & g);
uint32_t nemochonk_eos_id(const GgufFile & g, const NemoChonkConfig & cfg);
std::string nemochonk_tensor_name(const NemoChonkConfig & cfg, int blk, NemoChonkRole role);
std::string nemochonk_mtp_tensor_name(const NemoChonkConfig & cfg, NemoChonkRole role);
void nemochonk_validate_schema(const GgufFile & g, const NemoChonkConfig & cfg);

// Shared load-time normalization helpers (handle both Maya raw weights and LlamaCpp pre-transformed weights).
std::vector<float> nemochonk_read_f32_tensor(const GgufFile & g, const std::string & name);
std::vector<float> nemochonk_load_hc_read(const GgufFile & g, const NemoChonkConfig & cfg, int blk, NemoChonkRole role);
std::vector<float> nemochonk_load_hc_write(const GgufFile & g, const NemoChonkConfig & cfg, int blk, NemoChonkRole role);
std::vector<float> nemochonk_load_hc_mix(const GgufFile & g, const NemoChonkConfig & cfg, int blk, NemoChonkRole role);
std::vector<float> nemochonk_load_ssm_a(const GgufFile & g, const NemoChonkConfig & cfg, int blk);
std::vector<float> nemochonk_load_conv1d(const GgufFile & g, const NemoChonkConfig & cfg, int blk);

// Auto-discover a single sibling *-MTP.gguf / mtp.gguf in a HF folder ("" if none; throws if >1 match).
std::string nemochonk_discover_mtp_sidecar(const std::string & model_path);

// Overlay an external sidecar MTP GGUF (single or split) onto an open LlamaCpp-dialect NemoChonk GgufFile.
void nemochonk_overlay_mtp_gguf(GgufFile & base, const std::string & mtp_path);

// Permute rows from Mistral (H, R, block_rows) -> canonical (R, H, block_rows) on raw row-major bytes.
std::vector<char> nemochonk_reorder_householder_bytes(const std::vector<char> & raw, size_t row_bytes,
                                                      int H, int R, int block_rows);

}  // namespace tqllm
