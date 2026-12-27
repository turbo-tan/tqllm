#pragma once
// Muse family (Muse Glimmer 30B dense, Muse Spark latent-space MoE) GGUF metadata parser,
// tensor-inventory / shape validator, and tier memory-budget planner.
#include "gguf.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace tqllm {

enum class MuseArchKind {
    Glimmer,
    Spark,
};

enum class MuseVariant {
    Unknown,
    Glimmer30B,
    Spark816B_A42B,
};

// Optional multimodal / vision projector metadata carried alongside Muse checkpoints or mmproj files.
struct MuseVisionMeta {
    bool has_vision = false;
    std::string projector_type;
    float layer_norm_eps = 1e-6f;
    uint32_t spatial_merge_size = 0;
    uint32_t patch_size = 0;
    uint32_t patch_temporal = 2;
    uint32_t sparse_factor = 4;
};

struct MuseHparams {
    MuseArchKind arch_kind = MuseArchKind::Glimmer;
    MuseVariant variant = MuseVariant::Unknown;
    std::string arch_name = "muse-glimmer";

    uint32_t vocab_size = 0;
    uint32_t n_ctx = 131072;
    uint32_t n_layer = 0;
    uint32_t n_embd = 0;
    uint32_t n_head = 0;
    uint32_t n_head_kv = 0;
    uint32_t n_embd_head_k = 0;
    uint32_t n_embd_head_v = 0;
    uint32_t n_rot = 0;
    uint32_t n_ff = 0;

    // Muse Spark latent-space MoE hyperparameters (0 for dense Muse Glimmer).
    uint32_t moe_latent_size = 0;
    uint32_t n_ff_exp = 0;
    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;
    float expert_weights_scale = 1.0f;
    uint32_t expert_gating_func = 2;  // sigmoid in llama.cpp ExpertGatingFuncType
    bool expert_weights_norm = true;

    // Hybrid sliding-window (RoPE) vs global full-attention (NoPE) schedule.
    uint32_t n_swa = 0;
    std::vector<bool> is_swa_layer;
    float rope_freq_base = 10000.0f;
    float rope_freq_base_swa = 10000.0f;
    // GGUF checkpoints unpermute Q/K at conversion time for interleaved (NORM) RoPE; raw HF uses NeoX rotate_half.
    bool interleaved_rope = true;

    // Norm epsilons and output scaling.
    // Muse Glimmer uses a dedicated post_norm_eps (1e-8) for post-attention and post-FFN norms.
    // GGUF conversion folds the +1.0 offset of centered layer norms into the stored weights.
    float f_norm_rms_eps = 1e-6f;
    float f_post_norm_eps = 1e-8f;
    float f_logit_scale = 1.0f;
    float f_final_logit_softcapping = 0.0f;
    bool centered_norms_folded = true;

    MuseVisionMeta vision;

    bool is_swa(uint32_t layer) const;
    // Muse applies RoPE on sliding-window layers and NoPE on global full-attention layers.
    bool uses_rope(uint32_t layer) const { return is_swa(layer); }
    float layer_rope_base(uint32_t layer) const { return is_swa(layer) ? rope_freq_base_swa : rope_freq_base; }
    bool has_moe() const { return arch_kind == MuseArchKind::Spark; }
    uint32_t swa_layer_count() const;
    uint32_t global_layer_count() const;
    uint32_t q_dim() const { return n_head * n_embd_head_k; }
    uint32_t kv_dim() const { return n_head_kv * n_embd_head_k; }
    float attn_scale() const;
};

struct MuseTensorSpec {
    std::string name;
    std::vector<uint64_t> ne;
};

struct MuseTierFit {
    const char * name = "";
    uint64_t total_bytes = 0;
    uint64_t usable_bytes = 0;
    bool fits = false;
    int64_t headroom_bytes = 0;
};

struct MuseMemoryPlan {
    uint64_t weight_bytes = 0;
    uint64_t kv_bytes_swa = 0;
    uint64_t kv_bytes_global = 0;
    uint64_t kv_bytes_total = 0;
    uint64_t activation_scratch_bytes = 0;
    uint64_t mmproj_bytes = 0;
    uint64_t total_bytes = 0;
    uint32_t swa_ring_positions = 0;
    std::vector<MuseTierFit> tiers;
};

bool is_muse_gguf_arch(const std::string & arch);
bool is_muse_gguf(const std::string & path);

MuseVariant muse_detect_variant(MuseArchKind kind, uint32_t n_layer);
const char * muse_variant_name(MuseVariant v);

// Parses muse-glimmer.* or muse-spark.* GGUF metadata keys into validated MuseHparams.
MuseHparams muse_parse_hparams(const GgufFile & gguf);

// Detects whether layer 0 carries fused attn_qkv.weight (--fuse-qkv) instead of separate attn_q/k/v.
bool muse_uses_fused_qkv(const GgufFile & gguf, const MuseHparams & hp);

// Exact required tensor names and shapes (ne[0] = contiguous column dim) for a Muse GGUF checkpoint.
std::vector<MuseTensorSpec> muse_expected_tensors(const MuseHparams & hp, bool fused_qkv = false);
std::vector<std::string> muse_required_tensors(const MuseHparams & hp, bool fused_qkv = false);

// Validates metadata hparams, presence, and exact tensor shapes in gguf (supports fused and unfused QKV).
void muse_validate_gguf(const GgufFile & gguf);

// Parameter count and weight-size estimators (supports out6k recipes where embd/head stay at Q6_K).
uint64_t muse_text_param_count(const MuseHparams & hp);
uint64_t muse_estimate_weights_bytes(const MuseHparams & hp, double main_bpw, double embd_head_bpw = 6.5625);
uint64_t muse_gguf_weights_bytes(const GgufFile & gguf);

// KV-cache and end-to-end hardware tier planner (16 GB, 24 GB, GB10 128 GB, Mac 48 GB / 128 GB).
uint32_t muse_swa_ring_size(uint32_t n_swa, uint32_t context, uint32_t max_batch = 64);
MuseMemoryPlan muse_plan_memory(
    const MuseHparams & hp,
    uint64_t weight_bytes,
    uint32_t context,
    uint32_t slots = 1,
    uint32_t kv_bytes_per_elem = 2,
    bool swa_ring_buffer = true,
    uint64_t mmproj_bytes = 0);

struct MuseExactColEntry {
    uint64_t weight_bytes = 0;
    int exact_cols = 0;
};

// Returns the byte-weighted median max_exact_cols() in [1, 64] across dense body weights (defaults to 64 if empty).
int muse_dominant_exact_cols(const std::vector<MuseExactColEntry> & entries);

// Caps per-slot speculative drafts in multi-slot batched verify so total verified tokens stay within exact_col_cap.
int muse_batch_want_cap(int live_slots, int drafting_slots, int exact_col_cap, int max_drafts_per_slot = 15);

// True when the CUDA Muse engine has a direct quantized/BF16 token-embedding gather kernel for ggml type `t`.
bool muse_has_native_embed_type(uint32_t t);

// Short display name for a native Muse token-embedding ggml type (or "other").
const char * muse_embed_type_name(uint32_t t);

// Placement rule for Muse token_embd.weight: mode < 0 = auto, 0 = GPU VRAM, > 0 = mapped host RAM.
// Auto offloads only on discrete GPUs with mapped-host support when keeping embeddings in VRAM exceeds avail_vram.
bool muse_should_embed_on_host(int mode, bool integrated, bool can_map_host,
                               uint64_t embd_bytes, uint64_t need_with_embd, uint64_t avail_vram);

// True when the candidate GPU budget fits without adding another `--split layer` rank.
// Keeping embeddings in VRAM uses the initial VMM budget (`need_init_with_embd`); when moving embeddings to host RAM
// is what avoids a split, requires the full context (`need_full_with_embd - embd_bytes`) to fit so KV growth past
// 64K does not OOM while another visible GPU sits idle.
bool muse_fits_vram_with_embed_host(int mode, bool integrated, bool can_map_host,
                                    uint64_t embd_bytes, uint64_t need_init_with_embd,
                                    uint64_t need_full_with_embd, uint64_t avail_vram,
                                    uint64_t * est_need_out = nullptr);

// Working memory a loaded Muse takes on one card besides weights, K/V, drafter and images (RTX 5060 Ti: 0.5 to 0.7 GB)
constexpr uint64_t kMuseWorkBytes = 768ULL << 20;

struct MuseImagePlan {
    bool embed_on_host = false, drafter = false;
};
// One card with --mmproj: the largest image's working memory and the drafter have to fit together. First the word table goes
// to RAM (where the user left that to us), then the drafter is left out: answers come before speed. `need`: weights without
// the word table, K/V and kMuseWorkBytes. Without images or without a drafter `embed_on_host` comes back as it was.
MuseImagePlan muse_plan_images(int mode, bool integrated, bool can_map_host, bool embed_on_host, uint64_t embd_bytes,
                               uint64_t need, uint64_t draft_bytes, uint64_t image_bytes, uint64_t avail_vram);

struct MuseExactPolicy {
    bool allow_i8_prefill = false;           // Int8Gemm (W8A8) prefill GEMMs (n >= 17)
    bool allow_fp8_prefill = false;          // Fp8Gemm MXFP8 (W8A8) prefill GEMMs (n >= 256)
    bool allow_nvf4_dyn_a4 = false;          // NVF4 W4A16 dynamic E2M1 activation quantization (n >= 256)
    bool allow_f16acc_gemm = false;          // m.fmt->gemm() (TQT/TQT3/TQ4/TQV/TQ3_4S)
    bool allow_lossy_tp_transport = false;   // TP=2 sysmem BFP10/BFP15x8 allreduce staging
    bool auto_kv_q4 = false;                 // auto-downgrade global NoPE KV to Q4-g32 when VRAM lacks VMM BF16
    bool warn_auto_kv_q4 = false;            // warn under --exact on when memory forces Q4-g32 KV
};

// Per-GPU global BF16 KV bytes used by the auto Q4-g32 policy (worst rank when explicit layer counts are given).
uint64_t muse_per_gpu_global_kv_bytes(uint64_t global_kv_bf16_bytes, int world,
                                      const std::vector<uint32_t> & rank_global_layers = {},
                                      uint32_t n_global_layers = 0);

// Resolves Muse CUDA exact-mode switches with tri-state prefill_int8/prefill_fp8 (-1 auto, 0 off, 1 on).
// Throws std::invalid_argument under exact_strict if memory forces Q4-g32 KV.
MuseExactPolicy muse_resolve_exact_policy(bool exact, bool exact_strict,
                                          int prefill_int8, int prefill_fp8,
                                          bool kv_auto_empty, bool vmm_bf16_fits,
                                          bool head_dim_128, uint64_t per_gpu_global_kv_bf16_bytes,
                                          int cc_major);

}  // namespace tqllm
