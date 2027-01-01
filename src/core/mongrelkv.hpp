#pragma once
// Fail-closed Mindfall MongrelKV (MKKV v1/v2, MHSP v1/v2, CHSP v1/v2) verification,
// descriptor-pinned POSIX confinement, FP64 RoPE rebasing, prefix-cache isolation,
// two-phase hydration planning, and speculative-rollback prefix boundary guards.
//
// All binary wire codecs, quantization/dequantization, FP64 RoPE math, CRC32/SHA-256/
// RFC-2104 HMAC-SHA256, closed-schema manifest parsing, and openat(O_NOFOLLOW) I/O are
// delegated directly to the canonical <mongrelkv.h> single-header library (zero duplicated
// wire codec code).

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#ifndef TQLLM_ENABLE_MONGRELKV
#define TQLLM_ENABLE_MONGRELKV 0
#endif

namespace tqllm {

class MongrelKvHostCache;

#if SIZE_MAX > 0xFFFFFFFFu
inline constexpr size_t kMongrelKvMaxPageBytes = static_cast<size_t>(2048ULL * 1024ULL * 1024ULL);
inline constexpr size_t kMongrelKvDefaultInlineBytes = static_cast<size_t>(1024ULL * 1024ULL * 1024ULL);
inline constexpr size_t kMongrelKvDefaultDecodedBytes = static_cast<size_t>(4096ULL * 1024ULL * 1024ULL);
inline constexpr size_t kMongrelKvHardMaxPageBytes = static_cast<size_t>(4096ULL * 1024ULL * 1024ULL);
inline constexpr size_t kMongrelKvHardMaxDecodedBytes = static_cast<size_t>(16384ULL * 1024ULL * 1024ULL);
#else
inline constexpr size_t kMongrelKvMaxPageBytes = 256u * 1024u * 1024u;
inline constexpr size_t kMongrelKvDefaultInlineBytes = 256u * 1024u * 1024u;
inline constexpr size_t kMongrelKvDefaultDecodedBytes = 1024u * 1024u * 1024u;
inline constexpr size_t kMongrelKvHardMaxPageBytes = kMongrelKvMaxPageBytes;
inline constexpr size_t kMongrelKvHardMaxDecodedBytes = kMongrelKvDefaultDecodedBytes;
#endif
inline constexpr size_t kMongrelKvMaxManifestBytes = 4u * 1024u * 1024u;

enum class MongrelKvFormat : uint8_t {
    Unknown = 0,
    Mkkv = 1,
    Mhsp = 2,
    Chsp = 3,
};

enum class MongrelKvErrorKind : uint8_t {
    None = 0,
    Disabled,
    Security,
    Validation,
    UnsupportedArchitecture,
};

enum class MongrelKvRopeStyle : uint8_t {
    None = 0,
    Gemma4Proportional = 1,
    NeoX = 2,
    Norm = 3,
};

enum class MongrelKvQuant : uint8_t {
    Bf16 = 1,
    Int8Group32 = 2,
    Int4Group32 = 3,
};

enum class MongrelKvStageMode : uint8_t {
    FullHostF32AndBf16 = 0,  // Populates owned k_f32/v_f32 and k_bf16/v_bf16 (default, conformance/export).
    Bf16Direct = 1,          // Engine upload fast path: omits host FP32; zero-copy BF16 view when possible.
};

struct MongrelKvError {
    MongrelKvErrorKind kind = MongrelKvErrorKind::None;
    std::string code;
    std::string message;

    bool ok() const noexcept { return kind == MongrelKvErrorKind::None; }
    static MongrelKvError success() { return {}; }
    static MongrelKvError make(MongrelKvErrorKind k, std::string c, std::string msg) {
        return {k, std::move(c), std::move(msg)};
    }
};

// Volatile zero-wipe helper for HMAC key buffers.
#if TQLLM_ENABLE_MONGRELKV
void mongrelkv_secure_wipe(void * ptr, size_t len) noexcept;
#else
inline void mongrelkv_secure_wipe(void * ptr, size_t len) noexcept {
    volatile uint8_t * p = static_cast<volatile uint8_t *>(ptr);
    for (size_t i = 0; i < len; ++i) p[i] = 0;
}
#endif

// Attribution for which policy layer determined an effective MongrelKV byte ceiling.
enum class MongrelKvLimitSource : uint8_t {
    Default = 0,
    Env = 1,
    ConfigDisk = 2,
    ConfigInline = 3,
    ConfigDecoded = 4,
};

struct MongrelKvResolvedLimits {
    size_t disk_bytes = kMongrelKvMaxPageBytes;
    size_t inline_bytes = kMongrelKvDefaultInlineBytes;
    size_t decoded_bytes = kMongrelKvDefaultDecodedBytes;
    MongrelKvLimitSource disk_source = MongrelKvLimitSource::Default;
    MongrelKvLimitSource inline_source = MongrelKvLimitSource::Default;
    MongrelKvLimitSource decoded_source = MongrelKvLimitSource::Default;
};

struct MongrelKvExportOptions {
    MongrelKvQuant quant = MongrelKvQuant::Int4Group32;
    bool global_only = true;
    bool inline_target = false;
    std::optional<MongrelKvResolvedLimits> limits;
};

// Process-level fail-closed MongrelKV configuration.
// Disabled by default (allowed_page_dirs empty and allow_inline_pages == false),
// incurring zero overhead on standard inference requests.
struct MongrelKvConfig {
    std::vector<std::string> allowed_page_dirs;
    bool allow_inline_pages = false;
    bool allow_export = false;
    size_t max_page_bytes = kMongrelKvMaxPageBytes;
    size_t max_inline_bytes = kMongrelKvDefaultInlineBytes;
    size_t max_decoded_bytes = kMongrelKvDefaultDecodedBytes;
    bool has_explicit_max_page_bytes = false;
    bool has_explicit_max_inline_bytes = false;
    bool has_explicit_max_decoded_bytes = false;

    std::vector<uint8_t> hmac_key;
    bool require_manifest = false;
    bool require_checksum = false;
    bool require_system_prompt_sha256 = false;
    std::string expected_system_prompt_sha256;
    bool require_base_fingerprint = false;
    std::string expected_vo_basis_sha256;
    bool check_is_oscar_rv_folded = false;
    bool expected_is_oscar_rv_folded = false;

    std::string expected_model_fingerprint;
    std::string expected_tokenizer_fingerprint;
    std::string expected_adapter_fingerprint;
    std::string expected_prefix_token_sha256;

    bool allow_sparse_swa_compaction = true;
    // Opt-in immutable disk path cache (disabled by default to preserve per-request TOCTOU reads).
    bool immutable_path_cache = false;

    ~MongrelKvConfig() {
        if (!hmac_key.empty()) {
            mongrelkv_secure_wipe(hmac_key.data(), hmac_key.size());
        }
    }
    MongrelKvConfig() = default;
    MongrelKvConfig(const MongrelKvConfig &) = default;
    MongrelKvConfig & operator=(const MongrelKvConfig &) = default;
    MongrelKvConfig(MongrelKvConfig &&) noexcept = default;
    MongrelKvConfig & operator=(MongrelKvConfig &&) noexcept = default;

    static MongrelKvConfig disabled() { return {}; }
    bool is_enabled() const noexcept {
#if TQLLM_ENABLE_MONGRELKV
        return !allowed_page_dirs.empty() || allow_inline_pages;
#else
        return false;
#endif
    }

    // Load a trusted operator-configured mindfall_base_fingerprint.json (or directory
    // containing it) and pin vo_basis_sha256 + strict boolean is_oscar_rv_folded.
    MongrelKvError load_base_fingerprint_file(const std::string & path);

    // Load a trusted operator-configured HMAC key file (O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC,
    // S_ISREG, rejects group/world-accessible Unix permissions mode & 0077 != 0, trims CR/LF).
    MongrelKvError load_hmac_key_file(const std::string & path);

    // Fail closed at startup if any --mongrel-kv-* policy flag or HMAC key was configured
    // without enabling either --enable-mongrel-kv-dir or --allow-mongrel-kv-inline.
    MongrelKvError validate_startup_policy() const;
};

// Fail-closed strict base-10 positive byte-limit parser (pure host helper; zero getenv).
// Rejects empty strings, whitespace, signs, suffixes, zero, overflow, or values > hard_max.
// Returns default_bytes when raw == nullptr (unset).
inline MongrelKvError parse_mongrelkv_byte_limit(
    const char * raw,
    const char * name,
    size_t default_bytes,
    size_t hard_max,
    size_t & out_bytes,
    bool * out_from_env = nullptr) {
    if (out_from_env) *out_from_env = false;
    const char * label = (name && *name) ? name : "byte limit";
    if (default_bytes == 0u || default_bytes > hard_max) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    std::string("invalid default for ") + label);
    }
    if (!raw) {
        out_bytes = default_bytes;
        return MongrelKvError::success();
    }
    if (raw[0] == '\0') {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    std::string("invalid ") + label + "='': expected positive integer bytes");
    }
    uint64_t acc = 0u;
    const uint64_t hard_u64 = static_cast<uint64_t>(hard_max);
    for (const unsigned char * p = reinterpret_cast<const unsigned char *>(raw); *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                        std::string("invalid ") + label + "='" + raw +
                                            "': expected base-10 positive integer bytes without signs, spaces, or suffixes");
        }
        const uint64_t d = static_cast<uint64_t>(*p - '0');
        if (d > hard_u64 || acc > (hard_u64 - d) / 10u) {
            return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                        std::string("invalid ") + label + "='" + raw +
                                            "': exceeds hard maximum " + std::to_string(hard_max) + " bytes");
        }
        acc = acc * 10u + d;
    }
    if (acc == 0u) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    std::string("invalid ") + label + "='" + raw +
                                        "': must be between 1 and " + std::to_string(hard_max) + " bytes");
    }
    out_bytes = static_cast<size_t>(acc);
    if (out_from_env) *out_from_env = true;
    return MongrelKvError::success();
}

// Fail-closed env/config limit resolvers.
// Resolution contract:
// - Both MONGRELKV_MAX_BLOB_BYTES and MONGRELKV_MAX_DECODED_BYTES are parsed fail-closed
//   using parse_mongrelkv_byte_limit() whenever set; malformed or out-of-range env values
//   always fail even when explicit MongrelKvConfig values are supplied.
// - Explicit config fields (has_explicit_* == true or value != compiled default) take
//   precedence over valid environment overrides and retain source attribution for diagnostics.
MongrelKvError mongrelkv_resolve_max_blob_bytes(size_t & out_bytes, bool * out_from_env = nullptr);
MongrelKvError mongrelkv_resolve_max_decoded_bytes(size_t & out_bytes, bool * out_from_env = nullptr);
MongrelKvError mongrelkv_resolve_effective_limits(
    const MongrelKvConfig & config,
    MongrelKvResolvedLimits & out);

#if !TQLLM_ENABLE_MONGRELKV
inline MongrelKvError MongrelKvConfig::load_base_fingerprint_file(const std::string &) {
    return MongrelKvError::make(MongrelKvErrorKind::Disabled, "mongrel_kv_disabled",
                                "built without MongrelKV support (rebuild with -DTQLLM_MONGRELKV=ON)");
}
inline MongrelKvError MongrelKvConfig::load_hmac_key_file(const std::string &) {
    return MongrelKvError::make(MongrelKvErrorKind::Disabled, "mongrel_kv_disabled",
                                "built without MongrelKV support (rebuild with -DTQLLM_MONGRELKV=ON)");
}
inline MongrelKvError MongrelKvConfig::validate_startup_policy() const {
    return MongrelKvError::success();
}
inline MongrelKvError mongrelkv_resolve_max_blob_bytes(size_t & out_bytes, bool * out_from_env) {
    out_bytes = kMongrelKvMaxPageBytes;
    if (out_from_env) *out_from_env = false;
    return MongrelKvError::success();
}
inline MongrelKvError mongrelkv_resolve_max_decoded_bytes(size_t & out_bytes, bool * out_from_env) {
    out_bytes = kMongrelKvDefaultDecodedBytes;
    if (out_from_env) *out_from_env = false;
    return MongrelKvError::success();
}
inline MongrelKvError mongrelkv_resolve_effective_limits(
    const MongrelKvConfig & config,
    MongrelKvResolvedLimits & out) {
    out.disk_bytes = config.max_page_bytes;
    out.inline_bytes = config.max_inline_bytes;
    out.decoded_bytes = config.max_decoded_bytes;
    out.disk_source = (config.has_explicit_max_page_bytes || config.max_page_bytes != kMongrelKvMaxPageBytes)
                          ? MongrelKvLimitSource::ConfigDisk : MongrelKvLimitSource::Default;
    out.inline_source = (config.has_explicit_max_inline_bytes || config.max_inline_bytes != kMongrelKvDefaultInlineBytes)
                            ? MongrelKvLimitSource::ConfigInline : MongrelKvLimitSource::Default;
    out.decoded_source = (config.has_explicit_max_decoded_bytes || config.max_decoded_bytes != kMongrelKvDefaultDecodedBytes)
                             ? MongrelKvLimitSource::ConfigDecoded : MongrelKvLimitSource::Default;
    return MongrelKvError::success();
}
#endif

// Per-request untrusted MongrelKV submission inputs.
struct MongrelKvLoadRequest {
    std::string page_path;
    std::string manifest_path;
    std::string raw_path;

    bool has_inline_page = false;
    std::vector<uint8_t> inline_page_bytes;
    std::shared_ptr<const std::vector<uint8_t>> shared_inline_page_bytes;
    struct PreverifiedPageMeta {
        MongrelKvFormat format = MongrelKvFormat::Unknown;
        uint32_t n_tokens = 0;
        uint32_t crc32 = 0;
        std::string sha256;
    };
    std::optional<PreverifiedPageMeta> preverified_page_meta;
    bool has_inline_manifest = false;
    std::string inline_manifest_json;
    bool has_inline_raw = false;
    std::vector<uint8_t> inline_raw_bytes;

    std::string tenant_id;
    uint32_t pos_offset = 0;
    std::optional<uint32_t> captured_token_origin;
    std::optional<uint32_t> expected_crc32;
    std::string expected_sha256;
    std::string request_system_prompt_sha256;
    std::string request_base_fingerprint;

    // Effective request-level context extracted by the serving layer.
    bool has_observed_system_prompt = false;
    std::string observed_system_prompt;
    bool is_completions_endpoint = false;
    bool enable_thinking = false;
    bool has_multimodal = false;
};

// Integrity-pinned verified page handed from the serving layer into engine hydration.
struct MongrelKvVerifiedPage {
    MongrelKvFormat format = MongrelKvFormat::Unknown;
    std::vector<uint8_t> page_bytes;
    std::shared_ptr<const std::vector<uint8_t>> shared_page_bytes;
    uint32_t pinned_crc32 = 0;
    std::string pinned_sha256;
    uint32_t pos_offset = 0;
    uint32_t captured_token_origin = 0;
    uint32_t n_tokens = 0;
    bool allow_sparse_swa_compaction = true;
    std::string isolation_salt;  // normative "mongrelkv:<64-hex>"
    std::string effective_system_prompt_sha256;
    std::string effective_base_fingerprint;
    // True only when load_and_verify_mongrel_kv() itself hashed these immutable bytes in-process.
    bool immutable_verified = false;
    // Owning host cache invalidation generation (0 when loaded without a host cache).
    uint64_t cache_generation = 0;
    // Resolved effective byte ceilings and attribution captured during verification.
    size_t effective_max_blob_bytes = 0;
    size_t effective_max_decoded_bytes = 0;
    MongrelKvLimitSource effective_blob_source = MongrelKvLimitSource::Default;
    MongrelKvLimitSource effective_decoded_source = MongrelKvLimitSource::Default;

    const uint8_t * page_data() const noexcept {
        return !page_bytes.empty() ? page_bytes.data()
               : (shared_page_bytes ? shared_page_bytes->data() : nullptr);
    }
    size_t page_size() const noexcept {
        return !page_bytes.empty() ? page_bytes.size()
               : (shared_page_bytes ? shared_page_bytes->size() : 0u);
    }

    // Worker-side TOCTOU re-verification before mutating any live KV or recurrent buffer.
    MongrelKvError verify_pinned_integrity() const;
};

// Normative sec. 5 standard cache-salt escape ("mongrelkv:..." -> "standard:mongrelkv:...").
std::string mongrelkv_escape_standard_cache_salt(const std::string & raw_salt);

// Normative sec. 5 binary transcript isolation salt ("mongrelkv:<64-hex>").
MongrelKvError mongrelkv_derive_cache_salt(
    const std::string & tenant_id,
    uint32_t pos_offset,
    const std::string & system_prompt_sha256,
    const std::string & base_fingerprint,
    const std::vector<std::string> & page_sha256s,
    std::string & out_salt);

// Utility wrappers over canonical <mongrelkv.h> primitives.
uint32_t mongrelkv_crc32(const uint8_t * data, size_t len);
std::string mongrelkv_sha256_hex(const uint8_t * data, size_t len);
bool mongrelkv_ct_eq(const void * a, const void * b, size_t len);
MongrelKvError mongrelkv_base64_decode_bounded(
    const std::string & b64,
    size_t max_decoded_bytes,
    std::vector<uint8_t> & out,
    MongrelKvLimitSource limit_source = MongrelKvLimitSource::Default);

// Load, decode, cryptographically verify, and pin an MKKV / MHSP / CHSP page.
// When `host_cache` is non-null, reuses bounded digest/immutable-path caches owned by the caller.
MongrelKvError load_and_verify_mongrel_kv(
    const MongrelKvConfig & config,
    const MongrelKvLoadRequest & req,
    MongrelKvVerifiedPage & out_page,
    MongrelKvHostCache * host_cache = nullptr);

// ---- Two-Phase Atomic Hydration Planners ----

struct MkkvTargetLayerContract {
    uint16_t layer_id = 0;
    bool is_global = false;
    bool has_kv = true;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    MongrelKvRopeStyle rope_style = MongrelKvRopeStyle::None;
    uint32_t rope_dim = 0;
    double rope_base = 10000.0;
    double freq_scale = 1.0;
    bool has_k_norm_after_rope = false;
    double ext_factor = 0.0;
    std::vector<double> freq_factors;  // empty or rope_dim / 2
};

struct MkkvTargetContract {
    uint32_t context_length = 0;
    bool is_recurrent_model = false;
    std::vector<MkkvTargetLayerContract> layers;
};

struct MkkvStagedLayer {
    uint16_t layer_id = 0;
    bool is_global = false;
    uint32_t n_tokens = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    std::vector<float> k_f32;     // [n_tokens, n_kv_heads * head_dim]
    std::vector<float> v_f32;     // [n_tokens, n_kv_heads * head_dim]
    std::vector<uint16_t> k_bf16; // [n_tokens, n_kv_heads * head_dim]
    std::vector<uint16_t> v_bf16; // [n_tokens, n_kv_heads * head_dim]
    // Non-owning little-endian BF16 views into MongrelKvVerifiedPage::page_data() (Bf16Direct mode).
    const uint8_t * k_bf16_view = nullptr;
    const uint8_t * v_bf16_view = nullptr;
    size_t k_bf16_view_elems = 0;
    size_t v_bf16_view_elems = 0;

    const void * k_bf16_raw() const noexcept {
        return k_bf16_view ? static_cast<const void *>(k_bf16_view)
                           : static_cast<const void *>(k_bf16.data());
    }
    const void * v_bf16_raw() const noexcept {
        return v_bf16_view ? static_cast<const void *>(v_bf16_view)
                           : static_cast<const void *>(v_bf16.data());
    }
    size_t k_bf16_elems() const noexcept { return k_bf16_view ? k_bf16_view_elems : k_bf16.size(); }
    size_t v_bf16_elems() const noexcept { return v_bf16_view ? v_bf16_view_elems : v_bf16.size(); }
    size_t k_bf16_bytes() const noexcept { return k_bf16_elems() * sizeof(uint16_t); }
    size_t v_bf16_bytes() const noexcept { return v_bf16_elems() * sizeof(uint16_t); }
};

struct MkkvHydrationPlan {
    uint32_t pos_offset = 0;
    uint32_t captured_token_origin = 0;
    int64_t delta_pos = 0;
    uint32_t n_tokens = 0;
    uint32_t new_position = 0;
    bool sparse_global_only = false;
    uint32_t swa_skip_lo = 0;
    uint32_t swa_skip_hi = 0;
    std::vector<uint16_t> skipped_swa_layers;
    std::vector<MkkvStagedLayer> layers;
};

// Phase 1 (pure host, zero live-state mutation): TOCTOU re-verify, decode MKKV v1/v2,
// enforce full global-layer coverage & empty-SWA compaction rules, apply FP64 RoPE
// rebasing via mk_rope_rebase_keys_f32_checked, and stage finite FP32 + BF16 planes.
MongrelKvError plan_mkkv_hydration(
    const MongrelKvVerifiedPage & verified,
    const MkkvTargetContract & target,
    MkkvHydrationPlan & out_plan,
    MongrelKvStageMode stage_mode = MongrelKvStageMode::FullHostF32AndBf16);

// Direct FP64 RoPE rebasing wrapper over mk_rope_rebase_keys_f32_checked.
MongrelKvError mongrelkv_rebase_rope_keys_f32(
    std::vector<float> & keys,
    size_t n_vecs,
    int64_t delta_pos,
    MongrelKvRopeStyle style,
    size_t head_dim,
    size_t rope_dim,
    double rope_base,
    double freq_scale,
    bool has_k_norm_after_rope,
    double ext_factor,
    const std::vector<double> & freq_factors);

// Encode MKKV v1 or v2 mixed page from FP32 K/V layers (for GPU/RAM/SSD tiering round-trip).
struct MkkvExportLayer {
    uint16_t layer_id = 0;
    bool is_global = true;
    uint32_t head_dim = 0;
    MongrelKvQuant quant = MongrelKvQuant::Bf16;
    std::vector<float> k_f32;
    std::vector<float> v_f32;
};

MongrelKvError encode_mkkv_page(
    uint8_t scope_id,
    bool version2_mixed,
    MongrelKvQuant v1_quant,
    uint32_t n_tokens,
    uint16_t n_kv_heads,
    const std::vector<MkkvExportLayer> & layers,
    bool strict_bolt_geometry,
    std::vector<uint8_t> & out_bytes,
    const MongrelKvConfig * config = nullptr,
    bool inline_target = false);

MongrelKvError encode_mkkv_page(
    uint8_t scope_id,
    bool version2_mixed,
    MongrelKvQuant v1_quant,
    uint32_t n_tokens,
    uint16_t n_kv_heads,
    const std::vector<MkkvExportLayer> & layers,
    bool strict_bolt_geometry,
    std::vector<uint8_t> & out_bytes,
    const MongrelKvResolvedLimits & limits,
    bool inline_target = false);

// ---- Hybrid MHSP (Qwen4Exp / Flash-Next: GDN + QSA + Indexer + PLE) ----

struct MhspTargetContract {
    bool supports_mhsp = false;
    uint32_t context_length = 0;
    uint32_t vocab_size = 0;
    uint32_t n_layers = 0;
    uint32_t n_gdn = 0;
    uint32_t n_qsa = 0;
    uint32_t qsa_kv_heads = 0;
    uint32_t qsa_head_dim = 0;
    uint32_t gdn_conv_dim = 0;
    uint32_t gdn_conv_kernel = 0;
    uint32_t gdn_n_heads = 0;
    uint32_t gdn_head_dim = 0;
    uint32_t idx_head_dim = 0;
    uint32_t idx_pool_stride = 0;
    uint32_t ple_conv_k = 0;
    uint32_t ple_ngram = 0;
    uint32_t ple_dim = 0;
    // Per-layer mapping: 1 = GDN, 2 = QSA, 3 = MTP (empty => accept wire layer_types directly).
    std::vector<uint8_t> layer_types;
    std::vector<uint32_t> slot_indices;  // gdn_idx or qsa_idx per layer_id (optional)
};

struct MhspStagedLayer {
    uint32_t layer_id = 0;
    uint32_t slot_index = 0;
    uint8_t layer_type = 0;  // 0=GDN, 1=QSA, 2=MTP
    bool has_kv = false;
    bool has_conv = false;
    bool has_gdn = false;
    bool has_indexer = false;
    std::vector<float> k_f32;
    std::vector<float> v_f32;
    std::vector<uint16_t> k_bf16;
    std::vector<uint16_t> v_bf16;
    const void * k_bf16_raw() const noexcept { return static_cast<const void *>(k_bf16.data()); }
    const void * v_bf16_raw() const noexcept { return static_cast<const void *>(v_bf16.data()); }
    size_t k_bf16_bytes() const noexcept { return k_bf16.size() * sizeof(uint16_t); }
    size_t v_bf16_bytes() const noexcept { return v_bf16.size() * sizeof(uint16_t); }
    std::vector<float> conv_state;
    std::vector<float> gdn_state;
    uint32_t idx_n_pooled = 0;
    uint32_t idx_ring_len = 0;
    std::vector<float> idx_pooled;
    std::vector<float> idx_ring_linearized;  // linearized in chronological order [0..idx_ring_len)
};

struct MhspHydrationPlan {
    uint32_t n_pos = 0;
    uint32_t tmax = 0;
    bool has_ple = false;
    uint32_t ple_index = 0;
    std::vector<float> ple_conv;
    std::vector<uint32_t> tok_hist;
    std::vector<MhspStagedLayer> layers;
};

MongrelKvError plan_mhsp_hydration(
    const MongrelKvVerifiedPage & verified,
    const MhspTargetContract & target,
    MhspHydrationPlan & out_plan,
    MongrelKvStageMode stage_mode = MongrelKvStageMode::FullHostF32AndBf16);

// ---- Hybrid CHSP (Nemotron-H / Cascade 3: Mamba-2 + Pure-NoPE Attention) ----

struct ChspTargetContract {
    bool supports_chsp = false;
    uint32_t context_length = 0;
    uint32_t n_mamba = 0;
    uint32_t n_attn = 0;
    uint32_t ssm_conv_channels = 0;
    uint32_t ssm_conv_kernel = 0;
    uint32_t ssm_n_heads = 0;
    uint32_t ssm_head_dim = 0;
    uint32_t ssm_d_state = 0;
    uint32_t attn_kv_heads = 0;
    uint32_t attn_head_dim = 0;
    uint32_t rope_dim = 0;  // MUST be 0 (pure NoPE)
    // Optional exact layer pattern string (e.g. "M-M-*M-...") verified against CHSP header when non-empty.
    std::string expected_layer_pattern;
};

struct ChspStagedMambaLayer {
    uint32_t mamba_idx = 0;
    std::vector<float> conv_state;  // [ssm_conv_channels * (ssm_conv_kernel - 1)]
    std::vector<float> ssm_state;   // [ssm_n_heads * ssm_head_dim * ssm_d_state]
};

struct ChspStagedAttnLayer {
    uint32_t attn_idx = 0;
    std::vector<float> k_f32;
    std::vector<float> v_f32;
    std::vector<uint16_t> k_bf16;
    std::vector<uint16_t> v_bf16;
    const void * k_bf16_raw() const noexcept { return static_cast<const void *>(k_bf16.data()); }
    const void * v_bf16_raw() const noexcept { return static_cast<const void *>(v_bf16.data()); }
    size_t k_bf16_bytes() const noexcept { return k_bf16.size() * sizeof(uint16_t); }
    size_t v_bf16_bytes() const noexcept { return v_bf16.size() * sizeof(uint16_t); }
};

struct ChspHydrationPlan {
    uint32_t n_pos = 0;
    uint32_t tmax = 0;
    uint32_t rope_dim = 0;
    std::vector<ChspStagedMambaLayer> mamba_layers;
    std::vector<ChspStagedAttnLayer> attn_layers;
    std::vector<float> last_hidden;
};

MongrelKvError plan_chsp_hydration(
    const MongrelKvVerifiedPage & verified,
    const ChspTargetContract & target,
    ChspHydrationPlan & out_plan,
    MongrelKvStageMode stage_mode = MongrelKvStageMode::FullHostF32AndBf16);

// ---- Speculative Decoding Rollback Prefix Guard ----

// Protects injected MongrelKV prefix positions [0, injected_prefix_end_) from speculative
// draft/verify rollback, truncation, or overwrite.
class MongrelKvSpecGuard {
public:
    MongrelKvSpecGuard() = default;
    explicit MongrelKvSpecGuard(uint32_t injected_prefix_end, std::string prefix_sha256 = {})
        : injected_prefix_end_(injected_prefix_end), prefix_sha256_(std::move(prefix_sha256)) {}

    bool active() const noexcept { return injected_prefix_end_ > 0; }
    uint32_t injected_prefix_end() const noexcept { return injected_prefix_end_; }
    const std::string & pinned_prefix_sha256() const noexcept { return prefix_sha256_; }

    void arm(uint32_t injected_prefix_end, std::string prefix_sha256 = {}) {
        injected_prefix_end_ = injected_prefix_end;
        prefix_sha256_ = std::move(prefix_sha256);
    }
    void disarm() noexcept {
        injected_prefix_end_ = 0;
        prefix_sha256_.clear();
    }

    // Any speculative verify pass MUST begin at or past the injected prefix boundary.
    bool can_verify_at(uint32_t verify_pos) const noexcept {
        return verify_pos >= injected_prefix_end_;
    }

    // Verify a host/staged copy of the injected prefix bytes matches the pinned SHA-256.
    bool verify_prefix_bytes(const uint8_t * data, size_t len) const {
#if TQLLM_ENABLE_MONGRELKV
        if (prefix_sha256_.empty()) return true;
        const std::string actual = mongrelkv_sha256_hex(data, len);
        return actual.size() == prefix_sha256_.size() &&
               mongrelkv_ct_eq(actual.data(), prefix_sha256_.data(), actual.size());
#else
        (void) data; (void) len;
        return true;
#endif
    }

private:
    uint32_t injected_prefix_end_ = 0;
    std::string prefix_sha256_;
};

// Lower bound on attended KV positions for Gemma 4 SWA layers after sparse global-only hydration:
// returns `swa_skip_hi` when `donor_layer` was skipped so both chunked prefill (`rows > 1`) and
// single-token decode (`rows == 1`) attend strictly to `[max(swa_start, swa_skip_hi), q_pos]`.
inline int gemma4_effective_swa_min_pos(
    bool is_swa,
    uint32_t kv_source_donor,
    const std::vector<uint8_t> & swa_skip_layer,
    uint32_t swa_skip_lo,
    uint32_t swa_skip_hi,
    uint32_t pos) noexcept {
    const bool donor_skipped =
        kv_source_donor < swa_skip_layer.size() && swa_skip_layer[kv_source_donor] != 0u;
    if (is_swa && donor_skipped && swa_skip_hi > swa_skip_lo && pos >= swa_skip_hi) {
        return static_cast<int>(swa_skip_hi);
    }
    return 0;
}

// Select canonical MKKV scope_id for exported layers:
// - Bolt E4B global set {5, 11, 17, 23} -> scope 4 (MK_SCOPE_FA_5_11_17_23)
// - Any other 1..64 strictly ascending global-only layer set (e.g. Gemma 4 30L [5,11,17,23,29],
//   Gemma 4 60L [5,11,17,23,29,35,41,47,53,59], Gemma 4 E2B [4,9,14], or pure-GQA) -> scope 8 (MK_SCOPE_GENERIC_GLOBAL)
// - Exact Bolt E4B full KV-owning range 0..23 -> scope 0 (MK_SCOPE_FULL_0_23)
// - Any other mixed/invalid layer set fails closed (returns std::nullopt).
inline std::optional<uint8_t> select_mkkv_export_scope(
    const std::vector<uint16_t> & layer_ids,
    const std::vector<uint8_t> & is_global_flags) {
    if (layer_ids.empty() || layer_ids.size() != is_global_flags.size()) {
        return std::nullopt;
    }
    bool all_global = true;
    for (size_t i = 0; i < layer_ids.size(); ++i) {
        if (i > 0u && layer_ids[i] <= layer_ids[i - 1u]) {
            return std::nullopt;
        }
        if (is_global_flags[i] == 0u) {
            all_global = false;
        }
    }
    if (all_global) {
        if (layer_ids.size() == 4u &&
            layer_ids[0] == 5u && layer_ids[1] == 11u &&
            layer_ids[2] == 17u && layer_ids[3] == 23u) {
            return static_cast<uint8_t>(4u);
        }
        if (layer_ids.size() <= 64u) {
            return static_cast<uint8_t>(8u);
        }
        return std::nullopt;
    }
    if (layer_ids.size() == 24u) {
        for (size_t i = 0; i < 24u; ++i) {
            const bool exp_glob = (i == 5u || i == 11u || i == 17u || i == 23u);
            if (layer_ids[i] != static_cast<uint16_t>(i) || (is_global_flags[i] != 0u) != exp_glob) {
                return std::nullopt;
            }
        }
        return static_cast<uint8_t>(0u);
    }
    return std::nullopt;
}

// Effective Gemma 4 SWA window under sparse MongrelKV compaction: indexes `swa_skip_layer`
// by `kv_source_donor` so consumer layers with `has_kv == false` sharing an uncovered SWA donor
// apply the same empty-SWA mask as their donor instead of attending to stale donor KV rows.
inline int gemma4_effective_swa_window(
    bool is_swa,
    uint32_t n_swa,
    uint32_t kv_source_donor,
    const std::vector<uint8_t> & swa_skip_layer,
    uint32_t swa_skip_lo,
    uint32_t swa_skip_hi,
    uint32_t pos) noexcept {
    int swa_win = is_swa ? static_cast<int>(n_swa) : 0;
    const bool donor_skipped =
        kv_source_donor < swa_skip_layer.size() && swa_skip_layer[kv_source_donor] != 0u;
    if (is_swa && donor_skipped && swa_skip_hi > swa_skip_lo && pos >= swa_skip_hi) {
        const uint32_t valid_post = pos - swa_skip_hi + 1u;
        if (valid_post < static_cast<uint32_t>(swa_win)) {
            swa_win = static_cast<int>(valid_post);
        }
    }
    return swa_win;
}

// Compare a CHSP wire layer_pattern against the loaded Nemotron-H expected pattern.
// Accepts canonical CHSP markers ('M' Mamba-2, 'A' or '*' Attention, '-' DenseMlp, 'E' MoE),
// normalizing 'A' and '*' identically and allowing compact stateful-only wire patterns
// (e.g. "MMA" / "MM*") to match full-trunk expected patterns (e.g. "M-M*-E").
bool chsp_layer_pattern_matches(const std::string & wire_pat, const std::string & expected_pat);

// Transpose canonical CHSP Mamba-2 conv_state from tap-major [hist, d_conv_ch]
// into Nemotron-H CUDA kernel channel-major layout [d_conv_ch, hist]
// (`dst[c * hist + k] = src[k * d_conv_ch + c]`).
MongrelKvError transpose_chsp_conv_to_channel_major(
    const std::vector<float> & tap_major,
    uint32_t hist,
    uint32_t d_conv_ch,
    std::vector<float> & out_channel_major);

// Dynamically discovered MongrelKV capability descriptor for /props and fail-closed dispatch.
struct MongrelKvCapabilities {
    bool supports_mongrel_kv = false;
    bool supports_hybrid = false;
    std::string format;  // "mkkv", "mhsp", "chsp", or ""
    std::vector<uint32_t> attn_layers;
    std::vector<uint32_t> recr_layers;
};

// Read-only per-engine GPU hydrated source cache counters (identical layout regardless of TQLLM_ENABLE_MONGRELKV).
struct MongrelKvGpuCacheStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t headroom_skips = 0;
    uint64_t hit_fallbacks = 0;
    uint64_t rollbacks = 0;
    size_t entries = 0;
    size_t bytes = 0;
};

// Bounded GPU hydrated source cache capacity & VRAM headroom policy (defaults match mongrelkv_cache.hpp constants).
struct MongrelKvGpuCacheLimits {
    size_t max_entries = 8u;
    size_t max_bytes = 512u * 1024u * 1024u;
    size_t min_free_bytes = 1024u * 1024u * 1024u;
};

// Permute Qwen4 GDN V-heads between HF grouped (`qh * (nv/nk) + v`) and GGUF tiled (`v * nk + qh`)
// ordering for both recurrent state `[nv, dv, dk]` and conv1d state `[dconv-1, 2*nk*dk + nv*dv]`.
MongrelKvError permute_gdn_state_v_heads(
    const std::vector<float> & src,
    uint32_t nk,
    uint32_t nv,
    uint32_t head_elems,
    bool hf_to_gguf,
    std::vector<float> & dst);

MongrelKvError permute_gdn_conv_v_channels(
    const std::vector<float> & src,
    uint32_t taps,
    uint32_t nk,
    uint32_t nv,
    uint32_t dk,
    uint32_t dv,
    bool hf_to_gguf,
    std::vector<float> & dst);

// Encode canonical MHSP / CHSP v1 or v2 wire pages via mk_mhsp_encode / mk_chsp_encode.
// `rec_quant`: 0 = FP32 (v1), 1 = Int8Group32 (v2), 2 = BF16 (v2).
// `kv_type`: 0 = FP16, 1 = Q8_0.
MongrelKvError encode_mhsp_page(
    const MhspHydrationPlan & plan,
    const MhspTargetContract & contract,
    uint32_t hidden_size,
    uint32_t hc,
    uint32_t gdn_nk,
    uint32_t gdn_dk,
    uint8_t kv_type,
    uint8_t rec_quant,
    std::vector<uint8_t> & out_bytes);

MongrelKvError encode_chsp_page(
    const ChspHydrationPlan & plan,
    const ChspTargetContract & contract,
    uint32_t hidden_size,
    uint32_t n_heads,
    uint32_t ssm_n_groups,
    uint32_t ssm_inner_size,
    uint8_t kv_type,
    uint8_t rec_quant,
    std::vector<uint8_t> & out_bytes);

// Qwen4 MHSP QSA indexer import mapping: MHSP idx_pooled stores post-RMSNorm, post-RoPE
// pooled block keys, which map directly to QsaRawKeyCache::normalized_ (not pre-norm pooled_).
struct MhspQsaImportArgs {
    int normalized_blocks = 0;
    bool pass_pooled = false;
    bool pass_normalized = false;
};

inline MhspQsaImportArgs mhsp_qsa_import_args(
    bool has_pooled, uint32_t idx_n_pooled, int n_pos, int pool_stride) noexcept {
    if (!has_pooled || idx_n_pooled == 0u || n_pos <= 0 || pool_stride <= 0) return {};
    const int max_blocks = n_pos / pool_stride;
    const int nb = static_cast<int>(std::min<uint32_t>(idx_n_pooled, static_cast<uint32_t>(max_blocks)));
    if (nb <= 0) return {};
    return {nb, false, true};
}

// Qwen4 MHSP suffix prefill allows opt-in native MTP speculative decoding when single-slot,
// non-split, non-self-spec, MTP expert cache is loaded, and drafts > 0 (MTP KV starts empty at 0
// and records suffix-scoped pairs [mk_pos .. mk_pos + suffix_len) with zero prefix leakage).
// Multi-slot, layer-split, self-spec, DFlash2-only, or drafts <= 0 fail closed to false.
inline bool mhsp_prefill_uses_mtp(
    bool mk_active, bool has_mtp_cache, int drafts, bool self_spec,
    bool split = false, size_t nslots = 1) noexcept {
    if (!has_mtp_cache || drafts <= 0 || self_spec) return false;
    if (mk_active && (split || nslots != 1)) return false;
    return true;
}

// DFlash2 remains disabled on MHSP requests because MHSP pages do not carry prefix hidden states.
inline bool mhsp_prefill_uses_dflash(bool mk_active, bool request_uses_dflash) noexcept {
    return !mk_active && request_uses_dflash;
}

// Bounded suffix + reply MTP KV / QSA indexer capacity under active MHSP (rounded up to 1024
// rows and clamped to trunk_cap). Non-MHSP requests keep full trunk_cap unchanged.
inline int mhsp_mtp_capacity_rows(
    bool mk_active, size_t suffix_len, size_t reply_reserve, int drafts, int trunk_cap) noexcept {
    if (trunk_cap <= 0) return 0;
    if (!mk_active) return trunk_cap;
    const size_t cap = static_cast<size_t>(trunk_cap);
    const size_t ahead = static_cast<size_t>(drafts > 0 ? drafts : 0) + 16u;
    if (suffix_len >= cap || reply_reserve >= cap - suffix_len || ahead >= cap - suffix_len - reply_reserve) {
        return trunk_cap;
    }
    const size_t need = suffix_len + reply_reserve + ahead;
    const size_t rounded = ((need > 0u ? need : 1u) + 1023u) / 1024u * 1024u;
    return static_cast<int>(std::min<size_t>(cap, rounded));
}

// Verify suffix-scoped MTP KV alignment with trunk position under active MHSP:
//   trunk_pos == mk_pos + mtp_len, mtp_len >= mtp_floor >= 1.
inline bool mhsp_mtp_offset_invariant_ok(
    uint32_t mk_pos, int trunk_pos, int mtp_len, int mtp_floor) noexcept {
    if (mk_pos == 0u || mtp_floor < 1 || mtp_len < mtp_floor) return false;
    return static_cast<int64_t>(trunk_pos) ==
           static_cast<int64_t>(mk_pos) + static_cast<int64_t>(mtp_len);
}

// Verify speculative verify/rollback never crosses below the injected MHSP prefix boundary
// or the suffix-scoped MTP floor: spec_pos0 >= mk_pos + mtp_floor, accepted_m >= 1,
// and mtp_len >= mtp_floor.
inline bool mhsp_rollback_floor_ok(
    uint32_t mk_pos, int spec_pos0, int accepted_m, int mtp_len, int mtp_floor) noexcept {
    if (mk_pos == 0u || accepted_m < 1 || mtp_floor < 1 || mtp_len < mtp_floor) return false;
    const int64_t suffix_end = static_cast<int64_t>(mk_pos) + static_cast<int64_t>(mtp_floor);
    if (static_cast<int64_t>(spec_pos0) < suffix_end) return false;
    const int64_t committed_pos = static_cast<int64_t>(spec_pos0) + static_cast<int64_t>(accepted_m);
    return committed_pos > static_cast<int64_t>(mk_pos) && committed_pos >= suffix_end + 1;
}

}  // namespace tqllm
