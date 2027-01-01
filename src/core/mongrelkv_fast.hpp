#pragma once
// Fast host crypto, confined streaming I/O, MKKV framing/validation, and direct-to-BF16
// dequantization helpers for MongrelKV (compiled only when TQLLM_MONGRELKV=ON).

#include <mongrelkv.h>

#include "mongrelkv_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tqllm::mk_fast {

// IEEE 802.3 CRC32 (PCLMULQDQ on x86_64 when supported, constexpr slicing-by-8 fallback).
uint32_t crc32_update(uint32_t crc, const uint8_t * data, size_t len) noexcept;
uint32_t crc32(const uint8_t * data, size_t len) noexcept;
uint32_t crc32_scalar_update(uint32_t crc, const uint8_t * data, size_t len) noexcept;

// FIPS 180-4 SHA-256 (SHA-NI on x86_64 when supported, portable scalar fallback).
class Sha256 {
public:
    Sha256() noexcept;
    void update(const uint8_t * data, size_t len) noexcept;
    void final(uint8_t out_digest[MK_SHA256_BYTES]) noexcept;

private:
    uint32_t state_[8];
    uint64_t total_bits_;
    uint8_t buf_[64];
    size_t buf_len_;
};

void sha256(const uint8_t * data, size_t len, uint8_t out_digest[MK_SHA256_BYTES]) noexcept;
void sha256_scalar(const uint8_t * data, size_t len, uint8_t out_digest[MK_SHA256_BYTES]) noexcept;
std::string sha256_hex(const uint8_t * data, size_t len);
std::string bytes_to_hex(const uint8_t * bytes, size_t len);

// Compute CRC32 and SHA-256 over a contiguous buffer (in parallel when len >= 2 MiB).
void crc32_and_sha256(
    const uint8_t * data, size_t len,
    uint32_t & out_crc32,
    uint8_t out_sha256[MK_SHA256_BYTES]);

// POSIX confined bundle read (openat O_NOFOLLOW | O_DIRECTORY | O_CLOEXEC + leaf O_NONBLOCK + fstat S_ISREG)
// reading directly into out_page with fused streaming CRC32 + SHA-256 (zero duplicate buffer copy).
// Returns MK_ERR_UNSUPPORTED on platforms without the confined POSIX loader.
mk_status_t read_confined_bundle_streaming(
    const char * allowed_dir,
    const char * req_path,
    size_t max_page_bytes,
    std::vector<uint8_t> & out_page,
    uint32_t & out_page_crc32,
    uint8_t out_page_sha256[MK_SHA256_BYTES],
    bool & out_has_manifest,
    std::vector<uint8_t> & out_manifest,
    bool & out_has_raw,
    std::vector<uint8_t> & out_raw);

// Optional diagnostic detail populated when a wire or decoded FP32 ceiling is exceeded.
struct MongrelKvLimitInfo {
    uint64_t required_bytes = 0;
    uint64_t limit_bytes = 0;
    bool decoded_exceeded = false;
    bool blob_exceeded = false;
    MongrelKvLimitSource source = MongrelKvLimitSource::Default;
};

// Format an actionable size-limit error naming exact full-page required bytes and the
// effective adjustment (env var or explicit CLI/config knob) for `info.source`.
MongrelKvError format_limit_error(
    const char * fmt_label,
    const MongrelKvLimitInfo & info,
    mk_status_t st,
    const std::string & fallback_ctx);

// Confined bundle read capturing descriptor-pinned (fstat on open fds) bundle identity and
// in-place read stability directly from the files actually read (zero before/after ABA race).
// When the primary page or optional raw sidecar exceeds `max_page_bytes`, populates
// `out_limit_info` (if non-null) with the exact required file size.
mk_status_t read_confined_bundle_streaming_with_id(
    const char * allowed_dir,
    size_t dir_index,
    const char * req_path,
    size_t max_page_bytes,
    std::vector<uint8_t> & out_page,
    uint32_t & out_page_crc32,
    uint8_t out_page_sha256[MK_SHA256_BYTES],
    bool & out_has_manifest,
    std::vector<uint8_t> & out_manifest,
    bool & out_has_raw,
    std::vector<uint8_t> & out_raw,
    MongrelKvBundleFileIdentity * out_id,
    bool * out_id_stable,
    MongrelKvLimitInfo * out_limit_info = nullptr);

// Confined single-file read capturing descriptor-pinned file identity and read stability.
// When a regular file exceeds `max_bytes`, populates `out_limit_info` (if non-null) with its exact size.
mk_status_t read_confined_file_with_id(
    const char * allowed_dir,
    const char * req_path,
    size_t max_bytes,
    std::vector<uint8_t> & out_bytes,
    MongrelKvFileIdentity * out_id,
    bool * out_id_stable,
    MongrelKvLimitInfo * out_limit_info = nullptr);

// Zero-dequant MHSP v1/v2 framing, bounds, decompression-bomb, tok_hist SHA-256, and
// in-place wire finiteness validator (zero FP32 state/KV allocation).
mk_status_t mhsp_validate_metadata_only(
    const uint8_t * data,
    size_t len,
    mk_hybrid_envelope_t & out_env,
    uint32_t & out_n_pos,
    size_t max_blob_bytes = 0u,
    size_t max_decoded_bytes = 0u,
    MongrelKvLimitInfo * out_limit_info = nullptr);

// Zero-dequant CHSP v1/v2 framing, bounds, decompression-bomb, position/pattern metadata,
// and in-place wire finiteness validator (zero FP32 Mamba/KV allocation).
mk_status_t chsp_validate_metadata_only(
    const uint8_t * data,
    size_t len,
    mk_hybrid_envelope_t & out_env,
    uint32_t & out_n_pos,
    size_t max_blob_bytes = 0u,
    size_t max_decoded_bytes = 0u,
    MongrelKvLimitInfo * out_limit_info = nullptr);

// Lightweight MKKV framing view (identical bounds/header/version/scope/quant/decompression-bomb
// checks to canonical mk_mkkv_parse, with optional element finiteness validation).
struct MkkvParsedLayer {
    uint16_t layer_id = 0;
    uint16_t head_dim = 0;
    uint8_t is_global = 0;
    mk_mkkv_quant_t quant = MK_MKKV_QUANT_BF16;
    size_t n_elems = 0;
    const uint8_t * k_data = nullptr;
    size_t k_data_len = 0;
    const uint8_t * v_data = nullptr;
    size_t v_data_len = 0;
    const uint8_t * k_scales_f16 = nullptr;
    size_t k_scales_len = 0;
    const uint8_t * v_scales_f16 = nullptr;
    size_t v_scales_len = 0;
};

struct MkkvParsedPage {
    uint16_t version = 0;
    mk_mkkv_scope_t scope = MK_SCOPE_FULL_0_23;
    mk_mkkv_quant_t page_quant = MK_MKKV_QUANT_BF16;
    uint16_t group_size = 0;
    uint16_t n_kv_heads = 0;
    uint32_t n_tokens = 0;
    uint16_t n_layers = 0;
    uint8_t is_mixed_v2 = 0;
    std::vector<MkkvParsedLayer> layers;
};

mk_status_t mkkv_parse_headers(
    const uint8_t * data, size_t len, int strict_bolt_geometry, MkkvParsedPage & out,
    size_t max_blob_bytes = 0u, size_t max_decoded_bytes = 0u,
    MongrelKvLimitInfo * out_limit_info = nullptr);

mk_status_t mkkv_validate_finite_tensor(
    const uint8_t * data, size_t data_len,
    const uint8_t * scales_f16, size_t scales_len,
    mk_mkkv_quant_t quant,
    bool allow_parallel = true);

mk_status_t mkkv_parse_and_validate(
    const uint8_t * data, size_t len, int strict_bolt_geometry, MkkvParsedPage & out,
    size_t max_blob_bytes = 0u, size_t max_decoded_bytes = 0u,
    MongrelKvLimitInfo * out_limit_info = nullptr);

// Fast checked RNE FP32 -> BF16 conversion (bit-exact with mk_f32_to_bf16_finite).
mk_status_t f32_to_bf16_checked(const float * src, size_t n_elems, uint16_t * dst);

// Direct MKKV wire -> BF16 dequantization (zero FP32 host buffer; bit-exact with FP32 reference -> BF16).
mk_status_t mkkv_dequant_to_bf16(
    const uint8_t * data, size_t data_len,
    const uint8_t * scales_f16, size_t scales_len,
    mk_mkkv_quant_t quant, size_t n_elems,
    uint16_t * out_bf16,
    bool allow_parallel = true);

// Direct MKKV wire -> FP32 dequantization of a contiguous element slice (for chunked L2-hot RoPE rebase).
// For INT8_G32 and INT4_G32, elem_offset and n_elems must be multiples of 32.
mk_status_t mkkv_dequant_slice_to_f32(
    const uint8_t * data, size_t data_len,
    const uint8_t * scales_f16, size_t scales_len,
    mk_mkkv_quant_t quant, size_t elem_offset, size_t n_elems,
    float * out_f32);

// Chunked L2-hot dequantize -> FP64 RoPE rebase -> RNE BF16 (zero full-page host FP32 allocation).
mk_status_t mkkv_rebase_chunked_to_bf16(
    const MkkvParsedLayer & lv,
    size_t n_vecs,
    int64_t delta_pos,
    const mk_rope_params_t & rope_params,
    uint16_t * out_bf16);

// Run `n_jobs` independent plane tasks across up to `max_threads` worker threads, returning
// the first non-OK status in deterministic index order [0..n_jobs).
struct MkkvDirectPlaneTarget {
    const MkkvParsedLayer * layer = nullptr;
    const mk_rope_params_t * rope_params = nullptr;  // non-null only for K when delta_pos != 0
    bool is_k = true;
    std::vector<uint16_t> * dst_vec = nullptr;
    const uint8_t ** dst_view = nullptr;
    size_t * dst_view_elems = nullptr;
};

mk_status_t mkkv_stage_planes_bf16_direct(
    const std::vector<MkkvDirectPlaneTarget> & targets,
    size_t wire_len,
    size_t n_vecs,
    int64_t delta_pos,
    size_t & out_failed_idx);

// Direct hybrid MHSP/CHSP KV (F16 or Q8_0) -> BF16 dequantization (zero FP32 host buffer; bit-exact).
mk_status_t hybrid_kv_dequant_to_bf16(
    const uint8_t * data, size_t data_len,
    uint8_t kv_type, uint32_t n_pos, uint32_t n_kv_heads, uint32_t head_dim,
    uint16_t * out_bf16,
    bool allow_parallel = true);

// Scalar-only reference path exposed for unit-testing SIMD vs scalar bit-exact parity.
mk_status_t mkkv_dequant_to_bf16_scalar(
    const uint8_t * data, size_t data_len,
    const uint8_t * scales_f16, size_t scales_len,
    mk_mkkv_quant_t quant, size_t n_elems,
    uint16_t * out_bf16);

}  // namespace tqllm::mk_fast
