/*
 * mongrelkv.h — Single-header C11 / C++17 reference library for MongrelKV
 * (Mindfall Approach 2 binary memory pages: MKKV v1/v2, MHSP v1/v2, CHSP v1/v2).
 *
 * Repository: https://github.com/VisorCraft/MongrelKV
 * SPDX-License-Identifier: MIT OR Apache-2.0
 *
 * Usage:
 *   In exactly ONE C or C++ translation unit:
 *       #define MONGRELKV_IMPLEMENTATION
 *       #include "mongrelkv.h"
 *
 *   In all other translation units:
 *       #include "mongrelkv.h"
 *
 *   Optionally define MONGRELKV_STATIC before including to give all functions
 *   internal (static) linkage.
 *
 * Dependencies:
 *   - C11 libc + <math.h> (link with -lm on Unix)
 *   - POSIX.1-2008 (<fcntl.h>, <sys/stat.h>, <unistd.h>) for mk_read_file_confined().
 *     When compiling strict -std=c11 and including standard headers BEFORE mongrelkv.h,
 *     pass -D_POSIX_C_SOURCE=200809L (or -D_XOPEN_SOURCE=700) on the compiler command
 *     line so O_NOFOLLOW, O_DIRECTORY, and openat() are exposed. Inspect availability
 *     at runtime via mk_has_confined_posix_loader() (or MK_HAS_CONFINED_POSIX_LOADER
 *     in the implementation TU).
 *
 * Ownership & error-path contract:
 *   - Every decode/parse/encode/load function resets all non-NULL caller output
 *     pointers/structs to zero/NULL BEFORE validating other arguments or platform
 *     capabilities, so calling the corresponding *_free() or mk_free() after any
 *     error return is always safe.
 *
 * Security & correctness invariants:
 *   - Fail closed on bad magic, version, flags, reserved bytes, truncation,
 *     trailing bytes, size/element overflow, >256 MiB wire or expanded FP32
 *     decompression-bomb ceiling, >4 MiB manifest JSON ceiling, unknown or
 *     duplicate JSON keys, and non-finite FP32/FP16/BF16 values.
 *   - Constant-time digest & HMAC-SHA256 verification with key-pad zeroization.
 *   - Descriptor-pinned openat(..., O_NOFOLLOW | O_DIRECTORY) + leaf O_NONBLOCK
 *     + fstat(S_ISREG) confined file loading preventing traversal, symlink escape,
 *     root/intermediate directory TOCTOU races, and FIFO hangs.
 *   - Zero external library dependencies; compiles cleanly under:
 *       cc  -std=c11   -Wall -Wextra -Werror -pedantic -fsanitize=address,undefined
 *       c++ -std=c++17 -Wall -Wextra -Werror           -fsanitize=address,undefined
 */

#ifndef MONGRELKV_H_INCLUDED
#define MONGRELKV_H_INCLUDED

#if !defined(_WIN32) && !defined(_XOPEN_SOURCE) && !defined(_POSIX_C_SOURCE) && \
    !defined(_GNU_SOURCE) && !defined(__APPLE__)
#define _XOPEN_SOURCE 700
#endif

#include <limits.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
static_assert(CHAR_BIT == 8, "MongrelKV requires 8-bit bytes");
static_assert(sizeof(float) == 4, "MongrelKV requires 32-bit IEEE binary32 float");
static_assert(sizeof(double) == 8, "MongrelKV requires 64-bit IEEE binary64 double");
static_assert(sizeof(uint32_t) == 4, "MongrelKV requires 32-bit uint32_t");
#else
_Static_assert(CHAR_BIT == 8, "MongrelKV requires 8-bit bytes");
_Static_assert(sizeof(float) == 4, "MongrelKV requires 32-bit IEEE binary32 float");
_Static_assert(sizeof(double) == 8, "MongrelKV requires 64-bit IEEE binary64 double");
_Static_assert(sizeof(uint32_t) == 4, "MongrelKV requires 32-bit uint32_t");
#endif

#ifdef MONGRELKV_STATIC
#if defined(__GNUC__) || defined(__clang__)
#define MK_API static __attribute__((unused))
#else
#define MK_API static
#endif
#else
#define MK_API extern
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Constants
 * ========================================================================== */

#ifndef MK_MAX_PAGE_BYTES
#if defined(SIZE_MAX) && SIZE_MAX > 0xFFFFFFFFu
#define MK_MAX_PAGE_BYTES           ((size_t)2147483648ULL)
#else
#define MK_MAX_PAGE_BYTES           ((size_t)(256u * 1024u * 1024u))
#endif
#endif
#ifndef MK_MAX_DECODED_BYTES
#if defined(SIZE_MAX) && SIZE_MAX > 0xFFFFFFFFu
#define MK_MAX_DECODED_BYTES        ((size_t)(4ULL * 1024ULL * 1024ULL * 1024ULL))
#else
#define MK_MAX_DECODED_BYTES        ((size_t)(1024u * 1024u * 1024u))
#endif
#endif
#ifndef MK_HARD_MAX_PAGE_BYTES
#if defined(SIZE_MAX) && SIZE_MAX > 0xFFFFFFFFu
#define MK_HARD_MAX_PAGE_BYTES      ((size_t)(4ULL * 1024ULL * 1024ULL * 1024ULL))
#else
#define MK_HARD_MAX_PAGE_BYTES      MK_MAX_PAGE_BYTES
#endif
#endif
#ifndef MK_HARD_MAX_DECODED_BYTES
#if defined(SIZE_MAX) && SIZE_MAX > 0xFFFFFFFFu
#define MK_HARD_MAX_DECODED_BYTES   ((size_t)(16ULL * 1024ULL * 1024ULL * 1024ULL))
#else
#define MK_HARD_MAX_DECODED_BYTES   MK_MAX_DECODED_BYTES
#endif
#endif
#define MK_MAX_MANIFEST_BYTES       ((size_t)(4u * 1024u * 1024u))
#define MK_FINGERPRINT_BYTES        ((size_t)32u)
#define MK_SHA256_BYTES             ((size_t)32u)
#define MK_SHA256_HEX_LEN           ((size_t)64u)
#define MK_ROPE_MAX_DELTA_POS       ((int64_t)9007199254740991LL) /* 2^53 - 1 */
#define MK_ROPE_MAX_HEAD_DIM        ((size_t)65536u)
#define MK_CACHE_SALT_BUF_LEN       ((size_t)75u) /* "mongrelkv:" (10) + 64 hex + NUL */
#define MK_MONGRELKV_SALT_PREFIX    "mongrelkv:"
#define MK_STANDARD_SALT_ESCAPE_PREFIX "standard:"
#define MK_BASE_FINGERPRINT_SCHEMA_V1 "mindfall.base_vo_fingerprint.v1"
#define MK_BASE_FINGERPRINT_SCHEMA_V2 "mindfall.base_vo_fingerprint.v2"

/* MKKV (sparse global / mixed attention KV page) */
#define MK_MKKV_VERSION_V1          ((uint16_t)1u)
#define MK_MKKV_VERSION_V2          ((uint16_t)2u)
#define MK_MKKV_QUANT_MIXED_V2      ((uint8_t)0xFFu)
#define MK_MKKV_HEADER_BYTES        ((size_t)20u)
#define MK_MKKV_V1_LAYER_DESC_BYTES ((size_t)22u)
#define MK_MKKV_V2_LAYER_DESC_BYTES ((size_t)24u)
#define MK_MKKV_GROUP_SIZE          ((uint16_t)32u)
#define MK_MKKV_MAX_GENERIC_LAYERS  ((size_t)64u)

/* Bolt E4B canonical geometry */
#define MK_BOLT_N_KV_HEADS          ((uint16_t)2u)
#define MK_BOLT_LOCAL_HEAD_DIM      ((uint16_t)256u)
#define MK_BOLT_GLOBAL_HEAD_DIM     ((uint16_t)512u)

/* Shared Hybrid Envelope (MHSP / CHSP) */
#define MK_HYBRID_VERSION_V1        ((uint16_t)1u)
#define MK_HYBRID_VERSION_V2        ((uint16_t)2u)
#define MK_HYBRID_ENVELOPE_BYTES    ((size_t)152u)
#define MK_HYBRID_GROUP_SIZE        ((size_t)32u)

#define MK_HYBRID_FLAG_ENABLE_THINKING     ((uint16_t)0x0001u)
#define MK_HYBRID_FLAG_RECURRENT_MASK      ((uint16_t)0x000Eu)
#define MK_HYBRID_FLAG_RECURRENT_INT8_G32  ((uint16_t)0x0002u)
#define MK_HYBRID_FLAG_RECURRENT_BF16      ((uint16_t)0x0004u)

#define MK_HYBRID_KV_F16            ((uint8_t)0u)
#define MK_HYBRID_KV_Q8_0           ((uint8_t)1u)
#define MK_CHSP_KV_F32_REJECTED     ((uint8_t)2u)

/* MHSP (Qwen4 hybrid GDN + QSA + PLE state page) */
#define MK_MHSP_FIXED_HEADER_BYTES  ((size_t)76u)
#define MK_MHSP_LAYER_ROW_BYTES     ((size_t)16u)
#define MK_MHSP_INDEXER_RING_ENTRIES ((size_t)64u)

#define MK_MHSP_PRESENCE_KV         ((uint8_t)0x01u)
#define MK_MHSP_PRESENCE_INDEXER    ((uint8_t)0x02u)
#define MK_MHSP_PRESENCE_GDN        ((uint8_t)0x04u)
#define MK_MHSP_PRESENCE_CONV       ((uint8_t)0x08u)

#define MK_MHSP_LAYER_TYPE_GDN      ((uint8_t)1u)
#define MK_MHSP_LAYER_TYPE_QSA      ((uint8_t)2u)
#define MK_MHSP_LAYER_TYPE_MTP      ((uint8_t)3u)

/* CHSP (Cascade 3 hybrid Mamba-2 + attention/NoPE state page) */
#define MK_CHSP_FIXED_HEADER_BYTES  ((size_t)58u)

/* ============================================================================
 * Status & Enumerations
 * ========================================================================== */

typedef enum mk_status {
    MK_OK                      =   0,
    MK_ERR_INVALID_ARG         =  -1,
    MK_ERR_TRUNCATED           =  -2,
    MK_ERR_TRAILING_BYTES      =  -3,
    MK_ERR_BAD_MAGIC           =  -4,
    MK_ERR_UNSUPPORTED_VERSION =  -5,
    MK_ERR_BAD_FLAGS           =  -6,
    MK_ERR_BAD_HEADER          =  -7,
    MK_ERR_OVERFLOW            =  -8,
    MK_ERR_SIZE_LIMIT          =  -9,
    MK_ERR_NON_FINITE          = -10,
    MK_ERR_BAD_QUANT           = -11,
    MK_ERR_CRC_MISMATCH        = -12,
    MK_ERR_DIGEST_MISMATCH     = -13,
    MK_ERR_HMAC_MISMATCH       = -14,
    MK_ERR_SECURITY            = -15,
    MK_ERR_IO                  = -16,
    MK_ERR_ALLOC               = -17,
    MK_ERR_BUFFER_TOO_SMALL    = -18,
    MK_ERR_UNSUPPORTED         = -19
} mk_status_t;

typedef enum mk_format {
    MK_FORMAT_UNKNOWN = 0,
    MK_FORMAT_MKKV    = 1,
    MK_FORMAT_MHSP    = 2,
    MK_FORMAT_CHSP    = 3
} mk_format_t;

typedef enum mk_mkkv_scope {
    MK_SCOPE_FULL_0_23         = 0,
    MK_SCOPE_TOP_17_23         = 1,
    MK_SCOPE_DONOR_22_23       = 2,
    MK_SCOPE_DONOR_23_ONLY     = 3,
    MK_SCOPE_FA_5_11_17_23     = 4,
    MK_SCOPE_FA_PLUS_22        = 5,
    MK_SCOPE_FA_PLUS_TOP17     = 6,
    MK_SCOPE_TOP_11_23         = 7,
    MK_SCOPE_GENERIC_GLOBAL    = 8
} mk_mkkv_scope_t;

typedef enum mk_mkkv_quant {
    MK_MKKV_QUANT_BF16     = 0,
    MK_MKKV_QUANT_INT8_G32 = 1,
    MK_MKKV_QUANT_INT4_G32 = 2
} mk_mkkv_quant_t;

typedef enum mk_hybrid_recurrent_quant {
    MK_RECURRENT_FP32     = 0,
    MK_RECURRENT_INT8_G32 = 1,
    MK_RECURRENT_BF16     = 2
} mk_hybrid_recurrent_quant_t;

typedef enum mk_rope_style {
    MK_ROPE_PROPORTIONAL = 0, /* Gemma4 / Bolt: pairs (j, j + head_dim/2), base^(-2j / head_dim) */
    MK_ROPE_NEOX         = 1, /* NeoX split-half: pairs (j, j + rope_dim/2), base^(-2j / rope_dim) */
    MK_ROPE_NORM         = 2, /* Interleaved NORM: pairs (2j, 2j + 1), base^(-2j / rope_dim) */
    MK_ROPE_NONE         = 3  /* Pure NoPE (e.g. Cascade 3 rope_dim == 0): no-op */
} mk_rope_style_t;

/* ============================================================================
 * Data Structures
 * ========================================================================== */

typedef struct mk_sha256_ctx {
    uint32_t state[8];
    uint64_t total_bits;
    uint8_t  buf[64];
    size_t   buf_len;
} mk_sha256_ctx_t;

/* Zero-copy view of one layer inside a parsed MKKV v1/v2 buffer. */
typedef struct mk_mkkv_layer_view {
    uint16_t        layer_id;
    uint16_t        head_dim;
    uint8_t         is_global;
    mk_mkkv_quant_t quant;
    const uint8_t  *k_data;
    size_t          k_data_len;
    const uint8_t  *v_data;
    size_t          v_data_len;
    const uint8_t  *k_scales_f16;
    size_t          k_scales_len;
    const uint8_t  *v_scales_f16;
    size_t          v_scales_len;
} mk_mkkv_layer_view_t;

typedef struct mk_mkkv_page {
    uint16_t              version;
    mk_mkkv_scope_t       scope;
    mk_mkkv_quant_t       page_quant;
    uint16_t              group_size;
    uint16_t              n_kv_heads;
    uint32_t              n_tokens;
    uint16_t              n_layers;
    uint8_t               is_mixed_v2;
    mk_mkkv_layer_view_t *layers;
} mk_mkkv_page_t;

/* Owned input description for encoding an MKKV v1 or v2 page from FP32 K/V. */
typedef struct mk_mkkv_layer_input {
    uint16_t        layer_id;
    uint16_t        head_dim;
    uint8_t         is_global;
    mk_mkkv_quant_t quant; /* used per-layer in v2; must match page quant in v1 */
    const float    *k_f32; /* [n_tokens * n_kv_heads * head_dim] */
    const float    *v_f32; /* [n_tokens * n_kv_heads * head_dim] */
} mk_mkkv_layer_input_t;

/* Shared 152-byte envelope for MHSP and CHSP. */
typedef struct mk_hybrid_envelope {
    uint8_t                     magic[4];
    uint16_t                    version;
    uint16_t                    flags;
    uint32_t                    header_bytes;
    uint32_t                    payload_bytes;
    uint32_t                    n_pos;
    uint32_t                    tmax;
    uint8_t                     model_fingerprint[MK_FINGERPRINT_BYTES];
    uint8_t                     tokenizer_fingerprint[MK_FINGERPRINT_BYTES];
    uint8_t                     adapter_fingerprint[MK_FINGERPRINT_BYTES];
    uint8_t                     prefix_token_sha256[MK_FINGERPRINT_BYTES];
    mk_hybrid_recurrent_quant_t recurrent_quant;
} mk_hybrid_envelope_t;

/* MHSP (Qwen4) fixed family header (76 bytes). */
typedef struct mk_mhsp_header {
    uint32_t hidden;
    uint32_t n_layers;
    uint32_t n_qsa;
    uint32_t n_gdn;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t idx_hd;
    uint32_t idx_kpool;
    uint32_t ple_index;
    uint32_t hc;
    uint32_t gdn_nk;
    uint32_t gdn_nv;
    uint32_t gdn_dk;
    uint32_t gdn_dv;
    uint32_t gdn_dconv;
    uint32_t ple_conv_k;
    uint32_t ple_ngram;
    uint32_t vocab;
    uint8_t  kv_type;
    uint8_t  has_mtp;
    uint8_t  enable_thinking;
    uint8_t  reserved;
} mk_mhsp_header_t;

typedef struct mk_mhsp_layer_row {
    uint16_t layer_id;
    uint8_t  layer_type;
    uint8_t  presence;
    uint32_t pool_stride;
    uint32_t n_pool;
    uint32_t reserved;
} mk_mhsp_layer_row_t;

typedef struct mk_mhsp_layer {
    mk_mhsp_layer_row_t row;
    uint8_t            *k_bytes;
    uint8_t            *v_bytes;
    size_t              kv_bytes_len;
    float              *indexer_ring;        /* [64 * idx_hd] if MK_MHSP_PRESENCE_INDEXER */
    size_t              indexer_ring_len;
    float              *indexer_pooled_keys; /* [n_pool * idx_hd] */
    size_t              indexer_pooled_len;
    float              *gdn_conv_state;      /* [(gdn_dconv-1) * gdn_c] if MK_MHSP_PRESENCE_CONV */
    size_t              gdn_conv_len;
    float              *gdn_state;           /* [gdn_nv * gdn_dv * gdn_dk] FP32 restored if MK_MHSP_PRESENCE_GDN */
    size_t              gdn_state_len;
} mk_mhsp_layer_t;

typedef struct mk_mhsp_page {
    mk_hybrid_envelope_t envelope;
    mk_mhsp_header_t     header;
    mk_mhsp_layer_t     *layers;
    size_t               n_layer_rows;
    float               *ple_conv;     /* [(ple_conv_k-1) * ple_ngram * hc * hidden] */
    size_t               ple_conv_len;
    int32_t             *tok_hist;     /* [n_pos] */
    size_t               tok_hist_len;
    float               *last_h_nextn; /* [hc * hidden] */
    size_t               last_h_nextn_len;
} mk_mhsp_page_t;

/* CHSP (Cascade 3) family header (58 fixed + variable position_contract & layer_pattern). */
typedef struct mk_chsp_header {
    uint32_t hidden;
    uint32_t n_mamba;
    uint32_t n_attn;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t rope_dim;
    uint32_t ssm_conv_kernel;
    uint32_t ssm_inner_size;
    uint32_t ssm_n_groups;
    uint32_t ssm_state_size;
    uint32_t ssm_n_heads;
    uint32_t ssm_head_dim;
    uint8_t  kv_type;
    uint8_t  last_hidden_valid;
    uint8_t *position_contract;
    uint16_t position_contract_len;
    uint8_t *layer_pattern;
    uint16_t layer_pattern_len;
} mk_chsp_header_t;

typedef struct mk_chsp_mamba_layer {
    float *conv_state; /* [(ssm_conv_kernel-1) * conv_dim] */
    size_t conv_len;
    float *ssm_state;  /* [ssm_n_heads * ssm_head_dim * ssm_state_size] FP32 restored */
    size_t ssm_len;
} mk_chsp_mamba_layer_t;

typedef struct mk_chsp_attn_layer {
    uint8_t *k_bytes;
    uint8_t *v_bytes;
    size_t   kv_bytes_len;
} mk_chsp_attn_layer_t;

typedef struct mk_chsp_page {
    mk_hybrid_envelope_t   envelope;
    mk_chsp_header_t       header;
    mk_chsp_mamba_layer_t *mamba_layers;
    size_t                 n_mamba_layers;
    mk_chsp_attn_layer_t  *attn_layers;
    size_t                 n_attn_layers;
    float                 *last_hidden; /* [hidden] */
    size_t                 last_hidden_len;
} mk_chsp_page_t;

/* RoPE position rebasing parameters. */
typedef struct mk_rope_params {
    mk_rope_style_t style;
    size_t          head_dim;
    size_t          rope_dim;
    double          rope_base;
    double          freq_scale;            /* 1.0 for standard RoPE; must be finite and > 0.0 */
    int             has_k_norm_after_rope; /* non-zero fails closed when delta_pos != 0 */
    double          ext_factor;            /* YaRN ext_factor: must be finite; != 0.0 fails closed on delta_pos != 0 */
    const double   *freq_factors;          /* optional per-pair divisor factors [rope_dim/2], finite & > 0 */
    size_t          freq_factors_len;      /* must be 0 when freq_factors == NULL, else rope_dim / 2 */
} mk_rope_params_t;

/* Owned UTF-8 string (NUL-terminated for convenience; len preserves exact byte count). */
typedef struct mk_str {
    char  *ptr;
    size_t len;
} mk_str_t;

typedef struct mk_u64_pair {
    uint64_t first;
    uint64_t second;
} mk_u64_pair_t;

typedef struct mk_chunk_span {
    mk_str_t id;
    uint32_t start;
    uint32_t end;
} mk_chunk_span_t;

typedef struct mk_ordered_revision {
    int64_t  memory_id;
    int64_t  revision_id;
    int64_t  lineage_id;
    mk_str_t content_hash;
    int64_t  valid_from_ts;
    int64_t  valid_to_ts;
    int64_t  repo_id;
} mk_ordered_revision_t;

typedef struct mk_base_fingerprint {
    int       has_schema;
    mk_str_t  schema;
    int       has_base_model_name_or_path;
    mk_str_t  base_model_name_or_path;
    int       has_vo_basis_sha256;
    mk_str_t  vo_basis_sha256;
    int       has_is_oscar_rv_folded;
    uint8_t   is_oscar_rv_folded;
    int       has_rotation_kind;
    mk_str_t  rotation_kind;
    int       has_rotation_layers;
    uint32_t *rotation_layers;
    size_t    rotation_layers_len;
    int       has_rotation_sha256;
    mk_str_t  rotation_sha256;
} mk_base_fingerprint_t;

typedef struct mk_manifest {
    int64_t                memory_id;
    int64_t                revision_id;
    int                    has_parent_id;
    int64_t                parent_id;
    int64_t                lineage_id;
    int64_t                principal_scope[2];
    uint64_t               policy_generation;
    uint64_t               transaction_generation;
    int64_t                valid_from_ts;
    int64_t                valid_to_ts;
    mk_str_t               content_hash;
    mk_u64_pair_t         *source_byte_ranges;
    size_t                 source_byte_ranges_len;
    mk_str_t               tokenizer_fingerprint;
    uint32_t              *token_ids;
    size_t                 token_ids_len;
    mk_u64_pair_t         *byte_token_map;
    size_t                 byte_token_map_len;
    mk_str_t               embedder_fingerprint;
    mk_str_t               representation_kind;
    mk_str_t               model_fingerprint;
    int                    has_adapter_fingerprint;
    mk_str_t               adapter_fingerprint;
    uint16_t              *layer_set;
    size_t                 layer_set_len;
    uint64_t              *shape;
    size_t                 shape_len;
    mk_str_t               dtype;
    mk_str_t               quantization;
    mk_str_t               position_contract;
    mk_str_t               payload_reference;
    mk_str_t               checksum;
    int                    has_manifest_hmac_hex;
    mk_str_t               manifest_hmac_hex;
    int                    has_manifest_schema;
    uint32_t               manifest_schema;
    mk_ordered_revision_t *ordered_revisions;
    size_t                 ordered_revisions_len;
    int                    has_prefix_token_sha256;
    mk_str_t               prefix_token_sha256;
    int                    has_n_pos;
    uint32_t               n_pos;
    int                    has_tmax;
    uint32_t               tmax;
    int                    has_enable_thinking;
    uint8_t                enable_thinking;
    int                    has_separator;
    mk_str_t               separator;
    int                    has_family;
    mk_str_t               family;
    int                    has_question_sha256;
    mk_str_t               question_sha256;
    int                    has_system_prompt_sha256;
    mk_str_t               system_prompt_sha256;
    mk_chunk_span_t       *chunk_spans;
    size_t                 chunk_spans_len;
    int                    has_rank0_chunk_id;
    mk_str_t               rank0_chunk_id;
    uint8_t                chunk_layout_unknown;
    int64_t               *constituent_memory_ids;
    size_t                 constituent_memory_ids_len;
    int                    has_captured_token_origin;
    uint32_t               captured_token_origin;
    int                    has_base_fingerprint;
    mk_base_fingerprint_t  base_fingerprint;
} mk_manifest_t;

/* Complete authenticated-bundle verification policy (mk_verify_manifest_bundle). */
typedef struct mk_bundle_policy {
    int            check_crc32;
    uint32_t       expected_crc32;
    const char    *expected_page_sha256;
    const uint8_t *hmac_key;
    size_t         hmac_key_len;
    int            require_manifest;
    int            require_checksum;
    int            require_system_prompt_sha256;
    const char    *expected_system_prompt_sha256;
    int            require_base_fingerprint;
    const char    *expected_vo_basis_sha256;
    int            check_is_oscar_rv_folded;
    int            expected_is_oscar_rv_folded;
    const char    *expected_model_fingerprint;
    const char    *expected_tokenizer_fingerprint;
    const char    *expected_adapter_fingerprint;
    const char    *expected_prefix_token_sha256;
    int            is_hybrid_page;
    int            check_principal_scope;
    int64_t        expected_principal_scope[2];
    int            check_min_policy_generation;
    uint64_t       min_policy_generation;
    int            check_min_transaction_generation;
    uint64_t       min_transaction_generation;
    int            check_valid_ts;
    int64_t        current_unix_ts;
    size_t         max_page_bytes; /* 0 => resolve MONGRELKV_MAX_BLOB_BYTES / MK_MAX_PAGE_BYTES */
} mk_bundle_policy_t;

/* Optional low-level primitive expectations for mk_verify_page_security().
 * Prefer mk_verify_manifest_bundle() to establish authenticated manifest provenance. */
typedef struct mk_security_expectations {
    int         check_crc32;
    uint32_t    expected_crc32;
    const char *expected_sha256_hex;            /* NULL to skip */
    const char *expected_system_prompt_sha256;  /* NULL to skip */
    const char *observed_system_prompt_sha256;  /* required when expected != NULL */
    const char *expected_base_fingerprint_hex;  /* NULL to skip (vo_basis_sha256 / digest) */
    const char *observed_base_fingerprint_hex;  /* required when expected != NULL */
} mk_security_expectations_t;

/* ============================================================================
 * Public Function Declarations
 * ========================================================================== */

/* Status & format utilities */
MK_API const char *mk_status_str(mk_status_t st);
MK_API mk_format_t mk_detect_format(const uint8_t *data, size_t len);
MK_API int         mk_has_confined_posix_loader(void);
MK_API void        mk_free(void *ptr);

/* CRC32, SHA-256, HMAC-SHA256, canonical manifest JSON, bundle & cache-salt security */
MK_API uint32_t    mk_crc32_update(uint32_t crc, const uint8_t *data, size_t len);
MK_API uint32_t    mk_crc32(const uint8_t *data, size_t len);

MK_API void        mk_sha256_init(mk_sha256_ctx_t *ctx);
MK_API void        mk_sha256_update(mk_sha256_ctx_t *ctx, const uint8_t *data, size_t len);
MK_API void        mk_sha256_final(mk_sha256_ctx_t *ctx, uint8_t out_digest[MK_SHA256_BYTES]);
MK_API void        mk_sha256(const uint8_t *data, size_t len, uint8_t out_digest[MK_SHA256_BYTES]);
MK_API void        mk_hex_encode(const uint8_t *bytes, size_t len, char *out_hex);
MK_API mk_status_t mk_hex_decode_32(const char *hex, uint8_t out_digest[MK_SHA256_BYTES]);

MK_API mk_status_t mk_hmac_sha256(
    const uint8_t *key, size_t key_len,
    const uint8_t *msg, size_t msg_len,
    uint8_t out_mac[MK_SHA256_BYTES]);
MK_API mk_status_t mk_hmac_sha256_verify_hex(
    const uint8_t *key, size_t key_len,
    const uint8_t *msg, size_t msg_len,
    const char *expected_hex);
MK_API mk_status_t mk_base_fingerprint_parse(
    const uint8_t *json, size_t len, int require_schema, mk_base_fingerprint_t *out);
MK_API void        mk_base_fingerprint_free(mk_base_fingerprint_t *fp);
MK_API mk_status_t mk_manifest_parse(
    const uint8_t *json, size_t len, mk_manifest_t *out);
MK_API void        mk_manifest_free(mk_manifest_t *manifest);
MK_API mk_status_t mk_manifest_canonical_signing_json(
    const mk_manifest_t *manifest, uint8_t **out_json, size_t *out_len);
MK_API mk_status_t mk_verify_manifest_json_hmac(
    const uint8_t *manifest_json, size_t manifest_len,
    const uint8_t *key, size_t key_len);
MK_API mk_status_t mk_verify_manifest_bundle(
    const uint8_t *page_bytes, size_t page_len,
    const uint8_t *manifest_json, size_t manifest_len,
    const uint8_t *raw_bytes, size_t raw_len,
    int has_raw_sidecar,
    const mk_bundle_policy_t *policy,
    mk_manifest_t *out_manifest);
MK_API mk_status_t mk_derive_cache_salt(
    const char *tenant_id,
    uint32_t pos_offset,
    const char *system_prompt_sha256,
    const char *base_fingerprint_hex,
    const char *const *page_sha256s,
    size_t n_pages,
    char out_salt[MK_CACHE_SALT_BUF_LEN]);
MK_API mk_status_t mk_escape_standard_cache_salt(
    const char *raw_salt,
    char *out_buf, size_t out_cap, size_t *out_len);

MK_API int         mk_ct_eq(const void *a, const void *b, size_t len);
MK_API int         mk_ct_eq_hex32(const char *hex_a, const char *hex_b);
MK_API mk_status_t mk_combined_page_checksum(
    const uint8_t *raw, size_t raw_len,
    const uint8_t *page, size_t page_len,
    uint8_t out_digest[MK_SHA256_BYTES]);
MK_API mk_status_t mk_verify_page_security(
    const uint8_t *page_bytes, size_t page_len,
    const mk_security_expectations_t *exp);

/* IEEE-754 FP16 / BF16 <-> FP32 conversion */
MK_API float       mk_bf16_to_f32(uint16_t bits);
MK_API mk_status_t mk_bf16_to_f32_finite(uint16_t bits, float *out);
MK_API mk_status_t mk_f32_to_bf16_finite(float val, uint16_t *out);
MK_API float       mk_f16_to_f32(uint16_t bits);
MK_API mk_status_t mk_f16_to_f32_finite(uint16_t bits, float *out);
MK_API mk_status_t mk_f32_to_f16_finite(float val, uint16_t *out);

/* MKKV v1 / v2 codec */
MK_API int         mk_mkkv_is_global_layer(uint16_t layer_id);
MK_API mk_status_t mk_mkkv_scope_layers(
    mk_mkkv_scope_t scope, const uint16_t **out_layers, size_t *out_count);
MK_API mk_status_t mk_parse_positive_size_limit(
    const char *raw, size_t hard_max, size_t *out_limit);
MK_API mk_status_t mk_resolve_max_page_bytes(size_t *out_bytes);
MK_API mk_status_t mk_resolve_max_decoded_bytes(size_t *out_bytes);
MK_API mk_status_t mk_resolve_max_page_bytes_ex(size_t *out_bytes, int *out_from_env);
MK_API mk_status_t mk_resolve_max_decoded_bytes_ex(size_t *out_bytes, int *out_from_env);
MK_API mk_status_t mk_mkkv_measure_encoded_sizes(
    uint16_t version, mk_mkkv_scope_t scope, mk_mkkv_quant_t page_quant,
    uint32_t n_tokens, uint16_t n_kv_heads,
    const mk_mkkv_layer_input_t *layers, size_t n_layers,
    int strict_bolt_geometry,
    uint64_t *out_wire_bytes, uint64_t *out_decoded_fp32_bytes);
MK_API mk_status_t mk_mkkv_parse(
    const uint8_t *data, size_t len, int strict_bolt_geometry, mk_mkkv_page_t *out);
MK_API mk_status_t mk_mkkv_parse_bounded(
    const uint8_t *data, size_t len, int strict_bolt_geometry,
    size_t max_page_bytes, size_t max_decoded_bytes, mk_mkkv_page_t *out);
MK_API void        mk_mkkv_page_free(mk_mkkv_page_t *page);
MK_API mk_status_t mk_mkkv_dequantize_tensor(
    const uint8_t *data, size_t data_len,
    const uint8_t *scales_f16, size_t scales_len,
    mk_mkkv_quant_t quant, size_t n_elements, float *out_f32);
MK_API mk_status_t mk_mkkv_dequantize_layer(
    const mk_mkkv_page_t *page, size_t layer_idx,
    float *out_k, float *out_v, size_t out_elems);
MK_API mk_status_t mk_mkkv_quantize_tensor(
    const float *values, size_t n_elements, mk_mkkv_quant_t quant,
    uint8_t **out_data, size_t *out_data_len,
    uint8_t **out_scales, size_t *out_scales_len);
MK_API mk_status_t mk_mkkv_encode_v1(
    mk_mkkv_scope_t scope, mk_mkkv_quant_t quant,
    uint32_t n_tokens, uint16_t n_kv_heads,
    const mk_mkkv_layer_input_t *layers, size_t n_layers,
    int strict_bolt_geometry, uint8_t **out_bytes, size_t *out_len);
MK_API mk_status_t mk_mkkv_encode_v1_bounded(
    mk_mkkv_scope_t scope, mk_mkkv_quant_t quant,
    uint32_t n_tokens, uint16_t n_kv_heads,
    const mk_mkkv_layer_input_t *layers, size_t n_layers,
    int strict_bolt_geometry,
    size_t max_page_bytes, size_t max_decoded_bytes,
    uint8_t **out_bytes, size_t *out_len);
MK_API mk_status_t mk_mkkv_encode_v2(
    mk_mkkv_scope_t scope,
    uint32_t n_tokens, uint16_t n_kv_heads,
    const mk_mkkv_layer_input_t *layers, size_t n_layers,
    int strict_bolt_geometry, uint8_t **out_bytes, size_t *out_len);
MK_API mk_status_t mk_mkkv_encode_v2_bounded(
    mk_mkkv_scope_t scope,
    uint32_t n_tokens, uint16_t n_kv_heads,
    const mk_mkkv_layer_input_t *layers, size_t n_layers,
    int strict_bolt_geometry,
    size_t max_page_bytes, size_t max_decoded_bytes,
    uint8_t **out_bytes, size_t *out_len);

/* Shared hybrid envelope, recurrent-state, and attention KV helpers */
MK_API mk_status_t mk_hybrid_envelope_decode(
    const uint8_t *data, size_t len, mk_hybrid_envelope_t *out);
MK_API mk_status_t mk_hybrid_envelope_decode_bounded(
    const uint8_t *data, size_t len, size_t max_page_bytes, mk_hybrid_envelope_t *out);
MK_API mk_status_t mk_hybrid_envelope_verify_fingerprints(
    const mk_hybrid_envelope_t *env,
    const uint8_t *expected_model,
    const uint8_t *expected_tokenizer,
    const uint8_t *expected_adapter);
MK_API mk_status_t mk_hybrid_envelope_verify_serving_contract(
    const mk_hybrid_envelope_t *env,
    const uint8_t expected_model[MK_FINGERPRINT_BYTES],
    const uint8_t expected_tokenizer[MK_FINGERPRINT_BYTES],
    const uint8_t expected_adapter[MK_FINGERPRINT_BYTES],
    const uint8_t expected_prefix_token_sha256[MK_FINGERPRINT_BYTES]);
MK_API mk_status_t mk_hybrid_recurrent_encoded_len(
    size_t n_elements, mk_hybrid_recurrent_quant_t quant, size_t *out_bytes);
MK_API mk_status_t mk_hybrid_recurrent_decode(
    const uint8_t *data, size_t data_len,
    size_t n_elements, mk_hybrid_recurrent_quant_t quant, float *out_f32);
MK_API mk_status_t mk_hybrid_recurrent_encode(
    const float *values, size_t n_elements, mk_hybrid_recurrent_quant_t quant,
    uint8_t **out_bytes, size_t *out_len);
MK_API mk_status_t mk_hybrid_kv_validate_finite(
    const uint8_t *data, size_t data_len,
    uint8_t kv_type, uint32_t n_pos, uint32_t n_kv_heads, uint32_t head_dim);
MK_API mk_status_t mk_hybrid_kv_dequantize(
    const uint8_t *data, size_t data_len,
    uint8_t kv_type, uint32_t n_pos, uint32_t n_kv_heads, uint32_t head_dim,
    float *out_f32, size_t out_elems);
MK_API mk_status_t mk_hybrid_kv_quantize_q8_0(
    const float *values, size_t n_elements,
    uint8_t **out_bytes, size_t *out_len);

/* MHSP v1 / v2 (Qwen4) codec */
MK_API mk_status_t mk_mhsp_decode(
    const uint8_t *data, size_t len, mk_mhsp_page_t *out);
MK_API mk_status_t mk_mhsp_decode_bounded(
    const uint8_t *data, size_t len, size_t max_page_bytes, size_t max_decoded_bytes,
    mk_mhsp_page_t *out);
MK_API mk_status_t mk_mhsp_encode(
    const mk_mhsp_page_t *page, mk_hybrid_recurrent_quant_t quant,
    uint8_t **out_bytes, size_t *out_len);
MK_API void        mk_mhsp_page_free(mk_mhsp_page_t *page);

/* CHSP v1 / v2 (Cascade 3) codec */
MK_API mk_status_t mk_chsp_decode(
    const uint8_t *data, size_t len, mk_chsp_page_t *out);
MK_API mk_status_t mk_chsp_decode_bounded(
    const uint8_t *data, size_t len, size_t max_page_bytes, size_t max_decoded_bytes,
    mk_chsp_page_t *out);
MK_API mk_status_t mk_chsp_encode(
    const mk_chsp_page_t *page, mk_hybrid_recurrent_quant_t quant,
    uint8_t **out_bytes, size_t *out_len);
MK_API void        mk_chsp_page_free(mk_chsp_page_t *page);

/* FP64-accumulated RoPE position rebasing */
MK_API mk_status_t mk_rope_rebase_keys_f32_checked(
    float *keys, size_t keys_len, size_t n_vecs, int64_t delta_pos,
    const mk_rope_params_t *params);
MK_API mk_status_t mk_rope_rebase_keys_f32(
    float *keys, size_t n_vecs, int64_t delta_pos, const mk_rope_params_t *params);

/* Confined POSIX file & bundle loaders (single pinned parent dirfd, O_NOFOLLOW + O_NONBLOCK + fstat S_ISREG) */
typedef struct {
    uint8_t *page_bytes;
    size_t   page_len;
    uint8_t *manifest_json;
    size_t   manifest_len;
    int      has_manifest;
    uint8_t *raw_bytes;
    size_t   raw_len;
    int      has_raw;
} mk_confined_bundle_t;

MK_API mk_status_t mk_read_file_confined(
    const char *allowed_dir, const char *req_path, size_t max_bytes,
    uint8_t **out_data, size_t *out_len);
MK_API mk_status_t mk_read_confined_bundle(
    const char *allowed_dir, const char *req_path, size_t max_page_bytes,
    mk_confined_bundle_t *out);
MK_API void mk_confined_bundle_free(mk_confined_bundle_t *bundle);

#ifdef __cplusplus
}
#endif

/* ============================================================================
 * Implementation
 * ========================================================================== */
#ifdef MONGRELKV_IMPLEMENTATION

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32)
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if !defined(_WIN32) && defined(O_NOFOLLOW) && defined(O_DIRECTORY)
#define MK_HAS_CONFINED_POSIX_LOADER 1
#else
#define MK_HAS_CONFINED_POSIX_LOADER 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ----------------------------------------------------------------------------
 * Internal overflow-checked arithmetic, UB-free signed byte, & endian helpers
 * -------------------------------------------------------------------------- */

static int8_t mk_u8_to_i8(uint8_t b) {
    return (b < 128u) ? (int8_t)b : (int8_t)((int)b - 256);
}

static uint8_t mk_i8_to_u8(int q) {
    return (q >= 0) ? (uint8_t)q : (uint8_t)(256 + q);
}

static int mk_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) {
        return 0;
    }
    *out = a + b;
    return 1;
}

static int mk_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0u && b > UINT64_MAX / a) {
        return 0;
    }
    *out = a * b;
    return 1;
}

static int mk_add_size(size_t a, size_t b, size_t *out) {
    if (b > SIZE_MAX - a) {
        return 0;
    }
    *out = a + b;
    return 1;
}

static mk_status_t mk_checked_byte_len(
    const uint64_t *factors, size_t n_factors, size_t max_bytes, size_t *out) {
    uint64_t total = 1u;
    size_t i;
    for (i = 0u; i < n_factors; ++i) {
        if (!mk_mul_u64(total, factors[i], &total)) {
            return MK_ERR_OVERFLOW;
        }
    }
    if (total > (uint64_t)max_bytes) {
        return MK_ERR_SIZE_LIMIT;
    }
    if (total > (uint64_t)SIZE_MAX) {
        return MK_ERR_OVERFLOW;
    }
    *out = (size_t)total;
    return MK_OK;
}

static uint16_t mk_read_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8u));
}

static uint32_t mk_read_u32_le(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8u) |
           ((uint32_t)p[2] << 16u) |
           ((uint32_t)p[3] << 24u);
}

static int32_t mk_read_i32_le(const uint8_t *p) {
    uint32_t u = mk_read_u32_le(p);
    int32_t s = 0;
    memcpy(&s, &u, sizeof(s));
    return s;
}

static float mk_read_f32_le(const uint8_t *p) {
    uint32_t u = mk_read_u32_le(p);
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static void mk_write_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8u) & 0xFFu);
}

static void mk_write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8u) & 0xFFu);
    p[2] = (uint8_t)((v >> 16u) & 0xFFu);
    p[3] = (uint8_t)((v >> 24u) & 0xFFu);
}

static void mk_write_i32_le(uint8_t *p, int32_t v) {
    uint32_t u = 0u;
    memcpy(&u, &v, sizeof(u));
    mk_write_u32_le(p, u);
}

static void mk_write_f32_le(uint8_t *p, float v) {
    uint32_t u = 0u;
    memcpy(&u, &v, sizeof(u));
    mk_write_u32_le(p, u);
}

static void mk_secure_zero(void *ptr, size_t len) {
    volatile uint8_t *p = (volatile uint8_t *)ptr;
    size_t i;
    for (i = 0u; i < len; ++i) {
        p[i] = 0u;
    }
}

typedef struct mk_buf {
    uint8_t *data;
    size_t   len;
    size_t   cap;
} mk_buf_t;

static mk_status_t mk_buf_reserve(mk_buf_t *b, size_t add) {
    size_t need = 0u;
    size_t new_cap;
    uint8_t *p;
    if (!mk_add_size(b->len, add, &need)) {
        return MK_ERR_OVERFLOW;
    }
    if (need > MK_HARD_MAX_PAGE_BYTES) {
        return MK_ERR_SIZE_LIMIT;
    }
    if (need <= b->cap) {
        return MK_OK;
    }
    new_cap = (b->cap == 0u) ? 256u : b->cap;
    while (new_cap < need) {
        if (new_cap > MK_HARD_MAX_PAGE_BYTES / 2u) {
            new_cap = need;
            break;
        }
        new_cap *= 2u;
    }
    p = (uint8_t *)realloc(b->data, new_cap);
    if (p == NULL) {
        return MK_ERR_ALLOC;
    }
    b->data = p;
    b->cap = new_cap;
    return MK_OK;
}

static mk_status_t mk_buf_push_bytes(mk_buf_t *b, const void *src, size_t n) {
    mk_status_t st;
    if (n == 0u) {
        return MK_OK;
    }
    st = mk_buf_reserve(b, n);
    if (st != MK_OK) {
        return st;
    }
    memcpy(b->data + b->len, src, n);
    b->len += n;
    return MK_OK;
}

static mk_status_t mk_buf_push_u8(mk_buf_t *b, uint8_t v) {
    return mk_buf_push_bytes(b, &v, 1u);
}

static mk_status_t mk_buf_push_u16(mk_buf_t *b, uint16_t v) {
    uint8_t tmp[2];
    mk_write_u16_le(tmp, v);
    return mk_buf_push_bytes(b, tmp, 2u);
}

static mk_status_t mk_buf_push_u32(mk_buf_t *b, uint32_t v) {
    uint8_t tmp[4];
    mk_write_u32_le(tmp, v);
    return mk_buf_push_bytes(b, tmp, 4u);
}

static mk_status_t mk_buf_push_f32_slice(mk_buf_t *b, const float *vals, size_t n) {
    mk_status_t st;
    size_t nbytes = 0u;
    size_t i;
    if (n == 0u) {
        return MK_OK;
    }
    if (vals == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (n > MK_HARD_MAX_PAGE_BYTES / 4u) {
        return MK_ERR_SIZE_LIMIT;
    }
    nbytes = n * 4u;
    st = mk_buf_reserve(b, nbytes);
    if (st != MK_OK) {
        return st;
    }
    for (i = 0u; i < n; ++i) {
        if (!isfinite(vals[i])) {
            return MK_ERR_NON_FINITE;
        }
        mk_write_f32_le(b->data + b->len + i * 4u, vals[i]);
    }
    b->len += nbytes;
    return MK_OK;
}

/* ----------------------------------------------------------------------------
 * Status & Format Utilities
 * -------------------------------------------------------------------------- */

MK_API const char *mk_status_str(mk_status_t st) {
    switch (st) {
        case MK_OK:                      return "ok";
        case MK_ERR_INVALID_ARG:         return "invalid argument";
        case MK_ERR_TRUNCATED:           return "truncated buffer";
        case MK_ERR_TRAILING_BYTES:      return "trailing unparsed bytes";
        case MK_ERR_BAD_MAGIC:           return "unknown or mismatched magic";
        case MK_ERR_UNSUPPORTED_VERSION: return "unsupported wire version";
        case MK_ERR_BAD_FLAGS:           return "invalid or non-zero reserved flags";
        case MK_ERR_BAD_HEADER:          return "invalid header geometry or field";
        case MK_ERR_OVERFLOW:            return "integer size overflow";
        case MK_ERR_SIZE_LIMIT:          return "page or expanded size exceeds configured byte ceiling";
        case MK_ERR_NON_FINITE:          return "non-finite floating-point value (NaN/Inf)";
        case MK_ERR_BAD_QUANT:           return "invalid quantization code or non-canonical block";
        case MK_ERR_CRC_MISMATCH:        return "CRC32 mismatch";
        case MK_ERR_DIGEST_MISMATCH:     return "SHA-256 or fingerprint mismatch";
        case MK_ERR_HMAC_MISMATCH:       return "HMAC-SHA256 verification failed";
        case MK_ERR_SECURITY:            return "security policy violation";
        case MK_ERR_IO:                  return "I/O error";
        case MK_ERR_ALLOC:               return "out of memory";
        case MK_ERR_BUFFER_TOO_SMALL:    return "output buffer too small";
        case MK_ERR_UNSUPPORTED:         return "unsupported operation";
    }
    return "unknown error";
}

MK_API mk_format_t mk_detect_format(const uint8_t *data, size_t len) {
    if (data == NULL || len < 4u) {
        return MK_FORMAT_UNKNOWN;
    }
    if (memcmp(data, "MKKV", 4u) == 0) {
        return MK_FORMAT_MKKV;
    }
    if (memcmp(data, "MHSP", 4u) == 0) {
        return MK_FORMAT_MHSP;
    }
    if (memcmp(data, "CHSP", 4u) == 0) {
        return MK_FORMAT_CHSP;
    }
    return MK_FORMAT_UNKNOWN;
}

MK_API int mk_has_confined_posix_loader(void) {
    return MK_HAS_CONFINED_POSIX_LOADER;
}

MK_API void mk_free(void *ptr) {
    free(ptr);
}

/* ----------------------------------------------------------------------------
 * IEEE 802.3 / ISO 3309 CRC32
 * -------------------------------------------------------------------------- */

MK_API uint32_t mk_crc32_update(uint32_t crc, const uint8_t *data, size_t len) {
    uint32_t c = crc ^ 0xFFFFFFFFu;
    size_t i;
    if (data == NULL || len == 0u) {
        return crc;
    }
    for (i = 0u; i < len; ++i) {
        unsigned int bit;
        c ^= (uint32_t)data[i];
        for (bit = 0u; bit < 8u; ++bit) {
            uint32_t mask = (uint32_t)(-(int32_t)(c & 1u));
            c = (c >> 1u) ^ (0xEDB88320u & mask);
        }
    }
    return c ^ 0xFFFFFFFFu;
}

MK_API uint32_t mk_crc32(const uint8_t *data, size_t len) {
    return mk_crc32_update(0u, data, len);
}

/* ----------------------------------------------------------------------------
 * FIPS 180-4 SHA-256 & RFC 2104 HMAC-SHA256
 * -------------------------------------------------------------------------- */

static const uint32_t MK_SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static uint32_t mk_rotr32(uint32_t x, unsigned int n) {
    return (x >> n) | (x << (32u - n));
}

static void mk_sha256_transform(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    uint32_t a, b, c, d, e, f, g, h;
    unsigned int i;

    for (i = 0u; i < 16u; ++i) {
        w[i] = ((uint32_t)block[i * 4u] << 24u) |
               ((uint32_t)block[i * 4u + 1u] << 16u) |
               ((uint32_t)block[i * 4u + 2u] << 8u) |
               ((uint32_t)block[i * 4u + 3u]);
    }
    for (i = 16u; i < 64u; ++i) {
        uint32_t s0 = mk_rotr32(w[i - 15u], 7u) ^ mk_rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
        uint32_t s1 = mk_rotr32(w[i - 2u], 17u) ^ mk_rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }

    a = state[0];
    b = state[1];
    c = state[2];
    d = state[3];
    e = state[4];
    f = state[5];
    g = state[6];
    h = state[7];

    for (i = 0u; i < 64u; ++i) {
        uint32_t S1 = mk_rotr32(e, 6u) ^ mk_rotr32(e, 11u) ^ mk_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + MK_SHA256_K[i] + w[i];
        uint32_t S0 = mk_rotr32(a, 2u) ^ mk_rotr32(a, 13u) ^ mk_rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

MK_API void mk_sha256_init(mk_sha256_ctx_t *ctx) {
    if (ctx == NULL) {
        return;
    }
    ctx->state[0] = 0x6a09e667u;
    ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u;
    ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu;
    ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu;
    ctx->state[7] = 0x5be0cd19u;
    ctx->total_bits = 0u;
    ctx->buf_len = 0u;
}

MK_API void mk_sha256_update(mk_sha256_ctx_t *ctx, const uint8_t *data, size_t len) {
    size_t offset = 0u;
    if (ctx == NULL || data == NULL || len == 0u) {
        return;
    }
    ctx->total_bits += ((uint64_t)len) * 8u;
    if (ctx->buf_len > 0u) {
        size_t need = 64u - ctx->buf_len;
        size_t take = (len < need) ? len : need;
        memcpy(ctx->buf + ctx->buf_len, data, take);
        ctx->buf_len += take;
        offset += take;
        if (ctx->buf_len == 64u) {
            mk_sha256_transform(ctx->state, ctx->buf);
            ctx->buf_len = 0u;
        }
    }
    while (offset + 64u <= len) {
        mk_sha256_transform(ctx->state, data + offset);
        offset += 64u;
    }
    if (offset < len) {
        ctx->buf_len = len - offset;
        memcpy(ctx->buf, data + offset, ctx->buf_len);
    }
}

MK_API void mk_sha256_final(mk_sha256_ctx_t *ctx, uint8_t out_digest[MK_SHA256_BYTES]) {
    unsigned int i;
    if (ctx == NULL || out_digest == NULL) {
        return;
    }
    ctx->buf[ctx->buf_len++] = 0x80u;
    if (ctx->buf_len > 56u) {
        memset(ctx->buf + ctx->buf_len, 0, 64u - ctx->buf_len);
        mk_sha256_transform(ctx->state, ctx->buf);
        ctx->buf_len = 0u;
    }
    memset(ctx->buf + ctx->buf_len, 0, 56u - ctx->buf_len);
    for (i = 0u; i < 8u; ++i) {
        ctx->buf[56u + i] = (uint8_t)((ctx->total_bits >> ((7u - i) * 8u)) & 0xFFu);
    }
    mk_sha256_transform(ctx->state, ctx->buf);
    for (i = 0u; i < 8u; ++i) {
        out_digest[i * 4u]      = (uint8_t)((ctx->state[i] >> 24u) & 0xFFu);
        out_digest[i * 4u + 1u] = (uint8_t)((ctx->state[i] >> 16u) & 0xFFu);
        out_digest[i * 4u + 2u] = (uint8_t)((ctx->state[i] >> 8u) & 0xFFu);
        out_digest[i * 4u + 3u] = (uint8_t)(ctx->state[i] & 0xFFu);
    }
    mk_secure_zero(ctx, sizeof(*ctx));
}

MK_API void mk_sha256(const uint8_t *data, size_t len, uint8_t out_digest[MK_SHA256_BYTES]) {
    mk_sha256_ctx_t ctx;
    mk_sha256_init(&ctx);
    mk_sha256_update(&ctx, data, len);
    mk_sha256_final(&ctx, out_digest);
}

MK_API void mk_hex_encode(const uint8_t *bytes, size_t len, char *out_hex) {
    static const char HEX[16] = {
        '0', '1', '2', '3', '4', '5', '6', '7',
        '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'
    };
    size_t i;
    if (out_hex == NULL) {
        return;
    }
    if (bytes != NULL) {
        for (i = 0u; i < len; ++i) {
            out_hex[i * 2u]      = HEX[(bytes[i] >> 4u) & 0x0Fu];
            out_hex[i * 2u + 1u] = HEX[bytes[i] & 0x0Fu];
        }
    }
    out_hex[len * 2u] = '\0';
}

static int mk_hex_nibble(char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return 10 + (c - 'a');
    }
    if (c >= 'A' && c <= 'F') {
        return 10 + (c - 'A');
    }
    return -1;
}

MK_API mk_status_t mk_hex_decode_32(const char *hex, uint8_t out_digest[MK_SHA256_BYTES]) {
    size_t i;
    if (hex == NULL || out_digest == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (strlen(hex) != MK_SHA256_HEX_LEN) {
        return MK_ERR_INVALID_ARG;
    }
    for (i = 0u; i < MK_SHA256_BYTES; ++i) {
        int hi = mk_hex_nibble(hex[i * 2u]);
        int lo = mk_hex_nibble(hex[i * 2u + 1u]);
        if (hi < 0 || lo < 0) {
            return MK_ERR_INVALID_ARG;
        }
        out_digest[i] = (uint8_t)(((unsigned int)hi << 4u) | (unsigned int)lo);
    }
    return MK_OK;
}

MK_API int mk_ct_eq(const void *a, const void *b, size_t len) {
    const uint8_t *pa = (const uint8_t *)a;
    const uint8_t *pb = (const uint8_t *)b;
    volatile uint8_t diff = 0u;
    size_t i;
    if (a == NULL || b == NULL) {
        return 0;
    }
    for (i = 0u; i < len; ++i) {
        diff = (uint8_t)(diff | (uint8_t)(pa[i] ^ pb[i]));
    }
    return (diff == 0u) ? 1 : 0;
}

MK_API int mk_ct_eq_hex32(const char *hex_a, const char *hex_b) {
    uint8_t da[MK_SHA256_BYTES];
    uint8_t db[MK_SHA256_BYTES];
    if (mk_hex_decode_32(hex_a, da) != MK_OK || mk_hex_decode_32(hex_b, db) != MK_OK) {
        return 0;
    }
    return mk_ct_eq(da, db, MK_SHA256_BYTES);
}

MK_API mk_status_t mk_hmac_sha256(
    const uint8_t *key, size_t key_len,
    const uint8_t *msg, size_t msg_len,
    uint8_t out_mac[MK_SHA256_BYTES]) {
    uint8_t k_block[64];
    uint8_t ipad[64];
    uint8_t opad[64];
    uint8_t inner_digest[MK_SHA256_BYTES];
    mk_sha256_ctx_t ctx;
    size_t i;

    if (key == NULL || key_len == 0u || out_mac == NULL || (msg == NULL && msg_len > 0u)) {
        return MK_ERR_INVALID_ARG;
    }
    memset(k_block, 0, sizeof(k_block));
    if (key_len > 64u) {
        mk_sha256(key, key_len, k_block);
    } else {
        memcpy(k_block, key, key_len);
    }
    for (i = 0u; i < 64u; ++i) {
        ipad[i] = (uint8_t)(k_block[i] ^ 0x36u);
        opad[i] = (uint8_t)(k_block[i] ^ 0x5Cu);
    }

    mk_sha256_init(&ctx);
    mk_sha256_update(&ctx, ipad, sizeof(ipad));
    if (msg_len > 0u) {
        mk_sha256_update(&ctx, msg, msg_len);
    }
    mk_sha256_final(&ctx, inner_digest);

    mk_sha256_init(&ctx);
    mk_sha256_update(&ctx, opad, sizeof(opad));
    mk_sha256_update(&ctx, inner_digest, sizeof(inner_digest));
    mk_sha256_final(&ctx, out_mac);

    mk_secure_zero(k_block, sizeof(k_block));
    mk_secure_zero(ipad, sizeof(ipad));
    mk_secure_zero(opad, sizeof(opad));
    mk_secure_zero(inner_digest, sizeof(inner_digest));
    return MK_OK;
}

MK_API mk_status_t mk_hmac_sha256_verify_hex(
    const uint8_t *key, size_t key_len,
    const uint8_t *msg, size_t msg_len,
    const char *expected_hex) {
    uint8_t expected[MK_SHA256_BYTES];
    uint8_t actual[MK_SHA256_BYTES];
    mk_status_t st;
    if (expected_hex == NULL || mk_hex_decode_32(expected_hex, expected) != MK_OK) {
        return MK_ERR_HMAC_MISMATCH;
    }
    st = mk_hmac_sha256(key, key_len, msg, msg_len, actual);
    if (st != MK_OK) {
        return st;
    }
    st = mk_ct_eq(actual, expected, MK_SHA256_BYTES) ? MK_OK : MK_ERR_HMAC_MISMATCH;
    mk_secure_zero(actual, sizeof(actual));
    mk_secure_zero(expected, sizeof(expected));
    return st;
}

static int mk_json_is_ws(uint8_t c) {
    return (c == ' ' || c == '\t' || c == '\r' || c == '\n') ? 1 : 0;
}

static void mk_str_free(mk_str_t *s) {
    if (s != NULL) {
        free(s->ptr);
        s->ptr = NULL;
        s->len = 0u;
    }
}

static int mk_str_eq_lit(const mk_str_t *s, const char *lit) {
    size_t n = strlen(lit);
    return (s != NULL && s->ptr != NULL && s->len == n && memcmp(s->ptr, lit, n) == 0) ? 1 : 0;
}

static int mk_str_decode_hex32(const mk_str_t *s, uint8_t out_digest[MK_SHA256_BYTES]) {
    size_t start = 0u, end;
    size_t i;
    if (s == NULL || s->ptr == NULL) {
        return 0;
    }
    end = s->len;
    while (start < end && mk_json_is_ws((uint8_t)s->ptr[start])) {
        ++start;
    }
    while (end > start && mk_json_is_ws((uint8_t)s->ptr[end - 1u])) {
        --end;
    }
    if ((end - start) != MK_SHA256_HEX_LEN) {
        return 0;
    }
    for (i = 0u; i < MK_SHA256_BYTES; ++i) {
        int hi = mk_hex_nibble(s->ptr[start + i * 2u]);
        int lo = mk_hex_nibble(s->ptr[start + i * 2u + 1u]);
        if (hi < 0 || lo < 0) {
            return 0;
        }
        out_digest[i] = (uint8_t)(((unsigned int)hi << 4u) | (unsigned int)lo);
    }
    return 1;
}

static int mk_cstr_decode_hex32_trimmed(const char *s, uint8_t out_digest[MK_SHA256_BYTES]) {
    mk_str_t tmp;
    if (s == NULL) {
        return 0;
    }
    /* Safe cast: mk_str_decode_hex32 only reads through tmp.ptr. */
    tmp.ptr = (char *)(uintptr_t)s;
    tmp.len = strlen(s);
    return mk_str_decode_hex32(&tmp, out_digest);
}

static int mk_str_ct_eq_cstr_hex32(const mk_str_t *s, const char *expected_hex) {
    uint8_t a[MK_SHA256_BYTES];
    uint8_t b[MK_SHA256_BYTES];
    if (!mk_str_decode_hex32(s, a) || !mk_cstr_decode_hex32_trimmed(expected_hex, b)) {
        return 0;
    }
    return mk_ct_eq(a, b, MK_SHA256_BYTES);
}

static int mk_str_ct_eq_cstr(const mk_str_t *s, const char *expected) {
    size_t elen;
    if (s == NULL || s->ptr == NULL || expected == NULL) {
        return 0;
    }
    elen = strlen(expected);
    if (s->len != elen) {
        return 0;
    }
    return mk_ct_eq(s->ptr, expected, elen);
}

typedef struct mk_json_cur {
    const uint8_t *s;
    size_t         len;
    size_t         pos;
} mk_json_cur_t;

static void mk_json_skip_ws(mk_json_cur_t *j) {
    while (j->pos < j->len && mk_json_is_ws(j->s[j->pos])) {
        j->pos += 1u;
    }
}

static mk_status_t mk_jbuf_reserve(mk_buf_t *b, size_t add, size_t max_bytes) {
    size_t need = 0u;
    size_t new_cap;
    uint8_t *p;
    if (!mk_add_size(b->len, add, &need)) {
        return MK_ERR_OVERFLOW;
    }
    if (need > max_bytes) {
        return MK_ERR_SIZE_LIMIT;
    }
    if (need <= b->cap) {
        return MK_OK;
    }
    new_cap = (b->cap == 0u) ? 64u : b->cap;
    while (new_cap < need) {
        if (new_cap > max_bytes / 2u) {
            new_cap = need;
            break;
        }
        new_cap *= 2u;
    }
    p = (uint8_t *)realloc(b->data, new_cap);
    if (p == NULL) {
        return MK_ERR_ALLOC;
    }
    b->data = p;
    b->cap = new_cap;
    return MK_OK;
}

static mk_status_t mk_jbuf_push(mk_buf_t *b, const void *src, size_t n, size_t max_bytes) {
    mk_status_t st;
    if (n == 0u) {
        return MK_OK;
    }
    st = mk_jbuf_reserve(b, n, max_bytes);
    if (st != MK_OK) {
        return st;
    }
    memcpy(b->data + b->len, src, n);
    b->len += n;
    return MK_OK;
}

static mk_status_t mk_jbuf_push_ch(mk_buf_t *b, char ch, size_t max_bytes) {
    uint8_t u = (uint8_t)ch;
    return mk_jbuf_push(b, &u, 1u, max_bytes);
}

static mk_status_t mk_jbuf_push_lit(mk_buf_t *b, const char *lit, size_t max_bytes) {
    return mk_jbuf_push(b, lit, strlen(lit), max_bytes);
}

static mk_status_t mk_jbuf_push_utf8_cp(mk_buf_t *b, uint32_t cp, size_t max_bytes) {
    uint8_t tmp[4];
    size_t n = 0u;
    if (cp <= 0x7Fu) {
        tmp[0] = (uint8_t)cp;
        n = 1u;
    } else if (cp <= 0x7FFu) {
        tmp[0] = (uint8_t)(0xC0u | (cp >> 6u));
        tmp[1] = (uint8_t)(0x80u | (cp & 0x3Fu));
        n = 2u;
    } else if (cp <= 0xFFFFu) {
        if (cp >= 0xD800u && cp <= 0xDFFFu) {
            return MK_ERR_BAD_HEADER;
        }
        tmp[0] = (uint8_t)(0xE0u | (cp >> 12u));
        tmp[1] = (uint8_t)(0x80u | ((cp >> 6u) & 0x3Fu));
        tmp[2] = (uint8_t)(0x80u | (cp & 0x3Fu));
        n = 3u;
    } else if (cp <= 0x10FFFFu) {
        tmp[0] = (uint8_t)(0xF0u | (cp >> 18u));
        tmp[1] = (uint8_t)(0x80u | ((cp >> 12u) & 0x3Fu));
        tmp[2] = (uint8_t)(0x80u | ((cp >> 6u) & 0x3Fu));
        tmp[3] = (uint8_t)(0x80u | (cp & 0x3Fu));
        n = 4u;
    } else {
        return MK_ERR_BAD_HEADER;
    }
    return mk_jbuf_push(b, tmp, n, max_bytes);
}

static int mk_json_parse_hex4(const uint8_t *p, uint32_t *out) {
    uint32_t acc = 0u;
    size_t k;
    for (k = 0u; k < 4u; ++k) {
        int nib = mk_hex_nibble((char)p[k]);
        if (nib < 0) {
            return 0;
        }
        acc = (acc << 4u) | (uint32_t)nib;
    }
    *out = acc;
    return 1;
}

static mk_status_t mk_json_parse_string(mk_json_cur_t *j, mk_str_t *out) {
    mk_buf_t b;
    mk_status_t st;
    memset(&b, 0, sizeof(b));
    mk_json_skip_ws(j);
    if (j->pos >= j->len) {
        return MK_ERR_TRUNCATED;
    }
    if (j->s[j->pos] != '"') {
        return MK_ERR_BAD_HEADER;
    }
    j->pos += 1u;

    while (j->pos < j->len) {
        uint8_t c = j->s[j->pos];
        if (c == '"') {
            uint8_t nul = 0u;
            j->pos += 1u;
            st = mk_jbuf_push(&b, &nul, 1u, MK_MAX_MANIFEST_BYTES + 1u);
            if (st != MK_OK) {
                free(b.data);
                return st;
            }
            out->ptr = (char *)b.data;
            out->len = b.len - 1u;
            return MK_OK;
        }
        if (c < 0x20u) {
            free(b.data);
            return MK_ERR_BAD_HEADER;
        }
        if (c == '\\') {
            uint8_t esc;
            if (j->pos + 1u >= j->len) {
                free(b.data);
                return MK_ERR_TRUNCATED;
            }
            esc = j->s[j->pos + 1u];
            j->pos += 2u;
            if (esc == '"' || esc == '\\' || esc == '/') {
                st = mk_jbuf_push(&b, &esc, 1u, MK_MAX_MANIFEST_BYTES);
            } else if (esc == 'b') {
                st = mk_jbuf_push_ch(&b, '\b', MK_MAX_MANIFEST_BYTES);
            } else if (esc == 'f') {
                st = mk_jbuf_push_ch(&b, '\f', MK_MAX_MANIFEST_BYTES);
            } else if (esc == 'n') {
                st = mk_jbuf_push_ch(&b, '\n', MK_MAX_MANIFEST_BYTES);
            } else if (esc == 'r') {
                st = mk_jbuf_push_ch(&b, '\r', MK_MAX_MANIFEST_BYTES);
            } else if (esc == 't') {
                st = mk_jbuf_push_ch(&b, '\t', MK_MAX_MANIFEST_BYTES);
            } else if (esc == 'u') {
                uint32_t u1 = 0u, cp = 0u;
                if (j->pos + 4u > j->len) {
                    free(b.data);
                    return MK_ERR_TRUNCATED;
                }
                if (!mk_json_parse_hex4(j->s + j->pos, &u1)) {
                    free(b.data);
                    return MK_ERR_BAD_HEADER;
                }
                j->pos += 4u;
                if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
                    uint32_t u2 = 0u;
                    if (j->pos + 6u > j->len || j->s[j->pos] != '\\' || j->s[j->pos + 1u] != 'u') {
                        free(b.data);
                        return MK_ERR_BAD_HEADER;
                    }
                    if (!mk_json_parse_hex4(j->s + j->pos + 2u, &u2) ||
                        u2 < 0xDC00u || u2 > 0xDFFFu) {
                        free(b.data);
                        return MK_ERR_BAD_HEADER;
                    }
                    j->pos += 6u;
                    cp = 0x10000u + (((u1 - 0xD800u) << 10u) | (u2 - 0xDC00u));
                } else if (u1 >= 0xDC00u && u1 <= 0xDFFFu) {
                    free(b.data);
                    return MK_ERR_BAD_HEADER;
                } else {
                    cp = u1;
                }
                st = mk_jbuf_push_utf8_cp(&b, cp, MK_MAX_MANIFEST_BYTES);
            } else {
                free(b.data);
                return MK_ERR_BAD_HEADER;
            }
            if (st != MK_OK) {
                free(b.data);
                return st;
            }
            continue;
        }
        if (c < 0x80u) {
            j->pos += 1u;
            st = mk_jbuf_push(&b, &c, 1u, MK_MAX_MANIFEST_BYTES);
            if (st != MK_OK) {
                free(b.data);
                return st;
            }
            continue;
        }
        /* Strict UTF-8 multibyte validation (RFC 3629). */
        {
            size_t seq_len = 0u;
            if (c >= 0xC2u && c <= 0xDFu) {
                if (j->pos + 2u > j->len || (j->s[j->pos + 1u] & 0xC0u) != 0x80u) {
                    free(b.data);
                    return MK_ERR_BAD_HEADER;
                }
                seq_len = 2u;
            } else if (c >= 0xE0u && c <= 0xEFu) {
                uint8_t b1, b2;
                if (j->pos + 3u > j->len) {
                    free(b.data);
                    return MK_ERR_BAD_HEADER;
                }
                b1 = j->s[j->pos + 1u];
                b2 = j->s[j->pos + 2u];
                if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u ||
                    (c == 0xE0u && b1 < 0xA0u) || (c == 0xEDu && b1 >= 0xA0u)) {
                    free(b.data);
                    return MK_ERR_BAD_HEADER;
                }
                seq_len = 3u;
            } else if (c >= 0xF0u && c <= 0xF4u) {
                uint8_t b1, b2, b3;
                if (j->pos + 4u > j->len) {
                    free(b.data);
                    return MK_ERR_BAD_HEADER;
                }
                b1 = j->s[j->pos + 1u];
                b2 = j->s[j->pos + 2u];
                b3 = j->s[j->pos + 3u];
                if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u ||
                    (c == 0xF0u && b1 < 0x90u) || (c == 0xF4u && b1 > 0x8Fu)) {
                    free(b.data);
                    return MK_ERR_BAD_HEADER;
                }
                seq_len = 4u;
            } else {
                free(b.data);
                return MK_ERR_BAD_HEADER;
            }
            st = mk_jbuf_push(&b, j->s + j->pos, seq_len, MK_MAX_MANIFEST_BYTES);
            if (st != MK_OK) {
                free(b.data);
                return st;
            }
            j->pos += seq_len;
        }
    }
    free(b.data);
    return MK_ERR_TRUNCATED;
}

static int mk_json_try_null(mk_json_cur_t *j) {
    mk_json_skip_ws(j);
    if (j->pos + 4u <= j->len && memcmp(j->s + j->pos, "null", 4u) == 0) {
        j->pos += 4u;
        return 1;
    }
    return 0;
}

static mk_status_t mk_json_parse_bool(mk_json_cur_t *j, uint8_t *out) {
    mk_json_skip_ws(j);
    if (j->pos + 4u <= j->len && memcmp(j->s + j->pos, "true", 4u) == 0) {
        j->pos += 4u;
        *out = 1u;
        return MK_OK;
    }
    if (j->pos + 5u <= j->len && memcmp(j->s + j->pos, "false", 5u) == 0) {
        j->pos += 5u;
        *out = 0u;
        return MK_OK;
    }
    return MK_ERR_BAD_HEADER;
}

static mk_status_t mk_json_parse_u64(mk_json_cur_t *j, uint64_t *out) {
    uint64_t acc = 0u;
    size_t start;
    mk_json_skip_ws(j);
    if (j->pos >= j->len) {
        return MK_ERR_TRUNCATED;
    }
    if (j->s[j->pos] < '0' || j->s[j->pos] > '9') {
        return MK_ERR_BAD_HEADER;
    }
    start = j->pos;
    if (j->s[j->pos] == '0') {
        j->pos += 1u;
        if (j->pos < j->len && j->s[j->pos] >= '0' && j->s[j->pos] <= '9') {
            return MK_ERR_BAD_HEADER;
        }
    } else {
        while (j->pos < j->len && j->s[j->pos] >= '0' && j->s[j->pos] <= '9') {
            uint64_t d = (uint64_t)(j->s[j->pos] - '0');
            if (acc > (UINT64_MAX - d) / 10u) {
                return MK_ERR_OVERFLOW;
            }
            acc = acc * 10u + d;
            j->pos += 1u;
        }
    }
    if (j->pos == start) {
        return MK_ERR_BAD_HEADER;
    }
    if (j->pos < j->len && (j->s[j->pos] == '.' || j->s[j->pos] == 'e' || j->s[j->pos] == 'E')) {
        return MK_ERR_BAD_HEADER;
    }
    *out = acc;
    return MK_OK;
}

static mk_status_t mk_json_parse_i64(mk_json_cur_t *j, int64_t *out) {
    int neg = 0;
    uint64_t mag = 0u;
    uint64_t lim;
    mk_json_skip_ws(j);
    if (j->pos >= j->len) {
        return MK_ERR_TRUNCATED;
    }
    if (j->s[j->pos] == '-') {
        neg = 1;
        j->pos += 1u;
        if (j->pos >= j->len) {
            return MK_ERR_TRUNCATED;
        }
    }
    if (j->s[j->pos] < '0' || j->s[j->pos] > '9') {
        return MK_ERR_BAD_HEADER;
    }
    lim = neg ? ((uint64_t)INT64_MAX + 1u) : (uint64_t)INT64_MAX;
    if (j->s[j->pos] == '0') {
        j->pos += 1u;
        if (j->pos < j->len && j->s[j->pos] >= '0' && j->s[j->pos] <= '9') {
            return MK_ERR_BAD_HEADER;
        }
    } else {
        while (j->pos < j->len && j->s[j->pos] >= '0' && j->s[j->pos] <= '9') {
            uint64_t d = (uint64_t)(j->s[j->pos] - '0');
            if (mag > (lim - d) / 10u) {
                return MK_ERR_OVERFLOW;
            }
            mag = mag * 10u + d;
            j->pos += 1u;
        }
    }
    if (j->pos < j->len && (j->s[j->pos] == '.' || j->s[j->pos] == 'e' || j->s[j->pos] == 'E')) {
        return MK_ERR_BAD_HEADER;
    }
    if (!neg) {
        *out = (int64_t)mag;
    } else if (mag == ((uint64_t)INT64_MAX + 1u)) {
        *out = INT64_MIN;
    } else {
        *out = -(int64_t)mag;
    }
    return MK_OK;
}

static mk_status_t mk_json_parse_u32(mk_json_cur_t *j, uint32_t *out) {
    uint64_t v = 0u;
    mk_status_t st = mk_json_parse_u64(j, &v);
    if (st != MK_OK) {
        return st;
    }
    if (v > (uint64_t)UINT32_MAX) {
        return MK_ERR_OVERFLOW;
    }
    *out = (uint32_t)v;
    return MK_OK;
}

static mk_status_t mk_json_parse_u16(mk_json_cur_t *j, uint16_t *out) {
    uint64_t v = 0u;
    mk_status_t st = mk_json_parse_u64(j, &v);
    if (st != MK_OK) {
        return st;
    }
    if (v > (uint64_t)UINT16_MAX) {
        return MK_ERR_OVERFLOW;
    }
    *out = (uint16_t)v;
    return MK_OK;
}

static mk_status_t mk_json_expect_ch(mk_json_cur_t *j, char ch) {
    mk_json_skip_ws(j);
    if (j->pos >= j->len) {
        return MK_ERR_TRUNCATED;
    }
    if (j->s[j->pos] != (uint8_t)ch) {
        return MK_ERR_BAD_HEADER;
    }
    j->pos += 1u;
    return MK_OK;
}

static mk_status_t mk_json_parse_u32_array(
    mk_json_cur_t *j, uint32_t **out_arr, size_t *out_len) {
    uint32_t *arr = NULL;
    size_t len = 0u, cap = 0u;
    mk_status_t st = mk_json_expect_ch(j, '[');
    if (st != MK_OK) {
        return st;
    }
    mk_json_skip_ws(j);
    if (j->pos < j->len && j->s[j->pos] == ']') {
        j->pos += 1u;
        *out_arr = NULL;
        *out_len = 0u;
        return MK_OK;
    }
    for (;;) {
        uint32_t v = 0u;
        st = mk_json_parse_u32(j, &v);
        if (st != MK_OK) {
            free(arr);
            return st;
        }
        if (len == cap) {
            size_t ncap = (cap == 0u) ? 8u : (cap * 2u);
            uint32_t *na;
            if (ncap > MK_MAX_MANIFEST_BYTES / sizeof(uint32_t)) {
                free(arr);
                return MK_ERR_SIZE_LIMIT;
            }
            na = (uint32_t *)realloc(arr, ncap * sizeof(uint32_t));
            if (na == NULL) {
                free(arr);
                return MK_ERR_ALLOC;
            }
            arr = na;
            cap = ncap;
        }
        arr[len++] = v;
        mk_json_skip_ws(j);
        if (j->pos >= j->len) {
            free(arr);
            return MK_ERR_TRUNCATED;
        }
        if (j->s[j->pos] == ']') {
            j->pos += 1u;
            *out_arr = arr;
            *out_len = len;
            return MK_OK;
        }
        if (j->s[j->pos] != ',') {
            free(arr);
            return MK_ERR_BAD_HEADER;
        }
        j->pos += 1u;
    }
}

static mk_status_t mk_json_parse_u16_array(
    mk_json_cur_t *j, uint16_t **out_arr, size_t *out_len) {
    uint16_t *arr = NULL;
    size_t len = 0u, cap = 0u;
    mk_status_t st = mk_json_expect_ch(j, '[');
    if (st != MK_OK) {
        return st;
    }
    mk_json_skip_ws(j);
    if (j->pos < j->len && j->s[j->pos] == ']') {
        j->pos += 1u;
        *out_arr = NULL;
        *out_len = 0u;
        return MK_OK;
    }
    for (;;) {
        uint16_t v = 0u;
        st = mk_json_parse_u16(j, &v);
        if (st != MK_OK) {
            free(arr);
            return st;
        }
        if (len == cap) {
            size_t ncap = (cap == 0u) ? 8u : (cap * 2u);
            uint16_t *na;
            if (ncap > MK_MAX_MANIFEST_BYTES / sizeof(uint16_t)) {
                free(arr);
                return MK_ERR_SIZE_LIMIT;
            }
            na = (uint16_t *)realloc(arr, ncap * sizeof(uint16_t));
            if (na == NULL) {
                free(arr);
                return MK_ERR_ALLOC;
            }
            arr = na;
            cap = ncap;
        }
        arr[len++] = v;
        mk_json_skip_ws(j);
        if (j->pos >= j->len) {
            free(arr);
            return MK_ERR_TRUNCATED;
        }
        if (j->s[j->pos] == ']') {
            j->pos += 1u;
            *out_arr = arr;
            *out_len = len;
            return MK_OK;
        }
        if (j->s[j->pos] != ',') {
            free(arr);
            return MK_ERR_BAD_HEADER;
        }
        j->pos += 1u;
    }
}

static mk_status_t mk_json_parse_u64_array(
    mk_json_cur_t *j, uint64_t **out_arr, size_t *out_len) {
    uint64_t *arr = NULL;
    size_t len = 0u, cap = 0u;
    mk_status_t st = mk_json_expect_ch(j, '[');
    if (st != MK_OK) {
        return st;
    }
    mk_json_skip_ws(j);
    if (j->pos < j->len && j->s[j->pos] == ']') {
        j->pos += 1u;
        *out_arr = NULL;
        *out_len = 0u;
        return MK_OK;
    }
    for (;;) {
        uint64_t v = 0u;
        st = mk_json_parse_u64(j, &v);
        if (st != MK_OK) {
            free(arr);
            return st;
        }
        if (len == cap) {
            size_t ncap = (cap == 0u) ? 8u : (cap * 2u);
            uint64_t *na;
            if (ncap > MK_MAX_MANIFEST_BYTES / sizeof(uint64_t)) {
                free(arr);
                return MK_ERR_SIZE_LIMIT;
            }
            na = (uint64_t *)realloc(arr, ncap * sizeof(uint64_t));
            if (na == NULL) {
                free(arr);
                return MK_ERR_ALLOC;
            }
            arr = na;
            cap = ncap;
        }
        arr[len++] = v;
        mk_json_skip_ws(j);
        if (j->pos >= j->len) {
            free(arr);
            return MK_ERR_TRUNCATED;
        }
        if (j->s[j->pos] == ']') {
            j->pos += 1u;
            *out_arr = arr;
            *out_len = len;
            return MK_OK;
        }
        if (j->s[j->pos] != ',') {
            free(arr);
            return MK_ERR_BAD_HEADER;
        }
        j->pos += 1u;
    }
}

static mk_status_t mk_json_parse_i64_array(
    mk_json_cur_t *j, int64_t **out_arr, size_t *out_len) {
    int64_t *arr = NULL;
    size_t len = 0u, cap = 0u;
    mk_status_t st = mk_json_expect_ch(j, '[');
    if (st != MK_OK) {
        return st;
    }
    mk_json_skip_ws(j);
    if (j->pos < j->len && j->s[j->pos] == ']') {
        j->pos += 1u;
        *out_arr = NULL;
        *out_len = 0u;
        return MK_OK;
    }
    for (;;) {
        int64_t v = 0;
        st = mk_json_parse_i64(j, &v);
        if (st != MK_OK) {
            free(arr);
            return st;
        }
        if (len == cap) {
            size_t ncap = (cap == 0u) ? 8u : (cap * 2u);
            int64_t *na;
            if (ncap > MK_MAX_MANIFEST_BYTES / sizeof(int64_t)) {
                free(arr);
                return MK_ERR_SIZE_LIMIT;
            }
            na = (int64_t *)realloc(arr, ncap * sizeof(int64_t));
            if (na == NULL) {
                free(arr);
                return MK_ERR_ALLOC;
            }
            arr = na;
            cap = ncap;
        }
        arr[len++] = v;
        mk_json_skip_ws(j);
        if (j->pos >= j->len) {
            free(arr);
            return MK_ERR_TRUNCATED;
        }
        if (j->s[j->pos] == ']') {
            j->pos += 1u;
            *out_arr = arr;
            *out_len = len;
            return MK_OK;
        }
        if (j->s[j->pos] != ',') {
            free(arr);
            return MK_ERR_BAD_HEADER;
        }
        j->pos += 1u;
    }
}

static mk_status_t mk_json_parse_u64_pair_array(
    mk_json_cur_t *j, mk_u64_pair_t **out_arr, size_t *out_len) {
    mk_u64_pair_t *arr = NULL;
    size_t len = 0u, cap = 0u;
    mk_status_t st = mk_json_expect_ch(j, '[');
    if (st != MK_OK) {
        return st;
    }
    mk_json_skip_ws(j);
    if (j->pos < j->len && j->s[j->pos] == ']') {
        j->pos += 1u;
        *out_arr = NULL;
        *out_len = 0u;
        return MK_OK;
    }
    for (;;) {
        mk_u64_pair_t pair;
        pair.first = 0u;
        pair.second = 0u;
        st = mk_json_expect_ch(j, '[');
        if (st == MK_OK) st = mk_json_parse_u64(j, &pair.first);
        if (st == MK_OK) st = mk_json_expect_ch(j, ',');
        if (st == MK_OK) st = mk_json_parse_u64(j, &pair.second);
        if (st == MK_OK) st = mk_json_expect_ch(j, ']');
        if (st != MK_OK) {
            free(arr);
            return st;
        }
        if (len == cap) {
            size_t ncap = (cap == 0u) ? 8u : (cap * 2u);
            mk_u64_pair_t *na;
            if (ncap > MK_MAX_MANIFEST_BYTES / sizeof(mk_u64_pair_t)) {
                free(arr);
                return MK_ERR_SIZE_LIMIT;
            }
            na = (mk_u64_pair_t *)realloc(arr, ncap * sizeof(mk_u64_pair_t));
            if (na == NULL) {
                free(arr);
                return MK_ERR_ALLOC;
            }
            arr = na;
            cap = ncap;
        }
        arr[len++] = pair;
        mk_json_skip_ws(j);
        if (j->pos >= j->len) {
            free(arr);
            return MK_ERR_TRUNCATED;
        }
        if (j->s[j->pos] == ']') {
            j->pos += 1u;
            *out_arr = arr;
            *out_len = len;
            return MK_OK;
        }
        if (j->s[j->pos] != ',') {
            free(arr);
            return MK_ERR_BAD_HEADER;
        }
        j->pos += 1u;
    }
}

MK_API void mk_base_fingerprint_free(mk_base_fingerprint_t *fp) {
    if (fp == NULL) {
        return;
    }
    mk_str_free(&fp->schema);
    mk_str_free(&fp->base_model_name_or_path);
    mk_str_free(&fp->vo_basis_sha256);
    mk_str_free(&fp->rotation_kind);
    free(fp->rotation_layers);
    mk_str_free(&fp->rotation_sha256);
    memset(fp, 0, sizeof(*fp));
}

static mk_status_t mk_base_fingerprint_validate(
    const mk_base_fingerprint_t *fp, int require_schema) {
    uint8_t dig[MK_SHA256_BYTES];
    if (fp->has_schema) {
        if (!mk_str_eq_lit(&fp->schema, MK_BASE_FINGERPRINT_SCHEMA_V1) &&
            !mk_str_eq_lit(&fp->schema, MK_BASE_FINGERPRINT_SCHEMA_V2)) {
            return MK_ERR_SECURITY;
        }
    } else if (require_schema) {
        return MK_ERR_SECURITY;
    }
    if (fp->has_vo_basis_sha256 && !mk_str_decode_hex32(&fp->vo_basis_sha256, dig)) {
        return MK_ERR_SECURITY;
    }
    if (fp->has_rotation_sha256 && !mk_str_decode_hex32(&fp->rotation_sha256, dig)) {
        return MK_ERR_SECURITY;
    }
    return MK_OK;
}

static mk_status_t mk_json_parse_base_fingerprint_obj(
    mk_json_cur_t *j, mk_base_fingerprint_t *out) {
    uint32_t seen = 0u;
    mk_status_t st;
    memset(out, 0, sizeof(*out));
    st = mk_json_expect_ch(j, '{');
    if (st != MK_OK) {
        return st;
    }
    mk_json_skip_ws(j);
    if (j->pos < j->len && j->s[j->pos] == '}') {
        j->pos += 1u;
        return MK_OK;
    }
    for (;;) {
        mk_str_t key;
        uint32_t bit = 0u;
        key.ptr = NULL;
        key.len = 0u;
        st = mk_json_parse_string(j, &key);
        if (st == MK_OK) st = mk_json_expect_ch(j, ':');
        if (st != MK_OK) {
            mk_str_free(&key);
            mk_base_fingerprint_free(out);
            return st;
        }
        if (mk_str_eq_lit(&key, "schema")) bit = 1u << 0u;
        else if (mk_str_eq_lit(&key, "base_model_name_or_path")) bit = 1u << 1u;
        else if (mk_str_eq_lit(&key, "vo_basis_sha256")) bit = 1u << 2u;
        else if (mk_str_eq_lit(&key, "is_oscar_rv_folded")) bit = 1u << 3u;
        else if (mk_str_eq_lit(&key, "rotation_kind")) bit = 1u << 4u;
        else if (mk_str_eq_lit(&key, "rotation_layers")) bit = 1u << 5u;
        else if (mk_str_eq_lit(&key, "rotation_sha256")) bit = 1u << 6u;
        else {
            mk_str_free(&key);
            mk_base_fingerprint_free(out);
            return MK_ERR_SECURITY;
        }
        mk_str_free(&key);
        if ((seen & bit) != 0u) {
            mk_base_fingerprint_free(out);
            return MK_ERR_SECURITY;
        }
        seen |= bit;

        if (!mk_json_try_null(j)) {
            if (bit == (1u << 0u)) {
                st = mk_json_parse_string(j, &out->schema);
                if (st == MK_OK) out->has_schema = 1;
            } else if (bit == (1u << 1u)) {
                st = mk_json_parse_string(j, &out->base_model_name_or_path);
                if (st == MK_OK) out->has_base_model_name_or_path = 1;
            } else if (bit == (1u << 2u)) {
                st = mk_json_parse_string(j, &out->vo_basis_sha256);
                if (st == MK_OK) out->has_vo_basis_sha256 = 1;
            } else if (bit == (1u << 3u)) {
                st = mk_json_parse_bool(j, &out->is_oscar_rv_folded);
                if (st == MK_OK) out->has_is_oscar_rv_folded = 1;
            } else if (bit == (1u << 4u)) {
                st = mk_json_parse_string(j, &out->rotation_kind);
                if (st == MK_OK) out->has_rotation_kind = 1;
            } else if (bit == (1u << 5u)) {
                st = mk_json_parse_u32_array(j, &out->rotation_layers, &out->rotation_layers_len);
                if (st == MK_OK) out->has_rotation_layers = 1;
            } else {
                st = mk_json_parse_string(j, &out->rotation_sha256);
                if (st == MK_OK) out->has_rotation_sha256 = 1;
            }
            if (st != MK_OK) {
                mk_base_fingerprint_free(out);
                return st;
            }
        }
        mk_json_skip_ws(j);
        if (j->pos >= j->len) {
            mk_base_fingerprint_free(out);
            return MK_ERR_TRUNCATED;
        }
        if (j->s[j->pos] == '}') {
            j->pos += 1u;
            return MK_OK;
        }
        if (j->s[j->pos] != ',') {
            mk_base_fingerprint_free(out);
            return MK_ERR_BAD_HEADER;
        }
        j->pos += 1u;
    }
}

MK_API mk_status_t mk_base_fingerprint_parse(
    const uint8_t *json, size_t len, int require_schema, mk_base_fingerprint_t *out) {
    mk_json_cur_t cur;
    mk_status_t st;
    if (out != NULL) {
        memset(out, 0, sizeof(*out));
    }
    if (json == NULL || len == 0u || out == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (len > MK_MAX_MANIFEST_BYTES) {
        return MK_ERR_SIZE_LIMIT;
    }
    cur.s = json;
    cur.len = len;
    cur.pos = 0u;
    st = mk_json_parse_base_fingerprint_obj(&cur, out);
    if (st != MK_OK) {
        return st;
    }
    mk_json_skip_ws(&cur);
    if (cur.pos != cur.len) {
        mk_base_fingerprint_free(out);
        return MK_ERR_TRAILING_BYTES;
    }
    st = mk_base_fingerprint_validate(out, require_schema);
    if (st != MK_OK) {
        mk_base_fingerprint_free(out);
        return st;
    }
    return MK_OK;
}

static mk_status_t mk_json_parse_ordered_rev_obj(
    mk_json_cur_t *j, mk_ordered_revision_t *out) {
    uint32_t seen = 0u;
    mk_status_t st;
    memset(out, 0, sizeof(*out));
    st = mk_json_expect_ch(j, '{');
    if (st != MK_OK) {
        return st;
    }
    for (;;) {
        mk_str_t key;
        uint32_t bit = 0u;
        key.ptr = NULL;
        key.len = 0u;
        st = mk_json_parse_string(j, &key);
        if (st == MK_OK) st = mk_json_expect_ch(j, ':');
        if (st != MK_OK) {
            mk_str_free(&key);
            mk_str_free(&out->content_hash);
            return st;
        }
        if (mk_str_eq_lit(&key, "memory_id")) bit = 1u << 0u;
        else if (mk_str_eq_lit(&key, "revision_id")) bit = 1u << 1u;
        else if (mk_str_eq_lit(&key, "lineage_id")) bit = 1u << 2u;
        else if (mk_str_eq_lit(&key, "content_hash")) bit = 1u << 3u;
        else if (mk_str_eq_lit(&key, "valid_from_ts")) bit = 1u << 4u;
        else if (mk_str_eq_lit(&key, "valid_to_ts")) bit = 1u << 5u;
        else if (mk_str_eq_lit(&key, "repo_id")) bit = 1u << 6u;
        else {
            mk_str_free(&key);
            mk_str_free(&out->content_hash);
            return MK_ERR_SECURITY;
        }
        mk_str_free(&key);
        if ((seen & bit) != 0u) {
            mk_str_free(&out->content_hash);
            return MK_ERR_SECURITY;
        }
        seen |= bit;
        if (bit == (1u << 0u)) st = mk_json_parse_i64(j, &out->memory_id);
        else if (bit == (1u << 1u)) st = mk_json_parse_i64(j, &out->revision_id);
        else if (bit == (1u << 2u)) st = mk_json_parse_i64(j, &out->lineage_id);
        else if (bit == (1u << 3u)) st = mk_json_parse_string(j, &out->content_hash);
        else if (bit == (1u << 4u)) st = mk_json_parse_i64(j, &out->valid_from_ts);
        else if (bit == (1u << 5u)) st = mk_json_parse_i64(j, &out->valid_to_ts);
        else st = mk_json_parse_i64(j, &out->repo_id);
        if (st != MK_OK) {
            mk_str_free(&out->content_hash);
            return st;
        }
        mk_json_skip_ws(j);
        if (j->pos >= j->len) {
            mk_str_free(&out->content_hash);
            return MK_ERR_TRUNCATED;
        }
        if (j->s[j->pos] == '}') {
            j->pos += 1u;
            if (seen != 0x7Fu) {
                mk_str_free(&out->content_hash);
                return MK_ERR_BAD_HEADER;
            }
            return MK_OK;
        }
        if (j->s[j->pos] != ',') {
            mk_str_free(&out->content_hash);
            return MK_ERR_BAD_HEADER;
        }
        j->pos += 1u;
    }
}

static mk_status_t mk_json_parse_chunk_span_obj(
    mk_json_cur_t *j, mk_chunk_span_t *out) {
    uint32_t seen = 0u;
    mk_status_t st;
    memset(out, 0, sizeof(*out));
    st = mk_json_expect_ch(j, '{');
    if (st != MK_OK) {
        return st;
    }
    for (;;) {
        mk_str_t key;
        uint32_t bit = 0u;
        key.ptr = NULL;
        key.len = 0u;
        st = mk_json_parse_string(j, &key);
        if (st == MK_OK) st = mk_json_expect_ch(j, ':');
        if (st != MK_OK) {
            mk_str_free(&key);
            mk_str_free(&out->id);
            return st;
        }
        if (mk_str_eq_lit(&key, "id")) bit = 1u << 0u;
        else if (mk_str_eq_lit(&key, "start")) bit = 1u << 1u;
        else if (mk_str_eq_lit(&key, "end")) bit = 1u << 2u;
        else {
            mk_str_free(&key);
            mk_str_free(&out->id);
            return MK_ERR_SECURITY;
        }
        mk_str_free(&key);
        if ((seen & bit) != 0u) {
            mk_str_free(&out->id);
            return MK_ERR_SECURITY;
        }
        seen |= bit;
        if (bit == (1u << 0u)) st = mk_json_parse_string(j, &out->id);
        else if (bit == (1u << 1u)) st = mk_json_parse_u32(j, &out->start);
        else st = mk_json_parse_u32(j, &out->end);
        if (st != MK_OK) {
            mk_str_free(&out->id);
            return st;
        }
        mk_json_skip_ws(j);
        if (j->pos >= j->len) {
            mk_str_free(&out->id);
            return MK_ERR_TRUNCATED;
        }
        if (j->s[j->pos] == '}') {
            j->pos += 1u;
            if (seen != 0x07u) {
                mk_str_free(&out->id);
                return MK_ERR_BAD_HEADER;
            }
            return MK_OK;
        }
        if (j->s[j->pos] != ',') {
            mk_str_free(&out->id);
            return MK_ERR_BAD_HEADER;
        }
        j->pos += 1u;
    }
}

MK_API void mk_manifest_free(mk_manifest_t *m) {
    size_t i;
    if (m == NULL) {
        return;
    }
    mk_str_free(&m->content_hash);
    free(m->source_byte_ranges);
    mk_str_free(&m->tokenizer_fingerprint);
    free(m->token_ids);
    free(m->byte_token_map);
    mk_str_free(&m->embedder_fingerprint);
    mk_str_free(&m->representation_kind);
    mk_str_free(&m->model_fingerprint);
    mk_str_free(&m->adapter_fingerprint);
    free(m->layer_set);
    free(m->shape);
    mk_str_free(&m->dtype);
    mk_str_free(&m->quantization);
    mk_str_free(&m->position_contract);
    mk_str_free(&m->payload_reference);
    mk_str_free(&m->checksum);
    mk_str_free(&m->manifest_hmac_hex);
    if (m->ordered_revisions != NULL) {
        for (i = 0u; i < m->ordered_revisions_len; ++i) {
            mk_str_free(&m->ordered_revisions[i].content_hash);
        }
        free(m->ordered_revisions);
    }
    mk_str_free(&m->prefix_token_sha256);
    mk_str_free(&m->separator);
    mk_str_free(&m->family);
    mk_str_free(&m->question_sha256);
    mk_str_free(&m->system_prompt_sha256);
    if (m->chunk_spans != NULL) {
        for (i = 0u; i < m->chunk_spans_len; ++i) {
            mk_str_free(&m->chunk_spans[i].id);
        }
        free(m->chunk_spans);
    }
    mk_str_free(&m->rank0_chunk_id);
    free(m->constituent_memory_ids);
    mk_base_fingerprint_free(&m->base_fingerprint);
    memset(m, 0, sizeof(*m));
}

static int mk_manifest_field_index(const mk_str_t *key) {
    static const char *const FIELDS[42] = {
        "memory_id",              /* 0 */
        "revision_id",            /* 1 */
        "parent_id",              /* 2 */
        "lineage_id",             /* 3 */
        "principal_scope",        /* 4 */
        "policy_generation",      /* 5 */
        "transaction_generation", /* 6 */
        "valid_from_ts",          /* 7 */
        "valid_to_ts",            /* 8 */
        "content_hash",           /* 9 */
        "source_byte_ranges",     /* 10 */
        "tokenizer_fingerprint",  /* 11 */
        "token_ids",              /* 12 */
        "byte_token_map",         /* 13 */
        "embedder_fingerprint",   /* 14 */
        "representation_kind",    /* 15 */
        "model_fingerprint",      /* 16 */
        "adapter_fingerprint",    /* 17 */
        "layer_set",              /* 18 */
        "shape",                  /* 19 */
        "dtype",                  /* 20 */
        "quantization",           /* 21 */
        "position_contract",      /* 22 */
        "payload_reference",      /* 23 */
        "checksum",               /* 24 */
        "manifest_hmac_hex",      /* 25 */
        "manifest_schema",        /* 26 */
        "ordered_revisions",      /* 27 */
        "prefix_token_sha256",    /* 28 */
        "n_pos",                  /* 29 */
        "tmax",                   /* 30 */
        "enable_thinking",        /* 31 */
        "separator",              /* 32 */
        "family",                 /* 33 */
        "question_sha256",        /* 34 */
        "system_prompt_sha256",   /* 35 */
        "chunk_spans",            /* 36 */
        "rank0_chunk_id",         /* 37 */
        "chunk_layout_unknown",   /* 38 */
        "constituent_memory_ids", /* 39 */
        "captured_token_origin",  /* 40 */
        "base_fingerprint"        /* 41 */
    };
    int idx;
    for (idx = 0; idx < 42; ++idx) {
        if (mk_str_eq_lit(key, FIELDS[idx])) {
            return idx;
        }
    }
    return -1;
}

MK_API mk_status_t mk_manifest_parse(
    const uint8_t *json, size_t len, mk_manifest_t *out) {
    /* Non-Option fields without #[serde(default)] in MemoryPageManifest (bits 0..24 except 2 & 17). */
    const uint64_t REQUIRED_MASK =
        (UINT64_C(1) << 0u)  | (UINT64_C(1) << 1u)  | (UINT64_C(1) << 3u)  |
        (UINT64_C(1) << 4u)  | (UINT64_C(1) << 5u)  | (UINT64_C(1) << 6u)  |
        (UINT64_C(1) << 7u)  | (UINT64_C(1) << 8u)  | (UINT64_C(1) << 9u)  |
        (UINT64_C(1) << 10u) | (UINT64_C(1) << 11u) | (UINT64_C(1) << 12u) |
        (UINT64_C(1) << 13u) | (UINT64_C(1) << 14u) | (UINT64_C(1) << 15u) |
        (UINT64_C(1) << 16u) | (UINT64_C(1) << 18u) | (UINT64_C(1) << 19u) |
        (UINT64_C(1) << 20u) | (UINT64_C(1) << 21u) | (UINT64_C(1) << 22u) |
        (UINT64_C(1) << 23u) | (UINT64_C(1) << 24u);
    mk_json_cur_t cur;
    uint64_t seen = 0u;
    mk_status_t st;

    if (out != NULL) {
        memset(out, 0, sizeof(*out));
    }
    if (json == NULL || len == 0u || out == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (len > MK_MAX_MANIFEST_BYTES) {
        return MK_ERR_SIZE_LIMIT;
    }

    cur.s = json;
    cur.len = len;
    cur.pos = 0u;
    st = mk_json_expect_ch(&cur, '{');
    if (st != MK_OK) {
        return st;
    }
    mk_json_skip_ws(&cur);
    if (cur.pos < cur.len && cur.s[cur.pos] == '}') {
        return MK_ERR_BAD_HEADER;
    }

    for (;;) {
        mk_str_t key;
        int fidx;
        uint64_t bit;
        key.ptr = NULL;
        key.len = 0u;

        st = mk_json_parse_string(&cur, &key);
        if (st == MK_OK) st = mk_json_expect_ch(&cur, ':');
        if (st != MK_OK) {
            mk_str_free(&key);
            mk_manifest_free(out);
            return st;
        }
        fidx = mk_manifest_field_index(&key);
        mk_str_free(&key);
        if (fidx < 0) {
            mk_manifest_free(out);
            return MK_ERR_SECURITY;
        }
        bit = UINT64_C(1) << (unsigned int)fidx;
        if ((seen & bit) != 0u) {
            mk_manifest_free(out);
            return MK_ERR_SECURITY;
        }
        seen |= bit;

        switch (fidx) {
            case 0:  st = mk_json_parse_i64(&cur, &out->memory_id); break;
            case 1:  st = mk_json_parse_i64(&cur, &out->revision_id); break;
            case 2:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_i64(&cur, &out->parent_id);
                    if (st == MK_OK) out->has_parent_id = 1;
                }
                break;
            case 3:  st = mk_json_parse_i64(&cur, &out->lineage_id); break;
            case 4:
                st = mk_json_expect_ch(&cur, '[');
                if (st == MK_OK) st = mk_json_parse_i64(&cur, &out->principal_scope[0]);
                if (st == MK_OK) st = mk_json_expect_ch(&cur, ',');
                if (st == MK_OK) st = mk_json_parse_i64(&cur, &out->principal_scope[1]);
                if (st == MK_OK) st = mk_json_expect_ch(&cur, ']');
                break;
            case 5:  st = mk_json_parse_u64(&cur, &out->policy_generation); break;
            case 6:  st = mk_json_parse_u64(&cur, &out->transaction_generation); break;
            case 7:  st = mk_json_parse_i64(&cur, &out->valid_from_ts); break;
            case 8:  st = mk_json_parse_i64(&cur, &out->valid_to_ts); break;
            case 9:  st = mk_json_parse_string(&cur, &out->content_hash); break;
            case 10: st = mk_json_parse_u64_pair_array(&cur, &out->source_byte_ranges, &out->source_byte_ranges_len); break;
            case 11: st = mk_json_parse_string(&cur, &out->tokenizer_fingerprint); break;
            case 12: st = mk_json_parse_u32_array(&cur, &out->token_ids, &out->token_ids_len); break;
            case 13: st = mk_json_parse_u64_pair_array(&cur, &out->byte_token_map, &out->byte_token_map_len); break;
            case 14: st = mk_json_parse_string(&cur, &out->embedder_fingerprint); break;
            case 15: st = mk_json_parse_string(&cur, &out->representation_kind); break;
            case 16: st = mk_json_parse_string(&cur, &out->model_fingerprint); break;
            case 17:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_string(&cur, &out->adapter_fingerprint);
                    if (st == MK_OK) out->has_adapter_fingerprint = 1;
                }
                break;
            case 18: st = mk_json_parse_u16_array(&cur, &out->layer_set, &out->layer_set_len); break;
            case 19: st = mk_json_parse_u64_array(&cur, &out->shape, &out->shape_len); break;
            case 20: st = mk_json_parse_string(&cur, &out->dtype); break;
            case 21: st = mk_json_parse_string(&cur, &out->quantization); break;
            case 22: st = mk_json_parse_string(&cur, &out->position_contract); break;
            case 23: st = mk_json_parse_string(&cur, &out->payload_reference); break;
            case 24: st = mk_json_parse_string(&cur, &out->checksum); break;
            case 25:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_string(&cur, &out->manifest_hmac_hex);
                    if (st == MK_OK) out->has_manifest_hmac_hex = 1;
                }
                break;
            case 26:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_u32(&cur, &out->manifest_schema);
                    if (st == MK_OK) out->has_manifest_schema = 1;
                }
                break;
            case 27: {
                mk_ordered_revision_t *arr = NULL;
                size_t alen = 0u, acap = 0u;
                st = mk_json_expect_ch(&cur, '[');
                if (st == MK_OK) {
                    mk_json_skip_ws(&cur);
                    if (cur.pos < cur.len && cur.s[cur.pos] == ']') {
                        cur.pos += 1u;
                    } else {
                        for (;;) {
                            mk_ordered_revision_t item;
                            st = mk_json_parse_ordered_rev_obj(&cur, &item);
                            if (st != MK_OK) {
                                break;
                            }
                            if (alen == acap) {
                                size_t ncap = (acap == 0u) ? 4u : (acap * 2u);
                                mk_ordered_revision_t *na;
                                if (ncap > MK_MAX_MANIFEST_BYTES / sizeof(mk_ordered_revision_t)) {
                                    mk_str_free(&item.content_hash);
                                    st = MK_ERR_SIZE_LIMIT;
                                    break;
                                }
                                na = (mk_ordered_revision_t *)realloc(arr, ncap * sizeof(mk_ordered_revision_t));
                                if (na == NULL) {
                                    mk_str_free(&item.content_hash);
                                    st = MK_ERR_ALLOC;
                                    break;
                                }
                                arr = na;
                                acap = ncap;
                            }
                            arr[alen++] = item;
                            mk_json_skip_ws(&cur);
                            if (cur.pos >= cur.len) {
                                st = MK_ERR_TRUNCATED;
                                break;
                            }
                            if (cur.s[cur.pos] == ']') {
                                cur.pos += 1u;
                                break;
                            }
                            if (cur.s[cur.pos] != ',') {
                                st = MK_ERR_BAD_HEADER;
                                break;
                            }
                            cur.pos += 1u;
                        }
                    }
                }
                out->ordered_revisions = arr;
                out->ordered_revisions_len = alen;
                break;
            }
            case 28:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_string(&cur, &out->prefix_token_sha256);
                    if (st == MK_OK) out->has_prefix_token_sha256 = 1;
                }
                break;
            case 29:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_u32(&cur, &out->n_pos);
                    if (st == MK_OK) out->has_n_pos = 1;
                }
                break;
            case 30:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_u32(&cur, &out->tmax);
                    if (st == MK_OK) out->has_tmax = 1;
                }
                break;
            case 31:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_bool(&cur, &out->enable_thinking);
                    if (st == MK_OK) out->has_enable_thinking = 1;
                }
                break;
            case 32:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_string(&cur, &out->separator);
                    if (st == MK_OK) out->has_separator = 1;
                }
                break;
            case 33:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_string(&cur, &out->family);
                    if (st == MK_OK) out->has_family = 1;
                }
                break;
            case 34:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_string(&cur, &out->question_sha256);
                    if (st == MK_OK) out->has_question_sha256 = 1;
                }
                break;
            case 35:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_string(&cur, &out->system_prompt_sha256);
                    if (st == MK_OK) out->has_system_prompt_sha256 = 1;
                }
                break;
            case 36: {
                mk_chunk_span_t *arr = NULL;
                size_t alen = 0u, acap = 0u;
                st = mk_json_expect_ch(&cur, '[');
                if (st == MK_OK) {
                    mk_json_skip_ws(&cur);
                    if (cur.pos < cur.len && cur.s[cur.pos] == ']') {
                        cur.pos += 1u;
                    } else {
                        for (;;) {
                            mk_chunk_span_t item;
                            st = mk_json_parse_chunk_span_obj(&cur, &item);
                            if (st != MK_OK) {
                                break;
                            }
                            if (alen == acap) {
                                size_t ncap = (acap == 0u) ? 4u : (acap * 2u);
                                mk_chunk_span_t *na;
                                if (ncap > MK_MAX_MANIFEST_BYTES / sizeof(mk_chunk_span_t)) {
                                    mk_str_free(&item.id);
                                    st = MK_ERR_SIZE_LIMIT;
                                    break;
                                }
                                na = (mk_chunk_span_t *)realloc(arr, ncap * sizeof(mk_chunk_span_t));
                                if (na == NULL) {
                                    mk_str_free(&item.id);
                                    st = MK_ERR_ALLOC;
                                    break;
                                }
                                arr = na;
                                acap = ncap;
                            }
                            arr[alen++] = item;
                            mk_json_skip_ws(&cur);
                            if (cur.pos >= cur.len) {
                                st = MK_ERR_TRUNCATED;
                                break;
                            }
                            if (cur.s[cur.pos] == ']') {
                                cur.pos += 1u;
                                break;
                            }
                            if (cur.s[cur.pos] != ',') {
                                st = MK_ERR_BAD_HEADER;
                                break;
                            }
                            cur.pos += 1u;
                        }
                    }
                }
                out->chunk_spans = arr;
                out->chunk_spans_len = alen;
                break;
            }
            case 37:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_string(&cur, &out->rank0_chunk_id);
                    if (st == MK_OK) out->has_rank0_chunk_id = 1;
                }
                break;
            case 38:
                st = mk_json_parse_bool(&cur, &out->chunk_layout_unknown);
                break;
            case 39:
                st = mk_json_parse_i64_array(&cur, &out->constituent_memory_ids, &out->constituent_memory_ids_len);
                break;
            case 40:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_u32(&cur, &out->captured_token_origin);
                    if (st == MK_OK) out->has_captured_token_origin = 1;
                }
                break;
            case 41:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_base_fingerprint_obj(&cur, &out->base_fingerprint);
                    if (st == MK_OK) out->has_base_fingerprint = 1;
                }
                break;
            default:
                st = MK_ERR_SECURITY;
                break;
        }
        if (st != MK_OK) {
            mk_manifest_free(out);
            return st;
        }

        mk_json_skip_ws(&cur);
        if (cur.pos >= cur.len) {
            mk_manifest_free(out);
            return MK_ERR_TRUNCATED;
        }
        if (cur.s[cur.pos] == '}') {
            cur.pos += 1u;
            break;
        }
        if (cur.s[cur.pos] != ',') {
            mk_manifest_free(out);
            return MK_ERR_BAD_HEADER;
        }
        cur.pos += 1u;
    }

    mk_json_skip_ws(&cur);
    if (cur.pos != cur.len) {
        mk_manifest_free(out);
        return MK_ERR_TRAILING_BYTES;
    }
    if ((seen & REQUIRED_MASK) != REQUIRED_MASK) {
        mk_manifest_free(out);
        return MK_ERR_BAD_HEADER;
    }
    if (out->has_base_fingerprint) {
        st = mk_base_fingerprint_validate(&out->base_fingerprint, 0);
        if (st != MK_OK) {
            mk_manifest_free(out);
            return st;
        }
    }
    return MK_OK;
}

static mk_status_t mk_jbuf_push_u64_dec(mk_buf_t *b, uint64_t v) {
    char digits[24];
    size_t n = 0u, k;
    char rev[24];
    if (v == 0u) {
        return mk_jbuf_push_ch(b, '0', MK_MAX_MANIFEST_BYTES);
    }
    while (v > 0u) {
        digits[n++] = (char)('0' + (v % 10u));
        v /= 10u;
    }
    for (k = 0u; k < n; ++k) {
        rev[k] = digits[n - 1u - k];
    }
    return mk_jbuf_push(b, rev, n, MK_MAX_MANIFEST_BYTES);
}

static mk_status_t mk_jbuf_push_i64_dec(mk_buf_t *b, int64_t v) {
    uint64_t mag;
    mk_status_t st;
    if (v >= 0) {
        return mk_jbuf_push_u64_dec(b, (uint64_t)v);
    }
    st = mk_jbuf_push_ch(b, '-', MK_MAX_MANIFEST_BYTES);
    if (st != MK_OK) {
        return st;
    }
    mag = (v == INT64_MIN) ? ((uint64_t)INT64_MAX + 1u) : (uint64_t)(-v);
    return mk_jbuf_push_u64_dec(b, mag);
}

static mk_status_t mk_jbuf_push_json_str(mk_buf_t *b, const mk_str_t *s) {
    static const char HEX[16] = {
        '0', '1', '2', '3', '4', '5', '6', '7',
        '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'
    };
    mk_status_t st = mk_jbuf_push_ch(b, '"', MK_MAX_MANIFEST_BYTES);
    size_t i;
    if (st != MK_OK) {
        return st;
    }
    if (s != NULL && s->ptr != NULL) {
        for (i = 0u; i < s->len && st == MK_OK; ++i) {
            uint8_t c = (uint8_t)s->ptr[i];
            if (c == '"') st = mk_jbuf_push_lit(b, "\\\"", MK_MAX_MANIFEST_BYTES);
            else if (c == '\\') st = mk_jbuf_push_lit(b, "\\\\", MK_MAX_MANIFEST_BYTES);
            else if (c == '\b') st = mk_jbuf_push_lit(b, "\\b", MK_MAX_MANIFEST_BYTES);
            else if (c == '\f') st = mk_jbuf_push_lit(b, "\\f", MK_MAX_MANIFEST_BYTES);
            else if (c == '\n') st = mk_jbuf_push_lit(b, "\\n", MK_MAX_MANIFEST_BYTES);
            else if (c == '\r') st = mk_jbuf_push_lit(b, "\\r", MK_MAX_MANIFEST_BYTES);
            else if (c == '\t') st = mk_jbuf_push_lit(b, "\\t", MK_MAX_MANIFEST_BYTES);
            else if (c < 0x20u) {
                char uesc[6];
                uesc[0] = '\\'; uesc[1] = 'u'; uesc[2] = '0'; uesc[3] = '0';
                uesc[4] = HEX[(c >> 4u) & 0x0Fu];
                uesc[5] = HEX[c & 0x0Fu];
                st = mk_jbuf_push(b, uesc, 6u, MK_MAX_MANIFEST_BYTES);
            } else {
                st = mk_jbuf_push(b, &c, 1u, MK_MAX_MANIFEST_BYTES);
            }
        }
    }
    if (st == MK_OK) {
        st = mk_jbuf_push_ch(b, '"', MK_MAX_MANIFEST_BYTES);
    }
    return st;
}

static mk_status_t mk_jbuf_push_key(mk_buf_t *b, int *first, const char *key) {
    mk_status_t st = MK_OK;
    if (!(*first)) {
        st = mk_jbuf_push_ch(b, ',', MK_MAX_MANIFEST_BYTES);
    }
    *first = 0;
    if (st == MK_OK) st = mk_jbuf_push_ch(b, '"', MK_MAX_MANIFEST_BYTES);
    if (st == MK_OK) st = mk_jbuf_push_lit(b, key, MK_MAX_MANIFEST_BYTES);
    if (st == MK_OK) st = mk_jbuf_push_lit(b, "\":", MK_MAX_MANIFEST_BYTES);
    return st;
}

static mk_status_t mk_jbuf_push_base_fingerprint(
    mk_buf_t *b, const mk_base_fingerprint_t *fp) {
    int first = 1;
    size_t i;
    mk_status_t st = mk_jbuf_push_ch(b, '{', MK_MAX_MANIFEST_BYTES);
    if (st == MK_OK && fp->has_schema) {
        st = mk_jbuf_push_key(b, &first, "schema");
        if (st == MK_OK) st = mk_jbuf_push_json_str(b, &fp->schema);
    }
    if (st == MK_OK && fp->has_base_model_name_or_path) {
        st = mk_jbuf_push_key(b, &first, "base_model_name_or_path");
        if (st == MK_OK) st = mk_jbuf_push_json_str(b, &fp->base_model_name_or_path);
    }
    if (st == MK_OK && fp->has_vo_basis_sha256) {
        st = mk_jbuf_push_key(b, &first, "vo_basis_sha256");
        if (st == MK_OK) st = mk_jbuf_push_json_str(b, &fp->vo_basis_sha256);
    }
    if (st == MK_OK && fp->has_is_oscar_rv_folded) {
        st = mk_jbuf_push_key(b, &first, "is_oscar_rv_folded");
        if (st == MK_OK) st = mk_jbuf_push_lit(b, fp->is_oscar_rv_folded ? "true" : "false", MK_MAX_MANIFEST_BYTES);
    }
    if (st == MK_OK && fp->has_rotation_kind) {
        st = mk_jbuf_push_key(b, &first, "rotation_kind");
        if (st == MK_OK) st = mk_jbuf_push_json_str(b, &fp->rotation_kind);
    }
    if (st == MK_OK && fp->has_rotation_layers) {
        st = mk_jbuf_push_key(b, &first, "rotation_layers");
        if (st == MK_OK) st = mk_jbuf_push_ch(b, '[', MK_MAX_MANIFEST_BYTES);
        for (i = 0u; i < fp->rotation_layers_len && st == MK_OK; ++i) {
            if (i > 0u) st = mk_jbuf_push_ch(b, ',', MK_MAX_MANIFEST_BYTES);
            if (st == MK_OK) st = mk_jbuf_push_u64_dec(b, (uint64_t)fp->rotation_layers[i]);
        }
        if (st == MK_OK) st = mk_jbuf_push_ch(b, ']', MK_MAX_MANIFEST_BYTES);
    }
    if (st == MK_OK && fp->has_rotation_sha256) {
        st = mk_jbuf_push_key(b, &first, "rotation_sha256");
        if (st == MK_OK) st = mk_jbuf_push_json_str(b, &fp->rotation_sha256);
    }
    if (st == MK_OK) st = mk_jbuf_push_ch(b, '}', MK_MAX_MANIFEST_BYTES);
    return st;
}

MK_API mk_status_t mk_manifest_canonical_signing_json(
    const mk_manifest_t *m, uint8_t **out_json, size_t *out_len) {
    mk_buf_t b;
    int first = 1;
    size_t i;
    mk_status_t st;

    if (out_json != NULL) {
        *out_json = NULL;
    }
    if (out_len != NULL) {
        *out_len = 0u;
    }
    if (m == NULL || out_json == NULL || out_len == NULL) {
        return MK_ERR_INVALID_ARG;
    }

    memset(&b, 0, sizeof(b));
    st = mk_jbuf_push_ch(&b, '{', MK_MAX_MANIFEST_BYTES);

    /* Exact canonical MemoryPageManifest field order (omitting manifest_hmac_hex). */
    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "memory_id");
    if (st == MK_OK) st = mk_jbuf_push_i64_dec(&b, m->memory_id);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "revision_id");
    if (st == MK_OK) st = mk_jbuf_push_i64_dec(&b, m->revision_id);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "parent_id");
    if (st == MK_OK) {
        st = m->has_parent_id ? mk_jbuf_push_i64_dec(&b, m->parent_id)
                              : mk_jbuf_push_lit(&b, "null", MK_MAX_MANIFEST_BYTES);
    }

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "lineage_id");
    if (st == MK_OK) st = mk_jbuf_push_i64_dec(&b, m->lineage_id);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "principal_scope");
    if (st == MK_OK) st = mk_jbuf_push_ch(&b, '[', MK_MAX_MANIFEST_BYTES);
    if (st == MK_OK) st = mk_jbuf_push_i64_dec(&b, m->principal_scope[0]);
    if (st == MK_OK) st = mk_jbuf_push_ch(&b, ',', MK_MAX_MANIFEST_BYTES);
    if (st == MK_OK) st = mk_jbuf_push_i64_dec(&b, m->principal_scope[1]);
    if (st == MK_OK) st = mk_jbuf_push_ch(&b, ']', MK_MAX_MANIFEST_BYTES);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "policy_generation");
    if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, m->policy_generation);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "transaction_generation");
    if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, m->transaction_generation);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "valid_from_ts");
    if (st == MK_OK) st = mk_jbuf_push_i64_dec(&b, m->valid_from_ts);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "valid_to_ts");
    if (st == MK_OK) st = mk_jbuf_push_i64_dec(&b, m->valid_to_ts);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "content_hash");
    if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->content_hash);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "source_byte_ranges");
    if (st == MK_OK) st = mk_jbuf_push_ch(&b, '[', MK_MAX_MANIFEST_BYTES);
    for (i = 0u; i < m->source_byte_ranges_len && st == MK_OK; ++i) {
        if (i > 0u) st = mk_jbuf_push_ch(&b, ',', MK_MAX_MANIFEST_BYTES);
        if (st == MK_OK) st = mk_jbuf_push_ch(&b, '[', MK_MAX_MANIFEST_BYTES);
        if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, m->source_byte_ranges[i].first);
        if (st == MK_OK) st = mk_jbuf_push_ch(&b, ',', MK_MAX_MANIFEST_BYTES);
        if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, m->source_byte_ranges[i].second);
        if (st == MK_OK) st = mk_jbuf_push_ch(&b, ']', MK_MAX_MANIFEST_BYTES);
    }
    if (st == MK_OK) st = mk_jbuf_push_ch(&b, ']', MK_MAX_MANIFEST_BYTES);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "tokenizer_fingerprint");
    if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->tokenizer_fingerprint);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "token_ids");
    if (st == MK_OK) st = mk_jbuf_push_ch(&b, '[', MK_MAX_MANIFEST_BYTES);
    for (i = 0u; i < m->token_ids_len && st == MK_OK; ++i) {
        if (i > 0u) st = mk_jbuf_push_ch(&b, ',', MK_MAX_MANIFEST_BYTES);
        if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, (uint64_t)m->token_ids[i]);
    }
    if (st == MK_OK) st = mk_jbuf_push_ch(&b, ']', MK_MAX_MANIFEST_BYTES);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "byte_token_map");
    if (st == MK_OK) st = mk_jbuf_push_ch(&b, '[', MK_MAX_MANIFEST_BYTES);
    for (i = 0u; i < m->byte_token_map_len && st == MK_OK; ++i) {
        if (i > 0u) st = mk_jbuf_push_ch(&b, ',', MK_MAX_MANIFEST_BYTES);
        if (st == MK_OK) st = mk_jbuf_push_ch(&b, '[', MK_MAX_MANIFEST_BYTES);
        if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, m->byte_token_map[i].first);
        if (st == MK_OK) st = mk_jbuf_push_ch(&b, ',', MK_MAX_MANIFEST_BYTES);
        if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, m->byte_token_map[i].second);
        if (st == MK_OK) st = mk_jbuf_push_ch(&b, ']', MK_MAX_MANIFEST_BYTES);
    }
    if (st == MK_OK) st = mk_jbuf_push_ch(&b, ']', MK_MAX_MANIFEST_BYTES);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "embedder_fingerprint");
    if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->embedder_fingerprint);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "representation_kind");
    if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->representation_kind);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "model_fingerprint");
    if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->model_fingerprint);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "adapter_fingerprint");
    if (st == MK_OK) {
        st = m->has_adapter_fingerprint ? mk_jbuf_push_json_str(&b, &m->adapter_fingerprint)
                                        : mk_jbuf_push_lit(&b, "null", MK_MAX_MANIFEST_BYTES);
    }

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "layer_set");
    if (st == MK_OK) st = mk_jbuf_push_ch(&b, '[', MK_MAX_MANIFEST_BYTES);
    for (i = 0u; i < m->layer_set_len && st == MK_OK; ++i) {
        if (i > 0u) st = mk_jbuf_push_ch(&b, ',', MK_MAX_MANIFEST_BYTES);
        if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, (uint64_t)m->layer_set[i]);
    }
    if (st == MK_OK) st = mk_jbuf_push_ch(&b, ']', MK_MAX_MANIFEST_BYTES);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "shape");
    if (st == MK_OK) st = mk_jbuf_push_ch(&b, '[', MK_MAX_MANIFEST_BYTES);
    for (i = 0u; i < m->shape_len && st == MK_OK; ++i) {
        if (i > 0u) st = mk_jbuf_push_ch(&b, ',', MK_MAX_MANIFEST_BYTES);
        if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, m->shape[i]);
    }
    if (st == MK_OK) st = mk_jbuf_push_ch(&b, ']', MK_MAX_MANIFEST_BYTES);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "dtype");
    if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->dtype);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "quantization");
    if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->quantization);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "position_contract");
    if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->position_contract);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "payload_reference");
    if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->payload_reference);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "checksum");
    if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->checksum);

    /* Optional fields (manifest_hmac_hex intentionally omitted from signing bytes). */
    if (st == MK_OK && m->has_manifest_schema) {
        st = mk_jbuf_push_key(&b, &first, "manifest_schema");
        if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, (uint64_t)m->manifest_schema);
    }
    if (st == MK_OK && m->ordered_revisions_len > 0u) {
        st = mk_jbuf_push_key(&b, &first, "ordered_revisions");
        if (st == MK_OK) st = mk_jbuf_push_ch(&b, '[', MK_MAX_MANIFEST_BYTES);
        for (i = 0u; i < m->ordered_revisions_len && st == MK_OK; ++i) {
            const mk_ordered_revision_t *r = &m->ordered_revisions[i];
            int rf = 1;
            if (i > 0u) st = mk_jbuf_push_ch(&b, ',', MK_MAX_MANIFEST_BYTES);
            if (st == MK_OK) st = mk_jbuf_push_ch(&b, '{', MK_MAX_MANIFEST_BYTES);
            if (st == MK_OK) st = mk_jbuf_push_key(&b, &rf, "memory_id");
            if (st == MK_OK) st = mk_jbuf_push_i64_dec(&b, r->memory_id);
            if (st == MK_OK) st = mk_jbuf_push_key(&b, &rf, "revision_id");
            if (st == MK_OK) st = mk_jbuf_push_i64_dec(&b, r->revision_id);
            if (st == MK_OK) st = mk_jbuf_push_key(&b, &rf, "lineage_id");
            if (st == MK_OK) st = mk_jbuf_push_i64_dec(&b, r->lineage_id);
            if (st == MK_OK) st = mk_jbuf_push_key(&b, &rf, "content_hash");
            if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &r->content_hash);
            if (st == MK_OK) st = mk_jbuf_push_key(&b, &rf, "valid_from_ts");
            if (st == MK_OK) st = mk_jbuf_push_i64_dec(&b, r->valid_from_ts);
            if (st == MK_OK) st = mk_jbuf_push_key(&b, &rf, "valid_to_ts");
            if (st == MK_OK) st = mk_jbuf_push_i64_dec(&b, r->valid_to_ts);
            if (st == MK_OK) st = mk_jbuf_push_key(&b, &rf, "repo_id");
            if (st == MK_OK) st = mk_jbuf_push_i64_dec(&b, r->repo_id);
            if (st == MK_OK) st = mk_jbuf_push_ch(&b, '}', MK_MAX_MANIFEST_BYTES);
        }
        if (st == MK_OK) st = mk_jbuf_push_ch(&b, ']', MK_MAX_MANIFEST_BYTES);
    }
    if (st == MK_OK && m->has_prefix_token_sha256) {
        st = mk_jbuf_push_key(&b, &first, "prefix_token_sha256");
        if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->prefix_token_sha256);
    }
    if (st == MK_OK && m->has_n_pos) {
        st = mk_jbuf_push_key(&b, &first, "n_pos");
        if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, (uint64_t)m->n_pos);
    }
    if (st == MK_OK && m->has_tmax) {
        st = mk_jbuf_push_key(&b, &first, "tmax");
        if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, (uint64_t)m->tmax);
    }
    if (st == MK_OK && m->has_enable_thinking) {
        st = mk_jbuf_push_key(&b, &first, "enable_thinking");
        if (st == MK_OK) st = mk_jbuf_push_lit(&b, m->enable_thinking ? "true" : "false", MK_MAX_MANIFEST_BYTES);
    }
    if (st == MK_OK && m->has_separator) {
        st = mk_jbuf_push_key(&b, &first, "separator");
        if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->separator);
    }
    if (st == MK_OK && m->has_family) {
        st = mk_jbuf_push_key(&b, &first, "family");
        if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->family);
    }
    if (st == MK_OK && m->has_question_sha256) {
        st = mk_jbuf_push_key(&b, &first, "question_sha256");
        if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->question_sha256);
    }
    if (st == MK_OK && m->has_system_prompt_sha256) {
        st = mk_jbuf_push_key(&b, &first, "system_prompt_sha256");
        if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->system_prompt_sha256);
    }
    if (st == MK_OK && m->chunk_spans_len > 0u) {
        st = mk_jbuf_push_key(&b, &first, "chunk_spans");
        if (st == MK_OK) st = mk_jbuf_push_ch(&b, '[', MK_MAX_MANIFEST_BYTES);
        for (i = 0u; i < m->chunk_spans_len && st == MK_OK; ++i) {
            const mk_chunk_span_t *cs = &m->chunk_spans[i];
            int cf = 1;
            if (i > 0u) st = mk_jbuf_push_ch(&b, ',', MK_MAX_MANIFEST_BYTES);
            if (st == MK_OK) st = mk_jbuf_push_ch(&b, '{', MK_MAX_MANIFEST_BYTES);
            if (st == MK_OK) st = mk_jbuf_push_key(&b, &cf, "id");
            if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &cs->id);
            if (st == MK_OK) st = mk_jbuf_push_key(&b, &cf, "start");
            if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, (uint64_t)cs->start);
            if (st == MK_OK) st = mk_jbuf_push_key(&b, &cf, "end");
            if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, (uint64_t)cs->end);
            if (st == MK_OK) st = mk_jbuf_push_ch(&b, '}', MK_MAX_MANIFEST_BYTES);
        }
        if (st == MK_OK) st = mk_jbuf_push_ch(&b, ']', MK_MAX_MANIFEST_BYTES);
    }
    if (st == MK_OK && m->has_rank0_chunk_id) {
        st = mk_jbuf_push_key(&b, &first, "rank0_chunk_id");
        if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->rank0_chunk_id);
    }
    if (st == MK_OK && m->chunk_layout_unknown != 0u) {
        st = mk_jbuf_push_key(&b, &first, "chunk_layout_unknown");
        if (st == MK_OK) st = mk_jbuf_push_lit(&b, "true", MK_MAX_MANIFEST_BYTES);
    }
    if (st == MK_OK && m->constituent_memory_ids_len > 0u) {
        st = mk_jbuf_push_key(&b, &first, "constituent_memory_ids");
        if (st == MK_OK) st = mk_jbuf_push_ch(&b, '[', MK_MAX_MANIFEST_BYTES);
        for (i = 0u; i < m->constituent_memory_ids_len && st == MK_OK; ++i) {
            if (i > 0u) st = mk_jbuf_push_ch(&b, ',', MK_MAX_MANIFEST_BYTES);
            if (st == MK_OK) st = mk_jbuf_push_i64_dec(&b, m->constituent_memory_ids[i]);
        }
        if (st == MK_OK) st = mk_jbuf_push_ch(&b, ']', MK_MAX_MANIFEST_BYTES);
    }
    if (st == MK_OK && m->has_captured_token_origin) {
        st = mk_jbuf_push_key(&b, &first, "captured_token_origin");
        if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, (uint64_t)m->captured_token_origin);
    }
    if (st == MK_OK && m->has_base_fingerprint) {
        st = mk_jbuf_push_key(&b, &first, "base_fingerprint");
        if (st == MK_OK) st = mk_jbuf_push_base_fingerprint(&b, &m->base_fingerprint);
    }
    if (st == MK_OK) st = mk_jbuf_push_ch(&b, '}', MK_MAX_MANIFEST_BYTES);
    if (st != MK_OK) {
        free(b.data);
        return st;
    }
    *out_json = b.data;
    *out_len = b.len;
    return MK_OK;
}

MK_API mk_status_t mk_verify_manifest_json_hmac(
    const uint8_t *manifest_json, size_t manifest_len,
    const uint8_t *key, size_t key_len) {
    mk_manifest_t m;
    uint8_t *canon = NULL;
    size_t canon_len = 0u;
    uint8_t tag_bytes[MK_SHA256_BYTES];
    uint8_t actual_mac[MK_SHA256_BYTES];
    mk_status_t st;

    if (manifest_json == NULL || manifest_len == 0u || key == NULL || key_len == 0u) {
        return MK_ERR_INVALID_ARG;
    }
    st = mk_manifest_parse(manifest_json, manifest_len, &m);
    if (st != MK_OK) {
        return st;
    }
    if (!m.has_manifest_hmac_hex || !mk_str_decode_hex32(&m.manifest_hmac_hex, tag_bytes)) {
        mk_manifest_free(&m);
        return MK_ERR_HMAC_MISMATCH;
    }
    st = mk_manifest_canonical_signing_json(&m, &canon, &canon_len);
    mk_manifest_free(&m);
    if (st != MK_OK) {
        mk_secure_zero(tag_bytes, sizeof(tag_bytes));
        return st;
    }
    st = mk_hmac_sha256(key, key_len, canon, canon_len, actual_mac);
    free(canon);
    if (st == MK_OK) {
        st = mk_ct_eq(actual_mac, tag_bytes, MK_SHA256_BYTES) ? MK_OK : MK_ERR_HMAC_MISMATCH;
    }
    mk_secure_zero(actual_mac, sizeof(actual_mac));
    mk_secure_zero(tag_bytes, sizeof(tag_bytes));
    return st;
}

MK_API mk_status_t mk_verify_manifest_bundle(
    const uint8_t *page_bytes, size_t page_len,
    const uint8_t *manifest_json, size_t manifest_len,
    const uint8_t *raw_bytes, size_t raw_len,
    int has_raw_sidecar,
    const mk_bundle_policy_t *policy,
    mk_manifest_t *out_manifest) {
    mk_manifest_t m;
    mk_hybrid_envelope_t hyb_env;
    int have_hyb_env = 0;
    int need_manifest;
    int require_binding;
    mk_status_t st;

    if (out_manifest != NULL) {
        memset(out_manifest, 0, sizeof(*out_manifest));
    }
    if (page_bytes == NULL || policy == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (has_raw_sidecar && raw_bytes == NULL && raw_len > 0u) {
        return MK_ERR_INVALID_ARG;
    }
    if (policy->max_page_bytes > MK_HARD_MAX_PAGE_BYTES) {
        return MK_ERR_SIZE_LIMIT;
    }

    if (policy->check_crc32) {
        if (mk_crc32(page_bytes, page_len) != policy->expected_crc32) {
            return MK_ERR_CRC_MISMATCH;
        }
    }
    if (policy->expected_page_sha256 != NULL) {
        uint8_t exp_d[MK_SHA256_BYTES], act_d[MK_SHA256_BYTES];
        if (!mk_cstr_decode_hex32_trimmed(policy->expected_page_sha256, exp_d)) {
            return MK_ERR_DIGEST_MISMATCH;
        }
        mk_sha256(page_bytes, page_len, act_d);
        if (!mk_ct_eq(act_d, exp_d, MK_SHA256_BYTES)) {
            return MK_ERR_DIGEST_MISMATCH;
        }
    }

    /* Binary hybrid envelope verification when policy->is_hybrid_page != 0 (spec/SECURITY.md §2). */
    if (policy->is_hybrid_page) {
        uint8_t exp_d[MK_FINGERPRINT_BYTES];
        st = mk_hybrid_envelope_decode_bounded(
            page_bytes, page_len, policy->max_page_bytes, &hyb_env);
        if (st != MK_OK) {
            return st;
        }
        have_hyb_env = 1;
        if (policy->expected_model_fingerprint != NULL) {
            if (!mk_cstr_decode_hex32_trimmed(policy->expected_model_fingerprint, exp_d) ||
                !mk_ct_eq(hyb_env.model_fingerprint, exp_d, MK_FINGERPRINT_BYTES)) {
                return MK_ERR_SECURITY;
            }
        }
        if (policy->expected_tokenizer_fingerprint != NULL) {
            if (!mk_cstr_decode_hex32_trimmed(policy->expected_tokenizer_fingerprint, exp_d) ||
                !mk_ct_eq(hyb_env.tokenizer_fingerprint, exp_d, MK_FINGERPRINT_BYTES)) {
                return MK_ERR_SECURITY;
            }
        }
        if (policy->expected_adapter_fingerprint != NULL) {
            if (!mk_cstr_decode_hex32_trimmed(policy->expected_adapter_fingerprint, exp_d) ||
                !mk_ct_eq(hyb_env.adapter_fingerprint, exp_d, MK_FINGERPRINT_BYTES)) {
                return MK_ERR_SECURITY;
            }
        }
        if (policy->expected_prefix_token_sha256 != NULL) {
            if (!mk_cstr_decode_hex32_trimmed(policy->expected_prefix_token_sha256, exp_d) ||
                !mk_ct_eq(hyb_env.prefix_token_sha256, exp_d, MK_FINGERPRINT_BYTES)) {
                return MK_ERR_SECURITY;
            }
        }
    }

    need_manifest = (policy->require_manifest != 0) ||
                    (policy->hmac_key != NULL) ||
                    (policy->require_checksum != 0) ||
                    (policy->require_system_prompt_sha256 != 0) ||
                    (policy->expected_system_prompt_sha256 != NULL) ||
                    (policy->require_base_fingerprint != 0) ||
                    (policy->expected_vo_basis_sha256 != NULL) ||
                    (policy->check_is_oscar_rv_folded != 0) ||
                    (!have_hyb_env && policy->expected_model_fingerprint != NULL) ||
                    (!have_hyb_env && policy->expected_tokenizer_fingerprint != NULL) ||
                    (!have_hyb_env && policy->expected_adapter_fingerprint != NULL) ||
                    (!have_hyb_env && policy->expected_prefix_token_sha256 != NULL) ||
                    (policy->check_principal_scope != 0) ||
                    (policy->check_min_policy_generation != 0) ||
                    (policy->check_min_transaction_generation != 0) ||
                    (policy->check_valid_ts != 0);

    if (manifest_json == NULL || manifest_len == 0u) {
        return need_manifest ? MK_ERR_SECURITY : MK_OK;
    }

    st = mk_manifest_parse(manifest_json, manifest_len, &m);
    if (st != MK_OK) {
        return st;
    }

    if (m.has_enable_thinking && m.enable_thinking != 0u) {
        mk_manifest_free(&m);
        return MK_ERR_SECURITY;
    }
    if (policy->is_hybrid_page && m.has_captured_token_origin && m.captured_token_origin != 0u) {
        mk_manifest_free(&m);
        return MK_ERR_SECURITY;
    }

    if (policy->hmac_key != NULL) {
        uint8_t *canon = NULL;
        size_t canon_len = 0u;
        uint8_t tag_d[MK_SHA256_BYTES], act_mac[MK_SHA256_BYTES];
        if (policy->hmac_key_len == 0u) {
            mk_manifest_free(&m);
            return MK_ERR_INVALID_ARG;
        }
        if (!m.has_manifest_hmac_hex || !mk_str_decode_hex32(&m.manifest_hmac_hex, tag_d)) {
            mk_manifest_free(&m);
            return MK_ERR_HMAC_MISMATCH;
        }
        st = mk_manifest_canonical_signing_json(&m, &canon, &canon_len);
        if (st != MK_OK) {
            mk_secure_zero(tag_d, sizeof(tag_d));
            mk_manifest_free(&m);
            return st;
        }
        st = mk_hmac_sha256(policy->hmac_key, policy->hmac_key_len, canon, canon_len, act_mac);
        free(canon);
        if (st != MK_OK || !mk_ct_eq(act_mac, tag_d, MK_SHA256_BYTES)) {
            mk_secure_zero(tag_d, sizeof(tag_d));
            mk_secure_zero(act_mac, sizeof(act_mac));
            mk_manifest_free(&m);
            return (st != MK_OK) ? st : MK_ERR_HMAC_MISMATCH;
        }
        mk_secure_zero(tag_d, sizeof(tag_d));
        mk_secure_zero(act_mac, sizeof(act_mac));
    }

    require_binding = (policy->require_checksum != 0) || (policy->hmac_key != NULL);
    if (require_binding) {
        uint8_t exp_ch[MK_SHA256_BYTES], exp_cs[MK_SHA256_BYTES];
        uint8_t act_raw[MK_SHA256_BYTES], act_comb[MK_SHA256_BYTES];
        if (!mk_str_decode_hex32(&m.content_hash, exp_ch) ||
            !mk_str_decode_hex32(&m.checksum, exp_cs)) {
            mk_manifest_free(&m);
            return MK_ERR_SECURITY;
        }
        if (!has_raw_sidecar) {
            mk_manifest_free(&m);
            return MK_ERR_SECURITY;
        }
        mk_sha256(raw_bytes, raw_len, act_raw);
        if (!mk_ct_eq(act_raw, exp_ch, MK_SHA256_BYTES)) {
            mk_manifest_free(&m);
            return MK_ERR_DIGEST_MISMATCH;
        }
        st = mk_combined_page_checksum(raw_bytes, raw_len, page_bytes, page_len, act_comb);
        if (st != MK_OK || !mk_ct_eq(act_comb, exp_cs, MK_SHA256_BYTES)) {
            mk_manifest_free(&m);
            return (st != MK_OK) ? st : MK_ERR_DIGEST_MISMATCH;
        }
    } else if (m.content_hash.len > 0u || m.checksum.len > 0u) {
        uint8_t exp_d[MK_SHA256_BYTES], act_d[MK_SHA256_BYTES];
        if (!has_raw_sidecar) {
            mk_manifest_free(&m);
            return MK_ERR_SECURITY;
        }
        if (m.content_hash.len > 0u) {
            if (!mk_str_decode_hex32(&m.content_hash, exp_d)) {
                mk_manifest_free(&m);
                return MK_ERR_DIGEST_MISMATCH;
            }
            mk_sha256(raw_bytes, raw_len, act_d);
            if (!mk_ct_eq(act_d, exp_d, MK_SHA256_BYTES)) {
                mk_manifest_free(&m);
                return MK_ERR_DIGEST_MISMATCH;
            }
        }
        if (m.checksum.len > 0u) {
            if (!mk_str_decode_hex32(&m.checksum, exp_d)) {
                mk_manifest_free(&m);
                return MK_ERR_DIGEST_MISMATCH;
            }
            st = mk_combined_page_checksum(raw_bytes, raw_len, page_bytes, page_len, act_d);
            if (st != MK_OK || !mk_ct_eq(act_d, exp_d, MK_SHA256_BYTES)) {
                mk_manifest_free(&m);
                return (st != MK_OK) ? st : MK_ERR_DIGEST_MISMATCH;
            }
        }
    }

    /* Authenticated manifest system_prompt_sha256 provenance */
    if (policy->require_system_prompt_sha256 || policy->expected_system_prompt_sha256 != NULL) {
        uint8_t tmp_d[MK_SHA256_BYTES];
        if (!m.has_system_prompt_sha256 || !mk_str_decode_hex32(&m.system_prompt_sha256, tmp_d)) {
            mk_manifest_free(&m);
            return MK_ERR_SECURITY;
        }
        if (policy->expected_system_prompt_sha256 != NULL &&
            !mk_str_ct_eq_cstr_hex32(&m.system_prompt_sha256, policy->expected_system_prompt_sha256)) {
            mk_manifest_free(&m);
            return MK_ERR_SECURITY;
        }
    }

    /* Authenticated manifest base_fingerprint provenance (vo_basis_sha256 + fold state) */
    if (policy->require_base_fingerprint || policy->expected_vo_basis_sha256 != NULL) {
        uint8_t tmp_d[MK_SHA256_BYTES];
        if (!m.has_base_fingerprint || !m.base_fingerprint.has_vo_basis_sha256 ||
            !mk_str_decode_hex32(&m.base_fingerprint.vo_basis_sha256, tmp_d)) {
            mk_manifest_free(&m);
            return MK_ERR_SECURITY;
        }
        if (policy->expected_vo_basis_sha256 != NULL &&
            !mk_str_ct_eq_cstr_hex32(&m.base_fingerprint.vo_basis_sha256, policy->expected_vo_basis_sha256)) {
            mk_manifest_free(&m);
            return MK_ERR_SECURITY;
        }
    }
    if (policy->check_is_oscar_rv_folded) {
        if (!m.has_base_fingerprint || !m.base_fingerprint.has_is_oscar_rv_folded ||
            (m.base_fingerprint.is_oscar_rv_folded != 0u) != (policy->expected_is_oscar_rv_folded != 0)) {
            mk_manifest_free(&m);
            return MK_ERR_SECURITY;
        }
    }

    /* Cross-check manifest fields against binary hybrid envelope when policy->is_hybrid_page != 0 */
    if (have_hyb_env) {
        uint8_t m_d[MK_FINGERPRINT_BYTES];
        if (m.has_n_pos && m.n_pos != hyb_env.n_pos) {
            mk_manifest_free(&m);
            return MK_ERR_SECURITY;
        }
        if (m.has_tmax && m.tmax != hyb_env.tmax) {
            mk_manifest_free(&m);
            return MK_ERR_SECURITY;
        }
        if (m.has_family) {
            const char *exp_fam = (memcmp(hyb_env.magic, "MHSP", 4u) == 0) ? "qwen4" : "cascade";
            if (!mk_str_ct_eq_cstr(&m.family, exp_fam)) {
                mk_manifest_free(&m);
                return MK_ERR_SECURITY;
            }
        }
        if (m.model_fingerprint.len > 0u) {
            if (!mk_str_decode_hex32(&m.model_fingerprint, m_d) ||
                !mk_ct_eq(hyb_env.model_fingerprint, m_d, MK_FINGERPRINT_BYTES)) {
                mk_manifest_free(&m);
                return MK_ERR_SECURITY;
            }
        }
        if (m.tokenizer_fingerprint.len > 0u) {
            if (!mk_str_decode_hex32(&m.tokenizer_fingerprint, m_d) ||
                !mk_ct_eq(hyb_env.tokenizer_fingerprint, m_d, MK_FINGERPRINT_BYTES)) {
                mk_manifest_free(&m);
                return MK_ERR_SECURITY;
            }
        }
        if (m.has_adapter_fingerprint && m.adapter_fingerprint.len > 0u) {
            if (!mk_str_decode_hex32(&m.adapter_fingerprint, m_d) ||
                !mk_ct_eq(hyb_env.adapter_fingerprint, m_d, MK_FINGERPRINT_BYTES)) {
                mk_manifest_free(&m);
                return MK_ERR_SECURITY;
            }
        }
        if (m.has_prefix_token_sha256) {
            if (!mk_str_decode_hex32(&m.prefix_token_sha256, m_d) ||
                !mk_ct_eq(hyb_env.prefix_token_sha256, m_d, MK_FINGERPRINT_BYTES)) {
                mk_manifest_free(&m);
                return MK_ERR_SECURITY;
            }
        }
    }

    /* Model / tokenizer / adapter / prefix identities */
    if (policy->expected_model_fingerprint != NULL &&
        !mk_str_ct_eq_cstr(&m.model_fingerprint, policy->expected_model_fingerprint)) {
        mk_manifest_free(&m);
        return MK_ERR_SECURITY;
    }
    if (policy->expected_tokenizer_fingerprint != NULL &&
        !mk_str_ct_eq_cstr(&m.tokenizer_fingerprint, policy->expected_tokenizer_fingerprint)) {
        mk_manifest_free(&m);
        return MK_ERR_SECURITY;
    }
    if (policy->expected_adapter_fingerprint != NULL) {
        if (!m.has_adapter_fingerprint ||
            !mk_str_ct_eq_cstr(&m.adapter_fingerprint, policy->expected_adapter_fingerprint)) {
            mk_manifest_free(&m);
            return MK_ERR_SECURITY;
        }
    }
    if (policy->expected_prefix_token_sha256 != NULL) {
        if (!m.has_prefix_token_sha256 ||
            !mk_str_ct_eq_cstr_hex32(&m.prefix_token_sha256, policy->expected_prefix_token_sha256)) {
            mk_manifest_free(&m);
            return MK_ERR_SECURITY;
        }
    }

    /* Tenant authorization & validity window */
    if (policy->check_principal_scope) {
        if (m.principal_scope[0] != policy->expected_principal_scope[0] ||
            m.principal_scope[1] != policy->expected_principal_scope[1]) {
            mk_manifest_free(&m);
            return MK_ERR_SECURITY;
        }
    }
    if (policy->check_min_policy_generation && m.policy_generation < policy->min_policy_generation) {
        mk_manifest_free(&m);
        return MK_ERR_SECURITY;
    }
    if (policy->check_min_transaction_generation &&
        m.transaction_generation < policy->min_transaction_generation) {
        mk_manifest_free(&m);
        return MK_ERR_SECURITY;
    }
    if (policy->check_valid_ts) {
        if (policy->current_unix_ts < m.valid_from_ts ||
            (m.valid_to_ts > 0 && policy->current_unix_ts > m.valid_to_ts)) {
            mk_manifest_free(&m);
            return MK_ERR_SECURITY;
        }
    }

    if (out_manifest != NULL) {
        *out_manifest = m;
    } else {
        mk_manifest_free(&m);
    }
    return MK_OK;
}

static void mk_sha256_update_trimmed_lower(mk_sha256_ctx_t *ctx, const char *s) {
    size_t start = 0u, end, k;
    if (s == NULL) {
        return;
    }
    end = strlen(s);
    while (start < end && mk_json_is_ws((uint8_t)s[start])) {
        ++start;
    }
    while (end > start && mk_json_is_ws((uint8_t)s[end - 1u])) {
        --end;
    }
    for (k = start; k < end; ++k) {
        uint8_t c = (uint8_t)s[k];
        if (c >= 'A' && c <= 'Z') {
            c = (uint8_t)(c + ('a' - 'A'));
        }
        mk_sha256_update(ctx, &c, 1u);
    }
}

MK_API mk_status_t mk_derive_cache_salt(
    const char *tenant_id,
    uint32_t pos_offset,
    const char *system_prompt_sha256,
    const char *base_fingerprint_hex,
    const char *const *page_sha256s,
    size_t n_pages,
    char out_salt[MK_CACHE_SALT_BUF_LEN]) {
    mk_sha256_ctx_t ctx;
    uint8_t nul = 0u;
    uint8_t le_pos[4];
    uint8_t dig[MK_SHA256_BYTES];
    size_t i;

    if (out_salt != NULL) {
        out_salt[0] = '\0';
    }
    if (tenant_id == NULL || out_salt == NULL || (n_pages > 0u && page_sha256s == NULL)) {
        return MK_ERR_INVALID_ARG;
    }
    for (i = 0u; i < n_pages; ++i) {
        if (page_sha256s[i] == NULL) {
            return MK_ERR_INVALID_ARG;
        }
    }

    mk_write_u32_le(le_pos, pos_offset);
    mk_sha256_init(&ctx);
    mk_sha256_update(&ctx, (const uint8_t *)"mongrelkv:salt_v1:", 18u);
    mk_sha256_update(&ctx, (const uint8_t *)tenant_id, strlen(tenant_id));
    mk_sha256_update(&ctx, &nul, 1u);
    mk_sha256_update(&ctx, le_pos, 4u);
    mk_sha256_update(&ctx, &nul, 1u);
    mk_sha256_update_trimmed_lower(&ctx, system_prompt_sha256);
    mk_sha256_update(&ctx, &nul, 1u);
    mk_sha256_update_trimmed_lower(&ctx, base_fingerprint_hex);
    for (i = 0u; i < n_pages; ++i) {
        mk_sha256_update(&ctx, &nul, 1u);
        mk_sha256_update_trimmed_lower(&ctx, page_sha256s[i]);
    }
    mk_sha256_final(&ctx, dig);

    memcpy(out_salt, MK_MONGRELKV_SALT_PREFIX, 10u);
    mk_hex_encode(dig, MK_SHA256_BYTES, out_salt + 10u);
    return MK_OK;
}

MK_API mk_status_t mk_escape_standard_cache_salt(
    const char *raw_salt,
    char *out_buf, size_t out_cap, size_t *out_len) {
    size_t raw_len, need;
    int needs_escape;
    if (out_len != NULL) {
        *out_len = 0u;
    }
    if (out_buf != NULL && out_cap > 0u) {
        out_buf[0] = '\0';
    }
    if (raw_salt == NULL || out_buf == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    raw_len = strlen(raw_salt);
    needs_escape = (raw_len >= 10u && memcmp(raw_salt, MK_MONGRELKV_SALT_PREFIX, 10u) == 0) ? 1 : 0;
    need = raw_len + (needs_escape ? 9u : 0u);
    if (out_cap <= need) {
        return MK_ERR_BUFFER_TOO_SMALL;
    }
    if (needs_escape) {
        memcpy(out_buf, MK_STANDARD_SALT_ESCAPE_PREFIX, 9u);
        memcpy(out_buf + 9u, raw_salt, raw_len + 1u);
    } else {
        memcpy(out_buf, raw_salt, raw_len + 1u);
    }
    if (out_len != NULL) {
        *out_len = need;
    }
    return MK_OK;
}

MK_API mk_status_t mk_combined_page_checksum(
    const uint8_t *raw, size_t raw_len,
    const uint8_t *page, size_t page_len,
    uint8_t out_digest[MK_SHA256_BYTES]) {
    mk_sha256_ctx_t ctx;
    uint8_t sep;
    if (out_digest == NULL ||
        (raw == NULL && raw_len > 0u) ||
        (page == NULL && page_len > 0u)) {
        return MK_ERR_INVALID_ARG;
    }
    sep = (page != NULL) ? 0x01u : 0x00u;
    mk_sha256_init(&ctx);
    if (raw != NULL && raw_len > 0u) {
        mk_sha256_update(&ctx, raw, raw_len);
    }
    mk_sha256_update(&ctx, &sep, 1u);
    if (page != NULL && page_len > 0u) {
        mk_sha256_update(&ctx, page, page_len);
    }
    mk_sha256_final(&ctx, out_digest);
    return MK_OK;
}

MK_API mk_status_t mk_verify_page_security(
    const uint8_t *page_bytes, size_t page_len,
    const mk_security_expectations_t *exp) {
    if (page_bytes == NULL || exp == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (exp->check_crc32) {
        uint32_t actual_crc = mk_crc32(page_bytes, page_len);
        if (actual_crc != exp->expected_crc32) {
            return MK_ERR_CRC_MISMATCH;
        }
    }
    if (exp->expected_sha256_hex != NULL) {
        uint8_t expected[MK_SHA256_BYTES];
        uint8_t actual[MK_SHA256_BYTES];
        if (mk_hex_decode_32(exp->expected_sha256_hex, expected) != MK_OK) {
            return MK_ERR_DIGEST_MISMATCH;
        }
        mk_sha256(page_bytes, page_len, actual);
        if (!mk_ct_eq(actual, expected, MK_SHA256_BYTES)) {
            return MK_ERR_DIGEST_MISMATCH;
        }
    }
    if (exp->expected_system_prompt_sha256 != NULL) {
        if (exp->observed_system_prompt_sha256 == NULL ||
            !mk_ct_eq_hex32(exp->expected_system_prompt_sha256,
                           exp->observed_system_prompt_sha256)) {
            return MK_ERR_SECURITY;
        }
    }
    if (exp->expected_base_fingerprint_hex != NULL) {
        if (exp->observed_base_fingerprint_hex == NULL ||
            !mk_ct_eq_hex32(exp->expected_base_fingerprint_hex,
                           exp->observed_base_fingerprint_hex)) {
            return MK_ERR_SECURITY;
        }
    }
    return MK_OK;
}

/* ----------------------------------------------------------------------------
 * IEEE-754 FP16 / BF16 <-> FP32 & Round-Ties-Even
 * -------------------------------------------------------------------------- */

static float mk_round_ties_even_f32(float x) {
    float f, diff, half_f;
    if (fabsf(x) >= 8388608.0f) {
        return x;
    }
    f = floorf(x);
    diff = x - f;
    if (diff > 0.5f) {
        return f + 1.0f;
    }
    if (diff < 0.5f) {
        return f;
    }
    half_f = f * 0.5f;
    if (floorf(half_f) == half_f) {
        return f;
    }
    return f + 1.0f;
}

MK_API float mk_bf16_to_f32(uint16_t bits) {
    uint32_t u = ((uint32_t)bits) << 16u;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

MK_API mk_status_t mk_bf16_to_f32_finite(uint16_t bits, float *out) {
    if (out == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if ((bits & 0x7F80u) == 0x7F80u) {
        return MK_ERR_NON_FINITE;
    }
    *out = mk_bf16_to_f32(bits);
    return MK_OK;
}

MK_API mk_status_t mk_f32_to_bf16_finite(float val, uint16_t *out) {
    uint32_t u = 0u;
    uint32_t rounding_bias;
    uint16_t bits;
    if (out == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (!isfinite(val)) {
        return MK_ERR_NON_FINITE;
    }
    memcpy(&u, &val, sizeof(u));
    rounding_bias = 0x7FFFu + ((u >> 16u) & 1u);
    bits = (uint16_t)((u + rounding_bias) >> 16u);
    if ((bits & 0x7F80u) == 0x7F80u) {
        return MK_ERR_NON_FINITE;
    }
    *out = bits;
    return MK_OK;
}

MK_API float mk_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h >> 15u)) << 31u;
    uint32_t exp  = ((uint32_t)(h >> 10u)) & 0x1Fu;
    uint32_t frac = ((uint32_t)h) & 0x03FFu;
    uint32_t bits;
    float f = 0.0f;

    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            uint32_t e = 0u;
            uint32_t fl = frac;
            while ((fl & 0x0400u) == 0u) {
                fl <<= 1u;
                e += 1u;
            }
            fl &= 0x03FFu;
            bits = sign | ((127u - 15u + 1u - e) << 23u) | (fl << 13u);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (frac << 13u);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23u) | (frac << 13u);
    }
    memcpy(&f, &bits, sizeof(f));
    return f;
}

MK_API mk_status_t mk_f16_to_f32_finite(uint16_t bits, float *out) {
    float v;
    if (out == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if ((bits & 0x7C00u) == 0x7C00u) {
        return MK_ERR_NON_FINITE;
    }
    v = mk_f16_to_f32(bits);
    if (!isfinite(v)) {
        return MK_ERR_NON_FINITE;
    }
    *out = v;
    return MK_OK;
}

MK_API mk_status_t mk_f32_to_f16_finite(float val, uint16_t *out) {
    uint32_t bits = 0u;
    uint16_t sign;
    int32_t exp;
    uint32_t frac;
    int32_t unb;
    uint16_t h_exp;
    uint16_t h_frac;
    uint32_t rem;

    if (out == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (!isfinite(val)) {
        return MK_ERR_NON_FINITE;
    }
    memcpy(&bits, &val, sizeof(bits));
    sign = (uint16_t)(((bits >> 31u) & 1u) << 15u);
    exp  = (int32_t)((bits >> 23u) & 0xFFu);
    frac = bits & 0x007FFFFFu;

    unb = exp - 127 + 15;
    if (unb >= 0x1F) {
        return MK_ERR_NON_FINITE;
    }
    if (unb <= 0) {
        uint32_t mant;
        unsigned int shift;
        uint32_t half_lsb;
        uint32_t rem_mask;
        uint32_t out_mant;
        if (unb < -10) {
            *out = sign;
            return MK_OK;
        }
        mant = frac | 0x00800000u;
        shift = (unsigned int)(14 - unb);
        half_lsb = 1u << (shift - 1u);
        rem_mask = (1u << shift) - 1u;
        out_mant = mant >> shift;
        rem = mant & rem_mask;
        if (rem > half_lsb || (rem == half_lsb && (out_mant & 1u) == 1u)) {
            out_mant += 1u;
        }
        *out = (uint16_t)(sign | (uint16_t)out_mant);
        return MK_OK;
    }
    h_exp = (uint16_t)unb;
    h_frac = (uint16_t)(frac >> 13u);
    rem = frac & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_frac & 1u) == 1u)) {
        h_frac = (uint16_t)(h_frac + 1u);
        if (h_frac == 0x0400u) {
            h_frac = 0u;
            h_exp = (uint16_t)(h_exp + 1u);
            if (h_exp >= 0x1Fu) {
                return MK_ERR_NON_FINITE;
            }
        }
    }
    *out = (uint16_t)(sign | (uint16_t)(h_exp << 10u) | h_frac);
    return MK_OK;
}

/* ----------------------------------------------------------------------------
 * MKKV v1 / v2 Codec
 * -------------------------------------------------------------------------- */

static const uint16_t MK_SCOPE_LAYERS_FULL_0_23[24] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
    12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23
};
static const uint16_t MK_SCOPE_LAYERS_TOP_17_23[7]     = { 17, 18, 19, 20, 21, 22, 23 };
static const uint16_t MK_SCOPE_LAYERS_DONOR_22_23[2]   = { 22, 23 };
static const uint16_t MK_SCOPE_LAYERS_DONOR_23_ONLY[1] = { 23 };
static const uint16_t MK_SCOPE_LAYERS_FA_5_11_17_23[4] = { 5, 11, 17, 23 };
static const uint16_t MK_SCOPE_LAYERS_FA_PLUS_22[5]    = { 5, 11, 17, 22, 23 };
static const uint16_t MK_SCOPE_LAYERS_FA_PLUS_TOP17[9] = { 5, 11, 17, 18, 19, 20, 21, 22, 23 };
static const uint16_t MK_SCOPE_LAYERS_TOP_11_23[13]    = {
    11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23
};

MK_API int mk_mkkv_is_global_layer(uint16_t layer_id) {
    return (layer_id == 5u || layer_id == 11u || layer_id == 17u || layer_id == 23u ||
            layer_id == 29u || layer_id == 35u || layer_id == 41u) ? 1 : 0;
}

MK_API mk_status_t mk_mkkv_scope_layers(
    mk_mkkv_scope_t scope, const uint16_t **out_layers, size_t *out_count) {
    if (out_layers != NULL) {
        *out_layers = NULL;
    }
    if (out_count != NULL) {
        *out_count = 0u;
    }
    if (out_layers == NULL || out_count == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    switch (scope) {
        case MK_SCOPE_FULL_0_23:
            *out_layers = MK_SCOPE_LAYERS_FULL_0_23;
            *out_count = 24u;
            return MK_OK;
        case MK_SCOPE_TOP_17_23:
            *out_layers = MK_SCOPE_LAYERS_TOP_17_23;
            *out_count = 7u;
            return MK_OK;
        case MK_SCOPE_DONOR_22_23:
            *out_layers = MK_SCOPE_LAYERS_DONOR_22_23;
            *out_count = 2u;
            return MK_OK;
        case MK_SCOPE_DONOR_23_ONLY:
            *out_layers = MK_SCOPE_LAYERS_DONOR_23_ONLY;
            *out_count = 1u;
            return MK_OK;
        case MK_SCOPE_FA_5_11_17_23:
            *out_layers = MK_SCOPE_LAYERS_FA_5_11_17_23;
            *out_count = 4u;
            return MK_OK;
        case MK_SCOPE_FA_PLUS_22:
            *out_layers = MK_SCOPE_LAYERS_FA_PLUS_22;
            *out_count = 5u;
            return MK_OK;
        case MK_SCOPE_FA_PLUS_TOP17:
            *out_layers = MK_SCOPE_LAYERS_FA_PLUS_TOP17;
            *out_count = 9u;
            return MK_OK;
        case MK_SCOPE_TOP_11_23:
            *out_layers = MK_SCOPE_LAYERS_TOP_11_23;
            *out_count = 13u;
            return MK_OK;
        case MK_SCOPE_GENERIC_GLOBAL:
            /* Dynamic 1..=64 strictly ascending global layers carried in page descriptors. */
            *out_layers = NULL;
            *out_count = 0u;
            return MK_OK;
    }
    return MK_ERR_BAD_HEADER;
}

static uint16_t mk_mkkv_quant_group_size(mk_mkkv_quant_t q) {
    return (q == MK_MKKV_QUANT_BF16) ? 0u : MK_MKKV_GROUP_SIZE;
}

static mk_status_t mk_mkkv_quant_from_v1_u8(uint8_t v, mk_mkkv_quant_t *out) {
    if (v == 0u) { *out = MK_MKKV_QUANT_BF16; return MK_OK; }
    if (v == 1u) { *out = MK_MKKV_QUANT_INT8_G32; return MK_OK; }
    if (v == 2u) { *out = MK_MKKV_QUANT_INT4_G32; return MK_OK; }
    return MK_ERR_BAD_QUANT;
}

static mk_status_t mk_mkkv_quant_from_v2_u8(uint8_t v, mk_mkkv_quant_t *out) {
    if (v == 1u) { *out = MK_MKKV_QUANT_BF16; return MK_OK; }
    if (v == 2u) { *out = MK_MKKV_QUANT_INT8_G32; return MK_OK; }
    if (v == 3u) { *out = MK_MKKV_QUANT_INT4_G32; return MK_OK; }
    return MK_ERR_BAD_QUANT;
}

static uint8_t mk_mkkv_quant_to_v2_u8(mk_mkkv_quant_t q) {
    if (q == MK_MKKV_QUANT_BF16) { return 1u; }
    if (q == MK_MKKV_QUANT_INT8_G32) { return 2u; }
    return 3u;
}

MK_API mk_status_t mk_parse_positive_size_limit(
    const char *raw, size_t hard_max, size_t *out_limit) {
    uint64_t acc = 0u;
    const unsigned char *p;
    if (raw == NULL || out_limit == NULL || hard_max == 0u || raw[0] == '\0') {
        return MK_ERR_INVALID_ARG;
    }
    for (p = (const unsigned char *)raw; *p != '\0'; ++p) {
        uint64_t d;
        if (*p < '0' || *p > '9') {
            return MK_ERR_INVALID_ARG;
        }
        d = (uint64_t)(*p - '0');
        if (d > (uint64_t)hard_max || acc > ((uint64_t)hard_max - d) / 10u) {
            return MK_ERR_SIZE_LIMIT;
        }
        acc = acc * 10u + d;
    }
    if (acc == 0u) {
        return MK_ERR_INVALID_ARG;
    }
    if (acc > (uint64_t)hard_max) {
        return MK_ERR_SIZE_LIMIT;
    }
    *out_limit = (size_t)acc;
    return MK_OK;
}

static mk_status_t mk_resolve_positive_env_limit(
    const char *env_name, size_t default_bytes, size_t hard_max,
    size_t *out_bytes, int *out_from_env) {
    mk_status_t st;
    if (out_from_env != NULL) {
        *out_from_env = 0;
    }
    if (out_bytes == NULL) {
        return MK_ERR_INVALID_ARG;
    }
#if defined(_MSC_VER)
    {
        char *raw = NULL;
        if (_dupenv_s(&raw, NULL, env_name) != 0 || raw == NULL) {
            free(raw);
            *out_bytes = default_bytes;
            return MK_OK;
        }
        st = mk_parse_positive_size_limit(raw, hard_max, out_bytes);
        free(raw);
    }
#else
    {
        const char *raw = getenv(env_name);
        if (raw == NULL) {
            *out_bytes = default_bytes;
            return MK_OK;
        }
        st = mk_parse_positive_size_limit(raw, hard_max, out_bytes);
    }
#endif
    if (st != MK_OK) {
        return st;
    }
    if (out_from_env != NULL) {
        *out_from_env = 1;
    }
    return MK_OK;
}

MK_API mk_status_t mk_resolve_max_page_bytes_ex(size_t *out_bytes, int *out_from_env) {
    return mk_resolve_positive_env_limit(
        "MONGRELKV_MAX_BLOB_BYTES", MK_MAX_PAGE_BYTES, MK_HARD_MAX_PAGE_BYTES,
        out_bytes, out_from_env);
}

MK_API mk_status_t mk_resolve_max_decoded_bytes_ex(size_t *out_bytes, int *out_from_env) {
    return mk_resolve_positive_env_limit(
        "MONGRELKV_MAX_DECODED_BYTES", MK_MAX_DECODED_BYTES, MK_HARD_MAX_DECODED_BYTES,
        out_bytes, out_from_env);
}

MK_API mk_status_t mk_resolve_max_page_bytes(size_t *out_bytes) {
    return mk_resolve_max_page_bytes_ex(out_bytes, NULL);
}

MK_API mk_status_t mk_resolve_max_decoded_bytes(size_t *out_bytes) {
    return mk_resolve_max_decoded_bytes_ex(out_bytes, NULL);
}

/* Resolution contract for bounded internal/public entry points:
 * - Malformed or out-of-range MONGRELKV_MAX_BLOB_BYTES / MONGRELKV_MAX_DECODED_BYTES always fail
 *   closed, even when explicit bounds are supplied.
 * - Valid explicit_* > 0 overrides the env/default ceiling (bounded by MK_HARD_MAX_*). */
static mk_status_t mk_resolve_effective_limits(
    size_t explicit_page_bytes, size_t explicit_decoded_bytes,
    size_t *out_page_bytes, size_t *out_decoded_bytes) {
    size_t env_page = 0u, env_decoded = 0u;
    mk_status_t st;
    st = mk_resolve_max_page_bytes(&env_page);
    if (st != MK_OK) {
        return st;
    }
    st = mk_resolve_max_decoded_bytes(&env_decoded);
    if (st != MK_OK) {
        return st;
    }
    if (explicit_page_bytes > 0u) {
        if (explicit_page_bytes > MK_HARD_MAX_PAGE_BYTES) {
            return MK_ERR_SIZE_LIMIT;
        }
        *out_page_bytes = explicit_page_bytes;
    } else {
        *out_page_bytes = env_page;
    }
    if (explicit_decoded_bytes > 0u) {
        if (explicit_decoded_bytes > MK_HARD_MAX_DECODED_BYTES) {
            return MK_ERR_SIZE_LIMIT;
        }
        *out_decoded_bytes = explicit_decoded_bytes;
    } else {
        *out_decoded_bytes = env_decoded;
    }
    return MK_OK;
}

static mk_status_t mk_checked_mul_u64_arr(
    const uint64_t *factors, size_t n, uint64_t *out) {
    uint64_t acc = 1u;
    size_t i;
    for (i = 0u; i < n; ++i) {
        if (!mk_mul_u64(acc, factors[i], &acc)) {
            return MK_ERR_OVERFLOW;
        }
    }
    *out = acc;
    return MK_OK;
}

static mk_status_t mk_mkkv_expected_layer_lens_u64(
    mk_mkkv_quant_t quant, uint32_t n_tokens, uint16_t n_kv_heads, uint16_t head_dim,
    uint64_t *out_n_el, uint64_t *out_data_len, uint64_t *out_scales_len) {
    uint64_t n_el = 0u;
    uint64_t tmp = 0u;
    if (n_tokens == 0u || n_kv_heads == 0u || head_dim == 0u) {
        return MK_ERR_BAD_HEADER;
    }
    if (!mk_mul_u64((uint64_t)n_tokens, (uint64_t)n_kv_heads, &tmp) ||
        !mk_mul_u64(tmp, (uint64_t)head_dim, &n_el)) {
        return MK_ERR_OVERFLOW;
    }
    *out_n_el = n_el;
    if (quant == MK_MKKV_QUANT_BF16) {
        uint64_t dlen = 0u;
        if (!mk_mul_u64(n_el, 2u, &dlen)) {
            return MK_ERR_OVERFLOW;
        }
        *out_data_len = dlen;
        *out_scales_len = 0u;
        return MK_OK;
    }
    if ((head_dim % 32u) != 0u) {
        return MK_ERR_BAD_HEADER;
    }
    if (quant == MK_MKKV_QUANT_INT8_G32) {
        uint64_t slen = 0u;
        if (!mk_mul_u64(n_el / 32u, 2u, &slen)) {
            return MK_ERR_OVERFLOW;
        }
        *out_data_len = n_el;
        *out_scales_len = slen;
        return MK_OK;
    }
    if (quant == MK_MKKV_QUANT_INT4_G32) {
        uint64_t slen = 0u;
        if ((n_el % 2u) != 0u) {
            return MK_ERR_BAD_HEADER;
        }
        if (!mk_mul_u64(n_el / 32u, 2u, &slen)) {
            return MK_ERR_OVERFLOW;
        }
        *out_data_len = n_el / 2u;
        *out_scales_len = slen;
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

static mk_status_t mk_mkkv_expected_layer_lens_bounded(
    mk_mkkv_quant_t quant, uint32_t n_tokens, uint16_t n_kv_heads, uint16_t head_dim,
    size_t max_page_bytes,
    size_t *out_n_el, size_t *out_data_len, size_t *out_scales_len) {
    uint64_t n_el = 0u, dlen = 0u, slen = 0u;
    mk_status_t st = mk_mkkv_expected_layer_lens_u64(
        quant, n_tokens, n_kv_heads, head_dim, &n_el, &dlen, &slen);
    if (st != MK_OK) {
        return st;
    }
    if (n_el > (uint64_t)SIZE_MAX) {
        return MK_ERR_OVERFLOW;
    }
    if (dlen > (uint64_t)max_page_bytes || slen > (uint64_t)max_page_bytes) {
        return MK_ERR_SIZE_LIMIT;
    }
    *out_n_el = (size_t)n_el;
    *out_data_len = (size_t)dlen;
    *out_scales_len = (size_t)slen;
    return MK_OK;
}

static mk_status_t mk_mkkv_validate_finite_tensor(
    const uint8_t *data, size_t data_len,
    const uint8_t *scales_f16, size_t scales_len,
    mk_mkkv_quant_t quant) {
    size_t i;
    if (quant == MK_MKKV_QUANT_BF16) {
        for (i = 0u; i < data_len; i += 2u) {
            uint16_t bits = mk_read_u16_le(data + i);
            if ((bits & 0x7F80u) == 0x7F80u) {
                return MK_ERR_NON_FINITE;
            }
        }
        return MK_OK;
    }
    if (quant == MK_MKKV_QUANT_INT8_G32) {
        size_t n_groups = scales_len / 2u;
        size_t g, j;
        if (scales_len != n_groups * 2u || data_len != n_groups * 32u) {
            return MK_ERR_BAD_HEADER;
        }
        for (g = 0u; g < n_groups; ++g) {
            uint16_t s_bits = mk_read_u16_le(scales_f16 + g * 2u);
            float scale = 0.0f;
            mk_status_t st;
            if ((s_bits & 0x7C00u) == 0x7C00u) {
                return MK_ERR_NON_FINITE;
            }
            if ((s_bits & 0x8000u) != 0u) {
                return MK_ERR_BAD_QUANT;
            }
            st = mk_f16_to_f32_finite(s_bits, &scale);
            if (st != MK_OK) {
                return st;
            }
            for (j = 0u; j < 32u; ++j) {
                int8_t q = mk_u8_to_i8(data[g * 32u + j]);
                if (q == INT8_MIN) {
                    return MK_ERR_BAD_QUANT;
                }
                if (s_bits == 0u && q != 0) {
                    return MK_ERR_BAD_QUANT;
                }
                if (!isfinite((float)q * scale)) {
                    return MK_ERR_NON_FINITE;
                }
            }
        }
        return MK_OK;
    }
    for (i = 0u; i < scales_len; i += 2u) {
        uint16_t s_bits = mk_read_u16_le(scales_f16 + i);
        if ((s_bits & 0x7C00u) == 0x7C00u) {
            return MK_ERR_NON_FINITE;
        }
    }
    return MK_OK;
}

MK_API void mk_mkkv_page_free(mk_mkkv_page_t *page) {
    if (page == NULL) {
        return;
    }
    free(page->layers);
    memset(page, 0, sizeof(*page));
}

MK_API mk_status_t mk_mkkv_parse_bounded(
    const uint8_t *data, size_t len, int strict_bolt_geometry,
    size_t explicit_max_page_bytes, size_t explicit_max_decoded_bytes,
    mk_mkkv_page_t *out) {
    uint16_t version, group_size, n_kv_heads, n_layers, flags;
    uint8_t scope_byte, quant_byte;
    uint32_t n_tokens;
    mk_mkkv_scope_t scope;
    const uint16_t *exp_layers = NULL;
    size_t exp_count = 0u;
    int is_generic = 0;
    uint16_t prev_lid = 0u;
    mk_mkkv_quant_t page_quant = MK_MKKV_QUANT_BF16;
    mk_mkkv_layer_view_t *layers = NULL;
    size_t pos = MK_MKKV_HEADER_BYTES;
    uint64_t expanded_fp32_bytes = 0u;
    size_t max_page_bytes = 0u;
    size_t max_decoded_bytes = 0u;
    size_t i;
    mk_status_t st;

    if (out != NULL) {
        memset(out, 0, sizeof(*out));
    }
    if (data == NULL || out == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    st = mk_resolve_effective_limits(explicit_max_page_bytes, explicit_max_decoded_bytes,
                                     &max_page_bytes, &max_decoded_bytes);
    if (st != MK_OK) {
        return st;
    }
    if (len > max_page_bytes) {
        return MK_ERR_SIZE_LIMIT;
    }
    if (len < MK_MKKV_HEADER_BYTES) {
        return MK_ERR_TRUNCATED;
    }
    if (memcmp(data, "MKKV", 4u) != 0) {
        return MK_ERR_BAD_MAGIC;
    }

    version    = mk_read_u16_le(data + 4u);
    scope_byte = data[6u];
    quant_byte = data[7u];
    group_size = mk_read_u16_le(data + 8u);
    n_kv_heads = mk_read_u16_le(data + 10u);
    n_tokens   = mk_read_u32_le(data + 12u);
    n_layers   = mk_read_u16_le(data + 16u);
    flags      = mk_read_u16_le(data + 18u);

    if (flags != 0u) {
        return MK_ERR_BAD_FLAGS;
    }
    if (scope_byte > (uint8_t)MK_SCOPE_GENERIC_GLOBAL) {
        return MK_ERR_BAD_HEADER;
    }
    scope = (mk_mkkv_scope_t)scope_byte;
    is_generic = (scope == MK_SCOPE_GENERIC_GLOBAL);
    if (is_generic) {
        if (strict_bolt_geometry) {
            return MK_ERR_BAD_HEADER;
        }
        if (n_tokens == 0u || n_kv_heads == 0u ||
            n_layers == 0u || (size_t)n_layers > MK_MKKV_MAX_GENERIC_LAYERS) {
            return MK_ERR_BAD_HEADER;
        }
        exp_count = (size_t)n_layers;
    } else {
        st = mk_mkkv_scope_layers(scope, &exp_layers, &exp_count);
        if (st != MK_OK) {
            return st;
        }
        if (n_tokens == 0u || n_kv_heads == 0u || (size_t)n_layers != exp_count) {
            return MK_ERR_BAD_HEADER;
        }
        if (strict_bolt_geometry && n_kv_heads != MK_BOLT_N_KV_HEADS) {
            return MK_ERR_BAD_HEADER;
        }
    }

    if (version == MK_MKKV_VERSION_V1) {
        st = mk_mkkv_quant_from_v1_u8(quant_byte, &page_quant);
        if (st != MK_OK) {
            return st;
        }
        if (group_size != mk_mkkv_quant_group_size(page_quant)) {
            return MK_ERR_BAD_HEADER;
        }
    } else if (version == MK_MKKV_VERSION_V2) {
        if (quant_byte != MK_MKKV_QUANT_MIXED_V2) {
            return MK_ERR_BAD_QUANT;
        }
        if (group_size != 0u) {
            return MK_ERR_BAD_HEADER;
        }
    } else {
        return MK_ERR_UNSUPPORTED_VERSION;
    }

    layers = (mk_mkkv_layer_view_t *)calloc(exp_count, sizeof(mk_mkkv_layer_view_t));
    if (layers == NULL) {
        return MK_ERR_ALLOC;
    }

    for (i = 0u; i < exp_count; ++i) {
        size_t desc_bytes = (version == MK_MKKV_VERSION_V1)
                                ? MK_MKKV_V1_LAYER_DESC_BYTES
                                : MK_MKKV_V2_LAYER_DESC_BYTES;
        size_t desc_end = 0u;
        const uint8_t *d;
        uint16_t lid, head_dim;
        uint8_t is_global;
        mk_mkkv_quant_t lq;
        uint32_t k_len, v_len, ks_len, vs_len;
        size_t n_el = 0u, exp_dlen = 0u, exp_slen = 0u;
        size_t end_off = 0u;
        uint64_t layer_fp32 = 0u;

        if (!mk_add_size(pos, desc_bytes, &desc_end) || desc_end > len) {
            free(layers);
            return (expanded_fp32_bytes > (uint64_t)max_decoded_bytes)
                       ? MK_ERR_SIZE_LIMIT : MK_ERR_TRUNCATED;
        }
        d = data + pos;
        pos = desc_end;

        lid = mk_read_u16_le(d + 0u);
        head_dim = mk_read_u16_le(d + 2u);
        if (is_generic) {
            if (i > 0u && lid <= prev_lid) {
                free(layers);
                return MK_ERR_BAD_HEADER;
            }
            prev_lid = lid;
        } else if (lid != exp_layers[i]) {
            free(layers);
            return MK_ERR_BAD_HEADER;
        }

        if (version == MK_MKKV_VERSION_V1) {
            if (d[4u] > 1u) {
                free(layers);
                return MK_ERR_BAD_HEADER;
            }
            if (d[5u] != 0u) {
                free(layers);
                return MK_ERR_BAD_FLAGS;
            }
            is_global = d[4u];
            lq = page_quant;
            k_len  = mk_read_u32_le(d + 6u);
            v_len  = mk_read_u32_le(d + 10u);
            ks_len = mk_read_u32_le(d + 14u);
            vs_len = mk_read_u32_le(d + 18u);
        } else {
            uint8_t layer_gs;
            st = mk_mkkv_quant_from_v2_u8(d[4u], &lq);
            if (st != MK_OK) {
                free(layers);
                return st;
            }
            layer_gs = d[5u];
            if ((uint16_t)layer_gs != mk_mkkv_quant_group_size(lq)) {
                free(layers);
                return MK_ERR_BAD_HEADER;
            }
            if (d[6u] != 0u || d[7u] != 0u) {
                free(layers);
                return MK_ERR_BAD_FLAGS;
            }
            is_global = is_generic ? 1u : (uint8_t)mk_mkkv_is_global_layer(lid);
            k_len  = mk_read_u32_le(d + 8u);
            v_len  = mk_read_u32_le(d + 12u);
            ks_len = mk_read_u32_le(d + 16u);
            vs_len = mk_read_u32_le(d + 20u);
        }

        if ((int)is_global != (is_generic ? 1 : mk_mkkv_is_global_layer(lid))) {
            free(layers);
            return MK_ERR_BAD_HEADER;
        }
        if (strict_bolt_geometry) {
            uint16_t exp_hd = is_global ? MK_BOLT_GLOBAL_HEAD_DIM : MK_BOLT_LOCAL_HEAD_DIM;
            if (head_dim != exp_hd) {
                free(layers);
                return MK_ERR_BAD_HEADER;
            }
        }

        st = mk_mkkv_expected_layer_lens_bounded(lq, n_tokens, n_kv_heads, head_dim,
                                                 max_page_bytes,
                                                 &n_el, &exp_dlen, &exp_slen);
        if (st != MK_OK) {
            free(layers);
            return st;
        }
        if ((size_t)k_len != exp_dlen || (size_t)v_len != exp_dlen ||
            (size_t)ks_len != exp_slen || (size_t)vs_len != exp_slen) {
            free(layers);
            return MK_ERR_BAD_HEADER;
        }

        /* Accumulate full-page expanded FP32 size across all layers (overflow-checked). */
        if (!mk_mul_u64((uint64_t)n_el, 8u, &layer_fp32) ||
            !mk_add_u64(expanded_fp32_bytes, layer_fp32, &expanded_fp32_bytes)) {
            free(layers);
            return MK_ERR_OVERFLOW;
        }

        layers[i].layer_id = lid;
        layers[i].head_dim = head_dim;
        layers[i].is_global = is_global;
        layers[i].quant = lq;

        if (!mk_add_size(pos, exp_dlen, &end_off) || end_off > len) {
            free(layers);
            return (expanded_fp32_bytes > (uint64_t)max_decoded_bytes)
                       ? MK_ERR_SIZE_LIMIT : MK_ERR_TRUNCATED;
        }
        layers[i].k_data = data + pos;
        layers[i].k_data_len = exp_dlen;
        pos = end_off;

        if (!mk_add_size(pos, exp_dlen, &end_off) || end_off > len) {
            free(layers);
            return (expanded_fp32_bytes > (uint64_t)max_decoded_bytes)
                       ? MK_ERR_SIZE_LIMIT : MK_ERR_TRUNCATED;
        }
        layers[i].v_data = data + pos;
        layers[i].v_data_len = exp_dlen;
        pos = end_off;

        if (!mk_add_size(pos, exp_slen, &end_off) || end_off > len) {
            free(layers);
            return (expanded_fp32_bytes > (uint64_t)max_decoded_bytes)
                       ? MK_ERR_SIZE_LIMIT : MK_ERR_TRUNCATED;
        }
        layers[i].k_scales_f16 = (exp_slen > 0u) ? (data + pos) : NULL;
        layers[i].k_scales_len = exp_slen;
        pos = end_off;

        if (!mk_add_size(pos, exp_slen, &end_off) || end_off > len) {
            free(layers);
            return (expanded_fp32_bytes > (uint64_t)max_decoded_bytes)
                       ? MK_ERR_SIZE_LIMIT : MK_ERR_TRUNCATED;
        }
        layers[i].v_scales_f16 = (exp_slen > 0u) ? (data + pos) : NULL;
        layers[i].v_scales_len = exp_slen;
        pos = end_off;
    }

    if (expanded_fp32_bytes > (uint64_t)max_decoded_bytes) {
        free(layers);
        return MK_ERR_SIZE_LIMIT;
    }
    if (pos != len) {
        free(layers);
        return MK_ERR_TRAILING_BYTES;
    }
    for (i = 0u; i < exp_count; ++i) {
        st = mk_mkkv_validate_finite_tensor(layers[i].k_data, layers[i].k_data_len,
                                            layers[i].k_scales_f16, layers[i].k_scales_len,
                                            layers[i].quant);
        if (st != MK_OK) {
            free(layers);
            return st;
        }
        st = mk_mkkv_validate_finite_tensor(layers[i].v_data, layers[i].v_data_len,
                                            layers[i].v_scales_f16, layers[i].v_scales_len,
                                            layers[i].quant);
        if (st != MK_OK) {
            free(layers);
            return st;
        }
    }

    out->version = version;
    out->scope = scope;
    out->page_quant = page_quant;
    out->group_size = group_size;
    out->n_kv_heads = n_kv_heads;
    out->n_tokens = n_tokens;
    out->n_layers = n_layers;
    out->is_mixed_v2 = (version == MK_MKKV_VERSION_V2) ? 1u : 0u;
    out->layers = layers;
    return MK_OK;
}

MK_API mk_status_t mk_mkkv_parse(
    const uint8_t *data, size_t len, int strict_bolt_geometry, mk_mkkv_page_t *out) {
    return mk_mkkv_parse_bounded(data, len, strict_bolt_geometry, 0u, 0u, out);
}

MK_API mk_status_t mk_mkkv_dequantize_tensor(
    const uint8_t *data, size_t data_len,
    const uint8_t *scales_f16, size_t scales_len,
    mk_mkkv_quant_t quant, size_t n_elements, float *out_f32) {
    size_t i;

    if (out_f32 == NULL || (data == NULL && data_len > 0u) ||
        (scales_f16 == NULL && scales_len > 0u)) {
        return MK_ERR_INVALID_ARG;
    }

    if (quant == MK_MKKV_QUANT_BF16) {
        size_t exp_bytes = 0u;
        if (n_elements > SIZE_MAX / 2u) {
            return MK_ERR_OVERFLOW;
        }
        exp_bytes = n_elements * 2u;
        if (data_len != exp_bytes || scales_len != 0u) {
            return MK_ERR_BAD_HEADER;
        }
        for (i = 0u; i < n_elements; ++i) {
            uint16_t bits = mk_read_u16_le(data + i * 2u);
            mk_status_t st = mk_bf16_to_f32_finite(bits, &out_f32[i]);
            if (st != MK_OK) {
                return st;
            }
        }
        return MK_OK;
    }

    if ((n_elements % 32u) != 0u) {
        return MK_ERR_BAD_HEADER;
    }
    {
        size_t n_groups = n_elements / 32u;
        size_t exp_scales = n_groups * 2u;
        size_t g;

        if (quant == MK_MKKV_QUANT_INT8_G32) {
            if (data_len != n_elements || scales_len != exp_scales) {
                return MK_ERR_BAD_HEADER;
            }
            for (g = 0u; g < n_groups; ++g) {
                uint16_t s_bits = mk_read_u16_le(scales_f16 + g * 2u);
                float scale = 0.0f;
                mk_status_t st;
                size_t j;
                if ((s_bits & 0x7C00u) == 0x7C00u) {
                    return MK_ERR_NON_FINITE;
                }
                if ((s_bits & 0x8000u) != 0u) {
                    return MK_ERR_BAD_QUANT;
                }
                st = mk_f16_to_f32_finite(s_bits, &scale);
                if (st != MK_OK) {
                    return st;
                }
                for (j = 0u; j < 32u; ++j) {
                    int8_t q = mk_u8_to_i8(data[g * 32u + j]);
                    float v;
                    if (q == INT8_MIN) {
                        return MK_ERR_BAD_QUANT;
                    }
                    if (s_bits == 0u && q != 0) {
                        return MK_ERR_BAD_QUANT;
                    }
                    v = (float)q * scale;
                    if (!isfinite(v)) {
                        return MK_ERR_NON_FINITE;
                    }
                    out_f32[g * 32u + j] = v;
                }
            }
            return MK_OK;
        }

        if (quant == MK_MKKV_QUANT_INT4_G32) {
            if (data_len != n_elements / 2u || scales_len != exp_scales) {
                return MK_ERR_BAD_HEADER;
            }
            for (g = 0u; g < n_groups; ++g) {
                float scale = 0.0f;
                mk_status_t st = mk_f16_to_f32_finite(
                    mk_read_u16_le(scales_f16 + g * 2u), &scale);
                size_t b;
                if (st != MK_OK) {
                    return st;
                }
                for (b = 0u; b < 16u; ++b) {
                    uint8_t packed = data[g * 16u + b];
                    /* UB-free two's-complement 4-bit sign extension into [-8, 7]. */
                    int lo = (int)(packed & 0x0Fu) - (((packed & 0x08u) != 0u) ? 16 : 0);
                    int hi = (int)(packed >> 4u)   - (((packed & 0x80u) != 0u) ? 16 : 0);
                    float v0 = (float)lo * scale;
                    float v1 = (float)hi * scale;
                    if (!isfinite(v0) || !isfinite(v1)) {
                        return MK_ERR_NON_FINITE;
                    }
                    out_f32[g * 32u + b * 2u]      = v0;
                    out_f32[g * 32u + b * 2u + 1u] = v1;
                }
            }
            return MK_OK;
        }
    }
    return MK_ERR_BAD_QUANT;
}

MK_API mk_status_t mk_mkkv_dequantize_layer(
    const mk_mkkv_page_t *page, size_t layer_idx,
    float *out_k, float *out_v, size_t out_elems) {
    const mk_mkkv_layer_view_t *lv;
    uint64_t n_el = 0u, tmp = 0u;
    mk_status_t st;

    if (page == NULL || page->layers == NULL || layer_idx >= (size_t)page->n_layers ||
        out_k == NULL || out_v == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    lv = &page->layers[layer_idx];
    if (!mk_mul_u64((uint64_t)page->n_tokens, (uint64_t)page->n_kv_heads, &tmp) ||
        !mk_mul_u64(tmp, (uint64_t)lv->head_dim, &n_el) ||
        n_el > (uint64_t)SIZE_MAX) {
        return MK_ERR_OVERFLOW;
    }
    if (out_elems < (size_t)n_el) {
        return MK_ERR_BUFFER_TOO_SMALL;
    }
    st = mk_mkkv_dequantize_tensor(lv->k_data, lv->k_data_len,
                                   lv->k_scales_f16, lv->k_scales_len,
                                   lv->quant, (size_t)n_el, out_k);
    if (st != MK_OK) {
        return st;
    }
    return mk_mkkv_dequantize_tensor(lv->v_data, lv->v_data_len,
                                     lv->v_scales_f16, lv->v_scales_len,
                                     lv->quant, (size_t)n_el, out_v);
}

static mk_status_t mk_mkkv_quantize_tensor_bounded(
    const float *values, size_t n_elements, mk_mkkv_quant_t quant,
    size_t explicit_max_page_bytes,
    uint8_t **out_data, size_t *out_data_len,
    uint8_t **out_scales, size_t *out_scales_len) {
    size_t max_page_bytes = 0u;
    size_t unused_decoded = 0u;
    mk_status_t lim_st;
    if (out_data != NULL) { *out_data = NULL; }
    if (out_data_len != NULL) { *out_data_len = 0u; }
    if (out_scales != NULL) { *out_scales = NULL; }
    if (out_scales_len != NULL) { *out_scales_len = 0u; }
    if (values == NULL || out_data == NULL || out_data_len == NULL ||
        out_scales == NULL || out_scales_len == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    lim_st = mk_resolve_effective_limits(explicit_max_page_bytes, 0u,
                                         &max_page_bytes, &unused_decoded);
    if (lim_st != MK_OK) {
        return lim_st;
    }

    if (quant == MK_MKKV_QUANT_BF16) {
        size_t dlen;
        uint8_t *buf;
        size_t i;
        if (n_elements > max_page_bytes / 2u) {
            return MK_ERR_SIZE_LIMIT;
        }
        dlen = n_elements * 2u;
        buf = (uint8_t *)malloc(dlen > 0u ? dlen : 1u);
        if (buf == NULL) {
            return MK_ERR_ALLOC;
        }
        for (i = 0u; i < n_elements; ++i) {
            uint16_t bits = 0u;
            mk_status_t st = mk_f32_to_bf16_finite(values[i], &bits);
            if (st != MK_OK) {
                free(buf);
                return st;
            }
            mk_write_u16_le(buf + i * 2u, bits);
        }
        *out_data = buf;
        *out_data_len = dlen;
        return MK_OK;
    }

    if (quant != MK_MKKV_QUANT_INT8_G32 && quant != MK_MKKV_QUANT_INT4_G32) {
        return MK_ERR_BAD_QUANT;
    }
    if ((n_elements % 32u) != 0u) {
        return MK_ERR_BAD_HEADER;
    }
    {
        size_t n_groups = n_elements / 32u;
        size_t dlen = (quant == MK_MKKV_QUANT_INT8_G32) ? n_elements : (n_elements / 2u);
        size_t slen = n_groups * 2u;
        uint8_t *dbuf;
        uint8_t *sbuf;
        float qmax = (quant == MK_MKKV_QUANT_INT8_G32) ? 127.0f : 7.0f;
        size_t g;

        if (dlen > max_page_bytes || slen > max_page_bytes) {
            return MK_ERR_SIZE_LIMIT;
        }
        dbuf = (uint8_t *)malloc(dlen > 0u ? dlen : 1u);
        sbuf = (uint8_t *)malloc(slen > 0u ? slen : 1u);
        if (dbuf == NULL || sbuf == NULL) {
            free(dbuf);
            free(sbuf);
            return MK_ERR_ALLOC;
        }
        for (g = 0u; g < n_groups; ++g) {
            const float *grp = values + g * 32u;
            float amax = 0.0f;
            float raw_scale, s_eff_raw, s_eff;
            uint16_t s_bits = 0u;
            mk_status_t st;
            size_t j;

            for (j = 0u; j < 32u; ++j) {
                float ax;
                if (!isfinite(grp[j])) {
                    free(dbuf);
                    free(sbuf);
                    return MK_ERR_NON_FINITE;
                }
                ax = fabsf(grp[j]);
                if (ax > amax) {
                    amax = ax;
                }
            }
            raw_scale = (amax > 0.0f) ? (amax / qmax) : 1.0f;
            st = mk_f32_to_f16_finite(raw_scale, &s_bits);
            if (st != MK_OK) {
                free(dbuf);
                free(sbuf);
                return st;
            }
            st = mk_f16_to_f32_finite(s_bits, &s_eff_raw);
            if (st != MK_OK) {
                free(dbuf);
                free(sbuf);
                return st;
            }
            if (amax > 0.0f && s_eff_raw == 0.0f) {
                /* Clamp underflowing scale to smallest positive FP16 subnormal (2^-24)
                 * so valid encoding never emits (s_bits == 0, q != 0). */
                s_bits = 0x0001u;
                s_eff_raw = mk_f16_to_f32(s_bits);
            }
            mk_write_u16_le(sbuf + g * 2u, s_bits);
            s_eff = (s_eff_raw > 0.0f) ? s_eff_raw : 1.0f;

            if (quant == MK_MKKV_QUANT_INT8_G32) {
                for (j = 0u; j < 32u; ++j) {
                    float r = mk_round_ties_even_f32(grp[j] / s_eff);
                    int qi;
                    if (r < -127.0f) { r = -127.0f; }
                    if (r >  127.0f) { r =  127.0f; }
                    qi = (int)r;
                    dbuf[g * 32u + j] = mk_i8_to_u8(qi);
                }
            } else {
                for (j = 0u; j < 16u; ++j) {
                    float r0 = mk_round_ties_even_f32(grp[j * 2u] / s_eff);
                    float r1 = mk_round_ties_even_f32(grp[j * 2u + 1u] / s_eff);
                    int q0, q1;
                    if (r0 < -8.0f) { r0 = -8.0f; }
                    if (r0 >  7.0f) { r0 =  7.0f; }
                    if (r1 < -8.0f) { r1 = -8.0f; }
                    if (r1 >  7.0f) { r1 =  7.0f; }
                    q0 = (int)r0;
                    q1 = (int)r1;
                    dbuf[g * 16u + j] = (uint8_t)((((unsigned int)q0) & 0x0Fu) |
                                                  ((((unsigned int)q1) & 0x0Fu) << 4u));
                }
            }
        }
        *out_data = dbuf;
        *out_data_len = dlen;
        *out_scales = sbuf;
        *out_scales_len = slen;
        return MK_OK;
    }
}

MK_API mk_status_t mk_mkkv_quantize_tensor(
    const float *values, size_t n_elements, mk_mkkv_quant_t quant,
    uint8_t **out_data, size_t *out_data_len,
    uint8_t **out_scales, size_t *out_scales_len) {
    return mk_mkkv_quantize_tensor_bounded(
        values, n_elements, quant, 0u, out_data, out_data_len, out_scales, out_scales_len);
}

MK_API mk_status_t mk_mkkv_measure_encoded_sizes(
    uint16_t version, mk_mkkv_scope_t scope, mk_mkkv_quant_t page_quant,
    uint32_t n_tokens, uint16_t n_kv_heads,
    const mk_mkkv_layer_input_t *layers, size_t n_layers,
    int strict_bolt_geometry,
    uint64_t *out_wire_bytes, uint64_t *out_decoded_fp32_bytes) {
    const uint16_t *exp_layers = NULL;
    size_t exp_count = 0u;
    int is_generic = 0;
    uint64_t total_wire_bytes = (uint64_t)MK_MKKV_HEADER_BYTES;
    uint64_t expanded_fp32_bytes = 0u;
    uint64_t desc_bytes = 0u;
    size_t i;
    mk_status_t st;

    if (out_wire_bytes != NULL) { *out_wire_bytes = 0u; }
    if (out_decoded_fp32_bytes != NULL) { *out_decoded_fp32_bytes = 0u; }
    if (layers == NULL || out_wire_bytes == NULL || out_decoded_fp32_bytes == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (version != MK_MKKV_VERSION_V1 && version != MK_MKKV_VERSION_V2) {
        return MK_ERR_BAD_HEADER;
    }
    is_generic = (scope == MK_SCOPE_GENERIC_GLOBAL);
    if (is_generic) {
        if (strict_bolt_geometry) {
            return MK_ERR_BAD_HEADER;
        }
        if (n_tokens == 0u || n_kv_heads == 0u ||
            n_layers == 0u || n_layers > MK_MKKV_MAX_GENERIC_LAYERS) {
            return MK_ERR_BAD_HEADER;
        }
    } else {
        st = mk_mkkv_scope_layers(scope, &exp_layers, &exp_count);
        if (st != MK_OK) {
            return st;
        }
        if (n_tokens == 0u || n_kv_heads == 0u || n_layers != exp_count) {
            return MK_ERR_BAD_HEADER;
        }
        if (strict_bolt_geometry && n_kv_heads != MK_BOLT_N_KV_HEADS) {
            return MK_ERR_BAD_HEADER;
        }
    }

    desc_bytes = (version == MK_MKKV_VERSION_V1)
                     ? (uint64_t)MK_MKKV_V1_LAYER_DESC_BYTES
                     : (uint64_t)MK_MKKV_V2_LAYER_DESC_BYTES;
    for (i = 0u; i < n_layers; ++i) {
        const mk_mkkv_layer_input_t *li = &layers[i];
        mk_mkkv_quant_t lq = (version == MK_MKKV_VERSION_V1) ? page_quant : li->quant;
        uint64_t n_el = 0u, exp_dlen = 0u, exp_slen = 0u;
        uint64_t layer_fp32 = 0u, layer_wire = 0u;
        if (is_generic) {
            if ((i > 0u && li->layer_id <= layers[i - 1u].layer_id) ||
                li->is_global != 1u) {
                return MK_ERR_BAD_HEADER;
            }
        } else if (li->layer_id != exp_layers[i] ||
                   (int)li->is_global != mk_mkkv_is_global_layer(li->layer_id)) {
            return MK_ERR_BAD_HEADER;
        }
        if (version == MK_MKKV_VERSION_V1 && li->quant != page_quant) {
            return MK_ERR_BAD_QUANT;
        }
        if (strict_bolt_geometry) {
            uint16_t exp_hd = li->is_global ? MK_BOLT_GLOBAL_HEAD_DIM : MK_BOLT_LOCAL_HEAD_DIM;
            if (li->head_dim != exp_hd) {
                return MK_ERR_BAD_HEADER;
            }
        }
        st = mk_mkkv_expected_layer_lens_u64(
            lq, n_tokens, n_kv_heads, li->head_dim, &n_el, &exp_dlen, &exp_slen);
        if (st != MK_OK) {
            return st;
        }
        if (!mk_mul_u64(n_el, 8u, &layer_fp32) ||
            !mk_add_u64(expanded_fp32_bytes, layer_fp32, &expanded_fp32_bytes)) {
            return MK_ERR_OVERFLOW;
        }
        if (!mk_add_u64(desc_bytes, exp_dlen, &layer_wire) ||
            !mk_add_u64(layer_wire, exp_dlen, &layer_wire) ||
            !mk_add_u64(layer_wire, exp_slen, &layer_wire) ||
            !mk_add_u64(layer_wire, exp_slen, &layer_wire) ||
            !mk_add_u64(total_wire_bytes, layer_wire, &total_wire_bytes)) {
            return MK_ERR_OVERFLOW;
        }
    }
    *out_wire_bytes = total_wire_bytes;
    *out_decoded_fp32_bytes = expanded_fp32_bytes;
    return MK_OK;
}

static mk_status_t mk_mkkv_encode_impl(
    uint16_t version, mk_mkkv_scope_t scope, mk_mkkv_quant_t page_quant,
    uint32_t n_tokens, uint16_t n_kv_heads,
    const mk_mkkv_layer_input_t *layers, size_t n_layers,
    int strict_bolt_geometry,
    size_t explicit_max_page_bytes, size_t explicit_max_decoded_bytes,
    uint8_t **out_bytes, size_t *out_len) {
    mk_buf_t out;
    uint64_t total_wire_bytes = 0u;
    uint64_t expanded_fp32_bytes = 0u;
    size_t max_page_bytes = 0u;
    size_t max_decoded_bytes = 0u;
    size_t i;
    mk_status_t st;

    if (out_bytes != NULL) { *out_bytes = NULL; }
    if (out_len != NULL) { *out_len = 0u; }
    if (layers == NULL || out_bytes == NULL || out_len == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    st = mk_resolve_effective_limits(explicit_max_page_bytes, explicit_max_decoded_bytes,
                                     &max_page_bytes, &max_decoded_bytes);
    if (st != MK_OK) {
        return st;
    }
    for (i = 0u; i < n_layers; ++i) {
        if (layers[i].k_f32 == NULL || layers[i].v_f32 == NULL) {
            return MK_ERR_BAD_HEADER;
        }
    }
    st = mk_mkkv_measure_encoded_sizes(
        version, scope, page_quant, n_tokens, n_kv_heads,
        layers, n_layers, strict_bolt_geometry,
        &total_wire_bytes, &expanded_fp32_bytes);
    if (st != MK_OK) {
        return st;
    }
    if (expanded_fp32_bytes > (uint64_t)max_decoded_bytes ||
        total_wire_bytes > (uint64_t)max_page_bytes) {
        return MK_ERR_SIZE_LIMIT;
    }

    memset(&out, 0, sizeof(out));
    st = mk_buf_push_bytes(&out, "MKKV", 4u);
    if (st == MK_OK) st = mk_buf_push_u16(&out, version);
    if (st == MK_OK) st = mk_buf_push_u8(&out, (uint8_t)scope);
    if (st == MK_OK) st = mk_buf_push_u8(&out, (version == MK_MKKV_VERSION_V1)
                                                   ? (uint8_t)page_quant
                                                   : MK_MKKV_QUANT_MIXED_V2);
    if (st == MK_OK) st = mk_buf_push_u16(&out, (version == MK_MKKV_VERSION_V1)
                                                    ? mk_mkkv_quant_group_size(page_quant)
                                                    : 0u);
    if (st == MK_OK) st = mk_buf_push_u16(&out, n_kv_heads);
    if (st == MK_OK) st = mk_buf_push_u32(&out, n_tokens);
    if (st == MK_OK) st = mk_buf_push_u16(&out, (uint16_t)n_layers);
    if (st == MK_OK) st = mk_buf_push_u16(&out, 0u);
    if (st != MK_OK) {
        free(out.data);
        return st;
    }

    for (i = 0u; i < n_layers; ++i) {
        const mk_mkkv_layer_input_t *li = &layers[i];
        mk_mkkv_quant_t lq = (version == MK_MKKV_VERSION_V1) ? page_quant : li->quant;
        size_t n_el = 0u, exp_dlen = 0u, exp_slen = 0u;
        uint8_t *kd = NULL, *vd = NULL, *ks = NULL, *vs = NULL;
        size_t kd_len = 0u, vd_len = 0u, ks_len = 0u, vs_len = 0u;

        st = mk_mkkv_expected_layer_lens_bounded(lq, n_tokens, n_kv_heads, li->head_dim,
                                                 max_page_bytes,
                                                 &n_el, &exp_dlen, &exp_slen);
        if (st != MK_OK) {
            free(out.data);
            return st;
        }
        st = mk_mkkv_quantize_tensor_bounded(li->k_f32, n_el, lq, max_page_bytes,
                                             &kd, &kd_len, &ks, &ks_len);
        if (st == MK_OK) {
            st = mk_mkkv_quantize_tensor_bounded(li->v_f32, n_el, lq, max_page_bytes,
                                                 &vd, &vd_len, &vs, &vs_len);
        }
        if (st == MK_OK) {
            st = mk_buf_push_u16(&out, li->layer_id);
        }
        if (st == MK_OK) st = mk_buf_push_u16(&out, li->head_dim);
        if (version == MK_MKKV_VERSION_V1) {
            if (st == MK_OK) st = mk_buf_push_u8(&out, li->is_global ? 1u : 0u);
            if (st == MK_OK) st = mk_buf_push_u8(&out, 0u);
        } else {
            if (st == MK_OK) st = mk_buf_push_u8(&out, mk_mkkv_quant_to_v2_u8(lq));
            if (st == MK_OK) st = mk_buf_push_u8(&out, (uint8_t)mk_mkkv_quant_group_size(lq));
            if (st == MK_OK) st = mk_buf_push_u8(&out, 0u);
            if (st == MK_OK) st = mk_buf_push_u8(&out, 0u);
        }
        if (st == MK_OK) st = mk_buf_push_u32(&out, (uint32_t)kd_len);
        if (st == MK_OK) st = mk_buf_push_u32(&out, (uint32_t)vd_len);
        if (st == MK_OK) st = mk_buf_push_u32(&out, (uint32_t)ks_len);
        if (st == MK_OK) st = mk_buf_push_u32(&out, (uint32_t)vs_len);
        if (st == MK_OK) st = mk_buf_push_bytes(&out, kd, kd_len);
        if (st == MK_OK) st = mk_buf_push_bytes(&out, vd, vd_len);
        if (st == MK_OK) st = mk_buf_push_bytes(&out, ks, ks_len);
        if (st == MK_OK) st = mk_buf_push_bytes(&out, vs, vs_len);

        free(kd);
        free(vd);
        free(ks);
        free(vs);
        if (st != MK_OK) {
            free(out.data);
            return st;
        }
    }

    if (out.len > max_page_bytes) {
        free(out.data);
        return MK_ERR_SIZE_LIMIT;
    }

    *out_bytes = out.data;
    *out_len = out.len;
    return MK_OK;
}

MK_API mk_status_t mk_mkkv_encode_v1_bounded(
    mk_mkkv_scope_t scope, mk_mkkv_quant_t quant,
    uint32_t n_tokens, uint16_t n_kv_heads,
    const mk_mkkv_layer_input_t *layers, size_t n_layers,
    int strict_bolt_geometry,
    size_t max_page_bytes, size_t max_decoded_bytes,
    uint8_t **out_bytes, size_t *out_len) {
    return mk_mkkv_encode_impl(MK_MKKV_VERSION_V1, scope, quant, n_tokens, n_kv_heads,
                               layers, n_layers, strict_bolt_geometry,
                               max_page_bytes, max_decoded_bytes, out_bytes, out_len);
}

MK_API mk_status_t mk_mkkv_encode_v1(
    mk_mkkv_scope_t scope, mk_mkkv_quant_t quant,
    uint32_t n_tokens, uint16_t n_kv_heads,
    const mk_mkkv_layer_input_t *layers, size_t n_layers,
    int strict_bolt_geometry, uint8_t **out_bytes, size_t *out_len) {
    return mk_mkkv_encode_v1_bounded(scope, quant, n_tokens, n_kv_heads,
                                     layers, n_layers, strict_bolt_geometry,
                                     0u, 0u, out_bytes, out_len);
}

MK_API mk_status_t mk_mkkv_encode_v2_bounded(
    mk_mkkv_scope_t scope,
    uint32_t n_tokens, uint16_t n_kv_heads,
    const mk_mkkv_layer_input_t *layers, size_t n_layers,
    int strict_bolt_geometry,
    size_t max_page_bytes, size_t max_decoded_bytes,
    uint8_t **out_bytes, size_t *out_len) {
    return mk_mkkv_encode_impl(MK_MKKV_VERSION_V2, scope, MK_MKKV_QUANT_BF16, n_tokens, n_kv_heads,
                               layers, n_layers, strict_bolt_geometry,
                               max_page_bytes, max_decoded_bytes, out_bytes, out_len);
}

MK_API mk_status_t mk_mkkv_encode_v2(
    mk_mkkv_scope_t scope,
    uint32_t n_tokens, uint16_t n_kv_heads,
    const mk_mkkv_layer_input_t *layers, size_t n_layers,
    int strict_bolt_geometry, uint8_t **out_bytes, size_t *out_len) {
    return mk_mkkv_encode_v2_bounded(scope, n_tokens, n_kv_heads,
                                     layers, n_layers, strict_bolt_geometry,
                                     0u, 0u, out_bytes, out_len);
}

/* ----------------------------------------------------------------------------
 * Shared Hybrid Envelope, Recurrent-State Codec, & Hybrid KV Helpers
 * -------------------------------------------------------------------------- */

static int mk_hybrid_quant_is_valid(mk_hybrid_recurrent_quant_t q) {
    return (q == MK_RECURRENT_FP32 || q == MK_RECURRENT_INT8_G32 || q == MK_RECURRENT_BF16) ? 1 : 0;
}

static uint16_t mk_hybrid_quant_version(mk_hybrid_recurrent_quant_t q) {
    return (q == MK_RECURRENT_FP32) ? MK_HYBRID_VERSION_V1 : MK_HYBRID_VERSION_V2;
}

static uint16_t mk_hybrid_quant_flags(mk_hybrid_recurrent_quant_t q) {
    if (q == MK_RECURRENT_INT8_G32) {
        return MK_HYBRID_FLAG_RECURRENT_INT8_G32;
    }
    if (q == MK_RECURRENT_BF16) {
        return MK_HYBRID_FLAG_RECURRENT_BF16;
    }
    return 0u;
}

static mk_status_t mk_hybrid_resolve_quant(
    uint16_t version, uint16_t flags, mk_hybrid_recurrent_quant_t *out) {
    if ((flags & MK_HYBRID_FLAG_ENABLE_THINKING) != 0u) {
        return MK_ERR_BAD_FLAGS;
    }
    if (version == MK_HYBRID_VERSION_V1) {
        if (flags != 0u) {
            return MK_ERR_BAD_FLAGS;
        }
        *out = MK_RECURRENT_FP32;
        return MK_OK;
    }
    if (version == MK_HYBRID_VERSION_V2) {
        uint16_t known = (uint16_t)(MK_HYBRID_FLAG_ENABLE_THINKING | MK_HYBRID_FLAG_RECURRENT_MASK);
        uint16_t qbits;
        if ((flags & (uint16_t)(~known)) != 0u) {
            return MK_ERR_BAD_FLAGS;
        }
        qbits = (uint16_t)(flags & MK_HYBRID_FLAG_RECURRENT_MASK);
        if (qbits == MK_HYBRID_FLAG_RECURRENT_INT8_G32) {
            *out = MK_RECURRENT_INT8_G32;
            return MK_OK;
        }
        if (qbits == MK_HYBRID_FLAG_RECURRENT_BF16) {
            *out = MK_RECURRENT_BF16;
            return MK_OK;
        }
        return MK_ERR_BAD_QUANT;
    }
    return MK_ERR_UNSUPPORTED_VERSION;
}

MK_API mk_status_t mk_hybrid_envelope_decode_bounded(
    const uint8_t *data, size_t len, size_t max_page_bytes, mk_hybrid_envelope_t *out) {
    mk_status_t st;
    uint64_t total = 0u;
    size_t eff_max_page = 0u;

    if (out != NULL) {
        memset(out, 0, sizeof(*out));
    }
    if (data == NULL || out == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    st = mk_resolve_max_page_bytes(&eff_max_page);
    if (st != MK_OK) {
        return st;
    }
    if (max_page_bytes > 0u) {
        if (max_page_bytes > MK_HARD_MAX_PAGE_BYTES) {
            return MK_ERR_SIZE_LIMIT;
        }
        eff_max_page = max_page_bytes;
    }
    if (len > eff_max_page) {
        return MK_ERR_SIZE_LIMIT;
    }
    if (len < MK_HYBRID_ENVELOPE_BYTES) {
        return MK_ERR_TRUNCATED;
    }
    if (memcmp(data, "MHSP", 4u) != 0 && memcmp(data, "CHSP", 4u) != 0) {
        return MK_ERR_BAD_MAGIC;
    }
    memcpy(out->magic, data, 4u);
    out->version       = mk_read_u16_le(data + 4u);
    out->flags         = mk_read_u16_le(data + 6u);
    out->header_bytes  = mk_read_u32_le(data + 8u);
    out->payload_bytes = mk_read_u32_le(data + 12u);
    out->n_pos         = mk_read_u32_le(data + 16u);
    out->tmax          = mk_read_u32_le(data + 20u);
    memcpy(out->model_fingerprint,     data + 24u,  MK_FINGERPRINT_BYTES);
    memcpy(out->tokenizer_fingerprint, data + 56u,  MK_FINGERPRINT_BYTES);
    memcpy(out->adapter_fingerprint,   data + 88u,  MK_FINGERPRINT_BYTES);
    memcpy(out->prefix_token_sha256,   data + 120u, MK_FINGERPRINT_BYTES);

    st = mk_hybrid_resolve_quant(out->version, out->flags, &out->recurrent_quant);
    if (st != MK_OK) {
        return st;
    }
    if ((size_t)out->header_bytes < MK_HYBRID_ENVELOPE_BYTES) {
        return MK_ERR_BAD_HEADER;
    }
    if (out->n_pos == 0u || out->tmax == 0u || out->n_pos > out->tmax) {
        return MK_ERR_BAD_HEADER;
    }
    if (!mk_add_u64((uint64_t)out->header_bytes, (uint64_t)out->payload_bytes, &total)) {
        return MK_ERR_OVERFLOW;
    }
    if (total > (uint64_t)eff_max_page) {
        return MK_ERR_SIZE_LIMIT;
    }
    if (total != (uint64_t)len) {
        return (total > (uint64_t)len) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
    }
    return MK_OK;
}

MK_API mk_status_t mk_hybrid_envelope_decode(
    const uint8_t *data, size_t len, mk_hybrid_envelope_t *out) {
    return mk_hybrid_envelope_decode_bounded(data, len, 0u, out);
}

static mk_status_t mk_hybrid_envelope_encode_into(
    const mk_hybrid_envelope_t *env, mk_buf_t *out) {
    mk_status_t st;
    st = mk_buf_push_bytes(out, env->magic, 4u);
    if (st == MK_OK) st = mk_buf_push_u16(out, env->version);
    if (st == MK_OK) st = mk_buf_push_u16(out, env->flags);
    if (st == MK_OK) st = mk_buf_push_u32(out, env->header_bytes);
    if (st == MK_OK) st = mk_buf_push_u32(out, env->payload_bytes);
    if (st == MK_OK) st = mk_buf_push_u32(out, env->n_pos);
    if (st == MK_OK) st = mk_buf_push_u32(out, env->tmax);
    if (st == MK_OK) st = mk_buf_push_bytes(out, env->model_fingerprint, MK_FINGERPRINT_BYTES);
    if (st == MK_OK) st = mk_buf_push_bytes(out, env->tokenizer_fingerprint, MK_FINGERPRINT_BYTES);
    if (st == MK_OK) st = mk_buf_push_bytes(out, env->adapter_fingerprint, MK_FINGERPRINT_BYTES);
    if (st == MK_OK) st = mk_buf_push_bytes(out, env->prefix_token_sha256, MK_FINGERPRINT_BYTES);
    return st;
}

MK_API mk_status_t mk_hybrid_envelope_verify_fingerprints(
    const mk_hybrid_envelope_t *env,
    const uint8_t *expected_model,
    const uint8_t *expected_tokenizer,
    const uint8_t *expected_adapter) {
    if (env == NULL || expected_model == NULL || expected_tokenizer == NULL) {
        return MK_ERR_SECURITY;
    }
    if (!mk_ct_eq(env->model_fingerprint, expected_model, MK_FINGERPRINT_BYTES)) {
        return MK_ERR_DIGEST_MISMATCH;
    }
    if (!mk_ct_eq(env->tokenizer_fingerprint, expected_tokenizer, MK_FINGERPRINT_BYTES)) {
        return MK_ERR_DIGEST_MISMATCH;
    }
    if (expected_adapter != NULL &&
        !mk_ct_eq(env->adapter_fingerprint, expected_adapter, MK_FINGERPRINT_BYTES)) {
        return MK_ERR_DIGEST_MISMATCH;
    }
    return MK_OK;
}

MK_API mk_status_t mk_hybrid_envelope_verify_serving_contract(
    const mk_hybrid_envelope_t *env,
    const uint8_t expected_model[MK_FINGERPRINT_BYTES],
    const uint8_t expected_tokenizer[MK_FINGERPRINT_BYTES],
    const uint8_t expected_adapter[MK_FINGERPRINT_BYTES],
    const uint8_t expected_prefix_token_sha256[MK_FINGERPRINT_BYTES]) {
    if (env == NULL || expected_model == NULL || expected_tokenizer == NULL ||
        expected_adapter == NULL || expected_prefix_token_sha256 == NULL) {
        return MK_ERR_SECURITY;
    }
    if (!mk_ct_eq(env->model_fingerprint, expected_model, MK_FINGERPRINT_BYTES)) {
        return MK_ERR_DIGEST_MISMATCH;
    }
    if (!mk_ct_eq(env->tokenizer_fingerprint, expected_tokenizer, MK_FINGERPRINT_BYTES)) {
        return MK_ERR_DIGEST_MISMATCH;
    }
    if (!mk_ct_eq(env->adapter_fingerprint, expected_adapter, MK_FINGERPRINT_BYTES)) {
        return MK_ERR_DIGEST_MISMATCH;
    }
    if (!mk_ct_eq(env->prefix_token_sha256, expected_prefix_token_sha256, MK_FINGERPRINT_BYTES)) {
        return MK_ERR_DIGEST_MISMATCH;
    }
    return MK_OK;
}

MK_API mk_status_t mk_hybrid_recurrent_encoded_len(
    size_t n_elements, mk_hybrid_recurrent_quant_t quant, size_t *out_bytes) {
    uint64_t n = (uint64_t)n_elements;
    if (out_bytes == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (quant == MK_RECURRENT_FP32) {
        uint64_t f[2];
        f[0] = n;
        f[1] = 4u;
        return mk_checked_byte_len(f, 2u, MK_HARD_MAX_PAGE_BYTES, out_bytes);
    }
    if (quant == MK_RECURRENT_BF16) {
        uint64_t f[2];
        f[0] = n;
        f[1] = 2u;
        return mk_checked_byte_len(f, 2u, MK_HARD_MAX_PAGE_BYTES, out_bytes);
    }
    if (quant == MK_RECURRENT_INT8_G32) {
        uint64_t n_groups = (n == 0u) ? 0u : ((n - 1u) / MK_HYBRID_GROUP_SIZE + 1u);
        uint64_t scale_bytes = 0u, total = 0u;
        if (!mk_mul_u64(n_groups, 2u, &scale_bytes) ||
            !mk_add_u64(scale_bytes, n, &total)) {
            return MK_ERR_OVERFLOW;
        }
        if (total > (uint64_t)MK_HARD_MAX_PAGE_BYTES) {
            return MK_ERR_SIZE_LIMIT;
        }
        *out_bytes = (size_t)total;
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

MK_API mk_status_t mk_hybrid_recurrent_decode(
    const uint8_t *data, size_t data_len,
    size_t n_elements, mk_hybrid_recurrent_quant_t quant, float *out_f32) {
    size_t exp_len = 0u;
    mk_status_t st;
    size_t i;

    if ((data == NULL && data_len > 0u) || (out_f32 == NULL && n_elements > 0u)) {
        return MK_ERR_INVALID_ARG;
    }
    st = mk_hybrid_recurrent_encoded_len(n_elements, quant, &exp_len);
    if (st != MK_OK) {
        return st;
    }
    if (data_len != exp_len) {
        return (data_len < exp_len) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
    }

    if (quant == MK_RECURRENT_FP32) {
        for (i = 0u; i < n_elements; ++i) {
            float v = mk_read_f32_le(data + i * 4u);
            if (!isfinite(v)) {
                return MK_ERR_NON_FINITE;
            }
            out_f32[i] = v;
        }
        return MK_OK;
    }
    if (quant == MK_RECURRENT_BF16) {
        for (i = 0u; i < n_elements; ++i) {
            uint16_t bits = mk_read_u16_le(data + i * 2u);
            st = mk_bf16_to_f32_finite(bits, &out_f32[i]);
            if (st != MK_OK) {
                return st;
            }
        }
        return MK_OK;
    }
    if (quant == MK_RECURRENT_INT8_G32) {
        size_t cursor = 0u;
        size_t out_pos = 0u;
        size_t remaining = n_elements;
        while (remaining > 0u) {
            size_t group_len = (remaining < MK_HYBRID_GROUP_SIZE) ? remaining : MK_HYBRID_GROUP_SIZE;
            uint16_t s_bits = mk_read_u16_le(data + cursor);
            float scale = 0.0f;
            size_t j;
            cursor += 2u;
            if ((s_bits & 0x8000u) != 0u) {
                return MK_ERR_BAD_QUANT;
            }
            st = mk_f16_to_f32_finite(s_bits, &scale);
            if (st != MK_OK) {
                return st;
            }
            for (j = 0u; j < group_len; ++j) {
                int8_t q = mk_u8_to_i8(data[cursor + j]);
                float v;
                if (q == INT8_MIN) {
                    return MK_ERR_BAD_QUANT;
                }
                if (s_bits == 0u && q != 0) {
                    return MK_ERR_BAD_QUANT;
                }
                v = (float)q * scale;
                if (!isfinite(v)) {
                    return MK_ERR_NON_FINITE;
                }
                out_f32[out_pos + j] = v;
            }
            cursor += group_len;
            out_pos += group_len;
            remaining -= group_len;
        }
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

static mk_status_t mk_buf_push_recurrent(
    mk_buf_t *out, const float *values, size_t n_elements, mk_hybrid_recurrent_quant_t quant) {
    size_t exp_len = 0u;
    mk_status_t st;

    if (values == NULL && n_elements > 0u) {
        return MK_ERR_INVALID_ARG;
    }
    st = mk_hybrid_recurrent_encoded_len(n_elements, quant, &exp_len);
    if (st != MK_OK) {
        return st;
    }
    if (quant == MK_RECURRENT_FP32) {
        return mk_buf_push_f32_slice(out, values, n_elements);
    }
    st = mk_buf_reserve(out, exp_len);
    if (st != MK_OK) {
        return st;
    }
    if (quant == MK_RECURRENT_BF16) {
        size_t i;
        for (i = 0u; i < n_elements; ++i) {
            uint16_t bits = 0u;
            st = mk_f32_to_bf16_finite(values[i], &bits);
            if (st != MK_OK) {
                return st;
            }
            mk_write_u16_le(out->data + out->len, bits);
            out->len += 2u;
        }
        return MK_OK;
    }
    if (quant == MK_RECURRENT_INT8_G32) {
        size_t pos = 0u;
        while (pos < n_elements) {
            size_t group_len = ((n_elements - pos) < MK_HYBRID_GROUP_SIZE)
                                   ? (n_elements - pos)
                                   : MK_HYBRID_GROUP_SIZE;
            const float *chunk = values + pos;
            uint8_t q_buf[MK_HYBRID_GROUP_SIZE];
            float amax = 0.0f;
            float raw_scale, s_eff = 0.0f;
            uint16_t s_bits = 0u;
            int any_nonzero = 0;
            size_t j;

            for (j = 0u; j < group_len; ++j) {
                float ax;
                if (!isfinite(chunk[j])) {
                    return MK_ERR_NON_FINITE;
                }
                ax = fabsf(chunk[j]);
                if (ax > amax) {
                    amax = ax;
                }
            }
            if (amax == 0.0f) {
                mk_write_u16_le(out->data + out->len, 0u);
                out->len += 2u;
                memset(out->data + out->len, 0, group_len);
                out->len += group_len;
                pos += group_len;
                continue;
            }
            raw_scale = amax / 127.0f;
            st = mk_f32_to_f16_finite(raw_scale, &s_bits);
            if (st != MK_OK) {
                return st;
            }
            st = mk_f16_to_f32_finite(s_bits, &s_eff);
            if (st != MK_OK) {
                return st;
            }
            if (s_eff == 0.0f) {
                /* Clamp underflowing scale to smallest positive FP16 subnormal (2^-24). */
                s_bits = 0x0001u;
                s_eff = mk_f16_to_f32(s_bits);
            }
            for (j = 0u; j < group_len; ++j) {
                float r = mk_round_ties_even_f32(chunk[j] / s_eff);
                int qi;
                if (r < -127.0f) { r = -127.0f; }
                if (r >  127.0f) { r =  127.0f; }
                qi = (int)r;
                if (qi != 0) {
                    any_nonzero = 1;
                }
                q_buf[j] = mk_i8_to_u8(qi);
            }
            if (!any_nonzero) {
                mk_write_u16_le(out->data + out->len, 0u);
                out->len += 2u;
                memset(out->data + out->len, 0, group_len);
                out->len += group_len;
            } else {
                mk_write_u16_le(out->data + out->len, s_bits);
                out->len += 2u;
                memcpy(out->data + out->len, q_buf, group_len);
                out->len += group_len;
            }
            pos += group_len;
        }
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

MK_API mk_status_t mk_hybrid_recurrent_encode(
    const float *values, size_t n_elements, mk_hybrid_recurrent_quant_t quant,
    uint8_t **out_bytes, size_t *out_len) {
    mk_buf_t b;
    mk_status_t st;
    if (out_bytes != NULL) { *out_bytes = NULL; }
    if (out_len != NULL) { *out_len = 0u; }
    if (out_bytes == NULL || out_len == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    memset(&b, 0, sizeof(b));
    st = mk_buf_push_recurrent(&b, values, n_elements, quant);
    if (st != MK_OK) {
        free(b.data);
        return st;
    }
    *out_bytes = b.data;
    *out_len = b.len;
    return MK_OK;
}

static mk_status_t mk_hybrid_kv_head_bytes(uint8_t kv_type, uint32_t head_dim, size_t *out) {
    uint64_t f[2];
    if (head_dim == 0u) {
        return MK_ERR_BAD_HEADER;
    }
    if (kv_type == MK_HYBRID_KV_F16) {
        f[0] = (uint64_t)head_dim;
        f[1] = 2u;
        return mk_checked_byte_len(f, 2u, MK_HARD_MAX_PAGE_BYTES, out);
    }
    if (kv_type == MK_HYBRID_KV_Q8_0) {
        if ((head_dim % 32u) != 0u) {
            return MK_ERR_BAD_HEADER;
        }
        f[0] = (uint64_t)(head_dim / 32u);
        f[1] = 34u;
        return mk_checked_byte_len(f, 2u, MK_HARD_MAX_PAGE_BYTES, out);
    }
    return MK_ERR_BAD_QUANT;
}

static mk_status_t mk_hybrid_kv_tensor_bytes_bounded(
    uint8_t kv_type, uint32_t n_pos, uint32_t n_kv_heads, uint32_t head_dim,
    size_t max_page_bytes, size_t *out) {
    size_t hb = 0u;
    uint64_t f[3];
    mk_status_t st = mk_hybrid_kv_head_bytes(kv_type, head_dim, &hb);
    if (st != MK_OK) {
        return st;
    }
    f[0] = (uint64_t)n_pos;
    f[1] = (uint64_t)n_kv_heads;
    f[2] = (uint64_t)hb;
    return mk_checked_byte_len(f, 3u, max_page_bytes, out);
}

static mk_status_t mk_hybrid_kv_tensor_bytes(
    uint8_t kv_type, uint32_t n_pos, uint32_t n_kv_heads, uint32_t head_dim, size_t *out) {
    return mk_hybrid_kv_tensor_bytes_bounded(
        kv_type, n_pos, n_kv_heads, head_dim, MK_HARD_MAX_PAGE_BYTES, out);
}

MK_API mk_status_t mk_hybrid_kv_validate_finite(
    const uint8_t *data, size_t data_len,
    uint8_t kv_type, uint32_t n_pos, uint32_t n_kv_heads, uint32_t head_dim) {
    size_t exp_bytes = 0u;
    mk_status_t st;
    size_t i;

    if (data == NULL && data_len > 0u) {
        return MK_ERR_INVALID_ARG;
    }
    st = mk_hybrid_kv_tensor_bytes(kv_type, n_pos, n_kv_heads, head_dim, &exp_bytes);
    if (st != MK_OK) {
        return st;
    }
    if (data_len != exp_bytes) {
        return MK_ERR_BAD_HEADER;
    }
    if (kv_type == MK_HYBRID_KV_F16) {
        for (i = 0u; i < data_len; i += 2u) {
            uint16_t bits = mk_read_u16_le(data + i);
            if ((bits & 0x7C00u) == 0x7C00u) {
                return MK_ERR_NON_FINITE;
            }
        }
        return MK_OK;
    }
    if (kv_type == MK_HYBRID_KV_Q8_0) {
        for (i = 0u; i < data_len; i += 34u) {
            float scale = 0.0f;
            size_t j;
            st = mk_f16_to_f32_finite(mk_read_u16_le(data + i), &scale);
            if (st != MK_OK) {
                return st;
            }
            for (j = 0u; j < 32u; ++j) {
                int8_t q = mk_u8_to_i8(data[i + 2u + j]);
                if (!isfinite((float)q * scale)) {
                    return MK_ERR_NON_FINITE;
                }
            }
        }
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

MK_API mk_status_t mk_hybrid_kv_dequantize(
    const uint8_t *data, size_t data_len,
    uint8_t kv_type, uint32_t n_pos, uint32_t n_kv_heads, uint32_t head_dim,
    float *out_f32, size_t out_elems) {
    size_t exp_bytes = 0u;
    uint64_t n_el = 0u, tmp = 0u;
    mk_status_t st;
    size_t i;

    if ((data == NULL && data_len > 0u) || out_f32 == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    st = mk_hybrid_kv_tensor_bytes(kv_type, n_pos, n_kv_heads, head_dim, &exp_bytes);
    if (st != MK_OK) {
        return st;
    }
    if (data_len != exp_bytes) {
        return MK_ERR_BAD_HEADER;
    }
    if (!mk_mul_u64((uint64_t)n_pos, (uint64_t)n_kv_heads, &tmp) ||
        !mk_mul_u64(tmp, (uint64_t)head_dim, &n_el) ||
        n_el > (uint64_t)SIZE_MAX) {
        return MK_ERR_OVERFLOW;
    }
    if (out_elems < (size_t)n_el) {
        return MK_ERR_BUFFER_TOO_SMALL;
    }

    if (kv_type == MK_HYBRID_KV_F16) {
        for (i = 0u; i < (size_t)n_el; ++i) {
            st = mk_f16_to_f32_finite(mk_read_u16_le(data + i * 2u), &out_f32[i]);
            if (st != MK_OK) {
                return st;
            }
        }
        return MK_OK;
    }
    if (kv_type == MK_HYBRID_KV_Q8_0) {
        size_t n_blocks = (size_t)n_el / 32u;
        for (i = 0u; i < n_blocks; ++i) {
            float scale = 0.0f;
            size_t j;
            st = mk_f16_to_f32_finite(mk_read_u16_le(data + i * 34u), &scale);
            if (st != MK_OK) {
                return st;
            }
            for (j = 0u; j < 32u; ++j) {
                int8_t q = mk_u8_to_i8(data[i * 34u + 2u + j]);
                float v = (float)q * scale;
                if (!isfinite(v)) {
                    return MK_ERR_NON_FINITE;
                }
                out_f32[i * 32u + j] = v;
            }
        }
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

MK_API mk_status_t mk_hybrid_kv_quantize_q8_0(
    const float *values, size_t n_elements,
    uint8_t **out_bytes, size_t *out_len) {
    size_t n_blocks, total_bytes = 0u, b, j;
    uint64_t f[2];
    uint8_t *buf;
    mk_status_t st;

    if (out_bytes != NULL) { *out_bytes = NULL; }
    if (out_len != NULL) { *out_len = 0u; }
    if ((values == NULL && n_elements > 0u) || out_bytes == NULL || out_len == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if ((n_elements % 32u) != 0u) {
        return MK_ERR_BAD_HEADER;
    }
    n_blocks = n_elements / 32u;
    f[0] = (uint64_t)n_blocks;
    f[1] = 34u;
    st = mk_checked_byte_len(f, 2u, MK_HARD_MAX_PAGE_BYTES, &total_bytes);
    if (st != MK_OK) {
        return st;
    }
    buf = (uint8_t *)malloc(total_bytes > 0u ? total_bytes : 1u);
    if (buf == NULL) {
        return MK_ERR_ALLOC;
    }
    for (b = 0u; b < n_blocks; ++b) {
        const float *blk = values + b * 32u;
        uint8_t *dst = buf + b * 34u;
        float amax = 0.0f;
        uint16_t s_bits = 0u;
        float s_eff = 0.0f;
        for (j = 0u; j < 32u; ++j) {
            float ax;
            if (!isfinite(blk[j])) {
                free(buf);
                return MK_ERR_NON_FINITE;
            }
            ax = fabsf(blk[j]);
            if (ax > amax) {
                amax = ax;
            }
        }
        if (amax == 0.0f) {
            memset(dst, 0, 34u);
            continue;
        }
        st = mk_f32_to_f16_finite(amax / 127.0f, &s_bits);
        if (st == MK_OK) {
            st = mk_f16_to_f32_finite(s_bits, &s_eff);
        }
        if (st != MK_OK) {
            free(buf);
            return st;
        }
        if (s_eff == 0.0f) {
            s_bits = 0x0001u;
            s_eff = mk_f16_to_f32(s_bits);
        }
        mk_write_u16_le(dst, s_bits);
        /* Direct FP32 division matching spec/MHSP-v2.md (never reciprocal multiply). */
        for (j = 0u; j < 32u; ++j) {
            float r = mk_round_ties_even_f32(blk[j] / s_eff);
            int qi;
            if (r < -127.0f) { r = -127.0f; }
            if (r >  127.0f) { r =  127.0f; }
            qi = (int)r;
            dst[2u + j] = mk_i8_to_u8(qi);
        }
    }
    *out_bytes = buf;
    *out_len = total_bytes;
    return MK_OK;
}

/* ----------------------------------------------------------------------------
 * MHSP v1 / v2 (Qwen4) Codec
 * -------------------------------------------------------------------------- */

static mk_status_t mk_mhsp_geometry(
    const mk_mhsp_header_t *h, uint32_t n_pos,
    size_t max_page_bytes,
    size_t *out_kv_bytes, uint64_t *out_kv_fp32_pair_bytes, uint64_t *out_ring_el,
    uint64_t *out_conv_el, uint64_t *out_state_el,
    uint64_t *out_ple_el, uint64_t *out_nextn_el) {
    uint64_t gdn_keys = 0u, gdn_vals = 0u, gdn_c = 0u;
    uint32_t max_layers;
    uint64_t f4[4];
    mk_status_t st;

    if (h->enable_thinking != 0u || h->reserved != 0u) {
        return MK_ERR_BAD_FLAGS;
    }
    if (h->has_mtp > 1u || h->hidden == 0u || h->head_dim == 0u ||
        h->n_kv_heads == 0u || h->vocab == 0u || h->gdn_dconv == 0u || h->ple_conv_k == 0u) {
        return MK_ERR_BAD_HEADER;
    }
    max_layers = (h->has_mtp != 0u) ? 65535u : 65536u;
    if (h->n_layers > max_layers ||
        ((uint64_t)h->n_qsa + (uint64_t)h->n_gdn) != (uint64_t)h->n_layers) {
        return MK_ERR_BAD_HEADER;
    }
    if ((h->n_layers > 0u && h->ple_index >= h->n_layers) || h->ple_ngram > 64u) {
        return MK_ERR_BAD_HEADER;
    }
    if (h->kv_type != MK_HYBRID_KV_F16 && h->kv_type != MK_HYBRID_KV_Q8_0) {
        return MK_ERR_BAD_QUANT;
    }
    st = mk_hybrid_kv_tensor_bytes_bounded(
        h->kv_type, n_pos, h->n_kv_heads, h->head_dim, max_page_bytes, out_kv_bytes);
    if (st != MK_OK) {
        return st;
    }
    /* Full materialized FP32 attention KV bytes for one layer (K + V); checked without policy clamp. */
    f4[0] = 8u;
    f4[1] = (uint64_t)n_pos;
    f4[2] = (uint64_t)h->n_kv_heads;
    f4[3] = (uint64_t)h->head_dim;
    st = mk_checked_mul_u64_arr(f4, 4u, out_kv_fp32_pair_bytes);
    if (st != MK_OK) {
        return st;
    }
    if (!mk_mul_u64((uint64_t)h->gdn_nk, (uint64_t)h->gdn_dk, &gdn_keys) ||
        !mk_mul_u64(gdn_keys, 2u, &gdn_keys) ||
        !mk_mul_u64((uint64_t)h->gdn_nv, (uint64_t)h->gdn_dv, &gdn_vals) ||
        !mk_add_u64(gdn_keys, gdn_vals, &gdn_c)) {
        return MK_ERR_OVERFLOW;
    }
    f4[0] = (uint64_t)(h->gdn_dconv - 1u);
    f4[1] = gdn_c;
    st = mk_checked_mul_u64_arr(f4, 2u, out_conv_el);
    if (st != MK_OK) {
        return st;
    }
    f4[0] = (uint64_t)h->gdn_nv;
    f4[1] = (uint64_t)h->gdn_dk;
    f4[2] = (uint64_t)h->gdn_dv;
    st = mk_checked_mul_u64_arr(f4, 3u, out_state_el);
    if (st != MK_OK) {
        return st;
    }
    f4[0] = (uint64_t)(h->ple_conv_k - 1u);
    f4[1] = (uint64_t)h->ple_ngram;
    f4[2] = (uint64_t)h->hc;
    f4[3] = (uint64_t)h->hidden;
    st = mk_checked_mul_u64_arr(f4, 4u, out_ple_el);
    if (st != MK_OK) {
        return st;
    }
    f4[0] = (uint64_t)h->hc;
    f4[1] = (uint64_t)h->hidden;
    st = mk_checked_mul_u64_arr(f4, 2u, out_nextn_el);
    if (st != MK_OK) {
        return st;
    }
    f4[0] = (uint64_t)MK_MHSP_INDEXER_RING_ENTRIES;
    f4[1] = (uint64_t)h->idx_hd;
    return mk_checked_mul_u64_arr(f4, 2u, out_ring_el);
}

static mk_status_t mk_mhsp_validate_row(
    const mk_mhsp_header_t *h, const mk_mhsp_layer_row_t *row, uint32_t n_pos) {
    if (row->layer_type != MK_MHSP_LAYER_TYPE_GDN &&
        row->layer_type != MK_MHSP_LAYER_TYPE_QSA &&
        row->layer_type != MK_MHSP_LAYER_TYPE_MTP) {
        return MK_ERR_BAD_HEADER;
    }
    if (row->reserved != 0u) {
        return MK_ERR_BAD_FLAGS;
    }
    if ((row->presence & (uint8_t)(~0x0Fu)) != 0u) {
        return MK_ERR_BAD_FLAGS;
    }
    if (row->layer_type == MK_MHSP_LAYER_TYPE_GDN) {
        if ((row->presence & (uint8_t)(~(MK_MHSP_PRESENCE_GDN | MK_MHSP_PRESENCE_CONV))) != 0u) {
            return MK_ERR_BAD_HEADER;
        }
    } else if (row->layer_type == MK_MHSP_LAYER_TYPE_QSA) {
        if ((row->presence & (uint8_t)(~(MK_MHSP_PRESENCE_KV | MK_MHSP_PRESENCE_INDEXER))) != 0u) {
            return MK_ERR_BAD_HEADER;
        }
    } else {
        /* MTP row permits only KV (indexer presence is forbidden per spec/MHSP-v2.md §4.1). */
        if ((row->presence & (uint8_t)(~MK_MHSP_PRESENCE_KV)) != 0u) {
            return MK_ERR_BAD_HEADER;
        }
    }
    if (row->pool_stride == 0u || row->n_pool != (n_pos / row->pool_stride)) {
        return MK_ERR_BAD_HEADER;
    }
    if ((row->presence & MK_MHSP_PRESENCE_INDEXER) != 0u) {
        if (h->idx_hd == 0u || h->idx_kpool == 0u ||
            row->pool_stride > 64u || row->pool_stride != h->idx_kpool) {
            return MK_ERR_BAD_HEADER;
        }
    }
    return MK_OK;
}

static mk_status_t mk_mhsp_validate_table(
    const mk_mhsp_header_t *h, const mk_mhsp_layer_row_t *rows, size_t n_rows) {
    uint32_t qsa_rows = 0u, gdn_rows = 0u, mtp_rows = 0u;
    uint8_t *seen = NULL;
    size_t i;

    if (h->n_layers > 65536u) {
        return MK_ERR_BAD_HEADER;
    }
    if (h->n_layers > 0u) {
        seen = (uint8_t *)calloc((size_t)h->n_layers, 1u);
        if (seen == NULL) {
            return MK_ERR_ALLOC;
        }
    }
    for (i = 0u; i < n_rows; ++i) {
        const mk_mhsp_layer_row_t *r = &rows[i];
        if (r->layer_type == MK_MHSP_LAYER_TYPE_QSA || r->layer_type == MK_MHSP_LAYER_TYPE_GDN) {
            if (r->layer_type == MK_MHSP_LAYER_TYPE_QSA) {
                qsa_rows += 1u;
            } else {
                gdn_rows += 1u;
            }
            if ((uint32_t)r->layer_id >= h->n_layers || seen == NULL || seen[r->layer_id] != 0u) {
                free(seen);
                return MK_ERR_BAD_HEADER;
            }
            seen[r->layer_id] = 1u;
        } else if (r->layer_type == MK_MHSP_LAYER_TYPE_MTP) {
            mtp_rows += 1u;
            if ((uint32_t)r->layer_id != h->n_layers) {
                free(seen);
                return MK_ERR_BAD_HEADER;
            }
        } else {
            free(seen);
            return MK_ERR_BAD_HEADER;
        }
    }
    free(seen);
    if (qsa_rows != h->n_qsa || gdn_rows != h->n_gdn || mtp_rows != (uint32_t)h->has_mtp) {
        return MK_ERR_BAD_HEADER;
    }
    return MK_OK;
}

MK_API void mk_mhsp_page_free(mk_mhsp_page_t *page) {
    size_t i;
    if (page == NULL) {
        return;
    }
    if (page->layers != NULL) {
        for (i = 0u; i < page->n_layer_rows; ++i) {
            free(page->layers[i].k_bytes);
            free(page->layers[i].v_bytes);
            free(page->layers[i].indexer_ring);
            free(page->layers[i].indexer_pooled_keys);
            free(page->layers[i].gdn_conv_state);
            free(page->layers[i].gdn_state);
        }
        free(page->layers);
    }
    free(page->ple_conv);
    free(page->tok_hist);
    free(page->last_h_nextn);
    memset(page, 0, sizeof(*page));
}

static mk_status_t mk_read_f32_alloc(
    const uint8_t *buf, size_t buf_len, size_t *pos, size_t n_el, float **out) {
    size_t nbytes = 0u, end = 0u, i;
    float *arr;
    if (n_el > MK_HARD_MAX_PAGE_BYTES / 4u) {
        return MK_ERR_SIZE_LIMIT;
    }
    nbytes = n_el * 4u;
    if (!mk_add_size(*pos, nbytes, &end) || end > buf_len) {
        return MK_ERR_TRUNCATED;
    }
    arr = (float *)malloc((n_el > 0u ? n_el : 1u) * sizeof(float));
    if (arr == NULL) {
        return MK_ERR_ALLOC;
    }
    for (i = 0u; i < n_el; ++i) {
        float v = mk_read_f32_le(buf + *pos + i * 4u);
        if (!isfinite(v)) {
            free(arr);
            return MK_ERR_NON_FINITE;
        }
        arr[i] = v;
    }
    *pos = end;
    *out = arr;
    return MK_OK;
}

MK_API mk_status_t mk_mhsp_decode_bounded(
    const uint8_t *data, size_t len, size_t max_page_bytes, size_t max_decoded_bytes,
    mk_mhsp_page_t *out) {
    mk_hybrid_envelope_t env;
    mk_mhsp_header_t h;
    const uint8_t *fh;
    const uint8_t *payload;
    size_t fh_len, payload_len;
    size_t eff_page = 0u, eff_decoded = 0u;
    size_t kv_bytes = 0u;
    uint64_t kv_fp32_pair_bytes = 0u, ring_el_u64 = 0u, conv_el_u64 = 0u, state_el_u64 = 0u;
    uint64_t ple_el_u64 = 0u, nextn_el_u64 = 0u;
    size_t ring_el = 0u, conv_el = 0u, state_el = 0u, ple_el = 0u, nextn_el = 0u;
    uint64_t expected_rows_u64 = 0u;
    size_t expected_rows = 0u;
    size_t pos = 0u;
    mk_mhsp_layer_row_t *rows = NULL;
    uint64_t ple_bytes_u64 = 0u, tok_hist_bytes_u64 = 0u, nextn_bytes_u64 = 0u;
    uint64_t expected_body = 0u, expanded_body = 0u, expanded_total = 0u;
    int gdn_wire_overflow = 0;
    uint64_t f3[3];
    size_t i;
    mk_status_t st;

    if (out != NULL) {
        memset(out, 0, sizeof(*out));
    }
    if (data == NULL || out == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    st = mk_resolve_effective_limits(max_page_bytes, max_decoded_bytes, &eff_page, &eff_decoded);
    if (st != MK_OK) {
        return st;
    }
    if (len < 4u) {
        return MK_ERR_TRUNCATED;
    }
    if (memcmp(data, "MHSP", 4u) != 0) {
        return MK_ERR_BAD_MAGIC;
    }
    st = mk_hybrid_envelope_decode_bounded(data, len, eff_page, &env);
    if (st != MK_OK) {
        return st;
    }
    fh_len = (size_t)env.header_bytes - MK_HYBRID_ENVELOPE_BYTES;
    if (fh_len != MK_MHSP_FIXED_HEADER_BYTES) {
        return MK_ERR_BAD_HEADER;
    }
    fh = data + MK_HYBRID_ENVELOPE_BYTES;
    payload = data + env.header_bytes;
    payload_len = (size_t)env.payload_bytes;

    memset(&h, 0, sizeof(h));
    h.hidden          = mk_read_u32_le(fh + 0u);
    h.n_layers        = mk_read_u32_le(fh + 4u);
    h.n_qsa           = mk_read_u32_le(fh + 8u);
    h.n_gdn           = mk_read_u32_le(fh + 12u);
    h.n_kv_heads      = mk_read_u32_le(fh + 16u);
    h.head_dim        = mk_read_u32_le(fh + 20u);
    h.idx_hd          = mk_read_u32_le(fh + 24u);
    h.idx_kpool       = mk_read_u32_le(fh + 28u);
    h.ple_index       = mk_read_u32_le(fh + 32u);
    h.hc              = mk_read_u32_le(fh + 36u);
    h.gdn_nk          = mk_read_u32_le(fh + 40u);
    h.gdn_nv          = mk_read_u32_le(fh + 44u);
    h.gdn_dk          = mk_read_u32_le(fh + 48u);
    h.gdn_dv          = mk_read_u32_le(fh + 52u);
    h.gdn_dconv       = mk_read_u32_le(fh + 56u);
    h.ple_conv_k      = mk_read_u32_le(fh + 60u);
    h.ple_ngram       = mk_read_u32_le(fh + 64u);
    h.vocab           = mk_read_u32_le(fh + 68u);
    h.kv_type         = fh[72u];
    h.has_mtp         = fh[73u];
    h.enable_thinking = fh[74u];
    h.reserved        = fh[75u];

    st = mk_mhsp_geometry(&h, env.n_pos, eff_page,
                          &kv_bytes, &kv_fp32_pair_bytes, &ring_el_u64,
                          &conv_el_u64, &state_el_u64, &ple_el_u64, &nextn_el_u64);
    if (st != MK_OK) {
        return st;
    }

    if (!mk_mul_u64(ple_el_u64, 4u, &ple_bytes_u64) ||
        !mk_mul_u64((uint64_t)env.n_pos, 4u, &tok_hist_bytes_u64) ||
        !mk_mul_u64(nextn_el_u64, 4u, &nextn_bytes_u64)) {
        return MK_ERR_OVERFLOW;
    }
    if (!mk_add_u64((uint64_t)h.n_layers, (uint64_t)h.has_mtp, &expected_rows_u64)) {
        return MK_ERR_OVERFLOW;
    }
    if (expected_rows_u64 > (uint64_t)(payload_len / MK_MHSP_LAYER_ROW_BYTES)) {
        /* Header-only decompression bombs (truncated payload) still fail with MK_ERR_SIZE_LIMIT
         * when header geometry alone exceeds eff_decoded. */
        uint64_t min_dec = (uint64_t)env.header_bytes;
        uint64_t kv_layers = (uint64_t)h.n_qsa + (uint64_t)h.has_mtp;
        uint64_t kv_min = 0u;
        if ((kv_layers > 0u && !mk_mul_u64(kv_layers, kv_fp32_pair_bytes, &kv_min)) ||
            !mk_add_u64(min_dec, kv_min, &min_dec) ||
            !mk_add_u64(min_dec, ple_bytes_u64, &min_dec) ||
            !mk_add_u64(min_dec, tok_hist_bytes_u64, &min_dec) ||
            !mk_add_u64(min_dec, nextn_bytes_u64, &min_dec)) {
            return MK_ERR_OVERFLOW;
        }
        if (min_dec > (uint64_t)eff_decoded) {
            return MK_ERR_SIZE_LIMIT;
        }
        return MK_ERR_TRUNCATED;
    }
    expected_rows = (size_t)expected_rows_u64;

    rows = (mk_mhsp_layer_row_t *)calloc(expected_rows > 0u ? expected_rows : 1u,
                                         sizeof(mk_mhsp_layer_row_t));
    if (rows == NULL) {
        return MK_ERR_ALLOC;
    }
    for (i = 0u; i < expected_rows; ++i) {
        const uint8_t *rp = payload + pos;
        rows[i].layer_id    = mk_read_u16_le(rp + 0u);
        rows[i].layer_type  = rp[2u];
        rows[i].presence    = rp[3u];
        rows[i].pool_stride = mk_read_u32_le(rp + 4u);
        rows[i].n_pool      = mk_read_u32_le(rp + 8u);
        rows[i].reserved    = mk_read_u32_le(rp + 12u);
        pos += MK_MHSP_LAYER_ROW_BYTES;
        st = mk_mhsp_validate_row(&h, &rows[i], env.n_pos);
        if (st != MK_OK) {
            free(rows);
            return st;
        }
    }
    st = mk_mhsp_validate_table(&h, rows, expected_rows);
    if (st != MK_OK) {
        free(rows);
        return st;
    }

    /* Pre-validate exact wire body bytes AND full materialized FP32 ceiling before allocating. */
    for (i = 0u; i < expected_rows; ++i) {
        uint8_t p = rows[i].presence;
        if ((p & MK_MHSP_PRESENCE_KV) != 0u) {
            uint64_t kv_pair = 0u;
            if (!mk_mul_u64(2u, (uint64_t)kv_bytes, &kv_pair) ||
                !mk_add_u64(expected_body, kv_pair, &expected_body) ||
                !mk_add_u64(expanded_body, kv_fp32_pair_bytes, &expanded_body)) {
                free(rows);
                return MK_ERR_OVERFLOW;
            }
        }
        if ((p & MK_MHSP_PRESENCE_INDEXER) != 0u) {
            uint64_t ring_b = 0u, pooled_b = 0u;
            f3[0] = (uint64_t)rows[i].n_pool; f3[1] = (uint64_t)h.idx_hd; f3[2] = 4u;
            st = mk_checked_mul_u64_arr(f3, 3u, &pooled_b);
            if (st != MK_OK ||
                !mk_mul_u64(ring_el_u64, 4u, &ring_b) ||
                !mk_add_u64(expected_body, ring_b, &expected_body) ||
                !mk_add_u64(expected_body, pooled_b, &expected_body) ||
                !mk_add_u64(expanded_body, ring_b, &expanded_body) ||
                !mk_add_u64(expanded_body, pooled_b, &expanded_body)) {
                free(rows);
                return (st != MK_OK) ? st : MK_ERR_OVERFLOW;
            }
        }
        if ((p & MK_MHSP_PRESENCE_CONV) != 0u) {
            uint64_t conv_b = 0u;
            if (!mk_mul_u64(conv_el_u64, 4u, &conv_b) ||
                !mk_add_u64(expected_body, conv_b, &expected_body) ||
                !mk_add_u64(expanded_body, conv_b, &expanded_body)) {
                free(rows);
                return MK_ERR_OVERFLOW;
            }
        }
        if ((p & MK_MHSP_PRESENCE_GDN) != 0u) {
            uint64_t fp32_sb = 0u;
            size_t wire_sb = 0u;
            if (!mk_mul_u64(state_el_u64, 4u, &fp32_sb) ||
                !mk_add_u64(expanded_body, fp32_sb, &expanded_body)) {
                free(rows);
                return MK_ERR_OVERFLOW;
            }
            if (state_el_u64 <= (uint64_t)SIZE_MAX) {
                st = mk_hybrid_recurrent_encoded_len((size_t)state_el_u64, env.recurrent_quant, &wire_sb);
                if (st == MK_OK) {
                    if (!gdn_wire_overflow &&
                        !mk_add_u64(expected_body, (uint64_t)wire_sb, &expected_body)) {
                        free(rows);
                        return MK_ERR_OVERFLOW;
                    }
                } else if (st != MK_ERR_SIZE_LIMIT) {
                    free(rows);
                    return st;
                } else {
                    gdn_wire_overflow = 1;
                }
            } else {
                gdn_wire_overflow = 1;
            }
        }
    }
    {
        uint64_t row_table_b = 0u;
        if (!mk_mul_u64((uint64_t)expected_rows, (uint64_t)MK_MHSP_LAYER_ROW_BYTES, &row_table_b) ||
            !mk_add_u64((uint64_t)env.header_bytes, row_table_b, &expanded_total) ||
            !mk_add_u64(expanded_total, expanded_body, &expanded_total) ||
            !mk_add_u64(expanded_total, ple_bytes_u64, &expanded_total) ||
            !mk_add_u64(expanded_total, tok_hist_bytes_u64, &expanded_total) ||
            !mk_add_u64(expanded_total, nextn_bytes_u64, &expanded_total)) {
            free(rows);
            return MK_ERR_OVERFLOW;
        }
        if (expanded_total > (uint64_t)eff_decoded) {
            free(rows);
            return MK_ERR_SIZE_LIMIT;
        }
    }
    if (gdn_wire_overflow) {
        free(rows);
        return MK_ERR_SIZE_LIMIT;
    }
    if (!mk_add_u64(expected_body, ple_bytes_u64, &expected_body) ||
        !mk_add_u64(expected_body, tok_hist_bytes_u64, &expected_body) ||
        !mk_add_u64(expected_body, nextn_bytes_u64, &expected_body)) {
        free(rows);
        return MK_ERR_OVERFLOW;
    }
    if (expected_body != (uint64_t)(payload_len - pos)) {
        free(rows);
        return (expected_body > (uint64_t)(payload_len - pos)) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
    }
    if (ring_el_u64 > (uint64_t)SIZE_MAX || conv_el_u64 > (uint64_t)SIZE_MAX ||
        state_el_u64 > (uint64_t)SIZE_MAX || ple_el_u64 > (uint64_t)SIZE_MAX ||
        nextn_el_u64 > (uint64_t)SIZE_MAX) {
        free(rows);
        return MK_ERR_OVERFLOW;
    }
    ring_el = (size_t)ring_el_u64;
    conv_el = (size_t)conv_el_u64;
    state_el = (size_t)state_el_u64;
    ple_el = (size_t)ple_el_u64;
    nextn_el = (size_t)nextn_el_u64;

    out->envelope = env;
    out->header = h;
    out->n_layer_rows = expected_rows;
    out->layers = (mk_mhsp_layer_t *)calloc(expected_rows > 0u ? expected_rows : 1u,
                                            sizeof(mk_mhsp_layer_t));
    if (out->layers == NULL) {
        free(rows);
        memset(out, 0, sizeof(*out));
        return MK_ERR_ALLOC;
    }
    for (i = 0u; i < expected_rows; ++i) {
        out->layers[i].row = rows[i];
    }
    free(rows);

    /* Section 1: QSA / MTP KV (K then V per layer) */
    for (i = 0u; i < expected_rows; ++i) {
        if ((out->layers[i].row.presence & MK_MHSP_PRESENCE_KV) != 0u) {
            uint8_t *kb = (uint8_t *)malloc(kv_bytes > 0u ? kv_bytes : 1u);
            uint8_t *vb = (uint8_t *)malloc(kv_bytes > 0u ? kv_bytes : 1u);
            if (kb == NULL || vb == NULL) {
                free(kb);
                free(vb);
                mk_mhsp_page_free(out);
                return MK_ERR_ALLOC;
            }
            memcpy(kb, payload + pos, kv_bytes);
            pos += kv_bytes;
            memcpy(vb, payload + pos, kv_bytes);
            pos += kv_bytes;
            out->layers[i].k_bytes = kb;
            out->layers[i].v_bytes = vb;
            out->layers[i].kv_bytes_len = kv_bytes;

            st = mk_hybrid_kv_validate_finite(kb, kv_bytes, h.kv_type,
                                              env.n_pos, h.n_kv_heads, h.head_dim);
            if (st == MK_OK) {
                st = mk_hybrid_kv_validate_finite(vb, kv_bytes, h.kv_type,
                                                  env.n_pos, h.n_kv_heads, h.head_dim);
            }
            if (st != MK_OK) {
                mk_mhsp_page_free(out);
                return st;
            }
        }
    }

    /* Section 2: Indexer state (64-entry ring + pooled keys) */
    for (i = 0u; i < expected_rows; ++i) {
        if ((out->layers[i].row.presence & MK_MHSP_PRESENCE_INDEXER) != 0u) {
            size_t pooled_el = 0u;
            f3[0] = (uint64_t)out->layers[i].row.n_pool;
            f3[1] = (uint64_t)h.idx_hd;
            st = mk_checked_byte_len(f3, 2u, eff_page, &pooled_el);
            if (st == MK_OK) {
                st = mk_read_f32_alloc(payload, payload_len, &pos, ring_el,
                                       &out->layers[i].indexer_ring);
            }
            if (st == MK_OK) {
                out->layers[i].indexer_ring_len = ring_el;
                st = mk_read_f32_alloc(payload, payload_len, &pos, pooled_el,
                                       &out->layers[i].indexer_pooled_keys);
            }
            if (st != MK_OK) {
                mk_mhsp_page_free(out);
                return st;
            }
            out->layers[i].indexer_pooled_len = pooled_el;
        }
    }

    /* Section 3: GDN conv_state (FP32) + gdn_state (v1 FP32 / v2 disk-quant -> FP32) */
    for (i = 0u; i < expected_rows; ++i) {
        uint8_t p = out->layers[i].row.presence;
        if ((p & MK_MHSP_PRESENCE_CONV) != 0u) {
            st = mk_read_f32_alloc(payload, payload_len, &pos, conv_el,
                                   &out->layers[i].gdn_conv_state);
            if (st != MK_OK) {
                mk_mhsp_page_free(out);
                return st;
            }
            out->layers[i].gdn_conv_len = conv_el;
        }
        if ((p & MK_MHSP_PRESENCE_GDN) != 0u) {
            size_t wire_sb = 0u;
            float *s_f32;
            st = mk_hybrid_recurrent_encoded_len(state_el, env.recurrent_quant, &wire_sb);
            if (st != MK_OK) {
                mk_mhsp_page_free(out);
                return st;
            }
            s_f32 = (float *)malloc((state_el > 0u ? state_el : 1u) * sizeof(float));
            if (s_f32 == NULL) {
                mk_mhsp_page_free(out);
                return MK_ERR_ALLOC;
            }
            st = mk_hybrid_recurrent_decode(payload + pos, wire_sb, state_el,
                                            env.recurrent_quant, s_f32);
            if (st != MK_OK) {
                free(s_f32);
                mk_mhsp_page_free(out);
                return st;
            }
            pos += wire_sb;
            out->layers[i].gdn_state = s_f32;
            out->layers[i].gdn_state_len = state_el;
        }
    }

    /* Section 4: PLE conv_state, tok_hist, last_h_nextn */
    st = mk_read_f32_alloc(payload, payload_len, &pos, ple_el, &out->ple_conv);
    if (st != MK_OK) {
        mk_mhsp_page_free(out);
        return st;
    }
    out->ple_conv_len = ple_el;

    out->tok_hist = (int32_t *)malloc((size_t)env.n_pos * sizeof(int32_t));
    if (out->tok_hist == NULL) {
        mk_mhsp_page_free(out);
        return MK_ERR_ALLOC;
    }
    out->tok_hist_len = (size_t)env.n_pos;
    {
        uint8_t tok_sha[MK_SHA256_BYTES];
        const uint8_t *tok_wire = payload + pos;
        for (i = 0u; i < (size_t)env.n_pos; ++i) {
            int32_t tok = mk_read_i32_le(payload + pos);
            pos += 4u;
            if (tok < 0 || (uint64_t)(uint32_t)tok >= (uint64_t)h.vocab) {
                mk_mhsp_page_free(out);
                return MK_ERR_BAD_HEADER;
            }
            out->tok_hist[i] = tok;
        }
        /* Normative spec/MHSP-v2.md invariant: prefix_token_sha256 == SHA256(le32(tok_hist)). */
        mk_sha256(tok_wire, (size_t)env.n_pos * 4u, tok_sha);
        if (!mk_ct_eq(tok_sha, env.prefix_token_sha256, MK_SHA256_BYTES)) {
            mk_mhsp_page_free(out);
            return MK_ERR_DIGEST_MISMATCH;
        }
    }

    st = mk_read_f32_alloc(payload, payload_len, &pos, nextn_el, &out->last_h_nextn);
    if (st != MK_OK) {
        mk_mhsp_page_free(out);
        return st;
    }
    out->last_h_nextn_len = nextn_el;

    if (pos != payload_len) {
        mk_mhsp_page_free(out);
        return MK_ERR_TRAILING_BYTES;
    }
    return MK_OK;
}

MK_API mk_status_t mk_mhsp_decode(const uint8_t *data, size_t len, mk_mhsp_page_t *out) {
    return mk_mhsp_decode_bounded(data, len, 0u, 0u, out);
}

MK_API mk_status_t mk_mhsp_encode(
    const mk_mhsp_page_t *page, mk_hybrid_recurrent_quant_t quant,
    uint8_t **out_bytes, size_t *out_len) {
    size_t eff_page = 0u, eff_decoded = 0u;
    size_t kv_bytes = 0u, ring_el = 0u, conv_el = 0u, state_el = 0u, ple_el = 0u, nextn_el = 0u;
    uint64_t kv_fp32_pair_bytes = 0u, ring_el_u64 = 0u, conv_el_u64 = 0u, state_el_u64 = 0u;
    uint64_t ple_el_u64 = 0u, nextn_el_u64 = 0u;
    uint64_t exp_rows_u64 = 0u;
    mk_mhsp_layer_row_t *rows = NULL;
    mk_buf_t fh, payload, out;
    mk_hybrid_envelope_t env;
    size_t header_bytes = 0u, total = 0u, n_gdn_rows = 0u, n_kv_rows = 0u;
    uint64_t expanded_total = 0u;
    size_t i;
    mk_status_t st;

    if (out_bytes != NULL) { *out_bytes = NULL; }
    if (out_len != NULL) { *out_len = 0u; }
    if (page == NULL || out_bytes == NULL || out_len == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (!mk_hybrid_quant_is_valid(quant)) {
        return MK_ERR_BAD_QUANT;
    }
    st = mk_resolve_effective_limits(0u, 0u, &eff_page, &eff_decoded);
    if (st != MK_OK) {
        return st;
    }

    if (page->envelope.n_pos == 0u || page->envelope.tmax == 0u ||
        page->envelope.n_pos > page->envelope.tmax) {
        return MK_ERR_BAD_HEADER;
    }
    st = mk_mhsp_geometry(&page->header, page->envelope.n_pos, eff_page,
                          &kv_bytes, &kv_fp32_pair_bytes,
                          &ring_el_u64, &conv_el_u64, &state_el_u64, &ple_el_u64, &nextn_el_u64);
    if (st != MK_OK) {
        return st;
    }
    if (ring_el_u64 > (uint64_t)SIZE_MAX || conv_el_u64 > (uint64_t)SIZE_MAX ||
        state_el_u64 > (uint64_t)SIZE_MAX || ple_el_u64 > (uint64_t)SIZE_MAX ||
        nextn_el_u64 > (uint64_t)SIZE_MAX) {
        return MK_ERR_OVERFLOW;
    }
    ring_el = (size_t)ring_el_u64;
    conv_el = (size_t)conv_el_u64;
    state_el = (size_t)state_el_u64;
    ple_el = (size_t)ple_el_u64;
    nextn_el = (size_t)nextn_el_u64;
    if (!mk_add_u64((uint64_t)page->header.n_layers, (uint64_t)page->header.has_mtp, &exp_rows_u64) ||
        (uint64_t)page->n_layer_rows != exp_rows_u64) {
        return MK_ERR_BAD_HEADER;
    }
    if ((page->n_layer_rows > 0u && page->layers == NULL) ||
        (ple_el > 0u && page->ple_conv == NULL) ||
        (page->tok_hist == NULL) ||
        (nextn_el > 0u && page->last_h_nextn == NULL)) {
        return MK_ERR_INVALID_ARG;
    }
    if (page->ple_conv_len != ple_el || page->tok_hist_len != (size_t)page->envelope.n_pos ||
        page->last_h_nextn_len != nextn_el) {
        return MK_ERR_BAD_HEADER;
    }

    rows = (mk_mhsp_layer_row_t *)calloc(page->n_layer_rows > 0u ? page->n_layer_rows : 1u,
                                         sizeof(mk_mhsp_layer_row_t));
    if (rows == NULL) {
        return MK_ERR_ALLOC;
    }
    for (i = 0u; i < page->n_layer_rows; ++i) {
        const mk_mhsp_layer_t *l = &page->layers[i];
        uint8_t p = l->row.presence;
        rows[i] = l->row;
        st = mk_mhsp_validate_row(&page->header, &rows[i], page->envelope.n_pos);
        if (st != MK_OK) {
            free(rows);
            return st;
        }
        /* Fail closed on orphan K or V buffers as well as mismatched presence flags. */
        if (((p & MK_MHSP_PRESENCE_KV) != 0u) != (l->k_bytes != NULL) ||
            ((p & MK_MHSP_PRESENCE_KV) != 0u) != (l->v_bytes != NULL) ||
            ((p & MK_MHSP_PRESENCE_KV) != 0u && l->kv_bytes_len != kv_bytes) ||
            ((p & MK_MHSP_PRESENCE_INDEXER) != 0u) != (l->indexer_ring != NULL) ||
            ((p & MK_MHSP_PRESENCE_CONV) != 0u) != (l->gdn_conv_state != NULL) ||
            ((p & MK_MHSP_PRESENCE_GDN) != 0u) != (l->gdn_state != NULL)) {
            free(rows);
            return MK_ERR_BAD_HEADER;
        }
        if ((p & MK_MHSP_PRESENCE_KV) != 0u) {
            n_kv_rows += 1u;
        }
        if ((p & MK_MHSP_PRESENCE_GDN) != 0u) {
            if (l->gdn_state_len != state_el) {
                free(rows);
                return MK_ERR_BAD_HEADER;
            }
            n_gdn_rows += 1u;
        }
        if ((p & MK_MHSP_PRESENCE_CONV) != 0u && l->gdn_conv_len != conv_el) {
            free(rows);
            return MK_ERR_BAD_HEADER;
        }
        if ((p & MK_MHSP_PRESENCE_INDEXER) != 0u) {
            uint64_t f2[2];
            size_t pooled_el = 0u;
            f2[0] = (uint64_t)l->row.n_pool;
            f2[1] = (uint64_t)page->header.idx_hd;
            st = mk_checked_byte_len(f2, 2u, eff_page, &pooled_el);
            if (st != MK_OK || l->indexer_ring_len != ring_el ||
                l->indexer_pooled_len != pooled_el ||
                (pooled_el > 0u && l->indexer_pooled_keys == NULL)) {
                free(rows);
                return (st != MK_OK) ? st : MK_ERR_BAD_HEADER;
            }
        }
    }
    st = mk_mhsp_validate_table(&page->header, rows, page->n_layer_rows);
    free(rows);
    if (st != MK_OK) {
        return st;
    }

    /* Pre-validate aggregate wire AND expanded FP32 budgets BEFORE allocating payload buffers. */
    {
        size_t row_table_b = 0u, ple_b = 0u, tok_b = 0u, nextn_b = 0u;
        size_t kv_wire_pair = 0u, ring_b = 0u, conv_b = 0u, wire_sb = 0u;
        size_t wire_body = 0u, tail_b = 0u, pre_payload = 0u;
        uint64_t fp32_sb = 0u, exp_body = 0u;
        uint64_t f3[3];
        header_bytes = MK_HYBRID_ENVELOPE_BYTES + MK_MHSP_FIXED_HEADER_BYTES;
        f3[0] = (uint64_t)page->n_layer_rows; f3[1] = (uint64_t)MK_MHSP_LAYER_ROW_BYTES;
        st = mk_checked_byte_len(f3, 2u, eff_page, &row_table_b);
        if (st == MK_OK) {
            f3[0] = (uint64_t)ple_el; f3[1] = 4u;
            st = mk_checked_byte_len(f3, 2u, eff_page, &ple_b);
        }
        if (st == MK_OK) {
            f3[0] = (uint64_t)page->envelope.n_pos; f3[1] = 4u;
            st = mk_checked_byte_len(f3, 2u, eff_page, &tok_b);
        }
        if (st == MK_OK) {
            f3[0] = (uint64_t)nextn_el; f3[1] = 4u;
            st = mk_checked_byte_len(f3, 2u, eff_page, &nextn_b);
        }
        if (st == MK_OK) {
            f3[0] = 2u; f3[1] = (uint64_t)kv_bytes;
            st = mk_checked_byte_len(f3, 2u, eff_page, &kv_wire_pair);
        }
        if (st == MK_OK) {
            f3[0] = (uint64_t)ring_el; f3[1] = 4u;
            st = mk_checked_byte_len(f3, 2u, eff_page, &ring_b);
        }
        if (st == MK_OK) {
            f3[0] = (uint64_t)conv_el; f3[1] = 4u;
            st = mk_checked_byte_len(f3, 2u, eff_page, &conv_b);
        }
        if (st == MK_OK) {
            st = mk_hybrid_recurrent_encoded_len(state_el, quant, &wire_sb);
            if (st == MK_OK && wire_sb > eff_page) {
                st = MK_ERR_SIZE_LIMIT;
            }
        }
        if (st == MK_OK && !mk_mul_u64((uint64_t)state_el, 4u, &fp32_sb)) {
            st = MK_ERR_OVERFLOW;
        }
        if (st != MK_OK) {
            return st;
        }
        for (i = 0u; i < page->n_layer_rows; ++i) {
            uint8_t p = page->layers[i].row.presence;
            if ((p & MK_MHSP_PRESENCE_KV) != 0u) {
                if (!mk_add_size(wire_body, kv_wire_pair, &wire_body) ||
                    !mk_add_u64(exp_body, kv_fp32_pair_bytes, &exp_body)) {
                    return MK_ERR_OVERFLOW;
                }
            }
            if ((p & MK_MHSP_PRESENCE_INDEXER) != 0u) {
                size_t pool_b = 0u;
                f3[0] = (uint64_t)page->layers[i].row.n_pool;
                f3[1] = (uint64_t)page->header.idx_hd;
                f3[2] = 4u;
                st = mk_checked_byte_len(f3, 3u, eff_page, &pool_b);
                if (st != MK_OK) {
                    return st;
                }
                if (!mk_add_size(wire_body, ring_b, &wire_body) ||
                    !mk_add_size(wire_body, pool_b, &wire_body) ||
                    !mk_add_u64(exp_body, (uint64_t)ring_b, &exp_body) ||
                    !mk_add_u64(exp_body, (uint64_t)pool_b, &exp_body)) {
                    return MK_ERR_OVERFLOW;
                }
            }
            if ((p & MK_MHSP_PRESENCE_CONV) != 0u) {
                if (!mk_add_size(wire_body, conv_b, &wire_body) ||
                    !mk_add_u64(exp_body, (uint64_t)conv_b, &exp_body)) {
                    return MK_ERR_OVERFLOW;
                }
            }
            if ((p & MK_MHSP_PRESENCE_GDN) != 0u) {
                if (!mk_add_size(wire_body, wire_sb, &wire_body) ||
                    !mk_add_u64(exp_body, fp32_sb, &exp_body)) {
                    return MK_ERR_OVERFLOW;
                }
            }
        }
        if (!mk_add_size(ple_b, tok_b, &tail_b) ||
            !mk_add_size(tail_b, nextn_b, &tail_b) ||
            !mk_add_size(row_table_b, wire_body, &pre_payload) ||
            !mk_add_size(pre_payload, tail_b, &pre_payload) ||
            !mk_add_size(header_bytes, pre_payload, &total)) {
            return MK_ERR_OVERFLOW;
        }
        if (total > eff_page) {
            return MK_ERR_SIZE_LIMIT;
        }
        if (!mk_add_u64((uint64_t)header_bytes, (uint64_t)row_table_b, &expanded_total) ||
            !mk_add_u64(expanded_total, exp_body, &expanded_total) ||
            !mk_add_u64(expanded_total, (uint64_t)tail_b, &expanded_total)) {
            return MK_ERR_OVERFLOW;
        }
        if (expanded_total > (uint64_t)eff_decoded) {
            return MK_ERR_SIZE_LIMIT;
        }
        (void)n_gdn_rows;
        (void)n_kv_rows;
    }

    memset(&fh, 0, sizeof(fh));
    memset(&payload, 0, sizeof(payload));
    memset(&out, 0, sizeof(out));

    {
        const mk_mhsp_header_t *h = &page->header;
        uint32_t u32s[18];
        u32s[0]  = h->hidden;     u32s[1]  = h->n_layers;  u32s[2]  = h->n_qsa;
        u32s[3]  = h->n_gdn;      u32s[4]  = h->n_kv_heads; u32s[5] = h->head_dim;
        u32s[6]  = h->idx_hd;     u32s[7]  = h->idx_kpool; u32s[8]  = h->ple_index;
        u32s[9]  = h->hc;         u32s[10] = h->gdn_nk;    u32s[11] = h->gdn_nv;
        u32s[12] = h->gdn_dk;     u32s[13] = h->gdn_dv;    u32s[14] = h->gdn_dconv;
        u32s[15] = h->ple_conv_k; u32s[16] = h->ple_ngram; u32s[17] = h->vocab;
        for (i = 0u; i < 18u && st == MK_OK; ++i) {
            st = mk_buf_push_u32(&fh, u32s[i]);
        }
        if (st == MK_OK) st = mk_buf_push_u8(&fh, h->kv_type);
        if (st == MK_OK) st = mk_buf_push_u8(&fh, h->has_mtp);
        if (st == MK_OK) st = mk_buf_push_u8(&fh, h->enable_thinking);
        if (st == MK_OK) st = mk_buf_push_u8(&fh, h->reserved);
    }

    for (i = 0u; i < page->n_layer_rows && st == MK_OK; ++i) {
        const mk_mhsp_layer_row_t *r = &page->layers[i].row;
        st = mk_buf_push_u16(&payload, r->layer_id);
        if (st == MK_OK) st = mk_buf_push_u8(&payload, r->layer_type);
        if (st == MK_OK) st = mk_buf_push_u8(&payload, r->presence);
        if (st == MK_OK) st = mk_buf_push_u32(&payload, r->pool_stride);
        if (st == MK_OK) st = mk_buf_push_u32(&payload, r->n_pool);
        if (st == MK_OK) st = mk_buf_push_u32(&payload, r->reserved);
    }
    for (i = 0u; i < page->n_layer_rows && st == MK_OK; ++i) {
        const mk_mhsp_layer_t *l = &page->layers[i];
        if ((l->row.presence & MK_MHSP_PRESENCE_KV) != 0u) {
            st = mk_hybrid_kv_validate_finite(l->k_bytes, kv_bytes, page->header.kv_type,
                                              page->envelope.n_pos, page->header.n_kv_heads,
                                              page->header.head_dim);
            if (st == MK_OK) {
                st = mk_hybrid_kv_validate_finite(l->v_bytes, kv_bytes, page->header.kv_type,
                                                  page->envelope.n_pos, page->header.n_kv_heads,
                                                  page->header.head_dim);
            }
            if (st == MK_OK) st = mk_buf_push_bytes(&payload, l->k_bytes, kv_bytes);
            if (st == MK_OK) st = mk_buf_push_bytes(&payload, l->v_bytes, kv_bytes);
        }
    }
    for (i = 0u; i < page->n_layer_rows && st == MK_OK; ++i) {
        const mk_mhsp_layer_t *l = &page->layers[i];
        if ((l->row.presence & MK_MHSP_PRESENCE_INDEXER) != 0u) {
            st = mk_buf_push_f32_slice(&payload, l->indexer_ring, l->indexer_ring_len);
            if (st == MK_OK) {
                st = mk_buf_push_f32_slice(&payload, l->indexer_pooled_keys, l->indexer_pooled_len);
            }
        }
    }
    for (i = 0u; i < page->n_layer_rows && st == MK_OK; ++i) {
        const mk_mhsp_layer_t *l = &page->layers[i];
        if ((l->row.presence & MK_MHSP_PRESENCE_CONV) != 0u) {
            st = mk_buf_push_f32_slice(&payload, l->gdn_conv_state, l->gdn_conv_len);
        }
        if (st == MK_OK && (l->row.presence & MK_MHSP_PRESENCE_GDN) != 0u) {
            st = mk_buf_push_recurrent(&payload, l->gdn_state, l->gdn_state_len, quant);
        }
    }
    if (st == MK_OK) st = mk_buf_push_f32_slice(&payload, page->ple_conv, page->ple_conv_len);
    {
        mk_sha256_ctx_t tok_ctx;
        uint8_t tok_sha[MK_SHA256_BYTES];
        mk_sha256_init(&tok_ctx);
        for (i = 0u; i < page->tok_hist_len && st == MK_OK; ++i) {
            int32_t tok = page->tok_hist[i];
            uint8_t le[4];
            if (tok < 0 || (uint64_t)(uint32_t)tok >= (uint64_t)page->header.vocab) {
                st = MK_ERR_BAD_HEADER;
                break;
            }
            mk_write_i32_le(le, tok);
            mk_sha256_update(&tok_ctx, le, 4u);
            st = mk_buf_push_bytes(&payload, le, 4u);
        }
        if (st == MK_OK) {
            mk_sha256_final(&tok_ctx, tok_sha);
            if (!mk_ct_eq(tok_sha, page->envelope.prefix_token_sha256, MK_SHA256_BYTES)) {
                st = MK_ERR_DIGEST_MISMATCH;
            }
        }
    }
    if (st == MK_OK) st = mk_buf_push_f32_slice(&payload, page->last_h_nextn, page->last_h_nextn_len);

    if (st == MK_OK) {
        if (!mk_add_size(MK_HYBRID_ENVELOPE_BYTES, fh.len, &header_bytes) ||
            !mk_add_size(header_bytes, payload.len, &total)) {
            st = MK_ERR_OVERFLOW;
        } else if (total > eff_page) {
            st = MK_ERR_SIZE_LIMIT;
        }
    }
    if (st == MK_OK) {
        uint64_t exp_t = (uint64_t)total;
        if (n_gdn_rows > 0u) {
            size_t fp32_sb = 0u, wire_sb = 0u;
            uint64_t f2[2];
            f2[0] = (uint64_t)state_el; f2[1] = 4u;
            st = mk_checked_byte_len(f2, 2u, eff_decoded, &fp32_sb);
            if (st == MK_OK) st = mk_hybrid_recurrent_encoded_len(state_el, quant, &wire_sb);
            if (st == MK_OK) {
                size_t delta = (fp32_sb > wire_sb) ? (fp32_sb - wire_sb) : 0u;
                uint64_t extra = 0u;
                if (!mk_mul_u64((uint64_t)delta, (uint64_t)n_gdn_rows, &extra) ||
                    !mk_add_u64(exp_t, extra, &exp_t)) {
                    st = MK_ERR_OVERFLOW;
                }
            }
        }
        if (st == MK_OK && n_kv_rows > 0u) {
            uint64_t wire_kv_pair = 0u, kv_delta = 0u, extra = 0u;
            if (!mk_mul_u64(2u, (uint64_t)kv_bytes, &wire_kv_pair)) {
                st = MK_ERR_OVERFLOW;
            } else {
                kv_delta = ((uint64_t)kv_fp32_pair_bytes > wire_kv_pair)
                               ? ((uint64_t)kv_fp32_pair_bytes - wire_kv_pair)
                               : 0u;
                if (!mk_mul_u64(kv_delta, (uint64_t)n_kv_rows, &extra) ||
                    !mk_add_u64(exp_t, extra, &exp_t)) {
                    st = MK_ERR_OVERFLOW;
                }
            }
        }
        if (st == MK_OK) {
            if (exp_t > (uint64_t)eff_decoded) {
                st = MK_ERR_SIZE_LIMIT;
            } else {
                expanded_total = exp_t;
                (void)expanded_total;
            }
        }
    }
    if (st == MK_OK) {
        env = page->envelope;
        memcpy(env.magic, "MHSP", 4u);
        env.version = mk_hybrid_quant_version(quant);
        env.flags = mk_hybrid_quant_flags(quant);
        env.header_bytes = (uint32_t)header_bytes;
        env.payload_bytes = (uint32_t)payload.len;
        st = mk_hybrid_envelope_encode_into(&env, &out);
        if (st == MK_OK) st = mk_buf_push_bytes(&out, fh.data, fh.len);
        if (st == MK_OK) st = mk_buf_push_bytes(&out, payload.data, payload.len);
    }

    free(fh.data);
    free(payload.data);
    if (st != MK_OK) {
        free(out.data);
        return st;
    }
    *out_bytes = out.data;
    *out_len = out.len;
    return MK_OK;
}

/* ----------------------------------------------------------------------------
 * CHSP v1 / v2 (Cascade 3) Codec
 * -------------------------------------------------------------------------- */

static mk_status_t mk_chsp_validate_metadata(
    const uint8_t *pc, uint16_t pc_len,
    const uint8_t *lp, uint16_t lp_len,
    uint32_t n_mamba, uint32_t n_attn) {
    size_t i;
    for (i = 0u; i < (size_t)pc_len; ++i) {
        if (pc[i] < 0x20u || pc[i] > 0x7Eu) {
            return MK_ERR_BAD_HEADER;
        }
    }
    if (lp_len > 0u) {
        uint32_t cnt_m = 0u, cnt_a = 0u;
        for (i = 0u; i < (size_t)lp_len; ++i) {
            uint8_t c = lp[i];
            if (c == 'M') {
                cnt_m += 1u;
            } else if (c == 'A' || c == '*') {
                cnt_a += 1u;
            } else if (c == 'E' || c == '-') {
                /* MoE / MLP layer marker */
            } else {
                return MK_ERR_BAD_HEADER;
            }
        }
        if (cnt_m != n_mamba || cnt_a != n_attn) {
            return MK_ERR_BAD_HEADER;
        }
    }
    return MK_OK;
}

static mk_status_t mk_chsp_geometry(
    const mk_chsp_header_t *h, uint32_t n_pos,
    size_t max_page_bytes,
    uint64_t *out_conv_el, uint64_t *out_ssm_el,
    size_t *out_attn_tensor_bytes, uint64_t *out_attn_fp32_pair_bytes) {
    uint64_t groups = 0u, conv_dim = 0u;
    uint64_t f4[4];
    mk_status_t st;

    if (h->last_hidden_valid != 1u || h->hidden == 0u || h->head_dim == 0u ||
        h->n_kv_heads == 0u || h->ssm_conv_kernel == 0u) {
        return MK_ERR_BAD_HEADER;
    }
    if (h->n_mamba > 65536u || h->n_attn > 65536u) {
        return MK_ERR_BAD_HEADER;
    }
    if (h->rope_dim != 0u && ((h->rope_dim % 2u) != 0u || h->rope_dim > h->head_dim)) {
        return MK_ERR_BAD_HEADER;
    }
    if (h->n_mamba > 0u) {
        uint64_t expected_inner = 0u;
        if (h->ssm_n_heads == 0u || h->ssm_head_dim == 0u || h->ssm_state_size == 0u) {
            return MK_ERR_BAD_HEADER;
        }
        if (!mk_mul_u64((uint64_t)h->ssm_n_heads, (uint64_t)h->ssm_head_dim, &expected_inner) ||
            expected_inner != (uint64_t)h->ssm_inner_size) {
            return MK_ERR_BAD_HEADER;
        }
    }
    if (h->kv_type != MK_HYBRID_KV_F16 && h->kv_type != MK_HYBRID_KV_Q8_0) {
        return MK_ERR_BAD_QUANT;
    }
    st = mk_hybrid_kv_tensor_bytes_bounded(h->kv_type, n_pos, h->n_kv_heads, h->head_dim,
                                           max_page_bytes, out_attn_tensor_bytes);
    if (st != MK_OK) {
        return st;
    }
    f4[0] = 8u;
    f4[1] = (uint64_t)n_pos;
    f4[2] = (uint64_t)h->n_kv_heads;
    f4[3] = (uint64_t)h->head_dim;
    st = mk_checked_mul_u64_arr(f4, 4u, out_attn_fp32_pair_bytes);
    if (st != MK_OK) {
        return st;
    }
    if (!mk_mul_u64((uint64_t)h->ssm_n_groups, (uint64_t)h->ssm_state_size, &groups) ||
        !mk_mul_u64(groups, 2u, &groups) ||
        !mk_add_u64((uint64_t)h->ssm_inner_size, groups, &conv_dim)) {
        return MK_ERR_OVERFLOW;
    }
    f4[0] = (uint64_t)(h->ssm_conv_kernel - 1u);
    f4[1] = conv_dim;
    st = mk_checked_mul_u64_arr(f4, 2u, out_conv_el);
    if (st != MK_OK) {
        return st;
    }
    f4[0] = (uint64_t)h->ssm_n_heads;
    f4[1] = (uint64_t)h->ssm_head_dim;
    f4[2] = (uint64_t)h->ssm_state_size;
    return mk_checked_mul_u64_arr(f4, 3u, out_ssm_el);
}

MK_API void mk_chsp_page_free(mk_chsp_page_t *page) {
    size_t i;
    if (page == NULL) {
        return;
    }
    free(page->header.position_contract);
    free(page->header.layer_pattern);
    if (page->mamba_layers != NULL) {
        for (i = 0u; i < page->n_mamba_layers; ++i) {
            free(page->mamba_layers[i].conv_state);
            free(page->mamba_layers[i].ssm_state);
        }
        free(page->mamba_layers);
    }
    if (page->attn_layers != NULL) {
        for (i = 0u; i < page->n_attn_layers; ++i) {
            free(page->attn_layers[i].k_bytes);
            free(page->attn_layers[i].v_bytes);
        }
        free(page->attn_layers);
    }
    free(page->last_hidden);
    memset(page, 0, sizeof(*page));
}

MK_API mk_status_t mk_chsp_decode_bounded(
    const uint8_t *data, size_t len, size_t max_page_bytes, size_t max_decoded_bytes,
    mk_chsp_page_t *out) {
    mk_hybrid_envelope_t env;
    mk_chsp_header_t h;
    const uint8_t *fh;
    const uint8_t *payload;
    size_t fh_len, payload_len;
    size_t eff_page = 0u, eff_decoded = 0u;
    uint64_t conv_el_u64 = 0u, ssm_el_u64 = 0u, attn_fp32_pair_bytes = 0u;
    size_t conv_el = 0u, ssm_el = 0u, attn_bytes = 0u;
    size_t conv_bytes = 0u, ssm_bytes = 0u, mamba_layer_b = 0u;
    size_t total_mamba = 0u, total_attn = 0u, last_hidden_b = 0u, exp_payload = 0u;
    uint64_t exp_mamba_el = 0u, exp_mamba_layer = 0u, exp_total_mamba = 0u, exp_total_attn = 0u, exp_total = 0u;
    uint64_t last_hidden_u64 = 0u;
    uint64_t f3[3];
    size_t pos = 0u;
    size_t i;
    mk_status_t st;

    if (out != NULL) {
        memset(out, 0, sizeof(*out));
    }
    if (data == NULL || out == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    st = mk_resolve_effective_limits(max_page_bytes, max_decoded_bytes, &eff_page, &eff_decoded);
    if (st != MK_OK) {
        return st;
    }
    if (len < 4u) {
        return MK_ERR_TRUNCATED;
    }
    if (memcmp(data, "CHSP", 4u) != 0) {
        return MK_ERR_BAD_MAGIC;
    }
    st = mk_hybrid_envelope_decode_bounded(data, len, eff_page, &env);
    if (st != MK_OK) {
        return st;
    }
    fh_len = (size_t)env.header_bytes - MK_HYBRID_ENVELOPE_BYTES;
    if (fh_len < MK_CHSP_FIXED_HEADER_BYTES) {
        return MK_ERR_TRUNCATED;
    }
    fh = data + MK_HYBRID_ENVELOPE_BYTES;
    payload = data + env.header_bytes;
    payload_len = (size_t)env.payload_bytes;

    memset(&h, 0, sizeof(h));
    h.hidden                = mk_read_u32_le(fh + 0u);
    h.n_mamba               = mk_read_u32_le(fh + 4u);
    h.n_attn                = mk_read_u32_le(fh + 8u);
    h.n_heads               = mk_read_u32_le(fh + 12u);
    h.n_kv_heads            = mk_read_u32_le(fh + 16u);
    h.head_dim              = mk_read_u32_le(fh + 20u);
    h.rope_dim              = mk_read_u32_le(fh + 24u);
    h.ssm_conv_kernel       = mk_read_u32_le(fh + 28u);
    h.ssm_inner_size        = mk_read_u32_le(fh + 32u);
    h.ssm_n_groups          = mk_read_u32_le(fh + 36u);
    h.ssm_state_size        = mk_read_u32_le(fh + 40u);
    h.ssm_n_heads           = mk_read_u32_le(fh + 44u);
    h.ssm_head_dim          = mk_read_u32_le(fh + 48u);
    h.kv_type               = fh[52u];
    h.last_hidden_valid     = fh[53u];
    h.position_contract_len = mk_read_u16_le(fh + 54u);
    h.layer_pattern_len     = mk_read_u16_le(fh + 56u);

    {
        size_t need_fh = MK_CHSP_FIXED_HEADER_BYTES +
                         (size_t)h.position_contract_len +
                         (size_t)h.layer_pattern_len;
        if (need_fh != fh_len) {
            return (need_fh > fh_len) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
        }
    }
    st = mk_chsp_validate_metadata(
        fh + MK_CHSP_FIXED_HEADER_BYTES, h.position_contract_len,
        fh + MK_CHSP_FIXED_HEADER_BYTES + h.position_contract_len, h.layer_pattern_len,
        h.n_mamba, h.n_attn);
    if (st != MK_OK) {
        return st;
    }
    st = mk_chsp_geometry(&h, env.n_pos, eff_page,
                          &conv_el_u64, &ssm_el_u64, &attn_bytes, &attn_fp32_pair_bytes);
    if (st != MK_OK) {
        return st;
    }

    /* Full-page expanded FP32 accounting BEFORE decoded-limit rejection or wire-truncation short-circuit. */
    if (!mk_add_u64(conv_el_u64, ssm_el_u64, &exp_mamba_el) ||
        !mk_mul_u64(exp_mamba_el, 4u, &exp_mamba_layer) ||
        !mk_mul_u64((uint64_t)h.n_mamba, exp_mamba_layer, &exp_total_mamba) ||
        !mk_mul_u64((uint64_t)h.n_attn, attn_fp32_pair_bytes, &exp_total_attn) ||
        !mk_mul_u64((uint64_t)h.hidden, 4u, &last_hidden_u64) ||
        !mk_add_u64((uint64_t)env.header_bytes, exp_total_mamba, &exp_total) ||
        !mk_add_u64(exp_total, exp_total_attn, &exp_total) ||
        !mk_add_u64(exp_total, last_hidden_u64, &exp_total)) {
        return MK_ERR_OVERFLOW;
    }
    if (exp_total > (uint64_t)eff_decoded) {
        return MK_ERR_SIZE_LIMIT;
    }
    if (conv_el_u64 > (uint64_t)SIZE_MAX || ssm_el_u64 > (uint64_t)SIZE_MAX) {
        return MK_ERR_OVERFLOW;
    }
    conv_el = (size_t)conv_el_u64;
    ssm_el = (size_t)ssm_el_u64;

    /* Validate exact wire payload length. */
    f3[0] = (uint64_t)conv_el; f3[1] = 4u;
    st = mk_checked_byte_len(f3, 2u, eff_page, &conv_bytes);
    if (st == MK_OK) st = mk_hybrid_recurrent_encoded_len(ssm_el, env.recurrent_quant, &ssm_bytes);
    if (st == MK_OK && ssm_bytes > eff_page) {
        st = MK_ERR_SIZE_LIMIT;
    }
    if (st == MK_OK && !mk_add_size(conv_bytes, ssm_bytes, &mamba_layer_b)) {
        st = MK_ERR_OVERFLOW;
    }
    if (st == MK_OK) {
        f3[0] = (uint64_t)h.n_mamba; f3[1] = (uint64_t)mamba_layer_b;
        st = mk_checked_byte_len(f3, 2u, eff_page, &total_mamba);
    }
    if (st == MK_OK) {
        f3[0] = (uint64_t)h.n_attn; f3[1] = 2u; f3[2] = (uint64_t)attn_bytes;
        st = mk_checked_byte_len(f3, 3u, eff_page, &total_attn);
    }
    if (st == MK_OK) {
        f3[0] = (uint64_t)h.hidden; f3[1] = 4u;
        st = mk_checked_byte_len(f3, 2u, eff_page, &last_hidden_b);
    }
    if (st != MK_OK) {
        return st;
    }
    if (!mk_add_size(total_mamba, total_attn, &exp_payload) ||
        !mk_add_size(exp_payload, last_hidden_b, &exp_payload)) {
        return MK_ERR_OVERFLOW;
    }
    if (exp_payload != payload_len) {
        return (exp_payload > payload_len) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
    }

    out->envelope = env;
    out->header = h;
    if (h.position_contract_len > 0u) {
        out->header.position_contract = (uint8_t *)malloc((size_t)h.position_contract_len + 1u);
        if (out->header.position_contract == NULL) {
            mk_chsp_page_free(out);
            return MK_ERR_ALLOC;
        }
        memcpy(out->header.position_contract, fh + MK_CHSP_FIXED_HEADER_BYTES,
               h.position_contract_len);
        out->header.position_contract[h.position_contract_len] = 0u;
    }
    if (h.layer_pattern_len > 0u) {
        out->header.layer_pattern = (uint8_t *)malloc((size_t)h.layer_pattern_len + 1u);
        if (out->header.layer_pattern == NULL) {
            mk_chsp_page_free(out);
            return MK_ERR_ALLOC;
        }
        memcpy(out->header.layer_pattern,
               fh + MK_CHSP_FIXED_HEADER_BYTES + h.position_contract_len,
               h.layer_pattern_len);
        out->header.layer_pattern[h.layer_pattern_len] = 0u;
    }

    out->n_mamba_layers = (size_t)h.n_mamba;
    out->mamba_layers = (mk_chsp_mamba_layer_t *)calloc(
        out->n_mamba_layers > 0u ? out->n_mamba_layers : 1u, sizeof(mk_chsp_mamba_layer_t));
    out->n_attn_layers = (size_t)h.n_attn;
    out->attn_layers = (mk_chsp_attn_layer_t *)calloc(
        out->n_attn_layers > 0u ? out->n_attn_layers : 1u, sizeof(mk_chsp_attn_layer_t));
    if (out->mamba_layers == NULL || out->attn_layers == NULL) {
        mk_chsp_page_free(out);
        return MK_ERR_ALLOC;
    }

    for (i = 0u; i < out->n_mamba_layers; ++i) {
        float *ssm_f32;
        st = mk_read_f32_alloc(payload, payload_len, &pos, conv_el,
                               &out->mamba_layers[i].conv_state);
        if (st != MK_OK) {
            mk_chsp_page_free(out);
            return st;
        }
        out->mamba_layers[i].conv_len = conv_el;

        ssm_f32 = (float *)malloc((ssm_el > 0u ? ssm_el : 1u) * sizeof(float));
        if (ssm_f32 == NULL) {
            mk_chsp_page_free(out);
            return MK_ERR_ALLOC;
        }
        st = mk_hybrid_recurrent_decode(payload + pos, ssm_bytes, ssm_el,
                                        env.recurrent_quant, ssm_f32);
        if (st != MK_OK) {
            free(ssm_f32);
            mk_chsp_page_free(out);
            return st;
        }
        pos += ssm_bytes;
        out->mamba_layers[i].ssm_state = ssm_f32;
        out->mamba_layers[i].ssm_len = ssm_el;
    }

    for (i = 0u; i < out->n_attn_layers; ++i) {
        uint8_t *kb = (uint8_t *)malloc(attn_bytes > 0u ? attn_bytes : 1u);
        uint8_t *vb = (uint8_t *)malloc(attn_bytes > 0u ? attn_bytes : 1u);
        if (kb == NULL || vb == NULL) {
            free(kb);
            free(vb);
            mk_chsp_page_free(out);
            return MK_ERR_ALLOC;
        }
        memcpy(kb, payload + pos, attn_bytes);
        pos += attn_bytes;
        memcpy(vb, payload + pos, attn_bytes);
        pos += attn_bytes;
        out->attn_layers[i].k_bytes = kb;
        out->attn_layers[i].v_bytes = vb;
        out->attn_layers[i].kv_bytes_len = attn_bytes;

        st = mk_hybrid_kv_validate_finite(kb, attn_bytes, h.kv_type,
                                          env.n_pos, h.n_kv_heads, h.head_dim);
        if (st == MK_OK) {
            st = mk_hybrid_kv_validate_finite(vb, attn_bytes, h.kv_type,
                                              env.n_pos, h.n_kv_heads, h.head_dim);
        }
        if (st != MK_OK) {
            mk_chsp_page_free(out);
            return st;
        }
    }

    st = mk_read_f32_alloc(payload, payload_len, &pos, (size_t)h.hidden, &out->last_hidden);
    if (st != MK_OK) {
        mk_chsp_page_free(out);
        return st;
    }
    out->last_hidden_len = (size_t)h.hidden;

    if (pos != payload_len) {
        mk_chsp_page_free(out);
        return MK_ERR_TRAILING_BYTES;
    }
    return MK_OK;
}

MK_API mk_status_t mk_chsp_decode(const uint8_t *data, size_t len, mk_chsp_page_t *out) {
    return mk_chsp_decode_bounded(data, len, 0u, 0u, out);
}

MK_API mk_status_t mk_chsp_encode(
    const mk_chsp_page_t *page, mk_hybrid_recurrent_quant_t quant,
    uint8_t **out_bytes, size_t *out_len) {
    size_t eff_page = 0u, eff_decoded = 0u;
    uint64_t conv_el_u64 = 0u, ssm_el_u64 = 0u, attn_fp32_pair_bytes = 0u;
    size_t conv_el = 0u, ssm_el = 0u, attn_bytes = 0u;
    mk_buf_t fh, payload, out;
    mk_hybrid_envelope_t env;
    size_t header_bytes = 0u, total = 0u, last_hidden_b = 0u;
    uint64_t exp_mamba_el = 0u, exp_mamba_layer = 0u, exp_total_mamba = 0u;
    uint64_t exp_total_attn = 0u, exp_total = 0u;
    uint64_t f3[3];
    size_t i;
    mk_status_t st;

    if (out_bytes != NULL) { *out_bytes = NULL; }
    if (out_len != NULL) { *out_len = 0u; }
    if (page == NULL || out_bytes == NULL || out_len == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (!mk_hybrid_quant_is_valid(quant)) {
        return MK_ERR_BAD_QUANT;
    }
    st = mk_resolve_effective_limits(0u, 0u, &eff_page, &eff_decoded);
    if (st != MK_OK) {
        return st;
    }

    if (page->envelope.n_pos == 0u || page->envelope.tmax == 0u ||
        page->envelope.n_pos > page->envelope.tmax) {
        return MK_ERR_BAD_HEADER;
    }
    if ((page->n_mamba_layers > 0u && page->mamba_layers == NULL) ||
        (page->n_attn_layers > 0u && page->attn_layers == NULL) ||
        (page->last_hidden == NULL) ||
        (page->header.position_contract_len > 0u && page->header.position_contract == NULL) ||
        (page->header.layer_pattern_len > 0u && page->header.layer_pattern == NULL)) {
        return MK_ERR_INVALID_ARG;
    }
    st = mk_chsp_validate_metadata(
        page->header.position_contract, page->header.position_contract_len,
        page->header.layer_pattern, page->header.layer_pattern_len,
        page->header.n_mamba, page->header.n_attn);
    if (st != MK_OK) {
        return st;
    }
    st = mk_chsp_geometry(&page->header, page->envelope.n_pos, eff_page,
                          &conv_el_u64, &ssm_el_u64,
                          &attn_bytes, &attn_fp32_pair_bytes);
    if (st != MK_OK) {
        return st;
    }
    if (conv_el_u64 > (uint64_t)SIZE_MAX || ssm_el_u64 > (uint64_t)SIZE_MAX) {
        return MK_ERR_OVERFLOW;
    }
    conv_el = (size_t)conv_el_u64;
    ssm_el = (size_t)ssm_el_u64;
    if (page->n_mamba_layers != (size_t)page->header.n_mamba ||
        page->n_attn_layers != (size_t)page->header.n_attn ||
        page->last_hidden_len != (size_t)page->header.hidden) {
        return MK_ERR_BAD_HEADER;
    }

    /* Pre-validate aggregate wire AND expanded FP32 budgets BEFORE allocating payload buffers. */
    {
        size_t conv_b = 0u, ssm_b = 0u, mamba_layer_w = 0u;
        size_t total_mamba_w = 0u, total_attn_w = 0u, pre_payload = 0u;
        size_t fh_len_pre = MK_CHSP_FIXED_HEADER_BYTES
                            + (size_t)page->header.position_contract_len
                            + (size_t)page->header.layer_pattern_len;
        if (!mk_add_size(MK_HYBRID_ENVELOPE_BYTES, fh_len_pre, &header_bytes)) {
            return MK_ERR_OVERFLOW;
        }
        f3[0] = (uint64_t)conv_el; f3[1] = 4u;
        st = mk_checked_byte_len(f3, 2u, eff_page, &conv_b);
        if (st == MK_OK) {
            st = mk_hybrid_recurrent_encoded_len(ssm_el, quant, &ssm_b);
            if (st == MK_OK && ssm_b > eff_page) {
                st = MK_ERR_SIZE_LIMIT;
            }
        }
        if (st == MK_OK && !mk_add_size(conv_b, ssm_b, &mamba_layer_w)) {
            st = MK_ERR_OVERFLOW;
        }
        if (st == MK_OK) {
            f3[0] = (uint64_t)page->header.n_mamba; f3[1] = (uint64_t)mamba_layer_w;
            st = mk_checked_byte_len(f3, 2u, eff_page, &total_mamba_w);
        }
        if (st == MK_OK) {
            f3[0] = (uint64_t)page->header.n_attn; f3[1] = 2u; f3[2] = (uint64_t)attn_bytes;
            st = mk_checked_byte_len(f3, 3u, eff_page, &total_attn_w);
        }
        if (st == MK_OK) {
            f3[0] = (uint64_t)page->header.hidden; f3[1] = 4u;
            st = mk_checked_byte_len(f3, 2u, eff_page, &last_hidden_b);
        }
        if (st == MK_OK) {
            if (!mk_add_size(total_mamba_w, total_attn_w, &pre_payload) ||
                !mk_add_size(pre_payload, last_hidden_b, &pre_payload) ||
                !mk_add_size(header_bytes, pre_payload, &total)) {
                st = MK_ERR_OVERFLOW;
            } else if (total > eff_page) {
                st = MK_ERR_SIZE_LIMIT;
            }
        }
        if (st == MK_OK) {
            if (!mk_add_u64(conv_el_u64, ssm_el_u64, &exp_mamba_el) ||
                !mk_mul_u64(exp_mamba_el, 4u, &exp_mamba_layer) ||
                !mk_mul_u64((uint64_t)page->header.n_mamba, exp_mamba_layer, &exp_total_mamba) ||
                !mk_mul_u64((uint64_t)page->header.n_attn, attn_fp32_pair_bytes, &exp_total_attn) ||
                !mk_add_u64((uint64_t)header_bytes, exp_total_mamba, &exp_total) ||
                !mk_add_u64(exp_total, exp_total_attn, &exp_total) ||
                !mk_add_u64(exp_total, (uint64_t)last_hidden_b, &exp_total)) {
                st = MK_ERR_OVERFLOW;
            } else if (exp_total > (uint64_t)eff_decoded) {
                st = MK_ERR_SIZE_LIMIT;
            }
        }
        if (st != MK_OK) {
            return st;
        }
    }

    memset(&fh, 0, sizeof(fh));
    memset(&payload, 0, sizeof(payload));
    memset(&out, 0, sizeof(out));

    {
        const mk_chsp_header_t *h = &page->header;
        uint32_t u32s[13];
        u32s[0]  = h->hidden;          u32s[1]  = h->n_mamba;
        u32s[2]  = h->n_attn;          u32s[3]  = h->n_heads;
        u32s[4]  = h->n_kv_heads;      u32s[5]  = h->head_dim;
        u32s[6]  = h->rope_dim;        u32s[7]  = h->ssm_conv_kernel;
        u32s[8]  = h->ssm_inner_size;  u32s[9]  = h->ssm_n_groups;
        u32s[10] = h->ssm_state_size;  u32s[11] = h->ssm_n_heads;
        u32s[12] = h->ssm_head_dim;
        for (i = 0u; i < 13u && st == MK_OK; ++i) {
            st = mk_buf_push_u32(&fh, u32s[i]);
        }
        if (st == MK_OK) st = mk_buf_push_u8(&fh, h->kv_type);
        if (st == MK_OK) st = mk_buf_push_u8(&fh, h->last_hidden_valid);
        if (st == MK_OK) st = mk_buf_push_u16(&fh, h->position_contract_len);
        if (st == MK_OK) st = mk_buf_push_u16(&fh, h->layer_pattern_len);
        if (st == MK_OK) st = mk_buf_push_bytes(&fh, h->position_contract, h->position_contract_len);
        if (st == MK_OK) st = mk_buf_push_bytes(&fh, h->layer_pattern, h->layer_pattern_len);
    }

    for (i = 0u; i < page->n_mamba_layers && st == MK_OK; ++i) {
        const mk_chsp_mamba_layer_t *ml = &page->mamba_layers[i];
        if (ml->conv_len != conv_el || ml->ssm_len != ssm_el) {
            st = MK_ERR_BAD_HEADER;
            break;
        }
        st = mk_buf_push_f32_slice(&payload, ml->conv_state, conv_el);
        if (st == MK_OK) {
            st = mk_buf_push_recurrent(&payload, ml->ssm_state, ssm_el, quant);
        }
    }
    for (i = 0u; i < page->n_attn_layers && st == MK_OK; ++i) {
        const mk_chsp_attn_layer_t *al = &page->attn_layers[i];
        if (al->kv_bytes_len != attn_bytes || al->k_bytes == NULL || al->v_bytes == NULL) {
            st = MK_ERR_BAD_HEADER;
            break;
        }
        st = mk_hybrid_kv_validate_finite(al->k_bytes, attn_bytes, page->header.kv_type,
                                          page->envelope.n_pos, page->header.n_kv_heads,
                                          page->header.head_dim);
        if (st == MK_OK) {
            st = mk_hybrid_kv_validate_finite(al->v_bytes, attn_bytes, page->header.kv_type,
                                              page->envelope.n_pos, page->header.n_kv_heads,
                                              page->header.head_dim);
        }
        if (st == MK_OK) st = mk_buf_push_bytes(&payload, al->k_bytes, attn_bytes);
        if (st == MK_OK) st = mk_buf_push_bytes(&payload, al->v_bytes, attn_bytes);
    }
    if (st == MK_OK) {
        st = mk_buf_push_f32_slice(&payload, page->last_hidden, page->last_hidden_len);
    }

    if (st == MK_OK) {
        if (!mk_add_size(MK_HYBRID_ENVELOPE_BYTES, fh.len, &header_bytes) ||
            !mk_add_size(header_bytes, payload.len, &total)) {
            st = MK_ERR_OVERFLOW;
        } else if (total > eff_page) {
            st = MK_ERR_SIZE_LIMIT;
        }
    }
    if (st == MK_OK) {
        if (!mk_add_u64(conv_el_u64, ssm_el_u64, &exp_mamba_el) ||
            !mk_mul_u64(exp_mamba_el, 4u, &exp_mamba_layer) ||
            !mk_mul_u64((uint64_t)page->header.n_mamba, exp_mamba_layer, &exp_total_mamba) ||
            !mk_mul_u64((uint64_t)page->header.n_attn, attn_fp32_pair_bytes, &exp_total_attn) ||
            !mk_add_u64((uint64_t)header_bytes, exp_total_mamba, &exp_total) ||
            !mk_add_u64(exp_total, exp_total_attn, &exp_total) ||
            !mk_add_u64(exp_total, (uint64_t)last_hidden_b, &exp_total)) {
            st = MK_ERR_OVERFLOW;
        } else if (exp_total > (uint64_t)eff_decoded) {
            st = MK_ERR_SIZE_LIMIT;
        }
    }

    if (st == MK_OK) {
        env = page->envelope;
        memcpy(env.magic, "CHSP", 4u);
        env.version = mk_hybrid_quant_version(quant);
        env.flags = mk_hybrid_quant_flags(quant);
        env.header_bytes = (uint32_t)header_bytes;
        env.payload_bytes = (uint32_t)payload.len;
        st = mk_hybrid_envelope_encode_into(&env, &out);
        if (st == MK_OK) st = mk_buf_push_bytes(&out, fh.data, fh.len);
        if (st == MK_OK) st = mk_buf_push_bytes(&out, payload.data, payload.len);
    }

    free(fh.data);
    free(payload.data);
    if (st != MK_OK) {
        free(out.data);
        return st;
    }
    *out_bytes = out.data;
    *out_len = out.len;
    return MK_OK;
}

/* ----------------------------------------------------------------------------
 * FP64-Accumulated RoPE Position Rebasing
 * -------------------------------------------------------------------------- */

MK_API mk_status_t mk_rope_rebase_keys_f32_checked(
    float *keys, size_t keys_len, size_t n_vecs, int64_t delta_pos,
    const mk_rope_params_t *params) {
    size_t head_dim, rope_dim, pairs, v, j;
    uint64_t need_el = 0u;
    double denom, dp;
    double *cos_tbl;
    double *sin_tbl;

    if (params == NULL || (keys == NULL && n_vecs > 0u)) {
        return MK_ERR_INVALID_ARG;
    }
    if (params->style != MK_ROPE_PROPORTIONAL &&
        params->style != MK_ROPE_NEOX &&
        params->style != MK_ROPE_NORM &&
        params->style != MK_ROPE_NONE) {
        return MK_ERR_INVALID_ARG;
    }
    head_dim = params->head_dim;
    rope_dim = params->rope_dim;

    if (head_dim == 0u || head_dim > MK_ROPE_MAX_HEAD_DIM || (head_dim % 2u) != 0u) {
        return MK_ERR_BAD_HEADER;
    }
    if (delta_pos < -MK_ROPE_MAX_DELTA_POS || delta_pos > MK_ROPE_MAX_DELTA_POS) {
        return MK_ERR_BAD_HEADER;
    }
    if (!mk_mul_u64((uint64_t)n_vecs, (uint64_t)head_dim, &need_el) ||
        need_el > (uint64_t)(SIZE_MAX / sizeof(float))) {
        return MK_ERR_OVERFLOW;
    }
    if ((size_t)need_el > keys_len) {
        return MK_ERR_BUFFER_TOO_SMALL;
    }
    if (!isfinite(params->rope_base) || params->rope_base <= 1.0) {
        return MK_ERR_BAD_HEADER;
    }
    if (!isfinite(params->freq_scale) || params->freq_scale <= 0.0) {
        return MK_ERR_BAD_HEADER;
    }
    if (!isfinite(params->ext_factor)) {
        return MK_ERR_BAD_HEADER;
    }

    /* Validate rotary configuration BEFORE any NoPE early return (spec/MKKV-v2.md §6). */
    if (params->style == MK_ROPE_NONE) {
        if (rope_dim != 0u || params->freq_factors != NULL || params->freq_factors_len != 0u) {
            return MK_ERR_BAD_HEADER;
        }
    } else {
        if ((rope_dim % 2u) != 0u || rope_dim > head_dim) {
            return MK_ERR_BAD_HEADER;
        }
        if (rope_dim > 0u) {
            if (params->freq_factors != NULL) {
                if (params->freq_factors_len != (rope_dim / 2u)) {
                    return MK_ERR_BAD_HEADER;
                }
                for (j = 0u; j < params->freq_factors_len; ++j) {
                    if (!isfinite(params->freq_factors[j]) || params->freq_factors[j] <= 0.0) {
                        return MK_ERR_BAD_HEADER;
                    }
                }
            } else if (params->freq_factors_len != 0u) {
                return MK_ERR_BAD_HEADER;
            }
        } else if (params->freq_factors != NULL || params->freq_factors_len != 0u) {
            return MK_ERR_BAD_HEADER;
        }
    }
    if (delta_pos != 0 &&
        (params->has_k_norm_after_rope != 0 || params->ext_factor != 0.0)) {
        return MK_ERR_UNSUPPORTED;
    }

    /* Validate finiteness across all vectors BEFORE mutating any element. */
    for (v = 0u; v < n_vecs; ++v) {
        const float *vec = keys + v * head_dim;
        for (j = 0u; j < head_dim; ++j) {
            if (!isfinite(vec[j])) {
                return MK_ERR_NON_FINITE;
            }
        }
    }
    dp = (double)delta_pos * params->freq_scale;
    if (!isfinite(dp)) {
        return MK_ERR_NON_FINITE;
    }
    if (params->style == MK_ROPE_NONE || rope_dim == 0u || delta_pos == 0 || n_vecs == 0u) {
        return MK_OK;
    }

    pairs = rope_dim / 2u;
    if (pairs > SIZE_MAX / sizeof(double)) {
        return MK_ERR_OVERFLOW;
    }
    if (params->style == MK_ROPE_PROPORTIONAL) {
        denom = (double)head_dim;
    } else {
        denom = (double)rope_dim;
    }

    cos_tbl = (double *)malloc(pairs * sizeof(double));
    sin_tbl = (double *)malloc(pairs * sizeof(double));
    if (cos_tbl == NULL || sin_tbl == NULL) {
        free(cos_tbl);
        free(sin_tbl);
        return MK_ERR_ALLOC;
    }
    for (j = 0u; j < pairs; ++j) {
        double exponent = -(2.0 * (double)j) / denom;
        double theta = dp * pow(params->rope_base, exponent);
        double c, s;
        if (params->freq_factors != NULL) {
            theta /= params->freq_factors[j];
        }
        c = cos(theta);
        s = sin(theta);
        if (!isfinite(theta) || !isfinite(c) || !isfinite(s)) {
            free(cos_tbl);
            free(sin_tbl);
            return MK_ERR_NON_FINITE;
        }
        cos_tbl[j] = c;
        sin_tbl[j] = s;
    }

    /* Phase 1: Validate every rotated FP64 value fits in [-FLT_MAX, FLT_MAX] BEFORE narrowing. */
    for (v = 0u; v < n_vecs; ++v) {
        const float *vec = keys + v * head_dim;
        for (j = 0u; j < pairs; ++j) {
            size_t i0, i1;
            double x0, x1, y0_d, y1_d;
            if (params->style == MK_ROPE_PROPORTIONAL) {
                i0 = j;
                i1 = j + (head_dim / 2u);
            } else if (params->style == MK_ROPE_NEOX) {
                i0 = j;
                i1 = j + (rope_dim / 2u);
            } else {
                i0 = 2u * j;
                i1 = 2u * j + 1u;
            }
            x0 = (double)vec[i0];
            x1 = (double)vec[i1];
            y0_d = x0 * cos_tbl[j] - x1 * sin_tbl[j];
            y1_d = x0 * sin_tbl[j] + x1 * cos_tbl[j];
            if (!isfinite(y0_d) || fabs(y0_d) > (double)FLT_MAX ||
                !isfinite(y1_d) || fabs(y1_d) > (double)FLT_MAX) {
                free(cos_tbl);
                free(sin_tbl);
                return MK_ERR_NON_FINITE;
            }
        }
    }

    /* Phase 2: All outputs verified representable -> commit rotations in-place. */
    for (v = 0u; v < n_vecs; ++v) {
        float *vec = keys + v * head_dim;
        for (j = 0u; j < pairs; ++j) {
            size_t i0, i1;
            double x0, x1, y0_d, y1_d;
            if (params->style == MK_ROPE_PROPORTIONAL) {
                i0 = j;
                i1 = j + (head_dim / 2u);
            } else if (params->style == MK_ROPE_NEOX) {
                i0 = j;
                i1 = j + (rope_dim / 2u);
            } else {
                i0 = 2u * j;
                i1 = 2u * j + 1u;
            }
            x0 = (double)vec[i0];
            x1 = (double)vec[i1];
            y0_d = x0 * cos_tbl[j] - x1 * sin_tbl[j];
            y1_d = x0 * sin_tbl[j] + x1 * cos_tbl[j];
            vec[i0] = (float)y0_d;
            vec[i1] = (float)y1_d;
        }
    }

    free(cos_tbl);
    free(sin_tbl);
    return MK_OK;
}

MK_API mk_status_t mk_rope_rebase_keys_f32(
    float *keys, size_t n_vecs, int64_t delta_pos, const mk_rope_params_t *params) {
    uint64_t need_el = 0u;
    if (params == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (params->head_dim == 0u || params->head_dim > MK_ROPE_MAX_HEAD_DIM) {
        return MK_ERR_BAD_HEADER;
    }
    if (!mk_mul_u64((uint64_t)n_vecs, (uint64_t)params->head_dim, &need_el) ||
        need_el > (uint64_t)(SIZE_MAX / sizeof(float))) {
        return MK_ERR_OVERFLOW;
    }
    return mk_rope_rebase_keys_f32_checked(keys, (size_t)need_el, n_vecs, delta_pos, params);
}

/* ----------------------------------------------------------------------------
 * POSIX Confined File Loader (descriptor-pinned root + openat O_NOFOLLOW)
 * -------------------------------------------------------------------------- */

#if MK_HAS_CONFINED_POSIX_LOADER
static mk_status_t mk_open_confined_parent_dirfd(
    const char *allowed_dir, const char *req_path,
    int *out_dir_fd, char out_leaf[256]) {
    const char *rel = NULL;
    int dir_fd = -1;
    int dir_flags = O_RDONLY | O_DIRECTORY;
    struct stat st_buf;
    size_t req_len;
    const char *p;
    mk_status_t status = MK_OK;

#ifdef O_CLOEXEC
    dir_flags |= O_CLOEXEC;
#endif
    if (out_dir_fd != NULL) { *out_dir_fd = -1; }
    if (allowed_dir == NULL || req_path == NULL || out_dir_fd == NULL || out_leaf == NULL ||
        allowed_dir[0] == '\0' || req_path[0] == '\0') {
        return MK_ERR_INVALID_ARG;
    }

    req_len = strlen(req_path);
    if (req_path[0] == '~' || strchr(req_path, '\\') != NULL || req_path[req_len - 1u] == '/') {
        return MK_ERR_SECURITY;
    }

    dir_fd = open(allowed_dir, dir_flags);
    if (dir_fd < 0) {
        return (errno == ENOTDIR || errno == EACCES || errno == ELOOP)
                   ? MK_ERR_SECURITY
                   : MK_ERR_IO;
    }
    if (fstat(dir_fd, &st_buf) != 0 || !S_ISDIR(st_buf.st_mode)) {
        close(dir_fd);
        return MK_ERR_SECURITY;
    }

    if (req_path[0] == '/') {
        size_t raw_root_len = strlen(allowed_dir);
        while (raw_root_len > 1u && allowed_dir[raw_root_len - 1u] == '/') {
            raw_root_len -= 1u;
        }
        if (raw_root_len == 1u && allowed_dir[0] == '/') {
            rel = req_path + 1u;
        } else if (allowed_dir[0] == '/' &&
                   strncmp(req_path, allowed_dir, raw_root_len) == 0 &&
                   req_path[raw_root_len] == '/') {
            rel = req_path + raw_root_len + 1u;
#if (defined(_XOPEN_SOURCE) && _XOPEN_SOURCE >= 500) || defined(_GNU_SOURCE) || \
    defined(__APPLE__) || defined(_DEFAULT_SOURCE)
        } else {
            char *canon_dir = realpath(allowed_dir, NULL);
            if (canon_dir != NULL) {
                size_t canon_len = strlen(canon_dir);
                while (canon_len > 1u && canon_dir[canon_len - 1u] == '/') {
                    canon_dir[--canon_len] = '\0';
                }
                if (canon_len == 1u && canon_dir[0] == '/') {
                    rel = req_path + 1u;
                } else if (strncmp(req_path, canon_dir, canon_len) == 0 &&
                           req_path[canon_len] == '/') {
                    rel = req_path + canon_len + 1u;
                }
                free(canon_dir);
            }
#endif
        }
        if (rel == NULL || rel[0] == '\0') {
            close(dir_fd);
            return MK_ERR_SECURITY;
        }
    } else {
        rel = req_path;
    }

    p = rel;
    while (*p != '\0') {
        const char *slash = strchr(p, '/');
        size_t comp_len = (slash != NULL) ? (size_t)(slash - p) : strlen(p);
        char comp[256];
        int is_last = (slash == NULL);

        if (comp_len == 0u || comp_len >= sizeof(comp)) {
            status = MK_ERR_SECURITY;
            goto fail;
        }
        if ((comp_len == 1u && p[0] == '.') ||
            (comp_len == 2u && p[0] == '.' && p[1] == '.')) {
            status = MK_ERR_SECURITY;
            goto fail;
        }
        memcpy(comp, p, comp_len);
        comp[comp_len] = '\0';

        if (!is_last) {
            int next_fd = openat(dir_fd, comp, dir_flags | O_NOFOLLOW);
            if (next_fd < 0) {
                status = (errno == ELOOP || errno == ENOTDIR || errno == EACCES)
                             ? MK_ERR_SECURITY
                             : MK_ERR_IO;
                goto fail;
            }
            close(dir_fd);
            dir_fd = next_fd;
            p = slash + 1u;
            if (*p == '\0') {
                status = MK_ERR_SECURITY;
                goto fail;
            }
        } else {
            memcpy(out_leaf, comp, comp_len + 1u);
            *out_dir_fd = dir_fd;
            return MK_OK;
        }
    }
    status = MK_ERR_SECURITY;
fail:
    if (dir_fd >= 0) {
        close(dir_fd);
    }
    return status;
}

static mk_status_t mk_read_confined_leaf_fd(
    int dir_fd, const char *leaf_name, size_t max_bytes, int optional,
    uint8_t **out_data, size_t *out_len, int *out_found) {
    int leaf_fd = -1;
    int leaf_flags = O_RDONLY | O_NOFOLLOW;
    struct stat st_buf;
    uint8_t *buf = NULL;
    size_t cap = 0u, total = 0u;
    mk_status_t status = MK_OK;

#ifdef O_CLOEXEC
    leaf_flags |= O_CLOEXEC;
#endif
#ifdef O_NONBLOCK
    leaf_flags |= O_NONBLOCK;
#endif
    if (out_data != NULL) { *out_data = NULL; }
    if (out_len != NULL) { *out_len = 0u; }
    if (out_found != NULL) { *out_found = 0; }
    if (dir_fd < 0 || leaf_name == NULL || leaf_name[0] == '\0' ||
        out_data == NULL || out_len == NULL ||
        max_bytes == 0u || max_bytes > MK_HARD_MAX_PAGE_BYTES) {
        return MK_ERR_INVALID_ARG;
    }

    leaf_fd = openat(dir_fd, leaf_name, leaf_flags);
    if (leaf_fd < 0) {
        if (optional && errno == ENOENT) {
            return MK_OK;
        }
        return (errno == ELOOP || errno == EACCES || errno == EISDIR)
                   ? MK_ERR_SECURITY
                   : MK_ERR_IO;
    }
    if (fstat(leaf_fd, &st_buf) != 0) {
        status = MK_ERR_IO;
        goto cleanup;
    }
    if (!S_ISREG(st_buf.st_mode)) {
        status = MK_ERR_SECURITY;
        goto cleanup;
    }
    if (st_buf.st_size < 0 || (uint64_t)st_buf.st_size > (uint64_t)max_bytes) {
        status = MK_ERR_SIZE_LIMIT;
        goto cleanup;
    }

    cap = (size_t)st_buf.st_size;
    if (cap == 0u) {
        cap = 64u;
    }
    buf = (uint8_t *)malloc(cap);
    if (buf == NULL) {
        status = MK_ERR_ALLOC;
        goto cleanup;
    }

    for (;;) {
        uint8_t chunk[16384];
        ssize_t n = read(leaf_fd, chunk, sizeof(chunk));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            status = MK_ERR_IO;
            goto cleanup;
        }
        if (n == 0) {
            break;
        }
        if ((size_t)n > max_bytes - total) {
            status = MK_ERR_SIZE_LIMIT;
            goto cleanup;
        }
        if (total + (size_t)n > cap) {
            size_t new_cap = cap * 2u;
            uint8_t *nb;
            if (new_cap < total + (size_t)n) {
                new_cap = total + (size_t)n;
            }
            if (new_cap > max_bytes) {
                new_cap = max_bytes;
            }
            nb = (uint8_t *)realloc(buf, new_cap);
            if (nb == NULL) {
                status = MK_ERR_ALLOC;
                goto cleanup;
            }
            buf = nb;
            cap = new_cap;
        }
        memcpy(buf + total, chunk, (size_t)n);
        total += (size_t)n;
    }

    *out_data = buf;
    *out_len = total;
    if (out_found != NULL) {
        *out_found = 1;
    }
    buf = NULL;
    status = MK_OK;

cleanup:
    free(buf);
    if (leaf_fd >= 0) {
        close(leaf_fd);
    }
    return status;
}
#endif

MK_API void mk_confined_bundle_free(mk_confined_bundle_t *bundle) {
    if (bundle == NULL) {
        return;
    }
    free(bundle->page_bytes);
    free(bundle->manifest_json);
    free(bundle->raw_bytes);
    memset(bundle, 0, sizeof(*bundle));
}

MK_API mk_status_t mk_read_file_confined(
    const char *allowed_dir, const char *req_path, size_t max_bytes,
    uint8_t **out_data, size_t *out_len) {
    if (out_data != NULL) { *out_data = NULL; }
    if (out_len != NULL) { *out_len = 0u; }

#if !MK_HAS_CONFINED_POSIX_LOADER
    (void)allowed_dir;
    (void)req_path;
    (void)max_bytes;
    return MK_ERR_UNSUPPORTED;
#else
    int dir_fd = -1;
    char leaf[256];
    int found = 0;
    mk_status_t st;
    if (out_data == NULL || out_len == NULL || max_bytes == 0u || max_bytes > MK_HARD_MAX_PAGE_BYTES) {
        return MK_ERR_INVALID_ARG;
    }
    st = mk_open_confined_parent_dirfd(allowed_dir, req_path, &dir_fd, leaf);
    if (st != MK_OK) {
        return st;
    }
    st = mk_read_confined_leaf_fd(dir_fd, leaf, max_bytes, 0, out_data, out_len, &found);
    close(dir_fd);
    return st;
#endif
}

MK_API mk_status_t mk_read_confined_bundle(
    const char *allowed_dir, const char *req_path, size_t max_page_bytes,
    mk_confined_bundle_t *out) {
    if (out != NULL) {
        memset(out, 0, sizeof(*out));
    }
#if !MK_HAS_CONFINED_POSIX_LOADER
    (void)allowed_dir;
    (void)req_path;
    (void)max_page_bytes;
    return MK_ERR_UNSUPPORTED;
#else
    int dir_fd = -1;
    char leaf[256];
    char sidecar[300];
    const char *dot;
    size_t stem_len;
    size_t leaf_len;
    mk_status_t st;

    if (out == NULL || max_page_bytes == 0u || max_page_bytes > MK_HARD_MAX_PAGE_BYTES) {
        return MK_ERR_INVALID_ARG;
    }
    st = mk_open_confined_parent_dirfd(allowed_dir, req_path, &dir_fd, leaf);
    if (st != MK_OK) {
        return st;
    }

    /* Read page, sibling .raw, and sibling .manifest.json from the SAME pinned parent dir_fd! */
    {
        int page_found = 0;
        st = mk_read_confined_leaf_fd(dir_fd, leaf, max_page_bytes, 0,
                                      &out->page_bytes, &out->page_len, &page_found);
    }
    if (st != MK_OK) {
        close(dir_fd);
        mk_confined_bundle_free(out);
        return st;
    }

    leaf_len = strlen(leaf);
    dot = strrchr(leaf, '.');
    stem_len = (dot != NULL && dot > leaf) ? (size_t)(dot - leaf) : leaf_len;

    if (stem_len + 4u < sizeof(sidecar)) {
        memcpy(sidecar, leaf, stem_len);
        memcpy(sidecar + stem_len, ".raw", 5u);
        st = mk_read_confined_leaf_fd(dir_fd, sidecar, max_page_bytes, 1,
                                      &out->raw_bytes, &out->raw_len, &out->has_raw);
        if (st != MK_OK) {
            close(dir_fd);
            mk_confined_bundle_free(out);
            return st;
        }
    }

    if (stem_len + 14u < sizeof(sidecar)) {
        memcpy(sidecar, leaf, stem_len);
        memcpy(sidecar + stem_len, ".manifest.json", 15u);
        st = mk_read_confined_leaf_fd(dir_fd, sidecar, MK_MAX_MANIFEST_BYTES, 1,
                                      &out->manifest_json, &out->manifest_len, &out->has_manifest);
        if (st != MK_OK) {
            close(dir_fd);
            mk_confined_bundle_free(out);
            return st;
        }
    }
    if (!out->has_manifest && leaf_len + 14u < sizeof(sidecar)) {
        memcpy(sidecar, leaf, leaf_len);
        memcpy(sidecar + leaf_len, ".manifest.json", 15u);
        st = mk_read_confined_leaf_fd(dir_fd, sidecar, MK_MAX_MANIFEST_BYTES, 1,
                                      &out->manifest_json, &out->manifest_len, &out->has_manifest);
        if (st != MK_OK) {
            close(dir_fd);
            mk_confined_bundle_free(out);
            return st;
        }
    }

    close(dir_fd);
    return MK_OK;
#endif
}

#ifdef __cplusplus
}
#endif

#endif /* MONGRELKV_IMPLEMENTATION */
#endif /* MONGRELKV_H_INCLUDED */
