#pragma once
// Fast hybrid MHSP/CHSP metadata-only wire validation, TOCTOU-safe digest-keyed
// verification cache, opt-in immutable path cache, and shared GPU cache key helpers
// for MongrelKV (compiled only when TQLLM_MONGRELKV=ON). Strictly ASCII.

#include "mongrelkv.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace tqllm {

// Bounded staging & GPU hydrated-source cache sizing constants (shared across engines).
inline constexpr size_t kMongrelKvStripedUploadSlotBytes = 4u * 1024u * 1024u;
inline constexpr size_t kMongrelKvStripedUploadMinBytes = 64u * 1024u;
inline constexpr size_t kMongrelKvImmutablePathCacheMaxEntries = 64u;
inline constexpr size_t kMongrelKvImmutablePathCacheMaxBytes = 256u * 1024u * 1024u;
inline constexpr size_t kMongrelKvDigestMetaCacheMaxEntries = 128u;
inline constexpr size_t kMongrelKvGpuCacheMaxEntries = 8u;
inline constexpr size_t kMongrelKvGpuCacheMaxBytes = 512u * 1024u * 1024u;
inline constexpr size_t kMongrelKvGpuCacheMinFreeBytes = 1024u * 1024u * 1024u;

#ifdef MK_SHA256_BYTES
struct MongrelKvVerifiedMetaEntry {
    MongrelKvFormat format = MongrelKvFormat::Unknown;
    uint32_t n_tokens = 0;
    bool is_hybrid = false;
    mk_hybrid_envelope_t hybrid_env{};
    std::string manifest_sys;
    std::string manifest_vo;
    std::optional<uint32_t> manifest_origin;
};

struct MongrelKvDigestCacheKey {
    std::array<uint8_t, MK_SHA256_BYTES> page_sha256{};
    uint32_t page_crc32 = 0;
    size_t page_size = 0;
    bool has_manifest = false;
    std::array<uint8_t, MK_SHA256_BYTES> manifest_sha256{};
    bool has_raw = false;
    std::array<uint8_t, MK_SHA256_BYTES> raw_sha256{};
    std::array<uint8_t, MK_SHA256_BYTES> policy_sha256{};

    bool operator==(const MongrelKvDigestCacheKey & o) const noexcept;
};

struct MongrelKvImmutablePathKey {
    std::array<uint8_t, MK_SHA256_BYTES> allowed_dirs_sha256{};
    std::string page_path;
    std::string manifest_path;
    std::string raw_path;
    std::array<uint8_t, MK_SHA256_BYTES> policy_sha256{};

    bool operator==(const MongrelKvImmutablePathKey & o) const noexcept;
};

struct MongrelKvImmutablePathEntry {
    std::shared_ptr<const std::vector<uint8_t>> shared_page;
    uint32_t pinned_crc32 = 0;
    std::array<uint8_t, MK_SHA256_BYTES> pinned_sha256_bytes{};
    std::string pinned_sha256_hex;
    MongrelKvVerifiedMetaEntry meta;
    uint64_t generation = 0;
};
#endif  // MK_SHA256_BYTES

// Tenant-isolated, policy-bound GPU hydrated source cache key shared by Gemma 4,
// Nemotron-H, and Qwen4 Flash-Next engines.
struct MongrelKvGpuCacheKey {
    std::string isolation_salt;
    std::string pinned_sha256;
    uint32_t pinned_crc32 = 0;
    uint32_t pos_offset = 0;
    uint32_t captured_token_origin = 0;
    bool allow_sparse_swa_compaction = true;
    uint32_t context_length = 0;
    uint64_t model_geometry_hash = 0;
    uint64_t cache_generation = 0;

    bool operator==(const MongrelKvGpuCacheKey & o) const noexcept {
        return pinned_crc32 == o.pinned_crc32 &&
               pos_offset == o.pos_offset &&
               captured_token_origin == o.captured_token_origin &&
               allow_sparse_swa_compaction == o.allow_sparse_swa_compaction &&
               context_length == o.context_length &&
               model_geometry_hash == o.model_geometry_hash &&
               cache_generation == o.cache_generation &&
               isolation_salt == o.isolation_salt &&
               pinned_sha256 == o.pinned_sha256;
    }

    static MongrelKvGpuCacheKey from_verified(
        const MongrelKvVerifiedPage & page,
        uint32_t context_length,
        uint64_t model_geometry_hash,
        uint64_t generation) {
        MongrelKvGpuCacheKey k;
        k.isolation_salt = page.isolation_salt;
        k.pinned_sha256 = page.pinned_sha256;
        k.pinned_crc32 = page.pinned_crc32;
        k.pos_offset = page.pos_offset;
        k.captured_token_origin = page.captured_token_origin;
        k.allow_sparse_swa_compaction = page.allow_sparse_swa_compaction;
        k.context_length = context_length;
        k.model_geometry_hash = model_geometry_hash;
        k.cache_generation = generation;
        return k;
    }
};

struct MongrelKvCacheStats {
    uint64_t digest_hits = 0;
    uint64_t digest_misses = 0;
    uint64_t immutable_path_hits = 0;
    uint64_t immutable_path_misses = 0;
    size_t digest_entries = 0;
    size_t immutable_path_entries = 0;
    size_t immutable_path_bytes = 0;
    uint64_t generation = 0;
};

// Monotonic invalidation generation shared across host and GPU hydrated caches.
uint64_t mongrelkv_cache_generation() noexcept;

// Invalidate all process-wide verified metadata, immutable path, and GPU caches
// (called on disk export publish, page deletion, or explicit cache reset).
void mongrelkv_invalidate_caches();

MongrelKvCacheStats mongrelkv_cache_stats();

#ifdef MK_SHA256_BYTES
// Compute canonical SHA-256 digests of MongrelKvConfig security policy and allowlist dirs.
std::array<uint8_t, MK_SHA256_BYTES> mongrelkv_policy_digest(const MongrelKvConfig & cfg);
std::array<uint8_t, MK_SHA256_BYTES> mongrelkv_allowed_dirs_digest(const std::vector<std::string> & dirs);

bool mongrelkv_digest_cache_lookup(const MongrelKvDigestCacheKey & key, MongrelKvVerifiedMetaEntry & out);
void mongrelkv_digest_cache_insert(const MongrelKvDigestCacheKey & key, const MongrelKvVerifiedMetaEntry & entry);

bool mongrelkv_immutable_path_cache_lookup(
    const MongrelKvImmutablePathKey & key, MongrelKvImmutablePathEntry & out);
void mongrelkv_immutable_path_cache_insert(
    const MongrelKvImmutablePathKey & key,
    const MongrelKvImmutablePathEntry & entry,
    uint64_t expected_generation);
#endif  // MK_SHA256_BYTES

// Build donor-indexed per-layer SWA k_min_pos table uploaded once to GPU `d_swa_min_pos_`
// so Gemma 4 decode CUDA/HIP graphs stay active across sparse MongrelKV requests.
inline std::vector<int32_t> gemma4_build_swa_min_pos_table(
    uint32_t n_layers,
    const std::vector<uint16_t> & skipped_swa_layers,
    uint32_t swa_skip_lo,
    uint32_t swa_skip_hi) {
    std::vector<int32_t> table(n_layers, 0);
    if (swa_skip_hi <= swa_skip_lo) return table;
    const int32_t bound = static_cast<int32_t>(swa_skip_hi);
    for (uint16_t lid : skipped_swa_layers) {
        if (static_cast<uint32_t>(lid) < n_layers) {
            table[lid] = bound;
        }
    }
    return table;
}

#ifdef MK_SHA256_BYTES
namespace mk_fast {

// Zero-dequant MHSP v1/v2 framing, bounds, decompression-bomb, tok_hist SHA-256, and
// in-place wire finiteness validator (zero FP32 state/KV allocation).
mk_status_t mhsp_validate_metadata_only(
    const uint8_t * data,
    size_t len,
    mk_hybrid_envelope_t & out_env,
    uint32_t & out_n_pos);

// Zero-dequant CHSP v1/v2 framing, bounds, decompression-bomb, position/pattern metadata,
// and in-place wire finiteness validator (zero FP32 Mamba/KV allocation).
mk_status_t chsp_validate_metadata_only(
    const uint8_t * data,
    size_t len,
    mk_hybrid_envelope_t & out_env,
    uint32_t & out_n_pos);

}  // namespace mk_fast
#endif  // MK_SHA256_BYTES

}  // namespace tqllm
