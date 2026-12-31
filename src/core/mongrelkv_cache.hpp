#pragma once
// Fast hybrid MHSP/CHSP metadata-only wire validation, TOCTOU-safe digest-keyed
// verification cache, opt-in immutable path cache with filesystem identity validation,
// and shared GPU cache key helpers for MongrelKV (compiled only when TQLLM_MONGRELKV=ON).
// Strictly ASCII; zero process-global mutable state and zero model-specific helpers.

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

// Platform filesystem identity snapshot for a single confined file
// (POSIX: st_dev, st_ino, st_size, st_mtim; Windows: volume serial, file index, size, mtime).
struct MongrelKvFileIdentity {
    bool present = false;
    uint64_t dev = 0;
    uint64_t ino = 0;
    uint64_t size = 0;
    int64_t mtime_sec = 0;
    int64_t mtime_nsec = 0;

    bool operator==(const MongrelKvFileIdentity & o) const noexcept {
        if (!present && !o.present) return true;
        return present == o.present &&
               dev == o.dev &&
               ino == o.ino &&
               size == o.size &&
               mtime_sec == o.mtime_sec &&
               mtime_nsec == o.mtime_nsec;
    }
};

struct MongrelKvBundleFileIdentity {
    MongrelKvFileIdentity page;
    MongrelKvFileIdentity manifest;
    MongrelKvFileIdentity raw;

    bool operator==(const MongrelKvBundleFileIdentity & o) const noexcept {
        return page == o.page && manifest == o.manifest && raw == o.raw;
    }
};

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
    MongrelKvBundleFileIdentity file_id;
    uint64_t generation = 0;
};
#endif  // MK_SHA256_BYTES

// Tenant-isolated, policy-bound GPU hydrated source cache key shared across engines.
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

// Owned, thread-safe MongrelKV host verification & immutable-path cache instance
// (instantiated and owned by the server or caller; zero process-global mutable state).
class MongrelKvHostCache {
public:
    MongrelKvHostCache();
    ~MongrelKvHostCache();
    MongrelKvHostCache(const MongrelKvHostCache &) = delete;
    MongrelKvHostCache & operator=(const MongrelKvHostCache &) = delete;
    MongrelKvHostCache(MongrelKvHostCache &&) noexcept;
    MongrelKvHostCache & operator=(MongrelKvHostCache &&) noexcept;

    uint64_t generation() const noexcept;
    void invalidate();
    MongrelKvCacheStats stats() const;

#ifdef MK_SHA256_BYTES
    bool lookup_digest(const MongrelKvDigestCacheKey & key, MongrelKvVerifiedMetaEntry & out);
    void insert_digest(const MongrelKvDigestCacheKey & key, const MongrelKvVerifiedMetaEntry & entry);

    bool lookup_immutable_path(
        const MongrelKvImmutablePathKey & key,
        const MongrelKvBundleFileIdentity & current_id,
        MongrelKvImmutablePathEntry & out);
    void insert_immutable_path(
        const MongrelKvImmutablePathKey & key,
        const MongrelKvImmutablePathEntry & entry,
        uint64_t expected_generation);
    void evict_immutable_path(const MongrelKvImmutablePathKey & key);
#endif  // MK_SHA256_BYTES

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Probe confined filesystem identity (page + sidecar/explicit manifest & raw) without following symlinks.
// Returns true when the confined page exists as a regular file and all present sidecars are regular files.
bool mongrelkv_stat_confined_bundle_identity(
    const std::vector<std::string> & allowed_dirs,
    const std::string & page_path,
    const std::string & manifest_path,
    const std::string & raw_path,
    MongrelKvBundleFileIdentity & out_id);

#ifdef MK_SHA256_BYTES
// Compute canonical SHA-256 digests of MongrelKvConfig security policy and allowlist dirs.
std::array<uint8_t, MK_SHA256_BYTES> mongrelkv_policy_digest(const MongrelKvConfig & cfg);
std::array<uint8_t, MK_SHA256_BYTES> mongrelkv_allowed_dirs_digest(const std::vector<std::string> & dirs);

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
