#pragma once
// TOCTOU-safe digest-keyed verification cache, opt-in immutable path cache with
// descriptor-pinned filesystem identity validation, and shared GPU cache key helpers
// for MongrelKV (compiled only when TQLLM_MONGRELKV=ON).
// Strictly ASCII, 100% self-contained (identical class layout in every TU regardless
// of whether <mongrelkv.h> was included beforehand), zero process-global mutable state,
// and zero model-specific helpers.

#include "mongrelkv.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace tqllm {

// Canonical SHA-256 digest length (verified against MK_SHA256_BYTES via static_assert in .cpp).
inline constexpr size_t kMongrelKvSha256Bytes = 32u;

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
// (POSIX: st_dev, st_ino, st_size, st_mtim, st_ctim; Windows: volume serial, file index, size, mtime).
struct MongrelKvFileIdentity {
    bool present = false;
    uint64_t dev = 0;
    uint64_t ino = 0;
    uint64_t size = 0;
    int64_t mtime_sec = 0;
    int64_t mtime_nsec = 0;
    int64_t ctime_sec = 0;
    int64_t ctime_nsec = 0;

    bool operator==(const MongrelKvFileIdentity & o) const noexcept {
        if (!present && !o.present) return true;
        return present == o.present &&
               dev == o.dev &&
               ino == o.ino &&
               size == o.size &&
               mtime_sec == o.mtime_sec &&
               mtime_nsec == o.mtime_nsec &&
               ctime_sec == o.ctime_sec &&
               ctime_nsec == o.ctime_nsec;
    }
};

struct MongrelKvBundleFileIdentity {
    static constexpr size_t kNoDirIndex = std::numeric_limits<size_t>::max();

    size_t page_dir_index = kNoDirIndex;
    size_t manifest_dir_index = kNoDirIndex;
    size_t raw_dir_index = kNoDirIndex;
    MongrelKvFileIdentity page;
    MongrelKvFileIdentity manifest;
    MongrelKvFileIdentity raw;

    bool operator==(const MongrelKvBundleFileIdentity & o) const noexcept {
        return page_dir_index == o.page_dir_index &&
               manifest_dir_index == o.manifest_dir_index &&
               raw_dir_index == o.raw_dir_index &&
               page == o.page &&
               manifest == o.manifest &&
               raw == o.raw;
    }
};

struct MongrelKvVerifiedMetaEntry {
    MongrelKvFormat format = MongrelKvFormat::Unknown;
    uint32_t n_tokens = 0;
    bool is_hybrid = false;
    std::string manifest_sys;
    std::string manifest_vo;
    std::optional<uint32_t> manifest_origin;
};

struct MongrelKvDigestCacheKey {
    std::array<uint8_t, kMongrelKvSha256Bytes> page_sha256{};
    uint32_t page_crc32 = 0;
    size_t page_size = 0;
    bool has_manifest = false;
    std::array<uint8_t, kMongrelKvSha256Bytes> manifest_sha256{};
    bool has_raw = false;
    std::array<uint8_t, kMongrelKvSha256Bytes> raw_sha256{};
    std::array<uint8_t, kMongrelKvSha256Bytes> policy_sha256{};

    bool operator==(const MongrelKvDigestCacheKey & o) const noexcept;
};

struct MongrelKvImmutablePathKey {
    std::array<uint8_t, kMongrelKvSha256Bytes> allowed_dirs_sha256{};
    std::string page_path;
    std::string manifest_path;
    std::string raw_path;
    std::array<uint8_t, kMongrelKvSha256Bytes> policy_sha256{};

    bool operator==(const MongrelKvImmutablePathKey & o) const noexcept;
};

struct MongrelKvImmutablePathEntry {
    std::shared_ptr<const std::vector<uint8_t>> shared_page;
    uint32_t pinned_crc32 = 0;
    std::array<uint8_t, kMongrelKvSha256Bytes> pinned_sha256_bytes{};
    std::string pinned_sha256_hex;
    MongrelKvVerifiedMetaEntry meta;
    MongrelKvBundleFileIdentity file_id;
    uint64_t generation = 0;
};

// Tenant-isolated, generation-bound GPU hydrated source cache key shared across engines.
// Pages with cache_generation == 0 (no owning host-cache generation) bypass GPU cache lookup & insert.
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

    bool cacheable() const noexcept { return cache_generation != 0u; }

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

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Probe confined filesystem identity (page + sidecar/explicit manifest & raw) using the exact
// same openat(O_RDONLY | O_NOFOLLOW) readability, S_ISREG, and max_page_bytes / manifest-size
// checks as confined disk loading so lookup and load always select the same directory & descriptor.
bool mongrelkv_stat_confined_bundle_identity(
    const std::vector<std::string> & allowed_dirs,
    const std::string & page_path,
    const std::string & manifest_path,
    const std::string & raw_path,
    size_t max_page_bytes,
    MongrelKvBundleFileIdentity & out_id);

// Compute canonical SHA-256 digests of MongrelKvConfig security policy and allowlist dirs.
std::array<uint8_t, kMongrelKvSha256Bytes> mongrelkv_policy_digest(
    const MongrelKvConfig & cfg, const MongrelKvResolvedLimits & limits);
std::array<uint8_t, kMongrelKvSha256Bytes> mongrelkv_policy_digest(const MongrelKvConfig & cfg);
std::array<uint8_t, kMongrelKvSha256Bytes> mongrelkv_allowed_dirs_digest(const std::vector<std::string> & dirs);

}  // namespace tqllm
