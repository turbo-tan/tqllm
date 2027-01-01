#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <mongrelkv.h>

#include "mongrelkv_cache.hpp"
#include "mongrelkv_fast.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <list>
#include <mutex>
#include <unordered_map>

#if !defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#include <filesystem>
#include <windows.h>
#endif

namespace tqllm {

static_assert(kMongrelKvSha256Bytes == MK_SHA256_BYTES,
              "kMongrelKvSha256Bytes must match MK_SHA256_BYTES");
static_assert(MongrelKvGpuCacheLimits{}.max_entries == kMongrelKvGpuCacheMaxEntries &&
              MongrelKvGpuCacheLimits{}.max_bytes == kMongrelKvGpuCacheMaxBytes &&
              MongrelKvGpuCacheLimits{}.min_free_bytes == kMongrelKvGpuCacheMinFreeBytes,
              "MongrelKvGpuCacheLimits defaults must match mongrelkv_cache.hpp constants");
static_assert(kMongrelKvSha256Bytes == MK_FINGERPRINT_BYTES,
              "kMongrelKvSha256Bytes must match MK_FINGERPRINT_BYTES");

namespace {

inline uint16_t read_u16_le(const uint8_t * p) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u));
}

inline uint32_t read_u32_le(const uint8_t * p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

inline int32_t read_i32_le(const uint8_t * p) noexcept {
    const uint32_t u = read_u32_le(p);
    int32_t v = 0;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

inline bool add_u64(uint64_t a, uint64_t b, uint64_t & out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    out = a + b;
    return true;
}

inline bool mul_u64(uint64_t a, uint64_t b, uint64_t & out) noexcept {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool add_size(size_t a, size_t b, size_t & out) noexcept {
    if (a > std::numeric_limits<size_t>::max() - b) return false;
    out = a + b;
    return true;
}

inline mk_status_t checked_byte_len(const uint64_t * factors, size_t n, size_t max_bytes, size_t & out) noexcept {
    uint64_t acc = 1u;
    for (size_t i = 0; i < n; ++i) {
        if (!mul_u64(acc, factors[i], acc)) return MK_ERR_OVERFLOW;
    }
    if (acc > static_cast<uint64_t>(max_bytes)) return MK_ERR_SIZE_LIMIT;
    out = static_cast<size_t>(acc);
    return MK_OK;
}

inline mk_status_t validate_f32_wire_finite(const uint8_t * data, size_t n_elems) noexcept {
    for (size_t i = 0; i < n_elems; ++i) {
        const uint32_t bits = read_u32_le(data + i * 4u);
        if ((bits & 0x7F800000u) == 0x7F800000u) return MK_ERR_NON_FINITE;
    }
    return MK_OK;
}

inline mk_status_t validate_recurrent_wire_finite(
    const uint8_t * data, size_t data_len, size_t n_elements, mk_hybrid_recurrent_quant_t quant) noexcept {
    size_t exp_len = 0u;
    const mk_status_t st = mk_hybrid_recurrent_encoded_len(n_elements, quant, &exp_len);
    if (st != MK_OK) return st;
    if (data_len != exp_len) {
        return (data_len < exp_len) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
    }
    if (quant == MK_RECURRENT_FP32) {
        return validate_f32_wire_finite(data, n_elements);
    }
    if (quant == MK_RECURRENT_BF16) {
        return mk_fast::mkkv_validate_finite_tensor(
            data, data_len, nullptr, 0u, MK_MKKV_QUANT_BF16, /*allow_parallel=*/false);
    }
    if (quant == MK_RECURRENT_INT8_G32) {
        size_t cursor = 0u;
        size_t remaining = n_elements;
        while (remaining > 0u) {
            const size_t group_len = std::min<size_t>(remaining, MK_HYBRID_GROUP_SIZE);
            const uint16_t s_bits = read_u16_le(data + cursor);
            cursor += 2u;
            if ((s_bits & 0x8000u) != 0u) return MK_ERR_BAD_QUANT;
            if ((s_bits & 0x7C00u) == 0x7C00u) return MK_ERR_NON_FINITE;
            for (size_t j = 0; j < group_len; ++j) {
                const uint8_t qb = data[cursor + j];
                if (qb == 0x80u) return MK_ERR_BAD_QUANT;
                if (s_bits == 0u && qb != 0u) return MK_ERR_BAD_QUANT;
            }
            cursor += group_len;
            remaining -= group_len;
        }
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

void hash_len_bytes(mk_fast::Sha256 & h, const void * ptr, size_t len) noexcept {
    uint8_t lb[8];
    const uint64_t v = static_cast<uint64_t>(len);
    for (unsigned i = 0; i < 8u; ++i) lb[i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
    h.update(lb, sizeof(lb));
    if (len > 0u && ptr) h.update(static_cast<const uint8_t *>(ptr), len);
}

void hash_str(mk_fast::Sha256 & h, const std::string & s) noexcept {
    hash_len_bytes(h, s.data(), s.size());
}

void hash_u64(mk_fast::Sha256 & h, uint64_t v) noexcept {
    uint8_t b[8];
    for (unsigned i = 0; i < 8u; ++i) b[i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
    h.update(b, sizeof(b));
}

void hash_u8(mk_fast::Sha256 & h, uint8_t v) noexcept {
    h.update(&v, 1u);
}

size_t hash_combine(size_t seed, size_t v) noexcept {
    return seed ^ (v + 0x9e3779b97f4a7c15ULL + (seed << 6u) + (seed >> 2u));
}

size_t hash_bytes32(const std::array<uint8_t, MK_SHA256_BYTES> & arr) noexcept {
    uint64_t a = 0, b = 0;
    std::memcpy(&a, arr.data(), sizeof(a));
    std::memcpy(&b, arr.data() + 8u, sizeof(b));
    return hash_combine(static_cast<size_t>(a), static_cast<size_t>(b));
}

struct DigestKeyHash {
    size_t operator()(const MongrelKvDigestCacheKey & k) const noexcept {
        size_t h = hash_bytes32(k.page_sha256);
        h = hash_combine(h, static_cast<size_t>(k.page_crc32));
        h = hash_combine(h, k.page_size);
        h = hash_combine(h, k.has_manifest ? 1u : 0u);
        h = hash_combine(h, hash_bytes32(k.manifest_sha256));
        h = hash_combine(h, k.has_raw ? 1u : 0u);
        h = hash_combine(h, hash_bytes32(k.raw_sha256));
        h = hash_combine(h, hash_bytes32(k.policy_sha256));
        return h;
    }
};

struct ImmutablePathKeyHash {
    size_t operator()(const MongrelKvImmutablePathKey & k) const noexcept {
        size_t h = hash_bytes32(k.allowed_dirs_sha256);
        h = hash_combine(h, std::hash<std::string>{}(k.page_path));
        h = hash_combine(h, std::hash<std::string>{}(k.manifest_path));
        h = hash_combine(h, std::hash<std::string>{}(k.raw_path));
        h = hash_combine(h, hash_bytes32(k.policy_sha256));
        return h;
    }
};

#if !defined(_WIN32)
struct ScopedFd {
    int fd = -1;
    ScopedFd() noexcept = default;
    explicit ScopedFd(int f) noexcept : fd(f) {}
    ScopedFd(const ScopedFd &) = delete;
    ScopedFd & operator=(const ScopedFd &) = delete;
    ScopedFd(ScopedFd && o) noexcept : fd(o.fd) { o.fd = -1; }
    ScopedFd & operator=(ScopedFd && o) noexcept {
        if (this != &o) {
            reset(o.fd);
            o.fd = -1;
        }
        return *this;
    }
    ~ScopedFd() noexcept { reset(); }
    int get() const noexcept { return fd; }
    explicit operator bool() const noexcept { return fd >= 0; }
    void reset(int next = -1) noexcept {
        if (fd >= 0) ::close(fd);
        fd = next;
    }
};

MongrelKvFileIdentity file_identity_from_stat(const struct stat & st) noexcept {
    MongrelKvFileIdentity id;
    id.present = true;
    id.dev = static_cast<uint64_t>(st.st_dev);
    id.ino = static_cast<uint64_t>(st.st_ino);
    id.size = st.st_size >= 0 ? static_cast<uint64_t>(st.st_size) : 0u;
#if defined(__APPLE__)
    id.mtime_sec = static_cast<int64_t>(st.st_mtimespec.tv_sec);
    id.mtime_nsec = static_cast<int64_t>(st.st_mtimespec.tv_nsec);
    id.ctime_sec = static_cast<int64_t>(st.st_ctimespec.tv_sec);
    id.ctime_nsec = static_cast<int64_t>(st.st_ctimespec.tv_nsec);
#else
    id.mtime_sec = static_cast<int64_t>(st.st_mtim.tv_sec);
    id.mtime_nsec = static_cast<int64_t>(st.st_mtim.tv_nsec);
    id.ctime_sec = static_cast<int64_t>(st.st_ctim.tv_sec);
    id.ctime_nsec = static_cast<int64_t>(st.st_ctim.tv_nsec);
#endif
    return id;
}

mk_status_t open_confined_parent_dirfd(
    const char * allowed_dir,
    const char * req_path,
    ScopedFd & out_dir_fd,
    char out_leaf[256]) noexcept {
    out_dir_fd.reset();
    if (!allowed_dir || !req_path || allowed_dir[0] == '\0' || req_path[0] == '\0') {
        return MK_ERR_INVALID_ARG;
    }
    const size_t req_len = std::strlen(req_path);
    if (req_path[0] == '~' || std::strchr(req_path, '\\') != nullptr || req_path[req_len - 1u] == '/') {
        return MK_ERR_SECURITY;
    }

    int dir_flags = O_RDONLY | O_DIRECTORY;
#ifdef O_CLOEXEC
    dir_flags |= O_CLOEXEC;
#endif
    ScopedFd dir_fd(::open(allowed_dir, dir_flags));
    if (!dir_fd) {
        return (errno == ENOTDIR || errno == EACCES || errno == ELOOP) ? MK_ERR_SECURITY : MK_ERR_IO;
    }
    struct stat st_root{};
    if (::fstat(dir_fd.get(), &st_root) != 0 || !S_ISDIR(st_root.st_mode)) {
        return MK_ERR_SECURITY;
    }

    const char * rel = nullptr;
    if (req_path[0] == '/') {
        size_t raw_len = std::strlen(allowed_dir);
        while (raw_len > 1u && allowed_dir[raw_len - 1u] == '/') --raw_len;
        if (raw_len == 1u && allowed_dir[0] == '/') {
            rel = req_path + 1u;
        } else if (allowed_dir[0] == '/' &&
                   std::strncmp(req_path, allowed_dir, raw_len) == 0 &&
                   req_path[raw_len] == '/') {
            rel = req_path + raw_len + 1u;
        } else {
            char * canon = ::realpath(allowed_dir, nullptr);
            if (canon != nullptr) {
                size_t canon_len = std::strlen(canon);
                while (canon_len > 1u && canon[canon_len - 1u] == '/') canon[--canon_len] = '\0';
                if (canon_len == 1u && canon[0] == '/') {
                    rel = req_path + 1u;
                } else if (std::strncmp(req_path, canon, canon_len) == 0 && req_path[canon_len] == '/') {
                    rel = req_path + canon_len + 1u;
                }
                std::free(canon);
            }
        }
        if (rel == nullptr || rel[0] == '\0') {
            return MK_ERR_SECURITY;
        }
    } else {
        rel = req_path;
    }

    const char * p = rel;
    while (*p != '\0') {
        const char * slash = std::strchr(p, '/');
        const size_t comp_len = slash ? static_cast<size_t>(slash - p) : std::strlen(p);
        char comp[256];
        if (comp_len == 0u || comp_len >= sizeof(comp)) return MK_ERR_SECURITY;
        if ((comp_len == 1u && p[0] == '.') || (comp_len == 2u && p[0] == '.' && p[1] == '.')) {
            return MK_ERR_SECURITY;
        }
        std::memcpy(comp, p, comp_len);
        comp[comp_len] = '\0';
        if (slash != nullptr) {
            ScopedFd next_fd(::openat(dir_fd.get(), comp, dir_flags | O_NOFOLLOW));
            if (!next_fd) {
                return (errno == ELOOP || errno == ENOTDIR || errno == EACCES) ? MK_ERR_SECURITY : MK_ERR_IO;
            }
            dir_fd = std::move(next_fd);
            p = slash + 1u;
            if (*p == '\0') return MK_ERR_SECURITY;
        } else {
            std::memcpy(out_leaf, comp, comp_len + 1u);
            out_dir_fd = std::move(dir_fd);
            return MK_OK;
        }
    }
    return MK_ERR_SECURITY;
}

mk_status_t open_confined_leaf_fd(
    int dir_fd,
    const char * leaf_name,
    size_t max_bytes,
    bool optional,
    ScopedFd & out_fd,
    struct stat & out_st,
    bool & out_found,
    uint64_t * out_oversized_bytes = nullptr) noexcept {
    out_fd.reset();
    std::memset(&out_st, 0, sizeof(out_st));
    out_found = false;
    if (out_oversized_bytes != nullptr) *out_oversized_bytes = 0u;
    if (dir_fd < 0 || !leaf_name || leaf_name[0] == '\0' || max_bytes == 0u || max_bytes > MK_HARD_MAX_PAGE_BYTES) {
        return MK_ERR_INVALID_ARG;
    }

    int leaf_flags = O_RDONLY | O_NOFOLLOW;
#ifdef O_CLOEXEC
    leaf_flags |= O_CLOEXEC;
#endif
#ifdef O_NONBLOCK
    leaf_flags |= O_NONBLOCK;
#endif
    ScopedFd leaf_fd(::openat(dir_fd, leaf_name, leaf_flags));
    if (!leaf_fd) {
        if (optional && errno == ENOENT) return MK_OK;
        return (errno == ELOOP || errno == EACCES || errno == EISDIR) ? MK_ERR_SECURITY : MK_ERR_IO;
    }

    struct stat st_buf{};
    if (::fstat(leaf_fd.get(), &st_buf) != 0) return MK_ERR_IO;
    if (!S_ISREG(st_buf.st_mode)) return MK_ERR_SECURITY;
    if (st_buf.st_size < 0) return MK_ERR_SIZE_LIMIT;
    if (static_cast<uint64_t>(st_buf.st_size) > static_cast<uint64_t>(max_bytes)) {
        if (out_oversized_bytes != nullptr) *out_oversized_bytes = static_cast<uint64_t>(st_buf.st_size);
        return MK_ERR_SIZE_LIMIT;
    }
    out_fd = std::move(leaf_fd);
    out_st = st_buf;
    out_found = true;
    return MK_OK;
}

mk_status_t read_confined_leaf_direct(
    int dir_fd,
    const char * leaf_name,
    size_t max_bytes,
    bool optional,
    std::vector<uint8_t> & out_data,
    bool & out_found,
    bool compute_digests,
    uint32_t & out_crc32,
    uint8_t out_sha256[MK_SHA256_BYTES],
    MongrelKvFileIdentity * out_id,
    bool * out_id_stable,
    uint64_t * out_oversized_bytes = nullptr) noexcept {
    auto reset_outputs = [&]() noexcept {
        out_data.clear();
        out_found = false;
        if (compute_digests) {
            out_crc32 = 0u;
            std::memset(out_sha256, 0, MK_SHA256_BYTES);
        }
        if (out_id != nullptr) *out_id = MongrelKvFileIdentity{};
        if (out_id_stable != nullptr) *out_id_stable = false;
    };
    reset_outputs();
    if (out_oversized_bytes != nullptr) *out_oversized_bytes = 0u;

    ScopedFd leaf_fd;
    struct stat st_before{};
    bool found = false;
    const mk_status_t ost = open_confined_leaf_fd(
        dir_fd, leaf_name, max_bytes, optional, leaf_fd, st_before, found, out_oversized_bytes);
    if (ost != MK_OK) return ost;
    if (!found) {
        if (out_id_stable != nullptr) *out_id_stable = true;
        return MK_OK;
    }

    const MongrelKvFileIdentity id_before = file_identity_from_stat(st_before);

    try {
        const size_t initial_size = static_cast<size_t>(st_before.st_size);
        static constexpr size_t kReadChunk = 4u * 1024u * 1024u;  // L3-resident chunk for fused read + hash
        out_data.resize(initial_size);

        uint32_t crc = 0u;
        mk_fast::Sha256 sha;
        size_t total = 0u;

        for (;;) {
            if (total == out_data.size()) {
                // Probe for EOF or file growth past fstat st_size (still bounded by max_bytes).
                uint8_t extra[4096];
                const ssize_t n = ::read(leaf_fd.get(), extra, sizeof(extra));
                if (n < 0) {
                    if (errno == EINTR) continue;
                    reset_outputs();
                    return MK_ERR_IO;
                }
                if (n == 0) break;
                if (static_cast<size_t>(n) > max_bytes - total) {
                    if (out_oversized_bytes != nullptr) {
                        struct stat st_grow{};
                        if (::fstat(leaf_fd.get(), &st_grow) == 0 && S_ISREG(st_grow.st_mode) &&
                            st_grow.st_size > 0 && static_cast<uint64_t>(st_grow.st_size) > static_cast<uint64_t>(max_bytes)) {
                            *out_oversized_bytes = static_cast<uint64_t>(st_grow.st_size);
                        } else {
                            *out_oversized_bytes = static_cast<uint64_t>(total) + static_cast<uint64_t>(n);
                        }
                    }
                    reset_outputs();
                    return MK_ERR_SIZE_LIMIT;
                }
                const size_t grown = (out_data.size() <= max_bytes / 2u) ? (out_data.size() * 2u) : max_bytes;
                const size_t next_cap = std::min(max_bytes, std::max(total + static_cast<size_t>(n), grown + 65536u));
                out_data.resize(next_cap);
                std::memcpy(out_data.data() + total, extra, static_cast<size_t>(n));
                if (compute_digests) {
                    crc = mk_fast::crc32_update(crc, out_data.data() + total, static_cast<size_t>(n));
                    sha.update(out_data.data() + total, static_cast<size_t>(n));
                }
                total += static_cast<size_t>(n);
                continue;
            }
            const size_t want = std::min(kReadChunk, out_data.size() - total);
            const ssize_t n = ::read(leaf_fd.get(), out_data.data() + total, want);
            if (n < 0) {
                if (errno == EINTR) continue;
                reset_outputs();
                return MK_ERR_IO;
            }
            if (n == 0) break;
            if (compute_digests) {
                crc = mk_fast::crc32_update(crc, out_data.data() + total, static_cast<size_t>(n));
                sha.update(out_data.data() + total, static_cast<size_t>(n));
            }
            total += static_cast<size_t>(n);
        }

        // Capture identity directly from the open descriptor after reading to EOF (eliminates ABA race).
        struct stat st_after{};
        const bool fstat_after_ok = (::fstat(leaf_fd.get(), &st_after) == 0 && S_ISREG(st_after.st_mode));
        const MongrelKvFileIdentity id_after = fstat_after_ok ? file_identity_from_stat(st_after) : id_before;

        out_data.resize(total);
        if (compute_digests) {
            out_crc32 = crc;
            sha.final(out_sha256);
        }
        if (out_id != nullptr) *out_id = id_after;
        if (out_id_stable != nullptr) {
            *out_id_stable = fstat_after_ok &&
                             (id_before == id_after) &&
                             (static_cast<uint64_t>(total) == id_after.size);
        }
        out_found = true;
        return MK_OK;
    } catch (const std::bad_alloc &) {
        reset_outputs();
        return MK_ERR_ALLOC;
    } catch (...) {
        reset_outputs();
        return MK_ERR_ALLOC;
    }
}

bool probe_confined_leaf_posix(
    int dir_fd,
    const char * leaf,
    size_t max_bytes,
    bool optional,
    MongrelKvFileIdentity & out_id) noexcept {
    out_id = MongrelKvFileIdentity{};
    ScopedFd leaf_fd;
    struct stat st{};
    bool found = false;
    if (open_confined_leaf_fd(dir_fd, leaf, max_bytes, optional, leaf_fd, st, found) != MK_OK) {
        return false;
    }
    if (found) out_id = file_identity_from_stat(st);
    return true;
}

bool probe_confined_single_across_dirs_posix(
    const std::vector<std::string> & allowed_dirs,
    const std::string & req_path,
    size_t max_bytes,
    size_t & out_dir_index,
    MongrelKvFileIdentity & out_id) noexcept {
    out_dir_index = MongrelKvBundleFileIdentity::kNoDirIndex;
    out_id = MongrelKvFileIdentity{};
    if (req_path.empty() || req_path.find('\0') != std::string::npos) return false;
    for (size_t i = 0; i < allowed_dirs.size(); ++i) {
        const auto & dir = allowed_dirs[i];
        if (dir.empty()) continue;
        ScopedFd dir_fd;
        char leaf[256];
        if (open_confined_parent_dirfd(dir.c_str(), req_path.c_str(), dir_fd, leaf) != MK_OK) continue;
        if (probe_confined_leaf_posix(dir_fd.get(), leaf, max_bytes, /*optional=*/false, out_id)) {
            out_dir_index = i;
            return true;
        }
    }
    return false;
}
#else
bool stat_file_identity_windows(
    const std::filesystem::path & p, size_t max_bytes, bool optional, MongrelKvFileIdentity & out_id) {
    out_id = MongrelKvFileIdentity{};
    const HANDLE h = ::CreateFileW(
        p.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        OPEN_EXISTING,
        FILE_FLAG_OPEN_REPARSE_POINT,
        nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        const DWORD err = ::GetLastError();
        return optional && (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND);
    }
    BY_HANDLE_FILE_INFORMATION info{};
    const BOOL ok = ::GetFileInformationByHandle(h, &info);
    ::CloseHandle(h);
    if (!ok) return false;
    if ((info.dwFileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY)) != 0) {
        return false;
    }
    const uint64_t fsize =
        (static_cast<uint64_t>(info.nFileSizeHigh) << 32u) | static_cast<uint64_t>(info.nFileSizeLow);
    if (fsize > static_cast<uint64_t>(max_bytes)) return false;
    out_id.present = true;
    out_id.dev = static_cast<uint64_t>(info.dwVolumeSerialNumber);
    out_id.ino = (static_cast<uint64_t>(info.nFileIndexHigh) << 32u) | static_cast<uint64_t>(info.nFileIndexLow);
    out_id.size = fsize;
    out_id.mtime_sec = static_cast<int64_t>(info.ftLastWriteTime.dwHighDateTime);
    out_id.mtime_nsec = static_cast<int64_t>(info.ftLastWriteTime.dwLowDateTime);
    out_id.ctime_sec = 0;
    out_id.ctime_nsec = 0;
    return true;
}
#endif

}  // namespace

struct MongrelKvHostCache::Impl {
    std::atomic<uint64_t> generation{1u};
    mutable std::mutex mu;

    using DigestList = std::list<std::pair<MongrelKvDigestCacheKey, MongrelKvVerifiedMetaEntry>>;
    DigestList digest_lru;
    std::unordered_map<MongrelKvDigestCacheKey, DigestList::iterator, DigestKeyHash> digest_map;
    uint64_t digest_hits = 0;
    uint64_t digest_misses = 0;

    using PathList = std::list<std::pair<MongrelKvImmutablePathKey, MongrelKvImmutablePathEntry>>;
    PathList path_lru;
    std::unordered_map<MongrelKvImmutablePathKey, PathList::iterator, ImmutablePathKeyHash> path_map;
    size_t path_bytes = 0;
    uint64_t path_hits = 0;
    uint64_t path_misses = 0;
};

MongrelKvHostCache::MongrelKvHostCache() : impl_(std::make_unique<Impl>()) {}
MongrelKvHostCache::~MongrelKvHostCache() = default;
MongrelKvHostCache::MongrelKvHostCache(MongrelKvHostCache &&) noexcept = default;
MongrelKvHostCache & MongrelKvHostCache::operator=(MongrelKvHostCache &&) noexcept = default;

bool MongrelKvDigestCacheKey::operator==(const MongrelKvDigestCacheKey & o) const noexcept {
    return page_crc32 == o.page_crc32 &&
           page_size == o.page_size &&
           has_manifest == o.has_manifest &&
           has_raw == o.has_raw &&
           page_sha256 == o.page_sha256 &&
           manifest_sha256 == o.manifest_sha256 &&
           raw_sha256 == o.raw_sha256 &&
           policy_sha256 == o.policy_sha256;
}

bool MongrelKvImmutablePathKey::operator==(const MongrelKvImmutablePathKey & o) const noexcept {
    return allowed_dirs_sha256 == o.allowed_dirs_sha256 &&
           policy_sha256 == o.policy_sha256 &&
           page_path == o.page_path &&
           manifest_path == o.manifest_path &&
           raw_path == o.raw_path;
}

uint64_t MongrelKvHostCache::generation() const noexcept {
    return impl_ ? impl_->generation.load(std::memory_order_acquire) : 0u;
}

void MongrelKvHostCache::invalidate() {
    if (!impl_) return;
    auto & st = *impl_;
    std::lock_guard<std::mutex> lk(st.mu);
    st.generation.fetch_add(1u, std::memory_order_acq_rel);
    st.digest_map.clear();
    st.digest_lru.clear();
    st.path_map.clear();
    st.path_lru.clear();
    st.path_bytes = 0u;
}

MongrelKvCacheStats MongrelKvHostCache::stats() const {
    MongrelKvCacheStats out;
    if (!impl_) return out;
    auto & st = *impl_;
    std::lock_guard<std::mutex> lk(st.mu);
    out.digest_hits = st.digest_hits;
    out.digest_misses = st.digest_misses;
    out.immutable_path_hits = st.path_hits;
    out.immutable_path_misses = st.path_misses;
    out.digest_entries = st.digest_map.size();
    out.immutable_path_entries = st.path_map.size();
    out.immutable_path_bytes = st.path_bytes;
    out.generation = st.generation.load(std::memory_order_acquire);
    return out;
}

bool MongrelKvHostCache::lookup_digest(const MongrelKvDigestCacheKey & key, MongrelKvVerifiedMetaEntry & out) {
    if (!impl_) return false;
    auto & st = *impl_;
    std::lock_guard<std::mutex> lk(st.mu);
    const auto it = st.digest_map.find(key);
    if (it == st.digest_map.end()) {
        ++st.digest_misses;
        return false;
    }
    st.digest_lru.splice(st.digest_lru.begin(), st.digest_lru, it->second);
    out = it->second->second;
    ++st.digest_hits;
    return true;
}

void MongrelKvHostCache::insert_digest(const MongrelKvDigestCacheKey & key, const MongrelKvVerifiedMetaEntry & entry) {
    if (!impl_) return;
    auto & st = *impl_;
    std::lock_guard<std::mutex> lk(st.mu);
    const auto it = st.digest_map.find(key);
    if (it != st.digest_map.end()) {
        it->second->second = entry;
        st.digest_lru.splice(st.digest_lru.begin(), st.digest_lru, it->second);
        return;
    }
    while (st.digest_lru.size() >= kMongrelKvDigestMetaCacheMaxEntries) {
        st.digest_map.erase(st.digest_lru.back().first);
        st.digest_lru.pop_back();
    }
    st.digest_lru.emplace_front(key, entry);
    st.digest_map.emplace(key, st.digest_lru.begin());
}

bool MongrelKvHostCache::lookup_immutable_path(
    const MongrelKvImmutablePathKey & key,
    const MongrelKvBundleFileIdentity & current_id,
    MongrelKvImmutablePathEntry & out) {
    if (!impl_ || !current_id.page.present) return false;
    auto & st = *impl_;
    std::lock_guard<std::mutex> lk(st.mu);
    const auto it = st.path_map.find(key);
    if (it == st.path_map.end()) {
        ++st.path_misses;
        return false;
    }
    const uint64_t cur_gen = st.generation.load(std::memory_order_acquire);
    if (it->second->second.generation != cur_gen || !(it->second->second.file_id == current_id)) {
        const size_t sz = it->second->second.shared_page ? it->second->second.shared_page->size() : 0u;
        st.path_bytes = (st.path_bytes >= sz) ? (st.path_bytes - sz) : 0u;
        st.path_lru.erase(it->second);
        st.path_map.erase(it);
        ++st.path_misses;
        return false;
    }
    st.path_lru.splice(st.path_lru.begin(), st.path_lru, it->second);
    out = it->second->second;
    ++st.path_hits;
    return true;
}

void MongrelKvHostCache::insert_immutable_path(
    const MongrelKvImmutablePathKey & key,
    const MongrelKvImmutablePathEntry & entry,
    uint64_t expected_generation) {
    if (!impl_ || !entry.file_id.page.present) return;
    const size_t entry_bytes = entry.shared_page ? entry.shared_page->size() : 0u;
    if (entry_bytes == 0u || entry_bytes > kMongrelKvImmutablePathCacheMaxBytes) return;

    auto & st = *impl_;
    std::lock_guard<std::mutex> lk(st.mu);
    const uint64_t cur_gen = st.generation.load(std::memory_order_acquire);
    if (expected_generation != cur_gen) {
        // An invalidation raced with disk read/verification: drop stale bytes.
        return;
    }
    MongrelKvImmutablePathEntry stamped = entry;
    stamped.generation = cur_gen;

    const auto it = st.path_map.find(key);
    if (it != st.path_map.end()) {
        const size_t old_b = it->second->second.shared_page ? it->second->second.shared_page->size() : 0u;
        st.path_bytes = (st.path_bytes >= old_b) ? (st.path_bytes - old_b) : 0u;
        st.path_lru.erase(it->second);
        st.path_map.erase(it);
    }
    while (!st.path_lru.empty() &&
           (st.path_lru.size() >= kMongrelKvImmutablePathCacheMaxEntries ||
            st.path_bytes + entry_bytes > kMongrelKvImmutablePathCacheMaxBytes)) {
        const size_t drop_b = st.path_lru.back().second.shared_page ? st.path_lru.back().second.shared_page->size() : 0u;
        st.path_bytes = (st.path_bytes >= drop_b) ? (st.path_bytes - drop_b) : 0u;
        st.path_map.erase(st.path_lru.back().first);
        st.path_lru.pop_back();
    }
    st.path_lru.emplace_front(key, std::move(stamped));
    st.path_map.emplace(key, st.path_lru.begin());
    st.path_bytes += entry_bytes;
}

void MongrelKvHostCache::evict_immutable_path(const MongrelKvImmutablePathKey & key) {
    if (!impl_) return;
    auto & st = *impl_;
    std::lock_guard<std::mutex> lk(st.mu);
    const auto it = st.path_map.find(key);
    if (it == st.path_map.end()) return;
    const size_t old_b = it->second->second.shared_page ? it->second->second.shared_page->size() : 0u;
    st.path_bytes = (st.path_bytes >= old_b) ? (st.path_bytes - old_b) : 0u;
    st.path_lru.erase(it->second);
    st.path_map.erase(it);
}

bool mongrelkv_stat_confined_bundle_identity(
    const std::vector<std::string> & allowed_dirs,
    const std::string & page_path,
    const std::string & manifest_path,
    const std::string & raw_path,
    size_t max_page_bytes,
    MongrelKvBundleFileIdentity & out_id) {
    out_id = MongrelKvBundleFileIdentity{};
    if (allowed_dirs.empty() || page_path.empty() || page_path.find('\0') != std::string::npos ||
        max_page_bytes == 0u || max_page_bytes > MK_HARD_MAX_PAGE_BYTES) {
        return false;
    }
#if !defined(_WIN32)
    if (!mk_has_confined_posix_loader()) return false;
    MongrelKvBundleFileIdentity id{};
    bool found_page = false;
    for (size_t dir_idx = 0; dir_idx < allowed_dirs.size(); ++dir_idx) {
        const auto & dir = allowed_dirs[dir_idx];
        if (dir.empty()) continue;
        ScopedFd dir_fd;
        char leaf[256];
        if (open_confined_parent_dirfd(dir.c_str(), page_path.c_str(), dir_fd, leaf) != MK_OK) continue;
        MongrelKvBundleFileIdentity cand{};
        if (!probe_confined_leaf_posix(dir_fd.get(), leaf, max_page_bytes, /*optional=*/false, cand.page)) {
            continue;
        }

        const size_t leaf_len = std::strlen(leaf);
        const char * dot = std::strrchr(leaf, '.');
        const size_t stem_len = (dot != nullptr && dot > leaf) ? static_cast<size_t>(dot - leaf) : leaf_len;
        auto probe_sidecar = [&](size_t prefix_len, const char * suffix, size_t max_b,
                                 MongrelKvFileIdentity & dst) noexcept -> bool {
            const size_t suf_len = std::strlen(suffix);
            char sidecar[300];
            if (prefix_len + suf_len >= sizeof(sidecar)) return true;
            std::memcpy(sidecar, leaf, prefix_len);
            std::memcpy(sidecar + prefix_len, suffix, suf_len + 1u);
            return probe_confined_leaf_posix(dir_fd.get(), sidecar, max_b, /*optional=*/true, dst);
        };

        // Always apply the exact same auto-sidecar readability & size checks as read_confined_bundle_streaming_with_id
        // so a directory with an unreadable/symlink/oversized sidecar is skipped identically to loading.
        if (!probe_sidecar(stem_len, ".raw", max_page_bytes, cand.raw)) continue;
        if (!probe_sidecar(stem_len, ".manifest.json", MK_MAX_MANIFEST_BYTES, cand.manifest)) continue;
        if (!cand.manifest.present) {
            if (!probe_sidecar(leaf_len, ".manifest.json", MK_MAX_MANIFEST_BYTES, cand.manifest)) continue;
        }

        cand.page_dir_index = dir_idx;
        cand.raw_dir_index = cand.raw.present ? dir_idx : MongrelKvBundleFileIdentity::kNoDirIndex;
        cand.manifest_dir_index = cand.manifest.present ? dir_idx : MongrelKvBundleFileIdentity::kNoDirIndex;
        id = cand;
        found_page = true;
        break;
    }
    if (!found_page) return false;

    if (!manifest_path.empty()) {
        if (!probe_confined_single_across_dirs_posix(
                allowed_dirs, manifest_path, MK_MAX_MANIFEST_BYTES, id.manifest_dir_index, id.manifest)) {
            return false;
        }
    }
    if (!raw_path.empty()) {
        if (!probe_confined_single_across_dirs_posix(
                allowed_dirs, raw_path, max_page_bytes, id.raw_dir_index, id.raw)) {
            return false;
        }
    }
    out_id = id;
    return true;
#else
    auto resolve_win = [&](const std::string & req, size_t max_b, size_t & out_dir_idx,
                           std::filesystem::path & out_p, MongrelKvFileIdentity & out_fid) -> bool {
        out_dir_idx = MongrelKvBundleFileIdentity::kNoDirIndex;
        out_fid = MongrelKvFileIdentity{};
        if (req.empty() || req.find('\0') != std::string::npos) return false;
        const std::filesystem::path rp(req);
        for (const auto & part : rp) {
            if (part == "..") return false;
        }
        for (size_t i = 0; i < allowed_dirs.size(); ++i) {
            const auto & dir = allowed_dirs[i];
            if (dir.empty()) continue;
            const std::filesystem::path root(dir);
            std::error_code ec;
            if (std::filesystem::is_symlink(root, ec) || !std::filesystem::is_directory(root, ec)) continue;
            const std::filesystem::path cand = rp.is_absolute() ? rp : (root / rp);
            const auto rel = cand.lexically_relative(root);
            if (rel.empty() || *rel.begin() == "..") continue;
            if (stat_file_identity_windows(cand, max_b, /*optional=*/false, out_fid)) {
                out_dir_idx = i;
                out_p = cand;
                return true;
            }
        }
        return false;
    };
    MongrelKvBundleFileIdentity id{};
    std::filesystem::path page_p;
    if (!resolve_win(page_path, max_page_bytes, id.page_dir_index, page_p, id.page)) return false;
    if (!raw_path.empty()) {
        std::filesystem::path raw_p;
        if (!resolve_win(raw_path, max_page_bytes, id.raw_dir_index, raw_p, id.raw)) return false;
    } else {
        auto raw_sc = page_p;
        raw_sc.replace_extension(".raw");
        if (!stat_file_identity_windows(raw_sc, max_page_bytes, /*optional=*/true, id.raw)) return false;
        id.raw_dir_index = id.raw.present ? id.page_dir_index : MongrelKvBundleFileIdentity::kNoDirIndex;
    }
    if (!manifest_path.empty()) {
        std::filesystem::path man_p;
        if (!resolve_win(manifest_path, MK_MAX_MANIFEST_BYTES, id.manifest_dir_index, man_p, id.manifest)) {
            return false;
        }
    } else {
        auto man_stem = page_p;
        man_stem.replace_extension(".manifest.json");
        if (!stat_file_identity_windows(man_stem, MK_MAX_MANIFEST_BYTES, /*optional=*/true, id.manifest)) return false;
        if (!id.manifest.present) {
            std::filesystem::path man_full(page_p.native() + L".manifest.json");
            if (!stat_file_identity_windows(man_full, MK_MAX_MANIFEST_BYTES, /*optional=*/true, id.manifest)) {
                return false;
            }
        }
        id.manifest_dir_index = id.manifest.present ? id.page_dir_index : MongrelKvBundleFileIdentity::kNoDirIndex;
    }
    out_id = id;
    return true;
#endif
}

std::array<uint8_t, kMongrelKvSha256Bytes> mongrelkv_policy_digest(
    const MongrelKvConfig & cfg, const MongrelKvResolvedLimits & limits) {
    mk_fast::Sha256 h;
    static constexpr char kDomain[] = "tqllm.mongrelkv.policy.v1";
    h.update(reinterpret_cast<const uint8_t *>(kDomain), sizeof(kDomain) - 1u);
    hash_len_bytes(h, cfg.hmac_key.data(), cfg.hmac_key.size());
    hash_u64(h, limits.disk_bytes);
    hash_u64(h, limits.inline_bytes);
    hash_u64(h, limits.decoded_bytes);
    hash_u8(h, cfg.require_manifest ? 1u : 0u);
    hash_u8(h, cfg.require_checksum ? 1u : 0u);
    hash_u8(h, cfg.require_system_prompt_sha256 ? 1u : 0u);
    hash_str(h, cfg.expected_system_prompt_sha256);
    hash_u8(h, cfg.require_base_fingerprint ? 1u : 0u);
    hash_str(h, cfg.expected_vo_basis_sha256);
    hash_u8(h, cfg.check_is_oscar_rv_folded ? 1u : 0u);
    hash_u8(h, cfg.expected_is_oscar_rv_folded ? 1u : 0u);
    hash_str(h, cfg.expected_model_fingerprint);
    hash_str(h, cfg.expected_tokenizer_fingerprint);
    hash_str(h, cfg.expected_adapter_fingerprint);
    hash_str(h, cfg.expected_prefix_token_sha256);
    std::array<uint8_t, kMongrelKvSha256Bytes> out{};
    h.final(out.data());
    return out;
}

std::array<uint8_t, kMongrelKvSha256Bytes> mongrelkv_policy_digest(const MongrelKvConfig & cfg) {
    return mongrelkv_policy_digest(
        cfg, {cfg.max_page_bytes, cfg.max_inline_bytes, cfg.max_decoded_bytes,
              MongrelKvLimitSource::Default, MongrelKvLimitSource::Default, MongrelKvLimitSource::Default});
}

std::array<uint8_t, kMongrelKvSha256Bytes> mongrelkv_allowed_dirs_digest(const std::vector<std::string> & dirs) {
    mk_fast::Sha256 h;
    static constexpr char kDomain[] = "tqllm.mongrelkv.dirs.v1";
    h.update(reinterpret_cast<const uint8_t *>(kDomain), sizeof(kDomain) - 1u);
    hash_u64(h, dirs.size());
    for (const auto & d : dirs) hash_str(h, d);
    std::array<uint8_t, kMongrelKvSha256Bytes> out{};
    h.final(out.data());
    return out;
}

namespace mk_fast {

mk_status_t read_confined_file_with_id(
    const char * allowed_dir,
    const char * req_path,
    size_t max_bytes,
    std::vector<uint8_t> & out_bytes,
    MongrelKvFileIdentity * out_id,
    bool * out_id_stable,
    MongrelKvLimitInfo * out_limit_info) {
    out_bytes.clear();
    if (out_id != nullptr) *out_id = MongrelKvFileIdentity{};
    if (out_id_stable != nullptr) *out_id_stable = false;
    if (out_limit_info != nullptr) *out_limit_info = MongrelKvLimitInfo{};
#if defined(_WIN32)
    (void) allowed_dir; (void) req_path; (void) max_bytes;
    return MK_ERR_UNSUPPORTED;
#else
    if (!mk_has_confined_posix_loader()) return MK_ERR_UNSUPPORTED;
    if (max_bytes == 0u || max_bytes > MK_HARD_MAX_PAGE_BYTES) return MK_ERR_INVALID_ARG;
    try {
        ScopedFd dir_fd;
        char leaf[256];
        mk_status_t st = open_confined_parent_dirfd(allowed_dir, req_path, dir_fd, leaf);
        if (st != MK_OK) return st;
        bool found = false;
        uint32_t ignored_crc = 0u;
        uint8_t ignored_sha[MK_SHA256_BYTES];
        uint64_t oversized_bytes = 0u;
        st = read_confined_leaf_direct(
            dir_fd.get(), leaf, max_bytes, /*optional=*/false,
            out_bytes, found, /*compute_digests=*/false, ignored_crc, ignored_sha,
            out_id, out_id_stable, &oversized_bytes);
        if (st == MK_ERR_SIZE_LIMIT && oversized_bytes > 0u && out_limit_info != nullptr) {
            out_limit_info->required_bytes = oversized_bytes;
            out_limit_info->limit_bytes = static_cast<uint64_t>(max_bytes);
            out_limit_info->blob_exceeded = true;
        }
        return st;
    } catch (const std::bad_alloc &) {
        out_bytes.clear();
        return MK_ERR_ALLOC;
    } catch (...) {
        out_bytes.clear();
        return MK_ERR_ALLOC;
    }
#endif
}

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
    MongrelKvLimitInfo * out_limit_info) {
    auto clear_outputs = [&]() noexcept {
        out_page.clear();
        out_page_crc32 = 0u;
        std::memset(out_page_sha256, 0, MK_SHA256_BYTES);
        out_has_manifest = false;
        out_manifest.clear();
        out_has_raw = false;
        out_raw.clear();
        if (out_id != nullptr) *out_id = MongrelKvBundleFileIdentity{};
        if (out_id_stable != nullptr) *out_id_stable = false;
    };
    clear_outputs();
    if (out_limit_info != nullptr) *out_limit_info = MongrelKvLimitInfo{};

#if defined(_WIN32)
    (void) allowed_dir; (void) dir_index; (void) req_path; (void) max_page_bytes;
    return MK_ERR_UNSUPPORTED;
#else
    if (!mk_has_confined_posix_loader()) return MK_ERR_UNSUPPORTED;
    if (max_page_bytes == 0u || max_page_bytes > MK_HARD_MAX_PAGE_BYTES) return MK_ERR_INVALID_ARG;

    try {
        ScopedFd dir_fd;
        char leaf[256];
        mk_status_t st = open_confined_parent_dirfd(allowed_dir, req_path, dir_fd, leaf);
        if (st != MK_OK) return st;

        MongrelKvBundleFileIdentity id{};
        bool page_found = false;
        bool page_stable = false;
        uint64_t oversized_bytes = 0u;
        st = read_confined_leaf_direct(
            dir_fd.get(), leaf, max_page_bytes, /*optional=*/false,
            out_page, page_found, /*compute_digests=*/true, out_page_crc32, out_page_sha256,
            &id.page, &page_stable, &oversized_bytes);
        if (st != MK_OK) {
            if (st == MK_ERR_SIZE_LIMIT && oversized_bytes > 0u && out_limit_info != nullptr) {
                out_limit_info->required_bytes = oversized_bytes;
                out_limit_info->limit_bytes = static_cast<uint64_t>(max_page_bytes);
                out_limit_info->blob_exceeded = true;
            }
            clear_outputs();
            return st;
        }
        id.page_dir_index = dir_index;
        bool all_stable = page_stable;

        const size_t leaf_len = std::strlen(leaf);
        const char * dot = std::strrchr(leaf, '.');
        const size_t stem_len = (dot != nullptr && dot > leaf) ? static_cast<size_t>(dot - leaf) : leaf_len;
        uint32_t ignored_crc = 0u;
        uint8_t ignored_sha[MK_SHA256_BYTES];
        auto try_sidecar = [&](size_t prefix_len, const char * suffix, size_t max_b,
                               std::vector<uint8_t> & dst, bool & found,
                               MongrelKvFileIdentity & fid, bool & stable,
                               uint64_t * sidecar_oversized) noexcept -> mk_status_t {
            fid = MongrelKvFileIdentity{};
            stable = true;
            const size_t suf_len = std::strlen(suffix);
            char sidecar[300];
            if (prefix_len + suf_len >= sizeof(sidecar)) return MK_OK;
            std::memcpy(sidecar, leaf, prefix_len);
            std::memcpy(sidecar + prefix_len, suffix, suf_len + 1u);
            return read_confined_leaf_direct(dir_fd.get(), sidecar, max_b, /*optional=*/true,
                                             dst, found, /*compute_digests=*/false, ignored_crc, ignored_sha,
                                             &fid, &stable, sidecar_oversized);
        };

        bool raw_found = false;
        bool raw_stable = true;
        uint64_t raw_oversized = 0u;
        st = try_sidecar(stem_len, ".raw", max_page_bytes, out_raw, raw_found, id.raw, raw_stable, &raw_oversized);
        if (st == MK_ERR_SIZE_LIMIT && raw_oversized > 0u && out_limit_info != nullptr) {
            out_limit_info->required_bytes = raw_oversized;
            out_limit_info->limit_bytes = static_cast<uint64_t>(max_page_bytes);
            out_limit_info->blob_exceeded = true;
        }
        if (st == MK_OK) {
            all_stable = all_stable && raw_stable;
            id.raw_dir_index = raw_found ? dir_index : MongrelKvBundleFileIdentity::kNoDirIndex;
            // Match canonical mongrelkv.cpp semantics: only report sidecars with >0 bytes.
            if (raw_found && !out_raw.empty()) {
                out_has_raw = true;
            } else {
                out_has_raw = false;
                out_raw.clear();
            }
        }
        bool manifest_found = false;
        bool manifest_stable = true;
        if (st == MK_OK) {
            st = try_sidecar(stem_len, ".manifest.json", MK_MAX_MANIFEST_BYTES,
                             out_manifest, manifest_found, id.manifest, manifest_stable, nullptr);
        }
        if (st == MK_OK && !manifest_found) {
            st = try_sidecar(leaf_len, ".manifest.json", MK_MAX_MANIFEST_BYTES,
                             out_manifest, manifest_found, id.manifest, manifest_stable, nullptr);
        }
        if (st == MK_OK) {
            all_stable = all_stable && manifest_stable;
            id.manifest_dir_index = manifest_found ? dir_index : MongrelKvBundleFileIdentity::kNoDirIndex;
            if (manifest_found && !out_manifest.empty()) {
                out_has_manifest = true;
            } else {
                out_has_manifest = false;
                out_manifest.clear();
            }
        }
        if (st != MK_OK) {
            clear_outputs();
            return st;
        }
        if (out_id != nullptr) *out_id = id;
        if (out_id_stable != nullptr) *out_id_stable = all_stable;
        return MK_OK;
    } catch (const std::bad_alloc &) {
        clear_outputs();
        return MK_ERR_ALLOC;
    } catch (...) {
        clear_outputs();
        return MK_ERR_ALLOC;
    }
#endif
}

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
    std::vector<uint8_t> & out_raw) {
    return read_confined_bundle_streaming_with_id(
        allowed_dir, 0u, req_path, max_page_bytes,
        out_page, out_page_crc32, out_page_sha256,
        out_has_manifest, out_manifest, out_has_raw, out_raw,
        nullptr, nullptr);
}

bool mul_arr_u64(const uint64_t * vals, size_t n, uint64_t & out_v) noexcept {
    uint64_t acc = 1u;
    for (size_t k = 0; k < n; ++k) {
        if (!mul_u64(acc, vals[k], acc)) return false;
    }
    out_v = acc;
    return true;
}

mk_status_t resolve_fast_limits(
    size_t max_blob_bytes, size_t max_decoded_bytes,
    size_t & out_blob, size_t & out_decoded) noexcept {
    if (max_blob_bytes > 0u) {
        if (max_blob_bytes > MK_HARD_MAX_PAGE_BYTES) return MK_ERR_SIZE_LIMIT;
        out_blob = max_blob_bytes;
    } else if (const mk_status_t st = mk_resolve_max_page_bytes(&out_blob); st != MK_OK) {
        return st;
    }
    if (max_decoded_bytes > 0u) {
        if (max_decoded_bytes > MK_HARD_MAX_DECODED_BYTES) return MK_ERR_SIZE_LIMIT;
        out_decoded = max_decoded_bytes;
    } else if (const mk_status_t st = mk_resolve_max_decoded_bytes(&out_decoded); st != MK_OK) {
        return st;
    }
    return MK_OK;
}

mk_status_t hybrid_kv_tensor_bytes(
    uint8_t kv_type, uint32_t n_pos, uint32_t n_kv_heads, uint32_t head_dim,
    size_t max_blob_bytes, size_t & out) {
    if (head_dim == 0u) return MK_ERR_BAD_HEADER;
    size_t hb = 0u;
    if (kv_type == MK_HYBRID_KV_F16) {
        uint64_t f2[2] = {head_dim, 2u};
        const mk_status_t st = checked_byte_len(f2, 2u, MK_HARD_MAX_PAGE_BYTES, hb);
        if (st != MK_OK) return st;
    } else if (kv_type == MK_HYBRID_KV_Q8_0) {
        if ((head_dim % 32u) != 0u) return MK_ERR_BAD_HEADER;
        uint64_t f2[2] = {head_dim / 32u, 34u};
        const mk_status_t st = checked_byte_len(f2, 2u, MK_HARD_MAX_PAGE_BYTES, hb);
        if (st != MK_OK) return st;
    } else {
        return MK_ERR_BAD_QUANT;
    }
    uint64_t f3[3] = {n_pos, n_kv_heads, hb};
    return checked_byte_len(f3, 3u, max_blob_bytes, out);
}

mk_status_t mhsp_validate_metadata_only(
    const uint8_t * data,
    size_t len,
    mk_hybrid_envelope_t & out_env,
    uint32_t & out_n_pos,
    size_t max_blob_bytes,
    size_t max_decoded_bytes,
    MongrelKvLimitInfo * out_limit_info) {
    std::memset(&out_env, 0, sizeof(out_env));
    out_n_pos = 0u;
    if (out_limit_info) *out_limit_info = MongrelKvLimitInfo{};
    if (!data) return MK_ERR_INVALID_ARG;

    size_t eff_blob = 0u, eff_decoded = 0u;
    mk_status_t st = resolve_fast_limits(max_blob_bytes, max_decoded_bytes, eff_blob, eff_decoded);
    if (st != MK_OK) return st;
    if (len > eff_blob) {
        if (out_limit_info) {
            out_limit_info->required_bytes = static_cast<uint64_t>(len);
            out_limit_info->limit_bytes = static_cast<uint64_t>(eff_blob);
            out_limit_info->blob_exceeded = true;
        }
        return MK_ERR_SIZE_LIMIT;
    }
    if (len < 4u) return MK_ERR_TRUNCATED;
    if (std::memcmp(data, "MHSP", 4u) != 0) return MK_ERR_BAD_MAGIC;

    mk_hybrid_envelope_t env{};
    st = mk_hybrid_envelope_decode_bounded(data, len, eff_blob, &env);
    if (st != MK_OK) return st;

    const size_t fh_len = static_cast<size_t>(env.header_bytes) - MK_HYBRID_ENVELOPE_BYTES;
    if (fh_len != MK_MHSP_FIXED_HEADER_BYTES) return MK_ERR_BAD_HEADER;

    const uint8_t * fh = data + MK_HYBRID_ENVELOPE_BYTES;
    const uint8_t * payload = data + env.header_bytes;
    const size_t payload_len = static_cast<size_t>(env.payload_bytes);

    mk_mhsp_header_t h{};
    h.hidden          = read_u32_le(fh + 0u);
    h.n_layers        = read_u32_le(fh + 4u);
    h.n_qsa           = read_u32_le(fh + 8u);
    h.n_gdn           = read_u32_le(fh + 12u);
    h.n_kv_heads      = read_u32_le(fh + 16u);
    h.head_dim        = read_u32_le(fh + 20u);
    h.idx_hd          = read_u32_le(fh + 24u);
    h.idx_kpool       = read_u32_le(fh + 28u);
    h.ple_index       = read_u32_le(fh + 32u);
    h.hc              = read_u32_le(fh + 36u);
    h.gdn_nk          = read_u32_le(fh + 40u);
    h.gdn_nv          = read_u32_le(fh + 44u);
    h.gdn_dk          = read_u32_le(fh + 48u);
    h.gdn_dv          = read_u32_le(fh + 52u);
    h.gdn_dconv       = read_u32_le(fh + 56u);
    h.ple_conv_k      = read_u32_le(fh + 60u);
    h.ple_ngram       = read_u32_le(fh + 64u);
    h.vocab           = read_u32_le(fh + 68u);
    h.kv_type         = fh[72u];
    h.has_mtp         = fh[73u];
    h.enable_thinking = fh[74u];
    h.reserved        = fh[75u];

    if (h.enable_thinking != 0u || h.reserved != 0u) return MK_ERR_BAD_FLAGS;
    if (h.has_mtp > 1u || h.hidden == 0u || h.head_dim == 0u ||
        h.n_kv_heads == 0u || h.vocab == 0u || h.gdn_dconv == 0u || h.ple_conv_k == 0u) {
        return MK_ERR_BAD_HEADER;
    }
    const uint32_t max_layers = (h.has_mtp != 0u) ? 65535u : 65536u;
    if (h.n_layers > max_layers ||
        (static_cast<uint64_t>(h.n_qsa) + static_cast<uint64_t>(h.n_gdn)) != static_cast<uint64_t>(h.n_layers)) {
        return MK_ERR_BAD_HEADER;
    }
    if ((h.n_layers > 0u && h.ple_index >= h.n_layers) || h.ple_ngram > 64u) return MK_ERR_BAD_HEADER;
    if (h.kv_type != MK_HYBRID_KV_F16 && h.kv_type != MK_HYBRID_KV_Q8_0) return MK_ERR_BAD_QUANT;

    size_t kv_bytes = 0u;
    st = hybrid_kv_tensor_bytes(h.kv_type, env.n_pos, h.n_kv_heads, h.head_dim, eff_blob, kv_bytes);
    if (st != MK_OK) return st;

    uint64_t kv_fp32_pair_bytes = 0u, conv_el_u64 = 0u, state_el_u64 = 0u;
    uint64_t ple_el_u64 = 0u, nextn_el_u64 = 0u, ring_el_u64 = 0u;
    uint64_t f4[4] = {8u, env.n_pos, h.n_kv_heads, h.head_dim};
    if (!mul_arr_u64(f4, 4u, kv_fp32_pair_bytes)) return MK_ERR_OVERFLOW;

    uint64_t gdn_keys = 0u, gdn_vals = 0u, gdn_c = 0u;
    if (!mul_u64(h.gdn_nk, h.gdn_dk, gdn_keys) || !mul_u64(gdn_keys, 2u, gdn_keys) ||
        !mul_u64(h.gdn_nv, h.gdn_dv, gdn_vals) || !add_u64(gdn_keys, gdn_vals, gdn_c)) {
        return MK_ERR_OVERFLOW;
    }
    f4[0] = static_cast<uint64_t>(h.gdn_dconv - 1u); f4[1] = gdn_c;
    if (!mul_arr_u64(f4, 2u, conv_el_u64)) return MK_ERR_OVERFLOW;
    f4[0] = h.gdn_nv; f4[1] = h.gdn_dk; f4[2] = h.gdn_dv;
    if (!mul_arr_u64(f4, 3u, state_el_u64)) return MK_ERR_OVERFLOW;
    f4[0] = static_cast<uint64_t>(h.ple_conv_k - 1u); f4[1] = h.ple_ngram; f4[2] = h.hc; f4[3] = h.hidden;
    if (!mul_arr_u64(f4, 4u, ple_el_u64)) return MK_ERR_OVERFLOW;
    f4[0] = h.hc; f4[1] = h.hidden;
    if (!mul_arr_u64(f4, 2u, nextn_el_u64)) return MK_ERR_OVERFLOW;
    f4[0] = MK_MHSP_INDEXER_RING_ENTRIES; f4[1] = h.idx_hd;
    if (!mul_arr_u64(f4, 2u, ring_el_u64)) return MK_ERR_OVERFLOW;

    uint64_t ple_bytes_u64 = 0u, tok_hist_bytes_u64 = 0u, nextn_bytes_u64 = 0u;
    if (!mul_u64(ple_el_u64, 4u, ple_bytes_u64) ||
        !mul_u64(env.n_pos, 4u, tok_hist_bytes_u64) ||
        !mul_u64(nextn_el_u64, 4u, nextn_bytes_u64)) {
        return MK_ERR_OVERFLOW;
    }

    uint64_t expected_rows_u64 = 0u;
    if (!add_u64(h.n_layers, h.has_mtp, expected_rows_u64)) return MK_ERR_OVERFLOW;
    if (expected_rows_u64 > static_cast<uint64_t>(payload_len / MK_MHSP_LAYER_ROW_BYTES)) {
        uint64_t min_dec = static_cast<uint64_t>(env.header_bytes);
        const uint64_t kv_layers = static_cast<uint64_t>(h.n_qsa) + static_cast<uint64_t>(h.has_mtp);
        uint64_t kv_min = 0u;
        if ((kv_layers > 0u && !mul_u64(kv_layers, kv_fp32_pair_bytes, kv_min)) ||
            !add_u64(min_dec, kv_min, min_dec) ||
            !add_u64(min_dec, ple_bytes_u64, min_dec) ||
            !add_u64(min_dec, tok_hist_bytes_u64, min_dec) ||
            !add_u64(min_dec, nextn_bytes_u64, min_dec)) {
            return MK_ERR_OVERFLOW;
        }
        if (min_dec > static_cast<uint64_t>(eff_decoded)) {
            // Do not populate out_limit_info: row table is truncated so min_dec is only a lower bound.
            return MK_ERR_SIZE_LIMIT;
        }
        return MK_ERR_TRUNCATED;
    }
    const size_t expected_rows = static_cast<size_t>(expected_rows_u64);
    std::vector<mk_mhsp_layer_row_t> rows(expected_rows);
    std::vector<uint8_t> seen(h.n_layers, 0u);
    uint32_t qsa_rows = 0u, gdn_rows = 0u, mtp_rows = 0u;
    size_t pos = 0u;

    for (size_t i = 0; i < expected_rows; ++i) {
        const uint8_t * rp = payload + pos;
        auto & r = rows[i];
        r.layer_id = read_u16_le(rp + 0u);
        r.layer_type = rp[2u];
        r.presence = rp[3u];
        r.pool_stride = read_u32_le(rp + 4u);
        r.n_pool = read_u32_le(rp + 8u);
        r.reserved = read_u32_le(rp + 12u);
        pos += MK_MHSP_LAYER_ROW_BYTES;

        if (r.layer_type != MK_MHSP_LAYER_TYPE_GDN &&
            r.layer_type != MK_MHSP_LAYER_TYPE_QSA &&
            r.layer_type != MK_MHSP_LAYER_TYPE_MTP) return MK_ERR_BAD_HEADER;
        if (r.reserved != 0u || (r.presence & static_cast<uint8_t>(~0x0Fu)) != 0u) return MK_ERR_BAD_FLAGS;
        if (r.layer_type == MK_MHSP_LAYER_TYPE_GDN) {
            if ((r.presence & static_cast<uint8_t>(~(MK_MHSP_PRESENCE_GDN | MK_MHSP_PRESENCE_CONV))) != 0u) return MK_ERR_BAD_HEADER;
            ++gdn_rows;
            if (static_cast<uint32_t>(r.layer_id) >= h.n_layers || seen[r.layer_id] != 0u) return MK_ERR_BAD_HEADER;
            seen[r.layer_id] = 1u;
        } else if (r.layer_type == MK_MHSP_LAYER_TYPE_QSA) {
            if ((r.presence & static_cast<uint8_t>(~(MK_MHSP_PRESENCE_KV | MK_MHSP_PRESENCE_INDEXER))) != 0u) return MK_ERR_BAD_HEADER;
            ++qsa_rows;
            if (static_cast<uint32_t>(r.layer_id) >= h.n_layers || seen[r.layer_id] != 0u) return MK_ERR_BAD_HEADER;
            seen[r.layer_id] = 1u;
        } else {
            if ((r.presence & static_cast<uint8_t>(~MK_MHSP_PRESENCE_KV)) != 0u) return MK_ERR_BAD_HEADER;
            ++mtp_rows;
            if (static_cast<uint32_t>(r.layer_id) != h.n_layers) return MK_ERR_BAD_HEADER;
        }
        if (r.pool_stride == 0u || r.n_pool != (env.n_pos / r.pool_stride)) return MK_ERR_BAD_HEADER;
        if ((r.presence & MK_MHSP_PRESENCE_INDEXER) != 0u) {
            if (h.idx_hd == 0u || h.idx_kpool == 0u || r.pool_stride > 64u || r.pool_stride != h.idx_kpool) {
                return MK_ERR_BAD_HEADER;
            }
        }
    }
    if (qsa_rows != h.n_qsa || gdn_rows != h.n_gdn || mtp_rows != static_cast<uint32_t>(h.has_mtp)) {
        return MK_ERR_BAD_HEADER;
    }

    size_t wire_sb = 0u, conv_b = 0u, ring_b = 0u;
    uint64_t fp32_sb = 0u, conv_b_u64 = 0u, ring_b_u64 = 0u;
    bool have_gdn_sizes = false, have_conv_size = false, have_ring_size = false;
    bool gdn_wire_overflow = false;

    uint64_t expected_body = 0u, expanded_body = 0u, expanded_total = 0u;
    for (size_t i = 0; i < expected_rows; ++i) {
        const uint8_t p = rows[i].presence;
        if ((p & MK_MHSP_PRESENCE_KV) != 0u) {
            uint64_t kv_pair = 0u;
            if (!mul_u64(2u, kv_bytes, kv_pair) ||
                !add_u64(expected_body, kv_pair, expected_body) ||
                !add_u64(expanded_body, kv_fp32_pair_bytes, expanded_body)) return MK_ERR_OVERFLOW;
        }
        if ((p & MK_MHSP_PRESENCE_INDEXER) != 0u) {
            if (!have_ring_size) {
                if (!mul_u64(ring_el_u64, 4u, ring_b_u64)) return MK_ERR_OVERFLOW;
                have_ring_size = true;
            }
            uint64_t pooled_b = 0u;
            f4[0] = rows[i].n_pool; f4[1] = h.idx_hd; f4[2] = 4u;
            if (!mul_arr_u64(f4, 3u, pooled_b)) return MK_ERR_OVERFLOW;
            if (!add_u64(expected_body, ring_b_u64, expected_body) ||
                !add_u64(expected_body, pooled_b, expected_body) ||
                !add_u64(expanded_body, ring_b_u64, expanded_body) ||
                !add_u64(expanded_body, pooled_b, expanded_body)) return MK_ERR_OVERFLOW;
        }
        if ((p & MK_MHSP_PRESENCE_CONV) != 0u) {
            if (!have_conv_size) {
                if (!mul_u64(conv_el_u64, 4u, conv_b_u64)) return MK_ERR_OVERFLOW;
                have_conv_size = true;
            }
            if (!add_u64(expected_body, conv_b_u64, expected_body) ||
                !add_u64(expanded_body, conv_b_u64, expanded_body)) return MK_ERR_OVERFLOW;
        }
        if ((p & MK_MHSP_PRESENCE_GDN) != 0u) {
            if (!have_gdn_sizes) {
                if (!mul_u64(state_el_u64, 4u, fp32_sb)) return MK_ERR_OVERFLOW;
                if (state_el_u64 <= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
                    const mk_status_t wst = mk_hybrid_recurrent_encoded_len(
                        static_cast<size_t>(state_el_u64), env.recurrent_quant, &wire_sb);
                    if (wst == MK_ERR_SIZE_LIMIT) {
                        gdn_wire_overflow = true;
                    } else if (wst != MK_OK) {
                        return wst;
                    }
                } else {
                    gdn_wire_overflow = true;
                }
                have_gdn_sizes = true;
            }
            if (!add_u64(expanded_body, fp32_sb, expanded_body)) return MK_ERR_OVERFLOW;
            if (!gdn_wire_overflow && !add_u64(expected_body, wire_sb, expected_body)) return MK_ERR_OVERFLOW;
        }
    }
    uint64_t row_table_b = 0u;
    if (!mul_u64(static_cast<uint64_t>(expected_rows), MK_MHSP_LAYER_ROW_BYTES, row_table_b) ||
        !add_u64(static_cast<uint64_t>(env.header_bytes), row_table_b, expanded_total) ||
        !add_u64(expanded_total, expanded_body, expanded_total) ||
        !add_u64(expanded_total, ple_bytes_u64, expanded_total) ||
        !add_u64(expanded_total, tok_hist_bytes_u64, expanded_total) ||
        !add_u64(expanded_total, nextn_bytes_u64, expanded_total)) return MK_ERR_OVERFLOW;
    if (expanded_total > static_cast<uint64_t>(eff_decoded)) {
        if (out_limit_info) {
            out_limit_info->required_bytes = expanded_total;
            out_limit_info->limit_bytes = static_cast<uint64_t>(eff_decoded);
            out_limit_info->decoded_exceeded = true;
        }
        return MK_ERR_SIZE_LIMIT;
    }
    if (gdn_wire_overflow) return MK_ERR_SIZE_LIMIT;
    if (!add_u64(expected_body, ple_bytes_u64, expected_body) ||
        !add_u64(expected_body, tok_hist_bytes_u64, expected_body) ||
        !add_u64(expected_body, nextn_bytes_u64, expected_body)) return MK_ERR_OVERFLOW;
    if (expected_body != static_cast<uint64_t>(payload_len - pos)) {
        return (expected_body > static_cast<uint64_t>(payload_len - pos)) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
    }
    const size_t max_sz = std::numeric_limits<size_t>::max();
    if (ring_el_u64 > max_sz || conv_el_u64 > max_sz || state_el_u64 > max_sz ||
        ple_el_u64 > max_sz || nextn_el_u64 > max_sz ||
        ring_b_u64 > max_sz || conv_b_u64 > max_sz ||
        ple_bytes_u64 > max_sz || tok_hist_bytes_u64 > max_sz || nextn_bytes_u64 > max_sz) {
        return MK_ERR_OVERFLOW;
    }
    const size_t ring_el = static_cast<size_t>(ring_el_u64), conv_el = static_cast<size_t>(conv_el_u64);
    const size_t state_el = static_cast<size_t>(state_el_u64), ple_el = static_cast<size_t>(ple_el_u64);
    const size_t nextn_el = static_cast<size_t>(nextn_el_u64);
    ring_b = static_cast<size_t>(ring_b_u64);
    conv_b = static_cast<size_t>(conv_b_u64);
    const size_t ple_bytes = static_cast<size_t>(ple_bytes_u64), tok_hist_bytes = static_cast<size_t>(tok_hist_bytes_u64);
    const size_t nextn_bytes = static_cast<size_t>(nextn_bytes_u64);

    // Section 1: QSA / MTP KV in-place finiteness check (delegated to canonical <mongrelkv.h>, zero copies).
    for (size_t i = 0; i < expected_rows; ++i) {
        if ((rows[i].presence & MK_MHSP_PRESENCE_KV) != 0u) {
            st = mk_hybrid_kv_validate_finite(payload + pos, kv_bytes, h.kv_type, env.n_pos, h.n_kv_heads, h.head_dim);
            if (st != MK_OK) return st;
            pos += kv_bytes;
            st = mk_hybrid_kv_validate_finite(payload + pos, kv_bytes, h.kv_type, env.n_pos, h.n_kv_heads, h.head_dim);
            if (st != MK_OK) return st;
            pos += kv_bytes;
        }
    }
    // Section 2: Indexer state in-place finiteness check (zero copies).
    for (size_t i = 0; i < expected_rows; ++i) {
        if ((rows[i].presence & MK_MHSP_PRESENCE_INDEXER) != 0u) {
            if ((st = validate_f32_wire_finite(payload + pos, ring_el)) != MK_OK) return st;
            pos += ring_b;
            const size_t pooled_el = static_cast<size_t>(rows[i].n_pool) * static_cast<size_t>(h.idx_hd);
            if ((st = validate_f32_wire_finite(payload + pos, pooled_el)) != MK_OK) return st;
            pos += pooled_el * 4u;
        }
    }
    // Section 3: GDN conv_state + recurrent state in-place wire check (ZERO FP32 dequant/alloc).
    for (size_t i = 0; i < expected_rows; ++i) {
        const uint8_t p = rows[i].presence;
        if ((p & MK_MHSP_PRESENCE_CONV) != 0u) {
            if ((st = validate_f32_wire_finite(payload + pos, conv_el)) != MK_OK) return st;
            pos += conv_b;
        }
        if ((p & MK_MHSP_PRESENCE_GDN) != 0u) {
            if ((st = validate_recurrent_wire_finite(payload + pos, wire_sb, state_el, env.recurrent_quant)) != MK_OK) return st;
            pos += wire_sb;
        }
    }
    // Section 4: PLE conv_state, tok_hist + prefix_token_sha256, last_h_nextn.
    if ((st = validate_f32_wire_finite(payload + pos, ple_el)) != MK_OK) return st;
    pos += ple_bytes;

    const uint8_t * tok_wire = payload + pos;
    for (size_t i = 0; i < static_cast<size_t>(env.n_pos); ++i) {
        const int32_t tok = read_i32_le(payload + pos);
        pos += 4u;
        if (tok < 0 || static_cast<uint64_t>(static_cast<uint32_t>(tok)) >= static_cast<uint64_t>(h.vocab)) {
            return MK_ERR_BAD_HEADER;
        }
    }
    uint8_t tok_sha[MK_SHA256_BYTES];
    mk_fast::sha256(tok_wire, tok_hist_bytes, tok_sha);
    if (!mk_ct_eq(tok_sha, env.prefix_token_sha256, MK_SHA256_BYTES)) return MK_ERR_DIGEST_MISMATCH;

    if ((st = validate_f32_wire_finite(payload + pos, nextn_el)) != MK_OK) return st;
    pos += nextn_bytes;
    if (pos != payload_len) return MK_ERR_TRAILING_BYTES;

    out_env = env;
    out_n_pos = env.n_pos;
    return MK_OK;
}

mk_status_t chsp_validate_metadata_only(
    const uint8_t * data,
    size_t len,
    mk_hybrid_envelope_t & out_env,
    uint32_t & out_n_pos,
    size_t max_blob_bytes,
    size_t max_decoded_bytes,
    MongrelKvLimitInfo * out_limit_info) {
    std::memset(&out_env, 0, sizeof(out_env));
    out_n_pos = 0u;
    if (out_limit_info) *out_limit_info = MongrelKvLimitInfo{};
    if (!data) return MK_ERR_INVALID_ARG;

    size_t eff_blob = 0u, eff_decoded = 0u;
    mk_status_t st = resolve_fast_limits(max_blob_bytes, max_decoded_bytes, eff_blob, eff_decoded);
    if (st != MK_OK) return st;
    if (len > eff_blob) {
        if (out_limit_info) {
            out_limit_info->required_bytes = static_cast<uint64_t>(len);
            out_limit_info->limit_bytes = static_cast<uint64_t>(eff_blob);
            out_limit_info->blob_exceeded = true;
        }
        return MK_ERR_SIZE_LIMIT;
    }
    if (len < 4u) return MK_ERR_TRUNCATED;
    if (std::memcmp(data, "CHSP", 4u) != 0) return MK_ERR_BAD_MAGIC;

    mk_hybrid_envelope_t env{};
    st = mk_hybrid_envelope_decode_bounded(data, len, eff_blob, &env);
    if (st != MK_OK) return st;

    const size_t fh_len = static_cast<size_t>(env.header_bytes) - MK_HYBRID_ENVELOPE_BYTES;
    if (fh_len < MK_CHSP_FIXED_HEADER_BYTES) return MK_ERR_TRUNCATED;

    const uint8_t * fh = data + MK_HYBRID_ENVELOPE_BYTES;
    const uint8_t * payload = data + env.header_bytes;
    const size_t payload_len = static_cast<size_t>(env.payload_bytes);

    mk_chsp_header_t h{};
    h.hidden                = read_u32_le(fh + 0u);
    h.n_mamba               = read_u32_le(fh + 4u);
    h.n_attn                = read_u32_le(fh + 8u);
    h.n_heads               = read_u32_le(fh + 12u);
    h.n_kv_heads            = read_u32_le(fh + 16u);
    h.head_dim              = read_u32_le(fh + 20u);
    h.rope_dim              = read_u32_le(fh + 24u);
    h.ssm_conv_kernel       = read_u32_le(fh + 28u);
    h.ssm_inner_size        = read_u32_le(fh + 32u);
    h.ssm_n_groups          = read_u32_le(fh + 36u);
    h.ssm_state_size        = read_u32_le(fh + 40u);
    h.ssm_n_heads           = read_u32_le(fh + 44u);
    h.ssm_head_dim          = read_u32_le(fh + 48u);
    h.kv_type               = fh[52u];
    h.last_hidden_valid     = fh[53u];
    h.position_contract_len = read_u16_le(fh + 54u);
    h.layer_pattern_len     = read_u16_le(fh + 56u);

    const size_t need_fh = MK_CHSP_FIXED_HEADER_BYTES +
                           static_cast<size_t>(h.position_contract_len) +
                           static_cast<size_t>(h.layer_pattern_len);
    if (need_fh != fh_len) return (need_fh > fh_len) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;

    const uint8_t * pc = fh + MK_CHSP_FIXED_HEADER_BYTES;
    const uint8_t * lp = pc + h.position_contract_len;
    for (size_t i = 0; i < static_cast<size_t>(h.position_contract_len); ++i) {
        if (pc[i] < 0x20u || pc[i] > 0x7Eu) return MK_ERR_BAD_HEADER;
    }
    if (h.layer_pattern_len > 0u) {
        uint32_t cnt_m = 0u, cnt_a = 0u;
        for (size_t i = 0; i < static_cast<size_t>(h.layer_pattern_len); ++i) {
            const uint8_t c = lp[i];
            if (c == 'M') ++cnt_m;
            else if (c == 'A' || c == '*') ++cnt_a;
            else if (c != 'E' && c != '-') return MK_ERR_BAD_HEADER;
        }
        if (cnt_m != h.n_mamba || cnt_a != h.n_attn) return MK_ERR_BAD_HEADER;
    }

    if (h.last_hidden_valid != 1u || h.hidden == 0u || h.head_dim == 0u ||
        h.n_kv_heads == 0u || h.ssm_conv_kernel == 0u) return MK_ERR_BAD_HEADER;
    if (h.n_mamba > 65536u || h.n_attn > 65536u) return MK_ERR_BAD_HEADER;
    if (h.rope_dim != 0u && ((h.rope_dim % 2u) != 0u || h.rope_dim > h.head_dim)) return MK_ERR_BAD_HEADER;
    if (h.n_mamba > 0u) {
        uint64_t expected_inner = 0u;
        if (h.ssm_n_heads == 0u || h.ssm_head_dim == 0u || h.ssm_state_size == 0u) return MK_ERR_BAD_HEADER;
        if (!mul_u64(h.ssm_n_heads, h.ssm_head_dim, expected_inner) || expected_inner != h.ssm_inner_size) {
            return MK_ERR_BAD_HEADER;
        }
    }
    if (h.kv_type != MK_HYBRID_KV_F16 && h.kv_type != MK_HYBRID_KV_Q8_0) return MK_ERR_BAD_QUANT;

    size_t attn_bytes = 0u;
    if ((st = hybrid_kv_tensor_bytes(h.kv_type, env.n_pos, h.n_kv_heads, h.head_dim, eff_blob, attn_bytes)) != MK_OK) return st;

    uint64_t attn_fp32_pair_bytes = 0u, conv_el_u64 = 0u, ssm_el_u64 = 0u;
    uint64_t f4[4] = {8u, env.n_pos, h.n_kv_heads, h.head_dim};
    if (!mul_arr_u64(f4, 4u, attn_fp32_pair_bytes)) return MK_ERR_OVERFLOW;

    uint64_t groups = 0u, conv_dim = 0u;
    if (!mul_u64(h.ssm_n_groups, h.ssm_state_size, groups) || !mul_u64(groups, 2u, groups) ||
        !add_u64(h.ssm_inner_size, groups, conv_dim)) return MK_ERR_OVERFLOW;
    f4[0] = static_cast<uint64_t>(h.ssm_conv_kernel - 1u); f4[1] = conv_dim;
    if (!mul_arr_u64(f4, 2u, conv_el_u64)) return MK_ERR_OVERFLOW;
    f4[0] = h.ssm_n_heads; f4[1] = h.ssm_head_dim; f4[2] = h.ssm_state_size;
    if (!mul_arr_u64(f4, 3u, ssm_el_u64)) return MK_ERR_OVERFLOW;

    // Full-page expanded FP32 accounting BEFORE policy rejection or wire-truncation short-circuit.
    uint64_t exp_mamba_el = 0u, exp_mamba_layer = 0u, exp_total_mamba = 0u;
    uint64_t exp_total_attn = 0u, last_hidden_u64 = 0u, exp_total = 0u;
    if (!add_u64(conv_el_u64, ssm_el_u64, exp_mamba_el) ||
        !mul_u64(exp_mamba_el, 4u, exp_mamba_layer) ||
        !mul_u64(h.n_mamba, exp_mamba_layer, exp_total_mamba) ||
        !mul_u64(h.n_attn, attn_fp32_pair_bytes, exp_total_attn) ||
        !mul_u64(h.hidden, 4u, last_hidden_u64) ||
        !add_u64(static_cast<uint64_t>(env.header_bytes), exp_total_mamba, exp_total) ||
        !add_u64(exp_total, exp_total_attn, exp_total) ||
        !add_u64(exp_total, last_hidden_u64, exp_total)) return MK_ERR_OVERFLOW;
    if (exp_total > static_cast<uint64_t>(eff_decoded)) {
        if (out_limit_info) {
            out_limit_info->required_bytes = exp_total;
            out_limit_info->limit_bytes = static_cast<uint64_t>(eff_decoded);
            out_limit_info->decoded_exceeded = true;
        }
        return MK_ERR_SIZE_LIMIT;
    }
    const size_t max_sz = std::numeric_limits<size_t>::max();
    if (conv_el_u64 > max_sz || ssm_el_u64 > max_sz) return MK_ERR_OVERFLOW;
    const size_t conv_el = static_cast<size_t>(conv_el_u64);
    const size_t ssm_el = static_cast<size_t>(ssm_el_u64);

    size_t conv_bytes = 0u, ssm_bytes = 0u, mamba_layer_b = 0u;
    size_t total_mamba = 0u, total_attn = 0u, last_hidden_b = 0u, exp_payload = 0u;
    f4[0] = conv_el; f4[1] = 4u;
    if ((st = checked_byte_len(f4, 2u, eff_blob, conv_bytes)) != MK_OK) return st;
    if ((st = mk_hybrid_recurrent_encoded_len(ssm_el, env.recurrent_quant, &ssm_bytes)) != MK_OK) return st;
    if (ssm_bytes > eff_blob) return MK_ERR_SIZE_LIMIT;
    if (!add_size(conv_bytes, ssm_bytes, mamba_layer_b)) return MK_ERR_OVERFLOW;
    f4[0] = h.n_mamba; f4[1] = mamba_layer_b;
    if ((st = checked_byte_len(f4, 2u, eff_blob, total_mamba)) != MK_OK) return st;
    f4[0] = h.n_attn; f4[1] = 2u; f4[2] = attn_bytes;
    if ((st = checked_byte_len(f4, 3u, eff_blob, total_attn)) != MK_OK) return st;
    f4[0] = h.hidden; f4[1] = 4u;
    if ((st = checked_byte_len(f4, 2u, eff_blob, last_hidden_b)) != MK_OK) return st;
    if (!add_size(total_mamba, total_attn, exp_payload) ||
        !add_size(exp_payload, last_hidden_b, exp_payload)) return MK_ERR_OVERFLOW;
    if (exp_payload != payload_len) return (exp_payload > payload_len) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;

    // Validate all wire sections in-place with zero FP32 dequant/alloc.
    size_t pos = 0u;
    for (uint32_t i = 0; i < h.n_mamba; ++i) {
        if ((st = validate_f32_wire_finite(payload + pos, conv_el)) != MK_OK) return st;
        pos += conv_bytes;
        if ((st = validate_recurrent_wire_finite(payload + pos, ssm_bytes, ssm_el, env.recurrent_quant)) != MK_OK) return st;
        pos += ssm_bytes;
    }
    for (uint32_t i = 0; i < h.n_attn; ++i) {
        if ((st = mk_hybrid_kv_validate_finite(payload + pos, attn_bytes, h.kv_type, env.n_pos, h.n_kv_heads, h.head_dim)) != MK_OK) return st;
        pos += attn_bytes;
        if ((st = mk_hybrid_kv_validate_finite(payload + pos, attn_bytes, h.kv_type, env.n_pos, h.n_kv_heads, h.head_dim)) != MK_OK) return st;
        pos += attn_bytes;
    }
    if ((st = validate_f32_wire_finite(payload + pos, static_cast<size_t>(h.hidden))) != MK_OK) return st;
    pos += last_hidden_b;
    if (pos != payload_len) return MK_ERR_TRAILING_BYTES;

    out_env = env;
    out_n_pos = env.n_pos;
    return MK_OK;
}

}  // namespace mk_fast

namespace {

struct MkCacheFreeDeleter {
    void operator()(void * p) const noexcept {
        if (p) mk_free(p);
    }
};

MongrelKvError map_mk_cache_error(mk_status_t st, const std::string & context) {
    const std::string detail = context + ": " + mk_status_str(st);
    switch (st) {
        case MK_OK:
            return MongrelKvError::success();
        case MK_ERR_SECURITY:
        case MK_ERR_OVERFLOW:
        case MK_ERR_SIZE_LIMIT:
        case MK_ERR_IO:
        case MK_ERR_UNSUPPORTED:
            return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error", detail);
        default:
            return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid", detail);
    }
}

MongrelKvError encode_hybrid_kv_f32_to_wire(
    const std::vector<float> & vals,
    uint8_t kv_type,
    std::vector<uint8_t> & out_bytes) {
    out_bytes.clear();
    if (kv_type == MK_HYBRID_KV_F16) {
        out_bytes.resize(vals.size() * 2u);
        for (size_t i = 0; i < vals.size(); ++i) {
            uint16_t bits = 0;
            const mk_status_t st = mk_f32_to_f16_finite(vals[i], &bits);
            if (st != MK_OK) return map_mk_cache_error(st, "hybrid KV F16 encode failed");
            out_bytes[i * 2u + 0u] = static_cast<uint8_t>(bits & 0xFFu);
            out_bytes[i * 2u + 1u] = static_cast<uint8_t>((bits >> 8) & 0xFFu);
        }
        return MongrelKvError::success();
    }
    if (kv_type == MK_HYBRID_KV_Q8_0) {
        uint8_t * raw = nullptr;
        size_t raw_len = 0;
        const mk_status_t st = mk_hybrid_kv_quantize_q8_0(vals.data(), vals.size(), &raw, &raw_len);
        std::unique_ptr<void, MkCacheFreeDeleter> guard(raw);
        if (st != MK_OK) return map_mk_cache_error(st, "hybrid KV Q8_0 encode failed");
        out_bytes.assign(raw, raw + raw_len);
        return MongrelKvError::success();
    }
    return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                "unsupported hybrid wire kv_type");
}

}  // namespace

MongrelKvError encode_mhsp_page(
    const MhspHydrationPlan & plan,
    const MhspTargetContract & contract,
    uint32_t hidden_size,
    uint32_t hc,
    uint32_t gdn_nk,
    uint32_t gdn_dk,
    uint8_t kv_type,
    uint8_t rec_quant,
    std::vector<uint8_t> & out_bytes) {
    out_bytes.clear();
    if (rec_quant > 2u) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "unsupported MHSP recurrent quantization mode");
    }
    const mk_hybrid_recurrent_quant_t rq =
        rec_quant == 0u ? MK_RECURRENT_FP32
                        : (rec_quant == 1u ? MK_RECURRENT_INT8_G32 : MK_RECURRENT_BF16);

    struct EncLayerStorage {
        std::vector<uint8_t> k_wire, v_wire;
        std::vector<float> ring;
    };
    std::vector<EncLayerStorage> storage(plan.layers.size());
    std::vector<mk_mhsp_layer_t> clayers(plan.layers.size());
    uint32_t n_qsa = 0, n_gdn = 0;
    for (size_t i = 0; i < plan.layers.size(); ++i) {
        const auto & sl = plan.layers[i];
        mk_mhsp_layer_t & cl = clayers[i];
        cl = {};
        cl.row.layer_id = static_cast<uint16_t>(sl.layer_id);
        cl.row.layer_type = sl.layer_type;
        if (sl.layer_type == MK_MHSP_LAYER_TYPE_QSA) {
            ++n_qsa;
            if (auto e = encode_hybrid_kv_f32_to_wire(sl.k_f32, kv_type, storage[i].k_wire); !e.ok()) return e;
            if (auto e = encode_hybrid_kv_f32_to_wire(sl.v_f32, kv_type, storage[i].v_wire); !e.ok()) return e;
            cl.row.presence = MK_MHSP_PRESENCE_KV;
            cl.row.pool_stride = 1u;
            cl.row.n_pool = plan.n_pos;
            cl.k_bytes = storage[i].k_wire.data();
            cl.v_bytes = storage[i].v_wire.data();
            cl.kv_bytes_len = storage[i].k_wire.size();
            if (sl.has_indexer && contract.idx_head_dim > 0 && contract.idx_pool_stride > 0) {
                const size_t hd = static_cast<size_t>(contract.idx_head_dim);
                const uint32_t take = std::min<uint32_t>(
                    std::min<uint32_t>(sl.idx_ring_len, plan.n_pos),
                    MK_MHSP_INDEXER_RING_ENTRIES);
                if (static_cast<size_t>(take) > std::numeric_limits<size_t>::max() / hd ||
                    sl.idx_ring_linearized.size() < static_cast<size_t>(take) * hd) {
                    return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                                "MHSP indexer ring buffer shorter than idx_ring_len * idx_head_dim");
                }
                storage[i].ring.assign(static_cast<size_t>(MK_MHSP_INDEXER_RING_ENTRIES) * hd, 0.0f);
                const uint32_t start_pos = plan.n_pos - take;
                for (uint32_t r = 0; r < take; ++r) {
                    const uint32_t slot = (start_pos + r) % MK_MHSP_INDEXER_RING_ENTRIES;
                    std::memcpy(
                        storage[i].ring.data() + static_cast<size_t>(slot) * hd,
                        sl.idx_ring_linearized.data() + static_cast<size_t>(r) * hd,
                        hd * sizeof(float));
                }
                cl.row.presence |= MK_MHSP_PRESENCE_INDEXER;
                cl.row.pool_stride = contract.idx_pool_stride;
                cl.row.n_pool = sl.idx_n_pooled;
                cl.indexer_ring = storage[i].ring.data();
                cl.indexer_ring_len = storage[i].ring.size();
                cl.indexer_pooled_keys = sl.idx_pooled.empty() ? nullptr : const_cast<float *>(sl.idx_pooled.data());
                cl.indexer_pooled_len = sl.idx_pooled.size();
            }
        } else if (sl.layer_type == MK_MHSP_LAYER_TYPE_GDN) {
            ++n_gdn;
            cl.row.presence = MK_MHSP_PRESENCE_CONV | MK_MHSP_PRESENCE_GDN;
            cl.row.pool_stride = 1u;
            cl.row.n_pool = plan.n_pos;
            cl.gdn_conv_state = const_cast<float *>(sl.conv_state.data());
            cl.gdn_conv_len = sl.conv_state.size();
            cl.gdn_state = const_cast<float *>(sl.gdn_state.data());
            cl.gdn_state_len = sl.gdn_state.size();
        }
    }

    std::vector<int32_t> tok_i32(plan.tok_hist.size());
    std::vector<uint8_t> tok_le(plan.tok_hist.size() * 4u);
    for (size_t i = 0; i < plan.tok_hist.size(); ++i) {
        tok_i32[i] = static_cast<int32_t>(plan.tok_hist[i]);
        tok_le[i * 4u + 0u] = static_cast<uint8_t>(plan.tok_hist[i] & 0xFFu);
        tok_le[i * 4u + 1u] = static_cast<uint8_t>((plan.tok_hist[i] >> 8) & 0xFFu);
        tok_le[i * 4u + 2u] = static_cast<uint8_t>((plan.tok_hist[i] >> 16) & 0xFFu);
        tok_le[i * 4u + 3u] = static_cast<uint8_t>((plan.tok_hist[i] >> 24) & 0xFFu);
    }
    std::vector<float> nextn_zero(static_cast<size_t>(hc) * hidden_size, 0.0f);

    mk_mhsp_page_t page{};
    page.envelope.n_pos = plan.n_pos;
    page.envelope.tmax = plan.tmax > 0 ? plan.tmax : std::max<uint32_t>(plan.n_pos, contract.context_length);
    mk_fast::sha256(tok_le.empty() ? nullptr : tok_le.data(), tok_le.size(), page.envelope.prefix_token_sha256);
    page.header.hidden = hidden_size;
    page.header.n_layers = static_cast<uint32_t>(clayers.size());
    page.header.n_qsa = n_qsa;
    page.header.n_gdn = n_gdn;
    page.header.n_kv_heads = contract.qsa_kv_heads;
    page.header.head_dim = contract.qsa_head_dim;
    page.header.idx_hd = contract.idx_head_dim;
    page.header.idx_kpool = contract.idx_pool_stride;
    page.header.ple_index = plan.has_ple ? plan.ple_index : 0u;
    page.header.hc = hc;
    page.header.gdn_nk = gdn_nk;
    page.header.gdn_nv = contract.gdn_n_heads;
    page.header.gdn_dk = gdn_dk;
    page.header.gdn_dv = contract.gdn_head_dim;
    page.header.gdn_dconv = contract.gdn_conv_kernel;
    page.header.ple_conv_k = plan.has_ple ? contract.ple_conv_k : 1u;
    page.header.ple_ngram = plan.has_ple ? contract.ple_ngram : 0u;
    page.header.vocab = contract.vocab_size;
    page.header.kv_type = kv_type;
    page.header.has_mtp = 0u;
    page.layers = clayers.data();
    page.n_layer_rows = clayers.size();
    page.ple_conv = plan.ple_conv.empty() ? nullptr : const_cast<float *>(plan.ple_conv.data());
    page.ple_conv_len = plan.ple_conv.size();
    page.tok_hist = tok_i32.data();
    page.tok_hist_len = tok_i32.size();
    page.last_h_nextn = nextn_zero.empty() ? nullptr : nextn_zero.data();
    page.last_h_nextn_len = nextn_zero.size();

    uint8_t * raw = nullptr;
    size_t raw_len = 0;
    const mk_status_t st = mk_mhsp_encode(&page, rq, &raw, &raw_len);
    std::unique_ptr<void, MkCacheFreeDeleter> guard(raw);
    if (st != MK_OK) return map_mk_cache_error(st, "MHSP encode failed");
    out_bytes.assign(raw, raw + raw_len);
    return MongrelKvError::success();
}

MongrelKvError encode_chsp_page(
    const ChspHydrationPlan & plan,
    const ChspTargetContract & contract,
    uint32_t hidden_size,
    uint32_t n_heads,
    uint32_t ssm_n_groups,
    uint32_t ssm_inner_size,
    uint8_t kv_type,
    uint8_t rec_quant,
    std::vector<uint8_t> & out_bytes) {
    out_bytes.clear();
    if (rec_quant > 2u) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "unsupported CHSP recurrent quantization mode");
    }
    if (contract.expected_layer_pattern.size() > 65535u) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "CHSP layer_pattern exceeds maximum wire length");
    }
    const mk_hybrid_recurrent_quant_t rq =
        rec_quant == 0u ? MK_RECURRENT_FP32
                        : (rec_quant == 1u ? MK_RECURRENT_INT8_G32 : MK_RECURRENT_BF16);

    std::vector<mk_chsp_mamba_layer_t> mamba_rows(plan.mamba_layers.size());
    for (size_t i = 0; i < plan.mamba_layers.size(); ++i) {
        mamba_rows[i].conv_state = const_cast<float *>(plan.mamba_layers[i].conv_state.data());
        mamba_rows[i].conv_len = plan.mamba_layers[i].conv_state.size();
        mamba_rows[i].ssm_state = const_cast<float *>(plan.mamba_layers[i].ssm_state.data());
        mamba_rows[i].ssm_len = plan.mamba_layers[i].ssm_state.size();
    }
    struct AttnWire { std::vector<uint8_t> k, v; };
    std::vector<AttnWire> attn_wire(plan.attn_layers.size());
    std::vector<mk_chsp_attn_layer_t> attn_rows(plan.attn_layers.size());
    for (size_t i = 0; i < plan.attn_layers.size(); ++i) {
        if (auto e = encode_hybrid_kv_f32_to_wire(plan.attn_layers[i].k_f32, kv_type, attn_wire[i].k); !e.ok()) return e;
        if (auto e = encode_hybrid_kv_f32_to_wire(plan.attn_layers[i].v_f32, kv_type, attn_wire[i].v); !e.ok()) return e;
        attn_rows[i].k_bytes = attn_wire[i].k.data();
        attn_rows[i].v_bytes = attn_wire[i].v.data();
        attn_rows[i].kv_bytes_len = attn_wire[i].k.size();
    }

    static const char kPureNope[] = "pure_nope";
    std::vector<uint8_t> pos_contract(kPureNope, kPureNope + sizeof(kPureNope) - 1u);
    std::vector<uint8_t> layer_pat(contract.expected_layer_pattern.begin(), contract.expected_layer_pattern.end());

    mk_chsp_page_t page{};
    page.envelope.n_pos = plan.n_pos;
    page.envelope.tmax = plan.tmax > 0 ? plan.tmax : std::max<uint32_t>(plan.n_pos, contract.context_length);
    page.header.hidden = hidden_size;
    page.header.n_heads = std::max<uint32_t>(n_heads, contract.attn_kv_heads);
    page.header.n_mamba = static_cast<uint32_t>(mamba_rows.size());
    page.header.n_attn = static_cast<uint32_t>(attn_rows.size());
    page.header.n_kv_heads = contract.attn_kv_heads;
    page.header.head_dim = contract.attn_head_dim;
    page.header.ssm_n_heads = contract.ssm_n_heads;
    page.header.ssm_head_dim = contract.ssm_head_dim;
    page.header.ssm_state_size = contract.ssm_d_state;
    page.header.ssm_n_groups = ssm_n_groups;
    page.header.ssm_conv_kernel = contract.ssm_conv_kernel;
    page.header.ssm_inner_size = ssm_inner_size;
    page.header.rope_dim = 0u;
    page.header.kv_type = kv_type;
    page.header.last_hidden_valid = plan.last_hidden.empty() ? 0u : 1u;
    page.header.position_contract = pos_contract.data();
    page.header.position_contract_len = static_cast<uint16_t>(pos_contract.size());
    page.header.layer_pattern = layer_pat.empty() ? nullptr : layer_pat.data();
    page.header.layer_pattern_len = static_cast<uint16_t>(layer_pat.size());
    page.mamba_layers = mamba_rows.empty() ? nullptr : mamba_rows.data();
    page.n_mamba_layers = mamba_rows.size();
    page.attn_layers = attn_rows.empty() ? nullptr : attn_rows.data();
    page.n_attn_layers = attn_rows.size();
    page.last_hidden = plan.last_hidden.empty() ? nullptr : const_cast<float *>(plan.last_hidden.data());
    page.last_hidden_len = plan.last_hidden.size();

    uint8_t * raw = nullptr;
    size_t raw_len = 0;
    const mk_status_t st = mk_chsp_encode(&page, rq, &raw, &raw_len);
    std::unique_ptr<void, MkCacheFreeDeleter> guard(raw);
    if (st != MK_OK) return map_mk_cache_error(st, "CHSP encode failed");
    out_bytes.assign(raw, raw + raw_len);
    return MongrelKvError::success();
}

}  // namespace tqllm
