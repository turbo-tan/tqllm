#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <mongrelkv.h>

#include "mongrelkv.hpp"
#include "mongrelkv_cache.hpp"
#include "mongrelkv_fast.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <set>
#include <unordered_map>

#if !defined(_WIN32)
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace tqllm {

static_assert(kMongrelKvSha256Bytes == MK_SHA256_BYTES,
              "kMongrelKvSha256Bytes must match MK_SHA256_BYTES");
static_assert(kMongrelKvMaxPageBytes == MK_MAX_PAGE_BYTES &&
              kMongrelKvDefaultDecodedBytes == MK_MAX_DECODED_BYTES &&
              kMongrelKvHardMaxPageBytes == MK_HARD_MAX_PAGE_BYTES &&
              kMongrelKvHardMaxDecodedBytes == MK_HARD_MAX_DECODED_BYTES,
              "MongrelKV C++ byte-limit constants must match <mongrelkv.h>");

namespace {

// RAII wrappers for canonical C11 allocations (zero leaks on early error return).
struct MkFreeDeleter {
    void operator()(void * p) const noexcept {
        if (p) mk_free(p);
    }
};

struct MkMhspGuard {
    mk_mhsp_page_t page{};
    ~MkMhspGuard() { mk_mhsp_page_free(&page); }
};

struct MkChspGuard {
    mk_chsp_page_t page{};
    ~MkChspGuard() { mk_chsp_page_free(&page); }
};

struct MkManifestGuard {
    mk_manifest_t manifest{};
    bool active = false;
    ~MkManifestGuard() {
        if (active) mk_manifest_free(&manifest);
    }
};

struct MkBaseFpGuard {
    mk_base_fingerprint_t fp{};
    ~MkBaseFpGuard() { mk_base_fingerprint_free(&fp); }
};

std::string to_lower_trimmed(std::string s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    s = s.substr(b, e - b);
    for (char & c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

MongrelKvError map_mk_error(mk_status_t st, const std::string & context) {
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

// Read a regular file (operator-trusted path, e.g. --mongrel-kv-base-fingerprint / --mongrel-kv-hmac-key-file)
// with bounded size and S_ISREG validation so FIFOs/devices fail closed.
// When `secret_file` is true (HMAC key file), additionally enforces O_NOFOLLOW and rejects
// group/world-accessible Unix permissions (`(st.st_mode & 0077) != 0`).
MongrelKvError read_trusted_regular_file(
    const std::string & path,
    size_t max_bytes,
    bool secret_file,
    std::vector<uint8_t> & out) {
    out.clear();
    if (path.empty()) {
        return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                    "trusted file path must not be empty");
    }
#if !defined(_WIN32)
    int flags = O_RDONLY;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
#ifdef O_NONBLOCK
    flags |= O_NONBLOCK;
#endif
#ifdef O_NOFOLLOW
    if (secret_file) flags |= O_NOFOLLOW;
#endif
    const int fd = ::open(path.c_str(), flags);
    if (fd < 0) {
        return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                    "cannot open file '" + path + "'");
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                    "file '" + path + "' is not a regular file");
    }
    if (secret_file && (st.st_mode & 0077) != 0) {
        ::close(fd);
        return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                    "secret key file '" + path + "' must not be group/world-accessible (expected 0600 or 0400)");
    }
    uint8_t chunk[8192];
    for (;;) {
        const ssize_t n = ::read(fd, chunk, sizeof(chunk));
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                        "read failed on '" + path + "'");
        }
        if (n == 0) break;
        if (out.size() + static_cast<size_t>(n) > max_bytes) {
            ::close(fd);
            out.clear();
            return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                        "file '" + path + "' exceeds size ceiling");
        }
        out.insert(out.end(), chunk, chunk + n);
    }
    ::close(fd);
    return MongrelKvError::success();
#else
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                    "cannot open file '" + path + "'");
    }
    char chunk[8192];
    while (ifs.read(chunk, sizeof(chunk)) || ifs.gcount() > 0) {
        const auto n = static_cast<size_t>(ifs.gcount());
        if (out.size() + n > max_bytes) {
            out.clear();
            return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                        "file '" + path + "' exceeds size ceiling");
        }
        out.insert(out.end(), reinterpret_cast<const uint8_t *>(chunk),
                   reinterpret_cast<const uint8_t *>(chunk) + n);
    }
    return MongrelKvError::success();
#endif
}

template <typename TryDirFn>
MongrelKvError try_confined_dirs(
    const std::vector<std::string> & allowed_dirs,
    const std::string & req_path,
    MongrelKvLimitSource limit_source,
    TryDirFn && try_dir) {
    if (allowed_dirs.empty()) {
        return MongrelKvError::make(MongrelKvErrorKind::Disabled, "mongrel_kv_disabled",
                                    "disk page loading disabled: configure --enable-mongrel-kv-dir");
    }
    if (!mk_has_confined_posix_loader()) {
        return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                    "confined POSIX openat(O_NOFOLLOW) loader unavailable on this platform");
    }
    if (req_path.empty() || req_path.find('\0') != std::string::npos) {
        return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                    "page path must be non-empty without NUL bytes");
    }
    bool saw_non_size_security = false;
    mk_fast::MongrelKvLimitInfo size_limit_info{};
    mk_status_t last_err = MK_ERR_IO;
    for (size_t dir_idx = 0; dir_idx < allowed_dirs.size(); ++dir_idx) {
        const auto & dir = allowed_dirs[dir_idx];
        if (dir.empty()) continue;
        mk_fast::MongrelKvLimitInfo dir_lim{};
        const mk_status_t st = try_dir(dir_idx, dir, dir_lim);
        if (st == MK_OK) return MongrelKvError::success();
        last_err = st;
        if (st == MK_ERR_SIZE_LIMIT && dir_lim.blob_exceeded) {
            if (!size_limit_info.blob_exceeded) size_limit_info = dir_lim;
        } else if (st == MK_ERR_SECURITY || st == MK_ERR_SIZE_LIMIT || st == MK_ERR_OVERFLOW) {
            saw_non_size_security = true;
        }
    }
    if (saw_non_size_security) {
        return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                    "confined disk load rejected (path escape, symlink, FIFO, or size limit)");
    }
    if (size_limit_info.blob_exceeded) {
        size_limit_info.source = limit_source;
        return mk_fast::format_limit_error("MongrelKV disk", size_limit_info, MK_ERR_SIZE_LIMIT,
                                           "confined disk load failed");
    }
    return map_mk_error(last_err, "confined disk load failed");
}

MongrelKvError read_confined_across_dirs(
    const std::vector<std::string> & allowed_dirs, const std::string & req_path,
    size_t max_bytes, bool report_blob_limit, MongrelKvLimitSource limit_source,
    std::vector<uint8_t> & out_bytes,
    size_t * out_dir_index, MongrelKvFileIdentity * out_id, bool * out_id_stable) {
    out_bytes.clear();
    if (out_dir_index != nullptr) *out_dir_index = MongrelKvBundleFileIdentity::kNoDirIndex;
    if (out_id != nullptr) *out_id = MongrelKvFileIdentity{};
    if (out_id_stable != nullptr) *out_id_stable = false;
    return try_confined_dirs(allowed_dirs, req_path, limit_source,
                             [&](size_t dir_idx, const std::string & dir, mk_fast::MongrelKvLimitInfo & lim) {
        const mk_status_t st = mk_fast::read_confined_file_with_id(
            dir.c_str(), req_path.c_str(), max_bytes, out_bytes, out_id, out_id_stable,
            report_blob_limit ? &lim : nullptr);
        if (st == MK_OK && out_dir_index != nullptr) {
            *out_dir_index = dir_idx;
        }
        return st;
    });
}

MongrelKvError read_confined_bundle_across_dirs(
    const std::vector<std::string> & allowed_dirs, const std::string & req_path,
    size_t max_page_bytes, MongrelKvLimitSource limit_source,
    std::vector<uint8_t> & out_page, uint32_t & out_page_crc32, uint8_t out_page_sha256[MK_SHA256_BYTES],
    bool & out_has_manifest, std::vector<uint8_t> & out_manifest,
    bool & out_has_raw, std::vector<uint8_t> & out_raw,
    MongrelKvBundleFileIdentity * out_id, bool * out_id_stable) {
    out_page.clear();
    out_page_crc32 = 0u;
    std::memset(out_page_sha256, 0, MK_SHA256_BYTES);
    out_has_manifest = false;
    out_manifest.clear();
    out_has_raw = false;
    out_raw.clear();
    if (out_id != nullptr) *out_id = MongrelKvBundleFileIdentity{};
    if (out_id_stable != nullptr) *out_id_stable = false;
    return try_confined_dirs(allowed_dirs, req_path, limit_source,
                             [&](size_t dir_idx, const std::string & dir, mk_fast::MongrelKvLimitInfo & lim) {
        return mk_fast::read_confined_bundle_streaming_with_id(
            dir.c_str(), dir_idx, req_path.c_str(), max_page_bytes,
            out_page, out_page_crc32, out_page_sha256,
            out_has_manifest, out_manifest, out_has_raw, out_raw,
            out_id, out_id_stable, &lim);
    });
}

mk_rope_style_t to_c_rope_style(MongrelKvRopeStyle style) {
    switch (style) {
        case MongrelKvRopeStyle::None: return MK_ROPE_NONE;
        case MongrelKvRopeStyle::Gemma4Proportional: return MK_ROPE_PROPORTIONAL;
        case MongrelKvRopeStyle::NeoX: return MK_ROPE_NEOX;
        case MongrelKvRopeStyle::Norm: return MK_ROPE_NORM;
    }
    return MK_ROPE_NONE;
}

mk_mkkv_quant_t to_c_quant(MongrelKvQuant q) {
    switch (q) {
        case MongrelKvQuant::Bf16: return MK_MKKV_QUANT_BF16;
        case MongrelKvQuant::Int8Group32: return MK_MKKV_QUANT_INT8_G32;
        case MongrelKvQuant::Int4Group32: return MK_MKKV_QUANT_INT4_G32;
    }
    return MK_MKKV_QUANT_BF16;
}

MongrelKvError f32_vec_to_bf16_checked(const std::vector<float> & src, std::vector<uint16_t> & dst) {
    dst.resize(src.size());
    const mk_status_t st = mk_fast::f32_to_bf16_checked(src.data(), src.size(), dst.data());
    if (st != MK_OK) {
        dst.clear();
        return map_mk_error(st, "non-finite float during BF16 conversion");
    }
    return MongrelKvError::success();
}

MongrelKvError stage_hybrid_kv_planes(
    const uint8_t * k_bytes,
    const uint8_t * v_bytes,
    size_t kv_bytes_len,
    uint8_t kv_type,
    uint32_t n_pos,
    uint32_t kv_heads,
    uint32_t head_dim,
    MongrelKvStageMode stage_mode,
    const char * label,
    std::vector<float> & k_f32,
    std::vector<float> & v_f32,
    std::vector<uint16_t> & k_bf16,
    std::vector<uint16_t> & v_bf16) {
    const size_t n_elems = static_cast<size_t>(n_pos) * kv_heads * head_dim;
    if (stage_mode == MongrelKvStageMode::Bf16Direct) {
        k_bf16.resize(n_elems);
        v_bf16.resize(n_elems);
        const mk_status_t kst = mk_fast::hybrid_kv_dequant_to_bf16(
            k_bytes, kv_bytes_len, kv_type, n_pos, kv_heads, head_dim, k_bf16.data());
        if (kst != MK_OK) return map_mk_error(kst, std::string(label) + " K direct-to-BF16 dequant failed");
        const mk_status_t vst = mk_fast::hybrid_kv_dequant_to_bf16(
            v_bytes, kv_bytes_len, kv_type, n_pos, kv_heads, head_dim, v_bf16.data());
        if (vst != MK_OK) return map_mk_error(vst, std::string(label) + " V direct-to-BF16 dequant failed");
        return MongrelKvError::success();
    }
    k_f32.resize(n_elems);
    v_f32.resize(n_elems);
    const mk_status_t kst = mk_hybrid_kv_dequantize(
        k_bytes, kv_bytes_len, kv_type, n_pos, kv_heads, head_dim, k_f32.data(), k_f32.size());
    if (kst != MK_OK) return map_mk_error(kst, std::string(label) + " K dequant failed");
    const mk_status_t vst = mk_hybrid_kv_dequantize(
        v_bytes, kv_bytes_len, kv_type, n_pos, kv_heads, head_dim, v_f32.data(), v_f32.size());
    if (vst != MK_OK) return map_mk_error(vst, std::string(label) + " V dequant failed");
    if (auto e = f32_vec_to_bf16_checked(k_f32, k_bf16); !e.ok()) return e;
    return f32_vec_to_bf16_checked(v_f32, v_bf16);
}

}  // namespace

void mongrelkv_secure_wipe(void * ptr, size_t len) noexcept {
    if (!ptr || len == 0) return;
    volatile uint8_t * p = static_cast<volatile uint8_t *>(ptr);
    for (size_t i = 0; i < len; ++i) {
        p[i] = 0;
    }
}

uint32_t mongrelkv_crc32(const uint8_t * data, size_t len) {
    return mk_fast::crc32(data, len);
}

std::string mongrelkv_sha256_hex(const uint8_t * data, size_t len) {
    return mk_fast::sha256_hex(data, len);
}

bool mongrelkv_ct_eq(const void * a, const void * b, size_t len) {
    return mk_ct_eq(a, b, len) != 0;
}

std::string mongrelkv_escape_standard_cache_salt(const std::string & raw_salt) {
    if (raw_salt.empty()) return {};
    const size_t cap = raw_salt.size() + 32u;
    std::string out(cap, '\0');
    size_t written = 0;
    const mk_status_t st = mk_escape_standard_cache_salt(raw_salt.c_str(), out.data(), out.size(), &written);
    if (st != MK_OK) {
        // Fallback: prefix unconditionally so standard callers can never forge "mongrelkv:".
        return "standard:" + raw_salt;
    }
    out.resize(written);
    return out;
}

MongrelKvError mongrelkv_derive_cache_salt(
    const std::string & tenant_id,
    uint32_t pos_offset,
    const std::string & system_prompt_sha256,
    const std::string & base_fingerprint,
    const std::vector<std::string> & page_sha256s,
    std::string & out_salt) {
    out_salt.clear();
    std::vector<const char *> ptrs;
    ptrs.reserve(page_sha256s.size());
    for (const auto & s : page_sha256s) ptrs.push_back(s.c_str());

    char buf[MK_CACHE_SALT_BUF_LEN];
    const mk_status_t st = mk_derive_cache_salt(
        tenant_id.c_str(),
        pos_offset,
        system_prompt_sha256.empty() ? nullptr : system_prompt_sha256.c_str(),
        base_fingerprint.empty() ? nullptr : base_fingerprint.c_str(),
        ptrs.empty() ? nullptr : ptrs.data(),
        ptrs.size(),
        buf);
    if (st != MK_OK) {
        return map_mk_error(st, "cache salt derivation failed");
    }
    out_salt = buf;
    return MongrelKvError::success();
}

MongrelKvError MongrelKvConfig::load_base_fingerprint_file(const std::string & path) {
    std::string target = path;
    std::error_code ec;
    if (std::filesystem::is_directory(target, ec)) {
        target = (std::filesystem::path(target) / "mindfall_base_fingerprint.json").string();
    }
    std::vector<uint8_t> raw;
    auto err = read_trusted_regular_file(target, kMongrelKvMaxManifestBytes, /*secret_file=*/false, raw);
    if (!err.ok()) return err;

    MkBaseFpGuard guard;
    const mk_status_t st = mk_base_fingerprint_parse(raw.data(), raw.size(), /*require_schema=*/1, &guard.fp);
    if (st != MK_OK) {
        return map_mk_error(st, "invalid mindfall_base_fingerprint.json");
    }
    if (!guard.fp.has_vo_basis_sha256 || !guard.fp.vo_basis_sha256.ptr || guard.fp.vo_basis_sha256.len == 0) {
        return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                    "mindfall_base_fingerprint.json missing vo_basis_sha256");
    }
    expected_vo_basis_sha256.assign(guard.fp.vo_basis_sha256.ptr, guard.fp.vo_basis_sha256.len);
    require_base_fingerprint = true;
    if (guard.fp.has_is_oscar_rv_folded) {
        check_is_oscar_rv_folded = true;
        expected_is_oscar_rv_folded = (guard.fp.is_oscar_rv_folded != 0);
    }
    return MongrelKvError::success();
}

MongrelKvError MongrelKvConfig::load_hmac_key_file(const std::string & path) {
    std::vector<uint8_t> raw;
    auto err = read_trusted_regular_file(path, 65536u, /*secret_file=*/true, raw);
    if (!err.ok()) return err;
    while (!raw.empty() && (raw.back() == '\n' || raw.back() == '\r')) {
        raw.pop_back();
    }
    if (raw.empty()) {
        return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                    "HMAC key file must not be empty");
    }
    if (!hmac_key.empty()) {
        mongrelkv_secure_wipe(hmac_key.data(), hmac_key.size());
    }
    hmac_key = std::move(raw);
    return MongrelKvError::success();
}

MongrelKvError MongrelKvConfig::validate_startup_policy() const {
    const bool has_policy = !hmac_key.empty() || !expected_vo_basis_sha256.empty() ||
                            !expected_system_prompt_sha256.empty() || check_is_oscar_rv_folded ||
                            require_manifest || require_checksum ||
                            require_system_prompt_sha256 || require_base_fingerprint ||
                            allow_export || immutable_path_cache ||
                            has_explicit_max_page_bytes ||
                            has_explicit_max_inline_bytes ||
                            has_explicit_max_decoded_bytes ||
                            max_page_bytes != kMongrelKvMaxPageBytes ||
                            max_inline_bytes != kMongrelKvDefaultInlineBytes ||
                            max_decoded_bytes != kMongrelKvDefaultDecodedBytes;
    if (has_policy && !is_enabled()) {
        return MongrelKvError::make(
            MongrelKvErrorKind::Disabled, "mongrel_kv_disabled",
            "MongrelKV policy flags (--mongrel-kv-*, --allow-mongrel-kv-export) require --enable-mongrel-kv-dir or --allow-mongrel-kv-inline");
    }
    if (allow_export && allowed_page_dirs.empty()) {
        return MongrelKvError::make(
            MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
            "--allow-mongrel-kv-export requires at least one --enable-mongrel-kv-dir");
    }
    if (is_enabled()) {
        MongrelKvResolvedLimits limits{};
        return mongrelkv_resolve_effective_limits(*this, limits);
    }
    if (max_page_bytes == 0 || max_page_bytes > kMongrelKvHardMaxPageBytes) {
        return MongrelKvError::make(
            MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
            "--mongrel-kv-max-page-bytes must be between 1 and " + std::to_string(kMongrelKvHardMaxPageBytes));
    }
    return MongrelKvError::success();
}

MongrelKvError MongrelKvVerifiedPage::verify_pinned_integrity() const {
    if (immutable_verified && page_bytes.empty() && shared_page_bytes != nullptr && !shared_page_bytes->empty()) {
        return MongrelKvError::success();
    }
    const uint8_t * data = page_data();
    const size_t len = page_size();
    uint32_t actual_crc = 0u;
    uint8_t actual_sha_bytes[MK_SHA256_BYTES];
    mk_fast::crc32_and_sha256(data, len, actual_crc, actual_sha_bytes);
    if (actual_crc != pinned_crc32) {
        return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                    "TOCTOU CRC32 mismatch before live tensor mutation");
    }
    const std::string actual_sha = mk_fast::bytes_to_hex(actual_sha_bytes, MK_SHA256_BYTES);
    if (actual_sha.size() != pinned_sha256.size() ||
        !mk_ct_eq(actual_sha.data(), pinned_sha256.data(), actual_sha.size())) {
        return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                    "TOCTOU SHA-256 mismatch before live tensor mutation");
    }
    return MongrelKvError::success();
}

MongrelKvError load_and_verify_mongrel_kv(
    const MongrelKvConfig & config,
    const MongrelKvLoadRequest & req,
    MongrelKvVerifiedPage & out_page,
    MongrelKvHostCache * host_cache) {
    out_page = MongrelKvVerifiedPage{};

    if (!config.is_enabled()) {
        return MongrelKvError::make(MongrelKvErrorKind::Disabled, "mongrel_kv_disabled",
                                    "MongrelKV is disabled (configure --enable-mongrel-kv-dir)");
    }
    if (req.enable_thinking) {
        return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                    "enable_thinking=true / active reasoning is forbidden with MongrelKV");
    }
    if (req.has_multimodal) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "multimodal image attachments are not supported with MongrelKV");
    }
    const bool has_disk = !req.page_path.empty();
    if (has_disk && req.has_inline_page) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "specify either page_path or page_base64, not both");
    }
    if (!has_disk && !req.has_inline_page) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "mongrel_kv requires either page_path or page_base64");
    }

    // Bind actual HTTP system prompt (when present) to request_system_prompt_sha256.
    std::string effective_req_sys = to_lower_trimmed(req.request_system_prompt_sha256);
    if (req.has_observed_system_prompt) {
        const std::string obs_sha = mongrelkv_sha256_hex(
            reinterpret_cast<const uint8_t *>(req.observed_system_prompt.data()),
            req.observed_system_prompt.size());
        if (!effective_req_sys.empty() && !mk_ct_eq_hex32(effective_req_sys.c_str(), obs_sha.c_str())) {
            return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                        "mongrel_kv.system_prompt_sha256 disagrees with request system prompt");
        }
        effective_req_sys = obs_sha;
    }

    MongrelKvResolvedLimits limits{};
    if (auto lerr = mongrelkv_resolve_effective_limits(config, limits); !lerr.ok()) {
        return lerr;
    }
    const size_t disk_limit = limits.disk_bytes;
    const size_t inline_limit = limits.inline_bytes;
    const size_t decoded_limit = limits.decoded_bytes;
    const size_t eff_blob_limit = has_disk ? disk_limit : inline_limit;
    const MongrelKvLimitSource eff_blob_source = has_disk ? limits.disk_source : limits.inline_source;
    const MongrelKvLimitSource eff_decoded_source = limits.decoded_source;
    auto with_limit_source = [&](mk_fast::MongrelKvLimitInfo & lim) {
        lim.source = lim.decoded_exceeded ? eff_decoded_source : eff_blob_source;
    };

    std::vector<uint8_t> page_bytes;
    std::shared_ptr<const std::vector<uint8_t>> shared_page;
    uint32_t pinned_crc = 0u;
    uint8_t pinned_sha_bytes[MK_SHA256_BYTES]{};
    std::string pinned_sha;
    bool have_digests = false;
    bool use_preverified = false;
    bool immutable_verified = false;
    bool has_manifest = false;
    std::vector<uint8_t> manifest_bytes;
    bool has_raw = false;
    std::vector<uint8_t> raw_bytes;
    bool from_path_cache = false;
    MongrelKvVerifiedMetaEntry cached_meta{};
    const auto policy_sha = mongrelkv_policy_digest(config, limits);
    MongrelKvImmutablePathKey path_cache_key{};
    MongrelKvBundleFileIdentity disk_file_id{};
    bool disk_file_id_stable = false;
    uint64_t disk_read_generation = host_cache ? host_cache->generation() : 0u;
    uint64_t out_cache_generation = disk_read_generation;

    if (has_disk) {
        if (req.has_inline_manifest || req.has_inline_raw) {
            return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                        "inline manifest_json/raw_base64 cannot be combined with disk page_path");
        }
        if (config.immutable_path_cache && host_cache != nullptr) {
            path_cache_key.allowed_dirs_sha256 = mongrelkv_allowed_dirs_digest(config.allowed_page_dirs);
            path_cache_key.page_path = req.page_path;
            path_cache_key.manifest_path = req.manifest_path;
            path_cache_key.raw_path = req.raw_path;
            path_cache_key.policy_sha256 = policy_sha;
            MongrelKvBundleFileIdentity current_id{};
            if (mongrelkv_stat_confined_bundle_identity(
                    config.allowed_page_dirs, req.page_path, req.manifest_path, req.raw_path,
                    disk_limit, current_id)) {
                MongrelKvImmutablePathEntry hit;
                if (host_cache->lookup_immutable_path(path_cache_key, current_id, hit) && hit.shared_page) {
                    shared_page = std::move(hit.shared_page);
                    pinned_crc = hit.pinned_crc32;
                    std::memcpy(pinned_sha_bytes, hit.pinned_sha256_bytes.data(), MK_SHA256_BYTES);
                    pinned_sha = std::move(hit.pinned_sha256_hex);
                    cached_meta = std::move(hit.meta);
                    out_cache_generation = hit.generation;
                    have_digests = true;
                    immutable_verified = true;
                    from_path_cache = true;
                }
            } else {
                host_cache->evict_immutable_path(path_cache_key);
            }
        }
        if (!from_path_cache) {
            disk_read_generation = host_cache ? host_cache->generation() : 0u;
            out_cache_generation = disk_read_generation;
            const bool want_file_id = (config.immutable_path_cache && host_cache != nullptr);
            auto err = read_confined_bundle_across_dirs(
                config.allowed_page_dirs, req.page_path, disk_limit, limits.disk_source,
                page_bytes, pinned_crc, pinned_sha_bytes,
                has_manifest, manifest_bytes, has_raw, raw_bytes,
                want_file_id ? &disk_file_id : nullptr,
                want_file_id ? &disk_file_id_stable : nullptr);
            if (!err.ok()) return err;
            have_digests = true;

            if (!req.manifest_path.empty()) {
                size_t man_dir_idx = MongrelKvBundleFileIdentity::kNoDirIndex;
                MongrelKvFileIdentity man_id{};
                bool man_stable = false;
                err = read_confined_across_dirs(
                    config.allowed_page_dirs, req.manifest_path, kMongrelKvMaxManifestBytes,
                    /*report_blob_limit=*/false, limits.disk_source,
                    manifest_bytes,
                    want_file_id ? &man_dir_idx : nullptr,
                    want_file_id ? &man_id : nullptr,
                    want_file_id ? &man_stable : nullptr);
                if (!err.ok()) return err;
                has_manifest = true;
                if (want_file_id) {
                    disk_file_id.manifest_dir_index = man_dir_idx;
                    disk_file_id.manifest = man_id;
                    disk_file_id_stable = disk_file_id_stable && man_stable;
                }
            }
            if (!req.raw_path.empty()) {
                size_t raw_dir_idx = MongrelKvBundleFileIdentity::kNoDirIndex;
                MongrelKvFileIdentity raw_id{};
                bool raw_stable = false;
                err = read_confined_across_dirs(
                    config.allowed_page_dirs, req.raw_path, disk_limit,
                    /*report_blob_limit=*/true, limits.disk_source,
                    raw_bytes,
                    want_file_id ? &raw_dir_idx : nullptr,
                    want_file_id ? &raw_id : nullptr,
                    want_file_id ? &raw_stable : nullptr);
                if (!err.ok()) return err;
                has_raw = true;
                if (want_file_id) {
                    disk_file_id.raw_dir_index = raw_dir_idx;
                    disk_file_id.raw = raw_id;
                    disk_file_id_stable = disk_file_id_stable && raw_stable;
                }
            }
        }
    } else {
        if (!req.manifest_path.empty() || !req.raw_path.empty()) {
            return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                        "disk manifest_path/raw_path cannot be combined with inline page_base64");
        }
        if (!config.allow_inline_pages) {
            return MongrelKvError::make(MongrelKvErrorKind::Disabled, "mongrel_kv_disabled",
                                        "inline MongrelKV payloads are disabled by policy");
        }
        const size_t limit = inline_limit;
        auto check_inline_wire_size = [&](size_t actual_bytes, const char * label) -> MongrelKvError {
            if (actual_bytes == 0u) {
                return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                            "inline page size out of bounds");
            }
            if (actual_bytes > limit) {
                mk_fast::MongrelKvLimitInfo lim{};
                lim.required_bytes = static_cast<uint64_t>(actual_bytes);
                lim.limit_bytes = static_cast<uint64_t>(limit);
                lim.blob_exceeded = true;
                lim.source = limits.inline_source;
                return mk_fast::format_limit_error(label, lim, MK_ERR_SIZE_LIMIT, "inline page size out of bounds");
            }
            return MongrelKvError::success();
        };
        if (req.shared_inline_page_bytes) {
            if (auto serr = check_inline_wire_size(req.shared_inline_page_bytes->size(), "MongrelKV inline"); !serr.ok()) {
                return serr;
            }
            shared_page = req.shared_inline_page_bytes;
            if (req.preverified_page_meta.has_value() &&
                req.preverified_page_meta->format != MongrelKvFormat::Unknown &&
                mk_hex_decode_32(req.preverified_page_meta->sha256.c_str(), pinned_sha_bytes) == MK_OK) {
                pinned_crc = req.preverified_page_meta->crc32;
                pinned_sha = mk_fast::bytes_to_hex(pinned_sha_bytes, MK_SHA256_BYTES);
                have_digests = true;
                use_preverified = true;
                // Do NOT set immutable_verified here: this call did not hash raw bytes itself,
                // so verify_pinned_integrity() must still verify the raw bytes before mutation.
            }
        } else {
            if (auto serr = check_inline_wire_size(req.inline_page_bytes.size(), "MongrelKV inline"); !serr.ok()) {
                return serr;
            }
            page_bytes = req.inline_page_bytes;
        }
        if (req.has_inline_manifest) {
            if (config.hmac_key.empty()) {
                return MongrelKvError::make(
                    MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                    "inline manifest_json requires a server HMAC key; unsigned client manifests are forbidden");
            }
            if (req.inline_manifest_json.size() > kMongrelKvMaxManifestBytes) {
                return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                            "inline manifest_json exceeds 4 MiB ceiling");
            }
            has_manifest = true;
            manifest_bytes.assign(req.inline_manifest_json.begin(), req.inline_manifest_json.end());
        }
        if (req.has_inline_raw) {
            if (req.inline_raw_bytes.size() > limit) {
                mk_fast::MongrelKvLimitInfo lim{};
                lim.required_bytes = static_cast<uint64_t>(req.inline_raw_bytes.size());
                lim.limit_bytes = static_cast<uint64_t>(limit);
                lim.blob_exceeded = true;
                lim.source = limits.inline_source;
                return mk_fast::format_limit_error("MongrelKV inline raw", lim, MK_ERR_SIZE_LIMIT,
                                                   "inline raw sidecar exceeds inline byte ceiling");
            }
            has_raw = true;
            raw_bytes = req.inline_raw_bytes;
        }
    }

    const uint8_t * raw_page_ptr = shared_page ? shared_page->data() : page_bytes.data();
    const size_t raw_page_len = shared_page ? shared_page->size() : page_bytes.size();

    // Compute fast page digests once (already computed during streaming disk read or preverified handle).
    if (!have_digests) {
        mk_fast::crc32_and_sha256(raw_page_ptr, raw_page_len, pinned_crc, pinned_sha_bytes);
        have_digests = true;
    }
    if (pinned_sha.empty()) {
        pinned_sha = mk_fast::bytes_to_hex(pinned_sha_bytes, MK_SHA256_BYTES);
    }

    // Verify request-level CRC32 and SHA-256 against the single-pass digests (constant-time).
    if (req.expected_crc32.has_value() && pinned_crc != *req.expected_crc32) {
        return map_mk_error(MK_ERR_CRC_MISMATCH, "manifest/security bundle verification failed");
    }
    const std::string exp_page_sha = to_lower_trimmed(req.expected_sha256);
    if (!exp_page_sha.empty()) {
        uint8_t exp_d[MK_SHA256_BYTES];
        if (mk_hex_decode_32(exp_page_sha.c_str(), exp_d) != MK_OK ||
            !mk_ct_eq(pinned_sha_bytes, exp_d, MK_SHA256_BYTES)) {
            return map_mk_error(MK_ERR_DIGEST_MISMATCH, "manifest/security bundle verification failed");
        }
    }

    MongrelKvFormat cpp_fmt = MongrelKvFormat::Unknown;
    uint32_t n_tokens = 0;
    bool is_hybrid = false;
    mk_hybrid_envelope_t hybrid_env{};
    std::string manifest_sys;
    std::string manifest_vo;
    std::optional<uint32_t> manifest_origin;

    if (from_path_cache) {
        cpp_fmt = cached_meta.format;
        n_tokens = cached_meta.n_tokens;
        is_hybrid = cached_meta.is_hybrid;
        manifest_sys = std::move(cached_meta.manifest_sys);
        manifest_vo = std::move(cached_meta.manifest_vo);
        manifest_origin = cached_meta.manifest_origin;
        if (is_hybrid && req.pos_offset != 0) {
            return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                        "hybrid MHSP/CHSP pages require pos_offset=0");
        }
    } else {
        // TOCTOU-safe digest-keyed cache lookup (bytes were already read & hashed above).
        MongrelKvDigestCacheKey dkey{};
        std::memcpy(dkey.page_sha256.data(), pinned_sha_bytes, MK_SHA256_BYTES);
        dkey.page_crc32 = pinned_crc;
        dkey.page_size = raw_page_len;
        dkey.has_manifest = has_manifest;
        if (has_manifest) {
            mk_fast::sha256(manifest_bytes.data(), manifest_bytes.size(), dkey.manifest_sha256.data());
        }
        dkey.has_raw = has_raw;
        if (has_raw) {
            mk_fast::sha256(raw_bytes.data(), raw_bytes.size(), dkey.raw_sha256.data());
        }
        dkey.policy_sha256 = policy_sha;

        if (!use_preverified && host_cache != nullptr && host_cache->lookup_digest(dkey, cached_meta)) {
            cpp_fmt = cached_meta.format;
            n_tokens = cached_meta.n_tokens;
            is_hybrid = cached_meta.is_hybrid;
            manifest_sys = cached_meta.manifest_sys;
            manifest_vo = cached_meta.manifest_vo;
            manifest_origin = cached_meta.manifest_origin;
            if (is_hybrid && req.pos_offset != 0) {
                return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                            "hybrid MHSP/CHSP pages require pos_offset=0");
            }
            if (has_disk && config.immutable_path_cache && disk_file_id_stable) {
                shared_page = std::make_shared<const std::vector<uint8_t>>(std::move(page_bytes));
                page_bytes.clear();
                immutable_verified = true;
                MongrelKvImmutablePathEntry pentry;
                pentry.shared_page = shared_page;
                pentry.pinned_crc32 = pinned_crc;
                std::memcpy(pentry.pinned_sha256_bytes.data(), pinned_sha_bytes, MK_SHA256_BYTES);
                pentry.pinned_sha256_hex = pinned_sha;
                pentry.meta = cached_meta;
                pentry.file_id = disk_file_id;
                host_cache->insert_immutable_path(path_cache_key, pentry, disk_read_generation);
            }
        } else {
            if (use_preverified) {
                cpp_fmt = req.preverified_page_meta->format;
                n_tokens = req.preverified_page_meta->n_tokens;
                is_hybrid = (cpp_fmt == MongrelKvFormat::Mhsp || cpp_fmt == MongrelKvFormat::Chsp);
                if (cpp_fmt == MongrelKvFormat::Mkkv) {
                    mk_fast::MkkvParsedPage hdr_only;
                    mk_fast::MongrelKvLimitInfo lim{};
                    const mk_status_t hst = mk_fast::mkkv_parse_headers(
                        raw_page_ptr, raw_page_len, /*strict_bolt_geometry=*/0, hdr_only,
                        eff_blob_limit, decoded_limit, &lim);
                    if (hst != MK_OK) {
                        with_limit_source(lim);
                        return mk_fast::format_limit_error("MKKV", lim, hst, "MKKV decode failed");
                    }
                } else if (cpp_fmt == MongrelKvFormat::Mhsp) {
                    if (req.pos_offset != 0) {
                        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                                    "MHSP hybrid state pages require pos_offset=0");
                    }
                    mk_fast::MongrelKvLimitInfo lim{};
                    uint32_t meta_tokens = 0u;
                    const mk_status_t st = mk_fast::mhsp_validate_metadata_only(
                        raw_page_ptr, raw_page_len, hybrid_env, meta_tokens,
                        eff_blob_limit, decoded_limit, &lim);
                    if (st != MK_OK) {
                        with_limit_source(lim);
                        return mk_fast::format_limit_error("MHSP", lim, st, "MHSP decode failed");
                    }
                } else if (cpp_fmt == MongrelKvFormat::Chsp) {
                    if (req.pos_offset != 0) {
                        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                                    "CHSP hybrid state pages require pos_offset=0");
                    }
                    mk_fast::MongrelKvLimitInfo lim{};
                    uint32_t meta_tokens = 0u;
                    const mk_status_t st = mk_fast::chsp_validate_metadata_only(
                        raw_page_ptr, raw_page_len, hybrid_env, meta_tokens,
                        eff_blob_limit, decoded_limit, &lim);
                    if (st != MK_OK) {
                        with_limit_source(lim);
                        return mk_fast::format_limit_error("CHSP", lim, st, "CHSP decode failed");
                    }
                }
            } else {
                const mk_format_t fmt = mk_detect_format(raw_page_ptr, raw_page_len);
                mk_fast::MongrelKvLimitInfo lim{};
                if (fmt == MK_FORMAT_MKKV) {
                    cpp_fmt = MongrelKvFormat::Mkkv;
                    mk_fast::MkkvParsedPage parsed;
                    const mk_status_t st = mk_fast::mkkv_parse_and_validate(
                        raw_page_ptr, raw_page_len, /*strict_bolt_geometry=*/0, parsed,
                        eff_blob_limit, decoded_limit, &lim);
                    if (st != MK_OK) {
                        with_limit_source(lim);
                        return mk_fast::format_limit_error("MKKV", lim, st, "MKKV decode failed");
                    }
                    n_tokens = parsed.n_tokens;
                } else if (fmt == MK_FORMAT_MHSP) {
                    if (req.pos_offset != 0) {
                        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                                    "MHSP hybrid state pages require pos_offset=0");
                    }
                    cpp_fmt = MongrelKvFormat::Mhsp;
                    is_hybrid = true;
                    const mk_status_t st = mk_fast::mhsp_validate_metadata_only(
                        raw_page_ptr, raw_page_len, hybrid_env, n_tokens,
                        eff_blob_limit, decoded_limit, &lim);
                    if (st != MK_OK) {
                        with_limit_source(lim);
                        return mk_fast::format_limit_error("MHSP", lim, st, "MHSP decode failed");
                    }
                } else if (fmt == MK_FORMAT_CHSP) {
                    if (req.pos_offset != 0) {
                        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                                    "CHSP hybrid state pages require pos_offset=0");
                    }
                    cpp_fmt = MongrelKvFormat::Chsp;
                    is_hybrid = true;
                    const mk_status_t st = mk_fast::chsp_validate_metadata_only(
                        raw_page_ptr, raw_page_len, hybrid_env, n_tokens,
                        eff_blob_limit, decoded_limit, &lim);
                    if (st != MK_OK) {
                        with_limit_source(lim);
                        return mk_fast::format_limit_error("CHSP", lim, st, "CHSP decode failed");
                    }
                } else {
                    return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                                "unknown or truncated MongrelKV magic (expected MKKV, MHSP, or CHSP)");
                }
            }

            // Build canonical bundle policy for mk_verify_manifest_bundle (expected_crc32/sha256 already verified above).
            mk_bundle_policy_t pol{};
            if (!config.hmac_key.empty()) {
                pol.hmac_key = config.hmac_key.data();
                pol.hmac_key_len = config.hmac_key.size();
            }
            pol.require_manifest = config.require_manifest ? 1 : 0;
            pol.require_checksum = config.require_checksum ? 1 : 0;
            pol.require_system_prompt_sha256 = config.require_system_prompt_sha256 ? 1 : 0;
            if (!config.expected_system_prompt_sha256.empty()) {
                pol.expected_system_prompt_sha256 = config.expected_system_prompt_sha256.c_str();
            }
            pol.require_base_fingerprint = config.require_base_fingerprint ? 1 : 0;
            if (!config.expected_vo_basis_sha256.empty()) {
                pol.expected_vo_basis_sha256 = config.expected_vo_basis_sha256.c_str();
            }
            pol.check_is_oscar_rv_folded = config.check_is_oscar_rv_folded ? 1 : 0;
            pol.expected_is_oscar_rv_folded = config.expected_is_oscar_rv_folded ? 1 : 0;
            if (!config.expected_model_fingerprint.empty()) {
                pol.expected_model_fingerprint = config.expected_model_fingerprint.c_str();
            }
            if (!config.expected_tokenizer_fingerprint.empty()) {
                pol.expected_tokenizer_fingerprint = config.expected_tokenizer_fingerprint.c_str();
            }
            if (!config.expected_adapter_fingerprint.empty()) {
                pol.expected_adapter_fingerprint = config.expected_adapter_fingerprint.c_str();
            }
            if (!config.expected_prefix_token_sha256.empty()) {
                pol.expected_prefix_token_sha256 = config.expected_prefix_token_sha256.c_str();
            }
            pol.is_hybrid_page = is_hybrid ? 1 : 0;
            pol.max_page_bytes = eff_blob_limit;

            MkManifestGuard mguard;
            const mk_status_t bundle_st = mk_verify_manifest_bundle(
                raw_page_ptr, raw_page_len,
                has_manifest ? manifest_bytes.data() : nullptr,
                has_manifest ? manifest_bytes.size() : 0u,
                has_raw ? raw_bytes.data() : nullptr,
                has_raw ? raw_bytes.size() : 0u,
                has_raw ? 1 : 0,
                &pol,
                has_manifest ? &mguard.manifest : nullptr);
            if (bundle_st != MK_OK) {
                return map_mk_error(bundle_st, "manifest/security bundle verification failed");
            }
            if (has_manifest) {
                mguard.active = true;
            }

            // Verify independent constant-time hybrid envelope fingerprints when configured (even without manifest).
            if (is_hybrid) {
                auto check_env_fp = [](const std::string & expected_hex, const uint8_t actual[MK_FINGERPRINT_BYTES],
                                       const char * name) -> MongrelKvError {
                    if (expected_hex.empty()) return MongrelKvError::success();
                    uint8_t exp_bytes[MK_SHA256_BYTES];
                    if (mk_hex_decode_32(expected_hex.c_str(), exp_bytes) != MK_OK) {
                        return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                                    std::string("invalid expected ") + name + " hex");
                    }
                    if (!mk_ct_eq(actual, exp_bytes, MK_FINGERPRINT_BYTES)) {
                        return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                                    std::string("hybrid envelope ") + name + " mismatch");
                    }
                    return MongrelKvError::success();
                };
                if (auto e = check_env_fp(config.expected_model_fingerprint, hybrid_env.model_fingerprint, "model_fingerprint"); !e.ok()) return e;
                if (auto e = check_env_fp(config.expected_tokenizer_fingerprint, hybrid_env.tokenizer_fingerprint, "tokenizer_fingerprint"); !e.ok()) return e;
                if (auto e = check_env_fp(config.expected_adapter_fingerprint, hybrid_env.adapter_fingerprint, "adapter_fingerprint"); !e.ok()) return e;
                if (auto e = check_env_fp(config.expected_prefix_token_sha256, hybrid_env.prefix_token_sha256, "prefix_token_sha256"); !e.ok()) return e;
            }

            if (mguard.active) {
                if (mguard.manifest.has_system_prompt_sha256 && mguard.manifest.system_prompt_sha256.ptr) {
                    manifest_sys.assign(mguard.manifest.system_prompt_sha256.ptr, mguard.manifest.system_prompt_sha256.len);
                }
                if (mguard.manifest.has_base_fingerprint && mguard.manifest.base_fingerprint.has_vo_basis_sha256 &&
                    mguard.manifest.base_fingerprint.vo_basis_sha256.ptr) {
                    manifest_vo.assign(mguard.manifest.base_fingerprint.vo_basis_sha256.ptr,
                                       mguard.manifest.base_fingerprint.vo_basis_sha256.len);
                }
                if (mguard.manifest.has_captured_token_origin) {
                    manifest_origin = mguard.manifest.captured_token_origin;
                }
                if (is_hybrid) {
                    if (mguard.manifest.has_n_pos && mguard.manifest.n_pos != hybrid_env.n_pos) {
                        return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                                    "manifest n_pos disagrees with hybrid envelope n_pos");
                    }
                    if (mguard.manifest.has_tmax && mguard.manifest.tmax != hybrid_env.tmax) {
                        return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                                    "manifest tmax disagrees with hybrid envelope tmax");
                    }
                    if (mguard.manifest.has_prefix_token_sha256 && mguard.manifest.prefix_token_sha256.ptr) {
                        uint8_t man_pre[MK_SHA256_BYTES];
                        if (mk_hex_decode_32(mguard.manifest.prefix_token_sha256.ptr, man_pre) != MK_OK ||
                            !mk_ct_eq(man_pre, hybrid_env.prefix_token_sha256, MK_FINGERPRINT_BYTES)) {
                            return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                                        "manifest prefix_token_sha256 disagrees with hybrid envelope");
                        }
                    }
                }
            }

            MongrelKvVerifiedMetaEntry meta_to_cache;
            meta_to_cache.format = cpp_fmt;
            meta_to_cache.n_tokens = n_tokens;
            meta_to_cache.is_hybrid = is_hybrid;
            meta_to_cache.manifest_sys = manifest_sys;
            meta_to_cache.manifest_vo = manifest_vo;
            meta_to_cache.manifest_origin = manifest_origin;
            if (!use_preverified && host_cache != nullptr) {
                host_cache->insert_digest(dkey, meta_to_cache);
            }
            if (has_disk && config.immutable_path_cache && host_cache != nullptr && disk_file_id_stable) {
                shared_page = std::make_shared<const std::vector<uint8_t>>(std::move(page_bytes));
                page_bytes.clear();
                immutable_verified = true;
                MongrelKvImmutablePathEntry pentry;
                pentry.shared_page = shared_page;
                pentry.pinned_crc32 = pinned_crc;
                std::memcpy(pentry.pinned_sha256_bytes.data(), pinned_sha_bytes, MK_SHA256_BYTES);
                pentry.pinned_sha256_hex = pinned_sha;
                pentry.meta = std::move(meta_to_cache);
                pentry.file_id = disk_file_id;
                host_cache->insert_immutable_path(path_cache_key, pentry, disk_read_generation);
            }
        }
    }

    // /v1/completions has no structured system-prompt role: unconditionally reject ANY
    // system_prompt_sha256-bound page, server policy, or explicit request pin (including sha256("")).
    if (req.is_completions_endpoint &&
        (!manifest_sys.empty() || config.require_system_prompt_sha256 ||
         !config.expected_system_prompt_sha256.empty() || !req.request_system_prompt_sha256.empty())) {
        return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                    "/v1/completions cannot serve system_prompt_sha256-bound pages or policies");
    }

    // Explicit per-request system_prompt_sha256 pin MUST be backed by a verified manifest field.
    const std::string explicit_req_sys = to_lower_trimmed(req.request_system_prompt_sha256);
    if (!explicit_req_sys.empty() && manifest_sys.empty()) {
        return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                    "explicit request system_prompt_sha256 requires a verified manifest with system_prompt_sha256");
    }
    if (!manifest_sys.empty()) {
        if (!effective_req_sys.empty()) {
            if (!mk_ct_eq_hex32(effective_req_sys.c_str(), manifest_sys.c_str())) {
                return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                            "request system_prompt_sha256 does not match manifest");
            }
        } else {
            return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                        "manifest system_prompt_sha256 requires an observed chat system prompt");
        }
    }

    // Explicit per-request base_fingerprint pin MUST be backed by a verified manifest vo_basis_sha256.
    const std::string req_bfp = to_lower_trimmed(req.request_base_fingerprint);
    if (!req_bfp.empty()) {
        if (manifest_vo.empty()) {
            return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                        "explicit request base_fingerprint requires a verified manifest with vo_basis_sha256");
        }
        if (!mk_ct_eq_hex32(req_bfp.c_str(), manifest_vo.c_str())) {
            return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                        "request base_fingerprint does not match manifest vo_basis_sha256");
        }
    }

    // Resolve and validate captured_token_origin (P_orig).
    uint32_t captured_origin = 0;
    if (req.captured_token_origin.has_value() && manifest_origin.has_value() &&
        *req.captured_token_origin != *manifest_origin) {
        return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error",
                                    "request captured_token_origin disagrees with manifest");
    }
    if (req.captured_token_origin.has_value()) {
        captured_origin = *req.captured_token_origin;
    } else if (manifest_origin.has_value()) {
        captured_origin = *manifest_origin;
    }
    if (is_hybrid && captured_origin != 0) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "hybrid MHSP/CHSP pages require captured_token_origin=0");
    }

    const std::string eff_sys = !manifest_sys.empty()
                                    ? manifest_sys
                                    : (!effective_req_sys.empty() ? effective_req_sys : config.expected_system_prompt_sha256);
    const std::string eff_bfp = !manifest_vo.empty()
                                    ? manifest_vo
                                    : (!req_bfp.empty() ? req_bfp : config.expected_vo_basis_sha256);

    std::string salt;
    auto salt_err = mongrelkv_derive_cache_salt(req.tenant_id, req.pos_offset, eff_sys, eff_bfp, {pinned_sha}, salt);
    if (!salt_err.ok()) return salt_err;

    out_page.format = cpp_fmt;
    out_page.page_bytes = std::move(page_bytes);
    out_page.shared_page_bytes = std::move(shared_page);
    out_page.pinned_crc32 = pinned_crc;
    out_page.pinned_sha256 = std::move(pinned_sha);
    out_page.pos_offset = req.pos_offset;
    out_page.captured_token_origin = captured_origin;
    out_page.n_tokens = n_tokens;
    out_page.allow_sparse_swa_compaction = config.allow_sparse_swa_compaction;
    out_page.isolation_salt = std::move(salt);
    out_page.effective_system_prompt_sha256 = eff_sys;
    out_page.effective_base_fingerprint = eff_bfp;
    out_page.immutable_verified = immutable_verified && out_page.page_bytes.empty() && out_page.shared_page_bytes != nullptr;
    out_page.cache_generation = out_cache_generation;
    out_page.effective_max_blob_bytes = eff_blob_limit;
    out_page.effective_max_decoded_bytes = decoded_limit;
    out_page.effective_blob_source = eff_blob_source;
    out_page.effective_decoded_source = eff_decoded_source;
    return MongrelKvError::success();
}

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
    const std::vector<double> & freq_factors) {
    mk_rope_params_t params{};
    params.style = to_c_rope_style(style);
    params.head_dim = head_dim;
    params.rope_dim = rope_dim;
    params.rope_base = rope_base;
    params.freq_scale = freq_scale;
    params.has_k_norm_after_rope = has_k_norm_after_rope ? 1 : 0;
    params.ext_factor = ext_factor;
    params.freq_factors = freq_factors.empty() ? nullptr : freq_factors.data();
    params.freq_factors_len = freq_factors.size();

    const mk_status_t st = mk_rope_rebase_keys_f32_checked(
        keys.data(), keys.size(), n_vecs, delta_pos, &params);
    if (st != MK_OK) {
        return map_mk_error(st, "RoPE position rebasing failed");
    }
    return MongrelKvError::success();
}

MongrelKvError plan_mkkv_hydration(
    const MongrelKvVerifiedPage & verified,
    const MkkvTargetContract & target,
    MkkvHydrationPlan & out_plan,
    MongrelKvStageMode stage_mode) {
    out_plan = MkkvHydrationPlan{};
    if (verified.format != MongrelKvFormat::Mkkv) {
        return MongrelKvError::make(MongrelKvErrorKind::UnsupportedArchitecture,
                                    "mongrel_kv_unsupported_architecture",
                                    "expected MKKV page for attention-only KV hydration");
    }
    if (target.is_recurrent_model) {
        return MongrelKvError::make(MongrelKvErrorKind::UnsupportedArchitecture,
                                    "mongrel_kv_unsupported_architecture",
                                    "MKKV cannot hydrate recurrent/hybrid models (use MHSP or CHSP)");
    }

    const uint8_t * wire_data = verified.page_data();
    const size_t wire_len = verified.page_size();
    std::future<MongrelKvError> verify_fut;
    if (wire_len >= (1u << 20)) {
        try {
            verify_fut = std::async(std::launch::async, [&verified]() { return verified.verify_pinned_integrity(); });
        } catch (...) {
            if (auto err = verified.verify_pinned_integrity(); !err.ok()) return err;
        }
    } else if (auto err = verified.verify_pinned_integrity(); !err.ok()) {
        return err;
    }
    auto finish_verify = [&]() -> MongrelKvError { return verify_fut.valid() ? verify_fut.get() : MongrelKvError::success(); };
    auto fail_with = [&](MongrelKvError local_err) -> MongrelKvError { auto verr = finish_verify(); return verr.ok() ? local_err : verr; };

    mk_fast::MkkvParsedPage parsed;
    mk_fast::MongrelKvLimitInfo lim{};
    const mk_status_t st = mk_fast::mkkv_parse_headers(
        wire_data, wire_len, /*strict_bolt_geometry=*/0, parsed,
        verified.effective_max_blob_bytes, verified.effective_max_decoded_bytes, &lim);
    if (st != MK_OK) {
        lim.source = lim.decoded_exceeded ? verified.effective_decoded_source : verified.effective_blob_source;
        return fail_with(mk_fast::format_limit_error("MKKV", lim, st, "MKKV Phase-1 parse failed"));
    }

    const uint64_t end_pos = static_cast<uint64_t>(verified.pos_offset) + static_cast<uint64_t>(parsed.n_tokens);
    if (end_pos > static_cast<uint64_t>(target.context_length)) {
        return fail_with(MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                              "MKKV pos_offset + n_tokens exceeds model context length"));
    }

    std::unordered_map<uint16_t, const MkkvTargetLayerContract *> by_id;
    std::set<uint16_t> expected_global;
    std::set<uint16_t> expected_swa;
    for (const auto & l : target.layers) {
        if (!l.has_kv) continue;
        by_id[l.layer_id] = &l;
        if (l.is_global) expected_global.insert(l.layer_id);
        else expected_swa.insert(l.layer_id);
    }

    const int64_t delta_pos = static_cast<int64_t>(verified.pos_offset) -
                              static_cast<int64_t>(verified.captured_token_origin);

    std::set<uint16_t> seen_layers;
    std::set<uint16_t> covered_global;
    std::set<uint16_t> covered_swa;
    std::vector<const MkkvTargetLayerContract *> layer_contracts(parsed.layers.size(), nullptr);

    MkkvHydrationPlan plan;
    plan.pos_offset = verified.pos_offset;
    plan.captured_token_origin = verified.captured_token_origin;
    plan.delta_pos = delta_pos;
    plan.n_tokens = parsed.n_tokens;
    plan.new_position = static_cast<uint32_t>(end_pos);
    plan.layers.resize(parsed.layers.size());

    // Validate all layer contracts BEFORE allocating staging buffers.
    for (size_t i = 0; i < parsed.layers.size(); ++i) {
        const auto & lv = parsed.layers[i];
        if (!seen_layers.insert(lv.layer_id).second) {
            return fail_with(MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                                  "duplicate layer_id in MKKV page"));
        }
        const auto it = by_id.find(lv.layer_id);
        if (it == by_id.end()) {
            return fail_with(MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                                  "MKKV layer_id " + std::to_string(lv.layer_id) + " has no KV cache in target model"));
        }
        const MkkvTargetLayerContract & tc = *it->second;
        const bool lv_global = (lv.is_global != 0);
        if (!expected_swa.empty() && lv_global != tc.is_global) {
            return fail_with(MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                                  "MKKV layer " + std::to_string(lv.layer_id) + " is_global flag disagrees with target model"));
        }
        if (parsed.n_kv_heads != tc.n_kv_heads || lv.head_dim != tc.head_dim) {
            return fail_with(MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                                  "MKKV layer " + std::to_string(lv.layer_id) + " head geometry mismatch"));
        }
        if (!tc.is_global && delta_pos != 0) {
            return fail_with(MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                                  "non-zero RoPE delta_pos forbidden on local SWA layer " + std::to_string(lv.layer_id)));
        }
        if (tc.is_global) covered_global.insert(lv.layer_id);
        else covered_swa.insert(lv.layer_id);
        layer_contracts[i] = &tc;

        auto & staged = plan.layers[i];
        staged.layer_id = lv.layer_id;
        staged.is_global = tc.is_global;
        staged.n_tokens = parsed.n_tokens;
        staged.n_kv_heads = parsed.n_kv_heads;
        staged.head_dim = lv.head_dim;
    }

    if (covered_global != expected_global) {
        return fail_with(MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                              "MKKV page must cover 100% of target global attention layers"));
    }
    for (uint16_t lid : expected_swa) {
        if (covered_swa.find(lid) == covered_swa.end()) {
            plan.skipped_swa_layers.push_back(lid);
        }
    }
    if (!plan.skipped_swa_layers.empty()) {
        if (!verified.allow_sparse_swa_compaction) {
            return fail_with(MongrelKvError::make(
                MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                "sparse MKKV page with uncovered SWA layers rejected because sparse SWA compaction is disabled"));
        }
        plan.sparse_global_only = covered_swa.empty();
        plan.swa_skip_lo = verified.pos_offset;
        plan.swa_skip_hi = plan.new_position;
    }

    const size_t n_layers = parsed.layers.size();
    const size_t n_vecs = static_cast<size_t>(parsed.n_tokens) * static_cast<size_t>(parsed.n_kv_heads);

    if (stage_mode == MongrelKvStageMode::Bf16Direct) {
        std::vector<mk_rope_params_t> rparams(n_layers);
        std::vector<mk_fast::MkkvDirectPlaneTarget> targets;
        targets.reserve(n_layers * 2u);
        for (size_t i = 0; i < n_layers; ++i) {
            const auto & tc = *layer_contracts[i];
            if (delta_pos != 0) {
                rparams[i].style = to_c_rope_style(tc.rope_style);
                rparams[i].head_dim = tc.head_dim;
                rparams[i].rope_dim = tc.rope_dim;
                rparams[i].rope_base = tc.rope_base;
                rparams[i].freq_scale = tc.freq_scale;
                rparams[i].has_k_norm_after_rope = tc.has_k_norm_after_rope ? 1 : 0;
                rparams[i].ext_factor = tc.ext_factor;
                rparams[i].freq_factors = tc.freq_factors.empty() ? nullptr : tc.freq_factors.data();
                rparams[i].freq_factors_len = tc.freq_factors.size();
            }
            auto & sl = plan.layers[i];
            targets.push_back({&parsed.layers[i], delta_pos != 0 ? &rparams[i] : nullptr, true,
                               &sl.k_bf16, &sl.k_bf16_view, &sl.k_bf16_view_elems});
            targets.push_back({&parsed.layers[i], nullptr, false,
                               &sl.v_bf16, &sl.v_bf16_view, &sl.v_bf16_view_elems});
        }
        size_t failed_idx = 0u;
        const mk_status_t pst = mk_fast::mkkv_stage_planes_bf16_direct(targets, wire_len, n_vecs, delta_pos, failed_idx);
        if (auto verr = finish_verify(); !verr.ok()) return verr;
        if (pst != MK_OK) return map_mk_error(pst, "MKKV direct-to-BF16 staging failed");
        out_plan = std::move(plan);
        return MongrelKvError::success();
    }

    // Default FullHostF32AndBf16 path (conformance tests & callers inspecting k_f32/v_f32).
    for (size_t i = 0; i < n_layers; ++i) {
        const auto & lv = parsed.layers[i];
        const auto & tc = *layer_contracts[i];
        auto & staged = plan.layers[i];
        staged.k_f32.resize(lv.n_elems);
        staged.v_f32.resize(lv.n_elems);

        mk_status_t dst = mk_fast::mkkv_dequant_slice_to_f32(
            lv.k_data, lv.k_data_len, lv.k_scales_f16, lv.k_scales_len, lv.quant, 0u, lv.n_elems, staged.k_f32.data());
        if (dst != MK_OK) return fail_with(map_mk_error(dst, "MKKV layer dequantization failed"));
        dst = mk_fast::mkkv_dequant_slice_to_f32(
            lv.v_data, lv.v_data_len, lv.v_scales_f16, lv.v_scales_len, lv.quant, 0u, lv.n_elems, staged.v_f32.data());
        if (dst != MK_OK) return fail_with(map_mk_error(dst, "MKKV layer dequantization failed"));

        if (delta_pos != 0) {
            auto rerr = mongrelkv_rebase_rope_keys_f32(
                staged.k_f32, n_vecs, delta_pos, tc.rope_style,
                tc.head_dim, tc.rope_dim, tc.rope_base, tc.freq_scale,
                tc.has_k_norm_after_rope, tc.ext_factor, tc.freq_factors);
            if (!rerr.ok()) return fail_with(rerr);
        }
        if (auto kerr = f32_vec_to_bf16_checked(staged.k_f32, staged.k_bf16); !kerr.ok()) return fail_with(kerr);
        if (auto verr = f32_vec_to_bf16_checked(staged.v_f32, staged.v_bf16); !verr.ok()) return fail_with(verr);
    }

    if (auto verr = finish_verify(); !verr.ok()) return verr;
    out_plan = std::move(plan);
    return MongrelKvError::success();
}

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
    bool inline_target) {
    out_bytes.clear();
    if (layers.empty()) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "encode_mkkv_page requires at least one layer");
    }

    if (scope_id > static_cast<uint8_t>(MK_SCOPE_GENERIC_GLOBAL)) {
        return map_mk_error(MK_ERR_BAD_HEADER, "MKKV encode failed");
    }
    const size_t target_blob_bytes = inline_target ? limits.inline_bytes : limits.disk_bytes;
    const MongrelKvLimitSource target_blob_source = inline_target ? limits.inline_source : limits.disk_source;
    if (target_blob_bytes == 0u || target_blob_bytes > kMongrelKvHardMaxPageBytes) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    std::string(inline_target ? "max_inline_bytes" : "--mongrel-kv-max-page-bytes") +
                                        " must be between 1 and " + std::to_string(kMongrelKvHardMaxPageBytes));
    }
    if (limits.decoded_bytes == 0u || limits.decoded_bytes > kMongrelKvHardMaxDecodedBytes) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "max_decoded_bytes must be between 1 and " +
                                        std::to_string(kMongrelKvHardMaxDecodedBytes));
    }
    size_t unused_env_blob = 0u, unused_env_dec = 0u;
    if (auto lerr = mongrelkv_resolve_max_blob_bytes(unused_env_blob); !lerr.ok()) return lerr;
    if (auto lerr = mongrelkv_resolve_max_decoded_bytes(unused_env_dec); !lerr.ok()) return lerr;

    std::vector<mk_mkkv_layer_input_t> inputs(layers.size());
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto & l = layers[i];
        if (l.head_dim == 0u || l.head_dim > 0xFFFFu) {
            return map_mk_error(MK_ERR_BAD_HEADER, "MKKV encode failed");
        }
        const uint64_t tok_heads = static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(n_kv_heads);
        if (tok_heads > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(l.head_dim)) {
            return map_mk_error(MK_ERR_OVERFLOW, "MKKV encode failed");
        }
        const uint64_t expected_u64 = tok_heads * static_cast<uint64_t>(l.head_dim);
        if (expected_u64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
            l.k_f32.size() != static_cast<size_t>(expected_u64) ||
            l.v_f32.size() != static_cast<size_t>(expected_u64)) {
            return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                        "export layer K/V buffer length mismatch");
        }
        inputs[i].layer_id = l.layer_id;
        inputs[i].is_global = l.is_global ? 1u : 0u;
        inputs[i].head_dim = static_cast<uint16_t>(l.head_dim);
        inputs[i].quant = to_c_quant(version2_mixed ? l.quant : v1_quant);
        inputs[i].k_f32 = l.k_f32.data();
        inputs[i].v_f32 = l.v_f32.data();
    }
    const auto scope = static_cast<mk_mkkv_scope_t>(scope_id);
    const uint16_t version = version2_mixed ? MK_MKKV_VERSION_V2 : MK_MKKV_VERSION_V1;
    uint64_t total_wire_bytes = 0u, total_decoded_fp32 = 0u;
    const mk_status_t mst = mk_mkkv_measure_encoded_sizes(
        version, scope, to_c_quant(v1_quant), n_tokens, n_kv_heads,
        inputs.data(), inputs.size(), strict_bolt_geometry ? 1 : 0,
        &total_wire_bytes, &total_decoded_fp32);
    if (mst != MK_OK) return map_mk_error(mst, "MKKV encode failed");
    if (total_wire_bytes > static_cast<uint64_t>(target_blob_bytes)) {
        mk_fast::MongrelKvLimitInfo lim{total_wire_bytes, static_cast<uint64_t>(target_blob_bytes),
                                        false, true, target_blob_source};
        return mk_fast::format_limit_error("MKKV", lim, MK_ERR_SIZE_LIMIT, "MKKV encode failed");
    }
    if (total_decoded_fp32 > static_cast<uint64_t>(limits.decoded_bytes)) {
        mk_fast::MongrelKvLimitInfo lim{total_decoded_fp32, static_cast<uint64_t>(limits.decoded_bytes),
                                        true, false, limits.decoded_source};
        return mk_fast::format_limit_error("MKKV", lim, MK_ERR_SIZE_LIMIT, "MKKV encode failed");
    }

    uint8_t * raw = nullptr;
    size_t len = 0;
    const mk_status_t st = version2_mixed
                               ? mk_mkkv_encode_v2_bounded(
                                     scope, n_tokens, n_kv_heads, inputs.data(), inputs.size(),
                                     strict_bolt_geometry ? 1 : 0, target_blob_bytes, limits.decoded_bytes, &raw, &len)
                               : mk_mkkv_encode_v1_bounded(
                                     scope, to_c_quant(v1_quant), n_tokens, n_kv_heads, inputs.data(), inputs.size(),
                                     strict_bolt_geometry ? 1 : 0, target_blob_bytes, limits.decoded_bytes, &raw, &len);
    std::unique_ptr<void, MkFreeDeleter> guard(raw);
    if (st != MK_OK) return map_mk_error(st, "MKKV encode failed");
    out_bytes.assign(raw, raw + len);
    return MongrelKvError::success();
}

MongrelKvError encode_mkkv_page(
    uint8_t scope_id,
    bool version2_mixed,
    MongrelKvQuant v1_quant,
    uint32_t n_tokens,
    uint16_t n_kv_heads,
    const std::vector<MkkvExportLayer> & layers,
    bool strict_bolt_geometry,
    std::vector<uint8_t> & out_bytes,
    const MongrelKvConfig * config,
    bool inline_target) {
    out_bytes.clear();
    MongrelKvResolvedLimits limits{};
    if (auto lerr = mongrelkv_resolve_effective_limits(config ? *config : MongrelKvConfig{}, limits); !lerr.ok()) {
        return lerr;
    }
    return encode_mkkv_page(scope_id, version2_mixed, v1_quant, n_tokens, n_kv_heads,
                            layers, strict_bolt_geometry, out_bytes, limits, inline_target);
}

MongrelKvError plan_mhsp_hydration(
    const MongrelKvVerifiedPage & verified,
    const MhspTargetContract & target,
    MhspHydrationPlan & out_plan,
    MongrelKvStageMode stage_mode) {
    out_plan = MhspHydrationPlan{};
    if (verified.format != MongrelKvFormat::Mhsp) {
        return MongrelKvError::make(MongrelKvErrorKind::UnsupportedArchitecture,
                                    "mongrel_kv_unsupported_architecture",
                                    "expected MHSP page for Qwen4 hybrid hydration");
    }
    if (auto err = verified.verify_pinned_integrity(); !err.ok()) return err;

    // Decode & validate wire payload BEFORE checking architecture support (fail-closed validation).
    MkMhspGuard mhsp;
    const mk_status_t st = mk_mhsp_decode_bounded(
        verified.page_data(), verified.page_size(),
        verified.effective_max_blob_bytes, verified.effective_max_decoded_bytes, &mhsp.page);
    if (st != MK_OK) return map_mk_error(st, "MHSP Phase-1 decode failed");

    if (!target.supports_mhsp) {
        return MongrelKvError::make(MongrelKvErrorKind::UnsupportedArchitecture,
                                    "mongrel_kv_unsupported_architecture",
                                    "target model architecture does not support Qwen4 MHSP hybrid state");
    }
    if (mhsp.page.header.has_mtp != 0u) {
        return MongrelKvError::make(MongrelKvErrorKind::UnsupportedArchitecture,
                                    "mongrel_kv_unsupported_architecture",
                                    "MHSP page MTP layer hydration (has_mtp != 0) is not supported");
    }
    if (verified.pos_offset != 0 || verified.captured_token_origin != 0) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "MHSP requires pos_offset=0 and captured_token_origin=0");
    }
    if (mhsp.page.envelope.n_pos > target.context_length) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "MHSP n_pos exceeds target context length");
    }
    if (target.n_layers > 0 && mhsp.page.header.n_layers != target.n_layers) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "MHSP n_layers mismatch");
    }
    if (target.n_gdn > 0 && mhsp.page.header.n_gdn != target.n_gdn) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "MHSP n_gdn mismatch");
    }
    if (target.n_qsa > 0 && mhsp.page.header.n_qsa != target.n_qsa) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "MHSP n_qsa mismatch");
    }

    MhspHydrationPlan plan;
    plan.n_pos = mhsp.page.envelope.n_pos;
    plan.tmax = mhsp.page.envelope.tmax;

    // Validate PLE & tok_hist bounds.
    if (mhsp.page.ple_conv != nullptr && mhsp.page.ple_conv_len > 0) {
        if (target.ple_conv_k > 0 && mhsp.page.header.ple_conv_k != target.ple_conv_k) {
            return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                        "MHSP ple_conv_k mismatch");
        }
        if (target.ple_ngram > 0 && mhsp.page.header.ple_ngram != target.ple_ngram) {
            return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                        "MHSP ple_ngram mismatch");
        }
        if (target.ple_dim > 0) {
            const size_t expected_ple = static_cast<size_t>(mhsp.page.header.ple_conv_k - 1u) *
                                        static_cast<size_t>(mhsp.page.header.ple_ngram) *
                                        static_cast<size_t>(target.ple_dim);
            if (mhsp.page.ple_conv_len != expected_ple) {
                return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                            "MHSP ple_conv element count mismatch");
            }
        }
        plan.has_ple = true;
        plan.ple_index = mhsp.page.header.ple_index;
        plan.ple_conv.assign(mhsp.page.ple_conv, mhsp.page.ple_conv + mhsp.page.ple_conv_len);
    }
    if (mhsp.page.tok_hist != nullptr && mhsp.page.tok_hist_len > 0) {
        plan.tok_hist.reserve(mhsp.page.tok_hist_len);
        const uint32_t vocab_bound = target.vocab_size > 0 ? target.vocab_size : mhsp.page.header.vocab;
        for (size_t ti = 0; ti < mhsp.page.tok_hist_len; ++ti) {
            const int32_t raw_tid = mhsp.page.tok_hist[ti];
            if (raw_tid < 0 || (vocab_bound > 0 && static_cast<uint32_t>(raw_tid) >= vocab_bound)) {
                return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                            "MHSP tok_hist token id out of vocabulary range");
            }
            plan.tok_hist.push_back(static_cast<uint32_t>(raw_tid));
        }
    }

    std::set<uint32_t> seen_layer_ids;
    uint32_t gdn_seen = 0;
    uint32_t qsa_seen = 0;
    plan.layers.reserve(mhsp.page.n_layer_rows);

    for (size_t i = 0; i < mhsp.page.n_layer_rows; ++i) {
        const mk_mhsp_layer_t & ml = mhsp.page.layers[i];
        const uint32_t lid = ml.row.layer_id;
        if (!seen_layer_ids.insert(lid).second) {
            return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                        "duplicate layer_id in MHSP page");
        }
        if (target.n_layers > 0 && lid >= target.n_layers) {
            return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                        "MHSP layer_id out of range");
        }
        if (!target.layer_types.empty()) {
            if (lid >= target.layer_types.size() || target.layer_types[lid] != ml.row.layer_type) {
                return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                            "MHSP layer_type mismatch at layer " + std::to_string(lid));
            }
        }

        MhspStagedLayer staged;
        staged.layer_id = lid;
        staged.layer_type = ml.row.layer_type;
        if (!target.slot_indices.empty() && lid < target.slot_indices.size()) {
            staged.slot_index = target.slot_indices[lid];
        } else {
            staged.slot_index = (ml.row.layer_type == MK_MHSP_LAYER_TYPE_GDN) ? gdn_seen : qsa_seen;
        }

        const bool has_kv = (ml.row.presence & MK_MHSP_PRESENCE_KV) != 0;
        const bool has_conv = (ml.row.presence & MK_MHSP_PRESENCE_CONV) != 0;
        const bool has_gdn = (ml.row.presence & MK_MHSP_PRESENCE_GDN) != 0;
        const bool has_idx = (ml.row.presence & MK_MHSP_PRESENCE_INDEXER) != 0;

        if (ml.row.layer_type == MK_MHSP_LAYER_TYPE_GDN) {
            if (!has_conv || !has_gdn || !ml.gdn_conv_state || !ml.gdn_state) {
                return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                            "MHSP GDN layer missing conv_state or gdn_state");
            }
            if (target.gdn_conv_dim > 0 && target.gdn_conv_kernel > 1 &&
                ml.gdn_conv_len != static_cast<size_t>(target.gdn_conv_dim) * (target.gdn_conv_kernel - 1u)) {
                return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                            "MHSP GDN conv_state length mismatch");
            }
            if (target.gdn_n_heads > 0 && target.gdn_head_dim > 0 &&
                ml.gdn_state_len != static_cast<size_t>(target.gdn_n_heads) * target.gdn_head_dim * target.gdn_head_dim) {
                return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                            "MHSP GDN state length mismatch");
            }
            staged.has_conv = true;
            staged.has_gdn = true;
            staged.conv_state.assign(ml.gdn_conv_state, ml.gdn_conv_state + ml.gdn_conv_len);
            staged.gdn_state.assign(ml.gdn_state, ml.gdn_state + ml.gdn_state_len);
            ++gdn_seen;
        } else if (ml.row.layer_type == MK_MHSP_LAYER_TYPE_QSA) {
            if (!has_kv || !ml.k_bytes || !ml.v_bytes) {
                return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                            "MHSP QSA layer missing K/V payload");
            }
            const uint32_t kv_heads = mhsp.page.header.n_kv_heads;
            const uint32_t head_dim = mhsp.page.header.head_dim;
            if (target.qsa_kv_heads > 0 && kv_heads != target.qsa_kv_heads) {
                return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                            "MHSP QSA kv_heads mismatch");
            }
            if (target.qsa_head_dim > 0 && head_dim != target.qsa_head_dim) {
                return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                            "MHSP QSA head_dim mismatch");
            }
            staged.has_kv = true;
            if (auto e = stage_hybrid_kv_planes(
                    ml.k_bytes, ml.v_bytes, ml.kv_bytes_len, mhsp.page.header.kv_type,
                    plan.n_pos, kv_heads, head_dim, stage_mode, "MHSP QSA",
                    staged.k_f32, staged.v_f32, staged.k_bf16, staged.v_bf16);
                !e.ok()) {
                return e;
            }

            if (has_idx) {
                if (target.idx_pool_stride > 0 && ml.row.pool_stride != target.idx_pool_stride) {
                    return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                                "MHSP QSA pool_stride mismatch");
                }
                const uint32_t idx_hd = mhsp.page.header.idx_hd;
                if (target.idx_head_dim > 0 && idx_hd != target.idx_head_dim) {
                    return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                                "MHSP QSA idx_head_dim mismatch");
                }
                staged.has_indexer = true;
                staged.idx_n_pooled = ml.row.n_pool;
                if (ml.indexer_pooled_keys && ml.indexer_pooled_len > 0) {
                    staged.idx_pooled.assign(ml.indexer_pooled_keys, ml.indexer_pooled_keys + ml.indexer_pooled_len);
                }
                // Linearize circular 64-entry indexer ring tail [max(0, n_pos - 64), n_pos) in chronological order.
                if (ml.indexer_ring && ml.indexer_ring_len > 0 && idx_hd > 0 && ml.row.pool_stride > 0) {
                    const uint32_t take = std::min<uint32_t>(plan.n_pos, MK_MHSP_INDEXER_RING_ENTRIES);
                    const uint32_t start_pos = plan.n_pos - take;
                    staged.idx_ring_len = take;
                    staged.idx_ring_linearized.resize(static_cast<size_t>(take) * idx_hd);
                    for (uint32_t r = 0; r < take; ++r) {
                        const uint32_t slot = (start_pos + r) % MK_MHSP_INDEXER_RING_ENTRIES;
                        std::memcpy(
                            staged.idx_ring_linearized.data() + static_cast<size_t>(r) * idx_hd,
                            ml.indexer_ring + static_cast<size_t>(slot) * idx_hd,
                            static_cast<size_t>(idx_hd) * sizeof(float));
                    }
                }
            }
            ++qsa_seen;
        }
        plan.layers.push_back(std::move(staged));
    }

    if (target.n_gdn > 0 && gdn_seen != target.n_gdn) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "MHSP missing required GDN layers");
    }
    if (target.n_qsa > 0 && qsa_seen != target.n_qsa) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "MHSP missing required QSA layers");
    }

    out_plan = std::move(plan);
    return MongrelKvError::success();
}

MongrelKvError plan_chsp_hydration(
    const MongrelKvVerifiedPage & verified,
    const ChspTargetContract & target,
    ChspHydrationPlan & out_plan,
    MongrelKvStageMode stage_mode) {
    out_plan = ChspHydrationPlan{};
    if (verified.format != MongrelKvFormat::Chsp) {
        return MongrelKvError::make(MongrelKvErrorKind::UnsupportedArchitecture,
                                    "mongrel_kv_unsupported_architecture",
                                    "expected CHSP page for Nemotron-H/Cascade hybrid hydration");
    }
    if (auto err = verified.verify_pinned_integrity(); !err.ok()) return err;

    // Decode & validate wire payload BEFORE checking architecture support (fail-closed validation).
    MkChspGuard chsp;
    const mk_status_t st = mk_chsp_decode_bounded(
        verified.page_data(), verified.page_size(),
        verified.effective_max_blob_bytes, verified.effective_max_decoded_bytes, &chsp.page);
    if (st != MK_OK) return map_mk_error(st, "CHSP Phase-1 decode failed");

    if (!target.supports_chsp) {
        return MongrelKvError::make(MongrelKvErrorKind::UnsupportedArchitecture,
                                    "mongrel_kv_unsupported_architecture",
                                    "target model architecture does not support CHSP Mamba-2 hybrid state");
    }
    if (verified.pos_offset != 0 || verified.captured_token_origin != 0) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "CHSP requires pos_offset=0 and captured_token_origin=0");
    }
    if (chsp.page.header.rope_dim != target.rope_dim || chsp.page.header.rope_dim != 0) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "CHSP pure-NoPE invariant violated (rope_dim must be 0)");
    }
    if (chsp.page.envelope.n_pos > target.context_length) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "CHSP n_pos exceeds target context length");
    }
    if (target.n_mamba > 0 && chsp.page.header.n_mamba != target.n_mamba) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "CHSP n_mamba layer count mismatch");
    }
    if (target.n_attn > 0 && chsp.page.header.n_attn != target.n_attn) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "CHSP n_attn layer count mismatch");
    }
    const uint64_t chsp_conv_channels = static_cast<uint64_t>(chsp.page.header.ssm_inner_size) +
                                        2ull * chsp.page.header.ssm_n_groups * chsp.page.header.ssm_state_size;
    if (target.ssm_conv_channels > 0 && chsp_conv_channels != target.ssm_conv_channels) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "CHSP ssm_conv_channels mismatch");
    }
    if (target.ssm_conv_kernel > 0 && chsp.page.header.ssm_conv_kernel != target.ssm_conv_kernel) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "CHSP ssm_conv_kernel mismatch");
    }
    if (target.ssm_n_heads > 0 && chsp.page.header.ssm_n_heads != target.ssm_n_heads) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "CHSP ssm_n_heads mismatch");
    }
    if (target.ssm_head_dim > 0 && chsp.page.header.ssm_head_dim != target.ssm_head_dim) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "CHSP ssm_head_dim mismatch");
    }
    if (target.ssm_d_state > 0 && chsp.page.header.ssm_state_size != target.ssm_d_state) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "CHSP ssm_state_size mismatch");
    }
    if (target.attn_kv_heads > 0 && chsp.page.header.n_kv_heads != target.attn_kv_heads) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "CHSP attn_n_kv_heads mismatch");
    }
    if (target.attn_head_dim > 0 && chsp.page.header.head_dim != target.attn_head_dim) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "CHSP attn_head_dim mismatch");
    }
    if (!target.expected_layer_pattern.empty()) {
        const std::string wire_pat =
            chsp.page.header.layer_pattern
                ? std::string(reinterpret_cast<const char *>(chsp.page.header.layer_pattern),
                              static_cast<size_t>(chsp.page.header.layer_pattern_len))
                : std::string{};
        if (!chsp_layer_pattern_matches(wire_pat, target.expected_layer_pattern)) {
            return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                        "CHSP layer_pattern mismatch with loaded Nemotron-H checkpoint");
        }
    }

    ChspHydrationPlan plan;
    plan.n_pos = chsp.page.envelope.n_pos;
    plan.tmax = chsp.page.envelope.tmax;
    plan.rope_dim = chsp.page.header.rope_dim;

    plan.mamba_layers.reserve(chsp.page.n_mamba_layers);
    for (size_t i = 0; i < chsp.page.n_mamba_layers; ++i) {
        const mk_chsp_mamba_layer_t & ml = chsp.page.mamba_layers[i];
        ChspStagedMambaLayer staged;
        staged.mamba_idx = static_cast<uint32_t>(i);
        if (ml.conv_state && ml.conv_len > 0) {
            staged.conv_state.assign(ml.conv_state, ml.conv_state + ml.conv_len);
        }
        if (ml.ssm_state && ml.ssm_len > 0) {
            staged.ssm_state.assign(ml.ssm_state, ml.ssm_state + ml.ssm_len);
        }
        plan.mamba_layers.push_back(std::move(staged));
    }

    const uint32_t kv_heads = chsp.page.header.n_kv_heads;
    const uint32_t head_dim = chsp.page.header.head_dim;
    plan.attn_layers.reserve(chsp.page.n_attn_layers);
    for (size_t i = 0; i < chsp.page.n_attn_layers; ++i) {
        const mk_chsp_attn_layer_t & al = chsp.page.attn_layers[i];
        ChspStagedAttnLayer staged;
        staged.attn_idx = static_cast<uint32_t>(i);
        if (auto e = stage_hybrid_kv_planes(
                al.k_bytes, al.v_bytes, al.kv_bytes_len, chsp.page.header.kv_type,
                plan.n_pos, kv_heads, head_dim, stage_mode, "CHSP attention",
                staged.k_f32, staged.v_f32, staged.k_bf16, staged.v_bf16);
            !e.ok()) {
            return e;
        }
        plan.attn_layers.push_back(std::move(staged));
    }

    if (chsp.page.last_hidden && chsp.page.last_hidden_len > 0) {
        plan.last_hidden.assign(chsp.page.last_hidden, chsp.page.last_hidden + chsp.page.last_hidden_len);
    }

    out_plan = std::move(plan);
    return MongrelKvError::success();
}

bool chsp_layer_pattern_matches(const std::string & wire_pat, const std::string & expected_pat) {
    if (wire_pat.empty() || expected_pat.empty()) return false;
    std::string norm_wire;
    std::string wire_stateful;
    bool wire_has_stateless = false;
    norm_wire.reserve(wire_pat.size());
    wire_stateful.reserve(wire_pat.size());
    for (char ch : wire_pat) {
        if (ch == 'M') {
            norm_wire.push_back('M');
            wire_stateful.push_back('M');
        } else if (ch == 'A' || ch == '*') {
            norm_wire.push_back('A');
            wire_stateful.push_back('A');
        } else if (ch == '-' || ch == 'E') {
            norm_wire.push_back(ch);
            wire_has_stateless = true;
        } else {
            return false;
        }
    }
    std::string norm_exp;
    std::string exp_stateful;
    norm_exp.reserve(expected_pat.size());
    exp_stateful.reserve(expected_pat.size());
    for (char ch : expected_pat) {
        if (ch == 'M') {
            norm_exp.push_back('M');
            exp_stateful.push_back('M');
        } else if (ch == 'A' || ch == '*') {
            norm_exp.push_back('A');
            exp_stateful.push_back('A');
        } else if (ch == '-' || ch == 'E') {
            norm_exp.push_back(ch);
        } else {
            return false;
        }
    }
    if (wire_has_stateless) return norm_wire == norm_exp;
    return wire_stateful == exp_stateful;
}

MongrelKvError transpose_chsp_conv_to_channel_major(
    const std::vector<float> & tap_major,
    uint32_t hist,
    uint32_t d_conv_ch,
    std::vector<float> & out_channel_major) {
    out_channel_major.clear();
    const uint64_t expected = static_cast<uint64_t>(hist) * static_cast<uint64_t>(d_conv_ch);
    if (hist == 0 || d_conv_ch == 0 || expected != tap_major.size()) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "CHSP conv_state size does not match [d_conv - 1, d_conv_ch]");
    }
    out_channel_major.resize(tap_major.size());
    for (uint32_t k = 0; k < hist; ++k) {
        const size_t src_row = static_cast<size_t>(k) * static_cast<size_t>(d_conv_ch);
        for (uint32_t c = 0; c < d_conv_ch; ++c) {
            out_channel_major[static_cast<size_t>(c) * static_cast<size_t>(hist) + static_cast<size_t>(k)] =
                tap_major[src_row + static_cast<size_t>(c)];
        }
    }
    return MongrelKvError::success();
}

MongrelKvError permute_gdn_state_v_heads(
    const std::vector<float> & src,
    uint32_t nk,
    uint32_t nv,
    uint32_t head_elems,
    bool hf_to_gguf,
    std::vector<float> & dst) {
    dst.clear();
    if (nk == 0 || nv == 0 || head_elems == 0 || (nv % nk) != 0) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "invalid GDN head geometry for V-head permutation");
    }
    const size_t total = static_cast<size_t>(nv) * static_cast<size_t>(head_elems);
    if (src.size() != total) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "GDN state buffer length mismatch for V-head permutation");
    }
    if (nv == nk) {
        dst = src;
        return MongrelKvError::success();
    }
    dst.resize(total);
    const uint32_t ratio = nv / nk;
    for (uint32_t qh = 0; qh < nk; ++qh) {
        for (uint32_t v = 0; v < ratio; ++v) {
            const uint32_t hf_h = qh * ratio + v;
            const uint32_t gguf_h = v * nk + qh;
            const uint32_t from = hf_to_gguf ? hf_h : gguf_h;
            const uint32_t to = hf_to_gguf ? gguf_h : hf_h;
            std::memcpy(dst.data() + static_cast<size_t>(to) * head_elems,
                        src.data() + static_cast<size_t>(from) * head_elems,
                        static_cast<size_t>(head_elems) * sizeof(float));
        }
    }
    return MongrelKvError::success();
}

MongrelKvError permute_gdn_conv_v_channels(
    const std::vector<float> & src,
    uint32_t taps,
    uint32_t nk,
    uint32_t nv,
    uint32_t dk,
    uint32_t dv,
    bool hf_to_gguf,
    std::vector<float> & dst) {
    dst.clear();
    if (taps == 0 || nk == 0 || nv == 0 || dk == 0 || dv == 0 || (nv % nk) != 0) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "invalid GDN conv geometry for V-channel permutation");
    }
    const size_t qk_ch = static_cast<size_t>(2u) * nk * dk;
    const size_t v_ch = static_cast<size_t>(nv) * dv;
    const size_t row_ch = qk_ch + v_ch;
    const size_t total = static_cast<size_t>(taps) * row_ch;
    if (src.size() != total) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "GDN conv_state buffer length mismatch for V-channel permutation");
    }
    if (nv == nk) {
        dst = src;
        return MongrelKvError::success();
    }
    dst.resize(total);
    const uint32_t ratio = nv / nk;
    for (uint32_t t = 0; t < taps; ++t) {
        const float * srow = src.data() + static_cast<size_t>(t) * row_ch;
        float * drow = dst.data() + static_cast<size_t>(t) * row_ch;
        std::memcpy(drow, srow, qk_ch * sizeof(float));
        for (uint32_t qh = 0; qh < nk; ++qh) {
            for (uint32_t v = 0; v < ratio; ++v) {
                const uint32_t hf_h = qh * ratio + v;
                const uint32_t gguf_h = v * nk + qh;
                const uint32_t from = hf_to_gguf ? hf_h : gguf_h;
                const uint32_t to = hf_to_gguf ? gguf_h : hf_h;
                std::memcpy(drow + qk_ch + static_cast<size_t>(to) * dv,
                            srow + qk_ch + static_cast<size_t>(from) * dv,
                            static_cast<size_t>(dv) * sizeof(float));
            }
        }
    }
    return MongrelKvError::success();
}

}  // namespace tqllm
