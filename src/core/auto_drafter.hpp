#pragma once
// Default drafter for a model GGUF (owner 2026-12-16): a Qwen4-35B-A3B (qwen4exp) GGUF served for one user drafts with the
// DFlash2 drafter (3090 coding decode 446 -> 647 tok/s, same pass rate; tqllm/results/20261215_qwen4_3090_decode_profile).
// tqserve looks for the file next to the model, then in the cache, and otherwise downloads it once from YTan2000 with a
// sha256 check. Without it (offline, a failed download) the server starts as it did before (--mtp: the model's MTP head).
// Not used when: -md / --mtp is given, --no-auto-draft, --np > 1 (the engine drafts several sequences with MTP, which a
// DFlash2 file given with -md would keep from loading), or a FITQ model (no external drafter there).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>
#ifndef _WIN32
#include <pwd.h>
#include <unistd.h>
#endif

namespace tqllm {

struct AutoDrafterFile {
    const char * arch;      // general.architecture of the model it drafts for
    const char * repo;      // Hugging Face repo that serves it
    const char * path;      // path in that repo (also the path under the model folder and the cache)
    const char * sha256;    // of the file
    uint64_t bytes;
};
inline const AutoDrafterFile * auto_drafter_for(const std::string & arch) {
    static const AutoDrafterFile files[] = {
        {"qwen4exp", "YTan2000/Qwen4.0-35B-A3B-TQ", "drafters/Qwen4-35B-A3B-DFlash2-Q8_0.gguf",
         "5dcdad89453cfa10401322421de15dee7aadc4a1e84111d199ff6e7d2ab35c98", 420178688ull},
    };
    for (const auto & f : files) if (arch == f.arch) return &f;
    return nullptr;
}

// whether tqserve attaches the default drafter (pure: tests/auto_drafter.cpp)
inline bool auto_drafter_wanted(const std::string & arch, bool draft_given, bool native_mtp, bool disabled, uint32_t np,
                                bool fitq) {
    return auto_drafter_for(arch) && !draft_given && !native_mtp && !disabled && np <= 1 && !fitq;
}

// candidate local paths, in order: <model dir>/<path>, <model dir>/<file name>, <cache>/<path>
inline std::vector<std::filesystem::path> auto_drafter_candidates(const std::string & model, const AutoDrafterFile & f,
                                                                   const std::filesystem::path & cache) {
    const auto dir = std::filesystem::path(model).parent_path();
    const auto rel = std::filesystem::path(f.path);
    return {dir / rel, dir / rel.filename(), cache / rel};
}

inline std::filesystem::path auto_drafter_cache() {  // ~/.cache/tqllm of the user running tqserve (passwd entry)
#ifndef _WIN32  // Windows: the temp directory below
    if (const passwd * pw = getpwuid(getuid()); pw && pw->pw_dir && *pw->pw_dir)
        return std::filesystem::path(pw->pw_dir) / ".cache" / "tqllm";
#endif
    return std::filesystem::temp_directory_path() / "tqllm";
}

#ifndef _WIN32  // the download uses POSIX shell quoting, curl and sha256sum
namespace auto_drafter_detail {
inline std::string quote(const std::string & s) {  // single-quoted shell word
    std::string o = "'";
    for (char c : s) o += c == '\'' ? std::string("'\\''") : std::string(1, c);
    return o + "'";
}
inline bool sha256_ok(const std::filesystem::path & p, const char * want) {
    FILE * pipe = popen(("sha256sum " + quote(p.string()) + " 2>/dev/null").c_str(), "r");
    if (!pipe) return false;
    char buf[65] = {};
    const size_t n = std::fread(buf, 1, 64, pipe);
    pclose(pipe);
    return n == 64 && std::string(buf, 64) == want;
}
}  // namespace auto_drafter_detail
#endif

// A local path to the default drafter for `model`, downloading it into the cache when no copy exists; empty (and a note on
// stderr) when it cannot be had. A local copy of the right size is used as is; a download is checked against its sha256.
inline std::string auto_drafter_path(const std::string & model, const AutoDrafterFile & f) {
    namespace fs = std::filesystem;
    const auto cache = auto_drafter_cache();
    for (const auto & p : auto_drafter_candidates(model, f, cache)) {
        std::error_code ec;
        if (fs::is_regular_file(p, ec) && fs::file_size(p, ec) == f.bytes) return p.string();
    }
#ifdef _WIN32  // no download on Windows: a local copy only
    std::fprintf(stderr, "tqserve: no DFlash2 drafter next to the model or in %s: serving without it. Put %s next to the model "
                         "to use it.\n", cache.string().c_str(), f.path);
    return {};
#else
    const auto dst = cache / f.path, part = fs::path(dst.string() + ".part");
    std::error_code ec;
    fs::create_directories(dst.parent_path(), ec);
    const std::string url = std::string("https://huggingface.co/") + f.repo + "/resolve/main/" + f.path;
    std::fprintf(stderr, "tqserve: downloading the DFlash2 drafter (%.0f MB, first run only)\n  %s\n  -> %s\n",
                 f.bytes / 1048576.0, url.c_str(), dst.string().c_str());
    const std::string cmd = "curl -fL --retry 3 --connect-timeout 15 -sS -o " + auto_drafter_detail::quote(part.string()) + " " +
                            auto_drafter_detail::quote(url);
    if (std::system(cmd.c_str()) != 0 || !fs::is_regular_file(part, ec) || fs::file_size(part, ec) != f.bytes ||
        !auto_drafter_detail::sha256_ok(part, f.sha256)) {
        fs::remove(part, ec);
        std::fprintf(stderr, "tqserve: the DFlash2 drafter could not be downloaded (offline, no curl / sha256sum, or a bad "
                             "copy): serving without it (--mtp uses the model's own MTP head). Put %s next to the model to use it.\n", f.path);
        return {};
    }
    fs::rename(part, dst, ec);
    return ec ? std::string{} : dst.string();
#endif
}

}  // namespace tqllm
