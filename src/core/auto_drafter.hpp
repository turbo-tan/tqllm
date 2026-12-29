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
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace tqllm {

struct AutoDrafterFile {
    const char * arch;      // general.architecture of the model it drafts for
    const char * repo;      // Hugging Face repo that serves it
    const char * path;      // path in that repo (also the path under the model folder and the cache)
    const char * sha256;    // of the file
    uint64_t bytes;
    uint32_t hidden;        // <arch>.embedding_length of the model it drafts for (its dflash.embedding_length)
};
// The table: one architecture can hold models of several widths (qwen4exp is Qwen4-35B-A3B, hidden 2048, and Flash-Next,
// hidden 2560), and a drafter only fits the width it was trained for (#323: Flash-Next got the 35B drafter and exited).
inline const AutoDrafterFile * auto_drafter_files(size_t & n) {
    static const AutoDrafterFile files[] = {
        {"qwen4exp", "YTan2000/Qwen4.0-35B-A3B-TQ", "drafters/Qwen4-35B-A3B-DFlash2-Q8_0.gguf",
         "5dcdad89453cfa10401322421de15dee7aadc4a1e84111d199ff6e7d2ab35c98", 420178688ull, 2048},
    };
    n = sizeof(files) / sizeof(files[0]);
    return files;
}
// the default drafter for a model of this architecture and hidden size; nullptr when none fits
inline const AutoDrafterFile * auto_drafter_for(const std::string & arch, uint32_t hidden) {
    size_t n = 0;
    const AutoDrafterFile * files = auto_drafter_files(n);
    for (size_t i = 0; i < n; ++i) if (arch == files[i].arch && hidden == files[i].hidden) return &files[i];
    return nullptr;
}
// whether some default drafter exists for the architecture (at another width): tqserve then says why it serves without
inline bool auto_drafter_arch_known(const std::string & arch) {
    size_t n = 0;
    const AutoDrafterFile * files = auto_drafter_files(n);
    for (size_t i = 0; i < n; ++i) if (arch == files[i].arch) return true;
    return false;
}

// whether tqserve attaches the default drafter (pure: tests/auto_drafter.cpp). Not with a vision encoder: image prompts do
// not run with a DFlash2 drafter, so every image request of a server started with --mmproj failed; the model's own MTP
// head drafts there. `forced` (--drafter dflash2) is the user's own choice of faster text over images, and wins.
// `reads_gguf` is false for an engine that cannot read a GGUF drafter: nothing is attached then, not even with `forced`.
inline bool auto_drafter_wanted(const std::string & arch, uint32_t hidden, bool draft_given, bool native_mtp, bool disabled,
                                uint32_t np, bool fitq, bool images = false, bool forced = false,
                                bool reads_gguf = true) {
    return reads_gguf && auto_drafter_for(arch, hidden) && !draft_given && !native_mtp && !disabled && np <= 1 && !fitq && (!images || forced);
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

#ifndef _WIN32  // the download uses POSIX shell quoting, a download tool and sha256sum
namespace auto_drafter_detail {
inline std::string quote(const std::string & s) {  // single-quoted shell word
    std::string o = "'";
    for (char c : s) o += c == '\'' ? std::string("'\\''") : std::string(1, c);
    return o + "'";
}
// fetch url into out; returns the shell's exit status, 127 when no download tool is on PATH
inline int fetch(const std::string & url, const std::string & out) {
    const std::string u = quote(url), o = quote(out);
    return std::system(("if command -v curl >/dev/null; then curl -fL --retry 3 --connect-timeout 15 -sS -o " + o + " " + u +
                        "; elif command -v wget >/dev/null; then wget -q --tries=3 --connect-timeout=15 -O " + o + " " + u +
                        "; elif command -v python3 >/dev/null; then python3 -I -c 'import shutil, sys, urllib.request as r; "
                        "shutil.copyfileobj(r.urlopen(sys.argv[1], timeout=60), open(sys.argv[2], \"wb\"))' " + u + " " + o +
                        "; else exit 127; fi").c_str());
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
    const int rc = auto_drafter_detail::fetch(url, part.string());
    const char * why = WIFEXITED(rc) && WEXITSTATUS(rc) == 127 ? "it needs curl, wget or python3, and none of them is installed"
                     : rc != 0                                  ? "the download failed; is this machine online?"
                     : fs::file_size(part, ec) != f.bytes || ec ? "the download is incomplete"
                     : !auto_drafter_detail::sha256_ok(part, f.sha256) ? "the sha256 check failed (a bad copy, or no sha256sum)"
                                                                       : nullptr;
    if (why) {
        fs::remove(part, ec);
        std::fprintf(stderr, "tqserve: WARN no DFlash2 drafter: %s. Serving with the slower built-in drafting. To fix it, put %s "
                             "next to the model.\n", why, f.path);
        return {};
    }
    fs::rename(part, dst, ec);
    return ec ? std::string{} : dst.string();
#endif
}

}  // namespace tqllm
