// auto_drafter.hpp: when tqserve attaches the default DFlash2 drafter, and where it looks for it
#include "auto_drafter.hpp"
#include <fstream>
#include <cstdio>

static int fails = 0;
static void check(bool ok, const char * what) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", what); fails += !ok; }

int main() {
    using tqllm::auto_drafter_wanted;
    check(auto_drafter_wanted("qwen4exp", 2048, false, false, false, 1, false), "qwen4exp, one user: DFlash2 by default");
    check(!auto_drafter_wanted("qwen4exp", 2048, true, false, false, 1, false), "-md given: kept");
    check(!auto_drafter_wanted("qwen4exp", 2048, false, true, false, 1, false), "--mtp given: kept");
    check(!auto_drafter_wanted("qwen4exp", 2048, false, false, true, 1, false), "--no-auto-draft");
    check(!auto_drafter_wanted("qwen4exp", 2048, false, false, false, 4, false), "--np 4: MTP drafts several sequences");
    check(!auto_drafter_wanted("qwen4exp", 2048, false, false, false, 1, true), "FITQ: no external drafter");
    check(!auto_drafter_wanted("qwen4exp", 2048, false, false, false, 1, false, true), "a vision encoder: image prompts do not run with DFlash2");
    check(auto_drafter_wanted("qwen4exp", 2048, false, false, false, 1, false, true, true), "a vision encoder and --drafter dflash2: the user's choice wins");
    check(!auto_drafter_wanted("qwen4exp", 2048, false, false, false, 4, false, true, true), "--drafter dflash2 with --np 4: still the MTP head");
    // the Mac engine reads a DFlash2 drafter from a folder only: with the GGUF drafter tqserve ended after the whole load
    check(!auto_drafter_wanted("qwen4exp", 2048, false, false, false, 1, false, false, false, false), "an engine without GGUF drafters: none");
    check(!auto_drafter_wanted("qwen4exp", 2048, false, false, false, 1, false, false, true, false), "the same with --drafter dflash2: none");
    check(!auto_drafter_wanted("qwen35", 2048, false, false, false, 1, false), "other architectures: none");
    // #323: Flash-Next is qwen4exp too (hidden 2560); the 35B drafter (hidden 2048) made tqserve exit after the whole load
    check(!auto_drafter_wanted("qwen4exp", 2560, false, false, false, 1, false), "Flash-Next (qwen4exp, hidden 2560): no 35B drafter");
    check(!auto_drafter_wanted("qwen4exp", 0, false, false, false, 1, false), "width unknown: no drafter");
    check(tqllm::auto_drafter_arch_known("qwen4exp") && !tqllm::auto_drafter_arch_known("qwen35"), "architectures with a drafter");
    const auto * f = tqllm::auto_drafter_for("qwen4exp", 2048);
    check(f && std::string(f->sha256).size() == 64 && f->bytes > 0, "qwen4exp entry has a sha256 and a size");
    const auto c = tqllm::auto_drafter_candidates("/m/q/Qwen4-35B-A3B-TQT.gguf", *f, "/c");
    check(c.size() == 3 && c[0] == "/m/q/drafters/Qwen4-35B-A3B-DFlash2-Q8_0.gguf" &&
          c[1] == "/m/q/Qwen4-35B-A3B-DFlash2-Q8_0.gguf" && c[2] == "/c/drafters/Qwen4-35B-A3B-DFlash2-Q8_0.gguf",
          "looks next to the model, then in the cache");
#ifndef _WIN32  // a machine without curl still gets the drafter (a rented GPU box served without it, 2026-12-21)
    {
        namespace fs = std::filesystem;
        const fs::path dir = fs::temp_directory_path() / ("tqllm_auto_drafter_" + std::to_string(getpid()));
        fs::create_directories(dir / "py"); fs::create_directories(dir / "none");
        std::ofstream(dir / "src file.bin") << "drafter bytes";
        const std::string path = std::getenv("PATH") ? std::getenv("PATH") : "", url = "file://" + (dir / "src%20file.bin").string();
        const auto got = [&](const char * name) {
            std::string s; std::getline(std::ifstream(dir / name) >> std::ws, s); return s;
        };
        const bool have_py = std::system(("ln -s \"$(command -v python3)\" '" + (dir / "py" / "python3").string() + "' 2>/dev/null").c_str()) == 0
                             && fs::exists(dir / "py" / "python3");
        if (have_py) {
            setenv("PATH", (dir / "py").c_str(), 1);
            check(tqllm::auto_drafter_detail::fetch(url, (dir / "it's.bin").string()) == 0 && got("it's.bin") == "drafter bytes",
                  "no curl or wget: python3 downloads it");
            check(tqllm::auto_drafter_detail::fetch("file:///no/such/file", (dir / "bad").string()) != 0, "a failed download is reported");
        }
        setenv("PATH", (dir / "none").c_str(), 1);
        const int rc = tqllm::auto_drafter_detail::fetch(url, (dir / "b").string());
        check(WIFEXITED(rc) && WEXITSTATUS(rc) == 127, "no download tool at all: status 127");
        setenv("PATH", path.c_str(), 1);
        fs::remove_all(dir);
    }
#endif
    std::printf("%s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
