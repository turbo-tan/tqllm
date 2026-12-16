// auto_drafter.hpp: when tqserve attaches the default DFlash2 drafter, and where it looks for it
#include "auto_drafter.hpp"
#include <cstdio>

static int fails = 0;
static void check(bool ok, const char * what) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", what); fails += !ok; }

int main() {
    using tqllm::auto_drafter_wanted;
    check(auto_drafter_wanted("qwen4exp", false, false, false, 1, false), "qwen4exp, one user: DFlash2 by default");
    check(!auto_drafter_wanted("qwen4exp", true, false, false, 1, false), "-md given: kept");
    check(!auto_drafter_wanted("qwen4exp", false, true, false, 1, false), "--mtp given: kept");
    check(!auto_drafter_wanted("qwen4exp", false, false, true, 1, false), "--no-auto-draft");
    check(!auto_drafter_wanted("qwen4exp", false, false, false, 4, false), "--np 4: MTP drafts several sequences");
    check(!auto_drafter_wanted("qwen4exp", false, false, false, 1, true), "FITQ: no external drafter");
    check(!auto_drafter_wanted("qwen35", false, false, false, 1, false), "other architectures: none");
    const auto * f = tqllm::auto_drafter_for("qwen4exp");
    check(f && std::string(f->sha256).size() == 64 && f->bytes > 0, "qwen4exp entry has a sha256 and a size");
    const auto c = tqllm::auto_drafter_candidates("/m/q/Qwen4-35B-A3B-TQT.gguf", *f, "/c");
    check(c.size() == 3 && c[0] == "/m/q/drafters/Qwen4-35B-A3B-DFlash2-Q8_0.gguf" &&
          c[1] == "/m/q/Qwen4-35B-A3B-DFlash2-Q8_0.gguf" && c[2] == "/c/drafters/Qwen4-35B-A3B-DFlash2-Q8_0.gguf",
          "looks next to the model, then in the cache");
    std::printf("%s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
