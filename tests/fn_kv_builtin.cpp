// The KV formats a backend registers itself must pass the check Flash-Next / Qwen4 makes when a model is loaded. Each
// backend has its own classes for them (kv_dense.cpp, kv_qsa_hip.hip); one without codecs() is refused at the start.
// Host only: nothing here touches a card.
#include "fn_kv_format.hpp"

#include <cstdio>
#include <exception>

int main() {
    using namespace tqllm::flashnext;
    struct Case { const char * asked, * name; tqllm::KvCodecs codecs; };
    const Case cases[] = {
        {"", "bf16", kFnBf16Codecs}, {"bf16", "bf16", kFnBf16Codecs}, {"q8", "qsa-q8", kFnQ8Codecs}, {"q8/q4", "qsa-q8q4", kFnQ8Q4Codecs},
    };
    int fails = 0;
    for (const Case & c : cases) {
        try {
            const tqllm::KvFormat * f = fn_resolve_kv_format(c.asked);
            const bool ok = std::string(f->name()) == c.name && f->codecs() == c.codecs;
            std::printf("%s '%s' -> %s (%s)\n", ok ? "ok  " : "FAIL", c.asked, f->name(), fn_kv_codec_desc(f->codecs()).c_str());
            fails += !ok;
        } catch (const std::exception & e) {
            std::printf("FAIL '%s' refused: %s\n", c.asked, e.what());
            ++fails;
        }
    }
    return fails ? 1 : 0;
}
