// The KV formats a backend registers itself must pass the check Flash-Next / Qwen4 makes when a model is loaded. Each
// backend has its own classes for them (kv_dense.cpp, kv_qsa_hip.hip); one without codecs() or info() loss ranks is
// caught here. Host only: nothing here touches a card.
#include "fn_kv_format.hpp"

#include <cstdio>
#include <exception>

int main() {
    using namespace tqllm::flashnext;
    struct Case { const char * asked, * name; tqllm::KvCodecs codecs; tqllm::KvLossKind loss; int rank; };
    const Case cases[] = {
        {"", "bf16", kFnBf16Codecs, tqllm::KvLossKind::Lossless, 0},
        {"bf16", "bf16", kFnBf16Codecs, tqllm::KvLossKind::Lossless, 0},
        {"q8", "qsa-q8", kFnQ8Codecs, tqllm::KvLossKind::Measured, 1},
        {"q8/q4", "qsa-q8q4", kFnQ8Q4Codecs, tqllm::KvLossKind::Measured, 2},
    };
    int fails = 0;
    for (const Case & c : cases) {
        try {
            const tqllm::KvFormat * f = fn_resolve_kv_format(c.asked);
            const tqllm::KvFormatInfo d = f->info();
            const tqllm::KvQualityRow * q = d.quality_for(tqllm::KvModelFamily::Qwen4);
            const bool rank_ok = d.loss == c.loss && q && q->auto_eligible && q->loss_rank == c.rank;
            const bool ok = std::string(f->name()) == c.name && f->codecs() == c.codecs && rank_ok;
            std::printf("%s '%s' -> %s (%s, loss=%d, rank=%d)\n", ok ? "ok  " : "FAIL", c.asked, f->name(),
                        fn_kv_codec_desc(f->codecs()).c_str(), int(d.loss), q ? q->loss_rank : -1);
            fails += !ok;
        } catch (const std::exception & e) {
            std::printf("FAIL '%s' refused: %s\n", c.asked, e.what());
            ++fails;
        }
    }
    return fails ? 1 : 0;
}
