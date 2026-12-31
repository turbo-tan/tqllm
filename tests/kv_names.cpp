// Pure CPU unit tests for the single KV name / alias translator (no CUDA).
#include "core/kv_names.hpp"

#include <cstdio>

using namespace tqllm;

namespace {

int fails = 0;
#define CHECK(c, ...) do { \
    if (!(c)) { \
        std::printf("FAIL %s:%d ", __FILE__, __LINE__); \
        std::printf(__VA_ARGS__); \
        std::printf("\n"); \
        ++fails; \
    } \
} while (0)

}  // namespace

int main() {
    CHECK(canonical_kv_pair("", "", "") == "bf16", "empty pair -> bf16");
    CHECK(canonical_kv_pair("q8", "", "") == "q8/q8", "Default --kv q8 -> q8/q8");
    CHECK(canonical_kv_pair("", "q8_0", "q8_0") == "q8/q8", "-ctk/-ctv q8_0 -> q8/q8");
    CHECK(canonical_kv_pair("", "f16", "f16") == "bf16", "-ctk/-ctv f16 -> bf16");
    CHECK(canonical_kv_pair("", "", "q4_0") == "tq3/q4", "empty cache_k defaults to tq3");

    CHECK(canonical_kv_name(KvNameEngine::Default, "q8") == "q8/q8", "Default q8");
    CHECK(canonical_kv_name(KvNameEngine::Default, "f16") == "bf16", "Default f16");
    CHECK(canonical_kv_name(KvNameEngine::Default, "toy-small") == "toy-small", "Default keeps unknown");

    CHECK(canonical_kv_name(KvNameEngine::FlashNext, "") == "bf16", "FlashNext empty");
    CHECK(canonical_kv_name(KvNameEngine::FlashNext, "f16") == "bf16", "FlashNext f16");
    CHECK(canonical_kv_name(KvNameEngine::FlashNext, "bf16/bf16") == "bf16", "FlashNext bf16/bf16");
    CHECK(canonical_kv_name(KvNameEngine::FlashNext, "f16/bf16") == "bf16", "FlashNext f16/bf16");
    CHECK(canonical_kv_name(KvNameEngine::FlashNext, "q8") == "qsa-q8", "FlashNext q8 -> qsa-q8");
    CHECK(canonical_kv_name(KvNameEngine::FlashNext, "q8/q8") == "qsa-q8", "FlashNext q8/q8");
    CHECK(canonical_kv_name(KvNameEngine::FlashNext, "q8_0") == "qsa-q8", "FlashNext q8_0");
    CHECK(canonical_kv_name(KvNameEngine::FlashNext, "q8_0/q8_0") == "qsa-q8", "FlashNext q8_0/q8_0");
    CHECK(canonical_kv_name(KvNameEngine::FlashNext, "q8/q4") == "qsa-q8q4", "FlashNext q8/q4");
    CHECK(canonical_kv_name(KvNameEngine::FlashNext, "q8_0/q4_0") == "qsa-q8q4", "FlashNext q8_0/q4_0");
    // Mixed spellings newly accepted by canonicalization.
    CHECK(canonical_kv_name(KvNameEngine::FlashNext, "q8/q4_0") == "qsa-q8q4", "FlashNext q8/q4_0");
    CHECK(canonical_kv_name(KvNameEngine::FlashNext, "q8_0/q4") == "qsa-q8q4", "FlashNext q8_0/q4");
    CHECK(canonical_kv_name(KvNameEngine::FlashNext, "tq3") == "tq3", "FlashNext keeps tq3 for refusal");
    CHECK(canonical_kv_name(KvNameEngine::FlashNext, "a/b/c") == "a/b/c", "FlashNext preserves multi-slash unknown");
    CHECK(canonical_kv_name(KvNameEngine::FlashNext, "bogus") == "bogus", "FlashNext keeps bogus");

    CHECK(canonical_kv_name(KvNameEngine::Muse, "q8") == "q8/q8", "Muse q8 -> q8/q8");
    CHECK(canonical_kv_name(KvNameEngine::Muse, "q8_0/q4_0") == "q8/q4", "Muse q8_0/q4_0 -> q8/q4");
    CHECK(canonical_kv_name(KvNameEngine::Muse, "f16/f16") == "bf16", "Muse f16/f16 -> bf16");
    CHECK(canonical_kv_name(KvNameEngine::Muse, "tq3") == "tq3", "Muse keeps unsupported");

    CHECK(canonical_kv_name(KvNameEngine::MetalQwen4, "q8") == "qsa-q8", "Metal q8");
    CHECK(canonical_kv_name(KvNameEngine::MetalQwen4, "int8") == "qsa-q8", "Metal int8");
    // Newly accepted Metal spellings for --kv q8_0 and q8_0/q8_0.
    CHECK(canonical_kv_name(KvNameEngine::MetalQwen4, "q8_0") == "qsa-q8", "Metal q8_0 -> qsa-q8");
    CHECK(canonical_kv_name(KvNameEngine::MetalQwen4, "q8_0/q8_0") == "qsa-q8", "Metal q8_0/q8_0 -> qsa-q8");
    CHECK(canonical_kv_name(KvNameEngine::MetalQwen4, "f16") == "bf16", "Metal f16");
    CHECK(canonical_kv_name(KvNameEngine::MetalQwen4, "bf16/bf16") == "bf16", "Metal bf16/bf16");
    CHECK(canonical_kv_name(KvNameEngine::MetalQwen4, "qsa-q8q4") == "qsa-q8q4", "Metal preserves qsa-q8q4");

    if (fails) {
        std::printf("kv_names: %d failure(s)\n", fails);
        return 1;
    }
    std::printf("kv_names: ok\n");
    return 0;
}
