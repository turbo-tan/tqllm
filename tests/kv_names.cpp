// Pure CPU unit tests for shared KV side/pair canonicalization (no CUDA).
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
    CHECK(canonical_kv_side("q8_0") == "q8", "side q8_0 -> q8");
    CHECK(canonical_kv_side("q4_0") == "q4", "side q4_0 -> q4");
    CHECK(canonical_kv_side("tq3_0") == "tq3", "side tq3_0 -> tq3");
    CHECK(canonical_kv_side("f16") == "bf16", "side f16 -> bf16");
    CHECK(canonical_kv_side("bf16") == "bf16", "side bf16 stays bf16");
    CHECK(canonical_kv_side("toy-small") == "toy-small", "side keeps unknown");

    CHECK(canonical_kv_pair("", "", "") == "bf16", "empty pair -> bf16");
    CHECK(canonical_kv_pair("q8", "", "") == "q8/q8", "--kv q8 -> q8/q8");
    CHECK(canonical_kv_pair("", "q8_0", "q8_0") == "q8/q8", "-ctk/-ctv q8_0 -> q8/q8");
    CHECK(canonical_kv_pair("", "f16", "f16") == "bf16", "-ctk/-ctv f16 -> bf16");
    CHECK(canonical_kv_pair("f16", "", "") == "f16", "--kv f16 stays f16");
    CHECK(canonical_kv_pair("", "", "q4_0") == "tq3/q4", "empty cache_k defaults to tq3");

    CHECK(canonical_kv_is_bf16(""), "empty is bf16");
    CHECK(canonical_kv_is_bf16("bf16"), "bf16 is bf16");
    CHECK(canonical_kv_is_bf16("f16"), "f16 is bf16");
    CHECK(canonical_kv_is_bf16("bf16/bf16"), "bf16/bf16 is bf16");
    CHECK(canonical_kv_is_bf16("f16/bf16"), "f16/bf16 is bf16");
    CHECK(canonical_kv_is_bf16("bf16/f16"), "bf16/f16 is bf16");
    CHECK(canonical_kv_is_bf16("f16/f16"), "f16/f16 is bf16");
    CHECK(!canonical_kv_is_bf16("q8"), "q8 is not bf16");
    CHECK(!canonical_kv_is_bf16("bf16/q8"), "bf16/q8 is not bf16");
    CHECK(!canonical_kv_is_bf16("q8/bf16"), "q8/bf16 is not bf16");
    CHECK(!canonical_kv_is_bf16("bf16/bf16/bf16"), "multi-slash is not bf16");

    if (fails) {
        std::printf("kv_names: %d failure(s)\n", fails);
        return 1;
    }
    std::printf("kv_names: ok\n");
    return 0;
}
