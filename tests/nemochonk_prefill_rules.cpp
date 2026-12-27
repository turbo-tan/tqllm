// CPU unit tests for NemoChonk prefill chunk, super-window, and deterministic scatter-sort rules.
#include "nemochonk_prefill_rules.hpp"
#include "tqllm/options.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>

using namespace tqllm;

namespace {

int fails = 0;

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++fails;
    }
}

bool parse_pair(const char * flag, const char * val, EngineOptions & o) {
    char arg0[] = "tqserve";
    std::string a1(flag), a2(val);
    char * argv[] = {arg0, a1.data(), a2.data()};
    int i = 1;
    return parse_engine_option(3, argv, i, o);
}

void test_chunk_and_super_max_rules() {
    bool clamped = false;
    check(nemochonk_resolve_chunk(0, 512, 10, &clamped) == 512 && !clamped, "resolve_chunk: 0 uses default");
    check(nemochonk_resolve_chunk(-1, 1024, 10, &clamped) == 1024 && !clamped, "resolve_chunk: negative uses default");
    check(nemochonk_resolve_chunk(2048, 512, 10, &clamped) == 2048 && !clamped, "resolve_chunk: valid override");
    check(nemochonk_resolve_chunk(8192, 512, 10, &clamped) == 6553 && clamped,
          "resolve_chunk: clamps 8192 x 10 to 6553");
    check(nemochonk_resolve_chunk(8192, 512, 8, &clamped) == 8191 && clamped,
          "resolve_chunk: clamps 8192 x 8 to 8191");
    check(nemochonk_resolve_chunk(4096, 512, 0, &clamped) == 4096 && !clamped,
          "resolve_chunk: guards top_k=0");
    bool threw = false;
    try { (void)nemochonk_resolve_chunk(16, 512, 10); } catch (const std::invalid_argument &) { threw = true; }
    check(threw, "resolve_chunk: rejects < 32");
    threw = false;
    try { (void)nemochonk_resolve_chunk(9000, 512, 10); } catch (const std::invalid_argument &) { threw = true; }
    check(threw, "resolve_chunk: rejects > 8192");

    check(nemochonk_resolve_super_max(0, 32768) == 32768, "resolve_super_max: 0 uses default");
    check(nemochonk_resolve_super_max(4096, 32768) == 4096, "resolve_super_max: valid override");
    check(nemochonk_resolve_super_max(64, 32768) == 64, "resolve_super_max: min boundary");
    check(nemochonk_resolve_super_max(131072, 32768) == 131072, "resolve_super_max: max boundary");
    threw = false;
    try { (void)nemochonk_resolve_super_max(32, 32768); } catch (const std::invalid_argument &) { threw = true; }
    check(threw, "resolve_super_max: rejects < 64");
    threw = false;
    try { (void)nemochonk_resolve_super_max(200000, 32768); } catch (const std::invalid_argument &) { threw = true; }
    check(threw, "resolve_super_max: rejects > 131072");

    EngineOptions o;
    check(parse_pair("--nemochonk-chunk", "2048", o) && o.nemo_chunk == 2048, "cli: parses --nemochonk-chunk");
    check(parse_pair("--nemochonk-super-max", "4096", o) && o.nemo_super_max == 4096,
          "cli: parses --nemochonk-super-max");
}

}  // namespace

int main() {
    test_chunk_and_super_max_rules();
    if (fails) {
        std::fprintf(stderr, "nemochonk_prefill_rules: %d FAILED\n", fails);
        return 1;
    }
    std::printf("nemochonk_prefill_rules: ok\n");
    return 0;
}
