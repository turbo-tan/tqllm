// The first long prompt of a fresh engine fits what its plan counted: read past the scratch arena, layers take pool memory the
// plan does not know, and a 16 GB card stopped with "out of memory" at 1,861 tokens (Qwen4-35B TQX_M). A plan that lends
// banks to its last byte (a small card) leaves nothing for that; a larger card keeps 384 MB spare. Model test:
// TQLLM_TEST_QWEN4EXP (a Qwen4 GGUF), skipped without it. One prompt length per process (argument, default 1861): a second
// prompt finds other memory, and a second engine less host RAM.
#include "tqllm/model.hpp"
#include "tqllm/options.hpp"
#include "fn_runtime.hpp"
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <vector>

int main(int argc, char ** argv) {
    const char * model = std::getenv("TQLLM_TEST_QWEN4EXP");
    if (!model) { std::puts("qwen4exp_first_prompt: skipped (set TQLLM_TEST_QWEN4EXP)"); return 77; }
    size_t total = 0, free_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total) != cudaSuccess) return 77;
    const size_t spare = total < (size_t(20) << 30) ? 0 : size_t(384) << 20;
    const int n = argc > 1 ? std::atoi(argv[1]) : 1861;
    size_t past = 0; bool ran = false;
    try {
        tqllm::EngineOptions o; o.native_mtp = true;
        tqllm::Model m(model, model, 65536, 1, o);
        std::vector<uint32_t> ids; for (int i = 0; i < n; ++i) ids.push_back(uint32_t(1000 + (i * 7919) % 60000));
        m.spec_begin(ids, 8, 5);
        while (m.spec_advance()) {}
        uint64_t st[5]{};
        ran = !m.spec_finish(st).empty();
        past = g_arena_overflow.last_prompt;
    } catch (const std::exception & e) { std::printf("  %d tokens: %s\n", n, e.what()); }
    const bool ok = ran && past <= spare;
    std::printf("%s first prompt of %d tokens: %zu MB of scratch past the arena, %zu MB spare\n", ok ? "ok  " : "FAIL", n, past >> 20, spare >> 20);
    return ok ? 0 : 1;
}
