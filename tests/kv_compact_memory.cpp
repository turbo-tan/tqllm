// --kv-compact where it never runs (EngineOptions::kv_compact_idle off, as with --peer) takes no card memory, and the prompt
// cache stays on by default there. Real model: TQLLM_TEST_MODEL, a dense Qwen3.5 / 3.8 GGUF; else skipped.
#include "tqllm/model.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {
int failures = 0;
void expect(bool ok, const char * what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    failures += !ok;
}
double free_after_load(const std::string & path, int ratio, bool between_requests, bool * prompt_cache) {
    tqllm::EngineOptions o;
    o.kv = "tq3";
    o.kv_compact = ratio;
    o.kv_compact_idle = between_requests;
    o.ubatch = 2048;  // the default is 8192 with much free memory (DGX Spark): the prompt below would fit one chunk and keep no state
    tqllm::Model m(path, path, 40960, 1, o);
    size_t left = 0, total = 0;
    cudaMemGetInfo(&left, &total);
    std::vector<uint32_t> p(6000);  // longer than one prefill chunk, so a state is kept
    for (size_t i = 0; i < p.size(); ++i) p[i] = 1000 + uint32_t(i * 7919 % 50000);
    m.spec_begin(p, 2, 0);
    while (m.spec_advance()) {}
    m.spec_finish(nullptr);
    p.insert(p.end(), 50, 1234);
    *prompt_cache = m.prefix_reuse(0, p) > 0;
    return double(left) / 1048576.0;
}
}  // namespace

int main() {
    const char * path = std::getenv("TQLLM_TEST_MODEL");
    if (!path) { std::printf("skipped: TQLLM_TEST_MODEL is not set\n"); return 77; }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess || major < 8) {
        std::printf("skipped: compaction needs compute capability 8.0\n");
        return 77;
    }
    bool c0 = false, c_on = false, c_never = false;
    free_after_load(path, 0, true, &c0);  // not counted: the first load of a process keeps 150 to 225 MiB for good (DGX Spark)
    // up to three rounds: memory that is really taken shows again, a change by another program does not
    bool cache_ok = true;
    double without = 0, on = 0, never = 0;
    for (int round = 0; round < 3; ++round) {
        without = free_after_load(path, 0, true, &c0);
        on = free_after_load(path, 4, true, &c_on);
        never = free_after_load(path, 4, false, &c_never);
        std::printf("free card memory after the load: %.0f MiB without --kv-compact, %.0f with it, %.0f where it never runs\n", without, on, never);
        cache_ok = cache_ok && c0 && c_on && c_never;
        if (without - on > 256 && without - never < 64) break;
    }
    expect(without - on > 256, "compaction takes memory where it runs");
    expect(without - never < 64, "and none where it never runs");
    expect(cache_ok, "the prompt cache is on by default in all three");
    std::printf("kv_compact_memory: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
