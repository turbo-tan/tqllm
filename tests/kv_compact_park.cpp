// --kv-compact on a real model (TQLLM_TEST_MODEL: a dense Qwen3.5 / 3.8 GGUF, about 20 GB of free card memory; else skipped).
// 1. Conversation A is parked, B is compacted, A comes back: A must not read B's stand-ins. Its answer must be the one it
//    gives when B was never compacted.
// 2. Where compaction never runs (EngineOptions::kv_compact_idle off, as with --peer), it takes no card memory.
#include "tqllm/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using Ids = std::vector<uint32_t>;

namespace {
int failures = 0;
void expect(bool ok, const std::string & what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    failures += !ok;
}
Ids random_ids(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    Ids p(n);
    for (auto & t : p) t = 1000 + rng() % 50000;
    return p;
}
tqllm::EngineOptions options(int ratio, bool between_requests) {
    tqllm::EngineOptions o;
    o.kv = "tq3";
    o.kv_compact = ratio;
    o.kv_compact_idle = between_requests;
    return o;
}
int compact(tqllm::Model & m) {
    int n = 0;
    for (; m.idle_pending(); ++n) m.drain_idle();
    return n;
}
struct Back { std::vector<float> logits; Ids text; uint32_t reused = 0; bool compacts_again = false; };
// A, then B (compacted or not), then A with 200 more tokens
Back come_back(const std::string & path, bool compact_b) {
    tqllm::Model m(path, path, 40960, 1, options(4, true));
    m.set_ignore_eos(true);
    const Ids a = random_ids(27000, 1), b = random_ids(27000, 2);
    m.generate_spec(a, 4, 0);
    compact(m);
    m.generate_spec(b, 4, 0);
    const int blocks = compact_b ? compact(m) : 0;
    expect(!compact_b || blocks > 0, "B was compacted: " + std::to_string(blocks) + " block(s)");
    Ids more = a;
    const Ids tail = random_ids(200, 3);
    more.insert(more.end(), tail.begin(), tail.end());
    Back r;
    r.reused = m.prefix_reuse(0, more);
    m.spec_begin(more, 24, 0);
    m.first_logits(r.logits);
    while (m.spec_advance()) {}
    r.text = m.spec_finish(nullptr);
    r.compacts_again = m.idle_pending();
    return r;
}
double free_after_load(const std::string & path, int ratio, bool between_requests, bool * prompt_cache) {
    tqllm::Model m(path, path, 40960, 1, options(ratio, between_requests));
    size_t left = 0, total = 0;
    cudaMemGetInfo(&left, &total);
    Ids p = random_ids(3000, 4);
    m.generate_spec(p, 2, 0);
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
    const Back want = come_back(path, false), got = come_back(path, true);
    expect(want.reused > 24576 && got.reused == want.reused, "A comes back from the park: " + std::to_string(got.reused) + " tokens");
    float diff = 0.f;
    for (size_t i = 0; i < want.logits.size() && i < got.logits.size(); ++i) diff = std::max(diff, std::fabs(want.logits[i] - got.logits[i]));
    expect(!want.logits.empty() && got.logits.size() == want.logits.size() && diff == 0.f,
           "A's next logits do not depend on B's stand-ins: largest difference " + std::to_string(diff));
    expect(got.text == want.text, "nor does its answer");
    expect(got.compacts_again, "A can be compacted again");

    bool cache_off = false, cache_on = false, cache_without = false;
    const double without = free_after_load(path, 0, true, &cache_without), on = free_after_load(path, 4, true, &cache_on),
                 never = free_after_load(path, 4, false, &cache_off);
    std::printf("free card memory after the load: %.0f MiB without --kv-compact, %.0f with it, %.0f where it never runs\n", without, on, never);
    expect(without - on > 64, "compaction takes memory where it runs");
    expect(without - never < 16, "and none where it never runs");
    expect(cache_on && cache_off, "the prompt cache stays on by default in both");
    std::printf("kv_compact_park: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
