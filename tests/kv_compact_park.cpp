// --kv-compact on a real model (TQLLM_TEST_MODEL: a dense Qwen3.5 / 3.8 GGUF, about 20 GB of free card memory; else skipped).
// Conversation A is parked, B is compacted, A comes back: A must not read B's stand-ins. Its answer must be the one it gives
// when B was never compacted.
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
// compaction between requests: its own pair of functions, or part of the idle work
template <class M> auto pending(const M & m, int) -> decltype(m.kv_idle_pending()) { return m.kv_idle_pending(); }
template <class M> bool pending(const M & m, long) { return m.idle_pending(); }
template <class M> auto step(M & m, int) -> decltype((void) m.kv_idle_step()) { m.kv_idle_step(); }
template <class M> void step(M & m, long) { m.drain_idle(); }
int compact(tqllm::Model & m) {
    int n = 0;
    for (; pending(m, 0); ++n) step(m, 0);
    return n;
}
Ids answer(tqllm::Model & m, const Ids & prompt, uint32_t count, std::vector<float> * first = nullptr) {  // as the server does
    m.spec_begin(prompt, count, 0);
    if (first) m.first_logits(*first);
    while (m.spec_advance()) {}
    return m.spec_finish(nullptr);
}
struct Back { std::vector<float> logits; Ids text; uint32_t reused = 0; bool compacts_again = false; };
// A, then B (compacted or not), then A with 200 more tokens
Back come_back(const std::string & path, bool compact_b) {
    tqllm::EngineOptions o;
    o.kv = "tq3";
    o.kv_compact = 4;
    tqllm::Model m(path, path, 40960, 1, o);
    m.set_ignore_eos(true);
    m.set_full_logits(true);
    const Ids a = random_ids(27000, 1), b = random_ids(27000, 2);
    answer(m, a, 4);
    compact(m);
    answer(m, b, 4);
    const int blocks = compact_b ? compact(m) : 0;
    expect(!compact_b || blocks > 0, "B was compacted: " + std::to_string(blocks) + " block(s)");
    Ids more = a;
    const Ids tail = random_ids(200, 3);
    more.insert(more.end(), tail.begin(), tail.end());
    Back r;
    r.reused = m.prefix_reuse(0, more);
    r.text = answer(m, more, 24, &r.logits);
    r.compacts_again = pending(m, 0);
    return r;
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
    expect(want.reused >= 24576 && got.reused == want.reused, "A comes back from the park: " + std::to_string(got.reused) + " tokens");
    float diff = 0.f;
    for (size_t i = 0; i < want.logits.size() && i < got.logits.size(); ++i) diff = std::max(diff, std::fabs(want.logits[i] - got.logits[i]));
    expect(!want.logits.empty() && got.logits.size() == want.logits.size() && diff == 0.f,
           "A's next logits do not depend on B's stand-ins: largest difference " + std::to_string(diff));
    expect(got.text == want.text, "nor does its answer");
    expect(got.compacts_again, "A can be compacted again");
    std::printf("kv_compact_park: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
