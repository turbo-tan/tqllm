// One slot with old K/V in host memory (--kv-host, staged) and two conversations that take turns: the answer must be the
// one of a server that keeps no conversation outside the slot (--prompt-park 0). Staged K/V has no flat copy on the card, so
// a kept conversation copied the shared staging buffers and was written back into unmapped memory.
// Real model: TQLLM_TEST_MODEL, a dense Qwen3.5 / 3.8 GGUF; else skipped.
#include "tqllm/model.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {
std::vector<uint32_t> talk(size_t n, uint64_t seed) {
    std::vector<uint32_t> p(n);
    for (size_t i = 0; i < n; ++i) p[i] = 1000 + uint32_t((i * 7919 + seed) % 50000);
    return p;
}
std::vector<uint32_t> answer(tqllm::Model & m, const std::vector<uint32_t> & p) {
    m.spec_begin(p, 24, 0);
    while (m.spec_advance()) {}
    return m.spec_finish(nullptr);
}
// the second turn of the first conversation, after another one had the slot
std::vector<uint32_t> second_turn(const std::string & path, int park) {
    tqllm::EngineOptions o;
    o.kv = "tq3";
    o.kv_host = 6144;  // of 8192: a window of 2048 positions on the card
    o.ubatch = 1024;
    o.prompt_park = park;
    tqllm::Model m(path, path, 8192, 1, o);
    std::vector<uint32_t> a = talk(7000, 0);
    answer(m, a);
    answer(m, talk(6900, 12345));
    a.insert(a.end(), 200, 1234);
    return answer(m, a);
}
}  // namespace

int main() {
    const char * path = std::getenv("TQLLM_TEST_MODEL");
    if (!path) { std::printf("skipped: TQLLM_TEST_MODEL is not set\n"); return 77; }
    const auto want = second_turn(path, 0), got = second_turn(path, -1);
    const bool ok = !want.empty() && want == got;
    std::printf("kv_host_two_talks: %zu tokens without kept conversations, %zu by default: %s\n", want.size(), got.size(),
                ok ? "the same, ok" : "FAILED, not the same");
    return ok ? 0 : 1;
}
