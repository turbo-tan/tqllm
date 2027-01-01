// One slot with old K/V in host memory (--kv-host, staged) and two conversations that take turns: the answer must be the
// one of a server that keeps no conversation outside the slot (--prompt-park 0). Staged K/V has no flat copy on the card, so
// a kept conversation copied the shared staging buffers and was written back into unmapped memory.
// Real model: TQLLM_TEST_MODEL, a dense Qwen3.5 / 3.8 GGUF; else skipped. Also skipped where the card has no memory of its own.
#include "../src/kv/conversation_state.hpp"
#include "tqllm/model.hpp"

#include <cuda_runtime.h>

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
constexpr uint32_t kContext = 32768;
constexpr long kHost = 30720;  // a window of 2048 positions stays on the card
double free_mib(const std::string & path, long kv_host) {
    tqllm::EngineOptions o;
    o.kv = "tq3";
    o.kv_host = kv_host;
    tqllm::Model m(path, path, kContext, 1, o);
    size_t left = 0, total = 0;
    cudaMemGetInfo(&left, &total);
    return double(left) / 1048576.0;
}
// the second turn of the first conversation, after another one had the slot
std::vector<uint32_t> second_turn(const std::string & path, int park) {
    tqllm::EngineOptions o;
    o.kv = "tq3";
    o.kv_host = kHost;
    o.ubatch = 1024;
    o.prompt_park = park;
    tqllm::Model m(path, path, kContext, 1, o);
    std::vector<uint32_t> a = talk(24000, 0);
    answer(m, a);
    answer(m, talk(23000, 12345));
    a.insert(a.end(), 200, 1234);
    return answer(m, a);
}
// the second turn of a conversation that kept the slot: it must take most of the prompt from the slot, answer like a cold
// read, and the staged state must stay inside the engine (export and import are refused)
bool follow_up_in_the_slot(const std::string & path, const std::vector<uint32_t> & cold) {
    tqllm::EngineOptions o;
    o.kv = "tq3";
    o.kv_host = kHost;
    o.ubatch = 1024;
    tqllm::Model m(path, path, kContext, 1, o);
    std::vector<uint32_t> a = talk(24000, 0);
    answer(m, a);
    const bool refused = !m.export_state(0) && !m.export_state_for(a, "") && !m.import_state(0, tqllm::StateBlob{}).empty();
    a.insert(a.end(), 200, 1234);
    const uint32_t kept = m.prefix_reuse(0, a);
    const auto got = answer(m, a);
    std::printf("same conversation: %u of %zu tokens kept, answer %s, cache reported %s, export and import %s\n", kept, a.size(),
                got == cold ? "the same" : "NOT the same", m.prompt_cache_enabled() ? "on" : "OFF", refused ? "refused" : "NOT refused");
    return kept > 20000 && got == cold && m.prompt_cache_enabled() && refused;
}
}  // namespace

int main() {
    const char * path = std::getenv("TQLLM_TEST_MODEL");
    if (!path) { std::printf("skipped: TQLLM_TEST_MODEL is not set\n"); return 77; }
    int integrated = 0;
    cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, 0);
    if (integrated) { std::printf("skipped: the card's memory is the host's memory\n"); return 77; }
    const double whole = free_mib(path, 0), split = free_mib(path, kHost);
    std::printf("free card memory: %.0f MiB with all K/V on the card, %.0f with the old K/V in host memory\n", whole, split);
    if (split - whole < 256) { std::printf("kv_host_two_talks: FAILED, no K/V in host memory, so nothing is tested\n"); return 1; }
    const auto want = second_turn(path, 0), got = second_turn(path, -1);
    const bool ok = !want.empty() && want == got;
    std::printf("kv_host_two_talks: %zu tokens without kept conversations, %zu by default: %s\n", want.size(), got.size(),
                ok ? "the same, ok" : "FAILED, not the same");
    const bool in_slot = follow_up_in_the_slot(path, want);
    return ok && in_slot ? 0 : 1;
}
