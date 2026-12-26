// host_tier_prompt_read: a piece of the host tier that a prompt pass has read is free to go once its copies are done.
#include "tq3_expert_cache.hpp"
#include "host_expert_tier.hpp"
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tqllm;

static void check(cudaError_t rc) { if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc)); }
static void require(bool ok, const std::string & why) { if (!ok) throw std::runtime_error(why); }

// A prompt pass reads experts from the tier itself (tier_before, find, copies, tier_after). Once those copies are done, a piece of
// the tier it read must be free to go: the system may refuse pinned memory to the next buffer of the same prompt.
static void run_prompt_read() {
    const size_t block = size_t(1) << 20;
    char * mem = nullptr, * piece = nullptr, * dev = nullptr;
    check(cudaMallocHost(reinterpret_cast<void **>(&mem), 4 * block)); check(cudaMallocHost(reinterpret_cast<void **>(&piece), 4 * block));
    check(cudaMalloc(reinterpret_cast<void **>(&dev), block));
    {
        HostExpertTier tier(1, 8, std::vector<size_t>{block}, mem, 4 * block, [&](int, int e, char * dst) { std::memset(dst, e, block); }, 2, 4 * block, 1);
        tier.attach(0, piece); tier.ensure(0, {0, 1, 2, 3, 4, 5, 6, 7}, [] {}); tier.unpin_all(); (void) tier.mark();
        MixedExpertCache cache(1, 8, 2048, 768, 2, size_t(64) << 20,
                               [](int, int) -> std::array<ExpertPayload, 3> { throw std::logic_error("no expert is loaded here"); }, nullptr);
        cudaStream_t ms, copies; check(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking)); check(cudaStreamCreateWithFlags(&copies, cudaStreamNonBlocking));
        cudaEvent_t done; check(cudaEventCreate(&done));
        cache.set_host_tier(&tier); cache.set_miss_stream(ms);
        require(tier.chunk_idle(0), "prompt read: the piece is free before it");
        cache.tier_before(copies);
        for (int e = 0; e < 8; ++e) { const char * p = tier.find(0, e); require(p != nullptr, "prompt read: the expert is in the tier"); check(cudaMemcpyAsync(dev, p, block, cudaMemcpyHostToDevice, copies)); }
        require(!tier.chunk_idle(0), "prompt read: the piece stays while its copies are issued");
        check(cudaEventRecord(done, copies)); cache.tier_after(done); check(cudaDeviceSynchronize());
        require(tier.chunk_idle(0), "prompt read: the piece is free to go once the copies are done");
        cache.set_miss_stream(nullptr); check(cudaEventDestroy(done)); check(cudaStreamDestroy(copies)); check(cudaStreamDestroy(ms));
    }
    check(cudaFree(dev)); check(cudaFreeHost(piece)); check(cudaFreeHost(mem));
}

int main() {
    try { run_prompt_read(); }
    catch (const std::exception & e) { std::fprintf(stderr, "host_tier_prompt_read: FAIL %s\n", e.what()); return 1; }
    std::printf("host_tier_prompt_read: ok\n");
    return 0;
}
