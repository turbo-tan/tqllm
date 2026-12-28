// host_tier_prompt_read: a piece of the host tier that a prompt pass has read is free to go once its copies are done.
#include "tq3_expert_cache.hpp"
#include "host_expert_tier.hpp"
#include "expert_run_copy.hpp"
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

// A prompt pass uploads neighbours with one call per part: the card gets the bytes of single copies, for any choice of experts
static void run_neighbours() {
    const size_t piece[6] = {4096, 256, 8192, 0, 12288, 512}; const int experts = 24, each = 8;
    size_t block = 0, off[6], all = 0; for (int i = 0; i < 6; ++i) { block += piece[i]; off[i] = all; all += piece[i] * size_t(experts); }
    const auto byte = [](int e, size_t at) { return char((size_t(e) * 131 + at * 7 + at / 251) & 255); };
    char * mem[3] = {}, * dev = nullptr; for (auto & m : mem) check(cudaMallocHost(reinterpret_cast<void **>(&m), each * block));
    check(cudaMalloc(reinterpret_cast<void **>(&dev), all)); cudaStream_t copies; check(cudaStreamCreateWithFlags(&copies, cudaStreamNonBlocking));
    {
        HostExpertTier tier(1, experts, std::vector<size_t>{block}, mem[0], each * block,
                            [&](int, int e, char * dst) { for (size_t k = 0; k < block; ++k) dst[k] = byte(e, k); }, 2, each * block, 2);
        tier.attach(0, mem[1]); tier.attach(1, mem[2]); require(warm_tier(tier, {1}, experts) == experts, "neighbours: every expert is in the tier");
        std::vector<int> every, some; for (int e = 0; e < experts; ++e) { every.push_back(e); if (e % 5) some.push_back(e); }
        for (const auto & plan : {every, some}) {
            check(cudaMemsetAsync(dev, 0, all, copies)); size_t calls = 0;
            for (size_t r = 0, n = 0; r < plan.size(); r += n, ++calls) {
                n = tier.held_run(0, plan, r, plan.size()); require(n > 0, "neighbours: held");
                check(upload_expert_run(tier.find(0, plan[r]), n, tier.block_bytes(0), piece, dev, off, r, copies));
            }
            check(cudaStreamSynchronize(copies)); std::vector<char> got(all); check(cudaMemcpy(got.data(), dev, all, cudaMemcpyDeviceToHost));
            for (size_t r = 0; r < plan.size(); ++r) for (size_t i = 0, from = 0; i < 6; from += piece[i++])
                for (size_t k = 0; k < piece[i]; ++k) require(got[off[i] + r * piece[i] + k] == byte(plan[r], from + k), "neighbours: the expert's own bytes");
            require(plan.size() != every.size() || calls == 3, "neighbours: one upload per piece of the tier");
        }
    }
    check(cudaStreamDestroy(copies)); check(cudaFree(dev)); for (auto & m : mem) check(cudaFreeHost(m));
}

int main() {
    try { run_prompt_read(); run_neighbours(); }
    catch (const std::exception & e) { std::fprintf(stderr, "host_tier_prompt_read: FAIL %s\n", e.what()); return 1; }
    std::printf("host_tier_prompt_read: ok\n");
    return 0;
}
