// #190: a pool buffer freed while a side branch is open must not be handed to the next allocation on the calling stream
// before the branch's work on it is done. Here the branch is held back by a host function, then writes float bytes into
// its scratch; the calling stream meanwhile takes a new buffer of the same size and fills it with -1 (a dedup map). Before
// the fix the pool handed back the same memory and the map read 0x3f3f3f3f after the join.
#include "models/qwen/qwen4exp/fn_runtime.hpp"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

using namespace tqllm;
static std::atomic<bool> go{false};
static void CUDART_CB hold(void *) { while (!go.load()) std::this_thread::yield(); }

static void CUDART_CB late(void *) { std::this_thread::sleep_for(std::chrono::milliseconds(50)); }

// The other direction (#566): memory the calling stream takes from the pool while the branch is open. Here it was freed on a third stream
// that still writes to it, and the calling stream waits for that; the branch writes at once and has to wait too.
static int alloc_behind_fork() {
    constexpr size_t n = 3 << 18; int failures = 0;
    SideBranch & b = SideBranch::get();
    cudaStream_t other; cudaEvent_t freed; ck(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking)); ck(cudaEventCreateWithFlags(&freed, cudaEventDisableTiming));
    int same = 0;
    for (int round = 0; round < 4; ++round) {
        ck(cudaDeviceSynchronize()); (void) tqllm::trim_device_pool();
        const cudaStream_t st = b.fork();
        void * old = nullptr; ck(cudaMallocAsync(&old, n * sizeof(int), other));
        ck(cudaLaunchHostFunc(other, late, nullptr)); ck(cudaMemsetAsync(old, 0x11, n * sizeof(int), other)); ck(cudaFreeAsync(old, other));
        ck(cudaEventRecord(freed, other)); ck(cudaStreamWaitEvent(cudaStreamPerThread, freed, 0));
        Device<int> d(n); same += d.p == old;
        ck(cudaMemsetAsync(d.p, 0x3f, n * sizeof(int), st));
        b.join(); ck(cudaDeviceSynchronize());
        std::vector<int> h(n); ck(cudaMemcpy(h.data(), d.p, n * sizeof(int), cudaMemcpyDeviceToHost));
        size_t bad = 0; for (int v : h) bad += v != 0x3f3f3f3f;
        if (bad) { std::printf("FAIL alloc behind fork, round %d: %zu of %zu values of the branch lost\n", round, bad, n); ++failures; }
    }
    if (!same) { std::printf("FAIL alloc behind fork: the pool never gave the same memory again, nothing tested\n"); ++failures; }
    std::printf("alloc behind fork: %d of 4 rounds on memory still written elsewhere\n", same);
    ck(cudaEventDestroy(freed)); ck(cudaStreamDestroy(other));
    return failures;
}

int main() {
    int failures = alloc_behind_fork();
    for (int round = 0; round < 4; ++round) {
        go = false;
        constexpr size_t n = 1 << 16;
        SideBranch & b = SideBranch::get();
        const cudaStream_t st = b.fork();
        void * side_at = nullptr;
        {   // the branch's scratch (arena full -> pool), freed when its host-side scope ends, as in shared_expert
            Device<float> tmp(n); side_at = tmp.p;
            ck(cudaLaunchHostFunc(st, hold, nullptr));
            ck(cudaMemsetAsync(tmp.p, 0x3f, n * sizeof(float), st));
        }
        Device<int> map(n);
        ck(cudaMemsetAsync(map.p, 0xff, n * sizeof(int), cudaStreamPerThread));
        go = true;
        b.join();
        ck(cudaStreamSynchronize(cudaStreamPerThread));
        std::vector<int> h(n); ck(cudaMemcpy(h.data(), map.p, n * sizeof(int), cudaMemcpyDeviceToHost));
        size_t bad = 0; for (int v : h) bad += v != -1;
        if (bad) { std::printf("FAIL round %d: %zu of %zu map entries overwritten by the branch (same address: %s)\n", round, bad, n,
                               side_at == static_cast<void *>(map.p) ? "yes" : "no"); ++failures; }
    }
    std::printf("side branch free: %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
