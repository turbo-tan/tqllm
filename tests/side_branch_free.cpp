// #190: a pool buffer freed while a side branch is open must not be handed to the next allocation on the calling stream
// before the branch's work on it is done. Here the branch is held back by a host function, then writes float bytes into
// its scratch; the calling stream meanwhile takes a new buffer of the same size and fills it with -1 (a dedup map). Before
// the fix the pool handed back the same memory and the map read 0x3f3f3f3f after the join.
#include "models/qwen/qwen4exp/fn_runtime.hpp"
#include <atomic>
#include <cstdio>
#include <thread>

using namespace tqllm;
static std::atomic<bool> go{false};
static void CUDART_CB hold(void *) { while (!go.load()) std::this_thread::yield(); }

int main() {
    int failures = 0;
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
