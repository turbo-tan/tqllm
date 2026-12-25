// Runs `work` while short host callbacks keep `stream` busy, so what `work` queues there runs well after the host has moved on.
// A host buffer that is refilled before its copy has run then shows up every time instead of once in many runs.
#pragma once

#include "cuda_runtime.h"

#include <atomic>
#include <chrono>
#include <thread>

// True when the stream was stalled at least once and no callback failed to launch.
template <class Work>
bool with_stalled_stream(cudaStream_t stream, Work && work) {
    std::atomic<bool> stop{false}, failed{false};
    std::atomic<int> done{0};
    std::thread stall([&] {
        while (!stop) {
            const int before = done;
            const auto status = cudaLaunchHostFunc(stream, [](void * count) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                ++*static_cast<std::atomic<int> *>(count);
            }, &done);
            if (status != cudaSuccess) { failed = true; return; }
            while (done == before) std::this_thread::yield();
        }
    });
    struct Join {  // also when `work` throws
        std::atomic<bool> & stop; std::thread & thread;
        ~Join() { stop = true; if (thread.joinable()) thread.join(); }
    };
    {
        Join join{stop, stall};
        while (done == 0 && !failed) std::this_thread::yield();
        work();
    }
    return !failed && done > 0;
}
