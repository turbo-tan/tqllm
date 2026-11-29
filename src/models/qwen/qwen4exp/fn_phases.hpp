#pragma once
// TQLLM_DEBUG=phases: per decode step, CUDA events on the compute stream at named marks (drafts, hops, layers, head, accept,
// MTP catch-up); at the end of a request every phase's stream time and host time per step (one line per rank). The events
// are read one step late, so the marks add no syncs.
#include "debug.hpp"
#include <chrono>
#include <cstdio>
#include <cuda_runtime.h>
#include <string>
#include <vector>
namespace tqllm::flashnext {
class Phases {
    struct Mark { const char * name; cudaEvent_t ev; std::chrono::steady_clock::time_point t; };
    std::vector<Mark> cur_; std::vector<cudaEvent_t> pool_;
    std::vector<std::string> names_; std::vector<double> gpu_, host_; long steps_ = 0;
    cudaEvent_t take() { if (pool_.empty()) { cudaEvent_t e; cudaEventCreate(&e); return e; } auto e = pool_.back(); pool_.pop_back(); return e; }
    void fold() {  // the previous step's marks (its events have completed by the time the next step starts reading them)
        if (cur_.size() < 2) { for (auto & m : cur_) pool_.push_back(m.ev); cur_.clear(); return; }
        cudaEventSynchronize(cur_.back().ev);
        for (size_t i = 1; i < cur_.size(); ++i) {
            const std::string key = std::string(cur_[i - 1].name) + ">" + cur_[i].name; size_t k = 0;
            while (k < names_.size() && names_[k] != key) ++k;
            if (k == names_.size()) { names_.push_back(key); gpu_.push_back(0); host_.push_back(0); }
            float ms = 0; cudaEventElapsedTime(&ms, cur_[i - 1].ev, cur_[i].ev); gpu_[k] += ms;
            host_[k] += std::chrono::duration<double, std::milli>(cur_[i].t - cur_[i - 1].t).count();
        }
        for (auto & m : cur_) pool_.push_back(m.ev); cur_.clear(); ++steps_;
    }
public:
    static Phases & get() { static Phases p; return p; }
    static bool on() { static const bool o = tqllm::debug_on("phases"); return o; }
    void step() { if (!on()) return; if (!cur_.empty()) mark("next"); fold(); }  // "next": the time between two steps (the server loop, the lockstep call)
    void mark(const char * name) { if (!on()) return; Mark m{name, take(), std::chrono::steady_clock::now()}; cudaEventRecord(m.ev, nullptr); cur_.push_back(m); }
    void report(int rank) {
        if (!on()) return; fold(); if (!steps_) return;
        std::string line = "PHASES rank " + std::to_string(rank) + " steps " + std::to_string(steps_) + " | stream / host ms per step:";
        double tg = 0, th = 0; char b[160];
        for (size_t k = 0; k < names_.size(); ++k) { std::snprintf(b, sizeof b, " %s %.2f/%.2f", names_[k].c_str(), gpu_[k] / steps_, host_[k] / steps_); line += b; tg += gpu_[k]; th += host_[k]; }
        std::snprintf(b, sizeof b, " | total %.2f/%.2f", tg / steps_, th / steps_); line += b;
        std::fprintf(stderr, "%s\n", line.c_str());
        names_.clear(); gpu_.clear(); host_.clear(); steps_ = 0;
    }
};
}  // namespace tqllm::flashnext
