#pragma once
// Debug probes for the Qwen4 MLX decode path. All are off unless their TQLLM_DEBUG key is set; none is valid in a
// scored benchmark run.
//   gputime: GPU timeline covered by the default-stream command buffers of each decode step. Run with
//            MLX_MAX_OPS_PER_BUFFER and MLX_MAX_MB_PER_BUFFER large so one async_eval is one buffer. Each buffer is
//            counted once (deduplicated by pointer); intervals are merged, so `covered` never double-counts overlap.
//            Buffers MLX rotates inside one eval carry no handler and are missed, so treat `covered` as a lower
//            bound on timeline coverage, not as arithmetic utilisation.
//   opcount: unique graph primitives reachable from one decode step, by primitive name (graph nodes, not dispatches).
#include <mlx/mlx.h>
#include <mlx/primitives.h>
#include <mlx/backend/metal/device.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tqllm::mlx_backend {

class Qwen4GpuProbe {
public:
    // Attach a completion handler to the open default-stream command buffer, once per buffer per step.
    void attach() {
        namespace mx = mlx::core;
        auto* cb = mx::metal::get_command_encoder(mx::default_stream(mx::Device::gpu)).get_command_buffer();
        if (!cb || cb->status() != MTL::CommandBufferStatusNotEnqueued) return;
        std::lock_guard<std::mutex> g(m_);
        if (!attached_.insert(cb).second) return;
        const unsigned long step = step_;
        cb->addCompletedHandler([this, step](MTL::CommandBuffer* b) {
            std::lock_guard<std::mutex> g2(m_);
            iv_.push_back({step, b->GPUStartTime(), b->GPUEndTime()});
        });
    }
    // Report the previous step's buffers (their handlers have run by the time the next step reports) and advance.
    void report(int n) {
        std::lock_guard<std::mutex> g(m_);
        const unsigned long done = step_ > 0 ? step_ - 1 : 0;
        std::vector<std::pair<double, double>> s;
        std::vector<Rec> keep;
        for (const auto& r : iv_) {
            if (r.step == done) s.emplace_back(r.a, r.b);
            else if (r.step > done) keep.push_back(r);
        }
        iv_ = std::move(keep);
        attached_.clear();
        ++step_;
        if (s.empty()) return;
        std::sort(s.begin(), s.end());
        double covered = 0, end = s[0].first;
        for (auto [a, b] : s) { covered += std::max(0.0, b - std::max(a, end)); end = std::max(end, b); }
        std::fprintf(stderr, "QWEN4_GPU step=%lu n=%d bufs=%zu covered=%.3f span=%.3f\n", done, n, s.size(),
                     covered * 1e3, (end - s[0].first) * 1e3);
    }

private:
    struct Rec { unsigned long step; double a, b; };
    std::mutex m_;
    std::vector<Rec> iv_;
    std::unordered_set<const void*> attached_;
    unsigned long step_ = 0;
};

// Which decode path ran for forward() calls of at most 16 rows: the raw Q4MetalDecode runner or the MLX graph.
struct Qwen4PathCounts { std::atomic<long> raw{0}, mlx{0}; };
inline Qwen4PathCounts& qwen4_path_counts() {
    static Qwen4PathCounts c;
    return c;
}

inline Qwen4GpuProbe& qwen4_gpu_probe() {
    static Qwen4GpuProbe p;
    return p;
}

// Print unique graph primitives reachable from `roots`, by name, plus which consumers read a Contiguous node.
inline void qwen4_count_ops(std::vector<mlx::core::array> roots) {
    std::map<std::string, int> by;
    std::unordered_set<const void*> seen;
    int total = 0;
    while (!roots.empty()) {
        auto a = roots.back();
        roots.pop_back();
        if (!a.has_primitive() || !seen.insert(&a.primitive()).second) continue;
        ++total;
        ++by[a.primitive().name()];
        for (const auto& in : a.inputs()) {
            if (in.has_primitive() && std::string(in.primitive().name()) == "Contiguous")
                ++by[std::string("C<-") + a.primitive().name() + (in.inputs()[0].has_primitive() ? "" : "(leaf)")];
            roots.push_back(in);
        }
    }
    std::fprintf(stderr, "QWEN4_OPS total=%d", total);
    for (const auto& [k, v] : by) std::fprintf(stderr, " %s=%d", k.c_str(), v);
    std::fprintf(stderr, "\n");
}

}  // namespace tqllm::mlx_backend
