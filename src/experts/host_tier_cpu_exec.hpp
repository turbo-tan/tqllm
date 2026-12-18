#pragma once
// Generic format-agnostic CPU-lane expert executor over HostExpertTier blocks (no CUDA headers).
// Executes cold routed experts directly from pinned HostExpertTier RAM in parallel with GPU VRAM hits,
// avoiding PCIe H2D traffic and VRAM eviction of hot residents.
// Supports GGML_X3 (EXL3 mul1 trellis via cpu_x3), GGUF/bank-packed K-quant/Q8_0/MXFP4/NVFP4 layouts
// (via cpu_kquant), and all bank-packed IQ/Q2_K/Q3_K/NVFP4G layouts (via cpu_iq), deduplicating shared
// experts across multi-token speculative verify batches.
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "cpu_iq.hpp"
#include "cpu_kquant.hpp"
#include "cpu_x3.hpp"

namespace tqllm {

enum class HostTierMoeAct : uint8_t {
    SwiGLU = 0,
    ClampedReluSqr = 1,  // 2-projection MoE (no gate; piece[0..1] == 0): (clamp_tanh(relu(up), relu_clamp))^2
};

struct HostTierCpuLayerDesc {
    uint32_t gate_type = 0;
    uint32_t up_type = 0;
    uint32_t down_type = 0;
    // Byte sizes of the 6 contiguous planes in a HostExpertTier block:
    // [0] gate_w, [1] gate_aux, [2] up_w, [3] up_aux, [4] down_w, [5] down_aux.
    size_t piece[6] = {};
    float swiglu_limit = 0.0f;
    HostTierMoeAct activation = HostTierMoeAct::SwiGLU;
    float relu_clamp = 0.0f;
};

struct HostTierCpuAssignment {
    int token = 0;                 // index in x_f32 [0..n_tokens-1]
    int out_row = 0;               // row index in out_bf16 [0..n_asg-1]
    int expert_id = -1;            // expert ID (used to deduplicate shared experts across tokens)
    const char * block = nullptr;  // pinned HostExpertTier block base pointer
};

// Dynamically measured per-expert CPU execution timing model for a layer weight class.
struct HostTierCpuTiming {
    double pass_ms = 0.0;  // per weight-pass latency (m=1..vec_width takes 1 pass)
    double tok_ms = 0.0;   // marginal compute cost per extra token sharing the same expert
    int vec_width = 4;     // tokens processed per weight pass (4 for AVX2 X3, 8 for K-quant matmul)
    bool valid() const noexcept { return pass_ms > 0.0 || tok_ms > 0.0; }
    double estimate_ms(int nt) const noexcept {
        const int k = nt > 1 ? nt : 1;
        const int w = vec_width > 1 ? vec_width : 1;
        const int passes = (k + w - 1) / w;
        return pass_ms * double(passes) + tok_ms * double(k);
    }
};

class HostTierCpuExec {
public:
    static constexpr int kMaxTokens = 64;   // max tokens sharing one distinct expert in a single run() call
    static constexpr int kMaxAssign = 512;  // max total assignments in a single run() call

    // Hardware-agnostic default worker count: physical core count (detects SMT on Linux), clamped to [1, 32].
    // Respects TQLLM_DEBUG=moe_cpu_threads:N (0 disables CPU-lane execution).
    static int default_threads();

    // True when all 3 projections of `desc` are supported by CPU kernels (cpu_x3, cpu_kquant, or cpu_iq).
    static bool supports_layer(const HostTierCpuLayerDesc & desc, int hidden, int ff);

    // Fast IEEE-754 FP16 (uint16_t) -> FP32 row conversion (uses F16C when available).
    static void f16_to_f32(const uint16_t * src, float * dst, size_t count);

    HostTierCpuExec(int hidden, int ff, int threads);
    ~HostTierCpuExec() noexcept;
    HostTierCpuExec(const HostTierCpuExec &) = delete;
    HostTierCpuExec & operator=(const HostTierCpuExec &) = delete;

    int hidden() const { return H_; }
    int ff() const { return F_; }
    int threads() const { return threads_; }

    // Execute `asgs[0..n_asg-1]` synchronously on the persistent worker pool (calling thread participates as worker 0).
    // Non-reentrant: concurrent run() calls on the same instance are not supported (shared mutable scratch buffers).
    // `x_f32` holds [n_tokens][hidden]; writes bf16 rows at `out_bf16[asgs[i].out_row * hidden .. +hidden]`.
    void run(const HostTierCpuLayerDesc & desc, const float * x_f32, int n_tokens,
             const HostTierCpuAssignment * asgs, int n_asg, uint16_t * out_bf16);

    // Measure actual per-expert cold-RAM execution latency on this CPU and thread count for `desc` (~8-12 ms once per
    // weight class at startup) so CPU/GPU makespan partitioners adapt dynamically across CPUs, RAM speeds, and formats.
    HostTierCpuTiming calibrate(const HostTierCpuLayerDesc & desc);

    // Measure sustained multi-threaded main-memory streaming read bandwidth (GB/s) on this host.
    double measure_ddr_gbps();

    // Signal idle worker threads to sleep immediately instead of spinning (e.g. when handing off to a peer rank).
    void park() noexcept;

    // Pin the calling thread to worker-0's dedicated physical core for the lifetime of this guard
    // (e.g. across all layers of one rank's forward/verify pass), avoiding per-layer thread migrations.
    class ScopedCallerPin {
    public:
        explicit ScopedCallerPin(const HostTierCpuExec * exec) noexcept;
        ~ScopedCallerPin() noexcept;
        ScopedCallerPin(const ScopedCallerPin &) = delete;
        ScopedCallerPin & operator=(const ScopedCallerPin &) = delete;
    private:
        bool active_ = false;
        alignas(8) unsigned char prev_mask_[128] = {};
    };

    // Launch `asgs` asynchronously on a persistent runner thread (auto-splits into <= kMaxAssign /
    // <= kMaxTokens waves), accepting FP16 host rows `x_f16` [n_tokens][hidden] and converting only
    // the distinct tokens referenced by `asgs` in parallel across the worker pool. Caller must keep
    // `x_f16`, weight blocks, and `out_bf16` alive and call wait_async() before run(), start_async_f16(), or park().
    void start_async_f16(const HostTierCpuLayerDesc & desc, const uint16_t * x_f16, int n_tokens,
                         std::vector<HostTierCpuAssignment> asgs, uint16_t * out_bf16);
    // Wait for an active start_async_f16() call to finish; returns elapsed wall ms and rethrows any error.
    double wait_async();
    bool async_active() const noexcept { return async_active_; }

private:
    void dispatch_stage(int n_items, const std::function<void(int)> & fn);
    void run_impl(const HostTierCpuLayerDesc & desc, const float * x_f32, int n_tokens,
                  const HostTierCpuAssignment * asgs, int n_asg, uint16_t * out_bf16);
    int caller_pin_cpu() const noexcept { return pin_cpus_.empty() ? -1 : pin_cpus_[0]; }

    int H_, F_, threads_;
    std::vector<int> pin_cpus_;             // 1-to-1 physical-core-first pin order (empty if pinning disabled)
    std::vector<uint8_t> worker_core_cpu_;  // indexed by logical CPU: 1 if shares physical core with any worker

    // Reusable scratch buffers (sized lazily on the calling thread, read/written disjointly by workers).
    std::vector<cpu::X3PackedInput> x3_pg_, x3_pu_, x3_pd_;
    std::vector<float> x3_acc_gu_, x3_xsum_gu_, x3_down_pack_, x3_xsum_dn_, x3_acc_dn_;
    std::vector<cpu::Xq> kq_x_, kq_a_;
    std::vector<float> gu_;   // [n_asg][2 * F]
    std::vector<float> act_;  // [n_asg][F]

    // Persistent spin-then-sleep stage barrier (calling thread = worker 0, workers_ = 1..threads_-1).
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> park_requested_{false};
    alignas(64) std::atomic<int> sleeping_workers_{0};
    alignas(64) std::atomic<uint64_t> stage_gen_{0};
    alignas(64) std::atomic<int> next_item_{0};
    alignas(64) std::atomic<int> workers_done_{0};
    int stage_items_ = 0;
    const std::function<void(int)> * stage_fn_ = nullptr;
    std::mutex err_mu_;
    std::exception_ptr stage_err_;
    // Declared last so synchronization primitives outlive worker threads even if construction throws.
    std::vector<std::thread> workers_;

    // Lazy persistent async runner (dispatches multi-wave run() calls while caller drives GPU lots).
    struct AsyncJob {
        HostTierCpuLayerDesc desc{};
        const uint16_t * x_f16 = nullptr;
        int n_tokens = 0;
        std::vector<HostTierCpuAssignment> asgs;
        uint16_t * out_bf16 = nullptr;
    };
    std::vector<float> async_x_f32_;
    std::mutex async_mu_;
    std::condition_variable async_cv_;
    bool async_stop_ = false;
    bool async_has_job_ = false;
    bool async_done_ = true;
    bool async_active_ = false;
    double async_last_ms_ = 0.0;
    AsyncJob async_job_;
    std::exception_ptr async_err_;
    std::thread async_thread_;
};

}  // namespace tqllm
