#pragma once
// Decode experts on the CPU inside a captured decode graph (qwen35moe with host experts). A set of host experts is computed
// by CPU threads (cpu_kquant) while the GPU runs the VRAM and PCIe-staged experts of the same layer: a fixed set of the
// least-routed ones, or (adaptive residency, qwen35_rules.hpp res_*) every host expert not resident in the VRAM pool at the
// time (moe_cpu_post skips the resident ones by the table the GPU side reads). The threads read those experts in place from the pinned host-expert set (its
// native K4 / K5 / K6 rows, bind_host_layer): one copy of every host expert in RAM, shared with the GPU's stage copies. The GPU and the threads meet in host-mapped memory:
//   post (GPU): the layer's CPU assignments and its expert input rows, then req.seq = ++job (system fence before it);
//   threads   : spin on req.seq, compute every assignment (an expert routed by several tokens is read once), write the
//               bf16 output rows, then done.seq = seq;
//   wait (GPU): spin until done.seq reaches the job, copy the rows into the expert output (tqllm_cuda::moe_cpu_wait).
// Exact: an expert is always computed by the same side, and each token's arithmetic does not depend on the other tokens
// of the step, so greedy text with and without MTP drafts is the same. One job is in flight at a time (the next layer's
// post waits for this layer's rows on the GPU stream).
#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include "cpu_kquant.hpp"
#include "moe_cpu_link.hpp"

namespace tqllm {

struct Mat;

// one projection of a layer's stored experts: rows in the layout of `type` (cpu_kquant), aux for the native layouts;
// ew / ea: bytes per expert in w / aux
struct MoeCpuProj { uint32_t type = 0; const uint8_t * w = nullptr, * aux = nullptr; int64_t ew = 0, ea = 0; };

class MoeCpuPool {
public:
    // hidden H, expert width F; x rows: fp16 [kMaxTokens][H] written by the GPU; out rows: bf16 [kMaxAssign][H]
    MoeCpuPool(int hidden, int ff, int layers);
    ~MoeCpuPool();
    MoeCpuPool(const MoeCpuPool &) = delete;
    MoeCpuPool & operator=(const MoeCpuPool &) = delete;
    // layer l's CPU experts, in CPU-index order: gate rows [F][H], up rows [F][H], down rows [H][F] in GGUF bytes (a copy
    // the pool owns; tests and formats without a native layout)
    void set_layer(int l, uint32_t gate_type, uint32_t up_type, uint32_t down_type, std::vector<uint8_t> gate,
                   std::vector<uint8_t> up, std::vector<uint8_t> down, int experts);
    void set_layer_bytes(int l, uint32_t gate_type, uint32_t up_type, uint32_t down_type,
                         const void * gate, size_t gate_bytes, const void * up, size_t up_bytes,
                         const void * down, size_t down_bytes, int experts);
    // layer l's CPU experts read in place: CPU expert c is stored expert at[c] of g / u / d (the memory outlives the pool)
    void set_layer_view(int l, MoeCpuProj g, MoeCpuProj u, MoeCpuProj d, std::vector<int> at);
    // Optional per-layer SwiGLU activation clamp (limit > 1e-6f: gate <= limit, up in [-limit, limit]; 0 = unclamped).
    void set_swiglu_limit(int l, float limit);
    // layer l's CPU experts in place inside its host-expert set: g / u / d the pinned Mats of the host experts (stacked in
    // expert order, device pointers of mapped host memory), cold[e] 0 VRAM, 1 host (PCIe), 2 host (CPU set). Returns the
    // CPU experts bound, in expert order; 0 when a format has no CPU kernel or a Mat is not in host memory.
    int bind_host_layer(int l, const Mat & g, const Mat & u, const Mat & d, const std::vector<char> & cold);
    void start(int threads);     // workers spin while jobs arrive, sleep after a quiet spell
    int threads() const { return int(workers_.size()); }
    size_t bytes() const;        // expert bytes the pool holds (its own copies)
    size_t view_bytes() const;   // expert bytes read in place

    // device views of the mapped buffers (for the post / wait kernels)
    MoeCpuReq * req_dev() const { return req_d_; }
    void * x_dev() const { return x_d_; }
    void * out_dev() const { return out_d_; }
    const MoeCpuDone * done_dev() const { return done_d_; }
    uint64_t jobs() const { return jobs_.load(); }
    // diagnostics: every `every` jobs print the mean CPU time per job (seq seen -> done) and the mean gap between a job's
    // done and the next job's seq (the GPU's share of a layer plus the handoff), then reset (0: off)
    void stats_every(uint32_t every) { stats_every_ = every; }

    // for tests: run one job synchronously from host-filled buffers (as the threads do)
    MoeCpuReq * req_host() const { return req_; }
    void * x_host() const { return x_; }
    const void * out_host() const { return out_; }
    uint32_t done_seq() const { return dn_->seq; }
    // tests: plan and run the job in req_host() on the calling thread (no workers started)
    void run_here(uint32_t seq) { plan_job(seq); run_job(seq); }

private:
    struct Layer {
        MoeCpuProj g, u, d;
        int n = 0;
        float swiglu_limit = 0.f;
        std::vector<int> at;        // CPU expert -> stored expert
        std::vector<uint8_t> own;   // set_layer's copy (g, u, d back to back)
    };
    struct Plan {                  // one job, shared by the workers
        int n = 0, count = 0, layer = 0, ne = 0, items1 = 0, items2 = 0, items3 = 0;
        int ex[MoeCpuReq::kMaxAssign];          // distinct experts
        int tok_of[MoeCpuReq::kMaxAssign][MoeCpuReq::kMaxTokens];  // per distinct expert: its tokens
        int asg_of[MoeCpuReq::kMaxAssign][MoeCpuReq::kMaxTokens];  // and their output rows
        int nt[MoeCpuReq::kMaxAssign], off[MoeCpuReq::kMaxAssign];  // tokens and first flat assignment
    };
    void loop(int id);
    void plan_job(uint32_t seq);
    void run_job(uint32_t seq);
    int H, F;
    std::vector<Layer> layers_;
    MoeCpuReq * req_ = nullptr, * req_d_ = nullptr;
    MoeCpuDone * dn_ = nullptr, * done_d_ = nullptr;
    void * x_ = nullptr, * x_d_ = nullptr, * out_ = nullptr, * out_d_ = nullptr;
    std::vector<std::thread> workers_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> jobs_{0};
    // Ring of job plans indexed by seq & (kPlanRing - 1) so straggler workers exiting a finished job
    // never race with worker 0 planning the next job (heap-allocated to keep MoeCpuPool small on stack).
    static constexpr int kPlanRing = 4;
    struct PlanSlot {
        Plan plan;
        std::atomic<uint32_t> seq{0};
        std::atomic<int> active{0};
    };
    std::unique_ptr<PlanSlot[]> slots_;
    std::vector<cpu::Xq> xq_;                  // per token
    std::vector<float> gu_;                    // [assignment][2F] (assignments in plan order)
    std::vector<cpu::Xq> aq_;                  // [assignment]
    // work counters tagged with the job (seq << 32 | count): a thread still finishing an old job never takes a new one's items
    uint32_t stats_every_ = 0;
    std::atomic<int64_t> t_done_{0};                // steady-clock ns of the last done
    int64_t st_prev_done_ = 0, st_job_ = 0, st_gap_ = 0, st_assign_ = 0, st_distinct_ = 0;
    uint32_t st_n_ = 0;
    alignas(64) std::atomic<uint32_t> ready_{0};   // seq whose plan is published
    alignas(64) std::atomic<uint64_t> next_[3] = {}, done_[3] = {};
};

}  // namespace tqllm
