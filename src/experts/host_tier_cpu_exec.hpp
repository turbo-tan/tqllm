#pragma once
// Generic format-agnostic CPU-lane expert executor over HostExpertTier blocks (no CUDA headers).
// Executes cold routed experts directly from pinned HostExpertTier RAM in parallel with GPU VRAM hits,
// avoiding PCIe H2D traffic and VRAM eviction of hot residents.
// Supports GGML_X3 (EXL3 mul1 trellis via cpu_x3), GGML_FITQ2_EXPS (FITQ 2.0 via cpu_fitq2),
// GGUF/bank-packed K-quant/Q8_0/MXFP4/NVFP4 layouts (via cpu_kquant), and all bank-packed
// IQ/Q2_K/Q3_K/NVFP4G layouts (via cpu_iq), deduplicating shared experts across multi-token verify batches.
#include <algorithm>
#include <atomic>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <thread>
#include <utility>
#include <vector>

#include "cpu_fitq2.hpp"
#include "cpu_iq.hpp"
#include "cpu_kquant.hpp"
#include "cpu_x3.hpp"
#include "sized_slots.hpp"

namespace tqllm {

// Trellis widths (words / 8) of the up and down projection of kCount experts that stand for a layer with padded X3 slots
// (x3_record.hpp), whose experts cost different CPU times. All 0: not a padded layer.
struct HostTierCpuWidths {
    static constexpr int kCount = 12;
    std::array<std::array<uint8_t, 2>, kCount> up_down{};
    bool any() const { return up_down[0][0] != 0; }
    // Evenly spaced picks from the experts ordered by width, so the mean over them is the mean over the experts.
    static HostTierCpuWidths of(const std::vector<uint8_t> & up, const std::vector<uint8_t> & down);
};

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
    bool down_col_major = false;  // ClampedReluSqr + split MXFP4 down stored column-major for sparse CPU execution
    HostTierCpuWidths widths{};   // padded X3 slots: what calibrate() measures (run() reads each slot's own record)
    int ff = 0;                   // optional per-layer intermediate size (0 -> executor's max ff)
    // Optional compact host block sizes (HostExpertTier per-expert classes): projections packed back-to-back at
    // compact_sized->of(expert_id) byte sizes instead of widest piece[] strides; calibrate() samples 12 sizes.
    std::shared_ptr<const SizedSlots> compact_sized = nullptr;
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

    // True when all active projections of `desc` are supported by CPU kernels (cpu_x3, cpu_fitq2, cpu_kquant, or cpu_iq).
    static bool supports_layer(const HostTierCpuLayerDesc & desc, int hidden, int ff);

    // Fast IEEE-754 FP16 (uint16_t) -> FP32 row conversion (uses F16C when available).
    static void f16_to_f32(const uint16_t * src, float * dst, size_t count);

    HostTierCpuExec(int hidden, int ff, int threads, int pin_offset = 0);
    ~HostTierCpuExec() noexcept;
    HostTierCpuExec(const HostTierCpuExec &) = delete;
    HostTierCpuExec & operator=(const HostTierCpuExec &) = delete;

    int hidden() const { return H_; }
    int ff() const { return F_; }
    int threads() const { return threads_; }
    const std::vector<int> & pin_cpus() const noexcept { return pin_cpus_; }

    // Execute `asgs[0..n_asg-1]` synchronously on the persistent worker pool (calling thread participates as worker 0).
    // Non-reentrant: concurrent run() calls on the same instance are not supported (shared mutable scratch buffers).
    // `x_f32` holds [n_tokens][hidden]; writes bf16 rows at `out_bf16[asgs[i].out_row * hidden .. +hidden]`.
    void run(const HostTierCpuLayerDesc & desc, const float * x_f32, int n_tokens,
             const HostTierCpuAssignment * asgs, int n_asg, uint16_t * out_bf16);

    // Optional per-stage profiling counters (enabled only under TQLLM_DEBUG=profile; nullptr = zero overhead).
    struct StageProf {
        double s1_up_ms = 0.0;
        double s2_act_ms = 0.0;
        double s3_dn_ms = 0.0;
        uint64_t sp_act_cols = 0;
        uint64_t sp_tot_cols = 0;
    };
    void set_stage_prof(StageProf * p) noexcept { stage_prof_ = p; }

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

    // Launch `asgs` asynchronously on a persistent runner thread (auto-splits into <= kMaxTokens per
    // expert and <= kMaxAssign per wave, keeping uniform X3 K-slice layers in one wave across distinct
    // experts), accepting FP16 host rows `x_f16` [n_tokens][hidden] and converting only the distinct
    // tokens referenced by `asgs` in parallel across the worker pool. Every assignment must have a
    // unique non-negative `out_row`. Caller must keep `x_f16`, weight blocks, and `out_bf16` alive and
    // call wait_async() before run(), start_async_f16(), or park().
    void start_async_f16(const HostTierCpuLayerDesc & desc, const uint16_t * x_f16, int n_tokens,
                         std::vector<HostTierCpuAssignment> asgs, uint16_t * out_bf16, int max_threads = 0);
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
    cpu::Fitq2BandScratch f2_scratch_;
    std::vector<cpu::Xq> kq_x_, kq_a_;
    std::vector<cpu::SparseMxfp4Act> sparse_dn_;
    std::vector<float> gu_;   // [n_asg][2 * F]
    std::vector<float> act_;  // [n_asg][F]

    // Per-worker spin-then-sleep wakeup slot so capped runs (`active_threads_cap_ < threads_`) never wake
    // excluded tail workers or spin-contend with background ReadPool threads on those physical cores.
    struct alignas(64) WorkerSync {
        std::mutex mu;
        std::condition_variable cv;
        std::atomic<uint64_t> gen{0};
        std::atomic<bool> sleeping{false};
        std::atomic<bool> park{false};
    };
    std::atomic<bool> stop_{false};
    std::atomic<bool> park_requested_{false};
    uint64_t dispatch_seq_ = 0;
    alignas(64) std::atomic<int> next_item_{0};
    alignas(64) std::atomic<int> workers_done_{0};
    int stage_items_ = 0;
    int active_threads_cap_ = 0;
    StageProf * stage_prof_ = nullptr;
    const std::function<void(int)> * stage_fn_ = nullptr;
    std::mutex err_mu_;
    std::exception_ptr stage_err_;
    std::vector<std::unique_ptr<WorkerSync>> wsync_;
    // Declared last so synchronization primitives outlive worker threads even if construction throws.
    std::vector<std::thread> workers_;

    // Lazy persistent async runner (dispatches multi-wave run() calls while caller drives GPU lots).
    struct AsyncJob {
        HostTierCpuLayerDesc desc{};
        const uint16_t * x_f16 = nullptr;
        int n_tokens = 0;
        std::vector<HostTierCpuAssignment> asgs;
        uint16_t * out_bf16 = nullptr;
        int max_threads = 0;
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

struct HostTierMissPartition {
    std::vector<int> gpu_idx;  // indices into `tok_counts` assigned to GPU transient scratch (descending token count)
    std::vector<int> cpu_idx;  // indices into `tok_counts` assigned to CPU lane
};

// Partition RAM-resident cold misses between GPU transient scratch (PCIe H2D + GPU compute) and CPU lane
// (DDR + SIMD) to minimize combined makespan max(T_gpu, T_cpu, T_ddr). Assigns highest-token-count experts to
// GPU first because multi-token experts amortize PCIe DMA while scaling linearly on CPU. When `ddr_gbps > 0`,
// models the shared host memory controller floor so PCIe offload is skipped when CPU alone already saturates DDR.
inline HostTierMissPartition host_tier_partition_cpu_gpu_misses(
    const std::vector<int> & tok_counts, size_t slot_bytes,
    int cpu_threads, double pcie_gbps, double gpu_busy_ms,
    double gpu_overlap_credit_ms, int max_gpu_experts = 64,
    const HostTierCpuTiming * cpu_cost = nullptr,
    double ddr_gbps = 0.0) {
    HostTierMissPartition out;
    const int n = int(tok_counts.size());
    if (n <= 0) return out;
    if (slot_bytes == 0 || max_gpu_experts <= 0) {
        out.cpu_idx.resize(size_t(n));
        for (int i = 0; i < n; ++i) out.cpu_idx[size_t(i)] = i;
        return out;
    }
    const double eff_pcie = std::clamp(pcie_gbps > 0.0 ? pcie_gbps : 13.0, 4.0, 128.0);
    const double eff_ddr = ddr_gbps > 0.0 ? std::clamp(ddr_gbps, 4.0, 2000.0) : 0.0;
    const double bytes_mb = double(slot_bytes) / 1.0e6;
    const double cpu_scale = (double(slot_bytes) / 12.0e6) * (8.0 / double(std::max(1, cpu_threads)));
    const bool use_cal = cpu_cost && cpu_cost->valid();
    // Ping-pong GPU transient scratch hides compute behind PCIe DMA (one-time ~0.05 ms wave launch + ~0.006 ms/tok).
    auto t_gpu = [&](int nt) { return (bytes_mb / eff_pcie) + 0.006 * double(std::max(1, nt)); };
    auto t_cpu = [&](int nt) {
        if (use_cal) return cpu_cost->estimate_ms(nt);
        const int k = std::max(1, nt);
        const int passes = (k + 3) / 4;
        return cpu_scale * (0.60 * double(passes) + 0.14 * double(k));
    };

    std::vector<int> order(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) order[size_t(i)] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (tok_counts[size_t(a)] != tok_counts[size_t(b)]) return tok_counts[size_t(a)] > tok_counts[size_t(b)];
        return a < b;
    });

    double cpu_rem = 0.0;
    for (int i : order) cpu_rem += t_cpu(tok_counts[size_t(i)]);
    const double base_gpu = std::max(0.0, gpu_busy_ms);
    double best_mk = std::max(base_gpu, cpu_rem);
    int best_k = 0;
    double cur_gpu = base_gpu + 0.05 - std::max(0.0, gpu_overlap_credit_ms);
    double cur_cpu = cpu_rem;
    const double ddr_floor = eff_ddr > 0.0 ? ((double(n) * bytes_mb) / eff_ddr + 0.04) : 0.0;
    const int lim = std::min(n, max_gpu_experts);
    for (int k = 1; k <= lim; ++k) {
        const int nt = tok_counts[size_t(order[size_t(k - 1)])];
        cur_gpu += t_gpu(nt);
        cur_cpu = std::max(0.0, cur_cpu - t_cpu(nt));
        const double mk = std::max(std::max(std::max(0.0, cur_gpu), cur_cpu), ddr_floor);
        if (mk < best_mk - 0.02) {
            best_mk = mk;
            best_k = k;
        }
    }
    out.gpu_idx.assign(order.begin(), order.begin() + best_k);
    out.cpu_idx.assign(order.begin() + best_k, order.end());
    return out;
}

// Pre-decide which storage misses run on GPU transient scratch vs CPU before consuming completed
// reads, so the CPU/GPU split depends only on the request and tier admission state, never on
// ReadPool arrival order or batch grouping. `tok_counts` and `pinned` are parallel per-disk-miss
// vectors (`pinned[i] != 0` iff admitted to HostTier pinned RAM).
inline std::vector<uint8_t> host_tier_plan_disk_scratch_split(
    const std::vector<int> & tok_counts,
    const std::vector<uint8_t> & pinned,
    size_t slot_bytes,
    int cpu_threads,
    double pcie_gbps,
    const HostTierCpuTiming * cpu_cost = nullptr,
    double ddr_gbps = 0.0,
    int max_gpu_experts = 64) {
    const size_t n = tok_counts.size();
    std::vector<uint8_t> to_gpu(n, 0u);
    if (n == 0 || slot_bytes == 0) return to_gpu;

    std::vector<size_t> pinned_i;
    std::vector<int> counts;
    pinned_i.reserve(n);
    counts.reserve(n);
    double cpu_pre_ms = 0.0;
    const bool use_cal = (cpu_cost && cpu_cost->valid());
    const double fallback_base_ms =
        (double(slot_bytes) / 12.0e6) * (8.0 / double(std::max(1, cpu_threads))) * 0.62;
    for (size_t i = 0; i < n; ++i) {
        const int nt = std::max(1, tok_counts[i]);
        if (i < pinned.size() && pinned[i] != 0u) {
            pinned_i.push_back(i);
            counts.push_back(nt);
        } else {
            cpu_pre_ms += use_cal
                              ? cpu_cost->estimate_ms(nt)
                              : (fallback_base_ms * (0.60 * double((nt + 3) / 4) + 0.14 * double(nt)) / 0.74);
        }
    }
    if (pinned_i.empty()) return to_gpu;

    const auto part = host_tier_partition_cpu_gpu_misses(
        counts, slot_bytes, cpu_threads, pcie_gbps, 0.0, cpu_pre_ms, max_gpu_experts, cpu_cost, ddr_gbps);
    for (int idx : part.gpu_idx) to_gpu[pinned_i[size_t(idx)]] = 1u;
    return to_gpu;
}

// Time-budgeted async VRAM promotion byte cap:
// - Single-GPU (!multi_gpu): returns 1 (promote_async_batch admits at most 1 valid item per step).
// - Multi-GPU (multi_gpu): keeps total DMA (up to ~2x slot bytes for D2H demote + H2D promote)
//   within 35% of the measured peer relay wait window, clamped to [1, 3] * max_slot_bytes.
inline size_t host_tier_peer_async_promote_budget(bool multi_gpu, double relay_wait_us,
                                                  double pcie_h2d_gbps, double drip_bw_bpus,
                                                  size_t max_slot_bytes,
                                                  size_t max_peer_promotes = 3,
                                                  size_t unknown_peer_promotes = 3) {
    if (!multi_gpu || !max_slot_bytes) return 1;
    const size_t ceiling = std::max<size_t>(1, max_peer_promotes) * max_slot_bytes;
    if (!std::isfinite(relay_wait_us) || relay_wait_us <= 0.0) {
        return std::max<size_t>(1, unknown_peer_promotes) * max_slot_bytes;
    }
    const double bw_bpus = (std::isfinite(pcie_h2d_gbps) && pcie_h2d_gbps > 0.0)
                               ? (pcie_h2d_gbps * 1000.0)
                               : ((std::isfinite(drip_bw_bpus) && drip_bw_bpus > 0.0) ? drip_bw_bpus : 12000.0);
    const double raw_b = 0.35 * relay_wait_us * bw_bpus * 0.5;
    if (!std::isfinite(raw_b) || raw_b >= double(ceiling)) return ceiling;
    return std::max(max_slot_bytes, size_t(std::max(0.0, raw_b)));
}

// Select lightest RAM-resident cold experts to offload to the concurrent CPU lane during prefill
// so CPU math runs completely in parallel with GPU PCIe DMA + NVMe reads + grouped GEMM without becoming
// the bottleneck. When `max_tok_per_expert <= 0`, per-expert selection is governed purely by calibrated
// CPU vs GPU makespan (bounded by `max_total_asgs`).
inline std::vector<int> host_tier_select_prefill_cpu_experts(
    const std::vector<std::vector<int>> & buckets,
    const std::vector<uint8_t> & is_resident,
    const std::vector<uint8_t> & in_host_tier,
    size_t slot_bytes, int cpu_threads,
    double pcie_gbps, double nvme_gbps = 4.2,
    int max_tok_per_expert = 16, int max_total_asgs = 4096,
    const HostTierCpuTiming * cpu_cost = nullptr,
    const std::vector<uint8_t> * exclude_mask = nullptr,
    double ddr_gbps = 0.0) {
    std::vector<int> picked;
    const int E = int(buckets.size());
    if (E <= 0 || slot_bytes == 0 || cpu_threads <= 0 || max_total_asgs <= 0) return picked;

    size_t vram_asgs = 0, disk_exp = 0, disk_asgs = 0, ram_asgs = 0, excl_ram_exp = 0;
    std::vector<std::pair<int, int>> ram_cands;
    ram_cands.reserve(size_t(E));
    for (int e = 0; e < E; ++e) {
        const int cnt = int(buckets[size_t(e)].size());
        if (cnt <= 0) continue;
        if (size_t(e) < is_resident.size() && is_resident[size_t(e)]) {
            vram_asgs += size_t(cnt);
        } else if (size_t(e) < in_host_tier.size() && in_host_tier[size_t(e)]) {
            const bool excl = exclude_mask && size_t(e) < exclude_mask->size() && (*exclude_mask)[size_t(e)] != 0;
            if (excl) ++excl_ram_exp;
            else ram_cands.push_back({cnt, e});
            ram_asgs += size_t(cnt);
        } else {
            ++disk_exp;
            disk_asgs += size_t(cnt);
        }
    }
    if (ram_cands.empty()) return picked;
    std::sort(ram_cands.begin(), ram_cands.end());  // lightest token count first

    const double eff_pcie = std::clamp(pcie_gbps > 0.0 ? pcie_gbps : 13.0, 4.0, 128.0);
    const double eff_nvme = std::clamp(nvme_gbps > 0.0 ? nvme_gbps : 4.2, 1.0, 16.0);
    const double bytes_mb = double(slot_bytes) / 1.0e6;
    const double t_exp_pcie = bytes_mb / eff_pcie;
    const double t_exp_nvme = bytes_mb / eff_nvme;
    // Residual DDR bandwidth left for CPU cold-expert streaming while PCIe H2D DMA streams concurrently.
    const double res_ddr_gbps = (ddr_gbps > 0.0)
        ? std::max(4.0, std::clamp(ddr_gbps, 4.0, 2000.0) - 0.85 * eff_pcie)
        : 0.0;
    const double t_exp_cpu_ddr = (res_ddr_gbps > 0.0) ? (bytes_mb / res_ddr_gbps) : 0.0;
    const double size_ratio = std::clamp(double(slot_bytes) / 12.0e6, 0.12, 2.0);
    const double cpu_scale = (double(slot_bytes) / 12.0e6) * (8.0 / double(cpu_threads));
    const bool use_cal = cpu_cost && cpu_cost->valid();
    auto t_cpu = [&](int nt) {
        const double raw_ms = use_cal
            ? cpu_cost->estimate_ms(nt)
            : (cpu_scale * (0.60 * double((std::max(1, nt) + 3) / 4) + 0.14 * double(std::max(1, nt))));
        return std::max(raw_ms, t_exp_cpu_ddr);
    };

    // Double-buffered prefill lots overlap NVMe reads for lot li+1 with PCIe H2D + GEMM for lot li, leaving
    // only first/last-lot serial exposure (~0.25 * min(nvme, pcie)). Scale per-assignment MMQ time by expert
    // footprint (`size_ratio`, e.g. 2.4 MB latent experts run ~5x faster on GPU Tensor Cores than 12 MB experts)
    // and keep async CPU under 90% of remaining GPU makespan so CPU finishes ahead of GPU/NVMe.
    const double mmq_ms_per_asg = 0.015 * size_ratio;
    auto gpu_layer_ms = [](double nvme, double pcie, double mmq) {
        return std::max(nvme, pcie + 0.15 * mmq) + 0.25 * std::min(nvme, pcie);
    };
    const double gpu_nvme_ms = double(disk_exp) * t_exp_nvme;
    double gpu_pcie_ms = double(disk_exp + excl_ram_exp + ram_cands.size()) * t_exp_pcie;
    double gpu_mmq_ms = mmq_ms_per_asg * double(vram_asgs + disk_asgs + ram_asgs);
    double cur_gpu_ms = gpu_layer_ms(gpu_nvme_ms, gpu_pcie_ms, gpu_mmq_ms);
    double cur_cpu_ms = 0.0;
    int cpu_asgs = 0;
    // Scale per-expert minimum makespan gain with single-expert PCIe transfer time so smaller experts
    // (e.g. 2-3 MB latent MoE) or faster PCIe Gen5 links still peel beneficial experts cleanly.
    const double min_gain = std::min(0.05, 0.20 * t_exp_pcie);

    picked.reserve(ram_cands.size());
    for (const auto & [cnt, e] : ram_cands) {
        if (max_tok_per_expert > 0 && cnt > max_tok_per_expert) break;
        if (cnt > max_total_asgs - cpu_asgs) break;
        const double next_cpu = cur_cpu_ms + t_cpu(cnt);
        const double next_pcie = std::max(0.0, gpu_pcie_ms - t_exp_pcie);
        const double next_mmq = std::max(0.0, gpu_mmq_ms - mmq_ms_per_asg * double(cnt));
        const double next_gpu = gpu_layer_ms(gpu_nvme_ms, next_pcie, next_mmq);
        if (next_cpu > next_gpu * 0.90) break;
        const double cur_mk = std::max(cur_cpu_ms, cur_gpu_ms);
        const double next_mk = std::max(next_cpu, next_gpu);
        if (next_mk >= cur_mk - min_gain) break;
        picked.push_back(e);
        cur_cpu_ms = next_cpu;
        gpu_pcie_ms = next_pcie;
        gpu_mmq_ms = next_mmq;
        cur_gpu_ms = next_gpu;
        cpu_asgs += cnt;
    }
    return picked;
}

// Choose Stage 1+2 X3 N-band chunk count `nc` so `b_ne * nc` is an exact multiple of `eff_threads` and
// floor(f_blks / nc) >= 3 (returns 0 for K-slice fallback). Exact divisors of `f_blks` are picked automatically;
// when `f_blks % nc != 0`, band sizes differ by at most one 128-row block.
inline int host_tier_x3_nband_chunks(int f_blks, int b_ne, int eff_threads, bool hetero) noexcept {
    if (f_blks < 3 || b_ne <= 0 || eff_threads <= 1) return 0;
    const int g = std::gcd(b_ne, eff_threads);
    int nc = eff_threads / g;
    if (hetero && b_ne > 1 && b_ne == g && nc <= f_blks / 6) nc *= 2;  // 2 waves when b_ne * nc == eff_threads
    return (nc <= f_blks / 3) ? nc : 0;
}

// Exact integer relative cost of one X3 matrix pass at `nt` tokens (matches 0.72/pass + 0.14/tok).
inline int64_t host_tier_x3_tok_weight(int nt) noexcept {
    const int64_t n = std::max(1, nt);
    return ((n + 5) / 6) * 36 + n * 7;
}

struct HostTierX3KSliceTask {
    int mat;        // matrix index in [0, n_mats)
    int slice_idx;  // slice index in [0, mat_ns[mat])
    int u0;         // start unit in [0, n_units)
    int u1;         // end unit in (u0, n_units]
};

struct HostTierX3KSlicePlan {
    std::vector<int> mat_ns;                  // K-slices assigned per matrix
    std::vector<size_t> mat_acc_off;          // prefix sum of (nt_m * mat_ns[m]) in accumulator slots
    size_t total_acc_slots = 0;               // total accumulator slots = sum_m (nt_m * mat_ns[m])
    std::vector<HostTierX3KSliceTask> tasks;  // LPT-sorted slice tasks (descending estimated work)

    size_t acc_slot(int mat, int slice_idx, int k, int nt) const noexcept {
        return mat_acc_off[size_t(mat)] + size_t(slice_idx) * size_t(nt) + size_t(k);
    }
};

// Plan uneven, token-weighted K-slices across `n_mats` matrices (`n_units` contiguous K-units each,
// minimum `min_unit` units per slice) to minimize LPT makespan across `eff_threads` cores plus
// per-slice reduction overhead (~4.5% per extra average slice). Eliminates 2-wave stalls on non-power-of-2
// expert counts (e.g. ne=3,5,6,7,9,10 on 16 cores) and balances heterogeneous multi-token verify batches.
inline HostTierX3KSlicePlan host_tier_x3_plan_kslices(
    int n_units, int min_unit, const int * mat_nts, int n_mats,
    int eff_threads, int max_kslice = 64) {
    HostTierX3KSlicePlan plan;
    if (n_mats <= 0 || !mat_nts || n_units <= 0) return plan;
    const int eff_min = std::max(1, min_unit);
    const int max_ns = std::max(1, std::min(std::max(1, max_kslice), n_units / eff_min));
    const int64_t max_total = int64_t(n_mats) * int64_t(max_ns);
    // Active workers cannot exceed max_total tasks; clamping also avoids OOM if eff_threads is huge and
    // prevents n_mats * max_ns < eff_threads (e.g. NemoChonk Stage 1 h_blks=6,12) from collapsing to ns=1.
    const int th = int(std::min<int64_t>(std::clamp<int64_t>(eff_threads, 1, max_total),
                                         int64_t(std::numeric_limits<int>::max())));

    std::vector<int64_t> wtok(static_cast<size_t>(n_mats));
    for (int m = 0; m < n_mats; ++m) wtok[size_t(m)] = host_tier_x3_tok_weight(mat_nts[m]);

    std::vector<int> best_ns(static_cast<size_t>(n_mats), 1);
    if (th > 1 && max_ns > 1) {
        constexpr double kSliceOverhead = 0.045;
        std::vector<int> cand_ns(static_cast<size_t>(n_mats), 1);
        std::vector<int64_t> sw;
        std::vector<int64_t> loads(static_cast<size_t>(th), 0);
        int64_t cur_items = n_mats;
        double best_cost = 1e30;

        auto eval_cand = [&]() {
            sw.clear();
            sw.reserve(static_cast<size_t>(cur_items));
            for (int m = 0; m < n_mats; ++m) {
                const int ns = cand_ns[size_t(m)];
                const int q = n_units / ns;
                const int rem = n_units % ns;
                const int64_t wt = wtok[size_t(m)];
                for (int s = 0; s < rem; ++s) sw.push_back(int64_t(q + 1) * wt);
                for (int s = rem; s < ns; ++s) sw.push_back(int64_t(q) * wt);
            }
            std::sort(sw.begin(), sw.end(), std::greater<int64_t>());
            std::fill(loads.begin(), loads.end(), int64_t(0));
            for (int64_t w : sw) *std::min_element(loads.begin(), loads.end()) += w;
            const int64_t mk = *std::max_element(loads.begin(), loads.end());
            const double avg_ns = double(cur_items) / double(n_mats);
            const double cost = double(mk) * (1.0 + kSliceOverhead * (avg_ns - 1.0));
            if (cost < best_cost - 1e-6) {
                best_cost = cost;
                best_ns = cand_ns;
            }
        };

        auto advance_to = [&](int64_t target) {
            while (cur_items < target) {
                int best_m = -1;
                int64_t best_worst = -1;
                for (int m = 0; m < n_mats; ++m) {
                    const int ns = cand_ns[size_t(m)];
                    if (ns >= max_ns) continue;
                    const int64_t worst = ((int64_t(n_units) + int64_t(ns) - 1) / int64_t(ns)) * wtok[size_t(m)];
                    if (best_m < 0 || worst > best_worst ||
                        (worst == best_worst && wtok[size_t(m)] * int64_t(cand_ns[size_t(best_m)]) >
                                                    wtok[size_t(best_m)] * int64_t(ns))) {
                        best_m = m;
                        best_worst = worst;
                    }
                }
                if (best_m < 0) break;
                ++cand_ns[size_t(best_m)];
                ++cur_items;
            }
        };

        eval_cand();
        const int64_t max_waves = std::max<int64_t>(4, (int64_t(n_mats) + int64_t(th) - 1) / int64_t(th) + 2);
        const int64_t item_cap = std::min(max_total, std::max<int64_t>(4 * int64_t(th), 2 * int64_t(n_mats)));
        for (int64_t k = 1; k <= max_waves; ++k) {
            const int64_t target64 = std::min(k * int64_t(th), item_cap);
            if (target64 > cur_items) {
                advance_to(target64);
                eval_cand();
            }
            if (target64 >= item_cap) break;
        }
    }

    plan.mat_ns = std::move(best_ns);
    plan.mat_acc_off.resize(size_t(n_mats));
    size_t acc_off = 0;
    size_t total_tasks = 0;
    for (int m = 0; m < n_mats; ++m) {
        plan.mat_acc_off[size_t(m)] = acc_off;
        acc_off += size_t(std::max(1, mat_nts[m])) * size_t(plan.mat_ns[size_t(m)]);
        total_tasks += size_t(plan.mat_ns[size_t(m)]);
    }
    plan.total_acc_slots = acc_off;
    plan.tasks.reserve(total_tasks);
    for (int m = 0; m < n_mats; ++m) {
        const int ns = plan.mat_ns[size_t(m)];
        const int q = n_units / ns;
        const int rem = n_units % ns;
        int u0 = 0;
        for (int s = 0; s < ns; ++s) {
            const int len = q + (s < rem ? 1 : 0);
            plan.tasks.push_back({m, s, u0, u0 + len});
            u0 += len;
        }
    }
    std::sort(plan.tasks.begin(), plan.tasks.end(), [&](const HostTierX3KSliceTask & a, const HostTierX3KSliceTask & b) {
        const int64_t wa = int64_t(a.u1 - a.u0) * wtok[size_t(a.mat)];
        const int64_t wb = int64_t(b.u1 - b.u0) * wtok[size_t(b.mat)];
        if (wa != wb) return wa > wb;
        if (a.mat != b.mat) return a.mat < b.mat;
        return a.slice_idx < b.slice_idx;
    });
    return plan;
}

// Exact integer LPT balance check for barrier-free X3 K-slice fused dispatch (`ne` experts sorted descending
// by token count). Relative cost 36 * ceil(nt/6) + 7 * nt matches 0.72/pass + 0.14/tok without FP contraction
// drift, allowing <= 12% predicted imbalance (25 * max * threads <= 28 * tot) in exchange for zero barriers.
inline bool host_tier_x3_lpt_fused_ok(const int * nts_desc, int ne, int eff_threads) noexcept {
    if (eff_threads <= 1) return true;
    if (ne >= 4 * eff_threads) return true;
    if (!nts_desc || ne < eff_threads || eff_threads > 32) return false;
    int64_t loads[32] = {};
    int64_t tot_w = 0;
    for (int i = 0; i < ne; ++i) {
        const int64_t w = host_tier_x3_tok_weight(nts_desc[i]);
        *std::min_element(loads, loads + eff_threads) += w;
        tot_w += w;
    }
    const int64_t mx = *std::max_element(loads, loads + eff_threads);
    return 25 * mx * int64_t(eff_threads) <= 28 * tot_w;
}

// Plan contiguous [begin, end) wave ranges over `asgs` (already sorted by expert_id) so each wave keeps
// <= max_tok assignments per distinct expert and (when wave_cap > 0) <= wave_cap total assignments.
inline std::vector<std::pair<size_t, size_t>> host_tier_plan_async_waves(
    const HostTierCpuAssignment * asgs, size_t n, int wave_cap, int max_tok = HostTierCpuExec::kMaxTokens) {
    std::vector<std::pair<size_t, size_t>> waves;
    if (!asgs || n == 0 || max_tok <= 0) return waves;
    size_t w0 = 0, w1 = 0, idx = 0;
    while (idx < n) {
        const int eid = asgs[idx].expert_id;
        size_t end = idx + 1;
        while (end < n && asgs[end].expert_id == eid) ++end;
        size_t cur = idx;
        while (cur < end) {
            const size_t take = std::min<size_t>(size_t(max_tok), end - cur);
            if (w1 > w0 && (cur > idx || (wave_cap > 0 && (w1 - w0) + take > size_t(wave_cap)))) {
                waves.push_back({w0, w1});
                w0 = cur;
            }
            w1 = cur + take;
            cur += take;
        }
        idx = end;
    }
    if (w1 > w0) waves.push_back({w0, w1});
    return waves;
}

}  // namespace tqllm
