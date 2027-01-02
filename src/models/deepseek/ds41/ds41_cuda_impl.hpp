#pragma once

#include "ds41_cuda.hpp"
#include "ds41_engram.hpp"
#include "ds41_ngram_draft.hpp"
#include "ds41_plan.hpp"
#include "ds41_prof.hpp"
#include "ds41_route_trace.hpp"
#include "ds41_split.hpp"
#include "ds41_swa_points.hpp"
#include "engine.hpp"
#include "bank_owner.hpp"
#include "device_free_cuda.hpp"
#include "host_pinned_chunk_cuda.hpp"
#include "host_staging.hpp"
#include "expert_bank_plan.hpp"
#include "graph_runner.hpp"
#include "gumbel_gpu.hpp"
#include "host_expert_tier.hpp"
#include "host_tier_cpu_exec.hpp"
#include "host_tier_rebalance.hpp"
#include "image_cache_key.hpp"
#include "int8_gemm.cuh"
#include "kv_store.hpp"
#include "spec_depth_policy.hpp"
#include "spec_runner.hpp"
#include "routed_work.hpp"
#include "staged_waves.hpp"
#include "suffix_copy.hpp"
#include "token_sampling.hpp"
#include "tq3_expert_cache.hpp"

#include <cublas_v2.h>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <map>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>

namespace tqllm {

inline constexpr int kDs41Chunk = kDs41PlanChunk;
inline constexpr int kDs41IndexGroup = 16;
inline constexpr int kDs41BatchAssign = kDs41PlanBatchAssign;

void ds41_check(cudaError_t status, const char *what);

struct Ds41DeviceFree {
    void operator()(void *p) const { cudaFree(p); }
};
struct Ds41HostFree {
    void operator()(void *p) const { cudaFreeHost(p); }
};
using Ds41Allocation = std::unique_ptr<void, Ds41DeviceFree>;
using Ds41HostAllocation = std::unique_ptr<void, Ds41HostFree>;

struct Ds41Matrix {
    Mat mat;
    std::vector<Mat> groups;
};

struct Ds41I8Mat {
    const int8_t *w8 = nullptr;
    const float *sw = nullptr;
    explicit operator bool() const noexcept { return w8 && sw; }
};

struct Ds41Mhc {
    Ds41Matrix fn;
    const float *norm, *scale, *base;
    bool raw_f32() const { return !fn.mat.fmt && fn.mat.type == GGML_F32; }
};

struct Ds41Layer {
    Ds41Mhc attn, ffn;
    Ds41Matrix qa, qb, kv, oa, ob;
    const float *qa_norm, *kv_norm, *sinks;
    Ds41Matrix compressor, compressor_gate, ik, iq, iw;
    const float *compressor_norm = nullptr, *ik_norm = nullptr;
    Ds41Matrix engram;
    const float *engram_gate = nullptr;
    Ds41Matrix router, shared_gate, shared_up, shared_down;
    const float *router_bias;
    std::array<Mat, 3> float_experts{};
    bool shared_gu_uses_moe_a8 = false;
};

struct Ds41Kv {
    std::unique_ptr<KvPool> pool;
    std::unique_ptr<KvStore> store;
    void init(KvMemory &memory, int layers, int rows, size_t key, size_t value = 0);
    void *row_raw(int layer, bool key, int pos) const { return store->row(layer, key, pos); }
    float *row(int layer, bool key, int pos) const {
        return static_cast<float *>(store->row(layer, key, pos));
    }
};

struct Ds41PrefillWork {
    cudaStream_t stream = nullptr, miss_stream = nullptr;
    int win_cap = 0, batch_cap = 0, tiles_cap = 0, attn_chunk = 0, cand_stride = 0, max_slots = 0;
    size_t cand_bytes = 0;
    size_t xh_halfs = 0, batch_slab_halfs = 0, dq_slab_halfs = 0, mq_x_halfs = 0, mq_a_halfs = 0;
    double *h_ss = nullptr;
    uint8_t *dq_slab = nullptr;
    uint8_t *batch_slab = nullptr;
    std::vector<Ds41Allocation> owned;
    Ds41Allocation ckv_f16_alloc;
    __half *ckv_f16 = nullptr;
    int ckv_f16_cap_rows = 0;
    Ds41Allocation groups_alloc[2];
    int *d_groups[2]{};
    size_t groups_cap[2]{};

    StagedBlock<int> meta[2];
    CopyFence meta_done[2];
    PinnedArray<int> all_ids;           // [window, K] routed experts
    StagedBlock<__half> cpu_xh;         // [window, H] activations read back for the CPU lane
    StagedBlock<uint16_t> cpu_out;      // CPU lane results, and which assignment each row is (cpu_asg, same fence)
    PinnedArray<int> cpu_asg;

    float *h = nullptr, *pre = nullptr, *post = nullptr, *comb = nullptr, *y = nullptr, *weights = nullptr;
    float *qr = nullptr, *kv = nullptr, *mix = nullptr, *route_scores = nullptr, *iw = nullptr;
    float *q = nullptr, *attended = nullptr, *o_mid = nullptr, *group_in = nullptr, *group_out = nullptr;
    __half *xh = nullptr, *batch_xh = nullptr, *batch_act = nullptr;
    __nv_bfloat16 *down_b = nullptr, *batch_gate_b = nullptr, *batch_up_b = nullptr, *batch_down_b = nullptr;
    int *ids = nullptr, *topk_ids = nullptr, *topk_counts = nullptr;
    int *d_counts[2]{}, *d_tok_of[2]{}, *d_asg_of[2]{};
    int2 *d_tiles = nullptr;
    uint8_t *cand = nullptr;
    void *mq_x = nullptr, *mq_a = nullptr;
    void *a8_pf_act_ws = nullptr, *a8_pf_extra_ws = nullptr, *a8_pf_shared_buf = nullptr;
    size_t a8_pf_act_ws_bytes = 0, a8_pf_extra_ws_bytes = 0, a8_pf_shared_bytes = 0;

    RoutedWork work;  // the window's assignments by expert

    template <class T = float>
    T *alloc(size_t count) {
        if (!count) return nullptr;
        void *p = nullptr;
        ds41_check(cudaMalloc(&p, count * sizeof(T)), "allocating layer-major prefill buffer");
        owned.emplace_back(p);
        return static_cast<T *>(p);
    }
    __half *try_ensure_ckv_f16(int need_rows, int head_dim) {
        if (need_rows <= 0 || head_dim <= 0) return nullptr;
        if (need_rows <= ckv_f16_cap_rows && ckv_f16) return ckv_f16;
        if (stream) ds41_check(cudaStreamSynchronize(stream), "growing layer-major ckv_f16 cache");
        const size_t need_bytes = size_t(need_rows) * size_t(head_dim) * sizeof(__half);
        if (driver_free_bytes() < need_bytes + kDs41AllocSlack) return ckv_f16;
        void *p = nullptr;
        if (cudaMalloc(&p, need_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return ckv_f16;
        }
        ckv_f16_alloc.reset(p);
        ckv_f16 = static_cast<__half *>(p);
        ckv_f16_cap_rows = need_rows;
        return ckv_f16;
    }
    void ensure_groups(int buf, size_t need) {
        if (need <= groups_cap[buf]) return;
        ds41_check(cudaStreamSynchronize(stream), "growing layer-major expert groups");
        if (miss_stream) ds41_check(cudaStreamSynchronize(miss_stream), "growing layer-major expert groups (miss)");
        groups_alloc[buf].reset();
        d_groups[buf] = nullptr;  // a failed allocation below leaves no stale buffer behind
        groups_cap[buf] = 0;
        void *p = nullptr;
        ds41_check(cudaMalloc(&p, need * sizeof(int)), "allocating layer-major expert groups");
        groups_alloc[buf].reset(p);
        d_groups[buf] = static_cast<int *>(p);
        groups_cap[buf] = need;
    }
    void ensure_cpu_out(size_t need_asg, int H) {
        (void)cpu_out.take(need_asg * size_t(H), "deepseek41: CPU prefill outputs");
        (void)cpu_asg.reserve(need_asg, "deepseek41: CPU prefill assignment IDs");
    }
    ~Ds41PrefillWork() {
        if (stream) cudaStreamSynchronize(stream);
        if (miss_stream) cudaStreamSynchronize(miss_stream);
    }
};

struct Ds41PrefillBorrow {
    std::unique_ptr<BankLedger> ledger;
    std::vector<uint8_t> is_borrowed;
    std::vector<int> unbuilt_borrowed;
    std::shared_ptr<BorrowedExperts> hot = std::make_shared<BorrowedExperts>();  // shared with the ledger callbacks
    bool release_work_after = false;
};

struct Ds41PipeStreamFree {
    void operator()(cudaStream_t s) const { if (s) (void)cudaStreamDestroy(s); }
};

struct Ds41SuperPrefillWork {
    struct PageableFree {
        void operator()(void *p) const noexcept { std::free(p); }
    };
    int super_cap = 0;
    int win_cap = 0;
    int cand_stride = 0;
    bool use_down_b = false;
    bool h_bf16 = false;
    bool h_in_vram = false;
    bool topk_in_vram = false;
    bool cand_in_vram = false;
    bool pipe_ready = false;
    int cand_bits_stride = 0;
    __half *ckv_f16 = nullptr;
    int ckv_f16_cap_rows = 0;
    std::vector<Ds41Allocation> dev_owned;
    // Large multi-GB super-window activation/metadata buffers stay pageable so long-context prefills
    // never mlock multi-GB slabs on top of HostExpertTier and starve the OS; only pinned_ids + small pipe_pin stay pinned.
    std::unique_ptr<uint8_t[], PageableFree> host_slab;
    PinnedArray<uint8_t> pinned_ids_slab;
    StripedCopy h_up, h_down;   // the hidden states between host_slab and the card
    StripedCopy topk_up;
    StagedBlock<float> row_alt;  // embedding / Engram rows, in turn with Ds41Cuda::row_stage

    __half *whole_xh = nullptr;
    void *whole_a8_buf = nullptr;
    size_t whole_a8_bytes = 0;
    float *whole_y = nullptr;
    float *whole_weights = nullptr;
    __nv_bfloat16 *whole_down_b = nullptr;
    __nv_bfloat16 *dev_h_bf16 = nullptr;
    float *dev_pre = nullptr;
    float *dev_post = nullptr;
    float *dev_comb = nullptr;
    int *dev_tk_counts = nullptr;
    int *dev_tk_ids = nullptr;
    uint8_t *dev_cand_bits = nullptr;
    uint8_t *layer_dq = nullptr;
    size_t layer_dq_bytes = 0;
    __nv_bfloat16 *dev_h_in = nullptr;
    __nv_bfloat16 *dev_h_out = nullptr;

    float *h_host = nullptr;
    __nv_bfloat16 *h_bf16_host = nullptr;
    float *pre_host = nullptr;
    float *post_host = nullptr;
    float *comb_host = nullptr;
    int *pinned_ids = nullptr;
    int *tk_counts_host = nullptr;
    int *tk_ids_host = nullptr;
    uint8_t *cand_host = nullptr;

    CopyFence in_done, in_free, out_ready, topk_d2h;  // dev_h_in filled / read, dev_h_out filled, tk_ids_host D2H
    std::unique_ptr<std::remove_pointer_t<cudaStream_t>, Ds41PipeStreamFree> h2d_stream, d2h_stream;

    ~Ds41SuperPrefillWork() {
        if (h2d_stream) (void)cudaStreamSynchronize(h2d_stream.get());
        if (d2h_stream) (void)cudaStreamSynchronize(d2h_stream.get());
    }
};

struct Ds41ResSlotCache {
    uint64_t sig = 0;
    Ds41Allocation dev;
    std::vector<int> host_slots;
    int count = 0;
};

// Persistent double-buffered pinned host staging ring for 3-stage NVMe -> PCIe transient scratch prefill.
struct Ds41NvmeRing {
    std::array<StagedBlock<char, kSleepingWait>, 2> buf;
    size_t slot_stride = 0;
    int wave_cap = 0;

    static constexpr size_t align_page(size_t n) noexcept {
        return n > std::numeric_limits<size_t>::max() - 4095u ? 0u : ((n + 4095u) & ~size_t(4095u));
    }

    bool holds(int min_cap, size_t min_stride) const noexcept {
        if (min_cap <= 0 || min_stride == 0 || wave_cap < min_cap) return false;
        const size_t aligned = align_page(min_stride);
        if (aligned == 0 || slot_stride < aligned ||
            slot_stride > std::numeric_limits<size_t>::max() / size_t(wave_cap))
            return false;
        const size_t need = size_t(wave_cap) * slot_stride;
        return buf[0].host && buf[1].host &&
               buf[0].host.size() >= need && buf[1].host.size() >= need;
    }

    bool try_ensure(int cap, size_t stride, size_t reserve_bytes, size_t avail_ram) noexcept {
        if (cap <= 0 || stride == 0) return false;
        const size_t aligned = align_page(stride);
        if (aligned == 0) return false;
        if (holds(cap, aligned)) return true;
        if (aligned > std::numeric_limits<size_t>::max() / size_t(cap)) return false;
        const size_t need_bytes = size_t(cap) * aligned;
        const size_t min_avail = nvme_stage_ring_min_avail_ram(need_bytes, reserve_bytes);
        const size_t held_bytes = buf[0].host.bytes() + buf[1].host.bytes();
        const size_t eff_avail = (held_bytes > std::numeric_limits<size_t>::max() - avail_ram)
                                     ? std::numeric_limits<size_t>::max()
                                     : (avail_ram + held_bytes);
        if (eff_avail < min_avail) return false;
        // Preserve existing working buffers on resize failure via try_take_all(); drop first only when
        // reclaiming held_bytes is required to keep available RAM above min_avail.
        if (held_bytes > 0 && avail_ram < min_avail) reset();
        if (!try_take_all(buf, need_bytes)) return false;
        slot_stride = aligned;
        wave_cap = cap;
        return true;
    }

    void reset() noexcept {
        for (auto &b : buf) b.reset();
        slot_stride = 0;
        wave_cap = 0;
    }
};

struct Ds41PendingImage {
    uint32_t at = 0;
    uint32_t count = 0;
    int nx = 0, ny = 0;
    size_t row0 = 0;  // offset in host mm_img_host [rows][H] FP32 (rank 0 only)
    uint64_t key = 0;
};

struct Ds41PrefillSession {
    bool active = false;
    std::vector<uint32_t> prompt;
    std::vector<Ds41PendingImage> images;
    std::vector<ImageSpanKey> image_keys;
    PrefillCursor cur;  // begin = the tokens the cache kept
    bool layer_major = false;
    int win_cap = 0;
    int super_cap = 0;
    int cand_stride = 0;
    std::chrono::steady_clock::time_point start;
    Ds41PrefillBorrow borrow;
    void clear_fields() noexcept {
        active = false;
        prompt.clear();
        images.clear();
        image_keys.clear();
    }
};

class Ds41Dspark;

// Shared dense tensor loaders used by both Ds41Cuda and Ds41Dspark (AGENTS.md rule 15).
const float *ds41_load_vec_f32(const GgufFile &g, const std::string &name, const Upload &put);
Ds41Matrix ds41_load_matrix(const GgufFile &g, const std::string &name, int groups, bool allow_tile_dense,
                            const Upload &put, cudaStream_t stream, const char *err_prefix,
                            std::vector<char> *a8_key_out = nullptr);
Ds41Matrix ds41_load_grouped_matrix(const GgufFile &g, const std::string &prefix, int groups, bool allow_tile_dense,
                                    const Upload &put, cudaStream_t stream, const char *err_prefix);
inline void ds41_warm_pair(const Mat &a, const Mat &b) {
    if (a.fmt && a.fmt == b.fmt) a.fmt->warm_pair_matvec(a, b);
}

struct Ds41IndexScratch {
    float *scores_buf = nullptr;
    size_t scores_floats = 0;
    float *aux_buf = nullptr;
    size_t aux_floats = 0;
    __half *ik_f16_buf = nullptr;
    size_t ik_f16_halfs = 0;
};

struct Ds41Cuda final : Engine, MemoryLoans, ChunkedPrefill {
    Ds41Cuda(const GgufFile &g, Ds41Config cfg, uint32_t ctx, LayerRange range, std::shared_ptr<TpComm> comm,
             size_t expert_budget, bool reference_quant, size_t keep_free, bool prompt_reuse,
             size_t shared_host_avail = 0, const std::string &draft_model = "", bool dspark_cpu_experts = false,
             int prefill_int8 = -1);
    ~Ds41Cuda() override;

    uint32_t step(uint32_t id, uint32_t pos, bool sample, float *capture) override;
    void verify(const uint32_t *tokens, int n, uint32_t pos, uint32_t *next) override;
    void commit(int k) override;
    bool prefill_state(const std::vector<uint32_t> &ids, uint32_t pos) override;
    bool has_dspark() const { return dspark_max_slots > 0; }
    bool has_drafter() const override { return has_dspark(); }
    bool incremental() const override { return true; }
    ChunkedPrefill * chunked_prefill() override { return tp ? nullptr : this; }
    void spec_begin(const std::vector<uint32_t> &ids, uint32_t limit, int) override;
    void spec_prefill_begin(const std::vector<uint32_t> &ids, uint32_t limit, int) override;
    bool spec_prefill_step() override;
    bool spec_advance() override;
    void spec_abort(int) override;
    void set_prompt_images(const std::vector<PromptImage> &images) override;
    MemoryLoans * memory_loans() override { return this; }
    int lend_device_memory(size_t bytes) override;
    void return_device_memory() noexcept override;
    std::vector<uint32_t> spec_finish(uint64_t *stats) override;
    std::vector<uint32_t> generate_spec(const std::vector<uint32_t> &ids, uint32_t limit, int drafts, uint64_t *stats) override;
    const std::vector<uint32_t> &spec_tokens(int) const override { return generated; }
    uint32_t prefix_reuse(int, const std::vector<uint32_t> &prompt) const override { return compute_resume(prompt); }
    uint32_t prefix_reuse(int, const std::vector<uint32_t> &prompt,
                          const std::vector<PromptImage> &images) const override {
        return compute_resume(prompt, make_image_span_keys(images));
    }
    bool first_logits(std::vector<float> &out) const override;
    bool idle_pending() const override;
    void drain_idle() override;
    bool drain_idle_collective() const noexcept override { return tp != nullptr; }
    void set_sampling(float temperature, float top_p, int top_k, uint64_t seed, float presence = 0.f) override;
    void set_penalties(float repeat, float frequency) override;
    void set_full_logits(bool flag) override { full_logits_ = flag; }
    void set_ignore_eos(bool flag) override { ignore_eos = flag; }
    void set_first_token_hook(std::function<void()> hook) override { first_token_hook = std::move(hook); }
    const float *logits() const override { return scores; }
    const float *verify_logits() const override { return tp ? nullptr : scores; }  // [n][vocab] of the last verify
    void synchronize() override;
    std::vector<Model::RankDevice> rank_devices() const override;
    void synchronize_blocking(const char *what);
    uint32_t layers() const override { return cfg.n_layer; }
    uint32_t hidden() const override { return cfg.hidden; }
    uint32_t vocab() const override { return cfg.vocab; }
    uint32_t eos() const override { return eos_id; }
    uint32_t context() const override { return capacity; }
    EngineMemory memory_report() const override;

    const Ds41Config cfg;
    const uint32_t capacity;
    const int lo, hi;
    const std::shared_ptr<TpComm> tp;
    const bool reference_quant, prompt_reuse, compact_ckv;
    const int prefill_int8_opt;
    const size_t swa_row_bytes, ckv_row_bytes, ik_row_bytes;
    const int chunk, ring_rows, max_compressed, block_stride;
    const Ds41Cut incoming, outgoing;
    const int index_group;
    int pf_window = 0;
    int sm_count = 1;
    int attn_splits = 0;
    int attn_split_cap = 0;
    size_t mhc_split_cap = 0;
    size_t main_split_cap = 0;
    size_t decode_keep_free = kDs41MinDecodeReserve;  // free bytes the decode keeps (the fit target, at least the floor)
    size_t max_layer_slot_bytes = 0;
    double last_relay_wait_us = 0.0;  // EMA of peer relay wait window during decode (us)
    double last_dspark_draft_us = 0.0;  // EMA of last-rank DSpark draft duration observed by peer ranks (us)
    double pcie_h2d_gbps = 0.0;       // startup-measured pinned host->device PCIe H2D link bandwidth (GB/s)
    double host_ddr_gbps = 0.0;       // startup-measured multi-threaded host DDR streaming read bandwidth (GB/s)
    double disk_gbps = 0.0;           // measured once per machine, like the two above
    std::string experts_file;         // a file that holds experts: what the disk speed is measured on
    size_t cpu_lane_scratch_bytes = 0;
    bool cpu_lane_calibrated = false;
    struct CpuLaneScratch {
        struct DedupSlice {
            int t0 = 0;
            size_t dmap_base = 0;
            Ds41VerifyDedupCounts dp{};
        };
        std::vector<int> miss_asg_ids, hit_uniq, async_promote;
        std::vector<int> gpu_asg_idx, gpu_req_ids, cpu_asg_idx, cpu_uniq_ids;
        std::vector<int> full_slots;
        std::vector<uint8_t> full_missed;
        std::vector<DedupSlice> dedup_slices;
        std::vector<std::vector<int>> asgs_of_u;
        std::vector<size_t> ram_u, disk_u, gpu_scr_u, cpu_ram_u, ready_u, batch_u, rem_disk_u;
        std::vector<int> counts;
        std::vector<uint8_t> disk_handled;
        std::vector<HostTierCpuAssignment> ram_asgs, miss_asgs;
    } cpu_lane_scratch;
    double drip_bw_bpus = 0.0;        // Fixed calibrated/fallback refill bandwidth (bytes/us)
    using PendingAsyncPromote = Ds41PendingAsyncPromote;
    std::vector<PendingAsyncPromote> pending_async_promotes;
    void drop_unresolved_async_promotes() noexcept {
        pending_async_promotes.erase(
            std::remove_if(pending_async_promotes.begin(), pending_async_promotes.end(),
                           [](const PendingAsyncPromote &c) { return c.defer_heat; }),
            pending_async_promotes.end());
    }
    bool force_borrow = false;  // tests (ds41_force_prefill_borrow)
    std::function<void()> first_token_hook;  // set_first_token_hook: streams the first token before the bank refill
    std::exception_ptr deferred_hook_error;  // generate_spec: raised once every rank has run the whole generation
    int force_temp_slots = 0;   // tests: temporary bank size (0 = kDs41TempBankSlots)
    int temp_bank_slots() const {
        return std::max(cfg.n_experts_used, force_temp_slots > 0 ? force_temp_slots : kDs41TempBankSlots);
    }
    uint32_t eos_id = 0, position = 0, pending_token = 0, generation_limit = 0;
    uint32_t swa_retained_from = 0;
    Ds41SwaPoints swa_points;                    // rows of recent prompt ends, for rewinds past the ring (#294)
    std::vector<std::vector<char>> swa_point_rows;  // per slot: rows x local layers; empty = the ring never wraps
    bool valid = true, ignore_eos = false, first_logits_ready = false, full_logits_ = false;
    std::atomic<bool> unusable{false};  // Unlike an invalid prefix, this also prevents restarting at position zero.
    void require_usable() const {
        if (unusable) throw std::runtime_error("deepseek41: cannot restart after a failed stream drain or split shutdown");
    }
    SamplingParams samp{};
    std::vector<uint32_t> generated;
    std::vector<uint32_t> cached_tokens;
    std::vector<ImageSpanKey> cached_images;
    std::vector<Ds41PendingImage> pending_images;
    std::vector<float> mm_img_host;
    Ds41Allocation engram_skip;
    size_t engram_skip_cap = 0;
    BankOwner &banks();  // every loan of the expert banks: it drops the decode graphs that hold their pointers
    std::unique_ptr<BankOwner> bank_owner;
    std::vector<float> host_logits;
    std::chrono::steady_clock::time_point prefill_done;
    uint64_t prefill_us = 0;
    spec::SpecCounters spec_count;
    spec::SpecRunner<spec::SpecRule> spec_runner;  // the decode step (spec_runner.hpp)
    struct StepOps;                                // ds41_cuda.cpp
    int default_suffix_draft = kDs41DefaultSuffixDraft;
    int spec_draft_limit = 0;
    int spec_suffix_limit = 0;
    int spec_reject_streak = 0;
    bool any_partial_experts = false;
    bool high_residency_experts = false;
    int dspark_max_slots = 0;
    int cluster_dspark_ring_cap = 0;
    float dspark_conf_env = -1.0f;
    bool dspark_probe_log = false;
    DsparkSpecPolicy dspark_policy{};
    bool has_fast_host_tier() const;
    void apply_dspark_conf(bool any_partial, bool log_threshold, bool fast_host_tier = false);
    SuffixCopy copy_idx{SuffixCopyOptions{4, 4, 64, 64}};
    bool ngram_draft = false;
    Ds41NgramDrafter ngram_spec;
    struct VerifyPending {
        bool active = false;
        uint32_t pos = 0;
        int n = 0;
        std::vector<uint32_t> tokens;
        std::vector<int32_t> history_before;
        std::vector<std::vector<int>> layer_routes;
    } verify_pending;
    bool verify_recording = false;
    size_t expert_bytes = 0;
    std::vector<size_t> layer_slot_bytes;
    std::vector<LayerBankBytes> layer_banks;
    std::vector<std::shared_ptr<const SizedSlots>> layer_sized;
    std::vector<int> layer_planned_slots;
    size_t planned_bank_bytes_for(size_t ll, int slots) const noexcept {
        if (slots <= 0) return 0u;
        if (ll < layer_banks.size() && layer_banks[ll].sized) return layer_banks[ll].at(slots);
        if (ll >= layer_slot_bytes.size()) return 0u;
        const size_t sb = layer_slot_bytes[ll];
        if (sb && size_t(slots) > std::numeric_limits<size_t>::max() / sb) return std::numeric_limits<size_t>::max();
        return sb * size_t(slots);
    }
    size_t mean_layer_slot_bytes(size_t ll) const noexcept {
        if (ll < layer_banks.size() && layer_banks[ll].banked()) return layer_banks[ll].mean(cfg.n_experts);
        return ll < layer_slot_bytes.size() ? layer_slot_bytes[ll] : 0u;
    }
    std::vector<Ds41ResSlotCache> res_slot_cache;
    Ds41PrefillSession pf_session;

    struct StreamFree { void operator()(cudaStream_t s) const { cudaStreamDestroy(s); } };
    struct EventFree { void operator()(cudaEvent_t e) const { cudaEventDestroy(e); } };
    struct BlasFree { void operator()(cublasHandle_t h) const { cublasDestroy(h); } };
    struct TiledExpertsGuard {
        bool active = false, on = false;
        void set(bool v);
        ~TiledExpertsGuard();
    } tiled_experts_guard;
    struct ExpertMtGuard {
        bool active = false;
        void enable();
        ~ExpertMtGuard();
    } expert_mt_guard;
    bool tiled_experts = false;
    std::unique_ptr<std::remove_pointer_t<cudaStream_t>, StreamFree> stream, miss_stream, mhc_stream;
    std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, EventFree> route_ev, cpu_x_ev, mhc_ready, mhc_done, pos_ev, peer_wait_ev;
    // Owned before `blas` so constructor exception unwind destroys `blas` before freeing its user workspace.
    Ds41Allocation blas_ws_owner;
    std::unique_ptr<std::remove_pointer_t<cublasHandle_t>, BlasFree> blas;
    static constexpr uint64_t kPreGraphKeyValid = 1ull;
    static constexpr uint64_t kPreGraphKeyIdxIq = 2ull;
    static constexpr uint64_t kPreGraphKeyCopyCpuX = 4ull;
    static constexpr int kPreGraphKeyIdxCapShift = 3;
    struct VerifyLayerGraphs {
        GraphSlot<uint64_t> pre[2];
    };
    struct DecodeLayerGraphs {
        GraphSlot<uint64_t> pre[2];
        GraphSlot<std::array<const void *, 6>, uint64_t> moe_hit;
        std::array<VerifyLayerGraphs, kDs41VerifyMax - 1> verify;
        template <class Fn>
        void for_each_slot(Fn &&fn) {
            fn(pre[0]);
            fn(pre[1]);
            fn(moe_hit);
            for (auto &vg : verify) {
                fn(vg.pre[0]);
                fn(vg.pre[1]);
            }
        }
    };
    std::vector<DecodeLayerGraphs> decode_graphs;
    PerLayerGraphRunner layer_graph_runner;
    bool fail_next_graph_capture = false;   // tests: inject one graph capture error to verify eager fallback
    bool pos_ev_pending = false;
    bool decode_graphs_disabled() const noexcept { return layer_graph_runner.disabled(); }
    void set_decode_graphs_disabled(bool v) {
        if (v) {
            (void) layer_graph_runner.invalidate_slots(
                s(),
                [this](auto &&fn) {
                    for (auto &dg : decode_graphs) dg.for_each_slot(fn);
                },
                "before disabling decode graphs");
        }
        layer_graph_runner.set_disabled(v);
    }
    // Precondition: caller has already drained streams (e.g. PerLayerGraphRunner::Hooks::on_disable or destructor).
    void clear_decode_graphs() noexcept {
        for (auto &dg : decode_graphs) dg = DecodeLayerGraphs{};
    }
    void clear_moe_decode_graphs() noexcept {
        (void) layer_graph_runner.invalidate_slots(
            s(),
            [this](auto &&fn) {
                for (auto &dg : decode_graphs) fn(dg.moe_hit);
            },
            "before clearing stale MoE decode graphs",
            /*force_drain=*/false,
            /*rethrow_on_fatal=*/false);
    }
    cudaStream_t s() const { return stream.get(); }
    bool drain_streams() noexcept;
    std::vector<Ds41Allocation> memory;
    std::vector<Ds41HostAllocation> host_memory;
    std::unique_ptr<KvMemory> kv_memory;
    Ds41Kv swa;
    std::vector<Ds41Kv> compressed;
    std::vector<float *> pending_values, pending_gates;
    std::vector<float *> verify_pending_v, verify_pending_g;
    std::vector<float *> verify_pending_snap_v, verify_pending_snap_g;
    std::vector<Ds41Layer> local;
    std::vector<std::unique_ptr<MappedGguf>> maps;
    size_t initial_host_avail = 0;
    Ds41HostTierPlan host_tier_plan{};
    size_t host_tier_min_blocks = 0;
    size_t host_tier_total_experts_b = 0;
    size_t host_tier_model_experts_b = 0;
    size_t host_tier_model_total_b = 0;
    size_t host_tier_vram_bank_b = 0;
    std::vector<int> layer_tier_per_chunk;
    int host_tier_min_viable_chunks = 0;
    int host_tier_target_chunks = 0;
    int host_tier_disjoint_holds_all = 0;
    int host_tier_inclusive_holds_all = 0;
    int host_tier_rebalance_steps = 0;
    int host_tier_rebalance_cooldown = 0;
    HostTierDecodeMissWindow decode_miss_window{};
    bool host_tier_fitted_once = false;
    Ds41HostTierBlock host_tier_reattach_block = Ds41HostTierBlock::None;
    bool host_tier_enabled_in_bank = false;
    bool host_tier_copy_back = false;
    bool host_tier_reserve_explicit = false;
    struct DecodeDiskMissGuard : HostTierDecodeMissWindow::Guard<HostExpertTier> {
        DecodeDiskMissGuard(Ds41Cuda *s, bool on) noexcept
            : Guard(s ? &s->decode_miss_window : nullptr, s ? s->host_tier.get() : nullptr,
                    on && s && s->host_tier_enabled_in_bank) {}
    };
    bool lent_retry_pending = false;
    std::atomic<bool> cluster_idle_pending{false};
    std::shared_ptr<std::atomic<bool>> host_tier_discard_pages = std::make_shared<std::atomic<bool>>(false);
    HostPinnedChunkTable host_tier_chunks;
    std::unique_ptr<HostExpertTier> host_tier;
    int host_tier_layer_max_miss(int local_layer) const;
    std::unique_ptr<HostTierCpuExec> cpu_exec;
    std::vector<HostTierCpuLayerDesc> layer_cpu_desc;
    std::vector<HostTierCpuTiming> layer_cpu_cost;
    std::vector<uint8_t> layer_cpu_eligible;
    static constexpr size_t kDs41ScrIdsCap = 4096;
    __half *pinned_cpu_x = nullptr;
    uint16_t *pinned_cpu_out = nullptr;
    int *pinned_cpu_asg = nullptr;
    int *pinned_scr_ids = nullptr;
    int *dev_scr_ids = nullptr;
    __nv_bfloat16 *cpu_out_dev_b = nullptr;
    int *cpu_asg_dev_ids = nullptr;
    std::vector<float> cpu_x_f32;
    bool cpu_lane_active(int local_layer) const {
        return cpu_exec && host_tier_enabled_in_bank && host_tier && host_tier->attached_chunks() > 0 &&
               local_layer >= 0 && size_t(local_layer) < layer_cpu_eligible.size() &&
               layer_cpu_eligible[size_t(local_layer)] != 0;
    }
    std::unique_ptr<MixedExpertCache> bank;
    cudaStream_t bank_miss_stream = nullptr;
    std::unique_ptr<Ds41PrefillWork> pf_work;
    std::unique_ptr<Ds41SuperPrefillWork> super_pf_work;
    Ds41NvmeRing pf_nvme_ring;
    Ds41RowReader embedding, engram;
    size_t engram_cache_bytes = 0;
    // Persistent single-thread async prefetcher for Engram rows on decode, verify, and prefill passes:
    // fetches layer 1 behind layer 0 and layer 14 behind layers 1..13. Destroyed before `engram`.
    class Ds41EngramPrefetcher {
    public:
        struct Task {
            int eidx = -1;
            const int64_t *rows = nullptr;
            size_t count = 0;
            float *dst = nullptr;  // nullptr => cache-only prefetch via reader_->prefetch_rows()
        };
        struct DrainGuard {
            Ds41EngramPrefetcher *pf = nullptr;
            DrainGuard() = default;
            explicit DrainGuard(Ds41EngramPrefetcher *p) noexcept : pf(p) {}
            DrainGuard(const DrainGuard &) = delete;
            DrainGuard &operator=(const DrainGuard &) = delete;
            ~DrainGuard() {
                if (pf) pf->drain();
            }
        };
        explicit Ds41EngramPrefetcher(const Ds41RowReader *reader) : reader_(reader) {
            worker_ = std::thread([this] { run_loop(); });
        }
        ~Ds41EngramPrefetcher() noexcept {
            cancel_.store(true, std::memory_order_release);
            {
                std::lock_guard<std::mutex> plk(pause_mu_);
                pause_cv_.notify_all();
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
                cv_work_.notify_one();
            }
            if (worker_.joinable()) worker_.join();
        }
        Ds41EngramPrefetcher(const Ds41EngramPrefetcher &) = delete;
        Ds41EngramPrefetcher &operator=(const Ds41EngramPrefetcher &) = delete;

        // Ref-counted RAII pause around HostTier NVMe reads so background random 4 KiB Engram prefetch
        // yields the SSD queue to sequential 13 MB expert waves and runs during NVMe-idle GPU windows.
        struct PauseGuard {
            Ds41EngramPrefetcher *pf = nullptr;
            PauseGuard() = default;
            explicit PauseGuard(Ds41EngramPrefetcher *p) noexcept { pause(p); }
            PauseGuard(const PauseGuard &) = delete;
            PauseGuard &operator=(const PauseGuard &) = delete;
            void pause(Ds41EngramPrefetcher *p) noexcept {
                if (pf == p) return;
                resume();
                if (p) {
                    pf = p;
                    pf->pause();
                }
            }
            void resume() noexcept {
                if (pf) {
                    pf->resume();
                    pf = nullptr;
                }
            }
            ~PauseGuard() noexcept { resume(); }
        };

        // Precondition: caller must not hold an active PauseGuard when calling start() or wait() while
        // a prior batch is still running (busy_ == true).
        void start(std::vector<Task> tasks, bool bf16_round) {
            if (tasks.empty()) return;
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&] { return !busy_; });
            done_.assign(tasks.size(), 0);
            tasks_ = std::move(tasks);
            bf16_round_ = bf16_round;
            cancel_.store(false, std::memory_order_release);
            err_ = nullptr;
            busy_ = true;
            ++gen_;
            cv_work_.notify_one();
        }

        bool is_done(int eidx) noexcept {
            std::lock_guard<std::mutex> lk(mu_);
            for (size_t i = 0; i < tasks_.size(); ++i) {
                if (tasks_[i].eidx == eidx) return !busy_ || i >= done_.size() || done_[i] != 0;
            }
            return true;
        }

        void wait(int eidx) {
            std::unique_lock<std::mutex> lk(mu_);
            size_t idx = tasks_.size();
            for (size_t i = 0; i < tasks_.size(); ++i) {
                if (tasks_[i].eidx == eidx) {
                    idx = i;
                    break;
                }
            }
            if (idx == tasks_.size()) return;
            cv_done_.wait(lk, [&] { return !busy_ || idx >= done_.size() || done_[idx] != 0; });
            if (err_) {
                auto e = err_;
                err_ = nullptr;
                std::rethrow_exception(e);
            }
        }

        void drain() noexcept {
            cancel_.store(true, std::memory_order_release);
            {
                std::lock_guard<std::mutex> plk(pause_mu_);
                pause_cv_.notify_all();
            }
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&] { return !busy_; });
            tasks_.clear();
            done_.clear();
            err_ = nullptr;
        }

    private:
        friend struct PauseGuard;
        void pause() noexcept {
            std::lock_guard<std::mutex> lk(pause_mu_);
            ++pause_count_;
            paused_flag_.store(true, std::memory_order_release);
        }
        void resume() noexcept {
            std::lock_guard<std::mutex> lk(pause_mu_);
            if (pause_count_ > 0 && --pause_count_ == 0) {
                paused_flag_.store(false, std::memory_order_release);
                pause_cv_.notify_all();
            }
        }
        void wait_if_paused() noexcept {
            if (!paused_flag_.load(std::memory_order_acquire) || cancel_.load(std::memory_order_acquire)) return;
            std::unique_lock<std::mutex> lk(pause_mu_);
            pause_cv_.wait(lk, [&] { return pause_count_ == 0 || cancel_.load(std::memory_order_acquire); });
        }

        void run_loop() {
            uint64_t seen = 0;
            for (;;) {
                size_t n_tasks = 0;
                bool bf16 = false;
                {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_work_.wait(lk, [&] { return stop_ || gen_ != seen; });
                    if (stop_) return;
                    seen = gen_;
                    n_tasks = tasks_.size();
                    bf16 = bf16_round_;
                }
                // `tasks_` is immutable while `busy_ == true` (start()/drain() wait for `!busy_`).
                for (size_t i = 0; i < n_tasks; ++i) {
                    std::exception_ptr e;
                    if (!cancel_.load(std::memory_order_acquire)) {
                        try {
                            if (tasks_[i].dst) {
                                reader_->gather_f32(tasks_[i].rows, tasks_[i].count, tasks_[i].dst, bf16);
                            } else {
                                reader_->prefetch_rows(tasks_[i].rows, tasks_[i].count, &cancel_,
                                                       [this]() { wait_if_paused(); });
                            }
                        } catch (...) {
                            e = std::current_exception();
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        if (e && !err_) err_ = e;
                        if (i < done_.size()) done_[i] = 1;
                        if (i + 1 == n_tasks) busy_ = false;
                    }
                    cv_done_.notify_all();
                }
                if (n_tasks == 0) {
                    std::lock_guard<std::mutex> lk(mu_);
                    busy_ = false;
                    cv_done_.notify_all();
                }
            }
        }

        const Ds41RowReader *reader_ = nullptr;
        std::mutex mu_;
        std::condition_variable cv_work_, cv_done_;
        std::mutex pause_mu_;
        std::condition_variable pause_cv_;
        int pause_count_ = 0;
        std::atomic<bool> paused_flag_{false};
        std::vector<Task> tasks_;
        std::vector<uint8_t> done_;
        bool bf16_round_ = false;
        bool busy_ = false;
        bool stop_ = false;
        std::atomic<bool> cancel_{false};
        uint64_t gen_ = 0;
        std::exception_ptr err_;
        std::thread worker_;
    };
    std::unique_ptr<Ds41EngramPrefetcher> engram_prefetch;
    // Destroyed before embedding, kv_memory, and stream (holds references to embedding and kv_memory).
    std::unique_ptr<Ds41Dspark> dspark;
    std::unique_ptr<GumbelGpuSampler> gumbel_sampler;
    std::vector<int32_t> history;
    std::vector<float> host_rows;
    StagedBlock<float> row_stage;  // embedding / Engram rows on their way to the card
    std::vector<int> host_experts;
    std::vector<int> host_slots;
    Ds41Prof prof;
    Ds41TierLog tier_log;
    Ds41RouteTrace route_trace;
    bool cluster_route_trace_prefill = false;  // rank-agreed at init so split ranks never diverge on YOCO relay shape

    Ds41Matrix head;
    const float *final_norm = nullptr, *window_freq = nullptr, *compressed_freq = nullptr;
    float *h, *pre, *post, *comb, *mix, *x, *y;
    float *qr, *q, *kv, *attended, *o_mid, *group_input, *group_output;
    float *engram_input = nullptr, *engram_output = nullptr;
    float *latent, *comp_values, *comp_gates, *ik, *iq, *iw, *index_scores, *block_max;
    float *route_scores, *route_weights, *shared, *gate_f, *up_f, *act_f, *down_f, *scores = nullptr;
    float *attn_split_buf = nullptr, *mhc_split_buf = nullptr, *main_split_buf = nullptr;
    int *expert_ids, *decode_asg_ids = nullptr, *topk_ids, *topk_counts, *next_token, *d_pos = nullptr;
    int *verify_dmap = nullptr;
    const int *o_group_ids = nullptr;
    std::array<const int *, kDs41VerifyMax + 1> o_group_dmaps{};
    int *pinned_experts = nullptr, *pinned_slots = nullptr, *pinned_asg = nullptr, *pinned_pos = nullptr;
    int *pinned_dmap = nullptr, *next_tokens_host = nullptr;
    float *pinned_embed = nullptr, *pinned_engram = nullptr;
    uint8_t *candidates;
    __half *input_half, *dequant_half, *expert_input, *expert_act;
    size_t input_half_elems = 0;
    size_t dequant_half_elems = 0;
    const void *dequant_owner = nullptr;
    std::unique_ptr<tqllm_cuda::Int8Gemm> i8_gemm;
    float *i8_sw = nullptr;
    float *i8_ext_sx = nullptr;
    float *i8_ext_sx2 = nullptr;
    size_t i8_max_w = 0, i8_ext_sx_cap = 0;
    int i8_max_rows = 0;
    __nv_bfloat16 *gate_b, *up_b, *down_b, *decode_tmp_b = nullptr;
    void *a8_dense_ws = nullptr;
    size_t a8_dense_ws_bytes = 0;
    void *a8_shared_act_buf = nullptr;
    size_t a8_shared_act_bytes = 0;
    std::vector<Mat> moe_a8_in_desc;
    std::vector<std::vector<char>> shared_gate_a8_key, shared_up_a8_key;
    const WeightFormat *a8_exp_fmt = nullptr;
    void *a8_exp_act_ws = nullptr;
    size_t a8_exp_act_ws_bytes = 0;
    void *a8_exp_extra_ws = nullptr;
    size_t a8_exp_extra_ws_bytes = 0;
    static void *a8_ws_or_null(void *ws, size_t cap, size_t need, cudaStream_t stream) {
        return tqllm::a8_ws_or_null(ws, cap, need, stream, "deepseek41");
    }
    const WeightFormat *oa_grouped_a8_fmt(const Ds41Layer &w, int n = 1) const {
        if (cfg.o_groups <= 1 || int(w.oa.groups.size()) != cfg.o_groups || n <= 0) return nullptr;
        const WeightFormat *fmt = w.oa.groups[0].fmt;
        return (fmt && fmt->has_a8() && n <= fmt->max_matvec_cols() &&
                fmt->grouped_slices_a8_supported(w.oa.groups.data(), cfg.o_groups))
                   ? fmt
                   : nullptr;
    }
    bool a8_exp_ws_fits(int n) const {
        const auto need = tqllm::a8_expert_ws_need(a8_exp_fmt, a8_exp_fmt, cfg.hidden, cfg.ff_exp,
                                                   {nullptr, nullptr, nullptr, n, cfg.n_experts_used}, /*paired=*/true);
        return a8_ws_fits(a8_exp_act_ws, a8_exp_act_ws_bytes, need.act) &&
               a8_ws_fits(a8_exp_extra_ws, a8_exp_extra_ws_bytes, need.extra);
    }
    A8Act pre_shared_moe_a8(int local_layer, int n) const noexcept {
        if (!a8_shared_act_buf || n <= 0 || local_layer < 0 ||
            size_t(local_layer) >= local.size() || !local[size_t(local_layer)].shared_gu_uses_moe_a8 ||
            size_t(local_layer) >= moe_a8_in_desc.size() || !moe_a8_in_desc[size_t(local_layer)].meta)
            return {};
        const Mat &desc = moe_a8_in_desc[size_t(local_layer)];
        const size_t sb = desc.fmt->a8_act_bytes(cfg.hidden, n);
        return (sb > 0 && sb <= a8_shared_act_bytes) ? desc.fmt->a8_act_view(a8_shared_act_buf, cfg.hidden, n) : A8Act{};
    }

    void *allocate(size_t bytes);
    void *allocate_host(size_t bytes);
    template <class T = float> T *alloc(size_t count) { return static_cast<T *>(allocate(count * sizeof(T))); }
    template <class T = float> T *alloc_host(size_t count) { return static_cast<T *>(allocate_host(count * sizeof(T))); }
    const void *upload(const void *src, size_t bytes);
    void load_weights(const GgufFile &g);
    void setup_experts(const GgufFile &g, size_t budget, size_t keep_free);
    void finalize_a8_workspaces(const std::vector<const WeightFormat *> &exp_fmts);
    void calibrate_cpu_lane_once();
    bool model_exceeds_host_ram() const {
        const size_t ram_b = host_ram_bytes();
        return ram_b > 0 && std::max(host_tier_model_experts_b, host_tier_model_total_b) > ram_b;
    }
    size_t host_tier_vram_keep_bytes() const noexcept;
    void detach_host_tier_from_bank(const char *what);
    bool apply_host_tier_bank_policy(int attached, Ds41HostTierMode *mode_out = nullptr);
    void fit_host_tier(size_t extra_host_need = 0, bool allow_reattach = true, int max_chunks_override = -1);
    void fit_host_tier_for_request(size_t extra_host_need = 0);
    void rebalance_host_tier_across_ranks();
    bool host_tier_can_attach_now() const noexcept;
    bool has_actionable_idle_work(bool include_refill = true) const noexcept;
    void notify_memory_released(bool freed_resource = true) noexcept;
    void sync_idle_pending(bool include_refill = true) noexcept;
    void finish_request_idle() noexcept;
    void fail_split_idle() noexcept;
    size_t current_peer_drip_budget() const;
    void shrink_host_rows();
    Ds41WorkShape work_shape() const;
    int request_cand_stride(size_t absolute_end) const {
        return ds41_prefill_candidate_stride(block_stride, cfg.candidate_block_size, absolute_end);
    }
    bool prefill_work_fits(int win_cap, int cand_stride) const {
        if (!pf_work || pf_work->win_cap < win_cap) return false;
        const int need_slots = bank ? std::max(bank->slots(), bank->transient_scratch_slots()) : 0;
        if (pf_work->max_slots < need_slots) return false;
        if (!cand_stride) return true;
        return pf_work->cand && pf_work->cand_bytes >= size_t(win_cap) * size_t(cand_stride);
    }
    size_t work_bytes_for(int w, int cand_stride = -1) const;
    void plan_layer_major(size_t keep_free);
    Ds41PrefillWork &ensure_prefill_work(int win_cap, int cand_stride);
    uint64_t pf_nvme_ring_plan_bytes() const noexcept;
    bool ensure_pf_nvme_ring(int scr_half, size_t extra_host_reserve = 0) noexcept;
    Ds41PrefillBorrow acquire_prefill_work(int win_cap, int cand_stride, size_t extra_dev_bytes = 0,
                                           size_t extra_host_reserve = 0);
    int prepare_super_prefill(int total, int win_cap, int cand_stride, Ds41PrefillBorrow &borrow,
                              bool keep_dspark_last_win, int max_end_pos = 0);
    void release_prefill_borrow(Ds41PrefillBorrow &borrow, bool allow_refill);
    void finish_peer_prefill_borrow(Ds41PrefillBorrow &borrow);
    void seed_refill(int l, const std::vector<int> &experts);  // load the hottest now, queue the rest (drip_refill)
    void fail_prefill_setup(Ds41PrefillBorrow &borrow);
    bool host_tier_ram_only_refill() const noexcept {
        return host_tier_enabled_in_bank && host_tier && host_tier->frequency_admission();
    }
    int drip_refill_quietly(size_t budget);
    void flush_deferred_async_promotes();
    void run_peer_wait_work() {
        drip_refill_quietly(current_peer_drip_budget());
        flush_deferred_async_promotes();
    }
    void release_mm_img_host() noexcept {
        if (!pf_session.active && pending_images.empty()) {
            const bool had_buf = mm_img_host.capacity() > 0;
            if (had_buf) std::vector<float>().swap(mm_img_host);
            if (had_buf || host_tier_reattach_block == Ds41HostTierBlock::Ram)
                notify_memory_released(/*freed_resource=*/had_buf);
        }
    }
    void clear_session_state() noexcept {
        cached_tokens.clear();
        cached_images.clear();
        swa_points.clear();
        pending_images.clear();
        pending_async_promotes.clear();
        release_mm_img_host();
    }
    bool prefill_step(bool defer_hook_error);  // spec_prefill_step; generate_spec defers a first-token hook error
    size_t engram_pin_toks() const noexcept { return size_t(std::max(chunk, kDs41VerifyMax)); }
    bool use_layer_major(size_t n) const { return n > size_t(chunk) && pf_window >= 2 * chunk; }
    void allocate_state();
    bool dequant_once(const Mat &w);
    Ds41DenseI8Path dense_i8_path(const Mat &w) const noexcept;
    bool dense_i8_eligible(const Mat &w) const noexcept;
    bool dense_i8_ready(const Mat &w, int n) const noexcept;
    bool oa_grouped_i8_eligible(const Ds41Layer &lw, int *out_min_n = nullptr, int *out_max_mv = nullptr) const noexcept;
    bool dequant_to_i8(const Mat &w, int8_t *w8_dst, float *sw_dst);
    void gemm_i8_to_f32(const int8_t *w8, const int8_t *x8, int rows, int cols, int n,
                        float *out, const float *sw, const float *sx);
    bool project_i8_prequant(const Mat &w, Ds41I8Mat w_i8,
                             const float *input_f32, const __half *input_h, float *output, int n,
                             const int8_t *pre_x8 = nullptr, const float *pre_sx = nullptr);
    bool project_i8_on_the_fly(const Mat &w, const float *input_f32, const __half *input_h, float *output, int n,
                               const int8_t *pre_x8 = nullptr, const float *pre_sx = nullptr);
    void project_with_dequant(const Mat &w, const float *input, float *output, int n, bool already_dequantized,
                              const A8Act *shared_a8 = nullptr);
    void project_with_half_in(const Mat &w, const float *input_f32, const __half *input_h, float *output, int n);
    void project_with_half_weights(const Mat &w, const __half *w_h, const float *input, float *output, int n);
    void project(const Mat &w, const float *input, float *output, int n, const A8Act *shared_a8 = nullptr);
    void project_half(const Mat &w, const float *input_f32, const __half *input_h, float *output);
    void project_pair_half(const Mat &a, const Mat &b, const float *input_f32, const __half *input_h,
                           float *out_a, float *out_b);
    void prepare_into(const Ds41Mhc &w, const float *h_in, float *pre_io, float *x_out, float *mix_out,
                      float *post_out, float *comb_out, int n, bool overlap = false, __half *x_h_out = nullptr,
                      double *h_ss_buf = nullptr);
    void prepare_at(const Ds41Mhc &w, const float *h_in, float *pre_io, float *post_out, float *comb_out, int n);
    void compress_into(const Ds41Layer &w, int layer, const float *freq, int pos, int n,
                       const float *x_in, float *vals, float *gates, float *lat, float *ik_out,
                       const __half *x_in_h = nullptr, const int *pos_dev = nullptr);
    void compress(const Ds41Layer &w, int layer, const float *freq, int pos, int n,
                  const __half *x_in_h = nullptr, const int *pos_dev = nullptr);
    void index_select_window(const Ds41Layer &w, int layer, const float *freq, int wpos, int n,
                             const float *x_in, const float *qr_in, float *iw_out,
                             int *tk_ids, int *tk_counts, uint8_t *cand, int cand_stride,
                             const __half *x_in_h = nullptr, const int *pos_dev = nullptr, int max_valid_cap = 0,
                             const Ds41IndexScratch *pf_idx = nullptr);
    void attention_output_at(const Ds41Layer &w, const float *freq, int pos, int n,
                             float *att, float *mid, float *gin, float *gout, float *y_out,
                             const __half *const *oa_dq = nullptr, const __half *ob_dq = nullptr,
                             bool oa_dq_contiguous = false, const int *pos_dev = nullptr,
                             bool att_is_half_fp8 = false,
                             Ds41I8Mat oa_i8 = {}, Ds41I8Mat ob_i8 = {});
    void hc_post_window(const float *y_in, float *h_io, const float *post_in, const float *comb_in, int n);
    void attention(const Ds41Layer &w, int layer, int pos, int n, const __half *x_h = nullptr,
                   const int *pos_dev = nullptr, int idx_cap = 0);
    std::vector<int64_t> advance_engram_hashes(const uint32_t *ids, int n, const uint8_t *is_image = nullptr);
    uint8_t *ensure_engram_skip(size_t n);
    bool build_window_image_mask(const std::vector<Ds41PendingImage> &imgs, int wpos, int n,
                                 std::vector<uint8_t> &mask) const;
    void inject_window_image_embeddings(const std::vector<Ds41PendingImage> &imgs, int wpos, int n, float *dst_rows);
    void decode_shared_expert(const Ds41Layer &w, int layer, const __half *xh);
    void verify_shared_expert(const Ds41Layer &w, int layer, int n, const __half *xh);
    void partition_decode_slots(const std::vector<int> &slots, const std::vector<uint8_t> &missed,
                                int *slot_buf, int *asg_buf, int &n_hit, int &n_miss) const;
    void project_experts(int local_layer, const Mat &g, const Mat &u, const Mat &d,
                         const float *x_f32, const __half *xh,
                         const int *slot_ids, int n, int topk, float limit, __nv_bfloat16 *out_b,
                         const A8Act *pre_shared = nullptr);
    void project_experts_a8(int local_layer, const Mat &g, const Mat &u, const Mat &d,
                            const float *x_f32, const A8ExpertRoutes &routes, int act_rows,
                            float limit, __nv_bfloat16 *out_b, const A8Act *pre_shared = nullptr,
                            const int *host_counts = nullptr);
    static bool has_a8_experts(const Mat &g, const Mat &u, const Mat &d) noexcept {
        return g.fmt && u.fmt && d.fmt && g.fmt == u.fmt && g.fmt->has_expert_a8() && d.fmt->has_expert_a8();
    }
    Ds41VerifyDedupCounts upload_a8_verify_dedup(const int *slots, const uint8_t *missed, int n);
    void project_a8_verify_phase(int local_layer, const Mat &g, const Mat &u, const Mat &d, int n,
                                 float limit, const A8Act *pre_shared, const Ds41VerifyDedupCounts &dp, bool miss_phase);
    void run_verify_a8_dedup(int local_layer, const Mat &g, const Mat &u, const Mat &d,
                             const std::vector<int> &slots, int n, float limit);
    bool can_stage_cpu_x(int local_layer, int n) const noexcept {
        return pinned_cpu_x && cpu_x_ev && cpu_lane_active(local_layer) &&
               n > 0 && n <= std::min(chunk, HostTierCpuExec::kMaxTokens);
    }
    void stage_moe_route_d2h(const __half *xh, int n, bool copy_cpu_x);
    bool run_graphed_layer_pre(const Ds41Layer &w, int layer, int pos, int n);
    bool can_graph_oa(const Ds41Layer &w, int n, const int *group_map) const;
    bool can_graph_decode_layer(const Ds41Layer &w, int layer, int pos) const;
    bool can_graph_verify_layer(const Ds41Layer &w, int layer, int pos, int n) const;
    void forward_decode_layer_graphed(const Ds41Layer &w, int layer, int pos);
    void forward_verify_layer_graphed(const Ds41Layer &w, int layer, int pos, int n);
    void moe(const Ds41Layer &w, int layer, int pos, int n, bool is_prefill, const __half *x_h = nullptr);
    void seed_route_trace(uint32_t pos) noexcept;
    std::vector<int> prepare_traced_experts(int layer, int pos, const std::vector<int> &ids, bool is_prefill,
                                            int n_tokens = 1, bool defer_heat = false);
    void trace_unbanked_layer(int layer, int pos, int n, const int *device_ids, bool is_prefill) noexcept;
    void trace_prefill_layer(int layer, int pos, int n, const std::vector<int> &ids,
                             const ExpertCacheStats &before) noexcept;
    void relay_buffers(const Ds41Cut &cut, bool send, int pos, int n,
                       float *h_buf, float *pre_buf, int *tk_counts, int *tk_ids, uint8_t *cand, int cand_stride);
    void relay_ckv_only(const Ds41Cut &cut, bool send, int pos, int n) {
        relay_buffers(cut, send, pos, n, nullptr, nullptr, nullptr, nullptr, nullptr, 0);
    }
    Ds41YocoPlan plan_yoco(int end_pos) const {
        return ds41_plan_yoco_prefill(cfg.n_layer, cfg.kv_src_of, cfg.engram_layers, cfg.sliding_window, end_pos,
                                      Ds41SwaPoints::rows(cfg.sliding_window, compress_align()),
                                      cluster_dspark_ring_cap, !cluster_route_trace_prefill);
    }
    void relay(const Ds41Cut &cut, bool send, int pos, int n);
    // client: the request's sampling (spec_* path); otherwise the greedy argmax of step() / Model::generate
    uint32_t pick_next_token(uint32_t token_pos, bool need_logits_on_rank0, bool client);
    void forward_verify(const uint32_t *ids, int pos, int n, uint32_t *next_out, bool client);
    void commit_verify(int k);
    void run_verify_moe(const Ds41Layer &w, int layer, int pos, int n, const __half *x_h);
    void run_verify_moe_routed(const Ds41Layer &w, int layer, int pos, int n, const __half *xh,
                               const float *shared_output, bool do_hc_post, bool cpu_x_staged);
    void run_verify_dedup_phase(const Mat &g, const Mat &u, const Mat &d, const __half *xh,
                                const int *d_gu, const int *d_dn, int grp_off, int grp_cnt,
                                int asg_off, int asg_cnt, float limit, __nv_bfloat16 *out_down_b = nullptr);
    bool run_moe_cpu_lane(int local_layer, int layer, int n, const __half *xh,
                          const std::vector<int> &req_ids, float limit,
                          const float *shared_output, bool defer_heat, bool do_hc_post,
                          bool cpu_x_staged, bool is_prefill_chunk = false);
    uint32_t forward(const uint32_t *ids, int pos, int n, bool sample, float *capture = nullptr,
                     bool is_prefill = false, bool need_logits_on_rank0 = true, bool client = false);
    uint32_t prefill_layer_major_window(const uint32_t *ids, int wpos, int n, int widx, bool do_sample,
                                        uint32_t cached, uint32_t full_total, Ds41PrefillWork &pf,
                                        Ds41PrefillBorrow &borrow);
    uint32_t prefill_layer_major_super(const uint32_t *ids, int wpos, int total, bool do_sample,
                                       uint32_t cached, uint32_t full_total, Ds41PrefillWork &pf,
                                       Ds41SuperPrefillWork &sp, Ds41PrefillBorrow &borrow);
    void prefill_layer_major(const uint32_t *ids, int pos, int total);
    uint32_t prefill_chunk(const uint32_t *ids, int index, int pos, int n, bool sample, bool need_logits_on_rank0 = true,
                           bool client = false);
    void finish_prefill_cancel(bool broadcast);
    uint32_t compute_resume(const std::vector<uint32_t> &ids, const std::vector<ImageSpanKey> &cur_imgs = {}) const;
    void record_cached(const uint32_t *ids, uint32_t pos, int n, uint32_t min_swa_retained = 0);
    uint32_t compress_align() const;
    void save_swa_point(uint32_t end);
    void restore_swa_point(uint32_t resume);
    void copy_swa_rows(char *point, uint32_t from, uint32_t end, bool to_host);
    void lap(Ds41Prof::Phase phase);
    ExpertCacheStats cache_stats() const { return bank ? bank->stats() : ExpertCacheStats{}; }
    void validate(const uint32_t *ids, uint32_t pos, size_t n) const;
};

// Symmetric 1-byte cancel gate shared by forward() and prefill_layer_major_window().
struct Ds41CancelGate {
    TpComm *tp = nullptr;
    bool enabled = false;
    bool sent = false;
    bool broadcast = false;
    void check();
    void commit();
    void follow();
};

}  // namespace tqllm
