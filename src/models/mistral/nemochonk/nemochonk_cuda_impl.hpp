#pragma once
// Internal CUDA engine state for NemoChonk (not part of the public header surface).
#include "bank_owner.hpp"
#include "device_free.hpp"
#include "device_free_cuda.hpp"
#include "host_pinned_chunk_cuda.hpp"
#include "host_staging.hpp"
#include "engine.hpp"
#include "fp8_gemm.cuh"
#include "gguf_mapped.hpp"
#include "graph_runner.hpp"
#include "gumbel_gpu.hpp"
#include "host_expert_tier.hpp"
#include "host_tier_cpu_exec.hpp"
#include "image_cache_key.hpp"
#include "int8_gemm.cuh"
#include "kv_store.hpp"
#include "moe_dump.hpp"
#include "nemochonk_cuda.hpp"
#include "nemochonk_host_tier_split.hpp"
#include "nemochonk_plan.hpp"
#include "os_file.hpp"
#include "spec_runner.hpp"
#include "suffix_copy.hpp"
#include "token_sampling.hpp"
#include "tq3_expert_cache.hpp"

#include <cublas_v2.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tqllm {

inline constexpr int kNemoChonkIdxChunk = 32;  // max rows in dsa_idx_scores (caps 400K scratch to 51 MiB)
inline constexpr int kNemoChonkVerifyMax = 8;
inline constexpr size_t kNemoChonkMinDecodeReserve = size_t(384) << 20;

void nemochonk_check(cudaError_t status, const char * what);

struct NemoChonkDeviceFree {
    void operator()(void * p) const { cudaFree(p); }
};
struct NemoChonkAsyncFree {
    cudaStream_t stream = nullptr;
    void operator()(void * p) const noexcept {
        if (!p) return;
        if (stream && cudaFreeAsync(p, stream) == cudaSuccess) return;
        (void)cudaGetLastError();
        (void)cudaFree(p);
    }
};
struct NemoChonkHostFree {
    void operator()(void * p) const { cudaFreeHost(p); }
};
struct NemoChonkScopedDevice {
    int prev = -1;
    bool switched = false;
    explicit NemoChonkScopedDevice(int target) noexcept {
        if (target < 0) return;
        if (cudaGetDevice(&prev) == cudaSuccess && prev != target) {
            if (cudaSetDevice(target) == cudaSuccess) switched = true;
            else (void)cudaGetLastError();
        }
    }
    ~NemoChonkScopedDevice() noexcept {
        if (switched && prev >= 0 && cudaSetDevice(prev) != cudaSuccess) (void)cudaGetLastError();
    }
    NemoChonkScopedDevice(const NemoChonkScopedDevice &) = delete;
    NemoChonkScopedDevice & operator=(const NemoChonkScopedDevice &) = delete;
};
struct NemoChonkSlotPlanGuard {
    MixedExpertCache & bank;
    int layer;
    int cap;
    NemoChonkSlotPlanGuard(MixedExpertCache & b, int l) : bank(b), layer(l), cap(b.plan_slots(l)) {}
    ~NemoChonkSlotPlanGuard() noexcept {
        if (!bank.bank_ready(layer)) bank.unplan_slots(layer);
    }
    NemoChonkSlotPlanGuard(const NemoChonkSlotPlanGuard &) = delete;
    NemoChonkSlotPlanGuard & operator=(const NemoChonkSlotPlanGuard &) = delete;
};
using NemoChonkAlloc = std::unique_ptr<void, NemoChonkDeviceFree>;
using NemoChonkAsyncAlloc = std::unique_ptr<void, NemoChonkAsyncFree>;
using NemoChonkHostAlloc = std::unique_ptr<void, NemoChonkHostFree>;

// Bounded 2-slot pinned host double-buffer for async H2D weight uploads.
// Fences each slot so temporary std::vector source buffers
// can be reused/freed immediately after memcpy into the active pinned slot.
struct NemoChonkPinnedDoubleBuffer {
    NemoChonkStagingCursor cursor;
    std::array<StagedBlock<char>, 2> slots;
    cudaStream_t stream = nullptr;
    uint64_t flush_count = 0;
    uint64_t wait_count = 0;

    bool init(cudaStream_t st, size_t slot_bytes = size_t(64) << 20, size_t align = 256) {
        release();
        stream = st;
        cursor = NemoChonkStagingCursor(slot_bytes, align);
        for (auto & b : slots)
            if (!b.try_take(cursor.slot_cap)) { release(); return false; }
        return true;
    }

    bool active() const noexcept {
        return slots[0].host && slots[1].host && stream != nullptr;
    }

    void stage_copy(void * dst_dev, const void * src_host, size_t bytes) {
        if (!bytes) return;
        if (!active()) {
            nemochonk_check(cudaMemcpyAsync(dst_dev, src_host, bytes, cudaMemcpyHostToDevice, stream), "uploading weights");
            nemochonk_check(cudaStreamSynchronize(stream), "waiting for weight upload");
            return;
        }
        auto * dst = static_cast<char *>(dst_dev);
        const auto * src = static_cast<const char *>(src_host);
        size_t rem = bytes;
        while (rem > 0) {
            const NemoChonkStagingStep step = cursor.next_slice(rem);
            if (step.flush_slot >= 0) {
                slots[size_t(step.flush_slot)].copied.record(stream, "nemochonk: weight upload");
                ++flush_count;
            }
            if (step.wait_slot >= 0) {
                slots[size_t(step.wait_slot)].copied.wait("nemochonk: weight upload");
                ++wait_count;
            }
            char * pinned = slots[size_t(step.write_slot)].host.data() + step.slot_offset;
            std::memcpy(pinned, src, step.take_bytes);
            nemochonk_check(cudaMemcpyAsync(dst, pinned, step.take_bytes, cudaMemcpyHostToDevice, stream),
                            "uploading staged weights");
            src += step.take_bytes;
            dst += step.take_bytes;
            rem -= step.take_bytes;
        }
    }

    void flush() {
        if (stream && cursor.any_in_flight()) {
            nemochonk_check(cudaStreamSynchronize(stream), "flushing staged weight uploads");
        }
        cursor.reset();
    }

    void release() noexcept {
        if (stream && cursor.any_in_flight()) {
            (void)cudaStreamSynchronize(stream);
        }
        cursor.reset();
        for (auto & b : slots) b.reset();
        stream = nullptr;
    }

    ~NemoChonkPinnedDoubleBuffer() { release(); }
};

inline size_t gdp_verify_snapshot_bytes_per_layer(const NemoChonkConfig & cfg) {
    return nemochonk_gdp_verify_snapshot_bytes(cfg, kNemoChonkVerifyMax);
}

struct NemoChonkKv {
    NemoChonkKv() = default;
    ~NemoChonkKv() noexcept { reset(); }
    NemoChonkKv(const NemoChonkKv &) = delete;
    NemoChonkKv & operator=(const NemoChonkKv &) = delete;

    std::unique_ptr<KvPool> pool;
    std::unique_ptr<KvStore> store;
    // Optional CUDA VMM lazy-growing mode (active when capacity > init_rows and KvMemory::granule() > 0):
    // reserves contiguous full-capacity VA per (layer, side) so attention pointers stay fixed forever while
    // mapping physical device granules on demand and unmapping on reset so expert banks reuse spare VRAM.
    KvMemory * vmm_mem = nullptr;
    int vmm_layers = 0;
    int vmm_max_rows = 0;
    int vmm_init_rows = 0;
    size_t vmm_gran = 0;
    size_t vmm_row[2] = {0, 0};
    size_t vmm_total_grans[2] = {0, 0};
    size_t vmm_mapped_grans[2] = {0, 0};
    std::vector<void *> vmm_base;

    size_t grans_for(int side, size_t rows) const noexcept;
    void init(KvMemory & mem, int layers, int rows, size_t key_row, size_t value_row = 0, int init_rows = 0);
    void reset() noexcept;
    bool lazy() const noexcept { return vmm_mem != nullptr; }
    void * base(int layer, bool key) const;
    size_t mapped_bytes() const noexcept;
    size_t full_bytes() const noexcept;
    size_t bytes_needed_for(int end_rows) const noexcept;
    bool can_shrink_to(int keep_rows) const noexcept;
    void unmap_above(size_t target_g0, size_t target_g1) noexcept;
    void ensure_mapped(int end_rows);
    size_t shrink_to_rows(int keep_rows) noexcept;
};

// Lightweight host-side mapped/streaming row reader for token_embd.weight (supports GGUF and HF safetensors).
class NemoChonkEmbedReader {
public:
    void open(const GgufFile & g, const std::string & name);
    void gather_f32(const uint32_t * ids, size_t n, float * dst) const;
    size_t host_bytes() const noexcept { return tensor_bytes_; }

private:
    std::string path_;
    std::unique_ptr<MappedGguf> map_;
    const char * mapped_base_ = nullptr;
    std::shared_ptr<os::ReadFile> file_;
    uint32_t type_ = 0;
    uint64_t offset_ = 0;
    size_t tensor_bytes_ = 0;
    size_t vocab_ = 0;
    size_t hidden_ = 0;
    size_t row_bytes_ = 0;
    std::function<void(const std::vector<uint64_t> &, float *)> gather_fn_;
    std::vector<float> fallback_f32_;
    mutable std::vector<char> raw_buf_;
};

struct NemoChonkLayer {
    bool is_gdp = false;
    bool has_dense_ffn = false;
    bool has_moe = false;
    int moe_idx = -1;   // index into MixedExpertCache / HostExpertTier, or -1
    int gdp_idx = -1;   // index into gdp_states, or -1
    int attn_idx = -1;  // index into attn_caches, or -1

    // Common wide-residual + attn norm
    const float * attn_norm = nullptr;
    const float * hc_attn_read = nullptr;
    const float * hc_attn_write = nullptr;
    const float * hc_attn_mix = nullptr;

    // Mixer projections (GDP or DSA-MQA) + optional row-fused super-matrices (BF16/F16/F32/Q8_0/IQ4_NL/Q6_K/FITQ2)
    Mat wq{}, wk{}, wv{}, wo{};
    Mat gdp_fused{};       // [q_dim + k_dim + v_dim + inner + H_gdp + R*H_gdp, hidden]
    Mat gdp_qkvg_fused{};  // 4-way FITQ 2.0 fallback: [q_dim + k_dim + v_dim + inner, hidden]
    Mat gdp_qk_fused{};    // 2-way fallback: [q_dim + k_dim, hidden]
    Mat gdp_v_fused{};   // 4-way fallback: [v_dim + inner + H_gdp + R*H_gdp, hidden]
    Mat gdp_vg_fused{};  // 2-way mixed-type fallback: [v_dim + inner, hidden] (e.g. IQ4_NL attn_v + attn_gate)
    Mat gdp_ab_fused{};  // 2-way mixed-type fallback: [H_gdp + R*H_gdp, hidden] (e.g. BF16 ssm_alpha + ssm_beta)
    Mat dsa_fused{};     // [n_head*D + D + D + idx_dim + idx_n_head, hidden]
    Mat dsa_qkv_fused{}; // 3-way mixed-type fallback: [n_head*D + D + D, hidden] (e.g. EXL3 Q+K+V)
    Mat dsa_idx_fused{}; // 2-way mixed-type fallback: [idx_dim + idx_n_head, hidden] (e.g. F16 idx_wk+idx_proj)

    // GDP weights
    Mat wg{}, w_alpha{}, w_beta{};
    const float * ssm_a = nullptr;
    const float * dt_bias = nullptr;
    const float * conv_w = nullptr;
    const float * ssm_norm = nullptr;

    // DSA Lightning Indexer weights
    const float * idx_q_norm_w = nullptr;
    const float * idx_q_norm_b = nullptr;
    const float * idx_k_norm_w = nullptr;
    const float * idx_k_norm_b = nullptr;
    Mat idx_wqb{}, idx_wk{}, idx_proj{};

    // FFN common
    const float * ffn_norm = nullptr;
    const float * hc_ffn_read = nullptr;
    const float * hc_ffn_write = nullptr;
    const float * hc_ffn_mix = nullptr;

    // Dense FFN
    Mat ffn_up{}, ffn_down{};

    // Latent Shortcut MoE
    const float * hc_moe_read = nullptr;
    const float * ffn_pre_exp_norm = nullptr;
    Mat router{};
    const float * router_bias = nullptr;
    Mat latent_down{}, latent_up{};
    Mat moe_pre_fused{};  // [n_expert + latent_dim, hidden]
    const float * routed_norm = nullptr;
    Mat shared_up{}, shared_down{};

    // Optional unbanked FP32 routed experts (tiny synthetic parity fixtures only): [0]=up, [1]=down
    std::array<Mat, 2> float_experts{};
    // Shared A8 input-activation bitmasks (enabled when >=2 sibling matrices share a8_input_key):
    //   GDP mixer_a8_share: bits 0..5 = wq, wk, wv, wg, w_alpha, w_beta
    //   DSA mixer_a8_share: bits 0..4 = wq, wk, wv, idx_wk, idx_proj
    uint8_t mixer_a8_share = 0;
    bool moe_pre_a8_share = false;
};

struct NemoChonkGdpState {
    float * conv = nullptr;  // [channels * (conv_k - 1)] FP32
    float * s = nullptr;     // [H * dk * dv] FP32
    // Verify rollback snapshot (allocated transactionally on demand when verify() is called)
    float * snap_conv = nullptr;
    float * snap_s = nullptr;
    float * ver_q_raw = nullptr;
    float * ver_k_raw = nullptr;
    float * ver_v_raw = nullptr;
    float * ver_alpha = nullptr;
    float * ver_beta = nullptr;
};

struct NemoChonkAttnCache {
    __nv_bfloat16 * k = nullptr;   // [capacity * head_dim] BF16 (backed by KvMemory)
    __nv_bfloat16 * v = nullptr;   // [capacity * head_dim] BF16 (backed by KvMemory)
    __nv_bfloat16 * ik = nullptr;  // [capacity * idx_head_dim] BF16 (backed by KvMemory)
};

struct NemoChonkPendingImage {
    uint32_t at = 0;
    uint32_t count = 0;
    int32_t nx = 0;
    int32_t ny = 0;
    size_t row0 = 0;
    uint64_t key = 0;
};

struct NemoChonkMtp {
    bool loaded = false;
    bool h_first = false;  // false: [enorm(e), hnorm(h)], true: [hnorm(h), enorm(e)]
    const float * enorm = nullptr;
    const float * hnorm = nullptr;
    const float * final_norm = nullptr;
    Mat eh_proj{};         // [hidden, 2 * hidden]
    NemoChonkLayer layer{};  // standard 1-stream DSA + Shortcut-MoE layer (shares bank & KvMemory)

    // Device scratch (last rank only)
    float * h_trunk_buf = nullptr;     // [chunk, hidden] pre-output_norm trunk hidden states
    float * h_prev_last = nullptr;     // [hidden] last committed trunk hidden state h_{pos-1}
    float * x_buf = nullptr;           // [chunk, hidden] MTP 1-stream residual
    float * cat_buf = nullptr;         // [chunk, 2 * hidden] concatenated norms
    float * emb_buf = nullptr;         // [chunk, hidden] uploaded embeddings
    float * h_cur = nullptr;           // [hidden] running MTP hidden state across draft steps
    float * h_in = nullptr;            // [kNemoChonkVerifyMax, hidden] staged (h_trunk[0..accepted])
    float * pinned_embed = nullptr;    // [chunk, hidden] dedicated pinned host buffer (avoids trunk DMA race)
    float * d_draft_prob = nullptr;    // [1] device top-1 / sampled softmax probability for adaptive early-stop
    float * h_draft_prob = nullptr;    // [1] pinned host staging for draft probability
    float * d_prob_scratch = nullptr;  // [kProbScratchFloats] 2-stage 64-CTA softmax/argmax reduction scratch

    int kv_pos = 0;                    // committed MTP KV cursor
    bool has_prev_h = false;
    std::vector<uint32_t> pending_toks;  // [accepted_toks..., pending_token] matching h_in
    std::vector<float> last_draft_probs; // cumulative joint prob of each drafted token (for profile calibration)
};

struct NemoChonkCuda final : Engine, MemoryLoans, ChunkedPrefill {
    NemoChonkCuda(const GgufFile & g, NemoChonkConfig cfg, uint32_t ctx, LayerRange range,
                  std::shared_ptr<TpComm> comm, size_t expert_budget, size_t keep_free,
                  size_t * planned_experts, size_t shared_host_avail, bool enable_mtp = false,
                  bool prompt_cache = true, int prefill_int8 = -1,
                  NemoChonkDenseQuant dense_quant = NemoChonkDenseQuant::Off,
                  SplitFitHint * fit_hint = nullptr,
                  int chunk_override = 0, int super_max_override = 0,
                  std::optional<size_t> host_tier_rank_budget = std::nullopt);
    ~NemoChonkCuda() override;

    // Engine interface
    uint32_t step(uint32_t id, uint32_t pos, bool sample, float * capture) override;
    void verify(const uint32_t * tokens, int n, uint32_t pos, uint32_t * next) override;
    void commit(int k) override;
    bool prefill_state(const std::vector<uint32_t> & ids, uint32_t pos) override;
    bool incremental() const override { return true; }
    bool native_mtp() const override { return mtp_enabled; }
    bool adaptive_depth() const override { return mtp_enabled; }
    ChunkedPrefill * chunked_prefill() override { return tp ? nullptr : this; }
    bool prompt_cache_enabled() const override { return prompt_cache_on; }
    void spec_begin(const std::vector<uint32_t> & ids, uint32_t limit, int drafts) override;
    void spec_prefill_begin(const std::vector<uint32_t> & ids, uint32_t limit, int drafts) override;
    bool spec_prefill_step() override;
    bool spec_advance() override;
    void spec_abort(int) override;
    void spec_stop() override { generation_limit = uint32_t(generated.size()); }
    uint32_t prefix_reuse(int s, const std::vector<uint32_t> & prompt) const override;
    int64_t prompt_reused() const override { return reused_; }
    uint32_t prefix_reuse(int s, const std::vector<uint32_t> & prompt,
                          const std::vector<PromptImage> & images) const override;
    void set_prompt_images(const std::vector<PromptImage> & images) override;
    MemoryLoans * memory_loans() override { return this; }
    int lend_device_memory(size_t bytes) override;
    void return_device_memory() noexcept override;
    std::vector<uint32_t> spec_finish(uint64_t * stats) override;
    const std::vector<uint32_t> & spec_tokens(int) const override { return generated; }
    void spec_live_stats(int, uint64_t & drafted, uint64_t & accepted) const override {
        drafted = spec_count.drafted;
        accepted = spec_count.accepted;
    }
    bool first_logits(std::vector<float> & out) const override;
    bool available() const noexcept override { return !unusable.load(std::memory_order_acquire); }
    bool idle_pending() const override;
    void drain_idle() override;
    bool drain_idle_collective() const noexcept override { return tp != nullptr; }
    void set_sampling(float temperature, float top_p, int top_k, uint64_t seed, float presence = 0.f) override;
    void set_penalties(float repeat, float frequency) override;
    void set_full_logits(bool flag) override { full_logits_ = flag; }
    void set_ignore_eos(bool flag) override { ignore_eos = flag; }
    void set_continuation(int phase) override;
    void set_first_token_hook(std::function<void()> hook) override { first_token_hook = std::move(hook); }
    const float * logits() const override { return scores; }
    const float * verify_logits() const override { return tp ? nullptr : scores; }
    void synchronize() override;
    std::vector<Model::RankDevice> rank_devices() const override;
    uint32_t layers() const override { return uint32_t(cfg.n_layer); }
    uint32_t hidden() const override { return uint32_t(cfg.hidden); }
    uint32_t vocab() const override { return uint32_t(cfg.vocab); }
    uint32_t eos() const override { return eos_id; }
    uint32_t context() const override { return capacity; }
    EngineMemory memory_report() const override {
        EngineMemory m;
        m.kv_device = kv_bytes_total;
        m.placed_embed = embedding.host_bytes();
        m.dropped_tier = host_tier_dropped_b;
        return m;
    }

    // Host-tier attachment & CPU-lane calibration (called from builtin_nemochonk.cpp after --fit settles)
    void calibrate_cpu_lane_once();
    void fit_host_tier();
    void seat_static_order(int mi);
    bool preload_layer_eligible(int mi) const;
    bool has_actionable_idle_work() const;
    bool tp_any_flag(bool local_flag, bool throw_on_lost);
    void init_background_preload(bool sync_tp = true);
    void refresh_preload_state_local(bool reset_cursor);
    void preload_full_banks_step_local(bool throw_on_error = false);
    void preload_during_decode_step();
    void maybe_retry_paused_preload_local(bool enforce_cooldown) noexcept;
    void maybe_retry_paused_preload() noexcept;
    void finish_preload_for_prompt(size_t new_tokens);
    void preload_full_banks();
    bool bank_full_for_layer(int layer) const;
    int bank_capacity_for_layer(int layer) const;
    NemoChonkGraphStats decode_graph_stats() const noexcept;
    NemoChonkGraphStats layer_graph_stats() const noexcept;

    const NemoChonkConfig cfg;
    const uint32_t capacity;
    const int lo, hi;
    const std::shared_ptr<TpComm> tp;
    const int chunk;
    const int pf_chunk;
    const int super_max_win;
    const bool mtp_enabled;
    const bool prompt_cache_on;
    int64_t reused_ = -1;  // prompt_reused()
    const int prefill_int8_opt;
    int owner_dev = 0;
    const NemoChonkDenseQuant dense_quant_mode = NemoChonkDenseQuant::Off;

    uint32_t eos_id = 2;
    uint32_t position = 0;
    uint32_t pending_token = 0;
    uint32_t generation_limit = 0;
    bool valid = true;
    std::atomic<bool> unusable{false};
    bool ignore_eos = false;
    bool full_logits_ = false;
    bool first_logits_ready = false;
    bool verify_snapshots_ready = false;

    SamplingParams samp{};
    int continuation_phase = 0;
    std::vector<uint32_t> generated;
    std::vector<uint32_t> cont_recent;  // preserved last kPresenceLastN generated IDs for Phase 2 continuation sampling
    PinnedArray<float> pinned_logits;
    std::vector<float> host_logits_fallback;
    float * ensure_host_logits(size_t elems) {
        if (pinned_logits.size() >= elems) return pinned_logits.data();
        if (host_logits_fallback.empty()) {
            const size_t want = std::max(elems, size_t(kNemoChonkVerifyMax) * size_t(cfg.vocab));
            if (pinned_logits.try_reserve(want)) return pinned_logits.data();
        }
        if (host_logits_fallback.size() < elems) host_logits_fallback.resize(elems);
        return host_logits_fallback.data();
    }
    std::function<void()> first_token_hook;
    std::unique_ptr<GumbelGpuSampler> gumbel_sampler;

    // Speculative SuffixCopy + verify state (min_match=20 when MTP is enabled, else 4)
    SuffixCopy copy_idx;
    int spec_draft_limit = 0;
    bool spec_draft_explicit = false;
    int mtp_cur_depth = 2;
    int spec_reject_streak = 0;
    spec::SpecCounters spec_count;
    spec::SpecRunner<spec::SpecRule> spec_runner;  // the decode step (spec_runner.hpp)
    struct StepOps;                                // nemochonk_cuda.cpp
    std::chrono::steady_clock::time_point prefill_done;
    uint64_t prefill_us = 0;

    struct PrefillSession {
        bool active = false;
        std::vector<uint32_t> prompt;
        std::vector<ImageSpanKey> img_keys;
        std::vector<size_t> boundaries;
        PrefillCursor cur;  // begin = the tokens the cache kept
        size_t sys_target = 0;
        size_t anchor_target = 0;
        bool allow_super = false;
        std::chrono::steady_clock::time_point start;
    } pf_session;

    // Prompt prefix reuse: DSA KV stays in-place; GDP recurrent states + MTP h_prev_last live in host RAM (0 VRAM).
    // Multi-conversation host park stores up to 8 evicted conversations' DSA KV + GDP states in host RAM (0 VRAM).
    struct PrefixSnap {
        uint32_t pos = 0;
        bool mtp_valid = false;
        NemoChonkHostAlloc gdp_pinned;
        std::vector<float> gdp_fallback;
        size_t gdp_elems = 0;
        NemoChonkHostAlloc mtp_h_pinned;
        std::vector<float> mtp_h_fallback;

        float * gdp_ptr() const {
            return gdp_pinned ? static_cast<float *>(gdp_pinned.get())
                              : (gdp_fallback.empty() ? nullptr : const_cast<float *>(gdp_fallback.data()));
        }
        float * mtp_h_ptr() const {
            return mtp_h_pinned ? static_cast<float *>(mtp_h_pinned.get())
                                : (mtp_h_fallback.empty() ? nullptr : const_cast<float *>(mtp_h_fallback.data()));
        }
    };
    // One conversation: its DSA rows once, and the recurrent states at each position it can resume from (system prompt,
    // last user turn, prompt end). A client that rewrites its history still matches an earlier point.
    struct ParkedConv {
        struct Point {
            uint32_t pos = 0;
            bool mtp_valid = false;
            std::vector<float> gdp, mtp_h;
            size_t host_bytes() const noexcept { return (gdp.size() + mtp_h.size()) * sizeof(float); }
        };
        std::vector<uint32_t> seq;
        std::vector<ImageSpanKey> imgs;
        uint64_t lru_tick = 0;
        std::vector<Point> points;     // ascending pos, the last one at seq.size()
        std::vector<uint16_t> dsa_kv;  // per attn_cache: k[n*hd], v[n*hd], ik[n*id], n = seq.size()
        size_t host_bytes() const noexcept {
            size_t b = seq.size() * sizeof(uint32_t) + dsa_kv.size() * sizeof(uint16_t);
            for (const auto & pt : points) b += pt.host_bytes();
            return b;
        }
    };
    std::vector<uint32_t> pc_seq;
    std::vector<ImageSpanKey> pc_imgs;
    bool pc_live = false;
    bool mtp_live_ok = false;
    int mtp_pending_count = 0;
    PrefixSnap pc_snap, pc_sys, pc_anchor;
    std::vector<ParkedConv> pc_park;
    uint64_t pc_park_clock = 0;
    uint32_t tok_inst = ~0u;
    uint32_t tok_inst_end = ~0u;

    struct VerifyPending {
        bool active = false;
        uint32_t pos = 0;
        int n = 0;
        std::vector<std::vector<int>> moe_routes;  // [n_local_moe][n * K]
    } verify_pending;

    // Multimodal prompt image embeddings in host RAM (0 VRAM; rank 0 always, last rank also under --split layer + MTP)
    std::vector<float> mm_img_host;
    std::vector<NemoChonkPendingImage> pending_images;
    std::vector<NemoChonkPendingImage> active_images;
    BankOwner & banks();  // every loan, shrink and regrow of the expert banks: it drops the decode graphs that hold their pointers
    std::unique_ptr<BankOwner> bank_owner;

    // Streams, events, cuBLAS
    struct StreamFree { void operator()(cudaStream_t st) const { cudaStreamDestroy(st); } };
    struct EventFree { void operator()(cudaEvent_t ev) const { cudaEventDestroy(ev); } };
    struct BlasFree { void operator()(cublasHandle_t h) const { cublasDestroy(h); } };
    std::unique_ptr<std::remove_pointer_t<cudaStream_t>, StreamFree> stream, miss_stream, d2h_stream;
    std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, EventFree> route_ev, cpu_x_ev, sync_ev;
    bool gdp_rollback_pending = false;
    // the last upload from pinned_cpu_out / pinned_cpu_asg, mtp.pinned_embed, decode_graphs.pinned_pos, each half of pinned_slots
    CopyFence cpu_out_up, mtp_embed_up{kSleepingWait}, graph_pos_up;
    std::array<CopyFence, 2> lot_slots_up{CopyFence(kSleepingWait), CopyFence(kSleepingWait)};
    int lot_slots_buf = 0;

    struct DecodeGraphState {
        static constexpr uint32_t kLgSaveVerify = 1u << 0;
        static constexpr uint32_t kLgCopyCpuX   = 1u << 1;
        static constexpr uint32_t kLgNeedLatH   = 1u << 2;
        static constexpr uint32_t kLgDsaSparse  = 1u << 3;
        static constexpr uint32_t kLgDsaUseMb   = 1u << 4;
        static constexpr uint32_t kLgFullGpu         = 1u << 5;
        static constexpr uint32_t kLgMtpHOut         = 1u << 6;
        static constexpr uint32_t kLgMtpLogits       = 1u << 7;
        static constexpr uint32_t kLgMtpGreedyArgmax = 1u << 8;
        static constexpr uint32_t kLgMtpGreedyProb   = 1u << 9;

        using LayerGraphKey = uint64_t;
        static constexpr LayerGraphKey make_key(uint32_t flags, const NemoChonkDsaGraphPlan * dsa = nullptr) noexcept {
            uint32_t seq = 0;
            if (dsa) {
                if (dsa->sparse) flags |= kLgDsaSparse;
                if (dsa->use_mb) flags |= kLgDsaUseMb;
                seq = uint32_t(dsa->seq_stride);
            }
            return (uint64_t(seq) << 32) | uint64_t(flags);
        }
        struct LayerGraphPair {
            GraphSlot<LayerGraphKey, uint64_t> pre;
            GraphSlot<LayerGraphKey, uint64_t> post;
            void clear() noexcept { pre.clear(); post.clear(); }
            size_t live_count() const noexcept { return size_t(pre.live()) + size_t(post.live()); }
            template <class Fn> void for_each(Fn && fn) { fn(pre); fn(post); }
            template <class Fn> void for_each(Fn && fn) const { fn(pre); fn(post); }
        };

        FullStepGraphRunner<NemoChonkDecodeGraphKey, std::vector<uint64_t>> runner;
        PerLayerGraphRunner layer_runner;
        std::vector<std::array<LayerGraphPair, kNemoChonkVerifyMax>> layer_graphs;
        std::array<GraphSlot<LayerGraphKey, uint64_t>, kNemoChonkVerifyMax> head_graphs;
        std::array<LayerGraphPair, kNemoChonkVerifyMax + 1> mtp_graphs;
        uint64_t layer_captures = 0;
        uint64_t layer_replays = 0;
        uint64_t layer_invalidations = 0;
        size_t step_free_vram = std::numeric_limits<size_t>::max();
        int * d_pos = nullptr;
        int * pinned_pos = nullptr;
        bool fail_next_capture = false;  // tests: inject one graph capture error to verify eager fallback
    } decode_graphs;

    bool decode_graphs_disabled() const noexcept { return decode_graphs.runner.disabled(); }
    bool layer_graphs_enabled() const noexcept {
        return fitq2_experts &&  // other files keep plain decode when they are partly on the card
               !decode_graphs.runner.disabled() && !decode_graphs.layer_runner.disabled() &&
               decode_graphs.d_pos != nullptr && decode_graphs.pinned_pos != nullptr &&
               decode_graphs.layer_graphs.size() == local.size();
    }
    void set_decode_graphs_disabled(bool v) {
        if (v) {
            clear_decode_graphs();
            require_usable();
        }
        decode_graphs.runner.set_disabled(v);
        decode_graphs.layer_runner.set_disabled(v);
    }
    static bool graph_trace_on() noexcept;
    size_t layer_graph_live_count() const noexcept;
    void clear_layer_graphs() noexcept;
    void clear_selective_decode_graphs(uint32_t flag_mask) noexcept;
    void clear_bank_decode_graphs() noexcept { clear_selective_decode_graphs(DecodeGraphState::kLgFullGpu); }
    void clear_dsa_decode_graphs() noexcept { clear_selective_decode_graphs(DecodeGraphState::kLgDsaSparse); }
    void init_decode_graphs();
    void clear_decode_graphs(bool release_pos = false) noexcept;
    bool prepare_layer_graph_pos(int pos, int n, NemoChonkDsaGraphPlan & dsa_plan);
    void upload_layer_graph_pos(int pos, int n, const char * what);
    void clear_stale_partial_slot(DecodeGraphState::LayerGraphPair & lg);
    void record_stream_event(cudaEvent_t ev, const char * what) const {
        nemochonk_check(tqllm::record_stream_event(ev, s()), what);
    }
    void wait_cpu_x() const {
        nemochonk_check(cudaEventSynchronize(cpu_x_ev.get()), "waiting for CPU latent inputs");
    }
    template <class CaptureFn, class EagerFn>
    bool run_layer_graph(GraphSlot<DecodeGraphState::LayerGraphKey, uint64_t> & slot,
                         DecodeGraphState::LayerGraphKey key, uint64_t epoch,
                         CaptureFn && capture_fn, EagerFn && eager_fn) {
        const bool was_live = slot.live();
        const bool same = was_live && slot.key() == key && slot.epoch() == epoch;
        const bool ran = decode_graphs.layer_runner.run(
            s(), slot, key, epoch, std::forward<CaptureFn>(capture_fn), std::forward<EagerFn>(eager_fn));
        if (ran) {
            if (same) ++decode_graphs.layer_replays;
            else {
                if (was_live) ++decode_graphs.layer_invalidations;
                ++decode_graphs.layer_captures;
                decode_graphs.step_free_vram = std::numeric_limits<size_t>::max();
            }
        } else if (was_live && !slot.live()) {
            ++decode_graphs.layer_invalidations;
        }
        return ran;
    }
    bool try_run_decode_graph(const uint32_t * ids, int pos, int n, bool sample, bool save_verify,
                              bool need_logits_on_rank0, bool client, uint32_t * next_out);
    std::unique_ptr<std::remove_pointer_t<cublasHandle_t>, BlasFree> blas;
    cudaStream_t s() const { return stream.get(); }
    void synchronize_blocking(const char * what);
    bool drain_streams() noexcept;
    void clear_pending_verify() noexcept;
    void fail() noexcept;

    // Owned GPU / pinned-host allocations + KvMemory pools
    std::vector<NemoChonkAlloc> memory;
    std::vector<NemoChonkHostAlloc> host_memory;
    NemoChonkPinnedDoubleBuffer upload_stager;
    NemoChonkSlabCursor slab_cursor{size_t(32) << 20, 256};
    char * active_slab_base = nullptr;
    bool slab_alloc_active = false;
    double upload_accum_ms = 0.0;
    std::shared_ptr<std::atomic<bool>> bulk_warming_flag;
    std::vector<std::pair<std::string, std::string>> moe_tensor_names;
    std::unique_ptr<KvMemory> kv_memory;
    NemoChonkKv dsa_kv;
    NemoChonkKv dsa_ik_kv;
    void * allocate(size_t bytes);
    void * allocate_host(size_t bytes);
    template <class T = float> T * alloc(size_t count) { return static_cast<T *>(allocate(count * sizeof(T))); }
    template <class T = float> T * alloc_host(size_t count) { return static_cast<T *>(allocate_host(count * sizeof(T))); }
    const void * upload(const void * src, size_t bytes);

    // Weights & readers
    NemoChonkEmbedReader embedding;
    Mat head{};
    const float * output_norm = nullptr;
    const float * hc_head_read = nullptr;
    std::vector<NemoChonkLayer> local;
    NemoChonkMtp mtp;
    std::vector<NemoChonkGdpState> gdp_states;
    std::vector<NemoChonkAttnCache> attn_caches;
    size_t gdp_state_bytes_total = 0;
    size_t kv_bytes_total = 0;
    size_t bank_keep_free = 0;
    bool unified_memory = false;  // GPU and CPU share one memory (GB10), and the model is large
    size_t shared_floor_b() const noexcept { return unified_memory ? kNemoChonkUnifiedSystemFloor : 0u; }  // long prompts keep it free
    size_t host_tier_vram_overhead_b = 0;
    int kv_bank_floor_slots = 1;
    bool bank_budget_explicit = false;
    std::vector<int> moe_floor_slots;
    std::vector<double> moe_vram_spread;

    // Expert banks + HostExpertTier + HostTierCpuExec (indexed by moe_idx in 0..n_local_moe-1)
    int n_local_moe = 0;
    std::vector<std::unique_ptr<MappedGguf>> maps;
    size_t host_tier_total_experts_b = 0;
    size_t host_tier_model_experts_b = 0;
    size_t host_tier_model_total_b = 0;
    size_t host_tier_dropped_b = 0;  // RAM of a tier setup_experts() gave up for lack of VRAM (memory_report().dropped_tier)
    size_t host_tier_vram_bank_b = 0;
    size_t host_tier_reserve_b = 0;
    bool host_tier_reserve_explicit = false;
    int host_tier_min_viable_chunks = 0;
    int host_tier_target_chunks = 0;
    int host_tier_holds_all_chunks = 0;  // files above 60 % of RAM: from this many chunks on RAM and VRAM hold every expert; 0: never
    int host_tier_rebalance_steps = 0;
    int host_tier_rebalance_cooldown = 0;
    HostTierDecodeMissWindow decode_miss_window{};
    uint64_t decode_disk_misses_total = 0;
    struct DecodeMissGuard : HostTierDecodeMissWindow::Guard<HostExpertTier> {
        uint64_t * total_out = nullptr;
        uint64_t raw_before = 0;
        DecodeMissGuard(NemoChonkCuda * s, bool on, bool count_total) noexcept
            : Guard(s ? &s->decode_miss_window : nullptr, s ? s->host_tier.get() : nullptr,
                    on && s && s->host_tier_enabled_in_bank) {
            if (count_total && tier && s) {
                total_out = &s->decode_disk_misses_total;
                const auto & st = tier->stats();
                raw_before = HostTierDecodeMissWindow::sat_add(st.loads, st.stream_reads);
            }
        }
        ~DecodeMissGuard() noexcept {
            if (total_out && tier) {
                const auto & st = tier->stats();
                const uint64_t raw_after = HostTierDecodeMissWindow::sat_add(st.loads, st.stream_reads);
                if (raw_after > raw_before)
                    *total_out = HostTierDecodeMissWindow::sat_add(*total_out, raw_after - raw_before);
            }
        }
    };
    struct DecodeProf {
        double vram_submit_ms = 0.0;
        double cpu_ram_ms = 0.0;
        double cpu_ram_nodisk_ms = 0.0;
        double cpu_ram_withdisk_ms = 0.0;
        double cpu_x_sync_ms = 0.0;
        double disk_wait_ms = 0.0;
        double disk_exec_ms = 0.0;
        double route_wait_ms = 0.0;
        double mtp_ms = 0.0;
        double relay_ms = 0.0;
        uint64_t ram_exps = 0;
        uint64_t ram_nodisk_exps = 0;
        uint64_t ram_withdisk_exps = 0;
        uint64_t disk_exps = 0;
        uint64_t vram_exps = 0;
        uint64_t gpu_scr_exps = 0;
        std::array<uint64_t, 5> nt_hist{};  // index 1..4 (4 = 4+)
        std::array<uint64_t, 6> mtp_bin_draft{}, mtp_bin_acc{};  // cum_prob bins: <.55,.65,.75,.85,.95,1.0
        std::array<uint64_t, 6> mtp_d_draft{}, mtp_d_acc{};      // by draft depth d=0..5
        std::vector<uint64_t> disk_by_mi;
        HostTierCpuExec::StageProf cpu_stage{};
    } dec_prof;
    void note_relay_wait(std::chrono::steady_clock::time_point t0) noexcept {
        if (t0 != std::chrono::steady_clock::time_point{}) {
            dec_prof.relay_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
        }
    }
    bool host_tier_fitted_once = false;
    bool host_tier_enabled_in_bank = false;
    bool host_tier_partial_ram = false;
    bool host_tier_scan_bypass = false;
    bool host_tier_near_full = false;
    bool host_tier_multi_class_estimated = false;
    bool host_tier_copy_back = false;
    // 0=VRAM-heavy (>=60% VRAM), 1=full-RAM heavy CPU-lane (<60% VRAM), 2=light partial-RAM (>=75% cov), 3=deep NVMe spill
    int cluster_nvme_spill_tier = 0;
    bool uses_cum_prob_mtp_gate() const noexcept { return cluster_nvme_spill_tier > 0; }
    std::shared_ptr<std::atomic<bool>> host_tier_discard_pages = std::make_shared<std::atomic<bool>>(false);
    bool any_partial_moe = false;
    std::vector<std::vector<int>> moe_static_order;  // [n_local_moe][E] descending static routing-frequency prior
    std::vector<std::shared_ptr<const std::vector<uint64_t>>> moe_disk_order;  // [n_local_moe] -> [E] physical sort keys
    void sort_cold_by_disk_order(int mi, std::vector<int> & ids, bool fallback_id_sort) const {
        if (mi >= 0 && size_t(mi) < moe_disk_order.size() && moe_disk_order[size_t(mi)] &&
            moe_disk_order[size_t(mi)]->size() == size_t(cfg.n_expert)) {
            const auto & ord = *moe_disk_order[size_t(mi)];
            std::sort(ids.begin(), ids.end(), [&](int a, int b) {
                const uint64_t ka = ord[size_t(a)], kb = ord[size_t(b)];
                return ka != kb ? ka < kb : a < b;
            });
        } else if (fallback_id_sort) {
            std::sort(ids.begin(), ids.end());
        }
    }
    // Declaration order: host_tier outlives bank so bank teardown never sees a destroyed tier.
    std::unique_ptr<HostExpertTier> host_tier;
    HostPinnedChunkTable host_tier_chunks;
    void free_host_tier_chunk(int chunk_idx, char * ptr) noexcept;
    int attach_host_tier_chunks(int max_add, size_t ram_floor, size_t vram_floor = 0, bool allow_thp = true);
    std::unique_ptr<MixedExpertCache> bank;
    cudaStream_t bank_miss_stream = nullptr;
    std::unique_ptr<HostTierCpuExec> cpu_exec;
    std::vector<size_t> moe_slot_bytes;       // the widest expert: host tier block, staging and scratch slot; 0: no bank
    std::vector<int> moe_ff;                  // per local MoE layer routed intermediate width F
    int moe_ff_of(int mi) const noexcept {
        return (mi >= 0 && size_t(mi) < moe_ff.size() && moe_ff[size_t(mi)] > 0)
                   ? moe_ff[size_t(mi)] : cfg.ff_exp_default;
    }
    std::vector<LayerBankBytes> moe_bank;     // what the layer's bank takes in VRAM
    size_t moe_bank_bytes(int mi, int slots) const {
        if (mi < 0 || size_t(mi) >= moe_slot_bytes.size() || !moe_slot_bytes[size_t(mi)]) return 0;
        return moe_bank[size_t(mi)].at(slots);
    }
    size_t mean_moe_slot_bytes(int mi) const noexcept {
        if (mi < 0) return 0u;
        if (size_t(mi) < moe_bank.size() && moe_bank[size_t(mi)].banked())
            return moe_bank[size_t(mi)].mean(cfg.n_expert);
        return size_t(mi) < moe_slot_bytes.size() ? moe_slot_bytes[size_t(mi)] : 0u;
    }
    size_t max_moe_slot_bytes = 0;
    size_t cpu_pf_max_asg = 0;
    int sw_transient_slots = 0;  // super-window borrowed scratch slots when permanent decode scratch is omitted
    int effective_sw_transient_slots() const {
        return std::max(bank ? bank->transient_scratch_slots() : 0, sw_transient_slots);
    }
    std::vector<HostTierCpuLayerDesc> moe_cpu_desc;
    std::vector<HostTierCpuTiming> moe_cpu_cost;
    std::vector<uint8_t> moe_cpu_eligible;
    std::vector<uint8_t> moe_res_first_eligible;
    double pcie_h2d_gbps = 0.0;
    double host_ddr_gbps = 0.0;
    double disk_gbps = 0.0;
    std::string experts_file;  // a file that holds experts: what the disk speed is measured on
    bool cpu_lane_calibrated = false;
    std::vector<int *> moe_full_slot_of_dev;   // [n_local_moe] device slot_of[E] for 100%-resident E/E layers
    std::vector<uint64_t> moe_full_gen;        // [n_local_moe] bank_gen(mi) last uploaded to moe_full_slot_of_dev (0 = inactive)
    NemoChonkPreloadCursor preload_cursor;
    bool local_preload_pending = false;
    bool preload_paused = false;
    size_t preload_paused_free_b = 0;
    int preload_paused_unbuilt_layer = -1;
    bool preload_paused_needs_full_fit = false;
    std::chrono::steady_clock::time_point preload_last_retry{};
    bool lent_retry_pending = false;
    std::atomic<bool> cluster_preload_pending{false};
    bool preload_initialized = false;
    int preload_layers_target = 0;
    uint64_t preload_seen_drops = 0;
    std::chrono::steady_clock::time_point preload_t0{};
    struct PendingAsyncPromote {
        int moe_idx = -1;
        int expert_id = -1;
        float gain = 0.0f;
        bool defer_heat = false;
        bool committed_row0 = false;
    };
    std::vector<PendingAsyncPromote> pending_async_promotes;
    std::vector<float> cpu_x_f32;

    bool cpu_lane_active(int moe_idx) const {
        return cpu_exec && host_tier_enabled_in_bank && host_tier && host_tier->attached_chunks() > 0 &&
               moe_idx >= 0 && size_t(moe_idx) < moe_cpu_eligible.size() && moe_cpu_eligible[size_t(moe_idx)] != 0 &&
               (!bank || bank->slots(moe_idx) < cfg.n_expert);
    }

    // Activation & scratch buffers (sized for up to `chunk` tokens)
    float * streams_buf = nullptr;     // [chunk, hc_mult, hidden]
    float * x_buf = nullptr;           // [chunk, hidden]
    float * shortcut_buf = nullptr;    // [chunk, hidden]
    float * y_buf = nullptr;           // [chunk, hidden]
    float * shared_buf = nullptr;      // [chunk, hidden]
    float * routed_out_buf = nullptr;  // [chunk, hidden]
    float * ffn_hid_buf = nullptr;     // [chunk, max(ff_dense, ff_exp)]
    float * lat_buf = nullptr;         // [chunk, latent_dim]
    float * routed_lat_f = nullptr;    // [chunk, K, latent_dim] (unbanked F32 experts)
    float * routed_norm_buf = nullptr; // [chunk, latent_dim]
    float * route_logits = nullptr;    // [chunk, n_expert]
    float * route_weights = nullptr;   // [chunk, K]
    int * expert_ids = nullptr;        // [chunk, K]
    int * decode_asg_ids = nullptr;    // [chunk, K]
    float * scores = nullptr;          // [kNemoChonkVerifyMax, vocab] (rank last & rank 0)
    int * next_token = nullptr;        // [kNemoChonkVerifyMax]

    // GDP scratch
    float * gdp_q_raw = nullptr;
    float * gdp_k_raw = nullptr;
    float * gdp_v_raw = nullptr;
    float * gdp_q_act = nullptr;
    float * gdp_k_act = nullptr;
    float * gdp_v_act = nullptr;
    float * gdp_gate = nullptr;
    float * gdp_alpha = nullptr;
    float * gdp_beta = nullptr;
    float * gdp_out = nullptr;
    float * gdp_fused_out = nullptr;

    // DSA scratch
    float * dsa_q = nullptr;
    float * dsa_k = nullptr;
    float * dsa_v = nullptr;
    float * dsa_out = nullptr;
    float * dsa_x_ln = nullptr;
    float * dsa_ik_raw = nullptr;
    float * dsa_ik = nullptr;
    float * dsa_iq = nullptr;
    float * dsa_iw = nullptr;
    float * dsa_fused_out = nullptr;
    NemoChonkAlloc dsa_idx_scores_mem;  // replaceable owner (never leaks on growth)
    float * dsa_idx_scores = nullptr;   // allocated lazily if seq > top_k (<= kNemoChonkIdxChunk rows)
    size_t dsa_idx_scores_cap = 0;
    int * dsa_topk_ids = nullptr;             // [chunk, idx_top_k]
    uint32_t * dsa_topk_scratch = nullptr;    // [kNemoChonkIdxChunk, kDsaTopkScratchStride]
    float * dsa_mqa_split_scratch = nullptr;  // [kDsaMqaMaxSplitTokens, kDsaMqaMaxSplits, n_head, kDsaMqaSplitStride]

    // MoE fused pre-projection + grouped GEMM + dedup maps
    float * moe_pre_out = nullptr;     // [chunk, n_expert + latent_dim]
    int * moe_slot_counts = nullptr;   // [n_expert]
    int * moe_slot_groups = nullptr;   // [n_expert * chunk]
    int * full_dev_slots = nullptr;    // [chunk * K] GPU-mapped slots for zero-sync 100%-resident layers
    int * dmap_gu = nullptr;           // [kNemoChonkCpuSmallMax * K * kDedupStride]
    int * dmap_dn = nullptr;           // [kNemoChonkCpuSmallMax * K * kDedupStride]
    int * pinned_dmap_gu = nullptr;    // [kNemoChonkCpuSmallMax * K * kDedupStride]
    int * pinned_dmap_dn = nullptr;    // [kNemoChonkCpuSmallMax * K * kDedupStride]
    static constexpr int kX3DedupRing = 4;
    int * x3_dedup_groups_h = nullptr; // pinned [kX3DedupRing * E * kNemoChonkCpuSmallMax] (allocated iff any X3 experts)
    size_t x3_dedup_slice_ints = 0;
    std::array<CopyFence, kX3DedupRing> x3_dedup_up;
    uint32_t x3_dedup_seq = 0;
    std::vector<int> x3_dedup_counts, x3_dedup_cursor;

    // Quantized matmul & expert scratch
    __half * input_half = nullptr;
    size_t input_half_elems = 0;
    __nv_bfloat16 * input_bf16 = nullptr;
    bool any_bf16_dense = false;
    bool need_perm_dequant = false;
    bool any_i8_eligible_dense = false;
    bool need_i8_dq_slab = false;
    bool any_mmq_experts = false;
    const WeightFormat * padded_expert_fmt = nullptr;  // set when a routed bank has padded slots (experts of mixed width)
    // Throws when finished routed-expert work met a slot that did not hold the width it was used with.
    void check_expert_slots() const { if (padded_expert_fmt) padded_expert_fmt->check_expert_slots(); }
    __half * dequant_half = nullptr;
    size_t dequant_half_elems = 0;
    size_t dequant_half_max_elems = 0;
    std::unique_ptr<tqllm_cuda::Int8Gemm> i8_gemm;
    float * i8_sw = nullptr;
    __half * i8_dq_slab = nullptr;
    size_t i8_dq_slab_elems = 0;
    size_t i8_max_w = 0;
    int i8_max_rows = 0;
    struct LayerDqCache {
        struct Entry {
            const void * weight_p = nullptr;
            const void * aux = nullptr;
            const WeightFormat * fmt = nullptr;
            const void * meta = nullptr;
            uint32_t layout = 0;
            int rows = 0;
            int cols = 0;
            uint32_t type = 0;
            bool is_i8 = false;
            void * data = nullptr;
            float * sw = nullptr;
        };
        struct Pending {
            LayerDqCache * owner = nullptr;
            size_t saved = 0;
            void * data = nullptr;
            float * sw = nullptr;
            bool is_i8 = false;
            Pending() = default;
            Pending(const Pending &) = delete;
            Pending & operator=(const Pending &) = delete;
            Pending(Pending && o) noexcept
                : owner(o.owner), saved(o.saved), data(o.data), sw(o.sw), is_i8(o.is_i8) {
                o.owner = nullptr;
                o.data = nullptr;
                o.sw = nullptr;
            }
            ~Pending() noexcept { abort(); }
            explicit operator bool() const noexcept { return owner != nullptr && data != nullptr; }
            void commit(const Mat & w) noexcept {
                if (!owner || !data) return;
                if (owner->count < kMaxEntries) {
                    owner->entries[owner->count++] = {
                        w.p, w.aux, w.fmt, w.meta, w.layout, w.rows, w.cols, w.type, is_i8, data, sw};
                }
                owner = nullptr;
            }
            void abort() noexcept {
                if (owner) {
                    if (saved <= owner->off) owner->off = saved;
                    owner = nullptr;
                }
                data = nullptr;
                sw = nullptr;
            }
        };
        uint8_t * base = nullptr;
        size_t cap = 0;
        size_t off = 0;
        bool aliases_bank_scratch = false;
        bool read_only = false;
        bool skip_i8_as_f16 = false;
        static constexpr int kMaxEntries = 24;
        Entry entries[kMaxEntries]{};
        int count = 0;
        uint64_t hits = 0;
        uint64_t misses = 0;

        static constexpr size_t align256(size_t bytes) noexcept {
            return (bytes > 0 && bytes <= std::numeric_limits<size_t>::max() - 255u)
                       ? ((bytes + 255u) & ~size_t(255u))
                       : 0u;
        }
        static size_t aligned_usable_bytes(const void * ptr, size_t bytes) noexcept {
            if (!ptr || bytes == 0) return 0u;
            const uintptr_t raw = reinterpret_cast<uintptr_t>(ptr);
            if (raw > std::numeric_limits<uintptr_t>::max() - 255u) return 0u;
            const uintptr_t aligned = (raw + 255u) & ~uintptr_t(255u);
            const size_t pad = size_t(aligned - raw);
            return (pad < bytes) ? (bytes - pad) : 0u;
        }
        void init(void * ptr, size_t bytes, bool aliases) noexcept {
            base = nullptr; cap = 0; off = 0; count = 0;
            aliases_bank_scratch = false; read_only = false; skip_i8_as_f16 = false;
            hits = 0; misses = 0;
            const size_t usable = aligned_usable_bytes(ptr, bytes);
            if (usable == 0) return;
            const uintptr_t aligned = (reinterpret_cast<uintptr_t>(ptr) + 255u) & ~uintptr_t(255u);
            base = reinterpret_cast<uint8_t *>(aligned);
            cap = usable;
            aliases_bank_scratch = aliases;
        }
        bool active() const noexcept { return base != nullptr && cap > 0; }
        void reset() noexcept { off = 0; count = 0; read_only = false; skip_i8_as_f16 = false; }
        const Entry * lookup(const Mat & w, bool is_i8) noexcept {
            if (!w.p) return nullptr;
            for (int i = 0; i < count; ++i) {
                const auto & e = entries[i];
                if (e.weight_p == w.p && e.aux == w.aux && e.fmt == w.fmt && e.meta == w.meta &&
                    e.layout == w.layout && e.rows == w.rows && e.cols == w.cols &&
                    e.type == w.type && e.is_i8 == is_i8) {
                    ++hits;
                    return &e;
                }
            }
            return nullptr;
        }
        void * alloc_aligned(size_t bytes) noexcept {
            const size_t aligned = align256(bytes);
            if (!base || aligned == 0 || off > cap || aligned > cap - off) return nullptr;
            void * out = base + off;
            off += aligned;
            return out;
        }
        Pending reserve(const Mat & w, bool is_i8) noexcept {
            Pending p;
            if (!active() || read_only || !w.p || count >= kMaxEntries || w.rows <= 0 || w.cols <= 0) return p;
            const size_t r = size_t(w.rows), c = size_t(w.cols);
            const size_t elem_b = is_i8 ? 1u : sizeof(__half);
            if (r > std::numeric_limits<size_t>::max() / elem_b ||
                (r * elem_b) > std::numeric_limits<size_t>::max() / c) return p;
            const size_t saved = off;
            void * data = alloc_aligned(r * c * elem_b);
            float * sw = is_i8 ? static_cast<float *>(alloc_aligned(r * sizeof(float))) : nullptr;
            if (!data || (is_i8 && !sw)) {
                off = saved;
                return p;
            }
            p.owner = this;
            p.saved = saved;
            p.data = data;
            p.sw = sw;
            p.is_i8 = is_i8;
            return p;
        }
    };
    LayerDqCache * active_layer_dq = nullptr;
    size_t layer_dq_cap_override = std::numeric_limits<size_t>::max();  // test hook (0 disables, small cap tests fallback)
    uint64_t last_layer_dq_hits = 0;
    bool last_layer_dq_aliased = false;
    std::unique_ptr<tqllm_cuda::Fp8Gemm> fp8_gemm;
    size_t fp8_max_w = 0;
    int fp8_max_rows = 0;
    bool any_nvfp4_dense = false;
    uint8_t * nvfp4_xcodes = nullptr;
    uint8_t * nvfp4_xscales = nullptr;
    float * nvfp4_xrow = nullptr;
    void * a8_dense_ws = nullptr;             // unified A8 workspace (aliases [a8_exp_extra_ws | a8_exp_act_ws])
    size_t a8_dense_ws_bytes = 0;
    void * a8_shared_act_buf = nullptr;       // shared A8Act buffer (reused sequentially by mixer/pre and routed experts)
    size_t a8_shared_act_bytes = 0;
    std::vector<Mat> moe_a8_in_desc;          // [n_local_moe] optional shared A8 input descriptor (gate_input)
    bool fitq2_experts = false;               // a layer of this rank has FITQ 2.0 experts
    bool x3_experts = false;                  // a layer of this rank has EXL3 (X3) experts
    bool model_fitq2_or_x3_experts = false;   // model-wide FITQ 2.0 / EXL3 expert presence (lockstep-safe across ranks)
    bool fitq2_or_x3_experts() const noexcept { return fitq2_experts || x3_experts; }
    // Copy drafts: alone without MTP; as a stand-in when MTP proposes nothing for FITQ 2.0 / EXL3 models.
    bool copy_index_on() const noexcept { return spec_draft_limit > 0 && (!mtp_enabled || model_fitq2_or_x3_experts); }
    bool prefill_lot_scan() const noexcept { return fitq2_or_x3_experts() ? host_tier_scan_bypass : host_tier_partial_ram; }
    std::vector<uint8_t> moe_is_a8;           // [n_local_moe] 1 when both routed up and down use has_expert_a8()
    std::vector<std::array<const WeightFormat *, 2>> moe_a8_fmts;  // [n_local_moe] {up, down} A8 formats (null if non-A8)
    void * a8_exp_act_ws = nullptr;           // non-owning slice of a8_dense_ws for expert A8Act ws
    size_t a8_exp_act_ws_bytes = 0;
    void * a8_exp_extra_ws = nullptr;         // non-owning slice of a8_dense_ws for expert A8 partials/tiles ws
    size_t a8_exp_extra_ws_bytes = 0;
    size_t dense_requant_count = 0;
    uint64_t dense_requant_src_bytes = 0;
    uint64_t dense_requant_dst_bytes = 0;
    MoeDump moe_dump_owned{tqllm::moe_dump_spec()};
    MoeDump * moe_dump = &moe_dump_owned;  // expert input capture (TQLLM_DEBUG=moe_dump)
    // Appends n latent rows and their routes [n][top-k] when the capture wants w; trunk layers only.
    void capture_moe_inputs(const NemoChonkLayer & w, const float * lat, const int * ids, const float * weights, int n);
    void capture_mtp_moe_inputs(int n);
    __half * expert_lat_h = nullptr;      // [chunk, latent_dim]
    __nv_bfloat16 * expert_up_b = nullptr;    // [chunk * K, ff_exp]
    __half * expert_act_h = nullptr;          // [chunk * K, ff_exp]
    __nv_bfloat16 * expert_down_b = nullptr;  // [chunk * K, latent_dim]
    __nv_bfloat16 * expert_tmp_b = nullptr;   // [K, latent_dim] (single-token hit/miss & fallback)
    float * expert_up_f = nullptr;            // [chunk * K, ff_exp] (unbanked F32)
    float * expert_act_f = nullptr;           // [chunk * K, ff_exp] (unbanked F32)

    // Pinned host staging
    float * pinned_embed = nullptr;           // [chunk, hidden]
    int * pinned_experts = nullptr;           // [pf_chunk, K]
    int * pinned_slots = nullptr;             // [2 * pinned_slots_half] (double-buffered for pipelined prefill lots)
    size_t pinned_slots_half = 0;             // elements per ping-pong half of pinned_slots
    int * pinned_asg = nullptr;               // [kNemoChonkCpuSmallMax * K]
    __half * pinned_cpu_x = nullptr;          // [chunk, latent_dim]
    uint16_t * pinned_cpu_out = nullptr;      // [cpu_pf_max_asg, latent_dim]
    int * pinned_cpu_asg = nullptr;           // [cpu_pf_max_asg]
    __nv_bfloat16 * cpu_out_dev_b = nullptr;  // [cpu_pf_max_asg, latent_dim]
    int * cpu_asg_dev_ids = nullptr;          // [cpu_pf_max_asg]
    int * pinned_next_tokens = nullptr;       // [kNemoChonkVerifyMax]

    // Persistent pinned staging cache for prefill_super_window() (avoids ~300 ms/turn cudaMallocHost churn;
    // released automatically in detach_host_tier_from_bank() and ~NemoChonkCuda() so host-tier fit/rebalance
    // always observe full host RAM headroom).
    struct SuperStageCache {
        std::array<StagedBlock<char, kSleepingWait>, 2> nvme;
        size_t nvme_stride = 0;
        int nvme_cap = 0;
        bool nvme_holds(int cap, size_t stride) const noexcept {
            return nvme[0].host && nvme[1].host && nvme_stride >= stride && nvme_cap >= cap;
        }

        std::array<StagedBlock<float, kSleepingWait>, 2> h_in, h_out;
        PinnedArray<int> pinned_ids;
        std::array<StagedBlock<int, kSleepingWait>, 4> meta;

        PinnedArray<__half> cpu_lat;
        StagedBlock<uint16_t, kSleepingWait> cpu_out;  // and cpu_asg, same fence
        PinnedArray<int> cpu_asg;

        CopyFence embed{kSleepingWait}, pass_a_done, sub0_done;  // sub0_done: sub-chunk 0 router ids in pinned_ids

        void settle() noexcept {  // no copy uses this memory, or the device buffers it is copied to, any more
            for (auto & b : nvme) b.copied.settle();
            for (auto & b : h_in) b.copied.settle();
            for (auto & b : h_out) b.copied.settle();
            for (auto & b : meta) b.copied.settle();
            cpu_out.copied.settle();
            embed.settle();
            pass_a_done.settle();
            sub0_done.settle();
        }
        void release() noexcept { *this = SuperStageCache{}; }
    } sw_cache;

    // Setup helpers
    void load_weights(const GgufFile & g);
    size_t setup_experts(const GgufFile & g, size_t budget, size_t keep_free, size_t host_avail,
                         SplitFitHint * fit_hint = nullptr,
                         std::optional<size_t> host_tier_rank_budget = std::nullopt);
    void detach_host_tier_from_bank(const char * what);
    bool apply_host_tier_bank_policy(int attached, int before);
    void rebalance_host_tier_across_ranks();
    void log_host_tier_profile() const;
    void allocate_state();
    void ensure_verify_snapshots();
    void ensure_indexer_scores(int n, int seq_len);
    size_t remaining_lazy_vram_pad(uint32_t horizon = 0, bool include_verify_snaps = true) const noexcept;
    size_t sw_borrow_pad(uint32_t horizon, bool protect_unbuilt_tiers = false) const noexcept;
    const WeightFormat * sw_layer_a8_format(int moe_idx) const noexcept;
    const WeightFormat * sw_shared_a8_format(bool & all_banked_moe_a8) const noexcept;
    bool can_borrow_ext_scratch() const noexcept {
        return bank && bank->transient_scratch_slots() == 0 && sw_transient_slots >= 2 &&
               max_moe_slot_bytes > 0u && host_tier_enabled_in_bank && host_tier;
    }
    size_t sw_in_vram_ext_scr_est() const noexcept;
    bool has_ready_partial_trunk_bank() const noexcept;
    size_t unbuilt_floor_bytes() const noexcept;
    size_t unbuilt_planned_bytes() const noexcept;
    void cap_unbuilt_to_free();
    void ensure_kv_mapped(int end_rows);
    void shrink_kv_and_regrow(int keep_rows);
    void reset_recurrent_state();
    void pc_drop_all() noexcept;
    void ensure_prefix_snap_buf(PrefixSnap & snap);
    void save_prefix_snap(PrefixSnap & snap, uint32_t at_pos);
    void restore_prefix_snap(const PrefixSnap & snap);
    void mtp_catchup_for_live_resume(uint32_t resume_pos);
    uint32_t compute_prefix_reuse(const std::vector<uint32_t> & prompt,
                                  const std::vector<ImageSpanKey> & cur_imgs,
                                  bool need_mtp) const;
    uint32_t compute_park_reuse(const std::vector<uint32_t> & prompt,
                                const std::vector<ImageSpanKey> & cur_imgs,
                                bool need_mtp,
                                int * best_idx = nullptr) const;
    uint32_t agree_park_pos(uint32_t mine, bool smallest = false) const;
    void save_to_park(uint32_t keep_below);
    void restore_from_park(int park_idx, uint32_t pos);

    // Forward helpers
    static bool expert_gemm_eligible(const WeightFormat * fmt) noexcept { return fmt && (fmt->has_expert_gemm() || fmt->has_expert_a8()); }
    // In the unit of host_tier_total_experts_b, which it is compared with (compact per-expert sum when compact HostTier is active).
    uint64_t current_vram_bank_bytes() const {
        if (!bank) return uint64_t(host_tier_vram_bank_b);
        uint64_t bytes = 0;
        const size_t n = std::min(moe_slot_bytes.size(), size_t(n_local_moe));
        for (size_t mi = 0; mi < n; ++mi) {
            const int sl = bank->slots(int(mi));
            if (sl <= 0 || moe_slot_bytes[mi] == 0) continue;
            if (host_tier && host_tier->layer_has_compact_blocks(int(mi)) &&
                mi < moe_bank.size() && moe_bank[mi].sized &&
                moe_bank[mi].sized->experts_count() == cfg.n_expert) {
                bytes += uint64_t(moe_bank[mi].sized->bytes(std::min(sl, cfg.n_expert)));
            } else {
                bytes += uint64_t(sl) * uint64_t(moe_slot_bytes[mi]);
            }
        }
        return bytes > 0 ? bytes : uint64_t(host_tier_vram_bank_b);
    }
    bool host_tier_heavy_ram() const {
        return host_tier_enabled_in_bank &&
               nemochonk_heavy_ram_offload(current_vram_bank_bytes(), uint64_t(host_tier_total_experts_b));
    }
    bool sw_host_tier_offload() const {
        return host_tier_partial_ram || host_tier_heavy_ram();
    }
    int sw_nvme_wave_slots() const {
        return (bank && sw_host_tier_offload() && host_tier_enabled_in_bank && host_tier)
                   ? (effective_sw_transient_slots() / 2)
                   : 0;
    }
    void trim_cuda_mempool() const noexcept {
        const int dev = owner_dev >= 0 ? owner_dev : 0;
        const bool prev_clean = (cudaPeekAtLastError() == cudaSuccess);
        // Never touch cudaMemPoolTrimTo or sync during active CUDA graph capture, and skip stream sync entirely
        // when the default mempool holds 0 reserved bytes (steady-state decode/preload fast path).
        if (cudaStream_t st = s()) {
            cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
                if (prev_clean) (void)cudaGetLastError();
                return;
            }
            cudaMemPool_t pool = nullptr;
            uint64_t reserved = 0;
            if (cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess && pool &&
                cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved) == cudaSuccess &&
                reserved == 0) {
                return;
            }
            (void)cudaStreamSynchronize(st);
        }
        (void)trim_device_pool(dev);
        if (prev_clean) (void)cudaGetLastError();
    }
    void require_usable() const;
    void validate(const uint32_t * ids, uint32_t pos, size_t n) const;
    static void * a8_ws_or_null(void * base, size_t cap, size_t need, cudaStream_t stream) {
        return tqllm::a8_ws_or_null(base, cap, need, stream, "nemochonk");
    }
    bool a8_exp_ws_fits(int mi, int n) const;
    bool layer_a8_dense_ws_fits(const NemoChonkLayer & w, int n) const;
    bool decode_graph_a8_ws_fits(int n, bool include_head) const;
    bool mat_wants_half(const Mat & m, int n) const;
    bool dsa_wants_half(const NemoChonkLayer & w, int n) const;
    bool prepare_shared_a8(const Mat & anchor, const float * x_f32, int n, A8Act & out);
    bool prepare_shared_a8(const Mat * const * ms, int count, uint8_t mask, const float * x_f32, int n, A8Act & out);
    size_t peak_layer_dq_bytes(bool include_mtp) const noexcept;
    void project(const Mat & w, const float * input_f32, const __half * input_h, float * output, int n,
                 bool allow_i8 = true, bool reuse_i8_x = false, bool reuse_bf16_x = false,
                 const tqllm_cuda::Int8SplitDesc * splits = nullptr, bool * split_done = nullptr,
                 const A8Act * shared_a8 = nullptr);
    void project(const Mat & w, const float * input_f32, const __half * input_h, float * output, int n,
                 const A8Act * shared_a8) {
        project(w, input_f32, input_h, output, n, true, false, false, nullptr, nullptr, shared_a8);
    }
    void project_moe_pre(const NemoChonkLayer & w, const float * x_in, const __half * x_h, int n,
                         const float *& rl_p, const float *& lat_p, bool allow_bf16_reuse = false);
    void project_head_rows(const float * x_in, const __half * x_h, float * out, int n);
    void run_gdp_layer(const NemoChonkLayer & w, int n, const __half * x_h, bool save_verify);
    void run_dsa_layer(const NemoChonkLayer & w, int pos, int n, const __half * x_h,
                       bool kv_only = false, bool last_row_only = false,
                       const int * d_pos = nullptr, const NemoChonkDsaGraphPlan * dsa_plan = nullptr);
    void run_mixer(const NemoChonkLayer & w, int pos, int n, bool save_verify,
                   const int * d_pos = nullptr, const NemoChonkDsaGraphPlan * dsa_plan = nullptr);
    void run_2mat_ffn(const Mat & up, const Mat & down, float * out, int n, const __half * x_h);
    void finalize_a8_workspaces();
    void project_2mat_experts_a8(int mi, const Mat & u, const Mat & d, const float * lat_p,
                                 const A8ExpertRoutes & routes, int act_rows, __nv_bfloat16 * out_b,
                                 const A8Act * pre_shared = nullptr, const int * host_counts = nullptr);
    void project_2mat_experts(int mi, const Mat & u, const Mat & d, const float * lat_p, const __half * xh,
                              const int * slot_ids, int n, int topk, __nv_bfloat16 * out_b,
                              const A8Act * pre_shared = nullptr);
    void project_2mat_experts_gemm(int mi, const Mat & u, const Mat & d, const float * lat_p, const __half * xh,
                                   const int * slot_ids, int n, int topk, int n_slots, __nv_bfloat16 * out_b,
                                   const int * host_counts = nullptr, const A8Act * pre_shared = nullptr);
    void project_2mat_experts_dedup(int mi, const Mat & u, const Mat & d, const float * lat_p, const __half * xh,
                                    const std::vector<int> & slot_ids, const std::vector<int> & asg_ids,
                                    int topk, int * h_gu, int * h_dn, int * h_slots, int * h_asg,
                                    __nv_bfloat16 * out_b, int dmap_off = 0, const A8Act * pre_shared = nullptr,
                                    int n_tokens = 0);
    bool try_activate_full_bank(int mi);
    bool all_local_moe_full_resident(std::vector<uint64_t> * bank_gens_out = nullptr);
    void run_full_bank_experts(int mi, int n, const float * lat_p, const A8Act * pre_shared = nullptr);
    bool run_cpu_lane_misses(int mi, int n, const float * lat_p, const std::vector<int> & host_ids,
                             bool save_verify, bool is_prefill, const A8Act * pre_shared = nullptr);
    void flush_deferred_async_promotes(bool committed_only = false, int max_promotes = 0);
    bool scan_super_moe(bool & local_has_partial, size_t * unbuilt_bank_b = nullptr) const;
    bool prompt_wants_super_window(int total) const;
    int choose_super_window(int total, std::vector<int> * pass_widths = nullptr) const;
    uint32_t prefill_super_window(const uint32_t * ids, int wpos, int W, bool do_sample,
                                  bool need_logits_on_rank0, bool client, bool ingest_mtp,
                                  uint32_t full_total = 0, uint32_t cached_tokens = 0,
                                  size_t sys_target = 0, size_t anchor_target = 0,
                                  const std::vector<int> * pass_widths = nullptr);
    enum class MtpGreedyOp : uint8_t { None = 0, Argmax = 1, ArgmaxProb = 2 };
    bool moe_shared_a8_view(int mi, const float * lat_p, int n, A8Act & out, bool run_act) const;
    const float * emit_moe_route_and_latent(const NemoChonkLayer & w, const float * norm_in,
                                            const __half * norm_h, int n, bool overlap_ready,
                                            bool full_gpu, bool need_lat_h, bool copy_cpu_x,
                                            const char * tag);
    void run_moe_routed_experts(const NemoChonkLayer & w, const float * lat_p, int n,
                                bool is_prefill, bool save_verify, bool overlap_ready, bool full_gpu = false,
                                bool skip_det_tick = false, bool defer_combine_post = false,
                                bool pre_shared_ready = false, bool cpu_x_staged = false);
    void run_block_moe(const NemoChonkLayer & w, int pos, int n, bool is_prefill, bool save_verify,
                       const int * d_pos = nullptr, const NemoChonkDsaGraphPlan * dsa_plan = nullptr,
                       bool assume_full_gpu = false, int layer_slot_idx = -1);
    void run_mtp_layer(const float * h_in, const uint32_t * toks, int kv_pos, int n,
                       bool is_prefill, float * h_out, bool compute_logits, int tok_prompt_pos = -1,
                       MtpGreedyOp greedy_op = MtpGreedyOp::None);
    void overlay_prompt_images(const std::vector<NemoChonkPendingImage> & imgs, int pos, int n, float * dst);
    void mtp_ingest_prefill(const uint32_t * ids, int pos, int n);
    void mtp_draft_tokens(int count, std::vector<uint32_t> & out, bool client, bool * stopped_at_eos = nullptr);
    void mtp_record_verify_commit(const uint32_t * next_ids, int accepted);
    void run_trunk(const uint32_t * ids, int pos, int n, bool is_prefill, bool save_verify, float * capture);
    void run_trunk_layers(int n, int pos, bool is_prefill, bool save_verify, float * capture,
                          const int * d_pos, const NemoChonkDsaGraphPlan * dsa_plan, bool assume_full_gpu,
                          bool use_layer_graphs = false);
    void relay_streams(bool send, int n);
    void sample_tokens(int n, uint32_t first_pos, const uint32_t * verify_ids, uint32_t * out,
                       bool need_logits_on_rank0, bool client, bool is_prefill = false);
    uint32_t forward(const uint32_t * ids, int pos, int n, bool sample, float * capture,
                     bool is_prefill, bool need_logits_on_rank0, bool client, bool ingest_mtp = false);
    void forward_verify(const uint32_t * ids, int pos, int n, uint32_t * next_out, bool client);
    void commit_verify(int k);
};

}  // namespace tqllm
