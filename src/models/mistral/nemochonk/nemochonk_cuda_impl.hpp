#pragma once
// Internal CUDA engine state for NemoChonk (not part of the public header surface).
#include "device_free.hpp"
#include "engine.hpp"
#include "fp8_gemm.cuh"
#include "gguf_mapped.hpp"
#include "graph_capture.hpp"
#include "gumbel_gpu.hpp"
#include "host_expert_tier.hpp"
#include "host_tier_cpu_exec.hpp"
#include "image_cache_key.hpp"
#include "int8_gemm.cuh"
#include "kv_store.hpp"
#include "nemochonk_cuda.hpp"
#include "nemochonk_plan.hpp"
#include "os_file.hpp"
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

bool nemochonk_linux_thp_available() noexcept;
void * nemochonk_mmap_host_chunk(size_t bytes, bool align_2m, size_t & mapped_bytes) noexcept;
void nemochonk_munmap_host_chunk(void * ptr, size_t mapped_bytes) noexcept;

inline constexpr int kNemoChonkIdxChunk = 32;  // max rows in dsa_idx_scores (caps 400K scratch to 51 MiB)
inline constexpr int kNemoChonkVerifyMax = 8;
inline constexpr int kNemoChonkCpuSmallMax = 16;       // decode/verify + small incremental prefill CPU-lane threshold
inline constexpr size_t kNemoChonkHostTierChunk = size_t(512) << 20;  // 512 MiB elastic chunks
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
// Fences each slot with a cudaEventDisableTiming event so temporary std::vector source buffers
// can be reused/freed immediately after memcpy into the active pinned slot.
struct NemoChonkPinnedDoubleBuffer {
    NemoChonkStagingCursor cursor;
    std::array<NemoChonkHostAlloc, 2> slots;
    struct EventDeleter { void operator()(cudaEvent_t e) const { if (e) cudaEventDestroy(e); } };
    std::array<std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, EventDeleter>, 2> events;
    cudaStream_t stream = nullptr;
    uint64_t flush_count = 0;
    uint64_t wait_count = 0;

    bool init(cudaStream_t st, size_t slot_bytes = size_t(64) << 20, size_t align = 256) {
        release();
        stream = st;
        cursor = NemoChonkStagingCursor(slot_bytes, align);
        for (int b = 0; b < 2; ++b) {
            void * p = nullptr;
            if (cudaMallocHost(&p, cursor.slot_cap) != cudaSuccess) {
                (void)cudaGetLastError();
                release();
                return false;
            }
            slots[size_t(b)].reset(p);
            cudaEvent_t ev = nullptr;
            if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
                (void)cudaGetLastError();
                release();
                return false;
            }
            events[size_t(b)].reset(ev);
        }
        return true;
    }

    bool active() const noexcept {
        return slots[0] && slots[1] && events[0] && events[1] && stream != nullptr;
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
                nemochonk_check(cudaEventRecord(events[size_t(step.flush_slot)].get(), stream),
                                "recording double-buffer upload fence");
                ++flush_count;
            }
            if (step.wait_slot >= 0) {
                nemochonk_check(cudaEventSynchronize(events[size_t(step.wait_slot)].get()),
                                "waiting on double-buffer upload fence");
                ++wait_count;
            }
            char * pinned = static_cast<char *>(slots[size_t(step.write_slot)].get()) + step.slot_offset;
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
        events = {};
        slots = {};
        stream = nullptr;
    }

    ~NemoChonkPinnedDoubleBuffer() { release(); }
};

inline size_t gdp_verify_snapshot_bytes_per_layer(const NemoChonkConfig & cfg) {
    const size_t conv_elems = size_t(cfg.gdp_conv_channels()) * size_t(cfg.gdp_conv_k - 1);
    const size_t s_elems = size_t(cfg.gdp_n_head) * size_t(cfg.gdp_dk) * size_t(cfg.gdp_dv);
    const size_t V = size_t(kNemoChonkVerifyMax);
    const size_t qd = size_t(cfg.gdp_n_head) * size_t(cfg.gdp_dk);
    const size_t kd = size_t(cfg.gdp_r) * qd;
    const size_t vd = size_t(cfg.gdp_r) * size_t(cfg.gdp_inner);
    return (conv_elems + s_elems +
            V * (qd + kd + vd + size_t(cfg.gdp_n_head) + size_t(cfg.gdp_r) * size_t(cfg.gdp_n_head))) *
           sizeof(float);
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

    // Mixer projections (GDP or DSA-MQA) + optional row-fused super-matrices (BF16/F16/F32/Q8_0/IQ4_NL/Q6_K)
    Mat wq{}, wk{}, wv{}, wo{};
    Mat gdp_fused{};     // [q_dim + k_dim + v_dim + inner + H_gdp + R*H_gdp, hidden]
    Mat gdp_qk_fused{};  // 2-way fallback: [q_dim + k_dim, hidden]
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
    int draft_head = 0;                // nc_draft_head: greedy drafts score only the first N rows of a quantized head (0: all)
    int draft_rows = 0;                // rows scored by the current draft (0: all)

    int kv_pos = 0;                    // committed MTP KV cursor
    bool has_prev_h = false;
    std::vector<uint32_t> pending_toks;  // [accepted_toks..., pending_token] matching h_in
    std::vector<float> last_draft_probs; // cumulative joint prob of each drafted token (for profile calibration)
};

struct NemoChonkCuda final : Engine {
    NemoChonkCuda(const GgufFile & g, NemoChonkConfig cfg, uint32_t ctx, LayerRange range,
                  std::shared_ptr<TpComm> comm, size_t expert_budget, size_t keep_free,
                  size_t * planned_experts, size_t shared_host_avail, bool enable_mtp = false,
                  bool prompt_cache = true, int prefill_int8 = -1, size_t vram_cap_bytes = 0,
                  NemoChonkDenseQuant dense_quant = NemoChonkDenseQuant::Off);
    ~NemoChonkCuda() override;

    // Engine interface
    uint32_t step(uint32_t id, uint32_t pos, bool sample, float * capture) override;
    void verify(const uint32_t * tokens, int n, uint32_t pos, uint32_t * next) override;
    void commit(int k) override;
    bool prefill_state(const std::vector<uint32_t> & ids, uint32_t pos) override;
    bool incremental() const override { return true; }
    bool native_mtp() const override { return mtp_enabled; }
    bool adaptive_depth() const override { return mtp_enabled; }
    bool has_chunked_prefill() const override { return !tp; }
    bool prompt_cache_enabled() const override { return prompt_cache_on; }
    void spec_begin(const std::vector<uint32_t> & ids, uint32_t limit, int drafts) override;
    void spec_prefill_begin(const std::vector<uint32_t> & ids, uint32_t limit, int drafts) override;
    bool spec_prefill_step() override;
    bool spec_advance() override;
    void spec_abort(int) override;
    void spec_stop() override { generation_limit = uint32_t(generated.size()); }
    uint32_t prefix_reuse(int s, const std::vector<uint32_t> & prompt) const override;
    uint32_t prefix_reuse(int s, const std::vector<uint32_t> & prompt,
                          const std::vector<PromptImage> & images) const override;
    void set_prompt_images(const std::vector<PromptImage> & images) override;
    int lend_device_memory(size_t bytes) override;
    void return_device_memory() noexcept override;
    std::vector<uint32_t> spec_finish(uint64_t * stats) override;
    std::vector<uint32_t> generate_spec(const std::vector<uint32_t> & ids, uint32_t limit,
                                        int drafts, uint64_t * stats) override;
    const std::vector<uint32_t> & spec_tokens(int) const override { return generated; }
    void spec_live_stats(int, uint64_t & drafted, uint64_t & accepted) const override {
        drafted = spec_drafted;
        accepted = spec_accepted;
    }
    bool first_logits(std::vector<float> & out) const override;
    bool available() const noexcept override { return !unusable; }
    void drain_idle() override;
    void set_sampling(float temperature, float top_p, int top_k, uint64_t seed, float presence = 0.f) override;
    void set_penalties(float repeat, float frequency) override;
    void set_full_logits(bool flag) override { full_logits_ = flag; }
    void set_ignore_eos(bool flag) override { ignore_eos = flag; }
    void set_continuation(int phase) override;
    void set_first_token_hook(std::function<void()> hook) override { first_token_hook = std::move(hook); }
    const float * logits() const override { return scores; }
    const float * verify_logits() const override { return tp ? nullptr : scores; }
    void synchronize() override;
    uint32_t layers() const override { return uint32_t(cfg.n_layer); }
    uint32_t hidden() const override { return uint32_t(cfg.hidden); }
    uint32_t vocab() const override { return uint32_t(cfg.vocab); }
    uint32_t eos() const override { return eos_id; }
    uint32_t context() const override { return capacity; }
    size_t kv_device_bytes() const override { return kv_bytes_total; }
    size_t host_placed_bytes(bool head_flag) const override { return head_flag ? 0u : embedding.host_bytes(); }

    // Host-tier attachment & CPU-lane calibration (called from builtin_cuda.cpp after --fit settles)
    void calibrate_cpu_lane_once();
    void fit_host_tier();
    void preload_full_banks();
    bool bank_full_for_layer(int layer) const;
    int bank_capacity_for_layer(int layer) const;
    NemoChonkGraphStats decode_graph_stats() const noexcept;
    size_t current_process_vram_bytes() const;

    const NemoChonkConfig cfg;
    const uint32_t capacity;
    const int lo, hi;
    const std::shared_ptr<TpComm> tp;
    const int chunk;
    const int pf_chunk;
    const bool mtp_enabled;
    const bool prompt_cache_on;
    const int prefill_int8_opt;
    int owner_dev = 0;
    const size_t vram_cap_bytes = 0;
    const NemoChonkDenseQuant dense_quant_mode = NemoChonkDenseQuant::Off;
    size_t tracked_device_bytes = 0;

    uint32_t eos_id = 2;
    uint32_t position = 0;
    uint32_t pending_token = 0;
    uint32_t generation_limit = 0;
    bool valid = true;
    bool unusable = false;
    bool ignore_eos = false;
    bool full_logits_ = false;
    bool first_logits_ready = false;
    bool verify_snapshots_ready = false;

    SamplingParams samp{};
    int continuation_phase = 0;
    std::vector<uint32_t> generated;
    std::vector<uint32_t> cont_recent;  // preserved last kPresenceLastN generated IDs for Phase 2 continuation sampling
    std::vector<float> host_logits;
    std::function<void()> first_token_hook;
    std::unique_ptr<GumbelGpuSampler> gumbel_sampler;

    // Speculative SuffixCopy + verify state
    SuffixCopy copy_idx{SuffixCopyOptions{4, 4, 64, 64}};
    int spec_draft_limit = 0;
    bool spec_draft_explicit = false;
    int mtp_cur_depth = 2;
    int spec_reject_streak = 0;
    uint64_t spec_steps = 0, spec_drafted = 0, spec_accepted = 0;
    std::chrono::steady_clock::time_point prefill_done;
    uint64_t prefill_us = 0;

    struct PrefillSession {
        bool active = false;
        std::vector<uint32_t> prompt;
        std::vector<ImageSpanKey> img_keys;
        std::vector<size_t> boundaries;
        size_t offset = 0;
        size_t cached = 0;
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
    struct ParkedConv {
        std::vector<uint32_t> seq;
        std::vector<ImageSpanKey> imgs;
        bool mtp_valid = false;
        uint64_t lru_tick = 0;
        std::vector<float> gdp;
        std::vector<float> mtp_h;
        std::vector<uint16_t> dsa_kv;  // per attn_cache: k[pos*hd], v[pos*hd], ik[pos*id]
        size_t host_bytes() const noexcept {
            return seq.size() * sizeof(uint32_t) + gdp.size() * sizeof(float) +
                   mtp_h.size() * sizeof(float) + dsa_kv.size() * sizeof(uint16_t);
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
    std::map<int, std::vector<int>> vision_lent;

    // Streams, events, cuBLAS
    struct StreamFree { void operator()(cudaStream_t st) const { cudaStreamDestroy(st); } };
    struct EventFree { void operator()(cudaEvent_t ev) const { cudaEventDestroy(ev); } };
    struct BlasFree { void operator()(cublasHandle_t h) const { cublasDestroy(h); } };
    std::unique_ptr<std::remove_pointer_t<cudaStream_t>, StreamFree> stream, miss_stream, moe_stream, repair_stream;
    std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, EventFree> route_ev, sync_ev, cpu_out_ev, mtp_embed_ev;
    std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, EventFree> moe_fork_ev, moe_join_ev;
    std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, EventFree> repair_fork_ev, repair_ev;
    std::array<std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, EventFree>, 2> lot_slots_ev;
    std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, EventFree> graph_pos_ev;
    bool dual_stream_moe = false;
    bool repair_pending = false;  // GDP state repair running on repair_stream (nc_async_repair)
    uint64_t repairs_overlapped = 0;
    float * rep_q = nullptr, * rep_k = nullptr, * rep_v = nullptr;  // its own scratch: gdp_*_act shares memory with the DSA mixer
    bool cpu_out_pending = false;
    bool mtp_embed_pending = false;
    bool graph_pos_pending = false;
    std::array<bool, 2> lot_slots_pending{false, false};
    int lot_slots_buf = 0;

    struct DecodeGraphState {
        NemoChonkDecodeGraphTracker tracker;
        std::array<GraphExec, NemoChonkDecodeGraphTracker::kMaxDecodeGraphs> execs{};
        int * d_pos = nullptr;
        int * pinned_pos = nullptr;
        bool disabled = false;
    } decode_graphs;

    void init_decode_graphs();
    void clear_decode_graphs(bool release_pos = false) noexcept;
    void enable_dual_stream_moe();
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
    size_t host_tier_vram_bank_b = 0;
    size_t host_tier_reserve_b = 0;
    int host_tier_min_viable_chunks = 0;
    int host_tier_target_chunks = 0;
    int host_tier_rebalance_steps = 0;
    int host_tier_rebalance_cooldown = 0;
    uint64_t decode_disk_misses = 0;
    uint64_t decode_disk_misses_total = 0;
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
    bool host_tier_fitted_once = false;
    bool host_tier_enabled_in_bank = false;
    bool host_tier_partial_ram = false;
    bool host_tier_scan_bypass = false;
    bool host_tier_copy_back = false;
    // 0=VRAM-heavy (>=60% VRAM), 1=full-RAM heavy CPU-lane (<60% VRAM), 2=light partial-RAM (>=75% cov), 3=deep NVMe spill
    int cluster_nvme_spill_tier = 0;
    bool uses_cum_prob_mtp_gate() const noexcept { return cluster_nvme_spill_tier > 0; }
    std::shared_ptr<std::atomic<bool>> host_tier_discard_pages = std::make_shared<std::atomic<bool>>(false);
    bool any_partial_moe = false;
    std::vector<std::vector<int>> moe_static_order;  // [n_local_moe][E] descending static routing-frequency prior
    // Declaration order: host_tier outlives bank so bank teardown never sees a destroyed tier.
    std::unique_ptr<HostExpertTier> host_tier;
    std::vector<size_t> host_tier_chunk_mmap_bytes;  // >0 iff chunk k was allocated with mmap + cudaHostRegister
    char * alloc_host_tier_chunk(int chunk_idx, size_t bytes, bool allow_thp = true) noexcept;
    void free_host_tier_chunk(int chunk_idx, char * ptr) noexcept;
    int attach_host_tier_chunks(int max_add, size_t ram_floor, size_t vram_floor = 0, bool allow_thp = true);
    std::unique_ptr<MixedExpertCache> bank;
    cudaStream_t bank_miss_stream = nullptr;
    std::unique_ptr<HostTierCpuExec> cpu_exec;
    std::vector<size_t> moe_slot_bytes;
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
    bool cpu_lane_calibrated = false;
    std::vector<int *> moe_full_slot_of_dev;   // [n_local_moe] device slot_of[E] for 100%-resident E/E layers
    std::vector<uint64_t> moe_full_gen;        // [n_local_moe] bank_gen(mi) last uploaded to moe_full_slot_of_dev (0 = inactive)
    struct PendingAsyncPromote {
        int moe_idx = -1;
        int expert_id = -1;
        float gain = 0.0f;
        bool defer_heat = false;
        bool committed_row0 = false;
    };
    std::vector<PendingAsyncPromote> pending_async_promotes;
    double last_relay_wait_us = 0.0;
    std::vector<float> cpu_x_f32;

    bool cpu_lane_active(int moe_idx) const {
        return cpu_exec && host_tier_enabled_in_bank && host_tier && host_tier->attached_chunks() > 0 &&
               moe_idx >= 0 && size_t(moe_idx) < moe_cpu_eligible.size() && moe_cpu_eligible[size_t(moe_idx)] != 0;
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
    float * argmax_scratch_v = nullptr;  // [kNemoChonkVerifyMax * kArgmax2PassBlocks]
    int * argmax_scratch_i = nullptr;    // [kNemoChonkVerifyMax * kArgmax2PassBlocks]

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
    std::array<std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, EventFree>, kX3DedupRing> x3_dedup_ev;
    std::array<bool, kX3DedupRing> x3_dedup_pending{};
    uint32_t x3_dedup_seq = 0;
    std::vector<int> x3_dedup_counts, x3_dedup_cursor;

    // Quantized matmul & expert scratch
    __half * input_half = nullptr;
    __half * mixer_in_half = nullptr;  // [kNemoChonkVerifyMax, hidden] (dual-readout attn half input)
    __half * moe_sc_half = nullptr;    // [kNemoChonkVerifyMax, hidden] (early dual-stream Stage-1 half input)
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
    std::unique_ptr<tqllm_cuda::Fp8Gemm> fp8_gemm;
    size_t fp8_max_w = 0;
    int fp8_max_rows = 0;
    bool any_nvfp4_dense = false;
    uint8_t * nvfp4_xcodes = nullptr;
    uint8_t * nvfp4_xscales = nullptr;
    float * nvfp4_xrow = nullptr;
    size_t dense_requant_count = 0;
    uint64_t dense_requant_src_bytes = 0;
    uint64_t dense_requant_dst_bytes = 0;
    __half * expert_lat_h = nullptr;      // [chunk, latent_dim]
    __nv_bfloat16 * expert_up_b = nullptr;    // [chunk * K, ff_exp]
    __half * expert_act_h = nullptr;          // [chunk * K, ff_exp]
    __nv_bfloat16 * expert_up_dec_b = nullptr;  // [kNemoChonkVerifyMax * K, ff_exp] (dual-stream decode/verify)
    __half * expert_act_dec_h = nullptr;        // [kNemoChonkVerifyMax * K, ff_exp]
    __half * expert_lu_half = nullptr;          // [kNemoChonkVerifyMax, latent_dim]
    uint8_t * vh_w3 = nullptr;                  // [pad16(vocab), H/256 * 96] K3T greedy verify head weights
    uint8_t * vh_kr = nullptr;                  // [pad16(vocab), H/256 * 20] K3T greedy verify head scales
    uint8_t * vh_scr = nullptr;                 // chunk top-16 candidate scratch for k3_topk16_chunks
    bool vh_tiled = false;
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
        template <typename T>
        struct PinnedBuf {
            NemoChonkHostAlloc mem;
            size_t bytes = 0;
            T * get() const noexcept { return static_cast<T *>(mem.get()); }
            void reset() noexcept { mem.reset(); bytes = 0; }
            bool ensure(size_t need_b, bool throw_on_fail, const char * what = nullptr) {
                if (need_b == 0 || (bytes >= need_b && mem)) return true;
                void * p = nullptr;
                const cudaError_t err = cudaMallocHost(&p, need_b);
                if (err != cudaSuccess || !p) {
                    if (throw_on_fail) nemochonk_check(err != cudaSuccess ? err : cudaErrorMemoryAllocation, what);
                    (void) cudaGetLastError();
                    return false;
                }
                mem.reset(p);
                bytes = need_b;
                return true;
            }
        };

        std::array<PinnedBuf<char>, 2> nvme;
        std::array<std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, EventFree>, 2> nvme_ev;
        size_t nvme_stride = 0;
        int nvme_cap = 0;

        std::array<PinnedBuf<float>, 2> h_in, h_out;
        std::array<std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, EventFree>, 2> h_in_ev, h_out_ev;

        PinnedBuf<int> pinned_ids;
        std::array<PinnedBuf<int>, 4> h_meta;

        PinnedBuf<__half> cpu_lat;
        PinnedBuf<uint16_t> cpu_out;
        PinnedBuf<int> cpu_asg;
        std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, EventFree> cpu_out_ev;

        std::array<std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, EventFree>, 4> meta_ev;
        std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, EventFree> embed_ev, pass_a_done_ev;
        std::vector<std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, EventFree>> sub_done_ev;

        void release() noexcept {
            for (int b = 0; b < 2; ++b) {
                nvme_ev[size_t(b)].reset();
                nvme[size_t(b)].reset();
                h_in_ev[size_t(b)].reset();
                h_out_ev[size_t(b)].reset();
                h_in[size_t(b)].reset();
                h_out[size_t(b)].reset();
            }
            for (int b = 0; b < 4; ++b) {
                h_meta[size_t(b)].reset();
                meta_ev[size_t(b)].reset();
            }
            nvme_stride = 0;
            nvme_cap = 0;
            pinned_ids.reset();
            cpu_out_ev.reset();
            cpu_lat.reset();
            cpu_out.reset();
            cpu_asg.reset();
            embed_ev.reset();
            pass_a_done_ev.reset();
            sub_done_ev.clear();
        }
    } sw_cache;

    // Setup helpers
    void load_weights(const GgufFile & g);
    size_t setup_experts(const GgufFile & g, size_t budget, size_t keep_free, size_t host_avail);
    void detach_host_tier_from_bank(const char * what);
    bool apply_host_tier_bank_policy(int attached, int before);
    void rebalance_host_tier_across_ranks();
    void log_host_tier_profile() const;
    void allocate_state();
    void ensure_verify_snapshots();
    void ensure_indexer_scores(int n, int seq_len);
    size_t remaining_lazy_vram_pad(uint32_t horizon = 0) const noexcept;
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
    void save_to_park(const PrefixSnap & snap);
    void restore_from_park(int park_idx);

    // Forward helpers
    static bool expert_gemm_eligible(uint32_t type, const WeightFormat * fmt) noexcept {
        return fmt && (type == GGML_MXFP4 || type == GGML_X3 || fmt->expert_kernel_id() >= 0);
    }
    uint64_t current_vram_bank_bytes() const {
        if (!bank) return uint64_t(host_tier_vram_bank_b);
        uint64_t bytes = 0;
        const size_t n = std::min(moe_slot_bytes.size(), size_t(n_local_moe));
        for (size_t mi = 0; mi < n; ++mi) {
            const int sl = bank->slots(int(mi));
            if (sl > 0 && moe_slot_bytes[mi] > 0) bytes += uint64_t(sl) * uint64_t(moe_slot_bytes[mi]);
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
        cudaMemPool_t pool = nullptr;
        if (cudaDeviceGetDefaultMemPool(&pool, owner_dev >= 0 ? owner_dev : 0) == cudaSuccess && pool) {
            (void)cudaMemPoolTrimTo(pool, 0);
        }
        (void)cudaGetLastError();
    }
    void require_usable() const;
    void validate(const uint32_t * ids, uint32_t pos, size_t n) const;
    bool mat_wants_half(const Mat & m, int n) const;
    bool dsa_wants_half(const NemoChonkLayer & w, int n) const;
    bool mixer_wants_half(const NemoChonkLayer & w, int n) const;
    void allocate_decode_scratch();
    void prepare_verify_head(const GgufFile & g, size_t keep_free);
    bool can_use_verify_head(int n) const noexcept;
    void run_verify_head_argmax(const __half * x_h, int n, int * out_tokens);
    void project(const Mat & w, const float * input_f32, const __half * input_h, float * output, int n,
                 bool allow_i8 = true, bool reuse_i8_x = false, bool reuse_bf16_x = false,
                 const tqllm_cuda::Int8SplitDesc * splits = nullptr, bool * split_done = nullptr);
    void project_head_rows(const float * x_in, const __half * x_h, float * out, int n);
    void run_gdp_layer(const NemoChonkLayer & w, int n, const __half * x_h, bool save_verify);
    void run_dsa_layer(const NemoChonkLayer & w, int pos, int n, const __half * x_h,
                       bool kv_only = false, bool last_row_only = false,
                       const int * d_pos = nullptr, const NemoChonkDsaGraphPlan * dsa_plan = nullptr);
    void run_mixer(const NemoChonkLayer & w, int pos, int n, bool save_verify,
                   const int * d_pos = nullptr, const NemoChonkDsaGraphPlan * dsa_plan = nullptr,
                   bool pre_normed = false, const __half * pre_attn_h = nullptr, bool skip_hc_write = false);
    void run_2mat_ffn(const Mat & up, const Mat & down, float * out, int n, const __half * x_h);
    void project_2mat_experts(const Mat & u, const Mat & d, const __half * xh, const int * slot_ids,
                              int n, int topk, __nv_bfloat16 * out_b,
                              cudaStream_t st = nullptr, __nv_bfloat16 * up_b = nullptr, __half * act_h = nullptr);
    void project_2mat_experts_gemm(const Mat & u, const Mat & d, const __half * xh, const int * slot_ids,
                                   int n, int topk, int n_slots, __nv_bfloat16 * out_b,
                                   const int * host_counts = nullptr,
                                   cudaStream_t st = nullptr, __nv_bfloat16 * up_b = nullptr, __half * act_h = nullptr);
    void project_2mat_experts_dedup(const Mat & u, const Mat & d, const __half * xh,
                                    const std::vector<int> & slot_ids, const std::vector<int> & asg_ids,
                                    int topk, int * h_gu, int * h_dn, int * h_slots, int * h_asg,
                                    __nv_bfloat16 * out_b, int dmap_off = 0);
    bool try_activate_full_bank(int mi);
    bool all_local_moe_full_resident(std::vector<uint64_t> * bank_gens_out = nullptr);
    void run_full_bank_experts(int mi, int n, cudaStream_t st = nullptr,
                               __nv_bfloat16 * up_b = nullptr, __half * act_h = nullptr);
    bool run_cpu_lane_misses(int mi, int n, const std::vector<int> & host_ids, bool save_verify, bool is_prefill);
    void flush_deferred_async_promotes(bool committed_only = false, int max_promotes = 0);
    bool scan_super_moe(bool & local_has_partial, size_t * unbuilt_bank_b = nullptr) const;
    bool prompt_wants_super_window(int total) const;
    int choose_super_window(int total) const;
    uint32_t prefill_super_window(const uint32_t * ids, int wpos, int W, bool do_sample,
                                  bool need_logits_on_rank0, bool client, bool ingest_mtp,
                                  uint32_t full_total = 0, uint32_t cached_tokens = 0,
                                  size_t sys_target = 0, size_t anchor_target = 0);
    void run_moe_routed_experts(const NemoChonkLayer & w, const float * lat_p, int n,
                                bool is_prefill, bool save_verify, bool overlap_ready, bool full_gpu = false,
                                bool skip_det_tick = false);
    void run_block_moe(const NemoChonkLayer & w, int pos, int n, bool is_prefill, bool save_verify,
                       const int * d_pos = nullptr, const NemoChonkDsaGraphPlan * dsa_plan = nullptr,
                       bool assume_full_gpu = false);
    void run_mtp_layer(const float * h_in, const uint32_t * toks, int kv_pos, int n,
                       bool is_prefill, float * h_out, bool compute_logits, int tok_prompt_pos = -1);
    void overlay_prompt_images(const std::vector<NemoChonkPendingImage> & imgs, int pos, int n, float * dst);
    void mtp_ingest_prefill(const uint32_t * ids, int pos, int n);
    void mtp_draft_tokens(int count, std::vector<uint32_t> & out, bool client);
    void mtp_record_verify_commit(const uint32_t * next_ids, int accepted);
    void run_trunk(const uint32_t * ids, int pos, int n, bool is_prefill, bool save_verify, float * capture);
    void run_trunk_layers(int n, int pos, bool is_prefill, bool save_verify, float * capture,
                          const int * d_pos, const NemoChonkDsaGraphPlan * dsa_plan, bool assume_full_gpu);
    void relay_streams(bool send, int n);
    void sample_tokens(int n, uint32_t first_pos, const uint32_t * verify_ids, uint32_t * out,
                       bool need_logits_on_rank0, bool client, bool is_prefill = false,
                       bool precomputed_next_token = false);
    uint32_t forward(const uint32_t * ids, int pos, int n, bool sample, float * capture,
                     bool is_prefill, bool need_logits_on_rank0, bool client, bool ingest_mtp = false);
    void forward_verify(const uint32_t * ids, int pos, int n, uint32_t * next_out, bool client);
    void commit_verify(int k, bool overlap_repair = false);
    void enable_async_repair();
    void join_repair();  // before any use of the GDP states on s()
};

}  // namespace tqllm
