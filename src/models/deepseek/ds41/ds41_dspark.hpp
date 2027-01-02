#pragma once
// DeepSeek-V4.1 native DSpark neural drafter (`mtp.0..2` / GGUF arch "dflash", "deepseek41-dspark", "deepseek41-dflash-draft"):
//   - Loads a standalone DSpark GGUF (MXFP4/K-quant/etc. experts) or the MTP layers inside an EXL3 HF checkpoint folder
//     (`hf_open_ds41_dspark`, GGML_X3 experts).
//   - Executes 100% locally on the last rank (`hi == target.n_layer`), where target_layers [37,38,39] and output.weight reside.
//   - Uses target hidden taps -> fc -> enc_norm -> SWA context KV ring -> 3-layer bidirectional block forward (B=5)
//     -> target LM head + sequential Markov head (R=256) + optional confidence head truncation.
#include "ds41_dspark_config.hpp"
#include "ds41_cuda_impl.hpp"
#include "graph_runner.hpp"
#include "host_tier_cpu_exec.hpp"
#include "moe_cpu_pool.hpp"
#include "moe_kernels.cuh"

#include <cublas_v2.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

namespace tqllm_cuda {
enum class DsparkRowType : uint8_t;
struct DsparkDraftNoise;
}  // namespace tqllm_cuda

namespace tqllm {

struct Ds41DsparkLayer {
    Ds41Mhc attn, ffn;
    Ds41Matrix qa, qb, kv, oa, ob;
    const float * qa_norm = nullptr;
    const float * kv_norm = nullptr;
    const float * sinks = nullptr;
    Ds41Matrix router, shared_gate, shared_up, shared_down;
    const float * router_bias = nullptr;
    Mat exp_gate, exp_up, exp_down;
    bool exp_use_dedup = false;
    bool oa_use_grouped = false;
    bool oa_use_grouped_slices = false;
};

// Optional caller-provided scratch buffers (e.g. dead prefill workspace) enabling bulk cuBLAS FP16 GEMM
// during long-context DSpark ingest_context() with zero extra persistent VRAM.
struct Ds41DsparkIngestScratch {
    cublasHandle_t blas = nullptr;
    __half * w_buf = nullptr;
    size_t w_halfs = 0;
    __half * x_buf = nullptr;
    size_t x_halfs = 0;
    float * y_buf = nullptr;
    size_t y_floats = 0;
    float * scales_buf = nullptr;
    size_t scales_floats = 0;
};

class Ds41Dspark {
public:
    Ds41Dspark(const GgufFile & draft_g, Ds41DsparkConfig dcfg, const Ds41Config & target_cfg,
               Ds41RowReader & embed_reader, KvMemory & kv_memory, bool reference_quant, cudaStream_t stream,
               bool cpu_offload_experts = false, const Mat * target_lm_head = nullptr);
    ~Ds41Dspark() noexcept;

    size_t kv_device_bytes() const { return ctx_kv_.pool ? ctx_kv_.pool->bytes(KvTier::device) : 0; }
    bool cpu_experts_enabled() const { return cpu_pool_ != nullptr || !cpu_x3_layers_.empty(); }
    // True when GPU-resident untiled DSpark expert stacks use a format whose grouped matvec reads the global tiled flag.
    bool has_tileable_gpu_experts() const;
    size_t cpu_experts_bytes() const;
    void set_shared_cpu_exec(HostTierCpuExec * exec) noexcept {
        shared_cpu_exec_ = (exec && exec->hidden() == cfg_.hidden && exec->ff() == cfg_.ff_exp) ? exec : nullptr;
    }
    int ring_cap() const { return ring_cap_; }
    int max_draft_slots() const { return cfg_.max_slots(); }
    size_t a8_workspace_bytes() const noexcept { return a8_ws_bytes_; }
    void set_policy(const DsparkSpecPolicy & p) { policy_ = p; }
    void set_conf_thresh(float t) { policy_.configure(/*partial_vram=*/true, t); }

    void reset();
    void rewind(int pos);

    // Capture `keep_n` consecutive rows starting at `keep_offset` from `h_hc` [n_total, hc, H]
    // and optional `pre` [n_total, hc] into the concatenated tap buffer for `layer` (no-op if untapped).
    void capture_tap(int layer, const float * h_hc, const float * pre, int keep_offset, int keep_n);

    // Project captured taps [n, n_taps * H] through fc -> enc_norm -> layer wkv + kv_norm + RoPE
    // and write into the SWA context rings at logical positions [pos, pos + n).
    void ingest_context(int pos, int n, const Ds41DsparkIngestScratch * scratch = nullptr);

    // Draft up to `max_draft` tokens (<= block_size) starting from `anchor` at `anchor_pos`.
    // Context rings must contain all positions < anchor_pos within the sliding window.
    // When `policy_.slot0_threshold() > 0`, slot 0's confidence is evaluated BEFORE the target LM head and Markov
    // projections to skip ~834 MiB of reads on rejected steps.
    // When `samp != nullptr` with `samp->temperature > 0` (and `top_k != 1`), selects draft tokens with coupled
    // Gumbel-max noise matching the target's `gumbel_key(samp->seed, anchor_pos + 1 + k)`.
    std::vector<uint32_t> draft(uint32_t anchor, int anchor_pos, int max_draft, const Mat & lm_head,
                                std::vector<float> * confs_out = nullptr,
                                const SamplingParams * samp = nullptr);

private:
    static constexpr int kIngestTile = 64;

    int tap_index(int layer) const;
    void * alloc(size_t bytes);
    const void * upload(const void * src, size_t bytes);
    void ensure_a8_ws(size_t bytes);
    void project(const Mat & w, const float * x_f32, const __half * x_h, float * y_f32, int n);
    void project_pair(const Mat & a, const Mat & b, const float * x_f32, const __half * x_h,
                      float * ya, float * yb, int n);
    void mhc_prepare(const Ds41Mhc & w);
    enum class DraftSampleMode : uint8_t { Greedy = 0, FullVocab = 1, LogCut = 2 };

    static DraftSampleMode build_draft_noise(const SamplingParams * samp, int anchor_pos, int vocab,
                                             tqllm_cuda::DsparkDraftNoise & out);
    void run_trunk_ops(const int * pos_dev, bool need_conf);
    void run_head_ops(const Mat & lm_head, int mk, bool need_conf, DraftSampleMode sample_mode);

    using HeadGraphKey =
        std::tuple<const void *, const void *, const WeightFormat *, int, int, int, bool, DraftSampleMode>;

    Ds41DsparkConfig cfg_;
    Ds41RowReader & embed_reader_;
    bool reference_quant_ = true;
    cudaStream_t stream_ = nullptr;
    DsparkSpecPolicy policy_{/*partial_vram=*/true, /*explicit_conf=*/0.0f};
    bool disable_graphs_ = false;

    std::vector<Ds41Allocation> memory_;
    std::vector<Ds41HostAllocation> host_memory_;
    size_t total_device_bytes_ = 0;

    Ds41Matrix fc_;
    const float * enc_norm_ = nullptr;
    const float * output_norm_ = nullptr;
    const void * markov_w1_ = nullptr;
    tqllm_cuda::DsparkRowType markov_w1_type_{};
    Ds41Matrix markov_w2_;
    const float * conf_proj_ = nullptr;
    float conf_bias_ = 0.0f;
    const float * rope_freqs_ = nullptr;
    std::vector<Ds41DsparkLayer> layers_;

    // Context KV rings managed through src/kv (AGENTS.md rule 4): [n_layer][ring_cap * D] FP32.
    int ring_cap_ = 0;
    int ctx_pos_ = 0;
    int ctx_valid_from_ = 0;
    Ds41Kv ctx_kv_;

    // Reusable scratch (allocated once at construction; ingest buffers tiled to kIngestTile to save ~55 MiB)
    float * taps_ = nullptr;       // [ring_cap_, n_taps * H]
    float * tap_scales_ = nullptr; // [max(kIngestTile, B)] per-row FP16 overflow guard for fc(taps_) and quantized hc_*_fn(h_)
    float * fused_ = nullptr;      // [kIngestTile, H]
    float * kv_tmp_ = nullptr;     // [kIngestTile, D]
    __half * x_in_half_ = nullptr; // [B, H] dedicated normalized sublayer input (never aliased by project())
    __half * proj_half_ = nullptr; // scratch half input for project() when x_h == nullptr
    size_t proj_half_elems_ = 0;
    Ds41Allocation a8_ws_alloc_;
    void * a8_ws_ = nullptr;
    size_t a8_ws_bytes_ = 0;

    float * blk_emb_ = nullptr;    // [B, H]
    float * h_ = nullptr;          // [B, hc, H]
    float * pre_ = nullptr;        // [B, hc]
    float * post_ = nullptr;       // [B, hc]
    float * comb_ = nullptr;       // [B, hc * hc]
    float * mix_ = nullptr;        // [B, (2 + hc) * hc]
    float * x_ = nullptr;          // [B, H]
    float * y_ = nullptr;          // [B, H]
    float * qr_ = nullptr;         // [B, q_lora_rank]
    float * q_ = nullptr;          // [B, nh, D]
    float * kv_blk_ = nullptr;     // [B, D]
    float * att_ = nullptr;        // [B, nh, D]
    float * o_mid_ = nullptr;      // [B, o_groups * o_lora_rank]
    float * gin_ = nullptr;        // [B, nh * D / o_groups]
    float * gout_ = nullptr;       // [B, o_lora_rank]
    int * oa_dmap_ = nullptr;      // [o_groups * kDs41VerifyDedupStride] static B-token OA dedup map

    float * route_scores_ = nullptr;  // [B, E]
    int * exp_ids_ = nullptr;         // [B * K]
    float * route_w_ = nullptr;       // [B * K]
    int * id_slot_of_ = nullptr;      // [E] identity map 0..E-1
    int * exp_slots_ = nullptr;       // [B * K]
    int * dmap_gu_ = nullptr;         // [B * K * kDedupStride]
    int * dmap_dn_ = nullptr;         // [B * K * kDedupStride]
    float * sh_gate_ = nullptr;       // [B, F]
    float * sh_up_ = nullptr;         // [B, F]
    float * sh_act_ = nullptr;        // [B, F]
    float * sh_out_ = nullptr;        // [B, H]
    __nv_bfloat16 * exp_gate_b_ = nullptr;  // [B * K, F]
    __nv_bfloat16 * exp_up_b_ = nullptr;    // [B * K, F]
    __half * exp_act_h_ = nullptr;          // [B * K, F]
    __nv_bfloat16 * exp_down_b_ = nullptr;  // [B * K, H]

    float * h_final_ = nullptr;       // [B, H]
    float * logits_ = nullptr;        // [B, vocab]
    float * markov_lat_ = nullptr;    // [markov_rank]
    __half * markov_lat_h_ = nullptr; // [markov_rank]
    float * markov_bias_ = nullptr;   // [vocab]
    float * argmax_vals_ = nullptr;   // [kDsparkArgmaxBlocks + 1] (last float is row_max_buf for log_cut)
    int * argmax_idx_ = nullptr;      // [kDsparkArgmaxBlocks]
    int * dev_toks_ = nullptr;        // [B + 1]
    float * dev_confs_ = nullptr;     // [B]
    int * d_pos_ = nullptr;           // [1] device anchor_pos scalar for CUDA Graph capture
    tqllm_cuda::DsparkDraftNoise * d_noise_ = nullptr;

    // Pinned host staging for zero-stall H2D/D2H transfers in draft().
    float * pinned_emb_ = nullptr;    // [H]
    int * pinned_pos_ = nullptr;      // [1]
    int * pinned_anchor_ = nullptr;   // [1]
    int * pinned_toks_ = nullptr;     // [B + 1]
    float * pinned_confs_ = nullptr;  // [B]
    tqllm_cuda::DsparkDraftNoise * pinned_noise_ = nullptr;

    // Optional CPU-offloaded routed experts (pageable host RAM: MoeCpuPool for K-quant/MXFP4, HostTierCpuExec for GGML_X3).
    std::unique_ptr<MoeCpuPool> cpu_pool_;
    int * cpu_dev_ = nullptr;
    tqllm_cuda::MoeCpuLink cpu_link_{};
    struct CpuX3Layer {
        HostTierCpuLayerDesc desc{};
        size_t stride = 0;
        std::vector<char> blocks;
        bool mlocked = false;
        CpuX3Layer() = default;
        CpuX3Layer(const CpuX3Layer &) = delete;
        CpuX3Layer & operator=(const CpuX3Layer &) = delete;
        CpuX3Layer(CpuX3Layer && o) noexcept
            : desc(o.desc), stride(o.stride), blocks(std::move(o.blocks)), mlocked(o.mlocked) {
            o.mlocked = false;
        }
        CpuX3Layer & operator=(CpuX3Layer && o) noexcept {
            if (this != &o) {
                unlock();
                desc = o.desc;
                stride = o.stride;
                blocks = std::move(o.blocks);
                mlocked = o.mlocked;
                o.mlocked = false;
            }
            return *this;
        }
        ~CpuX3Layer() noexcept { unlock(); }
        void unlock() noexcept;
    };
    struct EventFree {
        void operator()(cudaEvent_t e) const noexcept { if (e) (void) cudaEventDestroy(e); }
    };
    std::vector<CpuX3Layer> cpu_x3_layers_;
    HostTierCpuExec * shared_cpu_exec_ = nullptr;
    std::unique_ptr<HostTierCpuExec> owned_cpu_exec_;
    int * pinned_cpu_exp_ids_ = nullptr;
    __half * pinned_cpu_x_ = nullptr;
    uint16_t * pinned_cpu_out_ = nullptr;
    std::vector<float> cpu_x_f32_;
    std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, EventFree> cpu_route_ev_;
    HostTierCpuExec * active_cpu_exec();

    // Declared last so graph execs are destroyed before device memory_ and cpu_pool_.
    FullStepGraphRunner<bool> graph_trunk_;  // keyed by need_conf (false / true)
    FullStepGraphRunner<HeadGraphKey> graph_heads_;
};

}  // namespace tqllm
