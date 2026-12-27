#pragma once
// Internal Muse Glimmer GPU engine declaration, multi-GPU in-process layer split, and multimodal chunk-image hook seam.
// Definitions live in muse_engine.cpp, muse_multigpu.cpp, and muse_input.cpp.
#include "attention_gen.cuh"
#include "dequant.hpp"
#include "dev_alloc.cuh"
#include "dflash2_drafter.hpp"
#include "dflash_tree_policy.hpp"
#include "engine.hpp"
#include "fp8_gemm.cuh"
#include "graph_runner.hpp"
#include "int8_gemm.cuh"
#include "layer_split.hpp"
#include "muse_arch.hpp"
#include "muse_continuation.hpp"
#include "muse_kernels.cuh"
#include "muse_qsa.hpp"
#include "muse_vmm_kv.hpp"
#include "nvfp4_dense_mma.cuh"
#include "quant_kernels.cuh"
#include "spec_runner.hpp"
#include "token_sampling.hpp"
#include "tqllm/tokenizer.hpp"
#include "weight_format.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace tqllm {
namespace muse_detail {

using bf16 = __nv_bfloat16;
namespace mk = tqllm_muse;

static constexpr int kGraphBucketStep = 256;
static constexpr int kMaxVerifyN = 16;
static_assert(kMaxVerifyN >= mk::kAttnSplitScratchRows);

inline void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("muse: ") + cudaGetErrorString(e));
    }
}

inline void cb(cublasStatus_t e) {
    if (e != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("muse: cuBLAS call failed: " + std::to_string(int(e)));
    }
}

struct Buf {
    void * p = nullptr;
    size_t n = 0;
    Buf() = default;
    explicit Buf(size_t bytes) : n(bytes) {
        if (bytes) {
            ck(tqllm_cuda::dev_malloc(&p, bytes));
        }
    }
    ~Buf() {
        if (p) {
            tqllm_cuda::dev_free(p);
        }
    }
    Buf(Buf && o) noexcept : p(std::exchange(o.p, nullptr)), n(std::exchange(o.n, 0)) {}
    Buf & operator=(Buf && o) noexcept {
        if (this != &o) {
            if (p) {
                tqllm_cuda::dev_free(p);
            }
            p = std::exchange(o.p, nullptr);
            n = std::exchange(o.n, 0);
        }
        return *this;
    }
    Buf(const Buf &) = delete;
    Buf & operator=(const Buf &) = delete;
    template <class T> T * as() const { return static_cast<T *>(p); }
};

struct LayerWeights {
    Mat qkvg;
    Mat q, k, v, o, attn_gate;
    Mat gate_up;
    Mat ffn_gate, ffn_up, ffn_down;
    bool has_qkvg = false;
    bool has_gate_up = false;
    Buf attn_norm, attn_post_norm;
    Buf q_norm, k_norm;
    Buf ffn_norm, ffn_post_norm;
};

// Pinned host copy of a slot's K/V ring, made when `saved_at` positions had been written (0: none).
struct HostWindow {
    char * p = nullptr;
    size_t n = 0;
    uint32_t saved_at = 0;
    HostWindow() = default;
    ~HostWindow();
    HostWindow(HostWindow && o) noexcept : p(std::exchange(o.p, nullptr)), n(std::exchange(o.n, 0)), saved_at(o.saved_at) {}
    HostWindow & operator=(HostWindow &&) = delete;
    bool reserve(size_t bytes);
};

struct PendingImage {
    uint32_t at = 0;
    uint32_t nx = 0;
    uint32_t ny = 0;
    size_t row0 = 0;
    uint64_t key = 0;
};

struct DevCtx {
    int dev = 0;
    LayerRange range{0, 0};
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    cudaEvent_t ready_ev = nullptr;
    cudaEvent_t done_ev = nullptr;
    cudaEvent_t step_ev[2]{nullptr, nullptr};
    cudaEvent_t amax_ev[2]{nullptr, nullptr};
    std::vector<Buf> pool;
    Buf x, norm, qkvg, q, attn, proj, proj2, peer_proj, gate_up, mlp;
    Buf xh, gemm_w, gemm_c, part, dpos;
    Buf fq4_xt, fq4_meta;
    Buf d_tree_dep, d_tree_anc, d_tree_path, d_tree_kv_descs;
    int tree_kv_descs_slot = -1;
    std::unique_ptr<tqllm_cuda::Int8Gemm> i8;
    std::unique_ptr<tqllm_cuda::Fp8Gemm> fp8;
    std::vector<std::unique_ptr<tqllm_cuda::Nvfp4LtMeta>> lt_meta;
    Buf i8_sw;
    size_t gemm_w_elems = 0;
    int i8_min_n = 17;
    std::vector<uint32_t> local_tap_layers;
    Buf feat_stage;
    using MuseGraphKey = std::tuple<int, int, int>;
    FullStepGraphRunner<MuseGraphKey> graph_runner;

    // TP=2 per-rank sharded weights, KV planes, and head/drafter scratch.
    Mat tp_embd, tp_head;
    Buf tp_out_norm, tp_tokens;
    std::vector<LayerWeights> tp_layers;
    std::vector<Buf> tp_kc, tp_vc, tp_kc_s, tp_vc_s;
    Buf tp_hlog, tp_peer_hlog, tp_part_v, tp_part_i, tp_best_v, tp_best_i;
    Buf tp_proj_f32[2], tp_amax_self[2];
    Buf tp_dfl_x, tp_dfl_log, tp_dfl_v, tp_dfl_i, tp_dfl_scr;
    bf16 * tp_map_self[2]{nullptr, nullptr};
    const bf16 * tp_map_peer[2]{nullptr, nullptr};
    float * tp_map_amax_self[2]{nullptr, nullptr};
    const float * tp_map_amax_peer[2]{nullptr, nullptr};
    int16_t * tp_map_q16_self[2]{nullptr, nullptr};
    const int16_t * tp_map_q16_peer[2]{nullptr, nullptr};
    float * tp_map_q16s_self[2]{nullptr, nullptr};
    const float * tp_map_q16s_peer[2]{nullptr, nullptr};
    float * tp_map_best_v = nullptr;
    uint32_t * tp_map_best_i = nullptr;
    bf16 * tp_map_dfl_x = nullptr;
    float * tp_map_dfl_v1 = nullptr;
    uint32_t * tp_map_dfl_i1 = nullptr;
};

struct MuseEngine;
struct MuseQsa;  // muse_qsa.cpp
struct MuseQsaDelete { void operator()(MuseQsa * q) const; };
// BF16 rows of a file to FP16 rows on the card, complete when it returns
void qsa_load_f16(const std::vector<char> & rows, __half * out, cudaStream_t stream);

struct ScopedRank {
    MuseEngine & eng;
    int prev_rank = 0;
    int prev_dev = -1;
    bool restore = false;
    ScopedRank(MuseEngine & e, int r);
    ~ScopedRank();
    ScopedRank(const ScopedRank &) = delete;
    ScopedRank & operator=(const ScopedRank &) = delete;
};

struct MuseEngine final : Engine, MemoryLoans {
    MuseHparams hp;
    uint32_t context_ = 0;
    int slots_ = 1;
    int cur_slot_ = 0;
    int rows_ = 512;
    int swa_ring_ = 0;
    std::string kv_format_opt_;
    int k_bits_ = 16;
    int v_bits_ = 16;
    bool exact_ = true;
    bool exact_strict_ = false;
    int prefill_int8_ = -1;
    int prefill_fp8_ = -1;
    MuseExactPolicy exact_policy_{};
    size_t kv_total_bytes_ = 0;
    size_t kv_planned_bytes_ = 0;

    bool split_layers_ = false;
    bool split_tp_ = false;
    int embed_host_opt_ = -1;     // -1: auto, 0: GPU VRAM, 1: mapped host RAM
    bool embed_on_host_ = false;
    void * h_embd_ = nullptr;
    size_t embd_host_bytes_ = 0;
    size_t embd_vram_bytes_ = 0;
    bool tp_mode_ = false;
    bool p2p_uva_ = false;
    bool fast_greedy_head_ = false;
    std::vector<uint32_t> split_at_;
    std::vector<int> device_override_;
    std::vector<DevCtx> devs_;
    std::vector<int> layer_rank_;
    std::vector<int> layer_local_tap_;
    int total_remote_taps_ = 0;
    int active_rank_ = 0;

    Tokenizer tok_;
    Mat embd_, head_;
    Buf out_norm_;
    std::vector<LayerWeights> layer_;
    Buf tokens_;
    Buf xf_, logits_, vlog_;
    Buf amax_, amax_v_, amax_i_, verify_amax_;
    Buf top16_v_, top16_i_, top16_scr_;
    int * h_pos_ = nullptr;
    uint32_t * h_tokens_ = nullptr;
    uint32_t * h_amax_ = nullptr;
    uint32_t * h_verify_amax_ = nullptr;
    float * h_top16_v_ = nullptr;
    uint32_t * h_top16_i_ = nullptr;
    uint32_t * d_verify_amax_map_ = nullptr;
    bool verify_amax_mapped_ready_ = false;
    bool tree_verify_ = false;
    bool tree_enabled_ = false;
    int * h_tree_dep_ = nullptr;  // [2][kMaxVerifyN]: node depths, node parents (d_tree_dep the same)
    uint16_t * h_tree_anc_ = nullptr;
    int * h_tree_path_ = nullptr;
    void * h_tp_proj_[2][2]{{nullptr, nullptr}, {nullptr, nullptr}};
    void * h_tp_amax_[2][2]{{nullptr, nullptr}, {nullptr, nullptr}};
    void * h_tp_q16_[2][2]{{nullptr, nullptr}, {nullptr, nullptr}};
    void * h_tp_q16s_[2][2]{{nullptr, nullptr}, {nullptr, nullptr}};
    float * h_tp_best_v_ = nullptr;
    uint32_t * h_tp_best_i_ = nullptr;
    float * h_tp_hlog1_ = nullptr;
    void * h_tp_dfl_x_ = nullptr;
    float * h_tp_dfl_v1_ = nullptr;
    uint32_t * h_tp_dfl_i1_ = nullptr;
    bool host_stage_busy_ = false;
    std::string kernels_tag_;
    int64_t reused_ = -1;  // prompt_reused()
    int continuation_ = 0;
    bool prompt_cache_ = false;
    struct Gen {
        uint32_t tok = 0, pos = 0, count = 0;
        std::vector<uint32_t> out;
        bool done = true;
        std::chrono::steady_clock::time_point t1;
        uint64_t prefill_us = 0;
        spec::SpecCounters n;
        int req_drafts = 0;
    };
    struct SlotState {
        std::vector<MuseVmmBuffer> kc, vc;
        std::vector<MuseVmmBuffer> kc_s, vc_s;
        std::vector<uint32_t> cached;
        std::vector<uint32_t> held_seq;
        size_t held_plen = 0;
        uint32_t cont_committed = 0;
        uint32_t turn_end = 0;  // --prompt-cache: length of the prompt the running or last answer followed (0: not kept)
        HostWindow model_window, drafter_window;
        Gen gen;
        SamplingParams sp;
        bool ignore_eos = false;
        bool cut = false;
        std::mt19937_64 rng{0};
        Dflash2WidthPolicy width_policy;
        Dflash2TreePolicy tree_policy;
        std::vector<PendingImage> mm_pending;
    };
    std::vector<SlotState> slot_;
    SlotState & sl() { return slot_[size_t(cur_slot_)]; }
    const SlotState & sl() const { return slot_[size_t(cur_slot_)]; }
    SlotState & sl(int s) { return slot_.at(size_t(s)); }
    const SlotState & sl(int s) const { return slot_.at(size_t(s)); }

    // The decode step is the shared runner (spec_runner.hpp). The anchor joins the output in the step that reads it, an
    // end-of-sequence token never does.
    struct StepRule : spec::SpecRule {
        static constexpr bool anchor_in_output = false;
        static constexpr size_t spare_context = 1;
    };
    using Runner = spec::SpecRunner<StepRule>;
    struct SlotOps;  // muse_spec.cpp
    struct StepOps;
    Runner runner_;
    Runner::Seq sequence(SlotState & st) { return {st.gen.out, st.gen.tok, st.gen.pos, st.gen.count, context_}; }
    bool greedy_head(const SlotState & st) const;     // the argmax decides: no logits to the host
    bool draws_top16(const SlotState & st) const;     // sampled from the head's top 16
    int draft_depth(const SlotState & st) const;      // most drafts of a step, before the answer's and the context's limits
    void inject_kept(int rows, uint32_t pos);         // the kept rows' features to the current slot's drafter
    uint32_t pick_verify_row(SlotState & st, int row);  // from the full logits of one verify row

    struct BatchSeg {
        int slot = 0;
        int off = 0;
        int n = 0;
        uint32_t pos = 0;
    };

    // DFlash2 speculative decoding drafter (-md), hosted on drafter_rank().
    std::unique_ptr<Dflash2Drafter> drafter_;
    size_t image_bytes_ = 0;    // one card: working memory of the largest image (0: no --mmproj)
    bool skip_drafter_ = false;  // muse_plan_images: no room for it
    void release_drafter(const char * why);
    // One card, full: the drafter's memory goes to a long chat's K/V. The next chat with room for both loads it again.
    std::string draft_path_;
    bool told_old_error_ = false;
    size_t parked_bytes_ = 0;  // > 0: parked, and what it needs
    void park_drafter();
    void unpark_drafter(uint32_t prompt);
    std::vector<int> feat_slot_;
    Buf feat_;
    Buf feat_recv_;
    Buf dfl_tok_;
    Buf dfl_emb_0_;
    uint32_t * h_dfl_tok_ = nullptr;
    uint32_t * d_dfl_tok_map_ = nullptr;
    int max_drafts_ = 0;
    int batch_exact_col_cap_ = 64;
    bool fixed_drafts_ = false;
    bool env_draft_cap_ = false;
    bool skip_feat_tap_ = false;
    int feat_rows_ = 0;
    bool capture_feat_ = true;

    // QSA (--qsa-from, muse_qsa.hpp): null without it
    std::unique_ptr<MuseQsa, MuseQsaDelete> qsa_;
    int qsa_from_opt_ = 0;
    bool qsa_prompt_ = false;  // reading a prompt: every row dense
    uint32_t qsa_sparse_ = 0;  // the sparse rows of the step being run, a bit each
    void qsa_open(const GgufFile & f, int from);
    void qsa_buffers(int budget);
    uint32_t qsa_begin(uint32_t pos, int n);
    void qsa_end(uint32_t pos, int n);
    void qsa_accept(const int * path, int m);
    uint64_t qsa_epoch() const;
    void qsa_index(uint32_t l, const bf16 * x, int n);
    void qsa_attend(uint32_t l, const bf16 * q, const bf16 * gate, size_t gate_stride, void * out, int n, mk::PrepOut mode);

    // Multimodal prompt-image seam (implemented in muse_input.cpp when TQLLM_MUSE_HAS_INPUT is set).
    Buf mm_img_;
    size_t mm_img_rows_ = 0;

    DevCtx & cur() { return devs_[size_t(active_rank_)]; }
    const DevCtx & cur() const { return devs_[size_t(active_rank_)]; }
    int last_rank() const { return int(devs_.size()) - 1; }
    int head_rank() const { return tp_mode_ ? 0 : last_rank(); }
    int drafter_rank() const { return tp_mode_ ? 0 : last_rank(); }

    MuseEngine(const std::string & path, const std::string & tokpath, uint32_t ctx,
               const std::string & draft = {}, const std::string & kv_format = {},
               bool split_layers = false, const std::vector<uint32_t> & split_at = {},
               const std::vector<int> & device_override = {}, bool split_tp = false, int slots = 1,
               int embed_host = -1, int qsa_from = 0, size_t image_bytes = 0,
               bool exact = true, bool exact_strict = false,
               int prefill_int8 = -1, int prefill_fp8 = -1);
    MuseEngine(const GgufFile & f, const std::string & tokpath, uint32_t ctx,
               const std::string & draft = {}, const std::string & kv_format = {},
               bool split_layers = false, const std::vector<uint32_t> & split_at = {},
               const std::vector<int> & device_override = {}, bool split_tp = false, int slots = 1,
               int embed_host = -1, int qsa_from = 0, size_t image_bytes = 0,
               bool exact = true, bool exact_strict = false,
               int prefill_int8 = -1, int prefill_fp8 = -1);
    ~MuseEngine() override;

    void init_from_gguf(const GgufFile & f, const std::string & draft = {});
    void plan_devices_and_kv(const GgufFile & f, const std::string & draft);
    bool can_tp2(const GgufFile & f) const;
    void load_tp(const GgufFile & f);
    void allocate_tp();
    Dflash2Drafter::HeadTopkFn dfl_head_topk_1gpu();
    Dflash2Drafter::HeadTopkFn dfl_head_topk_tp();
    Dflash2Drafter::HeadTopkTp2Fn dfl_head_topk_tp2();
    Dflash2Drafter::EmbedDevFn dfl_embed_dev();
    void embed_gather_mat(const Mat & emb, const uint32_t * dtok, int n, bf16 * out);
    void forward_tp_body_range(uint32_t l_beg, uint32_t l_end, int n, int seq_hint, bool head, bool all_rows,
                               bool need_full_logits, uint32_t pos, bool load_rank1_tok = false);
    void forward_tp_body(int n, int seq_hint, bool head, bool all_rows, bool need_full_logits, uint32_t pos,
                         bool load_rank1_tok = false);
    void forward_tp(const uint32_t * ids, int n, uint32_t pos, bool head, bool all_rows);
    void copy_rank_to_rank(int src_r, const void * src_ptr, int dst_r, void * dst_ptr, size_t bytes);
    void gather_remote_dflash_features(int n);
    void open_drafter(const std::string & path);
    uint64_t graph_warmup_capture_count() const;
    Dflash2Drafter::EmbedFn dfl_embed();
    Dflash2Drafter::HeadFn dfl_head();
    Dflash2Drafter::HeadTopkFn dfl_head_topk_nvf4();
    void ensure_slot_kv(int s, uint32_t end_pos);
    uint32_t step_end(size_t pos) const { return uint32_t(std::min<size_t>(pos + kMaxVerifyN, context_)); }
    size_t missing_kv(int s, uint32_t end_pos) const;
    bool make_room(int slot);  // gives back what the slot can do without: step graphs, another chat's K/V, the drafter; false: nothing left
    void drop_old_error();
    void load_step_kernels();
    bool drop_idle_slot(int except);  // gives back the K/V one finished slot keeps for reuse; false: there is none
    void shrink_slot_kv(int s, uint32_t keep_pos);
    void cleanup_cuda();
    // follow-up turns (muse_turns.cpp)
    MuseRingState model_ring(const SlotState & st) const;
    MuseRingState drafter_ring(const SlotState & st) const;
    MuseTurnReuse turn_reuse(const SlotState & st, const std::vector<uint32_t> & prompt) const;
    void begin_turn(SlotState & st, uint32_t prompt_len);
    void keep_turn_end(int slot, uint32_t written, uint32_t next);  // before a step to `next`: copy a ring it could take the prompt's end from
    void return_to_turn_end(int slot, const MuseTurnReuse & plan);
    void copy_model_window(SlotState & st, bool to_host);
    template <class Fn> void for_each_ring_plane(SlotState & st, Fn && fn);
    const void * put_raw(const void * h, size_t bytes);
    void * alloc_host_embed(size_t bytes);
    const void * host_embed_dev_ptr() const;
    Upload uploader();
    Buf upload_norm(const GgufFile & f, const std::string & name);
    Mat load_matrix_raw(uint32_t type, const std::vector<char> & raw, int rows, int cols, const std::string & name);
    Mat load_matrix(const GgufFile & f, const std::string & name, int rows, int cols);
    void load_token_embed(const GgufFile & f, bool tp_mode);
    void load(const GgufFile & f);
    void allocate();

    mk::PrepOut layer_attn_prep_mode(uint32_t l) const;
    mk::PrepOut layer_ffn_prep_mode(uint32_t l) const;
    mk::PrepOut head_prep_mode() const;
    void embed_gather(const uint32_t * dtok, int n, bf16 * out);
    void prep_input(Basis b, const bf16 * x, int cols, int n, cudaStream_t s_override = nullptr);
    void gemm_dequant_cublas(const Mat & m, const __half * xh, bf16 * output, int n);
    void linear_prepared(const Mat & m, const bf16 * fallback_in, bf16 * output, int n, mk::PrepOut prepared_mode, bool exact_verify = false);
    void linear(const Mat & m, const bf16 * input, bf16 * output, int n, const bf16 * & xh_src, Basis & xh_basis, bool exact_verify = false);
    void linear_head_prepared(const bf16 * last_bf16, mk::PrepOut mode);
    void linear_head_verify_prepared(const bf16 * rows_bf16, mk::PrepOut mode, int n);
    void forward_rank_body(int r, int n, int seq_hint, bool head, bool all_rows, uint32_t pos);
    bool uses_mapped_verify_amax(int n, bool head, bool all_rows, bool need_full_logits) const;
    void forward(const uint32_t * ids, int n, uint32_t pos, bool head, bool all_rows = false);
    void forward_batched(const uint32_t * ids, int total_n, const std::vector<BatchSeg> & segs);
    void run(const uint32_t * ids, int n, uint32_t pos, bool head);
    uint32_t read_greedy_amax();
    uint32_t pick_host_logits(SlotState & st, const float * h, const std::vector<uint32_t> & recent, uint32_t sample_pos);
    uint32_t pick_top16(const SlotState & st, int row, const std::vector<uint32_t> & recent, uint32_t sample_pos) const;
    uint32_t pick(const std::vector<uint32_t> & recent, uint32_t sample_pos);
    void read_verify_top16(int n);

    // Chunk-image injection seam for M2 muse_input.cpp.
    bool has_active_images_in_range(uint32_t pos, int n) const;
    void apply_chunk_images(uint32_t pos, int n, bf16 * x);

    uint32_t step(uint32_t id, uint32_t pos, bool sample, float *) override;
    const float * logits() const override { return logits_.as<float>(); }
    const float * verify_logits() const override { return vlog_.p ? vlog_.as<float>() : nullptr; }
    bool prefill_state(const std::vector<uint32_t> & tokens, uint32_t pos) override;
    std::string kernels() const override { return kernels_tag_; }
    int slots() const override { return slots_; }
    bool has_drafter() const override { return drafter_ != nullptr; }
    bool incremental() const override { return true; }
    void select_slot(int s) override;
    void set_ignore_eos(bool on) override { sl().ignore_eos = on; }
    void set_tree(bool on);
    // images beside a drafter on a full card: the drafter's memory goes to the image, and answers go on without drafts
    MemoryLoans * memory_loans() override { return image_bytes_ ? this : nullptr; }
    int lend_device_memory(size_t bytes) override;
    void return_device_memory() noexcept override {}
    void set_continuation(int phase) override;
    void set_prompt_cache(bool on);
    bool prompt_cache_enabled() const override { return prompt_cache_; }
    void set_sampling(float t, float top_p, int top_k, uint64_t seed, float presence) override;
    void set_penalties(float repeat, float frequency) override;
    uint32_t prefix_reuse(int s, const std::vector<uint32_t> & p) const override;
    int64_t prompt_reused() const override { return reused_; }
    uint32_t prefix_reuse(int s, const std::vector<uint32_t> & p, const std::vector<PromptImage> & images) const override;
    using Engine::share_kept;
    bool share_kept(const std::vector<uint32_t> & p, const std::vector<PromptImage> & images) override;
    void set_prompt_images(const std::vector<PromptImage> & images) override;
    void spec_begin(const std::vector<uint32_t> & prompt, uint32_t count, int req_drafts) override;
    bool spec_advance() override;
    void spec_step(const int * ids, int n, bool * done) override;
    void spec_abort(int s) override;
    void spec_stop() override;
    bool spec_cut(int s) const override { return s >= 0 && s < slots_ && slot_[size_t(s)].cut; }
    std::vector<uint32_t> spec_finish(uint64_t * stats) override;
    const std::vector<uint32_t> & spec_tokens(int s) const override { return slot_.at(size_t(s)).gen.out; }
    void verify(const uint32_t * t, int n, uint32_t pos, uint32_t * next) override;
    void verify_dev(int n, uint32_t pos, const uint32_t * h_drafts, uint32_t anchor, uint32_t * next);
    void verify_tree(const int * toks, const int * deps, const uint16_t * anc, int n, uint32_t pos, uint32_t * next);
    void compact_tree_state(int slot, uint32_t pos, const int * path, int m, bool compact_feat);
    void read_verify_amax(int n, uint32_t * dst);
    void commit(int) override {}
    void synchronize() override;
    uint32_t layers() const override { return hp.n_layer; }
    uint32_t hidden() const override { return hp.n_embd; }
    uint32_t vocab() const override { return hp.vocab_size; }
    uint32_t eos() const override { return tok_.eos_id(); }
    uint32_t context() const override { return context_; }
    // Embedding sizes: single-table host RAM / per-GPU VRAM (head offload is not wired on Muse).
    EngineMemory memory_report() const override;
    // KV bytes the format and context call for (logical plane sizes), independent of VMM rounding and what is mapped now
    size_t kv_planned_bytes() const { return kv_planned_bytes_; }
};

}  // namespace muse_detail

std::unique_ptr<muse_detail::MuseEngine> make_muse_engine_gguf(const GgufFile & f, const std::string & tokenizer, uint32_t context,
                                              const std::string & draft = {}, const std::string & kv_format = {},
                                              bool split_layers = false, const std::vector<uint32_t> & split_at = {},
                                              const std::vector<int> & device_override = {}, bool split_tp = false,
                                              int slots = 1, int embed_host = -1, int qsa_from = 0, size_t image_bytes = 0,
                                              bool exact = true, bool exact_strict = false,
                                              int prefill_int8 = -1, int prefill_fp8 = -1);

}  // namespace tqllm
