#pragma once
// Internal Muse Glimmer GPU engine declaration, multi-GPU in-process layer split, and multimodal chunk-image hook seam.
// Definitions live in muse_engine.cpp, muse_multigpu.cpp, and muse_input.cpp.
#include "attention_gen.cuh"
#include "dequant.hpp"
#include "dev_alloc.cuh"
#include "dflash2_drafter.hpp"
#include "engine.hpp"
#include "int8_gemm.cuh"
#include "layer_split.hpp"
#include "muse_arch.hpp"
#include "muse_kernels.cuh"
#include "quant_kernels.cuh"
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
#include <map>
#include <memory>
#include <random>
#include <set>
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
    std::vector<Buf> pool;
    Buf x, norm, qkvg, q, attn, proj, gate_up, mlp;
    Buf xh, gemm_w, gemm_c, part, dpos;
    std::unique_ptr<tqllm_cuda::Int8Gemm> i8;
    Buf i8_sw;
    size_t gemm_w_elems = 0;
    int i8_min_n = 256;
    std::vector<uint32_t> local_tap_layers;
    Buf feat_stage;
    std::map<std::tuple<int, int, int>, cudaGraphExec_t> graphs;
};

struct MuseEngine;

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

struct MuseEngine final : Engine {
    MuseHparams hp;
    uint32_t context_ = 0;
    int rows_ = 512;
    int swa_ring_ = 0;
    std::string kv_format_opt_;
    int k_bits_ = 16;
    int v_bits_ = 16;
    size_t kv_total_bytes_ = 0;

    bool split_layers_ = false;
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
    std::vector<Buf> kc_, vc_;
    std::vector<Buf> kc_s_, vc_s_;
    Buf tokens_;
    Buf xf_, logits_, vlog_;
    Buf amax_, amax_v_, amax_i_, verify_amax_;
    int * h_pos_ = nullptr;
    uint32_t * h_tokens_ = nullptr;
    uint32_t * h_amax_ = nullptr;
    uint32_t * h_verify_amax_ = nullptr;
    bool host_stage_busy_ = false;
    bool decode_warmed_ = false;
    std::set<std::pair<int, int>> warmed_graphs_;
    std::string kernels_tag_;
    std::vector<uint32_t> cached_;
    struct Gen {
        uint32_t tok = 0, pos = 0, count = 0;
        std::vector<uint32_t> out;
        bool done = true;
        std::chrono::steady_clock::time_point t1;
        uint64_t prefill_us = 0, steps = 0;
        uint64_t draft_proposed = 0, draft_accepted = 0;
    } gen_;
    SamplingParams sp_;
    bool ignore_eos_ = false;
    std::mt19937_64 rng_{0};

    // DFlash2 speculative decoding drafter (-md), hosted on last_rank().
    std::unique_ptr<Dflash2Drafter> drafter_;
    std::vector<int> feat_slot_;
    Buf feat_;
    Buf feat_recv_;
    Buf dfl_tok_;
    Buf dfl_emb_0_;
    uint32_t * h_dfl_tok_ = nullptr;
    int max_drafts_ = 0;
    int feat_rows_ = 0;

    // Multimodal prompt-image seam (implemented in muse_input.cpp when TQLLM_MUSE_HAS_INPUT is set).
    std::vector<PendingImage> mm_pending_;
    Buf mm_img_;
    size_t mm_img_rows_ = 0;

    DevCtx & cur() { return devs_[size_t(active_rank_)]; }
    const DevCtx & cur() const { return devs_[size_t(active_rank_)]; }
    int last_rank() const { return int(devs_.size()) - 1; }

    MuseEngine(const std::string & path, const std::string & tokpath, uint32_t ctx,
               const std::string & draft = {}, const std::string & kv_format = {},
               bool split_layers = false, const std::vector<uint32_t> & split_at = {},
               const std::vector<int> & device_override = {});
    MuseEngine(const GgufFile & f, const std::string & tokpath, uint32_t ctx,
               const std::string & draft = {}, const std::string & kv_format = {},
               bool split_layers = false, const std::vector<uint32_t> & split_at = {},
               const std::vector<int> & device_override = {});
    ~MuseEngine() override;

    void init_from_gguf(const GgufFile & f, const std::string & draft = {});
    void plan_devices_and_kv(const GgufFile & f, const std::string & draft);
    void copy_rank_to_rank(int src_r, const void * src_ptr, int dst_r, void * dst_ptr, size_t bytes);
    void gather_remote_dflash_features(int n);
    void open_drafter(const std::string & path);
    Dflash2Drafter::EmbedFn dfl_embed();
    Dflash2Drafter::HeadFn dfl_head();
    void cleanup_cuda();
    const void * put_raw(const void * h, size_t bytes);
    Upload uploader();
    Buf upload_norm(const GgufFile & f, const std::string & name);
    Mat load_matrix_raw(uint32_t type, const std::vector<char> & raw, int rows, int cols, const std::string & name);
    Mat load_matrix(const GgufFile & f, const std::string & name, int rows, int cols);
    Mat load_embed(const GgufFile & f);
    void load(const GgufFile & f);
    void allocate();

    mk::PrepOut layer_attn_prep_mode(uint32_t l) const;
    mk::PrepOut layer_ffn_prep_mode(uint32_t l) const;
    mk::PrepOut head_prep_mode() const;
    void embed_gather(const uint32_t * dtok, int n, bf16 * out);
    void prep_input(Basis b, const bf16 * x, int cols, int n);
    void gemm_dequant_cublas(const Mat & m, const __half * xh, bf16 * output, int n);
    void linear_prepared(const Mat & m, const bf16 * fallback_in, bf16 * output, int n, mk::PrepOut prepared_mode);
    void linear(const Mat & m, const bf16 * input, bf16 * output, int n, const bf16 * & xh_src, Basis & xh_basis);
    void linear_head_prepared(const bf16 * last_bf16, mk::PrepOut mode);
    void linear_head_verify_prepared(const bf16 * rows_bf16, mk::PrepOut mode, int n);
    void forward_rank_body(int r, int n, int seq_hint, bool head, bool all_rows, uint32_t pos);
    void forward(const uint32_t * ids, int n, uint32_t pos, bool head, bool all_rows = false);
    void run(const uint32_t * ids, int n, uint32_t pos, bool head);
    uint32_t read_greedy_amax();
    uint32_t pick(const std::vector<uint32_t> & recent);

    // Chunk-image injection seam for M2 muse_input.cpp.
    bool has_active_images_in_range(uint32_t pos, int n) const;
    void apply_chunk_images(uint32_t pos, int n, bf16 * x);

    uint32_t step(uint32_t id, uint32_t pos, bool sample, float *) override;
    const float * logits() const override { return logits_.as<float>(); }
    const float * verify_logits() const override { return vlog_.p ? vlog_.as<float>() : nullptr; }
    bool prefill_state(const std::vector<uint32_t> & tokens, uint32_t pos) override;
    std::string kernels() const override { return kernels_tag_; }
    bool incremental() const override { return true; }
    bool has_chunked_prefill() const override { return true; }
    void set_ignore_eos(bool on) override { ignore_eos_ = on; }
    void set_sampling(float t, float top_p, int top_k, uint64_t seed, float presence) override;
    void set_penalties(float repeat, float frequency) override;
    uint32_t prefix_reuse(int, const std::vector<uint32_t> & p) const override;
    uint32_t prefix_reuse(int s, const std::vector<uint32_t> & p, const std::vector<PromptImage> & images) const override;
    using Engine::share_kept;
    bool share_kept(const std::vector<uint32_t> & p, const std::vector<PromptImage> & images) override;
    void set_prompt_images(const std::vector<PromptImage> & images) override;
    void spec_begin(const std::vector<uint32_t> & prompt, uint32_t count, int) override;
    bool spec_advance() override;
    std::vector<uint32_t> spec_finish(uint64_t * stats) override;
    const std::vector<uint32_t> & spec_tokens(int) const override { return gen_.out; }
    void verify(const uint32_t * t, int n, uint32_t pos, uint32_t * next) override;
    void commit(int) override {}
    void synchronize() override;
    uint32_t layers() const override { return hp.n_layer; }
    uint32_t hidden() const override { return hp.n_embd; }
    uint32_t vocab() const override { return hp.vocab_size; }
    uint32_t eos() const override { return tok_.eos_id(); }
    uint32_t context() const override { return context_; }
    size_t kv_token_bytes() const override;
    size_t kv_device_bytes() const override { return kv_total_bytes_; }
};

}  // namespace muse_detail

std::unique_ptr<Engine> make_muse_engine_gguf(const GgufFile & f, const std::string & tokenizer, uint32_t context,
                                              const std::string & draft = {}, const std::string & kv_format = {},
                                              bool split_layers = false, const std::vector<uint32_t> & split_at = {},
                                              const std::vector<int> & device_override = {});

}  // namespace tqllm
