// Gemma 4 CUDA engine (dense E2B, E4B, 12B, 31B): hybrid SWA/global attention with KV-sharing,
// proportional partial RoPE, Per-Layer Embeddings (PLE), GeGLU, direct-weight RMSNorm + unscaled v_norm,
// and final logit softcapping. Reuses tqllm's WeightFormat registry, MappedGguf, cuBLAS, and CUDA graphs.
#include "device_free_cuda.hpp"
#include "gemma4_engine.hpp"
#include "gemma4_arch.hpp"
#include "gemma4_kernels.cuh"
#include "gemma4_layout.hpp"

#include "dequant.hpp"
#include "dev_alloc.cuh"
#include "gguf_mapped.hpp"
#include "graph_runner.hpp"
#include "host_staging.hpp"
#if TQLLM_ENABLE_MONGRELKV
#include "mongrelkv_cache.hpp"
#endif
#include "one_token_engine.hpp"
#include "quant_kernels.cuh"
#include "token_sampling.hpp"
#include "tqllm/tokenizer.hpp"
#include "weight_format.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <list>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tqllm {
namespace {

using bf16 = __nv_bfloat16;
namespace gk = tqllm_gemma4;

constexpr int kDefaultChunkRows = 1024;
constexpr int kMaxAttnSplits = 64;
constexpr int kGraphBucketStep = 512;
constexpr size_t kMaxDecodeGraphs = 16;

void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("gemma4: ") + cudaGetErrorString(e));
    }
}

void cb(cublasStatus_t e) {
    if (e != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("gemma4: cuBLAS call failed: " + std::to_string(static_cast<int>(e)));
    }
}

using tqllm_cuda::DevBuf;

uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

std::string blk_name(uint32_t layer, const char * suffix) {
    return "blk." + std::to_string(layer) + "." + suffix;
}

// A projection matrix: dense BF16/FP16 on device (`dense` or non-owning `dense_view`),
// or a WeightFormat-managed quantized matrix (`m` with backing buffers in `pool_`).
struct WeightMat {
    DevBuf dense;
    const void * dense_view = nullptr;  // non-null aliases dense.p or a shared buffer (tied lm_head)
    Mat m;
    bool use_fmt = false;

    const void * dense_ptr() const { return dense_view ? dense_view : dense.p; }
};

struct LayerWeights {
    bool is_swa = false;
    bool has_kv = true;
    uint32_t kv_source = 0;
    bool uses_k_as_v = false;
    uint32_t head_dim = 0;
    uint32_t n_head_kv = 0;
    uint32_t n_ff = 0;
    float out_scale = 1.0f;

    DevBuf attn_norm;
    DevBuf q_norm;
    DevBuf k_norm;
    DevBuf attn_post_norm;
    DevBuf ffn_norm;
    DevBuf ffn_post_norm;
    DevBuf ple_post_norm;

    WeightMat wq;
    WeightMat wk;
    WeightMat wv;
    WeightMat wo;
    WeightMat gate;
    WeightMat up;
    WeightMat gate_up;
    bool fused_gate_up = false;
    WeightMat down;
    WeightMat ple_gate;
    WeightMat ple_proj;
};

struct Gemma4Engine final : OneTokenEngine, MongrelKvInjector {
    std::unique_ptr<MappedGguf> mapped_;
    Gemma4TensorInventory inv_;
    Gemma4Hparams hp_;
    uint32_t context_ = 0;
    int rows_ = kDefaultChunkRows;
    bool fp16_ = false;  // compute capability < 8 (Volta sm_70): FP16 cuBLAS weights/GEMM
    bool any_quant_ = false;
    bool embd_on_device_ = false;
    bool embd_from_lm_head_i8_ = false;
    bool ple_embd_on_device_ = false;

    cudaStream_t stream_{};
    cublasHandle_t blas_{};
    FullStepGraphRunner<int> graph_runner_;
    Tokenizer tok_;

    std::vector<DevBuf> pool_;
    DevBuf embd_;
    DevBuf ple_embd_q8_;
    DevBuf out_norm_;
    DevBuf rope_freqs_;
    DevBuf ple_proj_norm_;
    WeightMat ple_model_proj_;
    WeightMat lm_head_;
    std::vector<LayerWeights> layers_;

    // Hybrid KV cache: allocated only for has_kv(il) layers; shared layers read donor's buffers.
    std::vector<DevBuf> kc_;
    std::vector<DevBuf> vc_;
    std::vector<uint32_t> kv_cap_;
    uint32_t min_swa_cap_ = 0;
    bool first_ok_ = false;  // logits_ holds the last spec_begin's final prompt position (first_logits)
    // MongrelKV sparse global-only injection & speculative rollback boundary state.
    MongrelKvSpecGuard mk_guard_;
#if TQLLM_ENABLE_MONGRELKV
    uint32_t swa_skip_lo_ = 0;
    uint32_t swa_skip_hi_ = 0;
    std::vector<uint8_t> swa_skip_layer_;
#endif
    DevBuf d_swa_min_pos_;  // persistent [n_layer] int32 device table preserving CUDA decode graphs
#if TQLLM_ENABLE_MONGRELKV
    StripedCopy mk_upload_;
    struct MkGpuLayerSlab {
        uint16_t layer_id = 0;
        size_t offset_elems = 0;
        size_t k_bytes = 0;
        size_t v_bytes = 0;
        DevBuf k;
        DevBuf v;
    };
    struct MkGpuCacheEntry {
        MongrelKvGpuCacheKey key;
        uint32_t new_position = 0;
        uint32_t swa_skip_lo = 0;
        uint32_t swa_skip_hi = 0;
        std::vector<uint16_t> skipped_swa_layers;
        std::vector<MkGpuLayerSlab> layers;
        size_t total_bytes = 0;
    };
    std::list<MkGpuCacheEntry> mk_gpu_cache_;
    size_t mk_gpu_cache_bytes_ = 0;
    MongrelKvGpuCacheLimits mk_gpu_cache_limits_{
        kMongrelKvGpuCacheMaxEntries, kMongrelKvGpuCacheMaxBytes, kMongrelKvGpuCacheMinFreeBytes};
    MongrelKvGpuCacheStats mk_gpu_cache_stats_{};
    int mk_test_fault_ = 0;
#endif

    // Workspace buffers
    uint32_t max_qd_ = 0;
    uint32_t max_kd_ = 0;
    uint32_t max_hd_ = 0;
    uint32_t max_ff_ = 0;
    size_t max_dq_elems_ = 0;

    DevBuf x_, norm_, q_, k_, v_, attn_, proj_, gate_, up_, gate_up_, mlp_;
    DevBuf ple_tok_, ple_mproj_, ple_layers_, ple_gate_, ple_gated_;
    DevBuf xh_, out16_, dq_, logits_, vlog_, amax_, part_, dpos_, tokens_;
    PassInputs inputs_;                   // token ids and position of a pass
    StagePair<uint16_t> host_emb_stage_;  // BF16 rows of the tables that stay in system memory
    StagePair<uint16_t> host_ple_stage_;

    std::vector<uint32_t> cached_;

    Gemma4Engine(const std::string & path, const std::string & tokpath, uint32_t ctx, int slots)
        : context_(ctx), rows_(std::min<int>(kDefaultChunkRows, static_cast<int>(ctx))) {
        if (!context_) {
            throw std::invalid_argument("gemma4: context must be positive");
        }
        if (slots != 1) {
            throw std::invalid_argument("gemma4: currently supports one slot (--np 1)");
        }

        int dev = 0;
        cudaDeviceProp prop{};
        ck(cudaGetDevice(&dev));
        ck(cudaGetDeviceProperties(&prop, dev));
        if (prop.major < 7) {
            throw std::runtime_error("gemma4: requires compute capability 7.0 or newer");
        }
        fp16_ = prop.major < 8;

        ck(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        try {
            {
                GraphCachePolicy gpol{};
                gpol.max_slots = kMaxDecodeGraphs;
                gpol.warmup_hits = 1;
                gpol.retry_clear_on_oom = true;
                GraphRunnerHooks ghooks{};
                ghooks.tag = "gemma4";
                graph_runner_.configure(gpol, std::move(ghooks));
            }
            cb(cublasCreate(&blas_));
            cb(cublasSetStream(blas_, stream_));
            cb(cublasSetMathMode(blas_, CUBLAS_TENSOR_OP_MATH));

            mapped_ = std::make_unique<MappedGguf>(path);
            inv_ = gemma4_validate_layout(mapped_->file());
            hp_ = inv_.hparams;

            if (hp_.has_moe()) {
                throw std::runtime_error(
                    "gemma4: MoE checkpoints (" + std::string(gemma4_variant_name(hp_.variant)) +
                    ") are not supported by the Phase 1c dense engine");
            }
            for (uint32_t i = 0; i < hp_.n_layer; ++i) {
                if (hp_.head_dim_k(i) > 512) {
                    throw std::runtime_error("gemma4: head_dim > 512 is not supported");
                }
            }

            tok_.load(tokpath.empty() ? path : tokpath);
            load_weights();
            allocate_workspace();
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~Gemma4Engine() override {
        cleanup();
    }

    void cleanup() noexcept {
        if (stream_) {
            (void) cudaStreamSynchronize(stream_);
        }
        graph_runner_.clear();
        inputs_.reset();
        host_emb_stage_.reset();
        host_ple_stage_.reset();
#if TQLLM_ENABLE_MONGRELKV
        mk_gpu_cache_.clear();
        mk_gpu_cache_bytes_ = 0;
        mk_upload_.reset();
#endif
        if (blas_) {
            cublasDestroy(blas_);
            blas_ = nullptr;
        }
        if (stream_) {
            cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
    }

    std::vector<float> read_f32_host(const std::string & name) const {
        const auto & f = mapped_->file();
        const auto & t = f.tensors.at(name);
        const GgufBytes bytes = mapped_->tensor(name);
        uint64_t n = 1;
        for (uint64_t d : t.ne) {
            n *= d;
        }
        std::vector<float> out(static_cast<size_t>(n));
        if (t.type == GGML_F32) {
            std::memcpy(out.data(), bytes.data, static_cast<size_t>(n) * sizeof(float));
        } else {
            dequantize_host(t.type, bytes.data, out.data(), static_cast<int64_t>(n));
        }
        return out;
    }

    DevBuf upload_f32(const std::string & name) const {
        const std::vector<float> vals = read_f32_host(name);
        DevBuf b(vals.size() * sizeof(float));
        if (!vals.empty()) {
            ck(cudaMemcpy(b.p, vals.data(), vals.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
        return b;
    }

    WeightMat load_matrix(const std::string & name, bool track_dq = true) {
        const auto & f = mapped_->file();
        const auto & t = f.tensors.at(name);
        const int cols = static_cast<int>(t.ne[0]);
        const int rows = static_cast<int>(t.ne[1]);
        const GgufBytes bytes = mapped_->tensor(name);

        WeightMat w;
        if (t.type == GGML_BF16 && !fp16_) {
            w.dense = DevBuf(bytes.size);
            ck(cudaMemcpy(w.dense.p, bytes.data, bytes.size, cudaMemcpyHostToDevice));
            w.dense_view = w.dense.p;
            return w;
        }
        if (t.type == GGML_BF16 && fp16_) {
            const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
            const auto * src = reinterpret_cast<const uint16_t *>(bytes.data);
            std::vector<__half> h(n);
            for (size_t i = 0; i < n; ++i) {
                uint32_t u = static_cast<uint32_t>(src[i]) << 16;
                float fv = 0.0f;
                std::memcpy(&fv, &u, 4);
                h[i] = __float2half_rn(fv);
            }
            w.dense = DevBuf(n * sizeof(__half));
            ck(cudaMemcpy(w.dense.p, h.data(), n * sizeof(__half), cudaMemcpyHostToDevice));
            w.dense_view = w.dense.p;
            return w;
        }

        const WeightFormat * fmt = nullptr;
        if (t.type == GGML_Q8_0 && (cols % 64) == 0 && tqllm::has_mma_m16n8()) {
            // Compact Q8E (1 FP16 scale per 32 weights, 34 B/block vs 36 B/block I8H): 6% less decode bandwidth.
            fmt = expert_weight_format(t.type);
        }
        if (!fmt) {
            fmt = weight_format(t.type);
        }
        if (!fmt) {
            throw std::runtime_error(
                "gemma4: unsupported GGUF weight type " + std::to_string(t.type) + " for " + name);
        }
        std::vector<char> raw(bytes.data, bytes.data + bytes.size);
        const Upload up = [this](const void * host, size_t nbytes) -> const void * {
            DevBuf b(nbytes);
            if (nbytes) {
                ck(cudaMemcpy(b.p, host, nbytes, cudaMemcpyHostToDevice));
            }
            const void * ptr = b.p;
            pool_.push_back(std::move(b));
            return ptr;
        };
        w.m = fmt->load(raw, rows, cols, up, stream_);
        w.use_fmt = true;
        any_quant_ = any_quant_ || (t.type != GGML_BF16 && t.type != GGML_F16 && t.type != GGML_F32);
        if (track_dq) {
            max_dq_elems_ = std::max(max_dq_elems_, static_cast<size_t>(rows) * static_cast<size_t>(cols));
        }
        return w;
    }

    bool try_load_matrix_pair(const std::string & name_a, const std::string & name_b, WeightMat & out) {
        const auto & f = mapped_->file();
        const auto & ta = f.tensors.at(name_a);
        const auto & tb = f.tensors.at(name_b);
        if (ta.type != tb.type || ta.ne[0] != tb.ne[0] || ta.ne[1] != tb.ne[1]) {
            return false;
        }
        const int cols = static_cast<int>(ta.ne[0]);
        const int rows_each = static_cast<int>(ta.ne[1]);
        const int rows_tot = rows_each * 2;
        const GgufBytes ba = mapped_->tensor(name_a);
        const GgufBytes bb = mapped_->tensor(name_b);

        if (ta.type == GGML_BF16 && !fp16_) {
            out.dense = DevBuf(ba.size + bb.size);
            ck(cudaMemcpy(out.dense.p, ba.data, ba.size, cudaMemcpyHostToDevice));
            ck(cudaMemcpy(static_cast<char *>(out.dense.p) + ba.size, bb.data, bb.size, cudaMemcpyHostToDevice));
            out.dense_view = out.dense.p;
            return true;
        }
        if (ta.type == GGML_BF16 && fp16_) {
            return false;
        }
        const WeightFormat * fmt = nullptr;
        if (ta.type == GGML_Q8_0 && (cols % 64) == 0 && tqllm::has_mma_m16n8()) {
            fmt = expert_weight_format(ta.type);
        }
        if (!fmt) {
            fmt = weight_format(ta.type);
        }
        if (!fmt) {
            return false;
        }
        std::vector<char> raw(ba.size + bb.size);
        std::memcpy(raw.data(), ba.data, ba.size);
        std::memcpy(raw.data() + ba.size, bb.data, bb.size);
        const Upload up = [this](const void * host, size_t nbytes) -> const void * {
            DevBuf b(nbytes);
            if (nbytes) {
                ck(cudaMemcpy(b.p, host, nbytes, cudaMemcpyHostToDevice));
            }
            const void * ptr = b.p;
            pool_.push_back(std::move(b));
            return ptr;
        };
        out.m = fmt->load(raw, rows_tot, cols, up, stream_);
        out.use_fmt = true;
        any_quant_ = any_quant_ || (ta.type != GGML_BF16 && ta.type != GGML_F16 && ta.type != GGML_F32);
        max_dq_elems_ = std::max(max_dq_elems_, static_cast<size_t>(rows_tot) * static_cast<size_t>(cols));
        return true;
    }

    void load_weights() {
        const auto & f = mapped_->file();

        // Token embedding: keep on device when BF16 (allows tied lm_head sharing + fast device gather).
        // For quantized token_embd.weight, gather rows on host via MappedGguf::gather_rows.
        const auto & tok_t = f.tensors.at("token_embd.weight");
        if (tok_t.type == GGML_BF16) {
            const GgufBytes bytes = mapped_->tensor("token_embd.weight");
            embd_ = DevBuf(bytes.size);
            ck(cudaMemcpy(embd_.p, bytes.data, bytes.size, cudaMemcpyHostToDevice));
            embd_on_device_ = true;
        } else {
            mapped_->advise_random("token_embd.weight");
            embd_on_device_ = false;
        }

        if (!inv_.tied_output) {
            lm_head_ = load_matrix("output.weight", false);
        } else if (embd_on_device_ && !fp16_) {
            lm_head_.dense_view = embd_.p;
            lm_head_.use_fmt = false;
        } else {
            lm_head_ = load_matrix("token_embd.weight", false);
            if (lm_head_.use_fmt && (lm_head_.m.type == 1000 || lm_head_.m.type == 1020)) {
                embd_from_lm_head_i8_ = true;
                embd_on_device_ = true;
            }
        }

        out_norm_ = upload_f32("output_norm.weight");

        if (hp_.has_global_layers()) {
            rope_freqs_ = upload_f32("rope_freqs.weight");
        }

        if (hp_.has_ple()) {
            mapped_->advise_random("per_layer_token_embd.weight");
            ple_model_proj_ = load_matrix("per_layer_model_proj.weight", true);
            ple_proj_norm_ = upload_f32("per_layer_proj_norm.weight");
        }

        layers_.resize(hp_.n_layer);
        for (uint32_t i = 0; i < hp_.n_layer; ++i) {
            const auto & lay = inv_.layers[i];
            auto & L = layers_[i];
            L.is_swa = lay.is_swa;
            L.has_kv = lay.has_kv;
            L.kv_source = lay.kv_source;
            L.uses_k_as_v = lay.uses_k_as_v;
            L.head_dim = lay.head_dim;
            L.n_head_kv = lay.n_head_kv;
            L.n_ff = lay.n_ff;

            max_hd_ = std::max(max_hd_, L.head_dim);
            max_qd_ = std::max(max_qd_, hp_.n_head * L.head_dim);
            max_kd_ = std::max(max_kd_, L.n_head_kv * L.head_dim);
            max_ff_ = std::max(max_ff_, L.n_ff);

            L.attn_norm = upload_f32(blk_name(i, "attn_norm.weight"));
            L.wq = load_matrix(blk_name(i, "attn_q.weight"));
            L.wo = load_matrix(blk_name(i, "attn_output.weight"));
            L.q_norm = upload_f32(blk_name(i, "attn_q_norm.weight"));
            L.attn_post_norm = upload_f32(blk_name(i, "post_attention_norm.weight"));

            if (L.has_kv) {
                L.wk = load_matrix(blk_name(i, "attn_k.weight"));
                L.k_norm = upload_f32(blk_name(i, "attn_k_norm.weight"));
                if (!L.uses_k_as_v) {
                    L.wv = load_matrix(blk_name(i, "attn_v.weight"));
                }
            }

            if (lay.has_layer_out_scale) {
                const std::vector<float> sc = read_f32_host(blk_name(i, "layer_output_scale.weight"));
                if (!sc.empty()) {
                    L.out_scale = sc[0];
                }
            }

            L.ffn_norm = upload_f32(blk_name(i, "ffn_norm.weight"));
            L.down = load_matrix(blk_name(i, "ffn_down.weight"));
            const bool can_fuse_gu = !(L.down.use_fmt && L.down.m.fmt->basis() == Basis::Tq4Rot128);
            if (can_fuse_gu && try_load_matrix_pair(blk_name(i, "ffn_gate.weight"), blk_name(i, "ffn_up.weight"), L.gate_up)) {
                L.fused_gate_up = true;
            } else {
                L.gate = load_matrix(blk_name(i, "ffn_gate.weight"));
                L.up = load_matrix(blk_name(i, "ffn_up.weight"));
            }
            L.ffn_post_norm = upload_f32(blk_name(i, "post_ffw_norm.weight"));

            if (hp_.has_ple()) {
                L.ple_gate = load_matrix(blk_name(i, "inp_gate.weight"));
                L.ple_proj = load_matrix(blk_name(i, "proj.weight"));
                L.ple_post_norm = upload_f32(blk_name(i, "post_norm.weight"));
            }
        }
        // Upload per_layer_token_embd.weight to GPU when Q8_0 and plenty of VRAM headroom remains,
        // eliminating host gather + pageable H2D sync on every decode/prefill step.
        if (hp_.has_ple()) {
            const auto & pt = f.tensors.at("per_layer_token_embd.weight");
            const GgufBytes pbytes = mapped_->tensor("per_layer_token_embd.weight");
            if (pt.type == GGML_Q8_0) {
                if (tqllm::driver_free_bytes() > pbytes.size + (2ULL << 30)) {
                    ple_embd_q8_ = DevBuf(pbytes.size);
                    ck(cudaMemcpy(ple_embd_q8_.p, pbytes.data, pbytes.size, cudaMemcpyHostToDevice));
                    ple_embd_on_device_ = true;
                }
            }
        }
        ck(cudaStreamSynchronize(stream_));
    }

    void allocate_workspace() {
        const size_t R = static_cast<size_t>(rows_);
        const size_t H = static_cast<size_t>(hp_.n_embd);
        const size_t QD = static_cast<size_t>(max_qd_);
        const size_t KD = static_cast<size_t>(max_kd_);
        const size_t FF = static_cast<size_t>(max_ff_);
        const size_t PLE = static_cast<size_t>(hp_.n_embd_per_layer);
        const size_t PLE_TOT = PLE * static_cast<size_t>(hp_.n_layer);

        x_ = DevBuf(R * H * sizeof(bf16));
        norm_ = DevBuf(R * H * sizeof(bf16));
        q_ = DevBuf(R * QD * sizeof(bf16));
        k_ = DevBuf(R * KD * sizeof(bf16));
        v_ = DevBuf(R * KD * sizeof(bf16));
        attn_ = DevBuf(R * QD * sizeof(bf16));
        proj_ = DevBuf(R * H * sizeof(bf16));
        gate_ = DevBuf(R * FF * sizeof(bf16));
        up_ = DevBuf(R * FF * sizeof(bf16));
        gate_up_ = DevBuf(R * FF * 2u * sizeof(bf16));
        mlp_ = DevBuf(R * FF * sizeof(bf16));

        const size_t max_in = std::max({H, QD, FF, PLE});
        const size_t max_out = std::max({H, QD, KD, FF * 2u, PLE_TOT});
        xh_ = DevBuf(R * max_in * sizeof(__half));
        out16_ = DevBuf(R * max_out * sizeof(__half));
        if (max_dq_elems_ > 0) {
            dq_ = DevBuf(max_dq_elems_ * sizeof(__half));
        }

        if (hp_.has_ple()) {
            ple_tok_ = DevBuf(R * PLE_TOT * sizeof(bf16));
            ple_mproj_ = DevBuf(R * PLE_TOT * sizeof(bf16));
            ple_layers_ = DevBuf(R * PLE_TOT * sizeof(bf16));
            ple_gate_ = DevBuf(R * PLE * sizeof(bf16));
            ple_gated_ = DevBuf(R * PLE * sizeof(bf16));
            if (!ple_embd_on_device_) {
                host_ple_stage_.reserve(R * PLE_TOT, "gemma4: per-layer embedding staging");
            }
        }
        if (!embd_on_device_) {
            host_emb_stage_.reserve(R * H, "gemma4: embedding staging");
        }

        logits_ = DevBuf(static_cast<size_t>(hp_.vocab_size) * sizeof(float));
        amax_ = DevBuf(sizeof(uint32_t));
        dpos_ = DevBuf(sizeof(int));
        d_swa_min_pos_ = DevBuf(static_cast<size_t>(hp_.n_layer) * sizeof(int));
        ck(cudaMemsetAsync(d_swa_min_pos_.p, 0, static_cast<size_t>(hp_.n_layer) * sizeof(int), stream_));
        tokens_ = DevBuf(R * sizeof(uint32_t));
        inputs_.reserve(R, "gemma4: token staging");
        part_ = DevBuf(gk::attention_swa_split_floats(static_cast<int>(hp_.n_head), static_cast<int>(max_hd_),
                                                      kMaxAttnSplits) *
                       sizeof(float));

        // Allocate hybrid KV caches for KV-producing layers only (shared layers reuse donor).
        kc_.resize(hp_.n_layer);
        vc_.resize(hp_.n_layer);
        kv_cap_.assign(hp_.n_layer, 0);
        for (uint32_t i = 0; i < hp_.n_layer; ++i) {
            const auto & L = layers_[i];
            if (!L.has_kv) {
                continue;
            }
            const uint32_t cap = L.is_swa ? std::min<uint32_t>(context_, hp_.n_swa + static_cast<uint32_t>(rows_))
                                          : context_;
            kv_cap_[i] = cap;
            if (L.is_swa && (min_swa_cap_ == 0 || cap < min_swa_cap_)) {
                min_swa_cap_ = cap;
            }
            const size_t bytes = static_cast<size_t>(cap) * static_cast<size_t>(L.n_head_kv) *
                                 static_cast<size_t>(L.head_dim) * sizeof(bf16);
            kc_[i] = DevBuf(bytes);
            vc_[i] = DevBuf(bytes);
        }
    }

    void prepare_input_basis(Basis basis, const bf16 * input, int in, int n) {
        if (basis == Basis::Plain) {
            gk::bf16_to_f16(input, xh_.as<__half>(), static_cast<size_t>(n) * static_cast<size_t>(in), stream_);
        } else if (basis == Basis::Tq3Rot32) {
            tqllm_cuda::tq3_rotate_h(input, xh_.as<__half>(), in, n, stream_);
        } else if (basis == Basis::Tq4Rot128) {
            tqllm_cuda::tq4_rotate_h(input, xh_.as<__half>(), in, n, stream_);
        }
    }

    void linear_from_prepared_xh(const WeightMat & wm, int out, int in, bf16 * output, int n) {
        const WeightFormat * fmt = wm.m.fmt;
        const __half * xh = xh_.as<__half>();
        if (n <= fmt->max_matvec_cols()) {
            fmt->matvec(wm.m, xh, output, n, stream_);
            return;
        }
        if (n <= 128 && fmt->has_gemm()) {
            fmt->gemm(wm.m, xh, output, n, stream_);
            return;
        }
        const float alpha = 1.0f;
        const float beta = 0.0f;
        fmt->dequant_h(wm.m, dq_.as<__half>(), stream_);
        cb(cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &alpha, dq_.p, CUDA_R_16F, in, xh_.p,
                        CUDA_R_16F, in, &beta, out16_.p, CUDA_R_16F, out, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        gk::f16_to_bf16(out16_.as<__half>(), output, static_cast<size_t>(n) * static_cast<size_t>(out), stream_);
    }

    void linear(const WeightMat & wm, int out, int in, const bf16 * input, bf16 * output, int n) {
        if (wm.use_fmt) {
            prepare_input_basis(wm.m.fmt->basis(), input, in, n);
            linear_from_prepared_xh(wm, out, in, output, n);
            return;
        }
        const float alpha = 1.0f;
        const float beta = 0.0f;
        if (fp16_) {
            gk::bf16_to_f16(input, xh_.as<__half>(), static_cast<size_t>(n) * static_cast<size_t>(in), stream_);
            cb(cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &alpha, wm.dense_ptr(), CUDA_R_16F, in,
                            xh_.p, CUDA_R_16F, in, &beta, out16_.p, CUDA_R_16F, out, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            gk::f16_to_bf16(out16_.as<__half>(), output, static_cast<size_t>(n) * static_cast<size_t>(out), stream_);
            return;
        }
        cb(cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &alpha, wm.dense_ptr(), CUDA_R_16BF, in,
                        input, CUDA_R_16BF, in, &beta, output, CUDA_R_16BF, out, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    void linear_f32(const WeightMat & wm, int out, int in, const bf16 * input, float * output, int n) {
        if (wm.use_fmt) {
            prepare_input_basis(wm.m.fmt->basis(), input, in, n);
            wm.m.fmt->matvec_f32(wm.m, xh_.as<__half>(), output, n, stream_);
            return;
        }
        const float alpha = 1.0f;
        const float beta = 0.0f;
        if (fp16_) {
            gk::bf16_to_f16(input, xh_.as<__half>(), static_cast<size_t>(n) * static_cast<size_t>(in), stream_);
            cb(cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &alpha, wm.dense_ptr(), CUDA_R_16F, in,
                            xh_.p, CUDA_R_16F, in, &beta, output, CUDA_R_32F, out, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            return;
        }
        cb(cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &alpha, wm.dense_ptr(), CUDA_R_16BF, in,
                        input, CUDA_R_16BF, in, &beta, output, CUDA_R_32F, out, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    void stage_host_inputs(const uint32_t * ids, int n) {
        std::vector<uint64_t> row_ids(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            row_ids[static_cast<size_t>(i)] = static_cast<uint64_t>(ids[i]);
        }

        if (!embd_on_device_) {
            const std::vector<float> rows_f32 = mapped_->gather_rows("token_embd.weight", row_ids);
            const float emb_scale = std::sqrt(static_cast<float>(hp_.n_embd));
            const size_t total = rows_f32.size();
            uint16_t * stage = host_emb_stage_.next(total, "gemma4: embedding staging");
            for (size_t i = 0; i < total; ++i) {
                stage[i] = f32_to_bf16_bits(rows_f32[i] * emb_scale);
            }
            ck(cudaMemcpyAsync(x_.p, stage, total * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_));
            host_emb_stage_.sent(stream_, "gemma4: embedding copy");
        }

        if (hp_.has_ple() && !ple_embd_on_device_) {
            const std::vector<float> ple_f32 = mapped_->gather_rows("per_layer_token_embd.weight", row_ids);
            const size_t total = ple_f32.size();
            uint16_t * stage = host_ple_stage_.next(total, "gemma4: per-layer embedding staging");
            for (size_t i = 0; i < total; ++i) {
                stage[i] = f32_to_bf16_bits(ple_f32[i]);
            }
            ck(cudaMemcpyAsync(ple_tok_.p, stage, total * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_));
            host_ple_stage_.sent(stream_, "gemma4: per-layer embedding copy");
        }
    }

    void forward_body(int n, int seq_hint, uint32_t pos, bool head, bool in_graph) {
        const int H = static_cast<int>(hp_.n_embd);
        const int NH = static_cast<int>(hp_.n_head);
        const float eps = hp_.f_norm_rms_eps;
        const int * dp = dpos_.as<int>();

        bf16 * x = x_.as<bf16>();
        bf16 * nr = norm_.as<bf16>();
        bf16 * q = q_.as<bf16>();
        bf16 * k = k_.as<bf16>();
        bf16 * v = v_.as<bf16>();
        bf16 * at = attn_.as<bf16>();
        bf16 * pr = proj_.as<bf16>();
        bf16 * ga = gate_.as<bf16>();
        bf16 * up = up_.as<bf16>();
        bf16 * gu = gate_up_.as<bf16>();
        bf16 * ml = mlp_.as<bf16>();

        if (embd_from_lm_head_i8_) {
            const int sc_grp = (lm_head_.m.type == 1020) ? 32 : 16;
            gk::embed_gather_i8_scale(static_cast<const int8_t *>(lm_head_.m.p),
                                      static_cast<const __half *>(lm_head_.m.aux), sc_grp,
                                      tokens_.as<uint32_t>(), x, n, H, std::sqrt(static_cast<float>(H)), stream_);
        } else if (embd_on_device_) {
            gk::embed_gather_scale(embd_.as<bf16>(), tokens_.as<uint32_t>(), x, n, H,
                                   std::sqrt(static_cast<float>(H)), stream_);
        }

        const int ple_dim = static_cast<int>(hp_.n_embd_per_layer);
        if (hp_.has_ple()) {
            const int ple_total = ple_dim * static_cast<int>(hp_.n_layer);
            if (ple_embd_on_device_) {
                gk::ple_gather_q8_0(ple_embd_q8_.as<uint8_t>(), tokens_.as<uint32_t>(),
                                    ple_tok_.as<bf16>(), n, ple_total, stream_);
            }
            linear(ple_model_proj_, ple_total, H, x, ple_mproj_.as<bf16>(), n);
            gk::ple_prepare_inputs(ple_mproj_.as<bf16>(), ple_tok_.as<bf16>(), ple_proj_norm_.as<float>(),
                                   ple_layers_.as<bf16>(), n, static_cast<int>(hp_.n_layer), ple_dim, H, eps, stream_);
        }

        for (uint32_t il = 0; il < hp_.n_layer; ++il) {
            const auto & L = layers_[il];
            const int HD = static_cast<int>(L.head_dim);
            const int NKV = static_cast<int>(L.n_head_kv);
            const int QD = NH * HD;
            const int KD = NKV * HD;
            const int FF = static_cast<int>(L.n_ff);
            const float rope_base = hp_.layer_rope_base(il);
            const float * freq_factors = L.is_swa ? nullptr : rope_freqs_.as<float>();

            // 1. Attention block
            const bool attn_plain_fmt = L.wq.use_fmt && L.wq.m.fmt->basis() == Basis::Plain &&
                                        (!L.has_kv || (L.wk.use_fmt && L.wk.m.fmt->basis() == Basis::Plain &&
                                                       (L.uses_k_as_v || (L.wv.use_fmt && L.wv.m.fmt->basis() == Basis::Plain))));
            if (attn_plain_fmt) {
                gk::rmsnorm_f32w_to_f16(x, L.attn_norm.as<float>(), xh_.as<__half>(), n, H, eps, stream_);
                linear_from_prepared_xh(L.wq, QD, H, q, n);
                gk::prep_q_norm_rope(q, L.q_norm.as<float>(), n, NH, HD, dp, eps, rope_base, freq_factors, HD, stream_);
                if (L.has_kv) {
                    linear_from_prepared_xh(L.wk, KD, H, k, n);
                    const bf16 * v_src = k;
                    if (!L.uses_k_as_v) {
                        linear_from_prepared_xh(L.wv, KD, H, v, n);
                        v_src = v;
                    }
                    gk::prep_kv_write(k, v_src, L.k_norm.as<float>(), kc_[il].as<bf16>(), vc_[il].as<bf16>(), n, NKV, HD,
                                      dp, static_cast<int>(kv_cap_[il]), eps, rope_base, freq_factors, HD, stream_);
                }
            } else {
                gk::rmsnorm_f32w(x, L.attn_norm.as<float>(), nr, n, H, eps, stream_);
                linear(L.wq, QD, H, nr, q, n);
                gk::prep_q_norm_rope(q, L.q_norm.as<float>(), n, NH, HD, dp, eps, rope_base, freq_factors, HD, stream_);
                if (L.has_kv) {
                    linear(L.wk, KD, H, nr, k, n);
                    const bf16 * v_src = k;
                    if (!L.uses_k_as_v) {
                        linear(L.wv, KD, H, nr, v, n);
                        v_src = v;
                    }
                    gk::prep_kv_write(k, v_src, L.k_norm.as<float>(), kc_[il].as<bf16>(), vc_[il].as<bf16>(), n, NKV, HD,
                                      dp, static_cast<int>(kv_cap_[il]), eps, rope_base, freq_factors, HD, stream_);
                }
            }

            const uint32_t donor = L.kv_source;
            const int swa_win = L.is_swa ? static_cast<int>(hp_.n_swa) : 0;
#if TQLLM_ENABLE_MONGRELKV
            // Pass k_min_pos = 0 inside CUDA graph capture so launch topology (direct vs split-K)
            // stays invariant across normal and sparse MKKV requests while d_swa_min_pos_ masks on
            // device. In eager/prefill mode, pass the host bound as a span-sizing hint so short
            // suffixes retain the reduced-span direct decode path.
            const int k_min_hint = in_graph ? 0 : gemma4_effective_swa_min_pos(
                L.is_swa, donor, swa_skip_layer_, swa_skip_lo_, swa_skip_hi_, pos);
#else
            (void) pos;
            (void) in_graph;
            constexpr int k_min_hint = 0;
#endif
            const int * d_k_min = (L.is_swa && d_swa_min_pos_.p) ? (d_swa_min_pos_.as<int>() + donor) : nullptr;
            gk::attention_swa(q, kc_[donor].as<bf16>(), vc_[donor].as<bf16>(), at, n, NH, NKV, HD, dp,
                              static_cast<int>(kv_cap_[donor]), swa_win, hp_.f_attention_scale,
                              (n == 1) ? part_.as<float>() : nullptr, kMaxAttnSplits, seq_hint, stream_,
                              k_min_hint, d_k_min);

            linear(L.wo, H, QD, at, pr, n);
            gk::post_norm_residual_add(x, pr, L.attn_post_norm.as<float>(), n, H, eps, 1.0f, stream_);

            // 2. Dense GeGLU FFN block
            if (L.fused_gate_up) {
                if (L.gate_up.use_fmt && L.gate_up.m.fmt->basis() == Basis::Plain) {
                    gk::rmsnorm_f32w_to_f16(x, L.ffn_norm.as<float>(), xh_.as<__half>(), n, H, eps, stream_);
                    linear_from_prepared_xh(L.gate_up, FF * 2, H, gu, n);
                } else {
                    gk::rmsnorm_f32w(x, L.ffn_norm.as<float>(), nr, n, H, eps, stream_);
                    linear(L.gate_up, FF * 2, H, nr, gu, n);
                }
                if (L.down.use_fmt && L.down.m.fmt->basis() == Basis::Plain) {
                    gk::geglu_packed_to_f16(gu, xh_.as<__half>(), n, FF, stream_);
                    linear_from_prepared_xh(L.down, H, FF, pr, n);
                } else {
                    gk::geglu_packed(gu, ml, n, FF, stream_);
                    linear(L.down, H, FF, ml, pr, n);
                }
            } else {
                gk::rmsnorm_f32w(x, L.ffn_norm.as<float>(), nr, n, H, eps, stream_);
                linear(L.gate, FF, H, nr, ga, n);
                linear(L.up, FF, H, nr, up, n);
                if (L.down.use_fmt && L.down.m.fmt->basis() == Basis::Tq4Rot128 && (FF % 128) == 0) {
                    gk::geglu_rot128(ga, up, xh_.as<__half>(), n, FF, stream_);
                    linear_from_prepared_xh(L.down, H, FF, pr, n);
                } else if (L.down.use_fmt && L.down.m.fmt->basis() == Basis::Plain) {
                    gk::geglu_to_f16(ga, up, xh_.as<__half>(), static_cast<size_t>(n) * static_cast<size_t>(FF), stream_);
                    linear_from_prepared_xh(L.down, H, FF, pr, n);
                } else {
                    gk::geglu(ga, up, ml, static_cast<size_t>(n) * static_cast<size_t>(FF), stream_);
                    linear(L.down, H, FF, ml, pr, n);
                }
            }
            const float ffn_scale = hp_.has_ple() ? 1.0f : L.out_scale;
            gk::post_norm_residual_add(x, pr, L.ffn_post_norm.as<float>(), n, H, eps, ffn_scale, stream_);

            // 3. Per-Layer Embedding (PLE) gate + proj + post_norm + residual + layer_output_scale
            if (hp_.has_ple()) {
                const bf16 * ple_in = ple_layers_.as<bf16>() +
                                      static_cast<size_t>(il) * static_cast<size_t>(n) * static_cast<size_t>(ple_dim);
                linear(L.ple_gate, ple_dim, H, x, ple_gate_.as<bf16>(), n);
                if (L.ple_proj.use_fmt && L.ple_proj.m.fmt->basis() == Basis::Plain) {
                    gk::geglu_to_f16(ple_gate_.as<bf16>(), ple_in, xh_.as<__half>(),
                                     static_cast<size_t>(n) * static_cast<size_t>(ple_dim), stream_);
                    linear_from_prepared_xh(L.ple_proj, H, ple_dim, pr, n);
                } else {
                    gk::ple_gate_mul(ple_gate_.as<bf16>(), ple_in, ple_gated_.as<bf16>(),
                                     static_cast<size_t>(n) * static_cast<size_t>(ple_dim), stream_);
                    linear(L.ple_proj, H, ple_dim, ple_gated_.as<bf16>(), pr, n);
                }
                gk::ple_combine_residual(x, pr, L.ple_post_norm.as<float>(), n, H, eps, L.out_scale, stream_);
            }
        }

        if (head) {
            const bf16 * last_h = x + static_cast<size_t>(n - 1) * static_cast<size_t>(H);
            if (lm_head_.use_fmt && lm_head_.m.fmt->basis() == Basis::Plain) {
                gk::rmsnorm_f32w_to_f16(last_h, out_norm_.as<float>(), xh_.as<__half>(), 1, H, eps, stream_);
                lm_head_.m.fmt->matvec_f32(lm_head_.m, xh_.as<__half>(), logits_.as<float>(), 1, stream_);
            } else {
                gk::rmsnorm_f32w(last_h, out_norm_.as<float>(), nr, 1, H, eps, stream_);
                linear_f32(lm_head_, static_cast<int>(hp_.vocab_size), H, nr, logits_.as<float>(), 1);
            }
            if (hp_.f_final_logit_softcapping > 0.0f) {
                gk::logit_softcap(logits_.as<float>(), static_cast<int>(hp_.vocab_size),
                                  hp_.f_final_logit_softcapping, stream_);
            }
            gk::argmax_f32(logits_.as<float>(), static_cast<int>(hp_.vocab_size), amax_.as<uint32_t>(), stream_);
        }
    }

    void forward(const uint32_t * ids, int n, uint32_t pos, bool head) {
        first_ok_ = false;  // logits_ is about to hold another position
        if (n < 1 || n > rows_ || static_cast<uint64_t>(pos) + static_cast<uint64_t>(n) > context_) {
            throw std::runtime_error("gemma4: token block outside context");
        }
        for (int i = 0; i < n; ++i) {
            if (ids[i] >= hp_.vocab_size) {
                throw std::runtime_error("gemma4: token id outside vocabulary");
            }
        }
        inputs_.send(ids, static_cast<size_t>(n), pos, tokens_.p, dpos_.p, stream_, "gemma4: token copy");
        if (!embd_on_device_ || (hp_.has_ple() && !ple_embd_on_device_)) {
            stage_host_inputs(ids, n);
        }

        if (n == 1 && head) {
            const int bucket = std::min(static_cast<int>(context_),
                                        (static_cast<int>(pos) / kGraphBucketStep + 1) * kGraphBucketStep);
            graph_runner_.run(
                stream_, bucket, uint64_t(0),
                [&] { forward_body(1, bucket, pos, true, /*in_graph=*/true); },
                [&] { forward_body(1, static_cast<int>(pos) + 1, pos, true, /*in_graph=*/false); });
            return;
        }
        forward_body(n, static_cast<int>(pos) + n, pos, head, /*in_graph=*/false);
    }

    void run_chunks(const uint32_t * ids, int n, uint32_t pos, bool head) {
        for (int off = 0; off < n; off += rows_) {
            const int chunk = std::min(rows_, n - off);
            const bool last = (off + chunk == n);
            forward(ids + off, chunk, pos + static_cast<uint32_t>(off), head && last);
        }
    }

    uint32_t pick(const std::vector<uint32_t> & recent) override {
        if (sp_.temperature <= 0.0f && !sp_.penalized()) {
            uint32_t best = 0;
            ck(cudaMemcpyAsync(&best, amax_.p, sizeof(best), cudaMemcpyDeviceToHost, stream_));
            ck(cudaStreamSynchronize(stream_));
            return best;
        }
        std::vector<float> h(hp_.vocab_size);
        ck(cudaMemcpyAsync(h.data(), logits_.p, h.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        ck(cudaStreamSynchronize(stream_));

        if (sp_.temperature <= 0.0f) {
            const size_t r0 = recent.size() > static_cast<size_t>(kPresenceLastN) ? recent.size() - kPresenceLastN : 0;
            for (size_t i = r0; i < recent.size(); ++i) {
                const uint32_t tid = recent[i];
                if (tid >= hp_.vocab_size) {
                    continue;
                }
                if (sp_.repeat != 1.0f) {
                    h[tid] = h[tid] > 0.0f ? (h[tid] / sp_.repeat) : (h[tid] * sp_.repeat);
                }
                h[tid] -= sp_.frequency + sp_.presence;
            }
            return static_cast<uint32_t>(std::max_element(h.begin(), h.end()) - h.begin());
        }

        std::vector<uint32_t> idx(hp_.vocab_size);
        std::iota(idx.begin(), idx.end(), 0u);
        std::partial_sort(idx.begin(), idx.begin() + 16, idx.end(),
                          [&](uint32_t a, uint32_t b) { return h[a] > h[b]; });
        float l16[16];
        uint32_t i16[16];
        for (int i = 0; i < 16; ++i) {
            i16[i] = idx[static_cast<size_t>(i)];
            l16[i] = h[i16[i]];
        }
        return draw(top_dist(l16, i16, sp_, recent), rng_);
    }

    uint32_t step(uint32_t id, uint32_t pos, bool sample, float *) override {
        forward(&id, 1, pos, sample);
        if (cached_.size() > pos) {
            cached_.resize(pos);
        }
        if (cached_.size() == pos) {
            cached_.push_back(id);
        }
        if (!sample) {
            return 0;
        }
        uint32_t best = 0;
        ck(cudaMemcpyAsync(&best, amax_.p, sizeof(best), cudaMemcpyDeviceToHost, stream_));
        ck(cudaStreamSynchronize(stream_));
        return best;
    }

    bool prefill_state(const std::vector<uint32_t> & tokens, uint32_t pos) override {
        if (tokens.empty()) {
            return true;
        }
        run_chunks(tokens.data(), static_cast<int>(tokens.size()), pos, false);
        if (cached_.size() > pos) {
            cached_.resize(pos);
        }
        if (cached_.size() == pos) {
            cached_.insert(cached_.end(), tokens.begin(), tokens.end());
        }
        return true;
    }

    void verify(const uint32_t * t, int n, uint32_t pos, uint32_t * next) override {
        if (mk_guard_.active() && !mk_guard_.can_verify_at(pos)) {
            throw std::invalid_argument("gemma4 verify: position falls inside protected MongrelKV prefix");
        }
        if (n < 1 || n > 8) {
            throw std::invalid_argument("gemma4 verify: requires 1..8 tokens");
        }
        if (!vlog_.p) {
            vlog_ = DevBuf(static_cast<size_t>(8) * static_cast<size_t>(hp_.vocab_size) * sizeof(float));
        }
        for (int i = 0; i < n; ++i) {
            next[i] = step(t[i], pos + static_cast<uint32_t>(i), true, nullptr);
            ck(cudaMemcpyAsync(vlog_.as<float>() + static_cast<size_t>(i) * static_cast<size_t>(hp_.vocab_size),
                               logits_.p, static_cast<size_t>(hp_.vocab_size) * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream_));
        }
        ck(cudaStreamSynchronize(stream_));
    }

    void commit(int) override {}
    // logprobs / option-code readouts (session.hpp read_first_logprobs): the full-vocabulary logits, after the final logit
    // softcap, of the last spec_begin's final prompt position, as HF Gemma 4 returns them. false once decoding moved on.
    bool first_logits(std::vector<float> & out) const override {
        if (!first_ok_) return false;
        out.resize(hp_.vocab_size);
        ck(cudaMemcpyAsync(out.data(), logits_.p, out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        ck(cudaStreamSynchronize(stream_));
        return true;
    }
    const float * logits() const override { return logits_.as<float>(); }
    const float * verify_logits() const override { return vlog_.p ? vlog_.as<float>() : nullptr; }

    MongrelKvInjector * mongrel_kv_injector() override {
#if TQLLM_ENABLE_MONGRELKV
        return this;
#else
        return nullptr;
#endif
    }

    MongrelKvCapabilities mongrel_kv_capabilities() const override {
        MongrelKvCapabilities caps;
#if TQLLM_ENABLE_MONGRELKV
        caps.supports_mongrel_kv = true;
        caps.supports_hybrid = false;
        caps.format = "mkkv";
        for (uint32_t il = 0; il < hp_.n_layer; ++il) {
            if (il < layers_.size() && layers_[il].has_kv) {
                caps.attn_layers.push_back(il);
            }
        }
#endif
        return caps;
    }

    MongrelKvGpuCacheStats mongrel_kv_gpu_cache_stats() const override {
#if TQLLM_ENABLE_MONGRELKV
        MongrelKvGpuCacheStats st = mk_gpu_cache_stats_;
        st.entries = mk_gpu_cache_.size();
        st.bytes = mk_gpu_cache_bytes_;
        return st;
#else
        return {};
#endif
    }

    void set_mongrel_kv_gpu_cache_limits(const MongrelKvGpuCacheLimits & limits) override {
#if TQLLM_ENABLE_MONGRELKV
        mk_gpu_cache_limits_ = limits;
        if (!mk_gpu_cache_.empty() &&
            (mk_gpu_cache_.size() > mk_gpu_cache_limits_.max_entries ||
             mk_gpu_cache_bytes_ > mk_gpu_cache_limits_.max_bytes)) {
            (void) cudaStreamSynchronize(stream_);
            (void) cudaGetLastError();
            while (!mk_gpu_cache_.empty() &&
                   (mk_gpu_cache_.size() > mk_gpu_cache_limits_.max_entries ||
                    mk_gpu_cache_bytes_ > mk_gpu_cache_limits_.max_bytes)) {
                mk_gpu_cache_bytes_ -= mk_gpu_cache_.back().total_bytes;
                mk_gpu_cache_.pop_back();
                ++mk_gpu_cache_stats_.evictions;
            }
            if (mk_gpu_cache_.empty()) mk_gpu_cache_bytes_ = 0u;
        }
#else
        (void) limits;
#endif
    }

    void inject_mongrel_kv_test_fault(int mode) override {
#if TQLLM_ENABLE_MONGRELKV
        mk_test_fault_ = mode;
#else
        (void) mode;
#endif
    }

    std::string inject_mongrel_kv(int slot, const MongrelKvVerifiedPage & page) override {
#if !TQLLM_ENABLE_MONGRELKV
        (void) slot; (void) page;
        return "mongrel_kv_disabled: built without MongrelKV support (rebuild with -DTQLLM_MONGRELKV=ON)";
#else
        if (slot != 0) return "gemma4: invalid slot for MongrelKV injection";
        if (page.format != MongrelKvFormat::Mkkv) {
            return "mongrel_kv_unsupported_architecture: Gemma 4 supports MKKV sparse KV pages only";
        }
        // Phase 1: build exact layer contract & stage/rebase on host (zero GPU mutation on error).
        if (page.pos_offset != 0) {
            return "mongrel_kv_invalid: Gemma4Engine requires pos_offset=0 (non-zero pos_offset without warmed [0..pos_offset) prefix prefill is rejected fail-closed)";
        }

        const uint64_t geom_hash = (static_cast<uint64_t>(hp_.n_layer) << 40u) ^
                                   (static_cast<uint64_t>(hp_.n_embd) << 24u) ^
                                   (static_cast<uint64_t>(hp_.n_head) << 12u) ^
                                   static_cast<uint64_t>(hp_.n_swa);
        const uint64_t cur_gen = page.cache_generation;
        const bool use_gpu_cache = (cur_gen != 0u);
        MongrelKvGpuCacheKey cache_key;
        if (use_gpu_cache) {
            // Drop stale GPU cache entries if host caches were invalidated (export/delete).
            for (auto it = mk_gpu_cache_.begin(); it != mk_gpu_cache_.end(); ) {
                if (it->key.cache_generation != cur_gen) {
                    mk_gpu_cache_bytes_ -= it->total_bytes;
                    it = mk_gpu_cache_.erase(it);
                    ++mk_gpu_cache_stats_.evictions;
                } else {
                    ++it;
                }
            }
            cache_key = MongrelKvGpuCacheKey::from_verified(page, context_, geom_hash, cur_gen);
        }

        // Keep the host SWA table alive through stream synchronization (both normal and rollback paths).
        std::vector<int32_t> h_swa_min;
        auto apply_swa_table = [&](const std::vector<uint16_t> & skipped, uint32_t lo, uint32_t hi) {
            h_swa_min = gemma4_build_swa_min_pos_table(hp_.n_layer, skipped, lo, hi);
            ck(cudaMemcpyAsync(d_swa_min_pos_.p, h_swa_min.data(),
                               h_swa_min.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        };

        auto rollback_device_state = [&](const std::vector<std::tuple<uint16_t, size_t, size_t, size_t>> & touched) noexcept {
            (void) cudaStreamSynchronize(stream_);
            (void) cudaGetLastError();
            mk_upload_.reset();
            for (const auto & [lid, off_el, kb, vb] : touched) {
                if (lid < kc_.size() && kc_[lid].p && kb > 0u) {
                    (void) cudaMemsetAsync(kc_[lid].as<uint16_t>() + off_el, 0, kb, stream_);
                }
                if (lid < vc_.size() && vc_[lid].p && vb > 0u) {
                    (void) cudaMemsetAsync(vc_[lid].as<uint16_t>() + off_el, 0, vb, stream_);
                }
            }
            if (d_swa_min_pos_.p) {
                (void) cudaMemsetAsync(d_swa_min_pos_.p, 0, static_cast<size_t>(hp_.n_layer) * sizeof(int32_t), stream_);
            }
            (void) cudaStreamSynchronize(stream_);
            (void) cudaGetLastError();
            cached_.clear();
            first_ok_ = false;
            swa_skip_lo_ = 0;
            swa_skip_hi_ = 0;
            swa_skip_layer_.clear();
            mk_guard_.disarm();
            ++mk_gpu_cache_stats_.rollbacks;
        };

        // Fast path: hydrated GPU source cache hit (D2D only, zero CPU decode / PCIe H2D).
        // Pages without a known host-cache generation (cache_generation == 0) skip lookup & insert.
        // On hit failure, rollback touched state, evict the failing entry, and fall back to normal hydration.
        if (use_gpu_cache) {
            for (auto it = mk_gpu_cache_.begin(); it != mk_gpu_cache_.end(); ++it) {
                if (!(it->key == cache_key)) continue;
                if (auto verr = page.verify_pinned_integrity(); !verr.ok()) {
                    return verr.code + ": " + verr.message;
                }
                mk_gpu_cache_.splice(mk_gpu_cache_.begin(), mk_gpu_cache_, it);
                const auto & hit = mk_gpu_cache_.front();
                std::vector<std::tuple<uint16_t, size_t, size_t, size_t>> touched;
                touched.reserve(hit.layers.size());
                bool hit_ok = false;
                try {
                    for (const auto & sl : hit.layers) {
                        if (sl.layer_id >= kc_.size() || sl.layer_id >= vc_.size()) {
                            throw std::runtime_error("cached GPU slab layer_id out of range");
                        }
                        touched.emplace_back(sl.layer_id, sl.offset_elems, sl.k_bytes, sl.v_bytes);
                        if (sl.k_bytes > 0u && sl.k.p) {
                            ck(cudaMemcpyAsync(kc_[sl.layer_id].as<uint16_t>() + sl.offset_elems, sl.k.p,
                                               sl.k_bytes, cudaMemcpyDeviceToDevice, stream_));
                        }
                        if (sl.v_bytes > 0u && sl.v.p) {
                            ck(cudaMemcpyAsync(vc_[sl.layer_id].as<uint16_t>() + sl.offset_elems, sl.v.p,
                                               sl.v_bytes, cudaMemcpyDeviceToDevice, stream_));
                        }
                    }
                    if (mk_test_fault_ == 2) {
                        mk_test_fault_ = 0;
                        throw std::runtime_error("injected Gemma4 GPU cache hit fault");
                    }
                    apply_swa_table(hit.skipped_swa_layers, hit.swa_skip_lo, hit.swa_skip_hi);
                    ck(cudaStreamSynchronize(stream_));
                    cached_.clear();
                    first_ok_ = false;
                    swa_skip_lo_ = hit.swa_skip_lo;
                    swa_skip_hi_ = hit.swa_skip_hi;
                    swa_skip_layer_.assign(hp_.n_layer, 0u);
                    for (uint16_t skipped_id : hit.skipped_swa_layers) {
                        if (skipped_id < swa_skip_layer_.size()) swa_skip_layer_[skipped_id] = 1u;
                    }
                    mk_guard_.arm(hit.new_position, page.pinned_sha256);
                    ++mk_gpu_cache_stats_.hits;
                    hit_ok = true;
                } catch (...) {
                    rollback_device_state(touched);
                    if (!mk_gpu_cache_.empty()) {
                        mk_gpu_cache_bytes_ -= mk_gpu_cache_.front().total_bytes;
                        mk_gpu_cache_.pop_front();
                        ++mk_gpu_cache_stats_.evictions;
                    }
                    ++mk_gpu_cache_stats_.hit_fallbacks;
                }
                if (hit_ok) return {};
                break;
            }
            ++mk_gpu_cache_stats_.misses;
        }

        MkkvTargetContract contract;
        contract.context_length = context_;
        contract.is_recurrent_model = false;
        contract.layers.reserve(hp_.n_layer);
        for (uint32_t il = 0; il < hp_.n_layer; ++il) {
            const auto & L = layers_[il];
            MkkvTargetLayerContract tc;
            tc.layer_id = static_cast<uint16_t>(il);
            tc.is_global = !L.is_swa;
            tc.has_kv = L.has_kv;
            tc.n_kv_heads = L.n_head_kv;
            tc.head_dim = L.head_dim;
            tc.rope_style = L.is_swa ? MongrelKvRopeStyle::NeoX : MongrelKvRopeStyle::Gemma4Proportional;
            tc.rope_dim = L.is_swa ? L.head_dim : (L.head_dim / 4u);
            tc.rope_base = static_cast<double>(hp_.layer_rope_base(il));
            tc.freq_scale = 1.0;
            tc.has_k_norm_after_rope = false;
            tc.ext_factor = 0.0;
            contract.layers.push_back(std::move(tc));
        }
        MkkvHydrationPlan plan;
        const auto err = plan_mkkv_hydration(page, contract, plan, MongrelKvStageMode::Bf16Direct);
        if (!err.ok()) return err.code + ": " + err.message;
        size_t total_upload_bytes = 0u;
        for (const auto & sl : plan.layers) {
            if (sl.layer_id >= kv_cap_.size() || kv_cap_[sl.layer_id] == 0) {
                return "mongrel_kv_invalid: target layer has no allocated KV slab";
            }
            if (plan.new_position > kv_cap_[sl.layer_id]) {
                return "mongrel_kv_invalid: MKKV layer " + std::to_string(sl.layer_id) +
                       " end_pos (" + std::to_string(plan.new_position) +
                       ") exceeds allocated KV ring capacity (" + std::to_string(kv_cap_[sl.layer_id]) + ")";
            }
            total_upload_bytes += sl.k_bf16_bytes() + sl.v_bf16_bytes();
        }

        // Phase 2: atomic device upload into allocated KV slabs (pinned StripedCopy ring for all >=64 KiB pages)
        // with full F2 rollback scrubbing on device failure and persistent d_swa_min_pos_ preserving CUDA graphs.
        if (!mk_upload_ && total_upload_bytes >= kMongrelKvStripedUploadMinBytes) {
            (void) mk_upload_.try_init(kMongrelKvStripedUploadSlotBytes);
        }
        std::vector<std::tuple<uint16_t, size_t, size_t, size_t>> touched;
        touched.reserve(plan.layers.size());
        try {
            for (const auto & sl : plan.layers) {
                const size_t row_elems = static_cast<size_t>(sl.n_kv_heads) * static_cast<size_t>(sl.head_dim);
                const size_t offset_elems = static_cast<size_t>(plan.pos_offset) * row_elems;
                const size_t k_bytes = sl.k_bf16_bytes();
                const size_t v_bytes = sl.v_bf16_bytes();
                uint16_t * k_dst = kc_[sl.layer_id].as<uint16_t>() + offset_elems;
                uint16_t * v_dst = vc_[sl.layer_id].as<uint16_t>() + offset_elems;
                touched.emplace_back(sl.layer_id, offset_elems, k_bytes, v_bytes);
                if (mk_upload_) {
                    mk_upload_.upload(k_dst, sl.k_bf16_raw(), k_bytes, stream_, "gemma4 mongrelkv K upload");
                    mk_upload_.upload(v_dst, sl.v_bf16_raw(), v_bytes, stream_, "gemma4 mongrelkv V upload");
                } else {
                    ck(cudaMemcpyAsync(k_dst, sl.k_bf16_raw(), k_bytes, cudaMemcpyHostToDevice, stream_));
                    ck(cudaMemcpyAsync(v_dst, sl.v_bf16_raw(), v_bytes, cudaMemcpyHostToDevice, stream_));
                }
            }
            if (mk_test_fault_ == 1) {
                mk_test_fault_ = 0;
                throw std::runtime_error("injected Gemma4 device upload fault");
            }
            apply_swa_table(plan.skipped_swa_layers, plan.swa_skip_lo, plan.swa_skip_hi);
            ck(cudaStreamSynchronize(stream_));
        } catch (const std::exception & e) {
            rollback_device_state(touched);
            return std::string("mongrel_kv_io_error: Gemma4 device upload failed: ") + e.what();
        } catch (...) {
            rollback_device_state(touched);
            return "mongrel_kv_io_error: Gemma4 device upload failed";
        }

        // Best-effort populate bounded GPU hydrated source cache via D2D copy when VRAM headroom permits.
        // Keep `ce` declared outside try so any in-flight D2D copies on `stream_` drain before destruction on throw.
        if (use_gpu_cache && total_upload_bytes > 0u && mk_gpu_cache_limits_.max_entries > 0u &&
            total_upload_bytes <= mk_gpu_cache_limits_.max_bytes) {
            const size_t free_b = tqllm::device_free_bytes();
            const bool has_headroom =
                free_b > total_upload_bytes && (free_b - total_upload_bytes) > mk_gpu_cache_limits_.min_free_bytes;
            if (!has_headroom) {
                ++mk_gpu_cache_stats_.headroom_skips;
            } else {
                MkGpuCacheEntry ce;
                try {
                    while (!mk_gpu_cache_.empty() &&
                           (mk_gpu_cache_.size() >= mk_gpu_cache_limits_.max_entries ||
                            mk_gpu_cache_bytes_ + total_upload_bytes > mk_gpu_cache_limits_.max_bytes)) {
                        mk_gpu_cache_bytes_ -= mk_gpu_cache_.back().total_bytes;
                        mk_gpu_cache_.pop_back();
                        ++mk_gpu_cache_stats_.evictions;
                    }
                    ce.key = cache_key;
                    ce.new_position = plan.new_position;
                    ce.swa_skip_lo = plan.swa_skip_lo;
                    ce.swa_skip_hi = plan.swa_skip_hi;
                    ce.skipped_swa_layers = plan.skipped_swa_layers;
                    ce.total_bytes = total_upload_bytes;
                    ce.layers.reserve(plan.layers.size());
                    for (const auto & sl : plan.layers) {
                        const size_t row_elems = static_cast<size_t>(sl.n_kv_heads) * static_cast<size_t>(sl.head_dim);
                        const size_t offset_elems = static_cast<size_t>(plan.pos_offset) * row_elems;
                        MkGpuLayerSlab slab;
                        slab.layer_id = sl.layer_id;
                        slab.offset_elems = offset_elems;
                        slab.k_bytes = sl.k_bf16_bytes();
                        slab.v_bytes = sl.v_bf16_bytes();
                        slab.k = DevBuf(slab.k_bytes);
                        slab.v = DevBuf(slab.v_bytes);
                        ce.layers.push_back(std::move(slab));
                        auto & dst = ce.layers.back();
                        if (dst.k_bytes > 0u) {
                            ck(cudaMemcpyAsync(dst.k.p, kc_[sl.layer_id].as<uint16_t>() + offset_elems,
                                               dst.k_bytes, cudaMemcpyDeviceToDevice, stream_));
                        }
                        if (dst.v_bytes > 0u) {
                            ck(cudaMemcpyAsync(dst.v.p, vc_[sl.layer_id].as<uint16_t>() + offset_elems,
                                               dst.v_bytes, cudaMemcpyDeviceToDevice, stream_));
                        }
                    }
                    ck(cudaStreamSynchronize(stream_));
                    mk_gpu_cache_.push_front(std::move(ce));
                    mk_gpu_cache_bytes_ += mk_gpu_cache_.front().total_bytes;
                } catch (...) {
                    (void) cudaStreamSynchronize(stream_);
                    (void) cudaGetLastError();
                }
            }
        }

        cached_.clear();
        first_ok_ = false;
        swa_skip_lo_ = plan.swa_skip_lo;
        swa_skip_hi_ = plan.swa_skip_hi;
        swa_skip_layer_.assign(hp_.n_layer, 0u);
        for (uint16_t skipped_id : plan.skipped_swa_layers) {
            if (skipped_id < swa_skip_layer_.size()) {
                swa_skip_layer_[skipped_id] = 1u;
            }
        }
        mk_guard_.arm(plan.new_position, page.pinned_sha256);
        return {};
#endif
    }

    std::string export_mongrel_kv(int slot, const std::vector<uint32_t> & tokens,
                                  const MongrelKvExportOptions & opts, std::vector<uint8_t> & out_bytes) override {
#if !TQLLM_ENABLE_MONGRELKV
        (void) slot; (void) tokens; (void) opts; (void) out_bytes;
        return "mongrel_kv_disabled: built without MongrelKV support (rebuild with -DTQLLM_MONGRELKV=ON)";
#else
        out_bytes.clear();
        if (slot != 0) return "gemma4: invalid slot for MongrelKV export";
        if (tokens.empty()) return "mongrel_kv_invalid: export requires at least one token";
        if (tokens.size() + 1 >= context_) return "mongrel_kv_invalid: export prompt exceeds model context";
        struct ScrubGuard {
            Gemma4Engine * self;
            ~ScrubGuard() noexcept { self->clear_mongrel_kv(0); }
        } scrub{this};

        clear_mongrel_kv(0);
        const uint32_t n_tokens = static_cast<uint32_t>(tokens.size());
        uint16_t common_n_kv_heads = 0;
        std::vector<uint32_t> selected_layers;
        std::vector<uint16_t> selected_ids;
        std::vector<uint8_t> selected_is_global;
        for (uint32_t il = 0; il < hp_.n_layer; ++il) {
            const auto & L = layers_[il];
            if (!L.has_kv) continue;
            if (opts.global_only && L.is_swa) continue;
            if (n_tokens > kv_cap_[il]) {
                return "mongrel_kv_invalid: export length exceeds KV capacity of layer " + std::to_string(il) +
                       " (use scope=global_only for documents longer than the SWA window)";
            }
            if (common_n_kv_heads == 0) common_n_kv_heads = static_cast<uint16_t>(L.n_head_kv);
            else if (common_n_kv_heads != static_cast<uint16_t>(L.n_head_kv)) {
                return "mongrel_kv_invalid: non-uniform n_kv_heads across exported layers";
            }
            selected_layers.push_back(il);
            selected_ids.push_back(static_cast<uint16_t>(il));
            selected_is_global.push_back(L.is_swa ? 0u : 1u);
        }
        if (selected_layers.empty()) return "mongrel_kv_invalid: no matching KV layers to export";
        const auto scope_id_opt = select_mkkv_export_scope(selected_ids, selected_is_global);
        if (!scope_id_opt.has_value()) {
            return "mongrel_kv_invalid: unsupported export layer scope for this Gemma 4 geometry "
                   "(use scope=global_only for 30L/60L/E2B/non-Bolt checkpoints)";
        }

        run_chunks(tokens.data(), static_cast<int>(n_tokens), 0u, false);
        ck(cudaStreamSynchronize(stream_));

        auto bf16_to_f32 = [](uint16_t bits) -> float {
            const uint32_t u = static_cast<uint32_t>(bits) << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, sizeof(f));
            return f;
        };

        // Reuse a single per-layer BF16 host staging pair to keep host RAM O(1 layer),
        // with an RAII stream drain guard declared after `h_k`/`h_v` so any in-flight D2H
        // transfer completes before host buffers unwind on exception.
        std::vector<MkkvExportLayer> export_layers;
        export_layers.reserve(selected_layers.size());
        std::vector<uint16_t> h_k, h_v;
        struct StreamDrainGuard {
            cudaStream_t s;
            ~StreamDrainGuard() noexcept {
                if (s) {
                    (void) cudaStreamSynchronize(s);
                    (void) cudaGetLastError();
                }
            }
        } drain{stream_};
        for (uint32_t il : selected_layers) {
            const auto & L = layers_[il];
            const size_t n_elems = static_cast<size_t>(n_tokens) * L.n_head_kv * L.head_dim;
            h_k.resize(n_elems);
            h_v.resize(n_elems);
            if (n_elems > 0u) {
                ck(cudaMemcpyAsync(h_k.data(), kc_[il].as<uint16_t>(), n_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_));
                ck(cudaMemcpyAsync(h_v.data(), vc_[il].as<uint16_t>(), n_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_));
                ck(cudaStreamSynchronize(stream_));
            }
            MkkvExportLayer el;
            el.layer_id = static_cast<uint16_t>(il);
            el.is_global = !L.is_swa;
            el.head_dim = L.head_dim;
            el.quant = opts.quant;
            el.k_f32.resize(n_elems);
            el.v_f32.resize(n_elems);
            for (size_t i = 0; i < n_elems; ++i) {
                el.k_f32[i] = bf16_to_f32(h_k[i]);
                el.v_f32[i] = bf16_to_f32(h_v[i]);
            }
            export_layers.push_back(std::move(el));
        }
        const auto enc_err = opts.limits.has_value()
            ? encode_mkkv_page(*scope_id_opt, /*version2_mixed=*/false, opts.quant, n_tokens, common_n_kv_heads,
                               export_layers, /*strict_bolt_geometry=*/false, out_bytes, *opts.limits, opts.inline_target)
            : encode_mkkv_page(*scope_id_opt, /*version2_mixed=*/false, opts.quant, n_tokens, common_n_kv_heads,
                               export_layers, /*strict_bolt_geometry=*/false, out_bytes, nullptr, opts.inline_target);
        if (!enc_err.ok()) return enc_err.code + ": " + enc_err.message;
        return {};
#endif
    }

    void clear_mongrel_kv(int) noexcept override {
        (void) cudaStreamSynchronize(stream_);
        (void) cudaGetLastError();
        if (d_swa_min_pos_.p) {
            (void) cudaMemsetAsync(d_swa_min_pos_.p, 0, static_cast<size_t>(hp_.n_layer) * sizeof(int), stream_);
            (void) cudaStreamSynchronize(stream_);
            (void) cudaGetLastError();
        }
        mk_guard_.disarm();
#if TQLLM_ENABLE_MONGRELKV
        swa_skip_lo_ = 0;
        swa_skip_hi_ = 0;
        swa_skip_layer_.clear();
#endif
        cached_.clear();
        first_ok_ = false;
    }

    uint32_t prefix_reuse(int, const std::vector<uint32_t> & p) const override {
        if (mk_guard_.active()) return 0;
        size_t i = 0;
        while (i < cached_.size() && i + 1 < p.size() && cached_[i] == p[i]) {
            ++i;
        }
        // Guard against SWA ring-buffer wrap overwriting slots inside the kept window.
        if (min_swa_cap_ > 0 && cached_.size() > min_swa_cap_ && i < cached_.size()) {
            const size_t rewind = cached_.size() - i;
            const size_t slack = (min_swa_cap_ > hp_.n_swa) ? static_cast<size_t>(min_swa_cap_ - hp_.n_swa) : 0;
            if (rewind > slack) {
                return 0;
            }
        }
        return static_cast<uint32_t>(i);
    }

    uint32_t prompt_base_pos() const override { return mk_guard_.injected_prefix_end(); }

    void check_prompt(const std::vector<uint32_t> & prompt) const override {
        if (prompt.empty()) {
            throw std::runtime_error("gemma4: empty prompt");
        }
        if (static_cast<uint64_t>(prompt_base_pos()) + prompt.size() + 1 >= context_) {
            throw std::runtime_error("gemma4: prompt exceeds context capacity");
        }
    }
    void read_prompt(const std::vector<uint32_t> & prompt) override {
#if TQLLM_ENABLE_MONGRELKV
        if (mk_guard_.active()) {
            const uint32_t base_pos = mk_guard_.injected_prefix_end();
            cached_.clear();
            // Chunked suffix prefill: skipped SWA donors enforce d_swa_min_pos_[donor] on device
            // (with host k_min_pos passed as a sizing hint outside CUDA graph capture) so every
            // suffix token attends strictly to [max(swa_start, swa_skip_hi), q_pos].
            run_chunks(prompt.data(), static_cast<int>(prompt.size()), base_pos, true);
            first_ok_ = true;
            return;
        }
#endif
        const uint32_t keep = prefix_reuse(0, prompt);
        cached_.resize(keep);
        run_chunks(prompt.data() + keep, static_cast<int>(prompt.size() - keep), keep, true);
        cached_.insert(cached_.end(), prompt.begin() + keep, prompt.end());
        first_ok_ = true;  // pick reads logits_ without changing it: first_logits() serves these until the next forward
    }
    void run_token(uint32_t token, uint32_t pos) override {
        forward(&token, 1, pos, true);
        cached_.push_back(token);
    }
    bool is_end(uint32_t token) const override { return tok_.is_eog(token); }
    bool graph_stats(GraphStats & out) const override {
        out = graph_runner_.stats();
        return true;
    }
    bool set_step_graphs(bool on) override {
        ck(cudaStreamSynchronize(stream_));
        graph_runner_.set_disabled(!on);
        return true;
    }
    void synchronize() override { ck(cudaStreamSynchronize(stream_)); }
    uint32_t layers() const override { return hp_.n_layer; }
    uint32_t hidden() const override { return hp_.n_embd; }
    uint32_t vocab() const override { return hp_.vocab_size; }
    uint32_t eos() const override { return tok_.eos_id(); }
    uint32_t context() const override { return context_; }

    EngineMemory memory_report() const override {
        EngineMemory m;
        for (uint32_t i = 0; i < hp_.n_layer; ++i) {
            if (!layers_[i].has_kv) {
                continue;
            }
            m.kv_token += static_cast<size_t>(layers_[i].n_head_kv) * static_cast<size_t>(layers_[i].head_dim) * 4u;
        }
        return m;
    }

    std::string kernels() const override {
        return std::string("gemma4-cuda(") + gemma4_variant_name(hp_.variant) + "," +
               (any_quant_ ? "quant" : (fp16_ ? "fp16" : "bf16")) + ")";
    }
};

}  // namespace

bool is_gemma4_gguf(const std::string & path) {
    try {
        return gguf_architecture(path) == "gemma4";
    } catch (const std::exception &) {
        return false;
    }
}

std::unique_ptr<Engine> make_gemma4_engine(
    const std::string & path,
    const std::string & tokenizer,
    uint32_t context,
    int slots,
    const EngineOptions &
) {
    return std::make_unique<Gemma4Engine>(path, tokenizer, context, slots);
}

}  // namespace tqllm
