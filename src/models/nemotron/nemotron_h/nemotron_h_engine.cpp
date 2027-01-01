// Nemotron-H / Nemotron-H MoE GPU engine: Mamba-2 SSM + squared-ReLU MoE/MLP + NoPE GQA hybrid.
// Loads GGUF weights through tqllm's WeightFormat registry (with host-dequant BF16 fallback) and
// runs both single-token decode (n = 1) and chunked prefill (1 <= n <= rows_) over one slot.
#include "nemotron_h_arch.hpp"
#include "nemotron_h_engine.hpp"
#include "mamba2_scan.cuh"

#include "attention_gen.cuh"
#include "common_kernels.cuh"
#include "dequant.hpp"
#include "dev_alloc.cuh"
#include "device_free_cuda.hpp"
#include "one_token_engine.hpp"
#include "graph_runner.hpp"
#include "host_staging.hpp"
#if TQLLM_ENABLE_MONGRELKV
#include "mongrelkv_cache.hpp"
#endif
#include "moe_common.cuh"
#include "moe_kernels.cuh"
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
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tqllm {
namespace {

using bf16 = __nv_bfloat16;
namespace nk = tqllm_nemotron;

void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("nemotron_h: CUDA error: ") + cudaGetErrorString(e));
    }
}

void cb(cublasStatus_t e) {
    if (e != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("nemotron_h: cuBLAS call failed: " + std::to_string(int(e)));
    }
}

using Buf = tqllm_cuda::DevBuf;

uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

std::string blk_name(uint32_t layer, const char * suffix) {
    return "blk." + std::to_string(layer) + "." + suffix;
}

struct LayerWeights {
    NemotronHLayerType type = NemotronHLayerType::Mamba2;
    Buf attn_norm;  // FP32 [n_embd]

    // Mamba-2 SSM
    Mat ssm_in;
    Mat ssm_out;
    Buf ssm_conv1d;    // FP32 [d_conv_ch, d_conv]
    Buf ssm_conv1d_b;  // FP32 [d_conv_ch] (optional)
    Buf ssm_dt_b;      // FP32 [ssm_n_head]
    Buf ssm_a;         // FP32 [ssm_n_head]
    Buf ssm_d;         // FP32 [ssm_n_head]
    Buf ssm_norm;      // FP32 [ssm_d_inner]

    // NoPE GQA Attention
    Mat q, k, v, o;
    Buf o_b;  // FP32 [n_embd] (optional)

    // Dense squared-ReLU MLP
    Mat ffn_up, ffn_down;
    Buf ffn_up_b, ffn_down_b;  // FP32 (optional)

    // Sparse squared-ReLU MoE (+ optional latent projections + shared expert)
    Mat router;
    Buf exp_bias;  // FP32 [n_expert]
    Mat latent_down, latent_up;
    bool use_stacked_exps = false;
    Mat up_exps, down_exps;
    std::vector<Mat> up_exps_vec, down_exps_vec;
    Mat sh_up, sh_down;
};

struct NemotronHEngine final : OneTokenEngine, MongrelKvInjector {
    static constexpr int kDecodeGraphBuckets = 5;

    NemotronHHparams hp;
    NemotronHLayerTable tbl;
    uint32_t context_ = 0;
    int rows_ = 2048;  // prefill chunk size (decode is n = 1)
    cudaStream_t stream{};
    cublasHandle_t blas{};
    Tokenizer tok_;

    std::vector<Buf> arena_;  // owns device storage backing loaded Mat descriptors
    Buf embd_;                // BF16 [vocab_size, n_embd]
    Buf out_norm_;            // FP32 [n_embd]
    Mat head_;                // [vocab_size, n_embd]
    std::vector<LayerWeights> layers_;
    bool all_stacked_exps_ = true;
    bool tiled_experts_acquired_ = false;
    bool tiled_experts_mode_ = false;
    FullStepGraphRunner<int> graph_runner_;

    // Sparse per-layer states: Mamba-2 conv + SSM (n_mamba_layers) and NoPE GQA KV (n_attn_layers).
    std::vector<Buf> conv_state_;  // FP32 [d_conv_ch, d_conv - 1]
    std::vector<Buf> ssm_state_;   // FP32 [ssm_n_head, ssm_head_dim, ssm_d_state]
    std::vector<Buf> kc_, vc_;     // BF16 [context_, kv_dim]
    MongrelKvSpecGuard mk_guard_;
#if TQLLM_ENABLE_MONGRELKV
    StripedCopy mk_upload_;
    struct MkGpuCacheEntry {
        MongrelKvGpuCacheKey key;
        uint32_t n_pos = 0;
        std::vector<Buf> conv_state;
        std::vector<Buf> ssm_state;
        std::vector<Buf> kc;
        std::vector<Buf> vc;
        size_t total_bytes = 0;
    };
    std::list<MkGpuCacheEntry> mk_gpu_cache_;
    size_t mk_gpu_cache_bytes_ = 0;
    MongrelKvGpuCacheLimits mk_gpu_cache_limits_{
        kMongrelKvGpuCacheMaxEntries, kMongrelKvGpuCacheMaxBytes, kMongrelKvGpuCacheMinFreeBytes};
    MongrelKvGpuCacheStats mk_gpu_cache_stats_{};
    int mk_test_fault_ = 0;
#endif

    // Activation & matmul scratch buffers
    Buf x_, norm_, norm_h_, norm_q8_, norm_ds_, act_q8_, act_ds_, proj_, logits_, vlog_, head_bf16_, amax_, dpos_, tokens_;
    PassInputs inputs_;                 // token ids and position of a prompt chunk
    StagedBlock<uint32_t> step_input_;  // position and token of a one-token pass: one address, the decode graphs copy from it
    Buf x_half_, y_half_, w_scratch_h_;
    Buf mamba_in_, mamba_xbc_, mamba_yg_, mamba_y_;
    Buf q_, k_, v_, attn_, part_;
    Buf ffn_up_;
    Buf router_logits_, router_bf16_, topk_ids_, topk_w_;
    Buf moe_counts_, moe_groups_;
    Buf moe_in_, moe_exp_up_, moe_exp_up_h_, moe_exp_down_, moe_sum_;
    Buf sh_up_, sh_down_;

    size_t max_w_scratch_elems_ = 0;
    int max_q_dim_ = 0;
    int max_kv_dim_ = 0;
    int max_q_heads_ = 0;
    int max_dense_ff_ = 0;

    NemotronHEngine(const std::string & path, const std::string & tokpath, uint32_t ctx, int slots)
        : context_(ctx), rows_(std::min<int>(2048, static_cast<int>(ctx))) {
        if (!context_) {
            throw std::invalid_argument("nemotron_h: context must be positive");
        }
        if (slots != 1) {
            throw std::invalid_argument("nemotron_h: runs one slot (--np 1)");
        }
        int dev = 0;
        cudaDeviceProp prop{};
        ck(cudaGetDevice(&dev));
        ck(cudaGetDeviceProperties(&prop, dev));
        if (prop.major < 7) {
            throw std::runtime_error("nemotron_h: needs compute capability 7.0 or newer");
        }

        ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        try {
            {
                GraphCachePolicy gpol{};
                gpol.max_slots = static_cast<size_t>(kDecodeGraphBuckets);
                gpol.warmup_hits = 1;
                gpol.retry_clear_on_oom = true;
                GraphRunnerHooks ghooks{};
                ghooks.tag = "nemotron_h";
                graph_runner_.configure(gpol, std::move(ghooks));
            }
            cb(cublasCreate(&blas));
            cb(cublasSetStream(blas, stream));
            cb(cublasSetMathMode(blas, CUBLAS_TENSOR_OP_MATH));

            tok_.load(tokpath.empty() ? path : tokpath);
            const GgufFile f = gguf_open(path);
            hp = nemotron_h_parse_hparams(f);
            nemotron_h_validate_gguf(f, /*validate_shapes=*/true, /*include_mtp=*/false);
            if (hp.n_attn_layers > 0 && hp.n_embd_head_k != 128 && hp.n_embd_head_k != 256) {
                throw std::runtime_error(
                    "nemotron_h: attention kernel supports head_dim 128 or 256 (got " +
                    std::to_string(hp.n_embd_head_k) + ")");
            }
            tbl = nemotron_h_build_layer_table(hp, /*include_mtp=*/false);
            load(f);
            allocate();
            reset_mamba_states();
            ck(cudaStreamSynchronize(stream));
        } catch (...) {
            cleanup();
            throw;
        }
    }

    void cleanup() noexcept {
        if (stream) {
            (void) cudaStreamSynchronize(stream);
        }
        graph_runner_.clear();
        if (tiled_experts_acquired_) {
            tqllm_cuda::release_tiled_experts(tiled_experts_mode_);
            tiled_experts_acquired_ = false;
        }
        inputs_.reset();
        step_input_.reset();
#if TQLLM_ENABLE_MONGRELKV
        mk_gpu_cache_.clear();
        mk_gpu_cache_bytes_ = 0;
        mk_upload_.reset();
#endif
        if (blas) {
            cublasDestroy(blas);
            blas = nullptr;
        }
        if (stream) {
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
    }

    ~NemotronHEngine() override {
        cleanup();
    }

    const void * arena_upload(const void * host, size_t bytes) {
        arena_.emplace_back(bytes);
        if (bytes) {
            ck(cudaMemcpy(arena_.back().p, host, bytes, cudaMemcpyHostToDevice));
        }
        return arena_.back().p;
    }

    Upload make_uploader() {
        return [this](const void * host, size_t bytes) -> const void * {
            return this->arena_upload(host, bytes);
        };
    }

    Buf load_f32(const GgufFile & f, const std::string & name) {
        const auto & t = f.tensors.at(name);
        std::vector<char> raw = f.read(t);
        uint64_t n = 1;
        for (uint64_t d : t.ne) {
            n *= d;
        }
        std::vector<float> fl(static_cast<size_t>(n));
        if (t.type == GGML_F32) {
            std::memcpy(fl.data(), raw.data(), fl.size() * sizeof(float));
        } else {
            dequantize_host(t.type, raw.data(), fl.data(), static_cast<int64_t>(n));
        }
        Buf b(fl.size() * sizeof(float));
        if (!fl.empty()) {
            ck(cudaMemcpy(b.p, fl.data(), fl.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
        return b;
    }

    Buf load_bf16_table(const GgufFile & f, const std::string & name) {
        const auto & t = f.tensors.at(name);
        std::vector<char> raw = f.read(t);
        const int64_t cols = static_cast<int64_t>(t.ne[0]);
        const int64_t rows = static_cast<int64_t>(t.ne.size() >= 2 ? t.ne[1] : 1);
        const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
        if (t.type == GGML_BF16) {
            Buf b(n * 2);
            ck(cudaMemcpy(b.p, raw.data(), n * 2, cudaMemcpyHostToDevice));
            return b;
        }
        std::vector<float> fl(n);
        dequantize_host_rows(t.type, raw.data(), fl.data(), rows, cols);
        std::vector<uint16_t> bf(n);
        for (size_t i = 0; i < n; ++i) {
            bf[i] = f32_to_bf16_bits(fl[i]);
        }
        Buf b(n * 2);
        ck(cudaMemcpy(b.p, bf.data(), n * 2, cudaMemcpyHostToDevice));
        return b;
    }

    Mat load_mat_tensor(const GgufFile & f, const GgufTensor & t, const std::string & name, bool track_scratch = true) {
        if (t.ne.size() < 2) {
            throw std::runtime_error("nemotron_h: matrix tensor " + name + " must be at least 2D");
        }
        const int cols = static_cast<int>(t.ne[0]);
        const int rows = static_cast<int>(t.ne[1]);
        std::vector<char> raw = f.read(t);
        const Upload up = make_uploader();
        Mat m;
        const WeightFormat * wf = nullptr;
        if (t.type == GGML_Q8_0 && (cols % 64) == 0 && tqllm::has_mma_m16n8()) {
            wf = expert_weight_format(t.type);
        }
        if (!wf) {
            wf = weight_format(t.type);
        }
        if (wf) {
            m = wf->load(raw, rows, cols, up, stream);
        } else {
            // Host-dequant fallback to BF16 for GGUF formats without a direct WeightFormat entry.
            const size_t n = size_t(rows) * size_t(cols);
            std::vector<float> fl(n);
            dequantize_host_rows(t.type, raw.data(), fl.data(), rows, cols);
            std::vector<char> bf_raw(n * 2);
            uint16_t * dst = reinterpret_cast<uint16_t *>(bf_raw.data());
            for (size_t i = 0; i < n; ++i) {
                dst[i] = f32_to_bf16_bits(fl[i]);
            }
            const WeightFormat * bf_wf = weight_format(GGML_BF16);
            if (!bf_wf) {
                throw std::runtime_error("nemotron_h: BF16 WeightFormat not registered");
            }
            m = bf_wf->load(bf_raw, rows, cols, up, stream);
        }
        if (track_scratch) {
            max_w_scratch_elems_ = std::max(max_w_scratch_elems_, size_t(rows) * size_t(cols));
        }
        const int uid = m.fmt ? m.fmt->u4h_id() : -1;
        if (uid != 18 && uid != 19 && uid != 20) {
            tqllm::tile_dense(m, stream);
        }
        return m;
    }

    Mat load_mat(const GgufFile & f, const std::string & name, bool track_scratch = true) {
        return load_mat_tensor(f, f.tensors.at(name), name, track_scratch);
    }

    void load_moe_experts(const GgufFile & f, const std::string & name, Mat & stacked, std::vector<Mat> & vec, bool & is_stacked) {
        const auto & t = f.tensors.at(name);
        if (t.ne.size() != 3) {
            throw std::runtime_error("nemotron_h: MoE expert tensor " + name + " must be 3D");
        }
        const int cols = static_cast<int>(t.ne[0]);
        const int rows = static_cast<int>(t.ne[1]);
        const int n_exp = static_cast<int>(t.ne[2]);
        const WeightFormat * ewf = expert_weight_format(t.type);
        if (ewf && (cols % 64) == 0) {
            const size_t mark = arena_.size();
            std::vector<char> raw = f.read(t);
            Mat cand = ewf->load(raw, n_exp * rows, cols, make_uploader(), stream);
            if (cand.fmt && cand.fmt->has_expert_matvec()) {
                stacked = cand;
                is_stacked = true;
                return;
            }
            arena_.resize(mark);
        }
        is_stacked = false;
        vec.resize(static_cast<size_t>(n_exp));
        for (int e = 0; e < n_exp; ++e) {
            const GgufTensor sl = gguf_expert_slice(t, static_cast<uint64_t>(e), name);
            vec[static_cast<size_t>(e)] = load_mat_tensor(f, sl, name, /*track_scratch=*/true);
        }
    }

    void load(const GgufFile & f) {
        embd_ = load_bf16_table(f, "token_embd.weight");
        out_norm_ = load_f32(f, "output_norm.weight");
        const std::string head_name = f.tensors.count("output.weight") ? "output.weight" : "token_embd.weight";
        head_ = load_mat(f, head_name, /*track_scratch=*/false);

        layers_.resize(hp.n_layer_trunk);
        for (uint32_t i = 0; i < hp.n_layer_trunk; ++i) {
            auto & L = layers_[i];
            L.type = hp.layer_types[i];
            L.attn_norm = load_f32(f, blk_name(i, "attn_norm.weight"));

            switch (L.type) {
                case NemotronHLayerType::Mamba2:
                    L.ssm_in = load_mat(f, blk_name(i, "ssm_in.weight"));
                    L.ssm_conv1d = load_f32(f, blk_name(i, "ssm_conv1d.weight"));
                    if (f.tensors.count(blk_name(i, "ssm_conv1d.bias"))) {
                        L.ssm_conv1d_b = load_f32(f, blk_name(i, "ssm_conv1d.bias"));
                    }
                    L.ssm_dt_b = load_f32(f, blk_name(i, "ssm_dt.bias"));
                    L.ssm_a = load_f32(f, blk_name(i, "ssm_a"));
                    L.ssm_d = load_f32(f, blk_name(i, "ssm_d"));
                    L.ssm_norm = load_f32(f, blk_name(i, "ssm_norm.weight"));
                    L.ssm_out = load_mat(f, blk_name(i, "ssm_out.weight"));
                    break;

                case NemotronHLayerType::Attention: {
                    L.q = load_mat(f, blk_name(i, "attn_q.weight"));
                    L.k = load_mat(f, blk_name(i, "attn_k.weight"));
                    L.v = load_mat(f, blk_name(i, "attn_v.weight"));
                    L.o = load_mat(f, blk_name(i, "attn_output.weight"));
                    if (f.tensors.count(blk_name(i, "attn_output.bias"))) {
                        L.o_b = load_f32(f, blk_name(i, "attn_output.bias"));
                    }
                    const int nh = static_cast<int>(hp.n_head[i]);
                    const int nkv = static_cast<int>(hp.n_head_kv[i]);
                    const int hd = static_cast<int>(hp.n_embd_head_k);
                    max_q_heads_ = std::max(max_q_heads_, nh);
                    max_q_dim_ = std::max(max_q_dim_, nh * hd);
                    max_kv_dim_ = std::max(max_kv_dim_, nkv * hd);
                    break;
                }

                case NemotronHLayerType::MoE: {
                    L.router = load_mat(f, blk_name(i, "ffn_gate_inp.weight"));
                    L.exp_bias = load_f32(f, f.tensors.count(blk_name(i, "exp_probs_b.bias")) ? blk_name(i, "exp_probs_b.bias") : blk_name(i, "ffn_exp_probs_b.bias"));
                    if (hp.has_latent_moe()) {
                        L.latent_down = load_mat(f, blk_name(i, "ffn_latent_down.weight"));
                        L.latent_up = load_mat(f, blk_name(i, "ffn_latent_up.weight"));
                    }
                    bool up_st = false, dn_st = false;
                    load_moe_experts(f, blk_name(i, "ffn_up_exps.weight"), L.up_exps, L.up_exps_vec, up_st);
                    load_moe_experts(f, blk_name(i, "ffn_down_exps.weight"), L.down_exps, L.down_exps_vec, dn_st);
                    if (up_st != dn_st) {
                        // Ensure both expert matrices use a matching dispatch path.
                        L.use_stacked_exps = false;
                        if (up_st) {
                            const auto & t = f.tensors.at(blk_name(i, "ffn_up_exps.weight"));
                            L.up_exps_vec.resize(hp.n_expert);
                            for (uint32_t e = 0; e < hp.n_expert; ++e) {
                                L.up_exps_vec[e] = load_mat_tensor(f, gguf_expert_slice(t, e, blk_name(i, "ffn_up_exps.weight")),
                                                                   blk_name(i, "ffn_up_exps.weight"));
                            }
                        }
                        if (dn_st) {
                            const auto & t = f.tensors.at(blk_name(i, "ffn_down_exps.weight"));
                            L.down_exps_vec.resize(hp.n_expert);
                            for (uint32_t e = 0; e < hp.n_expert; ++e) {
                                L.down_exps_vec[e] = load_mat_tensor(f, gguf_expert_slice(t, e, blk_name(i, "ffn_down_exps.weight")),
                                                                     blk_name(i, "ffn_down_exps.weight"));
                            }
                        }
                    } else {
                        L.use_stacked_exps = up_st;
                    }
                    if (!L.use_stacked_exps) {
                        all_stacked_exps_ = false;
                    }
                    if (hp.n_ff_shexp > 0) {
                        L.sh_up = load_mat(f, blk_name(i, "ffn_up_shexp.weight"));
                        L.sh_down = load_mat(f, blk_name(i, "ffn_down_shexp.weight"));
                    }
                    break;
                }

                case NemotronHLayerType::DenseMlp:
                    L.ffn_up = load_mat(f, blk_name(i, "ffn_up.weight"));
                    L.ffn_down = load_mat(f, blk_name(i, "ffn_down.weight"));
                    if (f.tensors.count(blk_name(i, "ffn_up.bias"))) {
                        L.ffn_up_b = load_f32(f, blk_name(i, "ffn_up.bias"));
                    }
                    if (f.tensors.count(blk_name(i, "ffn_down.bias"))) {
                        L.ffn_down_b = load_f32(f, blk_name(i, "ffn_down.bias"));
                    }
                    max_dense_ff_ = std::max(max_dense_ff_, static_cast<int>(hp.n_ff[i]));
                    break;

                case NemotronHLayerType::MtpFolded:
                    break;
            }
        }

        // Tile 128-column-aligned stacked MoE expert banks only when every tileable u4h bank can be tiled
        // (Q8E/U5H/U5S decode via untiled dp4a; non-128-aligned u4h banks such as cols=1856 stay untiled).
        if (hp.n_moe_layers > 0 && hp.n_expert > 0 && tqllm::has_mma_m16n8()) {
            bool can_tile_all = true;
            for (const auto & L : layers_) {
                if (L.type != NemotronHLayerType::MoE || !L.use_stacked_exps) continue;
                for (const Mat * mp : {&L.up_exps, &L.down_exps}) {
                    const int fid = mp->fmt ? mp->fmt->expert_kernel_id() : -1;
                    if (fid == 18 || fid == 19 || fid == 20) {
                        if ((mp->cols % 128) == 0) {
                            can_tile_all = false;
                        }
                        continue;
                    }
                    const int bpb = mp->fmt ? tqllm_cuda::tiled_block_bytes(fid) : 0;
                    const int rpe = mp->rows / static_cast<int>(hp.n_expert);
                    if (bpb > 0 && ((mp->cols % 128) != 0 || (rpe % 16) != 0)) {
                        can_tile_all = false;
                    }
                }
            }
            int tiled_banks = 0;
            if (can_tile_all) {
                for (auto & L : layers_) {
                    if (L.type != NemotronHLayerType::MoE || !L.use_stacked_exps) continue;
                    for (Mat * mp : {&L.up_exps, &L.down_exps}) {
                        const int fid = mp->fmt ? mp->fmt->expert_kernel_id() : -1;
                        if (fid == 18 || fid == 19 || fid == 20) continue;
                        const int bpb = mp->fmt ? tqllm_cuda::tiled_block_bytes(fid) : 0;
                        const int rpe = mp->rows / static_cast<int>(hp.n_expert);
                        if (bpb > 0 && (mp->cols % 128) == 0 && (rpe % 16) == 0) {
                            tqllm_cuda::tile_expert_rows_device(
                                static_cast<char *>(const_cast<void *>(mp->p)),
                                static_cast<int>(hp.n_expert), rpe, mp->cols, bpb, stream);
                            ++tiled_banks;
                        }
                    }
                }
                if (tiled_banks > 0) {
                    ck(cudaStreamSynchronize(stream));
                }
            }
            const bool want_tiled = (tiled_banks > 0);
            tqllm_cuda::acquire_tiled_experts(want_tiled);
            tiled_experts_acquired_ = true;
            tiled_experts_mode_ = want_tiled;
        }
    }

    void allocate() {
        const size_t R = static_cast<size_t>(rows_);
        const size_t H = static_cast<size_t>(hp.n_embd);

        x_ = Buf(R * H * 2);
        norm_ = Buf(R * H * 2);
        norm_h_ = Buf(R * H * 2);
        proj_ = Buf(R * H * 2);
        logits_ = Buf(size_t(hp.vocab_size) * sizeof(float));
        head_bf16_ = Buf(size_t(hp.vocab_size) * 2);
        amax_ = Buf(sizeof(uint32_t));
        dpos_ = Buf(sizeof(int));
        tokens_ = Buf(R * sizeof(uint32_t));
        inputs_.reserve(R, "nemotron_h: token staging");
        (void)step_input_.take(2, "nemotron_h: token staging");

        size_t max_in_cols = H;
        size_t max_out_cols = H;

        if (hp.n_mamba_layers > 0) {
            const size_t d_in_proj = hp.ssm_in_proj_dim();
            const size_t d_conv_ch = hp.ssm_conv_channels();
            const size_t d_inner = hp.ssm_d_inner;
            const size_t hist = hp.ssm_d_conv > 1 ? size_t(hp.ssm_d_conv - 1) : 1;

            mamba_in_ = Buf(R * d_in_proj * 2);
            mamba_xbc_ = Buf(R * d_conv_ch * 2);
            mamba_yg_ = Buf(R * d_inner * sizeof(float));
            mamba_y_ = Buf(R * d_inner * 2);
            max_in_cols = std::max(max_in_cols, d_inner);
            max_out_cols = std::max(max_out_cols, d_in_proj);

            conv_state_.reserve(tbl.total_mamba_slots);
            ssm_state_.reserve(tbl.total_mamba_slots);
            for (uint32_t s = 0; s < tbl.total_mamba_slots; ++s) {
                conv_state_.emplace_back(d_conv_ch * hist * sizeof(float));
                ssm_state_.emplace_back(d_inner * size_t(hp.ssm_d_state) * sizeof(float));
            }
        }

        if (hp.n_attn_layers > 0) {
            const size_t QD = static_cast<size_t>(max_q_dim_);
            const size_t KD = static_cast<size_t>(max_kv_dim_);
            q_ = Buf(R * QD * 2);
            k_ = Buf(R * KD * 2);
            v_ = Buf(R * KD * 2);
            attn_ = Buf(R * QD * 2);
            const int pf_gen = (hp.n_embd_head_k == 256)
                ? tqllm_cuda::attention_gen256_partial_floats(max_q_heads_, int(context_), rows_)
                : tqllm_cuda::attention_gen_partial_floats(max_q_heads_, int(context_), rows_);
            const int pf = std::max(pf_gen, nk::nope_gqa_decode_partial_floats(max_q_heads_, int(hp.n_embd_head_k)));
            part_ = Buf(static_cast<size_t>(pf) * sizeof(float));
            max_in_cols = std::max(max_in_cols, QD);
            max_out_cols = std::max(max_out_cols, QD);

            kc_.reserve(tbl.total_attn_slots);
            vc_.reserve(tbl.total_attn_slots);
            for (uint32_t i = 0; i < hp.n_layer_trunk; ++i) {
                if (tbl.attn_slot[i] >= 0) {
                    const size_t kv_dim_i = size_t(hp.n_head_kv[i]) * size_t(hp.n_embd_head_k);
                    kc_.emplace_back(size_t(context_) * kv_dim_i * 2);
                    vc_.emplace_back(size_t(context_) * kv_dim_i * 2);
                }
            }
        }

        if (max_dense_ff_ > 0) {
            ffn_up_ = Buf(R * size_t(max_dense_ff_) * 2);
            max_in_cols = std::max(max_in_cols, size_t(max_dense_ff_));
            max_out_cols = std::max(max_out_cols, size_t(max_dense_ff_));
        }

        if (hp.n_moe_layers > 0) {
            const size_t moe_in = hp.moe_input_dim();
            const size_t topk = hp.n_expert_used;
            const size_t n_exp = hp.n_expert;
            const size_t ff_exp = hp.n_ff_exp;
            router_logits_ = Buf(R * n_exp * sizeof(float));
            router_bf16_ = Buf(R * n_exp * 2);
            topk_ids_ = Buf(R * topk * sizeof(int));
            topk_w_ = Buf(R * topk * sizeof(float));
            moe_counts_ = Buf(n_exp * sizeof(int));
            moe_groups_ = Buf(n_exp * R * sizeof(int));
            moe_in_ = Buf(R * moe_in * 2);
            moe_exp_up_ = Buf(R * topk * ff_exp * 2);
            moe_exp_up_h_ = Buf(R * topk * ff_exp * 2);
            moe_exp_down_ = Buf(R * topk * moe_in * 2);
            moe_sum_ = Buf(R * moe_in * 2);
            max_in_cols = std::max(max_in_cols, std::max(moe_in, ff_exp));
            max_out_cols = std::max(max_out_cols, std::max(n_exp, ff_exp));
            if (hp.n_ff_shexp > 0) {
                sh_up_ = Buf(R * size_t(hp.n_ff_shexp) * 2);
                sh_down_ = Buf(R * H * 2);
                max_in_cols = std::max(max_in_cols, size_t(hp.n_ff_shexp));
                max_out_cols = std::max(max_out_cols, size_t(hp.n_ff_shexp));
            }
        }

        x_half_ = Buf(R * max_in_cols * 2);
        y_half_ = Buf(R * max_out_cols * 2);
        w_scratch_h_ = Buf(max_w_scratch_elems_ * 2);
        const size_t max_q8_elems = std::max(
            max_in_cols,
            size_t(std::max<uint32_t>(1u, hp.n_expert_used)) * size_t(hp.n_ff_exp));
        norm_q8_ = Buf(((H + 31) / 32) * 32);
        norm_ds_ = Buf(((H + 31) / 32) * sizeof(float2));
        act_q8_ = Buf(((max_q8_elems + 31) / 32) * 32);
        act_ds_ = Buf(((max_q8_elems + 31) / 32) * sizeof(float2));
    }

    void reset_mamba_states() {
        for (auto & b : conv_state_) {
            if (b.bytes) {
                ck(cudaMemsetAsync(b.p, 0, b.bytes, stream));
            }
        }
        for (auto & b : ssm_state_) {
            if (b.bytes) {
                ck(cudaMemsetAsync(b.p, 0, b.bytes, stream));
            }
        }
    }

    void prepare_input_half(Basis basis, const bf16 * x, __half * xh, int cols, int n) {
        switch (basis) {
            case Basis::Plain:
                nk::bf16_to_f16(x, xh, size_t(n) * size_t(cols), stream);
                break;
            case Basis::Tq3Rot32:
                tqllm_cuda::tq3_rotate_h(x, xh, cols, n, stream);
                break;
            case Basis::Tq4Rot128:
                tqllm_cuda::tq4_rotate_h(x, xh, cols, n, stream);
                break;
        }
    }

    static int dp4a_fmt(const Mat & m) {
        if (!m.fmt || (m.cols & 31) != 0) return -1;
        const int id = m.fmt->u4h_id();
        if (id == 18 || id == 19 || id == 20) {
            bool tiled = false;
            m.fmt->pair_matvec_id(tiled);
            if (!tiled) return id;
        }
        return -1;
    }

    const __half * resolve_input_half(const Mat & m, const bf16 * input, int n, const __half * prepped_plain_h) {
        if (prepped_plain_h != nullptr && m.fmt->basis() == Basis::Plain) {
            return prepped_plain_h;
        }
        __half * xh = x_half_.as<__half>();
        prepare_input_half(m.fmt->basis(), input, xh, m.cols, n);
        return xh;
    }

    // y[n][m.rows] = x[n][m.cols] * W[m.rows][m.cols]^T
    void linear(const Mat & m, const bf16 * input, bf16 * output, int n,
                const __half * prepped_plain_h = nullptr,
                const int8_t * prepped_q8 = nullptr,
                const float2 * prepped_ds = nullptr) {
        const int df = (n == 1) ? dp4a_fmt(m) : -1;
        if (df >= 0) {
            const int8_t * xq = prepped_q8;
            const float2 * xds = prepped_ds;
            if (!xq || !xds) {
                int8_t * qb = act_q8_.as<int8_t>();
                float2 * dsb = act_ds_.as<float2>();
                nk::quantize_q8_1_bf16(input, qb, dsb, m.cols, stream);
                xq = qb;
                xds = dsb;
            }
            nk::dp4a_matvec_bf16(df, m.p, m.aux, xq, xds, output, m.rows, m.cols, stream);
            return;
        }

        const __half * xh = resolve_input_half(m, input, n, prepped_plain_h);

        if (n <= m.fmt->max_matvec_cols()) {
            m.fmt->matvec(m, xh, output, n, stream);
            return;
        }
        if (n <= m.fmt->fused_gemm_cols() && m.fmt->has_gemm() && m.fmt->gemm(m, xh, output, n, stream)) {
            return;
        }
        // Fallback: dequantize to FP16 scratch + cuBLAS GEMM (FP32 accumulate, portable sm_70..sm_121).
        __half * wh = w_scratch_h_.as<__half>();
        __half * yh = y_half_.as<__half>();
        m.fmt->dequant_h(m, wh, stream);
        const float alpha = 1.0f, beta = 0.0f;
        cb(cublasGemmEx(
            blas, CUBLAS_OP_T, CUBLAS_OP_N,
            m.rows, n, m.cols,
            &alpha,
            wh, CUDA_R_16F, m.cols,
            xh, CUDA_R_16F, m.cols,
            &beta,
            yh, CUDA_R_16F, m.rows,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        nk::f16_to_bf16(yh, output, size_t(n) * size_t(m.rows), stream);
    }

    // FP32-output linear projection for router and LM head.
    void linear_f32(const Mat & m, const bf16 * input, bf16 * bf_scratch, float * output_f32, int n,
                    const __half * prepped_plain_h = nullptr,
                    const int8_t * prepped_q8 = nullptr,
                    const float2 * prepped_ds = nullptr) {
        const int df = (n == 1) ? dp4a_fmt(m) : -1;
        if (df >= 0) {
            const int8_t * xq = prepped_q8;
            const float2 * xds = prepped_ds;
            if (!xq || !xds) {
                int8_t * qb = act_q8_.as<int8_t>();
                float2 * dsb = act_ds_.as<float2>();
                nk::quantize_q8_1_bf16(input, qb, dsb, m.cols, stream);
                xq = qb;
                xds = dsb;
            }
            nk::dp4a_matvec_f32(df, m.p, m.aux, xq, xds, output_f32, m.rows, m.cols, stream);
            return;
        }

        const __half * xh = resolve_input_half(m, input, n, prepped_plain_h);

        if (n <= m.fmt->max_matvec_cols()) {
            try {
                m.fmt->matvec_f32(m, xh, output_f32, n, stream);
                return;
            } catch (const std::runtime_error &) {
                m.fmt->matvec(m, xh, bf_scratch, n, stream);
                tqllm_cuda::common::bf16_to_f32(bf_scratch, output_f32, n * m.rows, stream);
                return;
            }
        }
        __half * wh = w_scratch_h_.as<__half>();
        m.fmt->dequant_h(m, wh, stream);
        const float alpha = 1.0f, beta = 0.0f;
        cb(cublasGemmEx(
            blas, CUBLAS_OP_T, CUBLAS_OP_N,
            m.rows, n, m.cols,
            &alpha,
            wh, CUDA_R_16F, m.cols,
            xh, CUDA_R_16F, m.cols,
            &beta,
            output_f32, CUDA_R_32F, m.rows,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    void run_mamba_layer(uint32_t l, const LayerWeights & L, const bf16 * nr, const __half * nr_h,
                         const int8_t * nr_q8, const float2 * nr_ds, bf16 * proj, int n) {
        const int slot = tbl.mamba_slot[l];
        const int d_inner = static_cast<int>(hp.ssm_d_inner);
        const int d_conv_ch = static_cast<int>(hp.ssm_conv_channels());
        const int d_conv = static_cast<int>(hp.ssm_d_conv);
        const int d_in_proj = static_cast<int>(hp.ssm_in_proj_dim());
        const int n_head = static_cast<int>(hp.ssm_n_head);
        const int head_dim = static_cast<int>(hp.ssm_head_dim);
        const int d_state = static_cast<int>(hp.ssm_d_state);
        const int n_group = static_cast<int>(hp.ssm_n_group);

        bf16 * zxBCdt = mamba_in_.as<bf16>();
        bf16 * xbc = mamba_xbc_.as<bf16>();
        float * yg = mamba_yg_.as<float>();
        bf16 * my = mamba_y_.as<bf16>();
        __half * my_h = (L.ssm_out.fmt->basis() == Basis::Plain && !(n == 1 && dp4a_fmt(L.ssm_out) >= 0))
            ? x_half_.as<__half>() : nullptr;
        float * c_st = conv_state_[static_cast<size_t>(slot)].as<float>();
        float * s_st = ssm_state_[static_cast<size_t>(slot)].as<float>();

        linear(L.ssm_in, nr, zxBCdt, n, nr_h, nr_q8, nr_ds);
        const bf16 * z_ptr = zxBCdt;
        const bf16 * xbc_in_ptr = zxBCdt + d_inner;
        const bf16 * dt_ptr = zxBCdt + d_inner + d_conv_ch;
        if (n == 1) {
            nk::mamba2_conv1d_step_bf16(
                xbc_in_ptr, c_st, L.ssm_conv1d.as<float>(),
                L.ssm_conv1d_b.p ? L.ssm_conv1d_b.as<float>() : nullptr,
                xbc, 1, d_conv_ch, d_conv, d_in_proj, stream);
            nk::mamba2_step_bf16(
                s_st, xbc, z_ptr, dt_ptr,
                L.ssm_dt_b.as<float>(), L.ssm_a.as<float>(), L.ssm_d.as<float>(),
                yg, 1, n_head, head_dim, d_state, n_group,
                d_in_proj, d_in_proj, 0.0f, stream);
            nk::mamba2_group_rmsnorm_bf16(
                yg, L.ssm_norm.as<float>(), my,
                1, d_inner, n_group, hp.f_norm_rms_eps, stream, my_h);
        } else {
            nk::mamba2_conv1d_prefill_bf16(
                xbc_in_ptr, c_st, L.ssm_conv1d.as<float>(),
                L.ssm_conv1d_b.p ? L.ssm_conv1d_b.as<float>() : nullptr,
                xbc, n, d_conv_ch, d_conv, d_in_proj, stream);
            nk::mamba2_scan_prefill_bf16(
                s_st, xbc, z_ptr, dt_ptr,
                L.ssm_dt_b.as<float>(), L.ssm_a.as<float>(), L.ssm_d.as<float>(),
                yg, n, n_head, head_dim, d_state, n_group,
                d_in_proj, d_in_proj, 0.0f, stream);
            nk::mamba2_group_rmsnorm_bf16(
                yg, L.ssm_norm.as<float>(), my,
                n, d_inner, n_group, hp.f_norm_rms_eps, stream, my_h);
        }
        linear(L.ssm_out, my, proj, n, my_h);
    }

    void run_attn_layer(uint32_t l, const LayerWeights & L, const bf16 * nr, const __half * nr_h,
                        const int8_t * nr_q8, const float2 * nr_ds, bf16 * proj, int n, int seq_max) {
        const int slot = tbl.attn_slot[l];
        const int nh = static_cast<int>(hp.n_head[l]);
        const int nkv = static_cast<int>(hp.n_head_kv[l]);
        const int hd = static_cast<int>(hp.n_embd_head_k);
        const int kvd = nkv * hd;
        const float scale = (hp.f_attention_scale > 0.0f)
            ? hp.f_attention_scale
            : (1.0f / std::sqrt(float(hd)));

        bf16 * q = q_.as<bf16>();
        bf16 * k = k_.as<bf16>();
        bf16 * v = v_.as<bf16>();
        bf16 * at = attn_.as<bf16>();
        bf16 * kc = kc_[static_cast<size_t>(slot)].as<bf16>();
        bf16 * vc = vc_[static_cast<size_t>(slot)].as<bf16>();
        const int * dp = dpos_.as<int>();

        linear(L.q, nr, q, n, nr_h, nr_q8, nr_ds);
        linear(L.k, nr, k, n, nr_h, nr_q8, nr_ds);
        linear(L.v, nr, v, n, nr_h, nr_q8, nr_ds);
        // Nemotron-H uses NoPE GQA (no rotary embeddings).
        nk::cache_write_bf16(k, v, kc, vc, n, kvd, dp, stream);
        if (hd == 128 || hd == 256) {
            if (n == 1) {
                nk::nope_gqa_decode_bf16(q, kc, vc, at, part_.as<float>(), dp, nh, nkv, hd, scale, stream);
            } else {
                nk::nope_gqa_prefill_bf16(q, kc, vc, at, dp, n, nh, nkv, hd, scale, stream);
            }
        } else if (hd == 256) {
            tqllm_cuda::attention_gen256(q, kc, vc, at, part_.as<float>(), dp, n, seq_max, nh, nkv, scale, true, stream);
        } else {
            tqllm_cuda::attention_gen128(q, kc, vc, at, part_.as<float>(), dp, n, seq_max, nh, nkv, scale, true, 0, stream);
        }
        linear(L.o, at, proj, n);
        if (L.o_b.p) {
            nk::add_bias_bf16(proj, L.o_b.as<float>(), n, static_cast<int>(hp.n_embd), stream);
        }
    }

    void run_mlp_layer(uint32_t l, const LayerWeights & L, const bf16 * nr, const __half * nr_h,
                       const int8_t * nr_q8, const float2 * nr_ds, bf16 * proj, int n) {
        const int ff = static_cast<int>(hp.n_ff[l]);
        bf16 * up = ffn_up_.as<bf16>();
        __half * up_h = (L.ffn_down.fmt->basis() == Basis::Plain && !(n == 1 && dp4a_fmt(L.ffn_down) >= 0))
            ? x_half_.as<__half>() : nullptr;
        linear(L.ffn_up, nr, up, n, nr_h, nr_q8, nr_ds);
        if (L.ffn_up_b.p) {
            nk::add_bias_bf16(up, L.ffn_up_b.as<float>(), n, ff, stream);
        }
        nk::relu2_mul_bf16(up, nullptr, up, size_t(n) * size_t(ff), 1.0f, stream, up_h);
        linear(L.ffn_down, up, proj, n, up_h);
        if (L.ffn_down_b.p) {
            nk::add_bias_bf16(proj, L.ffn_down_b.as<float>(), n, static_cast<int>(hp.n_embd), stream);
        }
    }

    void run_moe_layer(const LayerWeights & L, const bf16 * nr, const __half * nr_h,
                       const int8_t * nr_q8, const float2 * nr_ds, bf16 * proj, int n) {
        const int H = static_cast<int>(hp.n_embd);
        const int moe_in = static_cast<int>(hp.moe_input_dim());
        const int n_exp = static_cast<int>(hp.n_expert);
        const int topk = static_cast<int>(hp.n_expert_used);
        const int ff_exp = static_cast<int>(hp.n_ff_exp);

        float * r_logits = router_logits_.as<float>();
        int * ids = topk_ids_.as<int>();
        float * weights = topk_w_.as<float>();

        linear_f32(L.router, nr, router_bf16_.as<bf16>(), r_logits, n, nr_h, nr_q8, nr_ds);
        tqllm_cuda::moe_common::route(
            r_logits, L.exp_bias.as<float>(), ids, weights,
            n_exp, topk, hp.expert_weights_norm, hp.expert_weights_scale, stream, n);

        const bf16 * exp_in = nr;
        const __half * exp_in_plain_h = nr_h;
        const int8_t * exp_in_q8 = nr_q8;
        const float2 * exp_in_ds = nr_ds;
        if (hp.has_latent_moe()) {
            linear(L.latent_down, nr, moe_in_.as<bf16>(), n, nr_h, nr_q8, nr_ds);
            exp_in = moe_in_.as<bf16>();
            exp_in_plain_h = nullptr;
            exp_in_q8 = nullptr;
            exp_in_ds = nullptr;
        }

        bf16 * exp_up = moe_exp_up_.as<bf16>();
        bf16 * exp_down = moe_exp_down_.as<bf16>();
        if (L.use_stacked_exps) {
            const bool use_gemm = (n > 1) && tqllm::has_mma_m16n8();
            const int up_df = (n == 1) ? dp4a_fmt(L.up_exps) : -1;
            const int dn_df = (n == 1) ? dp4a_fmt(L.down_exps) : -1;
            int * counts = moe_counts_.as<int>();
            int * groups = moe_groups_.as<int>();
            if (use_gemm) {
                tqllm_cuda::moe_group(ids, counts, groups, n_exp, n, topk, stream);
            }

            if (up_df >= 0) {
                const int8_t * uq = exp_in_q8;
                const float2 * uds = exp_in_ds;
                if (!uq || !uds) {
                    int8_t * qb = act_q8_.as<int8_t>();
                    float2 * dsb = act_ds_.as<float2>();
                    nk::quantize_q8_1_bf16(exp_in, qb, dsb, moe_in, stream);
                    uq = qb;
                    uds = dsb;
                }
                nk::dp4a_expert_matvec_bf16(up_df, L.up_exps.p, L.up_exps.aux, uq, uds, exp_up, ff_exp, moe_in, ids, topk, false, stream);
            } else {
                const __half * xh = nullptr;
                if (exp_in_plain_h != nullptr && L.up_exps.fmt->basis() == Basis::Plain) {
                    xh = exp_in_plain_h;
                } else {
                    __half * xh_buf = x_half_.as<__half>();
                    prepare_input_half(L.up_exps.fmt->basis(), exp_in, xh_buf, moe_in, n);
                    xh = xh_buf;
                }
                if (!use_gemm || !L.up_exps.fmt->expert_gemm(L.up_exps, xh, exp_up, ff_exp, counts, groups, n, n_exp, topk, /*per_expert_input=*/false, stream)) {
                    L.up_exps.fmt->expert_matvec(L.up_exps, xh, exp_up, ff_exp, ids, n, topk, /*per_expert_input=*/false, stream);
                }
            }

            if (dn_df >= 0) {
                nk::relu2_mul_bf16(exp_up, nullptr, exp_up, size_t(topk) * size_t(ff_exp), 1.0f, stream, nullptr);
                int8_t * dq = act_q8_.as<int8_t>();
                float2 * dds = act_ds_.as<float2>();
                nk::quantize_q8_1_bf16(exp_up, dq, dds, topk * ff_exp, stream);
                nk::dp4a_expert_matvec_bf16(dn_df, L.down_exps.p, L.down_exps.aux, dq, dds, exp_down, moe_in, ff_exp, ids, topk, true, stream);
            } else {
                __half * up_h = moe_exp_up_h_.as<__half>();
                const bool down_plain = (L.down_exps.fmt->basis() == Basis::Plain);
                nk::relu2_mul_bf16(exp_up, nullptr, exp_up, size_t(n) * size_t(topk) * size_t(ff_exp), 1.0f, stream, down_plain ? up_h : nullptr);
                if (!down_plain) {
                    prepare_input_half(L.down_exps.fmt->basis(), exp_up, up_h, ff_exp, n * topk);
                }
                if (!use_gemm || !L.down_exps.fmt->expert_gemm(L.down_exps, up_h, exp_down, moe_in, counts, groups, n, n_exp, topk, /*per_expert_input=*/true, stream)) {
                    L.down_exps.fmt->expert_matvec(L.down_exps, up_h, exp_down, moe_in, ids, n, topk, /*per_expert_input=*/true, stream);
                }
            }
        } else {
            std::vector<int> h_ids(size_t(n) * size_t(topk));
            ck(cudaMemcpyAsync(h_ids.data(), ids, h_ids.size() * sizeof(int), cudaMemcpyDeviceToHost, stream));
            ck(cudaStreamSynchronize(stream));
            for (int t = 0; t < n; ++t) {
                const bf16 * tok_in = exp_in + size_t(t) * size_t(moe_in);
                for (int k = 0; k < topk; ++k) {
                    const int e = h_ids[size_t(t) * size_t(topk) + size_t(k)];
                    bf16 * u_dst = exp_up + (size_t(t) * size_t(topk) + size_t(k)) * size_t(ff_exp);
                    bf16 * d_dst = exp_down + (size_t(t) * size_t(topk) + size_t(k)) * size_t(moe_in);
                    linear(L.up_exps_vec[static_cast<size_t>(e)], tok_in, u_dst, 1);
                    nk::relu2_mul_bf16(u_dst, nullptr, u_dst, size_t(ff_exp), 1.0f, stream);
                    linear(L.down_exps_vec[static_cast<size_t>(e)], u_dst, d_dst, 1);
                }
            }
        }

        bf16 * routed_out = hp.has_latent_moe() ? moe_sum_.as<bf16>() : proj;
        __half * lat_up_h = (hp.has_latent_moe() && L.latent_up.fmt->basis() == Basis::Plain && !(n == 1 && dp4a_fmt(L.latent_up) >= 0))
            ? x_half_.as<__half>() : nullptr;
        nk::moe_weighted_sum_bf16(exp_down, weights, routed_out, n, topk, moe_in, stream, lat_up_h);
        if (hp.has_latent_moe()) {
            linear(L.latent_up, routed_out, proj, n, lat_up_h);
        }

        if (hp.n_ff_shexp > 0) {
            bf16 * su = sh_up_.as<bf16>();
            bf16 * sd = sh_down_.as<bf16>();
            __half * su_h = (L.sh_down.fmt->basis() == Basis::Plain && !(n == 1 && dp4a_fmt(L.sh_down) >= 0))
                ? x_half_.as<__half>() : nullptr;
            linear(L.sh_up, nr, su, n, nr_h, nr_q8, nr_ds);
            nk::relu2_mul_bf16(su, nullptr, su, size_t(n) * size_t(hp.n_ff_shexp), 1.0f, stream, su_h);
            linear(L.sh_down, su, sd, n, su_h);
            nk::residual_add_bf16(proj, sd, size_t(n) * size_t(H), stream);
        }
    }

    int decode_bucket(int seq_max) const {
        if (seq_max <= 512) return 0;
        if (seq_max <= 1024) return 1;
        if (seq_max <= 2048) return 2;
        if (seq_max <= 4096) return 3;
        return 4;
    }

    int decode_bucket_max(int b) const {
        const int caps[kDecodeGraphBuckets] = {512, 1024, 2048, 4096, static_cast<int>(context_)};
        return std::min(caps[b], static_cast<int>(context_));
    }

    void emit_forward_device(int n, int seq_max, bool head) {
        const int H = static_cast<int>(hp.n_embd);
        if (n == 1) {  // part of the decode graphs; forward() sends the inputs of a chunk
            const uint32_t * h = step_input_.host.data();
            ck(cudaMemcpyAsync(dpos_.p, h, sizeof(int), cudaMemcpyHostToDevice, stream));
            ck(cudaMemcpyAsync(tokens_.p, h + 1, sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        }

        bf16 * x = x_.as<bf16>();
        bf16 * nr = norm_.as<bf16>();
        __half * nr_h = norm_h_.as<__half>();
        int8_t * nr_q8 = (n == 1 && (H & 31) == 0) ? norm_q8_.as<int8_t>() : nullptr;
        float2 * nr_ds = (n == 1 && (H & 31) == 0) ? norm_ds_.as<float2>() : nullptr;
        bf16 * pr = proj_.as<bf16>();

        nk::gather_bf16(embd_.as<bf16>(), tokens_.as<uint32_t>(), x, n, H, stream);

        for (uint32_t l = 0; l < hp.n_layer_trunk; ++l) {
            const auto & L = layers_[l];
            nk::rmsnorm_bf16(x, L.attn_norm.as<float>(), nr, n, H, hp.f_norm_rms_eps, stream, nr_h, nr_q8, nr_ds);
            switch (L.type) {
                case NemotronHLayerType::Mamba2:
                    run_mamba_layer(l, L, nr, nr_h, nr_q8, nr_ds, pr, n);
                    break;
                case NemotronHLayerType::Attention:
                    run_attn_layer(l, L, nr, nr_h, nr_q8, nr_ds, pr, n, seq_max);
                    break;
                case NemotronHLayerType::DenseMlp:
                    run_mlp_layer(l, L, nr, nr_h, nr_q8, nr_ds, pr, n);
                    break;
                case NemotronHLayerType::MoE:
                    run_moe_layer(L, nr, nr_h, nr_q8, nr_ds, pr, n);
                    break;
                case NemotronHLayerType::MtpFolded:
                    break;
            }
            nk::residual_add_bf16(x, pr, size_t(n) * size_t(H), stream);
        }

        const bool head_dp4a = (head && n == 1 && dp4a_fmt(head_) >= 0);
        __half * head_h = (head && n == 1 && !head_dp4a && head_.fmt->basis() == Basis::Plain) ? x_half_.as<__half>() : nullptr;
        int8_t * head_q8 = (head_dp4a && (H & 31) == 0) ? norm_q8_.as<int8_t>() : nullptr;
        float2 * head_ds = (head_dp4a && (H & 31) == 0) ? norm_ds_.as<float2>() : nullptr;
        nk::rmsnorm_bf16(x, out_norm_.as<float>(), x, n, H, hp.f_norm_rms_eps, stream, head_h, head_q8, head_ds);
        if (!head) {
            return;
        }
        const bf16 * last = x + size_t(n - 1) * size_t(H);
        linear_f32(head_, last, head_bf16_.as<bf16>(), logits_.as<float>(), 1, head_h, head_q8, head_ds);
        nk::argmax_f32(logits_.as<float>(), static_cast<int>(hp.vocab_size), amax_.as<uint32_t>(), stream);
    }

    // Runs n consecutive tokens at positions [pos, pos + n). If head == true, computes logits of the last token.
    void forward(const uint32_t * ids, int n, uint32_t pos, bool head) {
        if (n < 1 || n > rows_ || uint64_t(pos) + uint64_t(n) > context_) {
            throw std::runtime_error("nemotron_h: token block outside context");
        }
        for (int i = 0; i < n; ++i) {
            if (ids[i] >= hp.vocab_size) {
                throw std::runtime_error("nemotron_h: token id outside vocabulary");
            }
        }
        if (pos == 0) {
            reset_mamba_states();
        }

        const int seq_max = static_cast<int>(pos) + n;
        if (n > 1) {
            inputs_.send(ids, size_t(n), pos, tokens_.p, dpos_.p, stream, "nemotron_h: token copy");
            emit_forward_device(n, seq_max, head);
            return;
        }
        uint32_t * h = step_input_.take(2, "nemotron_h: token staging");  // the pass before has read it: no wait after a pick
        h[0] = pos;
        h[1] = ids[0];
        step_forward(pos, seq_max, head);
        step_input_.copied.record(stream, "nemotron_h: token copy");
    }

    void step_forward(uint32_t pos, int seq_max, bool head) {
        if (pos > 0 && head && all_stacked_exps_) {
            const bool fixed_attn = (hp.n_attn_layers == 0 || hp.n_embd_head_k == 128 || hp.n_embd_head_k == 256);
            const int b = fixed_attn ? 0 : decode_bucket(seq_max);
            const int b_max = fixed_attn ? static_cast<int>(context_) : decode_bucket_max(b);
            graph_runner_.run(
                stream, b, uint64_t(0),
                [&] { emit_forward_device(1, b_max, true); },
                [&] { emit_forward_device(1, seq_max, true); });
            return;
        }

        emit_forward_device(1, seq_max, head);
    }

    void run(const uint32_t * ids, int n, uint32_t pos, bool head) {
        for (int i = 0; i < n; i += rows_) {
            const int m = std::min(rows_, n - i);
            forward(ids + i, m, pos + static_cast<uint32_t>(i), head && (i + m == n));
        }
    }

    uint32_t pick(const std::vector<uint32_t> & recent) override {
        if (sp_.temperature <= 0.0f) {
            uint32_t best = 0;
            ck(cudaMemcpyAsync(&best, amax_.p, sizeof(best), cudaMemcpyDeviceToHost, stream));
            ck(cudaStreamSynchronize(stream));
            return best;
        }
        std::vector<float> h(hp.vocab_size);
        ck(cudaMemcpyAsync(h.data(), logits_.p, h.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        ck(cudaStreamSynchronize(stream));
        std::vector<uint32_t> idx(h.size());
        for (size_t i = 0; i < idx.size(); ++i) {
            idx[i] = static_cast<uint32_t>(i);
        }
        const size_t k = std::min<size_t>(16, idx.size());
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](uint32_t a, uint32_t b) {
            return h[a] > h[b] || (h[a] == h[b] && a < b);
        });
        float l16[16]{};
        uint32_t i16[16]{};
        for (size_t i = 0; i < k; ++i) {
            i16[i] = idx[i];
            l16[i] = h[idx[i]];
        }
        return draw(top_dist(l16, i16, sp_, recent), rng_);
    }

    uint32_t step(uint32_t id, uint32_t pos, bool sample, float *) override {
        forward(&id, 1, pos, sample);
        if (!sample) {
            return 0;
        }
        uint32_t best = 0;
        ck(cudaMemcpyAsync(&best, amax_.p, sizeof(best), cudaMemcpyDeviceToHost, stream));
        ck(cudaStreamSynchronize(stream));
        return best;
    }

    const float * logits() const override { return logits_.as<float>(); }
    // Mamba-2 recurrent state is not rewindable without state snapshots; prefill cleanly from pos 0.
    uint32_t prefix_reuse(int, const std::vector<uint32_t> &) const override { return 0; }

    uint32_t prompt_base_pos() const override { return mk_guard_.injected_prefix_end(); }

    void check_prompt(const std::vector<uint32_t> & prompt) const override {
        if (prompt.empty()) {
            throw std::runtime_error("nemotron_h: empty prompt");
        }
        if (static_cast<uint64_t>(prompt_base_pos()) + prompt.size() + 1 >= context_) {
            throw std::runtime_error("nemotron_h: prompt fills context");
        }
    }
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
        caps.supports_hybrid = true;
        caps.format = "chsp";
        for (uint32_t i = 0; i < hp.n_layer_trunk; ++i) {
            if (hp.layer_types[i] == NemotronHLayerType::Attention) {
                caps.attn_layers.push_back(i);
            } else if (hp.layer_types[i] == NemotronHLayerType::Mamba2) {
                caps.recr_layers.push_back(i);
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
            (void) cudaStreamSynchronize(stream);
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
        if (slot != 0) return "nemotron_h: invalid slot for MongrelKV injection";
        if (page.format != MongrelKvFormat::Chsp) {
            return "mongrel_kv_unsupported_architecture: Nemotron-H supports CHSP hybrid state pages only";
        }

        const uint64_t geom_hash = (static_cast<uint64_t>(hp.n_layer_trunk) << 40u) ^
                                   (static_cast<uint64_t>(hp.n_mamba_layers) << 28u) ^
                                   (static_cast<uint64_t>(hp.n_attn_layers) << 16u) ^
                                   (static_cast<uint64_t>(hp.n_embd) ^ (static_cast<uint64_t>(hp.ssm_d_state) << 8u));
        const uint64_t cur_gen = page.cache_generation;
        const bool use_gpu_cache = (cur_gen != 0u);
        MongrelKvGpuCacheKey cache_key;
        if (use_gpu_cache) {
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

        auto rollback_device_state = [&](const std::vector<std::pair<size_t, size_t>> & touched_attn) noexcept {
            (void) cudaStreamSynchronize(stream);
            (void) cudaGetLastError();
            mk_upload_.reset();
            for (auto & b : conv_state_) {
                if (b.p && b.bytes) (void) cudaMemsetAsync(b.p, 0, b.bytes, stream);
            }
            for (auto & b : ssm_state_) {
                if (b.p && b.bytes) (void) cudaMemsetAsync(b.p, 0, b.bytes, stream);
            }
            for (size_t a = 0; a < touched_attn.size(); ++a) {
                if (a < kc_.size() && kc_[a].p && touched_attn[a].first > 0u) {
                    (void) cudaMemsetAsync(kc_[a].p, 0, touched_attn[a].first, stream);
                }
                if (a < vc_.size() && vc_[a].p && touched_attn[a].second > 0u) {
                    (void) cudaMemsetAsync(vc_[a].p, 0, touched_attn[a].second, stream);
                }
            }
            (void) cudaStreamSynchronize(stream);
            (void) cudaGetLastError();
            mk_guard_.disarm();
            ++mk_gpu_cache_stats_.rollbacks;
        };

        // Fast path: bounded GPU hydrated source cache hit (D2D only, zero CPU CHSP decode / conv transpose / H2D).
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
                std::vector<std::pair<size_t, size_t>> touched_attn;
                touched_attn.reserve(hit.kc.size());
                bool hit_ok = false;
                try {
                    for (size_t m = 0; m < hit.conv_state.size(); ++m) {
                        if (hit.conv_state[m].p && hit.conv_state[m].bytes > 0u) {
                            ck(cudaMemcpyAsync(conv_state_[m].p, hit.conv_state[m].p,
                                               hit.conv_state[m].bytes, cudaMemcpyDeviceToDevice, stream));
                        }
                        if (hit.ssm_state[m].p && hit.ssm_state[m].bytes > 0u) {
                            ck(cudaMemcpyAsync(ssm_state_[m].p, hit.ssm_state[m].p,
                                               hit.ssm_state[m].bytes, cudaMemcpyDeviceToDevice, stream));
                        }
                    }
                    for (size_t a = 0; a < hit.kc.size(); ++a) {
                        touched_attn.emplace_back(hit.kc[a].bytes, hit.vc[a].bytes);
                        if (hit.kc[a].p && hit.kc[a].bytes > 0u) {
                            ck(cudaMemcpyAsync(kc_[a].p, hit.kc[a].p, hit.kc[a].bytes, cudaMemcpyDeviceToDevice, stream));
                        }
                        if (hit.vc[a].p && hit.vc[a].bytes > 0u) {
                            ck(cudaMemcpyAsync(vc_[a].p, hit.vc[a].p, hit.vc[a].bytes, cudaMemcpyDeviceToDevice, stream));
                        }
                    }
                    if (mk_test_fault_ == 2) {
                        mk_test_fault_ = 0;
                        throw std::runtime_error("injected Nemotron-H GPU cache hit fault");
                    }
                    ck(cudaStreamSynchronize(stream));
                    mk_guard_.arm(hit.n_pos, page.pinned_sha256);
                    ++mk_gpu_cache_stats_.hits;
                    hit_ok = true;
                } catch (...) {
                    rollback_device_state(touched_attn);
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

        const ChspTargetContract contract = nemotron_h_build_chsp_contract(hp, context_);
        // Phase 1: full host decode, pure-NoPE & geometry validation (zero GPU mutation on error).
        ChspHydrationPlan plan;
        const auto err = plan_chsp_hydration(page, contract, plan, MongrelKvStageMode::Bf16Direct);
        if (!err.ok()) return err.code + ": " + err.message;
        if (plan.mamba_layers.size() != conv_state_.size() || plan.mamba_layers.size() != ssm_state_.size() ||
            plan.attn_layers.size() != kc_.size() || plan.attn_layers.size() != vc_.size()) {
            return "mongrel_kv_invalid: Nemotron-H CHSP layer count mismatches allocated state slots";
        }

        // Transpose CHSP conv_state from tap-major [d_conv - 1, d_conv_ch] to channel-major [d_conv_ch, d_conv - 1]
        // and verify every buffer fits allocated device slabs BEFORE touching GPU state.
        const uint32_t conv_hist = hp.ssm_d_conv > 0 ? (hp.ssm_d_conv - 1u) : 0u;
        const uint32_t conv_ch = hp.ssm_conv_channels();
        std::vector<std::vector<float>> transposed_convs(plan.mamba_layers.size());
        size_t total_upload_bytes = 0u;
        for (size_t m = 0; m < plan.mamba_layers.size(); ++m) {
            const auto & ml = plan.mamba_layers[m];
            if (!ml.conv_state.empty()) {
                const auto terr = transpose_chsp_conv_to_channel_major(
                    ml.conv_state, conv_hist, conv_ch, transposed_convs[m]);
                if (!terr.ok()) return terr.code + ": " + terr.message;
                const size_t cb = transposed_convs[m].size() * sizeof(float);
                if (cb > conv_state_[m].bytes) {
                    return "mongrel_kv_invalid: Nemotron-H CHSP conv_state exceeds device buffer";
                }
                total_upload_bytes += cb;
            }
            const size_t sb = ml.ssm_state.size() * sizeof(float);
            if (sb > ssm_state_[m].bytes) {
                return "mongrel_kv_invalid: Nemotron-H CHSP ssm_state exceeds device buffer";
            }
            total_upload_bytes += sb;
        }
        for (size_t a = 0; a < plan.attn_layers.size(); ++a) {
            const auto & al = plan.attn_layers[a];
            if (al.k_bf16_bytes() > kc_[a].bytes || al.v_bf16_bytes() > vc_[a].bytes) {
                return "mongrel_kv_invalid: Nemotron-H CHSP KV slab exceeds device buffer";
            }
            total_upload_bytes += al.k_bf16_bytes() + al.v_bf16_bytes();
        }

        // Phase 2: atomic pinned-ring H2D upload with full F2 rollback scrubbing on device failure.
        // Decode CUDA graphs bind fixed device addresses (conv_state_, ssm_state_, kc_, vc_, dpos_, tokens_)
        // and stay valid across MongrelKV injections without clearing graph_runner_.
        if (!mk_upload_ && total_upload_bytes >= kMongrelKvStripedUploadMinBytes) {
            (void) mk_upload_.try_init(kMongrelKvStripedUploadSlotBytes);
        }
        std::vector<std::pair<size_t, size_t>> touched_attn;
        touched_attn.reserve(plan.attn_layers.size());
        auto upload_buf = [&](void * dst, const void * src, size_t bytes, const char * what) {
            if (bytes == 0u) return;
            if (mk_upload_) {
                mk_upload_.upload(dst, src, bytes, stream, what);
            } else {
                ck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
            }
        };
        try {
            for (size_t m = 0; m < plan.mamba_layers.size(); ++m) {
                const auto & ml = plan.mamba_layers[m];
                if (!transposed_convs[m].empty()) {
                    upload_buf(conv_state_[m].p, transposed_convs[m].data(),
                               transposed_convs[m].size() * sizeof(float), "nemotron_h mongrelkv conv upload");
                }
                if (!ml.ssm_state.empty()) {
                    upload_buf(ssm_state_[m].p, ml.ssm_state.data(),
                               ml.ssm_state.size() * sizeof(float), "nemotron_h mongrelkv ssm upload");
                }
            }
            for (size_t a = 0; a < plan.attn_layers.size(); ++a) {
                const auto & al = plan.attn_layers[a];
                touched_attn.emplace_back(al.k_bf16_bytes(), al.v_bf16_bytes());
                upload_buf(kc_[a].p, al.k_bf16_raw(), al.k_bf16_bytes(), "nemotron_h mongrelkv K upload");
                upload_buf(vc_[a].p, al.v_bf16_raw(), al.v_bf16_bytes(), "nemotron_h mongrelkv V upload");
            }
            if (mk_test_fault_ == 1) {
                mk_test_fault_ = 0;
                throw std::runtime_error("injected Nemotron-H device upload fault");
            }
            ck(cudaStreamSynchronize(stream));
        } catch (const std::exception & e) {
            rollback_device_state(touched_attn);
            return std::string("mongrel_kv_io_error: Nemotron-H device upload failed: ") + e.what();
        } catch (...) {
            rollback_device_state(touched_attn);
            return "mongrel_kv_io_error: Nemotron-H device upload failed";
        }

        // Best-effort populate bounded GPU hydrated source cache via D2D copy when VRAM headroom permits.
        // Keep `ce` declared outside try so any in-flight D2D copies on `stream` drain before destruction on throw.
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
                    ce.n_pos = plan.n_pos;
                    ce.total_bytes = total_upload_bytes;
                    ce.conv_state.reserve(plan.mamba_layers.size());
                    ce.ssm_state.reserve(plan.mamba_layers.size());
                    for (size_t m = 0; m < plan.mamba_layers.size(); ++m) {
                        const size_t cb = transposed_convs[m].size() * sizeof(float);
                        const size_t sb = plan.mamba_layers[m].ssm_state.size() * sizeof(float);
                        ce.conv_state.emplace_back(cb);
                        ce.ssm_state.emplace_back(sb);
                        if (cb > 0u) ck(cudaMemcpyAsync(ce.conv_state.back().p, conv_state_[m].p, cb, cudaMemcpyDeviceToDevice, stream));
                        if (sb > 0u) ck(cudaMemcpyAsync(ce.ssm_state.back().p, ssm_state_[m].p, sb, cudaMemcpyDeviceToDevice, stream));
                    }
                    ce.kc.reserve(plan.attn_layers.size());
                    ce.vc.reserve(plan.attn_layers.size());
                    for (size_t a = 0; a < plan.attn_layers.size(); ++a) {
                        const size_t kb = plan.attn_layers[a].k_bf16_bytes();
                        const size_t vb = plan.attn_layers[a].v_bf16_bytes();
                        ce.kc.emplace_back(kb);
                        ce.vc.emplace_back(vb);
                        if (kb > 0u) ck(cudaMemcpyAsync(ce.kc.back().p, kc_[a].p, kb, cudaMemcpyDeviceToDevice, stream));
                        if (vb > 0u) ck(cudaMemcpyAsync(ce.vc.back().p, vc_[a].p, vb, cudaMemcpyDeviceToDevice, stream));
                    }
                    ck(cudaStreamSynchronize(stream));
                    mk_gpu_cache_.push_front(std::move(ce));
                    mk_gpu_cache_bytes_ += mk_gpu_cache_.front().total_bytes;
                } catch (...) {
                    (void) cudaStreamSynchronize(stream);
                    (void) cudaGetLastError();
                }
            }
        }

        mk_guard_.arm(plan.n_pos, page.pinned_sha256);
        return {};
#endif
    }

    void clear_mongrel_kv(int) noexcept override {
        (void) cudaStreamSynchronize(stream);
        (void) cudaGetLastError();
        mk_guard_.disarm();
        try {
            reset_mamba_states();
        } catch (...) {
            (void) cudaGetLastError();
        }
    }

    void read_prompt(const std::vector<uint32_t> & prompt) override {
        if (mk_guard_.active()) {
            const uint32_t base_pos = mk_guard_.injected_prefix_end();
            if (static_cast<uint64_t>(base_pos) + prompt.size() + 1 >= context_) {
                throw std::runtime_error("nemotron_h: injected CHSP prefix + prompt exceeds context capacity");
            }
            run(prompt.data(), static_cast<int>(prompt.size()), base_pos, true);
            return;
        }
        run(prompt.data(), static_cast<int>(prompt.size()), 0, true);
    }
    void run_token(uint32_t token, uint32_t pos) override { forward(&token, 1, pos, true); }
    bool is_end(uint32_t token) const override { return tok_.is_eog(token); }
    bool graph_stats(GraphStats & out) const override {
        out = graph_runner_.stats();
        return true;
    }
    bool set_step_graphs(bool on) override {
        ck(cudaStreamSynchronize(stream));
        graph_runner_.set_disabled(!on);
        return true;
    }

    void verify(const uint32_t * t, int n, uint32_t pos, uint32_t * next) override {
        if (mk_guard_.active() && !mk_guard_.can_verify_at(pos)) {
            throw std::invalid_argument("nemotron_h verify: position falls inside protected CHSP prefix");
        }
        if (n < 0 || n > 8) {
            throw std::invalid_argument("nemotron_h verify: expected 0..8 tokens");
        }
        if (n == 0) {
            return;
        }
        if (!vlog_.p) {
            vlog_ = Buf(size_t(8) * size_t(hp.vocab_size) * sizeof(float));
        }
        for (int i = 0; i < n; ++i) {
            next[i] = step(t[i], pos + static_cast<uint32_t>(i), true, nullptr);
            ck(cudaMemcpyAsync(
                vlog_.as<float>() + size_t(i) * size_t(hp.vocab_size),
                logits_.p,
                size_t(hp.vocab_size) * sizeof(float),
                cudaMemcpyDeviceToDevice,
                stream));
        }
        ck(cudaStreamSynchronize(stream));
    }
    const float * verify_logits() const override { return vlog_.p ? vlog_.as<float>() : nullptr; }
    void commit(int) override {}
    void synchronize() override { ck(cudaStreamSynchronize(stream)); }
    uint32_t layers() const override { return hp.n_layer_trunk; }
    uint32_t hidden() const override { return hp.n_embd; }
    uint32_t vocab() const override { return hp.vocab_size; }
    uint32_t eos() const override { return tok_.eos_id(); }
    uint32_t context() const override { return context_; }
    EngineMemory memory_report() const override {
        EngineMemory m;
        for (uint32_t i = 0; i < hp.n_layer_trunk; ++i) {
            if (hp.layer_types[i] == NemotronHLayerType::Attention) {
                m.kv_token += size_t(hp.n_head_kv[i]) * size_t(hp.n_embd_head_k) * 4u;  // K + V in BF16
            }
        }
        return m;
    }
};

}  // namespace

std::unique_ptr<Engine> make_nemotron_h_engine(
    const std::string & path,
    const std::string & tokenizer,
    uint32_t context,
    int slots,
    const EngineOptions & options
) {
    (void)options;
    return std::make_unique<NemotronHEngine>(path, tokenizer, context, slots);
}

}  // namespace tqllm
