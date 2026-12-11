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
#include "engine.hpp"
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
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <random>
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

    template <class T>
    T * as() const { return static_cast<T *>(p); }
};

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

struct NemotronHEngine final : Engine {
    NemotronHHparams hp;
    NemotronHLayerTable tbl;
    uint32_t context_ = 0;
    int rows_ = 256;  // prefill chunk size (decode is n = 1)
    cudaStream_t stream{};
    cublasHandle_t blas{};
    Tokenizer tok_;

    std::vector<Buf> arena_;  // owns device storage backing loaded Mat descriptors
    Buf embd_;                // BF16 [vocab_size, n_embd]
    Buf out_norm_;            // FP32 [n_embd]
    Mat head_;                // [vocab_size, n_embd]
    std::vector<LayerWeights> layers_;

    // Sparse per-layer states: Mamba-2 conv + SSM (n_mamba_layers) and NoPE GQA KV (n_attn_layers).
    std::vector<Buf> conv_state_;  // FP32 [d_conv_ch, d_conv - 1]
    std::vector<Buf> ssm_state_;   // FP32 [ssm_n_head, ssm_head_dim, ssm_d_state]
    std::vector<Buf> kc_, vc_;     // BF16 [context_, kv_dim]

    // Activation & matmul scratch buffers
    Buf x_, norm_, proj_, logits_, head_bf16_, amax_, dpos_, tokens_;
    int * h_pos_ = nullptr;
    uint32_t * h_tokens_ = nullptr;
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

    struct Gen {
        uint32_t tok = 0;
        uint32_t pos = 0;
        uint32_t count = 0;
        std::vector<uint32_t> out;
        bool done = true;
        std::chrono::steady_clock::time_point t1;
        uint64_t prefill_us = 0;
        uint64_t steps = 0;
    } gen_;

    SamplingParams sp_;
    bool ignore_eos_ = false;
    std::mt19937_64 rng_{0};

    NemotronHEngine(const std::string & path, const std::string & tokpath, uint32_t ctx, int slots)
        : context_(ctx), rows_(std::min<int>(256, static_cast<int>(ctx))) {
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
            if (h_pos_) {
                cudaFreeHost(h_pos_);
                h_pos_ = nullptr;
            }
            if (h_tokens_) {
                cudaFreeHost(h_tokens_);
                h_tokens_ = nullptr;
            }
            if (blas) {
                cublasDestroy(blas);
            }
            if (stream) {
                cudaStreamDestroy(stream);
            }
            throw;
        }
    }

    ~NemotronHEngine() override {
        if (h_pos_) {
            cudaFreeHost(h_pos_);
        }
        if (h_tokens_) {
            cudaFreeHost(h_tokens_);
        }
        if (blas) {
            cublasDestroy(blas);
        }
        if (stream) {
            cudaStreamDestroy(stream);
        }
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
    }

    void allocate() {
        const size_t R = static_cast<size_t>(rows_);
        const size_t H = static_cast<size_t>(hp.n_embd);

        x_ = Buf(R * H * 2);
        norm_ = Buf(R * H * 2);
        proj_ = Buf(R * H * 2);
        logits_ = Buf(size_t(hp.vocab_size) * sizeof(float));
        head_bf16_ = Buf(size_t(hp.vocab_size) * 2);
        amax_ = Buf(sizeof(uint32_t));
        dpos_ = Buf(sizeof(int));
        tokens_ = Buf(R * sizeof(uint32_t));
        ck(cudaMallocHost(&h_pos_, sizeof(int)));
        ck(cudaMallocHost(&h_tokens_, R * sizeof(uint32_t)));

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
            const int pf = (hp.n_embd_head_k == 256)
                ? tqllm_cuda::attention_gen256_partial_floats(max_q_heads_, int(context_), rows_)
                : tqllm_cuda::attention_gen_partial_floats(max_q_heads_, int(context_), rows_);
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
    }

    void reset_mamba_states() {
        for (auto & b : conv_state_) {
            if (b.n) {
                ck(cudaMemsetAsync(b.p, 0, b.n, stream));
            }
        }
        for (auto & b : ssm_state_) {
            if (b.n) {
                ck(cudaMemsetAsync(b.p, 0, b.n, stream));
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

    // y[n][m.rows] = x[n][m.cols] * W[m.rows][m.cols]^T
    void linear(const Mat & m, const bf16 * input, bf16 * output, int n) {
        __half * xh = x_half_.as<__half>();
        prepare_input_half(m.fmt->basis(), input, xh, m.cols, n);

        if (n <= m.fmt->max_matvec_cols()) {
            m.fmt->matvec(m, xh, output, n, stream);
            return;
        }
        if (n <= 128 && m.fmt->has_gemm() && m.fmt->gemm(m, xh, output, n, stream)) {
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
    void linear_f32(const Mat & m, const bf16 * input, bf16 * bf_scratch, float * output_f32, int n) {
        __half * xh = x_half_.as<__half>();
        prepare_input_half(m.fmt->basis(), input, xh, m.cols, n);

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

    void run_mamba_layer(uint32_t l, const LayerWeights & L, const bf16 * nr, bf16 * proj, int n) {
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
        float * c_st = conv_state_[static_cast<size_t>(slot)].as<float>();
        float * s_st = ssm_state_[static_cast<size_t>(slot)].as<float>();

        linear(L.ssm_in, nr, zxBCdt, n);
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
                1, d_inner, n_group, hp.f_norm_rms_eps, stream);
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
                n, d_inner, n_group, hp.f_norm_rms_eps, stream);
        }
        linear(L.ssm_out, my, proj, n);
    }

    void run_attn_layer(uint32_t l, const LayerWeights & L, const bf16 * nr, bf16 * proj, int n, int seq_max) {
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

        linear(L.q, nr, q, n);
        linear(L.k, nr, k, n);
        linear(L.v, nr, v, n);
        // Nemotron-H uses NoPE GQA (no rotary embeddings).
        nk::cache_write_bf16(k, v, kc, vc, n, kvd, dp, stream);
        if (hd == 256) {
            tqllm_cuda::attention_gen256(q, kc, vc, at, part_.as<float>(), dp, n, seq_max, nh, nkv, scale, true, stream);
        } else {
            tqllm_cuda::attention_gen128(q, kc, vc, at, part_.as<float>(), dp, n, seq_max, nh, nkv, scale, true, 0, stream);
        }
        linear(L.o, at, proj, n);
        if (L.o_b.p) {
            nk::add_bias_bf16(proj, L.o_b.as<float>(), n, static_cast<int>(hp.n_embd), stream);
        }
    }

    void run_mlp_layer(uint32_t l, const LayerWeights & L, const bf16 * nr, bf16 * proj, int n) {
        const int ff = static_cast<int>(hp.n_ff[l]);
        bf16 * up = ffn_up_.as<bf16>();
        linear(L.ffn_up, nr, up, n);
        if (L.ffn_up_b.p) {
            nk::add_bias_bf16(up, L.ffn_up_b.as<float>(), n, ff, stream);
        }
        nk::relu2_mul_bf16(up, nullptr, up, size_t(n) * size_t(ff), 1.0f, stream);
        linear(L.ffn_down, up, proj, n);
        if (L.ffn_down_b.p) {
            nk::add_bias_bf16(proj, L.ffn_down_b.as<float>(), n, static_cast<int>(hp.n_embd), stream);
        }
    }

    void run_moe_layer(const LayerWeights & L, const bf16 * nr, bf16 * proj, int n) {
        const int H = static_cast<int>(hp.n_embd);
        const int moe_in = static_cast<int>(hp.moe_input_dim());
        const int n_exp = static_cast<int>(hp.n_expert);
        const int topk = static_cast<int>(hp.n_expert_used);
        const int ff_exp = static_cast<int>(hp.n_ff_exp);

        float * r_logits = router_logits_.as<float>();
        int * ids = topk_ids_.as<int>();
        float * weights = topk_w_.as<float>();

        linear_f32(L.router, nr, router_bf16_.as<bf16>(), r_logits, n);
        tqllm_cuda::moe_common::route(
            r_logits, L.exp_bias.as<float>(), ids, weights,
            n_exp, topk, hp.expert_weights_norm, hp.expert_weights_scale, stream, n);

        const bf16 * exp_in = nr;
        if (hp.has_latent_moe()) {
            linear(L.latent_down, nr, moe_in_.as<bf16>(), n);
            exp_in = moe_in_.as<bf16>();
        }

        bf16 * exp_up = moe_exp_up_.as<bf16>();
        bf16 * exp_down = moe_exp_down_.as<bf16>();
        if (L.use_stacked_exps) {
            __half * xh = x_half_.as<__half>();
            prepare_input_half(L.up_exps.fmt->basis(), exp_in, xh, moe_in, n);
            const bool use_gemm = (n > 1) && tqllm::has_mma_m16n8();
            int * counts = moe_counts_.as<int>();
            int * groups = moe_groups_.as<int>();
            if (use_gemm) {
                tqllm_cuda::moe_group(ids, counts, groups, n_exp, n, topk, stream);
            }
            if (!use_gemm || !L.up_exps.fmt->expert_gemm(L.up_exps, xh, exp_up, ff_exp, counts, groups, n, n_exp, topk, /*per_expert_input=*/false, stream)) {
                L.up_exps.fmt->expert_matvec(L.up_exps, xh, exp_up, ff_exp, ids, n, topk, /*per_expert_input=*/false, stream);
            }
            nk::relu2_mul_bf16(exp_up, nullptr, exp_up, size_t(n) * size_t(topk) * size_t(ff_exp), 1.0f, stream);

            __half * up_h = moe_exp_up_h_.as<__half>();
            prepare_input_half(L.down_exps.fmt->basis(), exp_up, up_h, ff_exp, n * topk);
            if (!use_gemm || !L.down_exps.fmt->expert_gemm(L.down_exps, up_h, exp_down, moe_in, counts, groups, n, n_exp, topk, /*per_expert_input=*/true, stream)) {
                L.down_exps.fmt->expert_matvec(L.down_exps, up_h, exp_down, moe_in, ids, n, topk, /*per_expert_input=*/true, stream);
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
        nk::moe_weighted_sum_bf16(exp_down, weights, routed_out, n, topk, moe_in, stream);
        if (hp.has_latent_moe()) {
            linear(L.latent_up, routed_out, proj, n);
        }

        if (hp.n_ff_shexp > 0) {
            bf16 * su = sh_up_.as<bf16>();
            bf16 * sd = sh_down_.as<bf16>();
            linear(L.sh_up, nr, su, n);
            nk::relu2_mul_bf16(su, nullptr, su, size_t(n) * size_t(hp.n_ff_shexp), 1.0f, stream);
            linear(L.sh_down, su, sd, n);
            nk::residual_add_bf16(proj, sd, size_t(n) * size_t(H), stream);
        }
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

        const int H = static_cast<int>(hp.n_embd);
        const int ipos = static_cast<int>(pos);
        const int seq_max = ipos + n;
        *h_pos_ = ipos;
        std::memcpy(h_tokens_, ids, size_t(n) * sizeof(uint32_t));
        ck(cudaMemcpyAsync(dpos_.p, h_pos_, sizeof(int), cudaMemcpyHostToDevice, stream));
        ck(cudaMemcpyAsync(tokens_.p, h_tokens_, size_t(n) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));

        bf16 * x = x_.as<bf16>();
        bf16 * nr = norm_.as<bf16>();
        bf16 * pr = proj_.as<bf16>();

        nk::gather_bf16(embd_.as<bf16>(), tokens_.as<uint32_t>(), x, n, H, stream);

        for (uint32_t l = 0; l < hp.n_layer_trunk; ++l) {
            const auto & L = layers_[l];
            nk::rmsnorm_bf16(x, L.attn_norm.as<float>(), nr, n, H, hp.f_norm_rms_eps, stream);
            switch (L.type) {
                case NemotronHLayerType::Mamba2:
                    run_mamba_layer(l, L, nr, pr, n);
                    break;
                case NemotronHLayerType::Attention:
                    run_attn_layer(l, L, nr, pr, n, seq_max);
                    break;
                case NemotronHLayerType::DenseMlp:
                    run_mlp_layer(l, L, nr, pr, n);
                    break;
                case NemotronHLayerType::MoE:
                    run_moe_layer(L, nr, pr, n);
                    break;
                case NemotronHLayerType::MtpFolded:
                    break;
            }
            nk::residual_add_bf16(x, pr, size_t(n) * size_t(H), stream);
        }

        nk::rmsnorm_bf16(x, out_norm_.as<float>(), x, n, H, hp.f_norm_rms_eps, stream);
        if (!head) {
            return;
        }
        const bf16 * last = x + size_t(n - 1) * size_t(H);
        linear_f32(head_, last, head_bf16_.as<bf16>(), logits_.as<float>(), 1);
        nk::argmax_f32(logits_.as<float>(), static_cast<int>(hp.vocab_size), amax_.as<uint32_t>(), stream);
    }

    void run(const uint32_t * ids, int n, uint32_t pos, bool head) {
        for (int i = 0; i < n; i += rows_) {
            const int m = std::min(rows_, n - i);
            forward(ids + i, m, pos + static_cast<uint32_t>(i), head && (i + m == n));
        }
    }

    uint32_t pick(const std::vector<uint32_t> & recent) {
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
    bool incremental() const override { return true; }
    void set_ignore_eos(bool on) override { ignore_eos_ = on; }
    void set_sampling(float t, float top_p, int top_k, uint64_t seed, float presence) override {
        sp_.temperature = t;
        sp_.top_p = top_p;
        sp_.top_k = top_k;
        sp_.presence = presence;
        sp_.seed = seed;
        rng_.seed(seed ? seed : std::random_device{}());
    }
    void set_penalties(float repeat, float frequency) override {
        sp_.repeat = repeat;
        sp_.frequency = frequency;
    }

    // Mamba-2 recurrent state is not rewindable without state snapshots; prefill cleanly from pos 0.
    uint32_t prefix_reuse(int, const std::vector<uint32_t> &) const override { return 0; }

    void spec_begin(const std::vector<uint32_t> & prompt, uint32_t count, int) override {
        if (prompt.empty()) {
            throw std::runtime_error("nemotron_h: empty prompt");
        }
        if (prompt.size() + 1 >= context_) {
            throw std::runtime_error("nemotron_h: prompt fills context");
        }
        const auto t0 = std::chrono::steady_clock::now();
        run(prompt.data(), static_cast<int>(prompt.size()), 0, true);
        gen_ = Gen{};
        gen_.count = count;
        gen_.pos = static_cast<uint32_t>(prompt.size());
        gen_.done = (count == 0);
        gen_.tok = pick({});
        gen_.t1 = std::chrono::steady_clock::now();
        gen_.prefill_us = static_cast<uint64_t>(
            std::chrono::duration<double, std::micro>(gen_.t1 - t0).count());
    }

    bool spec_advance() override {
        if (gen_.done) {
            return false;
        }
        if (tok_.is_eog(gen_.tok) && !ignore_eos_) {
            gen_.done = true;
            return false;
        }
        gen_.out.push_back(gen_.tok);
        if (gen_.out.size() >= gen_.count || gen_.pos + 1 >= context_) {
            gen_.done = true;
            return false;
        }
        forward(&gen_.tok, 1, gen_.pos, true);
        ++gen_.pos;
        gen_.tok = pick(gen_.out);
        ++gen_.steps;
        return true;
    }

    std::vector<uint32_t> spec_finish(uint64_t * stats) override {
        if (stats) {
            stats[0] = gen_.steps;
            stats[1] = 0;
            stats[2] = 0;
            stats[3] = static_cast<uint64_t>(
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - gen_.t1).count());
            stats[4] = gen_.prefill_us;
        }
        auto out = std::move(gen_.out);
        gen_ = Gen{};
        return out;
    }

    const std::vector<uint32_t> & spec_tokens(int) const override { return gen_.out; }

    void verify(const uint32_t * t, int n, uint32_t pos, uint32_t * next) override {
        for (int i = 0; i < n; ++i) {
            next[i] = step(t[i], pos + static_cast<uint32_t>(i), true, nullptr);
        }
    }
    void commit(int) override {}
    void synchronize() override { ck(cudaStreamSynchronize(stream)); }
    uint32_t layers() const override { return hp.n_layer_trunk; }
    uint32_t hidden() const override { return hp.n_embd; }
    uint32_t vocab() const override { return hp.vocab_size; }
    uint32_t eos() const override { return tok_.eos_id(); }
    uint32_t context() const override { return context_; }
    size_t kv_token_bytes() const override {
        size_t per_tok = 0;
        for (uint32_t i = 0; i < hp.n_layer_trunk; ++i) {
            if (hp.layer_types[i] == NemotronHLayerType::Attention) {
                per_tok += size_t(hp.n_head_kv[i]) * size_t(hp.n_embd_head_k) * 4u;  // K + V in BF16
            }
        }
        return per_tok;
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
