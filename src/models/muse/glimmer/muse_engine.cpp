// Muse Glimmer GPU engine: dense decoder with WeightFormat linear dispatch (TQ3_4S, TQ4, Q4_K, Q6_K,
// Q8_0/Q8E/I8H, IQ*, BF16, FP16, F32), native quantized token-embedding gather, fused scaleless embed_norm,
// packed QKVG & GateUp projections, hybrid SWA (RoPE + ring-buffer KV) / global (NoPE + full KV) attention,
// fused QK-norm + RoPE + KV write, shared-memory tiled GQA prefill & warp-GQA split-K decode attention with
// fused sigmoid gate, fused post-norm + residual + pre-norm + basis rotation, GPU argmax, and CUDA Graphs.
#include "attention_gen.cuh"
#include "dequant.hpp"
#include "dev_alloc.cuh"
#include "engine.hpp"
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

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tqllm {
namespace {

using bf16 = __nv_bfloat16;
namespace mk = tqllm_muse;

static constexpr int kGraphBucketStep = 256;

void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("muse: ") + cudaGetErrorString(e));
    }
}

void cb(cublasStatus_t e) {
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

uint16_t f32_to_bf16_host(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

const char * ggml_embed_type_name(uint32_t t) {
    switch (t) {
        case GGML_TQ3_4S: return "TQ3_4S";
        case GGML_Q6_K: return "Q6_K";
        case GGML_Q8_0: return "Q8_0";
        case GGML_Q4_K: return "Q4_K";
        case GGML_Q3_K: return "Q3_K";
        case GGML_Q5_K: return "Q5_K";
        case GGML_IQ3_S: return "IQ3_S";
        case GGML_IQ4_XS: return "IQ4_XS";
        case GGML_BF16: return "BF16";
        default: return "other";
    }
}

bool has_native_embed_gather(uint32_t t) {
    switch (t) {
        case GGML_TQ3_4S:
        case GGML_Q6_K:
        case GGML_Q8_0:
        case GGML_Q4_K:
        case GGML_Q3_K:
        case GGML_Q5_K:
        case GGML_IQ3_S:
        case GGML_IQ4_XS:
        case GGML_BF16:
            return true;
        default:
            return false;
    }
}

mk::PrepOut prep_mode_for(const Mat & m) {
    const Basis b = m.fmt->basis();
    if (b == Basis::Plain) {
        return mk::PrepOut::F16Plain;
    }
    if (b == Basis::Tq3Rot32 && (m.cols % 32) == 0) {
        return mk::PrepOut::F16Tq3Rot32;
    }
    return mk::PrepOut::Bf16;
}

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

struct MuseEngine final : Engine {
    MuseHparams hp;
    uint32_t context_ = 0;
    int rows_ = 512;
    int swa_ring_ = 0;
    cudaStream_t stream{};
    cublasHandle_t blas{};
    Tokenizer tok_;
    std::vector<Buf> pool_;
    Mat embd_, head_;
    Buf out_norm_;
    std::vector<LayerWeights> layer_;
    std::vector<Buf> kc_, vc_;
    Buf x_, norm_, qkvg_, q_, attn_, proj_, gate_up_, mlp_;
    Buf xh_, xf_, gemm_w_, gemm_c_, logits_, part_, dpos_, tokens_;
    Buf amax_, amax_v_, amax_i_;
    int * h_pos_ = nullptr;
    uint32_t * h_tokens_ = nullptr;
    uint32_t * h_amax_ = nullptr;
    bool host_stage_busy_ = false;
    bool decode_warmed_ = false;
    std::map<int, cudaGraphExec_t> graphs_;
    size_t gemm_w_elems_ = 0;
    std::string kernels_tag_;
    std::vector<uint32_t> cached_;
    struct Gen {
        uint32_t tok = 0, pos = 0, count = 0;
        std::vector<uint32_t> out;
        bool done = true;
        std::chrono::steady_clock::time_point t1;
        uint64_t prefill_us = 0, steps = 0;
    } gen_;
    SamplingParams sp_;
    bool ignore_eos_ = false;
    std::mt19937_64 rng_{0};

    MuseEngine(const std::string & path, const std::string & tokpath, uint32_t ctx) : context_(ctx) {
        if (!context_) {
            throw std::invalid_argument("muse: context must be positive");
        }
        int dev = 0;
        cudaDeviceProp prop{};
        ck(cudaGetDevice(&dev));
        ck(cudaGetDeviceProperties(&prop, dev));
        if (prop.major < 7) {
            throw std::runtime_error("muse: requires compute capability 7.0 or newer");
        }
        ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        try {
            cb(cublasCreate(&blas));
            cb(cublasSetStream(blas, stream));
            cb(cublasSetMathMode(blas, CUBLAS_TENSOR_OP_MATH));
            tok_.load(tokpath.empty() ? path : tokpath);
            const GgufFile f = gguf_open(path);
            hp = muse_parse_hparams(f);
            muse_validate_gguf(f);
            if (hp.arch_kind != MuseArchKind::Glimmer) {
                throw std::runtime_error("muse: Muse Spark latent-MoE GPU path is not wired yet (muse-glimmer supported)");
            }
            if (hp.n_embd_head_k != 128 && hp.n_embd_head_k != 256) {
                throw std::runtime_error("muse: attention kernels support head_dim 128 or 256, got " +
                                         std::to_string(hp.n_embd_head_k));
            }
            if (hp.n_embd_head_k == 256 && hp.swa_layer_count() > 0 && context_ > hp.n_swa) {
                throw std::runtime_error("muse: head_dim 256 sliding-window attention kernel not wired yet");
            }
            load(f);
            allocate();
        } catch (...) {
            cleanup_cuda();
            throw;
        }
    }

    ~MuseEngine() override {
        cleanup_cuda();
    }

    void cleanup_cuda() {
        for (auto & kv : graphs_) {
            if (kv.second) {
                cudaGraphExecDestroy(kv.second);
            }
        }
        graphs_.clear();
        if (h_pos_) {
            cudaFreeHost(h_pos_);
            h_pos_ = nullptr;
        }
        if (h_tokens_) {
            cudaFreeHost(h_tokens_);
            h_tokens_ = nullptr;
        }
        if (h_amax_) {
            cudaFreeHost(h_amax_);
            h_amax_ = nullptr;
        }
        if (blas) {
            cublasDestroy(blas);
            blas = nullptr;
        }
        if (stream) {
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
    }

    const void * put_raw(const void * h, size_t bytes) {
        Buf b(bytes);
        if (bytes) {
            ck(cudaMemcpyAsync(b.p, h, bytes, cudaMemcpyHostToDevice, stream));
            ck(cudaStreamSynchronize(stream));
        }
        const void * ptr = b.p;
        pool_.push_back(std::move(b));
        return ptr;
    }

    Upload uploader() {
        return [this](const void * h, size_t bytes) -> const void * {
            return put_raw(h, bytes);
        };
    }

    Buf upload_norm(const GgufFile & f, const std::string & name) {
        const auto & t = f.tensors.at(name);
        const std::vector<char> raw = f.read(t);
        uint64_t n = 1;
        for (uint64_t d : t.ne) {
            n *= d;
        }
        if (t.type == GGML_F32) {
            Buf b(n * sizeof(float));
            ck(cudaMemcpyAsync(b.p, raw.data(), b.n, cudaMemcpyHostToDevice, stream));
            ck(cudaStreamSynchronize(stream));
            return b;
        }
        std::vector<float> fl(n);
        dequantize_host(t.type, raw.data(), fl.data(), int64_t(n));
        Buf b(n * sizeof(float));
        ck(cudaMemcpyAsync(b.p, fl.data(), b.n, cudaMemcpyHostToDevice, stream));
        ck(cudaStreamSynchronize(stream));
        return b;
    }

    Mat load_matrix_raw(uint32_t type, const std::vector<char> & raw, int rows, int cols, const std::string & name) {
        const WeightFormat * wf = (type == GGML_Q8_0 && (cols % 64) == 0 && tqllm::has_mma_m16n8())
            ? expert_weight_format(type)
            : weight_format(type);
        if (!wf) {
            wf = weight_format(type);
        }
        if (!wf) {
            throw std::runtime_error("muse: unsupported weight format ggml type " + std::to_string(type) +
                                     " for " + name);
        }
        Mat m = wf->load(raw, rows, cols, uploader(), stream);
        if (!m.fmt || !m.p) {
            throw std::runtime_error("muse: weight format " + std::string(wf->name()) + " returned null Mat for " + name);
        }
        return m;
    }

    Mat load_matrix(const GgufFile & f, const std::string & name, int rows, int cols) {
        const auto & t = f.tensors.at(name);
        const std::vector<char> raw = f.read(t);
        return load_matrix_raw(t.type, raw, rows, cols, name);
    }

    Mat load_embed(const GgufFile & f) {
        const auto & t = f.tensors.at("token_embd.weight");
        const int rows = int(hp.vocab_size);
        const int cols = int(hp.n_embd);
        const std::vector<char> raw = f.read(t);
        if (has_native_embed_gather(t.type)) {
            return {put_raw(raw.data(), raw.size()), t.type, rows, cols, nullptr, nullptr};
        }
        const int64_t n = int64_t(rows) * int64_t(cols);
        const size_t elems = size_t(n);
        std::vector<float> fl(elems);
        dequantize_host(t.type, raw.data(), fl.data(), n);
        std::vector<uint16_t> b(elems);
        for (size_t i = 0; i < elems; ++i) {
            b[i] = f32_to_bf16_host(fl[i]);
        }
        return {put_raw(b.data(), b.size() * 2u), GGML_BF16, rows, cols, nullptr, nullptr};
    }

    void load(const GgufFile & f) {
        const bool fused_qkv = muse_uses_fused_qkv(f, hp);
        const int H = int(hp.n_embd);
        const int HD = int(hp.n_embd_head_k);
        const int QD = int(hp.q_dim());
        const int KD = int(hp.kv_dim());
        const int FF = int(hp.n_ff);

        embd_ = load_embed(f);
        head_ = load_matrix(f, "output.weight", int(hp.vocab_size), H);
        tile_dense(head_, stream);
        ck(cudaStreamSynchronize(stream));
        out_norm_ = upload_norm(f, "output_norm.weight");
        layer_.resize(hp.n_layer);

        for (uint32_t l = 0; l < hp.n_layer; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            auto & L = layer_[l];

            const auto & tg = f.tensors.at(p + "attn_gate.weight");
            if (fused_qkv) {
                const std::string qkv_name = p + "attn_qkv.weight";
                const auto & t = f.tensors.at(qkv_name);
                uint64_t blk_elems = 0;
                uint64_t blk_bytes = 0;
                if (!gguf_block_layout(t.type, blk_elems, blk_bytes) || (uint64_t(H) % blk_elems) != 0) {
                    throw std::runtime_error("muse: cannot slice fused QKV for ggml type " + std::to_string(t.type));
                }
                const size_t row_bytes = size_t((uint64_t(H) / blk_elems) * blk_bytes);
                const size_t q_bytes = size_t(QD) * row_bytes;
                const size_t k_bytes = size_t(KD) * row_bytes;
                const std::vector<char> raw = f.read(t);
                if (raw.size() != q_bytes + 2u * k_bytes) {
                    throw std::runtime_error("muse: fused QKV byte count mismatch in " + qkv_name);
                }
                if (HD == 128 && tg.type == t.type) {
                    const std::vector<char> rg = f.read(tg);
                    if (rg.size() == q_bytes) {
                        std::vector<char> rqkvg;
                        rqkvg.reserve(raw.size() + rg.size());
                        rqkvg.insert(rqkvg.end(), raw.begin(), raw.end());
                        rqkvg.insert(rqkvg.end(), rg.begin(), rg.end());
                        L.qkvg = load_matrix_raw(t.type, rqkvg, 2 * QD + 2 * KD, H, p + "attn_qkvg");
                        L.has_qkvg = true;
                    }
                }
                if (!L.has_qkvg) {
                    std::vector<char> rq(raw.begin(), raw.begin() + ptrdiff_t(q_bytes));
                    std::vector<char> rk(raw.begin(), raw.begin() + ptrdiff_t(q_bytes + k_bytes));
                    rk.erase(rk.begin(), rk.begin() + ptrdiff_t(q_bytes));
                    std::vector<char> rv(raw.begin() + ptrdiff_t(q_bytes + k_bytes), raw.end());
                    L.q = load_matrix_raw(t.type, rq, QD, H, qkv_name + "[q]");
                    L.k = load_matrix_raw(t.type, rk, KD, H, qkv_name + "[k]");
                    L.v = load_matrix_raw(t.type, rv, KD, H, qkv_name + "[v]");
                    L.attn_gate = load_matrix(f, p + "attn_gate.weight", QD, H);
                }
            } else {
                const auto & tq = f.tensors.at(p + "attn_q.weight");
                const auto & tk = f.tensors.at(p + "attn_k.weight");
                const auto & tv = f.tensors.at(p + "attn_v.weight");
                uint64_t blk_elems = 0;
                uint64_t blk_bytes = 0;
                if (HD == 128 && tq.type == tk.type && tq.type == tv.type && tq.type == tg.type &&
                    gguf_block_layout(tq.type, blk_elems, blk_bytes) && (uint64_t(H) % blk_elems) == 0) {
                    const size_t row_bytes = size_t((uint64_t(H) / blk_elems) * blk_bytes);
                    const std::vector<char> rq = f.read(tq);
                    const std::vector<char> rk = f.read(tk);
                    const std::vector<char> rv = f.read(tv);
                    const std::vector<char> rg = f.read(tg);
                    if (rq.size() == size_t(QD) * row_bytes && rk.size() == size_t(KD) * row_bytes &&
                        rv.size() == size_t(KD) * row_bytes && rg.size() == size_t(QD) * row_bytes) {
                        std::vector<char> rqkvg;
                        rqkvg.reserve(rq.size() + rk.size() + rv.size() + rg.size());
                        rqkvg.insert(rqkvg.end(), rq.begin(), rq.end());
                        rqkvg.insert(rqkvg.end(), rk.begin(), rk.end());
                        rqkvg.insert(rqkvg.end(), rv.begin(), rv.end());
                        rqkvg.insert(rqkvg.end(), rg.begin(), rg.end());
                        L.qkvg = load_matrix_raw(tq.type, rqkvg, 2 * QD + 2 * KD, H, p + "attn_qkvg");
                        L.has_qkvg = true;
                    }
                }
                if (!L.has_qkvg) {
                    L.q = load_matrix(f, p + "attn_q.weight", QD, H);
                    L.k = load_matrix(f, p + "attn_k.weight", KD, H);
                    L.v = load_matrix(f, p + "attn_v.weight", KD, H);
                    L.attn_gate = load_matrix(f, p + "attn_gate.weight", QD, H);
                }
            }

            L.o = load_matrix(f, p + "attn_output.weight", H, QD);

            const auto & tfg = f.tensors.at(p + "ffn_gate.weight");
            const auto & tfu = f.tensors.at(p + "ffn_up.weight");
            uint64_t ffn_blk_elems = 0;
            uint64_t ffn_blk_bytes = 0;
            if (tfg.type == tfu.type && gguf_block_layout(tfg.type, ffn_blk_elems, ffn_blk_bytes) &&
                (uint64_t(H) % ffn_blk_elems) == 0) {
                const size_t row_bytes = size_t((uint64_t(H) / ffn_blk_elems) * ffn_blk_bytes);
                const std::vector<char> rg = f.read(tfg);
                const std::vector<char> ru = f.read(tfu);
                if (rg.size() == size_t(FF) * row_bytes && ru.size() == size_t(FF) * row_bytes) {
                    std::vector<char> rgu;
                    rgu.reserve(rg.size() + ru.size());
                    rgu.insert(rgu.end(), rg.begin(), rg.end());
                    rgu.insert(rgu.end(), ru.begin(), ru.end());
                    L.gate_up = load_matrix_raw(tfg.type, rgu, 2 * FF, H, p + "ffn_gate_up");
                    L.has_gate_up = true;
                }
            }
            if (!L.has_gate_up) {
                L.ffn_gate = load_matrix(f, p + "ffn_gate.weight", FF, H);
                L.ffn_up = load_matrix(f, p + "ffn_up.weight", FF, H);
            }

            L.ffn_down = load_matrix(f, p + "ffn_down.weight", H, FF);
            L.attn_norm = upload_norm(f, p + "attn_norm.weight");
            L.attn_post_norm = upload_norm(f, f.tensors.count(p + "post_attention_norm.weight") ? (p + "post_attention_norm.weight") : (p + "attn_post_norm.weight"));
            L.q_norm = upload_norm(f, p + "attn_q_norm.weight");
            L.k_norm = upload_norm(f, p + "attn_k_norm.weight");
            L.ffn_norm = upload_norm(f, p + "ffn_norm.weight");
            L.ffn_post_norm = upload_norm(f, f.tensors.count(p + "post_ffw_norm.weight") ? (p + "post_ffw_norm.weight") : (p + "ffn_post_norm.weight"));
        }

        const char * body_fmt = "none";
        if (!layer_.empty()) {
            const Mat & m0 = layer_[0].has_gate_up ? layer_[0].gate_up : layer_[0].ffn_gate;
            body_fmt = m0.fmt ? m0.fmt->name() : "none";
        }
        const char * head_fmt = head_.fmt ? head_.fmt->name() : "none";
        kernels_tag_ = std::string("muse-glimmer/") + body_fmt + "/head:" + head_fmt +
                       "/embd:" + ggml_embed_type_name(embd_.type);
    }

    void allocate() {
        const size_t H = hp.n_embd;
        const size_t QD = hp.q_dim();
        const size_t KD = hp.kv_dim();
        const size_t FF = hp.n_ff;
        const size_t qkvg_rows = 2u * QD + 2u * KD;
        const size_t gu_rows = 2u * FF;

        size_t free_b = 0;
        size_t total_b = 0;
        ck(cudaMemGetInfo(&free_b, &total_b));
        const size_t kv_est_bytes = size_t(hp.n_layer) * size_t(context_) * KD * 4u;

        int target_rows = 128;
        if (free_b > kv_est_bytes + (3ULL << 30)) {
            target_rows = 1024;
        } else if (free_b > kv_est_bytes + (1536ULL << 20)) {
            target_rows = 512;
        } else if (free_b > kv_est_bytes + (768ULL << 20)) {
            target_rows = 256;
        }
        rows_ = std::max(1, std::min<int>(target_rows, int(context_)));

        const size_t R = size_t(rows_);
        const size_t max_in = std::max({H, QD, FF});
        const size_t max_out = std::max({H, qkvg_rows, gu_rows});

        x_ = Buf(R * H * 2u);
        norm_ = Buf(R * H * 2u);
        qkvg_ = Buf(R * qkvg_rows * 2u);
        q_ = Buf(R * QD * 2u);
        attn_ = Buf(R * QD * 2u);
        proj_ = Buf(R * H * 2u);
        gate_up_ = Buf(R * gu_rows * 2u);
        mlp_ = Buf(R * FF * 2u);
        xh_ = Buf(R * max_in * sizeof(__half));
        if (head_.type == GGML_TQ3_4S) {
            xf_ = Buf(H * sizeof(float));
        }
        logits_ = Buf(size_t(hp.vocab_size) * sizeof(float));
        dpos_ = Buf(sizeof(int));
        tokens_ = Buf(R * sizeof(uint32_t));
        amax_ = Buf(sizeof(uint32_t));
        amax_v_ = Buf(size_t(mk::kArgmaxBlocks) * sizeof(float));
        amax_i_ = Buf(size_t(mk::kArgmaxBlocks) * sizeof(uint32_t));

        ck(cudaMallocHost(reinterpret_cast<void **>(&h_pos_), sizeof(int)));
        ck(cudaMallocHost(reinterpret_cast<void **>(&h_tokens_), R * sizeof(uint32_t)));
        ck(cudaMallocHost(reinterpret_cast<void **>(&h_amax_), sizeof(uint32_t)));

        const bool allow_full_dequant = (free_b > kv_est_bytes + (3ULL << 30));
        size_t need_gemm_elems = 0;
        auto consider_mat = [&](const Mat & m) {
            if (!m.fmt || !m.p) {
                return;
            }
            const int fused_cap = std::max(128, m.fmt->fused_gemm_cols());
            if (m.fmt->has_gemm() && rows_ <= fused_cap) {
                return;
            }
            if (rows_ <= m.fmt->max_matvec_cols()) {
                return;
            }
            const size_t full = size_t(m.rows) * size_t(m.cols);
            const bool sliceable = m.fmt->row_bytes(m.cols) > 0;
            const size_t cap = (allow_full_dequant || !sliceable)
                ? full
                : std::min<size_t>(full, size_t(8192) * size_t(m.cols));
            need_gemm_elems = std::max(need_gemm_elems, cap);
        };
        for (const auto & L : layer_) {
            if (L.has_qkvg) {
                consider_mat(L.qkvg);
            } else {
                consider_mat(L.q);
                consider_mat(L.k);
                consider_mat(L.v);
                consider_mat(L.attn_gate);
            }
            consider_mat(L.o);
            if (L.has_gate_up) {
                consider_mat(L.gate_up);
            } else {
                consider_mat(L.ffn_gate);
                consider_mat(L.ffn_up);
            }
            consider_mat(L.ffn_down);
        }
        if (need_gemm_elems > 0) {
            gemm_w_elems_ = need_gemm_elems;
            gemm_w_ = Buf(gemm_w_elems_ * sizeof(__half));
            gemm_c_ = Buf(R * max_out * sizeof(__half));
        }

        if (hp.n_embd_head_k == 128) {
            const size_t p_floats = size_t(hp.n_head) * size_t(mk::kAttnDecodeMaxSplits) * size_t(mk::kAttnDecodeSplitStride);
            part_ = Buf(p_floats * sizeof(float));
        } else {
            const int p_floats = tqllm_cuda::attention_gen256_partial_floats(int(hp.n_head), int(context_), rows_);
            part_ = Buf(size_t(p_floats) * sizeof(float));
        }

        const uint32_t ring_pos = muse_swa_ring_size(hp.n_swa, context_, uint32_t(rows_));
        swa_ring_ = (hp.n_embd_head_k == 128 && hp.n_swa > 0 && ring_pos < context_) ? int(ring_pos) : 0;

        kc_.reserve(hp.n_layer);
        vc_.reserve(hp.n_layer);
        for (uint32_t l = 0; l < hp.n_layer; ++l) {
            const size_t pos_cap = (hp.is_swa(l) && swa_ring_ > 0) ? size_t(swa_ring_) : size_t(context_);
            const size_t per = pos_cap * KD * 2u;
            kc_.emplace_back(per);
            vc_.emplace_back(per);
        }

        if (gemm_w_.p && gemm_c_.p && gemm_w_elems_ >= 256u) {
            const float one = 1.0f;
            const float zero = 0.0f;
            cb(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 16, &one,
                            gemm_w_.p, CUDA_R_16F, 16, xh_.p, CUDA_R_16F, 16, &zero,
                            gemm_c_.p, CUDA_R_16F, 16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            ck(cudaStreamSynchronize(stream));
        }
    }

    mk::PrepOut layer_attn_prep_mode(uint32_t l) const {
        const auto & L = layer_[l];
        if (L.has_qkvg) {
            return prep_mode_for(L.qkvg);
        }
        const Basis b = L.q.fmt->basis();
        if (L.k.fmt->basis() == b && L.v.fmt->basis() == b && L.attn_gate.fmt->basis() == b) {
            return prep_mode_for(L.q);
        }
        return mk::PrepOut::Bf16;
    }

    mk::PrepOut layer_ffn_prep_mode(uint32_t l) const {
        const auto & L = layer_[l];
        if (L.has_gate_up) {
            return prep_mode_for(L.gate_up);
        }
        if (L.ffn_gate.fmt->basis() == L.ffn_up.fmt->basis()) {
            return prep_mode_for(L.ffn_gate);
        }
        return mk::PrepOut::Bf16;
    }

    mk::PrepOut head_prep_mode() const {
        if (head_.type == GGML_TQ3_4S) {
            return mk::PrepOut::Bf16;
        }
        return prep_mode_for(head_);
    }

    void embed_gather(const uint32_t * dtok, int n, bf16 * out) {
        const int H = int(hp.n_embd);
        switch (embd_.type) {
            case GGML_TQ3_4S: tqllm_cuda::embed_multi_tq3(embd_.p, dtok, n, out, H, stream); break;
            case GGML_Q6_K: tqllm_cuda::embed_multi_q6k(embd_.p, dtok, n, out, H, stream); break;
            case GGML_Q8_0: tqllm_cuda::embed_multi_q8_0(embd_.p, dtok, n, out, H, stream); break;
            case GGML_Q4_K: tqllm_cuda::embed_multi_q4k(embd_.p, dtok, n, out, H, stream); break;
            case GGML_Q3_K: tqllm_cuda::embed_multi_q3k(embd_.p, dtok, n, out, H, stream); break;
            case GGML_Q5_K: tqllm_cuda::embed_multi_q5k(embd_.p, dtok, n, out, H, stream); break;
            case GGML_IQ3_S: tqllm_cuda::embed_multi_iq3s(embd_.p, dtok, n, out, H, stream); break;
            case GGML_IQ4_XS: tqllm_cuda::embed_multi_iq4xs(embd_.p, dtok, n, out, H, stream); break;
            case GGML_BF16: tqllm_cuda::embed_multi_bf16(embd_.p, dtok, n, out, H, stream); break;
            default:
                throw std::runtime_error("muse: unsupported embedding table type " + std::to_string(embd_.type));
        }
    }

    void prep_input(Basis b, const bf16 * x, int cols, int n) {
        __half * xh = xh_.as<__half>();
        switch (b) {
            case Basis::Plain:
                mk::bf16_to_f16(x, xh, size_t(n) * size_t(cols), stream);
                break;
            case Basis::Tq3Rot32:
                tqllm_cuda::tq3_rotate_h(x, xh, cols, n, stream);
                break;
            case Basis::Tq4Rot128:
                tqllm_cuda::tq4_rotate_h(x, xh, cols, n, stream);
                break;
        }
    }

    void gemm_dequant_cublas(const Mat & m, const __half * xh, bf16 * output, int n) {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        __half * w_buf = gemm_w_.as<__half>();
        __half * c_buf = gemm_c_.as<__half>();
        const size_t full = size_t(m.rows) * size_t(m.cols);
        if (full <= gemm_w_elems_) {
            m.fmt->dequant_h(m, w_buf, stream);
            cb(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, m.rows, n, m.cols, &alpha, w_buf, CUDA_R_16F, m.cols,
                            xh, CUDA_R_16F, m.cols, &beta, c_buf, CUDA_R_16F, m.rows,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            mk::f16_to_bf16(c_buf, output, size_t(n) * size_t(m.rows), stream);
            return;
        }
        const size_t rb = m.fmt->row_bytes(m.cols);
        const size_t arb = m.fmt->aux_row_bytes(m.cols);
        const int step = int(gemm_w_elems_ / size_t(m.cols));
        if (rb == 0 || step < 1) {
            const int mc = m.fmt->max_batch_cols();
            for (int c0 = 0; c0 < n; c0 += mc) {
                m.fmt->matvec(m, xh + size_t(c0) * size_t(m.cols), output + size_t(c0) * size_t(m.rows),
                              std::min(mc, n - c0), stream);
            }
            return;
        }
        for (int r0 = 0; r0 < m.rows; r0 += step) {
            const int nr = std::min(step, m.rows - r0);
            Mat sub = m;
            sub.rows = nr;
            sub.p = static_cast<const uint8_t *>(m.p) + size_t(r0) * rb;
            if (m.aux && arb > 0) {
                sub.aux = static_cast<const uint8_t *>(m.aux) + size_t(r0) * arb;
            }
            m.fmt->dequant_h(sub, w_buf, stream);
            cb(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, nr, n, m.cols, &alpha, w_buf, CUDA_R_16F, m.cols,
                            xh, CUDA_R_16F, m.cols, &beta, c_buf + r0, CUDA_R_16F, m.rows,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        mk::f16_to_bf16(c_buf, output, size_t(n) * size_t(m.rows), stream);
    }

    void linear_prepared(const Mat & m, const bf16 * fallback_in, bf16 * output, int n, mk::PrepOut prepared_mode) {
        if (prepared_mode == mk::PrepOut::Bf16) {
            prep_input(m.fmt->basis(), fallback_in, m.cols, n);
        }
        const __half * xh = xh_.as<__half>();
        if (n <= m.fmt->max_matvec_cols()) {
            m.fmt->matvec(m, xh, output, n, stream);
            return;
        }
        const int fused_cap = std::max(128, m.fmt->fused_gemm_cols());
        if ((n <= fused_cap || !gemm_w_.p) && m.fmt->has_gemm() && m.fmt->gemm(m, xh, output, n, stream)) {
            return;
        }
        if (n <= m.fmt->max_batch_cols() || !gemm_w_.p) {
            const int mc = m.fmt->max_batch_cols();
            for (int c0 = 0; c0 < n; c0 += mc) {
                m.fmt->matvec(m, xh + size_t(c0) * size_t(m.cols), output + size_t(c0) * size_t(m.rows),
                              std::min(mc, n - c0), stream);
            }
            return;
        }
        gemm_dequant_cublas(m, xh, output, n);
    }

    void linear(const Mat & m, const bf16 * input, bf16 * output, int n,
                const bf16 * & xh_src, Basis & xh_basis) {
        const Basis b = m.fmt->basis();
        mk::PrepOut mode = mk::PrepOut::F16Plain;
        if (xh_src != input || xh_basis != b) {
            prep_input(b, input, m.cols, n);
            xh_src = input;
            xh_basis = b;
        }
        linear_prepared(m, input, output, n, mode);
    }

    void linear_head_prepared(const bf16 * last_bf16, mk::PrepOut mode) {
        const int H = int(hp.n_embd);
        if (head_.type == GGML_TQ3_4S) {
            tqllm_cuda::tq3_rotate(last_bf16, xf_.as<float>(), H, 1, stream);
            tqllm_cuda::tq3_matvec_f32_repacked(head_.p, xf_.as<float>(), logits_.as<float>(),
                                                head_.rows, head_.cols, 1, stream);
            return;
        }
        if (mode == mk::PrepOut::Bf16) {
            prep_input(head_.fmt->basis(), last_bf16, H, 1);
        }
        head_.fmt->matvec_f32(head_, xh_.as<__half>(), logits_.as<float>(), 1, stream);
    }

    void forward_body(int n, int seq_hint, bool head) {
        const int H = int(hp.n_embd);
        const int HD = int(hp.n_embd_head_k);
        const int NH = int(hp.n_head);
        const int NKV = int(hp.n_head_kv);
        const int FF = int(hp.n_ff);
        const int QD = NH * HD;
        const int KD = NKV * HD;
        const size_t qkvg_stride = size_t(2 * QD + 2 * KD);
        const int rot_dim = int(hp.n_rot);
        const float scale = hp.attn_scale();
        const float norm_offset = hp.centered_norms_folded ? 0.0f : 1.0f;

        bf16 * x = x_.as<bf16>();
        bf16 * nr = norm_.as<bf16>();
        bf16 * qkvg = qkvg_.as<bf16>();
        bf16 * q = q_.as<bf16>();
        bf16 * at = attn_.as<bf16>();
        bf16 * pr = proj_.as<bf16>();
        bf16 * gu = gate_up_.as<bf16>();
        bf16 * mlp = mlp_.as<bf16>();
        const int * dp = dpos_.as<int>();

        embed_gather(tokens_.as<uint32_t>(), n, x);

        if (hp.n_layer == 0) {
            mk::rms_scaleless(x, x, n, H, hp.f_norm_rms_eps, stream);
            if (!head) {
                return;
            }
            const mk::PrepOut h_mode = head_prep_mode();
            void * h_out = (h_mode == mk::PrepOut::Bf16) ? static_cast<void *>(nr) : xh_.p;
            mk::rms_centered_prep(x + size_t(n - 1) * size_t(H), out_norm_.as<float>(), h_out,
                                  1, H, hp.f_norm_rms_eps, 0.0f, h_mode, stream);
            linear_head_prepared(nr, h_mode);
            mk::logit_scale_softcap_argmax(logits_.as<float>(), hp.vocab_size, hp.f_logit_scale,
                                           hp.f_final_logit_softcapping, amax_v_.as<float>(),
                                           amax_i_.as<uint32_t>(), amax_.as<uint32_t>(), stream);
            return;
        }

        mk::PrepOut attn_mode = layer_attn_prep_mode(0);
        void * pre0_out = (attn_mode == mk::PrepOut::Bf16) ? static_cast<void *>(nr) : xh_.p;
        mk::rms_scaleless_and_prenorm(x, layer_[0].attn_norm.as<float>(), pre0_out,
                                      n, H, hp.f_norm_rms_eps, norm_offset, attn_mode, stream);

        const mk::PrepOut final_head_mode = head_prep_mode();

        for (uint32_t l = 0; l < hp.n_layer; ++l) {
            const auto & L = layer_[l];
            const bool is_swa = hp.is_swa(l);
            const int ring = is_swa ? swa_ring_ : 0;
            const int window = is_swa ? int(hp.n_swa) : 0;
            const float theta = is_swa ? hp.layer_rope_base(l) : 0.0f;
            bf16 * kc = kc_[l].as<bf16>();
            bf16 * vc = vc_[l].as<bf16>();

            const bf16 * gate_ptr = nullptr;
            size_t gate_stride = size_t(QD);

            if (L.has_qkvg) {
                linear_prepared(L.qkvg, nr, qkvg, n, attn_mode);
                mk::prep_qkv(qkvg, qkvg_stride,
                             qkvg + QD, qkvg_stride,
                             qkvg + QD + KD, qkvg_stride,
                             L.q_norm.as<float>(), L.k_norm.as<float>(),
                             q, kc, vc, n, NH, NKV, HD, rot_dim, hp.f_norm_rms_eps,
                             dp, is_swa, theta, hp.interleaved_rope, ring, stream);
                gate_ptr = qkvg + QD + 2 * KD;
                gate_stride = qkvg_stride;
            } else {
                bf16 * q_raw = qkvg;
                bf16 * k_raw = qkvg + size_t(n) * size_t(QD);
                bf16 * v_raw = k_raw + size_t(n) * size_t(KD);
                bf16 * ag_raw = v_raw + size_t(n) * size_t(KD);
                if (attn_mode != mk::PrepOut::Bf16) {
                    linear_prepared(L.q, nr, q_raw, n, attn_mode);
                    linear_prepared(L.k, nr, k_raw, n, attn_mode);
                    linear_prepared(L.v, nr, v_raw, n, attn_mode);
                    linear_prepared(L.attn_gate, nr, ag_raw, n, attn_mode);
                } else {
                    const bf16 * xh_src = nullptr;
                    Basis xh_basis = Basis::Plain;
                    linear(L.q, nr, q_raw, n, xh_src, xh_basis);
                    linear(L.k, nr, k_raw, n, xh_src, xh_basis);
                    linear(L.v, nr, v_raw, n, xh_src, xh_basis);
                    linear(L.attn_gate, nr, ag_raw, n, xh_src, xh_basis);
                }
                mk::prep_qkv(q_raw, size_t(QD),
                             k_raw, size_t(KD),
                             v_raw, size_t(KD),
                             L.q_norm.as<float>(), L.k_norm.as<float>(),
                             q, kc, vc, n, NH, NKV, HD, rot_dim, hp.f_norm_rms_eps,
                             dp, is_swa, theta, hp.interleaved_rope, ring, stream);
                gate_ptr = ag_raw;
                gate_stride = size_t(QD);
            }

            if (HD == 128) {
                const mk::PrepOut o_mode = prep_mode_for(L.o);
                void * o_in = (o_mode == mk::PrepOut::Bf16) ? static_cast<void *>(at) : xh_.p;
                mk::attention_hd128_gated(q, kc, vc, gate_ptr, gate_stride, o_in, part_.as<float>(),
                                          dp, n, seq_hint, NH, NKV, scale, window, ring, o_mode, stream);
                linear_prepared(L.o, at, pr, n, o_mode);
            } else {
                tqllm_cuda::attention_gen256(q, kc, vc, at, part_.as<float>(), dp, n, seq_hint,
                                             NH, NKV, scale, true, stream);
                mk::attn_sigmoid_gate(at, gate_ptr, at, size_t(n) * size_t(QD), stream);
                linear_prepared(L.o, at, pr, n, mk::PrepOut::Bf16);
            }

            const mk::PrepOut ffn_mode = layer_ffn_prep_mode(l);
            void * ffn_in = (ffn_mode == mk::PrepOut::Bf16) ? static_cast<void *>(nr) : xh_.p;
            mk::post_resid_prenorm_prep(pr, L.attn_post_norm.as<float>(), hp.f_post_norm_eps, norm_offset,
                                        x, L.ffn_norm.as<float>(), hp.f_norm_rms_eps, norm_offset,
                                        ffn_in, n, H, ffn_mode, stream);

            const mk::PrepOut down_mode = prep_mode_for(L.ffn_down);
            void * down_in = (down_mode == mk::PrepOut::Bf16) ? static_cast<void *>(mlp) : xh_.p;

            if (L.has_gate_up) {
                linear_prepared(L.gate_up, nr, gu, n, ffn_mode);
                mk::swiglu_prep(gu, gu + FF, size_t(2 * FF), down_in, n, FF, down_mode, stream);
            } else {
                bf16 * g_raw = gu;
                bf16 * u_raw = gu + size_t(n) * size_t(FF);
                if (ffn_mode != mk::PrepOut::Bf16) {
                    linear_prepared(L.ffn_gate, nr, g_raw, n, ffn_mode);
                    linear_prepared(L.ffn_up, nr, u_raw, n, ffn_mode);
                } else {
                    const bf16 * xh_src = nullptr;
                    Basis xh_basis = Basis::Plain;
                    linear(L.ffn_gate, nr, g_raw, n, xh_src, xh_basis);
                    linear(L.ffn_up, nr, u_raw, n, xh_src, xh_basis);
                }
                mk::swiglu_prep(g_raw, u_raw, size_t(FF), down_in, n, FF, down_mode, stream);
            }

            linear_prepared(L.ffn_down, mlp, pr, n, down_mode);

            if (l + 1u < hp.n_layer) {
                attn_mode = layer_attn_prep_mode(l + 1u);
                void * next_in = (attn_mode == mk::PrepOut::Bf16) ? static_cast<void *>(nr) : xh_.p;
                mk::post_resid_prenorm_prep(pr, L.ffn_post_norm.as<float>(), hp.f_post_norm_eps, norm_offset,
                                            x, layer_[l + 1u].attn_norm.as<float>(), hp.f_norm_rms_eps, norm_offset,
                                            next_in, n, H, attn_mode, stream);
            } else if (n == 1 && head) {
                void * head_in = (final_head_mode == mk::PrepOut::Bf16) ? static_cast<void *>(nr) : xh_.p;
                mk::post_resid_prenorm_prep(pr, L.ffn_post_norm.as<float>(), hp.f_post_norm_eps, norm_offset,
                                            x, out_norm_.as<float>(), hp.f_norm_rms_eps, 0.0f,
                                            head_in, 1, H, final_head_mode, stream);
            } else {
                mk::post_resid_prenorm_prep(pr, L.ffn_post_norm.as<float>(), hp.f_post_norm_eps, norm_offset,
                                            x, nullptr, 0.0f, 0.0f, nullptr, n, H, mk::PrepOut::Bf16, stream);
            }
        }

        if (!head) {
            return;
        }
        if (n > 1) {
            void * head_in = (final_head_mode == mk::PrepOut::Bf16) ? static_cast<void *>(nr) : xh_.p;
            mk::rms_centered_prep(x + size_t(n - 1) * size_t(H), out_norm_.as<float>(), head_in,
                                  1, H, hp.f_norm_rms_eps, 0.0f, final_head_mode, stream);
        }
        linear_head_prepared(nr, final_head_mode);
        mk::logit_scale_softcap_argmax(logits_.as<float>(), hp.vocab_size, hp.f_logit_scale,
                                       hp.f_final_logit_softcapping, amax_v_.as<float>(),
                                       amax_i_.as<uint32_t>(), amax_.as<uint32_t>(), stream);
    }

    void forward(const uint32_t * ids, int n, uint32_t pos, bool head) {
        if (n < 1 || n > rows_ || uint64_t(pos) + uint64_t(n) > context_) {
            throw std::runtime_error("muse: token block outside the context");
        }
        for (int i = 0; i < n; ++i) {
            if (ids[i] >= hp.vocab_size) {
                throw std::runtime_error("muse: token id outside the vocabulary");
            }
        }

        if (host_stage_busy_) {
            ck(cudaStreamSynchronize(stream));
            host_stage_busy_ = false;
        }

        *h_pos_ = int(pos);
        std::memcpy(h_tokens_, ids, size_t(n) * sizeof(uint32_t));
        ck(cudaMemcpyAsync(dpos_.p, h_pos_, sizeof(int), cudaMemcpyHostToDevice, stream));
        ck(cudaMemcpyAsync(tokens_.p, h_tokens_, size_t(n) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        host_stage_busy_ = true;

        const int seq_max = int(pos) + n;
        if (n == 1 && head) {
            if (!decode_warmed_) {
                forward_body(1, seq_max, true);
                decode_warmed_ = true;
                return;
            }
            const int bucket = std::min<int>(
                int(context_),
                ((seq_max + kGraphBucketStep - 1) / kGraphBucketStep) * kGraphBucketStep);
            auto it = graphs_.find(bucket);
            if (it == graphs_.end()) {
                size_t free_b = 0;
                size_t total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > (256ULL << 20)) {
                    cudaGraph_t g = nullptr;
                    cudaGraphExec_t ge = nullptr;
                    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        forward_body(1, bucket, true);
                        if (cudaStreamEndCapture(stream, &g) == cudaSuccess && g) {
                            if (cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0) == cudaSuccess && ge) {
                                it = graphs_.emplace(bucket, ge).first;
                            }
                            cudaGraphDestroy(g);
                        } else {
                            cudaGetLastError();
                        }
                    } else {
                        cudaGetLastError();
                    }
                }
            }
            if (it != graphs_.end()) {
                ck(cudaGraphLaunch(it->second, stream));
                return;
            }
        }

        forward_body(n, seq_max, head);
    }

    void run(const uint32_t * ids, int n, uint32_t pos, bool head) {
        for (int i = 0; i < n; i += rows_) {
            const int m = std::min(rows_, n - i);
            forward(ids + i, m, pos + uint32_t(i), head && (i + m == n));
        }
    }

    uint32_t read_greedy_amax() {
        ck(cudaMemcpyAsync(h_amax_, amax_.p, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        ck(cudaStreamSynchronize(stream));
        host_stage_busy_ = false;
        return *h_amax_;
    }

    uint32_t pick(const std::vector<uint32_t> & recent) {
        if (sp_.temperature <= 0.0f && !sp_.penalized()) {
            return read_greedy_amax();
        }
        std::vector<float> h(hp.vocab_size);
        ck(cudaMemcpyAsync(h.data(), logits_.p, h.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        ck(cudaStreamSynchronize(stream));
        host_stage_busy_ = false;
        if (sp_.temperature <= 0.0f) {
            for (const auto & [id, cnt] : penalty_counts(sp_, recent)) {
                if (id < h.size()) {
                    h[id] = penalized_logit(h[id], cnt, sp_);
                }
            }
            return uint32_t(std::max_element(h.begin(), h.end()) - h.begin());
        }
        std::vector<uint32_t> idx(h.size());
        for (size_t i = 0; i < idx.size(); ++i) {
            idx[i] = uint32_t(i);
        }
        const size_t k = std::min<size_t>(16u, idx.size());
        std::partial_sort(idx.begin(), idx.begin() + ptrdiff_t(k), idx.end(),
                          [&](uint32_t a, uint32_t b) { return h[a] > h[b] || (h[a] == h[b] && a < b); });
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
        if (cached_.size() > pos) {
            cached_.resize(pos);
        }
        if (cached_.size() == pos) {
            cached_.push_back(id);
        }
        if (!sample) {
            return 0;
        }
        return read_greedy_amax();
    }

    const float * logits() const override { return logits_.as<float>(); }
    std::string kernels() const override { return kernels_tag_; }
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

    uint32_t prefix_reuse(int, const std::vector<uint32_t> & p) const override {
        if (swa_ring_ > 0) {
            return 0;
        }
        size_t i = 0;
        while (i < cached_.size() && i + 1 < p.size() && cached_[i] == p[i]) {
            ++i;
        }
        return uint32_t(i);
    }

    void spec_begin(const std::vector<uint32_t> & prompt, uint32_t count, int) override {
        if (prompt.empty()) {
            throw std::runtime_error("muse: empty prompt");
        }
        if (prompt.size() + 1 >= context_) {
            throw std::runtime_error("muse: prompt fills the context");
        }
        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t keep = prefix_reuse(0, prompt);
        cached_.resize(keep);
        run(prompt.data() + keep, int(prompt.size() - keep), keep, true);
        cached_.insert(cached_.end(), prompt.begin() + keep, prompt.end());
        gen_ = Gen{};
        gen_.count = count;
        gen_.pos = uint32_t(prompt.size());
        gen_.done = (count == 0);
        gen_.tok = pick({});
        gen_.t1 = std::chrono::steady_clock::now();
        gen_.prefill_us = uint64_t(std::chrono::duration<double, std::micro>(gen_.t1 - t0).count());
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
        cached_.push_back(gen_.tok);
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
            stats[3] = uint64_t(std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - gen_.t1).count());
            stats[4] = gen_.prefill_us;
        }
        auto out = std::move(gen_.out);
        gen_ = Gen{};
        return out;
    }

    const std::vector<uint32_t> & spec_tokens(int) const override { return gen_.out; }

    void verify(const uint32_t * t, int n, uint32_t pos, uint32_t * next) override {
        for (int i = 0; i < n; ++i) {
            next[i] = step(t[i], pos + uint32_t(i), true, nullptr);
        }
    }
    void commit(int) override {}
    void synchronize() override {
        ck(cudaStreamSynchronize(stream));
        host_stage_busy_ = false;
    }
    uint32_t layers() const override { return hp.n_layer; }
    uint32_t hidden() const override { return hp.n_embd; }
    uint32_t vocab() const override { return hp.vocab_size; }
    uint32_t eos() const override { return tok_.eos_id(); }
    uint32_t context() const override { return context_; }
    size_t kv_token_bytes() const override {
        return size_t(hp.n_layer) * size_t(hp.kv_dim()) * 4u;
    }
};

}  // namespace

std::unique_ptr<Engine> make_muse_engine(const std::string & path, const std::string & tokenizer, uint32_t context) {
    return std::make_unique<MuseEngine>(path, tokenizer, context);
}

}  // namespace tqllm
