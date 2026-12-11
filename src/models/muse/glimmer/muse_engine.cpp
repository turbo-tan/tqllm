// Muse Glimmer GPU engine: dense decoder with WeightFormat linear dispatch (TQ3_4S, TQ4, Q4_K, Q6_K,
// Q8_0/I8H, IQ*, BF16, FP16, F32), native quantized token-embedding gather, scaleless embed_norm,
// hybrid SWA (RoPE + ring-buffer KV) / global (NoPE + full KV) attention, QK-norm, sigmoid attention
// output gate, pre/post RMSNorms (post_norm_eps = 1e-8), dense SwiGLU FFN, logit_scale, and tanh softcap.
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
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tqllm {
namespace {

using bf16 = __nv_bfloat16;
namespace mk = tqllm_muse;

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

struct LayerWeights {
    Mat q, k, v, o, attn_gate;
    Mat ffn_gate, ffn_up, ffn_down;
    Buf attn_norm, attn_post_norm;
    Buf q_norm, k_norm;
    Buf ffn_norm, ffn_post_norm;
};

struct MuseEngine final : Engine {
    MuseHparams hp;
    uint32_t context_ = 0;
    int rows_ = 64;
    int swa_ring_ = 0;
    cudaStream_t stream{};
    cublasHandle_t blas{};
    Tokenizer tok_;
    std::vector<Buf> pool_;
    Mat embd_, head_;
    Buf out_norm_;
    std::vector<LayerWeights> layer_;
    std::vector<Buf> kc_, vc_;
    Buf x_, norm_, q_, k_, v_, attn_gate_, attn_, proj_, post_, gate_, up_, mlp_;
    Buf xh_, xf_, gemm_w_, gemm_c_, logits_, part_, dpos_, tokens_;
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
            if (blas) {
                cublasDestroy(blas);
            }
            if (stream) {
                cudaStreamDestroy(stream);
            }
            throw;
        }
    }

    ~MuseEngine() override {
        if (blas) {
            cublasDestroy(blas);
        }
        if (stream) {
            cudaStreamDestroy(stream);
        }
    }

    const void * put_raw(const void * h, size_t bytes) {
        Buf b(bytes);
        if (bytes) {
            ck(cudaMemcpy(b.p, h, bytes, cudaMemcpyHostToDevice));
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
            ck(cudaMemcpy(b.p, raw.data(), b.n, cudaMemcpyHostToDevice));
            return b;
        }
        std::vector<float> fl(n);
        dequantize_host(t.type, raw.data(), fl.data(), int64_t(n));
        Buf b(n * sizeof(float));
        ck(cudaMemcpy(b.p, fl.data(), b.n, cudaMemcpyHostToDevice));
        return b;
    }

    Mat load_matrix_raw(uint32_t type, const std::vector<char> & raw, int rows, int cols, const std::string & name) {
        const WeightFormat * wf = weight_format(type);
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
        const int QD = int(hp.q_dim());
        const int KD = int(hp.kv_dim());
        const int FF = int(hp.n_ff);

        embd_ = load_embed(f);
        head_ = load_matrix(f, "output.weight", int(hp.vocab_size), H);
        out_norm_ = upload_norm(f, "output_norm.weight");
        layer_.resize(hp.n_layer);

        for (uint32_t l = 0; l < hp.n_layer; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            auto & L = layer_[l];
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
                std::vector<char> rq(raw.begin(), raw.begin() + ptrdiff_t(q_bytes));
                std::vector<char> rk(raw.begin() + ptrdiff_t(q_bytes), raw.begin() + ptrdiff_t(q_bytes + k_bytes));
                std::vector<char> rv(raw.begin() + ptrdiff_t(q_bytes + k_bytes), raw.end());
                L.q = load_matrix_raw(t.type, rq, QD, H, qkv_name + "[q]");
                L.k = load_matrix_raw(t.type, rk, KD, H, qkv_name + "[k]");
                L.v = load_matrix_raw(t.type, rv, KD, H, qkv_name + "[v]");
            } else {
                L.q = load_matrix(f, p + "attn_q.weight", QD, H);
                L.k = load_matrix(f, p + "attn_k.weight", KD, H);
                L.v = load_matrix(f, p + "attn_v.weight", KD, H);
            }
            L.o = load_matrix(f, p + "attn_output.weight", H, QD);
            L.attn_gate = load_matrix(f, p + "attn_gate.weight", QD, H);
            L.ffn_gate = load_matrix(f, p + "ffn_gate.weight", FF, H);
            L.ffn_up = load_matrix(f, p + "ffn_up.weight", FF, H);
            L.ffn_down = load_matrix(f, p + "ffn_down.weight", H, FF);
            L.attn_norm = upload_norm(f, p + "attn_norm.weight");
            L.attn_post_norm = upload_norm(f, f.tensors.count(p + "post_attention_norm.weight") ? (p + "post_attention_norm.weight") : (p + "attn_post_norm.weight"));
            L.q_norm = upload_norm(f, p + "attn_q_norm.weight");
            L.k_norm = upload_norm(f, p + "attn_k_norm.weight");
            L.ffn_norm = upload_norm(f, p + "ffn_norm.weight");
            L.ffn_post_norm = upload_norm(f, f.tensors.count(p + "post_ffw_norm.weight") ? (p + "post_ffw_norm.weight") : (p + "ffn_post_norm.weight"));
        }

        const char * body_fmt = layer_.empty() ? "none" : layer_[0].ffn_gate.fmt->name();
        const char * head_fmt = head_.fmt ? head_.fmt->name() : "none";
        kernels_tag_ = std::string("muse-glimmer/") + body_fmt + "/head:" + head_fmt +
                       "/embd:" + ggml_embed_type_name(embd_.type);
    }

    void allocate() {
        const size_t H = hp.n_embd;
        const size_t QD = hp.q_dim();
        const size_t KD = hp.kv_dim();
        const size_t FF = hp.n_ff;
        const size_t R = size_t(rows_);
        const size_t max_in = std::max({H, QD, FF});
        const size_t max_out = std::max({H, QD, FF});

        x_ = Buf(R * H * 2u);
        norm_ = Buf(R * H * 2u);
        q_ = Buf(R * QD * 2u);
        k_ = Buf(R * KD * 2u);
        v_ = Buf(R * KD * 2u);
        attn_gate_ = Buf(R * QD * 2u);
        attn_ = Buf(R * QD * 2u);
        proj_ = Buf(R * H * 2u);
        post_ = Buf(R * H * 2u);
        gate_ = Buf(R * FF * 2u);
        up_ = Buf(R * FF * 2u);
        mlp_ = Buf(R * FF * 2u);
        xh_ = Buf(R * max_in * sizeof(__half));
        if (head_.type == GGML_TQ3_4S) {
            xf_ = Buf(H * sizeof(float));
        }
        logits_ = Buf(size_t(hp.vocab_size) * sizeof(float));
        dpos_ = Buf(sizeof(int));
        tokens_ = Buf(R * sizeof(uint32_t));

        // Capped FP16 dequant scratch for cuBLAS prefill fallback (<= 40M halves = 80 MB on 16 GB cards).
        size_t need_gemm_elems = 0;
        for (const auto & L : layer_) {
            const Mat * mats[] = {&L.q, &L.k, &L.v, &L.o, &L.attn_gate, &L.ffn_gate, &L.ffn_up, &L.ffn_down};
            for (const Mat * m : mats) {
                if (!m->fmt->has_gemm()) {
                    const size_t full = size_t(m->rows) * size_t(m->cols);
                    const bool sliceable = m->fmt->row_bytes(m->cols) > 0;
                    const size_t capped = sliceable ? std::min<size_t>(full, size_t(8192) * size_t(m->cols)) : full;
                    need_gemm_elems = std::max(need_gemm_elems, capped);
                }
            }
        }
        if (need_gemm_elems > 0) {
            gemm_w_elems_ = need_gemm_elems;
            gemm_w_ = Buf(gemm_w_elems_ * sizeof(__half));
            gemm_c_ = Buf(R * max_out * sizeof(__half));
        }

        const int p_floats = (hp.n_embd_head_k == 128)
            ? tqllm_cuda::attention_gen_partial_floats(int(hp.n_head), int(context_), rows_)
            : tqllm_cuda::attention_gen256_partial_floats(int(hp.n_head), int(context_), rows_);
        part_ = Buf(size_t(p_floats) * sizeof(float));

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
                tqllm_cuda::bf16_to_h(x, xh, int64_t(n) * int64_t(cols), stream);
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
            tqllm_cuda::h_to_bf16(c_buf, output, int64_t(n) * int64_t(m.rows), stream);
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
        tqllm_cuda::h_to_bf16(c_buf, output, int64_t(n) * int64_t(m.rows), stream);
    }

    void linear(const Mat & m, const bf16 * input, bf16 * output, int n,
                const bf16 * & xh_src, Basis & xh_basis) {
        const Basis b = m.fmt->basis();
        if (xh_src != input || xh_basis != b) {
            prep_input(b, input, m.cols, n);
            xh_src = input;
            xh_basis = b;
        }
        const __half * xh = xh_.as<__half>();
        if (n <= m.fmt->max_matvec_cols()) {
            m.fmt->matvec(m, xh, output, n, stream);
            return;
        }
        if (m.fmt->has_gemm() && m.fmt->gemm(m, xh, output, n, stream)) {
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

    void linear_head(const bf16 * last) {
        const int H = int(hp.n_embd);
        if (head_.type == GGML_TQ3_4S) {
            tqllm_cuda::tq3_rotate(last, xf_.as<float>(), H, 1, stream);
            tqllm_cuda::tq3_matvec_f32_repacked(head_.p, xf_.as<float>(), logits_.as<float>(),
                                                head_.rows, head_.cols, 1, stream);
            return;
        }
        prep_input(head_.fmt->basis(), last, H, 1);
        head_.fmt->matvec_f32(head_, xh_.as<__half>(), logits_.as<float>(), 1, stream);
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
        const int H = int(hp.n_embd);
        const int HD = int(hp.n_embd_head_k);
        const int NH = int(hp.n_head);
        const int NKV = int(hp.n_head_kv);
        const int FF = int(hp.n_ff);
        const int QD = NH * HD;
        const int KD = NKV * HD;
        const int rot_dim = int(hp.n_rot);
        const int ipos = int(pos);
        const int seq_max = int(pos) + n;
        const float scale = hp.attn_scale();
        const float norm_offset = hp.centered_norms_folded ? 0.0f : 1.0f;

        ck(cudaMemcpyAsync(dpos_.p, &ipos, sizeof(int), cudaMemcpyHostToDevice, stream));
        ck(cudaMemcpyAsync(tokens_.p, ids, size_t(n) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));

        bf16 * x = x_.as<bf16>();
        bf16 * nr = norm_.as<bf16>();
        bf16 * q = q_.as<bf16>();
        bf16 * k = k_.as<bf16>();
        bf16 * v = v_.as<bf16>();
        bf16 * ag = attn_gate_.as<bf16>();
        bf16 * at = attn_.as<bf16>();
        bf16 * pr = proj_.as<bf16>();
        bf16 * po = post_.as<bf16>();
        const int * dp = dpos_.as<int>();

        embed_gather(tokens_.as<uint32_t>(), n, x);
        mk::rms_scaleless(x, x, n, H, hp.f_norm_rms_eps, stream);

        for (uint32_t l = 0; l < hp.n_layer; ++l) {
            const auto & L = layer_[l];
            const bool is_swa = hp.is_swa(l);
            const int ring = is_swa ? swa_ring_ : 0;
            const int window = is_swa ? int(hp.n_swa) : 0;
            bf16 * kc = kc_[l].as<bf16>();
            bf16 * vc = vc_[l].as<bf16>();

            mk::rms_centered(x, L.attn_norm.as<float>(), nr, n, H, hp.f_norm_rms_eps, norm_offset, stream);

            const bf16 * xh_src = nullptr;
            Basis xh_basis = Basis::Plain;
            linear(L.q, nr, q, n, xh_src, xh_basis);
            linear(L.k, nr, k, n, xh_src, xh_basis);
            linear(L.v, nr, v, n, xh_src, xh_basis);
            linear(L.attn_gate, nr, ag, n, xh_src, xh_basis);

            mk::qk_norm(q, L.q_norm.as<float>(), q, n, NH, HD, hp.f_norm_rms_eps, stream);
            mk::qk_norm(k, L.k_norm.as<float>(), k, n, NKV, HD, hp.f_norm_rms_eps, stream);

            if (is_swa) {
                const float theta = hp.layer_rope_base(l);
                mk::rope(q, n, NH, HD, rot_dim, dp, theta, hp.interleaved_rope, stream);
                mk::rope(k, n, NKV, HD, rot_dim, dp, theta, hp.interleaved_rope, stream);
            }

            mk::cache_write(k, v, kc, vc, n, KD, dp, ring, stream);
            if (HD == 128) {
                tqllm_cuda::attention_gen128(q, kc, vc, at, part_.as<float>(), dp, n, seq_max,
                                             NH, NKV, scale, true, window, stream, ring);
            } else {
                tqllm_cuda::attention_gen256(q, kc, vc, at, part_.as<float>(), dp, n, seq_max,
                                             NH, NKV, scale, true, stream);
            }

            mk::attn_sigmoid_gate(at, ag, at, size_t(n) * size_t(QD), stream);
            xh_src = nullptr;
            linear(L.o, at, pr, n, xh_src, xh_basis);
            mk::rms_centered(pr, L.attn_post_norm.as<float>(), po, n, H, hp.f_post_norm_eps, norm_offset, stream);
            mk::residual_add(x, po, size_t(n) * size_t(H), stream);

            mk::rms_centered(x, L.ffn_norm.as<float>(), nr, n, H, hp.f_norm_rms_eps, norm_offset, stream);
            xh_src = nullptr;
            linear(L.ffn_gate, nr, gate_.as<bf16>(), n, xh_src, xh_basis);
            linear(L.ffn_up, nr, up_.as<bf16>(), n, xh_src, xh_basis);
            mk::swiglu(gate_.as<bf16>(), up_.as<bf16>(), mlp_.as<bf16>(), size_t(n) * size_t(FF), stream);
            xh_src = nullptr;
            linear(L.ffn_down, mlp_.as<bf16>(), pr, n, xh_src, xh_basis);
            mk::rms_centered(pr, L.ffn_post_norm.as<float>(), po, n, H, hp.f_post_norm_eps, norm_offset, stream);
            mk::residual_add(x, po, size_t(n) * size_t(H), stream);
        }

        // Final output norm is not centered (offset = 0.0).
        mk::rms_centered(x, out_norm_.as<float>(), x, n, H, hp.f_norm_rms_eps, 0.0f, stream);
        if (!head) {
            return;
        }
        const bf16 * last = x + size_t(n - 1) * size_t(H);
        linear_head(last);
        mk::logit_scale_softcap(logits_.as<float>(), hp.vocab_size, hp.f_logit_scale, hp.f_final_logit_softcapping,
                                stream);
    }

    void run(const uint32_t * ids, int n, uint32_t pos, bool head) {
        for (int i = 0; i < n; i += rows_) {
            const int m = std::min(rows_, n - i);
            forward(ids + i, m, pos + uint32_t(i), head && (i + m == n));
        }
    }

    uint32_t pick(const std::vector<uint32_t> & recent) {
        std::vector<float> h(hp.vocab_size);
        ck(cudaMemcpyAsync(h.data(), logits_.p, h.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        ck(cudaStreamSynchronize(stream));
        if (sp_.temperature <= 0.0f) {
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
        std::vector<float> h(hp.vocab_size);
        ck(cudaMemcpyAsync(h.data(), logits_.p, h.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        ck(cudaStreamSynchronize(stream));
        return uint32_t(std::max_element(h.begin(), h.end()) - h.begin());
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
    void synchronize() override { ck(cudaStreamSynchronize(stream)); }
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
