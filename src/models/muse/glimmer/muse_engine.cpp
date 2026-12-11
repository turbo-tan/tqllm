// Muse Glimmer GPU engine (BF16 on sm_80+, FP16 GEMM on sm_70): dense decoder with scaleless embed_norm,
// hybrid SWA (RoPE + ring-buffer KV) / global (NoPE + full KV) attention, QK-norm, sigmoid attention output gate,
// pre/post RMSNorms (post_norm_eps = 1e-8), dense SwiGLU FFN, logit_scale, and final tanh softcapping.
#include "attention_gen.cuh"
#include "dequant.hpp"
#include "dev_alloc.cuh"
#include "engine.hpp"
#include "muse_arch.hpp"
#include "muse_kernels.cuh"
#include "token_sampling.hpp"
#include "tqllm/tokenizer.hpp"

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
#include <utility>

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

struct LayerWeights {
    Buf q, k, v, o, attn_gate;
    Buf ffn_gate, ffn_up, ffn_down;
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
    Buf embd_, head_, out_norm_;
    std::vector<LayerWeights> layer_;
    std::vector<Buf> kc_, vc_;
    Buf x_, norm_, q_, k_, v_, attn_gate_, attn_, proj_, post_, gate_, up_, mlp_, logits_, part_, dpos_, tokens_;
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
    bool fp16_ = false;
    Buf in16_, out16_;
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
        fp16_ = prop.major < 8;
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

    Buf upload_buffer(uint32_t type, const char * data, uint64_t elems, const std::string & name, bool matrix) {
        if (matrix && type != GGML_BF16 && type != GGML_F16 && type != GGML_F32) {
            throw std::runtime_error("muse: " + name + " has quantized ggml type " + std::to_string(type) +
                                     " (quantized GEMV/MMQ path pending; BF16/F16/F32 supported for GPU parity)");
        }
        if (matrix && fp16_) {
            std::vector<__half> h(elems);
            if (type == GGML_F16) {
                std::memcpy(h.data(), data, elems * sizeof(__half));
            } else {
                std::vector<float> fl(elems);
                dequantize_host(type, data, fl.data(), int64_t(elems));
                for (uint64_t i = 0; i < elems; ++i) {
                    if (!(std::fabs(fl[i]) < 65504.0f)) {
                        throw std::runtime_error("muse: " + name + " has a weight outside the FP16 range");
                    }
                    h[i] = __float2half_rn(fl[i]);
                }
            }
            Buf b(elems * sizeof(__half));
            ck(cudaMemcpy(b.p, h.data(), b.n, cudaMemcpyHostToDevice));
            return b;
        }
        if (type == GGML_BF16) {
            Buf b(elems * 2u);
            ck(cudaMemcpy(b.p, data, b.n, cudaMemcpyHostToDevice));
            return b;
        }
        std::vector<float> fl(elems);
        dequantize_host(type, data, fl.data(), int64_t(elems));
        std::vector<uint16_t> h(elems);
        for (uint64_t i = 0; i < elems; ++i) {
            h[i] = f32_to_bf16_host(fl[i]);
        }
        Buf b(elems * 2u);
        ck(cudaMemcpy(b.p, h.data(), b.n, cudaMemcpyHostToDevice));
        return b;
    }

    Buf upload(const GgufFile & f, const std::string & name, bool matrix) {
        const auto & t = f.tensors.at(name);
        std::vector<char> raw = f.read(t);
        uint64_t n = 1;
        for (uint64_t d : t.ne) {
            n *= d;
        }
        return upload_buffer(t.type, raw.data(), n, name, matrix);
    }

    void load(const GgufFile & f) {
        const bool fused_qkv = muse_uses_fused_qkv(f, hp);
        embd_ = upload(f, "token_embd.weight", false);
        head_ = upload(f, "output.weight", true);
        out_norm_ = upload(f, "output_norm.weight", false);
        layer_.resize(hp.n_layer);

        const uint64_t H = hp.n_embd;
        const uint64_t QD = hp.q_dim();
        const uint64_t KD = hp.kv_dim();

        for (uint32_t l = 0; l < hp.n_layer; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            auto & L = layer_[l];
            if (fused_qkv) {
                const std::string qkv_name = p + "attn_qkv.weight";
                const auto & t = f.tensors.at(qkv_name);
                if (t.type != GGML_BF16 && t.type != GGML_F16 && t.type != GGML_F32) {
                    throw std::runtime_error("muse: " + qkv_name + " has quantized ggml type " +
                                             std::to_string(t.type) + " (quantized GEMV/MMQ path pending)");
                }
                const std::vector<char> raw = f.read(t);
                const size_t elem_bytes = (t.type == GGML_F32) ? 4u : 2u;
                const size_t q_bytes = size_t(QD * H) * elem_bytes;
                const size_t k_bytes = size_t(KD * H) * elem_bytes;
                L.q = upload_buffer(t.type, raw.data(), QD * H, qkv_name + "[q]", true);
                L.k = upload_buffer(t.type, raw.data() + q_bytes, KD * H, qkv_name + "[k]", true);
                L.v = upload_buffer(t.type, raw.data() + q_bytes + k_bytes, KD * H, qkv_name + "[v]", true);
            } else {
                L.q = upload(f, p + "attn_q.weight", true);
                L.k = upload(f, p + "attn_k.weight", true);
                L.v = upload(f, p + "attn_v.weight", true);
            }
            L.o = upload(f, p + "attn_output.weight", true);
            L.attn_gate = upload(f, p + "attn_gate.weight", true);
            L.ffn_gate = upload(f, p + "ffn_gate.weight", true);
            L.ffn_up = upload(f, p + "ffn_up.weight", true);
            L.ffn_down = upload(f, p + "ffn_down.weight", true);
            L.attn_norm = upload(f, p + "attn_norm.weight", false);
            L.attn_post_norm = upload(f, p + "attn_post_norm.weight", false);
            L.q_norm = upload(f, p + "attn_q_norm.weight", false);
            L.k_norm = upload(f, p + "attn_k_norm.weight", false);
            L.ffn_norm = upload(f, p + "ffn_norm.weight", false);
            L.ffn_post_norm = upload(f, p + "ffn_post_norm.weight", false);
        }
    }

    void allocate() {
        const size_t H = hp.n_embd;
        const size_t QD = hp.q_dim();
        const size_t KD = hp.kv_dim();
        const size_t FF = hp.n_ff;
        const size_t R = size_t(rows_);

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
        logits_ = Buf(size_t(hp.vocab_size) * sizeof(float));
        dpos_ = Buf(sizeof(int));
        tokens_ = Buf(R * sizeof(uint32_t));

        const int p_floats = (hp.n_embd_head_k == 128)
            ? tqllm_cuda::attention_gen_partial_floats(int(hp.n_head), int(context_), rows_)
            : tqllm_cuda::attention_gen256_partial_floats(int(hp.n_head), int(context_), rows_);
        part_ = Buf(size_t(p_floats) * sizeof(float));

        if (fp16_) {
            const size_t max_dim = std::max({H, QD, FF});
            in16_ = Buf(R * max_dim * 2u);
            out16_ = Buf(R * max_dim * 2u);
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
    }

    void linear(const Buf & w, int out, int in, const bf16 * input, bf16 * output, int n) {
        const float a = 1.0f;
        const float b = 0.0f;
        if (fp16_) {
            mk::bf16_to_f16(input, in16_.as<__half>(), size_t(n) * size_t(in), stream);
            cb(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &a, w.p, CUDA_R_16F, in,
                            in16_.p, CUDA_R_16F, in, &b, out16_.p, CUDA_R_16F, out,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            mk::f16_to_bf16(out16_.as<__half>(), output, size_t(n) * size_t(out), stream);
            return;
        }
        cb(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &a, w.p, CUDA_R_16BF, in,
                        input, CUDA_R_16BF, in, &b, output, CUDA_R_16BF, out,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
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

        mk::gather(embd_.as<bf16>(), tokens_.as<uint32_t>(), x, n, H, stream);
        mk::rms_scaleless(x, x, n, H, hp.f_norm_rms_eps, stream);

        for (uint32_t l = 0; l < hp.n_layer; ++l) {
            const auto & L = layer_[l];
            const bool is_swa = hp.is_swa(l);
            const int ring = is_swa ? swa_ring_ : 0;
            const int window = is_swa ? int(hp.n_swa) : 0;
            bf16 * kc = kc_[l].as<bf16>();
            bf16 * vc = vc_[l].as<bf16>();

            mk::rms_centered(x, L.attn_norm.as<bf16>(), nr, n, H, hp.f_norm_rms_eps, norm_offset, stream);
            linear(L.q, QD, H, nr, q, n);
            linear(L.k, KD, H, nr, k, n);
            linear(L.v, KD, H, nr, v, n);
            linear(L.attn_gate, QD, H, nr, ag, n);

            mk::qk_norm(q, L.q_norm.as<bf16>(), q, n, NH, HD, hp.f_norm_rms_eps, stream);
            mk::qk_norm(k, L.k_norm.as<bf16>(), k, n, NKV, HD, hp.f_norm_rms_eps, stream);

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
            linear(L.o, H, QD, at, pr, n);
            mk::rms_centered(pr, L.attn_post_norm.as<bf16>(), po, n, H, hp.f_post_norm_eps, norm_offset, stream);
            mk::residual_add(x, po, size_t(n) * size_t(H), stream);

            mk::rms_centered(x, L.ffn_norm.as<bf16>(), nr, n, H, hp.f_norm_rms_eps, norm_offset, stream);
            linear(L.ffn_gate, FF, H, nr, gate_.as<bf16>(), n);
            linear(L.ffn_up, FF, H, nr, up_.as<bf16>(), n);
            mk::swiglu(gate_.as<bf16>(), up_.as<bf16>(), mlp_.as<bf16>(), size_t(n) * size_t(FF), stream);
            linear(L.ffn_down, H, FF, mlp_.as<bf16>(), pr, n);
            mk::rms_centered(pr, L.ffn_post_norm.as<bf16>(), po, n, H, hp.f_post_norm_eps, norm_offset, stream);
            mk::residual_add(x, po, size_t(n) * size_t(H), stream);
        }

        // Final output norm is not centered (offset = 0.0).
        mk::rms_centered(x, out_norm_.as<bf16>(), x, n, H, hp.f_norm_rms_eps, 0.0f, stream);
        if (!head) {
            return;
        }
        const bf16 * last = x + size_t(n - 1) * size_t(H);
        const float a = 1.0f;
        const float b = 0.0f;
        if (fp16_) {
            mk::bf16_to_f16(last, in16_.as<__half>(), size_t(H), stream);
            cb(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, int(hp.vocab_size), 1, H, &a, head_.p, CUDA_R_16F, H,
                            in16_.p, CUDA_R_16F, H, &b, logits_.p, CUDA_R_32F, int(hp.vocab_size),
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        } else {
            cb(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, int(hp.vocab_size), 1, H, &a, head_.p, CUDA_R_16BF, H,
                            last, CUDA_R_16BF, H, &b, logits_.p, CUDA_R_32F, int(hp.vocab_size),
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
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
            return 0;  // ring buffer overwrites older SWA positions; recompute on prompt change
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
