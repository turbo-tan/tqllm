// Nanbeige4 GPU engine (BF16): the `layers` blocks run `loops` times on one hidden state, each pass with its own K/V.
// One code path for n consecutive tokens (prefill chunks use cuBLAS GEMMs, decode is n = 1). One slot.
#include "dequant.hpp"
#include "dev_alloc.cuh"
#include "attention_gen.cuh"
#include "engine.hpp"
#include "graph_runner.hpp"
#include "nanbeige_config.hpp"
#include "nanbeige_kernels.cuh"
#include "nanbeige_streams.hpp"
#include "quant_kernels.cuh"
#include "weight_format.hpp"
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
namespace nk = tqllm_nanbeige;

void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(std::string("nanbeige: ") + cudaGetErrorString(e)); }
void cb(cublasStatus_t e) { if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("nanbeige: cuBLAS call failed: " + std::to_string(int(e))); }

struct Buf {
    void * p = nullptr;
    size_t n = 0;
    Buf() = default;
    explicit Buf(size_t bytes) : n(bytes) { if (bytes) ck(tqllm_cuda::dev_malloc(&p, bytes)); }
    ~Buf() { if (p) tqllm_cuda::dev_free(p); }
    Buf(Buf && o) noexcept : p(std::exchange(o.p, nullptr)), n(std::exchange(o.n, 0)) {}
    Buf & operator=(Buf && o) noexcept { if (this != &o) { if (p) tqllm_cuda::dev_free(p); p = std::exchange(o.p, nullptr); n = std::exchange(o.n, 0); } return *this; }
    Buf(const Buf &) = delete;
    Buf & operator=(const Buf &) = delete;
    template <class T> T * as() const { return static_cast<T *>(p); }
};

uint16_t f32_to_bf16(float f) { uint32_t u; std::memcpy(&u, &f, 4); return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }

// A projection: dense (BF16, or FP16 on compute capability < 8) in `dense`, or a TQT matrix (`m`, codes and scales in the engine's pool)
struct Wm {
    Buf dense;
    Mat m;
    bool tq = false;
};
struct Layer { Wm q, k, v, o, gate, up, down; Buf attn_norm, ffn_norm; };

struct NanbeigeEngine final : Engine {
    static constexpr size_t kMaxDecodeGraphs = 16;

    NanbeigeConfig cfg;
    uint32_t context_;
    int rows_ = 128;  // tokens per forward chunk
    cudaStream_t stream{};
    cudaStream_t side_[2]{};
    cudaEvent_t ev_[4]{};
    bool forked_ = false;  // inside a graph capture: k / v and up run on side streams
    FullStepGraphRunner<int> graph_runner_;
    cublasHandle_t blas{};
    Tokenizer tok_;
    Buf embd_, out_norm_;
    Wm head_;
    std::vector<Buf> pool_;  // device memory of the TQT matrices
    Buf xr_, dq_;  // rotated FP16 input of a TQT matrix; FP16 copy of one when the format has no GEMM
    std::vector<Layer> layer_;
    std::vector<Buf> kc_, vc_;  // [pass * layers + layer]: context x kv_heads * head_dim
    Buf vlog_, amax_, x_, norm_, q_, k_, v_, attn_, proj_, gate_, up_, mlp_, logits_, part_, dpos_, tokens_;
    std::vector<uint32_t> cached_;  // tokens whose K/V is in the cache (positions 0..)
    struct Gen { uint32_t tok = 0, pos = 0, count = 0; std::vector<uint32_t> out; bool done = true; std::chrono::steady_clock::time_point t1; uint64_t prefill_us = 0, steps = 0; } gen_;
    SamplingParams sp_;
    bool ignore_eos_ = false;
    bool fp16_ = false;  // compute capability < 8 (V100): FP16 weights and GEMMs, BF16 activations elsewhere
    Buf in16_, out16_;
    std::mt19937_64 rng_{0};

    NanbeigeEngine(const std::string & path, const std::string & tokpath, uint32_t ctx) : context_(ctx) {
        if (!context_) throw std::invalid_argument("context must be positive");
        int dev = 0; cudaDeviceProp prop{};
        ck(cudaGetDevice(&dev)); ck(cudaGetDeviceProperties(&prop, dev));
        if (prop.major < 7) throw std::runtime_error("Nanbeige needs compute capability 7.0 (FP16) or newer");
        fp16_ = prop.major < 8;
        ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        try {
            for (auto & x : side_) ck(cudaStreamCreateWithFlags(&x, cudaStreamNonBlocking));
            for (auto & e : ev_) ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
            {
                GraphCachePolicy gpol{};
                gpol.max_slots = kMaxDecodeGraphs;
                gpol.warmup_hits = 1;
                gpol.retry_clear_on_oom = true;
                GraphRunnerHooks ghooks{};
                ghooks.tag = "nanbeige";
                ghooks.aux_streams = {{side_[0], dev}, {side_[1], dev}};
                graph_runner_.configure(gpol, std::move(ghooks));
            }
            cb(cublasCreate(&blas)); cb(cublasSetStream(blas, stream)); cb(cublasSetMathMode(blas, CUBLAS_TENSOR_OP_MATH));
            tok_.load(tokpath.empty() ? path : tokpath);
            const GgufFile f = gguf_open(path);
            cfg = nanbeige_config(f);
            check_nanbeige_schema(f, cfg);
            if (cfg.head_dim != 128) throw std::runtime_error("nanbeige: the attention kernel is head_dim 128");
            load(f);
            allocate();
        } catch (...) {
            cleanup();
            throw;
        }
    }
    ~NanbeigeEngine() override { cleanup(); }

    void cleanup() noexcept {
        if (stream) (void) cudaStreamSynchronize(stream);
        for (auto & x : side_) if (x) (void) cudaStreamSynchronize(x);
        graph_runner_.clear();
        for (auto & x : side_) {
            if (x) {
                cudaStreamDestroy(x);
                x = nullptr;
            }
        }
        for (auto & e : ev_) {
            if (e) {
                cudaEventDestroy(e);
                e = nullptr;
            }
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

    Buf upload(const GgufFile & f, const std::string & name, bool matrix) {
        const auto & t = f.tensors.at(name);
        std::vector<char> raw = f.read(t);
        uint64_t n = 1; for (auto d : t.ne) n *= d;
        if (t.type == GGML_BF16 && fp16_ && matrix) {
            const uint16_t * w = reinterpret_cast<const uint16_t *>(raw.data());
            std::vector<__half> h(n);
            for (uint64_t i = 0; i < n; ++i) {
                uint32_t u = uint32_t(w[i]) << 16; float f; std::memcpy(&f, &u, 4);
                if (!(std::fabs(f) < 65504.f)) throw std::runtime_error("nanbeige: " + name + " has a weight outside the FP16 range");
                h[i] = __float2half_rn(f);
            }
            Buf b(n * 2); ck(cudaMemcpy(b.p, h.data(), n * 2, cudaMemcpyHostToDevice)); return b;
        }
        if (t.type == GGML_BF16) { Buf b(raw.size()); ck(cudaMemcpy(b.p, raw.data(), raw.size(), cudaMemcpyHostToDevice)); return b; }
        if (matrix) throw std::runtime_error("nanbeige: " + name + " is not BF16 (quantised weights are not wired yet)");
        std::vector<float> fl(n); dequantize_host(t.type, raw.data(), fl.data(), int64_t(n));
        std::vector<uint16_t> h(n); for (uint64_t i = 0; i < n; ++i) h[i] = f32_to_bf16(fl[i]);
        Buf b(n * 2); ck(cudaMemcpy(b.p, h.data(), n * 2, cudaMemcpyHostToDevice)); return b;
    }
    Wm matrix(const GgufFile & f, const std::string & name) {
        const auto & t = f.tensors.at(name);
        Wm w;
        if (t.type == GGML_TQT) {
            const WeightFormat * fmt = weight_format(GGML_TQT);
            if (!fmt || fmt->basis() != Basis::Tq4Rot128) throw std::runtime_error("nanbeige: no TQT weight format");
            const std::vector<char> raw = f.read(t);
            const Upload up = [this](const void * host, size_t bytes) -> const void * {
                Buf b(bytes); ck(cudaMemcpy(b.p, host, bytes, cudaMemcpyHostToDevice));
                const void * p = b.p; pool_.push_back(std::move(b)); return p;
            };
            w.m = fmt->load(raw, int(t.ne[1]), int(t.ne[0]), up, stream);
            w.tq = true;
            return w;
        }
        w.dense = upload(f, name, true);
        return w;
    }
    void load(const GgufFile & f) {
        embd_ = upload(f, "token_embd.weight", false);  // gathered, never a GEMM operand
        head_ = matrix(f, "output.weight");
        out_norm_ = upload(f, "output_norm.weight", false);
        layer_.resize(size_t(cfg.layers));
        for (int l = 0; l < cfg.layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            auto & L = layer_[size_t(l)];
            L.q = matrix(f, p + "attn_q.weight"); L.k = matrix(f, p + "attn_k.weight"); L.v = matrix(f, p + "attn_v.weight");
            L.o = matrix(f, p + "attn_output.weight"); L.gate = matrix(f, p + "ffn_gate.weight");
            L.up = matrix(f, p + "ffn_up.weight"); L.down = matrix(f, p + "ffn_down.weight");
            L.attn_norm = upload(f, p + "attn_norm.weight", false); L.ffn_norm = upload(f, p + "ffn_norm.weight", false);
        }
    }
    void allocate() {
        const size_t H = size_t(cfg.hidden), QD = size_t(cfg.heads * cfg.head_dim), KD = size_t(cfg.kv_heads * cfg.head_dim), FF = size_t(cfg.ff), R = size_t(rows_);
        x_ = Buf(R * H * 2); norm_ = Buf(R * H * 2); q_ = Buf(R * QD * 2); k_ = Buf(R * KD * 2); v_ = Buf(R * KD * 2);
        attn_ = Buf(R * QD * 2); proj_ = Buf(R * H * 2); gate_ = Buf(R * FF * 2); up_ = Buf(R * FF * 2); mlp_ = Buf(R * FF * 2);
        logits_ = Buf(size_t(cfg.vocab) * 4); amax_ = Buf(sizeof(uint32_t)); dpos_ = Buf(sizeof(int)); tokens_ = Buf(R * sizeof(uint32_t));
        // prefill chunk: rows_ queries x ceil(context / 64) splits; decode: one query x ceil(context / 32) splits
        part_ = Buf(std::max(size_t(tqllm_cuda::attention_gen_partial_floats(cfg.heads, int(context_), rows_)),
                             size_t(tqllm_cuda::attention_gen_partial_floats(cfg.heads, int(context_), 1)) * 2) * 4);
        in16_ = Buf(R * std::max({H, QD, FF}) * 2); out16_ = Buf(R * std::max({QD, FF, H}) * 2);
        xr_ = Buf(R * std::max({H, QD, FF}) * 2); dq_ = Buf(std::max({QD * H, FF * H}) * 2);
        const size_t per = size_t(context_) * KD * 2;
        for (int i = 0; i < cfg.loops * cfg.layers; ++i) { kc_.emplace_back(per); vc_.emplace_back(per); }
    }

    // y[n][out] = x[n][in] * W[out][in]^T
    // TQT matrices read the input in TQ4's rotated basis: rotate() fills xr_ once for the matrices that share an input
    void rotate(const bf16 * input, int in, int n) { tqllm_cuda::tq4_rotate_h(input, xr_.as<__half>(), in, n, stream); }
    void linear(const Wm & wm, int out, int in, const bf16 * input, bf16 * output, int n, cudaStream_t st = nullptr) {
        const WeightFormat * fmt = wm.tq ? wm.m.fmt : nullptr;
        st = nanbeige_product_stream(fmt && (n <= fmt->max_matvec_cols() || fmt->has_gemm()), stream, st);
        if (wm.tq) {
            const __half * xr = xr_.as<__half>();
            if (n <= fmt->max_matvec_cols()) { fmt->matvec(wm.m, xr, output, n, st); return; }
            if (fmt->has_gemm()) { fmt->gemm(wm.m, xr, output, n, st); return; }
            const float a = 1.f, b = 0.f;
            fmt->dequant_h(wm.m, dq_.as<__half>(), st);
            cb(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &a, dq_.p, CUDA_R_16F, in, xr_.p, CUDA_R_16F, in, &b, out16_.p, CUDA_R_16F, out,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            nk::f16_to_bf16(out16_.as<__half>(), output, size_t(n) * out, st);
            return;
        }
        const Buf & w = wm.dense;
        const float a = 1.f, b = 0.f;
        if (fp16_) {
            nk::bf16_to_f16(input, in16_.as<__half>(), size_t(n) * in, st);
            cb(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &a, w.p, CUDA_R_16F, in, in16_.p, CUDA_R_16F, in, &b, out16_.p, CUDA_R_16F, out,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            nk::f16_to_bf16(out16_.as<__half>(), output, size_t(n) * out, st);
            return;
        }
        cb(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &a, w.p, CUDA_R_16BF, in, input, CUDA_R_16BF, in, &b, output, CUDA_R_16BF, out,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // n <= rows_ tokens at positions pos .. pos + n - 1; head: logits of the last one into logits_
    void forward(const uint32_t * ids, int n, uint32_t pos, bool head) {
        if (n < 1 || n > rows_ || uint64_t(pos) + uint64_t(n) > context_) throw std::runtime_error("nanbeige: token block outside the context");
        for (int i = 0; i < n; ++i) if (ids[i] >= uint32_t(cfg.vocab)) throw std::runtime_error("nanbeige: token id outside the vocabulary");
        const int ipos = int(pos);
        ck(cudaMemcpyAsync(dpos_.p, &ipos, sizeof(int), cudaMemcpyHostToDevice, stream));
        ck(cudaMemcpyAsync(tokens_.p, ids, size_t(n) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        // decode (one token + head): the whole step is one CUDA graph per 512-position bucket; token and position are read from device memory
        if (n == 1 && head) {
            const int bucket = std::min(int(context_), (int(pos) / 512 + 1) * 512);
            graph_runner_.run(
                stream, bucket, uint64_t(0),
                [&] {
                    struct ForkGuard {
                        bool & f;
                        explicit ForkGuard(bool & flag) noexcept : f(flag) { f = true; }
                        ~ForkGuard() noexcept { f = false; }
                    } fg(forked_);
                    body(1, bucket, true);
                },
                [&] { body(1, int(pos) + 1, true); });
            return;
        }
        body(n, int(pos) + n, head);
    }

    void body(int n, int seq_max, bool head) {
        const int H = cfg.hidden, HD = cfg.head_dim, NH = cfg.heads, NKV = cfg.kv_heads, FF = cfg.ff, QD = NH * HD, KD = NKV * HD;
        bf16 * x = x_.as<bf16>(), * nr = norm_.as<bf16>(), * q = q_.as<bf16>(), * k = k_.as<bf16>(), * v = v_.as<bf16>(), * at = attn_.as<bf16>(), * pr = proj_.as<bf16>();
        const int * dp = dpos_.as<int>();
        const float scale = 1.f / std::sqrt(float(HD));
        nk::gather(embd_.as<bf16>(), tokens_.as<uint32_t>(), x, n, H, stream);
        for (int pass = 0; pass < cfg.loops; ++pass) {
            bool pend = false;  // the previous layer's down projection (in pr) is not yet added to x
            for (int l = 0; l < cfg.layers; ++l) {
                const auto & L = layer_[size_t(l)];
                bf16 * kc = kc_[size_t(pass * cfg.layers + l)].as<bf16>(), * vc = vc_[size_t(pass * cfg.layers + l)].as<bf16>();
                if (L.q.tq) nk::res_rms_rot(x, pend ? pr : nullptr, L.attn_norm.as<bf16>(), xr_.as<__half>(), n, H, cfg.eps, stream);
                else nk::res_rms(x, pend ? pr : nullptr, L.attn_norm.as<bf16>(), nr, n, H, cfg.eps, stream);
                if (forked_) {
                    ck(cudaEventRecord(ev_[0], stream));
                    ck(cudaStreamWaitEvent(side_[0], ev_[0], 0)); ck(cudaStreamWaitEvent(side_[1], ev_[0], 0));
                    linear(L.k, KD, H, nr, k, n, side_[0]); linear(L.v, KD, H, nr, v, n, side_[1]);
                    ck(cudaEventRecord(ev_[1], side_[0])); ck(cudaEventRecord(ev_[2], side_[1]));
                    linear(L.q, QD, H, nr, q, n);
                    ck(cudaStreamWaitEvent(stream, ev_[1], 0)); ck(cudaStreamWaitEvent(stream, ev_[2], 0));
                } else {
                    linear(L.q, QD, H, nr, q, n); linear(L.k, KD, H, nr, k, n); linear(L.v, KD, H, nr, v, n);
                }
                nk::rope_cache(q, k, v, kc, vc, n, NH, NKV, HD, dp, cfg.rope_base, stream);
                if (n == 1 && HD == 128 && NH / NKV <= 8) {
                    if (L.o.tq) nk::attention_decode_rot(q, kc, vc, xr_.as<__half>(), part_.as<float>(), dp, seq_max, NH, NKV, scale, stream);
                    else nk::attention_decode(q, kc, vc, at, part_.as<float>(), dp, seq_max, NH, NKV, scale, stream);
                } else {
                    if (n > 1 && NH / NKV <= 8) tqllm_cuda::attention_gen128_mq(q, kc, vc, at, part_.as<float>(), dp, n, seq_max, NH, NKV, scale, stream);
                    else tqllm_cuda::attention_gen128(q, kc, vc, at, part_.as<float>(), dp, n, seq_max, NH, NKV, scale, true, 0, stream);
                    if (L.o.tq) rotate(at, QD, n);
                }
                linear(L.o, H, QD, at, pr, n);
                if (L.gate.tq) nk::res_rms_rot(x, pr, L.ffn_norm.as<bf16>(), xr_.as<__half>(), n, H, cfg.eps, stream);
                else nk::res_rms(x, pr, L.ffn_norm.as<bf16>(), nr, n, H, cfg.eps, stream);
                if (forked_) {
                    ck(cudaEventRecord(ev_[0], stream));
                    ck(cudaStreamWaitEvent(side_[0], ev_[0], 0));
                    linear(L.up, FF, H, nr, up_.as<bf16>(), n, side_[0]);
                    ck(cudaEventRecord(ev_[1], side_[0]));
                    linear(L.gate, FF, H, nr, gate_.as<bf16>(), n);
                    ck(cudaStreamWaitEvent(stream, ev_[1], 0));
                } else {
                    linear(L.gate, FF, H, nr, gate_.as<bf16>(), n); linear(L.up, FF, H, nr, up_.as<bf16>(), n);
                }
                if (L.down.tq) nk::swiglu_rot(gate_.as<bf16>(), up_.as<bf16>(), xr_.as<__half>(), n, FF, stream);
                else nk::swiglu(gate_.as<bf16>(), up_.as<bf16>(), mlp_.as<bf16>(), size_t(n) * FF, stream);
                linear(L.down, H, FF, mlp_.as<bf16>(), pr, n);
                pend = true;
            }
            if (cfg.norm_each_loop || pass + 1 == cfg.loops) nk::res_rms(x, pr, out_norm_.as<bf16>(), x, n, H, cfg.eps, stream);
            else nk::residual(x, pr, size_t(n) * H, stream);
        }
        if (!head) return;
        const bf16 * last = x + size_t(n - 1) * H;
        const float a = 1.f, b = 0.f;
        if (head_.tq) {
            rotate(last, H, 1);
            head_.m.fmt->matvec_f32(head_.m, xr_.as<__half>(), logits_.as<float>(), 1, stream);
        } else if (fp16_) {
            nk::bf16_to_f16(last, in16_.as<__half>(), size_t(H), stream);
            cb(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, cfg.vocab, 1, H, &a, head_.dense.p, CUDA_R_16F, H, in16_.p, CUDA_R_16F, H, &b, logits_.p, CUDA_R_32F, cfg.vocab,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        } else {
            cb(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, cfg.vocab, 1, H, &a, head_.dense.p, CUDA_R_16BF, H, last, CUDA_R_16BF, H, &b, logits_.p, CUDA_R_32F, cfg.vocab,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        nk::argmax(logits_.as<float>(), cfg.vocab, amax_.as<uint32_t>(), stream);
    }

    // chunks of rows_ tokens; the last chunk's last token gets the head when asked
    void run(const uint32_t * ids, int n, uint32_t pos, bool head) {
        for (int i = 0; i < n; i += rows_) {
            const int m = std::min(rows_, n - i);
            forward(ids + i, m, pos + uint32_t(i), head && i + m == n);
        }
    }

    uint32_t pick(const std::vector<uint32_t> & recent) {
        if (sp_.temperature <= 0.f) {
            uint32_t best = 0;
            ck(cudaMemcpyAsync(&best, amax_.p, sizeof(best), cudaMemcpyDeviceToHost, stream));
            ck(cudaStreamSynchronize(stream));
            return best;
        }
        std::vector<float> h(size_t(cfg.vocab));
        ck(cudaMemcpyAsync(h.data(), logits_.p, h.size() * 4, cudaMemcpyDeviceToHost, stream));
        ck(cudaStreamSynchronize(stream));
        if (sp_.temperature <= 0.f) return uint32_t(std::max_element(h.begin(), h.end()) - h.begin());
        std::vector<uint32_t> idx(h.size());
        for (size_t i = 0; i < idx.size(); ++i) idx[i] = uint32_t(i);
        std::partial_sort(idx.begin(), idx.begin() + 16, idx.end(), [&](uint32_t a, uint32_t b) { return h[a] > h[b] || (h[a] == h[b] && a < b); });
        float l16[16]; uint32_t i16[16];
        for (int i = 0; i < 16; ++i) { i16[i] = idx[size_t(i)]; l16[i] = h[idx[size_t(i)]]; }
        return draw(top_dist(l16, i16, sp_, recent), rng_);
    }

    uint32_t step(uint32_t id, uint32_t pos, bool sample, float *) override {
        forward(&id, 1, pos, sample);
        if (cached_.size() > pos) cached_.resize(pos);
        if (cached_.size() == pos) cached_.push_back(id);
        if (!sample) return 0;
        uint32_t best = 0;
        ck(cudaMemcpyAsync(&best, amax_.p, sizeof(best), cudaMemcpyDeviceToHost, stream));
        ck(cudaStreamSynchronize(stream));
        return best;
    }
    const float * logits() const override { return logits_.as<float>(); }
    bool graph_stats(GraphStats & out) const override {
        out = graph_runner_.stats();
        return true;
    }
    bool set_step_graphs(bool on) override { graph_runner_.set_disabled(!on); return true; }

    bool incremental() const override { return true; }
    void set_ignore_eos(bool on) override { ignore_eos_ = on; }
    void set_sampling(float t, float top_p, int top_k, uint64_t seed, float presence) override {
        sp_.temperature = t; sp_.top_p = top_p; sp_.top_k = top_k; sp_.presence = presence; sp_.seed = seed;
        rng_.seed(seed ? seed : std::random_device{}());
    }
    void set_penalties(float repeat, float frequency) override { sp_.repeat = repeat; sp_.frequency = frequency; }

    uint32_t prefix_reuse(int, const std::vector<uint32_t> & p) const override {
        size_t i = 0;
        while (i < cached_.size() && i + 1 < p.size() && cached_[i] == p[i]) ++i;
        return uint32_t(i);
    }
    void spec_begin(const std::vector<uint32_t> & prompt, uint32_t count, int) override {
        if (prompt.empty()) throw std::runtime_error("nanbeige: empty prompt");
        if (prompt.size() + 1 >= context_) throw std::runtime_error("nanbeige: the prompt fills the context");
        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t keep = prefix_reuse(0, prompt);
        cached_.resize(keep);
        run(prompt.data() + keep, int(prompt.size() - keep), keep, true);
        cached_.insert(cached_.end(), prompt.begin() + keep, prompt.end());
        gen_ = Gen{};
        gen_.count = count; gen_.pos = uint32_t(prompt.size()); gen_.done = count == 0;
        gen_.tok = pick({});
        gen_.t1 = std::chrono::steady_clock::now();
        gen_.prefill_us = uint64_t(std::chrono::duration<double, std::micro>(gen_.t1 - t0).count());
    }
    bool spec_advance() override {
        if (gen_.done) return false;
        if (tok_.is_eog(gen_.tok) && !ignore_eos_) { gen_.done = true; return false; }
        gen_.out.push_back(gen_.tok);
        if (gen_.out.size() >= gen_.count || gen_.pos + 1 >= context_) { gen_.done = true; return false; }
        forward(&gen_.tok, 1, gen_.pos, true);
        cached_.push_back(gen_.tok);
        ++gen_.pos;
        gen_.tok = pick(gen_.out);
        ++gen_.steps;
        return true;
    }
    std::vector<uint32_t> spec_finish(uint64_t * stats) override {
        if (stats) {  // steps, drafted, accepted, decode microseconds, prefill microseconds
            stats[0] = gen_.steps; stats[1] = 0; stats[2] = 0;
            stats[3] = uint64_t(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - gen_.t1).count());
            stats[4] = gen_.prefill_us;
        }
        auto out = std::move(gen_.out);
        gen_ = Gen{};
        return out;
    }
    const std::vector<uint32_t> & spec_tokens(int) const override { return gen_.out; }

    // full logits of each verified token (tqkld, 8 tokens at most), FP32 [n][vocab]
    void verify(const uint32_t * t, int n, uint32_t pos, uint32_t * next) override {
        if (n > 8) throw std::invalid_argument("nanbeige verify: at most 8 tokens");
        if (!vlog_.p) vlog_ = Buf(size_t(8) * cfg.vocab * 4);
        for (int i = 0; i < n; ++i) {
            next[i] = step(t[i], pos + uint32_t(i), true, nullptr);
            ck(cudaMemcpyAsync(vlog_.as<float>() + size_t(i) * cfg.vocab, logits_.p, size_t(cfg.vocab) * 4, cudaMemcpyDeviceToDevice, stream));
        }
        ck(cudaStreamSynchronize(stream));
    }
    const float * verify_logits() const override { return vlog_.p ? vlog_.as<float>() : nullptr; }
    void commit(int) override {}
    void synchronize() override { ck(cudaStreamSynchronize(stream)); }
    uint32_t layers() const override { return uint32_t(cfg.layers * cfg.loops); }
    uint32_t hidden() const override { return uint32_t(cfg.hidden); }
    uint32_t vocab() const override { return uint32_t(cfg.vocab); }
    uint32_t eos() const override { return tok_.eos_id(); }
    uint32_t context() const override { return context_; }
    EngineMemory memory_report() const override {
        EngineMemory m;
        m.kv_token = size_t(cfg.loops) * size_t(cfg.layers) * size_t(cfg.kv_heads * cfg.head_dim) * 4;
        return m;
    }
};
}  // namespace

std::unique_ptr<Engine> make_nanbeige_engine(const std::string & path, const std::string & tokenizer, uint32_t context) {
    return std::make_unique<NanbeigeEngine>(path, tokenizer, context);
}
}  // namespace tqllm
