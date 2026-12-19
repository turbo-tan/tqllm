// Muse Glimmer GPU engine: dense decoder with WeightFormat linear dispatch (TQ3_4S, TQT, TQT3, Q4_K, Q6_K,
// Q8_0/Q8E/I8H, IQ*, BF16, FP16, F32), native quantized token-embedding gather, fused scaleless embed_norm,
// packed QKVG & GateUp projections, hybrid SWA (RoPE + ring-buffer KV) / global (NoPE + BF16/Q8-g32/Q4-g32 KV)
// attention, in-process multi-GPU layer split (--split layer + auto-split), batched verify logits, and CUDA Graphs.
#include "muse_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace tqllm {
namespace muse_detail {
namespace {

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
    if (b == Basis::Tq4Rot128 && (m.cols % 128) == 0) {
        return mk::PrepOut::F16Tq4Rot128;
    }
    return mk::PrepOut::Bf16;
}

const char * kv_bits_label(int bits) {
    if (bits == 8) return "Q8-g32";
    if (bits == 4) return "Q4-g32";
    return "BF16";
}

size_t alloc_kv_plane(int bits, size_t pos_cap, size_t n_head_kv, size_t kd, Buf & plane, Buf & scales) {
    if (bits == 8) {
        plane = Buf(pos_cap * n_head_kv * 128u);
        scales = Buf(pos_cap * n_head_kv * 8u);
        return plane.n + scales.n;
    }
    if (bits == 4) {
        plane = Buf(pos_cap * n_head_kv * 64u);
        scales = Buf(pos_cap * n_head_kv * 8u);
        return plane.n + scales.n;
    }
    plane = Buf(pos_cap * kd * 2u);
    return plane.n;
}

}  // namespace

MuseEngine::MuseEngine(const std::string & path, const std::string & tokpath, uint32_t ctx,
                       const std::string & draft, const std::string & kv_format,
                       bool split_layers, const std::vector<uint32_t> & split_at,
                       const std::vector<int> & device_override)
    : context_(ctx), kv_format_opt_(kv_format), split_layers_(split_layers),
      split_at_(split_at), device_override_(device_override) {
    if (!context_) {
        throw std::invalid_argument("muse: context must be positive");
    }
    try {
        tok_.load(tokpath.empty() ? path : tokpath);
        const GgufFile f = gguf_open(path);
        init_from_gguf(f, draft);
    } catch (...) {
        cleanup_cuda();
        throw;
    }
}

MuseEngine::MuseEngine(const GgufFile & f, const std::string & tokpath, uint32_t ctx,
                       const std::string & draft, const std::string & kv_format,
                       bool split_layers, const std::vector<uint32_t> & split_at,
                       const std::vector<int> & device_override)
    : context_(ctx), kv_format_opt_(kv_format), split_layers_(split_layers),
      split_at_(split_at), device_override_(device_override) {
    if (!context_) {
        throw std::invalid_argument("muse: context must be positive");
    }
    try {
        const std::string & tsrc = tokpath.empty() ? f.path : tokpath;
        if (!tsrc.empty()) {
            tok_.load(tsrc);
        }
        init_from_gguf(f, draft);
    } catch (...) {
        cleanup_cuda();
        throw;
    }
}

void MuseEngine::init_from_gguf(const GgufFile & f, const std::string & draft) {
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
    plan_devices_and_kv(f, draft);
    load(f);
    if (!draft.empty()) {
        open_drafter(draft);
    }
    allocate();
}

void MuseEngine::open_drafter(const std::string & path) {
    {
        ScopedRank srl(*this, last_rank());
        drafter_ = std::make_unique<Dflash2Drafter>(path, int(hp.n_embd), int(hp.vocab_size),
                                                    hp.f_norm_rms_eps, cur().stream);
    }
    feat_slot_.assign(hp.n_layer, -1);
    layer_local_tap_.assign(hp.n_layer, -1);
    total_remote_taps_ = 0;
    const auto & tl = drafter_->target_layers();
    for (size_t k = 0; k < tl.size(); ++k) {
        if (tl[k] < 0 || tl[k] >= int(hp.n_layer)) {
            throw std::runtime_error("muse: drafter target layer outside the model");
        }
        const uint32_t l = uint32_t(tl[k]);
        feat_slot_[l] = int(k);
        const int r = layer_rank_[l];
        if (r < last_rank()) {
            layer_local_tap_[l] = int(devs_[size_t(r)].local_tap_layers.size());
            devs_[size_t(r)].local_tap_layers.push_back(l);
            ++total_remote_taps_;
        }
    }
    {
        ScopedRank sr0(*this, 0);
        const size_t B = size_t(drafter_->block());
        dfl_tok_ = Buf(B * sizeof(uint32_t));
        if (devs_.size() > 1) {
            dfl_emb_0_ = Buf(B * size_t(hp.n_embd) * sizeof(bf16));
        }
        ck(cudaMallocHost(reinterpret_cast<void **>(&h_dfl_tok_), B * sizeof(uint32_t)));
    }
    max_drafts_ = std::min(drafter_->block(), kMaxVerifyN) - 1;
    if (const char * ed = std::getenv("TQLLM_DFLASH_DRAFTS")) {
        const int v = std::atoi(ed);
        if (v >= 0 && v < max_drafts_) {
            max_drafts_ = v;
        }
    }
    if (const char * et = std::getenv("TQLLM_DFLASH_TAU")) {
        drafter_->set_tau(float(std::atof(et)));
    }
    std::fprintf(stderr, "muse: DFlash2 drafter %s (%.2f GB, block %d, max_drafts %d, %zu target layers, GPU %d)\n",
                 path.c_str(), drafter_->device_bytes() / 1e9, drafter_->block(), max_drafts_, tl.size(),
                 devs_.back().dev);
}

Dflash2Drafter::EmbedFn MuseEngine::dfl_embed() {
    return [this](const std::vector<uint32_t> & toks, bf16 * out, cudaStream_t s) {
        if (toks.empty()) {
            return;
        }
        if (devs_.size() == 1) {
            ScopedRank sr0(*this, 0);
            std::memcpy(h_dfl_tok_, toks.data(), toks.size() * sizeof(uint32_t));
            ck(cudaMemcpyAsync(dfl_tok_.p, h_dfl_tok_, toks.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
            const int H = int(hp.n_embd);
            switch (embd_.type) {
                case GGML_TQ3_4S: tqllm_cuda::embed_multi_tq3(embd_.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                case GGML_Q6_K: tqllm_cuda::embed_multi_q6k(embd_.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                case GGML_Q8_0: tqllm_cuda::embed_multi_q8_0(embd_.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                case GGML_Q4_K: tqllm_cuda::embed_multi_q4k(embd_.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                case GGML_Q3_K: tqllm_cuda::embed_multi_q3k(embd_.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                case GGML_Q5_K: tqllm_cuda::embed_multi_q5k(embd_.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                case GGML_IQ3_S: tqllm_cuda::embed_multi_iq3s(embd_.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                case GGML_IQ4_XS: tqllm_cuda::embed_multi_iq4xs(embd_.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                case GGML_BF16: tqllm_cuda::embed_multi_bf16(embd_.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                default: throw std::runtime_error("muse: unsupported embedding table type " + std::to_string(embd_.type));
            }
            return;
        }
        {
            ScopedRank srl(*this, last_rank());
            ck(cudaEventRecord(cur().done_ev, s));
        }
        {
            ScopedRank sr0(*this, 0);
            ck(cudaStreamWaitEvent(cur().stream, devs_.back().done_ev, 0));
            std::memcpy(h_dfl_tok_, toks.data(), toks.size() * sizeof(uint32_t));
            ck(cudaMemcpyAsync(dfl_tok_.p, h_dfl_tok_, toks.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, cur().stream));
            embed_gather(dfl_tok_.as<uint32_t>(), int(toks.size()), dfl_emb_0_.as<bf16>());
            ck(cudaEventRecord(cur().ready_ev, cur().stream));
            ck(cudaStreamSynchronize(cur().stream));
        }
        {
            ScopedRank srl(*this, last_rank());
            const size_t bytes = toks.size() * size_t(hp.n_embd) * sizeof(bf16);
            ck(cudaStreamWaitEvent(s, devs_[0].ready_ev, 0));
            if (devs_.back().dev == devs_[0].dev) {
                ck(cudaMemcpyAsync(out, dfl_emb_0_.p, bytes, cudaMemcpyDeviceToDevice, s));
            } else {
                ck(cudaMemcpyPeerAsync(out, devs_.back().dev, dfl_emb_0_.p, devs_[0].dev, bytes, s));
            }
        }
    };
}

Dflash2Drafter::HeadFn MuseEngine::dfl_head() {
    return [this](const bf16 * x, int n, float * logits, cudaStream_t s) {
        ScopedRank srl(*this, last_rank());
        const int H = int(hp.n_embd);
        if (head_.type == GGML_TQ3_4S) {
            tqllm_cuda::tq3_rotate(x, xf_.as<float>(), H, n, s);
            tqllm_cuda::tq3_matvec_f32_repacked(head_.p, xf_.as<float>(), logits,
                                                head_.rows, head_.cols, n, s);
            return;
        }
        const size_t V = size_t(hp.vocab_size);
        const int mc = std::max(1, head_.fmt->max_matvec_cols());
        for (int r = 0; r < n; r += mc) {
            const int nr = std::min(mc, n - r);
            prep_input(head_.fmt->basis(), x + size_t(r) * size_t(H), H, nr);
            head_.fmt->matvec_f32(head_, cur().xh.as<__half>(), logits + size_t(r) * V, nr, s);
        }
    };
}

MuseEngine::~MuseEngine() {
    cleanup_cuda();
}

void MuseEngine::cleanup_cuda() {
    int saved_dev = -1;
    const bool have_saved = (cudaGetDevice(&saved_dev) == cudaSuccess);

    if (drafter_ && !devs_.empty()) {
        (void) cudaSetDevice(devs_.back().dev);
        drafter_.reset();
    } else {
        drafter_.reset();
    }

    layer_.clear();
    kc_.clear();
    vc_.clear();
    kc_s_.clear();
    vc_s_.clear();
    out_norm_ = Buf{};
    tokens_ = Buf{};
    xf_ = Buf{};
    logits_ = Buf{};
    vlog_ = Buf{};
    amax_ = Buf{};
    amax_v_ = Buf{};
    amax_i_ = Buf{};
    verify_amax_ = Buf{};
    feat_ = Buf{};
    feat_recv_ = Buf{};
    dfl_tok_ = Buf{};
    dfl_emb_0_ = Buf{};
    mm_img_ = Buf{};
    mm_img_rows_ = 0;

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
    if (h_verify_amax_) {
        cudaFreeHost(h_verify_amax_);
        h_verify_amax_ = nullptr;
    }
    if (h_dfl_tok_) {
        cudaFreeHost(h_dfl_tok_);
        h_dfl_tok_ = nullptr;
    }

    for (auto & d : devs_) {
        (void) cudaSetDevice(d.dev);
        for (auto & kv : d.graphs) {
            if (kv.second) {
                cudaGraphExecDestroy(kv.second);
            }
        }
        d.graphs.clear();
        d.i8.reset();
        d.i8_sw = Buf{};
        d.feat_stage = Buf{};
        d.x = Buf{};
        d.norm = Buf{};
        d.qkvg = Buf{};
        d.q = Buf{};
        d.attn = Buf{};
        d.proj = Buf{};
        d.gate_up = Buf{};
        d.mlp = Buf{};
        d.xh = Buf{};
        d.gemm_w = Buf{};
        d.gemm_c = Buf{};
        d.part = Buf{};
        d.dpos = Buf{};
        d.pool.clear();
        if (d.ready_ev) {
            cudaEventDestroy(d.ready_ev);
            d.ready_ev = nullptr;
        }
        if (d.done_ev) {
            cudaEventDestroy(d.done_ev);
            d.done_ev = nullptr;
        }
        if (d.blas) {
            cublasDestroy(d.blas);
            d.blas = nullptr;
        }
        if (d.stream) {
            cudaStreamDestroy(d.stream);
            d.stream = nullptr;
        }
    }
    devs_.clear();

    if (have_saved && saved_dev >= 0) {
        (void) cudaSetDevice(saved_dev);
    }
    (void) cudaGetLastError();
}

const void * MuseEngine::put_raw(const void * h, size_t bytes) {
    Buf b(bytes);
    if (bytes) {
        ck(cudaMemcpyAsync(b.p, h, bytes, cudaMemcpyHostToDevice, cur().stream));
        ck(cudaStreamSynchronize(cur().stream));
    }
    const void * ptr = b.p;
    cur().pool.push_back(std::move(b));
    return ptr;
}

Upload MuseEngine::uploader() {
    return [this](const void * h, size_t bytes) -> const void * {
        return put_raw(h, bytes);
    };
}

Buf MuseEngine::upload_norm(const GgufFile & f, const std::string & name) {
    const auto & t = f.tensors.at(name);
    const std::vector<char> raw = f.read(t);
    uint64_t n = 1;
    for (uint64_t d : t.ne) {
        n *= d;
    }
    if (t.type == GGML_F32) {
        Buf b(n * sizeof(float));
        ck(cudaMemcpyAsync(b.p, raw.data(), b.n, cudaMemcpyHostToDevice, cur().stream));
        ck(cudaStreamSynchronize(cur().stream));
        return b;
    }
    std::vector<float> fl(n);
    dequantize_host(t.type, raw.data(), fl.data(), int64_t(n));
    Buf b(n * sizeof(float));
    ck(cudaMemcpyAsync(b.p, fl.data(), b.n, cudaMemcpyHostToDevice, cur().stream));
    ck(cudaStreamSynchronize(cur().stream));
    return b;
}

Mat MuseEngine::load_matrix_raw(uint32_t type, const std::vector<char> & raw, int rows, int cols, const std::string & name) {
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
    Mat m = wf->load(raw, rows, cols, uploader(), cur().stream);
    if (!m.fmt || !m.p) {
        throw std::runtime_error("muse: weight format " + std::string(wf->name()) + " returned null Mat for " + name);
    }
    return m;
}

Mat MuseEngine::load_matrix(const GgufFile & f, const std::string & name, int rows, int cols) {
    const auto & t = f.tensors.at(name);
    const std::vector<char> raw = f.read(t);
    return load_matrix_raw(t.type, raw, rows, cols, name);
}

Mat MuseEngine::load_embed(const GgufFile & f) {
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

void MuseEngine::load(const GgufFile & f) {
    const bool fused_qkv = muse_uses_fused_qkv(f, hp);
    const int H = int(hp.n_embd);
    const int HD = int(hp.n_embd_head_k);
    const int QD = int(hp.q_dim());
    const int KD = int(hp.kv_dim());
    const int FF = int(hp.n_ff);

    {
        ScopedRank sr0(*this, 0);
        embd_ = load_embed(f);
    }
    {
        ScopedRank srl(*this, last_rank());
        head_ = load_matrix(f, "output.weight", int(hp.vocab_size), H);
        tile_dense(head_, cur().stream);
        ck(cudaStreamSynchronize(cur().stream));
        out_norm_ = upload_norm(f, "output_norm.weight");
    }
    layer_.resize(hp.n_layer);

    for (uint32_t l = 0; l < hp.n_layer; ++l) {
        ScopedRank srl(*this, layer_rank_[l]);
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
                std::vector<char> rk(raw.begin() + ptrdiff_t(q_bytes), raw.begin() + ptrdiff_t(q_bytes + k_bytes));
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
    if (devs_.size() > 1) {
        kernels_tag_ += "/gpus:" + std::to_string(devs_.size());
    }
}

void MuseEngine::allocate() {
    const size_t H = hp.n_embd;
    const size_t QD = hp.q_dim();
    const size_t KD = hp.kv_dim();
    const size_t FF = hp.n_ff;
    const size_t qkvg_rows = 2u * QD + 2u * KD;
    const size_t gu_rows = 2u * FF;
    const int W = int(devs_.size());

    const uint32_t est_ring = (hp.n_embd_head_k == 128 && hp.n_swa > 0)
        ? muse_swa_ring_size(hp.n_swa, context_, 1024u)
        : context_;
    const size_t k_plane_per = (k_bits_ == 8) ? (size_t(hp.n_head_kv) * 136u)
        : (k_bits_ == 4 ? (size_t(hp.n_head_kv) * 72u) : (KD * 2u));
    const size_t v_plane_per = (v_bits_ == 8) ? (size_t(hp.n_head_kv) * 136u)
        : (v_bits_ == 4 ? (size_t(hp.n_head_kv) * 72u) : (KD * 2u));

    std::vector<size_t> rank_free(size_t(W), 0);
    std::vector<size_t> rank_kv_est(size_t(W), 0);
    std::map<int, int> dev_dup_count;
    for (const auto & d : devs_) ++dev_dup_count[d.dev];

    int min_target_rows = 2048;
    for (int r = 0; r < W; ++r) {
        ScopedRank sr(*this, r);
        size_t fb = 0, tb = 0;
        ck(cudaMemGetInfo(&fb, &tb));
        fb /= size_t(std::max(1, dev_dup_count[cur().dev]));
        rank_free[size_t(r)] = fb;

        size_t kv_est = 0;
        for (uint32_t l = cur().range.lo; l < cur().range.hi; ++l) {
            if (hp.is_swa(l)) {
                kv_est += size_t(est_ring) * KD * 4u;
            } else {
                kv_est += size_t(context_) * (k_plane_per + v_plane_per);
            }
        }
        rank_kv_est[size_t(r)] = kv_est;

        int tr = 128;
        if (fb > kv_est + (6ULL << 30)) {
            tr = 2048;
        } else if (fb > kv_est + (3ULL << 30)) {
            tr = 1024;
        } else if (fb > kv_est + (1536ULL << 20)) {
            tr = 512;
        } else if (fb > kv_est + (768ULL << 20)) {
            tr = 256;
        }
        min_target_rows = std::min(min_target_rows, tr);
    }
    if (hp.n_embd_head_k == 128 && hp.n_swa > 0 && context_ > 2u * hp.n_swa) {
        min_target_rows = std::min<int>(min_target_rows, std::max<int>(128, int(context_ / 2u)));
    }
    rows_ = std::max(1, std::min<int>(min_target_rows, int(context_)));

    const size_t R = size_t(rows_);
    const size_t max_in = std::max({H, QD, FF});
    const size_t max_out = std::max({H, qkvg_rows, gu_rows});

    ck(cudaMallocHost(reinterpret_cast<void **>(&h_pos_), sizeof(int)));
    ck(cudaMallocHost(reinterpret_cast<void **>(&h_tokens_), R * sizeof(uint32_t)));
    ck(cudaMallocHost(reinterpret_cast<void **>(&h_amax_), sizeof(uint32_t)));
    ck(cudaMallocHost(reinterpret_cast<void **>(&h_verify_amax_), size_t(kMaxVerifyN) * sizeof(uint32_t)));

    for (int r = 0; r < W; ++r) {
        ScopedRank sr(*this, r);
        DevCtx & D = cur();
        D.x = Buf(R * H * 2u);
        D.norm = Buf(R * H * 2u);
        D.qkvg = Buf(R * qkvg_rows * 2u);
        D.q = Buf(R * QD * 2u);
        D.attn = Buf(R * QD * 2u);
        D.proj = Buf(R * H * 2u);
        D.gate_up = Buf(R * gu_rows * 2u);
        D.mlp = Buf(R * FF * 2u);
        D.xh = Buf(R * max_in * sizeof(__half));
        D.dpos = Buf(sizeof(int));

        if (!D.local_tap_layers.empty()) {
            D.feat_stage = Buf(D.local_tap_layers.size() * R * H * sizeof(bf16));
        }

        if (r == 0) {
            tokens_ = Buf(R * sizeof(uint32_t));
        }
        if (r == W - 1) {
            if (head_.type == GGML_TQ3_4S) {
                xf_ = Buf(size_t(kMaxVerifyN) * H * sizeof(float));
            }
            logits_ = Buf(size_t(hp.vocab_size) * sizeof(float));
            vlog_ = Buf(size_t(kMaxVerifyN) * size_t(hp.vocab_size) * sizeof(float));
            amax_ = Buf(sizeof(uint32_t));
            amax_v_ = Buf(size_t(kMaxVerifyN) * size_t(mk::kArgmaxBlocks) * sizeof(float));
            amax_i_ = Buf(size_t(kMaxVerifyN) * size_t(mk::kArgmaxBlocks) * sizeof(uint32_t));
            verify_amax_ = Buf(size_t(kMaxVerifyN) * sizeof(uint32_t));
            if (drafter_) {
                feat_ = Buf(R * size_t(drafter_->features()) * sizeof(bf16));
                if (total_remote_taps_ > 0) {
                    feat_recv_ = Buf(size_t(total_remote_taps_) * R * H * sizeof(bf16));
                }
            }
        }

        const bool allow_full_dequant = (rank_free[size_t(r)] > rank_kv_est[size_t(r)] + (3ULL << 30));
        size_t need_gemm_elems = 0;
        auto consider_mat = [&](const Mat & m) {
            if (!m.fmt || !m.p) return;
            const int fused_cap = std::max(128, m.fmt->fused_gemm_cols());
            if (m.fmt->has_gemm() && rows_ <= fused_cap) return;
            if (rows_ <= m.fmt->max_matvec_cols()) return;
            const size_t full = size_t(m.rows) * size_t(m.cols);
            const bool sliceable = m.fmt->row_bytes(m.cols) > 0;
            const size_t cap = (allow_full_dequant || !sliceable)
                ? full
                : std::min<size_t>(full, size_t(8192) * size_t(m.cols));
            need_gemm_elems = std::max(need_gemm_elems, cap);
        };
        for (uint32_t l = D.range.lo; l < D.range.hi; ++l) {
            const auto & L = layer_[l];
            if (L.has_qkvg) consider_mat(L.qkvg);
            else { consider_mat(L.q); consider_mat(L.k); consider_mat(L.v); consider_mat(L.attn_gate); }
            consider_mat(L.o);
            if (L.has_gate_up) consider_mat(L.gate_up);
            else { consider_mat(L.ffn_gate); consider_mat(L.ffn_up); }
            consider_mat(L.ffn_down);
        }
        if (need_gemm_elems > 0) {
            D.gemm_w_elems = need_gemm_elems;
            D.gemm_w = Buf(D.gemm_w_elems * sizeof(__half));
            const bool use_i8 = tqllm_cuda::Int8Gemm::default_on() && tqllm_cuda::Int8Gemm::supported() && (max_out % 4 == 0);
            D.gemm_c = Buf(R * max_out * (use_i8 ? sizeof(int32_t) : sizeof(__half)));
            if (use_i8) {
                D.i8_min_n = 256;
                const size_t max_k = std::max<size_t>(size_t(H), size_t(FF));
                size_t max_rows_mat = max_out;
                for (uint32_t l = D.range.lo; l < D.range.hi; ++l) {
                    const auto & L = layer_[l];
                    auto upd = [&](const Mat & m) {
                        if (m.p) max_rows_mat = std::max<size_t>(max_rows_mat, size_t(m.rows));
                    };
                    if (L.has_qkvg) upd(L.qkvg);
                    else { upd(L.q); upd(L.k); upd(L.v); upd(L.attn_gate); }
                    upd(L.o);
                    if (L.has_gate_up) upd(L.gate_up);
                    else { upd(L.ffn_gate); upd(L.ffn_up); }
                    upd(L.ffn_down);
                }
                D.i8 = std::make_unique<tqllm_cuda::Int8Gemm>();
                D.i8->init(D.gemm_w_elems, R * max_k, int(max_rows_mat), int(R),
                           D.gemm_w.as<int8_t>(), nullptr, size_t(32) << 20);
                D.i8_sw = Buf(max_rows_mat * sizeof(float));
                if (r == 0) {
                    std::fprintf(stderr, "muse: INT8 Tensor-Core prefill GEMM enabled (min_n=%d, max_rows=%zu, rows=%zu)\n",
                                 D.i8_min_n, max_rows_mat, R);
                }
            }
        }

        if (hp.n_embd_head_k == 128) {
            const size_t p_floats = size_t(kMaxVerifyN) * size_t(hp.n_head) *
                                    size_t(mk::kAttnDecodeMaxSplits) * size_t(mk::kAttnDecodeSplitStride);
            D.part = Buf(p_floats * sizeof(float));
        } else {
            const int p_floats = tqllm_cuda::attention_gen256_partial_floats(int(hp.n_head), int(context_), rows_);
            D.part = Buf(size_t(p_floats) * sizeof(float));
        }
    }

    const uint32_t ring_pos = muse_swa_ring_size(hp.n_swa, context_, uint32_t(rows_));
    swa_ring_ = (hp.n_embd_head_k == 128 && hp.n_swa > 0 && ring_pos < context_) ? int(ring_pos) : 0;

    kc_.resize(hp.n_layer);
    vc_.resize(hp.n_layer);
    kc_s_.resize(hp.n_layer);
    vc_s_.resize(hp.n_layer);
    kv_total_bytes_ = 0;
    for (uint32_t l = 0; l < hp.n_layer; ++l) {
        ScopedRank srl(*this, layer_rank_[l]);
        const bool is_swa = hp.is_swa(l);
        const size_t pos_cap = (is_swa && swa_ring_ > 0) ? size_t(swa_ring_) : size_t(context_);
        if (!is_swa && (k_bits_ != 16 || v_bits_ != 16)) {
            kv_total_bytes_ += alloc_kv_plane(k_bits_, pos_cap, size_t(hp.n_head_kv), KD, kc_[l], kc_s_[l]);
            kv_total_bytes_ += alloc_kv_plane(v_bits_, pos_cap, size_t(hp.n_head_kv), KD, vc_[l], vc_s_[l]);
        } else {
            const size_t per = pos_cap * KD * 2u;
            kc_[l] = Buf(per);
            vc_[l] = Buf(per);
            kv_total_bytes_ += 2u * per;
        }
    }
    if (k_bits_ != 16 || v_bits_ != 16) {
        std::fprintf(stderr, "[muse] global NoPE KV %s/%s enabled: %u layers, ctx=%u, total_kv=%.3f GiB\n",
                     kv_bits_label(k_bits_), kv_bits_label(v_bits_), hp.global_layer_count(),
                     context_, double(kv_total_bytes_) / double(1ULL << 30));
    }

    for (int r = 0; r < W; ++r) {
        ScopedRank sr(*this, r);
        DevCtx & D = cur();
        if (D.gemm_w.p && D.gemm_c.p && D.gemm_w_elems >= 256u) {
            const float one = 1.0f;
            const float zero = 0.0f;
            cb(cublasGemmEx(D.blas, CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 16, &one,
                            D.gemm_w.p, CUDA_R_16F, 16, D.xh.p, CUDA_R_16F, 16, &zero,
                            D.gemm_c.p, CUDA_R_16F, 16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            ck(cudaStreamSynchronize(D.stream));
        }
    }
}

mk::PrepOut MuseEngine::layer_attn_prep_mode(uint32_t l) const {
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

mk::PrepOut MuseEngine::layer_ffn_prep_mode(uint32_t l) const {
    const auto & L = layer_[l];
    if (L.has_gate_up) {
        return prep_mode_for(L.gate_up);
    }
    if (L.ffn_gate.fmt->basis() == L.ffn_up.fmt->basis()) {
        return prep_mode_for(L.ffn_gate);
    }
    return mk::PrepOut::Bf16;
}

mk::PrepOut MuseEngine::head_prep_mode() const {
    if (head_.type == GGML_TQ3_4S) {
        return mk::PrepOut::Bf16;
    }
    return prep_mode_for(head_);
}

void MuseEngine::embed_gather(const uint32_t * dtok, int n, bf16 * out) {
    const int H = int(hp.n_embd);
    cudaStream_t s = cur().stream;
    switch (embd_.type) {
        case GGML_TQ3_4S: tqllm_cuda::embed_multi_tq3(embd_.p, dtok, n, out, H, s); break;
        case GGML_Q6_K: tqllm_cuda::embed_multi_q6k(embd_.p, dtok, n, out, H, s); break;
        case GGML_Q8_0: tqllm_cuda::embed_multi_q8_0(embd_.p, dtok, n, out, H, s); break;
        case GGML_Q4_K: tqllm_cuda::embed_multi_q4k(embd_.p, dtok, n, out, H, s); break;
        case GGML_Q3_K: tqllm_cuda::embed_multi_q3k(embd_.p, dtok, n, out, H, s); break;
        case GGML_Q5_K: tqllm_cuda::embed_multi_q5k(embd_.p, dtok, n, out, H, s); break;
        case GGML_IQ3_S: tqllm_cuda::embed_multi_iq3s(embd_.p, dtok, n, out, H, s); break;
        case GGML_IQ4_XS: tqllm_cuda::embed_multi_iq4xs(embd_.p, dtok, n, out, H, s); break;
        case GGML_BF16: tqllm_cuda::embed_multi_bf16(embd_.p, dtok, n, out, H, s); break;
        default:
            throw std::runtime_error("muse: unsupported embedding table type " + std::to_string(embd_.type));
    }
}

void MuseEngine::prep_input(Basis b, const bf16 * x, int cols, int n) {
    __half * xh = cur().xh.as<__half>();
    cudaStream_t s = cur().stream;
    switch (b) {
        case Basis::Plain:
            mk::bf16_to_f16(x, xh, size_t(n) * size_t(cols), s);
            break;
        case Basis::Tq3Rot32:
            tqllm_cuda::tq3_rotate_h(x, xh, cols, n, s);
            break;
        case Basis::Tq4Rot128:
            tqllm_cuda::tq4_rotate_h(x, xh, cols, n, s);
            break;
    }
}

void MuseEngine::gemm_dequant_cublas(const Mat & m, const __half * xh, bf16 * output, int n) {
    DevCtx & D = cur();
    if (D.i8 && n >= D.i8_min_n && m.fmt->has_dequant_i8() && (m.cols % 4 == 0) && (m.rows % 4 == 0)) {
        const size_t full = size_t(m.rows) * size_t(m.cols);
        int32_t * c32 = D.gemm_c.as<int32_t>();
        float * sw = D.i8_sw.as<float>();
        D.i8->quant_x(xh, m.cols, n, m.cols, D.stream);
        if (full <= D.gemm_w_elems) {
            m.fmt->dequant_i8(m, D.i8->w8(), sw, D.stream);
            D.i8->gemm_prequant(m.rows, m.cols, n, c32, m.rows, D.stream);
            tqllm_cuda::int8_i32_to_bf16_scaled(c32, output, n, m.rows, sw, D.i8->sx(), D.stream);
            return;
        }
        const size_t rb = m.fmt->row_bytes(m.cols);
        const size_t arb = m.fmt->aux_row_bytes(m.cols);
        const int step = int(D.gemm_w_elems / size_t(m.cols)) & ~3;
        if (rb > 0 && step >= 4) {
            for (int r0 = 0; r0 < m.rows; r0 += step) {
                const int nr = std::min(step, m.rows - r0);
                Mat sub = m;
                sub.rows = nr;
                sub.p = static_cast<const uint8_t *>(m.p) + size_t(r0) * rb;
                if (m.aux && arb > 0) {
                    sub.aux = static_cast<const uint8_t *>(m.aux) + size_t(r0) * arb;
                }
                m.fmt->dequant_i8(sub, D.i8->w8(), sw + r0, D.stream);
                D.i8->gemm_prequant(nr, m.cols, n, c32 + r0, m.rows, D.stream);
            }
            tqllm_cuda::int8_i32_to_bf16_scaled(c32, output, n, m.rows, sw, D.i8->sx(), D.stream);
            return;
        }
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    __half * w_buf = D.gemm_w.as<__half>();
    __half * c_buf = D.gemm_c.as<__half>();
    const size_t full = size_t(m.rows) * size_t(m.cols);
    if (full <= D.gemm_w_elems) {
        m.fmt->dequant_h(m, w_buf, D.stream);
        cb(cublasGemmEx(D.blas, CUBLAS_OP_T, CUBLAS_OP_N, m.rows, n, m.cols, &alpha, w_buf, CUDA_R_16F, m.cols,
                        xh, CUDA_R_16F, m.cols, &beta, c_buf, CUDA_R_16F, m.rows,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        mk::f16_to_bf16(c_buf, output, size_t(n) * size_t(m.rows), D.stream);
        return;
    }
    const size_t rb = m.fmt->row_bytes(m.cols);
    const size_t arb = m.fmt->aux_row_bytes(m.cols);
    const int step = int(D.gemm_w_elems / size_t(m.cols));
    if (rb == 0 || step < 1) {
        const int mc = m.fmt->max_batch_cols();
        for (int c0 = 0; c0 < n; c0 += mc) {
            m.fmt->matvec(m, xh + size_t(c0) * size_t(m.cols), output + size_t(c0) * size_t(m.rows),
                          std::min(mc, n - c0), D.stream);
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
        m.fmt->dequant_h(sub, w_buf, D.stream);
        cb(cublasGemmEx(D.blas, CUBLAS_OP_T, CUBLAS_OP_N, nr, n, m.cols, &alpha, w_buf, CUDA_R_16F, m.cols,
                        xh, CUDA_R_16F, m.cols, &beta, c_buf + r0, CUDA_R_16F, m.rows,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    mk::f16_to_bf16(c_buf, output, size_t(n) * size_t(m.rows), D.stream);
}

void MuseEngine::linear_prepared(const Mat & m, const bf16 * fallback_in, bf16 * output, int n, mk::PrepOut prepared_mode) {
    DevCtx & D = cur();
    if (prepared_mode == mk::PrepOut::Bf16) {
        prep_input(m.fmt->basis(), fallback_in, m.cols, n);
    }
    const __half * xh = D.xh.as<__half>();
    if (n <= m.fmt->max_matvec_cols()) {
        m.fmt->matvec(m, xh, output, n, D.stream);
        return;
    }
    const int fused_cap = std::max(128, m.fmt->fused_gemm_cols());
    if ((n <= fused_cap || !D.gemm_w.p) && m.fmt->has_gemm() && m.fmt->gemm(m, xh, output, n, D.stream)) {
        return;
    }
    if (n <= m.fmt->max_batch_cols() || !D.gemm_w.p) {
        const int mc = m.fmt->max_batch_cols();
        for (int c0 = 0; c0 < n; c0 += mc) {
            m.fmt->matvec(m, xh + size_t(c0) * size_t(m.cols), output + size_t(c0) * size_t(m.rows),
                          std::min(mc, n - c0), D.stream);
        }
        return;
    }
    gemm_dequant_cublas(m, xh, output, n);
}

void MuseEngine::linear(const Mat & m, const bf16 * input, bf16 * output, int n,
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

void MuseEngine::linear_head_prepared(const bf16 * last_bf16, mk::PrepOut mode) {
    const int H = int(hp.n_embd);
    DevCtx & D = cur();
    if (head_.type == GGML_TQ3_4S) {
        tqllm_cuda::tq3_rotate(last_bf16, xf_.as<float>(), H, 1, D.stream);
        tqllm_cuda::tq3_matvec_f32_repacked(head_.p, xf_.as<float>(), logits_.as<float>(),
                                            head_.rows, head_.cols, 1, D.stream);
        return;
    }
    if (mode == mk::PrepOut::Bf16) {
        prep_input(head_.fmt->basis(), last_bf16, H, 1);
    }
    head_.fmt->matvec_f32(head_, D.xh.as<__half>(), logits_.as<float>(), 1, D.stream);
}

void MuseEngine::linear_head_verify_prepared(const bf16 * rows_bf16, mk::PrepOut mode, int n) {
    const int H = int(hp.n_embd);
    const size_t V = size_t(hp.vocab_size);
    DevCtx & D = cur();
    if (head_.type == GGML_TQ3_4S) {
        tqllm_cuda::tq3_rotate(rows_bf16, xf_.as<float>(), H, n, D.stream);
        tqllm_cuda::tq3_matvec_f32_repacked(head_.p, xf_.as<float>(), vlog_.as<float>(),
                                            head_.rows, head_.cols, n, D.stream);
        return;
    }
    if (mode == mk::PrepOut::Bf16) {
        prep_input(head_.fmt->basis(), rows_bf16, H, n);
    }
    const int mc = std::max(1, head_.fmt->max_matvec_cols());
    for (int r = 0; r < n; r += mc) {
        const int nr_cols = std::min(mc, n - r);
        head_.fmt->matvec_f32(head_, D.xh.as<__half>() + size_t(r) * size_t(H),
                              vlog_.as<float>() + size_t(r) * V, nr_cols, D.stream);
    }
}

void MuseEngine::forward_rank_body(int r, int n, int seq_hint, bool head, bool all_rows, uint32_t pos) {
    DevCtx & D = cur();
    const uint32_t l_beg = D.range.lo;
    const uint32_t l_end = D.range.hi;
    const bool is_last_rank = (r == last_rank());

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

    bf16 * x = D.x.as<bf16>();
    bf16 * nr = D.norm.as<bf16>();
    bf16 * qkvg = D.qkvg.as<bf16>();
    bf16 * q = D.q.as<bf16>();
    bf16 * at = D.attn.as<bf16>();
    bf16 * pr = D.proj.as<bf16>();
    bf16 * gu = D.gate_up.as<bf16>();
    bf16 * mlp = D.mlp.as<bf16>();
    const int * dp = D.dpos.as<int>();

    if (r == 0) {
        embed_gather(tokens_.as<uint32_t>(), n, x);
        const bool has_images = has_active_images_in_range(pos, n);

        if (hp.n_layer == 0) {
            mk::rms_scaleless(x, x, n, H, hp.f_norm_rms_eps, D.stream);
            if (has_images) {
                apply_chunk_images(pos, n, x);
            }
            if (!head) {
                return;
            }
            const mk::PrepOut h_mode = head_prep_mode();
            void * h_out = (h_mode == mk::PrepOut::Bf16) ? static_cast<void *>(nr) : D.xh.p;
            if (all_rows) {
                mk::rms_centered_prep(x, out_norm_.as<float>(), h_out,
                                      n, H, hp.f_norm_rms_eps, 0.0f, h_mode, D.stream);
                linear_head_verify_prepared(nr, h_mode, n);
                mk::logit_scale_softcap_argmax_rows(vlog_.as<float>(), n, hp.vocab_size, hp.f_logit_scale,
                                                    hp.f_final_logit_softcapping, amax_v_.as<float>(),
                                                    amax_i_.as<uint32_t>(), verify_amax_.as<uint32_t>(), D.stream);
                ck(cudaMemcpyAsync(logits_.p, vlog_.as<float>() + size_t(n - 1) * size_t(hp.vocab_size),
                                   size_t(hp.vocab_size) * sizeof(float), cudaMemcpyDeviceToDevice, D.stream));
                return;
            }
            mk::rms_centered_prep(x + size_t(n - 1) * size_t(H), out_norm_.as<float>(), h_out,
                                  1, H, hp.f_norm_rms_eps, 0.0f, h_mode, D.stream);
            linear_head_prepared(nr, h_mode);
            mk::logit_scale_softcap_argmax(logits_.as<float>(), hp.vocab_size, hp.f_logit_scale,
                                           hp.f_final_logit_softcapping, amax_v_.as<float>(),
                                           amax_i_.as<uint32_t>(), amax_.as<uint32_t>(), D.stream);
            return;
        }
    }

    mk::PrepOut attn_mode = layer_attn_prep_mode(l_beg);
    void * pre_out = (attn_mode == mk::PrepOut::Bf16) ? static_cast<void *>(nr) : D.xh.p;
    if (r == 0) {
        if (has_active_images_in_range(pos, n)) {
            mk::rms_scaleless(x, x, n, H, hp.f_norm_rms_eps, D.stream);
            apply_chunk_images(pos, n, x);
            mk::rms_centered_prep(x, layer_[0].attn_norm.as<float>(), pre_out,
                                  n, H, hp.f_norm_rms_eps, norm_offset, attn_mode, D.stream);
        } else {
            mk::rms_scaleless_and_prenorm(x, layer_[0].attn_norm.as<float>(), pre_out,
                                          n, H, hp.f_norm_rms_eps, norm_offset, attn_mode, D.stream);
        }
    } else {
        mk::rms_centered_prep(x, layer_[l_beg].attn_norm.as<float>(), pre_out,
                              n, H, hp.f_norm_rms_eps, norm_offset, attn_mode, D.stream);
    }

    const mk::PrepOut final_head_mode = head_prep_mode();

    for (uint32_t l = l_beg; l < l_end; ++l) {
        const auto & L = layer_[l];
        const bool is_swa = hp.is_swa(l);
        const int ring = is_swa ? swa_ring_ : 0;
        const int window = is_swa ? int(hp.n_swa) : 0;
        const float theta = is_swa ? hp.layer_rope_base(l) : 0.0f;
        const bool quant_kv = !is_swa && (k_bits_ != 16 || v_bits_ != 16);
        bf16 * kc = kc_[l].as<bf16>();
        bf16 * vc = vc_[l].as<bf16>();
        __half * kc_s = quant_kv ? kc_s_[l].as<__half>() : nullptr;
        __half * vc_s = quant_kv ? vc_s_[l].as<__half>() : nullptr;

        const bf16 * gate_ptr = nullptr;
        size_t gate_stride = size_t(QD);

        if (L.has_qkvg) {
            linear_prepared(L.qkvg, nr, qkvg, n, attn_mode);
            if (quant_kv) {
                mk::prep_qkv_quant(qkvg, qkvg_stride,
                                   qkvg + QD, qkvg_stride,
                                   qkvg + QD + KD, qkvg_stride,
                                   L.q_norm.as<float>(), L.k_norm.as<float>(),
                                   q, kc_[l].p, vc_[l].p, kc_s, vc_s,
                                   k_bits_, v_bits_, n, NH, NKV, HD, hp.f_norm_rms_eps, dp, D.stream);
            } else {
                mk::prep_qkv(qkvg, qkvg_stride,
                             qkvg + QD, qkvg_stride,
                             qkvg + QD + KD, qkvg_stride,
                             L.q_norm.as<float>(), L.k_norm.as<float>(),
                             q, kc, vc, n, NH, NKV, HD, rot_dim, hp.f_norm_rms_eps,
                             dp, is_swa, theta, hp.interleaved_rope, ring, D.stream);
            }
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
            if (quant_kv) {
                mk::prep_qkv_quant(q_raw, size_t(QD),
                                   k_raw, size_t(KD),
                                   v_raw, size_t(KD),
                                   L.q_norm.as<float>(), L.k_norm.as<float>(),
                                   q, kc_[l].p, vc_[l].p, kc_s, vc_s,
                                   k_bits_, v_bits_, n, NH, NKV, HD, hp.f_norm_rms_eps, dp, D.stream);
            } else {
                mk::prep_qkv(q_raw, size_t(QD),
                             k_raw, size_t(KD),
                             v_raw, size_t(KD),
                             L.q_norm.as<float>(), L.k_norm.as<float>(),
                             q, kc, vc, n, NH, NKV, HD, rot_dim, hp.f_norm_rms_eps,
                             dp, is_swa, theta, hp.interleaved_rope, ring, D.stream);
            }
            gate_ptr = ag_raw;
            gate_stride = size_t(QD);
        }

        if (HD == 128) {
            const mk::PrepOut o_mode = prep_mode_for(L.o);
            void * o_in = (o_mode == mk::PrepOut::Bf16) ? static_cast<void *>(at) : D.xh.p;
            if (quant_kv) {
                mk::attention_hd128_gated_quant(q, kc_[l].p, vc_[l].p, kc_s, vc_s, k_bits_, v_bits_,
                                                gate_ptr, gate_stride, o_in, D.part.as<float>(),
                                                dp, n, seq_hint, NH, NKV, scale, o_mode, D.stream);
            } else {
                mk::attention_hd128_gated(q, kc, vc, gate_ptr, gate_stride, o_in, D.part.as<float>(),
                                          dp, n, seq_hint, NH, NKV, scale, window, ring, o_mode, D.stream);
            }
            linear_prepared(L.o, at, pr, n, o_mode);
        } else {
            tqllm_cuda::attention_gen256(q, kc, vc, at, D.part.as<float>(), dp, n, seq_hint,
                                         NH, NKV, scale, true, D.stream);
            mk::attn_sigmoid_gate(at, gate_ptr, at, size_t(n) * size_t(QD), D.stream);
            linear_prepared(L.o, at, pr, n, mk::PrepOut::Bf16);
        }

        const mk::PrepOut ffn_mode = layer_ffn_prep_mode(l);
        void * ffn_in = (ffn_mode == mk::PrepOut::Bf16) ? static_cast<void *>(nr) : D.xh.p;
        mk::post_resid_prenorm_prep(pr, L.attn_post_norm.as<float>(), hp.f_post_norm_eps, norm_offset,
                                    x, L.ffn_norm.as<float>(), hp.f_norm_rms_eps, norm_offset,
                                    ffn_in, n, H, ffn_mode, D.stream);

        const mk::PrepOut down_mode = prep_mode_for(L.ffn_down);
        void * down_in = (down_mode == mk::PrepOut::Bf16) ? static_cast<void *>(mlp) : D.xh.p;

        if (L.has_gate_up) {
            linear_prepared(L.gate_up, nr, gu, n, ffn_mode);
            mk::swiglu_prep(gu, gu + FF, size_t(2 * FF), down_in, n, FF, down_mode, D.stream);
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
            mk::swiglu_prep(g_raw, u_raw, size_t(FF), down_in, n, FF, down_mode, D.stream);
        }

        linear_prepared(L.ffn_down, mlp, pr, n, down_mode);

        if (l + 1u < l_end) {
            attn_mode = layer_attn_prep_mode(l + 1u);
            void * next_in = (attn_mode == mk::PrepOut::Bf16) ? static_cast<void *>(nr) : D.xh.p;
            mk::post_resid_prenorm_prep(pr, L.ffn_post_norm.as<float>(), hp.f_post_norm_eps, norm_offset,
                                        x, layer_[l + 1u].attn_norm.as<float>(), hp.f_norm_rms_eps, norm_offset,
                                        next_in, n, H, attn_mode, D.stream);
        } else if (is_last_rank && head && (all_rows || n == 1)) {
            void * head_in = (final_head_mode == mk::PrepOut::Bf16) ? static_cast<void *>(nr) : D.xh.p;
            mk::post_resid_prenorm_prep(pr, L.ffn_post_norm.as<float>(), hp.f_post_norm_eps, norm_offset,
                                        x, out_norm_.as<float>(), hp.f_norm_rms_eps, 0.0f,
                                        head_in, n, H, final_head_mode, D.stream);
        } else {
            mk::post_resid_prenorm_prep(pr, L.ffn_post_norm.as<float>(), hp.f_post_norm_eps, norm_offset,
                                        x, nullptr, 0.0f, 0.0f, nullptr, n, H, mk::PrepOut::Bf16, D.stream);
        }
        if (drafter_ && feat_slot_[l] >= 0) {
            if (is_last_rank) {
                const size_t F = size_t(drafter_->features());
                ck(cudaMemcpy2DAsync(feat_.as<bf16>() + size_t(feat_slot_[l]) * size_t(H),
                                     F * sizeof(bf16),
                                     x, size_t(H) * sizeof(bf16),
                                     size_t(H) * sizeof(bf16), size_t(n),
                                     cudaMemcpyDeviceToDevice, D.stream));
            } else {
                const int lt = layer_local_tap_[l];
                ck(cudaMemcpyAsync(D.feat_stage.as<bf16>() + size_t(lt) * size_t(rows_) * size_t(H),
                                   x, size_t(n) * size_t(H) * sizeof(bf16),
                                   cudaMemcpyDeviceToDevice, D.stream));
            }
        }
    }

    if (!is_last_rank || !head) {
        return;
    }
    if (all_rows) {
        linear_head_verify_prepared(nr, final_head_mode, n);
        mk::logit_scale_softcap_argmax_rows(vlog_.as<float>(), n, hp.vocab_size, hp.f_logit_scale,
                                            hp.f_final_logit_softcapping, amax_v_.as<float>(),
                                            amax_i_.as<uint32_t>(), verify_amax_.as<uint32_t>(), D.stream);
        ck(cudaMemcpyAsync(logits_.p, vlog_.as<float>() + size_t(n - 1) * size_t(hp.vocab_size),
                           size_t(hp.vocab_size) * sizeof(float), cudaMemcpyDeviceToDevice, D.stream));
        return;
    }
    if (n > 1) {
        void * head_in = (final_head_mode == mk::PrepOut::Bf16) ? static_cast<void *>(nr) : D.xh.p;
        mk::rms_centered_prep(x + size_t(n - 1) * size_t(H), out_norm_.as<float>(), head_in,
                              1, H, hp.f_norm_rms_eps, 0.0f, final_head_mode, D.stream);
    }
    linear_head_prepared(nr, final_head_mode);
    mk::logit_scale_softcap_argmax(logits_.as<float>(), hp.vocab_size, hp.f_logit_scale,
                                   hp.f_final_logit_softcapping, amax_v_.as<float>(),
                                   amax_i_.as<uint32_t>(), amax_.as<uint32_t>(), D.stream);
}

void MuseEngine::forward(const uint32_t * ids, int n, uint32_t pos, bool head, bool all_rows) {
    if (n < 1 || n > rows_ || uint64_t(pos) + uint64_t(n) > context_) {
        throw std::runtime_error("muse: token block outside the context");
    }
    for (int i = 0; i < n; ++i) {
        if (ids[i] >= hp.vocab_size) {
            throw std::runtime_error("muse: token id outside the vocabulary");
        }
    }

    if (host_stage_busy_) {
        synchronize();
    }

    const int W = int(devs_.size());
    *h_pos_ = int(pos);
    std::memcpy(h_tokens_, ids, size_t(n) * sizeof(uint32_t));
    for (int r = 0; r < W; ++r) {
        ScopedRank sr(*this, r);
        ck(cudaMemcpyAsync(cur().dpos.p, h_pos_, sizeof(int), cudaMemcpyHostToDevice, cur().stream));
        if (r == 0) {
            ck(cudaMemcpyAsync(tokens_.p, h_tokens_, size_t(n) * sizeof(uint32_t), cudaMemcpyHostToDevice, cur().stream));
        }
    }
    host_stage_busy_ = true;

    const int seq_max = int(pos) + n;
    const bool graph_eligible = head && !has_active_images_in_range(pos, n) &&
        ((n == 1 && !all_rows) || (all_rows && n >= 1 && n <= kMaxVerifyN));
    const std::pair<int, int> warm_key{n, all_rows ? 1 : 0};
    const bool do_warm = graph_eligible && (warmed_graphs_.find(warm_key) == warmed_graphs_.end());
    const int bucket = std::min<int>(
        int(context_),
        ((seq_max + kGraphBucketStep - 1) / kGraphBucketStep) * kGraphBucketStep);
    const std::tuple<int, int, int> gkey{n, all_rows ? 1 : 0, bucket};

    for (int r = 0; r < W; ++r) {
        if (r > 0) {
            copy_rank_to_rank(r - 1, devs_[size_t(r - 1)].x.p, r, devs_[size_t(r)].x.p,
                              size_t(n) * size_t(hp.n_embd) * sizeof(bf16));
        }
        ScopedRank sr(*this, r);
        const bool rank_head = head && (r == W - 1);
        if (graph_eligible && !do_warm) {
            auto it = cur().graphs.find(gkey);
            if (it == cur().graphs.end()) {
                size_t free_b = 0;
                size_t total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > (256ULL << 20)) {
                    cudaGraph_t g = nullptr;
                    cudaGraphExec_t ge = nullptr;
                    if (cudaStreamBeginCapture(cur().stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        forward_rank_body(r, n, bucket, rank_head, all_rows, pos);
                        if (cudaStreamEndCapture(cur().stream, &g) == cudaSuccess && g) {
                            if (cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0) == cudaSuccess && ge) {
                                it = cur().graphs.emplace(gkey, ge).first;
                            }
                            cudaGraphDestroy(g);
                        } else {
                            (void) cudaGetLastError();
                        }
                    } else {
                        (void) cudaGetLastError();
                    }
                }
            }
            if (it != cur().graphs.end()) {
                ck(cudaGraphLaunch(it->second, cur().stream));
                continue;
            }
        }
        forward_rank_body(r, n, seq_max, rank_head, all_rows, pos);
    }

    if (do_warm) {
        warmed_graphs_.insert(warm_key);
        if (n == 1 && !all_rows) {
            decode_warmed_ = true;
        }
    }
    if (drafter_) {
        if (W > 1 && total_remote_taps_ > 0) {
            gather_remote_dflash_features(n);
        }
        feat_rows_ = n;
    }
}

void MuseEngine::run(const uint32_t * ids, int n, uint32_t pos, bool head) {
    for (int i = 0; i < n; i += rows_) {
        const int m = std::min(rows_, n - i);
        forward(ids + i, m, pos + uint32_t(i), head && (i + m == n), false);
    }
}

uint32_t MuseEngine::read_greedy_amax() {
    {
        ScopedRank srl(*this, last_rank());
        ck(cudaMemcpyAsync(h_amax_, amax_.p, sizeof(uint32_t), cudaMemcpyDeviceToHost, cur().stream));
    }
    synchronize();
    return *h_amax_;
}

uint32_t MuseEngine::pick(const std::vector<uint32_t> & recent) {
    if (sp_.temperature <= 0.0f && !sp_.penalized()) {
        return read_greedy_amax();
    }
    std::vector<float> h(hp.vocab_size);
    {
        ScopedRank srl(*this, last_rank());
        ck(cudaMemcpyAsync(h.data(), logits_.p, h.size() * sizeof(float), cudaMemcpyDeviceToHost, cur().stream));
    }
    synchronize();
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

uint32_t MuseEngine::step(uint32_t id, uint32_t pos, bool sample, float *) {
    forward(&id, 1, pos, sample, false);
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

bool MuseEngine::prefill_state(const std::vector<uint32_t> & tokens, uint32_t pos) {
    if (tokens.empty()) {
        return true;
    }
    if (uint64_t(pos) + tokens.size() > context_) {
        throw std::runtime_error("muse: prefill_state sequence exceeds context");
    }
    if (cached_.size() > pos) {
        cached_.resize(pos);
    }
    run(tokens.data(), int(tokens.size()), pos, false);
    if (cached_.size() == pos) {
        cached_.insert(cached_.end(), tokens.begin(), tokens.end());
    }
    return true;
}

void MuseEngine::set_sampling(float t, float top_p, int top_k, uint64_t seed, float presence) {
    sp_.temperature = t;
    sp_.top_p = top_p;
    sp_.top_k = top_k;
    sp_.presence = presence;
    sp_.seed = seed;
    rng_.seed(seed ? seed : std::random_device{}());
}

void MuseEngine::set_penalties(float repeat, float frequency) {
    sp_.repeat = repeat;
    sp_.frequency = frequency;
}

uint32_t MuseEngine::prefix_reuse(int, const std::vector<uint32_t> & p) const {
    if (swa_ring_ > 0 || !mm_pending_.empty() || drafter_) {
        return 0;
    }
    size_t i = 0;
    while (i < cached_.size() && i + 1 < p.size() && cached_[i] == p[i]) {
        ++i;
    }
    return uint32_t(i);
}

void MuseEngine::spec_begin(const std::vector<uint32_t> & prompt, uint32_t count, int) {
    if (prompt.empty()) {
        throw std::runtime_error("muse: empty prompt");
    }
    if (prompt.size() + 1 >= context_) {
        throw std::runtime_error("muse: prompt fills the context");
    }
    const auto t0 = std::chrono::steady_clock::now();
    const bool had_images = !mm_pending_.empty();
    const uint32_t keep = prefix_reuse(0, prompt);
    cached_.resize(keep);
    const int n_pref = int(prompt.size() - keep);
    if (drafter_) {
        for (int i = 0; i < n_pref; i += rows_) {
            const int m = std::min(rows_, n_pref - i);
            forward(prompt.data() + keep + i, m, keep + uint32_t(i), i + m == n_pref, false);
            {
                ScopedRank srl(*this, last_rank());
                drafter_->inject(feat_.as<bf16>(), m, keep + uint32_t(i));
            }
        }
    } else {
        run(prompt.data() + keep, n_pref, keep, true);
    }
    if (had_images) {
        cached_.clear();
        mm_pending_.clear();
    } else {
        cached_.insert(cached_.end(), prompt.begin() + keep, prompt.end());
    }
    gen_ = Gen{};
    gen_.count = count;
    gen_.pos = uint32_t(prompt.size());
    gen_.done = (count == 0);
    gen_.tok = pick({});
    gen_.t1 = std::chrono::steady_clock::now();
    gen_.prefill_us = uint64_t(std::chrono::duration<double, std::micro>(gen_.t1 - t0).count());
}

bool MuseEngine::spec_advance() {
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
    if (drafter_ && max_drafts_ > 0 && sp_.temperature <= 0.0f && !sp_.penalized()) {
        const uint32_t remain_ctx = (context_ > gen_.pos + 1u) ? (context_ - gen_.pos - 1u) : 0u;
        const uint32_t remain_cnt = (gen_.count > gen_.out.size()) ? uint32_t(gen_.count - gen_.out.size()) : 0u;
        const int want = std::min<int>({max_drafts_, drafter_->block() - 1,
                                        int(std::min(remain_ctx, remain_cnt)) - 1});
        if (want > 0) {
            std::vector<uint32_t> drafts;
            {
                ScopedRank srl(*this, last_rank());
                drafts = drafter_->draft(gen_.tok, gen_.pos, want, dfl_embed(), dfl_head());
            }
            if (!drafts.empty()) {
                std::vector<uint32_t> block;
                block.reserve(1 + drafts.size());
                block.push_back(gen_.tok);
                block.insert(block.end(), drafts.begin(), drafts.end());
                uint32_t next[kMaxVerifyN]{};
                verify(block.data(), int(block.size()), gen_.pos, next);
                int a = 0;
                while (a < int(drafts.size()) && next[a] == drafts[a]) {
                    ++a;
                }
                const int n_commit = 1 + a;
                {
                    ScopedRank srl(*this, last_rank());
                    drafter_->inject(feat_.as<bf16>(), n_commit, gen_.pos);
                }
                if (cached_.size() > gen_.pos + size_t(n_commit)) {
                    cached_.resize(gen_.pos + size_t(n_commit));
                }
                gen_.draft_proposed += uint64_t(drafts.size());
                gen_.draft_accepted += uint64_t(a);
                ++gen_.steps;
                for (int j = 0; j < a; ++j) {
                    if (tok_.is_eog(drafts[j]) && !ignore_eos_) {
                        gen_.tok = drafts[j];
                        gen_.pos += uint32_t(1 + j);
                        gen_.done = true;
                        return false;
                    }
                    gen_.out.push_back(drafts[j]);
                    if (gen_.out.size() >= gen_.count) {
                        gen_.tok = drafts[j];
                        gen_.pos += uint32_t(1 + j);
                        gen_.done = true;
                        return false;
                    }
                }
                gen_.pos += uint32_t(n_commit);
                gen_.tok = next[a];
                return true;
            }
        }
    }
    forward(&gen_.tok, 1, gen_.pos, true, false);
    if (drafter_) {
        ScopedRank srl(*this, last_rank());
        drafter_->inject(feat_.as<bf16>(), 1, gen_.pos);
    }
    if (cached_.size() == gen_.pos) {
        cached_.push_back(gen_.tok);
    }
    ++gen_.pos;
    gen_.tok = pick(gen_.out);
    ++gen_.steps;
    return true;
}

std::vector<uint32_t> MuseEngine::spec_finish(uint64_t * stats) {
    if (stats) {
        stats[0] = gen_.steps;
        stats[1] = gen_.draft_proposed;
        stats[2] = gen_.draft_accepted;
        stats[3] = uint64_t(std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - gen_.t1).count());
        stats[4] = gen_.prefill_us;
    }
    auto out = std::move(gen_.out);
    gen_ = Gen{};
    return out;
}

void MuseEngine::verify(const uint32_t * t, int n, uint32_t pos, uint32_t * next) {
    if (n == 0) {
        return;
    }
    if (n < 0 || n > kMaxVerifyN) {
        throw std::invalid_argument("muse: verify requires 1..16 tokens");
    }
    forward(t, n, pos, true, true);
    if (cached_.size() > pos) {
        cached_.resize(pos);
    }
    if (cached_.size() == pos) {
        cached_.insert(cached_.end(), t, t + n);
    }
    {
        ScopedRank srl(*this, last_rank());
        ck(cudaMemcpyAsync(h_verify_amax_, verify_amax_.p, size_t(n) * sizeof(uint32_t),
                           cudaMemcpyDeviceToHost, cur().stream));
    }
    synchronize();
    if (next) {
        std::memcpy(next, h_verify_amax_, size_t(n) * sizeof(uint32_t));
    }
}

void MuseEngine::synchronize() {
    for (int r = 0; r < int(devs_.size()); ++r) {
        ScopedRank sr(*this, r);
        ck(cudaStreamSynchronize(cur().stream));
    }
    host_stage_busy_ = false;
}

size_t MuseEngine::kv_token_bytes() const {
    return (context_ > 0 && kv_total_bytes_ > 0) ? (kv_total_bytes_ / size_t(context_)) : 0u;
}

#ifndef TQLLM_MUSE_HAS_INPUT
void MuseEngine::set_prompt_images(const std::vector<PromptImage> & images) {
    if (!images.empty()) {
        throw std::runtime_error("muse: vision input not wired in this build");
    }
}

uint32_t MuseEngine::prefix_reuse(int s, const std::vector<uint32_t> & p,
                                  const std::vector<PromptImage> & images) const {
    return images.empty() ? prefix_reuse(s, p) : 0u;
}

bool MuseEngine::share_kept(const std::vector<uint32_t> & p, const std::vector<PromptImage> & images) {
    return images.empty() ? Engine::share_kept(p, images) : false;
}

bool MuseEngine::has_active_images_in_range(uint32_t, int) const {
    return false;
}

void MuseEngine::apply_chunk_images(uint32_t, int, bf16 *) {}
#endif

}  // namespace muse_detail

std::unique_ptr<Engine> make_muse_engine(const std::string & path, const std::string & tokenizer, uint32_t context,
                                         const std::string & draft, const std::string & kv_format,
                                         bool split_layers, const std::vector<uint32_t> & split_at) {
    return std::make_unique<muse_detail::MuseEngine>(path, tokenizer, context, draft, kv_format, split_layers, split_at);
}

std::unique_ptr<Engine> make_muse_engine_gguf(const GgufFile & f, const std::string & tokenizer, uint32_t context,
                                              const std::string & draft, const std::string & kv_format,
                                              bool split_layers, const std::vector<uint32_t> & split_at,
                                              const std::vector<int> & device_override) {
    return std::make_unique<muse_detail::MuseEngine>(f, tokenizer, context, draft, kv_format,
                                                     split_layers, split_at, device_override);
}

}  // namespace tqllm
