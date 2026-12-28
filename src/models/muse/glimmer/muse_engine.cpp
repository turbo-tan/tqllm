// Muse Glimmer GPU engine: dense decoder with WeightFormat linear dispatch (TQ3_4S, TQT, TQT3, Q4_K, Q6_K,
// Q8_0/Q8E/I8H, IQ*, BF16, FP16, F32), native quantized token-embedding gather, fused scaleless embed_norm,
// packed QKVG & GateUp projections, hybrid SWA (RoPE + ring-buffer KV) / global (NoPE + BF16/Q8-g32/Q4-g32 KV)
// attention, in-process multi-GPU layer split (--split layer + auto-split), batched verify logits, and CUDA Graphs.
#include "common_kernels.cuh"
#include "device_free_cuda.hpp"
#include "muse_engine.hpp"
#include "nvfp4_dense_mma.cuh"
#include "os_file.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <set>
#include <stdexcept>

namespace tqllm {
namespace muse_detail {
namespace {

uint16_t f32_to_bf16_host(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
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
        return plane.bytes + scales.bytes;
    }
    if (bits == 4) {
        plane = Buf(pos_cap * n_head_kv * 64u);
        scales = Buf(pos_cap * n_head_kv * 8u);
        return plane.bytes + scales.bytes;
    }
    plane = Buf(pos_cap * kd * 2u);
    return plane.bytes;
}

}  // namespace

MuseEngine::MuseEngine(const std::string & path, const std::string & tokpath, uint32_t ctx,
                       const std::string & draft, const std::string & kv_format,
                       bool split_layers, const std::vector<uint32_t> & split_at,
                       const std::vector<int> & device_override, bool split_tp, int slots, int embed_host,
                       int qsa_from, size_t image_bytes, bool exact, bool exact_strict,
                       int prefill_int8, int prefill_fp8)
    : context_(ctx), slots_(std::max(1, slots)), kv_format_opt_(kv_format), exact_(exact), exact_strict_(exact_strict),
      prefill_int8_(prefill_int8), prefill_fp8_(prefill_fp8),
      split_layers_(split_layers), split_tp_(split_tp), embed_host_opt_(embed_host),
      split_at_(split_at), device_override_(device_override), qsa_from_opt_(qsa_from), image_bytes_(image_bytes) {
    if (!context_) {
        throw std::invalid_argument("muse: context must be positive");
    }
    if (slots < 1) {
        throw std::invalid_argument("muse: slots must be >= 1");
    }
    slot_.resize(size_t(slots_));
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
                       const std::vector<int> & device_override, bool split_tp, int slots, int embed_host,
                       int qsa_from, size_t image_bytes, bool exact, bool exact_strict,
                       int prefill_int8, int prefill_fp8)
    : context_(ctx), slots_(std::max(1, slots)), kv_format_opt_(kv_format), exact_(exact), exact_strict_(exact_strict),
      prefill_int8_(prefill_int8), prefill_fp8_(prefill_fp8),
      split_layers_(split_layers), split_tp_(split_tp), embed_host_opt_(embed_host),
      split_at_(split_at), device_override_(device_override), qsa_from_opt_(qsa_from), image_bytes_(image_bytes) {
    if (!context_) {
        throw std::invalid_argument("muse: context must be positive");
    }
    if (slots < 1) {
        throw std::invalid_argument("muse: slots must be >= 1");
    }
    slot_.resize(size_t(slots_));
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
    if (tp_mode_) {
        load_tp(f);
    } else {
        load(f);
    }
    if (!draft.empty() && !skip_drafter_) {
        draft_path_ = draft;
        open_drafter(draft);
    }
    int dev0 = devs_.empty() ? 0 : devs_[0].dev;
    int integrated = 0;
    if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev0) == cudaSuccess && integrated != 0) {
        auto drop_weights = [](const std::string & p) {
            if (p.empty()) return;
            std::error_code ec;
            const std::filesystem::path fp(p);
            if (std::filesystem::is_regular_file(fp, ec)) {
                (void) tqllm::os::ReadFile(fp.string()).drop_cache(0, 0);
            } else if (std::filesystem::is_directory(fp, ec)) {
                for (const auto & ent : std::filesystem::directory_iterator(fp, ec)) {
                    if (!ent.is_regular_file(ec)) continue;
                    const auto ext = ent.path().extension().string();
                    if (ext == ".safetensors" || ext == ".gguf" || ext == ".bin") {
                        (void) tqllm::os::ReadFile(ent.path().string()).drop_cache(0, 0);
                    }
                }
            }
        };
        drop_weights(f.path);
        drop_weights(draft);
    }
    if (tp_mode_) {
        allocate_tp();
    } else {
        allocate();
    }
    if (qsa_from_opt_ > 0) {
        qsa_open(f, qsa_from_opt_);
    }
    if (!tp_mode_ && devs_.size() == 1u) load_step_kernels();
    if (drafter_ && slots_ > 1 && !tp_mode_ && devs_.size() == 1u) {
        size_t kv = 0;  // what a request maps when it starts
        for (const auto * planes : {&slot_[0].kc, &slot_[0].vc, &slot_[0].kc_s, &slot_[0].vc_s})
            for (const auto & plane : *planes)
                if (plane.mapped_bytes() == 0) kv += plane.missing_bytes(size_t(65536) - 256);
        (void) drafter_->reserve_batch(slots_, kv);
    }
}

MuseEngine::~MuseEngine() {
    cleanup_cuda();
}

void MuseEngine::cleanup_cuda() {
    int saved_dev = -1;
    const bool have_saved = (cudaGetDevice(&saved_dev) == cudaSuccess);

    for (auto & d : devs_) {
        if (d.stream) {
            (void) cudaSetDevice(d.dev);
            (void) cudaStreamSynchronize(d.stream);
        }
    }

    if (drafter_ && !devs_.empty()) {
        (void) cudaSetDevice(devs_[size_t(drafter_rank())].dev);
        drafter_.reset();
    } else {
        drafter_.reset();
    }

    qsa_.reset();
    layer_.clear();
    slot_.clear();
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
    d_verify_amax_map_ = nullptr;
    verify_amax_mapped_ready_ = false;
    tree_verify_ = false;
    d_dfl_tok_map_ = nullptr;
    if (h_verify_amax_) {
        cudaFreeHost(h_verify_amax_);
        h_verify_amax_ = nullptr;
    }
    if (h_top16_v_) {
        cudaFreeHost(h_top16_v_);
        h_top16_v_ = nullptr;
    }
    if (h_top16_i_) {
        cudaFreeHost(h_top16_i_);
        h_top16_i_ = nullptr;
    }
    if (h_tree_dep_) {
        cudaFreeHost(h_tree_dep_);
        h_tree_dep_ = nullptr;
    }
    if (h_tree_anc_) {
        cudaFreeHost(h_tree_anc_);
        h_tree_anc_ = nullptr;
    }
    if (h_tree_path_) {
        cudaFreeHost(h_tree_path_);
        h_tree_path_ = nullptr;
    }
    if (h_dfl_tok_) {
        cudaFreeHost(h_dfl_tok_);
        h_dfl_tok_ = nullptr;
    }
    for (int r = 0; r < 2; ++r) {
        for (int p = 0; p < 2; ++p) {
            if (h_tp_proj_[r][p]) {
                cudaFreeHost(h_tp_proj_[r][p]);
                h_tp_proj_[r][p] = nullptr;
            }
            if (h_tp_amax_[r][p]) {
                cudaFreeHost(h_tp_amax_[r][p]);
                h_tp_amax_[r][p] = nullptr;
            }
            if (h_tp_q16_[r][p]) {
                cudaFreeHost(h_tp_q16_[r][p]);
                h_tp_q16_[r][p] = nullptr;
            }
            if (h_tp_q16s_[r][p]) {
                cudaFreeHost(h_tp_q16s_[r][p]);
                h_tp_q16s_[r][p] = nullptr;
            }
        }
    }
    if (h_tp_best_v_) { cudaFreeHost(h_tp_best_v_); h_tp_best_v_ = nullptr; }
    if (h_tp_best_i_) { cudaFreeHost(h_tp_best_i_); h_tp_best_i_ = nullptr; }
    if (h_tp_hlog1_) { cudaFreeHost(h_tp_hlog1_); h_tp_hlog1_ = nullptr; }
    if (h_tp_dfl_x_) { cudaFreeHost(h_tp_dfl_x_); h_tp_dfl_x_ = nullptr; }
    if (h_tp_dfl_v1_) { cudaFreeHost(h_tp_dfl_v1_); h_tp_dfl_v1_ = nullptr; }
    if (h_tp_dfl_i1_) { cudaFreeHost(h_tp_dfl_i1_); h_tp_dfl_i1_ = nullptr; }

    for (auto & d : devs_) {
        (void) cudaSetDevice(d.dev);
        d.graph_runner.clear();
        d.i8.reset();
        d.fp8.reset();
        d.lt_meta.clear();
        d.i8_sw = Buf{};
        d.feat_stage = Buf{};
        d.x = Buf{};
        d.norm = Buf{};
        d.qkvg = Buf{};
        d.q = Buf{};
        d.attn = Buf{};
        d.proj = Buf{};
        d.proj2 = Buf{};
        d.peer_proj = Buf{};
        d.gate_up = Buf{};
        d.mlp = Buf{};
        d.xh = Buf{};
        d.fq4_xt = Buf{};
        d.fq4_meta = Buf{};
        d.d_tree_dep = Buf{};
        d.d_tree_anc = Buf{};
        d.d_tree_path = Buf{};
        d.d_tree_kv_descs = Buf{};
        d.tree_kv_descs_slot = -1;
        d.gemm_w = Buf{};
        d.gemm_c = Buf{};
        d.part = Buf{};
        d.dpos = Buf{};
        d.tp_embd = Mat{};
        d.tp_head = Mat{};
        d.tp_out_norm = Buf{};
        d.tp_tokens = Buf{};
        d.tp_layers.clear();
        d.tp_kc.clear();
        d.tp_vc.clear();
        d.tp_kc_s.clear();
        d.tp_vc_s.clear();
        d.tp_hlog = Buf{};
        d.tp_peer_hlog = Buf{};
        d.tp_part_v = Buf{};
        d.tp_part_i = Buf{};
        d.tp_best_v = Buf{};
        d.tp_best_i = Buf{};
        d.tp_proj_f32[0] = Buf{};
        d.tp_proj_f32[1] = Buf{};
        d.tp_amax_self[0] = Buf{};
        d.tp_amax_self[1] = Buf{};
        d.tp_dfl_x = Buf{};
        d.tp_dfl_log = Buf{};
        d.tp_dfl_v = Buf{};
        d.tp_dfl_i = Buf{};
        d.tp_dfl_scr = Buf{};
        d.pool.clear();
        for (int ei = 0; ei < 2; ++ei) {
            if (d.step_ev[ei]) {
                cudaEventDestroy(d.step_ev[ei]);
                d.step_ev[ei] = nullptr;
            }
            if (d.amax_ev[ei]) {
                cudaEventDestroy(d.amax_ev[ei]);
                d.amax_ev[ei] = nullptr;
            }
        }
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
    embd_ = Mat{};
    if (h_embd_) {
        cudaFreeHost(h_embd_);
        h_embd_ = nullptr;
    }
    embd_host_bytes_ = 0;
    embd_vram_bytes_ = 0;
    embed_on_host_ = false;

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

void * MuseEngine::alloc_host_embed(size_t bytes) {
    if (h_embd_) {
        cudaFreeHost(h_embd_);
        h_embd_ = nullptr;
    }
    if (bytes) {
        ck(cudaHostAlloc(&h_embd_, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
    }
    embd_host_bytes_ = bytes;
    embd_vram_bytes_ = 0;
    return h_embd_;
}

const void * MuseEngine::host_embed_dev_ptr() const {
    if (!h_embd_) return nullptr;
    void * d = nullptr;
    ck(cudaHostGetDevicePointer(&d, h_embd_, 0));
    return d;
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
        ck(cudaMemcpyAsync(b.p, raw.data(), b.bytes, cudaMemcpyHostToDevice, cur().stream));
        ck(cudaStreamSynchronize(cur().stream));
        return b;
    }
    std::vector<float> fl(n);
    dequantize_host(t.type, raw.data(), fl.data(), int64_t(n));
    Buf b(n * sizeof(float));
    ck(cudaMemcpyAsync(b.p, fl.data(), b.bytes, cudaMemcpyHostToDevice, cur().stream));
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

void MuseEngine::load_token_embed(const GgufFile & f, bool tp_mode) {
    const auto & t = f.tensors.at("token_embd.weight");
    const int rows = int(hp.vocab_size);
    const int cols = int(hp.n_embd);
    const std::vector<char> raw = f.read(t);
    const int n_ranks = tp_mode ? 2 : 1;

    auto bind_host = [&](uint32_t mat_type) {
        for (int r = 0; r < n_ranks; ++r) {
            ScopedRank sr(*this, r);
            const Mat m{host_embed_dev_ptr(), mat_type, rows, cols, nullptr, nullptr};
            if (tp_mode) {
                cur().tp_embd = m;
            } else {
                embd_ = m;
            }
        }
        if (tp_mode) {
            embd_ = devs_[0].tp_embd;
        }
        std::fprintf(stderr, "muse: token embeddings in host RAM (%.2f GB of VRAM freed%s%s)\n",
                     double(embd_host_bytes_) / 1e9, tp_mode ? " per GPU" : "",
                     embed_host_opt_ < 0 ? ", auto" : "");
    };
    auto bind_vram = [&](const void * src, size_t bytes, uint32_t mat_type) {
        embd_vram_bytes_ = bytes;
        embd_host_bytes_ = 0;
        for (int r = 0; r < n_ranks; ++r) {
            ScopedRank sr(*this, r);
            const Mat m{put_raw(src, bytes), mat_type, rows, cols, nullptr, nullptr};
            if (tp_mode) {
                cur().tp_embd = m;
            } else {
                embd_ = m;
            }
        }
        if (tp_mode) {
            embd_ = devs_[0].tp_embd;
        }
    };

    if (muse_has_native_embed_type(t.type)) {
        if (embed_on_host_) {
            void * dst = alloc_host_embed(raw.size());
            if (!raw.empty()) std::memcpy(dst, raw.data(), raw.size());
            bind_host(t.type);
            return;
        }
        bind_vram(raw.data(), raw.size(), t.type);
        return;
    }

    const int64_t n = int64_t(rows) * int64_t(cols);
    const size_t elems = size_t(n);
    const size_t bytes = elems * sizeof(uint16_t);
    uint64_t blk_e = 0, blk_b = 0;
    const bool by_row = gguf_block_layout(t.type, blk_e, blk_b) && blk_e > 0 &&
                        (uint64_t(cols) % blk_e) == 0 &&
                        raw.size() == size_t(rows) * size_t((uint64_t(cols) / blk_e) * blk_b);
    auto fill_bf16 = [&](uint16_t * dst) {
        if (by_row) {
            const size_t row_b = size_t((uint64_t(cols) / blk_e) * blk_b);
            std::vector<float> fl(static_cast<size_t>(cols));
            for (int r = 0; r < rows; ++r) {
                dequantize_host(t.type, raw.data() + size_t(r) * row_b, fl.data(), cols);
                uint16_t * out_r = dst + size_t(r) * size_t(cols);
                for (int c = 0; c < cols; ++c) out_r[c] = f32_to_bf16_host(fl[size_t(c)]);
            }
        } else {
            std::vector<float> fl(elems);
            dequantize_host(t.type, raw.data(), fl.data(), n);
            for (size_t i = 0; i < elems; ++i) dst[i] = f32_to_bf16_host(fl[i]);
        }
    };
    if (embed_on_host_) {
        auto * dst = static_cast<uint16_t *>(alloc_host_embed(bytes));
        fill_bf16(dst);
        bind_host(GGML_BF16);
        return;
    }
    std::vector<uint16_t> b(elems);
    fill_bf16(b.data());
    bind_vram(b.data(), bytes, GGML_BF16);
}

void MuseEngine::load(const GgufFile & f) {
    const bool fused_qkv = muse_uses_fused_qkv(f, hp);
    const int H = int(hp.n_embd);
    const int HD = int(hp.n_embd_head_k);
    const int QD = int(hp.q_dim());
    const int KD = int(hp.kv_dim());
    const int FF = int(hp.n_ff);

    load_token_embed(f, /*tp_mode=*/false);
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
        const std::string kv_pfx = "muse-glimmer.blk." + std::to_string(l) + ".";
        const bool qkvg_w4a4 = f.num(kv_pfx + "attn_qkvg_w4a4", 0.0) != 0.0;
        const bool o_w4a4 = f.num(kv_pfx + "attn_o_w4a4", 0.0) != 0.0;
        const bool gu_w4a4 = f.num(kv_pfx + "ffn_gu_w4a4", 0.0) != 0.0;
        const bool down_w4a4 = f.num(kv_pfx + "ffn_down_w4a4", 0.0) != 0.0;
        const float qkvg_isc = float(f.num(kv_pfx + "attn_qkvg_isc", 0.0));
        const float o_isc = float(f.num(kv_pfx + "attn_o_isc", 0.0));
        const float gu_isc = float(f.num(kv_pfx + "ffn_gu_isc", 0.0));
        const float down_isc = float(f.num(kv_pfx + "ffn_down_isc", 0.0));
        auto prep_mat = [&](Mat & m, bool w4a4, float isc) {
            if (!m.p) return;
            if (m.type == 1018 && w4a4 && tqllm_cuda::nvfp4_dense_mma_supported(m.rows, m.cols)) {
                const float eff_isc = (isc > 0.0f) ? isc : (1.0f / 16.0f);
                auto meta = tqllm_cuda::nvfp4_dense_prepare_meta(m.aux, m.rows, m.cols, eff_isc, uploader(), cur().stream);
                m.meta = meta.get();
                cur().lt_meta.push_back(std::move(meta));
                m.layout = 1u;
                return;
            }
            if (m.type == 1018) {
                tile_dense(m, cur().stream);
                if (!w4a4 && exact_policy_.allow_nvf4_dyn_a4 && tqllm_cuda::nvfp4_dense_mma_supported(m.rows, m.cols)) {
                    auto meta = tqllm_cuda::nvfp4_dense_prepare_meta(m.aux, m.rows, m.cols, 0.0f, uploader(), cur().stream);
                    m.meta = meta.get();
                    cur().lt_meta.push_back(std::move(meta));
                }
            }
            if (w4a4) m.layout = 1u;
        };
        if (L.has_qkvg) {
            prep_mat(L.qkvg, qkvg_w4a4, qkvg_isc);
        } else {
            prep_mat(L.q, qkvg_w4a4, qkvg_isc);
            prep_mat(L.k, qkvg_w4a4, qkvg_isc);
            prep_mat(L.v, qkvg_w4a4, qkvg_isc);
            prep_mat(L.attn_gate, qkvg_w4a4, qkvg_isc);
        }
        prep_mat(L.o, o_w4a4, o_isc);
        if (L.has_gate_up) {
            prep_mat(L.gate_up, gu_w4a4, gu_isc);
        } else {
            prep_mat(L.ffn_gate, gu_w4a4, gu_isc);
            prep_mat(L.ffn_up, gu_w4a4, gu_isc);
        }
        prep_mat(L.ffn_down, down_w4a4, down_isc);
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
                   "/embd:" + muse_embed_type_name(embd_.type) + (embed_on_host_ ? "(host)" : "");
    if (devs_.size() > 1) {
        kernels_tag_ += "/gpus:" + std::to_string(devs_.size());
    }

    std::vector<MuseExactColEntry> col_entries;
    col_entries.reserve(layer_.size() * 8u);
    auto add_mat_cap = [&](const Mat & m) {
        if (!m.p || !m.fmt || m.rows <= 0 || m.cols <= 0) {
            return;
        }
        const size_t rb = m.fmt->row_bytes(m.cols);
        const uint64_t bytes = (rb > 0u)
            ? uint64_t(rb) * uint64_t(m.rows)
            : uint64_t(m.rows) * uint64_t(m.cols);
        col_entries.push_back({bytes, m.fmt->max_exact_cols()});
    };
    for (const auto & L : layer_) {
        if (L.has_qkvg) {
            add_mat_cap(L.qkvg);
        } else {
            add_mat_cap(L.q);
            add_mat_cap(L.k);
            add_mat_cap(L.v);
            add_mat_cap(L.attn_gate);
        }
        add_mat_cap(L.o);
        if (L.has_gate_up) {
            add_mat_cap(L.gate_up);
        } else {
            add_mat_cap(L.ffn_gate);
            add_mat_cap(L.ffn_up);
        }
        add_mat_cap(L.ffn_down);
    }
    if (col_entries.empty()) {
        add_mat_cap(head_);
    }
    batch_exact_col_cap_ = muse_dominant_exact_cols(col_entries);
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
    const bool has_vmm = MuseVmmBuffer::vmm_supported(devs_[0].dev);
    const size_t init_global_pos = has_vmm ? std::min<size_t>(size_t(context_), 65536u) : size_t(context_);
    for (int r = 0; r < W; ++r) {
        ScopedRank sr(*this, r);
        const size_t fb = tqllm::driver_free_bytes() / size_t(std::max(1, dev_dup_count[cur().dev]));
        rank_free[size_t(r)] = fb;

        size_t kv_est = 0;
        for (uint32_t l = cur().range.lo; l < cur().range.hi; ++l) {
            if (hp.is_swa(l)) {
                kv_est += size_t(slots_) * size_t(est_ring) * KD * 4u;
            } else {
                kv_est += size_t(slots_) * init_global_pos * (k_plane_per + v_plane_per);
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

    const size_t max_verify = size_t(slots_) * size_t(kMaxVerifyN);
    const size_t R = std::max<size_t>(size_t(rows_), max_verify);
    const size_t max_in = std::max({H, QD, FF});
    const size_t max_out = std::max({H, qkvg_rows, gu_rows});

    ck(cudaMallocHost(reinterpret_cast<void **>(&h_pos_), size_t(slots_) * sizeof(int)));
    ck(cudaMallocHost(reinterpret_cast<void **>(&h_tokens_), R * sizeof(uint32_t)));
    ck(cudaMallocHost(reinterpret_cast<void **>(&h_amax_), sizeof(uint32_t)));
    ck(cudaHostAlloc(reinterpret_cast<void **>(&h_verify_amax_), max_verify * sizeof(uint32_t),
                     cudaHostAllocMapped | cudaHostAllocPortable));
    ck(cudaMallocHost(reinterpret_cast<void **>(&h_top16_v_), max_verify * 16u * sizeof(float)));
    ck(cudaMallocHost(reinterpret_cast<void **>(&h_top16_i_), max_verify * 16u * sizeof(uint32_t)));
    ck(cudaMallocHost(reinterpret_cast<void **>(&h_tree_dep_), 2u * size_t(kMaxVerifyN) * sizeof(int)));
    ck(cudaMallocHost(reinterpret_cast<void **>(&h_tree_anc_), size_t(kMaxVerifyN) * sizeof(uint16_t)));
    ck(cudaMallocHost(reinterpret_cast<void **>(&h_tree_path_), size_t(kMaxVerifyN) * sizeof(int)));
    if (W == 1 && slots_ == 1 && H >= 256 && H <= 8192 && (H % 256) == 0 && has_mma_m16n8() &&
        head_.p && head_.type == GGML_FQ4 && head_.layout == 0u) {
        ScopedRank sr0(*this, 0);
        ck(cudaHostGetDevicePointer(reinterpret_cast<void **>(&d_verify_amax_map_), h_verify_amax_, 0));
    }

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
        D.xh = Buf(std::max<size_t>(R, size_t(kMaxVerifyN) + 2u) * max_in * sizeof(__half));
        {
            const size_t max_in_pad = std::max<size_t>(256u, (max_in + 255u) & ~size_t(255u));
            D.fq4_xt = Buf(size_t(kMaxVerifyN) * max_in_pad);
            D.fq4_meta = Buf(size_t(kMaxVerifyN) * (max_in_pad / 256u) * sizeof(tqllm_cuda::Fq4ActGrp));
        }
        D.dpos = Buf(size_t(slots_) * sizeof(int));
        D.d_tree_dep = Buf(2u * size_t(kMaxVerifyN) * sizeof(int));
        D.d_tree_anc = Buf(size_t(kMaxVerifyN) * sizeof(uint16_t));
        D.d_tree_path = Buf(size_t(kMaxVerifyN) * sizeof(int));
        if (D.range.hi > D.range.lo) {
            D.d_tree_kv_descs = Buf(size_t(D.range.hi - D.range.lo) * sizeof(mk::MuseTreeKvDesc));
        }

        if (!D.local_tap_layers.empty()) {
            D.feat_stage = Buf(D.local_tap_layers.size() * R * H * sizeof(bf16));
        }

        if (r == 0) {
            tokens_ = Buf(R * sizeof(uint32_t));
        }
        if (r == W - 1) {
            if (head_.type == GGML_TQ3_4S) {
                xf_ = Buf(max_verify * H * sizeof(float));
            }
            logits_ = Buf(size_t(hp.vocab_size) * sizeof(float));
            vlog_ = Buf(max_verify * size_t(hp.vocab_size) * sizeof(float));
            amax_ = Buf(sizeof(uint32_t));
            const size_t amax_blks = std::max<size_t>(
                size_t(mk::kArgmaxBlocks), size_t(tqllm_cuda::fq4_argmax_blocks(int(hp.vocab_size))));
            amax_v_ = Buf(max_verify * amax_blks * sizeof(float));
            amax_i_ = Buf(max_verify * amax_blks * sizeof(uint32_t));
            verify_amax_ = Buf(max_verify * sizeof(uint32_t));
            top16_v_ = Buf(max_verify * 16u * sizeof(float));
            top16_i_ = Buf(max_verify * 16u * sizeof(uint32_t));
            top16_scr_ = Buf(max_verify * 64u * 16u * 8u);
            if (drafter_) {
                feat_ = Buf(R * size_t(drafter_->features()) * sizeof(bf16));
                if (total_remote_taps_ > 0) {
                    feat_recv_ = Buf(size_t(total_remote_taps_) * R * H * sizeof(bf16));
                }
            }
        }

        if (!D.lt_meta.empty()) {
            int max_f32_rows = 0;
            int max_lt_cols = 0;
            size_t max_untile = 0;
            for (const auto & mt : D.lt_meta) {
                if (!mt) continue;
                max_lt_cols = std::max(max_lt_cols, mt->cols);
                if (mt->d_row_wg) max_f32_rows = std::max(max_f32_rows, mt->rows);
                if (mt->dynamic_isc) {
                    max_untile = std::max(max_untile, size_t(mt->rows) * size_t(mt->cols >> 1));
                }
            }
            if (max_lt_cols > 0) {
                tqllm_cuda::nvfp4_dense_ensure_scratch(max_lt_cols, int(R), D.stream, max_f32_rows, max_untile);
            }
        }

        const bool allow_full_dequant = (rank_free[size_t(r)] > rank_kv_est[size_t(r)] + (3ULL << 30));
        size_t need_gemm_elems = 0;
        bool has_nvf4_w4a16 = false;
        auto consider_mat = [&](const Mat & m) {
            if (!m.fmt || !m.p) return;
            if (m.type == 1018 && (exact_policy_.allow_nvf4_dyn_a4 || m.layout == 1u) && m.meta &&
                tqllm_cuda::nvfp4_dense_mma_supported(m.rows, m.cols)) return;
            if (m.type == 1018) has_nvf4_w4a16 = true;
            const int fused_cap = std::max(128, m.fmt->fused_gemm_cols());
            if (!exact_policy_.allow_f16acc_gemm && m.type == GGML_FQ4 && m.fmt->has_gemm()) return;
            if (exact_policy_.allow_f16acc_gemm && m.fmt->has_gemm() && rows_ <= fused_cap) return;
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
            const bool use_i8 = exact_policy_.allow_i8_prefill &&
                                (prefill_int8_ == 1 || tqllm_cuda::Int8Gemm::default_on()) &&
                                tqllm_cuda::Int8Gemm::supported() && (max_out % 4 == 0);
            D.gemm_c = Buf(std::max(R * max_out * (use_i8 ? sizeof(int32_t) : sizeof(__half)),
                                    size_t(max_out) * sizeof(float)));
            if (use_i8) {
                D.i8_min_n = 17;
                size_t max_rows_mat = max_out, max_k = std::max<size_t>(H, FF);  // max_k: the widest input (attn_output has q_dim columns, which can pass H and FF)
                for (uint32_t l = D.range.lo; l < D.range.hi; ++l) {
                    const auto & L = layer_[l];
                    auto upd = [&](const Mat & m) {
                        if (m.p) max_rows_mat = std::max<size_t>(max_rows_mat, size_t(m.rows)), max_k = std::max<size_t>(max_k, size_t(m.cols));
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
            } else if (exact_policy_.allow_fp8_prefill && has_nvf4_w4a16 && tqllm_cuda::Fp8Gemm::mxfp8_supported() &&
                       (H % 32 == 0) && (QD % 32 == 0)) {
                const size_t max_k = std::max<size_t>({H, QD, FF});
                D.fp8 = std::make_unique<tqllm_cuda::Fp8Gemm>();
                D.fp8->init(D.gemm_w_elems, R * max_k, int(max_out), int(R), 0u);
                if (r == 0) {
                    std::fprintf(stderr, "muse: MXFP8 Tensor-Core prefill GEMM enabled (rows=%zu)\n", R);
                }
            }
        }

        const size_t p_floats = (hp.n_embd_head_k == 128)
            ? size_t(kMaxVerifyN) * size_t(hp.n_head) * size_t(mk::kAttnDecodeMaxSplits) * size_t(mk::kAttnDecodeSplitStride)
            : std::max<size_t>(
                  size_t(tqllm_cuda::attention_gen256_partial_floats(int(hp.n_head), int(context_), rows_)), 8192u);
        D.part = Buf(p_floats * sizeof(float));
    }

    const uint32_t ring_pos = muse_swa_ring_size(hp.n_swa, context_, uint32_t(rows_));
    swa_ring_ = (hp.n_embd_head_k == 128 && hp.n_swa > 0 && ring_pos < context_) ? int(ring_pos) : 0;

    slot_.resize(size_t(slots_));
    kv_total_bytes_ = 0;
    kv_planned_bytes_ = 0;
    bool any_vmm = false;
    for (int s = 0; s < slots_; ++s) {
        SlotState & st = slot_[size_t(s)];
        st.kc.resize(hp.n_layer);
        st.vc.resize(hp.n_layer);
        st.kc_s.resize(hp.n_layer);
        st.vc_s.resize(hp.n_layer);
        for (uint32_t l = 0; l < hp.n_layer; ++l) {
            ScopedRank srl(*this, layer_rank_[l]);
            const int dev = cur().dev;
            const bool is_swa = hp.is_swa(l);
            if (is_swa && swa_ring_ > 0) {
                st.kc[l].init(dev, size_t(swa_ring_), KD * 2u, size_t(swa_ring_), /*force_eager=*/true);
                st.vc[l].init(dev, size_t(swa_ring_), KD * 2u, size_t(swa_ring_), /*force_eager=*/true);
                kv_total_bytes_ += st.kc[l].mapped_bytes() + st.vc[l].mapped_bytes();
                kv_planned_bytes_ += st.kc[l].logical_bytes() + st.vc[l].logical_bytes();
            } else {
                auto init_global = [&](int bits, MuseVmmBuffer & plane, MuseVmmBuffer & sc_plane) {
                    if (bits == 8) {
                        plane.init(dev, size_t(context_), size_t(hp.n_head_kv) * 128u);
                        sc_plane.init(dev, size_t(context_), size_t(hp.n_head_kv) * 8u);
                    } else if (bits == 4) {
                        plane.init(dev, size_t(context_), size_t(hp.n_head_kv) * 64u);
                        sc_plane.init(dev, size_t(context_), size_t(hp.n_head_kv) * 8u);
                    } else {
                        plane.init(dev, size_t(context_), KD * 2u);
                    }
                    any_vmm = any_vmm || plane.is_vmm() || sc_plane.is_vmm();
                    kv_total_bytes_ += plane.mapped_bytes() + sc_plane.mapped_bytes();
                    kv_planned_bytes_ += plane.logical_bytes() + sc_plane.logical_bytes();
                };
                init_global(k_bits_, st.kc[l], st.kc_s[l]);
                init_global(v_bits_, st.vc[l], st.vc_s[l]);
            }
        }
    }
    if (k_bits_ != 16 || v_bits_ != 16 || slots_ > 1 || any_vmm) {
        std::fprintf(stderr, "[muse] global NoPE KV %s/%s enabled: %d slot(s), %u global layers, ctx=%u, vmm=%s, initial_kv=%.3f GiB\n",
                     kv_bits_label(k_bits_), kv_bits_label(v_bits_), slots_, hp.global_layer_count(),
                     context_, any_vmm ? "on-demand" : "static", double(kv_total_bytes_) / double(1ULL << 30));
    }

    for (int r = 0; r < W; ++r) {
        ScopedRank sr(*this, r);
        DevCtx & D = cur();
        if (D.gemm_w.p && D.gemm_c.p && D.gemm_w_elems >= 256u) {
            const float one = 1.0f;
            const float zero = 0.0f;
            const int wm = (D.gemm_w_elems >= 65536u && max_in >= 256u && max_out >= 256u) ? 256 : 16;
            for (int tn : {32, 31, 16, 15}) {
                if (size_t(tn) <= R && size_t(wm) * size_t(tn) * sizeof(float) <= D.gemm_c.bytes) {
                    cb(cublasGemmEx(D.blas, CUBLAS_OP_T, CUBLAS_OP_N, wm, tn, wm, &one,
                                    D.gemm_w.p, CUDA_R_16F, wm, D.xh.p, CUDA_R_16F, wm, &zero,
                                    D.gemm_c.p, CUDA_R_32F, wm, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                }
            }
            if (D.i8 && D.range.lo < D.range.hi) {
                std::set<std::tuple<int, int, int>> shapes;
                auto add_shape = [&](const Mat & m) {
                    if (!m.p || !m.fmt || !m.fmt->has_dequant_i8() || (m.cols % 4 != 0) || (m.rows % 4 != 0)) return;
                    const size_t full = size_t(m.rows) * size_t(m.cols);
                    if (full <= D.gemm_w_elems) {
                        shapes.emplace(m.rows, m.cols, m.rows);
                        return;
                    }
                    const int step = int(D.gemm_w_elems / size_t(m.cols)) & ~15;
                    if (m.fmt->row_bytes(m.cols) > 0 && step >= 16) {
                        for (int r0 = 0; r0 < m.rows; r0 += step) {
                            shapes.emplace(std::min(step, m.rows - r0), m.cols, m.rows);
                        }
                    }
                };
                const auto & L0 = layer_[D.range.lo];
                if (L0.has_qkvg) add_shape(L0.qkvg);
                else { add_shape(L0.q); add_shape(L0.k); add_shape(L0.v); add_shape(L0.attn_gate); }
                add_shape(L0.o);
                if (L0.has_gate_up) add_shape(L0.gate_up);
                else { add_shape(L0.ffn_gate); add_shape(L0.ffn_up); }
                add_shape(L0.ffn_down);
                for (int tn : {32, 64, 128, 192, 224, 256, 384, 464, 480, 496, 512, 1024, 1520, 1536, int(R)}) {
                    if (tn > 0 && size_t(tn) <= R) {
                        for (const auto & [nr, kc, ldo] : shapes) {
                            D.i8->gemm_prequant(nr, kc, tn, D.gemm_c.as<int32_t>(), ldo, D.stream);
                        }
                    }
                }
            }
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

void MuseEngine::embed_gather_mat(const Mat & emb, const uint32_t * dtok, int n, bf16 * out) {
    const int H = int(hp.n_embd);
    cudaStream_t s = cur().stream;
    switch (emb.type) {
        case GGML_TQ3_4S: tqllm_cuda::embed_multi_tq3(emb.p, dtok, n, out, H, s); break;
        case GGML_Q6_K: tqllm_cuda::embed_multi_q6k(emb.p, dtok, n, out, H, s); break;
        case GGML_Q8_0: tqllm_cuda::embed_multi_q8_0(emb.p, dtok, n, out, H, s); break;
        case GGML_Q4_K: tqllm_cuda::embed_multi_q4k(emb.p, dtok, n, out, H, s); break;
        case GGML_Q3_K: tqllm_cuda::embed_multi_q3k(emb.p, dtok, n, out, H, s); break;
        case GGML_Q5_K: tqllm_cuda::embed_multi_q5k(emb.p, dtok, n, out, H, s); break;
        case GGML_IQ3_S: tqllm_cuda::embed_multi_iq3s(emb.p, dtok, n, out, H, s); break;
        case GGML_IQ4_XS: tqllm_cuda::embed_multi_iq4xs(emb.p, dtok, n, out, H, s); break;
        case GGML_FQ4: tqllm_cuda::embed_multi_fq4(emb.p, dtok, n, out, H, s); break;
        case GGML_NVFP4G: tqllm_cuda::embed_multi_nvfp4g(emb.p, dtok, n, out, H, s); break;
        case GGML_BF16: tqllm_cuda::embed_multi_bf16(emb.p, dtok, n, out, H, s); break;
        default:
            throw std::runtime_error("muse: unsupported embedding table type " + std::to_string(emb.type));
    }
}

void MuseEngine::embed_gather(const uint32_t * dtok, int n, bf16 * out) {
    embed_gather_mat(embd_, dtok, n, out);
}

void MuseEngine::prep_input(Basis b, const bf16 * x, int cols, int n, cudaStream_t s_override) {
    __half * xh = cur().xh.as<__half>();
    cudaStream_t s = s_override ? s_override : cur().stream;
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
    if (D.fp8 && D.fp8->mxfp8() && n >= 256 && (m.cols % 32 == 0) && (m.rows % 16 == 0)) {
        const size_t full = size_t(m.rows) * size_t(m.cols);
        if (full <= D.gemm_w_elems) {
            __half * w_buf = D.gemm_w.as<__half>();
            m.fmt->dequant_h(m, w_buf, D.stream);
            D.fp8->quant_x(xh, m.cols, n, m.cols, D.stream);
            D.fp8->gemm_bf16(nullptr, w_buf, m.rows, m.cols, n, output, m.rows, D.stream);
            return;
        }
    }
    if (D.i8 && n >= D.i8_min_n && m.fmt->has_dequant_i8() && (m.cols % 4 == 0) && (m.rows % 4 == 0)) {
        const size_t full = size_t(m.rows) * size_t(m.cols);
        const int n16 = (n + 15) & ~15;
        const int n_pad = (n16 <= rows_) ? n16 : n;
        int32_t * c32 = D.gemm_c.as<int32_t>();
        float * sw = D.i8_sw.as<float>();
        D.i8->quant_x(xh, m.cols, n, m.cols, D.stream);
        if (full <= D.gemm_w_elems) {
            m.fmt->dequant_i8(m, D.i8->w8(), sw, D.stream);
            D.i8->gemm_prequant(m.rows, m.cols, n_pad, c32, m.rows, D.stream);
            tqllm_cuda::int8_i32_to_bf16_scaled(c32, output, n, m.rows, sw, D.i8->sx(), D.stream);
            return;
        }
        const size_t rb = m.fmt->row_bytes(m.cols);
        const size_t arb = m.fmt->aux_row_bytes(m.cols);
        const int step = int(D.gemm_w_elems / size_t(m.cols)) & ~15;
        if (rb > 0 && step >= 16) {
            for (int r0 = 0; r0 < m.rows; r0 += step) {
                const int nr = std::min(step, m.rows - r0);
                Mat sub = m;
                sub.rows = nr;
                sub.p = static_cast<const uint8_t *>(m.p) + size_t(r0) * rb;
                if (m.aux && arb > 0) {
                    sub.aux = static_cast<const uint8_t *>(m.aux) + size_t(r0) * arb;
                }
                m.fmt->dequant_i8(sub, D.i8->w8(), sw + r0, D.stream);
                D.i8->gemm_prequant(nr, m.cols, n_pad, c32 + r0, m.rows, D.stream);
            }
            tqllm_cuda::int8_i32_to_bf16_scaled(c32, output, n, m.rows, sw, D.i8->sx(), D.stream);
            return;
        }
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    __half * w_buf = D.gemm_w.as<__half>();
    float * c_buf = D.gemm_c.as<float>();
    const int n16_fp = (n + 15) & ~15;
    const bool can_pad_fp = (xh == D.xh.as<const __half>()) && (n16_fp > n) && (n16_fp <= rows_);
    const int n_gemm = can_pad_fp ? n16_fp : n;
    if (can_pad_fp) {
        ck(cudaMemsetAsync(D.xh.as<__half>() + size_t(n) * size_t(m.cols), 0,
                           size_t(n16_fp - n) * size_t(m.cols) * sizeof(__half), D.stream));
    }
    const size_t c_floats = D.gemm_c.bytes / sizeof(float);
    const int c_step = std::max(1, int(c_floats / size_t(m.rows)));
    const size_t full = size_t(m.rows) * size_t(m.cols);
    if (full <= D.gemm_w_elems) {
        m.fmt->dequant_h(m, w_buf, D.stream);
        for (int c0 = 0; c0 < n; c0 += c_step) {
            const int nc = std::min(c_step, n - c0);
            const int nc_gemm = (c0 + nc < n) ? nc : std::min(c_step, n_gemm - c0);
            cb(cublasGemmEx(D.blas, CUBLAS_OP_T, CUBLAS_OP_N, m.rows, nc_gemm, m.cols, &alpha, w_buf, CUDA_R_16F, m.cols,
                            xh + size_t(c0) * size_t(m.cols), CUDA_R_16F, m.cols, &beta, c_buf, CUDA_R_32F, m.rows,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            tqllm_cuda::common::f32_to_bf16(c_buf, output + size_t(c0) * size_t(m.rows),
                                            int64_t(nc) * int64_t(m.rows), D.stream);
        }
        return;
    }
    const size_t rb = m.fmt->row_bytes(m.cols);
    const size_t arb = m.fmt->aux_row_bytes(m.cols);
    const int step = int(D.gemm_w_elems / size_t(m.cols)) & ~15;
    if (rb == 0 || step < 16) {
        const int mc = m.fmt->max_batch_cols();
        for (int c0 = 0; c0 < n; c0 += mc) {
            m.fmt->matvec(m, xh + size_t(c0) * size_t(m.cols), output + size_t(c0) * size_t(m.rows),
                          std::min(mc, n - c0), D.stream);
        }
        return;
    }
    for (int c0 = 0; c0 < n; c0 += c_step) {
        const int nc = std::min(c_step, n - c0);
        const int nc_gemm = (c0 + nc < n) ? nc : std::min(c_step, n_gemm - c0);
        for (int r0 = 0; r0 < m.rows; r0 += step) {
            const int nr = std::min(step, m.rows - r0);
            Mat sub = m;
            sub.rows = nr;
            sub.p = static_cast<const uint8_t *>(m.p) + size_t(r0) * rb;
            if (m.aux && arb > 0) {
                sub.aux = static_cast<const uint8_t *>(m.aux) + size_t(r0) * arb;
            }
            m.fmt->dequant_h(sub, w_buf, D.stream);
            cb(cublasGemmEx(D.blas, CUBLAS_OP_T, CUBLAS_OP_N, nr, nc_gemm, m.cols, &alpha, w_buf, CUDA_R_16F, m.cols,
                            xh + size_t(c0) * size_t(m.cols), CUDA_R_16F, m.cols, &beta, c_buf + r0, CUDA_R_32F, m.rows,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        tqllm_cuda::common::f32_to_bf16(c_buf, output + size_t(c0) * size_t(m.rows),
                                        int64_t(nc) * int64_t(m.rows), D.stream);
    }
}

// The runtime keeps a refused launch as its last error only. Every step looks for its own after it, so one found before a step
// comes from a call whose failure was accepted
void MuseEngine::drop_old_error() {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess || e == cudaErrorMemoryAllocation || told_old_error_) return;
    told_old_error_ = true;
    std::fprintf(stderr, "muse: an earlier GPU call had failed (%s); the step does not depend on it\n", cudaGetErrorString(e));
}

// The driver loads a kernel at its first launch. One that finds no memory then is refused, and refused again when memory is
// free ("unknown error"). Those of 1 to 16 rows are first needed in the middle of answers: they are loaded here
void MuseEngine::load_step_kernels() {
    DevCtx & D = cur();
    std::set<std::tuple<uint32_t, uint32_t, int, int>> seen;
    const auto load = [&](const Mat & m) {
        if (!m.p || !m.fmt || !seen.emplace(m.type, m.layout, m.rows, m.cols).second) return;
        const Buf & out = size_t(m.rows) * size_t(kMaxVerifyN) * sizeof(bf16) <= D.gate_up.bytes ? D.gate_up : D.qkvg;
        const int most = std::min(kMaxVerifyN, std::max(m.fmt->max_matvec_cols(), m.fmt->max_exact_cols()));
        for (int n = 1; n <= most && size_t(m.rows) * size_t(n) * sizeof(bf16) <= out.bytes; ++n) m.fmt->matvec(m, D.xh.as<__half>(), out.as<bf16>(), n, D.stream);
    };
    for (const auto & L : layer_)
        for (const Mat * m : {&L.qkvg, &L.q, &L.k, &L.v, &L.attn_gate, &L.o, &L.gate_up, &L.ffn_gate, &L.ffn_up, &L.ffn_down}) load(*m);
    if (head_.fmt && head_.type != GGML_TQ3_4S)
        for (int n = 1; n <= std::min(kMaxVerifyN, std::max(1, head_.fmt->max_exact_cols())); ++n)
            head_.fmt->matvec_f32(head_, D.xh.as<__half>(), vlog_.as<float>(), n, D.stream);
    ck(cudaStreamSynchronize(D.stream));
    check_launches("muse: the kernels of a step");
}

void MuseEngine::shrink_slot_kv(int s, uint32_t keep_pos) {
    if (tp_mode_ || s < 0 || s >= slots_) return;
    SlotState & st = slot_[size_t(s)];
    if (st.kc.size() != hp.n_layer) return;
    for (uint32_t l = 0; l < hp.n_layer; ++l) {
        if (hp.is_swa(l) && swa_ring_ > 0) continue;
        cudaStream_t stream = devs_[size_t(layer_rank_[l])].stream;
        const size_t fk = st.kc[l].shrink_to_pos(size_t(keep_pos), stream);
        const size_t fv = st.vc[l].shrink_to_pos(size_t(keep_pos), stream);
        const size_t fks = st.kc_s[l].p ? st.kc_s[l].shrink_to_pos(size_t(keep_pos), stream) : 0u;
        const size_t fvs = st.vc_s[l].p ? st.vc_s[l].shrink_to_pos(size_t(keep_pos), stream) : 0u;
        const size_t freed = fk + fv + fks + fvs;
        kv_total_bytes_ = (kv_total_bytes_ >= freed) ? (kv_total_bytes_ - freed) : 0u;
    }
}

void MuseEngine::linear_prepared(const Mat & m, const bf16 * fallback_in, bf16 * output, int n,
                                 mk::PrepOut prepared_mode, bool exact_verify) {
    DevCtx & D = cur();
    if (prepared_mode == mk::PrepOut::Bf16) {
        prep_input(m.fmt->basis(), fallback_in, m.cols, n);
    }
    const __half * xh = D.xh.as<__half>();
    if (m.type == 1018 && m.layout == 1u && m.meta && tqllm_cuda::nvfp4_dense_mma_supported(m.rows, m.cols)) {
        m.fmt->matvec(m, xh, output, n, D.stream);
        return;
    }
    if (n <= m.fmt->max_matvec_cols()) {
        m.fmt->matvec(m, xh, output, n, D.stream);
        return;
    }
    if (exact_verify) {
        const int mc = std::max(1, m.fmt->max_exact_cols());
        for (int c0 = 0; c0 < n; c0 += mc) {
            m.fmt->matvec(m, xh + size_t(c0) * size_t(m.cols), output + size_t(c0) * size_t(m.rows),
                          std::min(mc, n - c0), D.stream);
        }
        return;
    }
    if (exact_policy_.allow_nvf4_dyn_a4 && n >= 256 && m.type == 1018 && m.meta &&
        tqllm_cuda::nvfp4_dense_mma_supported(m.rows, m.cols)) {
        tqllm_cuda::nvfp4_dense_mma(static_cast<const uint8_t *>(m.p), m.aux, m.meta,
                                    m.layout == 0u, xh, output, false, m.rows, m.cols, n, m.rows, D.stream);
        return;
    }
    const int fused_cap = std::max(128, m.fmt->fused_gemm_cols());
    const bool allow_gemm =
        (m.type == GGML_FQ4)
            ? (!tp_mode_ && (!exact_policy_.allow_f16acc_gemm || n <= fused_cap || !D.gemm_w.p))
            : (exact_policy_.allow_f16acc_gemm && (n <= fused_cap || !D.gemm_w.p));
    if (allow_gemm && m.fmt->has_gemm() && m.fmt->gemm(m, xh, output, n, D.stream)) {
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
                        const bf16 * & xh_src, Basis & xh_basis, bool exact_verify) {
    const Basis b = m.fmt->basis();
    mk::PrepOut mode = mk::PrepOut::F16Plain;
    if (xh_src != input || xh_basis != b) {
        prep_input(b, input, m.cols, n);
        xh_src = input;
        xh_basis = b;
    }
    linear_prepared(m, input, output, n, mode, exact_verify);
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
    const int mc = std::max(1, head_.fmt->max_exact_cols());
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
    float * part = D.part.as<float>();
    const size_t part_n = D.part.bytes / sizeof(float);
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

    const bool need_full_logits = head && !fast_greedy_head_;
    const bool can_fuse_fq4_h = (n >= 1 && n <= kMaxVerifyN && H >= 256 && H <= 8192 &&
                                 (H % 256) == 0 && has_mma_m16n8());
    const bool can_fuse_fq4_ff = (n >= 1 && n <= kMaxVerifyN && FF >= 256 && FF <= 20480 &&
                                  (FF % 256) == 0 && has_mma_m16n8());
    auto is_fq4_tok = [](const Mat & m) -> bool {
        return m.p && m.type == GGML_FQ4 && m.layout == 0u;
    };
    auto layer_attn_fq4 = [&](uint32_t li) -> bool {
        if (!can_fuse_fq4_h) return false;
        const auto & Lw = layer_[li];
        if (Lw.has_qkvg) return is_fq4_tok(Lw.qkvg);
        return is_fq4_tok(Lw.q) && is_fq4_tok(Lw.k) && is_fq4_tok(Lw.v) && is_fq4_tok(Lw.attn_gate);
    };
    auto layer_ffn_fq4 = [&](uint32_t li) -> bool {
        if (!can_fuse_fq4_h) return false;
        const auto & Lw = layer_[li];
        if (Lw.has_gate_up) return is_fq4_tok(Lw.gate_up);
        return is_fq4_tok(Lw.ffn_gate) && is_fq4_tok(Lw.ffn_up);
    };
    const bool head_fq4_any = (H >= 256 && H <= 8192 && (H % 256) == 0 && has_mma_m16n8() && is_fq4_tok(head_));
    const bool head_fq4_preq = can_fuse_fq4_h && head_fq4_any;

    mk::PrepOut attn_mode = layer_attn_prep_mode(l_beg);
    bool attn_preq_fq4 = layer_attn_fq4(l_beg);
    void * pre_out = (attn_mode == mk::PrepOut::Bf16) ? static_cast<void *>(nr) : D.xh.p;
    if (r == 0) {
        if (has_active_images_in_range(pos, n)) {
            mk::rms_scaleless(x, x, n, H, hp.f_norm_rms_eps, D.stream);
            apply_chunk_images(pos, n, x);
            if (attn_preq_fq4) {
                mk::rms_centered_prep_fq4(x, layer_[0].attn_norm.as<float>(), D.fq4_xt.p, D.fq4_meta.p,
                                          n, H, hp.f_norm_rms_eps, norm_offset, D.stream);
            } else {
                mk::rms_centered_prep(x, layer_[0].attn_norm.as<float>(), pre_out,
                                      n, H, hp.f_norm_rms_eps, norm_offset, attn_mode, D.stream, part, part_n);
            }
        } else if (attn_preq_fq4) {
            mk::rms_scaleless_and_prenorm_fq4(x, layer_[0].attn_norm.as<float>(), D.fq4_xt.p, D.fq4_meta.p,
                                              n, H, hp.f_norm_rms_eps, norm_offset, D.stream);
        } else {
            mk::rms_scaleless_and_prenorm(x, layer_[0].attn_norm.as<float>(), pre_out,
                                          n, H, hp.f_norm_rms_eps, norm_offset, attn_mode, D.stream, part, part_n);
        }
    } else if (attn_preq_fq4) {
        mk::rms_centered_prep_fq4(x, layer_[l_beg].attn_norm.as<float>(), D.fq4_xt.p, D.fq4_meta.p,
                                  n, H, hp.f_norm_rms_eps, norm_offset, D.stream);
    } else {
        mk::rms_centered_prep(x, layer_[l_beg].attn_norm.as<float>(), pre_out,
                              n, H, hp.f_norm_rms_eps, norm_offset, attn_mode, D.stream, part, part_n);
    }

    const mk::PrepOut final_head_mode = head_prep_mode();
    SlotState & st = sl();
    const size_t stage_stride = std::max<size_t>(size_t(rows_), size_t(slots_) * size_t(kMaxVerifyN));

    for (uint32_t l = l_beg; l < l_end; ++l) {
        const auto & L = layer_[l];
        const bool is_swa = hp.is_swa(l);
        const int ring = is_swa ? swa_ring_ : 0;
        const int window = is_swa ? int(hp.n_swa) : 0;
        const float theta = is_swa ? hp.layer_rope_base(l) : 0.0f;
        const bool quant_kv = !is_swa && (k_bits_ != 16 || v_bits_ != 16);
        bf16 * kc = st.kc[l].as<bf16>();
        bf16 * vc = st.vc[l].as<bf16>();
        __half * kc_s = quant_kv ? st.kc_s[l].as<__half>() : nullptr;
        __half * vc_s = quant_kv ? st.vc_s[l].as<__half>() : nullptr;

        if (qsa_ && !is_swa) {
            qsa_index(l, x, n);
        }

        const bf16 * gate_ptr = nullptr;
        size_t gate_stride = size_t(QD);

        if (L.has_qkvg) {
            if (attn_preq_fq4) {
                tqllm_cuda::fq4_matvec_prequant(L.qkvg.p, L.qkvg.aux, D.fq4_xt.p,
                                                D.fq4_meta.as<tqllm_cuda::Fq4ActGrp>(), qkvg, false,
                                                L.qkvg.rows, L.qkvg.cols, n, D.stream, 0);
            } else {
                linear_prepared(L.qkvg, nr, qkvg, n, attn_mode, all_rows);
            }
            if (quant_kv) {
                mk::prep_qkv_quant(qkvg, qkvg_stride,
                                   qkvg + QD, qkvg_stride,
                                   qkvg + QD + KD, qkvg_stride,
                                   L.q_norm.as<float>(), L.k_norm.as<float>(),
                                   q, st.kc[l].p, st.vc[l].p, kc_s, vc_s,
                                   k_bits_, v_bits_, n, NH, NKV, HD, hp.f_norm_rms_eps, dp, D.stream);
            } else {
                mk::prep_qkv(qkvg, qkvg_stride,
                             qkvg + QD, qkvg_stride,
                             qkvg + QD + KD, qkvg_stride,
                             L.q_norm.as<float>(), L.k_norm.as<float>(),
                             q, kc, vc, n, NH, NKV, HD, rot_dim, hp.f_norm_rms_eps,
                             dp, is_swa, theta, hp.interleaved_rope, ring, D.stream,
                             tree_verify_ ? D.d_tree_dep.as<int>() : nullptr);
            }
            gate_ptr = qkvg + QD + 2 * KD;
            gate_stride = qkvg_stride;
        } else {
            bf16 * q_raw = qkvg;
            bf16 * k_raw = qkvg + size_t(n) * size_t(QD);
            bf16 * v_raw = k_raw + size_t(n) * size_t(KD);
            bf16 * ag_raw = v_raw + size_t(n) * size_t(KD);
            if (attn_preq_fq4) {
                const auto * meta = D.fq4_meta.as<tqllm_cuda::Fq4ActGrp>();
                tqllm_cuda::fq4_matvec_prequant(L.q.p, L.q.aux, D.fq4_xt.p, meta, q_raw, false, L.q.rows, L.q.cols, n, D.stream, 0);
                tqllm_cuda::fq4_matvec_prequant(L.k.p, L.k.aux, D.fq4_xt.p, meta, k_raw, false, L.k.rows, L.k.cols, n, D.stream, 0);
                tqllm_cuda::fq4_matvec_prequant(L.v.p, L.v.aux, D.fq4_xt.p, meta, v_raw, false, L.v.rows, L.v.cols, n, D.stream, 0);
                tqllm_cuda::fq4_matvec_prequant(L.attn_gate.p, L.attn_gate.aux, D.fq4_xt.p, meta, ag_raw, false,
                                                L.attn_gate.rows, L.attn_gate.cols, n, D.stream, 0);
            } else if (attn_mode != mk::PrepOut::Bf16) {
                linear_prepared(L.q, nr, q_raw, n, attn_mode, all_rows);
                linear_prepared(L.k, nr, k_raw, n, attn_mode, all_rows);
                linear_prepared(L.v, nr, v_raw, n, attn_mode, all_rows);
                linear_prepared(L.attn_gate, nr, ag_raw, n, attn_mode, all_rows);
            } else {
                const bf16 * xh_src = nullptr;
                Basis xh_basis = Basis::Plain;
                linear(L.q, nr, q_raw, n, xh_src, xh_basis, all_rows);
                linear(L.k, nr, k_raw, n, xh_src, xh_basis, all_rows);
                linear(L.v, nr, v_raw, n, xh_src, xh_basis, all_rows);
                linear(L.attn_gate, nr, ag_raw, n, xh_src, xh_basis, all_rows);
            }
            if (quant_kv) {
                mk::prep_qkv_quant(q_raw, size_t(QD),
                                   k_raw, size_t(KD),
                                   v_raw, size_t(KD),
                                   L.q_norm.as<float>(), L.k_norm.as<float>(),
                                   q, st.kc[l].p, st.vc[l].p, kc_s, vc_s,
                                   k_bits_, v_bits_, n, NH, NKV, HD, hp.f_norm_rms_eps, dp, D.stream);
            } else {
                mk::prep_qkv(q_raw, size_t(QD),
                             k_raw, size_t(KD),
                             v_raw, size_t(KD),
                             L.q_norm.as<float>(), L.k_norm.as<float>(),
                             q, kc, vc, n, NH, NKV, HD, rot_dim, hp.f_norm_rms_eps,
                             dp, is_swa, theta, hp.interleaved_rope, ring, D.stream,
                             tree_verify_ ? D.d_tree_dep.as<int>() : nullptr);
            }
            gate_ptr = ag_raw;
            gate_stride = size_t(QD);
        }

        if (HD == 128) {
            const mk::PrepOut o_mode = prep_mode_for(L.o);
            void * o_in = (o_mode == mk::PrepOut::Bf16) ? static_cast<void *>(at) : D.xh.p;
            const int * tdep = tree_verify_ ? D.d_tree_dep.as<int>() : nullptr;
            const uint16_t * tanc = tree_verify_ ? D.d_tree_anc.as<uint16_t>() : nullptr;
            const uint32_t sparse = qsa_ && !is_swa ? qsa_sparse_ : 0u;
            int dense = n;  // dense attention up to the last dense row; qsa_attend writes the sparse rows after it
            while (sparse && dense > 0 && ((sparse >> (dense - 1)) & 1u)) --dense;
            if (dense > 0 && quant_kv) {
                mk::attention_hd128_gated_quant(q, st.kc[l].p, st.vc[l].p, kc_s, vc_s, k_bits_, v_bits_,
                                                gate_ptr, gate_stride, o_in, D.part.as<float>(),
                                                dp, dense, seq_hint, NH, NKV, scale, o_mode, D.stream,
                                                tdep, tanc);
            } else if (dense > 0) {
                mk::attention_hd128_gated(q, kc, vc, gate_ptr, gate_stride, o_in, D.part.as<float>(),
                                          dp, dense, seq_hint, NH, NKV, scale, window, ring, o_mode, D.stream,
                                          tdep, tanc);
            }
            if (sparse) {
                qsa_attend(l, q, gate_ptr, gate_stride, o_in, n, o_mode);
            }
            linear_prepared(L.o, at, pr, n, o_mode, all_rows);
        } else {
            tqllm_cuda::attention_gen256(q, kc, vc, at, D.part.as<float>(), dp, n, seq_hint,
                                         NH, NKV, scale, true, D.stream);
            mk::attn_sigmoid_gate(at, gate_ptr, at, size_t(n) * size_t(QD), D.stream);
            linear_prepared(L.o, at, pr, n, mk::PrepOut::Bf16, all_rows);
        }

        const mk::PrepOut ffn_mode = layer_ffn_prep_mode(l);
        const bool ffn_preq_fq4 = layer_ffn_fq4(l);
        if (ffn_preq_fq4) {
            mk::post_resid_prenorm_prep_fq4(pr, L.attn_post_norm.as<float>(), hp.f_post_norm_eps, norm_offset,
                                            x, L.ffn_norm.as<float>(), hp.f_norm_rms_eps, norm_offset,
                                            D.fq4_xt.p, D.fq4_meta.p, n, H, D.stream);
        } else {
            void * ffn_in = (ffn_mode == mk::PrepOut::Bf16) ? static_cast<void *>(nr) : D.xh.p;
            mk::post_resid_prenorm_prep(pr, L.attn_post_norm.as<float>(), hp.f_post_norm_eps, norm_offset,
                                        x, L.ffn_norm.as<float>(), hp.f_norm_rms_eps, norm_offset,
                                        ffn_in, n, H, ffn_mode, D.stream, part, part_n);
        }

        const mk::PrepOut down_mode = prep_mode_for(L.ffn_down);
        const bool down_preq_fq4 = can_fuse_fq4_ff && is_fq4_tok(L.ffn_down);
        void * down_in = (down_mode == mk::PrepOut::Bf16) ? static_cast<void *>(mlp) : D.xh.p;

        if (L.has_gate_up) {
            if (ffn_preq_fq4) {
                tqllm_cuda::fq4_matvec_prequant(L.gate_up.p, L.gate_up.aux, D.fq4_xt.p,
                                                D.fq4_meta.as<tqllm_cuda::Fq4ActGrp>(), gu, false,
                                                L.gate_up.rows, L.gate_up.cols, n, D.stream, 0);
            } else {
                linear_prepared(L.gate_up, nr, gu, n, ffn_mode, all_rows);
            }
            if (down_preq_fq4) {
                mk::swiglu_prep_fq4(gu, gu + FF, size_t(2 * FF), D.fq4_xt.p, D.fq4_meta.p, D.xh.p, n, FF, D.stream);
            } else {
                mk::swiglu_prep(gu, gu + FF, size_t(2 * FF), down_in, n, FF, down_mode, D.stream);
            }
        } else {
            bf16 * g_raw = gu;
            bf16 * u_raw = gu + size_t(n) * size_t(FF);
            if (ffn_preq_fq4) {
                const auto * meta = D.fq4_meta.as<tqllm_cuda::Fq4ActGrp>();
                tqllm_cuda::fq4_matvec_prequant(L.ffn_gate.p, L.ffn_gate.aux, D.fq4_xt.p, meta, g_raw, false,
                                                L.ffn_gate.rows, L.ffn_gate.cols, n, D.stream, 0);
                tqllm_cuda::fq4_matvec_prequant(L.ffn_up.p, L.ffn_up.aux, D.fq4_xt.p, meta, u_raw, false,
                                                L.ffn_up.rows, L.ffn_up.cols, n, D.stream, 0);
            } else if (ffn_mode != mk::PrepOut::Bf16) {
                linear_prepared(L.ffn_gate, nr, g_raw, n, ffn_mode, all_rows);
                linear_prepared(L.ffn_up, nr, u_raw, n, ffn_mode, all_rows);
            } else {
                const bf16 * xh_src = nullptr;
                Basis xh_basis = Basis::Plain;
                linear(L.ffn_gate, nr, g_raw, n, xh_src, xh_basis, all_rows);
                linear(L.ffn_up, nr, u_raw, n, xh_src, xh_basis, all_rows);
            }
            if (down_preq_fq4) {
                mk::swiglu_prep_fq4(g_raw, u_raw, size_t(FF), D.fq4_xt.p, D.fq4_meta.p, D.xh.p, n, FF, D.stream);
            } else {
                mk::swiglu_prep(g_raw, u_raw, size_t(FF), down_in, n, FF, down_mode, D.stream);
            }
        }

        if (down_preq_fq4) {
            tqllm_cuda::fq4_matvec_prequant(L.ffn_down.p, L.ffn_down.aux, D.fq4_xt.p,
                                            D.fq4_meta.as<tqllm_cuda::Fq4ActGrp>(), pr, false,
                                            L.ffn_down.rows, L.ffn_down.cols, n, D.stream, 0);
        } else {
            linear_prepared(L.ffn_down, mlp, pr, n, down_mode, all_rows);
        }

        const bool need_last_tap = (is_last_rank && drafter_ && capture_feat_ && !skip_feat_tap_ && feat_slot_[l] >= 0);
        bf16 * tap_dst = need_last_tap ? (feat_.as<bf16>() + size_t(feat_slot_[l]) * size_t(H)) : nullptr;
        const size_t tap_stride = tap_dst ? size_t(drafter_->features()) : 0u;
        bool tap_done = false;

        if (l + 1u < l_end) {
            attn_mode = layer_attn_prep_mode(l + 1u);
            attn_preq_fq4 = layer_attn_fq4(l + 1u);
            if (attn_preq_fq4) {
                mk::post_resid_prenorm_prep_fq4(pr, L.ffn_post_norm.as<float>(), hp.f_post_norm_eps, norm_offset,
                                                x, layer_[l + 1u].attn_norm.as<float>(), hp.f_norm_rms_eps, norm_offset,
                                                D.fq4_xt.p, D.fq4_meta.p, n, H, D.stream, tap_dst, tap_stride);
                tap_done = (tap_dst != nullptr);
            } else {
                void * next_in = (attn_mode == mk::PrepOut::Bf16) ? static_cast<void *>(nr) : D.xh.p;
                mk::post_resid_prenorm_prep(pr, L.ffn_post_norm.as<float>(), hp.f_post_norm_eps, norm_offset,
                                            x, layer_[l + 1u].attn_norm.as<float>(), hp.f_norm_rms_eps, norm_offset,
                                            next_in, n, H, attn_mode, D.stream, part, part_n);
            }
        } else if (is_last_rank && head && (all_rows || n == 1)) {
            if (head_fq4_preq) {
                mk::post_resid_prenorm_prep_fq4(pr, L.ffn_post_norm.as<float>(), hp.f_post_norm_eps, norm_offset,
                                                x, out_norm_.as<float>(), hp.f_norm_rms_eps, 0.0f,
                                                D.fq4_xt.p, D.fq4_meta.p, n, H, D.stream, tap_dst, tap_stride);
                tap_done = (tap_dst != nullptr);
            } else {
                void * head_in = (final_head_mode == mk::PrepOut::Bf16) ? static_cast<void *>(nr) : D.xh.p;
                mk::post_resid_prenorm_prep(pr, L.ffn_post_norm.as<float>(), hp.f_post_norm_eps, norm_offset,
                                            x, out_norm_.as<float>(), hp.f_norm_rms_eps, 0.0f,
                                            head_in, n, H, final_head_mode, D.stream, part, part_n);
            }
        } else {
            mk::post_resid_prenorm_prep(pr, L.ffn_post_norm.as<float>(), hp.f_post_norm_eps, norm_offset,
                                        x, nullptr, 0.0f, 0.0f, nullptr, n, H, mk::PrepOut::Bf16, D.stream, part, part_n);
        }
        if (drafter_ && capture_feat_ && !skip_feat_tap_ && feat_slot_[l] >= 0 && !tap_done) {
            if (is_last_rank) {
                const size_t F = size_t(drafter_->features());
                ck(cudaMemcpy2DAsync(feat_.as<bf16>() + size_t(feat_slot_[l]) * size_t(H),
                                     F * sizeof(bf16),
                                     x, size_t(H) * sizeof(bf16),
                                     size_t(H) * sizeof(bf16), size_t(n),
                                     cudaMemcpyDeviceToDevice, D.stream));
            } else {
                const int lt = layer_local_tap_[l];
                ck(cudaMemcpyAsync(D.feat_stage.as<bf16>() + size_t(lt) * stage_stride * size_t(H),
                                   x, size_t(n) * size_t(H) * sizeof(bf16),
                                   cudaMemcpyDeviceToDevice, D.stream));
            }
        }
    }

    if (!is_last_rank || !head) {
        return;
    }
    if (all_rows) {
        if (head_fq4_preq) {
            if (!need_full_logits) {
                uint32_t * out_vamax = d_verify_amax_map_ ? d_verify_amax_map_ : verify_amax_.as<uint32_t>();
                tqllm_cuda::fq4_matvec_prequant_argmax(
                    head_.p, head_.aux, D.fq4_xt.p, D.fq4_meta.as<tqllm_cuda::Fq4ActGrp>(),
                    head_.rows, head_.cols, n, 0u, hp.f_logit_scale, hp.f_final_logit_softcapping,
                    amax_v_.as<float>(), amax_i_.as<uint32_t>(), nullptr, nullptr,
                    out_vamax, d_verify_amax_map_ != nullptr, D.stream);
                return;
            }
            tqllm_cuda::fq4_matvec_prequant(head_.p, head_.aux, D.fq4_xt.p,
                                            D.fq4_meta.as<tqllm_cuda::Fq4ActGrp>(),
                                            vlog_.as<float>(), true, head_.rows, head_.cols, n, D.stream, 0);
        } else {
            linear_head_verify_prepared(nr, final_head_mode, n);
        }
        mk::logit_scale_softcap_argmax_rows(vlog_.as<float>(), n, hp.vocab_size, hp.f_logit_scale,
                                            hp.f_final_logit_softcapping, amax_v_.as<float>(),
                                            amax_i_.as<uint32_t>(), verify_amax_.as<uint32_t>(), D.stream);
        ck(cudaMemcpyAsync(logits_.p, vlog_.as<float>() + size_t(n - 1) * size_t(hp.vocab_size),
                           size_t(hp.vocab_size) * sizeof(float), cudaMemcpyDeviceToDevice, D.stream));
        return;
    }
    if (head_fq4_any) {
        if (n > 1) {
            mk::rms_centered_prep_fq4(x + size_t(n - 1) * size_t(H), out_norm_.as<float>(),
                                      D.fq4_xt.p, D.fq4_meta.p, 1, H, hp.f_norm_rms_eps, 0.0f, D.stream);
        }
        if (!need_full_logits) {
            tqllm_cuda::fq4_matvec_prequant_argmax(
                head_.p, head_.aux, D.fq4_xt.p, D.fq4_meta.as<tqllm_cuda::Fq4ActGrp>(),
                head_.rows, head_.cols, 1, 0u, hp.f_logit_scale, hp.f_final_logit_softcapping,
                amax_v_.as<float>(), amax_i_.as<uint32_t>(), nullptr, nullptr,
                amax_.as<uint32_t>(), false, D.stream);
            return;
        }
        tqllm_cuda::fq4_matvec_prequant(head_.p, head_.aux, D.fq4_xt.p,
                                        D.fq4_meta.as<tqllm_cuda::Fq4ActGrp>(),
                                        logits_.as<float>(), true, head_.rows, head_.cols, 1, D.stream, 0);
        mk::logit_scale_softcap_argmax(logits_.as<float>(), hp.vocab_size, hp.f_logit_scale,
                                       hp.f_final_logit_softcapping, amax_v_.as<float>(),
                                       amax_i_.as<uint32_t>(), amax_.as<uint32_t>(), D.stream);
        return;
    }
    if (n > 1) {
        void * head_in = (final_head_mode == mk::PrepOut::Bf16) ? static_cast<void *>(nr) : D.xh.p;
        mk::rms_centered_prep(x + size_t(n - 1) * size_t(H), out_norm_.as<float>(), head_in,
                              1, H, hp.f_norm_rms_eps, 0.0f, final_head_mode, D.stream, part, part_n);
    }
    linear_head_prepared(nr, final_head_mode);
    mk::logit_scale_softcap_argmax(logits_.as<float>(), hp.vocab_size, hp.f_logit_scale,
                                   hp.f_final_logit_softcapping, amax_v_.as<float>(),
                                   amax_i_.as<uint32_t>(), amax_.as<uint32_t>(), D.stream);
}

bool MuseEngine::uses_mapped_verify_amax(int n, bool head, bool all_rows, bool need_full_logits) const {
    if (!head || !all_rows || need_full_logits || !d_verify_amax_map_) {
        return false;
    }
    if (tp_mode_) {
        return n >= 1 && n <= kMaxVerifyN;
    }
    const int H = int(hp.n_embd);
    return n >= 1 && n <= kMaxVerifyN && H >= 256 && H <= 8192 && (H % 256) == 0 &&
           has_mma_m16n8() && head_.p && head_.type == GGML_FQ4 && head_.layout == 0u;
}

void MuseEngine::forward(const uint32_t * ids, int n, uint32_t pos, bool head, bool all_rows) {
    if (tp_mode_) {
        forward_tp(ids, n, pos, head, all_rows);
        return;
    }
    if (n < 1 || n > rows_ || uint64_t(pos) + uint64_t(n) > context_) {
        throw std::runtime_error("muse: token block outside the context");
    }
    if (ids) {
        for (int i = 0; i < n; ++i) {
            if (ids[i] >= hp.vocab_size) {
                throw std::runtime_error("muse: token id outside the vocabulary");
            }
        }
        if (host_stage_busy_) {
            synchronize();
        }
        std::memcpy(h_tokens_, ids, size_t(n) * sizeof(uint32_t));
    }

    verify_amax_mapped_ready_ = false;
    ensure_slot_kv(cur_slot_, pos + uint32_t(n));

    const int W = int(devs_.size());
    if (ids) {
        h_pos_[0] = int(pos);
        for (int r = 0; r < W; ++r) {
            ScopedRank sr(*this, r);
            ck(cudaMemcpyAsync(cur().dpos.p, h_pos_, sizeof(int), cudaMemcpyHostToDevice, cur().stream));
            if (r == 0) {
                ck(cudaMemcpyAsync(tokens_.p, h_tokens_, size_t(n) * sizeof(uint32_t), cudaMemcpyHostToDevice, cur().stream));
            }
        }
        host_stage_busy_ = true;
    } else {
        for (int r = 0; r < W; ++r) {
            ScopedRank sr(*this, r);
            mk::tp_stage_pos_and_tokens_u32(cur().dpos.as<int>(), int(pos), nullptr, nullptr, 0u, cur().stream);
        }
    }

    const bool need_full_logits = head && !fast_greedy_head_;
    verify_amax_mapped_ready_ = uses_mapped_verify_amax(n, head, all_rows, need_full_logits);
    const bool tree_active = all_rows && tree_verify_;
    drop_old_error();
    const int seq_max = int(pos) + n;
    const uint32_t sparse = qsa_ ? qsa_begin(pos, n) : 0u;
    const bool one_kind = sparse == 0u || sparse == (1u << n) - 1u;  // all rows dense or all sparse
    const bool graph_eligible = head && one_kind && !has_active_images_in_range(pos, n) &&
        ((n == 1 && !all_rows) || (all_rows && n >= 1 && n <= kMaxVerifyN));
    const int mode_key = (cur_slot_ << 4) | (all_rows ? 1 : 0) | (need_full_logits ? 2 : 0) | (tree_active ? 8 : 0) |
                         (sparse ? 4 : 0);
    const int bucket = std::max<int>(640, int(context_));
    const int eager_hint = (n <= kMaxVerifyN) ? bucket : seq_max;
    const DevCtx::MuseGraphKey gkey{n, mode_key, bucket};

    for (int r = 0; r < W; ++r) {
        if (r > 0) {
            copy_rank_to_rank(r - 1, devs_[size_t(r - 1)].x.p, r, devs_[size_t(r)].x.p,
                              size_t(n) * size_t(hp.n_embd) * sizeof(bf16));
        }
        ScopedRank sr(*this, r);
        const bool rank_head = head && (r == W - 1);
        cur().graph_runner.run(
            cur().stream, gkey, qsa_epoch(),
            [&] { forward_rank_body(r, n, bucket, rank_head, all_rows, pos); },
            [&] { forward_rank_body(r, n, eager_hint, rank_head, all_rows, pos); },
            graph_eligible);
    }
    if (qsa_) {
        qsa_end(pos, n);
    }
    if (W == 1) check_launches("muse: a step did not start");

    if (drafter_) {
        const bool tapped = capture_feat_ && !skip_feat_tap_;
        if (tapped && W > 1 && total_remote_taps_ > 0) {
            gather_remote_dflash_features(n);
        }
        feat_rows_ = tapped ? n : 0;
    }
}

void MuseEngine::synchronize() {
    for (int r = 0; r < int(devs_.size()); ++r) {
        ScopedRank sr(*this, r);
        ck(cudaStreamSynchronize(cur().stream));
    }
    host_stage_busy_ = false;
}

EngineMemory MuseEngine::memory_report() const {
    EngineMemory m;
    m.kv_token = context_ > 0 ? kv_total_bytes_ / size_t(context_) : 0u;
    m.kv_device = kv_total_bytes_;
    m.placed_embed = embd_host_bytes_;
    m.placeable_embed = embd_vram_bytes_;
    return m;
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
                                         bool split_layers, const std::vector<uint32_t> & split_at,
                                         bool split_tp, int slots, int embed_host, const MuseLoadOptions & load) {
    auto e = std::make_unique<muse_detail::MuseEngine>(path, tokenizer, context, draft, kv_format, split_layers, split_at,
                                                       std::vector<int>{}, split_tp, slots, embed_host, load.qsa_from, load.image_bytes,
                                                       load.exact, load.exact_strict, load.prefill_int8, load.prefill_fp8);
    if (!load.tree) e->set_tree(false);
    e->set_prompt_cache(load.prompt_cache);
    return e;
}

std::unique_ptr<muse_detail::MuseEngine> make_muse_engine_gguf(const GgufFile & f, const std::string & tokenizer, uint32_t context,
                                              const std::string & draft, const std::string & kv_format,
                                              bool split_layers, const std::vector<uint32_t> & split_at,
                                              const std::vector<int> & device_override, bool split_tp, int slots,
                                              int embed_host, int qsa_from, size_t image_bytes,
                                              bool exact, bool exact_strict,
                                              int prefill_int8, int prefill_fp8) {
    return std::make_unique<muse_detail::MuseEngine>(f, tokenizer, context, draft, kv_format,
                                                     split_layers, split_at, device_override, split_tp, slots, embed_host, qsa_from,
                                                     image_bytes, exact, exact_strict, prefill_int8, prefill_fp8);
}

}  // namespace tqllm
