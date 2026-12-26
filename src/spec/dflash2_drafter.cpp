#include "device_free_cuda.hpp"
#include "core/pinned_host_cuda.hpp"
#include "dflash2_drafter.hpp"

#include "dequant.hpp"
#include "dflash_kernels.cuh"
#include "fp8_gemm.cuh"
#include "gguf.hpp"
#include "hf_arch.hpp"
#include "quant_kernels.cuh"
#include "attention_gen.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace tqllm {
namespace {
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(std::string("DFlash2 drafter: ") + cudaGetErrorString(e)); }

bool dfl_tp_col_split_ok(uint32_t type, uint64_t cols_half) {
    if (type == GGML_TQ3_4S || type == GGML_MXFP8) return false;
    uint64_t blk_e = 0, blk_b = 0;
    if (!gguf_block_layout(type, blk_e, blk_b) || blk_e == 0) return false;
    if ((cols_half % blk_e) != 0) return false;
    if ((type == GGML_TQT || type == GGML_TQT3 || type == GGML_TQ4 || type == GGML_TQ3) && (cols_half % 128u) != 0) return false;
    return true;
}

bool dfl_tp_row_split_ok(uint32_t type, uint64_t cols_full) {
    if (type == GGML_TQ3_4S || type == GGML_MXFP8) return false;
    uint64_t blk_e = 0, blk_b = 0;
    if (!gguf_block_layout(type, blk_e, blk_b) || blk_e == 0) return false;
    return (cols_full % blk_e) == 0;
}

std::vector<char> dfl_slice_rows(uint32_t type, const std::vector<char> & raw, int total_rows, int cols, int row0, int nrows) {
    uint64_t blk_e = 0, blk_b = 0;
    if (!gguf_block_layout(type, blk_e, blk_b) || blk_e == 0 || (uint64_t(cols) % blk_e) != 0)
        throw std::runtime_error("DFlash2 drafter TP: cannot row-slice type " + std::to_string(type));
    const size_t row_b = size_t((uint64_t(cols) / blk_e) * blk_b);
    if (raw.size() != size_t(total_rows) * row_b || row0 < 0 || nrows <= 0 || row0 + nrows > total_rows)
        throw std::runtime_error("DFlash2 drafter TP: row-slice bounds mismatch");
    return std::vector<char>(raw.data() + size_t(row0) * row_b, raw.data() + size_t(row0 + nrows) * row_b);
}

std::vector<char> dfl_slice_cols(uint32_t type, const std::vector<char> & raw, int rows, int total_cols, int col0, int ncols) {
    uint64_t blk_e = 0, blk_b = 0;
    if (!gguf_block_layout(type, blk_e, blk_b) || blk_e == 0 ||
        (uint64_t(total_cols) % blk_e) != 0 || (uint64_t(col0) % blk_e) != 0 || (uint64_t(ncols) % blk_e) != 0)
        throw std::runtime_error("DFlash2 drafter TP: cannot col-slice type " + std::to_string(type));
    const size_t full_rb = size_t((uint64_t(total_cols) / blk_e) * blk_b);
    const size_t col_off = size_t((uint64_t(col0) / blk_e) * blk_b);
    const size_t sub_rb = size_t((uint64_t(ncols) / blk_e) * blk_b);
    if (raw.size() != size_t(rows) * full_rb || col0 < 0 || ncols <= 0 || col0 + ncols > total_cols)
        throw std::runtime_error("DFlash2 drafter TP: col-slice bounds mismatch");
    std::vector<char> out(size_t(rows) * sub_rb);
    for (int r = 0; r < rows; ++r)
        std::memcpy(out.data() + size_t(r) * sub_rb, raw.data() + size_t(r) * full_rb + col_off, sub_rb);
    return out;
}
}

static size_t align16(size_t v) { return (v + 15) / 16 * 16; }

cudaError_t (*Dflash2Drafter::device_malloc)(void **, size_t) = [](void ** p, size_t bytes) { return cudaMalloc(p, bytes); };
cudaError_t (*Dflash2Drafter::device_free)(void *) = [](void * p) { return cudaFree(p); };

void * Dflash2Drafter::dev(size_t bytes) {
    void * p = nullptr;
    ck(device_malloc(&p, std::max<size_t>(bytes, 16)));
    owned_.push_back(p); bytes_ += bytes;
    return p;
}

void * Dflash2Drafter::dev_tp1(size_t bytes) {
    void * p = nullptr;
    ck(cudaMalloc(&p, std::max<size_t>(bytes, 16)));
    tp1_.owned.push_back(p); tp1_.bytes += bytes;
    return p;
}

void Dflash2Drafter::free_dev(void * p, size_t bytes) {
    if (!p) return;
    const auto it = std::find(owned_.begin(), owned_.end(), p);
    if (it != owned_.end()) owned_.erase(it);
    (void) device_free(p);
    bytes_ = bytes_ >= bytes ? bytes_ - bytes : 0;
}

template <class T>
void Dflash2Drafter::realloc_dev(T *& ptr, size_t & cap_elems, size_t need_elems) {
    if (cap_elems >= need_elems) return;
    T * grown = nullptr;
    const auto grow = [&] { grown = static_cast<T *>(dev(need_elems * sizeof(T))); };
    const bool fits = fits_on_card(grow);
    const size_t had = cap_elems;
    if (ptr) {
        ck(cudaStreamSynchronize(s_));
        invalidate_graphs();
        free_dev(ptr, had * sizeof(T));
        ptr = nullptr;
        cap_elems = 0;
    }
    if (!fits && !fits_on_card(grow)) {  // not even in the place of the old one: back to the old size
        if (had) ptr = static_cast<T *>(dev(had * sizeof(T)));
        cap_elems = had;
        throw std::runtime_error("DFlash2 drafter: out of memory");
    }
    ptr = grown;
    cap_elems = need_elems;
}

void Dflash2Drafter::invalidate_graphs() {
    graph_room_.dropped();
    if (!has_graphs()) return;
    ck(cudaStreamSynchronize(s_));
    if (tp2_ && tp1_.s) {
        int prev = 0;
        const bool ok = (cudaGetDevice(&prev) == cudaSuccess);
        ck(cudaSetDevice(tp1_.dev));
        ck(cudaStreamSynchronize(tp1_.s));
        if (ok) ck(cudaSetDevice(prev));
    }
    for (auto & kv : graphs_) cudaGraphExecDestroy(kv.second);
    for (auto & kv : inj_graphs_) cudaGraphExecDestroy(kv.second);
    for (auto & kv : multi_graphs_) cudaGraphExecDestroy(kv.second);
    for (auto & kv : multi_inj_graphs_) cudaGraphExecDestroy(kv.second);
    graphs_.clear();
    inj_graphs_.clear();
    multi_graphs_.clear();
    multi_inj_graphs_.clear();
}

Dflash2Drafter::~Dflash2Drafter() {
    int saved_dev = -1;
    const bool have_saved = (cudaGetDevice(&saved_dev) == cudaSuccess);
    if (tp2_) {
        (void) cudaSetDevice(tp_dev0_);
    }
    for (auto & kv : graphs_) cudaGraphExecDestroy(kv.second);
    for (auto & kv : inj_graphs_) cudaGraphExecDestroy(kv.second);
    for (auto & kv : multi_graphs_) cudaGraphExecDestroy(kv.second);
    for (auto & kv : multi_inj_graphs_) cudaGraphExecDestroy(kv.second);
    if (tp_fork_ev_) cudaEventDestroy(tp_fork_ev_);
    for (int p = 0; p < 2; ++p) {
        if (tp0_step_ev_[p]) cudaEventDestroy(tp0_step_ev_[p]);
    }
    for (void * p : owned_) cudaFree(p);
    if (tp1_.dev >= 0) {
        (void) cudaSetDevice(tp1_.dev);
        if (tp_join_ev_) cudaEventDestroy(tp_join_ev_);
        if (tp1_.h2d_ev) cudaEventDestroy(tp1_.h2d_ev);
        for (int p = 0; p < 2; ++p) {
            if (tp1_.step_ev[p]) cudaEventDestroy(tp1_.step_ev[p]);
        }
        for (void * p : tp1_.owned) cudaFree(p);
    }
    if (h_io_) cudaFreeHost(h_io_);
    for (int r = 0; r < 2; ++r) {
        for (int p = 0; p < 2; ++p) {
            if (h_tp_ar_[r][p]) cudaFreeHost(h_tp_ar_[r][p]);
        }
    }
    if (h_tp_inj_) cudaFreeHost(h_tp_inj_);
    if (mhost_inj_) cudaFreeHost(mhost_inj_);
    if (mhost_drf_) cudaFreeHost(mhost_drf_);
    if (inj_h2d_done_) cudaEventDestroy(inj_h2d_done_);
    if (drf_h2d_done_) cudaEventDestroy(drf_h2d_done_);
    if (have_saved && saved_dev >= 0) (void) cudaSetDevice(saved_dev);
}

void * Dflash2Drafter::host_pin(void *& ptr, size_t & cap, size_t bytes) {
    if (cap < bytes) {
        if (ptr) ck(cudaFreeHost(ptr));
        ptr = nullptr;
        cap = 0;
        ck(tqllm::pin_host(&ptr, std::max<size_t>(bytes, 256)));
        cap = std::max<size_t>(bytes, 256);
    }
    return ptr;
}

Dflash2Drafter::Dflash2Drafter(const std::string & path, int target_hidden, int vocab, float eps, cudaStream_t stream,
                               int shortlist_k, const uint32_t * shortlist_map)
    : s_(stream ? stream : cudaStreamPerThread), hidden_(target_hidden), vocab_(vocab),
      shortlist_k_(shortlist_k), shortlist_map_(shortlist_map), eps_(eps) {
    const auto f = gguf_open(path);
    const std::string A = "dflash.";
    if (f.whole(A + "embedding_length") != hidden_) throw std::runtime_error("DFlash2 drafter: hidden size differs from the target");
    if (f.tensors.count("markov_w1.weight")) throw std::runtime_error("DFlash2 drafter: a DSpark file (not supported by this module)");
    ffn_ = f.whole(A + "feed_forward_length", 1); heads_ = f.whole(A + "attention.head_count", 1);
    kvheads_ = f.whole(A + "attention.head_count_kv", 1); hd_ = f.whole(A + "attention.key_length");
    block_ = f.whole(A + "block_size", 1); group_ = f.whole(A + "conv_group_size", 1);
    window_ = f.whole_or(A + "attention.sliding_window", 0); rank_ = f.whole(A + "selector_rank", 1);
    theta_ = float(f.real(A + "rope.freq_base"));
    mask_id_ = f.token_in("tokenizer.ggml.mask_token_id", uint64_t(vocab_));
    if (f.has(A + "tap_mode") && f.str(A + "tap_mode") == "next_attn_mix") next_attn_mix_ = true;
    if (hd_ != 128 || f.whole(A + "selector_top_k") != 16 || f.whole(A + "conv_kernel_size") != 2 || block_ > 16 || window_ <= 0 || window_ > 1 << 24 || f.whole(A + "block_count") > kMostLayers || heads_ % kvheads_ || hidden_ % group_)
        throw std::runtime_error("DFlash2 drafter: unsupported shape");
    for (double v : dflash2_target_layers_from_gguf(f.kv.at(A + "target_layers").arr, hidden_))
        if (!(v >= 1 && v <= 65536) || v != std::floor(v)) throw std::runtime_error("DFlash2 drafter: " + A + "target_layers holds no layer number");
        else layers_.push_back(int(v) - 1);  // one-based in the GGUF; the target checks them against its own layer count
    if (layers_.empty()) throw std::runtime_error("DFlash2 drafter: " + A + "target_layers is empty");
    check_int_product("DFlash2 drafter: " + A + "attention.head_count x attention.key_length", {heads_, hd_, 3});
    check_int_product("DFlash2 drafter: 2 x " + A + "feed_forward_length", {2, ffn_});
    check_int_product("DFlash2 drafter: " + A + "target_layers x embedding_length", {int64_t(layers_.size()), hidden_});
    check_int_product("DFlash2 drafter: " + A + "block_count x the key and value rows", {f.whole(A + "block_count", 1), 2, kvheads_, hd_});
    const int H = hidden_, nf = int(layers_.size()), qd = heads_ * hd_, kd = kvheads_ * hd_, nl = f.whole(A + "block_count", 1);

    const Upload up = [this](const void * h, size_t b) { void * d = dev(b); ck(cudaMemcpy(d, h, b, cudaMemcpyHostToDevice)); return static_cast<const void *>(d); };
    auto format = [](uint32_t type) {
        const WeightFormat * wf = weight_format(type);
        if (!wf || wf->basis() != Basis::Plain)
            throw std::runtime_error("DFlash2 drafter: weight type " + std::to_string(type) + " not supported (Q4_0 / Q8_0 / K-quant files)");
        return wf;
    };
    // row-concatenated tensors -> one device matrix per run of equal types (Plain-basis formats only: no input rotation)
    auto rows_of = [&](const std::vector<std::string> & names, int cols, bool to_u4h = false) {
        Rows out; out.cols = cols;
        std::vector<char> raw; int rows = 0; uint32_t type = 0;
        auto flush = [&] {
            if (!rows) return;
            if (to_u4h && (type == 8 || type == 6) && cols % 64 == 0) {
                std::vector<void *> tmp;
                const Upload tmp_up = [&](const void * h, size_t b) {
                    void * d = nullptr; ck(cudaMalloc(&d, b)); ck(cudaMemcpy(d, h, b, cudaMemcpyHostToDevice));
                    tmp.push_back(d); return static_cast<const void *>(d);
                };
                const Mat i8 = format(type)->load(raw, rows, cols, tmp_up, s_);
                if (i8.type == 1000) {
                    const int64_t nel = int64_t(rows) * cols;
                    void * w4 = dev(size_t(nel / 2));
                    void * sm = dev(size_t(nel / 32) * 4);
                    tqllm_cuda::u4h_from_i8h(static_cast<const int8_t *>(i8.p), static_cast<const __half *>(i8.aux),
                                             static_cast<uint8_t *>(w4), static_cast<__half2 *>(sm), nel, s_);
                    ck(cudaStreamSynchronize(s_));
                    for (void * p : tmp) cudaFree(p);
                    tqllm_cuda::u4h_tune(static_cast<const uint8_t *>(w4), static_cast<const __half2 *>(sm), rows, cols, s_);
                    out.parts.push_back(Mat{w4, 1001, rows, cols, sm, format(1001)});
                    raw.clear(); rows = 0;
                    return;
                }
                for (void * p : tmp) cudaFree(p);
            }
            Mat loaded = format(type)->load(raw, rows, cols, up, s_);
            if (loaded.type == GGML_FQ4) loaded.layout = 1u;  // W4A16 drafter: per-256-group activation quantization
            if (loaded.type == 1018) tile_dense(loaded, s_);
            out.parts.push_back(loaded);
            raw.clear(); rows = 0;
        };
        for (const auto & n : names) {
            const auto & t = f.tensors.at(n);
            if (!gguf_is_matrix(t) || int(t.ne[0]) != cols) throw std::runtime_error("DFlash2 drafter: unexpected shape for " + n);
            if (rows && t.type != type) flush();
            type = t.type; rows += int(t.ne[1]); out.rows += int(t.ne[1]);
            const auto b = f.read(t); raw.insert(raw.end(), b.begin(), b.end());
        }
        flush();
        return out;
    };
    auto mat = [&](const std::string & name, int cols, bool to_u4h = false) {
        Rows r = rows_of({name}, cols, to_u4h);
        return r.parts.at(0);
    };
    auto f32 = [&](const std::string & n, size_t count) {
        const auto & t = f.tensors.at(n); const auto b = f.read(t);
        std::vector<float> v(count); dequantize_host(t.type, b.data(), v.data(), int64_t(count));
        return static_cast<const float *>(up(v.data(), count * 4));
    };
    auto bf16_table = [&](const std::string & n) {  // [rank][vocab] in the GGUF -> [vocab][rank] BF16
        const auto & t = f.tensors.at(n); const auto b = f.read(t);
        const int64_t rk = int64_t(t.ne[0]), vc = int64_t(t.ne[1]);
        if (rk != rank_) throw std::runtime_error("DFlash2 drafter: selector rank differs in " + n);
        std::vector<float> v(size_t(rk * vc)); dequantize_host_rows(t.type, b.data(), b.size(), v.data(), vc, rk);
        std::vector<__nv_bfloat16> o(v.size()); for (size_t i = 0; i < v.size(); ++i) o[i] = __float2bfloat16_rn(v[i]);
        return static_cast<const __nv_bfloat16 *>(up(o.data(), o.size() * 2));
    };
    fc_ = mat("fc.weight", nf * H);
    enc_norm_ = f32("enc.output_norm.weight", size_t(H)); out_norm_ = f32("output_norm.weight", size_t(H));
    sel_hidden_ = mat("selector_hidden.weight", H);
    sel_prev_ = bf16_table("selector_predecessor.weight"); sel_next_ = bf16_table("selector_successor.weight");
    std::vector<std::string> kv_names;
    // the ring holds the window plus a block and slack (multiple of 64, as attention_gen128 requires)
    ring_ = (window_ + 64 + block_ + 64 + 63) / 64 * 64;
    sharded_owned_begin_ = owned_.size();
    const size_t sharded_b0 = bytes_;
    const bool dfl_u4h = false;
    for (int l = 0; l < nl; ++l) {
        const auto p = "blk." + std::to_string(l) + ".";
        Layer y;
        y.attn_norm = f32(p + "attn_norm.weight", size_t(H)); y.q_norm = f32(p + "attn_q_norm.weight", size_t(hd_));
        y.k_norm = f32(p + "attn_k_norm.weight", size_t(hd_)); y.ffn_norm = f32(p + "ffn_norm.weight", size_t(H));
        y.attn_conv_base = f32(p + "attn_conv_base", size_t(H) * 4); y.ffn_conv_base = f32(p + "ffn_conv_base", size_t(H) * 4);
        y.conv_attn = mat(p + "attn_conv_proj.weight", H); y.conv_ffn = mat(p + "ffn_conv_proj.weight", H);
        y.w_qkv = rows_of({p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"}, H, dfl_u4h);
        y.wo = mat(p + "attn_output.weight", qd, dfl_u4h);
        y.w_gu = rows_of({p + "ffn_gate.weight", p + "ffn_up.weight"}, H, dfl_u4h);
        y.down = mat(p + "ffn_down.weight", ffn_, dfl_u4h);
        y.kc = static_cast<__nv_bfloat16 *>(dev(size_t(ring_) * kd * 2)); y.vc = static_cast<__nv_bfloat16 *>(dev(size_t(ring_) * kd * 2));
        L_.push_back(y);
        kv_names.push_back(p + "attn_k.weight"); kv_names.push_back(p + "attn_v.weight");
    }
    w_kv_all_ = rows_of(kv_names, H, false);  // [l0 k | l0 v | l1 k | ...] for the injection's one projection
    sharded_owned_end_ = owned_.size();
    sharded_owned_bytes_ = bytes_ - sharded_b0;
    conv_rows_ = L_[0].conv_attn.rows;
    const size_t B = size_t(block_), bh = B * H * 2;
    x_ = static_cast<__nv_bfloat16 *>(dev(bh)); r_ = static_cast<__nv_bfloat16 *>(dev(bh)); a_ = static_cast<__nv_bfloat16 *>(dev(bh));
    b_ = static_cast<__nv_bfloat16 *>(dev(bh)); te_ = static_cast<__nv_bfloat16 *>(dev(bh));
    t_ = static_cast<__nv_bfloat16 *>(dev(B * size_t(std::max(L_[0].w_qkv.rows, L_[0].w_gu.rows)) * 2));
    o_ = static_cast<__nv_bfloat16 *>(dev(B * qd * 2)); q_ = static_cast<__nv_bfloat16 *>(dev(B * qd * 2));
    act_ = static_cast<__nv_bfloat16 *>(dev(B * ffn_ * 2));
    dyn_ = static_cast<__nv_bfloat16 *>(dev(B * conv_rows_ * 2)); dynf_ = static_cast<__nv_bfloat16 *>(dev(B * conv_rows_ * 2));
    gate_ = static_cast<__nv_bfloat16 *>(dev(B * rank_ * 2));
    const int head_vocab = shortlist_k_ > 0 ? shortlist_k_ : vocab_;
    const size_t max_xh = B * size_t(std::max({nf * H, qd, ffn_}));
    xh_ = static_cast<__half *>(dev(max_xh * 2)); xh_cap_ = max_xh;
    const size_t max_fq4_cols = (std::max({size_t(H), size_t(qd), size_t(ffn_)}) + 255u) & ~size_t(255u);
    fq4_xt_ = dev(16u * max_fq4_cols);
    fq4_meta_ = dev(16u * (max_fq4_cols >> 8) * sizeof(tqllm_cuda::Fq4ActGrp));
    const size_t max_py = B * size_t(std::max({L_[0].w_qkv.rows, L_[0].w_gu.rows, w_kv_all_.rows}));
    part_y_ = static_cast<__nv_bfloat16 *>(dev(max_py * 2)); part_y_cap_ = max_py;
    grow_inject(block_);
    part_ = static_cast<float *>(dev(size_t(tqllm_cuda::attention_gen_partial_floats(heads_, ring_, block_)) * 4));
    logits_ = static_cast<float *>(dev(B * size_t(head_vocab) * 4));
    vals_ = static_cast<float *>(dev(B * 16 * 4)); idx_ = static_cast<uint32_t *>(dev(B * 16 * 4));
    score_ = static_cast<float *>(dev(B * 256 * 4)); tok_ = static_cast<uint32_t *>(dev(B * 4));
    blk_tok_ = static_cast<uint32_t *>(dev(B * sizeof(uint32_t)));
    {
        std::vector<uint32_t> init_blk(B, mask_id_);
        ck(cudaMemcpyAsync(blk_tok_, init_blk.data(), B * sizeof(uint32_t), cudaMemcpyHostToDevice, s_));
    }
    anchor_dev_ = blk_tok_;
    tree_dev_ = static_cast<Dflash2TreeDraft *>(dev(sizeof(Dflash2TreeDraft)));
    topk_scratch_bytes_ = std::max(size_t(B) * 64 * 16 * 8, tqllm_cuda::u4h_topk16_scratch_bytes(B));
    topk_scratch_ = dev(topk_scratch_bytes_); pos_ = static_cast<int *>(dev(2 * sizeof(int)));
    ck(tqllm::pin_host(reinterpret_cast<void **>(&h_io_), sizeof(PinnedIo)));
}

void Dflash2Drafter::mm(const Mat & m, const __nv_bfloat16 * x, __nv_bfloat16 * y, int n) {
    if (m.type == GGML_FQ4 && n <= 64 && tqllm::has_mma_m16n8()) {
        tqllm_cuda::fq4_matvec_bf16(m.p, m.aux, x, y, false, m.rows, m.cols, n, m.layout, s_, 0);
        return;
    }
    if (m.type == 30 && n <= 64 && (m.cols % 32) == 0 && tqllm::has_mma_m16n8() &&
        ((reinterpret_cast<uintptr_t>(m.p) | reinterpret_cast<uintptr_t>(x)) & 15u) == 0u) {
        tqllm_cuda::fp_matvec_bf16(m.p, x, y, false, m.rows, m.cols, n, s_, 0);
        return;
    }
    const size_t need = size_t(n) * m.cols;
    realloc_dev(xh_, xh_cap_, need);
    tqllm_cuda::bf16_to_h(x, xh_, int(need), s_);
    if (n > 64 && n <= 2048 && m.type != 1018 && m.type != GGML_FQ4 &&
        tqllm_cuda::Fp8Gemm::mxfp8_supported() && (m.cols % 32) == 0 && (m.rows % 16) == 0) {
        const size_t fr = fp8_ ? 0 : tqllm::driver_free_bytes();
        const size_t max_rows = std::max({size_t(hidden_), size_t(w_kv_all_.rows), size_t(L_[0].w_qkv.rows), size_t(L_[0].w_gu.rows)});
        const size_t max_cols = std::max({size_t(fc_.cols), size_t(ffn_), size_t(heads_ * hd_)});
        const size_t res_cap = fr >= (size_t(4) << 30) ? (size_t(512) << 20) : (size_t(384) << 20);
        // FP8 is optional: its buffers (weights as FP8 and as FP16, activations, the kept weights, cuBLAS work space) must
        // fit and leave 1 GiB for the recorded step graphs and an image
        const size_t fp8_bytes = 3 * max_rows * max_cols + max_cols * 2048 + res_cap + (size_t(64) << 20);
        const bool have_room = fp8_ || fr >= fp8_bytes + (size_t(1) << 30);
        if (have_room) {
            if (!fp8_) {
                fp8_ = std::make_unique<tqllm_cuda::Fp8Gemm>();
                fp8_->init(max_rows * max_cols, size_t(max_cols) * 2048, int(max_rows), 2048, res_cap);
            }
            const __half * whp = nullptr;
            if (!fp8_->cached(m.p)) {
                const size_t wneed = size_t(m.rows) * m.cols;
                realloc_dev(fp8_tmp_, fp8_tmp_cap_, wneed);
                m.fmt->dequant_h(m, fp8_tmp_, s_);
                whp = fp8_tmp_;
            }
            fp8_->quant_x(xh_, m.cols, n, m.cols, s_);
            fp8_->gemm_bf16(m.p, whp, m.rows, m.cols, n, y, m.rows, s_);
            return;
        }
    }
    if ((n > 64 || (m.type == 1018 && n > 24)) && m.fmt->gemm(m, xh_, y, n, s_)) return;
    const int step = std::max(8, m.fmt->max_exact_cols());
    for (int c0 = 0; c0 < n; c0 += step)
        m.fmt->matvec(m, xh_ + size_t(c0) * m.cols, y + size_t(c0) * m.rows, std::min(step, n - c0), s_);
}

void Dflash2Drafter::mm(const Rows & m, const __nv_bfloat16 * x, __nv_bfloat16 * y, int n) {
    if (m.parts.size() == 1) { mm(m.parts[0], x, y, n); return; }
    size_t most = 0; for (const auto & p : m.parts) most = std::max(most, size_t(p.rows));
    realloc_dev(part_y_, part_y_cap_, most * size_t(n));
    int off = 0;
    for (const auto & p : m.parts) {  // each part's [n][p.rows] into its column range of y [n][m.rows]
        mm(p, x, part_y_, n);
        ck(cudaMemcpy2DAsync(y + off, size_t(m.rows) * 2, part_y_, size_t(p.rows) * 2, size_t(p.rows) * 2, size_t(n), cudaMemcpyDeviceToDevice, s_));
        off += p.rows;
    }
}

void Dflash2Drafter::mm_preq(const Mat & m, __nv_bfloat16 * y, int n) {
    tqllm_cuda::fq4_matvec_prequant(m.p, m.aux, fq4_xt_, static_cast<const tqllm_cuda::Fq4ActGrp *>(fq4_meta_),
                                    y, false, m.rows, m.cols, n, s_, 0);
}

void Dflash2Drafter::mm_preq(const Rows & m, __nv_bfloat16 * y, int n) {
    mm_preq(m.parts[0], y, n);
}

void Dflash2Drafter::mm_tp1(const Mat & m, const __nv_bfloat16 * x, __nv_bfloat16 * y, int n) {
    if (m.type == GGML_FQ4 && n <= 64 && tqllm::has_mma_m16n8()) {
        tqllm_cuda::fq4_matvec_bf16(m.p, m.aux, x, y, false, m.rows, m.cols, n, m.layout, tp1_.s, 0);
        return;
    }
    if (m.type == 30 && n <= 64 && (m.cols % 32) == 0 && tqllm::has_mma_m16n8() &&
        ((reinterpret_cast<uintptr_t>(m.p) | reinterpret_cast<uintptr_t>(x)) & 15u) == 0u) {
        tqllm_cuda::fp_matvec_bf16(m.p, x, y, false, m.rows, m.cols, n, tp1_.s, 0);
        return;
    }
    const size_t need = size_t(n) * size_t(m.cols);
    if (tp1_.xh_cap < need) {
        ck(cudaStreamSynchronize(tp1_.s));
        invalidate_graphs();
        tp1_.xh = static_cast<__half *>(dev_tp1(need * sizeof(__half)));
        tp1_.xh_cap = need;
    }
    tqllm_cuda::bf16_to_h(x, tp1_.xh, int(need), tp1_.s);
    if (n > 64 && m.fmt->gemm(m, tp1_.xh, y, n, tp1_.s)) return;
    const int step = std::max(8, m.fmt->max_exact_cols());
    for (int c0 = 0; c0 < n; c0 += step)
        m.fmt->matvec(m, tp1_.xh + size_t(c0) * m.cols, y + size_t(c0) * m.rows, std::min(step, n - c0), tp1_.s);
}

void Dflash2Drafter::mm_tp1(const Rows & m, const __nv_bfloat16 * x, __nv_bfloat16 * y, int n) {
    if (m.parts.size() == 1) { mm_tp1(m.parts[0], x, y, n); return; }
    size_t most = 0; for (const auto & p : m.parts) most = std::max(most, size_t(p.rows));
    if (tp1_.part_y_cap < most * size_t(n)) {
        ck(cudaStreamSynchronize(tp1_.s));
        invalidate_graphs();
        tp1_.part_y = static_cast<__nv_bfloat16 *>(dev_tp1(most * size_t(n) * sizeof(__nv_bfloat16)));
        tp1_.part_y_cap = most * size_t(n);
    }
    int off = 0;
    for (const auto & p : m.parts) {
        mm_tp1(p, x, tp1_.part_y, n);
        ck(cudaMemcpy2DAsync(y + off, size_t(m.rows) * 2, tp1_.part_y, size_t(p.rows) * 2, size_t(p.rows) * 2, size_t(n),
                             cudaMemcpyDeviceToDevice, tp1_.s));
        off += p.rows;
    }
}

bool Dflash2Drafter::enable_tp2(const std::string & path, int dev0, int dev1, cudaStream_t s1, bool p2p_uva,
                                EmbedDevFn embed_dev, HeadTopkTp2Fn head_topk_tp2) {
    if (tp2_) return true;
    if (!embed_dev || !head_topk_tp2 || dev0 < 0 || dev1 < 0 || !s1) return false;
    if ((heads_ % 2) != 0 || (kvheads_ % 2) != 0 || (ffn_ % 2) != 0 || L_.empty()) return false;

    const auto f = gguf_open(path);
    const int H = hidden_;
    const int nl = int(L_.size());
    const int heads_loc = heads_ / 2;
    const int kvheads_loc = kvheads_ / 2;
    const int qd = heads_ * hd_, qd_loc = heads_loc * hd_;
    const int kd = kvheads_ * hd_, kd_loc = kvheads_loc * hd_;
    const int ffn_loc = ffn_ / 2;

    for (int l = 0; l < nl; ++l) {
        const auto p = "blk." + std::to_string(l) + ".";
        if (!dfl_tp_row_split_ok(f.tensors.at(p + "attn_q.weight").type, uint64_t(H)) ||
            !dfl_tp_row_split_ok(f.tensors.at(p + "attn_k.weight").type, uint64_t(H)) ||
            !dfl_tp_row_split_ok(f.tensors.at(p + "attn_v.weight").type, uint64_t(H)) ||
            !dfl_tp_row_split_ok(f.tensors.at(p + "ffn_gate.weight").type, uint64_t(H)) ||
            !dfl_tp_row_split_ok(f.tensors.at(p + "ffn_up.weight").type, uint64_t(H)) ||
            !dfl_tp_col_split_ok(f.tensors.at(p + "attn_output.weight").type, uint64_t(qd_loc)) ||
            !dfl_tp_col_split_ok(f.tensors.at(p + "ffn_down.weight").type, uint64_t(ffn_loc))) {
            return false;
        }
    }

    ck(cudaSetDevice(dev0));
    ck(cudaStreamSynchronize(s_));
    invalidate_graphs();

    if (sharded_owned_end_ > sharded_owned_begin_ && sharded_owned_end_ <= owned_.size()) {
        for (size_t i = sharded_owned_begin_; i < sharded_owned_end_; ++i) {
            cudaFree(owned_[i]);
        }
        owned_.erase(owned_.begin() + ptrdiff_t(sharded_owned_begin_),
                     owned_.begin() + ptrdiff_t(sharded_owned_end_));
        bytes_ = bytes_ >= sharded_owned_bytes_ ? (bytes_ - sharded_owned_bytes_) : 0;
    }
    sharded_owned_begin_ = sharded_owned_end_ = sharded_owned_bytes_ = 0;
    L_.clear();
    rings_.clear();
    w_kv_all_ = Rows{};

    tp_dev0_ = dev0;
    tp2_p2p_ = p2p_uva && (dev0 != dev1);
    tp1_.dev = dev1;
    tp1_.s = s1;
    graph_room_.peer = {s1, dev1};
    embed_dev_ = std::move(embed_dev);
    head_topk_tp2_ = std::move(head_topk_tp2);

    auto format = [](uint32_t type) {
        const WeightFormat * wf = weight_format(type);
        if (!wf || wf->basis() != Basis::Plain)
            throw std::runtime_error("DFlash2 drafter TP: unsupported weight type " + std::to_string(type));
        return wf;
    };
    const Upload up0 = [this](const void * h, size_t b) {
        void * d = dev(b); ck(cudaMemcpy(d, h, b, cudaMemcpyHostToDevice)); return static_cast<const void *>(d);
    };
    const Upload up1 = [this](const void * h, size_t b) {
        void * d = dev_tp1(b); ck(cudaMemcpy(d, h, b, cudaMemcpyHostToDevice)); return static_cast<const void *>(d);
    };
    auto read_f32 = [&](const std::string & name, size_t count) {
        const auto & t = f.tensors.at(name);
        const auto b = f.read(t);
        std::vector<float> v(count);
        dequantize_host(t.type, b.data(), v.data(), int64_t(count));
        return v;
    };
    auto load_mat_raw = [&](uint32_t type, const std::vector<char> & raw, int rows, int cols,
                            const Upload & up_fn, cudaStream_t st) {
        Mat m = format(type)->load(raw, rows, cols, up_fn, st);
        if (m.type == GGML_FQ4) m.layout = 1u;
        return m;
    };
    auto load_rows_slices = [&](const std::vector<std::pair<uint32_t, std::vector<char>>> & slices,
                                const std::vector<int> & slice_rows, int cols,
                                const Upload & up_fn, cudaStream_t st) {
        Rows out; out.cols = cols;
        std::vector<char> raw; int rows = 0; uint32_t cur_t = 0;
        auto flush = [&] {
            if (!rows) return;
            out.parts.push_back(load_mat_raw(cur_t, raw, rows, cols, up_fn, st));
            raw.clear(); rows = 0;
        };
        for (size_t i = 0; i < slices.size(); ++i) {
            const uint32_t t = slices[i].first;
            if (rows && t != cur_t) flush();
            cur_t = t;
            rows += slice_rows[i];
            out.rows += slice_rows[i];
            raw.insert(raw.end(), slices[i].second.begin(), slices[i].second.end());
        }
        flush();
        return out;
    };

    L_.resize(size_t(nl));
    tp1_.L.resize(size_t(nl));
    std::vector<std::pair<uint32_t, std::vector<char>>> kv_slices[2];
    std::vector<int> kv_slice_rows[2];

    for (int l = 0; l < nl; ++l) {
        const auto p = "blk." + std::to_string(l) + ".";
        const auto n_attn = read_f32(p + "attn_norm.weight", size_t(H));
        const auto n_q = read_f32(p + "attn_q_norm.weight", size_t(hd_));
        const auto n_k = read_f32(p + "attn_k_norm.weight", size_t(hd_));
        const auto n_ffn = read_f32(p + "ffn_norm.weight", size_t(H));
        const auto cb_attn = read_f32(p + "attn_conv_base", size_t(H) * 4);
        const auto cb_ffn = read_f32(p + "ffn_conv_base", size_t(H) * 4);

        const auto & t_ca = f.tensors.at(p + "attn_conv_proj.weight");
        const auto & t_cf = f.tensors.at(p + "ffn_conv_proj.weight");
        const auto raw_ca = f.read(t_ca);
        const auto raw_cf = f.read(t_cf);

        const auto & tq = f.tensors.at(p + "attn_q.weight");
        const auto & tk = f.tensors.at(p + "attn_k.weight");
        const auto & tv = f.tensors.at(p + "attn_v.weight");
        const auto & to = f.tensors.at(p + "attn_output.weight");
        const auto & tfg = f.tensors.at(p + "ffn_gate.weight");
        const auto & tfu = f.tensors.at(p + "ffn_up.weight");
        const auto & tfd = f.tensors.at(p + "ffn_down.weight");
        const auto rq = f.read(tq), rk = f.read(tk), rv = f.read(tv), ro = f.read(to);
        const auto rfg = f.read(tfg), rfu = f.read(tfu), rfd = f.read(tfd);

        for (int r = 0; r < 2; ++r) {
            const int d = (r == 0) ? dev0 : dev1;
            cudaStream_t st = (r == 0) ? s_ : tp1_.s;
            const Upload & up_fn = (r == 0) ? up0 : up1;
            Layer & y = (r == 0) ? L_[size_t(l)] : tp1_.L[size_t(l)];
            ck(cudaSetDevice(d));

            y.attn_norm = static_cast<const float *>(up_fn(n_attn.data(), n_attn.size() * 4));
            y.q_norm = static_cast<const float *>(up_fn(n_q.data(), n_q.size() * 4));
            y.k_norm = static_cast<const float *>(up_fn(n_k.data(), n_k.size() * 4));
            y.ffn_norm = static_cast<const float *>(up_fn(n_ffn.data(), n_ffn.size() * 4));
            y.attn_conv_base = static_cast<const float *>(up_fn(cb_attn.data(), cb_attn.size() * 4));
            y.ffn_conv_base = static_cast<const float *>(up_fn(cb_ffn.data(), cb_ffn.size() * 4));
            y.conv_attn = load_mat_raw(t_ca.type, raw_ca, int(t_ca.ne[1]), H, up_fn, st);
            y.conv_ffn = load_mat_raw(t_cf.type, raw_cf, int(t_cf.ne[1]), H, up_fn, st);

            auto sq = dfl_slice_rows(tq.type, rq, qd, H, r * qd_loc, qd_loc);
            auto sk = dfl_slice_rows(tk.type, rk, kd, H, r * kd_loc, kd_loc);
            auto sv = dfl_slice_rows(tv.type, rv, kd, H, r * kd_loc, kd_loc);
            y.w_qkv = load_rows_slices({{tq.type, sq}, {tk.type, sk}, {tv.type, sv}},
                                       {qd_loc, kd_loc, kd_loc}, H, up_fn, st);
            kv_slices[r].emplace_back(tk.type, std::move(sk));
            kv_slice_rows[r].push_back(kd_loc);
            kv_slices[r].emplace_back(tv.type, std::move(sv));
            kv_slice_rows[r].push_back(kd_loc);

            auto so = dfl_slice_cols(to.type, ro, H, qd, r * qd_loc, qd_loc);
            y.wo = load_mat_raw(to.type, so, H, qd_loc, up_fn, st);

            auto sfg = dfl_slice_rows(tfg.type, rfg, ffn_, H, r * ffn_loc, ffn_loc);
            auto sfu = dfl_slice_rows(tfu.type, rfu, ffn_, H, r * ffn_loc, ffn_loc);
            y.w_gu = load_rows_slices({{tfg.type, std::move(sfg)}, {tfu.type, std::move(sfu)}},
                                      {ffn_loc, ffn_loc}, H, up_fn, st);

            auto sfd = dfl_slice_cols(tfd.type, rfd, H, ffn_, r * ffn_loc, ffn_loc);
            y.down = load_mat_raw(tfd.type, sfd, H, ffn_loc, up_fn, st);

            const size_t kv_bytes = size_t(ring_) * size_t(kd_loc) * sizeof(__nv_bfloat16);
            y.kc = static_cast<__nv_bfloat16 *>((r == 0) ? dev(kv_bytes) : dev_tp1(kv_bytes));
            y.vc = static_cast<__nv_bfloat16 *>((r == 0) ? dev(kv_bytes) : dev_tp1(kv_bytes));
            ck(cudaStreamSynchronize(st));
        }
    }

    const size_t B = size_t(block_), bh = B * size_t(H) * sizeof(__nv_bfloat16);
    const size_t inj_max_tok = std::max<size_t>(B, 512u);

    ck(cudaSetDevice(dev0));
    w_kv_all_ = load_rows_slices(kv_slices[0], kv_slice_rows[0], H, up0, s_);
    tp0_ar_[0] = static_cast<__nv_bfloat16 *>(dev(bh));
    tp0_ar_[1] = static_cast<__nv_bfloat16 *>(dev(bh));
    ck(cudaEventCreateWithFlags(&tp_fork_ev_, cudaEventDisableTiming));
    ck(cudaEventCreateWithFlags(&tp0_step_ev_[0], cudaEventDisableTiming));
    ck(cudaEventCreateWithFlags(&tp0_step_ev_[1], cudaEventDisableTiming));
    tqllm_cuda::fq4_ensure_scratch(std::max({int(layers_.size()) * H, qd_loc, ffn_loc}), block_);
    ck(cudaStreamSynchronize(s_));

    ck(cudaSetDevice(dev1));
    tp1_.w_kv_all = load_rows_slices(kv_slices[1], kv_slice_rows[1], H, up1, tp1_.s);
    {
        const auto on = read_f32("output_norm.weight", size_t(H));
        tp1_.out_norm = static_cast<const float *>(up1(on.data(), on.size() * 4));
    }
    tp1_.x = static_cast<__nv_bfloat16 *>(dev_tp1(bh));
    tp1_.r = static_cast<__nv_bfloat16 *>(dev_tp1(bh));
    tp1_.a = static_cast<__nv_bfloat16 *>(dev_tp1(bh));
    tp1_.b = static_cast<__nv_bfloat16 *>(dev_tp1(bh));
    tp1_.te = static_cast<__nv_bfloat16 *>(dev_tp1(bh));
    tp1_.ar[0] = static_cast<__nv_bfloat16 *>(dev_tp1(bh));
    tp1_.ar[1] = static_cast<__nv_bfloat16 *>(dev_tp1(bh));
    tp1_.t = static_cast<__nv_bfloat16 *>(dev_tp1(B * size_t(std::max(tp1_.L[0].w_qkv.rows, tp1_.L[0].w_gu.rows)) * 2));
    tp1_.o = static_cast<__nv_bfloat16 *>(dev_tp1(B * size_t(qd_loc) * 2));
    tp1_.q = static_cast<__nv_bfloat16 *>(dev_tp1(B * size_t(qd_loc) * 2));
    tp1_.act = static_cast<__nv_bfloat16 *>(dev_tp1(B * size_t(ffn_loc) * 2));
    tp1_.dyn = static_cast<__nv_bfloat16 *>(dev_tp1(B * size_t(conv_rows_) * 2));
    tp1_.dynf = static_cast<__nv_bfloat16 *>(dev_tp1(B * size_t(conv_rows_) * 2));
    const size_t max_xh1 = inj_max_tok * size_t(std::max({H, qd_loc, ffn_loc}));
    tp1_.xh = static_cast<__half *>(dev_tp1(max_xh1 * sizeof(__half)));
    tp1_.xh_cap = max_xh1;
    const size_t max_py1 = inj_max_tok * size_t(std::max({tp1_.L[0].w_qkv.rows, tp1_.L[0].w_gu.rows, tp1_.w_kv_all.rows}));
    tp1_.part_y = static_cast<__nv_bfloat16 *>(dev_tp1(max_py1 * sizeof(__nv_bfloat16)));
    tp1_.part_y_cap = max_py1;
    tp1_.inj_g = static_cast<__nv_bfloat16 *>(dev_tp1(inj_max_tok * size_t(H) * sizeof(__nv_bfloat16)));
    tp1_.inj_kv = static_cast<__nv_bfloat16 *>(dev_tp1(inj_max_tok * size_t(tp1_.w_kv_all.rows) * sizeof(__nv_bfloat16)));
    tp1_.inj_cap = int(inj_max_tok);
    tp1_.part = static_cast<float *>(dev_tp1(size_t(tqllm_cuda::attention_gen_partial_floats(heads_loc, ring_, block_)) * sizeof(float)));
    tp1_.blk_tok = static_cast<uint32_t *>(dev_tp1(B * sizeof(uint32_t)));
    {
        std::vector<uint32_t> init_blk(B, mask_id_);
        ck(cudaMemcpyAsync(tp1_.blk_tok, init_blk.data(), B * sizeof(uint32_t), cudaMemcpyHostToDevice, tp1_.s));
    }
    tp1_.pos = static_cast<int *>(dev_tp1(2 * sizeof(int)));
    ck(cudaEventCreateWithFlags(&tp_join_ev_, cudaEventDisableTiming));
    ck(cudaEventCreateWithFlags(&tp1_.h2d_ev, cudaEventDisableTiming));
    ck(cudaEventCreateWithFlags(&tp1_.step_ev[0], cudaEventDisableTiming));
    ck(cudaEventCreateWithFlags(&tp1_.step_ev[1], cudaEventDisableTiming));
    tqllm_cuda::fq4_ensure_scratch(std::max({H, qd_loc, ffn_loc}), block_);
    ck(cudaStreamSynchronize(tp1_.s));

    if (!tp2_p2p_ && dev0 != dev1) {
        const unsigned map_flags = cudaHostAllocMapped | cudaHostAllocPortable;
        ck(cudaSetDevice(dev0));
        for (int r = 0; r < 2; ++r) {
            for (int p = 0; p < 2; ++p) {
                ck(tqllm::pin_host(reinterpret_cast<void **>(&h_tp_ar_[r][p]), bh, false, map_flags));
            }
        }
        ck(tqllm::pin_host(reinterpret_cast<void **>(&h_tp_inj_), inj_max_tok * size_t(H) * sizeof(__nv_bfloat16), false, map_flags));
        for (int p = 0; p < 2; ++p) {
            ck(cudaHostGetDevicePointer(reinterpret_cast<void **>(&tp0_map_self_[p]), h_tp_ar_[0][p], 0));
            ck(cudaHostGetDevicePointer(reinterpret_cast<void **>(const_cast<__nv_bfloat16 **>(&tp0_map_peer_[p])), h_tp_ar_[1][p], 0));
        }
        ck(cudaHostGetDevicePointer(reinterpret_cast<void **>(&tp0_map_inj_), h_tp_inj_, 0));

        ck(cudaSetDevice(dev1));
        for (int p = 0; p < 2; ++p) {
            ck(cudaHostGetDevicePointer(reinterpret_cast<void **>(&tp1_.map_self[p]), h_tp_ar_[1][p], 0));
            ck(cudaHostGetDevicePointer(reinterpret_cast<void **>(const_cast<__nv_bfloat16 **>(&tp1_.map_peer[p])), h_tp_ar_[0][p], 0));
        }
        ck(cudaHostGetDevicePointer(reinterpret_cast<void **>(const_cast<__nv_bfloat16 **>(&tp1_.map_inj_0)), h_tp_inj_, 0));
    }

    ck(cudaSetDevice(dev0));
    tp2_ = true;
    warmed_ = false;
    inj_warmed_ = false;
    return true;
}

void Dflash2Drafter::set_sequences(int n) {
    if (n < 1) throw std::invalid_argument("DFlash2 drafter: at least one sequence");
    const size_t kd = size_t(tp2_ ? (kvheads_ / 2) : kvheads_) * hd_;
    if (rings_.empty()) {
        rings_.emplace_back();
        for (const auto & y : L_) { rings_[0].push_back(y.kc); rings_[0].push_back(y.vc); }
    }
    while (int(rings_.size()) < n) {
        std::vector<__nv_bfloat16 *> r;
        for (size_t l = 0; l < L_.size(); ++l)
            for (int side = 0; side < 2; ++side) {
                auto * p = static_cast<__nv_bfloat16 *>(dev(size_t(ring_) * kd * 2));
                ck(cudaMemsetAsync(p, 0, size_t(ring_) * kd * 2, s_));
                r.push_back(p);
            }
        rings_.push_back(std::move(r));
    }
    if (tp2_) {
        int prev = 0;
        const bool ok = (cudaGetDevice(&prev) == cudaSuccess);
        ck(cudaSetDevice(tp1_.dev));
        if (tp1_.rings.empty()) {
            tp1_.rings.emplace_back();
            for (const auto & y : tp1_.L) { tp1_.rings[0].push_back(y.kc); tp1_.rings[0].push_back(y.vc); }
        }
        while (int(tp1_.rings.size()) < n) {
            std::vector<__nv_bfloat16 *> r;
            for (size_t l = 0; l < tp1_.L.size(); ++l)
                for (int side = 0; side < 2; ++side) {
                    auto * p = static_cast<__nv_bfloat16 *>(dev_tp1(size_t(ring_) * kd * 2));
                    ck(cudaMemsetAsync(p, 0, size_t(ring_) * kd * 2, tp1_.s));
                    r.push_back(p);
                }
            tp1_.rings.push_back(std::move(r));
        }
        if (ok) ck(cudaSetDevice(prev));
    }
}

void Dflash2Drafter::select_sequence(int s) {
    if (rings_.empty() && s == 0) return;
    if (s < 0 || s >= int(rings_.size())) throw std::invalid_argument("DFlash2 drafter: no sequence " + std::to_string(s));
    seq_ = size_t(s);
    for (size_t l = 0; l < L_.size(); ++l) { L_[l].kc = rings_[size_t(s)][2 * l]; L_[l].vc = rings_[size_t(s)][2 * l + 1]; }
    if (tp2_ && s < int(tp1_.rings.size())) {
        for (size_t l = 0; l < tp1_.L.size(); ++l) {
            tp1_.L[l].kc = tp1_.rings[size_t(s)][2 * l];
            tp1_.L[l].vc = tp1_.rings[size_t(s)][2 * l + 1];
        }
    }
}

void Dflash2Drafter::copy_window(void * host, bool to_host) {
    const size_t side = size_t(ring_) * size_t(tp2_ ? kvheads_ / 2 : kvheads_) * size_t(hd_) * 2u;
    char * h = static_cast<char *>(host);
    auto copy = [&](const std::vector<Layer> & layers, cudaStream_t s) {
        for (const auto & y : layers)
            for (__nv_bfloat16 * p : {y.kc, y.vc}) {
                ck(to_host ? cudaMemcpyAsync(h, p, side, cudaMemcpyDeviceToHost, s)
                           : cudaMemcpyAsync(p, h, side, cudaMemcpyHostToDevice, s));
                h += side;
            }
    };
    copy(L_, s_);
    if (!tp2_) return;
    ck(cudaSetDevice(tp1_.dev));
    copy(tp1_.L, tp1_.s);
    ck(cudaSetDevice(tp_dev0_));
}

bool Dflash2Drafter::stop_drafting() {
    std::fprintf(stderr, "DFlash2 drafter: out of memory: sequence %zu goes on without drafts until its next prompt\n", seq_);
    if (off_.size() <= seq_) off_.resize(seq_ + 1, 0);
    off_[seq_] = 1;
    return false;
}

void Dflash2Drafter::grow_inject(int n) {
    if (inj_cap_ >= n) return;
    auto g_elems = [&](int rows) { return (size_t(rows) * size_t(hidden_) + 127) / 128 * 128; };
    size_t cap = g_elems(inj_cap_) + size_t(inj_cap_) * size_t(w_kv_all_.rows);
    const auto place = [&](int rows) { inj_cap_ = inj_g_ ? rows : 0; inj_kv_ = inj_g_ ? inj_g_ + g_elems(rows) : nullptr; };
    try {
        realloc_dev(inj_g_, cap, g_elems(n) + size_t(n) * size_t(w_kv_all_.rows));  // both buffers in one allocation
    } catch (...) {
        place(inj_cap_);  // the old size, perhaps at another address
        throw;
    }
    place(n);
}

void Dflash2Drafter::inject_slice(const __nv_bfloat16 * feats, int n, uint32_t pos0) {
    if (n <= 0) return;
    const int H = hidden_;
    const int kvh_loc = tp2_ ? (kvheads_ / 2) : kvheads_;
    const int kd = kvh_loc * hd_;
    const int ts = w_kv_all_.rows;
    grow_inject(n);
    if (tp2_ && tp1_.inj_cap < n) {
        ck(cudaSetDevice(tp1_.dev));
        ck(cudaStreamSynchronize(tp1_.s));
        invalidate_graphs();
        tp1_.inj_g = static_cast<__nv_bfloat16 *>(dev_tp1(size_t(n) * H * 2));
        tp1_.inj_kv = static_cast<__nv_bfloat16 *>(dev_tp1(size_t(n) * tp1_.w_kv_all.rows * 2));
        tp1_.inj_cap = n;
        ck(cudaSetDevice(tp_dev0_));
    }
    h_io_->pos[1] = int(pos0);
    tqllm_cuda::dflash_set_int(pos_ + 1, int(pos0), s_);
    if (tp2_) {
        ck(cudaSetDevice(tp1_.dev));
        tqllm_cuda::dflash_set_int(tp1_.pos + 1, int(pos0), tp1_.s);
        ck(cudaEventRecord(tp1_.h2d_ev, tp1_.s));
        ck(cudaSetDevice(tp_dev0_));
        ck(cudaStreamWaitEvent(s_, tp1_.h2d_ev, 0));
    }
    auto run_inj = [&](int cur_n) {
        const bool f_kv = !tp2_ && (cur_n >= 1 && cur_n <= 16 && (H % 256) == 0 && tqllm::has_mma_m16n8() &&
                                    w_kv_all_.parts.size() == 1 && w_kv_all_.parts[0].type == GGML_FQ4 &&
                                    w_kv_all_.parts[0].layout == 1u);
        mm(fc_, feats, inj_g_, cur_n);
        tqllm_cuda::dflash_rms(inj_g_, H, 0, enc_norm_, f_kv ? nullptr : inj_g_, H, 0, H, 1, cur_n, eps_, s_,
                               f_kv ? fq4_xt_ : nullptr, f_kv ? fq4_meta_ : nullptr);
        if (tp2_) {
            const bool same_dev = (tp_dev0_ == tp1_.dev);
            const bool use_sysmem = (!tp2_p2p_ && !same_dev);
            if (use_sysmem) {
                tqllm_cuda::dflash_tp_stage_bf16(inj_g_, tp0_map_inj_, cur_n * H, s_);
            }
            ck(cudaEventRecord(tp_fork_ev_, s_));

            ck(cudaSetDevice(tp1_.dev));
            ck(cudaStreamWaitEvent(tp1_.s, tp_fork_ev_, 0));
            const __nv_bfloat16 * g1 = inj_g_;
            if (use_sysmem) {
                tqllm_cuda::dflash_tp_load_bf16(tp1_.map_inj_0, tp1_.inj_g, cur_n * H, tp1_.s);
                g1 = tp1_.inj_g;
            }
            mm_tp1(tp1_.w_kv_all, g1, tp1_.inj_kv, cur_n);
            for (size_t l = 0; l < tp1_.L.size(); ++l) {
                __nv_bfloat16 * K1 = tp1_.inj_kv + l * 2 * kd;
                tqllm_cuda::dflash_rms(K1, ts, hd_, tp1_.L[l].k_norm, K1, ts, hd_, hd_, kvh_loc, cur_n, eps_, tp1_.s);
                tqllm_cuda::dflash_rope(K1, ts, cur_n, kvh_loc, hd_, hd_, tp1_.pos + 1, theta_, tp1_.s);
                tqllm_cuda::dflash_cache_write(K1, K1 + kd, ts, cur_n, tp1_.L[l].kc, tp1_.L[l].vc,
                                               tp1_.pos + 1, kvh_loc, hd_, tp1_.s, ring_);
            }
            ck(cudaEventRecord(tp_join_ev_, tp1_.s));
            ck(cudaSetDevice(tp_dev0_));
        }
        if (f_kv) {
            mm_preq(w_kv_all_, inj_kv_, cur_n);
        } else {
            mm(w_kv_all_, inj_g_, inj_kv_, cur_n);
        }
        for (size_t l = 0; l < L_.size(); ++l) {
            __nv_bfloat16 * K = inj_kv_ + l * 2 * kd;
            tqllm_cuda::dflash_rms(K, ts, hd_, L_[l].k_norm, K, ts, hd_, hd_, kvh_loc, cur_n, eps_, s_);
            tqllm_cuda::dflash_rope(K, ts, cur_n, kvh_loc, hd_, hd_, pos_ + 1, theta_, s_);
            tqllm_cuda::dflash_cache_write(K, K + kd, ts, cur_n, L_[l].kc, L_[l].vc, pos_ + 1, kvh_loc, hd_, s_, ring_);
        }
        if (tp2_) {
            ck(cudaStreamWaitEvent(s_, tp_join_ev_, 0));
        }
    };
    if (n > block_) { run_inj(n); return; }
    if (!inj_warmed_) {
        inj_warmed_ = true;
        run_inj(n);
        for (int wn = 1; wn <= block_; ++wn) {
            const std::tuple<const void *, const void *, const void *, int> wkey{feats, L_[0].kc, inj_g_, wn};
            if (!graph_room_.get(inj_graphs_, wkey, s_, [&] { run_inj(wn); })) break;
        }
        return;
    }
    const std::tuple<const void *, const void *, const void *, int> ikey{feats, L_[0].kc, inj_g_, n};
    graph_room_.run(inj_graphs_, ikey, s_, [&] { run_inj(n); });
}

void Dflash2Drafter::inject(const __nv_bfloat16 * feats, int n, uint32_t pos0) {
    if (n <= 0) return;
    // Positions older than the circular K/V ring overwrite cleanly, so skip overwritten prefix rows on long chunks
    // and slice the surviving window to bound temporary inject buffers on memory-constrained cards.
    if (ring_ > 0 && n > ring_) {
        const int skip = n - ring_;
        feats += size_t(skip) * size_t(features());
        n -= skip;
        pos0 += uint32_t(skip);
    }
    if (off()) {
        if (pos0 != 0 && n <= block_) return;
        off_[seq_] = 0;  // a new prompt: drafts again
    }
    // Rows written twice are the same rows, so a slice that does not fit runs again in halves; a block's rows need no new buffer
    int slice = kInjSlice;
    for (int done = 0; done < n;) {
        const int m = std::min(slice, n - done);
        if (fits_on_card([&] { inject_slice(feats + size_t(done) * size_t(features()), m, pos0 + uint32_t(done)); })) done += m;
        else if (m > block_) slice = std::max(block_, m / 2);
        else { stop_drafting(); return; }
    }
}

// One allocation for S sequences drafted together, cut into its buffers: it is there whole or not at all
size_t Dflash2Drafter::batch_layout(int seqs, char * base) {
    const size_t S = size_t(seqs), B = size_t(block_), H = size_t(hidden_), N = S * B, M = S * (B - 1), qd = size_t(heads_ * hd_);
    const size_t meta = align16(S * sizeof(int)) * 3 + align16(S * sizeof(uint32_t)) + align16(L_.size() * S * sizeof(void *)) * 2 +
                        align16(S * sizeof(void *));  // positions, offsets, rows, anchors, K rings, V rings, features
    size_t at = 0;
    auto part = [&](auto *& p, size_t bytes) {
        if (base) p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(base + at);
        at += (bytes + 511) / 512 * 512;
    };
    for (auto ** p : {&mx_, &mr_, &ma_, &mb_, &mte_}) part(*p, N * H * 2);
    part(mte_masked_, M * H * 2);
    part(mt_, N * size_t(std::max(L_[0].w_qkv.rows, L_[0].w_gu.rows)) * 2);
    part(mo_, N * qd * 2);
    part(mq_, N * qd * 2);
    part(mact_, N * size_t(ffn_) * 2);
    part(mdyn_, N * size_t(conv_rows_) * 2);
    part(mdynf_, N * size_t(conv_rows_) * 2);
    part(mgate_, N * size_t(rank_) * 2);
    part(mpart_, S * size_t(tqllm_cuda::attention_gen_partial_floats(heads_, ring_, block_)) * 4);
    part(mvals_, N * 16 * 4);
    part(midx_, N * 16 * 4);
    part(mvals_masked_, M * 16 * 4);
    part(midx_masked_, M * 16 * 4);
    part(mscore_, N * 256 * 4);
    part(mtok_, N * 4);
    part(mmeta_dev_, meta);
    part(mmeta_inj_dev_, meta);
    part(minj_feats_, N * size_t(features()) * 2);
    part(mscratch_, std::max(N * 64 * 16 * 8, tqllm_cuda::u4h_topk16_scratch_bytes(int(M))));
    if (!head_topk_) part(mlogits_, std::min(M, kLogitRows) * size_t(shortlist_k_ > 0 ? shortlist_k_ : vocab_) * 4);
    return at;
}

void Dflash2Drafter::ensure_multi(int seqs) {
    if (multi_cap_ >= seqs) return;
    const size_t bytes = batch_layout(seqs, nullptr), had = multi_cap_ ? batch_layout(multi_cap_, nullptr) : 0;
    char * base = static_cast<char *>(dev(bytes));
    if (multi_mem_) {
        ck(cudaStreamSynchronize(s_));
        invalidate_graphs();
        free_dev(multi_mem_, had);
    }
    multi_mem_ = base;
    batch_layout(seqs, base);
    multi_cap_ = seqs;
    ck(cudaMemsetAsync(minj_feats_, 0, size_t(seqs) * size_t(block_) * size_t(features()) * 2, s_));
    if (!inj_h2d_done_) ck(cudaEventCreateWithFlags(&inj_h2d_done_, cudaEventDisableTiming));
    if (!drf_h2d_done_) ck(cudaEventCreateWithFlags(&drf_h2d_done_, cudaEventDisableTiming));
}

int Dflash2Drafter::reserve_batch(int seqs, size_t kv_bytes) {
    if (tp2_) return 0;
    const size_t in_cols = size_t(kInjSlice) * size_t(fc_.cols);
    const size_t prompt = (size_t(kInjSlice) * (size_t(hidden_) + size_t(w_kv_all_.rows)) + in_cols) * 2;
    for (int n = std::min(seqs, int(rings_.size())); n >= 2; --n) {
        if (driver_free_bytes() < prompt + batch_layout(n, nullptr) + size_t(n) * kv_bytes) continue;
        if (fits_on_card([&] { grow_inject(kInjSlice); realloc_dev(xh_, xh_cap_, in_cols); ensure_multi(n); })) return n;
    }
    return 0;
}

// false: S sequences do not fit together; from then on they (and more) go one at a time, in the buffers a single one has
template <class Body>
bool Dflash2Drafter::together(int S, Body && body) {
    if (tp2_ || S > batch_max_) return false;
    if (fits_on_card(body)) return true;
    batch_max_ = S - 1;
    std::fprintf(stderr, "DFlash2 drafter: no memory to draft for %d sequences together: one after the other\n", S);
    return false;
}

void Dflash2Drafter::inject_multi(const std::vector<int> & seqs, const std::vector<const __nv_bfloat16 *> & feats,
                                  const std::vector<int> & ns, const std::vector<uint32_t> & pos0s) {
    const int S = int(seqs.size());
    int total = 0, active = 0, last_a = -1;
    for (int a = 0; a < S; ++a) {
        if (ns[size_t(a)] > 0) { total += ns[size_t(a)]; ++active; last_a = a; }
    }
    if (total <= 0) return;
    if (active == 1) {
        select_sequence(seqs[size_t(last_a)]);
        inject(feats[size_t(last_a)], ns[size_t(last_a)], pos0s[size_t(last_a)]);
        return;
    }
    const bool all_on = std::none_of(seqs.begin(), seqs.end(), [&](int q) { return off(size_t(q)); });
    if (all_on && *std::max_element(ns.begin(), ns.end()) <= block_ &&
        together(S, [&] { inject_batch(seqs, feats, ns, pos0s, total); })) return;
    for (int a = 0; a < S; ++a) {
        if (ns[size_t(a)] <= 0) continue;
        select_sequence(seqs[size_t(a)]);
        inject(feats[size_t(a)], ns[size_t(a)], pos0s[size_t(a)]);
    }
}

void Dflash2Drafter::inject_batch(const std::vector<int> & seqs, const std::vector<const __nv_bfloat16 *> & feats,
                                  const std::vector<int> & ns, const std::vector<uint32_t> & pos0s, int total) {
    const int S = int(seqs.size()), H = hidden_, kd = kvheads_ * hd_, ts = w_kv_all_.rows, nf = features();
    const int total_pad = std::min(total <= 8 ? 8 : total <= 12 ? 12 : total <= 16 ? 16 : total <= 24 ? 24 : S * block_, S * block_);
    grow_inject(total_pad);
    ensure_multi(S);
    if (inj_h2d_done_) ck(cudaEventSynchronize(inj_h2d_done_));
    const size_t o_pos = 0;
    const size_t o_off = o_pos + align16(size_t(multi_cap_) * sizeof(int));
    const size_t o_n = o_off + align16(size_t(multi_cap_) * sizeof(int));
    const size_t o_anc = o_n + align16(size_t(multi_cap_) * sizeof(int));
    const size_t o_kc = o_anc + align16(size_t(multi_cap_) * sizeof(uint32_t));
    const size_t o_vc = o_kc + align16(L_.size() * size_t(multi_cap_) * sizeof(__nv_bfloat16 *));
    const size_t o_fts = o_vc + align16(L_.size() * size_t(multi_cap_) * sizeof(__nv_bfloat16 *));
    const size_t meta_bytes = o_fts + align16(size_t(multi_cap_) * sizeof(const __nv_bfloat16 *));
    char * hb = static_cast<char *>(host_pin(mhost_inj_, mhost_inj_cap_, meta_bytes));
    char * db = static_cast<char *>(mmeta_inj_dev_);
    int * inj_pos = reinterpret_cast<int *>(db + o_pos);
    int * inj_off = reinterpret_cast<int *>(db + o_off);
    int * inj_n = reinterpret_cast<int *>(db + o_n);
    __nv_bfloat16 ** inj_kc = reinterpret_cast<__nv_bfloat16 **>(db + o_kc);
    __nv_bfloat16 ** inj_vc = reinterpret_cast<__nv_bfloat16 **>(db + o_vc);
    const __nv_bfloat16 ** inj_feats = reinterpret_cast<const __nv_bfloat16 **>(db + o_fts);
    int * pos_h = reinterpret_cast<int *>(hb + o_pos);
    int * off_h = reinterpret_cast<int *>(hb + o_off);
    int * n_h = reinterpret_cast<int *>(hb + o_n);
    __nv_bfloat16 ** kc_h = reinterpret_cast<__nv_bfloat16 **>(hb + o_kc);
    __nv_bfloat16 ** vc_h = reinterpret_cast<__nv_bfloat16 **>(hb + o_vc);
    const __nv_bfloat16 ** fts_h = reinterpret_cast<const __nv_bfloat16 **>(hb + o_fts);
    int off = 0, max_n = 0;
    for (int a = 0; a < S; ++a) {
        pos_h[a] = int(pos0s[size_t(a)]);
        off_h[a] = off;
        const int m = ns[size_t(a)];
        n_h[a] = m;
        max_n = std::max(max_n, m);
        const int seq = seqs[size_t(a)];
        for (size_t l = 0; l < L_.size(); ++l) {
            kc_h[l * size_t(S) + size_t(a)] = rings_.empty() ? L_[l].kc : rings_[size_t(seq)][2 * l];
            vc_h[l * size_t(S) + size_t(a)] = rings_.empty() ? L_[l].vc : rings_[size_t(seq)][2 * l + 1];
        }
        fts_h[a] = feats[size_t(a)];
        if (m > 0) off += m;
    }
    const int max_n_pad = max_n <= 4 ? 4 : block_;
    ck(cudaMemcpyAsync(db, hb, meta_bytes, cudaMemcpyHostToDevice, s_));
    ck(cudaEventRecord(inj_h2d_done_, s_));
    auto run_inj_multi = [&] {
        tqllm_cuda::dflash_gather_multi(inj_feats, inj_off, inj_n, minj_feats_, nf, max_n_pad, S, s_);
        mm(fc_, minj_feats_, inj_g_, total_pad);
        tqllm_cuda::dflash_rms(inj_g_, H, 0, enc_norm_, inj_g_, H, 0, H, 1, total_pad, eps_, s_);
        mm(w_kv_all_, inj_g_, inj_kv_, total_pad);
        for (size_t l = 0; l < L_.size(); ++l) {
            tqllm_cuda::dflash_rms(inj_kv_ + l * 2 * kd, ts, hd_, L_[l].k_norm, inj_kv_ + l * 2 * kd, ts, hd_, hd_, kvheads_, total_pad, eps_, s_);
            __nv_bfloat16 * Kl = inj_kv_ + l * 2 * kd;
            tqllm_cuda::dflash_rope_multi(Kl, 0, ts, max_n_pad, kvheads_, hd_, hd_, inj_pos, inj_off, inj_n, S, theta_, s_);
            tqllm_cuda::dflash_cache_write_multi(Kl, Kl + kd, 0, ts, max_n_pad, inj_kc + l * size_t(S), inj_vc + l * size_t(S),
                                                 inj_pos, inj_off, inj_n, kvheads_, hd_, S, s_, ring_);
        }
    };
    if (!multi_inj_warmed_) {
        multi_inj_warmed_ = true;
        run_inj_multi();
    } else {
        const std::tuple<int, int, int, const void *, const void *, const void *> gkey{
            S, total_pad, max_n_pad, minj_feats_, inj_g_, mmeta_inj_dev_};
        graph_room_.run(multi_inj_graphs_, gkey, s_, [&] { run_inj_multi(); });
    }
}

std::vector<std::vector<uint32_t>> Dflash2Drafter::draft_multi(
    const std::vector<int> & seqs, const std::vector<uint32_t> & anchors, const std::vector<uint32_t> & pos0s,
    int want, const EmbedFn & embed, const HeadFn & head) {
    want = std::min(want, block_ - 1);
    const int S = int(seqs.size());
    std::vector<std::vector<uint32_t>> res(static_cast<size_t>(S));
    if (S == 0 || want <= 0) return res;
    const bool all_on = std::none_of(seqs.begin(), seqs.end(), [&](int q) { return off(size_t(q)); });
    if (S > 1 && all_on && together(S, [&] { draft_batch(seqs, anchors, pos0s, want, embed, head, res); })) return res;
    for (int a = 0; a < S; ++a) {
        select_sequence(seqs[size_t(a)]);
        res[size_t(a)] = draft(anchors[size_t(a)], pos0s[size_t(a)], want, embed, head);
    }
    return res;
}

void Dflash2Drafter::draft_batch(const std::vector<int> & seqs, const std::vector<uint32_t> & anchors,
                                 const std::vector<uint32_t> & pos0s, int want, const EmbedFn & embed, const HeadFn & head,
                                 std::vector<std::vector<uint32_t>> & res) {
    const int S = int(seqs.size()), B = std::min(block_, want + 1), H = hidden_, qd = heads_ * hd_, kd = kvheads_ * hd_;
    ensure_multi(S);
    if (drf_h2d_done_) ck(cudaEventSynchronize(drf_h2d_done_));
    const int N = S * B, W = want, M = S * W, hv = shortlist_k_ > 0 ? shortlist_k_ : vocab_;
    const size_t o_pos = 0;
    const size_t o_off = o_pos + align16(size_t(multi_cap_) * sizeof(int));
    const size_t o_n = o_off + align16(size_t(multi_cap_) * sizeof(int));
    const size_t o_anc = o_n + align16(size_t(multi_cap_) * sizeof(int));
    const size_t o_kc = o_anc + align16(size_t(multi_cap_) * sizeof(uint32_t));
    const size_t o_vc = o_kc + align16(L_.size() * size_t(multi_cap_) * sizeof(__nv_bfloat16 *));
    const size_t o_fts = o_vc + align16(L_.size() * size_t(multi_cap_) * sizeof(__nv_bfloat16 *));
    const size_t out_n = size_t(S) * size_t(want);
    const size_t cand_n = tau_ > 0.f ? size_t(N) * 16 : 0;
    const size_t rb_bytes = align16(out_n * 4) + align16(cand_n * 4) + align16(cand_n * 4);
    char * hb = static_cast<char *>(host_pin(mhost_drf_, mhost_drf_cap_, std::max(o_fts, rb_bytes)));
    char * mb = static_cast<char *>(mmeta_dev_);
    mpos_ = reinterpret_cast<int *>(mb + o_pos);
    moff_ = reinterpret_cast<int *>(mb + o_off);
    mn_ = reinterpret_cast<int *>(mb + o_n);
    manchor_dev_ = reinterpret_cast<uint32_t *>(mb + o_anc);
    mkc_ = reinterpret_cast<__nv_bfloat16 **>(mb + o_kc);
    mvc_ = reinterpret_cast<__nv_bfloat16 **>(mb + o_vc);
    int * pos_h = reinterpret_cast<int *>(hb + o_pos);
    uint32_t * anc_h = reinterpret_cast<uint32_t *>(hb + o_anc);
    __nv_bfloat16 ** kc_h = reinterpret_cast<__nv_bfloat16 **>(hb + o_kc);
    __nv_bfloat16 ** vc_h = reinterpret_cast<__nv_bfloat16 **>(hb + o_vc);
    std::vector<uint32_t> blk(size_t(N), mask_id_);
    int max_bucket = 256;
    for (int a = 0; a < S; ++a) {
        blk[size_t(a) * size_t(B)] = anchors[size_t(a)];
        anc_h[a] = anchors[size_t(a)];
        pos_h[a] = int(pos0s[size_t(a)]);
        int bkt = 256; while (bkt < pos_h[a] + B) bkt *= 2;
        max_bucket = std::max(max_bucket, bkt);
        const int seq = seqs[size_t(a)];
        for (size_t li = 0; li < L_.size(); ++li) {
            kc_h[li * size_t(S) + size_t(a)] = rings_.empty() ? L_[li].kc : rings_[size_t(seq)][2 * li];
            vc_h[li * size_t(S) + size_t(a)] = rings_.empty() ? L_[li].vc : rings_[size_t(seq)][2 * li + 1];
        }
    }
    ck(cudaMemcpyAsync(mb, hb, o_fts, cudaMemcpyHostToDevice, s_));
    ck(cudaEventRecord(drf_h2d_done_, s_));
    embed(blk, mx_, s_);
    const size_t pstride = size_t(tqllm_cuda::attention_gen_partial_floats(heads_, ring_, B));
    const float attn_scale = 1.f / std::sqrt(float(hd_));
    auto run_draft_multi = [&] {
        for (size_t li = 0; li < L_.size(); ++li) {
            const auto & y = L_[li];
            tqllm_cuda::dflash_rms(mx_, H, 0, y.attn_norm, ma_, H, 0, H, 1, N, eps_, s_);
            mm(y.conv_attn, ma_, mdyn_, N);
            tqllm_cuda::dflash_conv(ma_, mdyn_, conv_rows_, y.attn_conv_base, 0, mb_, N, H, group_, s_, B);
            mm(y.w_qkv, mb_, mt_, N);
            const int rows = y.w_qkv.rows;
            tqllm_cuda::dflash_rms(mt_, rows, hd_, y.q_norm, mq_, qd, hd_, hd_, heads_, N, eps_, s_);
            tqllm_cuda::dflash_rms(mt_ + qd, rows, hd_, y.k_norm, mt_ + qd, rows, hd_, hd_, kvheads_, N, eps_, s_);
            tqllm_cuda::dflash_rope_multi(mq_, B * qd, qd, B, heads_, hd_, hd_, mpos_, nullptr, nullptr, S, theta_, s_);
            tqllm_cuda::dflash_rope_multi(mt_ + qd, B * rows, rows, B, kvheads_, hd_, hd_, mpos_, nullptr, nullptr, S, theta_, s_);
            tqllm_cuda::dflash_cache_write_multi(mt_ + qd, mt_ + qd + kd, B * rows, rows, B,
                                                 mkc_ + li * size_t(S), mvc_ + li * size_t(S),
                                                 mpos_, nullptr, nullptr, kvheads_, hd_, S, s_, ring_);
            tqllm_cuda::attention_gen128_multi(mq_, mkc_ + li * size_t(S), mvc_ + li * size_t(S), mo_, mpart_,
                                               B * qd, int(pstride), mpos_, B, max_bucket, heads_, kvheads_,
                                               attn_scale, false, window_, S, s_, ring_);
            mm(y.wo, mo_, ma_, N);
            tqllm_cuda::dflash_conv(ma_, mdyn_, conv_rows_, y.attn_conv_base, 1, mb_, N, H, group_, s_, B, mx_);
            tqllm_cuda::dflash_rms(mb_, H, 0, y.ffn_norm, ma_, H, 0, H, 1, N, eps_, s_);
            mm(y.conv_ffn, ma_, mdynf_, N);
            tqllm_cuda::dflash_conv(ma_, mdynf_, conv_rows_, y.ffn_conv_base, 0, mx_, N, H, group_, s_, B);
            mm(y.w_gu, mx_, mt_, N);
            tqllm_cuda::dflash_swiglu(mt_, N, ffn_, mact_, s_);
            mm(y.down, mact_, ma_, N);
            tqllm_cuda::dflash_conv(ma_, mdynf_, conv_rows_, y.ffn_conv_base, 1, mx_, N, H, group_, s_, B, mb_);
        }
        tqllm_cuda::dflash_rms(mx_, H, 0, out_norm_, mte_, H, 0, H, 1, N, eps_, s_);
        ck(cudaMemcpy2DAsync(mte_masked_, size_t(W) * size_t(H) * 2, mte_ + H, size_t(B) * size_t(H) * 2,
                             size_t(W) * size_t(H) * 2, size_t(S), cudaMemcpyDeviceToDevice, s_));
        if (head_topk_) {
            head_topk_(mte_masked_, M, mvals_masked_, midx_masked_, mscratch_, s_);
        } else {
            for (int b = 0; b < M; b += int(kLogitRows)) {
                const int cur = std::min(int(kLogitRows), M - b);
                head(mte_masked_ + size_t(b) * size_t(H), cur, mlogits_, s_);
                tqllm_cuda::topk16_big(mlogits_, hv, cur, mvals_masked_ + size_t(b) * 16, midx_masked_ + size_t(b) * 16, mscratch_, s_);
            }
        }
        if (shortlist_map_) tqllm_cuda::map_ids(midx_masked_, shortlist_map_, M * 16, s_);
        ck(cudaMemcpy2DAsync(mvals_ + 16, size_t(B) * 16 * 4, mvals_masked_, size_t(W) * 16 * 4,
                             size_t(W) * 16 * 4, size_t(S), cudaMemcpyDeviceToDevice, s_));
        ck(cudaMemcpy2DAsync(midx_ + 16, size_t(B) * 16 * 4, midx_masked_, size_t(W) * 16 * 4,
                             size_t(W) * 16 * 4, size_t(S), cudaMemcpyDeviceToDevice, s_));
        mm(sel_hidden_, mte_, mgate_, N);
        tqllm_cuda::dflash_lattice_multi(midx_, mvals_, mgate_, B * 16, B * rank_, B * 256, rank_,
                                         tqllm_cuda::SelTable{sel_next_}, tqllm_cuda::SelTable{sel_prev_},
                                         W + 1, rank_, mscore_, manchor_dev_, S, s_);
        tqllm_cuda::dflash_chain_multi(midx_, mscore_, B * 16, B * 256, want, mtok_, S, s_);
    };
    if (!multi_warmed_ || !head_topk_) {
        if (head_topk_) multi_warmed_ = true;
        run_draft_multi();
    } else {
        const std::tuple<int, int, int, const void *, const void *> gkey{S, want | (B << 8), max_bucket, mmeta_dev_, mx_};
        graph_room_.run(multi_graphs_, gkey, s_, [&] { run_draft_multi(); });
    }
    ck(cudaEventSynchronize(drf_h2d_done_));
    uint32_t * out = reinterpret_cast<uint32_t *>(hb);
    uint32_t * cand = reinterpret_cast<uint32_t *>(hb + align16(out_n * 4));
    float * val = reinterpret_cast<float *>(hb + align16(out_n * 4) + align16(cand_n * 4));
    ck(cudaMemcpyAsync(out, mtok_, out_n * 4, cudaMemcpyDeviceToHost, s_));
    if (tau_ > 0.f) {
        ck(cudaMemcpyAsync(cand, midx_, cand_n * 4, cudaMemcpyDeviceToHost, s_));
        ck(cudaMemcpyAsync(val, mvals_, cand_n * 4, cudaMemcpyDeviceToHost, s_));
    }
    ck(cudaStreamSynchronize(s_));
    for (int a = 0; a < S; ++a) {
        res[size_t(a)].assign(out + size_t(a) * size_t(want), out + size_t(a + 1) * size_t(want));
        if (tau_ > 0.f) {
            for (int j = 1; j < want; ++j) {
                const float * v = val + (size_t(a) * size_t(B) + size_t(j + 1)) * 16;
                const uint32_t * c = cand + (size_t(a) * size_t(B) + size_t(j + 1)) * 16;
                float mx = v[0], sum = 0.f, mine = 0.f;
                for (int q = 1; q < 16; ++q) mx = std::max(mx, v[q]);
                for (int q = 0; q < 16; ++q) { const float e = std::exp(v[q] - mx); sum += e; if (c[q] == res[size_t(a)][size_t(j)]) mine = e; }
                if (mine < tau_ * sum) { res[size_t(a)].resize(size_t(j)); break; }
            }
        }
    }
}

void Dflash2Drafter::run_lattice(uint32_t anchor, uint32_t pos, const EmbedFn & embed, const HeadFn & head,
                                 int n_head, bool run_chain) {
    const int H = hidden_, B = block_;
    const int heads_loc = tp2_ ? (heads_ / 2) : heads_;
    const int kvh_loc = tp2_ ? (kvheads_ / 2) : kvheads_;
    const int qd_loc = heads_loc * hd_, kd_loc = kvh_loc * hd_;
    const int ffn_loc = tp2_ ? (ffn_ / 2) : ffn_;
    n_head = std::clamp(n_head, 1, B - 1);
    const int B_lat = n_head + 1;
    const bool chain_in_body = run_chain && !noise_on_;
    const int p = int(pos);
    h_io_->anchor = anchor;
    h_io_->pos[0] = p;
    tqllm_cuda::dflash_set_anchor_pos(blk_tok_, anchor, pos_, p, s_);
    if (tp2_) {
        ck(cudaSetDevice(tp1_.dev));
        tqllm_cuda::dflash_set_anchor_pos(tp1_.blk_tok, anchor, tp1_.pos, p, tp1_.s);
        ck(cudaEventRecord(tp1_.h2d_ev, tp1_.s));
        ck(cudaSetDevice(tp_dev0_));
        ck(cudaStreamWaitEvent(s_, tp1_.h2d_ev, 0));
    } else if (!embed_dev_) {
        std::vector<uint32_t> blk(size_t(B), mask_id_);
        blk[0] = anchor;
        embed(blk, x_, s_);
    }
    int bucket = 256;
    if (ring_ > 0) {
        bucket = ring_;
    } else {
        while (bucket < p + B) bucket *= 2;
    }
    const int hv = shortlist_k_ > 0 ? shortlist_k_ : vocab_;
    const float attn_scale = 1.f / std::sqrt(float(hd_));
    auto run_body = [&] {
        if (tp2_) {
            const bool same_dev = (tp_dev0_ == tp1_.dev);
            const bool use_sysmem = (!tp2_p2p_ && !same_dev);
            ck(cudaEventRecord(tp_fork_ev_, s_));
            ck(cudaSetDevice(tp1_.dev));
            ck(cudaStreamWaitEvent(tp1_.s, tp_fork_ev_, 0));
            embed_dev_(1, tp1_.blk_tok, B, tp1_.x, tp1_.s);
            ck(cudaSetDevice(tp_dev0_));
            embed_dev_(0, blk_tok_, B, x_, s_);

            for (size_t li = 0; li < L_.size(); ++li) {
                const auto & y0 = L_[li];
                const auto & y1 = tp1_.L[li];
                const int rows = y0.w_qkv.rows;

                ck(cudaSetDevice(tp_dev0_));
                tqllm_cuda::dflash_rms(x_, H, 0, y0.attn_norm, a_, H, 0, H, 1, B, eps_, s_);
                mm(y0.conv_attn, a_, dyn_, B);
                tqllm_cuda::dflash_conv(a_, dyn_, conv_rows_, y0.attn_conv_base, 0, b_, B, H, group_, s_);
                mm(y0.w_qkv, b_, t_, B);
                __nv_bfloat16 * K0 = t_ + qd_loc;
                tqllm_cuda::dflash_rms(t_, rows, hd_, y0.q_norm, q_, qd_loc, hd_, hd_, heads_loc, B, eps_, s_);
                tqllm_cuda::dflash_rms(K0, rows, hd_, y0.k_norm, K0, rows, hd_, hd_, kvh_loc, B, eps_, s_);
                tqllm_cuda::dflash_rope(q_, qd_loc, B, heads_loc, hd_, hd_, pos_, theta_, s_);
                tqllm_cuda::dflash_rope(K0, rows, B, kvh_loc, hd_, hd_, pos_, theta_, s_);
                tqllm_cuda::dflash_cache_write(K0, K0 + kd_loc, rows, B, y0.kc, y0.vc, pos_, kvh_loc, hd_, s_, ring_);
                tqllm_cuda::attention_gen128(q_, y0.kc, y0.vc, o_, part_, pos_, B, bucket, heads_loc, kvh_loc,
                                             attn_scale, false, window_, s_, ring_);
                mm(y0.wo, o_, tp0_ar_[0], B);
                if (use_sysmem) tqllm_cuda::dflash_tp_stage_bfp10(tp0_ar_[0], tp0_map_self_[0], B * H, s_);
                ck(cudaEventRecord(tp0_step_ev_[0], s_));

                ck(cudaSetDevice(tp1_.dev));
                tqllm_cuda::dflash_rms(tp1_.x, H, 0, y1.attn_norm, tp1_.a, H, 0, H, 1, B, eps_, tp1_.s);
                mm_tp1(y1.conv_attn, tp1_.a, tp1_.dyn, B);
                tqllm_cuda::dflash_conv(tp1_.a, tp1_.dyn, conv_rows_, y1.attn_conv_base, 0, tp1_.b, B, H, group_, tp1_.s);
                mm_tp1(y1.w_qkv, tp1_.b, tp1_.t, B);
                __nv_bfloat16 * K1 = tp1_.t + qd_loc;
                tqllm_cuda::dflash_rms(tp1_.t, rows, hd_, y1.q_norm, tp1_.q, qd_loc, hd_, hd_, heads_loc, B, eps_, tp1_.s);
                tqllm_cuda::dflash_rms(K1, rows, hd_, y1.k_norm, K1, rows, hd_, hd_, kvh_loc, B, eps_, tp1_.s);
                tqllm_cuda::dflash_rope(tp1_.q, qd_loc, B, heads_loc, hd_, hd_, tp1_.pos, theta_, tp1_.s);
                tqllm_cuda::dflash_rope(K1, rows, B, kvh_loc, hd_, hd_, tp1_.pos, theta_, tp1_.s);
                tqllm_cuda::dflash_cache_write(K1, K1 + kd_loc, rows, B, y1.kc, y1.vc, tp1_.pos, kvh_loc, hd_, tp1_.s, ring_);
                tqllm_cuda::attention_gen128(tp1_.q, y1.kc, y1.vc, tp1_.o, tp1_.part, tp1_.pos, B, bucket, heads_loc, kvh_loc,
                                             attn_scale, false, window_, tp1_.s, ring_);
                mm_tp1(y1.wo, tp1_.o, tp1_.ar[0], B);
                if (use_sysmem) tqllm_cuda::dflash_tp_stage_bfp10(tp1_.ar[0], tp1_.map_self[0], B * H, tp1_.s);
                ck(cudaEventRecord(tp1_.step_ev[0], tp1_.s));

                ck(cudaSetDevice(tp_dev0_));
                ck(cudaStreamWaitEvent(s_, tp1_.step_ev[0], 0));
                tqllm_cuda::dflash_tp_sum_bfp10(tp0_ar_[0], use_sysmem ? tp0_map_peer_[0] : tp1_.ar[0],
                                                a_, B * H, false, use_sysmem, s_);
                tqllm_cuda::dflash_conv(a_, dyn_, conv_rows_, y0.attn_conv_base, 1, b_, B, H, group_, s_, 0, x_);
                tqllm_cuda::dflash_rms(b_, H, 0, y0.ffn_norm, a_, H, 0, H, 1, B, eps_, s_);
                mm(y0.conv_ffn, a_, dynf_, B);
                tqllm_cuda::dflash_conv(a_, dynf_, conv_rows_, y0.ffn_conv_base, 0, x_, B, H, group_, s_);
                mm(y0.w_gu, x_, t_, B);
                tqllm_cuda::dflash_swiglu(t_, B, ffn_loc, act_, s_);
                mm(y0.down, act_, tp0_ar_[1], B);
                if (use_sysmem) tqllm_cuda::dflash_tp_stage_bfp10(tp0_ar_[1], tp0_map_self_[1], B * H, s_);
                ck(cudaEventRecord(tp0_step_ev_[1], s_));

                ck(cudaSetDevice(tp1_.dev));
                ck(cudaStreamWaitEvent(tp1_.s, tp0_step_ev_[0], 0));
                tqllm_cuda::dflash_tp_sum_bfp10(use_sysmem ? tp1_.map_peer[0] : tp0_ar_[0], tp1_.ar[0],
                                                tp1_.a, B * H, use_sysmem, false, tp1_.s);
                tqllm_cuda::dflash_conv(tp1_.a, tp1_.dyn, conv_rows_, y1.attn_conv_base, 1, tp1_.b, B, H, group_, tp1_.s, 0, tp1_.x);
                tqllm_cuda::dflash_rms(tp1_.b, H, 0, y1.ffn_norm, tp1_.a, H, 0, H, 1, B, eps_, tp1_.s);
                mm_tp1(y1.conv_ffn, tp1_.a, tp1_.dynf, B);
                tqllm_cuda::dflash_conv(tp1_.a, tp1_.dynf, conv_rows_, y1.ffn_conv_base, 0, tp1_.x, B, H, group_, tp1_.s);
                mm_tp1(y1.w_gu, tp1_.x, tp1_.t, B);
                tqllm_cuda::dflash_swiglu(tp1_.t, B, ffn_loc, tp1_.act, tp1_.s);
                mm_tp1(y1.down, tp1_.act, tp1_.ar[1], B);
                if (use_sysmem) tqllm_cuda::dflash_tp_stage_bfp10(tp1_.ar[1], tp1_.map_self[1], B * H, tp1_.s);
                ck(cudaEventRecord(tp1_.step_ev[1], tp1_.s));

                ck(cudaSetDevice(tp_dev0_));
                ck(cudaStreamWaitEvent(s_, tp1_.step_ev[1], 0));
                tqllm_cuda::dflash_tp_sum_bfp10(tp0_ar_[1], use_sysmem ? tp0_map_peer_[1] : tp1_.ar[1],
                                                a_, B * H, false, use_sysmem, s_);
                tqllm_cuda::dflash_conv(a_, dynf_, conv_rows_, y0.ffn_conv_base, 1, x_, B, H, group_, s_, 0, b_);

                ck(cudaSetDevice(tp1_.dev));
                ck(cudaStreamWaitEvent(tp1_.s, tp0_step_ev_[1], 0));
                tqllm_cuda::dflash_tp_sum_bfp10(use_sysmem ? tp1_.map_peer[1] : tp0_ar_[1], tp1_.ar[1],
                                                tp1_.a, B * H, use_sysmem, false, tp1_.s);
                tqllm_cuda::dflash_conv(tp1_.a, tp1_.dynf, conv_rows_, y1.ffn_conv_base, 1, tp1_.x, B, H, group_, tp1_.s, 0, tp1_.b);
            }

            ck(cudaSetDevice(tp1_.dev));
            tqllm_cuda::dflash_rms(tp1_.x, H, 0, tp1_.out_norm, tp1_.te, H, 0, H, 1, B, eps_, tp1_.s);
            ck(cudaSetDevice(tp_dev0_));
            tqllm_cuda::dflash_rms(x_, H, 0, out_norm_, te_, H, 0, H, 1, B, eps_, s_);
            head_topk_tp2_(te_ + H, tp1_.te + H, n_head, vals_ + 16, idx_ + 16, topk_scratch_, s_);
        } else {
            if (embed_dev_) {
                embed_dev_(0, blk_tok_, B, x_, s_);
            }
            auto can_fq4_mat = [&](const Mat & m) -> bool {
                return m.type == GGML_FQ4 && m.layout == 1u && B >= 1 && B <= 16 &&
                       (m.cols % 256) == 0 && tqllm::has_mma_m16n8();
            };
            auto can_fq4_rows = [&](const Rows & r) -> bool {
                return r.parts.size() == 1 && can_fq4_mat(r.parts[0]);
            };
            for (const auto & y : L_) {
                const bool f_ca = can_fq4_mat(y.conv_attn);
                tqllm_cuda::dflash_rms(x_, H, 0, y.attn_norm, a_, H, 0, H, 1, B, eps_, s_,
                                       f_ca ? fq4_xt_ : nullptr, f_ca ? fq4_meta_ : nullptr);
                if (f_ca) mm_preq(y.conv_attn, dyn_, B);
                else mm(y.conv_attn, a_, dyn_, B);

                const bool f_qkv = can_fq4_rows(y.w_qkv);
                tqllm_cuda::dflash_conv(a_, dyn_, conv_rows_, y.attn_conv_base, 0, f_qkv ? nullptr : b_, B, H, group_, s_,
                                        0, nullptr, f_qkv ? fq4_xt_ : nullptr, f_qkv ? fq4_meta_ : nullptr);
                if (f_qkv) mm_preq(y.w_qkv, t_, B);
                else mm(y.w_qkv, b_, t_, B);

                const int rows = y.w_qkv.rows; __nv_bfloat16 * K0 = t_ + qd_loc;
                tqllm_cuda::dflash_rms(t_, rows, hd_, y.q_norm, q_, qd_loc, hd_, hd_, heads_loc, B, eps_, s_);
                tqllm_cuda::dflash_rms(K0, rows, hd_, y.k_norm, K0, rows, hd_, hd_, kvh_loc, B, eps_, s_);
                tqllm_cuda::dflash_rope(q_, qd_loc, B, heads_loc, hd_, hd_, pos_, theta_, s_);
                tqllm_cuda::dflash_rope(K0, rows, B, kvh_loc, hd_, hd_, pos_, theta_, s_);
                tqllm_cuda::dflash_cache_write(K0, K0 + kd_loc, rows, B, y.kc, y.vc, pos_, kvh_loc, hd_, s_, ring_);
                tqllm_cuda::attention_gen128(q_, y.kc, y.vc, o_, part_, pos_, B, bucket, heads_loc, kvh_loc,
                                             attn_scale, false, window_, s_, ring_);
                mm(y.wo, o_, a_, B);
                tqllm_cuda::dflash_conv(a_, dyn_, conv_rows_, y.attn_conv_base, 1, b_, B, H, group_, s_, 0, x_);

                const bool f_cf = can_fq4_mat(y.conv_ffn);
                tqllm_cuda::dflash_rms(b_, H, 0, y.ffn_norm, a_, H, 0, H, 1, B, eps_, s_,
                                       f_cf ? fq4_xt_ : nullptr, f_cf ? fq4_meta_ : nullptr);
                if (f_cf) mm_preq(y.conv_ffn, dynf_, B);
                else mm(y.conv_ffn, a_, dynf_, B);

                const bool f_gu = can_fq4_rows(y.w_gu);
                tqllm_cuda::dflash_conv(a_, dynf_, conv_rows_, y.ffn_conv_base, 0, f_gu ? nullptr : x_, B, H, group_, s_,
                                        0, nullptr, f_gu ? fq4_xt_ : nullptr, f_gu ? fq4_meta_ : nullptr);
                if (f_gu) mm_preq(y.w_gu, t_, B);
                else mm(y.w_gu, x_, t_, B);

                const bool f_dn = can_fq4_mat(y.down);
                tqllm_cuda::dflash_swiglu(t_, B, ffn_loc, f_dn ? nullptr : act_, s_,
                                          f_dn ? fq4_xt_ : nullptr, f_dn ? fq4_meta_ : nullptr);
                if (f_dn) mm_preq(y.down, a_, B);
                else mm(y.down, act_, a_, B);

                tqllm_cuda::dflash_conv(a_, dynf_, conv_rows_, y.ffn_conv_base, 1, x_, B, H, group_, s_, 0, b_);
            }
            tqllm_cuda::dflash_rms(x_, H, 0, out_norm_, te_, H, 0, H, 1, B, eps_, s_);
            if (head_topk_) {
                head_topk_(te_ + H, n_head, vals_ + 16, idx_ + 16, topk_scratch_, s_);
            } else {
                head(te_ + H, n_head, logits_, s_);
                tqllm_cuda::topk16_big(logits_, hv, n_head, vals_ + 16, idx_ + 16, topk_scratch_, s_);
            }
        }
        if (shortlist_map_) tqllm_cuda::map_ids(idx_ + 16, shortlist_map_, n_head * 16, s_);
        mm(sel_hidden_, te_, gate_, B_lat);
        tqllm_cuda::dflash_lattice(idx_, vals_, gate_, rank_, tqllm_cuda::SelTable{sel_next_}, tqllm_cuda::SelTable{sel_prev_}, 0, B_lat, rank_, score_, s_, anchor_dev_);
        if (chain_in_body) tqllm_cuda::dflash_chain(idx_, score_, n_head, tok_, s_);
    };
    if (!warmed_) {
        warmed_ = true;
        run_body();
    } else {
        const std::tuple<const void *, int, int> gkey{L_[0].kc, bucket, (n_head << 1) | (chain_in_body ? 1 : 0)};
        graph_room_.run(graphs_, gkey, s_, [&] { run_body(); });
    }
}

bool Dflash2Drafter::draft_async(uint32_t anchor, uint32_t pos, int want,
                                 uint32_t * dst_block_dev0, uint32_t * dst_block_dev1,
                                 uint32_t * h_drafts_out, const EmbedFn & embed, const HeadFn & head,
                                 uint32_t * d_drafts_map0, uint32_t * d_block_sysmem_map0) {
    want = std::min(want, block_ - 1);
    if (want <= 0) return false;
    if (!fits_on_card([&] { run_lattice(anchor, pos, embed, head, want); })) return stop_drafting();
    if (noise_on_) {
        tqllm_cuda::dflash_chain_coupled(idx_, score_, want, tok_, noise_seed_, noise_base_, noise_inv_temp_, noise_log_cut_, s_);
    }
    if (d_drafts_map0) {
        tqllm_cuda::dflash_pack_drafts(anchor, tok_, want, dst_block_dev0, d_drafts_map0, d_block_sysmem_map0, s_);
    } else {
        ck(cudaMemcpyAsync(dst_block_dev0, &h_io_->anchor, sizeof(uint32_t), cudaMemcpyHostToDevice, s_));
        ck(cudaMemcpyAsync(dst_block_dev0 + 1, tok_, size_t(want) * sizeof(uint32_t), cudaMemcpyDeviceToDevice, s_));
        ck(cudaMemcpyAsync(h_drafts_out, tok_, size_t(want) * sizeof(uint32_t), cudaMemcpyDeviceToHost, s_));
    }
    if (dst_block_dev1 && tp2_) {
        const size_t blk_bytes = size_t(1 + want) * sizeof(uint32_t);
        if (tp_dev0_ == tp1_.dev) {
            ck(cudaMemcpyAsync(dst_block_dev1, dst_block_dev0, blk_bytes, cudaMemcpyDeviceToDevice, s_));
            ck(cudaEventRecord(tp_fork_ev_, s_));
            ck(cudaSetDevice(tp1_.dev));
            ck(cudaStreamWaitEvent(tp1_.s, tp_fork_ev_, 0));
            ck(cudaSetDevice(tp_dev0_));
        } else if (tp2_p2p_) {
            ck(cudaMemcpyPeerAsync(dst_block_dev1, tp1_.dev, dst_block_dev0, tp_dev0_, blk_bytes, s_));
            ck(cudaEventRecord(tp_fork_ev_, s_));
            ck(cudaSetDevice(tp1_.dev));
            ck(cudaStreamWaitEvent(tp1_.s, tp_fork_ev_, 0));
            ck(cudaSetDevice(tp_dev0_));
        } else {
            tqllm_cuda::dflash_tp_stage_bf16(reinterpret_cast<const __nv_bfloat16 *>(dst_block_dev0),
                                             tp0_map_self_[0], (1 + want) * 2, s_);
            ck(cudaEventRecord(tp_fork_ev_, s_));
            ck(cudaSetDevice(tp1_.dev));
            ck(cudaStreamWaitEvent(tp1_.s, tp_fork_ev_, 0));
            tqllm_cuda::dflash_tp_load_bf16(tp1_.map_peer[0], reinterpret_cast<__nv_bfloat16 *>(dst_block_dev1),
                                            (1 + want) * 2, tp1_.s);
            ck(cudaSetDevice(tp_dev0_));
        }
    }
    return true;
}

std::vector<uint32_t> Dflash2Drafter::draft(uint32_t anchor, uint32_t pos, int want, const EmbedFn & embed, const HeadFn & head) {
    const int B = block_;
    want = std::min(want, B - 1);
    last_confs_.clear();
    if (want <= 0 || off()) return {};
    if (!fits_on_card([&] { run_lattice(anchor, pos, embed, head, want); })) { stop_drafting(); return {}; }
    if (noise_on_) {
        tqllm_cuda::dflash_chain_coupled(idx_, score_, want, tok_, noise_seed_, noise_base_, noise_inv_temp_, noise_log_cut_, s_);
    }
    ck(cudaMemcpyAsync(h_io_->out, tok_, size_t(want) * sizeof(uint32_t), cudaMemcpyDeviceToHost, s_));
    if (tau_ > 0.f || record_confs_) {
        ck(cudaMemcpyAsync(h_io_->cand, idx_, size_t(B) * 16u * sizeof(uint32_t), cudaMemcpyDeviceToHost, s_));
        ck(cudaMemcpyAsync(h_io_->val, vals_, size_t(B) * 16u * sizeof(float), cudaMemcpyDeviceToHost, s_));
    }
    ck(cudaStreamSynchronize(s_));
    std::vector<uint32_t> out(h_io_->out, h_io_->out + want);
    if (record_confs_) {
        last_confs_.resize(static_cast<size_t>(want));
        for (int j = 0; j < want; ++j) {
            const float * v = h_io_->val + size_t(j + 1) * 16; const uint32_t * c = h_io_->cand + size_t(j + 1) * 16;
            float mx = v[0], sum = 0.f, mine = 0.f;
            for (int q = 1; q < 16; ++q) mx = std::max(mx, v[q]);
            for (int q = 0; q < 16; ++q) { const float e = std::exp(v[q] - mx); sum += e; if (c[q] == out[size_t(j)]) mine = e; }
            last_confs_[static_cast<size_t>(j)] = sum > 0.f ? mine / sum : 0.f;
        }
    }
    if (tau_ > 0.f)
        for (int j = 1; j < want; ++j) {
            const float * v = h_io_->val + size_t(j + 1) * 16; const uint32_t * c = h_io_->cand + size_t(j + 1) * 16;
            float mx = v[0], sum = 0.f, mine = 0.f;
            for (int q = 1; q < 16; ++q) mx = std::max(mx, v[q]);
            for (int q = 0; q < 16; ++q) { const float e = std::exp(v[q] - mx); sum += e; if (c[q] == out[size_t(j)]) mine = e; }
            if (mine < tau_ * sum) { out.resize(size_t(j)); break; }
        }
    return out;
}

Dflash2TreeDraft Dflash2Drafter::draft_tree_candidates(uint32_t anchor, uint32_t pos, int budget,
                                                       const EmbedFn & embed, const HeadFn & head,
                                                       float inv_temp, float min_prob, bool want_chain) {
    budget = std::clamp(budget, 0, 15);
    Dflash2TreeDraft out{};
    const int n_head = std::min(budget, block_ - 1), B_lat = n_head + 1;
    const bool drafts = budget && block_ > 1 && !off() && (fits_on_card([&] {
        run_lattice(anchor, pos, embed, head, n_head, /*run_chain=*/false);
        tqllm_cuda::dflash_tree(idx_, score_, anchor_dev_, B_lat, budget,
                                tree_dev_->tok, tree_dev_->par, tree_dev_->dep, s_, inv_temp, min_prob,
                                tree_dev_->path_prob,
                                want_chain ? tree_dev_->chain_tok : nullptr,
                                want_chain ? tree_dev_->chain_prob : nullptr,
                                {noise_seed_, noise_base_, noise_inv_temp_, noise_log_cut_, noise_on_});
    }) || stop_drafting());
    if (!drafts) {
        out.tok[0] = anchor;
        out.par[0] = -1;
        out.dep[0] = 0;
        out.path_prob[0] = 1.f;
        out.n = 1;
        if (want_chain) {
            out.chain_tok[0] = anchor;
            out.chain_prob[0] = 1.f;
            out.chain_n = 1;
        }
        return out;
    }
    const size_t copy_bytes = want_chain ? offsetof(Dflash2TreeDraft, n)
                                         : offsetof(Dflash2TreeDraft, chain_tok);
    ck(cudaMemcpyAsync(&h_io_->tree, tree_dev_, copy_bytes, cudaMemcpyDeviceToHost, s_));
    ck(cudaStreamSynchronize(s_));
    std::memcpy(&out, &h_io_->tree, copy_bytes);
    const int max_n = budget + 1;
    out.n = 1;
    while (out.n < max_n && out.dep[out.n] >= 0) ++out.n;
    out.chain_n = want_chain ? B_lat : 0;
    return out;
}

void Dflash2Drafter::draft_tree(uint32_t anchor, uint32_t pos, int budget, const EmbedFn & embed, const HeadFn & head,
                                std::vector<int> & tokens, std::vector<int> & parents, std::vector<int> & depths,
                                float inv_temp, float min_prob) {
    const Dflash2TreeDraft d = draft_tree_candidates(anchor, pos, budget, embed, head, inv_temp, min_prob, false);
    tokens.resize(size_t(d.n));
    parents.resize(size_t(d.n));
    depths.resize(size_t(d.n));
    for (int i = 0; i < d.n; ++i) {
        tokens[size_t(i)] = int(d.tok[i]);
        parents[size_t(i)] = d.par[i];
        depths[size_t(i)] = d.dep[i];
    }
}

}  // namespace tqllm
