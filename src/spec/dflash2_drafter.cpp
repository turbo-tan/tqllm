#include "dflash2_drafter.hpp"

#include "dequant.hpp"
#include "dflash_kernels.cuh"
#include "fp8_gemm.cuh"
#include "gguf.hpp"
#include "quant_kernels.cuh"
#include "attention_gen.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace tqllm {
namespace {
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(std::string("DFlash2 drafter: ") + cudaGetErrorString(e)); }
}

void * Dflash2Drafter::dev(size_t bytes) {
    void * p = nullptr;
    ck(cudaMalloc(&p, std::max<size_t>(bytes, 16)));
    owned_.push_back(p); bytes_ += bytes;
    return p;
}

void Dflash2Drafter::free_dev(void * p, size_t bytes) {
    if (!p) return;
    const auto it = std::find(owned_.begin(), owned_.end(), p);
    if (it != owned_.end()) owned_.erase(it);
    cudaFree(p);
    bytes_ = bytes_ >= bytes ? bytes_ - bytes : 0;
}

template <class T>
void Dflash2Drafter::realloc_dev(T *& ptr, size_t & cap_elems, size_t need_elems) {
    if (cap_elems >= need_elems) return;
    if (ptr) {
        ck(cudaStreamSynchronize(s_));
        invalidate_graphs();
        free_dev(ptr, cap_elems * sizeof(T));
        ptr = nullptr;
        cap_elems = 0;
    }
    ptr = static_cast<T *>(dev(need_elems * sizeof(T)));
    cap_elems = need_elems;
}

void Dflash2Drafter::invalidate_graphs() {
    if (graphs_.empty() && inj_graphs_.empty()) return;
    ck(cudaStreamSynchronize(s_));
    for (auto & kv : graphs_) cudaGraphExecDestroy(kv.second);
    for (auto & kv : inj_graphs_) cudaGraphExecDestroy(kv.second);
    graphs_.clear();
    inj_graphs_.clear();
}

Dflash2Drafter::~Dflash2Drafter() {
    for (auto & kv : graphs_) cudaGraphExecDestroy(kv.second);
    for (auto & kv : inj_graphs_) cudaGraphExecDestroy(kv.second);
    for (void * p : owned_) cudaFree(p);
    if (mlogits_) cudaFree(mlogits_);
    if (mhost_inj_) cudaFreeHost(mhost_inj_);
    if (mhost_drf_) cudaFreeHost(mhost_drf_);
    if (inj_h2d_done_) cudaEventDestroy(inj_h2d_done_);
    if (drf_h2d_done_) cudaEventDestroy(drf_h2d_done_);
}

void * Dflash2Drafter::host_pin(void *& ptr, size_t & cap, size_t bytes) {
    if (cap < bytes) {
        if (ptr) ck(cudaFreeHost(ptr));
        ck(cudaMallocHost(&ptr, std::max<size_t>(bytes, 256)));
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
    if (int(f.num(A + "embedding_length")) != hidden_) throw std::runtime_error("DFlash2 drafter: hidden size differs from the target");
    if (f.tensors.count("markov_w1.weight")) throw std::runtime_error("DFlash2 drafter: a DSpark file (not supported by this module)");
    ffn_ = int(f.num(A + "feed_forward_length")); heads_ = int(f.num(A + "attention.head_count"));
    kvheads_ = int(f.num(A + "attention.head_count_kv")); hd_ = int(f.num(A + "attention.key_length"));
    block_ = int(f.num(A + "block_size")); group_ = int(f.num(A + "conv_group_size"));
    window_ = int(f.num(A + "attention.sliding_window", 0)); rank_ = int(f.num(A + "selector_rank"));
    theta_ = float(f.num(A + "rope.freq_base"));
    mask_id_ = uint32_t(f.num("tokenizer.ggml.mask_token_id"));
    if (f.has(A + "tap_mode") && f.str(A + "tap_mode") == "next_attn_mix") next_attn_mix_ = true;
    if (hd_ != 128 || int(f.num(A + "selector_top_k")) != 16 || int(f.num(A + "conv_kernel_size")) != 2 || block_ > 16 || window_ <= 0)
        throw std::runtime_error("DFlash2 drafter: unsupported shape");
    for (double v : f.kv.at(A + "target_layers").arr) layers_.push_back(int(v) - 1);  // one-based in the GGUF
    const int H = hidden_, nf = int(layers_.size()), qd = heads_ * hd_, kd = kvheads_ * hd_, nl = int(f.num(A + "block_count"));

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
            out.parts.push_back(format(type)->load(raw, rows, cols, up, s_));
            raw.clear(); rows = 0;
        };
        for (const auto & n : names) {
            const auto & t = f.tensors.at(n);
            if (t.ne.size() != 2 || int(t.ne[0]) != cols) throw std::runtime_error("DFlash2 drafter: unexpected shape for " + n);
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
    const size_t max_py = B * size_t(std::max({L_[0].w_qkv.rows, L_[0].w_gu.rows, w_kv_all_.rows}));
    part_y_ = static_cast<__nv_bfloat16 *>(dev(max_py * 2)); part_y_cap_ = max_py;
    inj_g_ = static_cast<__nv_bfloat16 *>(dev(B * size_t(H) * 2));
    inj_kv_ = static_cast<__nv_bfloat16 *>(dev(B * size_t(w_kv_all_.rows) * 2));
    inj_cap_ = block_;
    part_ = static_cast<float *>(dev(size_t(tqllm_cuda::attention_gen_partial_floats(heads_, ring_, block_)) * 4));
    logits_ = static_cast<float *>(dev(B * size_t(head_vocab) * 4));
    vals_ = static_cast<float *>(dev(B * 16 * 4)); idx_ = static_cast<uint32_t *>(dev(B * 16 * 4));
    score_ = static_cast<float *>(dev(B * 256 * 4)); tok_ = static_cast<uint32_t *>(dev(B * 4));
    anchor_dev_ = static_cast<uint32_t *>(dev(sizeof(uint32_t)));
    tree_tok_ = static_cast<uint32_t *>(dev(16 * sizeof(uint32_t)));
    tree_par_ = static_cast<int *>(dev(16 * sizeof(int)));
    tree_dep_ = static_cast<int *>(dev(16 * sizeof(int)));
    topk_scratch_bytes_ = std::max(size_t(B) * 64 * 16 * 8, tqllm_cuda::u4h_topk16_scratch_bytes(B));
    topk_scratch_ = dev(topk_scratch_bytes_); pos_ = static_cast<int *>(dev(2 * sizeof(int)));
}

void Dflash2Drafter::mm(const Mat & m, const __nv_bfloat16 * x, __nv_bfloat16 * y, int n) {
    const size_t need = size_t(n) * m.cols;
    realloc_dev(xh_, xh_cap_, need);
    tqllm_cuda::bf16_to_h(x, xh_, int(need), s_);
    if (n > 64 && n <= 2048 && tqllm_cuda::Fp8Gemm::mxfp8_supported() && (m.cols % 32) == 0 && (m.rows % 16) == 0) {
        size_t fr = 0, tot = 0;
        const bool have_room = fp8_ || (cudaMemGetInfo(&fr, &tot) == cudaSuccess && fr >= (size_t(1536) << 20));
        if (have_room) {
            if (!fp8_) {
                fp8_ = std::make_unique<tqllm_cuda::Fp8Gemm>();
                const size_t max_rows = std::max({size_t(hidden_), size_t(w_kv_all_.rows), size_t(L_[0].w_qkv.rows), size_t(L_[0].w_gu.rows)});
                const size_t max_cols = std::max({size_t(fc_.cols), size_t(ffn_), size_t(heads_ * hd_)});
                const size_t res_cap = fr >= (size_t(4) << 30) ? (size_t(512) << 20) : (size_t(384) << 20);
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
    if (n > 64 && m.fmt->gemm(m, xh_, y, n, s_)) return;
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

void Dflash2Drafter::set_sequences(int n) {
    if (n < 1) throw std::invalid_argument("DFlash2 drafter: at least one sequence");
    const size_t kd = size_t(kvheads_) * hd_;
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
}

void Dflash2Drafter::select_sequence(int s) {
    if (rings_.empty() && s == 0) return;
    if (s < 0 || s >= int(rings_.size())) throw std::invalid_argument("DFlash2 drafter: no sequence " + std::to_string(s));
    for (size_t l = 0; l < L_.size(); ++l) { L_[l].kc = rings_[size_t(s)][2 * l]; L_[l].vc = rings_[size_t(s)][2 * l + 1]; }
}

void Dflash2Drafter::inject_slice(const __nv_bfloat16 * feats, int n, uint32_t pos0) {
    if (n <= 0) return;
    const int H = hidden_, kd = kvheads_ * hd_, ts = w_kv_all_.rows;
    if (inj_cap_ < n) {
        ck(cudaStreamSynchronize(s_));
        invalidate_graphs();
        free_dev(inj_g_, size_t(inj_cap_) * H * sizeof(__nv_bfloat16));
        free_dev(inj_kv_, size_t(inj_cap_) * ts * sizeof(__nv_bfloat16));
        inj_g_ = static_cast<__nv_bfloat16 *>(dev(size_t(n) * H * 2));
        inj_kv_ = static_cast<__nv_bfloat16 *>(dev(size_t(n) * ts * 2));
        inj_cap_ = n;
    }
    const int p = int(pos0);
    ck(cudaMemcpyAsync(pos_ + 1, &p, sizeof(int), cudaMemcpyHostToDevice, s_));
    auto run_inj = [&] {
        mm(fc_, feats, inj_g_, n);
        tqllm_cuda::dflash_rms(inj_g_, H, 0, enc_norm_, inj_g_, H, 0, H, 1, n, eps_, s_);
        mm(w_kv_all_, inj_g_, inj_kv_, n);
        for (size_t l = 0; l < L_.size(); ++l) {
            __nv_bfloat16 * K = inj_kv_ + l * 2 * kd;
            tqllm_cuda::dflash_rms(K, ts, hd_, L_[l].k_norm, K, ts, hd_, hd_, kvheads_, n, eps_, s_);
            tqllm_cuda::dflash_rope(K, ts, n, kvheads_, hd_, hd_, pos_ + 1, theta_, s_);
            tqllm_cuda::dflash_cache_write(K, K + kd, ts, n, L_[l].kc, L_[l].vc, pos_ + 1, kvheads_, hd_, s_, ring_);
        }
    };
    if (n > block_) { run_inj(); return; }
    if (!inj_warmed_) { inj_warmed_ = true; run_inj(); return; }
    const std::tuple<const void *, const void *, const void *, int> ikey{feats, L_[0].kc, inj_g_, n};
    auto it = inj_graphs_.find(ikey);
    if (it == inj_graphs_.end()) {
        cudaGraph_t cg = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal));
        run_inj();
        ck(cudaStreamEndCapture(s_, &cg));
        ck(cudaGraphInstantiate(&exec, cg, 0));
        ck(cudaGraphDestroy(cg));
        it = inj_graphs_.emplace(ikey, exec).first;
    }
    ck(cudaGraphLaunch(it->second, s_));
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
    constexpr int kInjSlice = 512;
    if (n <= kInjSlice) { inject_slice(feats, n, pos0); return; }
    for (int off = 0; off < n; off += kInjSlice)
        inject_slice(feats + size_t(off) * size_t(features()), std::min(kInjSlice, n - off), pos0 + uint32_t(off));
}

void Dflash2Drafter::ensure_multi(int seqs, bool need_logits) {
    const int H = hidden_, B = block_, qd = heads_ * hd_;
    const size_t N = size_t(seqs) * size_t(B), M = size_t(seqs) * size_t(B - 1);
    if (multi_cap_ < seqs) {
        const size_t nh = N * size_t(H) * 2;
        mx_ = static_cast<__nv_bfloat16 *>(dev(nh));
        mr_ = static_cast<__nv_bfloat16 *>(dev(nh));
        ma_ = static_cast<__nv_bfloat16 *>(dev(nh));
        mb_ = static_cast<__nv_bfloat16 *>(dev(nh));
        mte_ = static_cast<__nv_bfloat16 *>(dev(nh));
        mte_masked_ = static_cast<__nv_bfloat16 *>(dev(M * size_t(H) * 2));
        mt_ = static_cast<__nv_bfloat16 *>(dev(N * size_t(std::max(L_[0].w_qkv.rows, L_[0].w_gu.rows)) * 2));
        mo_ = static_cast<__nv_bfloat16 *>(dev(N * size_t(qd) * 2));
        mq_ = static_cast<__nv_bfloat16 *>(dev(N * size_t(qd) * 2));
        mact_ = static_cast<__nv_bfloat16 *>(dev(N * size_t(ffn_) * 2));
        mdyn_ = static_cast<__nv_bfloat16 *>(dev(N * size_t(conv_rows_) * 2));
        mdynf_ = static_cast<__nv_bfloat16 *>(dev(N * size_t(conv_rows_) * 2));
        mgate_ = static_cast<__nv_bfloat16 *>(dev(N * size_t(rank_) * 2));
        const size_t pstride = size_t(tqllm_cuda::attention_gen_partial_floats(heads_, ring_, B));
        mpart_ = static_cast<float *>(dev(size_t(seqs) * pstride * 4));
        mvals_ = static_cast<float *>(dev(N * 16 * 4));
        midx_ = static_cast<uint32_t *>(dev(N * 16 * 4));
        mvals_masked_ = static_cast<float *>(dev(M * 16 * 4));
        midx_masked_ = static_cast<uint32_t *>(dev(M * 16 * 4));
        mscore_ = static_cast<float *>(dev(N * 256 * 4));
        mtok_ = static_cast<uint32_t *>(dev(N * 4));
        auto align16 = [](size_t v) { return (v + 15) / 16 * 16; };
        const size_t o_pos = 0;
        const size_t o_off = o_pos + align16(size_t(seqs) * sizeof(int));
        const size_t o_n = o_off + align16(size_t(seqs) * sizeof(int));
        const size_t o_anc = o_n + align16(size_t(seqs) * sizeof(int));
        const size_t o_kc = o_anc + align16(size_t(seqs) * sizeof(uint32_t));
        const size_t o_vc = o_kc + align16(L_.size() * size_t(seqs) * sizeof(__nv_bfloat16 *));
        const size_t o_fts = o_vc + align16(L_.size() * size_t(seqs) * sizeof(__nv_bfloat16 *));
        const size_t meta_bytes = o_fts + align16(size_t(seqs) * sizeof(const __nv_bfloat16 *));
        mmeta_dev_ = dev(meta_bytes);
        mmeta_inj_dev_ = dev(meta_bytes);
        if (!inj_h2d_done_) ck(cudaEventCreateWithFlags(&inj_h2d_done_, cudaEventDisableTiming));
        if (!drf_h2d_done_) ck(cudaEventCreateWithFlags(&drf_h2d_done_, cudaEventDisableTiming));
        const size_t need_scr = std::max(N * 64 * 16 * 8, tqllm_cuda::u4h_topk16_scratch_bytes(int(M)));
        if (topk_scratch_bytes_ < need_scr) { topk_scratch_ = dev(need_scr); topk_scratch_bytes_ = need_scr; }
        multi_cap_ = seqs;
    }
    if (need_logits && !mlogits_) {
        const int hv = shortlist_k_ > 0 ? shortlist_k_ : vocab_;
        const int max_chunk = 128;
        const size_t bytes = size_t(max_chunk) * size_t(hv) * 4;
        ck(cudaMalloc(&mlogits_, bytes));
        mlogits_cap_ = max_chunk;
    }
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
    const int H = hidden_, kd = kvheads_ * hd_, ts = w_kv_all_.rows, nf = features();
    if (minj_cap_ < total) { minj_feats_ = static_cast<__nv_bfloat16 *>(dev(size_t(total) * size_t(nf) * 2)); minj_cap_ = total; }
    if (inj_cap_ < total) {
        inj_g_ = static_cast<__nv_bfloat16 *>(dev(size_t(total) * size_t(H) * 2));
        inj_kv_ = static_cast<__nv_bfloat16 *>(dev(size_t(total) * size_t(ts) * 2));
        inj_cap_ = total;
    }
    ensure_multi(S, false);
    if (inj_h2d_done_) ck(cudaEventSynchronize(inj_h2d_done_));
    auto align16 = [](size_t v) { return (v + 15) / 16 * 16; };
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
    ck(cudaMemcpyAsync(db, hb, meta_bytes, cudaMemcpyHostToDevice, s_));
    ck(cudaEventRecord(inj_h2d_done_, s_));
    tqllm_cuda::dflash_gather_multi(inj_feats, inj_off, inj_n, minj_feats_, nf, max_n, S, s_);
    mm(fc_, minj_feats_, inj_g_, total);
    tqllm_cuda::dflash_rms(inj_g_, H, 0, enc_norm_, inj_g_, H, 0, H, 1, total, eps_, s_);
    mm(w_kv_all_, inj_g_, inj_kv_, total);
    for (size_t l = 0; l < L_.size(); ++l) {
        tqllm_cuda::dflash_rms(inj_kv_ + l * 2 * kd, ts, hd_, L_[l].k_norm, inj_kv_ + l * 2 * kd, ts, hd_, hd_, kvheads_, total, eps_, s_);
        __nv_bfloat16 * Kl = inj_kv_ + l * 2 * kd;
        tqllm_cuda::dflash_rope_multi(Kl, 0, ts, max_n, kvheads_, hd_, hd_, inj_pos, inj_off, inj_n, S, theta_, s_);
        tqllm_cuda::dflash_cache_write_multi(Kl, Kl + kd, 0, ts, max_n, inj_kc + l * size_t(S), inj_vc + l * size_t(S),
                                             inj_pos, inj_off, inj_n, kvheads_, hd_, S, s_, ring_);
    }
}

std::vector<std::vector<uint32_t>> Dflash2Drafter::draft_multi(
    const std::vector<int> & seqs, const std::vector<uint32_t> & anchors, const std::vector<uint32_t> & pos0s,
    int want, const EmbedFn & embed, const HeadFn & head) {
    const int S = int(seqs.size()), B = block_, H = hidden_, qd = heads_ * hd_, kd = kvheads_ * hd_;
    std::vector<std::vector<uint32_t>> res(static_cast<size_t>(S));
    want = std::min(want, B - 1);
    if (S == 0 || want <= 0) return res;
    if (S == 1) {
        select_sequence(seqs[0]);
        res[0] = draft(anchors[0], pos0s[0], want, embed, head);
        return res;
    }
    ensure_multi(S, !head_topk_);
    if (drf_h2d_done_) ck(cudaEventSynchronize(drf_h2d_done_));
    const int N = S * B, W = want, M = S * W, hv = shortlist_k_ > 0 ? shortlist_k_ : vocab_;
    auto align16 = [](size_t v) { return (v + 15) / 16 * 16; };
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
    for (size_t li = 0; li < L_.size(); ++li) {
        const auto & y = L_[li];
        ck(cudaMemcpyAsync(mr_, mx_, size_t(N) * size_t(H) * 2, cudaMemcpyDeviceToDevice, s_));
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
        tqllm_cuda::dflash_conv(ma_, mdyn_, conv_rows_, y.attn_conv_base, 1, mb_, N, H, group_, s_, B);
        tqllm_cuda::dflash_residual(mb_, mr_, N * H, s_);
        tqllm_cuda::dflash_rms(mb_, H, 0, y.ffn_norm, ma_, H, 0, H, 1, N, eps_, s_);
        mm(y.conv_ffn, ma_, mdynf_, N);
        tqllm_cuda::dflash_conv(ma_, mdynf_, conv_rows_, y.ffn_conv_base, 0, mx_, N, H, group_, s_, B);
        mm(y.w_gu, mx_, mt_, N);
        tqllm_cuda::dflash_swiglu(mt_, N, ffn_, mact_, s_);
        mm(y.down, mact_, ma_, N);
        tqllm_cuda::dflash_conv(ma_, mdynf_, conv_rows_, y.ffn_conv_base, 1, mx_, N, H, group_, s_, B);
        tqllm_cuda::dflash_residual(mx_, mb_, N * H, s_);
    }
    tqllm_cuda::dflash_rms(mx_, H, 0, out_norm_, mte_, H, 0, H, 1, N, eps_, s_);
    ck(cudaMemcpy2DAsync(mte_masked_, size_t(W) * size_t(H) * 2, mte_ + H, size_t(B) * size_t(H) * 2,
                         size_t(W) * size_t(H) * 2, size_t(S), cudaMemcpyDeviceToDevice, s_));
    if (head_topk_) {
        head_topk_(mte_masked_, M, mvals_masked_, midx_masked_, topk_scratch_, s_);
    } else {
        for (int b = 0; b < M; b += mlogits_cap_) {
            const int cur = std::min(mlogits_cap_, M - b);
            head(mte_masked_ + size_t(b) * size_t(H), cur, mlogits_, s_);
            tqllm_cuda::topk16_big(mlogits_, hv, cur, mvals_masked_ + size_t(b) * 16, midx_masked_ + size_t(b) * 16, topk_scratch_, s_);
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
    return res;
}

void Dflash2Drafter::run_lattice(uint32_t anchor, uint32_t pos, const EmbedFn & embed, const HeadFn & head, int max_head_rows) {
    const int H = hidden_, B = block_, qd = heads_ * hd_, kd = kvheads_ * hd_;
    const int n_head = (max_head_rows > 0 && max_head_rows < B - 1) ? max_head_rows : (B - 1);
    const int B_lat = n_head + 1;
    std::vector<uint32_t> blk(size_t(B), mask_id_); blk[0] = anchor;
    ck(cudaMemcpyAsync(anchor_dev_, &anchor, sizeof(uint32_t), cudaMemcpyHostToDevice, s_));
    const int p = int(pos);
    ck(cudaMemcpyAsync(pos_, &p, sizeof(int), cudaMemcpyHostToDevice, s_));
    embed(blk, x_, s_);
    int bucket = 256; while (bucket < p + B) bucket *= 2;
    const int hv = shortlist_k_ > 0 ? shortlist_k_ : vocab_;
    auto run_body = [&] {
        for (const auto & y : L_) {
            ck(cudaMemcpyAsync(r_, x_, size_t(B) * H * 2, cudaMemcpyDeviceToDevice, s_));
            tqllm_cuda::dflash_rms(x_, H, 0, y.attn_norm, a_, H, 0, H, 1, B, eps_, s_);
            mm(y.conv_attn, a_, dyn_, B);
            tqllm_cuda::dflash_conv(a_, dyn_, conv_rows_, y.attn_conv_base, 0, b_, B, H, group_, s_);
            mm(y.w_qkv, b_, t_, B);
            const int rows = y.w_qkv.rows; __nv_bfloat16 * K0 = t_ + qd;
            tqllm_cuda::dflash_rms(t_, rows, hd_, y.q_norm, q_, qd, hd_, hd_, heads_, B, eps_, s_);
            tqllm_cuda::dflash_rms(K0, rows, hd_, y.k_norm, K0, rows, hd_, hd_, kvheads_, B, eps_, s_);
            tqllm_cuda::dflash_rope(q_, qd, B, heads_, hd_, hd_, pos_, theta_, s_);
            tqllm_cuda::dflash_rope(K0, rows, B, kvheads_, hd_, hd_, pos_, theta_, s_);
            tqllm_cuda::dflash_cache_write(K0, K0 + kd, rows, B, y.kc, y.vc, pos_, kvheads_, hd_, s_, ring_);
            tqllm_cuda::attention_gen128(q_, y.kc, y.vc, o_, part_, pos_, B, bucket, heads_, kvheads_, 1.f / std::sqrt(float(hd_)), false,
                                         window_, s_, ring_);
            mm(y.wo, o_, a_, B);
            tqllm_cuda::dflash_conv(a_, dyn_, conv_rows_, y.attn_conv_base, 1, b_, B, H, group_, s_);
            tqllm_cuda::dflash_residual(b_, r_, B * H, s_);
            tqllm_cuda::dflash_rms(b_, H, 0, y.ffn_norm, a_, H, 0, H, 1, B, eps_, s_);
            mm(y.conv_ffn, a_, dynf_, B);
            tqllm_cuda::dflash_conv(a_, dynf_, conv_rows_, y.ffn_conv_base, 0, x_, B, H, group_, s_);
            mm(y.w_gu, x_, t_, B);
            tqllm_cuda::dflash_swiglu(t_, B, ffn_, act_, s_);
            mm(y.down, act_, a_, B);
            tqllm_cuda::dflash_conv(a_, dynf_, conv_rows_, y.ffn_conv_base, 1, x_, B, H, group_, s_);
            tqllm_cuda::dflash_residual(x_, b_, B * H, s_);
        }
        tqllm_cuda::dflash_rms(x_, H, 0, out_norm_, te_, H, 0, H, 1, B, eps_, s_);
        if (head_topk_) {
            head_topk_(te_ + H, n_head, vals_ + 16, idx_ + 16, topk_scratch_, s_);
        } else {
            head(te_ + H, n_head, logits_, s_);
            tqllm_cuda::topk16_big(logits_, hv, n_head, vals_ + 16, idx_ + 16, topk_scratch_, s_);
        }
        if (shortlist_map_) tqllm_cuda::map_ids(idx_ + 16, shortlist_map_, n_head * 16, s_);
        mm(sel_hidden_, te_, gate_, B_lat);
        tqllm_cuda::dflash_lattice(idx_, vals_, gate_, rank_, tqllm_cuda::SelTable{sel_next_}, tqllm_cuda::SelTable{sel_prev_}, 0, B_lat, rank_, score_, s_, anchor_dev_);
    };
    if (!warmed_) {
        warmed_ = true;
        run_body();
    } else {
        const std::tuple<const void *, int, int> gkey{L_[0].kc, bucket, n_head};
        auto it = graphs_.find(gkey);
        if (it == graphs_.end()) {
            cudaGraph_t cg = nullptr;
            cudaGraphExec_t exec = nullptr;
            ck(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal));
            run_body();
            ck(cudaStreamEndCapture(s_, &cg));
            ck(cudaGraphInstantiate(&exec, cg, 0));
            ck(cudaGraphDestroy(cg));
            it = graphs_.emplace(gkey, exec).first;
        }
        ck(cudaGraphLaunch(it->second, s_));
    }
}

std::vector<uint32_t> Dflash2Drafter::draft(uint32_t anchor, uint32_t pos, int want, const EmbedFn & embed, const HeadFn & head) {
    const int B = block_;
    want = std::min(want, B - 1);
    if (want <= 0) return {};
    run_lattice(anchor, pos, embed, head, want);
    if (noise_on_)
        tqllm_cuda::dflash_chain_coupled(idx_, score_, want, tok_, noise_seed_, noise_base_, noise_inv_temp_, noise_log_cut_, s_);
    else
        tqllm_cuda::dflash_chain(idx_, score_, want, tok_, s_);
    std::vector<uint32_t> out(static_cast<size_t>(want)), cand(size_t(B) * 16); std::vector<float> val(size_t(B) * 16);
    ck(cudaMemcpyAsync(out.data(), tok_, size_t(want) * 4, cudaMemcpyDeviceToHost, s_));
    if (tau_ > 0.f || record_confs_) {
        ck(cudaMemcpyAsync(cand.data(), idx_, cand.size() * 4, cudaMemcpyDeviceToHost, s_));
        ck(cudaMemcpyAsync(val.data(), vals_, val.size() * 4, cudaMemcpyDeviceToHost, s_));
    }
    ck(cudaStreamSynchronize(s_));
    last_confs_.clear();
    if (record_confs_) {
        last_confs_.resize(static_cast<size_t>(want));
        for (int j = 0; j < want; ++j) {
            const float * v = val.data() + size_t(j + 1) * 16; const uint32_t * c = cand.data() + size_t(j + 1) * 16;
            float mx = v[0], sum = 0.f, mine = 0.f;
            for (int q = 1; q < 16; ++q) mx = std::max(mx, v[q]);
            for (int q = 0; q < 16; ++q) { const float e = std::exp(v[q] - mx); sum += e; if (c[q] == out[size_t(j)]) mine = e; }
            last_confs_[static_cast<size_t>(j)] = sum > 0.f ? mine / sum : 0.f;
        }
    }
    // the chain stops at the first draft whose probability among its position's 16 best is below tau_ (at least one draft):
    // a block of 7 drafts of which ~3 are accepted made every verify step route 8 rows through the experts
    if (tau_ > 0.f)
        for (int j = 1; j < want; ++j) {
            const float * v = val.data() + size_t(j + 1) * 16; const uint32_t * c = cand.data() + size_t(j + 1) * 16;
            float mx = v[0], sum = 0.f, mine = 0.f;
            for (int q = 1; q < 16; ++q) mx = std::max(mx, v[q]);
            for (int q = 0; q < 16; ++q) { const float e = std::exp(v[q] - mx); sum += e; if (c[q] == out[size_t(j)]) mine = e; }
            if (mine < tau_ * sum) { out.resize(size_t(j)); break; }
        }
    return out;
}

void Dflash2Drafter::draft_tree(uint32_t anchor, uint32_t pos, int budget, const EmbedFn & embed, const HeadFn & head,
                                std::vector<int> & tokens, std::vector<int> & parents, std::vector<int> & depths,
                                float inv_temp, float min_prob) {
    budget = std::clamp(budget, 0, 15);
    const int n = budget + 1;
    tokens.assign(size_t(n), int(anchor));
    parents.assign(size_t(n), -1);
    depths.assign(size_t(n), 0);
    if (!budget) return;
    run_lattice(anchor, pos, embed, head);
    tqllm_cuda::dflash_tree(idx_, score_, anchor_dev_, block_, budget, tree_tok_, tree_par_, tree_dep_, s_, inv_temp, min_prob);
    std::vector<uint32_t> ut(size_t(n), anchor);
    ck(cudaMemcpyAsync(ut.data(), tree_tok_, size_t(n) * sizeof(uint32_t), cudaMemcpyDeviceToHost, s_));
    ck(cudaMemcpyAsync(parents.data(), tree_par_, size_t(n) * sizeof(int), cudaMemcpyDeviceToHost, s_));
    ck(cudaMemcpyAsync(depths.data(), tree_dep_, size_t(n) * sizeof(int), cudaMemcpyDeviceToHost, s_));
    ck(cudaStreamSynchronize(s_));
    int actual_n = 1;
    while (actual_n < n && depths[size_t(actual_n)] >= 0) ++actual_n;
    tokens.resize(size_t(actual_n));
    parents.resize(size_t(actual_n));
    depths.resize(size_t(actual_n));
    for (int i = 0; i < actual_n; ++i) tokens[size_t(i)] = int(ut[size_t(i)]);
}

}  // namespace tqllm
