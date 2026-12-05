#include "dflash2_drafter.hpp"

#include "dequant.hpp"
#include "dflash_kernels.cuh"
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

Dflash2Drafter::~Dflash2Drafter() {
    for (auto & kv : graphs_) cudaGraphExecDestroy(kv.second);
    for (auto & kv : inj_graphs_) cudaGraphExecDestroy(kv.second);
    for (void * p : owned_) cudaFree(p);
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
    if (hd_ != 128 || int(f.num(A + "selector_top_k")) != 16 || int(f.num(A + "conv_kernel_size")) != 2 || block_ > 8 || window_ <= 0)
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
        std::vector<float> v(size_t(rk * vc)); dequantize_host_rows(t.type, b.data(), v.data(), vc, rk);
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
    for (int l = 0; l < nl; ++l) {
        const auto p = "blk." + std::to_string(l) + ".";
        Layer y;
        y.attn_norm = f32(p + "attn_norm.weight", size_t(H)); y.q_norm = f32(p + "attn_q_norm.weight", size_t(hd_));
        y.k_norm = f32(p + "attn_k_norm.weight", size_t(hd_)); y.ffn_norm = f32(p + "ffn_norm.weight", size_t(H));
        y.attn_conv_base = f32(p + "attn_conv_base", size_t(H) * 4); y.ffn_conv_base = f32(p + "ffn_conv_base", size_t(H) * 4);
        y.conv_attn = mat(p + "attn_conv_proj.weight", H); y.conv_ffn = mat(p + "ffn_conv_proj.weight", H);
        y.w_qkv = rows_of({p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"}, H, false);
        y.wo = mat(p + "attn_output.weight", qd, false);
        y.w_gu = rows_of({p + "ffn_gate.weight", p + "ffn_up.weight"}, H, false);
        y.down = mat(p + "ffn_down.weight", ffn_, false);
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
    topk_scratch_ = dev(std::max(size_t(B) * 64 * 16 * 8, tqllm_cuda::u4h_topk16_scratch_bytes(B))); pos_ = static_cast<int *>(dev(2 * sizeof(int)));
}

void Dflash2Drafter::mm(const Mat & m, const __nv_bfloat16 * x, __nv_bfloat16 * y, int n) {
    const size_t need = size_t(n) * m.cols;
    if (xh_cap_ < need) { xh_ = static_cast<__half *>(dev(need * 2)); xh_cap_ = need; }
    tqllm_cuda::bf16_to_h(x, xh_, int(need), s_);
    for (int c0 = 0; c0 < n; c0 += 8)
        m.fmt->matvec(m, xh_ + size_t(c0) * m.cols, y + size_t(c0) * m.rows, std::min(8, n - c0), s_);
}

void Dflash2Drafter::mm(const Rows & m, const __nv_bfloat16 * x, __nv_bfloat16 * y, int n) {
    if (m.parts.size() == 1) { mm(m.parts[0], x, y, n); return; }
    size_t most = 0; for (const auto & p : m.parts) most = std::max(most, size_t(p.rows));
    if (part_y_cap_ < most * n) { part_y_ = static_cast<__nv_bfloat16 *>(dev(most * n * 2)); part_y_cap_ = most * n; }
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

void Dflash2Drafter::inject(const __nv_bfloat16 * feats, int n, uint32_t pos0) {
    if (n <= 0) return;
    const int H = hidden_, kd = kvheads_ * hd_, ts = w_kv_all_.rows;
    if (inj_cap_ < n) {
        inj_g_ = static_cast<__nv_bfloat16 *>(dev(size_t(n) * H * 2)); inj_kv_ = static_cast<__nv_bfloat16 *>(dev(size_t(n) * ts * 2)); inj_cap_ = n;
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

void Dflash2Drafter::run_lattice(uint32_t anchor, uint32_t pos, const EmbedFn & embed, const HeadFn & head) {
    const int H = hidden_, B = block_, qd = heads_ * hd_, kd = kvheads_ * hd_;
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
            head_topk_(te_ + H, B - 1, vals_ + 16, idx_ + 16, topk_scratch_, s_);
        } else {
            head(te_ + H, B - 1, logits_, s_);
            tqllm_cuda::topk16_big(logits_, hv, B - 1, vals_ + 16, idx_ + 16, topk_scratch_, s_);
        }
        if (shortlist_map_) tqllm_cuda::map_ids(idx_ + 16, shortlist_map_, (B - 1) * 16, s_);
        mm(sel_hidden_, te_, gate_, B);
        tqllm_cuda::dflash_lattice(idx_, vals_, gate_, rank_, tqllm_cuda::SelTable{sel_next_}, tqllm_cuda::SelTable{sel_prev_}, 0, B, rank_, score_, s_, anchor_dev_);
    };
    if (!warmed_) {
        warmed_ = true;
        run_body();
    } else {
        const std::tuple<const void *, int, int> gkey{L_[0].kc, bucket, 0};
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
    run_lattice(anchor, pos, embed, head);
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
