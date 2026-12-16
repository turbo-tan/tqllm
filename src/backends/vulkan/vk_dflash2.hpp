#pragma once
// Vulkan DFlash2 block-diffusion drafter (dflash GGUF layout): runs the 5-layer Q8_0 drafter + target LM head +
// top-16 selection in a single pre-recorded Vulkan Graph, and evaluates the greedy lattice chain on the host CPU
// directly over mmap'd selector_predecessor / selector_successor tables (saving ~135 MB of VRAM on 8 GB cards).
#include "dequant.hpp"
#include "gguf_mapped.hpp"
#include "vk_device.hpp"
#include "vk_layout.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm::vk {

class VkDflash2 {
public:
    using EmbedFn = std::function<void(const std::vector<uint32_t> & tokens, float * host_out)>;
    using HeadRecordFn = std::function<void(Graph & g, const Buffer & x_in, const Buffer & logits_out)>;

    VkDflash2(Device & dev, const std::string & path, uint32_t target_hidden, uint32_t vocab, float eps)
        : dev_(dev), map_(path), hidden_(target_hidden), vocab_(vocab), eps_(eps) {
        const auto & f = map_.file();
        const std::string A = "dflash.";
        if (uint32_t(f.num(A + "embedding_length")) != hidden_)
            throw std::runtime_error("VkDflash2: hidden size differs from target");
        if (f.tensors.count("markov_w1.weight"))
            throw std::runtime_error("VkDflash2: DSpark file not supported");
        ffn_ = uint32_t(f.num(A + "feed_forward_length"));
        heads_ = uint32_t(f.num(A + "attention.head_count"));
        kvheads_ = uint32_t(f.num(A + "attention.head_count_kv"));
        hd_ = uint32_t(f.num(A + "attention.key_length"));
        block_ = uint32_t(f.num(A + "block_size"));
        group_ = uint32_t(f.num(A + "conv_group_size"));
        window_ = uint32_t(f.num(A + "attention.sliding_window", 0));
        rank_ = uint32_t(f.num(A + "selector_rank"));
        theta_ = float(f.num(A + "rope.freq_base"));
        mask_id_ = uint32_t(f.num("tokenizer.ggml.mask_token_id"));
        if (f.has(A + "tap_mode") && f.str(A + "tap_mode") == "next_attn_mix") next_attn_mix_ = true;
        if (hd_ != 128 || uint32_t(f.num(A + "selector_top_k")) != 16 || uint32_t(f.num(A + "conv_kernel_size")) != 2 ||
            block_ != 8 || window_ == 0)
            throw std::runtime_error("VkDflash2: unsupported drafter shape (expects hd=128, topk=16, k=2, block=8)");
        for (double v : f.kv.at(A + "target_layers").arr) layers_.push_back(int(v) - 1);  // 1-based in GGUF -> 0-based
        const uint32_t nl = uint32_t(f.num(A + "block_count"));
        const uint32_t nf = uint32_t(layers_.size());
        const uint32_t qd = heads_ * hd_, kd = kvheads_ * hd_;
        ring_ = (window_ + 64 + block_ + 64 + 63) / 64 * 64;

        fc_ = load_q8({"fc.weight"}, nf * hidden_);
        enc_norm_ = load_f32("enc.output_norm.weight", hidden_);
        out_norm_ = load_f32("output_norm.weight", hidden_);
        sel_hidden_ = load_q8({"selector_hidden.weight"}, hidden_);

        // Selector tables stay in host RAM (~135 MB total, zero VRAM, zero HDD page faults during draft)
        const auto & tp = f.tensors.at("selector_predecessor.weight");
        const auto & tn = f.tensors.at("selector_successor.weight");
        if (tp.ne.size() != 2 || tn.ne.size() != 2 || tp.ne[0] != rank_ || tn.ne[0] != rank_)
            throw std::runtime_error("VkDflash2: selector table rank mismatch");
        sel_prev_type_ = tp.type;
        sel_next_type_ = tn.type;
        sel_prev_rb_ = gguf_row_bytes(tp.type, rank_);
        sel_next_rb_ = gguf_row_bytes(tn.type, rank_);
        {
            const auto bp = map_.tensor("selector_predecessor.weight");
            sel_prev_buf_.assign(bp.data, bp.data + bp.size);
            map_.release_tensor("selector_predecessor.weight");
            const auto bn = map_.tensor("selector_successor.weight");
            sel_next_buf_.assign(bn.data, bn.data + bn.size);
            map_.release_tensor("selector_successor.weight");
            sel_prev_data_ = sel_prev_buf_.data();
            sel_next_data_ = sel_next_buf_.data();
        }

        std::vector<std::string> kv_names;
        L_.reserve(nl);
        for (uint32_t l = 0; l < nl; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            Layer y;
            y.attn_norm = load_f32(p + "attn_norm.weight", hidden_);
            y.q_norm = load_f32(p + "attn_q_norm.weight", hd_);
            y.k_norm = load_f32(p + "attn_k_norm.weight", hd_);
            y.ffn_norm = load_f32(p + "ffn_norm.weight", hidden_);
            y.attn_conv_base = load_f32(p + "attn_conv_base", size_t(hidden_) * 4);
            y.ffn_conv_base = load_f32(p + "ffn_conv_base", size_t(hidden_) * 4);
            y.conv_attn = load_q8({p + "attn_conv_proj.weight"}, hidden_);
            y.conv_ffn = load_q8({p + "ffn_conv_proj.weight"}, hidden_);
            y.w_qkv = load_q8({p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"}, hidden_);
            y.wo = load_q8({p + "attn_output.weight"}, qd);
            y.w_gu = load_q8({p + "ffn_gate.weight", p + "ffn_up.weight"}, hidden_);
            y.down = load_q8({p + "ffn_down.weight"}, ffn_);
            const size_t kv_bytes = size_t(ring_) * kd * 2;  // packed FP16
            y.kc = alloc_dev(kv_bytes);
            y.vc = alloc_dev(kv_bytes);
            L_.push_back(std::move(y));
            kv_names.push_back(p + "attn_k.weight");
            kv_names.push_back(p + "attn_v.weight");
        }
        w_kv_all_ = load_q8(kv_names, hidden_);
        conv_rows_ = L_[0].conv_attn.rows;

        // Scratch buffers for B = 8 FP32
        const size_t bh = size_t(block_) * hidden_ * 4;
        x_ = alloc_dev(bh);
        r_ = alloc_dev(bh);
        a_ = alloc_dev(bh);
        b_ = alloc_dev(bh);
        te_ = alloc_dev(bh);
        t_ = alloc_dev(size_t(block_) * std::max(L_[0].w_qkv.rows, L_[0].w_gu.rows) * 4);
        o_ = alloc_dev(size_t(block_) * qd * 4);
        q_ = alloc_dev(size_t(block_) * qd * 4);
        act_ = alloc_dev(size_t(block_) * ffn_ * 4);
        dyn_ = alloc_dev(size_t(block_) * conv_rows_ * 4);
        dynf_ = alloc_dev(size_t(block_) * conv_rows_ * 4);
        inj_g_ = alloc_dev(bh);
        inj_kv_ = alloc_dev(size_t(block_) * w_kv_all_.rows * 4);
        pv_ = alloc_dev(size_t(block_ - 1) * kTopkChunks * 16 * 4);
        pi_ = alloc_dev(size_t(block_ - 1) * kTopkChunks * 16 * 4);

        x_host_ = dev_.host_buffer(bh);
        step_in_ = dev_.host_buffer(16);
        vals_host_ = dev_.host_buffer(size_t(block_ - 1) * 16 * 4);
        idx_host_ = dev_.host_buffer(size_t(block_ - 1) * 16 * 4);
        gate_host_ = dev_.host_buffer(size_t(block_) * rank_ * 4);
    }

    const std::vector<int> & target_layers() const { return layers_; }
    bool next_attn_mix() const { return next_attn_mix_; }
    uint32_t block() const { return block_; }
    uint32_t features() const { return uint32_t(layers_.size()) * hidden_; }
    size_t vram_bytes() const { return vram_bytes_; }
    void set_tau(float t) { tau_ = t; }

    // Inject n (1..8) committed target feature rows from feat_buf at byte_offset into pos0..pos0+n-1
    void inject(const Buffer & feat_buf, uint32_t n, uint32_t pos0, size_t byte_offset = 0) {
        if (n == 0 || n > block_) return;
        const uint32_t in[4] = {0u, pos0, n, 0u};
        std::memcpy(step_in_.mapped, in, sizeof(in));
        const InjKey key{feat_buf.buffer, byte_offset, n};
        auto it = inj_graphs_.find(key);
        if (it == inj_graphs_.end())
            it = inj_graphs_.emplace(key, record_inject(feat_buf, byte_offset, n)).first;
        it->second->run();
    }

    // Draft up to `want` (<= 7) tokens after `anchor` at `pos0`
    std::vector<uint32_t> draft(uint32_t anchor, uint32_t pos0, int want, const EmbedFn & embed,
                                const HeadRecordFn & head_record, const Buffer & logits_buf) {
        want = std::min(want, int(block_ - 1));
        if (want <= 0) return {};
        std::vector<uint32_t> blk(block_, mask_id_);
        blk[0] = anchor;
        embed(blk, static_cast<float *>(x_host_.mapped));
        const uint32_t in[4] = {anchor, pos0, block_, 0u};
        std::memcpy(step_in_.mapped, in, sizeof(in));
        if (!draft_graph_ || logits_buf_key_ != logits_buf.buffer) {
            draft_graph_ = record_draft(head_record, logits_buf);
            logits_buf_key_ = logits_buf.buffer;
        }
        draft_graph_->run();

        // Host greedy chain over top-16 candidates (112 dots of length 256 -> ~0.03 ms)
        const float * vals = static_cast<const float *>(vals_host_.mapped);      // [7][16]
        const uint32_t * idxs = static_cast<const uint32_t *>(idx_host_.mapped); // [7][16]
        const float * gate = static_cast<const float *>(gate_host_.mapped);      // [8][rank]
        std::vector<float> p_row(rank_), n_row(rank_), cond(rank_);
        std::vector<uint32_t> out(static_cast<size_t>(want));
        uint32_t prev_tok = anchor;
        for (int i = 1; i <= want; ++i) {
            dequantize_host(sel_prev_type_, sel_prev_data_ + size_t(prev_tok) * sel_prev_rb_, p_row.data(), int64_t(rank_));
            const float * gi = gate + size_t(i) * rank_;
            for (uint32_t r = 0; r < rank_; ++r) cond[r] = p_row[r] * gi[r];
            const uint32_t * ci = idxs + size_t(i - 1) * 16;
            const float * vi = vals + size_t(i - 1) * 16;
            int best_k = 0;
            float best_s = -3.4e38f;
            for (int k = 0; k < 16; ++k) {
                const uint32_t tok = ci[k];
                dequantize_host(sel_next_type_, sel_next_data_ + size_t(tok) * sel_next_rb_, n_row.data(), int64_t(rank_));
                float dot = 0.f;
                for (uint32_t r = 0; r < rank_; ++r) dot += n_row[r] * cond[r];
                const float sc = dot + vi[k];
                if (sc > best_s) { best_s = sc; best_k = k; }
            }
            out[size_t(i - 1)] = ci[best_k];
            prev_tok = ci[best_k];
        }
        if (tau_ > 0.f) {
            for (int j = 1; j < want; ++j) {
                const float * v = vals + size_t(j) * 16;
                const uint32_t * c = idxs + size_t(j) * 16;
                float mx = v[0], sum = 0.f, mine = 0.f;
                for (int q = 1; q < 16; ++q) mx = std::max(mx, v[q]);
                for (int q = 0; q < 16; ++q) {
                    const float e = std::exp(v[q] - mx);
                    sum += e;
                    if (c[q] == out[size_t(j)]) mine = e;
                }
                if (mine < tau_ * sum) { out.resize(size_t(j)); break; }
            }
        }
        return out;
    }

private:
    static constexpr uint32_t kTopkChunks = 64;
    struct Q8Mat { Buffer buf; uint32_t rows = 0, cols = 0, d_word = 0; };
    struct Layer {
        Buffer attn_norm, q_norm, k_norm, ffn_norm, attn_conv_base, ffn_conv_base;
        Q8Mat conv_attn, conv_ffn, w_qkv, wo, w_gu, down;
        Buffer kc, vc;
    };

    static size_t gguf_row_bytes(uint32_t type, uint32_t cols) {
        if (type == GGML_Q8_0) return size_t(cols / 32) * 34;
        if (type == GGML_Q4_K) return size_t(cols / 256) * 144;
        if (type == GGML_Q5_K) return size_t(cols / 256) * 176;
        if (type == GGML_Q6_K) return size_t(cols / 256) * 210;
        if (type == GGML_BF16 || type == GGML_F16) return size_t(cols) * 2;
        if (type == GGML_F32) return size_t(cols) * 4;
        throw std::invalid_argument("VkDflash2: unsupported selector row type " + std::to_string(type));
    }
    Buffer alloc_dev(size_t bytes) {
        vram_bytes_ += bytes;
        return dev_.device_buffer(bytes);
    }
    Buffer load_f32(const std::string & name, size_t count) {
        const auto & t = map_.file().tensors.at(name);
        const auto raw = map_.tensor(name);
        std::vector<float> v(count);
        dequantize_host(t.type, raw.data, v.data(), int64_t(count));
        Buffer b = alloc_dev(count * 4);
        dev_.upload(b, 0, v.data(), count * 4);
        map_.release_tensor(name);
        return b;
    }
    Q8Mat load_q8(const std::vector<std::string> & names, uint32_t cols) {
        std::vector<unsigned char> raw;
        uint32_t rows = 0;
        for (const auto & n : names) {
            const auto & t = map_.file().tensors.at(n);
            if (t.type != GGML_Q8_0)
                throw std::runtime_error("VkDflash2: expected Q8_0 for " + n + ", got " + std::to_string(t.type));
            if (t.ne.size() != 2 || uint32_t(t.ne[0]) != cols)
                throw std::runtime_error("VkDflash2: shape mismatch for " + n);
            const auto bytes = map_.tensor(n);
            raw.insert(raw.end(), reinterpret_cast<const unsigned char *>(bytes.data),
                       reinterpret_cast<const unsigned char *>(bytes.data) + bytes.size);
            rows += uint32_t(t.ne[1]);
            map_.release_tensor(n);
        }
        const size_t blocks = size_t(rows) * cols / 32;
        const auto split = q8_split(raw.data(), blocks);
        Q8Mat m;
        m.rows = rows;
        m.cols = cols;
        m.d_word = q8_d_word(blocks);
        m.buf = alloc_dev(split.size());
        dev_.upload(m.buf, 0, split.data(), split.size());
        return m;
    }
    void mm8(Graph & g, const Q8Mat & m, const Arg & in, const Arg & out) {
        const uint32_t groups = (m.rows + 31u) / 32u;
        const uint32_t gx = groups <= 65535u ? groups : 32768u;
        const uint32_t gy = (groups + gx - 1u) / gx;
        const uint32_t push[4] = {m.cols, m.rows, m.d_word, 0u};
        g.dispatch(dev_.pipeline("b8_q8"), {m.buf, in, out, m.buf}, push, sizeof(push), gx, gy);
    }
    void rms(Graph & g, const Arg & in, const Arg & out, const Buffer & w, uint32_t len, uint32_t segs,
             uint32_t in_stride, uint32_t out_stride, uint32_t n, uint32_t tok_in, uint32_t tok_out) {
        struct { uint32_t n, in_stride, out_stride, mode; float eps, scale; uint32_t tok_in, tok_out; } push{
            len, in_stride, out_stride, 1u, eps_, 1.f, tok_in, tok_out};
        g.dispatch(dev_.pipeline("norm"), {in, out, w}, &push, sizeof(push), segs, n);
    }
    void rope(Graph & g, const Arg & x, uint32_t heads, uint32_t stride, uint32_t n, uint32_t tok_stride) {
        struct { uint32_t heads, stride, rot; float log2_theta; uint32_t n, token_stride; } push{
            heads, stride, hd_, std::log2(theta_), n, tok_stride};
        g.dispatch(dev_.pipeline("rope_batch"), {x, step_in_}, &push, sizeof(push), (heads * hd_ / 2 + 63) / 64, n);
    }
    void conv(Graph & g, const Buffer & h, const Buffer & dyn, const Buffer & base, uint32_t side, const Buffer & y) {
        const uint32_t push[4] = {hidden_, conv_rows_, group_, side};
        g.dispatch(dev_.pipeline("df_conv"), {h, dyn, base, y}, push, sizeof(push), (hidden_ + 255) / 256, block_);
    }

    std::unique_ptr<Graph> record_inject(const Buffer & feat_buf, size_t byte_offset, uint32_t n) {
        auto g = std::make_unique<Graph>(dev_);
        const uint32_t kd = kvheads_ * hd_, ts = w_kv_all_.rows;
        mm8(*g, fc_, Arg(feat_buf, byte_offset, 0), inj_g_);
        g->barrier();
        rms(*g, inj_g_, inj_g_, enc_norm_, hidden_, 1, 0, 0, n, hidden_, hidden_);
        g->barrier();
        mm8(*g, w_kv_all_, inj_g_, inj_kv_);
        g->barrier();
        for (size_t l = 0; l < L_.size(); ++l) {
            if (l) g->parallel();
            const size_t koff = l * 2 * kd;
            rms(*g, Arg(inj_kv_, koff * 4, 0), Arg(inj_kv_, koff * 4, 0), L_[l].k_norm, hd_, kvheads_, hd_, hd_, n, ts, ts);
        }
        g->barrier();
        for (size_t l = 0; l < L_.size(); ++l) {
            if (l) g->parallel();
            const size_t koff = l * 2 * kd;
            rope(*g, Arg(inj_kv_, koff * 4, 0), kvheads_, hd_, n, ts);
        }
        g->barrier();
        for (size_t l = 0; l < L_.size(); ++l) {
            if (l) g->parallel();
            const uint32_t koff = uint32_t(l * 2 * kd);
            const uint32_t push[6] = {ts, koff, koff + kd, kd, ring_, n};
            g->dispatch(dev_.pipeline("df_kv_write"), {inj_kv_, L_[l].kc, L_[l].vc, step_in_}, push, sizeof(push),
                        (kd / 2 + 63) / 64, n);
        }
        g->finish();
        return g;
    }

    std::unique_ptr<Graph> record_draft(const HeadRecordFn & head_record, const Buffer & logits_buf) {
        auto g = std::make_unique<Graph>(dev_);
        const uint32_t H = hidden_, B = block_, qd = heads_ * hd_, kd = kvheads_ * hd_;
        const uint32_t qkv_rows = L_[0].w_qkv.rows;
        g->copy(x_host_, 0, x_, 0, size_t(B) * H * 4);
        g->barrier();
        for (const auto & y : L_) {
            g->copy(x_, 0, r_, 0, size_t(B) * H * 4);
            g->parallel();
            rms(*g, x_, a_, y.attn_norm, H, 1, 0, 0, B, H, H);
            g->barrier();
            mm8(*g, y.conv_attn, a_, dyn_);
            g->barrier();
            conv(*g, a_, dyn_, y.attn_conv_base, 0, b_);
            g->barrier();
            mm8(*g, y.w_qkv, b_, t_);
            g->barrier();
            rms(*g, t_, q_, y.q_norm, hd_, heads_, hd_, hd_, B, qkv_rows, qd);
            g->parallel();
            rms(*g, Arg(t_, size_t(qd) * 4, 0), Arg(t_, size_t(qd) * 4, 0), y.k_norm, hd_, kvheads_, hd_, hd_, B, qkv_rows, qkv_rows);
            g->barrier();
            rope(*g, q_, heads_, hd_, B, qd);
            g->parallel();
            rope(*g, Arg(t_, size_t(qd) * 4, 0), kvheads_, hd_, B, qkv_rows);
            g->barrier();
            {
                const uint32_t kw[6] = {qkv_rows, qd, qd + kd, kd, ring_, B};
                g->dispatch(dev_.pipeline("df_kv_write"), {t_, y.kc, y.vc, step_in_}, kw, sizeof(kw), (kd / 2 + 63) / 64, B);
            }
            g->barrier();
            {
                struct { uint32_t heads, kv_heads, hd, window, ring, nq; float scale; } ap{
                    heads_, kvheads_, hd_, window_, ring_, B, 1.f / std::sqrt(float(hd_))};
                g->dispatch(dev_.pipeline("df_attn"), {q_, y.kc, y.vc, o_, step_in_}, &ap, sizeof(ap), heads_, B);
            }
            g->barrier();
            mm8(*g, y.wo, o_, a_);
            g->barrier();
            conv(*g, a_, dyn_, y.attn_conv_base, 1, b_);
            g->barrier();
            {
                const uint32_t n = B * H;
                g->dispatch(dev_.pipeline("df_add"), {b_, r_}, &n, 4, (n + 255) / 256);
            }
            g->barrier();
            rms(*g, b_, a_, y.ffn_norm, H, 1, 0, 0, B, H, H);
            g->barrier();
            mm8(*g, y.conv_ffn, a_, dynf_);
            g->barrier();
            conv(*g, a_, dynf_, y.ffn_conv_base, 0, x_);
            g->barrier();
            mm8(*g, y.w_gu, x_, t_);
            g->barrier();
            {
                const uint32_t sp[2] = {ffn_, B};
                g->dispatch(dev_.pipeline("df_swiglu"), {t_, act_}, sp, sizeof(sp), (ffn_ + 255) / 256, B);
            }
            g->barrier();
            mm8(*g, y.down, act_, a_);
            g->barrier();
            conv(*g, a_, dynf_, y.ffn_conv_base, 1, x_);
            g->barrier();
            {
                const uint32_t n = B * H;
                g->dispatch(dev_.pipeline("df_add"), {x_, b_}, &n, 4, (n + 255) / 256);
            }
            g->barrier();
        }
        rms(*g, x_, te_, out_norm_, H, 1, 0, 0, B, H, H);
        g->barrier();
        // Run target LM head on te_ -> logits_buf [8][vocab] AND sel_hidden on te_ -> gate_host_ [8][rank]
        head_record(*g, te_, logits_buf);
        g->parallel();
        mm8(*g, sel_hidden_, te_, gate_host_);
        g->barrier();
        // Top-16 over positions 1..7 (offset = vocab * 4 bytes)
        const uint32_t tp0[3] = {vocab_, kTopkChunks, 0u};
        g->dispatch(dev_.pipeline("df_topk16"), {Arg(logits_buf, size_t(vocab_) * 4, 0), idx_host_, pv_, pi_}, tp0, sizeof(tp0),
                    kTopkChunks, B - 1);
        g->barrier();
        const uint32_t tp1[3] = {vocab_, kTopkChunks, 1u};
        g->dispatch(dev_.pipeline("df_topk16"), {pv_, pi_, vals_host_, idx_host_}, tp1, sizeof(tp1), 1, B - 1);
        g->finish();
        return g;
    }

    Device & dev_;
    MappedGguf map_;
    uint32_t hidden_ = 0, vocab_ = 0, ffn_ = 0, heads_ = 0, kvheads_ = 0, hd_ = 0, block_ = 0, group_ = 0;
    uint32_t window_ = 0, rank_ = 0, ring_ = 0, conv_rows_ = 0, mask_id_ = 0;
    float eps_ = 1e-6f, theta_ = 1e7f, tau_ = 0.f;
    bool next_attn_mix_ = false;
    size_t vram_bytes_ = 0;
    std::vector<int> layers_;
    Q8Mat fc_, sel_hidden_, w_kv_all_;
    Buffer enc_norm_, out_norm_;
    std::vector<Layer> L_;
    // Host-RAM selector tables (loaded once, zero VRAM and zero HDD page faults)
    uint32_t sel_prev_type_ = 0, sel_next_type_ = 0;
    size_t sel_prev_rb_ = 0, sel_next_rb_ = 0;
    std::vector<char> sel_prev_buf_, sel_next_buf_;
    const char * sel_prev_data_ = nullptr, * sel_next_data_ = nullptr;
    // Scratch
    Buffer x_, r_, a_, b_, te_, t_, o_, q_, act_, dyn_, dynf_, inj_g_, inj_kv_, pv_, pi_;
    Buffer x_host_, step_in_, vals_host_, idx_host_, gate_host_;
    struct InjKey {
        VkBuffer buf;
        size_t off;
        uint32_t n;
        bool operator<(const InjKey & o) const {
            if (buf != o.buf) return buf < o.buf;
            if (off != o.off) return off < o.off;
            return n < o.n;
        }
    };
    VkBuffer logits_buf_key_ = VK_NULL_HANDLE;
    std::map<InjKey, std::unique_ptr<Graph>> inj_graphs_;
    std::unique_ptr<Graph> draft_graph_;
};

}  // namespace tqllm::vk
