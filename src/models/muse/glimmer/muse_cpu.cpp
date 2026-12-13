#include "muse_cpu.hpp"

#include "dequant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace tqllm {
namespace {

float bf16_to_f32_host(uint16_t v) {
    uint32_t u = uint32_t(v) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

void rms_norm_scaleless(const float * x, float eps, float * y, int n) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) {
        ss += double(x[i]) * double(x[i]);
    }
    const float r = 1.0f / std::sqrt(float(ss / n) + eps);
    for (int i = 0; i < n; ++i) {
        y[i] = x[i] * r;
    }
}

void rms_norm_weighted(const float * x, const std::vector<float> & w, float offset, float eps, float * y, int n) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) {
        ss += double(x[i]) * double(x[i]);
    }
    const float r = 1.0f / std::sqrt(float(ss / n) + eps);
    for (int i = 0; i < n; ++i) {
        y[i] = (w[size_t(i)] + offset) * (x[i] * r);
    }
}

float sigmoid_f(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

}  // namespace

MuseCpu::Mat MuseCpu::load(const std::string & name) const {
    const auto & t = f_.tensors.at(name);
    Mat m;
    m.type = t.type;
    m.cols = int64_t(t.ne[0]);
    m.rows = t.ne.size() > 1 ? int64_t(t.ne[1]) : 1;
    m.data = f_.read(t);
    return m;
}

std::vector<float> MuseCpu::vec(const std::string & name) const {
    const Mat m = load(name);
    std::vector<float> v(size_t(m.cols * m.rows));
    dequantize_host(m.type, m.data.data(), v.data(), int64_t(v.size()));
    return v;
}

void MuseCpu::matvec(const Mat & m, const float * x, float * y) const {
    if (m.type == GGML_F32) {
        const float * w = reinterpret_cast<const float *>(m.data.data());
        for (int64_t r = 0; r < m.rows; ++r) {
            const float * row = w + r * m.cols;
            double acc = 0.0;
            for (int64_t c = 0; c < m.cols; ++c) {
                acc += double(row[c]) * double(x[c]);
            }
            y[r] = float(acc);
        }
        return;
    }
    if (m.type == GGML_BF16) {
        const uint16_t * w = reinterpret_cast<const uint16_t *>(m.data.data());
        for (int64_t r = 0; r < m.rows; ++r) {
            const uint16_t * row = w + r * m.cols;
            double acc = 0.0;
            for (int64_t c = 0; c < m.cols; ++c) {
                acc += double(bf16_to_f32_host(row[c])) * double(x[c]);
            }
            y[r] = float(acc);
        }
        return;
    }
    const size_t row_bytes = m.data.size() / size_t(m.rows);
    std::vector<float> row(size_t(m.cols));
    for (int64_t r = 0; r < m.rows; ++r) {
        dequantize_host(m.type, m.data.data() + size_t(r) * row_bytes, row.data(), m.cols);
        double acc = 0.0;
        for (int64_t c = 0; c < m.cols; ++c) {
            acc += double(row[size_t(c)]) * double(x[c]);
        }
        y[r] = float(acc);
    }
}

MuseCpu::MuseCpu(const GgufFile & f) : f_(f), hp_(muse_parse_hparams(f)) {
    muse_validate_gguf(f);
    if (hp_.arch_kind != MuseArchKind::Glimmer) {
        throw std::runtime_error("muse_cpu: reference forward currently supports muse-glimmer only");
    }
    fused_qkv_ = muse_uses_fused_qkv(f, hp_);
    embd_ = load("token_embd.weight");
    out_ = load("output.weight");
    out_norm_ = vec("output_norm.weight");

    layers_.resize(hp_.n_layer);
    for (uint32_t l = 0; l < hp_.n_layer; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto & L = layers_[l];
        if (fused_qkv_) {
            L.qkv = load(p + "attn_qkv.weight");
        } else {
            L.q = load(p + "attn_q.weight");
            L.k = load(p + "attn_k.weight");
            L.v = load(p + "attn_v.weight");
        }
        L.o = load(p + "attn_output.weight");
        L.attn_gate = load(p + "attn_gate.weight");
        L.ffn_gate = load(p + "ffn_gate.weight");
        L.ffn_up = load(p + "ffn_up.weight");
        L.ffn_down = load(p + "ffn_down.weight");
        L.attn_norm = vec(p + "attn_norm.weight");
        L.attn_post_norm = vec(f_.tensors.count(p + "post_attention_norm.weight") ? (p + "post_attention_norm.weight") : (p + "attn_post_norm.weight"));
        L.q_norm = vec(p + "attn_q_norm.weight");
        L.k_norm = vec(p + "attn_k_norm.weight");
        L.ffn_norm = vec(p + "ffn_norm.weight");
        L.ffn_post_norm = vec(f_.tensors.count(p + "post_ffw_norm.weight") ? (p + "post_ffw_norm.weight") : (p + "ffn_post_norm.weight"));
    }

    inv_freq_swa_.resize(hp_.n_rot / 2u);
    for (uint32_t i = 0; i < hp_.n_rot / 2u; ++i) {
        inv_freq_swa_[i] = std::pow(hp_.rope_freq_base_swa, -float(2u * i) / float(hp_.n_rot));
    }
    reset();
}

void MuseCpu::reset() {
    pos_ = 0;
    kc_.assign(hp_.n_layer, {});
    vc_.assign(hp_.n_layer, {});
}

std::vector<float> MuseCpu::step(uint32_t token) {
    if (token >= hp_.vocab_size) {
        throw std::out_of_range("muse_cpu: token id out of range");
    }

    const int H = int(hp_.n_embd);
    const int HD = int(hp_.n_embd_head_k);
    const int NH = int(hp_.n_head);
    const int NKV = int(hp_.n_head_kv);
    const int FF = int(hp_.n_ff);
    const int QD = NH * HD;
    const int KD = NKV * HD;
    const int group = NH / NKV;
    const int rot_pairs = int(hp_.n_rot / 2u);
    const float norm_offset = hp_.centered_norms_folded ? 0.0f : 1.0f;

    const size_t nH = size_t(H);
    const size_t nQ = size_t(QD);
    const size_t nK = size_t(KD);
    const size_t nF = size_t(FF);
    std::vector<float> x(nH), h(nH), q(nQ), k(nK), v(nK);
    std::vector<float> qkv_buf(fused_qkv_ ? size_t(QD + 2 * KD) : 0u);
    std::vector<float> attn_gate(nQ), attn_out(nQ), proj(nH), post(nH);
    std::vector<float> ffn_g(nF), ffn_u(nF);

    {
        const size_t row_bytes = embd_.data.size() / size_t(embd_.rows);
        dequantize_host(embd_.type, embd_.data.data() + size_t(token) * row_bytes, x.data(), H);
        // Scale-free RMSNorm on token embeddings (embed_norm).
        rms_norm_scaleless(x.data(), hp_.f_norm_rms_eps, x.data(), H);
    }

    auto apply_rope = [&](float * p, int heads) {
        for (int hd = 0; hd < heads; ++hd) {
            float * a = p + hd * HD;
            for (int i = 0; i < rot_pairs; ++i) {
                const float ang = float(pos_) * inv_freq_swa_[size_t(i)];
                const float c = std::cos(ang);
                const float s = std::sin(ang);
                if (hp_.interleaved_rope) {
                    const float x0 = a[2 * i];
                    const float x1 = a[2 * i + 1];
                    a[2 * i] = x0 * c - x1 * s;
                    a[2 * i + 1] = x0 * s + x1 * c;
                } else {
                    const float lo = a[i];
                    const float hi = a[i + rot_pairs];
                    a[i] = lo * c - hi * s;
                    a[i + rot_pairs] = hi * c + lo * s;
                }
            }
        }
    };

    const float scale = hp_.attn_scale();
    for (uint32_t l = 0; l < hp_.n_layer; ++l) {
        const auto & L = layers_[l];
        const bool is_swa = hp_.is_swa(l);

        // Pre-attention centered RMSNorm (weight + 1 folded in GGUF).
        rms_norm_weighted(x.data(), L.attn_norm, norm_offset, hp_.f_norm_rms_eps, h.data(), H);

        if (fused_qkv_) {
            matvec(L.qkv, h.data(), qkv_buf.data());
            std::copy(qkv_buf.begin(), qkv_buf.begin() + QD, q.begin());
            std::copy(qkv_buf.begin() + QD, qkv_buf.begin() + QD + KD, k.begin());
            std::copy(qkv_buf.begin() + QD + KD, qkv_buf.end(), v.begin());
        } else {
            matvec(L.q, h.data(), q.data());
            matvec(L.k, h.data(), k.data());
            matvec(L.v, h.data(), v.data());
        }
        matvec(L.attn_gate, h.data(), attn_gate.data());

        // Per-head QK-norm (attn_q_norm absorbs qk_scale_factor).
        for (int hd = 0; hd < NH; ++hd) {
            rms_norm_weighted(q.data() + hd * HD, L.q_norm, 0.0f, hp_.f_norm_rms_eps, q.data() + hd * HD, HD);
        }
        for (int hd = 0; hd < NKV; ++hd) {
            rms_norm_weighted(k.data() + hd * HD, L.k_norm, 0.0f, hp_.f_norm_rms_eps, k.data() + hd * HD, HD);
        }

        // RoPE on SWA layers, NoPE on global layers.
        if (is_swa) {
            apply_rope(q.data(), NH);
            apply_rope(k.data(), NKV);
        }

        auto & kc = kc_[l];
        auto & vc = vc_[l];
        kc.insert(kc.end(), k.begin(), k.end());
        vc.insert(vc.end(), v.begin(), v.end());

        const int n = pos_ + 1;
        const int start = (is_swa && hp_.n_swa > 0 && n > int(hp_.n_swa)) ? (n - int(hp_.n_swa)) : 0;
        const int len = n - start;
        const size_t n_scores = size_t(len);
        std::vector<float> scores(n_scores);

        for (int hd = 0; hd < NH; ++hd) {
            const float * qh = q.data() + hd * HD;
            const int kvh = hd / group;
            float mx = -INFINITY;
            for (int j = 0; j < len; ++j) {
                const int t = start + j;
                const float * kt = kc.data() + size_t(t) * size_t(KD) + size_t(kvh) * size_t(HD);
                double s = 0.0;
                for (int i = 0; i < HD; ++i) {
                    s += double(qh[i]) * double(kt[i]);
                }
                scores[size_t(j)] = float(s) * scale;
                mx = std::max(mx, scores[size_t(j)]);
            }
            double den = 0.0;
            for (int j = 0; j < len; ++j) {
                scores[size_t(j)] = std::exp(scores[size_t(j)] - mx);
                den += double(scores[size_t(j)]);
            }
            float * oh = attn_out.data() + hd * HD;
            std::fill(oh, oh + HD, 0.0f);
            for (int j = 0; j < len; ++j) {
                const int t = start + j;
                const float w = float(double(scores[size_t(j)]) / den);
                const float * vt = vc.data() + size_t(t) * size_t(KD) + size_t(kvh) * size_t(HD);
                for (int i = 0; i < HD; ++i) {
                    oh[i] += w * vt[i];
                }
            }
        }

        // Sigmoid attention output gate before o_proj.
        for (int i = 0; i < QD; ++i) {
            attn_out[size_t(i)] *= sigmoid_f(attn_gate[size_t(i)]);
        }
        matvec(L.o, attn_out.data(), proj.data());

        // Post-attention norm uses post_norm_eps (1e-8) before residual add.
        rms_norm_weighted(proj.data(), L.attn_post_norm, norm_offset, hp_.f_post_norm_eps, post.data(), H);
        for (int i = 0; i < H; ++i) {
            x[size_t(i)] += post[size_t(i)];
        }

        // Pre-FFN norm -> SwiGLU -> Post-FFN norm (post_norm_eps = 1e-8) -> residual add.
        rms_norm_weighted(x.data(), L.ffn_norm, norm_offset, hp_.f_norm_rms_eps, h.data(), H);
        matvec(L.ffn_gate, h.data(), ffn_g.data());
        matvec(L.ffn_up, h.data(), ffn_u.data());
        for (int i = 0; i < FF; ++i) {
            const float gv = ffn_g[size_t(i)];
            ffn_g[size_t(i)] = (gv * sigmoid_f(gv)) * ffn_u[size_t(i)];
        }
        matvec(L.ffn_down, ffn_g.data(), proj.data());
        rms_norm_weighted(proj.data(), L.ffn_post_norm, norm_offset, hp_.f_post_norm_eps, post.data(), H);
        for (int i = 0; i < H; ++i) {
            x[size_t(i)] += post[size_t(i)];
        }
    }

    // Final norm is NOT centered (offset = 0.0 even in HF).
    rms_norm_weighted(x.data(), out_norm_, 0.0f, hp_.f_norm_rms_eps, h.data(), H);

    std::vector<float> logits(hp_.vocab_size);
    matvec(out_, h.data(), logits.data());
    for (float & v : logits) {
        v *= hp_.f_logit_scale;
        if (hp_.f_final_logit_softcapping > 0.0f) {
            const float cap = hp_.f_final_logit_softcapping;
            v = cap * std::tanh(v / cap);
        }
    }

    ++pos_;
    return logits;
}

}  // namespace tqllm
