#include "nanbeige_cpu.hpp"

#include "dequant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>

namespace tqllm {
namespace {
float bf16(uint16_t v) { uint32_t u = uint32_t(v) << 16; float f; std::memcpy(&f, &u, 4); return f; }

template <class F> void parallel_rows(int64_t n, F && fn) {
    const unsigned nt = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::vector<std::thread> ts;
    for (unsigned t = 0; t < nt; ++t) ts.emplace_back([&, t] { for (int64_t i = int64_t(t); i < n; i += nt) fn(i); });
    for (auto & th : ts) th.join();
}

void rms_norm(const float * x, const std::vector<float> & w, float eps, float * y, int n) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += double(x[i]) * x[i];
    const float r = 1.0f / std::sqrt(float(ss / n) + eps);
    for (int i = 0; i < n; ++i) y[i] = w[size_t(i)] * (x[i] * r);
}
}  // namespace

NanbeigeCpu::Mat NanbeigeCpu::load(const std::string & name) const {
    const auto & t = f_.tensors.at(name);
    Mat m; m.type = t.type; m.cols = int64_t(t.ne[0]); m.rows = t.ne.size() > 1 ? int64_t(t.ne[1]) : 1;
    m.data = f_.read(t);
    return m;
}

std::vector<float> NanbeigeCpu::vec(const std::string & name) const {
    const Mat m = load(name);
    std::vector<float> v(size_t(m.cols * m.rows));
    dequantize_host(m.type, m.data.data(), v.data(), int64_t(v.size()));
    return v;
}

void NanbeigeCpu::matvec(const Mat & m, const float * x, float * y) const {
    if (m.type == GGML_BF16) {
        const uint16_t * w = reinterpret_cast<const uint16_t *>(m.data.data());
        parallel_rows(m.rows, [&](int64_t r) {
            const uint16_t * row = w + r * m.cols;
            double acc = 0;
            for (int64_t c = 0; c < m.cols; ++c) acc += double(bf16(row[c])) * x[c];
            y[r] = float(acc);
        });
        return;
    }
    const size_t row_bytes = m.data.size() / size_t(m.rows);
    parallel_rows(m.rows, [&](int64_t r) {
        std::vector<float> row(size_t(m.cols));
        dequantize_host(m.type, m.data.data() + size_t(r) * row_bytes, row.data(), m.cols);
        double acc = 0;
        for (int64_t c = 0; c < m.cols; ++c) acc += double(row[size_t(c)]) * x[c];
        y[r] = float(acc);
    });
}

NanbeigeCpu::NanbeigeCpu(const GgufFile & f) : f_(f), cfg_(nanbeige_config(f)) {
    check_nanbeige_schema(f, cfg_);
    embd_ = load("token_embd.weight");
    out_ = load("output.weight");
    out_norm_ = vec("output_norm.weight");
    layers_.resize(size_t(cfg_.layers));
    for (int l = 0; l < cfg_.layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto & L = layers_[size_t(l)];
        L.q = load(p + "attn_q.weight"); L.k = load(p + "attn_k.weight"); L.v = load(p + "attn_v.weight"); L.o = load(p + "attn_output.weight");
        L.gate = load(p + "ffn_gate.weight"); L.up = load(p + "ffn_up.weight"); L.down = load(p + "ffn_down.weight");
        L.attn_norm = vec(p + "attn_norm.weight"); L.ffn_norm = vec(p + "ffn_norm.weight");
    }
    inv_freq_.resize(size_t(cfg_.head_dim / 2));
    for (int i = 0; i < cfg_.head_dim / 2; ++i) inv_freq_[size_t(i)] = std::pow(cfg_.rope_base, -float(2 * i) / float(cfg_.head_dim));
    reset();
}

void NanbeigeCpu::reset() {
    pos_ = 0;
    kc_.assign(size_t(cfg_.loops) * size_t(cfg_.layers), {});
    vc_.assign(kc_.size(), {});
}

std::vector<float> NanbeigeCpu::step(uint32_t token) {
    const int H = cfg_.hidden, HD = cfg_.head_dim, NH = cfg_.heads, NKV = cfg_.kv_heads, FF = cfg_.ff;
    const int QD = NH * HD, KD = NKV * HD, group = NH / NKV;
    const size_t nH = size_t(H), nQ = size_t(QD), nK = size_t(KD), nF = size_t(FF);
    std::vector<float> x(nH), h(nH), q(nQ), k(nK), v(nK), o(nQ), g(nF), u(nF), d(nH);
    {   // embedding row
        const size_t row_bytes = embd_.data.size() / size_t(embd_.rows);
        dequantize_host(embd_.type, embd_.data.data() + size_t(token) * row_bytes, x.data(), H);
    }
    auto rope = [&](float * p, int heads) {  // NeoX: rotate_half over the two halves
        for (int hd = 0; hd < heads; ++hd) {
            float * a = p + hd * HD;
            for (int i = 0; i < HD / 2; ++i) {
                const float ang = float(pos_) * inv_freq_[size_t(i)], c = std::cos(ang), s = std::sin(ang);
                const float lo = a[i], hi = a[i + HD / 2];
                a[i] = lo * c - hi * s;
                a[i + HD / 2] = hi * c + lo * s;
            }
        }
    };
    for (int pass = 0; pass < cfg_.loops; ++pass) {
        for (int l = 0; l < cfg_.layers; ++l) {
            const auto & L = layers_[size_t(l)];
            rms_norm(x.data(), L.attn_norm, cfg_.eps, h.data(), H);
            matvec(L.q, h.data(), q.data()); matvec(L.k, h.data(), k.data()); matvec(L.v, h.data(), v.data());
            rope(q.data(), NH); rope(k.data(), NKV);
            auto & kc = kc_[size_t(pass * cfg_.layers + l)];
            auto & vc = vc_[size_t(pass * cfg_.layers + l)];
            kc.insert(kc.end(), k.begin(), k.end()); vc.insert(vc.end(), v.begin(), v.end());
            const int n = pos_ + 1;
            const float scale = 1.0f / std::sqrt(float(HD));
            std::vector<float> sc(static_cast<size_t>(n));
            for (int hd = 0; hd < NH; ++hd) {
                const float * qh = q.data() + hd * HD;
                const int kvh = hd / group;
                float mx = -INFINITY;
                for (int t = 0; t < n; ++t) {
                    const float * kt = kc.data() + size_t(t) * KD + kvh * HD;
                    double s = 0;
                    for (int i = 0; i < HD; ++i) s += double(qh[i]) * kt[i];
                    sc[size_t(t)] = float(s) * scale; mx = std::max(mx, sc[size_t(t)]);
                }
                double den = 0;
                for (int t = 0; t < n; ++t) { sc[size_t(t)] = std::exp(sc[size_t(t)] - mx); den += sc[size_t(t)]; }
                float * oh = o.data() + hd * HD;
                for (int i = 0; i < HD; ++i) oh[i] = 0;
                for (int t = 0; t < n; ++t) {
                    const float w = float(sc[size_t(t)] / den);
                    const float * vt = vc.data() + size_t(t) * KD + kvh * HD;
                    for (int i = 0; i < HD; ++i) oh[i] += w * vt[i];
                }
            }
            matvec(L.o, o.data(), d.data());
            for (int i = 0; i < H; ++i) x[size_t(i)] += d[size_t(i)];
            rms_norm(x.data(), L.ffn_norm, cfg_.eps, h.data(), H);
            matvec(L.gate, h.data(), g.data()); matvec(L.up, h.data(), u.data());
            for (int i = 0; i < FF; ++i) g[size_t(i)] = g[size_t(i)] / (1.0f + std::exp(-g[size_t(i)])) * u[size_t(i)];
            matvec(L.down, g.data(), d.data());
            for (int i = 0; i < H; ++i) x[size_t(i)] += d[size_t(i)];
        }
        if (cfg_.norm_each_loop || pass + 1 == cfg_.loops) { rms_norm(x.data(), out_norm_, cfg_.eps, h.data(), H); x = h; }
    }
    std::vector<float> logits(size_t(cfg_.vocab));
    matvec(out_, x.data(), logits.data());
    ++pos_;
    return logits;
}

}  // namespace tqllm
