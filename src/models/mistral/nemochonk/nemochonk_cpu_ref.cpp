#include "nemochonk_cpu_ref.hpp"

#include "dequant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace tqllm {
namespace {

constexpr float kGdpL2Eps = 1e-6f;

inline float fn_sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float fn_silu(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float fn_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

inline float fn_clamped_relu_sqr(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    const float c = (clamp_scale > 0.0f) ? (clamp_scale * std::tanh(x / clamp_scale)) : x;
    return c * c;
}

void rms_norm_rows(float * x, const float * w, size_t rows, size_t dim, float eps) {
    for (size_t r = 0; r < rows; ++r) {
        float * xr = x + r * dim;
        double ss = 0.0;
        for (size_t i = 0; i < dim; ++i) ss += double(xr[i]) * double(xr[i]);
        const float inv = float(1.0 / std::sqrt(ss / double(dim) + double(eps)));
        for (size_t i = 0; i < dim; ++i) xr[i] = xr[i] * inv * w[i];
    }
}

void layer_norm_rows(const float * x, const float * w, const float * b, size_t rows, size_t dim, float eps, float * out) {
    for (size_t r = 0; r < rows; ++r) {
        const float * xr = x + r * dim;
        float * yr = out + r * dim;
        double mean = 0.0;
        for (size_t i = 0; i < dim; ++i) mean += double(xr[i]);
        mean /= double(dim);
        double var = 0.0;
        for (size_t i = 0; i < dim; ++i) {
            const double d = double(xr[i]) - mean;
            var += d * d;
        }
        const float inv = float(1.0 / std::sqrt(var / double(dim) + double(eps)));
        for (size_t i = 0; i < dim; ++i) {
            yr[i] = float(double(xr[i]) - mean) * inv * w[i] + b[i];
        }
    }
}

// Y[T, out] = X[T, in] @ W[out, in]^T
void matmul_nt(const float * x, const float * w, size_t T, size_t out_dim, size_t in_dim, float * y) {
    if (T == 1) {
        const int64_t O = int64_t(out_dim);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (out_dim * in_dim >= 65536)
#endif
        for (int64_t o = 0; o < O; ++o) {
            const float * wo = w + size_t(o) * in_dim;
            double acc = 0.0;
            for (size_t k = 0; k < in_dim; ++k) acc += double(x[k]) * double(wo[k]);
            y[size_t(o)] = float(acc);
        }
        return;
    }
    const int64_t Ts = int64_t(T);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (T * out_dim * in_dim >= 65536)
#endif
    for (int64_t ti = 0; ti < Ts; ++ti) {
        const size_t t = size_t(ti);
        const float * xt = x + t * in_dim;
        float * yt = y + t * out_dim;
        for (size_t o = 0; o < out_dim; ++o) {
            const float * wo = w + o * in_dim;
            double acc = 0.0;
            for (size_t k = 0; k < in_dim; ++k) acc += double(xt[k]) * double(wo[k]);
            yt[o] = float(acc);
        }
    }
}

void read_rows_from_file(const GgufFile & g, const GgufTensor & t, size_t row0, size_t n_rows,
                         size_t cols, float * dst) {
    const size_t vocab = size_t(t.ne[1]);
    if (row0 + n_rows > vocab) throw std::out_of_range("nemochonk_cpu_ref: row read out of bounds");
    if (t.bytes % vocab != 0) throw std::runtime_error("nemochonk_cpu_ref: non-uniform row stride");
    const size_t row_bytes = size_t(t.bytes / vocab);
    const std::string & path = t.file.empty() ? g.path : t.file;
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("nemochonk_cpu_ref: cannot open " + path);
    std::vector<char> raw(n_rows * row_bytes);
    in.seekg(std::streamoff(t.offset + uint64_t(row0) * uint64_t(row_bytes)));
    in.read(raw.data(), std::streamsize(raw.size()));
    if (!in) throw std::runtime_error("nemochonk_cpu_ref: short read on " + path);
    dequantize_host(t.type, raw.data(), dst, int64_t(n_rows * cols));
}

}  // namespace

NemoChonkCpuRef::NemoChonkCpuRef(const GgufFile & g, NemoChonkConfig cfg)
    : g_(g), cfg_(std::move(cfg)) {
    nemochonk_validate_schema(g_, cfg_);
    reset();
}

NemoChonkCpuRef::NemoChonkCpuRef(const GgufFile & g)
    : NemoChonkCpuRef(g, nemochonk_parse_config(g)) {}

void NemoChonkCpuRef::reset() {
    pos_ = 0;
    inc_gdp_.assign(size_t(cfg_.n_layer), GdpState{});
    inc_attn_.assign(size_t(cfg_.n_layer), AttnState{});
    const size_t ch = size_t(cfg_.gdp_conv_channels());
    const size_t hist = size_t(cfg_.gdp_conv_k - 1);
    const size_t s_elems = size_t(cfg_.gdp_n_head) * size_t(cfg_.gdp_dk) * size_t(cfg_.gdp_dv);
    for (int i = 0; i < cfg_.n_layer; ++i) {
        if (cfg_.layers[size_t(i)].is_gdp) {
            inc_gdp_[size_t(i)].conv.assign(ch * hist, 0.0f);
            inc_gdp_[size_t(i)].s.assign(s_elems, 0.0f);
        }
    }
}

std::vector<float> NemoChonkCpuRef::read_matrix_f32(int blk, NemoChonkRole role, bool reorder_hh, int hh_block) const {
    const std::string name = nemochonk_tensor_name(cfg_, blk, role);
    auto w = nemochonk_read_f32_tensor(g_, name);
    if (reorder_hh && cfg_.dialect == NemoChonkDialect::Maya) {
        const auto & t = g_.tensors.at(name);
        const size_t cols = size_t(t.ne[0]);
        const int H = cfg_.gdp_n_head;
        const int R = cfg_.gdp_r;
        const size_t grp_elems = size_t(hh_block) * cols;
        if (w.size() != size_t(H) * size_t(R) * grp_elems)
            throw std::runtime_error("nemochonk_cpu_ref: householder reorder size mismatch on " + name);
        std::vector<float> out(w.size());
        for (int r = 0; r < R; ++r) {
            for (int h = 0; h < H; ++h) {
                std::memcpy(out.data() + size_t(r * H + h) * grp_elems,
                            w.data() + size_t(h * R + r) * grp_elems,
                            grp_elems * sizeof(float));
            }
        }
        return out;
    }
    return w;
}

std::vector<float> NemoChonkCpuRef::read_expert_f32(int blk, NemoChonkRole role, int expert) const {
    const std::string name = nemochonk_tensor_name(cfg_, blk, role);
    const auto & t = g_.tensors.at(name);
    const GgufTensor sl = gguf_expert_slice(t, uint64_t(expert), name);
    const auto raw = g_.read(sl);
    const size_t ne = size_t(sl.ne[0]) * size_t(sl.ne[1]);
    std::vector<float> out(ne);
    dequantize_host(sl.type, raw.data(), out.data(), int64_t(ne));
    return out;
}

std::vector<float> NemoChonkCpuRef::load_embed_rows(const std::vector<int32_t> & tokens) const {
    const std::string name = nemochonk_tensor_name(cfg_, -1, NemoChonkRole::TokenEmbd);
    const auto & t = g_.tensors.at(name);
    const size_t H = size_t(cfg_.hidden);
    const size_t T = tokens.size();
    std::vector<float> out(T * H);
    for (int32_t tok : tokens) {
        if (tok < 0 || tok >= cfg_.vocab)
            throw std::out_of_range("nemochonk_cpu_ref: token id out of vocab range");
    }
    if (t.gather) {
        std::vector<uint64_t> ids(T);
        for (size_t i = 0; i < T; ++i) ids[i] = uint64_t(tokens[i]);
        t.gather(ids, out.data());
        return out;
    }
    if (!t.built()) {
        for (size_t i = 0; i < T; ++i) {
            read_rows_from_file(g_, t, size_t(tokens[i]), 1, H, out.data() + i * H);
        }
        return out;
    }
    const auto full = nemochonk_read_f32_tensor(g_, name);
    for (size_t i = 0; i < T; ++i) {
        std::memcpy(out.data() + i * H, full.data() + size_t(tokens[i]) * H, H * sizeof(float));
    }
    return out;
}

std::vector<float> NemoChonkCpuRef::apply_output_head(const float * x_norm, size_t T) const {
    const std::string name = nemochonk_tensor_name(cfg_, -1, NemoChonkRole::Output);
    const auto & t = g_.tensors.at(name);
    const size_t H = size_t(cfg_.hidden);
    const size_t V = size_t(cfg_.vocab);
    std::vector<float> logits(T * V);
    if (!t.built()) {
        constexpr size_t kChunk = 4096;
        std::vector<float> chunk_w(std::min(V, kChunk) * H);
        std::vector<float> chunk_y(T * std::min(V, kChunk));
        for (size_t v0 = 0; v0 < V; v0 += kChunk) {
            const size_t n = std::min(kChunk, V - v0);
            read_rows_from_file(g_, t, v0, n, H, chunk_w.data());
            matmul_nt(x_norm, chunk_w.data(), T, n, H, chunk_y.data());
            for (size_t ti = 0; ti < T; ++ti) {
                std::memcpy(logits.data() + ti * V + v0, chunk_y.data() + ti * n, n * sizeof(float));
            }
        }
        return logits;
    }
    const auto w = nemochonk_read_f32_tensor(g_, name);
    matmul_nt(x_norm, w.data(), T, V, H, logits.data());
    return logits;
}

void NemoChonkCpuRef::hc_read_rmsnorm(const float * streams, size_t T, const std::vector<float> & w_read,
                                      const std::vector<float> & norm_w, float * out) const {
    const size_t S = size_t(cfg_.hc_mult);
    const size_t H = size_t(cfg_.hidden);
    for (size_t t = 0; t < T; ++t) {
        const float * st = streams + t * S * H;
        float * yt = out + t * H;
        for (size_t d = 0; d < H; ++d) {
            float acc = 0.0f;
            for (size_t s = 0; s < S; ++s) acc += w_read[s] * st[s * H + d];
            yt[d] = acc;
        }
    }
    rms_norm_rows(out, norm_w.data(), T, H, cfg_.rms_eps);
}

void NemoChonkCpuRef::hc_write_inplace(float * streams, size_t T, const float * update,
                                       const std::vector<float> & mix, const std::vector<float> & w_write) const {
    const size_t S = size_t(cfg_.hc_mult);
    const size_t H = size_t(cfg_.hidden);
    std::vector<float> tmp(S);
    for (size_t t = 0; t < T; ++t) {
        float * st = streams + t * S * H;
        const float * ut = update + t * H;
        for (size_t d = 0; d < H; ++d) {
            for (size_t s = 0; s < S; ++s) {
                float acc = w_write[s] * ut[d];
                for (size_t k = 0; k < S; ++k) {
                    acc += mix[s * S + k] * st[k * H + d];
                }
                tmp[s] = acc;
            }
            for (size_t s = 0; s < S; ++s) st[s * H + d] = tmp[s];
        }
    }
}

void NemoChonkCpuRef::run_gdp(int blk, const float * x, size_t T, GdpState & st, float * out) const {
    const size_t D = size_t(cfg_.hidden);
    const size_t H = size_t(cfg_.gdp_n_head);
    const size_t dk = size_t(cfg_.gdp_dk);
    const size_t dv = size_t(cfg_.gdp_dv);
    const size_t R = size_t(cfg_.gdp_r);
    const size_t ck = size_t(cfg_.gdp_conv_k);
    const size_t hist = ck - 1;
    const size_t inner = size_t(cfg_.gdp_inner);
    const size_t q_dim = H * dk;
    const size_t k_dim = R * H * dk;
    const size_t v_dim = R * H * dv;
    const size_t ch = q_dim + k_dim + v_dim;

    const auto wq = read_matrix_f32(blk, NemoChonkRole::AttnQ);
    const auto wk = read_matrix_f32(blk, NemoChonkRole::AttnK, true, cfg_.gdp_dk);
    const auto wv = read_matrix_f32(blk, NemoChonkRole::AttnV, true, cfg_.gdp_dv);
    const auto wg = read_matrix_f32(blk, NemoChonkRole::AttnGate);
    const auto w_alpha = read_matrix_f32(blk, NemoChonkRole::SsmAlpha);
    const auto w_beta = read_matrix_f32(blk, NemoChonkRole::SsmBeta, true, 1);
    const auto ssm_a = nemochonk_load_ssm_a(g_, cfg_, blk);
    const auto dt_bias = nemochonk_read_f32_tensor(g_, nemochonk_tensor_name(cfg_, blk, NemoChonkRole::SsmDtBias));
    const auto conv_w = nemochonk_load_conv1d(g_, cfg_, blk);
    const auto ssm_norm = nemochonk_read_f32_tensor(g_, nemochonk_tensor_name(cfg_, blk, NemoChonkRole::SsmNorm));
    const auto wo = read_matrix_f32(blk, NemoChonkRole::AttnOut);

    std::vector<float> q_raw(T * q_dim), k_raw(T * k_dim), v_raw(T * v_dim);
    std::vector<float> gate_raw(T * inner), alpha_raw(T * H), beta_raw(T * R * H);
    matmul_nt(x, wq.data(), T, q_dim, D, q_raw.data());
    matmul_nt(x, wk.data(), T, k_dim, D, k_raw.data());
    matmul_nt(x, wv.data(), T, v_dim, D, v_raw.data());
    matmul_nt(x, wg.data(), T, inner, D, gate_raw.data());
    matmul_nt(x, w_alpha.data(), T, H, D, alpha_raw.data());
    matmul_nt(x, w_beta.data(), T, R * H, D, beta_raw.data());

    std::vector<float> qkv_t(ch), conv_act(ch), gdp_out(T * inner);
    std::vector<float> q_norm(dk), k_norm(dk), mem(dv);
    const float q_scale = 1.0f / std::sqrt(float(dk));

    for (size_t t = 0; t < T; ++t) {
        // Pack [q, k, v] for token t
        std::memcpy(qkv_t.data(), q_raw.data() + t * q_dim, q_dim * sizeof(float));
        std::memcpy(qkv_t.data() + q_dim, k_raw.data() + t * k_dim, k_dim * sizeof(float));
        std::memcpy(qkv_t.data() + q_dim + k_dim, v_raw.data() + t * v_dim, v_dim * sizeof(float));

        // Depthwise causal conv1d + SiLU
        for (size_t c = 0; c < ch; ++c) {
            float * hc = st.conv.data() + c * hist;
            const float * wc = conv_w.data() + c * ck;
            float acc = qkv_t[c] * wc[hist];
            for (size_t j = 0; j < hist; ++j) acc += hc[j] * wc[j];
            for (size_t j = 0; j + 1 < hist; ++j) hc[j] = hc[j + 1];
            if (hist > 0) hc[hist - 1] = qkv_t[c];
            conv_act[c] = fn_silu(acc);
        }

        const float * q_act = conv_act.data();
        const float * k_act = conv_act.data() + q_dim;
        const float * v_act = conv_act.data() + q_dim + k_dim;
        float * ot = gdp_out.data() + t * inner;

        for (size_t h = 0; h < H; ++h) {
            float * sh = st.s.data() + h * dk * dv;

            // Decay applied only before Householder step r = 0
            float g = fn_softplus(alpha_raw[t * H + h] + dt_bias[h]) * ssm_a[h];
            if (cfg_.gdp_decay_min < 0.0f) g = std::clamp(g, cfg_.gdp_decay_min, 0.0f);
            const float decay = std::exp(g);
            for (size_t idx = 0; idx < dk * dv; ++idx) sh[idx] *= decay;

            // R Householder delta updates
            for (size_t r = 0; r < R; ++r) {
                const float * kr = k_act + (r * H + h) * dk;
                const float * vr = v_act + (r * H + h) * dv;
                double ss = 0.0;
                for (size_t i = 0; i < dk; ++i) ss += double(kr[i]) * double(kr[i]);
                const float inv_k = float(1.0 / std::sqrt(ss + double(kGdpL2Eps)));
                for (size_t i = 0; i < dk; ++i) k_norm[i] = kr[i] * inv_k;

                const float beta = fn_sigmoid(beta_raw[t * R * H + r * H + h]);
                std::fill(mem.begin(), mem.end(), 0.0f);
                for (size_t i = 0; i < dk; ++i) {
                    const float ki = k_norm[i];
                    const float * srow = sh + i * dv;
                    for (size_t j = 0; j < dv; ++j) mem[j] += srow[j] * ki;
                }
                for (size_t j = 0; j < dv; ++j) mem[j] = beta * (vr[j] - mem[j]);
                for (size_t i = 0; i < dk; ++i) {
                    const float ki = k_norm[i];
                    float * srow = sh + i * dv;
                    for (size_t j = 0; j < dv; ++j) srow[j] += ki * mem[j];
                }
            }

            // Readout after r = R - 1 with L2-normed q scaled by 1/sqrt(D_k)
            const float * qh = q_act + h * dk;
            double qss = 0.0;
            for (size_t i = 0; i < dk; ++i) qss += double(qh[i]) * double(qh[i]);
            const float inv_q = float(1.0 / std::sqrt(qss + double(kGdpL2Eps))) * q_scale;
            for (size_t i = 0; i < dk; ++i) q_norm[i] = qh[i] * inv_q;

            float * oh = ot + h * dv;
            const float * gh = gate_raw.data() + t * inner + h * dv;
            for (size_t j = 0; j < dv; ++j) {
                double acc = 0.0;
                for (size_t i = 0; i < dk; ++i) acc += double(sh[i * dv + j]) * double(q_norm[i]);
                // Mamba2 output gate: multiply by silu(gate) BEFORE per-head RMSNorm
                oh[j] = float(acc) * fn_silu(gh[j]);
            }
            // Per-head RMSNorm over D_v, then scale by ssm_norm[h * dv + j]
            double oss = 0.0;
            for (size_t j = 0; j < dv; ++j) oss += double(oh[j]) * double(oh[j]);
            const float inv_o = float(1.0 / std::sqrt(oss / double(dv) + double(cfg_.rms_eps)));
            for (size_t j = 0; j < dv; ++j) oh[j] = oh[j] * inv_o * ssm_norm[h * dv + j];
        }
    }

    matmul_nt(gdp_out.data(), wo.data(), T, D, inner, out);
}

void NemoChonkCpuRef::run_dsa_mqa(int blk, const float * x, size_t T, AttnState & st, float * out) const {
    const size_t D = size_t(cfg_.hidden);
    const size_t nh = size_t(cfg_.n_head);
    const size_t hd = size_t(cfg_.head_dim);
    const size_t ih = size_t(cfg_.idx_n_head);
    const size_t id = size_t(cfg_.idx_head_dim);
    const size_t top_k = size_t(cfg_.idx_top_k);

    const auto wq = read_matrix_f32(blk, NemoChonkRole::AttnQ);
    const auto wk = read_matrix_f32(blk, NemoChonkRole::AttnK);
    const auto wv = read_matrix_f32(blk, NemoChonkRole::AttnV);
    const auto wo = read_matrix_f32(blk, NemoChonkRole::AttnOut);
    const auto idx_wk = read_matrix_f32(blk, NemoChonkRole::IdxAttnK);
    const auto idx_kn_w = nemochonk_read_f32_tensor(g_, nemochonk_tensor_name(cfg_, blk, NemoChonkRole::IdxKNormW));
    const auto idx_kn_b = nemochonk_read_f32_tensor(g_, nemochonk_tensor_name(cfg_, blk, NemoChonkRole::IdxKNormB));

    std::vector<float> q(T * nh * hd), k_new(T * hd), v_new(T * hd), ik_raw(T * id), ik_new(T * id);
    matmul_nt(x, wq.data(), T, nh * hd, D, q.data());
    matmul_nt(x, wk.data(), T, hd, D, k_new.data());
    matmul_nt(x, wv.data(), T, hd, D, v_new.data());
    matmul_nt(x, idx_wk.data(), T, id, D, ik_raw.data());
    layer_norm_rows(ik_raw.data(), idx_kn_w.data(), idx_kn_b.data(), T, id, cfg_.idx_norm_eps, ik_new.data());

    const size_t prev_len = st.k.size() / hd;
    st.k.insert(st.k.end(), k_new.begin(), k_new.end());
    st.v.insert(st.v.end(), v_new.begin(), v_new.end());
    st.ik.insert(st.ik.end(), ik_new.begin(), ik_new.end());

    const size_t total_len = prev_len + T;
    const bool need_indexer = (total_len > top_k);

    std::vector<float> iq, iw;
    if (need_indexer) {
        const auto idx_qn_w = nemochonk_read_f32_tensor(g_, nemochonk_tensor_name(cfg_, blk, NemoChonkRole::IdxQNormW));
        const auto idx_qn_b = nemochonk_read_f32_tensor(g_, nemochonk_tensor_name(cfg_, blk, NemoChonkRole::IdxQNormB));
        const auto idx_wqb = read_matrix_f32(blk, NemoChonkRole::IdxAttnQB);
        const auto idx_proj = read_matrix_f32(blk, NemoChonkRole::IdxProj);
        std::vector<float> x_ln(T * D);
        layer_norm_rows(x, idx_qn_w.data(), idx_qn_b.data(), T, D, cfg_.idx_norm_eps, x_ln.data());
        iq.resize(T * ih * id);
        iw.resize(T * ih);
        matmul_nt(x_ln.data(), idx_wqb.data(), T, ih * id, D, iq.data());
        matmul_nt(x, idx_proj.data(), T, ih, D, iw.data());
        const float w_scale = 1.0f / std::sqrt(float(ih * id));
        for (float & v : iw) v *= w_scale;
    }

    const float attn_scale = 1.0f / std::sqrt(float(hd));
    std::vector<float> attn_out(T * nh * hd, 0.0f);
    std::vector<size_t> sel_idx;
    std::vector<std::pair<float, size_t>> scored;
    std::vector<float> scores;

    for (size_t t = 0; t < T; ++t) {
        const size_t seq_len = prev_len + t + 1;
        if (seq_len <= top_k) {
            sel_idx.resize(seq_len);
            std::iota(sel_idx.begin(), sel_idx.end(), size_t(0));
        } else {
            scored.resize(seq_len);
            const float * iq_t = iq.data() + t * ih * id;
            const float * iw_t = iw.data() + t * ih;
            for (size_t j = 0; j < seq_len; ++j) {
                const float * ik_j = st.ik.data() + j * id;
                float s = 0.0f;
                for (size_t h = 0; h < ih; ++h) {
                    const float * qh = iq_t + h * id;
                    double dot = 0.0;
                    for (size_t d = 0; d < id; ++d) dot += double(qh[d]) * double(ik_j[d]);
                    if (dot > 0.0) s += float(dot) * iw_t[h];
                }
                scored[j] = {s, j};
            }
            auto cmp = [](const std::pair<float, size_t> & a, const std::pair<float, size_t> & b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            };
            std::nth_element(scored.begin(), scored.begin() + ptrdiff_t(top_k), scored.end(), cmp);
            sel_idx.resize(top_k);
            for (size_t i = 0; i < top_k; ++i) sel_idx[i] = scored[i].second;
            std::sort(sel_idx.begin(), sel_idx.end());
        }

        const size_t n_sel = sel_idx.size();
        scores.resize(n_sel);
        for (size_t h = 0; h < nh; ++h) {
            const float * qh = q.data() + (t * nh + h) * hd;
            float max_s = -std::numeric_limits<float>::infinity();
            for (size_t si = 0; si < n_sel; ++si) {
                const float * kj = st.k.data() + sel_idx[si] * hd;
                double dot = 0.0;
                for (size_t d = 0; d < hd; ++d) dot += double(qh[d]) * double(kj[d]);
                const float sc = float(dot) * attn_scale;
                scores[si] = sc;
                if (sc > max_s) max_s = sc;
            }
            double sum_p = 0.0;
            for (size_t si = 0; si < n_sel; ++si) {
                scores[si] = std::exp(scores[si] - max_s);
                sum_p += double(scores[si]);
            }
            const float inv_p = float(1.0 / sum_p);
            float * oh = attn_out.data() + (t * nh + h) * hd;
            std::fill(oh, oh + hd, 0.0f);
            for (size_t si = 0; si < n_sel; ++si) {
                const float p = scores[si] * inv_p;
                const float * vj = st.v.data() + sel_idx[si] * hd;
                for (size_t d = 0; d < hd; ++d) oh[d] += p * vj[d];
            }
        }
    }

    matmul_nt(attn_out.data(), wo.data(), T, D, nh * hd, out);
}

void NemoChonkCpuRef::run_dense_ffn(int blk, const float * x, size_t T, float * out) const {
    const size_t D = size_t(cfg_.hidden);
    const size_t F = size_t(cfg_.layers[size_t(blk)].ff_dense);
    const auto w_up = read_matrix_f32(blk, NemoChonkRole::FfnUp);
    const auto w_dn = read_matrix_f32(blk, NemoChonkRole::FfnDown);
    std::vector<float> hid(T * F);
    matmul_nt(x, w_up.data(), T, F, D, hid.data());
    for (float & v : hid) v = fn_clamped_relu_sqr(v, cfg_.relu_clamp);
    matmul_nt(hid.data(), w_dn.data(), T, D, F, out);
}

void NemoChonkCpuRef::run_moe(int blk, const float * shared_in, const float * shortcut_in, size_t T, float * out) const {
    const size_t D = size_t(cfg_.hidden);
    const size_t L = size_t(cfg_.moe_latent_dim);
    const size_t F = size_t(cfg_.layers[size_t(blk)].ff_exp);
    const size_t E = size_t(cfg_.n_expert);
    const size_t K = size_t(cfg_.n_expert_used);

    // 1. Shared expert on post-mixer FFN input
    {
        const auto w_up_sh = read_matrix_f32(blk, NemoChonkRole::FfnUpShexp);
        const auto w_dn_sh = read_matrix_f32(blk, NemoChonkRole::FfnDownShexp);
        std::vector<float> sh_hid(T * F);
        matmul_nt(shared_in, w_up_sh.data(), T, F, D, sh_hid.data());
        for (float & v : sh_hid) v = fn_clamped_relu_sqr(v, cfg_.relu_clamp);
        matmul_nt(sh_hid.data(), w_dn_sh.data(), T, D, F, out);
    }

    // 2. Router + latent_down on pre-mixer shortcut input
    const auto w_gate = read_matrix_f32(blk, NemoChonkRole::FfnGateInp);
    const auto exp_bias = nemochonk_read_f32_tensor(g_, nemochonk_tensor_name(cfg_, blk, NemoChonkRole::ExpProbsBias));
    const auto w_lat_dn = read_matrix_f32(blk, NemoChonkRole::FfnLatentDown);
    std::vector<float> logits(T * E), lat(T * L);
    matmul_nt(shortcut_in, w_gate.data(), T, E, D, logits.data());
    matmul_nt(shortcut_in, w_lat_dn.data(), T, L, D, lat.data());

    // Group token assignments by expert so each active expert is read only once across the sequence
    std::vector<std::vector<std::pair<size_t, float>>> exp_tokens(E);
    std::vector<int> ord(E);
    for (size_t t = 0; t < T; ++t) {
        const float * lt = logits.data() + t * E;
        std::vector<float> probs(E), sel(E);
        for (size_t e = 0; e < E; ++e) {
            probs[e] = fn_sigmoid(lt[e]);
            sel[e] = (cfg_.router_bias_on_logits ? lt[e] : probs[e]) + exp_bias[e];
            ord[e] = int(e);
        }
        std::partial_sort(ord.begin(), ord.begin() + ptrdiff_t(K), ord.end(),
                          [&](int a, int b) {
                              if (sel[size_t(a)] != sel[size_t(b)]) return sel[size_t(a)] > sel[size_t(b)];
                              return a < b;
                          });
        double wsum = 0.0;
        for (size_t k = 0; k < K; ++k) wsum += double(probs[size_t(ord[k])]);
        const float inv = (cfg_.expert_weights_norm && wsum > 1e-20) ? float(1.0 / wsum) : 1.0f;
        for (size_t k = 0; k < K; ++k) {
            const int eid = ord[k];
            const float w = probs[size_t(eid)] * inv * cfg_.routed_scale;
            exp_tokens[size_t(eid)].push_back({t, w});
        }
    }

    // 3. Evaluate active routed experts in latent space
    std::vector<float> routed_lat(T * L, 0.0f);
    std::vector<float> e_hid(F), e_out(L);
    for (size_t e = 0; e < E; ++e) {
        if (exp_tokens[e].empty()) continue;
        const auto w_up = read_expert_f32(blk, NemoChonkRole::FfnUpExps, int(e));
        const auto w_dn = read_expert_f32(blk, NemoChonkRole::FfnDownExps, int(e));
        for (const auto & [t, wt] : exp_tokens[e]) {
            matmul_nt(lat.data() + t * L, w_up.data(), 1, F, L, e_hid.data());
            for (float & v : e_hid) v = fn_clamped_relu_sqr(v, cfg_.relu_clamp);
            matmul_nt(e_hid.data(), w_dn.data(), 1, L, F, e_out.data());
            float * dst = routed_lat.data() + t * L;
            for (size_t d = 0; d < L; ++d) dst[d] += wt * e_out[d];
        }
    }

    // 4. Routed RMSNorm + latent_up + add to shared output
    const auto routed_norm = nemochonk_read_f32_tensor(g_, nemochonk_tensor_name(cfg_, blk, NemoChonkRole::FfnRoutedNorm));
    const auto w_lat_up = read_matrix_f32(blk, NemoChonkRole::FfnLatentUp);
    rms_norm_rows(routed_lat.data(), routed_norm.data(), T, L, cfg_.rms_eps);
    std::vector<float> routed_out(T * D);
    matmul_nt(routed_lat.data(), w_lat_up.data(), T, D, L, routed_out.data());
    for (size_t i = 0; i < T * D; ++i) out[i] += routed_out[i];
}

std::vector<float> NemoChonkCpuRef::step(int32_t token) {
    const size_t D = size_t(cfg_.hidden);
    const size_t S = size_t(cfg_.hc_mult);
    const auto emb = load_embed_rows({token});
    std::vector<float> streams(S * D);
    for (size_t s = 0; s < S; ++s) std::memcpy(streams.data() + s * D, emb.data(), D * sizeof(float));

    std::vector<float> attn_in(D), shortcut_in(D), mixer_out(D), ffn_in(D), ffn_out(D);
    for (int blk = 0; blk < cfg_.n_layer; ++blk) {
        const auto & lc = cfg_.layers[size_t(blk)];
        const auto hc_ar = nemochonk_load_hc_read(g_, cfg_, blk, NemoChonkRole::HcAttnRead);
        const auto attn_nw = nemochonk_read_f32_tensor(g_, nemochonk_tensor_name(cfg_, blk, NemoChonkRole::AttnNorm));
        hc_read_rmsnorm(streams.data(), 1, hc_ar, attn_nw, attn_in.data());

        if (lc.has_moe) {
            const auto hc_mr = nemochonk_load_hc_read(g_, cfg_, blk, NemoChonkRole::HcMoeRead);
            const auto moe_nw = nemochonk_read_f32_tensor(g_, nemochonk_tensor_name(cfg_, blk, NemoChonkRole::FfnPreExpNorm));
            hc_read_rmsnorm(streams.data(), 1, hc_mr, moe_nw, shortcut_in.data());
        }

        if (lc.is_gdp) {
            run_gdp(blk, attn_in.data(), 1, inc_gdp_[size_t(blk)], mixer_out.data());
        } else {
            run_dsa_mqa(blk, attn_in.data(), 1, inc_attn_[size_t(blk)], mixer_out.data());
        }
        if (trace_) trace_(blk, "mixer_out", mixer_out.data(), D);

        const auto hc_am = nemochonk_load_hc_mix(g_, cfg_, blk, NemoChonkRole::HcAttnMix);
        const auto hc_aw = nemochonk_load_hc_write(g_, cfg_, blk, NemoChonkRole::HcAttnWrite);
        hc_write_inplace(streams.data(), 1, mixer_out.data(), hc_am, hc_aw);

        if (lc.has_dense_ffn || lc.has_moe) {
            const auto hc_fr = nemochonk_load_hc_read(g_, cfg_, blk, NemoChonkRole::HcFfnRead);
            const auto ffn_nw = nemochonk_read_f32_tensor(g_, nemochonk_tensor_name(cfg_, blk, NemoChonkRole::FfnNorm));
            hc_read_rmsnorm(streams.data(), 1, hc_fr, ffn_nw, ffn_in.data());

            if (lc.has_moe) {
                run_moe(blk, ffn_in.data(), shortcut_in.data(), 1, ffn_out.data());
            } else {
                run_dense_ffn(blk, ffn_in.data(), 1, ffn_out.data());
            }
            if (trace_) trace_(blk, "ffn_out", ffn_out.data(), D);

            const auto hc_fm = nemochonk_load_hc_mix(g_, cfg_, blk, NemoChonkRole::HcFfnMix);
            const auto hc_fw = nemochonk_load_hc_write(g_, cfg_, blk, NemoChonkRole::HcFfnWrite);
            hc_write_inplace(streams.data(), 1, ffn_out.data(), hc_fm, hc_fw);
        }
        if (trace_) trace_(blk, "l_out", streams.data(), S * D);
    }

    const auto hc_hr = nemochonk_load_hc_read(g_, cfg_, -1, NemoChonkRole::HcHeadRead);
    const auto out_nw = nemochonk_read_f32_tensor(g_, nemochonk_tensor_name(cfg_, -1, NemoChonkRole::OutputNorm));
    std::vector<float> final_h(D);
    hc_read_rmsnorm(streams.data(), 1, hc_hr, out_nw, final_h.data());
    if (trace_) trace_(-1, "result_norm", final_h.data(), D);

    ++pos_;
    return apply_output_head(final_h.data(), 1);
}

std::vector<float> NemoChonkCpuRef::forward_sequence(const std::vector<int32_t> & tokens) {
    if (tokens.empty()) return {};
    const size_t T = tokens.size();
    const size_t D = size_t(cfg_.hidden);
    const size_t S = size_t(cfg_.hc_mult);

    const auto emb = load_embed_rows(tokens);
    std::vector<float> streams(T * S * D);
    for (size_t t = 0; t < T; ++t) {
        for (size_t s = 0; s < S; ++s) {
            std::memcpy(streams.data() + (t * S + s) * D, emb.data() + t * D, D * sizeof(float));
        }
    }

    std::vector<float> attn_in(T * D), shortcut_in(T * D), mixer_out(T * D), ffn_in(T * D), ffn_out(T * D);
    const size_t ch = size_t(cfg_.gdp_conv_channels());
    const size_t hist = size_t(cfg_.gdp_conv_k - 1);
    const size_t s_elems = size_t(cfg_.gdp_n_head) * size_t(cfg_.gdp_dk) * size_t(cfg_.gdp_dv);

    for (int blk = 0; blk < cfg_.n_layer; ++blk) {
        const auto & lc = cfg_.layers[size_t(blk)];
        const auto hc_ar = nemochonk_load_hc_read(g_, cfg_, blk, NemoChonkRole::HcAttnRead);
        const auto attn_nw = nemochonk_read_f32_tensor(g_, nemochonk_tensor_name(cfg_, blk, NemoChonkRole::AttnNorm));
        hc_read_rmsnorm(streams.data(), T, hc_ar, attn_nw, attn_in.data());

        if (lc.has_moe) {
            const auto hc_mr = nemochonk_load_hc_read(g_, cfg_, blk, NemoChonkRole::HcMoeRead);
            const auto moe_nw = nemochonk_read_f32_tensor(g_, nemochonk_tensor_name(cfg_, blk, NemoChonkRole::FfnPreExpNorm));
            hc_read_rmsnorm(streams.data(), T, hc_mr, moe_nw, shortcut_in.data());
        }

        if (lc.is_gdp) {
            GdpState st;
            st.conv.assign(ch * hist, 0.0f);
            st.s.assign(s_elems, 0.0f);
            run_gdp(blk, attn_in.data(), T, st, mixer_out.data());
        } else {
            AttnState st;
            run_dsa_mqa(blk, attn_in.data(), T, st, mixer_out.data());
        }
        if (trace_) trace_(blk, "mixer_out", mixer_out.data(), T * D);

        const auto hc_am = nemochonk_load_hc_mix(g_, cfg_, blk, NemoChonkRole::HcAttnMix);
        const auto hc_aw = nemochonk_load_hc_write(g_, cfg_, blk, NemoChonkRole::HcAttnWrite);
        hc_write_inplace(streams.data(), T, mixer_out.data(), hc_am, hc_aw);

        if (lc.has_dense_ffn || lc.has_moe) {
            const auto hc_fr = nemochonk_load_hc_read(g_, cfg_, blk, NemoChonkRole::HcFfnRead);
            const auto ffn_nw = nemochonk_read_f32_tensor(g_, nemochonk_tensor_name(cfg_, blk, NemoChonkRole::FfnNorm));
            hc_read_rmsnorm(streams.data(), T, hc_fr, ffn_nw, ffn_in.data());

            if (lc.has_moe) {
                run_moe(blk, ffn_in.data(), shortcut_in.data(), T, ffn_out.data());
            } else {
                run_dense_ffn(blk, ffn_in.data(), T, ffn_out.data());
            }
            if (trace_) trace_(blk, "ffn_out", ffn_out.data(), T * D);

            const auto hc_fm = nemochonk_load_hc_mix(g_, cfg_, blk, NemoChonkRole::HcFfnMix);
            const auto hc_fw = nemochonk_load_hc_write(g_, cfg_, blk, NemoChonkRole::HcFfnWrite);
            hc_write_inplace(streams.data(), T, ffn_out.data(), hc_fm, hc_fw);
        }
        if (trace_) trace_(blk, "l_out", streams.data(), T * S * D);
    }

    const auto hc_hr = nemochonk_load_hc_read(g_, cfg_, -1, NemoChonkRole::HcHeadRead);
    const auto out_nw = nemochonk_read_f32_tensor(g_, nemochonk_tensor_name(cfg_, -1, NemoChonkRole::OutputNorm));
    std::vector<float> final_h(T * D);
    hc_read_rmsnorm(streams.data(), T, hc_hr, out_nw, final_h.data());
    if (trace_) trace_(-1, "result_norm", final_h.data(), T * D);

    return apply_output_head(final_h.data(), T);
}

}  // namespace tqllm
