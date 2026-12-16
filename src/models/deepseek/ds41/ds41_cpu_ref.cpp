#include "ds41_cpu_ref.hpp"
#include "dequant.hpp"
#include "moe.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace tqllm {
namespace {

constexpr float kNegInf = -std::numeric_limits<float>::infinity();

// Round FP32 to OCP FP8 E4M3fn (nearest, ties to even, clamped to [-448, 448]).
float round_e4m3fn(float x) {
    if (!std::isfinite(x)) return x;
    const float ax = std::min(std::fabs(x), 448.0f);
    float best = 0.0f;
    if (ax >= std::ldexp(1.0f, -6)) {
        int exp = 0;
        (void)std::frexp(ax, &exp);
        const int e = exp - 1;
        const int q = int(std::nearbyint(std::ldexp(ax, 3 - e)));
        best = std::min(std::ldexp(float(q), e - 3), 448.0f);
    } else {
        const int q = int(std::nearbyint(std::ldexp(ax, 9)));
        best = std::ldexp(float(q), -9);
    }
    return std::copysign(best, x);
}

// Exact E8M0 power-of-2 ceiling scale 2^ceil(log2(q)) matching CUDA ceil_pow2_scale_inv.
float ceil_pow2_f32(float q) {
    uint32_t qu = 0;
    std::memcpy(&qu, &q, sizeof(qu));
    if (qu >= 0x00800000u && qu < 0x7E800000u) {
        const uint32_t su = (qu + 0x007FFFFFu) & 0x7F800000u;
        float s = 0.0f;
        std::memcpy(&s, &su, sizeof(s));
        return s;
    }
    return std::exp2(std::ceil(std::log2(q)));
}

// Round a [rows * width] buffer with block-32 E8M0 scales and E4M3fn values (DeepSeek act_quant).
void fp8_round_rows(float * data, size_t rows, size_t width) {
    constexpr size_t kBlk = 32;
    if (width % kBlk != 0)
        throw std::runtime_error("ds41_cpu_ref: FP8 rounding width must be a multiple of 32");
    const size_t total_blocks = rows * (width / kBlk);
    for (size_t b = 0; b < total_blocks; ++b) {
        float * p = data + b * kBlk;
        float amax = 0.0f;
        for (size_t i = 0; i < kBlk; ++i) amax = std::max(amax, std::fabs(p[i]));
        amax = std::max(amax, 1e-4f);
        const float s = ceil_pow2_f32(amax / 448.0f);
        for (size_t i = 0; i < kBlk; ++i) {
            p[i] = round_e4m3fn(std::clamp(p[i] / s, -448.0f, 448.0f)) * s;
        }
    }
}

// Nearest-even E2M1 rounding on [-6, 6] (grid: 0, 0.5, 1, 1.5, 2, 3, 4, 6; ties to even mantissa index).
float round_e2m1(float x) {
    static constexpr float kGrid[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float a = std::fabs(x);
    int best = 0;
    float best_d = std::fabs(a - kGrid[0]);
    for (int i = 1; i < 8; ++i) {
        const float d = std::fabs(a - kGrid[i]);
        if (d < best_d || (d == best_d && (best & 1) == 1)) {
            best = i;
            best_d = d;
        }
    }
    return std::copysign(kGrid[best], x);
}

// Round a [rows * width] buffer to FP4 E2M1 with E4M3 (block 16) or E8M0 (block 32) scales (DeepSeek fp4_act_quant).
void fp4_round_rows(float * data, size_t rows, size_t width, size_t blk, bool e4m3_scale) {
    if (width % blk != 0)
        throw std::runtime_error("ds41_cpu_ref: FP4 rounding width must be a multiple of block size");
    const size_t total_blocks = rows * (width / blk);
    for (size_t b = 0; b < total_blocks; ++b) {
        float * p = data + b * blk;
        float amax = 0.0f;
        for (size_t i = 0; i < blk; ++i) amax = std::max(amax, std::fabs(p[i]));
        const float s = e4m3_scale
                            ? round_e4m3fn(std::max(amax, std::ldexp(6.0f, -9)) / 6.0f)
                            : ceil_pow2_f32(std::max(amax, std::ldexp(6.0f, -126)) / 6.0f);
        for (size_t i = 0; i < blk; ++i) {
            p[i] = round_e2m1(std::clamp(p[i] / s, -6.0f, 6.0f)) * s;
        }
    }
}

void rms_norm_inplace(float * x, const float * w, size_t rows, size_t dim, float eps) {
    for (size_t r = 0; r < rows; ++r) {
        float * xr = x + r * dim;
        double ss = 0.0;
        for (size_t i = 0; i < dim; ++i) ss += double(xr[i]) * double(xr[i]);
        const float inv = float(1.0 / std::sqrt(ss / double(dim) + double(eps)));
        for (size_t i = 0; i < dim; ++i) xr[i] = xr[i] * inv * w[i];
    }
}

// Y[T, out] = X[T, in] @ W[out, in]^T
void matmul_nt(const float * x, const float * w, size_t T, size_t out_dim, size_t in_dim, float * y) {
    const int64_t T_s = static_cast<int64_t>(T);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (T * out_dim * in_dim >= 65536)
#endif
    for (int64_t ti = 0; ti < T_s; ++ti) {
        const size_t t = static_cast<size_t>(ti);
        const float * xt = x + t * in_dim;
        float * yt = y + t * out_dim;
        for (size_t o = 0; o < out_dim; ++o) {
            const float * wo = w + o * in_dim;
            float acc = 0.0f;
            for (size_t k = 0; k < in_dim; ++k) acc += xt[k] * wo[k];
            yt[o] = acc;
        }
    }
}

void apply_rope_tail(float * v, size_t d, size_t rd, int pos, const std::vector<float> & freqs, bool inverse = false) {
    float * tail = v + (d - rd);
    const size_t half = rd / 2;
    const float sgn = inverse ? -1.0f : 1.0f;
    for (size_t i = 0; i < half; ++i) {
        const float ang = float(pos) * freqs[i];
        const float c = std::cos(ang), s = sgn * std::sin(ang);
        const float x0 = tail[2 * i], x1 = tail[2 * i + 1];
        tail[2 * i] = x0 * c - x1 * s;
        tail[2 * i + 1] = x0 * s + x1 * c;
    }
}

void compress_pair(const float * kvc0, const float * sc0, const float * kvc1, const float * sc1, size_t D, float * out) {
    for (size_t d = 0; d < D; ++d) {
        const float m = std::max(sc0[d], sc1[d]);
        const float e0 = std::exp(sc0[d] - m), e1 = std::exp(sc1[d] - m);
        out[d] = (e0 * kvc0[d] + e1 * kvc1[d]) / (e0 + e1);
    }
}

void apply_swiglu_clamp(const float * gx, const float * ux, size_t n, float limit, float weight, float * act) {
    constexpr float kEps = 1e-6f;
    if (limit > kEps) {
        for (size_t i = 0; i < n; ++i) {
            const float g = std::min(gx[i], limit);
            const float u = std::clamp(ux[i], -limit, limit);
            act[i] = (g / (1.0f + std::exp(-g))) * u * weight;
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            const float g = gx[i];
            act[i] = (g / (1.0f + std::exp(-g))) * ux[i] * weight;
        }
    }
}

template <class GetWinKv>
void attend_one_token(const float * q, size_t H, size_t D, float scale, const float * sinks,
                      size_t n_swa, GetWinKv && win_kv_at,
                      const float * ckv, const std::vector<int> & cidx,
                      float * out) {
    const size_t n_total = n_swa + cidx.size();
    auto kv_at = [&](size_t i) -> const float * {
        return i < n_swa ? win_kv_at(i) : ckv + static_cast<size_t>(cidx[i - n_swa]) * D;
    };
    std::vector<float> scores(n_total);
    for (size_t h = 0; h < H; ++h) {
        const float * qh = q + h * D;
        float m = std::max(sinks[h], -1e30f);
        for (size_t i = 0; i < n_total; ++i) {
            const float * kv = kv_at(i);
            float dot = 0.0f;
            for (size_t d = 0; d < D; ++d) dot += qh[d] * kv[d];
            scores[i] = dot * scale;
            if (scores[i] > m) m = scores[i];
        }
        float den = std::exp(sinks[h] - m);
        float * oh = out + h * D;
        std::fill(oh, oh + D, 0.0f);
        for (size_t i = 0; i < n_total; ++i) {
            const float p = std::exp(scores[i] - m);
            den += p;
            const float * kv = kv_at(i);
            for (size_t d = 0; d < D; ++d) oh[d] += p * kv[d];
        }
        const float inv_den = 1.0f / den;
        for (size_t d = 0; d < D; ++d) oh[d] *= inv_den;
    }
}

}  // namespace

Ds41CpuRef::Ds41CpuRef(const GgufFile & g, Ds41Config cfg, Ds41ActQuant act_quant)
    : g_(g), cfg_(std::move(cfg)), act_quant_(act_quant) {
    if (act_quant_ == Ds41ActQuant::Reference) {
        const size_t o_group_dim = static_cast<size_t>(cfg_.n_heads) * static_cast<size_t>(cfg_.head_dim) /
                                   static_cast<size_t>(cfg_.o_groups);
        if (cfg_.head_dim % 32 != 0 || cfg_.indexer_head_dim % 32 != 0 || o_group_dim % 32 != 0) {
            throw std::runtime_error("ds41_cpu_ref: Reference act-quant requires head_dim, indexer_head_dim, and "
                                     "output group width to be multiples of 32 (use Ds41ActQuant::None for small fixtures)");
        }
    }
    embed_reader_.open(g_, "token_embd.weight");
    if (!cfg_.engram_layers.empty()) engram_reader_.open(g_, "per_layer_token_embd.weight");
    freqs_win_ = ds41_rope_freqs(cfg_, false);
    freqs_comp_ = ds41_rope_freqs(cfg_, true);
    reset();
}

Ds41CpuRef::Ds41CpuRef(const GgufFile & g, Ds41ActQuant act_quant)
    : Ds41CpuRef(g, [&]() {
          Ds41Config c = ds41_parse_config(g);
          ds41_validate_schema(g, c);
          return c;
      }(), act_quant) {}

void Ds41CpuRef::reset() {
    pos_ = 0;
    corrupted_ = false;
    token_history_.clear();
    inc_layers_.assign(static_cast<size_t>(cfg_.n_layer), IncLayerState{});
    const size_t ring_elems = static_cast<size_t>(cfg_.sliding_window) * static_cast<size_t>(cfg_.head_dim);
    for (auto & st : inc_layers_) st.swa_ring.assign(ring_elems, 0.0f);
}

std::vector<float> Ds41CpuRef::read_dequant_f32(const GgufTensor & t) const {
    const auto raw = g_.read(t);
    const int64_t cols = static_cast<int64_t>(t.ne[0]);
    int64_t rows = 1;
    for (size_t i = 1; i < t.ne.size(); ++i) rows *= static_cast<int64_t>(t.ne[i]);
    std::vector<float> out(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    dequantize_host_rows(t.type, raw.data(), out.data(), rows, cols);
    return out;
}

std::vector<float> Ds41CpuRef::load_tensor_f32(const std::string & name) const {
    const auto it = g_.tensors.find(name);
    if (it == g_.tensors.end()) throw std::runtime_error("ds41_cpu_ref: missing tensor " + name);
    return read_dequant_f32(it->second);
}

std::vector<float> Ds41CpuRef::load_expert_f32(const std::string & name, int expert) const {
    const auto it = g_.tensors.find(name);
    if (it == g_.tensors.end()) throw std::runtime_error("ds41_cpu_ref: missing expert tensor " + name);
    return read_dequant_f32(gguf_expert_slice(it->second, static_cast<uint64_t>(expert), name));
}

std::vector<float> Ds41CpuRef::load_embed_rows(const std::vector<int32_t> & tokens) const {
    const size_t H = static_cast<size_t>(cfg_.hidden);
    std::vector<int64_t> rows(tokens.size());
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] < 0 || tokens[i] >= cfg_.vocab)
            throw std::runtime_error("ds41_cpu_ref: token id " + std::to_string(tokens[i]) + " out of range");
        rows[i] = tokens[i];
    }
    std::vector<float> out(tokens.size() * H);
    embed_reader_.gather_f32(rows.data(), rows.size(), out.data(), act_quant_ == Ds41ActQuant::Reference);
    return out;
}

void Ds41CpuRef::hc_mixes(const float * h, size_t T,
                          const std::vector<float> & fn,
                          const std::vector<float> & scale,
                          const std::vector<float> & base,
                          std::vector<float> & pre,
                          std::vector<float> & post,
                          std::vector<float> & comb) const {
    const size_t hc = static_cast<size_t>(cfg_.hc_mult);
    const size_t hc_dim = hc * static_cast<size_t>(cfg_.hidden);
    const size_t mix_dim = (2 + hc) * hc;
    std::vector<float> mixes(T * mix_dim);
    matmul_nt(h, fn.data(), T, mix_dim, hc_dim, mixes.data());

    pre.resize(T * hc);
    post.resize(T * hc);
    comb.resize(T * hc * hc);

    const float eps = cfg_.hc_eps;
    for (size_t t = 0; t < T; ++t) {
        const float * ht = h + t * hc_dim;
        double ss = 0.0;
        for (size_t i = 0; i < hc_dim; ++i) ss += double(ht[i]) * double(ht[i]);
        const float inv = float(1.0 / std::sqrt(ss / double(hc_dim) + double(cfg_.rms_eps)));
        const float * mt = mixes.data() + t * mix_dim;
        for (size_t i = 0; i < hc; ++i) {
            pre[t * hc + i] = moe_sigmoid(mt[i] * inv * scale[0] + base[i]) + eps;
            post[t * hc + i] = 2.0f * moe_sigmoid(mt[hc + i] * inv * scale[1] + base[hc + i]);
        }
        float * ct = comb.data() + t * hc * hc;
        for (size_t r = 0; r < hc; ++r) {
            float m = kNegInf;
            for (size_t c = 0; c < hc; ++c) {
                const float v = mt[2 * hc + r * hc + c] * inv * scale[2] + base[2 * hc + r * hc + c];
                ct[r * hc + c] = v;
                if (v > m) m = v;
            }
            float sum = 0.0f;
            for (size_t c = 0; c < hc; ++c) { ct[r * hc + c] = std::exp(ct[r * hc + c] - m); sum += ct[r * hc + c]; }
            for (size_t c = 0; c < hc; ++c) ct[r * hc + c] = ct[r * hc + c] / sum + eps;
        }
        auto col_norm = [&]() {
            for (size_t c = 0; c < hc; ++c) {
                float sum = eps;
                for (size_t r = 0; r < hc; ++r) sum += ct[r * hc + c];
                for (size_t r = 0; r < hc; ++r) ct[r * hc + c] /= sum;
            }
        };
        auto row_norm = [&]() {
            for (size_t r = 0; r < hc; ++r) {
                float sum = eps;
                for (size_t c = 0; c < hc; ++c) sum += ct[r * hc + c];
                for (size_t c = 0; c < hc; ++c) ct[r * hc + c] /= sum;
            }
        };
        col_norm();
        for (int it = 1; it < cfg_.hc_sinkhorn_iters; ++it) {
            row_norm();
            col_norm();
        }
    }
}

void Ds41CpuRef::hc_pre(const float * h, const float * mix, size_t T, float * out) const {
    const size_t hc = static_cast<size_t>(cfg_.hc_mult);
    const size_t H = static_cast<size_t>(cfg_.hidden);
    for (size_t t = 0; t < T; ++t) {
        float * ot = out + t * H;
        std::fill(ot, ot + H, 0.0f);
        for (size_t s = 0; s < hc; ++s) {
            const float w = mix[t * hc + s];
            const float * hs = h + (t * hc + s) * H;
            for (size_t d = 0; d < H; ++d) ot[d] += w * hs[d];
        }
    }
}

void Ds41CpuRef::hc_post(const float * y, const float * res, const float * post, const float * comb, size_t T, float * out) const {
    const size_t hc = static_cast<size_t>(cfg_.hc_mult);
    const size_t H = static_cast<size_t>(cfg_.hidden);
    for (size_t t = 0; t < T; ++t) {
        const float * yt = y + t * H;
        const float * rt = res + t * hc * H;
        const float * pt = post + t * hc;
        const float * ct = comb + t * hc * hc;
        float * ot = out + t * hc * H;
        for (size_t c = 0; c < hc; ++c) {
            float * oc = ot + c * H;
            const float p = pt[c];
            for (size_t d = 0; d < H; ++d) oc[d] = p * yt[d];
            for (size_t r = 0; r < hc; ++r) {
                const float w = ct[r * hc + c];
                const float * rr = rt + r * H;
                for (size_t d = 0; d < H; ++d) oc[d] += w * rr[d];
            }
        }
    }
}

void Ds41CpuRef::prep_mhc_sublayer(int layer, const char * kind, const float * h, size_t T,
                                   std::vector<float> & pre, std::vector<float> & post, std::vector<float> & comb,
                                   std::vector<float> & x_norm) const {
    const std::string p = "blk." + std::to_string(layer) + ".";
    const std::string k(kind);
    const size_t H = static_cast<size_t>(cfg_.hidden);
    // Consume the lagged incoming `pre` first, then compute the next sublayer's `pre/post/comb` from unmodified `h`.
    x_norm.resize(T * H);
    hc_pre(h, pre.data(), T, x_norm.data());
    rms_norm_inplace(x_norm.data(), load_tensor_f32(p + k + "_norm.weight").data(), T, H, cfg_.rms_eps);
    hc_mixes(h, T, load_tensor_f32(p + "hc_" + k + "_fn.weight"),
             load_tensor_f32(p + "hc_" + k + "_scale.weight"),
             load_tensor_f32(p + "hc_" + k + "_base.weight"), pre, post, comb);
}

void Ds41CpuRef::run_ffn_sublayer(int layer, size_t T, std::vector<float> & h, std::vector<float> & h_next,
                                  std::vector<float> & pre, std::vector<float> & post, std::vector<float> & comb,
                                  std::vector<float> & x_norm) const {
    prep_mhc_sublayer(layer, "ffn", h.data(), T, pre, post, comb, x_norm);
    std::vector<float> moe_out;
    apply_moe(layer, x_norm.data(), T, moe_out);
    hc_post(moe_out.data(), h.data(), post.data(), comb.data(), T, h_next.data());
    h.swap(h_next);
}

void Ds41CpuRef::proj_q_kv(int layer, const float * x_norm, size_t T, int pos0, const std::vector<float> & freqs,
                           std::vector<float> & qr, std::vector<float> & q, std::vector<float> & kv) const {
    const std::string p = "blk." + std::to_string(layer) + ".";
    const size_t H = static_cast<size_t>(cfg_.hidden);
    const size_t nh = static_cast<size_t>(cfg_.n_heads);
    const size_t D = static_cast<size_t>(cfg_.head_dim);
    const size_t rd = static_cast<size_t>(cfg_.rope_dim);
    const size_t qr_dim = static_cast<size_t>(cfg_.q_lora_rank);

    qr.resize(T * qr_dim);
    matmul_nt(x_norm, load_tensor_f32(p + "attn_q_a.weight").data(), T, qr_dim, H, qr.data());
    rms_norm_inplace(qr.data(), load_tensor_f32(p + "attn_q_a_norm.weight").data(), T, qr_dim, cfg_.rms_eps);

    q.resize(T * nh * D);
    matmul_nt(qr.data(), load_tensor_f32(p + "attn_q_b.weight").data(), T, nh * D, qr_dim, q.data());
    for (size_t t = 0; t < T; ++t) {
        for (size_t head = 0; head < nh; ++head) {
            apply_rope_tail(q.data() + (t * nh + head) * D, D, rd, pos0 + int(t), freqs, false);
        }
    }

    kv.resize(T * D);
    matmul_nt(x_norm, load_tensor_f32(p + "attn_kv.weight").data(), T, D, H, kv.data());
    rms_norm_inplace(kv.data(), load_tensor_f32(p + "attn_kv_a_norm.weight").data(), T, D, cfg_.rms_eps);
    for (size_t t = 0; t < T; ++t) apply_rope_tail(kv.data() + t * D, D, rd, pos0 + int(t), freqs, false);
    if (act_quant_ == Ds41ActQuant::Reference) fp8_round_rows(kv.data(), T, D);
}

void Ds41CpuRef::finalize_compressed_kv(int layer, std::vector<float> & latent, size_t clen, int comp_pos0, int ratio,
                                        const std::vector<float> & freqs,
                                        std::vector<float> & ik, std::vector<float> & ckv) const {
    const std::string p = "blk." + std::to_string(layer) + ".";
    const size_t D = static_cast<size_t>(cfg_.head_dim);
    const size_t rd = static_cast<size_t>(cfg_.rope_dim);
    const size_t idx_d = static_cast<size_t>(cfg_.indexer_head_dim);

    rms_norm_inplace(latent.data(), load_tensor_f32(p + "attn_compressor_norm.weight").data(), clen, D, cfg_.rms_eps);

    // Indexer keys computed from unrotated normalized latent, then rotated & rounded.
    ik.resize(clen * idx_d);
    matmul_nt(latent.data(), load_tensor_f32(p + "indexer.attn_k.weight").data(), clen, idx_d, D, ik.data());
    rms_norm_inplace(ik.data(), load_tensor_f32(p + "indexer.k_norm.weight").data(), clen, idx_d, cfg_.rms_eps);
    for (size_t b = 0; b < clen; ++b) apply_rope_tail(ik.data() + b * idx_d, idx_d, rd, comp_pos0 + int(b) * ratio, freqs, false);
    if (act_quant_ == Ds41ActQuant::Reference) fp4_round_rows(ik.data(), clen, idx_d, 32, false);

    // Compressed KV rotated & rounded.
    ckv = std::move(latent);
    for (size_t b = 0; b < clen; ++b) apply_rope_tail(ckv.data() + b * D, D, rd, comp_pos0 + int(b) * ratio, freqs, false);
    if (act_quant_ == Ds41ActQuant::Reference) fp4_round_rows(ckv.data(), clen, D, 16, true);
}

void Ds41CpuRef::proj_indexer_q_w(int layer, const float * x_norm, const float * qr, size_t T, int pos0,
                                  const std::vector<float> & freqs, std::vector<float> & iq, std::vector<float> & iw) const {
    const std::string p = "blk." + std::to_string(layer) + ".";
    const size_t H = static_cast<size_t>(cfg_.hidden);
    const size_t qr_dim = static_cast<size_t>(cfg_.q_lora_rank);
    const size_t rd = static_cast<size_t>(cfg_.rope_dim);
    const size_t idx_h = static_cast<size_t>(cfg_.indexer_heads);
    const size_t idx_d = static_cast<size_t>(cfg_.indexer_head_dim);

    iq.resize(T * idx_h * idx_d);
    matmul_nt(qr, load_tensor_f32(p + "indexer.attn_q_b.weight").data(), T, idx_h * idx_d, qr_dim, iq.data());
    for (size_t t = 0; t < T; ++t) {
        for (size_t h = 0; h < idx_h; ++h) {
            apply_rope_tail(iq.data() + (t * idx_h + h) * idx_d, idx_d, rd, pos0 + int(t), freqs, false);
        }
    }
    if (act_quant_ == Ds41ActQuant::Reference) fp4_round_rows(iq.data(), T * idx_h, idx_d, 32, false);

    iw.resize(T * idx_h);
    matmul_nt(x_norm, load_tensor_f32(p + "indexer.proj.weight").data(), T, idx_h, H, iw.data());
    const float wscale = 1.0f / (std::sqrt(float(idx_d)) * std::sqrt(float(idx_h)));
    for (float & v : iw) v *= wscale;
}

std::vector<int> Ds41CpuRef::select_compressed_topk(int layer, const float * iq_t, const float * iw_t, const float * ik,
                                                    size_t valid_len, std::vector<uint8_t> & cand_blk) const {
    if (valid_len == 0) {
        if (layer == cfg_.candidate_source_layer) cand_blk.clear();
        return {};
    }
    const size_t idx_h = static_cast<size_t>(cfg_.indexer_heads);
    const size_t idx_d = static_cast<size_t>(cfg_.indexer_head_dim);
    std::vector<float> score(valid_len);
    for (size_t k = 0; k < valid_len; ++k) {
        const float * ikk = ik + k * idx_d;
        float acc = 0.0f;
        for (size_t h = 0; h < idx_h; ++h) {
            const float * iqh = iq_t + h * idx_d;
            float dot = 0.0f;
            for (size_t d = 0; d < idx_d; ++d) dot += iqh[d] * ikk[d];
            if (dot > 0.0f) acc += dot * iw_t[h];
        }
        score[k] = acc;
    }

    if (layer == cfg_.candidate_source_layer) {
        const size_t bs = static_cast<size_t>(cfg_.candidate_block_size);
        const size_t nb = (valid_len + bs - 1) / bs;
        cand_blk.assign(nb, 0);
        std::vector<float> bmax(nb, kNegInf);
        for (size_t b = 0; b < nb; ++b) {
            float m = kNegInf;
            const size_t end = std::min(valid_len, (b + 1) * bs);
            for (size_t k = b * bs; k < end; ++k) m = std::max(m, score[k]);
            bmax[b] = m;
        }
        bmax[nb - 1] = std::numeric_limits<float>::infinity();  // force newest visible block
        const size_t k_blk = std::min(static_cast<size_t>(cfg_.candidate_top_k_blocks), nb);
        std::vector<size_t> order(nb);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + static_cast<ptrdiff_t>(k_blk), order.end(),
                          [&](size_t a, size_t b) { return bmax[a] != bmax[b] ? bmax[a] > bmax[b] : a < b; });
        for (size_t i = 0; i < k_blk; ++i) {
            if (bmax[order[i]] > kNegInf) cand_blk[order[i]] = 1;
        }
    } else if (cfg_.candidate_source_layer >= 0 && layer > cfg_.candidate_source_layer) {
        const size_t bs = static_cast<size_t>(cfg_.candidate_block_size);
        for (size_t k = 0; k < valid_len; ++k) {
            const size_t b = k / bs;
            if (b >= cand_blk.size() || !cand_blk[b]) score[k] = kNegInf;
        }
    }

    const size_t k_take = std::min(static_cast<size_t>(cfg_.indexer_top_k), valid_len);
    std::vector<int> order(valid_len);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + static_cast<ptrdiff_t>(k_take), order.end(),
                      [&](int a, int b) { return score[static_cast<size_t>(a)] != score[static_cast<size_t>(b)]
                                                     ? score[static_cast<size_t>(a)] > score[static_cast<size_t>(b)]
                                                     : a < b; });
    order.resize(k_take);
    std::sort(order.begin(), order.end());
    return order;
}

void Ds41CpuRef::proj_output_lora(int layer, float * o, size_t T, std::vector<float> & attn_out) const {
    const std::string p = "blk." + std::to_string(layer) + ".";
    const size_t H = static_cast<size_t>(cfg_.hidden);
    const size_t nh = static_cast<size_t>(cfg_.n_heads);
    const size_t D = static_cast<size_t>(cfg_.head_dim);
    const size_t og = static_cast<size_t>(cfg_.o_groups);
    const size_t orank = static_cast<size_t>(cfg_.o_lora_rank);
    const size_t g_in = nh * D / og;

    if (act_quant_ == Ds41ActQuant::Reference) {
        fp8_round_rows(o, T * og, g_in);
    }

    std::vector<float> wo_a;
    if (g_.tensors.count(p + "attn_output_a.slice.0.weight")) {
        wo_a.resize(og * orank * g_in);
        for (size_t g = 0; g < og; ++g) {
            const auto sl = load_tensor_f32(p + "attn_output_a.slice." + std::to_string(g) + ".weight");
            std::copy(sl.begin(), sl.end(), wo_a.begin() + static_cast<ptrdiff_t>(g * orank * g_in));
        }
    } else {
        wo_a = load_tensor_f32(p + "attn_output_a.weight");
    }
    const auto wo_b = load_tensor_f32(p + "attn_output_b.weight");
    std::vector<float> o_mid(T * og * orank);
    for (size_t t = 0; t < T; ++t) {
        for (size_t g = 0; g < og; ++g) {
            matmul_nt(o + t * nh * D + g * g_in, wo_a.data() + g * orank * g_in,
                      1, orank, g_in, o_mid.data() + (t * og + g) * orank);
        }
    }
    attn_out.resize(T * H);
    matmul_nt(o_mid.data(), wo_b.data(), T, H, og * orank, attn_out.data());
}

void Ds41CpuRef::apply_engram(int layer, const int64_t * hash_rows, size_t T, std::vector<float> & h) const {
    const size_t cols = static_cast<size_t>(cfg_.engram_cols);
    const size_t hd = static_cast<size_t>(cfg_.engram_head_dim);
    const size_t in_dim = cols * hd;
    const size_t H = static_cast<size_t>(cfg_.hidden);
    const size_t hc = static_cast<size_t>(cfg_.hc_mult);

    std::vector<float> e(T * in_dim);
    engram_reader_.gather_f32(hash_rows, T * cols, e.data(), act_quant_ == Ds41ActQuant::Reference);

    const std::string p = "blk." + std::to_string(layer) + ".";
    const auto wkv = load_tensor_f32(p + "engram_kv.weight");
    const auto egate = load_tensor_f32(p + "engram_gate.weight");
    std::vector<float> kv(T * (hc + 1) * H);
    matmul_nt(e.data(), wkv.data(), T, (hc + 1) * H, in_dim, kv.data());

    const float inv_sqrt_h = 1.0f / std::sqrt(float(H));
    for (size_t t = 0; t < T; ++t) {
        float * ht = h.data() + t * hc * H;
        const float * kvt = kv.data() + t * (hc + 1) * H;
        const float * val = kvt + hc * H;
        for (size_t s = 0; s < hc; ++s) {
            float * hs = ht + s * H;
            const float * ks = kvt + s * H;
            const float * wg = egate.data() + s * H;
            double sh = 0.0, sk = 0.0, dot = 0.0;
            for (size_t d = 0; d < H; ++d) {
                sh += double(hs[d]) * double(hs[d]);
                sk += double(ks[d]) * double(ks[d]);
                dot += double(hs[d]) * double(wg[d]) * double(ks[d]);
            }
            const double rstd = (1.0 / std::sqrt(sh / double(H) + double(cfg_.rms_eps))) *
                                (1.0 / std::sqrt(sk / double(H) + double(cfg_.rms_eps)));
            const float dval = float(dot * rstd * double(inv_sqrt_h));
            const float gate = moe_sigmoid(std::copysign(std::sqrt(std::max(std::fabs(dval), 1e-6f)), dval));
            for (size_t d = 0; d < H; ++d) hs[d] += gate * val[d];
        }
    }
}

void Ds41CpuRef::apply_moe(int layer, const float * x, size_t T, std::vector<float> & y) const {
    const size_t H = static_cast<size_t>(cfg_.hidden);
    const size_t E = static_cast<size_t>(cfg_.n_experts);
    const size_t F = static_cast<size_t>(cfg_.ff_exp);
    const float lim_exp = cfg_.swiglu_clamp_exp[static_cast<size_t>(layer)];
    const float lim_sh = cfg_.swiglu_clamp_shexp[static_cast<size_t>(layer)];
    const std::string p = "blk." + std::to_string(layer) + ".";

    const auto gw = load_tensor_f32(p + "ffn_gate_inp.weight");
    const auto gb = load_tensor_f32(p + "exp_probs_b.bias");
    std::vector<float> logits(T * E);
    matmul_nt(x, gw.data(), T, E, H, logits.data());

    MoeConfig mcfg;
    mcfg.n_expert = cfg_.n_experts;
    mcfg.n_expert_used = cfg_.n_experts_used;
    mcfg.gating = MoeGating::SqrtSoftplus;
    mcfg.norm_weights = cfg_.expert_weights_norm && cfg_.n_experts_used > 1;
    mcfg.weight_scale = cfg_.expert_weights_scale;
    mcfg.weight_sum_add_eps = 1e-20f;

    std::vector<std::vector<std::pair<size_t, float>>> by_expert(E);
    for (size_t t = 0; t < T; ++t) {
        const MoeSelection sel = moe_route(mcfg, logits.data() + t * E, gb.data());
        for (size_t k = 0; k < sel.ids.size(); ++k) {
            const float w = cfg_.expert_weights_scale == 0.0f ? 0.0f : sel.weights[k];
            by_expert[static_cast<size_t>(sel.ids[k])].emplace_back(t, w);
        }
    }

    y.assign(T * H, 0.0f);
    std::vector<float> gx, ux, act, dy;
    for (size_t e = 0; e < E; ++e) {
        const auto & list = by_expert[e];
        if (list.empty()) continue;
        const auto wg = load_expert_f32(p + "ffn_gate_exps.weight", int(e));
        const auto wu = load_expert_f32(p + "ffn_up_exps.weight", int(e));
        const auto wd = load_expert_f32(p + "ffn_down_exps.weight", int(e));
        const size_t m = list.size();
        std::vector<float> xs(m * H);
        for (size_t i = 0; i < m; ++i) std::memcpy(xs.data() + i * H, x + list[i].first * H, H * sizeof(float));
        gx.resize(m * F); ux.resize(m * F); act.resize(m * F); dy.resize(m * H);
        matmul_nt(xs.data(), wg.data(), m, F, H, gx.data());
        matmul_nt(xs.data(), wu.data(), m, F, H, ux.data());
        for (size_t i = 0; i < m; ++i) {
            apply_swiglu_clamp(gx.data() + i * F, ux.data() + i * F, F, lim_exp, list[i].second, act.data() + i * F);
        }
        matmul_nt(act.data(), wd.data(), m, H, F, dy.data());
        for (size_t i = 0; i < m; ++i) {
            float * yt = y.data() + list[i].first * H;
            const float * dyt = dy.data() + i * H;
            for (size_t d = 0; d < H; ++d) yt[d] += dyt[d];
        }
    }

    if (cfg_.n_expert_shared > 0) {
        const size_t Fsh = F * static_cast<size_t>(cfg_.n_expert_shared);
        const auto wg = load_tensor_f32(p + "ffn_gate_shexp.weight");
        const auto wu = load_tensor_f32(p + "ffn_up_shexp.weight");
        const auto wd = load_tensor_f32(p + "ffn_down_shexp.weight");
        gx.resize(T * Fsh); ux.resize(T * Fsh); act.resize(T * Fsh); dy.resize(T * H);
        matmul_nt(x, wg.data(), T, Fsh, H, gx.data());
        matmul_nt(x, wu.data(), T, Fsh, H, ux.data());
        apply_swiglu_clamp(gx.data(), ux.data(), T * Fsh, lim_sh, 1.0f, act.data());
        matmul_nt(act.data(), wd.data(), T, H, Fsh, dy.data());
        for (size_t i = 0; i < y.size(); ++i) y[i] += dy[i];
    }
}

std::vector<float> Ds41CpuRef::apply_final_head(const float * h, const float * pre, size_t T) const {
    const size_t H = static_cast<size_t>(cfg_.hidden);
    const size_t V = static_cast<size_t>(cfg_.vocab);
    std::vector<float> x(T * H);
    hc_pre(h, pre, T, x.data());
    rms_norm_inplace(x.data(), load_tensor_f32("output_norm.weight").data(), T, H, cfg_.rms_eps);
    const auto head = load_tensor_f32("output.weight");
    std::vector<float> out_logits(T * V);
    matmul_nt(x.data(), head.data(), T, V, H, out_logits.data());
    return out_logits;
}

std::vector<float> Ds41CpuRef::step(int32_t token) {
    if (corrupted_) {
        throw std::runtime_error("ds41_cpu_ref: incremental state invalidated by a previous error; call reset()");
    }
    const int t_pos = pos_;
    const size_t H = static_cast<size_t>(cfg_.hidden);
    const size_t hc = static_cast<size_t>(cfg_.hc_mult);
    const size_t nh = static_cast<size_t>(cfg_.n_heads);
    const size_t D = static_cast<size_t>(cfg_.head_dim);
    const size_t rd = static_cast<size_t>(cfg_.rope_dim);
    const size_t idx_d = static_cast<size_t>(cfg_.indexer_head_dim);
    const size_t win = static_cast<size_t>(cfg_.sliding_window);
    const size_t write_slot = static_cast<size_t>(t_pos) % win;
    const size_t win_count = std::min(static_cast<size_t>(t_pos) + 1, win);
    const size_t ring_start = win_count < win ? 0 : (write_slot + 1) % win;
    const float attn_scale = 1.0f / std::sqrt(float(D));

    std::vector<int64_t> step_hashes;
    if (!cfg_.engram_layers.empty()) ds41_engram_hash_step(cfg_, token, token_history_, step_hashes);

    const auto emb = load_embed_rows({token});
    std::vector<float> h(hc * H), h_next(hc * H);
    for (size_t s = 0; s < hc; ++s) std::memcpy(h.data() + s * H, emb.data(), H * sizeof(float));
    std::vector<float> pre(hc, 0.0f), post, comb, x_norm, qr, q, kv, attn_out;
    pre[0] = 1.0f;

    std::vector<int> last_topk;
    std::vector<uint8_t> last_cand_blk;

    corrupted_ = true;
    for (int l = 0; l < cfg_.n_layer; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const int e_idx = cfg_.engram_index(l);
        if (e_idx >= 0) {
            apply_engram(l, step_hashes.data() + static_cast<size_t>(e_idx) * static_cast<size_t>(cfg_.engram_cols), 1, h);
        }

        prep_mhc_sublayer(l, "attn", h.data(), 1, pre, post, comb, x_norm);

        const int ratio = cfg_.compress_ratios[static_cast<size_t>(l)];
        const auto & freqs = ratio ? freqs_comp_ : freqs_win_;
        proj_q_kv(l, x_norm.data(), 1, t_pos, freqs, qr, q, kv);

        auto & st = inc_layers_[static_cast<size_t>(l)];
        std::memcpy(st.swa_ring.data() + write_slot * D, kv.data(), D * sizeof(float));

        const int kv_src = cfg_.kv_src_of[static_cast<size_t>(l)];
        if (ratio > 0) {
            if (cfg_.is_kv_source(l)) {
                std::vector<float> latent;
                int comp_pos = -1;
                if (ratio == 1) {
                    latent.resize(D);
                    matmul_nt(x_norm.data(), load_tensor_f32(p + "attn_compressor_kv.weight").data(), 1, D, H, latent.data());
                    comp_pos = t_pos;
                } else {
                    std::vector<float> kvc(D), sc(D);
                    matmul_nt(x_norm.data(), load_tensor_f32(p + "attn_compressor_kv.weight").data(), 1, D, H, kvc.data());
                    matmul_nt(x_norm.data(), load_tensor_f32(p + "attn_compressor_gate.weight").data(), 1, D, H, sc.data());
                    if ((t_pos & 1) == 0) {
                        st.pending_kvc = std::move(kvc);
                        st.pending_sc = std::move(sc);
                    } else {
                        latent.resize(D);
                        compress_pair(st.pending_kvc.data(), st.pending_sc.data(), kvc.data(), sc.data(), D, latent.data());
                        comp_pos = t_pos - 1;
                    }
                }
                if (!latent.empty()) {
                    std::vector<float> ik_row, ckv_row;
                    finalize_compressed_kv(l, latent, 1, comp_pos, ratio, freqs, ik_row, ckv_row);
                    st.ik.insert(st.ik.end(), ik_row.begin(), ik_row.end());
                    st.ckv.insert(st.ckv.end(), ckv_row.begin(), ckv_row.end());
                }
            }
            if (cfg_.is_topk_source(l)) {
                const auto & src_st = inc_layers_[static_cast<size_t>(kv_src)];
                const size_t valid_len = src_st.ik.size() / idx_d;
                if (valid_len == 0) {
                    last_topk.clear();
                    if (l == cfg_.candidate_source_layer) last_cand_blk.clear();
                } else {
                    std::vector<float> iq, iw;
                    proj_indexer_q_w(l, x_norm.data(), qr.data(), 1, t_pos, freqs, iq, iw);
                    last_topk = select_compressed_topk(l, iq.data(), iw.data(), src_st.ik.data(), valid_len, last_cand_blk);
                }
            }
        }

        const auto sinks = load_tensor_f32(p + "attn_sinks.weight");
        std::vector<float> o(nh * D);
        static const std::vector<int> kEmptyIdx;
        const float * ckv_ptr = (kv_src >= 0 && !inc_layers_[static_cast<size_t>(kv_src)].ckv.empty())
                                    ? inc_layers_[static_cast<size_t>(kv_src)].ckv.data()
                                    : nullptr;
        attend_one_token(q.data(), nh, D, attn_scale, sinks.data(), win_count,
                         [&](size_t i) { return st.swa_ring.data() + ((ring_start + i) % win) * D; },
                         ckv_ptr, ratio > 0 ? last_topk : kEmptyIdx, o.data());
        for (size_t head = 0; head < nh; ++head) apply_rope_tail(o.data() + head * D, D, rd, t_pos, freqs, true);

        proj_output_lora(l, o.data(), 1, attn_out);
        hc_post(attn_out.data(), h.data(), post.data(), comb.data(), 1, h_next.data());
        h.swap(h_next);

        run_ffn_sublayer(l, 1, h, h_next, pre, post, comb, x_norm);
    }

    auto out_logits = apply_final_head(h.data(), pre.data(), 1);
    if (!cfg_.engram_layers.empty() && cfg_.engram_ngram_size > 1) {
        const size_t keep = static_cast<size_t>(cfg_.engram_ngram_size - 1);
        if (token_history_.size() == keep) token_history_.erase(token_history_.begin());
        token_history_.push_back(token);
    }
    ++pos_;
    corrupted_ = false;
    return out_logits;
}

std::vector<float> Ds41CpuRef::forward_sequence(const std::vector<int32_t> & tokens) {
    const size_t T = tokens.size();
    if (T == 0) return {};
    const size_t H = static_cast<size_t>(cfg_.hidden);
    const size_t hc = static_cast<size_t>(cfg_.hc_mult);
    const size_t nh = static_cast<size_t>(cfg_.n_heads);
    const size_t D = static_cast<size_t>(cfg_.head_dim);
    const size_t rd = static_cast<size_t>(cfg_.rope_dim);
    const size_t idx_h = static_cast<size_t>(cfg_.indexer_heads);
    const size_t idx_d = static_cast<size_t>(cfg_.indexer_head_dim);
    const size_t win = static_cast<size_t>(cfg_.sliding_window);
    const float attn_scale = 1.0f / std::sqrt(float(D));

    const auto seq_hashes = ds41_engram_hash_sequence(cfg_, tokens);
    const auto emb = load_embed_rows(tokens);

    std::vector<float> h(T * hc * H), h_next(T * hc * H);
    for (size_t t = 0; t < T; ++t) {
        for (size_t s = 0; s < hc; ++s) {
            std::memcpy(h.data() + (t * hc + s) * H, emb.data() + t * H, H * sizeof(float));
        }
    }
    std::vector<float> pre(T * hc, 0.0f), post, comb, x_norm, qr, q, kv, attn_out;
    for (size_t t = 0; t < T; ++t) pre[t * hc] = 1.0f;

    std::vector<float> shared_ckv, shared_ik;
    std::vector<std::vector<int>> shared_topk(T);
    std::vector<std::vector<uint8_t>> shared_cand_blk(T);

    for (int l = 0; l < cfg_.n_layer; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const int e_idx = cfg_.engram_index(l);
        if (e_idx >= 0) {
            const size_t e_cols = static_cast<size_t>(cfg_.engram_cols);
            apply_engram(l, seq_hashes.data() + static_cast<size_t>(e_idx) * T * e_cols, T, h);
        }

        prep_mhc_sublayer(l, "attn", h.data(), T, pre, post, comb, x_norm);

        const int ratio = cfg_.compress_ratios[static_cast<size_t>(l)];
        const auto & freqs = ratio ? freqs_comp_ : freqs_win_;
        proj_q_kv(l, x_norm.data(), T, 0, freqs, qr, q, kv);

        if (ratio > 0) {
            const size_t clen = T / static_cast<size_t>(ratio);
            if (cfg_.is_kv_source(l)) {
                shared_ckv.clear();
                shared_ik.clear();
                if (clen > 0) {
                    std::vector<float> latent(clen * D);
                    if (ratio == 1) {
                        matmul_nt(x_norm.data(), load_tensor_f32(p + "attn_compressor_kv.weight").data(), T, D, H, latent.data());
                    } else {
                        const size_t cut = clen * 2;
                        std::vector<float> kvc(cut * D), sc(cut * D);
                        matmul_nt(x_norm.data(), load_tensor_f32(p + "attn_compressor_kv.weight").data(), cut, D, H, kvc.data());
                        matmul_nt(x_norm.data(), load_tensor_f32(p + "attn_compressor_gate.weight").data(), cut, D, H, sc.data());
                        for (size_t b = 0; b < clen; ++b) {
                            compress_pair(kvc.data() + (2 * b) * D, sc.data() + (2 * b) * D,
                                          kvc.data() + (2 * b + 1) * D, sc.data() + (2 * b + 1) * D,
                                          D, latent.data() + b * D);
                        }
                    }
                    finalize_compressed_kv(l, latent, clen, 0, ratio, freqs, shared_ik, shared_ckv);
                }
            }
            if (cfg_.is_topk_source(l)) {
                for (size_t t = 0; t < T; ++t) shared_topk[t].clear();
                if (clen > 0) {
                    std::vector<float> iq, iw;
                    proj_indexer_q_w(l, x_norm.data(), qr.data(), T, 0, freqs, iq, iw);
                    for (size_t t = 0; t < T; ++t) {
                        const size_t valid_len = (t + 1) / static_cast<size_t>(ratio);
                        shared_topk[t] = select_compressed_topk(l, iq.data() + t * idx_h * idx_d,
                                                                iw.data() + t * idx_h, shared_ik.data(),
                                                                valid_len, shared_cand_blk[t]);
                    }
                }
            }
        }

        const auto sinks = load_tensor_f32(p + "attn_sinks.weight");
        std::vector<float> o(T * nh * D);
        static const std::vector<int> kEmptyIdx;
        for (size_t t = 0; t < T; ++t) {
            const size_t swa_start = t + 1 > win ? t + 1 - win : 0;
            const size_t n_swa = t + 1 - swa_start;
            attend_one_token(q.data() + t * nh * D, nh, D, attn_scale, sinks.data(), n_swa,
                             [&](size_t i) { return kv.data() + (swa_start + i) * D; },
                             shared_ckv.empty() ? nullptr : shared_ckv.data(),
                             ratio > 0 ? shared_topk[t] : kEmptyIdx, o.data() + t * nh * D);
            for (size_t head = 0; head < nh; ++head) {
                apply_rope_tail(o.data() + (t * nh + head) * D, D, rd, int(t), freqs, true);
            }
        }

        proj_output_lora(l, o.data(), T, attn_out);
        hc_post(attn_out.data(), h.data(), post.data(), comb.data(), T, h_next.data());
        h.swap(h_next);

        run_ffn_sublayer(l, T, h, h_next, pre, post, comb, x_norm);
    }

    return apply_final_head(h.data(), pre.data(), T);
}

}  // namespace tqllm
