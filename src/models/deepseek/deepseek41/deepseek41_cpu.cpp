#include "deepseek41_cpu.hpp"
#include "deepseek41_engram.hpp"
#include "dequant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace tqllm {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline float sigmoid_f(float x) {
    return x >= 0.0f ? 1.0f / (1.0f + std::exp(-x)) : std::exp(x) / (1.0f + std::exp(x));
}

inline float softplus_f(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

inline float silu_f(float x) {
    return x * sigmoid_f(x);
}

void rms_norm_f32(const float * x, const float * w, uint32_t n, float eps, float * out) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        ss += double(x[i]) * double(x[i]);
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(ss / double(n) + double(eps)));
    for (uint32_t i = 0; i < n; ++i) {
        out[i] = x[i] * inv * w[i];
    }
}

void matvec_f32(const float * w, const float * x, uint32_t rows, uint32_t cols, float * y) {
    for (uint32_t r = 0; r < rows; ++r) {
        const float * row = w + size_t(r) * cols;
        double acc = 0.0;
        for (uint32_t c = 0; c < cols; ++c) {
            acc += double(row[c]) * double(x[c]);
        }
        y[r] = static_cast<float>(acc);
    }
}

void matvec_gguf(const MappedGguf & map, const GgufTensor & t, const float * x, uint32_t rows, uint32_t cols, float * y,
                 std::vector<float> & scratch) {
    const auto bytes = map.view(t);
    uint64_t blk_el = 0, blk_b = 0;
    if (!gguf_block_layout(t.type, blk_el, blk_b) || (cols % blk_el) != 0) {
        throw std::runtime_error("deepseek41_cpu: unsupported tensor layout");
    }
    const size_t row_bytes = (size_t(cols) / size_t(blk_el)) * size_t(blk_b);
    scratch.resize(cols);
    for (uint32_t r = 0; r < rows; ++r) {
        dequantize_host(t.type, bytes.data + size_t(r) * row_bytes, scratch.data(), cols);
        double acc = 0.0;
        for (uint32_t c = 0; c < cols; ++c) {
            acc += double(scratch[c]) * double(x[c]);
        }
        y[r] = static_cast<float>(acc);
    }
}

void matvec_expert(const MappedGguf & map, const std::string & tname, const GgufTensor & t, uint32_t expert_id,
                   const float * x, uint32_t rows, uint32_t cols, float * y, std::vector<float> & scratch) {
    const auto ex = map.expert(tname, expert_id);
    uint64_t blk_el = 0, blk_b = 0;
    if (!gguf_block_layout(t.type, blk_el, blk_b) || (cols % blk_el) != 0) {
        throw std::runtime_error("deepseek41_cpu: unsupported expert tensor layout " + tname);
    }
    const size_t row_bytes = (size_t(cols) / size_t(blk_el)) * size_t(blk_b);
    scratch.resize(cols);
    for (uint32_t r = 0; r < rows; ++r) {
        dequantize_host(t.type, ex.data + size_t(r) * row_bytes, scratch.data(), cols);
        double acc = 0.0;
        for (uint32_t c = 0; c < cols; ++c) {
            acc += double(scratch[c]) * double(x[c]);
        }
        y[r] = static_cast<float>(acc);
    }
}

}  // namespace

void deepseek41_precompute_yarn_freqs(uint32_t rope_dim, uint32_t seq_len, uint32_t orig_seq_len, float theta,
                                      float factor, float beta_fast, float beta_slow, std::vector<float> & cos_out,
                                      std::vector<float> & sin_out) {
    const uint32_t half = rope_dim / 2;
    std::vector<float> inv_freq(half, 0.0f);
    for (uint32_t i = 0; i < half; ++i) {
        inv_freq[i] = static_cast<float>(1.0 / std::pow(double(theta), double(2 * i) / double(rope_dim)));
    }
    if (orig_seq_len > 0) {
        auto corrected_dim = [&](float rot) {
            return double(rope_dim) * std::log(double(orig_seq_len) / (double(rot) * 2.0 * kPi)) /
                   (2.0 * std::log(double(theta)));
        };
        const int low = std::max<int>(static_cast<int>(std::floor(corrected_dim(beta_fast))), 0);
        const int high = std::min<int>(static_cast<int>(std::ceil(corrected_dim(beta_slow))), int(rope_dim) - 1);
        const float denom = std::max(float(high - low), 1e-3f);
        for (uint32_t i = 0; i < half; ++i) {
            const float ramp = std::clamp((float(i) - float(low)) / denom, 0.0f, 1.0f);
            const float smooth = 1.0f - ramp;
            inv_freq[i] = inv_freq[i] / factor * (1.0f - smooth) + inv_freq[i] * smooth;
        }
    }
    cos_out.resize(size_t(seq_len) * half);
    sin_out.resize(size_t(seq_len) * half);
    for (uint32_t p = 0; p < seq_len; ++p) {
        for (uint32_t i = 0; i < half; ++i) {
            const double ang = double(p) * double(inv_freq[i]);
            cos_out[size_t(p) * half + i] = static_cast<float>(std::cos(ang));
            sin_out[size_t(p) * half + i] = static_cast<float>(std::sin(ang));
        }
    }
}

void deepseek41_apply_interleaved_rope(float * vec, uint32_t full_dim, uint32_t rope_dim, const float * cos_row,
                                       const float * sin_row, bool inverse) {
    const uint32_t off = full_dim - rope_dim;
    const uint32_t half = rope_dim / 2;
    const float sgn = inverse ? -1.0f : 1.0f;
    for (uint32_t i = 0; i < half; ++i) {
        const float re = vec[off + 2 * i];
        const float im = vec[off + 2 * i + 1];
        const float c = cos_row[i];
        const float s = sgn * sin_row[i];
        vec[off + 2 * i] = re * c - im * s;
        vec[off + 2 * i + 1] = re * s + im * c;
    }
}

void deepseek41_hc_sinkhorn(const float * mixes, const float * scale, const float * base, uint32_t hc, uint32_t iters,
                            float eps, float * pre_out, float * post_out, float * comb_out) {
    for (uint32_t j = 0; j < hc; ++j) {
        pre_out[j] = sigmoid_f(mixes[j] * scale[0] + base[j]) + eps;
        post_out[j] = 2.0f * sigmoid_f(mixes[hc + j] * scale[1] + base[hc + j]);
    }
    for (uint32_t r = 0; r < hc; ++r) {
        float mx = -std::numeric_limits<float>::infinity();
        for (uint32_t c = 0; c < hc; ++c) {
            const float v = mixes[2 * hc + r * hc + c] * scale[2] + base[2 * hc + r * hc + c];
            comb_out[r * hc + c] = v;
            if (v > mx) mx = v;
        }
        float rsum = 0.0f;
        for (uint32_t c = 0; c < hc; ++c) {
            comb_out[r * hc + c] = std::exp(comb_out[r * hc + c] - mx);
            rsum += comb_out[r * hc + c];
        }
        for (uint32_t c = 0; c < hc; ++c) {
            comb_out[r * hc + c] = comb_out[r * hc + c] / rsum + eps;
        }
    }
    // First col-norm, then (iters - 1) alternating row/col norms.
    auto col_norm = [&]() {
        for (uint32_t c = 0; c < hc; ++c) {
            float csum = 0.0f;
            for (uint32_t r = 0; r < hc; ++r) csum += comb_out[r * hc + c];
            const float inv = 1.0f / (csum + eps);
            for (uint32_t r = 0; r < hc; ++r) comb_out[r * hc + c] *= inv;
        }
    };
    auto row_norm = [&]() {
        for (uint32_t r = 0; r < hc; ++r) {
            float rsum = 0.0f;
            for (uint32_t c = 0; c < hc; ++c) rsum += comb_out[r * hc + c];
            const float inv = 1.0f / (rsum + eps);
            for (uint32_t c = 0; c < hc; ++c) comb_out[r * hc + c] *= inv;
        }
    };
    col_norm();
    for (uint32_t it = 1; it < iters; ++it) {
        row_norm();
        col_norm();
    }
}

void deepseek41_route_sqrtsoftplus(const float * logits, const float * bias, uint32_t n_exp, uint32_t k, bool norm,
                                   float scale, int32_t * ids_out, float * weights_out) {
    std::vector<float> scores(n_exp);
    std::vector<uint32_t> order(n_exp);
    for (uint32_t e = 0; e < n_exp; ++e) {
        scores[e] = std::sqrt(softplus_f(logits[e]));
        order[e] = e;
    }
    std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](uint32_t a, uint32_t b) {
        const float sa = scores[a] + (bias ? bias[a] : 0.0f);
        const float sb = scores[b] + (bias ? bias[b] : 0.0f);
        return sa != sb ? sa > sb : a < b;
    });
    float sum = 0.0f;
    for (uint32_t i = 0; i < k; ++i) {
        ids_out[i] = static_cast<int32_t>(order[i]);
        weights_out[i] = scores[order[i]];
        sum += weights_out[i];
    }
    for (uint32_t i = 0; i < k; ++i) {
        if (norm && k > 1) {
            weights_out[i] /= (sum + 1e-20f);
        }
        weights_out[i] *= scale;
    }
}

struct DeepSeek41Cpu::Impl {
    GgufFile meta;
    // Per-layer cached F32 vectors for small norms & biases
    struct LayerCache {
        std::vector<float> attn_norm, ffn_norm, q_a_norm, kv_a_norm, attn_sinks;
        std::vector<float> hc_attn_base, hc_attn_scale, hc_ffn_base, hc_ffn_scale;
        std::vector<float> comp_norm, idx_k_norm, exp_probs_b, engram_gate;
        // Runtime KV / Compressor / Indexer state
        std::vector<float> win_kv;        // [win, key_length]
        std::vector<float> comp_kv_state; // [ratio, key_length]
        std::vector<float> comp_sc_state; // [ratio, key_length]
        std::vector<float> compress_kv;   // dynamic [len * key_length]
        std::vector<float> idx_k_cache;   // dynamic [len * indexer_key_length]
        std::vector<uint8_t> cand_mask;   // [len] from candidate_source_layer
        std::vector<int32_t> topk_idxs;   // cached from index_source_layer
    };
    std::vector<LayerCache> layers;
    std::vector<float> output_norm;
    std::vector<float> cos_base, sin_base, cos_yarn, sin_yarn;
    uint32_t rope_table_len = 0;
    const MappedGguf * ple_map = nullptr;

    const GgufTensor & tensor(const std::string & n) const {
        const auto it = meta.tensors.find(n);
        if (it == meta.tensors.end()) throw std::runtime_error("deepseek41_cpu: missing tensor " + n);
        return it->second;
    }

    const MappedGguf & map_for(const std::string & n, const std::map<std::string, const MappedGguf *> & map_of) const {
        const auto & t = tensor(n);
        return *map_of.at(t.file.empty() ? meta.path : t.file);
    }

    std::vector<float> load_f32(const std::string & n, const std::map<std::string, const MappedGguf *> & map_of) const {
        const auto & t = tensor(n);
        uint64_t ne = 1;
        for (auto d : t.ne) ne *= d;
        std::vector<float> v(size_t(ne), 0.0f);
        dequantize_host(t.type, map_for(n, map_of).view(t).data, v.data(), int64_t(ne));
        return v;
    }

    void ensure_rope(const DeepSeek41Config & cfg, uint32_t need_pos) {
        if (need_pos < rope_table_len) return;
        uint32_t new_len = std::max<uint32_t>(256, rope_table_len ? rope_table_len * 2 : 256);
        while (new_len <= need_pos) new_len *= 2;
        deepseek41_precompute_yarn_freqs(cfg.rope_dim, new_len, 0, cfg.rope_theta, 1.0f, 1.0f, 1.0f, cos_base, sin_base);
        deepseek41_precompute_yarn_freqs(cfg.rope_dim, new_len, cfg.rope_orig_ctx, cfg.compress_rope_theta,
                                         cfg.rope_yarn_factor, cfg.rope_yarn_beta_fast, cfg.rope_yarn_beta_slow,
                                         cos_yarn, sin_yarn);
        rope_table_len = new_len;
    }
};

DeepSeek41Cpu::DeepSeek41Cpu(const std::string & path) : impl_(std::make_unique<Impl>()) {
    impl_->meta = gguf_open(path);
    cfg_ = deepseek41_validate_gguf(impl_->meta);

    for (const auto & [name, t] : impl_->meta.tensors) {
        const std::string f = t.file.empty() ? impl_->meta.path : t.file;
        if (!map_of_.count(f)) {
            maps_.push_back(std::make_unique<MappedGguf>(f));
            map_of_[f] = maps_.back().get();
        }
    }
    if (cfg_.has_engram()) {
        const auto & ple_t = impl_->tensor("per_layer_token_embd.weight");
        const auto * pm = map_of_.at(ple_t.file.empty() ? impl_->meta.path : ple_t.file);
        pm->advise_random("per_layer_token_embd.weight");
        impl_->ple_map = pm;
    }

    impl_->output_norm = impl_->load_f32("output_norm.weight", map_of_);
    impl_->layers.resize(cfg_.block_count);
    for (uint32_t l = 0; l < cfg_.block_count; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto & lc = impl_->layers[l];
        lc.attn_norm = impl_->load_f32(p + "attn_norm.weight", map_of_);
        lc.ffn_norm = impl_->load_f32(p + "ffn_norm.weight", map_of_);
        lc.q_a_norm = impl_->load_f32(p + "attn_q_a_norm.weight", map_of_);
        lc.kv_a_norm = impl_->load_f32(p + "attn_kv_a_norm.weight", map_of_);
        lc.attn_sinks = impl_->load_f32(p + "attn_sinks.weight", map_of_);
        lc.hc_attn_base = impl_->load_f32(p + "hc_attn_base.weight", map_of_);
        lc.hc_attn_scale = impl_->load_f32(p + "hc_attn_scale.weight", map_of_);
        lc.hc_ffn_base = impl_->load_f32(p + "hc_ffn_base.weight", map_of_);
        lc.hc_ffn_scale = impl_->load_f32(p + "hc_ffn_scale.weight", map_of_);
        lc.exp_probs_b = impl_->load_f32(p + "exp_probs_b.bias", map_of_);
        if (cfg_.is_kv_source[l]) {
            lc.comp_norm = impl_->load_f32(p + "attn_compressor_norm.weight", map_of_);
            lc.idx_k_norm = impl_->load_f32(p + "indexer.k_norm.weight", map_of_);
        }
        if (cfg_.layer_engram_index[l] >= 0) {
            lc.engram_gate = impl_->load_f32(p + "engram_gate.weight", map_of_);
        }
        lc.win_kv.assign(size_t(cfg_.sliding_window) * cfg_.key_length, 0.0f);
        if (cfg_.is_kv_source[l] && cfg_.compress_ratios[l] > 1) {
            lc.comp_kv_state.assign(size_t(cfg_.compress_ratios[l]) * cfg_.key_length, 0.0f);
            lc.comp_sc_state.assign(size_t(cfg_.compress_ratios[l]) * cfg_.key_length,
                                    -std::numeric_limits<float>::infinity());
        }
    }
    impl_->ensure_rope(cfg_, 64);
}

DeepSeek41Cpu::~DeepSeek41Cpu() = default;

void DeepSeek41Cpu::reset() {
    history_.clear();
    for (auto & lc : impl_->layers) {
        std::fill(lc.win_kv.begin(), lc.win_kv.end(), 0.0f);
        std::fill(lc.comp_kv_state.begin(), lc.comp_kv_state.end(), 0.0f);
        std::fill(lc.comp_sc_state.begin(), lc.comp_sc_state.end(), -std::numeric_limits<float>::infinity());
        lc.compress_kv.clear();
        lc.idx_k_cache.clear();
        lc.cand_mask.clear();
        lc.topk_idxs.clear();
    }
}

std::vector<float> DeepSeek41Cpu::step(uint32_t token_id, bool compute_logits,
                                       std::function<void(const std::string &, const float *, size_t)> trace) {
    if (token_id >= cfg_.vocab_size) {
        throw std::out_of_range("deepseek41_cpu: token_id out of range");
    }
    const uint32_t pos = static_cast<uint32_t>(history_.size());
    history_.push_back(token_id);
    impl_->ensure_rope(cfg_, pos + 1);

    const uint32_t H = cfg_.embedding_length;
    const uint32_t hc = cfg_.hc_streams;
    const uint32_t mix_hc = (2 + hc) * hc;
    const uint32_t rope_half = cfg_.rope_dim / 2;

    std::vector<float> scratch;
    // Embed lookup -> expand to hc copies
    std::vector<float> embed(H, 0.0f);
    {
        const auto & et = impl_->tensor("token_embd.weight");
        uint64_t blk_el = 0, blk_b = 0;
        gguf_block_layout(et.type, blk_el, blk_b);
        const size_t row_bytes = (size_t(H) / size_t(blk_el)) * size_t(blk_b);
        const auto bytes = impl_->map_for("token_embd.weight", map_of_).view(et);
        dequantize_host(et.type, bytes.data + size_t(token_id) * row_bytes, embed.data(), H);
    }
    if (trace) trace("embed", embed.data(), embed.size());

    std::vector<float> h(size_t(hc) * H, 0.0f);
    for (uint32_t c = 0; c < hc; ++c) {
        std::memcpy(h.data() + size_t(c) * H, embed.data(), size_t(H) * sizeof(float));
    }
    std::vector<float> pre_mix(hc, 0.0f);
    pre_mix[0] = 1.0f;

    std::vector<float> mixes(mix_hc), hc_pre_w(hc), hc_post_w(hc), hc_comb(size_t(hc) * hc);
    std::vector<float> x(H), x_norm(H), qr(cfg_.q_lora_rank);
    std::vector<float> q(size_t(cfg_.head_count) * cfg_.key_length);
    std::vector<float> kv_cur(cfg_.key_length);
    std::vector<float> o(size_t(cfg_.head_count) * cfg_.key_length);
    std::vector<float> o_lora(size_t(cfg_.o_group_count) * cfg_.o_lora_rank);
    std::vector<float> sub_out(H), router_logits(cfg_.expert_count);
    std::vector<float> exp_gate(cfg_.expert_ff), exp_up(cfg_.expert_ff), exp_down(H);
    std::vector<float> sh_gate(cfg_.shared_ff), sh_up(cfg_.shared_ff), sh_down(H);
    std::vector<int32_t> exp_ids(cfg_.expert_used_count);
    std::vector<float> exp_w(cfg_.expert_used_count);

    auto emit = [&](const char * name, uint32_t l, const std::vector<float> & v) {
        if (trace) trace(std::string(name) + "-" + std::to_string(l), v.data(), v.size());
    };

    for (uint32_t l = 0; l < cfg_.block_count; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto & lc = impl_->layers[l];

        // 1. Optional Engram
        if (cfg_.layer_engram_index[l] >= 0) {
            const uint32_t e_idx = static_cast<uint32_t>(cfg_.layer_engram_index[l]);
            const auto rows = deepseek41_engram_rows(cfg_, e_idx, history_.data(), pos);
            const auto ple = deepseek41_gather_ple(*impl_->ple_map, rows, cfg_.ple_dim);
            std::vector<float> ekv((size_t(hc) + 1) * H, 0.0f);
            matvec_gguf(impl_->map_for(p + "engram_kv.weight", map_of_), impl_->tensor(p + "engram_kv.weight"),
                        ple.data(), (hc + 1) * H, static_cast<uint32_t>(ple.size()), ekv.data(), scratch);
            const float * val = ekv.data() + size_t(hc) * H;
            const float inv_sqrt_h = 1.0f / std::sqrt(float(H));
            for (uint32_t c = 0; c < hc; ++c) {
                const float * hc_ptr = h.data() + size_t(c) * H;
                const float * k_ptr = ekv.data() + size_t(c) * H;
                const float * w_ptr = lc.engram_gate.data() + size_t(c) * H;
                double sh = 0.0, sk = 0.0, dot = 0.0;
                for (uint32_t j = 0; j < H; ++j) {
                    sh += double(hc_ptr[j]) * double(hc_ptr[j]);
                    sk += double(k_ptr[j]) * double(k_ptr[j]);
                    dot += double(hc_ptr[j]) * double(w_ptr[j]) * double(k_ptr[j]);
                }
                const float rstd_h = static_cast<float>(1.0 / std::sqrt(sh / double(H) + double(cfg_.norm_eps)));
                const float rstd_k = static_cast<float>(1.0 / std::sqrt(sk / double(H) + double(cfg_.norm_eps)));
                const float ndot = static_cast<float>(dot) * rstd_h * rstd_k * inv_sqrt_h;
                const float ssqrt = std::copysign(std::sqrt(std::max(std::fabs(ndot), 1e-6f)), ndot);
                const float gate = sigmoid_f(ssqrt);
                float * dst = h.data() + size_t(c) * H;
                for (uint32_t j = 0; j < H; ++j) {
                    dst[j] += gate * val[j];
                }
            }
            emit("engram", l, h);
        }

        // 2. Attention sublayer (delayed pre_mix)
        auto run_hc_mixes = [&](const char * kind) {
            const std::string fn_name = p + "hc_" + kind + "_fn.weight";
            const auto & fn_t = impl_->tensor(fn_name);
            matvec_gguf(impl_->map_for(fn_name, map_of_), fn_t, h.data(), mix_hc, hc * H, mixes.data(), scratch);
            double ss = 0.0;
            for (size_t j = 0; j < h.size(); ++j) ss += double(h[j]) * double(h[j]);
            const float rsqrt = static_cast<float>(1.0 / std::sqrt(ss / double(hc * H) + double(cfg_.norm_eps)));
            for (float & m : mixes) m *= rsqrt;
            const bool is_attn = (kind[0] == 'a');
            const auto & sc = is_attn ? lc.hc_attn_scale : lc.hc_ffn_scale;
            const auto & bs = is_attn ? lc.hc_attn_base : lc.hc_ffn_base;
            deepseek41_hc_sinkhorn(mixes.data(), sc.data(), bs.data(), hc, cfg_.hc_sinkhorn_iters, cfg_.hc_eps,
                                   hc_pre_w.data(), hc_post_w.data(), hc_comb.data());
        };
        auto run_hc_pre = [&](const std::vector<float> & pm) {
            std::fill(x.begin(), x.end(), 0.0f);
            for (uint32_t s = 0; s < hc; ++s) {
                const float w = pm[s];
                const float * hs = h.data() + size_t(s) * H;
                for (uint32_t j = 0; j < H; ++j) x[j] += w * hs[j];
            }
        };
        auto run_hc_post = [&](const std::vector<float> & f_vec) {
            std::vector<float> h_next(h.size(), 0.0f);
            for (uint32_t d = 0; d < hc; ++d) {
                float * dst = h_next.data() + size_t(d) * H;
                const float pw = hc_post_w[d];
                for (uint32_t j = 0; j < H; ++j) dst[j] = pw * f_vec[j];
                for (uint32_t s = 0; s < hc; ++s) {
                    const float cw = hc_comb[size_t(s) * hc + d];
                    const float * src = h.data() + size_t(s) * H;
                    for (uint32_t j = 0; j < H; ++j) dst[j] += cw * src[j];
                }
            }
            h.swap(h_next);
        };

        run_hc_mixes("attn");
        run_hc_pre(pre_mix);
        rms_norm_f32(x.data(), lc.attn_norm.data(), H, cfg_.norm_eps, x_norm.data());

        // Select RoPE table for this layer
        const uint32_t ratio = cfg_.compress_ratios[l];
        const float * cos_t = (ratio > 0 ? impl_->cos_yarn : impl_->cos_base).data() + size_t(pos) * rope_half;
        const float * sin_t = (ratio > 0 ? impl_->sin_yarn : impl_->sin_base).data() + size_t(pos) * rope_half;

        // Q path
        matvec_gguf(impl_->map_for(p + "attn_q_a.weight", map_of_), impl_->tensor(p + "attn_q_a.weight"),
                    x_norm.data(), cfg_.q_lora_rank, H, qr.data(), scratch);
        rms_norm_f32(qr.data(), lc.q_a_norm.data(), cfg_.q_lora_rank, cfg_.norm_eps, qr.data());
        matvec_gguf(impl_->map_for(p + "attn_q_b.weight", map_of_), impl_->tensor(p + "attn_q_b.weight"),
                    qr.data(), cfg_.head_count * cfg_.key_length, cfg_.q_lora_rank, q.data(), scratch);
        for (uint32_t hd = 0; hd < cfg_.head_count; ++hd) {
            deepseek41_apply_interleaved_rope(q.data() + size_t(hd) * cfg_.key_length, cfg_.key_length,
                                              cfg_.rope_dim, cos_t, sin_t, false);
        }

        // Window KV
        matvec_gguf(impl_->map_for(p + "attn_kv.weight", map_of_), impl_->tensor(p + "attn_kv.weight"),
                    x_norm.data(), cfg_.key_length, H, kv_cur.data(), scratch);
        rms_norm_f32(kv_cur.data(), lc.kv_a_norm.data(), cfg_.key_length, cfg_.norm_eps, kv_cur.data());
        deepseek41_apply_interleaved_rope(kv_cur.data(), cfg_.key_length, cfg_.rope_dim, cos_t, sin_t, false);
        const uint32_t win_slot = pos % cfg_.sliding_window;
        std::memcpy(lc.win_kv.data() + size_t(win_slot) * cfg_.key_length, kv_cur.data(),
                    size_t(cfg_.key_length) * sizeof(float));

        // Compressor + Indexer when ratio > 0
        std::vector<int32_t> comp_idxs;
        if (ratio > 0) {
            const uint32_t compress_len = (pos + 1) / ratio;
            const uint32_t kv_src = static_cast<uint32_t>(cfg_.layer_kv_source[l]);
            auto & kv_src_lc = impl_->layers[kv_src];

            bool have_latent = false;
            std::vector<float> latent(cfg_.key_length);
            if (cfg_.is_kv_source[l]) {
                std::vector<float> ckv(cfg_.key_length);
                matvec_gguf(impl_->map_for(p + "attn_compressor_kv.weight", map_of_),
                            impl_->tensor(p + "attn_compressor_kv.weight"), x_norm.data(), cfg_.key_length, H,
                            ckv.data(), scratch);
                if (ratio == 1) {
                    rms_norm_f32(ckv.data(), lc.comp_norm.data(), cfg_.key_length, cfg_.norm_eps, latent.data());
                    have_latent = true;
                } else {
                    std::vector<float> cgate(cfg_.key_length);
                    matvec_gguf(impl_->map_for(p + "attn_compressor_gate.weight", map_of_),
                                impl_->tensor(p + "attn_compressor_gate.weight"), x_norm.data(), cfg_.key_length, H,
                                cgate.data(), scratch);
                    const uint32_t slot = pos % ratio;
                    std::memcpy(lc.comp_kv_state.data() + size_t(slot) * cfg_.key_length, ckv.data(),
                                size_t(cfg_.key_length) * sizeof(float));
                    std::memcpy(lc.comp_sc_state.data() + size_t(slot) * cfg_.key_length, cgate.data(),
                                size_t(cfg_.key_length) * sizeof(float));
                    if ((pos + 1) % ratio == 0) {
                        std::vector<float> pooled(cfg_.key_length, 0.0f);
                        for (uint32_t d = 0; d < cfg_.key_length; ++d) {
                            float mx = -std::numeric_limits<float>::infinity();
                            for (uint32_t s = 0; s < ratio; ++s) {
                                mx = std::max(mx, lc.comp_sc_state[size_t(s) * cfg_.key_length + d]);
                            }
                            float se = 0.0f;
                            for (uint32_t s = 0; s < ratio; ++s) {
                                se += std::exp(lc.comp_sc_state[size_t(s) * cfg_.key_length + d] - mx);
                            }
                            double acc = 0.0;
                            for (uint32_t s = 0; s < ratio; ++s) {
                                const float w = std::exp(lc.comp_sc_state[size_t(s) * cfg_.key_length + d] - mx) / se;
                                acc += double(w) * double(lc.comp_kv_state[size_t(s) * cfg_.key_length + d]);
                            }
                            pooled[d] = static_cast<float>(acc);
                        }
                        rms_norm_f32(pooled.data(), lc.comp_norm.data(), cfg_.key_length, cfg_.norm_eps, latent.data());
                        have_latent = true;
                    }
                }
            }

            const uint32_t rope_pos = pos + 1 - ratio;
            const float * c_cos = impl_->cos_yarn.data() + size_t(rope_pos) * rope_half;
            const float * c_sin = impl_->sin_yarn.data() + size_t(rope_pos) * rope_half;

            // Indexer key update MUST happen before compressed KV gets RoPE applied in place.
            if (cfg_.is_kv_source[l] && have_latent) {
                std::vector<float> ik(cfg_.indexer_key_length);
                matvec_gguf(impl_->map_for(p + "indexer.attn_k.weight", map_of_),
                            impl_->tensor(p + "indexer.attn_k.weight"), latent.data(), cfg_.indexer_key_length,
                            cfg_.key_length, ik.data(), scratch);
                rms_norm_f32(ik.data(), lc.idx_k_norm.data(), cfg_.indexer_key_length, cfg_.norm_eps, ik.data());
                deepseek41_apply_interleaved_rope(ik.data(), cfg_.indexer_key_length, cfg_.rope_dim, c_cos, c_sin, false);
                lc.idx_k_cache.insert(lc.idx_k_cache.end(), ik.begin(), ik.end());
            }

            if (cfg_.is_index_source[l]) {
                if (compress_len == 0) {
                    lc.topk_idxs.clear();
                } else {
                    std::vector<float> iq(size_t(cfg_.indexer_head_count) * cfg_.indexer_key_length);
                    matvec_gguf(impl_->map_for(p + "indexer.attn_q_b.weight", map_of_),
                                impl_->tensor(p + "indexer.attn_q_b.weight"), qr.data(),
                                cfg_.indexer_head_count * cfg_.indexer_key_length, cfg_.q_lora_rank, iq.data(), scratch);
                    for (uint32_t ih = 0; ih < cfg_.indexer_head_count; ++ih) {
                        deepseek41_apply_interleaved_rope(iq.data() + size_t(ih) * cfg_.indexer_key_length,
                                                          cfg_.indexer_key_length, cfg_.rope_dim, cos_t, sin_t, false);
                    }
                    std::vector<float> iw(cfg_.indexer_head_count);
                    matvec_gguf(impl_->map_for(p + "indexer.proj.weight", map_of_),
                                impl_->tensor(p + "indexer.proj.weight"), x_norm.data(), cfg_.indexer_head_count, H,
                                iw.data(), scratch);
                    const float w_scale = 1.0f / (std::sqrt(float(cfg_.indexer_key_length)) *
                                                  std::sqrt(float(cfg_.indexer_head_count)));
                    for (float & v : iw) v *= w_scale;

                    std::vector<float> idx_scores(compress_len, 0.0f);
                    for (uint32_t t = 0; t < compress_len; ++t) {
                        const float * kptr = kv_src_lc.idx_k_cache.data() + size_t(t) * cfg_.indexer_key_length;
                        double s_acc = 0.0;
                        for (uint32_t ih = 0; ih < cfg_.indexer_head_count; ++ih) {
                            const float * qptr = iq.data() + size_t(ih) * cfg_.indexer_key_length;
                            double dp = 0.0;
                            for (uint32_t d = 0; d < cfg_.indexer_key_length; ++d) {
                                dp += double(qptr[d]) * double(kptr[d]);
                            }
                            if (dp > 0.0) s_acc += dp * double(iw[ih]);
                        }
                        idx_scores[t] = static_cast<float>(s_acc);
                    }

                    if (int32_t(l) == cfg_.candidate_source_layer) {
                        const uint32_t bs = cfg_.candidate_block_size;
                        const uint32_t nblk = (compress_len + bs - 1) / bs;
                        std::vector<float> blk_sc(nblk, -std::numeric_limits<float>::infinity());
                        for (uint32_t t = 0; t < compress_len; ++t) {
                            const uint32_t bi = t / bs;
                            if (idx_scores[t] > blk_sc[bi]) blk_sc[bi] = idx_scores[t];
                        }
                        const uint32_t last_blk = (compress_len - 1) / bs;
                        blk_sc[last_blk] = std::numeric_limits<float>::infinity();
                        const uint32_t keep_blks = std::min(cfg_.candidate_top_k_blocks, nblk);
                        std::vector<uint32_t> border(nblk);
                        std::iota(border.begin(), border.end(), 0);
                        std::partial_sort(border.begin(), border.begin() + keep_blks, border.end(),
                                          [&](uint32_t a, uint32_t b) {
                                              return blk_sc[a] != blk_sc[b] ? blk_sc[a] > blk_sc[b] : a < b;
                                          });
                        lc.cand_mask.assign(compress_len, 0);
                        for (uint32_t i = 0; i < keep_blks; ++i) {
                            if (blk_sc[border[i]] == -std::numeric_limits<float>::infinity()) continue;
                            const uint32_t t0 = border[i] * bs;
                            const uint32_t t1 = std::min(t0 + bs, compress_len);
                            for (uint32_t t = t0; t < t1; ++t) lc.cand_mask[t] = 1;
                        }
                    } else if (cfg_.candidate_source_layer >= 0 && int32_t(l) > cfg_.candidate_source_layer) {
                        const auto & cm = impl_->layers[static_cast<size_t>(cfg_.candidate_source_layer)].cand_mask;
                        for (uint32_t t = 0; t < compress_len; ++t) {
                            if (t >= cm.size() || !cm[t]) idx_scores[t] = -std::numeric_limits<float>::infinity();
                        }
                    }

                    const uint32_t k = std::min(cfg_.indexer_top_k, compress_len);
                    std::vector<uint32_t> ord(compress_len);
                    std::iota(ord.begin(), ord.end(), 0);
                    std::partial_sort(ord.begin(), ord.begin() + k, ord.end(), [&](uint32_t a, uint32_t b) {
                        return idx_scores[a] != idx_scores[b] ? idx_scores[a] > idx_scores[b] : a < b;
                    });
                    std::sort(ord.begin(), ord.begin() + k);
                    lc.topk_idxs.resize(k);
                    for (uint32_t i = 0; i < k; ++i) lc.topk_idxs[i] = static_cast<int32_t>(ord[i]);
                }
            }

            if (cfg_.is_kv_source[l] && have_latent) {
                deepseek41_apply_interleaved_rope(latent.data(), cfg_.key_length, cfg_.rope_dim, c_cos, c_sin, false);
                lc.compress_kv.insert(lc.compress_kv.end(), latent.begin(), latent.end());
            }

            comp_idxs = impl_->layers[static_cast<size_t>(cfg_.layer_index_source[l])].topk_idxs;
        }

        // Gather active K (= V) vectors and run sparse_attn + sink
        std::vector<const float *> kv_ptrs;
        const uint32_t win_start = pos + 1 > cfg_.sliding_window ? pos + 1 - cfg_.sliding_window : 0;
        for (uint32_t t = win_start; t <= pos; ++t) {
            kv_ptrs.push_back(lc.win_kv.data() + size_t(t % cfg_.sliding_window) * cfg_.key_length);
        }
        if (ratio > 0) {
            const auto & kv_src_lc = impl_->layers[static_cast<size_t>(cfg_.layer_kv_source[l])];
            for (int32_t idx : comp_idxs) {
                if (idx >= 0) {
                    kv_ptrs.push_back(kv_src_lc.compress_kv.data() + size_t(idx) * cfg_.key_length);
                }
            }
        }

        const float attn_scale = 1.0f / std::sqrt(float(cfg_.key_length));
        std::fill(o.begin(), o.end(), 0.0f);
        for (uint32_t hd = 0; hd < cfg_.head_count; ++hd) {
            const float * q_ptr = q.data() + size_t(hd) * cfg_.key_length;
            float * o_ptr = o.data() + size_t(hd) * cfg_.key_length;
            float mx = lc.attn_sinks[hd];
            std::vector<float> logits_h(kv_ptrs.size());
            for (size_t k = 0; k < kv_ptrs.size(); ++k) {
                double dp = 0.0;
                const float * kptr = kv_ptrs[k];
                for (uint32_t d = 0; d < cfg_.key_length; ++d) dp += double(q_ptr[d]) * double(kptr[d]);
                logits_h[k] = static_cast<float>(dp) * attn_scale;
                if (logits_h[k] > mx) mx = logits_h[k];
            }
            float sum_e = std::exp(lc.attn_sinks[hd] - mx);
            std::vector<double> acc_o(cfg_.key_length, 0.0);
            for (size_t k = 0; k < kv_ptrs.size(); ++k) {
                const float w = std::exp(logits_h[k] - mx);
                sum_e += w;
                const float * vptr = kv_ptrs[k];
                for (uint32_t d = 0; d < cfg_.key_length; ++d) acc_o[d] += double(w) * double(vptr[d]);
            }
            const float inv = 1.0f / sum_e;
            for (uint32_t d = 0; d < cfg_.key_length; ++d) o_ptr[d] = static_cast<float>(acc_o[d]) * inv;
            // Inverse RoPE before grouped output LoRA
            deepseek41_apply_interleaved_rope(o_ptr, cfg_.key_length, cfg_.rope_dim, cos_t, sin_t, true);
        }

        // Grouped wo_a -> wo_b
        const auto & woa_t = impl_->tensor(p + "attn_output_a.weight");
        const auto woa_bytes = impl_->map_for(p + "attn_output_a.weight", map_of_).view(woa_t);
        const uint32_t o_group_in = (cfg_.head_count / cfg_.o_group_count) * cfg_.key_length;
        uint64_t oa_el = 0, oa_b = 0;
        gguf_block_layout(woa_t.type, oa_el, oa_b);
        const size_t oa_row_bytes = (size_t(o_group_in) / size_t(oa_el)) * size_t(oa_b);
        for (uint32_t g = 0; g < cfg_.o_group_count; ++g) {
            const float * og_in = o.data() + size_t(g) * o_group_in;
            float * og_out = o_lora.data() + size_t(g) * cfg_.o_lora_rank;
            scratch.resize(o_group_in);
            for (uint32_t r = 0; r < cfg_.o_lora_rank; ++r) {
                const size_t global_r = size_t(g) * cfg_.o_lora_rank + r;
                dequantize_host(woa_t.type, woa_bytes.data + global_r * oa_row_bytes, scratch.data(), o_group_in);
                double dp = 0.0;
                for (uint32_t c = 0; c < o_group_in; ++c) dp += double(scratch[c]) * double(og_in[c]);
                og_out[r] = static_cast<float>(dp);
            }
        }
        matvec_gguf(impl_->map_for(p + "attn_output_b.weight", map_of_), impl_->tensor(p + "attn_output_b.weight"),
                    o_lora.data(), H, cfg_.o_group_count * cfg_.o_lora_rank, sub_out.data(), scratch);
        emit("attn", l, sub_out);
        run_hc_post(sub_out);
        emit("hc_attn", l, h);

        // 3. FFN / MoE sublayer (attn_pre was returned by run_hc_mixes("attn") BEFORE run_hc_mixes("ffn") overwrites hc_pre_w!)
        const std::vector<float> attn_pre = hc_pre_w;
        run_hc_mixes("ffn");
        run_hc_pre(attn_pre);
        rms_norm_f32(x.data(), lc.ffn_norm.data(), H, cfg_.norm_eps, x_norm.data());

        matvec_gguf(impl_->map_for(p + "ffn_gate_inp.weight", map_of_), impl_->tensor(p + "ffn_gate_inp.weight"),
                    x_norm.data(), cfg_.expert_count, H, router_logits.data(), scratch);
        deepseek41_route_sqrtsoftplus(router_logits.data(), lc.exp_probs_b.data(), cfg_.expert_count,
                                      cfg_.expert_used_count, cfg_.expert_weights_norm, cfg_.expert_weights_scale,
                                      exp_ids.data(), exp_w.data());

        std::fill(sub_out.begin(), sub_out.end(), 0.0f);
        const float c_exp = cfg_.swiglu_clamp_exp[l];
        const auto & n_ge = p + "ffn_gate_exps.weight";
        const auto & n_ue = p + "ffn_up_exps.weight";
        const auto & n_de = p + "ffn_down_exps.weight";
        const auto & t_ge = impl_->tensor(n_ge);
        const auto & t_ue = impl_->tensor(n_ue);
        const auto & t_de = impl_->tensor(n_de);
        const auto & m_ge = impl_->map_for(n_ge, map_of_);
        const auto & m_ue = impl_->map_for(n_ue, map_of_);
        const auto & m_de = impl_->map_for(n_de, map_of_);

        for (uint32_t k = 0; k < cfg_.expert_used_count; ++k) {
            const uint32_t eid = static_cast<uint32_t>(exp_ids[k]);
            matvec_expert(m_ge, n_ge, t_ge, eid, x_norm.data(), cfg_.expert_ff, H, exp_gate.data(), scratch);
            matvec_expert(m_ue, n_ue, t_ue, eid, x_norm.data(), cfg_.expert_ff, H, exp_up.data(), scratch);
            for (uint32_t j = 0; j < cfg_.expert_ff; ++j) {
                float g = exp_gate[j];
                float u = exp_up[j];
                if (c_exp > 0.0f) {
                    u = std::clamp(u, -c_exp, c_exp);
                    g = std::min(g, c_exp);
                }
                exp_gate[j] = silu_f(g) * u * exp_w[k];
            }
            matvec_expert(m_de, n_de, t_de, eid, exp_gate.data(), H, cfg_.expert_ff, exp_down.data(), scratch);
            for (uint32_t j = 0; j < H; ++j) sub_out[j] += exp_down[j];
        }

        // Shared expert
        const float c_sh = cfg_.swiglu_clamp_shexp[l];
        matvec_gguf(impl_->map_for(p + "ffn_gate_shexp.weight", map_of_), impl_->tensor(p + "ffn_gate_shexp.weight"),
                    x_norm.data(), cfg_.shared_ff, H, sh_gate.data(), scratch);
        matvec_gguf(impl_->map_for(p + "ffn_up_shexp.weight", map_of_), impl_->tensor(p + "ffn_up_shexp.weight"),
                    x_norm.data(), cfg_.shared_ff, H, sh_up.data(), scratch);
        for (uint32_t j = 0; j < cfg_.shared_ff; ++j) {
            float g = sh_gate[j];
            float u = sh_up[j];
            if (c_sh > 0.0f) {
                u = std::clamp(u, -c_sh, c_sh);
                g = std::min(g, c_sh);
            }
            sh_gate[j] = silu_f(g) * u;
        }
        matvec_gguf(impl_->map_for(p + "ffn_down_shexp.weight", map_of_), impl_->tensor(p + "ffn_down_shexp.weight"),
                    sh_gate.data(), H, cfg_.shared_ff, sh_down.data(), scratch);
        for (uint32_t j = 0; j < H; ++j) sub_out[j] += sh_down[j];

        emit("ffn", l, sub_out);
        run_hc_post(sub_out);
        pre_mix = hc_pre_w;
        emit("hc_ffn", l, h);
    }

    // Collapse final stream via delayed pre_mix (NOT mean), apply output_norm and lm_head.
    std::vector<float> h_final(H, 0.0f);
    for (uint32_t s = 0; s < hc; ++s) {
        const float w = pre_mix[s];
        const float * hs = h.data() + size_t(s) * H;
        for (uint32_t j = 0; j < H; ++j) h_final[j] += w * hs[j];
    }
    rms_norm_f32(h_final.data(), impl_->output_norm.data(), H, cfg_.norm_eps, h_final.data());
    if (trace) trace("final_norm", h_final.data(), h_final.size());

    if (!compute_logits) {
        return h_final;
    }
    std::vector<float> logits(cfg_.vocab_size, 0.0f);
    matvec_gguf(impl_->map_for("output.weight", map_of_), impl_->tensor("output.weight"),
                h_final.data(), cfg_.vocab_size, H, logits.data(), scratch);
    return logits;
}

uint32_t DeepSeek41Cpu::greedy_next(uint32_t token_id,
                                    std::function<void(const std::string &, const float *, size_t)> trace) {
    const auto logits = step(token_id, true, std::move(trace));
    const auto it = std::max_element(logits.begin(), logits.end());
    return static_cast<uint32_t>(std::distance(logits.begin(), it));
}

}  // namespace tqllm
