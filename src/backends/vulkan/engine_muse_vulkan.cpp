// Muse-Glimmer-1.5 dense Vulkan engine (src/backends/vulkan/engine_muse_vulkan.cpp):
// - 52-layer hybrid sliding-window RoPE (39 SWA layers, ring KV cache) + global NoPE (13 full-attention layers)
// - Centered pre/post sandwich RMSNorms (f_norm_rms_eps and f_post_norm_eps), QK-norm, sigmoid output gate, SwiGLU,
//   logit_scale + tanh final logit softcapping
// - Native TQT (GGML_TQT = 306, KB=8) and TQT3 (GGML_TQT3 = 308, KB=6) trellis matvec + double-buffered GEMM in
//   Tq4Rot128 Walsh-Hadamard basis, plus standard Q8_0 / Q4_K / Q5_K / Q6_K / BF16 / F32 weights
// - Per-matrix allocation (< 512 MiB each, well under Polaris10's 4 GB Vulkan buffer cap) with automatic Device-Local
//   VRAM -> Host-Visible GTT spill and host-mapped token_embd gather + uploaded-page release for 8 GB VRAM + 15 GB RAM
#include "engine_vulkan.hpp"
#include "dequant.hpp"
#include "gguf.hpp"
#include "gguf_mapped.hpp"
#include "hot_experts.hpp"
#include "muse_arch.hpp"
#include "token_sampling.hpp"
#include "tqllm/tokenizer.hpp"
#include "vk_device.hpp"
#include "vk_layout.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm {
namespace {
using vk::Arg;
using vk::Buffer;
using vk::Graph;

bool muse_vk_matrix_type(uint32_t t) {
    return t == GGML_TQT || t == GGML_TQT3 || t == GGML_F32 || t == GGML_BF16 ||
           t == GGML_Q8_0 || t == GGML_Q4_K || t == GGML_Q5_K || t == GGML_Q6_K;
}

bool muse_is_tqt(uint32_t t) {
    return t == GGML_TQT || t == GGML_TQT3;
}

const char * muse_type_suffix(uint32_t t) {
    switch (t) {
        case GGML_F32: return "f32";
        case GGML_BF16: return "bf16";
        case GGML_Q8_0: return "q8_0";
        case GGML_Q4_K: return "q4_k";
        case GGML_Q5_K: return "q5_k";
        case GGML_Q6_K: return "q6_k";
        case GGML_TQT: return "tqt";
        case GGML_TQT3: return "tqt3";
        default: throw std::invalid_argument("muse-vulkan: unsupported weight type " + std::to_string(t));
    }
}

uint32_t muse_row_words(uint32_t t, uint32_t cols) {
    switch (t) {
        case GGML_Q4_K: return cols / 256u * 36u;
        case GGML_Q5_K: return cols / 256u * 44u;
        case GGML_Q6_K: return cols / 256u * 105u;
        case GGML_Q8_0: return cols / 32u * 17u;
        case GGML_BF16: return cols / 2u;
        case GGML_F32: return cols;
        case GGML_TQT: return cols / 128u * 16u;
        case GGML_TQT3: return cols / 128u * 12u;
        default: throw std::invalid_argument("muse-vulkan: unsupported weight type " + std::to_string(t));
    }
}

size_t muse_raw_row_bytes(uint32_t t, uint32_t cols) {
    switch (t) {
        case GGML_F32: return size_t(cols) * 4u;
        case GGML_BF16:
        case GGML_F16: return size_t(cols) * 2u;
        case GGML_Q8_0: return size_t(cols / 32u) * 34u;
        case GGML_Q4_K: return size_t(cols / 256u) * 144u;
        case GGML_Q5_K: return size_t(cols / 256u) * 176u;
        case GGML_Q6_K: return size_t(cols / 256u) * 210u;
        case GGML_TQT: return size_t(cols / 128u) * 66u;
        case GGML_TQT3: return size_t(cols / 128u) * 50u;
        default: throw std::invalid_argument("muse-vulkan: unsupported raw row type " + std::to_string(t));
    }
}

void unrot128_vec(float * u, uint32_t cols) {
    static constexpr uint32_t kS1[4] = {0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u};
    static constexpr float kInvSqrt128 = 0.08838834764831845f;
    for (uint32_t b = 0; b < cols / 128u; ++b) {
        float * blk = u + size_t(b) * 128u;
        for (int h = 1; h < 128; h <<= 1) {
            for (int i = 0; i < 128; ++i) {
                if (!(i & h)) {
                    const float a = blk[i], c = blk[i + h];
                    blk[i] = a + c;
                    blk[i + h] = a - c;
                }
            }
        }
        for (int i = 0; i < 128; ++i) {
            const float q = blk[i] * kInvSqrt128;
            blk[i] = ((kS1[i >> 5] >> (i & 31)) & 1u) ? -q : q;
        }
    }
}

struct MuseVkMat {
    Buffer buf;
    uint32_t type = 0, cols = 0, rows = 0, words = 0;
    uint32_t scales_word = 0, d_word = 0;
    bool in_vram = false;
};

uint32_t muse_rows_per_group(const MuseVkMat & m) {
    if (m.type == GGML_F32 || m.type == GGML_BF16) return 1u;
    if (m.type == GGML_Q8_0) return m.rows < 256u ? 1u : 2u;
    if (m.type == GGML_TQT || m.type == GGML_TQT3) return m.rows < 512u ? 2u : 4u;
    return (m.type == GGML_Q6_K && m.cols >= 8192u) ? 2u : 4u;
}

struct MuseVkLayer {
    bool is_swa = false;
    uint32_t kv_cap = 0;
    uint32_t ring_cap = 0;
    uint32_t attn_chunks = 0;
    Buffer attn_norm, attn_post_norm, q_norm, k_norm, ffn_norm, ffn_post_norm;
    MuseVkMat q, k, v, attn_gate, o, ffn_gate, ffn_up, ffn_down;
    Buffer kc, vc;
    bool all_vram = true;
};

class VulkanMuse final : public Engine {
public:
    VulkanMuse(const std::string & path, const std::string & tok_path, uint32_t context, size_t vram_budget_override = 0)
        : map_(path), vram_budget_(vram_budget_override) {
        const GgufFile & f = map_.file();
        muse_validate_gguf(f);
        hp_ = muse_parse_hparams(f);
        if (hp_.arch_kind != MuseArchKind::Glimmer) {
            throw std::invalid_argument("muse-vulkan: supports dense muse-glimmer only");
        }
        if ((hp_.n_embd % 128u) != 0u || (hp_.n_ff % 128u) != 0u ||
            hp_.n_embd_head_k == 0u || hp_.n_embd_head_k > 256u || (hp_.n_embd_head_k % 4u) != 0u ||
            (hp_.q_dim() % 128u) != 0u) {
            throw std::invalid_argument("muse-vulkan: dimensions outside Vulkan shader constraints");
        }

        const std::string & tsrc = tok_path.empty() ? path : tok_path;
        if (!tsrc.empty()) tok_.load(tsrc);
        eos_ = tok_.eos_id() != ~0u ? tok_.eos_id()
             : (f.has("tokenizer.ggml.eos_token_id") ? uint32_t(f.num("tokenizer.ggml.eos_token_id")) : 0u);

        context_ = context ? context : 8192u;
        if (hp_.n_ctx > 0u && context_ > hp_.n_ctx) {
            throw std::invalid_argument("muse-vulkan: requested context exceeds training context_length");
        }

        hidden_ = hp_.n_embd;
        ffn_ = hp_.n_ff;
        heads_ = hp_.n_head;
        kv_heads_ = hp_.n_head_kv;
        hd_ = hp_.n_embd_head_k;
        rot_ = hp_.n_rot;
        qd_ = hp_.q_dim();
        kd_ = hp_.kv_dim();
        vocab_ = hp_.vocab_size;
        const float norm_offset = hp_.centered_norms_folded ? 0.0f : 1.0f;

        // Keep token_embd.weight in host mmap (0 VRAM, 0 GTT): decode reads 1 row (7 KB in Q8_0), prefill reads B rows.
        {
            const auto & et = f.tensors.at("token_embd.weight");
            emb_type_ = et.type;
            const auto eb = map_.tensor("token_embd.weight");
            emb_data_ = eb.data;
            emb_row_bytes_ = eb.size / size_t(vocab_);
        }

        // 1) Allocate decode/prefill scratch activations, RoPE frequencies, norms, KV caches, and LM head in VRAM first.
        auto act = [&](size_t elems) { return dev_.device_buffer(elems * 4u); };
        const uint32_t max_rot_dim = std::max({hidden_, qd_, ffn_});
        x_ = act(hidden_);
        n_ = act(hidden_);
        nr_ = act(max_rot_dim);
        q_ = act(qd_);
        k_ = act(kd_);
        v_ = act(kd_);
        ag_ = act(qd_);
        ao_ = act(qd_);
        post_ = act(hidden_);
        g_ = act(ffn_);
        u_ = act(ffn_);
        logits_ = act(vocab_);

        parts_ = (vocab_ + kSpan - 1u) / kSpan;
        pv_ = act(parts_);
        pi_ = act(parts_);

        swa_ring_cap_ = (hp_.n_swa > 0u) ? std::min<uint32_t>(context_, hp_.n_swa + kChunk) : context_;
        global_chunks_ = (context_ + 127u) / 128u;
        swa_chunks_ = ((hp_.n_swa > 0u ? std::min(context_, hp_.n_swa) : context_) + 127u) / 128u;
        const uint32_t max_chunks = std::max(global_chunks_, swa_chunks_);
        part_ = act(size_t(heads_) * size_t(max_chunks) * size_t(2u + hd_));

        emb_host_ = dev_.host_buffer(size_t(hidden_) * 4u);
        pemb_host_ = dev_.host_buffer(size_t(kChunk) * size_t(hidden_) * 4u);
        result_ = dev_.host_buffer(16u);
        step_in_ = dev_.host_buffer(16u);

        px_ = act(size_t(kChunk) * hidden_);
        pn_ = act(size_t(kChunk) * hidden_);
        pnr_ = act(size_t(kChunk) * max_rot_dim);
        pq_ = act(size_t(kChunk) * qd_);
        pk_ = act(size_t(kChunk) * kd_);
        pv2_ = act(size_t(kChunk) * kd_);
        pag_ = act(size_t(kChunk) * qd_);
        pao_ = act(size_t(kChunk) * qd_);
        ppost_ = act(size_t(kChunk) * hidden_);
        pg_ = act(size_t(kChunk) * ffn_);
        pu_ = act(size_t(kChunk) * ffn_);

        {
            std::vector<float> inv(rot_ / 2u, 0.0f);
            if (hp_.swa_layer_count() > 0u) {
                for (uint32_t i = 0; i < rot_ / 2u; ++i) {
                    inv[i] = float(std::pow(double(hp_.rope_freq_base_swa), -double(2u * i) / double(rot_)));
                }
            }
            inv_freq_ = dev_.device_buffer(inv.size() * 4u);
            dev_.upload(inv_freq_, 0, inv.data(), inv.size() * 4u);
        }

        out_norm_ = load_norm("output_norm.weight", hidden_, 0.0f);

        L_.resize(hp_.n_layer);
        for (uint32_t l = 0; l < hp_.n_layer; ++l) {
            auto & L = L_[l];
            const std::string p = "blk." + std::to_string(l) + ".";
            L.is_swa = hp_.is_swa(l);
            L.kv_cap = L.is_swa ? swa_ring_cap_ : context_;
            L.ring_cap = L.is_swa ? swa_ring_cap_ : 0u;
            L.attn_chunks = L.is_swa ? swa_chunks_ : global_chunks_;

            L.attn_norm = load_norm(p + "attn_norm.weight", hidden_, norm_offset);
            L.attn_post_norm = load_norm(
                f.tensors.count(p + "post_attention_norm.weight") ? (p + "post_attention_norm.weight") : (p + "attn_post_norm.weight"),
                hidden_, norm_offset);
            L.q_norm = load_norm(p + "attn_q_norm.weight", hd_, 0.0f);
            L.k_norm = load_norm(p + "attn_k_norm.weight", hd_, 0.0f);
            L.ffn_norm = load_norm(p + "ffn_norm.weight", hidden_, norm_offset);
            L.ffn_post_norm = load_norm(
                f.tensors.count(p + "post_ffw_norm.weight") ? (p + "post_ffw_norm.weight") : (p + "ffn_post_norm.weight"),
                hidden_, norm_offset);

            const size_t kv_bytes = size_t(L.kv_cap) * size_t(kd_) * 2u;
            L.kc = dev_.device_buffer(kv_bytes);
            L.vc = dev_.device_buffer(kv_bytes);
            dev_.fill_zero(L.kc);
            dev_.fill_zero(L.vc);
            kv_total_bytes_ += 2u * kv_bytes;
        }

        // Place output.weight in VRAM first (decode-only B=1 matrix, ~501 MiB in TQT3).
        head_ = load_matrix(f.tensors.count("output.weight") ? "output.weight" : "token_embd.weight", hidden_, vocab_);

        // 2) Load layers 0..n_layer-1 into Device-Local VRAM until margin, then spill remaining matrices to GTT.
        const bool fused_qkv = muse_uses_fused_qkv(f, hp_);
        uint32_t full_vram_layers = 0, partial_vram_layers = 0, gtt_layers = 0;
        for (uint32_t l = 0; l < hp_.n_layer; ++l) {
            auto & L = L_[l];
            const std::string p = "blk." + std::to_string(l) + ".";
            if (fused_qkv) {
                const auto & qt = f.tensors.at(p + "attn_qkv.weight");
                const auto qb = map_.tensor(p + "attn_qkv.weight");
                const size_t rb = muse_raw_row_bytes(qt.type, hidden_);
                L.q = upload_matrix_bytes(qt.type, hidden_, qd_, qb.data, size_t(qd_) * rb);
                L.k = upload_matrix_bytes(qt.type, hidden_, kd_, qb.data + size_t(qd_) * rb, size_t(kd_) * rb);
                L.v = upload_matrix_bytes(qt.type, hidden_, kd_, qb.data + size_t(qd_ + kd_) * rb, size_t(kd_) * rb);
                map_.release_tensor(p + "attn_qkv.weight");
            } else {
                L.q = load_matrix(p + "attn_q.weight", hidden_, qd_);
                L.k = load_matrix(p + "attn_k.weight", hidden_, kd_);
                L.v = load_matrix(p + "attn_v.weight", hidden_, kd_);
            }
            L.attn_gate = load_matrix(p + "attn_gate.weight", hidden_, qd_);
            L.o = load_matrix(p + "attn_output.weight", qd_, hidden_);
            L.ffn_gate = load_matrix(p + "ffn_gate.weight", hidden_, ffn_);
            L.ffn_up = load_matrix(p + "ffn_up.weight", hidden_, ffn_);
            L.ffn_down = load_matrix(p + "ffn_down.weight", ffn_, hidden_);

            const int nv = int(L.q.in_vram) + int(L.k.in_vram) + int(L.v.in_vram) + int(L.attn_gate.in_vram) +
                           int(L.o.in_vram) + int(L.ffn_gate.in_vram) + int(L.ffn_up.in_vram) + int(L.ffn_down.in_vram);
            L.all_vram = (nv == 8);
            if (nv == 8) ++full_vram_layers;
            else if (nv > 0) ++partial_vram_layers;
            else ++gtt_layers;
        }

        // Warm token_embd.weight sequentially when it is > 64 MiB so decode never hits disk page faults.
        if (emb_row_bytes_ * size_t(vocab_) >= (size_t(64) << 20)) {
            map_.warm_tensor("token_embd.weight", 2);
        }

        note = "Vulkan " + dev_.name() + " (" + std::to_string(full_vram_layers) + "/" + std::to_string(hp_.n_layer) +
               " layers in VRAM" + (partial_vram_layers ? ", 1 split" : "") + ", " +
               std::to_string(gtt_weight_bytes_ >> 20) + " MiB GTT)";
        std::cerr << "muse15-vk: " << dev_.name()
                  << ", layers vram=" << full_vram_layers << " split=" << partial_vram_layers << " gtt=" << gtt_layers
                  << ", head_vram=" << (head_.in_vram ? 1 : 0)
                  << ", vram " << (dev_.device_bytes() >> 20) << "/" << (dev_.device_heap() >> 20) << " MiB"
                  << " (weights " << (vram_weight_bytes_ >> 20) << " MiB, kv " << (kv_total_bytes_ >> 20) << " MiB)"
                  << ", gtt_weights " << (gtt_weight_bytes_ >> 20) << " MiB"
                  << ", swa_ring=" << swa_ring_cap_ << ", ctx=" << context_ << "\n";
    }

    uint32_t step(uint32_t token, uint32_t pos, bool sample, float *) override {
        if (pos >= context_) throw std::out_of_range("muse-vulkan: position beyond context");
        if (token >= vocab_) throw std::out_of_range("muse-vulkan: token id out of range");
        if (pos == 0u) reset_tracking();
        gather_embed_row(token, static_cast<float *>(emb_host_.mapped));
        const uint32_t in[2] = {token, pos};
        std::memcpy(step_in_.mapped, in, sizeof(in));
        if (decode_segs_.empty()) record_decode_segments();
        for (auto & seg : decode_segs_) seg->run();
        if (sample) {
            if (!head_only_graph_) head_only_graph_ = record_head();
            head_only_graph_->run();
        }
        max_pos_written_ = std::max(max_pos_written_, pos + 1u);
        if (!sample) return 0u;
        uint32_t next = 0u;
        std::memcpy(&next, result_.mapped, 4u);
        return next;
    }

    bool prefill_state(const std::vector<uint32_t> & tokens, uint32_t pos) override {
        if (tokens.empty()) return true;
        if (pos + tokens.size() > context_) throw std::out_of_range("muse-vulkan: prefill beyond context");
        if (pos == 0u) reset_tracking();
        for (size_t at = 0; at < tokens.size(); at += kChunk) {
            const uint32_t n = uint32_t(std::min<size_t>(kChunk, tokens.size() - at));
            float * dst = static_cast<float *>(pemb_host_.mapped);
            for (uint32_t i = 0; i < n; ++i) {
                if (tokens[at + i] >= vocab_) throw std::out_of_range("muse-vulkan: token id out of range");
                gather_embed_row(tokens[at + i], dst + size_t(i) * size_t(hidden_));
            }
            const uint32_t in[2] = {0u, pos + uint32_t(at)};
            std::memcpy(step_in_.mapped, in, sizeof(in));
            lru_bound(prefill_segs_, graph_use_, graph_clock_, n, kGraphLengths);
            auto & segs = prefill_segs_[n];
            if (segs.empty()) segs = record_prefill_segments(n);
            for (auto & seg : segs) seg->run();
            max_pos_written_ = std::max(max_pos_written_, pos + uint32_t(at) + n);
        }
        return true;
    }

    void verify(const uint32_t * tokens, int n, uint32_t pos, uint32_t * next) override {
        for (int i = 0; i < n; ++i) next[i] = step(tokens[i], pos + uint32_t(i), true, nullptr);
    }
    void commit(int) override {}

    bool incremental() const override { return true; }
    void set_sampling(float temperature, float top_p, int top_k, uint64_t seed, float presence) override {
        sp_.temperature = temperature;
        sp_.top_p = top_p;
        sp_.top_k = top_k;
        sp_.seed = seed;
        sp_.presence = presence;
        rng_.seed(seed);
    }
    void set_penalties(float repeat, float frequency) override {
        sp_.repeat = repeat;
        sp_.frequency = frequency;
    }
    void set_ignore_eos(bool on) override { ignore_eos_ = on; }
    void set_first_token_hook(std::function<void()> hook) override { first_hook_ = std::move(hook); }

    uint32_t prefix_reuse(int slot, const std::vector<uint32_t> & prompt) const override {
        if (slot != 0 || prompt.empty() || cached_.empty()) return 0u;
        // If SWA ring buffer wrapped in a prior turn, older ring slots were overwritten: re-prefill cleanly from 0.
        if (hp_.swa_layer_count() > 0u && max_pos_written_ > swa_ring_cap_) return 0u;
        const size_t lim = std::min(cached_.size(), prompt.size() - 1u);
        size_t keep = 0;
        while (keep < lim && cached_[keep] == prompt[keep]) ++keep;
        return uint32_t(keep);
    }

    void spec_begin(const std::vector<uint32_t> & prompt, uint32_t count, int) override {
        if (prompt.empty()) throw std::invalid_argument("muse-vulkan: empty prompt");
        if (prompt.size() + count > context_) throw std::runtime_error("muse-vulkan: request exceeds context capacity");
        const auto t0 = std::chrono::steady_clock::now();
        out_.clear();
        done_ = (count == 0u);
        const uint32_t keep = prefix_reuse(0, prompt);
        if (keep == 0u) cached_.clear();
        else cached_.resize(keep);
        if (prompt.size() > size_t(keep) + 1u) {
            std::vector<uint32_t> pref(prompt.begin() + long(keep), prompt.end() - 1);
            prefill_state(pref, keep);
        }
        pos_ = uint32_t(prompt.size()) - 1u;
        count_ = count;
        const uint32_t first = sample_next(prompt.back());
        cached_.insert(cached_.end(), prompt.begin() + long(keep), prompt.end());
        if (count > 0u && (ignore_eos_ || !is_eog(first))) {
            out_.push_back(first);
        } else {
            done_ = true;
        }
        if (first_hook_) first_hook_();
        const auto t1 = std::chrono::steady_clock::now();
        prefill_us_ = uint64_t(std::chrono::duration<double, std::micro>(t1 - t0).count());
        decode_start_ = t1;
        steps_ = 0u;
    }

    bool spec_advance() override {
        if (done_ || out_.empty() || out_.size() >= count_ || pos_ >= context_) {
            done_ = true;
            return false;
        }
        const uint32_t cur = out_.back();
        const uint32_t next = sample_next(cur);
        cached_.push_back(cur);
        ++steps_;
        if (!ignore_eos_ && is_eog(next)) {
            done_ = true;
            return false;
        }
        out_.push_back(next);
        if (out_.size() >= count_ || pos_ >= context_) {
            done_ = true;
            return false;
        }
        return true;
    }

    void spec_stop() override { done_ = true; }
    const std::vector<uint32_t> & spec_tokens(int) const override { return out_; }
    std::vector<uint32_t> spec_finish(uint64_t * stats) override {
        if (stats) {
            stats[0] = steps_;
            stats[1] = 0;
            stats[2] = 0;
            stats[3] = uint64_t(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - decode_start_).count());
            stats[4] = prefill_us_;
        }
        return std::move(out_);
    }

    std::vector<uint32_t> generate_spec(const std::vector<uint32_t> & prompt, uint32_t count, int drafts, uint64_t * stats) override {
        spec_begin(prompt, count, drafts);
        while (spec_advance()) {}
        return spec_finish(stats);
    }

    void synchronize() override {}
    uint32_t layers() const override { return hp_.n_layer; }
    uint32_t hidden() const override { return hidden_; }
    uint32_t vocab() const override { return vocab_; }
    uint32_t eos() const override { return eos_; }
    uint32_t context() const override { return context_; }
    std::string kernels() const override {
        return "muse15-vulkan(" + dev_.name() + ", subgroup " + std::to_string(dev_.subgroup()) + ")";
    }
    EngineMemory memory_report() const override {
        EngineMemory m;
        m.kv_token = size_t(hp_.global_layer_count()) * size_t(kd_) * 4u;
        m.kv_device = kv_total_bytes_;
        return m;
    }

    std::vector<float> last_logits() {
        std::vector<float> v(vocab_);
        dev_.download(logits_, 0, v.data(), v.size() * 4u);
        return v;
    }

private:
    static constexpr uint32_t kSpan = 8192u;
    static constexpr uint32_t kChunk = 64u;
    static constexpr uint32_t kSegLayers = 4u;  // <= 4 layers per VkCommandBuffer keeps every submission well under amdgpu's 5s ring gfx TDR
    static constexpr size_t kGraphLengths = 8u;

    vk::Device dev_;
    MappedGguf map_;
    Tokenizer tok_;
    MuseHparams hp_;
    size_t vram_budget_ = 0;
    size_t vram_weight_bytes_ = 0, gtt_weight_bytes_ = 0, kv_total_bytes_ = 0;

    uint32_t hidden_ = 0, ffn_ = 0, heads_ = 0, kv_heads_ = 0, hd_ = 0, rot_ = 0, qd_ = 0, kd_ = 0;
    uint32_t vocab_ = 0, eos_ = 0, context_ = 0;
    uint32_t swa_ring_cap_ = 0, global_chunks_ = 0, swa_chunks_ = 0, parts_ = 0;
    uint32_t max_pos_written_ = 0;

    uint32_t emb_type_ = 0;
    const char * emb_data_ = nullptr;
    size_t emb_row_bytes_ = 0;

    MuseVkMat head_;
    Buffer out_norm_, inv_freq_;
    std::vector<MuseVkLayer> L_;

    Buffer x_, n_, nr_, q_, k_, v_, ag_, ao_, post_, g_, u_, logits_, pv_, pi_, part_;
    Buffer emb_host_, pemb_host_, result_, step_in_;
    Buffer px_, pn_, pnr_, pq_, pk_, pv2_, pag_, pao_, ppost_, pg_, pu_;

    std::vector<std::unique_ptr<Graph>> decode_segs_;
    std::unique_ptr<Graph> head_only_graph_;
    std::map<uint32_t, std::vector<std::unique_ptr<Graph>>> prefill_segs_;
    std::map<uint32_t, uint64_t> graph_use_;
    uint64_t graph_clock_ = 0;

    SamplingParams sp_;
    std::mt19937_64 rng_{0};
    bool ignore_eos_ = false;
    bool done_ = false;
    std::function<void()> first_hook_;
    std::vector<uint32_t> out_, cached_;
    uint32_t pos_ = 0, count_ = 0;
    uint64_t steps_ = 0, prefill_us_ = 0;
    std::chrono::steady_clock::time_point decode_start_;

    void reset_tracking() {
        max_pos_written_ = 0u;
    }

    bool is_eog(uint32_t id) const {
        return tok_.is_eog(id) || id == eos_;
    }

    uint32_t sample_next(uint32_t token) {
        const uint32_t greedy = step(token, pos_++, true, nullptr);
        if (sp_.temperature <= 0.0f) return greedy;
        const auto l = last_logits();
        std::vector<uint32_t> ids(l.size());
        std::iota(ids.begin(), ids.end(), 0u);
        const size_t tk = std::min<size_t>(16u, ids.size());
        std::partial_sort(ids.begin(), ids.begin() + long(tk), ids.end(), [&](uint32_t a, uint32_t b) { return l[a] > l[b]; });
        float top[16] = {};
        for (size_t i = 0; i < tk; ++i) top[i] = l[ids[i]];
        return draw(top_dist(top, ids.data(), sp_, out_), rng_);
    }

    void gather_embed_row(uint32_t token, float * dst) const {
        dequantize_host(emb_type_, emb_data_ + size_t(token) * emb_row_bytes_, dst, int64_t(hidden_));
        if (muse_is_tqt(emb_type_)) unrot128_vec(dst, hidden_);
    }

    Buffer alloc_weight_buffer(size_t bytes, bool & in_vram) {
        const size_t heap = vram_budget_ ? vram_budget_ : dev_.device_heap();
        const size_t margin = vram_budget_ ? 0u : (size_t(384) << 20);
        if (heap > margin && dev_.device_bytes() + bytes <= heap - margin) {
            try {
                Buffer b = dev_.device_buffer(bytes);
                in_vram = true;
                vram_weight_bytes_ += bytes;
                return b;
            } catch (const std::exception &) {
            }
        }
        Buffer b = dev_.gtt_buffer(bytes);
        in_vram = false;
        gtt_weight_bytes_ += bytes;
        return b;
    }

    Buffer load_norm(const std::string & name, uint32_t n, float offset) {
        const auto & t = map_.file().tensors.at(name);
        size_t count = 1u;
        for (auto d : t.ne) count *= size_t(d);
        if (count != size_t(n)) throw std::invalid_argument("muse-vulkan: norm shape mismatch on " + name);
        std::vector<float> v(n);
        dequantize_host(t.type, map_.tensor(name).data, v.data(), int64_t(n));
        if (offset != 0.0f) {
            for (float & x : v) x += offset;
        }
        Buffer b = dev_.device_buffer(size_t(n) * 4u);
        dev_.upload(b, 0, v.data(), size_t(n) * 4u);
        return b;
    }

    MuseVkMat upload_matrix_bytes(uint32_t type, uint32_t cols, uint32_t rows, const char * data, size_t size) {
        if (!muse_vk_matrix_type(type)) {
            throw std::invalid_argument("muse-vulkan: unsupported weight type " + std::to_string(type));
        }
        MuseVkMat m;
        m.type = type;
        m.cols = cols;
        m.rows = rows;
        m.words = muse_row_words(type, cols);
        if (type == GGML_TQT || type == GGML_TQT3) {
            const size_t sb = (type == GGML_TQT) ? 64u : 48u;
            const size_t blocks = size_t(rows) * size_t(cols / 128u);
            const auto sp = vk::tqt_split(reinterpret_cast<const unsigned char *>(data), blocks, sb);
            m.d_word = vk::tqt_d_word(blocks, sb);
            m.buf = alloc_weight_buffer(sp.size(), m.in_vram);
            dev_.upload(m.buf, 0, sp.data(), sp.size());
            return m;
        }
        if (type == GGML_Q8_0) {
            const size_t blocks = size_t(rows) * size_t(cols / 32u);
            const auto q8 = vk::q8_split(reinterpret_cast<const unsigned char *>(data), blocks);
            m.d_word = vk::q8_d_word(blocks);
            m.buf = alloc_weight_buffer(q8.size(), m.in_vram);
            dev_.upload(m.buf, 0, q8.data(), q8.size());
            return m;
        }
        if (type == GGML_Q6_K) {
            const size_t blocks = size_t(rows) * size_t(cols / 256u);
            const auto q6 = vk::q6k_split(reinterpret_cast<const unsigned char *>(data), blocks);
            vk::q6k_regions(blocks, m.scales_word, m.d_word);
            m.buf = alloc_weight_buffer(q6.size(), m.in_vram);
            dev_.upload(m.buf, 0, q6.data(), q6.size());
            return m;
        }
        m.buf = alloc_weight_buffer(size, m.in_vram);
        dev_.upload(m.buf, 0, data, size);
        return m;
    }

    MuseVkMat load_matrix(const std::string & name, uint32_t cols, uint32_t rows) {
        const auto & t = map_.file().tensors.at(name);
        if (t.ne != std::vector<uint64_t>{uint64_t(cols), uint64_t(rows)}) {
            throw std::invalid_argument("muse-vulkan: tensor shape mismatch on " + name);
        }
        const auto bytes = map_.tensor(name);
        MuseVkMat m = upload_matrix_bytes(t.type, cols, rows, bytes.data, bytes.size);
        if (name != "token_embd.weight") {
            map_.release_tensor(name);
        }
        return m;
    }

    void dispatch_norm(Graph & g, const Buffer & in, const Buffer & out, const Buffer & w, uint32_t n, uint32_t segments,
                       uint32_t stride, uint32_t mode, float eps, uint32_t tokens = 1u, uint32_t tok_stride = 0u) {
        struct { uint32_t n, in_stride, out_stride, mode; float eps, scale; uint32_t tok_in, tok_out; } push{
            n, stride, stride, mode, eps, 1.0f, tok_stride, tok_stride};
        g.dispatch(dev_.pipeline("norm"), {in, out, w}, &push, sizeof(push), segments, tokens);
    }

    void dispatch_rot128(Graph & g, const Buffer & in, const Buffer & out, uint32_t cols, uint32_t rows) {
        const uint32_t push[4] = {cols, rows, 0u, 0u};
        g.dispatch(dev_.pipeline("muse_rot128"), {in, out}, push, sizeof(push), cols / 128u, rows);
    }

    void dispatch_swiglu(Graph & g, const Buffer & gate, const Buffer & up, const Buffer & out, uint32_t cols, uint32_t rows, bool rot128) {
        const uint32_t push[4] = {cols, rows, rot128 ? 1u : 0u, 0u};
        g.dispatch(dev_.pipeline("muse_swiglu"), {gate, up, out}, push, sizeof(push), cols / 128u, rows);
    }

    void dispatch_add(Graph & g, const Buffer & x, const Buffer & add, uint32_t n) {
        const uint32_t push[2] = {n, 0u};
        g.dispatch(dev_.pipeline("muse_add"), {x, add}, push, sizeof(push), (n + 255u) / 256u);
    }

    void dispatch_rope(Graph & g, const Buffer & x, uint32_t heads, uint32_t tokens) {
        const uint32_t push[5] = {heads, hd_, rot_, hp_.interleaved_rope ? 1u : 0u, tokens};
        const uint32_t pairs = heads * (rot_ / 2u);
        g.dispatch(dev_.pipeline("muse_rope"), {x, inv_freq_, step_in_}, push, sizeof(push), (pairs + 63u) / 64u, tokens);
    }

    void dispatch_kv_store(Graph & g, const MuseVkLayer & L, const Buffer & k, const Buffer & v, uint32_t tokens) {
        const uint32_t push[3] = {kd_, L.ring_cap, tokens};
        g.dispatch(dev_.pipeline("muse_kv_store"), {k, v, L.kc, L.vc, step_in_}, push, sizeof(push), (kd_ + 63u) / 64u, tokens);
    }

    void dispatch_matvec(Graph & g, const MuseVkMat & m, Arg in, Arg out, bool accumulate = false) {
        const uint32_t per = muse_rows_per_group(m);
        const uint32_t groups = (m.rows + per - 1u) / per;
        const uint32_t gx = groups <= 65535u ? groups : 32768u;
        const uint32_t gy = (groups + gx - 1u) / gx;
        const uint32_t acc = accumulate ? 1u : 0u;
        if (m.type == GGML_TQT || m.type == GGML_TQT3) {
            const uint32_t push[4] = {m.cols, m.rows, m.d_word, acc};
            const char * pfx = (m.type == GGML_TQT) ? "mvtqt_r" : "mvtqt3_r";
            g.dispatch(dev_.pipeline(std::string(pfx) + std::to_string(per)), {m.buf, in, out, m.buf}, push, sizeof(push), gx, gy);
            return;
        }
        if (m.type == GGML_Q6_K) {
            const uint32_t push[5] = {m.cols, m.rows, m.scales_word, m.d_word, acc};
            g.dispatch(dev_.pipeline("mvq6_r" + std::to_string(per)), {m.buf, in, out, m.buf}, push, sizeof(push), gx, gy);
            return;
        }
        if (m.type == GGML_Q8_0) {
            const uint32_t push[4] = {m.cols, m.rows, m.d_word, acc};
            g.dispatch(dev_.pipeline("mvq8_r" + std::to_string(per)), {m.buf, in, out, m.buf}, push, sizeof(push), gx, gy);
            return;
        }
        const uint32_t push[4] = {m.cols, m.rows, m.words, acc};
        if (m.type == GGML_F32 || m.type == GGML_BF16) {
            g.dispatch(dev_.pipeline(std::string("matvec_") + muse_type_suffix(m.type)), {m.buf, in, out}, push, sizeof(push), gx, gy);
            return;
        }
        g.dispatch(dev_.pipeline(std::string("mvk_") + muse_type_suffix(m.type) + "_r" + std::to_string(per)),
                   {m.buf, in, out, m.buf}, push, sizeof(push), gx, gy);
    }

    void dispatch_matmul(Graph & g, const MuseVkMat & m, const Buffer & in, const Buffer & out, uint32_t n) {
        const bool kq = (m.type == GGML_Q4_K || m.type == GGML_Q5_K || m.type == GGML_Q6_K);
        const bool gemm_ok = (m.rows >= 128u) && ((m.rows % 4u) == 0u) && (!kq || (m.cols % 256u) == 0u);
        if (!gemm_ok) {
            for (uint32_t t = 0; t < n; ++t) {
                if (t > 0u) g.parallel();
                dispatch_matvec(g, m,
                                Arg(in, size_t(t) * size_t(m.cols) * 4u, size_t(m.cols) * 4u),
                                Arg(out, size_t(t) * size_t(m.rows) * 4u, size_t(m.rows) * 4u));
            }
            return;
        }
        const uint32_t push[7] = {m.cols, m.rows, m.words, n, 0u, m.scales_word, m.d_word};
        const std::string sfx = (m.type == GGML_Q6_K) ? "q6s" : (m.type == GGML_Q8_0 ? "q8s" : muse_type_suffix(m.type));
        if (n <= 64u) {
            g.dispatch(dev_.pipeline("gemm64_" + sfx), {m.buf, in, out}, push, sizeof(push), (m.rows + 127u) / 128u, (n + 63u) / 64u);
        } else {
            g.dispatch(dev_.pipeline("gemm_" + sfx), {m.buf, in, out}, push, sizeof(push), (m.rows + 127u) / 128u, (n + 127u) / 128u);
        }
    }

    void record_decode_segments() {
        decode_segs_.clear();
        const float scale = hp_.attn_scale();
        for (uint32_t l0 = 0; l0 < hp_.n_layer; l0 += kSegLayers) {
            const uint32_t l1 = std::min(hp_.n_layer, l0 + kSegLayers);
            auto g = std::make_unique<Graph>(dev_);
            if (l0 == 0u) {
                g->copy(emb_host_, 0, x_, 0, size_t(hidden_) * 4u);
                g->barrier();
                dispatch_norm(*g, x_, x_, out_norm_, hidden_, 1u, hidden_, 0u, hp_.f_norm_rms_eps);
            }
            for (uint32_t l = l0; l < l1; ++l) {
                auto & L = L_[l];
                dispatch_norm(*g, x_, n_, L.attn_norm, hidden_, 1u, hidden_, 1u, hp_.f_norm_rms_eps);
                const bool need_qrot = muse_is_tqt(L.q.type) || muse_is_tqt(L.k.type) ||
                                       muse_is_tqt(L.v.type) || muse_is_tqt(L.attn_gate.type);
                if (need_qrot) dispatch_rot128(*g, n_, nr_, hidden_, 1u);

                dispatch_matvec(*g, L.q, muse_is_tqt(L.q.type) ? nr_ : n_, q_);
                g->parallel();
                dispatch_matvec(*g, L.k, muse_is_tqt(L.k.type) ? nr_ : n_, k_);
                g->parallel();
                dispatch_matvec(*g, L.v, muse_is_tqt(L.v.type) ? nr_ : n_, v_);
                g->parallel();
                dispatch_matvec(*g, L.attn_gate, muse_is_tqt(L.attn_gate.type) ? nr_ : n_, ag_);

                dispatch_norm(*g, q_, q_, L.q_norm, hd_, heads_, hd_, 1u, hp_.f_norm_rms_eps);
                g->parallel();
                dispatch_norm(*g, k_, k_, L.k_norm, hd_, kv_heads_, hd_, 1u, hp_.f_norm_rms_eps);

                if (L.is_swa) {
                    dispatch_rope(*g, q_, heads_, 1u);
                    g->parallel();
                    dispatch_rope(*g, k_, kv_heads_, 1u);
                }
                dispatch_kv_store(*g, L, k_, v_, 1u);

                struct { uint32_t heads, kv_heads, hd, chunks, window, ring_cap; float scale; } sp{
                    heads_, kv_heads_, hd_, L.attn_chunks, L.is_swa ? hp_.n_swa : 0u, L.ring_cap, scale};
                g->dispatch(dev_.pipeline("muse_attn_split"), {q_, L.kc, L.vc, part_, step_in_}, &sp, sizeof(sp), heads_, L.attn_chunks);

                const uint32_t mp[4] = {heads_, hd_, L.attn_chunks, L.is_swa ? hp_.n_swa : 0u};
                g->dispatch(dev_.pipeline("muse_attn_merge"), {ag_, part_, ao_, step_in_}, mp, sizeof(mp), heads_);

                if (muse_is_tqt(L.o.type)) dispatch_rot128(*g, ao_, nr_, qd_, 1u);
                dispatch_matvec(*g, L.o, muse_is_tqt(L.o.type) ? nr_ : ao_, post_);
                dispatch_norm(*g, post_, post_, L.attn_post_norm, hidden_, 1u, hidden_, 1u, hp_.f_post_norm_eps);
                dispatch_add(*g, x_, post_, hidden_);

                dispatch_norm(*g, x_, n_, L.ffn_norm, hidden_, 1u, hidden_, 1u, hp_.f_norm_rms_eps);
                if (muse_is_tqt(L.ffn_gate.type) || muse_is_tqt(L.ffn_up.type)) {
                    dispatch_rot128(*g, n_, nr_, hidden_, 1u);
                }
                dispatch_matvec(*g, L.ffn_gate, muse_is_tqt(L.ffn_gate.type) ? nr_ : n_, g_);
                g->parallel();
                dispatch_matvec(*g, L.ffn_up, muse_is_tqt(L.ffn_up.type) ? nr_ : n_, u_);

                const bool down_rot = muse_is_tqt(L.ffn_down.type);
                dispatch_swiglu(*g, g_, u_, nr_, ffn_, 1u, down_rot);
                dispatch_matvec(*g, L.ffn_down, nr_, post_);
                dispatch_norm(*g, post_, post_, L.ffn_post_norm, hidden_, 1u, hidden_, 1u, hp_.f_post_norm_eps);
                dispatch_add(*g, x_, post_, hidden_);
            }
            g->finish();
            decode_segs_.push_back(std::move(g));
        }
    }

    std::unique_ptr<Graph> record_head() {
        auto g = std::make_unique<Graph>(dev_);
        dispatch_norm(*g, x_, n_, out_norm_, hidden_, 1u, hidden_, 1u, hp_.f_norm_rms_eps);
        if (muse_is_tqt(head_.type)) dispatch_rot128(*g, n_, nr_, hidden_, 1u);
        dispatch_matvec(*g, head_, muse_is_tqt(head_.type) ? nr_ : n_, logits_);
        struct { uint32_t n; float logit_scale, softcap; } cp{vocab_, hp_.f_logit_scale, hp_.f_final_logit_softcapping};
        g->dispatch(dev_.pipeline("muse_softcap"), {logits_}, &cp, sizeof(cp), (vocab_ + 255u) / 256u);
        const uint32_t a0[3] = {vocab_, kSpan, 0u}, a1[3] = {parts_, 0u, 1u};
        g->dispatch(dev_.pipeline("argmax"), {logits_, pv_, pi_, result_}, a0, sizeof(a0), parts_);
        g->dispatch(dev_.pipeline("argmax"), {logits_, pv_, pi_, result_}, a1, sizeof(a1), 1u);
        g->finish();
        return g;
    }

    std::vector<std::unique_ptr<Graph>> record_prefill_segments(uint32_t n) {
        std::vector<std::unique_ptr<Graph>> segs;
        const float scale = hp_.attn_scale();
        for (uint32_t l0 = 0; l0 < hp_.n_layer; l0 += kSegLayers) {
            const uint32_t l1 = std::min(hp_.n_layer, l0 + kSegLayers);
            auto g = std::make_unique<Graph>(dev_);
            if (l0 == 0u) {
                g->copy(pemb_host_, 0, px_, 0, size_t(n) * size_t(hidden_) * 4u);
                g->barrier();
                dispatch_norm(*g, px_, px_, out_norm_, hidden_, 1u, hidden_, 0u, hp_.f_norm_rms_eps, n, hidden_);
            }
            for (uint32_t l = l0; l < l1; ++l) {
                auto & L = L_[l];
                dispatch_norm(*g, px_, pn_, L.attn_norm, hidden_, 1u, hidden_, 1u, hp_.f_norm_rms_eps, n, hidden_);
                const bool need_qrot = muse_is_tqt(L.q.type) || muse_is_tqt(L.k.type) ||
                                       muse_is_tqt(L.v.type) || muse_is_tqt(L.attn_gate.type);
                if (need_qrot) dispatch_rot128(*g, pn_, pnr_, hidden_, n);

                dispatch_matmul(*g, L.q, muse_is_tqt(L.q.type) ? pnr_ : pn_, pq_, n);
                g->parallel();
                dispatch_matmul(*g, L.k, muse_is_tqt(L.k.type) ? pnr_ : pn_, pk_, n);
                g->parallel();
                dispatch_matmul(*g, L.v, muse_is_tqt(L.v.type) ? pnr_ : pn_, pv2_, n);
                g->parallel();
                dispatch_matmul(*g, L.attn_gate, muse_is_tqt(L.attn_gate.type) ? pnr_ : pn_, pag_, n);

                dispatch_norm(*g, pq_, pq_, L.q_norm, hd_, heads_, hd_, 1u, hp_.f_norm_rms_eps, n, qd_);
                g->parallel();
                dispatch_norm(*g, pk_, pk_, L.k_norm, hd_, kv_heads_, hd_, 1u, hp_.f_norm_rms_eps, n, kd_);

                if (L.is_swa) {
                    dispatch_rope(*g, pq_, heads_, n);
                    g->parallel();
                    dispatch_rope(*g, pk_, kv_heads_, n);
                }
                dispatch_kv_store(*g, L, pk_, pv2_, n);

                struct { uint32_t heads, kv_heads, hd, window, ring_cap; float scale; } ap{
                    heads_, kv_heads_, hd_, L.is_swa ? hp_.n_swa : 0u, L.ring_cap, scale};
                g->dispatch(dev_.pipeline("muse_attn_prefill"), {pq_, pag_, L.kc, L.vc, pao_, step_in_}, &ap, sizeof(ap), heads_, n);

                if (muse_is_tqt(L.o.type)) dispatch_rot128(*g, pao_, pnr_, qd_, n);
                dispatch_matmul(*g, L.o, muse_is_tqt(L.o.type) ? pnr_ : pao_, ppost_, n);
                dispatch_norm(*g, ppost_, ppost_, L.attn_post_norm, hidden_, 1u, hidden_, 1u, hp_.f_post_norm_eps, n, hidden_);
                dispatch_add(*g, px_, ppost_, n * hidden_);

                dispatch_norm(*g, px_, pn_, L.ffn_norm, hidden_, 1u, hidden_, 1u, hp_.f_norm_rms_eps, n, hidden_);
                if (muse_is_tqt(L.ffn_gate.type) || muse_is_tqt(L.ffn_up.type)) {
                    dispatch_rot128(*g, pn_, pnr_, hidden_, n);
                }
                dispatch_matmul(*g, L.ffn_gate, muse_is_tqt(L.ffn_gate.type) ? pnr_ : pn_, pg_, n);
                g->parallel();
                dispatch_matmul(*g, L.ffn_up, muse_is_tqt(L.ffn_up.type) ? pnr_ : pn_, pu_, n);

                const bool down_rot = muse_is_tqt(L.ffn_down.type);
                dispatch_swiglu(*g, pg_, pu_, pnr_, ffn_, n, down_rot);
                dispatch_matmul(*g, L.ffn_down, pnr_, ppost_, n);
                dispatch_norm(*g, ppost_, ppost_, L.ffn_post_norm, hidden_, 1u, hidden_, 1u, hp_.f_post_norm_eps, n, hidden_);
                dispatch_add(*g, px_, ppost_, n * hidden_);
            }
            g->finish();
            segs.push_back(std::move(g));
        }
        return segs;
    }
};

}  // namespace

bool vulkan_muse_supported(const std::filesystem::path & model) {
    if (model.extension() != ".gguf") return false;
    try {
        const GgufFile f = gguf_open_shard(model.string(), GgufDialect::Metadata);
        if (!f.has("general.architecture") || f.str("general.architecture") != "muse-glimmer") return false;
        const MuseHparams hp = muse_parse_hparams(f);
        return hp.arch_kind == MuseArchKind::Glimmer &&
               (hp.n_embd % 128u) == 0u &&
               (hp.n_ff % 128u) == 0u &&
               hp.n_embd_head_k > 0u && hp.n_embd_head_k <= 256u && (hp.n_embd_head_k % 4u) == 0u &&
               (hp.q_dim() % 128u) == 0u;
    } catch (...) {
        return false;
    }
}

std::unique_ptr<Engine> make_vulkan_muse_engine(const std::string & weights, const std::string & tokenizer, uint32_t context,
                                                int slots, const EngineOptions &) {
    if (slots > 1) throw std::invalid_argument("muse-vulkan: supports 1 slot");
    return std::make_unique<VulkanMuse>(weights, tokenizer, context);
}

std::unique_ptr<Engine> make_vulkan_muse_engine_with_vram_budget(const std::string & weights, uint32_t context, size_t vram_budget_bytes) {
    return std::make_unique<VulkanMuse>(weights, weights, context, vram_budget_bytes);
}

std::vector<float> vulkan_muse_last_logits(Engine & engine) {
    return dynamic_cast<VulkanMuse &>(engine).last_logits();
}

}  // namespace tqllm
