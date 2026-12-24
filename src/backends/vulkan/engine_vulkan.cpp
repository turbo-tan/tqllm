#include "engine_vulkan.hpp"
#include "dequant.hpp"
#include "gguf.hpp"
#include "gguf_mapped.hpp"
#include "vk_device.hpp"
#include "vk_layout.hpp"
#include "cpu_moe.hpp"
#include "cpu_kquant.hpp"
#include "moe.hpp"
#include "hot_experts.hpp"
#include "token_sampling.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <chrono>
#include <functional>
#include <deque>
#include <map>
#include <numeric>
#include <random>
#include <thread>

#include <stdexcept>

namespace tqllm {
namespace {
using vk::Arg;
using vk::Buffer;
using vk::Graph;

bool vulkan_matrix_type(uint32_t t) { return t == GGML_F32 || t == GGML_Q8_0 || t == GGML_Q4_K || t == GGML_Q5_K || t == GGML_Q6_K; }
const char * type_suffix(uint32_t t) {
    switch (t) {
        case GGML_F32: return "f32";
        case GGML_Q8_0: return "q8_0";
        case GGML_Q4_K: return "q4_k";
        case GGML_Q5_K: return "q5_k";
        case GGML_Q6_K: return "q6_k";
        default: throw std::invalid_argument("not built for Vulkan: weight type " + std::to_string(t));
    }
}
// words of one row in the shader's view: 32-bit words for Q4_K / Q5_K, 16-bit words for Q6_K / Q8_0
uint32_t row_words(uint32_t t, uint32_t cols) {
    switch (t) {
        case GGML_Q4_K: return cols / 256 * 36;
        case GGML_Q5_K: return cols / 256 * 44;
        case GGML_Q6_K: return cols / 256 * 105;
        case GGML_Q8_0: return cols / 32 * 17;
        case GGML_F32: return cols;
        default: throw std::invalid_argument("not built for Vulkan: weight type " + std::to_string(t));
    }
}

// A packed matrix on the device: rows x cols, GGUF layout.
struct Mat {
    Buffer buf;
    uint32_t type = 0, cols = 0, rows = 0, words = 0;
    uint32_t scales_word = 0, d_word = 0;  // Q6_K split layout (vk_layout.hpp)
};
// rows per workgroup of the matvec kernels, measured on the RX 580 (test-vulkan-ops --bench): 4, except Q6_K rows of
// 8192 columns or more (2: 175 vs 154 GB/s on ffn_down) and Q8_0
uint32_t rows_per_group(const Mat & m) {
    if (m.type == GGML_Q8_0) return m.rows < 256 ? 1 : 2;  // Q8_0: 216 GB/s at 2 rows (8192 x 2048), short matrices 1
    return m.type == GGML_Q6_K && m.cols >= 8192 ? 2 : 4;
}

struct Layer {
    bool attention = false;
    Buffer attn_norm, post_norm;
    Mat gate, up, down;
    Mat gate_up;  // gate rows then up rows (same type), for the GLU matvec; empty: separate gate / up
    // attention
    Mat q, k, v, o;
    Buffer q_norm, k_norm, kc, vc;
    // Gated DeltaNet
    Mat qkv, z, alpha, beta, out;
    Buffer conv_w, a, dt_bias, ssm_norm, hist, state;
    // MoE (qwen35moe): router rows then the shared-expert gate row (F32), shared expert on the card, routed experts in RAM
    Mat router, sh_gate, sh_up, sh_down;
    cpu::ExpertBank bank;
    // hot experts resident on the card: slot s holds gate rows then up rows of one expert (gu_pool) and its down rows
    bool gpu_experts = false;
    Buffer gu_pool, down_pool;
    HotExperts hot;
};

int meta_int(const GgufFile & f, const std::string & key) {
    const std::string arch = f.str("general.architecture");
    const double v = f.num(arch + "." + key);
    if (!std::isfinite(v) || v <= 0 || v > 1048576 || v != std::floor(v)) throw std::invalid_argument("invalid qwen35 metadata: " + key);
    return int(v);
}

class VulkanQwen35 final : public Engine {
public:
    VulkanQwen35(const std::string & path, uint32_t context, const EngineOptions & opt = {})
        : map_(path), chunk_(vulkan_resolve_ubatch(opt.ubatch, kChunk)) {
        const GgufFile & f = map_.file();
        const std::string arch = f.str("general.architecture");
        moe_ = arch == "qwen35moe";
        layers_ = meta_int(f, "block_count"); hidden_ = meta_int(f, "embedding_length");
        if (moe_) {
            experts_ = meta_int(f, "expert_count"); expert_k_ = meta_int(f, "expert_used_count");
            expert_ff_ = meta_int(f, "expert_feed_forward_length"); ffn_ = meta_int(f, "expert_shared_feed_forward_length");
        } else ffn_ = meta_int(f, "feed_forward_length");
        heads_ = meta_int(f, "attention.head_count"); kv_heads_ = meta_int(f, "attention.head_count_kv");
        hd_ = meta_int(f, "attention.key_length"); rot_ = meta_int(f, "rope.dimension_count");
        kh_ = meta_int(f, "ssm.group_count"); vh_ = meta_int(f, "ssm.time_step_rank"); dk_ = meta_int(f, "ssm.state_size");
        dv_ = meta_int(f, "ssm.inner_size") / vh_; conv_ = meta_int(f, "ssm.conv_kernel");
        interval_ = meta_int(f, "full_attention_interval");
        eps_ = float(f.num(arch + ".attention.layer_norm_rms_epsilon"));
        theta_ = float(f.num(arch + ".rope.freq_base"));
        if (hd_ > 256 || heads_ % kv_heads_ || rot_ > hd_ || rot_ % 2 || dk_ != 128 || dv_ != 128 || vh_ % kh_ || conv_ < 2 ||
            hidden_ % 256 || ffn_ % 256)
            throw std::invalid_argument("not built for Vulkan: qwen35 dimensions outside the shaders' limits");
        const auto & emb = f.tensors.at("token_embd.weight");
        vocab_ = uint32_t(emb.ne.at(1));
        eos_ = uint32_t(f.num("tokenizer.ggml.eos_token_id"));
        for (const char * k : {"tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"})
            if (f.has(k)) stop_ids_.push_back(uint32_t(f.num(k)));
        const double train = f.num(arch + ".context_length", 0);
        context_ = context ? context : 4096;
        if (train > 0 && context_ > train) throw std::invalid_argument("context exceeds the model's training context");
        width_ = uint32_t(2 * kh_ * dk_ + vh_ * dv_);

        embed_ = matrix("token_embd.weight", hidden_, vocab_, false);
        head_ = matrix(f.tensors.count("output.weight") ? "output.weight" : "token_embd.weight", hidden_, vocab_);
        out_norm_ = vector("output_norm.weight", hidden_);
        L_.resize(layers_);
        for (int l = 0; l < layers_; ++l) {
            auto & L = L_[l];
            const std::string p = "blk." + std::to_string(l) + ".";
            L.attention = (l + 1) % interval_ == 0;
            L.attn_norm = vector(p + "attn_norm.weight", hidden_);
            L.post_norm = vector(p + "post_attention_norm.weight", hidden_);
            if (moe_) moe_layer(L, p);
            else {
                if (glu_type(p)) L.gate_up = glu_matrix(p);
                else { L.gate = matrix(p + "ffn_gate.weight", hidden_, ffn_); L.up = matrix(p + "ffn_up.weight", hidden_, ffn_); }
                L.down = matrix(p + "ffn_down.weight", ffn_, hidden_);
            }
            if (L.attention) {
                L.q = matrix(p + "attn_q.weight", hidden_, 2 * heads_ * hd_);
                L.k = matrix(p + "attn_k.weight", hidden_, kv_heads_ * hd_);
                L.v = matrix(p + "attn_v.weight", hidden_, kv_heads_ * hd_);
                L.o = matrix(p + "attn_output.weight", heads_ * hd_, hidden_);
                L.q_norm = vector(p + "attn_q_norm.weight", hd_);
                L.k_norm = vector(p + "attn_k_norm.weight", hd_);
                const size_t kv = size_t(context_) * kv_heads_ * hd_ * 2;
                L.kc = dev_.device_buffer(kv); L.vc = dev_.device_buffer(kv);
                dev_.fill_zero(L.kc); dev_.fill_zero(L.vc);
            } else {
                L.qkv = matrix(p + "attn_qkv.weight", hidden_, width_);
                L.z = matrix(p + "attn_gate.weight", hidden_, vh_ * dv_);
                L.alpha = matrix(p + "ssm_alpha.weight", hidden_, vh_);
                L.beta = matrix(p + "ssm_beta.weight", hidden_, vh_);
                L.out = matrix(p + "ssm_out.weight", vh_ * dv_, hidden_);
                L.conv_w = vector(p + "ssm_conv1d.weight", size_t(conv_) * width_);
                L.a = vector(p + "ssm_a", vh_);
                L.dt_bias = vector(p + "ssm_dt.bias", vh_);
                L.ssm_norm = vector(p + "ssm_norm.weight", dv_);
                L.hist = dev_.device_buffer(size_t(conv_ - 1) * width_ * 4);
                L.state = dev_.device_buffer(size_t(vh_) * dv_ * dk_ * 4);
            }
        }
        auto act = [&](size_t n) { return dev_.device_buffer(n * 4); };
        x_ = act(hidden_); n_ = act(hidden_);
        qg_ = act(2 * heads_ * hd_); kb_ = act(kv_heads_ * hd_); vb_ = act(kv_heads_ * hd_); ao_ = act(heads_ * hd_);
        qkv_ = act(width_); filt_ = act(width_); zb_ = act(vh_ * dv_); ab_ = act(vh_); bb_ = act(vh_); go_ = act(vh_ * dv_);
        g_ = act(ffn_); u_ = act(ffn_); logits_ = act(vocab_);
        parts_ = (vocab_ + kSpan - 1) / kSpan;
        pv_ = act(parts_); pi_ = act(parts_);
        chunks_ = (context_ + 127) / 128;
        part_ = act(size_t(heads_) * chunks_ * (2 + hd_));
        result_ = dev_.host_buffer(16);
        step_in_ = dev_.host_buffer(16);
        capture_ = act(size_t(layers_ + 1) * hidden_);
        if (moe_) {
            rlog_ = dev_.host_buffer(size_t(experts_ + 1) * 4);
            nhost_ = dev_.host_buffer(size_t(hidden_) * 4);
            sh_ = act(hidden_);
            // the caller and 5 more threads on the 6 cores of the first SMT siblings (logical CPUs 0..5 on a Ryzen 5 3600)
            const int threads = std::max(1, std::min(6, int(std::thread::hardware_concurrency()) / 2));
            std::vector<int> cores;
            for (int c = 0; c < threads; ++c) cores.push_back(c);
            pool_ = std::make_unique<cpu::SpinPool>(threads, cores);
            route_.n_expert = experts_; route_.n_expert_used = expert_k_; route_.gating = MoeGating::Softmax; route_.norm_weights = true;
            if (expert_k_ > 8) throw std::invalid_argument("not built for Vulkan: more than 8 experts per token");
            hits_ = dev_.host_buffer(17 * 4);
            std::memset(hits_.mapped, 0, 17 * 4);
            dout_ = act(size_t(8) * hidden_);
            sel_ = dev_.host_buffer(17 * 4);
            std::memset(sel_.mapped, 0, 17 * 4);
            ycpu_ = dev_.host_buffer(size_t(8) * hidden_ * 4);

            plan_expert_pools(context);
        }
        const size_t P = chunk_;
        ids_ = dev_.host_buffer(P * 4);
        px_ = act(P * hidden_); pn_ = act(P * hidden_); pq_ = act(P * 2 * heads_ * hd_); pk_ = act(P * kv_heads_ * hd_);
        pv2_ = act(P * kv_heads_ * hd_); pao_ = act(P * heads_ * hd_); pqkv_ = act(P * width_); pf_ = act(P * width_);
        pz_ = act(P * vh_ * dv_); pa_ = act(P * vh_); pb_ = act(P * vh_); pgo_ = act(P * vh_ * dv_); pg_ = act(P * ffn_); pu_ = act(P * ffn_);
        if (moe_) {
            plog_ = act(P * (experts_ + 1)); psh_ = act(P * hidden_); prt_dev_ = act(P * hidden_);
            pnh_ = dev_.host_buffer(P * hidden_ * 4); ploh_ = dev_.host_buffer(P * (experts_ + 1) * 4); prt_ = dev_.host_buffer(P * hidden_ * 4);
            const size_t pairs = P * size_t(expert_k_), H = size_t(hidden_), F = size_t(expert_ff_);
            pgu_ = dev_.host_buffer(pairs * 2 * F * 4); py_ = dev_.host_buffer(pairs * H * 4);
            const size_t xa = P * (H + H / 256 * 4 + H / 16 * 2), ha = pairs * (F + F / 256 * 4 + F / 16 * 2);
            pxq_ = dev_.host_buffer(xa); pxq_dev_ = dev_.device_buffer(xa); phq_ = dev_.host_buffer(ha); phq_dev_ = dev_.device_buffer(ha);
            ptiles_ = dev_.host_buffer((pairs / 64 + 257) * 16); ptiles_dev_ = dev_.device_buffer((pairs / 64 + 257) * 16);
            ppairs_ = dev_.host_buffer(pairs * 8); ppairs_dev_ = dev_.device_buffer(pairs * 8);
        }
        reset_state();
        note = "Vulkan " + dev_.name() + note;
    }

    uint32_t step(uint32_t token, uint32_t pos, bool sample, float * capture) override {
        if (pos >= context_) throw std::out_of_range("position beyond the context");
        if (token >= vocab_) throw std::out_of_range("token id beyond the vocabulary");
        if (pos == 0) reset_state();
        const uint32_t in[2] = {token, pos};
        std::memcpy(step_in_.mapped, in, sizeof(in));
        if (moe_) {
            if (capture) throw std::invalid_argument("capture is not built for the Vulkan MoE engine");
            return step_moe(sample);
        }
        auto & g = capture ? capture_graph_ : (sample ? head_graph_ : body_graph_);
        if (!g) g = record(sample || capture, capture != nullptr);
        g->run();
        if (capture) dev_.download(capture_, 0, capture, size_t(layers_ + 1) * hidden_ * 4);
        if (!sample && !capture) return 0;
        uint32_t next;
        std::memcpy(&next, result_.mapped, 4);
        return next;
    }
    // prompt tokens at positions pos .. pos + n - 1 without the LM head, up to chunk_ tokens per pass over the weights
    bool prefill_state(const std::vector<uint32_t> & tokens, uint32_t pos) override {
        if (tokens.empty()) return true;
        if (pos + tokens.size() > context_) throw std::out_of_range("prefill beyond the context");
        if (pos == 0) reset_state();
        // MoE: when the prompt crosses a step of decode's replan schedule, each layer's resident set is re-planned in every
        // chunk right after the layer's routing (counts so far, this chunk included), the upload in flight before the card
        // runs the resident pairs (residency never changes a result, only where it is computed)
        bool replan = false;
        if (moe_ && slots_)
            for (uint64_t st = moe_steps_ + 1; st < moe_steps_ + tokens.size() && !replan; ++st) replan = hot_replan_step(st);
        // a short prompt does not wait for the upload (up to slots x layers experts, ~1 s over PCIe x8): its experts run on
        // the CPU and the new residents trickle in during decode, one layer a step
        const bool in_chunk = replan && tokens.size() >= kReplanInPrompt;
        if (replan && !in_chunk) for (int l = 0; l < layers_; ++l) trickle_.push_back(l);
        for (size_t at = 0; at < tokens.size(); ) {
            const uint32_t n = vulkan_prefill_chunk(chunk_, uint32_t(pos + at), uint32_t(tokens.size() - at));
            for (uint32_t i = 0; i < n; ++i)
                if (tokens[at + i] >= vocab_) throw std::out_of_range("token id beyond the vocabulary");
            std::memcpy(ids_.mapped, tokens.data() + at, n * 4);
            const uint32_t in[2] = {0, uint32_t(pos + at)};
            std::memcpy(step_in_.mapped, in, sizeof(in));
            if (moe_) {
                bound_cache(moe_prefill_graphs_, n);
                auto & gs = moe_prefill_graphs_[n];
                if (gs.empty()) for (int l = 0; l <= layers_; ++l) gs.push_back(record_moe_prefill(l, n));
                for (int l = 0; l < layers_; ++l) {
                    gs[size_t(l)]->run();
                    moe_prefill_experts(L_[size_t(l)], n, in_chunk ? l : -1);
                }
                gs[size_t(layers_)]->run();
                for (auto & c : hot_copy_) if (c) c->wait();
                moe_steps_ += n;
                at += n;
                continue;
            }
            bound_cache(prefill_graphs_, n);
            auto & gs = prefill_graphs_[n];
            if (gs.empty()) gs = record_prefill_layers(n);
            for (auto & g : gs) g->run();
            at += n;
        }
        return true;
    }
    // incremental serving (tqserve streams token by token): prefill, then one step per advance; greedy on the card, or
    // temperature / top-k / top-p / penalties over the 16 largest logits on the host (token_sampling.hpp)
    bool incremental() const override { return true; }
    void set_sampling(float temperature, float top_p, int top_k, uint64_t seed, float presence) override {
        sp_.temperature = temperature; sp_.top_p = top_p; sp_.top_k = top_k; sp_.seed = seed; sp_.presence = presence;
        rng_.seed(seed);
    }
    void set_penalties(float repeat, float frequency) override { sp_.repeat = repeat; sp_.frequency = frequency; }
    void set_ignore_eos(bool on) override { ignore_eos_ = on; }
    void set_first_token_hook(std::function<void()> hook) override { first_hook_ = std::move(hook); }
    void spec_begin(const std::vector<uint32_t> & prompt, uint32_t count, int) override {
        if (prompt.empty()) throw std::invalid_argument("empty prompt");
        if (prompt.size() + count > context_) throw std::runtime_error("request exceeds context capacity");
        const auto t0 = std::chrono::steady_clock::now();
        out_.clear();
        if (prompt.size() > 1) prefill_state(std::vector<uint32_t>(prompt.begin(), prompt.end() - 1), 0);
        pos_ = uint32_t(prompt.size()) - 1;
        count_ = count;
        out_.push_back(next_token(prompt.back()));
        if (first_hook_) first_hook_();
        const auto t1 = std::chrono::steady_clock::now();
        prefill_us_ = uint64_t(std::chrono::duration<double, std::micro>(t1 - t0).count());
        decode_start_ = t1;
        steps_ = 1;
    }
    bool spec_advance() override {
        if (out_.empty() || out_.size() >= count_ || (!ignore_eos_ && (out_.back() == eos_ || is_stop(out_.back())))) return false;
        out_.push_back(next_token(out_.back()));
        ++steps_;
        return out_.size() < count_;
    }
    const std::vector<uint32_t> & spec_tokens(int) const override { return out_; }
    std::vector<uint32_t> spec_finish(uint64_t * stats) override {
        if (stats) {
            stats[0] = steps_; stats[1] = 0; stats[2] = 0;
            stats[3] = uint64_t(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - decode_start_).count());
            stats[4] = prefill_us_;
        }
        return std::move(out_);
    }
    void synchronize() override {}
    uint32_t layers() const override { return uint32_t(layers_); }
    uint32_t hidden() const override { return uint32_t(hidden_); }
    uint32_t vocab() const override { return vocab_; }
    uint32_t eos() const override { return eos_; }
    uint32_t context() const override { return context_; }
    std::string kernels() const override { return "vulkan(" + dev_.name() + ", subgroup " + std::to_string(dev_.subgroup()) + ")"; }
    EngineMemory memory_report() const override {
        EngineMemory m;
        m.kv_token = size_t(layers_ / interval_) * kv_heads_ * hd_ * 2 * 2;
        m.kv_device = m.kv_token * context_;
        return m;
    }
    std::string profile(uint32_t token, uint32_t pos) {
        const uint32_t in[2] = {token, pos};
        std::memcpy(step_in_.mapped, in, sizeof(in));
        auto g = record(true, false, true);
        g->run();
        return profile_table(*g);
    }
    // GPU time per kernel of one prefill pass over the first min(n, chunk_) tokens at position 0 (dense models)
    std::string profile_prefill(const std::vector<uint32_t> & tokens) {
        if (moe_) throw std::invalid_argument("prefill profile: dense models only");
        const uint32_t n = uint32_t(std::min<size_t>(chunk_, tokens.size()));
        reset_state();
        std::memcpy(ids_.mapped, tokens.data(), n * 4);
        const uint32_t in[2] = {0, 0};
        std::memcpy(step_in_.mapped, in, sizeof(in));
        auto g = record_prefill(n, true);
        g->run();
        return std::to_string(n) + " tokens, " + profile_table(*g);
    }
    std::string profile_table(Graph & graph) {
        auto * g = &graph;
        const auto & names = g->stamps();
        const auto t = dev_.timestamps(uint32_t(names.size() + 1));
        std::vector<std::pair<std::string, double>> sum;
        double total = 0;
        for (size_t i = 0; i < names.size(); ++i) {
            const double us = double(t[i + 1] - t[i]) * dev_.timestamp_ns() / 1e3;
            total += us;
            auto it = std::find_if(sum.begin(), sum.end(), [&](const auto & e) { return e.first == names[i]; });
            if (it == sum.end()) sum.push_back({names[i], us}); else it->second += us;
        }
        std::sort(sum.begin(), sum.end(), [](const auto & a, const auto & b) { return a.second > b.second; });
        std::string out = "first " + std::to_string(names.size()) + " dispatches of " + std::to_string(g->dispatches()) + ": " +
                          std::to_string(total) + " us\n";
        for (const auto & [n, us] : sum) out += "  " + n + " " + std::to_string(us) + " us\n";
        return out;
    }
    std::pair<double, double> moe_seconds() const { return {moe_gpu_s_, moe_host_s_}; }
    double moe_hit_rate() const { return selections_total_ ? double(hits_total_) / double(selections_total_) : 0.; }
    std::vector<float> last_logits() {
        std::vector<float> v(vocab_);
        dev_.download(logits_, 0, v.data(), v.size() * 4);
        return v;
    }

private:
    static constexpr uint32_t kSpan = 8192;
    SamplingParams sp_;
    std::mt19937_64 rng_{0};
    bool ignore_eos_ = false;
    std::function<void()> first_hook_;
    std::vector<uint32_t> out_;
    uint32_t pos_ = 0, count_ = 0;
    uint64_t steps_ = 0, prefill_us_ = 0;
    std::chrono::steady_clock::time_point decode_start_;
    std::vector<uint32_t> stop_ids_;  // end-of-turn ids besides EOS (the GGUF's eot / eom)
    bool is_stop(uint32_t t) const { return std::find(stop_ids_.begin(), stop_ids_.end(), t) != stop_ids_.end(); }
    // the token after `token` at pos_ (then pos_ advances)
    uint32_t next_token(uint32_t token) {
        const uint32_t greedy = step(token, pos_++, true, nullptr);
        if (sp_.temperature <= 0.f) return greedy;
        const auto l = last_logits();
        std::vector<uint32_t> ids(l.size());
        std::iota(ids.begin(), ids.end(), 0u);
        std::partial_sort(ids.begin(), ids.begin() + 16, ids.end(), [&](uint32_t a, uint32_t b) { return l[a] > l[b]; });
        float top[16];
        for (int i = 0; i < 16; ++i) top[i] = l[ids[size_t(i)]];
        return draw(top_dist(top, ids.data(), sp_, out_), rng_);
    }
    vk::Device dev_;
    MappedGguf map_;
    int layers_, hidden_, ffn_, heads_, kv_heads_, hd_, rot_, kh_, vh_, dk_, dv_, conv_, interval_;
    bool moe_ = false;
    int experts_ = 0, expert_k_ = 0, expert_ff_ = 0;
    Buffer rlog_, nhost_, sh_;
    std::unique_ptr<cpu::SpinPool> pool_;
    cpu::MoeScratch moe_scratch_;
    MoeConfig route_;
    std::vector<std::unique_ptr<Graph>> segments_[2];  // [sample][layer + 1]
    double moe_host_s_ = 0, moe_gpu_s_ = 0;
    // hot experts: slots per eligible layer, a host-written list of the current token's resident hits, their outputs
    int slots_ = 0;
    Buffer sel_, ycpu_;
    Buffer hits_, dout_, xact_, xact_dev_, hact_, hact_dev_, guo_;
    uint64_t moe_steps_ = 0, hits_total_ = 0, selections_total_ = 0;
    std::vector<int> miss_ids_;
    std::vector<std::pair<int, float>> hit_list_, miss_list_;
    std::vector<float> miss_w_;
    uint32_t vocab_, eos_, context_, width_, parts_, chunks_ = 0;
    float eps_, theta_;
    Mat embed_, head_;
    Buffer out_norm_;
    std::vector<Layer> L_;
    Buffer x_, n_, qg_, kb_, vb_, ao_, qkv_, filt_, zb_, ab_, bb_, go_, g_, u_, logits_, pv_, pi_, result_, step_in_, capture_, part_;
    std::unique_ptr<Graph> head_graph_, body_graph_, capture_graph_;
    // prompt processing: activations of up to kChunk tokens (configurable via -ub), row-major [token][features]
    static constexpr uint32_t kChunk = 512;
    uint32_t chunk_ = kChunk;
    static constexpr size_t kReplanInPrompt = 128;  // prompts this long re-plan the resident experts inside the chunks
    std::deque<int> trickle_;                        // layers whose resident set is re-planned in the next decode steps
    Buffer ids_, px_, pn_, pq_, pk_, pv2_, pao_, pqkv_, pf_, pz_, pa_, pb_, pgo_, pg_, pu_;
    std::map<uint32_t, std::vector<std::unique_ptr<Graph>>> prefill_graphs_;
    // the prompt graphs are recorded per chunk length: keep the kGraphLengths most recently used lengths
    static constexpr size_t kGraphLengths = 8;
    std::map<uint32_t, uint64_t> graph_use_;
    uint64_t graph_clock_ = 0;
    template <class Map>
    void bound_cache(Map & m, uint32_t n) { lru_bound(m, graph_use_, graph_clock_, n, kGraphLengths); }
    // MoE prompt chunks: router logits / shared expert out on the card, normed input and logits read back, routed sums back
    Buffer plog_, psh_, pnh_, ploh_, prt_, prt_dev_;
    std::map<uint32_t, std::vector<std::unique_ptr<Graph>>> moe_prefill_graphs_;
    Buffer hot_stage_[2];
    std::unique_ptr<Graph> hot_copy_[2];
    struct { std::vector<cpu::Xq> xq, hq; std::vector<int> ids; std::vector<float> w; } pmoe_;
    // resident experts in prompt chunks: gate / up and down outputs of every pair (host: the CPU writes its pairs, the card
    // its own), packed int8 activations, tile and pair lists
    Buffer pgu_, py_, pxq_, pxq_dev_, phq_, phq_dev_, ptiles_, ptiles_dev_, ppairs_, ppairs_dev_;

    // split: Q6_K / Q8_0 in the 16-byte-aligned split layouts (vk_layout.hpp) the matvec / matmul kernels read; the
    // embedding stays in the file layout (the embed shaders read that)
    Mat matrix(const std::string & name, int cols, int rows, bool split = true) {
        const auto & t = map_.file().tensors.at(name);
        if (t.ne != std::vector<uint64_t>{uint64_t(cols), uint64_t(rows)})
            throw std::invalid_argument("qwen35 tensor shape: " + name + " " + gguf_shape_string(t));
        if (!vulkan_matrix_type(t.type))
            throw std::invalid_argument("not built for Vulkan: " + name + " has weight type " + std::to_string(t.type));
        Mat m;
        m.type = t.type; m.cols = uint32_t(cols); m.rows = uint32_t(rows); m.words = row_words(t.type, m.cols);
        const auto bytes = map_.tensor(name);
        if (split && t.type == GGML_Q8_0) {
            const size_t blocks = size_t(rows) * cols / 32;
            const auto q8 = vk::q8_split(reinterpret_cast<const unsigned char *>(bytes.data), blocks);
            m.d_word = vk::q8_d_word(blocks);
            m.buf = dev_.device_buffer(q8.size());
            dev_.upload(m.buf, 0, q8.data(), q8.size());
            return m;
        }
        if (split && t.type == GGML_Q6_K) {
            const size_t blocks = size_t(rows) * cols / 256;
            const auto split = vk::q6k_split(reinterpret_cast<const unsigned char *>(bytes.data), blocks);
            vk::q6k_regions(blocks, m.scales_word, m.d_word);
            m.buf = dev_.device_buffer(split.size());
            dev_.upload(m.buf, 0, split.data(), split.size());
            return m;
        }
        m.buf = dev_.device_buffer(bytes.size);
        dev_.upload(m.buf, 0, bytes.data, bytes.size);
        return m;
    }
    // one MoE layer: router (+ shared gate row) and shared expert on the card; routed experts stay in the mapped file
    void moe_layer(Layer & L, const std::string & p) {
        const auto & f = map_.file().tensors;
        {
            const auto & r = f.at(p + "ffn_gate_inp.weight"), & g = f.at(p + "ffn_gate_inp_shexp.weight");
            if (r.type != GGML_F32 || g.type != GGML_F32 || r.ne != std::vector<uint64_t>{uint64_t(hidden_), uint64_t(experts_)})
                throw std::invalid_argument("not built for Vulkan: " + p + "ffn_gate_inp is not F32 [hidden, experts]");
            const auto rb = map_.tensor(p + "ffn_gate_inp.weight"), gb = map_.tensor(p + "ffn_gate_inp_shexp.weight");
            Mat & m = L.router;
            m.type = GGML_F32; m.cols = uint32_t(hidden_); m.rows = uint32_t(experts_ + 1); m.words = m.cols;
            m.buf = dev_.device_buffer(rb.size + gb.size);
            dev_.upload(m.buf, 0, rb.data, rb.size);
            dev_.upload(m.buf, rb.size, gb.data, gb.size);
        }
        L.sh_gate = matrix(p + "ffn_gate_shexp.weight", hidden_, ffn_);
        L.sh_up = matrix(p + "ffn_up_shexp.weight", hidden_, ffn_);
        L.sh_down = matrix(p + "ffn_down_shexp.weight", ffn_, hidden_);
        auto & b = L.bank;
        b.hidden = hidden_; b.ff = expert_ff_;
        auto bank = [&](const char * name, uint32_t & type, const uint8_t *& data, int64_t & bytes, int cols, int rows) {
            const auto & t = f.at(p + name);
            if (t.ne != std::vector<uint64_t>{uint64_t(cols), uint64_t(rows), uint64_t(experts_)})
                throw std::invalid_argument("qwen35moe expert shape: " + p + name + " " + gguf_shape_string(t));
            type = t.type;
            data = reinterpret_cast<const uint8_t *>(map_.tensor(p + name).data);
            bytes = int64_t(t.bytes / uint64_t(experts_));
        };
        bank("ffn_gate_exps.weight", b.gate_type, b.gate, b.gate_bytes, hidden_, expert_ff_);
        bank("ffn_up_exps.weight", b.up_type, b.up, b.up_bytes, hidden_, expert_ff_);
        bank("ffn_down_exps.weight", b.down_type, b.down, b.down_bytes, expert_ff_, hidden_);
        if (!cpu::expert_bank_supported(b))
            throw std::invalid_argument("not built for Vulkan: " + p + " expert types (the CPU experts read Q2_K .. Q6_K)");
    }
    // the VRAM left after the dense model, its buffers and a margin, split evenly over the layers whose expert formats the
    // GPU expert rows read (kq_rows.comp: gate = up type and down in Q4_K / Q5_K / Q6_K, rows of at most 2048 columns)
    void plan_expert_pools(uint32_t) {
        auto kq = [](uint32_t t) { return t == GGML_Q4_K || t == GGML_Q5_K || t == GGML_Q6_K; };
        int eligible = 0;
        for (auto & L : L_) {
            const auto & b = L.bank;
            L.gpu_experts = b.gate_type == b.up_type && kq(b.gate_type) && kq(b.down_type) && hidden_ <= 2048 && expert_ff_ <= 2048 &&
                            hidden_ % 256 == 0 && expert_ff_ % 256 == 0;
            eligible += L.gpu_experts;
        }
        const size_t margin = size_t(640) << 20, heap = dev_.device_heap(), used = dev_.device_bytes();
        const size_t per_expert = size_t(L_[0].bank.gate_bytes + L_[0].bank.up_bytes + L_[0].bank.down_bytes);
        slots_ = eligible && heap > used + margin ? int(std::min<size_t>(size_t(experts_), (heap - used - margin) / per_expert / size_t(eligible))) : 0;
        for (auto & L : L_) {
            if (!L.gpu_experts || !slots_) { L.gpu_experts = false; L.hot = HotExperts(experts_, 0); continue; }
            L.hot = HotExperts(experts_, slots_);
            L.gu_pool = dev_.device_buffer(size_t(slots_) * size_t(L.bank.gate_bytes + L.bank.up_bytes));
            L.down_pool = dev_.device_buffer(size_t(slots_) * size_t(L.bank.down_bytes));
        }
        // int8 activations for the card: [q | d | sums16], host-written, copied to the device by each expert graph
        const size_t xa = size_t(hidden_) + size_t(hidden_) / 256 * 4 + size_t(hidden_) / 16 * 2;
        const size_t ha = 8 * (size_t(expert_ff_) + size_t(expert_ff_) / 256 * 4 + size_t(expert_ff_) / 16 * 2);
        xact_ = dev_.host_buffer(xa); xact_dev_ = dev_.device_buffer(xa);
        hact_ = dev_.host_buffer(ha); hact_dev_ = dev_.device_buffer(ha);
        guo_ = dev_.host_buffer(size_t(8) * 2 * expert_ff_ * 4);
        note += "; " + std::to_string(slots_) + " hot expert slots per layer on the card (" + std::to_string(eligible) + " layers)";
    }
    // the gate and up rows of layer l's resident experts on xact_ (the host's int8 activation) into guo_, with the CPU
    // experts' arithmetic (kq_rows.comp); their down rows run at the start of the next segment
    std::unique_ptr<Graph> record_experts(int l) {
        auto g = std::make_unique<Graph>(dev_);
        const auto & P = L_[size_t(l)];
        const uint32_t cols = uint32_t(hidden_), rows = uint32_t(2 * expert_ff_), type = P.bank.gate_type;
        g->copy(xact_, 0, xact_dev_, 0, xact_.bytes);
        const size_t qb = cols, db = cols / 256 * 4, sb = cols / 16 * 2;
        const uint32_t push[4] = {cols, rows, uint32_t(cpu::kq_row_bytes(type, int(cols))), 0};
        const uint32_t per_wg = 64 / (cols / 32);
        g->dispatch(dev_.pipeline(std::string("kq_rows_") + type_suffix(type)),
                    {P.gu_pool, Arg(xact_dev_, 0, qb), guo_, hits_, Arg(xact_dev_, qb, db), Arg(xact_dev_, qb + db, sb), P.gu_pool}, push,
                    sizeof(push), (rows + per_wg - 1) / per_wg, 1, 8);
        g->finish();
        return g;
    }
    // one activation (cpu::Xq) into an [q | d | sums16] region set: slot `at` of `count`
    static void pack_xq(const cpu::Xq & x, unsigned char * base, size_t at, size_t count) {
        const size_t c = size_t(x.cols);
        std::memcpy(base + at * c, x.q.data(), c);
        std::memcpy(base + count * c + at * (c / 256) * 4, x.d.data(), c / 256 * 4);
        std::memcpy(base + count * c + count * (c / 256) * 4 + at * (c / 16) * 2, x.sum16.data(), c / 16 * 2);
    }
    std::vector<std::unique_ptr<Graph>> expert_graphs_;
    uint32_t step_moe(bool sample) {
        if (expert_graphs_.empty())
            for (int l = 0; l < layers_; ++l) expert_graphs_.push_back(L_[size_t(l)].gpu_experts ? record_experts(l) : nullptr);
        if (slots_ && hot_replan_step(moe_steps_)) {  // decode's schedule: the same trickle, one layer a step
            trickle_.clear();
            for (int l = 0; l < layers_; ++l) trickle_.push_back(l);
        }
        if (!trickle_.empty()) {
            const int l = trickle_.front();
            trickle_.pop_front();
            replan_layer_async(L_[size_t(l)], l);  // in the queue before any graph that reads the new slots
        }
        ++moe_steps_;
        auto & segs = segments_[sample ? 1 : 0];
        if (segs.empty()) for (int l = 0; l <= layers_; ++l) segs.push_back(record_segment(l, sample));
        const int H = hidden_, F = expert_ff_;
        auto & S = moe_scratch_;
        for (int l = 0; l < layers_; ++l) {
            const auto t0 = std::chrono::steady_clock::now();
            segs[size_t(l)]->run();
            const auto t1 = std::chrono::steady_clock::now();
            const float * logits = static_cast<const float *>(rlog_.mapped);
            const MoeSelection sel = moe_route(route_, logits, nullptr);
            auto & L = L_[size_t(l)];
            // the selection splits into experts resident on the card and the rest; both use the same int8 activation and
            // integer arithmetic, and the weighted sum runs on the host in selection order, so placement never changes it
            L.hot.split(sel.ids.data(), sel.weights.data(), expert_k_, hit_list_, miss_list_);
            const int nh = int(hit_list_.size()), nm = int(miss_list_.size());
            hits_total_ += uint64_t(nh); selections_total_ += uint64_t(expert_k_);
            cpu::quantize_x(static_cast<const float *>(nhost_.mapped), H, S.xq);
            {  // always written: the next segment's down rows read the count (0: nothing on the card)
                uint32_t hits[17] = {uint32_t(nh)};
                for (int i = 0; i < nh; ++i) hits[1 + i] = uint32_t(hit_list_[size_t(i)].first);
                std::memcpy(hits_.mapped, hits, sizeof(hits));
            }
            if (nh) {
                pack_xq(S.xq, static_cast<unsigned char *>(xact_.mapped), 0, 1);
                expert_graphs_[size_t(l)]->submit_fenced();
            }
            miss_ids_.clear();
            for (const auto & [e, wt] : miss_list_) miss_ids_.push_back(e);
            S.gu.resize(size_t(nm) * 2 * F);
            S.hq.resize(size_t(std::max(nm, nh)));
            if (nm) {
                cpu::expert_gate_up(L.bank, S.xq, miss_ids_.data(), nm, S.gu.data(), *pool_);
                for (int i = 0; i < nm; ++i) cpu::expert_activation(S.gu.data() + size_t(i) * 2 * F, F, S.hq[size_t(i)]);
            }
            if (nh) {
                expert_graphs_[size_t(l)]->wait();
                const float * gu = static_cast<const float *>(guo_.mapped);
                cpu::Xq hq;
                for (int i = 0; i < nh; ++i) {
                    cpu::expert_activation(gu + size_t(i) * 2 * F, F, hq);
                    pack_xq(hq, static_cast<unsigned char *>(hact_.mapped), size_t(i), 8);
                }
            }
            // the misses' down rows into ycpu_; the hits' down rows and the weighted sum run at the start of the next segment
            if (nm) cpu::expert_down(L.bank, S.hq.data(), miss_ids_.data(), nm, static_cast<float *>(ycpu_.mapped), *pool_);
            uint32_t order[17] = {uint32_t(expert_k_)};
            float * sw = reinterpret_cast<float *>(order + 9);
            for (int i = 0, hi = 0, mi = 0; i < expert_k_; ++i) {
                const int e = sel.ids[size_t(i)];
                const bool hit = L.gpu_experts && L.hot.slot_of[size_t(e)] >= 0;
                order[1 + i] = hit ? 0x100u | uint32_t(hi++) : uint32_t(mi++);
                sw[i] = sel.weights[size_t(i)];
            }
            std::memcpy(sel_.mapped, order, sizeof(order));
            moe_gpu_s_ += std::chrono::duration<double>(t1 - t0).count();
            moe_host_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        }
        segs[size_t(layers_)]->run();
        if (!sample) return 0;
        uint32_t next;
        std::memcpy(&next, result_.mapped, 4);
        return next;
    }
    // MoE decode: segment l < layers adds layer l - 1's MoE output and runs layer l up to its router and shared expert;
    // segment `layers` adds the last MoE output and runs the head
    std::unique_ptr<Graph> record_segment(int l, bool head) {
        auto g = std::make_unique<Graph>(dev_);
        const uint32_t ap[2] = {uint32_t(hidden_), uint32_t(experts_)};
        if (l == 0) {
            const uint32_t ep[2] = {embed_.cols, embed_.words};
            g->dispatch(dev_.pipeline(std::string("embed_") + type_suffix(embed_.type)), {embed_.buf, x_, step_in_},
                        ep, sizeof(ep), 1);
        } else {
            const auto & P = L_[size_t(l - 1)];
            if (P.gpu_experts) {  // the previous layer's resident experts' down rows (hits_, activations in hact_)
                const auto & b = P.bank;
                g->copy(hact_, 0, hact_dev_, 0, hact_.bytes);
                const uint32_t cols = uint32_t(expert_ff_), rows = uint32_t(hidden_);
                const size_t qb = 8 * size_t(cols), db = 8 * size_t(cols) / 256 * 4, sb = 8 * size_t(cols) / 16 * 2;
                const uint32_t push[4] = {cols, rows, uint32_t(cpu::kq_row_bytes(b.down_type, int(cols))), 1};
                const uint32_t per_wg = 64 / (cols / 32);
                g->dispatch(dev_.pipeline(std::string("kq_rows_") + type_suffix(b.down_type)),
                            {P.down_pool, Arg(hact_dev_, 0, qb), dout_, hits_, Arg(hact_dev_, qb, db), Arg(hact_dev_, qb + db, sb), P.down_pool},
                            push, sizeof(push), (rows + per_wg - 1) / per_wg, 1, 8);
            }
            g->dispatch(dev_.pipeline("moe_combine"), {x_, ycpu_, dout_, sel_, sh_, rlog_}, ap, sizeof(ap), (hidden_ + 63) / 64);
        }
        if (l == layers_) {
            if (head) {
                norm(*g, x_, n_, out_norm_, hidden_, 1, 0, 0, 1, eps_, 1.f);
                matvec(*g, head_, n_, logits_, false);
                const uint32_t a0[3] = {vocab_, kSpan, 0}, a1[3] = {parts_, 0, 1};
                g->dispatch(dev_.pipeline("argmax"), {logits_, pv_, pi_, result_}, a0, sizeof(a0), parts_);
                g->dispatch(dev_.pipeline("argmax"), {logits_, pv_, pi_, result_}, a1, sizeof(a1), 1);
            }
            g->finish();
            return g;
        }
        auto & L = L_[size_t(l)];
        norm(*g, x_, n_, L.attn_norm, hidden_, 1, 0, 0, 1, eps_, 1.f);
        if (L.attention) attention(*g, L); else gdn(*g, L);
        norm(*g, x_, n_, L.post_norm, hidden_, 1, 0, 0, 1, eps_, 1.f);
        matvec(*g, L.router, n_, rlog_, false); g->parallel();
        matvec(*g, L.sh_gate, n_, g_, false); g->parallel();
        matvec(*g, L.sh_up, n_, u_, false);
        g->copy(n_, 0, nhost_, 0, size_t(hidden_) * 4);
        const uint32_t n = uint32_t(ffn_);
        g->dispatch(dev_.pipeline("silu_mul"), {g_, u_}, &n, 4, (n + 63) / 64);
        matvec(*g, L.sh_down, g_, sh_, false);
        g->finish();
        return g;
    }
    bool glu_type(const std::string & p) const {
        const auto & f = map_.file().tensors;
        const uint32_t t = f.at(p + "ffn_gate.weight").type;
        return t == f.at(p + "ffn_up.weight").type && (t == GGML_Q4_K || t == GGML_Q5_K);
    }
    Mat glu_matrix(const std::string & p) {
        Mat m;
        for (const char * part : {"ffn_gate.weight", "ffn_up.weight"}) {
            const auto & t = map_.file().tensors.at(p + part);
            if (t.ne != std::vector<uint64_t>{uint64_t(hidden_), uint64_t(ffn_)})
                throw std::invalid_argument("qwen35 tensor shape: " + p + part + " " + gguf_shape_string(t));
        }
        const auto g = map_.tensor(p + "ffn_gate.weight"), u = map_.tensor(p + "ffn_up.weight");
        m.type = map_.file().tensors.at(p + "ffn_gate.weight").type;
        m.cols = uint32_t(hidden_); m.rows = uint32_t(ffn_); m.words = row_words(m.type, m.cols);
        m.buf = dev_.device_buffer(g.size + u.size);
        dev_.upload(m.buf, 0, g.data, g.size);
        dev_.upload(m.buf, g.size, u.data, u.size);
        return m;
    }
    Buffer vector(const std::string & name, size_t n) {
        const auto & t = map_.file().tensors.at(name);
        size_t count = 1;
        for (auto d : t.ne) count *= size_t(d);
        if (count != n || (t.type != GGML_F32 && t.type != GGML_F16 && t.type != GGML_BF16))
            throw std::invalid_argument("qwen35 vector shape / type: " + name);
        std::vector<float> v(n);
        dequantize_host(t.type, map_.tensor(name).data, v.data(), int64_t(n));
        Buffer b = dev_.device_buffer(n * 4);
        dev_.upload(b, 0, v.data(), n * 4);
        return b;
    }
    void reset_state() {
        for (auto & L : L_)
            if (!L.attention) { dev_.fill_zero(L.hist); dev_.fill_zero(L.state); }
    }

    // ---- recording ----
    void matvec(Graph & g, const Mat & m, const Buffer & in, const Buffer & out, bool accumulate) {
        const uint32_t per = m.type == GGML_F32 ? 1 : rows_per_group(m), groups = (m.rows + per - 1) / per;
        const uint32_t gx = groups <= 65535 ? groups : 32768, gy = (groups + gx - 1) / gx;
        const uint32_t acc = accumulate ? 1u : 0u;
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
        if (m.type == GGML_F32)
            g.dispatch(dev_.pipeline(std::string("matvec_") + type_suffix(m.type)), {m.buf, in, out}, push, sizeof(push), gx, gy);
        else
            g.dispatch(dev_.pipeline(std::string("mvk_") + type_suffix(m.type) + "_r" + std::to_string(per)), {m.buf, in, out, m.buf}, push,
                       sizeof(push), gx, gy);
    }
    void norm(Graph & g, const Buffer & in, const Buffer & out, const Buffer & w, uint32_t n, uint32_t segments, uint32_t in_stride,
              uint32_t out_stride, uint32_t mode, float eps, float scale, size_t in_off = 0, uint32_t tokens = 1, uint32_t tok_stride = 0) {
        struct { uint32_t n, in_stride, out_stride, mode; float eps, scale; uint32_t tok_in, tok_out; } push{
            n, in_stride, out_stride, mode, eps, scale, tok_stride, tok_stride};
        g.dispatch(dev_.pipeline("norm"), {Arg(in, in_off * 4, 0), Arg(out, in_off * 4, 0), w}, &push, sizeof(push), segments, tokens);
    }
    void rope(Graph & g, const Buffer & x, uint32_t heads, uint32_t stride) {
        struct { uint32_t heads, stride, rot; float log2_theta; } push{heads, stride, uint32_t(rot_), std::log2(theta_)};
        g.dispatch(dev_.pipeline("rope"), {x, step_in_}, &push, sizeof(push), (heads * rot_ / 2 + 63) / 64);
    }
    void attention(Graph & g, Layer & L) {
        const Buffer & n = n_;
        matvec(g, L.q, n, qg_, false); g.parallel();
        matvec(g, L.k, n, kb_, false); g.parallel();
        matvec(g, L.v, n, vb_, false);
        g.barrier();
        norm(g, qg_, qg_, L.q_norm, hd_, heads_, 2 * hd_, 2 * hd_, 1, eps_, 1.f); g.parallel();
        norm(g, kb_, kb_, L.k_norm, hd_, kv_heads_, hd_, hd_, 1, eps_, 1.f);
        rope(g, qg_, heads_, 2 * hd_); g.parallel();
        rope(g, kb_, kv_heads_, hd_);
        const uint32_t width = uint32_t(kv_heads_ * hd_);
        g.dispatch(dev_.pipeline("kv_store"), {kb_, vb_, L.kc, L.vc, step_in_}, &width, 4, (width + 63) / 64);
        // split over the context in chunks of 128 positions (flash decoding), then merged; chunks past the position exit
        struct { uint32_t heads, kv_heads, hd, q_stride, chunks; float scale; } push{uint32_t(heads_), uint32_t(kv_heads_), uint32_t(hd_),
                                                                                     uint32_t(2 * hd_), chunks_, 1.f / std::sqrt(float(hd_))};
        g.dispatch(dev_.pipeline("attention_split"), {qg_, L.kc, L.vc, part_, step_in_}, &push, sizeof(push), heads_, chunks_);
        const uint32_t mp[4] = {uint32_t(heads_), uint32_t(hd_), uint32_t(2 * hd_), chunks_};
        g.dispatch(dev_.pipeline("attention_merge"), {qg_, part_, ao_, step_in_}, mp, sizeof(mp), heads_);
        matvec(g, L.o, ao_, x_, true);
    }
    void gdn(Graph & g, Layer & L) {
        matvec(g, L.qkv, n_, qkv_, false); g.parallel();
        matvec(g, L.z, n_, zb_, false); g.parallel();
        matvec(g, L.alpha, n_, ab_, false); g.parallel();
        matvec(g, L.beta, n_, bb_, false);
        const uint32_t cp[2] = {width_, uint32_t(conv_)};
        g.dispatch(dev_.pipeline("gdn_conv"), {qkv_, L.hist, L.conv_w, filt_}, cp, sizeof(cp), (width_ + 63) / 64);
        norm(g, filt_, filt_, filt_, dk_, kh_, dk_, dk_, 2, 1e-6f, 1.f / std::sqrt(float(dk_))); g.parallel();
        norm(g, filt_, filt_, filt_, dk_, kh_, dk_, dk_, 2, 1e-6f, 1.f, size_t(kh_) * dk_);
        constexpr uint32_t rows = 8;
        const uint32_t dp[5] = {uint32_t(kh_), uint32_t(vh_), uint32_t(dk_), uint32_t(dv_), rows};
        g.dispatch(dev_.pipeline("gdn_delta"), {filt_, ab_, bb_, L.a, L.dt_bias, L.state, go_}, dp, sizeof(dp), vh_, dv_ / rows);
        struct { uint32_t dv; float eps; } op{uint32_t(dv_), eps_};
        g.dispatch(dev_.pipeline("gdn_out"), {go_, zb_, L.ssm_norm}, &op, sizeof(op), vh_);
        matvec(g, L.out, go_, x_, true);
    }
    // Y[t] (+)= W X[t] for n tokens; rows [first, first + rows) of m (the GLU buffer holds gate then up rows)
    void matmul(Graph & g, const Mat & m, const Buffer & in, const Buffer & out, uint32_t n, bool accumulate, uint32_t first = 0,
                uint32_t rows = 0) {
        rows = rows ? rows : m.rows;
        const bool q6 = m.type == GGML_Q6_K;
        if ((q6 || m.type == GGML_Q8_0) && first) throw std::logic_error("split-layout matmul over a row range");
        const size_t off = size_t(first) * m.words * (m.type == GGML_Q4_K || m.type == GGML_Q5_K ? 4 : 2);
        const uint32_t push[7] = {m.cols, rows, m.words, n, accumulate ? 1u : 0u, m.scales_word, m.d_word};
        // 128 rows or more: the shared-memory GEMM (128 rows x 128 tokens a workgroup, every weight decoded once per tile;
        // test-vulkan-ops --bench-gemm, 512 tokens: Q4_K 3.6-4.0 TFLOP/s, Q5_K 3.6, Q6_K 2.7-3.5, Q8_0 3.7). Fewer rows
        // (GDN alpha / beta: 32) would leave the card idle in it: 32 rows x 4 tokens a workgroup, one 16-column chunk a lane
        const std::string sfx = q6 ? "q6s" : m.type == GGML_Q8_0 ? "q8s" : type_suffix(m.type);
        // up to 64 tokens: 64-token tiles (24 tokens: 1.1-1.2 TFLOP/s vs 0.5-0.7 in 128-token tiles)
        if (rows >= 128 && rows % 4 == 0 && n <= 64)
            g.dispatch(dev_.pipeline("gemm64_" + sfx), {Arg(m.buf, off, 0), in, out}, push, sizeof(push), (rows + 127) / 128, (n + 63) / 64);
        else if (rows >= 128 && rows % 4 == 0)
            g.dispatch(dev_.pipeline("gemm_" + sfx), {Arg(m.buf, off, 0), in, out}, push, sizeof(push), (rows + 127) / 128, (n + 127) / 128);
        else if (m.cols <= 16 * 256)
            g.dispatch(dev_.pipeline("mms_" + sfx), {Arg(m.buf, off, 0), in, out}, push, sizeof(push), (rows + 31) / 32, (n + 3) / 4);
        else if (q6)
            g.dispatch(dev_.pipeline("mm8_q6s"), {m.buf, in, out}, push, sizeof(push), (rows + 63) / 64, (n + 63) / 64);
        else if (m.type == GGML_Q8_0)
            g.dispatch(dev_.pipeline("mm2_q8s"), {m.buf, in, out}, push, sizeof(push), (rows + 127) / 128, (n + 31) / 32);
        else
            g.dispatch(dev_.pipeline(std::string("mm2_") + type_suffix(m.type)), {Arg(m.buf, off, 0), in, out}, push, sizeof(push),
                       (rows + 127) / 128, (n + 31) / 32);
    }
    // attention or Gated DeltaNet of n prompt tokens (pn_ in, added into px_)
    void prefill_mixer(Graph & g, Layer & L, uint32_t n) {
        if (L.attention) {
            matmul(g, L.q, pn_, pq_, n, false); g.parallel();
            matmul(g, L.k, pn_, pk_, n, false); g.parallel();
            matmul(g, L.v, pn_, pv2_, n, false);
            g.barrier();
            norm(g, pq_, pq_, L.q_norm, hd_, n * heads_, 2 * hd_, 2 * hd_, 1, eps_, 1.f); g.parallel();
            norm(g, pk_, pk_, L.k_norm, hd_, n * kv_heads_, hd_, hd_, 1, eps_, 1.f);
            struct { uint32_t heads, stride, rot; float log2_theta; uint32_t n, token_stride; } rq{
                uint32_t(heads_), uint32_t(2 * hd_), uint32_t(rot_), std::log2(theta_), n, uint32_t(heads_ * 2 * hd_)},
                rk{uint32_t(kv_heads_), uint32_t(hd_), uint32_t(rot_), std::log2(theta_), n, uint32_t(kv_heads_ * hd_)};
            g.dispatch(dev_.pipeline("rope_batch"), {pq_, step_in_}, &rq, sizeof(rq), (heads_ * rot_ / 2 + 63) / 64, n); g.parallel();
            g.dispatch(dev_.pipeline("rope_batch"), {pk_, step_in_}, &rk, sizeof(rk), (kv_heads_ * rot_ / 2 + 63) / 64, n);
            const uint32_t kp[2] = {uint32_t(kv_heads_ * hd_), n};
            g.dispatch(dev_.pipeline("kv_store_batch"), {pk_, pv2_, L.kc, L.vc, step_in_}, kp, sizeof(kp), (kp[0] * n + 63) / 64);
            struct { uint32_t heads, kv_heads, hd, q_stride; float scale; } ap{uint32_t(heads_), uint32_t(kv_heads_), uint32_t(hd_),
                                                                               uint32_t(2 * hd_), 1.f / std::sqrt(float(hd_))};
            g.dispatch(dev_.pipeline("attention_prefill"), {pq_, L.kc, L.vc, pao_, step_in_}, &ap, sizeof(ap), heads_, n);
            matmul(g, L.o, pao_, px_, n, true);
        } else {
            matmul(g, L.qkv, pn_, pqkv_, n, false); g.parallel();
            matmul(g, L.z, pn_, pz_, n, false); g.parallel();
            matmul(g, L.alpha, pn_, pa_, n, false); g.parallel();
            matmul(g, L.beta, pn_, pb_, n, false);
            const uint32_t cp[3] = {width_, uint32_t(conv_), n};
            g.dispatch(dev_.pipeline("gdn_conv_batch"), {pqkv_, L.hist, L.conv_w, pf_}, cp, sizeof(cp), (width_ + 63) / 64);
            norm(g, pf_, pf_, pf_, dk_, kh_, dk_, dk_, 2, 1e-6f, 1.f / std::sqrt(float(dk_)), 0, n, width_); g.parallel();
            norm(g, pf_, pf_, pf_, dk_, kh_, dk_, dk_, 2, 1e-6f, 1.f, size_t(kh_) * dk_, n, width_);
            constexpr uint32_t rows = 8;
            const uint32_t dp[7] = {uint32_t(kh_), uint32_t(vh_), uint32_t(dk_), uint32_t(dv_), rows, n, width_};
            g.dispatch(dev_.pipeline("gdn_delta_batch"), {pf_, pa_, pb_, L.a, L.dt_bias, L.state, pgo_}, dp, sizeof(dp), vh_, dv_ / rows);
            struct { uint32_t dv; float eps; } op{uint32_t(dv_), eps_};
            g.dispatch(dev_.pipeline("gdn_out"), {pgo_, pz_, L.ssm_norm}, &op, sizeof(op), vh_ * n);
            matmul(g, L.out, pgo_, px_, n, true);
        }
    }
    // MoE prompt chunk: graph l (< layers) adds layer l - 1's MoE output (routed sum from the host + gated shared expert)
    // and runs layer l up to its router logits and shared expert for the n tokens; graph `layers` adds the last one
    std::unique_ptr<Graph> record_moe_prefill(int l, uint32_t n) {
        auto g = std::make_unique<Graph>(dev_);
        const uint32_t H = uint32_t(hidden_), E1 = uint32_t(experts_ + 1);
        if (l == 0) {
            const uint32_t ep[2] = {embed_.cols, embed_.words};
            g->dispatch(dev_.pipeline(std::string("embed_batch_") + type_suffix(embed_.type)), {embed_.buf, px_, ids_}, ep, sizeof(ep), n);
        } else {
            g->copy(prt_, 0, prt_dev_, 0, size_t(n) * H * 4);
            const uint32_t cp[3] = {H, E1, n}, groups = (H * n + 63) / 64;
            g->dispatch(dev_.pipeline("moe_combine_batch"), {px_, prt_dev_, psh_, plog_}, cp, sizeof(cp), std::min(groups, 32768u),
                        (groups + 32767) / 32768);
        }
        if (l < layers_) {
            auto & L = L_[size_t(l)];
            norm(*g, px_, pn_, L.attn_norm, hidden_, n, hidden_, hidden_, 1, eps_, 1.f);
            prefill_mixer(*g, L, n);
            norm(*g, px_, pn_, L.post_norm, hidden_, n, hidden_, hidden_, 1, eps_, 1.f);
            matmul(*g, L.router, pn_, plog_, n, false); g->parallel();
            matmul(*g, L.sh_gate, pn_, pg_, n, false); g->parallel();
            matmul(*g, L.sh_up, pn_, pu_, n, false);
            g->copy(pn_, 0, pnh_, 0, size_t(n) * H * 4);
            const uint32_t sn = uint32_t(ffn_) * n, sg = (sn + 63) / 64;
            g->dispatch(dev_.pipeline("silu_mul"), {pg_, pu_}, &sn, 4, std::min(sg, 32768u), (sg + 32767) / 32768);
            matmul(*g, L.sh_down, pg_, psh_, n, false);
            g->copy(plog_, 0, ploh_, 0, size_t(n) * E1 * 4);
        }
        g->finish();
        return g;
    }
    // routed experts of n prompt tokens on the CPU: per token route + int8 input, then the batched stages (each expert's
    // rows read once per chunk, every token's arithmetic that of a decode step's CPU expert); the sums into prt_
    // layer L's new resident experts (HotExperts::replan) uploaded without stalling: the bytes copied into a host staging
    // buffer by the pool, one command buffer of copies submitted with its own fence (two buffers, alternating by layer)
    void replan_layer_async(Layer & L, int l) {
        if (!L.gpu_experts) return;
        const auto & b = L.bank;
        const size_t gub = size_t(b.gate_bytes + b.up_bytes), per = gub + size_t(b.down_bytes);
        const int which = l & 1;
        auto & stage = hot_stage_[which];
        if (!stage.buffer) {  // the largest layer's resident set (expert sizes differ by layer: Q5_K or Q6_K down rows)
            size_t most = 0;
            for (const auto & P : L_) most = std::max(most, size_t(P.bank.gate_bytes + P.bank.up_bytes + P.bank.down_bytes));
            stage = dev_.host_buffer(size_t(slots_) * most);
        }
        if (stage.bytes < size_t(slots_) * per) throw std::logic_error("hot expert staging buffer too small");
        if (hot_copy_[which]) hot_copy_[which]->wait();
        struct Region { const uint8_t * src; size_t at; const Buffer * dst; size_t dst_at, bytes; };
        std::vector<Region> regions;
        size_t at = 0;
        for (const auto & [e, sl] : L.hot.replan()) {
            regions.push_back({b.gate + e * b.gate_bytes, at, &L.gu_pool, size_t(sl) * gub, size_t(b.gate_bytes)}); at += size_t(b.gate_bytes);
            regions.push_back({b.up + e * b.up_bytes, at, &L.gu_pool, size_t(sl) * gub + size_t(b.gate_bytes), size_t(b.up_bytes)}); at += size_t(b.up_bytes);
            regions.push_back({b.down + e * b.down_bytes, at, &L.down_pool, size_t(sl) * size_t(b.down_bytes), size_t(b.down_bytes)}); at += size_t(b.down_bytes);
        }
        if (regions.empty()) return;
        std::atomic<size_t> next{0};
        char * dst = static_cast<char *>(stage.mapped);
        pool_->run([&](int) {
            for (size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < regions.size();)
                std::memcpy(dst + regions[i].at, regions[i].src, regions[i].bytes);
        });
        hot_copy_[which] = std::make_unique<Graph>(dev_);
        for (const auto & r : regions) { hot_copy_[which]->copy(stage, r.at, *r.dst, r.dst_at, r.bytes); hot_copy_[which]->parallel(); }
        hot_copy_[which]->barrier();  // the copies visible to later submissions' shaders (a fence alone does not do that)
        hot_copy_[which]->submit_fenced();
    }
    // one activation set (cpu::Xq per row) into [q | d | sums16] regions of `count` rows at `base`
    static void pack_rows(const cpu::Xq * x, size_t rows, unsigned char * base, size_t count) {
        for (size_t i = 0; i < rows; ++i) pack_xq(x[i], base, i, count);
    }
    // the resident experts' pairs of a chunk, grouped by slot into tiles of at most 64 (kq_gemm.comp); act(p): the
    // activation row of pair p
    template <class Act>
    uint32_t build_tiles(const Layer & L, const std::vector<int> & hit_pairs, Act act) {
        std::vector<std::vector<int>> by_slot(static_cast<size_t>(slots_));
        for (int p : hit_pairs) by_slot[size_t(L.hot.slot_of[size_t(pmoe_.ids[size_t(p)])])].push_back(p);
        auto * tiles = static_cast<uint32_t *>(ptiles_.mapped);
        auto * list = static_cast<uint32_t *>(ppairs_.mapped);
        uint32_t nt = 0, at = 0;
        for (int sl = 0; sl < slots_; ++sl) {
            const auto & v = by_slot[size_t(sl)];
            for (size_t i = 0; i < v.size(); i += 64) {
                const uint32_t cnt = uint32_t(std::min<size_t>(64, v.size() - i));
                tiles[4 * nt] = uint32_t(sl); tiles[4 * nt + 1] = at; tiles[4 * nt + 2] = cnt; tiles[4 * nt + 3] = 0;
                for (uint32_t k = 0; k < cnt; ++k) { list[2 * (at + k)] = act(v[i + k]); list[2 * (at + k) + 1] = uint32_t(v[i + k]); }
                at += cnt; ++nt;
            }
        }
        return nt;
    }
    // routed experts of n prompt tokens: per token route + int8 input; the pairs whose expert is resident on the card run
    // there (kq_gemm.comp: gate / up, then down), the rest on the CPU with the batched stages (each expert's rows read once
    // per chunk), concurrently; every pair gets the arithmetic of a decode step's CPU expert wherever it runs, so the
    // result does not depend on residency. The sums into prt_.
    void moe_prefill_experts(Layer & L, uint32_t n, int replan_layer = -1) {
        const int H = hidden_, F = expert_ff_, K = expert_k_, E1 = experts_ + 1, pairs = int(n) * K;
        auto & S = pmoe_;
        S.xq.resize(n); S.hq.resize(size_t(pairs)); S.ids.resize(size_t(pairs)); S.w.resize(size_t(pairs));
        const float * logits = static_cast<const float *>(ploh_.mapped), * xn = static_cast<const float *>(pnh_.mapped);
        for (uint32_t t = 0; t < n; ++t) {
            const MoeSelection sel = moe_route(route_, logits + size_t(t) * E1, nullptr);
            for (int i = 0; i < K; ++i) {
                S.ids[size_t(t) * K + i] = sel.ids[size_t(i)];
                S.w[size_t(t) * K + i] = sel.weights[size_t(i)];
                if (L.gpu_experts) ++L.hot.counts[size_t(sel.ids[size_t(i)])];
            }
        }
        if (replan_layer >= 0) replan_layer_async(L, replan_layer);
        std::atomic<uint32_t> next{0};
        pool_->run([&](int) {
            for (uint32_t t; (t = next.fetch_add(1, std::memory_order_relaxed)) < n;) cpu::quantize_x(xn + size_t(t) * H, H, S.xq[t]);
        });
        float * gu = static_cast<float *>(pgu_.mapped), * y = static_cast<float *>(py_.mapped);
        std::vector<int> hit_pairs;
        std::vector<int> cpu_ids(S.ids);
        if (L.gpu_experts)
            for (int p = 0; p < pairs; ++p)
                if (L.hot.slot_of[size_t(S.ids[size_t(p)])] >= 0) { hit_pairs.push_back(p); cpu_ids[size_t(p)] = -1; }
        const auto & b = L.bank;
        std::unique_ptr<Graph> g;
        uint32_t nt = 0;
        if (!hit_pairs.empty()) {  // gate / up of the resident pairs on the card (after any hot-set upload in the queue)
            const size_t xa = size_t(n) * (size_t(H) + size_t(H) / 256 * 4 + size_t(H) / 16 * 2);
            pack_rows(S.xq.data(), n, static_cast<unsigned char *>(pxq_.mapped), n);
            nt = build_tiles(L, hit_pairs, [K](int p) { return uint32_t(p / K); });
            const size_t qb = size_t(n) * H, db = size_t(n) * (H / 256) * 4, sb = size_t(n) * (H / 16) * 2;
            g = std::make_unique<Graph>(dev_);
            g->copy(pxq_, 0, pxq_dev_, 0, xa);
            g->copy(ptiles_, 0, ptiles_dev_, 0, size_t(nt) * 16); g->parallel();
            g->copy(ppairs_, 0, ppairs_dev_, 0, hit_pairs.size() * 8);
            const uint32_t rb = uint32_t(cpu::kq_row_bytes(b.gate_type, H));
            const uint32_t push[4] = {uint32_t(H), uint32_t(2 * F), rb, uint32_t(b.gate_bytes + b.up_bytes)};
            g->dispatch(dev_.pipeline(std::string("kq_gemm_") + type_suffix(b.gate_type)),
                        {L.gu_pool, Arg(pxq_dev_, 0, qb), Arg(pxq_dev_, qb, db), Arg(pxq_dev_, qb + db, sb), ptiles_dev_, ppairs_dev_, pgu_}, push,
                        sizeof(push), uint32_t(2 * F + 63) / 64, nt);
            g->submit_fenced();
        }
        cpu::expert_gate_up_batch(b, S.xq.data(), cpu_ids.data(), int(n), K, gu, *pool_);
        if (g) g->wait();
        cpu::expert_activation_batch(gu, F, pairs, S.hq.data(), *pool_);
        if (!hit_pairs.empty()) {  // down of the resident pairs (activation row = pair)
            const size_t np = hit_pairs.size();
            for (size_t i = 0; i < np; ++i) pack_xq(S.hq[size_t(hit_pairs[i])], static_cast<unsigned char *>(phq_.mapped), i, np);
            // the pair list again, the activation row now the pair's place in the packed list
            std::vector<int> place(size_t(pairs), -1);
            for (size_t i = 0; i < np; ++i) place[size_t(hit_pairs[i])] = int(i);
            nt = build_tiles(L, hit_pairs, [&](int p) { return uint32_t(place[size_t(p)]); });
            const size_t qb = np * F, db = np * (F / 256) * 4, sb = np * (F / 16) * 2;
            g = std::make_unique<Graph>(dev_);
            g->copy(phq_, 0, phq_dev_, 0, qb + db + sb); g->parallel();
            g->copy(ptiles_, 0, ptiles_dev_, 0, size_t(nt) * 16); g->parallel();
            g->copy(ppairs_, 0, ppairs_dev_, 0, np * 8);
            const uint32_t push[4] = {uint32_t(F), uint32_t(H), uint32_t(cpu::kq_row_bytes(b.down_type, F)), uint32_t(b.down_bytes)};
            g->dispatch(dev_.pipeline(std::string("kq_gemm_") + type_suffix(b.down_type)),
                        {L.down_pool, Arg(phq_dev_, 0, qb), Arg(phq_dev_, qb, db), Arg(phq_dev_, qb + db, sb), ptiles_dev_, ppairs_dev_, py_}, push,
                        sizeof(push), uint32_t(H + 63) / 64, nt);
            g->submit_fenced();
        }
        cpu::expert_down_batch(b, S.hq.data(), cpu_ids.data(), int(n), K, y, *pool_);
        if (g) g->wait();
        cpu::expert_combine_batch(y, S.w.data(), int(n), K, H, static_cast<float *>(prt_.mapped), *pool_);
    }
    void record_prefill_layer(Graph & g, int l, uint32_t n) {
        auto & L = L_[l];
        norm(g, px_, pn_, L.attn_norm, hidden_, n, hidden_, hidden_, 1, eps_, 1.f);
        prefill_mixer(g, L, n);
        norm(g, px_, pn_, L.post_norm, hidden_, n, hidden_, hidden_, 1, eps_, 1.f);
        if (L.gate_up.buf.buffer) {
            matmul(g, L.gate_up, pn_, pg_, n, false, 0, ffn_); g.parallel();
            matmul(g, L.gate_up, pn_, pu_, n, false, ffn_, ffn_);
        } else {
            matmul(g, L.gate, pn_, pg_, n, false); g.parallel();
            matmul(g, L.up, pn_, pu_, n, false);
        }
        const uint32_t sn = uint32_t(ffn_) * n, sg = (sn + 63) / 64;
        g.dispatch(dev_.pipeline("silu_mul"), {pg_, pu_}, &sn, 4, std::min(sg, 32768u), (sg + 32767) / 32768);
        matmul(g, L.down, pg_, px_, n, true);
    }
    // Split dense prefill into one Graph submission per layer so long-context dispatches stay below OS GPU lockup timeouts.
    std::vector<std::unique_ptr<Graph>> record_prefill_layers(uint32_t n) {
        std::vector<std::unique_ptr<Graph>> gs;
        gs.reserve(size_t(layers_));
        for (int l = 0; l < layers_; ++l) {
            auto g = std::make_unique<Graph>(dev_);
            if (l == 0) {
                const uint32_t ep[2] = {embed_.cols, embed_.words};
                g->dispatch(dev_.pipeline(std::string("embed_batch_") + type_suffix(embed_.type)), {embed_.buf, px_, ids_}, ep, sizeof(ep), n);
            }
            record_prefill_layer(*g, l, n);
            g->finish();
            gs.push_back(std::move(g));
        }
        return gs;
    }
    std::unique_ptr<Graph> record_prefill(uint32_t n, bool profile = false) {
        auto g = std::make_unique<Graph>(dev_);
        if (profile) g->profile();
        const Buffer & emb = embed_.buf;
        const uint32_t ep[2] = {embed_.cols, embed_.words};
        g->dispatch(dev_.pipeline(std::string("embed_batch_") + type_suffix(embed_.type)), {emb, px_, ids_}, ep, sizeof(ep), n);
        for (int l = 0; l < layers_; ++l) record_prefill_layer(*g, l, n);
        // the decode graph continues from x_: the last token's hidden state is not needed (the next step re-embeds)
        g->finish();
        return g;
    }
    std::unique_ptr<Graph> record(bool head, bool capture, bool profile = false) {
        auto g = std::make_unique<Graph>(dev_);
        if (profile) g->profile();
        const uint32_t ep[2] = {embed_.cols, embed_.words};
        g->dispatch(dev_.pipeline(std::string("embed_") + type_suffix(embed_.type)), {embed_.buf, x_, step_in_}, ep, sizeof(ep), 1);
        for (int l = 0; l < layers_; ++l) {
            auto & L = L_[l];
            norm(*g, x_, n_, L.attn_norm, hidden_, 1, 0, 0, 1, eps_, 1.f);
            if (L.attention) attention(*g, L); else gdn(*g, L);
            norm(*g, x_, n_, L.post_norm, hidden_, 1, 0, 0, 1, eps_, 1.f);
            if (L.gate_up.buf.buffer) {
                const Mat & m = L.gate_up;
                const uint32_t push[4] = {m.cols, m.rows, m.words, 0}, groups = (m.rows + 1) / 2;
                g->dispatch(dev_.pipeline(std::string("mvk_") + type_suffix(m.type) + "_glu_r4"), {m.buf, n_, g_, m.buf}, push,
                            sizeof(push), groups <= 65535 ? groups : 32768, groups <= 65535 ? 1 : (groups + 32767) / 32768);
            } else {
                matvec(*g, L.gate, n_, g_, false); g->parallel();
                matvec(*g, L.up, n_, u_, false);
                const uint32_t n = uint32_t(ffn_);
                g->dispatch(dev_.pipeline("silu_mul"), {g_, u_}, &n, 4, (n + 63) / 64);
            }
            matvec(*g, L.down, g_, x_, true);
            if (capture) g->copy(x_, 0, capture_, size_t(l) * hidden_ * 4, size_t(hidden_) * 4);
        }
        if (head) {
            norm(*g, x_, n_, out_norm_, hidden_, 1, 0, 0, 1, eps_, 1.f);
            if (capture) g->copy(n_, 0, capture_, size_t(layers_) * hidden_ * 4, size_t(hidden_) * 4);
            matvec(*g, head_, n_, logits_, false);
            const uint32_t a0[3] = {vocab_, kSpan, 0}, a1[3] = {parts_, 0, 1};
            g->dispatch(dev_.pipeline("argmax"), {logits_, pv_, pi_, result_}, a0, sizeof(a0), parts_);
            g->dispatch(dev_.pipeline("argmax"), {logits_, pv_, pi_, result_}, a1, sizeof(a1), 1);
        }
        g->finish();
        return g;
    }
};
}  // namespace

bool vulkan_qwen35_supported(const std::filesystem::path & model, std::string * why) {
    auto no = [&](const std::string & reason) { if (why) *why = reason; return false; };
    if (model.extension() != ".gguf") return no("not a GGUF file");
    try {
        const GgufFile f = gguf_open(model.string());
        const std::string arch = f.has("general.architecture") ? f.str("general.architecture") : "";
        if (arch != "qwen35" && arch != "qwen35moe")
            return no("architecture " + arch + "; the Vulkan backend serves qwen35 and qwen35moe");
        if (f.num(arch + ".nextn_predict_layers", 0) != 0) return no("MTP layers");
        if (f.num(arch + ".rope.scaling.factor", 1) != 1) return no("RoPE scaling");
        for (const auto & [name, t] : f.tensors) {
            if (name.find("_exps.") != std::string::npos) {
                if (!cpu::kq_supported(t.type)) return no(name + " has type " + std::to_string(t.type) + " (CPU experts read Q2_K .. Q6_K)");
                continue;
            }
            if (t.ne.size() == 2 && t.ne[1] > 1 && name.find("norm") == std::string::npos && name.find("conv1d") == std::string::npos &&
                !vulkan_matrix_type(t.type))
                return no(name + " has weight type " + std::to_string(t.type) + " (Vulkan reads Q4_K, Q5_K, Q6_K, Q8_0)");
        }
    } catch (const std::exception & e) {
        return no(e.what());
    }
    return true;
}

std::string vulkan_profile(Engine & engine, uint32_t token, uint32_t pos) {
    auto * e = dynamic_cast<VulkanQwen35 *>(&engine);
    if (!e) throw std::invalid_argument("not a Vulkan engine");
    return e->profile(token, pos);
}

std::string vulkan_profile_prefill(Engine & engine, const std::vector<uint32_t> & tokens) {
    auto * e = dynamic_cast<VulkanQwen35 *>(&engine);
    if (!e) throw std::invalid_argument("not a Vulkan engine");
    return e->profile_prefill(tokens);
}

std::pair<double, double> vulkan_moe_seconds(Engine & engine) {
    auto * e = dynamic_cast<VulkanQwen35 *>(&engine);
    if (!e) throw std::invalid_argument("not a Vulkan engine");
    return e->moe_seconds();
}

double vulkan_moe_hit_rate(Engine & engine) {
    auto * e = dynamic_cast<VulkanQwen35 *>(&engine);
    if (!e) throw std::invalid_argument("not a Vulkan engine");
    return e->moe_hit_rate();
}

std::vector<float> vulkan_last_logits(Engine & engine) {
    auto * e = dynamic_cast<VulkanQwen35 *>(&engine);
    if (!e) throw std::invalid_argument("not a Vulkan engine");
    return e->last_logits();
}

std::unique_ptr<Engine> make_vulkan_qwen35_engine(const std::string & weights, const std::string &, uint32_t context, int slots,
                                                  const EngineOptions & options) {
    if (slots != 1) throw std::invalid_argument("not built for Vulkan: more than one slot");
    return std::make_unique<VulkanQwen35>(weights, context, options);
}

}  // namespace tqllm
