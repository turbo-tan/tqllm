// Native pure-CPU Qwen3.5 / Qwen3.5-MoE engine for tqLLM (src/backends/cpu).
#include "engine_qwen35_cpu.hpp"
#include "cpu_simd_kernels.hpp"
#include "cpu_moe.hpp"
#include "dequant.hpp"
#include "gguf.hpp"
#include "gguf_mapped.hpp"
#include "moe.hpp"
#include "token_sampling.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tqllm {
namespace {

using namespace cpu_backend;

int qwen35_meta_int(const GgufFile & f, const std::string & arch, const std::string & key) {
    const double v = f.num(arch + "." + key);
    if (!std::isfinite(v) || v <= 0 || v > 1048576 || v != std::floor(v)) {
        throw std::invalid_argument("qwen35-cpu: invalid metadata " + key);
    }
    return static_cast<int>(v);
}

struct Qwen35Layer {
    bool is_attn = false;
    int type_idx = 0;  // index among attention layers or among GDN layers

    std::vector<float> attn_norm;
    std::vector<float> post_norm;

    // Dense FFN
    CpuMat gate;
    CpuMat up;
    CpuMat gate_up;
    bool fused_gate_up = false;
    CpuMat down;

    // Attention
    CpuMat q;
    CpuMat k;
    CpuMat v;
    CpuMat qk_attn;
    bool fused_qk_attn = false;
    CpuMat qkv_attn;
    bool fused_qkv_attn = false;
    CpuMat o;
    std::vector<float> q_norm;
    std::vector<float> k_norm;

    // GatedDeltaNet
    CpuMat qkv_gdn;
    CpuMat z_gdn;
    CpuMat qkvz_gdn;
    bool fused_qkvz_gdn = false;
    CpuMat alpha;
    CpuMat beta;
    CpuMat alpha_beta;
    bool fused_alpha_beta = false;
    CpuMat out_gdn;
    std::vector<float> conv_w;
    std::vector<float> ssm_a;
    std::vector<float> dt_bias;
    std::vector<float> ssm_norm;

    // MoE (qwen35moe)
    CpuMat router;
    CpuMat sh_gate_Input;
    CpuMat sh_gate;
    CpuMat sh_up;
    CpuMat sh_down;
    cpu::ExpertBank bank;
};

struct Qwen35PrefixSnap {
    std::vector<uint32_t> tokens;
    uint64_t stamp = 0;
    bool pinned = false;
    AlignedBuf gdn_hist;   // pre-allocated once per slot (zero runtime mmap/munmap page faults)
    AlignedBuf gdn_state;  // pre-allocated once per slot
    // Only populated for cross-slot shared park:
    std::vector<uint16_t> park_kc; // [n_attn_layers * tokens.size() * kv_width]
    std::vector<uint16_t> park_vc;
};

class CpuQwen35Engine final : public Engine, public Readouts {
public:
    static constexpr int kChunk = 1024;
    static constexpr int kMaxDraft = 3;
    static constexpr int kMaxVerify = kMaxDraft + 1;
    static constexpr int kMaxInflightSnaps = 16;
    static constexpr size_t kMaxParkSnaps = 16;

    CpuQwen35Engine(const std::string & path, uint32_t req_ctx, int req_slots, const EngineOptions & opts)
        : map_(path),
          pool_(default_cpu_threads()),
          dense_bits_(opts.exact ? 8 : opts.dense_bits) {
        const GgufFile & f = map_.file();
        const std::string arch = f.str("general.architecture");
        moe_ = (arch == "qwen35moe");
        // the routed-expert pool only for MoE files: its idle workers spin in bursts and took ~25 % of the cores from
        // the dense GEMMs (perf, 1500-token prefill on 6 cores); it was also sized from moe_ before moe_ was set
        if (moe_) moe_pool_ = std::make_unique<cpu::SpinPool>(pool_.threads());
        layers_ = qwen35_meta_int(f, arch, "block_count");
        hidden_ = qwen35_meta_int(f, arch, "embedding_length");
        if (moe_) {
            experts_ = qwen35_meta_int(f, arch, "expert_count");
            expert_k_ = qwen35_meta_int(f, arch, "expert_used_count");
            expert_ff_ = qwen35_meta_int(f, arch, "expert_feed_forward_length");
            ffn_ = qwen35_meta_int(f, arch, "expert_shared_feed_forward_length");
            route_cfg_.n_expert = experts_;
            route_cfg_.n_expert_used = expert_k_;
            route_cfg_.gating = MoeGating::Softmax;
            route_cfg_.norm_weights = true;
        } else {
            ffn_ = qwen35_meta_int(f, arch, "feed_forward_length");
        }
        heads_ = qwen35_meta_int(f, arch, "attention.head_count");
        kv_heads_ = qwen35_meta_int(f, arch, "attention.head_count_kv");
        hd_ = qwen35_meta_int(f, arch, "attention.key_length");
        rot_ = qwen35_meta_int(f, arch, "rope.dimension_count");
        kh_ = qwen35_meta_int(f, arch, "ssm.group_count");
        vh_ = qwen35_meta_int(f, arch, "ssm.time_step_rank");
        dk_ = qwen35_meta_int(f, arch, "ssm.state_size");
        dv_ = qwen35_meta_int(f, arch, "ssm.inner_size") / vh_;
        conv_ = qwen35_meta_int(f, arch, "ssm.conv_kernel");
        interval_ = qwen35_meta_int(f, arch, "full_attention_interval");
        eps_ = static_cast<float>(f.num(arch + ".attention.layer_norm_rms_epsilon"));
        theta_ = static_cast<float>(f.num(arch + ".rope.freq_base"));
        width_ = 2 * kh_ * dk_ + vh_ * dv_;

        const auto & emb = f.tensors.at("token_embd.weight");
        vocab_ = static_cast<uint32_t>(emb.ne.at(1));
        eos_ = static_cast<uint32_t>(f.num("tokenizer.ggml.eos_token_id"));
        for (const char * k : {"tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"}) {
            if (f.has(k)) stop_ids_.push_back(static_cast<uint32_t>(f.num(k)));
        }

        const double train_ctx = f.num(arch + ".context_length", 0);
        context_ = req_ctx ? req_ctx : 4096u;
        if (train_ctx > 0 && context_ > static_cast<uint32_t>(train_ctx)) {
            context_ = static_cast<uint32_t>(train_ctx);
        }
        n_slots_ = std::max(1, req_slots);

        embed_ = load_mat("token_embd.weight", hidden_, static_cast<int>(vocab_), false);
        head_ = f.tensors.count("output.weight")
                    ? load_mat("output.weight", hidden_, static_cast<int>(vocab_), true, true)
                    : load_mat("token_embd.weight", hidden_, static_cast<int>(vocab_), true, true);
        out_norm_ = load_vec_f32("output_norm.weight", static_cast<size_t>(hidden_));

        // fusion needs the loaded types to match
        auto eff_type = [&](const std::string & a) -> uint32_t {
            return f.tensors.at(a).type;
        };
        auto same_type = [&](const std::string & a, const std::string & b) -> bool {
            return eff_type(a) == eff_type(b);
        };
        auto same_type3 = [&](const std::string & a, const std::string & b, const std::string & c) -> bool {
            const uint32_t ta = eff_type(a);
            return ta == eff_type(b) && ta == eff_type(c);
        };

        L_.resize(static_cast<size_t>(layers_));
        n_attn_layers_ = 0;
        n_gdn_layers_ = 0;
        for (int l = 0; l < layers_; ++l) {
            auto & L = L_[static_cast<size_t>(l)];
            const std::string p = "blk." + std::to_string(l) + ".";
            L.is_attn = ((l + 1) % interval_ == 0);
            L.type_idx = L.is_attn ? (n_attn_layers_++) : (n_gdn_layers_++);
            L.attn_norm = load_vec_f32(p + "attn_norm.weight", static_cast<size_t>(hidden_));
            L.post_norm = load_vec_f32(p + "post_attention_norm.weight", static_cast<size_t>(hidden_));

            if (moe_) {
                L.router = load_mat(p + "ffn_gate_inp.weight", hidden_, experts_);
                L.sh_gate_Input = load_mat(p + "ffn_gate_inp_shexp.weight", hidden_, 1);
                L.sh_gate = load_mat(p + "ffn_gate_shexp.weight", hidden_, ffn_);
                L.sh_up = load_mat(p + "ffn_up_shexp.weight", hidden_, ffn_);
                L.sh_down = load_mat(p + "ffn_down_shexp.weight", ffn_, hidden_);
                load_moe_bank(L.bank, p);
            } else {
                const bool fuse_gu = same_type(p + "ffn_gate.weight", p + "ffn_up.weight");
                L.gate = load_mat(p + "ffn_gate.weight", hidden_, ffn_, !fuse_gu, true);
                L.up = load_mat(p + "ffn_up.weight", hidden_, ffn_, !fuse_gu, true);
                if (fuse_gu) {
                    L.gate_up = CpuMat::stack({&L.gate, &L.up}, &pool_);
                    L.fused_gate_up = true;
                    L.gate = CpuMat{};
                    L.up = CpuMat{};
                }
                L.down = load_mat(p + "ffn_down.weight", ffn_, hidden_, true, true);
            }

            if (L.is_attn) {
                const bool fuse_qkv = same_type3(p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight");
                L.q = load_mat(p + "attn_q.weight", hidden_, 2 * heads_ * hd_, !fuse_qkv, true);
                L.k = load_mat(p + "attn_k.weight", hidden_, kv_heads_ * hd_, !fuse_qkv, true);
                L.v = load_mat(p + "attn_v.weight", hidden_, kv_heads_ * hd_, !fuse_qkv, true);
                if (fuse_qkv) {
                    L.qkv_attn = CpuMat::stack({&L.q, &L.k, &L.v}, &pool_);
                    L.fused_qkv_attn = true;
                    L.q = CpuMat{};
                    L.k = CpuMat{};
                    L.v = CpuMat{};
                } else if (same_type(p + "attn_q.weight", p + "attn_k.weight")) {
                    L.qk_attn = CpuMat::stack({&L.q, &L.k}, &pool_);
                    L.fused_qk_attn = true;
                    L.q = CpuMat{};
                    L.k = CpuMat{};
                }
                L.o = load_mat(p + "attn_output.weight", heads_ * hd_, hidden_, true, true);
                L.q_norm = load_vec_f32(p + "attn_q_norm.weight", static_cast<size_t>(hd_));
                L.k_norm = load_vec_f32(p + "attn_k_norm.weight", static_cast<size_t>(hd_));
            } else {
                const bool fuse_qkvz = same_type(p + "attn_qkv.weight", p + "attn_gate.weight");
                L.qkv_gdn = load_mat(p + "attn_qkv.weight", hidden_, width_, !fuse_qkvz, true);
                L.z_gdn = load_mat(p + "attn_gate.weight", hidden_, vh_ * dv_, !fuse_qkvz, true);
                if (fuse_qkvz) {
                    L.qkvz_gdn = CpuMat::stack({&L.qkv_gdn, &L.z_gdn}, &pool_);
                    L.fused_qkvz_gdn = true;
                    L.qkv_gdn = CpuMat{};
                    L.z_gdn = CpuMat{};
                }
                const bool fuse_ab = same_type(p + "ssm_alpha.weight", p + "ssm_beta.weight");
                L.alpha = load_mat(p + "ssm_alpha.weight", hidden_, vh_, !fuse_ab);
                L.beta = load_mat(p + "ssm_beta.weight", hidden_, vh_, !fuse_ab);
                if (fuse_ab) {
                    L.alpha_beta = CpuMat::stack({&L.alpha, &L.beta}, &pool_);
                    L.fused_alpha_beta = true;
                    L.alpha = CpuMat{};
                    L.beta = CpuMat{};
                }
                L.out_gdn = load_mat(p + "ssm_out.weight", vh_ * dv_, hidden_, true, true);
                L.conv_w = load_vec_f32(p + "ssm_conv1d.weight", static_cast<size_t>(conv_) * static_cast<size_t>(width_));
                L.ssm_a = load_vec_f32(p + "ssm_a", static_cast<size_t>(vh_));
                L.dt_bias = load_vec_f32(p + "ssm_dt.bias", static_cast<size_t>(vh_));
                L.ssm_norm = load_vec_f32(p + "ssm_norm.weight", static_cast<size_t>(dv_));
            }
        }

        // Pre-allocate 64-byte aligned workspace for up to max(kChunk, n_slots_) columns (tqVrm zero-alloc pattern).
        max_cols_ = std::max(kChunk, n_slots_ * kMaxVerify);
        const size_t M = static_cast<size_t>(max_cols_);
        const int q_dim = 2 * heads_ * hd_;
        const int kv_dim = kv_heads_ * hd_;
        ws_x_.resize(M * static_cast<size_t>(hidden_) * sizeof(float));
        ws_norm_.resize(M * static_cast<size_t>(hidden_) * sizeof(float));
        ws_qkv_attn_.resize(M * static_cast<size_t>(q_dim + 2 * kv_dim) * sizeof(float));
        ws_ao_.resize(M * static_cast<size_t>(heads_ * hd_) * sizeof(float));
        ws_qkvz_gdn_.resize(M * static_cast<size_t>(width_ + vh_ * dv_) * sizeof(float));
        ws_filt_.resize(M * static_cast<size_t>(width_) * sizeof(float));
        ws_ab_.resize(M * static_cast<size_t>(2 * vh_) * sizeof(float));
        ws_go_.resize(M * static_cast<size_t>(vh_ * dv_) * sizeof(float));
        const size_t gu_width = static_cast<size_t>(std::max({2 * ffn_, width_ + vh_ * dv_, 2 * vh_}));
        ws_gu_.resize(M * gu_width * sizeof(float));
        ws_mlp_.resize(M * static_cast<size_t>(ffn_) * sizeof(float));
        ws_logits_.resize(static_cast<size_t>(n_slots_) * static_cast<size_t>(kMaxVerify) * static_cast<size_t>(vocab_) * sizeof(float));

        hist_elems_per_layer_ = static_cast<size_t>(conv_ - 1) * static_cast<size_t>(width_);
        state_elems_per_layer_ = static_cast<size_t>(vh_) * static_cast<size_t>(dv_) * static_cast<size_t>(dk_);
        ws_verify_hist_.resize(static_cast<size_t>(n_slots_) * static_cast<size_t>(n_gdn_layers_) * static_cast<size_t>(kMaxVerify) * hist_elems_per_layer_ * sizeof(float));
        ws_verify_state_.resize(static_cast<size_t>(n_slots_) * static_cast<size_t>(n_gdn_layers_) * static_cast<size_t>(kMaxVerify) * state_elems_per_layer_ * sizeof(float));

        // Per-slot persistent KV, GatedDeltaNet recurrent buffers, and pre-allocated prefix snapshot ring.
        const size_t kv_layer_bytes = static_cast<size_t>(context_) * static_cast<size_t>(kv_heads_ * hd_) * sizeof(uint16_t);
        const size_t gdn_hist_bytes = static_cast<size_t>(n_gdn_layers_) * hist_elems_per_layer_ * sizeof(float);
        const size_t gdn_state_bytes = static_cast<size_t>(n_gdn_layers_) * state_elems_per_layer_ * sizeof(float);
        if (n_slots_ > 1) {
            park_snaps_.resize(kMaxParkSnaps);
            for (auto & ps : park_snaps_) {
                ps.gdn_hist.resize(gdn_hist_bytes);
                ps.gdn_state.resize(gdn_state_bytes);
            }
        }

        const size_t snaps_per_slot = (n_slots_ > 1) ? 12u : 32u;
        slots_state_.resize(static_cast<size_t>(n_slots_));
        for (int s = 0; s < n_slots_; ++s) {
            auto & sl = slots_state_[static_cast<size_t>(s)];
            sl.kc.resize(static_cast<size_t>(n_attn_layers_));
            sl.vc.resize(static_cast<size_t>(n_attn_layers_));
            for (int a = 0; a < n_attn_layers_; ++a) {
                sl.kc[static_cast<size_t>(a)].resize(kv_layer_bytes);
                sl.vc[static_cast<size_t>(a)].resize(kv_layer_bytes);
            }
            sl.gdn_hist.resize(gdn_hist_bytes);
            sl.gdn_state.resize(gdn_state_bytes);
            sl.snaps.resize(snaps_per_slot);
            for (auto & sn : sl.snaps) {
                sn.gdn_hist.resize(gdn_hist_bytes);
                sn.gdn_state.resize(gdn_state_bytes);
            }
            sl.first_logits.resize(vocab_, 0.0f);
        }

        note = "CPU SIMD (" + std::to_string(pool_.threads()) + " threads, tqVrm Q6Tile4/Q4KTile4)";
    }

    int slots() const override { return n_slots_; }
    bool incremental() const override { return true; }
    void synchronize() override {}
    uint32_t layers() const override { return static_cast<uint32_t>(layers_); }
    uint32_t hidden() const override { return static_cast<uint32_t>(hidden_); }
    uint32_t vocab() const override { return vocab_; }
    uint32_t eos() const override { return eos_; }
    uint32_t context() const override { return context_; }
    std::string kernels() const override {
        return "cpu-simd(avx2-fma-f16c,tqvrm-split4,threads=" + std::to_string(pool_.threads()) + ")";
    }
    EngineMemory memory_report() const override {
        EngineMemory m;
        m.kv_token = static_cast<size_t>(n_slots_) * static_cast<size_t>(n_attn_layers_) *
                     static_cast<size_t>(kv_heads_ * hd_) * 2u * sizeof(uint16_t);
        return m;
    }

    void select_slot(int s) override {
        if (s < 0 || s >= n_slots_) throw std::out_of_range("qwen35-cpu: invalid slot index");
        cur_slot_ = s;
    }

    void set_sampling(float temperature, float top_p, int top_k, uint64_t seed, float presence) override {
        auto & sl = slots_state_[static_cast<size_t>(cur_slot_)];
        sl.sp.temperature = temperature;
        sl.sp.top_p = top_p;
        sl.sp.top_k = top_k;
        sl.sp.seed = seed;
        sl.sp.presence = presence;
        sl.rng.seed(seed);
    }

    void set_penalties(float repeat, float frequency) override {
        auto & sl = slots_state_[static_cast<size_t>(cur_slot_)];
        sl.sp.repeat = repeat;
        sl.sp.frequency = frequency;
    }

    void set_ignore_eos(bool on) override {
        slots_state_[static_cast<size_t>(cur_slot_)].ignore_eos = on;
    }

    void set_first_token_hook(std::function<void()> hook) override {
        first_hook_ = std::move(hook);
    }

    int64_t prompt_reused() const override { return reused_; }
    uint32_t prefix_reuse(int s, const std::vector<uint32_t> & prompt) const override {
        if (s < 0 || s >= n_slots_ || prompt.size() <= 1) return 0;
        const uint32_t limit = static_cast<uint32_t>(prompt.size() - 1);
        uint32_t best = best_slot_snap_lcp(slots_state_[static_cast<size_t>(s)], prompt, limit);
        for (const auto & ps : park_snaps_) {
            const uint32_t len = static_cast<uint32_t>(ps.tokens.size());
            if (len > best && len <= limit && lcp_len(ps.tokens, prompt, len) == len) {
                best = len;
            }
        }
        return best;
    }

    bool share_kept(const std::vector<uint32_t> & prompt) override {
        if (prompt.size() <= 1 || park_snaps_.empty()) return false;
        const auto & sl = slots_state_[static_cast<size_t>(cur_slot_)];
        const uint32_t limit = static_cast<uint32_t>(prompt.size() - 1);
        const Qwen35PrefixSnap * best_snap = nullptr;
        uint32_t best_len = 0;
        for (const auto & sn : sl.snaps) {
            const uint32_t l = lcp_len(sn.tokens, prompt, limit);
            if (l == sn.tokens.size() && l > best_len && l <= sl.kv_tokens.size() &&
                lcp_len(sl.kv_tokens, sn.tokens, l) == l) {
                best_len = l;
                best_snap = &sn;
            }
        }
        if (!best_snap || best_len == 0) return false;
        return publish_park_snap(sl, *best_snap);
    }

    Readouts * readouts() override { return this; }
    bool set_readouts(const std::vector<uint32_t> & pos, const std::vector<std::vector<uint32_t>> & ids) override {
        if (pos.size() != ids.size()) throw std::invalid_argument("readouts: pos/ids size mismatch");
        auto & sl = slots_state_[static_cast<size_t>(cur_slot_)];
        sl.ro_pos = pos;
        sl.ro_ids = ids;
        sl.ro_out.clear();
        sl.ro_ready = false;
        return true;
    }

    bool readout_logprobs(std::vector<std::vector<double>> & out) override {
        auto & sl = slots_state_[static_cast<size_t>(cur_slot_)];
        if (!sl.ro_ready) return false;
        out = std::move(sl.ro_out);
        sl.ro_out.clear();
        sl.ro_ready = false;
        return true;
    }

    bool first_logits(std::vector<float> & out) const override {
        const auto & sl = slots_state_[static_cast<size_t>(cur_slot_)];
        if (!sl.has_first_logits) return false;
        out = sl.first_logits;
        return true;
    }

    void spec_abort(int s) override {
        if (s < 0 || s >= n_slots_) return;
        auto & sl = slots_state_[static_cast<size_t>(s)];
        sl.done = true;
        sl.ro_pos.clear();
        sl.ro_ids.clear();
        sl.ro_ready = false;
    }

    void spec_begin(const std::vector<uint32_t> & prompt, uint32_t count, int) override {
        if (prompt.empty()) throw std::invalid_argument("qwen35-cpu: empty prompt");
        if (prompt.size() + count > context_) throw std::runtime_error("qwen35-cpu: request exceeds context capacity");

        auto & sl = slots_state_[static_cast<size_t>(cur_slot_)];
        const auto t0 = std::chrono::steady_clock::now();
        sl.prompt = prompt;
        sl.out.clear();
        sl.max_tokens = count;
        sl.done = (count == 0);
        sl.steps = 0;
        sl.drafted = 0;
        sl.accepted = 0;
        sl.has_first_logits = false;
        sl.drafter.reset();

        if (sl.drafter.history.empty() && !shared_out_history_.empty()) {
            sl.drafter.history = shared_out_history_;
        }

        // Validate readouts and cap prefix reuse before earliest readout position.
        uint32_t reuse_cap = static_cast<uint32_t>(prompt.size() - 1);
        if (!sl.ro_pos.empty()) {
            sl.ro_hidden.assign(sl.ro_pos.size() * static_cast<size_t>(hidden_), 0.0f);
            for (size_t i = 0; i < sl.ro_pos.size(); ++i) {
                if (sl.ro_pos[i] >= prompt.size()) {
                    throw std::invalid_argument("readouts: position outside prompt");
                }
                reuse_cap = std::min(reuse_cap, sl.ro_pos[i]);
                for (uint32_t cid : sl.ro_ids[i]) {
                    if (cid >= vocab_) throw std::invalid_argument("readouts: candidate token outside vocabulary");
                }
            }
        }

        // Discover exact token divergence boundaries BEFORE restore_best_prefix overwrites sl.kv_tokens!
        uint32_t raw_lcp = 0;
        auto check_raw = [&](const std::vector<uint32_t> & prev) {
            if (prev.empty()) return;
            const uint32_t l = lcp_len(prev, prompt, reuse_cap);
            if (l > raw_lcp && (l < prev.size() || l == reuse_cap)) raw_lcp = l;
        };
        check_raw(sl.kv_tokens);
        check_raw(last_req_tokens_);
        for (const auto & ps : park_snaps_) check_raw(ps.tokens);

        const uint32_t start_pos = restore_best_prefix(sl, prompt, reuse_cap);
        reused_ = start_pos;
        const uint32_t total_p = static_cast<uint32_t>(prompt.size());
        const uint32_t pre_end = total_p - 1u;

        // Plan up to kMaxInflightSnaps (12) zero-split in-flight prefix snapshots inside the single-pass prefill:
        // - Priority 1: exact `raw_lcp` divergence point (pinned so grid capture never evicts it)
        // - Priority 2: pre_end (full turn cache)
        // - Priority 3: tail stride-16 points near prompt end + coarse stride-32 grid
        std::vector<uint32_t> target_lens;
        std::vector<int> target_slots;
        auto try_add_target = [&](uint32_t tlen) {
            if (static_cast<int>(target_lens.size()) >= kMaxInflightSnaps) return;
            if (tlen <= start_pos || tlen > pre_end) return;
            if (std::find(target_lens.begin(), target_lens.end(), tlen) != target_lens.end()) return;
            const int sidx = alloc_snap_idx(sl, prompt, tlen, target_slots);
            if (sidx >= 0) {
                target_lens.push_back(tlen);
                target_slots.push_back(sidx);
            }
        };

        const uint32_t pin_len = (raw_lcp > start_pos && raw_lcp <= pre_end) ? raw_lcp : 0u;
        if (pin_len > 0u) {
            try_add_target(pin_len);
        }
        // Dense stride-16 landmarks across [start_pos..min(pre_end, 384)] so AB/BA and multi-row share prefixes within <=15 tokens.
        for (uint32_t g = ((start_pos + 16u) & ~15u); g <= std::min<uint32_t>(pre_end, 384u); g += 16u) {
            if (static_cast<int>(target_lens.size()) >= kMaxInflightSnaps - 1) break;
            try_add_target(g);
        }
        for (uint32_t g : {448u, 512u, 640u, 768u}) {
            if (static_cast<int>(target_lens.size()) >= kMaxInflightSnaps - 1) break;
            try_add_target(g);
        }
        try_add_target(pre_end);

        // Single-pass (kChunk = 1024) prefill across ALL remaining tokens `start_pos .. total_p - 1` (including prompt.back()!).
        for (uint32_t cur = start_pos; cur < total_p; cur += static_cast<uint32_t>(kChunk)) {
            const int n = static_cast<int>(std::min<uint32_t>(static_cast<uint32_t>(kChunk), total_p - cur));
            uint32_t chunk_t[kMaxInflightSnaps];
            uint32_t chunk_len[kMaxInflightSnaps];
            Qwen35PrefixSnap * chunk_sp[kMaxInflightSnaps];
            int chunk_ns = 0;
            for (size_t i = 0; i < target_lens.size(); ++i) {
                const uint32_t tl = target_lens[i];
                if (tl > cur && tl <= cur + static_cast<uint32_t>(n)) {
                    chunk_t[chunk_ns] = tl - cur - 1u;
                    chunk_len[chunk_ns] = tl;
                    chunk_sp[chunk_ns] = &sl.snaps[static_cast<size_t>(target_slots[i])];
                    ++chunk_ns;
                }
            }

            forward_slot_impl(sl, prompt.data() + cur, n, cur, /*gather_ro=*/!sl.ro_pos.empty(),
                              /*save_steps=*/false, chunk_t, chunk_sp, chunk_ns);

            for (int si = 0; si < chunk_ns; ++si) {
                chunk_sp[si]->tokens.assign(prompt.begin(), prompt.begin() + chunk_len[si]);
                chunk_sp[si]->stamp = ++sl.snap_clock;
                chunk_sp[si]->pinned = (pin_len > 0u && chunk_len[si] == pin_len);
            }

            // Place the final prompt token's hidden state at ws_x_[0..hidden_) for readout/LM head.
            if (cur + static_cast<uint32_t>(n) == total_p && n > 1) {
                std::memmove(ws_x_.as<float>(),
                             ws_x_.as<float>() + static_cast<size_t>(n - 1) * static_cast<size_t>(hidden_),
                             static_cast<size_t>(hidden_) * sizeof(float));
            }
        }

        // Also record post-prompt snapshot at `total_p` (free direct memcpy, 0 GEMM split) for multi-turn continuation.
        save_slot_snap(sl, prompt, total_p);
        sl.pos = total_p;
        last_req_tokens_ = prompt;

        // Publish newly captured landmarks into cross-slot `park_snaps_` so `--np 4` shares immediately!
        if (n_slots_ > 1 && !park_snaps_.empty()) {
            for (int sidx : target_slots) {
                const auto & sn = sl.snaps[static_cast<size_t>(sidx)];
                if (!sn.tokens.empty() && sn.tokens.size() <= sl.kv_tokens.size()) {
                    publish_park_snap(sl, sn);
                }
            }
        }

        // Finalize any requested tqSense readouts.
        if (!sl.ro_pos.empty()) finish_readouts(sl);
        {
            // Compute first output token logits.
            float * logits = ws_logits_.as<float>();
            cpu_rmsnorm_strided_f32(ws_x_.as<float>(), hidden_, ws_norm_.as<float>(), hidden_, out_norm_.data(), hidden_, 1, eps_);
            cpu_linear(head_, ws_norm_.as<float>(), 1, logits, static_cast<int>(vocab_), false, scratch_, pool_);
            std::memcpy(sl.first_logits.data(), logits, static_cast<size_t>(vocab_) * sizeof(float));
            sl.has_first_logits = true;

            if (count > 0) {
                const uint32_t first = sample_from_logits(sl, logits);
                sl.out.push_back(first);
                sl.steps = 1;
                sl.done = (sl.out.size() >= sl.max_tokens) || (!sl.ignore_eos && is_stop(first));
            }
        }

        if (first_hook_) first_hook_();
        const auto t1 = std::chrono::steady_clock::now();
        sl.prefill_us = static_cast<uint64_t>(std::chrono::duration<double, std::micro>(t1 - t0).count());
        sl.decode_start = t1;
    }

    bool spec_advance() override {
        auto & sl = slots_state_[static_cast<size_t>(cur_slot_)];
        if (sl.done || sl.out.empty() || sl.out.size() >= sl.max_tokens) {
            sl.done = true;
            return false;
        }
        if (!sl.ignore_eos && is_stop(sl.out.back())) {
            sl.done = true;
            return false;
        }
        if (sl.pos >= context_) {
            sl.done = true;
            return false;
        }

        // Exact N-gram suffix self-speculation on greedy T=0 without penalties.
        const int rem_ctx = static_cast<int>(context_ - sl.pos);
        const int rem_gen = static_cast<int>(sl.max_tokens - sl.out.size());
        const int max_d = std::min({kMaxDraft, rem_ctx - 1, rem_gen - 1});

        uint32_t drafts[kMaxDraft];
        int d_cnt = 0;
        if (spec_enabled_ && !moe_ && max_d >= 1 && sl.sp.temperature <= 0.0f && !sl.sp.penalized()) {
            d_cnt = sl.drafter.draft(sl.prompt, sl.out, max_d, drafts);
        }

        if (d_cnt <= 0) {
            const uint32_t in_tok = sl.out.back();
            forward_slot_chunk(sl, &in_tok, 1, sl.pos, false);
            sl.pos += 1;
            float * logits = ws_logits_.as<float>();
            cpu_rmsnorm_strided_f32(ws_x_.as<float>(), hidden_, ws_norm_.as<float>(), hidden_, out_norm_.data(), hidden_, 1, eps_);
            cpu_linear(head_, ws_norm_.as<float>(), 1, logits, static_cast<int>(vocab_), false, scratch_, pool_);
            const uint32_t nxt = sample_from_logits(sl, logits);
            sl.out.push_back(nxt);
            sl.steps += 1;
            if (sl.out.size() >= sl.max_tokens || (!sl.ignore_eos && is_stop(nxt))) {
                sl.done = true;
                return false;
            }
            return true;
        }

        // Batched M-column speculative verify (M = 1 + d_cnt <= 5): reads weights ONCE across M tokens!
        const int M = 1 + d_cnt;
        uint32_t verify_in[kMaxVerify];
        verify_in[0] = sl.out.back();
        for (int i = 0; i < d_cnt; ++i) verify_in[1 + i] = drafts[i];

        forward_slot_verify(sl, verify_in, M, sl.pos);
        float * logits = ws_logits_.as<float>();
        cpu_rmsnorm_strided_f32(ws_x_.as<float>(), hidden_, ws_norm_.as<float>(), hidden_, out_norm_.data(), hidden_, M, eps_);
        cpu_linear(head_, ws_norm_.as<float>(), M, logits, static_cast<int>(vocab_), false, scratch_, pool_);

        uint32_t preds[kMaxVerify];
        pool_.parallel_for(M, [&](int u) {
            const float * lu = logits + static_cast<size_t>(u) * static_cast<size_t>(vocab_);
            preds[u] = static_cast<uint32_t>(std::max_element(lu, lu + vocab_) - lu);
        });

        int accepted = 0;
        sl.out.push_back(preds[0]);
        bool hit_end = (sl.out.size() >= sl.max_tokens) || (!sl.ignore_eos && is_stop(preds[0]));
        if (!hit_end) {
            for (int i = 0; i < d_cnt; ++i) {
                if (preds[i] != drafts[i]) break;
                ++accepted;
                sl.out.push_back(preds[i + 1]);
                if (sl.out.size() >= sl.max_tokens || (!sl.ignore_eos && is_stop(preds[i + 1]))) {
                    hit_end = true;
                    break;
                }
            }
        }

        const int committed = 1 + accepted;  // 1 <= committed <= M
        if (committed < M) {
            // Roll back GDN recurrent state + conv history to exact post-step (committed - 1), and trim KV token record!
            rollback_gdn_verify(sl, 0, committed - 1);
            sl.kv_tokens.resize(static_cast<size_t>(sl.pos + static_cast<uint32_t>(committed)));
        }

        sl.pos += static_cast<uint32_t>(committed);
        sl.steps += 1;
        sl.drafted += static_cast<uint64_t>(d_cnt);
        sl.accepted += static_cast<uint64_t>(accepted);
        sl.drafter.observe(d_cnt, accepted);

        if (hit_end) {
            sl.done = true;
            return false;
        }
        return true;
    }

    // True multi-slot batched speculative decode: runs all active slots + accepted/draft verify columns in ONE GEMM sweep!
    void spec_step(const int * slot_ids, int n_active, bool * done) override {
        if (n_active <= 0) return;
        if (n_active == 1 || moe_) {
            for (int i = 0; i < n_active; ++i) {
                select_slot(slot_ids[i]);
                done[i] = !spec_advance();
            }
            return;
        }

        std::vector<int> run_slots;
        std::vector<int> out_map;
        run_slots.reserve(static_cast<size_t>(n_active));
        out_map.reserve(static_cast<size_t>(n_active));

        for (int i = 0; i < n_active; ++i) {
            const int s = slot_ids[i];
            auto & sl = slots_state_[static_cast<size_t>(s)];
            if (sl.done || sl.out.empty() || sl.out.size() >= sl.max_tokens ||
                (!sl.ignore_eos && is_stop(sl.out.back())) || sl.pos >= context_) {
                sl.done = true;
                done[i] = true;
            } else {
                run_slots.push_back(s);
                out_map.push_back(i);
                done[i] = false;
            }
        }

        const int B = static_cast<int>(run_slots.size());
        if (B == 0) return;
        if (B == 1) {
            select_slot(run_slots[0]);
            done[out_map[0]] = !spec_advance();
            return;
        }

        std::vector<int> m_slot(static_cast<size_t>(B), 1);
        std::vector<int> col_off(static_cast<size_t>(B), 0);
        std::vector<uint32_t> orig_pos(static_cast<size_t>(B), 0u);
        std::vector<std::array<uint32_t, kMaxDraft>> drafts(static_cast<size_t>(B));

        int total_cols = 0;
        const int max_d_cap = (B >= 3) ? std::min(kMaxDraft, 2) : std::min(kMaxDraft, 3);
        for (int b = 0; b < B; ++b) {
            auto & sl = slots_state_[static_cast<size_t>(run_slots[static_cast<size_t>(b)])];
            orig_pos[static_cast<size_t>(b)] = sl.pos;
            col_off[static_cast<size_t>(b)] = total_cols;
            int d_cnt = 0;
            if (spec_enabled_ && sl.sp.temperature <= 0.0f && !sl.sp.penalized()) {
                const int rem_ctx = static_cast<int>(context_ - sl.pos);
                const int rem_gen = static_cast<int>(sl.max_tokens - sl.out.size());
                const int max_d = std::min({max_d_cap, rem_ctx - 1, rem_gen - 1});
                if (max_d >= 1) {
                    d_cnt = sl.drafter.draft(sl.prompt, sl.out, max_d, drafts[static_cast<size_t>(b)].data());
                }
            }
            m_slot[static_cast<size_t>(b)] = 1 + d_cnt;
            total_cols += 1 + d_cnt;
        }

        float * x = ws_x_.as<float>();
        float * nr = ws_norm_.as<float>();
        const int q_dim = 2 * heads_ * hd_;
        const int kv_dim = kv_heads_ * hd_;
        const int vz_dim = vh_ * dv_;
        std::vector<uint32_t> positions(static_cast<size_t>(total_cols));

        for (int b = 0; b < B; ++b) {
            auto & sl = slots_state_[static_cast<size_t>(run_slots[static_cast<size_t>(b)])];
            const int c0 = col_off[static_cast<size_t>(b)];
            const int Mb = m_slot[static_cast<size_t>(b)];
            if (sl.kv_tokens.size() > sl.pos) sl.kv_tokens.resize(sl.pos);
            for (int u = 0; u < Mb; ++u) {
                const uint32_t tok = (u == 0) ? sl.out.back() : drafts[static_cast<size_t>(b)][static_cast<size_t>(u - 1)];
                const int col = c0 + u;
                positions[static_cast<size_t>(col)] = sl.pos + static_cast<uint32_t>(u);
                cpu_embed_row(embed_, tok, x + static_cast<size_t>(col) * static_cast<size_t>(hidden_));
                sl.kv_tokens.push_back(tok);
            }
        }

        for (int l = 0; l < layers_; ++l) {
            const auto & L = L_[static_cast<size_t>(l)];
            cpu_rmsnorm_strided_f32(x, hidden_, nr, hidden_, L.attn_norm.data(), hidden_, total_cols, eps_);

            if (L.is_attn) {
                float * qkv_buf = ws_qkv_attn_.as<float>();
                float * ao = ws_ao_.as<float>();
                if (L.fused_qkv_attn) {
                    const int tot = q_dim + 2 * kv_dim;
                    cpu_linear(L.qkv_attn, nr, total_cols, qkv_buf, tot, false, scratch_, pool_);
                    for (int b = 0; b < B; ++b) {
                        auto & sl = slots_state_[static_cast<size_t>(run_slots[static_cast<size_t>(b)])];
                        const int c0 = col_off[static_cast<size_t>(b)];
                        const int Mb = m_slot[static_cast<size_t>(b)];
                        for (int u = 0; u < Mb; ++u) {
                            const int col = c0 + u;
                            float * qt = qkv_buf + static_cast<size_t>(col) * static_cast<size_t>(tot);
                            float * kt = qt + q_dim;
                            float * vt = kt + kv_dim;
                            cpu_rmsnorm_strided_f32(qt, 2 * hd_, qt, 2 * hd_, L.q_norm.data(), hd_, heads_, eps_);
                            cpu_rmsnorm_strided_f32(kt, hd_, kt, hd_, L.k_norm.data(), hd_, kv_heads_, eps_);
                            cpu_rope_neox_batch_f32(qt, 1, q_dim, heads_, 2 * hd_, rot_, &positions[static_cast<size_t>(col)], theta_);
                            cpu_rope_neox_batch_f32(kt, 1, kv_dim, kv_heads_, hd_, rot_, &positions[static_cast<size_t>(col)], theta_);
                            cpu_kv_write_f16(kt, vt, sl.kc[static_cast<size_t>(L.type_idx)].as<uint16_t>(),
                                             sl.vc[static_cast<size_t>(L.type_idx)].as<uint16_t>(),
                                             1, kv_heads_, hd_, &positions[static_cast<size_t>(col)], 0);
                        }
                        cpu_attention_causal_f16kv(qkv_buf + static_cast<size_t>(c0) * static_cast<size_t>(tot),
                                                   tot, 2 * hd_, true,
                                                   sl.kc[static_cast<size_t>(L.type_idx)].as<uint16_t>(),
                                                   sl.vc[static_cast<size_t>(L.type_idx)].as<uint16_t>(),
                                                   ao + static_cast<size_t>(c0) * static_cast<size_t>(heads_ * hd_),
                                                   Mb, heads_, kv_heads_, hd_, &positions[static_cast<size_t>(c0)], 0, 0,
                                                   1.0f / std::sqrt(static_cast<float>(hd_)), pool_);
                    }
                    cpu_linear(L.o, ao, total_cols, x, hidden_, true, scratch_, pool_);
                } else if (L.fused_qk_attn) {
                    const int qk_dim = q_dim + kv_dim;
                    float * qk_ptr = qkv_buf;
                    float * v_ptr = qk_ptr + static_cast<size_t>(total_cols) * static_cast<size_t>(qk_dim);
                    const CpuLinearOut qkv_grp[2] = {
                        {&L.qk_attn, qk_ptr, qk_dim, false},
                        {&L.v, v_ptr, kv_dim, false},
                    };
                    cpu_linear_group(qkv_grp, 2, nr, total_cols, scratch_, pool_);
                    for (int b = 0; b < B; ++b) {
                        auto & sl = slots_state_[static_cast<size_t>(run_slots[static_cast<size_t>(b)])];
                        const int c0 = col_off[static_cast<size_t>(b)];
                        const int Mb = m_slot[static_cast<size_t>(b)];
                        for (int u = 0; u < Mb; ++u) {
                            const int col = c0 + u;
                            float * qt = qk_ptr + static_cast<size_t>(col) * static_cast<size_t>(qk_dim);
                            float * kt = qt + q_dim;
                            float * vt = v_ptr + static_cast<size_t>(col) * static_cast<size_t>(kv_dim);
                            cpu_rmsnorm_strided_f32(qt, 2 * hd_, qt, 2 * hd_, L.q_norm.data(), hd_, heads_, eps_);
                            cpu_rmsnorm_strided_f32(kt, hd_, kt, hd_, L.k_norm.data(), hd_, kv_heads_, eps_);
                            cpu_rope_neox_batch_f32(qt, 1, q_dim, heads_, 2 * hd_, rot_, &positions[static_cast<size_t>(col)], theta_);
                            cpu_rope_neox_batch_f32(kt, 1, kv_dim, kv_heads_, hd_, rot_, &positions[static_cast<size_t>(col)], theta_);
                            cpu_kv_write_f16(kt, vt, sl.kc[static_cast<size_t>(L.type_idx)].as<uint16_t>(),
                                             sl.vc[static_cast<size_t>(L.type_idx)].as<uint16_t>(),
                                             1, kv_heads_, hd_, &positions[static_cast<size_t>(col)], 0);
                        }
                        cpu_attention_causal_f16kv(qk_ptr + static_cast<size_t>(c0) * static_cast<size_t>(qk_dim),
                                                   qk_dim, 2 * hd_, true,
                                                   sl.kc[static_cast<size_t>(L.type_idx)].as<uint16_t>(),
                                                   sl.vc[static_cast<size_t>(L.type_idx)].as<uint16_t>(),
                                                   ao + static_cast<size_t>(c0) * static_cast<size_t>(heads_ * hd_),
                                                   Mb, heads_, kv_heads_, hd_, &positions[static_cast<size_t>(c0)], 0, 0,
                                                   1.0f / std::sqrt(static_cast<float>(hd_)), pool_);
                    }
                    cpu_linear(L.o, ao, total_cols, x, hidden_, true, scratch_, pool_);
                } else {
                    float * q_ptr = qkv_buf;
                    float * k_ptr = q_ptr + static_cast<size_t>(total_cols) * static_cast<size_t>(q_dim);
                    float * v_ptr = k_ptr + static_cast<size_t>(total_cols) * static_cast<size_t>(kv_dim);
                    cpu_linear(L.q, nr, total_cols, q_ptr, q_dim, false, scratch_, pool_);
                    cpu_linear(L.k, nr, total_cols, k_ptr, kv_dim, false, scratch_, pool_);
                    cpu_linear(L.v, nr, total_cols, v_ptr, kv_dim, false, scratch_, pool_);
                    for (int b = 0; b < B; ++b) {
                        auto & sl = slots_state_[static_cast<size_t>(run_slots[static_cast<size_t>(b)])];
                        const int c0 = col_off[static_cast<size_t>(b)];
                        const int Mb = m_slot[static_cast<size_t>(b)];
                        float * qb = q_ptr + static_cast<size_t>(c0) * static_cast<size_t>(q_dim);
                        float * kb = k_ptr + static_cast<size_t>(c0) * static_cast<size_t>(kv_dim);
                        float * vb = v_ptr + static_cast<size_t>(c0) * static_cast<size_t>(kv_dim);
                        cpu_rmsnorm_strided_f32(qb, 2 * hd_, qb, 2 * hd_, L.q_norm.data(), hd_, Mb * heads_, eps_);
                        cpu_rmsnorm_strided_f32(kb, hd_, kb, hd_, L.k_norm.data(), hd_, Mb * kv_heads_, eps_);
                        cpu_rope_neox_batch_f32(qb, Mb, q_dim, heads_, 2 * hd_, rot_, &positions[static_cast<size_t>(c0)], theta_);
                        cpu_rope_neox_batch_f32(kb, Mb, kv_dim, kv_heads_, hd_, rot_, &positions[static_cast<size_t>(c0)], theta_);
                        cpu_kv_write_f16(kb, vb, sl.kc[static_cast<size_t>(L.type_idx)].as<uint16_t>(),
                                         sl.vc[static_cast<size_t>(L.type_idx)].as<uint16_t>(),
                                         Mb, kv_heads_, hd_, &positions[static_cast<size_t>(c0)], 0);
                        cpu_attention_causal_f16kv(qb, q_dim, 2 * hd_, true,
                                                   sl.kc[static_cast<size_t>(L.type_idx)].as<uint16_t>(),
                                                   sl.vc[static_cast<size_t>(L.type_idx)].as<uint16_t>(),
                                                   ao + static_cast<size_t>(c0) * static_cast<size_t>(heads_ * hd_),
                                                   Mb, heads_, kv_heads_, hd_, &positions[static_cast<size_t>(c0)], 0, 0,
                                                   1.0f / std::sqrt(static_cast<float>(hd_)), pool_);
                    }
                    cpu_linear(L.o, ao, total_cols, x, hidden_, true, scratch_, pool_);
                }
            } else {
                float * qkvz = ws_qkvz_gdn_.as<float>();
                float * ab = ws_ab_.as<float>();
                float * filt = ws_filt_.as<float>();
                float * go = ws_go_.as<float>();

                float * qkv_all = qkvz;
                float * z_all = qkvz + static_cast<size_t>(total_cols) * static_cast<size_t>(width_);
                float * a_all = ab;
                float * b_all = ab + static_cast<size_t>(total_cols) * static_cast<size_t>(vh_);
                if (!L.fused_qkvz_gdn) {
                    CpuLinearOut gdn_grp[4];
                    int n_g = 0;
                    gdn_grp[n_g++] = {&L.qkv_gdn, qkv_all, width_, false};
                    gdn_grp[n_g++] = {&L.z_gdn, z_all, vz_dim, false};
                    if (L.fused_alpha_beta) {
                        float * raw_ab = ws_gu_.as<float>();
                        gdn_grp[n_g++] = {&L.alpha_beta, raw_ab, 2 * vh_, false};
                        cpu_linear_group(gdn_grp, n_g, nr, total_cols, scratch_, pool_);
                        for (int t = 0; t < total_cols; ++t) {
                            const float * st = raw_ab + static_cast<size_t>(t) * static_cast<size_t>(2 * vh_);
                            std::memcpy(a_all + static_cast<size_t>(t) * static_cast<size_t>(vh_), st, static_cast<size_t>(vh_) * sizeof(float));
                            std::memcpy(b_all + static_cast<size_t>(t) * static_cast<size_t>(vh_), st + vh_, static_cast<size_t>(vh_) * sizeof(float));
                        }
                    } else {
                        gdn_grp[n_g++] = {&L.alpha, a_all, vh_, false};
                        gdn_grp[n_g++] = {&L.beta, b_all, vh_, false};
                        cpu_linear_group(gdn_grp, n_g, nr, total_cols, scratch_, pool_);
                    }
                } else {
                    const int tot_g = width_ + vz_dim;
                    float * raw_g = ws_gu_.as<float>();
                    cpu_linear(L.qkvz_gdn, nr, total_cols, raw_g, tot_g, false, scratch_, pool_);
                    for (int t = 0; t < total_cols; ++t) {
                        const float * st = raw_g + static_cast<size_t>(t) * static_cast<size_t>(tot_g);
                        std::memcpy(qkv_all + static_cast<size_t>(t) * static_cast<size_t>(width_), st, static_cast<size_t>(width_) * sizeof(float));
                        std::memcpy(z_all + static_cast<size_t>(t) * static_cast<size_t>(vz_dim), st + width_, static_cast<size_t>(vz_dim) * sizeof(float));
                    }
                    if (L.fused_alpha_beta) {
                        float * raw_ab = ws_gu_.as<float>();
                        cpu_linear(L.alpha_beta, nr, total_cols, raw_ab, 2 * vh_, false, scratch_, pool_);
                        for (int t = 0; t < total_cols; ++t) {
                            const float * st = raw_ab + static_cast<size_t>(t) * static_cast<size_t>(2 * vh_);
                            std::memcpy(a_all + static_cast<size_t>(t) * static_cast<size_t>(vh_), st, static_cast<size_t>(vh_) * sizeof(float));
                            std::memcpy(b_all + static_cast<size_t>(t) * static_cast<size_t>(vh_), st + vh_, static_cast<size_t>(vh_) * sizeof(float));
                        }
                    } else {
                        const CpuLinearOut ab_grp[2] = {{&L.alpha, a_all, vh_, false}, {&L.beta, b_all, vh_, false}};
                        cpu_linear_group(ab_grp, 2, nr, total_cols, scratch_, pool_);
                    }
                }

                const size_t gi = static_cast<size_t>(L.type_idx);
                for (int b = 0; b < B; ++b) {
                    auto & sl = slots_state_[static_cast<size_t>(run_slots[static_cast<size_t>(b)])];
                    const int c0 = col_off[static_cast<size_t>(b)];
                    const int Mb = m_slot[static_cast<size_t>(b)];

                    float * hist_b = sl.gdn_hist.as<float>() + gi * hist_elems_per_layer_;
                    float * state_b = sl.gdn_state.as<float>() + gi * state_elems_per_layer_;
                    float * save_h = (Mb > 1)
                                         ? (ws_verify_hist_.as<float>() +
                                            (static_cast<size_t>(b) * static_cast<size_t>(n_gdn_layers_) + gi) *
                                                static_cast<size_t>(kMaxVerify) * hist_elems_per_layer_)
                                         : nullptr;
                    float * save_s = (Mb > 1)
                                         ? (ws_verify_state_.as<float>() +
                                            (static_cast<size_t>(b) * static_cast<size_t>(n_gdn_layers_) + gi) *
                                                static_cast<size_t>(kMaxVerify) * state_elems_per_layer_)
                                         : nullptr;

                    float * filt_b = filt + static_cast<size_t>(c0) * static_cast<size_t>(width_);
                    float * go_b = go + static_cast<size_t>(c0) * static_cast<size_t>(vz_dim);
                    cpu_gdn_conv_silu_batch_f32(qkv_all + static_cast<size_t>(c0) * static_cast<size_t>(width_),
                                                hist_b, L.conv_w.data(), filt_b, Mb, width_, conv_, &pool_, save_h);
                    cpu_gdn_delta_out_batch_f32(filt_b, z_all + static_cast<size_t>(c0) * static_cast<size_t>(vz_dim),
                                                a_all + static_cast<size_t>(c0) * static_cast<size_t>(vh_),
                                                b_all + static_cast<size_t>(c0) * static_cast<size_t>(vh_),
                                                L.ssm_a.data(), L.dt_bias.data(), L.ssm_norm.data(),
                                                state_b, go_b, Mb, kh_, vh_, dk_, dv_, eps_, pool_, save_s);
                }
                cpu_linear(L.out_gdn, go, total_cols, x, hidden_, true, scratch_, pool_);
            }

            // Batched FFN across all `total_cols` columns!
            cpu_rmsnorm_strided_f32(x, hidden_, nr, hidden_, L.post_norm.data(), hidden_, total_cols, eps_);
            float * gu = ws_gu_.as<float>();
            float * mlp = ws_mlp_.as<float>();
            if (L.fused_gate_up) {
                cpu_linear(L.gate_up, nr, total_cols, gu, 2 * ffn_, false, scratch_, pool_);
                cpu_swiglu_split_f32(gu, mlp, total_cols, ffn_, &pool_);
            } else {
                float * up = gu + static_cast<size_t>(total_cols) * static_cast<size_t>(ffn_);
                cpu_linear(L.gate, nr, total_cols, gu, ffn_, false, scratch_, pool_);
                cpu_linear(L.up, nr, total_cols, up, ffn_, false, scratch_, pool_);
                cpu_swiglu_f32(gu, up, mlp, total_cols * ffn_);
            }
            cpu_linear(L.down, mlp, total_cols, x, hidden_, true, scratch_, pool_);
        }

        // Batched LM head across all `total_cols` columns in ONE pass!
        float * logits = ws_logits_.as<float>();
        cpu_rmsnorm_strided_f32(x, hidden_, nr, hidden_, out_norm_.data(), hidden_, total_cols, eps_);
        cpu_linear(head_, nr, total_cols, logits, static_cast<int>(vocab_), false, scratch_, pool_);

        std::vector<uint32_t> preds(static_cast<size_t>(total_cols), 0u);
        pool_.parallel_for(total_cols, [&](int u) {
            const float * lu = logits + static_cast<size_t>(u) * static_cast<size_t>(vocab_);
            preds[static_cast<size_t>(u)] = static_cast<uint32_t>(std::max_element(lu, lu + vocab_) - lu);
        });

        for (int b = 0; b < B; ++b) {
            auto & sl = slots_state_[static_cast<size_t>(run_slots[static_cast<size_t>(b)])];
            const int c0 = col_off[static_cast<size_t>(b)];
            const int Mb = m_slot[static_cast<size_t>(b)];
            if (Mb == 1) {
                const uint32_t nxt = (sl.sp.temperature <= 0.0f && !sl.sp.penalized())
                                         ? preds[static_cast<size_t>(c0)]
                                         : sample_from_logits(sl, logits + static_cast<size_t>(c0) * static_cast<size_t>(vocab_));
                sl.pos = orig_pos[static_cast<size_t>(b)] + 1u;
                sl.out.push_back(nxt);
                sl.steps += 1;
                if (sl.out.size() >= sl.max_tokens || (!sl.ignore_eos && is_stop(nxt))) {
                    sl.done = true;
                    done[out_map[static_cast<size_t>(b)]] = true;
                }
                continue;
            }

            const int d_cnt = Mb - 1;
            int accepted = 0;
            const uint32_t first_p = preds[static_cast<size_t>(c0)];
            sl.out.push_back(first_p);
            bool hit_end = (sl.out.size() >= sl.max_tokens) || (!sl.ignore_eos && is_stop(first_p));
            if (!hit_end) {
                for (int i = 0; i < d_cnt; ++i) {
                    if (preds[static_cast<size_t>(c0 + i)] != drafts[static_cast<size_t>(b)][static_cast<size_t>(i)]) break;
                    ++accepted;
                    const uint32_t next_p = preds[static_cast<size_t>(c0 + i + 1)];
                    sl.out.push_back(next_p);
                    if (sl.out.size() >= sl.max_tokens || (!sl.ignore_eos && is_stop(next_p))) {
                        hit_end = true;
                        break;
                    }
                }
            }
            const int committed = 1 + accepted;
            if (committed < Mb) {
                rollback_gdn_verify(sl, b, committed - 1);
                sl.kv_tokens.resize(static_cast<size_t>(orig_pos[static_cast<size_t>(b)] + static_cast<uint32_t>(committed)));
            }
            sl.pos = orig_pos[static_cast<size_t>(b)] + static_cast<uint32_t>(committed);
            sl.steps += 1;
            sl.drafted += static_cast<uint64_t>(d_cnt);
            sl.accepted += static_cast<uint64_t>(accepted);
            sl.drafter.observe(d_cnt, accepted);
            if (hit_end) {
                sl.done = true;
                done[out_map[static_cast<size_t>(b)]] = true;
            }
        }
    }

    const std::vector<uint32_t> & spec_tokens(int s) const override {
        return slots_state_[static_cast<size_t>(s)].out;
    }

    std::vector<uint32_t> spec_finish(uint64_t * stats) override {
        auto & sl = slots_state_[static_cast<size_t>(cur_slot_)];
        if (stats) {
            stats[0] = sl.steps;
            stats[1] = sl.drafted;
            stats[2] = sl.accepted;
            stats[3] = static_cast<uint64_t>(
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - sl.decode_start).count());
            stats[4] = sl.prefill_us;
        }
        sl.drafter.commit_history(sl.prompt, sl.out);
        const size_t tail = std::min<size_t>(4u, sl.prompt.size());
        if (tail > 0u && !sl.out.empty()) {
            shared_out_history_.insert(shared_out_history_.end(),
                                       sl.prompt.end() - static_cast<std::ptrdiff_t>(tail), sl.prompt.end());
            shared_out_history_.insert(shared_out_history_.end(), sl.out.begin(), sl.out.end());
            if (shared_out_history_.size() > 2048u) {
                shared_out_history_.erase(shared_out_history_.begin(),
                                          shared_out_history_.begin() + static_cast<std::ptrdiff_t>(shared_out_history_.size() - 2048u));
            }
        }
        sl.done = true;
        return std::move(sl.out);
    }

    uint32_t step(uint32_t token, uint32_t pos, bool sample, float *) override {
        auto & sl = slots_state_[static_cast<size_t>(cur_slot_)];
        if (pos == 0) {
            sl.gdn_hist.zero();
            sl.gdn_state.zero();
            sl.kv_tokens.clear();
        }
        forward_slot_chunk(sl, &token, 1, pos, false);
        sl.pos = pos + 1;
        if (!sample) return 0;
        float * logits = ws_logits_.as<float>();
        cpu_rmsnorm_strided_f32(ws_x_.as<float>(), hidden_, ws_norm_.as<float>(), hidden_, out_norm_.data(), hidden_, 1, eps_);
        cpu_linear(head_, ws_norm_.as<float>(), 1, logits, static_cast<int>(vocab_), false, scratch_, pool_);
        return static_cast<uint32_t>(std::max_element(logits, logits + vocab_) - logits);
    }

    bool prefill_state(const std::vector<uint32_t> & tokens, uint32_t pos) override {
        if (tokens.empty()) return true;
        auto & sl = slots_state_[static_cast<size_t>(cur_slot_)];
        if (pos == 0) {
            sl.gdn_hist.zero();
            sl.gdn_state.zero();
            sl.kv_tokens.clear();
        }
        for (size_t off = 0; off < tokens.size(); off += static_cast<size_t>(kChunk)) {
            const int n = static_cast<int>(std::min<size_t>(static_cast<size_t>(kChunk), tokens.size() - off));
            forward_slot_chunk(sl, tokens.data() + off, n, pos + static_cast<uint32_t>(off), false);
        }
        sl.pos = pos + static_cast<uint32_t>(tokens.size());
        return true;
    }

private:
    struct SlotState {
        std::vector<AlignedBuf> kc;
        std::vector<AlignedBuf> vc;
        AlignedBuf gdn_hist;
        AlignedBuf gdn_state;
        std::vector<uint32_t> kv_tokens;
        std::vector<Qwen35PrefixSnap> snaps;
        uint64_t snap_clock = 0;

        std::vector<uint32_t> prompt;
        std::vector<uint32_t> out;
        uint32_t pos = 0;
        uint32_t max_tokens = 0;
        bool done = true;
        bool ignore_eos = false;
        SamplingParams sp;
        std::mt19937_64 rng{0};
        SuffixNgramDrafter drafter;

        uint64_t steps = 0;
        uint64_t drafted = 0;
        uint64_t accepted = 0;
        uint64_t prefill_us = 0;
        std::chrono::steady_clock::time_point decode_start;

        std::vector<float> first_logits;
        bool has_first_logits = false;

        std::vector<uint32_t> ro_pos;
        std::vector<std::vector<uint32_t>> ro_ids;
        std::vector<float> ro_hidden;
        std::vector<std::vector<double>> ro_out;
        bool ro_ready = false;
    };

    bool is_stop(uint32_t tok) const noexcept {
        if (tok == eos_) return true;
        return std::find(stop_ids_.begin(), stop_ids_.end(), tok) != stop_ids_.end();
    }

    static uint32_t lcp_len(const std::vector<uint32_t> & a, const std::vector<uint32_t> & b, uint32_t cap) noexcept {
        const size_t lim = std::min({a.size(), b.size(), static_cast<size_t>(cap)});
        size_t i = 0;
        while (i < lim && a[i] == b[i]) ++i;
        return static_cast<uint32_t>(i);
    }

    uint32_t best_slot_snap_lcp(const SlotState & sl, const std::vector<uint32_t> & prompt, uint32_t cap) const noexcept {
        uint32_t best = 0;
        for (const auto & sn : sl.snaps) {
            const uint32_t len = static_cast<uint32_t>(sn.tokens.size());
            if (len == 0 || len > cap || len <= best || len > sl.kv_tokens.size()) continue;
            if (lcp_len(sn.tokens, prompt, len) == len && lcp_len(sl.kv_tokens, sn.tokens, len) == len) {
                best = len;
            }
        }
        return best;
    }

    uint32_t restore_best_prefix(SlotState & sl, const std::vector<uint32_t> & prompt, uint32_t cap) {
        Qwen35PrefixSnap * best_local = nullptr;
        uint32_t best_len = 0;
        for (auto & sn : sl.snaps) {
            const uint32_t len = static_cast<uint32_t>(sn.tokens.size());
            if (len == 0 || len > cap || len <= best_len || len > sl.kv_tokens.size()) continue;
            if (lcp_len(sn.tokens, prompt, len) == len && lcp_len(sl.kv_tokens, sn.tokens, len) == len) {
                best_len = len;
                best_local = &sn;
            }
        }

        Qwen35PrefixSnap * best_park = nullptr;
        uint32_t park_len = 0;
        for (auto & ps : park_snaps_) {
            const uint32_t pl = static_cast<uint32_t>(ps.tokens.size());
            if (pl == 0 || pl > cap || pl <= park_len) continue;
            if (lcp_len(ps.tokens, prompt, pl) == pl) {
                park_len = pl;
                best_park = &ps;
            }
        }

        if (best_park && park_len > best_len) {
            best_park->stamp = ++park_clock_;
            std::memcpy(sl.gdn_hist.p, best_park->gdn_hist.p, sl.gdn_hist.bytes);
            std::memcpy(sl.gdn_state.p, best_park->gdn_state.p, sl.gdn_state.bytes);
            const size_t kv_w = static_cast<size_t>(kv_heads_ * hd_);
            const size_t copy_elems = static_cast<size_t>(park_len) * kv_w;
            for (int a = 0; a < n_attn_layers_; ++a) {
                std::memcpy(sl.kc[static_cast<size_t>(a)].p,
                            best_park->park_kc.data() + static_cast<size_t>(a) * copy_elems,
                            copy_elems * sizeof(uint16_t));
                std::memcpy(sl.vc[static_cast<size_t>(a)].p,
                            best_park->park_vc.data() + static_cast<size_t>(a) * copy_elems,
                            copy_elems * sizeof(uint16_t));
            }
            sl.kv_tokens = best_park->tokens;
            return park_len;
        }

        if (best_local && best_len > 0) {
            best_local->stamp = ++sl.snap_clock;
            std::memcpy(sl.gdn_hist.p, best_local->gdn_hist.p, sl.gdn_hist.bytes);
            std::memcpy(sl.gdn_state.p, best_local->gdn_state.p, sl.gdn_state.bytes);
            sl.kv_tokens.resize(best_len);
            return best_len;
        }

        sl.gdn_hist.zero();
        sl.gdn_state.zero();
        sl.kv_tokens.clear();
        return 0;
    }

    int alloc_snap_idx(
        const SlotState & sl,
        const std::vector<uint32_t> & prompt,
        uint32_t len,
        const std::vector<int> & exclude = {}
    ) const {
        auto is_excl = [&](int idx) {
            return std::find(exclude.begin(), exclude.end(), idx) != exclude.end();
        };
        for (size_t i = 0; i < sl.snaps.size(); ++i) {
            if (is_excl(static_cast<int>(i))) continue;
            const auto & sn = sl.snaps[i];
            if (sn.tokens.size() == len && lcp_len(sn.tokens, prompt, len) == len) {
                return static_cast<int>(i);
            }
        }
        int best_unpinned = -1;
        uint64_t stamp_unpinned = std::numeric_limits<uint64_t>::max();
        int best_pinned = -1;
        uint64_t stamp_pinned = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0; i < sl.snaps.size(); ++i) {
            if (is_excl(static_cast<int>(i))) continue;
            if (sl.snaps[i].tokens.empty()) return static_cast<int>(i);
            if (!sl.snaps[i].pinned) {
                if (sl.snaps[i].stamp < stamp_unpinned) {
                    stamp_unpinned = sl.snaps[i].stamp;
                    best_unpinned = static_cast<int>(i);
                }
            } else if (sl.snaps[i].stamp < stamp_pinned) {
                stamp_pinned = sl.snaps[i].stamp;
                best_pinned = static_cast<int>(i);
            }
        }
        return (best_unpinned >= 0) ? best_unpinned : best_pinned;
    }

    void rollback_gdn_verify(SlotState & sl, int batch_slot, int keep_step) {
        const size_t base_slot = static_cast<size_t>(batch_slot) * static_cast<size_t>(n_gdn_layers_);
        for (int g = 0; g < n_gdn_layers_; ++g) {
            const size_t gi = static_cast<size_t>(g);
            float * dst_h = sl.gdn_hist.as<float>() + gi * hist_elems_per_layer_;
            const float * src_h = ws_verify_hist_.as<float>() +
                                  ((base_slot + gi) * static_cast<size_t>(kMaxVerify) + static_cast<size_t>(keep_step)) *
                                      hist_elems_per_layer_;
            std::memcpy(dst_h, src_h, hist_elems_per_layer_ * sizeof(float));
        }
        const size_t head_elems = static_cast<size_t>(dv_) * static_cast<size_t>(dk_);
        const int total_heads = n_gdn_layers_ * vh_;
        if (total_heads >= 8) {
            const int grain = std::max(4, total_heads / (pool_.threads() * 2));
            pool_.parallel_chunks(total_heads, grain, [&](int i0, int i1) {
                for (int i = i0; i < i1; ++i) {
                    const size_t gi = static_cast<size_t>(i / vh_);
                    const size_t hoff = static_cast<size_t>(i % vh_) * head_elems;
                    float * dst_s = sl.gdn_state.as<float>() + gi * state_elems_per_layer_ + hoff;
                    const float * src_s = ws_verify_state_.as<float>() +
                                          ((base_slot + gi) * static_cast<size_t>(kMaxVerify) + static_cast<size_t>(keep_step)) *
                                              state_elems_per_layer_ + hoff;
                    std::memcpy(dst_s, src_s, head_elems * sizeof(float));
                }
            });
        } else {
            for (int g = 0; g < n_gdn_layers_; ++g) {
                const size_t gi = static_cast<size_t>(g);
                float * dst_s = sl.gdn_state.as<float>() + gi * state_elems_per_layer_;
                const float * src_s = ws_verify_state_.as<float>() +
                                      ((base_slot + gi) * static_cast<size_t>(kMaxVerify) + static_cast<size_t>(keep_step)) *
                                          state_elems_per_layer_;
                std::memcpy(dst_s, src_s, state_elems_per_layer_ * sizeof(float));
            }
        }
    }

    bool publish_park_snap(const SlotState & sl, const Qwen35PrefixSnap & src) {
        if (park_snaps_.empty() || src.tokens.empty() || src.tokens.size() > sl.kv_tokens.size()) return false;
        const uint32_t len = static_cast<uint32_t>(src.tokens.size());
        if (lcp_len(sl.kv_tokens, src.tokens, len) != len) return false;

        Qwen35PrefixSnap * dst = nullptr;
        uint64_t best_stamp = std::numeric_limits<uint64_t>::max();
        for (auto & ps : park_snaps_) {
            if (ps.tokens.size() == len && lcp_len(ps.tokens, src.tokens, len) == len) {
                ps.stamp = ++park_clock_;
                return true;
            }
            if (ps.tokens.empty()) {
                dst = &ps;
                break;
            }
            if (ps.stamp < best_stamp) {
                best_stamp = ps.stamp;
                dst = &ps;
            }
        }
        if (!dst) return false;

        dst->tokens = src.tokens;
        dst->stamp = ++park_clock_;
        std::memcpy(dst->gdn_hist.p, src.gdn_hist.p, dst->gdn_hist.bytes);
        std::memcpy(dst->gdn_state.p, src.gdn_state.p, dst->gdn_state.bytes);
        const size_t kv_w = static_cast<size_t>(kv_heads_ * hd_);
        const size_t copy_elems = static_cast<size_t>(len) * kv_w;
        dst->park_kc.resize(static_cast<size_t>(n_attn_layers_) * copy_elems);
        dst->park_vc.resize(static_cast<size_t>(n_attn_layers_) * copy_elems);
        for (int a = 0; a < n_attn_layers_; ++a) {
            std::memcpy(dst->park_kc.data() + static_cast<size_t>(a) * copy_elems,
                        sl.kc[static_cast<size_t>(a)].as<uint16_t>(), copy_elems * sizeof(uint16_t));
            std::memcpy(dst->park_vc.data() + static_cast<size_t>(a) * copy_elems,
                        sl.vc[static_cast<size_t>(a)].as<uint16_t>(), copy_elems * sizeof(uint16_t));
        }
        return true;
    }

    void save_slot_snap(SlotState & sl, const std::vector<uint32_t> & prompt, uint32_t len) {
        if (len == 0 || len > prompt.size()) return;
        const int idx = alloc_snap_idx(sl, prompt, len);
        if (idx < 0) return;
        auto & sn = sl.snaps[static_cast<size_t>(idx)];
        sn.tokens.assign(prompt.begin(), prompt.begin() + len);
        sn.stamp = ++sl.snap_clock;
        std::memcpy(sn.gdn_hist.p, sl.gdn_hist.p, sl.gdn_hist.bytes);
        std::memcpy(sn.gdn_state.p, sl.gdn_state.p, sl.gdn_state.bytes);
    }

    void forward_slot_chunk(SlotState & sl, const uint32_t * ids, int n, uint32_t pos0, bool gather_ro) {
        forward_slot_impl(sl, ids, n, pos0, gather_ro, false);
    }

    void forward_slot_verify(SlotState & sl, const uint32_t * ids, int n, uint32_t pos0) {
        forward_slot_impl(sl, ids, n, pos0, false, true);
    }

    void forward_slot_impl(
        SlotState & sl,
        const uint32_t * ids,
        int n,
        uint32_t pos0,
        bool gather_ro,
        bool save_steps,
        const uint32_t * snap_t = nullptr,
        Qwen35PrefixSnap * const * snaps = nullptr,
        int n_snaps = 0
    ) {
        if (n <= 0) return;
        float * x = ws_x_.as<float>();
        float * nr = ws_norm_.as<float>();

        std::vector<uint32_t> positions(static_cast<size_t>(n));
        if (sl.kv_tokens.size() > pos0) sl.kv_tokens.resize(pos0);
        for (int t = 0; t < n; ++t) {
            if (ids[t] >= vocab_) throw std::out_of_range("qwen35-cpu: token id outside vocabulary");
            positions[static_cast<size_t>(t)] = pos0 + static_cast<uint32_t>(t);
            cpu_embed_row(embed_, ids[t], x + static_cast<size_t>(t) * static_cast<size_t>(hidden_));
            sl.kv_tokens.push_back(ids[t]);
        }

        const int q_dim = 2 * heads_ * hd_;
        const int kv_dim = kv_heads_ * hd_;
        const int vz_dim = vh_ * dv_;

        for (int l = 0; l < layers_; ++l) {
            const auto & L = L_[static_cast<size_t>(l)];
            cpu_rmsnorm_strided_f32(x, hidden_, nr, hidden_, L.attn_norm.data(), hidden_, n, eps_);

            if (L.is_attn) {
                float * qkv_buf = ws_qkv_attn_.as<float>();
                float * ao = ws_ao_.as<float>();
                if (L.fused_qkv_attn) {
                    const int tot = q_dim + 2 * kv_dim;
                    cpu_linear(L.qkv_attn, nr, n, qkv_buf, tot, false, scratch_, pool_);
                    auto prep_qkv = [&](int t0, int t1) {
                        for (int t = t0; t < t1; ++t) {
                            float * qt = qkv_buf + static_cast<size_t>(t) * static_cast<size_t>(tot);
                            float * kt = qt + q_dim;
                            float * vt = kt + kv_dim;
                            cpu_rmsnorm_strided_f32(qt, 2 * hd_, qt, 2 * hd_, L.q_norm.data(), hd_, heads_, eps_);
                            cpu_rmsnorm_strided_f32(kt, hd_, kt, hd_, L.k_norm.data(), hd_, kv_heads_, eps_);
                            cpu_rope_neox_batch_f32(qt, 1, q_dim, heads_, 2 * hd_, rot_, &positions[static_cast<size_t>(t)], theta_);
                            cpu_rope_neox_batch_f32(kt, 1, kv_dim, kv_heads_, hd_, rot_, &positions[static_cast<size_t>(t)], theta_);
                            cpu_kv_write_f16(kt, vt, sl.kc[static_cast<size_t>(L.type_idx)].as<uint16_t>(),
                                             sl.vc[static_cast<size_t>(L.type_idx)].as<uint16_t>(),
                                             1, kv_heads_, hd_, &positions[static_cast<size_t>(t)], 0);
                        }
                    };
                    if (n >= 8) {
                        const int gr = std::max(2, (n + pool_.threads() - 1) / pool_.threads());
                        pool_.parallel_chunks(n, gr, prep_qkv);
                    } else {
                        prep_qkv(0, n);
                    }
                    cpu_attention_causal_f16kv(qkv_buf, tot, 2 * hd_, true,
                                               sl.kc[static_cast<size_t>(L.type_idx)].as<uint16_t>(),
                                               sl.vc[static_cast<size_t>(L.type_idx)].as<uint16_t>(),
                                               ao, n, heads_, kv_heads_, hd_, positions.data(),
                                               0, 0, 1.0f / std::sqrt(static_cast<float>(hd_)), pool_);
                } else if (L.fused_qk_attn) {
                    const int qk_dim = q_dim + kv_dim;
                    float * qk_ptr = qkv_buf;
                    float * v_ptr = qk_ptr + static_cast<size_t>(n) * static_cast<size_t>(qk_dim);
                    const CpuLinearOut qkv_grp[2] = {
                        {&L.qk_attn, qk_ptr, qk_dim, false},
                        {&L.v, v_ptr, kv_dim, false},
                    };
                    cpu_linear_group(qkv_grp, 2, nr, n, scratch_, pool_);
                    auto prep_qk = [&](int t0, int t1) {
                        for (int t = t0; t < t1; ++t) {
                            float * qt = qk_ptr + static_cast<size_t>(t) * static_cast<size_t>(qk_dim);
                            float * kt = qt + q_dim;
                            float * vt = v_ptr + static_cast<size_t>(t) * static_cast<size_t>(kv_dim);
                            cpu_rmsnorm_strided_f32(qt, 2 * hd_, qt, 2 * hd_, L.q_norm.data(), hd_, heads_, eps_);
                            cpu_rmsnorm_strided_f32(kt, hd_, kt, hd_, L.k_norm.data(), hd_, kv_heads_, eps_);
                            cpu_rope_neox_batch_f32(qt, 1, q_dim, heads_, 2 * hd_, rot_, &positions[static_cast<size_t>(t)], theta_);
                            cpu_rope_neox_batch_f32(kt, 1, kv_dim, kv_heads_, hd_, rot_, &positions[static_cast<size_t>(t)], theta_);
                            cpu_kv_write_f16(kt, vt, sl.kc[static_cast<size_t>(L.type_idx)].as<uint16_t>(),
                                             sl.vc[static_cast<size_t>(L.type_idx)].as<uint16_t>(),
                                             1, kv_heads_, hd_, &positions[static_cast<size_t>(t)], 0);
                        }
                    };
                    if (n >= 8) {
                        const int gr = std::max(2, (n + pool_.threads() - 1) / pool_.threads());
                        pool_.parallel_chunks(n, gr, prep_qk);
                    } else {
                        prep_qk(0, n);
                    }
                    cpu_attention_causal_f16kv(qk_ptr, qk_dim, 2 * hd_, true,
                                               sl.kc[static_cast<size_t>(L.type_idx)].as<uint16_t>(),
                                               sl.vc[static_cast<size_t>(L.type_idx)].as<uint16_t>(),
                                               ao, n, heads_, kv_heads_, hd_, positions.data(),
                                               0, 0, 1.0f / std::sqrt(static_cast<float>(hd_)), pool_);
                } else {
                    float * q_ptr = qkv_buf;
                    float * k_ptr = q_ptr + static_cast<size_t>(n) * static_cast<size_t>(q_dim);
                    float * v_ptr = k_ptr + static_cast<size_t>(n) * static_cast<size_t>(kv_dim);
                    cpu_linear(L.q, nr, n, q_ptr, q_dim, false, scratch_, pool_);
                    cpu_linear(L.k, nr, n, k_ptr, kv_dim, false, scratch_, pool_);
                    cpu_linear(L.v, nr, n, v_ptr, kv_dim, false, scratch_, pool_);
                    cpu_rmsnorm_strided_f32(q_ptr, 2 * hd_, q_ptr, 2 * hd_, L.q_norm.data(), hd_, n * heads_, eps_);
                    cpu_rmsnorm_strided_f32(k_ptr, hd_, k_ptr, hd_, L.k_norm.data(), hd_, n * kv_heads_, eps_);
                    cpu_rope_neox_batch_f32(q_ptr, n, q_dim, heads_, 2 * hd_, rot_, positions.data(), theta_);
                    cpu_rope_neox_batch_f32(k_ptr, n, kv_dim, kv_heads_, hd_, rot_, positions.data(), theta_);
                    cpu_kv_write_f16(k_ptr, v_ptr, sl.kc[static_cast<size_t>(L.type_idx)].as<uint16_t>(),
                                     sl.vc[static_cast<size_t>(L.type_idx)].as<uint16_t>(),
                                     n, kv_heads_, hd_, positions.data(), 0);
                    cpu_attention_causal_f16kv(q_ptr, q_dim, 2 * hd_, true,
                                               sl.kc[static_cast<size_t>(L.type_idx)].as<uint16_t>(),
                                               sl.vc[static_cast<size_t>(L.type_idx)].as<uint16_t>(),
                                               ao, n, heads_, kv_heads_, hd_, positions.data(),
                                               0, 0, 1.0f / std::sqrt(static_cast<float>(hd_)), pool_);
                }
                cpu_linear(L.o, ao, n, x, hidden_, true, scratch_, pool_);
            } else {
                float * qkvz = ws_qkvz_gdn_.as<float>();
                float * filt = ws_filt_.as<float>();
                float * ab = ws_ab_.as<float>();
                float * go = ws_go_.as<float>();

                float * qkv_ptr = qkvz;
                float * z_ptr = qkvz + static_cast<size_t>(n) * static_cast<size_t>(width_);
                float * a_ptr = ab;
                float * b_ptr = ab + static_cast<size_t>(n) * static_cast<size_t>(vh_);
                if (!L.fused_qkvz_gdn) {
                    CpuLinearOut gdn_grp[4];
                    int n_g = 0;
                    gdn_grp[n_g++] = {&L.qkv_gdn, qkv_ptr, width_, false};
                    gdn_grp[n_g++] = {&L.z_gdn, z_ptr, vz_dim, false};
                    if (L.fused_alpha_beta && n == 1) {
                        gdn_grp[n_g++] = {&L.alpha_beta, ab, 2 * vh_, false};
                        cpu_linear_group(gdn_grp, n_g, nr, 1, scratch_, pool_);
                        b_ptr = ab + vh_;
                    } else if (L.fused_alpha_beta) {
                        float * raw_ab = ws_gu_.as<float>();
                        gdn_grp[n_g++] = {&L.alpha_beta, raw_ab, 2 * vh_, false};
                        cpu_linear_group(gdn_grp, n_g, nr, n, scratch_, pool_);
                        for (int t = 0; t < n; ++t) {
                            const float * st = raw_ab + static_cast<size_t>(t) * static_cast<size_t>(2 * vh_);
                            std::memcpy(a_ptr + static_cast<size_t>(t) * static_cast<size_t>(vh_), st, static_cast<size_t>(vh_) * sizeof(float));
                            std::memcpy(b_ptr + static_cast<size_t>(t) * static_cast<size_t>(vh_), st + vh_, static_cast<size_t>(vh_) * sizeof(float));
                        }
                    } else {
                        gdn_grp[n_g++] = {&L.alpha, a_ptr, vh_, false};
                        gdn_grp[n_g++] = {&L.beta, b_ptr, vh_, false};
                        cpu_linear_group(gdn_grp, n_g, nr, n, scratch_, pool_);
                    }
                } else if (n == 1) {
                    const int tot_g = width_ + vz_dim;
                    z_ptr = qkvz + width_;
                    CpuLinearOut gdn_grp[3];
                    int n_g = 0;
                    gdn_grp[n_g++] = {&L.qkvz_gdn, qkvz, tot_g, false};
                    if (L.fused_alpha_beta) {
                        gdn_grp[n_g++] = {&L.alpha_beta, ab, 2 * vh_, false};
                        cpu_linear_group(gdn_grp, n_g, nr, 1, scratch_, pool_);
                        b_ptr = ab + vh_;
                    } else {
                        gdn_grp[n_g++] = {&L.alpha, a_ptr, vh_, false};
                        gdn_grp[n_g++] = {&L.beta, b_ptr, vh_, false};
                        cpu_linear_group(gdn_grp, n_g, nr, 1, scratch_, pool_);
                    }
                } else {
                    const int tot_g = width_ + vz_dim;
                    float * raw_g = ws_gu_.as<float>();
                    cpu_linear(L.qkvz_gdn, nr, n, raw_g, tot_g, false, scratch_, pool_);
                    auto split_qkvz = [&](int t0, int t1) {
                        for (int t = t0; t < t1; ++t) {
                            const float * st = raw_g + static_cast<size_t>(t) * static_cast<size_t>(tot_g);
                            std::memcpy(qkv_ptr + static_cast<size_t>(t) * static_cast<size_t>(width_), st, static_cast<size_t>(width_) * sizeof(float));
                            std::memcpy(z_ptr + static_cast<size_t>(t) * static_cast<size_t>(vz_dim), st + width_, static_cast<size_t>(vz_dim) * sizeof(float));
                        }
                    };
                    if (n >= 16) {
                        const int gr = std::max(4, (n + pool_.threads() - 1) / pool_.threads());
                        pool_.parallel_chunks(n, gr, split_qkvz);
                    } else {
                        split_qkvz(0, n);
                    }
                    if (L.fused_alpha_beta) {
                        float * raw_ab = ws_gu_.as<float>();
                        cpu_linear(L.alpha_beta, nr, n, raw_ab, 2 * vh_, false, scratch_, pool_);
                        for (int t = 0; t < n; ++t) {
                            const float * st = raw_ab + static_cast<size_t>(t) * static_cast<size_t>(2 * vh_);
                            std::memcpy(a_ptr + static_cast<size_t>(t) * static_cast<size_t>(vh_), st, static_cast<size_t>(vh_) * sizeof(float));
                            std::memcpy(b_ptr + static_cast<size_t>(t) * static_cast<size_t>(vh_), st + vh_, static_cast<size_t>(vh_) * sizeof(float));
                        }
                    } else {
                        const CpuLinearOut ab_grp[2] = {{&L.alpha, a_ptr, vh_, false}, {&L.beta, b_ptr, vh_, false}};
                        cpu_linear_group(ab_grp, 2, nr, n, scratch_, pool_);
                    }
                }

                const size_t gi = static_cast<size_t>(L.type_idx);
                float * hist_l = sl.gdn_hist.as<float>() + gi * hist_elems_per_layer_;
                float * state_l = sl.gdn_state.as<float>() + gi * state_elems_per_layer_;
                float * save_h = save_steps
                                     ? (ws_verify_hist_.as<float>() + gi * static_cast<size_t>(kMaxVerify) * hist_elems_per_layer_)
                                     : nullptr;
                float * save_s = save_steps
                                     ? (ws_verify_state_.as<float>() + gi * static_cast<size_t>(kMaxVerify) * state_elems_per_layer_)
                                     : nullptr;
                GdnSnapPoint pts[kMaxInflightSnaps];
                int npts = 0;
                for (int si = 0; si < n_snaps && si < kMaxInflightSnaps; ++si) {
                    if (snaps && snap_t && snaps[si]) {
                        pts[npts++] = {
                            static_cast<int>(snap_t[si]),
                            snaps[si]->gdn_hist.as<float>() + gi * hist_elems_per_layer_,
                            snaps[si]->gdn_state.as<float>() + gi * state_elems_per_layer_,
                        };
                    }
                }

                cpu_gdn_conv_silu_batch_f32(qkv_ptr, hist_l, L.conv_w.data(), filt, n, width_, conv_, &pool_,
                                            save_h, pts, npts);
                cpu_gdn_delta_out_batch_f32(filt, z_ptr, a_ptr, b_ptr, L.ssm_a.data(), L.dt_bias.data(), L.ssm_norm.data(),
                                            state_l, go, n, kh_, vh_, dk_, dv_, eps_, pool_,
                                            save_s, pts, npts);
                cpu_linear(L.out_gdn, go, n, x, hidden_, true, scratch_, pool_);
            }

            // FFN / MoE block
            cpu_rmsnorm_strided_f32(x, hidden_, nr, hidden_, L.post_norm.data(), hidden_, n, eps_);
            if (moe_) {
                forward_moe_ffn(L, nr, x, n);
            } else {
                float * gu = ws_gu_.as<float>();
                float * mlp = ws_mlp_.as<float>();
                if (L.fused_gate_up) {
                    cpu_linear(L.gate_up, nr, n, gu, 2 * ffn_, false, scratch_, pool_);
                    cpu_swiglu_split_f32(gu, mlp, n, ffn_, &pool_);
                } else {
                    float * up = gu + static_cast<size_t>(n) * static_cast<size_t>(ffn_);
                    cpu_linear(L.gate, nr, n, gu, ffn_, false, scratch_, pool_);
                    cpu_linear(L.up, nr, n, up, ffn_, false, scratch_, pool_);
                    cpu_swiglu_f32(gu, up, mlp, n * ffn_);
                }
                cpu_linear(L.down, mlp, n, x, hidden_, true, scratch_, pool_);
            }
        }
        if (gather_ro && !sl.ro_pos.empty()) {
            for (size_t i = 0; i < sl.ro_pos.size(); ++i) {
                const uint32_t rp = sl.ro_pos[i];
                if (rp >= pos0 && rp < pos0 + static_cast<uint32_t>(n)) {
                    std::memcpy(sl.ro_hidden.data() + i * static_cast<size_t>(hidden_),
                                x + static_cast<size_t>(rp - pos0) * static_cast<size_t>(hidden_),
                                static_cast<size_t>(hidden_) * sizeof(float));
                }
            }
        }
    }

    void forward_moe_ffn(const Qwen35Layer & L, const float * nr, float * x, int n) {
        std::vector<float> rlog(static_cast<size_t>(n) * static_cast<size_t>(experts_));
        std::vector<float> sh_g(static_cast<size_t>(n));
        cpu_linear(L.router, nr, n, rlog.data(), experts_, false, scratch_, pool_);
        cpu_linear(L.sh_gate_Input, nr, n, sh_g.data(), 1, false, scratch_, pool_);

        float * gu = ws_gu_.as<float>();
        float * mlp = ws_mlp_.as<float>();
        float * up = gu + static_cast<size_t>(n) * static_cast<size_t>(ffn_);
        cpu_linear(L.sh_gate, nr, n, gu, ffn_, false, scratch_, pool_);
        cpu_linear(L.sh_up, nr, n, up, ffn_, false, scratch_, pool_);
        cpu_swiglu_f32(gu, up, mlp, n * ffn_);
        std::vector<float> sh_out(static_cast<size_t>(n) * static_cast<size_t>(hidden_));
        cpu_linear(L.sh_down, mlp, n, sh_out.data(), hidden_, false, scratch_, pool_);

        std::vector<float> routed(static_cast<size_t>(hidden_));
        for (int t = 0; t < n; ++t) {
            const MoeSelection sel = moe_route(route_cfg_, rlog.data() + static_cast<size_t>(t) * static_cast<size_t>(experts_), nullptr);
            cpu::moe_experts(L.bank, nr + static_cast<size_t>(t) * static_cast<size_t>(hidden_),
                             sel.ids.data(), sel.weights.data(), expert_k_, routed.data(), *moe_pool_, moe_scratch_);
            const float sig = 1.0f / (1.0f + std::exp(-sh_g[static_cast<size_t>(t)]));
            float * xt = x + static_cast<size_t>(t) * static_cast<size_t>(hidden_);
            const float * st = sh_out.data() + static_cast<size_t>(t) * static_cast<size_t>(hidden_);
            for (int d = 0; d < hidden_; ++d) {
                xt[d] += routed[static_cast<size_t>(d)] + sig * st[d];
            }
        }
    }

    void finish_readouts(SlotState & sl) {
        const size_t R = sl.ro_pos.size();
        sl.ro_out.assign(R, {});
        std::vector<float> normed(R * static_cast<size_t>(hidden_));
        cpu_rmsnorm_strided_f32(sl.ro_hidden.data(), hidden_, normed.data(), hidden_, out_norm_.data(),
                                hidden_, static_cast<int>(R), eps_);

        // readouts are log-softmax over the full vocabulary (the contract of Engine::readout_logprobs)
        std::vector<float> full_logits(R * static_cast<size_t>(vocab_));
        cpu_linear(head_, normed.data(), static_cast<int>(R), full_logits.data(),
                   static_cast<int>(vocab_), false, scratch_, pool_);
        for (size_t i = 0; i < R; ++i) {
            cpu_log_softmax_gather(full_logits.data() + i * static_cast<size_t>(vocab_),
                                   vocab_, sl.ro_ids[i], sl.ro_out[i]);
        }

        sl.ro_pos.clear();
        sl.ro_ids.clear();
        sl.ro_ready = true;
    }

    uint32_t sample_from_logits(SlotState & sl, float * logits) {
        if (sl.sp.temperature <= 0.0f && !sl.sp.penalized()) {
            return static_cast<uint32_t>(std::max_element(logits, logits + vocab_) - logits);
        }
        if (sl.sp.temperature <= 0.0f) {
            const size_t r0 = sl.out.size() > static_cast<size_t>(kPresenceLastN)
                                  ? (sl.out.size() - static_cast<size_t>(kPresenceLastN))
                                  : 0;
            for (size_t i = r0; i < sl.out.size(); ++i) {
                const uint32_t tid = sl.out[i];
                if (tid >= vocab_) continue;
                if (sl.sp.repeat != 1.0f) {
                    logits[tid] = (logits[tid] > 0.0f) ? (logits[tid] / sl.sp.repeat) : (logits[tid] * sl.sp.repeat);
                }
                logits[tid] -= sl.sp.frequency + sl.sp.presence;
            }
            return static_cast<uint32_t>(std::max_element(logits, logits + vocab_) - logits);
        }
        std::vector<uint32_t> idx(vocab_);
        std::iota(idx.begin(), idx.end(), 0u);
        std::partial_sort(idx.begin(), idx.begin() + 16, idx.end(),
                          [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
        float top16[16];
        uint32_t id16[16];
        for (int i = 0; i < 16; ++i) {
            id16[i] = idx[static_cast<size_t>(i)];
            top16[i] = logits[id16[i]];
        }
        return draw(top_dist(top16, id16, sl.sp, sl.out), sl.rng);
    }

    // dense: a dense projection or the LM head, requantized under --exact off --dense-bits 6|4
    CpuMat load_mat(const std::string & name, int cols, int rows, bool pack_tiles = true, bool dense = false) {
        const auto & t = map_.file().tensors.at(name);
        if (t.ne != std::vector<uint64_t>{static_cast<uint64_t>(cols), static_cast<uint64_t>(rows)}) {
            throw std::invalid_argument("qwen35-cpu: tensor shape mismatch on " + name);
        }
        const auto bytes = map_.tensor(name);
        if (dense && dense_bits_ == 4 && t.type != GGML_Q4_0 && t.type != 12u && cols % 32 == 0) {
            return cols % 256 == 0 ? requant_q4_k(t.type, bytes.data, cols, rows, &pool_, pack_tiles)
                                   : CpuMat::requant_q4_0(t.type, bytes.data, cols, rows, &pool_, pack_tiles);
        }
        if (dense && dense_bits_ == 6 && t.type == GGML_Q8_0 && cols % 256 == 0) {
            return requant_q6_k(t.type, bytes.data, cols, rows, &pool_, pack_tiles);
        }
        CpuMat m;
        m.init_view(t.type, cols, rows, bytes.data, &pool_, pack_tiles);
        return m;
    }

    std::vector<float> load_vec_f32(const std::string & name, size_t n) {
        const auto & t = map_.file().tensors.at(name);
        uint64_t prod = 1;
        for (uint64_t d : t.ne) prod *= d;
        if (prod != n) throw std::invalid_argument("qwen35-cpu: vector size mismatch on " + name);
        const auto bytes = map_.tensor(name);
        std::vector<float> v(n);
        dequantize_host(t.type, bytes.data, v.data(), static_cast<int64_t>(n));
        return v;
    }

    void load_moe_bank(cpu::ExpertBank & b, const std::string & p) {
        b.hidden = hidden_;
        b.ff = expert_ff_;
        const auto & f = map_.file().tensors;
        auto bind = [&](const char * sfx, uint32_t & tp, const uint8_t *& ptr, int64_t & eb, int cols, int rows) {
            const auto & t = f.at(p + sfx);
            if (t.ne != std::vector<uint64_t>{static_cast<uint64_t>(cols), static_cast<uint64_t>(rows), static_cast<uint64_t>(experts_)}) {
                throw std::invalid_argument("qwen35moe-cpu: invalid expert shape " + p + sfx);
            }
            tp = t.type;
            ptr = reinterpret_cast<const uint8_t *>(map_.tensor(p + sfx).data);
            eb = static_cast<int64_t>(t.bytes / static_cast<uint64_t>(experts_));
        };
        bind("ffn_gate_exps.weight", b.gate_type, b.gate, b.gate_bytes, hidden_, expert_ff_);
        bind("ffn_up_exps.weight", b.up_type, b.up, b.up_bytes, hidden_, expert_ff_);
        bind("ffn_down_exps.weight", b.down_type, b.down, b.down_bytes, expert_ff_, hidden_);
        if (!cpu::expert_bank_supported(b)) {
            throw std::invalid_argument("qwen35moe-cpu: unsupported expert quant types in " + p);
        }
    }

    MappedGguf map_;
    int64_t reused_ = -1;  // prompt_reused()
    CpuFastPool pool_;
    std::unique_ptr<cpu::SpinPool> moe_pool_;  // qwen35moe only
    cpu::MoeScratch moe_scratch_;
    MoeConfig route_cfg_;
    LinearScratch scratch_;

    bool moe_ = false;
    int dense_bits_ = 8;  // --exact off --dense-bits 6|4: dense projections + LM head requantized at load to Q6_K | Q4_K
                          // (Q4_0 where cols % 256 != 0); 8 keeps the file's types
    bool spec_enabled_ = true;
    int layers_ = 0, hidden_ = 0, ffn_ = 0, heads_ = 0, kv_heads_ = 0, hd_ = 0, rot_ = 0;
    int kh_ = 0, vh_ = 0, dk_ = 0, dv_ = 0, conv_ = 0, interval_ = 0, width_ = 0;
    int experts_ = 0, expert_k_ = 0, expert_ff_ = 0;
    int n_attn_layers_ = 0, n_gdn_layers_ = 0;
    int n_slots_ = 1, cur_slot_ = 0, max_cols_ = kChunk;
    uint32_t vocab_ = 0, eos_ = 0, context_ = 4096;
    float eps_ = 1e-6f, theta_ = 10000.0f;
    size_t hist_elems_per_layer_ = 0;
    size_t state_elems_per_layer_ = 0;

    CpuMat embed_;
    CpuMat head_;
    std::vector<float> out_norm_;
    std::vector<Qwen35Layer> L_;
    std::vector<uint32_t> stop_ids_;

    AlignedBuf ws_x_, ws_norm_, ws_qkv_attn_, ws_ao_, ws_qkvz_gdn_, ws_filt_, ws_ab_, ws_go_, ws_gu_, ws_mlp_, ws_logits_;
    AlignedBuf ws_verify_hist_, ws_verify_state_;

    std::vector<SlotState> slots_state_;
    std::vector<Qwen35PrefixSnap> park_snaps_;
    uint64_t park_clock_ = 0;
    std::vector<uint32_t> last_req_tokens_;
    std::vector<uint32_t> shared_out_history_;
    std::function<void()> first_hook_;
};

}  // namespace

bool cpu_qwen35_supported(const std::filesystem::path & path, std::string * why) {
    auto fail = [&](std::string msg) {
        if (why) *why = std::move(msg);
        return false;
    };
    if (path.extension() != ".gguf") return fail("not a .gguf file");
    try {
        const GgufFile f = gguf_open(path.string());
        const std::string arch = f.str("general.architecture");
        if (arch != "qwen35" && arch != "qwen35moe") return fail("architecture is " + arch);
        for (const auto & [name, t] : f.tensors) {
            if (t.ne.size() >= 2 && !cpu_mat_type_supported(t.type)) {
                return fail(name + " has unsupported weight type " + std::to_string(t.type));
            }
        }
        return true;
    } catch (const std::exception & e) {
        return fail(e.what());
    }
}

std::unique_ptr<Engine> make_cpu_qwen35_engine(
    const std::string & weights,
    const std::string &,
    uint32_t context,
    int n_slots,
    const EngineOptions & options
) {
    return std::make_unique<CpuQwen35Engine>(weights, context, n_slots, options);
}

}  // namespace tqllm
