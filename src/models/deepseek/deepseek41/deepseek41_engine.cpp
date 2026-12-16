#include "deepseek41_engine.hpp"
#include "deepseek41_arch.hpp"
#include "deepseek41_cpu.hpp"
#include "deepseek41_engram.hpp"
#include "deepseek41_host_tier.hpp"
#include "deepseek41_kernels.cuh"
#include "deepseek41_spec.hpp"
#include "deepseek41_state.hpp"

#include "common_kernels.cuh"
#include "debug.hpp"
#include "dequant.hpp"
#include "device_free.hpp"
#include "device_free_cuda.hpp"
#include "expert_bank_plan.hpp"
#include "gguf.hpp"
#include "gguf_mapped.hpp"
#include "host_expert_tier.hpp"
#include "layer_split.hpp"
#include "moe_common.cuh"
#include "moe_kernels.cuh"
#include "packed_experts.hpp"
#include "quant_kernels.cuh"
#include "stacked_experts.hpp"
#include "suffix_copy.hpp"
#include "token_sampling.hpp"
#include "tp_comm.hpp"
#include "tq3_expert_cache.hpp"
#include "tqllm/tokenizer.hpp"
#include "weight_format.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tqllm {
namespace {

using bf16 = __nv_bfloat16;
using ds41_detail::Buf;
using ds41_detail::ck;
using ds41_detail::DsLayer;
using ds41_detail::M;
using ds41_detail::split_count;

constexpr int kSmallRows = 32;
constexpr uint32_t kPrefillChunk = 128;
constexpr uint32_t kVerifyCap = 16;

class DeepSeek41Engine final : public Engine {
public:
    DeepSeek41Engine(const std::string & path, const std::string & tok_path, uint32_t context, int slots,
                     std::shared_ptr<TpComm> tp = nullptr, std::vector<uint32_t> split_at = {})
        : tp_(std::move(tp)), split_at_(std::move(split_at)) {
        if (slots != 1) throw std::invalid_argument("deepseek41: single slot (--np 1) only");
        ck(cudaStreamCreate(&stream_));
        meta_ = gguf_open(path);
        cfg_ = deepseek41_validate_gguf(meta_);
        context_ = std::min(context ? context : 4096u, cfg_.context_length);
        tok_.load(tok_path.empty() ? path : tok_path);
        dump_ = tqllm::debug_on("ds41_dump");
        prof_ = tqllm::debug_on("ds41_prof");
        if (const char * d = std::getenv("TQLLM_DS41_DRAFT")) draft_ = (std::atoi(d) != 0);
        if (const char * v = std::getenv("TQLLM_DS41_NVFP4")) nvfp4_ = std::atoi(v);
        if (const char * v = std::getenv("TQLLM_DS41_PREWARM")) prewarm_ = std::max(0, std::atoi(v));

        plan_split();
        open_maps();
        load_dense();
        alloc();
        init_banks();
    }

    ~DeepSeek41Engine() override {
        if (prof_ && prof_toks_ > 0) report_prof();
        if (bank_) {
            report_bank();
            bank_.reset();
        }
        host_tier_.reset();
        if (h_embed_pin_) cudaFreeHost(h_embed_pin_);
        if (h_pm0_pin_) cudaFreeHost(h_pm0_pin_);
        if (h_routed_pin_) cudaFreeHost(h_routed_pin_);
        if (h_slots_pin_) cudaFreeHost(h_slots_pin_);
        if (h_next_pin_) cudaFreeHost(h_next_pin_);
        if (ev_route_) cudaEventDestroy(ev_route_);
        for (auto & ev : ev_p_) if (ev) cudaEventDestroy(ev);
        if (cublas_) cublasDestroy(cublas_);
        if (copy_) cudaStreamDestroy(copy_);
        if (stream_) cudaStreamDestroy(stream_);
    }

    uint32_t step(uint32_t token, uint32_t pos, bool sample, float * capture) override {
        if (capture) throw std::runtime_error("deepseek41: hidden-state capture not supported");
        forward_one(token, pos, sample);
        last_logits_row_ = 0;
        if (!sample) return 0;
        ck(cudaMemcpyAsync(h_next_pin_, amax_.p, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream_));
        ck(cudaStreamSynchronize(stream_));
        return *h_next_pin_;
    }

    void verify(const uint32_t * tokens, int n, uint32_t pos, uint32_t * next) override {
        if (n <= 0) return;
        if (n == 1) {
            forward_one(tokens[0], pos, next != nullptr);
            last_logits_row_ = 0;
            if (next) {
                ck(cudaMemcpyAsync(next, amax_.p, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream_));
                ck(cudaStreamSynchronize(stream_));
            }
            verified_ = 1;
            verified_pos_ = pos;
            can_commit_ = false;
            return;
        }
        if (uint32_t(n) > kVerifyCap || uint32_t(n) > batch_cap_ || uint32_t(n) > cfg_.sliding_window) {
            for (int i = 0; i < n; ++i) {
                const uint32_t t = step(tokens[i], pos + uint32_t(i), next != nullptr, nullptr);
                if (next) next[i] = t;
            }
            verified_ = n;
            verified_pos_ = pos;
            can_commit_ = false;
            return;
        }
        snapshot_verify_state(pos, uint32_t(n));
        forward_batch(tokens, uint32_t(n), pos, /*sample_all=*/true, /*save_comp_hist=*/true);
        last_logits_row_ = uint32_t(n - 1);
        if (next) {
            ck(cudaMemcpyAsync(h_next_pin_, d_verify_next_.p, size_t(n) * sizeof(uint32_t), cudaMemcpyDeviceToHost,
                               stream_));
            ck(cudaStreamSynchronize(stream_));
            for (int i = 0; i < n; ++i) next[i] = h_next_pin_[i];
        }
        verified_ = n;
        verified_pos_ = pos;
        can_commit_ = true;
    }

    void commit(int k) override {
        if (!can_commit_ || k == verified_) {
            can_commit_ = false;
            return;
        }
        if (k < 1 || k > verified_) {
            throw std::runtime_error("deepseek41: commit(" + std::to_string(k) + ") outside [1," +
                                     std::to_string(verified_) + "]");
        }
        restore_verify_state(verified_pos_, uint32_t(k), uint32_t(verified_));
        history_.resize(size_t(verified_pos_) + size_t(k));
        verified_ = k;
        can_commit_ = false;
    }

    bool prefill_state(const std::vector<uint32_t> & tokens, uint32_t pos0) override {
        if (tokens.empty()) return true;
        if (pos0 + tokens.size() + 1 > context_) throw std::runtime_error("deepseek41: prefill beyond context");
        size_t off = 0;
        while (off < tokens.size()) {
            const uint32_t n = static_cast<uint32_t>(std::min<size_t>(batch_cap_, tokens.size() - off));
            if (n == 1) forward_one(tokens[off], pos0 + uint32_t(off), false);
            else forward_batch(tokens.data() + off, n, pos0 + uint32_t(off));
            off += n;
        }
        return true;
    }

    const float * logits() const override {
        return is_last_ ? (logits_.as<float>() + size_t(last_logits_row_) * cfg_.vocab_size) : nullptr;
    }
    void synchronize() override { ck(cudaStreamSynchronize(stream_)); }
    uint32_t layers() const override { return cfg_.block_count; }
    uint32_t hidden() const override { return cfg_.embedding_length; }
    uint32_t vocab() const override { return cfg_.vocab_size; }
    uint32_t eos() const override { return tok_.eos_id(); }
    uint32_t context() const override { return context_; }

    bool incremental() const override { return true; }
    void set_ignore_eos(bool on) override { ignore_eos_ = on; }
    void set_sampling(float t, float top_p, int top_k, uint64_t seed, float presence) override {
        sp_.temperature = t;
        sp_.top_p = top_p;
        sp_.top_k = top_k;
        sp_.presence = presence;
        sp_.seed = seed;
        rng_.seed(seed ? seed : std::random_device{}());
    }
    void set_penalties(float repeat, float frequency) override {
        sp_.repeat = repeat;
        sp_.frequency = frequency;
    }

    uint32_t prefix_reuse(int, const std::vector<uint32_t> & prompt) const override {
        size_t i = 0;
        const size_t lim = std::min(prompt.size(), history_.size());
        while (i < lim && prompt[i] == history_[i]) ++i;
        if (i == prompt.size() && i > 0) --i;
        // Rolling win_kv (sliding_window) and comp_kv_state (ratio > 1) cannot be rewound in-place without
        // overwriting slots [keep - sliding_window .. keep - 1]; reuse only on clean prefix extension (rewind == 0).
        if (i < history_.size()) return 0;
        return static_cast<uint32_t>(i);
    }

    void spec_begin(const std::vector<uint32_t> & prompt, uint32_t count, int) override {
        if (prompt.empty()) throw std::runtime_error("deepseek41: empty prompt");
        if (prompt.size() + 1 >= context_) throw std::runtime_error("deepseek41: prompt fills context");
        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t keep = prefix_reuse(0, prompt);
        history_.resize(keep);
        size_t off = keep;
        const size_t batch_end = prompt.size() - 1;
        while (off < batch_end) {
            const uint32_t n = static_cast<uint32_t>(std::min<size_t>(batch_cap_, batch_end - off));
            if (n == 1) forward_one(prompt[off], uint32_t(off), false);
            else forward_batch(prompt.data() + off, n, uint32_t(off));
            off += n;
        }
        forward_one(prompt.back(), uint32_t(prompt.size() - 1), true);
        last_logits_row_ = 0;
        gen_ = GenState{};
        gen_.count = count;
        gen_.pos = static_cast<uint32_t>(prompt.size());
        gen_.done = (count == 0);
        gen_.tok = pick_token({});
        spec_.begin(prompt, draft_);
        gen_.t1 = std::chrono::steady_clock::now();
        gen_.prefill_us = static_cast<uint64_t>(
            std::chrono::duration<double, std::micro>(gen_.t1 - t0).count());
    }

    bool spec_advance() override {
        if (gen_.done) return false;
        if (tok_.is_eog(gen_.tok) && !ignore_eos_) {
            gen_.done = true;
            return false;
        }
        const auto st0 = std::chrono::steady_clock::now();
        const bool can_draft = draft_ && sp_.temperature <= 0.0f && !sp_.penalized();
        if (can_draft) {
            spec_.observe_token(gen_.tok);
            const uint32_t max_add = std::min<uint32_t>(
                std::min<uint32_t>(kVerifyCap, std::min(batch_cap_, cfg_.sliding_window)),
                std::min<uint32_t>(gen_.count - static_cast<uint32_t>(gen_.out.size()), context_ - gen_.pos - 1));
            const int room = max_add > 1 ? int(max_add - 1) : 0;
            const auto dr = room > 0 ? spec_.propose(room) : std::vector<uint32_t>{};
            if (!dr.empty()) {
                std::vector<uint32_t> blk;
                blk.reserve(1 + dr.size());
                blk.push_back(gen_.tok);
                blk.insert(blk.end(), dr.begin(), dr.end());
                std::vector<uint32_t> next_tok(blk.size());
                verify(blk.data(), int(blk.size()), gen_.pos, next_tok.data());
                gen_.out.push_back(gen_.tok);
                int k = 0;
                const int L = int(dr.size());
                while (k < L && next_tok[size_t(k)] == dr[size_t(k)] &&
                       gen_.out.size() < gen_.count && !(tok_.is_eog(dr[size_t(k)]) && !ignore_eos_)) {
                    gen_.out.push_back(dr[size_t(k)]);
                    ++k;
                }
                commit(1 + k);
                if (k > 0) spec_.observe_committed(dr.data(), size_t(k));
                gen_.pos += uint32_t(1 + k);
                gen_.tok = next_tok[size_t(k)];
                ++gen_.steps;
                gen_.drafted += uint64_t(L);
                gen_.accepted += uint64_t(k);
                const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - st0).count();
                spec_.record_step(true, L, k, secs);
                if (gen_.out.size() >= gen_.count || gen_.pos + 1 >= context_) {
                    gen_.done = true;
                    return false;
                }
                return true;
            }
        }
        gen_.out.push_back(gen_.tok);
        if (gen_.out.size() >= gen_.count || gen_.pos + 1 >= context_) {
            gen_.done = true;
            return false;
        }
        forward_one(gen_.tok, gen_.pos, true);
        last_logits_row_ = 0;
        ++gen_.pos;
        gen_.tok = pick_token(gen_.out);
        ++gen_.steps;
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - st0).count();
        spec_.record_step(false, 0, 0, secs);
        return true;
    }

    std::vector<uint32_t> spec_finish(uint64_t * stats) override {
        if (prof_ && prof_toks_ > 0) {
            report_prof();
            prof_ms_.fill(0.0);
            prof_toks_ = 0;
        }
        if (stats) {
            stats[0] = gen_.steps;
            stats[1] = gen_.drafted;
            stats[2] = gen_.accepted;
            stats[3] = static_cast<uint64_t>(
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - gen_.t1).count());
            stats[4] = gen_.prefill_us;
        }
        auto out = std::move(gen_.out);
        gen_ = GenState{};
        return out;
    }

    const std::vector<uint32_t> & spec_tokens(int) const override { return gen_.out; }

private:
    struct GenState {
        std::vector<uint32_t> out;
        uint32_t count = 0, pos = 0, tok = 0;
        uint64_t steps = 0, drafted = 0, accepted = 0, prefill_us = 0;
        std::chrono::steady_clock::time_point t1;
        bool done = true;
    };
    Ds41Speculator spec_;

    GgufFile meta_;
    DeepSeek41Config cfg_;
    uint32_t context_ = 4096;
    Tokenizer tok_;
    cudaStream_t stream_ = nullptr;
    cudaStream_t copy_ = nullptr;
    cublasHandle_t cublas_ = nullptr;
    uint32_t batch_cap_ = 1;
    std::vector<std::unique_ptr<MappedGguf>> maps_;
    std::map<std::string, const MappedGguf *> map_of_;
    const MappedGguf * ple_map_ = nullptr;
    std::vector<Buf> owned_;
    std::vector<DsLayer> L_;

    const float * out_norm_ = nullptr;
    M out_;
    std::vector<float> h_embed_;
    std::vector<uint32_t> history_;

    std::shared_ptr<TpComm> tp_;
    std::vector<uint32_t> split_at_;
    std::vector<LayerRange> ranges_;
    LayerRange lr_{0, 0};
    bool is_first_ = true;
    bool is_last_ = true;
    bool owns_engram_ = false;
    bool can_tile_experts_ = false;
    size_t host_avail_init_ = 0;
    size_t total_routed_bytes_ = 0;
    size_t auto_bank_bytes_ = 0;

    bool bank_mode_ = false;
    bool f32_experts_ = false;
    bool pf_ = false;
    int slots_ = 0;
    size_t budget_ = 0;
    std::vector<size_t> slot_bytes_;
    std::vector<double> spread_;
    std::vector<std::vector<int>> pf_hist_;
    Ds41HostTierState host_tier_;
    std::unique_ptr<MixedExpertCache> bank_;

    // Device workspaces (sized up to batch_cap_ tokens)
    Buf d_h_[2];
    Buf d_pre_mix_, d_hc_pre_, d_hc_post_, d_hc_comb_, d_attn_pre_;
    Buf d_mix_raw_, d_x_norm_, d_x_norm_h_, d_qr_, d_qr_h_;
    Buf d_q_, d_kv_cur_, d_latent_, d_ik_;
    Buf d_comp_ckv_, d_comp_cgate_, d_topk_batch_;
    Buf d_iq_, d_iq_h_, d_iw_, d_idx_scores_, d_idx_scratch_;
    Buf d_o_, d_o_h_, d_o_lora_, d_o_lora_h_, d_sub_out_;
    Buf d_o_grp_h_, d_o_lora_grp_;
    Buf d_ekv_, d_ple_, d_ple_h_;
    Buf d_router_logits_, d_exp_ids_, d_exp_w_, d_slots_;
    Buf dedup_gu_, dedup_dn_, d_dedup_slots_, slot_iota_;
    Buf moe_counts_, moe_groups_, mq_x_, mq_a_, mq_tiles_;
    Buf ye_g_, ye_u_, yd_, exp_act_, sh_g_, sh_u_, sh_act_, sh_out_;
    Buf logits_, amax_, d_verify_next_, bf_scratch_, f32_scratch_, mv_partial_, wdq_;
    Buf nvf4_tmp_h_, nvf4_tmp_f_;
    Buf d_cos_base_, d_sin_base_, d_cos_yarn_, d_sin_yarn_;
    size_t max_mv_elems_ = 0, max_head_elems_ = 0, max_wdq_elems_ = 0, max_split_elems_ = 0;

    float * h_embed_pin_ = nullptr, * h_pm0_pin_ = nullptr;
    int32_t * h_routed_pin_ = nullptr, * h_slots_pin_ = nullptr;
    uint32_t * h_next_pin_ = nullptr;
    cudaEvent_t ev_route_ = nullptr;
    std::array<cudaEvent_t, 9> ev_p_{};
    std::array<double, 8> prof_ms_{};
    uint64_t prof_toks_ = 0;
    uint32_t last_logits_row_ = 0, verified_pos_ = 0;
    int verified_ = 0, nvfp4_ = 1, prewarm_ = 0;
    bool can_commit_ = false, draft_ = true, prof_ = false, dump_ = false, ignore_eos_ = false;
    SamplingParams sp_{};
    std::mt19937_64 rng_{1337};
    GenState gen_;

    void plan_split() {
        {
            std::ifstream mi("/proc/meminfo");
            const std::string text(std::istreambuf_iterator<char>(mi), {});
            host_avail_init_ = std::min(tqllm::host_available_bytes(text), tqllm::host_ram_bytes());
        }
        ranges_ = ds41_agree_split(cfg_, meta_, tp_, split_at_, device_free_bytes());
        const int r = tp_ ? tp_->rank() : 0;
        const int w = tp_ ? tp_->world() : 1;
        lr_ = ranges_[size_t(r)];
        is_first_ = (r == 0);
        is_last_ = (r == w - 1);
        owns_engram_ = false;
        for (uint32_t l = lr_.lo; l < lr_.hi; ++l) {
            if (cfg_.layer_engram_index[l] >= 0) {
                owns_engram_ = true;
                break;
            }
        }
    }

    void open_maps() {
        for (const auto & [name, t] : meta_.tensors) {
            const std::string f = t.file.empty() ? meta_.path : t.file;
            if (!map_of_.count(f)) {
                maps_.push_back(std::make_unique<MappedGguf>(f));
                map_of_[f] = maps_.back().get();
            }
            if ((prewarm_ <= 0 && name.find("_exps.weight") != std::string::npos) ||
                (owns_engram_ && name == "per_layer_token_embd.weight")) {
                map_of_.at(f)->advise_random(name);
            }
        }
        if (owns_engram_) {
            const auto & pt = tensor("per_layer_token_embd.weight");
            ple_map_ = map_of_.at(pt.file.empty() ? meta_.path : pt.file);
        }
    }

    const GgufTensor & tensor(const std::string & n) const {
        const auto it = meta_.tensors.find(n);
        if (it == meta_.tensors.end()) throw std::runtime_error("deepseek41: missing tensor " + n);
        return it->second;
    }

    GgufBytes bytes(const std::string & n) const {
        const auto & t = tensor(n);
        return map_of_.at(t.file.empty() ? meta_.path : t.file)->tensor(n);
    }

    const void * put(const void * host, size_t n) {
        owned_.emplace_back(n);
        ck(cudaMemcpyAsync(owned_.back().p, host, n, cudaMemcpyHostToDevice, stream_));
        ck(cudaStreamSynchronize(stream_));
        return owned_.back().p;
    }

    std::vector<float> host_f32(const std::string & n) const {
        const auto & t = tensor(n);
        uint64_t ne = 1;
        for (auto d : t.ne) ne *= d;
        std::vector<float> v(size_t(ne), 0.0f);
        dequantize_host(t.type, bytes(n).data, v.data(), int64_t(ne));
        return v;
    }

    const float * vec(const std::string & n) {
        const auto v = host_f32(n);
        return static_cast<const float *>(put(v.data(), v.size() * sizeof(float)));
    }

    M mat_slice(const std::string & n, int rows, int cols, uint32_t ggml_type, const char * raw_ptr, size_t raw_bytes) {
        M r;
        r.rows = rows;
        r.cols = cols;
        const WeightFormat * wf = (ggml_type == GGML_F32 || rows <= kSmallRows) ? nullptr : weight_format(ggml_type);
        const WeightFormat * nvf4_wf = nvfp4_ > 0 ? weight_format(1018) : nullptr;
        const bool is_router = (n.find("ffn_gate_inp") != std::string::npos);
        const bool want_nvf4 = nvf4_wf && (ggml_type != GGML_F32 || is_router) && rows > kSmallRows && cols >= 64 &&
                               (cols % 64) == 0 && (nvfp4_ == 1 || n != "output.weight");
        if (want_nvf4) {
            const size_t elems = size_t(rows) * size_t(cols);
            const size_t need_h = elems * sizeof(__half);
            if (need_h > nvf4_tmp_h_.bytes) nvf4_tmp_h_ = Buf(need_h);
            bool ok_h = false;
            if (wf) {
                try {
                    std::vector<Buf> tmp_owned;
                    std::vector<char> raw(raw_ptr, raw_ptr + raw_bytes);
                    Mat lm = wf->load(raw, rows, cols, [&](const void * h, size_t s) -> const void * {
                        tmp_owned.emplace_back(s);
                        ck(cudaMemcpyAsync(tmp_owned.back().p, h, s, cudaMemcpyHostToDevice, stream_));
                        ck(cudaStreamSynchronize(stream_));
                        return tmp_owned.back().p;
                    }, stream_);
                    if (lm.fmt && lm.fmt->basis() == Basis::Plain) {
                        lm.fmt->dequant_h(lm, nvf4_tmp_h_.as<__half>(), stream_);
                        ck(cudaStreamSynchronize(stream_));
                        ok_h = true;
                    }
                } catch (const std::exception &) {
                    ok_h = false;
                }
            } else {
                std::vector<float> vf(elems, 0.0f);
                dequantize_host(ggml_type, raw_ptr, vf.data(), int64_t(elems));
                if (elems * sizeof(float) > nvf4_tmp_f_.bytes) nvf4_tmp_f_ = Buf(elems * sizeof(float));
                ck(cudaMemcpyAsync(nvf4_tmp_f_.p, vf.data(), elems * sizeof(float), cudaMemcpyHostToDevice, stream_));
                tqllm_cuda::common::f32_to_half(nvf4_tmp_f_.as<float>(), nvf4_tmp_h_.as<__half>(), elems, stream_);
                ok_h = true;
            }
            if (ok_h) {
                const size_t code_b = size_t(rows) * nvf4_wf->row_bytes(cols);
                const size_t aux_b = size_t(rows) * nvf4_wf->aux_row_bytes(cols);
                owned_.emplace_back(code_b);
                void * nv_p = owned_.back().p;
                owned_.emplace_back(aux_b);
                void * nv_aux = owned_.back().p;
                tqllm_cuda::nvf4_quantize_h(nvf4_tmp_h_.as<__half>(), rows, cols,
                                            static_cast<uint8_t *>(nv_p), nv_aux, stream_);
                r.m = Mat{nv_p, 1018, rows, cols, nv_aux, nvf4_wf};
                tqllm::tile_dense(r.m, stream_);
            }
        }
        if (!r.m.fmt && wf) {
            try {
                std::vector<char> raw(raw_ptr, raw_ptr + raw_bytes);
                Mat lm = wf->load(raw, rows, cols, [this](const void * h, size_t s) { return put(h, s); }, stream_);
                if (lm.fmt && lm.fmt->basis() == Basis::Plain) {
                    r.m = lm;
                    tqllm::tile_dense(r.m, stream_);
                }
            } catch (const std::exception &) {
                r.m = Mat{};
            }
        }
        if (!r.m.fmt) {
            std::vector<float> v(size_t(rows) * size_t(cols), 0.0f);
            dequantize_host(ggml_type, raw_ptr, v.data(), int64_t(rows) * int64_t(cols));
            r.f32 = static_cast<const float *>(put(v.data(), v.size() * sizeof(float)));
            if (rows <= kSmallRows) max_split_elems_ = std::max(max_split_elems_, size_t(rows) * split_count(cols));
        }
        if (n == "output.weight") max_head_elems_ = std::max(max_head_elems_, size_t(std::max(rows, cols)));
        else max_mv_elems_ = std::max(max_mv_elems_, size_t(std::max(rows, cols)));
        if (n != "output.weight" && r.m.fmt) max_wdq_elems_ = std::max(max_wdq_elems_, size_t(rows) * size_t(cols));
        return r;
    }

    M mat(const std::string & n) {
        const auto & t = tensor(n);
        if (t.ne.size() != 2) throw std::runtime_error("deepseek41: " + n + " is not 2D");
        const auto b = bytes(n);
        return mat_slice(n, int(t.ne[1]), int(t.ne[0]), t.type, b.data, b.size);
    }

    Mat experts(const std::string & n) {
        const auto & t = tensor(n);
        const auto b = bytes(n);
        const WeightFormat * wf = weight_format(t.type);
        if (!wf) throw std::runtime_error("deepseek41: missing WeightFormat for expert type " + std::to_string(t.type));
        std::vector<char> raw(b.data, b.data + b.size);
        Mat m = wf->load(raw, int(t.ne[1]) * int(t.ne[2]), int(t.ne[0]),
                         [this](const void * h, size_t s) { return put(h, s); }, stream_);
        if (!m.fmt || !m.fmt->has_expert_matvec() || m.fmt->basis() != Basis::Plain) {
            throw std::runtime_error("deepseek41: " + n + " has no grouped expert matvec");
        }
        const int bpb = tqllm_cuda::is_tiled_experts() ? tqllm_cuda::tiled_block_bytes(m.fmt->expert_kernel_id()) : 0;
        const int rows = int(t.ne[1]), k = int(t.ne[0]), count = int(t.ne[2]);
        if (bpb > 0 && rows % 16 == 0 && (k / 32) % 4 == 0 && count > 0) {
            tqllm_cuda::tile_expert_rows_device(static_cast<char *>(const_cast<void *>(m.p)), count, rows, k, bpb,
                                                stream_);
        }
        return m;
    }

    std::array<ExpertPayload, 3> expert_payload(int layer, int expert) const {
        return stacked_expert_payload(
            "blk." + std::to_string(layer) + ".",
            [this](const std::string & n) -> const MappedGguf & {
                const auto & t = tensor(n);
                return *map_of_.at(t.file.empty() ? meta_.path : t.file);
            },
            expert);
    }

    void mv_ex(const M & m, const float * x_f32, const __half * x_f16, float * y_f32, int n = 1, int ldx = 0,
               int ldy = 0, bool allow_splitk = true) {
        if (ldx == 0) ldx = m.cols;
        if (ldy == 0) ldy = m.rows;
        if (m.f16) {
            const __half * xh = x_f16;
            if (!xh) {
                tqllm_cuda::common::f32_to_half(x_f32, f32_scratch_.as<__half>(), size_t(n) * ldx, stream_);
                xh = f32_scratch_.as<__half>();
            }
            const float one = 1.f, zero = 0.f;
            if (cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, m.rows, n, m.cols, &one, m.f16, CUDA_R_16F, m.cols,
                             xh, CUDA_R_16F, ldx, &zero, y_f32, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("deepseek41: cublasGemmEx f16 failed");
            }
            return;
        }
        if (m.f32) {
            if (n > 1 || ldx != m.cols || ldy != m.rows) {
                const float one = 1.f, zero = 0.f;
                if (cublasSgemm(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, m.rows, n, m.cols, &one, m.f32, m.cols, x_f32,
                                ldx, &zero, y_f32, ldy) != CUBLAS_STATUS_SUCCESS) {
                    throw std::runtime_error("deepseek41: cublasSgemm failed");
                }
                return;
            }
            if (allow_splitk && m.rows <= kSmallRows) {
                tqllm_cuda::common::mv_f32_splitk(m.f32, x_f32, y_f32, mv_partial_.as<float>(), m.rows, m.cols, 1,
                                                  split_count(m.cols), stream_);
            } else {
                tqllm_cuda::common::mv_f32(m.f32, x_f32, y_f32, m.rows, m.cols, 1, stream_);
            }
            return;
        }
        const __half * xh = x_f16;
        if (!xh) {
            tqllm_cuda::common::f32_to_half(x_f32, f32_scratch_.as<__half>(), size_t(n) * ldx, stream_);
            xh = f32_scratch_.as<__half>();
        }
        const bool prefer_nvf4_mv = (m.m.fmt->u4h_id() == 16 && n <= 32 && m.rows <= 8192);
        if (!prefer_nvf4_mv && n > m.m.fmt->max_matvec_cols() && ldx == m.cols && ldy == m.rows &&
            n <= m.m.fmt->fused_gemm_cols() && m.m.fmt->has_gemm() && m.m.fmt->gemm_f32(m.m, xh, y_f32, n, stream_)) {
            return;
        }
        if (!prefer_nvf4_mv && (n > m.m.fmt->max_matvec_cols() || ldx != m.cols || ldy != m.rows) && cublas_ &&
            size_t(m.rows) * size_t(m.cols) * sizeof(__half) <= wdq_.bytes) {
            m.m.fmt->dequant_h(m.m, wdq_.as<__half>(), stream_);
            const float one = 1.f, zero = 0.f;
            if (cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, m.rows, n, m.cols, &one, wdq_.p, CUDA_R_16F, m.cols,
                             xh, CUDA_R_16F, ldx, &zero, y_f32, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("deepseek41: cublasGemmEx failed");
            }
            return;
        }
        if (m.f32_out != 0 && ldy == m.rows && ldx == m.cols) {
            try {
                m.m.fmt->matvec_f32(m.m, xh, y_f32, n, stream_);
                m.f32_out = 1;
                return;
            } catch (const std::runtime_error &) {
                if (m.f32_out == 1) throw;
                m.f32_out = 0;
            }
        }
        m.m.fmt->matvec(m.m, xh, bf_scratch_.as<bf16>(), n, stream_);
        tqllm_cuda::common::bf16_to_f32(bf_scratch_.as<bf16>(), y_f32, size_t(n) * m.rows, stream_);
    }

    void mv(const M & m, const float * x_f32, const __half * x_f16, float * y_f32, bool allow_splitk = true) {
        mv_ex(m, x_f32, x_f16, y_f32, 1, 0, 0, allow_splitk);
    }

    bool try_wo_a_group4(const DsLayer & Y, int n, uint32_t q_dim, uint32_t o_in, uint32_t o_mid) {
        if (n > 32 || cfg_.o_group_count == 0 || (cfg_.o_group_count % 4) != 0 || !tqllm::has_mma_m16n8() ||
            (o_in % 128) != 0 || (cfg_.o_lora_rank % 16) != 0) {
            return false;
        }
        const WeightFormat * f0 = Y.wo_a[0].m.fmt;
        if (!f0 || f0->u4h_id() != 16) return false;
        for (uint32_t g = 1; g < cfg_.o_group_count; ++g) {
            if (Y.wo_a[g].m.fmt != f0) return false;
        }
        for (uint32_t g0 = 0; g0 < cfg_.o_group_count; g0 += 4) {
            const uint8_t * wp[4] = {
                static_cast<const uint8_t *>(Y.wo_a[g0 + 0].m.p), static_cast<const uint8_t *>(Y.wo_a[g0 + 1].m.p),
                static_cast<const uint8_t *>(Y.wo_a[g0 + 2].m.p), static_cast<const uint8_t *>(Y.wo_a[g0 + 3].m.p)};
            const void * ap[4] = {Y.wo_a[g0 + 0].m.aux, Y.wo_a[g0 + 1].m.aux,
                                  Y.wo_a[g0 + 2].m.aux, Y.wo_a[g0 + 3].m.aux};
            if (!tqllm_cuda::u4h_group4_nvf4t_f32(wp, ap, int(cfg_.o_lora_rank), int(o_in), n,
                                                  d_o_h_.as<__half>() + size_t(g0) * o_in, int(q_dim), int(o_in),
                                                  d_o_lora_.as<float>() + size_t(g0) * cfg_.o_lora_rank, int(o_mid),
                                                  int(cfg_.o_lora_rank), stream_)) {
                return false;
            }
        }
        return true;
    }

    void load_dense() {
        const uint32_t nl = cfg_.block_count;
        L_.resize(nl);
        h_embed_.resize(cfg_.embedding_length);

        // Decide expert placement BEFORE uploading routed experts.
        const auto & t_exp0 = tensor("blk." + std::to_string(lr_.lo) + ".ffn_gate_exps.weight");
        f32_experts_ = (t_exp0.type == GGML_F32);
        total_routed_bytes_ = 0;
        if (!f32_experts_) {
            if (const char * v = std::getenv("TQLLM_DS41_EXPERT_SLOTS")) slots_ = std::atoi(v);
            if (slots_ < 0 || slots_ > int(cfg_.expert_count)) {
                throw std::runtime_error("deepseek41: TQLLM_DS41_EXPERT_SLOTS out of range");
            }
            if (slots_ > 0 && slots_ < int(cfg_.expert_used_count)) {
                throw std::runtime_error("deepseek41: TQLLM_DS41_EXPERT_SLOTS below expert_used_count");
            }
            const char * b_env = std::getenv("TQLLM_DS41_EXPERT_BUDGET_MB");
            for (uint32_t l = lr_.lo; l < lr_.hi; ++l) {
                const std::string p = "blk." + std::to_string(l) + ".";
                total_routed_bytes_ += tensor(p + "ffn_gate_exps.weight").bytes;
                total_routed_bytes_ += tensor(p + "ffn_up_exps.weight").bytes;
                total_routed_bytes_ += tensor(p + "ffn_down_exps.weight").bytes;
            }
            int dev = 0, integrated = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev);
            const size_t free_b = device_free_bytes();
            const size_t kHeadroom = integrated ? std::max(size_t(28) << 30, free_b / 4) : (size_t(6) << 30);
            bank_mode_ = (slots_ > 0) || (b_env != nullptr) ||
                         (total_routed_bytes_ > (size_t(1) << 30) && free_b < total_routed_bytes_ + kHeadroom);
        }
        can_tile_experts_ = !f32_experts_ && tqllm::has_mma_m16n8() &&
                            (cfg_.embedding_length % 16 == 0) && (cfg_.expert_ff % 16 == 0) &&
                            ((cfg_.embedding_length / 32) % 4 == 0) && ((cfg_.expert_ff / 32) % 4 == 0);
        tqllm_cuda::set_tiled_experts(can_tile_experts_);

        slot_bytes_.assign(nl, 0);
        spread_.assign(nl, 0.0);
        auto_bank_bytes_ = 0;

        for (uint32_t l = lr_.lo; l < lr_.hi; ++l) {
            auto & Y = L_[l];
            const std::string p = "blk." + std::to_string(l) + ".";
            Y.attn_norm = vec(p + "attn_norm.weight");
            Y.ffn_norm = vec(p + "ffn_norm.weight");
            Y.q_a_norm = vec(p + "attn_q_a_norm.weight");
            Y.kv_a_norm = vec(p + "attn_kv_a_norm.weight");
            Y.attn_sinks = vec(p + "attn_sinks.weight");

            Y.hc_fn[0] = mat(p + "hc_attn_fn.weight");
            Y.hc_base[0] = vec(p + "hc_attn_base.weight");
            Y.hc_scale[0] = vec(p + "hc_attn_scale.weight");
            Y.hc_fn[1] = mat(p + "hc_ffn_fn.weight");
            Y.hc_base[1] = vec(p + "hc_ffn_base.weight");
            Y.hc_scale[1] = vec(p + "hc_ffn_scale.weight");

            Y.q_a = mat(p + "attn_q_a.weight");
            Y.q_b = mat(p + "attn_q_b.weight");
            Y.kv = mat(p + "attn_kv.weight");
            Y.wo_b = mat(p + "attn_output_b.weight");

            // Slice attn_output_a into o_group_count independent [o_lora_rank, o_group_in] matrices.
            const auto & woa_t = tensor(p + "attn_output_a.weight");
            const auto woa_b = bytes(p + "attn_output_a.weight");
            const uint32_t o_in = (cfg_.head_count / cfg_.o_group_count) * cfg_.key_length;
            uint64_t oa_el = 0, oa_b = 0;
            gguf_block_layout(woa_t.type, oa_el, oa_b);
            const size_t oa_grp_bytes = (size_t(cfg_.o_lora_rank) * size_t(o_in) / size_t(oa_el)) * size_t(oa_b);
            Y.wo_a.resize(cfg_.o_group_count);
            for (uint32_t g = 0; g < cfg_.o_group_count; ++g) {
                Y.wo_a[g] = mat_slice(p + "attn_output_a.weight", int(cfg_.o_lora_rank), int(o_in), woa_t.type,
                                      woa_b.data + size_t(g) * oa_grp_bytes, oa_grp_bytes);
            }

            if (cfg_.is_kv_source[l]) {
                Y.comp_kv = mat(p + "attn_compressor_kv.weight");
                Y.comp_norm = vec(p + "attn_compressor_norm.weight");
                if (cfg_.compress_ratios[l] > 1) Y.comp_gate = mat(p + "attn_compressor_gate.weight");
                Y.idx_k = mat(p + "indexer.attn_k.weight");
                Y.idx_k_norm = vec(p + "indexer.k_norm.weight");
            }
            if (cfg_.is_index_source[l]) {
                Y.idx_q = mat(p + "indexer.attn_q_b.weight");
                Y.idx_w = mat(p + "indexer.proj.weight");
            }
            if (cfg_.layer_engram_index[l] >= 0) {
                Y.engram_gate = vec(p + "engram_gate.weight");
                Y.engram_kv = mat(p + "engram_kv.weight");
            }

            Y.router = mat(p + "ffn_gate_inp.weight");
            Y.probs_bias = vec(p + "exp_probs_b.bias");
            Y.sh_gate = mat(p + "ffn_gate_shexp.weight");
            Y.sh_up = mat(p + "ffn_up_shexp.weight");
            Y.sh_down = mat(p + "ffn_down_shexp.weight");

            if (f32_experts_) {
                Y.e_gate_f32 = vec(p + "ffn_gate_exps.weight");
                Y.e_up_f32 = vec(p + "ffn_up_exps.weight");
                Y.e_down_f32 = vec(p + "ffn_down_exps.weight");
            } else if (bank_mode_) {
                std::array<ExpertFormat, 3> fmt{};
                const auto parts = repack_expert(expert_payload(int(l), 0), int(cfg_.embedding_length),
                                                 int(cfg_.expert_ff), can_tile_experts_, &fmt);
                for (int pr = 0; pr < 3; ++pr) {
                    if (!fmt[pr].bank_row_layout) {
                        throw std::runtime_error("deepseek41: " + p + kGlmExpertProjection[pr] +
                                                 " has no bank row layout");
                    }
                }
                for (const auto & part : parts) slot_bytes_[l] += part.size();
                auto_bank_bytes_ += size_t(slots_ > 0 ? slots_ : int(cfg_.expert_used_count)) * slot_bytes_[l];
            } else {
                Y.e_gate = experts(p + "ffn_gate_exps.weight");
                Y.e_up = experts(p + "ffn_up_exps.weight");
                Y.e_down = experts(p + "ffn_down_exps.weight");
            }
            if ((l & 3u) == 3u) {
                for (auto & mp : maps_) mp->release_pages();
            }
        }

        if (is_last_) {
            out_norm_ = vec("output_norm.weight");
            out_ = mat("output.weight");
        }
        nvf4_tmp_h_ = Buf();
        nvf4_tmp_f_ = Buf();
        for (auto & mp : maps_) mp->release_pages();
    }

    void init_banks() {
        if (!bank_mode_) return;
        const uint32_t nl = cfg_.block_count;
        int dev = 0, integrated = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev);

        const char * b_env = std::getenv("TQLLM_DS41_EXPERT_BUDGET_MB");
        if (b_env) {
            budget_ = size_t(std::atoll(b_env)) << 20;
        } else if (slots_ > 0) {
            budget_ = auto_bank_bytes_ + auto_bank_bytes_ / 4;
        } else {
            const size_t free_after_alloc = device_free_bytes();
            size_t reserve = integrated ? std::max(size_t(14) << 30, free_after_alloc / 6) : (size_t(2) << 30);
            if (const char * r_env = std::getenv("TQLLM_DS41_RESERVE_MB")) {
                const long long r_mb = std::atoll(r_env);
                if (r_mb >= 0) reserve = size_t(r_mb) << 20;
            }
            const size_t min_floor = auto_bank_bytes_ + auto_bank_bytes_ / 4;
            budget_ = free_after_alloc > reserve ? std::max(min_floor, free_after_alloc - reserve) : min_floor;
        }

        std::vector<int> caps(nl, 1);
        if (slots_ > 0) {
            for (uint32_t l = lr_.lo; l < lr_.hi; ++l) caps[l] = slots_;
        } else {
            const size_t n_own = size_t(lr_.hi - lr_.lo);
            std::vector<size_t> own_sb(slot_bytes_.begin() + long(lr_.lo), slot_bytes_.begin() + long(lr_.hi));
            std::vector<double> own_sp(n_own, 0.0);
            const auto plan = expert_layer_slots(budget_, own_sb, own_sp, int(cfg_.expert_used_count),
                                                 int(cfg_.expert_count));
            if (!plan.fits) {
                throw std::runtime_error("deepseek41: budget too small for top-k experts per layer");
            }
            for (uint32_t l = lr_.lo; l < lr_.hi; ++l) caps[l] = plan.slots[size_t(l - lr_.lo)];
        }
        int cap = 1;
        for (uint32_t l = lr_.lo; l < lr_.hi; ++l) cap = std::max(cap, caps[l]);

        ds41_init_host_tier(host_tier_, cfg_, meta_, map_of_, lr_, slot_bytes_, total_routed_bytes_,
                            host_avail_init_, kVerifyCap, integrated != 0, can_tile_experts_, tp_);

        bank_ = std::make_unique<MixedExpertCache>(
            int(nl), int(cfg_.expert_count), int(cfg_.embedding_length), int(cfg_.expert_ff), cap, budget_,
            [this](int l, int e) { return expert_payload(l, e); }, stream_);
        bank_->set_layer_slots(caps);
        if (host_tier_.tier) bank_->set_host_tier(host_tier_.tier.get());
        ck(cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking));
        bank_->set_miss_stream(copy_);

        std::fprintf(stderr, "deepseek41: rank %d expert banks: layers %u..%u, %d slots/layer (budget %.2f GB, split_dma=%d)\n",
                     tp_ ? tp_->rank() : 0, lr_.lo, lr_.hi - 1, cap, double(budget_) / 1e9, bank_->split() ? 1 : 0);

        if (host_tier_.tier) {
            if (const char * wt = std::getenv("TQLLM_DS41_WARM_TIER"); wt && std::atoi(wt) > 0) {
                const auto t0 = std::chrono::steady_clock::now();
                std::vector<char> owned(nl, 0);
                for (uint32_t l = lr_.lo; l < lr_.hi; ++l) owned[l] = 1;
                const int read = tqllm::warm_tier(*host_tier_.tier, owned, int(cfg_.expert_count));
                std::fprintf(stderr, "deepseek41: rank %d warmed host tier: %d experts in %.1f s\n",
                             tp_ ? tp_->rank() : 0, read,
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
        }

        if (prewarm_ > 0) {
            for (uint32_t l = lr_.lo; l < lr_.hi; ++l) {
                const int kw = std::min(prewarm_, caps[l]);
                std::vector<int> ids(static_cast<size_t>(kw), 0);
                std::iota(ids.begin(), ids.end(), 0);
                bank_->prepare(int(l), ids);
                bank_->wait_misses();
                ck(cudaStreamSynchronize(stream_));
                if ((l & 3u) == 3u) {
                    for (auto & mp : maps_) mp->release_pages();
                }
            }
            for (const auto & [tname, tmeta] : meta_.tensors) {
                if (tname.find("_exps.weight") != std::string::npos) {
                    const std::string f = tmeta.file.empty() ? meta_.path : tmeta.file;
                    map_of_.at(f)->advise_random(tname);
                }
            }
        }
        pf_hist_.assign(nl, {});
        pf_ = !dump_;
    }

    void alloc() {
        const uint32_t H = cfg_.embedding_length;
        const uint32_t hc = cfg_.hc_streams;
        const uint32_t mix_hc = (2 + hc) * hc;
        const uint32_t q_dim = cfg_.head_count * cfg_.key_length;
        const uint32_t o_mid = cfg_.o_group_count * cfg_.o_lora_rank;
        batch_cap_ = std::min<uint32_t>(context_ > 1 ? context_ - 1 : 1, kPrefillChunk);
        const uint32_t B = batch_cap_;

        if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("deepseek41: cublasCreate failed");
        cublasSetStream(cublas_, stream_);

        d_h_[0] = Buf(size_t(B) * hc * H * sizeof(float));
        d_h_[1] = Buf(size_t(B) * hc * H * sizeof(float));
        d_pre_mix_ = Buf(size_t(B) * hc * sizeof(float));
        d_hc_pre_ = Buf(size_t(B) * hc * sizeof(float));
        d_hc_post_ = Buf(size_t(B) * hc * sizeof(float));
        d_hc_comb_ = Buf(size_t(B) * hc * hc * sizeof(float));
        d_attn_pre_ = Buf(size_t(B) * hc * sizeof(float));

        d_mix_raw_ = Buf(size_t(B) * mix_hc * sizeof(float));
        d_x_norm_ = Buf(size_t(B) * H * sizeof(float));
        d_x_norm_h_ = Buf(size_t(B) * H * sizeof(__half));
        d_qr_ = Buf(size_t(B) * cfg_.q_lora_rank * sizeof(float));
        d_qr_h_ = Buf(size_t(B) * cfg_.q_lora_rank * sizeof(__half));
        d_q_ = Buf(size_t(B) * q_dim * sizeof(float));
        d_kv_cur_ = Buf(size_t(B) * cfg_.key_length * sizeof(float));
        d_latent_ = Buf(size_t(B) * cfg_.key_length * sizeof(float));
        d_ik_ = Buf(size_t(B) * cfg_.indexer_key_length * sizeof(float));
        d_comp_ckv_ = Buf(size_t(B) * cfg_.key_length * sizeof(float));
        d_comp_cgate_ = Buf(size_t(B) * cfg_.key_length * sizeof(float));

        const uint32_t iq_dim = cfg_.indexer_head_count * cfg_.indexer_key_length;
        d_iq_ = Buf(size_t(B) * iq_dim * sizeof(float));
        d_iq_h_ = Buf(size_t(B) * iq_dim * sizeof(__half));
        d_iw_ = Buf(size_t(B) * cfg_.indexer_head_count * sizeof(float));

        const uint32_t max_clen = context_ + 1;
        d_idx_scores_ = Buf(max_clen * sizeof(float));
        d_idx_scratch_ = Buf(tqllm_cuda::ds41_select_scratch_bytes(max_clen));
        d_topk_batch_ = Buf(size_t(B) * cfg_.indexer_top_k * sizeof(int32_t));

        d_o_ = Buf(size_t(B) * q_dim * sizeof(float));
        d_o_h_ = Buf(size_t(B) * q_dim * sizeof(__half));
        d_o_lora_ = Buf(size_t(B) * o_mid * sizeof(float));
        d_o_lora_h_ = Buf(size_t(B) * o_mid * sizeof(__half));
        d_sub_out_ = Buf(size_t(B) * H * sizeof(float));
        const uint32_t o_in_alloc = (cfg_.head_count / cfg_.o_group_count) * cfg_.key_length;
        d_o_grp_h_ = Buf(size_t(B) * o_in_alloc * sizeof(__half));
        d_o_lora_grp_ = Buf(size_t(B) * cfg_.o_lora_rank * sizeof(float));

        if (owns_engram_) {
            const uint32_t ple_cols = (cfg_.ple_ngram_size - 1) * cfg_.ple_heads_per_ngram;
            const uint32_t ple_len = ple_cols * cfg_.ple_dim;
            d_ekv_ = Buf(size_t(B) * (hc + 1) * H * sizeof(float));
            d_ple_ = Buf(size_t(B) * ple_len * sizeof(float));
            d_ple_h_ = Buf(size_t(B) * ple_len * sizeof(__half));
        }

        d_router_logits_ = Buf(size_t(B) * cfg_.expert_count * sizeof(float));
        d_exp_ids_ = Buf(size_t(B) * cfg_.expert_used_count * sizeof(int32_t));
        d_exp_w_ = Buf(size_t(B) * cfg_.expert_used_count * sizeof(float));
        const size_t slot_buf_ints = std::max<size_t>(size_t(B), 3u) * cfg_.expert_used_count;
        d_slots_ = Buf(slot_buf_ints * sizeof(int32_t));
        const size_t dedup_max = size_t(std::max<uint32_t>(1, kVerifyCap)) * cfg_.expert_used_count;
        dedup_gu_ = Buf(dedup_max * size_t(tqllm_cuda::kDedupStride) * sizeof(int));
        dedup_dn_ = Buf(dedup_max * size_t(tqllm_cuda::kDedupStride) * sizeof(int));
        d_dedup_slots_ = Buf(dedup_max * sizeof(int));
        slot_iota_ = Buf(size_t(cfg_.expert_count) * sizeof(int));
        {
            std::vector<int> iota_h(size_t(cfg_.expert_count));
            std::iota(iota_h.begin(), iota_h.end(), 0);
            ck(cudaMemcpyAsync(slot_iota_.p, iota_h.data(), iota_h.size() * sizeof(int), cudaMemcpyHostToDevice,
                               stream_));
        }
        moe_counts_ = Buf(size_t(cfg_.expert_count) * sizeof(int));
        moe_groups_ = Buf(size_t(cfg_.expert_count) * B * sizeof(int));
        mq_x_ = Buf(tqllm_cuda::mmq_act_bytes(int(B), int(H)));
        mq_a_ = Buf(tqllm_cuda::mmq_act_bytes(int(B * cfg_.expert_used_count), int(cfg_.expert_ff)));
        mq_tiles_ = Buf(size_t(tqllm_cuda::mmq_max_tiles(int(B), int(cfg_.expert_count))) * sizeof(int2));
        if (!f32_experts_) tqllm_cuda::mmq_warm();
        ye_g_ = Buf(size_t(B) * cfg_.expert_used_count * cfg_.expert_ff * sizeof(bf16));
        ye_u_ = Buf(size_t(B) * cfg_.expert_used_count * cfg_.expert_ff * sizeof(bf16));
        yd_ = Buf(size_t(B) * cfg_.expert_used_count * H * sizeof(bf16));
        exp_act_ = Buf(size_t(B) * cfg_.expert_used_count * cfg_.expert_ff * sizeof(__half));
        sh_g_ = Buf(size_t(B) * cfg_.shared_ff * sizeof(float));
        sh_u_ = Buf(size_t(B) * cfg_.shared_ff * sizeof(float));
        sh_act_ = Buf(size_t(B) * cfg_.shared_ff * sizeof(__half));
        sh_out_ = Buf(size_t(B) * H * sizeof(float));

        if (is_last_) {
            logits_ = Buf(size_t(std::max<uint32_t>(1, kVerifyCap)) * cfg_.vocab_size * sizeof(float));
        }
        amax_ = Buf(sizeof(uint32_t));
        d_verify_next_ = Buf(size_t(kVerifyCap) * sizeof(int32_t));
        const size_t mv_buf_elems =
            std::max(size_t(B) * max_mv_elems_, size_t(std::max<uint32_t>(1, kVerifyCap)) * max_head_elems_);
        bf_scratch_ = Buf(std::max<size_t>(1, mv_buf_elems) * sizeof(bf16));
        f32_scratch_ = Buf(std::max<size_t>(1, std::max(mv_buf_elems, size_t(B) * q_dim)) * sizeof(float));
        if (max_wdq_elems_ > 0) wdq_ = Buf(max_wdq_elems_ * sizeof(__half));
        if (max_split_elems_ > 0) mv_partial_ = Buf(size_t(B) * max_split_elems_ * sizeof(float));

        if (is_first_) {
            ck(cudaHostAlloc(&h_embed_pin_, size_t(B) * hc * H * sizeof(float), cudaHostAllocDefault));
            ck(cudaHostAlloc(&h_pm0_pin_, size_t(B) * hc * sizeof(float), cudaHostAllocDefault));
            for (uint32_t t = 0; t < B; ++t) {
                h_pm0_pin_[size_t(t) * hc] = 1.0f;
                for (uint32_t c = 1; c < hc; ++c) h_pm0_pin_[size_t(t) * hc + c] = 0.0f;
            }
        }
        ck(cudaHostAlloc(&h_routed_pin_, size_t(B) * cfg_.expert_used_count * sizeof(int32_t), cudaHostAllocDefault));
        ck(cudaHostAlloc(&h_slots_pin_, slot_buf_ints * sizeof(int32_t), cudaHostAllocDefault));
        ck(cudaHostAlloc(&h_next_pin_, size_t(kVerifyCap) * sizeof(uint32_t), cudaHostAllocDefault));
        ck(cudaEventCreateWithFlags(&ev_route_, cudaEventDisableTiming));
        if (prof_) {
            for (auto & ev : ev_p_) ck(cudaEventCreate(&ev));
        }

        // Precompute RoPE tables once on CPU and upload to GPU.
        std::vector<float> cb, sb, cy, sy;
        deepseek41_precompute_yarn_freqs(cfg_.rope_dim, context_, 0, cfg_.rope_theta, 1.0f, 1.0f, 1.0f, cb, sb);
        deepseek41_precompute_yarn_freqs(cfg_.rope_dim, context_, cfg_.rope_orig_ctx, cfg_.compress_rope_theta,
                                         cfg_.rope_yarn_factor, cfg_.rope_yarn_beta_fast, cfg_.rope_yarn_beta_slow,
                                         cy, sy);
        d_cos_base_ = Buf(cb.size() * sizeof(float));
        d_sin_base_ = Buf(sb.size() * sizeof(float));
        d_cos_yarn_ = Buf(cy.size() * sizeof(float));
        d_sin_yarn_ = Buf(sy.size() * sizeof(float));
        ck(cudaMemcpyAsync(d_cos_base_.p, cb.data(), d_cos_base_.bytes, cudaMemcpyHostToDevice, stream_));
        ck(cudaMemcpyAsync(d_sin_base_.p, sb.data(), d_sin_base_.bytes, cudaMemcpyHostToDevice, stream_));
        ck(cudaMemcpyAsync(d_cos_yarn_.p, cy.data(), d_cos_yarn_.bytes, cudaMemcpyHostToDevice, stream_));
        ck(cudaMemcpyAsync(d_sin_yarn_.p, sy.data(), d_sin_yarn_.bytes, cudaMemcpyHostToDevice, stream_));

        ds41_detail::alloc_layer_states(L_, cfg_, lr_, context_, kVerifyCap);
        ck(cudaStreamSynchronize(stream_));
    }

    void snapshot_verify_state(uint32_t pos0, uint32_t n) {
        ds41_detail::snapshot_verify_state(L_, cfg_, lr_, pos0, n, stream_);
    }

    void restore_verify_state(uint32_t pos0, uint32_t k, uint32_t n) {
        ds41_detail::restore_verify_state(L_, cfg_, lr_, d_cos_yarn_.as<float>(), d_sin_yarn_.as<float>(), pos0, k, n,
                                          stream_);
    }

    void report_prof() const {
        const double d = double(prof_toks_);
        const double tot = prof_ms_[0] + prof_ms_[1] + prof_ms_[2] + prof_ms_[3] + prof_ms_[4] + prof_ms_[5] +
                           prof_ms_[6] + prof_ms_[7];
        std::fprintf(stderr,
                     "ds41_prof (%llu tok): total %.2f ms/t | emb %.2f | attn_proj %.2f | attn_core %.2f | "
                     "router_sh %.2f | bank_sync %.2f | moe %.2f | sum_post %.2f | head %.2f\n",
                     (unsigned long long)prof_toks_, tot / d, prof_ms_[0] / d, prof_ms_[1] / d, prof_ms_[2] / d,
                     prof_ms_[3] / d, prof_ms_[4] / d, prof_ms_[5] / d, prof_ms_[6] / d, prof_ms_[7] / d);
    }

    void dump_sum(const char * tag, int layer, const float * d_ptr, size_t n) {
        if (!dump_) return;
        std::vector<float> h(n);
        ck(cudaMemcpyAsync(h.data(), d_ptr, n * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        ck(cudaStreamSynchronize(stream_));
        double sm = 0.0;
        for (float v : h) sm += double(v);
        std::fprintf(stderr, "dump %s-%d %.6f\n", tag, layer, sm);
    }

    void prof_mark(int idx) {
        if (prof_) ck(cudaEventRecord(ev_p_[size_t(idx)], stream_));
    }

    void prof_acc(int slot, int a, int b) {
        if (!prof_) return;
        ck(cudaEventSynchronize(ev_p_[size_t(b)]));
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, ev_p_[size_t(a)], ev_p_[size_t(b)]));
        prof_ms_[size_t(slot)] += double(ms);
    }

    void forward_one(uint32_t token_id, uint32_t pos, bool sample) {
        if (token_id >= cfg_.vocab_size) throw std::out_of_range("deepseek41: token_id out of range");
        if (pos >= context_) throw std::out_of_range("deepseek41: pos exceeds context");
        if (history_.size() > pos) history_.resize(pos);
        if (history_.size() == pos) history_.push_back(token_id);
        else history_[pos] = token_id;

        const uint32_t H = cfg_.embedding_length;
        const uint32_t hc = cfg_.hc_streams;
        const uint32_t rope_half = cfg_.rope_dim / 2;
        const uint32_t K = cfg_.expert_used_count;

        prof_mark(0);
        int cur_buf = 0;
        if (is_first_) {
            // Embedding lookup on host -> expand to hc copies on pinned host -> one H2D
            const auto & et = tensor("token_embd.weight");
            uint64_t blk_el = 0, blk_b = 0;
            gguf_block_layout(et.type, blk_el, blk_b);
            const size_t row_bytes = (size_t(H) / size_t(blk_el)) * size_t(blk_b);
            dequantize_host(et.type, bytes("token_embd.weight").data + size_t(token_id) * row_bytes, h_embed_pin_, H);
            for (uint32_t c = 1; c < hc; ++c) std::memcpy(h_embed_pin_ + size_t(c) * H, h_embed_pin_, size_t(H) * 4);
            ck(cudaMemcpyAsync(d_h_[cur_buf].p, h_embed_pin_, size_t(hc) * H * sizeof(float), cudaMemcpyHostToDevice,
                               stream_));
            ck(cudaMemcpyAsync(d_pre_mix_.p, h_pm0_pin_, size_t(hc) * sizeof(float), cudaMemcpyHostToDevice, stream_));
        } else {
            tp_->group_begin();
            tp_->recv(d_h_[cur_buf].p, size_t(hc) * H * sizeof(float), tp_->rank() - 1, stream_);
            tp_->recv(d_pre_mix_.p, size_t(hc) * sizeof(float), tp_->rank() - 1, stream_);
            tp_->group_end();
        }
        prof_mark(1);
        prof_acc(0, 0, 1);

        for (uint32_t l = lr_.lo; l < lr_.hi; ++l) {
            auto & Y = L_[l];
            if (pf_ && bank_mode_ && !pf_hist_[l].empty()) bank_->prefetch_released(int(l), pf_hist_[l], copy_);
            prof_mark(0);

            // 1. Optional Engram
            if (cfg_.layer_engram_index[l] >= 0) {
                const auto rows = deepseek41_engram_rows(cfg_, static_cast<uint32_t>(cfg_.layer_engram_index[l]),
                                                         history_.data(), pos);
                const auto ple = deepseek41_gather_ple(*ple_map_, rows, cfg_.ple_dim);
                ck(cudaMemcpyAsync(d_ple_.p, ple.data(), ple.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
                mv(Y.engram_kv, d_ple_.as<float>(), nullptr, d_ekv_.as<float>());
                tqllm_cuda::ds41_engram_gate_add(d_h_[cur_buf].as<float>(), d_ekv_.as<float>(), Y.engram_gate, hc, H,
                                                 cfg_.norm_eps, stream_);
                dump_sum("engram", int(l), d_h_[cur_buf].as<float>(), size_t(hc) * H);
            }

            // 2. Attention mHC pre
            mv(Y.hc_fn[0], d_h_[cur_buf].as<float>(), nullptr, d_mix_raw_.as<float>());
            tqllm_cuda::ds41_hc_mixes(d_h_[cur_buf].as<float>(), d_mix_raw_.as<float>(), Y.hc_scale[0], Y.hc_base[0],
                                      hc, H, cfg_.hc_sinkhorn_iters, cfg_.hc_eps, cfg_.norm_eps,
                                      d_attn_pre_.as<float>(), d_hc_post_.as<float>(), d_hc_comb_.as<float>(), stream_);
            tqllm_cuda::ds41_hc_pre_rmsnorm(d_h_[cur_buf].as<float>(), d_pre_mix_.as<float>(), Y.attn_norm, hc, H,
                                            cfg_.norm_eps, d_x_norm_.as<float>(), d_x_norm_h_.as<__half>(), stream_);

            const uint32_t ratio = cfg_.compress_ratios[l];
            const float * cos_t = (ratio > 0 ? d_cos_yarn_ : d_cos_base_).as<float>() + size_t(pos) * rope_half;
            const float * sin_t = (ratio > 0 ? d_sin_yarn_ : d_sin_base_).as<float>() + size_t(pos) * rope_half;

            // Q + Window KV (paired when both share d_x_norm_h_ in matching dense format)
            bool qkv_paired = false;
            if (Y.q_a.m.fmt && Y.kv.m.fmt && Y.q_a.cols == Y.kv.cols) {
                bool dt_a = false, dt_b = false;
                const int fa = Y.q_a.m.fmt->pair_matvec_id(dt_a), fb = Y.kv.m.fmt->pair_matvec_id(dt_b);
                if (fa >= 0 && fa == fb && dt_a == dt_b &&
                    tqllm_cuda::u4h_pair_matvec_f32(fa, dt_a, static_cast<const uint8_t *>(Y.q_a.m.p), Y.q_a.m.aux,
                                                     Y.q_a.rows, d_qr_.as<float>(),
                                                     static_cast<const uint8_t *>(Y.kv.m.p), Y.kv.m.aux,
                                                     Y.kv.rows, d_kv_cur_.as<float>(),
                                                     d_x_norm_h_.as<__half>(), Y.q_a.cols, 1, stream_)) {
                    qkv_paired = true;
                }
            }
            if (!qkv_paired) {
                mv(Y.q_a, d_x_norm_.as<float>(), d_x_norm_h_.as<__half>(), d_qr_.as<float>());
            }
            tqllm_cuda::common::rmsnorm(d_qr_.as<float>(), Y.q_a_norm, d_qr_.as<float>(), d_qr_h_.as<__half>(),
                                        int(cfg_.q_lora_rank), cfg_.norm_eps, stream_);
            mv(Y.q_b, d_qr_.as<float>(), d_qr_h_.as<__half>(), d_q_.as<float>());
            tqllm_cuda::ds41_rope_interleaved_last(d_q_.as<float>(), cfg_.head_count, cfg_.key_length, cfg_.rope_dim,
                                                   cos_t, sin_t, false, stream_);

            // Window KV
            if (!qkv_paired) {
                mv(Y.kv, d_x_norm_.as<float>(), d_x_norm_h_.as<__half>(), d_kv_cur_.as<float>());
            }
            tqllm_cuda::common::rmsnorm(d_kv_cur_.as<float>(), Y.kv_a_norm, d_kv_cur_.as<float>(), nullptr,
                                        int(cfg_.key_length), cfg_.norm_eps, stream_);
            tqllm_cuda::ds41_rope_interleaved_last(d_kv_cur_.as<float>(), 1, cfg_.key_length, cfg_.rope_dim, cos_t,
                                                   sin_t, false, stream_);
            const uint32_t win_slot = pos % cfg_.sliding_window;
            ck(cudaMemcpyAsync(Y.win_kv.as<float>() + size_t(win_slot) * cfg_.key_length, d_kv_cur_.p,
                               size_t(cfg_.key_length) * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            prof_mark(1);

            // Compressor + Indexer
            const float * comp_kv_ptr = nullptr;
            const int32_t * comp_idx_ptr = nullptr;
            uint32_t n_comp = 0;
            if (ratio > 0) {
                const uint32_t compress_len = (pos + 1) / ratio;
                auto & kv_src = L_[static_cast<size_t>(cfg_.layer_kv_source[l])];
                auto & idx_src = L_[static_cast<size_t>(cfg_.layer_index_source[l])];
                bool have_latent = false;

                if (cfg_.is_kv_source[l]) {
                    mv(Y.comp_kv, d_x_norm_.as<float>(), d_x_norm_h_.as<__half>(), d_kv_cur_.as<float>());
                    if (ratio == 1) {
                        tqllm_cuda::common::rmsnorm(d_kv_cur_.as<float>(), Y.comp_norm, d_latent_.as<float>(), nullptr,
                                                    int(cfg_.key_length), cfg_.norm_eps, stream_);
                        have_latent = true;
                    } else {
                        mv(Y.comp_gate, d_x_norm_.as<float>(), d_x_norm_h_.as<__half>(), f32_scratch_.as<float>());
                        tqllm_cuda::ds41_compress_store_and_pool(
                            d_kv_cur_.as<float>(), f32_scratch_.as<float>(), Y.comp_norm, Y.comp_kv_state.as<float>(),
                            Y.comp_sc_state.as<float>(), pos, ratio, cfg_.key_length, cfg_.norm_eps,
                            d_latent_.as<float>(), stream_);
                        have_latent = ((pos + 1) % ratio == 0);
                    }
                }

                const uint32_t rope_pos = pos + 1 - ratio;
                const float * c_cos = d_cos_yarn_.as<float>() + size_t(rope_pos) * rope_half;
                const float * c_sin = d_sin_yarn_.as<float>() + size_t(rope_pos) * rope_half;

                if (cfg_.is_kv_source[l] && have_latent) {
                    const uint32_t grp_idx = pos / ratio;
                    mv(Y.idx_k, d_latent_.as<float>(), nullptr, d_ik_.as<float>());
                    tqllm_cuda::common::rmsnorm(d_ik_.as<float>(), Y.idx_k_norm, d_ik_.as<float>(), nullptr,
                                                int(cfg_.indexer_key_length), cfg_.norm_eps, stream_);
                    tqllm_cuda::ds41_rope_interleaved_last(d_ik_.as<float>(), 1, cfg_.indexer_key_length, cfg_.rope_dim,
                                                           c_cos, c_sin, false, stream_);
                    ck(cudaMemcpyAsync(Y.idx_k_cache.as<float>() + size_t(grp_idx) * cfg_.indexer_key_length, d_ik_.p,
                                       size_t(cfg_.indexer_key_length) * sizeof(float), cudaMemcpyDeviceToDevice,
                                       stream_));
                }

                if (cfg_.is_index_source[l]) {
                    if (compress_len == 0) {
                        Y.n_comp_sel = 0;
                    } else {
                        mv(Y.idx_q, d_qr_.as<float>(), d_qr_h_.as<__half>(), d_iq_.as<float>());
                        tqllm_cuda::ds41_rope_interleaved_last(d_iq_.as<float>(), cfg_.indexer_head_count,
                                                               cfg_.indexer_key_length, cfg_.rope_dim, cos_t, sin_t,
                                                               false, stream_);
                        mv(Y.idx_w, d_x_norm_.as<float>(), d_x_norm_h_.as<__half>(), d_iw_.as<float>());
                        const float w_scale = 1.0f / (std::sqrt(float(cfg_.indexer_key_length)) *
                                                      std::sqrt(float(cfg_.indexer_head_count)));
                        tqllm_cuda::ds41_indexer_score(d_iq_.as<float>(), d_iw_.as<float>(),
                                                       kv_src.idx_k_cache.as<float>(), compress_len,
                                                       cfg_.indexer_head_count, cfg_.indexer_key_length, w_scale,
                                                       d_idx_scores_.as<float>(), stream_);
                        const bool is_cand = (int32_t(l) == cfg_.candidate_source_layer);
                        const bool use_cand = (cfg_.candidate_source_layer >= 0 && int32_t(l) > cfg_.candidate_source_layer);
                        uint8_t * cm = is_cand
                                           ? Y.cand_mask.as<uint8_t>()
                                           : (use_cand ? L_[static_cast<size_t>(cfg_.candidate_source_layer)]
                                                             .cand_mask.as<uint8_t>()
                                                       : nullptr);
                        tqllm_cuda::ds41_select_topk(d_idx_scores_.as<float>(), compress_len, cfg_.indexer_top_k,
                                                      is_cand, use_cand, cfg_.candidate_block_size,
                                                      cfg_.candidate_top_k_blocks, cm, d_idx_scratch_.p,
                                                      d_idx_scratch_.bytes, Y.topk_idxs.as<int32_t>(), stream_);
                        Y.n_comp_sel = std::min(cfg_.indexer_top_k, compress_len);
                    }
                }

                if (cfg_.is_kv_source[l] && have_latent) {
                    const uint32_t grp_idx = pos / ratio;
                    tqllm_cuda::ds41_rope_interleaved_last(d_latent_.as<float>(), 1, cfg_.key_length, cfg_.rope_dim,
                                                           c_cos, c_sin, false, stream_);
                    ck(cudaMemcpyAsync(Y.compress_kv.as<float>() + size_t(grp_idx) * cfg_.key_length, d_latent_.p,
                                       size_t(cfg_.key_length) * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
                }

                comp_kv_ptr = kv_src.compress_kv.as<float>();
                comp_idx_ptr = idx_src.topk_idxs.as<int32_t>();
                n_comp = idx_src.n_comp_sel;
            }

            // Sparse attention + sink -> inverse RoPE -> grouped wo_a -> wo_b
            tqllm_cuda::ds41_sparse_attn_sink(d_q_.as<float>(), Y.win_kv.as<float>(), comp_kv_ptr, comp_idx_ptr,
                                              Y.attn_sinks, pos, cfg_.sliding_window, cfg_.key_length, cfg_.head_count,
                                              n_comp, d_o_.as<float>(), stream_);
            tqllm_cuda::ds41_rope_interleaved_last(d_o_.as<float>(), cfg_.head_count, cfg_.key_length, cfg_.rope_dim,
                                                   cos_t, sin_t, true, stream_);

            const uint32_t o_in = (cfg_.head_count / cfg_.o_group_count) * cfg_.key_length;
            tqllm_cuda::common::f32_to_half(d_o_.as<float>(), d_o_h_.as<__half>(), int(cfg_.head_count * cfg_.key_length),
                                            stream_);
            if (!try_wo_a_group4(Y, 1, cfg_.head_count * cfg_.key_length, o_in,
                                 cfg_.o_group_count * cfg_.o_lora_rank)) {
                for (uint32_t g = 0; g < cfg_.o_group_count; ++g) {
                    mv(Y.wo_a[g], d_o_.as<float>() + size_t(g) * o_in, d_o_h_.as<__half>() + size_t(g) * o_in,
                       d_o_lora_.as<float>() + size_t(g) * cfg_.o_lora_rank);
                }
            }
            tqllm_cuda::common::f32_to_half(d_o_lora_.as<float>(), d_o_lora_h_.as<__half>(),
                                            int(cfg_.o_group_count * cfg_.o_lora_rank), stream_);
            mv(Y.wo_b, d_o_lora_.as<float>(), d_o_lora_h_.as<__half>(), d_sub_out_.as<float>());
            dump_sum("attn", int(l), d_sub_out_.as<float>(), H);

            tqllm_cuda::ds41_hc_post(d_sub_out_.as<float>(), d_h_[cur_buf].as<float>(), d_hc_post_.as<float>(),
                                     d_hc_comb_.as<float>(), hc, H, d_h_[1 - cur_buf].as<float>(), stream_);
            cur_buf = 1 - cur_buf;

            // 3. FFN / MoE mHC pre
            prof_mark(2);
            mv(Y.hc_fn[1], d_h_[cur_buf].as<float>(), nullptr, d_mix_raw_.as<float>());
            tqllm_cuda::ds41_hc_mixes(d_h_[cur_buf].as<float>(), d_mix_raw_.as<float>(), Y.hc_scale[1], Y.hc_base[1],
                                      hc, H, cfg_.hc_sinkhorn_iters, cfg_.hc_eps, cfg_.norm_eps,
                                      d_pre_mix_.as<float>(), d_hc_post_.as<float>(), d_hc_comb_.as<float>(), stream_);
            tqllm_cuda::ds41_hc_pre_rmsnorm(d_h_[cur_buf].as<float>(), d_attn_pre_.as<float>(), Y.ffn_norm, hc, H,
                                            cfg_.norm_eps, d_x_norm_.as<float>(), d_x_norm_h_.as<__half>(), stream_);

            mv(Y.router, d_x_norm_.as<float>(), d_x_norm_h_.as<__half>(), d_router_logits_.as<float>());
            tqllm_cuda::ds41_route_sqrtsoftplus(d_router_logits_.as<float>(), Y.probs_bias, cfg_.expert_count, K,
                                                cfg_.expert_weights_norm, cfg_.expert_weights_scale,
                                                d_exp_ids_.as<int32_t>(), d_exp_w_.as<float>(), stream_);

            const float c_exp = cfg_.swiglu_clamp_exp[l];
            if (bank_mode_) {
                ck(cudaMemcpyAsync(h_routed_pin_, d_exp_ids_.p, size_t(K) * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                   stream_));
                ck(cudaEventRecord(ev_route_, stream_));
            }
            // Run shared expert first so in bank_mode_ it overlaps ev_route_ + bank prepare/misses on stream_
            if (Y.sh_gate.m.fmt && Y.sh_up.m.fmt && Y.sh_gate.cols == Y.sh_up.cols) {
                bool dt_a = false, dt_b = false;
                const int fa = Y.sh_gate.m.fmt->pair_matvec_id(dt_a), fb = Y.sh_up.m.fmt->pair_matvec_id(dt_b);
                if (fa < 0 || fa != fb || dt_a != dt_b ||
                    !tqllm_cuda::u4h_pair_matvec_f32(fa, dt_a, static_cast<const uint8_t *>(Y.sh_gate.m.p), Y.sh_gate.m.aux,
                                                     Y.sh_gate.rows, sh_g_.as<float>(),
                                                     static_cast<const uint8_t *>(Y.sh_up.m.p), Y.sh_up.m.aux,
                                                     Y.sh_up.rows, sh_u_.as<float>(),
                                                     d_x_norm_h_.as<__half>(), Y.sh_gate.cols, 1, stream_)) {
                    mv(Y.sh_gate, d_x_norm_.as<float>(), d_x_norm_h_.as<__half>(), sh_g_.as<float>());
                    mv(Y.sh_up, d_x_norm_.as<float>(), d_x_norm_h_.as<__half>(), sh_u_.as<float>());
                }
            } else {
                mv(Y.sh_gate, d_x_norm_.as<float>(), d_x_norm_h_.as<__half>(), sh_g_.as<float>());
                mv(Y.sh_up, d_x_norm_.as<float>(), d_x_norm_h_.as<__half>(), sh_u_.as<float>());
            }
            tqllm_cuda::ds41_swiglu_clamp_f32(sh_g_.as<float>(), sh_u_.as<float>(), sh_act_.as<__half>(),
                                              sh_g_.as<float>(), cfg_.shared_ff, cfg_.swiglu_clamp_shexp[l], stream_);
            mv(Y.sh_down, sh_g_.as<float>(), sh_act_.as<__half>(), sh_out_.as<float>());
            prof_mark(3);

            if (f32_experts_) {
                prof_mark(4);
                tqllm_cuda::ds41_expert_mv_f32(Y.e_gate_f32, d_x_norm_h_.as<__half>(), ye_g_.as<bf16>(),
                                               int(cfg_.expert_ff), int(H), d_exp_ids_.as<int>(), int(K), false,
                                               stream_);
                tqllm_cuda::ds41_expert_mv_f32(Y.e_up_f32, d_x_norm_h_.as<__half>(), ye_u_.as<bf16>(),
                                               int(cfg_.expert_ff), int(H), d_exp_ids_.as<int>(), int(K), false,
                                               stream_);
                tqllm_cuda::ds41_swiglu_clamp_bf16(ye_g_.as<bf16>(), ye_u_.as<bf16>(), exp_act_.as<__half>(),
                                                   K * cfg_.expert_ff, c_exp, stream_);
                tqllm_cuda::ds41_expert_mv_f32(Y.e_down_f32, exp_act_.as<__half>(), yd_.as<bf16>(), int(H),
                                               int(cfg_.expert_ff), d_exp_ids_.as<int>(), int(K), true, stream_);
            } else if (bank_mode_) {
                ck(cudaEventSynchronize(ev_route_));
                std::vector<int> routed(h_routed_pin_, h_routed_pin_ + K);
                if (pf_) {
                    auto & ph = pf_hist_[l];
                    ph.insert(ph.end(), routed.begin(), routed.end());
                    const size_t keep_pf = size_t(2) * K;
                    if (ph.size() > keep_pf) ph.erase(ph.begin(), ph.begin() + long(ph.size() - keep_pf));
                }
                const auto slot = bank_->prepare(int(l), routed);
                const Mat g = bank_->gate(), u = bank_->up(), dn = bank_->down();
                const auto & missed = bank_->last_missed();
                const bool split_ov = bank_->split() && missed.size() == K && g.fmt && u.fmt &&
                                      g.fmt->u4h_id() >= 0 && u.fmt->u4h_id() >= 0;
                int hit_n = 0, miss_n = 0;
                for (uint32_t i = 0; i < K; ++i) {
                    h_slots_pin_[i] = slot[i];
                    const bool m = split_ov && missed[i] != 0;
                    h_slots_pin_[K + i] = m ? -1 : slot[i];
                    h_slots_pin_[2 * K + i] = m ? slot[i] : -1;
                    hit_n += !m;
                    miss_n += m;
                }
                if (split_ov && hit_n > 0 && miss_n > 0) {
                    ck(cudaMemcpyAsync(d_slots_.p, h_slots_pin_, size_t(3) * K * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream_));
                    prof_mark(4);
                    run_paired_experts(g, u, Y.paired, d_x_norm_h_.as<__half>(), ye_g_.as<bf16>(), ye_u_.as<bf16>(),
                                       int(cfg_.expert_ff), d_slots_.as<int>() + K, int(K));
                    bank_->wait_misses();
                    run_paired_experts(g, u, Y.paired, d_x_norm_h_.as<__half>(), ye_g_.as<bf16>(), ye_u_.as<bf16>(),
                                       int(cfg_.expert_ff), d_slots_.as<int>() + 2 * K, int(K));
                } else {
                    bank_->wait_misses();
                    prof_mark(4);
                    ck(cudaMemcpyAsync(d_slots_.p, h_slots_pin_, size_t(K) * sizeof(int32_t), cudaMemcpyHostToDevice,
                                       stream_));
                    run_paired_experts(g, u, Y.paired, d_x_norm_h_.as<__half>(), ye_g_.as<bf16>(), ye_u_.as<bf16>(),
                                       int(cfg_.expert_ff), d_slots_.as<int>(), int(K));
                }
                tqllm_cuda::ds41_swiglu_clamp_bf16(ye_g_.as<bf16>(), ye_u_.as<bf16>(), exp_act_.as<__half>(),
                                                   K * cfg_.expert_ff, c_exp, stream_);
                dn.fmt->expert_matvec(dn, exp_act_.as<__half>(), yd_.as<bf16>(), int(H), d_slots_.as<int>(), 1,
                                      int(K), true, stream_);
            } else {
                prof_mark(4);
                run_paired_experts(Y.e_gate, Y.e_up, Y.paired, d_x_norm_h_.as<__half>(), ye_g_.as<bf16>(),
                                   ye_u_.as<bf16>(), int(cfg_.expert_ff), d_exp_ids_.as<int>(), int(K));
                tqllm_cuda::ds41_swiglu_clamp_bf16(ye_g_.as<bf16>(), ye_u_.as<bf16>(), exp_act_.as<__half>(),
                                                   K * cfg_.expert_ff, c_exp, stream_);
                Y.e_down.fmt->expert_matvec(Y.e_down, exp_act_.as<__half>(), yd_.as<bf16>(), int(H),
                                            d_exp_ids_.as<int>(), 1, int(K), true, stream_);
            }
            prof_mark(5);

            // Sum into d_sub_out_ + hc_post
            tqllm_cuda::moe_common::moe_sum(yd_.as<bf16>(), d_exp_w_.as<float>(), sh_out_.as<float>(),
                                            d_sub_out_.as<float>(), int(K), int(H), stream_, 1);
            dump_sum("ffn", int(l), d_sub_out_.as<float>(), H);

            tqllm_cuda::ds41_hc_post(d_sub_out_.as<float>(), d_h_[cur_buf].as<float>(), d_hc_post_.as<float>(),
                                     d_hc_comb_.as<float>(), hc, H, d_h_[1 - cur_buf].as<float>(), stream_);
            cur_buf = 1 - cur_buf;
            dump_sum("hc_ffn", int(l), d_h_[cur_buf].as<float>(), size_t(hc) * H);
            prof_mark(6);
            if (prof_) {
                prof_acc(1, 0, 1);
                prof_acc(2, 1, 2);
                prof_acc(3, 2, 3);
                prof_acc(4, 3, 4);
                prof_acc(5, 4, 5);
                prof_acc(6, 5, 6);
            }
        }

        if (!is_last_) {
            tp_->group_begin();
            tp_->send(d_h_[cur_buf].p, size_t(hc) * H * sizeof(float), tp_->rank() + 1, stream_);
            tp_->send(d_pre_mix_.p, size_t(hc) * sizeof(float), tp_->rank() + 1, stream_);
            tp_->group_end();
        }

        if (!sample) return;

        prof_mark(7);
        if (is_last_) {
            // Final collapse via delayed pre_mix + output_norm + lm_head
            tqllm_cuda::ds41_hc_pre_rmsnorm(d_h_[cur_buf].as<float>(), d_pre_mix_.as<float>(), out_norm_, hc, H,
                                            cfg_.norm_eps, d_x_norm_.as<float>(), d_x_norm_h_.as<__half>(), stream_);
            dump_sum("final_norm", int(cfg_.block_count), d_x_norm_.as<float>(), H);
            mv(out_, d_x_norm_.as<float>(), d_x_norm_h_.as<__half>(), logits_.as<float>());
            tqllm_cuda::common::argmax(logits_.as<float>(), int(cfg_.vocab_size), amax_.as<int>(), stream_);
        }
        if (tp_) {
            tp_->broadcast(amax_.p, sizeof(uint32_t), tp_->world() - 1, stream_);
        }
        prof_mark(8);
        if (prof_) {
            prof_acc(7, 7, 8);
            ++prof_toks_;
            if (prof_toks_ == 1 || (prof_toks_ % 8) == 0) report_prof();
        }
    }

    void run_moe_grouped(const Mat & g, const Mat & u, const Mat & dn, int slots_cnt, const __half * xh_w, bf16 * y_g,
                         bf16 * y_u, __half * act_w, bf16 * y_d, int wv_toks, const int * d_ids_w, float clamp_exp) {
        const int K = int(cfg_.expert_used_count), fe = int(cfg_.expert_ff), H = int(cfg_.embedding_length);
        const int A = wv_toks * K;
        if (wv_toks <= int(kVerifyCap) && A <= 1024 && g.fmt == u.fmt && g.fmt->has_expert_dedup() &&
            dn.fmt->has_expert_dedup()) {
            int * gu = dedup_gu_.as<int>(), * dn_map = dedup_dn_.as<int>();
            tqllm_cuda::moe_dedup_maps(d_ids_w, slot_iota_.as<int>(), A, K, d_dedup_slots_.as<int>(), gu, dn_map, A,
                                       stream_);
            g.fmt->expert_matvec_dedup2(g, u, xh_w, y_g, y_u, fe, gu, A, stream_);
            tqllm_cuda::ds41_swiglu_clamp_bf16(y_g, y_u, act_w, uint32_t(A * fe), clamp_exp, stream_);
            dn.fmt->expert_matvec_dedup(dn, act_w, y_d, H, dn_map, A, stream_);
            return;
        }
        const int * counts = moe_counts_.as<int>(), * groups = moe_groups_.as<int>();
        tqllm_cuda::moe_group(d_ids_w, moe_counts_.as<int>(), moe_groups_.as<int>(), slots_cnt, wv_toks, K, stream_);
        std::vector<int> ch;
        auto get_ch = [&]() -> const int * {
            if (ch.empty()) {
                ch.resize(size_t(slots_cnt));
                ck(cudaMemcpyAsync(ch.data(), moe_counts_.p, ch.size() * sizeof(int), cudaMemcpyDeviceToHost, stream_));
                ck(cudaStreamSynchronize(stream_));
            }
            return ch.data();
        };
        const int tcap = tqllm_cuda::mmq_max_tiles(wv_toks, slots_cnt);
        auto run_proj = [&](const Mat & m, int rows, const __half * x, int nx, bool per_slot, bf16 * y, void * yq,
                            int & q_fid, const bf16 * sw_gate = nullptr, __half * sw_act = nullptr) {
            const int fid = m.fmt->gemm_f32_id();
            if (tqllm_cuda::mmq_supports(fid, m.cols)) {
                const int need_ds4 = (fid == 11) ? 1 : 0;
                if (q_fid != need_ds4) {
                    tqllm_cuda::mmq_quantize_act(x, nx, m.cols, yq, stream_, need_ds4 != 0);
                    q_fid = need_ds4;
                }
                const bool tiled_mmq = tqllm_cuda::is_tiled_experts() && tqllm_cuda::tiled_block_bytes(fid) != 0;
                if (!tqllm_cuda::mmq_expert_gemm(fid, static_cast<const uint8_t *>(m.p), m.aux, tiled_mmq, rows, m.cols,
                                                 counts, get_ch(), groups, wv_toks, slots_cnt, per_slot ? 1 : K, yq,
                                                 nx, y, mq_tiles_.as<int2>(), tcap, stream_, sw_gate, sw_act)) {
                    throw std::runtime_error(std::string("deepseek41: MMQ expert GEMM refused ") + m.fmt->name());
                }
                return;
            }
            if (!m.fmt->expert_gemm(m, x, y, rows, counts, groups, wv_toks, slots_cnt, K, per_slot, stream_)) {
                throw std::runtime_error(std::string("deepseek41: no grouped expert GEMM for ") + m.fmt->name());
            }
        };
        int q_gu = -1;
        run_proj(g, fe, xh_w, wv_toks, false, y_g, mq_x_.p, q_gu);
        run_proj(u, fe, xh_w, wv_toks, false, y_u, mq_x_.p, q_gu);
        tqllm_cuda::ds41_swiglu_clamp_bf16(y_g, y_u, act_w, uint32_t(A * fe), clamp_exp, stream_);
        int q_dn = -1;
        run_proj(dn, H, act_w, A, true, y_d, mq_a_.p, q_dn);
    }

    void forward_batch(const uint32_t * tokens, uint32_t n, uint32_t pos0, bool sample_all = false,
                       bool save_comp_hist = false) {
        if (n == 0) return;
        if (n == 1) {
            forward_one(tokens[0], pos0, sample_all);
            return;
        }
        if (n > batch_cap_) throw std::out_of_range("deepseek41: batch exceeds batch_cap");
        if (pos0 + n > context_) throw std::out_of_range("deepseek41: batch exceeds context");
        for (uint32_t t = 0; t < n; ++t) {
            if (tokens[t] >= cfg_.vocab_size) throw std::out_of_range("deepseek41: token_id out of range");
        }
        if (history_.size() > pos0) history_.resize(pos0);
        if (history_.size() == pos0) history_.insert(history_.end(), tokens, tokens + n);
        else {
            history_.resize(pos0 + n);
            for (uint32_t t = 0; t < n; ++t) history_[pos0 + t] = tokens[t];
        }

        const uint32_t H = cfg_.embedding_length;
        const uint32_t hc = cfg_.hc_streams;
        const uint32_t kd = cfg_.key_length;
        const uint32_t q_dim = cfg_.head_count * kd;
        const uint32_t o_mid = cfg_.o_group_count * cfg_.o_lora_rank;
        const uint32_t iq_dim = cfg_.indexer_head_count * cfg_.indexer_key_length;
        const uint32_t K = cfg_.expert_used_count;

        int cur_buf = 0;
        if (is_first_) {
            // Batched embedding lookup on pinned host -> one H2D [n, hc, H]
            const auto & et = tensor("token_embd.weight");
            uint64_t blk_el = 0, blk_b = 0;
            gguf_block_layout(et.type, blk_el, blk_b);
            const size_t row_bytes = (size_t(H) / size_t(blk_el)) * size_t(blk_b);
            const char * emb_raw = bytes("token_embd.weight").data;
            for (uint32_t t = 0; t < n; ++t) {
                float * r = h_embed_pin_ + size_t(t) * hc * H;
                dequantize_host(et.type, emb_raw + size_t(tokens[t]) * row_bytes, r, H);
                for (uint32_t c = 1; c < hc; ++c) std::memcpy(r + size_t(c) * H, r, size_t(H) * sizeof(float));
            }
            ck(cudaMemcpyAsync(d_h_[0].p, h_embed_pin_, size_t(n) * hc * H * sizeof(float), cudaMemcpyHostToDevice,
                               stream_));
            ck(cudaMemcpyAsync(d_pre_mix_.p, h_pm0_pin_, size_t(n) * hc * sizeof(float), cudaMemcpyHostToDevice,
                               stream_));
        } else {
            tp_->group_begin();
            tp_->recv(d_h_[0].p, size_t(n) * hc * H * sizeof(float), tp_->rank() - 1, stream_);
            tp_->recv(d_pre_mix_.p, size_t(n) * hc * sizeof(float), tp_->rank() - 1, stream_);
            tp_->group_end();
        }

        std::array<double, 7> bms{};
        auto bt = [&](int a, int b) {
            float dt = 0.f;
            cudaEventElapsedTime(&dt, ev_p_[size_t(a)], ev_p_[size_t(b)]);
            return double(dt);
        };

        for (uint32_t l = lr_.lo; l < lr_.hi; ++l) {
            auto & Y = L_[l];
            if (prof_) prof_mark(0);

            // 1. Optional Engram (single batched gather_rows so advise_willneed + worker threads engage)
            if (cfg_.layer_engram_index[l] >= 0) {
                const uint32_t ple_cols = (cfg_.ple_ngram_size - 1) * cfg_.ple_heads_per_ngram;
                const uint32_t elay = static_cast<uint32_t>(cfg_.layer_engram_index[l]);
                std::vector<uint64_t> all_rows;
                all_rows.reserve(size_t(n) * ple_cols);
                for (uint32_t t = 0; t < n; ++t) {
                    const auto rows = deepseek41_engram_rows(cfg_, elay, history_.data(), pos0 + t);
                    all_rows.insert(all_rows.end(), rows.begin(), rows.end());
                }
                const auto ple_all = deepseek41_gather_ple(*ple_map_, all_rows, cfg_.ple_dim);
                ck(cudaMemcpyAsync(d_ple_.p, ple_all.data(), ple_all.size() * sizeof(float), cudaMemcpyHostToDevice,
                                   stream_));
                mv_ex(Y.engram_kv, d_ple_.as<float>(), nullptr, d_ekv_.as<float>(), int(n));
                tqllm_cuda::ds41_engram_gate_add(d_h_[cur_buf].as<float>(), d_ekv_.as<float>(), Y.engram_gate, hc, H,
                                                 cfg_.norm_eps, stream_, n);
            }

            // 2. Attention mHC pre
            mv_ex(Y.hc_fn[0], d_h_[cur_buf].as<float>(), nullptr, d_mix_raw_.as<float>(), int(n));
            tqllm_cuda::ds41_hc_mixes(d_h_[cur_buf].as<float>(), d_mix_raw_.as<float>(), Y.hc_scale[0], Y.hc_base[0],
                                      hc, H, cfg_.hc_sinkhorn_iters, cfg_.hc_eps, cfg_.norm_eps,
                                      d_attn_pre_.as<float>(), d_hc_post_.as<float>(), d_hc_comb_.as<float>(), stream_,
                                      n);
            tqllm_cuda::ds41_hc_pre_rmsnorm(d_h_[cur_buf].as<float>(), d_pre_mix_.as<float>(), Y.attn_norm, hc, H,
                                            cfg_.norm_eps, d_x_norm_.as<float>(), d_x_norm_h_.as<__half>(), stream_, n);

            const uint32_t ratio = cfg_.compress_ratios[l];
            const float * cos_tbl = (ratio > 0 ? d_cos_yarn_ : d_cos_base_).as<float>();
            const float * sin_tbl = (ratio > 0 ? d_sin_yarn_ : d_sin_base_).as<float>();

            if (n <= 24 && Y.q_a.m.fmt && Y.kv.m.fmt && Y.q_a.cols == Y.kv.cols) {
                bool dt_a = false, dt_b = false;
                const int fa = Y.q_a.m.fmt->pair_matvec_id(dt_a), fb = Y.kv.m.fmt->pair_matvec_id(dt_b);
                if (fa >= 0 && fa == fb && dt_a == dt_b &&
                    tqllm_cuda::u4h_pair_matvec_f32(fa, dt_a, static_cast<const uint8_t *>(Y.q_a.m.p), Y.q_a.m.aux,
                                                     Y.q_a.rows, d_qr_.as<float>(),
                                                     static_cast<const uint8_t *>(Y.kv.m.p), Y.kv.m.aux,
                                                     Y.kv.rows, d_kv_cur_.as<float>(),
                                                     d_x_norm_h_.as<__half>(), Y.q_a.cols, int(n), stream_)) {
                    tqllm_cuda::common::rmsnorm(d_qr_.as<float>(), Y.q_a_norm, d_qr_.as<float>(), d_qr_h_.as<__half>(),
                                                int(cfg_.q_lora_rank), cfg_.norm_eps, stream_, int(n));
                    mv_ex(Y.q_b, d_qr_.as<float>(), d_qr_h_.as<__half>(), d_q_.as<float>(), int(n));
                    tqllm_cuda::ds41_rope_interleaved_last_batch(d_q_.as<float>(), n, cfg_.head_count, kd, cfg_.rope_dim,
                                                                 cos_tbl, sin_tbl, pos0, 1, false, stream_);
                    tqllm_cuda::common::rmsnorm(d_kv_cur_.as<float>(), Y.kv_a_norm, d_kv_cur_.as<float>(), nullptr, int(kd),
                                                cfg_.norm_eps, stream_, int(n));
                    tqllm_cuda::ds41_rope_interleaved_last_batch(d_kv_cur_.as<float>(), n, 1, kd, cfg_.rope_dim, cos_tbl,
                                                                 sin_tbl, pos0, 1, false, stream_);
                    goto qkv_batch_done;
                }
            }
            // Q [n, heads, kd]
            mv_ex(Y.q_a, d_x_norm_.as<float>(), d_x_norm_h_.as<__half>(), d_qr_.as<float>(), int(n));
            tqllm_cuda::common::rmsnorm(d_qr_.as<float>(), Y.q_a_norm, d_qr_.as<float>(), d_qr_h_.as<__half>(),
                                        int(cfg_.q_lora_rank), cfg_.norm_eps, stream_, int(n));
            mv_ex(Y.q_b, d_qr_.as<float>(), d_qr_h_.as<__half>(), d_q_.as<float>(), int(n));
            tqllm_cuda::ds41_rope_interleaved_last_batch(d_q_.as<float>(), n, cfg_.head_count, kd, cfg_.rope_dim,
                                                         cos_tbl, sin_tbl, pos0, 1, false, stream_);

            // Window KV kept in d_kv_cur_ [n, kd] until sparse attention finishes
            mv_ex(Y.kv, d_x_norm_.as<float>(), d_x_norm_h_.as<__half>(), d_kv_cur_.as<float>(), int(n));
            tqllm_cuda::common::rmsnorm(d_kv_cur_.as<float>(), Y.kv_a_norm, d_kv_cur_.as<float>(), nullptr, int(kd),
                                        cfg_.norm_eps, stream_, int(n));
            tqllm_cuda::ds41_rope_interleaved_last_batch(d_kv_cur_.as<float>(), n, 1, kd, cfg_.rope_dim, cos_tbl,
                                                         sin_tbl, pos0, 1, false, stream_);
        qkv_batch_done:;
            if (prof_) prof_mark(1);

            const float * comp_kv_ptr = nullptr;
            const int32_t * comp_idx_ptr = nullptr;
            uint32_t topk_cap = 0;
            if (ratio > 0) {
                auto & kv_src = L_[static_cast<size_t>(cfg_.layer_kv_source[l])];
                auto & idx_src = L_[static_cast<size_t>(cfg_.layer_index_source[l])];
                if (cfg_.is_kv_source[l]) {
                    mv_ex(Y.comp_kv, d_x_norm_.as<float>(), d_x_norm_h_.as<__half>(), d_comp_ckv_.as<float>(), int(n));
                    if (ratio > 1) {
                        mv_ex(Y.comp_gate, d_x_norm_.as<float>(), d_x_norm_h_.as<__half>(), d_comp_cgate_.as<float>(),
                              int(n));
                        if (save_comp_hist && Y.comp_ckv_hist.p) {
                            ck(cudaMemcpyAsync(Y.comp_ckv_hist.p, d_comp_ckv_.p, size_t(n) * kd * sizeof(float),
                                               cudaMemcpyDeviceToDevice, stream_));
                            ck(cudaMemcpyAsync(Y.comp_cgate_hist.p, d_comp_cgate_.p, size_t(n) * kd * sizeof(float),
                                               cudaMemcpyDeviceToDevice, stream_));
                        }
                    }
                    tqllm_cuda::ds41_compress_store_and_pool_batch(
                        d_comp_ckv_.as<float>(), d_comp_cgate_.as<float>(), Y.comp_norm, Y.comp_kv_state.as<float>(),
                        Y.comp_sc_state.as<float>(), pos0, n, ratio, kd, cfg_.norm_eps, Y.compress_kv.as<float>(),
                        d_latent_.as<float>(), stream_);
                    const uint32_t g0_emit = pos0 / ratio;
                    const uint32_t n_emit = (pos0 + n) / ratio - g0_emit;
                    if (n_emit > 0) {
                        mv_ex(Y.idx_k, d_latent_.as<float>(), nullptr, d_ik_.as<float>(), int(n_emit));
                        tqllm_cuda::common::rmsnorm(d_ik_.as<float>(), Y.idx_k_norm, d_ik_.as<float>(), nullptr,
                                                    int(cfg_.indexer_key_length), cfg_.norm_eps, stream_, int(n_emit));
                        tqllm_cuda::ds41_rope_interleaved_last_batch(
                            d_ik_.as<float>(), n_emit, 1, cfg_.indexer_key_length, cfg_.rope_dim,
                            d_cos_yarn_.as<float>(), d_sin_yarn_.as<float>(), g0_emit * ratio, ratio, false, stream_);
                        ck(cudaMemcpyAsync(Y.idx_k_cache.as<float>() + size_t(g0_emit) * cfg_.indexer_key_length,
                                           d_ik_.p, size_t(n_emit) * cfg_.indexer_key_length * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream_));
                        tqllm_cuda::ds41_rope_interleaved_last_batch(
                            Y.compress_kv.as<float>() + size_t(g0_emit) * kd, n_emit, 1, kd, cfg_.rope_dim,
                            d_cos_yarn_.as<float>(), d_sin_yarn_.as<float>(), g0_emit * ratio, ratio, false, stream_);
                    }
                }
                if (cfg_.is_index_source[l]) {
                    const uint32_t max_clen = (pos0 + n) / ratio;
                    const bool is_cand = (int32_t(l) == cfg_.candidate_source_layer);
                    const bool use_cand =
                        (cfg_.candidate_source_layer >= 0 && int32_t(l) > cfg_.candidate_source_layer);
                    const uint32_t max_blks = (max_clen + cfg_.candidate_block_size - 1) / cfg_.candidate_block_size;
                    const bool need_select =
                        (max_clen > cfg_.indexer_top_k) || (is_cand && max_blks > cfg_.candidate_top_k_blocks);
                    if (need_select) {
                        mv_ex(Y.idx_q, d_qr_.as<float>(), d_qr_h_.as<__half>(), d_iq_.as<float>(), int(n));
                        tqllm_cuda::ds41_rope_interleaved_last_batch(
                            d_iq_.as<float>(), n, cfg_.indexer_head_count, cfg_.indexer_key_length, cfg_.rope_dim,
                            d_cos_yarn_.as<float>(), d_sin_yarn_.as<float>(), pos0, 1, false, stream_);
                        mv_ex(Y.idx_w, d_x_norm_.as<float>(), d_x_norm_h_.as<__half>(), d_iw_.as<float>(), int(n));
                        const float w_scale =
                            1.0f / (std::sqrt(float(cfg_.indexer_key_length)) * std::sqrt(float(cfg_.indexer_head_count)));
                        uint8_t * cm =
                            is_cand ? Y.cand_mask.as<uint8_t>()
                                    : (use_cand ? L_[static_cast<size_t>(cfg_.candidate_source_layer)].cand_mask.as<uint8_t>()
                                                : nullptr);
                        for (uint32_t t = 0; t < n; ++t) {
                            const uint32_t clen_t = (pos0 + t + 1) / ratio;
                            if (clen_t == 0) continue;
                            const bool sel_t = (clen_t > cfg_.indexer_top_k) ||
                                               (is_cand && (clen_t + cfg_.candidate_block_size - 1) /
                                                               cfg_.candidate_block_size >
                                                               cfg_.candidate_top_k_blocks);
                            if (!sel_t) continue;
                            tqllm_cuda::ds41_indexer_score(
                                d_iq_.as<float>() + size_t(t) * iq_dim,
                                d_iw_.as<float>() + size_t(t) * cfg_.indexer_head_count,
                                kv_src.idx_k_cache.as<float>(), clen_t, cfg_.indexer_head_count,
                                cfg_.indexer_key_length, w_scale, d_idx_scores_.as<float>(), stream_);
                            tqllm_cuda::ds41_select_topk(
                                d_idx_scores_.as<float>(), clen_t, cfg_.indexer_top_k, is_cand, use_cand,
                                cfg_.candidate_block_size, cfg_.candidate_top_k_blocks, cm, d_idx_scratch_.p,
                                d_idx_scratch_.bytes, d_topk_batch_.as<int32_t>() + size_t(t) * cfg_.indexer_top_k,
                                stream_);
                        }
                    }
                    Y.n_comp_sel = std::min(cfg_.indexer_top_k, max_clen);
                }
                comp_kv_ptr = kv_src.compress_kv.as<float>();
                comp_idx_ptr = (idx_src.n_comp_sel > cfg_.indexer_top_k ||
                                ((pos0 + n) / ratio > cfg_.indexer_top_k))
                                   ? d_topk_batch_.as<int32_t>()
                                   : nullptr;
                topk_cap = cfg_.indexer_top_k;
            }

            // Sparse attention over pre-chunk win_kv + d_kv_cur_ + compress_kv, then commit win_kv tail
            tqllm_cuda::ds41_sparse_attn_sink_batch(d_q_.as<float>(), Y.win_kv.as<float>(), d_kv_cur_.as<float>(),
                                                    comp_kv_ptr, comp_idx_ptr, topk_cap, Y.attn_sinks, pos0, n,
                                                    cfg_.sliding_window, kd, cfg_.head_count, ratio, d_o_.as<float>(),
                                                    stream_);
            tqllm_cuda::ds41_commit_win_kv(d_kv_cur_.as<float>(), Y.win_kv.as<float>(), pos0, n, cfg_.sliding_window,
                                           kd, stream_);
            tqllm_cuda::ds41_rope_interleaved_last_batch(d_o_.as<float>(), n, cfg_.head_count, kd, cfg_.rope_dim,
                                                         cos_tbl, sin_tbl, pos0, 1, true, stream_);

            const uint32_t o_in = (cfg_.head_count / cfg_.o_group_count) * kd;
            tqllm_cuda::common::f32_to_half(d_o_.as<float>(), d_o_h_.as<__half>(), int(n * q_dim), stream_);
            if (!try_wo_a_group4(Y, int(n), q_dim, o_in, o_mid)) {
                for (uint32_t g = 0; g < cfg_.o_group_count; ++g) {
                    const size_t go = size_t(g) * o_in, gr = size_t(g) * cfg_.o_lora_rank;
                    if (Y.wo_a[g].m.fmt) {
                        tqllm_cuda::ds41_pack_strided_h(d_o_h_.as<__half>() + go, d_o_grp_h_.as<__half>(), n, o_in, q_dim, stream_);
                        mv_ex(Y.wo_a[g], nullptr, d_o_grp_h_.as<__half>(), d_o_lora_grp_.as<float>(), int(n));
                        tqllm_cuda::ds41_unpack_strided_f32(d_o_lora_grp_.as<float>(), d_o_lora_.as<float>() + gr, n,
                                                            cfg_.o_lora_rank, o_mid, stream_);
                    } else {
                        mv_ex(Y.wo_a[g], d_o_.as<float>() + go, d_o_h_.as<__half>() + go, d_o_lora_.as<float>() + gr,
                              int(n), int(q_dim), int(o_mid));
                    }
                }
            }
            tqllm_cuda::common::f32_to_half(d_o_lora_.as<float>(), d_o_lora_h_.as<__half>(), int(n * o_mid), stream_);
            mv_ex(Y.wo_b, d_o_lora_.as<float>(), d_o_lora_h_.as<__half>(), d_sub_out_.as<float>(), int(n));

            tqllm_cuda::ds41_hc_post(d_sub_out_.as<float>(), d_h_[cur_buf].as<float>(), d_hc_post_.as<float>(),
                                     d_hc_comb_.as<float>(), hc, H, d_h_[1 - cur_buf].as<float>(), stream_, n);
            cur_buf = 1 - cur_buf;

            // 3. FFN / MoE mHC pre
            if (prof_) prof_mark(2);
            mv_ex(Y.hc_fn[1], d_h_[cur_buf].as<float>(), nullptr, d_mix_raw_.as<float>(), int(n));
            tqllm_cuda::ds41_hc_mixes(d_h_[cur_buf].as<float>(), d_mix_raw_.as<float>(), Y.hc_scale[1], Y.hc_base[1],
                                      hc, H, cfg_.hc_sinkhorn_iters, cfg_.hc_eps, cfg_.norm_eps,
                                      d_pre_mix_.as<float>(), d_hc_post_.as<float>(), d_hc_comb_.as<float>(), stream_,
                                      n);
            tqllm_cuda::ds41_hc_pre_rmsnorm(d_h_[cur_buf].as<float>(), d_attn_pre_.as<float>(), Y.ffn_norm, hc, H,
                                            cfg_.norm_eps, d_x_norm_.as<float>(), d_x_norm_h_.as<__half>(), stream_, n);

            mv_ex(Y.router, d_x_norm_.as<float>(), d_x_norm_h_.as<__half>(), d_router_logits_.as<float>(), int(n));
            tqllm_cuda::ds41_route_sqrtsoftplus(d_router_logits_.as<float>(), Y.probs_bias, cfg_.expert_count, K,
                                                cfg_.expert_weights_norm, cfg_.expert_weights_scale,
                                                d_exp_ids_.as<int32_t>(), d_exp_w_.as<float>(), stream_, n);

            const float c_exp = cfg_.swiglu_clamp_exp[l];
            if (bank_mode_) {
                ck(cudaMemcpyAsync(h_routed_pin_, d_exp_ids_.p, size_t(n) * K * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream_));
                ck(cudaEventRecord(ev_route_, stream_));
            }
            // Queue shared expert before bank prepare/miss overlap
            if (n <= 24 && Y.sh_gate.m.fmt && Y.sh_up.m.fmt && Y.sh_gate.cols == Y.sh_up.cols) {
                bool dt_a = false, dt_b = false;
                const int fa = Y.sh_gate.m.fmt->pair_matvec_id(dt_a), fb = Y.sh_up.m.fmt->pair_matvec_id(dt_b);
                if (fa < 0 || fa != fb || dt_a != dt_b ||
                    !tqllm_cuda::u4h_pair_matvec_f32(fa, dt_a, static_cast<const uint8_t *>(Y.sh_gate.m.p), Y.sh_gate.m.aux,
                                                     Y.sh_gate.rows, sh_g_.as<float>(),
                                                     static_cast<const uint8_t *>(Y.sh_up.m.p), Y.sh_up.m.aux,
                                                     Y.sh_up.rows, sh_u_.as<float>(),
                                                     d_x_norm_h_.as<__half>(), Y.sh_gate.cols, int(n), stream_)) {
                    mv_ex(Y.sh_gate, d_x_norm_.as<float>(), d_x_norm_h_.as<__half>(), sh_g_.as<float>(), int(n));
                    mv_ex(Y.sh_up, d_x_norm_.as<float>(), d_x_norm_h_.as<__half>(), sh_u_.as<float>(), int(n));
                }
            } else {
                mv_ex(Y.sh_gate, d_x_norm_.as<float>(), d_x_norm_h_.as<__half>(), sh_g_.as<float>(), int(n));
                mv_ex(Y.sh_up, d_x_norm_.as<float>(), d_x_norm_h_.as<__half>(), sh_u_.as<float>(), int(n));
            }
            tqllm_cuda::ds41_swiglu_clamp_f32(sh_g_.as<float>(), sh_u_.as<float>(), sh_act_.as<__half>(),
                                              sh_g_.as<float>(), n * cfg_.shared_ff, cfg_.swiglu_clamp_shexp[l], stream_);
            mv_ex(Y.sh_down, sh_g_.as<float>(), sh_act_.as<__half>(), sh_out_.as<float>(), int(n));
            if (prof_) prof_mark(3);

            if (f32_experts_) {
                if (prof_) prof_mark(4);
                for (uint32_t t = 0; t < n; ++t) {
                    const __half * xh_t = d_x_norm_h_.as<__half>() + size_t(t) * H;
                    const int * ids_t = d_exp_ids_.as<int>() + size_t(t) * K;
                    bf16 * yg_t = ye_g_.as<bf16>() + size_t(t) * K * cfg_.expert_ff;
                    bf16 * yu_t = ye_u_.as<bf16>() + size_t(t) * K * cfg_.expert_ff;
                    __half * act_t = exp_act_.as<__half>() + size_t(t) * K * cfg_.expert_ff;
                    bf16 * yd_t = yd_.as<bf16>() + size_t(t) * K * H;
                    tqllm_cuda::ds41_expert_mv_f32(Y.e_gate_f32, xh_t, yg_t, int(cfg_.expert_ff), int(H), ids_t,
                                                   int(K), false, stream_);
                    tqllm_cuda::ds41_expert_mv_f32(Y.e_up_f32, xh_t, yu_t, int(cfg_.expert_ff), int(H), ids_t, int(K),
                                                   false, stream_);
                    tqllm_cuda::ds41_swiglu_clamp_bf16(yg_t, yu_t, act_t, K * cfg_.expert_ff, c_exp, stream_);
                    tqllm_cuda::ds41_expert_mv_f32(Y.e_down_f32, act_t, yd_t, int(H), int(cfg_.expert_ff), ids_t,
                                                   int(K), true, stream_);
                }
            } else if (bank_mode_) {
                ck(cudaEventSynchronize(ev_route_));
                std::vector<int> routed(h_routed_pin_, h_routed_pin_ + size_t(n) * K);
                bool first_w = true;
                for (const auto & wv : stacked_expert_waves(routed, int(K), bank_->slots(int(l)))) {
                    const auto slot = bank_->prepare(int(l), wv.ids);
                    bank_->wait_misses();
                    if (prof_ && first_w) { prof_mark(4); first_w = false; }
                    std::vector<int> where(cfg_.expert_count, -1), phys;
                    for (size_t i = 0; i < wv.ids.size(); ++i) where[size_t(wv.ids[i])] = slot[i];
                    phys.reserve(size_t(wv.tokens) * K);
                    for (int a = wv.first * int(K); a < (wv.first + wv.tokens) * int(K); ++a) {
                        phys.push_back(where[size_t(routed[size_t(a)])]);
                    }
                    ck(cudaMemcpyAsync(d_slots_.p, phys.data(), phys.size() * sizeof(int), cudaMemcpyHostToDevice,
                                       stream_));
                    const Mat g = bank_->gate(), u = bank_->up(), dn = bank_->down();
                    const size_t off = size_t(wv.first) * K;
                    const __half * xh_w = d_x_norm_h_.as<__half>() + size_t(wv.first) * H;
                    bf16 * yg_w = ye_g_.as<bf16>() + off * cfg_.expert_ff;
                    bf16 * yu_w = ye_u_.as<bf16>() + off * cfg_.expert_ff;
                    __half * act_w = exp_act_.as<__half>() + off * cfg_.expert_ff;
                    bf16 * yd_w = yd_.as<bf16>() + off * H;
                    if (wv.tokens == 1) {
                        run_paired_experts(g, u, Y.paired, xh_w, yg_w, yu_w, int(cfg_.expert_ff), d_slots_.as<int>(),
                                           int(K));
                        tqllm_cuda::ds41_swiglu_clamp_bf16(yg_w, yu_w, act_w, K * cfg_.expert_ff, c_exp, stream_);
                        dn.fmt->expert_matvec(dn, act_w, yd_w, int(H), d_slots_.as<int>(), 1, int(K), true, stream_);
                    } else {
                        run_moe_grouped(g, u, dn, bank_->slots(int(l)), xh_w, yg_w, yu_w, act_w, yd_w, wv.tokens,
                                        d_slots_.as<int>(), c_exp);
                    }
                }
            } else {
                if (prof_) prof_mark(4);
                run_moe_grouped(Y.e_gate, Y.e_up, Y.e_down, int(cfg_.expert_count), d_x_norm_h_.as<__half>(),
                                ye_g_.as<bf16>(), ye_u_.as<bf16>(), exp_act_.as<__half>(), yd_.as<bf16>(), int(n),
                                d_exp_ids_.as<int>(), c_exp);
            }
            if (prof_) prof_mark(5);

            tqllm_cuda::moe_common::moe_sum(yd_.as<bf16>(), d_exp_w_.as<float>(), sh_out_.as<float>(),
                                            d_sub_out_.as<float>(), int(K), int(H), stream_, int(n));
            tqllm_cuda::ds41_hc_post(d_sub_out_.as<float>(), d_h_[cur_buf].as<float>(), d_hc_post_.as<float>(),
                                     d_hc_comb_.as<float>(), hc, H, d_h_[1 - cur_buf].as<float>(), stream_, n);
            cur_buf = 1 - cur_buf;
            if (prof_) {
                prof_mark(6);
                ck(cudaStreamSynchronize(stream_));
                for (int k = 0; k < 6; ++k) bms[k] += bt(k, k + 1);
            }
        }
        if (!is_last_) {
            tp_->group_begin();
            tp_->send(d_h_[cur_buf].p, size_t(n) * hc * H * sizeof(float), tp_->rank() + 1, stream_);
            tp_->send(d_pre_mix_.p, size_t(n) * hc * sizeof(float), tp_->rank() + 1, stream_);
            tp_->group_end();
        }
        if (sample_all) {
            if (prof_) prof_mark(7);
            if (is_last_) {
                tqllm_cuda::ds41_hc_pre_rmsnorm(d_h_[cur_buf].as<float>(), d_pre_mix_.as<float>(), out_norm_, hc, H,
                                                cfg_.norm_eps, d_x_norm_.as<float>(), d_x_norm_h_.as<__half>(),
                                                stream_, n);
                mv_ex(out_, d_x_norm_.as<float>(), d_x_norm_h_.as<__half>(), logits_.as<float>(), int(n));
                tqllm_cuda::common::argmax_rows(logits_.as<float>(), int(cfg_.vocab_size), int(n),
                                                d_verify_next_.as<int>(), stream_);
            }
            if (tp_) {
                tp_->broadcast(d_verify_next_.p, size_t(n) * sizeof(uint32_t), tp_->world() - 1, stream_);
            }
            if (prof_) {
                prof_mark(8);
                ck(cudaStreamSynchronize(stream_));
                bms[6] = bt(7, 8);
            }
        }
        if (prof_) {
            const double tot = bms[0] + bms[1] + bms[2] + bms[3] + bms[4] + bms[5] + bms[6];
            std::fprintf(stderr,
                         "ds41_prof_batch (n=%u): total %.2f ms (%.1f tps) | attn_proj %.2f | attn_core %.2f | router_sh %.2f | bank_sync %.2f | moe %.2f | sum_post %.2f | head %.2f\n",
                         n, tot, tot > 0 ? (1000.0 * n / tot) : 0.0, bms[0], bms[1], bms[2], bms[3], bms[4], bms[5], bms[6]);
        }
    }

    void run_paired_experts(const Mat & g, const Mat & u, int & paired, const __half * xh, bf16 * yg, bf16 * yu,
                            int rows, const int * ids, int topk) {
        bool done = false;
        if (g.fmt == u.fmt && paired != 0) {
            try {
                g.fmt->expert_matvec2(g, u, xh, yg, yu, rows, ids, 1, topk, stream_);
                paired = 1;
                done = true;
            } catch (const std::runtime_error &) {
                if (paired == 1) throw;
                paired = 0;
            }
        }
        if (!done) {
            g.fmt->expert_matvec(g, xh, yg, rows, ids, 1, topk, false, stream_);
            u.fmt->expert_matvec(u, xh, yu, rows, ids, 1, topk, false, stream_);
        }
    }

    void report_bank() {
        if (!bank_) return;
        const auto s = bank_->stats();
        std::fprintf(stderr, "deepseek41: rank %d expert banks: hits %llu misses %llu evictions %llu, %.2f GB on device",
                     tp_ ? tp_->rank() : 0, (unsigned long long)s.hits, (unsigned long long)s.misses,
                     (unsigned long long)s.evictions, s.device_bytes / 1e9);
        if (host_tier_.tier) {
            const auto ts = host_tier_.tier->stats();
            const auto ix = host_tier_.tier->index_stats();
            std::fprintf(stderr, " | host tier: hits %llu loads %llu demotes %llu (%.1f ms drive, %d/%d resident)",
                         (unsigned long long)ix.hits, (unsigned long long)ts.loads, (unsigned long long)ts.demotes,
                         ts.load_ms, host_tier_.tier->resident(), host_tier_.tier->blocks());
        }
        std::fprintf(stderr, "\n");
    }

    uint32_t pick_token(const std::vector<uint32_t> & recent) {
        if (sp_.temperature <= 0.0f && !sp_.penalized()) {
            ck(cudaMemcpyAsync(h_next_pin_, amax_.p, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream_));
            ck(cudaStreamSynchronize(stream_));
            return *h_next_pin_;
        }
        uint32_t tok = 0;
        if (is_last_) {
            tok = ds41_detail::sample_logits_host(logits_.p, cfg_.vocab_size, sp_, recent, rng_, stream_);
            if (tp_) {
                *h_next_pin_ = tok;
                ck(cudaMemcpyAsync(amax_.p, h_next_pin_, sizeof(uint32_t), cudaMemcpyHostToDevice, stream_));
            }
        }
        if (tp_) {
            tp_->broadcast(amax_.p, sizeof(uint32_t), tp_->world() - 1, stream_);
            ck(cudaMemcpyAsync(h_next_pin_, amax_.p, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream_));
            ck(cudaStreamSynchronize(stream_));
            return *h_next_pin_;
        }
        return tok;
    }
};

}  // namespace

std::unique_ptr<Engine> make_deepseek41_split_engine(const std::string & path, const std::string & tokenizer,
                                                     uint32_t context, int slots, std::shared_ptr<TpComm> tp,
                                                     const std::vector<uint32_t> & split_at) {
    return std::make_unique<DeepSeek41Engine>(path, tokenizer, context, slots, std::move(tp), split_at);
}

std::unique_ptr<Engine> make_deepseek41_engine(const std::string & path, const std::string & tokenizer,
                                               uint32_t context, int slots, const EngineOptions &) {
    return std::make_unique<DeepSeek41Engine>(path, tokenizer, context, slots);
}

}  // namespace tqllm
