// GLM-5.3-Flash (GGUF arch `glm5-next` / `glm5next`) engine: decode one token per step on the GPU.
// The forward pass is the one tools/glm_ref.cpp computes in FP32 on the CPU (and that matches llama.cpp):
//   4 mHC streams; per layer hc_pre -> RMSNorm -> KDA (3 of 4 layers) or nope MLA -> hc_post, then
//   hc_pre -> RMSNorm -> dense SwiGLU (first layers) or sigmoid MoE + shared expert -> hc_post; mean -> head.
// Matrices go through the weight-format registry (Q8_0, Q6_K, Q2_K, IQ2_S, ...); tensors without a format
// (F32 / BF16 / F16) run as FP32. TQLLM_DEBUG=glm_dump prints the per-stage sums glm-ref prints (`dump name-layer sum`).
#include "debug.hpp"
#include "device_free_cuda.hpp"
#include "dequant.hpp"
#include "dev_alloc.cuh"
#include "engine.hpp"
#include "expert_bank_plan.hpp"
#include "glm5next_kernels.cuh"
#include "stacked_experts.hpp"
#include "gguf.hpp"
#include "gguf_mapped.hpp"
#include "graph_runner.hpp"
#include "kv_store.hpp"
#include "moe_kernels.cuh"
#include "quant_kernels.cuh"
#include "packed_experts.hpp"
#include "cpu_kquant.hpp"
#include "cpu_pool.hpp"
#include "dflash2_drafter.hpp"
#include "glm5next_spec.hpp"
#include "glm5next_plan.hpp"
#include "spec_depth_policy.hpp"  // measured spec / plain choice and draft depth (shared with Inkling-2)
#include "weight_format.hpp"
#include "tp_comm.hpp"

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
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <unistd.h>

namespace tqllm {
namespace {

using bf16 = __nv_bfloat16;

void ck(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("glm5next: ") + cudaGetErrorString(e));
}

struct Buf {
    void * p = nullptr;
    size_t bytes = 0;  // what the allocation holds, so a buffer can grow in place
    Buf() = default;
    explicit Buf(size_t n) : bytes(n) { if (bytes) ck(tqllm_cuda::dev_malloc(&p, bytes)); }
    ~Buf() { if (p) tqllm_cuda::dev_free(p); }
    Buf(Buf && o) noexcept : p(std::exchange(o.p, nullptr)), bytes(std::exchange(o.bytes, 0)) {}
    Buf & operator=(Buf && o) noexcept {
        if (this != &o) { if (p) tqllm_cuda::dev_free(p); p = std::exchange(o.p, nullptr); bytes = std::exchange(o.bytes, 0); }
        return *this;
    }
    Buf(const Buf &) = delete;
    Buf & operator=(const Buf &) = delete;
    template <class T> T * as() const { return static_cast<T *>(p); }
};

// A matrix: a weight-format Mat, or FP32 rows for tensors no format loads.
struct M {
    Mat m;
    const float * f32 = nullptr;
    int rows = 0, cols = 0;
    mutable int f32_out = -1;  // the format has matvec_f32 (-1: not tried yet)
    explicit operator bool() const { return rows != 0; }
};

struct Layer {
    bool recurrent = false;
    const float * attn_norm = nullptr, * ffn_norm = nullptr;
    M hc_fn[2];
    const float * hc_base[2] = {}, * hc_scale[2] = {};
    // KDA
    M wqkv, wo, fgb, f_b, g_b;  // wqkv = q | k | v rows; fgb = f_a | g_a | beta rows
    const float * conv = nullptr, * dt_bias = nullptr, * A = nullptr, * o_norm = nullptr;
    float * hist = nullptr, * state = nullptr;  // the bound slot's conv history and recurrent state (Slot)
    // speculative rollback (verify + commit): the state / history before the block, and the block's own KDA inputs, so
    // commit(k) reruns the recurrence for the first k tokens and rebuilds the conv history - bit-identical to k single
    // steps. `saved` is the number of rows kept in kqkv / kconv / kg / kbeta (the raw projections rebuild the conv history,
    // the conv output feeds the recurrence); 0 = no block recorded. A verify longer than the chunk size saves its rows
    // chunk by chunk into the same buffers, so one snapshot covers the whole block.
    Buf hist0, state0, kqkv, kconv, kg, kbeta;
    int saved = 0;
    // MLA
    M q_a, q_b, kv_a;
    const float * q_a_norm = nullptr, * kv_a_norm = nullptr;
    const __half * kb = nullptr, * vb = nullptr;
    int lat = -1;  // this layer's row set in the shared latent cache (src/kv), -1 for a KDA layer
    // DSA k-pool indexer (MLA layers): key / gate / query / head-weight projections, the key LayerNorm, the pool position
    // bias; idx_kg [ctx][2D] FP16 key | gate per position, idx_pool [ctx / r][D] FP32 pool keys
    M idx_k, idx_g, idx_q, idx_w;
    const float * idx_ln_w = nullptr, * idx_ln_b = nullptr, * idx_ape = nullptr;
    __half * idx_kg = nullptr;  // the bound slot's (Slot)
    float * idx_pool = nullptr;
    // FFN
    M gate, up, down, router, sh_gate, sh_up, sh_down;
    Mat e_gate, e_up, e_down;
    const float * probs_bias = nullptr;
    float clamp_exp = 0, clamp_sh = 0;
    int paired = -1;  // gate + up experts in one launch works for this format (-1: not tried yet)
};

class Glm5NextEngine final : public Engine {
public:
    Glm5NextEngine(const std::string & path, uint32_t context, const std::string & draft, int slots, const TpConfig & tp)
        : context_(context ? context : 4096), slot_(size_t(std::max(1, slots))) {
        if (tp.world > 1) {  // both boxes reach this before loading: NCCL comes up first, then each loads its share
            tp_ = std::make_unique<TpComm>(tp.rank, tp.world, tp.peer, tp.port);
            R_ = tp.rank; W_ = tp.world;
        }
        ck(cudaStreamCreate(&stream_));
        meta_ = gguf_open(path);
        configure();
        if (slots > 1 && bank_mode_) throw std::runtime_error("glm5next: --np > 1 needs the whole expert stack on the device (no expert banks)");
        if (tp_ && bank_mode_) throw std::runtime_error("glm5next: tensor parallel needs the whole expert stack on the device (no expert banks)");
        if (tp_ && R_ != 0 && !draft.empty()) throw std::runtime_error("glm5next: the drafter runs on rank 0 only");
        if (tp_) {  // the ranks' slots and per-slot context must agree, before either loads (a mismatch hung the first batched step)
            const std::pair<uint32_t, int32_t> mine{context_, int32_t(slot_.size())};
            std::vector<std::pair<uint32_t, int32_t>> all(static_cast<size_t>(W_));
            tp_->ctl_all_gather(&mine, all.data(), sizeof mine);
            if (const auto err = glm_tp_mismatch(all); !err.empty()) throw std::runtime_error(err);
        }
        open_maps();
        load();
        if (!draft.empty()) draft_bytes_ = size_t(std::filesystem::file_size(draft)) + (size_t(256) << 20);
        alloc();
        if (!draft.empty()) open_drafter(draft);
        dump_ = tqllm::debug_on("glm_dump");
        // the bank path decides on the host which experts a layer needs, so it cannot be one captured graph
        use_graph_ = !dump_ && !bank_mode_ && !tp_ && !tqllm::debug_on("glm_no_graph");
        {
            GraphCachePolicy gpol{};
            gpol.max_slots = slot_.size();
            gpol.warmup_hits = 1;
            gpol.retry_clear_on_oom = true;
            GraphRunnerHooks ghooks{};
            ghooks.tag = "glm5next";
            graph_runner_.configure(gpol, std::move(ghooks));
        }
    }
    ~Glm5NextEngine() override {
        try { stop_followers(); } catch (...) {}
        if (stream_) (void) cudaStreamSynchronize(stream_);
        graph_runner_.clear();
        // the bank frees its device banks through the engine's stream, so it goes before that stream is destroyed
        report_bank();
        bank_.reset();
        drafter_.reset();
        // the latent cache's memory object holds the engine's stream, so the store, pool and memory go first
        for (auto & sl : slot_) sl.lat.reset();
        lat_pool_.reset();
        kvmem_.reset();
        if (cublas_) cublasDestroy(cublas_);
        if (copy_) cudaStreamDestroy(copy_);
        if (packed_ && packed_->map) {
            if (packed_pinned_) cudaHostUnregister(const_cast<char *>(packed_->map));
            ::munmap(const_cast<char *>(packed_->map), packed_->bytes);
        }
        if (h_pos_) cudaFreeHost(h_pos_);
        if (h_embed_) cudaFreeHost(h_embed_);
        if (h_dfl_emb_) cudaFreeHost(h_dfl_emb_);
        if (stream_) cudaStreamDestroy(stream_);
    }

    uint32_t step(uint32_t token, uint32_t pos, bool sample, float * capture) override {
        if (capture) throw std::runtime_error("glm5next: hidden-state capture is not supported");
        uint32_t next = 0;
        run_mirrored(&token, 1, pos, sample ? &next : nullptr);
        return next;
    }
    // Prompt / verify: chunks of up to chunk_ tokens; every matrix is read once per chunk and every position gets its
    // argmax. Same arithmetic as one step() per token (the formats' matvec is width-independent). A block of 1 < n <=
    // kMaxSavedBlock also snapshots what commit(k) needs to roll the recurrent state back.
    // the tokens' state (KDA, latent, indexer caches) in prompt chunks; decoding continues at pos0 + tokens.size()
    bool prefill_state(const std::vector<uint32_t> & tokens, uint32_t pos0) override {
        if (tokens.empty()) return true;
        if (pos0 + uint32_t(tokens.size()) + 1 > context_) throw std::runtime_error("glm5next: prefill beyond the context");
        run_mirrored(tokens.data(), int(tokens.size()), pos0, nullptr);
        return true;
    }
    void verify(const uint32_t * tokens, int n, uint32_t pos, uint32_t * next) override {
        mirror(kOpVerify, n, int(pos), 0, tokens);
        begin_block(n, pos);
        run(tokens, n, pos, next);
        in_block_ = false;
        verified_ = n;
    }
    // keep the state after the first k tokens of the last verify: replay the KDA recurrence for those k tokens from the
    // pre-block state and rebuild the conv history from the pre-block history plus the k accepted inputs. The recurrence
    // of token t reads only the state and token t, and the conv output of token t reads only the K-1 inputs before it, so
    // both are the same numbers a single-token step would have produced: commit(k) is bit-identical to k step() calls.
    // The MLA latent rows of the rejected tokens need nothing: attention reads rows [0, position) and the next tokens
    // overwrite them.
    void commit(int k) override {
        if (k == verified_) return;
        mirror(kOpCommit, 0, k, 0);
        if (k < 1 || k > verified_) throw std::runtime_error("glm5next: commit(" + std::to_string(k) + ") outside the verified block of " +
                                                             std::to_string(verified_));
        // check every layer first: a half-rolled-back model is worse than a throw
        for (const auto & Y : L_)
            if (Y.recurrent && Y.saved < k)
                throw std::runtime_error("glm5next: commit(" + std::to_string(k) + ") after a block of " +
                                         std::to_string(verified_) + " tokens that recorded " + std::to_string(Y.saved) +
                                         " KDA rows (a block longer than " + std::to_string(kMaxSavedBlock) + " is not recorded)");
        const int d = heads_ * kda_dim_;
        for (auto & Y : L_) {
            if (!Y.recurrent) continue;
            tqllm_cuda::glm_kda_recur(Y.kconv.as<float>(), Y.kconv.as<float>() + d, Y.kconv.as<float>() + 2 * d,
                                      Y.kg.as<float>(), Y.kbeta.as<float>(), Y.state0.as<float>(), Y.state,
                                      rb_out_.as<float>(), heads_, kda_dim_, stream_, k, 3 * d);
            tqllm_cuda::glm_kda_hist_rollback(Y.hist0.as<float>(), Y.kqkv.as<float>(), Y.hist, d, conv_, k, stream_,
                                              3 * d, d);
            Y.saved = 0;
        }
        verified_ = k;
    }
    const float * logits() const override { return logits_.as<float>() + size_t(last_rows_ - 1) * vocab_; }
    void synchronize() override { ck(cudaStreamSynchronize(stream_)); }
    uint32_t layers() const override { return uint32_t(L_.size()); }
    uint32_t hidden() const override { return uint32_t(H_); }
    uint32_t vocab() const override { return uint32_t(vocab_); }
    uint32_t eos() const override { return eos_; }
    uint32_t context() const override { return context_; }

    // -md: greedy decode with the DFlash2 drafter. Each step drafts L tokens after the last one and verifies the block
    // [last, drafts] in one forward; the kept prefix is what L + 1 single steps would emit, and commit() rolls the KDA
    // state back to it. L comes from Inkling2SpecPolicy (measured acceptance and step times; L = 0 is a plain step), so
    // drafting only runs while it is faster. The drafter reads the mean of the 4 mHC streams after its target layers for
    // every committed position (prompt chunks, plain steps, the kept rows of a block).
    bool has_drafter() const override { return bool(drafter_); }
    void set_ignore_eos(bool on) override { ignore_eos_ = on; }
    void spec_begin(const std::vector<uint32_t> & prompt, uint32_t count, int d) override {
        if (prompt.empty()) throw std::runtime_error("glm5next: empty prompt");
        if (prompt.size() + 1 >= context_) throw std::runtime_error("glm5next: prompt fills the context");
        G() = Gen{};
        G().count = count;
        G().policy = Inkling2SpecPolicy(d > 0 ? std::min(d, max_drafts()) : 0);
        const auto t0 = std::chrono::steady_clock::now();
        // the plain path's arithmetic: all but the last token as prompt chunks, the last one as a single step
        if (prompt.size() > 1) run_mirrored(prompt.data(), int(prompt.size()) - 1, 0, nullptr);
        uint32_t next = 0;
        verify(&prompt.back(), 1, uint32_t(prompt.size() - 1), &next);
        G().tok = next;
        G().pos = uint32_t(prompt.size());
        G().t1 = std::chrono::steady_clock::now();
        G().prefill_us = uint64_t(std::chrono::duration<double, std::micro>(G().t1 - t0).count());
        G().done = count == 0;
    }
    bool spec_advance() override {
        if (G().done) return false;
        const auto t0 = std::chrono::steady_clock::now();
        const int room = std::min<int>(max_drafts() + 1, int(context_ - G().pos) - 1);
        int L = room > 1 ? G().policy.next(room) : 0;
        std::vector<uint32_t> blk{G().tok};
        if (L > 0) {
            const auto dr = drafter_->draft(G().tok, G().pos, L, dfl_embed(), dfl_head());
            blk.insert(blk.end(), dr.begin(), dr.end());
            L = int(dr.size());
        }
        std::vector<uint32_t> v(blk.size());
        verify(blk.data(), int(blk.size()), G().pos, v.data());
        const int k = glm_spec_kept(blk.data(), v.data(), L);
        const int rows = glm_spec_append(G().out, blk.data(), k, G().count, eog_, ignore_eos_, G().done);
        if (L > 0) {
            commit(rows);
            capture_feats(rows);
            drafter_->inject(featbf_.as<bf16>(), rows, G().pos);
        }
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (L > 0) G().policy.spec_done(k, L, secs); else G().policy.plain_done(secs);
        if (tqllm::debug_on("draft")) std::fprintf(stderr, "glm5next draft pos %u drafted %d kept %d %.1f ms\n", G().pos, L, k, secs * 1e3);
        ++G().steps; G().drafted += uint64_t(L); G().accepted += uint64_t(k);
        G().tok = v[size_t(k)];
        G().pos += uint32_t(k + 1);
        if (G().pos + 1 >= context_) G().done = true;
        return !G().done;
    }
    std::vector<uint32_t> spec_finish(uint64_t * stats) override {
        if (tqllm::debug_on("accept"))
            std::fprintf(stderr, "glm5next spec: steps %llu drafted %llu accepted %llu (%.2f tokens per step, %d spec steps)\n",
                         (unsigned long long)G().steps, (unsigned long long)G().drafted, (unsigned long long)G().accepted,
                         G().steps ? double(G().out.size()) / double(G().steps) : 0.0, G().policy.spec_steps());
        if (stats) {
            stats[0] = G().steps; stats[1] = G().drafted; stats[2] = G().accepted;
            stats[3] = uint64_t(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - G().t1).count());
            stats[4] = G().prefill_us;
        }
        auto out = std::move(G().out);
        G() = Gen{};
        return out;
    }
    const std::vector<uint32_t> & spec_tokens(int s) const override { return slot_.at(size_t(s)).gen.out; }
    int slots() const override { return int(slot_.size()); }
    void select_slot(int s) override {
        if (s < 0 || s >= int(slot_.size())) throw std::runtime_error("glm5next: no slot " + std::to_string(s));
        bind(s);
    }
    void spec_abort(int s) override { slot_.at(size_t(s)).gen = Gen{}; }
    // --np N: one plain greedy step for every listed slot in one forward (one token each). Weights and routed experts are
    // read once for all rows; the conv / recurrent state, the latent cache and the indexer run per row on its own slot.
    // Every row is the arithmetic of that slot's single step, so N slots reply what N --np 1 requests would.
    void spec_step(const int * ids, int n, bool * done) override {
        if (n < 1 || n > chunk_) throw std::runtime_error("glm5next: a batched step of " + std::to_string(n) + " slots (at most " +
                                                          std::to_string(chunk_) + ")");
        // with the drafter: each slot drafts within an even share of the chunk_ verify rows (glm_spec_share), and its
        // block is verified beside the others' in the same forward; the kept prefix, the rollback (commit_slot) and the
        // drafter's features follow per slot exactly as in spec_advance
        const int share = drafter_ ? glm_spec_share(chunk_, n) : 0;
        std::vector<uint32_t> rt, rp;
        std::vector<int> rs, off(static_cast<size_t>(n)), L(static_cast<size_t>(n), 0);
        for (int i = 0; i < n; ++i) {
            auto & g = slot_.at(size_t(ids[i])).gen;
            if (g.done) throw std::runtime_error("glm5next: a batched step on a finished slot");
            off[size_t(i)] = int(rt.size());
            rt.push_back(g.tok); rp.push_back(g.pos); rs.push_back(ids[i]);
            const int room = std::min<int>(share + 1, int(context_ - g.pos) - 1);
            int Li = share > 0 && room > 1 ? std::min(g.policy.next(room), share) : 0;
            if (Li > 0) {
                drafter_->select_sequence(ids[i]);
                const auto dr = drafter_->draft(g.tok, g.pos, Li, dfl_embed(), dfl_head());
                Li = int(dr.size());
                for (int j = 0; j < Li; ++j) { rt.push_back(dr[size_t(j)]); rp.push_back(g.pos + uint32_t(j) + 1); rs.push_back(ids[i]); }
            }
            L[size_t(i)] = Li;
        }
        const int total = int(rt.size());
        std::vector<uint32_t> next(static_cast<size_t>(total));
        forward_rows(rt.data(), rs.data(), rp.data(), total, next.data(), share == 0);
        if (share > 0) capture_feats(total);
        for (int i = 0; i < n; ++i) {
            auto & g = slot_[size_t(ids[i])].gen;
            const int o = off[size_t(i)], Li = L[size_t(i)];
            const int k = glm_spec_kept(rt.data() + o, next.data() + o, Li);
            const int rows = glm_spec_append(g.out, rt.data() + o, k, g.count, eog_, ignore_eos_, g.done);
            if (share > 0) {
                if (Li > 0) commit_slot(ids[i], rows, Li + 1);
                drafter_->select_sequence(ids[i]);
                drafter_->inject(featbf_.as<bf16>() + size_t(o) * drafter_->features(), rows, g.pos);
                if (Li > 0) g.policy.spec_done(k, Li, -1.0);  // the step's time is the batch's: acceptance only
            }
            ++g.steps; g.drafted += uint64_t(Li); g.accepted += uint64_t(k);
            g.tok = next[size_t(o + k)];
            g.pos += uint32_t(k + 1);
            if (g.pos + 1 >= context_) g.done = true;
            done[i] = g.done;
        }
        if (drafter_) drafter_->select_sequence(cur_);
    }
    bool graph_stats(GraphStats & out) const override {
        out = graph_runner_.stats();
        return true;
    }

private:
    struct Gen {
        std::vector<uint32_t> out;
        uint32_t count = 0, tok = 0, pos = 0;
        bool done = true;
        uint64_t steps = 0, drafted = 0, accepted = 0, prefill_us = 0;
        std::chrono::steady_clock::time_point t1;
        Inkling2SpecPolicy policy;
    };
    // per serving slot (--np): the recurrent / conv state, the latent rows, the indexer cache, the request
    struct Slot {
        std::vector<Buf> hist, state, idx_kg, idx_pool;  // per layer (empty where the layer has none)
        std::unique_ptr<KvStore> lat;
        Gen gen;
        // a drafted block of this slot inside a batched step (spec_step): the pre-block conv history / state and the
        // block's KDA inputs per recurrent layer, so commit_slot() rolls back as commit() does for the bound slot
        std::vector<Buf> rb_hist0, rb_state0, rb_qkv, rb_conv, rb_g, rb_beta;
    };
    std::vector<Slot> slot_;
    int cur_ = 0;
    Gen & G() { return slot_[size_t(cur_)].gen; }
    const Gen & G() const { return slot_[size_t(cur_)].gen; }
    // the layers' state pointers (and the drafter's ring) follow slot s
    void bind(int s) {
        mirror(kOpBind, 0, s, 0);
        auto & sl = slot_[size_t(s)];
        for (size_t l = 0; l < L_.size(); ++l) {
            auto & Y = L_[l];
            Y.hist = sl.hist[l].as<float>(); Y.state = sl.state[l].as<float>();
            Y.idx_kg = sl.idx_kg[l].as<__half>(); Y.idx_pool = sl.idx_pool[l].as<float>();
        }
        cur_ = s;
        if (drafter_) drafter_->select_sequence(s);
    }
    bool ignore_eos_ = false;
    std::vector<uint32_t> eog_;
    // DFlash2 (-md): the drafter, its target layers' slots in the feature rows, and the feature rows of the last forward:
    // feat_ FP32 [rows][layers * H] written per target layer, featbf_ the BF16 copy the drafter reads
    std::unique_ptr<Dflash2Drafter> drafter_;
    std::vector<int> feat_slot_;  // per layer: its column block in the feature rows, -1 if not a target layer
    int feat_rows_ = 0;           // rows the last forward wrote (a prompt chunk, a block)
    Buf feat_, featbf_, dfl_x32_, dfl_emb_;
    float * h_dfl_emb_ = nullptr;
    int max_drafts() const { return drafter_ ? std::min(drafter_->block(), chunk_) - 1 : 0; }

    void open_drafter(const std::string & path) {
        drafter_ = std::make_unique<Dflash2Drafter>(path, H_, vocab_, rms_eps_, stream_);
        drafter_->set_sequences(int(slot_.size()));
        drafter_->select_sequence(cur_);
        feat_slot_.assign(L_.size(), -1);
        const auto & tl = drafter_->target_layers();
        for (size_t k = 0; k < tl.size(); ++k) {
            if (tl[k] < 0 || tl[k] >= int(L_.size())) throw std::runtime_error("glm5next: drafter target layer outside the model");
            feat_slot_[size_t(tl[k])] = int(k);
        }
        const size_t F = size_t(drafter_->features()), N = size_t(pchunk_), B = size_t(drafter_->block());
        feat_ = Buf(N * F * sizeof(float)); featbf_ = Buf(N * F * sizeof(bf16));
        dfl_x32_ = Buf(B * H_ * sizeof(float)); dfl_emb_ = Buf(B * H_ * sizeof(float));
        ck(cudaHostAlloc(&h_dfl_emb_, B * H_ * sizeof(float), cudaHostAllocDefault));
        std::fprintf(stderr, "glm5next: DFlash2 drafter %s (%.2f GB, block %d, %zu target layers)\n", path.c_str(),
                     drafter_->device_bytes() / 1e9, drafter_->block(), tl.size());
    }
    // the feature rows of the last forward as BF16 (rows <= feat_rows_)
    void capture_feats(int rows) {
        if (rows > feat_rows_) throw std::runtime_error("glm5next: drafter features for more rows than the forward wrote");
        tqllm_cuda::f32_to_bf16(feat_.as<float>(), featbf_.as<bf16>(), int64_t(rows) * drafter_->features(), stream_);
    }
    Dflash2Drafter::EmbedFn dfl_embed() {
        return [this](const std::vector<uint32_t> & toks, bf16 * out, cudaStream_t s) {
            const auto & et = tensor("token_embd.weight");
            uint64_t el = 0, by = 0;
            gguf_block_layout(et.type, el, by);
            ck(cudaStreamSynchronize(s));  // h_dfl_emb_ is reused
            for (size_t t = 0; t < toks.size(); ++t)
                dequantize_host(et.type, bytes("token_embd.weight").data + size_t(toks[t]) * (uint64_t(H_) / el * by),
                                h_dfl_emb_ + t * H_, H_);
            ck(cudaMemcpyAsync(dfl_emb_.p, h_dfl_emb_, toks.size() * H_ * sizeof(float), cudaMemcpyHostToDevice, s));
            tqllm_cuda::f32_to_bf16(dfl_emb_.as<float>(), out, int64_t(toks.size()) * H_, s);
        };
    }
    // the target's LM head on the drafter's normed rows, at most chunk_ rows per matvec (the head has no prompt GEMM)
    Dflash2Drafter::HeadFn dfl_head() {
        return [this](const bf16 * x, int n, float * logits, cudaStream_t s) {
            tqllm_cuda::common::bf16_to_f32(x, dfl_x32_.as<float>(), n * H_, s);
            for (int r = 0; r < n; r += chunk_)
                mv(out_, dfl_x32_.as<float>() + size_t(r) * H_, logits + size_t(r) * vocab_, std::min(chunk_, n - r));
        };
    }

    // tensor parallel over W_ boxes (rank R_): this rank's heads and ff share; the attention and FFN outputs are summed
    // over the ranks (NCCL). Rank 0 serves; every call that changes the model's state goes to the other ranks first over
    // the host control channel (op, n, a, b, payload), and they make the same call (follow()).
    std::unique_ptr<TpComm> tp_;
    int R_ = 0, W_ = 1;
    bool mirroring_ = false;  // inside a mirrored call: the calls it makes are not sent again
    enum Op : int32_t { kOpStop = -1, kOpRun = 1, kOpVerify = 2, kOpCommit = 3, kOpBind = 4, kOpRows = 5, kOpCommitSlot = 6 };
    void reduce(float * x, size_t n) { if (tp_) tp_->all_reduce_sum(x, n, stream_); }
    void mirror(Op op, int n, int a, int b, const uint32_t * toks = nullptr, const uint32_t * extra = nullptr, int nextra = 0) {
        if (!tp_ || R_ != 0 || mirroring_) return;
        const int32_t h[5] = {int32_t(op), n, a, b, nextra};
        tp_->ctl_send(h, sizeof h);
        if (n > 0 && toks) tp_->ctl_send(toks, size_t(n) * 4);
        if (nextra > 0) tp_->ctl_send(extra, size_t(nextra) * 4);
    }
    struct Mirroring {  // the nested calls of a mirrored one stay local
        bool & f; bool was;
        explicit Mirroring(bool & x) : f(x), was(x) { f = true; }
        ~Mirroring() { f = was; }
    };
    void run_mirrored(const uint32_t * tokens, int n, uint32_t pos, uint32_t * next) {
        mirror(kOpRun, n, int(pos), 0, tokens);
        Mirroring m(mirroring_);
        run(tokens, n, pos, next);
    }
public:
    void follow() override {
        if (!tp_ || R_ == 0) throw std::runtime_error("glm5next: follow() is for tensor-parallel ranks > 0");
        std::vector<uint32_t> toks, extra;
        for (;;) {
            int32_t h[5] = {};
            tp_->ctl_recv(h, sizeof h);
            const int n = h[1];
            toks.resize(size_t(std::max(0, n))); extra.resize(size_t(std::max(0, h[4])));
            if (h[0] == kOpRun || h[0] == kOpVerify || h[0] == kOpRows) if (n > 0) tp_->ctl_recv(toks.data(), size_t(n) * 4);
            if (h[4] > 0) tp_->ctl_recv(extra.data(), extra.size() * 4);
            switch (h[0]) {
            case kOpStop: return;
            case kOpRun: run(toks.data(), n, uint32_t(h[2]), nullptr); break;
            case kOpVerify: verify(toks.data(), n, uint32_t(h[2]), nullptr); break;
            case kOpCommit: commit(h[2]); break;
            case kOpBind: bind(h[2]); break;
            case kOpCommitSlot: commit_slot(h[2], h[3], n); break;
            case kOpRows: {
                std::vector<int> ids(extra.begin() + n, extra.begin() + 2 * n);
                std::vector<uint32_t> next(static_cast<size_t>(n));
                forward_rows(toks.data(), ids.data(), extra.data(), n, next.data());
                break;
            }
            default: throw std::runtime_error("glm5next: unknown op from rank 0");
            }
        }
    }
    void stop_followers() override {
        if (!tp_ || R_ != 0 || stopped_) return;
        stopped_ = true;
        mirror(kOpStop, 0, 0, 0);
    }
private:
    bool stopped_ = false;
    size_t draft_bytes_ = 0;  // the drafter's device bytes, about (the prompt chunk is chosen before it loads)
    int mvcols_ = 1;          // the widest matvec a loaded format runs (BF16 scratch rows of a non-GEMM matvec)
    // device bytes per prompt-chunk row of the buffers alloc() sizes by the chunk (the same expressions)
    size_t chunk_row_bytes() const {
        const size_t d = size_t(heads_) * kda_dim_, H = size_t(H_), tk = size_t(topk_), ef = size_t(expert_ff_);
        const size_t wide = std::max({d, size_t(ff_), size_t(sh_ff_)});
        size_t f = 12 * H + 2 * H + 64 + 4 + 16 + 3 * d + 3 * d + d + 1024 + size_t(heads_) + 2 * wide + d + size_t(q_lora_) +
                   size_t(heads_) * dk_ + 2 * size_t(heads_) * kv_lora_ + size_t(heads_) * dv_ + size_t(experts_) + tk + H + max_split_ +
                   size_t(kv_lora_) + 4 * H /* pinned embeddings */ + size_t(experts_) /* expert groups */;
        size_t h = 4 * H + std::max({4 * H, d, size_t(ff_), size_t(q_lora_), size_t(heads_) * dv_, tk * ef}) + 2 * tk * ef +
                   tk * std::max({ef, size_t(ff_), size_t(sh_ff_)}) + tk * H;
        size_t b = 4 * f + 2 * h + 8 * tk + 2 * (H + tk * ef) /* MMQ q8_1 activations */;
        if (dsa_) b += 4 * (2 * size_t(idx_dim_) + size_t(idx_heads_) * idx_dim_ + idx_heads_ + size_t(index_topk_ + kpool_) + 1);
        if (draft_bytes_) b += 6 * 5 * H;  // the drafter's feature rows (FP32 + BF16, up to 5 target layers)
        return b;
    }

    GgufFile meta_;
    std::string a_;
    cudaStream_t stream_ = nullptr;
    uint32_t context_ = 0, eos_ = 0;
    int H_ = 0, heads_ = 0, dense_lead_ = 0, experts_ = 0, topk_ = 0, q_lora_ = 0, kv_lora_ = 0, dk_ = 0, dv_ = 0;
    int kda_dim_ = 0, conv_ = 0, iters_ = 0, vocab_ = 0, expert_ff_ = 0, ff_ = 0, sh_ff_ = 0, index_topk_ = 0;
    float rms_eps_ = 0, hc_eps_ = 0, gate_lb_ = 0, w_scale_ = 0;
    // DSA: indexer heads / key size / pool size, LayerNorm eps; dsa_ = the file has indexer weights (past index_topk_
    // positions the MLA layers attend to the indexer's cells, below it to every position: the same set)
    int idx_heads_ = 0, idx_dim_ = 0, kpool_ = 0;
    float ln_eps_ = 1e-5f;
    bool dsa_ = false;
    Buf dsa_k_, dsa_g_, dsa_q_, dsa_w_, dsa_cells_, dsa_count_, dsa_scr_;
    size_t dsa_scr_bytes_ = 0;
    static constexpr int kDsaGroup = 64;  // queries per selection pass (bounds the [queries][pools] score scratch)
    // indexer key | gate rows kept: a call's tokens plus one pool (keys are read only to build their pool)
    int dsa_ring() const { return std::max(chunk_, pchunk_) + 2 * kpool_; }
    bool w_norm_ = false, dump_ = false;
    int verified_ = 0, chunk_ = 8, last_rows_ = 1;
    // prompt chunks: up to pchunk_ tokens per forward. Matrices past their matvec width run as FP16 dequant + cuBLAS
    // GEMM, the routed experts as grouped int8 GEMMs (MMQ), the head on the chunk's last row only; pchunk_ == chunk_
    // when the experts have no grouped GEMM (bank mode, a format without MMQ)
    int pchunk_ = 512;
    size_t pchunk_fp16_ = 0;
    Buf wdq_, moe_counts_, moe_groups_, mq_x_, mq_a_, mq_tiles_;
    cublasHandle_t cublas_ = nullptr;
    // the verify block being recorded: rows saved so far across its chunks (a single step records nothing)
    bool in_block_ = false;
    int rec_off_ = 0;
    Buf rb_out_;  // commit()'s replay output scratch: a recorded block can be wider than chunk_
    static constexpr int kMaxSavedBlock = 32;  // a longer verify block (a prompt) is not recorded: see begin_block()
    // decode graph: one captured single-token forward per slot, replayed with the position read on the device
    Buf d_pos_, lat_stage_;
    int * h_pos_ = nullptr;
    float * h_embed_ = nullptr;
    bool use_graph_ = true;
    FullStepGraphRunner<int> graph_runner_;
    Buf d_rows_pos_;  // --np batched step: each row's position
    std::vector<std::unique_ptr<MappedGguf>> maps_;
    std::map<std::string, const MappedGguf *> map_of_;
    std::vector<Buf> owned_;
    std::vector<Layer> L_;
    // the nope-MLA latent cache goes through src/kv (rule 4): one row per position (kv_lora FP16) that is both the key and
    // the value, so the pool geometry has value_row 0. One flat page of the context per sequence today; the tiered /
    // paged policies of the same store are what put the oldest rows in host RAM on the 3090.
    std::unique_ptr<KvMemory> kvmem_;
    std::unique_ptr<KvPool> lat_pool_;
    M out_;
    const float * out_norm_ = nullptr;
    // activations / scratch
    Buf S_, S2_, x_, xn_, xh_, mix_, post_, comb_, fo_, bfa_, scratch_h_, proj_, cv_, g1_, fa_, beta_, o_, og_, g2_,
        qr_, q_, qabs_, kvh_, att_, logits_, d_arg_, d_ids_, d_w_, ye_g_, ye_u_, act_, yd_, sh_, embed_;
    int max_rows_ = 0, fdim_ = 0, gdim_ = 0;
    size_t max_split_ = 0;
    Buf partial_;
    // routed experts: the whole expert stack of every MoE layer on the device (default), or a bank of experts per layer in
    // the shared MixedExpertCache (TQLLM_GLM_EXPERT_SLOTS slots for every layer, or TQLLM_GLM_EXPERT_BUDGET_MB alone: the
    // shared plan of src/experts/expert_bank_plan.hpp gives the hot layers more slots than the cold ones). This is the
    // 3090 plan, where the experts live in host RAM. The bank path reads the routed ids on the host (prepare() decides
    // what to load), so it does not capture a graph.
    int slots_ = 0;
    bool bank_mode_ = false;
    // decode on the bank path: experts the bank lacks run on the CPU straight from the mapped GGUF (src/experts/cpu_kquant)
    // while the GPU runs the ones it holds; no re-pack, no copy per miss. On when every expert matrix is a K-quant.
    std::unique_ptr<CpuPool> cpu_pool_;
    uint64_t cpu_hits_ = 0, cpu_misses_ = 0, cpu_calls_ = 0;
    double t_state_ = 0, t_d2h_ = 0, t_cpu_ = 0, t_join_ = 0;  // seconds in moe_cpu_split (TQLLM_DEBUG=glm_cpu)
    std::vector<float> h_xn_, h_gu_, h_y_;
    struct PinnedFree { void operator()(void * p) const { if (p) cudaFreeHost(p); } };
    std::unique_ptr<void, PinnedFree> h_out_;  // the CPU rows on their way to yd_ (pinned)
    size_t h_out_cap_ = 0;
    size_t budget_ = 0;         // device bytes the banks plus loader staging may hold
    size_t bank_bytes_ = 0;     // what a full set of banks costs: the default budget
    std::vector<size_t> slot_bytes_;  // per layer: one slot's bytes in the bank row layout (0: no bank there)
    std::vector<double> spread_;      // per layer: experts its routing reached (0: not measured yet)
    std::unique_ptr<MixedExpertCache> bank_;
    std::unique_ptr<PackedExperts> packed_;
    bool packed_pinned_ = false;  // the packed file's mapping is cudaHostRegister-ed, so the cache may DMA / kernel-read it
    cudaStream_t copy_ = nullptr;  // prefetch stream: the next token's experts land while this layer runs its attention
    bool pf_ = false;
    std::vector<std::vector<int>> pf_hist_;  // per MoE layer: the experts its last tokens routed (the prefetch hint)
    static constexpr int kPfHistory = 3;  // tokens of routing to re-prefetch after a bank eviction
    std::vector<std::vector<uint8_t>> seen_;  // per MoE layer: the experts its routing reached this prompt
    Buf d_slots_;
    Buf slot_iota_, dedup_gu_, dedup_dn_;  // verify blocks: slot of expert e = e (the whole stack), the dedup maps
    static constexpr int kSmallRows = 512;
    static int splits(int cols) { return std::max(1, std::min(64, cols / 512)); }

    double num(const std::string & k) const { return meta_.real(a_ + k); }
    int whole(const char * k, int least = 0) const { return meta_.whole(a_ + k, least); }
    std::vector<double> arr(const std::string & k, size_t n) const {
        const auto it = meta_.kv.find(a_ + k);
        if (it == meta_.kv.end() || it->second.arr.size() < n) throw std::runtime_error("glm5next: missing or short " + a_ + k);
        return it->second.arr;
    }

    void configure() {
        const std::string arch = meta_.str("general.architecture");
        if (arch != "glm5-next" && arch != "glm5next") throw std::runtime_error("glm5next: wrong architecture " + arch);
        a_ = arch + ".";
        const int nl = whole("block_count", 1) - meta_.whole_or(a_ + "nextn_predict_layers", 0);
        if (nl < 1) throw std::runtime_error("glm5next: nextn_predict_layers leaves no trunk layer");
        H_ = whole("embedding_length", 1); heads_ = whole("attention.head_count", 1);
        dense_lead_ = whole("leading_dense_block_count"); experts_ = whole("expert_count", 1);
        topk_ = whole("expert_used_count", 1); q_lora_ = whole("attention.q_lora_rank", 1);
        kv_lora_ = whole("attention.kv_lora_rank", 1); dk_ = whole("attention.key_length_mla", 1);
        dv_ = whole("attention.value_length_mla", 1); kda_dim_ = whole("kda.head_dim", 1);
        conv_ = whole("ssm.conv_kernel", 1); iters_ = whole("hyper_connection.sinkhorn_iterations");
        vocab_ = whole("vocab_size", 1); expert_ff_ = whole("expert_feed_forward_length", 1);
        ff_ = whole("feed_forward_length"); index_topk_ = whole("attention.indexer.top_k", 1);
        sh_ff_ = meta_.whole_or(a_ + "expert_shared_feed_forward_length", expert_ff_);
        rms_eps_ = float(num("attention.layer_norm_rms_epsilon")); hc_eps_ = float(num("hyper_connection.epsilon"));
        ln_eps_ = float(meta_.num(a_ + "attention.layer_norm_epsilon", 1e-5));
        idx_heads_ = meta_.whole_or(a_ + "attention.indexer.head_count", 0); idx_dim_ = meta_.whole_or(a_ + "attention.indexer.key_length", 0);
        kpool_ = meta_.whole_or(a_ + (meta_.has(a_ + "attention.indexer.kpool") ? "attention.indexer.kpool" : "attention.indexer.block_size"), 1);
        if (nl > kMostLayers || experts_ > kMostExperts) throw std::runtime_error("glm5next: block_count or expert_count is out of range");
        if (dense_lead_ >= nl || topk_ > experts_) throw std::runtime_error("glm5next: leading_dense_block_count or expert_used_count is out of range");
        check_int_product("glm5next: attention.head_count x kda.head_dim", {heads_, kda_dim_, conv_, 3});
        check_int_product("glm5next: attention.head_count x a latent attention size", {heads_, std::max({dk_, dv_, kv_lora_})});
        check_int_product("glm5next: expert_used_count x a feed-forward or hidden size", {topk_, std::max({expert_ff_, sh_ff_, ff_, H_})});
        check_int_product("glm5next: embedding_length x 4", {H_, 4});
        gate_lb_ = float(num("kda.gate_lower_bound")); w_scale_ = float(meta_.num(a_ + "expert_weights_scale", 0));
        w_norm_ = meta_.num(a_ + "expert_weights_norm", 0) != 0;
        eos_ = meta_.token_id("tokenizer.ggml.eos_token_id", 0);
        eog_ = {eos_};
        for (const char * k : {"tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"})
            if (meta_.kv.count(k)) eog_.push_back(meta_.token_id(k, 0));
        if (whole("hyper_connection.count") != 4) throw std::runtime_error("glm5next: mHC with hc != 4");
        if (meta_.num(a_ + "expert_gating_func", 2) != 2) throw std::runtime_error("glm5next: only sigmoid MoE gating");
        if (meta_.num(a_ + "rope.dimension_count", 0) != 0) throw std::runtime_error("glm5next: only the nope-only MLA");
        if (meta_.tensors.count("blk.0.attn_q.weight") && heads_ * kda_dim_ != int(meta_.tensors.at("blk.0.attn_q.weight").ne[1]))
            throw std::runtime_error("glm5next: KDA heads x head_dim differs from attn_q");
        if (heads_ % W_) throw std::runtime_error("glm5next: " + std::to_string(heads_) + " heads do not split over " + std::to_string(W_) + " ranks");
        heads_ /= W_;  // from here on: this rank's KDA / MLA heads
        for (const auto & [n, t] : meta_.tensors) dsa_ = dsa_ || (idx_dim_ > 0 && n.find(".indexer.attn_k.weight") != std::string::npos);
        if (dsa_) {  // the buffers of the indexer are made at every context, the selection runs past index_topk_ positions only
            if (kpool_ < 1 || kpool_ > 1 << 24 || index_topk_ > std::numeric_limits<int>::max() - kpool_)
                throw std::runtime_error("glm5next: attention.indexer.kpool (block_size) or attention.indexer.top_k is out of range");
            check_int_product("glm5next: attention.indexer.head_count x attention.indexer.key_length", {idx_heads_, idx_dim_});
        }
        if (context_ > uint32_t(index_topk_)) {
            if (!dsa_) throw std::runtime_error("glm5next: context " + std::to_string(context_) + " > indexer top_k " +
                                                std::to_string(index_topk_) + " needs the indexer weights (none in this file)");
            if (idx_heads_ != 32 || kpool_ > 8 || index_topk_ % kpool_ || idx_dim_ % 32)
                throw std::runtime_error("glm5next: unsupported DSA indexer shape");
        }
        const auto kv = arr("attention.head_count_kv", size_t(nl)), ce = arr("swiglu_clamp_exp", size_t(nl));
        const auto cs = meta_.kv.count(a_ + "swiglu_clamp_shexp") ? arr("swiglu_clamp_shexp", size_t(nl)) : ce;
        L_.resize(size_t(nl));
        for (int l = 0; l < nl; ++l) {
            L_[size_t(l)].recurrent = kv[size_t(l)] == 0;
            L_[size_t(l)].clamp_exp = float(ce[size_t(l)]);
            L_[size_t(l)].clamp_sh = float(cs[size_t(l)]);
        }
        // TQLLM_GLM_EXPERT_SLOTS: keep only this many experts of every MoE layer resident (0: the whole stack).
        if (const char * v = std::getenv("TQLLM_GLM_EXPERT_SLOTS")) slots_ = std::atoi(v);
        if (slots_ < 0 || slots_ > experts_) throw std::runtime_error("glm5next: TQLLM_GLM_EXPERT_SLOTS out of range");
        if (slots_ > 0 && slots_ < topk_)
            throw std::runtime_error("glm5next: TQLLM_GLM_EXPERT_SLOTS " + std::to_string(slots_) +
                                     " is below expert_used_count " + std::to_string(topk_) + ": one token's experts must fit");
        // TQLLM_GLM_EXPERT_BUDGET_MB without a slot count: the shared plan turns the device budget into per-layer slots.
        bank_mode_ = slots_ > 0 || std::getenv("TQLLM_GLM_EXPERT_BUDGET_MB") != nullptr;
    }

    void open_maps() {
        for (const auto & [name, t] : meta_.tensors) {
            const std::string f = t.file.empty() ? meta_.path : t.file;
            if (!map_of_.count(f)) { maps_.push_back(std::make_unique<MappedGguf>(f)); map_of_[f] = maps_.back().get(); }
        }
    }
    const GgufTensor & tensor(const std::string & n) const {
        const auto it = meta_.tensors.find(n);
        if (it == meta_.tensors.end()) throw std::runtime_error("glm5next: missing tensor " + n);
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
        uint64_t e = 1;
        for (auto d : t.ne) e *= d;
        std::vector<float> v(static_cast<size_t>(e));
        dequantize_host(t.type, bytes(n).data, v.data(), int64_t(e));
        return v;
    }
    const float * vec(const std::string & n) {
        const auto v = host_f32(n);
        return static_cast<const float *>(put(v.data(), v.size() * 4));
    }
    // several matrices with the same input, stacked by rows into one (same GGUF type and columns): one launch, the input
    // read once; per output row the same arithmetic as the separate matrices
    // Tensor parallel (--tp-world 2): each rank loads its share of the same GGUF. kWhole: every rank the whole tensor;
    // kRows: rows [R / W, (R + 1) / W) of each matrix (of each expert in a stack); kCols: that column range, on the type's
    // block boundaries (every quantised row slices into whole blocks)
    enum Part { kWhole = 0, kRows = 1, kCols = 2 };
    int part_rows(const std::string & n, Part p) const { const int r = int(tensor(n).ne[1]); return p == kRows ? r / W_ : r; }
    int part_cols(const std::string & n, Part p) const { const int c = int(tensor(n).ne[0]); return p == kCols ? c / W_ : c; }
    std::vector<char> raw_of(const std::string & n, Part p) const {
        const auto & t = tensor(n);
        const auto b = bytes(n);
        if (p == kWhole || W_ == 1) return std::vector<char>(b.data, b.data + b.size);
        const int64_t cols = int64_t(t.ne[0]), rows = int64_t(t.ne[1]), parts = t.ne.size() > 2 ? int64_t(t.ne[2]) : 1;
        const size_t row_bytes = b.size / size_t(rows * parts);
        const int nr = part_rows(n, p), r0 = p == kRows ? R_ * nr : 0, nc = part_cols(n, p), c0e = p == kCols ? R_ * nc : 0;
        uint64_t el = 0, by = 0;
        if (!gguf_block_layout(t.type, el, by) || !el || c0e % int(el) || nc % int(el) || int64_t(nr) * W_ != (p == kRows ? rows : nr * W_))
            throw std::runtime_error("glm5next: " + n + " does not split over " + std::to_string(W_) + " ranks");
        (void) cols;
        const size_t c0 = size_t(c0e) / el * by, cb = size_t(nc) / el * by;
        std::vector<char> out(size_t(parts) * nr * cb);
        char * o = out.data();
        for (int64_t q = 0; q < parts; ++q)
            for (int r = 0; r < nr; ++r, o += cb) std::memcpy(o, b.data + (size_t(q * rows + r0 + r) * row_bytes + c0), cb);
        return out;
    }
    std::vector<float> f32_of(const std::string & n, Part p) const {
        auto v = host_f32(n);
        if (p == kWhole || W_ == 1) return v;
        const int cols = int(tensor(n).ne[0]), nr = part_rows(n, p), nc = part_cols(n, p);
        const int r0 = p == kRows ? R_ * nr : 0, c0 = p == kCols ? R_ * nc : 0;
        std::vector<float> out(size_t(nr) * nc);
        for (int r = 0; r < nr; ++r) std::memcpy(out.data() + size_t(r) * nc, v.data() + size_t(r0 + r) * cols + c0, size_t(nc) * 4);
        return out;
    }
    // a contiguous 1 / W share of a vector or a per-head stack (dt bias, A, conv taps, the MLA head matrices)
    std::vector<float> share(std::vector<float> v) const {
        if (W_ == 1) return v;
        const size_t q = v.size() / size_t(W_);
        return std::vector<float>(v.begin() + long(q * size_t(R_)), v.begin() + long(q * size_t(R_ + 1)));
    }
    const float * vec_share(const std::string & n) {
        const auto v = share(host_f32(n));
        return static_cast<const float *>(put(v.data(), v.size() * 4));
    }
    M mat_rows(const std::vector<std::string> & names, const std::vector<Part> & parts = {}) {
        const auto & t0 = tensor(names[0]);
        auto part = [&](size_t i) { return i < parts.size() ? parts[i] : kWhole; };
        M r;
        r.cols = int(t0.ne[0]);
        bool same_type = true;
        for (size_t i = 0; i < names.size(); ++i) {
            const auto & n = names[i];
            const auto & t = tensor(n);
            if (t.ne.size() != 2 || int(t.ne[0]) != r.cols || part(i) == kCols) throw std::runtime_error("glm5next: cannot stack " + n);
            same_type = same_type && t.type == t0.type;
            r.rows += part_rows(n, part(i));
        }
        // FP32 rows take any mix of source types; a weight format needs one type
        if (r.rows > kSmallRows && !same_type) throw std::runtime_error("glm5next: stacked matrices of different types: " + names[0]);
        const WeightFormat * wf = r.rows <= kSmallRows ? nullptr : weight_format(t0.type);
        if (wf) {
            std::vector<char> raw;
            for (size_t i = 0; i < names.size(); ++i) { const auto b = raw_of(names[i], part(i)); raw.insert(raw.end(), b.begin(), b.end()); }
            r.m = wf->load(raw, r.rows, r.cols, [this](const void * h, size_t s) { return put(h, s); }, stream_);
            if (!r.m.fmt || r.m.fmt->basis() != Basis::Plain) throw std::runtime_error("glm5next: stacked " + names[0] + " format");
            chunk_ = std::min(chunk_, r.m.fmt->max_matvec_cols());
            mvcols_ = std::max(mvcols_, r.m.fmt->max_matvec_cols());
        } else {
            std::vector<float> v;
            for (size_t i = 0; i < names.size(); ++i) { const auto x = f32_of(names[i], part(i)); v.insert(v.end(), x.begin(), x.end()); }
            r.f32 = static_cast<const float *>(put(v.data(), v.size() * 4));
            if (r.rows <= kSmallRows) max_split_ = std::max(max_split_, size_t(r.rows) * splits(r.cols));
        }
        max_rows_ = std::max(max_rows_, r.rows);
        return r;
    }
    M mat(const std::string & n, Part p = kWhole) {
        const auto & t = tensor(n);
        if (t.ne.size() != 2) throw std::runtime_error("glm5next: " + n + " is not a matrix");
        M r;
        r.cols = part_cols(n, p); r.rows = part_rows(n, p);
        // few rows (mHC mixes 24, KDA gates 64 / 128, MLA latent 512): FP32 rows and a split-K kernel; the format kernels
        // give such a matrix only a handful of blocks
        const WeightFormat * wf = r.rows <= kSmallRows ? nullptr : weight_format(t.type);
        if (wf) {
            const auto raw = raw_of(n, p);
            r.m = wf->load(raw, r.rows, r.cols, [this](const void * h, size_t s) { return put(h, s); }, stream_);
            if (!r.m.fmt || r.m.fmt->basis() != Basis::Plain)
                throw std::runtime_error("glm5next: " + n + " loads into a rotated or engine-handled format");
        } else {
            const auto v = f32_of(n, p);
            r.f32 = static_cast<const float *>(put(v.data(), v.size() * 4));
            if (r.rows <= kSmallRows) max_split_ = std::max(max_split_, size_t(r.rows) * splits(r.cols));
        }
        max_rows_ = std::max(max_rows_, r.rows);
        if (r.m.fmt) chunk_ = std::min(chunk_, r.m.fmt->max_matvec_cols()), mvcols_ = std::max(mvcols_, r.m.fmt->max_matvec_cols());
        return r;
    }
    Mat experts(const std::string & n, Part p = kWhole) {
        const auto & t = tensor(n);
        if (t.ne.size() != 3 || int(t.ne[2]) != experts_) throw std::runtime_error("glm5next: " + n + " is not an expert stack");
        const WeightFormat * wf = weight_format(t.type);
        if (!wf) throw std::runtime_error("glm5next: no weight format for expert type " + std::to_string(t.type));
        const auto raw = raw_of(n, p);
        Mat m = wf->load(raw, part_rows(n, p) * experts_, part_cols(n, p), [this](const void * h, size_t s) { return put(h, s); }, stream_);
        if (!m.fmt || !m.fmt->has_expert_matvec() || m.fmt->basis() != Basis::Plain)
            throw std::runtime_error("glm5next: " + n + " has no grouped-expert kernel");
        chunk_ = std::min(chunk_, m.fmt->max_matvec_cols());
        return m;
    }
    // one expert's raw slices, from the shard that holds them (the bank's source)
    std::array<ExpertPayload, 3> expert_payload(int layer, int expert) const {
        return stacked_expert_payload("blk." + std::to_string(layer) + ".",
                                  [this](const std::string & n) -> const MappedGguf & {
                                      const auto & t = tensor(n);
                                      return *map_of_.at(t.file.empty() ? meta_.path : t.file);
                                  },
                                  expert);
    }
    // the shared expert bank of src/experts (one per MoE layer), plus an optional packed expert file (TQLLM_GLM_EXPERTS,
    // written by glm-pack-experts) so a miss is a copy instead of a loader repack. `slots_` fixes the slots of every
    // layer; with only TQLLM_GLM_EXPERT_BUDGET_MB the shared plan spreads the bytes over the layers instead.
    std::vector<int> plan_caps() {
        std::vector<int> caps(L_.size(), 1);  // a layer without an expert bank (dense FFN) never opens one
        if (slots_ > 0) { for (auto & c : caps) c = slots_; return caps; }
        const auto p = expert_layer_slots(budget_, slot_bytes_, spread_, topk_, experts_);
        if (!p.fits)
            throw std::runtime_error("glm5next: TQLLM_GLM_EXPERT_BUDGET_MB " + std::to_string(budget_ >> 20) +
                                     " MB does not hold " + std::to_string(topk_) + " experts of every MoE layer");
        for (size_t l = 0; l < caps.size(); ++l) {
            if (!slot_bytes_[l]) continue;
            if (p.slots[l] <= 0)  // the plan skips a layer whose single expert is bigger than the whole budget
                throw std::runtime_error("glm5next: TQLLM_GLM_EXPERT_BUDGET_MB " + std::to_string(budget_ >> 20) +
                                         " MB is below one expert of layer " + std::to_string(l) + " (" +
                                         std::to_string(slot_bytes_[l] >> 20) + " MB): no bank can hold a token's experts");
            caps[l] = p.slots[l];
        }
        std::string line;
        for (size_t l = 0; l < caps.size(); ++l)
            if (slot_bytes_[l]) line += " " + std::to_string(caps[l]) + "/" + std::to_string(int(spread_[l]));
        std::fprintf(stderr, "glm5next: expert banks from %.2f GB: slots/spread per MoE layer:%s (%.2f GB of banks)\n", budget_ / 1e9,
                     line.c_str(), p.bytes / 1e9);
        return caps;
    }
    void open_bank() {
        const char * budget_env = std::getenv("TQLLM_GLM_EXPERT_BUDGET_MB");
        budget_ = budget_env ? size_t(std::atoll(budget_env)) << 20 : bank_bytes_ + bank_bytes_ / 4;
        const auto caps = plan_caps();
        int cap = 1;
        for (int c : caps) cap = std::max(cap, c);
        bank_ = std::make_unique<MixedExpertCache>(int(L_.size()), experts_, H_, expert_ff_, cap, budget_,
                                                   [this](int l, int e) { return expert_payload(l, e); }, stream_);
        bank_->set_layer_slots(caps);
        bool kq = true;
        for (int l = dense_lead_; l < int(L_.size()) && kq; ++l)
            for (const auto & p : expert_payload(l, 0)) kq = kq && tqllm::cpu::kq_supported(p.type);
        if (kq) {
            cpu_pool_ = std::make_unique<CpuPool>(8);  // 8 threads reach the 5950X's DRAM bandwidth (43 GB/s measured)
            std::fprintf(stderr, "glm5next: decode misses run on the CPU (%d threads, K-quant experts)\n", cpu_pool_->threads());
        }
        const char * path = std::getenv("TQLLM_GLM_EXPERTS");
        if (!path) return;
        packed_ = std::make_unique<PackedExperts>(open_packed(path));
        if (packed_->layers != int(L_.size()) || packed_->experts != experts_)
            throw std::runtime_error("glm5next: the packed expert file is for another model");
        if (packed_->tiled) throw std::runtime_error("glm5next: tiled packed experts (TQFNEXPT) are not supported here");
        // page-lock the mapping: a demand miss is then a DMA (or a kernel read) of the packed block, and the next token's
        // experts can be prefetched on a copy stream while this layer runs its attention. Only while the file is small
        // enough to pin beside the model: a 100 GB packed file on a 128 GB box would take the host down instead.
        const size_t ram = tqllm::host_ram_bytes();  // physical RAM capped by the container limit
        const bool pinnable = packed_->bytes <= ram / 2;
        if (pinnable &&
            cudaHostRegister(const_cast<char *>(packed_->map), packed_->bytes, cudaHostRegisterDefault) == cudaSuccess)
            packed_pinned_ = true;
        else
            cudaGetLastError();
        bank_->set_prepacked([this](int l, int e) -> const char * {
            return packed_->block[size_t(l)] ? packed_->at(l, e) : nullptr;  // a dense layer packs nothing
        }, packed_pinned_);
        pf_ = packed_pinned_ && !dump_;
        if (packed_pinned_) {  // split mode: misses upload on the copy stream, the compute stream waits only in wait_misses()
            ck(cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking));
            bank_->set_miss_stream(copy_);
        }
        std::fprintf(stderr, "glm5next: packed experts %s (%.1f GB, %s)\n", path, packed_->bytes / 1e9,
                     packed_pinned_ ? (pf_ ? "pinned: misses DMA, next token prefetched" : "pinned: misses DMA")
                                    : (pinnable ? "not pinned: a miss copies through staging"
                                                : "more than half the host RAM, not page-locked: a miss copies through staging"));
    }
    // The prompt's routing is known: hand the bytes to the layers whose routing spreads over more experts. Placement
    // only - the tokens do not change - and a no-op when the slot count was fixed by hand.
    void replan_banks() {
        if (!bank_ || slots_ > 0) return;
        for (int l : bank_->banks_lru()) bank_->release_bank(l);
        bank_->set_layer_slots(plan_caps());
    }
    void report_bank() {
        if (!bank_) return;
        const auto s = bank_->stats();
        std::fprintf(stderr,
                     "\nglm5next: expert banks: hits %llu misses %llu evictions %llu, %.2f GB moved, prefetch %llu used %llu, "
                     "%.2f GB on the device (peak %.2f)%s\n",
                     (unsigned long long)s.hits, (unsigned long long)s.misses, (unsigned long long)s.evictions,
                     s.transfer_bytes / 1e9, (unsigned long long)bank_->prefetched(), (unsigned long long)bank_->prefetch_used(),
                     s.device_bytes / 1e9, bank_->peak_device_bytes() / 1e9, pf_ ? ", prefetch on" : "");
        if (cpu_calls_)
            std::fprintf(stderr, "glm5next: decode split: %llu layer calls, hits %llu misses %llu (%.1f %% hit); seconds: bank state %.2f, "
                         "input to host %.2f, CPU experts + launch %.2f (of which the GPU join %.2f)\n",
                         (unsigned long long)cpu_calls_, (unsigned long long)cpu_hits_, (unsigned long long)cpu_misses_,
                         100.0 * double(cpu_hits_) / double(std::max<uint64_t>(1, cpu_hits_ + cpu_misses_)), t_state_, t_d2h_, t_cpu_, t_join_);
    }
    // per-head matrices of the latent MLA ([heads][rows][cols] FP16 on the device)
    const __half * heads_f16(const std::string & n) {
        const auto v = share(host_f32(n));  // [heads][rows][cols]: this rank's heads
        std::vector<__half> h(v.size());
        for (size_t i = 0; i < v.size(); ++i) h[i] = __float2half(v[i]);
        return static_cast<const __half *>(put(h.data(), h.size() * sizeof(__half)));
    }

    void load() {
        slot_bytes_.assign(L_.size(), 0);
        spread_.assign(L_.size(), 0.0);
        seen_.assign(L_.size(), std::vector<uint8_t>(size_t(experts_), 0));
        pf_hist_.assign(L_.size(), {});
        for (size_t l = 0; l < L_.size(); ++l) {
            auto & Y = L_[l];
            const std::string p = "blk." + std::to_string(l) + ".";
            Y.attn_norm = vec(p + "attn_norm.weight"); Y.ffn_norm = vec(p + "ffn_norm.weight");
            const char * kinds[2] = {"attn", "ffn"};
            for (int k = 0; k < 2; ++k) {
                const std::string h = p + "hc_" + kinds[k];
                Y.hc_fn[k] = mat(h + "_fn.weight"); Y.hc_base[k] = vec(h + "_base.weight"); Y.hc_scale[k] = vec(h + "_scale.weight");
            }
            if (Y.recurrent) {
                // tensor parallel: this rank's KDA heads (q / k / v, f_b / g_b and beta rows, conv taps, dt bias, A), the low-rank
                // f_a / g_a whole; the output projection's matching columns, summed over the ranks after it
                Y.wqkv = mat_rows({p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"}, {kRows, kRows, kRows});
                Y.fgb = mat_rows({p + "ssm_f_a.weight", p + "ssm_g_a.weight", p + "ssm_beta.weight"}, {kWhole, kWhole, kRows});
                Y.f_b = mat(p + "ssm_f_b.weight", kRows); Y.g_b = mat(p + "ssm_g_b.weight", kRows);
                fdim_ = int(tensor(p + "ssm_f_a.weight").ne[1]); gdim_ = int(tensor(p + "ssm_g_a.weight").ne[1]);
                std::vector<float> cw;
                for (const char * c : {"ssm_conv1d_q.weight", "ssm_conv1d_k.weight", "ssm_conv1d_v.weight"}) {
                    const auto v = share(host_f32(p + c));
                    if (v.size() != size_t(heads_) * kda_dim_ * conv_) throw std::runtime_error("glm5next: conv shape " + p + c);
                    cw.insert(cw.end(), v.begin(), v.end());
                }
                Y.conv = static_cast<const float *>(put(cw.data(), cw.size() * 4));
                Y.dt_bias = vec_share(p + "ssm_dt.bias"); Y.A = vec_share(p + "ssm_a"); Y.o_norm = vec(p + "ssm_norm.weight");
            } else {
                Y.q_a = mat(p + "attn_q_a.weight"); Y.q_a_norm = vec(p + "attn_q_a_norm.weight");
                Y.q_b = mat(p + "attn_q_b.weight", kRows); Y.kv_a = mat(p + "attn_kv_a_mqa.weight");  // this rank's MLA heads
                Y.kv_a_norm = vec(p + "attn_kv_a_norm.weight");
                Y.kb = heads_f16(p + "attn_k_b.weight"); Y.vb = heads_f16(p + "attn_v_b.weight");
                if (dsa_ && meta_.tensors.count(p + "indexer.attn_k.weight")) {
                    Y.idx_k = mat(p + "indexer.attn_k.weight"); Y.idx_g = mat(p + "indexer_compressor_gate.weight");
                    Y.idx_q = mat(p + "indexer.attn_q_b.weight"); Y.idx_w = mat(p + "indexer.proj.weight");
                    Y.idx_ln_w = vec(p + "indexer.k_norm.weight"); Y.idx_ln_b = vec(p + "indexer.k_norm.bias");
                    Y.idx_ape = vec(p + "indexer_compressor_ape.weight");
                }
            }
            Y.wo = mat(p + "attn_output.weight", kCols);
            if (int(l) < dense_lead_) {
                Y.gate = mat(p + "ffn_gate.weight", kRows); Y.up = mat(p + "ffn_up.weight", kRows); Y.down = mat(p + "ffn_down.weight", kCols);
            } else {
                Y.router = mat(p + "ffn_gate_inp.weight"); Y.probs_bias = vec(p + "exp_probs_b.bias");
                if (bank_mode_) {  // the experts come from the shared bank: only their loaded layout matters here
                    std::array<ExpertFormat, 3> fmt{};
                    const auto parts = repack_expert(expert_payload(l, 0), H_, expert_ff_, false, &fmt);
                    for (int pr = 0; pr < 3; ++pr) {
                        if (!fmt[pr].bank_row_layout)
                            throw std::runtime_error("glm5next: " + p + kGlmExpertProjection[pr] +
                                                     " has no grouped-expert row layout for a bank");
                        chunk_ = std::min(chunk_, fmt[pr].max_matvec_cols);
                    }
                    for (const auto & part : parts) {
                        slot_bytes_[l] += part.size();
                        bank_bytes_ += size_t(slots_) * part.size();  // the default budget of the fixed-slot path
                    }
                } else {
                    // tensor parallel: half of every expert's ff (gate / up rows, down columns), as the shared experts
                    Y.e_gate = experts(p + "ffn_gate_exps.weight", kRows); Y.e_up = experts(p + "ffn_up_exps.weight", kRows);
                    Y.e_down = experts(p + "ffn_down_exps.weight", kCols);
                }
                Y.sh_gate = mat(p + "ffn_gate_shexp.weight", kRows); Y.sh_up = mat(p + "ffn_up_shexp.weight", kRows);
                Y.sh_down = mat(p + "ffn_down_shexp.weight", kCols);
            }
            std::fprintf(stderr, "\rglm5next: loaded layer %zu / %zu", l + 1, L_.size());
        }
        if (bank_mode_) open_bank();
        out_norm_ = vec("output_norm.weight");
        if (R_ == 0) out_ = mat("output.weight");  // the head (and the drafter) live on rank 0
        std::fprintf(stderr, "\n");
    }

    // the routed experts as grouped GEMMs (the whole stack on the device: not the bank's slots)
    bool experts_have_mmq() const {
        if (bank_mode_) return false;
        for (size_t l = size_t(dense_lead_); l < L_.size(); ++l)
            if (!L_[l].e_gate.fmt || !L_[l].e_up.fmt || !L_[l].e_down.fmt) return false;
        return true;
    }
    void alloc() {
        if (experts_have_mmq()) {  // prompt chunk from the memory left after the weights: larger passes re-read the experts less
            int dev = 0, integrated = 0;
            ck(cudaGetDevice(&dev));
            ck(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev));
            const size_t free = tqllm::device_free_bytes();
            size_t fixed = draft_bytes_;
            for (const auto & Y : L_) {  // the slots' recurrent state and latent / indexer caches, the FP16 GEMM image
                if (Y.recurrent) fixed += slot_.size() * (size_t(heads_) * kda_dim_ * kda_dim_ + size_t(9) * heads_ * kda_dim_) * 4;
                else fixed += slot_.size() * size_t(context_) * (size_t(kv_lora_) * 2 + size_t(idx_dim_) * 4);
                for (const M * w : {&Y.wqkv, &Y.wo, &Y.q_b, &Y.gate, &Y.up, &Y.down})
                    if (w->rows && !w->f32) pchunk_fp16_ = std::max(pchunk_fp16_, size_t(w->rows) * w->cols * 2);
            }
            fixed += pchunk_fp16_;
            pchunk_ = glm_prompt_chunk(free, fixed, chunk_row_bytes(), integrated ? size_t(4) << 30 : size_t(1) << 30);
            if (tp_) {  // every rank runs the same chunks (the all-reduces pair up): the smallest any rank can hold
                std::vector<int32_t> all(static_cast<size_t>(W_));
                const int32_t mine = pchunk_;
                tp_->ctl_all_gather(&mine, all.data(), sizeof mine);
                for (int32_t c : all) pchunk_ = std::min(pchunk_, int(c));
            }
        } else pchunk_ = chunk_;
        pchunk_ = std::max(pchunk_, chunk_);
        const int d = heads_ * kda_dim_, N = pchunk_;
        auto f = [](size_t n) { return Buf(n * sizeof(float)); };
        if (pchunk_ > chunk_) {  // prompt chunks: one FP16 image of the widest non-head matrix, the expert grouping, MMQ inputs
            size_t widest = 0;
            for (const auto & Y : L_)
                for (const M * w : {&Y.wqkv, &Y.wo, &Y.fgb, &Y.f_b, &Y.g_b, &Y.q_a, &Y.q_b, &Y.kv_a, &Y.idx_q, &Y.gate, &Y.up,
                                    &Y.down, &Y.sh_gate, &Y.sh_up, &Y.sh_down})
                    if (w->rows && !w->f32 && w->m.fmt) widest = std::max(widest, size_t(w->rows) * w->cols);
            wdq_ = Buf(std::max<size_t>(1, widest) * sizeof(__half));
            const int fe = L_[size_t(dense_lead_)].e_gate.rows / experts_;
            moe_counts_ = Buf(size_t(experts_) * sizeof(int)); moe_groups_ = Buf(size_t(experts_) * N * sizeof(int));
            mq_x_ = Buf(tqllm_cuda::mmq_act_bytes(N, H_)); mq_a_ = Buf(tqllm_cuda::mmq_act_bytes(N * topk_, fe));
            mq_tiles_ = Buf(size_t(tqllm_cuda::mmq_max_tiles(N, experts_)) * sizeof(int2));
            tqllm_cuda::mmq_warm();
            if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("glm5next: cuBLAS init failed");
            cublasSetStream(cublas_, stream_);
            std::fprintf(stderr, "glm5next: prompt chunks of %d tokens (GEMM + grouped MMQ experts)\n", pchunk_);
        }
        S_ = f(size_t(N) * 4 * H_); S2_ = f(size_t(N) * 4 * H_); x_ = f(size_t(N) * H_); xn_ = f(size_t(N) * 4 * H_);
        xh_ = Buf(size_t(N) * 4 * H_ * sizeof(__half)); mix_ = f(size_t(N) * 64); post_ = f(size_t(N) * 4);
        comb_ = f(size_t(N) * 16); fo_ = f(size_t(N) * H_);
        const int widest = std::max({max_rows_, topk_ * std::max(expert_ff_, H_), 4 * H_, d, ff_});
        // the BF16 outputs of a matvec (a prompt chunk wider than the matvec runs the FP16 GEMM, which writes FP32 itself)
        bfa_ = Buf(size_t(std::min(N, std::max(mvcols_, chunk_))) * widest * sizeof(bf16));
        scratch_h_ = Buf(size_t(N) * std::max({4 * H_, d, ff_, q_lora_, heads_ * dv_, topk_ * expert_ff_}) * sizeof(__half));
        proj_ = f(size_t(N) * 3 * d); cv_ = f(size_t(N) * 3 * d); g1_ = f(size_t(N) * d); fa_ = f(size_t(N) * 1024);
        beta_ = f(size_t(N) * heads_); o_ = f(size_t(N) * std::max({d, ff_, sh_ff_})); og_ = f(size_t(N) * std::max({d, ff_, sh_ff_})); g2_ = f(size_t(N) * d);
        qr_ = f(size_t(N) * q_lora_); q_ = f(size_t(N) * heads_ * dk_); qabs_ = f(size_t(N) * heads_ * kv_lora_);
        kvh_ = f(size_t(N) * heads_ * kv_lora_); att_ = f(size_t(N) * heads_ * dv_);
        logits_ = f(std::max(size_t(chunk_) * vocab_, size_t(N) * experts_)); d_arg_ = Buf(size_t(N) * sizeof(int));
        d_ids_ = Buf(size_t(N) * topk_ * sizeof(int)); d_w_ = f(size_t(N) * topk_);
        d_slots_ = Buf(size_t(N) * topk_ * sizeof(int));  // the bank's slot ids of one chunk's assignments
        if (!bank_mode_) {
            std::vector<int> iota(static_cast<size_t>(experts_));
            for (int e = 0; e < experts_; ++e) iota[size_t(e)] = e;
            slot_iota_ = Buf(iota.size() * sizeof(int));
            ck(cudaMemcpy(slot_iota_.p, iota.data(), iota.size() * sizeof(int), cudaMemcpyHostToDevice));
            const size_t maps = size_t(chunk_) * topk_ * tqllm_cuda::kDedupStride * sizeof(int);
            dedup_gu_ = Buf(maps); dedup_dn_ = Buf(maps);
        }
        ye_g_ = Buf(size_t(N) * topk_ * expert_ff_ * sizeof(bf16)); ye_u_ = Buf(size_t(N) * topk_ * expert_ff_ * sizeof(bf16));
        act_ = Buf(size_t(N) * topk_ * std::max(expert_ff_, std::max(ff_, sh_ff_)) * sizeof(__half));
        yd_ = Buf(size_t(N) * topk_ * H_ * sizeof(bf16)); sh_ = f(size_t(N) * H_);
        partial_ = f(std::max<size_t>(1, size_t(N) * max_split_));
        d_pos_ = Buf(sizeof(int)); lat_stage_ = f(size_t(N) * kv_lora_);
        ck(cudaHostAlloc(&h_pos_, sizeof(int), cudaHostAllocDefault));
        ck(cudaHostAlloc(&h_embed_, size_t(N) * 4 * H_ * sizeof(float), cudaHostAllocDefault));
        int nlat = 0;
        for (auto & Y : L_) if (!Y.recurrent) Y.lat = nlat++;
        kvmem_ = make_cuda_kv_memory(stream_);
        const int ns = int(slot_.size());
        lat_pool_ = std::make_unique<KvPool>(*kvmem_, KvGeometry{nlat, size_t(kv_lora_) * sizeof(__half), 0, int64_t(context_)}, ns, 0);
        for (auto & sl : slot_) {
            sl.lat = kv_store_policy("flat")->make(*lat_pool_, int64_t(context_));
            if (!sl.lat->reserve(int64_t(context_))) throw std::runtime_error("glm5next: the latent cache does not fit");
            sl.hist.resize(L_.size()); sl.state.resize(L_.size()); sl.idx_kg.resize(L_.size()); sl.idx_pool.resize(L_.size());
        }
        d_rows_pos_ = Buf(size_t(std::max(ns, chunk_)) * sizeof(int));
        if (dsa_) {
            const int D = idx_dim_, pools = int(context_) / kpool_ + 1;
            for (auto & Y : L_)
                if (!Y.recurrent && Y.idx_k.rows)
                    for (auto & sl : slot_) {
                        const size_t l = size_t(&Y - L_.data());
                        sl.idx_kg[l] = Buf(size_t(dsa_ring()) * 2 * D * sizeof(__half));
                        sl.idx_pool[l] = f(size_t(pools) * D);
                    }
            dsa_k_ = f(size_t(N) * D); dsa_g_ = f(size_t(N) * D);
            dsa_q_ = f(size_t(N) * idx_heads_ * D); dsa_w_ = f(size_t(N) * idx_heads_);
            const int stride = index_topk_ + kpool_ - 1;
            dsa_cells_ = Buf(size_t(N) * stride * sizeof(int)); dsa_count_ = Buf(size_t(N) * sizeof(int));
            dsa_scr_bytes_ = tqllm_cuda::glm_dsa_select_bytes(kDsaGroup, pools);
            dsa_scr_ = Buf(dsa_scr_bytes_);
        }
        for (auto & Y : L_) {
            if (Y.recurrent)
                for (auto & sl : slot_) {
                    const size_t l = size_t(&Y - L_.data());
                    sl.hist[l] = f(size_t(3) * (conv_ - 1) * d);
                    sl.state[l] = f(size_t(heads_) * kda_dim_ * kda_dim_);
                }
        }
        {
            Mirroring m(mirroring_);  // every rank does this itself at load
            for (int sidx = int(slot_.size()) - 1; sidx >= 0; --sidx) { bind(sidx); reset(); }
        }
    }
    void reset() {
        const int d = heads_ * kda_dim_;
        for (auto & Y : L_) if (Y.recurrent) {
            Y.saved = 0;
            ck(cudaMemsetAsync(Y.hist, 0, size_t(3) * (conv_ - 1) * d * sizeof(float), stream_));
            ck(cudaMemsetAsync(Y.state, 0, size_t(heads_) * kda_dim_ * kda_dim_ * sizeof(float), stream_));
        }
        verified_ = 0;
        in_block_ = false;
        rec_off_ = 0;
        // a new prompt: the routing spread is measured again, and the plan follows it
        for (auto & v : seen_) std::fill(v.begin(), v.end(), 0);
        std::fill(spread_.begin(), spread_.end(), 0.0);
    }

    void dump(const char * name, int l, const float * v, size_t n) {
        if (!dump_) return;
        std::vector<float> h(n);
        ck(cudaMemcpyAsync(h.data(), v, n * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        ck(cudaStreamSynchronize(stream_));
        double s = 0;
        for (float x : h) s += x;
        std::printf("dump %s-%d %.6f\n", name, l, s);
    }

    // y[n][rows] = W x[n] (x FP32 [n][cols])
    void mv(const M & w, const float * x, float * y, int n) {
        if (w.f32 && n > chunk_ && cublas_) {  // a prompt chunk: FP32 GEMM (the split-K kernel re-reads the matrix per 8 rows)
            const float one = 1.f, zero = 0.f;
            if (cublasSgemm(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, w.rows, n, w.cols, &one, w.f32, w.cols, x, w.cols, &zero, y, w.rows) !=
                CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("glm5next: cuBLAS FP32 GEMM failed");
            return;
        }
        if (w.f32) {
            if (w.rows <= kSmallRows)
                tqllm_cuda::common::mv_f32_splitk(w.f32, x, y, partial_.as<float>(), w.rows, w.cols, n, splits(w.cols), stream_);
            else tqllm_cuda::common::mv_f32(w.f32, x, y, w.rows, w.cols, n, stream_);
            return;
        }
        tqllm_cuda::common::f32_to_half(x, scratch_h_.as<__half>(), w.cols * n, stream_);
        if (n > w.m.fmt->max_matvec_cols()) { gemm_h(w, scratch_h_.as<__half>(), y, n); return; }
        if (w.f32_out != 0) {  // FP32 outputs where the format has them (BF16 rounds every output to 8 mantissa bits)
            try {
                w.m.fmt->matvec_f32(w.m, scratch_h_.as<__half>(), y, n, stream_);
                w.f32_out = 1;
                return;
            } catch (const std::runtime_error &) {
                if (w.f32_out == 1) throw;
                w.f32_out = 0;
            }
        }
        w.m.fmt->matvec(w.m, scratch_h_.as<__half>(), bfa_.as<bf16>(), n, stream_);
        tqllm_cuda::common::bf16_to_f32(bfa_.as<bf16>(), y, w.rows * n, stream_);
    }
    // a prompt chunk wider than the matvec: the matrix dequantised to FP16 once, one cuBLAS GEMM (FP32 accumulate) into y
    void gemm_h(const M & w, const __half * xh, float * y, int n) {
        if (!cublas_ || size_t(w.rows) * w.cols * sizeof(__half) > wdq_.bytes)
            throw std::runtime_error("glm5next: no prompt GEMM for a " + std::to_string(w.rows) + " x " + std::to_string(w.cols) + " matrix");
        w.m.fmt->dequant_h(w.m, wdq_.as<__half>(), stream_);
        const float one = 1.f, zero = 0.f;
        if (cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, w.rows, n, w.cols, &one, wdq_.p, CUDA_R_16F, w.cols, xh, CUDA_R_16F, w.cols,
                         &zero, y, CUDA_R_32F, w.rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("glm5next: cuBLAS FP16 GEMM failed");
    }
    // BF16 output, FP16 input (FFN matrices: always a weight format)
    void mv_bf16(const M & w, const __half * xh, bf16 * y, int n) {
        if (w.f32) throw std::runtime_error("glm5next: FFN matrix without a weight format");
        w.m.fmt->matvec(w.m, xh, y, n, stream_);
    }

    void hc_pre(Layer & Y, int k, int l, const char * name, int n) {
        tqllm_cuda::common::rmsnorm(S_.as<float>(), nullptr, xn_.as<float>(), nullptr, 4 * H_, rms_eps_, stream_, n);
        mv(Y.hc_fn[k], xn_.as<float>(), mix_.as<float>(), n);
        dump("hc_mixes", l, mix_.as<float>(), size_t(n) * Y.hc_fn[k].rows);
        tqllm_cuda::glm_hc_pre(mix_.as<float>(), Y.hc_scale[k], Y.hc_base[k], S_.as<float>(), x_.as<float>(), post_.as<float>(),
                               comb_.as<float>(), H_, iters_, hc_eps_, stream_, n, Y.hc_fn[k].rows);
        dump(name, l, x_.as<float>(), size_t(n) * H_);
    }
    void hc_post(int l, const char * name, int n) {
        tqllm_cuda::glm_hc_post(fo_.as<float>(), S_.as<float>(), post_.as<float>(), comb_.as<float>(), S2_.as<float>(), H_, stream_, n);
        std::swap(S_, S2_);
        dump(name, l, S_.as<float>(), size_t(n) * 4 * H_);
    }

    // A verify block of n > 1 is what commit(k) may roll back: snapshot the state and the conv history once, then every
    // chunk saves its own KDA inputs below the previous chunk's rows. A single decode step records nothing.
    // A block longer than kMaxSavedBlock is not recorded: the saved rows cost ~7 * heads * kda_dim floats per token per
    // recurrent layer, which a prompt (a verify of thousands of tokens) cannot pay. commit(k) on an unrecorded block
    // throws, so only drafting blocks - which are what rolls back - get the snapshot.
    void begin_block(int n, uint32_t pos) {
        if (pos == 0) reset();  // forward() skips its own reset while a block is being recorded
        in_block_ = n > 1 && n <= kMaxSavedBlock;
        rec_off_ = 0;
        if (!in_block_) return;
        const int d = heads_ * kda_dim_;
        auto keep = [](Buf & b, size_t floats) {
            if (b.bytes < floats * sizeof(float)) b = Buf(floats * sizeof(float));
        };
        keep(rb_out_, size_t(n) * d);  // the replay's scratch output: a block can be wider than the chunk scratch
        for (auto & Y : L_) {
            if (!Y.recurrent) continue;
            keep(Y.hist0, size_t(3) * (conv_ - 1) * d);
            keep(Y.state0, size_t(heads_) * kda_dim_ * kda_dim_);
            keep(Y.kqkv, size_t(n) * 3 * d);
            keep(Y.kconv, size_t(n) * 3 * d);
            keep(Y.kg, size_t(n) * d);
            keep(Y.kbeta, size_t(n) * heads_);
            ck(cudaMemcpyAsync(Y.hist0.p, Y.hist, size_t(3) * (conv_ - 1) * d * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            ck(cudaMemcpyAsync(Y.state0.p, Y.state, size_t(heads_) * kda_dim_ * kda_dim_ * sizeof(float), cudaMemcpyDeviceToDevice,
                               stream_));
            Y.saved = 0;
        }
    }

    // the block's own inputs of this chunk: commit(k) replays the first k tokens from these, no re-projection
    void save_kda(Layer & Y, int n) {
        const int d = heads_ * kda_dim_;
        const size_t off = size_t(rec_off_);
        ck(cudaMemcpyAsync(Y.kqkv.as<float>() + off * 3 * d, proj_.p, size_t(n) * 3 * d * sizeof(float), cudaMemcpyDeviceToDevice,
                           stream_));
        ck(cudaMemcpyAsync(Y.kconv.as<float>() + off * 3 * d, cv_.p, size_t(n) * 3 * d * sizeof(float), cudaMemcpyDeviceToDevice,
                           stream_));
        ck(cudaMemcpyAsync(Y.kg.as<float>() + off * d, g1_.p, size_t(n) * d * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        ck(cudaMemcpyAsync(Y.kbeta.as<float>() + off * heads_, beta_.p, size_t(n) * heads_ * sizeof(float), cudaMemcpyDeviceToDevice,
                           stream_));
        Y.saved += n;
    }

    void kda(Layer & Y, int l, int n) {
        const int d = heads_ * kda_dim_;
        const float * xn = xn_.as<float>();
        float * pq = proj_.as<float>();  // [n][q | k | v][d]
        mv(Y.wqkv, xn, pq, n);
        const bool rb = in_block_;
        float * cv = cv_.as<float>();  // same layout
        if (rows_slot_)  // batched slots: each slot's rows (one, or a drafted block) on its own conv history
            for (int i = 0; i < n;) {
                const int sl = rows_slot_[i], c = seg_len(i, n);
                tqllm_cuda::glm_kda_conv(pq + size_t(i) * 3 * d, slot_[size_t(sl)].hist[size_t(l)].as<float>(), Y.conv,
                                         cv + size_t(i) * 3 * d, d, conv_, stream_, c, 3 * d, d);
                i += c;
            }
        else tqllm_cuda::glm_kda_conv(pq, Y.hist, Y.conv, cv, d, conv_, stream_, n, 3 * d, d);
        if (dump_) {
            const char * nm[3] = {"kda_q_conv", "kda_k_conv", "kda_v_conv"};
            for (int i = 0; i < 3; ++i) {
                tqllm_cuda::common::gather_cols(cv, 3 * d, i * d, d, n, o_.as<float>(), stream_);
                dump(nm[i], l, o_.as<float>(), size_t(n) * d);
            }
        }
        // f_a | g_a | beta in one pass: [n][fdim + gdim + heads]
        const int fg = fdim_ + gdim_ + heads_;
        float * fgb = fa_.as<float>();
        mv(Y.fgb, xn, fgb, n);
        // gather each part into its own [n][rows] block for the next matvec / kernels
        tqllm_cuda::common::gather_cols(fgb, fg, 0, fdim_, n, g2_.as<float>(), stream_);           // f_a -> g2_ scratch
        mv(Y.f_b, g2_.as<float>(), g1_.as<float>(), n);
        tqllm_cuda::glm_kda_gate(g1_.as<float>(), Y.dt_bias, Y.A, gate_lb_, heads_, kda_dim_, stream_, n);
        dump("kda_g1", l, g1_.as<float>(), size_t(n) * d);
        tqllm_cuda::common::gather_cols(fgb, fg, fdim_ + gdim_, heads_, n, beta_.as<float>(), stream_);
        tqllm_cuda::glm_sigmoid(beta_.as<float>(), n * heads_, stream_);
        dump("kda_beta", l, beta_.as<float>(), size_t(n) * heads_);
        if (rb) save_kda(Y, n);
        // the state updates in place, exactly as in a single step: the pre-block snapshot is in state0, and commit(k)
        // replays the first k tokens of the block into `state` from it
        if (rows_slot_)
            for (int i = 0; i < n;) {
                auto & S = slot_[size_t(rows_slot_[i])];
                const int c = seg_len(i, n);
                const float * cvi = cv + size_t(i) * 3 * d;
                if (c > 1) {  // a drafted block: its inputs, for commit_slot
                    const size_t L = size_t(l);
                    ck(cudaMemcpyAsync(S.rb_qkv[L].p, pq + size_t(i) * 3 * d, size_t(c) * 3 * d * 4, cudaMemcpyDeviceToDevice, stream_));
                    ck(cudaMemcpyAsync(S.rb_conv[L].p, cvi, size_t(c) * 3 * d * 4, cudaMemcpyDeviceToDevice, stream_));
                    ck(cudaMemcpyAsync(S.rb_g[L].p, g1_.as<float>() + size_t(i) * d, size_t(c) * d * 4, cudaMemcpyDeviceToDevice, stream_));
                    ck(cudaMemcpyAsync(S.rb_beta[L].p, beta_.as<float>() + size_t(i) * heads_, size_t(c) * heads_ * 4, cudaMemcpyDeviceToDevice,
                                       stream_));
                }
                tqllm_cuda::glm_kda_recur(cvi, cvi + d, cvi + 2 * d, g1_.as<float>() + size_t(i) * d, beta_.as<float>() + size_t(i) * heads_,
                                          S.state[size_t(l)].as<float>(), nullptr, o_.as<float>() + size_t(i) * d, heads_, kda_dim_, stream_, c, 3 * d);
                i += c;
            }
        else tqllm_cuda::glm_kda_recur(cv, cv + d, cv + 2 * d, g1_.as<float>(), beta_.as<float>(), Y.state, nullptr,
                                       o_.as<float>(), heads_, kda_dim_, stream_, n, 3 * d);
        dump("kda_scan_out", l, o_.as<float>(), size_t(n) * d);
        tqllm_cuda::common::gather_cols(fgb, fg, fdim_, gdim_, n, og_.as<float>(), stream_);     // g_a -> og_ scratch
        mv(Y.g_b, og_.as<float>(), g2_.as<float>(), n);
        dump("kda_g2", l, g2_.as<float>(), size_t(n) * d);
        tqllm_cuda::glm_kda_out(o_.as<float>(), g2_.as<float>(), Y.o_norm, og_.as<float>(), nullptr, heads_, kda_dim_, rms_eps_,
                                stream_, n);
        dump("kda_gated", l, og_.as<float>(), size_t(n) * d);
        mv(Y.wo, og_.as<float>(), fo_.as<float>(), n);
        dump("kda_out", l, fo_.as<float>(), size_t(n) * H_);
    }

    // one row per cached position of this MLA layer, from the shared latent cache
    __half * latent(int l, int s) const { return static_cast<__half *>(slot_[size_t(s)].lat->base(L_[size_t(l)].lat, true)); }
    __half * latent(int l) const { return latent(l, cur_); }
    // batched slots (spec_step): per row its slot and position (null outside forward_rows); a slot's rows are contiguous
    const int * rows_slot_ = nullptr;
    const uint32_t * rows_pos_ = nullptr;
    int seg_len(int i, int n) const {
        int c = 1;
        while (i + c < n && rows_slot_[i + c] == rows_slot_[i]) ++c;
        return c;
    }
    // before a batched step with drafted blocks: each such slot's conv history and state (the replay's starting point)
    void snapshot_slots(const int * ids, int n) {
        const int d = heads_ * kda_dim_;
        for (int i = 0; i < n;) {
            int c = 1;
            while (i + c < n && ids[i + c] == ids[i]) ++c;
            if (c > 1) {
                auto & S = slot_[size_t(ids[i])];
                auto keep = [](Buf & b, size_t floats) { if (b.bytes < floats * sizeof(float)) b = Buf(floats * sizeof(float)); };
                for (auto * v : {&S.rb_hist0, &S.rb_state0, &S.rb_qkv, &S.rb_conv, &S.rb_g, &S.rb_beta}) v->resize(L_.size());
                for (size_t l = 0; l < L_.size(); ++l) {
                    if (!L_[l].recurrent) continue;
                    keep(S.rb_hist0[l], size_t(3) * (conv_ - 1) * d); keep(S.rb_state0[l], size_t(heads_) * kda_dim_ * kda_dim_);
                    keep(S.rb_qkv[l], size_t(chunk_) * 3 * d); keep(S.rb_conv[l], size_t(chunk_) * 3 * d);
                    keep(S.rb_g[l], size_t(chunk_) * d); keep(S.rb_beta[l], size_t(chunk_) * heads_);
                    ck(cudaMemcpyAsync(S.rb_hist0[l].p, S.hist[l].p, size_t(3) * (conv_ - 1) * d * 4, cudaMemcpyDeviceToDevice, stream_));
                    ck(cudaMemcpyAsync(S.rb_state0[l].p, S.state[l].p, size_t(heads_) * kda_dim_ * kda_dim_ * 4, cudaMemcpyDeviceToDevice, stream_));
                }
                keep(rb_out_, size_t(chunk_) * d);
            }
            i += c;
        }
    }
    // keep the first k of the nver rows slot s verified in the last batched step (commit() for a slot that is not bound)
    void commit_slot(int s, int k, int nver) {
        if (k == nver) return;
        if (k < 1 || k > nver) throw std::runtime_error("glm5next: commit_slot outside the block");
        mirror(kOpCommitSlot, nver, s, k);
        const int d = heads_ * kda_dim_;
        auto & S = slot_[size_t(s)];
        for (size_t l = 0; l < L_.size(); ++l) {
            if (!L_[l].recurrent) continue;
            tqllm_cuda::glm_kda_recur(S.rb_conv[l].as<float>(), S.rb_conv[l].as<float>() + d, S.rb_conv[l].as<float>() + 2 * d,
                                      S.rb_g[l].as<float>(), S.rb_beta[l].as<float>(), S.rb_state0[l].as<float>(), S.state[l].as<float>(),
                                      rb_out_.as<float>(), heads_, kda_dim_, stream_, k, 3 * d);
            tqllm_cuda::glm_kda_hist_rollback(S.rb_hist0[l].as<float>(), S.rb_qkv[l].as<float>(), S.hist[l].as<float>(), d, conv_, k,
                                              stream_, 3 * d, d);
        }
    }

    // the sequence-bound part of an MLA layer, one row per slot: the latent row into its slot's cache, the indexer cache,
    // the attention over that slot's positions (n = 1 calls, as each slot's own step)
    void mla_rows(Layer & Y, int l, int n, float scale) {
        const int D = idx_dim_, stride = index_topk_ + kpool_ - 1, R = kv_lora_;
        bool sparse = false;
        for (int i = 0; i < n; ++i) sparse = sparse || (Y.idx_k.rows && rows_pos_[i] + 1 > uint32_t(index_topk_));
        if (sparse) {
            mv(Y.idx_q, qr_.as<float>(), dsa_q_.as<float>(), n);
            mv(Y.idx_w, xn_.as<float>(), dsa_w_.as<float>(), n);
        }
        for (int i = 0; i < n; ++i) {
            auto & sl = slot_[size_t(rows_slot_[i])];
            __half * cache = latent(l, rows_slot_[i]);
            const int * dp = d_rows_pos_.as<int>() + i;
            const size_t qa = size_t(i) * heads_ * R;
            tqllm_cuda::glm_copy_rows_at(lat_stage_.as<float>() + size_t(i) * R, cache, R, 1, dp, stream_);
            if (Y.idx_k.rows)
                tqllm_cuda::glm_dsa_store(dsa_k_.as<float>() + size_t(i) * D, dsa_g_.as<float>() + size_t(i) * D, Y.idx_ln_w, Y.idx_ln_b,
                                          sl.idx_kg[size_t(l)].as<__half>(), Y.idx_ape, sl.idx_pool[size_t(l)].as<float>(), idx_dim_, kpool_,
                                          ln_eps_, 1, dp, 0, dsa_ring(), stream_);
            if (Y.idx_k.rows && rows_pos_[i] + 1 > uint32_t(index_topk_)) {
                tqllm_cuda::glm_dsa_select(dsa_q_.as<float>() + size_t(i) * idx_heads_ * D, dsa_w_.as<float>() + size_t(i) * idx_heads_,
                                           sl.idx_pool[size_t(l)].as<float>(), D, kpool_, index_topk_ / kpool_, 1, int(rows_pos_[i]), dsa_scr_.p,
                                           dsa_scr_bytes_, dsa_cells_.as<int>() + size_t(i) * stride, dsa_count_.as<int>() + i, stride, stream_);
                tqllm_cuda::glm_mla_attn_sparse(qabs_.as<float>() + qa, cache, kvh_.as<float>() + qa, heads_, R, dsa_cells_.as<int>() + size_t(i) * stride,
                                                dsa_count_.as<int>() + i, stride, scale, 1, stream_);
            } else {
                const uint32_t bound = Y.idx_k.rows ? std::min(context_, uint32_t(index_topk_)) : context_;
                tqllm_cuda::glm_mla_attn(qabs_.as<float>() + qa, cache, kvh_.as<float>() + qa, heads_, R, int(bound), scale, stream_, 1, dp);
            }
        }
    }

    void mla(Layer & Y, int l, uint32_t pos, int n) {
        const float * xn = xn_.as<float>();
        mv(Y.q_a, xn, qr_.as<float>(), n);
        tqllm_cuda::common::rmsnorm(qr_.as<float>(), Y.q_a_norm, qr_.as<float>(), nullptr, q_lora_, rms_eps_, stream_, n);
        dump("q_resid", l, qr_.as<float>(), size_t(n) * q_lora_);
        mv(Y.q_b, qr_.as<float>(), q_.as<float>(), n);
        // new latents go to cache rows *d_pos_ .. + n - 1 (the position lives on the device so a graph can replay this)
        float * lat = lat_stage_.as<float>();
        mv(Y.kv_a, xn, lat, n);
        tqllm_cuda::common::rmsnorm(lat, Y.kv_a_norm, lat, nullptr, kv_lora_, rms_eps_, stream_, n);
        dump("kv_cmpr", l, lat, size_t(n) * kv_lora_);
        const float scale = 1.f / std::sqrt(float(dk_));
        if (rows_slot_) {
            tqllm_cuda::glm_mla_qabs(q_.as<float>(), Y.kb, qabs_.as<float>(), heads_, kv_lora_, dk_, stream_, n);
            if (Y.idx_k.rows) {
                mv(Y.idx_k, xn, dsa_k_.as<float>(), n);
                mv(Y.idx_g, xn, dsa_g_.as<float>(), n);
            }
            mla_rows(Y, l, n, scale);
            tqllm_cuda::glm_mla_vb(kvh_.as<float>(), Y.vb, att_.as<float>(), nullptr, heads_, kv_lora_, dv_, stream_, n);
            mv(Y.wo, att_.as<float>(), fo_.as<float>(), n);
            return;
        }
        __half * cache = latent(l);
        tqllm_cuda::glm_copy_rows_at(lat, cache, kv_lora_, n, d_pos_.as<int>(), stream_);
        tqllm_cuda::glm_mla_qabs(q_.as<float>(), Y.kb, qabs_.as<float>(), heads_, kv_lora_, dk_, stream_, n);
        if (Y.idx_k.rows) {  // indexer key | gate rows and the pools these tokens complete (positions on the device: graphs)
            mv(Y.idx_k, xn, dsa_k_.as<float>(), n);
            mv(Y.idx_g, xn, dsa_g_.as<float>(), n);
            tqllm_cuda::glm_dsa_store(dsa_k_.as<float>(), dsa_g_.as<float>(), Y.idx_ln_w, Y.idx_ln_b, Y.idx_kg, Y.idx_ape,
                                      Y.idx_pool, idx_dim_, kpool_, ln_eps_, n, d_pos_.as<int>(), 0, dsa_ring(), stream_);
        }
        if (Y.idx_k.rows && pos + uint32_t(n) > uint32_t(index_topk_)) {  // past index_topk_ positions: the indexer's cells
            mv(Y.idx_q, qr_.as<float>(), dsa_q_.as<float>(), n);
            mv(Y.idx_w, xn, dsa_w_.as<float>(), n);
            const int D = idx_dim_, stride = index_topk_ + kpool_ - 1;
            for (int t0 = 0; t0 < n; t0 += kDsaGroup) {
                const int nt = std::min(kDsaGroup, n - t0);
                tqllm_cuda::glm_dsa_select(dsa_q_.as<float>() + size_t(t0) * idx_heads_ * D, dsa_w_.as<float>() + size_t(t0) * idx_heads_,
                                           Y.idx_pool, D, kpool_, index_topk_ / kpool_, nt, int(pos) + t0, dsa_scr_.p,
                                           dsa_scr_bytes_, dsa_cells_.as<int>() + size_t(t0) * stride, dsa_count_.as<int>() + t0, stride,
                                           stream_);
            }
            tqllm_cuda::glm_mla_attn_sparse(qabs_.as<float>(), cache, kvh_.as<float>(), heads_, kv_lora_, dsa_cells_.as<int>(),
                                            dsa_count_.as<int>(), stride, scale, n, stream_);
        } else {
            // dense: every position before the token (the decode graph's bound is index_topk_ when the file has an indexer:
            // the graph only runs below it)
            const uint32_t bound = Y.idx_k.rows ? std::min(context_, uint32_t(index_topk_)) : context_;
            tqllm_cuda::glm_mla_attn(qabs_.as<float>(), cache, kvh_.as<float>(), heads_, kv_lora_,
                                     int(n == 1 ? bound : pos + 1), scale, stream_, n, n == 1 ? d_pos_.as<int>() : nullptr);
        }
        (void) pos;
        tqllm_cuda::glm_mla_vb(kvh_.as<float>(), Y.vb, att_.as<float>(), nullptr, heads_, kv_lora_, dv_, stream_, n);
        dump("kqv_out", l, att_.as<float>(), size_t(n) * heads_ * dv_);
        mv(Y.wo, att_.as<float>(), fo_.as<float>(), n);
        dump("attn_out", l, fo_.as<float>(), size_t(n) * H_);
    }

    // SwiGLU FFN; x FP32 [n][cols], result FP32 into `out` [n][dn.rows]
    void ffn(const M & g, const M & u, const M & dn, const float * x, float limit, float * out, int n) {
        float * a = o_.as<float>(), * b = og_.as<float>();  // free here: [n][d] >= [n][ff]
        mv(g, x, a, n);
        mv(u, x, b, n);
        tqllm_cuda::glm_swiglu_f32(a, b, act_.as<__half>(), g.rows * n, limit, stream_);
        if (dn.f32) throw std::runtime_error("glm5next: FFN down matrix without a weight format");
        if (n > dn.m.fmt->max_matvec_cols()) { gemm_h(dn, act_.as<__half>(), out, n); return; }
        if (dn.f32_out != 0) {
            try { dn.m.fmt->matvec_f32(dn.m, act_.as<__half>(), out, n, stream_); dn.f32_out = 1; return; }
            catch (const std::runtime_error &) { if (dn.f32_out == 1) throw; dn.f32_out = 0; }
        }
        dn.m.fmt->matvec(dn.m, act_.as<__half>(), bfa_.as<bf16>(), n, stream_);
        tqllm_cuda::common::bf16_to_f32(bfa_.as<bf16>(), out, dn.rows * n, stream_);
    }

    // the whole expert stack of the layer on the device (TQLLM_GLM_EXPERT_SLOTS unset)
    void moe_stack(Layer & Y, int n) {
        const float * xn = xn_.as<float>();
        __half * xh = xh_.as<__half>();
        tqllm_cuda::common::f32_to_half(xn, xh, H_ * n, stream_);
        mv(Y.router, xn, logits_.as<float>(), n);  // scratch: the head overwrites it later
        tqllm_cuda::moe_common::route(logits_.as<float>(), Y.probs_bias, d_ids_.as<int>(), d_w_.as<float>(), experts_, topk_, w_norm_,
                              w_scale_, stream_, n);
        const int fe = Y.e_gate.rows / experts_;
        if (n > chunk_) { moe_grouped(Y, n, fe); return; }
        if (n > 1 && n * topk_ <= 1024 && Y.e_gate.fmt->has_expert_dedup() && Y.e_up.fmt->has_expert_dedup() && Y.e_down.fmt->has_expert_dedup()) {
            moe_dedup(Y, n, fe);
            return;
        }
        bool done = false;
        if (Y.e_gate.fmt == Y.e_up.fmt && Y.paired != 0) {  // one launch for gate and up (same kernel per row)
            try {
                Y.e_gate.fmt->expert_matvec2(Y.e_gate, Y.e_up, xh, ye_g_.as<bf16>(), ye_u_.as<bf16>(), fe, d_ids_.as<int>(), n,
                                             topk_, stream_);
                Y.paired = 1;
                done = true;
            } catch (const std::runtime_error &) {
                if (Y.paired == 1) throw;
                Y.paired = 0;
            }
        }
        if (!done) {
            Y.e_gate.fmt->expert_matvec(Y.e_gate, xh, ye_g_.as<bf16>(), fe, d_ids_.as<int>(), n, topk_, false, stream_);
            Y.e_up.fmt->expert_matvec(Y.e_up, xh, ye_u_.as<bf16>(), fe, d_ids_.as<int>(), n, topk_, false, stream_);
        }
        tqllm_cuda::glm_swiglu(ye_g_.as<bf16>(), ye_u_.as<bf16>(), act_.as<__half>(), n * topk_ * fe, Y.clamp_exp, stream_);
        Y.e_down.fmt->expert_matvec(Y.e_down, act_.as<__half>(), yd_.as<bf16>(), H_, d_ids_.as<int>(), n, topk_, true, stream_);
        ffn(Y.sh_gate, Y.sh_up, Y.sh_down, xn, Y.clamp_sh, sh_.as<float>(), n);
        tqllm_cuda::moe_common::moe_sum(yd_.as<bf16>(), d_w_.as<float>(), sh_.as<float>(), fo_.as<float>(), topk_, H_, stream_, n);
    }

    // a verify block: one read of each routed expert for all the block's rows that route to it (dedup kernels: per row the
    // same k split and reduction as expert_matvec, so a block row equals the single step's row bit for bit)
    void moe_dedup(Layer & Y, int n, int fe) {
        const int A = n * topk_;
        int * gu = dedup_gu_.as<int>(), * dn = dedup_dn_.as<int>();
        tqllm_cuda::moe_dedup_maps(d_ids_.as<int>(), slot_iota_.as<int>(), A, topk_, d_slots_.as<int>(), gu, dn, A, stream_);
        const __half * xh = xh_.as<__half>();
        if (Y.e_gate.fmt == Y.e_up.fmt) Y.e_gate.fmt->expert_matvec_dedup2(Y.e_gate, Y.e_up, xh, ye_g_.as<bf16>(), ye_u_.as<bf16>(), fe, gu, A, stream_);
        else {
            Y.e_gate.fmt->expert_matvec_dedup(Y.e_gate, xh, ye_g_.as<bf16>(), fe, gu, A, stream_);
            Y.e_up.fmt->expert_matvec_dedup(Y.e_up, xh, ye_u_.as<bf16>(), fe, gu, A, stream_);
        }
        tqllm_cuda::glm_swiglu(ye_g_.as<bf16>(), ye_u_.as<bf16>(), act_.as<__half>(), A * fe, Y.clamp_exp, stream_);
        Y.e_down.fmt->expert_matvec_dedup(Y.e_down, act_.as<__half>(), yd_.as<bf16>(), H_, dn, A, stream_);
        ffn(Y.sh_gate, Y.sh_up, Y.sh_down, xn_.as<float>(), Y.clamp_sh, sh_.as<float>(), n);
        tqllm_cuda::moe_common::moe_sum(yd_.as<bf16>(), d_w_.as<float>(), sh_.as<float>(), fo_.as<float>(), topk_, H_, stream_, n);
    }

    // a prompt chunk: tokens grouped by routed expert, each expert's rows read once for all its tokens (int8 tensor-core
    // GEMM on the GGUF blocks, MiniMax's moe_grouped); the per-assignment layout [n * topk][rows] of expert_matvec
    void moe_grouped(Layer & Y, int n, int fe) {
        const int A = n * topk_;
        const int * counts = moe_counts_.as<int>(), * groups = moe_groups_.as<int>();
        tqllm_cuda::moe_group(d_ids_.as<int>(), moe_counts_.as<int>(), moe_groups_.as<int>(), experts_, n, topk_, stream_);
        const int ig = Y.e_gate.fmt->gemm_f32_id(), iu = Y.e_up.fmt->gemm_f32_id(), id = Y.e_down.fmt->gemm_f32_id();
        std::vector<int> ch(static_cast<size_t>(experts_));
        ck(cudaMemcpyAsync(ch.data(), moe_counts_.p, ch.size() * sizeof(int), cudaMemcpyDeviceToHost, stream_));
        ck(cudaStreamSynchronize(stream_));
        const int tcap = tqllm_cuda::mmq_max_tiles(n, experts_);
        auto mmq = [&](const Mat & m, int fid, int rows, const void * yq, int ny, int div, bf16 * y) {
            if (!tqllm_cuda::mmq_expert_gemm(fid, static_cast<const uint8_t *>(m.p), m.aux, false, rows, m.cols, counts, ch.data(), groups,
                                             n, experts_, div, yq, ny, y, mq_tiles_.as<int2>(), tcap, stream_, nullptr, nullptr))
                throw std::runtime_error(std::string("glm5next: MMQ expert GEMM refused ") + m.fmt->name());
        };
        // a projection takes MMQ when its format has it, else the format's own grouped expert GEMM (K4: Q4_K layers)
        auto run_proj = [&](const Mat & m, int fid, int rows, const __half * x, int nx, bool per_slot, bf16 * y, void * yq, bool & quantised) {
            if (tqllm_cuda::mmq_supports(fid, m.cols)) {
                if (!quantised) { tqllm_cuda::mmq_quantize_act(x, nx, m.cols, yq, stream_, tqllm_cuda::mmq_act_layout(fid)); quantised = true; }
                mmq(m, fid, rows, yq, nx, per_slot ? 1 : topk_, y);
                return;
            }
            if (!m.fmt->expert_gemm(m, x, y, rows, counts, groups, n, experts_, topk_, per_slot, stream_))
                throw std::runtime_error(std::string("glm5next: no grouped expert GEMM for ") + m.fmt->name());
        };
        bool qx = false, qa = false;
        run_proj(Y.e_gate, ig, fe, xh_.as<__half>(), n, false, ye_g_.as<bf16>(), mq_x_.p, qx);
        if (iu != ig) qx = false;
        run_proj(Y.e_up, iu, fe, xh_.as<__half>(), n, false, ye_u_.as<bf16>(), mq_x_.p, qx);
        tqllm_cuda::glm_swiglu(ye_g_.as<bf16>(), ye_u_.as<bf16>(), act_.as<__half>(), A * fe, Y.clamp_exp, stream_);
        run_proj(Y.e_down, id, H_, act_.as<__half>(), A, true, yd_.as<bf16>(), mq_a_.p, qa);
        ffn(Y.sh_gate, Y.sh_up, Y.sh_down, xn_.as<float>(), Y.clamp_sh, sh_.as<float>(), n);
        tqllm_cuda::moe_common::moe_sum(yd_.as<bf16>(), d_w_.as<float>(), sh_.as<float>(), fo_.as<float>(), topk_, H_, stream_, n);
    }

    // TQLLM_GLM_EXPERT_SLOTS: the routed ids go to the host, prepare() loads what the layer's bank lacks, and the grouped
    // expert kernels run on the bank's slot ids (the same rows, another index). A chunk that routes past the slots runs in
    // waves, each expert loaded once per wave; the output is the same token either way.
    void moe_bank(Layer & Y, int l, int n) {
        const float * xn = xn_.as<float>();
        __half * xh = xh_.as<__half>();
        tqllm_cuda::common::f32_to_half(xn, xh, H_ * n, stream_);
        mv(Y.router, xn, logits_.as<float>(), n);  // scratch: the head overwrites it later
        tqllm_cuda::moe_common::route(logits_.as<float>(), Y.probs_bias, d_ids_.as<int>(), d_w_.as<float>(), experts_, topk_, w_norm_,
                              w_scale_, stream_, n);
        std::vector<int> routed(size_t(n) * topk_);
        ck(cudaMemcpyAsync(routed.data(), d_ids_.p, routed.size() * sizeof(int), cudaMemcpyDeviceToHost, stream_));
        ck(cudaStreamSynchronize(stream_));
        // what this layer's routing reaches is the plan's per-layer spread, and the last token's experts are the hint for
        // what the next token will want. Placement only: the tokens do not change.
        auto & seen = seen_[size_t(l)];
        for (int id : routed) seen[size_t(id)] = 1;
        int reached = 0;
        for (uint8_t s : seen) reached += s ? 1 : 0;
        spread_[size_t(l)] = double(reached);
        // the hint: what this layer's last tokens routed. The cache skips the ones still in the bank, so the copies it
        // takes are the ones it dropped in between - those overlap this layer's attention on the next call.
        auto & hist = pf_hist_[size_t(l)];
        hist.insert(hist.end(), routed.end() - size_t(std::min(n, kPfHistory)) * topk_, routed.end());
        if (hist.size() > size_t(kPfHistory) * size_t(topk_))
            hist.erase(hist.begin(), hist.begin() + long(hist.size() - size_t(kPfHistory) * topk_));
        if (cpu_pool_ && n <= kCpuMissTokens && bank_->bank_ready(l)) { moe_cpu_split(Y, l, n, routed); return; }
        const int fe = expert_ff_;
        for (const auto & wv : stacked_expert_waves(routed, topk_, bank_->slots(l))) {
            const auto slot = bank_->prepare(l, wv.ids);
            bank_->wait_misses();  // split mode: the misses of this wave land on the copy stream
            std::vector<int> where(size_t(experts_), -1), phys;
            for (size_t i = 0; i < wv.ids.size(); ++i) where[size_t(wv.ids[i])] = slot[i];
            phys.reserve(size_t(wv.tokens) * topk_);
            for (int a = wv.first * topk_; a < (wv.first + wv.tokens) * topk_; ++a) phys.push_back(where[size_t(routed[size_t(a)])]);
            ck(cudaMemcpyAsync(d_slots_.p, phys.data(), phys.size() * sizeof(int), cudaMemcpyHostToDevice, stream_));
            const size_t off = size_t(wv.first) * topk_;
            const Mat g = bank_->gate(), u = bank_->up(), dn = bank_->down();
            const __half * xw = xh + size_t(wv.first) * H_;
            bf16 * gw = ye_g_.as<bf16>() + off * fe, * uw = ye_u_.as<bf16>() + off * fe;
            bool done = false;
            if (g.fmt == u.fmt && Y.paired != 0) {
                try {
                    g.fmt->expert_matvec2(g, u, xw, gw, uw, fe, d_slots_.as<int>(), wv.tokens, topk_, stream_);
                    Y.paired = 1;
                    done = true;
                } catch (const std::runtime_error &) {
                    if (Y.paired == 1) throw;
                    Y.paired = 0;
                }
            }
            if (!done) {
                g.fmt->expert_matvec(g, xw, gw, fe, d_slots_.as<int>(), wv.tokens, topk_, false, stream_);
                u.fmt->expert_matvec(u, xw, uw, fe, d_slots_.as<int>(), wv.tokens, topk_, false, stream_);
            }
            tqllm_cuda::glm_swiglu(gw, uw, act_.as<__half>() + off * fe, wv.tokens * topk_ * fe, Y.clamp_exp, stream_);
            dn.fmt->expert_matvec(dn, act_.as<__half>() + off * fe, yd_.as<bf16>() + off * H_, H_, d_slots_.as<int>(),
                                  wv.tokens, topk_, true, stream_);
        }
        ffn(Y.sh_gate, Y.sh_up, Y.sh_down, xn, Y.clamp_sh, sh_.as<float>(), n);
        tqllm_cuda::moe_common::moe_sum(yd_.as<bf16>(), d_w_.as<float>(), sh_.as<float>(), fo_.as<float>(), topk_, H_, stream_, n);
    }

    static constexpr int kCpuMissTokens = 16;  // decode and verify blocks; prompts keep the bank path
    // Decode split: rows whose expert sits in the layer's bank run on the GPU; the others run on the CPU from the mapped
    // GGUF bytes and overwrite their (placeholder) GPU rows before the weighted sum. The bank is not changed.
    void moe_cpu_split(Layer & Y, int l, int n, const std::vector<int> & routed) {
        const int fe = expert_ff_, A = n * topk_;
        auto now = [] { return std::chrono::steady_clock::now(); };
        auto sec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
        const auto t0 = now();
        const auto st = bank_->bank_state(l);
        std::vector<int> slot_of(size_t(experts_), -1), phys(static_cast<size_t>(A)), miss;
        for (size_t s = 0; s < st.ids.size(); ++s) if (st.ids[s] >= 0 && st.ids[s] < experts_) slot_of[size_t(st.ids[s])] = int(s);
        for (int a = 0; a < A; ++a) {
            const int s = slot_of[size_t(routed[size_t(a)])];
            phys[size_t(a)] = s >= 0 ? s : 0;  // a miss computes slot 0 on the GPU; its row is overwritten below
            if (s < 0) miss.push_back(a);
        }
        cpu_hits_ += uint64_t(A) - miss.size(), cpu_misses_ += miss.size(), ++cpu_calls_;
        const auto t1 = now();
        if (!miss.empty()) {  // the layer input, for the CPU (the stream is idle: the routed ids were just read)
            h_xn_.resize(size_t(n) * H_);
            ck(cudaMemcpy(h_xn_.data(), xn_.p, h_xn_.size() * sizeof(float), cudaMemcpyDeviceToHost));
        }
        const auto t2 = now();
        t_state_ += sec(t0, t1), t_d2h_ += sec(t1, t2);
        ck(cudaMemcpyAsync(d_slots_.p, phys.data(), phys.size() * sizeof(int), cudaMemcpyHostToDevice, stream_));
        const Mat g = bank_->bank_mat(l, 0), u = bank_->bank_mat(l, 1), dn = bank_->bank_mat(l, 2);
        bf16 * gw = ye_g_.as<bf16>(), * uw = ye_u_.as<bf16>();
        if (g.fmt == u.fmt && Y.paired == 1) g.fmt->expert_matvec2(g, u, xh_.as<__half>(), gw, uw, fe, d_slots_.as<int>(), n, topk_, stream_);
        else {
            g.fmt->expert_matvec(g, xh_.as<__half>(), gw, fe, d_slots_.as<int>(), n, topk_, false, stream_);
            u.fmt->expert_matvec(u, xh_.as<__half>(), uw, fe, d_slots_.as<int>(), n, topk_, false, stream_);
        }
        tqllm_cuda::glm_swiglu(gw, uw, act_.as<__half>(), A * fe, Y.clamp_exp, stream_);
        dn.fmt->expert_matvec(dn, act_.as<__half>(), yd_.as<bf16>(), H_, d_slots_.as<int>(), n, topk_, true, stream_);
        if (!miss.empty()) cpu_experts(Y, l, routed, miss);
        t_cpu_ += sec(t2, now());
        ffn(Y.sh_gate, Y.sh_up, Y.sh_down, xn_.as<float>(), Y.clamp_sh, sh_.as<float>(), n);
        tqllm_cuda::moe_common::moe_sum(yd_.as<bf16>(), d_w_.as<float>(), sh_.as<float>(), fo_.as<float>(), topk_, H_, stream_, n);
    }
    // the missed rows on the CPU (gate / up, SwiGLU, down in row chunks over the pool), then into yd_ on the stream
    void cpu_experts(const Layer & Y, int l, const std::vector<int> & routed, const std::vector<int> & miss) {
        const int fe = expert_ff_, M = int(miss.size()), kGU = 256, kD = 512;
        std::vector<std::array<ExpertPayload, 3>> pay;
        pay.reserve(miss.size());
        for (int a : miss) pay.push_back(expert_payload(l, routed[size_t(a)]));
        std::vector<tqllm::cpu::Xq> xq(size_t(routed.size() / topk_));
        std::vector<char> have(xq.size(), 0);
        for (int a : miss) {
            const int t = a / topk_;
            if (!have[size_t(t)]) tqllm::cpu::quantize_x(h_xn_.data() + size_t(t) * H_, H_, xq[size_t(t)]), have[size_t(t)] = 1;
        }
        h_gu_.resize(size_t(M) * 2 * fe);
        const int cg = (fe + kGU - 1) / kGU;
        cpu_pool_->run(M * 2 * cg, [&](int task) {  // gate (p = 0) and up (p = 1) row chunks
            const int m = task / (2 * cg), p = (task / cg) % 2, r0 = (task % cg) * kGU, r1 = std::min(fe, r0 + kGU);
            const auto & w = pay[size_t(m)][size_t(p)];
            tqllm::cpu::kq_matvec(w.type, reinterpret_cast<const uint8_t *>(w.bytes.data), H_, xq[size_t(miss[size_t(m)] / topk_)],
                                  r0, r1, h_gu_.data() + (size_t(m) * 2 + size_t(p)) * fe + r0);
        });
        std::vector<tqllm::cpu::Xq> aq(static_cast<size_t>(M));
        std::vector<float> act(static_cast<size_t>(fe));
        const float lim = Y.clamp_exp;
        for (int m = 0; m < M; ++m) {  // SwiGLU as glm_swiglu: gate clamped from above, up both ways
            const float * gg = h_gu_.data() + size_t(m) * 2 * fe, * uu = gg + fe;
            for (int i = 0; i < fe; ++i) {
                float a = gg[i], b = uu[i];
                if (lim > 1e-6f) a = std::min(a, lim), b = std::min(std::max(b, -lim), lim);
                act[size_t(i)] = a / (1.f + std::exp(-a)) * b;
            }
            tqllm::cpu::quantize_x(act.data(), fe, aq[size_t(m)]);
        }
        h_y_.resize(size_t(M) * H_);
        const int cd = (H_ + kD - 1) / kD;
        cpu_pool_->run(M * cd, [&](int task) {
            const int m = task / cd, r0 = (task % cd) * kD, r1 = std::min(H_, r0 + kD);
            const auto & w = pay[size_t(m)][2];
            tqllm::cpu::kq_matvec(w.type, reinterpret_cast<const uint8_t *>(w.bytes.data), fe, aq[size_t(m)], r0, r1,
                                  h_y_.data() + size_t(m) * H_ + r0);
        });
        const size_t need = size_t(M) * H_ * sizeof(bf16);
        const auto tj = std::chrono::steady_clock::now();
        ck(cudaStreamSynchronize(stream_));  // the previous layer's copies out of h_out_ are done; this layer's GPU rows too
        t_join_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tj).count();
        if (!h_out_ || h_out_cap_ < need) {
            void * p = nullptr;
            ck(cudaHostAlloc(&p, need, cudaHostAllocDefault));
            h_out_.reset(p), h_out_cap_ = need;
        }
        auto * ob = static_cast<bf16 *>(h_out_.get());
        for (size_t i = 0; i < size_t(M) * H_; ++i) ob[i] = __float2bfloat16(h_y_[i]);
        for (int m = 0; m < M; ++m)
            ck(cudaMemcpyAsync(yd_.as<bf16>() + size_t(miss[size_t(m)]) * H_, ob + size_t(m) * H_, size_t(H_) * sizeof(bf16),
                               cudaMemcpyHostToDevice, stream_));
    }

    // tokens [n] at positions pos .. pos + n - 1; next[i] = argmax after token i (null: no argmax)
    // a prompt (n > chunk_, not inside a verify block) runs in chunks of pchunk_ tokens and returns next[] for its last
    // position only (the others ~0u); a verify block gets every row's argmax
    void run(const uint32_t * tokens, int n, uint32_t pos, uint32_t * next) {
        const int step = n > chunk_ && !in_block_ ? pchunk_ : chunk_;
        if (step > chunk_ && next) std::fill(next, next + n, ~0u);
        for (int i = 0; i < n; i += step) {
            const int c = std::min(step, n - i);
            forward(tokens + i, c, pos + uint32_t(i));
            // committed rows go to the drafter now; a drafting block's rows wait for commit() (spec_advance)
            if (drafter_ && !in_block_) { capture_feats(c); drafter_->inject(featbf_.as<bf16>(), c, pos + uint32_t(i)); }
            if (!next) continue;
            const int rows = last_rows_;
            tqllm_cuda::common::argmax_rows(logits_.as<float>(), vocab_, rows, d_arg_.as<int>(), stream_);
            std::vector<int> ids(static_cast<size_t>(rows));
            ck(cudaMemcpyAsync(ids.data(), d_arg_.p, size_t(rows) * sizeof(int), cudaMemcpyDeviceToHost, stream_));
            ck(cudaStreamSynchronize(stream_));
            for (int j = 0; j < rows; ++j) next[i + c - rows + j] = uint32_t(ids[size_t(j)]);
        }
        // a prompt (not a decode step) just ran: its routing says which layers reach further, and the bytes follow it
        if (n > 1) replan_banks();
    }

    void forward(const uint32_t * tokens, int n, uint32_t pos) {
        if (pos + uint32_t(n) > context_) throw std::runtime_error("glm5next: position beyond the context");
        if (pos == 0 && !in_block_) reset();  // begin_block() reset before snapshotting for a block at position 0
        const auto & et = tensor("token_embd.weight");
        uint64_t el = 0, by = 0;
        gguf_block_layout(et.type, el, by);
        for (int t = 0; t < n; ++t) {
            if (int(tokens[t]) >= vocab_) throw std::runtime_error("glm5next: token id beyond the vocabulary");
            float * r = h_embed_ + size_t(t) * 4 * H_;
            dequantize_host(et.type, bytes("token_embd.weight").data + size_t(tokens[t]) * (uint64_t(H_) / el * by), r, H_);
            for (int i = 1; i < 4; ++i) std::copy(r, r + H_, r + size_t(i) * H_);
        }
        ck(cudaStreamSynchronize(stream_));  // h_embed_ / h_pos_ are reused: the previous step's copies are done
        ck(cudaMemcpyAsync(S_.p, h_embed_, size_t(n) * 4 * H_ * sizeof(float), cudaMemcpyHostToDevice, stream_));
        *h_pos_ = int(pos);
        ck(cudaMemcpyAsync(d_pos_.p, h_pos_, sizeof(int), cudaMemcpyHostToDevice, stream_));
        // a block being recorded runs its chunks (including a trailing chunk of one token) through the same code, so the
        // captured single-token graph is not an option inside one
        if (n == 1 && use_graph_ && !in_block_ && (!dsa_ || pos + 1 <= uint32_t(index_topk_))) {
            // One graph per slot (holds that slot's state pointers); body() guards S_/S2_ against mid-layer throws.
            auto run_body = [&] { body(1, pos); };
            graph_runner_.run(stream_, cur_, uint64_t(0), run_body, run_body);
            last_rows_ = 1;
            feat_rows_ = 1;
            return;
        }
        body(n, pos);
        if (in_block_) rec_off_ += n;
    }

    // spec_step: row i = token tok[i] of slot ids[i] at position pos[i]; next[i] = its argmax
    void forward_rows(const uint32_t * tok, const int * ids, const uint32_t * pos, int n, uint32_t * next, bool inject = true) {
        const auto & et = tensor("token_embd.weight");
        uint64_t el = 0, by = 0;
        gguf_block_layout(et.type, el, by);
        for (int t = 0; t < n; ++t) {
            if (int(tok[t]) >= vocab_) throw std::runtime_error("glm5next: token id beyond the vocabulary");
            if (pos[t] + 1 > context_) throw std::runtime_error("glm5next: position beyond the context");
            float * r = h_embed_ + size_t(t) * 4 * H_;
            dequantize_host(et.type, bytes("token_embd.weight").data + size_t(tok[t]) * (uint64_t(H_) / el * by), r, H_);
            for (int i = 1; i < 4; ++i) std::copy(r, r + H_, r + size_t(i) * H_);
        }
        std::vector<int> hp(pos, pos + n);
        if (tp_ && R_ == 0) {
            std::vector<uint32_t> payload(pos, pos + n);
            for (int i = 0; i < n; ++i) payload.push_back(uint32_t(ids[i]));
            mirror(kOpRows, n, 0, 0, tok, payload.data(), 2 * n);
        }
        ck(cudaStreamSynchronize(stream_));
        snapshot_slots(ids, n);
        ck(cudaMemcpyAsync(S_.p, h_embed_, size_t(n) * 4 * H_ * sizeof(float), cudaMemcpyHostToDevice, stream_));
        ck(cudaMemcpyAsync(d_rows_pos_.p, hp.data(), size_t(n) * sizeof(int), cudaMemcpyHostToDevice, stream_));
        rows_slot_ = ids, rows_pos_ = pos;
        try { body(n, pos[0]); } catch (...) { rows_slot_ = nullptr, rows_pos_ = nullptr; throw; }
        rows_slot_ = nullptr, rows_pos_ = nullptr;
        if (R_ != 0) { ck(cudaStreamSynchronize(stream_)); return; }  // a follower: no head, no drafter
        tqllm_cuda::common::argmax_rows(logits_.as<float>(), vocab_, n, d_arg_.as<int>(), stream_);
        std::vector<int> v(static_cast<size_t>(n));
        ck(cudaMemcpyAsync(v.data(), d_arg_.p, size_t(n) * sizeof(int), cudaMemcpyDeviceToHost, stream_));
        if (drafter_ && inject) {  // each row's features go to its slot's drafter ring (drafted blocks: the caller, kept rows only)
            capture_feats(n);
            for (int i = 0; i < n; ++i) {
                drafter_->select_sequence(ids[i]);
                drafter_->inject(featbf_.as<bf16>() + size_t(i) * drafter_->features(), 1, pos[i]);
            }
            drafter_->select_sequence(cur_);
        }
        ck(cudaStreamSynchronize(stream_));
        for (int i = 0; i < n; ++i) next[i] = uint32_t(v[size_t(i)]);
    }

    void body(int n, uint32_t pos) {
        // Each layer calls hc_post() (swapping S_/S2_) twice; restore the original pairing on throw so cached slot
        // graphs (which bake S_.p) and immediate eager fallbacks never read from the swapped buffer.
        const void * orig_s = S_.p;
        struct SGuard {
            Buf & a;
            Buf & b;
            const void * orig;
            ~SGuard() noexcept {
                if (a.p != orig) std::swap(a, b);
            }
        } sg{S_, S2_, orig_s};
        for (size_t li = 0; li < L_.size(); ++li) {
            auto & Y = L_[li];
            const int l = int(li);
            // the experts this layer's last tokens routed go to its bank on the copy stream now, so the ones it dropped
            // in between land while this layer runs its attention (MixedExpertCache orders the copies after its last read)
            if (pf_ && l >= dense_lead_ && !pf_hist_[li].empty()) bank_->prefetch_released(l, pf_hist_[li], copy_);
            hc_pre(Y, 0, l, "hc_attn_pre", n);
            tqllm_cuda::common::rmsnorm(x_.as<float>(), Y.attn_norm, xn_.as<float>(), nullptr, H_, rms_eps_, stream_, n);
            dump("attn_norm", l, xn_.as<float>(), size_t(n) * H_);
            if (Y.recurrent) kda(Y, l, n); else mla(Y, l, pos, n);
            reduce(fo_.as<float>(), size_t(n) * H_);  // each rank's heads add their part of the output projection
            hc_post(l, "hc_attn_post", n);
            hc_pre(Y, 1, l, "hc_ffn_pre", n);
            tqllm_cuda::common::rmsnorm(x_.as<float>(), Y.ffn_norm, xn_.as<float>(), nullptr, H_, rms_eps_, stream_, n);
            dump("ffn_norm", l, xn_.as<float>(), size_t(n) * H_);
            if (l < dense_lead_) {
                ffn(Y.gate, Y.up, Y.down, xn_.as<float>(), Y.clamp_sh, fo_.as<float>(), n);
            } else if (bank_) {
                moe_bank(Y, l, n);
            } else {
                moe_stack(Y, n);
            }
            reduce(fo_.as<float>(), size_t(n) * H_);  // routed + shared partial sums of this rank's ff share
            dump("ffn_out", l, fo_.as<float>(), size_t(n) * H_);
            hc_post(l, "l_out", n);
            if (drafter_ && feat_slot_[li] >= 0) {  // the drafter's tap: the 4 streams' mean, into this layer's column block
                tqllm_cuda::glm_hc_mean(S_.as<float>(), x_.as<float>(), H_, stream_, n);
                const size_t F = size_t(drafter_->features());
                ck(cudaMemcpy2DAsync(feat_.as<float>() + size_t(feat_slot_[li]) * H_, F * sizeof(float), x_.p, size_t(H_) * sizeof(float),
                                     size_t(H_) * sizeof(float), size_t(n), cudaMemcpyDeviceToDevice, stream_));
            }
        }
        feat_rows_ = n;
        tqllm_cuda::glm_hc_mean(S_.as<float>(), x_.as<float>(), H_, stream_, n);
        dump("hc_head", -1, x_.as<float>(), size_t(n) * H_);
        tqllm_cuda::common::rmsnorm(x_.as<float>(), out_norm_, xn_.as<float>(), nullptr, H_, rms_eps_, stream_, n);
        dump("result_norm", -1, xn_.as<float>(), size_t(n) * H_);
        const int rows = n > chunk_ ? 1 : n;  // a prompt chunk needs its last token's logits only
        if (R_ == 0) mv(out_, xn_.as<float>() + size_t(n - rows) * H_, logits_.as<float>(), rows);
        dump("result_output", -1, logits_.as<float>(), size_t(rows) * vocab_);
        last_rows_ = rows;
    }
};

}  // namespace

bool is_glm5next_gguf(const std::string & path) {
    const std::string a = gguf_architecture(path);
    return a == "glm5-next" || a == "glm5next";
}

std::unique_ptr<Engine> make_glm5next_engine(const std::string & path, uint32_t context, const std::string & draft, int slots,
                                             const TpConfig & tp) {
    return std::make_unique<Glm5NextEngine>(path, context, draft, slots, tp);
}

}  // namespace tqllm
