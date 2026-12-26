#pragma once
// DFlash2 block-diffusion drafter (llama.cpp `dflash` GGUF layout) as a module any engine can drive: the engine hands it
// the target's features of committed positions (inject) and asks for a draft chain after an anchor token (draft). The
// drafter owns its weights (via the weight-format registry), its sliding-window K/V ring and its scratch; the engine
// supplies its token embedding and its logits head as callbacks. RoPE (NeoX, full head) and theta come from the drafter
// GGUF: Flash-Next's drafter uses 10000 while the target uses 1e7.
#include "draft_graphs.hpp"
#include "weight_format.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace tqllm_cuda { class Fp8Gemm; }

namespace tqllm {

// Contiguous transfer block for one DFlash2 draft tree + greedy chain (<= 16 nodes, zero heap allocation).
struct Dflash2TreeDraft {
    uint32_t tok[16]{};
    int par[16]{};
    int dep[16]{};
    float path_prob[16]{};
    uint32_t chain_tok[16]{};
    float chain_prob[16]{};
    int n = 0;
    int chain_n = 0;
};
static_assert(std::is_standard_layout_v<Dflash2TreeDraft> && std::is_trivially_copyable_v<Dflash2TreeDraft>,
              "Dflash2TreeDraft must remain standard-layout and trivially copyable for pinned D2H memcpy");

class Dflash2Drafter {
public:
    // host token ids -> out [n][hidden] BF16 on the device
    using EmbedFn = std::function<void(const std::vector<uint32_t> & tokens, __nv_bfloat16 * out, cudaStream_t)>;
    // device token ids [n] -> out [n][hidden] BF16 on `rank` (0 on 1-GPU; 0 or 1 on TP=2), CUDA-Graph capturable
    using EmbedDevFn = std::function<void(int rank, const uint32_t * d_tokens, int n, __nv_bfloat16 * out, cudaStream_t)>;
    // x [n][hidden] BF16 -> logits [n][vocab] FP32 (the target's full LM head)
    using HeadFn = std::function<void(const __nv_bfloat16 * x, int n, float * logits, cudaStream_t)>;
    // fused head matvec + per-column top-16 into vals [n][16], idx [n][16] (optional fast path)
    using HeadTopkFn = std::function<void(const __nv_bfloat16 * x, int n, float * vals, uint32_t * idx, void * scratch, cudaStream_t)>;
    // TP=2 pre-replicated head top-16: x0 on rank 0 (s0), x1 already resident on rank 1 (s1), joins rank 1 -> s0
    using HeadTopkTp2Fn = std::function<void(const __nv_bfloat16 * x0, const __nv_bfloat16 * x1, int n,
                                             float * vals, uint32_t * idx, void * scratch0, cudaStream_t s0)>;

    Dflash2Drafter(const std::string & path, int target_hidden, int vocab, float eps, cudaStream_t stream,
                   int shortlist_k = 0, const uint32_t * shortlist_map = nullptr);
    ~Dflash2Drafter();
    Dflash2Drafter(const Dflash2Drafter &) = delete;
    Dflash2Drafter & operator=(const Dflash2Drafter &) = delete;

    // zero-based target layers whose completed outputs form the features (the GGUF lists them one-based)
    const std::vector<int> & target_layers() const { return layers_; }
    bool next_attn_mix() const { return next_attn_mix_; }
    int features() const { return int(layers_.size()) * hidden_; }  // per position
    int block() const { return block_; }
    int ring() const { return ring_; }
    int ring_capacity() const { return ring_; }
    int window() const { return window_; }
    // host copy of the selected sequence's K/V rings, in stream order with inject / draft (pinned memory)
    size_t window_bytes() const { return size_t(ring_) * size_t(kvheads_) * size_t(hd_) * 2u * 2u * L_.size(); }
    void copy_window(void * host, bool to_host);
    size_t device_bytes() const { return bytes_; }
    // stop a chain at the first draft below this probability among its position's 16 best (0: always block - 1)
    void set_tau(float t) { tau_ = t; }
    // sampled request: the next draft() chain or draft_tree() picks by the target's Gumbel noise for output indexes base,
    // base + 1, ... (dflash_chain_coupled, TreeNoise); off = the greedy lattice chain or tree
    void set_noise(bool on, uint64_t seed, uint32_t base, float temp, float log_cut) {
        noise_on_ = on && temp > 0.f; noise_seed_ = seed; noise_base_ = base; noise_inv_temp_ = temp > 0.f ? 1.f / temp : 1.f;
        noise_log_cut_ = log_cut;
    }
    void set_record_confs(bool on) { record_confs_ = on; }
    void set_head_topk(HeadTopkFn fn) { head_topk_ = std::move(fn); }
    void set_embed_dev(EmbedDevFn fn) { embed_dev_ = std::move(fn); }
    bool enable_tp2(const std::string & path, int dev0, int dev1, cudaStream_t s1, bool p2p_uva,
                    EmbedDevFn embed_dev, HeadTopkTp2Fn head_topk_tp2);
    bool is_tp2() const { return tp2_; }
    size_t tp1_device_bytes() const { return tp1_.bytes; }
    const std::vector<float> & last_confs() const { return last_confs_; }
    // Several sequences (serving slots) share the weights; each has its own K/V ring. Sequence 0 exists from the start;
    // inject / draft run on the selected one.
    void set_sequences(int n);
    void select_sequence(int s);
    // Takes the buffers of a long prompt and of a shared draft now, for as many sequences as fit beside kv_bytes of K/V for
    // each, so admission counts them. Returns that number; 0: they come on first use. Without them drafting goes on, slower
    int reserve_batch(int seqs, size_t kv_bytes);
    // The selected sequence ran out of memory: no drafts and no inject until its next prompt
    bool off() const { return off(seq_); }
    bool off(size_t s) const { return s < off_.size() && off_[s]; }
    static cudaError_t (*device_malloc)(void **, size_t);  // both replaced by tests
    static cudaError_t (*device_free)(void *);
    void invalidate_graphs();
    bool has_graphs() const { return !(graphs_.empty() && inj_graphs_.empty() && multi_graphs_.empty() && multi_inj_graphs_.empty()); }

    // features [n][features()] BF16 of positions pos0 .. pos0 + n - 1 into every layer's K/V ring
    void inject(const __nv_bfloat16 * feats, int n, uint32_t pos0);
    // batched inject over S sequences: shared fc and w_kv_all projections across all committed rows
    void inject_multi(const std::vector<int> & seqs, const std::vector<const __nv_bfloat16 *> & feats,
                      const std::vector<int> & ns, const std::vector<uint32_t> & pos0s);
    // a chain of up to `want` (< block) draft tokens after `anchor`, the token at position pos
    std::vector<uint32_t> draft(uint32_t anchor, uint32_t pos, int want, const EmbedFn & embed, const HeadFn & head);
    bool can_draft_async() const { return static_cast<bool>(embed_dev_) && tau_ <= 0.f && !record_confs_ && !off(); }
    // false: no drafts (out of memory)
    bool draft_async(uint32_t anchor, uint32_t pos, int want, uint32_t * dst_block_dev0, uint32_t * dst_block_dev1,
                     uint32_t * h_drafts_out, const EmbedFn & embed, const HeadFn & head,
                     uint32_t * d_drafts_map0 = nullptr, uint32_t * d_block_sysmem_map0 = nullptr);
    // batched greedy chains for S sequences in one shared drafter forward + head pass
    std::vector<std::vector<uint32_t>> draft_multi(const std::vector<int> & seqs, const std::vector<uint32_t> & anchors,
                                                   const std::vector<uint32_t> & pos0s, int want,
                                                   const EmbedFn & embed, const HeadFn & head);
    // best-first token tree of anchor + budget nodes (<= 16 total) in parent-before-child order
    void draft_tree(uint32_t anchor, uint32_t pos, int budget, const EmbedFn & embed, const HeadFn & head,
                    std::vector<int> & tokens, std::vector<int> & parents, std::vector<int> & depths,
                    float inv_temp = 1.f, float min_prob = 0.f);
    // Single pinned D2H readback of best-first tree + cumulative path probs + greedy chain for per-step sizing.
    Dflash2TreeDraft draft_tree_candidates(uint32_t anchor, uint32_t pos, int budget, const EmbedFn & embed,
                                           const HeadFn & head, float inv_temp = 1.f, float min_prob = 0.f,
                                           bool want_chain = false);
    uint64_t graph_events() const { return (warmed_ ? 1u : 0u) + uint64_t(graphs_.size()); }

private:
    // row-concatenated weights; one part per run of equal types (K-quant files mix Q4_K / Q6_K within one group)
    struct Rows { std::vector<Mat> parts; int rows = 0, cols = 0; };
    struct Layer {
        const float * attn_norm = nullptr, * q_norm = nullptr, * k_norm = nullptr, * ffn_norm = nullptr;
        const float * attn_conv_base = nullptr, * ffn_conv_base = nullptr;
        Mat conv_attn, conv_ffn, wo, down;
        Rows w_qkv, w_gu;
        __nv_bfloat16 * kc = nullptr, * vc = nullptr;
    };
    void mm(const Mat & m, const __nv_bfloat16 * x, __nv_bfloat16 * y, int n);  // y [n][rows] = W x, x [n][cols]
    void mm(const Rows & m, const __nv_bfloat16 * x, __nv_bfloat16 * y, int n);
    void mm_preq(const Mat & m, __nv_bfloat16 * y, int n);
    void mm_preq(const Rows & m, __nv_bfloat16 * y, int n);
    void mm_tp1(const Mat & m, const __nv_bfloat16 * x, __nv_bfloat16 * y, int n);
    void mm_tp1(const Rows & m, const __nv_bfloat16 * x, __nv_bfloat16 * y, int n);
    void run_lattice(uint32_t anchor, uint32_t pos, const EmbedFn & embed, const HeadFn & head,
                     int n_head, bool run_chain = true);
    void * dev(size_t bytes);  // owned device allocation
    void * dev_tp1(size_t bytes);
    void free_dev(void * p, size_t bytes);
    template <class T> void realloc_dev(T *& ptr, size_t & cap_elems, size_t need_elems);
    void inject_slice(const __nv_bfloat16 * feats, int n, uint32_t pos0);
    void grow_inject(int n);
    void inject_batch(const std::vector<int> & seqs, const std::vector<const __nv_bfloat16 *> & feats,
                      const std::vector<int> & ns, const std::vector<uint32_t> & pos0s, int total);
    void draft_batch(const std::vector<int> & seqs, const std::vector<uint32_t> & anchors, const std::vector<uint32_t> & pos0s,
                     int want, const EmbedFn & embed, const HeadFn & head, std::vector<std::vector<uint32_t>> & res);
    bool stop_drafting();  // always false
    static constexpr int kInjSlice = 512;       // prompt rows per inject
    static constexpr size_t kLogitRows = 128;   // draft rows per head call

    struct PinnedIo {
        uint32_t anchor = 0;
        int pos[2]{0, 0};
        uint32_t out[16]{};
        uint32_t cand[16 * 16]{};
        float val[16 * 16]{};
        Dflash2TreeDraft tree{};
    };

    struct Tp1Rank {
        int dev = -1;
        cudaStream_t s = nullptr;
        std::vector<void *> owned;
        size_t bytes = 0;
        std::vector<Layer> L;
        std::vector<std::vector<__nv_bfloat16 *>> rings;
        Rows w_kv_all;
        const float * out_norm = nullptr;
        __nv_bfloat16 * x = nullptr, * r = nullptr, * a = nullptr, * b = nullptr, * t = nullptr, * o = nullptr, * q = nullptr;
        __nv_bfloat16 * act = nullptr, * dyn = nullptr, * dynf = nullptr, * te = nullptr;
        __nv_bfloat16 * ar[2]{nullptr, nullptr};
        __half * xh = nullptr; size_t xh_cap = 0;
        __nv_bfloat16 * part_y = nullptr; size_t part_y_cap = 0;
        __nv_bfloat16 * inj_g = nullptr, * inj_kv = nullptr; int inj_cap = 0;
        float * part = nullptr;
        uint32_t * blk_tok = nullptr;
        int * pos = nullptr;
        cudaEvent_t h2d_ev = nullptr, step_ev[2]{nullptr, nullptr};
        __nv_bfloat16 * map_self[2]{nullptr, nullptr};
        const __nv_bfloat16 * map_peer[2]{nullptr, nullptr};
        const __nv_bfloat16 * map_inj_0 = nullptr;
    };

    cudaStream_t s_;
    int hidden_ = 0, vocab_ = 0, ffn_ = 0, heads_ = 0, kvheads_ = 0, hd_ = 0, block_ = 0, group_ = 0, window_ = 0;
    int rank_ = 0, ring_ = 0, conv_rows_ = 0, shortlist_k_ = 0;
    const uint32_t * shortlist_map_ = nullptr;
    float eps_ = 1e-6f, theta_ = 10000.f, tau_ = 0.f;
    bool noise_on_ = false; uint64_t noise_seed_ = 0; uint32_t noise_base_ = 0; float noise_inv_temp_ = 1.f, noise_log_cut_ = 0.f;
    uint32_t mask_id_ = 0;
    bool next_attn_mix_ = false, warmed_ = false, inj_warmed_ = false, multi_warmed_ = false, multi_inj_warmed_ = false, record_confs_ = false;
    std::vector<float> last_confs_;
    DraftGraphs graph_room_;
    std::map<std::tuple<const void *, int, int>, cudaGraphExec_t> graphs_;
    std::map<std::tuple<const void *, const void *, const void *, int>, cudaGraphExec_t> inj_graphs_;
    std::map<std::tuple<int, int, int, const void *, const void *>, cudaGraphExec_t> multi_graphs_;
    std::map<std::tuple<int, int, int, const void *, const void *, const void *>, cudaGraphExec_t> multi_inj_graphs_;
    std::vector<int> layers_;
    std::vector<Layer> L_;
    std::vector<std::vector<__nv_bfloat16 *>> rings_;  // per sequence: [layer * 2 + side] K / V ring
    Mat fc_, sel_hidden_;
    Rows w_kv_all_;
    const float * enc_norm_ = nullptr, * out_norm_ = nullptr;
    const __nv_bfloat16 * sel_prev_ = nullptr, * sel_next_ = nullptr;  // [vocab][rank]
    std::vector<void *> owned_;
    size_t bytes_ = 0;
    size_t sharded_owned_begin_ = 0, sharded_owned_end_ = 0, sharded_owned_bytes_ = 0;
    // scratch
    __nv_bfloat16 * x_ = nullptr, * r_ = nullptr, * a_ = nullptr, * b_ = nullptr, * t_ = nullptr, * o_ = nullptr, * q_ = nullptr;
    __nv_bfloat16 * act_ = nullptr, * dyn_ = nullptr, * dynf_ = nullptr, * te_ = nullptr, * gate_ = nullptr;
    __nv_bfloat16 * tp0_ar_[2]{nullptr, nullptr};
    __half * xh_ = nullptr; size_t xh_cap_ = 0;
    void * fq4_xt_ = nullptr;
    void * fq4_meta_ = nullptr;
    __nv_bfloat16 * part_y_ = nullptr; size_t part_y_cap_ = 0;
    float * part_ = nullptr, * logits_ = nullptr, * vals_ = nullptr, * score_ = nullptr; void * topk_scratch_ = nullptr;
    size_t topk_scratch_bytes_ = 0;
    uint32_t * idx_ = nullptr, * tok_ = nullptr, * anchor_dev_ = nullptr, * blk_tok_ = nullptr;
    int * pos_ = nullptr;
    Dflash2TreeDraft * tree_dev_ = nullptr;
    PinnedIo * h_io_ = nullptr;
    HeadTopkFn head_topk_;
    EmbedDevFn embed_dev_;
    HeadTopkTp2Fn head_topk_tp2_;
    bool tp2_ = false, tp2_p2p_ = false;
    int tp_dev0_ = 0;
    cudaEvent_t tp_fork_ev_ = nullptr, tp_join_ev_ = nullptr, tp0_step_ev_[2]{nullptr, nullptr};
    void * h_tp_ar_[2][2]{{nullptr, nullptr}, {nullptr, nullptr}};
    void * h_tp_inj_ = nullptr;
    __nv_bfloat16 * tp0_map_self_[2]{nullptr, nullptr};
    const __nv_bfloat16 * tp0_map_peer_[2]{nullptr, nullptr};
    __nv_bfloat16 * tp0_map_inj_ = nullptr;
    Tp1Rank tp1_;
    __nv_bfloat16 * inj_g_ = nullptr, * inj_kv_ = nullptr; int inj_cap_ = 0;
    // batched multi-sequence scratch (grown on demand by draft_multi / inject_multi)
    int multi_cap_ = 0, batch_max_ = 1 << 30;  // sequences the buffers hold; the most that fit on the card together
    void * multi_mem_ = nullptr, * mscratch_ = nullptr;
    size_t seq_ = 0;         // selected sequence
    std::vector<char> off_;  // per sequence
    __nv_bfloat16 * mx_ = nullptr, * mr_ = nullptr, * ma_ = nullptr, * mb_ = nullptr, * mt_ = nullptr;
    __nv_bfloat16 * mo_ = nullptr, * mq_ = nullptr, * mact_ = nullptr, * mdyn_ = nullptr, * mdynf_ = nullptr;
    __nv_bfloat16 * mte_ = nullptr, * mte_masked_ = nullptr, * mgate_ = nullptr;
    float * mpart_ = nullptr, * mlogits_ = nullptr, * mvals_ = nullptr, * mvals_masked_ = nullptr, * mscore_ = nullptr;
    uint32_t * midx_ = nullptr, * midx_masked_ = nullptr, * mtok_ = nullptr, * manchor_dev_ = nullptr;
    int * mpos_ = nullptr, * moff_ = nullptr, * mn_ = nullptr;
    __nv_bfloat16 ** mkc_ = nullptr, ** mvc_ = nullptr;
    const __nv_bfloat16 ** mfeats_ = nullptr;
    void * mmeta_dev_ = nullptr, * mmeta_inj_dev_ = nullptr;
    void * mhost_inj_ = nullptr, * mhost_drf_ = nullptr;
    size_t mhost_inj_cap_ = 0, mhost_drf_cap_ = 0;
    cudaEvent_t inj_h2d_done_ = nullptr, drf_h2d_done_ = nullptr;
    __nv_bfloat16 * minj_feats_ = nullptr;
    std::unique_ptr<tqllm_cuda::Fp8Gemm> fp8_;
    __half * fp8_tmp_ = nullptr; size_t fp8_tmp_cap_ = 0;
    void * host_pin(void *& ptr, size_t & cap, size_t bytes);
    void ensure_multi(int seqs);
    size_t batch_layout(int seqs, char * base);  // bytes; with a base the buffers point into it
    template <class Body> bool together(int S, Body && body);
};

// Adaptive narrow (7) vs wide (15) block-16 DFlash2 verify width selector by measured tokens / step_ms.
class Dflash2WidthPolicy {
public:
    static constexpr int kNarrow = 7;
    static constexpr int kWide = 15;

    void begin(int context = 0) {
        if (req_.served[0].n + req_.served[1].n > 0) {
            served_.push_back({req_.context, {req_.served[0], req_.served[1]}});
        }
        req_ = {};
        req_.context = context;
        prior_[0] = prior_[1] = Mean{};
        for (int w = 0; w < 2; ++w) {
            long best = -1;
            for (const auto & s : served_) {
                const long d = s.context >= context ? long(s.context - context) : long(context - s.context);
                if (s.time[w].n > 0 && (best < 0 || d < best)) {
                    best = d;
                    prior_[w] = s.time[w].one();
                }
            }
        }
    }

    int choose() const {
        const Mean t15 = req_.time[1] + prior_[1];
        const Mean t7 = req_.time[0] + prior_[0];
        if (t15.n == 0 || req_.steps == 0) return kWide;
        if (t7.n == 0) return kNarrow;
        const double e7 = 1.0 + req_.sum_min7 / req_.steps;
        const double p7 = req_.full7 / req_.steps;
        if (p7 > 0 && req_.tail.n == 0) return kWide;
        if (req_.last_full_narrow && req_.tail.n * req_.tail.n < req_.full7) return kWide;
        const double e15 = e7 + p7 * req_.tail.mean();
        return (e15 / t15.mean() > e7 / t7.mean()) ? kWide : kNarrow;
    }

    void record(int width, int accepted, double ms) {
        if (width != kNarrow && width != kWide) return;
        const int wi = (width == kWide) ? 1 : 0;
        if (req_.steps > 0) {
            req_.time[wi].add(ms);
            if (built_[wi]) req_.served[wi].add(ms);
        }
        built_[wi] = true;
        const int m7 = accepted < kNarrow ? accepted : kNarrow;
        req_.steps += 1.0;
        req_.sum_min7 += m7;
        req_.full7 += (m7 == kNarrow) ? 1.0 : 0.0;
        if (width == kWide && accepted >= kNarrow) req_.tail.add(accepted - kNarrow);
        req_.last_full_narrow = (width == kNarrow && accepted >= kNarrow);
    }

private:
    struct Mean {
        double n = 0.0, sum = 0.0;
        void add(double v) { n += 1.0; sum += v; }
        double mean() const { return n > 0.0 ? sum / n : 0.0; }
        Mean operator+(const Mean & o) const { return {n + o.n, sum + o.sum}; }
        Mean one() const { return n > 0.0 ? Mean{1.0, mean()} : Mean{}; }
    };
    struct Request {
        int context = 0;
        double steps = 0.0, sum_min7 = 0.0, full7 = 0.0;
        Mean time[2], served[2], tail;
        bool last_full_narrow = false;
    };
    struct Served {
        int context = 0;
        Mean time[2];
    };
    Request req_{};
    Mean prior_[2]{};
    bool built_[2]{};
    std::vector<Served> served_;
};

}  // namespace tqllm
