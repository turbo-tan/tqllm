#pragma once

#include "ds41_cuda.hpp"
#include "ds41_engram.hpp"
#include "ds41_plan.hpp"
#include "ds41_prof.hpp"
#include "ds41_route_trace.hpp"
#include "ds41_split.hpp"
#include "engine.hpp"
#include "expert_bank_plan.hpp"
#include "graph_capture.hpp"
#include "host_expert_tier.hpp"
#include "kv_store.hpp"
#include "spec_depth_policy.hpp"
#include "suffix_copy.hpp"
#include "token_sampling.hpp"
#include "tq3_expert_cache.hpp"

#include <cublas_v2.h>
#include <atomic>
#include <chrono>
#include <deque>
#include <exception>
#include <functional>
#include <map>
#include <type_traits>
#include <utility>

namespace tqllm {

inline constexpr int kDs41Chunk = kDs41PlanChunk;
inline constexpr int kDs41IndexGroup = 16;
inline constexpr int kDs41BatchAssign = kDs41PlanBatchAssign;

void ds41_check(cudaError_t status, const char *what);

struct Ds41DeviceFree {
    void operator()(void *p) const { cudaFree(p); }
};
struct Ds41HostFree {
    void operator()(void *p) const { cudaFreeHost(p); }
};
using Ds41Allocation = std::unique_ptr<void, Ds41DeviceFree>;
using Ds41HostAllocation = std::unique_ptr<void, Ds41HostFree>;

struct Ds41Matrix {
    Mat mat;
    std::vector<Mat> groups;
};

struct Ds41Mhc {
    Ds41Matrix fn;
    const float *norm, *scale, *base;
    bool raw_f32() const { return !fn.mat.fmt && fn.mat.type == GGML_F32; }
};

struct Ds41Layer {
    Ds41Mhc attn, ffn;
    Ds41Matrix qa, qb, kv, oa, ob;
    const float *qa_norm, *kv_norm, *sinks;
    Ds41Matrix compressor, compressor_gate, ik, iq, iw;
    const float *compressor_norm = nullptr, *ik_norm = nullptr;
    Ds41Matrix engram;
    const float *engram_gate = nullptr;
    Ds41Matrix router, shared_gate, shared_up, shared_down;
    const float *router_bias;
    std::array<Mat, 3> float_experts{};
};

struct Ds41Kv {
    std::unique_ptr<KvPool> pool;
    std::unique_ptr<KvStore> store;
    void init(KvMemory &memory, int layers, int rows, size_t key, size_t value = 0);
    void *row_raw(int layer, bool key, int pos) const { return store->row(layer, key, pos); }
    float *row(int layer, bool key, int pos) const {
        return static_cast<float *>(store->row(layer, key, pos));
    }
};

struct Ds41PrefillWork {
    cudaStream_t stream = nullptr, miss_stream = nullptr;
    int win_cap = 0, batch_cap = 0, tiles_cap = 0, attn_chunk = 0, cand_stride = 0;
    size_t cand_bytes = 0;
    size_t xh_halfs = 0, batch_slab_halfs = 0, mq_x_halfs = 0, mq_a_halfs = 0;
    uint8_t *batch_slab = nullptr;
    std::vector<Ds41Allocation> owned;
    Ds41Allocation groups_alloc[2];
    int *d_groups[2]{};
    size_t groups_cap[2]{};

    int *h_meta[2]{};
    size_t h_meta_cap[2]{};
    cudaEvent_t meta_ev[2]{};
    cudaEvent_t meta_done[2]{};
    int *pinned_all_ids = nullptr;

    float *h = nullptr, *pre = nullptr, *post = nullptr, *comb = nullptr, *y = nullptr, *weights = nullptr;
    float *qr = nullptr, *kv = nullptr, *mix = nullptr, *route_scores = nullptr, *iw = nullptr;
    float *q = nullptr, *attended = nullptr, *o_mid = nullptr, *group_in = nullptr, *group_out = nullptr;
    __half *xh = nullptr, *batch_xh = nullptr, *batch_act = nullptr;
    __nv_bfloat16 *down_b = nullptr, *batch_gate_b = nullptr, *batch_up_b = nullptr, *batch_down_b = nullptr;
    int *ids = nullptr, *topk_ids = nullptr, *topk_counts = nullptr;
    int *d_counts[2]{}, *d_tok_of[2]{}, *d_asg_of[2]{};
    int2 *d_tiles = nullptr;
    uint8_t *cand = nullptr;
    void *mq_x = nullptr, *mq_a = nullptr;

    std::vector<std::vector<int>> buckets;

    template <class T = float>
    T *alloc(size_t count) {
        if (!count) return nullptr;
        void *p = nullptr;
        ds41_check(cudaMalloc(&p, count * sizeof(T)), "allocating layer-major prefill buffer");
        owned.emplace_back(p);
        return static_cast<T *>(p);
    }
    void ensure_groups(int buf, size_t need) {
        if (need <= groups_cap[buf]) return;
        ds41_check(cudaStreamSynchronize(stream), "growing layer-major expert groups");
        if (miss_stream) ds41_check(cudaStreamSynchronize(miss_stream), "growing layer-major expert groups (miss)");
        groups_alloc[buf].reset();
        d_groups[buf] = nullptr;  // a failed allocation below leaves no stale buffer behind
        groups_cap[buf] = 0;
        void *p = nullptr;
        ds41_check(cudaMalloc(&p, need * sizeof(int)), "allocating layer-major expert groups");
        groups_alloc[buf].reset(p);
        d_groups[buf] = static_cast<int *>(p);
        groups_cap[buf] = need;
    }
    int *ensure_meta(int buf, size_t need) {
        if (meta_ev[buf]) ds41_check(cudaEventSynchronize(meta_ev[buf]), "waiting for prefill metadata upload");
        if (need > h_meta_cap[buf]) {
            if (h_meta[buf]) cudaFreeHost(h_meta[buf]);
            h_meta[buf] = nullptr;
            h_meta_cap[buf] = 0;
            ds41_check(cudaMallocHost(reinterpret_cast<void **>(&h_meta[buf]), need * sizeof(int)),
                       "allocating pinned prefill metadata");
            h_meta_cap[buf] = need;
        }
        return h_meta[buf];
    }
    ~Ds41PrefillWork() {
        if (stream) cudaStreamSynchronize(stream);
        if (miss_stream) cudaStreamSynchronize(miss_stream);
        if (pinned_all_ids) cudaFreeHost(pinned_all_ids);
        for (int b = 0; b < 2; ++b) {
            if (meta_done[b]) cudaEventDestroy(meta_done[b]);
            if (meta_ev[b]) cudaEventDestroy(meta_ev[b]);
            if (h_meta[b]) cudaFreeHost(h_meta[b]);
        }
    }
};

struct Ds41PrefillBorrow {
    std::unique_ptr<BankLedger> ledger;
    std::vector<uint8_t> is_borrowed;
    std::vector<int> unbuilt_borrowed;
    std::shared_ptr<Ds41BorrowHot> hot = std::make_shared<Ds41BorrowHot>();  // shared with the ledger callbacks
    bool release_work_after = false;
};

struct Ds41ResSlotCache {
    uint64_t sig = 0;
    Ds41Allocation dev;
    std::vector<int> host_slots;
    int count = 0;
};

struct Ds41PrefillSession {
    bool active = false;
    std::vector<uint32_t> prompt;
    uint32_t resume = 0;
    size_t fresh = 0;
    size_t offset = 0;
    bool layer_major = false;
    int win_cap = 0;
    int cand_stride = 0;
    int widx = 0;
    std::chrono::steady_clock::time_point start;
    Ds41PrefillBorrow borrow;
};

class Ds41Dspark;

// Shared dense tensor loaders used by both Ds41Cuda and Ds41Dspark (AGENTS.md rule 15).
const float *ds41_load_vec_f32(const GgufFile &g, const std::string &name, const Upload &put);
Ds41Matrix ds41_load_matrix(const GgufFile &g, const std::string &name, int groups, bool allow_tile_dense,
                            const Upload &put, cudaStream_t stream, const char *err_prefix);
Ds41Matrix ds41_load_grouped_matrix(const GgufFile &g, const std::string &prefix, int groups, bool allow_tile_dense,
                                    const Upload &put, cudaStream_t stream, const char *err_prefix);

struct Ds41Cuda final : Engine {
    Ds41Cuda(const GgufFile &g, Ds41Config cfg, uint32_t ctx, LayerRange range, std::shared_ptr<TpComm> comm,
             size_t expert_budget, bool reference_quant, size_t keep_free, bool prompt_reuse,
             size_t shared_host_avail = 0, const std::string &draft_model = "", bool dspark_cpu_experts = false);
    ~Ds41Cuda() override;

    uint32_t step(uint32_t id, uint32_t pos, bool sample, float *capture) override;
    void verify(const uint32_t *tokens, int n, uint32_t pos, uint32_t *next) override;
    void commit(int k) override;
    bool prefill_state(const std::vector<uint32_t> &ids, uint32_t pos) override;
    bool has_dspark() const { return dspark_max_slots > 0; }
    bool has_drafter() const override { return has_dspark(); }
    bool incremental() const override { return true; }
    bool has_chunked_prefill() const override { return !tp; }
    void spec_begin(const std::vector<uint32_t> &ids, uint32_t limit, int) override;
    void spec_prefill_begin(const std::vector<uint32_t> &ids, uint32_t limit, int) override;
    bool spec_prefill_step() override;
    bool spec_advance() override;
    void spec_abort(int) override;
    std::vector<uint32_t> spec_finish(uint64_t *stats) override;
    std::vector<uint32_t> generate_spec(const std::vector<uint32_t> &ids, uint32_t limit, int drafts, uint64_t *stats) override;
    const std::vector<uint32_t> &spec_tokens(int) const override { return generated; }
    uint32_t prefix_reuse(int, const std::vector<uint32_t> &prompt) const override { return compute_resume(prompt); }
    bool first_logits(std::vector<float> &out) const override;
    void drain_idle() override;
    void set_sampling(float temperature, float top_p, int top_k, uint64_t seed, float presence = 0.f) override;
    void set_penalties(float repeat, float frequency) override;
    void set_full_logits(bool flag) override { full_logits_ = flag; }
    void set_ignore_eos(bool flag) override { ignore_eos = flag; }
    void set_first_token_hook(std::function<void()> hook) override { first_token_hook = std::move(hook); }
    const float *logits() const override { return scores; }
    const float *verify_logits() const override { return tp ? nullptr : scores; }  // [n][vocab] of the last verify
    void synchronize() override;
    uint32_t layers() const override { return cfg.n_layer; }
    uint32_t hidden() const override { return cfg.hidden; }
    uint32_t vocab() const override { return cfg.vocab; }
    uint32_t eos() const override { return eos_id; }
    uint32_t context() const override { return capacity; }
    size_t kv_device_bytes() const override;

    const Ds41Config cfg;
    const uint32_t capacity;
    const int lo, hi;
    const std::shared_ptr<TpComm> tp;
    const bool reference_quant, prompt_reuse, compact_ckv;
    const size_t swa_row_bytes, ckv_row_bytes, ik_row_bytes;
    const int chunk, ring_rows, max_compressed, block_stride;
    const Ds41Cut incoming, outgoing;
    const int index_group;
    int pf_window = 0;
    int sm_count = 1;
    int attn_splits = 0;
    int attn_split_cap = 0;
    int mhc_splits = 4;
    int mhc_split_rows = 0;
    size_t main_split_cap = 0;
    size_t decode_keep_free = kDs41MinDecodeReserve;  // free bytes the decode keeps (the fit target, at least the floor)
    size_t max_layer_slot_bytes = 0;
    double last_relay_wait_us = 0.0;  // EMA of peer relay wait window during decode (us)
    double last_dspark_draft_us = 0.0;  // EMA of last-rank DSpark draft duration observed by peer ranks (us)
    double drip_bw_bpus = 0.0;        // EMA of refill bandwidth (bytes/us)
    uint64_t drip_pending_bytes = 0;
    bool drip_timing_pending = false;
    bool force_borrow = false;  // tests (ds41_force_prefill_borrow)
    std::function<void()> first_token_hook;  // set_first_token_hook: streams the first token before the bank refill
    std::exception_ptr deferred_hook_error;  // generate_spec: raised once every rank has run the whole generation
    int force_temp_slots = 0;   // tests: temporary bank size (0 = kDs41TempBankSlots)
    int temp_bank_slots() const {
        return std::max(cfg.n_experts_used, force_temp_slots > 0 ? force_temp_slots : kDs41TempBankSlots);
    }
    uint32_t eos_id = 0, position = 0, pending_token = 0, generation_limit = 0;
    uint32_t swa_retained_from = 0;
    bool valid = true, ignore_eos = false, first_logits_ready = false, full_logits_ = false;
    bool unusable = false;  // Unlike an invalid prefix, this also prevents restarting at position zero.
    void require_usable() const {
        if (unusable) throw std::runtime_error("deepseek41: cannot restart after a failed stream drain or split shutdown");
    }
    SamplingParams samp{};
    std::vector<uint32_t> generated;
    std::vector<uint32_t> cached_tokens;
    std::vector<float> host_logits;
    std::chrono::steady_clock::time_point prefill_done;
    uint64_t prefill_us = 0;
    uint64_t spec_steps = 0, spec_drafted = 0, spec_accepted = 0;
    int default_suffix_draft = kDs41DefaultSuffixDraft;
    int spec_draft_limit = 0;
    int spec_suffix_limit = 0;
    int spec_reject_streak = 0;
    bool any_partial_experts = false;
    int dspark_max_slots = 0;
    float dspark_conf_env = -1.0f;
    bool dspark_probe_log = false;
    DsparkSpecPolicy dspark_policy{};
    void apply_dspark_conf(bool any_partial, bool log_threshold);
    SuffixCopy copy_idx{SuffixCopyOptions{4, 4, 64, 64}};
    struct VerifyPending {
        bool active = false;
        uint32_t pos = 0;
        int n = 0;
        std::vector<uint32_t> tokens;
        std::vector<int32_t> history_before;
        std::vector<std::vector<int>> layer_routes;
    } verify_pending;
    bool verify_recording = false;
    size_t expert_bytes = 0;
    std::vector<size_t> layer_slot_bytes;
    std::vector<int> layer_planned_slots;
    std::vector<Ds41ResSlotCache> res_slot_cache;
    Ds41PrefillSession pf_session;

    struct StreamFree { void operator()(cudaStream_t s) const { cudaStreamDestroy(s); } };
    struct EventFree { void operator()(cudaEvent_t e) const { cudaEventDestroy(e); } };
    struct BlasFree { void operator()(cublasHandle_t h) const { cublasDestroy(h); } };
    struct TiledExpertsGuard {
        bool active = false, on = false;
        void set(bool v);
        ~TiledExpertsGuard();
    } tiled_experts_guard;
    struct ExpertMtGuard {
        bool active = false;
        void enable();
        ~ExpertMtGuard();
    } expert_mt_guard;
    bool tiled_experts = false;
    std::unique_ptr<std::remove_pointer_t<cudaStream_t>, StreamFree> stream, miss_stream, mhc_stream;
    std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, EventFree> route_ev, mhc_ready, mhc_done, pos_ev, rows_done, drip_t0, drip_t1;
    std::unique_ptr<std::remove_pointer_t<cublasHandle_t>, BlasFree> blas;
    struct DecodeLayerGraphs {
        GraphExec pre[2];
        uint64_t pre_key[2] = {0, 0};
        GraphExec shared;
        GraphExec moe_hit;
        uint64_t moe_sig = 0;
        const void *moe_ptrs[6] = {};
    };
    std::vector<DecodeLayerGraphs> decode_graphs;
    bool disable_decode_graphs = false;     // disabled on capture failure or by tests comparing graphed vs eager decode
    bool fail_next_graph_capture = false;   // tests: inject one graph capture error to verify eager fallback
    bool pos_ev_pending = false;
    void clear_decode_graphs() noexcept {
        for (auto &dg : decode_graphs) dg = DecodeLayerGraphs{};
    }
    cudaStream_t s() const { return stream.get(); }
    bool drain_streams() noexcept;
    std::vector<Ds41Allocation> memory;
    std::vector<Ds41HostAllocation> host_memory;
    std::unique_ptr<KvMemory> kv_memory;
    Ds41Kv swa;
    std::vector<Ds41Kv> compressed;
    std::vector<float *> pending_values, pending_gates;
    std::vector<float *> verify_pending_v, verify_pending_g;
    std::vector<float *> verify_pending_snap_v, verify_pending_snap_g;
    std::vector<Ds41Layer> local;
    std::vector<std::unique_ptr<MappedGguf>> maps;
    size_t initial_host_avail = 0;
    Ds41HostTierPlan host_tier_plan{};
    size_t host_tier_min_blocks = 0;
    size_t host_tier_total_experts_b = 0;
    size_t host_tier_vram_bank_b = 0;
    std::vector<int> layer_tier_per_chunk;
    int host_tier_min_viable_chunks = 0;
    bool host_tier_fitted_once = false;
    bool host_tier_enabled_in_bank = false;
    bool host_tier_copy_back = false;
    std::shared_ptr<std::atomic<bool>> host_tier_discard_pages = std::make_shared<std::atomic<bool>>(false);
    std::unique_ptr<HostExpertTier> host_tier;
    int host_tier_layer_max_miss(int local_layer) const;
    std::unique_ptr<MixedExpertCache> bank;
    cudaStream_t bank_miss_stream = nullptr;
    std::unique_ptr<Ds41PrefillWork> pf_work;
    Ds41RowReader embedding, engram;
    // Destroyed before embedding, kv_memory, and stream (holds references to embedding and kv_memory).
    std::unique_ptr<Ds41Dspark> dspark;
    std::vector<int32_t> history;
    std::vector<float> host_rows;
    Ds41HostAllocation pinned_rows;
    size_t pinned_rows_cap = 0;
    float *ensure_pinned_rows(size_t need) {
        if (rows_done) ds41_check(cudaEventSynchronize(rows_done.get()), "waiting for prefill row upload");
        if (need > pinned_rows_cap) {
            pinned_rows.reset();
            pinned_rows_cap = 0;
            void *p = nullptr;
            ds41_check(cudaMallocHost(&p, need * sizeof(float)), "allocating pinned prefill row buffer");
            pinned_rows.reset(p);
            pinned_rows_cap = need;
        }
        return static_cast<float *>(pinned_rows.get());
    }
    std::vector<int> host_experts;
    std::vector<int> host_slots;
    Ds41Prof prof;
    Ds41RouteTrace route_trace;

    Ds41Matrix head;
    const float *final_norm = nullptr, *window_freq = nullptr, *compressed_freq = nullptr;
    float *h, *pre, *post, *comb, *mix, *x, *y;
    float *qr, *q, *kv, *attended, *o_mid, *group_input, *group_output;
    float *engram_input = nullptr, *engram_output = nullptr;
    float *latent, *comp_values, *comp_gates, *ik, *iq, *iw, *index_scores, *block_max;
    float *route_scores, *route_weights, *shared, *gate_f, *up_f, *act_f, *down_f, *scores = nullptr;
    float *attn_split_buf = nullptr, *mhc_split_buf = nullptr, *main_split_buf = nullptr;
    int *expert_ids, *decode_asg_ids = nullptr, *topk_ids, *topk_counts, *next_token, *d_pos = nullptr;
    int *verify_dmap = nullptr;
    const int *o_group_ids = nullptr;
    std::array<const int *, kDs41VerifyMax + 1> o_group_dmaps{};
    int *pinned_experts = nullptr, *pinned_slots = nullptr, *pinned_asg = nullptr, *pinned_pos = nullptr;
    int *pinned_dmap = nullptr, *next_tokens_host = nullptr;
    float *pinned_embed = nullptr, *pinned_engram = nullptr;
    uint8_t *candidates;
    __half *input_half, *dequant_half, *expert_input, *expert_act;
    size_t input_half_elems = 0;
    const void *dequant_owner = nullptr;
    __nv_bfloat16 *gate_b, *up_b, *down_b, *decode_tmp_b = nullptr;

    void *allocate(size_t bytes);
    void *allocate_host(size_t bytes);
    template <class T = float> T *alloc(size_t count) { return static_cast<T *>(allocate(count * sizeof(T))); }
    template <class T = float> T *alloc_host(size_t count) { return static_cast<T *>(allocate_host(count * sizeof(T))); }
    const void *upload(const void *src, size_t bytes);
    void load_weights(const GgufFile &g);
    void setup_experts(const GgufFile &g, size_t budget, size_t keep_free);
    void fit_host_tier(size_t extra_host_need = 0, bool allow_reattach = true);
    void fit_host_tier_for_request(size_t extra_host_need = 0);
    size_t current_peer_drip_budget() const;
    void shrink_host_rows();
    Ds41WorkShape work_shape() const;
    int request_cand_stride(size_t absolute_end) const {
        return ds41_prefill_candidate_stride(block_stride, cfg.candidate_block_size, absolute_end);
    }
    bool prefill_work_fits(int win_cap, int cand_stride) const {
        if (!pf_work || pf_work->win_cap < win_cap) return false;
        if (!cand_stride) return true;
        return pf_work->cand && pf_work->cand_bytes >= size_t(win_cap) * size_t(cand_stride);
    }
    size_t work_bytes_for(int w, int cand_stride = -1) const;
    void plan_layer_major(size_t keep_free);
    Ds41PrefillWork &ensure_prefill_work(int win_cap, int cand_stride);
    Ds41PrefillBorrow acquire_prefill_work(int win_cap, int cand_stride);
    void release_prefill_borrow(Ds41PrefillBorrow &borrow, bool allow_refill);
    void seed_refill(int l, const std::vector<int> &experts);  // load the hottest now, queue the rest (drip_refill)
    void fail_prefill_setup(Ds41PrefillBorrow &borrow);
    int drip_refill_quietly(size_t budget);
    bool prefill_step(bool defer_hook_error);  // spec_prefill_step; generate_spec defers a first-token hook error
    bool use_layer_major(size_t n) const { return n > size_t(chunk) && pf_window >= 2 * chunk; }
    void allocate_state();
    bool dequant_once(const Mat &w);
    void project_with_dequant(const Mat &w, const float *input, float *output, int n, bool already_dequantized);
    void project_with_half_in(const Mat &w, const float *input_f32, const __half *input_h, float *output, int n);
    void project_with_half_weights(const Mat &w, const __half *w_h, const float *input, float *output, int n);
    void project(const Mat &w, const float *input, float *output, int n);
    void project_half(const Mat &w, const float *input_f32, const __half *input_h, float *output);
    void project_pair_half(const Mat &a, const Mat &b, const float *input_f32, const __half *input_h,
                           float *out_a, float *out_b);
    void prepare_into(const Ds41Mhc &w, const float *h_in, float *pre_io, float *x_out, float *mix_out,
                      float *post_out, float *comb_out, int n, bool overlap = false, __half *x_h_out = nullptr);
    void prepare_at(const Ds41Mhc &w, const float *h_in, float *pre_io, float *post_out, float *comb_out, int n);
    void compress_into(const Ds41Layer &w, int layer, const float *freq, int pos, int n,
                       const float *x_in, float *vals, float *gates, float *lat, float *ik_out,
                       const __half *x_in_h = nullptr, const int *pos_dev = nullptr);
    void compress(const Ds41Layer &w, int layer, const float *freq, int pos, int n,
                  const __half *x_in_h = nullptr, const int *pos_dev = nullptr);
    void index_select_window(const Ds41Layer &w, int layer, const float *freq, int wpos, int n,
                             const float *x_in, const float *qr_in, float *iw_out,
                             int *tk_ids, int *tk_counts, uint8_t *cand, int cand_stride,
                             const __half *x_in_h = nullptr, const int *pos_dev = nullptr, int max_valid_cap = 0);
    void attention_output_at(const Ds41Layer &w, const float *freq, int pos, int n,
                             float *att, float *mid, float *gin, float *gout, float *y_out,
                             const __half *const *oa_dq = nullptr, const __half *ob_dq = nullptr,
                             bool oa_dq_contiguous = false, const int *pos_dev = nullptr);
    void hc_post_window(const float *y_in, float *h_io, const float *post_in, const float *comb_in, int n);
    void attention(const Ds41Layer &w, int layer, int pos, int n, const __half *x_h = nullptr,
                   const int *pos_dev = nullptr, int idx_cap = 0);
    std::vector<int64_t> advance_engram_hashes(const uint32_t *ids, int n);
    void decode_shared_expert(const Ds41Layer &w, int layer, const __half *xh);
    void partition_decode_slots(const std::vector<int> &slots, const std::vector<uint8_t> &missed,
                                int *slot_buf, int *asg_buf, int &n_hit, int &n_miss) const;
    void project_experts(const Mat &g, const Mat &u, const Mat &d, const __half *xh,
                         const int *slot_ids, int n, int topk, float limit, __nv_bfloat16 *out_b);
    bool can_graph_decode_layer(const Ds41Layer &w, int layer, int pos) const;
    void forward_decode_layer_graphed(const Ds41Layer &w, int layer, int pos);
    void moe(const Ds41Layer &w, int layer, int pos, int n, bool is_prefill, const __half *x_h = nullptr);
    void seed_route_trace(uint32_t pos) noexcept;
    std::vector<int> prepare_traced_experts(int layer, int pos, const std::vector<int> &ids, bool is_prefill,
                                            int n_tokens = 1, bool defer_heat = false);
    void trace_unbanked_layer(int layer, int pos, int n, const int *device_ids, bool is_prefill) noexcept;
    void trace_prefill_layer(int layer, int pos, int n, const std::vector<int> &ids,
                             const ExpertCacheStats &before) noexcept;
    void relay_buffers(const Ds41Cut &cut, bool send, int pos, int n,
                       float *h_buf, float *pre_buf, int *tk_counts, int *tk_ids, uint8_t *cand, int cand_stride);
    void relay(const Ds41Cut &cut, bool send, int pos, int n);
    // client: the request's sampling (spec_* path); otherwise the greedy argmax of step() / Model::generate
    uint32_t pick_next_token(uint32_t token_pos, bool need_logits_on_rank0, bool client);
    void forward_verify(const uint32_t *ids, int pos, int n, uint32_t *next_out, bool client);
    void commit_verify(int k);
    void run_verify_moe(const Ds41Layer &w, int layer, int pos, int n, const __half *x_h);
    uint32_t forward(const uint32_t *ids, int pos, int n, bool sample, float *capture = nullptr,
                     bool is_prefill = false, bool need_logits_on_rank0 = true, bool client = false);
    uint32_t prefill_layer_major_window(const uint32_t *ids, int wpos, int n, int widx, bool do_sample,
                                        uint32_t cached, uint32_t full_total, Ds41PrefillWork &pf,
                                        Ds41PrefillBorrow &borrow);
    void prefill_layer_major(const uint32_t *ids, int pos, int total);
    uint32_t prefill_chunk(const uint32_t *ids, int index, int pos, int n, bool sample, bool need_logits_on_rank0 = true,
                           bool client = false);
    void finish_prefill_cancel(bool broadcast);
    uint32_t compute_resume(const std::vector<uint32_t> &ids) const;
    void record_cached(const uint32_t *ids, uint32_t pos, int n);
    void lap(Ds41Prof::Phase phase);
    ExpertCacheStats cache_stats() const { return bank ? bank->stats() : ExpertCacheStats{}; }
    void validate(const uint32_t *ids, uint32_t pos, size_t n) const;
};

// Symmetric 1-byte cancel gate shared by forward() and prefill_layer_major_window().
struct Ds41CancelGate {
    TpComm *tp = nullptr;
    bool enabled = false;
    bool sent = false;
    bool broadcast = false;
    void check();
    void commit();
    void follow();
};

}  // namespace tqllm
