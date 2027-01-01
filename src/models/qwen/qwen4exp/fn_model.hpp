#pragma once
#include <chrono>
// Flash-Next model: DecodeModel (decode, layer-major prefill, MTP drafting) and the packed expert file.
#include "fn_layers.hpp"
#include "fn_phases.hpp"
#include "expert_parallel.hpp"
#include "decode_rules.hpp"
#include "fn_cpu_experts.hpp"
#include "../../../core/tp_comm.hpp"
#include "graph_runner.hpp"
#include "core/pinned_host_cuda.hpp"
#include "dflash_kernels.cuh"
#include "cpu_pool.hpp"
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <set>
#include <thread>
using PinnedInts = tqllm::PinnedArray<int>;
inline double g_host_ms[3];  // decode host time blocked in: routed ids D2H, cache prepare, prefetch issue
void release_decode_graphs(uint64_t owner);  // fn_layer_forward.cpp: a finished model's decode graphs
void release_multi_graphs(const struct DecodeModel * owner);  // fn_step.cpp: a finished model's batched step graphs
void clear_multi_graphs_buffers();
bool is_decode_graphs_disabled(uint64_t owner);  // fn_layer_forward.cpp: OOM-disabled state
size_t decode_graph_instantiations();         // fn_layer_forward.cpp: graph execs built so far (TQLLM_DEBUG=steptrace)
namespace tqllm::flashnext {
struct GraphTestHooks {
    bool force_layer_graphs = false;
    int fail_full_step_oom = 0;
    int fail_decode_graph_oom = 0;
    int fail_mtp_graph_oom = 0;
    size_t max_graph_execs = 0;
};
inline GraphTestHooks & graph_test_hooks() {
    static GraphTestHooks h;
    return h;
}
inline bool eager_graph_debug() {
    const auto * mode = tqllm::debug_value("graphs");
    return mode && *mode == "eager";
}
inline size_t resolve_graph_cache_cap(bool is_mtp) {
    const size_t hook_cap = graph_test_hooks().max_graph_execs;
    if (hook_cap > 0) return hook_cap;
    size_t total_b = 0;
    const size_t free_b = tqllm::driver_free_bytes(&total_b);
    if (!total_b) return 0;
    const size_t base = decode_graph_cache_cap(total_b, free_b);
    return (is_mtp && base > 0) ? std::max<size_t>(6, base / 2) : base;
}
}  // namespace tqllm::flashnext
struct DecodeModel {
    const Checkpoint & cp; const Fixtures & fx; const Qwen4ExpConfig & c; int h, width;
    MixedExpertCache & experts; MixedExpertCache * mtp_experts = nullptr;
    std::vector<RecurrentState> rec; std::vector<AttentionState> att; std::vector<std::unique_ptr<Device<float>>> ple_past;
    PleTokenHistory history; int position = 0;
    bool prefetch_on = tqllm::flashnext::next_layer_prefetch(tqllm::device_caps().cc, cp.run.small_card) && !tqllm::debug_on("no_guess"); cudaStream_t copy_stream = nullptr, miss_stream = nullptr;  // TQLLM_DEBUG=no_guess: no next-layer guess copies (A/B)
    // speculative decoding: per-token rollback state, final wide residual rows of the last step, MTP head state
    bool spec = false; int spec_pos0 = 0, spec_n = 0; size_t spec_hist0 = 0;
    bool prompt_chunks = false;  // the forwards of a multi-chunk prompt's prefill are under way (tqllm::pipelined_forward)
    std::vector<std::unique_ptr<Device<float>>> ple_saved, ple_old;
    std::unique_ptr<Device<float>> pingpong[2];  // prefill residual between layers (layer scratch is reset)
    std::unique_ptr<Device<float>> res_keep;
    std::unique_ptr<Device<__nv_bfloat16>> res_keep_b;  // the layer-major prefill's BF16 wide rows (prefill_wide_bf16)  // [n][width] of the last step, persistent (grows with the prefill chunk)
    AttentionState mtp_att; std::unique_ptr<Device<float>> mtp_h;  // MTP block KV and its last wide output
    float draft_conf = 1.f;  // top probability of the last MTP draft (FnConfig::draft_tau)
    int kv_cards() const { return tqllm::flashnext::kv_world(bool(cp.run.split), cp.run.small_card, cp.run.ranges.size()); }  // measured on 24 GB cards
    // After a long prompt: the trunk's K/V pages wholly below len - keep move to pinned host memory (same addresses);
    // returns the device bytes freed. TQFN_KV_HOST_KEEP: positions kept on the device (32768); TQFN_KV_HOST=0: off.
    size_t kv_to_host(size_t keep_rows = SIZE_MAX, bool reset_gather_cache = true) {
        const size_t keep = keep_rows == SIZE_MAX ? size_t(fn_kv_host_keep(cp)) : keep_rows;
        size_t freed = 0;
        for (size_t l = 0; l <= att.size(); ++l) {  // the trunk's attention layers, then the MTP layer (index L, its own gather)
            auto & a = l < att.size() ? att[l] : mtp_att;
            const int world = kv_cards();
            if (!a.k || !a.k->vmm || !tqllm::flashnext::kv_host_moves(size_t(a.len), keep, world)) continue;
            const bool had_host = a.k->any_host() || a.v->any_host();
            const size_t cap = size_t(kv_cap(a, cp.rt.kv_capacity));
            const size_t k_row = a.k->bytes / cap, v_row = a.v->bytes / cap;
            const size_t kept = tqllm::flashnext::kv_host_keep(keep, world);
            const size_t cut_k = std::min(a.k->on_host.size(), tqllm::flashnext::kv_host_front(size_t(a.len), kept, a.k->page_rows(k_row)));
            const size_t cut_v = std::min(a.v->on_host.size(), tqllm::flashnext::kv_host_front(size_t(a.len), kept, a.v->page_rows(v_row)));
            for (size_t i = 0; i < cut_k; ++i)
                if (!a.k->on_host[i] && a.k->move(i, true)) freed += a.k->page;
            for (size_t i = 0; i < cut_v; ++i)
                if (!a.v->on_host[i] && a.v->move(i, true)) freed += a.v->page;
            if (a.k->any_host() || a.v->any_host()) {
                const bool fresh = size_t(l) >= host_gathers().size() || !host_gathers()[size_t(l)];
                make_host_gather(cp, int(l));  // decode reads these rows through it: made before the bank refill
                if (host_gather(int(l)) && (fresh || !had_host || reset_gather_cache)) reset_host_gather_cache(cp, int(l), a.k->p, nullptr);
            }
        }
        return freed;
    }
    // Between two chunks of a long prompt that the device does not hold: the oldest pages go to host memory so that the rows
    // up to rows_end fit (kv_chunk_device_rows, at most `most` rows a buffer; kv_chunk_room_pages), and unwritten device pages
    // past them; returns the bytes of written pages moved.
    size_t kv_make_room(size_t rows_end, size_t most, size_t free_bytes, size_t headroom) {
        size_t freed = 0, unwritten = 0, round_bytes = 0;
        const auto held = kv_held(round_bytes);
        const size_t device_rows = tqllm::flashnext::kv_chunk_device_rows(most, held, free_bytes, headroom);
        for (size_t l = 0; l <= att.size(); ++l) {
            auto & a = l < att.size() ? att[l] : mtp_att;
            const int cap = kv_cap(a, cp.rt.kv_capacity);
            if (!a.k || !a.k->vmm || cap <= 0) continue;
            for (KvBuf * b : {a.k.get(), a.v.get()}) {
                const auto give = tqllm::flashnext::kv_chunk_room_pages(b->on_host, size_t(std::max(0, a.len)), std::min(size_t(cap), rows_end),
                                                                        device_rows, b->bytes / size_t(cap), b->page);
                unwritten += b->unwritten_to_host(give.tail);
                for (size_t i = 0; i < give.front; ++i) {
                    if (b->on_host[i]) continue;
                    if (!b->move(i, true)) break;  // no host memory left: the host pages stay a prefix
                    freed += b->page;
                }
            }
        }
        if (tqllm::debug_on("mem") || tqllm::debug_on("fn_prefill_log"))
            std::fprintf(stderr, "tqllm: K/V room for rows up to %zu: %zu rows a buffer on the device, %.0f MB of the oldest to host memory, %.0f MB not written yet given back (%.0f MB free before)\n",
                         rows_end, device_rows, freed / 1048576.0, unwritten / 1048576.0, free_bytes / 1048576.0);
        return freed;
    }
    // Before a long prefill writes and re-reads its context: every host page back on the device (with its data, for a
    // reused prefix); returns the bytes moved. Pages that do not fit stay on the host (read over PCIe). Newest first, and
    // the first page that stays ends the walk: the host pages left are the oldest, a prefix (kv_host_is_prefix).
    // keep_free: VRAM left free for the prefill's own scratch, from the prefill plan (no fixed default: #267 follow-up).
    size_t kv_to_device(size_t keep_free) {
        size_t moved = 0;
        auto back = [&](KvBuf & b, size_t written) {
            for (size_t i = std::min(b.on_host.size(), (written + b.page - 1) / b.page); i-- > 0;) {
                if (!b.on_host[i]) continue;
                if (!(tqllm::device_free_bytes() > keep_free && b.move(i, false))) break;
                moved += b.page;
            }
        };
        for (size_t l = 0; l <= att.size(); ++l)
            if (auto & a = l < att.size() ? att[l] : mtp_att; a.k && a.k->vmm) {
                const size_t cap = size_t(kv_cap(a, cp.rt.kv_capacity));
                const size_t k_row = cap ? a.k->bytes / cap : 0, v_row = cap ? a.v->bytes / cap : 0;
                back(*a.k, size_t(std::max(0, a.len)) * k_row);
                back(*a.v, size_t(std::max(0, a.len)) * v_row);
            }
        return moved;
    }
    void ensure_kv_tail_on_device(int pos_end) {
        for (size_t l = 0; l <= att.size(); ++l) {
            auto & a = l < att.size() ? att[l] : mtp_att;
            if (!a.k || !a.k->vmm) continue;
            const int cap = kv_cap(a, cp.rt.kv_capacity);
            if (cap <= 0) continue;
            const size_t k_row = a.k->bytes / size_t(cap), v_row = a.v->bytes / size_t(cap);
            const int end = std::min(cap, pos_end);
            a.k->ensure_range_on_device(k_row, a.len, end, a.len);
            a.v->ensure_range_on_device(v_row, a.len, end, a.len);
        }
    }
    // The share rt.kv_plan_rows gives (kv_init_device_rows) on the buffers already made (#241): a long prompt raises it
    // for its prefill, its decode sets it back. Buffers made later take it in their constructor.
    void apply_kv_plan_rows() {
        const size_t keep = size_t(fn_kv_host_keep(cp));
        for (size_t l = 0; l <= att.size(); ++l) {
            auto & a = l < att.size() ? att[l] : mtp_att;
            if (!a.k || !a.k->vmm) continue;
            const int cap = kv_cap(a, cp.rt.kv_capacity);
            if (cap <= 0) continue;
            const size_t rows = kv_init_device_rows(cp, size_t(cap), keep), len = size_t(std::max(0, a.len));
            const size_t k_row = a.k->bytes / size_t(cap), v_row = a.v->bytes / size_t(cap);
            a.k->set_share(rows * k_row, len * k_row);
            a.v->set_share(rows * v_row, len * v_row);
        }
    }
    // Every VMM K/V buffer of this sequence (K and V of each attention layer and the MTP layer), and what their page
    // rounding can add (one page each)
    std::vector<tqllm::flashnext::KvHeld> kv_held(size_t & round_bytes) const {
        std::vector<tqllm::flashnext::KvHeld> bufs;
        round_bytes = 0;
        for (size_t l = 0; l <= att.size(); ++l) {
            const auto & a = l < att.size() ? att[l] : mtp_att;
            const int cap = kv_cap(a, cp.rt.kv_capacity);
            if (!a.k || !a.v || !a.k->vmm || cap <= 0) continue;
            for (const KvBuf * b : {a.k.get(), a.v.get()}) {
                bufs.push_back({b->bytes / size_t(cap), b->device_bytes(), b->page});
                round_bytes += b->page;
            }
        }
        return bufs;
    }
    // Every layer with a K/V page on the host gets its gather before the bank refill takes the free memory (decode reads
    // through it). The unwritten tail of a VMM buffer starts on the host, so a prompt below TQFN_KV_HOST_KEEP, which
    // kv_to_host skips, has one too: made at the first token instead, an 8.6K prompt on a 16 GB card ran out of memory.
    // moved_mid_prompt: kv_make_room moved pages of this prompt (kv_gathers_after_prompt).
    void make_host_kv_gathers(bool moved_mid_prompt) {
        std::vector<size_t> layers;
        for (size_t l = 0; l <= att.size(); ++l)
            if (auto & a = l < att.size() ? att[l] : mtp_att; a.k && a.v && a.k->vmm && (a.k->any_host() || a.v->any_host())) layers.push_back(l);
        tqllm::flashnext::kv_gathers_after_prompt(host_gather_oom(), moved_mid_prompt, layers, [&](size_t l) { make_host_gather(cp, int(l)); });
        // the K/V move and the buffers released since then raised kv_epoch
        for (const size_t l : layers) refresh_host_gather(cp, int(l), (l < att.size() ? att[l] : mtp_att).k->p);
    }
    size_t kv_device_bytes() const {
        size_t total = 0;
        for (size_t l = 0; l <= att.size(); ++l) {
            const auto & a = l < att.size() ? att[l] : mtp_att;
            if (a.k) total += a.k->device_bytes();
            if (a.v) total += a.v->device_bytes();
        }
        return total;
    }
    size_t kv_host_bytes() const {
        size_t total = 0;
        for (size_t l = 0; l <= att.size(); ++l) {
            const auto & a = l < att.size() ? att[l] : mtp_att;
            if (a.k) total += a.k->host_bytes();
            if (a.v) total += a.v->host_bytes();
        }
        return total;
    }
    size_t host_state_bytes() const {
        size_t total = kv_host_bytes();
        for (size_t l = 0; l <= att.size(); ++l) {
            const auto & a = l < att.size() ? att[l] : mtp_att;
            if (a.qsa) total += a.qsa->keys().host_bytes();
        }
        return total;
    }
    DecodeModel(const Checkpoint & k, const Fixtures & f, MixedExpertCache & e, size_t capacity)
        : cp(k), fx(f), c(k.config), h(c.hidden), width(c.hidden * c.hc), experts(e),
          rec(size_t(k.trunk_state_slots())), att(size_t(k.trunk_state_slots())),
          ple_past(size_t(k.trunk_state_slots())), history(c.ple, std::max<size_t>(1024, (capacity + 1023) / 1024 * 1024)),
          ple_saved(size_t(k.trunk_state_slots())), ple_old(size_t(k.trunk_state_slots())) {
        cp.preload_a8_gate_inputs();
        think_tracker.configure(cp.run.think_start >= 0 ? cp.run.think_start : cp.think_start_id,
                                cp.run.think_end >= 0 ? cp.run.think_end : cp.think_end_id);
        ck(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
        ck(cudaStreamCreateWithFlags(&miss_stream, cudaStreamNonBlocking)); experts.set_miss_stream(miss_stream);
        ck(cudaStreamCreateWithFlags(&accept_stream, cudaStreamNonBlocking));
        ck(cudaEventCreateWithFlags(&accept_fork, cudaEventDisableTiming)); ck(cudaEventCreateWithFlags(&accept_done, cudaEventDisableTiming));
        // TQLLM_DEBUG=graphs: models built at a finished model's address (address-keyed graphs were inherited there before)
        if (tqllm::debug_on("graphs") && finished_models().count(this)) {
            static int said = 0; if (said++ < 8) std::fprintf(stderr, "tqllm: DecodeModel %p reuses a finished model's address (owner %llu)\n",
                                                          static_cast<void *>(this), (unsigned long long) graph_owner);
        }
        PersistentAlloc keep; res_keep = std::make_unique<Device<float>>(size_t(64) * width); mtp_h = std::make_unique<Device<float>>(width);
        // K/V and QSA state sized by this sequence's capacity (its request, or the slot context with the prompt cache), not
        // the slot context of every sequence: np 2 on a 3090 mapped full-context K/V for each slot (11-03)
        kv_capacity = int((capacity + 1023) / 1024 * 1024);
        for (auto & a : att) a.cap = kv_capacity;
        mtp_att.cap = kv_capacity;
        // the decode norm / RoPE position tables cover this sequence (attention and indexer rotary), built here outside any capture
        tqllm_cuda::fn_rope_positions(int64_t(kv_capacity) + 64, k.rotary, k.theta, nullptr);
        tqllm_cuda::fn_rope_positions(int64_t(kv_capacity) + 64, std::min(k.rotary, 128), k.theta, nullptr);
        tqllm_cuda::fn_rope_positions(int64_t(kv_capacity) + 64, 64, k.theta, nullptr);
        {
            tqllm::GraphCachePolicy pol{};
            pol.max_slots = 0;
            tqllm::GraphRunnerHooks hooks{};
            hooks.tag = "tqllm: accept";
            hooks.drain_before_capture = false;
            hooks.log_fallback = false;
            accept_graphs.configure(pol, std::move(hooks));
        }
    }
    int kv_capacity = 0;
    tqllm::flashnext::LoopScratch loop_scratch;
    tqllm::flashnext::ThinkTracker think_tracker;
    struct SelfDraftBackup {
        std::vector<std::unique_ptr<Device<float>>> rec_state, rec_hist, ple_bufs;
        std::vector<const void *> rec_state_ptr, rec_hist_ptr;
        std::vector<int> att_len, rec_last_n;
        std::vector<size_t> qsa_len;
        size_t hist_size = 0;
        int pos = 0;
        tqllm::flashnext::ThinkTracker think;
    } draft_backup;
    bool loop_on() const { return cp.loop_adapter && cp.loop_adapter->active(); }
    int loop_passes() const { return loop_on() ? cp.loop_adapter->num_passes() : 1; }
    int state_slots() const { return cp.trunk_state_slots(); }
    int state_slot(int layer, int pass) const { return loop_on() ? cp.loop_adapter->state_slot(layer, pass, c.layers) : layer; }
    int phys_layer(int slot) const { return loop_on() ? cp.loop_adapter->phys_layer(slot, c.layers) : slot; }
    // DFlash2 feature capture (null: off): after each layer in cap_layers, every row's stream mean goes to
    // cap_out + row * cap_stride + (index in cap_layers) * hidden (BF16), for the drafter's inject
    const std::vector<int> * cap_layers = nullptr; __nv_bfloat16 * cap_out = nullptr; int64_t cap_stride = 0; int cap_skip = 0;
    bool cap_next_attn_mix = false;
    void capture(int layer, const float * res, int n);
    void capture(int layer, const __nv_bfloat16 * res, int n);
    // Static full-step CUDA graphs (1 graph for all trunk layers + output_hc_norm + output_hc_mix, keyed by (n, pos_bucket, state_ptr, hist_ptr))
    struct FullStepGraphs {
        static constexpr int kMaxN = tqllm::flashnext::kFullStepMaxN;
        static constexpr int kStepInInts = 1 + tqllm_cuda::kPleMetaInts + kMaxN;
        using Key = std::tuple<int, uint64_t, uintptr_t, uintptr_t>;
        struct Epoch {
            int bank_epoch = -1;
            uint64_t kv_epoch_gen = 0;
            const void * arena_base = nullptr;
            const void * res_keep_ptr = nullptr;
            const __nv_bfloat16 * cap_ptr = nullptr;
            bool cap_next_attn = false;
            bool operator==(const Epoch &) const = default;
        };
        int epoch = -1;
        uint64_t kv_epoch = 0;
        uint64_t kv_epoch_gen = 0;
        uint64_t state_sig = 0;
        const void * arena_base = nullptr;
        Epoch warmed_epoch{};
        bool has_warmed_epoch = false;
        std::unique_ptr<Device<float>> de, dp, out, res0;
        std::unique_ptr<Device<float>> pp[2];  // the layers' residual rows (the eager step's pingpong grows with its rows)
        std::unique_ptr<Device<int>> d_step_in, d_par, d_dep, d_tcols;
        std::unique_ptr<Device<tqllm_cuda::PathGather>> d_gdesc;
        static constexpr int kSampleMaxCand = 4096;
        static constexpr int kSampleTopkMax = 128;
        std::unique_ptr<Device<__half>> head_in;
        std::unique_ptr<Device<float>> head_out, head_scr, d_sample_params;
        std::unique_ptr<Device<int>> d_filter_rmax, d_filter_cnt;
        std::unique_ptr<Device<tqllm_cuda::FilterCand>> d_filter_cand, d_filter_topk;
        std::unique_ptr<Device<uint32_t>> d_verify_ids, head_arg_scr;
        std::unique_ptr<Device<uint8_t>> d_think_mask;
        int * h_step_in = nullptr;
        int * h_par = nullptr;
        int * h_dep = nullptr;
        uint32_t * h_verify_ids = nullptr;
        uint8_t * h_think_mask = nullptr;
        float * h_sample_params = nullptr;
        int * h_filter_cnt = nullptr;
        tqllm_cuda::FilterCand * h_filter_cand = nullptr;
        tqllm_cuda::FilterCand * h_filter_topk = nullptr;
        std::unique_ptr<tqllm_cuda::QsaBatchScratch> qsa_batch;
        std::vector<int> warmed_tags;
        tqllm::FullStepGraphRunner<Key, Epoch> runner;
        FullStepGraphs() {
            tqllm::GraphCachePolicy pol{};
            pol.disable_on_failure = true;
            tqllm::GraphRunnerHooks hooks{};
            hooks.tag = "tqllm: full-step";
            hooks.on_disable = [this] { release_buffers_unlocked(); };
            runner.configure(pol, std::move(hooks));
        }
        size_t exec_count() const noexcept { return runner.plan().live_count(); }
        bool disabled() const noexcept { return runner.disabled(); }
        void set_disabled(bool v) {
            if (v && exec_count() > 0) (void) cudaDeviceSynchronize();
            runner.set_disabled(v);
            if (v) release_buffers_unlocked();
        }
        void ensure_step_in() {
            if (!d_step_in) d_step_in = std::make_unique<Device<int>>(kStepInInts);
            if (!h_step_in) ck(tqllm::pin_host(reinterpret_cast<void **>(&h_step_in), size_t(kStepInInts) * sizeof(int)));
        }
        int * dpos_ptr() const { return d_step_in ? d_step_in->p : nullptr; }
        int * d_ple_meta_ptr() const { return d_step_in ? d_step_in->p + 1 : nullptr; }
        int * d_toks_ptr() const { return d_step_in ? d_step_in->p + 1 + tqllm_cuda::kPleMetaInts : nullptr; }
        int * h_pos_ptr() const { return h_step_in; }
        int * h_ple_meta_ptr() const { return h_step_in + 1; }
        int * h_toks_ptr() const { return h_step_in + 1 + tqllm_cuda::kPleMetaInts; }
        void clear(bool reenable = false) {
            if (exec_count() > 0) (void) cudaDeviceSynchronize();
            runner.clear(reenable);
            warmed_tags.clear();
            has_warmed_epoch = false;
        }
        void release_buffers_unlocked() {
            warmed_tags.clear();
            has_warmed_epoch = false;
            qsa_batch.reset();
            de.reset(); dp.reset(); out.reset(); res0.reset(); head_out.reset(); d_think_mask.reset();
            d_sample_params.reset(); d_filter_rmax.reset(); d_filter_cnt.reset(); d_filter_cand.reset(); d_filter_topk.reset();
            pp[0].reset(); pp[1].reset();
        }
        ~FullStepGraphs() {
            clear();
            if (h_step_in) cudaFreeHost(h_step_in);
            if (h_par) cudaFreeHost(h_par);
            if (h_dep) cudaFreeHost(h_dep);
            if (h_verify_ids) cudaFreeHost(h_verify_ids);
            if (h_think_mask) cudaFreeHost(h_think_mask);
            if (h_sample_params) cudaFreeHost(h_sample_params);
            if (h_filter_cnt) cudaFreeHost(h_filter_cnt);
            if (h_filter_cand) cudaFreeHost(h_filter_cand);
            if (h_filter_topk) cudaFreeHost(h_filter_topk);
        }
    } full_graphs;
    // Static MTP step graphs (fn_mtp.cpp mtp_batch): the embedding gather, the MTP layer and the draft head of one catch-up or
    // draft step in one launch, keyed by (rows, position bucket, sparse); the inputs and outputs live in the buffers below
    struct MtpGraphs {
        static constexpr int kMaxN = 8;
        static constexpr int kMaxChain = 4;
        using Key = std::tuple<int, int, int>;
        struct Epoch {
            int bank_epoch = -1;
            uint64_t kv_epoch_gen = 0;
            const void * arena_base = nullptr;
            int cap = 0;
            const void * att_k = nullptr;
            const void * att_v = nullptr;
            const void * dense_k = nullptr;
            const void * dense_v = nullptr;
            const void * qsa_raw = nullptr;
            bool operator==(const Epoch &) const = default;
        };
        uint64_t state_sig = 0;
        uint64_t kv_epoch = 0;
        uint64_t kv_epoch_gen = 0;
        std::unique_ptr<Device<int>> d_toks, d_pos, d_pos_chain;
        std::unique_ptr<Device<float>> d_hin, d_de, d_en, d_hn, d_cat, d_res, d_norm, d_out, d_logits, pp;
        std::unique_ptr<Device<__half>> d_head_in;
        std::unique_ptr<Device<uint32_t>> d_pack, d_chain_packs;
        std::unique_ptr<tqllm_cuda::QsaBatchScratch> qsa_batch;
        int * h_toks = nullptr, * h_pos = nullptr, * h_pos_chain = nullptr;
        float * h_de = nullptr;
        uint32_t * h_pack = nullptr, * h_chain_packs = nullptr;
        // coupled draft pick (fn_coupled_pick): the noise parameters every captured draft head reads, and their pinned source
        // (a ring: an earlier launch's upload may still be queued when the next parameters are written)
        std::unique_ptr<Device<uint32_t>> d_noise;
        std::unique_ptr<Device<float>> d_noise_scratch;
        tqllm_cuda::FnDraftNoise * h_noise = nullptr, noise_now{};
        int noise_at = 0;
        static constexpr int kNoiseRing = 8;
        const tqllm_cuda::FnDraftNoise * noise_dev() const { return reinterpret_cast<const tqllm_cuda::FnDraftNoise *>(d_noise->p); }
        tqllm::FullStepGraphRunner<Key, Epoch> step_runner;
        tqllm::FullStepGraphRunner<Key, Epoch> chain_runner;
        MtpGraphs() {
            tqllm::GraphCachePolicy pol{};
            pol.warmup_hits = 1;
            pol.disable_on_failure = true;
            auto make_hooks = [&](const char * tag, tqllm::FullStepGraphRunner<Key, Epoch> & other) {
                tqllm::GraphRunnerHooks hooks{};
                hooks.tag = tag;
                hooks.log_fallback = tqllm::debug_on("graphs");
                // Both runners share cudaStreamPerThread, which run_custom already drained before on_disable.
                hooks.on_disable = [this, &other] {
                    other.set_disabled(true);
                    qsa_batch.reset();
                };
                return hooks;
            };
            step_runner.configure(pol, make_hooks("tqllm: MTP step", chain_runner));
            chain_runner.configure(pol, make_hooks("tqllm: MTP chain", step_runner));
        }
        size_t exec_count() const noexcept { return step_runner.plan().live_count(); }
        size_t chain_exec_count() const noexcept { return chain_runner.plan().live_count(); }
        bool disabled() const noexcept { return step_runner.disabled() || chain_runner.disabled(); }
        void set_disabled(bool v) {
            if (v && (exec_count() > 0 || chain_exec_count() > 0)) (void) cudaDeviceSynchronize();
            step_runner.set_disabled(v);
            chain_runner.set_disabled(v);
            if (v) qsa_batch.reset();
        }
        void clear(bool reenable = false) {
            if (exec_count() > 0 || chain_exec_count() > 0) (void) cudaDeviceSynchronize();
            step_runner.clear(reenable);
            chain_runner.clear(reenable);
        }
        ~MtpGraphs() {
            clear();
            if (h_toks || h_de || h_pos || h_pack || h_pos_chain || h_chain_packs || h_noise) cudaStreamSynchronize(cudaStreamPerThread);
            if (h_toks) cudaFreeHost(h_toks);
            if (h_de) cudaFreeHost(h_de);
            if (h_pos) cudaFreeHost(h_pos);
            if (h_pack) cudaFreeHost(h_pack);
            if (h_noise) cudaFreeHost(h_noise);
            if (h_pos_chain) cudaFreeHost(h_pos_chain);
            if (h_chain_packs) cudaFreeHost(h_chain_packs);
        }
    } mtp_graphs;
    using AcceptGraphKey = std::pair<int, std::vector<const void *>>;
    tqllm::FullStepGraphRunner<AcceptGraphKey, uint64_t> accept_graphs;
    // accept_overlapped: the verify's state commit on its own stream (accept_done), joined into the compute stream by join_accept
    cudaStream_t accept_stream = nullptr; cudaEvent_t accept_fork = nullptr, accept_done = nullptr; bool accept_pending = false;
    bool mtp_pending = false;
    bool last_step_head_done = false;
    bool last_step_sample_head_done = false;
    int last_step_sample_topk = 0;
    bool last_multi_head_done = false;
    std::vector<int> read_multi_verify_ids(int count) const;
    void clear_accept_graphs() {
        if (accept_graphs.plan().live_count() > 0) (void) cudaDeviceSynchronize();
        accept_graphs.clear();
    }
    // decode graphs are this model's own (decode_rules.hpp GraphWarmup): a model built at a finished one's address starts afresh
    const uint64_t graph_owner = tqllm::flashnext::next_graph_owner();
    static std::set<const void *> & finished_models() { static std::set<const void *> s; return s; }
    ~DecodeModel() { release_multi_graphs(this); clear_accept_graphs(); full_graphs.clear(); mtp_graphs.clear(); release_decode_graphs(graph_owner); if (tqllm::debug_on("graphs")) finished_models().insert(this);
                     if (accept_stream) { cudaStreamSynchronize(accept_stream); tqllm_cuda::fn_gdn_release_stream(accept_stream); cudaStreamDestroy(accept_stream); }
                     if (accept_fork) cudaEventDestroy(accept_fork); if (accept_done) cudaEventDestroy(accept_done);
                     if (copy_stream) { cudaStreamSynchronize(copy_stream); cudaStreamDestroy(copy_stream); }
                     if (miss_stream) { experts.release_miss_stream(miss_stream); if (mtp_experts) mtp_experts->release_miss_stream(miss_stream);
                                        cudaStreamSynchronize(miss_stream); cudaStreamDestroy(miss_stream); } }
    void set_spec(bool on) {
        join_accept();
        if (on) {
            std::vector<tqllm_cuda::ScatterItem> items;
            for (auto & r : rec) {
                if (r.state && r.state2 && r.state->p > r.state2->p)
                    items.push_back({reinterpret_cast<const char *>(r.state->p), reinterpret_cast<char *>(r.state2->p), r.state->count * sizeof(float)});
                if (r.history && r.history2 && r.history->p > r.history2->p)
                    items.push_back({reinterpret_cast<const char *>(r.history->p), reinterpret_cast<char *>(r.history2->p), r.history->count * sizeof(float)});
            }
            if (!items.empty()) {
                tqllm_cuda::scatter_copy(items.data(), int(items.size()), cudaStreamPerThread);
                for (auto & r : rec) {
                    if (r.state && r.state2 && r.state->p > r.state2->p) std::swap(r.state, r.state2);
                    if (r.history && r.history2 && r.history->p > r.history2->p) std::swap(r.history, r.history2);
                }
            }
        }
        spec = on;
        for (auto & r : rec) r.spec = on;
    }
    bool any_host_kv() const {  // rows of this sequence on the host (unwritten host pages do not count)
        auto held = [&](const AttentionState & a) {
            const size_t cap = size_t(kv_cap(a, cp.rt.kv_capacity)), len = size_t(std::max(0, a.len));
            auto rows = [&](const auto & b) { return b && b->vmm && cap && b->holds_host_rows(b->bytes / cap * len); };
            return rows(a.k) || rows(a.v);
        };
        return std::any_of(att.begin(), att.end(), held) || held(mtp_att);
    }
    bool any_vmm_kv() const {
        auto vmm = [](const AttentionState & a) { return (a.k && a.k->vmm) || (a.v && a.v->vmm); };
        return std::any_of(att.begin(), att.end(), vmm) || vmm(mtp_att);
    }
    void reset_for_request() {
        join_accept();
        if (mtp_pending) (void) mtp_batch_end();
        if (prep_next_.valid()) prep_next_.get();
        ple_clear();
        think_tracker.reset();
        position = 0; spec = false; spec_pos0 = 0; spec_n = 0; spec_hist0 = 0; draft_conf = 1.f;
        prompt_chunks = false; keep_embeddings = false; prompt_emb.clear(); pf_borrowed.clear(); pf_refill.clear(); pf_refill_tail.clear();
        pf_refill_dirty.assign(pf_refill_dirty.size(), 0);
        cap_layers = nullptr; cap_out = nullptr; cap_stride = 0; cap_skip = 0; cap_next_attn_mix = false;
        state_cuts.clear(); cut_calls = 0; cut_fired[0] = cut_fired[1] = 0; on_state_cut = nullptr; pf_hold_next = false;
        for (auto & r : rec) {
            r.spec = false; r.last_n = 0;
            if (r.state) ck_zero(*r.state);
            if (r.history) ck_zero(*r.history);
            if (r.state2) ck_zero(*r.state2);
            if (r.history2) ck_zero(*r.history2);
        }
        for (auto & a : att) {
            a.len = 0;
            if (a.qsa) a.qsa->truncate(0);
        }
        mtp_att.len = 0;
        if (mtp_att.cap != kv_capacity) {
            mtp_att.k.reset(); mtp_att.v.reset(); mtp_att.dense_k.reset(); mtp_att.dense_v.reset(); mtp_att.qsa.reset();
            mtp_att.cap = kv_capacity;
        }
        if (mtp_att.qsa) mtp_att.qsa->truncate(0);
        history.reset();
        for (auto & p : ple_past) if (p) ck_zero(*p);
        // a kept model (one slot, fn_engine.hpp keep_for_reuse) must not carry the last request's image rows or M-RoPE table
        // captured full-step and MTP graphs bake in every buffer they touch: a kept model keeps them only while none of those
        // moved since their capture (graph_state_sig) and the banks, the arena and the RoPE table are the same (kept ones with moved buffers left
        // every later request's MTP drafts rejected on a 3090: 512 tokens took ~508 steps instead of ~219). Re-capturing
        // them cost each short request ~13 full-step captures (~60 ms of a 1.9 s answer, 3090 12-07).
        const bool had_rope = bool(rope_mm);
        clear_accept_graphs();  // they capture state buffers outside their key; a new request may reallocate those
        if (had_rope) release_multi_graphs(this);
        img_rows.clear(); img_emb.clear(); rope_mm.reset(); rope_mm_positions = 0;
        const void * arena = g_arena ? g_arena->base : nullptr;
        const uint64_t sig = graph_state_sig();
        if (tqllm::debug_on("graphs")) {  // TQLLM_DEBUG=graphs: the first buffer that moved since the last request
            static std::vector<std::pair<const char *, const void *>> last;
            const auto now = graph_state_ptrs();
            for (size_t i = 0; i < now.size() && i < last.size(); ++i)
                if (now[i].second != last[i].second) { std::fprintf(stderr, "tqllm: graph buffer moved: %s #%zu\n", now[i].first, i); break; }
            last = now;
        }
        const bool keep_full = !full_graphs.disabled() &&
                               tqllm::flashnext::keep_request_graphs(full_graphs.state_sig, sig, full_graphs.epoch, cp.rt.bank_epoch,
                                                                     full_graphs.arena_base, arena, had_rope);
        const bool has_mtp_graphs = mtp_graphs.exec_count() > 0 || mtp_graphs.chain_exec_count() > 0;
        const auto & mtp_ep = mtp_graphs.step_runner.plan().has_epoch()
                                  ? mtp_graphs.step_runner.plan().epoch()
                                  : mtp_graphs.chain_runner.plan().epoch();
        const uint64_t mtp_sig = mtp_graph_state_sig();
        const bool keep_mtp = !mtp_graphs.disabled() && has_mtp_graphs &&
                              tqllm::flashnext::keep_request_graphs(mtp_graphs.state_sig, mtp_sig, mtp_ep.bank_epoch, cp.rt.bank_epoch,
                                                                    mtp_ep.arena_base, arena, had_rope);
        if (!keep_full) {
            if (tqllm::debug_on("graphs") && full_graphs.exec_count() > 0)
                std::fprintf(stderr, "tqllm: request graphs re-captured (signature %s, banks %s, arena %s, M-RoPE %s)\n",
                             full_graphs.state_sig != sig ? "moved" : "same", full_graphs.epoch != cp.rt.bank_epoch ? "new" : "same",
                             full_graphs.arena_base != arena ? "new" : "same", had_rope ? "set" : "none");
            full_graphs.clear(/*reenable=*/true);
        }
        if (!keep_mtp) {
            mtp_graphs.clear(/*reenable=*/true);
        }
        for (size_t l = 0; l <= att.size(); ++l) {
            auto & a = l < att.size() ? att[l] : mtp_att;
            if (a.k && a.v && (a.k->any_host() || a.v->any_host())) {
                make_host_gather(cp, int(l));
                if (host_gather(int(l))) reset_host_gather_cache(cp, int(l), a.k->p, nullptr);
            }
        }
        full_graphs.kv_epoch = cp.rt.kv_epoch;
        if (keep_mtp)
            mtp_graphs.kv_epoch = cp.rt.kv_epoch;
    }
    // every buffer address a captured full-step or MTP graph may hold (the graphs are keyed by row count and position
    // bucket only): a kept model whose buffers moved re-captures
    std::vector<std::pair<const char *, const void *>> graph_state_ptrs() const {
        std::vector<std::pair<const char *, const void *>> v;
        auto add = [&](const char * what, const void * p) { v.emplace_back(what, p); };
        auto dp = [](const auto & u) -> const void * { return u ? static_cast<const void *>(u->p) : nullptr; };
        // the recurrent double buffers swap every step; the graphs are keyed by the swap's parity, so only the pair counts
        auto pair = [&](const char * what, const void * a, const void * b) { add(what, std::min(a, b, std::less<const void *>())); add(what, std::max(a, b, std::less<const void *>())); };
        add("capacity", reinterpret_cast<const void *>(uintptr_t(kv_capacity)));
        add("mtp.capacity", reinterpret_cast<const void *>(uintptr_t(kv_cap(mtp_att, kv_capacity))));
        add("full.pp", dp(full_graphs.pp[0])); add("full.pp", dp(full_graphs.pp[1])); add("mtp_h", dp(mtp_h));
        for (const auto & r : rec) {
            pair("rec.state", dp(r.state), dp(r.state2)); pair("rec.history", dp(r.history), dp(r.history2));
            add("rec.qkv_saved", dp(r.qkv_saved)); add("rec.old_history", dp(r.old_history)); add("rec.conv_saved", dp(r.conv_saved));
            add("rec.a_saved", dp(r.a_saved)); add("rec.b_saved", dp(r.b_saved)); add("rec.replay_out", dp(r.replay_out));
            add("rec.qk_ws", dp(r.qk_ws)); add("rec.gates_ws", dp(r.gates_ws));
        }
        auto att_ptrs = [&](const AttentionState & a) {
            add("att.k", dp(a.k)); add("att.v", dp(a.v)); add("att.dense_k", dp(a.dense_k)); add("att.dense_v", dp(a.dense_v));
            add("att.ik_saved", dp(a.ik_saved)); add("att.qsa.raw", a.qsa ? a.qsa->keys().raw() : nullptr);
            add("att.qsa.pooled", a.qsa ? a.qsa->keys().pooled() : nullptr); add("att.qsa.normalized", a.qsa ? a.qsa->keys().normalized() : nullptr);
        };
        for (const auto & a : att) att_ptrs(a);
        att_ptrs(mtp_att);
        for (const auto & p : ple_past) add("ple_past", dp(p));
        for (const auto & p : ple_old) add("ple_old", dp(p));
        for (const auto & p : ple_saved) add("ple_saved", dp(p));
        add("full.de", dp(full_graphs.de)); add("full.dp", dp(full_graphs.dp)); add("full.out", dp(full_graphs.out)); add("full.res0", dp(full_graphs.res0));
        add("full.d_step_in", dp(full_graphs.d_step_in)); add("full.d_par", dp(full_graphs.d_par));
        add("full.d_dep", dp(full_graphs.d_dep)); add("full.qsa_batch", full_graphs.qsa_batch.get()); add("mtp.qsa_batch", mtp_graphs.qsa_batch.get());
        add("full.head_in", dp(full_graphs.head_in)); add("full.head_out", dp(full_graphs.head_out));
        add("full.head_scr", dp(full_graphs.head_scr)); add("full.d_verify_ids", dp(full_graphs.d_verify_ids));
        add("full.head_arg_scr", dp(full_graphs.head_arg_scr)); add("res_keep", dp(res_keep));
        add("full.d_sample_params", dp(full_graphs.d_sample_params));
        add("full.d_filter_rmax", dp(full_graphs.d_filter_rmax));
        add("full.d_filter_cnt", dp(full_graphs.d_filter_cnt));
        add("full.d_filter_cand", dp(full_graphs.d_filter_cand));
        add("full.d_filter_topk", dp(full_graphs.d_filter_topk));
        if (loop_on()) {
            add("full.d_think", dp(full_graphs.d_think_mask));
            add("loop.ns", dp(loop_scratch.ns)); add("loop.na", dp(loop_scratch.na));
            add("loop.rmsa", dp(loop_scratch.rms_a)); add("loop.hlow", dp(loop_scratch.h_low));
            add("loop.delta", dp(loop_scratch.delta)); add("loop.anchor", dp(loop_scratch.anchor));
            add("loop.mfirst", dp(loop_scratch.mfirst)); add("loop.mprev", dp(loop_scratch.mprev));
            add("loop.think", dp(loop_scratch.think_mask));
        }
        return v;
    }
    static uint64_t hash_state_ptrs(const std::vector<std::pair<const char *, const void *>> & ptrs) {
        uint64_t hs = 0x9e3779b97f4a7c15ULL;
        for (const auto & [what, p] : ptrs) hs ^= uint64_t(reinterpret_cast<uintptr_t>(p)) + 0x9e3779b97f4a7c15ULL + (hs << 6) + (hs >> 2);
        return hs;
    }
    uint64_t graph_state_sig() const { return hash_state_ptrs(graph_state_ptrs()); }
    uint64_t mtp_graph_state_sig() const {
        auto dp = [](const auto & u) -> const void * { return u ? static_cast<const void *>(u->p) : nullptr; };
        return hash_state_ptrs({
            {"capacity", reinterpret_cast<const void *>(uintptr_t(kv_capacity))},
            {"mtp.capacity", reinterpret_cast<const void *>(uintptr_t(kv_cap(mtp_att, kv_capacity)))},
            {"mtp_h", dp(mtp_h)},
            {"mtp.k", dp(mtp_att.k)}, {"mtp.v", dp(mtp_att.v)},
            {"mtp.dense_k", dp(mtp_att.dense_k)}, {"mtp.dense_v", dp(mtp_att.dense_v)},
            {"mtp.ik_saved", dp(mtp_att.ik_saved)},
            {"mtp.qsa.raw", mtp_att.qsa ? mtp_att.qsa->keys().raw() : nullptr},
            {"mtp.qsa.pooled", mtp_att.qsa ? mtp_att.qsa->keys().pooled() : nullptr},
            {"mtp.qsa.normalized", mtp_att.qsa ? mtp_att.qsa->keys().normalized() : nullptr},
            {"mtp.qsa_batch", mtp_graphs.qsa_batch.get()},
        });
    }

    // One block (trunk layer 0..L-1, or the MTP block L) on n tokens; residual [n][width] is replaced.
    // a batched step over several sequences: rows [off, off + n) belong to model m (its PLE history, KV, recurrent state)
    struct Seg { DecodeModel * m; int off, n; int pos_bucket = 0; };
    // Layer-major prefill: the dense part of a layer runs on sub-chunks and stops before the routed experts, leaving its
    // rows at `off` of these whole-chunk buffers (combined residual in place of the input rows, FFN inject, FP16 FFN
    // input, routing, shared expert output); the experts then run once for the whole chunk (prefill_layer)
    // wide_b: the wide rows in BF16 storage (wide null then; layer_forward_step)
    struct PrefillSink { float * wide; float * inject; __half * xr; int * routed; float * weights, * shared_weights, * sd; int off;
                         __nv_bfloat16 * wide_b = nullptr; float * xr_f32 = nullptr; };
    int hc_path(const std::string & prefix, int n) const;
    bool prefill_wide_bf16(int sub) const;
    // --split layer: every rank must run the same forwards (same rows); a rank whose host decisions differed (draft count,
// prefill chunk) would wait for a hop that never comes, so a mismatch fails the step with the reason instead
// TQLLM_DEBUG=split: every collective of the split in order (to find where two ranks' sequences part)
static void split_trace(const char * op, uint64_t v) {
    static const bool on = tqllm::debug_on("split"); static uint64_t seq = 0;
    if (on) { std::fprintf(stderr, "SPLIT %llu %s %llu\n", (unsigned long long) seq++, op, (unsigned long long) v); std::fflush(stderr); }
}
// Pipelined prefill (head_only, chunks of kPipeRows+ rows, no DFlash2 capture): a rank sends its chunk's trunk rows from a
// staging copy on this second stream, so it starts the next chunk while the link and the next rank work on this one (2x 3090
// on 1 GbE: rank 0 waited 65 % of a 32K prefill). Every other split collective first waits for the pending send, so the
// ranks' NCCL calls never overlap.
static constexpr int kPipeRows = 256;
// `done`: after the last op on the stream; `sent`: after the last send (the staging copy waits for it); `ready`: the compute
// stream's work the next stream op must follow
struct SplitComm { cudaStream_t stream = nullptr; cudaEvent_t ready = nullptr, sent = nullptr, done = nullptr; bool pending = false, sending = false;
                   std::unique_ptr<Device<float>> staging; };
static SplitComm & split_comm() {
    static SplitComm c;
    if (!c.stream) {
        ck(cudaStreamCreateWithFlags(&c.stream, cudaStreamNonBlocking));
        for (cudaEvent_t * e : {&c.ready, &c.sent, &c.done}) ck(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
    }
    return c;
}
// the compute stream waits for every op on the split stream (before any NCCL call on the compute stream)
static void split_join() {
    auto & c = split_comm();
    if (c.pending) { ck(cudaStreamWaitEvent(nullptr, c.done, 0)); c.pending = false; }
}
// after a pipelined prefill: its staging buffer goes back to the banks (2x 3090, 128K: 316 MB held through decode)
static void split_release_staging() {
    auto & c = split_comm();
    if (!c.staging) return;
    split_join(); ck(cudaStreamSynchronize(c.stream)); c.sending = false;
    c.staging.reset();
}
static void split_check(tqllm::TpComm & tp, uint64_t v) {
    split_join();
    split_trace("check", v);
    static uint64_t * d = nullptr; if (!d) ck(cudaMalloc(&d, sizeof(uint64_t) * (1 + 8)));
    ck(cudaMemcpy(d, &v, sizeof v, cudaMemcpyHostToDevice));
    tp.all_gather(d, d + 1, sizeof v, nullptr);
    uint64_t all[8] = {}; ck(cudaMemcpy(all, d + 1, sizeof(uint64_t) * size_t(tp.world()), cudaMemcpyDeviceToHost));
    for (int i = 0; i < tp.world(); ++i)
        if (all[i] != v) throw std::runtime_error("--split layer: the ranks diverged (forward of " + std::to_string(v) + " bytes here, " +
                                                  std::to_string(all[i]) + " on rank " + std::to_string(i) + ")");
}
// the smallest value over the ranks, on every rank
static void split_min(tqllm::TpComm & tp, int * v) {
    split_join();
    split_trace("min", uint64_t(*v));
    static int * d = nullptr; if (!d) ck(cudaMalloc(&d, sizeof(int) * 9));
    ck(cudaMemcpy(d, v, sizeof(int), cudaMemcpyHostToDevice));
    tp.all_gather(d, d + 1, sizeof(int), nullptr);
    int all[8] = {}; ck(cudaMemcpy(all, d + 1, sizeof(int) * size_t(tp.world()), cudaMemcpyDeviceToHost));
    for (int i = 0; i < tp.world(); ++i) *v = std::min(*v, all[i]);
}
static void check_split_readback(tqllm::TpComm & tp) {
    if (tp.alive()) return;
    tp.shutdown();
    throw std::runtime_error("--split layer: lost the rank link during readback");
}
// the last rank's values on every rank (head_only: its draft block, picked tokens); n <= 64
static void split_from_last(tqllm::TpComm & tp, int * v, int n) {
    split_join();
    split_trace("from_last", uint64_t(v[0]));
    if (tp.world() == 2) {
        if (tp.rank() == 1) tp.ctl_send(v, sizeof(int) * size_t(n));
        else tp.ctl_recv(v, sizeof(int) * size_t(n));
        check_split_readback(tp);
        return;
    }
    static int * d = nullptr; if (!d) ck(cudaMalloc(&d, sizeof(int) * 64));
    ck(cudaMemcpy(d, v, sizeof(int) * size_t(n), cudaMemcpyHostToDevice));
    tp.broadcast(d, sizeof(int) * size_t(n), tp.world() - 1, nullptr);
    ck(cudaMemcpy(v, d, sizeof(int) * size_t(n), cudaMemcpyDeviceToHost));
    check_split_readback(tp);
}
// rank 0's values on every rank (decisions that depend on each card's free memory, e.g. the prefill chunk)
static void split_agree(tqllm::TpComm & tp, int * v, int n) {
    split_join();
    split_trace("agree", uint64_t(v[0]));
    static int * d = nullptr; if (!d) ck(cudaMalloc(&d, sizeof(int) * 16));
    ck(cudaMemcpy(d, v, sizeof(int) * size_t(n), cudaMemcpyHostToDevice));
    tp.broadcast(d, sizeof(int) * size_t(n), 0, nullptr);
    ck(cudaMemcpy(v, d, sizeof(int) * size_t(n), cudaMemcpyDeviceToHost));
    check_split_readback(tp);
}
// The trunk layers of one forward: all of them, or (--split layer) this rank's [lo, hi) between the boundary hops of the
    // residual rows (`rows()` returns the buffer the next layer reads, `bytes` its size); every rank ends with the trunk output
    // (head_only: the last rank; the ops are tqllm::trunk_ops, tests/layer_split.cpp)
    template <class Layer, class Rows> void trunk_layers(Layer && layer, Rows && rows, size_t bytes, int nrows) {
        const auto & r = cp.run;
        if (!r.split) { for (int l = 0; l < c.layers; ++l) layer(l); return; }
        tqllm::TpComm & tp = *r.split;
        const bool to_all = !r.head_only || cp.rt.rows_to_all;
        // every rank takes the same branch: the same rows, flags and capture on all of them
        const bool pipelined = tqllm::pipelined_forward(to_all, nrows, kPipeRows, prompt_chunks, cap_layers && cap_out);
        const bool skip_check = tqllm::flashnext::split_full_step_graph_ok(
            spec, true, r.head_only, tp.world(), cp.rt.rows_to_all, loop_on(), cap_layers && cap_out);
        if (!pipelined && !skip_check) split_check(tp, uint64_t(bytes));
        auto & sc = split_comm();
        if (pipelined) {  // the split stream's ops follow what the compute stream did so far (the rows buffer's last writes)
            ck(cudaEventRecord(sc.ready, nullptr)); ck(cudaStreamWaitEvent(sc.stream, sc.ready, 0));
        }
        std::vector<int> cap_owners;
        if (cap_layers && cap_out) {
            cap_owners.reserve(cap_layers->size());
            // next_attn_mix captures layer l inside layer l + 1 (fn_layer_forward.cpp); trunk_ops needs the capturing rank.
            for (int l : *cap_layers) cap_owners.push_back(cap_next_attn_mix ? l + 1 : l);
        }
        const auto ops = tqllm::trunk_ops(r.ranges, tp.rank(), to_all, cap_owners);
        // TQLLM_DEBUG=splittime: per forward of 256+ rows (prefill chunks), this rank's wait for the rows from the rank
        // before it, its own layers, and the wait for the last rank's output (syncs the device: a profile, not a run)
        static const bool timed = tqllm::debug_on("splittime");
        const bool tm = timed && nrows >= 256;
        using clk = std::chrono::steady_clock;
        clk::time_point t0, t1, t2;
        if (tm) { ck(cudaDeviceSynchronize()); t0 = t1 = clk::now(); }
        // DFlash2 feature rows: [nrows][h] of a target layer, strided in cap_out, staged contiguous for the link
        static std::unique_ptr<Device<__nv_bfloat16>> tmp;
        const size_t need = size_t(nrows) * size_t(h), fbytes = need * sizeof(__nv_bfloat16);
        const size_t pitch = size_t(cap_stride) * sizeof(__nv_bfloat16), frow = size_t(h) * sizeof(__nv_bfloat16);
        auto feat_slot = [&](int i) { return cap_out + size_t(i) * size_t(h); };
        auto stage_out = [&](int i) { ck(cudaMemcpy2DAsync(tmp->p, frow, feat_slot(i), pitch, frow, size_t(nrows), cudaMemcpyDeviceToDevice, nullptr)); };
        auto stage_in = [&](int i) { ck(cudaMemcpy2DAsync(feat_slot(i), pitch, tmp->p, frow, frow, size_t(nrows), cudaMemcpyDeviceToDevice, nullptr)); };
        // the lent banks' queued experts (drip_refill) go while this rank waits for the others: before it posts the receive
        // of the rows (the ranks before it run their layers) and after it sent them on (the ranks after it run theirs), so
        // neither the copies nor the host's ~5 us per piece sit on this rank's own layers, head or drafts
        const bool drip = spec && !pipelined && nrows <= tqllm::flashnext::kDripRows && experts.refill_queued();
        for (const auto & op : ops) {
            if (drip && op.kind == tqllm::TrunkOp::recv_rows) experts.drip_refill(tqllm::flashnext::kDripBytes);
            if ((op.kind == tqllm::TrunkOp::send_feat || op.kind == tqllm::TrunkOp::recv_feat || op.kind == tqllm::TrunkOp::bcast_feat) &&
                (!tmp || tmp->count < need)) { PersistentAlloc keep; tmp = std::make_unique<Device<__nv_bfloat16>>(need); }
            switch (op.kind) {
            case tqllm::TrunkOp::recv_rows:
                if (!pipelined) { if (spec) tqllm::flashnext::Phases::get().mark("pre-recv"); tp.recv(rows(), bytes, op.peer, nullptr); if (spec) tqllm::flashnext::Phases::get().mark("recv"); break; }
                tp.recv(rows(), bytes, op.peer, sc.stream);
                ck(cudaEventRecord(sc.done, sc.stream)); sc.pending = true;
                ck(cudaStreamWaitEvent(nullptr, sc.done, 0));
                break;
            case tqllm::TrunkOp::layers:
                if (tm) { ck(cudaDeviceSynchronize()); t1 = clk::now(); }
                for (uint32_t l = r.lr.lo; l < r.lr.hi; ++l) layer(int(l));
                if (spec && !pipelined) tqllm::flashnext::Phases::get().mark("layers");
                if (tm) { ck(cudaDeviceSynchronize()); t2 = clk::now(); }
                break;
            case tqllm::TrunkOp::send_rows: {
                const size_t floats = (bytes + 3) / 4;
                if (pipelined && (!sc.staging || sc.staging->count < floats)) {
                    try { PersistentAlloc keep; sc.staging.reset(); sc.staging = std::make_unique<Device<float>>(floats); }
                    catch (const std::exception &) { cudaGetLastError(); sc.staging.reset(); }
                }
                if (!pipelined || !sc.staging) { split_join(); tp.send(rows(), bytes, op.peer, nullptr); if (spec) tqllm::flashnext::Phases::get().mark("sent"); if (drip) experts.drip_refill(tqllm::flashnext::kDripBytes); break; }
                if (sc.sending) ck(cudaStreamWaitEvent(nullptr, sc.sent, 0));  // the previous chunk left the staging buffer
                ck(cudaMemcpyAsync(sc.staging->p, rows(), bytes, cudaMemcpyDeviceToDevice, nullptr));
                ck(cudaEventRecord(sc.ready, nullptr));
                ck(cudaStreamWaitEvent(sc.stream, sc.ready, 0));
                tp.send(sc.staging->p, bytes, op.peer, sc.stream);
                ck(cudaEventRecord(sc.sent, sc.stream)); ck(cudaEventRecord(sc.done, sc.stream));
                sc.pending = sc.sending = true;
                break;
            }
            case tqllm::TrunkOp::bcast_rows: tp.broadcast(rows(), bytes, op.peer, nullptr); if (spec && !pipelined) tqllm::flashnext::Phases::get().mark("bcast"); break;
            case tqllm::TrunkOp::send_feat: stage_out(op.feat); tp.send(tmp->p, fbytes, op.peer, nullptr); break;
            case tqllm::TrunkOp::recv_feat: tp.recv(tmp->p, fbytes, op.peer, nullptr); stage_in(op.feat); break;
            case tqllm::TrunkOp::bcast_feat:
                if (op.peer == tp.rank()) stage_out(op.feat);
                tp.broadcast(tmp->p, fbytes, op.peer, nullptr);
                if (op.peer != tp.rank()) stage_in(op.feat);
                break;
            }
        }
        if (tm) {
            ck(cudaDeviceSynchronize());
            const auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            std::fprintf(stderr, "SPLITTIME rank %d rows %d wait_in %.1f layers %.1f wait_out %.1f ms\n", tp.rank(), nrows, ms(t0, t1), ms(t1, t2),
                         ms(t2, clk::now()));
        }
    }
    void layer_forward(int layer, std::unique_ptr<Device<float>> & residual, int n, const float * ple_rows,
                       AttentionState * attn, MixedExpertCache & cache, const std::vector<Seg> * segs = nullptr,
                       const PrefillSink * sink = nullptr, const int * d_pos = nullptr, int d_pos_max = 0,
                       const int * d_par = nullptr, const int * d_dep = nullptr, int state_slot = -1, int loop_pass = 0);
    void layer_forward_step(int layer, std::unique_ptr<Device<float>> & residual, int n, const float * ple_rows,
                            AttentionState * attn, MixedExpertCache & cache, const std::vector<Seg> * segs,
                            const PrefillSink * sink, bool plain, const int * d_pos = nullptr, int d_pos_max = 0,
                            float * out_res = nullptr, tqllm_cuda::QsaBatchScratch * qsa_batch_in = nullptr,
                            const int * d_par = nullptr, const int * d_dep = nullptr, int state_slot = -1, int loop_pass = 0);

    // Layer-major prefill: staging banks for the experts a layer's cache bank does not hold, filled by the copy engine.
    // The next layer's first two groups are queued before its routing is known (its non-resident experts by id), so
    // they land while this layer finishes and the next one runs its attention / recurrence; the rest of its plan is the
    // routed experts the bank does not hold. Shared by every sequence (one copy stream).
    struct PrefillStage {
        int K = 0; size_t half_bytes = 0; char * half[2] = {nullptr, nullptr};
        cudaStream_t copy = nullptr; cudaEvent_t ready[2] = {}, done[2] = {};
        PinnedInts idx_host, ids_host;
        struct CompactWave { bool compact = false; size_t piece_off[3] = {}, meta_off[3] = {}; };
        CompactWave wave[2] = {};
        std::vector<tqllm::StagedBlock<uint64_t>> meta_ring;
        const MixedExpertCache * cache = nullptr; int layer = -1; std::vector<int> plan; int issued = 0;  // copies queued ahead
        double copy_bytes = 0;
        // experts read from the GGUF on demand: the routed experts the host tier lacks are read into this pinned ring (one
        // half per staging half), so a prompt's stream never evicts the tier
        tqllm::StagedBlock<char> ring[2];
        size_t ring_half_bytes() const { return std::min(ring[0].host.size(), ring[1].host.size()); }
        int half0 = 0;  // layer-outer prefill: one group per layer, the layers alternate halves (layer & 1)
        // layer-outer prefill: the next layer's experts the tier lacks are read into its ring half on a thread while this
        // layer computes (pre_read[e]: expert e is in the ring)
        std::future<void> pre; int pre_layer = -1; std::vector<char> pre_read;
        // layer-outer (step_outer): ring half layer & 1 holds every streamed expert of ring_layer read so far (ring_have, by
        // expert id), so later chunks of the layer upload them again from RAM instead of the drive
        bool outer = false; int ring_layer = -1; std::vector<char> ring_have;
        const std::function<void(int, const int *, size_t, char *, size_t)> * blocks = nullptr;  // rt.expert_blocks of the running prefill
    };
    static PrefillStage & stage() { static PrefillStage st; return st; }
    std::unique_ptr<Device<float>> pf_inject, pf_weights, pf_sw, pf_sd; std::unique_ptr<Device<__half>> pf_xr, pf_ax;
    std::unique_ptr<Device<float>> pf_xr_f32;
    std::unique_ptr<Device<int>> pf_routed, pf_idx; std::unique_ptr<Device<__nv_bfloat16>> pf_eg, pf_eu, pf_ed;
    // TQFN_PREFILL_INT8: int8 activations for the layer-major expert GEMMs (per-32-block scales, per-16 sums)
    std::unique_ptr<Device<int8_t>> pf_xq, pf_axq; std::unique_ptr<Device<float>> pf_xs, pf_axs; std::unique_ptr<Device<int16_t>> pf_xsum, pf_axsum;
    std::vector<char> pf_borrowed;  // layers whose bank was evicted for this prefill: experts from staging, no bank created
    std::map<int, std::vector<int>> pf_refill;  // borrowed layer -> tail-weighted routed experts for selective refill
    std::map<int, size_t> pf_refill_tail;       // borrowed layer -> distinct experts routed in the prompt tail
    std::unique_ptr<Device<int>> pf_refill_dev; // [layers][2][experts]: GPU-counted (cnt, tail) for gpu_staged_pass
    std::vector<char> pf_refill_dirty;
    void sync_refill_counts(const MixedExpertCache & cache);
    template<class T> static void grow(std::unique_ptr<Device<T>> & d, size_t count) {
        if (!d || d->count < count) { PersistentAlloc keep; d.reset(); d = std::make_unique<Device<T>>(count); }
    }
    static size_t align256(size_t x) { return (x + 255) / 256 * 256; }
    // offsets of the six expert pieces (gate/up/down data + aux) in a staging bank of K experts of this layer
    static void stage_offsets(const MixedExpertCache::BankLayout & lay, int K, size_t off[6]) {
        size_t o = 0; for (int i = 0; i < 6; ++i) { off[i] = o; o += align256(size_t(K) * lay.piece[i]); }
    }
    // the layer's copy plan (sorted): experts its bank does not hold (all of them before the bank exists)
    static std::vector<int> stage_plan(const MixedExpertCache & cache, int layer);
    static void stage_alloc(PrefillStage & st, size_t need, int K);
    // copy group g of the plan into staging bank g & 1 once the compute stream is done with it (runs of consecutive ids:
    // one 2D copy per piece)
    static void stage_upload(PrefillStage & st, MixedExpertCache & cache, int layer, int g);
    // start the copies of `layer` (plan + first two groups) unless they are already queued
    static void stage_begin(PrefillStage & st, MixedExpertCache & cache, int layer);
    // layer-outer prefill with a host tier: start reading `layer`'s missing experts into its ring half now
    static void stage_prefetch(PrefillStage & st, MixedExpertCache & cache, int layer);
    // layer-outer, a chunk after the layer's first: its groups staged again (from the tier and the ring) when the layer
    // has more than one group
    static void stage_restart(PrefillStage & st, MixedExpertCache & cache, int layer);
    // Hands back what only layer-major prefill uses (its buffers, both staging banks, the pool's free blocks): the MTP
    // catch-up and decode that follow then have that memory, e.g. for their expert banks (plain cudaMalloc).
    void release_prefill();
    // One trunk layer for a whole prefill chunk (rows of `wide`, replaced in place): the dense part in sub-chunks of
    // --prefill-sub tokens (KV, recurrent and PLE state carried in order), then the routed experts once for every row:
    // the ones in the layer's cache bank run from it (nothing is evicted), the others from the staging banks.
    // wide_b: BF16 wide rows instead of `wide` (null then)
    void prefill_layer(int layer, float * wide, int n, const float * ple_rows, MixedExpertCache & cache, AttentionState * att_override = nullptr,
                       __nv_bfloat16 * wide_b = nullptr, int state_slot = -1, int loop_pass = 0, int next_layer = -2);

    // The host side of a chunk: token embeddings and per-layer embeddings gathered from the mapped files (the PLE history is
    // appended here, so chunks must be prepared in prompt order). A multi-chunk prefill prepares the next chunk on a thread
    // while the current one runs on the GPU (step(tokens, &next)); the gathers were 0.25 s of GPU idle per 16K chunk.
    struct HostPrep { std::vector<int> tokens; std::vector<float> embedding, ple; size_t hist0 = 0; };
    // skip_rows: card_gathers_rows() of the moment the prep was asked for; the function may run on a thread (prepare_next)
    HostPrep prepare_host(const std::vector<int> & tokens, const std::vector<int> * parents, bool skip_rows);
    bool card_gathers_rows() const {
        return tqllm::flashnext::card_gathers_rows(cp.gpu_embd() != nullptr, bool(cp.run.split), bool(cp.rt.hot_map), !img_rows.empty(), keep_embeddings);
    }
    void prepare_next(std::vector<int> tokens);
    HostPrep take_prep(const std::vector<int> & tokens);  // prep_next_ when it was made for these tokens, else made now
    std::future<HostPrep> prep_next_;
    // The next verify block's PLE rows, gathered token by token while the GPU runs the MTP catch-up and drafts (each step's
    // last token was ~120 us of host gather with the GPU idle before the trunk): ple_queue a token whose rows the next
    // MTP wait gathers (ple_gather_queued), step() takes the rows of the block's leading tokens (ple_take)
    std::vector<int> ple_tokens_, ple_queued_; size_t ple_hist0_ = 0; std::vector<float> ple_rows_;
    void ple_clear() { ple_tokens_.clear(); ple_queued_.clear(); ple_rows_.clear(); }
    void ple_queue(int token) { if (ple_tokens_.empty() && ple_queued_.empty()) ple_hist0_ = history.size(); ple_queued_.push_back(token); }
    void ple_gather_queued();
    size_t ple_take(const std::vector<int> & tokens, size_t hist0, std::vector<float> & rows);
    bool keep_embeddings = false;      // a multi-chunk prefill keeps the prompt's embeddings for the MTP catch-up
    // [prompt tokens][hidden] fp32 while keep_embeddings; left uninitialised so each chunk's rows are first touched by the
    // copy thread, not the launching thread (150 MB of page faults per 16K chunk held the GPU idle ~0.1 s per chunk)
    struct HostRows { std::unique_ptr<float[]> p; size_t n = 0; int pos0 = 0;
                      void alloc(size_t k, int base = 0) { p.reset(new float[k]); n = k; pos0 = base; }
                      void clear() { p.reset(); n = 0; pos0 = 0; }
                      size_t size() const { return n; } const float * data() const { return p.get(); } } prompt_emb;
    // Image prompts: prompt positions [at, at + n) take rows row0.. of img_emb ([rows][hidden] fp32) as their embeddings
    // (prepare_host) and hash as the PLE image token; rope_mm is this sequence's M-RoPE table (fn_rope_table_mrope) over
    // rope_mm_positions K/V positions, set as the RoPE override around its prefill and decode steps (RopeScope)
    std::vector<tqllm::flashnext::ImageRows> img_rows; std::vector<float> img_emb;
    std::unique_ptr<Device<float2>> rope_mm; int64_t rope_mm_positions = 0;
    // the RoPE override of a sequence with images for the scope's life (nothing for a text-only sequence)
    struct RopeScope {
        bool on = false;
        explicit RopeScope(const DecodeModel * m) : on(m && m->rope_mm) {
            if (on) tqllm_cuda::fn_set_rope_override(m->rope_mm->p, m->rope_mm_positions, m->cp.rotary, m->cp.theta); }
        ~RopeScope() { if (on) tqllm_cuda::fn_set_rope_override(nullptr, 0, 0, 0.f); }
        RopeScope(const RopeScope &) = delete; RopeScope & operator=(const RopeScope &) = delete;
    };

    // Runs n new tokens through the trunk; returns the head-input rows [n][hidden]; keeps the wide rows in res_keep.
    // next: the tokens of the chunk that follows (its host prep starts now, on a thread).
    bool gpu_ple_active() const { return cp.run.owns_ple(c) && cp.gpu_ple() != nullptr; }
    bool gpu_prefill_prep_active() const { return card_gathers_rows() && gpu_ple_active(); }
    std::unique_ptr<Device<float>> step(const std::vector<int> & tokens, const std::vector<int> * next = nullptr,
                                        HostPrep * prepared = nullptr, bool greedy_head = false, int run_passes = -1,
                                        float sample_temp = 0.f, int sample_topk = 0);
    std::vector<int> self_draft(int first_token, int count, int draft_passes = 1);
    std::unique_ptr<Device<float>> step_tree(const std::vector<int> & tokens, const std::vector<int> & parents,
                                             const std::vector<int> & depths, bool greedy_head = false,
                                             float sample_temp = 0.f, int sample_topk = 0);
    // Layer-outer prefill of consecutive chunks (each of 256+ tokens, in prompt order; experts read from the GGUF on
    // demand): every layer runs over all chunks before the next layer starts, so a layer's streamed experts are read once
    // per prompt instead of once per chunk (a 16K chunk streamed ~24 GB from a SATA drive). The same (layer, chunk) calls
    // as step() per chunk, with the same rows, positions and carried state: the same output. Each chunk's wide rows stay
    // on the device (BF16 when the layers take them) between layers. done(c, head_rows): after the last layer, chunk c's
    // final rows are in res_keep and head_rows its [n][hidden] head input, in chunk order.
    void step_outer(const std::vector<std::vector<int>> & chunks, const std::function<void(size_t, const Device<float> &)> & done);
    // a turn's kept states inside a chunk (turn_grid_kept_at / turn_block_kept_at): prefill_layer calls on_state_cut(layer,
    // which) once rows [0, offset) of the chunk have run through the layer's mixer, at a sub-chunk boundary; cut_calls /
    // cut_fired count the trunk layers that ran / took it
    std::vector<std::pair<int, int>> state_cuts; int cut_calls = 0, cut_fired[2] = {0, 0}; std::function<void(int, int)> on_state_cut;
    bool pf_hold_next = false;  // step_outer: a layer's staged experts stay for the next chunk (no next-layer prefetch yet)

    // One verify pass over several sequences (this model first): row-independent work (projections, router, experts)
    // runs once for all rows, PLE history and the attention / recurrent cores run per sequence. Returns the head-input
    // rows of every sequence, concatenated in the order given; each model keeps its wide rows in res_keep.
    std::unique_ptr<Device<float>> step_multi(const std::vector<DecodeModel *> & ms, const std::vector<std::vector<int>> & toks, bool greedy_head = false);

    // Keep the first m of the last step's n tokens (speculative verify): restore every carried state to token m-1.
    void accept(int m);
    // accept on accept_stream: the replay of the carried states runs beside the MTP catch-up and drafts, which read none of
    // those states; the compute stream waits for it at join_accept (the next step joins it too). Same kernels and inputs as
    // accept, so the same bits.
    void accept_overlapped(int m);
    void join_accept() { if (accept_pending) { ck(cudaStreamWaitEvent(cudaStreamPerThread, accept_done, 0)); accept_pending = false; } }
    // Keep the tree path nodes `path` (`path[0] == 0`, strictly increasing): compact KV/saves and replay carried states.
    void accept_tree(const std::vector<int> & path, const std::vector<int> & tree_tokens = {}, bool overlapped = false);
    // accept for several sequences of one batched verify: every row copy in one launch and, per GDN layer, one replay for
    // all sequences that rolled back (the same bits as accept per sequence)
    static void accept_multi(const std::vector<std::pair<DecodeModel *, int>> & accepts, bool overlapped = false);

    // MTP block on n (token, wide residual) pairs: appends n MTP KV entries; returns the argmax after the last pair and
    // keeps its wide output in mtp_h (input of the next chained draft).
    int mtp_batch(const std::vector<int> & tokens, const float * h_rows, int first_prompt_token = -1);
    int mtp_batch_graph(const std::vector<int> & tokens, const float * h_rows, int first_prompt_token);
    bool mtp_batch_async(const std::vector<int> & tokens, const float * h_rows);
    int mtp_batch_end();
    // The prompt's MTP keys and values without the rest of the MTP layer. The catch-up uses only the last position's MTP
    // output (the first draft), and the attention keys / values of a row depend on that row's input alone, so the other
    // rows need no attention, experts or head. Rows go in 2048-row pieces; the caller runs mtp_batch on the last position.
    // Changes drafts at most (the GEMMs may round differently), never the output.
    void mtp_kv_prefill(const std::vector<int> & tokens, const float * h_rows, int first_prompt_token, const float * emb);
    struct MtpEmbPinned { float * pin[2] = {}; cudaEvent_t done[2] = {}; };
    static MtpEmbPinned & mtp_emb_pinned(int h);
    // mtp_batch for a long run of prompt positions: the MTP layer runs layer-major (routed experts staged from the pinned
    // MTP copy once per call, grouped GEMMs) instead of in batches small enough for the MTP cache. Same positions, same
    // order; the GEMM path may round differently, which can change drafts but never the output.
    // emb: the tokens' embeddings already on the host ([n][hidden] fp32, from the trunk's prep) instead of a gather
    int mtp_prefill(const std::vector<int> & tokens, const float * h_rows, const float * emb = nullptr);
    // Chained draft from the MTP's own last output; its KV entry is dropped (the next catch-up recomputes it).
    int mtp_chain(int token);
    // mtp_batch over several sequences (this model first): one MTP-layer pass, per-sequence MTP KV and mtp_h. Returns each
    // sequence's argmax after its last pair. Sequences are grouped so the routed experts of a group fit the MTP cache.
    std::vector<int> mtp_batch_multi(const std::vector<DecodeModel *> & ms, const std::vector<std::vector<int>> & toks,
                                     const std::vector<const float *> & hs);
    // Drafts d2..dD from d1 for several sequences at once (same chain as mtp_drafts, one MTP pass per chain step).
    std::vector<std::vector<int>> mtp_drafts_multi(const std::vector<DecodeModel *> & ms, const std::vector<int> & d1, int count);

    // Drafts d2..dD from d1: each chain step sees the previous drafts' MTP KV; all chain entries are dropped at the end.
    bool mtp_draft_chain_graph(int d1, int steps, std::vector<int> & out, float tau);
    std::vector<int> mtp_drafts(int d1, int count);
    // Sampled requests: the next MTP draft launches pick by the target's own Gumbel noise (fn_coupled_pick) for output
    // index `pos` (the first draft of the launch; a chain's later drafts pos + 1, ...). on = false: argmax drafts. Only the
    // captured draft graphs read it; eager draft steps stay argmax (still exact, fewer drafts kept).
    void set_draft_noise(bool on, uint64_t seed, uint32_t pos, float temp, float log_cut);

    // Router logits [n][experts + 1] (last = shared-expert gate). BF16 router weights: per-token GEMVs on the raw weights.
    void router(const std::string & prefix, const float * x, float * logits, int n);
    // stream-ordered on the thread's default stream (capturable; a device-to-device copy never waited for the host anyway)
    static void ck_zero(Device<float> & d) { ck(cudaMemsetAsync(d.p, 0, d.count * sizeof(float), nullptr)); }
    static void ck_copy(Device<float> & dst, const Device<float> & src) { ck(cudaMemcpyAsync(dst.p, src.p, src.count * sizeof(float), cudaMemcpyDeviceToDevice, nullptr)); }
    static void ck_copy_n(Device<float> & dst, const float * src, size_t count) { ck(cudaMemcpyAsync(dst.p, src, count * sizeof(float), cudaMemcpyDeviceToDevice, nullptr)); }
};
// --split experts: Flash-Next's expert shard for the model-independent ExpertParallel (src/experts/expert_parallel.hpp)
tqllm::ExpertShard flashnext_expert_shard(const Checkpoint & cp, MixedExpertCache & cache);

// The packed expert file (TQFNEXP1 / TQFNEXPT), its reader and the per-expert repack are shared components now
// (src/experts/packed_experts.hpp): GLM-5.3-Flash writes and reads the same file. These are the Checkpoint-shaped
// wrappers the Flash-Next engine and tqfn-stage call.
inline std::array<int, 3> expert_u4h_ids(const Checkpoint & checkpoint, int layer) {
    return tqllm::expert_u4h_ids(checkpoint.expert_payload(layer, 0), checkpoint.config.hidden, checkpoint.config.expert_ff);
}
inline std::array<int, 3> expert_tile_bpbs(const Checkpoint & checkpoint, int layer) {
    return tqllm::expert_tile_bpbs(checkpoint.expert_payload(layer, 0), checkpoint.config.hidden, checkpoint.config.expert_ff);
}
inline std::array<std::vector<char>, 6> repack_expert(const Checkpoint & checkpoint, int layer, int id, bool tiled) {
    return tqllm::repack_expert(checkpoint.expert_payload(layer, id), checkpoint.config.hidden, checkpoint.config.expert_ff,
                                tiled);
}
// The packed experts built in pinned host memory from the GGUF: the bytes tqfn-pack writes (untiled), without the file.
// Only layers [lo, hi) are held (--split layer: this rank's trunk layers; each rank held all 48 layers, 2 x 51 GB on a
// 124 GB 2x RTX 4090 host, and the per-layer token embedding pages were pushed out: decode 15-73 tok/s, a rank OOM-killed).
// pack_layout: its sizes only; build_packed: the experts written into `host` (pe.bytes, pinned).
inline PackedExperts pack_layout(const Checkpoint & checkpoint, int lo = 0, int hi = 1 << 30) {
    const auto & c = checkpoint.config; PackedExperts pe; pe.layers = c.layers; pe.experts = c.experts; pe.sizes.resize(size_t(c.layers));
    pe.lo = std::max(0, lo); pe.hi = std::min(c.layers, hi);
    uint64_t off = 0;
    for (int l = 0; l < c.layers; ++l) {
        const auto parts = repack_expert(checkpoint, l, 0, false); uint64_t b = 0;
        for (int k = 0; k < 6; ++k) { pe.sizes[size_t(l)][size_t(k)] = parts[size_t(k)].size(); b += parts[size_t(k)].size(); }
        pe.base.push_back(off); pe.block.push_back(b); off += b * uint64_t(c.experts);
    }
    const auto span = packed_span(pe.base, pe.block, c.experts, pe.lo, pe.hi);
    pe.bytes = size_t(span.second - span.first); return pe;
}
inline PackedExperts build_packed(const Checkpoint & checkpoint, int threads, PackedExperts pe, char * host) {
    const auto & c = checkpoint.config; const auto span = packed_span(pe.base, pe.block, c.experts, pe.lo, pe.hi);
    char * origin = host - span.first;  // map + base[l] for the held layers
    std::atomic<int64_t> next{0}; const int64_t total = int64_t(pe.hi - pe.lo) * c.experts; std::vector<std::thread> pool;
    for (int t = 0; t < std::max(1, threads); ++t) pool.emplace_back([&] {
        for (int64_t i; (i = next++) < total;) {
            const int l = pe.lo + int(i / c.experts), e = int(i % c.experts);
            const auto parts = repack_expert(checkpoint, l, e, false); char * d = origin + pe.base[size_t(l)] + uint64_t(e) * pe.block[size_t(l)];
            for (int k = 0; k < 6; ++k) {
                require(parts[size_t(k)].size() == pe.sizes[size_t(l)][size_t(k)], "expert layout varies within a layer");
                std::memcpy(d, parts[size_t(k)].data(), parts[size_t(k)].size()); d += parts[size_t(k)].size();
            }
        }
    });
    for (auto & t : pool) t.join();
    pe.map = origin; pe.tiled = false; return pe;
}
