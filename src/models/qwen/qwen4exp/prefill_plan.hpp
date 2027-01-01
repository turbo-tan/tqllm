#pragma once
// Flash-Next layer-major prefill: the memory plan.
//
// PrefillPlan is a pure function of the request and the engine parameters: how many device bytes each prefill buffer
// takes, what the chunk's peak is, and how many expert banks the request must borrow (release) before its first kernel.
// The byte-to-slot arithmetic and the ledger that owns the borrow are shared with every engine that keeps expert banks and
// live in src/experts/expert_bank_plan.hpp; this file keeps what is Flash-Next's own buffer layout. CUDA-free, so
// tests/prefill_plan.cpp can check it on any machine.
#include "core/env_flags.hpp"
#include "expert_bank_plan.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm {

// Parse TQFN_PREFILL_INT8 (0 = off, 1 = per-32 scales, 2 = per-token scales; 3 / 4 = the same with the v3 expert GEMM).
inline int parse_prefill_int8_mode(const char * raw) noexcept {
    return int(parse_env_int(raw, 0, 0, 4));
}
inline int prefill_int8_mode() {
    static const int mode = env_flags_detail::with_env_value("TQFN_PREFILL_INT8", 0, parse_prefill_int8_mode);
    return mode;
}
inline bool volta_direct_prefill_ok(bool has_mma_m16n8, int prefill_int8, int expert_ff, int hidden) noexcept {
    return !has_mma_m16n8 && prefill_int8 == 0 && expert_ff % 8 == 0 && hidden % 8 == 0;
}

struct PrefillShape {
    int hidden = 0, hc = 0, expert_ff = 0, topk = 0, experts = 0, layers = 0;
    size_t expert_block_bytes = 0;  // one staged expert (gate + up + down, data + aux) in the bank layout
    // layers whose slots have their own size: a staging half of K experts holds the K largest, so its size is not K times one
    std::vector<std::shared_ptr<const SizedSlots>> own_sizes;
    mutable std::map<int, size_t> own_need;  // stage_half_bytes: the largest of own_sizes for a number of experts
    size_t stage_half_bytes(int K) const;
    bool wide_bf16 = false;         // DecodeModel::prefill_wide_bf16: BF16 wide rows beside res_keep
    bool fitq_input_f32 = false;    // A8 experts preserve FP32 FFN rows for A8 rounding
};

enum class PrefillExpertIo : uint8_t {
    FullIntermediates = 0,  // pf_eg, pf_eu, pf_ax (3 * A * ff * 2) + pf_ed (A * h * 2)
    DirectOut = 1,          // sm_70 ex_volta_prefill_pass: writes directly to pf_ed (A * h * 2)
};

struct PrefillSizingPolicy {
    PrefillExpertIo expert_io = PrefillExpertIo::FullIntermediates;
    int piece_tokens = 0;               // > 0: longest piece read at once (e.g. chat messages inside one chunk)
    int one_pass_max = 0;               // > 0: dense_cache = 0 when row tokens <= one_pass_max
    bool all_experts_resident = false;  // every layer holds all experts: staging needed only when banks must be lent
    bool mtp_bank_resident = false;     // 1-chunk prompt whose MTP bank is already resident in VRAM
    bool kv_inline_single_chunk = false;// 1-chunk kv_inline: MTP K/V runs per chunk inside arena, no post-trunk staging peak
    bool may_cut = false;               // a chat message or a kept state can end a piece inside a chunk
    size_t arena_now = 0;               // already-allocated arena bytes deducted from additional device bytes needed
    size_t staging_now = 0;             // already-allocated staging bytes deducted from staging
};

struct PrefillTuning {
    int chunk = 8192, sub = 2048, stage = 192;
    size_t arena_bytes = 0, dense_cache_bytes = 0;  // --prefill-arena-mb, --dense-cache-mb
    size_t fp8_gemm_bytes = 0;                      // admitted MXFP8 prefill GEMM buffers
    size_t workspace_bytes = size_t(1024) << 20;    // attention / GDN / QSA scratch the kernels allocate on first use
    size_t mtp_bank_bytes = 0;                      // the MTP layer's expert bank, built in the catch-up after the trunk
    size_t context_bytes = 0;                       // prefill_context_bytes(): the attention state the request allocates at first use
    size_t context_bytes_per_token = 0;             // extra per-token headroom on top of it (0: none)
    PrefillSizingPolicy policy{};
};

// Device bytes of one prefill chunk of n tokens (the per-chunk buffers of DecodeModel::prefill_layer and its staging).
struct PrefillChunkBytes {
    size_t tokens = 0, activations = 0, expert_io = 0, staging = 0, residual = 0, arena = 0, dense_cache = 0, fp8_gemm = 0, workspace = 0;
    size_t total() const { return activations + expert_io + staging + residual + arena + dense_cache + fp8_gemm + workspace; }
};

inline size_t align256(size_t b) { return (b + 255) / 256 * 256; }
// Bytes one layer-major staging half needs for K experts of a bank whose six pieces (gate/up/down data + aux) are `piece`
// (each piece's K copies 256-aligned, as DecodeModel::stage_offsets lays them out). The MTP layer's experts can be larger
// than the trunk's (IQ4 MTP beside a UD-IQ1_M trunk), so every upload checks this, not only the routed path (11-06).
inline size_t stage_need(const size_t piece[6], int K) { size_t o = 0; for (int i = 0; i < 6; ++i) o += align256(size_t(K) * piece[i]); return o; }
// Exact upper bound for one staging half of up to K experts in a layer with SizedSlots (no separate aux pieces): the sum
// of the K largest experts per projection (16-byte aligned, each projection 256-aligned) plus three 256-aligned uint64_t
// device offset tables (Mat::meta).
inline size_t compact_stage_need(const SizedSlots & sized, int K) {
    if (K <= 0) return 0;
    const int experts = sized.experts_count();
    const int n = std::min(K, experts);
    size_t o = 0;
    std::vector<uint32_t> vals(static_cast<size_t>(experts));
    for (int p = 0; p < 3; ++p) {
        for (int e = 0; e < experts; ++e) vals[size_t(e)] = sized.of(e)[size_t(p)];
        if (n < experts) std::nth_element(vals.begin(), vals.begin() + (experts - n), vals.end());
        size_t q_bytes = 0;
        for (int i = experts - n; i < experts; ++i) q_bytes += (size_t(vals[size_t(i)]) + 15) & ~size_t(15);
        o += align256(q_bytes);
    }
    return o + 3 * align256(size_t(K) * sizeof(uint64_t));
}
inline size_t PrefillShape::stage_half_bytes(int K) const {
    const size_t one_size = align256(size_t(K) * expert_block_bytes);
    if (own_sizes.empty()) return one_size;
    const auto [it, fresh] = own_need.try_emplace(K, one_size);
    if (fresh) for (const auto & own : own_sizes) it->second = std::max(it->second, compact_stage_need(*own, K));
    return it->second;
}
// The staged groups a layer's routed experts may run from: the plan entries stage_begin queued for THIS layer (and expert
// cache), at most issued * K. Groups queued for another layer hold that layer's bytes in its piece layout: a full-bank
// layer after a staged one (no stage_begin of its own) ran its experts from the previous layer's staging in 2.0.0
// (garbage scales where the two layers' down layouts differ, e.g. FNT8/512 after Q6_K).
inline size_t stage_kept(bool queued_for_layer, size_t plan_size, int issued, int K) {
    return queued_for_layer && issued > 0 && K > 0 ? std::min(plan_size, size_t(issued) * size_t(K)) : 0;
}
// Hyper-connection norm of a chunk: more than 64 tokens keep only row scales and a BF16 image (the mix recomputes the
// normalized rows), valid only when the mixer projections reading them (down, inject) are BF16 and so take that image;
// a quantized down / inject reads the fp32 rows.
inline bool hc_row_scales_only(int tokens, bool down_bf16, bool inject_bf16) { return tokens > 64 && down_bf16 && inject_bf16; }
// the FP16 row-scale path: the norm writes an FP16 image the mixer's projections read through FP16 copies of their weights
// (quantised, BF16 or F32 mixers alike: one stacked down + inject GEMM, an FP16 up); resident GPU projections only. It
// takes BF16 mixers too (before the BF16 row-scale path above) and F32 inject (UD files)
inline bool hc_row_scales_h(int tokens, bool mixers_have_fp16_copies, bool gpu_projections) {
    return tokens > 64 && mixers_have_fp16_copies && gpu_projections;
}
// Fast copies of the output head are extra memory: only when they and their build scratch fit beside what the plan keeps free for the
// context, the caches and the drafter. keep 0: no plan was made, no copies. A request may keep more free than the load did: the larger counts.
inline size_t head_copy_keep(size_t load_keep, size_t request_keep) { return std::max(load_keep, request_keep); }
inline bool head_copies_fit(size_t free, size_t keep, size_t copies, size_t scratch) {
    return keep > 0 && free > keep && free - keep >= copies + scratch;
}
// Their build works on kHeadBuildRows rows at a time (a multiple of 16, the tiled layout's row group). Temporary beside the copies: a
// block's quantised rows (q_row bytes each), its int8 codes and scales, and the tiling's second copy of the block (at most 4 bits a weight).
constexpr int kHeadBuildRows = 32768;
inline size_t head_build_scratch(size_t rows, size_t hidden, size_t q_row) {
    return std::min(rows, size_t(kHeadBuildRows)) * (q_row + hidden + hidden / 8 + hidden / 2);
}
// Whether the greedy token may come from 16 candidates of a 3 or 4 bit copy, scored again on the file's own weights. The right token can
// stand outside the 16, so with --exact on a Q5_K head always runs whole. (Q6_K heads use the copy in both modes, as before.)
inline bool head_shortlist_ok(bool q5, bool exact) { return !(q5 && exact); }
// Which copies of the head to build. choose: the 3-bit one the greedy token is picked from. whole / shortlist: 4-bit, for the DFlash2 drafts,
// which are checked and so cannot change the text: only the one they read (the shortlist's when there is a draft vocabulary).
struct HeadCopies { bool choose, whole, shortlist; };
inline HeadCopies head_copies(bool q5, bool exact, bool drafts, bool draft_vocab) {
    return {head_shortlist_ok(q5, exact), drafts && !draft_vocab, drafts && draft_vocab};
}
// The copy the greedy token is picked from without a drafter: the 3-bit one, or the 4-bit one (TQFN_VERIFY_HEAD=u4h, about three times as large).
inline HeadCopies verify_head_copy(bool q5, bool exact, bool k3) {
    const bool pick = head_shortlist_ok(q5, exact);
    return {pick && k3, pick && !k3, false};
}
// least / most: the smallest and the largest of the ranks' copies (0 none, 1 the 4-bit one, 2 the 3-bit one)
inline bool head_choice_agreed(int least, int most) { return least == most; }
// A head copy that finds no room is left out (the head then runs from the file's own weights); any other error stays an error.
// clear: takes back the device's pending error, so that the next check does not trip over it.
template<class F, class C> auto head_copy_or_none(F build, C clear) -> decltype(build()) {
    try { return build(); }
    catch (const std::runtime_error & e) {
        if (!std::strstr(e.what(), "out of memory")) throw;
        clear();
        std::fprintf(stderr, "tqllm: no room for a fast copy of the output head: %s\n", e.what());
        return nullptr;
    }
}
// Whether down and inject rows of two tensors may run as one matrix with the bits of the two launches: decode blocks below --dense-min
// (from there on a dense GEMM takes them, and its sums may depend on the matrix's shape). one_row_apart: this card picks another
// kernel for one row of this format by the row count.
inline bool mixer_rows_join(int tokens, int dense_min, bool one_row_apart) {
    return tokens >= 1 && tokens <= 64 && (dense_min <= 0 || tokens < dense_min) && (tokens > 1 || !one_row_apart);
}
// Whether a mixer takes the merged row-scale launches (mix_device_qdi: a norm and sums of another order than the separate launches):
// one whose file stores quantised down / inject rows merged, at every width up to 64, so a row's result does not depend on its block
// (9 to 64 rows took the separate launches before). Rows the engine stacked from two tensors never do: mix_device joins them with
// the bits of the separate launches.
inline bool hc_merged_rows(int tokens, int block_seqs, bool in_file) { return in_file && (tokens <= 64 || block_seqs > 1); }
// The layer-major expert passes' assignment lists: pass p holds W slots (slot_of[e] = the slot of expert e, -1 when the
// expert is not in that pass); at out + at[p]: W counts, then W lists of up to cap assignment indices, each ascending.
// One sweep over the A routed ids for all passes (an expert sits in at most one pass).
struct PassSlots { int W, cap; size_t at; const int * slot_of; };
inline void fill_pass_lists(const int * ids, int A, int E, const std::vector<PassSlots> & passes, int * out) {
    std::vector<int> pass_of(size_t(E), -1);
    for (size_t p = 0; p < passes.size(); ++p) {
        const auto & ps = passes[p]; std::fill(out + ps.at, out + ps.at + ps.W, 0);
        for (int e = 0; e < E; ++e) if (ps.slot_of[e] >= 0) pass_of[size_t(e)] = int(p);
    }
    for (int a = 0; a < A; ++a) {
        const int e = ids[a], p = pass_of[size_t(e)]; if (p < 0) continue;
        const auto & ps = passes[size_t(p)]; int * cn = out + ps.at, * gr = cn + ps.W; const int sl = ps.slot_of[e];
        const int k = cn[sl]++; gr[size_t(sl) * ps.cap + size_t(k)] = a;
    }
}
// the prefill scratch arena a chunk needs (per-layer temporaries of the dense sub-chunks and attention, without the QSA
// block scores the caller adds; measured 10-17: 2880 MB high-water at 16384 tokens with 2048-query blocks, ~2340 MB
// without their scores; 3519+ MB short at 32768 with 3800). 0.15 MB per token + 128 MB; an overflow falls back to the pool.
inline size_t prefill_arena_bytes(int chunk) { return (size_t(std::max(0, chunk)) * 154 / 1024 + 128) << 20; }
// The attention state a request allocates lazily during its first chunk, all sized by the context: per attention layer
// the bf16 K and V rows, the indexer's raw keys (fp32) and pooled scores; plus one QSA batch scratch shared by the layers
// (sort keys and sorted keys for sub-chunk queries x context/ratio blocks, CUB temp of the same order, selected positions).
// One attention layer's indexer keys in prefill_context_bytes (the raw-key ring and the normalized block keys)
inline size_t prefill_index_bytes(int context, int index_dim, int ratio = 4, size_t kv_pos_bytes = 0, size_t kv_host_device_rows = 0) {
    const size_t ctx = size_t(std::max(0, context)), blocks = ctx / size_t(std::max(1, ratio));
    return (kv_pos_bytes || kv_host_device_rows > 0)
        ? size_t(std::min<int64_t>(int64_t(ctx), 4168)) * size_t(index_dim) * 4 + blocks * size_t(index_dim) * 4
        : ctx * size_t(index_dim) * 4 + blocks * 4;
}
inline size_t prefill_context_bytes(int context, int sub, int attention_layers, int kv_heads, int head_dim, int index_dim, int ratio = 4, int top_k = 2048,
                                    size_t kv_pos_bytes = 0, bool include_qsa_scratch = true, size_t kv_host_device_rows = 0) {
    const size_t ctx = size_t(std::max(0, context)), blocks = ctx / size_t(std::max(1, ratio));
    const size_t kv = kv_pos_bytes ? kv_pos_bytes : 2 * size_t(kv_heads) * size_t(head_dim) * 2;
    const size_t kv_rows = kv_host_device_rows > 0 ? std::min(ctx, kv_host_device_rows) : ctx;
    const size_t idx_bytes = prefill_index_bytes(context, index_dim, ratio, kv_pos_bytes, kv_host_device_rows);
    const size_t per_layer = kv_rows * kv + idx_bytes;
    size_t scratch = 0;
    if (include_qsa_scratch) {
        const size_t width = size_t(std::min<int64_t>(int64_t(ctx), int64_t(top_k) + ratio - 1));
        // lean scratch (QsaBatchScratch::lean: top-k only): 32-bit score bits + 1024 sorted keys per query; else sort keys,
        // sorted keys and CUB temp of the same order
        const bool lean = (width - 1) / size_t(std::max(1, ratio)) + 1 <= 1024;
        const size_t items = size_t(std::max(16, sub)) * (lean ? std::max(blocks, size_t(1024)) : blocks);
        const size_t sel = lean ? items * 4 + size_t(std::max(16, sub)) * 1024 * 8 : items * 8 * 2 + items * 16;
        scratch = sel + size_t(std::max(16, sub)) * (width * 5 + 4 * 128 * 4);
    }
    return size_t(std::max(0, attention_layers)) * per_layer + scratch;
}

// GPU-resident / GPU-staged MMQ prefill routing pass (no host routing readback): up to 16K tokens when experts <= 512 (else 8K).
inline bool prefill_gpu_pass_ok(int n, int experts) noexcept {
    return n > 0 && experts > 0 && (n <= 8192 || (n <= 16384 && experts <= 512));
}

inline PrefillChunkBytes prefill_chunk_bytes(const PrefillShape & s, const PrefillTuning & t, int prompt_tokens) {
    if (s.hidden <= 0 || s.hc <= 0 || s.expert_ff <= 0 || s.topk <= 0 || t.chunk < 256 || t.stage < 1)
        throw std::invalid_argument("prefill_chunk_bytes: invalid shape or tuning");
    PrefillChunkBytes b;
    const int row_toks = t.policy.piece_tokens > 0 ? std::min(prompt_tokens, t.policy.piece_tokens) : prompt_tokens;
    const size_t n = size_t(std::min(row_toks, t.chunk)), A = n * size_t(s.topk), h = size_t(s.hidden), ff = size_t(s.expert_ff);
    b.tokens = n;
    // pf_inject f32 [n hc], pf_weights f32 [A], pf_sw f32 [n], pf_xr half [n h], pf_sd f32 [n h], pf_routed int [A],
    // pf_idx int (pass tables: 8 A, or E * (1 + rows) for a piece routed on the GPU), q8_1 tiles of the gate/up input
    // (144 bytes per 128 values). A chunk past the GPU pass's limit still leaves a tail that takes it; where a cut can
    // fall inside a chunk (may_cut) any piece up to the limit can, also in a prompt of one chunk: the limit is counted.
    const size_t gpu_idx_n = prefill_gpu_pass_ok(int(n), s.experts) ? n
        : (t.policy.may_cut || prompt_tokens > int(n)) && s.experts > 0
            ? std::min<size_t>(size_t(prompt_tokens) - (t.policy.may_cut ? 1 : n), s.experts <= 512 ? 16384 : 8192) : size_t(0);
    const size_t pf_idx_bytes = std::max(8 * A * 4, gpu_idx_n ? size_t(s.experts) * (1 + gpu_idx_n) * 4 : size_t(0));
    b.activations = n * size_t(s.hc) * 4 + A * 4 + n * 4 + n * h * 2 + n * h * 4 + A * 4 + pf_idx_bytes + n * ((h + 127) / 128) * 144;
    if (s.fitq_input_f32) b.activations += n * h * sizeof(float);  // pf_xr_f32
    // pf_eg, pf_eu bf16 [A ff], pf_ax half [A ff] (skipped on DirectOut), pf_ed bf16 [A h]
    b.expert_io = (t.policy.expert_io == PrefillExpertIo::DirectOut ? 0 : 3 * A * ff * 2) + A * h * 2;
    const size_t raw_staging = 2 * s.stage_half_bytes(t.stage);
    b.staging = raw_staging > t.policy.staging_now ? raw_staging - t.policy.staging_now : 0;
    b.residual = n * h * size_t(s.hc) * (s.wide_bf16 ? 6 : 4);  // res_keep: the chunk's wide residual rows (+ their BF16 copy)
    const int arena_toks = t.policy.piece_tokens > 0 ? std::min(t.chunk, std::max(256, t.policy.piece_tokens)) : t.chunk;
    const size_t full_arena = std::max(t.arena_bytes, prefill_arena_bytes(arena_toks));
    b.arena = full_arena > t.policy.arena_now ? full_arena - t.policy.arena_now : 0;
    b.dense_cache = (t.policy.one_pass_max > 0 && int(n) <= t.policy.one_pass_max) ? 0 : t.dense_cache_bytes;
    b.fp8_gemm = t.fp8_gemm_bytes;
    b.workspace = t.workspace_bytes;
    return b;
}

// The device room a prefill plan may use. `budget` is what the engine measured once at start with every buffer in place and
// the allocator's pool trimmed (free + expert bank bytes, rounded down to 256 MB); it is the plan's input on purpose: with
// the free memory of the moment the same prompt length took one chunk of 25600 or two of 21504 depending on what the
// previous request left behind (+-1 s of TTFT, 11-12), and since the chunk boundary decides the tokens, the text followed
// it. `have` is what the session offers now: free memory + the banks that are still resident + the cache's loader staging
// + the request's own terms (the MTP bank a multi-chunk prompt drops before the trunk, the LM heads a parked prompt frees).
// When the session cannot cover the budget at all (a leftover allocation no bank release can give back) the plan uses
// `have` and `from_budget` is false, so the engine can say so in its log.
struct PlanRoom { size_t room = 0, have = 0; bool from_budget = false; };
inline PlanRoom plan_room(size_t budget, size_t free_now, size_t banks, size_t staging, size_t mtp = 0, size_t heads = 0,
                          bool exact = false) {
    PlanRoom r; r.have = free_now + banks + staging + mtp + heads;
    const size_t want = budget + mtp + heads;
    if (budget && (r.have >= want || exact)) { r.room = want; r.from_budget = true; } else r.room = r.have;
    return r;
}

// The scratch arena a chunk and its selection block need: the measured per-token rule (prefill_arena_bytes) plus one
// block's QSA score scratch (only when QSA runs for the chunk) and headroom.
constexpr size_t kPrefillArenaHeadroom = size_t(64) << 20;
inline size_t prefill_arena_req(size_t arena_prefill, int chunk, int block, int attention_heads, size_t headroom = kPrefillArenaHeadroom,
                                bool qsa_active = true, size_t score_elem_bytes = 8) {
    const size_t qsa = qsa_active ? size_t(std::max(0, block)) * size_t(std::max(0, attention_heads)) * 2052 * score_elem_bytes : 0;
    return std::min<size_t>(arena_prefill, prefill_arena_bytes(chunk)) + qsa + headroom;
}

// The whole request: the trunk's chunk peak, the MTP catch-up that follows (trunk buffers released first), and how many
// bank bytes must be released before the trunk starts.
struct PrefillPlan {
    PrefillChunkBytes chunk;
    int chunks = 0;
    size_t trunk_peak = 0, catchup_peak = 0;
    size_t need = 0;         // device bytes the request must have free before its first kernel (peak + the prompt-length term)
    size_t release = 0;      // bank bytes to release (0: fits in the free memory as is)
    size_t host_copies = 0;  // estimated expert bytes to stream from the host (all experts once per planned pass)
};

inline const char * prefill_expert_stream_label() noexcept { return "GB of experts to stream (plan estimate)"; }

inline size_t prefill_add_sat(size_t a, size_t b) noexcept { return b > SIZE_MAX - a ? SIZE_MAX : a + b; }
inline size_t prefill_mul_sat(size_t a, size_t b) noexcept { return a && b > SIZE_MAX / a ? SIZE_MAX : a * b; }

inline PrefillPlan prefill_plan(const PrefillShape & s, const PrefillTuning & t, int prompt_tokens, size_t free_bytes) {
    if (prompt_tokens <= 0) throw std::invalid_argument("prefill_plan: no tokens");
    PrefillPlan p;
    p.chunk = prefill_chunk_bytes(s, t, prompt_tokens);
    p.chunks = (prompt_tokens + t.chunk - 1) / t.chunk;
    const auto calc_peaks = [&](size_t stg, bool keep_mtp_bank = false) {
        const size_t mtp_bank = (t.policy.mtp_bank_resident && (p.chunks == 1 || keep_mtp_bank)) ? 0 : t.mtp_bank_bytes;
        const size_t tp = p.chunk.total() - p.chunk.staging + stg;
        const size_t cp = (p.chunks == 1 && t.policy.kv_inline_single_chunk)
            ? mtp_bank + p.chunk.arena + t.workspace_bytes
            : mtp_bank + size_t(std::min(prompt_tokens, 1024)) * size_t(s.hidden) * size_t(s.hc) * 4 +
              stg + p.chunk.arena + t.workspace_bytes;
        return std::pair<size_t, size_t>{tp, cp};
    };
    const size_t ctx_total = prefill_add_sat(t.context_bytes, prefill_mul_sat(size_t(prompt_tokens), t.context_bytes_per_token));
    bool skip_staging = false;
    std::pair<size_t, size_t> peaks{0, 0};
    if (t.policy.all_experts_resident && free_bytes > 0) {
        const auto p0 = calc_peaks(0, t.policy.mtp_bank_resident);
        if (prefill_add_sat(std::max(p0.first, p0.second), ctx_total) <= free_bytes) {
            p.chunk.staging = 0;
            skip_staging = true;
            peaks = p0;
        }
    }
    if (!skip_staging) peaks = calc_peaks(p.chunk.staging, false);
    p.trunk_peak = peaks.first;
    p.catchup_peak = peaks.second;
    p.need = prefill_add_sat(std::max(p.trunk_peak, p.catchup_peak), ctx_total);
    p.release = p.need > free_bytes ? p.need - free_bytes : 0;
    p.host_copies = skip_staging ? 0 : size_t(p.chunks) * size_t(s.layers) * size_t(s.experts) * s.expert_block_bytes;
    return p;
}

// The chunk and selection block a prompt gets, and whether parking the LM heads is what would buy the whole prompt in one
// chunk: a pure function of the prompt length, the plan's room and the sizes fixed at start. The engine halves the
// selection block first (2048 -> 1024 -> 512, ~0.5 s at 32K) and then the chunk by 7/8 (every chunk streams every expert
// once, so the largest chunk that fits is the cheapest). The park probe runs once the chunk has halved below the prompt: a
// pinned 634 MB head copy costs ~1.1 s of TTFT, so it pays only when the heads' room makes the whole prompt one chunk.
// step_first (the turn grid's plan, one choice per server): before a chunk above 18432 gets block 512, the next smaller chunk is
// tried with the whole block (#387). ms a token on an RTX 5080, Qwen4-35B-A3B UD-IQ4_XS: 28672 / 512 0.157, 24576 / 2048 0.138;
// 21504 / 512 0.171, 18432 / 2048 0.165; but 15360 / 512 0.203, 13312 / 2048 0.208: a small chunk pays more for its expert pass.
// Block 1024 stays: 24576 / 1024 0.146, 21504 / 2048 0.150.
// A plan whose need is above `room` for every candidate is returned at the smallest chunk, where the caller's plan reports
// it (nothing fits: the request fails as it did before).
struct PrefillChoice { int chunk = 0, block = 0; bool park_heads = false; size_t need = 0; };
using PrefillTuningFn = std::function<PrefillTuning(int chunk, int block)>;
inline PrefillChoice prefill_choice(const PrefillShape & s, const PrefillTuningFn & tune_for, int prompt_tokens, size_t room,
                                    size_t mtp_bytes, size_t heads, int chunk0, int block0, int min_chunk = 2048, bool step_first = false,
                                    int step_block_max = 512) {
    if (prompt_tokens <= 0 || chunk0 < min_chunk) throw std::invalid_argument("prefill_choice: no tokens or no chunk");
    PrefillChoice c; c.chunk = chunk0; c.block = block0;
    const auto need_of = [&](int chunk, int block) {
        try { return prefill_plan(s, tune_for(chunk, block), prompt_tokens, 0).need; } catch (const std::exception &) { return size_t(0); }
    };
    const auto fit = [&](int chunk, int block) {  // its need, 0: does not fit
        const size_t need = need_of(chunk, block);
        return need && need <= room + (prompt_tokens > chunk ? mtp_bytes : 0) ? need : 0;
    };
    const auto next = [&](int chunk) { return std::max(min_chunk, int(size_t(chunk) * 7 / 8 / 1024 * 1024)); };
    std::vector<int> blocks{block0};
    if (block0 > 1024) blocks.push_back(1024);
    if (block0 > 512) blocks.push_back(512);
    bool probed = heads == 0 || prompt_tokens > chunk0;  // parking only pays when chunk0 makes the whole prompt one chunk
    for (int chunk = chunk0;;) {
        if (!probed && prompt_tokens > chunk) {
            probed = true;
            const size_t one = need_of(chunk0, block0);
            if (one && one <= room + heads) { c.park_heads = true; c.chunk = chunk0; c.block = block0; c.need = one; return c; }
        }
        for (int block : blocks) {
            const size_t need = fit(chunk, block);
            if (!need) continue;
            // a prompt this chunk reads whole stays one chunk
            if (step_first && prompt_tokens > chunk && block <= step_block_max && block < block0 && chunk > std::max(min_chunk, 18432))
                if (const size_t whole = fit(next(chunk), block0)) return {next(chunk), block0, false, whole};
            return {chunk, block, false, need};
        }
        if (chunk <= min_chunk) break;
        chunk = next(chunk);
    }
    return c;
}

// The turn grid sets a chat prompt's selection block, and it can be larger than the one its chunk was fitted with (#542: chunk
// 8192 fitted with block 512, planned with 2048: 5607 MB of the 5550 there were). The largest chunk from `chunk` down
// that fits `room` with that block; 0: none does. A prompt that one chunk holds keeps it: its plan is sized to its own rows
// later (7,014 tokens: 2703 MB, in chunks of 6144 it takes 4970 MB and every bank, first token 3.7 s instead of 2.6 s).
inline int chunk_for_block(const PrefillShape & s, const PrefillTuningFn & tune_for, int prompt_tokens, size_t room, size_t mtp_bytes,
                           int chunk, int block, int min_chunk) {
    if (prompt_tokens <= chunk) return chunk;
    for (;; chunk = std::max(min_chunk, int(size_t(chunk) * 7 / 8 / 1024 * 1024))) {
        if (prefill_plan(s, tune_for(chunk, block), prompt_tokens, 0).need <= room + mtp_bytes) return chunk;
        if (chunk <= min_chunk) return 0;
    }
}

// Whether the free memory after a piece of `ran` rows may go to the K/V: the piece buffers and the kernels' scratch are at
// their peak only once the prompt's largest piece has run. A message border can make the first piece short:
// on an RTX 3090 a 183K prompt cut at 1204 gave its K/V the memory its first 8192-row piece needed.
inline bool kv_plan_due(int ran, int largest) noexcept { return ran >= largest; }

// Minimum chunk size for the resident no-borrow path (0: disabled for this prompt).
// Prompts <= 16896 tokens may shrink down to min_chunk to avoid borrowing trunk banks.
// Longer prompts keep their chunk borders where a border can change the text: with --exact on, with --turn-chunks exact
// (`exact_turn`: a cold read must cut a message where the resumed read did), and with kept chat states.
inline int resident_no_borrow_min_chunk(int prompt_tokens, bool exact, bool exact_turn, bool has_snap, int min_chunk) noexcept {
    if (prompt_tokens <= 1024) return 0;
    if (prompt_tokens <= 16896) return min_chunk;
    if (exact || exact_turn || has_snap) return 0;
    return std::max(min_chunk, 4096);
}

struct ResidentNoBorrowChoice { int chunk = 0; PrefillPlan plan{}; };
inline ResidentNoBorrowChoice pick_resident_no_borrow_chunk(
    const PrefillShape & s, int prompt_tokens, size_t free_bytes, int current_chunk, int min_chunk,
    const std::function<PrefillTuning(int c_try)> & make_tn) {
    for (const int c_try : {8192, 4096, 2048, 1024}) {
        if (c_try >= current_chunk || c_try < min_chunk) continue;
        const auto tn_try = make_tn(c_try);
        const auto p_try = prefill_plan(s, tn_try, prompt_tokens, free_bytes);
        if (p_try.release == 0 && p_try.host_copies == 0) return {c_try, p_try};
    }
    return {};
}

// Minimum device memory a bank refill must leave free: small cards keep their tier reserve,
// and an overlapped refill before MTP catch-up also leaves the planned catch-up peak free.
inline size_t refill_keep_free_bytes(bool small_card, size_t small_card_keep, size_t pending_catchup_bytes) {
    return std::max(small_card ? small_card_keep : size_t(0), pending_catchup_bytes);
}

// Under --exact on, a resident no-borrow chunk chosen from the fixed base budget stays fixed
// regardless of transient free_now() jitter (any live shortfall is covered by borrowing banks,
// never by changing chunk boundaries). Under --exact off, commit only if live room avoids borrow.
inline bool should_commit_resident_no_borrow(bool exact, const PrefillPlan & p_live) {
    return exact || (p_live.release == 0 && p_live.host_copies == 0);
}

// A plan that borrows leaves this much spare: it does not count every allocation (RTX 3090, a chat read again after an
// edited reply: 2022 MB planned, 2134 MB free after 3 banks, out of memory in a recurrent layer). The chunk, and so the
// text, stay as planned. Small cards size their banks their own way.
inline size_t borrow_spare_bytes(const PrefillPlan & p, bool small_card) { return p.release && !small_card ? size_t(384) << 20 : 0; }

// The scratch (arena and what spills past it into the pool) the layers of a chunk of `rows` tokens hold at once; a short
// chunk's is more than prefill_arena_bytes counts. Three parts: the wide and two plain fp32 row sets every layer finds there
// (whole chunk), the rows of one sub-chunk (at most 2,048) and weight matrices; the last two fitted. Counted live, Qwen4-35B TQX_M on an
// RTX 5060 Ti, MB: 609 rows 365, 1,080 483, 1,672 589, 2,169 836, 3,435 816 (the arena rule: 283, 354, 443, 518, 708).
inline size_t prefill_scratch_bytes(const PrefillShape & s, int rows) {
    const size_t h = size_t(s.hidden), hc = size_t(s.hc);
    // held over all layers: the chunk's wide rows and two row sets of width h, fp32 (hidden 2,048: 48 KB a token)
    return size_t(std::max(rows, 0)) * h * (hc + 2) * 4 + size_t(std::clamp(rows, 0, 2048)) * h * hc * 36 + h * h * 42;
}
// A small card's banks are lent to the last byte the plan names (larger cards lend borrow_spare_bytes more), so what a short
// chunk's scratch takes past the arena is added once chunk and block are chosen: the text follows those, not the banks lent.
// A prompt of 1,861 tokens had 3 MB to spare and stopped with "out of memory". `most`: free memory with every bank lent.
inline void count_short_chunk_scratch(PrefillPlan & p, size_t & arena, const PrefillShape & s, int rows, size_t free_bytes, size_t most) {
    const size_t want = prefill_scratch_bytes(s, rows);
    if (want <= arena || p.need >= most) return;
    const size_t extra = std::min(want - arena, most - p.need);
    arena += extra; p.chunk.arena += extra; p.trunk_peak += extra; p.catchup_peak += extra; p.need += extra;
    p.release = std::max(p.release, p.need > free_bytes ? p.need - free_bytes : 0);
}
// Layer-outer prefill runs one span at a time through prefill_layer while holding a group's wide/PLE rows beside it:
// when every span is shorter than the planned chunk (e.g. --turn-chunks exact over many short messages), per-chunk
// buffers and arena only need max_span rows instead of the whole chunk. context_bytes and dense_cache_bytes stay intact.
inline PrefillTuning layer_outer_tuning(const PrefillShape & s, const PrefillTuning & base, int stage_k, int max_span,
                                        int block, size_t arena_prefill, int attention_heads, bool qsa_active,
                                        size_t score_elem_bytes) {
    PrefillTuning t = base;
    t.stage = stage_k;
    if (max_span > 0 && max_span < base.chunk) {
        t.policy.piece_tokens = max_span;
        const int arena_toks = std::max(256, max_span);
        const int score_q = qsa_active ? std::min(block, max_span) : 0;
        t.arena_bytes = std::max(
            prefill_arena_req(arena_prefill, arena_toks, score_q, attention_heads, kPrefillArenaHeadroom, qsa_active, score_elem_bytes),
            prefill_scratch_bytes(s, max_span));
    }
    return t;
}
// Add a layer-outer group's wide/PLE row buffers to the trunk peak while preserving need - max(trunk_peak, catchup_peak),
// so resident_kv_in_plan() keeps capping resident K/V + indexer credit at the plan's context term.
inline void apply_layer_outer_group(PrefillPlan & plan, size_t group_bytes, size_t free_bytes) {
    const size_t peak0 = std::max(plan.trunk_peak, plan.catchup_peak);
    const size_t ctx_bytes = plan.need > peak0 ? plan.need - peak0 : 0;
    plan.trunk_peak = prefill_add_sat(plan.trunk_peak, group_bytes);
    plan.need = prefill_add_sat(std::max(plan.trunk_peak, plan.catchup_peak), ctx_bytes);
    plan.release = plan.need > free_bytes ? plan.need - free_bytes : 0;
}
// Add admitted MXFP8 prefill buffer bytes to the trunk peak while preserving need - max(trunk_peak, catchup_peak).
inline void apply_fp8_gemm_plan(PrefillPlan & plan, size_t fp8_add_bytes, size_t free_bytes) {
    if (!fp8_add_bytes) return;
    const size_t peak0 = std::max(plan.trunk_peak, plan.catchup_peak);
    const size_t ctx_bytes = plan.need > peak0 ? plan.need - peak0 : 0;
    plan.chunk.fp8_gemm = prefill_add_sat(plan.chunk.fp8_gemm, fp8_add_bytes);
    plan.trunk_peak = prefill_add_sat(plan.trunk_peak, fp8_add_bytes);
    plan.need = prefill_add_sat(std::max(plan.trunk_peak, plan.catchup_peak), ctx_bytes);
    plan.release = plan.need > free_bytes ? plan.need - free_bytes : 0;
}
// Restore staging bytes when an all_experts_resident plan (staging == 0) must borrow banks.
inline void apply_staging_restore(PrefillPlan & plan, size_t staging_bytes, size_t free_bytes,
                                  bool kv_inline_single_chunk = false) {
    if (!staging_bytes) return;
    const size_t peak0 = std::max(plan.trunk_peak, plan.catchup_peak);
    const size_t ctx_bytes = plan.need > peak0 ? plan.need - peak0 : 0;
    plan.chunk.staging = prefill_add_sat(plan.chunk.staging, staging_bytes);
    plan.trunk_peak = prefill_add_sat(plan.trunk_peak, staging_bytes);
    if (!(plan.chunks == 1 && kv_inline_single_chunk))
        plan.catchup_peak = prefill_add_sat(plan.catchup_peak, staging_bytes);
    plan.need = prefill_add_sat(std::max(plan.trunk_peak, plan.catchup_peak), ctx_bytes);
    plan.release = plan.need > free_bytes ? plan.need - free_bytes : 0;
}
// The room of a prompt whose plan on the fixed room did not fit (PlanShort: another program took GPU memory since the
// start). `free_bytes`: what was free with the banks released, the MTP bank (`mtp_bank`) included; of it `mtp` counts for
// this plan (plan_room). Less the scratch every chunk needs whatever its length (count_short_chunk_scratch adds scratch to
// a plan already chosen).
inline PlanRoom room_in_hand(const PrefillShape & s, size_t free_bytes, size_t mtp_bank, size_t mtp = 0) {
    const size_t apart = mtp_bank + prefill_scratch_bytes(s, 0);
    PlanRoom r; r.have = r.room = (free_bytes > apart ? free_bytes - apart : 0) + mtp;
    return r;
}
// A short plan is made again on the memory in hand when nothing else runs, however many slots the server has. Beside running
// requests it is not: tqserve puts the request back in its queue (tools/serve/admission.hpp), and they give memory back.
inline bool plan_again_in_hand(int others_running, bool split, bool expert_helper) {
    return others_running == 0 && !split && !expert_helper;
}
// What the user reads when even that plan does not fit. `start`: the bytes a plan could use when the server started.
inline std::string plan_short_message(size_t need, size_t free_bytes, size_t start) {
    const auto mb = [](size_t b) { return std::to_string(b >> 20) + " MB"; };
    const std::string what = "not enough free GPU memory to read this prompt: " + mb(need) + " needed, " + mb(free_bytes) + " free. ";
    if (start > free_bytes)
        return what + "Another program took " + mb(start - free_bytes) + " since the server started: close it, send a shorter prompt, "
                      "or start the server with a smaller --vram-budget so that both fit";
    return what + "Send a shorter prompt, or start the server with a larger --vram-budget or a smaller --context";
}
// Its choice; where no plan fits that estimate, the smallest one: the ledger decides.
inline PrefillChoice prefill_choice_in_hand(const PrefillShape & s, const PrefillTuningFn & tune_for, int prompt_tokens, size_t room,
                                            size_t mtp_bytes, int chunk0, int block0, int min_chunk) {
    PrefillChoice c = prefill_choice(s, tune_for, prompt_tokens, room, mtp_bytes, 0, chunk0, block0, min_chunk);
    if (!c.need) { c.chunk = min_chunk; c.block = std::min(block0, 512); }
    return c;
}

// the plan's own two numbers, as the shared bank arithmetic names them
inline int banks_to_borrow(const PrefillPlan & p, const std::vector<size_t> & bank_bytes_lru, BorrowMode mode, int count = 0) {
    return banks_to_borrow(p.release, bank_bytes_lru, mode, count);
}
inline std::vector<int> borrow_banks(BankLedger & ledger, const PrefillPlan & p, BorrowMode mode, int count = 0,
                                     const std::vector<int> & bankless = {}, size_t spare_bytes = 0) {
    return ledger.borrow(p.release, mode, count, p.need, bankless, spare_bytes);
}
// Whether the ledger actually lent at least one trunk bank (borrow() with release == 0 still enters State::Borrowed,
// e.g. Pass-2 resident no-borrow prompts that dropped MTP so 4K/8K buffers fit without borrowing trunk banks).
inline bool ledger_has_lent_banks(const BankLedger * ledger) noexcept {
    return ledger && ledger->state() == BankLedger::State::Borrowed && !ledger->borrowed_layers().empty();
}

// Grow both pinned prefill stream ring halves to at least `need` bytes. Because reallocating invalidates every
// previously cached ring slot and any read-ahead targeting the old allocation, `wait_pre()` must complete before
// `grow(need)` and all ring/read-ahead layer metadata must be cleared on growth.
template <class WaitPre, class Grow>
inline bool grow_prefill_ring(size_t have_bytes, size_t need, int & ring_layer, int & pre_layer,
                              std::vector<char> & pre_read, std::vector<char> & ring_have,
                              WaitPre wait_pre, Grow grow) {
    if (have_bytes >= need) return false;
    wait_pre();
    grow(need);
    ring_layer = -1;
    pre_layer = -1;
    pre_read.clear();
    ring_have.clear();
    return true;
}

}  // namespace tqllm
