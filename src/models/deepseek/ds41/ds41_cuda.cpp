#include "ds41_cuda_impl.hpp"

#include "device_caps.hpp"
#include "ds41_kernels.cuh"
#include "graph_capture.hpp"
#include "moe_common.cuh"
#include "prefill_observer.hpp"
#include "tp_comm.hpp"

#include <algorithm>
#include <numeric>

namespace tqllm {
namespace {

using Clock = std::chrono::steady_clock;
uint64_t elapsed_us(Clock::time_point start, Clock::time_point end) {
    return uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());
}

}  // namespace

void Ds41Cuda::synchronize() {
    ds41_check(cudaGetLastError(), "launching CUDA kernels");
    ds41_check(cudaStreamSynchronize(s()), "synchronizing CUDA stream");
    pos_ev_pending = false;
}

void Ds41Cuda::lap(Ds41Prof::Phase phase) {
    if (!prof.on) return;
    synchronize();
    prof.lap(phase);
}

void Ds41Cuda::set_sampling(float temperature, float top_p, int top_k, uint64_t seed, float presence) {
    samp.temperature = temperature > 0.f ? temperature : 0.f;
    samp.top_p = (top_p > 0.f && top_p <= 1.f) ? top_p : 1.f;
    samp.top_k = top_k > 0 ? top_k : 0;
    samp.seed = seed;
    samp.presence = presence > 0.f ? presence : 0.f;
}

void Ds41Cuda::set_penalties(float repeat, float frequency) {
    samp.repeat = repeat > 0.f ? repeat : 1.f;
    samp.frequency = frequency > 0.f ? frequency : 0.f;
}

// Between requests: refill the lent banks for at most kDs41IdleDrainMs (the server holds the generation lock meanwhile,
// so a request arriving now waits at most that long); what is left drips in during the next decode.
void Ds41Cuda::drain_idle() {
    if (unusable) return;
    const auto start = Clock::now();
    const size_t budget = current_peer_drip_budget();
    while (budget > 0 && drip_refill_quietly(budget) > 0 &&
           elapsed_us(start, Clock::now()) < uint64_t(kDs41IdleDrainMs) * 1000) {}
    fit_host_tier(0);
}

uint32_t Ds41Cuda::prefill_chunk(const uint32_t *ids, int index, int pos, int n, bool sample, bool need_logits_on_rank0,
                                 bool client) {
    if (!prof.on) return forward(ids, pos, n, sample, nullptr, true, need_logits_on_rank0, client);
    prof.begin_chunk(cache_stats());
    const uint32_t next = forward(ids, pos, n, sample, nullptr, true, need_logits_on_rank0, client);
    prof.end_chunk(tp ? tp->rank() : 0, index, pos, n, cache_stats());
    return next;
}

void Ds41Cuda::validate(const uint32_t *ids, uint32_t pos, size_t n) const {
    require_usable();
    if (pos > capacity || n > capacity - pos)
        throw std::invalid_argument("deepseek41: tokens exceed context capacity");
    if (pos && (!valid || pos != position))
        throw std::invalid_argument("deepseek41: forward requires consecutive positions or a restart at position zero");
    if (n && std::any_of(ids, ids + n, [&](uint32_t id) { return id >= vocab(); }))
        throw std::invalid_argument("deepseek41: token ID outside vocabulary");
}

uint32_t Ds41Cuda::step(uint32_t id, uint32_t pos, bool sample, float *capture) {
    validate(&id, pos, 1);
    if (host_tier && !host_tier_fitted_once) {
        try {
            fit_host_tier_for_request(0);
        } catch (...) {
            Ds41PrefillBorrow empty{};
            fail_prefill_setup(empty);
            throw;
        }
    }
    first_logits_ready = false;
    if (!prof.on) return forward(&id, int(pos), 1, sample, capture, false, true);
    prof.begin_chunk(cache_stats());
    const uint32_t next = forward(&id, int(pos), 1, sample, capture, false, true);
    prof.end_chunk(tp ? tp->rank() : 0, -1, int(pos), 1, cache_stats());
    return next;
}

bool Ds41Cuda::prefill_state(const std::vector<uint32_t> &ids, uint32_t pos) {
    validate(ids.data(), pos, ids.size());
    try {
        const int engram_w = engram.is_open() ? cfg.engram_cols * cfg.engram_head_dim : 0;
        const size_t win = use_layer_major(ids.size()) ? std::min<size_t>(ids.size(), size_t(pf_window)) : size_t(chunk);
        fit_host_tier_for_request(win * size_t(std::max(cfg.hidden, engram_w)) * sizeof(float) * 2);
    } catch (...) {
        Ds41PrefillBorrow empty{};
        fail_prefill_setup(empty);
        throw;
    }
    first_logits_ready = false;
    prof.begin_request();
    if (use_layer_major(ids.size())) {
        prefill_layer_major(ids.data(), int(pos), int(ids.size()));
    } else {
        for (size_t i = 0; i < ids.size(); i += chunk) {
            const int n = int(std::min<size_t>(chunk, ids.size() - i));
            prefill_chunk(ids.data() + i, int(i / chunk), int(pos + i), n, false, false);
            if ((!tp || tp->rank() == 0) && prefill_observer) {
                try { prefill_observer(uint32_t(i + n), uint32_t(ids.size()), 0); } catch (...) {}
            }
        }
    }
    if (prof.on) prof.end_request(tp ? tp->rank() : 0);
    if (route_trace.on) {
        route_trace.flush();
        route_trace.seed_pending = route_trace.on;
    }
    return true;
}

void Ds41Cuda::record_cached(const uint32_t *ids, uint32_t pos, int n) {
    if (pos == 0) {
        swa_retained_from = 0;
        cached_tokens.assign(ids, ids + n);
    } else {
        cached_tokens.resize(pos);
        cached_tokens.insert(cached_tokens.end(), ids, ids + n);
    }
    if (position > uint32_t(ring_rows))
        swa_retained_from = std::max(swa_retained_from, position - uint32_t(ring_rows));
}

uint32_t Ds41Cuda::compute_resume(const std::vector<uint32_t> &ids) const {
    if (!prompt_reuse || !valid || cached_tokens.empty() || cached_tokens.size() != position || ids.size() < 2) return 0;
    const size_t limit = std::min(cached_tokens.size(), ids.size() - 1);
    size_t match = 0;
    while (match < limit && cached_tokens[match] == ids[match]) ++match;
    uint32_t align = 1;
    for (int r : cfg.compress_ratios)
        if (r > 1) align = std::lcm(align, uint32_t(r));
    const uint32_t resume = uint32_t(match / align) * align;
    if (!resume) return 0;
    // Rewinding the logical position does not restore overwritten SWA rows.
    const uint32_t win = uint32_t(cfg.sliding_window);
    const uint32_t oldest_need = resume >= win ? resume - win + 1 : 0;
    if (oldest_need < swa_retained_from) return 0;
    return resume;
}

void Ds41Cuda::spec_abort(int) {
    if (pf_session.active) {
        release_prefill_borrow(pf_session.borrow, /*allow_refill=*/false);
        pf_session = Ds41PrefillSession{};
    }
    shrink_host_rows();
    if (route_trace.on) {
        route_trace.flush();
        route_trace.seed_pending = route_trace.on;
    }
    generated.clear();
    cached_tokens.clear();
    first_logits_ready = false;
    valid = false;
}

void Ds41Cuda::spec_prefill_begin(const std::vector<uint32_t> &ids, uint32_t limit, int) {
    if (ids.empty()) throw std::invalid_argument("deepseek41: empty prompt");
    validate(ids.data(), 0, ids.size());
    if (pf_session.active) {
        release_prefill_borrow(pf_session.borrow, /*allow_refill=*/false);
        pf_session = Ds41PrefillSession{};
    }
    route_trace.seed_pending = route_trace.on;
    const uint32_t resume = compute_resume(ids);
    if (resume) {
        // Rewind logical cursor and Engram n-gram history to exact state right before `resume`.
        position = resume;
        cached_tokens.resize(resume);
        history.clear();
        if (engram.is_open() && cfg.engram_ngram_size > 1) {
            const uint32_t keep = uint32_t(cfg.engram_ngram_size - 1);
            const uint32_t from = resume > keep ? resume - keep : 0;
            history.reserve(resume - from);
            for (uint32_t t = from; t < resume; ++t) history.push_back(int32_t(ids[t]));
        }
    }
    const size_t fresh = ids.size() - resume;
    generated.clear();
    first_logits_ready = false;
    generation_limit = uint32_t(std::min<size_t>(limit, capacity - ids.size() + 1));
    prof.begin_request();
    if (resume && (!tp || tp->rank() == 0) && prefill_observer) {
        try { prefill_observer(resume, uint32_t(ids.size()), resume); } catch (...) {}
    }

    // from here a failure can hit one rank only (host or device memory): the split link goes down (fail_prefill_setup)
    try {
        pf_session = Ds41PrefillSession{};
        pf_session.active = true;
        pf_session.prompt = ids;
        pf_session.resume = resume;
        pf_session.fresh = fresh;
        pf_session.offset = 0;
        pf_session.layer_major = use_layer_major(fresh);
        pf_session.win_cap = pf_session.layer_major ? int(std::min<size_t>(fresh, size_t(pf_window))) : chunk;
        pf_session.cand_stride = pf_session.layer_major ? request_cand_stride(ids.size()) : block_stride;
        pf_session.widx = 0;
        pf_session.start = Clock::now();
        {
            const int engram_w = engram.is_open() ? cfg.engram_cols * cfg.engram_head_dim : 0;
            fit_host_tier_for_request(size_t(pf_session.win_cap) * size_t(std::max(cfg.hidden, engram_w)) * sizeof(float) * 2);
        }
        if (pf_session.layer_major) {
            pf_session.borrow = acquire_prefill_work(pf_session.win_cap, pf_session.cand_stride);
            (void)ensure_prefill_work(pf_session.win_cap, pf_session.cand_stride);
        }
    } catch (...) {
        fail_prefill_setup(pf_session.borrow);
        pf_session = Ds41PrefillSession{};
        throw;
    }
}

bool Ds41Cuda::spec_prefill_step() { return prefill_step(/*defer_hook_error=*/false); }

bool Ds41Cuda::prefill_step(bool defer_hook_error) {
    if (!pf_session.active) return false;
    require_usable();
    const size_t total = pf_session.fresh;
    const uint32_t resume = pf_session.resume;
    const uint32_t full_total = uint32_t(pf_session.prompt.size());
    const int n = int(std::min<size_t>(size_t(pf_session.win_cap), total - pf_session.offset));
    const int wpos = int(resume + pf_session.offset);
    const bool is_last = pf_session.offset + size_t(n) == total;
    const uint32_t *slice = pf_session.prompt.data() + resume + pf_session.offset;

    try {
        if (pf_session.layer_major) {
            Ds41PrefillWork &pf = ensure_prefill_work(pf_session.win_cap, pf_session.cand_stride);
            const uint32_t tok = prefill_layer_major_window(
                slice, wpos, n, pf_session.widx, is_last, resume, full_total, pf, pf_session.borrow);
            if (is_last) pending_token = tok;
        } else {
            pending_token = prefill_chunk(slice, pf_session.widx, wpos, n, is_last, is_last, /*client=*/true);
            if ((!tp || tp->rank() == 0) && prefill_observer) {
                try { prefill_observer(resume + uint32_t(pf_session.offset + size_t(n)), full_total, resume); } catch (...) {}
            }
        }
    } catch (...) {
        release_prefill_borrow(pf_session.borrow, /*allow_refill=*/false);
        pf_session = Ds41PrefillSession{};
        throw;
    }

    pf_session.offset += size_t(n);
    ++pf_session.widx;
    if (!is_last) return true;

    first_logits_ready = scores != nullptr;
    if (generation_limit && (ignore_eos || pending_token != eos())) generated.push_back(pending_token);
    Ds41PrefillSession done = std::move(pf_session);
    pf_session = Ds41PrefillSession{};
    // the first token goes out before the bank refill: the time to first token is the prefill's
    std::exception_ptr hook_error;
    if (first_token_hook) {
        try { first_token_hook(); } catch (...) { hook_error = std::current_exception(); }
    }
    if (done.layer_major) {
        release_prefill_borrow(done.borrow, /*allow_refill=*/true);
        shrink_host_rows();
    }
    prefill_done = Clock::now();
    prefill_us = elapsed_us(done.start, prefill_done);
    if (prof.on) prof.end_request(tp ? tp->rank() : 0);
    if (hook_error && defer_hook_error) deferred_hook_error = hook_error;
    else if (hook_error) std::rethrow_exception(hook_error);
    return false;
}

void Ds41Cuda::spec_begin(const std::vector<uint32_t> &ids, uint32_t limit, int drafts) {
    spec_prefill_begin(ids, limit, drafts);
    while (spec_prefill_step()) {}
}

bool Ds41Cuda::spec_advance() {
    if (generated.empty() || generated.size() >= generation_limit || position >= capacity) return false;
    if (!ignore_eos && pending_token == eos()) return false;
    validate(&pending_token, position, 1);
    first_logits_ready = false;
    if (!prof.on) {
        pending_token = forward(&pending_token, int(position), 1, true, nullptr, false, /*need_logits_on_rank0=*/false,
                                /*client=*/true);
    } else {
        prof.begin_chunk(cache_stats());
        pending_token = forward(&pending_token, int(position), 1, true, nullptr, false, /*need_logits_on_rank0=*/false,
                                /*client=*/true);
        prof.end_chunk(tp ? tp->rank() : 0, -1, int(position) - 1, 1, cache_stats());
    }
    if (!ignore_eos && pending_token == eos()) return false;
    generated.push_back(pending_token);
    return true;
}

std::vector<uint32_t> Ds41Cuda::spec_finish(uint64_t *stats) {
    if (stats) {
        stats[0] = generated.empty() ? 0 : generated.size() - 1;
        stats[1] = stats[2] = 0;
        stats[3] = elapsed_us(prefill_done, Clock::now());
        stats[4] = prefill_us;
    }
    if (route_trace.on) route_trace.flush();
    return std::move(generated);
}

// One lockstep call runs the whole generation on every rank: a first-token hook error (rank 0 only) is raised after
// it, so rank 0 does not stop while the others go on decoding and wait for its activations.
std::vector<uint32_t> Ds41Cuda::generate_spec(const std::vector<uint32_t> &ids, uint32_t limit, int drafts, uint64_t *stats) {
    deferred_hook_error = nullptr;
    spec_prefill_begin(ids, limit, drafts);
    while (prefill_step(/*defer_hook_error=*/true)) {}
    while (spec_advance()) {}
    auto out = spec_finish(stats);
    if (auto e = std::exchange(deferred_hook_error, nullptr)) std::rethrow_exception(e);
    return out;
}

bool Ds41Cuda::first_logits(std::vector<float> &out) const {
    if (!first_logits_ready) return false;
    out.resize(cfg.vocab);
    ds41_check(cudaMemcpy(out.data(), scores, size_t(cfg.vocab) * sizeof(float), cudaMemcpyDeviceToHost), "reading logits");
    return true;
}

bool Ds41Cuda::can_graph_decode_layer(const Ds41Layer &w, int layer, int pos) const {
    if (disable_decode_graphs || !compact_ckv || !reference_quant || w.float_experts[0].p ||
        prof.on || route_trace.on || !has_mma_m16n8() || !bank || !d_pos || !pinned_pos)
        return false;
    if (!attn_split_buf || attn_splits < 2 || attn_splits > 32 || cfg.head_dim != 512 || cfg.n_heads < 16 ||
        cfg.sliding_window <= 0 || ring_rows < cfg.sliding_window || ring_rows > INT_MAX / 2)
        return false;
    const int source = cfg.kv_src_of[layer];
    const void *ring = swa.row_raw(layer - lo, true, 0);
    const void *comp = source < 0 ? nullptr : compressed[source].row_raw(0, true, 0);
    if ((reinterpret_cast<uintptr_t>(ring) & 15) != 0 || (comp && (reinterpret_cast<uintptr_t>(comp) & 15) != 0))
        return false;
    const int max_rows = std::min(pos + 1, cfg.sliding_window) + (source >= 0 ? cfg.indexer_top_k : 0);
    if (max_rows < 128) return false;
    if (cfg.is_topk_source(layer)) {
        if (cfg.indexer_heads != 32 || cfg.indexer_head_dim != 128 || cfg.candidate_block_size != 8)
            return false;
        const int mv = (pos + 1) / cfg.compress_ratios[layer];
        const bool cand_src = (layer == cfg.candidate_source_layer);
        if (mv <= 0 || (!cand_src && mv <= cfg.indexer_top_k)) return false;
    }
    auto mv_ok = [](const Mat &m) { return !m.fmt || 1 <= m.fmt->max_matvec_cols(); };
    if (!mv_ok(w.qa.mat) || !mv_ok(w.qb.mat) || !mv_ok(w.kv.mat) || !mv_ok(w.ob.mat) || !mv_ok(w.router.mat))
        return false;
    if (cfg.o_groups == 1 && !mv_ok(w.oa.mat)) return false;
    if (cfg.o_groups > 1) {
        const bool grouped_ok = o_group_ids && w.oa.mat.fmt &&
                                w.oa.mat.cols == cfg.n_heads * cfg.head_dim / cfg.o_groups &&
                                size_t(cfg.n_heads) * size_t(cfg.head_dim) <= input_half_elems &&
                                w.oa.mat.fmt->grouped_matvec_f32_supported(w.oa.mat, cfg.o_groups, cfg.o_lora_rank,
                                                                           input_half, o_mid, o_group_ids);
        if (!grouped_ok) {
            for (int g = 0; g < cfg.o_groups; ++g)
                if (!mv_ok(w.oa.groups[size_t(g)])) return false;
        }
    }
    if (cfg.is_kv_source(layer)) {
        if (!mv_ok(w.compressor.mat) || !mv_ok(w.ik.mat)) return false;
        if (cfg.compress_ratios[layer] == 2 && !mv_ok(w.compressor_gate.mat)) return false;
    }
    if (cfg.is_topk_source(layer) && (!mv_ok(w.iw.mat) || !mv_ok(w.iq.mat))) return false;
    if (cfg.n_expert_shared &&
        (!mv_ok(w.shared_gate.mat) || !mv_ok(w.shared_up.mat) || !mv_ok(w.shared_down.mat)))
        return false;
    return true;
}

void Ds41Cuda::forward_decode_layer_graphed(const Ds41Layer &w, int layer, int pos) {
    using namespace tqllm_cuda;
    const int local_layer = layer - lo;
    const int H = cfg.hidden, hc = cfg.hc_mult, K = cfg.n_experts_used;
    const float limit = cfg.swiglu_clamp_exp[layer];
    const int parity = (cfg.is_kv_source(layer) && cfg.compress_ratios[layer] == 2) ? (pos & 1) : 0;
    constexpr int kIdxGraphBucket = 4096;
    int idx_cap = 0;
    if (cfg.is_topk_source(layer)) {
        const int mv = (pos + 1) / cfg.compress_ratios[layer];
        idx_cap = std::min(max_compressed, ((mv + kIdxGraphBucket - 1) / kIdxGraphBucket) * kIdxGraphBucket);
    }
    const uint64_t pre_key = (uint64_t(idx_cap) << 1) | 1ull;
    auto &dg = decode_graphs[size_t(local_layer)];

    auto drain_or_fail = [&](const char *where) {
        if (!drain_streams()) {
            unusable = true;
            if (tp) tp->shutdown();
            throw std::runtime_error(std::string("deepseek41: CUDA stream drain failed ") + where);
        }
    };

    auto run_or_capture = [&](GraphExec &slot, bool need_capture, const auto &on_captured,
                              const auto &body, const auto &eager_fallback, bool drain_before_capture = false) {
        if (disable_decode_graphs) {
            eager_fallback();
            return;
        }
        if (need_capture) {
            if (drain_before_capture) drain_or_fail("before decode graph capture");
            try {
                cudaGraph_t raw = capture_graph(s(), body);
                slot.reset(instantiate_graph(raw));
                on_captured();
            } catch (const std::exception &e) {
                if (mhc_stream) {
                    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
                    if (cudaStreamIsCapturing(mhc_stream.get(), &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) {
                        cudaGraph_t orphan = nullptr;
                        (void)cudaStreamEndCapture(mhc_stream.get(), &orphan);
                        if (orphan) (void)cudaGraphDestroy(orphan);
                    }
                }
                (void)cudaGetLastError();
                std::fprintf(stderr, "deepseek41: decode CUDA graph disabled after capture error: %s\n", e.what());
                disable_decode_graphs = true;
                drain_or_fail("during decode graph fallback");
                clear_decode_graphs();
                eager_fallback();
                return;
            }
        }
        ds41_check(cudaGraphLaunch(slot.get(), s()), "launching decode CUDA graph");
    };

    auto run_pre = [&](const int *pos_ptr, int cap_override, bool allow_inject) {
        const bool attn_ov = w.attn.raw_f32();
        prepare_into(w.attn, h, pre, x, mix, post, comb, 1, attn_ov, expert_input);
        if (allow_inject && fail_next_graph_capture) {
            fail_next_graph_capture = false;
            throw std::runtime_error("injected decode graph capture failure");
        }
        attention(w, layer, pos, 1, expert_input, pos_ptr, cap_override);
        if (attn_ov) ds41_check(cudaStreamWaitEvent(s(), mhc_done.get(), 0), "waiting for mHC mixes");
        ds41_hc_post(y, h, post, comb, h, hc, H, 1, s());
        const bool ffn_ov = w.ffn.raw_f32();
        prepare_into(w.ffn, h, pre, x, mix, post, comb, 1, ffn_ov, expert_input);
        project_half(w.router.mat, x, expert_input, route_scores);
        moe_common::route_sqrt_softplus(route_scores, w.router_bias, expert_ids, route_weights,
                                        cfg.n_experts, K, cfg.expert_weights_norm,
                                        cfg.expert_weights_scale, s(), 1);
        ds41_check(cudaMemcpyAsync(pinned_experts, expert_ids, size_t(K) * sizeof(int),
                                  cudaMemcpyDeviceToHost, s()), "reading routed experts");
        if (ffn_ov) ds41_check(cudaStreamWaitEvent(s(), mhc_done.get(), 0), "waiting for mHC mixes");
    };
    auto pre_body = [&] { run_pre(d_pos, idx_cap, /*allow_inject=*/true); };
    auto pre_eager = [&] { run_pre(nullptr, 0, /*allow_inject=*/false); };
    run_or_capture(dg.pre[parity], !dg.pre[parity] || dg.pre_key[parity] != pre_key,
                   [&] { dg.pre_key[parity] = pre_key; }, pre_body, pre_eager, /*drain_before_capture=*/true);
    ds41_check(cudaEventRecord(route_ev.get(), s()), "recording router event");

    const float *shared_output = nullptr;
    if (cfg.n_expert_shared) {
        auto shared_body = [&] { decode_shared_expert(w, layer, expert_input); };
        run_or_capture(dg.shared, !dg.shared, [] {}, shared_body, shared_body);
        shared_output = shared;
    }

    ds41_check(cudaEventSynchronize(route_ev.get()), "waiting for routed experts");
    const std::vector<int> req_ids(pinned_experts, pinned_experts + K);
    const auto slots = bank->prepare(local_layer, req_ids);
    int *slot_buf = pinned_slots + size_t(local_layer) * K;
    int *asg_buf = pinned_asg + size_t(local_layer) * K;
    int n_hit = 0, n_miss = 0;
    partition_decode_slots(slots, bank->last_missed(), slot_buf, asg_buf, n_hit, n_miss);
    const auto g = bank->gate(), u = bank->up(), d = bank->down();
    if (n_hit > 0 && n_miss > 0) {
        ds41_check(cudaMemcpyAsync(expert_ids, slot_buf, size_t(K) * sizeof(int),
                                  cudaMemcpyHostToDevice, s()), "uploading split expert slot IDs");
        ds41_check(cudaMemcpyAsync(decode_asg_ids, asg_buf, size_t(K) * sizeof(int),
                                  cudaMemcpyHostToDevice, s()), "uploading split expert assignment IDs");
        auto run_split = [&](int offset, int count) {
            project_decode_experts(g, u, d, expert_input, expert_ids + offset, count, limit, decode_tmp_b);
            ds41_scatter_rows_bf16(decode_tmp_b, decode_asg_ids + offset, down_b, count, H, s());
        };
        run_split(0, n_hit);
        bank->wait_misses();
        run_split(n_hit, n_miss);
        moe_common::moe_sum(down_b, route_weights, shared_output, y, K, H, s(), 1);
        ds41_hc_post(y, h, post, comb, h, hc, H, 1, s());
    } else {
        if (n_miss > 0) bank->wait_misses();
        const uint64_t sig = bank->bank_gen(local_layer);
        const void *ptrs[6] = {g.p, g.aux, u.p, u.aux, d.p, d.aux};
        const bool need_moe = !dg.moe_hit || dg.moe_sig != sig || !std::equal(ptrs, ptrs + 6, dg.moe_ptrs);
        auto moe_body = [&] {
            ds41_check(cudaMemcpyAsync(expert_ids, slot_buf, size_t(K) * sizeof(int),
                                      cudaMemcpyHostToDevice, s()), "uploading expert slot IDs");
            project_decode_experts(g, u, d, expert_input, expert_ids, K, limit, down_b);
            moe_common::moe_sum(down_b, route_weights, shared_output, y, K, H, s(), 1);
            ds41_hc_post(y, h, post, comb, h, hc, H, 1, s());
        };
        run_or_capture(dg.moe_hit, need_moe, [&] { dg.moe_sig = sig; std::copy_n(ptrs, 6, dg.moe_ptrs); }, moe_body, moe_body);
    }
}

}  // namespace tqllm
