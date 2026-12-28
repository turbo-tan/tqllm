#include "nemochonk_cuda_impl.hpp"

#include "common_kernels.cuh"
#include "debug.hpp"
#include "device_free_cuda.hpp"
#include "nemochonk_kernels.cuh"
#include "tp_comm.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

namespace tqllm {
using namespace tqllm_cuda;

namespace {
template <class State, class Fn>
void for_each_layer_slot(State & dg, bool include_mtp, Fn && fn) {
    for (auto & by_n : dg.layer_graphs) {
        for (auto & bg : by_n) bg.for_each(fn);
    }
    for (auto & hg : dg.head_graphs) fn(hg);
    if (include_mtp) {
        for (auto & mg : dg.mtp_graphs) mg.for_each(fn);
    }
}
}  // namespace

bool NemoChonkCuda::graph_trace_on() noexcept {
    static const bool on = debug_on("nc_place_trace");
    return on;
}

size_t NemoChonkCuda::layer_graph_live_count() const noexcept {
    size_t live = 0;
    for_each_layer_slot(decode_graphs, /*include_mtp=*/true,
                        [&](const auto & sl) noexcept { live += size_t(sl.live()); });
    return live;
}

void NemoChonkCuda::clear_layer_graphs() noexcept {
    size_t live = 0;
    for_each_layer_slot(decode_graphs, /*include_mtp=*/true, [&](auto & sl) noexcept {
        live += size_t(sl.live());
        sl.clear();
    });
    if (live > 0) ++decode_graphs.layer_invalidations;
}

void NemoChonkCuda::clear_selective_decode_graphs(uint32_t flag_mask) noexcept {
    const bool runner_live = decode_graphs.runner.plan().live_count() > 0u;
    const size_t cleared_lg = decode_graphs.layer_runner.invalidate_slots(
        s(),
        [&](auto && fn) {
            for_each_layer_slot(decode_graphs, /*include_mtp=*/true, [&](auto & sl) {
                if (sl.live() && ((uint32_t(sl.key()) & flag_mask) != 0u)) fn(sl);
            });
        },
        "before selective decode graph invalidation",
        /*force_drain=*/runner_live,
        /*rethrow_on_fatal=*/false);
    if (runner_live || cleared_lg > 0u) decode_graphs.runner.clear();
    if (cleared_lg > 0u) ++decode_graphs.layer_invalidations;
}

bool NemoChonkCuda::prepare_layer_graph_pos(int pos, int n, NemoChonkDsaGraphPlan & dsa_plan) {
    dsa_plan = nemochonk_dsa_graph_plan(pos, n, cfg.idx_top_k, capacity, dsa_topk_scratch != nullptr);
    if (dsa_plan.sparse && !attn_caches.empty()) {
        ensure_indexer_scores(std::min(n, kNemoChonkIdxChunk), dsa_plan.seq_stride);
    }
    return layer_graphs_enabled();
}

void NemoChonkCuda::upload_layer_graph_pos(int pos, int n, const char * what) {
    graph_pos_up.wait(what);
    decode_graphs.pinned_pos[0] = pos;
    decode_graphs.pinned_pos[1] = pos + std::max(0, n - 1);
    nemochonk_check(cudaMemcpyAsync(decode_graphs.d_pos, decode_graphs.pinned_pos, 2u * sizeof(int),
                                    cudaMemcpyHostToDevice, s()), what);
    graph_pos_up.record(s(), what);
}

void NemoChonkCuda::clear_stale_partial_slot(DecodeGraphState::LayerGraphPair & lg) {
    if (!lg.post.live()) return;
    decode_graphs.layer_runner.invalidate_slots(
        s(), [&](auto && fn) { lg.for_each(fn); }, "before partial-to-full graph replacement");
    ++decode_graphs.layer_invalidations;
}

void NemoChonkCuda::init_decode_graphs() {
    decode_graphs.fail_next_capture = false;
    decode_graphs.step_free_vram = std::numeric_limits<size_t>::max();
    if (!decode_graphs.d_pos) decode_graphs.d_pos = alloc<int>(2);
    if (!decode_graphs.pinned_pos) decode_graphs.pinned_pos = alloc_host<int>(2);
    GraphRunnerHooks hooks{};
    hooks.drain_streams = [this]() noexcept { return drain_streams(); };
    hooks.on_fatal_drain = [this]() {
        unusable = true;
        if (tp) tp->shutdown();
    };
    hooks.on_disable = [this]() { clear_layer_graphs(); };
    hooks.tag = "nemochonk[decode_graph]";
    decode_graphs.runner.configure(nemochonk_decode_graph_policy(), std::move(hooks));
    decode_graphs.runner.set_disabled(false);

    GraphCachePolicy lp{};
    lp.warmup_hits = 1;
    lp.min_free_bytes = std::min<size_t>(size_t(256) << 20, std::max<size_t>(size_t(64) << 20, bank_keep_free / 2u));
    lp.disable_on_failure = true;
    GraphRunnerHooks lhooks{};
    lhooks.drain_streams = [this]() noexcept { return drain_streams(); };
    lhooks.on_fatal_drain = [this]() {
        unusable = true;
        if (tp) tp->shutdown();
    };
    lhooks.on_disable = [this]() { clear_layer_graphs(); };
    lhooks.free_vram_bytes = [this]() -> size_t {
        if (decode_graphs.step_free_vram == std::numeric_limits<size_t>::max()) {
            decode_graphs.step_free_vram = device_free_bytes();
        }
        return decode_graphs.step_free_vram;
    };
    lhooks.tag = "nemochonk[layer_graph]";
    decode_graphs.layer_runner.configure(lp, std::move(lhooks));
    decode_graphs.layer_runner.set_disabled(false);
    decode_graphs.layer_graphs.resize(local.size());
}

void NemoChonkCuda::clear_decode_graphs(bool release_pos) noexcept {
    const bool extra_drain = decode_graphs.runner.plan().live_count() > 0u ||
                             graph_pos_up.busy() || release_pos;
    const size_t cleared_lg = decode_graphs.layer_runner.invalidate_slots(
        s(),
        [&](auto && fn) { for_each_layer_slot(decode_graphs, /*include_mtp=*/true, fn); },
        "before decode graph teardown",
        /*force_drain=*/extra_drain,
        /*rethrow_on_fatal=*/false);
    decode_graphs.runner.clear();
    if (cleared_lg > 0u) ++decode_graphs.layer_invalidations;
    if (release_pos) {
        graph_pos_up = CopyFence{};
        decode_graphs.d_pos = nullptr;
        decode_graphs.pinned_pos = nullptr;
    }
}

NemoChonkGraphStats NemoChonkCuda::decode_graph_stats() const noexcept {
    const auto & st = decode_graphs.runner.stats();
    return {
        st.captures,
        st.replays,
        st.invalidations,
        decode_graphs.runner.plan().live_count(),
    };
}

NemoChonkGraphStats NemoChonkCuda::layer_graph_stats() const noexcept {
    return {
        decode_graphs.layer_captures,
        decode_graphs.layer_replays,
        decode_graphs.layer_invalidations,
        layer_graph_live_count(),
    };
}

bool NemoChonkCuda::all_local_moe_full_resident(std::vector<uint64_t> * bank_gens_out) {
    if (bank_gens_out) bank_gens_out->clear();
    for (int blk = lo; blk < hi; ++blk) {
        const auto & w = local[size_t(blk - lo)];
        if (!w.has_moe) continue;
        if (w.float_experts[0].p != nullptr || !bank) return false;
        if (!try_activate_full_bank(w.moe_idx)) return false;
        if (bank_gens_out) bank_gens_out->push_back(bank->bank_gen(w.moe_idx));
    }
    return true;
}

bool NemoChonkCuda::a8_exp_ws_fits(int mi, int n) const {
    if (mi < 0 || size_t(mi) >= moe_a8_fmts.size()) return true;
    const WeightFormat * u_fmt = moe_a8_fmts[size_t(mi)][0];
    const WeightFormat * d_fmt = moe_a8_fmts[size_t(mi)][1];
    if (!u_fmt && !d_fmt) return true;
    // Mixed A8/non-A8 at n > 1 falls through to expert_gemm() with null scratch -> unsafe in graph capture.
    if ((u_fmt == nullptr) != (d_fmt == nullptr) && n > 1) return false;
    const int L = cfg.moe_latent_dim, F = moe_ff_of(mi), K = cfg.n_expert_used;
    const A8ExpertRoutes r_flat{nullptr, nullptr, nullptr, n, K};
    auto need = tqllm::a8_expert_ws_need(u_fmt, d_fmt, L, F, r_flat, /*paired=*/false);
    if (n > 1 && !(dmap_gu && dmap_dn && n <= kNemoChonkCpuSmallMax && n * K <= 1024)) {
        const int dummy = 0;
        const A8ExpertRoutes r_grp{nullptr, &dummy, &dummy, n, K, cfg.n_expert, n};
        const auto gn = tqllm::a8_expert_ws_need(u_fmt, d_fmt, L, F, r_grp, /*paired=*/false);
        need.act = std::max(need.act, gn.act);
        need.extra = std::max(need.extra, gn.extra);
    }
    return a8_ws_fits(a8_exp_act_ws, a8_exp_act_ws_bytes, need.act) &&
           a8_ws_fits(a8_exp_extra_ws, a8_exp_extra_ws_bytes, need.extra);
}

bool NemoChonkCuda::layer_a8_dense_ws_fits(const NemoChonkLayer & w, int n) const {
    for (const Mat * m : {&w.wq, &w.wk, &w.wv, &w.wo,
                          &w.gdp_fused, &w.gdp_qkvg_fused, &w.gdp_qk_fused, &w.gdp_v_fused, &w.gdp_vg_fused,
                          &w.gdp_ab_fused, &w.dsa_fused, &w.dsa_qkv_fused, &w.dsa_idx_fused,
                          &w.wg, &w.w_alpha, &w.w_beta, &w.idx_wqb, &w.idx_wk, &w.idx_proj,
                          &w.ffn_up, &w.ffn_down, &w.router, &w.latent_down, &w.latent_up,
                          &w.moe_pre_fused, &w.shared_up, &w.shared_down}) {
        if (!a8_dense_ws_fits(*m, n, a8_dense_ws, a8_dense_ws_bytes)) return false;
    }
    return true;
}

bool NemoChonkCuda::decode_graph_a8_ws_fits(int n, bool include_head) const {
    if (include_head && !a8_dense_ws_fits(head, n, a8_dense_ws, a8_dense_ws_bytes)) return false;
    for (const auto & w : local) {
        if (!layer_a8_dense_ws_fits(w, n)) return false;
        if (w.has_moe && !a8_exp_ws_fits(w.moe_idx, n)) return false;
    }
    return true;
}

bool NemoChonkCuda::try_run_decode_graph(const uint32_t * ids, int pos, int n, bool sample, bool save_verify,
                                         bool need_logits_on_rank0, bool client, uint32_t * next_out) {
    if (!save_verify && n != 1) return false;
    const bool eligible = nemochonk_can_graph_step(
        /*is_prefill=*/false, /*has_capture=*/moe_dump->on(), pos, n, kNemoChonkVerifyMax,
        decode_graphs_disabled(), graph_trace_on(),
        decode_graphs.d_pos != nullptr && decode_graphs.pinned_pos != nullptr, true) &&
        decode_graph_a8_ws_fits(n, (hi == cfg.n_layer) && sample);
    if (!eligible && decode_graphs.runner.plan().live_count() == 0) return false;

    std::vector<uint64_t> cur_gens;
    const bool all_res = all_local_moe_full_resident(&cur_gens);
    if (!all_res) {
        if (decode_graphs.runner.plan().live_count() > 0) {
            clear_bank_decode_graphs();
            require_usable();
        }
        return false;
    }
    if (!eligible) return false;

    ensure_kv_mapped(pos + n);
    if (save_verify) ensure_verify_snapshots();

    const NemoChonkDsaGraphPlan dsa_plan = nemochonk_dsa_graph_plan(
        pos, n, cfg.idx_top_k, capacity, dsa_topk_scratch != nullptr);
    if (dsa_plan.sparse && !attn_caches.empty()) {
        ensure_indexer_scores(std::min(n, kNemoChonkIdxChunk), dsa_plan.seq_stride);
    }

    if (!all_local_moe_full_resident(&cur_gens)) {
        clear_bank_decode_graphs();
        require_usable();
        return false;
    }

    // Reclaim any superseded partial-VRAM trunk/head layer graphs now that full-step capture owns the trunk.
    if (decode_graphs.layer_runner.invalidate_slots(
            s(),
            [&](auto && fn) { for_each_layer_slot(decode_graphs, /*include_mtp=*/false, fn); },
            "before full-step graph capture") > 0u) {
        ++decode_graphs.layer_invalidations;
    }

    const bool is_head_rank = (hi == cfg.n_layer);
    const bool greedy_in_graph = !tp && sample && is_head_rank && (!client || samp.temperature <= 0.0f);
    const bool want_mtp_h = is_head_rank && mtp.loaded && (save_verify || sample);

    NemoChonkDecodeGraphKey key{};
    key.n = n;
    key.save_verify = save_verify;
    key.sample = sample;
    key.greedy_in_graph = greedy_in_graph;
    key.want_mtp_h = want_mtp_h;
    key.sparse = dsa_plan.sparse;
    key.use_mb = dsa_plan.use_mb;
    key.seq_stride = dsa_plan.seq_stride;
    key.idx_scores_ptr = reinterpret_cast<uintptr_t>(dsa_idx_scores);

    graph_pos_up.wait("nemochonk: decode graph position");
    decode_graphs.pinned_pos[0] = pos;
    decode_graphs.pinned_pos[1] = pos + std::max(0, n - 1);

    const int H = cfg.hidden, S = cfg.hc_mult;
    if (lo == 0) {
        embedding.gather_f32(ids, size_t(n), pinned_embed);
    } else {
        const auto t_wait0 = debug_on("profile")
                                 ? std::chrono::steady_clock::now()
                                 : std::chrono::steady_clock::time_point{};
        flush_deferred_async_promotes();
        relay_streams(/*send=*/false, n);
        synchronize_blocking("waiting for incoming peer relay");
        note_relay_wait(t_wait0);
    }

    auto emit_body = [&](const int * d_pos_ptr, const NemoChonkDsaGraphPlan * plan_ptr) {
        if (d_pos_ptr) {
            nemochonk_check(cudaMemcpyAsync(decode_graphs.d_pos, decode_graphs.pinned_pos, 2u * sizeof(int),
                                            cudaMemcpyHostToDevice, s()), "uploading graph pos");
        }
        if (lo == 0) {
            nemochonk_check(cudaMemcpyAsync(x_buf, pinned_embed, size_t(n) * size_t(H) * sizeof(float),
                                            cudaMemcpyHostToDevice, s()), "uploading token embeddings");
            nemochonk_cuda::hc_init_streams(x_buf, streams_buf, S, H, n, s());
        }
        run_trunk_layers(n, pos, /*is_prefill=*/false, save_verify, /*capture=*/nullptr,
                         d_pos_ptr, plan_ptr, /*assume_full_gpu=*/true);
        if (is_head_rank && sample) {
            if (save_verify) {
                const bool head_h = mat_wants_half(head, n);
                nemochonk_cuda::hc_read_rmsnorm(streams_buf, hc_head_read, output_norm, x_buf,
                                                head_h ? input_half : nullptr, H, cfg.rms_eps, n, s(),
                                                want_mtp_h ? mtp.h_trunk_buf : nullptr);
                project_head_rows(x_buf, head_h ? input_half : nullptr, scores, n);
            } else {
                const bool head_h = mat_wants_half(head, 1);
                nemochonk_cuda::hc_read_rmsnorm(streams_buf, hc_head_read, output_norm, x_buf,
                                                head_h ? input_half : nullptr, H, cfg.rms_eps, 1, s(),
                                                want_mtp_h ? mtp.h_prev_last : nullptr);
                project_head_rows(x_buf, head_h ? input_half : nullptr, scores, 1);
            }
            if (greedy_in_graph) {
                common::argmax_finite_rows(scores, cfg.vocab, n, next_token, s());
                nemochonk_check(cudaMemcpyAsync(pinned_next_tokens, next_token, size_t(n) * sizeof(int),
                                                cudaMemcpyDeviceToHost, s()), "reading graphed next tokens");
            }
        }
    };

    const bool launched_graph = decode_graphs.runner.run(
        s(), key, cur_gens,
        [&]() {
            emit_body(decode_graphs.d_pos, &dsa_plan);
            if (decode_graphs.fail_next_capture) {
                decode_graphs.fail_next_capture = false;
                throw std::runtime_error("injected decode graph capture failure");
            }
        },
        [&]() { emit_body(/*d_pos_ptr=*/nullptr, /*plan_ptr=*/nullptr); });
    if (launched_graph) {
        graph_pos_up.record(s(), "nemochonk: decode graph position");
    }

    if (hi < cfg.n_layer) {
        relay_streams(/*send=*/true, n);
        flush_deferred_async_promotes(/*committed_only=*/save_verify);
    } else if (!tp && !save_verify) {
        flush_deferred_async_promotes(/*committed_only=*/false);
    }

    if (sample) {
        if (greedy_in_graph) {
            synchronize();
            for (int t = 0; t < n; ++t) {
                if (pinned_next_tokens[t] < 0 || pinned_next_tokens[t] >= cfg.vocab) {
                    throw std::runtime_error("nemochonk: non-finite logits at position " +
                                             std::to_string(uint32_t(pos) + uint32_t(save_verify ? (t + 1) : n)));
                }
                next_out[t] = uint32_t(pinned_next_tokens[t]);
            }
        } else {
            const uint32_t first_pos = save_verify ? uint32_t(pos + 1) : uint32_t(pos + n);
            sample_tokens(n, first_pos, save_verify ? ids : nullptr, next_out, need_logits_on_rank0, client, false);
        }
    } else {
        synchronize();
    }
    if (tp && !tp->alive()) throw std::runtime_error("nemochonk: layer split lost a peer rank");
    position = uint32_t(pos + n);
    valid = true;
    return true;
}

}  // namespace tqllm
