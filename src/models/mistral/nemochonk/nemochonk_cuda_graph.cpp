#include "nemochonk_cuda_impl.hpp"

#include "common_kernels.cuh"
#include "debug.hpp"
#include "nemochonk_kernels.cuh"
#include "tp_comm.hpp"

#include <stdexcept>
#include <vector>

namespace tqllm {
using namespace tqllm_cuda;

namespace {

bool nc_graph_trace_on() {
    static const bool on = debug_on("nc_place_trace");
    return on;
}

}  // namespace

void NemoChonkCuda::init_decode_graphs() {
    decode_graphs.disabled = false;
    if (!decode_graphs.d_pos) decode_graphs.d_pos = alloc<int>(1);
    if (!decode_graphs.pinned_pos) decode_graphs.pinned_pos = alloc_host<int>(1);
    if (!graph_pos_ev) {
        cudaEvent_t ev = nullptr;
        nemochonk_check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "creating graph pos CUDA event");
        graph_pos_ev.reset(ev);
    }
}

void NemoChonkCuda::clear_decode_graphs(bool release_pos) noexcept {
    if (graph_pos_pending && graph_pos_ev) {
        (void)cudaEventSynchronize(graph_pos_ev.get());
        graph_pos_pending = false;
    } else if (stream) {
        (void)cudaStreamSynchronize(stream.get());
    }
    decode_graphs.tracker.invalidate();
    for (auto & ex : decode_graphs.execs) ex.reset();
    if (release_pos) {
        graph_pos_ev.reset();
        decode_graphs.d_pos = nullptr;
        decode_graphs.pinned_pos = nullptr;
    }
}

NemoChonkGraphStats NemoChonkCuda::decode_graph_stats() const noexcept {
    return {
        decode_graphs.tracker.captures(),
        decode_graphs.tracker.replays(),
        decode_graphs.tracker.invalidations(),
        decode_graphs.tracker.live_count(),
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

bool NemoChonkCuda::try_run_decode_graph(const uint32_t * ids, int pos, int n, bool sample, bool save_verify,
                                         bool need_logits_on_rank0, bool client, uint32_t * next_out) {
    std::vector<uint64_t> cur_gens;
    const bool all_res = all_local_moe_full_resident(&cur_gens);
    if (!all_res) {
        if (decode_graphs.tracker.live_count() > 0) clear_decode_graphs();
        return false;
    }
    if (!nemochonk_can_graph_step(/*is_prefill=*/false, /*has_capture=*/false, pos, n, kNemoChonkVerifyMax,
                                  decode_graphs.disabled, nc_graph_trace_on(),
                                  decode_graphs.d_pos != nullptr && decode_graphs.pinned_pos != nullptr, true)) {
        return false;
    }

    ensure_kv_mapped(pos + n);
    if (save_verify) ensure_verify_snapshots();

    const NemoChonkDsaGraphPlan dsa_plan = nemochonk_dsa_graph_plan(
        pos, n, cfg.idx_top_k, capacity, cfg.n_head, cfg.head_dim,
        dsa_mqa_split_scratch != nullptr, dsa_topk_scratch != nullptr);
    if (dsa_plan.sparse && !attn_caches.empty()) {
        ensure_indexer_scores(std::min(n, kNemoChonkIdxChunk), dsa_plan.seq_stride);
    }

    if (!all_local_moe_full_resident(&cur_gens)) {
        clear_decode_graphs();
        return false;
    }
    if (!decode_graphs.tracker.bank_gens.empty() && decode_graphs.tracker.bank_gens != cur_gens) {
        clear_decode_graphs();
    }

    const bool is_head_rank = (hi == cfg.n_layer);
    const bool greedy_head = sample && is_head_rank && (!client || samp.temperature <= 0.0f) &&
                             !need_logits_on_rank0 && !full_logits_;
    const bool greedy_in_graph = !tp && greedy_head;
    const bool use_vh_in_graph = greedy_head && can_use_verify_head(save_verify ? n : 1);
    const bool want_mtp_h = is_head_rank && mtp.loaded && (save_verify || sample);

    NemoChonkDecodeGraphKey key{};
    key.n = n;
    key.save_verify = save_verify;
    key.sample = sample;
    key.greedy_in_graph = greedy_in_graph || use_vh_in_graph;
    key.want_mtp_h = want_mtp_h;
    key.sparse = dsa_plan.sparse;
    key.mqa_splits = dsa_plan.mqa_splits;
    key.use_mb = dsa_plan.use_mb;
    key.seq_stride = dsa_plan.seq_stride;
    key.idx_scores_ptr = reinterpret_cast<uintptr_t>(dsa_idx_scores);

    int slot_idx = -1;
    const NemoChonkGraphAction action = decode_graphs.tracker.step(key, cur_gens, slot_idx);
    if (action == NemoChonkGraphAction::Warmup) {
        return false;
    }

    if (graph_pos_pending && graph_pos_ev) {
        nemochonk_check(cudaEventSynchronize(graph_pos_ev.get()), "waiting for prior decode graph pos");
        graph_pos_pending = false;
    }
    *decode_graphs.pinned_pos = pos;

    const int H = cfg.hidden, S = cfg.hc_mult;
    if (lo == 0) {
        embedding.gather_f32(ids, size_t(n), pinned_embed);
    } else {
        const auto t_wait0 = std::chrono::steady_clock::now();
        flush_deferred_async_promotes();
        relay_streams(/*send=*/false, n);
        synchronize_blocking("waiting for incoming peer relay");
        const double dt_us = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - t_wait0).count();
        if (debug_on("profile")) dec_prof.relay_ms += dt_us * 1.0e-3;
        if (dt_us > 10.0) last_relay_wait_us = last_relay_wait_us > 0.0 ? (0.75 * last_relay_wait_us + 0.25 * dt_us) : dt_us;
    }

    auto emit_body = [&](const int * d_pos_ptr, const NemoChonkDsaGraphPlan * plan_ptr, bool in_graph) {
        if (d_pos_ptr) {
            nemochonk_check(cudaMemcpyAsync(decode_graphs.d_pos, decode_graphs.pinned_pos, sizeof(int),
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
            const int hn = save_verify ? n : 1;
            const bool use_vh = use_vh_in_graph;
            const float * head_stream = save_verify ? streams_buf : (streams_buf + size_t(n - 1) * size_t(S * H));
            const bool head_h = use_vh || mat_wants_half(head, hn);
            float * raw_mtp = want_mtp_h ? (save_verify ? mtp.h_trunk_buf : mtp.h_prev_last) : nullptr;
            nemochonk_cuda::hc_read_rmsnorm(head_stream, hc_head_read, output_norm, x_buf,
                                            head_h ? input_half : nullptr, H, cfg.rms_eps, hn, s(), raw_mtp);
            if (use_vh) {
                run_verify_head_argmax(input_half, hn, next_token);
            } else {
                project_head_rows(x_buf, head_h ? input_half : nullptr, scores, hn);
                if (greedy_in_graph) {
                    const bool use_2p = n <= kNemoChonkVerifyMax;
                    common::argmax_finite_rows_2pass(scores, cfg.vocab, n, next_token,
                                                     use_2p ? argmax_scratch_v : nullptr,
                                                     use_2p ? argmax_scratch_i : nullptr, s());
                }
            }
            if (greedy_in_graph) {
                nemochonk_check(cudaMemcpyAsync(pinned_next_tokens, next_token, size_t(n) * sizeof(int),
                                                cudaMemcpyDeviceToHost, s()), "reading graphed next tokens");
            }
        }
        (void)in_graph;
    };

    bool launched_graph = false;
    if (action == NemoChonkGraphAction::Capture) {
        decode_graphs.execs[size_t(slot_idx)].reset();
        try {
            cudaGraph_t cg = capture_graph(s(), [&]() {
                emit_body(decode_graphs.d_pos, &dsa_plan, /*in_graph=*/true);
            });
            decode_graphs.execs[size_t(slot_idx)].reset(instantiate_graph(cg));
            nemochonk_check(cudaGraphLaunch(decode_graphs.execs[size_t(slot_idx)].get(), s()),
                            "launching captured decode graph");
            if (graph_pos_ev) {
                nemochonk_check(cudaEventRecord(graph_pos_ev.get(), s()), "recording decode graph pos");
                graph_pos_pending = true;
            }
            launched_graph = true;
        } catch (const std::exception & e) {
            if (moe_stream) {
                cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(moe_stream.get(), &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) {
                    cudaGraph_t orphan = nullptr;
                    (void)cudaStreamEndCapture(moe_stream.get(), &orphan);
                    if (orphan) (void)cudaGraphDestroy(orphan);
                }
            }
            (void)cudaGetLastError();
            std::fprintf(stderr, "nemochonk: decode graph capture failed: %s\n", e.what());
            decode_graphs.tracker.abort_capture(slot_idx);
            clear_decode_graphs();
            decode_graphs.disabled = true;
        } catch (...) {
            if (moe_stream) {
                cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(moe_stream.get(), &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) {
                    cudaGraph_t orphan = nullptr;
                    (void)cudaStreamEndCapture(moe_stream.get(), &orphan);
                    if (orphan) (void)cudaGraphDestroy(orphan);
                }
            }
            (void)cudaGetLastError();
            decode_graphs.tracker.abort_capture(slot_idx);
            clear_decode_graphs();
            decode_graphs.disabled = true;
        }
    } else {
        nemochonk_check(cudaGraphLaunch(decode_graphs.execs[size_t(slot_idx)].get(), s()),
                        "launching decode graph");
        if (graph_pos_ev) {
            nemochonk_check(cudaEventRecord(graph_pos_ev.get(), s()), "recording decode graph pos");
            graph_pos_pending = true;
        }
        launched_graph = true;
    }

    if (!launched_graph) {
        emit_body(/*d_pos_ptr=*/nullptr, /*plan_ptr=*/nullptr, /*in_graph=*/false);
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
            sample_tokens(n, first_pos, save_verify ? ids : nullptr, next_out, need_logits_on_rank0, client, false, use_vh_in_graph);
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
