#include "nemochonk_cuda_impl.hpp"

#include "common_kernels.cuh"
#include "debug.hpp"
#include "moe_common.cuh"
#include "nemochonk_kernels.cuh"
#include "tp_comm.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace tqllm {
using namespace tqllm_cuda;

void NemoChonkCuda::run_mtp_layer(const float * h_in, const uint32_t * toks, int kv_pos, int n,
                                  bool is_prefill, float * h_out, bool compute_logits, int tok_prompt_pos) {
    if (!mtp.loaded || n <= 0) return;
    const int H = cfg.hidden, L = cfg.moe_latent_dim;
    const int E = cfg.n_expert, K = cfg.n_expert_used;
    const auto & mw = mtp.layer;

    // 1. Gather embeddings + fuse [enorm(e), hnorm(h)] via mtp_linear -> standard 1-stream residual mtp.x_buf
    mtp_embed_up.wait("nemochonk: MTP embedding upload");
    embedding.gather_f32(toks, size_t(n), mtp.pinned_embed);
    if (is_prefill && tok_prompt_pos >= 0 && !active_images.empty()) {
        overlay_prompt_images(active_images, tok_prompt_pos, n, mtp.pinned_embed);
    }
    nemochonk_check(cudaMemcpyAsync(mtp.emb_buf, mtp.pinned_embed, size_t(n) * size_t(H) * sizeof(float),
                                    cudaMemcpyHostToDevice, s()), "uploading MTP embeddings");
    mtp_embed_up.record(s(), "nemochonk: MTP embedding upload");

    // Per-layer CUDA graphs for autoregressive n == 1 MTP rollout steps (kv_pos > 0 -> q_pos == kv_pos).
    // Prepare indexer scores BEFORE evaluating bank residency (`full_gpu` / `use_cpu`) because
    // `ensure_indexer_scores()` can shrink/drop expert banks under VRAM pressure.
    const bool unbanked = (mw.float_experts[0].p != nullptr);
    const bool overlap_ready = !unbanked && bank != nullptr;
    const bool mtp_shortcut = (mw.ffn_pre_exp_norm != nullptr);
    const bool known_h_ptrs = (h_in == mtp.h_in || h_in == mtp.h_cur) && (!h_out || h_out == mtp.h_cur);
    NemoChonkDsaGraphPlan dsa_plan{};
    bool do_mtp_lg = (n == 1) && !is_prefill && (h_out || compute_logits) && kv_pos > 0 &&
                     overlap_ready && known_h_ptrs && layer_graphs_enabled() && !graph_trace_on();
    if (do_mtp_lg) {
        do_mtp_lg = prepare_layer_graph_pos(kv_pos, 1, dsa_plan);
    }
    const bool full_gpu = overlap_ready && try_activate_full_bank(mw.moe_idx);
    const bool use_cpu = overlap_ready && !full_gpu && cpu_lane_active(mw.moe_idx) && bank->bank_ready(mw.moe_idx);
    const bool eh_h = mat_wants_half(mtp.eh_proj, n);
    const bool sc_h = mw.moe_pre_fused.p ? mat_wants_half(mw.moe_pre_fused, 1)
                                         : (mat_wants_half(mw.router, 1) || mat_wants_half(mw.latent_down, 1));
    const bool need_lat_h = use_cpu || mw.moe_idx < 0 || size_t(mw.moe_idx) >= moe_is_a8.size() || !moe_is_a8[size_t(mw.moe_idx)];
    const bool copy_cpu_x = use_cpu && pinned_cpu_x != nullptr;

    auto emit_eh = [&]() {
        nemochonk_cuda::mtp_cat_norms_f32(mtp.emb_buf, h_in, mtp.enorm, mtp.hnorm, mtp.cat_buf,
                                          eh_h ? input_half : nullptr, H, cfg.rms_eps, mtp.h_first, n, s());
        project(mtp.eh_proj, mtp.cat_buf, eh_h ? input_half : nullptr, mtp.x_buf, n);
    };
    const float * lat_p = (mw.moe_pre_fused.p && n == 1) ? (moe_pre_out + E) : lat_buf;
    auto emit_route = [&](const float * norm_in, const __half * norm_h) {
        const float * rl_p = nullptr;
        project_moe_pre(mw, norm_in, norm_h, 1, rl_p, lat_p);
        moe_common::route_sigmoid_topk(rl_p, mw.router_bias, expert_ids, route_weights, E, K,
                                       cfg.expert_weights_norm, cfg.routed_scale, cfg.router_bias_on_logits, 1, s());
        if (overlap_ready) {
            if (need_lat_h) common::f32_to_half(lat_p, expert_lat_h, L, s());
            if (!full_gpu) {
                nemochonk_check(cudaMemcpyAsync(pinned_experts, expert_ids, size_t(K) * sizeof(int),
                                                cudaMemcpyDeviceToHost, s()), "reading MTP routed IDs");
                if (copy_cpu_x) {
                    nemochonk_check(cudaMemcpyAsync(pinned_cpu_x, expert_lat_h, size_t(L) * sizeof(__half),
                                                    cudaMemcpyDeviceToHost, s()), "reading MTP latent inputs");
                }
            }
        }
    };
    float * last_h = mtp.x_buf + size_t(n - 1) * size_t(H);
    auto emit_post = [&](bool do_combine) {
        if (do_combine) {
            const bool lu_h = mat_wants_half(mw.latent_up, 1);
            nemochonk_cuda::moe_combine_rmsnorm_bf16(expert_down_b, route_weights, mw.routed_norm, routed_norm_buf,
                                                     lu_h ? input_half : nullptr, K, L, cfg.rms_eps, 1, s());
            project(mw.latent_up, routed_norm_buf, lu_h ? input_half : nullptr, routed_out_buf, 1);
        }
        if (cfg.n_expert_shared > 0) {
            common::add(shared_buf, routed_out_buf, H, s());
            common::add(last_h, shared_buf, H, s());
        } else {
            common::add(last_h, routed_out_buf, H, s());
        }
        if (h_out) {
            nemochonk_check(cudaMemcpyAsync(h_out, last_h, size_t(H) * sizeof(float),
                                            cudaMemcpyDeviceToDevice, s()), "saving MTP hidden state");
        }
        if (compute_logits) {
            const bool head_h = mat_wants_half(head, 1);
            common::rmsnorm(last_h, mtp.final_norm, x_buf, head_h ? input_half : nullptr, H, cfg.rms_eps, s(), 1);
            project_head_rows(x_buf, head_h ? input_half : nullptr, scores, 1);
        }
    };

    if (do_mtp_lg) {
        upload_layer_graph_pos(kv_pos, "nemochonk: MTP graph position");
        auto & mg = decode_graphs.mtp_graphs[(h_in == mtp.h_cur) ? 1u : 0u];
        const bool attn_h = dsa_wants_half(mw, 1);
        const bool ffn_h = sc_h || (cfg.n_expert_shared > 0 && mat_wants_half(mw.shared_up, 1));

        if (full_gpu) {
            clear_stale_partial_slots(mg);
            if (bank) bank->det_tick();
            const auto key = DecodeGraphState::make_key(
                DecodeGraphState::kLgFullGpu |
                (h_out ? DecodeGraphState::kLgMtpHOut : 0u) |
                (compute_logits ? DecodeGraphState::kLgMtpLogits : 0u),
                &dsa_plan);
            auto emit_all = [&](const int * dp, const NemoChonkDsaGraphPlan * pl) {
                emit_eh();
                if (mtp_shortcut) {
                    common::rmsnorm(mtp.x_buf, mw.ffn_pre_exp_norm, shortcut_buf, sc_h ? input_half : nullptr, H, cfg.rms_eps, s(), 1);
                    emit_route(shortcut_buf, sc_h ? input_half : nullptr);
                }
                common::rmsnorm(mtp.x_buf, mw.attn_norm, x_buf, attn_h ? input_half : nullptr, H, cfg.rms_eps, s(), 1);
                run_dsa_layer(mw, kv_pos, 1, attn_h ? input_half : nullptr, false, true, dp, pl);
                common::add(mtp.x_buf, y_buf, H, s());
                if (!mtp_shortcut) {
                    common::rmsnorm(mtp.x_buf, mw.ffn_norm, x_buf, ffn_h ? input_half : nullptr, H, cfg.rms_eps, s(), 1);
                    emit_route(x_buf, ffn_h ? input_half : nullptr);
                    if (cfg.n_expert_shared > 0) run_2mat_ffn(mw.shared_up, mw.shared_down, shared_buf, 1, ffn_h ? input_half : nullptr);
                } else if (cfg.n_expert_shared > 0) {
                    const bool sh_h = mat_wants_half(mw.shared_up, 1);
                    common::rmsnorm(mtp.x_buf, mw.ffn_norm, x_buf, sh_h ? input_half : nullptr, H, cfg.rms_eps, s(), 1);
                    run_2mat_ffn(mw.shared_up, mw.shared_down, shared_buf, 1, sh_h ? input_half : nullptr);
                }
                run_moe_routed_experts(mw, lat_p, 1, false, false, true, /*full_gpu=*/true,
                                       /*skip_det_tick=*/true, /*defer_combine_post=*/true);
                emit_post(true);
            };
            (void)run_layer_graph(mg.mid, key, bank->bank_gen(mw.moe_idx),
                                  [&]() { emit_all(decode_graphs.d_pos, &dsa_plan); },
                                  [&]() { emit_all(nullptr, nullptr); });
            return;
        }

        if (!mtp_shortcut) {
            const auto pkey = DecodeGraphState::make_key(
                (copy_cpu_x ? DecodeGraphState::kLgCopyCpuX : 0u) |
                (need_lat_h ? DecodeGraphState::kLgNeedLatH : 0u),
                &dsa_plan);
            auto emit_pre = [&](const int * dp, const NemoChonkDsaGraphPlan * pl) {
                emit_eh();
                common::rmsnorm(mtp.x_buf, mw.attn_norm, x_buf, attn_h ? input_half : nullptr, H, cfg.rms_eps, s(), 1);
                run_dsa_layer(mw, kv_pos, 1, attn_h ? input_half : nullptr, false, true, dp, pl);
                common::add(mtp.x_buf, y_buf, H, s());
                common::rmsnorm(mtp.x_buf, mw.ffn_norm, x_buf, ffn_h ? input_half : nullptr, H, cfg.rms_eps, s(), 1);
                emit_route(x_buf, ffn_h ? input_half : nullptr);
            };
            (void)run_layer_graph(mg.pre, pkey, 0u,
                                  [&]() { emit_pre(decode_graphs.d_pos, &dsa_plan); },
                                  [&]() { emit_pre(nullptr, nullptr); });
            nemochonk_check(cudaEventRecord(route_ev.get(), s()), "recording MTP shortcut route event");
            (void)cudaStreamQuery(s());

            if (cfg.n_expert_shared > 0) {
                auto emit_sh = [&]() { run_2mat_ffn(mw.shared_up, mw.shared_down, shared_buf, 1, ffn_h ? input_half : nullptr); };
                (void)run_layer_graph(mg.mid, DecodeGraphState::make_key(0u), 0u, emit_sh, emit_sh);
            }
        } else {
            const auto pkey = DecodeGraphState::make_key(
                (copy_cpu_x ? DecodeGraphState::kLgCopyCpuX : 0u) |
                (need_lat_h ? DecodeGraphState::kLgNeedLatH : 0u));
            auto emit_pre = [&]() {
                emit_eh();
                common::rmsnorm(mtp.x_buf, mw.ffn_pre_exp_norm, shortcut_buf, sc_h ? input_half : nullptr, H, cfg.rms_eps, s(), 1);
                emit_route(shortcut_buf, sc_h ? input_half : nullptr);
            };
            (void)run_layer_graph(mg.pre, pkey, 0u, emit_pre, emit_pre);
            nemochonk_check(cudaEventRecord(route_ev.get(), s()), "recording MTP shortcut route event");
            (void)cudaStreamQuery(s());

            const auto skey = DecodeGraphState::make_key(0u, &dsa_plan);
            auto emit_sh = [&](const int * dp, const NemoChonkDsaGraphPlan * pl) {
                common::rmsnorm(mtp.x_buf, mw.attn_norm, x_buf, attn_h ? input_half : nullptr, H, cfg.rms_eps, s(), 1);
                run_dsa_layer(mw, kv_pos, 1, attn_h ? input_half : nullptr, false, true, dp, pl);
                common::add(mtp.x_buf, y_buf, H, s());
                if (cfg.n_expert_shared > 0) {
                    const bool sh_h = mat_wants_half(mw.shared_up, 1);
                    common::rmsnorm(mtp.x_buf, mw.ffn_norm, x_buf, sh_h ? input_half : nullptr, H, cfg.rms_eps, s(), 1);
                    run_2mat_ffn(mw.shared_up, mw.shared_down, shared_buf, 1, sh_h ? input_half : nullptr);
                }
            };
            (void)run_layer_graph(mg.mid, skey, 0u,
                                  [&]() { emit_sh(decode_graphs.d_pos, &dsa_plan); },
                                  [&]() { emit_sh(nullptr, nullptr); });
        }

        run_moe_routed_experts(mw, lat_p, 1, false, false, true, /*full_gpu=*/false,
                               /*skip_det_tick=*/false, /*defer_combine_post=*/true);

        const auto okey = DecodeGraphState::make_key(
            (h_out ? DecodeGraphState::kLgMtpHOut : 0u) |
            (compute_logits ? DecodeGraphState::kLgMtpLogits : 0u));
        (void)run_layer_graph(mg.post, okey, 0u, [&]() { emit_post(true); }, [&]() { emit_post(true); });
        return;
    }

    emit_eh();

    // KV-only fast path (prefill & live-resume catchup): only K/V/indexer-K are persistent in the 1-layer MTP head;
    // when neither hidden output nor logits are requested, skip MQA, indexer top-K, shared expert, and all routed experts!
    if (!h_out && !compute_logits) {
        if (is_prefill && moe_dump->wants(cfg.n_layer)) capture_mtp_moe_inputs(n);
        const bool attn_h = dsa_wants_half(mw, n);
        common::rmsnorm(mtp.x_buf, mw.attn_norm, x_buf, attn_h ? input_half : nullptr, H, cfg.rms_eps, s(), n);
        run_dsa_layer(mw, kv_pos, n, attn_h ? input_half : nullptr, /*kv_only=*/true);
        return;
    }

    // 2. MTP DSA + MoE (only row n - 1 produces h_out / logits; rows 0..n-2 only populate DSA KV!):
    //    - Nano (mw.ffn_pre_exp_norm != nullptr): pre-attention Shortcut-MoE routed from RMSNorm(x, ffn_pre_exp_norm)
    //    - Flash (mw.ffn_pre_exp_norm == nullptr): standard post-attention MoE routed from RMSNorm(residual, ffn_norm)
    auto route_and_stage = [&](const float * norm_in, const __half * norm_h) {
        emit_route(norm_in, norm_h);
        if (overlap_ready && !full_gpu) {
            nemochonk_check(cudaEventRecord(route_ev.get(), s()), "recording MTP shortcut route event");
            (void)cudaStreamQuery(s());
        }
    };

    if (mtp_shortcut) {
        common::rmsnorm(last_h, mw.ffn_pre_exp_norm, shortcut_buf, sc_h ? input_half : nullptr, H, cfg.rms_eps, s(), 1);
        route_and_stage(shortcut_buf, sc_h ? input_half : nullptr);
    }

    // 3. DSA NoPE Sparse MQA (KV written for all n rows; attention computed only for row n - 1) + residual add
    const bool attn_h = dsa_wants_half(mw, n);
    common::rmsnorm(mtp.x_buf, mw.attn_norm, x_buf, attn_h ? input_half : nullptr, H, cfg.rms_eps, s(), n);
    run_dsa_layer(mw, kv_pos, n, attn_h ? input_half : nullptr, /*kv_only=*/false, /*last_row_only=*/true);
    common::add(last_h, y_buf, H, s());

    // 4. Shared expert + Routed experts + residual add on row n - 1 only
    if (!mtp_shortcut) {
        const bool ffn_h = sc_h || (cfg.n_expert_shared > 0 && mat_wants_half(mw.shared_up, 1));
        common::rmsnorm(last_h, mw.ffn_norm, x_buf, ffn_h ? input_half : nullptr, H, cfg.rms_eps, s(), 1);
        route_and_stage(x_buf, ffn_h ? input_half : nullptr);
        if (cfg.n_expert_shared > 0) {
            run_2mat_ffn(mw.shared_up, mw.shared_down, shared_buf, 1, ffn_h ? input_half : nullptr);
        }
    } else if (cfg.n_expert_shared > 0) {
        const bool sh_h = mat_wants_half(mw.shared_up, 1);
        common::rmsnorm(last_h, mw.ffn_norm, x_buf, sh_h ? input_half : nullptr, H, cfg.rms_eps, s(), 1);
        run_2mat_ffn(mw.shared_up, mw.shared_down, shared_buf, 1, sh_h ? input_half : nullptr);
    }
    run_moe_routed_experts(mw, lat_p, 1, /*is_prefill=*/false, /*save_verify=*/false, overlap_ready, full_gpu);
    emit_post(false);
}

// Expert inputs of the draft head for every prompt token (TQLLM_DEBUG=moe_dump, block number n_layer): the head reads them
// before its attention, so the fused prompt rows in mtp.x_buf are enough. A prompt of n tokens gives n - 1 rows.
void NemoChonkCuda::capture_mtp_moe_inputs(int n) {
    const auto & mw = mtp.layer;
    if (!mw.ffn_pre_exp_norm) throw std::invalid_argument("moe_dump: this draft head reads its experts after the attention");
    const int H = cfg.hidden, E = cfg.n_expert;
    const bool half = mw.moe_pre_fused.p ? mat_wants_half(mw.moe_pre_fused, n)
                                         : (mat_wants_half(mw.router, n) || mat_wants_half(mw.latent_down, n));
    __half * in = half ? input_half : nullptr;
    common::rmsnorm(mtp.x_buf, mw.ffn_pre_exp_norm, shortcut_buf, in, H, cfg.rms_eps, s(), n);
    const float * rl_p = nullptr;
    const float * lat_p = nullptr;
    project_moe_pre(mw, shortcut_buf, in, n, rl_p, lat_p);
    moe_common::route_sigmoid_topk(rl_p, mw.router_bias, expert_ids, route_weights, E, cfg.n_expert_used,
                                   cfg.expert_weights_norm, cfg.routed_scale, cfg.router_bias_on_logits, n, s());
    capture_moe_inputs(mw, lat_p, expert_ids, route_weights, n);
}

void NemoChonkCuda::mtp_draft_tokens(int count, std::vector<uint32_t> & out, bool client, bool * stopped_at_eos) {
    out.clear();
    if (stopped_at_eos) *stopped_at_eos = false;
    if (!mtp_enabled || count <= 0) return;
    decode_graphs.step_free_vram = std::numeric_limits<size_t>::max();
    if (mtp_live_ok && position <= capacity) mtp_pending_count = 0;
    const bool use_sampling = client && samp.temperature > 0.0f;
    const bool use_gpu_gumbel = use_sampling && full_vocab_draw(samp, cfg.vocab);

    if (hi == cfg.n_layer && mtp.loaded) {
        const HostTierCpuExec::ScopedCallerPin caller_pin(cpu_exec.get());
        auto build_recent = [&](const std::vector<uint32_t> & extra) {
            std::vector<uint32_t> recent;
            if (continuation_phase == 2 && !cont_recent.empty()) {
                recent = cont_recent;
                recent.insert(recent.end(), generated.begin(), generated.end());
            } else {
                recent = generated;
            }
            recent.insert(recent.end(), extra.begin(), extra.end());
            if (recent.size() > size_t(kPresenceLastN)) {
                recent.erase(recent.begin(), recent.end() - ptrdiff_t(kPresenceLastN));
            }
            return recent;
        };
        auto pick_draft = [&](uint32_t tok_pos, const std::vector<uint32_t> & drafted,
                              bool want_prob, float & out_prob) -> uint32_t {
            out_prob = 1.0f;
            const bool do_prob = want_prob && mtp.d_draft_prob && mtp.h_draft_prob;
            if (!use_sampling) {
                if (do_prob) {
                    nemochonk_cuda::argmax_top1_prob(scores, cfg.vocab, next_token, mtp.d_draft_prob, s(),
                                                     fitq2_experts ? mtp.d_prob_scratch : nullptr);
                    nemochonk_check(cudaMemcpyAsync(pinned_next_tokens, next_token, sizeof(int),
                                                    cudaMemcpyDeviceToHost, s()), "reading MTP argmax draft");
                    nemochonk_check(cudaMemcpyAsync(mtp.h_draft_prob, mtp.d_draft_prob, sizeof(float),
                                                    cudaMemcpyDeviceToHost, s()), "reading MTP draft prob");
                    synchronize();
                    out_prob = *mtp.h_draft_prob;
                } else {
                    common::argmax_finite_rows(scores, cfg.vocab, 1, next_token, s());
                    nemochonk_check(cudaMemcpyAsync(pinned_next_tokens, next_token, sizeof(int),
                                                    cudaMemcpyDeviceToHost, s()), "reading MTP argmax draft");
                    synchronize();
                }
                return (pinned_next_tokens[0] >= 0 && pinned_next_tokens[0] < cfg.vocab) ? uint32_t(pinned_next_tokens[0]) : 0u;
            }
            if (use_gpu_gumbel) {
                if (!gumbel_sampler) gumbel_sampler = std::make_unique<GumbelGpuSampler>();
                const auto recent = build_recent(drafted);
                gumbel_sampler->sample_rows(scores, cfg.vocab, 1, samp, &tok_pos, recent, nullptr, next_token, s());
                if (do_prob) {
                    nemochonk_cuda::token_softmax_prob(scores, cfg.vocab, next_token,
                                                       1.0f / samp.temperature, mtp.d_draft_prob, s(),
                                                       fitq2_experts ? mtp.d_prob_scratch : nullptr);
                    nemochonk_check(cudaMemcpyAsync(mtp.h_draft_prob, mtp.d_draft_prob, sizeof(float),
                                                    cudaMemcpyDeviceToHost, s()), "reading MTP sampled prob");
                }
                nemochonk_check(cudaMemcpyAsync(pinned_next_tokens, next_token, sizeof(int),
                                                cudaMemcpyDeviceToHost, s()), "reading MTP gumbel draft");
                synchronize();
                if (do_prob) out_prob = *mtp.h_draft_prob;
                return (pinned_next_tokens[0] >= 0 && pinned_next_tokens[0] < cfg.vocab) ? uint32_t(pinned_next_tokens[0]) : 0u;
            }
            float * hl = ensure_host_logits(size_t(cfg.vocab));
            nemochonk_check(cudaMemcpyAsync(hl, scores, size_t(cfg.vocab) * sizeof(float),
                                            cudaMemcpyDeviceToHost, s()), "reading MTP host logits");
            synchronize();
            if (!mask_nonfinite_logits(hl, cfg.vocab)) {
                out_prob = 0.0f;
                return 0u;
            }
            const auto recent = build_recent(drafted);
            const uint32_t tok = sample_reference(hl, cfg.vocab, samp, recent, gumbel_key(samp.seed, tok_pos));
            if (want_prob) {
                const float inv_t = 1.0f / samp.temperature;
                if (!(inv_t > 0.0f) || tok >= uint32_t(cfg.vocab)) {
                    out_prob = 0.0f;
                    return tok;
                }
                float mx = -std::numeric_limits<float>::infinity();
                for (int i = 0; i < cfg.vocab; ++i) {
                    if (hl[i] > mx) mx = hl[i];
                }
                double denom = 0.0;
                const bool inf_t = std::isinf(inv_t);
                if (std::isfinite(mx)) {
                    if (inf_t) {
                        for (int i = 0; i < cfg.vocab; ++i) {
                            if (hl[i] >= mx) denom += 1.0;
                        }
                    } else {
                        const float cut = mx - 32.0f * samp.temperature;  // exp(-32) < 1.3e-14 (below FP32 ULP)
                        for (int i = 0; i < cfg.vocab; ++i) {
                            const float v = hl[i];
                            if (v >= cut) denom += double(std::exp((v - mx) * inv_t));
                        }
                    }
                }
                float p = 0.0f;
                if (denom > 0.0 && std::isfinite(hl[tok])) {
                    const float diff = hl[tok] - mx;
                    const double num = (diff >= 0.0f) ? 1.0
                                     : (inf_t ? 0.0 : double(std::exp(diff * inv_t)));
                    p = float(num / denom);
                }
                out_prob = p;
            }
            return tok;
        };

        std::vector<uint32_t> drafted;
        drafted.reserve(size_t(count));
        mtp.last_draft_probs.clear();
        mtp.last_draft_probs.reserve(size_t(count));
        // Step d = 0: batched catch-up over committed trunk hidden states + pending_token -> draft[0]
        const int batch_n = int(mtp.pending_toks.size());
        if (batch_n <= 0) {
            // Fallback if pending_toks wasn't populated (e.g., after single-token decode)
            nemochonk_check(cudaMemcpyAsync(mtp.h_in, mtp.h_prev_last, size_t(cfg.hidden) * sizeof(float),
                                            cudaMemcpyDeviceToDevice, s()), "staging fallback MTP h_in");
            mtp.pending_toks = {pending_token};
        }
        const bool prof_mtp = debug_on("profile");
        const auto t_mtp0 = prof_mtp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const int bn = int(mtp.pending_toks.size());
        if (mtp.kv_pos + bn <= int(capacity)) {
            ensure_kv_mapped(std::min<int>(int(capacity), mtp.kv_pos + bn + std::max(0, count - 1)));
            run_mtp_layer(mtp.h_in, mtp.pending_toks.data(), mtp.kv_pos, bn, /*is_prefill=*/false,
                          mtp.h_cur, /*compute_logits=*/true);
            mtp.kv_pos += bn;
            mtp.pending_toks.clear();
            const bool adaptive_tau = !spec_draft_explicit;
            const int spill_tier = cluster_nvme_spill_tier;
            const bool nvme_spill = (spill_tier > 0);
            float prob = 1.0f;
            const bool want_p0 = (adaptive_tau && (nvme_spill || count > 1)) || prof_mtp;
            const uint32_t d0 = pick_draft(position + 1u, {}, want_p0, prob);
            float cum_prob = prob;
            if (nemochonk_mtp_should_continue_tier(0, cum_prob, prob, adaptive_tau, spill_tier)) {
                drafted.push_back(d0);
                mtp.last_draft_probs.push_back(cum_prob);
                // Steps d = 1 .. count - 1: autoregressive MTP rollout (speculative KV positions overwritten next step).
                // Under NVMe spill, gate on depth-escalating cumulative joint probability BEFORE rolling out or pushing `dk`
                // so low-confidence trailing drafts never trigger wasted trunk CPU/NVMe expert loads.
                for (int d = 1; d < count; ++d) {
                    if (!nemochonk_mtp_should_continue_tier(d, cum_prob, prob, adaptive_tau, spill_tier)) break;
                    const uint32_t prev_tok = drafted.back();
                    if (!ignore_eos && prev_tok == eos()) break;
                    const int tmp_kv = mtp.kv_pos + (d - 1);
                    if (tmp_kv >= int(capacity)) break;
                    run_mtp_layer(mtp.h_cur, &prev_tok, tmp_kv, 1, /*is_prefill=*/false,
                                  mtp.h_cur, /*compute_logits=*/true);
                    const bool want_p = (adaptive_tau && (nvme_spill || (d + 1 < count))) || prof_mtp;
                    const uint32_t dk = pick_draft(position + 1u + uint32_t(d), drafted, want_p, prob);
                    if (want_p) cum_prob *= prob;
                    if (!nemochonk_mtp_keep_after_rollout_tier(d, cum_prob, adaptive_tau, spill_tier)) break;
                    drafted.push_back(dk);
                    mtp.last_draft_probs.push_back(cum_prob);
                }
            }
        }
        if (prof_mtp) {
            dec_prof.mtp_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_mtp0).count();
        }
        if (cpu_exec) cpu_exec->park();

        out = std::move(drafted);
    }

    if (tp) {
        if (hi < cfg.n_layer) flush_deferred_async_promotes(/*committed_only=*/false, /*max_promotes=*/1);
        const int last = tp->world() - 1;
        std::array<int, kNemoChonkVerifyMax> mine;
        mine.fill(-1);
        if (hi == cfg.n_layer) {
            for (size_t d = 0; d < out.size() && d < mine.size(); ++d) mine[d] = int(out[d]);
        }
        std::vector<int> all(size_t(tp->world()) * size_t(kNemoChonkVerifyMax), -1);
        tp->ctl_all_gather(mine.data(), all.data(), sizeof(mine));
        if (hi < cfg.n_layer) {
            const int * src = all.data() + size_t(last) * size_t(kNemoChonkVerifyMax);
            out.clear();
            out.reserve(size_t(count));
            for (int d = 0; d < count && d < kNemoChonkVerifyMax; ++d) {
                if (src[d] < 0) break;
                out.push_back(uint32_t(src[d]));
            }
        }
        if (!tp->alive()) throw std::runtime_error("nemochonk: layer split lost a peer rank during MTP draft");
    }
    if (!ignore_eos) {
        for (size_t i = 0; i < out.size(); ++i) {
            if (out[i] == eos()) {
                if (i == 0 && stopped_at_eos) *stopped_at_eos = true;
                out.resize(i);
                break;
            }
        }
    }
}

void NemoChonkCuda::mtp_ingest_prefill(const uint32_t * ids, int pos, int n) {
    if (!mtp.loaded || n <= 0) return;
    ensure_kv_mapped(pos + n);
    const int H = cfg.hidden;
    if (pos == 0) {
        mtp.kv_pos = 0;
        mtp.has_prev_h = false;
        mtp.pending_toks.clear();
    }
    // streams_buf is free after final trunk readout + head projection; stage shifted h_in [0..m-1] there.
    if (pos == 0) {
        if (n > 1) {
            run_mtp_layer(mtp.h_trunk_buf, ids + 1, 0, n - 1, /*is_prefill=*/true, nullptr, /*compute_logits=*/false, 1);
            mtp.kv_pos = n - 1;
        }
    } else {
        nemochonk_check(cudaMemcpyAsync(streams_buf, mtp.h_prev_last, size_t(H) * sizeof(float),
                                        cudaMemcpyDeviceToDevice, s()), "staging MTP prev hidden");
        if (n > 1) {
            nemochonk_check(cudaMemcpyAsync(streams_buf + size_t(H), mtp.h_trunk_buf,
                                            size_t(n - 1) * size_t(H) * sizeof(float),
                                            cudaMemcpyDeviceToDevice, s()), "staging MTP chunk hidden");
        }
        run_mtp_layer(streams_buf, ids, pos - 1, n, /*is_prefill=*/true, nullptr, /*compute_logits=*/false, pos);
        mtp.kv_pos = pos + n - 1;
    }
    nemochonk_check(cudaMemcpyAsync(mtp.h_prev_last, mtp.h_trunk_buf + size_t(n - 1) * size_t(H),
                                    size_t(H) * sizeof(float), cudaMemcpyDeviceToDevice, s()),
                    "saving MTP last trunk hidden");
    mtp.has_prev_h = true;
}

void NemoChonkCuda::mtp_record_verify_commit(const uint32_t * next_ids, int accepted) {
    if (!mtp.loaded) return;
    const int H = cfg.hidden;
    const int count = accepted + 1;
    nemochonk_check(cudaMemcpyAsync(mtp.h_in, mtp.h_trunk_buf, size_t(count) * size_t(H) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, s()), "staging committed trunk h for MTP");
    mtp.pending_toks.assign(next_ids, next_ids + count);
}

void NemoChonkCuda::mtp_catchup_for_live_resume(uint32_t resume_pos) {
    if (!mtp.loaded || resume_pos == 0) return;
    const int H = cfg.hidden;
    const int pcnt = int(mtp.pending_toks.size());
    if (pcnt <= 0) {
        throw std::logic_error("nemochonk: MTP live resume missing pending token state");
    }
    const int catchup = pcnt - 1;
    if (mtp.kv_pos + catchup != int(resume_pos) - 1) {
        throw std::logic_error("nemochonk: MTP live resume cursor mismatch (" + std::to_string(mtp.kv_pos) +
                               " + " + std::to_string(catchup) + " != " + std::to_string(int(resume_pos) - 1) + ")");
    }
    if (catchup > 0) {
        ensure_kv_mapped(int(resume_pos));
        run_mtp_layer(mtp.h_in, mtp.pending_toks.data(), mtp.kv_pos, catchup, /*is_prefill=*/false,
                      nullptr, /*compute_logits=*/false);
        synchronize();
        mtp.kv_pos += catchup;
    }
    nemochonk_check(cudaMemcpyAsync(mtp.h_prev_last, mtp.h_in + size_t(catchup) * size_t(H),
                                    size_t(H) * sizeof(float), cudaMemcpyDeviceToDevice, s()),
                    "restoring MTP live h_prev_last");
    mtp.has_prev_h = true;
    mtp.pending_toks.clear();
}

}  // namespace tqllm
