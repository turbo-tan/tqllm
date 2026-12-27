#pragma once
// Flash-Next layer cores: GDN recurrence, attention (dense and QSA) and the hyper-connection mixer.
#include "debug.hpp"
#include <cstring>
#include "core/device_caps.hpp"
#include "fn_state.hpp"
#include "experts/moe_kernels.cuh"
#include "attn_volta.cuh"
#include "attn_route.hpp"
#include "common_kernels.cuh"
#include <cmath>
#include <optional>
#include <vector>
// conv / defer (several sequences): the conv rows go to conv (the batch buffer, row off), and the recurrence is recorded in
// defer for one tqllm_cuda::fn_gdn_multi launch over the batch instead of running here
// copies (several sequences): the rollback saves (history / qkv / conv / a / b) go into this list for one scatter_copy launch per
// layer after the batch (their sources are final once the conv ran; the saves are read only by a later step's rollback)
struct GdnPre { const float * qkv, * z, * a, * b; float * conv = nullptr; int off = 0; tqllm_cuda::GdnSeqs * defer = nullptr;
                tqllm_cuda::GdnFusedSeqs * fused_defer = nullptr;
                tqllm_cuda::PleConvSeqs * conv_defer = nullptr;
                std::vector<tqllm_cuda::ScatterItem> * copies = nullptr; };
inline bool gdn_fused_enabled() {
    static const bool on = [] {
        int dev = 0, ma = 0, mi = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return false;
        return tqllm::flashnext::gdn_fused_arch_ok(ma, mi);
    }();
    return on;
}
inline void recurrent_core(const Checkpoint & checkpoint, const float * input_p, float * result, int n,
                           int layer, const Fixtures * fixtures, RecurrentState * carry, const GdnPre * pre = nullptr, float * raw_out = nullptr,
                           const __half * input_h = nullptr, const __nv_bfloat16 * input_b = nullptr,
                           const int * d_par = nullptr, const int * d_dep = nullptr);
// the GDN alpha and beta projections of a decode block (BF16 weights) in one segmented launch: the same bits as two project()
// calls (tests/glue_fuse.cu); other cases: the two calls
inline void project_alpha_beta(const Checkpoint & checkpoint, const std::string & prefix, const float * x, float * alpha, float * beta,
                               int cols, int vh, int n) {
    const std::string an = prefix + "ssm_alpha.weight", bn = prefix + "ssm_beta.weight";
    const bool block_rows = vh <= 16 || (vh <= 1024 && cols >= 1024);  // fn_gemv_bf16_tokens' block-per-row path
    if (n <= 8 && block_rows && cols % 8 == 0 && checkpoint.bf16_gemv_here(an) && checkpoint.bf16_gemv_here(bn)) {
        tqllm_cuda::GemvSegs g; g.n = 2;
        g.w[0] = checkpoint.bf16_device(an); g.y[0] = alpha; g.ld[0] = vh; g.start[0] = 0; g.start[1] = vh;
        g.w[1] = checkpoint.bf16_device(bn); g.y[1] = beta; g.ld[1] = vh; g.start[2] = 2 * vh;
        tqllm_cuda::fn_gemv_bf16_segments(g, x, cols, n, checkpoint.stream_);
        return;
    }
    if (checkpoint.project_i8h_pair(an, bn, x, alpha, beta, cols, vh, n)) return;
    checkpoint.project(an, x, alpha, cols, vh, n);
    checkpoint.project(bn, x, beta, cols, vh, n);
}
// a decode block's output projection reads the FP16 image its producer wrote (gated RMS, attention gate): no conversion
inline bool decode_half_input(const Checkpoint & checkpoint, const std::string & name, int n, const Fixtures * fixtures) {
    return (n < 64 || (checkpoint.rt.block_seqs > 1 && !checkpoint.batch_fp8_active(n))) && !fixtures && !tqllm::debug_cstr("dump_gdn") && checkpoint.takes_half_input(name);
}
inline std::vector<float> recurrent_forward(const Checkpoint & checkpoint, const std::vector<float> & mixed,
                                        int layer, const Fixtures * fixtures = nullptr, RecurrentState * carry = nullptr) {
    const int n = int(mixed.size() / checkpoint.config.hidden);
    Device<float> input(mixed.size()), out(size_t(n) * checkpoint.config.hidden); input.put(mixed);
    recurrent_core(checkpoint, input.p, out.p, n, layer, fixtures, carry); return out.get();
}
inline void recurrent_core(const Checkpoint & checkpoint, const float * input_p, float * result, int n,
                           int layer, const Fixtures * fixtures, RecurrentState * carry, const GdnPre * pre, float * raw_out,
                           const __half * input_h, const __nv_bfloat16 * input_b,
                           const int * d_par, const int * d_dep) {
    (void) d_dep;
    const SideBranchScope branch_scope;
    const auto & c = checkpoint.config;
    const std::string suffix = "-" + std::to_string(layer), prefix = "blk." + std::to_string(layer) + ".";
    const int kh = checkpoint.key_heads, vh = checkpoint.value_heads, dim = checkpoint.state_dim;
    const int channels = (2 * kh + vh) * dim, taps = checkpoint.conv_kernel;
    require(kh > 0 && vh % kh == 0 && dim == 128 && taps == 4, "unsupported recurrent configuration");
    struct In { const float * p; } input{input_p};
    auto mk = [](const float * p, size_t count) {
        return p ? std::make_unique<Device<float>>(Device<float>::View{}, const_cast<float *>(p), count) : std::make_unique<Device<float>>(count);
    };
    // speculative single-sequence step (n > 1): the projections and the conv output land in the rollback buffers (no copies)
    const bool save_spec = carry && carry->spec && n > 1;
    const bool direct = save_spec && !pre;
    if (direct) {
        PersistentAlloc keep;
        auto grow = [](std::unique_ptr<Device<float>> & d, size_t count) { if (!d || d->count < count) d = std::make_unique<Device<float>>(count); };
        grow(carry->qkv_saved, size_t(n) * channels); grow(carry->conv_saved, size_t(n) * channels);
        grow(carry->a_saved, size_t(n) * vh); grow(carry->b_saved, size_t(n) * vh);
        if (d_par) { grow(carry->qk_ws, size_t(n) * 2 * kh * dim); grow(carry->gates_ws, size_t(n) * 2 * vh); }
    }
    const bool half_io = !pre && !direct && !save_spec && !raw_out && n > 64 && !fixtures && !tqllm::debug_cstr("dump_gdn") &&
                         checkpoint.takes_half_input(prefix + "attn_qkv.weight") && checkpoint.takes_half_input(prefix + "attn_gate.weight") &&
                         checkpoint.takes_half_input(prefix + "ssm_out.weight");
    const bool merged_gdn = n == 1 && !pre && !half_io && !fixtures &&
                            (tqllm::has_mma_m16n8() || !checkpoint.has_tensor(prefix + "attn_qkv.weight")) &&
                            checkpoint.has_tensor(prefix + "attn_qkv_gate.weight") && checkpoint.has_tensor(prefix + "ssm_beta_alpha.weight");
    std::unique_ptr<Device<float>> qkvg_buf, ba_buf;
    if (merged_gdn) { qkvg_buf = std::make_unique<Device<float>>(size_t(channels) + size_t(vh) * dim); ba_buf = std::make_unique<Device<float>>(size_t(2) * vh); }
    auto qkv_d = mk(pre ? pre->qkv : merged_gdn ? qkvg_buf->p : direct ? carry->qkv_saved->p : nullptr, size_t(n) * channels);
    auto z_d = mk(pre ? pre->z : merged_gdn ? qkvg_buf->p + channels : nullptr, size_t(n) * vh * dim);
    auto a_d = mk(pre ? pre->a : merged_gdn ? ba_buf->p + vh : direct ? carry->a_saved->p : nullptr, size_t(n) * vh);
    auto b_d = mk(pre ? pre->b : merged_gdn ? ba_buf->p : direct ? carry->b_saved->p : nullptr, size_t(n) * vh);
    auto & qkv = *qkv_d; auto & z = *z_d; auto & a = *a_d; auto & b = *b_d;
    std::unique_ptr<Device<__half>> qkvh, zh;
    if (half_io) { qkvh = std::make_unique<Device<__half>>(size_t(n) * channels); zh = std::make_unique<Device<__half>>(size_t(n) * vh * dim); }
    SideBranch * branch = nullptr;
    if (!pre) {
        const Checkpoint::SharedInput shared_in(checkpoint, input.p, size_t(n) * c.hidden, const_cast<__half *>(input_h));
        // prefill blocks: one BF16 image of the input for the BF16 alpha / beta projections (each converted it before)
        // (input_b: the caller's, e.g. the mixer's)
        std::unique_ptr<Device<__nv_bfloat16>> xb; const __nv_bfloat16 * xbp = input_b;
        if (!xbp && n > 64 && checkpoint.is_bf16(prefix + "ssm_alpha.weight") && checkpoint.is_bf16(prefix + "ssm_beta.weight")) {
            xb = std::make_unique<Device<__nv_bfloat16>>(size_t(n) * c.hidden); tqllm_cuda::f32_to_bf16(input.p, xb->p, xb->count, nullptr); xbp = xb->p; }
        const Checkpoint::SharedBf16 shared_b(checkpoint, xbp ? input.p : nullptr, size_t(n) * c.hidden, xbp);
        // a one-sequence decode step on device maps (tl_side): the gate, alpha and beta projections on the side branch beside
        // the qkv projection and the conv, joined before the recurrence (same projections of the same input)
        branch = tl_side && carry && carry->spec && !half_io ? &SideBranch::get() : nullptr;
        if (merged_gdn) {
            if (branch) {
                const Checkpoint::OnStream on(checkpoint, branch->fork());
                checkpoint.project(prefix + "ssm_beta_alpha.weight", input.p, ba_buf->p, c.hidden, 2 * vh, 1);
                branch->mark();
            }
            checkpoint.project(prefix + "attn_qkv_gate.weight", input.p, qkvg_buf->p, c.hidden, channels + vh * dim, 1);
            if (!branch) checkpoint.project(prefix + "ssm_beta_alpha.weight", input.p, ba_buf->p, c.hidden, 2 * vh, 1);
        } else {
            const FnSharedA8 shared_a8(checkpoint, prefix, "attn_qkv.weight", "attn_gate.weight", input.p, n);
            if (branch) {
                const Checkpoint::OnStream on(checkpoint, branch->fork());
                project_alpha_beta(checkpoint, prefix, input.p, a.p, b.p, c.hidden, vh, n);
                branch->mark();
                checkpoint.project(prefix + "attn_gate.weight", input.p, z.p, c.hidden, vh * dim, n);
            }
            if (half_io) {
                checkpoint.project(prefix + "attn_qkv.weight", input.p, nullptr, c.hidden, channels, n, qkvh->p);
                checkpoint.project(prefix + "attn_gate.weight", input.p, nullptr, c.hidden, vh * dim, n, zh->p);
            } else {
                if (branch || (!checkpoint.project_k6h_pair(prefix + "attn_qkv.weight", prefix + "attn_gate.weight", input.p, qkv.p, z.p, c.hidden, channels, vh * dim, n) &&
                               !checkpoint.project_u4h_pair(prefix + "attn_qkv.weight", prefix + "attn_gate.weight", input.p, qkv.p, z.p, c.hidden, channels, vh * dim, n))) {
                    checkpoint.project(prefix + "attn_qkv.weight", input.p, qkv.p, c.hidden, channels, n);
                    if (!branch) checkpoint.project(prefix + "attn_gate.weight", input.p, z.p, c.hidden, vh * dim, n);
                }
            }
            if (!branch) project_alpha_beta(checkpoint, prefix, input.p, a.p, b.p, c.hidden, vh, n);
        }
    }
    if (fixtures && fixtures->has("linear_attn_qkv_mixed" + suffix)) {
        compare("gdn_qkv_projection" + suffix, qkv.get(), fixtures->values("linear_attn_qkv_mixed" + suffix), .02);
        compare("gdn_z_projection" + suffix, z.get(), fixtures->values("z" + suffix), .02);
        const double dense_tolerance = checkpoint.cpu_q8_projection ? .002 : 2e-5;
        compare("gdn_alpha_projection" + suffix, a.get(), fixtures->values("alpha" + suffix), dense_tolerance);
        compare("gdn_beta_projection" + suffix, b.get(), fixtures->values("beta" + suffix), dense_tolerance);
    }
    const float * conv_weights = checkpoint.dense_device(prefix + "ssm_conv1d.weight");
    Device<float> history(size_t(taps - 1) * channels), next_history(history.count);
    auto convolved_d = mk(direct ? carry->conv_saved->p : pre && pre->conv ? pre->conv : nullptr, qkv.count); auto & convolved = *convolved_d;
    if (carry && !carry->history) {
        PersistentAlloc keep;
        carry->history = std::make_unique<Device<float>>(history.count);
        ck(cudaMemset(carry->history->p, 0, history.count * sizeof(float)));
    }
    if (!carry) ck(cudaMemsetAsync(history.p, 0, history.count * sizeof(float), nullptr));
    if (save_spec) {
        PersistentAlloc keep;
        if (!carry->old_history) carry->old_history = std::make_unique<Device<float>>(history.count);
        if (!carry->qkv_saved || carry->qkv_saved->count < qkv.count) carry->qkv_saved = std::make_unique<Device<float>>(qkv.count);
        // the conv below writes history2 and swaps, so this step leaves the pre-step history buffer alone: its save may be deferred
        if (pre && pre->copies) pre->copies->push_back({reinterpret_cast<const char *>(carry->history->p), reinterpret_cast<char *>(carry->old_history->p), history.count * sizeof(float)});
        else ck(cudaMemcpyAsync(carry->old_history->p, carry->history->p, history.count * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
        if (!direct) {
            if (pre && pre->copies) pre->copies->push_back({reinterpret_cast<const char *>(qkv.p), reinterpret_cast<char *>(carry->qkv_saved->p), qkv.count * sizeof(float)});
            else ck(cudaMemcpyAsync(carry->qkv_saved->p, qkv.p, qkv.count * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
        }
        carry->last_n = n; carry->channels = channels;
    }
    // The conv history and recurrent state go to a second buffer and the pointers swap (no D2D copy).
    if (carry && !carry->history2) { PersistentAlloc keep; carry->history2 = std::make_unique<Device<float>>(carry->history->count); }
    float * hist_out = carry ? carry->history2->p : next_history.p;
    const bool state_f16 = checkpoint.run.gdn_state_f16 && !fixtures;
    const size_t state_count = size_t(vh) * dim * dim;
    const size_t state_words = state_f16 ? (state_count + 1) / 2 : state_count;
    const size_t temp_words = carry && !fixtures ? 1 : state_words;  // unused with carry + swap
    Device<float> state(temp_words), next_state(temp_words);
    auto out_d = raw_out ? std::make_unique<Device<float>>(Device<float>::View{}, raw_out, size_t(n) * vh * dim) : std::make_unique<Device<float>>(size_t(n) * vh * dim);
    auto & out = *out_d;
    const float * neg_a = checkpoint.dense_device(prefix + "ssm_a"), * bias = checkpoint.dense_device(prefix + "ssm_dt.bias");
    if (carry) carry->state_f16 = state_f16;
    if (carry && !carry->state) {
        PersistentAlloc keep;
        carry->state = std::make_unique<Device<float>>(state_words);
        ck(cudaMemset(carry->state->p, 0, state_words * sizeof(float)));
    }
    if (!carry) ck(cudaMemsetAsync(state.p, 0, state.count * sizeof(float), nullptr));
    if (carry && !carry->state2) { PersistentAlloc keep; carry->state2 = std::make_unique<Device<float>>(state_words); }
    float * state_out = carry ? carry->state2->p : next_state.p;
    const bool fused_gdn = gdn_fused_enabled() && (!d_par || (carry && !checkpoint.gdn_grouped_heads)) &&
                           !fixtures && (!pre || !pre->defer) && !half_io && taps == 4 && dim == 128 &&
                           n >= 1 && n <= 16 && (vh % kh == 0);
    if (fused_gdn) {
        if (save_spec) {
            PersistentAlloc keep;
            auto keep_copy = [pre](std::unique_ptr<Device<float>> & dst, const Device<float> & src) {
                if (!dst || dst->count < src.count) dst = std::make_unique<Device<float>>(src.count);
                if (pre && pre->copies) pre->copies->push_back({reinterpret_cast<const char *>(src.p), reinterpret_cast<char *>(dst->p), src.count * sizeof(float)});
                else ck(cudaMemcpyAsync(dst->p, src.p, src.count * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
            };
            if (!carry->conv_saved || carry->conv_saved->count < qkv.count) carry->conv_saved = std::make_unique<Device<float>>(qkv.count);
            if (!direct) { keep_copy(carry->a_saved, a); keep_copy(carry->b_saved, b); }
            if (!carry->replay_out || carry->replay_out->count < out.count) carry->replay_out = std::make_unique<Device<float>>(out.count);
            carry->neg_a = neg_a; carry->bias = bias; carry->kh = kh; carry->vh = vh; carry->dim = dim; carry->eps = float(checkpoint.epsilon);
        }
        const float * state_in = carry ? carry->state->p : state.p;
        if (branch) branch->wait_mark();
        if (pre && pre->fused_defer && carry && !d_par) {
            auto & fd = *pre->fused_defer;
            require(fd.count < tqllm_cuda::GdnFusedSeqs::kMax, "GDN fused: too many sequences in one batch");
            fd.off[fd.count] = pre->off; fd.n[fd.count] = n; fd.f16 = state_f16;
            fd.history[fd.count] = carry->history->p; fd.next_history[fd.count] = hist_out;
            fd.conv_out[fd.count] = save_spec ? carry->conv_saved->p : nullptr;
            fd.state[fd.count] = state_in; fd.next_state[fd.count] = state_out;
            ++fd.count;
            std::swap(carry->history, carry->history2); std::swap(carry->state, carry->state2);
            return;
        }
        tqllm_cuda::fn_gdn_fused(qkv.p, carry ? carry->history->p : history.p, conv_weights, d_par ? nullptr : hist_out,
                                 save_spec ? carry->conv_saved->p : (direct ? convolved.p : nullptr), a.p, b.p, neg_a, bias, state_in,
                                 d_par ? nullptr : state_out, out.p, kh, vh, dim, n, float(checkpoint.epsilon), nullptr, state_f16,
                                 checkpoint.gdn_grouped_heads, d_par);
        if (carry) { std::swap(carry->history, carry->history2); std::swap(carry->state, carry->state2); }
    } else {
        if (pre && pre->conv_defer && carry && !d_par && !half_io && taps == 4 && (channels & 3) == 0) {
            auto & pc = *pre->conv_defer;
            require(pc.count < tqllm_cuda::PleConvSeqs::kMax, "GDN conv: too many sequences in one batch");
            pc.off[pc.count] = pre->off; pc.n[pc.count] = n;
            pc.hist[pc.count] = carry->history->p; pc.next[pc.count] = hist_out;
            ++pc.count;
        } else if (d_par) {
            if (half_io) tqllm_cuda::ple_conv_tree(qkvh->p, carry ? carry->history->p : history.p, conv_weights, d_par, convolved.p, channels, n, taps, 1, nullptr);
            else tqllm_cuda::ple_conv_tree(qkv.p, carry ? carry->history->p : history.p, conv_weights, d_par, convolved.p, channels, n, taps, 1, nullptr);
        } else {
            if (half_io) tqllm_cuda::ple_conv(qkvh->p, carry ? carry->history->p : history.p, conv_weights, convolved.p, hist_out, channels, n, taps, 1, nullptr);
            else tqllm_cuda::ple_conv(qkv.p, carry ? carry->history->p : history.p, conv_weights, convolved.p, hist_out, channels, n, taps, 1, nullptr);
        }
        if (carry) std::swap(carry->history, carry->history2);
        if (fixtures && fixtures->has("conv_output_silu" + suffix))
            compare("gdn_convolution" + suffix, convolved.get(), fixtures->values("conv_output_silu" + suffix), .02);
        if (save_spec) {
            PersistentAlloc keep;
            auto keep_copy = [pre](std::unique_ptr<Device<float>> & dst, const Device<float> & src) {
                if (!dst || dst->count < src.count) dst = std::make_unique<Device<float>>(src.count);
                if (pre && pre->copies) pre->copies->push_back({reinterpret_cast<const char *>(src.p), reinterpret_cast<char *>(dst->p), src.count * sizeof(float)});
                else ck(cudaMemcpyAsync(dst->p, src.p, src.count * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
            };
            if (!direct) { keep_copy(carry->conv_saved, convolved); keep_copy(carry->a_saved, a); keep_copy(carry->b_saved, b); }
            if (!carry->replay_out || carry->replay_out->count < out.count) carry->replay_out = std::make_unique<Device<float>>(out.count);
            carry->neg_a = neg_a; carry->bias = bias; carry->kh = kh; carry->vh = vh; carry->dim = dim; carry->eps = float(checkpoint.epsilon);
        }
        const float * state_in = carry ? carry->state->p : state.p;
        if (branch) branch->wait_mark();
        if (pre && pre->defer && carry) {
            auto & d = *pre->defer;
            require(d.count < tqllm_cuda::GdnSeqs::kMax, "GDN: too many sequences in one batch");
            d.off[d.count] = pre->off; d.n[d.count] = n; d.f16 = state_f16; d.state[d.count] = state_in; d.next[d.count] = state_out; ++d.count;
        } else if (d_par && carry) {
            require(!checkpoint.gdn_grouped_heads, "GDN tree verify: grouped value heads not implemented");
            tqllm_cuda::fn_gdn_tree(convolved.p, a.p, b.p, neg_a, bias, state_in, out.p, d_par,
                                    carry->qk_ws->p, carry->gates_ws->p, kh, vh, dim, n, float(checkpoint.epsilon), nullptr, state_f16);
        } else
            tqllm_cuda::fn_gdn(convolved.p, a.p, b.p, neg_a, bias, state_in, state_out, out.p, kh, vh, dim, n,
                               float(checkpoint.epsilon), nullptr, state_f16, checkpoint.gdn_grouped_heads);
        if (carry) std::swap(carry->state, carry->state2);
    }
    if (branch) branch->join();
    if (fixtures) compare("gdn_recurrent_output" + suffix, out.get(), fixtures->values("attn_output" + suffix), .02);
    if (fixtures && fixtures->has("new_state" + suffix))
        compare("gdn_recurrent_state" + suffix, next_state.get(), fixtures->values("new_state" + suffix), .02);
    if (raw_out) return;
    struct Out { float * p; } projected{result};
    // prefill blocks: the gated rows go to ssm_out as its FP16 input directly (no fp32 rows, no conversion; same values)
    if (n > 64 && (checkpoint.rt.block_seqs <= 1 || checkpoint.batch_fp8_active(n)) && !fixtures && !tqllm::debug_cstr("dump_gdn") && checkpoint.takes_half_input(prefix + "ssm_out.weight")) {
        uint8_t * x8 = nullptr, * mx_sx = nullptr;
        if (dim == 128 && ((vh * dim) % 128) == 0 && checkpoint.prepare_mxfp8_pre_x(prefix + "ssm_out.weight", vh * dim, c.hidden, n, &x8, &mx_sx)) {
            if (zh) tqllm_cuda::fn_gated_rms_h(out.p, zh->p, checkpoint.dense_device(prefix + "ssm_norm.weight"), nullptr, vh, dim, n, float(checkpoint.epsilon), nullptr, x8, mx_sx);
            else tqllm_cuda::fn_gated_rms_h(out.p, z.p, checkpoint.dense_device(prefix + "ssm_norm.weight"), nullptr, vh, dim, n, float(checkpoint.epsilon), nullptr, x8, mx_sx);
            checkpoint.project(prefix + "ssm_out.weight", nullptr, projected.p, vh * dim, c.hidden, n, nullptr, true);
            return;
        }
        Device<__half> gh(out.count);
        if (zh) tqllm_cuda::fn_gated_rms_h(out.p, zh->p, checkpoint.dense_device(prefix + "ssm_norm.weight"), gh.p, vh, dim, n, float(checkpoint.epsilon), nullptr);
        else tqllm_cuda::fn_gated_rms_h(out.p, z.p, checkpoint.dense_device(prefix + "ssm_norm.weight"), gh.p, vh, dim, n, float(checkpoint.epsilon), nullptr);
        const float * key = reinterpret_cast<const float *>(gh.p);  // never read: the projection takes the FP16 rows
        const Checkpoint::SharedInput shared(checkpoint, key, out.count, gh.p);
        checkpoint.project(prefix + "ssm_out.weight", key, projected.p, vh * dim, c.hidden, n);
        return;
    }
    Device<float> gated(out.count);
    const bool gh = decode_half_input(checkpoint, prefix + "ssm_out.weight", n, fixtures);
    Device<__half> gated_h(gh ? out.count : 1);
    tqllm_cuda::fn_gated_rms(out.p, z.p, checkpoint.dense_device(prefix + "ssm_norm.weight"), gated.p, vh, dim, n, float(checkpoint.epsilon), nullptr,
                             gh ? gated_h.p : nullptr);
    if (fixtures && fixtures->has("final_output" + suffix))
        compare("gdn_sigmoid_norm" + suffix, gated.get(), fixtures->values("final_output" + suffix), .02);
    { std::optional<Checkpoint::SharedInput> shared; if (gh) shared.emplace(checkpoint, gated.p, gated.count, gated_h.p);
      checkpoint.project(prefix + "ssm_out.weight", gated.p, projected.p, vh * dim, c.hidden, n); }
    if (const char * dump = tqllm::debug_cstr("dump_gdn")) {
        std::vector<float> pv(size_t(n) * c.hidden); ck(cudaMemcpy(pv.data(), result, pv.size() * 4, cudaMemcpyDeviceToHost));
        for (const auto & [tag, values] : {std::pair<std::string, std::vector<float>>{"gated", gated.get()}, {"projected", pv}}) {
            std::ofstream file(std::filesystem::path(dump) / ("gdn-" + tag + suffix + ".f32"), std::ios::binary);
            file.write(reinterpret_cast<const char *>(values.data()), std::streamsize(values.size() * sizeof(float)));
        }
    }
    if (fixtures) compare("gdn_projected_output" + suffix, [&] { std::vector<float> v(size_t(n) * c.hidden); ck(cudaMemcpy(v.data(), result, v.size() * 4, cudaMemcpyDeviceToHost)); return v; }(), fixtures->values("linear_attn_out" + suffix), .02);
}
// Decode reads of host K/V (TQFN_KV_HOST): one gather per layer, each with a 16K-row device cache of host rows (consecutive
// steps select mostly the same positions: at 128K 81.6 % of the host rows a step reads were read recently). Sized for the
// slot context and an 8-token verify block of attention_core's widest selection (top_k 2048 + ratio 4 - 1): no allocation
// inside graph capture. The compact rows and cell maps are one set for the trunk's layers (QsaGather shared: 12 x 34 MB -> 34 MB).
// kv_to_host makes them before the bank refill sizes the banks around them (made at the first
// decode step, after the refill took the free memory, a 145K prompt on a 3090 at slots=auto ran out of memory).
inline std::vector<std::unique_ptr<tqllm_cuda::QsaGather>> & host_gathers() {
    static std::vector<std::unique_ptr<tqllm_cuda::QsaGather>> gathers;
    return gathers;
}
inline std::unique_ptr<tqllm_cuda::QsaGather> & host_gather(int layer) {
    auto & gathers = host_gathers();
    if (size_t(layer) >= gathers.size()) gathers.resize(size_t(layer) + 1);
    return gathers[size_t(layer)];
}
// A gather that does not fit (its row cache is ~32 MB per layer; a 16 GB card at 64K context has ~150-500 MB free once the
// prompt ran, 3.3 gate) stays null and attention reads in place; not retried until the banks were sized again (bank_epoch).
inline std::vector<tqllm::flashnext::HostGatherOom> & host_gather_oom() {
    static std::vector<tqllm::flashnext::HostGatherOom> e;
    return e;
}
inline std::vector<tqllm::flashnext::HostGatherEpoch> & host_gather_cache_epochs() {
    static std::vector<tqllm::flashnext::HostGatherEpoch> e;
    return e;
}
inline bool host_gather_epoch_ok(int layer, const Checkpoint & cp, const void * keys) {
    const auto & e = host_gather_cache_epochs();
    return layer >= 0 && size_t(layer) < e.size() && e[size_t(layer)].ok(cp.rt.kv_epoch, &cp, keys);
}
inline void host_gather_mark_fresh(int layer, const Checkpoint & cp) {
    if (layer < 0) return;
    auto & e = host_gather_cache_epochs();
    if (size_t(layer) >= e.size()) e.resize(size_t(layer) + 1);
    e[size_t(layer)].mark_fresh(cp.rt.kv_epoch, &cp);
}
inline void host_gather_bind_keys(int layer, const Checkpoint & cp, const void * keys) {
    if (layer < 0) return;
    auto & e = host_gather_cache_epochs();
    if (size_t(layer) < e.size()) e[size_t(layer)].bind_keys(cp.rt.kv_epoch, &cp, keys);
}
inline void reset_host_gather_cache(const Checkpoint & cp, int layer, const void * keys, cudaStream_t stream) {
    if (auto & g = host_gather(layer)) {
        g->reset_cache(keys, stream);
        auto & e = host_gather_cache_epochs();
        if (layer >= 0) {
            if (size_t(layer) >= e.size()) e.resize(size_t(layer) + 1);
            e[size_t(layer)].mark_reset(cp.rt.kv_epoch, &cp, keys);
        }
    }
}
template <class Cache>
inline size_t pending_mtp_reserve(const Cache * mc, int layer, size_t mtp_bank_bytes) {
    return tqllm::flashnext::mtp_pending_reserve_bytes(
        mc != nullptr, mc && mc->bank_ready(layer), mc && mc->has_layout(layer), mtp_bank_bytes);
}
inline bool release_host_gathers() {
    bool had = false;
    ck(cudaDeviceSynchronize());
    for (auto & g : host_gathers()) { had |= bool(g); g.reset(); }
    for (auto & e : host_gather_cache_epochs()) e.clear();
    had |= tqllm_cuda::QsaGather::shrink_shared(0) > 0;
    return had;
}
inline size_t shrink_shared_host_gather(const Checkpoint & cp, int max_rows) {
    try {
        const size_t fr = tqllm_cuda::QsaGather::shrink_shared(max_rows);
        if (fr) { ++cp.rt.kv_epoch; ck(tqllm::trim_device_pool()); }
        return fr;
    } catch (const std::runtime_error & e) {
        if (!std::strstr(e.what(), "out of memory")) throw;
        (void)cudaGetLastError();
        ++cp.rt.kv_epoch;  // shrink freed old row buffers before realloc threw
        (void)tqllm::trim_device_pool();
        if (tqllm::debug_on("mem"))
            std::fprintf(stderr, "tqllm: host K/V gather shrink to %d rows ran out of memory: %s\n", max_rows, e.what());
        return 0;
    }
}
inline size_t planned_host_gather_bytes(const Checkpoint & cp, bool kv_host, bool uses_qsa, int plan_cap,
                                        size_t kv_keep, bool plan_grid, size_t gather_rb) {
    if (!tqllm::flashnext::plan_counts_gathers(kv_host, uses_qsa, size_t(plan_cap), kv_keep, false, plan_grid)) return 0;
    int trunk_attn = 0, built_trunk = 0;
    const auto & gathers = host_gathers();
    const int slots = cp.trunk_state_slots();
    for (int sl = 0; sl < slots; ++sl) {
        const int phys = (cp.loop_adapter && cp.loop_adapter->active())
            ? cp.loop_adapter->phys_layer(sl, cp.config.layers) : sl;
        if (cp.run.split && !cp.run.lr.owns(uint32_t(phys))) continue;
        if (!cp.has_tensor("blk." + std::to_string(phys) + ".indexer.k_proj.weight")) continue;
        ++trunk_attn;
        if (!plan_grid && size_t(sl) < gathers.size() && gathers[size_t(sl)]) ++built_trunk;
    }
    return tqllm::flashnext::qsa_gather_remaining_bytes(
        trunk_attn, built_trunk, tqllm_cuda::QsaGather::shared_rows(), gather_rb,
        tqllm::flashnext::kQsaGatherCacheRows, tqllm::flashnext::qsa_host_gather_max_cells(plan_cap, 0), 64, plan_grid);
}
inline bool ensure_host_gather_scratch(const Checkpoint & checkpoint, int layer, tqllm_cuda::QsaGather & gather,
                                       int need_cells, int slice_queries) {
    const int decode_rows = tqllm::flashnext::qsa_gather_rows(tqllm::flashnext::kQsaGatherDecodeQueries);
    const int need_rows = std::max(decode_rows, tqllm::flashnext::qsa_gather_rows(slice_queries));
    const int cur_cells = gather.scratch_cells(), cur_rows = gather.scratch_rows();
    if (cur_cells >= need_cells && cur_rows >= need_rows) return true;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(cudaStreamPerThread, &cs);
    if (cs != cudaStreamCaptureStatusNone) return false;
    const bool grow_rows = cur_rows < need_rows;
    auto & oom = host_gather_oom();
    if (size_t(layer) >= oom.size()) oom.resize(size_t(layer) + 1);
    if (grow_rows && oom[size_t(layer)].skips(checkpoint.rt.bank_epoch, need_rows)) return false;
    const auto & kvf = attn_kv_fmt(checkpoint, layer);
    const size_t row_bytes = kvf.key_bytes(1, checkpoint.attention_kvheads, checkpoint.attention_dim) +
                             kvf.value_bytes(1, checkpoint.attention_kvheads, checkpoint.attention_dim);
    const size_t keep_bytes = tqllm::flashnext::qsa_gather_keep_bytes(
        checkpoint.run.small_card, checkpoint.run.tune.reserve_set, checkpoint.run.tune.reserve_mb,
        tqllm::has_mma_m16n8(), checkpoint.run.unified_memory);
    if (!tqllm::flashnext::qsa_gather_growth_fits(tqllm::device_free_bytes(), row_bytes, cur_cells, need_cells,
                                                  cur_rows, need_rows, keep_bytes)) {
        if (grow_rows) oom[size_t(layer)].record(checkpoint.rt.bank_epoch, need_rows);
        if (tqllm::debug_on("mem"))
            std::fprintf(stderr, "tqllm: layer %d host K/V gather scratch growth (%d -> %d cells, %d -> %d rows) does not fit; attention reads in place\n",
                         layer, cur_cells, need_cells, cur_rows, need_rows);
        return false;
    }
    PersistentAlloc keep;
    try {
        gather.reserve_scratch(need_cells, need_rows, nullptr);
        return true;
    } catch (const std::runtime_error & e) {
        if (!std::strstr(e.what(), "out of memory")) throw;
        (void)cudaGetLastError();
        (void)tqllm::trim_device_pool();
        if (grow_rows) oom[size_t(layer)].record(checkpoint.rt.bank_epoch, need_rows);
        if (tqllm::debug_on("mem"))
            std::fprintf(stderr, "tqllm: layer %d host K/V gather scratch growth (%d -> %d cells, %d -> %d rows) ran out of memory; attention reads in place\n",
                         layer, cur_cells, need_cells, cur_rows, need_rows);
        return false;
    }
}
inline bool reclaim_host_gathers_for_mtp(const Checkpoint & cp, size_t mtp_bank_bytes, size_t spare) {
    const int dec_rows = tqllm::flashnext::qsa_gather_rows(tqllm::flashnext::kQsaGatherDecodeQueries);
    const size_t keep = tqllm::flashnext::qsa_gather_keep_bytes(cp.run.small_card, cp.run.tune.reserve_set,
        cp.run.tune.reserve_mb, tqllm::has_mma_m16n8(), cp.run.unified_memory);
    const size_t action_keep = tqllm::flashnext::qsa_gather_mtp_keep_bytes(keep, spare);
    const auto has_any = [] {
        return std::any_of(host_gathers().begin(), host_gathers().end(), [](const auto & g) { return bool(g); });
    };
    auto act = tqllm::flashnext::qsa_gather_mtp_action(tqllm::device_free_bytes(), mtp_bank_bytes, action_keep,
        tqllm_cuda::QsaGather::shared_rows(), dec_rows, has_any());
    if (act == tqllm::flashnext::GatherReclaim::ShrinkShared) {
        (void)shrink_shared_host_gather(cp, dec_rows);
        act = tqllm::flashnext::qsa_gather_mtp_action(tqllm::device_free_bytes(), mtp_bank_bytes, action_keep,
            tqllm_cuda::QsaGather::shared_rows(), dec_rows, has_any());
    }
    if (act == tqllm::flashnext::GatherReclaim::ReleaseAll && release_host_gathers()) {
        ++cp.rt.bank_epoch; ++cp.rt.kv_epoch; ck(tqllm::trim_device_pool());
    }
    return tqllm::can_refill_lent_bytes(tqllm::device_free_bytes(), mtp_bank_bytes, spare);
}
template <class Cache>
inline bool restore_mtp_bank_checked(const Checkpoint & cp, Cache & mc, int layer, size_t mtp_bank_bytes, size_t spare) {
    if (mc.bank_ready(layer) || !mc.has_layout(layer)) return false;
    if (!reclaim_host_gathers_for_mtp(cp, mtp_bank_bytes, spare)) return false;
    try {
        std::vector<int> ids(size_t(std::min(mc.plan_slots(layer), mc.experts())));
        for (size_t e = 0; e < ids.size(); ++e) ids[e] = int(e);
        (void) mc.prepare(layer, ids);
        mc.wait_misses();
        ck(cudaDeviceSynchronize());
        ++cp.rt.bank_epoch;
        return true;
    } catch (const std::exception & e) {
        mc.rollback_refill(layer);
        if (!std::strstr(e.what(), "out of memory")) throw;
        (void)cudaGetLastError();
        std::fprintf(stderr, "tqllm: MTP bank restore skipped: %s\n", e.what());
        return false;
    } catch (...) {
        mc.rollback_refill(layer);
        throw;
    }
}
inline void make_host_gather(const Checkpoint & checkpoint, int layer,
                             int slice_queries = tqllm::flashnext::kQsaGatherDecodeQueries,
                             int min_cells = 0) {
    auto & gather = host_gather(layer); if (gather) return;
    const int decode_rows = tqllm::flashnext::qsa_gather_rows(tqllm::flashnext::kQsaGatherDecodeQueries);
    const int init_rows = std::max(decode_rows, tqllm::flashnext::qsa_gather_rows(slice_queries));
    auto & oom = host_gather_oom();
    if (size_t(layer) >= oom.size()) oom.resize(size_t(layer) + 1);
    if (oom[size_t(layer)].skips(checkpoint.rt.bank_epoch, init_rows)) return;
    const auto & kvf = attn_kv_fmt(checkpoint, layer);
    const size_t k_row = kvf.key_bytes(1, checkpoint.attention_kvheads, checkpoint.attention_dim);
    const size_t v_row = kvf.value_bytes(1, checkpoint.attention_kvheads, checkpoint.attention_dim);
    // a gather is a speed path only: made while its own allocation (including metadata) leaves the engine's keep reserve
    // free; shared trunk scratch counts as ready only when its current rows already cover init_rows (#538).
    const int trunk_slots = checkpoint.trunk_state_slots();
    const bool shared = layer < trunk_slots;
    auto & gathers = host_gathers();
    const bool has_trunk = shared && std::any_of(
        gathers.begin(), gathers.begin() + std::min(size_t(std::max(0, trunk_slots)), gathers.size()),
        [](const auto & g) { return bool(g); });
    const int cache_rows = tqllm::flashnext::kQsaGatherCacheRows;
    const int max_cells = std::max(
        tqllm::flashnext::qsa_host_gather_max_cells(checkpoint.rt.kv_capacity, checkpoint.rt.kv_capacity_full),
        min_cells);
    const bool shared_ready = tqllm::flashnext::qsa_gather_shared_ready(
        shared, has_trunk, shared ? tqllm_cuda::QsaGather::shared_rows() : 0, decode_rows, slice_queries);
    const size_t keep_bytes = tqllm::flashnext::qsa_gather_keep_bytes(
        checkpoint.run.small_card, checkpoint.run.tune.reserve_set, checkpoint.run.tune.reserve_mb,
        tqllm::has_mma_m16n8(), checkpoint.run.unified_memory);
    if (!tqllm::flashnext::qsa_gather_fits(tqllm::device_free_bytes(), k_row + v_row, cache_rows, decode_rows,
                                           shared_ready, keep_bytes, slice_queries, max_cells)) {
        oom[size_t(layer)].record(checkpoint.rt.bank_epoch, init_rows); return;
    }
    PersistentAlloc keep;
    try {
        gather = std::make_unique<tqllm_cuda::QsaGather>(max_cells, k_row, v_row, cache_rows,
                                                         shared_ready ? decode_rows : init_rows, shared);  // the MTP layer's keeps its own
        host_gather_mark_fresh(layer, checkpoint);  // ctor clears tag_ to empty (-1)
    } catch (const std::runtime_error & e) {
        if (!std::strstr(e.what(), "out of memory")) throw;
        (void)cudaGetLastError();
        gather.reset(); oom[size_t(layer)].record(checkpoint.rt.bank_epoch, init_rows);
        if (tqllm::debug_on("mem")) std::fprintf(stderr, "tqllm: layer %d host K/V gather does not fit; attention reads in place\n", layer);
    }
}
// pre: q (with gate), k, v of this sequence's rows projected for a whole batch; raw_out: write the attention output
// there and stop before the gate and the output projection (both row-wise, done for the batch)
struct AttnPre { const float * qg, * k, * v; };
// Decode rows [pos, end) about to be written past the device tail (past the plan share, or into pages grow_kept appended
// on the host): their pages to the device first, the oldest device page to the host, so a write never lands on a host page
// after a device one (kv_host_is_prefix). Outside graph capture only: a captured step's tail is on the device (fn_step).
inline void kv_decode_tail_to_device(AttentionState & a, size_t k_rb, size_t v_rb, int pos, int end) {
    if (!a.k || !a.k->vmm || (a.k->range_on_device(k_rb, pos, end) && a.v->range_on_device(v_rb, pos, end))) return;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(cudaStreamPerThread, &cs);
    if (cs != cudaStreamCaptureStatusNone) return;
    // decode keeps the pool's cached blocks (its next step's scratch): a page the free memory does not hold takes the
    // oldest device page's place, or stays on the host
    a.k->ensure_range_on_device(k_rb, pos, end, a.len, false);
    a.v->ensure_range_on_device(v_rb, pos, end, a.len, false);
}
// the QSA selection scratch every layer shares, for a step of `rows` queries (qsa_scratch_rows)
inline tqllm_cuda::QsaBatchScratch * shared_qsa_scratch(const Checkpoint & cp, int rows, int ratio, int top_k) {
    auto & batch = cp.rt.qsa_batch;
    if (!batch || batch->max_queries < rows) {
        batch.reset(); ck(cudaDeviceSynchronize()); ck(tqllm::trim_device_pool());
        batch = std::make_unique<tqllm_cuda::QsaBatchScratch>(
            tqllm::flashnext::qsa_scratch_rows(rows, cp.rt.kv_capacity, tqllm::device_free_bytes()), cp.rt.kv_capacity, ratio, top_k);
    }
    return batch.get();
}
inline void attention_core(const Checkpoint & checkpoint, const float * input_p, float * result, int n,
                           int layer, const Fixtures * fixtures, AttentionState * carry, const AttnPre * pre = nullptr, float * raw_out = nullptr,
                           const __half * input_h = nullptr, const __nv_bfloat16 * input_b = nullptr,
                           const int * d_pos = nullptr, int d_pos_max = 0,
                           tqllm_cuda::QsaBatchScratch * qsa_batch_in = nullptr,
                           const int * d_par = nullptr, const int * d_dep = nullptr, int state_slot = -1);
inline std::vector<float> attention_forward(const Checkpoint & checkpoint, const std::vector<float> & mixed,
                                        int layer, const Fixtures * fixtures = nullptr, AttentionState * carry = nullptr) {
    const int n = int(mixed.size() / checkpoint.config.hidden);
    Device<float> input(mixed.size()), out(size_t(n) * checkpoint.config.hidden); input.put(mixed);
    attention_core(checkpoint, input.p, out.p, n, layer, fixtures, carry); return out.get();
}
inline void attention_core(const Checkpoint & checkpoint, const float * input_p, float * result, int n,
                           int layer, const Fixtures * fixtures, AttentionState * carry, const AttnPre * pre, float * raw_out,
                           const __half * input_h, const __nv_bfloat16 * input_b,
                           const int * d_pos, int d_pos_max,
                           tqllm_cuda::QsaBatchScratch * qsa_batch_in,
                           const int * d_par, const int * d_dep, int state_slot) {
    const SideBranchScope branch_scope;
    const auto & c = checkpoint.config;
    const int sl = state_slot >= 0 ? state_slot : layer;
    const std::string suffix = "-" + std::to_string(layer), prefix = "blk." + std::to_string(layer) + ".";
    const int heads = checkpoint.attention_heads, kvheads = checkpoint.attention_kvheads, dim = checkpoint.attention_dim;
    require(n > 0 && (n <= 2048 || (!fixtures && checkpoint.has_tensor(prefix + "indexer.k_proj.weight"))), "dense fixture exceeds QSA budget");
    struct In { const float * p; } input{input_p};
    auto mk = [](const float * p, size_t count) {
        return p ? std::make_unique<Device<float>>(Device<float>::View{}, const_cast<float *>(p), count) : std::make_unique<Device<float>>(count);
    };
    auto qg_d = mk(pre ? pre->qg : nullptr, size_t(n) * heads * dim * 2), k_d = mk(pre ? pre->k : nullptr, size_t(n) * kvheads * dim);
    auto v_d = mk(pre ? pre->v : nullptr, size_t(n) * kvheads * dim);
    auto & qg = *qg_d; auto & k = *k_d; auto & v = *v_d;
    Device<float> q(size_t(n) * heads * dim), kn(k.count);
    // a one-sequence decode step on device maps (tl_side): the k and v projections on the side branch beside the q projection
    // and its norm / rope, joined before the k norm (same projections of the same input)
    SideBranch * const branch = tl_side && carry && !pre && !fixtures ? &SideBranch::get() : nullptr;
    const FnSharedA8 shared_a8_attn(checkpoint, prefix, "attn_q.weight", "attn_k.weight", !pre ? input.p : nullptr, n);
    if (!pre) {
        const Checkpoint::SharedInput shared_in(checkpoint, input.p, size_t(n) * c.hidden, const_cast<__half *>(input_h));
        // BF16 q / k / v weights read the caller's BF16 image: a layer-major mixer may leave the F32 rows unwritten
        const Checkpoint::SharedBf16 shared_b(checkpoint, input_b ? input.p : nullptr, size_t(n) * c.hidden, input_b);
        auto proj_kv = [&] {
            if (!checkpoint.project_i8h_pair(prefix + "attn_k.weight", prefix + "attn_v.weight", input.p, k.p, v.p, c.hidden, kvheads * dim, n) &&
                !checkpoint.project_k6h_pair(prefix + "attn_k.weight", prefix + "attn_v.weight", input.p, k.p, v.p, c.hidden, kvheads * dim, kvheads * dim, n) &&
                !checkpoint.project_u4h_pair(prefix + "attn_k.weight", prefix + "attn_v.weight", input.p, k.p, v.p, c.hidden, kvheads * dim, kvheads * dim, n)) {
                checkpoint.project(prefix + "attn_k.weight", input.p, k.p, c.hidden, kvheads * dim, n);
                checkpoint.project(prefix + "attn_v.weight", input.p, v.p, c.hidden, kvheads * dim, n);
            }
        };
        if (branch) {
            const Checkpoint::OnStream on(checkpoint, branch->fork());
            proj_kv();
        }
        checkpoint.project(prefix + "attn_q.weight", input.p, qg.p, c.hidden, heads * dim * 2, n);
        if (!branch) proj_kv();
    }
    if (fixtures && fixtures->has("Qcur_full" + suffix)) {
        compare("attention_query_projection" + suffix, qg.get(), fixtures->values("Qcur_full" + suffix), .02);
        compare("attention_key_projection" + suffix, k.get(), fixtures->values("Kcur" + suffix, 0), .02);
        compare("attention_value_projection" + suffix, v.get(), fixtures->values("Vcur" + suffix, 0), .02);
    }
    const int pos = carry ? carry->len : 0;
    const size_t row = size_t(kvheads) * dim;
    const int cap = carry ? kv_cap(*carry, checkpoint.rt.kv_capacity) : 0;
    const auto & kvf = attn_kv_fmt(checkpoint, sl);
    const auto k_kind = fn_kv_kind(kvf, true), v_kind = fn_kv_kind(kvf, false);
    const bool quant_kv = k_kind != tqllm_cuda::QsaKvKind::Bf16 || v_kind != tqllm_cuda::QsaKvKind::Bf16;
    const size_t k_row_bytes = kvf.key_bytes(1, kvheads, dim), v_row_bytes = kvf.value_bytes(1, kvheads, dim);
    const int sparse_from_approx = std::max(2048, checkpoint.run.qsa_from);
    if (carry) {
        if (!carry->k) { PersistentAlloc keep;
                         const size_t most_k = size_t(std::max(cap, checkpoint.rt.kv_capacity_full)) * k_row_bytes;
                         const size_t most_v = size_t(std::max(cap, checkpoint.rt.kv_capacity_full)) * v_row_bytes;
                         const size_t kv_keep = size_t(fn_kv_host_keep(checkpoint));
                         const int world = checkpoint.run.split && !checkpoint.run.small_card ? int(checkpoint.run.ranges.size()) : 1;
                         const size_t max_rows = std::max(size_t(cap), size_t(checkpoint.rt.kv_capacity_full));
                         const bool allow_vmm = kv_host_enabled(&checkpoint) &&
                                                tqllm::flashnext::kv_vmm_pages(tqllm::has_mma_m16n8(), max_rows, kv_keep, world,
                                                                               checkpoint.run.parallel && checkpoint.run.prompt_cache);
                         const size_t init_dev_rows = allow_vmm ? kv_init_device_rows(checkpoint, size_t(cap), kv_keep) : size_t(cap);
                         carry->k = std::make_unique<KvBuf>(size_t(cap) * k_row_bytes, most_k, allow_vmm, init_dev_rows * k_row_bytes);
                         carry->v = std::make_unique<KvBuf>(size_t(cap) * v_row_bytes, most_v, allow_vmm, init_dev_rows * v_row_bytes); }
        if (quant_kv) {
            if (!carry->dense_k && pos < sparse_from_approx + 64) {
                PersistentAlloc keep;
                const auto dcaps = tqllm::flashnext::dense_kv_caps(cap, sparse_from_approx);
                carry->dense_k = std::make_unique<Device<__nv_bfloat16>>(size_t(dcaps.alloc_rows) * row);
                carry->dense_v = std::make_unique<Device<__nv_bfloat16>>(size_t(dcaps.alloc_rows) * row);
                carry->dense_read_cap = dcaps.read_rows;
                carry->dense_alloc_cap = dcaps.alloc_rows;
            } else if (carry->dense_k && pos >= sparse_from_approx + 128 && !d_par && !d_pos) {
                cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                cudaStreamIsCapturing(cudaStreamPerThread, &cs);
                if (cs == cudaStreamCaptureStatusNone) {
                    carry->dense_k.reset(); carry->dense_v.reset();
                    carry->dense_read_cap = 0; carry->dense_alloc_cap = 0;
                }
            }
        }
        require(pos + n <= cap, "decode context exceeds the attention KV capacity (pos " + std::to_string(pos) + " + " + std::to_string(n) + " > " + std::to_string(cap) + ")");
    }
    // decode blocks: q / k norm + RoPE, k and v into the cache rows in one launch (fn_attention_prep, the same bits)
    __nv_bfloat16 * prep_kc = carry ? (quant_kv ? nullptr : carry->k->p) : nullptr;
    __nv_bfloat16 * prep_vc = carry ? (quant_kv ? nullptr : carry->v->p) : nullptr;
    // the rows this call writes: a device-position graph's later replays write theirs once the caller mapped them
    // (fn_step / fn_mtp map each step's rows before it runs; #241 round 3: not the position bucket's rows up front)
    const int tail_end = carry ? tqllm::flashnext::kv_step_rows_end(pos, n, cap) : 0;
    if (carry && carry->k->vmm && n >= 64 && !d_par && !d_pos) {
        carry->k->ensure_range_on_device(k_row_bytes, pos, tail_end, carry->len);
        carry->v->ensure_range_on_device(v_row_bytes, pos, tail_end, carry->len);
    } else if (carry) {
        kv_decode_tail_to_device(*carry, k_row_bytes, v_row_bytes, pos, tail_end);
    }
    const bool tail_dev = carry && carry->k->range_on_device(k_row_bytes, pos, tail_end) &&
                          carry->v->range_on_device(v_row_bytes, pos, tail_end);
    Device<__nv_bfloat16> kb(quant_kv || !(carry && !fixtures && n < 64 && tail_dev) ? k.count : 1);
    Device<__nv_bfloat16> vb(quant_kv || !(carry && !fixtures && n < 64 && tail_dev) ? v.count : 1);
    if (quant_kv) { prep_kc = kb.p; prep_vc = vb.p; }
    const bool prep = carry && !fixtures && n < 64 && tail_dev &&
                      (!branch || (branch->join(), true)) &&
                      (d_par
                           ? tqllm_cuda::fn_attention_prep_tree(qg.p, k.p, v.p, checkpoint.dense_device(prefix + "attn_q_norm.weight"),
                                                                checkpoint.dense_device(prefix + "attn_k_norm.weight"), q.p, prep_kc,
                                                                prep_vc, heads, kvheads, dim, n, d_pos, d_dep, d_pos_max, checkpoint.rotary,
                                                                checkpoint.theta, float(checkpoint.epsilon), nullptr, quant_kv)
                           : d_pos
                           ? tqllm_cuda::fn_attention_prep_dpos(qg.p, k.p, v.p, checkpoint.dense_device(prefix + "attn_q_norm.weight"),
                                                                checkpoint.dense_device(prefix + "attn_k_norm.weight"), q.p, prep_kc,
                                                                prep_vc, heads, kvheads, dim, n, d_pos, d_pos_max, checkpoint.rotary,
                                                                checkpoint.theta, float(checkpoint.epsilon), nullptr, quant_kv)
                           : tqllm_cuda::fn_attention_prep(qg.p, k.p, v.p, checkpoint.dense_device(prefix + "attn_q_norm.weight"),
                                                           checkpoint.dense_device(prefix + "attn_k_norm.weight"), q.p,
                                                           quant_kv ? prep_kc : prep_kc + size_t(pos) * row,
                                                           quant_kv ? prep_vc : prep_vc + size_t(pos) * row,
                                                           heads, kvheads, dim, n, pos, checkpoint.rotary, checkpoint.theta,
                                                           float(checkpoint.epsilon), nullptr, quant_kv));
    if (!prep) {
        tqllm_cuda::fn_norm_rope(qg.p, checkpoint.dense_device(prefix + "attn_q_norm.weight"), q.p, heads, dim, n, pos, checkpoint.rotary, checkpoint.theta,
                                float(checkpoint.epsilon), true, nullptr);
        if (branch) branch->join();
        tqllm_cuda::fn_norm_rope(k.p, checkpoint.dense_device(prefix + "attn_k_norm.weight"), kn.p, kvheads, dim, n, pos, checkpoint.rotary, checkpoint.theta,
                                float(checkpoint.epsilon), false, nullptr);
        tqllm_cuda::f32_to_bf16(kn.p, kb.p, kn.count, nullptr);
        tqllm_cuda::f32_to_bf16(v.p, vb.p, v.count, nullptr);
    }
    auto out_d = raw_out ? std::make_unique<Device<float>>(Device<float>::View{}, raw_out, q.count) : std::make_unique<Device<float>>(q.count);
    auto & out = *out_d; struct Out { float * p; } projected{result};
    if (carry) {
        if (quant_kv) {
            // a captured graph (d_pos) replays at other positions of its bucket, also at ones the copy holds: the kernel checks each row
            const bool dense = d_pos || pos < carry->dense_alloc_cap;
            __nv_bfloat16 * dk = carry->dense_k && dense ? carry->dense_k->p : nullptr;
            __nv_bfloat16 * dv = carry->dense_v && dense ? carry->dense_v->p : nullptr;
            tqllm_cuda::qsa_quantize_kv(kb.p, vb.p, carry->k->p, carry->v->p, kvheads, dim, n, pos, k_kind, v_kind, nullptr, d_pos,
                                        dk, dv, carry->dense_alloc_cap);
        } else if (!prep) {
            ck(cudaMemcpyAsync(carry->k->p + size_t(pos) * row, kb.p, kb.count * sizeof(__nv_bfloat16), cudaMemcpyDefault, nullptr));
            ck(cudaMemcpyAsync(carry->v->p + size_t(pos) * row, vb.p, vb.count * sizeof(__nv_bfloat16), cudaMemcpyDefault, nullptr));
        }
        // QSA (the model's own long-context attention): every token's indexer key is kept; once the context passes the
        // indexer budget each query attends to its top-k selected positions (dense attention is the same below it)
        constexpr bool qsa_on = true;  // the model's sparse attention (dense is the same below the top-k budget)
        const bool has_indexer = qsa_on && checkpoint.has_tensor(prefix + "indexer.k_proj.weight");
        // prefill blocks: one BF16 image of the input for the BF16 indexer k / q projections
        std::unique_ptr<Device<__nv_bfloat16>> ixb; const __nv_bfloat16 * ixp = has_indexer ? input_b : nullptr;
        if (!ixp && has_indexer && n > 64 && checkpoint.is_bf16(prefix + "indexer.k_proj.weight") && checkpoint.is_bf16(prefix + "indexer.q_proj.weight")) {
            ixb = std::make_unique<Device<__nv_bfloat16>>(size_t(n) * c.hidden); tqllm_cuda::f32_to_bf16(input.p, ixb->p, ixb->count, nullptr); ixp = ixb->p; }
        const Checkpoint::SharedBf16 shared_ib(checkpoint, ixp ? input.p : nullptr, size_t(n) * c.hidden, ixp);
        const int top_k = 2048, ratio = 4, iheads = 4, idim = 128;
        const int sparse_from = std::max(top_k, checkpoint.run.qsa_from);
        if (has_indexer) {
            ArenaMark scratch;
            if (!carry->qsa) {
                // the indexer uses plain cudaMalloc: hand back what the async pool keeps reserved first when memory is short
                // (a trim per attention layer cost 0.3 s of idle GPU at 128K; the indexer state is tens of MB)
                { const size_t fr = tqllm::driver_free_bytes();
                  const size_t trim_below = tqllm::has_mma_m16n8() ? (size_t(1) << 30) : (size_t(256) << 20);
                  if (fr < trim_below) { ck(cudaDeviceSynchronize()); ck(tqllm::trim_device_pool()); } }
                PersistentAlloc keep; carry->qsa = std::make_unique<tqllm_cuda::QsaIndexer>(cap, ratio, top_k, iheads, idim,
                                   std::min(checkpoint.rotary, idim), checkpoint.theta, float(checkpoint.epsilon)); }
            if (carry->qsa->size() > pos) carry->qsa->truncate(pos);  // speculative rollback
            if (d_par) {
                if (!carry->ik_saved || carry->ik_saved->count < size_t(n) * idim) {
                    PersistentAlloc keep; carry->ik_saved = std::make_unique<Device<float>>(size_t(n) * idim);
                }
                checkpoint.project(prefix + "indexer.k_proj.weight", input.p, carry->ik_saved->p, c.hidden, idim, n);
            } else {
                Device<float> ik(size_t(n) * idim);
                checkpoint.project(prefix + "indexer.k_proj.weight", input.p, ik.p, c.hidden, idim, n);
                if (d_pos) carry->qsa->append_dpos(ik.p, n, checkpoint.dense_device(prefix + "indexer.k_norm.weight"), d_pos, d_pos_max, nullptr);
                else carry->qsa->append(ik.p, n, checkpoint.dense_device(prefix + "indexer.k_norm.weight"), nullptr);
            }
        }
        if (has_indexer && pos + n > sparse_from) {
            ArenaMark scratch;
            struct QsaTimer { double & ms; std::chrono::steady_clock::time_point t0;
                explicit QsaTimer(double & m) : ms(m) { if (kPrefillLog) { cudaDeviceSynchronize(); t0 = std::chrono::steady_clock::now(); } }
                ~QsaTimer() { if (kPrefillLog) { cudaDeviceSynchronize(); ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); } } } qsa_timer(checkpoint.rt.qsa_ms);
            Device<float> iq(size_t(n) * iheads * idim);
            checkpoint.project(prefix + "indexer.q_proj.weight", input.p, iq.p, c.hidden, iheads * idim, n);
            const float * qnorm = checkpoint.dense_device(prefix + "indexer.q_norm.weight");
            const int qb = std::min(n, checkpoint.rt.qsa_block);
            tqllm_cuda::QsaBatchScratch * batch_ptr = qsa_batch_in;
            if (!batch_ptr) batch_ptr = shared_qsa_scratch(checkpoint, qb, ratio, top_k);
            for (int q0 = 0; q0 < n; q0 += qb) {
                const int nb = std::min(qb, n - q0);
                require(!d_par || (q0 == 0 && nb == n), "QSA tree verify requires single batch");
                const auto sel = d_par
                    ? carry->qsa->select_batch_tree_dpos(iq.p, qnorm, carry->ik_saved->p, d_pos, d_dep, d_par,
                                                         checkpoint.dense_device(prefix + "indexer.k_norm.weight"),
                                                         d_pos_max, nb, *batch_ptr, nullptr)
                    : d_pos
                    ? carry->qsa->select_batch_dpos(iq.p + size_t(q0) * iheads * idim, qnorm, d_pos, d_pos_max, nb, *batch_ptr, nullptr)
                    : carry->qsa->select_batch(iq.p + size_t(q0) * iheads * idim, qnorm, pos + q0, nb, *batch_ptr, nullptr);
                const float * qp = q.p + size_t(q0) * heads * dim; float * op = out.p + size_t(q0) * heads * dim;
                tqllm::KvSelected att{carry->k->p, carry->v->p, qp, op, sel.positions, sel.valid, sel.width, nb,
                                      (d_pos ? d_pos_max : pos) + (d_par ? n : (q0 + 1)), heads, kvheads, dim};
                ArenaMark block_scratch;
                std::unique_ptr<Device<float>> sc, inv;
                const bool any_host_kv = carry->k->vmm && (carry->k->any_host() || carry->v->any_host());
                // the kernel follows the buffer kind, not where its pages sit now (free memory decides that): a VMM buffer
                // (TQFN_KV_HOST) always reads per query, so in place, gathered or a mix give the same bits (kv_reads_per_query)
                att.any_host = tqllm::flashnext::kv_reads_per_query(carry->k->vmm);
                const bool tc_qsa = tqllm_cuda::qsa_tc_ok(heads, kvheads, dim);
                if (nb >= 32 && !tc_qsa) {  // grouped scalar kernel needs scores/inv; TC QSA fuses softmax online
                    sc = std::make_unique<Device<float>>(size_t(nb) * heads * sel.width); inv = std::make_unique<Device<float>>(size_t(nb) * heads);
                    att.scores = sc->p; att.inv = inv->p;
                }
                // part of this layer's K/V in host memory (TQFN_KV_HOST): the selected rows go to one compact device copy
                // first (read once, wide loads, cached in HBM2), then attention reads that copy at full device speed. A prompt
                // slice gathers only when a cell it can read is on the host (the unwritten tail of a VMM buffer starts there):
                // in place, each query's result does not depend on the slice around it (prefill_gathers)
                const int reach = pos + q0 + nb;
                const bool host_in_reach = any_host_kv && !(carry->k->range_on_device(k_row_bytes, 0, reach) &&
                                                            carry->v->range_on_device(v_row_bytes, 0, reach));
                const bool want_gather = tqllm::flashnext::qsa_use_host_gather(
                    any_host_kv, nb, d_pos != nullptr, d_par != nullptr,
                    tqllm::flashnext::prefill_gathers(host_in_reach), checkpoint.rt.block_seqs);
                // made whenever missing, outside graph capture: a VMM buffer's unwritten tail starts on the host, so a
                // device-position step (DFlash2 tree verify) can reach here before kv_to_host made one (null gather:
                // segfault on TrueTok agentic, 3090, UD-IQ4_XS + DFlash2); a capture makes its gathers first (fn_step).
                // No gather (no memory for its row cache, or inside a capture): attention reads in place, per query, which
                // gives the same bits (kv_reads_per_query) - only slower when picked rows really sit on the host
                const int max_slice = tqllm::flashnext::qsa_host_gather_max_slice(nb);
                const int need_cells = tqllm::flashnext::qsa_host_gather_need_cells(
                    d_pos ? d_pos_max : pos, d_par ? n : (q0 + 1), nb);
                if (want_gather && !host_gather(sl)) {
                    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                    cudaStreamIsCapturing(cudaStreamPerThread, &cs);
                    if (cs == cudaStreamCaptureStatusNone)
                        make_host_gather(checkpoint, sl, max_slice, need_cells);
                }
                auto & gather_ref = host_gather(sl);
                bool epoch_ok = want_gather && gather_ref && host_gather_epoch_ok(sl, checkpoint, carry->k->p);
                const int written_from = epoch_ok ? pos : 0;  // a new request: the cache starts empty
                if (!d_pos && want_gather && gather_ref && !epoch_ok) {
                    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                    cudaStreamIsCapturing(cudaStreamPerThread, &cs);
                    if (cs == cudaStreamCaptureStatusNone) {
                        reset_host_gather_cache(checkpoint, sl, carry->k->p, nullptr);
                        epoch_ok = true;
                    }
                }
                if (want_gather && gather_ref &&
                    (d_pos ? tqllm::flashnext::qsa_gather_dpos_ready(gather_ref->scratch_cells(), need_cells,
                                                                     gather_ref->scratch_rows(), nb, sel.width, epoch_ok)
                           : ensure_host_gather_scratch(checkpoint, sl, *gather_ref, need_cells, max_slice))) {
                    host_gather_bind_keys(sl, checkpoint, carry->k->p);
                    auto & gather = gather_ref;
                    const int host_cells = std::max(carry->k->host_rows(k_row_bytes), carry->v->host_rows(v_row_bytes));
                    if (nb < 32) {
                        gather->run(sel.positions, sel.valid, nb, sel.width, (d_pos ? d_pos_max : pos) + (d_par ? n : (q0 + 1)),
                                    carry->k->p, carry->v->p, nullptr, host_cells, written_from, d_pos, d_par ? n : 1);
                        att.keys = gather->keys(); att.values = gather->values(); att.positions = gather->positions();
                        att.first_cells = nb * sel.width + 1;  // renumbered cells all lie below this; the causal cut is already applied
                        att.any_host = false;
                        kvf.attend_selected(att);
                        continue;
                    }
                    for (int s0 = 0; s0 < nb;) {
                        const int sn = tqllm::flashnext::qsa_host_gather_slice(nb - s0);
                        gather->run(sel.positions + size_t(s0) * sel.width, sel.valid + size_t(s0) * sel.width, sn, sel.width,
                                    pos + q0 + s0 + 1, carry->k->p, carry->v->p, nullptr, host_cells, written_from, nullptr, 1);
                        tqllm::KvSelected sub = att;
                        sub.keys = gather->keys();
                        sub.values = gather->values();
                        sub.query = qp + size_t(s0) * heads * dim;
                        sub.output = op + size_t(s0) * heads * dim;
                        sub.positions = gather->positions();
                        sub.valid = sel.valid + size_t(s0) * sel.width;
                        sub.tokens = sn;
                        sub.first_cells = sn * sel.width + 1;
                        sub.any_host = att.any_host;  // the per-query kernel, as in place
                        if (sc) sub.scores = sc->p + size_t(s0) * heads * sel.width;
                        if (inv) sub.inv = inv->p + size_t(s0) * heads;
                        kvf.attend_selected(sub);
                        s0 += sn;
                    }
                    continue;
                }
                kvf.attend_selected(att);
            }
        } else if (d_par) {
            const __nv_bfloat16 * dk = quant_kv ? carry->dense_k->p : carry->k->p;
            const __nv_bfloat16 * dv = quant_kv ? carry->dense_v->p : carry->v->p;
            Device<float> ws(tqllm_cuda::fn_dense_attention_workspace(heads, dim, n, d_pos_max));
            tqllm_cuda::fn_dense_attention_tree(q.p, dk, dv, out.p, heads, kvheads, dim, n, d_pos, d_par, d_pos_max, nullptr, ws.p);
        } else if (d_pos) {
            const __nv_bfloat16 * dk = quant_kv ? carry->dense_k->p : carry->k->p;
            const __nv_bfloat16 * dv = quant_kv ? carry->dense_v->p : carry->v->p;
            Device<float> ws(tqllm_cuda::fn_dense_attention_workspace(heads, dim, n, d_pos_max));
            tqllm_cuda::fn_dense_attention_dpos(q.p, dk, dv, out.p, heads, kvheads, dim, n, d_pos, d_pos_max, nullptr, ws.p);
        } else if (n >= 32 && tqllm_dev::attn_volta() && dim == 256 && heads % kvheads == 0 &&
                   (!quant_kv || (carry->dense_k && carry->dense_v && pos + n <= carry->dense_read_cap))) {
            const __nv_bfloat16 * dk = quant_kv ? carry->dense_k->p : carry->k->p;
            const __nv_bfloat16 * dv = quant_kv ? carry->dense_v->p : carry->v->p;
            Device<__nv_bfloat16> qb(q.count), ob(out.count);
            Device<int> dseq0(1);
            const int s0 = pos + 1;
            ck(cudaMemcpyAsync(dseq0.p, &s0, sizeof(int), cudaMemcpyHostToDevice, nullptr));
            tqllm_cuda::f32_to_bf16(q.p, qb.p, q.count, nullptr);
            tqllm_cuda::volta_prefill(qb.p, dk, dv, ob.p, dseq0.p, n, heads, kvheads, 1.f / std::sqrt(float(dim)), true,
                                      tqllm_cuda::VoltaKv::bf16, nullptr);
            tqllm_cuda::common::bf16_to_f32(ob.p, out.p, out.count, nullptr);
        } else if (n < 32 || !tqllm_cuda::qsa_attention_dense_tc_fmt(
                       q.p,
                       (quant_kv && carry->dense_k && carry->dense_v && pos + n <= carry->dense_read_cap) ? carry->dense_k->p : carry->k->p,
                       (quant_kv && carry->dense_k && carry->dense_v && pos + n <= carry->dense_read_cap) ? carry->dense_v->p : carry->v->p,
                       out.p, n, pos + 1, heads, kvheads, dim,
                       (quant_kv && carry->dense_k && carry->dense_v && pos + n <= carry->dense_read_cap) ? tqllm_cuda::QsaKvKind::Bf16 : k_kind,
                       (quant_kv && carry->dense_k && carry->dense_v && pos + n <= carry->dense_read_cap) ? tqllm_cuda::QsaKvKind::Bf16 : v_kind,
                       nullptr)) {
            // prefill blocks below the indexer budget take the tensor-core kernel the selected path uses above it; decode and
            // verify blocks keep the split-K kernel
            const __nv_bfloat16 * dk = quant_kv ? carry->dense_k->p : carry->k->p;
            const __nv_bfloat16 * dv = quant_kv ? carry->dense_v->p : carry->v->p;
            Device<float> ws(tqllm_cuda::fn_dense_attention_workspace(heads, dim, n, pos));
            tqllm_cuda::fn_dense_attention(q.p, dk, dv, out.p, heads, kvheads, dim, n, pos, nullptr, ws.p);
        }
        carry->len += n;
    } else {
        Device<float> ws(tqllm_cuda::fn_dense_attention_workspace(heads, dim, n, 0));
        tqllm_cuda::fn_dense_attention(q.p, kb.p, vb.p, out.p, heads, kvheads, dim, n, 0, nullptr, ws.p);
    }
    if (fixtures && fixtures->has("attn_pregate" + suffix))
        compare("attention_causal_output" + suffix, out.get(), fixtures->values("attn_pregate" + suffix), .02);
    if (raw_out) return;
    if (n > 64 && (checkpoint.rt.block_seqs <= 1 || checkpoint.batch_fp8_active(n)) && !fixtures && checkpoint.takes_half_input(prefix + "attn_output.weight")) {  // prefill: the gated rows in FP16 only
        uint8_t * x8 = nullptr, * mx_sx = nullptr;
        if ((dim % 128) == 0 && ((heads * dim) % 128) == 0 && checkpoint.prepare_mxfp8_pre_x(prefix + "attn_output.weight", heads * dim, c.hidden, n, &x8, &mx_sx)) {
            tqllm_cuda::fn_attention_gate_h(out.p, qg.p, nullptr, heads, dim, n, nullptr, x8, mx_sx);
            checkpoint.project(prefix + "attn_output.weight", nullptr, projected.p, heads * dim, c.hidden, n, nullptr, true);
            return;
        }
        Device<__half> oh(out.count);
        tqllm_cuda::fn_attention_gate_h(out.p, qg.p, oh.p, heads, dim, n, nullptr);
        const float * key = reinterpret_cast<const float *>(oh.p);
        const Checkpoint::SharedInput shared(checkpoint, key, out.count, oh.p);
        checkpoint.project(prefix + "attn_output.weight", key, projected.p, heads * dim, c.hidden, n);
        return;
    }
    const bool oh = decode_half_input(checkpoint, prefix + "attn_output.weight", n, fixtures);
    Device<__half> out_h(oh ? out.count : 1);
    tqllm_cuda::fn_attention_gate(out.p, qg.p, heads, dim, n, nullptr, oh ? out_h.p : nullptr);
    if (fixtures && fixtures->has("attn_gated" + suffix))
        compare("attention_gated_output" + suffix, out.get(), fixtures->values("attn_gated" + suffix), .02);
    { std::optional<Checkpoint::SharedInput> shared; if (oh) shared.emplace(checkpoint, out.p, out.count, out_h.p);
      checkpoint.project(prefix + "attn_output.weight", out.p, projected.p, heads * dim, c.hidden, n); }
    if (fixtures) compare("attention_projected_output" + suffix, [&] { std::vector<float> v2(size_t(n) * c.hidden); ck(cudaMemcpy(v2.data(), result, v2.size() * 4, cudaMemcpyDeviceToHost)); return v2; }(), fixtures->values("attn_output" + suffix), .02);
}
// Decode blocks of several sequences, every context within the indexer budget: norm / RoPE, the K/V appends, the indexer
// keys and the attention of all sequences in one launch each instead of one per sequence. Per sequence the same operations
// as attention_core (bit-identical); false (nothing done) when a sequence needs the per-sequence path.
struct AttnSeg { AttentionState * carry; int off, n; int pos_bucket = 0; };
inline bool attention_multi(const Checkpoint & checkpoint, const float * input_p, const std::vector<AttnSeg> & segs, int n, int layer,
                            const AttnPre & pre, float * raw_out, const int * d_pos = nullptr, int sl = -1) {
    const auto & c = checkpoint.config;
    const std::string prefix = "blk." + std::to_string(layer) + ".";
    const int heads = checkpoint.attention_heads, kvheads = checkpoint.attention_kvheads, dim = checkpoint.attention_dim;
    const int top_k = 2048, ratio = 4, iheads = 4, idim = 128;  // attention_core's QSA shape
    const bool has_indexer = checkpoint.has_tensor(prefix + "indexer.k_proj.weight");
    const auto & kvf = sl >= 0 ? attn_kv_fmt(checkpoint, sl) : kv_fmt(&checkpoint);
    const auto k_kind = fn_kv_kind(kvf, true), v_kind = fn_kv_kind(kvf, false);
    const bool quant_kv = k_kind != tqllm_cuda::QsaKvKind::Bf16 || v_kind != tqllm_cuda::QsaKvKind::Bf16;
    if (segs.size() < 2 || segs.size() > size_t(tqllm_cuda::AttnSeqs::kMax) || dim % 32 || dim > 256) return false;
    if (quant_kv && (!(k_kind == tqllm_cuda::QsaKvKind::Q8 && (v_kind == tqllm_cuda::QsaKvKind::Q8 || v_kind == tqllm_cuda::QsaKvKind::Q4)) ||
                     dim != 256 || !d_pos)) return false;
    const size_t row = size_t(kvheads) * dim;
    const size_t k_row_bytes = kvf.key_bytes(1, kvheads, dim), v_row_bytes = kvf.value_bytes(1, kvheads, dim);
    const int sparse_from_approx = std::max(2048, checkpoint.run.qsa_from);
    int longest = 0;
    for (const auto & sg : segs) {
        if (!sg.carry || sg.n >= 32) return false;
        const int cap = kv_cap(*sg.carry, checkpoint.rt.kv_capacity);
        const int check_end = (d_pos && sg.pos_bucket > 0) ? sg.pos_bucket : (sg.carry->len + sg.n);
        if ((has_indexer && check_end > top_k) || sg.carry->len + sg.n > cap || check_end > cap) return false;
        if (quant_kv) {
            const auto dcaps = tqllm::flashnext::dense_kv_caps(cap, sparse_from_approx);
            if (check_end > dcaps.read_rows || sg.carry->len + sg.n > dcaps.read_rows) return false;
            if (sg.carry->len > 0 && (!sg.carry->dense_k || !sg.carry->dense_v || check_end > sg.carry->dense_read_cap)) return false;
        }
        longest = std::max(longest, check_end);
    }
    if (!tqllm::flashnext::attention_multi_fits(n, heads, dim, longest)) return false;
    tqllm_cuda::AttnSeqs seqs; seqs.count = int(segs.size()); seqs.d_pos = d_pos;
    tqllm_cuda::AttnPrepSeqs pseqs; pseqs.count = int(segs.size()); pseqs.d_pos = d_pos;
    tqllm_cuda::QsaQuantKvMulti qseqs; qseqs.count = int(segs.size()); qseqs.d_pos = d_pos;
    std::vector<int> max_pos_vec; max_pos_vec.reserve(segs.size());
    for (size_t i = 0; i < segs.size(); ++i) {
        AttentionState & carry = *segs[i].carry;
        const int cap = kv_cap(carry, checkpoint.rt.kv_capacity);
        if (!carry.k) {
            // attention_core's placement: VMM where kv_vmm_pages wants it, a device share of kv_device_rows
            PersistentAlloc keep;
            const size_t max_rows = std::max(size_t(cap), size_t(checkpoint.rt.kv_capacity_full));
            const size_t kv_keep = size_t(fn_kv_host_keep(checkpoint));
            const int world = checkpoint.run.split && !checkpoint.run.small_card ? int(checkpoint.run.ranges.size()) : 1;
            const bool allow_vmm = kv_host_enabled(&checkpoint) &&
                                   tqllm::flashnext::kv_vmm_pages(tqllm::has_mma_m16n8(), max_rows, kv_keep, world,
                                                                  checkpoint.run.parallel && checkpoint.run.prompt_cache);
            const size_t dev_rows = allow_vmm ? kv_init_device_rows(checkpoint, size_t(cap), kv_keep) : size_t(cap);
            carry.k = std::make_unique<KvBuf>(size_t(cap) * k_row_bytes, max_rows * k_row_bytes, allow_vmm, dev_rows * k_row_bytes);
            carry.v = std::make_unique<KvBuf>(size_t(cap) * v_row_bytes, max_rows * v_row_bytes, allow_vmm, dev_rows * v_row_bytes);
        }
        if (quant_kv && !carry.dense_k && carry.len < sparse_from_approx + 64) {
            PersistentAlloc keep;
            const auto dcaps = tqllm::flashnext::dense_kv_caps(cap, sparse_from_approx);
            carry.dense_k = std::make_unique<Device<__nv_bfloat16>>(size_t(dcaps.alloc_rows) * row);
            carry.dense_v = std::make_unique<Device<__nv_bfloat16>>(size_t(dcaps.alloc_rows) * row);
            carry.dense_read_cap = dcaps.read_rows;
            carry.dense_alloc_cap = dcaps.alloc_rows;
        }
        kv_decode_tail_to_device(carry, k_row_bytes, v_row_bytes, carry.len, carry.len + segs[i].n);
        const int mp = (d_pos && segs[i].pos_bucket > 0) ? segs[i].pos_bucket : carry.len;
        max_pos_vec.push_back(mp);
        seqs.off[i] = segs[i].off; seqs.n[i] = segs[i].n; seqs.pos[i] = mp;
        seqs.k[i] = quant_kv ? carry.dense_k->p : carry.k->p;
        seqs.v[i] = quant_kv ? carry.dense_v->p : carry.v->p;
        pseqs.off[i] = segs[i].off; pseqs.n[i] = segs[i].n; pseqs.pos[i] = mp;
        pseqs.k[i] = carry.k->p; pseqs.v[i] = carry.v->p;
        if (quant_kv) {
            qseqs.off[i] = segs[i].off; qseqs.n[i] = segs[i].n; qseqs.pos[i] = mp; qseqs.dense_cap[i] = carry.dense_alloc_cap;
            qseqs.k_dst[i] = carry.k->p; qseqs.v_dst[i] = carry.v->p;
            qseqs.dense_k[i] = carry.dense_k->p; qseqs.dense_v[i] = carry.dense_v->p;
        }
    }
    Device<float> q(size_t(n) * heads * dim);
    if (d_pos) {
        Device<__nv_bfloat16> kb(quant_kv ? size_t(n) * row : 1), vb(quant_kv ? size_t(n) * row : 1);
        tqllm_cuda::fn_attention_prep_multi_dpos(pre.qg, pre.k, pre.v, checkpoint.dense_device(prefix + "attn_q_norm.weight"),
                                                 checkpoint.dense_device(prefix + "attn_k_norm.weight"), q.p, pseqs,
                                                 quant_kv ? kb.p : nullptr, quant_kv ? vb.p : nullptr,
                                                 heads, kvheads, dim, checkpoint.rotary, checkpoint.theta, float(checkpoint.epsilon),
                                                 nullptr, quant_kv);
        if (quant_kv)
            tqllm_cuda::qsa_quantize_kv_multi(kb.p, vb.p, qseqs, kvheads, dim, k_kind, v_kind, nullptr);
    } else {
        Device<float> kn(size_t(n) * row);
        Device<float2> table(size_t(n) * (checkpoint.rotary / 2));
        tqllm_cuda::fn_rope_table_multi(table.p, seqs, checkpoint.rotary, checkpoint.theta, nullptr);
        tqllm_cuda::fn_norm_rope_table(pre.qg, checkpoint.dense_device(prefix + "attn_q_norm.weight"), q.p, table.p, heads, dim, n, checkpoint.rotary,
                                       float(checkpoint.epsilon), true, nullptr);
        tqllm_cuda::fn_norm_rope_table(pre.k, checkpoint.dense_device(prefix + "attn_k_norm.weight"), kn.p, table.p, kvheads, dim, n, checkpoint.rotary,
                                       float(checkpoint.epsilon), false, nullptr);
        Device<__nv_bfloat16> kb(kn.count), vb(kn.count);
        tqllm_cuda::f32_to_bf16(kn.p, kb.p, kn.count, nullptr);
        tqllm_cuda::f32_to_bf16(pre.v, vb.p, vb.count, nullptr);
        std::vector<tqllm_cuda::ScatterItem> appends;
        for (int i = 0; i < seqs.count; ++i) {
            const size_t bytes = size_t(seqs.n[i]) * row * sizeof(__nv_bfloat16), at = size_t(segs[size_t(i)].carry->len) * row, from = size_t(seqs.off[i]) * row;
            appends.push_back({reinterpret_cast<const char *>(kb.p + from), reinterpret_cast<char *>(segs[size_t(i)].carry->k->p + at), bytes});
            appends.push_back({reinterpret_cast<const char *>(vb.p + from), reinterpret_cast<char *>(segs[size_t(i)].carry->v->p + at), bytes});
        }
        tqllm_cuda::scatter_copy(appends.data(), int(appends.size()), nullptr);
    }
    if (has_indexer) {
        ArenaMark scratch;
        Device<float> ik(size_t(n) * idim);
        checkpoint.project(prefix + "indexer.k_proj.weight", input_p, ik.p, c.hidden, idim, n);
        const float * knorm = checkpoint.dense_device(prefix + "indexer.k_norm.weight");
        std::vector<tqllm_cuda::QsaIndexer *> ixs; std::vector<int> offs, ns;
        for (size_t i = 0; i < segs.size(); ++i) {
            AttentionState & carry = *segs[i].carry;
            const int pos = carry.len;
            if (!carry.qsa) {
                { const size_t fr = tqllm::driver_free_bytes();
                  const size_t trim_below = tqllm::has_mma_m16n8() ? (size_t(1) << 30) : (size_t(256) << 20);
                  if (fr < trim_below) { ck(cudaDeviceSynchronize()); ck(tqllm::trim_device_pool()); } }
                PersistentAlloc keep; carry.qsa = std::make_unique<tqllm_cuda::QsaIndexer>(kv_cap(carry, checkpoint.rt.kv_capacity), ratio, top_k, iheads, idim,
                                   std::min(checkpoint.rotary, idim), checkpoint.theta, float(checkpoint.epsilon)); }
            if (carry.qsa->size() > pos) carry.qsa->truncate(pos);
            ixs.push_back(carry.qsa.get()); offs.push_back(segs[i].off); ns.push_back(segs[i].n);
        }
        if (d_pos) tqllm_cuda::QsaIndexer::append_multi_dpos(ixs, ik.p, offs, ns, knorm, d_pos, max_pos_vec, nullptr);
        else tqllm_cuda::QsaIndexer::append_multi(ixs, ik.p, offs, ns, knorm, nullptr);
    }
    Device<float> ws(tqllm_cuda::fn_dense_attention_multi_workspace(heads, dim, seqs, checkpoint.run.exact));
    tqllm_cuda::fn_dense_attention_multi(q.p, seqs, raw_out, heads, kvheads, dim, ws.p, nullptr, checkpoint.run.exact);
    for (const auto & sg : segs) sg.carry->len += sg.n;
    return true;
}
struct MixerResult { std::vector<float> mixed, inject; };
// Device GR Read for decode: mixed [n][h] and inject [n][streams] stay on the device.
// normalized_bf16: the BF16 image of `normalized`, made by hc_norm_bf16; the down / inject projections read it and
// the low-rank activation is written with its image too, so no projection converts its input
// rs (prefill sub-chunks > 64 tokens): `normalized` is only a key for the BF16 image; the mix recomputes the normalized rows from
// (rs_x, rs, rs_gamma), the inputs the norm read
// mixed_h (decode blocks): also the FP16 image of the mixed rows, when the last launch can write it; returns whether it did
// normalized_h: the rows' FP16 image from the norm, for a mixer that joins_exact (normalized_bf16 may then be null)
inline bool mix_device(const Checkpoint & checkpoint, const std::string & prefix, const float * normalized, int n,
                       float * mixed, float * inject, const __nv_bfloat16 * normalized_bf16 = nullptr,
                       const float * rs_x = nullptr, const float * rs = nullptr, const float * rs_gamma = nullptr, SideBranch * branch = nullptr,
                       __half * mixed_h = nullptr, const __half * normalized_h = nullptr) {
    const auto & c = checkpoint.config; const int h = c.hidden, streams = c.hc, width = h * streams;
    const SideBranchScope branch_scope;
    Device<float> low(size_t(n) * c.hc_low_rank), logits(size_t(n) * width);
    if (normalized_bf16 || normalized_h) {
        Device<__nv_bfloat16> lowb(low.count);
        // branch (a one-sequence decode step on device maps): the inject projection beside down / up, joined before the mix
        if (!inject) branch = nullptr;
        // decode blocks on BF16 mixer weights: down (+ its silu) and inject in one launch, up and the mix in another
        // (tests/glue_fuse.cu: the same bits as the projections, hc_low_silu_bf16 and hc_mix below)
        // (also with a side branch, on every arch: the fused launch computes inject beside down, so the branch has nothing left to run)
        if (!rs && inject && n <= 8 && checkpoint.bf16_gemv(prefix + "down.weight") && checkpoint.bf16_gemv(prefix + "inject.weight") &&
            checkpoint.bf16_gemv(prefix + "up.weight") &&
            tqllm_cuda::hc_down_inject_bf16x(checkpoint.bf16_device(prefix + "down.weight"), checkpoint.bf16_device(prefix + "inject.weight"),
                                             normalized_bf16, low.p, lowb.p, inject, c.hc_low_rank, streams, width, n, streams, nullptr)) {
            if (tqllm_cuda::hc_up_mix_bf16(checkpoint.bf16_device(prefix + "up.weight"), low.p, normalized, mixed, mixed_h, nullptr, h, streams,
                                           c.hc_low_rank, n, nullptr)) return mixed_h != nullptr;
            { const Checkpoint::SharedBf16 img(checkpoint, low.p, low.count, lowb.p);
              checkpoint.project(prefix + "up.weight", low.p, logits.p, c.hc_low_rank, width, n); }
            tqllm_cuda::hc_mix(normalized, logits.p, mixed, h, streams, n, nullptr);
            return false;
        }
        // quantised down and inject of two tensors: one launch on one FP16 image, up and the mix in another, with the bits
        // of the separate launches below (tests/mixer_rows.cu)
        if (!rs && inject && checkpoint.joins_exact(prefix, n)) {
            const int rows = c.hc_low_rank + streams;
            Device<float> stacked(size_t(n) * rows); Device<__half> lowh(low.count);
            { const Checkpoint::SharedInput shared(checkpoint, normalized, size_t(n) * width, const_cast<__half *>(normalized_h));
              checkpoint.project(prefix + "down_inject.weight", normalized, stacked.p, width, rows, n); }
            tqllm_cuda::hc_low_split_h(stacked.p, rows, c.hc_low_rank, streams, lowh.p, inject, n, nullptr);
            if (checkpoint.project_hc_up_mix(prefix + "up.weight", lowh.p, normalized, nullptr, nullptr, mixed, mixed_h, h, streams, c.hc_low_rank, n))
                return mixed_h != nullptr;
            const float * key = reinterpret_cast<const float *>(lowh.p);
            { const Checkpoint::SharedInput shared(checkpoint, key, low.count, lowh.p);
              checkpoint.project(prefix + "up.weight", key, logits.p, c.hc_low_rank, width, n); }
            tqllm_cuda::hc_mix(normalized, logits.p, mixed, h, streams, n, nullptr, mixed_h);
            return mixed_h != nullptr;
        }
        if (branch) { const Checkpoint::OnStream on(checkpoint, branch->fork()); checkpoint.project(prefix + "inject.weight", normalized, inject, width, streams, n); }
        { const Checkpoint::SharedBf16 img(checkpoint, normalized, size_t(n) * width, normalized_bf16);
          checkpoint.project(prefix + "down.weight", normalized, low.p, width, c.hc_low_rank, n);
          tqllm_cuda::hc_low_silu_bf16(low.p, lowb.p, int(low.count), streams, nullptr);
          if (inject && !branch) checkpoint.project(prefix + "inject.weight", normalized, inject, width, streams, n); }
        { const Checkpoint::SharedBf16 img(checkpoint, low.p, low.count, lowb.p);
          checkpoint.project(prefix + "up.weight", low.p, logits.p, c.hc_low_rank, width, n); }
        if (branch) branch->join();
        if (rs) tqllm_cuda::hc_mix_rs(rs_x, rs, rs_gamma, logits.p, mixed, h, streams, n, nullptr);
        else tqllm_cuda::hc_mix(normalized, logits.p, mixed, h, streams, n, nullptr);
        return false;
    }
    checkpoint.project(prefix + "down.weight", normalized, low.p, width, c.hc_low_rank, n);
    tqllm_cuda::hc_low_silu(low.p, int(low.count), streams, nullptr);
    checkpoint.project(prefix + "up.weight", low.p, logits.p, c.hc_low_rank, width, n);
    tqllm_cuda::hc_mix(normalized, logits.p, mixed, h, streams, n, nullptr);
    if (inject) checkpoint.project(prefix + "inject.weight", normalized, inject, width, streams, n);
    return false;
}
// quantised mixer weights on row scales: the down / inject projections read the FP16 image as their converted input (no
// fp32 normalized rows, no conversion of the wide rows); the mix recomputes the normalized values like hc_mix_rs
// img_bf16: the BF16 image for BF16 inject weights; null: the inject weights read img too (quantised, or BF16 through their FP16
// copy: no second image of the wide rows)
inline void mix_device_h(const Checkpoint & checkpoint, const std::string & prefix, __half * img, const __nv_bfloat16 * img_bf16, int n,
                         float * mixed, float * inject, const float * rs_x, const float * rs, const float * rs_gamma, __half * mixed_h = nullptr,
                         __nv_bfloat16 * mixed_b = nullptr, const __nv_bfloat16 * rs_xb = nullptr) {
    const auto & c = checkpoint.config; const int h = c.hidden, streams = c.hc, width = h * streams;
    // rs_xb: the rows in BF16 storage (layer-major prefill) instead of rs_x
    auto mix = [&](const __half * lg) {
        if (rs_xb) tqllm_cuda::hc_mix_rs_h(rs_xb, rs, rs_gamma, lg, mixed, h, streams, n, nullptr, mixed_h, mixed_b);
        else tqllm_cuda::hc_mix_rs_h(rs_x, rs, rs_gamma, lg, mixed, h, streams, n, nullptr, mixed_h, mixed_b);
    };
    const float * key = reinterpret_cast<const float *>(img);  // never read: project takes the shared FP16 rows
    // prefill blocks: down and inject in one GEMM over the image, then the up projection reads the split's FP16 rows
    if (inject && n > 64 && (checkpoint.rt.block_seqs <= 1 || checkpoint.batch_fp8_active(n))) {
        const int lr = c.hc_low_rank, ld = Checkpoint::stacked_ld(lr, streams);
        Device<float> stacked(size_t(n) * ld);
        if (checkpoint.project_stacked_h(prefix + "down.weight", prefix + "inject.weight", img, stacked.p, width, lr, streams, n, img == nullptr)) {
            Device<__half> lowh(size_t(n) * lr);
            tqllm_cuda::hc_low_split_h(stacked.p, ld, lr, streams, lowh.p, inject, n, nullptr);
            if (!mixed && rs_xb && checkpoint.resident && (h % 64) == 0 && (lr % 16) == 0 && lr <= 256 &&
                (mixed_h || mixed_b) && checkpoint.half_copy_ok(prefix + "up.weight")) {
                std::unique_ptr<Device<__half>> wh;
                const __half * up_w = checkpoint.half_weight(prefix + "up.weight", width, lr, n, wh);
                tqllm_cuda::hc_up_mix_rs_h(up_w, lowh.p, rs_xb, rs, rs_gamma, h, streams, lr, n, mixed_h, mixed_b, nullptr);
                return;
            }
            Device<__half> logits(size_t(n) * width);  // the gate logits in FP16 (sigmoid input)
            checkpoint.project_hh(prefix + "up.weight", lowh.p, logits.p, lr, width, n);
            mix(logits.p);
            return;
        }
    }
    Device<__half> logits(size_t(n) * width);  // the gate logits in FP16 (sigmoid input)
    Device<float> low(size_t(n) * c.hc_low_rank);
    { const Checkpoint::SharedInput shared(checkpoint, key, size_t(n) * width, img);
      require(shared.set, "HC mixer (fp16 image): projections are not resident GPU projections");
      const Checkpoint::SharedBf16 bimg(checkpoint, img_bf16 ? key : nullptr, size_t(n) * width, img_bf16);
      checkpoint.project(prefix + "down.weight", key, low.p, width, c.hc_low_rank, n);
      if (inject && !img_bf16 && checkpoint.is_bf16(prefix + "inject.weight"))
          checkpoint.project_h_bf16w(prefix + "inject.weight", img, inject, width, streams, n);
      else if (inject) checkpoint.project(prefix + "inject.weight", key, inject, width, streams, n); }
    tqllm_cuda::hc_low_silu(low.p, int(low.count), streams, nullptr);
    checkpoint.project(prefix + "up.weight", low.p, nullptr, c.hc_low_rank, width, n, logits.p);
    mix(logits.p);
}
// blocks of up to 64 rows with merged quantized down_inject.weight + quantized up.weight (e.g. Q8_0 / Q6_K):
// one merged down_inject launch over the FP16 norm image, hc_low_split_h to FP16 low + F32 inject, up over FP16 low,
// then hc_mix_rs writing both F32 mixed and FP16 mixed_h directly (zero extra F32->FP16 conversions).
inline void mix_device_qdi(const Checkpoint & checkpoint, const std::string & prefix, __half * img, int n,
                           float * mixed, float * inject, const float * rs_x, const float * rs, const float * rs_gamma,
                           __half * mixed_h) {
    const auto & c = checkpoint.config; const int h = c.hidden, streams = c.hc, width = h * streams, lr = c.hc_low_rank;
    const float * key = reinterpret_cast<const float *>(img);
    Device<__half> lowh(size_t(n) * lr);
    if (!checkpoint.project_i8h_split(prefix + "down_inject.weight", img, lowh.p, inject, width, lr, streams, n)) {
        Device<float> stacked(size_t(n) * (lr + streams));
        { const Checkpoint::SharedInput shared(checkpoint, key, size_t(n) * width, img);
          checkpoint.project(prefix + "down_inject.weight", key, stacked.p, width, lr + streams, n); }
        tqllm_cuda::hc_low_split_h(stacked.p, lr + streams, lr, streams, lowh.p, inject, n, nullptr);
    }
    if (!checkpoint.project_hc_up_mix(prefix + "up.weight", lowh.p, rs_x, rs, rs_gamma, mixed, mixed_h, h, streams, lr, n)) {
        Device<float> logits(size_t(n) * width);
        const float * low_key = reinterpret_cast<const float *>(lowh.p);
        { const Checkpoint::SharedInput shared(checkpoint, low_key, size_t(n) * lr, lowh.p);
          checkpoint.project(prefix + "up.weight", low_key, logits.p, lr, width, n); }
        tqllm_cuda::hc_mix_rs(rs_x, rs, rs_gamma, logits.p, mixed, h, streams, n, nullptr, mixed_h);
    }
}
inline MixerResult replay_mix(const Fixtures & fixtures, const Checkpoint & checkpoint, const std::string & suffix,
                              size_t occurrence, const Device<float> & normalized, bool head = false, bool screen = true) {
    const auto & c = checkpoint.config;
    const int h = c.hidden, streams = c.hc, width = h * streams, n = int(normalized.count / width);
    const std::string prefix = head ? "output_hc_" : "blk." + suffix.substr(1) + (occurrence ? ".hc_ffn_" : ".hc_attn_");
    Device<float> low(size_t(n) * c.hc_low_rank), logits(normalized.count), mixed(size_t(n) * h);
    checkpoint.project(prefix + "down.weight", normalized.p, low.p, width, c.hc_low_rank, n);
    tqllm_cuda::hc_low_silu(low.p, int(low.count), streams, nullptr);
    checkpoint.project(prefix + "up.weight", low.p, logits.p, c.hc_low_rank, width, n);
    auto gates = logits.get();
    for (auto & value : gates) value = 1.f / (1.f + std::exp(-value));
    const std::string tag = head ? "head" : suffix + "/" + std::to_string(occurrence);
    // A 2 percent stage screen covers the reference's Q8 activation rounding, not full-model KLD.
    if (screen) compare("hc_projected_gate" + tag, gates, fixtures.values("hc_gate" + suffix, occurrence), .02);
    tqllm_cuda::hc_mix(normalized.p, logits.p, mixed.p, h, streams, n, nullptr);
    MixerResult result{mixed.get(), {}};
    if (head && fixtures.has("result_norm")) {
        if (screen) compare("hc_head_collapse", result.mixed, fixtures.values("result_norm"), .02);
    } else if (!head) {
        if (screen) compare("hc_projected_mix" + tag, result.mixed, fixtures.values("hc_mixed" + suffix, occurrence), .02);
        Device<float> inject(size_t(n) * streams);
        checkpoint.project(prefix + "inject.weight", normalized.p, inject.p, width, streams, n);
        result.inject = inject.get();
        if (screen) compare("hc_projected_inject" + tag, result.inject, fixtures.values("hc_inject" + suffix, occurrence), .02);
    }
    return result;
}
