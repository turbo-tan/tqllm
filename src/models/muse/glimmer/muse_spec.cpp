// Muse Glimmer generation, speculative decoding, and multi-slot batched verify (MuseEngine::forward_batched,
// spec_begin, spec_advance, spec_step, spec_finish, verify, and sampling helpers).
#include "muse_continuation.hpp"
#include "muse_engine.hpp"
#include "debug.hpp"
#include "prompt_change.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace tqllm {
namespace muse_detail {
namespace {
struct FlagGuard {  // set while it lives
    bool & flag;
    explicit FlagGuard(bool & f, bool on = true) : flag(f) { flag = on; }
    ~FlagGuard() { flag = false; }
};

mk::PrepOut prep_mode_for(const Mat & m) {
    const Basis b = m.fmt->basis();
    if (b == Basis::Plain) {
        return mk::PrepOut::F16Plain;
    }
    if (b == Basis::Tq3Rot32 && (m.cols % 32) == 0) {
        return mk::PrepOut::F16Tq3Rot32;
    }
    if (b == Basis::Tq4Rot128 && (m.cols % 128) == 0) {
        return mk::PrepOut::F16Tq4Rot128;
    }
    return mk::PrepOut::Bf16;
}

}  // namespace

void MuseEngine::forward_batched(const uint32_t * ids, int total_n, const std::vector<BatchSeg> & segs) {
    verify_amax_mapped_ready_ = false;
    const int S = int(segs.size());
    const int max_verify = slots_ * kMaxVerifyN;
    if (S < 1 || S > slots_ || total_n < 1 || total_n > max_verify || tp_mode_ || devs_.size() != 1u) {
        throw std::runtime_error("muse: invalid multi-slot batched verify arguments");
    }
    for (int i = 0; i < total_n; ++i) {
        if (ids[i] >= hp.vocab_size) {
            throw std::runtime_error("muse: token id outside the vocabulary");
        }
    }
    for (const auto & seg : segs) {
        if (seg.slot < 0 || seg.slot >= slots_ || seg.n < 1 || seg.n > kMaxVerifyN ||
            uint64_t(seg.pos) + uint64_t(seg.n) > context_) {
            throw std::runtime_error("muse: batched segment outside slot or context bounds");
        }
        ensure_slot_kv(seg.slot, seg.pos + uint32_t(seg.n));
    }

    if (host_stage_busy_) {
        synchronize();
    }

    ScopedRank sr0(*this, 0);
    DevCtx & D = cur();
    for (int si = 0; si < S; ++si) {
        h_pos_[si] = int(segs[size_t(si)].pos);
    }
    std::memcpy(h_tokens_, ids, size_t(total_n) * sizeof(uint32_t));
    ck(cudaMemcpyAsync(D.dpos.p, h_pos_, size_t(S) * sizeof(int), cudaMemcpyHostToDevice, D.stream));
    ck(cudaMemcpyAsync(tokens_.p, h_tokens_, size_t(total_n) * sizeof(uint32_t), cudaMemcpyHostToDevice, D.stream));
    host_stage_busy_ = true;

    const int H = int(hp.n_embd);
    const int HD = int(hp.n_embd_head_k);
    const int NH = int(hp.n_head);
    const int NKV = int(hp.n_head_kv);
    const int FF = int(hp.n_ff);
    const int QD = NH * HD;
    const int KD = NKV * HD;
    const size_t qkvg_stride = size_t(2 * QD + 2 * KD);
    const int rot_dim = int(hp.n_rot);
    const float scale = hp.attn_scale();
    const float norm_offset = hp.centered_norms_folded ? 0.0f : 1.0f;
    const int bucket = std::max<int>(640, int(context_));

    bf16 * x = D.x.as<bf16>();
    bf16 * nr = D.norm.as<bf16>();
    bf16 * qkvg = D.qkvg.as<bf16>();
    bf16 * q = D.q.as<bf16>();
    bf16 * at = D.attn.as<bf16>();
    bf16 * pr = D.proj.as<bf16>();
    bf16 * gu = D.gate_up.as<bf16>();
    bf16 * mlp = D.mlp.as<bf16>();
    const int * dp_base = D.dpos.as<int>();

    embed_gather(tokens_.as<uint32_t>(), total_n, x);
    if (hp.n_layer == 0) {
        mk::rms_scaleless(x, x, total_n, H, hp.f_norm_rms_eps, D.stream);
        const mk::PrepOut h_mode = head_prep_mode();
        void * h_out = (h_mode == mk::PrepOut::Bf16) ? static_cast<void *>(nr) : D.xh.p;
        mk::rms_centered_prep(x, out_norm_.as<float>(), h_out,
                              total_n, H, hp.f_norm_rms_eps, 0.0f, h_mode, D.stream,
                              D.part.as<float>(), D.part.bytes / sizeof(float));
        linear_head_verify_prepared(nr, h_mode, total_n);
        mk::logit_scale_softcap_argmax_rows(vlog_.as<float>(), total_n, hp.vocab_size, hp.f_logit_scale,
                                            hp.f_final_logit_softcapping, amax_v_.as<float>(),
                                            amax_i_.as<uint32_t>(), verify_amax_.as<uint32_t>(), D.stream);
        return;
    }

    mk::PrepOut attn_mode = layer_attn_prep_mode(0);
    void * pre_out = (attn_mode == mk::PrepOut::Bf16) ? static_cast<void *>(nr) : D.xh.p;
    mk::rms_scaleless_and_prenorm(x, layer_[0].attn_norm.as<float>(), pre_out,
                                  total_n, H, hp.f_norm_rms_eps, norm_offset, attn_mode, D.stream,
                                  D.part.as<float>(), D.part.bytes / sizeof(float));

    const mk::PrepOut final_head_mode = head_prep_mode();

    for (uint32_t l = 0; l < hp.n_layer; ++l) {
        const auto & L = layer_[l];
        const bool is_swa = hp.is_swa(l);
        const int ring = is_swa ? swa_ring_ : 0;
        const int window = is_swa ? int(hp.n_swa) : 0;
        const float theta = is_swa ? hp.layer_rope_base(l) : 0.0f;
        const bool quant_kv = !is_swa && (k_bits_ != 16 || v_bits_ != 16);

        const bf16 * gate_base = nullptr;
        size_t gate_stride = size_t(QD);

        if (L.has_qkvg) {
            linear_prepared(L.qkvg, nr, qkvg, total_n, attn_mode, /*exact_verify=*/true);
            gate_base = qkvg + QD + 2 * KD;
            gate_stride = qkvg_stride;
            for (int si = 0; si < S; ++si) {
                const auto & seg = segs[size_t(si)];
                SlotState & st = slot_[size_t(seg.slot)];
                const bf16 * qkvg_s = qkvg + size_t(seg.off) * qkvg_stride;
                bf16 * q_s = q + size_t(seg.off) * size_t(QD);
                if (quant_kv) {
                    mk::prep_qkv_quant(qkvg_s, qkvg_stride,
                                       qkvg_s + QD, qkvg_stride,
                                       qkvg_s + QD + KD, qkvg_stride,
                                       L.q_norm.as<float>(), L.k_norm.as<float>(),
                                       q_s, st.kc[l].p, st.vc[l].p,
                                       st.kc_s[l].as<__half>(), st.vc_s[l].as<__half>(),
                                       k_bits_, v_bits_, seg.n, NH, NKV, HD,
                                       hp.f_norm_rms_eps, dp_base + si, D.stream);
                } else {
                    mk::prep_qkv(qkvg_s, qkvg_stride,
                                 qkvg_s + QD, qkvg_stride,
                                 qkvg_s + QD + KD, qkvg_stride,
                                 L.q_norm.as<float>(), L.k_norm.as<float>(),
                                 q_s, st.kc[l].as<bf16>(), st.vc[l].as<bf16>(),
                                 seg.n, NH, NKV, HD, rot_dim, hp.f_norm_rms_eps,
                                 dp_base + si, is_swa, theta, hp.interleaved_rope, ring, D.stream);
                }
            }
        } else {
            bf16 * q_raw = qkvg;
            bf16 * k_raw = qkvg + size_t(total_n) * size_t(QD);
            bf16 * v_raw = k_raw + size_t(total_n) * size_t(KD);
            bf16 * ag_raw = v_raw + size_t(total_n) * size_t(KD);
            if (attn_mode != mk::PrepOut::Bf16) {
                linear_prepared(L.q, nr, q_raw, total_n, attn_mode, true);
                linear_prepared(L.k, nr, k_raw, total_n, attn_mode, true);
                linear_prepared(L.v, nr, v_raw, total_n, attn_mode, true);
                linear_prepared(L.attn_gate, nr, ag_raw, total_n, attn_mode, true);
            } else {
                const bf16 * xh_src = nullptr;
                Basis xh_basis = Basis::Plain;
                linear(L.q, nr, q_raw, total_n, xh_src, xh_basis, true);
                linear(L.k, nr, k_raw, total_n, xh_src, xh_basis, true);
                linear(L.v, nr, v_raw, total_n, xh_src, xh_basis, true);
                linear(L.attn_gate, nr, ag_raw, total_n, xh_src, xh_basis, true);
            }
            gate_base = ag_raw;
            gate_stride = size_t(QD);
            for (int si = 0; si < S; ++si) {
                const auto & seg = segs[size_t(si)];
                SlotState & st = slot_[size_t(seg.slot)];
                bf16 * q_s = q + size_t(seg.off) * size_t(QD);
                if (quant_kv) {
                    mk::prep_qkv_quant(q_raw + size_t(seg.off) * size_t(QD), size_t(QD),
                                       k_raw + size_t(seg.off) * size_t(KD), size_t(KD),
                                       v_raw + size_t(seg.off) * size_t(KD), size_t(KD),
                                       L.q_norm.as<float>(), L.k_norm.as<float>(),
                                       q_s, st.kc[l].p, st.vc[l].p,
                                       st.kc_s[l].as<__half>(), st.vc_s[l].as<__half>(),
                                       k_bits_, v_bits_, seg.n, NH, NKV, HD,
                                       hp.f_norm_rms_eps, dp_base + si, D.stream);
                } else {
                    mk::prep_qkv(q_raw + size_t(seg.off) * size_t(QD), size_t(QD),
                                 k_raw + size_t(seg.off) * size_t(KD), size_t(KD),
                                 v_raw + size_t(seg.off) * size_t(KD), size_t(KD),
                                 L.q_norm.as<float>(), L.k_norm.as<float>(),
                                 q_s, st.kc[l].as<bf16>(), st.vc[l].as<bf16>(),
                                 seg.n, NH, NKV, HD, rot_dim, hp.f_norm_rms_eps,
                                 dp_base + si, is_swa, theta, hp.interleaved_rope, ring, D.stream);
                }
            }
        }

        if (HD == 128) {
            const mk::PrepOut o_mode = prep_mode_for(L.o);
            for (int si = 0; si < S; ++si) {
                const auto & seg = segs[size_t(si)];
                SlotState & st = slot_[size_t(seg.slot)];
                const bf16 * q_s = q + size_t(seg.off) * size_t(QD);
                const bf16 * gate_s = gate_base + size_t(seg.off) * gate_stride;
                void * o_in_s = (o_mode == mk::PrepOut::Bf16)
                    ? static_cast<void *>(at + size_t(seg.off) * size_t(QD))
                    : static_cast<void *>(D.xh.as<__half>() + size_t(seg.off) * size_t(QD));
                if (quant_kv) {
                    mk::attention_hd128_gated_quant(q_s, st.kc[l].p, st.vc[l].p,
                                                    st.kc_s[l].as<__half>(), st.vc_s[l].as<__half>(),
                                                    k_bits_, v_bits_, gate_s, gate_stride,
                                                    o_in_s, D.part.as<float>(),
                                                    dp_base + si, seg.n, bucket, NH, NKV, scale, o_mode, D.stream);
                } else {
                    mk::attention_hd128_gated(q_s, st.kc[l].as<bf16>(), st.vc[l].as<bf16>(),
                                              gate_s, gate_stride, o_in_s, D.part.as<float>(),
                                              dp_base + si, seg.n, bucket, NH, NKV, scale,
                                              window, ring, o_mode, D.stream);
                }
            }
            linear_prepared(L.o, at, pr, total_n, o_mode, true);
        } else {
            for (int si = 0; si < S; ++si) {
                const auto & seg = segs[size_t(si)];
                SlotState & st = slot_[size_t(seg.slot)];
                tqllm_cuda::attention_gen256(q + size_t(seg.off) * size_t(QD),
                                             st.kc[l].as<bf16>(), st.vc[l].as<bf16>(),
                                             at + size_t(seg.off) * size_t(QD),
                                             D.part.as<float>(), dp_base + si, seg.n, bucket,
                                             NH, NKV, scale, true, D.stream);
            }
            mk::attn_sigmoid_gate(at, gate_base, at, size_t(total_n) * size_t(QD), D.stream);
            linear_prepared(L.o, at, pr, total_n, mk::PrepOut::Bf16, true);
        }

        const mk::PrepOut ffn_mode = layer_ffn_prep_mode(l);
        void * ffn_in = (ffn_mode == mk::PrepOut::Bf16) ? static_cast<void *>(nr) : D.xh.p;
        mk::post_resid_prenorm_prep(pr, L.attn_post_norm.as<float>(), hp.f_post_norm_eps, norm_offset,
                                    x, L.ffn_norm.as<float>(), hp.f_norm_rms_eps, norm_offset,
                                    ffn_in, total_n, H, ffn_mode, D.stream,
                                    D.part.as<float>(), D.part.bytes / sizeof(float));

        const mk::PrepOut down_mode = prep_mode_for(L.ffn_down);
        void * down_in = (down_mode == mk::PrepOut::Bf16) ? static_cast<void *>(mlp) : D.xh.p;

        if (L.has_gate_up) {
            linear_prepared(L.gate_up, nr, gu, total_n, ffn_mode, true);
            mk::swiglu_prep(gu, gu + FF, size_t(2 * FF), down_in, total_n, FF, down_mode, D.stream);
        } else {
            bf16 * g_raw = gu;
            bf16 * u_raw = gu + size_t(total_n) * size_t(FF);
            if (ffn_mode != mk::PrepOut::Bf16) {
                linear_prepared(L.ffn_gate, nr, g_raw, total_n, ffn_mode, true);
                linear_prepared(L.ffn_up, nr, u_raw, total_n, ffn_mode, true);
            } else {
                const bf16 * xh_src = nullptr;
                Basis xh_basis = Basis::Plain;
                linear(L.ffn_gate, nr, g_raw, total_n, xh_src, xh_basis, true);
                linear(L.ffn_up, nr, u_raw, total_n, xh_src, xh_basis, true);
            }
            mk::swiglu_prep(g_raw, u_raw, size_t(FF), down_in, total_n, FF, down_mode, D.stream);
        }

        linear_prepared(L.ffn_down, mlp, pr, total_n, down_mode, true);

        if (l + 1u < hp.n_layer) {
            attn_mode = layer_attn_prep_mode(l + 1u);
            void * next_in = (attn_mode == mk::PrepOut::Bf16) ? static_cast<void *>(nr) : D.xh.p;
            mk::post_resid_prenorm_prep(pr, L.ffn_post_norm.as<float>(), hp.f_post_norm_eps, norm_offset,
                                        x, layer_[l + 1u].attn_norm.as<float>(), hp.f_norm_rms_eps, norm_offset,
                                        next_in, total_n, H, attn_mode, D.stream,
                                        D.part.as<float>(), D.part.bytes / sizeof(float));
        } else {
            void * head_in = (final_head_mode == mk::PrepOut::Bf16) ? static_cast<void *>(nr) : D.xh.p;
            mk::post_resid_prenorm_prep(pr, L.ffn_post_norm.as<float>(), hp.f_post_norm_eps, norm_offset,
                                        x, out_norm_.as<float>(), hp.f_norm_rms_eps, 0.0f,
                                        head_in, total_n, H, final_head_mode, D.stream,
                                        D.part.as<float>(), D.part.bytes / sizeof(float));
        }

        if (drafter_ && feat_slot_[l] >= 0) {
            const size_t F = size_t(drafter_->features());
            ck(cudaMemcpy2DAsync(feat_.as<bf16>() + size_t(feat_slot_[l]) * size_t(H),
                                 F * sizeof(bf16),
                                 x, size_t(H) * sizeof(bf16),
                                 size_t(H) * sizeof(bf16), size_t(total_n),
                                 cudaMemcpyDeviceToDevice, D.stream));
        }
    }

    linear_head_verify_prepared(nr, final_head_mode, total_n);
    mk::logit_scale_softcap_argmax_rows(vlog_.as<float>(), total_n, hp.vocab_size, hp.f_logit_scale,
                                        hp.f_final_logit_softcapping, amax_v_.as<float>(),
                                        amax_i_.as<uint32_t>(), verify_amax_.as<uint32_t>(), D.stream);
    if (drafter_) {
        feat_rows_ = total_n;
    }
}

void MuseEngine::run(const uint32_t * ids, int n, uint32_t pos, bool head) {
    const FlagGuard reading(qsa_prompt_);
    for (int i = 0; i < n; i += rows_) {
        const int m = std::min(rows_, n - i);
        forward(ids + i, m, pos + uint32_t(i), head && (i + m == n), false);
    }
}

uint32_t MuseEngine::read_greedy_amax() {
    {
        ScopedRank srl(*this, head_rank());
        ck(cudaMemcpyAsync(h_amax_, amax_.p, sizeof(uint32_t), cudaMemcpyDeviceToHost, cur().stream));
    }
    synchronize();
    return *h_amax_;
}

uint32_t MuseEngine::pick_host_logits(SlotState & st, const float * h_in, const std::vector<uint32_t> & recent,
                                      uint32_t sample_pos) {
    const size_t V = size_t(hp.vocab_size);
    if (st.sp.temperature <= 0.0f && !st.sp.penalized()) {
        return uint32_t(std::max_element(h_in, h_in + V) - h_in);
    }
    std::vector<float> h(h_in, h_in + V);
    if (st.sp.temperature <= 0.0f) {
        for (const auto & [id, cnt] : penalty_counts(st.sp, recent)) {
            if (id < h.size()) {
                h[id] = penalized_logit(h[id], cnt, st.sp);
            }
        }
        return uint32_t(std::max_element(h.begin(), h.end()) - h.begin());
    }
    std::vector<uint32_t> idx(h.size());
    for (size_t i = 0; i < idx.size(); ++i) {
        idx[i] = uint32_t(i);
    }
    const size_t k = std::min<size_t>(16u, idx.size());
    std::partial_sort(idx.begin(), idx.begin() + ptrdiff_t(k), idx.end(),
                      [&](uint32_t a, uint32_t b) { return h[a] > h[b] || (h[a] == h[b] && a < b); });
    float l16[16]{};
    uint32_t i16[16]{};
    for (size_t i = 0; i < k; ++i) {
        i16[i] = idx[i];
        l16[i] = h[idx[i]];
    }
    return draw_keyed(top_dist(l16, i16, st.sp, recent), gumbel_key(st.sp.seed, sample_pos));
}

uint32_t MuseEngine::pick_top16(const SlotState & st, int row, const std::vector<uint32_t> & recent,
                                uint32_t sample_pos) const {
    const size_t off = size_t(row) * 16u;
    return draw_keyed(top_dist(h_top16_v_ + off, h_top16_i_ + off, st.sp, recent),
                      gumbel_key(st.sp.seed, sample_pos));
}

void MuseEngine::read_verify_top16(int n) {
    {
        ScopedRank srl(*this, head_rank());
        tqllm_cuda::topk16_big(vlog_.as<float>(), int(hp.vocab_size), n,
                               top16_v_.as<float>(), top16_i_.as<uint32_t>(), top16_scr_.p, cur().stream);
        ck(cudaMemcpyAsync(h_top16_v_, top16_v_.p, size_t(n) * 16u * sizeof(float),
                           cudaMemcpyDeviceToHost, cur().stream));
        ck(cudaMemcpyAsync(h_top16_i_, top16_i_.p, size_t(n) * 16u * sizeof(uint32_t),
                           cudaMemcpyDeviceToHost, cur().stream));
    }
    synchronize();
}

uint32_t MuseEngine::pick(const std::vector<uint32_t> & recent, uint32_t sample_pos) {
    SlotState & st = sl();
    if (st.sp.temperature <= 0.0f && !st.sp.penalized()) {
        return read_greedy_amax();
    }
    if (st.sp.temperature > 0.0f && hp.vocab_size >= 16u) {
        {
            ScopedRank srl(*this, head_rank());
            tqllm_cuda::topk16_big(logits_.as<float>(), int(hp.vocab_size), 1,
                                   top16_v_.as<float>(), top16_i_.as<uint32_t>(), top16_scr_.p, cur().stream);
            ck(cudaMemcpyAsync(h_top16_v_, top16_v_.p, 16u * sizeof(float),
                               cudaMemcpyDeviceToHost, cur().stream));
            ck(cudaMemcpyAsync(h_top16_i_, top16_i_.p, 16u * sizeof(uint32_t),
                               cudaMemcpyDeviceToHost, cur().stream));
        }
        synchronize();
        return pick_top16(st, 0, recent, sample_pos);
    }
    std::vector<float> h(hp.vocab_size);
    {
        ScopedRank srl(*this, head_rank());
        ck(cudaMemcpyAsync(h.data(), logits_.p, h.size() * sizeof(float), cudaMemcpyDeviceToHost, cur().stream));
    }
    synchronize();
    return pick_host_logits(st, h.data(), recent, sample_pos);
}

void MuseEngine::select_slot(int s) {
    if (s < 0 || s >= slots_) {
        throw std::invalid_argument("muse: slot index out of range");
    }
    cur_slot_ = s;
    if (drafter_) {
        drafter_->select_sequence(s);
    }
}

void MuseEngine::spec_abort(int s) {
    if (s < 0 || s >= slots_) return;
    SlotState & st = slot_[size_t(s)];
    st.gen = Gen{};
    st.cached.clear();
    begin_turn(st, 0u);
    st.held_seq.clear();
    st.held_plen = 0;
    st.cont_committed = 0;
    st.mm_pending.clear();
    st.cut = false;
    shrink_slot_kv(s, 0u);
}

void MuseEngine::spec_stop() {
    sl().gen.done = true;
}

uint32_t MuseEngine::step(uint32_t id, uint32_t pos, bool sample, float *) {
    SlotState & st = sl();
    begin_turn(st, 0u);
    forward(&id, 1, pos, sample, false);
    if (st.cached.size() > pos) {
        st.cached.resize(pos);
    }
    if (st.cached.size() == pos) {
        st.cached.push_back(id);
    }
    if (!sample) {
        return 0;
    }
    return read_greedy_amax();
}

bool MuseEngine::prefill_state(const std::vector<uint32_t> & tokens, uint32_t pos) {
    if (tokens.empty()) {
        return true;
    }
    if (uint64_t(pos) + tokens.size() > context_) {
        throw std::runtime_error("muse: prefill_state sequence exceeds context");
    }
    SlotState & st = sl();
    begin_turn(st, 0u);
    if (st.cached.size() > pos) {
        st.cached.resize(pos);
    }
    run(tokens.data(), int(tokens.size()), pos, false);
    if (st.cached.size() == pos) {
        st.cached.insert(st.cached.end(), tokens.begin(), tokens.end());
    }
    return true;
}

void MuseEngine::set_sampling(float t, float top_p, int top_k, uint64_t seed, float presence) {
    SlotState & st = sl();
    st.sp.temperature = t;
    st.sp.top_p = top_p;
    st.sp.top_k = top_k;
    st.sp.presence = presence;
    st.sp.seed = seed ? seed : ((uint64_t(std::random_device{}()) << 32) | uint64_t(std::random_device{}()) | 1ull);
    st.rng.seed(st.sp.seed);
}

void MuseEngine::set_penalties(float repeat, float frequency) {
    SlotState & st = sl();
    st.sp.repeat = repeat;
    st.sp.frequency = frequency;
}

uint32_t MuseEngine::prefix_reuse(int s, const std::vector<uint32_t> & p) const {
    if (s < 0 || s >= slots_) return 0;
    const SlotState & st = sl(s);
    if (!st.held_seq.empty() && st.mm_pending.empty()) {
        const uint32_t k = muse_continuation_prefix_reuse(
            st.held_seq, st.cont_committed, swa_ring_, int(hp.n_swa), kMaxVerifyN, p);
        if (k > 0u) return k;
    }
    if (const uint32_t k = turn_reuse(st, p).keep; k > 0u) return k;
    if (swa_ring_ > 0 || !st.mm_pending.empty() || drafter_) {
        return 0;
    }
    size_t i = 0;
    while (i < st.cached.size() && i + 1 < p.size() && st.cached[i] == p[i]) {
        ++i;
    }
    return uint32_t(i);
}

void MuseEngine::spec_begin(const std::vector<uint32_t> & prompt, uint32_t count, int req_drafts) {
    if (prompt.empty()) {
        throw std::runtime_error("muse: empty prompt");
    }
    if (prompt.size() + 1 >= context_) {
        throw std::runtime_error("muse: prompt fills the context");
    }
    SlotState & st = sl();
    st.cut = false;
    const auto t0 = std::chrono::steady_clock::now();
    const FlagGuard fast(fast_greedy_head_, greedy_head(st));
    const bool had_images = !st.mm_pending.empty();
    const uint32_t keep = prefix_reuse(cur_slot_, prompt);
    reused_ = keep;
    const bool same_turn = muse_same_turn(continuation_, st.turn_end, keep);
    if (same_turn) keep_turn_end(cur_slot_, uint32_t(st.cached.size()), uint32_t(prompt.size()));
    if (prompt_cache_) {
        note_prompt_change(st.cached, prompt, keep, debug_on("reuse"));
        const MuseTurnReuse plan = turn_reuse(st, prompt);
        if (keep > 0u && plan.keep == keep) return_to_turn_end(cur_slot_, plan);
    }
    st.cached.resize(keep);
    shrink_slot_kv(cur_slot_, uint32_t(prompt.size()));
    if (keep == 0u) unpark_drafter(uint32_t(prompt.size()) + kMaxVerifyN);
    ensure_slot_kv(cur_slot_, step_end(prompt.size()));  // before the drafter reads along: this may take its memory
    const int n_pref = int(prompt.size() - keep);
    if (drafter_) {
        struct FeatGuard {
            bool & f;
            ~FeatGuard() { f = true; }
        } fg{capture_feat_};
        const int ring = drafter_->ring();
        const int inj_start = (ring > 0 && n_pref > ring) ? (n_pref - ring) : 0;
        drafter_->select_sequence(cur_slot_);
        const FlagGuard reading(qsa_prompt_);
        for (int i = 0; i < n_pref; i += rows_) {
            const int m = std::min(rows_, n_pref - i);
            const bool need_inj = (i + m > inj_start);
            capture_feat_ = need_inj;
            forward(prompt.data() + keep + i, m, keep + uint32_t(i), i + m == n_pref, false);
            if (need_inj) {
                const int skip = std::max(0, inj_start - i);
                const size_t F = size_t(drafter_->features());
                ScopedRank srl(*this, drafter_rank());
                drafter_->inject(feat_.as<bf16>() + size_t(skip) * F, m - skip, keep + uint32_t(i + skip));
            }
        }
    } else {
        run(prompt.data() + keep, n_pref, keep, true);
    }
    if (had_images) {
        st.cached.clear();
        st.held_seq.clear();
        st.held_plen = 0;
        st.cont_committed = 0;
        st.mm_pending.clear();
        begin_turn(st, 0u);
    } else {
        if (!same_turn) begin_turn(st, uint32_t(prompt.size()));
        st.cached.insert(st.cached.end(), prompt.begin() + keep, prompt.end());
        if (continuation_ == 1) {
            st.held_seq = prompt;
            st.held_plen = prompt.size();
            st.cont_committed = uint32_t(prompt.size());
        } else {
            st.held_seq.clear();
            st.held_plen = 0;
            st.cont_committed = 0;
        }
    }
    st.gen = Gen{};
    st.gen.count = count;
    st.gen.pos = uint32_t(prompt.size());
    st.gen.done = (count == 0);
    st.gen.req_drafts = (req_drafts > 0) ? req_drafts : 0;
    if (drafter_) {
        const bool tree_capable = tree_enabled_ && (slots_ == 1);
        if (tree_capable) {
            st.tree_policy.begin(int(prompt.size()));
        } else if (!fixed_drafts_ && max_drafts_ == Dflash2WidthPolicy::kWide && st.gen.req_drafts == 0) {
            st.width_policy.begin(int(prompt.size()));
        }
    }
    st.gen.tok = pick({}, 0u);
    st.gen.t1 = std::chrono::steady_clock::now();
    st.gen.prefill_us = uint64_t(std::chrono::duration<double, std::micro>(st.gen.t1 - t0).count());
}

uint64_t MuseEngine::graph_warmup_capture_count() const {
    uint64_t total = drafter_ ? drafter_->graph_events() : 0u;
    for (const auto & d : devs_) {
        const auto & gs = d.graph_runner.stats();
        total += gs.warmups + gs.captures + gs.evictions + gs.invalidations + gs.failures +
                 (d.graph_runner.disabled() ? 1u : 0u);
    }
    return total;
}

// The tokens the K/V holds (prompt-cache bookkeeping): from pos on they are the path's. A list that ends before pos does not
// follow this sequence and stays as it is.
static void keep_path_tokens(std::vector<uint32_t> & held, size_t pos, const spec::SpecBlock<> & block, const spec::SpecWalk<> & walk) {
    if (held.size() < pos) return;
    held.resize(pos);
    for (const int row : walk.path) held.push_back(block.tok[size_t(row)]);
}

// What the step runner asks of a slot in every kind of step: the stop rule and the model's own token after a verify row.
struct MuseEngine::SlotOps {
    MuseEngine & e;
    SlotState & st;
    const uint32_t * argmax = nullptr;  // greedy: the verify rows' argmax; nullptr: a draw from the row's top 16
    int row0 = 0;                       // the slot's first row in the verify
    std::vector<uint32_t> recent = {};  // the penalty window along the accepted path

    bool ends(uint32_t t) const { return e.tok_.is_eog(t) && !st.ignore_eos; }
    uint32_t target(const spec::SpecBlock<> & b, int row, int depth) {
        if (argmax) return argmax[row];
        if (!e.draws_top16(st)) return e.pick_verify_row(st, row0 + row);
        if (st.sp.penalized()) {
            if (depth == 0) recent = st.gen.out;
            else recent.push_back(b.tok[size_t(row)]);
        }
        return e.pick_top16(st, row0 + row, recent, uint32_t(st.gen.out.size()) + uint32_t(depth));
    }
    void emitted(const uint32_t *, size_t) {}
};

// One slot's step: a DFlash2 tree inside the attention tile, else a DFlash2 chain, else the token alone.
struct MuseEngine::StepOps : SlotOps {
    Gen & g;
    const bool greedy;
    const bool explicit_cap;
    const bool tree_capable;
    enum class From { tree, host_chain, device_chain } from = From::tree;
    bool width_policy = false, eligible_wide = false;
    int dep[kMaxVerifyN]{};
    uint32_t next[kMaxVerifyN]{};
    float draft_path_prob[kMaxVerifyN]{};
    int draft_b = 0, draft_tree_n = 0, draft_max_drafts = 0;
    bool draft_has_prob = false;
    uint64_t graph_events = 0;
    std::chrono::steady_clock::time_point t0;

    StepOps(MuseEngine & engine, SlotState & slot)
        : SlotOps{engine, slot}, g(slot.gen), greedy(engine.greedy_head(slot)),
          explicit_cap(slot.gen.req_drafts > 0 || engine.env_draft_cap_),
          tree_capable(engine.tree_enabled_ && engine.slots_ == 1) {
        argmax = greedy ? next : nullptr;
    }
    double step_ms() const {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    void begin() {
        e.ensure_slot_kv(e.cur_slot_, e.step_end(g.pos));  // before drafting: this may take the drafter's memory
        e.keep_turn_end(e.cur_slot_, g.pos, g.pos);
    }
    int depth() const { return e.draft_depth(st); }
    bool draft(int budget, spec::SpecBlock<> & b) {
        if (draft_tree(budget, b) || draft_chain(budget, b)) return true;
        if (e.image_bytes_ && e.drafter_ && e.drafter_->off()) e.release_drafter("no memory left to draft beside images");
        return false;
    }
    bool draft_tree(int max_drafts, spec::SpecBlock<> & b) {
        // Keep tree verify nodes inside a single BN=32 attention tile so BF16 softmax/MMA order stays bit-exact with plain decoding.
        const int tile_rem = 32 - int(g.pos & 31u);
        if (!tree_capable || tile_rem < kDflashTreeMinTileRem) return false;
        draft_b = st.tree_policy.preferred_draft_budget(max_drafts, explicit_cap);
        draft_max_drafts = max_drafts;
        draft_tree_n = 0;
        draft_has_prob = false;
        graph_events = e.graph_warmup_capture_count();
        t0 = std::chrono::steady_clock::now();
        Dflash2TreeDraft d{};
        {
            ScopedRank srl(e, e.drafter_rank());
            e.drafter_->select_sequence(e.cur_slot_);
            e.drafter_->set_noise(false, 0u, 0u, 0.f, 0.f);
            const float inv_t = greedy ? kDflashTreeCalInvTemp : std::min(10.0f, kDflashTreeCalInvTemp / st.sp.temperature);
            d = e.drafter_->draft_tree_candidates(g.tok, g.pos, draft_b, e.dfl_embed(), e.dfl_head(), inv_t, 0.0f,
                                                  /*want_chain=*/tile_rem <= draft_b);
        }
        if (e.devs_.size() == 1u && !e.tp_mode_) {
            e.host_stage_busy_ = false;  // draft_tree_candidates synchronized devs_[0].stream
        }
        const Dflash2TreeDecision dec = st.tree_policy.choose(d.path_prob, d.n, d.chain_prob, d.chain_n, tile_rem,
                                                              draft_b + 1, explicit_cap);
        if (dec.n < 2) return false;
        draft_tree_n = d.n;
        draft_has_prob = (d.n >= 8);
        if (draft_has_prob) std::copy(d.path_prob, d.path_prob + std::min(d.n, kMaxVerifyN), draft_path_prob);
        const uint32_t * toks = dec.use_tree ? d.tok : d.chain_tok;
        b.append(toks + 1, toks + dec.n);
        if (dec.use_tree && !Dflash2TreePolicy::prefix_is_chain(d.par, d.dep, dec.n)) {
            b.parent.assign(d.par, d.par + dec.n);
            b.parent[0] = -1;
            std::copy(d.dep, d.dep + dec.n, dep);
        }
        eligible_wide = (tile_rem >= kMaxVerifyN) && (draft_b + 1 >= kMaxVerifyN);
        from = From::tree;
        return true;
    }
    bool draft_chain(int max_drafts, spec::SpecBlock<> & b) {
        width_policy = !tree_capable && !e.fixed_drafts_ && (e.max_drafts_ == Dflash2WidthPolicy::kWide) && (g.req_drafts == 0);
        const int want = tree_capable ? st.tree_policy.preferred_chain_width(max_drafts, explicit_cap)
                       : width_policy ? std::min(st.width_policy.choose(), max_drafts) : max_drafts;
        if (want <= 0) return false;
        t0 = std::chrono::steady_clock::now();
        const float log_cut = (st.sp.top_k > 0 || st.sp.top_p < 1.0f) ? std::log(0.02f)
                                                                      : -std::numeric_limits<float>::infinity();
        ScopedRank srl(e, e.drafter_rank());
        e.drafter_->select_sequence(e.cur_slot_);
        e.drafter_->set_noise(!greedy, st.sp.seed, uint32_t(g.out.size()), st.sp.temperature, log_cut);
        if (e.slots_ == 1 && e.drafter_->can_draft_async() && (e.devs_.size() == 1 || e.tp_mode_)) {
            // the chain stays on the device: the verify is queued behind it and brings the tokens back
            uint32_t * dst0 = e.tp_mode_ ? e.devs_[0].tp_tokens.as<uint32_t>() : e.tokens_.as<uint32_t>();
            if (!e.drafter_->draft_async(g.tok, g.pos, want, dst0, nullptr, e.h_dfl_tok_, e.dfl_embed(), e.dfl_head(),
                                         e.d_dfl_tok_map_, nullptr)) return false;
            b.tok.resize(size_t(want) + 1u);
            from = From::device_chain;
            return true;
        }
        const auto drafts = e.drafter_->draft(g.tok, g.pos, want, e.dfl_embed(), e.dfl_head());
        b.append(drafts.begin(), drafts.end());
        from = From::host_chain;
        return !drafts.empty();
    }
    void verify(spec::SpecBlock<> & b) {
        const int n = b.rows();
        uint32_t * vnext = greedy ? next : nullptr;
        if (from == From::device_chain) {
            e.verify_dev(n, g.pos, e.h_dfl_tok_, g.tok, vnext);
            std::copy(e.h_dfl_tok_, e.h_dfl_tok_ + n - 1, b.tok.begin() + 1);
        } else if (b.chain()) {
            e.verify(b.tok.data(), n, g.pos, vnext);
        } else {
            int toks[kMaxVerifyN]{};
            uint16_t anc[kMaxVerifyN]{};
            anc[0] = 1u;
            toks[0] = int(b.tok[0]);
            for (int i = 1; i < n; ++i) {
                toks[i] = int(b.tok[size_t(i)]);
                anc[i] = anc[b.parent[size_t(i)]] | uint16_t(1u << i);
            }
            e.verify_tree(toks, dep, anc, n, g.pos, vnext);
        }
        if (from == From::tree) {
            const double ms = step_ms();
            const bool steady = (e.graph_warmup_capture_count() == graph_events);
            const bool trimmed = draft_b < Dflash2TreePolicy::draft_budget_for(draft_max_drafts, explicit_cap);
            if (steady) {
                st.tree_policy.note_draft_result(draft_b, draft_has_prob ? draft_path_prob : nullptr,
                                                 draft_tree_n, draft_max_drafts, explicit_cap, eligible_wide);
            }
            st.tree_policy.record(n, (steady && !trimmed) ? ms : 0.0, eligible_wide);
        }
    }
    void commit(const spec::SpecBlock<> & b, const spec::SpecWalk<> & w) {
        if (!b.chain()) {
            e.compact_tree_state(e.cur_slot_, g.pos, w.path.data(), w.rows(), true);
            if (e.devs_.size() == 1u) check_launches("muse: the accepted drafts were not kept");
        }
        keep_path_tokens(st.cached, g.pos, b, w);
        e.inject_kept(w.rows(), g.pos);
        if (from != From::tree && width_policy) st.width_policy.record(b.drafts(), w.accepted(), step_ms());
    }
    uint32_t plain(uint32_t anchor) {
        e.forward(&anchor, 1, g.pos, true, false);
        if (e.drafter_) e.inject_kept(1, g.pos);
        if (st.cached.size() == g.pos) st.cached.push_back(anchor);
        return e.pick(g.out, uint32_t(g.out.size()));
    }
};

bool MuseEngine::greedy_head(const SlotState & st) const { return st.sp.temperature <= 0.0f && !st.sp.penalized(); }

bool MuseEngine::draws_top16(const SlotState & st) const { return st.sp.temperature > 0.0f && hp.vocab_size >= 16u; }

int MuseEngine::draft_depth(const SlotState & st) const {
    if (!drafter_ || !(greedy_head(st) || draws_top16(st))) return 0;
    const int most = (st.gen.req_drafts > 0) ? std::min(st.gen.req_drafts, max_drafts_) : max_drafts_;
    return std::min(most, drafter_->block() - 1);
}

void MuseEngine::inject_kept(int rows, uint32_t pos) {
    ScopedRank srl(*this, drafter_rank());
    drafter_->select_sequence(cur_slot_);
    drafter_->inject(feat_.as<bf16>(), rows, pos);
}

uint32_t MuseEngine::pick_verify_row(SlotState & st, int row) {
    std::vector<float> h(hp.vocab_size);
    {
        ScopedRank srl(*this, head_rank());
        ck(cudaMemcpyAsync(h.data(), vlog_.as<float>() + size_t(row) * size_t(hp.vocab_size), h.size() * sizeof(float),
                           cudaMemcpyDeviceToHost, cur().stream));
    }
    synchronize();
    return pick_host_logits(st, h.data(), st.gen.out, uint32_t(st.gen.out.size()));
}

bool MuseEngine::spec_advance() {
    SlotState & st = sl();
    if (st.gen.done) return false;
    const FlagGuard fast(fast_greedy_head_, greedy_head(st));
    st.gen.done = !runner_.advance(sequence(st), st.gen.n, StepOps(*this, st));
    return !st.gen.done;
}

void MuseEngine::spec_step(const int * ids, int n, bool * done) {
    if (n <= 0) return;
    if (!ids || !done || n > slots_) {
        throw std::invalid_argument("muse: invalid spec_step arguments");
    }
    if (n == 1 || tp_mode_ || devs_.size() != 1u) {
        const int saved = cur_slot_;
        for (int i = 0; i < n; ++i) {
            select_slot(ids[i]);
            done[i] = !spec_advance();
        }
        select_slot(saved);
        return;
    }

    struct LiveSlot {
        int out_idx = 0;
        int slot = 0;
        int want = 0;
        spec::SpecBlock<> block;
    };
    std::vector<LiveSlot> live;
    live.reserve(size_t(n));

    for (int i = 0; i < n; ++i) {
        const int s = ids[i];
        if (s < 0 || s >= slots_) {
            throw std::invalid_argument("muse: spec_step slot out of range");
        }
        SlotState & st = slot_[size_t(s)];
        auto seq = sequence(st);
        done[i] = st.gen.done = st.gen.done || !Runner::open(seq, SlotOps{*this, st});
        if (done[i]) continue;
        ensure_slot_kv(s, step_end(seq.pos));
        keep_turn_end(s, seq.pos, seq.pos);
        live.push_back({i, s, Runner::budget(seq, draft_depth(st)), {}});
        live.back().block.start(seq.pending);
    }

    if (live.empty()) return;

    if (live.size() >= 2u) {
        int drafting_slots = 0;
        for (const auto & ls : live) {
            if (ls.want > 0) {
                ++drafting_slots;
            }
        }
        const int batch_want_cap = muse_batch_want_cap(
            int(live.size()), drafting_slots, batch_exact_col_cap_, kMaxVerifyN - 1);
        for (auto & ls : live) {
            ls.want = std::min(ls.want, batch_want_cap);
        }
    }

    const int saved_slot = cur_slot_;
    if (drafter_) {
        std::vector<size_t> drf_idx;
        std::vector<int> drf_seqs;
        std::vector<uint32_t> drf_anc;
        std::vector<uint32_t> drf_pos;
        int max_want = 0;
        for (size_t k = 0; k < live.size(); ++k) {
            if (live[k].want > 0) {
                drf_idx.push_back(k);
                drf_seqs.push_back(live[k].slot);
                drf_anc.push_back(slot_[size_t(live[k].slot)].gen.tok);
                drf_pos.push_back(slot_[size_t(live[k].slot)].gen.pos);
                max_want = std::max(max_want, live[k].want);
            }
        }
        if (!drf_seqs.empty() && max_want > 0) {
            ScopedRank srl(*this, drafter_rank());
            drafter_->set_noise(false, 0u, 0u, 0.f, 0.f);
            const auto all_drafts = drafter_->draft_multi(drf_seqs, drf_anc, drf_pos, max_want, dfl_embed(), dfl_head());
            for (size_t d = 0; d < drf_idx.size(); ++d) {
                const auto & dv = all_drafts[d];
                auto & ls = live[drf_idx[d]];
                ls.block.append(dv.begin(), dv.begin() + std::min<ptrdiff_t>(ls.want, ptrdiff_t(dv.size())));
            }
            const bool out = std::any_of(drf_seqs.begin(), drf_seqs.end(), [&](int q) { return drafter_->off(size_t(q)); });
            if (image_bytes_ && out) release_drafter("no memory left to draft beside images");
        }
    }

    std::vector<uint32_t> batch_toks;
    std::vector<BatchSeg> segs;
    batch_toks.reserve(live.size() * size_t(kMaxVerifyN));
    segs.reserve(live.size());

    bool all_greedy = true;
    bool need_top16 = false;
    for (const auto & ls : live) {
        const SlotState & st = slot_[size_t(ls.slot)];
        if (!greedy_head(st)) all_greedy = false;
        if (draws_top16(st)) need_top16 = true;
        segs.push_back({ls.slot, int(batch_toks.size()), ls.block.rows(), st.gen.pos});
        batch_toks.insert(batch_toks.end(), ls.block.tok.begin(), ls.block.tok.end());
    }

    const int total_n = int(batch_toks.size());
    const FlagGuard fast(fast_greedy_head_, all_greedy);

    drop_old_error();
    forward_batched(batch_toks.data(), total_n, segs);
    check_launches("muse: a step did not start");

    {
        ScopedRank srl(*this, head_rank());
        ck(cudaMemcpyAsync(h_verify_amax_, verify_amax_.p, size_t(total_n) * sizeof(uint32_t),
                           cudaMemcpyDeviceToHost, cur().stream));
    }
    synchronize();
    if (need_top16) {
        read_verify_top16(total_n);
    }

    std::vector<int> inj_seqs;
    std::vector<const bf16 *> inj_feats;
    std::vector<int> inj_ns;
    std::vector<uint32_t> inj_pos0s;
    const size_t F = drafter_ ? size_t(drafter_->features()) : 0u;
    spec::SpecWalk<> walk;

    for (size_t k = 0; k < live.size(); ++k) {
        const auto & ls = live[k];
        const int off = segs[k].off;
        SlotState & st = slot_[size_t(ls.slot)];
        auto seq = sequence(st);
        SlotOps ops{*this, st, greedy_head(st) ? h_verify_amax_ + off : nullptr, off};
        Runner::walk(seq, ls.block, ops, walk);
        keep_path_tokens(st.cached, seq.pos, ls.block, walk);
        if (drafter_) {
            inj_seqs.push_back(ls.slot);
            inj_feats.push_back(feat_.as<bf16>() + size_t(off) * F);
            inj_ns.push_back(walk.rows());
            inj_pos0s.push_back(seq.pos);
        }
        done[ls.out_idx] = st.gen.done = !Runner::settle(seq, ls.block, walk, ops, st.gen.n);
    }

    if (drafter_ && !inj_seqs.empty()) {
        ScopedRank srl(*this, drafter_rank());
        drafter_->inject_multi(inj_seqs, inj_feats, inj_ns, inj_pos0s);
        drafter_->select_sequence(saved_slot);
    }
    cur_slot_ = saved_slot;
}

std::vector<uint32_t> MuseEngine::spec_finish(uint64_t * stats) {
    SlotState & st = sl();
    Gen & g = st.gen;
    if (stats) {
        stats[0] = g.n.steps;
        stats[1] = g.n.drafted;
        stats[2] = g.n.accepted;
        stats[3] = uint64_t(std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - g.t1).count());
        stats[4] = g.prefill_us;
    }
    if (!st.held_seq.empty() && st.held_seq.size() == st.held_plen) {
        st.held_seq.insert(st.held_seq.end(), g.out.begin(), g.out.end());
        st.cont_committed = g.pos;
    }
    auto out = std::move(g.out);
    g = Gen{};
    return out;
}

void MuseEngine::read_verify_amax(int n, uint32_t * dst) {
    if (verify_amax_mapped_ready_) {
        ScopedRank sr0(*this, 0);
        ck(cudaStreamSynchronize(cur().stream));
        host_stage_busy_ = false;
    } else {
        {
            ScopedRank srl(*this, head_rank());
            ck(cudaMemcpyAsync(h_verify_amax_, verify_amax_.p, size_t(n) * sizeof(uint32_t),
                               cudaMemcpyDeviceToHost, cur().stream));
        }
        synchronize();
    }
    if (dst) {
        std::memcpy(dst, h_verify_amax_, size_t(n) * sizeof(uint32_t));
    }
}

void MuseEngine::verify_dev(int n, uint32_t pos, const uint32_t * h_drafts, uint32_t anchor, uint32_t * next) {
    if (n <= 0 || n > kMaxVerifyN) {
        throw std::invalid_argument("muse: verify_dev requires 1..16 tokens");
    }
    SlotState & st = sl();
    forward(nullptr, n, pos, true, true);
    if (next) {
        read_verify_amax(n, next);
    } else {
        read_verify_top16(n);
    }
    if (st.cached.size() > pos) {
        st.cached.resize(pos);
    }
    if (st.cached.size() == pos) {
        st.cached.push_back(anchor);
        if (n > 1) {
            st.cached.insert(st.cached.end(), h_drafts, h_drafts + (n - 1));
        }
    }
}

void MuseEngine::verify(const uint32_t * t, int n, uint32_t pos, uint32_t * next) {
    if (n == 0) {
        return;
    }
    if (n < 0 || n > kMaxVerifyN) {
        throw std::invalid_argument("muse: verify requires 1..16 tokens");
    }
    SlotState & st = sl();
    forward(t, n, pos, true, true);
    if (st.cached.size() > pos) {
        st.cached.resize(pos);
    }
    if (st.cached.size() == pos) {
        st.cached.insert(st.cached.end(), t, t + n);
    }
    if (next) {
        read_verify_amax(n, next);
    } else {
        read_verify_top16(n);
    }
}

void MuseEngine::verify_tree(const int * toks, const int * deps, const uint16_t * anc,
                             int n, uint32_t pos, uint32_t * next) {
    if (n <= 0 || n > kMaxVerifyN || !toks || !deps || !anc) {
        throw std::invalid_argument("muse: verify_tree requires 1..16 valid tree nodes");
    }
    if (hp.n_embd_head_k != 128) {
        throw std::runtime_error("muse: verify_tree requires head_dim == 128");
    }
    uint32_t utoks[kMaxVerifyN]{};
    for (int i = 0; i < n; ++i) {
        utoks[i] = uint32_t(toks[i]);
    }
    if (n == 1) {
        verify(utoks, 1, pos, next);
        return;
    }
    if (host_stage_busy_) {
        synchronize();
    }
    std::memcpy(h_tree_dep_, deps, size_t(n) * sizeof(int));
    for (int i = 0; i < n; ++i) {  // the parent: a node's nearest ancestor before it
        int p = i - 1;
        while (p >= 0 && !(anc[i] >> p & 1u)) --p;
        h_tree_dep_[kMaxVerifyN + i] = p;
    }
    std::memcpy(h_tree_anc_, anc, size_t(n) * sizeof(uint16_t));
    for (int r = 0; r < int(devs_.size()); ++r) {
        ScopedRank sr(*this, r);
        ck(cudaMemcpyAsync(cur().d_tree_dep.p, h_tree_dep_, 2u * size_t(kMaxVerifyN) * sizeof(int),
                           cudaMemcpyHostToDevice, cur().stream));
        ck(cudaMemcpyAsync(cur().d_tree_anc.p, h_tree_anc_, size_t(n) * sizeof(uint16_t),
                           cudaMemcpyHostToDevice, cur().stream));
    }

    struct TreeVerifyGuard {
        bool & flag;
        explicit TreeVerifyGuard(bool & f) : flag(f) { flag = true; }
        ~TreeVerifyGuard() { flag = false; }
    } tvg(tree_verify_);

    forward(utoks, n, pos, true, true);
    if (next) {
        read_verify_amax(n, next);
    } else {
        read_verify_top16(n);
    }
}

void MuseEngine::compact_tree_state(int slot, uint32_t pos, const int * path, int m, bool compact_feat) {
    bool is_identity = true;
    for (int j = 1; j < m; ++j) {
        if (path[j] != j) {
            is_identity = false;
            break;
        }
    }
    if (is_identity) {
        if (qsa_) qsa_accept(nullptr, m);
        return;
    }
    if (host_stage_busy_) {
        synchronize();
    }
    std::memcpy(h_tree_path_, path, size_t(m) * sizeof(int));

    const int nkv_loc = tp_mode_ ? int(hp.n_head_kv / 2u) : int(hp.n_head_kv);
    const size_t hd = size_t(hp.n_embd_head_k);
    const SlotState & st = sl(slot);

    for (int r = 0; r < int(devs_.size()); ++r) {
        ScopedRank sr(*this, r);
        DevCtx & D = cur();
        ck(cudaMemcpyAsync(D.d_tree_path.p, h_tree_path_, size_t(m) * sizeof(int),
                           cudaMemcpyHostToDevice, D.stream));
        if (qsa_) qsa_accept(D.d_tree_path.as<int>(), m);

        const uint32_t l_beg = tp_mode_ ? 0u : D.range.lo;
        const uint32_t l_end = tp_mode_ ? hp.n_layer : D.range.hi;
        const int nl = int(l_end - l_beg);
        if (nl > 0) {
            if (D.tree_kv_descs_slot != slot) {
                std::vector<mk::MuseTreeKvDesc> descs(static_cast<size_t>(nl));
                for (uint32_t l = l_beg; l < l_end; ++l) {
                    const bool is_swa = hp.is_swa(l);
                    const int ring = is_swa ? swa_ring_ : 0;
                    const bool quant_kv = !is_swa && (k_bits_ != 16 || v_bits_ != 16);
                    auto & d = descs[size_t(l - l_beg)];
                    d.kc = tp_mode_ ? D.tp_kc[l].p : st.kc[l].p;
                    d.vc = tp_mode_ ? D.tp_vc[l].p : st.vc[l].p;
                    d.kc_s = quant_kv ? (tp_mode_ ? D.tp_kc_s[l].as<__half>() : st.kc_s[l].as<__half>()) : nullptr;
                    d.vc_s = quant_kv ? (tp_mode_ ? D.tp_vc_s[l].as<__half>() : st.vc_s[l].as<__half>()) : nullptr;
                    auto row_b = [&](int bits) -> size_t {
                        if (is_swa || bits == 16) return size_t(nkv_loc) * hd * sizeof(bf16);
                        if (bits == 8) return size_t(nkv_loc) * 128u;
                        return size_t(nkv_loc) * 64u;
                    };
                    d.row_bytes_k = row_b(k_bits_);
                    d.row_bytes_v = row_b(v_bits_);
                    d.row_bytes_s = quant_kv ? (size_t(nkv_loc) * 4u * sizeof(__half)) : 0u;
                    d.ring = ring;
                }
                ck(cudaMemcpyAsync(D.d_tree_kv_descs.p, descs.data(), size_t(nl) * sizeof(mk::MuseTreeKvDesc),
                                   cudaMemcpyHostToDevice, D.stream));
                ck(cudaStreamSynchronize(D.stream));
                D.tree_kv_descs_slot = slot;
            }
            mk::compact_tree_kv(D.d_tree_kv_descs.as<mk::MuseTreeKvDesc>(), nl,
                                D.d_tree_path.as<int>(), m, int(pos), D.stream);
        }
        if (compact_feat && drafter_ && r == drafter_rank()) {
            mk::compact_tree_feat(feat_.as<bf16>(), size_t(drafter_->features()),
                                  D.d_tree_path.as<int>(), m, D.stream);
        }
    }
    host_stage_busy_ = true;
}

}  // namespace muse_detail
}  // namespace tqllm
