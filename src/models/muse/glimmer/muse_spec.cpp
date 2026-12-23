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
    explicit FlagGuard(bool & f) : flag(f) { flag = true; }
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
                              total_n, H, hp.f_norm_rms_eps, 0.0f, h_mode, D.stream);
        linear_head_verify_prepared(nr, h_mode, total_n);
        mk::logit_scale_softcap_argmax_rows(vlog_.as<float>(), total_n, hp.vocab_size, hp.f_logit_scale,
                                            hp.f_final_logit_softcapping, amax_v_.as<float>(),
                                            amax_i_.as<uint32_t>(), verify_amax_.as<uint32_t>(), D.stream);
        return;
    }

    mk::PrepOut attn_mode = layer_attn_prep_mode(0);
    void * pre_out = (attn_mode == mk::PrepOut::Bf16) ? static_cast<void *>(nr) : D.xh.p;
    mk::rms_scaleless_and_prenorm(x, layer_[0].attn_norm.as<float>(), pre_out,
                                  total_n, H, hp.f_norm_rms_eps, norm_offset, attn_mode, D.stream);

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
                                    ffn_in, total_n, H, ffn_mode, D.stream);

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
                                        next_in, total_n, H, attn_mode, D.stream);
        } else {
            void * head_in = (final_head_mode == mk::PrepOut::Bf16) ? static_cast<void *>(nr) : D.xh.p;
            mk::post_resid_prenorm_prep(pr, L.ffn_post_norm.as<float>(), hp.f_post_norm_eps, norm_offset,
                                        x, out_norm_.as<float>(), hp.f_norm_rms_eps, 0.0f,
                                        head_in, total_n, H, final_head_mode, D.stream);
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
    struct FastGreedyGuard {
        bool & flag;
        explicit FastGreedyGuard(bool & f, bool on) : flag(f) { flag = on; }
        ~FastGreedyGuard() { flag = false; }
    } fgg(fast_greedy_head_, st.sp.temperature <= 0.0f && !st.sp.penalized());
    const bool had_images = !st.mm_pending.empty();
    const uint32_t keep = prefix_reuse(cur_slot_, prompt);
    const bool same_turn = muse_same_turn(continuation_, st.turn_end, keep);
    if (same_turn) keep_turn_end(cur_slot_, uint32_t(st.cached.size()), uint32_t(prompt.size()));
    if (prompt_cache_) {
        note_prompt_change(st.cached, prompt, keep, debug_on("reuse"));
        const MuseTurnReuse plan = turn_reuse(st, prompt);
        if (keep > 0u && plan.keep == keep) return_to_turn_end(cur_slot_, plan);
    }
    st.cached.resize(keep);
    shrink_slot_kv(cur_slot_, uint32_t(prompt.size()));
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

bool MuseEngine::spec_advance() {
    SlotState & st = sl();
    Gen & g = st.gen;
    if (g.done) {
        return false;
    }
    if (tok_.is_eog(g.tok) && !st.ignore_eos) {
        g.done = true;
        return false;
    }
    g.out.push_back(g.tok);
    if (g.out.size() >= g.count || g.pos + 1 >= context_) {
        g.done = true;
        return false;
    }
    keep_turn_end(cur_slot_, g.pos, g.pos);
    const bool greedy_spec = st.sp.temperature <= 0.0f && !st.sp.penalized();
    const bool sampled_spec = st.sp.temperature > 0.0f && hp.vocab_size >= 16u;
    struct FastGreedyGuard {
        bool & flag;
        explicit FastGreedyGuard(bool & f, bool on) : flag(f) { flag = on; }
        ~FastGreedyGuard() { flag = false; }
    } fgg(fast_greedy_head_, greedy_spec);
    if (drafter_ && max_drafts_ > 0 && (greedy_spec || sampled_spec)) {
        const uint32_t remain_ctx = (context_ > g.pos + 1u) ? (context_ - g.pos - 1u) : 0u;
        const uint32_t remain_cnt = (g.count > g.out.size()) ? uint32_t(g.count - g.out.size()) : 0u;
        const int eff_max = (g.req_drafts > 0) ? std::min(g.req_drafts, max_drafts_) : max_drafts_;
        const bool explicit_cap = (g.req_drafts > 0) || env_draft_cap_;
        const int max_drafts = (remain_cnt <= 1u)
            ? 0
            : std::min<int>({eff_max, drafter_->block() - 1, int(remain_ctx) - 1, int(remain_cnt) - 1});
        // Keep tree verify nodes inside a single BN=32 attention tile so BF16 softmax/MMA order stays bit-exact with plain decoding.
        const int tile_rem = 32 - int(g.pos & 31u);
        const bool tree_capable = tree_enabled_ && (slots_ == 1);
        if (tree_capable && (tile_rem >= kDflashTreeMinTileRem) && max_drafts > 0) {
            const int draft_b = Dflash2TreePolicy::draft_budget_for(max_drafts, explicit_cap);
            const uint64_t g_ev0 = graph_warmup_capture_count();
            const auto step_t0 = std::chrono::steady_clock::now();
            const bool want_chain = (tile_rem <= draft_b);
            Dflash2TreeDraft draft{};
            {
                ScopedRank srl(*this, drafter_rank());
                drafter_->select_sequence(cur_slot_);
                drafter_->set_noise(false, 0u, 0u, 0.f, 0.f);
                const float inv_t = sampled_spec
                    ? std::min(10.0f, kDflashTreeCalInvTemp / st.sp.temperature)
                    : kDflashTreeCalInvTemp;
                draft = drafter_->draft_tree_candidates(g.tok, g.pos, draft_b, dfl_embed(), dfl_head(),
                                                        inv_t, 0.0f, want_chain);
            }
            if (devs_.size() == 1u && !tp_mode_) {
                host_stage_busy_ = false;  // draft_tree_candidates synchronized devs_[0].stream
            }
            const Dflash2TreeDecision dec = st.tree_policy.choose(
                draft.path_prob, draft.n, draft.chain_prob, draft.chain_n,
                tile_rem, draft_b + 1, explicit_cap);
            const int n = dec.n;
            if (n >= 2) {
                const uint32_t * toks = dec.use_tree ? draft.tok : draft.chain_tok;
                const bool is_chain = !dec.use_tree || Dflash2TreePolicy::prefix_is_chain(draft.par, draft.dep, n);
                uint32_t next[kMaxVerifyN]{};
                uint32_t * vnext = greedy_spec ? next : nullptr;
                if (is_chain) {
                    verify(toks, n, g.pos, vnext);
                } else {
                    int tree_toks[kMaxVerifyN]{};
                    uint16_t anc[kMaxVerifyN]{};
                    anc[0] = 1u;
                    tree_toks[0] = int(toks[0]);
                    for (int i = 1; i < n; ++i) {
                        tree_toks[i] = int(toks[i]);
                        anc[i] = anc[draft.par[i]] | uint16_t(1u << i);
                    }
                    verify_tree(tree_toks, draft.dep, anc, n, g.pos, vnext);
                }
                const double step_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - step_t0).count();
                const bool graph_changed = (graph_warmup_capture_count() != g_ev0);
                const bool eligible_wide = (tile_rem >= kMaxVerifyN) && (max_drafts + 1 >= kMaxVerifyN);
                st.tree_policy.record(n, graph_changed ? 0.0 : step_ms, eligible_wide);
                std::vector<uint32_t> path_recent;
                if (sampled_spec && st.sp.penalized()) {
                    path_recent = g.out;
                }
                auto pick_node = [&](int node, int depth) -> uint32_t {
                    if (greedy_spec) {
                        return next[node];
                    }
                    return pick_top16(st, node, path_recent, uint32_t(g.out.size()) + uint32_t(depth));
                };
                int path[kMaxVerifyN]{};
                int m = 1;
                path[0] = 0;
                int cur_node = 0;
                uint32_t tail_tok = 0;
                bool have_tail = false;
                while (m < n) {
                    const uint32_t want_tok = pick_node(cur_node, m - 1);
                    int child = -1;
                    for (int i = cur_node + 1; i < n; ++i) {
                        const int par_i = is_chain ? (i - 1) : draft.par[i];
                        if (par_i == cur_node && toks[i] == want_tok) {
                            child = i;
                            break;
                        }
                    }
                    if (child < 0) {
                        tail_tok = want_tok;
                        have_tail = true;
                        break;
                    }
                    path[m++] = child;
                    cur_node = child;
                    if (sampled_spec && st.sp.penalized()) {
                        path_recent.push_back(want_tok);
                    }
                }
                if (!have_tail) {
                    tail_tok = pick_node(cur_node, m - 1);
                }
                const int a = m - 1;
                if (!is_chain) {
                    compact_tree_state(cur_slot_, g.pos, path, m, true);
                }
                if (st.cached.size() > g.pos) {
                    st.cached.resize(g.pos);
                }
                if (st.cached.size() == g.pos) {
                    for (int k = 0; k < m; ++k) {
                        st.cached.push_back(toks[path[k]]);
                    }
                }
                {
                    ScopedRank srl(*this, drafter_rank());
                    drafter_->select_sequence(cur_slot_);
                    drafter_->inject(feat_.as<bf16>(), m, g.pos);
                }
                g.draft_proposed += uint64_t(n - 1);
                ++g.steps;
                for (int j = 0; j < a; ++j) {
                    const uint32_t dt = toks[path[1 + j]];
                    if (tok_.is_eog(dt) && !st.ignore_eos) {
                        g.draft_accepted += uint64_t(j);
                        g.tok = dt;
                        g.pos += uint32_t(1 + j);
                        g.done = true;
                        return false;
                    }
                    g.out.push_back(dt);
                    if (g.out.size() >= g.count) {
                        g.draft_accepted += uint64_t(j);
                        g.tok = dt;
                        g.pos += uint32_t(1 + j);
                        g.done = true;
                        return false;
                    }
                }
                g.draft_accepted += uint64_t(a);
                g.pos += uint32_t(m);
                g.tok = tail_tok;
                return true;
            }
        }
        const bool use_policy = !tree_capable && !fixed_drafts_ && (max_drafts_ == Dflash2WidthPolicy::kWide) &&
                                (g.req_drafts == 0);
        const int want = tree_capable
            ? st.tree_policy.preferred_chain_width(max_drafts, explicit_cap)
            : std::min<int>(use_policy ? st.width_policy.choose() : eff_max, max_drafts);
        if (want > 0) {
            const auto step_t0 = std::chrono::steady_clock::now();
            std::vector<uint32_t> drafts;
            uint32_t next[kMaxVerifyN]{};
            uint32_t * vnext = greedy_spec ? next : nullptr;
            const bool can_chain_dev = (slots_ == 1) && drafter_->can_draft_async() &&
                                       (devs_.size() == 1 || tp_mode_);
            const float log_cut = (st.sp.top_k > 0 || st.sp.top_p < 1.0f)
                ? std::log(0.02f)
                : -std::numeric_limits<float>::infinity();
            if (can_chain_dev) {
                {
                    ScopedRank srl(*this, drafter_rank());
                    drafter_->select_sequence(cur_slot_);
                    drafter_->set_noise(sampled_spec, st.sp.seed, uint32_t(g.out.size()), st.sp.temperature, log_cut);
                    uint32_t * dst0 = tp_mode_ ? devs_[0].tp_tokens.as<uint32_t>() : tokens_.as<uint32_t>();
                    drafter_->draft_async(g.tok, g.pos, want, dst0, nullptr, h_dfl_tok_, dfl_embed(), dfl_head(),
                                          d_dfl_tok_map_, nullptr);
                }
                verify_dev(1 + want, g.pos, h_dfl_tok_, g.tok, vnext);
                drafts.assign(h_dfl_tok_, h_dfl_tok_ + want);
            } else {
                {
                    ScopedRank srl(*this, drafter_rank());
                    drafter_->select_sequence(cur_slot_);
                    drafter_->set_noise(sampled_spec, st.sp.seed, uint32_t(g.out.size()), st.sp.temperature, log_cut);
                    drafts = drafter_->draft(g.tok, g.pos, want, dfl_embed(), dfl_head());
                }
                if (!drafts.empty()) {
                    std::vector<uint32_t> block;
                    block.reserve(1 + drafts.size());
                    block.push_back(g.tok);
                    block.insert(block.end(), drafts.begin(), drafts.end());
                    verify(block.data(), int(block.size()), g.pos, vnext);
                }
            }
            if (!drafts.empty()) {
                std::vector<uint32_t> path_recent;
                if (sampled_spec && st.sp.penalized()) {
                    path_recent = g.out;
                }
                auto pick_row = [&](int r) -> uint32_t {
                    if (greedy_spec) {
                        return next[r];
                    }
                    return pick_top16(st, r, path_recent, uint32_t(g.out.size()) + uint32_t(r));
                };
                int a = 0;
                uint32_t tail_tok = 0;
                bool have_tail = false;
                for (; a < int(drafts.size()); ++a) {
                    const uint32_t want_tok = pick_row(a);
                    if (want_tok != drafts[size_t(a)]) {
                        tail_tok = want_tok;
                        have_tail = true;
                        break;
                    }
                    if (sampled_spec && st.sp.penalized()) {
                        path_recent.push_back(want_tok);
                    }
                }
                if (!have_tail) {
                    tail_tok = pick_row(a);
                }
                const int n_commit = 1 + a;
                {
                    ScopedRank srl(*this, drafter_rank());
                    drafter_->select_sequence(cur_slot_);
                    drafter_->inject(feat_.as<bf16>(), n_commit, g.pos);
                }
                if (use_policy) {
                    const double step_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - step_t0).count();
                    st.width_policy.record(int(drafts.size()), a, step_ms);
                }
                if (st.cached.size() > g.pos + size_t(n_commit)) {
                    st.cached.resize(g.pos + size_t(n_commit));
                }
                g.draft_proposed += uint64_t(drafts.size());
                ++g.steps;
                for (int j = 0; j < a; ++j) {
                    if (tok_.is_eog(drafts[j]) && !st.ignore_eos) {
                        g.draft_accepted += uint64_t(j);
                        g.tok = drafts[j];
                        g.pos += uint32_t(1 + j);
                        g.done = true;
                        return false;
                    }
                    g.out.push_back(drafts[j]);
                    if (g.out.size() >= g.count) {
                        g.draft_accepted += uint64_t(j);
                        g.tok = drafts[j];
                        g.pos += uint32_t(1 + j);
                        g.done = true;
                        return false;
                    }
                }
                g.draft_accepted += uint64_t(a);
                g.pos += uint32_t(n_commit);
                g.tok = tail_tok;
                return true;
            }
        }
    }
    forward(&g.tok, 1, g.pos, true, false);
    if (drafter_) {
        ScopedRank srl(*this, drafter_rank());
        drafter_->select_sequence(cur_slot_);
        drafter_->inject(feat_.as<bf16>(), 1, g.pos);
    }
    if (st.cached.size() == g.pos) {
        st.cached.push_back(g.tok);
    }
    ++g.pos;
    g.tok = pick(g.out, uint32_t(g.out.size()));
    ++g.steps;
    return true;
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
        bool greedy = false;
        bool sampled = false;
        std::vector<uint32_t> drafts;
    };
    std::vector<LiveSlot> live;
    live.reserve(size_t(n));

    for (int i = 0; i < n; ++i) {
        const int s = ids[i];
        if (s < 0 || s >= slots_) {
            throw std::invalid_argument("muse: spec_step slot out of range");
        }
        SlotState & st = slot_[size_t(s)];
        Gen & g = st.gen;
        if (g.done || (tok_.is_eog(g.tok) && !st.ignore_eos)) {
            g.done = true;
            done[i] = true;
            continue;
        }
        g.out.push_back(g.tok);
        if (g.out.size() >= g.count || g.pos + 1 >= context_) {
            g.done = true;
            done[i] = true;
            continue;
        }
        keep_turn_end(s, g.pos, g.pos);
        const bool greedy = (st.sp.temperature <= 0.0f && !st.sp.penalized());
        const bool sampled = (st.sp.temperature > 0.0f && hp.vocab_size >= 16u);
        int want = 0;
        const int eff_max = (g.req_drafts > 0) ? std::min(g.req_drafts, max_drafts_) : max_drafts_;
        if (drafter_ && eff_max > 0 && (greedy || sampled)) {
            const uint32_t remain_ctx = (context_ > g.pos + 1u) ? (context_ - g.pos - 1u) : 0u;
            const uint32_t remain_cnt = (g.count > g.out.size()) ? uint32_t(g.count - g.out.size()) : 0u;
            want = std::min<int>({eff_max, drafter_->block() - 1,
                                  int(std::min(remain_ctx, remain_cnt)) - 1});
            if (want < 0) want = 0;
        }
        live.push_back({i, s, want, greedy, sampled, {}});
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
            auto all_drafts = drafter_->draft_multi(drf_seqs, drf_anc, drf_pos, max_want, dfl_embed(), dfl_head());
            for (size_t d = 0; d < drf_idx.size(); ++d) {
                auto & dv = all_drafts[d];
                const int wk = live[drf_idx[d]].want;
                if (int(dv.size()) > wk) dv.resize(size_t(wk));
                live[drf_idx[d]].drafts = std::move(dv);
            }
        }
    }

    std::vector<uint32_t> batch_toks;
    std::vector<BatchSeg> segs;
    batch_toks.reserve(live.size() * size_t(kMaxVerifyN));
    segs.reserve(live.size());

    bool all_greedy = true;
    bool need_top16 = false;
    for (const auto & ls : live) {
        if (!ls.greedy) all_greedy = false;
        if (ls.sampled) need_top16 = true;
        const Gen & g = slot_[size_t(ls.slot)].gen;
        const int off = int(batch_toks.size());
        batch_toks.push_back(g.tok);
        batch_toks.insert(batch_toks.end(), ls.drafts.begin(), ls.drafts.end());
        segs.push_back({ls.slot, off, 1 + int(ls.drafts.size()), g.pos});
    }

    const int total_n = int(batch_toks.size());
    struct FastGreedyGuard {
        bool & flag;
        explicit FastGreedyGuard(bool & f, bool on) : flag(f) { flag = on; }
        ~FastGreedyGuard() { flag = false; }
    } fgg(fast_greedy_head_, all_greedy);

    forward_batched(batch_toks.data(), total_n, segs);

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

    for (size_t k = 0; k < live.size(); ++k) {
        const auto & ls = live[k];
        const auto & seg = segs[k];
        SlotState & st = slot_[size_t(ls.slot)];
        Gen & g = st.gen;
        const uint32_t * seg_toks = batch_toks.data() + seg.off;
        const uint32_t * seg_next = h_verify_amax_ + seg.off;

        int a = 0;
        uint32_t tail_tok = 0;
        if (ls.greedy) {
            while (a < int(ls.drafts.size()) && seg_next[a] == ls.drafts[size_t(a)]) {
                ++a;
            }
            tail_tok = seg_next[a];
        } else if (ls.sampled) {
            std::vector<uint32_t> rec;
            if (st.sp.penalized()) rec = g.out;
            bool have_tail = false;
            for (; a < int(ls.drafts.size()); ++a) {
                const uint32_t wt = pick_top16(st, seg.off + a, rec, uint32_t(g.out.size() + size_t(a)));
                if (wt != ls.drafts[size_t(a)]) {
                    tail_tok = wt;
                    have_tail = true;
                    break;
                }
                if (st.sp.penalized()) rec.push_back(wt);
            }
            if (!have_tail) {
                tail_tok = pick_top16(st, seg.off + a, rec, uint32_t(g.out.size() + size_t(a)));
            }
        }
        const int n_commit = 1 + a;

        if (st.cached.size() > g.pos) {
            st.cached.resize(g.pos);
        }
        if (st.cached.size() == g.pos) {
            st.cached.insert(st.cached.end(), seg_toks, seg_toks + n_commit);
        }

        if (drafter_) {
            inj_seqs.push_back(ls.slot);
            inj_feats.push_back(feat_.as<bf16>() + size_t(seg.off) * F);
            inj_ns.push_back(n_commit);
            inj_pos0s.push_back(g.pos);
        }

        g.draft_proposed += uint64_t(ls.drafts.size());
        g.draft_accepted += uint64_t(a);
        ++g.steps;

        bool hit_stop = false;
        for (int j = 0; j < a; ++j) {
            const uint32_t dt = ls.drafts[size_t(j)];
            if (tok_.is_eog(dt) && !st.ignore_eos) {
                g.tok = dt;
                g.pos += uint32_t(1 + j);
                g.done = true;
                hit_stop = true;
                break;
            }
            g.out.push_back(dt);
            if (g.out.size() >= g.count) {
                g.tok = dt;
                g.pos += uint32_t(1 + j);
                g.done = true;
                hit_stop = true;
                break;
            }
        }
        if (!hit_stop) {
            g.pos += uint32_t(n_commit);
            if (ls.greedy || ls.sampled) {
                g.tok = tail_tok;
            } else {
                std::vector<float> hrow(hp.vocab_size);
                {
                    ScopedRank srl(*this, head_rank());
                    ck(cudaMemcpyAsync(hrow.data(),
                                       vlog_.as<float>() + size_t(seg.off + a) * size_t(hp.vocab_size),
                                       hrow.size() * sizeof(float), cudaMemcpyDeviceToHost, cur().stream));
                }
                synchronize();
                g.tok = pick_host_logits(st, hrow.data(), g.out, uint32_t(g.out.size()));
            }
            if (g.pos + 1 >= context_) {
                g.done = true;
            }
        }
        done[ls.out_idx] = g.done;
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
        stats[0] = g.steps;
        stats[1] = g.draft_proposed;
        stats[2] = g.draft_accepted;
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
