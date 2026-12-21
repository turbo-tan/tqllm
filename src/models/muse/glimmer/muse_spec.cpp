// Muse Glimmer generation, speculative decoding, and multi-slot batched verify (MuseEngine::forward_batched,
// spec_begin, spec_advance, spec_step, spec_finish, verify, and sampling helpers).
#include "muse_continuation.hpp"
#include "muse_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace tqllm {
namespace muse_detail {
namespace {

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

uint32_t MuseEngine::pick_host_logits(SlotState & st, const float * h_in, const std::vector<uint32_t> & recent) {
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
    return draw(top_dist(l16, i16, st.sp, recent), st.rng);
}

uint32_t MuseEngine::pick(const std::vector<uint32_t> & recent) {
    SlotState & st = sl();
    if (st.sp.temperature <= 0.0f && !st.sp.penalized()) {
        return read_greedy_amax();
    }
    std::vector<float> h(hp.vocab_size);
    {
        ScopedRank srl(*this, head_rank());
        ck(cudaMemcpyAsync(h.data(), logits_.p, h.size() * sizeof(float), cudaMemcpyDeviceToHost, cur().stream));
    }
    synchronize();
    return pick_host_logits(st, h.data(), recent);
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
    st.sp.seed = seed;
    st.rng.seed(seed ? seed : std::random_device{}());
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
    if (swa_ring_ > 0 || !st.mm_pending.empty() || drafter_) {
        return 0;
    }
    size_t i = 0;
    while (i < st.cached.size() && i + 1 < p.size() && st.cached[i] == p[i]) {
        ++i;
    }
    return uint32_t(i);
}

void MuseEngine::spec_begin(const std::vector<uint32_t> & prompt, uint32_t count, int) {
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
    } else {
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
    if (drafter_ && !fixed_drafts_ && max_drafts_ == Dflash2WidthPolicy::kWide) {
        st.width_policy.begin(int(prompt.size()));
    }
    st.gen.tok = pick({});
    st.gen.t1 = std::chrono::steady_clock::now();
    st.gen.prefill_us = uint64_t(std::chrono::duration<double, std::micro>(st.gen.t1 - t0).count());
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
    struct FastGreedyGuard {
        bool & flag;
        explicit FastGreedyGuard(bool & f, bool on) : flag(f) { flag = on; }
        ~FastGreedyGuard() { flag = false; }
    } fgg(fast_greedy_head_, st.sp.temperature <= 0.0f && !st.sp.penalized());
    if (drafter_ && max_drafts_ > 0 && st.sp.temperature <= 0.0f && !st.sp.penalized()) {
        const uint32_t remain_ctx = (context_ > g.pos + 1u) ? (context_ - g.pos - 1u) : 0u;
        const uint32_t remain_cnt = (g.count > g.out.size()) ? uint32_t(g.count - g.out.size()) : 0u;
        const bool use_policy = !fixed_drafts_ && (max_drafts_ == Dflash2WidthPolicy::kWide);
        const int policy_w = use_policy ? st.width_policy.choose() : max_drafts_;
        const int want = (remain_cnt <= 1u)
            ? 0
            : std::min<int>({policy_w, max_drafts_, drafter_->block() - 1, int(remain_ctx) - 1});
        if (want > 0) {
            const auto step_t0 = std::chrono::steady_clock::now();
            std::vector<uint32_t> drafts;
            uint32_t next[kMaxVerifyN]{};
            const bool can_chain_dev = (slots_ == 1) && drafter_->can_draft_async() &&
                                       (devs_.size() == 1 || tp_mode_);
            if (can_chain_dev) {
                {
                    ScopedRank srl(*this, drafter_rank());
                    drafter_->select_sequence(cur_slot_);
                    uint32_t * dst0 = tp_mode_ ? devs_[0].tp_tokens.as<uint32_t>() : tokens_.as<uint32_t>();
                    drafter_->draft_async(g.tok, g.pos, want, dst0, nullptr, h_dfl_tok_, dfl_embed(), dfl_head(),
                                          d_dfl_tok_map_, nullptr);
                }
                verify_dev(1 + want, g.pos, h_dfl_tok_, g.tok, next);
                drafts.assign(h_dfl_tok_, h_dfl_tok_ + want);
            } else {
                {
                    ScopedRank srl(*this, drafter_rank());
                    drafter_->select_sequence(cur_slot_);
                    drafts = drafter_->draft(g.tok, g.pos, want, dfl_embed(), dfl_head());
                }
                if (!drafts.empty()) {
                    std::vector<uint32_t> block;
                    block.reserve(1 + drafts.size());
                    block.push_back(g.tok);
                    block.insert(block.end(), drafts.begin(), drafts.end());
                    verify(block.data(), int(block.size()), g.pos, next);
                }
            }
            if (!drafts.empty()) {
                int a = 0;
                while (a < int(drafts.size()) && next[a] == drafts[a]) {
                    ++a;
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
                g.tok = next[a];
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
    g.tok = pick(g.out);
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
        const bool greedy = (st.sp.temperature <= 0.0f && !st.sp.penalized());
        int want = 0;
        if (drafter_ && max_drafts_ > 0 && greedy) {
            const uint32_t remain_ctx = (context_ > g.pos + 1u) ? (context_ - g.pos - 1u) : 0u;
            const uint32_t remain_cnt = (g.count > g.out.size()) ? uint32_t(g.count - g.out.size()) : 0u;
            want = std::min<int>({max_drafts_, drafter_->block() - 1,
                                  int(std::min(remain_ctx, remain_cnt)) - 1});
            if (want < 0) want = 0;
        }
        live.push_back({i, s, want, greedy, {}});
    }

    if (live.empty()) return;

    if (live.size() >= 5u) {
        const int batch_want_cap = std::max(3, 64 / int(live.size()) - 1);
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
    for (const auto & ls : live) {
        if (!ls.greedy) all_greedy = false;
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
        while (a < int(ls.drafts.size()) && seg_next[a] == ls.drafts[size_t(a)]) {
            ++a;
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
            if (ls.greedy) {
                g.tok = seg_next[a];
            } else {
                std::vector<float> hrow(hp.vocab_size);
                {
                    ScopedRank srl(*this, head_rank());
                    ck(cudaMemcpyAsync(hrow.data(),
                                       vlog_.as<float>() + size_t(seg.off + a) * size_t(hp.vocab_size),
                                       hrow.size() * sizeof(float), cudaMemcpyDeviceToHost, cur().stream));
                }
                synchronize();
                g.tok = pick_host_logits(st, hrow.data(), g.out);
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

void MuseEngine::verify_dev(int n, uint32_t pos, const uint32_t * h_drafts, uint32_t anchor, uint32_t * next) {
    if (n <= 0 || n > kMaxVerifyN) {
        throw std::invalid_argument("muse: verify_dev requires 1..16 tokens");
    }
    SlotState & st = sl();
    forward(nullptr, n, pos, true, true);
    if (d_verify_amax_map_ && (tp_mode_ || fast_greedy_head_)) {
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
    if (st.cached.size() > pos) {
        st.cached.resize(pos);
    }
    if (st.cached.size() == pos) {
        st.cached.push_back(anchor);
        if (n > 1) {
            st.cached.insert(st.cached.end(), h_drafts, h_drafts + (n - 1));
        }
    }
    if (next) {
        std::memcpy(next, h_verify_amax_, size_t(n) * sizeof(uint32_t));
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
    {
        ScopedRank srl(*this, head_rank());
        ck(cudaMemcpyAsync(h_verify_amax_, verify_amax_.p, size_t(n) * sizeof(uint32_t),
                           cudaMemcpyDeviceToHost, cur().stream));
    }
    synchronize();
    if (next) {
        std::memcpy(next, h_verify_amax_, size_t(n) * sizeof(uint32_t));
    }
}

}  // namespace muse_detail
}  // namespace tqllm
