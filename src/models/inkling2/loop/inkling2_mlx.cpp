#include "inkling2_mlx.hpp"
#include "inkling2_mlx_ops.hpp"
#include "hf_folder.hpp"
#include "safetensors.hpp"
#include "mlx_floatx.hpp"
#include "mlx_kv.hpp"
#include "inkling2_mlx_draft.hpp"
#include "inkling2_rows.hpp"
#include "inkling2_nax.hpp"
#include "inkling2_nax_prefill.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <sys/sysctl.h>

namespace tqllm::mlx_backend {
namespace mx = mlx::core;
namespace {
mx::array f32(const mx::array& x) { return mx::astype(x, mx::float32); }
mx::array bf16(const mx::array& x) { return mx::astype(x, mx::bfloat16); }
// RMSNorm (eps 1e-6, F32 math) as one kernel from any input dtype: F32 out, or BF16 with norm_bf16
mx::array norm(const mx::array& x, const std::optional<mx::array>& w = std::nullopt) { return inkling2_norm(x, w, mx::float32); }
mx::array norm_bf16(const mx::array& x, const std::optional<mx::array>& w = std::nullopt) { return inkling2_norm(x, w, mx::bfloat16); }
mx::array linear(const mx::array& x, const mx::array& w) {
    return mx::matmul(mx::astype(x, w.dtype()), mx::swapaxes(w, -1, -2));
}
mx::array row(const mx::array& x, int at, int axis = 0) {
    // A strided view (slice + squeeze), not a gather kernel.
    if (axis < 0) axis += x.ndim();
    mx::Shape start(x.ndim(), 0), stop = x.shape();
    start[axis] = at; stop[axis] = at + 1;
    return mx::squeeze(mx::slice(x, start, stop), axis);
}
// Depth attention (block attention residuals): the finished blocks and the normalised partial, mixed per query.
mx::array depth(const std::vector<mx::array>& blocks, const mx::array& partial, const mx::array& query) {
    return inkling2_depth(blocks, partial, query).first;  // one fused kernel (inkling2_mlx_ops.hpp)
}
mx::array clip(const mx::array& in, float limit, const std::optional<mx::array>& scale = std::nullopt,
               const std::optional<mx::array>& row_scale = std::nullopt, bool out_hnd = false) {
    return inkling2_clip(in, limit, scale, row_scale, out_hnd);
}
mx::array read_tensor(const SafeTensor& t) {
    mx::Shape shape;
    for (auto d : t.shape) {
        if (!d || d > uint64_t(std::numeric_limits<int>::max())) throw std::runtime_error("inkling2 MLX tensor shape");
        shape.push_back(int(d));
    }
    if (t.bytes > uint64_t(std::numeric_limits<int>::max())) throw std::runtime_error("inkling2 MLX tensor too large");
    auto bytes = safetensors_read(t);
    mx::array raw(reinterpret_cast<const uint8_t*>(bytes.data()), {int(bytes.size())}, mx::uint8);
    if (t.dtype == "BF16") return mx::reshape(mx::view(raw, mx::bfloat16), shape);
    if (t.dtype == "F32") return mx::reshape(mx::view(raw, mx::float32), shape);
    if (t.dtype == "U8" || t.dtype == "F8_E4M3" || t.dtype == "F8_E4M3FN") return mx::reshape(raw, shape);
    throw std::runtime_error("inkling2 MLX tensor dtype " + t.dtype);
}
struct Visit {
    MlxKvCache kv;
    std::array<std::optional<mx::array>, 4> conv;  // k, v, attention out, mlp out: [3, C] F32 history
    // During a verify block: each convolution's history before the block and its input rows, for commit()'s rollback.
    std::array<std::optional<mx::array>, 4> before, input;
    Visit(int context, int window) : kv(context, window, false) {}
};
}  // namespace

struct Inkling2Mlx::Impl {
    int D, L, H, G, HD, DR, I, E, topk, window, extent, core0, core1, passes, V, context, length = 0;
    float qclip, rclip, logfloor, logalpha, route_scale, gate_cap, up_cap, logit_cap;
    std::map<std::string, mx::array> weights;
    std::vector<std::array<FloatxExperts, 2>> experts;
    bool use_nax = false;
    std::vector<std::array<std::optional<NaxNvfp4Experts>, 2>> nax_nvfp4;
    std::vector<std::array<std::optional<NaxMxfp8Experts>, 2>> nax_mxfp8;
    std::map<std::string, NaxAffine4> nax_q4;
    std::map<std::string, NaxAffine6> nax_q6;
    std::map<std::string, NaxAffine8> nax_q8;
    std::vector<std::optional<NaxAffine4>> nax_wq_gate4;
    std::vector<std::optional<NaxAffine4>> nax_wq_gate_kv4;
    std::vector<std::optional<NaxAffine6>> nax_wq_gate6;
    std::vector<std::optional<NaxAffine8>> nax_wq_gate8;
    std::vector<std::optional<NaxBf16>> nax_wr_bf16;
    std::vector<std::optional<NaxBf16>> nax_wo_bf16;
    std::vector<std::optional<NaxBf16>> nax_wq_all_bf16;
    std::vector<std::optional<NaxBf16>> nax_wq_gate_wr_bf16;
    std::vector<std::optional<NaxBf16>> nax_wq_gate_wr_sink_bf16;
    std::vector<std::optional<NaxBf16>> nax_wk_bf16;
    std::vector<std::optional<NaxBf16>> nax_wv_bf16;
    std::optional<NaxAffine6> nax_head6;
    std::optional<NaxAffine4> nax_draft_head4;
    std::vector<mx::array> rel_proj_t;
    std::vector<std::array<mx::array, 4>> conv_taps;  // k, v, attn, mlp pre-shaped [C, 4] F32
    std::map<std::string, mx::array> ctrl_fg;
    std::vector<Visit> visits;
    std::vector<bool> full;
    std::vector<mx::array> message_queries;
    std::array<double,5>* phase_ms=nullptr;
    bool lazy=false, verifying=false;

    // --exact off: the big projections (q, k, v, output, output gate) and the LM head as 8-bit affine weights (group
    // 64; greedy tokens still come from the BF16 head, see head_approx); the sinks, relative bias, conv projections,
    // controllers and router stay BF16. Not exact against the
    // reference: gated by KLD / PPL against BF16 (0.00267 / 5.671 vs 0.00241 / 5.667; 4-bit fails at 0.018).
    // --dense-bits 4: the same projections and the LM head in 4 bits (group 64), greedy tokens from the 4-bit head (no
    // BF16 bound): the precision of MTPLX's Bare-Speed pack, faster decode for a larger KLD.
    static constexpr int kQ8Group = 64;
    int qbits = 8;
    std::map<std::string, std::vector<mx::array>> q8;
    // Exact greedy decode: a 6-bit copy of the BF16 LM head (group 64, F32 scales, so the scores are F32) with each
    // row's error bound; greedy steps and verify blocks score all rows with it and recompute in BF16 only the rows that
    // can still win (inkling2_head_select): 0.35 GB read a token in place of 0.92 GB, about 2 rows recomputed. The full
    // head stays for forward()'s logits. (8-bit: ~1 row recomputed but 0.46 GB; 4-bit: some tokens recompute most rows.)
    static constexpr int kHeadBits = 6, kHeadGroup = 64;
    std::vector<mx::array> head_approx;
    std::optional<mx::array> head_bound, head_input;
    Impl(const std::string& path, int ctx, bool exact, int dense_bits) : context(ctx), qbits(dense_bits) {
        if (qbits != 8 && qbits != 6 && qbits != 4) throw std::invalid_argument("inkling2 MLX dense bits must be 8, 6, or 4");
        mx::set_default_device(mx::Device::gpu);
        mx::set_cache_limit(size_t(512)*1024*1024);
        HfFolder folder(path);
        if (folder.architecture() != "Inkling2LoopForConditionalGeneration") throw std::runtime_error("not an Inkling2 loop checkpoint");
        auto n = [&](const char* key) { return int(folder.num(key)); };
        D = n("hidden_size"); L = n("num_hidden_layers"); H = n("num_attention_heads"); G = n("num_key_value_heads");
        HD = n("head_dim"); DR = n("d_rel"); I = n("intermediate_size"); E = n("n_routed_experts");
        topk = n("num_experts_per_tok"); window = n("sliding_window_size"); extent = n("rel_extent"); V = n("unpadded_vocab_size");
        const auto* loop = folder.section("loop_config");
        if (!loop) throw std::runtime_error("inkling2 MLX missing loop config");
        auto ln = [&](const char* key) { auto* v = loop->get(key); if (!v) throw std::runtime_error(key); return int(v->num); };
        core0 = ln("core_start"); core1 = ln("core_end"); passes = ln("num_passes");
        qclip = float(folder.num("qk_l2_clip_threshold")); rclip = float(folder.num("rel_l2_clip_threshold"));
        logfloor = float(folder.num("log_scaling_n_floor")); logalpha = float(folder.num("log_scaling_alpha"));
        route_scale = float(folder.num("route_scale")); gate_cap = float(folder.num("mlp_gate_softcap"));
        up_cap = float(folder.num("mlp_up_softcap")); logit_cap = float(folder.num("final_logit_softcapping"));
        if (D != 2304 || L != 24 || H != 24 || G != 8 || HD != 128 || DR != 16 || I != 1152 || E != 128 || topk != 8 ||
            core0 != 6 || core1 != 18 || passes != 3 || n("sconv_kernel_size") != 4 ||
            n("n_layers_per_attn_res_block") != 6 || folder.num("rms_norm_eps") != 1e-6 || context <= 0)
            throw std::runtime_error("unsupported Inkling2 MLX shape/configuration");
        const auto index = safetensors_index(path);
        size_t bytes = 0;
        for (const auto& [name, tensor] : index) {
            if (name.rfind("model.llm.", 0) != 0) continue;
            auto array = read_tensor(tensor);
            mx::eval(array);
            bytes += tensor.bytes;
            weights.emplace(name.substr(10), std::move(array));
        }
        // Norm weights, clip scales and static convolution taps are only ever used in F32: convert once.
        for (auto& [name, value] : weights) {
            auto ends = [&](const std::string& tail) {
                return name.size() >= tail.size() && name.compare(name.size()-tail.size(), tail.size(), tail) == 0;
            };
            if (ends("norm.weight") || ends("_clip.scale") || ends("sconv.weight") || ends("sconv.static_w"))
                value = f32(value);
        }
        for (int l = 0; l < L; ++l) {
            const auto p = prefix(l);
            full.push_back(weights.count(p + "attn_norm.weight") == 0);
            experts.push_back({expert(p + "mlp.experts.w13_weight"), expert(p + "mlp.experts.w2_weight")});
            auto rpt = mx::contiguous(mx::transpose(w(p + "attn.rel_logits_proj.proj")));
            mx::eval(rpt);
            rel_proj_t.push_back(std::move(rpt));
            auto kt = mx::contiguous(full[l] ? mx::transpose(w(p + "attn.k_sconv.static_w")) : mx::reshape(w(p + "attn.k_sconv.weight"), {G * HD, 4}));
            auto vt = mx::contiguous(full[l] ? mx::transpose(w(p + "attn.v_sconv.static_w")) : mx::reshape(w(p + "attn.v_sconv.weight"), {G * HD, 4}));
            auto at = mx::contiguous(mx::reshape(w(p + "attn_sconv.weight"), {D, 4}));
            auto mt = mx::contiguous(mx::reshape(w(p + "mlp_sconv.weight"), {D, 4}));
            mx::eval({kt, vt, at, mt});
            conv_taps.push_back({std::move(kt), std::move(vt), std::move(at), std::move(mt)});
            // The router outputs accumulate in F32 in the reference.
            weights.at(p + "mlp.gate.weight") = f32(w(p + "mlp.gate.weight"));
            if (l >= core0 && l < core1) {
                const int j = l - core0;
                message_queries.push_back(mx::stack({row(w("middle_cycle_cross_pass_queries"), 2*j),
                    row(w("middle_cycle_cross_pass_kv_queries"), 2*j), row(w("middle_cycle_cross_pass_kv_queries"), 2*j+1),
                    row(w("middle_cycle_cross_pass_queries"), 2*j+1)},0));
                for (const char* c : {"attn", "k", "v", "mlp"}) {
                    for (const char* k : {"forget_weight", "gain_weight"}) {
                        const auto name = p + "controllers." + c + "." + k;
                        if (exact) weights.at(name) = f32(w(name));
                    }
                    const auto cp = p + "controllers." + c + ".";
                    auto fg = mx::concatenate({w(cp + "forget_weight"), w(cp + "gain_weight")}, 0);
                    mx::eval(fg);
                    ctrl_fg.emplace(cp, std::move(fg));
                }
            }
        }
        if (!exact) {
            std::vector<std::string> names{"unembed.weight"};
            for (int l = 0; l < L; ++l)
                for (const char* m : {"attn.wq_du.weight", "attn.wk_dv.weight", "attn.wv_dv.weight", "attn.wo_ud.weight", "attn.gate_attn.weight"})
                    names.push_back(prefix(l) + m);
            for (const auto& name : names) {
                auto q = mx::quantize(w(name), kQ8Group, qbits);
                mx::eval(q);
                q8.emplace(name, std::move(q));
                // The BF16 LM head stays for the drafter's fold (built from it at enable_draft); the rest is replaced.
                if (name != "unembed.weight") weights.erase(name);
            }
        }
        use_nax = inkling2_m5_nax();
        if (exact || qbits >= 6) build_head_bound();  // --exact on and 6/8-bit: greedy tokens come from the BF16 head
        for (int l : schedule()) visits.emplace_back(context, full[l] ? 0 : window);
        for(const auto& [name,value]:weights) mx::eval(value);
        for(const auto& q:message_queries) mx::eval(q);
        for(const auto& layer:experts) for(const auto& e:layer) {
            mx::eval({e.codes,e.scales});if(e.global) mx::eval(*e.global);
        }
        if (!exact && qbits == 4) {
            // Quantize the 4 epilogue MXFP8 expert layers (20..23) to NVFP4 (matching layers 0..19):
            // outer scale stores real_scale * 2688.0f (matching FloatxExperts / pack_nvfp4_nax contract).
            for (int l = 0; l < L; ++l) {
                for (int j = 0; j < 2; ++j) {
                    auto& e = experts[size_t(l)][size_t(j)];
                    if (e.bits != 8) continue;
                    const int E = e.codes.shape(0), O = e.codes.shape(1);
                    std::vector<mx::array> cs, ss, gs;
                    for (int e0 = 0; e0 < E; e0 += 32) {
                        const int e1 = std::min(E, e0 + 32);
                        auto c_sl = mx::slice(e.codes, {e0, 0, 0}, {e1, O, e.codes.shape(2)});
                        auto s_sl = mx::slice(e.scales, {e0, 0, 0}, {e1, O, e.scales.shape(2)});
                        auto w_f = inkling2_dequant_mxfp8_f32(c_sl, s_sl);
                        auto amax = mx::maximum(mx::max(mx::abs(w_f), {1, 2}), mx::array(1e-6f));
                        auto g_e = mx::divide(amax, mx::array(448.f));
                        auto w_sc = mx::astype(mx::divide(w_f, mx::reshape(g_e, {e1 - e0, 1, 1})), mx::bfloat16);
                        auto q4 = mx::quantize(w_sc, 16, 4, "nvfp4");
                        auto outer_e = mx::multiply(g_e, mx::array(2688.f));
                        mx::eval({q4[0], q4[1], outer_e});
                        cs.push_back(q4[0]);
                        ss.push_back(q4[1]);
                        gs.push_back(outer_e);
                    }
                    auto all_c = mx::concatenate(cs, 0);
                    auto all_s = mx::concatenate(ss, 0);
                    auto all_g = mx::concatenate(gs, 0);
                    mx::eval({all_c, all_s, all_g});
                    e = FloatxExperts(mx::view(all_c, mx::uint8), all_s, all_g, 4);
                }
            }
        }
        if (use_nax) {
            nax_nvfp4.resize(size_t(L));
            nax_mxfp8.resize(size_t(L));
            for (int l = 0; l < L; ++l) {
                for (int j = 0; j < 2; ++j) {
                    const auto& e = experts[size_t(l)][size_t(j)];
                    if (e.bits == 4) nax_nvfp4[size_t(l)][size_t(j)] = pack_nvfp4_nax(e.codes, e.scales, *e.global);
                    else nax_mxfp8[size_t(l)][size_t(j)] = pack_mxfp8_nax(e.codes, e.scales);
                }
            }
            if (!exact) {
                for (const auto& [name, q] : q8) {
                    if (qbits == 4) nax_q4.emplace(name, pack_affine4_nax(q[0], q[1], q[2]));
                    else if (qbits == 6) nax_q6.emplace(name, pack_affine6_nax(q[0], q[1], q[2]));
                    else nax_q8.emplace(name, pack_affine8_nax(q[0], q[1], q[2]));
                }
                nax_wq_gate4.resize(size_t(L));
                nax_wq_gate_kv4.resize(size_t(L));
                nax_wq_gate6.resize(size_t(L));
                nax_wq_gate8.resize(size_t(L));
                nax_wr_bf16.resize(size_t(L));
                for (int l = 0; l < L; ++l) {
                    const auto p = prefix(l) + "attn.";
                    nax_wr_bf16[size_t(l)] = pack_bf16_nax(w(p + "wr_du.weight"));
                    const auto& q_w = q8.at(p + "wq_du.weight");
                    const auto& g_w = q8.at(p + "gate_attn.weight");
                    auto cc = mx::concatenate({q_w[0], g_w[0]}, 0);
                    auto cs = mx::concatenate({q_w[1], g_w[1]}, 0);
                    auto cb = mx::concatenate({q_w[2], g_w[2]}, 0);
                    if (qbits == 4) {
                        nax_wq_gate4[size_t(l)] = pack_affine4_nax(cc, cs, cb);
                        const auto& k_w = q8.at(p + "wk_dv.weight");
                        const auto& v_w = q8.at(p + "wv_dv.weight");
                        auto c4 = mx::concatenate({q_w[0], g_w[0], k_w[0], v_w[0]}, 0);
                        auto s4 = mx::concatenate({q_w[1], g_w[1], k_w[1], v_w[1]}, 0);
                        auto b4 = mx::concatenate({q_w[2], g_w[2], k_w[2], v_w[2]}, 0);
                        nax_wq_gate_kv4[size_t(l)] = pack_affine4_nax(c4, s4, b4);
                    } else if (qbits == 6) {
                        nax_wq_gate6[size_t(l)] = pack_affine6_nax(cc, cs, cb);
                    } else {
                        nax_wq_gate8[size_t(l)] = pack_affine8_nax(cc, cs, cb);
                    }
                }
            } else {
                nax_wo_bf16.resize(size_t(L));
                nax_wq_all_bf16.resize(size_t(L));
                nax_wq_gate_wr_bf16.resize(size_t(L));
                nax_wq_gate_wr_sink_bf16.resize(size_t(L));
                nax_wk_bf16.resize(size_t(L));
                nax_wv_bf16.resize(size_t(L));
                for (int l = 0; l < L; ++l) {
                    const auto p = prefix(l) + "attn.";
                    nax_wo_bf16[size_t(l)] = pack_bf16_nax(w(p + "wo_ud.weight"));
                    const auto& wq = w(p + "wq_du.weight");
                    const auto& wg = w(p + "gate_attn.weight");
                    const auto& wr = w(p + "wr_du.weight");
                    const auto& wk = w(p + "wk_dv.weight");
                    const auto& wv = w(p + "wv_dv.weight");
                    const auto& ws = w(p + "attn_sink_proj.weight");
                    if (!full[size_t(l)]) {
                        auto packed = pack_bf16_nax(mx::concatenate({wq, wg, wr, wk, wv, ws}, 0));
                        const int qgr = 2 * H * HD + H * DR;
                        const int kn = G * HD;
                        nax_wq_gate_wr_bf16[size_t(l)] = packed.slice_rows(0, qgr);
                        nax_wk_bf16[size_t(l)] = packed.slice_rows(qgr, kn);
                        nax_wv_bf16[size_t(l)] = packed.slice_rows(qgr + kn, kn);
                        nax_wq_all_bf16[size_t(l)] = std::move(packed);
                    } else {
                        nax_wq_gate_wr_sink_bf16[size_t(l)] = pack_bf16_nax(mx::concatenate({wq, wg, wr, ws}, 0));
                        nax_wk_bf16[size_t(l)] = pack_bf16_nax(wk);
                        nax_wv_bf16[size_t(l)] = pack_bf16_nax(wv);
                    }
                }
            }
        }
        std::fprintf(stderr, "inkling2 MLX: original NVFP4/MXFP8%s, %zu text bytes, %zu independent visits\n",
                     use_nax ? " + M5 NAX" : "", bytes, visits.size());
    }
    // bound_r = |w_r - q_r| (1 + 1e-4) + 3e-4 |w_r|: the 6-bit row error norm, then a worst-case allowance for F32
    // accumulation over D terms in both dot products (D x 2^-24 x 2 < 3e-4), so |x . w_r - x . q_r| <= |x| bound_r.
    void build_head_bound() {
        const auto& head = w("unembed.weight");
        if (head.dtype() != mx::bfloat16 || head.shape(1) % 256) return;
        const int rows = head.shape(0), chunk = 16384;
        std::array<std::vector<mx::array>, 3> parts;
        std::vector<mx::array> bounds;
        for (int r0 = 0; r0 < rows; r0 += chunk) {
            auto wf = f32(mx::slice(head, {r0, 0}, {std::min(rows, r0 + chunk), D}));
            auto q = mx::quantize(wf, kHeadGroup, kHeadBits);
            auto s_use = use_nax ? mx::astype(q[1], mx::float16) : q[1];
            auto b_use = use_nax ? mx::astype(q[2], mx::float16) : q[2];
            auto w_hat = f32(use_nax ? mx::astype(mx::dequantize(q[0], s_use, b_use, kHeadGroup, kHeadBits), mx::float16)
                                     : mx::dequantize(q[0], s_use, b_use, kHeadGroup, kHeadBits));
            auto error = mx::subtract(wf, w_hat);
            const float rel_allow = use_nax ? 1.5e-3f : 3e-4f;
            auto b = mx::add(mx::multiply(mx::sqrt(mx::sum(mx::square(error), -1)), mx::array(1.0f + 2e-4f)),
                             mx::multiply(mx::sqrt(mx::sum(mx::square(wf), -1)), mx::array(rel_allow)));
            mx::eval({q[0], s_use, b_use, b});
            parts[0].push_back(q[0]);
            parts[1].push_back(s_use);
            parts[2].push_back(b_use);
            bounds.push_back(b);
        }
        if (use_nax) {
            auto c = mx::concatenate(parts[0], 0);
            auto s = mx::concatenate(parts[1], 0);
            auto b = mx::concatenate(parts[2], 0);
            nax_head6 = pack_affine6_nax(c, s, b);
        } else {
            for (auto& p : parts) { head_approx.push_back(mx::concatenate(p, 0)); mx::eval(head_approx.back()); }
        }
        head_bound = mx::concatenate(bounds, 0);
        mx::eval(*head_bound);
    }
    // The BF16 head's greedy token for each row of x [n, D]: [n] uint32 (see head_approx).
    mx::array head_argmax(const mx::array& x) const {
        if (nax_head6 && x.ndim() == 2 && x.shape(0) <= rows_max())
            return inkling2_nax_head6_argmax(x, w("unembed.weight"), *nax_head6, *head_bound, V, logit_cap);
        auto xf = f32(x);
        auto approx = mx::quantized_matmul(xf, head_approx[0], head_approx[1], head_approx[2], true, kHeadGroup, kHeadBits);
        auto best = mx::argmax(mx::slice(approx, {0, 0}, {approx.shape(0), V}), -1);
        auto norm = mx::sqrt(mx::sum(mx::square(xf), -1));
        return mx::argmax(inkling2_head_select(x, w("unembed.weight"), approx, *head_bound, norm, best, V, logit_cap), -1);
    }
    static std::string prefix(int layer) { return "layers." + std::to_string(layer) + "."; }
    const mx::array& w(const std::string& name) const { return weights.at(name); }
    std::vector<int> schedule() const {
        std::vector<int> layers;
        for (int l=0; l<core0; ++l) layers.push_back(l);
        for (int pass=0; pass<passes; ++pass) for (int l=core0; l<core1; ++l) layers.push_back(l);
        for (int l=core1; l<L; ++l) layers.push_back(l);
        return layers;
    }
    FloatxExperts expert(const std::string& name) const {
        const bool nv = weights.count(name + "_amax") != 0;
        std::optional<mx::array> global;
        if (nv) global = mx::divide(mx::multiply(w(name + "_amax"), mx::array(2688.f)), w(name + "_outer_scale_denominator"));
        return FloatxExperts(w(name), w(name + "_scale"), global, nv ? 4 : 8);
    }
    // A decode step or a verify block (1..8 rows) runs the row-invariant products (inkling2_rows.hpp), so a verify
    // row equals its decode step bit for bit; prompt chunks keep MLX's matmul.
    int rows_max() const { return use_nax ? 16 : 8; }
    mx::array project(const mx::array& x, const std::string& name) const {
        const auto it = q8.find(name);
        const bool few = x.ndim() == 2 && x.shape(0) <= rows_max();
        if (it == q8.end()) return few ? inkling2_rows_linear(x, w(name)) : linear(x, w(name));
        if (few && use_nax) {
            if (qbits == 4) {
                auto ni = nax_q4.find(name);
                if (ni != nax_q4.end()) return inkling2_nax_affine4(x, ni->second);
            } else if (qbits == 6) {
                auto ni = nax_q6.find(name);
                if (ni != nax_q6.end()) return inkling2_nax_affine6(x, ni->second);
            } else {
                auto ni = nax_q8.find(name);
                if (ni != nax_q8.end()) return inkling2_nax_affine8(x, ni->second);
            }
        }
        const auto& q = it->second;
        if (few) return inkling2_rows_affine(bf16(x), q[0], q[1], q[2], kQ8Group, qbits);
        return mx::quantized_matmul(bf16(x), q[0], q[1], q[2], true, kQ8Group, qbits);
    }
    mx::array gate(const mx::array& h, const mx::array& message, const std::string& p) const {
        auto both = mx::concatenate({norm(h), norm(message)}, -1);
        auto low = f32(project(both, p + "down_weight"));
        auto forget = mx::tanh(project(low, p + "forget_weight"));
        auto gain = mx::tanh(project(low, p + "gain_weight"));
        return mx::add(mx::multiply(mx::subtract(mx::array(1.f), forget), f32(h)), mx::multiply(gain, message));
    }
    // The gate followed by its RMSNorm, BF16 out. Prompt chunks: the inputs normalised straight to BF16 (the down
    // product reads them in BF16 anyway), forget and gain as one product, merge and norm in one kernel
    // (inkling2_gate_merge); a few rows keep gate() and norm_bf16.
    mx::array gate_normed(const mx::array& h, const mx::array& message, const std::string& p, const mx::array& weight) const {
        if (h.shape(0) <= rows_max() && w(p + "down_weight").dtype() == mx::bfloat16) {
            const auto it = ctrl_fg.find(p);
            if (it != ctrl_fg.end() && w(p + "down_weight").shape(0) == 64) {
                auto low = inkling2_ctrl_down(h, message, w(p + "down_weight"));
                auto fg = inkling2_ctrl_fg(low, it->second);
                return inkling2_gate_merge(fg, h, message, weight);
            }
            return norm_bf16(gate(h, message, p), weight);
        }
        if (h.shape(0) <= rows_max() || w(p + "down_weight").dtype() != mx::bfloat16) return norm_bf16(gate(h, message, p), weight);
        auto low = f32(project(mx::concatenate({norm_bf16(h), norm_bf16(message)}, -1), p + "down_weight"));
        auto fg = linear(low, ctrl_fg.at(p));
        return inkling2_gate_merge(fg, h, message, weight);
    }
    // Pure causal convolution over [3 history rows; input]; returns (output, next history).
    // dynamic: the input's projection through <p>.weight_proj ([n, 4*G]) for the dynamic-tap (full attention) form.
    std::pair<mx::array, mx::array> convolution(const mx::array& input, const std::string& p, const mx::array& old,
                          const std::optional<mx::array>& dynamic = std::nullopt) const {
        const int n = input.shape(0), c = input.shape(1);
        if (!dynamic) {
            auto taps=mx::reshape(f32(w(p+".weight")),{c,4});
            auto r = inkling2_conv(input, std::nullopt, std::nullopt, old, taps);  // one kernel
            return {r[0], r[1]};
        }
        auto x = f32(input);
        auto values = mx::concatenate({old, x},0);
        auto dyn = mx::reshape(f32(*dynamic), {n, G, 1, 4});
        const auto stat = mx::reshape(mx::transpose(f32(w(p + ".static_w"))), {G, HD, 4});
        auto taps = mx::add(stat, dyn);
        std::optional<mx::array> sum;
        for (int lag=0; lag<4; ++lag) {
            auto v = mx::reshape(mx::slice(values, {3-lag, 0}, {3-lag+n, c}), {n, G, HD});
            auto term = mx::reshape(mx::multiply(v, row(taps, lag, 3)), {n, c});
            sum = sum ? mx::add(*sum, term) : term;
        }
        return {bf16(mx::divide(mx::add(*sum, x), mx::array(3.f))), mx::slice(values, {n, 0}, {n+3, c})};
    }
    mx::array state_or_zeros(const std::optional<mx::array>& state, int c) const {
        return state.value_or(mx::zeros({3, c}, mx::float32));
    }
    struct TreeSpec {
        mx::array depths;    // [n] int32
        mx::array anc_node;  // [n, 8] int32
        mx::array conv_p;    // [n, 3] int32
    };
    // A visit is three pure pieces around the KV-cache attention. Decode compiles each piece per layer;
    // prefill calls them directly. Inputs and outputs are flat array lists (mx::compile's contract).
    //   pre:  [h, position, conv_k, conv_v, (depths, conv_p if tree), (bank_block, bank_partial if messaged), blocks...]
    //      -> [incoming, query, keys, values, bias, gate, conv_k, conv_v, k_in, v_in, sinks, (message)]
    //   post: [attention, gate, h, conv_attn, (conv_p if tree)] -> [residual, conv_attn, attn_in]
    //   mlp:  [residual, conv_mlp, (conv_p if tree), (message if messaged), blocks...] -> [result, conv_mlp, mlp_in]
    // (*_in: the convolution inputs, kept for a verify block's rollback.)
    // bias [n, H, extent]: the relative bias by distance; sinks [n, H]: the sink logits (see inkling2_mask).
    std::vector<mx::array> pre(int l, bool messaged, bool is_tree, const std::vector<mx::array>& in) const {
        const auto p = prefix(l);
        const auto& h = in[0];
        int idx = 4;
        std::optional<mx::array> tree_depths, conv_p;
        if (is_tree) { tree_depths = in[idx++]; conv_p = in[idx++]; }
        std::optional<mx::array> message;
        if (messaged) { message = depth({in[idx]}, in[idx + 1], message_queries[l-core0]); idx += 2; }
        std::vector<mx::array> blocks(in.begin() + idx, in.end());
        // A sliding layer without a message feeds q, k and v the same normalised row.
        const bool shared = !full[l] && !message;
        const char* names[3] = {"q", "k", "v"};
        const char* controls[3] = {"attn", "k", "v"};
        auto input_norm = [&](int j) { return w(p+(full[l] ? std::string(names[j])+"_input_norm.weight" : "attn_norm.weight")); };
        std::optional<mx::array> incoming, a, ready;
        if (l) {
            const auto& query = w("attn_res.attn_queries." + std::to_string(l-1));
            std::vector<mx::array> weights_;  // without a message, the depth kernel also writes the normalised inputs
            if (!message) for (int j = 0; j < int(mx::reshape(query, {-1, D}).shape(0)); ++j) weights_.push_back(input_norm(full[l] ? j : 0));
            auto r = inkling2_depth_normed(blocks, h, query, weights_);
            a = r[0]; incoming = r[1];
            if (!message) ready = r[2];
        } else {
            incoming = norm(h); a = mx::expand_dims(f32(h), 1);
        }
        std::vector<mx::array> inputs;
        for (int j=0; j<(shared ? 1 : 3); ++j) {
            const int at = full[l] ? j : 0;
            if (ready) { inputs.push_back(row(*ready, at, 1)); continue; }
            inputs.push_back(row(*a, at, 1));
            inputs[j] = message ? gate_normed(inputs[j], row(*message,j,1), p+"controllers."+controls[j]+".", input_norm(j))
                                : norm_bf16(inputs[j], input_norm(j));
        }
        if (shared) { inputs.push_back(inputs[0]); inputs.push_back(inputs[0]); }
        const auto a_ = p + "attn.";
        const int n = h.shape(0);
        const int rmax = rows_max();
        std::vector<mx::array> qs;  // q, rel, sink, gate
        std::optional<mx::array> kr_opt, vr_opt;
        if (shared && use_nax && n <= rmax && !nax_wq_all_bf16.empty() && nax_wq_all_bf16[size_t(l)]) {
            auto all6 = inkling2_nax_bf16(inputs[0], *nax_wq_all_bf16[size_t(l)]);
            const int qn = H * HD, rn = H * DR, kn = G * HD, sn = H;
            qs.push_back(mx::slice(all6, {0, 0}, {n, qn}));
            qs.push_back(mx::slice(all6, {0, 2 * qn}, {n, 2 * qn + rn}));
            qs.push_back(mx::slice(all6, {0, 2 * qn + rn + 2 * kn}, {n, 2 * qn + rn + 2 * kn + sn}));
            qs.push_back(mx::slice(all6, {0, qn}, {n, 2 * qn}));
            kr_opt = mx::slice(all6, {0, 2 * qn + rn}, {n, 2 * qn + rn + kn});
            vr_opt = mx::slice(all6, {0, 2 * qn + rn + kn}, {n, 2 * qn + rn + 2 * kn});
        } else if (use_nax && n <= rmax && !nax_wq_gate_wr_sink_bf16.empty() && nax_wq_gate_wr_sink_bf16[size_t(l)]) {
            auto all4 = inkling2_nax_bf16(inputs[0], *nax_wq_gate_wr_sink_bf16[size_t(l)]);
            const int qn = H * HD, rn = H * DR, sn = H;
            qs.push_back(mx::slice(all4, {0, 0}, {n, qn}));
            qs.push_back(mx::slice(all4, {0, 2 * qn}, {n, 2 * qn + rn}));
            qs.push_back(mx::slice(all4, {0, 2 * qn + rn}, {n, 2 * qn + rn + sn}));
            qs.push_back(mx::slice(all4, {0, qn}, {n, 2 * qn}));
            kr_opt = inkling2_nax_bf16(inputs[1], *nax_wk_bf16[size_t(l)]);
            vr_opt = inkling2_nax_bf16(inputs[2], *nax_wv_bf16[size_t(l)]);
        } else if (use_nax && n <= rmax && !nax_wq_gate_wr_bf16.empty() && nax_wq_gate_wr_bf16[size_t(l)]) {
            auto all3 = inkling2_nax_bf16(inputs[0], *nax_wq_gate_wr_bf16[size_t(l)]);
            const int qn = H * HD, rn = H * DR;
            qs.push_back(mx::slice(all3, {0, 0}, {n, qn}));
            qs.push_back(mx::slice(all3, {0, 2 * qn}, {n, 2 * qn + rn}));
            qs.push_back(project(inputs[0], a_ + "attn_sink_proj.weight"));
            qs.push_back(mx::slice(all3, {0, qn}, {n, 2 * qn}));
            kr_opt = inkling2_nax_bf16(inputs[1], *nax_wk_bf16[size_t(l)]);
            vr_opt = inkling2_nax_bf16(inputs[2], *nax_wv_bf16[size_t(l)]);
        } else if (shared && use_nax && n <= rmax && !nax_wq_gate_kv4.empty() && nax_wq_gate_kv4[size_t(l)]) {
            auto all4 = inkling2_nax_affine4(inputs[0], *nax_wq_gate_kv4[size_t(l)]);
            const int qn = H * HD, kn = G * HD;
            qs.push_back(mx::slice(all4, {0, 0}, {n, qn}));
            qs.push_back(!nax_wr_bf16.empty() && nax_wr_bf16[size_t(l)] ? inkling2_nax_bf16(inputs[0], *nax_wr_bf16[size_t(l)])
                                                                        : project(inputs[0], a_ + "wr_du.weight"));
            qs.push_back(project(inputs[0], a_ + "attn_sink_proj.weight"));
            qs.push_back(mx::slice(all4, {0, qn}, {n, 2 * qn}));
            kr_opt = mx::slice(all4, {0, 2 * qn}, {n, 2 * qn + kn});
            vr_opt = mx::slice(all4, {0, 2 * qn + kn}, {n, 2 * qn + 2 * kn});
        } else if (use_nax && n <= rmax && (!nax_wq_gate4.empty() && nax_wq_gate4[size_t(l)])) {
            auto qg = inkling2_nax_affine4(inputs[0], *nax_wq_gate4[size_t(l)]);
            qs.push_back(mx::slice(qg, {0, 0}, {n, H * HD}));
            qs.push_back(!nax_wr_bf16.empty() && nax_wr_bf16[size_t(l)] ? inkling2_nax_bf16(inputs[0], *nax_wr_bf16[size_t(l)])
                                                                        : project(inputs[0], a_ + "wr_du.weight"));
            qs.push_back(project(inputs[0], a_ + "attn_sink_proj.weight"));
            qs.push_back(mx::slice(qg, {0, H * HD}, {n, 2 * H * HD}));
        } else if (use_nax && n <= rmax && (!nax_wq_gate6.empty() && nax_wq_gate6[size_t(l)])) {
            auto qg = inkling2_nax_affine6(inputs[0], *nax_wq_gate6[size_t(l)]);
            qs.push_back(mx::slice(qg, {0, 0}, {n, H * HD}));
            qs.push_back(!nax_wr_bf16.empty() && nax_wr_bf16[size_t(l)] ? inkling2_nax_bf16(inputs[0], *nax_wr_bf16[size_t(l)])
                                                                        : project(inputs[0], a_ + "wr_du.weight"));
            qs.push_back(project(inputs[0], a_ + "attn_sink_proj.weight"));
            qs.push_back(mx::slice(qg, {0, H * HD}, {n, 2 * H * HD}));
        } else if (use_nax && n <= rmax && (!nax_wq_gate8.empty() && nax_wq_gate8[size_t(l)])) {
            auto qg = inkling2_nax_affine8(inputs[0], *nax_wq_gate8[size_t(l)]);
            qs.push_back(mx::slice(qg, {0, 0}, {n, H * HD}));
            qs.push_back(!nax_wr_bf16.empty() && nax_wr_bf16[size_t(l)] ? inkling2_nax_bf16(inputs[0], *nax_wr_bf16[size_t(l)])
                                                                        : project(inputs[0], a_ + "wr_du.weight"));
            qs.push_back(project(inputs[0], a_ + "attn_sink_proj.weight"));
            qs.push_back(mx::slice(qg, {0, H * HD}, {n, 2 * H * HD}));
        } else {
            qs.push_back(project(inputs[0], a_ + "wq_du.weight"));
            qs.push_back(project(inputs[0], a_ + "wr_du.weight"));
            qs.push_back(project(inputs[0], a_ + "attn_sink_proj.weight"));
            qs.push_back(project(inputs[0], a_ + "gate_attn.weight"));
        }
        auto kr = kr_opt ? *kr_opt : project(inputs[1], a_ + "wk_dv.weight");
        auto vr = vr_opt ? *vr_opt : project(inputs[2], a_ + "wv_dv.weight");
        std::optional<mx::array> kdyn, vdyn;
        if (full[l]) { kdyn = project(inputs[1], a_ + "k_sconv.weight_proj"); vdyn = project(inputs[2], a_ + "v_sconv.weight_proj"); }
        // full layers: the log-position scale tau of each row, applied to the clipped q and rel by the clip kernel
        std::optional<mx::array> tau;
        if (full[l]) {
            auto offsets = tree_depths ? mx::astype(*tree_depths, mx::float32) : mx::arange(0, n, mx::float32);
            auto positions = mx::add(offsets, in[1]);
            tau = mx::add(mx::array(1.f), mx::multiply(mx::array(logalpha),
                mx::log(mx::maximum(mx::divide(mx::add(positions, mx::array(1.f)), mx::array(logfloor)), mx::array(1.f)))));
        }
        auto [query, rel] = inkling2_clip_qr(mx::reshape(qs[0], {n, H, HD}), qclip, w(a_ + "q_l2_clip.scale"),
                                             mx::reshape(qs[1], {n, H, DR}), rclip, w(a_ + "rel_l2_clip.scale"), tau);
        auto kvp = inkling2_kv_prep_pair(kr, in[2], conv_taps[size_t(l)][0], kdyn,
                                         vr, in[3], conv_taps[size_t(l)][1], vdyn, qclip, conv_p);
        mx::array keys = kvp[0], conv_k = kvp[1], vals = kvp[2], conv_v = kvp[3];
        // a decode step / verify block: attend() computes the bias in its row-invariant kernel from rel itself
        auto bias = [&] {
            if (n <= rmax) return rel;
            const auto& proj = w(a_ + "rel_logits_proj.proj");
            auto p = (!full[l] && window > 0 && proj.shape(0) > window)
                         ? mx::slice(proj, {0, 0}, {window, proj.shape(1)})
                         : proj;
            return linear(rel, mx::transpose(p));
        }();
        std::vector<mx::array> out{*incoming, query, keys, vals, bias, qs[3], conv_k, conv_v, kr, vr, qs[2]};
        if (message) out.push_back(*message);
        return out;
    }
    // Uncompiled: the KV cache grows every step, so these shapes change.
    mx::array attend(int l, Visit& visit, const mx::array& query, const mx::array& keys, const mx::array& vals,
                     const mx::array& bias, const mx::array& sinks, const TreeSpec* tree = nullptr) {
        const int n = query.shape(2), base = visit.kv.position();
        auto [kc, vc] = visit.kv.append(keys, vals);
        const int s = kc.shape(2) - 1, start = visit.kv.start();  // last row: zero sink key
        const float scale = 1.f / std::sqrt(float(HD));
        // Prompt chunks: the matrix-unit attention with the bias and mask in place, each 64-row block over only the keys
        // it can see (its sliding window or causal prefix), the cache read in place (inkling2_prompt_attention).
        if (n > rows_max()) {
            auto out = inkling2_prompt_attention(query, kc, vc, bias, sinks, base, start, s, full[l] ? 0 : window, scale);
            if (!verifying) visit.kv.retain_window();
            return out;
        }
        // a decode step or a verify block (bias holds rel here, see pre): keys by absolute position, so a block row
        // equals its decode step bit for bit (inkling2_rows_attention)
        auto out = inkling2_rows_attention(query, kc, vc, bias, rel_proj_t[size_t(l)], sinks, base, start, s,
                                           full[l] ? 0 : window, scale,
                                           tree ? std::optional<mx::array>(tree->depths) : std::nullopt,
                                           tree ? std::optional<mx::array>(tree->anc_node) : std::nullopt,
                                           true);
        if (!verifying) visit.kv.retain_window();  // a verify block trims in commit(), after a rollback
        return out;
    }
    std::vector<mx::array> post(int l, bool is_tree, const std::vector<mx::array>& in) const {
        const auto p = prefix(l);
        const auto& h = in[2];
        auto projected = [&] {
            if (use_nax && in[0].shape(2) <= rows_max()) {
                if (qbits == 8) {
                    auto ni = nax_q8.find(p + "attn.wo_ud.weight");
                    if (ni != nax_q8.end()) return inkling2_nax_affine8_gated(in[0], in[1], ni->second);
                } else if (qbits == 6) {
                    auto ni = nax_q6.find(p + "attn.wo_ud.weight");
                    if (ni != nax_q6.end()) return inkling2_nax_affine6_gated(in[0], in[1], ni->second);
                } else if (qbits == 4) {
                    auto ni = nax_q4.find(p + "attn.wo_ud.weight");
                    if (ni != nax_q4.end()) return inkling2_nax_affine4_gated(in[0], in[1], ni->second);
                }
            }
            auto out = inkling2_attn_gate(in[0], in[1]);
            return (use_nax && out.shape(0) <= rows_max() && !nax_wo_bf16.empty() && nax_wo_bf16[size_t(l)])
                       ? inkling2_nax_bf16(out, *nax_wo_bf16[size_t(l)])
                       : project(out, p + "attn.wo_ud.weight");
        }();
        std::optional<mx::array> conv_p;
        if (is_tree) conv_p = in[4];
        // the convolution with the residual add (none at a block's first layer), F32 out
        auto r = inkling2_conv(projected, std::nullopt, std::nullopt, in[3], conv_taps[size_t(l)][2],
                               l % 6 == 0 ? std::nullopt : std::optional<mx::array>(h), mx::float32, std::nullopt, conv_p);
        return {r[0], r[1], projected};
    }
    std::vector<mx::array> mlp(int l, bool messaged, bool is_tree, const std::vector<mx::array>& in) const {
        const auto p = prefix(l);
        int idx = 2;
        std::optional<mx::array> conv_p;
        if (is_tree) conv_p = in[idx++];
        std::optional<mx::array> msg;
        if (messaged) msg = in[idx++];
        std::vector<mx::array> blocks(in.begin() + idx, in.end());
        const auto& residual = in[0];
        const auto& query = w("attn_res.mlp_queries."+std::to_string(l));
        mx::array m = [&] {
            if (messaged) return gate_normed(row(depth(blocks,residual,query),0,1),row(*msg,3,1),p+"controllers.mlp.",w(p+"mlp_norm.weight"));
            const int Q = mx::reshape(query, {-1, D}).shape(0);  // the depth kernel writes the normalised row
            return row(inkling2_depth_normed(blocks,residual,query,std::vector<mx::array>(size_t(Q), w(p+"mlp_norm.weight")))[2],0,1);
        }();
        auto [experts, routes, restore] = moe(m,l);
        if (m.shape(0) > 8 && !conv_p) {
            auto combined = inkling2_moe_combine(experts, routes, restore);
            auto r = inkling2_conv(combined, std::nullopt, std::nullopt, in[1], conv_taps[size_t(l)][3], residual,
                                   mx::bfloat16, std::nullopt, conv_p);
            return {r[0], r[1], r[2]};
        }
        auto r = inkling2_conv(std::nullopt, experts, routes, in[1], conv_taps[size_t(l)][3], residual,
                               mx::bfloat16, restore, conv_p);  // the combine, the convolution and the residual add
        return {r[0], r[1], r[2]};
    }
    // The routed experts: {each token's K expert outputs [n, K, D], their route weights [n, K]}; the weighted sum is
    // done by the MLP convolution's kernel (inkling2_conv with the experts).
    // {expert outputs, route weights, restore}: outputs [n, K, D] in route order, or (restore given) the grouped rows
    // [n K, 1, D] with pair (t, k) at restore[t K + k], which the combine reads in place.
    std::tuple<mx::array, mx::array, std::optional<mx::array>> moe(const mx::array& x, int l) const {
        const auto p = prefix(l);
        const int n = x.shape(0);
        if (n <= rows_max()) {
            const int P = n * topk;
            if (use_nax) {
                auto rlogits = project(f32(x), p + "mlp.gate.weight");
                auto rg = inkling2_route_groups(rlogits, w(p + "mlp.gate.bias"), topk, route_scale);
                const auto& gu = experts[size_t(l)][0];
                const auto& dn = experts[size_t(l)][1];
                auto act = gu.bits == 4
                    ? inkling2_nax_experts_nvfp4(bf16(x), *nax_nvfp4[size_t(l)][0], rg[1], rg[2], rg[3], rg[4], P, true, gate_cap, up_cap, true)
                    : inkling2_nax_experts_mxfp8(bf16(x), *nax_mxfp8[size_t(l)][0], rg[1], rg[2], rg[3], rg[4], P, true, gate_cap, up_cap, true);
                auto y = dn.bits == 4
                    ? inkling2_nax_experts_nvfp4(act, *nax_nvfp4[size_t(l)][1], rg[1], rg[2], rg[3], rg[4], P, false, 0.f, 0.f, false)
                    : inkling2_nax_experts_mxfp8(act, *nax_mxfp8[size_t(l)][1], rg[1], rg[2], rg[3], rg[4], P, false, 0.f, 0.f, false);
                return {mx::reshape(y, {P, 1, D}), rg[0], rg[5]};
            }
            auto [ids, routes] = inkling2_route(project(f32(x), p + "mlp.gate.weight"), w(p + "mlp.gate.bias"), topk, route_scale);
            auto sorting = inkling2_pair_sort(ids);
            auto sorted = mx::reshape(mx::slice(sorting, {0, 0}, {1, P}), {P});
            auto token = mx::reshape(mx::slice(sorting, {1, 0}, {2, P}), {P});
            auto restore = mx::reshape(mx::slice(sorting, {2, 0}, {3, P}), {P});
            const auto& gu = experts[l][0];
            const auto& dn = experts[l][1];
            auto act = gu.bits == 4 ? inkling2_rows_experts4(bf16(x), token, sorted, gu.codes, gu.scales, *gu.global, true, gate_cap, up_cap)
                                    : inkling2_rows_experts(bf16(x), token, sorted, gu.codes, gu.scales, gu.global, gu.bits, true, gate_cap, up_cap);
            auto y = dn.bits == 4 ? inkling2_rows_experts4(act, mx::arange(P, mx::uint32), sorted, dn.codes, dn.scales, *dn.global)
                                  : inkling2_rows_experts(act, mx::arange(P, mx::uint32), sorted, dn.codes, dn.scales, dn.global, dn.bits);
            return {mx::reshape(y, {P, 1, D}), routes, restore};
        }
        auto [ids, routes] = inkling2_route(project(f32(x), p + "mlp.gate.weight"), w(p + "mlp.gate.bias"), topk, route_scale);
        std::optional<ExpertGroups> groups;
        if (n * topk >= 64) groups.emplace(ids);  // a prompt chunk reads each expert once for its rows
        if (groups && use_nax && n <= 1536) {
            const auto& gu_w = experts[size_t(l)][0];
            const auto& dn_w = experts[size_t(l)][1];
            const int P = n * topk;
            auto tiles = inkling2_nax_prefill_tiles(groups->ids, int(gu_w.codes.shape(0)));
            auto act = gu_w.bits == 4
                ? inkling2_nax_prefill_nvfp4(bf16(x), *nax_nvfp4[size_t(l)][0], tiles[0], tiles[1], tiles[2], groups->order, P, topk, true, gate_cap, up_cap, true)
                : inkling2_nax_prefill_mxfp8(bf16(x), *nax_mxfp8[size_t(l)][0], tiles[0], tiles[1], tiles[2], groups->order, P, topk, true, gate_cap, up_cap, true);
            auto y = dn_w.bits == 4
                ? inkling2_nax_prefill_nvfp4(act, *nax_nvfp4[size_t(l)][1], tiles[0], tiles[1], tiles[2], groups->order, P, topk, false, 0.f, 0.f, false)
                : inkling2_nax_prefill_mxfp8(act, *nax_mxfp8[size_t(l)][1], tiles[0], tiles[1], tiles[2], groups->order, P, topk, false, 0.f, 0.f, false);
            return {mx::reshape(y, {P, 1, D}), routes, groups->restore};
        }
        // gu is [n*topk, 1, 2I] grouped, [n, topk, 2I] per row; gate and up interleave on the last axis.
        auto gu = groups ? experts[l][0](groups->gather(x, topk), groups->ids, true)
                         : mx::squeeze(experts[l][0](mx::reshape(x, {n,1,1,D}), ids), 2);
        auto act = inkling2_swiglu_cap(gu, gate_cap, up_cap);
        if (groups) return {experts[l][1](act, groups->ids, true), routes, groups->restore};
        return {mx::squeeze(experts[l][1](mx::expand_dims(act, 2), ids), 2), routes, std::nullopt};
    }
    using Piece = std::function<std::vector<mx::array>(const std::vector<mx::array>&)>;
    // Decode runs each piece through mx::compile (fuses the elementwise chains); one entry per layer and message use.
    std::map<int, std::array<Piece,3>> compiled;
    const std::array<Piece,3>& pieces(int l, bool messaged, bool is_tree) {
        const int key = 4*l + 2*int(messaged) + int(is_tree);
        auto it = compiled.find(key);
        if (it != compiled.end()) return it->second;
        std::array<Piece,3> made{
            mx::compile(Piece([this,l,messaged,is_tree](const std::vector<mx::array>& in) { return pre(l,messaged,is_tree,in); })),
            mx::compile(Piece([this,l,is_tree](const std::vector<mx::array>& in) { return post(l,is_tree,in); })),
            mx::compile(Piece([this,l,messaged,is_tree](const std::vector<mx::array>& in) { return mlp(l,messaged,is_tree,in); }))};
        return compiled.emplace(key, std::move(made)).first->second;
    }
    mx::array visit_layer(const mx::array& h, std::vector<mx::array>& blocks, int l, int visit_index,
                           const std::optional<std::pair<mx::array, mx::array>>& bank, const TreeSpec* tree = nullptr) {
        const char* phase="input";
        try {
        using Clock=std::chrono::steady_clock;
        auto start=phase_ms?Clock::now():Clock::time_point{};
        auto checkpoint=[&](const mx::array& value,int index) {
            if(!phase_ms) return;
            mx::eval(value);mx::synchronize();auto now=Clock::now();
            (*phase_ms)[index]+=std::chrono::duration<double,std::milli>(now-start).count();start=now;
        };
        auto& state = visits[visit_index];
        const bool messaged = bank.has_value();
        const bool is_tree = tree != nullptr;
        const auto* fused = &pieces(l, messaged, is_tree);
        const int kv_width = G*HD;
        std::vector<mx::array> in{h, mx::array(float(state.kv.position())),
            state_or_zeros(state.conv[0], kv_width), state_or_zeros(state.conv[1], kv_width)};
        if (is_tree) { in.push_back(tree->depths); in.push_back(tree->conv_p); }
        if (bank) { in.push_back(bank->first); in.push_back(bank->second); }
        in.insert(in.end(), blocks.begin(), blocks.end());
        auto a = (*fused)[0](in);
        if (verifying) { state.before[0] = in[2]; state.before[1] = in[3]; state.input[0] = a[8]; state.input[1] = a[9]; }
        state.conv[0] = a[6]; state.conv[1] = a[7];
        if (phase_ms) mx::eval(a);  // every pre output in the pre phase (else keys, values and bias land in the next)
        checkpoint(a[1],0);
        phase="attention";
        auto attention = attend(l, state, a[1], a[2], a[3], a[4], a[10], tree);
        std::vector<mx::array> post_in{attention, a[5], h, state_or_zeros(state.conv[2], D)};
        if (is_tree) post_in.push_back(tree->conv_p);
        auto b = (*fused)[1](post_in);
        if (verifying) { state.before[2] = post_in[3]; state.input[2] = b[2]; }
        state.conv[2] = b[1];
        checkpoint(b[0],1);
        if (l % 6 == 0) blocks.push_back(a[0]);
        phase="experts";
        std::vector<mx::array> mlp_in{b[0], state_or_zeros(state.conv[3], D)};
        if (is_tree) mlp_in.push_back(tree->conv_p);
        if (messaged) mlp_in.push_back(a[11]);
        mlp_in.insert(mlp_in.end(), blocks.begin(), blocks.end());
        auto c = (*fused)[2](mlp_in);
        if (verifying) { state.before[3] = mlp_in[1]; state.input[3] = c[2]; }
        state.conv[3] = c[1];
        checkpoint(c[0],3);
        auto result = c[0];
        // Decode (one token): keep the whole step as one graph and evaluate it once in forward().
        if (!lazy) {
            mx::eval(result);
            state.kv.settle();
            for (const auto& s : state.conv) if (s) mx::eval(*s);
        }
        checkpoint(result,4);
        return result;
        } catch (const std::exception& e) {
            throw std::runtime_error("inkling2 layer "+std::to_string(l)+" visit "+std::to_string(visit_index)+" "+phase+": "+e.what());
        }
    }
    // Builds one forward over ids [n] and returns its (lazy) logits. With `lazy` set nothing is evaluated here:
    // the caller evaluates the logits together with state_arrays().
    mx::array build(const mx::array& ids, bool all_logits, std::vector<mx::array>* trace, bool greedy_only = false,
                    const TreeSpec* tree = nullptr, bool skip_draft_and_logits = false) {
        auto x0 = norm_bf16(mx::take(w("embed.weight"),ids,0),w("embed_norm.weight"));
        auto h = x0;
        std::vector<mx::array> blocks;
        int visit = 0;
        // The drafter reads the state entering visits 5, 23 and 41 and the final normalised state of every row.
        std::vector<mx::array> tapped;
        auto tap = [&] { if (draft && !skip_draft_and_logits && (visit == 5 || visit == 23 || visit == 41)) tapped.push_back(h); };
        if(trace) { trace->clear();trace->push_back(f32(h)); }
        for (int l=0;l<core0;++l) {
            tap();
            h=visit_layer(h,blocks,l,visit++,std::nullopt,tree); stream_ahead(h, visit);
            if(trace) trace->push_back(f32(h));
        }
        const auto prelude=h;
        const auto prelude_blocks=blocks;
        std::optional<mx::array> bank_block,bank_partial;
        for (int pass=0;pass<passes;++pass) {
            h=prelude; blocks=prelude_blocks;
            // The message bank (block 2 and the final state of the previous pass) is shared by the pass's visits.
            std::optional<std::pair<mx::array, mx::array>> bank;
            if (pass) bank.emplace(*bank_block, *bank_partial);
            for (int l=core0;l<core1;++l) {
                tap();
                h=visit_layer(h,blocks,l,visit++,bank,tree); stream_ahead(h, visit);
                if(trace) trace->push_back(f32(h));
            }
            bank_block=blocks.at(2); bank_partial=h;
        }
        for (int l=core1;l<L;++l) {
            h=visit_layer(h,blocks,l,visit++,std::nullopt,tree); stream_ahead(h, visit);
            if(trace) trace->push_back(f32(h));
        }
        const auto& oq = w("attn_res.output_query");
        if (skip_draft_and_logits) return mx::zeros({1}, mx::float32);
        auto final=row(inkling2_depth_normed(blocks,h,oq,std::vector<mx::array>(size_t(mx::reshape(oq,{-1,D}).shape(0)),w("norm.weight")))[2],0,1);
        if(trace) trace->back()=f32(final);
        if (draft) { tapped.push_back(final); taps = mx::stack(tapped, 1); }
        if (!all_logits) final=mx::slice(final,{final.shape(0)-1,0},{final.shape(0),D});
        head_input=final;
        if (greedy_only && (head_bound || (use_nax && qbits == 4 && final.shape(0) <= rows_max() && nax_q4.count("unembed.weight"))))
            return mx::zeros({1}, mx::float32);
        auto raw_logits = project(final, "unembed.weight");
        raw_logits = mx::slice(raw_logits, {0, 0}, {raw_logits.shape(0), V});
        if (greedy_only) return raw_logits;  // softcap is monotonic: argmax on raw logits is identical
        auto logits = f32(raw_logits);
        logits = mx::multiply(mx::tanh(mx::divide(logits, mx::array(logit_cap))), mx::array(logit_cap));
        return logits;
    }
    // A verify block is evaluated synchronously (its accepted count shapes the next round), so the GPU would wait for
    // the whole graph to be built: every 12 visits it gets the visits built so far, and runs them while the rest is
    // built (~1 % of a speculative step). Decode steps are pipelined instead (greedy_step), prompt chunks are long.
    void stream_ahead(const mx::array& h, int visit) const {
        if (!lazy || visit >= int(visits.size())) return;
        if (verifying && visit % 12 == 0) mx::async_eval(h);
        else if (!verifying && h.shape(0) >= 256 && visit % 8 == 0) mx::async_eval(h);
    }
    // Every visit's KV and convolution state, so a lazily built step is evaluated together with its logits.
    std::vector<mx::array> state_arrays() const {
        std::vector<mx::array> out;
        for (const auto& visit : visits) {
            visit.kv.collect(out);
            for (const auto& c : visit.conv) if (c) out.push_back(*c);
        }
        return out;
    }
    mx::array forward(std::span<const uint32_t> tokens, bool all_logits, std::vector<mx::array>* trace,
                      bool skip_draft_and_logits = false) {
        prefetched.reset();
        if (tokens.empty() || tokens.size() > size_t(context-length)) throw std::invalid_argument("inkling2 MLX token count/context");
        for (auto t : tokens) if (t >= uint32_t(w("embed.weight").shape(0))) throw std::invalid_argument("inkling2 MLX token outside vocabulary");
        // A decode step or a prompt chunk is one graph, evaluated once with all state (a chunk evaluated visit by visit
        // leaves the GPU idle while each next visit is built: ~4 % of prefill). Traced or timed runs evaluate each visit.
        lazy = !phase_ms && !trace;
        auto logits = build(mx::array(tokens.data(), {int(tokens.size())}, mx::uint32), all_logits, trace, false, nullptr, skip_draft_and_logits);
        if (draft) {
            if (skip_draft_and_logits) draft->skip(int(tokens.size()));
            else draft->commit(*taps, length);
        }
        auto pending = lazy ? state_arrays() : std::vector<mx::array>{};
        if (draft) for (auto& a : draft->state()) pending.push_back(a);
        pending.push_back(logits);
        mx::eval(pending);
        length+=int(tokens.size());
        return logits;
    }
    void retain_windows() { for (auto& visit : visits) { visit.kv.retain_window(); visit.before = {}; visit.input = {}; } }
    mx::array greedy_argmax(const mx::array& logits) const {
        if (head_bound) return head_argmax(*head_input);
        if (use_nax && qbits == 4 && head_input->shape(0) <= rows_max()) {
            auto it = nax_q4.find("unembed.weight");
            if (it != nax_q4.end()) return inkling2_nax_affine4_argmax(*head_input, it->second, V);
        }
        return mx::astype(mx::argmax(logits, -1), mx::uint32);
    }
    mx::array greedy_step(const mx::array& token) {
        prefetched.reset();
        if (token.size() != 1 || length >= context) throw std::invalid_argument("inkling2 MLX greedy step token/context");
        lazy = true;
        auto logits = build(mx::reshape(mx::astype(token, mx::uint32), {1}), false, nullptr, true);
        auto next = greedy_argmax(logits);
        if (draft) draft->commit(*taps, length);
        auto pending = state_arrays();
        if (draft) for (auto& a : draft->state()) pending.push_back(a);
        pending.push_back(next);
        mx::async_eval(pending);
        ++length;
        return next;
    }
    // DSpark speculation (enable_draft): draft `depth` tokens after `anchor`, verify [anchor, drafts] in one target
    // forward, keep the longest prefix the target agrees with and roll the rest back. One host sync per step.
    std::unique_ptr<Inkling2MlxDrafter> draft;
    bool block_drafter = false;
    std::optional<mx::array> taps;  // [n, 4, D] of the last build() when drafting
    struct PrefetchedTree { uint32_t anchor; int base; int nodes; std::array<mx::array, 5> tr; };
    std::optional<PrefetchedTree> prefetched;
    double tree_ema_acc = 4.5;
    void enable_draft(const std::string& folder, Inkling2Mlx::DraftPrecision precision = {}) {
        if (length) throw std::runtime_error("inkling2 MLX: enable the drafter before the first forward");
        const NaxAffine4* h4 = nullptr;
        if (use_nax && !precision.bf16_head) {
            auto it = nax_q4.find("unembed.weight");
            if (it != nax_q4.end()) h4 = &it->second;
            else {
                if (!nax_draft_head4) {
                    auto q = mx::quantize(w("unembed.weight"), 64, 4);
                    nax_draft_head4 = pack_affine4_nax(q[0], q[1], q[2]);
                }
                h4 = &*nax_draft_head4;
            }
        }
        auto head = [this, precision, h4](const mx::array& x) {  // drafts only propose (the verify decides): 4-bit NAX or 6-bit head copy
            if (h4 && x.ndim() == 2 && x.shape(0) <= rows_max()) return inkling2_nax_affine4(x, *h4);
            if (head_approx.empty() || precision.bf16_head) return project(x, "unembed.weight");
            return mx::quantized_matmul(f32(x), head_approx[0], head_approx[1], head_approx[2], true, kHeadGroup, kHeadBits);
        };
        Inkling2MlxDFlash2::Top16Head top16_head;
        if (h4) {
            top16_head = [h4](const mx::array& x, int v) {
                return inkling2_nax_affine4_top16(x, *h4, v);
            };
        }
        block_drafter = Inkling2MlxDFlash2::is_drafter_folder(folder);
        if (block_drafter)
            draft = std::make_unique<Inkling2MlxDFlash2>(folder, context, V, head, [this](const mx::array& ids) {
                return norm_bf16(mx::take(w("embed.weight"), ids, 0), w("embed_norm.weight"));
            }, precision.bf16_projections, std::move(top16_head));
        else draft = std::make_unique<Inkling2MlxDraft>(folder, context, w("unembed.weight"), V, window, head);
    }
    // Depth 0: the drafts per step that maximise expected tokens per millisecond, from this sequence's own record:
    // the acceptance of each draft position (given the ones before it were accepted) and the step time per depth.
    // Both decay (half-life ~35 steps) so the choice follows the text; neighbours are tried every 16th step.
    struct DepthPolicy {
        static constexpr int kMax = Inkling2MlxDrafter::kBlock - 1;
        std::array<double, kMax> reached{}, kept{};    // position i: steps that drafted and reached it, and kept it
        std::array<double, kMax + 1> ms{}, steps{};     // per depth: decayed step time sum and step count
        int last = 3, count = 0;
        double expected(int d) const {  // 1 (the target's own token) + the chance each draft prefix survives
            double e = 1, survive = 1;
            for (int i = 0; i < d; ++i) { survive *= (kept[size_t(i)] + 1) / (reached[size_t(i)] + 2); e += survive; }
            return e;
        }
        double cost(int d) const {  // measured, else a line through the measured depths, else +6 % per draft
            if (steps[size_t(d)] >= 2) return ms[size_t(d)] / steps[size_t(d)];
            double sx = 0, sy = 0, sxx = 0, sxy = 0, n = 0;
            for (int k = 1; k <= kMax; ++k)
                if (steps[size_t(k)] >= 2) { const double y = ms[size_t(k)] / steps[size_t(k)]; sx += k; sy += y; sxx += k * k; sxy += k * y; ++n; }
            if (n >= 2 && sxx * n != sx * sx) {
                const double b = (sxy * n - sx * sy) / (sxx * n - sx * sx);
                return std::max(1e-3, (sy - b * sx) / n + b * d);
            }
            if (n == 1) { const double k = sx, y = sy; return y * (1 + 0.06 * (d - k)); }
            return 1 + 0.06 * d;
        }
        int choose(int limit) {
            limit = std::max(1, std::min(limit, kMax));
            int best = 1;
            for (int d = 1; d <= limit; ++d) if (expected(d) / cost(d) > expected(best) / cost(best)) best = d;
            if (++count % 16 == 0) best = std::max(1, std::min(limit, best + ((count / 16) % 2 ? 1 : -1)));
            return last = best;
        }
        void record(int d, int accepted, double step_ms) {
            constexpr double decay = 0.98;
            for (auto& v : reached) v *= decay;
            for (auto& v : kept) v *= decay;
            for (auto& v : ms) v *= decay;
            for (auto& v : steps) v *= decay;
            for (int i = 0; i < d && i <= accepted; ++i) { reached[size_t(i)] += 1; kept[size_t(i)] += i < accepted; }
            ms[size_t(d)] += step_ms; steps[size_t(d)] += 1;
        }
    } policy;
    Inkling2Mlx::Speculation speculate(uint32_t anchor, int depth) {
        if (!draft) throw std::runtime_error("inkling2 MLX: speculate needs enable_draft()");
        const bool adaptive = depth == 0;
        const auto started = std::chrono::steady_clock::now();
        const int base = length;
        if (anchor >= uint32_t(V)) throw std::invalid_argument("inkling2 MLX speculate anchor");
        auto first = mx::array(&anchor, {1}, mx::uint32);
        auto x0 = norm_bf16(mx::take(w("embed.weight"), first, 0), w("embed_norm.weight"));
        // On M5 with DFlash2 (adaptive depth), verify an adaptive 5- or 8-node best-first draft tree built on the GPU
        // (5 nodes on low-acceptance stretches cuts unique MoE experts -32%; 8 nodes on high-acceptance stretches).
        constexpr int kTreeChildren = 3;
        constexpr float kTreeTau = 1.55f;
        auto pick_nodes = [&](double ema) {
            if (qbits == 4) return (ema < 3.6) ? 6 : 8;
            return (ema < 3.1) ? 5 : 8;
        };
        int tree_nodes = pick_nodes(tree_ema_acc);
        if (adaptive && block_drafter && use_nax && draft->supports_tree() && context - length >= tree_nodes) {
            std::array<mx::array, 5> tr = [&] {
                if (prefetched && prefetched->anchor == anchor && prefetched->base == base && context - length >= prefetched->nodes) {
                    tree_nodes = prefetched->nodes;
                    auto got = std::move(prefetched->tr);
                    prefetched.reset();
                    return got;
                }
                prefetched.reset();
                auto made = draft->propose_tree(x0, first, base, tree_nodes, kTreeChildren, kTreeTau);
                mx::async_eval(made[0]);
                return made;
            }();
            TreeSpec tree{tr[2], tr[3], tr[4]};
            lazy = true; verifying = true;
            mx::array best = mx::array(0);
            try {
                auto logits = build(tr[0], true, nullptr, true, &tree);
                best = mx::astype(greedy_argmax(logits), mx::uint32);
                auto pending = state_arrays();
                for (auto& a : draft->state()) pending.push_back(a);
                pending.push_back(tr[0]); pending.push_back(tr[1]); pending.push_back(best); pending.push_back(*taps);
                mx::eval(pending);
            } catch (...) { verifying = false; throw; }
            verifying = false;
            const auto* tok = tr[0].data<uint32_t>();
            const auto* par = tr[1].data<int32_t>();
            const auto* tgt = best.data<uint32_t>();
            std::vector<int> kept_rows{0};
            std::vector<uint32_t> tokens;
            int cur = 0;
            while (true) {
                const uint32_t want = tgt[cur];
                int hit = -1;
                for (int c = cur + 1; c < tree_nodes; ++c) {
                    if (par[c] == cur && tok[c] == want) { hit = c; break; }
                }
                tokens.push_back(want);
                if (hit < 0) break;
                kept_rows.push_back(hit);
                cur = hit;
            }
            const int keep = int(kept_rows.size());
            const int accepted = keep - 1;
            tree_ema_acc = 0.8 * tree_ema_acc + 0.2 * double(accepted);
            std::array<int32_t, 3> src_idx;
            for (int j = 0; j < 3; ++j) {
                const int pos = keep - 3 + j;
                src_idx[size_t(j)] = pos < 0 ? int32_t(pos) : int32_t(kept_rows[size_t(pos)]);
            }
            for (auto& visit : visits) {
                visit.kv.commit_tree(base, tree_nodes, kept_rows);
                auto rb = inkling2_history_rollback4(*visit.before[0], *visit.input[0], *visit.before[1], *visit.input[1],
                                                     *visit.before[2], *visit.input[2], *visit.before[3], *visit.input[3], src_idx);
                for (int c = 0; c < 4; ++c) visit.conv[c] = rb[size_t(c)];
                visit.kv.retain_window();
                visit.before = {}; visit.input = {};
            }
            length = base + keep;
            std::vector<int32_t> kr32(kept_rows.begin(), kept_rows.end());
            draft->commit(mx::take(*taps, mx::array(kr32.data(), {keep}, mx::int32), 0), base);
            // Async draft-ahead: launch commit + rollback + next step's draft tree on the GPU while the host streams SSE tokens
            const uint32_t next_anchor = tokens.back();
            const int next_nodes = pick_nodes(tree_ema_acc);
            if (next_anchor < uint32_t(V) && context - length >= next_nodes) {
                auto nf = mx::array(&next_anchor, {1}, mx::uint32);
                auto nx0 = norm_bf16(mx::take(w("embed.weight"), nf, 0), w("embed_norm.weight"));
                auto ntr = draft->propose_tree(nx0, nf, length, next_nodes, kTreeChildren, kTreeTau);
                std::vector<mx::array> kick;
                for (const auto& visit : visits) for (const auto& c : visit.conv) if (c) kick.push_back(*c);
                kick.push_back(ntr[0]); kick.push_back(ntr[1]);
                mx::async_eval(kick);
                prefetched = PrefetchedTree{next_anchor, length, next_nodes, std::move(ntr)};
            }
            return Inkling2Mlx::Speculation{std::move(tokens), accepted, tree_nodes - 1};
        }
        prefetched.reset();
        if (adaptive) depth = block_drafter ? DepthPolicy::kMax : policy.choose(context - length - 1);
        depth = std::min({depth, Inkling2MlxDrafter::kBlock - 1, context - length - 1});
        if (depth < 1) throw std::invalid_argument("inkling2 MLX speculate depth/context");
        const int n = depth + 1;
        auto drafts = draft->propose(x0, first, base, depth);
        mx::async_eval(drafts);  // the GPU drafts while the verify graph is built (~6 % of a speculative step)
        lazy = true; verifying = true;
        mx::array best = mx::array(0);
        try {
            auto logits = build(mx::concatenate({first, drafts}, 0), true, nullptr, true);
            best = mx::astype(greedy_argmax(logits), mx::uint32);
            auto pending = state_arrays();
            for (auto& a : draft->state()) pending.push_back(a);
            pending.push_back(drafts); pending.push_back(best); pending.push_back(*taps);
            mx::eval(pending);
        } catch (...) { verifying = false; throw; }
        verifying = false;
        const auto* d = drafts.data<uint32_t>();
        const auto* t = best.data<uint32_t>();
        int accepted = 0;
        while (accepted < depth && t[accepted] == d[accepted]) ++accepted;
        const int keep = accepted + 1;
        std::array<int32_t, 3> src_idx;
        for (int j = 0; j < 3; ++j) {
            const int pos = keep - 3 + j;
            src_idx[size_t(j)] = pos < 0 ? int32_t(pos) : int32_t(pos);
        }
        // Commit: rows past the kept prefix leave the KV caches and the convolution histories restart from the
        // history before the block plus the kept input rows. All lazy: the next step evaluates it.
        for (auto& visit : visits) {
            if (keep < n) {
                visit.kv.truncate(base + keep);
                auto rb = inkling2_history_rollback4(*visit.before[0], *visit.input[0], *visit.before[1], *visit.input[1],
                                                     *visit.before[2], *visit.input[2], *visit.before[3], *visit.input[3], src_idx);
                for (int c = 0; c < 4; ++c) visit.conv[c] = rb[size_t(c)];
            }
            visit.kv.retain_window();
            visit.before = {}; visit.input = {};
        }
        length = base + keep;
        draft->commit(mx::slice(*taps, {0, 0, 0}, {keep, 4, D}), base);
        Inkling2Mlx::Speculation out{std::vector<uint32_t>(d, d + accepted), accepted, depth};
        out.tokens.push_back(t[accepted]);
        if (adaptive) policy.record(depth, accepted, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
        return out;
    }
};

Inkling2Mlx::Inkling2Mlx(const std::string& folder,int context,bool exact,int dense_bits)
    : p_(std::make_unique<Impl>(folder,context,exact,dense_bits)) {}
Inkling2Mlx::~Inkling2Mlx()=default;
mx::array Inkling2Mlx::forward(std::span<const uint32_t> tokens,bool all,std::vector<mx::array>* trace,std::array<double,5>* phase_ms,bool verify,bool skip_draft_and_logits) {
    p_->phase_ms=phase_ms;p_->verifying=verify;
    try {auto result=p_->forward(tokens,all,trace,skip_draft_and_logits);p_->phase_ms=nullptr;p_->verifying=false;p_->retain_windows();return result;}
    catch(...) {p_->phase_ms=nullptr;p_->verifying=false;throw;}
}
void Inkling2Mlx::reset() {
    p_->prefetched.reset();
    p_->tree_ema_acc = 4.5;
    for (auto& v:p_->visits) { v.kv.reset(); v.conv={}; v.before={}; v.input={}; }
    if (p_->draft) p_->draft->reset();
    p_->policy = {};
    p_->length=0;
}
mx::array Inkling2Mlx::greedy_step(const mx::array& token) { return p_->greedy_step(token); }
void Inkling2Mlx::warm_up() {
    reset();
    std::vector<uint32_t> prompt(32);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = uint32_t(1000 + i);
    auto logits = forward(prompt);
    uint32_t token = mx::argmax(logits, -1).item<uint32_t>();
    auto next = greedy_step(mx::array(&token, {1}, mx::uint32));
    token = next.item<uint32_t>();
    // 2..8 rows: a verify block or a prompt's last chunk
    for (bool verify : {true, false})  // a verify block, or a prompt's last chunk
        for (int n = 2; n <= 8; ++n) {
            std::vector<uint32_t> block(size_t(n), token);
            mx::eval(forward(block, false, nullptr, nullptr, verify));
        }
    if (drafting()) {
        for (int depth = 1; depth < Inkling2MlxDrafter::kBlock; ++depth) token = speculate(token, depth).tokens.back();
        token = speculate(token, 0).tokens.back();
    }
    mx::synchronize();
    reset();
}
void Inkling2Mlx::enable_draft(const std::string& folder, DraftPrecision precision) { p_->enable_draft(folder, precision); }
bool Inkling2Mlx::drafting() const { return p_->draft != nullptr; }
int Inkling2Mlx::draft_window() const { return p_->draft ? p_->draft->window() : 0; }
Inkling2Mlx::Speculation Inkling2Mlx::speculate(uint32_t anchor, int depth) { return p_->speculate(anchor, depth); }
namespace {
struct ModelKept { std::vector<Visit> visits; std::any drafter; };
}  // namespace
Inkling2Mlx::Kept Inkling2Mlx::keep() const {
    ModelKept k;
    k.visits = p_->visits;
    for (auto& v : k.visits) { v.before = {}; v.input = {}; }
    if (p_->draft) k.drafter = p_->draft->keep();
    return Kept{std::make_shared<const std::any>(std::move(k)), p_->length};
}
void Inkling2Mlx::restore(const Kept& kept) {
    const auto& k = std::any_cast<const ModelKept&>(*kept.state);
    if (k.visits.size() != p_->visits.size() || bool(p_->draft) != k.drafter.has_value())
        throw std::invalid_argument("inkling2 MLX: a kept state of another configuration");
    p_->prefetched.reset();
    p_->tree_ema_acc = 4.5;
    p_->visits = k.visits;
    if (p_->draft) p_->draft->restore(k.drafter);
    p_->policy = {};
    p_->length = kept.position;
}
int Inkling2Mlx::position() const { return p_->length; }
int Inkling2Mlx::vocabulary() const { return p_->V; }
int Inkling2Mlx::hidden_size() const { return p_->D; }
int Inkling2Mlx::layer_count() const { return p_->L; }
int Inkling2Mlx::context() const { return p_->context; }
}  // namespace tqllm::mlx_backend
