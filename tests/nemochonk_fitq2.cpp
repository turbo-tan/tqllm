// Stage 3 GPU integration tests for FITQ 2.0 + heterogeneous ff_exp in NemoChonk:
//   - MixedExpertCache::set_layer_ff() across heterogeneous FITQ 2.0 layers + negative checks
//   - Config/schema/plan validation for heterogeneous ff_exp, separate ff_shared, mtp_ff_exp, and GGML_FITQ2_EXPS
//   - Synthetic FITQ 2.0 NemoChonk (GDP + DSA sparse + dense FFN + heterogeneous MoE + MTP + fq6 LM head):
//       * shared dense A8Act (GDP wq/wk/wv/wg, DSA wq/wk/wv, MoE router/latent_down)
//       * zero phantom dequant_half / i8_gemm VRAM
//       * GPU vs NemoChonkCpuRef parity across prefill + decode + sparse DSA
//       * CUDA graph capture + replay + verify/commit rollback parity
//       * partial-VRAM bank evictions + n=20 grouped prefill + super-window prefill parity vs full-VRAM
//       * native MTP generate_spec() greedy parity vs trunk-only generation
#include "cpu_fitq2.hpp"
#include "cpu_kquant.hpp"
#include "device_caps.hpp"
#include "fitq_codec.hpp"
#include "fitq_v2.hpp"
#include "gguf.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_cpu_ref.hpp"
#include "nemochonk_cuda_impl.hpp"
#include "nemochonk_plan.hpp"
#include "tq3_expert_cache.hpp"
#include "x3_record.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace tqllm;
using namespace tqllm::fitq;

namespace {

void check(bool cond, const char * msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, line, msg);
        std::abort();
    }
}
#define CHK(cond) check((cond), #cond, __LINE__)

struct CosineMetrics {
    double cosine = 0.0;
    double rel_rmse = 0.0;
    double max_abs = 0.0;
};

CosineMetrics compare_vecs(const std::vector<float> & a, const std::vector<float> & b) {
    CHK(a.size() == b.size() && !a.empty());
    double dot = 0.0, na = 0.0, nb = 0.0, se = 0.0, ma = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        CHK(std::isfinite(a[i]) && std::isfinite(b[i]));
        const double va = a[i], vb = b[i];
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        const double d = va - vb;
        se += d * d;
        ma = std::max(ma, std::fabs(d));
    }
    const double denom = std::sqrt(na * nb);
    return {denom > 0.0 ? (dot / denom) : 1.0, na > 0.0 ? std::sqrt(se / na) : std::sqrt(se), ma};
}

std::vector<uint8_t> make_signs(int cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> s(size_t(cols / 8));
    for (auto & b : s) b = uint8_t(rng() & 255u);
    return s;
}

std::vector<char> make_a8_input_desc(int cols, const std::vector<uint8_t> & in_signs) {
    CHK(int(in_signs.size()) == cols / 8);
    FitqSlot hdr{};
    hdr.cols = uint32_t(cols);
    hdr.rot_in_log2 = 7;
    hdr.flags = uint8_t(kFitqV2Flags | kFitqFlagInSign);
    hdr.sign_bytes = uint32_t(in_signs.size());
    std::vector<char> raw(sizeof hdr + in_signs.size());
    std::memcpy(raw.data(), &hdr, sizeof hdr);
    std::memcpy(raw.data() + sizeof hdr, in_signs.data(), in_signs.size());
    return raw;
}

std::vector<char> make_v2_payload(uint8_t code, int rows, int cols, bool rot_out, bool expert_slot, uint32_t seed,
                                  const std::vector<uint8_t> * fixed_in_signs = nullptr, float scale_hi = 0.08f) {
    std::mt19937 rng(seed);
    FitqMat hdr{};
    hdr.code = code;
    hdr.rows = uint32_t(rows);
    hdr.cols = uint32_t(cols);
    hdr.rot_in_log2 = 7;
    hdr.rot_out_log2 = rot_out ? 7 : 0;
    hdr.flags = uint8_t(kFitqV2Flags | kFitqFlagInSign | (rot_out ? kFitqFlagOutSign : 0u));
    hdr.sign_bytes = uint32_t(cols / 8);
    hdr.row_scale_bytes = uint32_t(rows) * 4u;
    hdr.out_sign_bytes = rot_out ? uint32_t(rows / 8) : 0u;
    hdr.unit = code == 3 ? 0.14546478f : (code == 5 ? 0.03301749f : 0.03549775f);
    hdr.centre = fitq_code_centre(code);
    const size_t tile_b = fitq_tile_bytes(code);
    const size_t tiles = size_t(rows / 16) * size_t(cols / 16);
    hdr.stream_bytes = uint32_t(tiles * tile_b);
    const size_t stream_off = fitq_stream_offset(hdr, false);
    const size_t total = expert_slot ? size_t(fitq2_slot_bytes(hdr)) : (stream_off + hdr.stream_bytes);
    hdr.slot_bytes = expert_slot ? uint32_t(total) : 0u;

    std::vector<char> raw(total, 0);
    std::memcpy(raw.data(), &hdr, sizeof hdr);
    size_t off = sizeof hdr;
    if (fixed_in_signs) {
        CHK(fixed_in_signs->size() == hdr.sign_bytes);
        std::memcpy(raw.data() + off, fixed_in_signs->data(), hdr.sign_bytes);
    } else {
        for (size_t i = 0; i < hdr.sign_bytes; ++i) raw[off + i] = char(rng() & 255u);
    }
    off += hdr.sign_bytes;
    std::uniform_real_distribution<float> sdist(scale_hi * 0.25f, scale_hi);
    for (int r = 0; r < rows; ++r) {
        const float sc = sdist(rng);
        std::memcpy(raw.data() + off + size_t(r) * 4u, &sc, 4u);
    }
    off += hdr.row_scale_bytes;
    for (size_t i = 0; i < hdr.out_sign_bytes; ++i) raw[off + i] = char(rng() & 255u);
    off += hdr.out_sign_bytes;
    for (size_t i = 0; i < hdr.stream_bytes; ++i) raw[off + i] = char(rng() & 255u);
    return raw;
}

std::vector<char> to_f32_bytes(const std::vector<float> & v) {
    std::vector<char> out(v.size() * sizeof(float));
    if (!out.empty()) std::memcpy(out.data(), v.data(), out.size());
    return out;
}

std::vector<char> to_bf16_bytes(const std::vector<float> & v) {
    std::vector<char> out(v.size() * sizeof(__nv_bfloat16));
    auto * dst = reinterpret_cast<__nv_bfloat16 *>(out.data());
    for (size_t i = 0; i < v.size(); ++i) dst[i] = __float2bfloat16_rn(v[i]);
    return out;
}

void test_mixed_expert_cache_layer_ff() {
    std::printf("-- test_mixed_expert_cache_layer_ff --\n");
    constexpr int L = 128, E = 6, slots = 3;
    const std::vector<int> ffs = {128, 256, 384};
    std::vector<std::vector<std::vector<char>>> ups(3), dns(3);
    uint32_t seed = 900u;
    for (int l = 0; l < 3; ++l) {
        const auto in_s = make_signs(L, seed++);
        for (int e = 0; e < E; ++e) {
            ups[size_t(l)].push_back(make_v2_payload(3, ffs[size_t(l)], L, true, true, seed++, &in_s));
            dns[size_t(l)].push_back(make_v2_payload(3, L, ffs[size_t(l)], true, true, seed++));
        }
    }
    auto src = [&](int layer, int expert) {
        std::array<ExpertPayload, 3> out{};
        out[0] = {0, {nullptr, 0}, {}};
        const auto & u = ups[size_t(layer)][size_t(expert)];
        const auto & d = dns[size_t(layer)][size_t(expert)];
        out[1] = {GGML_FITQ2_EXPS, {u.data(), u.size()}, {}};
        out[2] = {GGML_FITQ2_EXPS, {d.data(), d.size()}, {}};
        return out;
    };

    MixedExpertCache cache(3, E, L, 384, slots, size_t(64) << 20, src, nullptr);
    auto expect_throw = [](auto && fn) {
        bool threw = false;
        try { fn(); } catch (const std::exception &) { threw = true; }
        CHK(threw);
    };
    expect_throw([&] { cache.set_layer_ff({128, 256}); });
    expect_throw([&] { cache.set_layer_ff({128, 0, 256}); });
    cache.set_layer_ff(ffs);

    // Probe layer 2 before building any bank to verify per-layer ff in probe_layer_layout,
    // and verify set_layer_ff() is rejected once any layout has been probed.
    CHK(cache.probe_layer_layout(2, {0, GGML_FITQ2_EXPS, GGML_FITQ2_EXPS},
                                 {0, ups[2][0].size(), dns[2][0].size()}));
    CHK(cache.has_layout(2));
    CHK(cache.bank_mat(2, 1).rows == 384 && cache.bank_mat(2, 2).cols == 384);
    expect_throw([&] { cache.set_layer_ff(ffs); });

    // Build and evict across all 3 heterogeneous layers.
    for (int l = 0; l < 3; ++l) {
        const auto s0 = cache.prepare(l, {0, 1, 2});
        CHK(s0.size() == 3u);
        CHK(cache.up().rows == slots * ffs[size_t(l)] && cache.up().cols == L);
        CHK(cache.down().rows == slots * L && cache.down().cols == ffs[size_t(l)]);
        const auto s1 = cache.prepare(l, {3, 4, 5});
        CHK(s1.size() == 3u);
    }
    expect_throw([&] { cache.set_layer_ff(ffs); });
    CHK(cudaDeviceSynchronize() == cudaSuccess);
    std::printf("  mixed_expert_cache set_layer_ff OK\n");
}

GgufFile make_synthetic_fitq2_nemochonk(bool all_shared_in = false) {
    constexpr int V = 256, D = 256, S = 3, nh = 2, nkv = 1, hd = 128;
    constexpr int ih = 2, id = 16, itk = 4;
    constexpr int gh = 4, gdk = 32, gdv = 32, ginner = gh * gdv, gr = 3, gck = 4;
    static constexpr int ff_dense = 1024, n_exp = 128, k_used = 2, latent = 128;
    constexpr int ff_sh = 256, mtp_ff = 384;
    const int ff_exp_per_layer[4] = {0, 128, 256, 128};

    GgufFile g;
    g.kv["general.architecture"].str = "nemochonk";
    g.kv["nemochonk.block_count"].num = 4.0;
    g.kv["nemochonk.context_length"].num = 256.0;
    g.kv["nemochonk.embedding_length"].num = double(D);
    g.kv["nemochonk.vocab_size"].num = double(V);
    g.kv["nemochonk.attention.head_count"].num = double(nh);
    g.kv["nemochonk.attention.head_count_kv"].arr = {0.0, double(nkv), 0.0, double(nkv)};
    g.kv["nemochonk.attention.key_length"].num = double(hd);
    g.kv["nemochonk.attention.value_length"].num = double(hd);
    g.kv["nemochonk.attention.layer_norm_rms_epsilon"].num = 1e-5;
    g.kv["nemochonk.attention.layer_norm_epsilon"].num = 1e-6;
    g.kv["nemochonk.attention.indexer.head_count"].num = double(ih);
    g.kv["nemochonk.attention.indexer.key_length"].num = double(id);
    g.kv["nemochonk.attention.indexer.top_k"].num = double(itk);
    g.kv["nemochonk.ssm.conv_kernel"].num = double(gck);
    g.kv["nemochonk.ssm.group_count"].num = double(gh);
    g.kv["nemochonk.ssm.state_size"].num = double(gdk);
    g.kv["nemochonk.ssm.time_step_rank"].num = double(gh);
    g.kv["nemochonk.ssm.inner_size"].num = double(ginner);
    g.kv["nemochonk.hyper_connection.count"].num = double(S);
    g.kv["nemochonk.feed_forward_length"].arr = {double(ff_dense), 0.0, 0.0, 0.0};
    g.kv["nemochonk.expert_feed_forward_length"].arr = {0.0, double(ff_exp_per_layer[1]),
                                                        double(ff_exp_per_layer[2]), double(ff_exp_per_layer[3])};
    g.kv["nemochonk.expert_shared_feed_forward_length"].num = double(ff_sh);
    g.kv["nemochonk.expert_count"].num = double(n_exp);
    g.kv["nemochonk.expert_used_count"].num = double(k_used);
    g.kv["nemochonk.expert_shared_count"].num = 1.0;
    g.kv["nemochonk.moe_latent_size"].num = double(latent);
    g.kv["nemochonk.expert_weights_scale"].num = 3.16;
    g.kv["nemochonk.expert_weights_norm"].num = 1.0;
    g.kv["nemochonk.router_bias_space"].str = "score";
    g.kv["nemochonk.squared_relu_tanh_clamp_scale"].num = 16.0;
    g.kv["nemochonk.mtp.layer_count"].num = 1.0;
    g.kv["nemochonk.mtp.depth"].num = 3.0;
    g.kv["nemochonk.mtp.expert_feed_forward_length"].num = double(mtp_ff);
    g.kv["tokenizer.ggml.eos_token_id"].num = 2.0;

    std::mt19937 rng(0x51a3f2u);
    auto rand_vec = [&](size_t n, float scale) {
        std::uniform_real_distribution<float> d(-scale, scale);
        std::vector<float> v(n);
        for (float & x : v) x = d(rng);
        return v;
    };
    // Random weights: with about one seed in seven an expert or index choice is so close that A8 and FP32 differ (old and new fq6 alike).
    uint32_t v2_seed = 19000u;

    auto add_raw = [&](const std::string & name, uint32_t type, std::vector<uint64_t> ne, std::vector<char> bytes) {
        GgufTensor t;
        t.type = type;
        t.ne = std::move(ne);
        t.bytes = bytes.size();
        auto held = std::make_shared<std::vector<char>>(std::move(bytes));
        t.make = [held] { return *held; };
        g.tensors[name] = std::move(t);
    };
    auto add_vec = [&](const std::string & name, int n, float bias, float scale) {
        auto v = rand_vec(size_t(n), scale);
        for (float & x : v) x += bias;
        add_raw(name, GGML_F32, {uint64_t(n)}, to_f32_bytes(v));
    };
    auto add_bf16 = [&](const std::string & name, int rows, int cols, float scale = 0.08f) {
        add_raw(name, GGML_BF16, {uint64_t(cols), uint64_t(rows)}, to_bf16_bytes(rand_vec(size_t(rows) * size_t(cols), scale)));
    };
    auto add_fitq2 = [&](const std::string & name, uint32_t ggml_type, int rows, int cols, bool rot_out,
                         const std::vector<uint8_t> * fixed_in = nullptr, float scale = 0.06f) {
        const uint8_t code = (ggml_type == GGML_FITQ2_FQ3P5) ? 3u : (ggml_type == GGML_FITQ2_FQ5 ? 5u : kFitqCodeFq6);
        auto raw = make_v2_payload(code, rows, cols, rot_out, false, v2_seed++, fixed_in, scale);
        add_raw(name, ggml_type, {uint64_t(cols), uint64_t(rows)}, std::move(raw));
    };
    auto add_hc = [&](const std::string & pl, const std::string & kind) {
        add_vec(pl + "hc_" + kind + "_read.weight", S, 0.5f, 0.08f);
        if (kind != "moe") {
            add_vec(pl + "hc_" + kind + "_write.weight", S, 1.0f, 0.08f);
            std::vector<float> mat(S * S, 0.0f);
            for (int s = 0; s < S; ++s) mat[size_t(s * S + s)] = 0.95f;
            add_raw(pl + "hc_" + kind + "_mix.weight", GGML_F32, {S, S}, to_f32_bytes(mat));
        }
    };
    auto add_fitq2_experts = [&](const std::string & prefix, int F_exp, bool emit_shared_in) {
        const auto shared_s = make_signs(latent, v2_seed++);
        // Build 8 distinct FITQ 2.0 expert payloads and cycle them across all n_exp slots for fast synthesis.
        constexpr int kTemplates = 8;
        auto ups = std::make_shared<std::vector<std::vector<char>>>();
        auto dns = std::make_shared<std::vector<std::vector<char>>>();
        for (int e = 0; e < kTemplates; ++e) {
            ups->push_back(make_v2_payload(3, F_exp, latent, true, true, v2_seed++,
                                           emit_shared_in ? &shared_s : nullptr, 0.06f));
            dns->push_back(make_v2_payload(3, latent, F_exp, true, true, v2_seed++, nullptr, 0.06f));
        }
        auto reg_stack = [&](const std::string & name, int rows, int cols,
                             std::shared_ptr<std::vector<std::vector<char>>> slices) {
            const size_t slot = slices->front().size();
            GgufTensor t;
            t.type = GGML_FITQ2_EXPS;
            t.ne = {uint64_t(cols), uint64_t(rows), uint64_t(n_exp)};
            t.bytes = uint64_t(slot) * uint64_t(n_exp);
            t.uniform_slices = true;
            t.read_slice_body = [slices, slot](uint64_t e, char * dst, size_t dst_b, bool) {
                CHK(e < uint64_t(n_exp) && dst_b == slot);
                std::memcpy(dst, (*slices)[size_t(e % slices->size())].data(), slot);
            };
            t.make_slice = [slices](uint64_t e) { CHK(e < uint64_t(n_exp)); return (*slices)[size_t(e % slices->size())]; };
            g.tensors[name] = std::move(t);
        };
        reg_stack(prefix + "ffn_up_exps.weight", F_exp, latent, ups);
        reg_stack(prefix + "ffn_down_exps.weight", latent, F_exp, dns);
        if (emit_shared_in) {
            const auto desc = make_a8_input_desc(latent, shared_s);
            GgufValue & v = g.kv["tqllm.a8." + prefix + "gate_input"];
            v.num = 7.0;
            v.str.assign(desc.data(), desc.size());
        }
    };

    // Global tensors (BF16 embeddings, FITQ2 fq6 output.weight with rot_out=false)
    add_bf16("token_embd.weight", V, D, 0.25f);
    add_fitq2("output.weight", GGML_FITQ2_FQ6, V, D, /*rot_out=*/false, nullptr, 0.08f);
    add_vec("output_norm.weight", D, 1.0f, 0.05f);
    add_vec("hc_head_read.weight", S, 0.5f, 0.05f);

    const bool is_gdp_blk[4] = {true, false, true, false};
    for (int b = 0; b < 4; ++b) {
        const std::string pl = "blk." + std::to_string(b) + ".";
        add_vec(pl + "attn_norm.weight", D, 1.0f, 0.05f);
        add_hc(pl, "attn");
        if (is_gdp_blk[b]) {
            const auto s_gdp = make_signs(D, v2_seed++);
            // b==0: uniform FQ5 (exercises gdp_qkvg_fused); b==2: mixed FQ5/FQ6 with shared in_signs (exercises unfused mixer_a8_share).
            const uint32_t tk = (b == 2) ? GGML_FITQ2_FQ6 : GGML_FITQ2_FQ5;
            add_fitq2(pl + "attn_q.weight", GGML_FITQ2_FQ5, gh * gdk, D, true, &s_gdp);
            add_fitq2(pl + "attn_k.weight", tk, gh * gr * gdk, D, true, &s_gdp);
            add_fitq2(pl + "attn_v.weight", GGML_FITQ2_FQ5, gh * gr * gdv, D, true, &s_gdp);
            add_fitq2(pl + "attn_gate.weight", tk, ginner, D, true, &s_gdp);
            add_fitq2(pl + "attn_output.weight", GGML_FITQ2_FQ5, D, ginner, true);
            add_bf16(pl + "ssm_alpha.weight", gh, D);
            add_bf16(pl + "ssm_beta.weight", gh * gr, D);
            auto ssm_a = rand_vec(gh, 0.3f);
            for (float & x : ssm_a) x = -std::exp(x);
            add_raw(pl + "ssm_a.weight", GGML_F32, {gh}, to_f32_bytes(ssm_a));
            add_vec(pl + "ssm_dt.bias", gh, 0.0f, 0.2f);
            add_vec(pl + "ssm_norm.weight", ginner, 1.0f, 0.05f);
            const int ch = gh * (gdk + gr * (gdk + gdv));
            add_raw(pl + "ssm_conv1d.weight", GGML_F32, {uint64_t(gck), uint64_t(ch)},
                    to_f32_bytes(rand_vec(size_t(ch * gck), 0.15f)));
        } else {
            const auto s_dsa = make_signs(D, v2_seed++);
            // b==1: uniform FQ6 (exercises dsa_qkv_fused); b==3: mixed FQ6/FQ5 with shared in_signs (exercises unfused mixer_a8_share).
            const uint32_t tk = (b == 3) ? GGML_FITQ2_FQ5 : GGML_FITQ2_FQ6;
            add_fitq2(pl + "attn_q.weight", GGML_FITQ2_FQ6, nh * hd, D, true, &s_dsa);
            add_fitq2(pl + "attn_k.weight", tk, hd, D, true, &s_dsa);
            add_fitq2(pl + "attn_v.weight", GGML_FITQ2_FQ6, hd, D, true, &s_dsa);
            add_fitq2(pl + "attn_output.weight", GGML_FITQ2_FQ6, D, nh * hd, true);
            add_vec(pl + "indexer.q_norm.weight", D, 1.0f, 0.05f);
            add_vec(pl + "indexer.q_norm.bias", D, 0.0f, 0.05f);
            add_vec(pl + "indexer.k_norm.weight", id, 1.0f, 0.05f);
            add_vec(pl + "indexer.k_norm.bias", id, 0.0f, 0.05f);
            add_bf16(pl + "indexer.attn_q_b.weight", ih * id, D);
            add_bf16(pl + "indexer.attn_k.weight", id, D);
            add_bf16(pl + "indexer.proj.weight", ih, D);
        }

        add_vec(pl + "ffn_norm.weight", D, 1.0f, 0.05f);
        add_hc(pl, "ffn");
        if (b == 0) {
            add_fitq2(pl + "ffn_up.weight", GGML_FITQ2_FQ5, ff_dense, D, true);
            add_fitq2(pl + "ffn_down.weight", GGML_FITQ2_FQ5, D, ff_dense, true);
        } else {
            add_hc(pl, "moe");
            add_vec(pl + "ffn_pre_exp_norm.weight", D, 1.0f, 0.05f);
            const auto s_pre = make_signs(D, v2_seed++);
            // b==1,2: uniform FQ5 (exercises moe_pre_fused); b==3: mixed FQ6/FQ5 with shared in_signs (exercises unfused moe_pre_a8_share).
            add_fitq2(pl + "ffn_gate_inp.weight", (b == 3) ? GGML_FITQ2_FQ6 : GGML_FITQ2_FQ5, n_exp, D, true, &s_pre);
            {
                auto bv = rand_vec(size_t(n_exp), 0.15f);
                // Keep a distinct top-8 bias band so A8 router quantization matches FP32 CPU top-K deterministically.
                for (int e = 0; e < 8; ++e) bv[size_t((e * 17 + b * 5) % n_exp)] += 0.6f + 0.12f * float(e);
                add_raw(pl + "exp_probs_b.bias", GGML_F32, {uint64_t(n_exp)}, to_f32_bytes(bv));
            }
            add_fitq2(pl + "ffn_latent_down.weight", GGML_FITQ2_FQ5, latent, D, true, &s_pre);
            add_fitq2(pl + "ffn_latent_up.weight", GGML_FITQ2_FQ5, D, latent, true);
            add_vec(pl + "ffn_routed_norm.weight", latent, 1.0f, 0.05f);
            add_fitq2(pl + "ffn_up_shexp.weight", GGML_FITQ2_FQ5, ff_sh, D, true);
            add_fitq2(pl + "ffn_down_shexp.weight", GGML_FITQ2_FQ5, D, ff_sh, true);
            add_fitq2_experts(pl, ff_exp_per_layer[b], /*emit_shared_in=*/all_shared_in || b != 3);
        }
    }

    // Embedded MTP head (mtp_ff_exp = 256, FITQ2 dense + routed experts)
    add_vec("mtp.enorm.weight", D, 1.0f, 0.05f);
    add_vec("mtp.hnorm.weight", D, 1.0f, 0.05f);
    add_fitq2("mtp.eh_proj.weight", GGML_FITQ2_FQ5, D, 2 * D, true);
    add_vec("mtp.final_norm.weight", D, 1.0f, 0.05f);
    const std::string mp = "mtp.0.";
    add_vec(mp + "attn_norm.weight", D, 1.0f, 0.05f);
    add_fitq2(mp + "attn_q.weight", GGML_FITQ2_FQ5, nh * hd, D, true);
    add_bf16(mp + "attn_k.weight", hd, D);
    add_bf16(mp + "attn_v.weight", hd, D);
    add_fitq2(mp + "attn_output.weight", GGML_FITQ2_FQ5, D, nh * hd, true);
    add_vec(mp + "indexer.q_norm.weight", D, 1.0f, 0.05f);
    add_vec(mp + "indexer.q_norm.bias", D, 0.0f, 0.05f);
    add_vec(mp + "indexer.k_norm.weight", id, 1.0f, 0.05f);
    add_vec(mp + "indexer.k_norm.bias", id, 0.0f, 0.05f);
    add_bf16(mp + "indexer.attn_q_b.weight", ih * id, D);
    add_bf16(mp + "indexer.attn_k.weight", id, D);
    add_bf16(mp + "indexer.proj.weight", ih, D);
    add_vec(mp + "ffn_norm.weight", D, 1.0f, 0.05f);
    add_bf16(mp + "ffn_gate_inp.weight", n_exp, D);
    add_vec(mp + "exp_probs_b.bias", n_exp, 0.0f, 0.05f);
    add_fitq2(mp + "ffn_latent_down.weight", GGML_FITQ2_FQ5, latent, D, true);
    add_fitq2(mp + "ffn_latent_up.weight", GGML_FITQ2_FQ5, D, latent, true);
    add_vec(mp + "ffn_routed_norm.weight", latent, 1.0f, 0.05f);
    add_fitq2(mp + "ffn_up_shexp.weight", GGML_FITQ2_FQ5, mtp_ff, D, true);
    add_fitq2(mp + "ffn_down_shexp.weight", GGML_FITQ2_FQ5, D, mtp_ff, true);
    add_fitq2_experts(mp, mtp_ff, /*emit_shared_in=*/true);
    return g;
}

std::vector<float> download_logits(const NemoChonkCuda & eng, int rows = 1) {
    std::vector<float> out(size_t(rows) * size_t(eng.vocab()));
    CHK(cudaMemcpy(out.data(), eng.logits(), out.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    return out;
}

void test_fitq2_nemochonk_end_to_end() {
    std::printf("-- test_fitq2_nemochonk_end_to_end --\n");
    GgufFile g = make_synthetic_fitq2_nemochonk();
    const NemoChonkConfig cfg = nemochonk_parse_config(g);
    CHK(cfg.layers[1].ff_exp == 128 && cfg.layers[2].ff_exp == 256 && cfg.layers[3].ff_exp == 128);
    CHK(cfg.shared_ff() == 256 && cfg.mtp_ff() == 384 && cfg.max_ff_exp() == 384);
    nemochonk_validate_schema(g, cfg);

    // Reject physical GGUF GGML_FITQ2_EXPS without make_slice.
    {
        GgufFile bad = g;
        bad.tensors["blk.1.ffn_up_exps.weight"].make_slice = nullptr;
        bool threw = false;
        try { nemochonk_validate_schema(bad, cfg); } catch (const std::exception &) { threw = true; }
        CHK(threw);
    }

    // Planner: zero phantom dequant_half, heterogeneous moe_slot_bytes, and consistent FITQ 2.0 scratch in both planners.
    const NemoChonkVramPlan plan = nemochonk_plan_vram(g, cfg, 256, /*with_mtp=*/true);
    CHK(plan.moe_slot_bytes.size() == 4u);
    CHK(plan.moe_slot_bytes[0] < plan.moe_slot_bytes[1]);  // pruned 128 < unpruned 256
    CHK(plan.moe_slot_bytes[2] == plan.moe_slot_bytes[0]); // pruned 128 == pruned 128
    CHK(plan.moe_slot_bytes[3] > plan.moe_slot_bytes[1]);  // MTP 384 > trunk 256
    const uint64_t f2_scr = nemochonk_fitq2_scratch_bytes(g, cfg, 256);
    CHK(f2_scr > 0u);
    const NemoChonkBudgetPlan bplan = nemochonk_plan_budget(g, cfg, 256, uint64_t(4) << 30, -1, /*with_mtp=*/true);
    CHK(bplan.fits && bplan.fixed_device_bytes > f2_scr);

    // 1. CPU reference BEFORE any CUDA weight_format() call (verifies pure-host FITQ 2.0 decoding in nemochonk_read_f32_tensor).
    const size_t V = size_t(cfg.vocab);
    const std::vector<uint32_t> prompt = {5, 17, 42, 99, 13, 200, 77, 8};
    NemoChonkCpuRef cpu(g, cfg);
    std::vector<float> cpu_pf_last;
    for (uint32_t tok : prompt) cpu_pf_last = cpu.step(int32_t(tok));

    // 2. Full-VRAM GPU engine (no MTP): check shared A8 masks (GDP + DSA + MoE-pre), unified workspace, zero phantom dequant_half, graph capture/replay, CPU parity.
    NemoChonkCuda gpu_full(g, cfg, 256, {0, uint32_t(cfg.n_layer)}, nullptr,
                           /*expert_budget=*/size_t(64) << 20, /*keep_free=*/size_t(64) << 20,
                           nullptr, /*shared_host_avail=*/0, /*enable_mtp=*/false, /*prompt_cache=*/false);
    CHK(gpu_full.a8_dense_ws != nullptr && gpu_full.a8_shared_act_buf != nullptr);
    CHK(gpu_full.a8_exp_act_ws != nullptr && gpu_full.a8_exp_extra_ws != nullptr);
    CHK(gpu_full.dequant_half == nullptr && gpu_full.i8_gemm == nullptr);
    CHK(gpu_full.local[0].gdp_qkvg_fused.p != nullptr && gpu_full.local[0].gdp_ab_fused.p != nullptr);
    CHK(gpu_full.local[1].dsa_qkv_fused.p != nullptr && gpu_full.local[1].moe_pre_fused.p != nullptr);
    CHK(gpu_full.local[2].gdp_qkvg_fused.p == nullptr && gpu_full.local[2].mixer_a8_share == 0x0fu);  // mixed-code GDP fallback
    CHK(gpu_full.local[3].dsa_qkv_fused.p == nullptr && gpu_full.local[3].mixer_a8_share == 0x07u);   // mixed-code DSA fallback
    CHK(gpu_full.local[3].moe_pre_fused.p == nullptr && gpu_full.local[3].moe_pre_a8_share);          // mixed-code MoE-pre fallback
    CHK(gpu_full.moe_a8_in_desc[0].meta != nullptr && gpu_full.moe_a8_in_desc[1].meta != nullptr &&
        gpu_full.moe_a8_in_desc[2].meta == nullptr);  // blk.1 & blk.2 shared, blk.3 unshared

    CHK(gpu_full.prefill_state(std::vector<uint32_t>(prompt.begin(), prompt.end() - 1), 0));
    const uint32_t tok0 = gpu_full.step(prompt.back(), uint32_t(prompt.size() - 1), /*sample=*/true, nullptr);
    const auto gpu_pf_logits = download_logits(gpu_full);
    const auto m_pf = compare_vecs(cpu_pf_last, gpu_pf_logits);
    std::printf("  prefill+step GPU vs CPU-F32: cosine=%.6f rel_rmse=%.6f max_abs=%.6f tok=%u\n",
                m_pf.cosine, m_pf.rel_rmse, m_pf.max_abs, tok0);
    CHK(m_pf.cosine > 0.995 && m_pf.rel_rmse < 0.10);

    // Preload full banks so CUDA decode graph captures + replays across the next 3 steps.
    gpu_full.preload_full_banks();
    std::vector<uint32_t> full_toks = {tok0};
    for (int s = 0; s < 3; ++s) {
        const uint32_t cur = full_toks.back();
        const uint32_t pos = uint32_t(prompt.size()) + uint32_t(s);
        const uint32_t nxt = gpu_full.step(cur, pos, true, nullptr);
        const auto cpu_step = cpu.step(int32_t(cur));
        const auto m_s = compare_vecs(cpu_step, download_logits(gpu_full));
        std::printf("  step %d GPU vs CPU-F32: cosine=%.6f rel_rmse=%.6f max_abs=%.6f tok=%u\n",
                    s, m_s.cosine, m_s.rel_rmse, m_s.max_abs, nxt);
        CHK(m_s.cosine > 0.995 && m_s.rel_rmse < 0.10);
        full_toks.push_back(nxt);
    }
    const auto gs = gpu_full.decode_graph_stats();
    std::printf("  decode graph stats: captures=%llu replays=%llu\n",
                (unsigned long long)gs.captures, (unsigned long long)gs.replays);
    CHK(gs.captures >= 1u && gs.replays >= 1u);

    // 3. Full-bank verify(n=4) (exercises full-bank A8 Dedup!) + partial commit(2) + subsequent step() matches fresh sequential decode.
    {
        NemoChonkCuda gpu_ver(g, cfg, 256, {0, uint32_t(cfg.n_layer)}, nullptr,
                              size_t(64) << 20, size_t(64) << 20, nullptr, 0, false, false);
        NemoChonkCuda gpu_seq(g, cfg, 256, {0, uint32_t(cfg.n_layer)}, nullptr,
                              size_t(64) << 20, size_t(64) << 20, nullptr, 0, false, false);
        gpu_ver.preload_full_banks();
        CHK(gpu_ver.prefill_state(prompt, 0));
        CHK(gpu_seq.prefill_state(prompt, 0));
        const uint32_t ver_ids[4] = {11, 22, 33, 44};
        uint32_t ver_out[4] = {};
        gpu_ver.verify(ver_ids, 4, uint32_t(prompt.size()), ver_out);
        gpu_ver.commit(2);  // keep positions 8 (id=11) and 9 (id=22), roll back 10 and 11
        const uint32_t after_ver = gpu_ver.step(55, uint32_t(prompt.size()) + 2u, true, nullptr);
        const auto log_ver = download_logits(gpu_ver);

        (void)gpu_seq.step(11, uint32_t(prompt.size()), false, nullptr);
        (void)gpu_seq.step(22, uint32_t(prompt.size()) + 1u, false, nullptr);
        const uint32_t after_seq = gpu_seq.step(55, uint32_t(prompt.size()) + 2u, true, nullptr);
        const auto log_seq = download_logits(gpu_seq);
        const auto mv = compare_vecs(log_seq, log_ver);
        std::printf("  verify(4)+commit(2)+step vs sequential: cosine=%.6f max_abs=%.6g tok=%u/%u\n",
                    mv.cosine, mv.max_abs, after_ver, after_seq);
        CHK(mv.cosine > 0.99999 && mv.max_abs < 1e-4 && after_ver == after_seq);
    }

    // 4. Partial-VRAM (6/128 slots per layer): exercises evictions, waves, n=20 grouped prefill (tight active_a), and super-window W=72!
    {
        // Size budget for ~6 slots per MoE layer (strictly < E=128 and >= K=2).
        const size_t part_budget = (plan.moe_slot_bytes[0] + plan.moe_slot_bytes[1] + plan.moe_slot_bytes[2]) * 6u;
        NemoChonkCuda gpu_part(g, cfg, 256, {0, uint32_t(cfg.n_layer)}, nullptr,
                               part_budget, size_t(64) << 20, nullptr, 0, false, false);
        CHK(gpu_part.any_partial_moe);
        for (int mi = 0; mi < 3; ++mi) CHK(gpu_part.bank->slots(mi) < cfg.n_expert && gpu_part.bank->slots(mi) >= cfg.n_expert_used);

        // 4a. n=20 chunked prefill (> kNemoChonkCpuSmallMax=16 -> resident-first grouped FITQ2 prefill!)
        std::vector<uint32_t> long_p(20);
        for (size_t i = 0; i < long_p.size(); ++i) long_p[i] = uint32_t((i * 19u + 7u) % uint32_t(V));
        NemoChonkCuda gpu_ref20(g, cfg, 256, {0, uint32_t(cfg.n_layer)}, nullptr,
                                size_t(64) << 20, size_t(64) << 20, nullptr, 0, false, false);
        const uint32_t t_ref = gpu_ref20.forward(long_p.data(), 0, int(long_p.size()), true, nullptr, true, false, false);
        const auto log_ref20 = download_logits(gpu_ref20);
        const uint32_t t_part = gpu_part.forward(long_p.data(), 0, int(long_p.size()), true, nullptr, true, false, false);
        const auto log_part20 = download_logits(gpu_part);
        const auto mp20 = compare_vecs(log_ref20, log_part20);
        std::printf("  partial-VRAM n=20 grouped prefill vs full-VRAM: cosine=%.6f rel_rmse=%.6g tok=%u/%u\n",
                    mp20.cosine, mp20.rel_rmse, t_part, t_ref);
        CHK(mp20.cosine > 0.9999 && mp20.rel_rmse < 1e-3 && t_part == t_ref);

        // 4a2. Single-chunk super-window (W=20 < 64, >= kNemoChonkSuperMinSingleChunkNvme=17) parity!
        const uint32_t t_sw20 = gpu_part.prefill_super_window(long_p.data(), 0, int(long_p.size()), true, false, false, false);
        const auto log_sw20 = download_logits(gpu_part);
        const auto msw20 = compare_vecs(log_ref20, log_sw20);
        std::printf("  partial-VRAM single-chunk SW (W=20) vs full-VRAM: cosine=%.6f rel_rmse=%.6g tok=%u/%u\n",
                    msw20.cosine, msw20.rel_rmse, t_sw20, t_ref);
        CHK(msw20.cosine > 0.9995 && msw20.rel_rmse < 0.03 && t_sw20 == t_ref);

        // 4b. Super-window prefill (W=72) directly exercising prefill_super_window with heterogeneous F_mi=128/256!
        std::vector<uint32_t> sw_p(72);
        for (size_t i = 0; i < sw_p.size(); ++i) sw_p[i] = uint32_t((i * 13u + 3u) % uint32_t(V));
        const uint32_t t_sw_ref = gpu_ref20.forward(sw_p.data(), 0, int(sw_p.size()), true, nullptr, true, false, false);
        const auto log_sw_ref = download_logits(gpu_ref20);
        const uint32_t t_sw_full = gpu_ref20.prefill_super_window(sw_p.data(), 0, int(sw_p.size()), true, false, false, false);
        const auto log_sw_full = download_logits(gpu_ref20);
        const uint32_t t_sw = gpu_part.prefill_super_window(sw_p.data(), 0, int(sw_p.size()), true, false, false, false);
        const auto log_sw = download_logits(gpu_part);
        const auto msw_pf = compare_vecs(log_sw_full, log_sw);
        const auto msw = compare_vecs(log_sw_ref, log_sw);
        std::printf("  partial-VRAM SW vs full-VRAM SW (W=72): cosine=%.6f max_abs=%.6g tok=%u/%u\n",
                    msw_pf.cosine, msw_pf.max_abs, t_sw, t_sw_full);
        std::printf("  partial-VRAM SW vs full-VRAM chunked (W=72): cosine=%.6f rel_rmse=%.6g tok=%u/%u\n",
                    msw.cosine, msw.rel_rmse, t_sw, t_sw_ref);
        CHK(msw_pf.cosine > 0.999999 && msw_pf.max_abs == 0.0 && t_sw == t_sw_full);
        CHK(msw.cosine > 0.999 && msw.rel_rmse < 0.03 && t_sw == t_sw_ref);

        // 4b2. All-shared FITQ2 super-window (arena whole_a8, whole_lat_h==nullptr) + skip_final_moe parity!
        {
            GgufFile g_all = make_synthetic_fitq2_nemochonk(/*all_shared_in=*/true);
            const NemoChonkConfig cfg_all = nemochonk_parse_config(g_all);
            NemoChonkCuda gpu_all_ref(g_all, cfg_all, 256, {0, uint32_t(cfg_all.n_layer)}, nullptr,
                                      size_t(64) << 20, size_t(64) << 20, nullptr, 0, false, false);
            NemoChonkCuda gpu_all_sw(g_all, cfg_all, 256, {0, uint32_t(cfg_all.n_layer)}, nullptr,
                                     part_budget, size_t(64) << 20, nullptr, 0, false, false);
            for (int mi = 0; mi < 3; ++mi) CHK(gpu_all_sw.moe_a8_in_desc[size_t(mi)].meta != nullptr);
            const uint32_t t_a_ref = gpu_all_ref.forward(sw_p.data(), 0, int(sw_p.size()), true, nullptr, true, false, false);
            const auto log_a_ref = download_logits(gpu_all_ref);
            const uint32_t t_a_sw = gpu_all_sw.prefill_super_window(sw_p.data(), 0, int(sw_p.size()), true, false, false, false);
            const auto log_a_sw = download_logits(gpu_all_sw);
            const auto ma = compare_vecs(log_a_ref, log_a_sw);
            CHK(ma.cosine > 0.999 && ma.rel_rmse < 0.03 && t_a_sw == t_a_ref);

            // do_sample=false, ingest_mtp=false exercises skip_final_moe==true on the last MoE layer, followed by step().
            (void)gpu_all_sw.prefill_super_window(sw_p.data(), 0, int(sw_p.size()) - 1, false, false, false, false);
            const uint32_t t_skip = gpu_all_sw.step(sw_p.back(), uint32_t(sw_p.size() - 1), true, nullptr);
            const auto log_skip = download_logits(gpu_all_sw);
            const auto ms = compare_vecs(log_a_ref, log_skip);
            std::printf("  all-shared FITQ2 arena_a8 SW + skip_final_moe (W=72): sw_cos=%.6f skip_cos=%.6f tok=%u/%u/%u\n",
                        ma.cosine, ms.cosine, t_a_ref, t_a_sw, t_skip);
            CHK(ms.cosine > 0.999 && ms.rel_rmse < 0.03 && t_skip == t_a_ref);
        }

        // 4c. Partial-VRAM PerLayerGraphRunner decode + verify parity vs eager (decode_graph_stats stays 0, layer_graph_stats replays > 0).
        NemoChonkCuda gpu_peag(g, cfg, 256, {0, uint32_t(cfg.n_layer)}, nullptr,
                               part_budget, size_t(64) << 20, nullptr, 0, false, false);
        gpu_peag.set_decode_graphs_disabled(true);
        CHK(gpu_part.prefill_state(prompt, 0) && gpu_peag.prefill_state(prompt, 0));
        uint32_t tok_lg = prompt.back(), tok_eg = prompt.back();
        for (int s = 0; s < 4; ++s) {
            const uint32_t p = uint32_t(prompt.size()) + uint32_t(s);
            tok_lg = gpu_part.step(tok_lg, p, true, nullptr);
            tok_eg = gpu_peag.step(tok_eg, p, true, nullptr);
            const auto ml = compare_vecs(download_logits(gpu_peag), download_logits(gpu_part));
            CHK(tok_lg == tok_eg && ml.max_abs == 0.0);
        }
        const auto plgs_dec = gpu_part.layer_graph_stats();
        CHK(plgs_dec.captures > 0u && plgs_dec.replays > 0u);
        const uint32_t vp[3] = {12, 34, 56};
        uint32_t vo_lg[3] = {}, vo_eg[3] = {};
        for (int r = 0; r < 3; ++r) {
            const uint32_t p = uint32_t(prompt.size()) + 4u + uint32_t(r * 2);
            gpu_part.verify(vp, 3, p, vo_lg);
            gpu_peag.verify(vp, 3, p, vo_eg);
            for (int t = 0; t < 3; ++t) CHK(vo_lg[t] == vo_eg[t]);
            gpu_part.commit(2);
            gpu_peag.commit(2);
        }
        const auto pgs = gpu_part.decode_graph_stats();
        const auto plgs = gpu_part.layer_graph_stats();
        std::printf("  partial-VRAM layer graphs: captures=%llu replays=%llu (dec=%llu ver=%llu) live=%zu (full_step replays=%llu)\n",
                    (unsigned long long)plgs.captures, (unsigned long long)plgs.replays,
                    (unsigned long long)plgs_dec.replays, (unsigned long long)(plgs.replays - plgs_dec.replays),
                    plgs.live_execs, (unsigned long long)pgs.replays);
        CHK(pgs.captures == 0u && pgs.replays == 0u && pgs.live_execs == 0u);
        CHK(plgs.replays > plgs_dec.replays && plgs.live_execs > 0u);

        // 4d. Selective graph invalidation: clear_bank_decode_graphs() preserves all partial-VRAM graphs;
        //     clear_dsa_decode_graphs() clears only sparse DSA graphs while keeping GDP/post/head graphs live.
        {
            const auto before_bank = gpu_part.layer_graph_stats();
            gpu_part.clear_bank_decode_graphs();
            const auto after_bank = gpu_part.layer_graph_stats();
            CHK(after_bank.live_execs == before_bank.live_execs &&
                after_bank.invalidations == before_bank.invalidations);
            const uint32_t p_next = uint32_t(prompt.size()) + 10u;
            const uint32_t t_lg_p = gpu_part.step(tok_lg, p_next, true, nullptr);
            const uint32_t t_eg_p = gpu_peag.step(tok_eg, p_next, true, nullptr);
            CHK(t_lg_p == t_eg_p && compare_vecs(download_logits(gpu_peag), download_logits(gpu_part)).max_abs == 0.0);
            CHK(gpu_part.layer_graph_stats().replays > after_bank.replays);

            // Cross sparse DSA boundary (pos >= idx_top_k=4) so both sparse DSA and non-sparse GDP/post/head graphs are live.
            std::vector<uint32_t> sp_p(34);
            for (size_t i = 0; i < sp_p.size(); ++i) sp_p[i] = uint32_t((i * 7u + 9u) % uint32_t(V));
            CHK(gpu_part.prefill_state(sp_p, 0));
            CHK(gpu_peag.prefill_state(sp_p, 0));
            (void)gpu_part.step(15u, uint32_t(sp_p.size()), true, nullptr);
            (void)gpu_peag.step(15u, uint32_t(sp_p.size()), true, nullptr);
            (void)gpu_part.step(16u, uint32_t(sp_p.size()) + 1u, true, nullptr);
            (void)gpu_peag.step(16u, uint32_t(sp_p.size()) + 1u, true, nullptr);
            const auto before_dsa = gpu_part.layer_graph_stats();
            gpu_part.clear_dsa_decode_graphs();
            const auto after_dsa = gpu_part.layer_graph_stats();
            CHK(after_dsa.live_execs > 0u && after_dsa.live_execs < before_dsa.live_execs &&
                after_dsa.invalidations == before_dsa.invalidations + 1u);
            const uint32_t t_post_dsa = gpu_part.step(17u, uint32_t(sp_p.size()) + 2u, true, nullptr);
            const uint32_t t_peag_dsa = gpu_peag.step(17u, uint32_t(sp_p.size()) + 2u, true, nullptr);
            CHK(t_post_dsa == t_peag_dsa && compare_vecs(download_logits(gpu_peag), download_logits(gpu_part)).max_abs == 0.0);
            std::printf("  selective invalidation: bank_clear kept=%zu/%zu, dsa_clear kept=%zu/%zu (post-clear parity EXACT)\n",
                        after_bank.live_execs, before_bank.live_execs,
                        after_dsa.live_execs, before_dsa.live_execs);
        }
    }

    // 5. Native MTP speculative generation: greedy + host-sampled adaptive + partial-VRAM MTP graphs!
    {
        NemoChonkCuda gpu_trunk(g, cfg, 256, {0, uint32_t(cfg.n_layer)}, nullptr,
                                size_t(64) << 20, size_t(64) << 20, nullptr, 0, false, false);
        NemoChonkCuda gpu_mtp(g, cfg, 256, {0, uint32_t(cfg.n_layer)}, nullptr,
                              size_t(64) << 20, size_t(64) << 20, nullptr, 0, /*enable_mtp=*/true, false);
        CHK(gpu_mtp.mtp.loaded && gpu_mtp.moe_a8_in_desc.size() == 4u && gpu_mtp.moe_a8_in_desc[3].meta != nullptr);
        gpu_trunk.set_ignore_eos(true);
        gpu_mtp.set_ignore_eos(true);
        const auto tok_trunk = gpu_trunk.generate_spec(prompt, 6, 0, nullptr);
        uint64_t stats[5] = {};
        const auto tok_mtp = gpu_mtp.generate_spec(prompt, 6, 3, stats);
        const auto mlgs = gpu_mtp.layer_graph_stats();
        std::printf("  MTP generate_spec(6, d=3): steps=%llu drafted=%llu accepted=%llu mtp_lg_replays=%llu\n",
                    (unsigned long long)stats[0], (unsigned long long)stats[1], (unsigned long long)stats[2],
                    (unsigned long long)mlgs.replays);
        CHK(tok_trunk.size() == 6u && tok_mtp == tok_trunk && mlgs.replays > 0u);

        // Adaptive host-sampled drafting (drafts=-1, top_k=16 -> exercises pinned_logits + CPU softmax prob in pick_draft)
        gpu_trunk.set_sampling(0.8f, 0.9f, 16, 42u);
        gpu_mtp.set_sampling(0.8f, 0.9f, 16, 42u);
        const auto samp_trunk = gpu_trunk.generate_spec(prompt, 5, 0, nullptr);
        const auto samp_mtp = gpu_mtp.generate_spec(prompt, 5, -1, stats);
        CHK(samp_trunk.size() == 5u && samp_mtp == samp_trunk);

        // Partial-VRAM MTP (6/128 slots per layer, including MTP layer) + crossing sparse DSA boundary (idx_top_k=32):
        const size_t part_mtp_budget =
            (plan.moe_slot_bytes[0] + plan.moe_slot_bytes[1] + plan.moe_slot_bytes[2] + plan.moe_slot_bytes[3]) * 6u;
        NemoChonkCuda gpu_pmtp(g, cfg, 256, {0, uint32_t(cfg.n_layer)}, nullptr,
                               part_mtp_budget, size_t(64) << 20, nullptr, 0, /*enable_mtp=*/true, false);
        gpu_trunk.set_sampling(0.0f, 1.0f, 0, 0u);
        gpu_pmtp.set_ignore_eos(true);
        std::vector<uint32_t> sp_prompt(30);
        for (size_t i = 0; i < sp_prompt.size(); ++i) sp_prompt[i] = uint32_t((i * 11u + 5u) % uint32_t(V));
        const auto sp_ref = gpu_trunk.generate_spec(sp_prompt, 8, 0, nullptr);
        const auto sp_pmtp = gpu_pmtp.generate_spec(sp_prompt, 8, 3, stats);
        const auto pmlgs = gpu_pmtp.layer_graph_stats();
        std::printf("  partial-VRAM MTP across DSA sparse boundary: replays=%llu invalidations=%llu\n",
                    (unsigned long long)pmlgs.replays, (unsigned long long)pmlgs.invalidations);
        CHK(sp_ref.size() == 8u && sp_pmtp == sp_ref && pmlgs.replays > 0u);

        // 5b. Graphed multi-token MTP catch-up (bn = 1..kNemoChonkVerifyMax) + in-graph MtpGreedyOp::ArgmaxProb/Argmax
        //     parity vs eager across dense (kv_pos + bn <= idx_top_k=4) and sparse (kv_pos + bn > 4) DSA,
        //     plus adaptive Tier-0 greedy rollout non-thrashing check, for both full-VRAM & partial-VRAM MTP!
        auto verify_mtp_bn_graphs = [&](bool partial_vram) {
            const size_t bud = partial_vram ? part_mtp_budget : (size_t(64) << 20);
            NemoChonkCuda mg_eng(g, cfg, 256, {0, uint32_t(cfg.n_layer)}, nullptr,
                                 bud, size_t(64) << 20, nullptr, 0, /*enable_mtp=*/true, false);
            NemoChonkCuda me_eng(g, cfg, 256, {0, uint32_t(cfg.n_layer)}, nullptr,
                                 bud, size_t(64) << 20, nullptr, 0, /*enable_mtp=*/true, false);
            me_eng.set_decode_graphs_disabled(true);
            if (!partial_vram) {
                mg_eng.preload_full_banks();
                me_eng.preload_full_banks();
            }
            // Seed MTP KV cache through pos = 44 (> idx_top_k = 4) via prefill.
            std::vector<uint32_t> seed_p(46);
            for (size_t i = 0; i < seed_p.size(); ++i) seed_p[i] = uint32_t((i * 13u + 3u) % uint32_t(V));
            (void)mg_eng.forward(seed_p.data(), 0, int(seed_p.size()), true, nullptr, true, false, false, true);
            (void)me_eng.forward(seed_p.data(), 0, int(seed_p.size()), true, nullptr, true, false, false, true);

            const size_t H = size_t(cfg.hidden);
            std::vector<float> h_rows(size_t(kNemoChonkVerifyMax) * H);
            for (size_t i = 0; i < h_rows.size(); ++i) h_rows[i] = 0.05f * std::sin(float(i) * 0.13f);
            CHK(cudaMemcpy(mg_eng.mtp.h_in, h_rows.data(), h_rows.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
            CHK(cudaMemcpy(me_eng.mtp.h_in, h_rows.data(), h_rows.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

            const uint32_t toks_set[3][kNemoChonkVerifyMax] = {
                {9, 27, 45, 63, 12, 34, 56, 78},
                {14, 31, 52, 71, 19, 41, 62, 83},
                {21, 39, 58, 77, 25, 48, 69, 91},
            };
            auto run_pair = [&](int kv_p, int bn, const uint32_t * tk, NemoChonkCuda::MtpGreedyOp gop) {
                mg_eng.run_mtp_layer(mg_eng.mtp.h_in, tk, kv_p, bn, false, mg_eng.mtp.h_cur, true, -1, gop);
                me_eng.run_mtp_layer(me_eng.mtp.h_in, tk, kv_p, bn, false, me_eng.mtp.h_cur, true, -1, gop);
                mg_eng.synchronize();
                me_eng.synchronize();
                const auto ml = compare_vecs(download_logits(me_eng), download_logits(mg_eng));
                std::vector<float> hg(H), he(H);
                CHK(cudaMemcpy(hg.data(), mg_eng.mtp.h_cur, H * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                CHK(cudaMemcpy(he.data(), me_eng.mtp.h_cur, H * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                CHK(ml.max_abs == 0.0 && compare_vecs(he, hg).max_abs == 0.0);
                CHK(mg_eng.pinned_next_tokens[0] == me_eng.pinned_next_tokens[0]);
                if (gop == NemoChonkCuda::MtpGreedyOp::ArgmaxProb) {
                    CHK(mg_eng.mtp.h_draft_prob[0] > 0.0f && mg_eng.mtp.h_draft_prob[0] <= 1.0f);
                    CHK(mg_eng.mtp.h_draft_prob[0] == me_eng.mtp.h_draft_prob[0]);
                }
            };
            auto check_slot = [&](int bn) {
                const auto & slot = mg_eng.decode_graphs.mtp_graphs[size_t(bn - 1)];
                if (partial_vram) {
                    CHK(slot.pre.live() && slot.post.live());
                } else {
                    CHK(slot.pre.live() && !slot.post.live());
                }
            };

            // Dense DSA (kv_p + bn <= idx_top_k=4): 3 reps (warmup -> capture -> replay with advancing kv_p where room allows).
            const uint64_t r_dense0 = mg_eng.layer_graph_stats().replays;
            for (int bn = 1; bn <= 3; ++bn) {
                for (int rep = 0; rep < 3; ++rep) {
                    const int kv_p = std::min(1 + rep, 4 - bn);
                    run_pair(kv_p, bn, toks_set[rep], NemoChonkCuda::MtpGreedyOp::ArgmaxProb);
                }
                check_slot(bn);
            }
            const uint64_t r_dense1 = mg_eng.layer_graph_stats().replays;
            CHK(r_dense1 >= r_dense0 + 3u);

            // Sparse DSA (kv_p + bn > idx_top_k=4) across bn = 1..4 and bn = kNemoChonkVerifyMax (8): 3 reps at distinct kv_p.
            const uint64_t r_sparse0 = mg_eng.layer_graph_stats().replays;
            for (int bn : {1, 2, 3, 4, kNemoChonkVerifyMax}) {
                for (int rep = 0; rep < 3; ++rep) {
                    run_pair(10 + rep * 2, bn, toks_set[rep], NemoChonkCuda::MtpGreedyOp::ArgmaxProb);
                }
                check_slot(bn);
            }
            const uint64_t r_sparse1 = mg_eng.layer_graph_stats().replays;
            CHK(r_sparse1 >= r_sparse0 + 5u);

            // MtpGreedyOp::Argmax (non-adaptive greedy): 3 reps -> warmup -> capture -> replay.
            const uint64_t r_arg0 = mg_eng.layer_graph_stats().replays;
            for (int rep = 0; rep < 3; ++rep) {
                run_pair(20 + rep * 2, 2, toks_set[rep], NemoChonkCuda::MtpGreedyOp::Argmax);
            }
            const uint64_t r_arg1 = mg_eng.layer_graph_stats().replays;
            CHK(r_arg1 >= r_arg0 + 1u);

            // Selective bank clear must drop full-GPU MTP graphs but keep partial-VRAM MTP graphs alive.
            const auto st_pre_clr = mg_eng.layer_graph_stats();
            mg_eng.clear_bank_decode_graphs();
            const auto st_post_clr = mg_eng.layer_graph_stats();
            if (partial_vram) {
                CHK(st_post_clr.live_execs == st_pre_clr.live_execs &&
                    st_post_clr.invalidations == st_pre_clr.invalidations);
                // Sparse DSA clear clears sparse mg.pre while preserving mg.post!
                mg_eng.clear_dsa_decode_graphs();
                CHK(!mg_eng.decode_graphs.mtp_graphs[0].pre.live() && mg_eng.decode_graphs.mtp_graphs[0].post.live());
            } else {
                CHK(st_post_clr.live_execs == 0u && !mg_eng.decode_graphs.mtp_graphs[0].pre.live());
            }

            // Adaptive Tier-0 greedy drafting (`drafts=0` -> adaptive auto) must NOT thrash MTP graph slots across steps.
            mg_eng.set_ignore_eos(true);
            me_eng.set_ignore_eos(true);
            const auto adapt_g = mg_eng.generate_spec(sp_prompt, 12, 0, stats);
            const auto adapt_e = me_eng.generate_spec(sp_prompt, 12, 0, stats);
            CHK(adapt_g == adapt_e && stats[1] > 0u);
            const auto inv_mid = mg_eng.layer_graph_stats().invalidations;
            const auto rep_mid = mg_eng.layer_graph_stats().replays;
            // Second adaptive run on already-warmed graphs must replay without recurring evictions.
            const auto adapt_g2 = mg_eng.generate_spec(sp_prompt, 12, 0, stats);
            CHK(adapt_g2 == adapt_e);
            const auto st_end = mg_eng.layer_graph_stats();
            CHK(st_end.replays > rep_mid && st_end.invalidations == inv_mid);
            // Also verify autoregressive rollout slot `mtp_graphs[kNemoChonkVerifyMax]` (h_in == mtp.h_cur) captures & replays.
            const auto r_roll0 = mg_eng.layer_graph_stats().replays;
            for (int rep = 0; rep < 3; ++rep) {
                mg_eng.run_mtp_layer(mg_eng.mtp.h_cur, &toks_set[rep][0], 10 + rep, 1, false,
                                     mg_eng.mtp.h_cur, true, -1, NemoChonkCuda::MtpGreedyOp::ArgmaxProb);
                me_eng.run_mtp_layer(me_eng.mtp.h_cur, &toks_set[rep][0], 10 + rep, 1, false,
                                     me_eng.mtp.h_cur, true, -1, NemoChonkCuda::MtpGreedyOp::ArgmaxProb);
                mg_eng.synchronize();
                me_eng.synchronize();
                CHK(mg_eng.pinned_next_tokens[0] == me_eng.pinned_next_tokens[0]);
                CHK(compare_vecs(download_logits(me_eng), download_logits(mg_eng)).max_abs == 0.0);
            }
            CHK(mg_eng.layer_graph_stats().replays >= r_roll0 + 1u &&
                mg_eng.decode_graphs.mtp_graphs[size_t(kNemoChonkVerifyMax)].pre.live());
            std::printf("  MTP bn=1..%d graphed catch-up + ArgmaxProb/Argmax + adaptive non-thrash (%s): EXACT\n",
                        kNemoChonkVerifyMax, partial_vram ? "partial-VRAM" : "full-VRAM");
        };
        verify_mtp_bn_graphs(/*partial_vram=*/false);
        verify_mtp_bn_graphs(/*partial_vram=*/true);

        // 5c. Full-VRAM MTP (128/128) alongside partial trunk layer 1 (shared_host_avail=1 forces spill spread=3.75):
        //     verifies cold full-capacity MTP bank BEFORE preload, full_gpu MTP AFTER preload, and mixed selective bank clear.
        {
            const size_t mix_bud =
                (plan.moe_slot_bytes[0] + plan.moe_slot_bytes[2] + plan.moe_slot_bytes[3]) * size_t(cfg.n_expert) +
                plan.moe_slot_bytes[1] * 80u;
            NemoChonkCuda gpu_mix(g, cfg, 256, {0, uint32_t(cfg.n_layer)}, nullptr,
                                  mix_bud, size_t(64) << 20, nullptr, /*shared_host_avail=*/1,
                                  /*enable_mtp=*/true, false);
            CHK(gpu_mix.any_partial_moe);
            CHK(gpu_mix.bank->slots(3) == cfg.n_expert && gpu_mix.bank->slots(1) < cfg.n_expert);
            gpu_mix.set_ignore_eos(true);
            // Cold full-capacity MTP bank (before preload_full_banks) must produce exact tokens.
            const auto mix_cold = gpu_mix.generate_spec(sp_prompt, 6, 3, stats);
            CHK(mix_cold.size() == 6u && std::equal(mix_cold.begin(), mix_cold.end(), sp_ref.begin()));

            // Preload full-capacity banks (MTP -> 128/128 full_gpu, trunk layer 1 remains partial) and verify graphs.
            gpu_mix.preload_full_banks();
            CHK(gpu_mix.try_activate_full_bank(3) && !gpu_mix.try_activate_full_bank(1));
            const auto mix_toks = gpu_mix.generate_spec(sp_prompt, 8, 3, stats);
            CHK(mix_toks == sp_ref);
            const bool mtp_full_live =
                (gpu_mix.decode_graphs.mtp_graphs[0].pre.live() && !gpu_mix.decode_graphs.mtp_graphs[0].post.live()) ||
                (gpu_mix.decode_graphs.mtp_graphs[size_t(kNemoChonkVerifyMax)].pre.live() &&
                 !gpu_mix.decode_graphs.mtp_graphs[size_t(kNemoChonkVerifyMax)].post.live());
            CHK(mtp_full_live);
            // Mixed full+partial selective bank clear drops full-VRAM MTP graphs while keeping partial trunk graphs alive.
            const auto mix_pre = gpu_mix.layer_graph_stats();
            gpu_mix.clear_bank_decode_graphs();
            const auto mix_post = gpu_mix.layer_graph_stats();
            CHK(mix_post.live_execs > 0u && mix_post.live_execs < mix_pre.live_execs &&
                !gpu_mix.decode_graphs.mtp_graphs[0].pre.live() &&
                !gpu_mix.decode_graphs.mtp_graphs[size_t(kNemoChonkVerifyMax)].pre.live());
            std::printf("  full-VRAM MTP + partial trunk (slots=%d/%d/%d, mtp=%d): EXACT (cold + preload + mixed clear %zu/%zu)\n",
                        gpu_mix.bank->slots(0), gpu_mix.bank->slots(1), gpu_mix.bank->slots(2), gpu_mix.bank->slots(3),
                        mix_post.live_execs, mix_pre.live_execs);
        }
    }

    // 6. HostTier + CPU-lane FITQ2 `cpu_x_ev` graph capture/replay parity with changing latent inputs.
    if (tqllm::cpu::fitq2_cpu_fast() && tqllm::HostTierCpuExec::default_threads() > 0) {
        constexpr int Vh = 128, Dh = 256, Sh = 3, nhh = 2, hdh = 128, ihh = 2, idh = 16, itkh = 4;
        // L=1024, F=2048, K=3 crosses FITQ2 v2_decode_splits(2048, 1024, n*K, 1) between subset waves (<=8 -> 2)
        // and full n=4 verify (12 -> 1), while n_exph=48 enables 1-chunk HostTier eviction-pressure testing.
        static constexpr int n_exph = 48, k_usedh = 3, lh = 1024, ff_exph = 2048, ff_shh = 256;
        GgufFile gh;
        gh.kv["general.architecture"].str = "nemochonk";
        gh.kv["nemochonk.block_count"].num = 2.0;
        gh.kv["nemochonk.context_length"].num = 128.0;
        gh.kv["nemochonk.embedding_length"].num = double(Dh);
        gh.kv["nemochonk.vocab_size"].num = double(Vh);
        gh.kv["nemochonk.attention.head_count"].num = double(nhh);
        gh.kv["nemochonk.attention.head_count_kv"].arr = {1.0, 1.0};
        gh.kv["nemochonk.attention.key_length"].num = double(hdh);
        gh.kv["nemochonk.attention.value_length"].num = double(hdh);
        gh.kv["nemochonk.attention.layer_norm_rms_epsilon"].num = 1e-5;
        gh.kv["nemochonk.attention.layer_norm_epsilon"].num = 1e-6;
        gh.kv["nemochonk.attention.indexer.head_count"].num = double(ihh);
        gh.kv["nemochonk.attention.indexer.key_length"].num = double(idh);
        gh.kv["nemochonk.attention.indexer.top_k"].num = double(itkh);
        gh.kv["nemochonk.hyper_connection.count"].num = double(Sh);
        gh.kv["nemochonk.feed_forward_length"].arr = {0.0, 0.0};
        gh.kv["nemochonk.expert_feed_forward_length"].arr = {double(ff_exph), double(ff_exph)};
        gh.kv["nemochonk.expert_shared_feed_forward_length"].num = double(ff_shh);
        gh.kv["nemochonk.expert_count"].num = double(n_exph);
        gh.kv["nemochonk.expert_used_count"].num = double(k_usedh);
        gh.kv["nemochonk.expert_shared_count"].num = 1.0;
        gh.kv["nemochonk.moe_latent_size"].num = double(lh);
        gh.kv["nemochonk.expert_weights_scale"].num = 2.0;
        gh.kv["nemochonk.expert_weights_norm"].num = 1.0;
        gh.kv["nemochonk.router_bias_space"].str = "score";
        gh.kv["nemochonk.squared_relu_tanh_clamp_scale"].num = 16.0;
        gh.kv["tokenizer.ggml.eos_token_id"].num = 2.0;

        std::mt19937 rngh(0x7c1234u);
        auto rvh = [&](size_t n, float sc) {
            std::uniform_real_distribution<float> d(-sc, sc);
            std::vector<float> v(n);
            for (float & x : v) x = d(rngh);
            return v;
        };
        uint32_t sh_seed = 9000u;
        auto put_raw = [&](const std::string & name, uint32_t ty, std::vector<uint64_t> ne, std::vector<char> b) {
            GgufTensor t;
            t.type = ty; t.ne = std::move(ne); t.bytes = b.size();
            auto h = std::make_shared<std::vector<char>>(std::move(b));
            t.make = [h] { return *h; };
            gh.tensors[name] = std::move(t);
        };
        auto put_vec = [&](const std::string & name, int n, float bias, float sc) {
            auto v = rvh(size_t(n), sc);
            for (float & x : v) x += bias;
            put_raw(name, GGML_F32, {uint64_t(n)}, to_f32_bytes(v));
        };
        auto put_bf16 = [&](const std::string & name, int r, int c, float sc = 0.08f) {
            put_raw(name, GGML_BF16, {uint64_t(c), uint64_t(r)}, to_bf16_bytes(rvh(size_t(r) * size_t(c), sc)));
        };
        auto put_fq = [&](const std::string & name, uint32_t ty, int r, int c, bool ro) {
            const uint8_t code = (ty == GGML_FITQ2_FQ5) ? 5u : kFitqCodeFq6;
            put_raw(name, ty, {uint64_t(c), uint64_t(r)}, make_v2_payload(code, r, c, ro, false, sh_seed++, nullptr, 0.06f));
        };
        put_bf16("token_embd.weight", Vh, Dh, 0.25f);
        put_fq("output.weight", GGML_FITQ2_FQ6, Vh, Dh, false);
        put_vec("output_norm.weight", Dh, 1.0f, 0.05f);
        put_vec("hc_head_read.weight", Sh, 0.5f, 0.05f);
        for (int b = 0; b < 2; ++b) {
            const std::string pl = "blk." + std::to_string(b) + ".";
            put_vec(pl + "attn_norm.weight", Dh, 1.0f, 0.05f);
            for (const std::string & k : {"attn", "ffn", "moe"}) {
                put_vec(pl + "hc_" + k + "_read.weight", Sh, 0.5f, 0.08f);
                if (k != "moe") {
                    put_vec(pl + "hc_" + k + "_write.weight", Sh, 1.0f, 0.08f);
                    std::vector<float> m(Sh * Sh, 0.0f);
                    for (int s = 0; s < Sh; ++s) m[size_t(s * Sh + s)] = 0.95f;
                    put_raw(pl + "hc_" + k + "_mix.weight", GGML_F32, {Sh, Sh}, to_f32_bytes(m));
                }
            }
            put_fq(pl + "attn_q.weight", GGML_FITQ2_FQ6, nhh * hdh, Dh, true);
            put_fq(pl + "attn_k.weight", GGML_FITQ2_FQ6, hdh, Dh, true);
            put_fq(pl + "attn_v.weight", GGML_FITQ2_FQ6, hdh, Dh, true);
            put_fq(pl + "attn_output.weight", GGML_FITQ2_FQ6, Dh, nhh * hdh, true);
            put_bf16(pl + "indexer.attn_k.weight", idh, Dh);
            put_bf16(pl + "indexer.proj.weight", ihh, Dh);
            put_bf16(pl + "indexer.attn_q_b.weight", ihh * idh, Dh);
            put_vec(pl + "indexer.q_norm.weight", Dh, 1.0f, 0.05f);
            put_vec(pl + "indexer.q_norm.bias", Dh, 0.0f, 0.02f);
            put_vec(pl + "indexer.k_norm.weight", idh, 1.0f, 0.05f);
            put_vec(pl + "indexer.k_norm.bias", idh, 0.0f, 0.02f);
            put_vec(pl + "ffn_norm.weight", Dh, 1.0f, 0.05f);
            put_vec(pl + "ffn_pre_exp_norm.weight", Dh, 1.0f, 0.05f);
            put_bf16(pl + "ffn_gate_inp.weight", n_exph, Dh, 0.25f);
            put_vec(pl + "exp_probs_b.bias", n_exph, 0.0f, 0.1f);
            put_fq(pl + "ffn_latent_down.weight", GGML_FITQ2_FQ5, lh, Dh, true);
            put_fq(pl + "ffn_latent_up.weight", GGML_FITQ2_FQ5, Dh, lh, true);
            put_vec(pl + "ffn_routed_norm.weight", lh, 1.0f, 0.05f);
            put_fq(pl + "ffn_up_shexp.weight", GGML_FITQ2_FQ5, ff_shh, Dh, true);
            put_fq(pl + "ffn_down_shexp.weight", GGML_FITQ2_FQ5, Dh, ff_shh, true);

            const auto shared_s = make_signs(lh, sh_seed++);
            auto ups = std::make_shared<std::vector<std::vector<char>>>();
            auto dns = std::make_shared<std::vector<std::vector<char>>>();
            for (int e = 0; e < 4; ++e) {
                ups->push_back(make_v2_payload(3, ff_exph, lh, true, true, sh_seed++, &shared_s, 0.06f));
                dns->push_back(make_v2_payload(3, lh, ff_exph, true, true, sh_seed++, nullptr, 0.06f));
            }
            auto put_exp = [&](const std::string & nm, int r, int c, auto sl) {
                const size_t sb = sl->front().size();
                GgufTensor t;
                t.type = GGML_FITQ2_EXPS;
                t.ne = {uint64_t(c), uint64_t(r), uint64_t(n_exph)};
                t.bytes = uint64_t(sb) * uint64_t(n_exph);
                t.uniform_slices = true;
                t.read_slice_body = [sl, sb](uint64_t e, char * dst, size_t dst_b, bool) {
                    CHK(e < uint64_t(n_exph) && dst_b == sb);
                    std::memcpy(dst, (*sl)[size_t(e % sl->size())].data(), sb);
                };
                t.make_slice = [sl](uint64_t e) { CHK(e < uint64_t(n_exph)); return (*sl)[size_t(e % sl->size())]; };
                gh.tensors[nm] = std::move(t);
            };
            put_exp(pl + "ffn_up_exps.weight", ff_exph, lh, ups);
            put_exp(pl + "ffn_down_exps.weight", lh, ff_exph, dns);
            const auto desc = make_a8_input_desc(lh, shared_s);
            GgufValue & dv = gh.kv["tqllm.a8." + pl + "gate_input"];
            dv.num = 7.0;
            dv.str.assign(desc.data(), desc.size());
        }
        const auto cfgh = nemochonk_parse_config(gh);
        const auto planh = nemochonk_plan_vram(gh, cfgh, 128, /*with_mtp=*/false);
        const size_t ht_bud = (planh.moe_slot_bytes[0] + planh.moe_slot_bytes[1]) * 4u;  // 4/32 slots -> forces CPU misses
        NemoChonkCuda ht_g(gh, cfgh, 128, {0, 2}, nullptr, ht_bud, size_t(64) << 20, nullptr, 0, false, false);
        NemoChonkCuda ht_e(gh, cfgh, 128, {0, 2}, nullptr, ht_bud, size_t(64) << 20, nullptr, 0, false, false);
        ht_e.set_decode_graphs_disabled(true);
        ht_g.fit_host_tier();
        ht_e.fit_host_tier();
        if (!ht_g.host_tier_enabled_in_bank || !ht_g.cpu_exec || !ht_g.cpu_lane_active(0) ||
            !ht_e.host_tier_enabled_in_bank || !ht_e.cpu_exec || !ht_e.cpu_lane_active(0)) {
            std::printf("  HostTier CPU-lane FITQ2 `cpu_x_ev` test: skipped (host tier could not attach)\n");
        } else {
            // Pin identical CPU-favoring calibration and pre-warm all 32 experts per layer in HostTier RAM on both
            // engines so the CPU/GPU miss partition cannot vary across independent calibration runs, every VRAM miss
            // deterministically hits the CPU lane (exercising captured `cpu_x_ev`), and async ReadPool disk-arrival
            // grouping cannot split 2-expert batches into different K-slice `p_ne` counts (<=1 BF16 ULP reassociation).
            std::vector<int> all_exps(static_cast<size_t>(n_exph));
            std::iota(all_exps.begin(), all_exps.end(), 0);
            auto pin_cpu_ram = [&](NemoChonkCuda & eng) {
                eng.pcie_h2d_gbps = 4.0;
                eng.host_ddr_gbps = 64.0;
                for (auto & c : eng.moe_cpu_cost) c = {0.001, 0.001, 4};
                for (int mi = 0; mi < 2; ++mi) {
                    eng.host_tier->ensure(mi, all_exps, [] {});
                    eng.host_tier->unpin_all();
                }
            };
            pin_cpu_ram(ht_g);
            pin_cpu_ram(ht_e);
            const std::vector<uint32_t> hp = {5, 19, 37, 61, 83, 107};
            CHK(ht_g.prefill_state(hp, 0) && ht_e.prefill_state(hp, 0));
            // 5 decode steps with changing tokens -> exercises warmup, capture, and >=3 replays of captured `cpu_x_ev`!
            for (uint32_t step = 0; step < 5u; ++step) {
                const uint32_t tok = uint32_t((step * 23u + 11u) % uint32_t(Vh));
                const uint32_t tg = ht_g.step(tok, uint32_t(hp.size()) + step, true, nullptr);
                const uint32_t te = ht_e.step(tok, uint32_t(hp.size()) + step, true, nullptr);
                CHK(tg == te && compare_vecs(download_logits(ht_e), download_logits(ht_g)).max_abs == 0.0);
            }
            const auto hstats = ht_g.host_tier->index_stats();
            const auto hlgs = ht_g.layer_graph_stats();
            CHK(hstats.hits > 0u && hlgs.replays >= 6u);
            std::printf("  HostTier CPU-lane FITQ2 `cpu_x_ev` replay parity: EXACT (ht_hits=%llu, lg_replays=%llu)\n",
                        (unsigned long long)hstats.hits, (unsigned long long)hlgs.replays);
        }

        // 7 & 8. Issue #574: delayed storage reads must produce bit-identical CPU/GPU split, HostTier
        //        residency, verify/step logits, and super-window outputs regardless of read arrival order.
        {
            auto make_delayed_gguf = [&](int delay_parity, std::shared_ptr<std::atomic<uint64_t>> reads_ctr) {
                GgufFile gd = gh;
                for (int b = 0; b < 2; ++b) {
                    const std::string pl = "blk." + std::to_string(b) + ".";
                    for (const std::string suf : {"ffn_up_exps.weight", "ffn_down_exps.weight"}) {
                        auto & t = gd.tensors.at(pl + suf);
                        auto orig_read = t.read_slice_body;
                        t.read_slice_body = [orig_read, delay_parity, reads_ctr](uint64_t e, char * dst, size_t dst_b, bool drop) {
                            if (delay_parity >= 0 && int(e & 1u) == delay_parity) {
                                std::this_thread::sleep_for(std::chrono::milliseconds(6));
                            }
                            if (reads_ctr) reads_ctr->fetch_add(1u, std::memory_order_relaxed);
                            orig_read(e, dst, dst_b, drop);
                        };
                    }
                }
                return gd;
            };
            struct DetRun {
                std::vector<float> logits;
                std::vector<float> ver_logits;
                std::vector<uint32_t> tokens;
                std::vector<uint8_t> tier_res;
                uint64_t miss_copy_bytes = 0;
                uint64_t disk_reads = 0;
                uint64_t evictions = 0;
            };
            auto check_det_trio = [&](const char * label, const auto & run_fn, uint64_t min_reads,
                                      bool expect_gpu_bytes, bool expect_evictions = false) -> bool {
                bool ok0 = false, ok1 = false, ok2 = false;
                const DetRun r_fast = run_fn(-1, ok0);
                if (!ok0) {
                    std::printf("  HostTier delayed-read determinism (%s): skipped (host tier could not attach)\n", label);
                    return false;
                }
                const DetRun r_even = run_fn(0, ok1);
                const DetRun r_odd  = run_fn(1, ok2);
                CHK(ok1 && ok2);
                CHK(r_fast.disk_reads >= min_reads && r_even.disk_reads >= min_reads && r_odd.disk_reads >= min_reads);
                if (expect_gpu_bytes) CHK(r_fast.miss_copy_bytes > 0u);
                if (expect_evictions) CHK(r_fast.evictions > 0u && r_even.evictions > 0u && r_odd.evictions > 0u);
                const auto m_fe = compare_vecs(r_fast.logits, r_even.logits);
                const auto m_fo = compare_vecs(r_fast.logits, r_odd.logits);
                const auto m_eo = compare_vecs(r_even.logits, r_odd.logits);
                double ver_max = 0.0;
                if (!r_fast.ver_logits.empty()) {
                    ver_max = std::max({compare_vecs(r_fast.ver_logits, r_even.ver_logits).max_abs,
                                        compare_vecs(r_fast.ver_logits, r_odd.ver_logits).max_abs,
                                        compare_vecs(r_even.ver_logits, r_odd.ver_logits).max_abs});
                }
                std::printf("  HostTier delayed-read determinism (%s): reads=%llu/%llu/%llu gpu_bytes=%llu/%llu/%llu "
                            "evict=%llu/%llu/%llu max_abs(f-e=%.6g, f-o=%.6g, e-o=%.6g, ver=%.6g)\n",
                            label,
                            (unsigned long long)r_fast.disk_reads, (unsigned long long)r_even.disk_reads,
                            (unsigned long long)r_odd.disk_reads,
                            (unsigned long long)r_fast.miss_copy_bytes, (unsigned long long)r_even.miss_copy_bytes,
                            (unsigned long long)r_odd.miss_copy_bytes,
                            (unsigned long long)r_fast.evictions, (unsigned long long)r_even.evictions,
                            (unsigned long long)r_odd.evictions,
                            m_fe.max_abs, m_fo.max_abs, m_eo.max_abs, ver_max);
                std::fflush(stdout);
                CHK(r_fast.miss_copy_bytes == r_even.miss_copy_bytes && r_fast.miss_copy_bytes == r_odd.miss_copy_bytes);
                CHK(r_fast.tokens == r_even.tokens && r_fast.tokens == r_odd.tokens);
                CHK(r_fast.tier_res == r_even.tier_res && r_fast.tier_res == r_odd.tier_res);
                CHK(m_fe.max_abs == 0.0 && m_fo.max_abs == 0.0 && m_eo.max_abs == 0.0 && ver_max == 0.0);
                return true;
            };
            auto snapshot_tier_res = [&](const NemoChonkCuda & eng) {
                std::vector<uint8_t> res(size_t(2 * n_exph), 0u);
                for (int mi = 0; mi < 2; ++mi) {
                    for (int e = 0; e < n_exph; ++e)
                        res[size_t(mi * n_exph + e)] = (eng.host_tier->peek(mi, e) >= 0) ? 1u : 0u;
                }
                return res;
            };

            const std::vector<uint32_t> hp = {5, 19, 37, 61, 83, 107};
            const uint32_t ver_ids[4] = {13, 29, 47, 71};
            // 7a. Decode/verify with GPU scratch vs CPU-only (capturing verify(4) logits immediately + post-step logits).
            for (const bool with_scratch : {true, false}) {
                auto run_dec = [&](int delay_parity, bool & ok_out) -> DetRun {
                    DetRun r{};
                    auto ctr = std::make_shared<std::atomic<uint64_t>>(0u);
                    GgufFile gd = make_delayed_gguf(delay_parity, ctr);
                    NemoChonkCuda eng(gd, cfgh, 128, {0, 2}, nullptr, ht_bud, size_t(64) << 20, nullptr, 0, false, false);
                    eng.set_decode_graphs_disabled(true);
                    eng.fit_host_tier();
                    ok_out = eng.host_tier_enabled_in_bank && eng.cpu_exec && eng.cpu_lane_active(0);
                    if (!ok_out) return r;
                    const size_t slot_b = planh.moe_slot_bytes[0];
                    if (with_scratch) {
                        (void)eng.bank->init_transient_scratch(8, slot_b);
                        eng.pcie_h2d_gbps = 13.4;
                        eng.host_ddr_gbps = 50.0;
                        for (auto & c : eng.moe_cpu_cost) c = {0.22, 0.04, 4};
                    } else {
                        (void)eng.bank->init_transient_scratch(0, 0);
                        eng.pcie_h2d_gbps = 4.0;
                        eng.host_ddr_gbps = 64.0;
                        for (auto & c : eng.moe_cpu_cost) c = {0.001, 0.001, 4};
                    }
                    CHK(eng.prefill_state(hp, 0));
                    for (int mi = 0; mi < 2; ++mi)
                        for (int e = 0; e < n_exph; ++e) eng.host_tier->discard(mi, e);
                    const uint64_t bytes_before = eng.bank->stats().miss_copy_bytes;
                    ctr->store(0u, std::memory_order_relaxed);
                    uint32_t ver_out[4] = {};
                    eng.verify(ver_ids, 4, uint32_t(hp.size()), ver_out);
                    r.ver_logits = download_logits(eng, 4);
                    eng.commit(2);
                    const uint32_t step_tok = eng.step(91, uint32_t(hp.size()) + 2u, true, nullptr);
                    r.logits = download_logits(eng);
                    r.tokens = {ver_out[0], ver_out[1], ver_out[2], ver_out[3], step_tok};
                    r.tier_res = snapshot_tier_res(eng);
                    r.miss_copy_bytes = eng.bank->stats().miss_copy_bytes - bytes_before;
                    r.disk_reads = ctr->load(std::memory_order_relaxed);
                    return r;
                };
                if (!check_det_trio(with_scratch ? "decode/scratch=1" : "decode/scratch=0", run_dec, 4u, with_scratch))
                    break;
            }

            // 7b. Constrained-HostTier eviction-pressure test (20 active blocks across 96 experts + W-TinyLFU
            //     window + GPU scratch): proves canonical GPU wave submission preserves HostTier LRU order,
            //     evictions, residency, and logits across multi-round verify/step under opposite arrival orders.
            {
                auto run_evict = [&](int delay_parity, bool & ok_out) -> DetRun {
                    DetRun r{};
                    auto ctr = std::make_shared<std::atomic<uint64_t>>(0u);
                    GgufFile gd = make_delayed_gguf(delay_parity, ctr);
                    NemoChonkCuda eng(gd, cfgh, 128, {0, 2}, nullptr, ht_bud, size_t(64) << 20, nullptr, 0, false, false);
                    eng.set_decode_graphs_disabled(true);
                    eng.fit_host_tier();
                    ok_out = eng.host_tier_enabled_in_bank && eng.cpu_exec && eng.cpu_lane_active(0);
                    if (!ok_out) return r;
                    const size_t slot_b = planh.moe_slot_bytes[0];
                    // Rebind chunk 0 into a 20-block HostExpertTier (2-block W-TinyLFU window + 18-block Main)
                    // while keeping ownership in `eng.host_tier_chunks` for clean destructor release.
                    eng.detach_host_tier_from_bank("test eviction pressure");
                    for (int k = eng.host_tier->chunks() - 1; k >= 1; --k) {
                        if (eng.host_tier->attached(k)) eng.free_host_tier_chunk(k, eng.host_tier->detach(k));
                    }
                    char * chunk0 = eng.host_tier->detach(0);
                    CHK(chunk0 != nullptr);
                    auto load_delayed = [gd, slot_b](int mi, int e, char * dst) {
                        const std::string pl = "blk." + std::to_string(mi) + ".";
                        const auto & tu = gd.tensors.at(pl + "ffn_up_exps.weight");
                        const auto & td = gd.tensors.at(pl + "ffn_down_exps.weight");
                        const size_t ub = size_t(tu.bytes / uint64_t(n_exph));
                        const size_t db = size_t(td.bytes / uint64_t(n_exph));
                        CHK(ub + db == slot_b);
                        tu.read_slice_body(uint64_t(e), dst, ub, false);
                        td.read_slice_body(uint64_t(e), dst + ub, db, false);
                    };
                    eng.host_tier = std::make_unique<HostExpertTier>(
                        2, n_exph, std::vector<size_t>{slot_b, slot_b}, nullptr, 0, std::move(load_delayed), 4,
                        /*chunk_bytes=*/20u * slot_b, /*chunks=*/1);
                    eng.host_tier->attach(0, chunk0);
                    eng.host_tier->set_frequency_admission(true);
                    eng.bank->set_host_tier(eng.host_tier.get(), /*prefetch=*/false);
                    eng.host_tier_enabled_in_bank = true;
                    (void)eng.bank->init_transient_scratch(8, slot_b);
                    eng.pcie_h2d_gbps = 13.4;
                    eng.host_ddr_gbps = 50.0;
                    for (auto & c : eng.moe_cpu_cost) c = {0.22, 0.04, 4};
                    CHK(eng.prefill_state(hp, 0));
                    for (int mi = 0; mi < 2; ++mi)
                        for (int e = 0; e < n_exph; ++e) eng.host_tier->discard(mi, e);
                    const uint64_t bytes_before = eng.bank->stats().miss_copy_bytes;
                    const uint64_t ev_before = eng.host_tier->index_stats().evictions;
                    ctr->store(0u, std::memory_order_relaxed);
                    uint32_t pos = uint32_t(hp.size());
                    for (uint32_t round = 0; round < 5u; ++round) {
                        const uint32_t v_ids[4] = {
                            uint32_t((round * 19u + 7u) % uint32_t(Vh)),
                            uint32_t((round * 23u + 31u) % uint32_t(Vh)),
                            uint32_t((round * 29u + 53u) % uint32_t(Vh)),
                            uint32_t((round * 37u + 79u) % uint32_t(Vh)),
                        };
                        uint32_t v_out[4] = {};
                        eng.verify(v_ids, 4, pos, v_out);
                        if (round == 4u) r.ver_logits = download_logits(eng, 4);
                        eng.commit(2);
                        pos += 2u;
                        const uint32_t st = eng.step(uint32_t((round * 41u + 17u) % uint32_t(Vh)), pos++, true, nullptr);
                        for (uint32_t t : v_out) r.tokens.push_back(t);
                        r.tokens.push_back(st);
                    }
                    r.logits = download_logits(eng);
                    r.tier_res = snapshot_tier_res(eng);
                    r.miss_copy_bytes = eng.bank->stats().miss_copy_bytes - bytes_before;
                    r.disk_reads = ctr->load(std::memory_order_relaxed);
                    r.evictions = eng.host_tier->index_stats().evictions - ev_before;
                    return r;
                };
                (void)check_det_trio("decode/evict-pressure", run_evict, 12u, /*expect_gpu_bytes=*/true,
                                     /*expect_evictions=*/true);
            }

            // 8. Delayed storage reads during multi-sub-chunk super-window prefill (both warm bank with
            //    Pass-A pre-waves + RAM/NVMe interleaving, and cold unbuilt bank bootstrap from scratch).
            {
                std::vector<uint32_t> sw_ids(96);
                for (size_t i = 0; i < sw_ids.size(); ++i) sw_ids[i] = uint32_t((i * 37u + 13u) % uint32_t(Vh));
                for (const bool cold_start : {false, true}) {
                    auto run_sw = [&](int delay_parity, bool & ok_out) -> DetRun {
                        DetRun r{};
                        auto ctr = std::make_shared<std::atomic<uint64_t>>(0u);
                        GgufFile gd = make_delayed_gguf(delay_parity, ctr);
                        NemoChonkCuda eng(gd, cfgh, 128, {0, 2}, nullptr, ht_bud, size_t(64) << 20, nullptr, 0, false, true);
                        eng.set_decode_graphs_disabled(true);
                        eng.fit_host_tier();
                        ok_out = eng.host_tier_enabled_in_bank && eng.cpu_exec && eng.cpu_lane_active(0);
                        if (!ok_out) return r;
                        const size_t slot_b = planh.moe_slot_bytes[0];
                        (void)eng.bank->init_transient_scratch(4, slot_b);
                        eng.host_tier_partial_ram = true;
                        eng.host_tier_scan_bypass = true;
                        eng.pcie_h2d_gbps = 13.4;
                        eng.host_ddr_gbps = 50.0;
                        for (auto & c : eng.moe_cpu_cost) c = {0.22, 0.04, 4};
                        if (!cold_start) {
                            CHK(eng.prefill_state(hp, 0));
                            for (int mi = 0; mi < 2; ++mi) {
                                for (int e = 0; e < n_exph; ++e) eng.host_tier->discard(mi, e);
                                std::vector<int> ram_seed;
                                for (int e = 0; e < n_exph && int(ram_seed.size()) < 6; ++e) {
                                    if (!eng.bank->resident(mi, e)) ram_seed.push_back(e);
                                }
                                if (!ram_seed.empty()) {
                                    eng.host_tier->ensure(mi, ram_seed, [] {});
                                    eng.host_tier->unpin_all();
                                }
                            }
                        } else {
                            // Cold unbuilt bank (!b_ready): exercises set_deterministic(true), seed_lot, and warm_ram_lot.
                            for (int mi = 0; mi < 2; ++mi) {
                                std::vector<int> ram_seed = {0, 1, 2, 3, 4, 5};
                                eng.host_tier->ensure(mi, ram_seed, [] {});
                                eng.host_tier->unpin_all();
                            }
                        }
                        const uint64_t bytes_before = eng.bank->stats().miss_copy_bytes;
                        ctr->store(0u, std::memory_order_relaxed);
                        // sys_target=4, anchor_target=8 splits W=96 into M=3 sub-chunks (4 + 4 + 88).
                        const uint32_t next_tok = eng.prefill_super_window(
                            sw_ids.data(), 0, int(sw_ids.size()),
                            /*do_sample_all=*/true, /*need_logits_on_rank0=*/false,
                            /*client=*/false, /*ingest_mtp=*/false,
                            uint32_t(sw_ids.size()), /*cached_tokens=*/0u, 4u, 8u);
                        r.logits = download_logits(eng);
                        r.tokens = {next_tok};
                        r.tier_res = snapshot_tier_res(eng);
                        r.miss_copy_bytes = eng.bank->stats().miss_copy_bytes - bytes_before;
                        r.disk_reads = ctr->load(std::memory_order_relaxed);
                        return r;
                    };
                    if (!check_det_trio(cold_start ? "super-window/cold" : "super-window/warm", run_sw, 8u, true))
                        break;
                }
            }
        }
    }
    std::printf("  nemochonk_fitq2 end-to-end OK\n");
}

// Mixed FITQ 2.0 trunk + HF-style MXFP4 MTP with read_slice_rows: exercises per-layer MXFP4
// 6u+6d multi-part HostExpertTier loading across both col-major (CPU lane) and row-major (GPU
// promote/staging) paths, plus full-VRAM vs partial-VRAM MTP speculative generation parity.
// Shared memory (GB10): the tier comes out of the banks' own budget, and the small budgets here leave no room for it.
// The text must match all the same. Every other card must have the tier.
bool has_tier_or_shared_memory(const NemoChonkCuda & eng) {
    int shared = 0;
    CHK(eng.host_tier || (cudaDeviceGetAttribute(&shared, cudaDevAttrIntegrated, 0) == cudaSuccess && shared));
    return eng.host_tier != nullptr;
}

void test_mixed_fitq2_mxfp4_host_tier() {
    GgufFile g = make_synthetic_fitq2_nemochonk(/*all_shared_in=*/false);
    g.kv.erase("tqllm.a8.mtp.0.gate_input");

    // Expose read_slice_part on FITQ2 trunk banks to mirror real FITQ2 + MXFP4 MTP checkpoints.
    for (int b = 1; b <= 3; ++b) {
        for (const char * suf : {"ffn_up_exps.weight", "ffn_down_exps.weight"}) {
            auto & t = g.tensors.at("blk." + std::to_string(b) + "." + suf);
            const auto rb = t.read_slice_body;
            t.read_slice_part = [rb](uint64_t e, int part_idx, int, char * dst, size_t dst_b, bool dp) {
                if (part_idx == 0) rb(e, dst, dst_b, dp);
            };
        }
    }

    // Size MTP routed experts at ff=7680 (1.00 MiB/expert -> slot_total > 1 MiB) so HostExpertTier attaches.
    static constexpr int D = 256, n_exp = 128, latent = 128, mtp_ff = 7680;
    g.kv["nemochonk.mtp.expert_feed_forward_length"].num = double(mtp_ff);
    {
        auto set_bf16 = [&](const std::string & name, int rows, int cols, uint32_t seed) {
            std::mt19937 r(seed);
            std::uniform_real_distribution<float> dist(-0.02f, 0.02f);
            std::vector<float> v(size_t(rows) * size_t(cols));
            for (float & x : v) x = dist(r);
            auto bytes = std::make_shared<std::vector<char>>(to_bf16_bytes(v));
            GgufTensor t;
            t.type = GGML_BF16;
            t.ne = {uint64_t(cols), uint64_t(rows)};
            t.bytes = bytes->size();
            t.make = [bytes] { return *bytes; };
            g.tensors[name] = std::move(t);
        };
        set_bf16("mtp.0.ffn_up_shexp.weight", mtp_ff, D, 0x3003u);
        set_bf16("mtp.0.ffn_down_shexp.weight", D, mtp_ff, 0x4004u);
    }
    auto partial_row_calls = std::make_shared<std::atomic<int>>(0);
    auto make_mxfp4_stack = [&](int rows, int cols, uint32_t seed_base,
                                std::vector<std::vector<char>> & out_raw) -> GgufTensor {
        const size_t nb = size_t(cols / 32);
        const size_t row_b = nb * 17u;
        const size_t per = size_t(rows) * row_b;
        constexpr int kTemplates = 8;
        auto tmpl = std::make_shared<std::vector<std::vector<char>>>(kTemplates);
        for (int k = 0; k < kTemplates; ++k) {
            (*tmpl)[size_t(k)].resize(per);
            auto * p = reinterpret_cast<uint8_t *>((*tmpl)[size_t(k)].data());
            for (int r = 0; r < rows; ++r) {
                for (size_t b = 0; b < nb; ++b) {
                    uint8_t * blk = p + (size_t(r) * nb + b) * 17u;
                    uint32_t h = (uint32_t(k) * 1315423911u) ^ (uint32_t(r) * 2654435761u) ^
                                 (uint32_t(b) * 97531u) ^ seed_base;
                    h ^= h >> 16;
                    // Small finite E8M0 scale (exponent 118..123 -> 2^-10..2^-5) to keep logits well-conditioned.
                    blk[0] = uint8_t(118u + (h % 6u));
                    for (int j = 0; j < 16; ++j) {
                        h = h * 1664525u + 1013904223u;
                        blk[1 + j] = uint8_t(h >> 24);
                    }
                }
            }
        }
        out_raw = *tmpl;
        GgufTensor t;
        t.type = GGML_MXFP4;
        t.ne = {uint64_t(cols), uint64_t(rows), uint64_t(n_exp)};
        t.bytes = uint64_t(per) * uint64_t(n_exp);
        t.uniform_slices = true;
        t.read_slice_rows = [tmpl, rows, row_b, partial_row_calls](
                                uint64_t e, uint64_t row0, uint64_t nrows,
                                char * dst, size_t dst_b, bool) {
            CHK(e < uint64_t(n_exp) && row0 <= uint64_t(rows) && nrows <= uint64_t(rows) - row0);
            CHK(dst_b == size_t(nrows) * row_b);
            if (nrows < uint64_t(rows)) partial_row_calls->fetch_add(1, std::memory_order_relaxed);
            if (nrows > 0) {
                std::memcpy(dst, (*tmpl)[size_t(e % tmpl->size())].data() + size_t(row0) * row_b, dst_b);
            }
        };
        const auto rr = t.read_slice_rows;
        t.read_slice_body = [rr, rows](uint64_t e, char * dst, size_t dst_b, bool dp) {
            rr(e, 0, uint64_t(rows), dst, dst_b, dp);
        };
        const auto rb = t.read_slice_body;
        t.make_slice = [rb, per](uint64_t e) {
            std::vector<char> out(per);
            rb(e, out.data(), out.size(), false);
            return out;
        };
        return t;
    };

    std::vector<std::vector<char>> up_raw, dn_raw;
    g.tensors["mtp.0.ffn_up_exps.weight"] = make_mxfp4_stack(mtp_ff, latent, 0x1001u, up_raw);
    g.tensors["mtp.0.ffn_down_exps.weight"] = make_mxfp4_stack(latent, mtp_ff, 0x2002u, dn_raw);

    const NemoChonkConfig cfg = nemochonk_parse_config(g);
    const NemoChonkVramPlan plan = nemochonk_plan_vram(g, cfg, 256, /*with_mtp=*/true);
    const size_t part_mtp_budget =
        (plan.moe_slot_bytes[0] + plan.moe_slot_bytes[1] + plan.moe_slot_bytes[2] + plan.moe_slot_bytes[3]) * 6u;

    NemoChonkCuda gpu_full(g, cfg, 256, {0, uint32_t(cfg.n_layer)}, nullptr,
                           size_t(256) << 20, size_t(64) << 20, nullptr, 0, /*enable_mtp=*/true, false);
    NemoChonkCuda gpu_part(g, cfg, 256, {0, uint32_t(cfg.n_layer)}, nullptr,
                           part_mtp_budget, size_t(64) << 20, nullptr, 0, /*enable_mtp=*/true, false);
    CHK(gpu_part.mtp.loaded && gpu_part.mtp.layer.moe_idx == 3);
    gpu_part.fit_host_tier();
    const bool has_tier = has_tier_or_shared_memory(gpu_part); bool expect_col_down = false;
    if (has_tier) {
        CHK(gpu_part.host_tier->blocks() > 0);
        // Verify assembled multi-part MXFP4 payloads in both col-major (admitted) and row-major (streamed) modes.
        const int mtp_mi = gpu_part.mtp.layer.moe_idx;
        const WeightFormat * mxfp4_wf = weight_format(GGML_MXFP4);
        CHK(mxfp4_wf != nullptr);
        const size_t u_w = size_t(mtp_ff) * size_t(latent / 2);
        const size_t u_a = size_t(mtp_ff) * size_t(latent / 32);
        const size_t d_w = size_t(latent) * size_t(mtp_ff / 2);
        const size_t d_a = size_t(latent) * size_t(mtp_ff / 32);
        const size_t slot_b = u_w + u_a + d_w + d_a;
        CHK(gpu_part.host_tier->block_bytes(mtp_mi) >= slot_b);

        std::vector<char> ref_row(slot_b, 0), ref_col(slot_b, 0);
        Mat dummy{};
        CHK(mxfp4_wf->load_into(up_raw[0].data(), up_raw[0].size(), mtp_ff, latent,
                                ref_row.data(), u_w, ref_row.data() + u_w, u_a, dummy));
        CHK(mxfp4_wf->load_into(dn_raw[0].data(), dn_raw[0].size(), latent, mtp_ff,
                                ref_row.data() + u_w + u_a, d_w, ref_row.data() + u_w + u_a + d_w, d_a, dummy));
        ref_col = ref_row;
        cpu::mxfp4_raw_to_col_rows(reinterpret_cast<const uint8_t *>(dn_raw[0].data()), latent, mtp_ff, 0, latent,
                                   reinterpret_cast<uint8_t *>(ref_col.data() + u_w + u_a),
                                   reinterpret_cast<uint8_t *>(ref_col.data() + u_w + u_a + d_w));

        expect_col_down = size_t(mtp_mi) < gpu_part.moe_cpu_desc.size() &&
                                     gpu_part.moe_cpu_desc[size_t(mtp_mi)].down_col_major;
        HostExpertTier::ReadIntoJob job_admit{};
        std::vector<char> stage_admit(slot_b, char(0xCC));
        gpu_part.host_tier->begin_read_into(mtp_mi, {8}, stage_admit.data(), slot_b, /*admit_free=*/true, job_admit);
        gpu_part.host_tier->finish_read_into(job_admit);
        CHK(job_admit.ptrs.size() == 1u && job_admit.ptrs[0] != nullptr);
        const std::vector<char> & exp_admit = (expect_col_down && !job_admit.ptr_row_major[0]) ? ref_col : ref_row;
        CHK(std::memcmp(job_admit.ptrs[0], exp_admit.data(), slot_b) == 0);
        gpu_part.host_tier->unpin_ext_blocks(mtp_mi, job_admit.ext_blocks);

        HostExpertTier::ReadIntoJob job_raw{};
        std::vector<char> stage_raw(slot_b, char(0xDD));
        gpu_part.host_tier->begin_read_into(mtp_mi, {16}, stage_raw.data(), slot_b, /*admit_free=*/false, job_raw);
        gpu_part.host_tier->finish_read_into(job_raw);
        CHK(job_raw.ptrs.size() == 1u && job_raw.ptrs[0] == stage_raw.data());
        if (expect_col_down) CHK(job_raw.ptr_row_major[0] == 1u);
        CHK(std::memcmp(stage_raw.data(), ref_row.data(), slot_b) == 0);
    }

    // End-to-end speculative generation parity on mixed FITQ2 trunk + partial-VRAM MXFP4 MTP.
    std::vector<uint32_t> prompt(20);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = uint32_t((i * 13u + 7u) % 256u);
    gpu_full.set_ignore_eos(true);
    gpu_part.set_ignore_eos(true);
    uint64_t stats_full[5] = {}, stats_part[5] = {};
    const auto tok_full = gpu_full.generate_spec(prompt, 8, 3, stats_full);
    const auto tok_part = gpu_part.generate_spec(prompt, 8, 3, stats_part);
    CHK(tok_full.size() == 8u && tok_part == tok_full);
    if (has_tier && host_tier_os_direct_io_supported()) CHK(partial_row_calls->load(std::memory_order_relaxed) > 0);
    std::printf("  mixed FITQ2+MXFP4 HostTier multi-part OK (tier=%d, partial_row_calls=%d, col_down=%d)\n",
                int(has_tier), partial_row_calls->load(std::memory_order_relaxed), int(expect_col_down));
}

void test_fitq2_bf16_read_write_close_calls() {
    std::printf("-- test_fitq2_bf16_read_write_close_calls --\n");
    constexpr int V = 256, D = 256, S = 3, nh = 2, hd = 128, ih = 2, id = 16, n_exp = 128, ff_sh = 256;

    auto set_raw = [](GgufFile & g, const std::string & name, uint32_t type,
                      std::vector<uint64_t> ne, std::vector<char> bytes) {
        GgufTensor t;
        t.type = type;
        t.ne = std::move(ne);
        t.bytes = bytes.size();
        auto held = std::make_shared<std::vector<char>>(std::move(bytes));
        t.make = [held] { return *held; };
        g.tensors[name] = std::move(t);
    };

    // 1. Analytical BF16 DSA indexer close call (1.5 + 3/1024 vs 1.5: exact in 10-bit FP16, collapses to 0 in 7-bit BF16).
    {
        GgufFile g = make_synthetic_fitq2_nemochonk(/*all_shared_in=*/true);
        for (int b : {0, 2, 3}) {
            const std::string pl = "blk." + std::to_string(b) + ".";
            set_raw(g, pl + "hc_attn_write.weight", GGML_F32, {S}, to_f32_bytes({0.0f, 0.0f, 0.0f}));
            set_raw(g, pl + "hc_ffn_write.weight", GGML_F32, {S}, to_f32_bytes({0.0f, 0.0f, 0.0f}));
        }
        set_raw(g, "blk.1.hc_ffn_write.weight", GGML_F32, {S}, to_f32_bytes({0.0f, 0.0f, 0.0f}));
        set_raw(g, "blk.1.hc_attn_read.weight", GGML_F32, {S}, to_f32_bytes({1.0f, 0.0f, 0.0f}));
        set_raw(g, "blk.1.attn_norm.weight", GGML_F32, {D}, to_f32_bytes(std::vector<float>(D, 1.0f)));
        set_raw(g, "blk.1.hc_attn_mix.weight", GGML_F32, {S, S},
                to_f32_bytes({0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f}));
        set_raw(g, "blk.1.hc_attn_write.weight", GGML_F32, {S}, to_f32_bytes({1.0f, 0.0f, 0.0f}));
        set_raw(g, "hc_head_read.weight", GGML_F32, {S}, to_f32_bytes({1.0f, 0.0f, 0.0f}));

        std::vector<float> emb(size_t(V) * size_t(D), 0.0f);
        for (int d = 0; d < 64; ++d) {
            emb[1u * size_t(D) + size_t(d)] = 1.0f;
            emb[1u * size_t(D) + size_t(64 + d)] = -1.0f;
            emb[2u * size_t(D) + size_t(128 + d)] = 1.0f;
            emb[2u * size_t(D) + size_t(192 + d)] = -1.0f;
        }
        set_raw(g, "token_embd.weight", GGML_BF16, {D, V}, to_bf16_bytes(emb));
        set_raw(g, "blk.1.attn_q.weight", GGML_FITQ2_FQ6, {D, nh * hd},
                make_v2_payload(kFitqCodeFq6, nh * hd, D, true, false, 7777u, nullptr, 1e-6f));

        std::vector<float> ik_w(size_t(id) * size_t(D), 0.0f);
        ik_w[0u * size_t(D) + 0u] = 1.0f;
        ik_w[2u * size_t(D) + 0u] = -1.0f;
        ik_w[1u * size_t(D) + 128u] = 1.0f;
        ik_w[3u * size_t(D) + 128u] = -1.0f;
        set_raw(g, "blk.1.indexer.attn_k.weight", GGML_BF16, {D, id}, to_bf16_bytes(ik_w));

        std::vector<float> kn_w(size_t(id), 0.0f), kn_b(size_t(id), 0.0f);
        kn_w[0] = 1.0f;
        kn_w[1] = 1.0f;
        set_raw(g, "blk.1.indexer.k_norm.weight", GGML_F32, {id}, to_f32_bytes(kn_w));
        set_raw(g, "blk.1.indexer.k_norm.bias", GGML_F32, {id}, to_f32_bytes(kn_b));

        std::vector<float> ip_w(size_t(ih) * size_t(D), 0.0f);
        ip_w[0u * size_t(D) + 0u] = 1.0f;
        ip_w[0u * size_t(D) + 128u] = 1.0f;
        set_raw(g, "blk.1.indexer.proj.weight", GGML_BF16, {D, ih}, to_bf16_bytes(ip_w));

        std::vector<float> qn_w(size_t(D), 0.0f), qn_b(size_t(D), 0.0f);
        qn_b[0] = 1.5f + 3.0f / 1024.0f;
        qn_b[1] = 1.5f;
        set_raw(g, "blk.1.indexer.q_norm.weight", GGML_F32, {D}, to_f32_bytes(qn_w));
        set_raw(g, "blk.1.indexer.q_norm.bias", GGML_F32, {D}, to_f32_bytes(qn_b));

        std::vector<float> iq_w(size_t(ih * id) * size_t(D), 0.0f);
        iq_w[0u * size_t(D) + 0u] = 1.0f;
        iq_w[0u * size_t(D) + 1u] = -1.0f;
        iq_w[1u * size_t(D) + 1u] = 1.0f / 1024.0f;
        set_raw(g, "blk.1.indexer.attn_q_b.weight", GGML_BF16, {D, ih * id}, to_bf16_bytes(iq_w));

        const NemoChonkConfig cfg = nemochonk_parse_config(g);
        nemochonk_validate_schema(g, cfg);
        const std::vector<uint32_t> p = {1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2};
        NemoChonkCpuRef cpu(g, cfg);
        std::vector<float> cpu_last;
        for (uint32_t tok : p) cpu_last = cpu.step(int32_t(tok));

        NemoChonkCuda gpu_r(g, cfg, 256, {0, uint32_t(cfg.n_layer)}, nullptr,
                            size_t(64) << 20, size_t(64) << 20, nullptr, 0, false, false);
        NemoChonkCuda gpu_w(g, cfg, 256, {0, uint32_t(cfg.n_layer)}, nullptr,
                            size_t(64) << 20, size_t(64) << 20, nullptr, 0, false, false);
        const uint32_t tr = gpu_r.forward(p.data(), 0, int(p.size()), true, nullptr, true, false, false);
        const auto lr = download_logits(gpu_r);
        (void)gpu_w.forward(p.data(), 0, int(p.size()) - 1, false, nullptr, true, false, false);
        const uint32_t tw = gpu_w.step(p.back(), uint32_t(p.size() - 1), true, nullptr);
        const auto lw = download_logits(gpu_w);
        const auto mrw = compare_vecs(lr, lw);
        const auto mc = compare_vecs(cpu_last, lr);
        std::printf("  BF16 DSA indexer close call (n=16 vs n=1): cos=%.6f max_abs=%.6g cpu_cos=%.6f tok=%u/%u\n",
                    mrw.cosine, mrw.max_abs, mc.cosine, tr, tw);
        CHK(mrw.cosine > 0.99999 && mrw.max_abs < 1e-4 && tr == tw);
        CHK(mc.cosine > 0.995);
    }

    // 2. Analytical BF16 MoE router close call (unfused BF16 router + FITQ2 latent_down, n=16 vs n=1).
    {
        GgufFile g = make_synthetic_fitq2_nemochonk(/*all_shared_in=*/true);
        for (int b : {0, 1, 2}) {
            const std::string pl = "blk." + std::to_string(b) + ".";
            set_raw(g, pl + "hc_attn_write.weight", GGML_F32, {S}, to_f32_bytes({0.0f, 0.0f, 0.0f}));
            set_raw(g, pl + "hc_ffn_write.weight", GGML_F32, {S}, to_f32_bytes({0.0f, 0.0f, 0.0f}));
        }
        set_raw(g, "blk.3.hc_attn_write.weight", GGML_F32, {S}, to_f32_bytes({0.0f, 0.0f, 0.0f}));
        set_raw(g, "blk.3.hc_moe_read.weight", GGML_F32, {S}, to_f32_bytes({1.0f, 0.0f, 0.0f}));
        set_raw(g, "blk.3.hc_ffn_read.weight", GGML_F32, {S}, to_f32_bytes({1.0f, 0.0f, 0.0f}));
        set_raw(g, "blk.3.hc_ffn_mix.weight", GGML_F32, {S, S},
                to_f32_bytes({0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f}));
        set_raw(g, "blk.3.hc_ffn_write.weight", GGML_F32, {S}, to_f32_bytes({1.0f, 0.0f, 0.0f}));
        set_raw(g, "blk.3.ffn_down_shexp.weight", GGML_FITQ2_FQ5, {ff_sh, D},
                make_v2_payload(5, D, ff_sh, true, false, 8888u, nullptr, 1e-6f));
        set_raw(g, "hc_head_read.weight", GGML_F32, {S}, to_f32_bytes({1.0f, 0.0f, 0.0f}));

        std::vector<float> emb(size_t(V) * size_t(D), 0.0f);
        for (int d = 0; d < D; ++d) emb[3u * size_t(D) + size_t(d)] = 1.0f;
        set_raw(g, "token_embd.weight", GGML_BF16, {D, V}, to_bf16_bytes(emb));

        std::vector<float> pen(size_t(D), 0.0f);
        pen[0] = 1.5f + 3.0f / 1024.0f;
        pen[1] = 1.5f;
        for (int d = 2; d < 128; ++d) pen[size_t(d)] = 1.0f;
        set_raw(g, "blk.3.ffn_pre_exp_norm.weight", GGML_F32, {D}, to_f32_bytes(pen));

        std::vector<float> gw(size_t(n_exp) * size_t(D), 0.0f);
        gw[0u * size_t(D) + 0u] = 1.0f;
        gw[0u * size_t(D) + 1u] = -1.0f;
        gw[1u * size_t(D) + 1u] = 1.0f / 1024.0f;
        gw[2u * size_t(D) + 1u] = 1.0f / 1024.0f;
        set_raw(g, "blk.3.ffn_gate_inp.weight", GGML_BF16, {D, n_exp}, to_bf16_bytes(gw));

        std::vector<float> bias(size_t(n_exp), -0.25f);
        bias[0] = 0.0f;
        bias[1] = 0.0f;
        bias[2] = 0.0f;
        set_raw(g, "blk.3.exp_probs_b.bias", GGML_F32, {n_exp}, to_f32_bytes(bias));

        const NemoChonkConfig cfg = nemochonk_parse_config(g);
        nemochonk_validate_schema(g, cfg);
        const std::vector<uint32_t> p(16, 3u);
        NemoChonkCpuRef cpu(g, cfg);
        std::vector<float> cpu_last;
        for (uint32_t tok : p) cpu_last = cpu.step(int32_t(tok));

        NemoChonkCuda gpu_r(g, cfg, 256, {0, uint32_t(cfg.n_layer)}, nullptr,
                            size_t(64) << 20, size_t(64) << 20, nullptr, 0, false, false);
        NemoChonkCuda gpu_w(g, cfg, 256, {0, uint32_t(cfg.n_layer)}, nullptr,
                            size_t(64) << 20, size_t(64) << 20, nullptr, 0, false, false);
        CHK(gpu_r.local[3].moe_pre_fused.p == nullptr && gpu_r.local[3].router.type == GGML_BF16);
        const uint32_t tr = gpu_r.forward(p.data(), 0, int(p.size()), true, nullptr, true, false, false);
        const auto lr = download_logits(gpu_r);
        (void)gpu_w.forward(p.data(), 0, int(p.size()) - 1, false, nullptr, true, false, false);
        const uint32_t tw = gpu_w.step(p.back(), uint32_t(p.size() - 1), true, nullptr);
        const auto lw = download_logits(gpu_w);
        const auto mrw = compare_vecs(lr, lw);
        const auto mc = compare_vecs(cpu_last, lr);
        std::printf("  BF16 MoE router close call (n=16 vs n=1): cos=%.6f max_abs=%.6g cpu_cos=%.6f tok=%u/%u\n",
                    mrw.cosine, mrw.max_abs, mc.cosine, tr, tw);
        CHK(mrw.cosine > 0.99999 && mrw.max_abs < 1e-4 && tr == tw);
        CHK(mc.cosine > 0.995);
    }

    // 3. Full 4-layer GDP + DSA + heterogeneous FITQ2 MoE read (forward(len+1)) vs write (forward(len)+step(1))
    // across close-call lengths where n > 8 BF16 cuBLAS Tensor Core rounding previously tipped top-K selections.
    {
        GgufFile g = make_synthetic_fitq2_nemochonk(/*all_shared_in=*/true);
        const NemoChonkConfig cfg = nemochonk_parse_config(g);
        struct Case { uint32_t mul, add; int len; };
        const Case cases[] = {
            {13u, 3u, 21}, {13u, 3u, 48}, {13u, 3u, 50}, {13u, 3u, 71},
            {19u, 7u, 71}, {101u, 11u, 20}, {101u, 11u, 33},
        };
        NemoChonkCuda gpu_r(g, cfg, 256, {0, uint32_t(cfg.n_layer)}, nullptr,
                            size_t(64) << 20, size_t(64) << 20, nullptr, 0, false, false);
        NemoChonkCuda gpu_w(g, cfg, 256, {0, uint32_t(cfg.n_layer)}, nullptr,
                            size_t(64) << 20, size_t(64) << 20, nullptr, 0, false, false);
        double min_cos = 1.0, max_diff = 0.0;
        for (const auto & c : cases) {
            std::vector<uint32_t> p(size_t(c.len + 1));
            for (size_t i = 0; i < p.size(); ++i) p[i] = uint32_t((i * c.mul + c.add) % 256u);
            const uint32_t tr = gpu_r.forward(p.data(), 0, c.len + 1, true, nullptr, true, false, false);
            const auto lr = download_logits(gpu_r);
            (void)gpu_w.forward(p.data(), 0, c.len, false, nullptr, true, false, false);
            const uint32_t tw = gpu_w.step(p[size_t(c.len)], uint32_t(c.len), true, nullptr);
            const auto lw = download_logits(gpu_w);
            const auto m = compare_vecs(lr, lw);
            min_cos = std::min(min_cos, m.cosine);
            max_diff = std::max(max_diff, m.max_abs);
            CHK(m.cosine > 0.999 && m.rel_rmse < 0.03 && tr == tw);
        }
        std::printf("  synthetic 4-layer read vs write (7 close-call lengths): min_cos=%.6f max_abs=%.6g\n",
                    min_cos, max_diff);
    }
    std::printf("  nemochonk_fitq2 BF16 read/write close calls OK\n");
}

// Mixed-code FITQ 2.0 (fq2p5 / fq3p5 / fq5 in the same MoE layer): exercises NemoChonk's compact
// per-expert HostExpertTier classes, compact_sized CPU lane, exact layer_backing_bytes(), full-VRAM
// vs partial-VRAM decode/prefill parity, and NemoChonkCuda::a8_ws_or_null capture-time guard.
void test_mixed_code_fitq2_compact_host_tier() {
    std::printf("-- test_mixed_code_fitq2_compact_host_tier --\n");
    GgufFile g = make_synthetic_fitq2_nemochonk(/*all_shared_in=*/true);
    static constexpr int n_exp = 128, latent = 128, F_exp = 4096;
    g.kv["nemochonk.expert_feed_forward_length"].arr = {0.0, double(F_exp), double(F_exp), double(F_exp)};

    const uint8_t codes[3] = {kFitqCodeFq2p5, kFitqCodeFq3p5, kFitqCodeFq5};
    uint32_t seed = 77000u;
    for (int b = 1; b <= 3; ++b) {
        const std::string p = "blk." + std::to_string(b) + ".";
        const auto shared_s = make_signs(latent, seed++);
        auto ups = std::make_shared<std::vector<std::vector<char>>>(3);
        auto dns = std::make_shared<std::vector<std::vector<char>>>(3);
        for (int c = 0; c < 3; ++c) {
            (*ups)[size_t(c)] = make_v2_payload(codes[c], F_exp, latent, true, true, seed++, &shared_s, 0.04f);
            (*dns)[size_t(c)] = make_v2_payload(codes[c], latent, F_exp, true, true, seed++, nullptr, 0.04f);
        }
        auto exp_kind = [](uint64_t e) -> size_t { return (e < 52u) ? 0u : ((e < 104u) ? 1u : 2u); };
        auto reg_mixed = [&](const std::string & name, int rows, int cols,
                             std::shared_ptr<std::vector<std::vector<char>>> slices) {
            size_t max_slot = 0;
            for (const auto & s : *slices) max_slot = std::max(max_slot, s.size());
            auto layouts = std::make_shared<std::vector<uint8_t>>(size_t(n_exp), 0u);
            for (int e = 0; e < n_exp; ++e) {
                (*layouts)[size_t(e)] = fitq2_pack_layout(codes[exp_kind(uint64_t(e))], true);
            }
            GgufTensor t;
            t.type = GGML_FITQ2_EXPS;
            t.ne = {uint64_t(cols), uint64_t(rows), uint64_t(n_exp)};
            t.bytes = uint64_t(max_slot) * uint64_t(n_exp);
            t.slot_bytes = max_slot;
            t.uniform_slices = false;
            t.slice_layouts = layouts;
            t.read_slice_part = [slices, max_slot, exp_kind](uint64_t e, int part_idx, int,
                                                             char * dst, size_t dst_b, bool) {
                if (part_idx > 0) return;
                const auto & src = (*slices)[exp_kind(e)];
                CHK(e < uint64_t(n_exp) && (dst_b == src.size() || dst_b == max_slot));
                std::memcpy(dst, src.data(), src.size());
                if (dst_b > src.size()) std::memset(dst + src.size(), 0, dst_b - src.size());
            };
            const auto rp = t.read_slice_part;
            t.read_slice_body = [rp](uint64_t e, char * dst, size_t dst_b, bool dp) { rp(e, 0, 1, dst, dst_b, dp); };
            const auto rb = t.read_slice_body;
            t.make_slice = [rb, max_slot](uint64_t e) {
                std::vector<char> out(max_slot);
                rb(e, out.data(), out.size(), false);
                return out;
            };
            g.tensors[name] = std::move(t);
        };
        reg_mixed(p + "ffn_up_exps.weight", F_exp, latent, ups);
        reg_mixed(p + "ffn_down_exps.weight", latent, F_exp, dns);
        const auto desc = make_a8_input_desc(latent, shared_s);
        GgufValue & v = g.kv["tqllm.a8." + p + "gate_input"];
        v.num = 7.0;
        v.str.assign(desc.data(), desc.size());
    }

    const NemoChonkConfig cfg = nemochonk_parse_config(g);
    nemochonk_validate_schema(g, cfg);
    const NemoChonkVramPlan plan = nemochonk_plan_vram(g, cfg, 256, /*with_mtp=*/false);
    const size_t part_budget = (plan.moe_slot_bytes[0] + plan.moe_slot_bytes[1] + plan.moe_slot_bytes[2]) * 12u;

    NemoChonkCuda gpu_full(g, cfg, 256, {0, uint32_t(cfg.n_layer)}, nullptr,
                           size_t(512) << 20, size_t(64) << 20, nullptr, 0, /*enable_mtp=*/false, false);
    gpu_full.preload_full_banks();
    NemoChonkCuda gpu_part(g, cfg, 256, {0, uint32_t(cfg.n_layer)}, nullptr,
                           part_budget, size_t(64) << 20, nullptr, 0, /*enable_mtp=*/false, false);
    gpu_part.fit_host_tier();
    const bool has_tier = has_tier_or_shared_memory(gpu_part);
    if (has_tier) {
        CHK(gpu_part.host_tier->has_expert_classes() && gpu_part.host_tier->classes() == 3);
        CHK(gpu_part.host_tier->layer_backing_bytes(0) < gpu_part.moe_slot_bytes[0] * size_t(n_exp));
    }
    CHK(gpu_part.moe_bank[0].sized != nullptr &&
        gpu_part.mean_moe_slot_bytes(0) < gpu_part.moe_slot_bytes[0] &&
        gpu_part.mean_moe_slot_bytes(0) == gpu_part.moe_bank[0].sized->mean_bytes());
    if (has_tier && HostTierCpuExec::default_threads() > 0) CHK(gpu_part.moe_cpu_desc[0].compact_sized != nullptr);

    // Defensive contracts on prepare_shared_a8 (null array, count < 2, stray mask bits >= count).
    {
        A8Act dummy_a8{};
        const Mat * one_m[1] = {&gpu_full.local[1].wq};
        const Mat * sparse_m[2] = {&gpu_full.local[1].wq, nullptr};
        CHK(!gpu_full.prepare_shared_a8(nullptr, 2, 0x03u, gpu_full.x_buf, 1, dummy_a8) &&
            !gpu_full.prepare_shared_a8(one_m, 1, 0x03u, gpu_full.x_buf, 1, dummy_a8) &&
            !gpu_full.prepare_shared_a8(sparse_m, 2, 0x03u, gpu_full.x_buf, 1, dummy_a8));
    }

    // Verify NemoChonkCuda::a8_ws_or_null fails loudly when undersized during active CUDA graph capture.
    {
        cudaStream_t cap_s = nullptr;
        CHK(cudaStreamCreateWithFlags(&cap_s, cudaStreamNonBlocking) == cudaSuccess);
        CHK(cudaStreamBeginCapture(cap_s, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
        bool threw = false;
        try {
            (void) NemoChonkCuda::a8_ws_or_null(gpu_full.a8_dense_ws, 16u, 32u, cap_s);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        cudaGraph_t tmp_g = nullptr;
        (void) cudaStreamEndCapture(cap_s, &tmp_g);
        if (tmp_g) (void) cudaGraphDestroy(tmp_g);
        (void) cudaStreamDestroy(cap_s);
        CHK(threw);
    }

    std::vector<uint32_t> prompt(24);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = uint32_t((i * 17u + 5u) % 256u);
    uint32_t tf = gpu_full.forward(prompt.data(), 0, int(prompt.size()), true, nullptr, true, false, false);
    uint32_t tp = gpu_part.forward(prompt.data(), 0, int(prompt.size()), true, nullptr, true, false, false);
    const auto lf = download_logits(gpu_full);
    const auto lp = download_logits(gpu_part);
    const auto mp = compare_vecs(lf, lp);
    CHK(tf == tp && mp.cosine > 0.9999 && mp.max_abs < 0.05);
    for (int s = 0; s < 6; ++s) {
        const uint32_t pos = uint32_t(prompt.size()) + uint32_t(s);
        tf = gpu_full.step(tf, pos, true, nullptr);
        tp = gpu_part.step(tp, pos, true, nullptr);
        CHK(tf == tp);
    }
    // Verify NemoChonk CUDA graph A8 workspace guards (dense, expert, mixed u_a8^d_a8, grouped fallback)
    // reject undersized workspaces cleanly and fall back to eager without throwing.
    CHK(gpu_full.decode_graph_stats().captures >= 1u && gpu_full.decode_graph_a8_ws_fits(1, true) &&
        gpu_full.a8_exp_ws_fits(0, 1) && gpu_full.a8_exp_ws_fits(0, 2));
    {
        const size_t saved_d = gpu_full.a8_dense_ws_bytes, saved_act = gpu_full.a8_exp_act_ws_bytes,
                     saved_ex = gpu_full.a8_exp_extra_ws_bytes;
        const auto saved_fmts0 = gpu_full.moe_a8_fmts[0];
        const uint8_t saved_is0 = gpu_full.moe_is_a8[0];
        // Mixed A8/non-A8 expert layer (u_a8 ^ d_a8): guard n=1 active projection, reject n>1.
        gpu_full.moe_a8_fmts[0][1] = nullptr; gpu_full.moe_is_a8[0] = 0u;
        CHK(gpu_full.a8_exp_ws_fits(0, 1) && !gpu_full.a8_exp_ws_fits(0, 2));
        gpu_full.a8_exp_act_ws_bytes = 16u;
        CHK(!gpu_full.a8_exp_ws_fits(0, 1));
        gpu_full.a8_exp_act_ws_bytes = saved_act; gpu_full.moe_a8_fmts[0] = saved_fmts0; gpu_full.moe_is_a8[0] = saved_is0;
        // Grouped-route branch (dmap_gu == nullptr at n > 1).
        int * saved_dmap_gu = gpu_full.dmap_gu;
        gpu_full.dmap_gu = nullptr;
        CHK(gpu_full.a8_exp_ws_fits(0, 2));
        gpu_full.a8_exp_extra_ws_bytes = 16u;
        CHK(!gpu_full.a8_exp_ws_fits(0, 2));
        gpu_full.a8_exp_extra_ws_bytes = saved_ex; gpu_full.dmap_gu = saved_dmap_gu;
        // Undersized expert workspace alone must skip capture and run eager cleanly.
        gpu_full.clear_decode_graphs();
        gpu_full.a8_exp_extra_ws_bytes = 16u;
        CHK(!gpu_full.a8_exp_ws_fits(0, 1) && !gpu_full.decode_graph_a8_ws_fits(1, false));
        const uint64_t cap0 = gpu_full.decode_graph_stats().captures;
        tf = gpu_full.step(tf, uint32_t(prompt.size()) + 6u, true, nullptr);
        tp = gpu_part.step(tp, uint32_t(prompt.size()) + 6u, true, nullptr);
        CHK(tf == tp && gpu_full.decode_graph_stats().captures == cap0);
        gpu_full.a8_exp_extra_ws_bytes = saved_ex;
        // Undersized dense workspace must skip full-step, layer, and head capture and run eager cleanly.
        gpu_full.clear_decode_graphs();
        gpu_full.a8_dense_ws_bytes = 16u;
        CHK(!gpu_full.layer_a8_dense_ws_fits(gpu_full.local[1], 1) && !gpu_full.decode_graph_a8_ws_fits(1, true));
        const uint64_t cap1 = gpu_full.decode_graph_stats().captures, lcap1 = gpu_full.layer_graph_stats().captures;
        for (int s = 7; s < 9; ++s) {
            const uint32_t pos = uint32_t(prompt.size()) + uint32_t(s);
            tf = gpu_full.step(tf, pos, true, nullptr);
            tp = gpu_part.step(tp, pos, true, nullptr);
            CHK(tf == tp);
        }
        CHK(gpu_full.decode_graph_stats().captures == cap1 && gpu_full.layer_graph_stats().captures == lcap1);
        gpu_full.a8_dense_ws_bytes = saved_d;
    }
    std::printf("  mixed-code FITQ2 compact HostTier OK (classes=%d, backing=%.2f vs widest=%.2f MiB, cos=%.6f)\n",
                has_tier ? gpu_part.host_tier->classes() : 0,
                double(has_tier ? gpu_part.host_tier->layer_backing_bytes(0) : 0u) / double(size_t(1) << 20),
                double(gpu_part.moe_slot_bytes[0] * size_t(n_exp)) / double(size_t(1) << 20),
                mp.cosine);

    // Mixed FITQ2_EXPS (blk.1, blk.3) + mixed-width X3 SizedSlots (blk.2): verifies per-layer compact
    // HostExpertTier gating (FITQ2 compact, X3 widest-stride), current_vram_bank_bytes() accounting,
    // and full-VRAM vs partial-VRAM forward/step parity without corrupting X3 down planes (#633).
    {
        GgufFile gm = g;
        gm.kv.erase("tqllm.a8.blk.2.gate_input");
        auto make_x3_layer = [&](const std::string & name, int rows, int cols, uint32_t base_seed) {
            const size_t max_slot = x3_padded_slot_bytes(rows, cols, 32u);
            auto layouts = std::make_shared<std::vector<uint8_t>>(size_t(n_exp), 0u);
            auto slots = std::make_shared<std::vector<std::vector<char>>>(size_t(n_exp));
            std::mt19937 rng(base_seed);
            for (int e = 0; e < n_exp; ++e) {
                const uint8_t w = (e & 1) ? uint8_t(4) : uint8_t(2);
                (*layouts)[size_t(e)] = w;
                auto & buf = (*slots)[size_t(e)];
                buf.assign(max_slot, 0);
                const X3Record rec = x3_record_make(uint32_t(rows), uint32_t(cols), uint32_t(8u * w), X3_CODEC_MUL1);
                std::memcpy(buf.data(), &rec, sizeof rec);
                for (int i = 0; i < cols; ++i) {
                    const uint16_t s = (rng() & 1u) ? 0x3c00u : 0xbc00u;
                    std::memcpy(buf.data() + x3_slot_suh_offset() + size_t(i) * 2u, &s, 2);
                }
                for (int i = 0; i < rows; ++i) {
                    const uint16_t s = (rng() & 1u) ? 0x2c00u : 0xac00u;  // +/- 0.0625 FP16
                    std::memcpy(buf.data() + x3_slot_svh_offset(cols) + size_t(i) * 2u, &s, 2);
                }
                const size_t tb = x3_trellis_bytes(rows, cols, uint32_t(8u * w));
                const size_t toff = x3_slot_trellis_offset(rows, cols);
                for (size_t i = 0; i + 2u <= tb; i += 2u) {
                    const uint16_t v = uint16_t(rng());
                    std::memcpy(buf.data() + toff + i, &v, 2);
                }
            }
            GgufTensor t;
            t.type = GGML_X3;
            t.ne = {uint64_t(cols), uint64_t(rows), uint64_t(n_exp)};
            t.bytes = uint64_t(max_slot) * uint64_t(n_exp);
            t.slot_bytes = max_slot;
            t.uniform_slices = false;
            t.slice_layouts = layouts;
            t.read_slice_body = [slots, max_slot](uint64_t e, char * dst, size_t dst_b, bool) {
                CHK(e < uint64_t(n_exp) && dst_b == max_slot);
                std::memcpy(dst, (*slots)[size_t(e)].data(), max_slot);
            };
            const auto rb = t.read_slice_body;
            t.make_slice = [rb, max_slot](uint64_t e) {
                std::vector<char> out(max_slot);
                rb(e, out.data(), max_slot, false);
                return out;
            };
            gm.tensors[name] = std::move(t);
        };
        make_x3_layer("blk.2.ffn_up_exps.weight", F_exp, latent, 88001u);
        make_x3_layer("blk.2.ffn_down_exps.weight", latent, F_exp, 88002u);

        const NemoChonkConfig cfg_m = nemochonk_parse_config(gm);
        nemochonk_validate_schema(gm, cfg_m);
        const NemoChonkVramPlan plan_m = nemochonk_plan_vram(gm, cfg_m, 256, /*with_mtp=*/false);
        const size_t part_m = (plan_m.moe_slot_bytes[0] + plan_m.moe_slot_bytes[1] + plan_m.moe_slot_bytes[2]) * 12u;
        NemoChonkCuda full_m(gm, cfg_m, 256, {0, uint32_t(cfg_m.n_layer)}, nullptr,
                             size_t(512) << 20, size_t(64) << 20, nullptr, 0, /*enable_mtp=*/false, false);
        NemoChonkCuda part_m_eng(gm, cfg_m, 256, {0, uint32_t(cfg_m.n_layer)}, nullptr,
                                 part_m, size_t(64) << 20, nullptr, 0, /*enable_mtp=*/false, false);
        part_m_eng.fit_host_tier();
        const bool tier_m = has_tier_or_shared_memory(part_m_eng);
        const auto compact = [&](int mi) { return part_m_eng.host_tier->layer_has_compact_blocks(mi); };
        if (tier_m) CHK(part_m_eng.host_tier->has_expert_classes() && compact(0) && !compact(1) && compact(2));
        CHK(part_m_eng.moe_bank[0].sized != nullptr && part_m_eng.moe_bank[1].sized != nullptr);
        uint64_t expect_vram_b = 0;
        for (int mi = 0; mi < 3; ++mi) {
            const int sl = part_m_eng.bank->slots(mi);
            expect_vram_b += (mi == 1 || !tier_m)  // without a tier every slot counts in the widest unit
                ? uint64_t(sl) * uint64_t(part_m_eng.moe_slot_bytes[size_t(mi)])
                : uint64_t(part_m_eng.moe_bank[size_t(mi)].sized->bytes(std::min(sl, n_exp)));
        }
        CHK(part_m_eng.current_vram_bank_bytes() == expect_vram_b);
        uint32_t tm_f = full_m.forward(prompt.data(), 0, int(prompt.size()), true, nullptr, true, false, false);
        uint32_t tm_p = part_m_eng.forward(prompt.data(), 0, int(prompt.size()), true, nullptr, true, false, false);
        const auto m_mix = compare_vecs(download_logits(full_m), download_logits(part_m_eng));
        CHK(tm_f == tm_p && m_mix.cosine > 0.9999 && m_mix.max_abs < 0.05);
        for (int s = 0; s < 4; ++s) {
            const uint32_t pos = uint32_t(prompt.size()) + uint32_t(s);
            tm_f = full_m.step(tm_f, pos, true, nullptr);
            tm_p = part_m_eng.step(tm_p, pos, true, nullptr);
            CHK(tm_f == tm_p);
        }
        std::printf("  mixed FITQ2 + X3 SizedSlots per-layer compact HostTier OK (cos=%.6f)\n", m_mix.cosine);
    }
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0 || !tqllm::has_mma_m16n8()) {
        std::printf("nemochonk-fitq2: skipping (requires sm_80+ CUDA GPU)\n");
        return 77;
    }
    test_fitq2_nemochonk_end_to_end();
    test_mixed_fitq2_mxfp4_host_tier();
    test_mixed_code_fitq2_compact_host_tier();
    test_fitq2_bf16_read_write_close_calls();
    test_mixed_expert_cache_layer_ff();
    std::printf("nemochonk-fitq2: ALL PASSED\n");
    return 0;
}
